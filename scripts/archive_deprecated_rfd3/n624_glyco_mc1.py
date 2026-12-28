#!/usr/bin/env python3
"""Stage-2 Mini-Cycle 1 Equal-Weight RFD3 vs RFD4 (+ Light BoltzGen) Automated Dry-Test Loop.

Implements Platinum's Red-Team-audited Mini-Cycle 1 design:
  - Arm A (RFD4-Proteina v0.0.3): 40 BBs (20 A3G0F, 20 A4G2F; 50/50 STEM_NOFUC vs STEM_FUC)
  - Arm B (RFD3 rc-foundry==0.2.0): 40 BBs (EXACT EQUAL: 20 A3G0F, 20 A4G2F; 50/50 STEM_NOFUC vs STEM_FUC)
  - Arm C (BoltzGen v0.3.2): 10 BBs light probe on A3G0F (60..72 & 77..100; 73-76 banned)
  - Sequence A/B: Track S1 (LigandMPNN-Full) vs Track S2 (Hybrid: <=6A pocket fixed -> SolubleMPNN exterior)
    + native 0-Cys RFD4-* (Arm A) + BoltzIF (Arm C)
  - Oracles: Oracle 1 (glyco Sushi4 AF3) -> Oracle 2 (bare Sushi4 AF3) -> ReGlyco MD outer-arm clash +
    Oracle 4 ({A1G0F, A3G0F, A4G2F, A3G0} breadth) + Boltz-2 covalent cross-oracle.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import re
import statistics
import subprocess
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Sequence

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import n624_glyco_bench as gb  # noqa: E402
import n624_glyco_phase1 as p1  # noqa: E402

LOG = logging.getLogger("n624_glyco_mc1")

SOL_MPNN_WT = "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/solublempnn_v_48_020.pt"
LIG_MPNN_WT = p1.LIG_MPNN_WT
MPNN_DIR = p1.MPNN_DIR
PY_MPNN = p1.PY_MPNN

# Conserved stem chains: C=R1(NAG1), D=R2(NAG2), E=R_FUC(FUC), F=R3(BMA)
# Outer variable arms: G=R4(MAN), H=R5(MAN), I=R6(NAG), J=R7(NAG), K=R8(NAG), [L=R9(NAG), M=R10(GAL), N=R11(GAL)]
STEM_NOFUC_CHAINS = ("C", "D", "F")
STEM_FUC_CHAINS = ("C", "D", "E", "F")
OUTER_CHAINS_BY_GF: dict[str, tuple[str, ...]] = {
    "A3G0F": ("G", "H", "I", "J", "K"),
    "A4G2F": ("G", "H", "I", "J", "K", "L", "M", "N"),
}
ALL_CHAINS_BY_GF: dict[str, tuple[str, ...]] = {
    "A3G0F": ("C", "D", "E", "F", "G", "H", "I", "J", "K"),
    "A4G2F": ("C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N"),
}

MC1_EXTRA_COLS = [
    "hotspot_mode",
    "reglyco_v2_frac17",
    "reglyco_v2_median_mind",
    "reglyco_pass",
    "o4_a1g0f_iptm",
    "o4_a3g0f_iptm",
    "o4_a4g2f_iptm",
    "o4_a3g0_iptm",
    "breadth_class",
]


def _build_rfd4_annotated_cif(in_cif: Path, out_cif: Path, gf: str, hotspot_mode: str) -> None:
    """Build RFD4 annotated mmCIF with exact STEM_NOFUC or STEM_FUC hotspots + <=2 Sushi4 rim atoms."""
    import numpy as np
    import rfproteina.conditions  # noqa: F401
    from atomworks.enums import ChainType
    from atomworks.io import parse
    from atomworks.io.utils.annotator import ensure_annotations
    from atomworks.io.utils.atom_array_plus import as_atom_array_plus
    from atomworks.io.utils.io_utils import to_cif_file
    from atomworks.ml.conditions import C_CRD, C_IDX, C_SEQ
    from atomworks.ml.utils.expandable_segment import insert_expandable_segment
    from rfproteina.conditions import C_CRDGRP, C_HOT
    from rfproteina.conditions_reporting import sync_index_groups
    from rfproteina.utils.parse_presets import DISTILLATION

    out_cif.parent.mkdir(parents=True, exist_ok=True)
    parsed = parse(str(in_cif), config=DISTILLATION)
    aa = as_atom_array_plus(parsed["assemblies"]["1"][0])
    aa = insert_expandable_segment(
        aa, seg_min=60, seg_max=100, new_chain=True, new_chain_id="B", new_chain_type=ChainType.POLYPEPTIDE_L
    )
    ensure_annotations(aa, "is_protein", "is_ligand")

    target_prot = (aa.chain_id == "A") & aa.is_protein
    target_bb = target_prot & np.isin(aa.atom_name, ["N", "CA", "C", "O"]) & np.isfinite(aa.coord).all(axis=1)
    glycan_heavy = aa.is_ligand & (aa.element != "H") & np.isfinite(aa.coord).all(axis=1)

    C_SEQ.set_annotation_from_ground_truth(aa, target_prot | glycan_heavy)
    C_CRD.set_annotation_from_ground_truth(aa, glycan_heavy)
    crd_groups = np.full(aa.array_length(), -1, dtype=np.int64)
    crd_groups[target_bb] = 1
    crd_groups[glycan_heavy] = 0
    C_CRDGRP.set_annotation(aa, crd_groups)

    stem_chains = STEM_FUC_CHAINS if hotspot_mode == "STEM_FUC" else STEM_NOFUC_CHAINS
    sugar_atoms = ["O7", "N2", "O2", "O3", "O4", "O6"]
    hot_sugar = glycan_heavy & np.isin(aa.chain_id, list(stem_chains)) & np.isin(aa.atom_name, sugar_atoms)
    hot_rim = np.zeros(aa.array_length(), dtype=bool)
    for rim_res in p1.ARM2_RIM_RES:
        idxs = np.flatnonzero(target_prot & (aa.res_id == rim_res) & (~np.isin(aa.atom_name, ["N", "CA", "C", "O"])))
        if len(idxs) > 0:
            hot_rim[idxs[-1]] = True

    n_sug = int(hot_sugar.sum())
    n_rim = int(hot_rim.sum())
    assert n_sug / max(1, n_sug + n_rim) >= 0.75 and n_rim <= 2
    C_HOT.set_annotation(aa, hot_sugar | hot_rim)
    C_IDX.set_annotation(aa, np.ones(aa.array_length(), dtype=bool))
    sync_index_groups(aa, preserve_manual_edits=True)
    to_cif_file(aa, str(out_cif), save_standard_annotations=True, chain_disambiguation="chain_iid")
    LOG.info("rfd4 cif %s (%s %s): hot_sugar=%d hot_rim=%d", out_cif.name, gf, hotspot_mode, n_sug, n_rim)


def cmd_mc1_prep(args: argparse.Namespace) -> int:
    """Build all Arm A (RFD4), Arm B (RFD3), and Arm C (BoltzGen) specs + A3G0 Sushi4 target."""
    run = Path(args.run)
    mc1 = run / "mc1"
    (mc1 / "armA_rfd4").mkdir(parents=True, exist_ok=True)
    (mc1 / "armB_rfd3").mkdir(parents=True, exist_ok=True)
    (mc1 / "armC_boltzgen").mkdir(parents=True, exist_ok=True)

    # Ensure s4_a3g0 target JSON exists for Oracle 4 breadth reference
    s4_seq = (run / "targets" / "sushi4_574_636.fasta").read_text().splitlines()[1].strip()
    a3g0_json = run / "targets" / "af3_in" / "s4_a3g0.json"
    if not a3g0_json.exists():
        a3g0_json.write_text(
            json.dumps(
                gb.build_af3_glyco_json(
                    "s4_a3g0", s4_seq, p1.S4_N_POS, "A3G0", binder_seq=None, target_msa_json=args.msa_json, seed=1
                )
            ),
            encoding="utf-8",
        )

    rfd3_specs: dict[str, Any] = {}
    for gf in ("A3G0F", "A4G2F"):
        t_cif = run / "targets" / "af3_out" / f"arm2_{gf.lower()}" / f"arm2_{gf.lower()}_model.cif"
        assert t_cif.exists(), f"Missing target CIF {t_cif}"
        all_chains = ALL_CHAINS_BY_GF[gf]
        outer_chains = OUTER_CHAINS_BY_GF[gf]

        for hmode in ("STEM_NOFUC", "STEM_FUC"):
            key = f"{gf.lower()}_{hmode.lower()}"
            # Arm A: RFD4 annotated mmCIF
            rfd4_cif = mc1 / "armA_rfd4" / f"arm2_{key}_annotated.cif"
            _build_rfd4_annotated_cif(t_cif, rfd4_cif, gf, hmode)

            # Arm B: RFD3 JSON spec (dialect=2, select_hotspots + select_partially_buried on stem + select_exposed on outer arms)
            stem_chs = STEM_FUC_CHAINS if hmode == "STEM_FUC" else STEM_NOFUC_CHAINS
            hot_dict: dict[str, str] = {
                "C1": "O7,N2,O3",
                "D1": "O7,N2,O3,O6",
                "F1": "O2,O4",
                f"A{p1.ARM2_RIM_RES[0]}": "TIP",
                f"A{p1.ARM2_RIM_RES[1]}": "TIP",
            }
            if hmode == "STEM_FUC":
                hot_dict["E1"] = "O2,O3,O4"
            buried_dict = {f"{ch}1": "ALL" for ch in stem_chs}
            exposed_dict = {f"{ch}1": "ALL" for ch in outer_chains}
            # Include all protein + glycan chains; RFD3 ligand arg expects ChainIDResID (e.g. C1,D1,...)
            rfd3_specs[key] = {
                "dialect": 2,
                "input": str(t_cif),
                "contig": "60-100,/0,A1-215",
                "ligand": ",".join(f"{ch}1" for ch in all_chains),
                "infer_ori_strategy": "hotspots",
                "is_non_loopy": True,
                "select_hotspots": hot_dict,
                "select_partially_buried": buried_dict,
                "select_exposed": exposed_dict,
            }

    (mc1 / "armB_rfd3" / "mc1_rfd3_specs.json").write_text(json.dumps(rfd3_specs, indent=2), encoding="utf-8")

    # Arm C: BoltzGen light probe (5 BBs 60..72 + 5 BBs 77..100 = 10 BBs on A3G0F, not_binding on distal R6-R8 + bare floor)
    a3_cif = run / "targets" / "af3_out" / "arm2_a3g0f" / "arm2_a3g0f_model.cif"
    not_binding_a = "1..138,188,189,191,192,193"
    binding_a = ",".join(str(x) for x in p1.ARM2_RIM_RES)
    for tag, lo, hi in (("short_60_72", 60, 72), ("long_77_100", 77, 100)):
        bg_spec: dict[str, Any] = {
            "entities": [
                {"protein": {"id": "B", "sequence": f"{lo}..{hi}"}},
                {
                    "file": {
                        "path": str(a3_cif),
                        "include": [{"chain": {"id": "A"}}] + [{"chain": {"id": ch}} for ch in ALL_CHAINS_BY_GF["A3G0F"]],
                        "binding_types": [
                            {"chain": {"id": "A", "binding": binding_a, "not_binding": not_binding_a}},
                        ]
                        + [{"chain": {"id": ch, "binding": "all"}} for ch in STEM_FUC_CHAINS],
                    }
                },
            ]
        }
        (mc1 / "armC_boltzgen" / f"bg_a3g0f_{tag}.yaml").write_text(gb._dump_yaml(bg_spec), encoding="utf-8")

    LOG.info("mc1_prep wrote 4 RFD4 CIFs, 1 RFD3 JSON (4 conditions), and 2 BoltzGen YAMLs under %s", mc1)
    return 0


def _check_backbone_clash_hygiene(pdb_path: Path) -> tuple[bool, int]:
    """Return (hygiene_ok, n_clashes_lt_1.8A) checking binder BACKBONE (N,CA,C,O) atoms vs target+glycan."""
    import biotite.structure as bs
    import biotite.structure.io as bsio
    import numpy as np

    arr = bsio.load_structure(str(pdb_path))
    if isinstance(arr, bs.AtomArrayStack):
        arr = arr[0]
    arr = arr[arr.element != "H"]
    bnd_bb = arr[(arr.chain_id == "B") & np.isin(arr.atom_name, ["N", "CA", "C", "O"])]
    other = arr[arr.chain_id != "B"]
    if len(bnd_bb) == 0 or len(other) == 0:
        return False, 999
    d2 = ((bnd_bb.coord[:, None, :] - other.coord[None, :, :]) ** 2).sum(-1)
    n_clash = int((d2 < (1.8 * 1.8)).sum())
    return (n_clash <= 2), n_clash


def _pocket_res_1based(pdb_path: Path, cutoff: float = 6.0) -> set[int]:
    """Return 1-based binder Chain B residue numbers within `cutoff` A of any Chain A or sugar atom."""
    import biotite.structure as bs
    import biotite.structure.io as bsio
    import numpy as np

    arr = bsio.load_structure(str(pdb_path))
    if isinstance(arr, bs.AtomArrayStack):
        arr = arr[0]
    arr = arr[arr.element != "H"]
    bnd = arr[arr.chain_id == "B"]
    other = arr[arr.chain_id != "B"]
    if len(bnd) == 0 or len(other) == 0:
        return set()
    d2 = ((bnd.coord[:, None, :] - other.coord[None, :, :]) ** 2).sum(-1)
    min_d2 = d2.min(axis=1)
    pocket_mask = min_d2 <= (cutoff * cutoff)
    return {int(r) for r in bnd.res_id[pocket_mask]}


def _run_mpnn_batch(
    pdb_path: Path,
    red_res_1based: list[int],
    out_dir: Path,
    *,
    model_type: str,
    checkpoint: str,
    n_samples: int = 16,
    bias_aa: str = "C:-100,P:-100,A:-1.0",
) -> list[tuple[float, str]]:
    """Run LigandMPNN or SolubleMPNN on specified 1-based Chain B residues; return sorted `(conf, b_seq)`."""
    fa = out_dir / "seqs" / f"{pdb_path.stem}.fa"
    if not fa.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        seed = zlib.crc32(f"{pdb_path.stem}_{model_type}".encode()) % 100000
        ts_cmd = os.environ.get("TS", "taskset -c 16-47,112-143").split()
        red = " ".join(f"B{i}" for i in red_res_1based)
        ckpt_flag = "--checkpoint_ligand_mpnn" if model_type == "ligand_mpnn" else "--checkpoint_soluble_mpnn"
        cmd = [
            "bash", "-c", f'cd {MPNN_DIR} && exec "$@"', "_",
            "flock", "-s", "<DATA_ROOT>/tmp/gpu.lock", *ts_cmd,
            PY_MPNN, "run.py",
            "--model_type", model_type,
            ckpt_flag, checkpoint,
            "--seed", str(seed),
            "--pdb_path", str(pdb_path),
            "--out_folder", str(out_dir),
            "--redesigned_residues", red,
            "--omit_AA", "CP",
            "--bias_AA", bias_aa,
            "--number_of_batches", str(max(1, n_samples // 4)),
            "--batch_size", "4",
            "--temperature", "0.15",
        ]
        if model_type == "ligand_mpnn":
            cmd.extend(["--ligand_mpnn_use_atom_context", "1"])
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="2")
        subprocess.run(cmd, env=env, check=True, capture_output=True, text=True)

    recs: list[tuple[str, str]] = []
    hdr: str | None = None
    buf: list[str] = []
    for raw in fa.read_text(encoding="utf-8").splitlines():
        ln = raw.strip()
        if not ln:
            continue
        if ln.startswith(">"):
            if hdr is not None:
                recs.append((hdr, "".join(buf)))
            hdr, buf = ln[1:], []
        else:
            buf.append(ln)
    if hdr is not None:
        recs.append((hdr, "".join(buf)))

    out: list[tuple[float, str]] = []
    for h, seq_all in recs[1:]:
        m = re.search(r"overall_confidence=([-+]?\d*\.?\d+)", h)
        conf = float(m.group(1)) if m else 0.0
        parts = seq_all.split(":")
        b_seq = parts[1] if len(parts) >= 2 else parts[-1]
        out.append((conf, b_seq))
    out.sort(key=lambda x: -x[0])
    return out


def _replace_chain_b_resnames(pdb_in: Path, pdb_out: Path, new_seq: str) -> None:
    """Create a backbone-only Chain B PDB with updated residue names for SolubleMPNN exterior redesign."""
    aa1_to_3 = {v: k for k, v in p1.AA3_TO_1.items()}
    lines_out: list[str] = []
    for ln in pdb_in.read_text(encoding="utf-8").splitlines():
        if ln.startswith("ATOM") and ln[21] == "B":
            aname = ln[12:16].strip()
            if aname not in ("N", "CA", "C", "O", "CB"):
                continue
            rnum = int(ln[22:26])
            aa3 = aa1_to_3[new_seq[rnum - 1]]
            if aa3 == "GLY" and aname == "CB":
                continue
            lines_out.append(f"{ln[:17]}{aa3:>3s}{ln[20:]}")
        else:
            lines_out.append(ln)
    pdb_out.parent.mkdir(parents=True, exist_ok=True)
    pdb_out.write_text("\n".join(lines_out) + "\n", encoding="utf-8")


def cmd_mc1_seq_design(args: argparse.Namespace) -> int:
    """Collect all Arm A/B/C backbones, run Track S1 (LigandMPNN) + Track S2 (Hybrid SolMPNN) + native, prep Oracle-1 AF3."""
    run = Path(args.run)
    mc1 = run / "mc1"
    pdbs_dir = mc1 / "complex_pdbs"
    s4_pdbs_dir = mc1 / "s4_design_pdbs"
    mpnn_s1_dir = mc1 / "mpnn_s1"
    mpnn_s2_dir = mc1 / "mpnn_s2"
    s4_seq = (run / "targets" / "sushi4_574_636.fasta").read_text().splitlines()[1].strip()
    msa_json = Path(args.msa_json)

    # Discover backbones: (arm, gf, hotspot_mode, bb_id, cif_path)
    backbones: list[tuple[str, str, str, str, Path]] = []

    # Arm A: RFD4 (4 subdirs x 10 BBs = 40)
    for gf in ("A3G0F", "A4G2F"):
        for hmode in ("STEM_NOFUC", "STEM_FUC"):
            key = f"{gf.lower()}_{hmode.lower()}"
            sdir = mc1 / "armA_rfd4" / f"out_{key}" / "inference_samples"
            if sdir.exists():
                for idx, cif in enumerate(sorted(sdir.rglob("*_generated.cif"))[:10], 1):
                    backbones.append(("A_rfd4", gf, hmode, f"a_{key}_bb{idx:02d}", cif))

    # Arm B: RFD3 (4 conditions x 10 BBs = 40)
    rfd3_out = mc1 / "armB_rfd3" / "out"
    if rfd3_out.exists():
        for gf in ("A3G0F", "A4G2F"):
            for hmode in ("STEM_NOFUC", "STEM_FUC"):
                key = f"{gf.lower()}_{hmode.lower()}"
                cifs = sorted(p for p in rfd3_out.rglob(f"*{key}*.cif") if not p.name.endswith("_input.cif"))
                if not cifs:
                    cifs = sorted(p for p in rfd3_out.rglob(f"*{key}*.cif.gz"))
                for idx, cif in enumerate(cifs[:10], 1):
                    backbones.append(("B_rfd3", gf, hmode, f"b_{key}_bb{idx:02d}", cif))

    # Arm C: BoltzGen (5 short + 5 long = 10 on A3G0F)
    for tag in ("short_60_72", "long_77_100"):
        bdir = mc1 / "armC_boltzgen" / f"out_{tag}"
        if bdir.exists():
            inv = bdir / "intermediate_designs_inverse_folded"
            cifs = sorted(inv.glob("*.cif")) if inv.exists() else sorted(bdir.rglob("*.cif"))
            for idx, cif in enumerate(cifs[:5], 1):
                backbones.append(("C_boltzgen", "A3G0F", "STEM_FUC", f"c_{tag}_bb{idx:02d}", cif))

    LOG.info("mc1_seq_design discovered %d backbones across arms", len(backbones))
    design_rows: list[dict[str, Any]] = []
    skipped_hygiene = 0

    for arm, gf, hmode, bb_id, cif_path in backbones:
        pdb_path = pdbs_dir / f"{bb_id}.pdb"
        s4_pdb_path = s4_pdbs_dir / f"{bb_id}.pdb"
        try:
            native_seq, bnd_len = p1._write_clean_complex_pdb_with_sugars(
                cif_path, pdb_path, expected_target_len=215, s4_crop_pdb=s4_pdb_path
            )
        except Exception as exc:
            LOG.warning("mc1_seq_design skip %s (%s): %s", bb_id, cif_path.name, exc)
            continue

        ok_hyg, n_cl = _check_backbone_clash_hygiene(pdb_path)
        if not ok_hyg:
            skipped_hygiene += 1
            LOG.info("mc1_seq_design %s skipped clash hygiene (clashes<1.8A=%d)", bb_id, n_cl)
            continue

        # Native tracks
        if arm == "A_rfd4":
            v = gb.validate_glyco_binder_seq(native_seq, "rfd4_raw")
            if v["seq_ok"]:
                design_rows.append({
                    "campaign_id": "N624-G01", "cycle": "mc1", "arm": arm, "target_glycoform": gf,
                    "hotspot_mode": hmode, "source_backbone": bb_id, "sequence_track": "rfd4_raw",
                    "design_id": f"{bb_id}_rfd4raw", "binder_len": bnd_len, "sequence": native_seq,
                    "cys_cnt": v["cys_cnt"], "pro_cnt": v["pro_cnt"], "sequon_cnt": v["sequon_cnt"],
                    "n_predicted_structures": 0, "design_struct": str(s4_pdb_path),
                })
        elif arm == "C_boltzgen":
            v = gb.validate_glyco_binder_seq(native_seq, "boltzif")
            if v["seq_ok"]:
                design_rows.append({
                    "campaign_id": "N624-G01", "cycle": "mc1", "arm": arm, "target_glycoform": gf,
                    "hotspot_mode": hmode, "source_backbone": bb_id, "sequence_track": "boltzif",
                    "design_id": f"{bb_id}_boltzif", "binder_len": bnd_len, "sequence": native_seq,
                    "cys_cnt": v["cys_cnt"], "pro_cnt": v["pro_cnt"], "sequon_cnt": v["sequon_cnt"],
                    "n_predicted_structures": 0, "design_struct": str(s4_pdb_path),
                })

        # Track S1: LigandMPNN-Full (2 clean seqs/BB)
        all_b = list(range(1, bnd_len + 1))
        s1_cands = _run_mpnn_batch(
            pdb_path, all_b, mpnn_s1_dir / bb_id,
            model_type="ligand_mpnn", checkpoint=LIG_MPNN_WT, n_samples=16,
        )
        s1_kept: list[str] = []
        seen: set[str] = set()
        for _, seq in s1_cands:
            if seq in seen or len(seq) != bnd_len:
                continue
            seen.add(seq)
            v = gb.validate_glyco_binder_seq(seq, "ligandmpnn", max_ala_frac=0.25)
            if not v["seq_ok"]:
                continue
            s1_kept.append(seq)
            design_rows.append({
                "campaign_id": "N624-G01", "cycle": "mc1", "arm": arm, "target_glycoform": gf,
                "hotspot_mode": hmode, "source_backbone": bb_id, "sequence_track": "ligandmpnn",
                "design_id": f"{bb_id}_s1_{len(s1_kept)}", "binder_len": bnd_len, "sequence": seq,
                "cys_cnt": v["cys_cnt"], "pro_cnt": v["pro_cnt"], "sequon_cnt": v["sequon_cnt"],
                "n_predicted_structures": 0, "design_struct": str(s4_pdb_path),
            })
            if len(s1_kept) >= 2:
                break

        # Track S2: Hybrid (fix <=6A pocket from top Track S1 seq -> SolubleMPNN redesign >6A exterior)
        if s1_kept:
            pocket = _pocket_res_1based(pdb_path, cutoff=6.0)
            exterior = [i for i in all_b if i not in pocket]
            if exterior:
                s2_pdb = mpnn_s2_dir / f"{bb_id}_pocketfixed.pdb"
                _replace_chain_b_resnames(pdb_path, s2_pdb, s1_kept[0])
                s2_cands = _run_mpnn_batch(
                    s2_pdb, exterior, mpnn_s2_dir / bb_id,
                    model_type="soluble_mpnn", checkpoint=SOL_MPNN_WT, n_samples=16,
                )
                s2_kept = 0
                for _, seq in s2_cands:
                    if seq in seen or len(seq) != bnd_len:
                        continue
                    seen.add(seq)
                    v = gb.validate_glyco_binder_seq(seq, "ligandmpnn", max_ala_frac=0.25)
                    if not v["seq_ok"]:
                        continue
                    s2_kept += 1
                    design_rows.append({
                        "campaign_id": "N624-G01", "cycle": "mc1", "arm": arm, "target_glycoform": gf,
                        "hotspot_mode": hmode, "source_backbone": bb_id, "sequence_track": "hybrid_solmpnn",
                        "design_id": f"{bb_id}_s2_{s2_kept}", "binder_len": bnd_len, "sequence": seq,
                        "cys_cnt": v["cys_cnt"], "pro_cnt": v["pro_cnt"], "sequon_cnt": v["sequon_cnt"],
                        "n_predicted_structures": 0, "design_struct": str(s4_pdb_path),
                    })
                    if s2_kept >= 2:
                        break

    gb.write_tsv(mc1 / "designs.tsv", design_rows, gb.LINEAGE_COLS + ["hotspot_mode", "design_struct"])

    # Prep Oracle-1 glycosylated Sushi4 AF3 JSONs
    o1_in = mc1 / "af3_o1_in"
    o1_in.mkdir(parents=True, exist_ok=True)
    for row in design_rows:
        did = str(row["design_id"]).lower()
        j = gb.build_af3_glyco_json(
            name=did, target_seq=s4_seq, target_n624_1based=p1.S4_N_POS,
            glycoform=str(row["target_glycoform"]), binder_seq=str(row["sequence"]),
            target_msa_json=msa_json, seed=1,
        )
        (o1_in / f"{did}.json").write_text(json.dumps(j), encoding="utf-8")

    by_arm = {}
    for r in design_rows:
        by_arm[r["arm"]] = by_arm.get(r["arm"], 0) + 1
    LOG.info("mc1_seq_design complete: %d designs (%s), skipped_hygiene=%d", len(design_rows), by_arm, skipped_hygiene)
    return 0


def cmd_mc1_prep_oracle2(args: argparse.Namespace) -> int:
    """Select ALL Oracle-1 on-site hits (glyco_ipTM>=0.45 & glycan_contacts_45>=4) + top 40/arm for Oracle-2 bare AF3."""
    run = Path(args.run)
    mc1 = run / "mc1"
    o1_rows = gb.read_tsv(mc1 / "o1_scored.tsv")
    design_meta = {r["design_id"]: r for r in gb.read_tsv(mc1 / "designs.tsv")}
    s4_seq = (run / "targets" / "sushi4_574_636.fasta").read_text().splitlines()[1].strip()
    msa_json = Path(args.msa_json)

    selected_ids: set[str] = set()
    by_arm: dict[str, list[dict[str, str]]] = {}
    for r in o1_rows:
        by_arm.setdefault(r["arm"], []).append(r)
        g_ip = float(r["glyco_ipTM"]) if r.get("glyco_ipTM") not in ("", None) else 0.0
        g_c = int(float(r["glycan_contacts_45"])) if r.get("glycan_contacts_45") not in ("", None) else 0
        if g_ip >= 0.45 and g_c >= 4:
            selected_ids.add(r["design_id"])

    for arm, rows in by_arm.items():
        ranked = sorted(
            rows,
            key=lambda x: -(float(x["glyco_ipTM"]) if x.get("glyco_ipTM") not in ("", None) else -1.0),
        )
        for r in ranked[: int(args.top_per_arm)]:
            selected_ids.add(r["design_id"])

    sel_rows = [design_meta[did] for did in sorted(selected_ids) if did in design_meta]
    gb.write_tsv(mc1 / "o2_selected.tsv", sel_rows, gb.LINEAGE_COLS + ["hotspot_mode", "design_struct"])

    o2_in = mc1 / "af3_o2_bare_in"
    o2_in.mkdir(parents=True, exist_ok=True)
    for r in sel_rows:
        did = str(r["design_id"]).lower()
        j = gb.build_af3_glyco_json(
            name=f"{did}_bare", target_seq=s4_seq, target_n624_1based=p1.S4_N_POS,
            glycoform=None, binder_seq=str(r["sequence"]), target_msa_json=msa_json, seed=1,
        )
        (o2_in / f"{did}_bare.json").write_text(json.dumps(j), encoding="utf-8")

    LOG.info("mc1_prep_oracle2 selected %d designs across %d arms for bare Sushi4 counter-screen", len(sel_rows), len(by_arm))
    return 0


def cmd_mc1_prep_o34_reglyco(args: argparse.Namespace) -> int:
    """Select top 16 Mini-Cycle 1 candidates for Oracle 4 ({A1G0F,A3G0F,A4G2F,A3G0}), Boltz-2 (top 12), and ReGlyco."""
    import biotite.structure as bs
    import biotite.structure.io as bsio

    run = Path(args.run)
    mc1 = run / "mc1"
    o1_rows = gb.read_tsv(mc1 / "o1_scored.tsv")
    o2_map = {r["design_id"]: r for r in gb.read_tsv(mc1 / "o2_bare_scored.tsv")}
    design_meta = {r["design_id"]: r for r in gb.read_tsv(mc1 / "designs.tsv")}
    s4_seq = (run / "targets" / "sushi4_574_636.fasta").read_text().splitlines()[1].strip()
    msa_json = Path(args.msa_json)

    merged: list[dict[str, Any]] = []
    for r1 in o1_rows:
        did = r1["design_id"]
        r2 = o2_map.get(did)
        if not r2:
            continue
        g_ip = float(r1["glyco_ipTM"]) if r1.get("glyco_ipTM") not in ("", None) else 0.0
        b_ip = float(r2["bare_ipTM"]) if r2.get("bare_ipTM") not in ("", None) else 0.0
        d_ip = g_ip - b_ip
        merged.append({**r1, "bare_ipTM": b_ip, "delta_ipTM": d_ip, "glyco_ipTM_f": g_ip})

    # Rank by (delta_ipTM >= 0.20 first, then glyco_ipTM + delta_ipTM) while ensuring balanced arm coverage
    merged.sort(key=lambda r: (-(1 if r["delta_ipTM"] >= 0.20 else 0), -(r["delta_ipTM"] + 0.5 * r["glyco_ipTM_f"])))
    top_rows = merged[: int(args.top_k)]
    top_ids = [str(r["design_id"]) for r in top_rows]
    top_designs = [design_meta[did] for did in top_ids if did in design_meta]
    gb.write_tsv(mc1 / "top_candidates.tsv", top_designs, gb.LINEAGE_COLS + ["hotspot_mode", "design_struct"])

    # 1) Oracle 4 Breadth AF3 JSONs: {A1G0F, A3G0F, A4G2F, A3G0} (skip already-run target_glycoform)
    o4_in = mc1 / "af3_o4_breadth_in"
    o4_in.mkdir(parents=True, exist_ok=True)
    n_o4 = 0
    for r in top_designs:
        did = str(r["design_id"]).lower()
        orig_gf = str(r["target_glycoform"])
        for gf in ("A1G0F", "A3G0F", "A4G2F", "A3G0"):
            if gf == orig_gf:
                continue
            jname = f"{did}__{gf.lower()}"
            j = gb.build_af3_glyco_json(
                name=jname, target_seq=s4_seq, target_n624_1based=p1.S4_N_POS,
                glycoform=gf, binder_seq=str(r["sequence"]), target_msa_json=msa_json, seed=1,
            )
            (o4_in / f"{jname}.json").write_text(json.dumps(j), encoding="utf-8")
            n_o4 += 1

    # 2) Boltz-2 cross-oracle YAMLs (top 12)
    b2_in = mc1 / "boltz2_in"
    b2_in.mkdir(parents=True, exist_ok=True)
    for r in top_designs[:12]:
        did = str(r["design_id"])
        yml = gb.build_boltz2_glyco_yaml(s4_seq, p1.S4_N_POS, str(r["target_glycoform"]), binder_seq=str(r["sequence"]))
        (b2_in / f"{did}.yaml").write_text(str(yml), encoding="utf-8")

    # 3) Clean Chain A + Chain B PDBs from Oracle-1 AF3 models for ReGlyco outer-arm clash check
    rg_pdbs = mc1 / "reglyco_pdbs"
    rg_pdbs.mkdir(parents=True, exist_ok=True)
    for r in top_designs:
        did = str(r["design_id"])
        res = gb.resolve_af3_run_files(mc1 / "af3_o1_out", did, bare=False)
        if res is None:
            continue
        _, _, cif_p = res
        arr = bsio.load_structure(str(cif_p))
        if isinstance(arr, bs.AtomArrayStack):
            arr = arr[0]
        arr = arr[(arr.element != "H") & ((arr.chain_id == "A") | (arr.chain_id == "B"))]
        # Write clean Chain A (574..636) + Chain B (1..L) PDB for reglyco_score.py
        lines: list[str] = []
        serial = 0
        for ch, offset in (("A", p1.S4_LO - 1), ("B", 0)):
            sub = arr[arr.chain_id == ch]
            starts = bs.get_residue_starts(sub, add_exclusive_stop=True)
            for r_i, (s0, s1) in enumerate(zip(starts[:-1], starts[1:]), 1):
                for k in range(s0, s1):
                    serial += 1
                    an = str(sub.atom_name[k]).strip()
                    af = f" {an:<3s}" if len(an) < 4 else an[:4]
                    rn = str(sub.res_name[k]).strip()
                    el = str(sub.element[k]).strip() or an[0]
                    x, y, z = sub.coord[k]
                    lines.append(
                        f"ATOM  {serial % 100000:5d} {af} {rn:>3s} {ch}{r_i + offset:4d}    "
                        f"{float(x):8.3f}{float(y):8.3f}{float(z):8.3f}  1.00 30.00          {el:>2s}"
                    )
        lines.append("END")
        (rg_pdbs / f"{did}.pdb").write_text("\n".join(lines) + "\n", encoding="utf-8")

    LOG.info("mc1_prep_o34_reglyco prepped %d top designs (%d O4 AF3, %d Boltz-2, %d ReGlyco PDBs)", len(top_designs), n_o4, min(12, len(top_designs)), len(top_designs))
    return 0


def cmd_mc1_report(args: argparse.Namespace) -> int:
    """Merge Oracle 1, Oracle 2, Oracle 3 (Boltz-2), Oracle 4 (breadth), and ReGlyco into mc1_master.tsv + summary."""
    run = Path(args.run)
    mc1 = run / "mc1"
    o1_rows = gb.read_tsv(mc1 / "o1_scored.tsv")
    o2_map = {r["design_id"]: r for r in gb.read_tsv(mc1 / "o2_bare_scored.tsv")}
    meta_map = {r["design_id"]: r for r in gb.read_tsv(mc1 / "designs.tsv")}

    # Boltz-2 cross-oracle
    b2_map: dict[str, float] = {}
    b2_out = mc1 / "boltz2_out"
    if b2_out.exists():
        for cj in b2_out.rglob("confidence_*_model_0.json"):
            did = cj.parent.name
            try:
                dat = json.loads(cj.read_text())
                b2_map[did] = float(dat.get("iptm", dat.get("complex_plddt", 0.0)))
            except Exception:
                pass

    # ReGlyco outer-arm clash scores (glycan-binder wants LOW clash: v2_frac17 <= 0.05 or median_mind >= 2.0 A!)
    rg_map: dict[str, tuple[float, float]] = {}
    rg_tsv = mc1 / "reglyco_out" / "scores.tsv"
    if rg_tsv.exists():
        by_c: dict[str, list[dict[str, str]]] = {}
        for r in gb.read_tsv(rg_tsv):
            by_c.setdefault(r["complex"], []).append(r)
        for did, grp in by_c.items():
            f17 = max(float(x.get("v2_frac17") or 0.0) for x in grp)
            mmd = min(float(x.get("v2_median_mind") or 0.0) for x in grp)
            rg_map[did] = (f17, mmd)

    # Oracle 4 breadth AF3 summary confidences
    o4_out = mc1 / "af3_o4_breadth_out"
    o4_map: dict[str, dict[str, float]] = {}
    if o4_out.exists():
        for sp in o4_out.rglob("*_summary_confidences.json"):
            stem = sp.parent.name
            if "__" in stem:
                did_lo, gf_lo = stem.rsplit("__", 1)
                dat = json.loads(sp.read_text())
                iptms = gb.extract_af3_chain_iptms(dat, bare=False)
                o4_map.setdefault(did_lo, {})[gf_lo.upper()] = iptms["glyco_ipTM"]

    master: list[dict[str, Any]] = []
    for r1 in o1_rows:
        did = r1["design_id"]
        meta = meta_map.get(did, {})
        r2 = o2_map.get(did, {})
        row: dict[str, Any] = dict(r1)
        row["hotspot_mode"] = meta.get("hotspot_mode", "")
        g_ip = float(r1["glyco_ipTM"]) if r1.get("glyco_ipTM") not in ("", None) else 0.0
        g_ips = float(r1["glyco_ipSAE_total"]) if r1.get("glyco_ipSAE_total") not in ("", None) else 0.0
        if r2:
            b_ip = float(r2["bare_ipTM"]) if r2.get("bare_ipTM") not in ("", None) else 0.0
            b_ips = float(r2["bare_ipSAE"]) if r2.get("bare_ipSAE") not in ("", None) else 0.0
            row["bare_ipTM"] = b_ip
            row["bare_ipSAE"] = b_ips
            row["bare_nc45"] = r2.get("bare_nc45", "")
            row["delta_ipTM"] = g_ip - b_ip
            row["delta_ipSAE"] = g_ips - b_ips
        if did in b2_map:
            row["cross_glyco_ipTM"] = b2_map[did]
        if did in rg_map:
            f17, mmd = rg_map[did]
            row["reglyco_v2_frac17"] = f17
            row["reglyco_v2_median_mind"] = mmd
            row["reglyco_pass"] = int(f17 <= 0.05)

        o4d = dict(o4_map.get(did.lower(), {}))
        o4d[str(r1.get("target_glycoform", "")).upper()] = g_ip
        for gf_k in ("A1G0F", "A3G0F", "A4G2F", "A3G0"):
            if gf_k in o4d:
                row[f"o4_{gf_k.lower()}_iptm"] = o4d[gf_k]
        passing_forms = [gf_k for gf_k, val in o4d.items() if val >= 0.65 and float(row.get("bare_ipTM") or 9.0) <= 0.40]
        row["breadth_class"] = gb.classify_breadth(passing_forms)
        gates = gb.evaluate_glyco_gates(row)
        row.update(gates)
        master.append(row)

    all_cols = list(dict.fromkeys(gb.SCORE_COLS + MC1_EXTRA_COLS))
    gb.write_tsv(mc1 / "mc1_master.tsv", master, all_cols)

    # Build clean quantitative group summary table
    def _med(vals: list[float]) -> float:
        return statistics.median(vals) if vals else float("nan")

    def _mx(vals: list[float]) -> float:
        return max(vals) if vals else float("nan")

    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in master:
        groups.setdefault((str(r["arm"]), str(r["sequence_track"]), str(r["hotspot_mode"])), []).append(r)

    sum_rows: list[dict[str, Any]] = []
    for (arm, trk, hm), grp in sorted(groups.items()):
        g_ips = [float(x["glyco_ipTM"]) for x in grp if x.get("glyco_ipTM") not in ("", None)]
        b_ips = [float(x["bare_ipTM"]) for x in grp if x.get("bare_ipTM") not in ("", None)]
        d_ips = [float(x["delta_ipTM"]) for x in grp if x.get("delta_ipTM") not in ("", None)]
        hbs = [float(x["glycan_hbonds_35"]) for x in grp if x.get("glycan_hbonds_35") not in ("", None)]
        chpi = [float(x["ch_pi_contacts"]) for x in grp if x.get("ch_pi_contacts") not in ("", None)]
        rasa = [float(x["glycan_delta_rasa"]) for x in grp if x.get("glycan_delta_rasa") not in ("", None)]
        unsat = [float(x["unsat_buried_stem_polars"]) for x in grp if x.get("unsat_buried_stem_polars") not in ("", None)]
        rg_p = [int(x["reglyco_pass"]) for x in grp if x.get("reglyco_pass") not in ("", None)]
        sum_rows.append({
            "arm": arm,
            "sequence_track": trk,
            "hotspot_mode": hm,
            "n_designs": len(grp),
            "n_unique_bbs": len({x["source_backbone"] for x in grp}),
            "n_bare_tested": len(b_ips),
            "med_glyco_ipTM": _med(g_ips),
            "max_glyco_ipTM": _mx(g_ips),
            "med_bare_ipTM": _med(b_ips),
            "med_delta_ipTM": _med(d_ips),
            "max_delta_ipTM": _mx(d_ips),
            "n_delta_ge_025": sum(1 for v in d_ips if v >= 0.25),
            "med_hbonds": _med(hbs),
            "med_chpi": _med(chpi),
            "med_delta_rasa": _med(rasa),
            "med_unsat_polars": _med(unsat),
            "reglyco_pass_frac": (sum(rg_p) / len(rg_p)) if rg_p else float("nan"),
        })
    gb.write_tsv(mc1 / "mc1_arm_summary.tsv", sum_rows)
    LOG.info("mc1_report wrote %d master rows and %d summary groups", len(master), len(sum_rows))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=1)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("mc1_prep")
    p_prep.add_argument("--run", required=True)
    p_prep.add_argument("--msa-json", default=p1.DEFAULT_MSA_JSON)
    p_prep.set_defaults(func=cmd_mc1_prep)

    p_seq = sub.add_parser("mc1_seq_design")
    p_seq.add_argument("--run", required=True)
    p_seq.add_argument("--msa-json", default=p1.DEFAULT_MSA_JSON)
    p_seq.set_defaults(func=cmd_mc1_seq_design)

    p_o2 = sub.add_parser("mc1_prep_oracle2")
    p_o2.add_argument("--run", required=True)
    p_o2.add_argument("--msa-json", default=p1.DEFAULT_MSA_JSON)
    p_o2.add_argument("--top-per-arm", type=int, default=40)
    p_o2.set_defaults(func=cmd_mc1_prep_oracle2)

    p_o34 = sub.add_parser("mc1_prep_o34_reglyco")
    p_o34.add_argument("--run", required=True)
    p_o34.add_argument("--msa-json", default=p1.DEFAULT_MSA_JSON)
    p_o34.add_argument("--top-k", type=int, default=16)
    p_o34.set_defaults(func=cmd_mc1_prep_o34_reglyco)

    p_rep = sub.add_parser("mc1_report")
    p_rep.add_argument("--run", required=True)
    p_rep.set_defaults(func=cmd_mc1_report)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ [n624_glyco_mc1] %(message)s")
    logging.Formatter.converter = time.gmtime
    gb.seed_everything(args.seed)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
