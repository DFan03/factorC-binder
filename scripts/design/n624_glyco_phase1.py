#!/usr/bin/env python3
"""Stage-2 Glyco-Epitope Phase 1 (T0 Target Prep + D0 Dry Run) Orchestration Helpers.

Reuses pure builders, stereochemistry validators, and Oracle 1-5 scorers from
`scripts/design/n624_glyco_bench.py` while adding:
  - t0_prep: build 6 covalent target-only AF3 JSONs (arm2 + Sushi4 x {A1G0F, A3G0F, A4G2F})
  - t0_audit: stereochemistry + _struct_conn audit across all 6 target CIFs
  - t0_build_rfd4_cif: AtomWorks annotated mmCIF builder for Arm A (RFD4-Proteina v0.0.3)
  - t0_build_boltzgen_yaml: BoltzGen v0.3.2 YAML specs (60..72 & 77..100; 73-76 banned)
  - d0_extract_mpnn_prep: convert generated CIFs -> complex PDBs, run LigandMPNN + extract RFD4/BoltzIF seqs
  - d0_merge_scores: merge Oracle 1 (glyco AF3) + Oracle 2 (bare AF3) + Boltz-2 cross-oracle smoke test
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Sequence

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import n624_glyco_bench as gb  # noqa: E402

LOG = logging.getLogger("n624_glyco_phase1")

S4_LO, S4_HI = 574, 636      # 63 aa; N624 = 51 (1-based)
ARM2_LO, ARM2_HI = 436, 650  # 215 aa; N624 = 189 (1-based)
SITE_UNIPROT = 624
S4_N_POS = SITE_UNIPROT - S4_LO + 1      # 51
ARM2_N_POS = SITE_UNIPROT - ARM2_LO + 1  # 189

# Flanking Sushi4 rim residues (UniProt 598, 622) — strictly <=2 rim anchors; omit N624 (624) & bare floor (623, 626-628)
ARM2_RIM_RES = (598 - ARM2_LO + 1, 622 - ARM2_LO + 1)            # (163, 187)
ARM2_BARE_FLOOR_RES = tuple(r - ARM2_LO + 1 for r in (623, 624, 626, 627, 628))  # (188, 189, 191, 192, 193)

DEFAULT_MSA_JSON = "<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3_msa_cache/msa_full/msa_full_data.json"
MPNN_DIR = "<DATA_ROOT>/pd/tools/LigandMPNN"
LIG_MPNN_WT = "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_v_32_010_25.pt"
PY_MPNN = "<DATA_ROOT>/miniforge3/envs/mpnn/bin/python"

AA3_TO_1: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def _extract_subseq_from_msa(msa_json: Path, lo: int, hi: int) -> str:
    """Extract mature Factor C UniProt subsequence [lo, hi] (mature starts at UniProt 26)."""
    payload = json.loads(msa_json.read_text(encoding="utf-8"))
    prot = payload["sequences"][0]["protein"]
    full_seq = str(prot["sequence"]).strip().upper()
    assert len(full_seq) == 994, f"Expected 994-aa mature Factor C, got {len(full_seq)}"
    sub = full_seq[lo - 26 : hi - 26 + 1]
    assert len(sub) == hi - lo + 1
    return sub


# ---------------- Stage T0: Target Prep & Stereochemistry Audit ----------------
def cmd_t0_prep(args: argparse.Namespace) -> int:
    run = Path(args.run)
    msa_json = Path(args.msa_json)
    tgt_dir = run / "targets"
    af3_in = tgt_dir / "af3_in"
    af3_in.mkdir(parents=True, exist_ok=True)

    arm2_seq = _extract_subseq_from_msa(msa_json, ARM2_LO, ARM2_HI)
    s4_seq = _extract_subseq_from_msa(msa_json, S4_LO, S4_HI)
    assert arm2_seq[ARM2_N_POS - 1] == "N", f"arm2[{ARM2_N_POS}] != N"
    assert s4_seq[S4_N_POS - 1] == "N" and s4_seq[47:53] == "CTTNGT", "Sushi4 sequon mismatch"

    (tgt_dir / "arm2_436_650.fasta").write_text(f">arm2_436_650\n{arm2_seq}\n", encoding="utf-8")
    (tgt_dir / "sushi4_574_636.fasta").write_text(f">sushi4_574_636\n{s4_seq}\n", encoding="utf-8")

    glycoforms = [g.strip() for g in args.glycoforms.split(",") if g.strip()]
    written = 0
    for tag, seq, n_pos in (("arm2", arm2_seq, ARM2_N_POS), ("s4", s4_seq, S4_N_POS)):
        for gf in glycoforms:
            name = f"{tag}_{gf.lower()}"
            payload = gb.build_af3_glyco_json(
                name=name,
                target_seq=seq,
                target_n624_1based=n_pos,
                glycoform=gf,
                binder_seq=None,
                target_msa_json=msa_json,
                seed=args.seed,
            )
            (af3_in / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")
            written += 1

    LOG.info("t0_prep wrote %d covalent target AF3 JSONs to %s", written, af3_in)
    return 0


def cmd_t0_audit(args: argparse.Namespace) -> int:
    import biotite.structure as bs
    import biotite.structure.io as bsio

    run = Path(args.run)
    af3_out = run / "targets" / "af3_out"
    glycoforms = [g.strip() for g in args.glycoforms.split(",") if g.strip()]
    rows: list[dict[str, Any]] = []
    all_ok = True

    for tag, n_pos in (("arm2", ARM2_N_POS), ("s4", S4_N_POS)):
        for gf in glycoforms:
            name = f"{tag}_{gf.lower()}"
            cif_path = af3_out / name / f"{name}_model.cif"
            sum_path = af3_out / name / f"{name}_summary_confidences.json"
            if not cif_path.exists():
                rows.append({"target_id": name, "glycoform": gf, "status": "missing", "glyco_stereo_ok": 0})
                all_ok = False
                continue
            cif_text = cif_path.read_text(encoding="utf-8")
            covale_cnt = sum(1 for ln in cif_text.splitlines() if ln.startswith("covale"))
            has_struct_conn = int("_struct_conn." in cif_text and covale_cnt >= len(gb.GLYCOFORM_TREES[gf]))
            arr = bsio.load_structure(str(cif_path))
            if isinstance(arr, bs.AtomArrayStack):
                arr = arr[0]
            arr = arr[arr.element != "H"]
            st = gb.check_glycan_stereochemistry(arr, asn_res_id=n_pos, expected_n_sugars=len(gb.GLYCOFORM_TREES[gf]))
            ptm = float(json.loads(sum_path.read_text()).get("ptm", 0.0)) if sum_path.exists() else 0.0
            row_ok = int(st["glyco_stereo_ok"] == 1 and has_struct_conn == 1)
            if not row_ok:
                all_ok = False
            rows.append({
                "target_id": name,
                "context": tag,
                "glycoform": gf,
                "n_expected_sugars": len(gb.GLYCOFORM_TREES[gf]),
                "n_sugars": st["n_sugars"],
                "ptm": ptm,
                "min_bond_a": st["min_bond_a"],
                "max_bond_a": st["max_bond_a"],
                "asn_c1_angle_deg": st["asn_c1_angle_deg"],
                "min_ring_pucker_rmsd_a": st["min_ring_pucker_rmsd_a"],
                "o1_leak_ok": int(bool(st["o1_leak_ok"])),
                "covale_struct_conn_cnt": covale_cnt,
                "has_struct_conn": has_struct_conn,
                "glyco_stereo_ok": st["glyco_stereo_ok"],
                "target_ok": row_ok,
                "reasons": ";".join(st.get("reasons") or []),
                "cif_path": str(cif_path),
            })
            LOG.info(
                "t0_audit %s: ok=%d stereo=%d sugars=%d/%d bonds=[%.2f,%.2f]A ang=%.1fdeg pucker=%.3fA o1_ok=%d covale=%d reasons=%s",
                name, row_ok, st["glyco_stereo_ok"], st["n_sugars"], len(gb.GLYCOFORM_TREES[gf]),
                float(st["min_bond_a"] or 0.0), float(st["max_bond_a"] or 0.0),
                float(st["asn_c1_angle_deg"] or 0.0), float(st["min_ring_pucker_rmsd_a"] or 0.0),
                int(bool(st["o1_leak_ok"])), covale_cnt, st.get("reasons"),
            )

    gb.write_tsv(run / "targets" / "target_audit.tsv", rows)
    if not all_ok:
        LOG.warning(
            "t0_audit flagged stereochemistry issues on >=1 raw AF3 target (see %s)",
            run / "targets" / "target_audit.tsv",
        )
        if not getattr(args, "warn_only", False):
            return 2
    else:
        LOG.info("t0_audit PASSED 100%% across all %d covalent targets", len(rows))
    return 0


def cmd_t0_build_rfd4_cif(args: argparse.Namespace) -> int:
    """Build AtomWorks annotated mmCIF for Arm A (RFD4-Proteina) + run check_annotated_cif.py."""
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

    in_cif = Path(args.in_cif)
    out_cif = Path(args.out_cif)
    out_cif.parent.mkdir(parents=True, exist_ok=True)

    parsed = parse(str(in_cif), config=DISTILLATION)
    aa = as_atom_array_plus(parsed["assemblies"]["1"][0])
    ensure_annotations(aa, "is_protein", "is_ligand")

    # Add expandable binder chain B (60-100 aa; note Arm A RFD4 has no Ubiquitin-length bug)
    aa = insert_expandable_segment(
        aa,
        seg_min=int(args.min_len),
        seg_max=int(args.max_len),
        new_chain=True,
        new_chain_id="B",
        new_chain_type=ChainType.POLYPEPTIDE_L,
    )
    ensure_annotations(aa, "is_protein", "is_ligand")

    target_prot = (aa.chain_id == "A") & aa.is_protein
    target_bb = target_prot & np.isin(aa.atom_name, ["N", "CA", "C", "O"]) & np.isfinite(aa.coord).all(axis=1)
    glycan_heavy = aa.is_ligand & (aa.element != "H") & np.isfinite(aa.coord).all(axis=1)
    assert target_bb.any(), "No target protein backbone atoms found"
    assert glycan_heavy.any(), "No covalent glycan ligand heavy atoms found"

    # Sequence conditioning on arm2 + glycan (binder chain B stays unknown/generated)
    C_SEQ.set_annotation_from_ground_truth(aa, target_prot | glycan_heavy)

    # Coordinate conditioning: C_CRDGRP=1 on protein backbone, C_CRD (absolute) on glycan heavy atoms
    # Order matters: C_CRD must be set BEFORE C_CRDGRP when group 0 (absolute) is present.
    if args.coord_mode == "split_crdgrp_crd":
        C_CRD.set_annotation_from_ground_truth(aa, glycan_heavy)
        crd_groups = np.full(aa.array_length(), -1, dtype=np.int64)
        crd_groups[target_bb] = 1
        crd_groups[glycan_heavy] = 0
        C_CRDGRP.set_annotation(aa, crd_groups)
    elif args.coord_mode == "unified_crdgrp":
        C_CRD.set_annotation(aa, np.zeros(aa.array_length(), dtype=bool))
        crd_groups = np.full(aa.array_length(), -1, dtype=np.int64)
        crd_groups[target_bb | glycan_heavy] = 1
        C_CRDGRP.set_annotation(aa, crd_groups)
    else:
        C_CRD.set_annotation_from_ground_truth(aa, target_bb | glycan_heavy)

    # Hotspots >= 75% on conserved proximal NAG1(C), NAG2(D), FUC(E), BMA(F), MAN(G,H) + inner branch (I)
    # Plus <=2 flanking Sushi4 rim tip atoms (163=UniProt 598, 187=UniProt 622); OMIT N624 (189) & bare floor (188,191-193)
    proximal_chains = ["C", "D", "E", "F", "G", "H", "I"]
    sugar_hot_atoms = ["O7", "N2", "O2", "O3", "O4", "O6"]
    hot_sugar = glycan_heavy & np.isin(aa.chain_id, proximal_chains) & np.isin(aa.atom_name, sugar_hot_atoms)
    # Select 2 rim tip atoms total (1 on res 163, 1 on res 187)
    hot_rim = np.zeros(aa.array_length(), dtype=bool)
    for rim_res in ARM2_RIM_RES:
        m_res = target_prot & (aa.res_id == rim_res) & (~np.isin(aa.atom_name, ["N", "CA", "C", "O"]))
        idxs = np.flatnonzero(m_res)
        if len(idxs) > 0:
            hot_rim[idxs[-1]] = True  # single outermost sidechain tip atom

    hot_all = hot_sugar | hot_rim
    n_sug_hot = int(hot_sugar.sum())
    n_rim_hot = int(hot_rim.sum())
    sug_frac = n_sug_hot / max(1, n_sug_hot + n_rim_hot)
    assert sug_frac >= 0.75 and n_rim_hot <= 2, f"Hotspot ratio violation: sugar={n_sug_hot} rim={n_rim_hot}"
    C_HOT.set_annotation(aa, hot_all)
    C_IDX.set_annotation(aa, np.ones(aa.array_length(), dtype=bool))
    sync_index_groups(aa, preserve_manual_edits=True)

    to_cif_file(
        aa,
        str(out_cif),
        save_standard_annotations=True,
        chain_disambiguation="chain_iid",
    )
    LOG.info(
        "t0_build_rfd4_cif wrote %s (coord_mode=%s, target_bb=%d, glycan_atoms=%d, hot_sugar=%d [%.1f%%], hot_rim=%d)",
        out_cif, args.coord_mode, int(target_bb.sum()), int(glycan_heavy.sum()),
        n_sug_hot, 100.0 * sug_frac, n_rim_hot,
    )
    return 0


def cmd_t0_build_boltzgen_yaml(args: argparse.Namespace) -> int:
    """Write BoltzGen v0.3.2 YAML specs for arm2 + glycoform (60..72 and 77..100; 73-76 banned)."""
    run = Path(args.run)
    gf = args.glycoform
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    arm2_seq = (run / "targets" / "arm2_436_650.fasta").read_text().splitlines()[1].strip()
    cif_path = run / "targets" / "af3_out" / f"arm2_{gf.lower()}" / f"arm2_{gf.lower()}_model.cif"
    assert cif_path.exists(), f"Missing target CIF {cif_path}"

    # Non-binding: CTLD (1..138) + bare pocket floor (188,189,191,192,193)
    not_binding_str = "1..138,188,189,191,192,193"
    binding_str = ",".join(str(x) for x in ARM2_RIM_RES)

    # 1) Explicit CCD + covalent bond + leaving_atoms YAML (60..72 and 77..100)
    for tag, lo, hi in (("short_60_72", 60, 72), ("long_77_100", 77, 100)):
        spec = gb.build_boltzgen_glyco_dict(
            arm2_seq,
            ARM2_N_POS,
            gf,
            lo,
            hi,
            binding_res=binding_str,
            not_binding_res=not_binding_str,
        )
        # Also mark glycan chains C.. as binding
        nodes = gb.GLYCOFORM_TREES[gf]
        cmap = gb._chain_ids_for_tree(nodes)
        for ent in spec["entities"]:
            if "ligand" in ent and ent["ligand"]["id"] in cmap.values():
                ent["ligand"]["binding_types"] = "binding"
        (out_dir / f"boltzgen_{gf.lower()}_{tag}_ccd.yaml").write_text(gb._dump_yaml(spec), encoding="utf-8")

        # 2) File-based CIF YAML (including chain A + all glycan chains C.., binding on stem sugars ONLY)
        gly_chains = [cmap[n.node_id] for n in nodes]
        stem_chains = [cmap[n.node_id] for n in nodes if n.node_id in {"R1", "R2", "R_FUC", "R3"}]
        file_spec: dict[str, Any] = {
            "entities": [
                {"protein": {"id": "B", "sequence": f"{lo}..{hi}"}},
                {
                    "file": {
                        "path": str(cif_path),
                        "include": [{"chain": {"id": "A"}}] + [{"chain": {"id": ch}} for ch in gly_chains],
                        "binding_types": [
                            {"chain": {"id": "A", "binding": binding_str, "not_binding": not_binding_str}},
                        ] + [{"chain": {"id": ch, "binding": "all"}} for ch in stem_chains],
                    }
                },
            ]
        }
        (out_dir / f"boltzgen_{gf.lower()}_{tag}_cif.yaml").write_text(gb._dump_yaml(file_spec), encoding="utf-8")

    LOG.info("t0_build_boltzgen_yaml wrote 4 BoltzGen YAMLs for %s to %s", gf, out_dir)
    return 0


# ---------------- Stage D0: Dry-Run Extraction, LigandMPNN, & Scoring ----------------
def _write_clean_complex_pdb_with_sugars(
    cif_path: Path,
    out_pdb: Path,
    expected_target_len: int,
    s4_crop_pdb: Path | None = None,
) -> tuple[str, int]:
    """Convert generated CIF (RFD4, BoltzGen, or RFD3) into clean PDB with Chain A=target, B=binder, C..=HETATM sugars.

    If `s4_crop_pdb` is given and target length is 215 (arm2 436-650), also writes a Sushi4-cropped
    (residues 139..201 -> 1..63) complex PDB for exact 63-aa target-aligned `glyco_core_rmsd`.
    """
    import gzip
    import io
    import biotite.structure as bs
    import biotite.structure.io as bsio
    import biotite.structure.io.pdbx as pdbx

    if str(cif_path).lower().endswith(".cif.gz"):
        with gzip.open(cif_path, "rb") as gz:
            cf = pdbx.CIFFile.read(io.TextIOWrapper(gz, encoding="utf-8"))
        arr = pdbx.get_structure(cf, model=1)
    else:
        arr = bsio.load_structure(str(cif_path))
    if isinstance(arr, bs.AtomArrayStack):
        arr = arr[0]
    arr = arr[arr.element != "H"]

    # Identify protein chains vs sugar ligand chains
    chains = list(dict.fromkeys(str(c) for c in arr.chain_id))
    prot_chains: list[tuple[str, int, str]] = []
    sugar_atoms_list = []
    for ch in chains:
        sub = arr[arr.chain_id == ch]
        starts = bs.get_residue_starts(sub, add_exclusive_stop=True)
        res_names = [str(sub.res_name[s0]) for s0 in starts[:-1]]
        if all(rn in AA3_TO_1 for rn in res_names) and len(res_names) >= 20:
            seq = "".join(AA3_TO_1[rn] for rn in res_names)
            prot_chains.append((ch, len(res_names), seq))
        elif any(rn in gb.SUGAR_CCDS for rn in res_names):
            sugar_atoms_list.append(sub)

    if len(prot_chains) < 2:
        raise ValueError(f"{cif_path}: expected >=2 protein chains, found {len(prot_chains)}")

    # Target is the chain matching expected_target_len (215 for arm2, 63 for Sushi4); binder is the other
    prot_chains.sort(key=lambda x: abs(x[1] - expected_target_len))
    tgt_ch, tgt_len, _ = prot_chains[0]
    bnd_ch, bnd_len, bnd_seq = prot_chains[1]

    def _build_lines(tgt_sub, bnd_sub, sugars, tgt_slice: tuple[int, int] | None = None) -> list[str]:
        out_lines: list[str] = []
        serial = 0

        def _emit_chain(sub_arr, new_ch: str, is_het: bool, rslice: tuple[int, int] | None = None) -> None:
            nonlocal serial
            starts = bs.get_residue_starts(sub_arr, add_exclusive_stop=True)
            rec = "HETATM" if is_het else "ATOM  "
            r_pairs = list(zip(starts[:-1], starts[1:]))
            if rslice is not None:
                r_pairs = r_pairs[rslice[0] : rslice[1]]
            for r_idx, (s0, s1) in enumerate(r_pairs, 1):
                for k in range(s0, s1):
                    serial += 1
                    aname = str(sub_arr.atom_name[k]).strip()
                    afmt = f" {aname:<3s}" if len(aname) < 4 else aname[:4]
                    rname = str(sub_arr.res_name[k]).strip()
                    el = str(sub_arr.element[k]).strip() or aname[0]
                    x, y, z = sub_arr.coord[k]
                    out_lines.append(
                        f"{rec}{serial % 100000:5d} {afmt} {rname:>3s} {new_ch}{r_idx:4d}    "
                        f"{float(x):8.3f}{float(y):8.3f}{float(z):8.3f}  1.00 30.00          {el:>2s}"
                    )

        _emit_chain(tgt_sub, "A", False, rslice=tgt_slice)
        _emit_chain(bnd_sub, "B", False)
        for idx, s_arr in enumerate(sugars):
            _emit_chain(s_arr, chr(ord("C") + idx), True)
        out_lines.append("END")
        return out_lines

    tgt_arr = arr[arr.chain_id == tgt_ch]
    bnd_arr = arr[arr.chain_id == bnd_ch]
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("\n".join(_build_lines(tgt_arr, bnd_arr, sugar_atoms_list)) + "\n", encoding="utf-8")

    if s4_crop_pdb is not None:
        s4_crop_pdb.parent.mkdir(parents=True, exist_ok=True)
        # arm2 (436..650) -> Sushi4 (574..636) is 0-based [138, 201)
        s4_slice = (S4_LO - ARM2_LO, S4_HI - ARM2_LO + 1) if tgt_len == (ARM2_HI - ARM2_LO + 1) else None
        s4_crop_pdb.write_text(
            "\n".join(_build_lines(tgt_arr, bnd_arr, sugar_atoms_list, tgt_slice=s4_slice)) + "\n",
            encoding="utf-8",
        )
    return bnd_seq, bnd_len


def _run_ligandmpnn_on_pdb(pdb_path: Path, bnd_len: int, out_dir: Path, n_samples: int = 12) -> list[tuple[float, str]]:
    """Run LigandMPNN (explicit sugar HETATM atom context, omit CP, bias A:-0.5) on binder chain B."""
    fa = out_dir / "seqs" / f"{pdb_path.stem}.fa"
    if not fa.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        seed = zlib.crc32(pdb_path.stem.encode()) % 100000
        ts_cmd = os.environ.get("TS", "taskset -c 16-47,112-143").split()
        red = " ".join(f"B{i}" for i in range(1, bnd_len + 1))
        cmd = [
            "bash", "-c", f'cd {MPNN_DIR} && exec "$@"', "_",
            "flock", "-s", "<DATA_ROOT>/tmp/gpu.lock", *ts_cmd,
            PY_MPNN, "run.py",
            "--model_type", "ligand_mpnn",
            "--checkpoint_ligand_mpnn", LIG_MPNN_WT,
            "--seed", str(seed),
            "--pdb_path", str(pdb_path),
            "--out_folder", str(out_dir),
            "--redesigned_residues", red,
            "--ligand_mpnn_use_atom_context", "1",
            "--omit_AA", "CP",
            "--bias_AA", "C:-100,P:-100,A:-0.5",
            "--number_of_batches", str(max(1, n_samples // 4)),
            "--batch_size", "4",
            "--temperature", "0.15",
        ]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="2")
        subprocess.run(cmd, env=env, check=True, capture_output=True, text=True)

    # Parse FASTA scores (skip native record 0)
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
        # Chain B is second protein chain
        b_seq = parts[1] if len(parts) >= 2 else parts[-1]
        out.append((conf, b_seq))
    out.sort(key=lambda x: -x[0])
    return out


def cmd_d0_mpnn_and_prep(args: argparse.Namespace) -> int:
    """Convert generated dry-run CIFs across ready arms, run LigandMPNN, filter, and prep AF3 + Boltz-2 inputs."""
    run = Path(args.run)
    d0 = run / "dryrun"
    gf = args.glycoform
    pdbs_dir = d0 / "complex_pdbs"
    mpnn_dir = d0 / "mpnn"
    s4_fasta = run / "targets" / "sushi4_574_636.fasta"
    s4_seq = s4_fasta.read_text().splitlines()[1].strip()
    msa_json = Path(args.msa_json)

    arm_sources: list[tuple[str, Path, str]] = []
    # Arm A: RFD4
    rfd4_dir = d0 / "armA_rfd4" / "out" / "inference_samples"
    if rfd4_dir.exists():
        for cif in sorted(rfd4_dir.rglob("*_generated.cif"))[: int(args.max_bb_per_arm)]:
            arm_sources.append(("A_rfd4", cif, f"rfd4_{cif.parent.name}"))
    # Arm B: RFD3 (if generated)
    rfd3_dir = d0 / "armB_rfd3" / "out"
    if rfd3_dir.exists():
        for idx, cif in enumerate(sorted(rfd3_dir.rglob("*.cif"))[: int(args.max_bb_per_arm)], 1):
            arm_sources.append(("B_rfd3", cif, f"rfd3_bb{idx:02d}"))
    # Arm C: BoltzGen
    bg_dir = d0 / "armC_boltzgen" / "out"
    if bg_dir.exists():
        # Prefer intermediate_designs_inverse_folded or final_ranked_designs
        bg_cifs = sorted((bg_dir / "intermediate_designs_inverse_folded").glob("*.cif")) if (bg_dir / "intermediate_designs_inverse_folded").exists() else []
        if not bg_cifs:
            bg_cifs = sorted(p for p in bg_dir.rglob("*.cif") if "fold_out" not in str(p))
        for idx, cif in enumerate(bg_cifs[: int(args.max_bb_per_arm)], 1):
            arm_sources.append(("C_boltzgen", cif, f"bg_bb{idx:02d}"))

    if not arm_sources:
        raise RuntimeError(f"No generated CIFs found under {d0}/arm*")

    design_rows: list[dict[str, Any]] = []
    s4_pdbs_dir = d0 / "s4_design_pdbs"
    for arm, cif_path, bb_id in arm_sources:
        pdb_path = pdbs_dir / f"{bb_id}.pdb"
        s4_pdb_path = s4_pdbs_dir / f"{bb_id}.pdb"
        native_seq, bnd_len = _write_clean_complex_pdb_with_sugars(
            cif_path, pdb_path, expected_target_len=215, s4_crop_pdb=s4_pdb_path
        )
        LOG.info("d0_mpnn %s %s: len=%d pdb=%s", arm, bb_id, bnd_len, pdb_path.name)

        # Native co-designed tracks: RFD4-* (0 Cys) and BoltzIF (0 Cys/0 Pro/0 sequon)
        if arm == "A_rfd4":
            v = gb.validate_glyco_binder_seq(native_seq, "rfd4_raw")
            if v["seq_ok"]:
                design_rows.append({
                    "campaign_id": "N624-G01",
                    "cycle": "dryrun",
                    "arm": arm,
                    "target_glycoform": gf,
                    "source_backbone": bb_id,
                    "sequence_track": "rfd4_raw",
                    "design_id": f"{bb_id}_rfd4raw",
                    "binder_len": bnd_len,
                    "sequence": native_seq,
                    "cys_cnt": v["cys_cnt"],
                    "pro_cnt": v["pro_cnt"],
                    "sequon_cnt": v["sequon_cnt"],
                    "n_predicted_structures": 0,
                    "design_struct": str(s4_pdb_path),
                })
        elif arm == "C_boltzgen":
            v = gb.validate_glyco_binder_seq(native_seq, "boltzif")
            if v["seq_ok"]:
                design_rows.append({
                    "campaign_id": "N624-G01",
                    "cycle": "dryrun",
                    "arm": arm,
                    "target_glycoform": gf,
                    "source_backbone": bb_id,
                    "sequence_track": "boltzif",
                    "design_id": f"{bb_id}_boltzif",
                    "binder_len": bnd_len,
                    "sequence": native_seq,
                    "cys_cnt": v["cys_cnt"],
                    "pro_cnt": v["pro_cnt"],
                    "sequon_cnt": v["sequon_cnt"],
                    "n_predicted_structures": 0,
                    "design_struct": str(s4_pdb_path),
                })

        # LigandMPNN track (2 clean seqs per backbone)
        mpnn_cands = _run_ligandmpnn_on_pdb(pdb_path, bnd_len, mpnn_dir / bb_id, n_samples=12)
        seen_s: set[str] = set()
        kept = 0
        for conf, seq in mpnn_cands:
            if seq in seen_s or len(seq) != bnd_len:
                continue
            seen_s.add(seq)
            v = gb.validate_glyco_binder_seq(seq, "ligandmpnn", max_ala_frac=0.25)
            if not v["seq_ok"]:
                continue
            kept += 1
            design_rows.append({
                "campaign_id": "N624-G01",
                "cycle": "dryrun",
                "arm": arm,
                "target_glycoform": gf,
                "source_backbone": bb_id,
                "sequence_track": "ligandmpnn",
                "design_id": f"{bb_id}_lmpnn{kept}",
                "binder_len": bnd_len,
                "sequence": seq,
                "cys_cnt": v["cys_cnt"],
                "pro_cnt": v["pro_cnt"],
                "sequon_cnt": v["sequon_cnt"],
                "n_predicted_structures": 0,
                "design_struct": str(s4_pdb_path),
            })
            if kept >= int(args.seqs_per_bb):
                break
        LOG.info("d0_mpnn %s: kept %d/%d LigandMPNN seqs", bb_id, kept, len(mpnn_cands))

    designs_tsv = d0 / "designs.tsv"
    gb.write_tsv(designs_tsv, design_rows, gb.LINEAGE_COLS + ["design_struct"])

    # Prep Oracle-1 (Sushi4 + A3G0F AF3), Oracle-2 (bare Sushi4 AF3), and 1 Boltz-2 covalent cross-oracle smoke test
    o1_in = d0 / "af3_glyco_in"
    o2_in = d0 / "af3_bare_in"
    b2_in = d0 / "boltz2_smoke_in"
    for p in (o1_in, o2_in, b2_in):
        p.mkdir(parents=True, exist_ok=True)

    for row in design_rows:
        did = str(row["design_id"])
        bseq = str(row["sequence"])
        j1 = gb.build_af3_glyco_json(
            name=did.lower(), target_seq=s4_seq, target_n624_1based=S4_N_POS,
            glycoform=gf, binder_seq=bseq, target_msa_json=msa_json, seed=1,
        )
        (o1_in / f"{did.lower()}.json").write_text(json.dumps(j1), encoding="utf-8")

        j2 = gb.build_af3_glyco_json(
            name=f"{did.lower()}_bare", target_seq=s4_seq, target_n624_1based=S4_N_POS,
            glycoform=None, binder_seq=bseq, target_msa_json=msa_json, seed=1,
        )
        (o2_in / f"{did.lower()}_bare.json").write_text(json.dumps(j2), encoding="utf-8")

    # 1 Boltz-2 covalent smoke YAML on the first LigandMPNN design
    first_row = next((r for r in design_rows if r["sequence_track"] == "ligandmpnn"), design_rows[0])
    b2_yml = gb.build_boltz2_glyco_yaml(s4_seq, S4_N_POS, gf, binder_seq=str(first_row["sequence"]))
    (b2_in / f"{first_row['design_id']}.yaml").write_text(str(b2_yml), encoding="utf-8")

    LOG.info(
        "d0_mpnn_and_prep wrote %d designs (%d AF3 glyco + %d AF3 bare + 1 Boltz-2 smoke YAML)",
        len(design_rows), len(design_rows), len(design_rows),
    )
    return 0


def cmd_d0_merge_scores(args: argparse.Namespace) -> int:
    """Merge Oracle-1 glyco AF3, Oracle-2 bare AF3, and Boltz-2 smoke test into dryrun_summary.tsv."""
    run = Path(args.run)
    d0 = run / "dryrun"
    o1_rows = gb.read_tsv(d0 / "oracle1_glyco_scored.tsv")
    o2_map = {r["design_id"]: r for r in gb.read_tsv(d0 / "oracle2_bare_scored.tsv")}

    # Check Boltz-2 smoke output (if present)
    b2_conf_map: dict[str, float] = {}
    b2_out = d0 / "boltz2_smoke_out"
    if b2_out.exists():
        for cj in b2_out.rglob("confidence_*_model_0.json"):
            did = cj.parent.name
            try:
                dat = json.loads(cj.read_text())
                b2_conf_map[did] = float(dat.get("iptm", dat.get("complex_plddt", 0.0)))
            except Exception:
                pass

    merged: list[dict[str, Any]] = []
    for r1 in o1_rows:
        did = r1["design_id"]
        r2 = o2_map.get(did, {})
        row: dict[str, Any] = dict(r1)
        g_iptm = float(r1["glyco_ipTM"]) if r1.get("glyco_ipTM") not in ("", None) else 0.0
        g_ipsae = float(r1["glyco_ipSAE_total"]) if r1.get("glyco_ipSAE_total") not in ("", None) else 0.0
        b_iptm = float(r2["bare_ipTM"]) if r2.get("bare_ipTM") not in ("", None) else 0.0
        b_ipsae = float(r2["bare_ipSAE"]) if r2.get("bare_ipSAE") not in ("", None) else 0.0
        row["bare_ipTM"] = b_iptm
        row["bare_ipSAE"] = b_ipsae
        row["bare_nc45"] = r2.get("bare_nc45", "")
        row["delta_ipTM"] = g_iptm - b_iptm
        row["delta_ipSAE"] = g_ipsae - b_ipsae
        if did in b2_conf_map:
            row["cross_glyco_ipTM"] = b2_conf_map[did]
        gates = gb.evaluate_glyco_gates(row)
        row.update(gates)
        merged.append(row)

    gb.write_tsv(d0 / "dryrun_summary.tsv", merged, gb.SCORE_COLS)
    LOG.info("d0_merge_scores wrote %d merged rows to %s (boltz2_smoke=%s)", len(merged), d0 / "dryrun_summary.tsv", b2_conf_map)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=1)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("t0_prep")
    p1.add_argument("--run", required=True)
    p1.add_argument("--msa-json", default=DEFAULT_MSA_JSON)
    p1.add_argument("--glycoforms", default="A1G0F,A3G0F,A4G2F")
    p1.set_defaults(func=cmd_t0_prep)

    p2 = sub.add_parser("t0_audit")
    p2.add_argument("--run", required=True)
    p2.add_argument("--glycoforms", default="A1G0F,A3G0F,A4G2F")
    p2.add_argument("--warn-only", action="store_true", help="Log strict audit TSV without halting dry run")
    p2.set_defaults(func=cmd_t0_audit)

    p3 = sub.add_parser("t0_build_rfd4_cif")
    p3.add_argument("--in-cif", required=True)
    p3.add_argument("--out-cif", required=True)
    p3.add_argument("--min-len", type=int, default=60)
    p3.add_argument("--max-len", type=int, default=100)
    p3.add_argument("--coord-mode", choices=["split_crdgrp_crd", "unified_crdgrp", "all_crd"], default="split_crdgrp_crd")
    p3.set_defaults(func=cmd_t0_build_rfd4_cif)

    p4 = sub.add_parser("t0_build_boltzgen_yaml")
    p4.add_argument("--run", required=True)
    p4.add_argument("--glycoform", default="A3G0F")
    p4.add_argument("--out-dir", required=True)
    p4.set_defaults(func=cmd_t0_build_boltzgen_yaml)

    p5 = sub.add_parser("d0_mpnn_and_prep")
    p5.add_argument("--run", required=True)
    p5.add_argument("--glycoform", default="A3G0F")
    p5.add_argument("--msa-json", default=DEFAULT_MSA_JSON)
    p5.add_argument("--max-bb-per-arm", type=int, default=5)
    p5.add_argument("--seqs-per-bb", type=int, default=2)
    p5.set_defaults(func=cmd_d0_mpnn_and_prep)

    p6 = sub.add_parser("d0_merge_scores")
    p6.add_argument("--run", required=True)
    p6.set_defaults(func=cmd_d0_merge_scores)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ [n624_glyco_p1] %(message)s")
    logging.Formatter.converter = time.gmtime
    gb.seed_everything(args.seed)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
