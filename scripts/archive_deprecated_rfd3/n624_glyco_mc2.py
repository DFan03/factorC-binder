#!/usr/bin/env python3
"""Stage-2 Run-2 (N624-G01 MC2) Glyco-Epitope Orchestrator (Track 2A Polish + Track 2B Fresh).

Scope (2026-11-24 user decision: BoltzGen & Boltz-2 discarded from Run 2):
- Track 2A: Polish 4 MC1 leads via 2-cycle `AF3 <-> LigandMPNN` (testing full-seq LigandMPNN &
  pocket-preserved exterior SolubleMPNN) + `tmol 0.2.0` relax + Python SC + Oracle 4/5 + ReGlyco.
- Track 2B: `50` RFD4 (`25` `high/midpeak` plain + `25` `high/midpeak` step-30 clean-pred beam) +
  `10` RFD3 (`.cif.gz` native) = `60` BBs on composite Sushi4 rim (3-5 res) + proximal stem.
- Optional finalist concordance via `Chai-1` (`scores.model_idx_0.npz`); zero BoltzGen / zero Boltz-2.
"""
from __future__ import annotations

import argparse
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
from typing import Any, Callable, Mapping, Sequence

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import n624_glyco_bench as gb  # noqa: E402
import n624_glyco_phase1 as p1  # noqa: E402
import n624_glyco_physics as gp  # noqa: E402

LOG = logging.getLogger("n624_glyco_mc2")

SOL_MPNN_WT = "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/solublempnn_v_48_020.pt"
SC_MPNN_WT = "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_sc_v_32_002_16.pt"
LIG_MPNN_WT = p1.LIG_MPNN_WT
MPNN_DIR = p1.MPNN_DIR
PY_MPNN = p1.PY_MPNN

# Composite Sushi4 rim around N624 (arm2 1-based N624 = 189; Sushi4 574..636 = arm2 139..201).
# 5 proximal rim residues flanking N624 without touching the bare pocket floor (188,189,191,192,193).
ARM2_COMPOSITE_RIM_RES: tuple[int, ...] = (185, 186, 187, 190, 194)

STEM_NOFUC_CHAINS: tuple[str, ...] = ("C", "D", "F")
STEM_FUC_CHAINS: tuple[str, ...] = ("C", "D", "E", "F")
OUTER_CHAINS_BY_GF: dict[str, tuple[str, ...]] = {
    "A3G0F": ("G", "H", "I", "J", "K"),
    "A4G2F": ("G", "H", "I", "J", "K", "L", "M", "N"),
}
ALL_CHAINS_BY_GF: dict[str, tuple[str, ...]] = {
    "A3G0F": ("C", "D", "E", "F", "G", "H", "I", "J", "K"),
    "A4G2F": ("C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N"),
}

# Off-target Factor C N-glycosylation decoy windows (UniProt mature numbering in 994-aa Factor C):
# N523 in CTLD (473..573, 101 aa; N523 -> 1-based pos 51) and N767 in Sushi5/linker (717..817, 101 aa; N767 -> pos 51).
DECOY_SITES: dict[str, tuple[int, int, int]] = {
    "N523": (473, 573, 523),
    "N767": (717, 817, 767),
}

TRACK2A_DEFAULT_LEADS: tuple[str, ...] = (
    "a_a4g2f_stem_nofuc_bb02_s1_1",
    "a_a4g2f_stem_fuc_bb02_s1_2",
    "a_a3g0f_stem_fuc_bb02_s1_1",
    "b_a3g0f_stem_fuc_bb05_s2_2",
)

MC2_EXTRA_COLS: list[str] = [
    "track",
    "hotspot_mode",
    "sc_python",
    "tmol_E_int_glyco",
    "tmol_E_int_bare",
    "delta_e_tmol",
    "biotite_dSASA",
    "tmol_E_per_dSASA_x100",
    "post_relax_stereo_ok",
    "reglyco_v2_frac17",
    "reglyco_v2_median_mind",
    "reglyco_pass",
    "chai1_glyco_ipTM",
    "chai1_bare_ipTM",
    "chai1_delta_ipTM",
    "o4_a1g0f_iptm",
    "o4_a3g0f_iptm",
    "o4_a4g2f_iptm",
    "o4_a3g0_iptm",
    "breadth_class",
    "decoy_n523_iptm",
    "decoy_n767_iptm",
    "histag_seq_ok",
    "histag_pass",
    "tier",
    "tier1_pass",
    "tier2_pass",
]


# ---------------- 1. Pocket-Preserved Track S2 & MPNN Helpers ----------------
def pocket_res_1based_from_pdb(pdb_path: Path, cutoff: float = 6.0) -> set[int]:
    """Return 1-based Chain B residue numbers having any heavy atom within `cutoff` A of non-B atoms."""
    b_atoms: list[tuple[int, float, float, float]] = []
    other_atoms: list[tuple[float, float, float]] = []
    for ln in pdb_path.read_text(encoding="utf-8").splitlines():
        if not ln.startswith(("ATOM  ", "HETATM")):
            continue
        el = ln[76:78].strip().upper()
        aname = ln[12:16].strip()
        if el == "H" or (not el and aname.startswith("H")):
            continue
        ch = ln[21]
        x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
        if ch == "B":
            b_atoms.append((int(ln[22:26]), x, y, z))
        else:
            other_atoms.append((x, y, z))
    cut2 = cutoff * cutoff
    pocket: set[int] = set()
    for rnum, bx, by, bz in b_atoms:
        if rnum in pocket:
            continue
        for ox, oy, oz in other_atoms:
            if (bx - ox) ** 2 + (by - oy) ** 2 + (bz - oz) ** 2 <= cut2:
                pocket.add(rnum)
                break
    return pocket


def prepare_pocket_preserved_pdb(
    pdb_in: Path,
    pdb_out: Path,
    pocket_res_1based: set[int],
    new_seq: str | None = None,
) -> dict[str, int]:
    """Prepare Chain B PDB for SolubleMPNN exterior redesign preserving valid fixed pocket sidechains.

    Handles both holo/packed complexes AND raw backbones safely:
    - Residues in `pocket_res_1based`:
      * When `new_seq is None` OR `pdb_in`'s residue name already matches `new_seq[rnum-1]`
        (e.g., holo AF3 complex or LigandMPNN sidechain-packed `s1_kept[0]` PDB): KEEP ALL heavy atoms
        (full sidechain coordinates preserved!).
      * When `new_seq` is supplied and differs from `pdb_in`'s raw residue name (e.g., poly-Gly/Ala
        RFD3 or raw RFD4 Cys/Pro backbone fallback): mutate pocket residue name to `new_seq[rnum-1]`
        keeping backbone (`N,CA,C,O` + `CB` if non-Gly) so no raw poly-Gly/Cys/Pro leaks.
    - Exterior residues (`rnum not in pocket_res_1based`): strip to backbone (`N,CA,C,O,CB`) and
      update residue name if `new_seq` is supplied.
    - All non-Chain-B atoms (target protein + HETATM sugars): preserved verbatim.
    """
    aa1_to_3 = {v: k for k, v in p1.AA3_TO_1.items()}
    lines_out: list[str] = []
    n_pocket_sc_kept = 0
    n_pocket_mutated = 0
    n_ext_sc_stripped = 0
    bb_set = {"N", "CA", "C", "O", "CB"}
    mutated_pocket_res: set[int] = set()

    for ln in pdb_in.read_text(encoding="utf-8").splitlines():
        if ln.startswith("ATOM  ") and len(ln) >= 54 and ln[21] == "B":
            aname = ln[12:16].strip()
            rnum = int(ln[22:26])
            cur_aa3 = ln[17:20].strip()
            target_aa3 = (
                aa1_to_3[new_seq[rnum - 1]]
                if (new_seq is not None and 1 <= rnum <= len(new_seq))
                else cur_aa3
            )
            if rnum in pocket_res_1based:
                if target_aa3 == cur_aa3:
                    # Matching holo/packed pocket: preserve full sidechain heavy atoms!
                    if aname not in bb_set:
                        n_pocket_sc_kept += 1
                    lines_out.append(ln)
                else:
                    # Raw backbone mismatch (e.g. poly-Gly/Cys/Pro): mutate to s1_kept[0] pocket identity cleanly
                    mutated_pocket_res.add(rnum)
                    if aname not in bb_set:
                        continue
                    if target_aa3 == "GLY" and aname == "CB":
                        continue
                    lines_out.append(f"{ln[:17]}{target_aa3:>3s}{ln[20:]}")
            else:
                if aname not in bb_set:
                    n_ext_sc_stripped += 1
                    continue
                if target_aa3 == "GLY" and aname == "CB":
                    continue
                lines_out.append(f"{ln[:17]}{target_aa3:>3s}{ln[20:]}" if new_seq is not None else ln)
        else:
            lines_out.append(ln)

    n_pocket_mutated = len(mutated_pocket_res)
    pdb_out.parent.mkdir(parents=True, exist_ok=True)
    pdb_out.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    return {
        "n_pocket_residues": len(pocket_res_1based),
        "n_pocket_sc_atoms_kept": n_pocket_sc_kept,
        "n_pocket_residues_mutated": n_pocket_mutated,
        "n_exterior_sc_atoms_stripped": n_ext_sc_stripped,
    }


def _build_mpnn_cmd(
    pdb_path: Path,
    red_res_1based: Sequence[int],
    out_dir: Path,
    *,
    model_type: str,
    checkpoint: str,
    seed: int,
    fixed_res_1based: Sequence[int] | None = None,
    n_samples: int = 16,
    temperature: float = 0.15,
    bias_aa: str = "C:-100,P:-100,A:-1.0",
    use_atom_context: bool = True,
    pack_side_chains: bool = False,
    sc_checkpoint: str = SC_MPNN_WT,
) -> list[str]:
    """Build deterministic LigandMPNN/SolubleMPNN CLI command with verified `--fixed_residues` flag."""
    if fixed_res_1based and (set(red_res_1based) & set(fixed_res_1based)):
        raise ValueError("red_res_1based and fixed_res_1based must be disjoint")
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
        "--temperature", f"{temperature:.2f}",
    ]
    if fixed_res_1based:
        cmd.extend(["--fixed_residues", " ".join(f"B{i}" for i in fixed_res_1based)])
    if model_type == "ligand_mpnn" and use_atom_context:
        cmd.extend(["--ligand_mpnn_use_atom_context", "1"])
    if pack_side_chains and sc_checkpoint:
        cmd.extend(["--pack_side_chains", "1", "--checkpoint_path_sc", sc_checkpoint, "--number_of_packs_per_design", "1"])
    return cmd


def _run_mpnn_batch(
    pdb_path: Path,
    red_res_1based: list[int],
    out_dir: Path,
    *,
    model_type: str,
    checkpoint: str,
    fixed_res_1based: list[int] | None = None,
    n_samples: int = 16,
    temperature: float = 0.15,
    bias_aa: str = "C:-100,P:-100,A:-1.0",
    pack_side_chains: bool = False,
) -> list[tuple[float, str, Path | None]]:
    """Run LigandMPNN or SolubleMPNN and return sorted `(overall_confidence, chain_B_seq, packed_pdb_or_None)`."""
    fa = out_dir / "seqs" / f"{pdb_path.stem}.fa"
    can_pack = bool(pack_side_chains and Path(SC_MPNN_WT).exists())
    if not fa.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        seed = zlib.crc32(f"{pdb_path.stem}_{model_type}_{temperature:.2f}".encode()) % 100000
        cmd = _build_mpnn_cmd(
            pdb_path,
            red_res_1based,
            out_dir,
            model_type=model_type,
            checkpoint=checkpoint,
            seed=seed,
            fixed_res_1based=fixed_res_1based,
            n_samples=n_samples,
            temperature=temperature,
            bias_aa=bias_aa,
            pack_side_chains=can_pack,
        )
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

    out: list[tuple[float, str, Path | None]] = []
    for idx, (h, seq_all) in enumerate(recs[1:], 1):
        m = re.search(r"overall_confidence=([-+]?\d*\.?\d+)", h)
        conf = float(m.group(1)) if m else 0.0
        parts = seq_all.split(":")
        b_seq = parts[1] if len(parts) >= 2 else parts[-1]
        m_id = re.search(r"id=(\d+)", h)
        sid = int(m_id.group(1)) if m_id else idx
        cand_packed = out_dir / "packed" / f"{pdb_path.stem}_packed_{sid}_1.pdb"
        cand_bb = out_dir / "backbones" / f"{pdb_path.stem}_{sid}.pdb"
        packed_p = cand_packed if cand_packed.exists() else (cand_bb if cand_bb.exists() else None)
        out.append((conf, b_seq, packed_p))
    out.sort(key=lambda x: -x[0])
    return out


def _run_mpnn_with_sequon_rescue(
    pdb_path: Path,
    red_res_1based: list[int],
    out_dir: Path,
    *,
    bnd_len: int,
    seen: set[str],
    target_n: int,
    model_type: str,
    checkpoint: str,
    fixed_res_1based: list[int] | None = None,
    n_samples: int = 32,
    temperature: float = 0.15,
    pack_side_chains: bool = False,
    max_ala_frac: float = 0.25,
) -> list[tuple[str, dict[str, Any], Path | None, str]]:
    """Run Pass-1 MPNN (C:-100,P:-100,A:-1.0) and auto-trigger Pass-2 Sequon-Rescue (N:-2.5) if < target_n pass.

    Returns list of `(seq, validation_dict, packed_pdb_or_None, mpnn_mode)` where `mpnn_mode` is
    `"standard"` for Pass-1 hits or `"fallback_n_bias"` for Pass-2 hits.
    """
    kept: list[tuple[str, dict[str, Any], Path | None, str]] = []

    def _collect(cands: Sequence[tuple[float, str, Path | None]], mode_tag: str) -> None:
        for _, seq, packed_p in cands:
            if len(kept) >= target_n:
                break
            if seq in seen or len(seq) != bnd_len:
                continue
            v = gb.validate_glyco_binder_seq(seq, "ligandmpnn", max_ala_frac=max_ala_frac)
            if not v["seq_ok"]:
                continue
            seen.add(seq)
            kept.append((seq, v, packed_p, mode_tag))

    cands1 = _run_mpnn_batch(
        pdb_path,
        red_res_1based,
        out_dir,
        model_type=model_type,
        checkpoint=checkpoint,
        fixed_res_1based=fixed_res_1based,
        n_samples=n_samples,
        temperature=temperature,
        bias_aa="C:-100,P:-100,A:-1.0",
        pack_side_chains=pack_side_chains,
    )
    _collect(cands1, "standard")

    if len(kept) < target_n:
        resc_dir = out_dir.parent / f"{out_dir.name}_resc"
        cands2 = _run_mpnn_batch(
            pdb_path,
            red_res_1based,
            resc_dir,
            model_type=model_type,
            checkpoint=checkpoint,
            fixed_res_1based=fixed_res_1based,
            n_samples=n_samples,
            temperature=temperature,
            bias_aa="C:-100,P:-100,A:-1.0,N:-2.5",
            pack_side_chains=pack_side_chains,
        )
        n_before = len(kept)
        _collect(cands2, "fallback_n_bias")
        LOG.info(
            "Sequon-rescue pass (%s -> %s): %d -> %d/%d valid seqs (N:-2.5)",
            pdb_path.stem, resc_dir.name, n_before, len(kept), target_n,
        )
    return kept


# ---------------- 2. RFD4 / RFD3 / BoltzGen Composite-Epitope Spec Builders ----------------
def build_rfd3_composite_specs(
    targets_dir: Path,
    glycoforms: Sequence[str] = ("A3G0F", "A4G2F"),
    rim_res: Sequence[int] = ARM2_COMPOSITE_RIM_RES,
) -> dict[str, Any]:
    """Build RFD3 dialect-2 JSON specs conditioned on composite Sushi4 rim (3-5 res) + proximal stem."""
    specs: dict[str, Any] = {}
    for gf in glycoforms:
        t_cif = targets_dir / "af3_out" / f"arm2_{gf.lower()}" / f"arm2_{gf.lower()}_model.cif"
        all_chains = ALL_CHAINS_BY_GF[gf]
        outer_chains = OUTER_CHAINS_BY_GF[gf]
        for hmode in ("STEM_FUC", "STEM_NOFUC"):
            key = f"{gf.lower()}_{hmode.lower()}"
            stem_chs = STEM_FUC_CHAINS if hmode == "STEM_FUC" else STEM_NOFUC_CHAINS
            hot_dict: dict[str, str] = {
                "C1": "O7,N2,O3",
                "D1": "O7,N2,O3,O6",
                "F1": "O2,O4",
            }
            if hmode == "STEM_FUC":
                hot_dict["E1"] = "O2,O3,O4"
            for r_id in rim_res:
                # Use "ALL" (not "TIP") so GLY rim residues (e.g., arm2 A190=GLY625) pass RFD3 validation cleanly
                hot_dict[f"A{int(r_id)}"] = "ALL"
            specs[key] = {
                "dialect": 2,
                "input": str(t_cif),
                "contig": "60-100,/0,A1-215",
                "ligand": ",".join(f"{ch}1" for ch in all_chains),
                "infer_ori_strategy": "hotspots",
                "is_non_loopy": True,
                "select_hotspots": hot_dict,
                "select_partially_buried": {f"{ch}1": "ALL" for ch in stem_chs},
                "select_exposed": {f"{ch}1": "ALL" for ch in outer_chains},
            }
    return specs


def _build_rfd4_composite_cif(
    in_cif: Path,
    out_cif: Path,
    gf: str,
    hotspot_mode: str,
    rim_res: Sequence[int] = ARM2_COMPOSITE_RIM_RES,
) -> None:
    """Build RFD4 annotated mmCIF with composite Sushi4 rim (3-5 residues) + proximal stem hotspots."""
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
    for r_id in rim_res:
        idxs = np.flatnonzero(target_prot & (aa.res_id == int(r_id)) & (~np.isin(aa.atom_name, ["N", "CA", "C", "O"])))
        if len(idxs) > 0:
            hot_rim[idxs[-1]] = True

    C_HOT.set_annotation(aa, hot_sugar | hot_rim)
    C_IDX.set_annotation(aa, np.ones(aa.array_length(), dtype=bool))
    sync_index_groups(aa, preserve_manual_edits=True)
    to_cif_file(aa, str(out_cif), save_standard_annotations=True, chain_disambiguation="chain_iid")
    LOG.info(
        "rfd4 composite cif %s (%s %s): hot_sugar=%d hot_rim=%d",
        out_cif.name, gf, hotspot_mode, int(hot_sugar.sum()), int(hot_rim.sum()),
    )


def rfd4_beam_search_overrides() -> list[str]:
    """Return verified RFD4 v0.0.3 shipped H-bond beam-search preset overrides."""
    return [
        "inference_experiment=sm_binder_hbond_search",
        "recycle_strategy=high/midpeak",
        "compile_lengths=null",
    ]


# ---------------- 3. Track 2A Iterative AF3 <-> LigandMPNN Polish ----------------
def _check_backbone_clash_hygiene(pdb_path: Path) -> tuple[bool, int]:
    """Return (hygiene_ok, n_clashes_lt_1.8A) checking binder backbone vs target+glycan."""
    import numpy as np

    arr = gp.load_structure_any(pdb_path)
    arr = arr[arr.element != "H"]
    bnd_bb = arr[(arr.chain_id == "B") & np.isin(arr.atom_name, ["N", "CA", "C", "O"])]
    other = arr[arr.chain_id != "B"]
    if len(bnd_bb) == 0 or len(other) == 0:
        return False, 999
    d2 = ((bnd_bb.coord[:, None, :] - other.coord[None, :, :]) ** 2).sum(-1)
    n_clash = int((d2 < (1.8 * 1.8)).sum())
    return (n_clash <= 2), n_clash


def cmd_run2_polish(args: argparse.Namespace) -> int:
    """Iterative `AF3 <-> LigandMPNN` polish seeded from arm2-clash-free holo AF3 poses.

    Tests BOTH full-sequence `LigandMPNN` (Butcher 2025) AND pocket-preserved exterior `SolubleMPNN`
    (`prepare_pocket_preserved_pdb` + `--fixed_residues`), enforcing strict `0-Cys/0-Pro/0-sequon` pre-AF3.
    """
    run = Path(args.run)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_rows = gb.read_tsv(Path(args.seeds_tsv))
    s4_seq = (run / "targets" / "sushi4_574_636.fasta").read_text(encoding="utf-8").splitlines()[1].strip()
    msa_json = Path(args.msa_json)

    polished: list[dict[str, Any]] = []
    pdbs_dir = out_dir / "seed_pdbs"
    mpnn_full_dir = out_dir / "mpnn_full"
    mpnn_hyb_dir = out_dir / "mpnn_hyb"
    o1_in = out_dir / "af3_glyco_in"
    o2_in = out_dir / "af3_bare_in"
    o1_in.mkdir(parents=True, exist_ok=True)
    o2_in.mkdir(parents=True, exist_ok=True)

    for srow in seed_rows:
        sid = srow["design_id"]
        gf = srow.get("target_glycoform") or "A3G0F"
        arm = srow.get("arm") or "track2a"
        hmode = srow.get("hotspot_mode") or "STEM_FUC"
        holo_path = Path(srow["holo_struct"])
        if not holo_path.exists():
            LOG.warning("run2_polish skipping %s: missing holo_struct %s", sid, holo_path)
            continue

        seed_pdb = pdbs_dir / f"{sid}.pdb"
        native_seq, bnd_len = p1._write_clean_complex_pdb_with_sugars(
            holo_path, seed_pdb, expected_target_len=len(s4_seq)
        )
        all_b = list(range(1, bnd_len + 1))
        pocket = pocket_res_1based_from_pdb(seed_pdb, cutoff=6.0)
        exterior = [i for i in all_b if i not in pocket]
        seen: set[str] = {native_seq}

        # Mode 1: Full-sequence LigandMPNN (with automatic N:-2.5 sequon-rescue pass if < seqs_per_mode pass)
        full_kept = _run_mpnn_with_sequon_rescue(
            seed_pdb, all_b, mpnn_full_dir / sid,
            bnd_len=bnd_len, seen=seen, target_n=int(args.seqs_per_mode),
            model_type="ligand_mpnn", checkpoint=LIG_MPNN_WT,
            n_samples=int(args.n_samples), temperature=float(args.temperature),
        )
        for kept_full, (seq, v, _, mpnn_mode) in enumerate(full_kept, 1):
            did = f"{sid}_{args.tag}_lmpnn{kept_full}"
            polished.append({
                "campaign_id": "N624-G01", "cycle": args.tag, "arm": arm, "target_glycoform": gf,
                "hotspot_mode": hmode, "source_backbone": srow.get("source_backbone", sid),
                "sequence_track": "ligandmpnn", "design_id": did, "binder_len": bnd_len,
                "sequence": seq, "cys_cnt": v["cys_cnt"], "pro_cnt": v["pro_cnt"],
                "sequon_cnt": v["sequon_cnt"], "n_predicted_structures": 0,
                "design_struct": str(seed_pdb), "track": args.track,
                "mpnn_mode": mpnn_mode, "max_hydropatch": v["max_hydropatch"],
            })

        # Mode 2: Pocket-preserved exterior SolubleMPNN (keeps full <=6 A sidechains + --fixed_residues + sequon-rescue)
        if exterior:
            hyb_pdb = mpnn_hyb_dir / f"{sid}_pocket_preserved.pdb"
            prepare_pocket_preserved_pdb(seed_pdb, hyb_pdb, pocket_res_1based=pocket)
            hyb_kept = _run_mpnn_with_sequon_rescue(
                hyb_pdb, exterior, mpnn_hyb_dir / sid,
                bnd_len=bnd_len, seen=seen, target_n=int(args.seqs_per_mode),
                model_type="soluble_mpnn", checkpoint=SOL_MPNN_WT,
                fixed_res_1based=sorted(pocket),
                n_samples=int(args.n_samples), temperature=float(args.temperature),
            )
            for kept_hyb, (seq, v, _, mpnn_mode) in enumerate(hyb_kept, 1):
                did = f"{sid}_{args.tag}_hybsol{kept_hyb}"
                polished.append({
                    "campaign_id": "N624-G01", "cycle": args.tag, "arm": arm, "target_glycoform": gf,
                    "hotspot_mode": hmode, "source_backbone": srow.get("source_backbone", sid),
                    "sequence_track": "hybrid_solmpnn", "design_id": did, "binder_len": bnd_len,
                    "sequence": seq, "cys_cnt": v["cys_cnt"], "pro_cnt": v["pro_cnt"],
                    "sequon_cnt": v["sequon_cnt"], "n_predicted_structures": 0,
                    "design_struct": str(seed_pdb), "track": args.track,
                    "mpnn_mode": mpnn_mode, "max_hydropatch": v["max_hydropatch"],
                })

    gb.write_tsv(
        out_dir / "polished_designs.tsv",
        polished,
        gb.LINEAGE_COLS + ["hotspot_mode", "design_struct", "track", "mpnn_mode", "max_hydropatch"],
    )
    # Prep paired glyco + bare Sushi4 AF3 JSONs (uses cached MSA parser!)
    for r in polished:
        did = str(r["design_id"]).lower()
        jg = gb.build_af3_glyco_json(
            name=did, target_seq=s4_seq, target_n624_1based=p1.S4_N_POS,
            glycoform=str(r["target_glycoform"]), binder_seq=str(r["sequence"]),
            target_msa_json=msa_json, seed=1,
        )
        (o1_in / f"{did}.json").write_text(json.dumps(jg), encoding="utf-8")
        jb = gb.build_af3_glyco_json(
            name=f"{did}_bare", target_seq=s4_seq, target_n624_1based=p1.S4_N_POS,
            glycoform=None, binder_seq=str(r["sequence"]),
            target_msa_json=msa_json, seed=1,
        )
        (o2_in / f"{did}_bare.json").write_text(json.dumps(jb), encoding="utf-8")

    LOG.info("run2_polish (%s) generated %d designs from %d seeds", args.tag, len(polished), len(seed_rows))
    return 0


# ---------------- 4. Optional Finalist Chai-1, Oracle 4 & Oracle 5 Prep ----------------
def prep_chai1_finalist_pairs(
    designs: Sequence[Mapping[str, Any]],
    *,
    target_seq: str,
    target_n_pos: int,
    chai1_dir: Path,
) -> dict[str, int]:
    """Write optional finalist Chai-1 paired glyco (FASTA + covalent restraint CSV) + bare FASTA."""
    chai1_dir.mkdir(parents=True, exist_ok=True)
    n_c1 = 0
    for row in designs:
        did = str(row["design_id"])
        gf = str(row.get("target_glycoform") or "A3G0F")
        b_seq = str(row["sequence"]).strip().upper()

        fa_g = gb.build_chai1_glyco_fasta(target_seq, target_n_pos, gf, b_seq)
        rst_g = gb.build_chai1_covalent_restraints(target_n_pos, glycan_chain="C", protein_chain="A")
        fa_b = gb.build_chai1_glyco_fasta(target_seq, target_n_pos, None, b_seq)
        (chai1_dir / f"{did}_glyco.fasta").write_text(fa_g, encoding="utf-8")
        (chai1_dir / f"{did}_glyco_restraints.csv").write_text(rst_g, encoding="utf-8")
        (chai1_dir / f"{did}_bare.fasta").write_text(fa_b, encoding="utf-8")
        n_c1 += 2
    return {"chai1_fastas": n_c1}


def build_histag_variants(core_seq: str) -> dict[str, dict[str, Any]]:
    """Build standardized N_his and C_his constructs and verify strict 0-Cys / 0-Pro / 0-sequon hygiene."""
    clean = core_seq.strip().upper()
    n_seq = f"MHHHHHHGGGSGGGS{clean}"
    c_seq = (f"{clean}GGGSGGGSHHHHHH" if clean.startswith("M") else f"M{clean}GGGSGGGSHHHHHH")
    out: dict[str, dict[str, Any]] = {}
    for tag, seq in (("N_his", n_seq), ("C_his", c_seq)):
        v = gb.validate_glyco_binder_seq(seq, "ligandmpnn", max_ala_frac=0.25)
        out[tag] = {"sequence": seq, "len": len(seq), "seq_ok": bool(v["seq_ok"]), "violations": v["violations"]}
    return out


def prep_oracle5_inputs(
    designs: Sequence[Mapping[str, Any]],
    *,
    arm2_seq: str,
    decoy_seqs: Mapping[str, tuple[str, int]],
    msa_json: Mapping[str, Any] | str | Path | None,
    out_dir: Path,
) -> dict[str, int]:
    """Prep Oracle 5 AF3 JSONs: Monomer, arm2 (436-650) glyco, N523 & N767 A3G0F decoys, and His6 checks."""
    mono_dir = out_dir / "af3_mono_in"
    arm2_dir = out_dir / "af3_arm2_in"
    decoy_dir = out_dir / "af3_decoy_in"
    histag_dir = out_dir / "af3_histag_in"
    for d in (mono_dir, arm2_dir, decoy_dir, histag_dir):
        d.mkdir(parents=True, exist_ok=True)

    counts = {"mono": 0, "arm2": 0, "decoys": 0, "histag_valid": 0}
    for row in designs:
        did = str(row["design_id"]).lower()
        gf = str(row.get("target_glycoform") or "A3G0F")
        b_seq = str(row["sequence"]).strip().upper()

        # 1) Monomer AF3
        j_mono = {
            "name": f"{did}_mono",
            "modelSeeds": [1],
            "dialect": "alphafold3",
            "version": 1,
            "sequences": [{"protein": {"id": "A", "sequence": b_seq, "unpairedMsa": f">b\n{b_seq}\n", "pairedMsa": "", "templates": []}}],
        }
        (mono_dir / f"{did}_mono.json").write_text(json.dumps(j_mono), encoding="utf-8")
        counts["mono"] += 1

        # 2) arm2 (436-650) covalent glycosylated AF3
        j_arm2 = gb.build_af3_glyco_json(
            name=f"{did}_arm2", target_seq=arm2_seq, target_n624_1based=p1.ARM2_N_POS,
            glycoform=gf, binder_seq=b_seq, target_msa_json=msa_json, seed=1,
        )
        (arm2_dir / f"{did}_arm2.json").write_text(json.dumps(j_arm2), encoding="utf-8")
        counts["arm2"] += 1

        # 3) Off-target glycosylated decoys (N523 in CTLD, N767 in Sushi5, with A3G0F)
        for dname, (dseq, d_npos) in decoy_seqs.items():
            j_dec = gb.build_af3_glyco_json(
                name=f"{did}_decoy_{dname.lower()}", target_seq=dseq, target_n624_1based=d_npos,
                glycoform="A3G0F", binder_seq=b_seq, target_msa_json=msa_json, seed=1,
            )
            (decoy_dir / f"{did}_decoy_{dname.lower()}.json").write_text(json.dumps(j_dec), encoding="utf-8")
            counts["decoys"] += 1

        # 4) Standardized His6 tag constructs (verified 0 Cys / 0 Pro / 0 sequon)
        ht = build_histag_variants(b_seq)
        for tname, info in ht.items():
            if info["seq_ok"]:
                counts["histag_valid"] += 1
                j_ht = gb.build_af3_glyco_json(
                    name=f"{did}_{tname.lower()}", target_seq=arm2_seq, target_n624_1based=p1.ARM2_N_POS,
                    glycoform=gf, binder_seq=str(info["sequence"]), target_msa_json=msa_json, seed=1,
                )
                (histag_dir / f"{did}_{tname.lower()}.json").write_text(json.dumps(j_ht), encoding="utf-8")
    return counts


# ---------------- 5. Subcommands (Prep, Relax/Score, Report) ----------------
def cmd_mc2_prep_2b(args: argparse.Namespace) -> int:
    """Prep Track 2B composite-epitope inputs: 50 RFD4 (25 plain + 25 beam) + 10 RFD3 (zero BoltzGen)."""
    run = Path(args.run)
    mc2 = run / "mc2"
    (mc2 / "armA_rfd4_plain").mkdir(parents=True, exist_ok=True)
    (mc2 / "armA_rfd4_beam").mkdir(parents=True, exist_ok=True)
    (mc2 / "armB_rfd3").mkdir(parents=True, exist_ok=True)

    for gf in ("A3G0F", "A4G2F"):
        t_cif = run / "targets" / "af3_out" / f"arm2_{gf.lower()}" / f"arm2_{gf.lower()}_model.cif"
        assert t_cif.exists(), f"Missing target CIF {t_cif}"
        for hmode in ("STEM_FUC", "STEM_NOFUC"):
            key = f"{gf.lower()}_{hmode.lower()}"
            _build_rfd4_composite_cif(t_cif, mc2 / "armA_rfd4_plain" / f"arm2_{key}_composite.cif", gf, hmode)
            _build_rfd4_composite_cif(t_cif, mc2 / "armA_rfd4_beam" / f"arm2_{key}_composite.cif", gf, hmode)

    rfd3_specs = build_rfd3_composite_specs(run / "targets")
    (mc2 / "armB_rfd3" / "mc2_rfd3_specs.json").write_text(json.dumps(rfd3_specs, indent=2), encoding="utf-8")
    LOG.info("mc2_prep_2b wrote composite RFD4 (plain+beam) CIFs and RFD3 JSON under %s", mc2)
    return 0


def cmd_mc2_prep_o345(args: argparse.Namespace) -> int:
    """Prep optional finalist Chai-1, Oracle 4 breadth, and Oracle 5 (zero Boltz-2)."""
    run = Path(args.run)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    designs = gb.read_tsv(Path(args.designs_tsv))
    s4_seq = (run / "targets" / "sushi4_574_636.fasta").read_text(encoding="utf-8").splitlines()[1].strip()
    arm2_seq = (run / "targets" / "arm2_436_650.fasta").read_text(encoding="utf-8").splitlines()[1].strip()
    msa_json = Path(args.msa_json)

    c3 = prep_chai1_finalist_pairs(
        designs,
        target_seq=s4_seq,
        target_n_pos=p1.S4_N_POS,
        chai1_dir=out_dir / "chai1_in",
    )

    # Oracle 4 breadth JSONs ({A1G0F, A3G0F, A4G2F, A3G0})
    o4_in = out_dir / "af3_o4_breadth_in"
    o4_in.mkdir(parents=True, exist_ok=True)
    n_o4 = 0
    for r in designs:
        did = str(r["design_id"]).lower()
        orig_gf = str(r.get("target_glycoform") or "A3G0F").upper()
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

    # Oracle 5: extract N523 & N767 decoy windows from cached 994-aa MSA
    decoy_seqs: dict[str, tuple[str, int]] = {}
    for dname, (lo, hi, n_uniprot) in DECOY_SITES.items():
        dseq = p1._extract_subseq_from_msa(msa_json, lo, hi)
        d_npos = n_uniprot - lo + 1
        if dseq[d_npos - 1] == "N":
            decoy_seqs[dname] = (dseq, d_npos)
        else:
            LOG.warning("Decoy %s residue at %d is %s (expected N); skipping", dname, d_npos, dseq[d_npos - 1])

    c5 = prep_oracle5_inputs(
        designs, arm2_seq=arm2_seq, decoy_seqs=decoy_seqs, msa_json=msa_json, out_dir=out_dir / "oracle5"
    )
    n_rg = _write_reglyco_pdbs(designs, Path(args.o1_dir), out_dir / "reglyco_pdbs") if getattr(args, "o1_dir", "") else 0
    LOG.info("mc2_prep_o345: o3=%s o4=%d o5=%s reglyco_pdbs=%d", c3, n_o4, c5, n_rg)
    return 0


def cmd_mc2_tmol_relax_score(args: argparse.Namespace) -> int:
    """Batch-relax top glyco+bare AF3 pairs with GPU tmol 0.2.0 (`param_db=ctx.parameter_database`) + Python SC."""
    designs = gb.read_tsv(Path(args.designs_tsv))
    o1_dir = Path(args.o1_dir)
    o2_dir = Path(args.o2_dir)
    rel_dir = Path(args.rel_dir)
    rel_dir.mkdir(parents=True, exist_ok=True)
    ctx_cache: dict[str, Any] = {}
    out_rows: list[dict[str, Any]] = []

    for row in designs:
        did = str(row["design_id"])
        gf = str(row.get("target_glycoform") or "A3G0F")
        n_sug = len(gb.GLYCOFORM_TREES[gf]) if gf in gb.GLYCOFORM_TREES else 9
        res_g = gb.resolve_af3_run_files(o1_dir, did, bare=False)
        res_b = gb.resolve_af3_run_files(o2_dir, did, bare=True)
        if res_g is None:
            continue
        rec: dict[str, Any] = {"design_id": did, "target_glycoform": gf}
        rg: dict[str, Any] | None = None
        try:
            rg = gp.relax_and_score_glyco_tmol(
                res_g[2],
                glyco_mode=True,
                asn_res_id=args.n_pos,
                expected_n_sugars=n_sug,
                out_relaxed_cif=rel_dir / f"{did}_glyco_relaxed.cif",
                num_repeats=args.num_repeats,
                device=args.device,
                context_cache=ctx_cache,
                cache_key=gf,
            )
            rec.update({
                "tmol_E_int_glyco": rg["tmol_E_int"],
                "biotite_dSASA": rg["biotite_dSASA"],
                "tmol_E_per_dSASA_x100": rg["tmol_E_per_dSASA_x100"],
                "sc_python": rg["sc_python"],
                "post_relax_stereo_ok": rg.get("glyco_stereo_ok", 0),
                "tmol_error": "",
            })
        except Exception as exc:
            LOG.warning(
                "mc2_tmol_relax_score %s glyco relax failed (%s); computing unrelaxed SC/dSASA & flagging post_relax_stereo_ok=0",
                did, exc,
            )
            sc_fb: Any = ""
            dsasa_fb: Any = ""
            try:
                arr_u = gp.load_structure_any(res_g[2])
                sc_fb = gp.compute_sc_python(arr_u)
                dsasa_fb = gp.compute_interface_dsasa_biotite(arr_u)
            except Exception:
                pass
            rec.update({
                "tmol_E_int_glyco": "",
                "biotite_dSASA": dsasa_fb,
                "tmol_E_per_dSASA_x100": "",
                "sc_python": sc_fb,
                "post_relax_stereo_ok": 0,
                "tmol_error": str(exc).replace("\t", " ").replace("\n", " ")[:180],
            })
        if res_b is not None:
            try:
                rb = gp.relax_and_score_glyco_tmol(
                    res_b[2],
                    glyco_mode=False,
                    out_relaxed_cif=rel_dir / f"{did}_bare_relaxed.cif",
                    num_repeats=args.num_repeats,
                    device=args.device,
                )
                rec["tmol_E_int_bare"] = rb["tmol_E_int"]
                if rg is not None:
                    rec["delta_e_tmol"] = gp.compute_delta_e_tmol(rg["tmol_E_int"], rb["tmol_E_int"])
            except Exception as exc_b:
                LOG.warning("mc2_tmol_relax_score %s bare relax failed (%s)", did, exc_b)
        out_rows.append(rec)

    gb.write_tsv(Path(args.out_tsv), out_rows)
    LOG.info("mc2_tmol_relax_score wrote %d rows to %s", len(out_rows), args.out_tsv)
    return 0


def cmd_mc2_prep_2a_seeds(args: argparse.Namespace) -> int:
    """Extract arm2-clash-free Track 2A seed table from MC1 outputs (default 4 MC1 leads)."""
    run = Path(args.run)
    mc1_master = gb.read_tsv(run / "mc1" / "mc1_master.tsv")
    by_id = {r["design_id"]: r for r in mc1_master}
    lead_ids = [x.strip() for x in args.lead_ids.split(",") if x.strip()] if args.lead_ids else list(TRACK2A_DEFAULT_LEADS)
    seeds: list[dict[str, Any]] = []
    for lid in lead_ids:
        row = by_id.get(lid)
        if row is None:
            LOG.warning("mc2_prep_2a_seeds: %s not found in mc1_master.tsv", lid)
            continue
        res = gb.resolve_af3_run_files(run / "mc1" / "af3_o1_out", lid, bare=False)
        if res is None:
            LOG.warning("mc2_prep_2a_seeds: missing AF3 CIF for %s", lid)
            continue
        seeds.append({
            "design_id": lid,
            "arm": row.get("arm", "mc1"),
            "target_glycoform": row.get("target_glycoform", "A3G0F"),
            "hotspot_mode": row.get("hotspot_mode", "STEM_FUC"),
            "source_backbone": row.get("source_backbone", lid),
            "sequence": row.get("sequence", ""),
            "holo_struct": str(res[2]),
        })
    gb.write_tsv(Path(args.out_tsv), seeds)
    LOG.info("mc2_prep_2a_seeds wrote %d Track 2A seeds to %s", len(seeds), args.out_tsv)
    return 0


def _score_raw_cif_ctld_glycan(cif_path: Path) -> tuple[int, int]:
    """Return `(ctld_c45, -glycan_c45)` on a raw diffused arm2 CIF (lower tuple = better CTLD clearance & glycan contact)."""
    try:
        import numpy as np

        arr = gp.load_structure_any(cif_path)
        arr = arr[arr.element != "H"]
        prot = arr[~arr.hetero]
        gly = arr[arr.hetero]
        # Identify target chain (length closest to 215, or longest polymer chain) vs binder chain
        chain_lens: list[tuple[int, str]] = []
        for ch in sorted(set(str(c) for c in prot.chain_id)):
            sub = prot[prot.chain_id == ch]
            n_res = len(set(int(r) for r in sub.res_id.tolist()))
            chain_lens.append((n_res, ch))
        if len(chain_lens) < 2:
            return (999999, 0)
        chain_lens.sort(key=lambda x: (-abs(x[0] == 215), -x[0]))
        tgt_ch = chain_lens[0][1]
        bnd_ch = chain_lens[1][1]
        tgt = prot[prot.chain_id == tgt_ch]
        bnd = prot[prot.chain_id == bnd_ch]
        t_res_ids = sorted(set(int(r) for r in tgt.res_id.tolist()))
        ctld_set = set(t_res_ids[:138])
        ctld_mask = np.isin(tgt.res_id, list(ctld_set))
        ctld_c = tgt.coord[ctld_mask]
        bnd_c = bnd.coord
        gly_c = gly.coord
        c_ctld = int((np.linalg.norm(ctld_c[:, None, :] - bnd_c[None, :, :], axis=-1) <= 4.5).sum()) if (len(ctld_c) and len(bnd_c)) else 0
        c_gly = int((np.linalg.norm(gly_c[:, None, :] - bnd_c[None, :, :], axis=-1) <= 4.5).sum()) if (len(gly_c) and len(bnd_c)) else 0
        return (c_ctld, -c_gly)
    except Exception:
        return (999999, 0)


def dedup_rfd4_beam_cifs_by_rep(
    cifs: Sequence[Path],
    *,
    quota: int,
    score_fn: Callable[[Path], tuple[int, int]] | None = None,
) -> list[Path]:
    """Deduplicate twin beam_width=2 RFD4 CIFs (`*_rep<k>_bsc*`) to 1 best CIF per unique replicate seed.

    Within each `_rep<k>_` group, chooses the candidate minimizing `(ctld_c45, -glycan_c45, path.name)`.
    """
    scorer = score_fn or _score_raw_cif_ctld_glycan
    groups: dict[tuple[int, str], list[Path]] = {}
    for p in sorted(cifs):
        m = re.search(r"_rep(\d+)_", p.name)
        gkey = (int(m.group(1)), f"rep{m.group(1)}") if m else (10**9, p.stem)
        groups.setdefault(gkey, []).append(p)

    selected: list[Path] = []
    for gkey in sorted(groups.keys()):
        cands = groups[gkey]
        if len(cands) == 1:
            selected.append(cands[0])
        else:
            best = min(cands, key=lambda p: (scorer(p), p.name))
            selected.append(best)
        if len(selected) >= quota:
            break
    return selected


def cmd_mc2_seq_design_2b(args: argparse.Namespace) -> int:
    """Discover Track 2B backbones (50 RFD4 plain/beam + 10 RFD3 .cif.gz), run S1/S2 MPNN (+ sequon-rescue), prep O1 AF3."""
    run = Path(args.run)
    mc2 = run / "mc2"
    out_sub = str(getattr(args, "out_sub", "") or "").strip()
    work_out = (mc2 / out_sub) if out_sub else mc2
    track_label = "track2b_rescue" if out_sub else "track2b"
    pdbs_dir = work_out / "complex_pdbs"
    s4_pdbs_dir = work_out / "s4_design_pdbs"
    mpnn_s1_dir = work_out / "mpnn_s1"
    mpnn_s2_dir = work_out / "mpnn_s2"
    s4_seq = (run / "targets" / "sushi4_574_636.fasta").read_text(encoding="utf-8").splitlines()[1].strip()
    msa_json = Path(args.msa_json)

    backbones: list[tuple[str, str, str, str, Path]] = []
    # Track 2B = 50 RFD4 (25 plain + 25 unique-seed beam = 7+6+6+6 across 4 conditions) + 10 RFD3 (3+3+2+2) = 60 BBs
    rfd4_quotas = {
        "a3g0f_stem_fuc": 7,
        "a3g0f_stem_nofuc": 6,
        "a4g2f_stem_fuc": 6,
        "a4g2f_stem_nofuc": 6,
    }
    for arm_name, sub_dir in (("A_rfd4_plain", "armA_rfd4_plain"), ("A_rfd4_beam", "armA_rfd4_beam")):
        for gf in ("A3G0F", "A4G2F"):
            for hmode in ("STEM_FUC", "STEM_NOFUC"):
                key = f"{gf.lower()}_{hmode.lower()}"
                sdir = mc2 / sub_dir / f"out_{key}" / "inference_samples"
                if sdir.exists():
                    q = rfd4_quotas[key]
                    raw_cifs = sorted(sdir.rglob("*_generated.cif"))
                    picked = (
                        dedup_rfd4_beam_cifs_by_rep(raw_cifs, quota=q)
                        if arm_name == "A_rfd4_beam"
                        else raw_cifs[:q]
                    )
                    for idx, cif in enumerate(picked, 1):
                        backbones.append((arm_name, gf, hmode, f"{arm_name.lower()}_{key}_bb{idx:02d}", cif))

    rfd3_quotas = {
        "a3g0f_stem_fuc": 3,
        "a3g0f_stem_nofuc": 3,
        "a4g2f_stem_fuc": 2,
        "a4g2f_stem_nofuc": 2,
    }
    rfd3_out = mc2 / "armB_rfd3" / "out"
    if rfd3_out.exists():
        for gf in ("A3G0F", "A4G2F"):
            for hmode in ("STEM_FUC", "STEM_NOFUC"):
                key = f"{gf.lower()}_{hmode.lower()}"
                cifs = sorted(
                    p for p in (list(rfd3_out.rglob(f"*{key}*.cif")) + list(rfd3_out.rglob(f"*{key}*.cif.gz")))
                    if not p.name.endswith("_input.cif")
                )
                for idx, cif in enumerate(cifs[: rfd3_quotas[key]], 1):
                    backbones.append(("B_rfd3", gf, hmode, f"b_rfd3_{key}_bb{idx:02d}", cif))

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
            LOG.warning("mc2_seq_design_2b skip %s (%s): %s", bb_id, cif_path.name, exc)
            continue

        ok_hyg, n_cl = _check_backbone_clash_hygiene(pdb_path)
        if not ok_hyg:
            skipped_hygiene += 1
            LOG.info("mc2_seq_design_2b %s skipped clash hygiene (clashes=%d)", bb_id, n_cl)
            continue

        seen: set[str] = set()
        # Native track (strict 0 Cys / 0 Pro / 0 sequon / Ala<=0.25 enforced on ALL tracks including rfd4_raw!)
        if arm.startswith("A_rfd4"):
            trk = "rfd4_raw"
            v = gb.validate_glyco_binder_seq(native_seq, trk, max_ala_frac=0.25)
            if v["seq_ok"]:
                seen.add(native_seq)
                design_rows.append({
                    "campaign_id": "N624-G01", "cycle": "mc2", "arm": arm, "target_glycoform": gf,
                    "hotspot_mode": hmode, "source_backbone": bb_id, "sequence_track": trk,
                    "design_id": f"{bb_id}_{trk}", "binder_len": bnd_len, "sequence": native_seq,
                    "cys_cnt": v["cys_cnt"], "pro_cnt": v["pro_cnt"], "sequon_cnt": v["sequon_cnt"],
                    "n_predicted_structures": 0, "design_struct": str(s4_pdb_path), "track": track_label,
                    "mpnn_mode": "standard", "max_hydropatch": v["max_hydropatch"],
                })

        # Track S1: Full-sequence LigandMPNN (n_samples=32 + automatic N:-2.5 sequon-rescue pass)
        all_b = list(range(1, bnd_len + 1))
        s1_res = _run_mpnn_with_sequon_rescue(
            pdb_path, all_b, mpnn_s1_dir / bb_id,
            bnd_len=bnd_len, seen=seen, target_n=2,
            model_type="ligand_mpnn", checkpoint=LIG_MPNN_WT,
            n_samples=32, pack_side_chains=True,
        )
        s1_kept: list[str] = []
        s1_packed_pdbs: list[Path | None] = []
        for idx_s1, (seq, v, packed_p, mpnn_mode) in enumerate(s1_res, 1):
            s1_kept.append(seq)
            s1_packed_pdbs.append(packed_p)
            design_rows.append({
                "campaign_id": "N624-G01", "cycle": "mc2", "arm": arm, "target_glycoform": gf,
                "hotspot_mode": hmode, "source_backbone": bb_id, "sequence_track": "ligandmpnn",
                "design_id": f"{bb_id}_s1_{idx_s1}", "binder_len": bnd_len, "sequence": seq,
                "cys_cnt": v["cys_cnt"], "pro_cnt": v["pro_cnt"], "sequon_cnt": v["sequon_cnt"],
                "n_predicted_structures": 0, "design_struct": str(s4_pdb_path), "track": track_label,
                "mpnn_mode": mpnn_mode, "max_hydropatch": v["max_hydropatch"],
            })

        # Track S2: Pocket-preserved exterior SolubleMPNN (n_samples=32 + automatic N:-2.5 sequon-rescue pass)
        if s1_kept:
            src_s2_pdb = s1_packed_pdbs[0] if (s1_packed_pdbs and s1_packed_pdbs[0] is not None) else pdb_path
            pocket = pocket_res_1based_from_pdb(src_s2_pdb, cutoff=6.0)
            exterior = [i for i in all_b if i not in pocket]
            if exterior:
                s2_pdb = mpnn_s2_dir / f"{bb_id}_pocket_preserved.pdb"
                prepare_pocket_preserved_pdb(src_s2_pdb, s2_pdb, pocket_res_1based=pocket, new_seq=s1_kept[0])
                s2_res = _run_mpnn_with_sequon_rescue(
                    s2_pdb, exterior, mpnn_s2_dir / bb_id,
                    bnd_len=bnd_len, seen=seen, target_n=2,
                    model_type="soluble_mpnn", checkpoint=SOL_MPNN_WT,
                    fixed_res_1based=sorted(pocket), n_samples=32,
                )
                for idx_s2, (seq, v, _, mpnn_mode) in enumerate(s2_res, 1):
                    design_rows.append({
                        "campaign_id": "N624-G01", "cycle": "mc2", "arm": arm, "target_glycoform": gf,
                        "hotspot_mode": hmode, "source_backbone": bb_id, "sequence_track": "hybrid_solmpnn",
                        "design_id": f"{bb_id}_s2_{idx_s2}", "binder_len": bnd_len, "sequence": seq,
                        "cys_cnt": v["cys_cnt"], "pro_cnt": v["pro_cnt"], "sequon_cnt": v["sequon_cnt"],
                        "n_predicted_structures": 0, "design_struct": str(s4_pdb_path), "track": track_label,
                        "mpnn_mode": mpnn_mode, "max_hydropatch": v["max_hydropatch"],
                    })

    work_out.mkdir(parents=True, exist_ok=True)
    gb.write_tsv(
        work_out / "designs_2b.tsv",
        design_rows,
        gb.LINEAGE_COLS + ["hotspot_mode", "design_struct", "track", "mpnn_mode", "max_hydropatch"],
    )
    o1_in = work_out / "af3_o1_in"
    o1_in.mkdir(parents=True, exist_ok=True)
    for row in design_rows:
        did = str(row["design_id"]).lower()
        j = gb.build_af3_glyco_json(
            name=did, target_seq=s4_seq, target_n624_1based=p1.S4_N_POS,
            glycoform=str(row["target_glycoform"]), binder_seq=str(row["sequence"]),
            target_msa_json=msa_json, seed=1,
        )
        (o1_in / f"{did}.json").write_text(json.dumps(j), encoding="utf-8")

    n_bbs_with_designs = len({r["source_backbone"] for r in design_rows})
    LOG.info(
        "mc2_seq_design_2b (%s): %d designs from %d/%d backbones (skipped_hygiene=%d)",
        work_out.name, len(design_rows), n_bbs_with_designs, len(backbones), skipped_hygiene,
    )
    return 0


def _write_reglyco_pdbs(designs: Sequence[Mapping[str, Any]], o1_dir: Path, rg_pdbs_dir: Path) -> int:
    """Write clean Chain A (574..636) + Chain B (1..L) PDBs from Oracle-1 AF3 CIFs for reglyco_score.py."""
    import biotite.structure as bs

    rg_pdbs_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for r in designs:
        did = str(r["design_id"])
        res = gb.resolve_af3_run_files(o1_dir, did, bare=False)
        if res is None:
            continue
        arr = gp.load_structure_any(res[2])
        arr = arr[(arr.element != "H") & ((arr.chain_id == "A") | (arr.chain_id == "B"))]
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
        (rg_pdbs_dir / f"{did}.pdb").write_text("\n".join(lines) + "\n", encoding="utf-8")
        written += 1
    return written


def cmd_mc2_prep_oracle2(args: argparse.Namespace) -> int:
    """Select all on-site Oracle-1 hits + top-K/arm for paired bare Sushi4 AF3 counter-screen."""
    run = Path(args.run)
    o1_rows = gb.read_tsv(Path(args.o1_tsv))
    design_meta = {r["design_id"]: r for r in gb.read_tsv(Path(args.designs_tsv))}
    s4_seq = (run / "targets" / "sushi4_574_636.fasta").read_text(encoding="utf-8").splitlines()[1].strip()
    msa_json = Path(args.msa_json)

    selected_ids: set[str] = set()
    by_arm: dict[str, list[dict[str, str]]] = {}
    for r in o1_rows:
        by_arm.setdefault(r.get("arm", "all"), []).append(r)
        g_ip = float(r["glyco_ipTM"]) if r.get("glyco_ipTM") not in ("", None) else 0.0
        g_c = int(float(r["glycan_contacts_45"])) if r.get("glycan_contacts_45") not in ("", None) else 0
        if g_ip >= 0.45 and g_c >= 4:
            selected_ids.add(r["design_id"])
    for arm, rows in by_arm.items():
        ranked = sorted(rows, key=lambda x: -(float(x["glyco_ipTM"]) if x.get("glyco_ipTM") not in ("", None) else -1.0))
        for r in ranked[: int(args.top_per_arm)]:
            selected_ids.add(r["design_id"])

    sel_rows = [design_meta[did] for did in sorted(selected_ids) if did in design_meta]
    gb.write_tsv(Path(args.out_tsv), sel_rows, gb.LINEAGE_COLS + ["hotspot_mode", "design_struct", "track"])
    o2_in = Path(args.o2_in_dir)
    o2_in.mkdir(parents=True, exist_ok=True)
    for r in sel_rows:
        did = str(r["design_id"]).lower()
        j = gb.build_af3_glyco_json(
            name=f"{did}_bare", target_seq=s4_seq, target_n624_1based=p1.S4_N_POS,
            glycoform=None, binder_seq=str(r["sequence"]), target_msa_json=msa_json, seed=1,
        )
        (o2_in / f"{did}_bare.json").write_text(json.dumps(j), encoding="utf-8")
    LOG.info("mc2_prep_oracle2 selected %d designs into %s", len(sel_rows), o2_in)
    return 0


def eval_intact_clash_ok_for_struct(
    o1_cif: Path | None,
    *,
    intact_refs: Any,
    v2_mod: Any,
    max_af3_hv25: int = 0,
    max_boltz_hv25: int = 0,
) -> tuple[int, dict[str, int]]:
    """Evaluate 4-model intact Factor C CTLD steric clashes (af3_full, af3_ctld, boltz_ctld, af3_s4s5).

    Enforces `ca38 == 0` HARD across all present core models, `af3_max_hv25 <= max_af3_hv25` across
    `(af3_full, af3_ctld, af3_s4s5)`, and `boltz_hv25 <= max_boltz_hv25` on `boltz_ctld`.
    Default `(0, 0)` enforces strict `0/0` on all 4 models (used by final Oracle 5 in `mc2_report`).
    """
    if o1_cif is None or not o1_cif.exists() or intact_refs is None or v2_mod is None:
        return 0, {"max_hv25": -1, "max_ca38": -1, "af3_hv25": -1, "boltz_hv25": -1}
    h_arr = gp.load_structure_any(o1_cif)
    h_arr = h_arr[h_arr.element != "H"]
    t_ca = h_arr[(h_arr.chain_id == "A") & (h_arr.atom_name == "CA")].coord
    b_hv = h_arr[h_arr.chain_id == "B"].coord
    b_ca = h_arr[(h_arr.chain_id == "B") & (h_arr.atom_name == "CA")].coord
    if len(t_ca) != 63 or len(b_ca) < 3:
        return 0, {"max_hv25": -1, "max_ca38": -1, "af3_hv25": -1, "boltz_hv25": -1}
    cl = v2_mod.eval_intact_clashes(t_ca, b_hv, b_ca, intact_refs)
    core_tags = [t for t in ("af3_full", "af3_ctld", "boltz_ctld", "af3_s4s5") if f"{t}_ca38" in cl]
    if not core_tags:
        return 0, {"max_hv25": -1, "max_ca38": -1, "af3_hv25": -1, "boltz_hv25": -1}
    af3_tags = [t for t in ("af3_full", "af3_ctld", "af3_s4s5") if f"{t}_hv25" in cl]
    af3_hv = max((int(cl[f"{t}_hv25"]) for t in af3_tags), default=0)
    boltz_hv = int(cl["boltz_ctld_hv25"]) if "boltz_ctld_hv25" in cl else 0
    max_hv = max(int(cl[f"{t}_hv25"]) for t in core_tags)
    max_ca = max(int(cl[f"{t}_ca38"]) for t in core_tags)
    ok = int(max_ca == 0 and af3_hv <= int(max_af3_hv25) and boltz_hv <= int(max_boltz_hv25))
    return ok, {"max_hv25": max_hv, "max_ca38": max_ca, "af3_hv25": af3_hv, "boltz_hv25": boltz_hv}


def cmd_mc2_select_funnel(args: argparse.Namespace) -> int:
    """Apply tightened Run-2 funnel (`ΔipTM >= delta_min`, optional `--min-glycan-c45` & `--require-intact-clash-ok`)."""
    o1_rows = gb.read_tsv(Path(args.o1_tsv))
    o2_map = {r["design_id"]: r for r in gb.read_tsv(Path(args.o2_tsv))}
    meta_map = {r["design_id"]: r for r in gb.read_tsv(Path(args.designs_tsv))}
    o1_dir = Path(args.o1_dir)
    delta_min = float(args.delta_min)
    min_gly_c45 = int(getattr(args, "min_glycan_c45", 0) or 0)
    require_clash = bool(getattr(args, "require_intact_clash_ok", False))
    max_af3_hv25 = int(getattr(args, "max_af3_hv25", 0) or 0)
    max_boltz_hv25 = int(getattr(args, "max_boltz_hv25", 0) or 0)

    intact_refs = None
    v2_mod = None
    if require_clash:
        import n624_v2 as v2_mod  # type: ignore[no-redef]

        intact_refs = v2_mod.load_intact_refs()
        if not intact_refs:
            raise RuntimeError("--require-intact-clash-ok requested, but n624_v2.load_intact_refs() returned empty refs")

    scored: list[tuple[float, float, dict[str, Any]]] = []
    n_delta_pass = 0
    n_rejected_gly_c45 = 0
    n_rejected_ctld_clash = 0
    for r1 in o1_rows:
        did = r1["design_id"]
        r2 = o2_map.get(did)
        if not r2:
            continue
        g_ip = float(r1["glyco_ipTM"]) if r1.get("glyco_ipTM") not in ("", None) else 0.0
        b_ip = float(r2["bare_ipTM"]) if r2.get("bare_ipTM") not in ("", None) else 0.0
        d_ip = g_ip - b_ip
        if d_ip < delta_min:
            continue
        if min_gly_c45 > 0:
            raw_c45 = r1.get("glycan_contacts_45")
            c45_val = int(float(raw_c45)) if raw_c45 not in ("", None) else 0
            if c45_val < min_gly_c45:
                n_rejected_gly_c45 += 1
                continue
        n_delta_pass += 1
        res = gb.resolve_af3_run_files(o1_dir, did, bare=False)
        holo_p = Path(res[2]) if res is not None else None
        holo_s = str(holo_p) if holo_p is not None else ""
        meta = dict(meta_map.get(did, r1))
        if require_clash:
            clash_ok, clash_det = eval_intact_clash_ok_for_struct(
                holo_p,
                intact_refs=intact_refs,
                v2_mod=v2_mod,
                max_af3_hv25=max_af3_hv25,
                max_boltz_hv25=max_boltz_hv25,
            )
            if clash_ok != 1:
                n_rejected_ctld_clash += 1
                LOG.info(
                    "mc2_select_funnel rejected %s on CTLD clash (af3_hv25=%d<=%d, boltz_hv25=%d<=%d, max_ca38=%d)",
                    did, clash_det["af3_hv25"], max_af3_hv25, clash_det["boltz_hv25"], max_boltz_hv25, clash_det["max_ca38"],
                )
                continue
            meta["intact_clash_ok"] = 1
            meta["intact_max_hv25"] = clash_det["max_hv25"]
            meta["intact_max_ca38"] = clash_det["max_ca38"]
            meta["intact_af3_hv25"] = clash_det["af3_hv25"]
            meta["intact_boltz_hv25"] = clash_det["boltz_hv25"]
        meta["holo_struct"] = holo_s
        meta["delta_ipTM"] = f"{d_ip:.4f}"
        meta["glyco_ipTM"] = f"{g_ip:.4f}"
        meta["bare_ipTM"] = f"{b_ip:.4f}"
        scored.append((d_ip + 0.5 * g_ip, d_ip, meta))

    scored.sort(key=lambda x: -x[0])
    chosen = [m for _, _, m in scored[: int(args.top_k)]]
    out_p = Path(args.out_tsv)
    if chosen:
        gb.write_tsv(out_p, chosen)
    else:
        hdr = list(gb.LINEAGE_COLS) + ["holo_struct", "delta_ipTM", "glyco_ipTM", "bare_ipTM"]
        if require_clash:
            hdr += ["intact_clash_ok", "intact_max_hv25", "intact_max_ca38", "intact_af3_hv25", "intact_boltz_hv25"]
        gb.write_tsv(out_p, [], hdr)
        if require_clash:
            LOG.warning(
                "STOP_CHECK: 0/%d delta-passing designs survived --require-intact-clash-ok "
                "(n_rejected_gly_c45=%d, n_rejected_ctld_clash=%d) -> %s",
                n_delta_pass, n_rejected_gly_c45, n_rejected_ctld_clash, args.out_tsv,
            )
    if args.reglyco_pdbs_dir:
        _write_reglyco_pdbs(chosen, o1_dir, Path(args.reglyco_pdbs_dir))
    LOG.info(
        "mc2_select_funnel selected %d/%d designs with delta_ipTM>=%.2f "
        "(min_glycan_c45=%d, require_intact_clash_ok=%s[af3<=%d,boltz<=%d], n_delta_pass=%d, "
        "n_rejected_gly_c45=%d, n_rejected_ctld_clash=%d) -> %s",
        len(chosen), len(o1_rows), delta_min, min_gly_c45, require_clash, max_af3_hv25, max_boltz_hv25,
        n_delta_pass, n_rejected_gly_c45, n_rejected_ctld_clash, args.out_tsv,
    )
    return 0


def _score_oracle5_for_design(
    did: str,
    o5_dir: Path,
    o1_cif: Path | None,
    *,
    intact_refs: Any = None,
    v2_mod: Any = None,
) -> dict[str, Any]:
    """Parse full Oracle 5 outputs for a single design (mono, arm2, intact clash, N523/N767 decoys, His6)."""
    did_lo = did.lower()
    out: dict[str, Any] = {}

    # 1) Monomer AF3: mono_plddt & mono_rmsd vs holo binder
    mono_res = gb.resolve_af3_run_files(o5_dir / "af3_mono_out", f"{did_lo}_mono", bare=False)
    if mono_res is not None:
        _, m_conf_p, m_cif_p = mono_res
        m_conf = json.loads(m_conf_p.read_text(encoding="utf-8"))
        pl = [float(x) for x in (m_conf.get("atom_plddts") or [])]
        if pl:
            out["mono_plddt"] = sum(pl) / len(pl)
        if o1_cif is not None and o1_cif.exists():
            import numpy as np

            m_arr = gp.load_structure_any(m_cif_p)
            h_arr = gp.load_structure_any(o1_cif)
            m_ca = m_arr[(m_arr.chain_id == "A") & (m_arr.atom_name == "CA")].coord
            h_ca = h_arr[(h_arr.chain_id == "B") & (h_arr.atom_name == "CA")].coord
            if len(m_ca) >= 3 and len(m_ca) == len(h_ca):
                p0, p1_c = m_ca.mean(0), h_ca.mean(0)
                U, _, Vt = np.linalg.svd((m_ca - p0).T @ (h_ca - p1_c))
                D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
                out["mono_rmsd"] = float(np.sqrt((((m_ca - p0) @ (U @ D @ Vt) - (h_ca - p1_c)) ** 2).sum(1).mean()))

    # 2) 4-Model intact Factor C steric clash check via n624_v2.eval_intact_clashes
    if o1_cif is not None and o1_cif.exists() and intact_refs is not None and v2_mod is not None:
        clash_ok, clash_det = eval_intact_clash_ok_for_struct(o1_cif, intact_refs=intact_refs, v2_mod=v2_mod)
        if clash_det["max_hv25"] >= 0:
            out["intact_clash_ok"] = clash_ok

    # 3) arm2 (436-650) glyco AF3 retention
    arm2_res = gb.resolve_af3_run_files(o5_dir / "af3_arm2_out", f"{did_lo}_arm2", bare=False)
    if arm2_res is not None:
        a2_sum_p, _, a2_cif_p = arm2_res
        a2_sum = json.loads(a2_sum_p.read_text(encoding="utf-8"))
        out["arm2_glyco_ipTM"] = gb.extract_af3_chain_iptms(a2_sum, bare=False)["glyco_ipTM"]
        a2_arr = gp.load_structure_any(a2_cif_p)
        a2_arr = a2_arr[a2_arr.element != "H"]
        a2_t = a2_arr[a2_arr.chain_id == "A"]
        a2_b = a2_arr[a2_arr.chain_id == "B"]
        a2_g = a2_arr[(a2_arr.chain_id != "A") & (a2_arr.chain_id != "B")]
        out["arm2_glycan_contacts"] = gb.compute_glycan_interface_metrics(a2_t, a2_g, a2_b)["glycan_contacts_45"]

    # 4) Off-target glycosylated decoys (N523 & N767 A3G0F)
    for dtag in ("n523", "n767"):
        d_res = gb.resolve_af3_run_files(o5_dir / "af3_decoy_out", f"{did_lo}_decoy_{dtag}", bare=False)
        if d_res is not None:
            d_sum = json.loads(d_res[0].read_text(encoding="utf-8"))
            out[f"decoy_{dtag}_iptm"] = gb.extract_af3_chain_iptms(d_sum, bare=False)["glyco_ipTM"]

    # 5) Standardized His6 tag orientation check (N_his / C_his on arm2 glyco AF3)
    ht_dir = o5_dir / "af3_histag_out"
    if ht_dir.exists():
        ht_iptms: list[float] = []
        for ttag in ("n_his", "c_his"):
            h_res = gb.resolve_af3_run_files(ht_dir, f"{did_lo}_{ttag}", bare=False)
            if h_res is not None:
                h_sum = json.loads(h_res[0].read_text(encoding="utf-8"))
                ht_iptms.append(gb.extract_af3_chain_iptms(h_sum, bare=False)["glyco_ipTM"])
        if ht_iptms:
            out["histag_pass"] = int(max(ht_iptms) >= 0.45)

    return out


def cmd_mc2_report(args: argparse.Namespace) -> int:
    """Merge Oracle 1, Oracle 2, tmol+SC, optional Chai-1, Oracle 4, un-inverted ReGlyco & full Oracle 5."""
    out_dir = Path(args.work_dir)
    o1_rows = gb.read_tsv(Path(args.o1_tsv))
    o2_map = {r["design_id"]: r for r in gb.read_tsv(Path(args.o2_tsv))} if args.o2_tsv and Path(args.o2_tsv).exists() else {}
    rel_map = {r["design_id"]: r for r in gb.read_tsv(Path(args.relax_tsv))} if args.relax_tsv and Path(args.relax_tsv).exists() else {}
    meta_map = {r["design_id"]: r for r in gb.read_tsv(Path(args.designs_tsv))} if args.designs_tsv and Path(args.designs_tsv).exists() else {}
    o1_af3_dir = Path(args.o1_dir) if args.o1_dir else (out_dir / "af3_o1_out")
    o5_dir = out_dir / "oracle5"

    # Load 4-model intact Factor C refs lazily when available (server environment)
    intact_refs = None
    v2_mod = None
    try:
        import n624_v2 as v2_mod  # type: ignore[no-redef]

        intact_refs = v2_mod.load_intact_refs()
    except Exception:
        intact_refs = None
        v2_mod = None

    # Optional finalist Chai-1 paired glyco + bare using scores.model_idx_0.npz (zero Boltz-2)
    c1_g: dict[str, float] = {}
    c1_b: dict[str, float] = {}
    c1_dir = out_dir / "chai1_out"
    if c1_dir.exists():
        for npz in c1_dir.rglob("scores.model_idx_0.npz"):
            stem = npz.parent.name
            if stem.endswith("_bare"):
                c1_b[stem[:-5]] = gb.parse_chai1_scores(npz, bare=True)["chai1_binder_iptm"]
            elif stem.endswith("_glyco"):
                c1_g[stem[:-6]] = gb.parse_chai1_scores(npz, bare=False)["chai1_binder_iptm"]

    # Un-inverted ReGlyco outer-arm clash scores
    rg_map: dict[str, tuple[float, float]] = {}
    rg_tsv = out_dir / "reglyco_out" / "scores.tsv"
    if rg_tsv.exists():
        by_c: dict[str, list[dict[str, str]]] = {}
        for r in gb.read_tsv(rg_tsv):
            by_c.setdefault(r["complex"], []).append(r)
        for did, grp in by_c.items():
            rg_map[did] = (
                max(float(x.get("v2_frac17") or 0.0) for x in grp),
                min(float(x.get("v2_median_mind") or 0.0) for x in grp),
            )

    # Oracle 4 breadth AF3
    o4_map: dict[str, dict[str, float]] = {}
    o4_dir = out_dir / "af3_o4_breadth_out"
    if o4_dir.exists():
        for sp in o4_dir.rglob("*_summary_confidences.json"):
            stem = sp.parent.name
            if "__" in stem:
                did_lo, gf_lo = stem.rsplit("__", 1)
                o4_map.setdefault(did_lo, {})[gf_lo.upper()] = gb.extract_af3_chain_iptms(
                    json.loads(sp.read_text(encoding="utf-8")), bare=False
                )["glyco_ipTM"]

    master: list[dict[str, Any]] = []
    for r1 in o1_rows:
        did = r1["design_id"]
        did_lo = did.lower()
        row: dict[str, Any] = dict(r1)
        meta = meta_map.get(did, {})
        row["track"] = meta.get("track", args.track)
        row["hotspot_mode"] = meta.get("hotspot_mode", "")

        g_ip = float(r1["glyco_ipTM"]) if r1.get("glyco_ipTM") not in ("", None) else 0.0
        g_ips = float(r1["glyco_ipSAE_total"]) if r1.get("glyco_ipSAE_total") not in ("", None) else 0.0
        g_c45 = int(float(r1["glycan_contacts_45"])) if r1.get("glycan_contacts_45") not in ("", None) else 0

        r2 = o2_map.get(did, {})
        if r2:
            b_ip = float(r2["bare_ipTM"]) if r2.get("bare_ipTM") not in ("", None) else 0.0
            b_ips = float(r2["bare_ipSAE"]) if r2.get("bare_ipSAE") not in ("", None) else 0.0
            row["bare_ipTM"] = b_ip
            row["bare_ipSAE"] = b_ips
            row["bare_nc45"] = r2.get("bare_nc45", "")
            row["delta_ipTM"] = g_ip - b_ip
            row["delta_ipSAE"] = g_ips - b_ips

        rm = rel_map.get(did, {})
        if rm:
            for k in ("sc_python", "tmol_E_int_glyco", "tmol_E_int_bare", "delta_e_tmol", "biotite_dSASA", "tmol_E_per_dSASA_x100", "post_relax_stereo_ok"):
                if rm.get(k) not in ("", None):
                    row[k] = rm[k]
            if rm.get("post_relax_stereo_ok") not in ("", None):
                row["glyco_stereo_ok"] = int(float(rm["post_relax_stereo_ok"]))

        if did in c1_g:
            row["chai1_glyco_ipTM"] = c1_g[did]
            row["cross_glyco_ipTM"] = c1_g[did]
        if did in c1_b:
            row["chai1_bare_ipTM"] = c1_b[did]
            if did in c1_g:
                row["chai1_delta_ipTM"] = c1_g[did] - c1_b[did]
                row["cross_delta_ipTM"] = c1_g[did] - c1_b[did]

        if did in rg_map:
            f17, mmd = rg_map[did]
            row["reglyco_v2_frac17"] = f17
            row["reglyco_v2_median_mind"] = mmd
            row["reglyco_pass"] = gb.evaluate_reglyco_glycan_binder(f17, g_c45, max_frac17=0.30, min_contacts=8)

        o4d = dict(o4_map.get(did_lo, {}))
        o4d[str(r1.get("target_glycoform", "")).upper()] = g_ip
        for gf_k in ("A1G0F", "A3G0F", "A4G2F", "A3G0"):
            if gf_k in o4d:
                row[f"o4_{gf_k.lower()}_iptm"] = o4d[gf_k]
        b_raw = row.get("bare_ipTM")
        b_val = float(b_raw) if b_raw not in ("", None) else 9.0
        passing_forms = [gf_k for gf_k, val in o4d.items() if val >= 0.60 and (val - b_val >= 0.20 or b_val <= 0.45)]
        row["breadth_class"] = gb.classify_breadth(passing_forms)

        # Full Oracle 5 scoring (mono, intact clash, arm2, N523/N767 decoys, His6)
        o1_res = gb.resolve_af3_run_files(o1_af3_dir, did, bare=False) if o1_af3_dir.exists() else None
        o1_cif = o1_res[2] if o1_res is not None else None
        if o5_dir.exists():
            row.update(_score_oracle5_for_design(did, o5_dir, o1_cif, intact_refs=intact_refs, v2_mod=v2_mod))

        seq = str(row.get("sequence", ""))
        if seq:
            ht = build_histag_variants(seq)
            row["histag_seq_ok"] = int(any(v["seq_ok"] for v in ht.values()))
            if "histag_pass" in row:
                row["histag_pass"] = int(bool(row["histag_pass"]) and bool(row["histag_seq_ok"]))

        gates = gb.evaluate_glyco_gates(row)
        row.update(gates)
        master.append(row)

    all_cols = list(dict.fromkeys(gb.SCORE_COLS + MC2_EXTRA_COLS))
    gb.write_tsv(Path(args.out_tsv), master, all_cols)
    LOG.info("mc2_report wrote %d rows to %s", len(master), args.out_tsv)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=1)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_2a = sub.add_parser("mc2_prep_2a_seeds")
    p_2a.add_argument("--run", required=True)
    p_2a.add_argument("--lead-ids", default="")
    p_2a.add_argument("--out-tsv", required=True)
    p_2a.set_defaults(func=cmd_mc2_prep_2a_seeds)

    p_2b = sub.add_parser("mc2_prep_2b")
    p_2b.add_argument("--run", required=True)
    p_2b.set_defaults(func=cmd_mc2_prep_2b)

    p_seq = sub.add_parser("mc2_seq_design_2b")
    p_seq.add_argument("--run", required=True)
    p_seq.add_argument("--out-sub", default="")
    p_seq.add_argument("--msa-json", default=p1.DEFAULT_MSA_JSON)
    p_seq.set_defaults(func=cmd_mc2_seq_design_2b)

    p_o2 = sub.add_parser("mc2_prep_oracle2")
    p_o2.add_argument("--run", required=True)
    p_o2.add_argument("--o1-tsv", required=True)
    p_o2.add_argument("--designs-tsv", required=True)
    p_o2.add_argument("--o2-in-dir", required=True)
    p_o2.add_argument("--out-tsv", required=True)
    p_o2.add_argument("--top-per-arm", type=int, default=20)
    p_o2.add_argument("--msa-json", default=p1.DEFAULT_MSA_JSON)
    p_o2.set_defaults(func=cmd_mc2_prep_oracle2)

    p_fun = sub.add_parser("mc2_select_funnel")
    p_fun.add_argument("--o1-tsv", required=True)
    p_fun.add_argument("--o2-tsv", required=True)
    p_fun.add_argument("--designs-tsv", required=True)
    p_fun.add_argument("--o1-dir", required=True)
    p_fun.add_argument("--out-tsv", required=True)
    p_fun.add_argument("--delta-min", type=float, default=0.15)
    p_fun.add_argument("--min-glycan-c45", type=int, default=0)
    p_fun.add_argument("--top-k", type=int, default=16)
    p_fun.add_argument("--reglyco-pdbs-dir", default="")
    p_fun.add_argument("--require-intact-clash-ok", action="store_true")
    p_fun.add_argument("--max-af3-hv25", type=int, default=0)
    p_fun.add_argument("--max-boltz-hv25", type=int, default=0)
    p_fun.set_defaults(func=cmd_mc2_select_funnel)

    p_pol = sub.add_parser("run2_polish")
    p_pol.add_argument("--run", required=True)
    p_pol.add_argument("--seeds-tsv", required=True)
    p_pol.add_argument("--out-dir", required=True)
    p_pol.add_argument("--tag", default="p1")
    p_pol.add_argument("--track", default="track2a")
    p_pol.add_argument("--n-samples", type=int, default=32)
    p_pol.add_argument("--seqs-per-mode", type=int, default=2)
    p_pol.add_argument("--temperature", type=float, default=0.15)
    p_pol.add_argument("--msa-json", default=p1.DEFAULT_MSA_JSON)
    p_pol.set_defaults(func=cmd_run2_polish)

    p_o345 = sub.add_parser("mc2_prep_o345")
    p_o345.add_argument("--run", required=True)
    p_o345.add_argument("--designs-tsv", required=True)
    p_o345.add_argument("--out-dir", required=True)
    p_o345.add_argument("--o1-dir", default="")
    p_o345.add_argument("--msa-json", default=p1.DEFAULT_MSA_JSON)
    p_o345.set_defaults(func=cmd_mc2_prep_o345)

    p_rel = sub.add_parser("mc2_tmol_relax_score")
    p_rel.add_argument("--designs-tsv", required=True)
    p_rel.add_argument("--o1-dir", required=True)
    p_rel.add_argument("--o2-dir", required=True)
    p_rel.add_argument("--rel-dir", required=True)
    p_rel.add_argument("--out-tsv", required=True)
    p_rel.add_argument("--n-pos", type=int, default=p1.S4_N_POS)
    p_rel.add_argument("--num-repeats", type=int, default=2)
    p_rel.add_argument("--device", default="cuda:0")
    p_rel.set_defaults(func=cmd_mc2_tmol_relax_score)

    p_rep = sub.add_parser("mc2_report")
    p_rep.add_argument("--work-dir", required=True)
    p_rep.add_argument("--o1-tsv", required=True)
    p_rep.add_argument("--o2-tsv", default="")
    p_rep.add_argument("--relax-tsv", default="")
    p_rep.add_argument("--designs-tsv", default="")
    p_rep.add_argument("--o1-dir", default="")
    p_rep.add_argument("--track", default="track2b")
    p_rep.add_argument("--out-tsv", required=True)
    p_rep.set_defaults(func=cmd_mc2_report)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ [n624_glyco_mc2] %(message)s")
    logging.Formatter.converter = time.gmtime
    gb.seed_everything(args.seed)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
