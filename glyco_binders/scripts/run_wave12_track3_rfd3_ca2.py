#!/usr/bin/env python3
"""Wave 12 Track 3: Single-Ca2+ RFD3 Pivot (Arm L FullBare-Clean, Pivot 3B Primary + Pivot 3A Native 1AFB +ctl).

Implements:
  - Pivot 3A (Calibrated `+ctl`): Native `1AFB` CRD (`resids 73..226`, `154 aa`) grafted onto `FullBare`-clean
    `Arm L` (`GAL(L)`, `9.68 A` clearance from intact Factor C Sushi 3) + mandatory official AF3 `+CCD:CA` vs
    `-Ca2+` positive-control JSON pairs for BOTH:
      * Colab `L4` (`<= 512` tokens, `bkt 512`): `Sushi4-5 (178 aa, local N624=51) + 1AFB (154 aa) + A3G3F (146) + CA (1) = 479 tokens`
      * `work` A100 (`bkt 1536`): `full994 + 1AFB + A3G3F + CA`
  - Pivot 3B (Primary Protocol on `Arm L`, `0 Cys`, `0 sequon`, single pinned `cis-Pro186` only):
      1. RFD3 (`rc-foundry 0.2.0`, `dialect=2`, `select_fixed_atoms`) pinning `CA + GAL(L) + Q185-cisP186-D187-E198-N210-D211`
         rigidly against mitigated `Sushi4+Sushi5 (549..726)` (`BSA_prot 450-850 A^2`, sweet-spot `450-650 A^2`).
      2. LigandMPNN (`--model_type ligand_mpnn --ligand_mpnn_use_atom_context 1 --ligand_mpnn_use_side_chain_context 1`)
         retaining BOTH `HETATM CA` (`col 77-78 = CA`) AND `GAL(L)` `HETATM`, fixing BOTH `QDEND` AND detected `cis-Pro`
         (`|omega| < 30 deg`) in `--fixed_residues`, enforcing `0 Cys / 0 sequon / 0 Pro outside cis-Pro`.
      3. Rosetta `-include_sugars -auto_setup_metals -ignore_unrecognized_res false -relax:fast` with dynamic
         `AtomPair HARMONIC 2.40 0.15` `Ca2+-O` constraints derived from the exact Rosetta input PDB (incl. sugar `LINK`/`HETATM`).
      4. Hard gates: `FullBare == 0` (auto-detecting Chain A `1..84` vs `549..632`), `|omega(cis-Pro)| < 30 deg`,
         `>= 5` protein `O` in `[2.1, 2.9] A` (`0` `< 2.1 A`), `GAL(L) O3 & O4 in [2.1, 2.9] A`, `BSA_prot in [450, 850] A^2`.
      5. Emits Colab `L4` (`<= 512` tokens) `Sushi4-5 +/- CA` AF3 validation bundle for surviving designs + Pivot 3A `+ctl`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
DESIGN_DIR = REPO_ROOT / "scripts" / "design"
GLYCO_SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
for _p in (str(HALL_DIR), str(DESIGN_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_optionC_m2_worker as worker  # noqa: E402
import n624_wave10_fusion_full994_probe as fp  # noqa: E402
import prep_wave11_optionC_stageC0 as c0  # noqa: E402
import prep_wave11_track3_ca2_motif as p3  # noqa: E402
import run_wave11_optionC_colab as optc  # noqa: E402
import run_wave11_phase3_final_val as fv  # noqa: E402
import run_wave12_move3_af3_screen as m3  # noqa: E402
from af3_hall import polar_energy, predictor, proposals, structure  # noqa: E402
from af3_hall.scoring import AA3_TO_1  # noqa: E402

# Pivot 3B motif: 1AFB Q185 - cis-P186 - D187, E198, N210 - D211 (6 residues; preserves cis-Pro186!)
MOTIF_6RES_1AFB: tuple[int, ...] = (185, 186, 187, 198, 210, 211)
CA2_COORD_RESIDS_1AFB: tuple[int, ...] = (185, 187, 198, 210, 211)
CIS_PRO_RESID_1AFB: int = 186
TARGET_ARM_GAL: str = "L"
SUSHI45_START_1BASED: int = 549
SUSHI45_END_1BASED: int = 726
SUSHI45_LOCAL_N624_1BASED: int = fp.FULL994_N624_POS - SUSHI45_START_1BASED + 1  # 599 - 549 + 1 = 51
A3G3F_TOKEN_ESTIMATE: int = 146

# Hard biophysical gates (Pivot 3B)
HARD_GATES: dict[str, Any] = {
    "full_bare_clash_max": 0,
    "full_bare_min_clearance_A": 9.0,  # Arm L motif placement clearance
    "cis_pro_omega_abs_max_deg": 30.0,
    "ca2_coord_min_A": 2.1,
    "ca2_coord_max_A": 2.9,
    "ca2_min_prot_oxygens": 5,
    "ca2_clash_lt21_max": 0,
    "bsa_prot_min_A2": 450.0,
    "bsa_prot_sweet_max_A2": 650.0,
    "bsa_prot_max_A2": 850.0,
    "harmonic_dist_A": 2.40,
    "harmonic_sd_A": 0.15,
}

# Canonical work HPC paths (Blocker 2 fix: verified LigandMPNN checkpoint path on work!)
DEFAULT_RUN_DIR = Path("<DATA_ROOT>/pd/runs/wave12_track3_rfd3_ca2")
DEFAULT_RFD3_BIN = Path("<DATA_ROOT>/miniforge3/envs/rfd3/bin/rfd3")
DEFAULT_RFD3_CKPT = Path("<DATA_ROOT>/pd/weights/rfd3/rfd3_latest.ckpt")
DEFAULT_MPNN_PY = Path("<DATA_ROOT>/miniforge3/envs/mpnn/bin/python")
DEFAULT_MPNN_DIR = Path("<DATA_ROOT>/pd/tools/LigandMPNN")
DEFAULT_LIG_MPNN_CKPT = Path("<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_v_32_010_25.pt")
DEFAULT_LIG_MPNN_SC_CKPT = Path("<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_sc_v_32_002_16.pt")
DEFAULT_GPU_LOCK_PATH = Path("<DATA_ROOT>/tmp/wave12_gpu.lock")
DEFAULT_ROSETTA_RELAX_BIN = Path(
    "/opt/soft/rosetta/rosetta_bin_linux_2021.16.61629_bundle/main/source/bin/relax.mpi.linuxgccrelease"
)
DEFAULT_ROSETTA_DB = Path(
    "/opt/soft/rosetta/rosetta_bin_linux_2021.16.61629_bundle/main/database"
)
DEFAULT_ROSETTA_WORKERS = 32
DEFAULT_SKIP_ROSETTA_RELAX = True
DEFAULT_STAGE_C0_DIR = p3.DEFAULT_STAGE_C0_DIR
DEFAULT_LOCAL_FULL_BARE_CIF = fv.DEFAULT_LOCAL_FULL_BARE_CIF
DEFAULT_FULL_BARE_JSON = Path(m3.b1.DEFAULT_FULL_BARE_JSON)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Compute signed dihedral angle (degrees in [-180, 180]) for 4 Cartesian points."""
    b0 = -(np.asarray(p1, dtype=np.float64) - np.asarray(p0, dtype=np.float64))
    b1 = np.asarray(p2, dtype=np.float64) - np.asarray(p1, dtype=np.float64)
    b2 = np.asarray(p3, dtype=np.float64) - np.asarray(p2, dtype=np.float64)
    n1 = float(np.linalg.norm(b1))
    if n1 < 1e-8:
        return 180.0
    b1 = b1 / n1
    v = b0 - float(np.dot(b0, b1)) * b1
    w = b2 - float(np.dot(b2, b1)) * b1
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1, v), w))
    return float(np.degrees(np.arctan2(y, x)))


def measure_omega_deg_for_resid(ch: structure.ChainAtoms, pro_resid: int) -> float | None:
    """Measure peptide omega dihedral (CA[i-1]-C[i-1]-N[i]-CA[i]) for residue `pro_resid` (cis-Pro: |omega| < 30 deg)."""
    rid_to_idx = {int(r): i for i, r in enumerate(ch.resids)}
    idx_pro = rid_to_idx.get(int(pro_resid))
    if idx_pro is None or idx_pro == 0:
        return None
    idx_prev = idx_pro - 1
    p_ca0 = ch._atom_coord(idx_prev, "CA")
    p_c0 = ch._atom_coord(idx_prev, "C")
    p_n1 = ch._atom_coord(idx_pro, "N")
    p_ca1 = ch._atom_coord(idx_pro, "CA")
    if any(p is None for p in (p_ca0, p_c0, p_n1, p_ca1)):
        return None
    return compute_dihedral_deg(p_ca0, p_c0, p_n1, p_ca1)  # type: ignore[arg-type]


def detect_pred_s4_range(target_chain: structure.ChainAtoms) -> tuple[int, int]:
    """Auto-detect Sushi4 alignment range (`(1, 84)` for RFD3 1-based renumbered Chain A vs `(549, 632)` for mature numbering)."""
    if target_chain.n_res == 0:
        return optc.S4_ALIGN_RANGE
    span = int(optc.S4_ALIGN_RANGE[1] - optc.S4_ALIGN_RANGE[0])  # 83 -> 84 residues inclusive
    rids = [int(r) for r in target_chain.resids]
    rmin = min(rids)
    if rmin < 100:
        return (rmin, rmin + span)
    return optc.S4_ALIGN_RANGE


def detect_cis_pro_and_ca2_fixed_positions(
    struct_path: Path,
    *,
    binder_chain: str = "B",
    cis_pro_resid: int | None = None,
    ca_cutoff_A: float = 3.2,
    omega_abs_max_deg: float = HARD_GATES["cis_pro_omega_abs_max_deg"],
) -> tuple[list[int], int | None]:
    """Detect remapped 1-based Chain B positions of Ca2+-coordinating QDEND + cis-Pro (|omega| < 30 deg) for LigandMPNN.

    Blocker 1 fix: Ensures cis-Pro is ALWAYS included in `--fixed_residues` (even when `--omit_AA CP` is set)
    so LigandMPNN never mutates the catalytic cis-Pro186!
    Returns `(sorted_fixed_positions_1based, cis_pro_pos_1based)`.
    """
    cx = structure.load_structure(struct_path, target_chain="A", binder_chain=binder_chain)
    b_ch = cx.all_chains.get(binder_chain)
    if b_ch is None or b_ch.n_res == 0:
        return [], None

    # Remap Chain B sorted residue IDs -> 1..len(B) (matching worker.write_mpnn_input_pdb exactly!)
    sorted_rids = sorted({int(r) for r in b_ch.resids})
    remap_1based = {old_r: idx for idx, old_r in enumerate(sorted_rids, start=1)}

    fixed_1based: set[int] = set()
    # 1) Coordinating QDEND residues within `ca_cutoff_A` of Chain O (or any CA) ion
    ca_pts: list[np.ndarray] = []
    if "O" in cx.all_chains and len(cx.all_chains["O"].xyz) > 0:
        ca_pts.append(cx.all_chains["O"].xyz[0])
    else:
        for ch in cx.all_chains.values():
            for i, rn in enumerate(ch.resnames):
                if rn.upper() == "CA":
                    ca_pts.append(ch.xyz[ch._res_atom_indices[i][0]])
                    break
    if ca_pts:
        ca_pt = ca_pts[0]
        for i in range(len(b_ch.xyz)):
            r_idx = int(b_ch.atom_res[i])
            if b_ch.resnames[r_idx].upper() not in m3.CA2_LIGAND_RESNAMES:
                continue
            if b_ch.elements[i].upper() == "O" or b_ch.atom_names[i].upper().startswith("O"):
                if float(np.linalg.norm(b_ch.xyz[i] - ca_pt)) <= float(ca_cutoff_A):
                    rid = int(b_ch.resids[r_idx])
                    if rid in remap_1based:
                        fixed_1based.add(remap_1based[rid])

    # 2) Detect cis-Pro on Chain B (PRO with |omega| < 30 deg) AND/OR explicit `cis_pro_resid`
    detected_cis_1based: list[int] = []
    for r_idx, (rn, rid) in enumerate(zip(b_ch.resnames, b_ch.resids)):
        if rn.upper() != "PRO":
            continue
        om = measure_omega_deg_for_resid(b_ch, int(rid))
        if om is not None and abs(float(om)) < float(omega_abs_max_deg):
            pos1 = remap_1based[int(rid)]
            detected_cis_1based.append(pos1)
            fixed_1based.add(pos1)

    if cis_pro_resid is not None and int(cis_pro_resid) in remap_1based:
        pos1 = remap_1based[int(cis_pro_resid)]
        fixed_1based.add(pos1)
        if pos1 not in detected_cis_1based:
            detected_cis_1based.insert(0, pos1)

    cis_pos = detected_cis_1based[0] if detected_cis_1based else None
    return sorted(fixed_1based), cis_pos


def validate_ca2_cispro_sequence(
    seq: str, *, cis_pro_pos_1based: int, allow_extra_pro: bool = False
) -> tuple[bool, str]:
    """Enforce Pivot 3B sequence hygiene: 0 Cys, 0 N-X-S/T sequon globally, pinned cis-Pro, and (by default) 0 extra Pro."""
    s = seq.strip().upper()
    if not s:
        return False, "empty_sequence"
    if "X" in s:
        return False, f"has_unknown_x={s.count('X')}"
    if "C" in s:
        return False, f"has_cys={s.count('C')}"
    if proposals.sequon_count(s) > 0:
        return False, f"has_sequon={proposals.sequon_count(s)}"
    if not (1 <= int(cis_pro_pos_1based) <= len(s)):
        return False, f"cis_pro_pos_1based={cis_pro_pos_1based}_out_of_range"
    if s[int(cis_pro_pos_1based) - 1] != "P":
        return False, f"cis_pro_missing_at_{cis_pro_pos_1based}"
    if not allow_extra_pro:
        extra_pro = [i + 1 for i, aa in enumerate(s) if aa == "P" and (i + 1) != int(cis_pro_pos_1based)]
        if extra_pro:
            return False, f"extra_pro_at={extra_pro}"
    return True, "ok"


def extract_1afb_6res_cispro_motif(cif_1afb: Path = p3.DEFAULT_1AFB_CIF) -> dict[str, Any]:
    """Extract 1AFB Chain 3 Ca2+ + NGA alignment frame + 6-residue Q185-cisP186-D187-E198-N210-D211 motif + full CRD."""
    cx = structure.load_structure(cif_1afb, target_chain="3", binder_chain="3")
    ch3 = cx.all_chains["3"]
    ca_idx = [i for i, rn in enumerate(ch3.resnames) if rn.upper() == "CA"]
    nga_idx = [i for i, rn in enumerate(ch3.resnames) if rn.upper() == "NGA"]
    if not ca_idx or not nga_idx:
        raise ValueError(f"1AFB Chain 3 missing CA or NGA in {cif_1afb}")
    nga_align_xyz = np.asarray(
        [ch3._atom_coord(nga_idx[0], a) for a in p3.ALIGN_SUGAR_ATOMS], dtype=np.float64
    )
    nga_o3 = ch3._atom_coord(nga_idx[0], "O3")
    assert nga_o3 is not None
    # 1AFB has multiple Ca2+ sites; pick the carbohydrate-binding Ca2+ closest to NGA O3 (< 2.8 A)!
    best_ca_i = min(
        ca_idx,
        key=lambda i: float(np.linalg.norm(ch3.xyz[ch3._res_atom_indices[i][0]] - nga_o3)),
    )
    ca_xyz = ch3.xyz[ch3._res_atom_indices[best_ca_i][0]].copy()
    if float(np.linalg.norm(ca_xyz - nga_o3)) > 2.8:
        raise RuntimeError(f"1AFB closest CA to NGA O3 is {float(np.linalg.norm(ca_xyz - nga_o3)):.2f} A > 2.8 A")

    rid_to_idx = {int(ch3.resids[i]): i for i in range(ch3.n_res) if ch3.resnames[i].upper() in AA3_TO_1}
    motif_6res: list[dict[str, Any]] = []
    for orig_rid in MOTIF_6RES_1AFB:
        r_idx = rid_to_idx[orig_rid]
        comp = ch3.resnames[r_idx].upper()
        atoms_r = [
            (str(ch3.elements[ai]).upper(), str(ch3.atom_names[ai]).strip(), ch3.xyz[ai].copy())
            for ai in ch3._res_atom_indices[r_idx]
        ]
        motif_6res.append(
            {"orig_resid": orig_rid, "comp": comp, "aa": AA3_TO_1[comp], "atoms": atoms_r}
        )

    omega_186 = measure_omega_deg_for_resid(ch3, CIS_PRO_RESID_1AFB)
    if omega_186 is None or abs(omega_186) >= HARD_GATES["cis_pro_omega_abs_max_deg"]:
        raise RuntimeError(f"1AFB cis-Pro186 omega invalid: {omega_186}")

    prot_res: list[dict[str, Any]] = []
    seq_chars: list[str] = []
    for r_idx in range(ch3.n_res):
        comp = ch3.resnames[r_idx].upper()
        if comp not in AA3_TO_1:
            continue
        seq_chars.append(AA3_TO_1[comp])
        atoms_r = [
            (str(ch3.elements[ai]).upper(), str(ch3.atom_names[ai]).strip(), ch3.xyz[ai].copy())
            for ai in ch3._res_atom_indices[r_idx]
        ]
        prot_res.append(
            {"orig_resid": int(ch3.resids[r_idx]), "comp": comp, "aa": AA3_TO_1[comp], "atoms": atoms_r}
        )

    return {
        "source_cif": str(cif_1afb),
        "ca_xyz": ca_xyz,
        "nga_align_xyz": nga_align_xyz,
        "motif_6res": motif_6res,
        "cis_pro186_omega_deg": round(float(omega_186), 2),
        "native_crd_seq": "".join(seq_chars),
        "native_crd_residues": prot_res,
    }


def _write_standard_cif_complex(
    out_cif: Path,
    *,
    target_residues: Sequence[tuple[int, str, Sequence[tuple[str, str, np.ndarray]]]],
    binder_residues: Sequence[tuple[int, str, Sequence[tuple[str, str, np.ndarray]]]],
    glycan_chain: structure.ChainAtoms,
    ca_xyz: np.ndarray,
) -> dict[str, Any]:
    """Write a clean standard mmCIF (`A`=Sushi4-5, `B`=motif/1AFB, `C..N`=12 A3G3F sugars + `_struct_conn`, `O`=CA)."""
    lines: list[str] = [
        f"data_{out_cif.stem}",
        "#",
        f"_entry.id {out_cif.stem}",
        "#",
        "loop_",
        "_struct_conn.id",
        "_struct_conn.conn_type_id",
        "_struct_conn.pdbx_value_order",
        "_struct_conn.ptnr1_label_asym_id",
        "_struct_conn.ptnr1_auth_asym_id",
        "_struct_conn.ptnr1_label_comp_id",
        "_struct_conn.ptnr1_label_seq_id",
        "_struct_conn.ptnr1_auth_seq_id",
        "_struct_conn.ptnr1_label_atom_id",
        "_struct_conn.ptnr2_label_asym_id",
        "_struct_conn.ptnr2_auth_asym_id",
        "_struct_conn.ptnr2_label_comp_id",
        "_struct_conn.ptnr2_label_seq_id",
        "_struct_conn.ptnr2_auth_seq_id",
        "_struct_conn.ptnr2_label_atom_id",
    ]
    for idx_b, (c1, seq1_id, a1, comp1, c2, a2, comp2) in enumerate(c0.A3G3F_COVALENT_BONDS, start=1):
        s1 = str(seq1_id) if seq1_id is not None else "1"
        lines.append(f"covale{idx_b} covale sing {c1} {c1} {comp1} {s1} {s1} {a1} {c2} {c2} {comp2} 1 1 {a2}")

    lines.extend(
        [
            "#",
            "loop_",
            "_atom_site.group_PDB",
            "_atom_site.id",
            "_atom_site.type_symbol",
            "_atom_site.label_atom_id",
            "_atom_site.label_alt_id",
            "_atom_site.label_comp_id",
            "_atom_site.label_asym_id",
            "_atom_site.label_entity_id",
            "_atom_site.label_seq_id",
            "_atom_site.pdbx_PDB_ins_code",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
            "_atom_site.occupancy",
            "_atom_site.B_iso_or_equiv",
            "_atom_site.pdbx_formal_charge",
            "_atom_site.auth_seq_id",
            "_atom_site.auth_comp_id",
            "_atom_site.auth_asym_id",
            "_atom_site.auth_atom_id",
            "_atom_site.pdbx_PDB_model_num",
        ]
    )
    aid = 0
    for rnum, comp, atoms_r in target_residues:
        for el, an, xyz in atoms_r:
            aid += 1
            lines.append(
                f"ATOM {aid} {el} {an} . {comp} A 1 {rnum} ? {xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 1.00 90.00 ? {rnum} {comp} A {an} 1"
            )
    for rnum, comp, atoms_r in binder_residues:
        for el, an, xyz in atoms_r:
            aid += 1
            lines.append(
                f"ATOM {aid} {el} {an} . {comp} B 2 {rnum} ? {xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 1.00 90.00 ? {rnum} {comp} B {an} 1"
            )
    for s_idx, (g_cid, ccd) in enumerate(zip(c0.A3G3F_CHAIN_IDS, c0.A3G3F_EXPECTED_CCDS)):
        ent_id = 3 + s_idx
        for idx in np.nonzero(glycan_chain.atom_res == s_idx)[0]:
            aid += 1
            el = str(glycan_chain.elements[idx]).upper()
            an = str(glycan_chain.atom_names[idx]).strip()
            xyz = glycan_chain.xyz[idx]
            lines.append(
                f"HETATM {aid} {el} {an} . {ccd} {g_cid} {ent_id} . ? {xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 1.00 90.00 ? 1 {ccd} {g_cid} {an} 1"
            )
    aid += 1
    ca_ent = 3 + len(c0.A3G3F_CHAIN_IDS)
    lines.append(
        f"HETATM {aid} CA CA . CA O {ca_ent} . ? {ca_xyz[0]:.3f} {ca_xyz[1]:.3f} {ca_xyz[2]:.3f} 1.00 90.00 2 1 CA O CA 1"
    )
    lines.append("#")
    out_cif.parent.mkdir(parents=True, exist_ok=True)
    out_cif.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"cif_path": str(out_cif), "total_atoms": aid}


def build_rfd3_arm_l_spec(
    input_cif: Path,
    *,
    design_name: str = "w12_rfd3_ca2_armL",
    sushi4_hotspots: Sequence[int] = c0.COMPOSITE_S4_HOTSPOTS_FULL_BARE,
) -> dict[str, Any]:
    """Build `rfd3` (`rc-foundry 0.2.0`, `dialect=2`) JSON spec pinning `CA + GAL(L) + Q185-cisP186-D187-E198-N210-D211`."""
    select_fixed: dict[str, str] = {
        "A549-726": "ALL",
        "B185-187": "ALL",
        "B198": "ALL",
        "B210-211": "ALL",
        "O1": "ALL",  # Ca2+ ion pinned rigidly
        "L1": "ALL",  # Winner GAL(L) pinned rigidly
    }
    for gcid in c0.A3G3F_CHAIN_IDS:
        select_fixed[f"{gcid}1"] = "ALL"

    select_hotspots: dict[str, str] = {f"A{int(r)}": "ALL" for r in sushi4_hotspots}
    select_hotspots["L1"] = "O3,O4,C3,C4"
    select_hotspots["O1"] = "CA"

    return {
        design_name: {
            "dialect": 2,
            "input": str(input_cif),
            "contig": "A549-726,/0,25-40,B185-187,8-12,B198-198,9-13,B210-211,30-45",
            "ligand": ",".join(f"{c}1" for c in list(c0.A3G3F_CHAIN_IDS) + ["O"]),
            "select_fixed_atoms": select_fixed,
            "select_hotspots": select_hotspots,
            "infer_ori_strategy": "hotspots",
            "is_non_loopy": True,
        }
    }


def build_s4s5_ca2_af3_json(
    *,
    name: str,
    full994_seq: str,
    full994_msa_fields: tuple[str, str, list[Any]],
    binder_seq: str,
    include_glycan: bool = True,
    include_ca2: bool = True,
    seed: int = 101,
) -> dict[str, Any]:
    """Build Colab-L4-ready `<= 512` token `Sushi4-5 (178 aa, optional local N624=51 A3G3F) + binder + optional CA` AF3 JSON."""
    s4s5_seq = full994_seq[SUSHI45_START_1BASED - 1 : SUSHI45_END_1BASED].strip().upper()
    if len(s4s5_seq) != 178:
        raise ValueError(f"Expected 178-aa Sushi4-5 slice, got len={len(s4s5_seq)}")
    if include_glycan and s4s5_seq[SUSHI45_LOCAL_N624_1BASED - 1] != "N":
        raise ValueError(f"Expected 'N' at local N624 pos {SUSHI45_LOCAL_N624_1BASED}, got {s4s5_seq[SUSHI45_LOCAL_N624_1BASED - 1]!r}")
    s4s5_unp = predictor.crop_a3m(full994_msa_fields[0], SUSHI45_START_1BASED - 1, SUSHI45_END_1BASED)
    if not s4s5_unp.strip():
        s4s5_unp = f">A\n{s4s5_seq}\n"
    b_seq = binder_seq.strip().upper()
    anchors = (SUSHI45_LOCAL_N624_1BASED,) if include_glycan else ()
    pl = m3.b1.build_batch1_af3_json(
        name=name,
        target_seq=s4s5_seq,
        target_msa_fields=(s4s5_unp, "", []),
        binder_seq=b_seq,
        binder_msa_fields=(f">B\n{b_seq}\n", "", []),
        glycan_anchors_1based=anchors,
        seed=int(seed),
    )
    if include_ca2:
        pl["sequences"].append({"ligand": {"id": "O", "ccdCodes": ["CA"]}})
    return pl


def _resolve_full_bare_cif(preferred: Path) -> Path:
    for cand in (preferred, Path(m3.b1.DEFAULT_FULL_BARE_CIF), DEFAULT_LOCAL_FULL_BARE_CIF):
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"full_bare_model.cif not found at {preferred}, {m3.b1.DEFAULT_FULL_BARE_CIF}, or {DEFAULT_LOCAL_FULL_BARE_CIF}"
    )


def prepare_arm_l_inputs_and_pivot3a_ctl(
    *,
    out_dir: Path,
    cif_1afb: Path = p3.DEFAULT_1AFB_CIF,
    stage_c0_dir: Path = DEFAULT_STAGE_C0_DIR,
    full_bare_cif: Path = DEFAULT_LOCAL_FULL_BARE_CIF,
    full_bare_json: Path | None = None,
) -> dict[str, Any]:
    """Verify W11-42 FullBare veto (Arm L clean, Arm M rejected), write Pivot 3B RFD3 input + Pivot 3A native 1AFB +ctl pairs."""
    full_bare_cif = _resolve_full_bare_cif(full_bare_cif)
    c0_manifest = json.loads((stage_c0_dir / "optionC_stageC0_manifest.json").read_text(encoding="utf-8"))
    comp_cif = stage_c0_dir / "optionC_comp_s4s5_549_726_a3g3f.cif"
    src_raw = Path(c0_manifest["source_cif"])
    src_full994_cif = src_raw if src_raw.exists() else (stage_c0_dir / src_raw.name)
    mitigated_ser = set(int(r) for r in c0_manifest["cut_scar_audit"]["mitigated_ser_resids"])

    # 1) W11-42 FullBareStericMap veto check on all GAL branches
    motif_5 = p3.extract_1afb_qpd_motif(cif_1afb)
    winner_gal, _grafts_5, branch_reports = p3.evaluate_all_gal_branches(
        motif_5, comp_cif, full_bare_cif=full_bare_cif
    )
    arm_l_rep = branch_reports[TARGET_ARM_GAL]
    if not (arm_l_rep["zero_clash_ok"] and arm_l_rep["full_bare_ok"]):
        raise RuntimeError(f"Arm L failed FullBare/clash audit: {arm_l_rep}")
    if float(arm_l_rep["full_bare_min_dist_A"]) < HARD_GATES["full_bare_min_clearance_A"]:
        raise RuntimeError(f"Arm L clearance {arm_l_rep['full_bare_min_dist_A']} A < {HARD_GATES['full_bare_min_clearance_A']} A")
    if branch_reports["M"]["full_bare_ok"]:
        raise RuntimeError(f"Expected W11-42 to reject Arm M Sushi 3 collision, got: {branch_reports['M']}")

    # 2) Extract 6-res Q185-cisP186-D187-E198-N210-D211 motif + full 1AFB CRD and align onto GAL(L)
    motif_6 = extract_1afb_6res_cispro_motif(cif_1afb)
    cx_comp = structure.load_structure(comp_cif, target_chain="A", binder_chain="A")
    gal_l = cx_comp.all_chains[TARGET_ARM_GAL]
    gal_l_pts = np.asarray([gal_l._atom_coord(0, a) for a in p3.ALIGN_SUGAR_ATOMS], dtype=np.float64)
    rot, mc, tc = structure.kabsch_align(motif_6["nga_align_xyz"], gal_l_pts)
    ca_g = (motif_6["ca_xyz"] - mc) @ rot + tc

    motif_6_grafted = [
        (mr["orig_resid"], mr["comp"], [(el, an, (xyz - mc) @ rot + tc) for el, an, xyz in mr["atoms"]])
        for mr in motif_6["motif_6res"]
    ]
    crd_grafted = [
        (mr["orig_resid"], mr["comp"], [(el, an, (xyz - mc) @ rot + tc) for el, an, xyz in mr["atoms"]])
        for mr in motif_6["native_crd_residues"]
    ]

    cx_src = structure.load_structure(src_full994_cif, target_chain="A", binder_chain="B")
    ch_a = cx_src.all_chains["A"]
    ch_g = cx_src.all_chains["G"]
    lo, hi = c0.S4S5_RANGE
    target_res: list[tuple[int, str, list[tuple[str, str, np.ndarray]]]] = []
    for r_idx, (rname, rid) in enumerate(zip(ch_a.resnames, ch_a.resids)):
        rnum = int(rid)
        if not (lo <= rnum <= hi):
            continue
        is_ser = rnum in mitigated_ser
        comp = "SER" if is_ser else str(rname).upper()
        atoms_r = [
            (str(ch_a.elements[idx]).upper(), str(ch_a.atom_names[idx]).strip(), ch_a.xyz[idx])
            for idx in np.nonzero(ch_a.atom_res == r_idx)[0]
            if (not is_ser) or (str(ch_a.atom_names[idx]).strip() in ("N", "CA", "C", "O", "CB"))
        ]
        target_res.append((rnum, comp, atoms_r))

    out_dir.mkdir(parents=True, exist_ok=True)
    rfd3_cif = out_dir / "rfd3_ca2_armL_input.cif"
    rfd3_cif_meta = _write_standard_cif_complex(
        rfd3_cif, target_residues=target_res, binder_residues=motif_6_grafted, glycan_chain=ch_g, ca_xyz=ca_g
    )
    spec_dict = build_rfd3_arm_l_spec(rfd3_cif)
    spec_json = out_dir / "rfd3_ca2_armL_spec.json"
    spec_json.write_text(json.dumps(spec_dict, indent=2) + "\n", encoding="utf-8")

    # Pivot 3A Calibrated +ctl: native 1AFB docked on Arm L + BOTH Colab L4 (<=512) AND work full994 (1536) AF3 pairs!
    ctl_cif = out_dir / "pivot3a_native_1afb_armL.cif"
    ctl_cif_meta = _write_standard_cif_complex(
        ctl_cif, target_residues=target_res, binder_residues=crd_grafted, glycan_chain=ch_g, ca_xyz=ca_g
    )
    fb_seq, fb_msa, msa_on_host = fv._load_full994_seq_and_msa(
        full_bare_json if full_bare_json is not None else Path("/nonexistent/full_bare_data.json"),
        full_bare_cif,
        allow_cif_fallback=True,
    )
    native_seq = motif_6["native_crd_seq"]
    colab_l4_dir = out_dir / "colab_l4"
    work_1536_dir = out_dir / "work_1536"
    colab_l4_dir.mkdir(parents=True, exist_ok=True)
    work_1536_dir.mkdir(parents=True, exist_ok=True)
    ctl_jsons_full994: dict[str, str] = {}
    ctl_jsons_colab_l4: dict[str, str] = {}
    for inc_gly, inc_ca, tag in ((True, True, "pos_ca"), (True, False, "neg_noca"), (False, True, "bare_ca")):
        # 1) Colab L4 <= 512 token triplet isolated in out_dir/colab_l4/ (ONLY AF3 JSONs for --val-json-dir!)
        mode_lbl = "n624" if inc_gly else "bare"
        jn_l4 = f"pivot3a_native_1afb_s4s5_{mode_lbl}_{tag}_s101"
        pl_l4 = build_s4s5_ca2_af3_json(
            name=jn_l4,
            full994_seq=fb_seq,
            full994_msa_fields=fb_msa,
            binder_seq=native_seq,
            include_glycan=inc_gly,
            include_ca2=inc_ca,
            seed=101,
        )
        jp_l4 = colab_l4_dir / f"{jn_l4}.json"
        jp_l4.write_text(json.dumps(pl_l4, indent=2) + "\n", encoding="utf-8")
        ctl_jsons_colab_l4[tag] = str(jp_l4)

        if not inc_gly:
            continue
        # 2) work A100 bkt 1536 pair isolated in out_dir/work_1536/
        jn_f994 = f"pivot3a_native_1afb_full994_n624_{tag}_s101"
        pl_f994 = m3.b1.build_batch1_af3_json(
            name=jn_f994,
            target_seq=fb_seq,
            target_msa_fields=fb_msa,
            binder_seq=native_seq,
            binder_msa_fields=(f">B\n{native_seq}\n", "", []),
            glycan_anchors_1based=(fp.FULL994_N624_POS,),
            seed=101,
        )
        if inc_ca:
            pl_f994["sequences"].append({"ligand": {"id": "O", "ccdCodes": ["CA"]}})
        jp_f994 = work_1536_dir / f"{jn_f994}.json"
        jp_f994.write_text(json.dumps(pl_f994, indent=2) + "\n", encoding="utf-8")
        ctl_jsons_full994[tag] = str(jp_f994)

    colab_l4_tokens_pos = 178 + len(native_seq) + A3G3F_TOKEN_ESTIMATE + 1  # 479 <= 512!
    assert colab_l4_tokens_pos <= 512, f"Pivot 3A Colab L4 tokens {colab_l4_tokens_pos} > 512"

    return {
        "winner_gal_after_w11_42": winner_gal,
        "arm_l_audit": arm_l_rep,
        "arm_m_rejected_by_w11_42": not branch_reports["M"]["full_bare_ok"],
        "cis_pro186_omega_deg": motif_6["cis_pro186_omega_deg"],
        "rfd3_input_cif": rfd3_cif_meta,
        "rfd3_spec_json": str(spec_json),
        "rfd3_spec": spec_dict,
        "pivot3a_ctl_cif": ctl_cif_meta,
        "pivot3a_native_1afb_len": len(native_seq),
        "pivot3a_colab_l4_tokens_pos_ca": colab_l4_tokens_pos,
        "pivot3a_colab_l4_dir": str(colab_l4_dir),
        "pivot3a_work_1536_dir": str(work_1536_dir),
        "pivot3a_af3_jsons_colab_l4": ctl_jsons_colab_l4,
        "pivot3a_af3_jsons_full994": ctl_jsons_full994,
        "full994_msa_on_host": msa_on_host,
    }


def _format_pdb_link_record(
    *,
    atom1: str,
    res1: str,
    chain1: str,
    seq1: int,
    atom2: str,
    res2: str,
    chain2: str,
    seq2: int,
) -> str:
    """Format a standard fixed-column PDB LINK record recognized by Rosetta `-include_sugars`."""
    a1 = f" {atom1.strip():<3s}" if len(atom1.strip()) < 4 else f"{atom1.strip():<4s}"[:4]
    a2 = f" {atom2.strip():<3s}" if len(atom2.strip()) < 4 else f"{atom2.strip():<4s}"[:4]
    return (
        f"LINK        {a1} {res1.strip()[:3]:>3s} {chain1[:1]:1s}{int(seq1):4d}                "
        f"{a2} {res2.strip()[:3]:>3s} {chain2[:1]:1s}{int(seq2):4d}     1555   1555"
    )


def write_rosetta_ca2_input_pdb_and_cst(
    struct_path: Path,
    out_pdb: Path,
    out_cst: Path,
    *,
    winner_gal: str = TARGET_ARM_GAL,
    ca_cutoff_A: float = 3.2,
    dist_A: float = HARD_GATES["harmonic_dist_A"],
    sd_A: float = HARD_GATES["harmonic_sd_A"],
) -> dict[str, Any]:
    """Convert CIF/PDB -> Rosetta-valid PDB (`LINK` + `ATOM` + sugar/CA `HETATM`) & dynamic `AtomPair` CST.

    Blocker 3 fix:
      - Matches `polar_energy._format_pdb_atom` conventions (`HETATM` sugars + `CA` with col 77-78 `CA`)
        and emits explicit PDB `LINK` records for all 12 A3G3F glycosidic/N-linked bonds (auto-remapping
        Chain A N624 to `51` if Chain A is 1-based renumbered or `599` if mature-numbered).
      - Dynamically reads the EXACT residue numbers & chains written into `out_pdb` to generate Rosetta
        `AtomPair HARMONIC 2.40 0.15` constraints — NEVER hardcodes `"185B"`, `"187B"`, etc.!
    """
    cx = structure.load_structure(
        struct_path, target_chain="A", binder_chain="B", glycan_chain_ids=m3.SINGLE_GLYCAN_CHAINS
    )
    t_ch = cx.all_chains.get("A")
    b_ch = cx.all_chains.get("B")
    if b_ch is None or b_ch.n_res == 0:
        raise ValueError(f"Binder chain B missing in {struct_path}")

    # Determine N624 anchor residue number on Chain A (599 if mature 549..726, else local 51 if 1..178)
    n624_resnum_a = fp.FULL994_N624_POS
    if t_ch is not None and t_ch.n_res > 0:
        a_rids = [int(r) for r in t_ch.resids]
        if fp.FULL994_N624_POS in a_rids:
            n624_resnum_a = fp.FULL994_N624_POS
        elif SUSHI45_LOCAL_N624_1BASED in a_rids:
            n624_resnum_a = SUSHI45_LOCAL_N624_1BASED
        else:
            n624_resnum_a = a_rids[0] + (SUSHI45_LOCAL_N624_1BASED - 1)

    # Emit 11 intra-glycan LINK records (omitting cross-chain ASN A -> NAG C LINK which triggers Rosetta 2021.16
    # `branch 1 == 0` UtilityExitException when ASN & NAG are separate chains; empirically verified RC=0 & -5930 REU fa_rep!).
    lines: list[str] = []
    n_links = 0
    for c1, seq1_id, a1, comp1, c2, a2, comp2 in c0.A3G3F_COVALENT_BONDS:
        if c1 == "A":
            continue
        if c1 not in cx.all_chains or c2 not in cx.all_chains:
            continue
        s1 = int(cx.all_chains[c1].resids[0])
        s2 = int(cx.all_chains[c2].resids[0])
        lines.append(
            _format_pdb_link_record(
                atom1=a1, res1=comp1, chain1=c1, seq1=s1,
                atom2=a2, res2=comp2, chain2=c2, seq2=s2,
            )
        )
        n_links += 1

    # Write ATOM (A, B) + HETATM (C..N sugars, O CA) matching polar_energy._format_pdb_atom
    serial = 1
    chain_order: list[str] = []
    for cid in ("A", "B", *c0.A3G3F_CHAIN_IDS, "O"):
        if cid in cx.all_chains and len(cx.all_chains[cid].xyz) > 0:
            chain_order.append(cid)
    gly_or_ca = set(c0.A3G3F_CHAIN_IDS) | {"O"}

    for cid in chain_order:
        ch = cx.all_chains[cid]
        rec = "HETATM" if cid in gly_or_ca else "ATOM"
        for i in range(len(ch.xyz)):
            r_idx = int(ch.atom_res[i])
            el = "CA" if ch.resnames[r_idx].upper() == "CA" else ch.elements[i]
            lines.append(
                polar_energy._format_pdb_atom(
                    serial=serial,
                    atom_name=ch.atom_names[i],
                    res_name=ch.resnames[r_idx],
                    chain_id=cid,
                    res_seq=int(ch.resids[r_idx]),
                    xyz=ch.xyz[i],
                    element=el,
                    record=rec,
                )
            )
            serial += 1
        lines.append(f"TER   {serial:5d}")
        serial += 1
    lines.append("END")

    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Dynamically derive AtomPair HARMONIC constraints from the EXACT residue numbers written into out_pdb!
    ca_ch = cx.all_chains.get("O")
    if ca_ch is None or len(ca_ch.xyz) == 0:
        raise ValueError(f"Chain O (CA) missing in {struct_path}")
    ca_pt = ca_ch.xyz[0]
    ca_res_id = f"{int(ca_ch.resids[0])}O"

    gal_ch = cx.all_chains.get(winner_gal)
    if gal_ch is None or gal_ch.n_res == 0:
        raise ValueError(f"Winner GAL chain {winner_gal!r} missing in {struct_path}")
    gal_res_id = f"{int(gal_ch.resids[0])}{winner_gal}"

    binder_ox: list[tuple[str, str]] = []
    for i in range(len(b_ch.xyz)):
        r_idx = int(b_ch.atom_res[i])
        if b_ch.resnames[r_idx].upper() not in m3.CA2_LIGAND_RESNAMES:
            continue
        an = b_ch.atom_names[i].strip().upper()
        el = b_ch.elements[i].strip().upper()
        if el == "O" or an.startswith("O"):
            if float(np.linalg.norm(b_ch.xyz[i] - ca_pt)) <= float(ca_cutoff_A):
                binder_ox.append((an, f"{int(b_ch.resids[r_idx])}B"))

    write_rosetta_ca2_harmonic_cst(
        out_cst,
        ca_res_id=ca_res_id,
        gal_res_id=gal_res_id,
        binder_oxygen_atoms=binder_ox,
        dist_A=dist_A,
        sd_A=sd_A,
    )
    return {
        "pdb_path": str(out_pdb),
        "cst_path": str(out_cst),
        "n_links": n_links,
        "ca_res_id": ca_res_id,
        "gal_res_id": gal_res_id,
        "n_binder_oxygen_csts": len(binder_ox),
        "binder_oxygen_csts": binder_ox,
    }


def write_rosetta_ca2_harmonic_cst(
    cst_path: Path,
    *,
    ca_res_id: str,
    gal_res_id: str,
    binder_oxygen_atoms: Sequence[tuple[str, str]],
    dist_A: float = HARD_GATES["harmonic_dist_A"],
    sd_A: float = HARD_GATES["harmonic_sd_A"],
) -> Path:
    """Write Rosetta AtomPair HARMONIC Ca2+-O constraints (2.40 +/- 0.15 A) for QDEND oxygens + GAL(L) O3/O4."""
    lines: list[str] = [
        f"# Wave 12 Track 3 RFD3 Ca2+ harmonic coordination constraints ({dist_A:.2f} +/- {sd_A:.2f} A)",
        f"AtomPair O3 {gal_res_id} CA {ca_res_id} HARMONIC {dist_A:.2f} {sd_A:.2f}",
        f"AtomPair O4 {gal_res_id} CA {ca_res_id} HARMONIC {dist_A:.2f} {sd_A:.2f}",
    ]
    for atom_name, res_id in binder_oxygen_atoms:
        lines.append(f"AtomPair {atom_name} {res_id} CA {ca_res_id} HARMONIC {dist_A:.2f} {sd_A:.2f}")
    cst_path.parent.mkdir(parents=True, exist_ok=True)
    cst_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cst_path


def build_rosetta_ca2_fastrelax_cmd(
    *,
    rosetta_bin: Path,
    rosetta_db: Path,
    in_pdb: Path,
    cst_file: Path,
    out_dir: Path,
    cst_weight: float = 5.0,
    max_iter: int | None = None,
) -> list[str]:
    """Build Rosetta `-include_sugars -auto_setup_metals -ignore_unrecognized_res false -relax:fast` command."""
    cmd = [
        str(rosetta_bin),
        "-database", str(rosetta_db),
        "-in:file:s", str(in_pdb),
        "-out:path:all", str(out_dir),
        "-out:pdb",
        "-nstruct", "1",
        "-include_sugars",
        "-auto_setup_metals",
        "-ignore_unrecognized_res", "false",
        "-relax:fast",
        "-constraints:cst_fa_file", str(cst_file),
        "-constraints:cst_fa_weight", f"{float(cst_weight):.2f}",
        "-relax:constrain_relax_to_start_coords",
        "-relax:coord_constrain_sidechains",
        "-relax:ramp_constraints", "false",
        "-ex1", "-ex2aro",
        "-overwrite",
    ]
    if max_iter is not None:
        cmd.extend(["-relax:default_repeats", "1", "-default_max_cycles", str(int(max_iter))])
    return cmd


def build_rfd3_design_cmd(
    *,
    rfd3_bin: Path,
    ckpt_path: Path,
    inputs_json: Path,
    out_dir: Path,
    n_batches: int = 4,
    batch_size: int = 8,
    seed: int = 20263301,
) -> list[str]:
    """Build deterministic `rfd3 design` CLI invocation for Pivot 3B on work A100-80GB."""
    return [
        str(rfd3_bin),
        "design",
        f"inputs={inputs_json}",
        f"out_dir={out_dir}",
        f"ckpt_path={ckpt_path}",
        f"n_batches={int(n_batches)}",
        f"diffusion_batch_size={int(batch_size)}",
        f"seed={int(seed)}",
        "prevalidate_inputs=true",
    ]


def build_pivot3b_ligandmpnn_cmd(
    *,
    mpnn_py: Path,
    mpnn_dir: Path,
    pdb_path: Path,
    out_folder: Path,
    fixed_positions_1based: Sequence[int],
    cis_pro_pos_1based: int | None = None,
    lig_ckpt: Path = DEFAULT_LIG_MPNN_CKPT,
    sc_ckpt: Path = DEFAULT_LIG_MPNN_SC_CKPT,
    seed: int = 20263301,
    n_samples: int = 8,
) -> list[str]:
    """Build LigandMPNN command with BOTH CA (col 77-78) + GAL context, sidechain packing, and fixed QDEND + cis-Pro."""
    merged_fixed = {int(x) for x in fixed_positions_1based}
    if cis_pro_pos_1based is not None:
        merged_fixed.add(int(cis_pro_pos_1based))
    fixed_tokens = [f"B{p}" for p in sorted(merged_fixed)]
    if cis_pro_pos_1based is not None and f"B{int(cis_pro_pos_1based)}" not in fixed_tokens:
        raise AssertionError(f"cis-Pro position B{cis_pro_pos_1based} missing from --fixed_residues!")
    fixed_str = " ".join(fixed_tokens)
    cmd = [
        str(mpnn_py),
        str(mpnn_dir / "run.py"),
        "--model_type", "ligand_mpnn",
        "--checkpoint_ligand_mpnn", str(lig_ckpt),
        "--pdb_path", str(pdb_path),
        "--out_folder", str(out_folder),
        "--chains_to_design", "B",
        "--omit_AA", "CP",
        "--bias_AA", "C:-100,P:-100,N:-2.5,A:-0.5",
        "--ligand_mpnn_use_atom_context", "1",
        "--ligand_mpnn_use_side_chain_context", "1",
        "--pack_side_chains", "1",
        "--checkpoint_path_sc", str(sc_ckpt),
        "--number_of_packs_per_design", "1",
        "--temperature", "0.15",
        "--batch_size", str(int(n_samples)),
        "--number_of_batches", "1",
        "--seed", str(int(seed)),
    ]
    if fixed_str:
        cmd.extend(["--fixed_residues", fixed_str])
    return cmd


def score_track3_rfd3_ca2_design(
    struct_path: Path,
    *,
    cis_pro_resid: int,
    full_bare_map: structure.FullBareStericMap | None = None,
    winner_gal: str = TARGET_ARM_GAL,
    enforce_bsa_gate: bool = True,
) -> dict[str, Any]:
    """Apply Pivot 3B hard gates: FullBare==0 (auto-detects A 1..84 vs 549..632), |omega(cis-Pro)|<30, >=5 prot O in [2.1,2.9], GAL O3/O4, BSA>=450."""
    cx = structure.load_structure(
        struct_path, target_chain="A", binder_chain="B", glycan_chain_ids=m3.SINGLE_GLYCAN_CHAINS
    )
    t_ch = cx.target
    b_ch = cx.binder

    ca_sc = m3.score_ca2_coordination_from_cif(
        struct_path,
        winner_gal=winner_gal,
        min_coord_A=HARD_GATES["ca2_coord_min_A"],
        max_coord_A=HARD_GATES["ca2_coord_max_A"],
        min_binder_oxygens=HARD_GATES["ca2_min_prot_oxygens"],
    )
    omega = measure_omega_deg_for_resid(b_ch, cis_pro_resid)
    cis_pro_ok = (omega is not None) and (abs(float(omega)) < HARD_GATES["cis_pro_omega_abs_max_deg"])

    bsa_prot = float(optc._compute_bsa(b_ch, t_ch)) if (t_ch.n_res > 0 and b_ch.n_res > 0) else 0.0
    bsa_sweet_ok = HARD_GATES["bsa_prot_min_A2"] <= bsa_prot <= HARD_GATES["bsa_prot_sweet_max_A2"]
    bsa_gate_ok = HARD_GATES["bsa_prot_min_A2"] <= bsa_prot <= HARD_GATES["bsa_prot_max_A2"]

    pred_s4_range = detect_pred_s4_range(t_ch)
    fb_clashes = 0
    if full_bare_map is not None:
        cx_fb = structure.ComplexCoords(
            target=t_ch, binder=b_ch, all_chains={"A": t_ch, "B": b_ch}, glycan_chains={}
        )
        fb_clashes = int(
            structure.compute_full_bare_steric_clashes(
                cx_fb, full_bare_map, pred_s4_range=pred_s4_range, cutoff=3.0, target_chain="A", binder_chain="B"
            )["full_bare_clash_atoms"]
        )

    b_seq = "".join(AA3_TO_1.get(rn.upper(), "X") for rn in b_ch.resnames)
    rid_list = [int(r) for r in b_ch.resids]
    cis_pos_1based = (rid_list.index(int(cis_pro_resid)) + 1) if int(cis_pro_resid) in rid_list else -1
    hyg_ok, hyg_reason = validate_ca2_cispro_sequence(b_seq, cis_pro_pos_1based=cis_pos_1based)

    hard_pass = (
        fb_clashes <= HARD_GATES["full_bare_clash_max"]
        and cis_pro_ok
        and bool(ca_sc["ca2_bridge_ok"])
        and hyg_ok
        and (bsa_gate_ok if enforce_bsa_gate else True)
    )
    return {
        "hard_pass": bool(hard_pass),
        "pred_s4_range_used": list(pred_s4_range),
        "bsa_prot_A2": round(bsa_prot, 1),
        "bsa_450_650_ok": bool(bsa_sweet_ok),
        "bsa_450_850_ok": bool(bsa_gate_ok),
        "full_bare_clash_atoms": int(fb_clashes),
        "cis_pro_resid": int(cis_pro_resid),
        "cis_pro_omega_deg": None if omega is None else round(float(omega), 2),
        "cis_pro_omega_ok": bool(cis_pro_ok),
        "hygiene_ok": bool(hyg_ok),
        "hygiene_reason": hyg_reason,
        **ca_sc,
    }


def collect_and_gunzip_rfd3_backbones(rfd3_out: Path) -> list[Path]:
    """Collect `rfd3/engine.py` outputs (`*.cif.gz`, `*.cif`, `*.pdb`), gunzipping `.cif.gz` to plain `.cif` before parsing."""
    raw_paths = sorted(
        list(rfd3_out.rglob("*.cif.gz")) + list(rfd3_out.rglob("*.cif")) + list(rfd3_out.rglob("*.pdb"))
    )
    resolved: list[Path] = []
    seen: set[Path] = set()
    for p in raw_paths:
        if "trajectory" in p.name.lower():
            continue
        if p.name.endswith(".cif.gz"):
            plain_cif = p.with_suffix("")  # foo.cif.gz -> foo.cif
            if not plain_cif.exists() or plain_cif.stat().st_size == 0:
                with gzip.open(p, "rb") as src_fh:
                    data = src_fh.read()
                plain_cif.write_bytes(data)
            target = plain_cif
        else:
            target = p
        if target not in seen:
            seen.add(target)
            resolved.append(target)
    return sorted(resolved)


def resolve_packed_pdb_for_mpnn_id(mpnn_out: Path, mpnn_id: int) -> Path:
    """Resolve exact `packed/*_packed_{K}_1.pdb` for LigandMPNN FASTA `id=K`; fail loud if missing (never fall back!)."""
    packed_dir = mpnn_out / "packed"
    matches = sorted(packed_dir.glob(f"*_packed_{int(mpnn_id)}_1.pdb")) if packed_dir.exists() else []
    if not matches:
        raise FileNotFoundError(
            f"Missing LigandMPNN packed PDB matching '*_packed_{int(mpnn_id)}_1.pdb' under {packed_dir}"
        )
    return matches[0]


BACKBONE_CB_ATOMS = frozenset({"N", "CA", "C", "O", "CB"})


def compute_pre_rosetta_full_bare_bb_clashes(
    struct_path: Path,
    full_bare_map: structure.FullBareStericMap | None,
    *,
    cutoff: float = 3.0,
) -> int:
    """Count binder backbone+CB (`N,CA,C,O,CB`, W11-44 safe) clashes `< cutoff` A against intact FullBareStericMap."""
    if full_bare_map is None:
        return 0
    cx = structure.load_structure(struct_path, target_chain="A", binder_chain="B")
    t_ch, b_ch = cx.target, cx.binder
    if t_ch.n_res == 0 or b_ch.n_res == 0 or len(b_ch.xyz) == 0:
        return 0
    keep = [i for i, an in enumerate(b_ch.atom_names) if an.strip().upper() in BACKBONE_CB_ATOMS]
    if not keep:
        keep = list(range(len(b_ch.xyz)))
    b_bb = structure.ChainAtoms(
        chain_id=b_ch.chain_id,
        resnames=list(b_ch.resnames),
        resids=list(b_ch.resids),
        atom_names=[b_ch.atom_names[i] for i in keep],
        elements=[b_ch.elements[i] for i in keep],
        xyz=b_ch.xyz[keep],
        atom_res=b_ch.atom_res[keep],
    )
    pred_s4 = detect_pred_s4_range(t_ch)
    cx_bb = structure.ComplexCoords(
        target=t_ch, binder=b_bb, all_chains={"A": t_ch, "B": b_bb}, glycan_chains={}
    )
    res = structure.compute_full_bare_steric_clashes(
        cx_bb, full_bare_map, pred_s4_range=pred_s4, cutoff=cutoff, target_chain="A", binder_chain="B"
    )
    return int(res["full_bare_clash_atoms"])


def should_skip_ligandmpnn(mpnn_out: Path, bb_id: str, *, force: bool = False) -> bool:
    """Return True when existing LigandMPNN FASTA can be resumed without re-running LigandMPNN."""
    return (not force) and (mpnn_out / "seqs" / f"{bb_id}_in.fa").exists()


def _parse_mpnn_cispro_seqs(fa_path: Path, *, binder_len: int, cis_pro_pos_1based: int) -> list[dict[str, Any]]:
    """Parse LigandMPNN FASTA (multi-chain `:`/`/` safe, W11-49) preserving exact `id=K` & Pivot 3B hygiene."""
    if not fa_path.exists():
        return []
    recs: list[dict[str, Any]] = []
    hdr = ""
    buf: list[str] = []
    for raw in fa_path.read_text(encoding="utf-8").splitlines():
        ln = raw.strip()
        if not ln:
            continue
        if ln.startswith(">"):
            if hdr and buf:
                recs.append({"header": hdr, "sequence": "".join(buf).strip().upper()})
            hdr, buf = ln, []
        else:
            buf.append(ln)
    if hdr and buf:
        recs.append({"header": hdr, "sequence": "".join(buf).strip().upper()})

    seen: set[str] = set()
    clean: list[dict[str, Any]] = []
    # Skip entry 0 (native/input sequence); split multi-chain `A:B` / `A/B` and pick Chain B matching `binder_len`!
    for fallback_idx, rec in enumerate(recs[1:], start=1):
        raw_seq = rec["sequence"]
        parts = [p for p in re.split(r"[:/]", raw_seq) if p]
        seq = next((p for p in reversed(parts) if len(p) == int(binder_len)), parts[-1] if parts else "")
        if len(seq) != int(binder_len) or seq in seen:
            continue
        ok, _ = validate_ca2_cispro_sequence(seq, cis_pro_pos_1based=cis_pro_pos_1based)
        if not ok:
            continue
        seen.add(seq)
        conf = 0.0
        for tok in rec["header"].split(","):
            if "overall_confidence=" in tok:
                try:
                    conf = float(tok.split("=", 1)[1].strip())
                except ValueError:
                    pass
        m_id = re.search(r"\bid\s*=\s*(\d+)", rec["header"])
        mpnn_id = int(m_id.group(1)) if m_id else int(fallback_idx)
        clean.append({"mpnn_id": mpnn_id, "sequence": seq, "mpnn_conf": conf})
    clean.sort(key=lambda x: (-float(x["mpnn_conf"]), int(x["mpnn_id"])))
    return clean


class ExclusiveGpuLock:
    """Non-blocking exclusive fcntl.flock on wave12_gpu.lock: acquired ONLY for GPU stages and released BEFORE CPU Rosetta."""

    def __init__(self, lock_path: Path) -> None:
        self.lock_path = Path(lock_path)
        self._fh: Any | None = None

    @property
    def is_held(self) -> bool:
        return self._fh is not None

    def acquire(self) -> None:
        if self._fh is not None:
            return
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = self.lock_path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            fh.close()
            raise RuntimeError(
                f"Another Wave 12 GPU job already holds exclusive lock {self.lock_path}; aborting --run cleanly."
            ) from exc
        self._fh = fh

    def release(self) -> None:
        if self._fh is not None:
            fh = self._fh
            self._fh = None
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            finally:
                fh.close()


def run_parallel_rosetta_relax_and_score(
    jobs: Sequence[dict[str, Any]],
    *,
    relax_dir: Path,
    rosetta_relax_bin: Path,
    rosetta_db: Path,
    full_bare_map: structure.FullBareStericMap | None,
    rosetta_workers: int = DEFAULT_ROSETTA_WORKERS,
    winner_gal: str = TARGET_ARM_GAL,
    force: bool = False,
    run_cmd_fn: Any = None,
) -> list[dict[str, Any]]:
    """Run Rosetta FastRelax + post-relax scoring in parallel across isolated per-design directories in deterministic order."""
    if not jobs:
        return []
    cmd_runner = worker.run_cmd if run_cmd_fn is None else run_cmd_fn
    max_workers = max(1, min(int(rosetta_workers), len(jobs)))

    def _run_one(order_idx: int, job: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        did = str(job["did"])
        r_out_sub = relax_dir / did
        r_out_sub.mkdir(parents=True, exist_ok=True)
        src_for_relax = Path(job["src_for_relax"])
        r_in_pdb = r_out_sub / f"{did}_rosetta_in.pdb"
        r_cst = r_out_sub / f"{did}.cst"
        ros_meta = write_rosetta_ca2_input_pdb_and_cst(
            src_for_relax, r_in_pdb, r_cst, winner_gal=winner_gal
        )
        relaxed_pdbs = sorted(r_out_sub.glob("*_0001.pdb"))
        if not relaxed_pdbs or force:
            ros_cmd = build_rosetta_ca2_fastrelax_cmd(
                rosetta_bin=rosetta_relax_bin,
                rosetta_db=rosetta_db,
                in_pdb=r_in_pdb,
                cst_file=r_cst,
                out_dir=r_out_sub,
            )
            cmd_runner(ros_cmd, env={"OMP_NUM_THREADS": "1"}, log_path=r_out_sub / f"{did}_relax.log")
            relaxed_pdbs = sorted(r_out_sub.glob("*_0001.pdb"))
        eval_struct = relaxed_pdbs[0] if relaxed_pdbs else r_in_pdb

        cis_pro_1based = int(job["cis_pro_pos_1based"])
        cx_ev = structure.load_structure(eval_struct, target_chain="A", binder_chain="B")
        b_rids = sorted({int(r) for r in cx_ev.binder.resids})
        cis_rid_ev = b_rids[cis_pro_1based - 1] if 1 <= cis_pro_1based <= len(b_rids) else -1
        gate = score_track3_rfd3_ca2_design(
            eval_struct, cis_pro_resid=cis_rid_ev, full_bare_map=full_bare_map, winner_gal=winner_gal
        )
        row: dict[str, Any] = {
            "design_id": did,
            "bb_id": str(job["bb_id"]),
            "seq_source": str(job.get("seq_source", "ligandmpnn")),
            "mpnn_id": job.get("mpnn_id"),
            "packed_pdb": str(src_for_relax),
            "sequence": str(job["sequence"]),
            "mpnn_conf": job.get("mpnn_conf"),
            "pre_full_bare_bb_clashes": int(job.get("pre_full_bare_bb_clashes", 0)),
            "fixed_positions_1based": list(job.get("fixed_positions_1based", [])),
            "cis_pro_pos_1based": cis_pro_1based,
            "rosetta_relaxed": True,
            "relaxed_pdb": str(eval_struct),
            "rosetta_meta": ros_meta,
            "eval_struct": str(eval_struct),
            **gate,
        }
        if "mpnn_trigger" in job:
            row["mpnn_trigger"] = job["mpnn_trigger"]
        if job.get("seq_source") == "rfd4_native":
            native_geom_pass = bool(
                gate["full_bare_clash_atoms"] <= HARD_GATES["full_bare_clash_max"]
                and gate["cis_pro_omega_ok"]
                and gate["ca2_bridge_ok"]
                and gate["bsa_450_850_ok"]
            )
            row["native_geometry_pass"] = native_geom_pass
            row["native_trans_pro_only_pass"] = bool(
                native_geom_pass and not job.get("native_strict_0_extra_pro_ok", False)
            )
            row["native_strict_0_extra_pro_ok"] = job.get("native_strict_0_extra_pro_ok")
            row["native_extra_pro_positions"] = job.get("native_extra_pro_positions")
        elif "native_strict_0_extra_pro_ok" in job:
            row["native_geometry_pass"] = None
            row["native_trans_pro_only_pass"] = None
            row["native_strict_0_extra_pro_ok"] = None
            row["native_extra_pro_positions"] = None
        return order_idx, row

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_run_one, idx, job) for idx, job in enumerate(jobs)]
        indexed_rows = [f.result() for f in futs]
    indexed_rows.sort(key=lambda pair: pair[0])
    return [r for _, r in indexed_rows]


def score_track3_candidates_without_rosetta(
    jobs: Sequence[dict[str, Any]],
    *,
    full_bare_map: structure.FullBareStericMap | None,
    rosetta_workers: int = DEFAULT_ROSETTA_WORKERS,
    winner_gal: str = TARGET_ARM_GAL,
) -> list[dict[str, Any]]:
    """W11-51 fast pre-AF3 scoring path (`--skip-rosetta-relax`, default True): scores packed/native PDB directly without Rosetta."""
    if not jobs:
        return []
    max_workers = max(1, min(int(rosetta_workers), len(jobs)))

    def _score_one(order_idx: int, job: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        did = str(job["did"])
        src_pdb = Path(job["src_for_relax"])
        cis_pro_1based = int(job["cis_pro_pos_1based"])
        cx_ev = structure.load_structure(src_pdb, target_chain="A", binder_chain="B")
        b_rids = sorted({int(r) for r in cx_ev.binder.resids})
        cis_rid_ev = b_rids[cis_pro_1based - 1] if 1 <= cis_pro_1based <= len(b_rids) else -1
        gate = score_track3_rfd3_ca2_design(
            src_pdb, cis_pro_resid=cis_rid_ev, full_bare_map=full_bare_map, winner_gal=winner_gal
        )
        row: dict[str, Any] = {
            "design_id": did,
            "bb_id": str(job["bb_id"]),
            "seq_source": str(job.get("seq_source", "ligandmpnn")),
            "mpnn_id": job.get("mpnn_id"),
            "packed_pdb": str(src_pdb),
            "sequence": str(job["sequence"]),
            "mpnn_conf": job.get("mpnn_conf"),
            "pre_full_bare_bb_clashes": int(job.get("pre_full_bare_bb_clashes", 0)),
            "fixed_positions_1based": list(job.get("fixed_positions_1based", [])),
            "cis_pro_pos_1based": cis_pro_1based,
            "rosetta_relaxed": False,
            "relaxed_pdb": str(src_pdb),
            "rosetta_meta": None,
            "eval_struct": str(src_pdb),
            **gate,
        }
        if "mpnn_trigger" in job:
            row["mpnn_trigger"] = job["mpnn_trigger"]
        if job.get("seq_source") == "rfd4_native":
            native_geom_pass = bool(
                gate["full_bare_clash_atoms"] <= HARD_GATES["full_bare_clash_max"]
                and gate["cis_pro_omega_ok"]
                and gate["ca2_bridge_ok"]
                and gate["bsa_450_850_ok"]
            )
            row["native_geometry_pass"] = native_geom_pass
            row["native_trans_pro_only_pass"] = bool(
                native_geom_pass and not job.get("native_strict_0_extra_pro_ok", False)
            )
            row["native_strict_0_extra_pro_ok"] = job.get("native_strict_0_extra_pro_ok")
            row["native_extra_pro_positions"] = job.get("native_extra_pro_positions")
        elif "native_strict_0_extra_pro_ok" in job:
            row["native_geometry_pass"] = None
            row["native_trans_pro_only_pass"] = None
            row["native_strict_0_extra_pro_ok"] = None
            row["native_extra_pro_positions"] = None
        return order_idx, row

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_score_one, idx, job) for idx, job in enumerate(jobs)]
        indexed_rows = [f.result() for f in futs]
    indexed_rows.sort(key=lambda pair: pair[0])
    return [r for _, r in indexed_rows]


def run_track3_rfd3_ca2_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    """Execute full resumable Pivot 3B + Pivot 3A pipeline on work; GPU lock held ONLY for GPU stages and released BEFORE parallel Rosetta."""
    gpu_lock = ExclusiveGpuLock(Path(getattr(args, "gpu_lock_path", DEFAULT_GPU_LOCK_PATH)))
    done_rfd3 = args.run_dir / ".done_rfd3"
    need_rfd3 = bool(getattr(args, "force", False)) or not done_rfd3.exists()
    if need_rfd3:
        gpu_lock.acquire()
    try:
        t0 = time.time()
        args.run_dir.mkdir(parents=True, exist_ok=True)
        inputs_dir = args.run_dir / "inputs"
        rfd3_out = args.run_dir / "rfd3_out"
        mpnn_dir = args.run_dir / "mpnn"
        relax_dir = args.run_dir / "rosetta_relax"
        bundle_dir = args.run_dir / "colab_l4_af3_bundle"
        for d in (inputs_dir, rfd3_out, mpnn_dir, relax_dir, bundle_dir):
            d.mkdir(parents=True, exist_ok=True)

        fb_cif = _resolve_full_bare_cif(args.full_bare_cif)
        fb_json = args.full_bare_json if args.full_bare_json.exists() else None
        smap = structure.load_full_bare_steric_map(
            fb_cif, s4_range=optc.S4_ALIGN_RANGE, exclude_ranges=((549, 726),)
        )

        # Stage 0: Prep Arm L RFD3 inputs + Pivot 3A native 1AFB +ctl pairs
        prep = prepare_arm_l_inputs_and_pivot3a_ctl(
            out_dir=inputs_dir,
            cif_1afb=args.cif_1afb,
            stage_c0_dir=args.stage_c0_dir,
            full_bare_cif=fb_cif,
            full_bare_json=fb_json,
        )
        (args.run_dir / ".done_prep").write_text(_utc_now() + "\n", encoding="utf-8")

        # Stage 1 (GPU): RFD3 diffusion (`dialect=2`, `select_fixed_atoms`, resumable `.done_rfd3`)
        if need_rfd3:
            gpu_lock.acquire()
            rfd3_cmd = build_rfd3_design_cmd(
                rfd3_bin=args.rfd3_bin,
                ckpt_path=args.rfd3_ckpt,
                inputs_json=Path(prep["rfd3_spec_json"]),
                out_dir=rfd3_out,
                n_batches=args.n_batches,
                batch_size=args.batch_size,
                seed=args.seed,
            )
            worker.run_cmd(rfd3_cmd, log_path=args.run_dir / "rfd3_armL.log")
            done_rfd3.write_text(_utc_now() + "\n", encoding="utf-8")

        # Fix A: glob *.cif.gz (rfd3/engine.py output!) in addition to *.cif / *.pdb, gunzipping to plain .cif!
        gen_cifs = collect_and_gunzip_rfd3_backbones(rfd3_out)
        if not gen_cifs:
            raise RuntimeError(f"RFD3 produced 0 backbone structures under {rfd3_out}")

        # Stage 2 (GPU if MPNN needed, else pure CPU resume): collect Rosetta jobs while filtering FullBare > 0 pre-Rosetta
        fb_seq, fb_msa, _ = fv._load_full994_seq_and_msa(
            fb_json if fb_json is not None else Path("/nonexistent/full_bare_data.json"),
            fb_cif,
            allow_cif_fallback=True,
        )
        rows: list[dict[str, Any]] = []
        rosetta_jobs: list[dict[str, Any]] = []
        colab_bundle_jobs: list[dict[str, Any]] = []

        for bb_idx, bb_path in enumerate(gen_cifs, start=1):
            bb_id = f"w12_rfd3_ca2L_{bb_idx:03d}"
            fixed_pos, cis_pro_1based = detect_cis_pro_and_ca2_fixed_positions(bb_path, binder_chain="B")
            if cis_pro_1based is None:
                rows.append({"bb_id": bb_id, "bb_path": str(bb_path), "hard_pass": False, "status": "reject_no_cis_pro"})
                continue

            pre_fb = compute_pre_rosetta_full_bare_bb_clashes(bb_path, smap)
            if pre_fb > HARD_GATES["full_bare_clash_max"]:
                rows.append(
                    {
                        "bb_id": bb_id,
                        "bb_path": str(bb_path),
                        "pre_full_bare_bb_clashes": pre_fb,
                        "hard_pass": False,
                        "status": "reject_pre_rosetta_full_bare_clash",
                    }
                )
                continue

            mpnn_pdb = mpnn_dir / f"{bb_id}_in.pdb"
            mpnn_out = mpnn_dir / bb_id
            fa_path = mpnn_out / "seqs" / f"{bb_id}_in.fa"
            if should_skip_ligandmpnn(mpnn_out, bb_id, force=args.force):
                b_len = structure.load_structure(bb_path, target_chain="A", binder_chain="B").binder.n_res
            else:
                gpu_lock.acquire()
                b_len, _ = worker.write_mpnn_input_pdb(
                    bb_path, mpnn_pdb, include_glycan_hetatm=True, include_ca_hetatm=True
                )
                mpnn_cmd = build_pivot3b_ligandmpnn_cmd(
                    mpnn_py=args.mpnn_py,
                    mpnn_dir=args.mpnn_dir,
                    pdb_path=mpnn_pdb,
                    out_folder=mpnn_out,
                    fixed_positions_1based=fixed_pos,
                    cis_pro_pos_1based=cis_pro_1based,
                    lig_ckpt=args.lig_mpnn_ckpt,
                    sc_ckpt=getattr(args, "lig_mpnn_sc_ckpt", DEFAULT_LIG_MPNN_SC_CKPT),
                    seed=args.seed + bb_idx,
                    n_samples=args.n_mpnn,
                )
                worker.run_cmd(mpnn_cmd, cwd=args.mpnn_dir, env={"OMP_NUM_THREADS": "4"}, log_path=mpnn_dir / f"{bb_id}.log")
            seqs = _parse_mpnn_cispro_seqs(fa_path, binder_len=b_len, cis_pro_pos_1based=cis_pro_1based)

            # Fix B: Match exact `packed/*_packed_{K}_1.pdb` by FASTA `id=K` (fail loud if missing; never fall back to bb_path!)
            for srec in seqs[: args.top_k_per_bb]:
                mpnn_id = int(srec["mpnn_id"])
                did = f"{bb_id}_id{mpnn_id:02d}"
                src_for_relax = resolve_packed_pdb_for_mpnn_id(mpnn_out, mpnn_id)
                rosetta_jobs.append(
                    {
                        "did": did,
                        "bb_id": bb_id,
                        "seq_source": "ligandmpnn",
                        "mpnn_id": mpnn_id,
                        "mpnn_conf": srec["mpnn_conf"],
                        "sequence": srec["sequence"],
                        "src_for_relax": src_for_relax,
                        "pre_full_bare_bb_clashes": pre_fb,
                        "fixed_positions_1based": fixed_pos,
                        "cis_pro_pos_1based": cis_pro_1based,
                    }
                )

        # Explicitly release wave12_gpu.lock BEFORE CPU-only parallel Rosetta FastRelax so GPU is immediately free!
        gpu_lock.release()

        # Stage 3 + 4 (Parallel CPU): W11-51 default --skip-rosetta-relax scores packed PDB directly (<10s), or runs parallel FastRelax
        n_workers = int(getattr(args, "rosetta_workers", DEFAULT_ROSETTA_WORKERS))
        skip_relax = bool(getattr(args, "skip_rosetta_relax", DEFAULT_SKIP_ROSETTA_RELAX))
        if skip_relax:
            scored_rows = score_track3_candidates_without_rosetta(
                rosetta_jobs,
                full_bare_map=smap,
                rosetta_workers=n_workers,
                winner_gal=TARGET_ARM_GAL,
            )
        else:
            scored_rows = run_parallel_rosetta_relax_and_score(
                rosetta_jobs,
                relax_dir=relax_dir,
                rosetta_relax_bin=args.rosetta_relax_bin,
                rosetta_db=args.rosetta_db,
                full_bare_map=smap,
                rosetta_workers=n_workers,
                winner_gal=TARGET_ARM_GAL,
                force=args.force,
            )
        rows.extend(scored_rows)
        for row in scored_rows:
            if row["hard_pass"]:
                did = str(row["design_id"])
                for inc_ca, tag in ((True, "pos_ca"), (False, "neg_noca")):
                    jn = f"{did}_s4s5_n624_{tag}_s101".lower()
                    pl = build_s4s5_ca2_af3_json(
                        name=jn,
                        full994_seq=fb_seq,
                        full994_msa_fields=fb_msa,
                        binder_seq=row["sequence"],
                        include_ca2=inc_ca,
                        seed=101,
                    )
                    jp = bundle_dir / f"{jn}.json"
                    jp.write_text(json.dumps(pl, indent=2) + "\n", encoding="utf-8")
                    colab_bundle_jobs.append({"design_id": did, "mode": tag, "json": str(jp)})

        # Always include Pivot 3A native 1AFB Colab L4 +ctl triplet in bundle (ONLY AF3 JSONs inside bundle_dir!)
        for tag, jp in prep["pivot3a_af3_jsons_colab_l4"].items():
            dst = bundle_dir / Path(jp).name
            shutil.copy2(jp, dst)
            colab_bundle_jobs.append({"design_id": "pivot3a_native_1afb_ctl", "mode": tag, "json": str(dst)})
        (args.run_dir / "colab_l4_jobs.json").write_text(json.dumps(colab_bundle_jobs, indent=2) + "\n", encoding="utf-8")

        completed_utc = _utc_now()
        summary = {
            "completed_utc": completed_utc,
            "elapsed_s": round(time.time() - t0, 1),
            "rosetta_workers": n_workers,
            "skip_rosetta_relax": skip_relax,
            "n_rfd3_backbones": len(gen_cifs),
            "n_pre_rosetta_full_bare_rejected": sum(
                1 for r in rows if r.get("status") == "reject_pre_rosetta_full_bare_clash"
            ),
            "n_designs_evaluated": sum(1 for r in rows if "design_id" in r),
            "n_hard_pass": sum(1 for r in rows if r.get("hard_pass")),
            "colab_l4_bundle_jobs": len(colab_bundle_jobs),
            "prep": prep,
            "designs": rows,
        }
        (args.run_dir / "wave12_track3_rfd3_ca2_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        (args.run_dir / ".done_wave12_track3_rfd3_ca2").write_text(completed_utc + "\n", encoding="utf-8")
        print(
            f"WAVE12_TRACK3_RFD3_CA2_DONE elapsed_s={summary['elapsed_s']} "
            f"n_bbs={len(gen_cifs)} n_hard_pass={summary['n_hard_pass']} rosetta_workers={n_workers}",
            flush=True,
        )
        return summary
    finally:
        gpu_lock.release()


def run_dry_check(args: argparse.Namespace) -> dict[str, Any]:
    """Zero-GPU preflight verifying W11-42 Arm L selection, cis-Pro MPNN fix + SC packing, dynamic Rosetta PDB/CST+LINK, Pivot 3A Colab L4 <=512, and hard gates."""
    import tempfile

    fb_cif = args.full_bare_cif if args.full_bare_cif.exists() else DEFAULT_LOCAL_FULL_BARE_CIF
    sc_ckpt = getattr(args, "lig_mpnn_sc_ckpt", DEFAULT_LIG_MPNN_SC_CKPT)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        prep = prepare_arm_l_inputs_and_pivot3a_ctl(
            out_dir=td_p / "inputs",
            cif_1afb=args.cif_1afb,
            stage_c0_dir=args.stage_c0_dir,
            full_bare_cif=fb_cif,
        )
        rfd3_cif = Path(prep["rfd3_input_cif"]["cif_path"])
        rfd3_cmd = build_rfd3_design_cmd(
            rfd3_bin=args.rfd3_bin,
            ckpt_path=args.rfd3_ckpt,
            inputs_json=Path(prep["rfd3_spec_json"]),
            out_dir=td_p / "rfd3_out",
            n_batches=args.n_batches,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        # Blocker 1 check: cis-Pro detected & pinned in --fixed_residues alongside QDEND!
        fixed_pos, cis_pro_1based = detect_cis_pro_and_ca2_fixed_positions(rfd3_cif, binder_chain="B")
        assert cis_pro_1based == 2 and cis_pro_1based in fixed_pos, f"cis-Pro missing: fixed={fixed_pos}, cis={cis_pro_1based}"

        mpnn_pdb = td_p / "mpnn_in.pdb"
        b_len, _ = worker.write_mpnn_input_pdb(
            rfd3_cif, mpnn_pdb, include_glycan_hetatm=True, include_ca_hetatm=True
        )
        plines = mpnn_pdb.read_text(encoding="utf-8").splitlines()
        has_ca = any(ln.startswith("HETATM") and len(ln) >= 78 and ln[76:78].strip() == "CA" for ln in plines)
        has_gal = any(ln.startswith("HETATM") and ln[17:20].strip() == "GAL" for ln in plines)
        assert has_ca and has_gal, f"MPNN PDB missing CA={has_ca} or GAL={has_gal}"
        mpnn_cmd = build_pivot3b_ligandmpnn_cmd(
            mpnn_py=args.mpnn_py,
            mpnn_dir=args.mpnn_dir,
            pdb_path=mpnn_pdb,
            out_folder=td_p / "mpnn_out",
            fixed_positions_1based=fixed_pos,
            cis_pro_pos_1based=cis_pro_1based,
            lig_ckpt=args.lig_mpnn_ckpt,
            sc_ckpt=sc_ckpt,
            seed=args.seed,
        )
        assert "--fixed_residues" in mpnn_cmd and f"B{cis_pro_1based}" in mpnn_cmd[mpnn_cmd.index("--fixed_residues") + 1].split()
        assert mpnn_cmd[mpnn_cmd.index("--pack_side_chains") + 1] == "1"
        assert mpnn_cmd[mpnn_cmd.index("--number_of_packs_per_design") + 1] == "1"
        assert mpnn_cmd[mpnn_cmd.index("--checkpoint_path_sc") + 1] == str(sc_ckpt)

        # Blocker 3 check: dynamic Rosetta PDB (11 intra-glycan LINK records + CA/sugar HETATMs) + dynamic AtomPair CST
        ros_pdb = td_p / "rosetta_in.pdb"
        ros_cst = td_p / "rosetta_ca2.cst"
        ros_meta = write_rosetta_ca2_input_pdb_and_cst(rfd3_cif, ros_pdb, ros_cst, winner_gal=TARGET_ARM_GAL)
        assert ros_meta["n_links"] == 11
        assert ros_meta["n_binder_oxygen_csts"] >= 5
        ros_cmd = build_rosetta_ca2_fastrelax_cmd(
            rosetta_bin=args.rosetta_relax_bin,
            rosetta_db=args.rosetta_db,
            in_pdb=ros_pdb,
            cst_file=ros_cst,
            out_dir=td_p / "relax_out",
        )
        assert "-include_sugars" in ros_cmd and "-auto_setup_metals" in ros_cmd and "-ignore_unrecognized_res" in ros_cmd

        # Blocker 4 + folder isolation check: out_dir/colab_l4/*.json contains ONLY the 3 <=512 AF3 JSONs!
        colab_l4_dir = Path(prep["pivot3a_colab_l4_dir"])
        work_1536_dir = Path(prep["pivot3a_work_1536_dir"])
        l4_glob = sorted(colab_l4_dir.glob("*.json"))
        w1536_glob = sorted(work_1536_dir.glob("*.json"))
        assert len(l4_glob) == 3, f"Expected strictly 3 AF3 JSONs in {colab_l4_dir}, got {l4_glob}"
        assert len(w1536_glob) == 2, f"Expected strictly 2 full994 JSONs in {work_1536_dir}, got {w1536_glob}"
        assert Path(prep["rfd3_spec_json"]).parent == td_p / "inputs"  # OUTSIDE colab_l4/!
        assert sorted(prep["pivot3a_af3_jsons_colab_l4"].keys()) == ["bare_ca", "neg_noca", "pos_ca"]
        for lp in l4_glob:
            pl_chk = json.loads(lp.read_text(encoding="utf-8"))
            assert pl_chk.get("dialect") == "alphafold3"
            assert len(pl_chk["sequences"][0]["protein"]["sequence"]) == 178
        pl_l4_pos = json.loads(Path(prep["pivot3a_af3_jsons_colab_l4"]["pos_ca"]).read_text(encoding="utf-8"))
        pl_l4_neg = json.loads(Path(prep["pivot3a_af3_jsons_colab_l4"]["neg_noca"]).read_text(encoding="utf-8"))
        pl_l4_bare = json.loads(Path(prep["pivot3a_af3_jsons_colab_l4"]["bare_ca"]).read_text(encoding="utf-8"))
        assert len(pl_l4_pos["sequences"][0]["protein"]["sequence"]) == 178
        assert len([e for e in pl_l4_pos["sequences"] if "ligand" in e]) == 13
        assert len([e for e in pl_l4_neg["sequences"] if "ligand" in e]) == 12
        assert len([e for e in pl_l4_bare["sequences"] if "ligand" in e]) == 1  # CA only, 0 glycans!
        assert pl_l4_bare["sequences"][-1] == {"ligand": {"id": "O", "ccdCodes": ["CA"]}}
        assert prep["pivot3a_colab_l4_tokens_pos_ca"] == 479 <= 512
        pl_f994_pos = json.loads(Path(prep["pivot3a_af3_jsons_full994"]["pos_ca"]).read_text(encoding="utf-8"))
        assert len(pl_f994_pos["sequences"][0]["protein"]["sequence"]) == 994
        assert all(p["protein"]["pairedMsa"] == "" and p["protein"]["templates"] == [] for p in pl_l4_pos["sequences"] if "protein" in p)

    return {
        "status": "WAVE12_TRACK3_RFD3_CA2_DRY_CHECK_PASS",
        "winner_gal_after_w11_42": prep["winner_gal_after_w11_42"],
        "arm_l_full_bare_min_dist_A": prep["arm_l_audit"]["full_bare_min_dist_A"],
        "arm_m_rejected_by_w11_42": prep["arm_m_rejected_by_w11_42"],
        "cis_pro186_omega_deg": prep["cis_pro186_omega_deg"],
        "cis_pro_fixed_in_mpnn": True,
        "mpnn_pack_side_chains": True,
        "fixed_positions_1based_preview": fixed_pos,
        "lig_mpnn_ckpt_default": str(args.lig_mpnn_ckpt),
        "lig_mpnn_sc_ckpt_default": str(sc_ckpt),
        "rfd3_dialect": 2,
        "rfd3_has_select_fixed_atoms": True,
        "rfd3_cif_gz_gunzip_supported": True,
        "rfd3_cmd_preview": rfd3_cmd[:6],
        "mpnn_hetatm_ca_and_gal_ok": True,
        "rosetta_links_count": ros_meta["n_links"],
        "rosetta_dynamic_binder_oxygen_csts": ros_meta["n_binder_oxygen_csts"],
        "rosetta_harmonic_cst_A": [HARD_GATES["harmonic_dist_A"], HARD_GATES["harmonic_sd_A"]],
        "pivot3a_native_1afb_len": prep["pivot3a_native_1afb_len"],
        "pivot3a_colab_l4_tokens_pos_ca": prep["pivot3a_colab_l4_tokens_pos_ca"],
        "gpu_lock_path_run_only": str(getattr(args, "gpu_lock_path", DEFAULT_GPU_LOCK_PATH)),
        "default_rosetta_workers": int(getattr(args, "rosetta_workers", DEFAULT_ROSETTA_WORKERS)),
        "default_skip_rosetta_relax": bool(getattr(args, "skip_rosetta_relax", DEFAULT_SKIP_ROSETTA_RELAX)),
        "hard_gates": HARD_GATES,
        "tools_present_on_host": {
            "rfd3_bin": args.rfd3_bin.exists(),
            "rfd3_ckpt": args.rfd3_ckpt.exists(),
            "mpnn_py": args.mpnn_py.exists(),
            "lig_mpnn_ckpt": args.lig_mpnn_ckpt.exists(),
            "lig_mpnn_sc_ckpt": sc_ckpt.exists(),
            "rosetta_relax_bin": args.rosetta_relax_bin.exists(),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 12 Track 3: Single-Ca2+ RFD3 Pivot (Arm L, Pivot 3B + Pivot 3A +ctl).")
    ap.add_argument("--dry-check", action="store_true")
    ap.add_argument("--prep-only", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--cif-1afb", type=Path, default=p3.DEFAULT_1AFB_CIF)
    ap.add_argument("--stage-c0-dir", type=Path, default=DEFAULT_STAGE_C0_DIR)
    ap.add_argument("--full-bare-cif", type=Path, default=DEFAULT_LOCAL_FULL_BARE_CIF)
    ap.add_argument("--full-bare-json", type=Path, default=DEFAULT_FULL_BARE_JSON)
    ap.add_argument("--rfd3-bin", type=Path, default=DEFAULT_RFD3_BIN)
    ap.add_argument("--rfd3-ckpt", type=Path, default=DEFAULT_RFD3_CKPT)
    ap.add_argument("--mpnn-py", type=Path, default=DEFAULT_MPNN_PY)
    ap.add_argument("--mpnn-dir", type=Path, default=DEFAULT_MPNN_DIR)
    ap.add_argument("--lig-mpnn-ckpt", type=Path, default=DEFAULT_LIG_MPNN_CKPT)
    ap.add_argument("--lig-mpnn-sc-ckpt", type=Path, default=DEFAULT_LIG_MPNN_SC_CKPT)
    ap.add_argument("--gpu-lock-path", type=Path, default=DEFAULT_GPU_LOCK_PATH)
    ap.add_argument("--rosetta-relax-bin", type=Path, default=DEFAULT_ROSETTA_RELAX_BIN)
    ap.add_argument("--rosetta-db", type=Path, default=DEFAULT_ROSETTA_DB)
    ap.add_argument("--rosetta-workers", type=int, default=DEFAULT_ROSETTA_WORKERS)
    ap.add_argument("--skip-rosetta-relax", action=argparse.BooleanOptionalAction, default=DEFAULT_SKIP_ROSETTA_RELAX)
    ap.add_argument("--n-batches", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--n-mpnn", type=int, default=8)
    ap.add_argument("--top-k-per-bb", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20263301)
    args = ap.parse_args()

    if args.dry_check:
        print(json.dumps(run_dry_check(args), indent=2))
        return 0
    if args.prep_only:
        rep = prepare_arm_l_inputs_and_pivot3a_ctl(
            out_dir=args.run_dir / "inputs",
            cif_1afb=args.cif_1afb,
            stage_c0_dir=args.stage_c0_dir,
            full_bare_cif=args.full_bare_cif,
            full_bare_json=args.full_bare_json if args.full_bare_json.exists() else None,
        )
        print(json.dumps(rep, indent=2))
        return 0
    if args.run:
        run_track3_rfd3_ca2_pipeline(args)
        return 0
    ap.error("Specify --dry-check, --prep-only, or --run")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
