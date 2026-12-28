#!/usr/bin/env python3
"""Wave 16 Chemistry-Seeded De Novo + Fixed-Motif Polymer Pipeline (RFD4-Proteina v0.0.3 ONLY).

Implements the PI's chemistry-first thesis (`ZERO RFD3`, `ZERO blank-start AF3H`):
learn Gal-3's natural `1KJL` carbohydrate-binding chemistry, pin the exact binding motif
(`S3–S6`, residues `145–187`, `43 aa`, `C173S`, `0` metal, `0 cis-Pro`) in both sequence
and exact 3D coordinates (`C_CRD CoordinateGroup=0`, `C_SEQ`, `C_IDX`), and grow compact
de novo helical scaffolds / Sushi 4 site-locks / fixed-motif rigid polymers:

  - Track 16-A (`Mini-Gal3`, ~75–85 aa alpha+beta monomer):
      Pin `1KJL S3–S6` (`43 aa`, `C173S`, supporting both `N174A` and `WT`) + bound `GAL`
      (`12` heavy atoms incl. glycosidic `O1` exit vector, `0` metal, `0 cis-Pro`); grow
      compact `35–42 aa` de novo alpha-helical backing (`0 Cys / 0 de novo Pro / 0 sequon`)
      replacing the `95-aa` F-sheet/S1–S2 shell. Enforces Stage-0 `apo` pre-organization
      gate (`apo pTM >= 0.70, pLDDT >= 84, pocket heavy-atom RMSD vs 1KJL <= 1.0 A`,
      `2x` homodimer `ipSAE < 0.30 & ipTM < 0.25`) BEFORE trimerizing onto `CC-Tri-ABC`.
  - Track 16-B (`Dual-Function Gal + Sushi 4`, ~85–115 aa, ZERO tether):
      Pin `1KJL S3–S6` (`43 aa`, `N174A`) + `GAL-N` at the exact `N624 A3G3F` MD-validated
      spatial pose (`seed-104` Arm B) while simultaneously conditioning `RFD4-Proteina`
      against intact `Sushi 4` (`C_CRDGRP=0` + strictly polar `Sushi 4` hotspots `C_HOT`,
      `0` hydrophobic patches, excluding `Sushi 5 >= 670`), growing a `45–70 aa` de novo
      helical backside directly onto `Sushi 4` — eliminating the `14–20 aa` flexible tether.
  - Track 16-C (`Fixed-Motif Rigid Polymer / Glyco-Arm + Sushi 4 Lock Heterodimer/Connector`):
      Pin BOTH `Gal-3 S3–S6` (`GAL-N`) AND a docked `Sushi 4` miniprotein lock (`099 T4_s4b`
      or rescued `15b2` interface residues) in both sequence and exact 3D coordinates
      (`C_CRD CoordinateGroup=0`, `C_CRDGRP=0`, `C_SEQ`, `C_IDX`), letting `RFD4-Proteina`
      sculpt a rigid `40–60 aa` de novo helical bridge or heterodimer polymer connector.
      Also emits a masked-interface local `AF3H` polisher config freezing binding-pocket
      & `Sushi 4` interface residues (`fixed_positions` / `mask_exclude`) while optimizing
      only the polymer/connector surface (`mask_mode="surface"`).
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_THIS_FILE = Path(__file__).resolve()
GLYCO_SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else GLYCO_SCRIPTS_DIR
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(HALL_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import predictor, proposals, scoring, structure  # noqa: E402
from af3_hall.config import DEFAULTS as AF3H_DEFAULTS, load_config  # noqa: E402
import colab_af3h_worker as af3w  # noqa: E402
import run_wave12_track3_rfd4_ca2_fixed as rfd4f  # noqa: E402
import run_wave14b_5state_counterscreen as cs5  # noqa: E402
import run_wave14b_trivalent_designs as w14b  # noqa: E402
import run_wave15_multivalent_s4lock as w15  # noqa: E402
import wave14_gal_triad_geometry as w14  # noqa: E402

# ---------------------------------------------------------------------------
# Canonical Paths, Constants & Biophysical Thresholds
# ---------------------------------------------------------------------------
DEFAULT_WORK_RUN_DIR = Path("<DATA_ROOT>/pd/runs/wave16_denovo_gal3")
DEFAULT_LOCAL_RUN_DIR = REPO_ROOT / "glyco_binders" / "runs" / "wave16_denovo_gal3"

DEFAULT_1KJL_PDB = REPO_ROOT / "glyco_binders" / "inputs" / "wave14_lectins" / "1KJL.pdb"
DEFAULT_LOCAL_SEED104_CIF = (
    REPO_ROOT
    / "glyco_binders"
    / "runs"
    / "wave14d_render_inputs"
    / "w14c_tb_gal3_n174a_h9_cctri_pos_n624_a3g3f_seed-104_sample-0_model.cif"
)
DEFAULT_WORK_SEED104_CIF = w15.DEFAULT_SEED104_CIF
DEFAULT_LOCAL_099_CIF = (
    DEFAULT_LOCAL_RUN_DIR / "ref_structures" / "v3b_s4s5_099_sa_s15_3_e55q_r27q_primary_s1_model.cif"
)
DEFAULT_WORK_099_CIF = w15.DEFAULT_099_CIF
DEFAULT_LOCAL_15D2_CIF = (
    DEFAULT_LOCAL_RUN_DIR / "ref_structures" / "w15_15d2_099_t4_s4b_n174a_l14_h15_cctri_pos_n624_a3g3f_model.cif"
)
DEFAULT_WORK_15D2_CIF = Path(
    "<DATA_ROOT>/pd/runs/wave15_multivalent_s4lock/af3_out_colab/mb_20_15d2_pos_n624_and_iso1/val_af3/"
    "w15_15d2_099_t4_s4b_n174a_l14_h15_cctri_pos_n624_a3g3f/"
    "w15_15d2_099_t4_s4b_n174a_l14_h15_cctri_pos_n624_a3g3f_model.cif"
)

DEFAULT_GAL3_MSA_JSON = w15.DEFAULT_GAL3_MSA_JSON
DEFAULT_099_MSA_JSON = w15.DEFAULT_099_MSA_JSON
DEFAULT_BASE_AF3H_CONFIG = REPO_ROOT / "glyco_binders" / "configs" / "wave11_phase2_pilot_v2.yaml"
DEFAULT_SUSHI4_FASTA = REPO_ROOT / "glyco_binders" / "inputs" / "sushi4_5_549_726_8ser_mature.fasta"
DEFAULT_SUSHI4_MSA_JSON = REPO_ROOT / "glyco_binders" / "inputs" / "sushi4_5_549_726_8ser_unpaired_msa.json"

DEFAULT_RFD4_DIR = Path("<DATA_ROOT>/pd/tools/rfd4_proteina")
DEFAULT_RFD4_PY = Path("<DATA_ROOT>/miniforge3/envs/rfd4/bin/python")
DEFAULT_RFD4_GEN = Path("<DATA_ROOT>/miniforge3/envs/rfd4/bin/rfd4-generate")
DEFAULT_RFD4_DATA = Path("<DATA_ROOT>/pd/weights/rfd4_proteina/data_path")
DEFAULT_HF_CACHE = Path("<DATA_ROOT>/hf_cache/hub")
DEFAULT_CHECK_SCRIPT = DEFAULT_RFD4_DIR / "skills/rfd4-proteina-annotated-cif/scripts/check_annotated_cif.py"
DEFAULT_INSPECT_SCRIPT = DEFAULT_RFD4_DIR / "skills/rfd4-proteina-annotated-cif/scripts/inspect_cif.py"
DEFAULT_GPU_LOCK_PATH = Path("<DATA_ROOT>/tmp/wave12_gpu.lock")

AA1_TO_3: dict[str, str] = dict(w15.AA1_TO_3)
AA3_TO_1: dict[str, str] = {v: k for k, v in AA1_TO_3.items()}
SEQUON_RE = re.compile(r"N[^P][ST]")
HYDROPHOBIC_AA3: frozenset[str] = frozenset({"ALA", "VAL", "ILE", "LEU", "MET", "PHE", "TRP", "TYR", "PRO", "CYS"})
POLAR_AA3: frozenset[str] = frozenset({"ARG", "ASN", "ASP", "GLN", "GLU", "HIS", "LYS", "SER", "THR"})

# 1KJL S3-S6 motif (residues 145..187, 43 aa, C173S, 0 metal, 0 cis-Pro)
GAL3_S3_S6_RANGE: tuple[int, int] = (145, 187)
GAL3_S3_S6_LEN: int = 43
GAL3_S3_S6_1KJL_IDX0_SLICE: tuple[int, int] = (145 - 113, 188 - 113)  # (32, 75) inside 138-aa Gal3C
GAL3_S3_S6_WT_C173S_SEQ: str = "IALDFQRGNDVAFHFNPRFNENNRRVIVSNTKLDNNWGREERQ"
GAL3_S3_S6_N174A_SEQ: str = "IALDFQRGNDVAFHFNPRFNENNRRVIVSATKLDNNWGREERQ"
GAL3_S3_S6_NATIVE_PRO_1KJL_RESID: int = 161
GAL3_S3_S6_NATIVE_PRO_1BASED: int = 161 - 145 + 1  # 17
GAL3_S3_S6_POCKET_1KJL_RESIDS: tuple[int, ...] = (158, 160, 162, 172, 174, 181, 184)
GAL3_S3_S6_POCKET_1BASED: tuple[int, ...] = tuple(r - 145 + 1 for r in GAL3_S3_S6_POCKET_1KJL_RESIDS)

# Strictly polar Sushi 4 hotspot patch near Arm B S3-S6 in seed-104 (mature Factor C IDs <= 632):
# 0 hydrophobic residues, 0 N599 glycan site, 0 flexible hinge (630..669), 0 Sushi 5 (>= 670)!
TRACK16B_POLAR_SUSHI4_HOTSPOTS: tuple[int, ...] = (579, 589, 591, 592, 593, 595, 597, 601, 603, 606, 608)
SUSHI4_MATURE_RANGE: tuple[int, int] = (549, 632)
SUSHI5_START_MATURE: int = 670

DEFAULT_OVERNIGHT_RECIPES: tuple[str, ...] = (
    "16b_cterm_n174a",
    "16b_split_nc_n174a",
    "16a_cterm_n174a",
    "16a_split_nc_n174a",
    "16c_bridge_15d2",
    "16c_bridge_seed104",
)

# Core-Fuc anti-stem repulsion bias applied additively to non-core (cb < 8), non-fixed residues <= 7.5 A of core_cf_chains
CORE_FUC_ANTISTEM_BIAS: dict[str, float] = {
    "W": -3.0,
    "Y": -3.0,
    "F": -3.0,
    "R": -2.0,
    "H": -2.0,
    "N": -1.5,
    "Q": -1.5,
    "D": -1.0,
    "E": -1.0,
}

# Stage-0 apo pre-organization gate thresholds for Wave 16 de novo Mini-Gal3 & Dual-Function monomers
WAVE16_STAGE0_GATES: dict[str, float] = {
    "apo_ptm_min_small": 0.65,
    "apo_ptm_min": 0.70,
    "apo_plddt_min_small": 82.0,
    "apo_plddt_min": 84.0,
    "designed_ca_plddt_min": 78.0,
    "frozen_ca_rmsd_max_A": 1.0,
    "designed_internal_scrmsd_max_A": 2.0,
    "designed_on_frozen_scrmsd_max_A": 2.5,
    "designed_on_frozen_scrmsd_max_16c_A": 3.0,
    "pae_designed_to_frozen_max_A": 6.5,
    "pae_designed_to_frozen_ratio_max": 2.5,
    "pae_designed_internal_max_A": 6.0,
    "designed_ss_frac_min": 0.55,
    "pocket_heavy_rmsd_max_A": 1.0,
    "homodimer_ipsae_max": 0.30,
    "homodimer_iptm_max": 0.25,
}

WAVE16_BB_CB_GATES: dict[str, float] = {
    "min_dist_fuc_A": 5.0,
    "core_cf_bb_cb_c45_max": 4,
    "designed_bb_cb_full_bare_clash_3A_max": 0,
    "sushi4_designed_bb_cb_c60_min_16b": 5,
}

WAVE16_COMPLEX_GATES: dict[str, float] = {
    "ch_pi_max_dist_A": 4.8,
    "o4_hbond_max_dist_A": 3.2,
    "o4_hbond_min_angle_deg": 95.0,
    "core_cf_c45_max": 12,
    "sushi4_polar_bsa_min_A2": 150.0,
    "sushi4_polar_bsa_max_A2": 350.0,
    "sushi4_hyd_bsa_max_A2": 40.0,
    "n624_bare_pair_iptm_max": 0.55,
}

# Canonical 7-Ala pocket-ablated Gal-3C negative control for Stage-5 complex counter-screen
GAL3C_7A_MASK_IDX0: tuple[int, ...] = (44, 46, 48, 61, 68, 71, 73)
GAL3C_7A_CTL_SEQ: str = (
    "LIVPYNLPLPGGVVPRMLITILGTVKPNANRIALDFQRGNDVAFAFAPAFENENNRRVIV"
    "SATKLDNNAGRAEAQSVFPFESGKPFKIQVLVEPDHFKVAVNDAHLLQYNHRVKKLNEIS"
    "KLGISGDIDLTSASYTMI"
)

# Forbidden check_annotated_cif.py violation codes (must ALWAYS be 0!)
FORBIDDEN_CHECKER_CODES: frozenset[str] = frozenset(
    {
        "formal_charge_unknown",
        "formal_charge_absent",
        "res_id_gap",
        "res_id_gap_check_skipped",
        "polymer_atoms_missing",
        "metal_no_bonds",
        "metal_bonds_not_coordination",
        "metal_missing_intra_residue_bonds",
        "struct_conn_bond_missing",
        "struct_conn_absent_bonds_inferred",
        "no_bonds",
        "pipeline_error",
        "pipeline",
        "entity_sequence_mismatch",
        "conditioned_coordinates_nonfinite",
        "atomized_must_be_seq_conditioned",
        "coord_conditioned_must_be_seq_conditioned",
        "duplicate_res_name_different_ligand",
    }
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_reference_paths(
    *,
    pdb_1kjl: Path | None = None,
    seed104_cif: Path | None = None,
    cif_099: Path | None = None,
    cif_15d2: Path | None = None,
) -> dict[str, Path | None]:
    """Resolve `1KJL`, `seed-104`, `099_primary`, and `15d2` paths seamlessly across `<CONTROL_HOST>` and `work`."""

    def _pick(explicit: Path | None, *cands: Path) -> Path | None:
        if explicit is not None:
            return explicit
        for p in cands:
            if p.exists():
                return p
        return None

    return {
        "pdb_1kjl": _pick(pdb_1kjl, DEFAULT_1KJL_PDB),
        "seed104_cif": _pick(seed104_cif, DEFAULT_LOCAL_SEED104_CIF, DEFAULT_WORK_SEED104_CIF),
        "cif_099": _pick(cif_099, DEFAULT_LOCAL_099_CIF, DEFAULT_WORK_099_CIF),
        "cif_15d2": _pick(cif_15d2, DEFAULT_LOCAL_15D2_CIF, DEFAULT_WORK_15D2_CIF),
    }


# ---------------------------------------------------------------------------
# Hygiene, Dihedral & Structural Helpers
# ---------------------------------------------------------------------------
def check_wave16_sequence_hygiene(
    seq: str,
    *,
    label: str = "wave16_design",
    native_pro_positions_1based: Sequence[int] = (),
) -> dict[str, Any]:
    """Enforce `0 Cys`, `0 N-X-S/T sequon`, and `0 de novo Pro` (allowing ONLY pinned native trans-Pro)."""
    s = str(seq).strip().upper()
    if not s or any(ch not in AA1_TO_3 for ch in s):
        raise ValueError(f"{label}: invalid or empty amino acid sequence {s!r}")
    n_cys = s.count("C")
    n_seq = len(SEQUON_RE.findall(s))
    all_pro = [i + 1 for i, ch in enumerate(s) if ch == "P"]
    nat_set = {int(p) for p in native_pro_positions_1based}
    de_novo_pro = [p for p in all_pro if p not in nat_set]
    ok = (n_cys == 0) and (n_seq == 0) and (len(de_novo_pro) == 0)
    return {
        "label": label,
        "length": len(s),
        "n_cys": n_cys,
        "n_pro_total": len(all_pro),
        "n_pro_de_novo": len(de_novo_pro),
        "de_novo_pro_positions": de_novo_pro,
        "native_pro_positions": sorted(nat_set & set(all_pro)),
        "n_sequons": n_seq,
        "hygiene_ok": ok,
    }


def _dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = -1.0 * (p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    n1 = float(np.linalg.norm(b1))
    if n1 < 1e-8:
        return 180.0
    b1 = b1 / n1
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return float(math.degrees(math.atan2(float(np.dot(np.cross(b1, v), w)), float(np.dot(v, w)))))


def _mutate_residue_atoms(
    atoms: Sequence[tuple[str, str, np.ndarray]],
    target_comp: str,
) -> list[tuple[str, str, np.ndarray]]:
    """Mutate an intact residue (`C173S`, `N174A`, `099 T4_s4b` `ALA/SER`) preserving complete heavy atoms (`0` missing!)."""
    target_comp = str(target_comp).strip().upper()
    by_name: dict[str, tuple[str, str, np.ndarray]] = {}
    ordered_names: list[str] = []
    for el, an, xyz in atoms:
        an_s = str(an).strip()
        if an_s == "OXT" or an_s in by_name:
            continue
        by_name[an_s] = (str(el).strip().upper(), an_s, np.asarray(xyz, dtype=np.float64))
        ordered_names.append(an_s)

    if target_comp == "GLY":
        return [by_name[k] for k in ("N", "CA", "C", "O") if k in by_name]
    if target_comp == "ALA":
        return [by_name[k] for k in ("N", "CA", "C", "O", "CB") if k in by_name]
    if target_comp == "SER":
        out = [by_name[k] for k in ("N", "CA", "C", "O", "CB") if k in by_name]
        if "OG" in by_name:
            out.append(by_name["OG"])
            return out
        if "CB" not in by_name:
            return out
        cb = by_name["CB"][2]
        ref_pt: np.ndarray | None = None
        for cand in ("SG", "CG", "OG1", "CG1"):
            if cand in by_name:
                ref_pt = by_name[cand][2]
                break
        if ref_pt is not None and float(np.linalg.norm(ref_pt - cb)) > 0.2:
            vec = ref_pt - cb
            og = cb + (1.417 / float(np.linalg.norm(vec))) * vec
        else:
            ca = by_name["CA"][2]
            n_pt = by_name["N"][2]
            v_ca_cb = cb - ca
            v_ca_cb /= max(1e-8, float(np.linalg.norm(v_ca_cb)))
            v_n_ca = ca - n_pt
            v_n_ca /= max(1e-8, float(np.linalg.norm(v_n_ca)))
            # Ideal staggered tetrahedral C-O vector (109.5 deg from CB-CA)
            perp = v_n_ca - np.dot(v_n_ca, v_ca_cb) * v_ca_cb
            if float(np.linalg.norm(perp)) < 1e-6:
                perp = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            perp /= float(np.linalg.norm(perp))
            dir_og = math.cos(math.radians(70.5)) * v_ca_cb + math.sin(math.radians(70.5)) * perp
            og = cb + 1.417 * dir_og
        out.append(("O", "OG", og))
        return out
    return [by_name[k] for k in ordered_names]


def _collect_clean_chain_residues(
    ch: structure.ChainAtoms,
    *,
    lo: int | None = None,
    hi: int | None = None,
    strip_oxt: bool = True,
) -> list[tuple[int, str, list[tuple[str, str, np.ndarray]]]]:
    """Collect ordered `(resid, comp, atoms)` stripping `OXT` and duplicate altloc atoms."""
    out: list[tuple[int, str, list[tuple[str, str, np.ndarray]]]] = []
    for r_idx, (rn, rid) in enumerate(zip(ch.resnames, ch.resids)):
        rnum = int(rid)
        if lo is not None and rnum < int(lo):
            continue
        if hi is not None and rnum > int(hi):
            continue
        seen_an: set[str] = set()
        atoms_r: list[tuple[str, str, np.ndarray]] = []
        for idx in np.nonzero(ch.atom_res == r_idx)[0]:
            an = str(ch.atom_names[idx]).strip()
            if (strip_oxt and an == "OXT") or an in seen_an:
                continue
            seen_an.add(an)
            atoms_r.append((str(ch.elements[idx]).strip().upper(), an, np.asarray(ch.xyz[idx], dtype=np.float64)))
        out.append((rnum, str(rn).strip().upper(), atoms_r))
    return out


# ---------------------------------------------------------------------------
# 1KJL S3-S6 + GAL Extraction & Frame Alignment
# ---------------------------------------------------------------------------
def extract_1kjl_s3_s6_and_gal(
    *,
    pdb_1kjl: Path = DEFAULT_1KJL_PDB,
    gal3_mutant: str = "N174A",
    include_leaving_o1: bool = True,
) -> dict[str, Any]:
    """Extract `1KJL` `S3–S6` (`145–187`, `43 aa`, `C173S` +/- `N174A`) + `GAL` (`0` metal, `0 cis-Pro`)."""
    mut = str(gal3_mutant).strip().upper()
    if mut not in ("N174A", "WT"):
        raise ValueError(f"Unsupported Wave 16 S3-S6 variant {gal3_mutant!r} (expected 'N174A' or 'WT')")
    cx = structure.load_structure(pdb_1kjl, target_chain="A", binder_chain="B", glycan_chain_ids=None)
    ch_a = cx.all_chains["A"]
    ch_b = cx.all_chains["B"]

    lo, hi = GAL3_S3_S6_RANGE
    raw_res = _collect_clean_chain_residues(ch_a, lo=lo, hi=hi, strip_oxt=True)
    if len(raw_res) != GAL3_S3_S6_LEN:
        raise ValueError(f"Expected {GAL3_S3_S6_LEN} residues in 1KJL {lo}..{hi}, got {len(raw_res)}")

    # Verify native trans-Pro161 (0 cis-Pro!)
    rids = [r[0] for r in raw_res]
    idx_160 = rids.index(160)
    idx_161 = rids.index(161)
    by_160 = {an: xyz for _, an, xyz in raw_res[idx_160][2]}
    by_161 = {an: xyz for _, an, xyz in raw_res[idx_161][2]}
    p161_omega = _dihedral_deg(by_160["CA"], by_160["C"], by_161["N"], by_161["CA"])
    if abs(p161_omega) < 120.0:
        raise RuntimeError(f"Expected trans-Pro161 in 1KJL S3-S6, got cis omega={p161_omega:.2f}")

    motif_res: list[tuple[int, str, list[tuple[str, str, np.ndarray]]]] = []
    for rnum, comp, atoms_r in raw_res:
        if rnum == 173:
            motif_res.append((rnum, "SER", _mutate_residue_atoms(atoms_r, "SER")))
        elif rnum == 174 and mut == "N174A":
            motif_res.append((rnum, "ALA", _mutate_residue_atoms(atoms_r, "ALA")))
        else:
            motif_res.append((rnum, comp, atoms_r))

    seq = "".join(AA3_TO_1[comp] for _, comp, _ in motif_res)
    expected_seq = GAL3_S3_S6_N174A_SEQ if mut == "N174A" else GAL3_S3_S6_WT_C173S_SEQ
    if seq != expected_seq:
        raise ValueError(f"1KJL S3-S6 sequence mismatch: {seq} != {expected_seq}")
    hyg = check_wave16_sequence_hygiene(
        seq,
        label=f"1kjl_s3_s6_{mut.lower()}",
        native_pro_positions_1based=(GAL3_S3_S6_NATIVE_PRO_1BASED,),
    )
    if not hyg["hygiene_ok"]:
        raise ValueError(f"1KJL S3-S6 failed hygiene: {hyg}")

    # Extract GAL (B:2) and optionally reconstruct leaving O1 along C1 -> NAG.O4 (1.42 A) for complete CCD GAL
    nag_atoms = {str(ch_b.atom_names[i]).strip(): np.asarray(ch_b.xyz[i], dtype=np.float64) for i in np.nonzero(ch_b.atom_res == 0)[0]}
    gal_atoms: list[tuple[str, str, np.ndarray]] = []
    gal_by_name: dict[str, np.ndarray] = {}
    for i in np.nonzero(ch_b.atom_res == 1)[0]:
        el = str(ch_b.elements[i]).strip().upper()
        an = str(ch_b.atom_names[i]).strip()
        xyz = np.asarray(ch_b.xyz[i], dtype=np.float64)
        gal_atoms.append((el, an, xyz))
        gal_by_name[an] = xyz
    if include_leaving_o1 and "O1" not in gal_by_name and "C1" in gal_by_name and "O4" in nag_atoms:
        vec = nag_atoms["O4"] - gal_by_name["C1"]
        o1_xyz = gal_by_name["C1"] + (1.420 / max(1e-8, float(np.linalg.norm(vec)))) * vec
        gal_atoms.append(("O", "O1", o1_xyz))

    ca_xyz = np.asarray([dict((an, xyz) for _, an, xyz in atoms)["CA"] for _, _, atoms in motif_res], dtype=np.float64)
    return {
        "gal3_mutant": mut,
        "sequence": seq,
        "residues": motif_res,
        "ca_xyz": ca_xyz,
        "gal_atoms": gal_atoms,
        "p161_omega_deg": round(float(p161_omega), 2),
        "n_metals": 0,
        "n_cis_pro": 0,
        "hygiene": hyg,
    }


def _transform_residues(
    residues: Sequence[tuple[int, str, Sequence[tuple[str, str, np.ndarray]]]],
    rot: np.ndarray,
    mc: np.ndarray,
    tc: np.ndarray,
    *,
    resid_offset: int = 0,
    renumber_from: int | None = None,
) -> list[tuple[int, str, list[tuple[str, str, np.ndarray]]]]:
    out: list[tuple[int, str, list[tuple[str, str, np.ndarray]]]] = []
    for idx, (rnum, comp, atoms) in enumerate(residues):
        new_rid = (int(renumber_from) + idx) if renumber_from is not None else (int(rnum) + int(resid_offset))
        new_atoms = [(el, an, (np.asarray(xyz, dtype=np.float64) - mc) @ rot + tc) for el, an, xyz in atoms]
        out.append((new_rid, comp, new_atoms))
    return out


def _apply_099_tier_to_residues(
    residues_099: Sequence[tuple[int, str, Sequence[tuple[str, str, np.ndarray]]]],
    tier_name: str = "T4_s4b",
) -> tuple[list[tuple[int, str, list[tuple[str, str, np.ndarray]]]], str]:
    """Mutate `099_E55Q_R27Q` residues cleanly to requested `ANCHOR_099_LADDER_TIERS` tier (`0` missing atoms)."""
    tier = w15.ANCHOR_099_LADDER_TIERS[tier_name]
    mut_map = {int(p1): (wt, mut) for p1, wt, mut in tier["muts_1based"]}
    out: list[tuple[int, str, list[tuple[str, str, np.ndarray]]]] = []
    for idx, (rnum, comp, atoms) in enumerate(residues_099, start=1):
        if idx in mut_map:
            wt1, mut1 = mut_map[idx]
            if AA3_TO_1[comp] != wt1:
                raise ValueError(f"099 tier {tier_name}: expected {wt1} at pos {idx}, got {comp}")
            tcomp = AA1_TO_3[mut1]
            out.append((idx, tcomp, _mutate_residue_atoms(atoms, tcomp)))
        else:
            out.append((idx, comp, [(el, an, np.asarray(xyz, dtype=np.float64)) for el, an, xyz in atoms]))
    seq = "".join(AA3_TO_1[c] for _, c, _ in out)
    hyg = check_wave16_sequence_hygiene(seq, label=f"099_{tier_name}")
    if not hyg["hygiene_ok"]:
        raise ValueError(f"099 tier {tier_name} violated 0/0/0 hygiene: {hyg}")
    return out, seq


# ---------------------------------------------------------------------------
# Raw mmCIF Emitter & AtomWorks Authoring Script Builders
# ---------------------------------------------------------------------------
def _write_raw_wave16_cif(
    out_cif: Path,
    *,
    protein_chains: Sequence[tuple[str, Sequence[tuple[int, str, Sequence[tuple[str, str, np.ndarray]]]]]],
    ligand_chains: Sequence[tuple[str, str, Sequence[tuple[str, str, np.ndarray]]]] = (),
    include_a3g3f_struct_conn: bool = False,
    glycan_anchor_chain: str = "A",
    glycan_anchor_resid: int = 599,
) -> dict[str, Any]:
    """Write complete raw mmCIF (`0` `?` charges, explicit `_entity_poly_seq`, and `_struct_conn` when covalent/disulf)."""
    lines: list[str] = [
        f"data_{out_cif.stem}",
        "#",
        f"_entry.id {out_cif.stem}",
        "#",
        "loop_",
        "_entity.id",
        "_entity.type",
    ]
    n_prot = len(protein_chains)
    for eid in range(1, n_prot + 1):
        lines.append(f"{eid} polymer")
    lig_eids = {cid: n_prot + i + 1 for i, (cid, _comp, _atoms) in enumerate(ligand_chains)}
    for cid, _comp, _atoms in ligand_chains:
        lines.append(f"{lig_eids[cid]} non-polymer")

    lines.extend(
        [
            "#",
            "loop_",
            "_entity_poly.entity_id",
            "_entity_poly.type",
            "_entity_poly.nstd_linkage",
            "_entity_poly.nstd_monomer",
            "_entity_poly.pdbx_seq_one_letter_code",
            "_entity_poly.pdbx_strand_id",
        ]
    )
    for eid, (cid, res_list) in enumerate(protein_chains, start=1):
        seq1 = "".join(AA3_TO_1[comp] for _, comp, _ in res_list)
        lines.append(f"{eid} polypeptide(L) no no {seq1} {cid}")

    lines.extend(["#", "loop_", "_entity_poly_seq.entity_id", "_entity_poly_seq.hetero", "_entity_poly_seq.mon_id", "_entity_poly_seq.num"])
    for eid, (_cid, res_list) in enumerate(protein_chains, start=1):
        for seq_num, (_rnum, comp, _atoms) in enumerate(res_list, start=1):
            lines.append(f"{eid} n {comp} {seq_num}")

    # Collect disulfides + glycosidic covalent linkages
    struct_conn_rows: list[str] = []
    conn_idx = 1
    for cid, res_list in protein_chains:
        cys_sg: list[tuple[int, int, np.ndarray]] = []
        for seq_num, (rnum, comp, atoms_r) in enumerate(res_list, start=1):
            if comp == "CYS":
                for _el, an, xyz in atoms_r:
                    if an == "SG":
                        cys_sg.append((seq_num, rnum, np.asarray(xyz, dtype=np.float64)))
        for i in range(len(cys_sg)):
            for j in range(i + 1, len(cys_sg)):
                if float(np.linalg.norm(cys_sg[i][2] - cys_sg[j][2])) <= 2.6:
                    s1, r1, _ = cys_sg[i]
                    s2, r2, _ = cys_sg[j]
                    struct_conn_rows.append(
                        f"disulf{conn_idx} disulf {cid} CYS {s1} SG {cid} {r1} {cid} CYS {s2} SG {cid} {r2}"
                    )
                    conn_idx += 1

    if include_a3g3f_struct_conn:
        lig_map = {cid: comp for cid, comp, _ in ligand_chains}
        anc_seq = None
        for pcid, res_list in protein_chains:
            if pcid == glycan_anchor_chain:
                for seq_num, (rnum, _comp, _atoms) in enumerate(res_list, start=1):
                    if rnum == int(glycan_anchor_resid):
                        anc_seq = seq_num
                        break
        if anc_seq is not None and "E" in lig_map:
            struct_conn_rows.append(
                f"covale{conn_idx} covale {glycan_anchor_chain} ASN {anc_seq} ND2 {glycan_anchor_chain} "
                f"{glycan_anchor_resid} E {lig_map['E']} . C1 E 1"
            )
            conn_idx += 1
        for p_c, p_a, c_c, c_a in w15.A3G3F_COVALENT_BONDS:
            if p_c in lig_map and c_c in lig_map:
                struct_conn_rows.append(
                    f"covale{conn_idx} covale {p_c} {lig_map[p_c]} . {p_a} {p_c} 1 {c_c} {lig_map[c_c]} . {c_a} {c_c} 1"
                )
                conn_idx += 1

    if struct_conn_rows:
        lines.extend(
            [
                "#",
                "loop_",
                "_struct_conn.id",
                "_struct_conn.conn_type_id",
                "_struct_conn.ptnr1_label_asym_id",
                "_struct_conn.ptnr1_label_comp_id",
                "_struct_conn.ptnr1_label_seq_id",
                "_struct_conn.ptnr1_label_atom_id",
                "_struct_conn.ptnr1_auth_asym_id",
                "_struct_conn.ptnr1_auth_seq_id",
                "_struct_conn.ptnr2_label_asym_id",
                "_struct_conn.ptnr2_label_comp_id",
                "_struct_conn.ptnr2_label_seq_id",
                "_struct_conn.ptnr2_label_atom_id",
                "_struct_conn.ptnr2_auth_asym_id",
                "_struct_conn.ptnr2_auth_seq_id",
                *struct_conn_rows,
            ]
        )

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
            "_atom_site.pdbx_PDB_model_num",
        ]
    )
    atom_id = 1
    for eid, (cid, res_list) in enumerate(protein_chains, start=1):
        for seq_num, (rnum, comp, atoms_r) in enumerate(res_list, start=1):
            for el, an, xyz in atoms_r:
                lines.append(
                    f"ATOM {atom_id} {el} {an} . {comp} {cid} {eid} {seq_num} ? "
                    f"{float(xyz[0]):.3f} {float(xyz[1]):.3f} {float(xyz[2]):.3f} 1.00 0.00 0 {rnum} {comp} {cid} 1"
                )
                atom_id += 1
    for cid, comp, atoms_r in ligand_chains:
        eid = lig_eids[cid]
        for el, an, xyz in atoms_r:
            lines.append(
                f"HETATM {atom_id} {el} {an} . {comp} {cid} {eid} . ? "
                f"{float(xyz[0]):.3f} {float(xyz[1]):.3f} {float(xyz[2]):.3f} 1.00 0.00 0 1 {comp} {cid} 1"
            )
            atom_id += 1
    lines.append("#")
    out_cif.parent.mkdir(parents=True, exist_ok=True)
    out_cif.write_text("\n".join(lines) + "\n", encoding="utf-8")

    gly_check: dict[str, Any] | None = None
    if include_a3g3f_struct_conn:
        cx_v = structure.load_structure(out_cif, target_chain=glycan_anchor_chain, binder_chain="B", glycan_chain_ids=None)
        gly_check = w14b.check_covalent_glycan_bonds(cx_v, max_bond_A=2.2)
        if int(gly_check["n_broken_glycan_bonds"]) > 0:
            raise ValueError(f"Generated raw CIF {out_cif} broke W11-58 glycan bond: {gly_check['broken_bonds']}")
    return {"raw_cif": str(out_cif), "total_atoms": atom_id - 1, "glycan_check": gly_check}


def build_wave16_atomworks_author_script(
    *,
    raw_cif: Path,
    out_annotated_cif: Path,
    expandable_segments: Sequence[Mapping[str, Any]],
    hotspots_chain_a_seq_resids: Sequence[int] = (),
    cath_by_chain: Mapping[str, str] | None = None,
    forbid_cys_pro_on_expandable: bool = True,
    assert_no_sushi5_hotspots_from_seqid: int | None = None,
) -> str:
    """Build standalone AtomWorks Python authoring script for RFD4-Proteina v0.0.3 (`C_CRD`, `C_CRDGRP=0`, `C_SEQ`, `C_IDX`, `C_HOT`, `C_SEC`, `C_SEQ_PROB_*`)."""
    hot_list = [int(r) for r in hotspots_chain_a_seq_resids]
    segs = [dict(s) for s in expandable_segments]
    cath_map = {str(k): str(v) for k, v in (cath_by_chain or {}).items()}
    return f"""
import json, pathlib, numpy as np
import biotite.structure.io.pdbx as pdbx
import rfproteina.conditions  # noqa: F401
from atomworks.enums import ChainType
from atomworks.io import parse
from atomworks.io.transforms.atom_array import add_id_and_entity_annotations, add_iid_annotations
from atomworks.io.utils.annotator import ensure_annotations
from atomworks.io.utils.atom_array_plus import as_atom_array_plus
from atomworks.io.utils.io_utils import to_cif_file
from atomworks.io.utils.standard_annotations import S_SEGMIN
from atomworks.ml.conditions import C_CRD, C_IDX, C_SEQ
from atomworks.ml.transforms.dssp import SSEnum
from atomworks.ml.utils.expandable_segment import insert_expandable_segment
from rfproteina.conditions import C_CRDGRP, C_HOT, C_SEC, SEQUENCE_PROBABILITY_CONDITION_BY_TOKEN
from rfproteina.conditions_reporting import sync_index_groups
from rfproteina.utils.condition_resolution import set_cath_condition
from rfproteina.utils.parse_presets import ANNOTATED_CIF, DISTILLATION

raw_cif = pathlib.Path({str(raw_cif)!r})
out_cif = pathlib.Path({str(out_annotated_cif)!r})
out_cif.parent.mkdir(parents=True, exist_ok=True)
segs = {segs!r}
hot_res = {hot_list!r}
cath_map = {cath_map!r}

parsed = parse(str(raw_cif), config=DISTILLATION)
aa = as_atom_array_plus(parsed["assemblies"]["1"][0])
ensure_annotations(aa, "is_protein", "is_ligand", "is_res_start")

# Pin ALL existing motif, ligand, and target atoms in CoordinateGroup=0 (`C_CRD`, `C_SEQ`, `C_IDX`)
C_CRD.set_annotation_from_ground_truth(aa, np.ones(len(aa), dtype=bool))
C_SEQ.set_annotation_from_ground_truth(aa, np.ones(len(aa), dtype=bool))
C_IDX.set_annotation(aa, np.ones(len(aa), dtype=bool))

if hot_res:
    hot_mask = (aa.chain_id == "A") & np.isin(aa.res_id, hot_res) & (np.char.upper(aa.element.astype(str)) != "H")
    assert int(hot_mask.sum()) > 0, f"Matched 0 hotspot atoms on Chain A for {{hot_res}}"
    assert not bool((hot_mask & aa.is_ligand).any()), "W11-58: ligand/core-Fuc hotspots strictly forbidden!"
    s5_lo = {assert_no_sushi5_hotspots_from_seqid!r}
    if s5_lo is not None:
        assert not bool((hot_mask & (aa.res_id >= int(s5_lo))).any()), "Sushi 5 >= 670 hotspot leaked!"
    hyd_names = ["ALA", "VAL", "ILE", "LEU", "MET", "PHE", "TRP", "TYR", "PRO", "CYS"]
    assert not bool((hot_mask & np.isin(aa.res_name, hyd_names)).any()), "Hydrophobic Sushi 4 hotspot forbidden!"
    C_HOT.set_annotation(aa, hot_mask)
else:
    C_HOT.set_annotation(aa, np.zeros(len(aa), dtype=bool))

for cid, cath_label in cath_map.items():
    sel = np.flatnonzero(aa.chain_id == cid)
    if len(sel) > 0:
        set_cath_condition(aa, sel, cath_label)

helix_tags = []
for exp in segs:
    tag = f"{{int(exp['seg_min'])}}-{{int(exp['seg_max'])}}"
    if bool(exp.get("new_chain", False)):
        aa = insert_expandable_segment(
            aa,
            seg_min=int(exp["seg_min"]),
            seg_max=int(exp["seg_max"]),
            new_chain=True,
            new_chain_id=str(exp["new_chain_id"]),
            new_chain_type=ChainType.POLYPEPTIDE_L,
        )
        if bool(exp.get("force_helix", False)):
            helix_tags.append((str(exp["new_chain_id"]), tag))
    else:
        anchor_chain = str(exp.get("anchor_chain", "B"))
        anchor_resid = int(exp["anchor_resid"])
        ins_before = bool(exp.get("insert_before", True))
        idxs = np.flatnonzero((aa.chain_id == anchor_chain) & (aa.res_id == anchor_resid))
        assert len(idxs) > 0, f"Missing anchor {{anchor_chain}}:{{anchor_resid}}"
        anchor_idx = int(idxs[0] if ins_before else idxs[-1])
        aa = insert_expandable_segment(
            aa,
            seg_min=int(exp["seg_min"]),
            seg_max=int(exp["seg_max"]),
            atom_idx=anchor_idx,
            insert_before=ins_before,
            new_chain=False,
        )
        if bool(exp.get("force_helix", False)):
            helix_tags.append((anchor_chain, tag))

exp_mask = S_SEGMIN.mask(aa, default="generate")
# Guard against off-by-one insertion inside a pinned motif creating a 1-aa C_CRD island (e.g. I145 split from ALDFQR...)
crd_now = C_CRD.mask(aa, default="generate")
prot_res_starts = np.flatnonzero(aa.is_protein & aa.is_res_start)
run_len = 0
min_crd_run = None
for rsi in prot_res_starts:
    if crd_now[rsi]:
        run_len += 1
    elif run_len > 0:
        min_crd_run = run_len if min_crd_run is None else min(min_crd_run, run_len)
        run_len = 0
if run_len > 0:
    min_crd_run = run_len if min_crd_run is None else min(min_crd_run, run_len)
assert min_crd_run is None or min_crd_run >= 10, f"Detected fragmented C_CRD motif island of length {{min_crd_run}} (<10 aa)!"
if helix_tags:
    sec = C_SEC.default_annotation(aa).copy()
    for h_cid, h_tag in helix_tags:
        m_h = exp_mask & (aa.chain_id == h_cid) & (aa.res_name == h_tag)
        sec[m_h] = int(SSEnum.HELIX)
    C_SEC.set_annotation(aa, sec.astype(int))

if {bool(forbid_cys_pro_on_expandable)!r}:
    for tok in ("CYS", "PRO"):
        cond = SEQUENCE_PROBABILITY_CONDITION_BY_TOKEN[tok]
        p_arr = cond.default_annotation(aa).copy()
        p_arr[exp_mask] = 0.0
        cond.set_annotation(aa, p_arr)

# Explicitly sync CoordinateGroup=0 on all C_CRD atoms (and -1 on expandable segments)
crd_mask_now = C_CRD.mask(aa, default="generate")
crdgrp = np.where(crd_mask_now, C_CRDGRP.KNOWN_ABSOLUTE_COORDS, C_CRDGRP.UNKNOWN_COORDS).astype(int)
C_CRDGRP.set_annotation(aa, crdgrp)

aa.set_annotation("charge", np.zeros(len(aa), dtype=int))
aa = add_id_and_entity_annotations(aa, overwrite=True)
aa = add_iid_annotations(aa, overwrite=True)
sync_index_groups(aa, preserve_manual_edits=True)

to_cif_file(aa, str(out_cif), save_standard_annotations=True, chain_disambiguation="chain_iid")
cf = pdbx.CIFFile.read(str(out_cif))
atom_site = cf.block["atom_site"]
fc = atom_site["pdbx_formal_charge"].as_array(str).copy()
fc = np.where(np.isin(fc, ["?", ".", ""]), "0", fc)
atom_site["pdbx_formal_charge"] = pdbx.CIFColumn(pdbx.CIFData(fc))
cf.write(str(out_cif))

reloaded = as_atom_array_plus(parse(str(out_cif), config=ANNOTATED_CIF)["assemblies"]["1"][0])
ensure_annotations(reloaded, "is_ligand")
cg_arr = C_CRDGRP.annotation(reloaded, default="generate")
assert int((cg_arr == 1).sum()) == 0, "CoordinateGroup=1 must be 0 when all motifs share global frame!"
hot_after = C_HOT.mask(reloaded, default="generate")
assert not bool((hot_after & reloaded.is_ligand).any()), "Ligand hotspots leaked!"
fc_after = pdbx.CIFFile.read(str(out_cif)).block["atom_site"]["pdbx_formal_charge"].as_array(str)
n_unknown_fc = int(np.sum(np.isin(fc_after, ["?", ".", ""])))
assert n_unknown_fc == 0, f"Found {{n_unknown_fc}} unknown '?' formal charges!"

print("ATOMWORKS_W16_JSON=" + json.dumps({{
    "out_cif": str(out_cif),
    "total_atoms": len(reloaded),
    "c_crd_atoms": int(C_CRD.mask(reloaded, default="generate").sum()),
    "c_seq_atoms": int(C_SEQ.mask(reloaded, default="generate").sum()),
    "c_hot_atoms": int(hot_after.sum()),
    "coord_group_0_atoms": int((cg_arr == 0).sum()),
    "coord_group_1_atoms": int((cg_arr == 1).sum()),
    "expandable_atoms": int(S_SEGMIN.mask(reloaded, default="generate").sum()),
    "n_unknown_formal_charges": n_unknown_fc,
    "chains": [str(x) for x in np.unique(reloaded.chain_id)],
}}))
""".lstrip()


# ---------------------------------------------------------------------------
# Track 16-A, Track 16-B, and Track 16-C Recipe Preparation
# ---------------------------------------------------------------------------
def _extract_seed104_target_and_glycan(seed104_cif: Path) -> dict[str, Any]:
    """Load `seed-104` `Sushi 4-5` (`549..726` `8x SER`) + `12` `A3G3F` sugars + `Arm B S3-S6` frame."""
    cx = structure.load_structure(seed104_cif, target_chain="A", binder_chain="B", glycan_chain_ids=None)
    ch_a = cx.all_chains["A"]
    ch_b = cx.all_chains["B"]
    a_res = _collect_clean_chain_residues(ch_a, lo=1, hi=178, strip_oxt=True)
    # Renumber Chain A to mature 549..726 as auth_seq_id (and label_seq_id 1..178)
    a_mature = [(548 + rnum, comp, atoms) for rnum, comp, atoms in a_res]
    gly_chains: list[tuple[str, str, list[tuple[str, str, np.ndarray]]]] = []
    for cid in w15.A3G3F_CHAIN_IDS:
        if cid not in cx.all_chains:
            raise ValueError(f"Missing A3G3F glycan chain {cid!r} in {seed104_cif}")
        g_ch = cx.all_chains[cid]
        comp = str(g_ch.resnames[0]).strip().upper()
        atoms_g = [
            (str(g_ch.elements[i]).strip().upper(), str(g_ch.atom_names[i]).strip(), np.asarray(g_ch.xyz[i], dtype=np.float64))
            for i in range(len(g_ch.xyz))
        ]
        gly_chains.append((cid, comp, atoms_g))
    arm_b_s36_ca = np.asarray([ch_b._atom_coord(r - 1, "CA") for r in range(33, 76)], dtype=np.float64)
    return {"chain_a_mature": a_mature, "ch_a": ch_a, "glycan_chains": gly_chains, "arm_b_s36_ca": arm_b_s36_ca}


def prepare_track16a_recipes(
    *,
    out_dir: Path,
    pdb_1kjl: Path = DEFAULT_1KJL_PDB,
    variants: Sequence[str] = ("N174A", "WT"),
) -> dict[str, dict[str, Any]]:
    """Build Track 16-A (`Mini-Gal3`, ~75–85 aa alpha+beta monomer) RFD4-Proteina recipes (`0` metal, `0 cis-Pro`)."""
    rfd4_dir = out_dir / "rfd4_inputs"
    rfd4_dir.mkdir(parents=True, exist_ok=True)
    recipes: dict[str, dict[str, Any]] = {}

    for var in variants:
        var_low = str(var).strip().lower()
        motif = extract_1kjl_s3_s6_and_gal(pdb_1kjl=pdb_1kjl, gal3_mutant=var, include_leaving_o1=True)
        motif_res = motif["residues"]
        gal_atoms = motif["gal_atoms"]

        # Topology 1: C-terminal 35-42 aa 2-helix backing (total 78-85 aa, S3-S6 = 1..43, [35-42] at 44)
        rid_cterm = f"16a_cterm_{var_low}"
        b_cterm = [(i + 1, comp, atoms) for i, (_r, comp, atoms) in enumerate(motif_res)]
        raw_cterm = rfd4_dir / f"raw_{rid_cterm}.cif"
        ann_cterm = rfd4_dir / f"ann_{rid_cterm}.cif"
        aw_cterm = rfd4_dir / f"author_{rid_cterm}.py"
        spec_cterm = rfd4_dir / f"spec_{rid_cterm}.yaml"
        raw_meta_c = _write_raw_wave16_cif(
            raw_cterm,
            protein_chains=[("B", b_cterm)],
            ligand_chains=[("G", "GAL", gal_atoms)],
            include_a3g3f_struct_conn=False,
        )
        exp_c = [{"new_chain": False, "anchor_chain": "B", "anchor_resid": 43, "insert_before": False, "seg_min": 35, "seg_max": 42, "force_helix": False}]
        aw_cterm.write_text(
            build_wave16_atomworks_author_script(
                raw_cif=raw_cterm,
                out_annotated_cif=ann_cterm,
                expandable_segments=exp_c,
                hotspots_chain_a_seq_resids=(),
                cath_by_chain={"B": "3.30.70"},
            ),
            encoding="utf-8",
        )
        spec_cterm.write_text(f"w16_{rid_cterm}:\n  input: {ann_cterm}\n  input_as_annotated_cif: true\n", encoding="utf-8")
        recipes[rid_cterm] = {
            "recipe_id": rid_cterm,
            "track": "track_16a_mini_gal3",
            "topology": "cterm_backing",
            "gal3_mutant": var,
            "has_covalent_links": False,
            "frozen_prefix_len": 43,
            "frozen_suffix_len": 0,
            "motif_s3_s6_seq": motif["sequence"],
            "design_chain": "B",
            "ligand_chain": "G",
            "len_range": [78, 85],
            "raw_cif": str(raw_cterm),
            "annotated_cif": str(ann_cterm),
            "author_script": str(aw_cterm),
            "spec_yaml": str(spec_cterm),
            "raw_meta": raw_meta_c,
        }

        # Topology 2: Split N/C flanking alpha-helices ([17-21 aa] - S3-S6 [43 aa] - [17-21 aa], total 77-85 aa)
        rid_split = f"16a_split_nc_{var_low}"
        # Keep sequential 1..43 label_seq_id matching AtomWorks aa.res_id; insert C-term (after 43) FIRST, then N-term (before 1)
        b_split = [(i + 1, comp, atoms) for i, (_r, comp, atoms) in enumerate(motif_res)]
        raw_split = rfd4_dir / f"raw_{rid_split}.cif"
        ann_split = rfd4_dir / f"ann_{rid_split}.cif"
        aw_split = rfd4_dir / f"author_{rid_split}.py"
        spec_split = rfd4_dir / f"spec_{rid_split}.yaml"
        raw_meta_s = _write_raw_wave16_cif(
            raw_split,
            protein_chains=[("B", b_split)],
            ligand_chains=[("G", "GAL", gal_atoms)],
            include_a3g3f_struct_conn=False,
        )
        exp_s = [
            {"new_chain": False, "anchor_chain": "B", "anchor_resid": 43, "insert_before": False, "seg_min": 17, "seg_max": 21, "force_helix": True},
            {"new_chain": False, "anchor_chain": "B", "anchor_resid": 1, "insert_before": True, "seg_min": 17, "seg_max": 21, "force_helix": True},
        ]
        aw_split.write_text(
            build_wave16_atomworks_author_script(
                raw_cif=raw_split,
                out_annotated_cif=ann_split,
                expandable_segments=exp_s,
                hotspots_chain_a_seq_resids=(),
                cath_by_chain={"B": "3.30.70"},
            ),
            encoding="utf-8",
        )
        spec_split.write_text(f"w16_{rid_split}:\n  input: {ann_split}\n  input_as_annotated_cif: true\n", encoding="utf-8")
        recipes[rid_split] = {
            "recipe_id": rid_split,
            "track": "track_16a_mini_gal3",
            "topology": "split_nc_helices",
            "gal3_mutant": var,
            "has_covalent_links": False,
            "frozen_prefix_len": 0,
            "frozen_suffix_len": 0,
            "motif_s3_s6_seq": motif["sequence"],
            "design_chain": "B",
            "ligand_chain": "G",
            "len_range": [77, 85],
            "raw_cif": str(raw_split),
            "annotated_cif": str(ann_split),
            "author_script": str(aw_split),
            "spec_yaml": str(spec_split),
            "raw_meta": raw_meta_s,
        }
    return recipes


def prepare_track16b_recipes(
    *,
    out_dir: Path,
    pdb_1kjl: Path = DEFAULT_1KJL_PDB,
    seed104_cif: Path = DEFAULT_LOCAL_SEED104_CIF,
    sushi4_hotspots_mature: Sequence[int] = TRACK16B_POLAR_SUSHI4_HOTSPOTS,
) -> dict[str, dict[str, Any]]:
    """Build Track 16-B (`Dual-Function Gal + Sushi 4`, ~85–115 aa, ZERO tether) RFD4-Proteina recipes."""
    hot_mature = [int(r) for r in sushi4_hotspots_mature]
    if any(r < SUSHI4_MATURE_RANGE[0] or r > SUSHI4_MATURE_RANGE[1] or r == 599 or r >= SUSHI5_START_MATURE for r in hot_mature):
        raise ValueError(f"Track 16-B hotspots must lie strictly inside Sushi 4 (549..632, !=599, <670): {hot_mature}")

    s104 = _extract_seed104_target_and_glycan(seed104_cif)
    a_mature = s104["chain_a_mature"]
    a_by_mat = {rnum: comp for rnum, comp, _ in a_mature}
    for r in hot_mature:
        comp = a_by_mat.get(r)
        if comp not in POLAR_AA3:
            raise ValueError(f"Track 16-B Sushi 4 hotspot {r} ({comp}) is NOT strictly polar! Hydrophobic patches forbidden.")

    motif = extract_1kjl_s3_s6_and_gal(pdb_1kjl=pdb_1kjl, gal3_mutant="N174A", include_leaving_o1=False)
    rot, mc, tc = structure.kabsch_align(motif["ca_xyz"], s104["arm_b_s36_ca"])
    motif_al = _transform_residues(motif["residues"], rot, mc, tc, renumber_from=1)

    hot_seq_resids = [r - 548 for r in hot_mature]  # label_seq_id 1..178 inside Chain A (549..726)
    s5_seq_start = SUSHI5_START_MATURE - 548  # 122

    rfd4_dir = out_dir / "rfd4_inputs"
    rfd4_dir.mkdir(parents=True, exist_ok=True)
    recipes: dict[str, dict[str, Any]] = {}

    # Recipe 16-B1: C-term 45-70 aa helical Sushi 4 lock growing directly from S3-S6 (total 88-113 aa)
    rid1 = "16b_cterm_n174a"
    raw1 = rfd4_dir / f"raw_{rid1}.cif"
    ann1 = rfd4_dir / f"ann_{rid1}.cif"
    aw1 = rfd4_dir / f"author_{rid1}.py"
    spec1 = rfd4_dir / f"spec_{rid1}.yaml"
    raw_m1 = _write_raw_wave16_cif(
        raw1,
        protein_chains=[("A", a_mature), ("B", motif_al)],
        ligand_chains=s104["glycan_chains"],
        include_a3g3f_struct_conn=True,
    )
    aw1.write_text(
        build_wave16_atomworks_author_script(
            raw_cif=raw1,
            out_annotated_cif=ann1,
            expandable_segments=[
                {"new_chain": False, "anchor_chain": "B", "anchor_resid": 43, "insert_before": False, "seg_min": 45, "seg_max": 70, "force_helix": False}
            ],
            hotspots_chain_a_seq_resids=hot_seq_resids,
            assert_no_sushi5_hotspots_from_seqid=s5_seq_start,
        ),
        encoding="utf-8",
    )
    spec1.write_text(f"w16_{rid1}:\n  input: {ann1}\n  input_as_annotated_cif: true\n", encoding="utf-8")
    recipes[rid1] = {
        "recipe_id": rid1,
        "track": "track_16b_dual_gal_sushi4",
        "topology": "cterm_zero_tether",
        "gal3_mutant": "N174A",
        "has_covalent_links": True,
        "frozen_prefix_len": 43,
        "frozen_suffix_len": 0,
        "motif_s3_s6_seq": motif["sequence"],
        "design_chain": "B",
        "hotspots_mature": hot_mature,
        "len_range": [88, 113],
        "raw_cif": str(raw1),
        "annotated_cif": str(ann1),
        "author_script": str(aw1),
        "spec_yaml": str(spec1),
        "raw_meta": raw_m1,
    }

    # Recipe 16-B2: Bilateral split helices ([20-32 aa] - S3-S6 [43 aa] - [25-38 aa], total 88-113 aa)
    rid2 = "16b_split_nc_n174a"
    # Keep sequential 1..43 label_seq_id matching AtomWorks aa.res_id; insert C-term (after 43) FIRST, then N-term (before 1)
    motif_split = [(i + 1, comp, atoms) for i, (_r, comp, atoms) in enumerate(motif_al)]
    raw2 = rfd4_dir / f"raw_{rid2}.cif"
    ann2 = rfd4_dir / f"ann_{rid2}.cif"
    aw2 = rfd4_dir / f"author_{rid2}.py"
    spec2 = rfd4_dir / f"spec_{rid2}.yaml"
    raw_m2 = _write_raw_wave16_cif(
        raw2,
        protein_chains=[("A", a_mature), ("B", motif_split)],
        ligand_chains=s104["glycan_chains"],
        include_a3g3f_struct_conn=True,
    )
    aw2.write_text(
        build_wave16_atomworks_author_script(
            raw_cif=raw2,
            out_annotated_cif=ann2,
            expandable_segments=[
                {"new_chain": False, "anchor_chain": "B", "anchor_resid": 43, "insert_before": False, "seg_min": 25, "seg_max": 38, "force_helix": True},
                {"new_chain": False, "anchor_chain": "B", "anchor_resid": 1, "insert_before": True, "seg_min": 20, "seg_max": 32, "force_helix": True},
            ],
            hotspots_chain_a_seq_resids=hot_seq_resids,
            assert_no_sushi5_hotspots_from_seqid=s5_seq_start,
        ),
        encoding="utf-8",
    )
    spec2.write_text(f"w16_{rid2}:\n  input: {ann2}\n  input_as_annotated_cif: true\n", encoding="utf-8")
    recipes[rid2] = {
        "recipe_id": rid2,
        "track": "track_16b_dual_gal_sushi4",
        "topology": "split_nc_zero_tether",
        "gal3_mutant": "N174A",
        "has_covalent_links": True,
        "frozen_prefix_len": 0,
        "frozen_suffix_len": 0,
        "motif_s3_s6_seq": motif["sequence"],
        "design_chain": "B",
        "hotspots_mature": hot_mature,
        "len_range": [88, 113],
        "raw_cif": str(raw2),
        "annotated_cif": str(ann2),
        "author_script": str(aw2),
        "spec_yaml": str(spec2),
        "raw_meta": raw_m2,
    }
    return recipes


def prepare_track16c_recipes(
    *,
    out_dir: Path,
    pdb_1kjl: Path = DEFAULT_1KJL_PDB,
    seed104_cif: Path = DEFAULT_LOCAL_SEED104_CIF,
    cif_099: Path | None = None,
    cif_15d2: Path | None = None,
    tier_099: str = "T4_s4b",
    rescued_15b2_cif: Path | None = None,
    rescued_15b2_chain: str = "Q",
    rescued_15b2_design_len: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Build Track 16-C (`Fixed-Motif Rigid Polymer / Glyco-Arm + Sushi 4 Lock Heterodimer/Connector`) RFD4 recipes."""
    s104 = _extract_seed104_target_and_glycan(seed104_cif)
    a_mature = s104["chain_a_mature"]
    s4_ca_s104 = np.asarray([s104["ch_a"]._atom_coord(r, "CA") for r in range(84)], dtype=np.float64)

    motif = extract_1kjl_s3_s6_and_gal(pdb_1kjl=pdb_1kjl, gal3_mutant="N174A", include_leaving_o1=False)
    rot_m, mc_m, tc_m = structure.kabsch_align(motif["ca_xyz"], s104["arm_b_s36_ca"])
    motif_s36_seed104 = _transform_residues(motif["residues"], rot_m, mc_m, tc_m, renumber_from=1)

    rfd4_dir = out_dir / "rfd4_inputs"
    rfd4_dir.mkdir(parents=True, exist_ok=True)
    recipes: dict[str, dict[str, Any]] = {}

    # Align docked 099 onto seed-104 Sushi 4 (549..632) and mutate cleanly to attenuated polar tier (T4_s4b)
    if cif_099 is not None and cif_099.exists():
        cx099 = structure.load_structure(cif_099, target_chain="A", binder_chain="B", glycan_chain_ids=None)
        a099 = cx099.all_chains["A"]
        b099 = cx099.all_chains["B"]
        s4_ca_099 = np.asarray([a099._atom_coord(r, "CA") for r in range(84)], dtype=np.float64)
        rot_0, mc_0, tc_0 = structure.kabsch_align(s4_ca_099, s4_ca_s104)
        raw_099_res = _collect_clean_chain_residues(b099, lo=1, hi=79, strip_oxt=True)
        al_099_res = _transform_residues(raw_099_res, rot_0, mc_0, tc_0, renumber_from=1)
        lock_099_res, lock_099_seq = _apply_099_tier_to_residues(al_099_res, tier_name=tier_099)

        # Recipe 16-C1: Single-chain rigid polymer `[099 T4_s4b (1..79)] - [40-60 aa helical bridge (80)] - [S3-S6 (81..123)]`
        rid_b = "16c_bridge_seed104"
        s36_anchor_start = len(lock_099_res) + 1  # 80 (matches sequential label_seq_id)
        s36_after_gap = [(s36_anchor_start - 1 + rnum, comp, atoms) for rnum, comp, atoms in motif_s36_seed104]  # 80..122 -> shifted to 81..123
        chain_b_bridge = lock_099_res + s36_after_gap
        raw_b = rfd4_dir / f"raw_{rid_b}.cif"
        ann_b = rfd4_dir / f"ann_{rid_b}.cif"
        aw_b = rfd4_dir / f"author_{rid_b}.py"
        spec_b = rfd4_dir / f"spec_{rid_b}.yaml"
        raw_m_b = _write_raw_wave16_cif(
            raw_b,
            protein_chains=[("A", a_mature), ("B", chain_b_bridge)],
            ligand_chains=s104["glycan_chains"],
            include_a3g3f_struct_conn=True,
        )
        aw_b.write_text(
            build_wave16_atomworks_author_script(
                raw_cif=raw_b,
                out_annotated_cif=ann_b,
                expandable_segments=[
                    {"new_chain": False, "anchor_chain": "B", "anchor_resid": s36_anchor_start, "insert_before": True, "seg_min": 40, "seg_max": 60, "force_helix": False}
                ],
                hotspots_chain_a_seq_resids=(),
            ),
            encoding="utf-8",
        )
        spec_b.write_text(f"w16_{rid_b}:\n  input: {ann_b}\n  input_as_annotated_cif: true\n", encoding="utf-8")
        recipes[rid_b] = {
            "recipe_id": rid_b,
            "track": "track_16c_fixed_motif_polymer",
            "topology": "single_chain_helical_bridge",
            "gal3_mutant": "N174A",
            "lock_source": f"099_{tier_099}",
            "lock_seq": lock_099_seq,
            "motif_s3_s6_seq": motif["sequence"],
            "has_covalent_links": True,
            "frozen_prefix_len": 79,
            "frozen_suffix_len": 43,
            "design_chain": "B",
            "len_range": [162, 182],
            "raw_cif": str(raw_b),
            "annotated_cif": str(ann_b),
            "author_script": str(aw_b),
            "spec_yaml": str(spec_b),
            "raw_meta": raw_m_b,
        }

        # Recipe 16-C2: 2-Chain Heterodimer Polymer Connector:
        #   Chain B = `[S3-S6 (1..43)] - [40-60 aa rigid helical heterodimer connector (44)]` (83-103 aa)
        #   Chain Q = `[docked 099 T4_s4b (1..79)]` (79 aa, pinned in C_CRD CoordinateGroup=0!)
        rid_h = "16c_heterodimer_seed104"
        raw_h = rfd4_dir / f"raw_{rid_h}.cif"
        ann_h = rfd4_dir / f"ann_{rid_h}.cif"
        aw_h = rfd4_dir / f"author_{rid_h}.py"
        spec_h = rfd4_dir / f"spec_{rid_h}.yaml"
        raw_m_h = _write_raw_wave16_cif(
            raw_h,
            protein_chains=[("A", a_mature), ("B", motif_s36_seed104), ("Q", lock_099_res)],
            ligand_chains=s104["glycan_chains"],
            include_a3g3f_struct_conn=True,
        )
        aw_h.write_text(
            build_wave16_atomworks_author_script(
                raw_cif=raw_h,
                out_annotated_cif=ann_h,
                expandable_segments=[
                    {"new_chain": False, "anchor_chain": "B", "anchor_resid": 43, "insert_before": False, "seg_min": 40, "seg_max": 60, "force_helix": False}
                ],
                hotspots_chain_a_seq_resids=(),
            ),
            encoding="utf-8",
        )
        spec_h.write_text(f"w16_{rid_h}:\n  input: {ann_h}\n  input_as_annotated_cif: true\n", encoding="utf-8")
        recipes[rid_h] = {
            "recipe_id": rid_h,
            "track": "track_16c_fixed_motif_polymer",
            "topology": "heterodimer_connector",
            "gal3_mutant": "N174A",
            "lock_source": f"099_{tier_099}",
            "lock_seq": lock_099_seq,
            "motif_s3_s6_seq": motif["sequence"],
            "has_covalent_links": True,
            "frozen_prefix_len": 43,
            "frozen_suffix_len": 0,
            "design_chain": "B",
            "partner_chain": "Q",
            "len_range": [83, 103],
            "raw_cif": str(raw_h),
            "annotated_cif": str(ann_h),
            "author_script": str(aw_h),
            "spec_yaml": str(spec_h),
            "raw_meta": raw_m_h,
        }

    # Optional Recipe 16-C3: Joint co-folded `15d2_pos` pose (`099` + `S3-S6` on `GAL-O`, `16.67 A` gap!)
    if cif_15d2 is not None and cif_15d2.exists():
        cx15 = structure.load_structure(cif_15d2, target_chain="A", binder_chain="B", glycan_chain_ids=None)
        a15 = cx15.all_chains["A"]
        b15 = cx15.all_chains["B"]
        a15_res = [(548 + r, comp, atoms) for r, comp, atoms in _collect_clean_chain_residues(a15, lo=1, hi=178, strip_oxt=True)]
        gly15 = [
            (
                cid,
                str(cx15.all_chains[cid].resnames[0]).strip().upper(),
                [
                    (str(cx15.all_chains[cid].elements[i]).strip().upper(), str(cx15.all_chains[cid].atom_names[i]).strip(), np.asarray(cx15.all_chains[cid].xyz[i], dtype=np.float64))
                    for i in range(len(cx15.all_chains[cid].xyz))
                ],
            )
            for cid in w15.A3G3F_CHAIN_IDS
            if cid in cx15.all_chains
        ]
        # 15d2 B has 099 T4_s4b (1..79) and Gal3 S3-S6 (126..168)
        b15_099 = _collect_clean_chain_residues(b15, lo=1, hi=79, strip_oxt=True)
        b15_s36_ca = np.asarray([b15._atom_coord(r - 1, "CA") for r in range(126, 169)], dtype=np.float64)
        r15, m15, t15 = structure.kabsch_align(motif["ca_xyz"], b15_s36_ca)
        s36_15d2_anchor = len(b15_099) + 1  # 80 (matches sequential label_seq_id)
        s36_15d2 = _transform_residues(motif["residues"], r15, m15, t15, renumber_from=s36_15d2_anchor)
        seq_099_15 = "".join(AA3_TO_1[c] for _, c, _ in b15_099)

        rid_15 = "16c_bridge_15d2"
        raw_15 = rfd4_dir / f"raw_{rid_15}.cif"
        ann_15 = rfd4_dir / f"ann_{rid_15}.cif"
        aw_15 = rfd4_dir / f"author_{rid_15}.py"
        spec_15 = rfd4_dir / f"spec_{rid_15}.yaml"
        raw_m_15 = _write_raw_wave16_cif(
            raw_15,
            protein_chains=[("A", a15_res), ("B", b15_099 + s36_15d2)],
            ligand_chains=gly15,
            include_a3g3f_struct_conn=True,
        )
        aw_15.write_text(
            build_wave16_atomworks_author_script(
                raw_cif=raw_15,
                out_annotated_cif=ann_15,
                expandable_segments=[
                    {"new_chain": False, "anchor_chain": "B", "anchor_resid": s36_15d2_anchor, "insert_before": True, "seg_min": 40, "seg_max": 60, "force_helix": False}
                ],
                hotspots_chain_a_seq_resids=(),
            ),
            encoding="utf-8",
        )
        spec_15.write_text(f"w16_{rid_15}:\n  input: {ann_15}\n  input_as_annotated_cif: true\n", encoding="utf-8")
        recipes[rid_15] = {
            "recipe_id": rid_15,
            "track": "track_16c_fixed_motif_polymer",
            "topology": "single_chain_helical_bridge_15d2",
            "gal3_mutant": "N174A",
            "lock_source": "15d2_099_T4_s4b",
            "lock_seq": seq_099_15,
            "motif_s3_s6_seq": motif["sequence"],
            "has_covalent_links": True,
            "frozen_prefix_len": 79,
            "frozen_suffix_len": 43,
            "design_chain": "B",
            "len_range": [162, 182],
            "raw_cif": str(raw_15),
            "annotated_cif": str(ann_15),
            "author_script": str(aw_15),
            "spec_yaml": str(spec_15),
            "raw_meta": raw_m_15,
        }

    # Optional Recipe 16-C4: Rescued `15b2` Sushi 4 interface residues + `S3-S6` polymer bridge
    # NEVER activate 16-C4 unless rescued_15b2_cif is explicitly passed.
    if rescued_15b2_cif is not None:
        r15b2_path = Path(rescued_15b2_cif)
        if not r15b2_path.exists():
            raise FileNotFoundError(f"Explicitly requested --rescued-15b2-cif does not exist: {r15b2_path}")
        cx_15b2 = structure.load_structure(
            r15b2_path, target_chain="A", binder_chain=rescued_15b2_chain, glycan_chain_ids=None
        )
        if "A" not in cx_15b2.all_chains:
            raise KeyError(f"Missing target chain 'A' in {r15b2_path}")
        if rescued_15b2_chain not in cx_15b2.all_chains:
            raise KeyError(
                f"16-C4 chain {rescued_15b2_chain!r} missing from {r15b2_path} (chains={sorted(cx_15b2.all_chains)})"
            )
        a_15b2 = cx_15b2.all_chains["A"]
        q_15b2 = cx_15b2.all_chains[rescued_15b2_chain]
        s4_ca_b2 = np.asarray([a_15b2._atom_coord(r, "CA") for r in range(84)], dtype=np.float64)
        rb2, mb2, tb2 = structure.kabsch_align(s4_ca_b2, s4_ca_s104)
        q_raw = _collect_clean_chain_residues(q_15b2, strip_oxt=True)
        design_len = int(rescued_15b2_design_len) if rescued_15b2_design_len is not None else int(q_15b2.n_res)
        assert len(q_raw) == design_len and int(q_15b2.n_res) == design_len, (
            f"16-C4 chain {rescued_15b2_chain!r} length {len(q_raw)} != design_len {design_len}"
        )
        if rescued_15b2_design_len is None and len(q_raw) >= 120:
            raise ValueError(
                f"16-C4 chain {rescued_15b2_chain!r} has {len(q_raw)} aa (>=120 aa); "
                f"likely picked Gal3/target chain instead of 15b2 miniprotein (expected chain 'Q')"
            )
        q_al = _transform_residues(q_raw, rb2, mb2, tb2, renumber_from=1)
        s4_xyz_s104 = np.vstack([s104["ch_a"].xyz[s104["ch_a"].atom_res == r] for r in range(84)])
        iface_indices = [
            idx
            for idx, (_rid, _c, atoms) in enumerate(q_al)
            if float(np.linalg.norm(np.asarray([xyz for _, _, xyz in atoms])[:, None, :] - s4_xyz_s104[None, :, :], axis=-1).min()) <= 5.5
        ]
        if iface_indices:
            lo_if = max(0, min(iface_indices) - 1)
            hi_if = min(len(q_al) - 1, max(iface_indices) + 1)
            pinned_b2 = [(i + 1, comp, atoms) for i, (_r, comp, atoms) in enumerate(q_al[lo_if : hi_if + 1])]
            b2_seq = "".join(AA3_TO_1[c] for _, c, _ in pinned_b2)
            check_wave16_sequence_hygiene(b2_seq, label="rescued_15b2_iface")
            n_if = len(pinned_b2)
            s36_b2_anchor = n_if + 1
            s36_b2 = [(n_if + rnum, comp, atoms) for rnum, comp, atoms in motif_s36_seed104]
            rid_b2 = "16c_bridge_15b2_iface"
            raw_b2 = rfd4_dir / f"raw_{rid_b2}.cif"
            ann_b2 = rfd4_dir / f"ann_{rid_b2}.cif"
            aw_b2 = rfd4_dir / f"author_{rid_b2}.py"
            spec_b2 = rfd4_dir / f"spec_{rid_b2}.yaml"
            raw_m_b2 = _write_raw_wave16_cif(
                raw_b2,
                protein_chains=[("A", a_mature), ("B", pinned_b2 + s36_b2)],
                ligand_chains=s104["glycan_chains"],
                include_a3g3f_struct_conn=True,
            )
            aw_b2.write_text(
                build_wave16_atomworks_author_script(
                    raw_cif=raw_b2,
                    out_annotated_cif=ann_b2,
                    expandable_segments=[
                        {"new_chain": False, "anchor_chain": "B", "anchor_resid": s36_b2_anchor, "insert_before": True, "seg_min": 40, "seg_max": 60, "force_helix": False}
                    ],
                    hotspots_chain_a_seq_resids=(),
                ),
                encoding="utf-8",
            )
            spec_b2.write_text(f"w16_{rid_b2}:\n  input: {ann_b2}\n  input_as_annotated_cif: true\n", encoding="utf-8")
            recipes[rid_b2] = {
                "recipe_id": rid_b2,
                "track": "track_16c_fixed_motif_polymer",
                "topology": "single_chain_helical_bridge_15b2_iface",
                "gal3_mutant": "N174A",
                "lock_source": "rescued_15b2_iface",
                "lock_seq": b2_seq,
                "motif_s3_s6_seq": motif["sequence"],
                "has_covalent_links": True,
                "frozen_prefix_len": n_if,
                "frozen_suffix_len": 43,
                "design_chain": "B",
                "len_range": [n_if + 83, n_if + 103],
                "raw_cif": str(raw_b2),
                "annotated_cif": str(ann_b2),
                "author_script": str(aw_b2),
                "spec_yaml": str(spec_b2),
                "raw_meta": raw_m_b2,
            }
    return recipes


def prepare_all_wave16_rfd4_inputs(
    *,
    out_dir: Path,
    pdb_1kjl: Path | None = None,
    seed104_cif: Path | None = None,
    cif_099: Path | None = None,
    cif_15d2: Path | None = None,
    rescued_15b2_cif: Path | None = None,
    rescued_15b2_chain: str = "Q",
    rescued_15b2_design_len: int | None = None,
) -> dict[str, Any]:
    """Emit all Track 16-A, Track 16-B, and Track 16-C raw CIFs, AtomWorks authoring scripts, and RFD4 YAML specs."""
    refs = resolve_reference_paths(
        pdb_1kjl=pdb_1kjl, seed104_cif=seed104_cif, cif_099=cif_099, cif_15d2=cif_15d2
    )
    if refs["pdb_1kjl"] is None:
        raise FileNotFoundError("Missing 1KJL.pdb reference structure")

    recipes: dict[str, dict[str, Any]] = {}
    recipes.update(prepare_track16a_recipes(out_dir=out_dir, pdb_1kjl=refs["pdb_1kjl"]))
    if refs["seed104_cif"] is not None:
        recipes.update(
            prepare_track16b_recipes(out_dir=out_dir, pdb_1kjl=refs["pdb_1kjl"], seed104_cif=refs["seed104_cif"])
        )
        recipes.update(
            prepare_track16c_recipes(
                out_dir=out_dir,
                pdb_1kjl=refs["pdb_1kjl"],
                seed104_cif=refs["seed104_cif"],
                cif_099=refs["cif_099"],
                cif_15d2=refs["cif_15d2"],
                rescued_15b2_cif=rescued_15b2_cif,
                rescued_15b2_chain=rescued_15b2_chain,
                rescued_15b2_design_len=rescued_15b2_design_len,
            )
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "generated_utc": _utc_now(),
        "rfd3_banned": True,
        "blank_start_af3h_banned": True,
        "references": {k: (str(v) if v is not None else None) for k, v in refs.items()},
        "n_recipes": len(recipes),
        "recipes": recipes,
    }
    (out_dir / "wave16_rfd4_inputs_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Official RFD4-Proteina AtomWorks + check_annotated_cif.py Validator Gate (W11-47/48)
# ---------------------------------------------------------------------------
def parse_wave16_checker_output(
    stdout_text: str,
    *,
    has_covalent_links: bool = True,
) -> dict[str, Any]:
    """Parse `check_annotated_cif.py` stdout into structured violation counts & W11-47/48 pass status."""
    codes_by_sev: dict[str, list[str]] = {"error": [], "warn": [], "note": []}
    for ln in stdout_text.splitlines():
        m = re.match(r"^\s*(ERROR|WARN|note)\s+\[([a-zA-Z0-9_]+)\]", ln)
        if m:
            sev = m.group(1).strip().lower()
            codes_by_sev.setdefault(sev, []).append(m.group(2).strip())
    m_sum = re.search(r"(\d+)\s+error\(s\),\s+(\d+)\s+warning\(s\),\s+(\d+)\s+note\(s\)", stdout_text)
    n_err = int(m_sum.group(1)) if m_sum else len(codes_by_sev["error"])
    n_warn = int(m_sum.group(2)) if m_sum else len(codes_by_sev["warn"])
    n_note = int(m_sum.group(3)) if m_sum else len(codes_by_sev["note"])

    forbidden = set(FORBIDDEN_CHECKER_CODES)
    if has_covalent_links:
        forbidden.add("struct_conn_absent")
    all_codes = codes_by_sev["error"] + codes_by_sev["warn"] + codes_by_sev["note"]
    forbidden_hits = sorted(set(all_codes) & forbidden)

    # Also catch unexpected component/ligand warnings (e.g. Track 16-A GAL should have 0 missing CCD atoms)
    unexpected_warns: list[str] = []
    allowed_info = {"component_ccd_atom_set_mismatch", "ligand_all_single_bonds", "struct_conn_ok"}
    if has_covalent_links:
        allowed_info.add("component_ccd_atoms_missing")
    else:
        allowed_info.add("struct_conn_absent")
    for c in codes_by_sev["warn"]:
        if c not in forbidden and c not in allowed_info:
            unexpected_warns.append(c)

    return {
        "n_errors": n_err,
        "n_warnings": n_warn,
        "n_notes": n_note,
        "codes_by_severity": codes_by_sev,
        "forbidden_hits": forbidden_hits,
        "unexpected_warnings": sorted(set(unexpected_warns)),
        "clean_pass": (n_err == 0) and (n_note == 0) and (len(forbidden_hits) == 0) and (len(unexpected_warns) == 0),
        "strict_zero_warnings": (n_err == 0) and (n_warn == 0) and (n_note == 0),
    }


def author_and_validate_wave16_rfd4_cifs(
    recipes: Mapping[str, Mapping[str, Any]],
    *,
    rfd4_py: Path = DEFAULT_RFD4_PY,
    rfd4_dir: Path = DEFAULT_RFD4_DIR,
    rfd4_data: Path = DEFAULT_RFD4_DATA,
    check_script: Path = DEFAULT_CHECK_SCRIPT,
    inspect_script: Path = DEFAULT_INSPECT_SCRIPT,
    verify_dataloader: bool = True,
    runner: Any = subprocess.run,
) -> dict[str, Any]:
    """Execute AtomWorks authoring + `check_annotated_cif.py` + `inspect_cif.py` + optional CPU `get_dataset_from_cfg`."""
    if not rfd4_py.exists():
        raise FileNotFoundError(f"rfd4 Python missing: {rfd4_py}")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["ALLOW_BIOTITE_CCD"] = "True"
    env["DATA_PATH"] = str(rfd4_data)
    env["PROJECT_ROOT"] = str(rfd4_dir)
    env["HF_HUB_OFFLINE"] = "1"
    env["PYTHONPATH"] = f"{rfd4_dir / 'src'}:{rfd4_dir / 'lib' / 'atomworks' / 'src'}"

    reports: dict[str, Any] = {}
    for rid, rec in recipes.items():
        p_aw = runner([str(rfd4_py), str(rec["author_script"])], env=env, text=True, capture_output=True)
        if getattr(p_aw, "returncode", 0) != 0:
            raise RuntimeError(f"AtomWorks author failed for {rid}:\n{getattr(p_aw, 'stdout', '')}\n{getattr(p_aw, 'stderr', '')}")
        aw_meta: dict[str, Any] = {}
        for ln in str(getattr(p_aw, "stdout", "")).splitlines():
            if ln.startswith("ATOMWORKS_W16_JSON="):
                aw_meta = json.loads(ln.split("=", 1)[1])
                break

        ann_cif = Path(str(rec["annotated_cif"]))
        p_chk = runner([str(rfd4_py), str(check_script), str(ann_cif)], env=env, text=True, capture_output=True)
        chk_out = str(getattr(p_chk, "stdout", ""))
        parsed = parse_wave16_checker_output(chk_out, has_covalent_links=bool(rec.get("has_covalent_links", True)))
        if getattr(p_chk, "returncode", 0) != 0 or not parsed["clean_pass"]:
            raise RuntimeError(f"check_annotated_cif.py rejected {ann_cif}: {parsed}\n{chk_out}\n{getattr(p_chk, 'stderr', '')}")

        p_ins = runner([str(rfd4_py), str(inspect_script), str(ann_cif)], env=env, text=True, capture_output=True)
        if getattr(p_ins, "returncode", 0) != 0:
            raise RuntimeError(f"inspect_cif.py failed for {ann_cif}: {getattr(p_ins, 'stderr', '')}")

        dataloader_ok = None
        if verify_dataloader:
            dl_code = (
                "from hydra import compose, initialize_config_dir\n"
                "from rfproteina.generate import get_dataset_from_cfg\n"
                f"with initialize_config_dir(version_base='1.3', config_dir={str(rfd4_dir / 'configs')!r}):\n"
                "    cfg = compose(config_name='inference', overrides=[\n"
                f"        'inputs={str(rec['spec_yaml'])}',\n"
                "        'num_replicates=1',\n"
                "        'batch_size=1',\n"
                "        'compile_lengths=null',\n"
                "        '~metrics',\n"
                "    ])\n"
                "    ds = get_dataset_from_cfg(cfg, 0)\n"
                "    item = ds[0]\n"
                "    print('DATALOADER_OK', len(item.get('atom_array', [])), len(item.get('feats', {})))\n"
            )
            p_dl = runner([str(rfd4_py), "-c", dl_code], cwd=str(rfd4_dir), env=env, text=True, capture_output=True)
            if getattr(p_dl, "returncode", 0) != 0:
                raise RuntimeError(f"RFD4 dataloader smoke failed for {rid}: {getattr(p_dl, 'stderr', '')}")
            dataloader_ok = True

        reports[rid] = {
            "author_meta": aw_meta,
            "checker": parsed,
            "check_stdout": chk_out.strip(),
            "inspect_head": str(getattr(p_ins, "stdout", "")).splitlines()[:15],
            "dataloader_ok": dataloader_ok,
        }
    return reports


# ---------------------------------------------------------------------------
# RFD4-Proteina Native Co-Design + Hybrid LigandMPNN + Stage-0 Apo Gate
# ---------------------------------------------------------------------------
def build_wave16_rfd4_generate_cmd(
    *,
    spec_yaml: Path,
    out_dir: Path,
    run_name: str,
    n_designs: int = 128,
    batch_size: int = 8,
    seed: int = 20261601,
    rfd4_gen: Path = DEFAULT_RFD4_GEN,
    gpu_lock_path: Path | None = DEFAULT_GPU_LOCK_PATH,
    cpu_affinity: str = "0-47,96-143",
) -> list[str]:
    """Build deterministic RFD4-Proteina v0.0.3 generation CLI wrapped with `flock -s` and NUMA `taskset`."""
    cmd = rfd4f.build_rfd4_generate_cmd(
        rfd4_gen=rfd4_gen,
        spec_yaml=spec_yaml,
        out_dir=out_dir,
        run_name=run_name,
        n_designs=int(n_designs),
        batch_size=int(batch_size),
        seed=int(seed),
    )
    if cpu_affinity.strip():
        cmd = ["taskset", "-c", cpu_affinity.strip(), *cmd]
    if gpu_lock_path is not None:
        cmd = ["flock", "-s", str(gpu_lock_path), *cmd]
    return cmd


def _expected_s36_sequence(gal3_mutant: str) -> str:
    return GAL3_S3_S6_N174A_SEQ if str(gal3_mutant).upper() == "N174A" else GAL3_S3_S6_WT_C173S_SEQ


def _find_s36_start_in_seq(seq: str, *, gal3_mutant: str) -> int | None:
    s36 = _expected_s36_sequence(gal3_mutant)
    idx = str(seq).upper().find(s36)
    return idx if idx >= 0 else None


def extract_rfd4_native_wave16_candidate(
    bb_cif: Path,
    *,
    recipe: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Extract RFD4-Proteina native Chain B sequence FIRST (`W11-49`), verifying exact pinned motif + `0 Cys / 0 de novo Pro / 0 sequon`."""
    d_chain = str(recipe.get("design_chain", "B"))
    cx = structure.load_structure(bb_cif, target_chain="A", binder_chain=d_chain, glycan_chain_ids=None)
    b_ch = cx.all_chains.get(d_chain)
    if b_ch is None or b_ch.n_res == 0:
        return None
    seq = "".join(AA3_TO_1.get(str(rn).upper(), "X") for rn in b_ch.resnames)
    if "X" in seq:
        return None
    mut = str(recipe.get("gal3_mutant", "N174A"))
    s36_idx0 = _find_s36_start_in_seq(seq, gal3_mutant=mut)
    if s36_idx0 is None:
        return None
    nat_pro = [s36_idx0 + GAL3_S3_S6_NATIVE_PRO_1BASED]
    hyg = check_wave16_sequence_hygiene(seq, label=bb_cif.stem, native_pro_positions_1based=nat_pro)
    if not hyg["hygiene_ok"]:
        return None
    lock_seq = str(recipe.get("lock_seq") or "")
    if lock_seq and lock_seq not in seq and not recipe.get("partner_chain"):
        return None
    return {
        "seq_source": "rfd4_native",
        "sequence": seq,
        "s36_start_idx0": s36_idx0,
        "native_pro_positions_1based": nat_pro,
        "hygiene": hyg,
        "backbone_cif": str(bb_cif),
    }


def compute_cb_burial_counts(
    ch: structure.ChainAtoms,
    *,
    radius_A: float = 10.0,
) -> list[int]:
    """Count intra-chain `Cβ` (or `Cα` fallback for Gly/backbone) neighbors within `radius_A` per residue (`W11-62`)."""
    n_res = int(ch.n_res)
    if n_res <= 0:
        return []
    rep_xyz = np.zeros((n_res, 3), dtype=np.float64)
    valid = np.zeros(n_res, dtype=bool)
    for i in range(n_res):
        idx = np.nonzero(ch.atom_res == i)[0]
        if len(idx) == 0:
            continue
        names = {str(ch.atom_names[j]).strip().upper(): np.asarray(ch.xyz[j], dtype=np.float64) for j in idx}
        if "CB" in names:
            rep_xyz[i] = names["CB"]
        elif "CA" in names:
            rep_xyz[i] = names["CA"]
        else:
            rep_xyz[i] = np.asarray(ch.xyz[idx], dtype=np.float64).mean(axis=0)
        valid[i] = True
    if not valid.any():
        return [0] * n_res
    dmat = np.linalg.norm(rep_xyz[:, None, :] - rep_xyz[None, :, :], axis=-1)
    counts: list[int] = []
    r_cut = float(radius_A)
    for i in range(n_res):
        if not valid[i]:
            counts.append(0)
            continue
        nbrs = int(np.sum((dmat[i] <= r_cut) & valid & (np.arange(n_res) != i)))
        counts.append(nbrs)
    return counts


def select_wave16_candidates_native_first(
    bb_cif: Path,
    *,
    recipe: Mapping[str, Any],
    mpnn_sequences: Sequence[Mapping[str, Any] | str] = (),
    include_invalid_hygiene: bool = False,
) -> list[dict[str, Any]]:
    """Order candidate sequences with RFD4 native co-designed sequence strictly FIRST (`W11-62`)."""
    ordered: list[dict[str, Any]] = []
    seen_seqs: set[str] = set()
    nat = extract_rfd4_native_wave16_candidate(bb_cif, recipe=recipe)
    if nat is not None and (include_invalid_hygiene or nat["hygiene"]["hygiene_ok"]):
        seen_seqs.add(str(nat["sequence"]))
        ordered.append(
            {
                **nat,
                "rank_order": 0,
                "is_rfd4_native": True,
            }
        )

    rid = str(recipe.get("recipe_id", bb_cif.stem))
    d_chain = str(recipe.get("design_chain", "B"))
    gal3_mut = str(recipe.get("gal3_mutant", "N174A"))
    for k, item in enumerate(mpnn_sequences):
        if isinstance(item, str):
            seq = item.strip().upper()
            src = "hybrid_mpnn"
            extra: dict[str, Any] = {}
        else:
            seq = str(item.get("sequence", "")).strip().upper()
            src = str(item.get("seq_source", "hybrid_mpnn"))
            extra = {ek: ev for ek, ev in item.items() if ek not in {"sequence", "seq_source", "hygiene", "rank_order"}}
        if not seq or seq in seen_seqs:
            continue
        s36_pos = _find_s36_start_in_seq(seq, gal3_mutant=gal3_mut)
        if s36_pos is None:
            continue
        nat_pro = [s36_pos + GAL3_S3_S6_NATIVE_PRO_1BASED]
        hyg = check_wave16_sequence_hygiene(
            seq,
            label=f"{rid}_{bb_cif.stem}_{src}_{k:02d}",
            native_pro_positions_1based=nat_pro,
        )
        if not include_invalid_hygiene and not hyg["hygiene_ok"]:
            continue
        seen_seqs.add(seq)
        ordered.append(
            {
                "candidate_id": f"{rid}_{bb_cif.stem}_{src}_{k:02d}",
                "design_chain": d_chain,
                "seq_source": src,
                "sequence": seq,
                "s36_start_idx0": s36_pos,
                "native_pro_positions_1based": nat_pro,
                "hygiene": hyg,
                "backbone_cif": str(bb_cif),
                "is_rfd4_native": False,
                "rank_order": len(ordered),
                **extra,
            }
        )
    return ordered


def parse_wave16_mpnn_candidates(
    fa_path: Path,
    *,
    design_chain_idx: int = -1,
    expected_len: int | None = None,
    gal3_mutant: str = "N174A",
    include_native: bool = False,
    seq_source: str = "mpnn",
) -> list[dict[str, Any]]:
    """Parse MPNN `.fa` output for Wave 16, exempting ONLY `S3-S6` native trans-Pro (`P161`) even in `split_nc` middle topology."""
    if not fa_path.exists():
        return []
    records: list[tuple[str, str]] = []
    cur_hdr: str | None = None
    seq_buf: list[str] = []
    for raw in fa_path.read_text(encoding="utf-8").splitlines():
        ln = raw.strip()
        if not ln:
            continue
        if ln.startswith(">"):
            if cur_hdr is not None:
                records.append((cur_hdr, "".join(seq_buf)))
            cur_hdr = ln[1:].strip()
            seq_buf = []
        else:
            seq_buf.append(ln)
    if cur_hdr is not None:
        records.append((cur_hdr, "".join(seq_buf)))

    out: list[dict[str, Any]] = []
    seen_seqs: set[str] = set()
    for hdr, raw_seq in records:
        is_native = ("id=" not in hdr) and (len(records) > 1)
        if is_native and not include_native:
            continue
        parts = [p.strip().upper() for p in re.split(r"[:/]", raw_seq) if p.strip()]
        if not parts:
            continue
        idx_pick = design_chain_idx if (-len(parts) <= design_chain_idx < len(parts)) else -1
        b_seq = parts[idx_pick]
        if expected_len is not None and len(b_seq) != int(expected_len):
            matched = [p for p in parts if len(p) == int(expected_len)]
            if not matched:
                continue
            b_seq = matched[-1]
        if any(ch not in AA1_TO_3 for ch in b_seq):
            continue
        s36_pos = _find_s36_start_in_seq(b_seq, gal3_mutant=gal3_mutant)
        if s36_pos is None:
            continue
        nat_pro = [s36_pos + GAL3_S3_S6_NATIVE_PRO_1BASED]
        hyg = check_wave16_sequence_hygiene(
            b_seq,
            label=f"{fa_path.stem}_{seq_source}",
            native_pro_positions_1based=nat_pro,
        )
        if not hyg["hygiene_ok"]:
            continue
        if b_seq in seen_seqs:
            continue
        seen_seqs.add(b_seq)
        m_conf = re.search(r"overall_confidence=([-+]?\d*\.?\d+)", hdr)
        conf = float(m_conf.group(1)) if m_conf else (1.0 if is_native else 0.0)
        out.append(
            {
                "sequence": b_seq,
                "confidence": conf,
                "seq_source": "rfd4_native" if is_native else str(seq_source),
                "is_rfd4_native": bool(is_native),
                "s36_start_idx0": s36_pos,
                "hygiene": hyg,
                "header": hdr,
            }
        )
    out.sort(key=lambda r: (0 if r.get("is_rfd4_native") else 1, -float(r["confidence"])))
    return out


def infer_wave16_frozen_mask(
    sequence: str,
    *,
    gal3_mutant: str = "N174A",
    recipe: Mapping[str, Any] | None = None,
) -> list[int]:
    """Return sorted 0-based indices of frozen `S3-S6` + `099` / prefix / suffix motif residues."""
    seq = str(sequence).strip().upper()
    n_res = len(seq)
    frozen: set[int] = set()
    s36_idx0 = _find_s36_start_in_seq(seq, gal3_mutant=gal3_mutant)
    if s36_idx0 is not None:
        frozen.update(range(s36_idx0, min(n_res, s36_idx0 + GAL3_S3_S6_LEN)))

    if recipe is not None:
        f_pref = int(recipe.get("frozen_prefix_len", 0) or 0)
        f_suff = int(recipe.get("frozen_suffix_len", 0) or 0)
        if f_pref > 0:
            frozen.update(range(min(n_res, f_pref)))
        if f_suff > 0:
            frozen.update(range(max(0, n_res - f_suff), n_res))
        lock_seq = str(recipe.get("lock_seq") or "").strip().upper()
        if lock_seq:
            lpos = seq.find(lock_seq)
            if lpos >= 0:
                frozen.update(range(lpos, min(n_res, lpos + len(lock_seq))))

    # Also detect 099 anchor prefix when recipe is omitted
    lock_start = seq.find(w15.ANCHOR_099_WT_SEQ[:15])
    if lock_start >= 0:
        frozen.update(range(lock_start, min(n_res, lock_start + 79)))
    return sorted(frozen)


def _resolve_core_cf_and_fuc_chains(
    struct_path: Path,
    cx: structure.ComplexCoords,
    *,
    target_chain: str = "A",
) -> tuple[list[str], list[str]]:
    """Resolve `core_cf_chains` (`GlcNAc1-Fuc-GlcNAc2-BMA`, NEVER LacNAc `I,J,K`) and `fuc_chains`."""
    has_sugars = bool(cx.glycan_chains) or any(
        any(str(rn).strip().upper() in w14b.SUGAR_RESNAMES for rn in ch.resnames)
        for ch in cx.all_chains.values()
    )
    if not has_sugars:
        return [], []

    roles = w14b.resolve_glycan_role_chains(struct_path, cx, target_chain=target_chain)
    lacnac_ijk = {str(c) for c in (roles.get("glcnac_ijk_chains") or {}).values() if c}
    fuc_chains = sorted(
        {
            str(c)
            for c in (roles.get("fuc_chains") or ())
            if c in cx.all_chains
        }
        | {
            cid
            for cid, ch in cx.all_chains.items()
            if any(str(rn).strip().upper() == "FUC" for rn in ch.resnames)
        }
    )
    core_cf_chains = sorted(
        {
            str(c)
            for c in (roles.get("core_cf_chains") or ())
            if c in cx.all_chains and str(c) not in lacnac_ijk
        }
    )
    if not core_cf_chains:
        # Synthetic minimal fixture fallback when _struct_conn / 3D tree links are absent
        for cid in ("C", "D", "E", "F"):
            if cid in cx.all_chains and cid not in lacnac_ijk:
                rns = {str(rn).strip().upper() for rn in cx.all_chains[cid].resnames}
                if rns & {"NAG", "FUC", "BMA"}:
                    core_cf_chains.append(cid)
        core_cf_chains = sorted(set(core_cf_chains))
    return core_cf_chains, fuc_chains


def _subset_designed_bb_cb_chain(
    b_ch: structure.ChainAtoms,
    designed_idx0: Sequence[int],
) -> tuple[structure.ChainAtoms, np.ndarray]:
    """Extract `BB+CB` (`N, CA, C, O, CB`) atoms strictly for `designed_idx0` residues."""
    bb_cb_names = {"N", "CA", "C", "O", "CB"}
    des_set = set(int(i) for i in designed_idx0)
    res_atoms_list: list[tuple[int, str, str, str, tuple[float, float, float]]] = []
    pts_out: list[np.ndarray] = []
    for r_idx in sorted(des_set):
        if r_idx < 0 or r_idx >= b_ch.n_res:
            continue
        rid = int(b_ch.resids[r_idx])
        rn = str(b_ch.resnames[r_idx]).strip().upper()
        for ai in np.nonzero(b_ch.atom_res == r_idx)[0]:
            an = str(b_ch.atom_names[ai]).strip().upper()
            if an not in bb_cb_names:
                continue
            el = str(b_ch.elements[ai]).strip().upper() or an[0]
            pt = np.asarray(b_ch.xyz[ai], dtype=np.float64)
            pts_out.append(pt)
            res_atoms_list.append((rid, rn, an, el, (float(pt[0]), float(pt[1]), float(pt[2]))))
    sub_ch = structure._build_chain_atoms(b_ch.chain_id, res_atoms_list)
    xyz = np.asarray(pts_out, dtype=np.float64) if pts_out else np.zeros((0, 3), dtype=np.float64)
    return sub_ch, xyz


def filter_wave16_rfd4_backbone_bb_cb(
    bb_cif: Path,
    *,
    recipe: Mapping[str, Any],
    full_bare_map: structure.FullBareStericMap | None = None,
    target_chain: str = "A",
) -> dict[str, Any]:
    """Pre-MPNN RFD4 `BB+CB` hard filter (`W11-33`/`W11-44`/`W11-60`) on CPU."""
    d_chain = str(recipe.get("design_chain", "B"))
    rid = str(recipe.get("recipe_id", bb_cif.stem))
    cx = structure.load_structure(bb_cif, target_chain=target_chain, binder_chain=d_chain, glycan_chain_ids=None)
    b_ch = cx.all_chains.get(d_chain)
    if b_ch is None or b_ch.n_res == 0:
        return {
            "backbone_cif": str(bb_cif),
            "recipe_id": rid,
            "design_chain": d_chain,
            "n_designed_res": 0,
            "c8_s36": 0,
            "frac_d_le_8A_s36": 0.0,
            "designed_rg_A": None,
            "bb_cb_pass": False,
            "reject_reasons": [f"missing_design_chain:{d_chain}"],
        }

    seq_b = "".join(AA3_TO_1.get(str(rn).upper(), "X") for rn in b_ch.resnames)
    frozen_idx = infer_wave16_frozen_mask(
        seq_b, gal3_mutant=str(recipe.get("gal3_mutant", "N174A")), recipe=recipe
    )
    frozen_set = set(frozen_idx)
    designed_idx = [i for i in range(b_ch.n_res) if i not in frozen_set]
    des_ch, des_xyz = _subset_designed_bb_cb_chain(b_ch, designed_idx)

    s36_start = _find_s36_start_in_seq(seq_b, gal3_mutant=str(recipe.get("gal3_mutant", "N174A")))
    s36_idx = (
        list(range(s36_start, s36_start + GAL3_S3_S6_LEN))
        if s36_start is not None
        else list(frozen_idx)
    )
    _, s36_bb_cb_xyz = _subset_designed_bb_cb_chain(b_ch, s36_idx)

    c8_s36 = 0
    if len(s36_bb_cb_xyz) > 0 and designed_idx:
        for ri in designed_idx:
            res_atom_idx = np.nonzero(b_ch.atom_res == ri)[0]
            cacb_idx = [ai for ai in res_atom_idx if str(b_ch.atom_names[ai]).strip().upper() in {"CA", "CB"}]
            pts = b_ch.xyz[cacb_idx] if cacb_idx else b_ch.xyz[res_atom_idx]
            if len(pts) > 0 and float(np.linalg.norm(pts[:, None, :] - s36_bb_cb_xyz[None, :, :], axis=-1).min()) <= 8.0:
                c8_s36 += 1
    frac_d_le_8A_s36 = round(float(c8_s36) / float(len(designed_idx)), 4) if designed_idx else 0.0

    des_ca_pts: list[np.ndarray] = []
    for ri in designed_idx:
        for ai in np.nonzero(b_ch.atom_res == ri)[0]:
            if str(b_ch.atom_names[ai]).strip().upper() == "CA":
                des_ca_pts.append(b_ch.xyz[ai])
                break
    designed_rg_A: float | None = None
    if len(des_ca_pts) >= 2:
        ca_arr = np.asarray(des_ca_pts, dtype=np.float64)
        designed_rg_A = round(float(np.sqrt(np.mean(np.sum((ca_arr - ca_arr.mean(axis=0)) ** 2, axis=-1)))), 3)
    elif len(des_ca_pts) == 1:
        designed_rg_A = 0.0

    core_cf_chains, fuc_chains = _resolve_core_cf_and_fuc_chains(bb_cif, cx, target_chain=target_chain)

    min_dist_fuc: float | None = None
    fuc_parts = [cx.all_chains[c].xyz for c in fuc_chains if c in cx.all_chains and len(cx.all_chains[c].xyz) > 0]
    if fuc_parts and len(des_xyz) > 0:
        fuc_xyz = np.vstack(fuc_parts)
        min_dist_fuc = round(float(np.linalg.norm(des_xyz[:, None, :] - fuc_xyz[None, :, :], axis=-1).min()), 3)

    core_cf_c45 = 0
    cf_parts = [cx.all_chains[c].xyz for c in core_cf_chains if c in cx.all_chains and len(cx.all_chains[c].xyz) > 0]
    if cf_parts and len(des_xyz) > 0:
        cf_xyz = np.vstack(cf_parts)
        core_cf_c45 = int(np.sum(np.linalg.norm(des_xyz[:, None, :] - cf_xyz[None, :, :], axis=-1) <= 4.5))

    fb_clash_3a = 0
    if full_bare_map is not None and target_chain in cx.all_chains and cx.all_chains[target_chain].n_res > 0 and len(des_ch.xyz) > 0:
        t_ch = cx.all_chains[target_chain]
        rmin = min(int(r) for r in t_ch.resids)
        expected_ca = len(full_bare_map.s4_ca)
        pred_s4 = (rmin, rmin + expected_ca - 1) if rmin < 100 else full_bare_map.s4_range
        cx_sub = structure.ComplexCoords(
            target=t_ch, binder=des_ch, all_chains={target_chain: t_ch, d_chain: des_ch}, glycan_chains={}
        )
        fb_clash_3a = int(
            structure.compute_full_bare_steric_clashes(
                cx_sub,
                full_bare_map,
                pred_s4_range=pred_s4,
                cutoff=3.0,
                target_chain=target_chain,
                binder_chain=d_chain,
            )["full_bare_clash_atoms"]
        )

    is_16b = rid.startswith("16b") or str(recipe.get("track", "")).startswith("track_16b")
    sushi4_c60: int | None = None
    if target_chain in cx.all_chains and cx.all_chains[target_chain].n_res > 0 and len(des_xyz) > 0:
        t_ch = cx.all_chains[target_chain]
        rmin = min(int(r) for r in t_ch.resids)
        s4_lo = rmin if rmin < 100 else 549
        s4_hi = s4_lo + 83
        s4_mask = np.asarray(
            [s4_lo <= int(t_ch.resids[int(ri)]) <= s4_hi for ri in t_ch.atom_res],
            dtype=bool,
        )
        if np.any(s4_mask):
            s4_xyz = t_ch.xyz[s4_mask]
            sushi4_c60 = int(np.sum(np.linalg.norm(des_xyz[:, None, :] - s4_xyz[None, :, :], axis=-1) <= 6.0))
        else:
            sushi4_c60 = 0

    reject_reasons: list[str] = []
    if len(des_xyz) == 0:
        reject_reasons.append("empty_designed_bb_cb")
    if min_dist_fuc is not None and min_dist_fuc < float(WAVE16_BB_CB_GATES["min_dist_fuc_A"]):
        reject_reasons.append(f"min_dist_fuc_A={min_dist_fuc}<5.0")
    if core_cf_c45 > int(WAVE16_BB_CB_GATES["core_cf_bb_cb_c45_max"]):
        reject_reasons.append(f"core_cf_bb_cb_c45={core_cf_c45}>4")
    if fb_clash_3a > int(WAVE16_BB_CB_GATES["designed_bb_cb_full_bare_clash_3A_max"]):
        reject_reasons.append(f"designed_bb_cb_full_bare_clash_3A={fb_clash_3a}>0")
    if is_16b and (sushi4_c60 is None or sushi4_c60 < int(WAVE16_BB_CB_GATES["sushi4_designed_bb_cb_c60_min_16b"])):
        reject_reasons.append(f"sushi4_designed_bb_cb_c60={sushi4_c60}<5")

    return {
        "backbone_cif": str(bb_cif),
        "recipe_id": rid,
        "design_chain": d_chain,
        "n_designed_res": len(designed_idx),
        "frozen_mask": frozen_idx,
        "fuc_chains": fuc_chains,
        "core_cf_chains": core_cf_chains,
        "min_dist_fuc_A": min_dist_fuc,
        "core_cf_bb_cb_c45": core_cf_c45,
        "designed_bb_cb_full_bare_clash_3A": fb_clash_3a,
        "sushi4_designed_bb_cb_c60": sushi4_c60,
        "c8_s36": c8_s36,
        "frac_d_le_8A_s36": frac_d_le_8A_s36,
        "designed_rg_A": designed_rg_A,
        "bb_cb_pass": len(reject_reasons) == 0,
        "reject_reasons": reject_reasons,
    }


def build_wave16_hybrid_mpnn_cmds(
    bb_cif: Path,
    *,
    out_dir: Path,
    recipe: Mapping[str, Any],
    mpnn_py: Path = w15.DEFAULT_MPNN_PY,
    mpnn_dir: Path = w15.DEFAULT_MPNN_DIR,
    lig_ckpt: Path = w15.DEFAULT_LIG_MPNN_CKPT,
    sol_ckpt: Path = w15.DEFAULT_SOL_MPNN_CKPT,
    n_seqs: int = 8,
    seed: int = 20261601,
    cb_burial_min: int = 8,
    cb_burial_radius_A: float = 10.0,
    gpu_lock_path: Path | None = DEFAULT_GPU_LOCK_PATH,
) -> dict[str, Any]:
    """Build hybrid LigandMPNN (`--omit_AA CP`, `<=5.5 A` polar bias, `<=7.5 A` core-Fuc anti-stem repulsion) + SolubleMPNN polish (`W11-49`, `W11-62`)."""
    d_chain = str(recipe.get("design_chain", "B"))
    bb_pdb = out_dir / f"{bb_cif.stem}.pdb"
    pdb_meta = w15.convert_rfd4_cif_to_mpnn_pdb(bb_cif, bb_pdb, design_chain=d_chain)
    cx = structure.load_structure(bb_pdb, target_chain="A", binder_chain=d_chain, glycan_chain_ids=None)
    cx_cif = structure.load_structure(bb_cif, target_chain="A", binder_chain=d_chain, glycan_chain_ids=None)
    b_ch = cx.all_chains[d_chain]
    seq_b = "".join(AA3_TO_1.get(str(rn).upper(), "X") for rn in b_ch.resnames)
    s36_idx0 = _find_s36_start_in_seq(seq_b, gal3_mutant=str(recipe.get("gal3_mutant", "N174A")))
    if s36_idx0 is None:
        raise ValueError(f"Generated backbone {bb_cif} missing pinned S3-S6 motif in chain {d_chain}")

    fixed_idx0 = set(
        infer_wave16_frozen_mask(seq_b, gal3_mutant=str(recipe.get("gal3_mutant", "N174A")), recipe=recipe)
    )
    fixed_tokens = [f"{d_chain}{int(b_ch.resids[i])}" for i in sorted(fixed_idx0)]
    fixed_str = " ".join(fixed_tokens)

    # W11-62: Compute intra-chain Cβ burial so ONLY solvent-exposed non-core residues (`cb < 8`) can
    # receive polar/anti-stem biases; buried folding-core residues (`cb >= 8`) ALWAYS get 0.0 bias.
    cb_counts = compute_cb_burial_counts(b_ch, radius_A=float(cb_burial_radius_A))
    buried_core_idx0 = {i for i in range(b_ch.n_res) if cb_counts[i] >= int(cb_burial_min)}
    buried_core_tokens = [f"{d_chain}{int(b_ch.resids[i])}" for i in sorted(buried_core_idx0)]

    core_cf_chains, fuc_chains = _resolve_core_cf_and_fuc_chains(bb_cif, cx_cif, target_chain="A")
    cf_xyz_parts = [cx.all_chains[c].xyz for c in core_cf_chains if c in cx.all_chains and len(cx.all_chains[c].xyz) > 0]
    core_cf_xyz = np.vstack(cf_xyz_parts) if cf_xyz_parts else np.zeros((0, 3), dtype=np.float64)

    bias_json = out_dir / f"{bb_cif.stem}_polar_bias.json"
    bias_map: dict[str, dict[str, float]] = {}
    exposed_interface_biased_tokens: list[str] = []
    core_fuc_repulsed_tokens: list[str] = []
    a_xyz = cx.all_chains["A"].xyz if ("A" in cx.all_chains and len(cx.all_chains["A"].xyz) > 0) else np.zeros((0, 3), dtype=np.float64)

    for i in range(b_ch.n_res):
        if i in fixed_idx0 or i in buried_core_idx0:
            continue
        pts = b_ch.xyz[b_ch.atom_res == i]
        if len(pts) == 0:
            continue
        tok = f"{d_chain}{int(b_ch.resids[i])}"
        res_bias: dict[str, float] = {}
        # W11-62: tightened polar interface bias radius <= 5.5 A to target Chain A
        if len(a_xyz) > 0 and float(np.linalg.norm(pts[:, None, :] - a_xyz[None, :, :], axis=-1).min()) <= 5.5:
            for aa, val in w15.INTERFACE_POLAR_NEGATIVE_BIAS.items():
                res_bias[aa] = res_bias.get(aa, 0.0) + float(val)
            exposed_interface_biased_tokens.append(tok)
        # Core-Fuc anti-stem repulsion within <= 7.5 A of core_cf_chains (C,D,E,F only — NEVER LacNAc I,J,K)
        if len(core_cf_xyz) > 0 and float(np.linalg.norm(pts[:, None, :] - core_cf_xyz[None, :, :], axis=-1).min()) <= 7.5:
            for aa, val in CORE_FUC_ANTISTEM_BIAS.items():
                res_bias[aa] = res_bias.get(aa, 0.0) + float(val)
            core_fuc_repulsed_tokens.append(tok)
        if res_bias:
            bias_map[tok] = res_bias

    bias_json.parent.mkdir(parents=True, exist_ok=True)
    bias_json.write_text(json.dumps(bias_map, indent=2) + "\n", encoding="utf-8")

    lig_cmd = w15.build_polar_ligandmpnn_cmd(
        mpnn_py=mpnn_py,
        mpnn_dir=mpnn_dir,
        ckpt_path=lig_ckpt,
        pdb_path=bb_pdb,
        out_dir=out_dir / "ligandmpnn_out",
        design_chain=d_chain,
        bias_json_path=bias_json,
        fixed_residues_str=fixed_str,
        n_seqs=int(n_seqs),
        seed=int(seed),
    )
    # Surface-only SolubleMPNN polish locking pinned motifs, <=8 A interface residues, AND buried core (`W11-49`, `W11-62`)
    surf_fixed = set(fixed_idx0) | buried_core_idx0
    env_xyz_parts = [cx.all_chains[c].xyz for c in cx.all_chains if c != d_chain and len(cx.all_chains[c].xyz) > 0]
    if env_xyz_parts:
        env_xyz = np.vstack(env_xyz_parts)
        for i in range(b_ch.n_res):
            if i not in surf_fixed:
                pts = b_ch.xyz[b_ch.atom_res == i]
                if len(pts) > 0 and float(np.linalg.norm(pts[:, None, :] - env_xyz[None, :, :], axis=-1).min()) <= 8.0:
                    surf_fixed.add(i)
    surf_fixed_str = " ".join(f"{d_chain}{int(b_ch.resids[i])}" for i in sorted(surf_fixed))
    sol_cmd = [
        str(mpnn_py),
        str(mpnn_dir / "run.py"),
        "--model_type",
        "soluble_mpnn",
        "--checkpoint_soluble_mpnn",
        str(sol_ckpt),
        "--pdb_path",
        str(bb_pdb),
        "--out_folder",
        str(out_dir / "solublempnn_out"),
        "--chains_to_design",
        d_chain,
        "--omit_AA",
        "CP",
        "--fixed_residues",
        surf_fixed_str,
        "--number_of_batches",
        "1",
        "--batch_size",
        str(int(n_seqs)),
        "--temperature",
        "0.20",
        "--seed",
        str(int(seed) + 1),
    ]
    if gpu_lock_path is not None:
        lig_cmd = ["flock", "-s", str(gpu_lock_path), *lig_cmd]
        sol_cmd = ["flock", "-s", str(gpu_lock_path), *sol_cmd]

    native_first_preview = extract_rfd4_native_wave16_candidate(bb_cif, recipe=recipe)

    return {
        "pdb_path": str(bb_pdb),
        "pdb_meta": pdb_meta,
        "fixed_residues_str": fixed_str,
        "surface_polish_fixed_str": surf_fixed_str,
        "bias_json_path": str(bias_json),
        "cb_burial_min": int(cb_burial_min),
        "cb_neighbors": cb_counts,
        "buried_core_tokens": buried_core_tokens,
        "exposed_interface_biased_tokens": sorted(bias_map.keys()),
        "core_fuc_repulsed_tokens": sorted(set(core_fuc_repulsed_tokens)),
        "core_cf_chains": core_cf_chains,
        "fuc_chains": fuc_chains,
        "rfd4_native_first": native_first_preview,
        "ligandmpnn_cmd": lig_cmd,
        "solublempnn_cmd": sol_cmd,
    }


def _build_s36_block_diagonal_msa(
    *,
    full_seq: str,
    s36_start_idx0: int,
    gal3_mutant: str,
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
    lock_099_start_idx0: int | None = None,
    lock_099_len: int = 0,
    msa_json_099: Path | None = DEFAULT_099_MSA_JSON,
    max_homologs: int = 512,
) -> str:
    """Build block-diagonal unpaired MSA (`pairedMsa=''`) placing `1KJL S3-S6` slice (`[32:75]`) at exact columns."""
    base_a3m, _ = w14b._load_validated_unpaired_msa(
        gal3_msa_json, w15.GAL3C_C173S_SEQ, min_homologs=100, label="1KJL_S3_S6"
    )
    entries = predictor.parse_a3m(base_a3m)[1:]
    if max_homologs > 0 and len(entries) > int(max_homologs):
        idx_sel = np.linspace(0, len(entries) - 1, int(max_homologs), dtype=int)
        entries = [entries[int(i)] for i in idx_sel]

    lo, hi = GAL3_S3_S6_1KJL_IDX0_SLICE
    total_len = len(full_seq)
    left_pad = "-" * int(s36_start_idx0)
    right_pad = "-" * (total_len - int(s36_start_idx0) - GAL3_S3_S6_LEN)
    n174_local = 174 - 145  # 29

    lines = [">query", full_seq]
    for i, (_hdr, raw_row) in enumerate(entries):
        cols = "".join(ch for ch in raw_row if not ch.islower())
        if len(cols) != len(w15.GAL3C_C173S_SEQ):
            continue
        sl = list(cols[lo:hi])
        if str(gal3_mutant).upper() == "N174A":
            sl[n174_local] = "-"
        lines.append(f">s36_{i}")
        lines.append(left_pad + "".join(sl) + right_pad)

    if lock_099_start_idx0 is not None and lock_099_len > 0:
        a3m_099, _ = w15._load_099_unpaired_msa(msa_json_099)
        entries_0 = predictor.parse_a3m(a3m_099)[1:]
        if max_homologs > 0 and len(entries_0) > int(max_homologs):
            idx_sel0 = np.linspace(0, len(entries_0) - 1, int(max_homologs), dtype=int)
            entries_0 = [entries_0[int(i)] for i in idx_sel0]
        l_pad0 = "-" * int(lock_099_start_idx0)
        r_pad0 = "-" * (total_len - int(lock_099_start_idx0) - int(lock_099_len))
        for j, (_hdr, raw_row) in enumerate(entries_0):
            cols0 = "".join(ch for ch in raw_row if not ch.islower())
            if len(cols0) != int(lock_099_len):
                continue
            lines.append(f">lock099_{j}")
            lines.append(l_pad0 + cols0 + r_pad0)

    return "\n".join(lines) + "\n"


def build_wave16_stage0_apo_and_homodimer_jsons(
    *,
    cand_id: str,
    sequence: str,
    gal3_mutant: str = "N174A",
    partner_seq: str | None = None,
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
    msa_json_099: Path | None = DEFAULT_099_MSA_JSON,
    seed: int = 20261601,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build Stage-0 `apo` monomer (or heterodimer) AND `2x` homodimer AF3 JSONs (`pairedMsa=''`)."""
    seq = str(sequence).strip().upper()
    s36_idx0 = _find_s36_start_in_seq(seq, gal3_mutant=gal3_mutant)
    if s36_idx0 is None:
        raise ValueError(f"{cand_id}: missing S3-S6 ({gal3_mutant}) inside sequence")
    nat_pro = [s36_idx0 + GAL3_S3_S6_NATIVE_PRO_1BASED]
    hyg = check_wave16_sequence_hygiene(seq, label=cand_id, native_pro_positions_1based=nat_pro)
    if not hyg["hygiene_ok"]:
        raise ValueError(f"{cand_id} failed hygiene: {hyg}")

    lock_start = seq.find(w15.ANCHOR_099_WT_SEQ[:15])
    lock_len = 79 if lock_start >= 0 else 0
    unp_a = _build_s36_block_diagonal_msa(
        full_seq=seq,
        s36_start_idx0=s36_idx0,
        gal3_mutant=gal3_mutant,
        gal3_msa_json=gal3_msa_json,
        lock_099_start_idx0=(lock_start if lock_len > 0 else None),
        lock_099_len=lock_len,
        msa_json_099=msa_json_099,
    )
    if partner_seq:
        pseq = str(partner_seq).strip().upper()
        check_wave16_sequence_hygiene(pseq, label=f"{cand_id}_partner")
        p_msa = f">partner\n{pseq}\n"
        if len(pseq) == 79 and msa_json_099 is not None and msa_json_099.exists():
            p_msa, _ = w15._load_099_unpaired_msa(msa_json_099)
        apo_seqs = [
            {"protein": {"id": "A", "sequence": seq, "unpairedMsa": unp_a, "pairedMsa": "", "templates": []}},
            {"protein": {"id": "B", "sequence": pseq, "unpairedMsa": p_msa, "pairedMsa": "", "templates": []}},
        ]
        dim_seqs = [
            {"protein": {"id": ["A", "C"], "sequence": seq, "unpairedMsa": unp_a, "pairedMsa": "", "templates": []}},
            {"protein": {"id": ["B", "D"], "sequence": pseq, "unpairedMsa": p_msa, "pairedMsa": "", "templates": []}},
        ]
    else:
        apo_seqs = [{"protein": {"id": "A", "sequence": seq, "unpairedMsa": unp_a, "pairedMsa": "", "templates": []}}]
        dim_seqs = [{"protein": {"id": ["A", "B"], "sequence": seq, "unpairedMsa": unp_a, "pairedMsa": "", "templates": []}}]

    apo_j = {"name": f"{cand_id}_apo", "modelSeeds": [int(seed)], "sequences": apo_seqs, "dialect": "alphafold3", "version": 1}
    dim_j = {"name": f"{cand_id}_homodimer_2x", "modelSeeds": [int(seed)], "sequences": dim_seqs, "dialect": "alphafold3", "version": 1}
    return apo_j, dim_j


def compute_pocket_heavy_atom_rmsd_vs_1kjl(
    apo_struct_path: Path,
    *,
    gal3_mutant: str = "N174A",
    pdb_1kjl: Path = DEFAULT_1KJL_PDB,
    chain_id: str = "A",
) -> dict[str, Any]:
    """Compute exact pocket heavy-atom RMSD (Å) of `S3–S6` pocket residues vs crystal `1KJL` after Kabsch alignment."""
    motif = extract_1kjl_s3_s6_and_gal(pdb_1kjl=pdb_1kjl, gal3_mutant=gal3_mutant, include_leaving_o1=False)
    cx_apo = structure.load_structure(apo_struct_path, target_chain=chain_id, binder_chain=chain_id, glycan_chain_ids=None)
    ch_apo = cx_apo.all_chains[chain_id]
    apo_seq = "".join(AA3_TO_1.get(str(rn).upper(), "X") for rn in ch_apo.resnames)
    s36_idx0 = _find_s36_start_in_seq(apo_seq, gal3_mutant=gal3_mutant)
    if s36_idx0 is None:
        raise ValueError(f"{apo_struct_path}: S3-S6 motif not found in chain {chain_id}")

    # Align on S3-S6 CA atoms, then compute heavy-atom RMSD on GAL-binding pocket residues {158,160,162,172,174,181,184}
    apo_s36_ca = np.asarray([ch_apo._atom_coord(s36_idx0 + k, "CA") for k in range(GAL3_S3_S6_LEN)], dtype=np.float64)
    rot, mc, tc = structure.kabsch_align(apo_s36_ca, motif["ca_xyz"])
    s36_ca_rmsd = float(np.sqrt(np.mean(np.sum(((apo_s36_ca - mc) @ rot + tc - motif["ca_xyz"]) ** 2, axis=-1))))

    ref_by_pos: dict[int, dict[str, np.ndarray]] = {}
    for pos1, (_r, _c, atoms) in enumerate(motif["residues"], start=1):
        ref_by_pos[pos1] = {an: np.asarray(xyz, dtype=np.float64) for _el, an, xyz in atoms}

    sq_dists: list[float] = []
    for p1 in GAL3_S3_S6_POCKET_1BASED:
        ri = s36_idx0 + p1 - 1
        apo_atoms = {
            str(ch_apo.atom_names[ai]).strip(): (np.asarray(ch_apo.xyz[ai], dtype=np.float64) - mc) @ rot + tc
            for ai in np.nonzero(ch_apo.atom_res == ri)[0]
            if str(ch_apo.elements[ai]).strip().upper() != "H"
        }
        for an, ref_xyz in ref_by_pos[p1].items():
            if an in apo_atoms:
                sq_dists.append(float(np.sum((apo_atoms[an] - ref_xyz) ** 2)))
    if not sq_dists:
        raise RuntimeError(f"{apo_struct_path}: matched 0 pocket heavy atoms against 1KJL")
    pocket_hv_rmsd = float(np.sqrt(np.mean(sq_dists)))
    return {
        "s3_s6_ca_rmsd_A": round(s36_ca_rmsd, 4),
        "pocket_heavy_atom_rmsd_A": round(pocket_hv_rmsd, 4),
        "n_pocket_heavy_atoms": len(sq_dists),
        "s36_start_idx0": s36_idx0,
    }


def _extract_chain_ca_array(ch: structure.ChainAtoms) -> np.ndarray | None:
    """Return ordered `(n_res, 3)` CA array or `None` if any residue lacks CA."""
    if ch.n_res <= 0:
        return None
    pts: list[np.ndarray] = []
    for ri in range(ch.n_res):
        ca = ch._atom_coord(ri, "CA")
        if ca is None:
            return None
        pts.append(np.asarray(ca, dtype=np.float64))
    return np.asarray(pts, dtype=np.float64)


def _compute_designed_ss_frac(ch: structure.ChainAtoms, designed_idx: Sequence[int]) -> float:
    """Compute ordered secondary-structure fraction (`H` run >=5 or `E` run >=3) strictly over `designed_idx`."""
    if not designed_idx or ch.n_res <= 0:
        return 0.0
    n_res = int(ch.n_res)
    n_pts = [ch._atom_coord(i, "N") for i in range(n_res)]
    ca_pts = [ch._atom_coord(i, "CA") for i in range(n_res)]
    c_pts = [ch._atom_coord(i, "C") for i in range(n_res)]
    has_bb = sum(
        1 for i in range(n_res) if n_pts[i] is not None and ca_pts[i] is not None and c_pts[i] is not None
    ) >= max(1, int(0.8 * n_res))

    ss_codes: list[str] = []
    if has_bb:
        for i in range(n_res):
            if n_pts[i] is None or ca_pts[i] is None or c_pts[i] is None:
                ss_codes.append("L")
                continue
            phi = (
                _dihedral_deg(c_pts[i - 1], n_pts[i], ca_pts[i], c_pts[i])
                if i > 0 and c_pts[i - 1] is not None
                else -65.0
            )
            psi = (
                _dihedral_deg(n_pts[i], ca_pts[i], c_pts[i], n_pts[i + 1])
                if i + 1 < n_res and n_pts[i + 1] is not None
                else -40.0
            )
            if -120.0 <= phi <= -25.0 and -80.0 <= psi <= 15.0:
                ss_codes.append("H")
            elif -175.0 <= phi <= -60.0 and (65.0 <= psi <= 180.0 or -180.0 <= psi <= -140.0):
                ss_codes.append("E")
            else:
                ss_codes.append("L")
    else:
        ca_arr = np.asarray([p if p is not None else np.zeros(3) for p in ca_pts], dtype=np.float64)
        for i in range(n_res):
            d2 = float(np.linalg.norm(ca_arr[i + 2] - ca_arr[i])) if i + 2 < n_res else 0.0
            d3 = float(np.linalg.norm(ca_arr[i + 3] - ca_arr[i])) if i + 3 < n_res else 0.0
            if 4.7 <= d2 <= 5.9 and 4.5 <= d3 <= 6.2:
                ss_codes.append("H")
            elif 6.0 <= d2 <= 7.5 and 8.8 <= d3 <= 11.5:
                ss_codes.append("E")
            else:
                ss_codes.append("L")

    des_set = set(int(i) for i in designed_idx if 0 <= int(i) < n_res)
    is_ss = [False] * n_res
    for target_code, min_len in (("H", 5), ("E", 3)):
        run_start: int | None = None
        for i, code in enumerate(ss_codes):
            in_des = i in des_set
            if code == target_code and in_des:
                if run_start is None:
                    run_start = i
            else:
                if run_start is not None and (i - run_start) >= min_len:
                    for k in range(run_start, i):
                        is_ss[k] = True
                run_start = None
        if run_start is not None and (n_res - run_start) >= min_len:
            for k in range(run_start, n_res):
                is_ss[k] = True

    return round(sum(1 for i in des_set if is_ss[i]) / float(len(des_set)), 4)


def _extract_designed_ca_plddts(
    cx_apo: structure.ComplexCoords,
    apo_chain: str,
    designed_idx: Sequence[int],
    conf_apo: Mapping[str, Any] | None,
    fallback_plddt: float,
) -> float:
    """Extract mean CA pLDDT (`0..100`) over `designed_idx` from `atom_plddts` or CIF B-factors."""
    ch_apo = cx_apo.all_chains[apo_chain]
    if not designed_idx:
        return round(float(fallback_plddt), 2)

    atom_pl = list(conf_apo.get("atom_plddts") or []) if conf_apo is not None else []
    total_atoms = sum(len(c.xyz) for c in cx_apo.all_chains.values())
    ca_vals: list[float] = []

    if atom_pl and len(atom_pl) == total_atoms:
        offset = 0
        for cid, ch in cx_apo.all_chains.items():
            if cid == apo_chain:
                break
            offset += len(ch.xyz)
        for ri in designed_idx:
            for ai in np.nonzero(ch_apo.atom_res == int(ri))[0]:
                if str(ch_apo.atom_names[ai]).strip().upper() == "CA":
                    ca_vals.append(float(atom_pl[offset + int(ai)]))
                    break
    elif atom_pl and len(atom_pl) == len(ch_apo.xyz):
        for ri in designed_idx:
            for ai in np.nonzero(ch_apo.atom_res == int(ri))[0]:
                if str(ch_apo.atom_names[ai]).strip().upper() == "CA":
                    ca_vals.append(float(atom_pl[int(ai)]))
                    break
    elif hasattr(ch_apo, "bfactors") and len(ch_apo.bfactors) == len(ch_apo.xyz) and float(np.max(ch_apo.bfactors)) > 0.0:
        for ri in designed_idx:
            for ai in np.nonzero(ch_apo.atom_res == int(ri))[0]:
                if str(ch_apo.atom_names[ai]).strip().upper() == "CA":
                    ca_vals.append(float(ch_apo.bfactors[int(ai)]))
                    break

    if not ca_vals:
        return round(float(fallback_plddt), 2)
    val = float(np.mean(ca_vals))
    if 0.0 < val <= 1.0:
        val *= 100.0
    return round(val, 2)


def evaluate_wave16_stage0_apo(
    *,
    cand_id: str,
    sequence: str,
    apo_cif: Path,
    apo_summary_json: Path | Mapping[str, Any],
    apo_confidences_json: Path | Mapping[str, Any] | None = None,
    homodimer_cif: Path | None = None,
    homodimer_summary_json: Path | Mapping[str, Any] | None = None,
    homodimer_confidences_json: Path | Mapping[str, Any] | None = None,
    rfd4_bb_cif: Path | None = None,
    design_chain: str = "B",
    apo_chain: str = "A",
    frozen_mask: Sequence[int] | None = None,
    recipe_name: str | None = None,
    is_track16c: bool | None = None,
    gal3_mutant: str = "N174A",
    allow_native_prolines: bool = False,
    pdb_1kjl: Path = DEFAULT_1KJL_PDB,
    gates: Mapping[str, float] = WAVE16_STAGE0_GATES,
) -> dict[str, Any]:
    """Enforce Track 16 Stage-0 `apo` pre-organization & designed-on-frozen `scRMSD`/`PAE`/`pLDDT` gates (`W11-65`)."""
    seq = str(sequence).strip().upper()
    s36_idx0 = _find_s36_start_in_seq(seq, gal3_mutant=gal3_mutant)
    if s36_idx0 is None:
        raise ValueError(f"{cand_id}: S3-S6 motif not present in sequence")
    if allow_native_prolines:
        native_pro_1based: tuple[int, ...] = tuple(i + 1 for i, ch in enumerate(seq) if ch == "P")
    else:
        native_pro_1based = (s36_idx0 + GAL3_S3_S6_NATIVE_PRO_1BASED,)
    hyg = check_wave16_sequence_hygiene(
        seq, label=cand_id, native_pro_positions_1based=native_pro_1based
    )

    def _unmeasurable(reason: str) -> dict[str, Any]:
        return {
            "cand_id": cand_id,
            "recipe_name": recipe_name,
            "gal3_mutant": gal3_mutant,
            "sequence": seq,
            "hygiene": hyg,
            "status": "UNMEASURABLE",
            "unmeasurable_reason": reason,
            "stage0_pass": False,
        }

    if not Path(apo_cif).exists():
        return _unmeasurable(f"missing_apo_cif:{apo_cif}")
    cx_apo = structure.load_structure(apo_cif, target_chain=apo_chain, binder_chain=apo_chain, glycan_chain_ids=None)
    ch_apo = cx_apo.all_chains.get(apo_chain)
    if ch_apo is None or ch_apo.n_res == 0:
        return _unmeasurable(f"missing_apo_chain:{apo_chain}")
    ca_apo = _extract_chain_ca_array(ch_apo)
    if ca_apo is None or len(ca_apo) == 0:
        return _unmeasurable(f"missing_apo_ca:{apo_chain}")

    ca_bb: np.ndarray | None = None
    if rfd4_bb_cif is not None:
        bb_path = Path(rfd4_bb_cif)
        if not bb_path.exists():
            return _unmeasurable(f"missing_rfd4_bb_cif:{bb_path}")
        cx_bb = structure.load_structure(bb_path, target_chain="A", binder_chain=design_chain, glycan_chain_ids=None)
        ch_bb = cx_bb.all_chains.get(design_chain)
        if ch_bb is None or ch_bb.n_res == 0:
            return _unmeasurable(f"missing_design_chain:{design_chain}")
        ca_bb = _extract_chain_ca_array(ch_bb)
        if ca_bb is None or len(ca_bb) == 0:
            return _unmeasurable(f"missing_bb_ca:{design_chain}")
        if len(ca_apo) != len(ca_bb):
            return _unmeasurable(f"ca_length_mismatch:apo={len(ca_apo)}!=bb={len(ca_bb)}")

    if frozen_mask is not None:
        frozen_idx = sorted({int(i) for i in frozen_mask if 0 <= int(i) < len(seq)})
    else:
        frozen_idx = infer_wave16_frozen_mask(seq, gal3_mutant=gal3_mutant)
    frozen_set = set(frozen_idx)
    designed_idx = [i for i in range(len(seq)) if i not in frozen_set]

    summ_apo = (
        json.loads(Path(apo_summary_json).read_text(encoding="utf-8"))
        if isinstance(apo_summary_json, (str, Path))
        else dict(apo_summary_json)
    )
    apo_ptm = float(summ_apo.get("ptm") or 0.0)
    conf_apo: dict[str, Any] | None = None
    apo_plddt = float(summ_apo.get("mean_plddt") or 0.0)
    if apo_confidences_json is not None:
        conf_apo = (
            json.loads(Path(apo_confidences_json).read_text(encoding="utf-8"))
            if isinstance(apo_confidences_json, (str, Path))
            else dict(apo_confidences_json)
        )
        if "atom_plddts" in conf_apo and conf_apo["atom_plddts"]:
            apo_plddt = float(np.mean(conf_apo["atom_plddts"]))
    if 0.0 < apo_plddt <= 1.0:
        apo_plddt *= 100.0
    if apo_plddt == 0.0 and hasattr(ch_apo, "bfactors") and len(ch_apo.bfactors) > 0:
        apo_plddt = float(np.mean(ch_apo.bfactors))
        if 0.0 < apo_plddt <= 1.0:
            apo_plddt *= 100.0

    designed_ca_plddt = _extract_designed_ca_plddts(cx_apo, apo_chain, designed_idx, conf_apo, apo_plddt)
    rmsd_rep = compute_pocket_heavy_atom_rmsd_vs_1kjl(apo_cif, gal3_mutant=gal3_mutant, pdb_1kjl=pdb_1kjl, chain_id=apo_chain)

    frozen_ca_rmsd: float | None = None
    designed_internal_scrmsd: float | None = None
    designed_on_frozen_scrmsd: float | None = None
    if ca_bb is not None and len(frozen_idx) >= 3:
        f_idx = [i for i in frozen_idx if i < len(ca_apo)]
        d_idx = [i for i in designed_idx if i < len(ca_apo)]
        rot_f, mc_f, tc_f = structure.kabsch_align(ca_apo[f_idx], ca_bb[f_idx])
        frozen_ca_rmsd = round(
            float(np.sqrt(np.mean(np.sum(((ca_apo[f_idx] - mc_f) @ rot_f + tc_f - ca_bb[f_idx]) ** 2, axis=-1)))),
            4,
        )
        if d_idx:
            des_on_froz = (ca_apo[d_idx] - mc_f) @ rot_f + tc_f
            designed_on_frozen_scrmsd = round(
                float(np.sqrt(np.mean(np.sum((des_on_froz - ca_bb[d_idx]) ** 2, axis=-1)))),
                4,
            )
        if len(d_idx) >= 3:
            rot_d, mc_d, tc_d = structure.kabsch_align(ca_apo[d_idx], ca_bb[d_idx])
            designed_internal_scrmsd = round(
                float(np.sqrt(np.mean(np.sum(((ca_apo[d_idx] - mc_d) @ rot_d + tc_d - ca_bb[d_idx]) ** 2, axis=-1)))),
                4,
            )

    designed_ss_frac = _compute_designed_ss_frac(ch_apo, designed_idx) if designed_idx else 1.0

    pae_des_to_froz: float | None = None
    pae_des_to_froz_ratio: float | None = None
    pae_des_int: float | None = None
    pae_froz_int: float | None = None
    if conf_apo is not None and "pae" in conf_apo and conf_apo["pae"] is not None:
        pae_mat = np.asarray(conf_apo["pae"], dtype=np.float64)
        if "token_chain_ids" in conf_apo and conf_apo["token_chain_ids"]:
            chain_toks = [k for k, c in enumerate(conf_apo["token_chain_ids"]) if str(c) == apo_chain]
        else:
            chain_toks = list(range(min(ch_apo.n_res, pae_mat.shape[0])))
        des_tok = [chain_toks[i] for i in designed_idx if i < len(chain_toks)]
        froz_tok = [chain_toks[i] for i in frozen_idx if i < len(chain_toks)]
        if des_tok:
            pae_des_int = round(float(np.mean(pae_mat[np.ix_(des_tok, des_tok)])), 4)
        if froz_tok:
            pae_froz_int = round(float(np.mean(pae_mat[np.ix_(froz_tok, froz_tok)])), 4)
        if des_tok and froz_tok:
            pae_df = float(np.mean(pae_mat[np.ix_(des_tok, froz_tok)]))
            pae_fd = float(np.mean(pae_mat[np.ix_(froz_tok, des_tok)]))
            pae_des_to_froz = round(0.5 * (pae_df + pae_fd), 4)
            denom = max(1.5, float(pae_froz_int if pae_froz_int is not None else 1.5))
            pae_des_to_froz_ratio = round(pae_des_to_froz / denom, 4)

    hd_iptm = 0.0
    hd_ipsae = 0.0
    hd_checked = False
    if homodimer_summary_json is not None:
        hd_checked = True
        summ_hd = (
            json.loads(Path(homodimer_summary_json).read_text(encoding="utf-8"))
            if isinstance(homodimer_summary_json, (str, Path))
            else dict(homodimer_summary_json)
        )
        cp = summ_hd.get("chain_pair_iptm") or []
        pair_max = float(cp[0][1]) if len(cp) >= 2 and len(cp[0]) >= 2 and cp[0][1] is not None else 0.0
        hd_iptm = max(float(summ_hd.get("iptm") or 0.0), pair_max)
        if homodimer_confidences_json is not None and homodimer_cif is not None:
            conf_hd = (
                json.loads(Path(homodimer_confidences_json).read_text(encoding="utf-8"))
                if isinstance(homodimer_confidences_json, (str, Path))
                else dict(homodimer_confidences_json)
            )
            if "pae" in conf_hd and "token_chain_ids" in conf_hd:
                cx_hd = structure.load_structure(homodimer_cif, target_chain="A", binder_chain="B", glycan_chain_ids=None)
                tok_chains = list(conf_hd["token_chain_ids"])
                tok_coords = scoring.extract_token_coords(cx_hd, tok_chains, protein_chains=["A", "B"])
                hd_ipsae = float(
                    scoring.compute_ipsae_min(
                        np.asarray(conf_hd["pae"], dtype=np.float64),
                        tok_chains,
                        token_coords=tok_coords,
                        pae_cutoff=10.0,
                        dist_cutoff=10.0,
                        target_chain="A",
                        binder_chain="B",
                        glycan_chains=[],
                    )["ipsae_min"]
                )

    is_small = len(seq) < 90
    eff_ptm_min = float(gates["apo_ptm_min_small"] if is_small else gates["apo_ptm_min"])
    eff_plddt_min = float(gates["apo_plddt_min_small"] if is_small else gates["apo_plddt_min"])
    eff_16c = bool(is_track16c) if is_track16c is not None else bool(recipe_name and str(recipe_name).startswith("16c"))
    des_on_froz_max = float(
        gates["designed_on_frozen_scrmsd_max_16c_A"] if eff_16c else gates["designed_on_frozen_scrmsd_max_A"]
    )

    ptm_ok = apo_ptm >= eff_ptm_min
    plddt_ok = apo_plddt >= eff_plddt_min
    designed_plddt_ok = (not designed_idx) or (designed_ca_plddt >= float(gates["designed_ca_plddt_min"]))
    rmsd_ok = rmsd_rep["pocket_heavy_atom_rmsd_A"] <= float(gates["pocket_heavy_rmsd_max_A"])
    frozen_rmsd_ok = (frozen_ca_rmsd is None) or (frozen_ca_rmsd <= float(gates["frozen_ca_rmsd_max_A"]))
    des_int_rmsd_ok = (designed_internal_scrmsd is None) or (
        designed_internal_scrmsd <= float(gates["designed_internal_scrmsd_max_A"])
    )
    des_on_froz_ok = (designed_on_frozen_scrmsd is None) or (designed_on_frozen_scrmsd <= des_on_froz_max)
    ss_ok = (not designed_idx) or (designed_ss_frac >= float(gates["designed_ss_frac_min"]))
    pae_df_ok = (pae_des_to_froz is None) or (pae_des_to_froz <= float(gates["pae_designed_to_frozen_max_A"]))
    pae_ratio_ok = (pae_des_to_froz_ratio is None) or (
        pae_des_to_froz_ratio <= float(gates["pae_designed_to_frozen_ratio_max"])
    )
    pae_int_ok = (pae_des_int is None) or (pae_des_int <= float(gates["pae_designed_internal_max_A"]))
    hd_ok = (not hd_checked) or (
        hd_ipsae < float(gates["homodimer_ipsae_max"]) and hd_iptm < float(gates["homodimer_iptm_max"])
    )

    stage0_pass = bool(
        hyg["hygiene_ok"]
        and ptm_ok
        and plddt_ok
        and designed_plddt_ok
        and rmsd_ok
        and frozen_rmsd_ok
        and des_int_rmsd_ok
        and des_on_froz_ok
        and ss_ok
        and pae_df_ok
        and pae_ratio_ok
        and pae_int_ok
        and hd_ok
    )
    return {
        "cand_id": cand_id,
        "recipe_name": recipe_name,
        "gal3_mutant": gal3_mutant,
        "sequence": seq,
        "seq_len": len(seq),
        "is_small_domain": is_small,
        "is_track16c": eff_16c,
        "allow_native_prolines": bool(allow_native_prolines),
        "frozen_mask": frozen_idx,
        "designed_idx": designed_idx,
        "hygiene": hyg,
        "status": "PASS" if stage0_pass else "FAIL",
        "unmeasurable_reason": None,
        "apo_ptm": round(apo_ptm, 4),
        "apo_plddt": round(apo_plddt, 2),
        "designed_ca_plddt_mean": designed_ca_plddt,
        "ptm_min_applied": eff_ptm_min,
        "plddt_min_applied": eff_plddt_min,
        **rmsd_rep,
        "frozen_ca_rmsd_A": frozen_ca_rmsd,
        "designed_internal_scrmsd_A": designed_internal_scrmsd,
        "designed_on_frozen_scrmsd_A": designed_on_frozen_scrmsd,
        "designed_on_frozen_max_A": des_on_froz_max,
        "designed_ss_frac": designed_ss_frac,
        "pae_designed_to_frozen_mean": pae_des_to_froz,
        "pae_designed_to_frozen_ratio": pae_des_to_froz_ratio,
        "pae_designed_internal_mean": pae_des_int,
        "pae_frozen_internal_mean": pae_froz_int,
        "homodimer_checked": hd_checked,
        "homodimer_iptm": round(hd_iptm, 4),
        "homodimer_ipsae": round(hd_ipsae, 4),
        "ptm_ok": ptm_ok,
        "plddt_ok": plddt_ok,
        "designed_plddt_ok": designed_plddt_ok,
        "rmsd_ok": rmsd_ok,
        "frozen_rmsd_ok": frozen_rmsd_ok,
        "designed_internal_scrmsd_ok": des_int_rmsd_ok,
        "designed_on_frozen_scrmsd_ok": des_on_froz_ok,
        "designed_ss_ok": ss_ok,
        "pae_df_ok": pae_df_ok,
        "pae_ratio_ok": pae_ratio_ok,
        "pae_int_ok": pae_int_ok,
        "homodimer_ok": hd_ok,
        "stage0_pass": stage0_pass,
    }


def select_top_intact_af3_sample(
    pred_dir: Path,
    *,
    af3_json: Path | Mapping[str, Any] | None = None,
    max_bond_len_A: float = 2.2,
) -> dict[str, Any] | None:
    """Inspect AF3 `sample-0..4` by descending `ranking_score` and return the top covalently-intact sample (`W11-58`)."""
    pdir = Path(pred_dir)
    if not pdir.is_dir():
        return None

    sample_dirs: list[Path] = []
    for sub in sorted(pdir.rglob("*sample-*")):
        if sub.is_dir():
            sample_dirs.append(sub)
    if not sample_dirs:
        sample_dirs = [pdir]

    inspected: list[dict[str, Any]] = []
    for sdir in sample_dirs:
        files = w14b.find_af3_sample_files(sdir)
        if files is None:
            m_cif = sdir / "model.cif"
            s_json = sdir / "summary_confidences.json"
            c_json = sdir / "confidences.json"
            if m_cif.exists() and s_json.exists():
                files = {"cif": m_cif, "summary": s_json}
                if c_json.exists():
                    files["confidences"] = c_json
        if files is None:
            continue
        summ = json.loads(files["summary"].read_text(encoding="utf-8"))
        rank_score = float(summ.get("ranking_score") or 0.0)
        cx = structure.load_structure(files["cif"], target_chain="A", binder_chain="B", glycan_chain_ids=None)
        cov = w14b.check_covalent_glycan_bonds(
            cx,
            af3_json=af3_json,
            struct_path=files["cif"],
            max_bond_A=float(max_bond_len_A),
        )
        n_broken = int(cov.get("n_broken_glycan_bonds", 0))
        inspected.append(
            {
                "cif": files["cif"],
                "summary": files["summary"],
                "confidences": files.get("confidences"),
                "sample_dir": sdir,
                "sample_name": sdir.name,
                "ranking_score": rank_score,
                "n_broken_glycan_bonds": n_broken,
                "covalent_check": cov,
            }
        )

    if not inspected:
        return None
    inspected.sort(key=lambda r: (-float(r["ranking_score"]), str(r["sample_name"])))
    intact = [r for r in inspected if r["n_broken_glycan_bonds"] == 0]
    if not intact:
        return None
    top = dict(intact[0])
    top["n_samples_inspected"] = len(inspected)
    top["n_samples_intact"] = len(intact)
    return top


def _compute_gal_o4_hbond_geometry(
    cx: structure.ComplexCoords,
    gal_arm_chains: Mapping[str, str | None],
    binder_chains: Sequence[str],
    *,
    max_dist_A: float = 3.2,
    min_angle_deg: float = 95.0,
) -> dict[str, Any]:
    """Check Gal `C4-O4...donor/acceptor` heavy-atom distance (`<= 3.2 A`) and angle (`>= 95 deg`)."""
    b_polar: list[np.ndarray] = []
    for bcid in binder_chains:
        bch = cx.all_chains.get(bcid)
        if bch is None or len(bch.xyz) == 0:
            continue
        for idx, el in enumerate(bch.elements):
            if str(el).strip().upper() in ("N", "O"):
                b_polar.append(np.asarray(bch.xyz[idx], dtype=np.float64))
    b_pts = np.asarray(b_polar, dtype=np.float64) if b_polar else np.zeros((0, 3), dtype=np.float64)

    per_arm: dict[str, dict[str, Any]] = {}
    any_ok = False
    for arm, gcid in gal_arm_chains.items():
        if not gcid or gcid not in cx.all_chains or len(b_pts) == 0:
            per_arm[arm] = {"o4_min_dist_A": 99.9, "o4_angle_deg": 0.0, "o4_hbond_ok": False}
            continue
        gch = cx.all_chains[gcid]
        o4 = gch._atom_coord(0, "O4")
        c4 = gch._atom_coord(0, "C4")
        if o4 is None or c4 is None:
            per_arm[arm] = {"o4_min_dist_A": 99.9, "o4_angle_deg": 0.0, "o4_hbond_ok": False}
            continue
        dists = np.linalg.norm(b_pts - o4[None, :], axis=-1)
        order = np.argsort(dists)
        best_dist = float(dists[order[0]])
        best_ang = 0.0
        arm_ok = False
        v_o4_c4 = c4 - o4
        n_c4 = float(np.linalg.norm(v_o4_c4))
        for idx in order:
            d = float(dists[idx])
            if d > float(max_dist_A):
                break
            v_o4_d = b_pts[idx] - o4
            n_d = float(np.linalg.norm(v_o4_d))
            if n_c4 > 1e-6 and n_d > 1e-6:
                cos_a = float(np.clip(np.dot(v_o4_c4, v_o4_d) / (n_c4 * n_d), -1.0, 1.0))
                ang = float(np.degrees(np.arccos(cos_a)))
                if ang > best_ang:
                    best_ang = ang
                if ang >= float(min_angle_deg):
                    arm_ok = True
                    any_ok = True
        per_arm[arm] = {
            "o4_min_dist_A": round(best_dist, 3),
            "o4_angle_deg": round(best_ang, 2),
            "o4_hbond_ok": arm_ok,
        }
    return {"per_arm": per_arm, "o4_hbond_ok": any_ok}


def score_wave16_complex_state(
    *,
    state_name: str,
    pred_dir: Path | None = None,
    struct_path: Path | None = None,
    summary_json: Path | Mapping[str, Any] | None = None,
    confidences_json: Path | Mapping[str, Any] | None = None,
    af3_json: Path | Mapping[str, Any] | None = None,
    binder_chains: Sequence[str] = ("B", "C", "D"),
    target_chain: str = "A",
    requires_sushi4_lock: bool = False,
    full_bare_map: structure.FullBareStericMap | None = None,
    max_bond_len_A: float = 2.2,
    gates: Mapping[str, float] = WAVE16_COMPLEX_GATES,
) -> dict[str, Any]:
    """Score one Wave 16 Stage-5 complex state using `select_top_intact_af3_sample`, `cs5`, and `WAVE16_COMPLEX_GATES`."""
    selected_sample: dict[str, Any] | None = None
    if pred_dir is not None:
        selected_sample = select_top_intact_af3_sample(
            pred_dir, af3_json=af3_json, max_bond_len_A=max_bond_len_A
        )
        if selected_sample is None:
            return {
                "state_name": state_name,
                "status": "BROKEN_GLYCAN_BONDS",
                "intact": False,
                "n_broken_glycan_bonds": -1,
                "state_pass": False,
            }
        struct_path = selected_sample["cif"]
        summary_json = selected_sample["summary"]
        confidences_json = selected_sample.get("confidences")

    if struct_path is None or summary_json is None:
        raise ValueError("score_wave16_complex_state requires pred_dir or (struct_path + summary_json)")

    res = cs5.score_5state_af3_result(
        Path(struct_path),
        summary_json,
        confidences_json=confidences_json,
        af3_json=af3_json,
        binder_chains=binder_chains,
        target_chain=target_chain,
        full_bare_map=full_bare_map,
    )
    cx = structure.load_structure(
        Path(struct_path), target_chain=target_chain, binder_chain=binder_chains[0], glycan_chain_ids=None
    )
    o4_geom = _compute_gal_o4_hbond_geometry(
        cx,
        res["glycan_role_resolution"]["gal_arm_chains"],
        binder_chains,
        max_dist_A=float(gates["o4_hbond_max_dist_A"]),
        min_angle_deg=float(gates["o4_hbond_min_angle_deg"]),
    )

    n_broken = int(res.get("n_broken_glycan_bonds", 0))
    core_fuc_c45 = int(res.get("core_fuc_c45", 0))
    core_cf_c45 = int(
        res["core_cf_c45"]
        if res.get("core_cf_c45") is not None
        else (res["stem_core_c45"] if res.get("stem_core_c45") is not None else 0)
    )
    n_gals_engaged = int(res.get("n_gals_engaged_c45", 0))
    ch_pi = int(
        res["ch_pi_trp_tyr_gal"]
        if res.get("ch_pi_trp_tyr_gal") is not None
        else (res["n_gals_chpi_43A"] if res.get("n_gals_chpi_43A") is not None else 0)
    )
    s4_pol = float(res.get("sushi4_polar_bsa_A2", 0.0))
    s4_hyd = float(res.get("sushi4_hyd_bsa_A2", 0.0))
    prot_iptm = float(
        res["binder_target_iptm"]
        if res.get("binder_target_iptm") is not None
        else res.get("binder_target_prot_iptm", 0.0)
    )
    gal_o34_dists = res.get("gal_o34_min_dist_A") or {}
    present_o34_dists = [
        float(v)
        for v in (gal_o34_dists.values() if isinstance(gal_o34_dists, Mapping) else ())
        if v is not None and float(v) < 90.0
    ]
    min_gal_o34_dist_A = round(min(present_o34_dists), 3) if present_o34_dists else 99.9
    gal_o34_steric_close_contact_diag = bool(min_gal_o34_dist_A < 1.8)

    if state_name == "n624_bare":
        state_pass = (prot_iptm <= float(gates["n624_bare_pair_iptm_max"])) and (n_broken == 0)
    elif state_name == "pos_n624_a3g3f":
        s4_ok = (
            (float(gates["sushi4_polar_bsa_min_A2"]) <= s4_pol <= float(gates["sushi4_polar_bsa_max_A2"]))
            and (s4_hyd <= float(gates["sushi4_hyd_bsa_max_A2"]))
        ) if requires_sushi4_lock else True
        fb_clash_3a = int(res.get("full_bare_clash_3A", 0))
        state_pass = bool(
            n_broken == 0
            and n_gals_engaged == 3
            and ch_pi >= 3
            and o4_geom["o4_hbond_ok"]
            and core_fuc_c45 == 0
            and core_cf_c45 <= int(gates["core_cf_c45_max"])
            and fb_clash_3a == 0
            and s4_ok
        )
    else:
        state_pass = bool(
            n_broken == 0
            and core_fuc_c45 == 0
            and core_cf_c45 <= int(gates["core_cf_c45_max"])
        )

    # Never report ungated intra-site delta without explicit `_DIAGNOSTIC_DO_NOT_GATE` suffix
    out: dict[str, Any] = {
        **res,
        "state_name": state_name,
        "selected_sample": selected_sample["sample_name"] if selected_sample else Path(struct_path).stem,
        "ranking_score": selected_sample["ranking_score"] if selected_sample else None,
        "ch_pi_trp_tyr_gal": ch_pi,
        "core_cf_c45": core_cf_c45,
        "binder_target_iptm": prot_iptm,
        "min_gal_o34_dist_A": min_gal_o34_dist_A,
        "gal_o34_steric_close_contact_DIAGNOSTIC": gal_o34_steric_close_contact_diag,
        "o4_hbond_geometry": o4_geom,
        "o4_hbond_ok": o4_geom["o4_hbond_ok"],
        "requires_sushi4_lock": bool(requires_sushi4_lock),
        "intact": (n_broken == 0),
        "state_pass": state_pass,
        "status": "PASS" if state_pass else "FAIL",
    }
    if "per_gal_iptm" in out:
        out["per_gal_iptm_DIAGNOSTIC_DO_NOT_GATE"] = out["per_gal_iptm"]
    return out


def evaluate_wave16_complex_panel(
    state_scores: Mapping[str, Mapping[str, Any]],
    *,
    requires_sushi4_lock: bool = False,
) -> dict[str, Any]:
    """Summarize multi-state Wave 16 complex results, renaming `delta_intra`/`intra_comp_iptms` as `_DIAGNOSTIC_DO_NOT_GATE`."""
    pos = state_scores.get("pos_n624_a3g3f", {})
    pos_pg = {arm: float((pos.get("per_gal_iptm") or {}).get(arm, 0.0)) for arm in ("L", "M", "N")}
    pos_gal_mean = float(np.mean([pos_pg["L"], pos_pg["M"], pos_pg["N"]]))
    comp_keys = ("n624_a3g0f", "n624_a3g1f", "n624_a4g2f_iso1")
    intra_comp_diag: dict[str, float] = {}
    for k in comp_keys:
        st = state_scores.get(k, {})
        pg = st.get("per_gal_iptm") or {}
        vals = [float(pg.get(a, 0.0)) for a in ("L", "M", "N")]
        intra_comp_diag[k] = round(
            max(
                max(vals) if vals else 0.0,
                float(st.get("stem_glycan_iptm_max", 0.0)),
                float(st.get("core_fuc_iptm", 0.0)),
            ),
            4,
        )
    max_intra = max(intra_comp_diag.values()) if intra_comp_diag else 0.0
    delta_intra_diag = round(pos_gal_mean - max_intra, 4)

    pos_ok = bool(pos.get("state_pass", False))
    bare_ok = (not requires_sushi4_lock) or ("n624_bare" not in state_scores) or bool(
        state_scores["n624_bare"].get("state_pass", False)
    )
    all_intact = all(bool(st.get("intact", False)) for st in state_scores.values())
    all_fuc_ok = all(
        int(st.get("core_fuc_c45", 0)) == 0
        and int(st.get("core_cf_c45", st.get("stem_core_c45", 0))) <= int(WAVE16_COMPLEX_GATES["core_cf_c45_max"])
        for st in state_scores.values()
    )

    return {
        "pos_pass": pos_ok,
        "bare_pass": bare_ok,
        "all_intact": all_intact,
        "all_core_fuc_ok": all_fuc_ok,
        "panel_pass": bool(pos_ok and bare_ok and all_intact and all_fuc_ok),
        "pos_n624_gal_iptm_mean_DIAGNOSTIC_DO_NOT_GATE": round(pos_gal_mean, 4),
        "intra_comp_iptms_DIAGNOSTIC_DO_NOT_GATE": intra_comp_diag,
        "delta_intra_DIAGNOSTIC_DO_NOT_GATE": delta_intra_diag,
    }


# ---------------------------------------------------------------------------
# CC-Tri-ABC Trimerization & Masked-Interface Local AF3H Polisher Config
# ---------------------------------------------------------------------------
def assemble_wave16_cctri_abc(
    *,
    cand_id: str,
    track: str,
    subunit1_seq: str,
    arm_seq: str | None = None,
    gal3_mutant: str = "N174A",
    hinge_seq: str = w15.CC_TRI_ABC_HINGE,
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
    msa_json_099: Path | None = DEFAULT_099_MSA_JSON,
) -> dict[str, Any]:
    """Assemble Stage-0 passing Track 16-A/B/C monomer/polymer onto orthogonal `CC-Tri-ABC` (`B, C, D`)."""
    seq1 = str(subunit1_seq).strip().upper()
    seq_arm = str(arm_seq or subunit1_seq).strip().upper()
    hyg_h = check_wave16_sequence_hygiene(hinge_seq, label=f"{cand_id}_hinge")
    if not hyg_h["hygiene_ok"]:
        raise ValueError(f"{cand_id} hinge violated 0/0/0 hygiene: {hyg_h}")

    def _build_subunit(sub_seq: str, stalk_seq: str, tag: str) -> tuple[str, str, dict[str, Any]]:
        s36_idx0 = _find_s36_start_in_seq(sub_seq, gal3_mutant=gal3_mutant)
        if s36_idx0 is None:
            raise ValueError(f"{cand_id}_{tag}: S3-S6 ({gal3_mutant}) missing")
        nat_pro = [s36_idx0 + GAL3_S3_S6_NATIVE_PRO_1BASED]
        full_s = sub_seq + str(hinge_seq) + str(stalk_seq)
        hyg = check_wave16_sequence_hygiene(full_s, label=f"{cand_id}_{tag}", native_pro_positions_1based=nat_pro)
        if not hyg["hygiene_ok"]:
            raise ValueError(f"{cand_id}_{tag} violated hygiene: {hyg}")
        lock_pos = sub_seq.find(w15.ANCHOR_099_WT_SEQ[:15])
        msa = _build_s36_block_diagonal_msa(
            full_seq=full_s,
            s36_start_idx0=s36_idx0,
            gal3_mutant=gal3_mutant,
            gal3_msa_json=gal3_msa_json,
            lock_099_start_idx0=(lock_pos if lock_pos >= 0 else None),
            lock_099_len=(79 if lock_pos >= 0 else 0),
            msa_json_099=msa_json_099,
        )
        return full_s, msa, hyg

    sb, mb, hb = _build_subunit(seq1, w15.CC_TRI_ABC_SEQS["A"], "chainB")
    sc, mc, hc = _build_subunit(seq_arm, w15.CC_TRI_ABC_SEQS["B"], "chainC")
    sd, md, hd = _build_subunit(seq_arm, w15.CC_TRI_ABC_SEQS["C"], "chainD")

    return {
        "cand_id": cand_id,
        "track": track,
        "topology": "cc_tri_abc",
        "gal3_mutant": gal3_mutant,
        "hinge_seq": str(hinge_seq),
        "single_chain": False,
        "length": len(sb) + len(sc) + len(sd),
        "chain_lengths": {"B": len(sb), "C": len(sc), "D": len(sd)},
        "hygiene": {
            "n_cys": int(hb["n_cys"] + hc["n_cys"] + hd["n_cys"]),
            "n_pro_de_novo": int(hb["n_pro_de_novo"] + hc["n_pro_de_novo"] + hd["n_pro_de_novo"]),
            "n_sequons": int(hb["n_sequons"] + hc["n_sequons"] + hd["n_sequons"]),
            "hygiene_ok": bool(hb["hygiene_ok"] and hc["hygiene_ok"] and hd["hygiene_ok"]),
        },
        "binder_chains": [
            {"chain_id": "B", "sequence": sb, "unpairedMsa": mb, "pairedMsa": "", "templates": []},
            {"chain_id": "C", "sequence": sc, "unpairedMsa": mc, "pairedMsa": "", "templates": []},
            {"chain_id": "D", "sequence": sd, "unpairedMsa": md, "pairedMsa": "", "templates": []},
        ],
    }


def build_wave16_masked_af3h_polisher_config(
    *,
    job: str,
    polymer_seq: str,
    gal3_mutant: str = "N174A",
    docked_complex_cif: Path | None = None,
    binder_chain: str = "B",
    target_chain: str = "A",
    sushi4_interface_cutoff_A: float = 5.5,
    extra_fixed_positions_1based: Sequence[int] = (),
    base_config: Path = DEFAULT_BASE_AF3H_CONFIG,
    sushi4_fasta: Path = DEFAULT_SUSHI4_FASTA,
    sushi4_msa_json: Path = DEFAULT_SUSHI4_MSA_JSON,
    full_bare_cif: Path | None = None,
    seed: int = 20261630,
) -> dict[str, Any]:
    """Build optional masked-interface local `AF3H` polisher config freezing `S3-S6` + `Sushi 4` interface (`fixed_positions` / `mask_exclude`) while optimizing ONLY polymer surface."""
    seq = str(polymer_seq).strip().upper()
    s36_idx0 = _find_s36_start_in_seq(seq, gal3_mutant=gal3_mutant)
    if s36_idx0 is None:
        raise ValueError(f"{job}: S3-S6 ({gal3_mutant}) missing from polymer_seq")
    s36_fixed_1based = list(range(s36_idx0 + 1, s36_idx0 + GAL3_S3_S6_LEN + 1))

    s4_iface_1based: list[int] = []
    if docked_complex_cif is not None and docked_complex_cif.exists():
        cx = structure.load_structure(docked_complex_cif, target_chain=target_chain, binder_chain=binder_chain, glycan_chain_ids=None)
        t_ch = cx.all_chains.get(target_chain)
        b_ch = cx.all_chains.get(binder_chain)
        if t_ch is not None and b_ch is not None and b_ch.n_res == len(seq):
            t_rids = np.asarray(t_ch.resids, dtype=int)
            lo = 549 if int(t_rids.min()) >= 400 else 1
            hi = lo + 83
            s4_mask = np.isin(t_ch.atom_res, np.flatnonzero((t_rids >= lo) & (t_rids <= hi)))
            s4_xyz = t_ch.xyz[s4_mask]
            for ri in range(b_ch.n_res):
                pts = b_ch.xyz[b_ch.atom_res == ri]
                if len(pts) > 0 and float(np.linalg.norm(pts[:, None, :] - s4_xyz[None, :, :], axis=-1).min()) <= float(sushi4_interface_cutoff_A):
                    s4_iface_1based.append(ri + 1)

    fixed_positions = sorted(set(s36_fixed_1based) | set(s4_iface_1based) | {int(p) for p in extra_fixed_positions_1based})
    if any(p < 1 or p > len(seq) for p in fixed_positions):
        raise ValueError(f"{job}: fixed_positions out of range 1..{len(seq)}: {fixed_positions}")
    mutable_candidates = [p for p in range(1, len(seq) + 1) if p not in set(fixed_positions)]
    if not mutable_candidates:
        raise ValueError(f"{job}: zero mutable polymer positions left after freezing {len(fixed_positions)} positions")

    # Enforce hygiene on non-native positions (allowing ONLY native S3-S6 trans-Pro161)
    nat_pro = s36_idx0 + GAL3_S3_S6_NATIVE_PRO_1BASED
    check_wave16_sequence_hygiene(seq, label=f"w16_polish_{job}", native_pro_positions_1based=(nat_pro,))

    fb_cif = w14.resolve_full_bare_cif(full_bare_cif)
    cfg = dict(load_config(base_config))
    cfg.update(
        {
            "job": job,
            "name": f"w16_16c_polish_{job}",
            "seed": int(seed),
            "binder_seq": seq,
            "binder_length": len(seq),
            "target_fasta": str(sushi4_fasta),
            "target_msa_json": str(sushi4_msa_json),
            "target_crop_range": [549, 726],
            "target_n_pos": 51,
            "target_n624_1based": 51,
            "sushi4_res_range": [1, 66],
            "glycoform": "A3G3F",
            "include_bare": True,
            "include_apo": True,
            "lazy_bare_interval": 3,
            "lazy_apo_interval": 3,
            # Strictly freeze binding-pocket & Sushi 4 interface residues while optimizing ONLY polymer surface!
            "mask_mode": "surface",
            "surface_cutoff": 0.25,
            "mask_exclude": fixed_positions,
            "p_nonint": 0.0,
            "mask_refresh_interval": 10,
            "exclude_aa": "CP",
            "forbid_sequon": True,
            "allow_init_forbidden": False,
            # Keep local surface refinement gentle & preserve existing docked pose
            "T_init": 0.06,
            "T_final": 0.02,
            "t_min": 0.02,
            "min_steps": 30,
            "plateau_patience": 25,
            "max_steps": 120,
            "solubility_log": True,
            "w_apo_solubility": 0.25,
            "apo_ptm_target": 0.75,
            "apo_plddt_target": 0.85,
            "apo_holo_rmsd_max": 1.2,
            "full_bare_steric_cif": str(fb_cif),
            "full_bare_s4_range": [549, 614],
            "full_bare_exclude_ranges": [[549, 726]],
            "full_bare_pred_s4_range": [1, 66],
            "buckets": list(af3w.DEFAULT_AF3_BUCKETS),
        }
    )
    unknown = set(cfg) - set(AF3H_DEFAULTS)
    if unknown:
        raise KeyError(f"Wave 16 AF3H polisher config has unknown DEFAULTS keys: {sorted(unknown)}")
    structure.assert_target_cut_scar_clean(cfg)
    return {
        "af3h_config": cfg,
        "fixed_positions": fixed_positions,
        "s36_fixed_positions": s36_fixed_1based,
        "sushi4_interface_fixed_positions": sorted(set(s4_iface_1based)),
        "mutable_surface_candidate_positions": mutable_candidates,
    }


# ---------------------------------------------------------------------------
# CLI & Dry-Check Entrypoint
# ---------------------------------------------------------------------------
def run_dry_check(args: argparse.Namespace) -> dict[str, Any]:
    """Emit all Wave 16 RFD4-Proteina inputs + optionally validate with AtomWorks/check_annotated_cif.py on `work` CPU."""
    mf = prepare_all_wave16_rfd4_inputs(
        out_dir=args.out_dir,
        pdb_1kjl=args.pdb_1kjl,
        seed104_cif=args.seed104_cif,
        cif_099=args.cif_099,
        cif_15d2=args.cif_15d2,
        rescued_15b2_cif=args.rescued_15b2_cif,
    )
    recipes = mf["recipes"]
    plan = {
        rid: {
            "track": rec["track"],
            "cmd": build_wave16_rfd4_generate_cmd(
                spec_yaml=Path(rec["spec_yaml"]),
                out_dir=args.out_dir / "rfd4_runs" / rid,
                run_name=f"w16_{rid}",
                n_designs=int(args.n_designs),
                batch_size=int(args.batch_size),
                seed=int(args.seed) + i * 100,
                rfd4_gen=args.rfd4_gen,
                gpu_lock_path=args.gpu_lock_path,
            ),
        }
        for i, (rid, rec) in enumerate(recipes.items())
    }
    validator_reports: dict[str, Any] = {}
    if args.author_rfd4_cifs:
        validator_reports = author_and_validate_wave16_rfd4_cifs(
            recipes,
            rfd4_py=args.rfd4_py,
            rfd4_dir=args.rfd4_dir,
            rfd4_data=args.rfd4_data,
            check_script=args.check_script,
            inspect_script=args.inspect_script,
            verify_dataloader=not bool(args.skip_dataloader_check),
        )
        # Stage validated annotated CIFs cleanly under rfd4_inputs_check/ as well
        chk_dir = args.out_dir / "rfd4_inputs_check"
        chk_dir.mkdir(parents=True, exist_ok=True)
        for rid, rec in recipes.items():
            ann_p = Path(rec["annotated_cif"])
            if ann_p.exists():
                shutil.copy2(ann_p, chk_dir / ann_p.name)
            spec_p = Path(rec["spec_yaml"])
            if spec_p.exists():
                shutil.copy2(spec_p, chk_dir / spec_p.name)

    report = {
        "status": "WAVE16_RFD4_INPUTS_VALIDATED" if args.author_rfd4_cifs else "WAVE16_DRY_CHECK_PASS",
        "timestamp_utc": _utc_now(),
        "out_dir": str(args.out_dir),
        "rfd3_banned": True,
        "blank_start_af3h_banned": True,
        "n_recipes": len(recipes),
        "recipe_ids": sorted(recipes.keys()),
        "rfd4_plan_preview": plan,
        "validator_reports": validator_reports,
    }
    if args.author_rfd4_cifs:
        (args.out_dir / "wave16_author_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 16 Chemistry-Seeded De Novo + Fixed-Motif Polymer Pipeline (RFD4-Proteina v0.0.3 ONLY).")
    ap.add_argument("--dry-check", action="store_true")
    ap.add_argument("--author-rfd4-cifs", action="store_true", help="Run AtomWorks authoring + check_annotated_cif.py + inspect_cif.py + RFD4 dataloader smoke on work CPU.")
    ap.add_argument("--run-end-to-end", action="store_true", help="Execute 5-stage .done_<stage> pipeline via wave16_overnight_runner.")
    ap.add_argument("--dry-run-mode", action="store_true", help="Dry-run preset for --run-end-to-end (N_bb=8, top_bb=2, n_mpnn_seq=2, max_stage0=36, stop_after=stage0).")
    ap.add_argument("--stop-after", type=str, choices=("stage0", "hd", "complex"), default=None)
    ap.add_argument("--recipes", type=str, default=",".join(DEFAULT_OVERNIGHT_RECIPES))
    ap.add_argument("--top-bb-per-recipe", type=int, default=16)
    ap.add_argument("--n-mpnn-seq", type=int, default=8)
    ap.add_argument("--max-stage0", type=int, default=None)
    ap.add_argument("--skip-dataloader-check", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_LOCAL_RUN_DIR)
    ap.add_argument("--pdb-1kjl", type=Path, default=None)
    ap.add_argument("--seed104-cif", type=Path, default=None)
    ap.add_argument("--cif-099", type=Path, default=None)
    ap.add_argument("--cif-15d2", type=Path, default=None)
    ap.add_argument("--rescued-15b2-cif", type=Path, default=None)
    ap.add_argument("--rfd4-dir", type=Path, default=DEFAULT_RFD4_DIR)
    ap.add_argument("--rfd4-py", type=Path, default=DEFAULT_RFD4_PY)
    ap.add_argument("--rfd4-gen", type=Path, default=DEFAULT_RFD4_GEN)
    ap.add_argument("--rfd4-data", type=Path, default=DEFAULT_RFD4_DATA)
    ap.add_argument("--check-script", type=Path, default=DEFAULT_CHECK_SCRIPT)
    ap.add_argument("--inspect-script", type=Path, default=DEFAULT_INSPECT_SCRIPT)
    ap.add_argument("--gpu-lock-path", type=Path, default=DEFAULT_GPU_LOCK_PATH)
    ap.add_argument("--n-designs", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261601)
    args = ap.parse_args()

    if args.run_end_to_end:
        import wave16_overnight_runner as w16_runner  # noqa: E402

        n_bb = 8 if args.dry_run_mode else int(args.n_designs)
        top_bb = 2 if args.dry_run_mode else int(args.top_bb_per_recipe)
        n_mpnn = 2 if args.dry_run_mode else int(args.n_mpnn_seq)
        max_s0 = 36 if args.dry_run_mode else args.max_stage0
        stop_after = "stage0" if args.dry_run_mode else args.stop_after
        rec_list = [r.strip() for r in str(args.recipes).split(",") if r.strip()]
        rep = w16_runner.run_wave16_overnight(
            out_dir=args.out_dir,
            recipes_filter=rec_list,
            n_bb_per_recipe=n_bb,
            batch_size=int(args.batch_size),
            top_bb_per_recipe=top_bb,
            n_mpnn_seq=n_mpnn,
            max_stage0=max_s0,
            stop_after=stop_after,
            seed=int(args.seed),
            pdb_1kjl=args.pdb_1kjl,
            seed104_cif=args.seed104_cif,
            cif_099=args.cif_099,
            cif_15d2=args.cif_15d2,
            rfd4_dir=args.rfd4_dir,
            rfd4_py=args.rfd4_py,
            rfd4_gen=args.rfd4_gen,
            rfd4_data=args.rfd4_data,
            check_script=args.check_script,
            inspect_script=args.inspect_script,
            gpu_lock_path=args.gpu_lock_path,
        )
        print(json.dumps(rep, indent=2))
        return 0

    if args.dry_check or args.author_rfd4_cifs:
        rep = run_dry_check(args)
        print(json.dumps(rep, indent=2))
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
