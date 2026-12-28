#!/usr/bin/env python3
"""Wave 14C Real RFD3 + LigandMPNN + W11-53 Stage-0 Apo Gate Pipeline (Tracks C-Real & A-Real).

Replaces all toy/recycled Wave 14B Track A & Track C strings with verified generative design:

  - Track C-Real (`120-160 aa` *De Novo* 3-Gal Triad Cradles):
      * Inputs: open `gg` and `gt` MD medoids (`L, M, N` + `I, J, K` + `C..H` + `Sushi 4-5` + intact
        `CTLD/Sushi 3` `410..548` steric context -> continuous `A410-726` with all 7 disulfides closed).
      * `RFD3` (`rc-foundry 0.2.0`, `dialect=2`) with hotspots STRICTLY on `Gal-L`, `Gal-M`, `Gal-N`
        (`0` hotspots on `C..F` core-Fuc stem!) -> `24` backbones (`12` gg + `12` gt).
      * `LigandMPNN --omit_AA CP` -> `48` seqs -> filter `0/0/0`, `STGE < 35%`, `HYD_core >= 25%`,
        `>= 2` `W/Y` near `L/M/N`, top `24` -> Stage 0 `W11-53` `apo` AF3 gate (`pTM >= 0.80, pLDDT >= 82`).

  - Track A-Real (`RFD3` S-Face Loop Remodeling of `Gal-3_M` onto `Gal-L`):
      * Inputs: canonical `1KJL` `Gal-3 C173S` (`113..250`, `138 aa`) docked on `Gal-M` (`20/20`
        `full994`-clear) + `A410-726` + `C..N` glycans.
      * `RFD3` fixes `1KJL` core + all `9` `Gal-M` pocket residues and remodels ONLY S-face `Gal-L`-adjacent
        loops (`175..180` -> `18-31 aa` or `153..156` -> `16-28 aa`; `2-8 A` from `Gal-L`, NEVER F-face/C-term)
        with hotspots on `L1` -> `24` backbones -> `LigandMPNN --omit_AA CP` (freezing `1KJL` core &
        `Gal-M` pocket!) -> W10-05 chimeric MSA -> Stage 0 `W11-53` `apo` AF3 gate (`pTM >= 0.80, pLDDT >= 82`).
"""
from __future__ import annotations

import argparse
import dataclasses
import fcntl
import gzip
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

_THIS_FILE = Path(__file__).resolve()
SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else SCRIPTS_DIR
BUNDLED_HALL_DIR = SCRIPTS_DIR / "hallucination"
HALL_DIR = (
    BUNDLED_HALL_DIR
    if (BUNDLED_HALL_DIR / "af3_hall").is_dir()
    else (REPO_ROOT / "scripts" / "hallucination")
)
DESIGN_DIR = REPO_ROOT / "scripts" / "design"
for _p in (str(BUNDLED_HALL_DIR), str(HALL_DIR), str(SCRIPTS_DIR), str(DESIGN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import predictor, proposals, scoring, solubility, structure  # noqa: E402
from af3_hall.scoring import AA3_TO_1  # noqa: E402
import run_wave14b_5state_counterscreen as cs5  # noqa: E402
import run_wave14b_trivalent_designs as w14b  # noqa: E402
import wave14_gal_triad_geometry as w14  # noqa: E402

# ---------------------------------------------------------------------------
# Constants, Paths & Biophysical Gates
# ---------------------------------------------------------------------------
DEFAULT_RUN_DIR = Path("<DATA_ROOT>/pd/runs/wave14c_rfd3_real_designs")
DEFAULT_DRY_OUT_DIR = REPO_ROOT / "glyco_binders" / "runs" / "wave14c_rfd3_dry_check"
DEFAULT_GPU_LOCK_PATH = Path("<DATA_ROOT>/tmp/wave12_gpu.lock")

RFD3_CTLD_RANGE: tuple[int, int] = (410, 544)   # CTLD/Sushi3 trimmed before 545..548 mobile linker
RFD3_S45_RANGE: tuple[int, int] = (549, 726)    # Sushi 4-5 (8x SER) from MD medoid
RFD3_CONTEXT_N_RES: int = (RFD3_CTLD_RANGE[1] - RFD3_CTLD_RANGE[0] + 1) + (
    RFD3_S45_RANGE[1] - RFD3_S45_RANGE[0] + 1
)  # 313 aa (zero <1.2 A stitch overlap!)
RFD3_TARGET_CONTIG: str = "A410-544,A549-726"
RFD3_TARGET_FIXED_SELECT: dict[str, str] = {"A410-544": "ALL", "A549-726": "ALL"}

WORK_AF3_PY = Path("/opt/soft/anaconda3/envs/af3/bin/python")
WORK_AF3_DIR = Path("/opt/soft/alphafold3")
WORK_AF3_MODEL_DIR = WORK_AF3_DIR / "models"
WORK_AF3_DB_DIR = WORK_AF3_DIR / "public_databases"
WORK_JAX_CACHE_DIR = Path("<DATA_ROOT>/tmp/jax_cache_af3")
WAVE14C_MPNN_BIAS_AA: str = "W:2.5,Y:2.0,D:0.5,E:0.25,N:0.5,Q:0.4,S:0.15,T:0.15"

A3G3F_CHAIN_IDS: tuple[str, ...] = ("C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N")
A3G3F_EXPECTED_CCDS: tuple[str, ...] = (
    "NAG", "NAG", "FUC", "BMA", "MAN", "MAN", "NAG", "NAG", "NAG", "GAL", "GAL", "GAL"
)
A3G3F_COVALENT_BONDS: tuple[tuple[str, int | None, str, str, str, str, str], ...] = (
    ("A", 599, "ND2", "ASN", "C", "C1", "NAG"),
    ("C", None, "O4", "NAG", "D", "C1", "NAG"),
    ("C", None, "O6", "NAG", "E", "C1", "FUC"),
    ("D", None, "O4", "NAG", "F", "C1", "BMA"),
    ("F", None, "O3", "BMA", "G", "C1", "MAN"),
    ("F", None, "O6", "BMA", "H", "C1", "MAN"),
    ("G", None, "O2", "MAN", "I", "C1", "NAG"),
    ("G", None, "O4", "MAN", "J", "C1", "NAG"),
    ("H", None, "O2", "MAN", "K", "C1", "NAG"),
    ("I", None, "O4", "NAG", "L", "C1", "GAL"),
    ("J", None, "O4", "NAG", "M", "C1", "GAL"),
    ("K", None, "O4", "NAG", "N", "C1", "GAL"),
)
GLYCAM_TO_CCD_ATOM: dict[str, str] = {"C2N": "C7", "O2N": "O7", "CME": "C8"}
AMBER_AA_MAP: dict[str, str] = {
    "NLN": "ASN",
    "HID": "HIS",
    "HIE": "HIS",
    "HIP": "HIS",
    "CYX": "CYS",
    "ASH": "ASP",
    "GLH": "GLU",
}
SUSHI45_8SER_RESIDS: frozenset[int] = frozenset({564, 569, 572, 573, 623, 699, 700, 726})
CTLD_3SER_RESIDS: frozenset[int] = frozenset({424, 438, 442})

# Track A-Real S-face loop remodeling recipes (`1KJL` `P17931` numbering 113..250)
TRACK_A_LOOP_RECIPES: dict[str, dict[str, Any]] = {
    "loop175_180": {
        "replace_ranges": ((175, 180),),  # removes Gal-L clash (N180 1.40 A) -> 12-24 aa extension
        "contig_template": f"{RFD3_TARGET_CONTIG},/0,B113-174,12-24,B181-250",
        "kept_segments": ((113, 174), (181, 250)),
    },
    "dual_153_175": {
        "replace_ranges": ((153, 156), (175, 180)),  # co-remodels BOTH S-face loops; keeps W181 + Gal-M pocket
        "contig_template": f"{RFD3_TARGET_CONTIG},/0,B113-152,14-24,B157-174,8-18,B181-250",
        "kept_segments": ((113, 152), (157, 174), (181, 250)),
    },
}

CORE_STEM_HOTSPOT_BANNED_CHAINS: frozenset[str] = frozenset({"C", "D", "E", "F"})
TERMINAL_GAL_HOTSPOT_ATOMS: str = "C3,C4,O3,O4,O6"
NON_COGNATE_GLYCANS: tuple[str, ...] = ("C", "D", "E", "F", "G", "H", "I", "K", "L", "N")

WAVE14C_GATES: dict[str, Any] = {
    "track_c_len_min": 120,
    "track_c_len_max": 160,
    "track_c_n_backbones_total": 24,
    "track_c_mpnn_seqs_total": 48,
    "track_c_top_k_apo": 24,
    "track_a_n_backbones_total": 24,
    "track_a_top_k_apo": 24,
    "mpnn_samples_per_bb": 12,
    "stge_max_pct": 35.0,
    "hyd_core_min_pct": 25.0,
    "min_wy_near_gal": 2,
    "wy_gal_dist_A": 6.5,
    "stage0_apo_ptm_min": 0.80,
    "stage0_apo_plddt_min": 82.0,
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Standard mmCIF Construction (410..726 Context + Optional 1KJL + CCD A3G3F)
# ---------------------------------------------------------------------------
def _extract_chain_residues_for_cif(
    chain: structure.ChainAtoms,
    *,
    lo_resid: int,
    hi_resid: int,
    offset: int = 0,
    ser_resids: frozenset[int] = frozenset(),
) -> list[tuple[int, str, list[tuple[str, str, np.ndarray]]]]:
    out: list[tuple[int, str, list[tuple[str, str, np.ndarray]]]] = []
    for r_idx, (rn, rid) in enumerate(zip(chain.resnames, chain.resids)):
        m_rid = int(rid) + int(offset)
        if not (lo_resid <= m_rid <= hi_resid):
            continue
        rn_std = AMBER_AA_MAP.get(rn.strip().upper(), rn.strip().upper())
        if rn_std not in structure.STANDARD_AA3:
            continue
        is_ser = m_rid in ser_resids
        comp = "SER" if is_ser else rn_std
        atoms_r: list[tuple[str, str, np.ndarray]] = []
        for ai in chain._res_atom_indices[r_idx]:
            an = str(chain.atom_names[ai]).strip().upper()
            el = str(chain.elements[ai]).strip().upper()
            if is_ser and an not in ("N", "CA", "C", "O", "CB"):
                continue
            atoms_r.append((el, an, chain.xyz[ai].copy()))
        if atoms_r:
            out.append((m_rid, comp, atoms_r))
    return out


def build_wave14c_rfd3_input_cif(
    open_medoid: Mapping[str, Any],
    out_cif: Path,
    *,
    gal3_template: w14.LectinTemplate | None = None,
) -> dict[str, Any]:
    """Write standard RFD3 mmCIF with `A410-726` context, CCD-normalized `C..N` A3G3F, and optional `B` 1KJL."""
    al = open_medoid["geom"]["aligned_state"]
    t_al: structure.ChainAtoms = al["target"]
    offset = int(al["offset_to_mature"])
    g_al: dict[str, structure.ChainAtoms] = al["glycan_chains"]
    fb_t: structure.ChainAtoms = open_medoid["full_bare_target"]

    # Chain A = CTLD/Sushi3 410..544 (3x SER, excludes 545..548 mobile linker) + Sushi 4-5 549..726 (8x SER)
    ctld_res = _extract_chain_residues_for_cif(
        fb_t,
        lo_resid=RFD3_CTLD_RANGE[0],
        hi_resid=RFD3_CTLD_RANGE[1],
        offset=0,
        ser_resids=CTLD_3SER_RESIDS,
    )
    s45_res = _extract_chain_residues_for_cif(
        t_al,
        lo_resid=RFD3_S45_RANGE[0],
        hi_resid=RFD3_S45_RANGE[1],
        offset=offset,
        ser_resids=SUSHI45_8SER_RESIDS,
    )
    target_res = ctld_res + s45_res
    if len(target_res) != RFD3_CONTEXT_N_RES:
        raise ValueError(f"Expected {RFD3_CONTEXT_N_RES} residues in A410-544+549-726, got {len(target_res)}")

    ctld_xyz = np.array([xyz for _, _, atoms_r in ctld_res for _, _, xyz in atoms_r], dtype=np.float64)
    s45_xyz = np.array([xyz for _, _, atoms_r in s45_res for _, _, xyz in atoms_r], dtype=np.float64)
    min_stitch_dist = float(np.linalg.norm(ctld_xyz[:, None, :] - s45_xyz[None, :, :], axis=-1).min())
    if min_stitch_dist < 1.2:
        raise ValueError(
            f"Intra-Chain-A stitch overlap < 1.2 A between {RFD3_CTLD_RANGE} and {RFD3_S45_RANGE}: "
            f"{min_stitch_dist:.3f} A"
        )

    binder_res: list[tuple[int, str, list[tuple[str, str, np.ndarray]]]] = []
    ring_m_rmsd = None
    if gal3_template is not None:
        ring_m = w14._extract_sugar_ring_xyz(g_al["M"], int(g_al["M"].resids[0]))
        ring_m_rmsd, mod_m = w14._place_single_site_lectin(gal3_template, ring_m, site_idx=0)
        xyz_m = mod_m["xyz"]
        by_rid: dict[int, tuple[str, list[tuple[str, str, np.ndarray]]]] = {}
        for i in range(len(xyz_m)):
            rid = int(gal3_template.protein_resids[i])
            rn = str(gal3_template.protein_resnames[i]).strip().upper()
            an = str(gal3_template.protein_atom_names[i]).strip().upper()
            el = str(gal3_template.protein_elements[i]).strip().upper()
            if rid not in by_rid:
                by_rid[rid] = (rn, [])
            by_rid[rid][1].append((el, an, xyz_m[i]))
        for rid in sorted(by_rid):
            rn, atoms_r = by_rid[rid]
            binder_res.append((rid, rn, atoms_r))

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
    for idx_b, (c1, seq1_id, a1, comp1, c2, a2, comp2) in enumerate(A3G3F_COVALENT_BONDS, start=1):
        s1 = str(seq1_id) if seq1_id is not None else "1"
        lines.append(
            f"covale{idx_b} covale sing {c1} {c1} {comp1} {s1} {s1} {a1} {c2} {c2} {comp2} 1 1 {a2}"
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
            "_atom_site.auth_atom_id",
            "_atom_site.pdbx_PDB_model_num",
        ]
    )
    aid = 0
    for rnum, comp, atoms_r in target_res:
        for el, an, xyz in atoms_r:
            aid += 1
            lines.append(
                f"ATOM {aid} {el} {an} . {comp} A 1 {rnum} ? "
                f"{xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 1.00 90.00 ? {rnum} {comp} A {an} 1"
            )
    next_ent = 2
    if binder_res:
        for rnum, comp, atoms_r in binder_res:
            for el, an, xyz in atoms_r:
                aid += 1
                lines.append(
                    f"ATOM {aid} {el} {an} . {comp} B {next_ent} {rnum} ? "
                    f"{xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 1.00 90.00 ? {rnum} {comp} B {an} 1"
                )
        next_ent += 1

    for s_idx, (g_cid, ccd) in enumerate(zip(A3G3F_CHAIN_IDS, A3G3F_EXPECTED_CCDS)):
        if g_cid not in g_al:
            raise KeyError(f"Missing glycan chain {g_cid!r} in medoid")
        gch = g_al[g_cid]
        ent_id = next_ent + s_idx
        for idx in range(len(gch.xyz)):
            el = str(gch.elements[idx]).strip().upper()
            raw_an = str(gch.atom_names[idx]).strip().upper()
            an = GLYCAM_TO_CCD_ATOM.get(raw_an, raw_an)
            xyz = gch.xyz[idx]
            aid += 1
            lines.append(
                f"HETATM {aid} {el} {an} . {ccd} {g_cid} {ent_id} . ? "
                f"{xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 1.00 90.00 ? 1 {ccd} {g_cid} {an} 1"
            )
    lines.append("#")
    out_cif.parent.mkdir(parents=True, exist_ok=True)
    out_cif.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "cif_path": str(out_cif),
        "n_target_res": len(target_res),
        "n_binder_res": len(binder_res),
        "gal3_galm_fit_rmsd_A": None if ring_m_rmsd is None else round(float(ring_m_rmsd), 3),
        "min_stitch_atom_dist_A": round(min_stitch_dist, 3),
        "total_atoms": aid,
    }


# ---------------------------------------------------------------------------
# RFD3 Dialect=2 Spec Builders & Kept-Segment Clash Audit
# ---------------------------------------------------------------------------
def audit_track_a_kept_segment_glycan_clashes(
    open_medoid: Mapping[str, Any],
    gal3_template: w14.LectinTemplate,
    kept_segments: Sequence[tuple[int, int]],
    *,
    clash_cutoff_A: float = 2.50,
    severe_all_cutoff_A: float = 2.00,
) -> dict[str, Any]:
    """Verify kept fixed 1KJL segments have ZERO clashes with non-cognate glycans (`Gal-L/N`, stem, Fuc)."""
    al = open_medoid["geom"]["aligned_state"]
    g_al: dict[str, structure.ChainAtoms] = al["glycan_chains"]
    ring_m = w14._extract_sugar_ring_xyz(g_al["M"], int(g_al["M"].resids[0]))
    _, mod_m = w14._place_single_site_lectin(gal3_template, ring_m, site_idx=0)
    xyz_b = mod_m["xyz"]

    kept_mask = np.zeros(len(gal3_template.protein_resids), dtype=bool)
    for lo_r, hi_r in kept_segments:
        kept_mask |= (gal3_template.protein_resids >= int(lo_r)) & (gal3_template.protein_resids <= int(hi_r))
    kept_xyz = xyz_b[kept_mask]
    if len(kept_xyz) == 0:
        raise ValueError(f"Empty kept_segments={kept_segments!r} on Gal-3 template")

    non_mj_pts = np.vstack([g_al[c].xyz for c in NON_COGNATE_GLYCANS if c in g_al and len(g_al[c].xyz) > 0])
    all_gly_pts = np.vstack([g_al[c].xyz for c in A3G3F_CHAIN_IDS if c in g_al and len(g_al[c].xyz) > 0])
    non_mj_dists = np.linalg.norm(kept_xyz[:, None, :] - non_mj_pts[None, :, :], axis=-1)
    all_dists = np.linalg.norm(kept_xyz[:, None, :] - all_gly_pts[None, :, :], axis=-1)
    gal_l_dists = np.linalg.norm(kept_xyz[:, None, :] - g_al["L"].xyz[None, :, :], axis=-1)

    return {
        "kept_segments": [[int(lo), int(hi)] for lo, hi in kept_segments],
        "kept_seg_glycan_clashes_25A": int(np.sum(non_mj_dists < float(clash_cutoff_A))),
        "kept_seg_all_glycan_clashes_20A": int(np.sum(all_dists < float(severe_all_cutoff_A))),
        "kept_seg_min_non_mj_dist_A": round(float(non_mj_dists.min()), 3),
        "kept_seg_min_gal_l_dist_A": round(float(gal_l_dists.min()), 3),
        "kept_seg_min_all_glycan_dist_A": round(float(all_dists.min()), 3),
    }


def assert_zero_core_stem_hotspots(spec: Mapping[str, Any]) -> None:
    """Hard-abort if any RFD3 design spec places hotspots on `C..F` core-Fuc stem."""
    hot = spec.get("select_hotspots") or {}
    for key in hot:
        cid = str(key)[0].upper() if key else ""
        if cid in CORE_STEM_HOTSPOT_BANNED_CHAINS:
            raise ValueError(
                f"Forbidden core-Fuc/stem hotspot {key!r} in select_hotspots={hot!r}; "
                "hotspots must strictly target terminal Gal (L1/M1/N1)!"
            )


def build_track_c_rfd3_spec(
    input_cif: Path,
    *,
    design_name: str = "w14c_tc_3gal",
    min_len: int = WAVE14C_GATES["track_c_len_min"],
    max_len: int = WAVE14C_GATES["track_c_len_max"],
) -> dict[str, Any]:
    """Build RFD3 `dialect=2` spec for Track C-Real slim 120-160 aa 3-Gal triad cradle."""
    select_fixed: dict[str, str] = dict(RFD3_TARGET_FIXED_SELECT)
    for gcid in A3G3F_CHAIN_IDS:
        select_fixed[f"{gcid}1"] = "ALL"

    spec = {
        "dialect": 2,
        "input": str(input_cif),
        "contig": f"{RFD3_TARGET_CONTIG},/0,{int(min_len)}-{int(max_len)}",
        "ligand": ",".join(f"{c}1" for c in A3G3F_CHAIN_IDS),
        "select_fixed_atoms": select_fixed,
        "select_hotspots": {
            "L1": TERMINAL_GAL_HOTSPOT_ATOMS,
            "M1": TERMINAL_GAL_HOTSPOT_ATOMS,
            "N1": TERMINAL_GAL_HOTSPOT_ATOMS,
        },
        "infer_ori_strategy": "hotspots",
        "is_non_loopy": True,
    }
    assert_zero_core_stem_hotspots(spec)
    return {design_name: spec}


def build_track_a_rfd3_spec(
    input_cif: Path,
    *,
    design_name: str = "w14c_ta_gal3_loop175",
    loop_mode: str = "loop175_180",
) -> dict[str, Any]:
    """Build RFD3 `dialect=2` spec for Track A-Real S-face Gal-L loop remodeling of `1KJL` on `Gal-M`."""
    if loop_mode not in TRACK_A_LOOP_RECIPES:
        raise ValueError(f"Unknown Track A loop_mode={loop_mode!r}; allowed={sorted(TRACK_A_LOOP_RECIPES)}")
    recipe = TRACK_A_LOOP_RECIPES[loop_mode]
    select_fixed: dict[str, str] = dict(RFD3_TARGET_FIXED_SELECT)
    for lo_b, hi_b in recipe["kept_segments"]:
        select_fixed[f"B{int(lo_b)}-{int(hi_b)}"] = "ALL"
    for gcid in A3G3F_CHAIN_IDS:
        select_fixed[f"{gcid}1"] = "ALL"

    spec = {
        "dialect": 2,
        "input": str(input_cif),
        "contig": recipe["contig_template"],
        "ligand": ",".join(f"{c}1" for c in A3G3F_CHAIN_IDS),
        "select_fixed_atoms": select_fixed,
        "select_hotspots": {
            "L1": TERMINAL_GAL_HOTSPOT_ATOMS,
        },
        "infer_ori_strategy": "hotspots",
        "is_non_loopy": False,
    }
    assert_zero_core_stem_hotspots(spec)
    return {design_name: spec}


def build_rfd3_design_cmd(
    *,
    rfd3_bin: Path = w14b.WORK_RFD3_BIN,
    ckpt_path: Path = w14b.WORK_RFD3_CKPT,
    inputs_json: Path,
    out_dir: Path,
    n_batches: int = 3,
    batch_size: int = 4,
    seed: int = 20261410,
) -> list[str]:
    """Build deterministic `rfd3 design` CLI invocation verified against `rc-foundry 0.2.0`."""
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


def collect_and_gunzip_rfd3_backbones(rfd3_out: Path) -> list[Path]:
    """Collect `rfd3` `.cif.gz`/`.cif`/`.pdb` outputs, gunzipping `.cif.gz` to `.cif`."""
    raw_paths = sorted(
        list(rfd3_out.rglob("*.cif.gz")) + list(rfd3_out.rglob("*.cif")) + list(rfd3_out.rglob("*.pdb"))
    )
    resolved: list[Path] = []
    seen: set[Path] = set()
    for p in raw_paths:
        if "trajectory" in p.name.lower():
            continue
        if p.name.endswith(".cif.gz"):
            plain = p.with_suffix("")
            if not plain.exists() or plain.stat().st_size == 0:
                with gzip.open(p, "rb") as fh:
                    plain.write_bytes(fh.read())
            target = plain
        else:
            target = p
        if target not in seen:
            seen.add(target)
            resolved.append(target)
    return sorted(resolved)


# ---------------------------------------------------------------------------
# LigandMPNN Input Prep, Fixed-Core/Pocket Locking & Sequence Filtering
# ---------------------------------------------------------------------------
def write_rfd3_to_mpnn_pdb(struct_path: Path, out_pdb: Path) -> int:
    """Convert RFD3 CIF/PDB to LigandMPNN PDB retaining `ATOM` A,B + `HETATM` C..N glycans; returns len(B)."""
    cx = structure.load_structure(struct_path, target_chain="A", binder_chain="B", glycan_chain_ids=None)
    b_ch = cx.all_chains.get("B")
    if b_ch is None or b_ch.n_res == 0:
        raise ValueError(f"Chain B missing in RFD3 output {struct_path}")

    lines: list[str] = []
    serial = 1
    chain_order = ["A", "B"] + [c for c in A3G3F_CHAIN_IDS if c in cx.all_chains]
    for cid in chain_order:
        ch = cx.all_chains.get(cid)
        if ch is None or len(ch.xyz) == 0:
            continue
        rec = "HETATM" if cid in A3G3F_CHAIN_IDS else "ATOM  "
        for i in range(len(ch.xyz)):
            r_idx = int(ch.atom_res[i])
            rname = ch.resnames[r_idx][:3].rjust(3)
            rid = 1 if cid in A3G3F_CHAIN_IDS else int(ch.resids[r_idx])
            aname = ch.atom_names[i].strip()
            aname_fmt = f" {aname:<3s}" if len(aname) < 4 else aname[:4]
            el = ch.elements[i][:2].rjust(2)
            x, y, z = ch.xyz[i]
            lines.append(
                f"{rec}{serial:5d} {aname_fmt} {rname} {cid:1s}{rid:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {el}"
            )
            serial += 1
        lines.append(f"TER   {serial:5d}")
        serial += 1
    lines.append("END")
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return int(b_ch.n_res)


def extract_track_a_fixed_and_pocket_resids(
    rfd3_json_path: Path,
    loop_mode: str,
) -> dict[str, Any]:
    """Read `diffused_index_map` from RFD3 JSON to freeze ALL kept `1KJL` core + `Gal-M` pocket residues."""
    if loop_mode not in TRACK_A_LOOP_RECIPES:
        raise ValueError(f"Unknown loop_mode={loop_mode!r}")
    meta = json.loads(rfd3_json_path.read_text(encoding="utf-8"))
    dmap: dict[str, str] = meta.get("diffused_index_map") or {}
    recipe = TRACK_A_LOOP_RECIPES[loop_mode]

    kept_to_new: dict[int, int] = {}
    for orig_k, new_v in dmap.items():
        if str(orig_k).startswith("B") and str(new_v).startswith("B"):
            orig_r = int(str(orig_k)[1:])
            new_r = int(str(new_v)[1:])
            kept_to_new[orig_r] = new_r

    if not kept_to_new:
        raise ValueError(f"No Chain B entries found in diffused_index_map of {rfd3_json_path}")

    # Verify all 9 conserved Gal-M pocket residues are preserved in kept_to_new!
    missing_pocket = [r for r in w14.GAL3_FREEZE_S_FACE_RESIDS if r not in kept_to_new]
    if missing_pocket:
        raise ValueError(f"Gal-M pocket residues missing from kept core: {missing_pocket}")

    fixed_new_pos = sorted(kept_to_new.values())
    replace_ranges = tuple(
        (int(lo), int(hi)) for lo, hi in sorted(recipe["replace_ranges"], key=lambda x: int(x[0]))
    )
    loop_replacements: list[dict[str, Any]] = []
    for lo_rep, hi_rep in replace_ranges:
        left_anchor = kept_to_new[lo_rep - 1]
        right_anchor = kept_to_new[hi_rep + 1]
        new_loop_range = (left_anchor + 1, right_anchor - 1)
        new_loop_len = right_anchor - left_anchor - 1
        if new_loop_len <= 0:
            raise ValueError(f"Invalid remodeled loop range {new_loop_range} from {rfd3_json_path}")
        loop_replacements.append(
            {
                "orig_range": (lo_rep, hi_rep),
                "new_range": new_loop_range,
                "new_len": new_loop_len,
            }
        )

    first = loop_replacements[0]
    return {
        "fixed_positions_1based": fixed_new_pos,
        "fixed_tokens": [f"B{p}" for p in fixed_new_pos],
        "pocket_new_positions_1based": [kept_to_new[r] for r in w14.GAL3_FREEZE_S_FACE_RESIDS],
        "loop_replacements": loop_replacements,
        "new_loop_range_1based": first["new_range"],
        "new_loop_len": first["new_len"],
        "orig_loop_range": first["orig_range"],
    }


def _parse_mpnn_fasta_chain_b(fa_path: Path, *, binder_len: int) -> list[dict[str, Any]]:
    if not fa_path.exists():
        return []
    recs: list[tuple[str, str]] = []
    hdr = ""
    buf: list[str] = []
    for raw in fa_path.read_text(encoding="utf-8").splitlines():
        ln = raw.strip()
        if not ln:
            continue
        if ln.startswith(">"):
            if hdr and buf:
                recs.append((hdr, "".join(buf).strip().upper()))
            hdr, buf = ln, []
        else:
            buf.append(ln)
    if hdr and buf:
        recs.append((hdr, "".join(buf).strip().upper()))

    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for idx, (h, raw_seq) in enumerate(recs[1:], start=1):
        parts = [p for p in re.split(r"[:/]", raw_seq) if p]
        seq = next((p for p in reversed(parts) if len(p) == int(binder_len)), parts[-1] if parts else "")
        if len(seq) != int(binder_len) or seq in seen:
            continue
        seen.add(seq)
        conf = 0.0
        for tok in h.split(","):
            if "overall_confidence=" in tok:
                try:
                    conf = float(tok.split("=", 1)[1].strip())
                except ValueError:
                    pass
        m_id = re.search(r"\bid\s*=\s*(\d+)", h)
        mpnn_id = int(m_id.group(1)) if m_id else idx
        out.append({"mpnn_id": mpnn_id, "sequence": seq, "mpnn_conf": conf})
    return out


def _count_wy_near_gal(
    struct_path: Path,
    seq: str,
    *,
    gal_chains: Sequence[str] = ("L", "M", "N"),
    cutoff_A: float = WAVE14C_GATES["wy_gal_dist_A"],
) -> int:
    """Count designed `W/Y` residues whose backbone/CB sits within `cutoff_A` of `Gal-L/M/N`."""
    cx = structure.load_structure(struct_path, target_chain="A", binder_chain="B", glycan_chain_ids=None)
    b_ch = cx.all_chains.get("B")
    if b_ch is None or b_ch.n_res != len(seq):
        return 0
    gal_pts = [
        cx.all_chains[c].xyz
        for c in gal_chains
        if c in cx.all_chains and len(cx.all_chains[c].xyz) > 0
    ]
    if not gal_pts:
        return 0
    g_tree = cKDTree(np.vstack(gal_pts))
    hits = 0
    for r_idx, aa in enumerate(seq):
        if aa not in ("W", "Y"):
            continue
        pt = b_ch._atom_coord(r_idx, "CB")
        if pt is None:
            pt = b_ch._atom_coord(r_idx, "CA")
        if pt is None:
            continue
        d, _ = g_tree.query(pt)
        if float(d) <= float(cutoff_A):
            hits += 1
    return hits


def filter_track_c_mpnn_sequences(
    struct_path: Path,
    fa_path: Path,
    *,
    binder_len: int,
    max_keep: int = WAVE14C_GATES["track_c_top_k_apo"],
) -> list[dict[str, Any]]:
    """Filter Track C-Real MPNN seqs for `0/0/0`, `120..160 aa`, `STGE < 35%`, `HYD >= 25%`, `>= 2` W/Y near L/M/N."""
    raw = _parse_mpnn_fasta_chain_b(fa_path, binder_len=binder_len)
    kept: list[dict[str, Any]] = []
    for rec in raw:
        seq = rec["sequence"]
        if not (WAVE14C_GATES["track_c_len_min"] <= len(seq) <= WAVE14C_GATES["track_c_len_max"]):
            continue
        hyg = w14b.check_de_novo_hygiene(seq, label=f"tc_id{rec['mpnn_id']}")
        if not hyg["w11_53_seq_pass"]:
            continue
        n_wy = _count_wy_near_gal(struct_path, seq)
        if n_wy < int(WAVE14C_GATES["min_wy_near_gal"]):
            continue
        kept.append({**rec, "hygiene": hyg, "n_wy_near_gal": n_wy})
    kept.sort(key=lambda r: (-int(r["n_wy_near_gal"]), -float(r["mpnn_conf"]), int(r["mpnn_id"])))
    return kept[: int(max_keep)]


def _normalize_loop_replacements(
    *,
    loop_replacements: Sequence[Mapping[str, Any]] | None = None,
    orig_loop_range: tuple[int, int] | None = None,
    new_loop_range_1based: tuple[int, int] | None = None,
    new_loop_len: int | None = None,
) -> list[dict[str, Any]]:
    """Normalize 1 or N Track A remodeled loop descriptors sorted by original residue order."""
    if loop_replacements is not None:
        out: list[dict[str, Any]] = []
        for item in loop_replacements:
            lo_o, hi_o = int(item["orig_range"][0]), int(item["orig_range"][1])
            nr = item.get("new_range")
            nl = int(item["new_len"]) if item.get("new_len") is not None else (int(nr[1]) - int(nr[0]) + 1)
            out.append(
                {
                    "orig_range": (lo_o, hi_o),
                    "new_range": (int(nr[0]), int(nr[1])) if nr is not None else None,
                    "new_len": nl,
                }
            )
        out.sort(key=lambda x: x["orig_range"][0])
        return out
    if orig_loop_range is None:
        raise ValueError("Must provide loop_replacements or orig_loop_range")
    lo_o, hi_o = int(orig_loop_range[0]), int(orig_loop_range[1])
    if new_loop_range_1based is not None:
        nr = (int(new_loop_range_1based[0]), int(new_loop_range_1based[1]))
        nl = nr[1] - nr[0] + 1
    elif new_loop_len is not None:
        nr = None
        nl = int(new_loop_len)
    else:
        raise ValueError("Must provide new_loop_len or new_loop_range_1based")
    return [{"orig_range": (lo_o, hi_o), "new_range": nr, "new_len": nl}]


def build_track_a_loop_remodel_msa(
    designed_seq: str,
    *,
    loop_replacements: Sequence[Mapping[str, Any]] | None = None,
    orig_loop_range: tuple[int, int] | None = None,
    new_loop_len: int | None = None,
    gal3_msa_json: Path = w14b.DEFAULT_GAL3C_MSA_JSON,
    min_homologs: int = w14b.MIN_GAL3_MSA_HOMOLOGS,
) -> tuple[str, str, list[Any]]:
    """Build W10-05 chimeric MSA for Track A-Real (`1KJL` core aligned, remodeled S-face loop(s) masked `-`)."""
    repls = _normalize_loop_replacements(
        loop_replacements=loop_replacements, orig_loop_range=orig_loop_range, new_loop_len=new_loop_len
    )
    base = w14b.GAL3C_C173S_SEQ
    spans: list[tuple[int, int, int]] = []
    prev_hi = -1
    for item in repls:
        lo0 = item["orig_range"][0] - w14b.GAL3C_RESID_START
        hi0 = item["orig_range"][1] - w14b.GAL3C_RESID_START + 1
        nl = int(item["new_len"])
        if lo0 <= prev_hi or hi0 > len(base) or lo0 >= hi0 or nl <= 0:
            raise ValueError(f"Invalid/overlapping loop span {(lo0, hi0, nl)} in {repls!r}")
        spans.append((lo0, hi0, nl))
        prev_hi = hi0

    expected_len = len(base) - sum(hi0 - lo0 for lo0, hi0, _ in spans) + sum(nl for _, _, nl in spans)
    if len(designed_seq) != expected_len:
        raise ValueError(
            f"Track A designed_seq len={len(designed_seq)} != expected {expected_len} (repls={repls!r})"
        )

    b_cur = 0
    d_cur = 0
    for lo0, hi0, nl in spans:
        seg_len = lo0 - b_cur
        if designed_seq[d_cur : d_cur + seg_len] != base[b_cur:lo0]:
            raise ValueError("Track A designed_seq mutated frozen 1KJL core or Gal-M pocket residues!")
        d_cur += seg_len + nl
        b_cur = hi0
    if designed_seq[d_cur:] != base[b_cur:]:
        raise ValueError("Track A designed_seq mutated frozen 1KJL core or Gal-M pocket residues!")

    raw_unp, _ = w14b._load_validated_unpaired_msa(
        gal3_msa_json, base, min_homologs=min_homologs, label="track_a_loop_remodel"
    )
    recs = predictor.parse_a3m(raw_unp)
    loop_start_map = {lo0: nl for lo0, _, nl in spans}
    deleted_cols = {c for lo0, hi0, _ in spans for c in range(lo0, hi0)}

    out_lines = [f"{recs[0][0]}\n{designed_seq}"]
    for hdr, row in recs[1:]:
        buf: list[str] = []
        col = 0
        last_match_kept = True
        for ch in row:
            if ch.islower():
                if last_match_kept:
                    buf.append(ch)
                continue
            if col in loop_start_map:
                buf.append("-" * loop_start_map[col])
            if col in deleted_cols:
                last_match_kept = False
            else:
                buf.append(ch)
                last_match_kept = True
            col += 1
        new_row = "".join(buf)
        if sum(1 for c in new_row if not c.islower()) != expected_len:
            raise ValueError(f"Homolog {hdr} column count mismatch after loop splice")
        out_lines.append(f"{hdr}\n{new_row}")
    return "\n".join(out_lines) + "\n", "", []


def filter_track_a_mpnn_sequences(
    fa_path: Path,
    *,
    loop_replacements: Sequence[Mapping[str, Any]] | None = None,
    orig_loop_range: tuple[int, int] | None = None,
    new_loop_range_1based: tuple[int, int] | None = None,
    gal3_msa_json: Path = w14b.DEFAULT_GAL3C_MSA_JSON,
    max_keep: int = 8,
) -> list[dict[str, Any]]:
    """Filter Track A-Real MPNN seqs: frozen 1KJL core/pocket intact, remodeled loop(s) 0/0/0 & STGE<35%."""
    repls = _normalize_loop_replacements(
        loop_replacements=loop_replacements,
        orig_loop_range=orig_loop_range,
        new_loop_range_1based=new_loop_range_1based,
    )
    deleted_total = sum(
        (item["orig_range"][1] - item["orig_range"][0] + 1) for item in repls
    )
    inserted_total = sum(int(item["new_len"]) for item in repls)
    expected_len = len(w14b.GAL3C_C173S_SEQ) - deleted_total + inserted_total

    raw = _parse_mpnn_fasta_chain_b(fa_path, binder_len=expected_len)
    kept: list[dict[str, Any]] = []
    for rec in raw:
        seq = rec["sequence"]
        if seq.count("C") != 0 or proposals.sequon_count(seq) != 0:
            continue
        loops_ok = True
        loop_seqs: list[str] = []
        loop_hygs: list[dict[str, Any]] = []
        for idx_l, item in enumerate(repls):
            nr = item["new_range"]
            if nr is None:
                raise ValueError(f"Missing new_range in loop_replacements={repls!r}")
            l_seq = seq[int(nr[0]) - 1 : int(nr[1])]
            l_hyg = w14b.check_de_novo_hygiene(l_seq, label=f"ta_loop{idx_l}_id{rec['mpnn_id']}")
            if not l_hyg["hygiene_000_ok"] or l_hyg["stge_pct"] >= WAVE14C_GATES["stge_max_pct"]:
                loops_ok = False
                break
            loop_seqs.append(l_seq)
            loop_hygs.append(l_hyg)
        if not loops_ok:
            continue
        try:
            unp, _, _ = build_track_a_loop_remodel_msa(
                seq, loop_replacements=repls, gal3_msa_json=gal3_msa_json
            )
        except ValueError:
            continue
        kept.append(
            {
                **rec,
                "loop_seq": ":".join(loop_seqs),
                "loop_hygiene": loop_hygs[0],
                "loop_hygienes": loop_hygs,
                "loop_replacements": repls,
                "unpairedMsa": unp,
                "n_msa_homologs": w14b._count_a3m_homologs(unp),
            }
        )
    kept.sort(key=lambda r: (-float(r["mpnn_conf"]), int(r["mpnn_id"])))
    return kept[: int(max_keep)]


# ---------------------------------------------------------------------------
# Stage 0 W11-53 Apo AF3 JSON Emission & CPU Dry-Check
# ---------------------------------------------------------------------------
def build_stage0_apo_af3_json(
    cand_id: str,
    sequence: str,
    *,
    unpaired_msa: str | None = None,
    seed: int = 101,
) -> dict[str, Any]:
    """Build Stage 0 `W11-53` monomer `apo` AF3 JSON for gating (`pTM >= 0.80, pLDDT >= 82`)."""
    b_seq = sequence.strip().upper()
    return w14b.build_wave14b_af3_json(
        name=f"{cand_id}_apo",
        target_info=None,
        binder_chains=[{"chain_id": "B", "sequence": b_seq, "unpairedMsa": unpaired_msa or f">B\n{b_seq}\n"}],
        glycoform=None,
        n_ca2_ions=0,
        seed=seed,
    )


def build_stage1_holo_af3_json(
    cand: Mapping[str, Any],
    *,
    target_info: Mapping[str, Any] | None = None,
    glycoform: str | None = "A3G3F",
    seed: int = 101,
) -> dict[str, Any]:
    """Build Stage 1 AF3 JSON (`Sushi 4-5 8x SER` + `A3G3F` or `bare` + Track A chimeric / Track C single-seq MSA)."""
    t_info = dict(target_info) if target_info is not None else w14b.load_verified_s4s5_8ser_target()
    cid = str(cand["cand_id"])
    track = str(cand.get("track", "track_c_real"))
    b_seq = str(
        cand.get("sequence") or (cand.get("binder_chains") or [{}])[0].get("sequence", "")
    ).strip().upper()
    if not b_seq:
        raise ValueError(f"Candidate {cid!r} missing binder sequence")
    if b_seq.count("C") != 0 or proposals.sequon_count(b_seq) != 0:
        raise ValueError(f"Candidate {cid!r} violates 0 Cys / 0 sequon")
    if track != "track_a_real" and b_seq.count("P") != 0:
        raise ValueError(f"Track C candidate {cid!r} violates de novo 0 Pro rule")

    raw_msa = cand.get("unpairedMsa") or (cand.get("binder_chains") or [{}])[0].get("unpairedMsa")
    if track == "track_a_real":
        if not raw_msa or w14b._count_a3m_homologs(str(raw_msa)) < w14b.MIN_GAL3_MSA_HOMOLOGS:
            raise ValueError(f"Track A candidate {cid!r} requires W10-05 chimeric MSA (>= 100 homologs)")
        b_msa = str(raw_msa)
    else:
        b_msa = str(raw_msa) if raw_msa else f">B\n{b_seq}\n"

    tag = "pos_n624_a3g3f" if glycoform == "A3G3F" else ("bare_s4s5" if glycoform is None else str(glycoform).lower())
    return w14b.build_wave14b_af3_json(
        name=f"{cid}_{tag}",
        target_info=t_info,
        binder_chains=[{"chain_id": "B", "sequence": b_seq, "unpairedMsa": b_msa}],
        glycoform=glycoform,
        n_ca2_ions=0,
        seed=seed,
    )


def filter_wave14c_stage0_apo_candidates(
    candidates: Sequence[Mapping[str, Any]],
    apo_metrics_by_id: Mapping[str, Mapping[str, Any]],
    *,
    ptm_min: float = WAVE14C_GATES["stage0_apo_ptm_min"],
    plddt_min: float = WAVE14C_GATES["stage0_apo_plddt_min"],
) -> list[dict[str, Any]]:
    """Filter Stage 0 apo AF3 outputs: strict `0/0/0` for Track C-Real and `require_de_novo_000=False` for Track A-Real."""
    normed: list[dict[str, Any]] = []
    for c in candidates:
        row = dict(c)
        if "binder_chains" not in row and row.get("sequence"):
            row["binder_chains"] = [
                {"chain_id": "B", "sequence": row["sequence"], "unpairedMsa": row.get("unpairedMsa", "")}
            ]
        normed.append(row)

    tc = [c for c in normed if str(c.get("track", "")) != "track_a_real"]
    ta = [c for c in normed if str(c.get("track", "")) == "track_a_real"]
    pass_tc = w14b.filter_stage0_apo_gate(
        tc, apo_metrics_by_id, ptm_min=ptm_min, plddt_min=plddt_min, require_de_novo_000=True
    )
    pass_ta = w14b.filter_stage0_apo_gate(
        ta, apo_metrics_by_id, ptm_min=ptm_min, plddt_min=plddt_min, require_de_novo_000=False
    )
    by_id = {str(p["cand_id"]): p for p in pass_tc + pass_ta}
    return [by_id[str(c["cand_id"])] for c in normed if str(c["cand_id"]) in by_id]


def run_dry_check(
    *,
    out_dir: Path = DEFAULT_DRY_OUT_DIR,
    full_bare_cif: Path | None = None,
    lectin_dir: Path = w14b.DEFAULT_LECTIN_DIR,
    gal3_msa_json: Path = w14b.DEFAULT_GAL3C_MSA_JSON,
    seed: int = 20261410,
) -> dict[str, Any]:
    """CPU-only dry-check building all Track C-Real & Track A-Real RFD3 CIFs, specs, and clash audits."""
    random.seed(int(seed))
    np.random.seed(int(seed))

    target_info = w14b.load_verified_s4s5_8ser_target(full_bare_cif=full_bare_cif)
    templates = w14.load_default_lectin_templates(lectin_dir)
    if "gal3_1kjl_c173s" not in templates:
        raise FileNotFoundError(f"gal3_1kjl_c173s template missing in {lectin_dir}")
    gal3_tpl = templates["gal3_1kjl_c173s"]
    open_meds = w14b.select_most_open_medoids(full_bare_cif=full_bare_cif)
    if not open_meds:
        raise RuntimeError("No open gg/gt MD medoids found")

    # Verify canonical 1KJL Gal-3 MSA exists and is valid (>= 100 homolog rows)
    _, n_gal3_hom = w14b._load_validated_unpaired_msa(
        gal3_msa_json,
        w14b.GAL3C_C173S_SEQ,
        min_homologs=w14b.MIN_GAL3_MSA_HOMOLOGS,
        label="track_a_gal3_1kjl",
    )

    prep_dir = out_dir / "inputs"
    prep_dir.mkdir(parents=True, exist_ok=True)

    track_c_jobs: list[dict[str, Any]] = []
    track_a_jobs: list[dict[str, Any]] = []

    n_meds = len(open_meds)
    tc_batch_size = 4
    tc_batches_per_med = max(1, (WAVE14C_GATES["track_c_n_backbones_total"] // max(1, n_meds)) // tc_batch_size)
    ta_batch_size = 6
    ta_n_jobs = max(1, n_meds * len(TRACK_A_LOOP_RECIPES))
    ta_batches_per_job = max(1, WAVE14C_GATES["track_a_n_backbones_total"] // (ta_n_jobs * ta_batch_size))

    for mlabel, mdata in open_meds.items():
        # 1) Track C-Real RFD3 input CIF + spec
        tc_cif = prep_dir / f"track_c_{mlabel}_input.cif"
        tc_meta = build_wave14c_rfd3_input_cif(mdata, tc_cif, gal3_template=None)
        tc_name = f"w14c_tc_{mlabel}"
        tc_spec = build_track_c_rfd3_spec(tc_cif, design_name=tc_name)
        tc_spec_p = prep_dir / f"track_c_{mlabel}_spec.json"
        tc_spec_p.write_text(json.dumps(tc_spec, indent=2) + "\n", encoding="utf-8")
        tc_cmd = build_rfd3_design_cmd(
            inputs_json=tc_spec_p,
            out_dir=out_dir / "rfd3_track_c" / mlabel,
            n_batches=tc_batches_per_med,
            batch_size=tc_batch_size,
            seed=seed,
        )
        track_c_jobs.append(
            {
                "medoid": mlabel,
                "design_name": tc_name,
                "cif_meta": tc_meta,
                "spec_json": str(tc_spec_p),
                "spec": tc_spec[tc_name],
                "rfd3_cmd": tc_cmd,
                "target_backbones": tc_batches_per_med * tc_batch_size,
            }
        )

        # 2) Track A-Real anchor clearance + kept-segment glycan clash gate + RFD3 CIF/specs
        anchor_rep = w14b.analyze_track_a_galm_anchor(mdata, gal3_tpl)
        if int(anchor_rep["crd_m_full994_ext_clashes_25A"]) > 0:
            raise RuntimeError(f"Track A Gal-M anchor clashed with full994 on {mlabel}: {anchor_rep}")

        ta_cif = prep_dir / f"track_a_{mlabel}_input.cif"
        ta_meta = build_wave14c_rfd3_input_cif(mdata, ta_cif, gal3_template=gal3_tpl)
        for loop_mode, recipe in TRACK_A_LOOP_RECIPES.items():
            clash_rep = audit_track_a_kept_segment_glycan_clashes(
                mdata, gal3_tpl, recipe["kept_segments"]
            )
            if (
                int(clash_rep["kept_seg_glycan_clashes_25A"]) > 0
                or int(clash_rep["kept_seg_all_glycan_clashes_20A"]) > 0
            ):
                raise RuntimeError(
                    f"Track A kept segments clashed with glycans on {mlabel}/{loop_mode}: {clash_rep}"
                )
            ta_name = f"w14c_ta_{mlabel}_{loop_mode}"
            ta_spec = build_track_a_rfd3_spec(ta_cif, design_name=ta_name, loop_mode=loop_mode)
            ta_spec_p = prep_dir / f"track_a_{mlabel}_{loop_mode}_spec.json"
            ta_spec_p.write_text(json.dumps(ta_spec, indent=2) + "\n", encoding="utf-8")
            ta_cmd = build_rfd3_design_cmd(
                inputs_json=ta_spec_p,
                out_dir=out_dir / "rfd3_track_a" / f"{mlabel}_{loop_mode}",
                n_batches=ta_batches_per_job,
                batch_size=ta_batch_size,
                seed=seed + 17,
            )
            track_a_jobs.append(
                {
                    "medoid": mlabel,
                    "loop_mode": loop_mode,
                    "design_name": ta_name,
                    "anchor_audit": {**anchor_rep, **clash_rep},
                    "cif_meta": ta_meta,
                    "spec_json": str(ta_spec_p),
                    "spec": ta_spec[ta_name],
                    "rfd3_cmd": ta_cmd,
                    "target_backbones": ta_batches_per_job * ta_batch_size,
                }
            )

    tc_total = sum(int(j["target_backbones"]) for j in track_c_jobs)
    ta_total = sum(int(j["target_backbones"]) for j in track_a_jobs)
    if tc_total != int(WAVE14C_GATES["track_c_n_backbones_total"]) or ta_total != int(
        WAVE14C_GATES["track_a_n_backbones_total"]
    ):
        raise RuntimeError(
            f"Backbone budget mismatch: track_c={tc_total} (gate={WAVE14C_GATES['track_c_n_backbones_total']}), "
            f"track_a={ta_total} (gate={WAVE14C_GATES['track_a_n_backbones_total']})"
        )

    summary = {
        "status": "WAVE14C_RFD3_DRY_CHECK_PASS",
        "generated_utc": _utc_now(),
        "seed": int(seed),
        "target_cut_scar_audit": target_info["cut_scar_audit"],
        "gal3_1kjl_msa_homolog_rows": n_gal3_hom,
        "medoids": list(open_meds.keys()),
        "medoid_details": {
            k: {
                mk: mv
                for mk, mv in v.items()
                if mk in ("label", "source_path", "cluster_id", "frame_idx", "population_weight", "solid_angle_5A", "solid_angle_8A", "min_dist_full994_A")
            }
            for k, v in open_meds.items()
        },
        "track_c_jobs": track_c_jobs,
        "track_a_jobs": track_a_jobs,
        "track_c_target_backbones_total": tc_total,
        "track_a_target_backbones_total": ta_total,
        "gates": WAVE14C_GATES,
        "tools_present_on_host": {
            "rfd3_bin": w14b.WORK_RFD3_BIN.exists(),
            "rfd3_ckpt": w14b.WORK_RFD3_CKPT.exists(),
            "mpnn_py": w14b.WORK_MPNN_PY.exists(),
            "lig_mpnn_ckpt": w14b.WORK_LIG_MPNN_CKPT.exists(),
            "lig_mpnn_sc_ckpt": w14b.WORK_SC_MPNN_CKPT.exists(),
            "af3_py": WORK_AF3_PY.exists(),
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "wave14c_rfd3_dry_check.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


# ---------------------------------------------------------------------------
# Resumable HPC Pipeline Runner (RFD3 -> LigandMPNN -> Stage 0 Apo -> Stage 1 Holo)
# ---------------------------------------------------------------------------
def _append_timing(run_dir: Path, stage: str, start_utc: str, end_utc: str, wall_s: float) -> None:
    timings_p = run_dir / "timings.tsv"
    if not timings_p.exists():
        timings_p.write_text("stage\tstart_utc\tend_utc\twall_sec\n", encoding="utf-8")
    with timings_p.open("a", encoding="utf-8") as fh:
        fh.write(f"{stage}\t{start_utc}\t{end_utc}\t{wall_s:.2f}\n")


def _run_subprocess(
    cmd: Sequence[str],
    *,
    log_path: Path,
    cwd: Path | None = None,
    env_extra: Mapping[str, str] | None = None,
) -> None:
    env = dict(os.environ)
    env["TZ"] = "UTC"
    if env_extra:
        env.update(env_extra)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(
            list(cmd), stdout=lf, stderr=subprocess.STDOUT, cwd=str(cwd) if cwd else None, env=env, check=False
        )
    if proc.returncode != 0:
        tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n--- log tail ---\n{tail}")


def _round_robin_by_backbone(items: Sequence[dict[str, Any]], max_keep: int) -> list[dict[str, Any]]:
    """Select up to `max_keep` items round-robin across `bb_id` to maximize backbone diversity."""
    buckets: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for item in items:
        bb = str(item.get("bb_id") or item.get("cand_id"))
        if bb not in buckets:
            buckets[bb] = []
            order.append(bb)
        buckets[bb].append(item)
    out: list[dict[str, Any]] = []
    idx = 0
    while len(out) < int(max_keep):
        added = False
        for bb in order:
            blist = buckets[bb]
            if idx < len(blist):
                out.append(blist[idx])
                added = True
                if len(out) >= int(max_keep):
                    break
        if not added:
            break
        idx += 1
    return out


def _balance_two_tracks(
    track_a: Sequence[dict[str, Any]],
    track_b: Sequence[dict[str, Any]],
    total_cap: int,
) -> list[dict[str, Any]]:
    """Pick up to `total_cap` items balanced `50/50` across two tracks, backfilling from the other."""
    cap = max(0, int(total_cap))
    half = cap // 2
    sel_a = list(track_a[:half])
    sel_b = list(track_b[: cap - len(sel_a)])
    rem = cap - (len(sel_a) + len(sel_b))
    if rem > 0 and len(track_a) > len(sel_a):
        extra = list(track_a[len(sel_a) : len(sel_a) + rem])
        sel_a.extend(extra)
        rem -= len(extra)
    if rem > 0 and len(track_b) > len(sel_b):
        extra = list(track_b[len(sel_b) : len(sel_b) + rem])
        sel_b.extend(extra)
    return sel_a + sel_b


def _collect_filtered_mpnn_candidates(
    run_dir: Path,
    dry: Mapping[str, Any],
    *,
    gal3_msa_json: Path,
    seed: int,
    stage0_max_cands: int = 36,
) -> list[dict[str, Any]]:
    """Collect, filter, and emit Stage 0 apo AF3 JSONs from existing RFD3/MPNN outputs on disk."""
    apo_dir = run_dir / "af3_stage0_apo_inputs"
    apo_dir.mkdir(parents=True, exist_ok=True)
    tc_all_seqs: list[dict[str, Any]] = []
    ta_all_seqs: list[dict[str, Any]] = []
    funnel = {
        "track_c_bbs": 0,
        "track_c_mpnn_raw": 0,
        "track_c_pass_filter": 0,
        "track_a_bbs": 0,
        "track_a_mpnn_raw": 0,
        "track_a_pass_filter": 0,
    }

    for job in dry["track_c_jobs"]:
        r_out = Path(job["rfd3_cmd"][3].split("=", 1)[1])
        bbs = collect_and_gunzip_rfd3_backbones(r_out)
        funnel["track_c_bbs"] += len(bbs)
        for b_i, bb_cif in enumerate(bbs, start=1):
            bb_id = f"{job['design_name']}_bb{b_i:02d}"
            m_pdb = run_dir / "mpnn_in" / f"{bb_id}.pdb"
            b_len = write_rfd3_to_mpnn_pdb(bb_cif, m_pdb) if not m_pdb.exists() else structure.load_structure(
                m_pdb, target_chain="A", binder_chain="B", glycan_chain_ids=None
            ).all_chains["B"].n_res
            fa_p = run_dir / "mpnn_out" / bb_id / "seqs" / f"{bb_id}.fa"
            funnel["track_c_mpnn_raw"] += len(_parse_mpnn_fasta_chain_b(fa_p, binder_len=b_len))
            seqs = filter_track_c_mpnn_sequences(m_pdb, fa_p, binder_len=b_len, max_keep=4)
            funnel["track_c_pass_filter"] += len(seqs)
            for srec in seqs:
                cid = f"{bb_id}_id{srec['mpnn_id']:02d}"
                tc_all_seqs.append(
                    {"cand_id": cid, "bb_id": bb_id, "track": "track_c_real", **srec, "bb_cif": str(bb_cif)}
                )

    for job in dry["track_a_jobs"]:
        r_out = Path(job["rfd3_cmd"][3].split("=", 1)[1])
        bbs = collect_and_gunzip_rfd3_backbones(r_out)
        funnel["track_a_bbs"] += len(bbs)
        loop_mode = str(job["loop_mode"])
        for b_i, bb_cif in enumerate(bbs, start=1):
            bb_id = f"{job['design_name']}_bb{b_i:02d}"
            bb_json = bb_cif.with_suffix(".json")
            fix_info = extract_track_a_fixed_and_pocket_resids(bb_json, loop_mode)
            fa_p = run_dir / "mpnn_out" / bb_id / "seqs" / f"{bb_id}.fa"
            seqs = filter_track_a_mpnn_sequences(
                fa_p,
                loop_replacements=fix_info["loop_replacements"],
                gal3_msa_json=gal3_msa_json,
                max_keep=4,
            )
            funnel["track_a_mpnn_raw"] += int(WAVE14C_GATES["mpnn_samples_per_bb"]) if fa_p.exists() else 0
            funnel["track_a_pass_filter"] += len(seqs)
            for srec in seqs:
                cid = f"{bb_id}_id{srec['mpnn_id']:02d}"
                ta_all_seqs.append(
                    {"cand_id": cid, "bb_id": bb_id, "track": "track_a_real", **srec, "bb_cif": str(bb_cif)}
                )

    tc_all_seqs.sort(key=lambda r: (-int(r["n_wy_near_gal"]), -float(r["mpnn_conf"])))
    ta_all_seqs.sort(key=lambda r: -float(r["mpnn_conf"]))
    tc_div = _round_robin_by_backbone(tc_all_seqs, WAVE14C_GATES["track_c_top_k_apo"])
    ta_div = _round_robin_by_backbone(ta_all_seqs, WAVE14C_GATES["track_a_top_k_apo"])
    candidates = _balance_two_tracks(tc_div, ta_div, stage0_max_cands)

    (run_dir / "mpnn_filter_funnel.json").write_text(json.dumps(funnel, indent=2) + "\n", encoding="utf-8")
    for c in candidates:
        apo_p = apo_dir / c["track"] / f"{c['cand_id']}_apo.json"
        apo_p.parent.mkdir(parents=True, exist_ok=True)
        if not apo_p.exists():
            apo_pl = build_stage0_apo_af3_json(
                c["cand_id"], c["sequence"], unpaired_msa=c.get("unpairedMsa"), seed=seed
            )
            apo_p.write_text(json.dumps(apo_pl, indent=2) + "\n", encoding="utf-8")
        c["apo_json"] = str(apo_p)
    return candidates


def _load_resumed_mpnn_candidates(
    run_dir: Path,
    dry: Mapping[str, Any],
    *,
    gal3_msa_json: Path,
    seed: int,
    stage0_max_cands: int = 36,
) -> list[dict[str, Any]]:
    """Reload MPNN candidates from existing manifest or reconstruct from disk on `.done_ligandmpnn` resume."""
    manifest_p = run_dir / "wave14c_rfd3_manifest.json"
    if manifest_p.exists():
        prev = json.loads(manifest_p.read_text(encoding="utf-8"))
        prev_cands = list(prev.get("candidates") or [])
        if prev_cands:
            return prev_cands
    return _collect_filtered_mpnn_candidates(
        run_dir, dry, gal3_msa_json=gal3_msa_json, seed=seed, stage0_max_cands=stage0_max_cands
    )


def run_wave14c_rfd3_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    """Execute resumable Wave 14C Track C-Real + Track A-Real RFD3 -> LigandMPNN -> Stage 0 Apo prep."""
    run_dir: Path = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    dry = run_dry_check(
        out_dir=run_dir,
        full_bare_cif=args.full_bare_cif,
        lectin_dir=args.lectin_dir,
        gal3_msa_json=args.gal3_msa_json,
        seed=args.seed,
    )

    gpu_lock_path: Path = args.gpu_lock_path
    gpu_lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_mode = fcntl.LOCK_SH if os.environ.get("ALLOW_COEXIST_MD") == "1" else fcntl.LOCK_EX

    # Stage 1: RFD3 Backbone Diffusion (Track C + Track A)
    done_rfd3 = run_dir / ".done_rfd3"
    if args.force or not done_rfd3.exists():
        st_u = _utc_now()
        t0 = time.time()
        with gpu_lock_path.open("a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), lock_mode | fcntl.LOCK_NB)
            try:
                for job in dry["track_c_jobs"] + dry["track_a_jobs"]:
                    r_out = Path(job["rfd3_cmd"][3].split("=", 1)[1])
                    r_out.mkdir(parents=True, exist_ok=True)
                    _run_subprocess(job["rfd3_cmd"], log_path=run_dir / "logs" / f"rfd3_{job['design_name']}.log")
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        done_rfd3.write_text(_utc_now() + "\n", encoding="utf-8")
        _append_timing(run_dir, "rfd3_diffusion", st_u, _utc_now(), time.time() - t0)

    # Stage 2: LigandMPNN --omit_AA CP (12 samples/bb, softened S/T/E bias) + Stage 0 Apo AF3 JSON Emission
    done_mpnn = run_dir / ".done_ligandmpnn"
    mpnn_n = int(WAVE14C_GATES["mpnn_samples_per_bb"])
    if args.force or not done_mpnn.exists():
        st_u = _utc_now()
        t0 = time.time()
        with gpu_lock_path.open("a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), lock_mode | fcntl.LOCK_NB)
            try:
                for job in dry["track_c_jobs"]:
                    r_out = Path(job["rfd3_cmd"][3].split("=", 1)[1])
                    bbs = collect_and_gunzip_rfd3_backbones(r_out)
                    for b_i, bb_cif in enumerate(bbs, start=1):
                        bb_id = f"{job['design_name']}_bb{b_i:02d}"
                        m_pdb = run_dir / "mpnn_in" / f"{bb_id}.pdb"
                        write_rfd3_to_mpnn_pdb(bb_cif, m_pdb)
                        m_out = run_dir / "mpnn_out" / bb_id
                        m_cmd = w14b.build_wave14b_ligandmpnn_cmd(
                            pdb_path=m_pdb,
                            out_folder=m_out,
                            chains_to_design=("B",),
                            seed=args.seed + b_i,
                            n_samples=mpnn_n,
                            batch_size=mpnn_n,
                            bias_aa=WAVE14C_MPNN_BIAS_AA,
                        )
                        _run_subprocess(m_cmd, cwd=w14b.WORK_MPNN_DIR, log_path=run_dir / "logs" / f"mpnn_{bb_id}.log")

                for job in dry["track_a_jobs"]:
                    r_out = Path(job["rfd3_cmd"][3].split("=", 1)[1])
                    bbs = collect_and_gunzip_rfd3_backbones(r_out)
                    loop_mode = str(job["loop_mode"])
                    for b_i, bb_cif in enumerate(bbs, start=1):
                        bb_id = f"{job['design_name']}_bb{b_i:02d}"
                        bb_json = bb_cif.with_suffix(".json")
                        fix_info = extract_track_a_fixed_and_pocket_resids(bb_json, loop_mode)
                        m_pdb = run_dir / "mpnn_in" / f"{bb_id}.pdb"
                        write_rfd3_to_mpnn_pdb(bb_cif, m_pdb)
                        m_out = run_dir / "mpnn_out" / bb_id
                        m_cmd = w14b.build_wave14b_ligandmpnn_cmd(
                            pdb_path=m_pdb,
                            out_folder=m_out,
                            chains_to_design=("B",),
                            fixed_residues=fix_info["fixed_tokens"],
                            seed=args.seed + 100 + b_i,
                            n_samples=mpnn_n,
                            batch_size=mpnn_n,
                            bias_aa=WAVE14C_MPNN_BIAS_AA,
                        )
                        _run_subprocess(m_cmd, cwd=w14b.WORK_MPNN_DIR, log_path=run_dir / "logs" / f"mpnn_{bb_id}.log")
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

        stage0_cap = int(getattr(args, "stage0_max_cands", 36))
        candidates = _collect_filtered_mpnn_candidates(
            run_dir, dry, gal3_msa_json=args.gal3_msa_json, seed=args.seed, stage0_max_cands=stage0_cap
        )
        done_mpnn.write_text(_utc_now() + "\n", encoding="utf-8")
        _append_timing(run_dir, "ligandmpnn_and_apo_prep", st_u, _utc_now(), time.time() - t0)
    else:
        stage0_cap = int(getattr(args, "stage0_max_cands", 36))
        candidates = _load_resumed_mpnn_candidates(
            run_dir, dry, gal3_msa_json=args.gal3_msa_json, seed=args.seed, stage0_max_cands=stage0_cap
        )

    manifest = {
        "completed_utc": _utc_now(),
        "dry_check": dry,
        "n_stage0_apo_candidates": len(candidates),
        "candidates": candidates,
    }
    (run_dir / "wave14c_rfd3_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (run_dir / ".done_wave14c_prep").write_text(_utc_now() + "\n", encoding="utf-8")
    return manifest


def build_af3_batch_cmd(
    *,
    input_dir: Path,
    output_dir: Path,
    af3_py: Path = WORK_AF3_PY,
    af3_dir: Path = WORK_AF3_DIR,
    model_dir: Path = WORK_AF3_MODEL_DIR,
    db_dir: Path = WORK_AF3_DB_DIR,
    jax_cache_dir: Path = WORK_JAX_CACHE_DIR,
    num_recycles: int = 3,
    num_diffusion_samples: int = 1,
    num_seeds: int | None = None,
    buckets: str | None = None,
) -> list[str]:
    """Build database-free AF3 batch CLI matching `work` (`run_alphafold.py --run_data_pipeline=false`)."""
    cmd = [
        str(af3_py),
        str(af3_dir / "run_alphafold.py"),
        f"--input_dir={input_dir}",
        f"--output_dir={output_dir}",
        f"--model_dir={model_dir}",
        f"--db_dir={db_dir}",
        f"--jax_compilation_cache_dir={jax_cache_dir}",
        "--run_data_pipeline=false",
        "--resolve_msa_overlaps=false",
        "--force_output_dir=true",
        f"--num_recycles={int(num_recycles)}",
        f"--num_diffusion_samples={int(num_diffusion_samples)}",
    ]
    if num_seeds is not None:
        cmd.append(f"--num_seeds={int(num_seeds)}")
    if buckets:
        cmd.append(f"--buckets={buckets}")
    return cmd


def collect_af3_apo_metrics(
    af3_out_dir: Path,
    candidates: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, float]]:
    """Read AF3 Stage 0 apo `pTM` and mean `pLDDT` per candidate from `af3_out_dir`."""
    metrics: dict[str, dict[str, float]] = {}
    for c in candidates:
        cid = str(c["cand_id"])
        job_name = f"{cid}_apo".lower()
        cand_dirs = [af3_out_dir / job_name, af3_out_dir / f"{cid}_apo"]
        sum_p = next((d / f"{d.name}_summary_confidences.json" for d in cand_dirs if (d / f"{d.name}_summary_confidences.json").exists()), None)
        if sum_p is None:
            continue
        sum_d = json.loads(sum_p.read_text(encoding="utf-8"))
        conf_p = sum_p.with_name(sum_p.name.replace("_summary_confidences.json", "_confidences.json"))
        plddt_mean = 0.0
        if conf_p.exists():
            atom_plddts = json.loads(conf_p.read_text(encoding="utf-8")).get("atom_plddts") or []
            if atom_plddts:
                plddt_mean = float(np.mean(atom_plddts))
        metrics[cid] = {"apo_ptm": float(sum_d.get("ptm", 0.0)), "apo_plddt": plddt_mean}
    return metrics


def build_af3_env_extra(base_path: str | None = None) -> dict[str, str]:
    """Build AF3 runtime environment prepending `/opt/soft/anaconda3/envs/af3/bin` to `PATH` for `ptxas`/`hmmalign`."""
    cur_path = os.environ.get("PATH", "") if base_path is None else base_path
    af3_bin = str(WORK_AF3_PY.parent)
    new_path = f"{af3_bin}:{cur_path}" if cur_path else af3_bin
    return {
        "PATH": new_path,
        "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        "TMPDIR": "<DATA_ROOT>/tmp",
    }


def _run_af3_dir_with_gpu_lock(
    input_dir: Path,
    output_dir: Path,
    *,
    gpu_lock_path: Path,
    log_path: Path,
    num_recycles: int = 3,
    num_diffusion_samples: int = 1,
    num_seeds: int | None = None,
    buckets: str | None = None,
) -> None:
    cmd = build_af3_batch_cmd(
        input_dir=input_dir,
        output_dir=output_dir,
        num_recycles=num_recycles,
        num_diffusion_samples=num_diffusion_samples,
        num_seeds=num_seeds,
        buckets=buckets,
    )
    gpu_lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_mode = fcntl.LOCK_SH if os.environ.get("ALLOW_COEXIST_MD") == "1" else fcntl.LOCK_EX
    env_extra = build_af3_env_extra()
    output_dir.mkdir(parents=True, exist_ok=True)
    with gpu_lock_path.open("a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), lock_mode | fcntl.LOCK_NB)
        try:
            _run_subprocess(cmd, log_path=log_path, env_extra=env_extra)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def build_stage1_homodimer_af3_json(
    cand: Mapping[str, Any],
    *,
    seed: int = 101,
) -> dict[str, Any]:
    """Build `2x` apo homodimer AF3 JSON (`B` + `C`) to enforce domain-swap gate (`ipSAE<0.30, ipTM<0.25`)."""
    cid = str(cand["cand_id"])
    b_seq = str(
        cand.get("sequence") or (cand.get("binder_chains") or [{}])[0].get("sequence", "")
    ).strip().upper()
    raw_msa = cand.get("unpairedMsa") or (cand.get("binder_chains") or [{}])[0].get("unpairedMsa")
    b_msa = str(raw_msa) if raw_msa else f">B\n{b_seq}\n"
    return w14b.build_wave14b_af3_json(
        name=f"{cid}_apo_hd",
        target_info=None,
        binder_chains=[
            {"chain_id": "B", "sequence": b_seq, "unpairedMsa": b_msa},
            {"chain_id": "C", "sequence": b_seq, "unpairedMsa": b_msa},
        ],
        glycoform=None,
        n_ca2_ions=0,
        seed=seed,
    )


def score_stage1_homodimer_result(
    summary_json: Path,
    confidences_json: Path | None = None,
) -> dict[str, Any]:
    """Score `2x` apo homodimer (`ipSAE_min < 0.30` and `ipTM < 0.25`)."""
    sum_d = json.loads(summary_json.read_text(encoding="utf-8"))
    mat = sum_d.get("chain_pair_iptm") or []
    hd_iptm = float(mat[0][1]) if len(mat) >= 2 and len(mat[0]) >= 2 and mat[0][1] is not None else float(sum_d.get("iptm", 0.0))
    hd_ipsae = 0.0
    if confidences_json is not None and confidences_json.exists():
        conf_d = json.loads(confidences_json.read_text(encoding="utf-8"))
        pae = conf_d.get("pae")
        t_cids = conf_d.get("token_chain_ids")
        if pae is not None and t_cids is not None and len(set(t_cids)) >= 2:
            c_pair = sorted(set(str(c) for c in t_cids))
            hd_ipsae = float(
                scoring.compute_ipsae_min(
                    np.asarray(pae, dtype=np.float64),
                    t_cids,
                    target_chain=c_pair[0],
                    binder_chain=c_pair[1],
                )["ipsae_min"]
            )
    hd_pass = bool(hd_ipsae < 0.30 and hd_iptm < 0.25)
    return {
        "homodimer_iptm": round(hd_iptm, 4),
        "homodimer_ipsae_min": round(hd_ipsae, 4),
        "homodimer_pass": hd_pass,
    }


def run_stage0_apo_gate(args: argparse.Namespace) -> dict[str, Any]:
    """Run AF3 Stage 0 `apo` gate (`pTM>=0.80, pLDDT>=82`) and emit Stage 1 holo/bare AF3 JSONs."""
    run_dir: Path = args.run_dir
    manifest = json.loads((run_dir / "wave14c_rfd3_manifest.json").read_text(encoding="utf-8"))
    candidates = list(manifest.get("candidates") or [])
    if not candidates:
        raise RuntimeError(f"No candidates in {run_dir / 'wave14c_rfd3_manifest.json'}")

    flat_in = run_dir / "af3_stage0_apo_batch"
    flat_in.mkdir(parents=True, exist_ok=True)
    for c in candidates:
        src = Path(c["apo_json"])
        dst = flat_in / src.name
        if not dst.exists():
            dst.write_bytes(src.read_bytes())

    apo_out = run_dir / "af3_stage0_apo_out"
    done_s0 = run_dir / ".done_stage0_apo"
    if args.force or not done_s0.exists():
        st_u = _utc_now()
        t0 = time.time()
        _run_af3_dir_with_gpu_lock(
            flat_in,
            apo_out,
            gpu_lock_path=args.gpu_lock_path,
            log_path=run_dir / "logs" / "af3_stage0_apo.log",
            num_recycles=3,
            num_diffusion_samples=1,
            buckets="256,512",
        )
        done_s0.write_text(_utc_now() + "\n", encoding="utf-8")
        _append_timing(run_dir, "stage0_apo_af3", st_u, _utc_now(), time.time() - t0)

    apo_metrics = collect_af3_apo_metrics(apo_out, candidates)
    all_passed = filter_wave14c_stage0_apo_candidates(candidates, apo_metrics)
    all_passed.sort(
        key=lambda r: (-(float(r["apo_ptm"]) + 0.01 * float(r["apo_plddt"])), -float(r.get("mpnn_conf", 0.0)))
    )
    stage1_cap = int(getattr(args, "stage1_max_cands", 24))
    tc_pass = [p for p in all_passed if p.get("track") == "track_c_real"]
    ta_pass = [p for p in all_passed if p.get("track") == "track_a_real"]
    passed = _balance_two_tracks(tc_pass, ta_pass, stage1_cap)

    t_info = w14b.load_verified_s4s5_8ser_target(full_bare_cif=args.full_bare_cif)
    st1_pos_dir = run_dir / "af3_stage1_pos_inputs"
    st1_bare_dir = run_dir / "af3_stage1_bare_inputs"
    st1_dir = run_dir / "af3_stage1_inputs"
    for d in (st1_pos_dir, st1_bare_dir, st1_dir):
        d.mkdir(parents=True, exist_ok=True)
    for p in passed:
        cid = str(p["cand_id"])
        holo_pl = build_stage1_holo_af3_json(p, target_info=t_info, glycoform="A3G3F", seed=args.seed)
        bare_pl = build_stage1_holo_af3_json(p, target_info=t_info, glycoform=None, seed=args.seed)
        holo_txt = json.dumps(holo_pl, indent=2) + "\n"
        bare_txt = json.dumps(bare_pl, indent=2) + "\n"
        holo_p = st1_pos_dir / f"{cid}_pos_n624_a3g3f.json"
        bare_p = st1_bare_dir / f"{cid}_bare_s4s5.json"
        holo_p.write_text(holo_txt, encoding="utf-8")
        bare_p.write_text(bare_txt, encoding="utf-8")
        (st1_dir / holo_p.name).write_text(holo_txt, encoding="utf-8")
        p["stage1_pos_json"] = str(holo_p)
        p["stage1_bare_json"] = str(bare_p)

    out_rep = {
        "completed_utc": _utc_now(),
        "n_candidates": len(candidates),
        "n_stage0_passed_all": len(all_passed),
        "n_stage0_passed": len(passed),
        "passed_all": all_passed,
        "passed": passed,
    }
    (run_dir / "wave14c_stage0_passed.json").write_text(json.dumps(out_rep, indent=2) + "\n", encoding="utf-8")
    return out_rep


def run_stage1_holo_screen(args: argparse.Namespace) -> dict[str, Any]:
    """Run AF3 Stage 1 `pos_n624_a3g3f` triage (2 samples) -> expand winners to 5 seeds + bare + 2x homodimer."""
    run_dir: Path = args.run_dir
    s0_rep = json.loads((run_dir / "wave14c_stage0_passed.json").read_text(encoding="utf-8"))
    passed = list(s0_rep.get("passed") or [])
    if not passed:
        rep = {
            "completed_utc": _utc_now(),
            "status": "ZERO_STAGE0_PASSERS",
            "n_scored": 0,
            "n_pass_3gal": 0,
            "n_pass_ge2gal": 0,
            "scored": [],
        }
        (run_dir / "wave14c_stage1_scored.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        return rep

    st1_pos_in = run_dir / "af3_stage1_pos_inputs"
    if not st1_pos_in.exists():
        st1_pos_in = run_dir / "af3_stage1_inputs"
    st1_out = run_dir / "af3_stage1_out"
    done_s1 = run_dir / ".done_stage1_holo"
    triage_samples = int(getattr(args, "stage1_samples", 2))
    if args.force or not done_s1.exists():
        st_u = _utc_now()
        t0 = time.time()
        _run_af3_dir_with_gpu_lock(
            st1_pos_in,
            st1_out,
            gpu_lock_path=args.gpu_lock_path,
            log_path=run_dir / "logs" / "af3_stage1_holo.log",
            num_recycles=5,
            num_diffusion_samples=triage_samples,
            buckets="512,768,1024",
        )
        done_s1.write_text(_utc_now() + "\n", encoding="utf-8")
        _append_timing(run_dir, "stage1_holo_af3", st_u, _utc_now(), time.time() - t0)

    fb_cif = w14.resolve_full_bare_cif(args.full_bare_cif)
    fb_map = structure.load_full_bare_steric_map(fb_cif)

    scored: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {str(p["cand_id"]): p for p in passed}
    for p in passed:
        cid = str(p["cand_id"])
        pos_name = f"{cid}_pos_n624_a3g3f".lower()
        cand_dir = st1_out / pos_name
        pos_cif = cand_dir / f"{pos_name}_model.cif"
        sum_p = cand_dir / f"{pos_name}_summary_confidences.json"
        conf_p = cand_dir / f"{pos_name}_confidences.json"
        if not pos_cif.exists() or not sum_p.exists():
            continue
        pos_json = json.loads(Path(p["stage1_pos_json"]).read_text(encoding="utf-8"))
        sc = cs5.score_5state_af3_result(
            pos_cif,
            sum_p,
            confidences_json=conf_p if conf_p.exists() else None,
            af3_json=pos_json,
            binder_chains=("B",),
            full_bare_map=fb_map,
        )
        af3_conf = w14b.extract_af3_confidence_metrics(
            sum_p, conf_p if conf_p.exists() else None, binder_chains=("B",)
        )
        fallback_pass = bool(
            int(sc["n_gals_engaged_c45"]) >= 2
            and int(sc["full_bare_clash_3A"]) == 0
            and int(sc["core_fuc_c45"]) == 0
            and float(sc["core_fuc_stem_bsa_pct"]) < 20.0
        )
        strict_3gal = bool(
            fallback_pass
            and int(sc["n_gals_engaged_c45"]) == 3
            and int(sc["n_gals_o34_33A"]) >= 2
            and int(sc["ch_pi_trp_tyr_43A"]) >= 2
        )
        scored.append(
            {
                "cand_id": cid,
                "track": p["track"],
                "apo_ptm": p.get("apo_ptm"),
                "apo_plddt": p.get("apo_plddt"),
                "model_cif": str(pos_cif),
                **af3_conf,
                **sc,
                "stage1_fallback_2gal_pass": fallback_pass,
                "stage1_target_3gal_strict": strict_3gal,
            }
        )

    scored.sort(
        key=lambda r: (
            -int(bool(r["stage1_target_3gal_strict"])),
            -int(bool(r["stage1_fallback_2gal_pass"])),
            -int(r.get("n_gals_engaged_c45", 0)),
            -float(r.get("gal_iptm_mean", 0.0)),
            int(r.get("full_bare_clash_3A", 999)),
        )
    )

    winners = [r for r in scored if r["stage1_fallback_2gal_pass"]][: int(getattr(args, "expand_top_k", 6))]
    expanded: list[dict[str, Any]] = []
    if winners and not bool(getattr(args, "skip_expand", False)):
        exp_in = run_dir / "af3_stage1_expand_inputs"
        exp_out = run_dir / "af3_stage1_expand_out"
        hd_in = run_dir / "af3_stage1_homodimer_inputs"
        hd_out = run_dir / "af3_stage1_homodimer_out"
        for d in (exp_in, exp_out, hd_in, hd_out):
            d.mkdir(parents=True, exist_ok=True)
        for w in winners:
            cid = str(w["cand_id"])
            p = by_id[cid]
            shutil.copy2(p["stage1_pos_json"], exp_in / Path(p["stage1_pos_json"]).name)
            if Path(p["stage1_bare_json"]).exists():
                shutil.copy2(p["stage1_bare_json"], exp_in / Path(p["stage1_bare_json"]).name)
            hd_pl = build_stage1_homodimer_af3_json(p, seed=args.seed)
            (hd_in / f"{cid}_apo_hd.json").write_text(json.dumps(hd_pl, indent=2) + "\n", encoding="utf-8")

        done_exp = run_dir / ".done_stage1_expand"
        if args.force or not done_exp.exists():
            st_u = _utc_now()
            t0 = time.time()
            _run_af3_dir_with_gpu_lock(
                exp_in,
                exp_out,
                gpu_lock_path=args.gpu_lock_path,
                log_path=run_dir / "logs" / "af3_stage1_expand.log",
                num_recycles=5,
                num_diffusion_samples=1,
                num_seeds=5,
                buckets="512,768,1024",
            )
            _run_af3_dir_with_gpu_lock(
                hd_in,
                hd_out,
                gpu_lock_path=args.gpu_lock_path,
                log_path=run_dir / "logs" / "af3_stage1_homodimer.log",
                num_recycles=3,
                num_diffusion_samples=1,
                buckets="256,512",
            )
            done_exp.write_text(_utc_now() + "\n", encoding="utf-8")
            _append_timing(run_dir, "stage1_expand_5seed_hd", st_u, _utc_now(), time.time() - t0)

        for w in winners:
            cid = str(w["cand_id"])
            p = by_id[cid]
            pos_name = f"{cid}_pos_n624_a3g3f".lower()
            bare_name = f"{cid}_bare_s4s5".lower()
            hd_name = f"{cid}_apo_hd".lower()
            pos_cif_5 = exp_out / pos_name / f"{pos_name}_model.cif"
            pos_sum_5 = exp_out / pos_name / f"{pos_name}_summary_confidences.json"
            pos_conf_5 = exp_out / pos_name / f"{pos_name}_confidences.json"
            bare_sum_5 = exp_out / bare_name / f"{bare_name}_summary_confidences.json"
            hd_sum = hd_out / hd_name / f"{hd_name}_summary_confidences.json"
            hd_conf = hd_out / hd_name / f"{hd_name}_confidences.json"
            pos_json = json.loads(Path(p["stage1_pos_json"]).read_text(encoding="utf-8"))
            sc5 = (
                cs5.score_5state_af3_result(
                    pos_cif_5,
                    pos_sum_5,
                    confidences_json=pos_conf_5 if pos_conf_5.exists() else None,
                    af3_json=pos_json,
                    binder_chains=("B",),
                    full_bare_map=fb_map,
                )
                if pos_cif_5.exists() and pos_sum_5.exists()
                else {}
            )
            hd_res = (
                score_stage1_homodimer_result(hd_sum, hd_conf if hd_conf.exists() else None)
                if hd_sum.exists()
                else {}
            )
            bare_iptm = float(json.loads(bare_sum_5.read_text(encoding="utf-8")).get("iptm", 0.0)) if bare_sum_5.exists() else None
            expanded.append(
                {
                    "cand_id": cid,
                    "track": w["track"],
                    "pos_5seed": sc5,
                    "bare_5seed_iptm": bare_iptm,
                    **hd_res,
                }
            )

    rep = {
        "completed_utc": _utc_now(),
        "status": "OK",
        "n_scored": len(scored),
        "n_pass_3gal_strict": sum(1 for r in scored if r["stage1_target_3gal_strict"]),
        "n_pass_ge2gal_fallback": sum(1 for r in scored if r["stage1_fallback_2gal_pass"]),
        "scored": scored,
        "expanded_5seed_and_homodimer": expanded,
    }
    (run_dir / "wave14c_stage1_scored.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 14C Real RFD3 + LigandMPNN + Stage 0/1 AF3 Driver.")
    ap.add_argument("--dry-check", action="store_true", help="CPU-only prep & RFD3 CIF/spec validation.")
    ap.add_argument("--run", action="store_true", help="Execute RFD3 + LigandMPNN + Stage 0 apo prep on work GPU.")
    ap.add_argument("--run-stage0", action="store_true", help="Run AF3 Stage 0 apo gate and emit Stage 1 holo JSONs.")
    ap.add_argument("--run-stage1", action="store_true", help="Run AF3 Stage 1 holo + bare screen on Stage 0 passers.")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_DRY_OUT_DIR)
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--full-bare-cif", type=Path, default=None)
    ap.add_argument("--lectin-dir", type=Path, default=w14b.DEFAULT_LECTIN_DIR)
    ap.add_argument("--gal3-msa-json", type=Path, default=w14b.DEFAULT_GAL3C_MSA_JSON)
    ap.add_argument("--gpu-lock-path", type=Path, default=DEFAULT_GPU_LOCK_PATH)
    ap.add_argument("--stage0-max-cands", type=int, default=36)
    ap.add_argument("--stage1-max-cands", type=int, default=24)
    ap.add_argument("--stage1-samples", type=int, default=2)
    ap.add_argument("--expand-top-k", type=int, default=6)
    ap.add_argument("--skip-expand", action="store_true")
    ap.add_argument("--seed", type=int, default=20261410)
    args = ap.parse_args()

    if args.dry_check:
        rep = run_dry_check(
            out_dir=args.out_dir,
            full_bare_cif=args.full_bare_cif,
            lectin_dir=args.lectin_dir,
            gal3_msa_json=args.gal3_msa_json,
            seed=args.seed,
        )
        print(
            f"[{_utc_now()}] Wave 14C RFD3 dry-check PASS: "
            f"track_c_jobs={len(rep['track_c_jobs'])} track_a_jobs={len(rep['track_a_jobs'])} "
            f"-> {args.out_dir / 'wave14c_rfd3_dry_check.json'}"
        )
        return 0
    if args.run:
        run_wave14c_rfd3_pipeline(args)
        if args.run_stage0:
            run_stage0_apo_gate(args)
        if args.run_stage1:
            run_stage1_holo_screen(args)
        return 0
    if args.run_stage0:
        run_stage0_apo_gate(args)
        if args.run_stage1:
            run_stage1_holo_screen(args)
        return 0
    if args.run_stage1:
        run_stage1_holo_screen(args)
        return 0
    ap.error("Specify --dry-check, --run, --run-stage0, or --run-stage1")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
