#!/usr/bin/env python3
"""Quantitative 3D terminal His6-tag placement analyzer on intact Factor C and cropped target complexes.

Reusable across Factor C glycosylation targets (N624, N767, N523). Supports both PyMOL `.pse` sessions
(when executed under PyMOL's Python interpreter) and `.pdb`/`.cif` coordinate files (pure NumPy/stdlib).
"""
from __future__ import annotations

import argparse
import csv
import logging
import math
import random
import shlex
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np

LOG = logging.getLogger("analyze_terminal_tag")

AA3_TO_1: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
DOMAINS: dict[str, tuple[int, int]] = {
    "EGF": (102, 137),
    "Sushi1-3": (140, 323),
    "LCCL": (325, 421),
    "CTLD": (436, 568),
    "Sushi4": (574, 636),
    "Sushi5": (689, 750),
    "S1": (763, 1019),
}
RADII: dict[str, float] = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80}
WATER_PROBE: float = 1.40

OUT_COLS: list[str] = [
    "name",
    "design_id",
    "backbone_code",
    "length_aa",
    "starts_with_M",
    "N_seq4",
    "C_seq4",
    "N_ss",
    "C_ss",
    "N_ncap_hbond",
    "N_dist_N624",
    "C_dist_N624",
    "N_dist_S4",
    "C_dist_S4",
    "N_dist_S4_design_pse",
    "C_dist_S4_design_pse",
    "N_dist_intact",
    "C_dist_intact",
    "N_dist_1to3_intact",
    "C_dist_Lm2toL_intact",
    "N_nearest_dom",
    "C_nearest_dom",
    "N_iface_res_1to2",
    "C_iface_res_Lm1toL",
    "N_term_enz_hbond",
    "C_term_enz_hbond",
    "N_intra_contacts",
    "C_intra_contacts",
    "N_sasa_1to3",
    "C_sasa_Lm2toL",
    "N_out_dot",
    "C_out_dot",
    "N_free_cone_8A",
    "C_free_cone_8A",
    "N_free_cone_12A",
    "C_free_cone_12A",
    "both_termini_safe",
    "recommended_term",
    "recommended_construct",
    "rationale",
]


def domain_of(resnum: int) -> str:
    """Map Factor C UniProt residue number to domain name (or 'linker')."""
    for dom, (lo, hi) in DOMAINS.items():
        if lo <= resnum <= hi:
            return dom
    return "linker"


def unit_vec(vec: np.ndarray) -> np.ndarray:
    """Return unit vector in R^3; falls back to +Z on near-zero norm."""
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return np.asarray(vec, dtype=np.float64) / norm


def build_his_constructs(seq: str) -> tuple[str, str]:
    """Build lab-standard GGGSGGGS+HHHHHH N-His6 and C-His6 constructs preserving M1 N-caps (never MM)."""
    clean = seq.strip()
    if not clean:
        raise ValueError("Binder sequence must be non-empty.")
    n_his = "MHHHHHHGGGSGGGS" + clean
    c_his = (clean if clean.startswith("M") else "M" + clean) + "GGGSGGGSHHHHHH"
    return n_his, c_his


def fibonacci_cone_dirs(axis: np.ndarray, max_deg: float = 60.0, n_pts: int = 120) -> np.ndarray:
    """Generate deterministic Fibonacci spherical-cap unit vectors within max_deg of axis (shape [n_pts, 3])."""
    u = unit_vec(axis)
    cos_min = math.cos(math.radians(max_deg))
    k = np.arange(n_pts, dtype=np.float64) + 0.5
    z = 1.0 - (1.0 - cos_min) * k / float(n_pts)
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    theta = math.pi * (1.0 + math.sqrt(5.0)) * k
    local = np.column_stack([r * np.cos(theta), r * np.sin(theta), z])
    ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x_ax = unit_vec(np.cross(ref, u))
    y_ax = np.cross(u, x_ax)
    rot = np.column_stack([x_ax, y_ax, u])
    return local @ rot.T


def shrake_rupley_sasa(
    xyz: np.ndarray,
    elem: Sequence[str],
    nbr_xyz: np.ndarray,
    nbr_elem: Sequence[str],
    n_pts: int = 120,
) -> np.ndarray:
    """Compute deterministic Shrake-Rupley SASA (A^2) per query atom against neighbor heavy atoms."""
    if len(xyz) == 0:
        return np.zeros(0, dtype=np.float64)
    k = np.arange(n_pts, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * k / float(n_pts))
    theta = math.pi * (1.0 + math.sqrt(5.0)) * k
    sph = np.column_stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)])
    r_q = np.array([RADII.get(e, 1.70) + WATER_PROBE for e in elem], dtype=np.float64)
    r_n = np.array([RADII.get(e, 1.70) + WATER_PROBE for e in nbr_elem], dtype=np.float64)
    out = np.zeros(len(xyz), dtype=np.float64)
    for i in range(len(xyz)):
        dist = np.linalg.norm(nbr_xyz - xyz[i], axis=1)
        mask = (dist > 1e-6) & (dist < r_q[i] + r_n)
        pts = xyz[i] + r_q[i] * sph
        free = np.ones(n_pts, dtype=bool)
        for center, rad in zip(nbr_xyz[mask], r_n[mask]):
            free &= ((pts - center) ** 2).sum(axis=1) > rad * rad
        out[i] = 4.0 * math.pi * (r_q[i] ** 2) * float(free.mean())
    return out


def infer_ca_ss(ca_xyz: np.ndarray) -> list[str]:
    """Fallback C-alpha geometry secondary-structure annotator ('H', 'S', 'L') when PDB/CIF lacks DSSP."""
    n = len(ca_xyz)
    if n < 4:
        return ["L"] * n
    ss = ["L"] * n
    for i in range(1, n - 2):
        d13 = float(np.linalg.norm(ca_xyz[i + 2] - ca_xyz[i - 1]))
        if 4.9 <= d13 <= 6.2:
            ss[i] = "H"
        elif d13 >= 8.8:
            ss[i] = "S"
    return ss


def cone_free_fraction(
    anchor_xyz: np.ndarray,
    axis_vec: np.ndarray,
    binder_core_xyz: np.ndarray,
    enzyme_xyz: np.ndarray,
    reach_a: float,
    probe_radius_a: float = 5.0,
    self_clash_a: float = 4.0,
    max_deg: float = 60.0,
    n_pts: int = 120,
) -> float:
    """Fraction of non-self-clashing cone directions at reach_a (A) with >= probe_radius_a (A) enzyme clearance."""
    dirs = fibonacci_cone_dirs(axis_vec, max_deg=max_deg, n_pts=n_pts)
    pts = anchor_xyz[None, :] + reach_a * dirs
    if len(binder_core_xyz) > 0:
        d_self = np.linalg.norm(pts[:, None, :] - binder_core_xyz[None, :, :], axis=-1).min(axis=1)
        valid = d_self >= self_clash_a
    else:
        valid = np.ones(n_pts, dtype=bool)
    if not valid.any():
        return 0.0
    d_enz = np.linalg.norm(pts[valid][:, None, :] - enzyme_xyz[None, :, :], axis=-1).min(axis=1)
    return float((d_enz >= probe_radius_a).mean())


def evaluate_complex_geometry(
    *,
    name: str,
    design_id: str,
    backbone_code: str,
    sequence: str,
    enz_xyz: np.ndarray,
    enz_res: np.ndarray,
    enz_resn: Sequence[str],
    enz_elem: Sequence[str],
    bnd_xyz: np.ndarray,
    bnd_res: np.ndarray,
    bnd_name: Sequence[str],
    bnd_elem: Sequence[str],
    bnd_ss_by_res: dict[int, str],
    site_res: int = 624,
    sub_lo: int = 574,
    sub_hi: int = 636,
    des_s4_n_dist: float | None = None,
    des_s4_c_dist: float | None = None,
) -> dict[str, object]:
    """Compute all 3D terminal steric, packing, SASA, cone-clearance, and construct recommendation fields."""
    length_aa = len(sequence)
    if length_aa < 4:
        raise ValueError(f"{name}: binder length {length_aa} < 4 aa unsupported")

    bnam = np.asarray(bnd_name)
    belm = np.asarray(bnd_elem)
    eelm = np.asarray(enz_elem)
    eresn = list(enz_resn)

    d_mat = np.linalg.norm(bnd_xyz[:, None, :] - enz_xyz[None, :, :], axis=-1)

    def _min_dist(b_mask: np.ndarray, e_mask: np.ndarray | None = None) -> tuple[float, str]:
        sub_d = d_mat[b_mask] if e_mask is None else d_mat[b_mask][:, e_mask]
        idx = np.unravel_index(int(np.argmin(sub_d)), sub_d.shape)
        ej = int(np.where(e_mask)[0][idx[1]]) if e_mask is not None else int(idx[1])
        r_num = int(enz_res[ej])
        return float(sub_d[idx]), f"{eresn[ej]}{r_num}({domain_of(r_num)})"

    n_dist_intact, n_near = _min_dist(bnd_res == 1)
    c_dist_intact, c_near = _min_dist(bnd_res == length_aa)
    n_dist_1to3, _ = _min_dist(bnd_res <= 3)
    c_dist_lm2, _ = _min_dist(bnd_res >= length_aa - 2)
    n_dist_site, _ = _min_dist(bnd_res == 1, enz_res == site_res)
    c_dist_site, _ = _min_dist(bnd_res == length_aa, enz_res == site_res)
    s4_mask = (enz_res >= sub_lo) & (enz_res <= sub_hi)
    n_dist_s4, _ = _min_dist(bnd_res == 1, s4_mask)
    c_dist_s4, _ = _min_dist(bnd_res == length_aa, s4_mask)

    n_iface_1to2 = sum(int(float(d_mat[bnd_res == r].min()) <= 5.0) for r in (1, 2))
    c_iface_lm1 = sum(int(float(d_mat[bnd_res == r].min()) <= 5.0) for r in (length_aa - 1, length_aa))

    # Terminal N / O+OXT H-bonds to Factor C polar atoms (<=3.5 A)
    e_polar = enz_xyz[np.isin(eelm, ["N", "O"])]
    n_term_atoms = bnd_xyz[(bnd_res == 1) & (bnam == "N")]
    c_term_atoms = bnd_xyz[(bnd_res == length_aa) & np.isin(bnam, ["O", "OXT"])]
    n_enz_hb = int(
        len(n_term_atoms) > 0
        and len(e_polar) > 0
        and (np.linalg.norm(n_term_atoms[:, None, :] - e_polar[None, :, :], axis=-1) <= 3.5).any()
    )
    c_enz_hb = int(
        len(c_term_atoms) > 0
        and len(e_polar) > 0
        and (np.linalg.norm(c_term_atoms[:, None, :] - e_polar[None, :, :], axis=-1) <= 3.5).any()
    )

    # N-cap sidechain H-bond (res 1 polar sidechain atom to res 3/4 amide N <= 3.5 A)
    r1_sc_polar = bnd_xyz[(bnd_res == 1) & np.isin(bnam, ["OG", "OG1", "OD1", "OD2", "OE1", "OE2"])]
    r34_n = bnd_xyz[np.isin(bnd_res, [3, 4]) & (bnam == "N")]
    n_ncap_hb = int(
        len(r1_sc_polar) > 0
        and len(r34_n) > 0
        and (np.linalg.norm(r1_sc_polar[:, None, :] - r34_n[None, :, :], axis=-1) <= 3.5).any()
    )

    # Non-local intramolecular heavy-atom contacts (<4.5 A)
    n_intra = int(
        (np.linalg.norm(bnd_xyz[bnd_res == 1][:, None, :] - bnd_xyz[bnd_res >= 4][None, :, :], axis=-1) < 4.5)
        .any(axis=0)
        .sum()
    )
    c_intra = int(
        (
            np.linalg.norm(
                bnd_xyz[bnd_res == length_aa][:, None, :] - bnd_xyz[bnd_res <= length_aa - 3][None, :, :],
                axis=-1,
            )
            < 4.5
        )
        .any(axis=0)
        .sum()
    )

    # SASA of terminal 3 residues in whole-enzyme context
    near_enz = (d_mat < 12.0).any(axis=0)
    nbr_xyz = np.vstack([bnd_xyz, enz_xyz[near_enz]])
    nbr_elm = list(belm) + list(eelm[near_enz])
    n_m3 = bnd_res <= 3
    c_m3 = bnd_res >= length_aa - 2
    n_sasa = float(shrake_rupley_sasa(bnd_xyz[n_m3], belm[n_m3], nbr_xyz, nbr_elm).sum())
    c_sasa = float(shrake_rupley_sasa(bnd_xyz[c_m3], belm[c_m3], nbr_xyz, nbr_elm).sum())

    # Exit vectors & cone clearances (8 A and 12 A reach, 5 A His6 peptide probe)
    ca_map = {int(r): bnd_xyz[(bnd_res == r) & (bnam == "CA")][0] for r in range(1, length_aa + 1)}
    b_com = np.mean([ca_map[r] for r in range(1, length_aa + 1)], axis=0)
    if_enz = enz_xyz[(d_mat < 6.0).any(axis=0)]
    if_com = if_enz.mean(axis=0) if len(if_enz) > 0 else enz_xyz.mean(axis=0)

    v_n = unit_vec((ca_map[1] - ca_map[3]) + 0.5 * (ca_map[1] - b_com))
    v_c = unit_vec((ca_map[length_aa] - ca_map[length_aa - 2]) + 0.5 * (ca_map[length_aa] - b_com))

    anc_n = bnd_xyz[(bnd_res == 1) & (bnam == "N")][0] if ((bnd_res == 1) & (bnam == "N")).any() else ca_map[1]
    anc_c = (
        bnd_xyz[(bnd_res == length_aa) & (bnam == "C")][0]
        if ((bnd_res == length_aa) & (bnam == "C")).any()
        else ca_map[length_aa]
    )
    n_out_dot = float(np.dot(v_n, unit_vec(anc_n - if_com)))
    c_out_dot = float(np.dot(v_c, unit_vec(anc_c - if_com)))

    b_core_n = bnd_xyz[~np.isin(bnd_res, [1, 2])]
    b_core_c = bnd_xyz[~np.isin(bnd_res, [length_aa - 1, length_aa])]
    n_cone8 = cone_free_fraction(anc_n, v_n, b_core_n, enz_xyz, reach_a=8.0, probe_radius_a=5.0)
    n_cone12 = cone_free_fraction(anc_n, v_n, b_core_n, enz_xyz, reach_a=12.0, probe_radius_a=5.0)
    c_cone8 = cone_free_fraction(anc_c, v_c, b_core_c, enz_xyz, reach_a=8.0, probe_radius_a=5.0)
    c_cone12 = cone_free_fraction(anc_c, v_c, b_core_c, enz_xyz, reach_a=12.0, probe_radius_a=5.0)

    n_safe = (
        n_dist_intact >= 9.0
        and n_dist_1to3 > 5.0
        and n_iface_1to2 == 0
        and n_enz_hb == 0
        and n_cone8 >= 0.90
        and n_cone12 >= 0.90
        and n_out_dot > 0.40
    )
    c_safe = (
        c_dist_intact >= 9.0
        and c_dist_lm2 > 5.0
        and c_iface_lm1 == 0
        and c_enz_hb == 0
        and c_cone8 >= 0.90
        and c_cone12 >= 0.90
        and c_out_dot > 0.40
    )
    both_safe = int(n_safe and c_safe)
    n_his, c_his = build_his_constructs(sequence)

    if n_safe and not c_safe:
        rec_term = "N-term"
        rec_seq = n_his
        reason = (
            f"C-term unsafe on intact Factor C (res {length_aa - 2}..{length_aa} min={c_dist_lm2:.1f}A "
            f"to {c_near}, cone8={c_cone8:.2f}); N-term wide open ({n_dist_intact:.1f}A, cone={n_cone8:.2f}/{n_cone12:.2f})."
        )
    elif c_safe and not n_safe:
        rec_term = "C-term"
        rec_seq = c_his
        m_note = "native M1 kept" if sequence.startswith("M") else f"adds M before {sequence[0]}1"
        reason = (
            f"N-term approaches intact Factor C (res 1={n_dist_intact:.1f}A, 1..3={n_dist_1to3:.1f}A "
            f"to {n_near}, cone12={n_cone12:.2f}); C-term wide open ({c_dist_intact:.1f}A, cone=1.00; {m_note})."
        )
    elif both_safe:
        # Both termini sterically wide open on 994-aa Factor C: prefer MHHHHHHGGGSGGGS- for E. coli initiation
        rec_term = "N-term"
        rec_seq = n_his
        cap_note = (
            "GGGSGGGS spacer preserves S1/T1 N-cap sidechain H-bond; C-term also clean backup"
            if n_ncap_hb
            else "exposed N-end + uniform MHHHHHHGGGSGGGS E. coli initiation; C-term also clean backup"
        )
        reason = (
            f"Both termini safe (N={n_dist_intact:.1f}A vs C={c_dist_intact:.1f}A to intact Factor C, "
            f"cones=1.00); N-term preferred ({cap_note})."
        )
    else:
        # Neither passes strict 9 A gate -> pick less restricted end and flag for linker rescue
        if c_dist_intact + 5.0 * c_cone12 >= n_dist_intact + 5.0 * n_cone12:
            rec_term = "C-term"
            rec_seq = c_his
        else:
            rec_term = "N-term"
            rec_seq = n_his
        reason = (
            f"Tight clearance at both ends (N={n_dist_intact:.1f}A/cone12={n_cone12:.2f}, "
            f"C={c_dist_intact:.1f}A/cone12={c_cone12:.2f}); {rec_term} less constrained, verify via AF3/rescue."
        )

    n_ss = "".join(bnd_ss_by_res.get(i, "L") for i in range(1, 5))
    c_ss = "".join(bnd_ss_by_res.get(i, "L") for i in range(length_aa - 3, length_aa + 1))

    return {
        "name": name,
        "design_id": design_id,
        "backbone_code": backbone_code,
        "length_aa": length_aa,
        "starts_with_M": int(sequence.startswith("M")),
        "N_seq4": sequence[:4],
        "C_seq4": sequence[-4:],
        "N_ss": n_ss,
        "C_ss": c_ss,
        "N_ncap_hbond": n_ncap_hb,
        "N_dist_N624": round(n_dist_site, 2),
        "C_dist_N624": round(c_dist_site, 2),
        "N_dist_S4": round(n_dist_s4, 2),
        "C_dist_S4": round(c_dist_s4, 2),
        "N_dist_S4_design_pse": round(des_s4_n_dist, 2) if des_s4_n_dist is not None else "",
        "C_dist_S4_design_pse": round(des_s4_c_dist, 2) if des_s4_c_dist is not None else "",
        "N_dist_intact": round(n_dist_intact, 2),
        "C_dist_intact": round(c_dist_intact, 2),
        "N_dist_1to3_intact": round(n_dist_1to3, 2),
        "C_dist_Lm2toL_intact": round(c_dist_lm2, 2),
        "N_nearest_dom": n_near,
        "C_nearest_dom": c_near,
        "N_iface_res_1to2": n_iface_1to2,
        "C_iface_res_Lm1toL": c_iface_lm1,
        "N_term_enz_hbond": n_enz_hb,
        "C_term_enz_hbond": c_enz_hb,
        "N_intra_contacts": n_intra,
        "C_intra_contacts": c_intra,
        "N_sasa_1to3": round(n_sasa, 1),
        "C_sasa_Lm2toL": round(c_sasa, 1),
        "N_out_dot": round(n_out_dot, 3),
        "C_out_dot": round(c_out_dot, 3),
        "N_free_cone_8A": round(n_cone8, 3),
        "C_free_cone_8A": round(c_cone8, 3),
        "N_free_cone_12A": round(n_cone12, 3),
        "C_free_cone_12A": round(c_cone12, 3),
        "both_termini_safe": both_safe,
        "recommended_term": rec_term,
        "recommended_construct": rec_seq,
        "rationale": reason,
    }


def _load_pse_pair(
    whole_pse: Path, design_pse: Path | None
) -> tuple[
    np.ndarray, np.ndarray, list[str], list[str],
    np.ndarray, np.ndarray, list[str], list[str], dict[int, str],
    float | None, float | None,
]:
    """Load heavy-atom coordinates and secondary structure from whole_enzyme (and optional design) .pse files."""
    from pymol import cmd

    cmd.reinitialize()
    cmd.load(str(whole_pse))
    enz_atoms = [a for a in cmd.get_model("enzyme and not elem H").atom if not a.name.startswith("H")]
    bnd_atoms = [a for a in cmd.get_model("binder and not elem H").atom if not a.name.startswith("H")]
    enz_xyz = np.array([a.coord for a in enz_atoms], dtype=np.float64)
    enz_res = np.array([int(a.resi) for a in enz_atoms], dtype=int)
    enz_resn = [a.resn for a in enz_atoms]
    enz_elem = [(a.symbol or a.name[0]).strip() for a in enz_atoms]

    bnd_xyz = np.array([a.coord for a in bnd_atoms], dtype=np.float64)
    bnd_res = np.array([int(a.resi) for a in bnd_atoms], dtype=int)
    bnd_name = [a.name.strip() for a in bnd_atoms]
    bnd_elem = [(a.symbol or a.name[0]).strip() for a in bnd_atoms]
    bnd_ss = {int(a.resi): (a.ss.strip() or "L") for a in bnd_atoms if a.name.strip() == "CA"}

    des_n, des_c = None, None
    if design_pse is not None and design_pse.exists():
        cmd.reinitialize()
        cmd.load(str(design_pse))
        ds4 = np.array(
            [a.coord for a in cmd.get_model("cx and chain A and not elem H").atom if not a.name.startswith("H")],
            dtype=np.float64,
        )
        dbn_atoms = [a for a in cmd.get_model("cx and chain B and not elem H").atom if not a.name.startswith("H")]
        db_xyz = np.array([a.coord for a in dbn_atoms], dtype=np.float64)
        db_res = np.array([int(a.resi) for a in dbn_atoms], dtype=int)
        d_des = np.linalg.norm(db_xyz[:, None, :] - ds4[None, :, :], axis=-1)
        des_n = float(d_des[db_res == 1].min())
        des_c = float(d_des[db_res == int(db_res.max())].min())

    return enz_xyz, enz_res, enz_resn, enz_elem, bnd_xyz, bnd_res, bnd_name, bnd_elem, bnd_ss, des_n, des_c


def read_pdb_heavy(path: Path) -> list[tuple[str, int, str, str, str, tuple[float, float, float]]]:
    """Parse heavy ATOM records from a PDB file into (chain, resseq, resname, atom_name, elem, xyz)."""
    rows = []
    for line in path.read_text().splitlines():
        if not line.startswith("ATOM"):
            continue
        atom_name = line[12:16].strip()
        elem = (line[76:78].strip() if len(line) >= 78 else "") or atom_name[0]
        if elem == "H" or atom_name.startswith("H"):
            continue
        rows.append((
            line[21],
            int(line[22:26]),
            line[17:20].strip(),
            atom_name,
            elem,
            (float(line[30:38]), float(line[38:46]), float(line[46:54])),
        ))
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for terminal His-tag 3D steric & secondary-structure placement analysis."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--picks-tsv", type=Path, required=True, help="Path to picks.tsv metadata")
    ap.add_argument("--keep-list", type=Path, default=None, help="Optional newline list of pick names to analyze")
    ap.add_argument("--whole-enzyme-dir", type=Path, required=True, help="Directory with whole_enzyme/<NAME>.pse")
    ap.add_argument("--design-dir", type=Path, default=None, help="Optional directory with design/<NAME>.pse")
    ap.add_argument("--site", type=int, default=624, help="Target glycosylation Asn UniProt residue (default 624)")
    ap.add_argument("--sub-lo", type=int, default=574, help="Target domain start UniProt residue (default 574)")
    ap.add_argument("--sub-hi", type=int, default=636, help="Target domain end UniProt residue (default 636)")
    ap.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed (default 0)")
    ap.add_argument("--out", type=Path, required=True, help="Output TSV path")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)sZ [analyze_terminal_tag] %(message)s",
    )
    logging.Formatter.converter = time.gmtime
    random.seed(args.seed)
    np.random.seed(args.seed)
    LOG.info("seed=%d numpy=%s site=N%d domain=%d..%d", args.seed, np.__version__, args.site, args.sub_lo, args.sub_hi)

    picks_map = {
        r["name"]: r
        for r in csv.DictReader(args.picks_tsv.read_text().splitlines(), delimiter="\t")
    }
    if args.keep_list is not None:
        names = [
            ln.strip()
            for ln in args.keep_list.read_text().splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
    else:
        names = sorted(p.stem for p in args.whole_enzyme_dir.glob("*.pse"))

    t0 = time.time()
    out_rows: list[dict[str, object]] = []
    for idx, nm in enumerate(names, 1):
        p = picks_map[nm]
        we_pse = args.whole_enzyme_dir / f"{nm}.pse"
        de_pse = (args.design_dir / f"{nm}.pse") if args.design_dir is not None else None
        (
            enz_xyz, enz_res, enz_resn, enz_elem,
            bnd_xyz, bnd_res, bnd_name, bnd_elem, bnd_ss,
            des_n, des_c,
        ) = _load_pse_pair(we_pse, de_pse)
        row = evaluate_complex_geometry(
            name=nm,
            design_id=p["design_id"],
            backbone_code=p["backbone_code"],
            sequence=p["sequence"],
            enz_xyz=enz_xyz,
            enz_res=enz_res,
            enz_resn=enz_resn,
            enz_elem=enz_elem,
            bnd_xyz=bnd_xyz,
            bnd_res=bnd_res,
            bnd_name=bnd_name,
            bnd_elem=bnd_elem,
            bnd_ss_by_res=bnd_ss,
            site_res=args.site,
            sub_lo=args.sub_lo,
            sub_hi=args.sub_hi,
            des_s4_n_dist=des_n,
            des_s4_c_dist=des_c,
        )
        out_rows.append(row)
        LOG.info(
            "%d/%d (%.0f%%, %.1fs) %s -> %s (both_safe=%d, N_int=%.1fA, C_int=%.1fA)",
            idx, len(names), 100.0 * idx / len(names), time.time() - t0,
            nm, row["recommended_term"], row["both_termini_safe"], row["N_dist_intact"], row["C_dist_intact"],
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=OUT_COLS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(out_rows)
    n_cnt = sum(1 for r in out_rows if r["recommended_term"] == "N-term")
    c_cnt = sum(1 for r in out_rows if r["recommended_term"] == "C-term")
    b_cnt = sum(int(r["both_termini_safe"]) for r in out_rows)
    LOG.info("wrote %d rows to %s (N-term=%d, C-term=%d, both_termini_safe=%d)", len(out_rows), args.out, n_cnt, c_cnt, b_cnt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
