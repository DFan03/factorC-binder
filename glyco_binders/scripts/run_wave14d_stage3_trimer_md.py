#!/usr/bin/env python3
"""Wave 14D Stage 3 Paired Explicit-Solvent MD (`AMBER ff14SB + GLYCAM_06j-1 + OPC`) for Trivalent Trimers.

Runs paired 3-arm explicit-solvent OpenMM MD (`A3G3F` holo, `A4G2F-Iso1` pocket-3 specificity control,
and `A3G0F` 0-Gal negative control) on the #1 selected Wave 14D trimer finalist:

  1. Principal-Axis Box Minimization: aligns heavy atoms to PCA principal axes (`det(R)=+1`,
     preserving exact chirality) inside a tight orthogonal rectangular box (`padding=0.95-1.0 nm`),
     reducing solvated OPC atom count from ~852k (cubic) down to ~195-240k atoms.
  2. Live 0.1 ns Benchmark & Hard-Deadline Budgeting: measures live `ns/day` on the first `0.1 ns`
     of Arm 1 (`N624-A3G3F`) and budgets exact `duration_ns` for all 3 arms so the entire run +
     trajectory analysis completes cleanly strictly before the morning deadline.
  3. Resumable OpenMM Simulation (`AMBER ff14SB + GLYCAM_06j-1 + OPC`, 150 mM NaCl, 300 K, 1 atm,
     3.0 fs HMR, mixed precision OpenCL/CUDA, multi-chain PBC recentering, `.done_md_<arm>`).
  4. Quantitative Post-Equilibration Analysis (post-0.5 ns):
       - `f_3Gal`: simultaneous 3-Gal lock fraction (`O3/O4 <= 3.5 A` + `W181 CH-pi <= 4.5 A`)
       - Per-Gal (`L, M, N`) H-bond occupancy & Pocket 3 (`Gal-N` slot) emptiness on `A4G2F-Iso1`
       - `Sushi 4` (`549..620`) polar BSA & salt-bridge / H-bond persistence
       - Intact `full994` clashes (`full_bare_clash_3A`) & `core_fuc_c45` across frames
"""
from __future__ import annotations

import argparse
import dataclasses
import fcntl
import inspect
import json
import math
import os
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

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
for _p in (str(BUNDLED_HALL_DIR), str(HALL_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import solubility, structure  # noqa: E402
from af3_hall.scoring import AA3_TO_1  # noqa: E402
import run_wave12_explicit_md_filter as w12md  # noqa: E402
import run_wave14b_5state_counterscreen as cs5  # noqa: E402
import run_wave14b_trivalent_designs as w14b  # noqa: E402
import wave14_gal_triad_geometry as w14  # noqa: E402

# ---------------------------------------------------------------------------
# Constants & Arm Specifications
# ---------------------------------------------------------------------------
STAGE3_ARMS: tuple[str, ...] = ("pos_n624_a3g3f", "n624_a4g2f_iso1", "n624_a3g0f")
DEFAULT_ARM_DURATIONS_NS: dict[str, float] = {
    "pos_n624_a3g3f": 3.5,
    "n624_a4g2f_iso1": 1.8,
    "n624_a3g0f": 1.5,
}
MIN_ARM_DURATIONS_NS: dict[str, float] = {
    "pos_n624_a3g3f": 2.5,
    "n624_a4g2f_iso1": 1.3,
    "n624_a3g0f": 1.2,
}
MAX_ARM_DURATIONS_NS: dict[str, float] = {
    "pos_n624_a3g3f": 4.0,
    "n624_a4g2f_iso1": 2.0,
    "n624_a3g0f": 1.5,
}
DEFAULT_DEADLINE_UTC = "2026-11-29T23:18:00Z"  # 07:18 AM CST
DEFAULT_PADDING_NM = 0.95
DEFAULT_EQUIL_PS = 100.0
DEFAULT_EQUIL_DISCARD_NS = 0.5
DEFAULT_SAVE_INTERVAL_PS = 50.0
DEFAULT_WATER_SHELL_A = 6.5
DEFAULT_GPU_LOCK_PATH = Path("<DATA_ROOT>/tmp/wave12_gpu.lock")

# Canonical 1KJL Gal-3 CRD S-face pocket residues (1-based local = P17931 - 112)
# W181 = 181 - 112 = 69; N174=62, E184=72, H158=46, R162=50, R186=74
GAL3_W181_LOCAL_RESID = 69
GAL3_SFACE_POCKET_LOCAL_RESIDS: frozenset[int] = frozenset({46, 50, 62, 69, 72, 74})


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc_epoch(iso_utc: str) -> float:
    return datetime.strptime(iso_utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


# ---------------------------------------------------------------------------
# Principal-Axis Box Minimization (det(R) == +1, chiral-safe)
# ---------------------------------------------------------------------------
def compute_pca_box_transform(
    coords_A: np.ndarray,
    *,
    padding_nm: float = DEFAULT_PADDING_NM,
) -> dict[str, Any]:
    """Compute proper rotation (`det(R)=+1`) aligning `coords_A` to PCA axes inside a tight box."""
    pts = np.asarray(coords_A, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 3:
        raise ValueError(f"Expected (N>=3, 3) coords, got {pts.shape}")
    cen = pts.mean(axis=0)
    centered = pts - cen
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    rot = eigvecs[:, order].copy()
    if float(np.linalg.det(rot)) < 0.0:
        rot[:, -1] *= -1.0
    det_r = float(np.linalg.det(rot))
    rotated = centered @ rot
    mins = rotated.min(axis=0)
    maxs = rotated.max(axis=0)
    span_A = maxs - mins
    pad_A = float(padding_nm) * 10.0
    aligned = rotated - mins + pad_A
    box_A = span_A + 2.0 * pad_A
    box_nm = box_A / 10.0
    raw_span_A = pts.max(axis=0) - pts.min(axis=0)
    raw_cubic_side_nm = float(np.linalg.norm(raw_span_A)) / 10.0 + 2.0 * float(padding_nm)
    pca_vol_nm3 = float(np.prod(box_nm))
    return {
        "centroid_A": cen,
        "rot_matrix": rot,
        "mins_rot_A": mins,
        "det_R": round(det_r, 6),
        "aligned_coords_A": aligned,
        "raw_span_A": [round(float(x), 2) for x in raw_span_A],
        "pca_span_A": [round(float(x), 2) for x in span_A],
        "box_A": [round(float(x), 3) for x in box_A],
        "box_nm": [round(float(x), 4) for x in box_nm],
        "pca_rect_vol_nm3": round(pca_vol_nm3, 1),
        "est_unaligned_cubic_vol_nm3": round(raw_cubic_side_nm**3, 1),
        "est_opc_atoms": int(pca_vol_nm3 * 133.0),
    }


def pca_align_pdb(
    in_pdb: Path,
    out_pdb: Path,
    *,
    padding_nm: float = DEFAULT_PADDING_NM,
) -> dict[str, Any]:
    """Align heavy atoms of `in_pdb` to PCA principal axes while preserving SSBOND/TER/CONECT intact."""
    raw_lines = in_pdb.read_text(encoding="utf-8").splitlines(True)
    atom_line_idx: list[int] = []
    coords: list[list[float]] = []
    for i, ln in enumerate(raw_lines):
        if ln.startswith(("ATOM  ", "HETATM")) and len(ln) >= 54:
            atom_line_idx.append(i)
            coords.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    if len(coords) < 3:
        raise ValueError(f"PDB has < 3 atoms for PCA alignment: {in_pdb}")

    raw_arr = np.asarray(coords, dtype=np.float64)
    tf = compute_pca_box_transform(raw_arr, padding_nm=padding_nm)
    al_arr = tf["aligned_coords_A"]

    # Rigid-body sanity check on subsampled pairwise distances
    step = max(1, len(raw_arr) // 200)
    sub_r = raw_arr[::step]
    sub_a = al_arr[::step]
    d_raw = np.linalg.norm(sub_r[:, None, :] - sub_r[None, :, :], axis=-1)
    d_al = np.linalg.norm(sub_a[:, None, :] - sub_a[None, :, :], axis=-1)
    max_dist_err = float(np.max(np.abs(d_raw - d_al)))
    if max_dist_err > 1e-2:
        raise RuntimeError(f"PCA alignment corrupted internal distances ({max_dist_err:.4f} A)")

    out_lines = list(raw_lines)
    for idx_in_arr, line_no in enumerate(atom_line_idx):
        ln = raw_lines[line_no]
        x, y, z = al_arr[idx_in_arr]
        out_lines[line_no] = f"{ln[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{ln[54:]}"

    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("".join(out_lines), encoding="utf-8")
    return {
        "in_pdb": str(in_pdb),
        "out_pdb": str(out_pdb),
        "padding_nm": float(padding_nm),
        "det_R": tf["det_R"],
        "max_internal_dist_err_A": round(max_dist_err, 5),
        "raw_span_A": tf["raw_span_A"],
        "pca_span_A": tf["pca_span_A"],
        "box_A": tf["box_A"],
        "box_nm": tf["box_nm"],
        "pca_rect_vol_nm3": tf["pca_rect_vol_nm3"],
        "est_unaligned_cubic_vol_nm3": tf["est_unaligned_cubic_vol_nm3"],
        "est_opc_atoms": tf["est_opc_atoms"],
    }


def budget_arm_durations(
    live_ns_per_day: float,
    remaining_wall_s: float,
    *,
    already_run_ns_arm1: float = 0.1,
    equil_and_analysis_overhead_s: float = 360.0,
) -> dict[str, float]:
    """Budget Arm 1 (3.0-4.0 ns), Arm 2 (1.5-2.0 ns), Arm 3 (1.5 ns) from live ns/day to finish before deadline."""
    ns_per_s = max(1e-6, float(live_ns_per_day) / 86400.0)
    usable_s = max(120.0, float(remaining_wall_s) - float(equil_and_analysis_overhead_s))
    max_extra_ns = usable_s * ns_per_s
    total_avail_ns = max_extra_ns + float(already_run_ns_arm1)

    desired = dict(DEFAULT_ARM_DURATIONS_NS)
    desired_sum = sum(desired.values())
    if total_avail_ns >= desired_sum:
        return {k: round(min(MAX_ARM_DURATIONS_NS[k], v), 2) for k, v in desired.items()}

    # Scale cleanly down toward MIN_ARM_DURATIONS_NS, preserving >= 0.5 ns equil + meaningful sampling
    min_sum = sum(MIN_ARM_DURATIONS_NS.values())
    if total_avail_ns >= min_sum:
        frac = (total_avail_ns - min_sum) / max(1e-6, desired_sum - min_sum)
        return {
            k: round(MIN_ARM_DURATIONS_NS[k] + frac * (desired[k] - MIN_ARM_DURATIONS_NS[k]), 2)
            for k in STAGE3_ARMS
        }

    scale = max(0.35, total_avail_ns / max(1e-6, min_sum))
    return {
        k: round(max(0.8 if k == "pos_n624_a3g3f" else 0.6, MIN_ARM_DURATIONS_NS[k] * scale), 2)
        for k in STAGE3_ARMS
    }


# ---------------------------------------------------------------------------
# Multi-Chain Trimer PBC Recentering & Streaming Trajectory Reader
# ---------------------------------------------------------------------------
def recenter_trimer_pbc(
    *,
    chain_xyz_map: Mapping[str, np.ndarray],
    target_chain: str = "A",
    binder_chains: Sequence[str] = ("B", "C", "D"),
    glycan_chains: Sequence[str] = (),
    water_o_xyz: np.ndarray | None = None,
    box_A: Sequence[float] | np.ndarray,
    water_shell_A: float = DEFAULT_WATER_SHELL_A,
) -> dict[str, Any]:
    """Unwrap target + attached glycans + trimer chains (`B,C,D`) via MIC and keep <= `water_shell_A` waters."""
    box = np.asarray(box_A, dtype=np.float64)
    center = 0.5 * box
    out_xyz: dict[str, np.ndarray] = {}
    anchor_parts: list[np.ndarray] = []

    t_xyz = chain_xyz_map.get(target_chain)
    global_shift = np.zeros(3, dtype=np.float64)
    if t_xyz is not None and len(t_xyz) > 0:
        t_unw = w12md._unwrap_molecule_pbc(t_xyz, box)
        t_ref = t_unw.mean(axis=0)
        out_xyz[target_chain] = t_unw
        for gcid in glycan_chains:
            gxyz = chain_xyz_map.get(gcid)
            if gxyz is None or len(gxyz) == 0:
                continue
            g_unw = w12md._unwrap_molecule_pbc(gxyz, box)
            g_com = g_unw.mean(axis=0)
            dv = g_com - t_ref
            mic = dv - box * np.round(dv / box)
            out_xyz[gcid] = g_unw + (mic - dv)
        anc = np.vstack([out_xyz[c] for c in (target_chain, *glycan_chains) if c in out_xyz])
        global_shift = center - anc.mean(axis=0)
        for c in list(out_xyz):
            out_xyz[c] = out_xyz[c] + global_shift
            anchor_parts.append(out_xyz[c])

    gly_pts = [out_xyz[c] for c in glycan_chains if c in out_xyz]
    anchor_ref = (
        np.vstack(gly_pts).mean(axis=0)
        if gly_pts
        else (out_xyz[target_chain].mean(axis=0) if target_chain in out_xyz else center)
    )
    for bcid in binder_chains:
        bxyz = chain_xyz_map.get(bcid)
        if bxyz is None or len(bxyz) == 0:
            continue
        b_unw = w12md._unwrap_molecule_pbc(bxyz, box) + global_shift
        b_com = b_unw.mean(axis=0)
        dv = b_com - anchor_ref
        mic = dv - box * np.round(dv / box)
        out_xyz[bcid] = b_unw + (mic - dv)
        anchor_parts.append(out_xyz[bcid])

    solute_all = np.vstack(anchor_parts) if anchor_parts else np.zeros((0, 3), dtype=np.float64)
    w_keep_idx = np.zeros(0, dtype=np.int64)
    w_out = np.zeros((0, 3), dtype=np.float64)
    if water_o_xyz is not None and len(water_o_xyz) > 0 and len(solute_all) > 0:
        sol_com = solute_all.mean(axis=0)
        dw = (water_o_xyz + global_shift) - sol_com
        w_mic = sol_com + dw - box * np.round(dw / box)
        dists, _ = cKDTree(solute_all).query(w_mic, distance_upper_bound=float(water_shell_A))
        w_keep_idx = np.where(dists <= float(water_shell_A))[0].astype(np.int64)
        w_out = w_mic[w_keep_idx]

    return {
        "chain_xyz_map": out_xyz,
        "water_o_xyz": w_out,
        "water_keep_indices": w_keep_idx,
    }


def load_multimodel_trimer_frames(
    pdb_path: Path,
    *,
    target_chain: str = "A",
    binder_chains: Sequence[str] = ("B", "C", "D"),
) -> list[dict[str, Any]]:
    """Stream multi-model trimer PDB line-by-line returning all chains per frame."""
    frames: list[dict[str, Any]] = []
    cur_atoms: list[str] = []
    cur_box: np.ndarray | None = None
    in_model = False

    def _flush() -> None:
        nonlocal cur_atoms
        if not cur_atoms:
            return
        chains_raw: dict[str, list[tuple[int, str, str, str, tuple[float, float, float]]]] = {}
        water_o: list[tuple[float, float, float]] = []
        for ln in cur_atoms:
            if len(ln) < 54:
                continue
            an = ln[12:16].strip().upper()
            rn = ln[17:20].strip().upper()
            cid = ln[21:22].strip() or "X"
            try:
                rid = int(ln[22:26].strip())
                x = float(ln[30:38])
                y = float(ln[38:46])
                z = float(ln[46:54])
            except ValueError:
                continue
            el = (ln[76:78].strip().upper() if len(ln) >= 78 else "") or an[0]
            if rn in ("HOH", "WAT", "TIP3", "OPC"):
                if el == "O" or an.startswith("O"):
                    water_o.append((x, y, z))
                continue
            if rn in ("NA", "CL", "K") or el == "H" or an.startswith("H"):
                continue
            chains_raw.setdefault(cid, []).append((rid, rn, an, el, (x, y, z)))

        chain_objs: dict[str, structure.ChainAtoms] = {}
        for cid, entries in chains_raw.items():
            res_order: list[tuple[int, str]] = []
            res_map: dict[int, int] = {}
            anames, els, xyzs, ares = [], [], [], []
            for rid, rn, an, el, pt in entries:
                if rid not in res_map:
                    res_map[rid] = len(res_order)
                    res_order.append((rid, rn))
                anames.append(an)
                els.append(el)
                xyzs.append(pt)
                ares.append(res_map[rid])
            chain_objs[cid] = structure.ChainAtoms(
                chain_id=cid,
                resnames=[r for _, r in res_order],
                resids=[rid for rid, _ in res_order],
                atom_names=anames,
                elements=els,
                xyz=np.asarray(xyzs, dtype=np.float64),
                atom_res=np.asarray(ares, dtype=np.int64),
            )

        bset = set(binder_chains)
        gly_cids = sorted(
            cid
            for cid, ch in chain_objs.items()
            if cid != target_chain
            and cid not in bset
            and ch.n_res > 0
            and ch.resnames[0].strip().upper() in w14b.SUGAR_RESNAMES
        )
        if cur_box is not None:
            rec = recenter_trimer_pbc(
                chain_xyz_map={c: ch.xyz for c, ch in chain_objs.items()},
                target_chain=target_chain,
                binder_chains=binder_chains,
                glycan_chains=gly_cids,
                water_o_xyz=np.asarray(water_o, dtype=np.float64) if water_o else None,
                box_A=cur_box,
            )
            for c, nxyz in rec["chain_xyz_map"].items():
                if c in chain_objs:
                    chain_objs[c] = dataclasses.replace(chain_objs[c], xyz=nxyz)
            w_arr = rec["water_o_xyz"]
        else:
            w_arr = np.asarray(water_o, dtype=np.float64) if water_o else np.zeros((0, 3), dtype=np.float64)

        frames.append(
            {
                "frame_idx": len(frames),
                "box_A": cur_box,
                "all_chains": chain_objs,
                "target": chain_objs.get(target_chain),
                "binders": {c: chain_objs[c] for c in binder_chains if c in chain_objs},
                "glycan_chains": {c: chain_objs[c] for c in gly_cids},
                "water_o_xyz": w_arr,
            }
        )
        cur_atoms = []

    with pdb_path.open("r", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if ln.startswith("CRYST1") and len(ln) >= 33:
                try:
                    lx, ly, lz = float(ln[6:15]), float(ln[15:24]), float(ln[24:33])
                    if lx > 0 and ly > 0 and lz > 0:
                        cur_box = np.asarray([lx, ly, lz], dtype=np.float64)
                except ValueError:
                    pass
            elif ln.startswith("MODEL"):
                if cur_atoms:
                    _flush()
                in_model = True
            elif ln.startswith("ENDMDL"):
                _flush()
                in_model = False
            elif ln.startswith(("ATOM  ", "HETATM")):
                cur_atoms.append(ln)
    if cur_atoms and not in_model:
        _flush()
    elif cur_atoms:
        _flush()
    return frames


# ---------------------------------------------------------------------------
# Pre-MD Covalent Glycan Integrity Guard (n_broken_glycan_bonds == 0)
# ---------------------------------------------------------------------------
def verify_pdb_glycosidic_bonds(
    pdb_path: Path,
    prep_meta: Mapping[str, Any] | None = None,
    *,
    af3_json: Mapping[str, Any] | Path | None = None,
    max_bond_A: float = 2.2,
    raise_on_broken: bool = True,
) -> dict[str, Any]:
    """Assert `n_broken_glycan_bonds == 0 (<= max_bond_A)` in `pdb_path` BEFORE OpenMM solvation/MD."""
    atoms: dict[tuple[str, int, str], np.ndarray] = {}
    fallback_single: dict[tuple[str, str], np.ndarray] = {}
    multi_res_cids: set[str] = set()
    seen_res_per_cid: dict[str, set[int]] = {}
    for ln in pdb_path.read_text(encoding="utf-8").splitlines():
        if not ln.startswith(("ATOM  ", "HETATM")) or len(ln) < 54:
            continue
        an = ln[12:16].strip().upper()
        cid = ln[21:22].strip() or "X"
        try:
            rid = int(ln[22:26].strip())
            pt = np.asarray([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=np.float64)
        except ValueError:
            continue
        atoms[(cid, rid, an)] = pt
        seen_res_per_cid.setdefault(cid, set()).add(rid)
        if len(seen_res_per_cid[cid]) > 1:
            multi_res_cids.add(cid)
        fallback_single.setdefault((cid, an), pt)

    pairs: list[tuple[tuple[str, int, str], tuple[str, int, str]]] = []
    source = "none"
    g_bonds = (prep_meta or {}).get("glycosidic_bonds") if prep_meta else None
    if g_bonds:
        source = "prep_glycosidic_bonds"
        for b in g_bonds:
            p, c = b.get("parent", {}), b.get("child", {})
            if p and c:
                pairs.append(
                    (
                        (str(p["chain"]), int(p["resid"]), str(p["atom"]).strip().upper()),
                        (str(c["chain"]), int(c["resid"]), str(c["atom"]).strip().upper()),
                    )
                )
    elif af3_json is not None:
        source = "af3_json_bondedAtomPairs"
        payload = (
            json.loads(Path(af3_json).read_text(encoding="utf-8"))
            if isinstance(af3_json, (str, Path))
            else dict(af3_json)
        )
        for pair in payload.get("bondedAtomPairs") or []:
            if len(pair) != 2:
                continue
            pairs.append(
                (
                    (str(pair[0][0]), int(pair[0][1]), str(pair[0][2]).strip().upper()),
                    (str(pair[1][0]), int(pair[1][1]), str(pair[1][2]).strip().upper()),
                )
            )

    def _lookup(cid: str, rid: int, an: str) -> np.ndarray | None:
        if (cid, rid, an) in atoms:
            return atoms[(cid, rid, an)]
        if cid not in multi_res_cids and (cid, an) in fallback_single:
            return fallback_single[(cid, an)]
        return None

    checked = 0
    max_len = 0.0
    broken: list[dict[str, Any]] = []
    for (c1, r1, a1), (c2, r2, a2) in pairs:
        p1 = _lookup(c1, r1, a1)
        p2 = _lookup(c2, r2, a2)
        if p1 is None or p2 is None:
            continue
        checked += 1
        d = float(np.linalg.norm(p1 - p2))
        if d > max_len:
            max_len = d
        if d > float(max_bond_A):
            broken.append({"parent": f"{c1}:{r1}.{a1}", "child": f"{c2}:{r2}.{a2}", "dist_A": round(d, 2)})

    report = {
        "pdb_path": str(pdb_path),
        "source": source,
        "n_bonds_checked": checked,
        "n_broken_glycan_bonds": len(broken),
        "max_bond_len_A": round(max_len, 2),
        "covalent_ok": len(broken) == 0,
        "broken_bonds": broken,
    }
    if raise_on_broken and broken:
        raise ValueError(
            f"Pre-MD covalent glycan gate FAILED on {pdb_path}: "
            f"{len(broken)} bond(s) > {max_bond_A} A ({broken[:4]})"
        )
    return report


# ---------------------------------------------------------------------------
# OpenMM Trimer MD Runner & Live Benchmark
# ---------------------------------------------------------------------------
def build_trimer_openmm_solvated(
    pca_pdb: Path,
    prep_meta: Mapping[str, Any],
    *,
    box_nm: Sequence[float],
    ionic_strength_mM: float = 150.0,
    bare_protein: bool = False,
) -> tuple[Any, Any, dict[str, Any]]:
    """Build OpenMM Modeller + AMBER ff14SB (+ GLYCAM_06j-1 + OPC, or TIP3P when `bare_protein=True`) in tight PCA box."""
    import openmm  # type: ignore[import-not-found]
    import openmm.app as app  # type: ignore[import-not-found]
    import openmm.unit as unit  # type: ignore[import-not-found]
    from pdbfixer import PDBFixer  # type: ignore[import-not-found]

    is_bare = bool(bare_protein or prep_meta.get("bare_protein", False))
    gly_bonds: dict[str, list[tuple[str, str]]] = {}
    if not is_bare:
        xml_dir = Path(app.__file__).parent / "data"
        gly_h_xml = xml_dir / "glycam-hydrogens.xml"
        if gly_h_xml.exists():
            app.Modeller.loadHydrogenDefinitions(str(gly_h_xml))
        gly_xml = xml_dir / "amber14/GLYCAM_06j-1.xml"
        gly_tree = ET.parse(gly_xml)
        gly_bonds = {
            r_el.attrib["name"]: [(b.attrib["atomName1"], b.attrib["atomName2"]) for b in r_el.findall("Bond")]
            for r_el in gly_tree.findall(".//Residue")
        }

    fixer = PDBFixer(filename=str(pca_pdb))
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    if gly_bonds:
        fixer.missingAtoms = {r: a for r, a in fixer.missingAtoms.items() if r.name not in gly_bonds}
        fixer.missingTerminals = {r: a for r, a in fixer.missingTerminals.items() if r.name not in gly_bonds}
    fixer.addMissingAtoms()
    modeller = app.Modeller(fixer.topology, fixer.positions)

    if is_bare:
        ff = app.ForceField("amber14/protein.ff14SB.xml", "amber14/tip3p.xml")
        solvent_model = "tip3p"
    else:
        ff = app.ForceField("amber14/protein.ff14SB.xml", "amber14/GLYCAM_06j-1.xml", "amber14/opc.xml")
        solvent_model = "tip4pew"  # OpenMM 4-site box template for amber14/opc.xml

    existing = {(b[0].index, b[1].index) for b in modeller.topology.bonds()}
    existing |= {(j, i) for i, j in existing}
    added_bonds = 0
    added_disulfides = 0

    def _add_bond(a1: Any, a2: Any) -> bool:
        nonlocal added_bonds
        if a1 is not None and a2 is not None and (a1.index, a2.index) not in existing:
            modeller.topology.addBond(a1, a2)
            existing.add((a1.index, a2.index))
            existing.add((a2.index, a1.index))
            added_bonds += 1
            return True
        return False

    atom_lookup: dict[tuple[str, str, str], Any] = {}
    for ch in modeller.topology.chains():
        rlist = list(ch.residues())
        for idx, res in enumerate(rlist):
            amap = {a.name.strip().upper(): a for a in res.atoms()}
            for an, a in amap.items():
                atom_lookup[(ch.id, str(res.id).strip(), an)] = a
            if res.name in gly_bonds:
                for n1, n2 in gly_bonds[res.name]:
                    _add_bond(amap.get(n1.upper()), amap.get(n2.upper()))
            if res.name == "NLN":
                if idx > 0:
                    prev_m = {a.name.strip().upper(): a for a in rlist[idx - 1].atoms()}
                    _add_bond(prev_m.get("C"), amap.get("N"))
                if idx + 1 < len(rlist):
                    next_m = {a.name.strip().upper(): a for a in rlist[idx + 1].atoms()}
                    _add_bond(amap.get("C"), next_m.get("N"))

    paired_cys: set[tuple[str, str]] = set()
    for ds in prep_meta.get("disulfide_bonds", []):
        c1 = (ds["chain"], str(ds["resid1"]))
        c2 = (ds["chain"], str(ds["resid2"]))
        a1 = atom_lookup.get((c1[0], c1[1], "SG"))
        a2 = atom_lookup.get((c2[0], c2[1], "SG"))
        if _add_bond(a1, a2):
            added_disulfides += 1
        if a1 is not None and a2 is not None:
            paired_cys.add(c1)
            paired_cys.add(c2)

    for bs in prep_meta.get("glycosidic_bonds", []):
        p_a = atom_lookup.get((bs["parent"]["chain"], str(bs["parent"]["resid"]), bs["parent"]["atom"]))
        c_a = atom_lookup.get((bs["child"]["chain"], str(bs["child"]["resid"]), bs["child"]["atom"]))
        _add_bond(p_a, c_a)

    modeller.addHydrogens(ff, pH=7.4)
    spurious_hg = sum(
        1
        for ch in modeller.topology.chains()
        for res in ch.residues()
        if (ch.id, str(res.id).strip()) in paired_cys and any(a.name.strip().upper() == "HG" for a in res.atoms())
    )
    if spurious_hg > 0:
        raise RuntimeError(f"Disulfide bond failed: {spurious_hg} paired CYS received spurious HG")

    bvec = openmm.Vec3(float(box_nm[0]), float(box_nm[1]), float(box_nm[2])) * unit.nanometer
    modeller.addSolvent(
        ff,
        model=solvent_model,
        boxSize=bvec,
        ionicStrength=(float(ionic_strength_mM) / 1000.0) * unit.molar,
        positiveIon="Na+",
        negativeIon="Cl-",
    )
    return modeller, ff, {
        "added_bonds": added_bonds,
        "added_disulfides": added_disulfides,
        "spurious_disulfide_hg": spurious_hg,
        "total_solvated_atoms": int(modeller.topology.getNumAtoms()),
        "box_nm": [round(float(x), 4) for x in box_nm],
        "bare_protein": is_bare,
        "solvent_model": solvent_model,
    }


def run_openmm_trimer_arm(
    *,
    arm_name: str,
    raw_pdb: Path,
    prep_meta: Mapping[str, Any],
    arm_dir: Path,
    binder_chains: Sequence[str] = ("B", "C", "D"),
    target_chain: str = "A",
    padding_nm: float = DEFAULT_PADDING_NM,
    equil_ps: float = DEFAULT_EQUIL_PS,
    duration_ns: float = 3.5,
    save_interval_ps: float = DEFAULT_SAVE_INTERVAL_PS,
    timestep_fs: float = 3.0,
    hmr_amu: float = 3.0,
    temperature_K: float = 300.0,
    pressure_atm: float = 1.0,
    velocity_seed: int = 101,
    platform_req: str = "auto",
    benchmark_first_ns: float | None = None,
    deadline_epoch: float | None = None,
    checkpoint_every_ns: float = 0.5,
    resume_checkpoint: bool = False,
    on_checkpoint: Callable[[int, float], None] | None = None,
    early_stop: bool = True,
    early_stop_check_ns: float = 5.0,
    early_stop_config: w12md.MDEarlyStopConfig | None = None,
    bare_protein: bool = False,
    protein_only_dcd: bool = False,
) -> dict[str, Any]:
    """Run OpenMM explicit-solvent MD on one complex/trimer arm with PCA box, checkpoint/resume, and optional live benchmark."""
    import openmm  # type: ignore[import-not-found]
    import openmm.app as app  # type: ignore[import-not-found]
    import openmm.unit as unit  # type: ignore[import-not-found]

    is_bare = bool(bare_protein or prep_meta.get("bare_protein", False))
    arm_dir.mkdir(parents=True, exist_ok=True)
    if not is_bare:
        verify_pdb_glycosidic_bonds(raw_pdb, prep_meta, max_bond_A=2.2, raise_on_broken=True)
    pca_pdb = arm_dir / f"{arm_name}_pca.pdb"
    solvated_pdb = arm_dir / f"{arm_name}_solvated.pdb"
    system_xml_path = arm_dir / f"{arm_name}_system.xml"
    box_meta_path = arm_dir / f"{arm_name}_box_meta.json"
    state_xml_path = arm_dir / f"{arm_name}_state.xml"
    ckpt_meta_path = arm_dir / f"{arm_name}_ckpt_meta.json"
    traj_pdb = arm_dir / f"{arm_name}_traj.pdb"
    dcd_path = arm_dir / f"{arm_name}_traj.dcd"
    state_csv = arm_dir / f"{arm_name}_state.csv"
    chk_path = arm_dir / f"{arm_name}_state.chk"
    live_path = arm_dir / f"{arm_name}_metrics_live.json"

    def _atomic_write_text(path: Path, text: str) -> None:
        tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)

    def _collect_topology_meta(topo: Any) -> tuple[
        list[int],
        dict[str, list[tuple[int, str, str, str, int, str]]],
        list[int],
        list[tuple[int, str, int]],
        list[str],
    ]:
        s_heavy: list[int] = []
        c_meta: dict[str, list[tuple[int, str, str, str, int, str]]] = {}
        w_o_idx: list[int] = []
        w_o_meta: list[tuple[int, str, int]] = []
        bset = set(binder_chains)
        g_cids: set[str] = set()
        for atom in topo.atoms():
            res = atom.residue
            rn = res.name.strip().upper()
            cid = res.chain.id
            an = atom.name.strip().upper()
            el = atom.element.symbol.upper() if atom.element is not None else an[0]
            if rn in ("HOH", "WAT", "TIP3", "OPC"):
                if el == "O" or an == "O":
                    w_o_idx.append(atom.index)
                    w_o_meta.append(
                        (atom.index, cid, int(res.id) if str(res.id).strip().lstrip("-").isdigit() else 1)
                    )
                continue
            if rn in ("NA", "CL", "K") or el == "H" or an.startswith("H"):
                continue
            s_heavy.append(atom.index)
            rid_i = int(res.id) if str(res.id).strip().lstrip("-").isdigit() else 1
            c_meta.setdefault(cid, []).append((atom.index, an, rn, cid, rid_i, el))
            if cid != target_chain and cid not in bset:
                g_cids.add(cid)
        return s_heavy, c_meta, w_o_idx, w_o_meta, sorted(g_cids)

    saved_box_payload: dict[str, Any] = {}
    if resume_checkpoint and box_meta_path.exists():
        try:
            loaded_bm = json.loads(box_meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded_bm, dict):
                saved_box_payload = loaded_bm
        except Exception:
            saved_box_payload = {}

    topology: Any = None
    init_positions: Any = None
    system: Any = None
    pca_meta: dict[str, Any] = {}
    topo_meta: dict[str, Any] = {}
    rebuilt_from_saved_system = False

    if (
        resume_checkpoint
        and solvated_pdb.exists()
        and solvated_pdb.stat().st_size > 0
        and system_xml_path.exists()
        and system_xml_path.stat().st_size > 0
        and hasattr(openmm, "XmlSerializer")
        and (state_xml_path.exists() or chk_path.exists())
    ):
        try:
            solv_pdb_obj = app.PDBFile(str(solvated_pdb))
            cand_topology = solv_pdb_obj.topology
            cand_positions = solv_pdb_obj.positions
            cand_system = openmm.XmlSerializer.deserialize(system_xml_path.read_text(encoding="utf-8"))
            if int(cand_system.getNumParticles()) != int(cand_topology.getNumAtoms()):
                raise ValueError(
                    f"Saved system/topology particle mismatch: system={cand_system.getNumParticles()} "
                    f"vs pdb={cand_topology.getNumAtoms()}"
                )
            topology = cand_topology
            init_positions = cand_positions
            system = cand_system
            pca_meta = dict(saved_box_payload.get("pca_meta") or {})
            topo_meta = dict(saved_box_payload.get("topo_meta") or {})
            if not topo_meta:
                topo_meta = {
                    "total_solvated_atoms": int(topology.getNumAtoms()),
                    "box_nm": list(pca_meta.get("box_nm") or []),
                }
            rebuilt_from_saved_system = True
            print(
                f"[{_utc_now()}] [{arm_name}] Reusing saved solvated topology/system "
                f"({topology.getNumAtoms()} particles) for checkpoint resume.",
                flush=True,
            )
        except Exception as exc:
            print(
                f"[{_utc_now()}] [{arm_name}] WARNING: failed loading saved solvated.pdb/system.xml ({exc}); "
                "rebuilding solvated system from PCA PDB.",
                flush=True,
            )
            topology = None
            init_positions = None
            system = None
            rebuilt_from_saved_system = False

    if not rebuilt_from_saved_system:
        if resume_checkpoint and isinstance(saved_box_payload.get("pca_meta"), dict) and saved_box_payload["pca_meta"].get("box_nm") and pca_pdb.exists():
            pca_meta = dict(saved_box_payload["pca_meta"])
        elif resume_checkpoint and pca_pdb.exists():
            # Reuse exact PCA-aligned starting structure for coordinate/atom consistency on checkpoint resume
            tf_reuse = compute_pca_box_transform(
                np.asarray(
                    [
                        [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]
                        for ln in pca_pdb.read_text(encoding="utf-8").splitlines()
                        if ln.startswith(("ATOM  ", "HETATM")) and len(ln) >= 54
                    ],
                    dtype=np.float64,
                ),
                padding_nm=padding_nm,
            )
            pca_meta = {
                "in_pdb": str(raw_pdb),
                "out_pdb": str(pca_pdb),
                "padding_nm": float(padding_nm),
                "box_nm": tf_reuse["box_nm"],
                "box_A": tf_reuse["box_A"],
                "reused_for_resume": True,
            }
        else:
            pca_meta = pca_align_pdb(raw_pdb, pca_pdb, padding_nm=padding_nm)

        modeller, ff, topo_meta = build_trimer_openmm_solvated(
            pca_pdb, prep_meta, box_nm=pca_meta["box_nm"], bare_protein=is_bare
        )
        topology = modeller.topology
        init_positions = modeller.positions

        hmr_mass = (float(hmr_amu) * unit.amu) if float(timestep_fs) >= 2.5 else None
        system = ff.createSystem(
            topology,
            nonbondedMethod=app.PME,
            nonbondedCutoff=1.0 * unit.nanometer,
            constraints=app.HBonds,
            rigidWater=True,
            hydrogenMass=hmr_mass,
        )

    solute_heavy_idx, chain_meta, water_o_idx, water_o_meta, glycan_cids = _collect_topology_meta(topology)

    if not rebuilt_from_saved_system:
        restraint = openmm.CustomExternalForce("0.5*k_restraint*periodicdistance(x, y, z, x0, y0, z0)^2")
        restraint.addGlobalParameter("k_restraint", 500.0)
        restraint.addPerParticleParameter("x0")
        restraint.addPerParticleParameter("y0")
        restraint.addPerParticleParameter("z0")
        init_nm = init_positions.value_in_unit(unit.nanometer)
        for idx in solute_heavy_idx:
            p = init_nm[idx]
            restraint.addParticle(idx, [float(p[0]), float(p[1]), float(p[2])])
        system.addForce(restraint)

        barostat = openmm.MonteCarloBarostat(
            float(pressure_atm) * unit.atmosphere, float(temperature_K) * unit.kelvin, 25
        )
        barostat.setRandomNumberSeed(int(velocity_seed))
        system.addForce(barostat)

        _atomic_write_text(
            box_meta_path,
            json.dumps({"pca_meta": pca_meta, "topo_meta": topo_meta}, indent=2) + "\n",
        )
        if hasattr(app, "PDBFile") and hasattr(app.PDBFile, "writeFile"):
            tmp_solv = solvated_pdb.with_name(f".{solvated_pdb.name}.tmp.{os.getpid()}")
            with tmp_solv.open("w", encoding="utf-8") as fh:
                app.PDBFile.writeFile(topology, init_positions, fh, keepIds=True)
            os.replace(tmp_solv, solvated_pdb)
        if hasattr(openmm, "XmlSerializer"):
            _atomic_write_text(system_xml_path, openmm.XmlSerializer.serialize(system))

    integrator = openmm.LangevinMiddleIntegrator(
        float(temperature_K) * unit.kelvin,
        1.0 / unit.picosecond,
        float(timestep_fs) * unit.femtosecond,
    )
    integrator.setRandomNumberSeed(int(velocity_seed))

    avail = [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())]
    plat_name = w12md.select_openmm_platform_name(platform_req, avail)
    platform = openmm.Platform.getPlatformByName(plat_name)
    props = {"Precision": "mixed"} if plat_name in ("CUDA", "OpenCL") else {}
    sim = (
        app.Simulation(topology, system, integrator, platform, props)
        if props
        else app.Simulation(topology, system, integrator, platform)
    )
    sim.context.setPositions(init_positions)

    class _TrimerPDBReporter:
        def __init__(self, path: Path, interval: int, *, append: bool = False, init_model: int = 0) -> None:
            self._interval = int(interval)
            self._model = int(init_model)
            self._fh = path.open("a" if append else "w", encoding="utf-8")

        def describeNextReport(self, simulation: Any) -> tuple[int, bool, bool, bool, bool, bool]:
            steps = self._interval - (simulation.currentStep % self._interval)
            return (steps, True, False, False, False, False)

        def write_state(self, state: Any) -> None:
            pos_A = np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.angstrom), dtype=np.float64)
            bv = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom)
            box_A = np.asarray([float(bv[0][0]), float(bv[1][1]), float(bv[2][2])], dtype=np.float64)
            cmap = {cid: pos_A[[r[0] for r in recs]] for cid, recs in chain_meta.items()}
            w_xyz = pos_A[water_o_idx] if water_o_idx else np.zeros((0, 3), dtype=np.float64)
            rec = recenter_trimer_pbc(
                chain_xyz_map=cmap,
                target_chain=target_chain,
                binder_chains=binder_chains,
                glycan_chains=glycan_cids,
                water_o_xyz=w_xyz,
                box_A=box_A,
                water_shell_A=DEFAULT_WATER_SHELL_A,
            )
            self._model += 1
            self._fh.write(f"MODEL     {self._model:4d}\n")
            self._fh.write(
                f"CRYST1{box_A[0]:9.3f}{box_A[1]:9.3f}{box_A[2]:9.3f}  90.00  90.00  90.00 P 1           1\n"
            )
            ser = 0
            ordered_cids = [target_chain, *[c for c in binder_chains if c in chain_meta], *glycan_cids]
            for cid in ordered_cids:
                recs = chain_meta.get(cid)
                nxyz = rec["chain_xyz_map"].get(cid)
                if not recs or nxyz is None:
                    continue
                rec_type = "HETATM" if cid in glycan_cids else "ATOM"
                for (_, an, rn, rcid, rid, el), pt in zip(recs, nxyz):
                    ser += 1
                    self._fh.write(w12md._format_pdb_atom(rec_type, ser, an, rn, rcid, rid, pt[0], pt[1], pt[2], el))
            for w_idx, pt in zip(rec["water_keep_indices"], rec["water_o_xyz"]):
                ser += 1
                _, wcid, wrid = water_o_meta[int(w_idx)]
                self._fh.write(w12md._format_pdb_atom("HETATM", ser, "O", "HOH", wcid, wrid % 9999, pt[0], pt[1], pt[2], "O"))
            self._fh.write("ENDMDL\n")
            self._fh.flush()

        def report(self, simulation: Any, state: Any) -> None:
            self.write_state(state)

        def close(self) -> None:
            self._fh.write("END\n")
            self._fh.close()

    report_steps = max(1, int(round((float(save_interval_ps) * 1000.0) / float(timestep_fs))))
    chk_ps = max(float(save_interval_ps), float(checkpoint_every_ns) * 1000.0)
    chk_steps = max(report_steps, int(round((chk_ps * 1000.0) / float(timestep_fs))))
    total_mass_g = sum(
        float(system.getParticleMass(i).value_in_unit(unit.dalton)) for i in range(system.getNumParticles())
    ) / 6.02214076e23
    physical_dof = w12md.compute_system_physical_dof(system)

    t_prod_start = time.time()
    live_target_steps = max(1, int(round((float(duration_ns) * 1e6) / float(timestep_fs))))

    class _LiveRep:
        def __init__(self, interval: int, *, start_step: int = 0) -> None:
            self._interval = int(interval)
            self._start_step = int(start_step)

        def describeNextReport(self, simulation: Any) -> tuple[int, bool, bool, bool, bool, bool]:
            steps = self._interval - (simulation.currentStep % self._interval)
            return (steps, False, False, False, True, False)

        def report(self, simulation: Any, state: Any) -> None:
            cur_step = int(simulation.currentStep)
            sim_ns = (cur_step * float(timestep_fs)) / 1e6
            session_ns = max(0.0, ((cur_step - self._start_step) * float(timestep_fs)) / 1e6)
            elapsed = max(1e-3, time.time() - t_prod_start)
            ns_day = (session_ns / elapsed) * 86400.0
            vol_ml = float(state.getPeriodicBoxVolume().value_in_unit(unit.nanometer**3)) * 1e-21
            dens = (total_mass_g / vol_ml) if vol_ml > 0 else 0.0
            ke_kj = float(state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole))
            temp_k = (2.0 * ke_kj) / (physical_dof * 0.008314462618)
            payload = {
                "arm": arm_name,
                "platform": plat_name,
                "step": cur_step,
                "target_steps": live_target_steps,
                "sim_time_ns": round(sim_ns, 4),
                "target_ns": round((live_target_steps * float(timestep_fs)) / 1e6, 4),
                "temperature_K": round(temp_k, 1),
                "density_g_ml": round(dens, 4),
                "ns_per_day": round(ns_day, 2),
                "updated_utc": _utc_now(),
            }
            live_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def _save_portable_state_and_meta(simulation: Any, cur_step_val: int) -> None:
        if hasattr(simulation, "saveState"):
            tmp_xml = state_xml_path.with_name(f".{state_xml_path.name}.tmp.{os.getpid()}")
            simulation.saveState(str(tmp_xml))
            os.replace(tmp_xml, state_xml_path)
        sim_ns_val = (int(cur_step_val) * float(timestep_fs)) / 1e6
        n_atoms_val = (
            int(topo_meta["total_solvated_atoms"])
            if "total_solvated_atoms" in topo_meta
            else int(topology.getNumAtoms() if hasattr(topology, "getNumAtoms") else system.getNumParticles())
        )
        meta_payload = {
            "arm": arm_name,
            "step": int(cur_step_val),
            "sim_time_ns": round(sim_ns_val, 6),
            "total_solvated_atoms": n_atoms_val,
            "updated_utc": _utc_now(),
        }
        _atomic_write_text(ckpt_meta_path, json.dumps(meta_payload, indent=2) + "\n")

    class _CheckpointSyncHook:
        def __init__(self, interval: int, cb: Callable[[int, float], None] | None) -> None:
            self._interval = int(interval)
            self._cb = cb

        def describeNextReport(self, simulation: Any) -> tuple[int, bool, bool, bool, bool, bool]:
            steps = self._interval - (simulation.currentStep % self._interval)
            return (steps, False, False, False, False, False)

        def report(self, simulation: Any, state: Any) -> None:
            cur_step_val = int(simulation.currentStep)
            sim_ns = (cur_step_val * float(timestep_fs)) / 1e6
            _save_portable_state_and_meta(simulation, cur_step_val)
            if self._cb is not None:
                self._cb(cur_step_val, sim_ns)

    want_resume = bool(resume_checkpoint and (state_xml_path.exists() or chk_path.exists()))
    resumed_from_chk = False
    cur_step = 0
    if want_resume:
        loaded_ok = False
        load_errors: list[str] = []
        if state_xml_path.exists() and hasattr(sim, "loadState"):
            try:
                sim.loadState(str(state_xml_path))
                loaded_ok = True
            except Exception as exc:
                load_errors.append(f"state.xml: {exc}")
        if not loaded_ok and chk_path.exists():
            try:
                sim.loadCheckpoint(str(chk_path))
                loaded_ok = True
            except Exception as exc:
                load_errors.append(f"state.chk: {exc}")
        if loaded_ok:
            resumed_from_chk = True
            sim.context.setParameter("k_restraint", 0.0)
            ctx_step = int(sim.context.getState().getStepCount())
            meta_step = 0
            if ckpt_meta_path.exists():
                try:
                    meta_step = int(json.loads(ckpt_meta_path.read_text(encoding="utf-8")).get("step", 0))
                except Exception:
                    meta_step = 0
            cur_step = meta_step if meta_step > 0 else ctx_step
            sim.currentStep = cur_step
        else:
            print(
                f"[{_utc_now()}] [{arm_name}] WARNING: checkpoint resume failed ({'; '.join(load_errors)}); "
                "falling back to fresh minimization/equilibration.",
                flush=True,
            )
            sim.context.setPositions(init_positions)
            sim.context.setParameter("k_restraint", 500.0)
            sim.currentStep = 0
            cur_step = 0

    if resumed_from_chk:
        resume_modes = w12md.resolve_checkpoint_resume_modes(
            True,
            traj_pdb=traj_pdb,
            dcd_path=dcd_path,
            state_csv=state_csv,
            start_step_offset=cur_step,
            report_steps=report_steps,
        )
        if resume_modes["pdb_append"] and traj_pdb.exists():
            kept_models = w12md.truncate_pdb_trajectory_models(
                traj_pdb, int(resume_modes["expected_pdb_models"])
            )
            init_model_idx = int(kept_models)
        else:
            init_model_idx = 0
    else:
        cur_step = 0
        resume_modes = w12md.resolve_checkpoint_resume_modes(
            False,
            traj_pdb=traj_pdb,
            dcd_path=dcd_path,
            state_csv=state_csv,
            start_step_offset=0,
            report_steps=report_steps,
        )
        init_model_idx = 0

    pdb_rep = _TrimerPDBReporter(
        traj_pdb,
        report_steps,
        append=bool(resume_modes["pdb_append"]),
        init_model=init_model_idx,
    )
    budget_map: dict[str, float] | None = None
    live_ns_per_day = 0.0
    early_stop_payload: dict[str, Any] | None = None
    early_stop_path = arm_dir / "early_stop.json"
    es_cfg = early_stop_config or w12md.MDEarlyStopConfig(
        enabled=bool(early_stop),
        check_every_ns=float(early_stop_check_ns),
    )
    monitor = w12md.MDEarlyStopMonitor(
        topology=topology,
        target_chain=target_chain,
        binder_chains=binder_chains,
        glycan_cids=() if is_bare else glycan_cids,
        config=es_cfg,
    )
    try:
        if resumed_from_chk and not resume_modes["pdb_append"]:
            # Fresh Colab VM resuming from synced checkpoint without prior traj_pdb: record resumed state as MODEL 1
            pdb_rep.write_state(sim.context.getState(getPositions=True, enforcePeriodicBox=False))
        elif not resumed_from_chk:
            # 1) Minimize -> record Reference Frame 0
            sim.minimizeEnergy(maxIterations=1000)
            min_state = sim.context.getState(getPositions=True, enforcePeriodicBox=False)
            pdb_rep.write_state(min_state)
            min_pos_A = np.asarray(min_state.getPositions(asNumpy=True).value_in_unit(unit.angstrom), dtype=np.float64)
            min_bv = min_state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom)
            min_box_A = np.asarray([float(min_bv[0][0]), float(min_bv[1][1]), float(min_bv[2][2])], dtype=np.float64)
            monitor.initialize_reference(min_pos_A, min_box_A)
            if es_cfg.enabled:
                f0_ev = monitor.evaluate_frame0(pos_A=min_pos_A, box_A=min_box_A, step=0)
                if f0_ev["triggered"]:
                    early_stop_payload = {
                        "early_stopped": True,
                        "status": "early_stop",
                        "arm": arm_name,
                        "reason": f0_ev["reason"],
                        "ns_elapsed": 0.0,
                        "step": 0,
                        "metrics": f0_ev["metrics"],
                        "history": f0_ev["history"],
                        "triggered_utc": _utc_now(),
                    }
                    _atomic_write_text(early_stop_path, json.dumps(early_stop_payload, indent=2) + "\n")
                    print(
                        f"[{_utc_now()}] [{arm_name}] MD EARLY_STOP at 0.00 ns: {f0_ev['reason']}",
                        flush=True,
                    )

            if early_stop_payload is None:
                # 2) Staged equilibration (500 -> 100 -> 0 kJ/mol/nm^2)
                sim.context.setVelocitiesToTemperature(float(temperature_K) * unit.kelvin, int(velocity_seed))
                equil_steps = max(2, int(round((float(equil_ps) * 1000.0) / float(timestep_fs))))
                for k_val in (500.0, 100.0):
                    sim.context.setParameter("k_restraint", float(k_val))
                    sim.step(max(1, equil_steps // 2))
                sim.context.setParameter("k_restraint", 0.0)
            sim.currentStep = 0
            cur_step = 0

        if resumed_from_chk:
            init_pos_A = np.asarray(
                init_positions.value_in_unit(unit.angstrom)
                if hasattr(init_positions, "value_in_unit")
                else np.asarray(init_positions, dtype=np.float64) * 10.0,
                dtype=np.float64,
            )
            _r_st = sim.context.getState()
            if hasattr(_r_st, "getPeriodicBoxVectors"):
                _r_bv = _r_st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom)
                init_box_A = np.asarray([float(_r_bv[0][0]), float(_r_bv[1][1]), float(_r_bv[2][2])], dtype=np.float64)
            else:
                init_box_A = None
            monitor.initialize_reference(init_pos_A, init_box_A)

        sim.reporters.append(pdb_rep)
        sim.reporters.append(app.CheckpointReporter(str(chk_path), chk_steps))
        sim.reporters.append(_LiveRep(report_steps, start_step=cur_step))
        sim.reporters.append(_CheckpointSyncHook(chk_steps, on_checkpoint))
        sim.reporters.append(
            app.StateDataReporter(
                str(state_csv),
                report_steps,
                step=True,
                potentialEnergy=True,
                temperature=True,
                density=True,
                speed=True,
                append=bool(resume_modes["csv_append"]),
            )
        )
        dcd_kwargs: dict[str, Any] = {
            "enforcePeriodicBox": False,
            "append": bool(resume_modes["dcd_append"] and dcd_path.exists()),
        }
        if protein_only_dcd and hasattr(topology, "atoms"):
            solute_all_idx = [
                int(atom.index)
                for atom in topology.atoms()
                if atom.residue.name.strip().upper() not in ("HOH", "WAT", "TIP3", "OPC", "NA", "CL", "K")
            ]
            if solute_all_idx:
                try:
                    sig_dcd = inspect.signature(app.DCDReporter)
                    if "atomSubset" in sig_dcd.parameters:
                        dcd_kwargs["atomSubset"] = solute_all_idx
                except Exception:
                    pass
                prot_top_pdb = arm_dir / f"{arm_name}_protein_top.pdb"
                if (not prot_top_pdb.exists()) and hasattr(app, "PDBFile") and hasattr(app.PDBFile, "writeFile") and hasattr(app, "Modeller"):
                    try:
                        sol_mod = app.Modeller(topology, init_positions)
                        sol_mod.delete([r for r in sol_mod.topology.residues() if r.name.strip().upper() in ("HOH", "WAT", "TIP3", "OPC", "NA", "CL", "K")])
                        with prot_top_pdb.open("w", encoding="utf-8") as ptf:
                            app.PDBFile.writeFile(sol_mod.topology, sol_mod.positions, ptf, keepIds=True)
                    except Exception:
                        pass
        sim.reporters.append(
            app.DCDReporter(
                str(dcd_path),
                report_steps,
                **dcd_kwargs,
            )
        )

        t_prod_start = time.time()
        ran_steps = cur_step
        if early_stop_payload is None and (not resumed_from_chk) and benchmark_first_ns is not None and float(benchmark_first_ns) > 0.0:
            bench_steps = max(1, int(round((float(benchmark_first_ns) * 1e6) / float(timestep_fs))))
            t_b0 = time.time()
            sim.step(bench_steps)
            t_b1 = max(1e-3, time.time() - t_b0)
            ran_steps += bench_steps
            live_ns_per_day = (float(benchmark_first_ns) / t_b1) * 86400.0
            if deadline_epoch is not None:
                rem_s = max(60.0, deadline_epoch - time.time())
                budget_map = budget_arm_durations(
                    live_ns_per_day, rem_s, already_run_ns_arm1=float(benchmark_first_ns)
                )
                duration_ns = float(budget_map[arm_name])
                live_target_steps = max(ran_steps, int(round((duration_ns * 1e6) / float(timestep_fs))))
            print(
                f"[{_utc_now()}] [{arm_name}] 0.1ns benchmark: {t_b1:.1f}s -> live_ns_per_day={live_ns_per_day:.2f}, "
                f"budgeted={budget_map}",
                flush=True,
            )

        rem_steps = 0 if early_stop_payload is not None else max(0, live_target_steps - ran_steps)
        check_steps = (
            max(1, int(round((float(es_cfg.check_every_ns) * 1e6) / float(timestep_fs))))
            if (es_cfg.enabled and float(es_cfg.check_every_ns) > 0.0)
            else 0
        )
        if rem_steps > 0:
            if check_steps > 0:
                steps_left = rem_steps
                while steps_left > 0:
                    cur_s = int(sim.currentStep)
                    next_chk_s = ((cur_s // check_steps) + 1) * check_steps
                    chunk = min(steps_left, max(1, next_chk_s - cur_s))
                    sim.step(chunk)
                    steps_left -= chunk
                    after_s = int(sim.currentStep)
                    if after_s >= next_chk_s:
                        cur_state = sim.context.getState(getPositions=True, getEnergy=True, enforcePeriodicBox=False)
                        pos_A = np.asarray(
                            cur_state.getPositions(asNumpy=True).value_in_unit(unit.angstrom), dtype=np.float64
                        )
                        bv = cur_state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom)
                        box_A = np.asarray([float(bv[0][0]), float(bv[1][1]), float(bv[2][2])], dtype=np.float64)
                        pe_kj = (
                            float(cur_state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
                            if hasattr(cur_state, "getPotentialEnergy")
                            else None
                        )
                        sim_ns_now = (after_s * float(timestep_fs)) / 1e6
                        ev = monitor.evaluate(
                            sim_ns=sim_ns_now,
                            step=after_s,
                            pos_A=pos_A,
                            box_A=box_A,
                            potential_energy_kj_mol=pe_kj,
                        )
                        if ev["triggered"]:
                            if ev.get("positions_finite", True):
                                pdb_rep.write_state(cur_state)
                            early_stop_payload = {
                                "early_stopped": True,
                                "status": "early_stop",
                                "arm": arm_name,
                                "reason": ev["reason"],
                                "ns_elapsed": ev["ns_elapsed"],
                                "step": ev["step"],
                                "metrics": ev["metrics"],
                                "history": ev["history"],
                                "triggered_utc": _utc_now(),
                            }
                            _atomic_write_text(early_stop_path, json.dumps(early_stop_payload, indent=2) + "\n")
                            print(
                                f"[{_utc_now()}] [{arm_name}] MD EARLY_STOP at {ev['ns_elapsed']:.2f} ns: {ev['reason']}",
                                flush=True,
                            )
                            break
            else:
                sim.step(rem_steps)
        sim.saveCheckpoint(str(chk_path))
        fin_step = int(sim.currentStep)
        _save_portable_state_and_meta(sim, fin_step)
        if on_checkpoint is not None:
            on_checkpoint(fin_step, (fin_step * float(timestep_fs)) / 1e6)
    finally:
        pdb_rep.close()

    total_prod_s = max(1e-3, time.time() - t_prod_start)
    executed_steps = int(sim.currentStep)
    actual_ns = (executed_steps * float(timestep_fs)) / 1e6 if early_stop_payload is not None else (live_target_steps * float(timestep_fs)) / 1e6
    if live_ns_per_day <= 0.0:
        live_ns_per_day = (actual_ns / total_prod_s) * 86400.0

    final_pdb = arm_dir / f"{arm_name}_final.pdb"
    st_fin = sim.context.getState(getPositions=True)
    if early_stop_payload is None or early_stop_payload.get("metrics", {}).get("positions_finite", True):
        with final_pdb.open("w", encoding="utf-8") as fh:
            app.PDBFile.writeFile(sim.topology, st_fin.getPositions(), fh, keepIds=True)

    return {
        "arm": arm_name,
        "backend": "openmm",
        "platform": plat_name,
        "pca_box": pca_meta,
        **topo_meta,
        "resumed_from_checkpoint": bool(resumed_from_chk),
        "duration_ns": round(actual_ns, 3),
        "live_ns_per_day": round(live_ns_per_day, 2),
        "budget_map_ns": budget_map,
        "prod_wall_s": round(total_prod_s, 1),
        "save_interval_ps": float(save_interval_ps),
        "early_stopped": early_stop_payload is not None,
        "early_stop": early_stop_payload,
        "early_stop_json": str(early_stop_path) if early_stop_payload is not None else None,
        "traj_pdb": str(traj_pdb),
        "traj_dcd": str(dcd_path),
        "final_pdb": str(final_pdb),
        "state_csv": str(state_csv),
        "checkpoint_path": str(chk_path),
        "state_xml_path": str(state_xml_path),
        "solvated_pdb": str(solvated_pdb),
        "system_xml_path": str(system_xml_path),
        "box_meta_path": str(box_meta_path),
        "ckpt_meta_path": str(ckpt_meta_path),
    }


def run_mock_trimer_arm(
    *,
    arm_name: str,
    raw_pdb: Path,
    arm_dir: Path,
    padding_nm: float = DEFAULT_PADDING_NM,
    duration_ns: float = 1.5,
    save_interval_ps: float = 50.0,
    seed: int = 101,
) -> dict[str, Any]:
    """Deterministic offline mock MD trajectory generator for unit testing (`A3G3F`, `A4G2F-Iso1`, `A3G0F`)."""
    arm_dir.mkdir(parents=True, exist_ok=True)
    pca_pdb = arm_dir / f"{arm_name}_pca.pdb"
    pca_meta = pca_align_pdb(raw_pdb, pca_pdb, padding_nm=padding_nm)
    lines = [ln for ln in pca_pdb.read_text(encoding="utf-8").splitlines() if ln.startswith(("ATOM  ", "HETATM"))]
    n_frames = max(4, int(round(duration_ns * 1000.0 / save_interval_ps)) + 1)
    rng = np.random.default_rng(int(seed) ^ (hash(arm_name) & 0xFFFF))
    traj_pdb = arm_dir / f"{arm_name}_traj.pdb"
    box_A = pca_meta["box_A"]
    out: list[str] = []
    for fi in range(n_frames):
        out.append(f"MODEL     {fi + 1:4d}\n")
        out.append(f"CRYST1{box_A[0]:9.3f}{box_A[1]:9.3f}{box_A[2]:9.3f}  90.00  90.00  90.00 P 1           1\n")
        for ln in lines:
            x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
            jit = rng.normal(0.0, 0.05, size=3) if fi > 0 else np.zeros(3)
            if arm_name == "n624_a3g0f" and ln[21:22].strip() in ("B", "C", "D") and fi > 0:
                jit[0] += 4.0 * (fi / max(1, n_frames - 1))
            out.append(f"{ln[:30]}{x + jit[0]:8.3f}{y + jit[1]:8.3f}{z + jit[2]:8.3f}{ln[54:]}\n")
        out.append("ENDMDL\n")
    out.append("END\n")
    traj_pdb.write_text("".join(out), encoding="utf-8")
    return {
        "arm": arm_name,
        "backend": "mock",
        "platform": "mock",
        "pca_box": pca_meta,
        "total_solvated_atoms": pca_meta["est_opc_atoms"],
        "duration_ns": float(duration_ns),
        "live_ns_per_day": 60.0,
        "save_interval_ps": float(save_interval_ps),
        "traj_pdb": str(traj_pdb),
    }


# ---------------------------------------------------------------------------
# Post-Equilibration Quantitative Analysis (`f_3Gal`, BSA, Salt Bridges, Clashes)
# ---------------------------------------------------------------------------
def _find_w181_ring_indices(b_ch: structure.ChainAtoms) -> list[int]:
    """Find conserved Gal-3 `W181` (1-based local `69`) aromatic ring atom indices (fallback: all TRP rings)."""
    idx_list: list[int] = []
    ring_names = structure.AROMATIC_RING_ATOMS["TRP"]
    for r_idx, (rid, rn) in enumerate(zip(b_ch.resids, b_ch.resnames)):
        if int(rid) == GAL3_W181_LOCAL_RESID and rn.strip().upper() == "TRP":
            idx_list.extend(
                int(ai) for ai in b_ch._res_atom_indices[r_idx] if b_ch.atom_names[ai].strip().upper() in ring_names
            )
    if not idx_list:
        for r_idx, rn in enumerate(b_ch.resnames):
            if rn.strip().upper() == "TRP":
                idx_list.extend(
                    int(ai) for ai in b_ch._res_atom_indices[r_idx] if b_ch.atom_names[ai].strip().upper() in ring_names
                )
    return idx_list


def _compute_sushi4_bsa_on_frame(
    t_ch: structure.ChainAtoms,
    binder_xyz: np.ndarray,
    binder_rad: np.ndarray,
    *,
    s4_polar_idx: Sequence[int],
    s4_hyd_idx: Sequence[int],
) -> tuple[float, float]:
    q_s4 = list(s4_polar_idx) + list(s4_hyd_idx)
    if not q_s4 or len(binder_xyz) == 0:
        return 0.0, 0.0
    t_rad = np.asarray([solubility.VDW.get(e.upper(), 1.70) for e in t_ch.elements], dtype=np.float64)
    sasa_apo = structure._subset_atom_sasa_exact(t_ch.xyz, t_rad, q_s4)
    sasa_holo = structure._subset_atom_sasa_exact(
        np.vstack([t_ch.xyz, binder_xyz]), np.concatenate([t_rad, binder_rad]), q_s4
    )
    n_pol = len(s4_polar_idx)
    pol_bsa = max(0.0, float(np.sum(sasa_apo[:n_pol] - sasa_holo[:n_pol])))
    hyd_bsa = max(0.0, float(np.sum(sasa_apo[n_pol:] - sasa_holo[n_pol:])))
    return pol_bsa, hyd_bsa


def _compute_total_glycan_bsa_on_frame(
    t_ch: structure.ChainAtoms,
    gly_chains: Mapping[str, structure.ChainAtoms],
    binder_xyz: np.ndarray,
    binder_rad: np.ndarray,
) -> float:
    if not gly_chains or len(binder_xyz) == 0:
        return 0.0
    g_xyz_parts = [ch.xyz for _, ch in sorted(gly_chains.items()) if len(ch.xyz) > 0]
    g_rad_parts = [
        np.asarray([solubility.VDW.get(e.upper(), 1.70) for e in ch.elements], dtype=np.float64)
        for _, ch in sorted(gly_chains.items())
        if len(ch.xyz) > 0
    ]
    if not g_xyz_parts:
        return 0.0
    t_rad = np.asarray([solubility.VDW.get(e.upper(), 1.70) for e in t_ch.elements], dtype=np.float64)
    g_all_xyz = np.vstack(g_xyz_parts)
    g_all_rad = np.concatenate(g_rad_parts)
    t_off = len(t_ch.xyz)
    base_xyz = np.vstack([t_ch.xyz, g_all_xyz])
    base_rad = np.concatenate([t_rad, g_all_rad])
    q_gly = list(range(t_off, len(base_xyz)))
    sasa_no_b = structure._subset_atom_sasa_exact(base_xyz, base_rad, q_gly)
    sasa_with_b = structure._subset_atom_sasa_exact(
        np.vstack([base_xyz, binder_xyz]), np.concatenate([base_rad, binder_rad]), q_gly
    )
    return max(0.0, float(np.sum(sasa_no_b - sasa_with_b)))


def analyze_trimer_stage3_arm(
    *,
    arm_name: str,
    traj_pdb: Path,
    af3_json_path: Path | None = None,
    save_interval_ps: float = DEFAULT_SAVE_INTERVAL_PS,
    equil_discard_ns: float = DEFAULT_EQUIL_DISCARD_NS,
    binder_chains: Sequence[str] = ("B", "C", "D"),
    target_chain: str = "A",
    full_bare_map: structure.FullBareStericMap | None = None,
    pocket3_chain_override: str | None = None,
    bare_protein: bool = False,
) -> dict[str, Any]:
    """Compute post-equilibration `f_3Gal`, per-Gal H-bonds, Pocket 3 occupancy, Sushi 4 BSA/salt-bridges, and full994 clashes."""
    frames = load_multimodel_trimer_frames(
        traj_pdb, target_chain=target_chain, binder_chains=binder_chains
    )
    if not frames:
        raise ValueError(f"Zero frames in {traj_pdb}")
    f0 = frames[0]
    t0: structure.ChainAtoms = f0["target"]
    prod_frames = frames[1:] if len(frames) > 1 else frames
    discard_n = int(round((float(equil_discard_ns) * 1000.0) / max(1e-3, float(save_interval_ps))))
    if discard_n >= len(prod_frames):
        discard_n = max(0, len(prod_frames) // 4)
    eval_frames = prod_frames[discard_n:]
    n_ev = max(1, len(eval_frames))

    af3_payload = (
        json.loads(af3_json_path.read_text(encoding="utf-8"))
        if (af3_json_path is not None and af3_json_path.exists())
        else {}
    )
    has_glycan = (not bare_protein) and bool(f0["glycan_chains"])
    if has_glycan:
        cx0 = structure.ComplexCoords(
            target=t0,
            binder=f0["binders"][binder_chains[0]],
            all_chains=f0["all_chains"],
            glycan_chains=f0["glycan_chains"],
        )
        roles = w14b.resolve_glycan_role_chains(None, cx0, af3_json=af3_payload, target_chain=target_chain)
        gal_arm_chains: dict[str, str | None] = roles["gal_arm_chains"]
        fuc_chains: list[str] = roles["fuc_chains"]
    else:
        gal_arm_chains = {"L": None, "M": None, "N": None}
        fuc_chains = []

    # Map each present Gal arm to its Frame-0 docked binder chain (e.g. L->B, M->C, N->D)
    arm_to_bchain: dict[str, str] = {}
    for arm, gcid in gal_arm_chains.items():
        if gcid is None or gcid not in f0["glycan_chains"]:
            continue
        g_cen = f0["glycan_chains"][gcid].xyz.mean(axis=0)
        best_bc = binder_chains[0]
        best_d = 999.0
        for bcid in binder_chains:
            bch = f0["binders"].get(bcid)
            if bch is None:
                continue
            d = float(np.min(np.linalg.norm(bch.xyz - g_cen[None, :], axis=1)))
            if d < best_d:
                best_d = d
                best_bc = bcid
        arm_to_bchain[arm] = best_bc

    used_bcs = set(arm_to_bchain.values())
    free_bcs = [c for c in binder_chains if c not in used_bcs]
    pocket3_chain = pocket3_chain_override or arm_to_bchain.get("N") or (free_bcs[0] if free_bcs else binder_chains[-1])

    # Identify Sushi 4 polar/hyd indices on Chain A (1..72 local = 549..620 mature)
    offset = w14._mature_range_to_target_offset(t0)
    s4_polar_idx: list[int] = []
    s4_hyd_idx: list[int] = []
    t_charged_atoms: dict[tuple[int, str, str], int] = {}
    t_polar_atoms: list[tuple[int, str, str, int]] = []
    for r_idx, (rid, rn) in enumerate(zip(t0.resids, t0.resnames)):
        m_rid = int(rid) + offset
        if 549 <= m_rid <= 620:
            rn_u = "ASN" if rn.upper() == "NLN" else rn.upper()
            aa1 = AA3_TO_1.get(rn_u, "X")
            for ai in t0._res_atom_indices[r_idx]:
                if aa1 in solubility.HYDROPHOBIC:
                    s4_hyd_idx.append(int(ai))
                else:
                    s4_polar_idx.append(int(ai))
                el = t0.elements[ai].strip().upper()
                an = t0.atom_names[ai].strip().upper()
                if el in ("N", "O"):
                    t_polar_atoms.append((int(rid), rn_u, an, int(ai)))
                    if (rn_u in ("ARG", "LYS", "HIS") and an in ("NH1", "NH2", "NE", "NZ", "ND1", "NE2")) or (
                        rn_u in ("ASP", "GLU") and an in ("OD1", "OD2", "OE1", "OE2")
                    ):
                        t_charged_atoms[(int(rid), rn_u, an)] = int(ai)

    # Precompute Reference Frame 0 arrays for RMSD and BSA retention
    t0_ca = t0.ca_coords()
    b0_ca_all = np.vstack([f0["binders"][c].ca_coords() for c in binder_chains if c in f0["binders"]])
    g0_parts = [ch.xyz for _, ch in sorted(f0["glycan_chains"].items()) if len(ch.xyz) > 0]
    g0_all = np.vstack(g0_parts) if g0_parts else np.zeros((0, 3), dtype=np.float64)
    ref_if = np.vstack([b0_ca_all, g0_all]) if len(g0_all) > 0 else b0_ca_all

    b0_xyz = np.vstack([f0["binders"][c].xyz for c in binder_chains if c in f0["binders"]])
    b_rad = np.concatenate(
        [
            np.asarray([solubility.VDW.get(e.upper(), 1.70) for e in f0["binders"][c].elements], dtype=np.float64)
            for c in binder_chains
            if c in f0["binders"]
        ]
    )
    gly_bsa0 = _compute_total_glycan_bsa_on_frame(t0, f0["glycan_chains"], b0_xyz, b_rad)

    per_arm_o34_ok = {a: 0 for a in ("L", "M", "N")}
    per_arm_chpi_ok = {a: 0 for a in ("L", "M", "N")}
    per_arm_locked = {a: 0 for a in ("L", "M", "N")}
    per_arm_o34_dists: dict[str, list[float]] = {a: [] for a in ("L", "M", "N")}
    per_arm_chpi_dists: dict[str, list[float]] = {a: [] for a in ("L", "M", "N")}
    per_arm_hb_counts: dict[str, list[int]] = {a: [] for a in ("L", "M", "N")}
    per_arm_hb_occ: dict[str, dict[str, int]] = {a: {} for a in ("L", "M", "N")}

    n_frames_3gal = 0
    n_frames_2gal = 0
    n_frames_ge1gal = 0
    total_sugar_hb_counts: list[int] = []
    sugar_bsa_vals: list[float] = []
    s4_polar_bsa_vals: list[float] = []
    s4_hyd_bsa_vals: list[float] = []
    s4_hb_counts: list[int] = []
    s4_sb_occ: dict[str, int] = {}
    s4_hb_occ: dict[str, int] = {}
    fb_clashes_list: list[int] = []
    fuc_c45_list: list[int] = []
    if_rmsds: list[float] = []
    gly_rmsds: list[float] = []
    t_ca_rmsds: list[float] = []
    b_ca_rmsds: list[float] = []
    p3_min_dists: list[float] = []
    p3_contacts_45: list[int] = []

    # Sample BSA every max(1, len // 20) frames (fast exact Shrake-Rupley SASA)
    bsa_stride = max(1, n_ev // 20)

    for fi, fr in enumerate(eval_frames):
        tf: structure.ChainAtoms = fr["target"]
        binders: dict[str, structure.ChainAtoms] = fr["binders"]
        glys: dict[str, structure.ChainAtoms] = fr["glycan_chains"]

        b_xyz = np.vstack([binders[c].xyz for c in binder_chains if c in binders])
        b_pol_pts: list[np.ndarray] = []
        b_pol_labels: list[str] = []
        b_charged_list: list[tuple[str, str, int, np.ndarray]] = []
        for bcid in binder_chains:
            bch = binders.get(bcid)
            if bch is None:
                continue
            for r_idx, (rid, rn) in enumerate(zip(bch.resids, bch.resnames)):
                rn_u = rn.strip().upper()
                for ai in bch._res_atom_indices[r_idx]:
                    el = bch.elements[ai].strip().upper()
                    an = bch.atom_names[ai].strip().upper()
                    if el in ("N", "O"):
                        b_pol_pts.append(bch.xyz[ai])
                        b_pol_labels.append(f"{bcid}:{rn_u}{int(rid)}.{an}")
                        if (rn_u in ("ARG", "LYS", "HIS") and an in ("NH1", "NH2", "NE", "NZ", "ND1", "NE2")) or (
                            rn_u in ("ASP", "GLU") and an in ("OD1", "OD2", "OE1", "OE2")
                        ):
                            b_charged_list.append((bcid, rn_u, int(rid), bch.xyz[ai]))
        b_pol_arr = np.asarray(b_pol_pts, dtype=np.float64) if b_pol_pts else np.zeros((0, 3), dtype=np.float64)
        b_pol_tree = cKDTree(b_pol_arr) if len(b_pol_arr) > 0 else None

        # 1) Per-Gal O3/O4 <= 3.5 A + W181 CH-pi <= 4.5 A + per-Gal H-bonds
        arms_locked_this_frame = 0
        for arm in ("L", "M", "N"):
            gcid = gal_arm_chains.get(arm)
            gch = glys.get(gcid) if gcid is not None else None
            if gch is None or len(gch.xyz) == 0 or b_pol_tree is None:
                per_arm_hb_counts[arm].append(0)
                continue
            o34_idx = [i for i, an in enumerate(gch.atom_names) if an.strip().upper() in ("O3", "O4")]
            d_o34 = float(np.min(b_pol_tree.query(gch.xyz[o34_idx])[0])) if o34_idx else 99.9
            per_arm_o34_dists[arm].append(d_o34)
            o34_ok = d_o34 <= 3.5

            ring_idx = [
                i for i, an in enumerate(gch.atom_names) if an.strip().upper() in structure.PYRANOSE_RING_ATOMS
            ]
            g_ring_xyz = gch.xyz[ring_idx] if ring_idx else gch.xyz
            d_chpi = 99.9
            for bcid in binder_chains:
                bch = binders.get(bcid)
                if bch is None:
                    continue
                w_idx = _find_w181_ring_indices(bch)
                if w_idx:
                    d_w = float(np.min(np.linalg.norm(bch.xyz[w_idx][:, None, :] - g_ring_xyz[None, :, :], axis=-1)))
                    if d_w < d_chpi:
                        d_chpi = d_w
            per_arm_chpi_dists[arm].append(d_chpi)
            chpi_ok = d_chpi <= 4.5

            if o34_ok:
                per_arm_o34_ok[arm] += 1
            if chpi_ok:
                per_arm_chpi_ok[arm] += 1
            if o34_ok and chpi_ok:
                per_arm_locked[arm] += 1
                arms_locked_this_frame += 1

            # Direct H-bonds to this Gal ring (O/N <= 3.5 A)
            g_pol_idx = [i for i, el in enumerate(gch.elements) if el.strip().upper() in ("O", "N")]
            hb_c = 0
            if g_pol_idx:
                hits = b_pol_tree.query_ball_point(gch.xyz[g_pol_idx], r=3.5)
                seen_keys: set[str] = set()
                for gi_local, b_list in zip(g_pol_idx, hits):
                    gan = gch.atom_names[gi_local].strip().upper()
                    for bi in b_list:
                        hb_c += 1
                        key = f"{b_pol_labels[bi]}->{arm}:{gan}"
                        if key not in seen_keys:
                            seen_keys.add(key)
                            per_arm_hb_occ[arm][key] = per_arm_hb_occ[arm].get(key, 0) + 1
            per_arm_hb_counts[arm].append(hb_c)

        if arms_locked_this_frame == 3:
            n_frames_3gal += 1
        if arms_locked_this_frame >= 2:
            n_frames_2gal += 1
        if arms_locked_this_frame >= 1:
            n_frames_ge1gal += 1

        # 2) Total sugar polar H-bonds (all glycan O/N <-> binder O/N <= 3.5 A)
        all_g_pol = np.vstack(
            [
                ch.xyz[[i for i, el in enumerate(ch.elements) if el.strip().upper() in ("O", "N")]]
                for _, ch in sorted(glys.items())
                if any(el.strip().upper() in ("O", "N") for el in ch.elements)
            ]
        ) if glys else np.zeros((0, 3), dtype=np.float64)
        if b_pol_tree is not None and len(all_g_pol) > 0:
            total_sugar_hb_counts.append(sum(len(x) for x in b_pol_tree.query_ball_point(all_g_pol, r=3.5)))
        else:
            total_sugar_hb_counts.append(0)

        # 3) Pocket 3 (`Gal-N` slot CRD) emptiness check across ALL sugars
        p3_bch = binders.get(pocket3_chain)
        all_g_xyz = np.vstack([ch.xyz for _, ch in sorted(glys.items()) if len(ch.xyz) > 0]) if glys else np.zeros((0, 3))
        if p3_bch is not None and len(all_g_xyz) > 0:
            p3_pkt_idx = [
                int(ai)
                for r_idx, rid in enumerate(p3_bch.resids)
                if int(rid) in GAL3_SFACE_POCKET_LOCAL_RESIDS
                for ai in p3_bch._res_atom_indices[r_idx]
            ]
            p3_xyz = p3_bch.xyz[p3_pkt_idx] if p3_pkt_idx else p3_bch.xyz
            d_p3 = np.linalg.norm(p3_xyz[:, None, :] - all_g_xyz[None, :, :], axis=-1)
            p3_min_dists.append(float(np.min(d_p3)))
            p3_contacts_45.append(int(np.sum(d_p3 <= 4.5)))

        # 4) Core-Fuc c45 & full994 clashes
        b_tree = cKDTree(b_xyz)
        fc = 0
        for fcid in fuc_chains:
            fch = glys.get(fcid)
            if fch is not None and len(fch.xyz) > 0:
                df, _ = b_tree.query(fch.xyz, distance_upper_bound=4.5)
                fc += int(np.sum(df <= 4.5))
        fuc_c45_list.append(fc)

        if full_bare_map is not None:
            rmin = min(int(r) for r in tf.resids)
            pred_s4 = (rmin, rmin + 83) if rmin < 100 else full_bare_map.s4_range
            fb_f = 0
            for bcid in binder_chains:
                bch = binders.get(bcid)
                if bch is None:
                    continue
                cx_fb = structure.ComplexCoords(target=tf, binder=bch, all_chains={"A": tf, "B": bch}, glycan_chains={})
                fb_f += int(
                    structure.compute_full_bare_steric_clashes(
                        cx_fb, full_bare_map, pred_s4_range=pred_s4, cutoff=3.0, target_chain="A", binder_chain="B"
                    )["full_bare_clash_atoms"]
                )
            fb_clashes_list.append(fb_f)

        # 5) Sushi 4 polar H-bonds (<=3.5 A) & salt bridges (<=4.0 A) + BSA (strided)
        if b_pol_tree is not None and t_polar_atoms:
            t_pol_xyz = np.asarray([tf.xyz[ai] for _, _, _, ai in t_polar_atoms], dtype=np.float64)
            hits_s4 = b_pol_tree.query_ball_point(t_pol_xyz, r=3.5)
            s4_hb_f = 0
            seen_s4_hb: set[str] = set()
            for (trid, trn, tan, _), blist in zip(t_polar_atoms, hits_s4):
                for bi in blist:
                    s4_hb_f += 1
                    hk = f"A:{trn}{trid + offset}.{tan}<->{b_pol_labels[bi]}"
                    if hk not in seen_s4_hb:
                        seen_s4_hb.add(hk)
                        s4_hb_occ[hk] = s4_hb_occ.get(hk, 0) + 1
            s4_hb_counts.append(s4_hb_f)
        else:
            s4_hb_counts.append(0)

        if t_charged_atoms and b_charged_list:
            seen_sb: set[str] = set()
            for (trid, trn, tan), tai in t_charged_atoms.items():
                tpt = tf.xyz[tai]
                t_pos_ch = trn in ("ARG", "LYS", "HIS")
                for bcid, brn, brid, bpt in b_charged_list:
                    b_pos_ch = brn in ("ARG", "LYS", "HIS")
                    if t_pos_ch == b_pos_ch:
                        continue
                    if float(np.linalg.norm(tpt - bpt)) <= 4.0:
                        sbk = f"A:{trn}{trid + offset}<->{bcid}:{brn}{brid}"
                        if sbk not in seen_sb:
                            seen_sb.add(sbk)
                            s4_sb_occ[sbk] = s4_sb_occ.get(sbk, 0) + 1

        if (fi % bsa_stride == 0) or (fi == len(eval_frames) - 1):
            sp, sh = _compute_sushi4_bsa_on_frame(tf, b_xyz, b_rad, s4_polar_idx=s4_polar_idx, s4_hyd_idx=s4_hyd_idx)
            s4_polar_bsa_vals.append(sp)
            s4_hyd_bsa_vals.append(sh)
            sugar_bsa_vals.append(_compute_total_glycan_bsa_on_frame(tf, glys, b_xyz, b_rad))

        # 6) RMSDs relative to Frame 0 (target CA aligned)
        tf_ca = tf.ca_coords()
        b_ca_f = np.vstack([binders[c].ca_coords() for c in binder_chains if c in binders])
        gf_parts = [ch.xyz for _, ch in sorted(glys.items()) if len(ch.xyz) > 0]
        g_f = np.vstack(gf_parts) if gf_parts else np.zeros((0, 3), dtype=np.float64)
        if len(t0_ca) >= 3 and len(tf_ca) == len(t0_ca):
            rot, mc, tc = structure.kabsch_align(tf_ca, t0_ca)
            t_al = (tf_ca - mc) @ rot + tc
            b_al = (b_ca_f - mc) @ rot + tc
            g_al = ((g_f - mc) @ rot + tc) if len(g_f) > 0 else np.zeros((0, 3), dtype=np.float64)
            t_ca_rmsds.append(float(np.sqrt(np.mean(np.sum((t_al - t0_ca) ** 2, axis=1)))))
            b_ca_rmsds.append(float(np.sqrt(np.mean(np.sum((b_al - b0_ca_all) ** 2, axis=1)))))
            if len(g_al) == len(g0_all) and len(g_al) > 0:
                gly_rmsds.append(float(np.sqrt(np.mean(np.sum((g_al - g0_all) ** 2, axis=1)))))
            cur_if = np.vstack([b_al, g_al]) if len(g_al) > 0 else b_al
            if len(cur_if) == len(ref_if):
                if_rmsds.append(float(np.sqrt(np.mean(np.sum((cur_if - ref_if) ** 2, axis=1)))))

    per_gal_summary: dict[str, Any] = {}
    for arm in ("L", "M", "N"):
        top_hbs = sorted(
            ((k, round(v / n_ev, 3)) for k, v in per_arm_hb_occ[arm].items()),
            key=lambda x: -x[1],
        )[:6]
        per_gal_summary[arm] = {
            "gal_chain_id": gal_arm_chains.get(arm),
            "docked_binder_chain": arm_to_bchain.get(arm),
            "o34_le_35A_occ": round(per_arm_o34_ok[arm] / n_ev, 3),
            "w181_chpi_le_45A_occ": round(per_arm_chpi_ok[arm] / n_ev, 3),
            "locked_occ": round(per_arm_locked[arm] / n_ev, 3),
            "o34_min_dist_mean_A": round(float(np.mean(per_arm_o34_dists[arm])), 2) if per_arm_o34_dists[arm] else None,
            "w181_chpi_dist_mean_A": round(float(np.mean(per_arm_chpi_dists[arm])), 2) if per_arm_chpi_dists[arm] else None,
            "hbond_count_mean": round(float(np.mean(per_arm_hb_counts[arm])), 2),
            "top_hbonds": [{"pair": k, "occupancy": occ} for k, occ in top_hbs],
        }

    top_s4_hbs = sorted(((k, round(v / n_ev, 3)) for k, v in s4_hb_occ.items()), key=lambda x: -x[1])[:8]
    top_s4_sbs = sorted(((k, round(v / n_ev, 3)) for k, v in s4_sb_occ.items()), key=lambda x: -x[1])[:8]
    sugar_bsa_mean = float(np.mean(sugar_bsa_vals)) if sugar_bsa_vals else 0.0
    p3_empty_frac = float(np.mean([c == 0 for c in p3_contacts_45])) if p3_contacts_45 else 1.0

    return {
        "arm": arm_name,
        "n_frames_total": len(frames),
        "n_frames_eval_post_equil": n_ev,
        "equil_discard_ns": float(equil_discard_ns),
        "gal_arm_chains": gal_arm_chains,
        "f_3Gal": round(n_frames_3gal / n_ev, 3),
        "f_ge2Gal": round(n_frames_2gal / n_ev, 3),
        "f_ge1Gal": round(n_frames_ge1gal / n_ev, 3),
        "per_gal": per_gal_summary,
        "total_sugar_hbond_mean": round(float(np.mean(total_sugar_hb_counts)), 2),
        "sugar_bsa_init_A2": round(gly_bsa0, 1),
        "sugar_bsa_mean_A2": round(sugar_bsa_mean, 1),
        "sugar_bsa_retention_frac": round((sugar_bsa_mean / gly_bsa0) if gly_bsa0 > 1e-3 else 0.0, 3),
        "pocket3_chain": pocket3_chain,
        "pocket3_min_glycan_dist_mean_A": round(float(np.mean(p3_min_dists)), 2) if p3_min_dists else None,
        "pocket3_min_glycan_dist_min_A": round(float(np.min(p3_min_dists)), 2) if p3_min_dists else None,
        "pocket3_empty_45A_frac": round(p3_empty_frac, 3),
        "sushi4_polar_bsa_mean_A2": round(float(np.mean(s4_polar_bsa_vals)), 2) if s4_polar_bsa_vals else 0.0,
        "sushi4_polar_bsa_std_A2": round(float(np.std(s4_polar_bsa_vals)), 2) if s4_polar_bsa_vals else 0.0,
        "sushi4_hyd_bsa_mean_A2": round(float(np.mean(s4_hyd_bsa_vals)), 2) if s4_hyd_bsa_vals else 0.0,
        "sushi4_hbond_mean_count": round(float(np.mean(s4_hb_counts)), 2),
        "sushi4_persistent_hbonds": [{"pair": k, "occupancy": occ} for k, occ in top_s4_hbs],
        "sushi4_salt_bridges": [{"pair": k, "occupancy": occ} for k, occ in top_s4_sbs],
        "core_fuc_c45_mean": round(float(np.mean(fuc_c45_list)), 2),
        "core_fuc_c45_max": int(max(fuc_c45_list)) if fuc_c45_list else 0,
        "full_bare_clash_3A_mean": round(float(np.mean(fb_clashes_list)), 2) if fb_clashes_list else None,
        "full_bare_clash_3A_max": int(max(fb_clashes_list)) if fb_clashes_list else None,
        "target_ca_rmsd_mean_A": round(float(np.mean(t_ca_rmsds)), 2) if t_ca_rmsds else None,
        "binder_trimer_ca_rmsd_mean_A": round(float(np.mean(b_ca_rmsds)), 2) if b_ca_rmsds else None,
        "interface_rmsd_mean_A": round(float(np.mean(if_rmsds)), 2) if if_rmsds else None,
        "glycan_heavy_rmsd_mean_A": round(float(np.mean(gly_rmsds)), 2) if gly_rmsds else None,
    }


# ---------------------------------------------------------------------------
# End-to-End Stage 3 Paired MD Pipeline
# ---------------------------------------------------------------------------
def _resolve_arm_af3_json(af3_inputs_dirs: Sequence[Path], cand_id: str, arm: str) -> Path:
    for d in af3_inputs_dirs:
        for p in (d / f"{cand_id}_{arm}.json", d / cand_id / f"{cand_id}_{arm}.json"):
            if p.exists():
                return p
    raise FileNotFoundError(f"AF3 JSON for {cand_id}_{arm}.json not found in {[str(x) for x in af3_inputs_dirs]}")


def run_stage3_paired_trimer_md(
    *,
    cand_id: str,
    prep_manifest_json: Path,
    af3_inputs_dir: Path | Sequence[Path],
    work_dir: Path,
    out_summary_json: Path,
    full_bare_cif: Path | None = None,
    gpu_lock_path: Path = DEFAULT_GPU_LOCK_PATH,
    padding_nm: float = DEFAULT_PADDING_NM,
    equil_ps: float = DEFAULT_EQUIL_PS,
    save_interval_ps: float = DEFAULT_SAVE_INTERVAL_PS,
    deadline_utc: str = DEFAULT_DEADLINE_UTC,
    arm_durations_ns: Mapping[str, float] | None = None,
    mock: bool = False,
    force: bool = False,
    seed: int = 101,
) -> dict[str, Any]:
    """Run all 3 Stage 3 explicit-solvent MD arms (`A3G3F`, `A4G2F-Iso1`, `A3G0F`) with live benchmarking."""
    af3_dirs = [af3_inputs_dir] if isinstance(af3_inputs_dir, Path) else list(af3_inputs_dir)
    man = json.loads(prep_manifest_json.read_text(encoding="utf-8"))
    fin = next((f for f in man.get("finalists", []) if str(f["cand_id"]) == cand_id), None)
    if fin is None:
        raise KeyError(f"Finalist {cand_id!r} missing from {prep_manifest_json}")

    b_chains = tuple(str(c) for c in (fin.get("binder_chains") or ["B", "C", "D"]))
    fb_map = structure.load_full_bare_steric_map(w14.resolve_full_bare_cif(full_bare_cif), exclude_ranges=((549, 726),))
    deadline_epoch = _parse_utc_epoch(deadline_utc)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Pre-flight mandatory covalent glycan gate across ALL arms BEFORE acquiring GPU lock or solvating
    covalent_audits: dict[str, dict[str, Any]] = {}
    for arm in STAGE3_ARMS:
        st_meta = fin["states"][arm]
        raw_pdb = Path(st_meta["pdb_path"])
        af3_json_p = _resolve_arm_af3_json(af3_dirs, cand_id, arm)
        covalent_audits[arm] = verify_pdb_glycosidic_bonds(
            raw_pdb, st_meta, af3_json=af3_json_p, max_bond_A=2.2, raise_on_broken=True
        )

    lock_fh = None
    if not mock:
        gpu_lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_fh = gpu_lock_path.open("a+", encoding="utf-8")
        lock_mode = fcntl.LOCK_SH if os.environ.get("ALLOW_COEXIST_MD") == "1" else fcntl.LOCK_EX
        fcntl.flock(lock_fh.fileno(), lock_mode | fcntl.LOCK_NB)

    arm_runs: dict[str, dict[str, Any]] = {}
    arm_metrics: dict[str, dict[str, Any]] = {}
    budget_ns = dict(arm_durations_ns) if arm_durations_ns else dict(DEFAULT_ARM_DURATIONS_NS)
    use_fixed_budget = arm_durations_ns is not None

    try:
        for arm in STAGE3_ARMS:
            st_meta = fin["states"][arm]
            raw_pdb = Path(st_meta["pdb_path"])
            af3_json_p = _resolve_arm_af3_json(af3_dirs, cand_id, arm)

            arm_dir = work_dir / arm
            done_flag = arm_dir / f".done_md_{arm}"
            metrics_p = arm_dir / f"{arm}_md_metrics.json"
            if done_flag.exists() and metrics_p.exists() and not force:
                saved = json.loads(metrics_p.read_text(encoding="utf-8"))
                arm_runs[arm] = saved.get("run_meta", {})
                arm_metrics[arm] = saved.get("metrics", {})
                if not use_fixed_budget and arm == "pos_n624_a3g3f" and arm_runs[arm].get("budget_map_ns"):
                    budget_ns = dict(arm_runs[arm]["budget_map_ns"])
                continue

            if mock:
                run_meta = run_mock_trimer_arm(
                    arm_name=arm,
                    raw_pdb=raw_pdb,
                    arm_dir=arm_dir,
                    padding_nm=padding_nm,
                    duration_ns=budget_ns[arm],
                    save_interval_ps=save_interval_ps,
                    seed=seed,
                )
            else:
                bench_ns = 0.1 if (arm == "pos_n624_a3g3f" and not use_fixed_budget) else None
                run_meta = run_openmm_trimer_arm(
                    arm_name=arm,
                    raw_pdb=raw_pdb,
                    prep_meta=st_meta,
                    arm_dir=arm_dir,
                    binder_chains=b_chains,
                    padding_nm=padding_nm,
                    equil_ps=equil_ps,
                    duration_ns=budget_ns[arm],
                    save_interval_ps=save_interval_ps,
                    velocity_seed=seed + STAGE3_ARMS.index(arm),
                    benchmark_first_ns=bench_ns,
                    deadline_epoch=None if use_fixed_budget else deadline_epoch,
                )
                if not use_fixed_budget and run_meta.get("budget_map_ns"):
                    budget_ns = dict(run_meta["budget_map_ns"])

            arm_runs[arm] = run_meta
            eq_disc = min(DEFAULT_EQUIL_DISCARD_NS, 0.25 * float(run_meta["duration_ns"]))
            if float(run_meta["duration_ns"]) >= 1.2:
                eq_disc = DEFAULT_EQUIL_DISCARD_NS

            p3_override = arm_metrics.get("pos_n624_a3g3f", {}).get("per_gal", {}).get("N", {}).get("docked_binder_chain")
            m = analyze_trimer_stage3_arm(
                arm_name=arm,
                traj_pdb=Path(run_meta["traj_pdb"]),
                af3_json_path=af3_json_p,
                save_interval_ps=save_interval_ps,
                equil_discard_ns=eq_disc,
                binder_chains=b_chains,
                full_bare_map=fb_map,
                pocket3_chain_override=p3_override if arm == "n624_a4g2f_iso1" else None,
            )
            arm_metrics[arm] = m
            metrics_p.write_text(
                json.dumps({"run_meta": run_meta, "metrics": m}, indent=2) + "\n", encoding="utf-8"
            )
            done_flag.write_text(_utc_now() + "\n", encoding="utf-8")
    finally:
        if lock_fh is not None:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            lock_fh.close()

    m_pos = arm_metrics.get("pos_n624_a3g3f", {})
    m_iso1 = arm_metrics.get("n624_a4g2f_iso1", {})
    m_g0 = arm_metrics.get("n624_a3g0f", {})
    summary = {
        "completed_utc": _utc_now(),
        "cand_id": cand_id,
        "binder_chains": list(b_chains),
        "forcefield": "AMBER_ff14SB + GLYCAM_06j-1 + OPC (150 mM NaCl, 300 K, 1 atm, 3 fs HMR)",
        "deadline_utc": deadline_utc,
        "work_dir": str(work_dir),
        "budgeted_durations_ns": budget_ns,
        "covalent_glycan_audits": covalent_audits,
        "comparison": {
            "a3g3f_f_3Gal": m_pos.get("f_3Gal"),
            "a4g2f_iso1_f_3Gal": m_iso1.get("f_3Gal"),
            "a4g2f_iso1_pocket3_empty_45A_frac": m_iso1.get("pocket3_empty_45A_frac"),
            "a3g0f_f_3Gal": m_g0.get("f_3Gal"),
            "sugar_hbond_mean_A3G3F_vs_Iso1_vs_A3G0F": [
                m_pos.get("total_sugar_hbond_mean"),
                m_iso1.get("total_sugar_hbond_mean"),
                m_g0.get("total_sugar_hbond_mean"),
            ],
            "sugar_bsa_mean_A3G3F_vs_Iso1_vs_A3G0F": [
                m_pos.get("sugar_bsa_mean_A2"),
                m_iso1.get("sugar_bsa_mean_A2"),
                m_g0.get("sugar_bsa_mean_A2"),
            ],
            "sushi4_polar_bsa_mean_A3G3F_vs_Iso1_vs_A3G0F": [
                m_pos.get("sushi4_polar_bsa_mean_A2"),
                m_iso1.get("sushi4_polar_bsa_mean_A2"),
                m_g0.get("sushi4_polar_bsa_mean_A2"),
            ],
            "a3g3f_full994_clash_max": m_pos.get("full_bare_clash_3A_max"),
        },
        "arm_runs": arm_runs,
        "arm_metrics": arm_metrics,
    }
    out_summary_json.parent.mkdir(parents=True, exist_ok=True)
    out_summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 14D Stage 3 Paired Explicit-Solvent MD for Trivalent Trimers.")
    ap.add_argument("--cand-id", type=str, required=True)
    ap.add_argument("--prep-manifest", type=Path, required=True)
    ap.add_argument("--af3-inputs-dir", type=Path, nargs="+", required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out-summary-json", type=Path, required=True)
    ap.add_argument("--full-bare-cif", type=Path, default=None)
    ap.add_argument("--gpu-lock-path", type=Path, default=DEFAULT_GPU_LOCK_PATH)
    ap.add_argument("--padding-nm", type=float, default=DEFAULT_PADDING_NM)
    ap.add_argument("--equil-ps", type=float, default=DEFAULT_EQUIL_PS)
    ap.add_argument("--save-interval-ps", type=float, default=DEFAULT_SAVE_INTERVAL_PS)
    ap.add_argument("--deadline-utc", type=str, default=DEFAULT_DEADLINE_UTC)
    ap.add_argument("--arm-durations-json", type=str, default=None)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()

    arm_durs = json.loads(args.arm_durations_json) if args.arm_durations_json else None
    rep = run_stage3_paired_trimer_md(
        cand_id=args.cand_id,
        prep_manifest_json=args.prep_manifest,
        af3_inputs_dir=args.af3_inputs_dir,
        work_dir=args.work_dir,
        out_summary_json=args.out_summary_json,
        full_bare_cif=args.full_bare_cif,
        gpu_lock_path=args.gpu_lock_path,
        padding_nm=args.padding_nm,
        equil_ps=args.equil_ps,
        save_interval_ps=args.save_interval_ps,
        deadline_utc=args.deadline_utc,
        arm_durations_ns=arm_durs,
        mock=args.mock,
        force=args.force,
        seed=args.seed,
    )
    print(
        f"[{_utc_now()}] Stage 3 MD complete for {args.cand_id}: comparison={rep['comparison']} -> {args.out_summary_json}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
