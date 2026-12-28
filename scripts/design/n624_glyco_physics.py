#!/usr/bin/env python3
"""Stage-2 Commercial-Clean Physics, tmol 0.2.0 Glycan Relax & Python Shape Complementarity (SC).

Provides:
1. `compute_sc_python`: Pure-Python / NumPy+SciPy Lawrence & Colman (1993) Shape Complementarity
   (zero Rosetta academic-licence dependency; works on Biotite AtomArrays or synthetic dicts).
2. `calibrate_sc_against_rosetta`: Calibration helper comparing Python SC against the 16
   Rosetta 3.13 `sc_value` ground-truth rows in `results/n624_b02_overath_metrics.tsv`.
3. `compute_biotite_dsasa`: Buried interface SASA (A^2) via Biotite ProtOr (with stdlib fallback).
4. `relax_and_score_glyco_tmol`: GPU `tmol 0.2.0` covalent N-glycan FastRelax + beta2016 interface
   energy using the verified `return_context=True` + `param_db=ctx.parameter_database` fix.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import n624_glyco_bench as gb  # noqa: E402

# United-atom ProtOr / Chothia vdW radii (A) matching heavy-atom Connolly molecular surfaces
VDW_RADII_SC: dict[str, float] = {
    "C": 1.88,
    "N": 1.64,
    "O": 1.46,
    "S": 1.77,
    "P": 1.80,
    "F": 1.47,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
    "H": 1.20,
}


def _unit_fibonacci_sphere(n_points: int) -> list[tuple[float, float, float]]:
    """Return `n_points` deterministic, antipodally symmetric unit vectors on the sphere."""
    if n_points <= 0:
        return []
    half = max(1, n_points // 2)
    pts: list[tuple[float, float, float]] = []
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(half):
        # Upper hemisphere (y in (0, 1]) paired with exact antipode (-x, -y, -z) for exact A<->B symmetry.
        y = (i + 0.5) / float(half)
        r = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden * i
        vx, vy, vz = math.cos(theta) * r, y, math.sin(theta) * r
        pts.append((vx, vy, vz))
        pts.append((-vx, -vy, -vz))
    return pts


def _extract_coords_and_radii(atom_container: Any) -> tuple[list[tuple[float, float, float]], list[float]]:
    """Extract heavy-atom coordinates and van der Waals radii from Biotite AtomArray or dicts."""
    atoms = gb._iter_atoms(atom_container)
    coords: list[tuple[float, float, float]] = []
    radii: list[float] = []
    for at in atoms:
        el = str(at.get("element", "C")).strip().upper()
        if el == "H":
            continue
        coords.append(tuple(float(v) for v in at["coord"]))  # type: ignore[arg-type]
        radii.append(VDW_RADII_SC.get(el, 1.70))
    return coords, radii


def _surface_dots_and_normals_numpy(
    coords: Any,
    radii: Any,
    sphere_dirs: Any,
    other_coords: Any,
    other_radii: Any,
    band_a: float,
) -> tuple[Any, Any]:
    """Generate exposed vdW surface dots + outward normals filtered to the interface band (NumPy/SciPy)."""
    import numpy as np
    from scipy.spatial import cKDTree

    if len(coords) == 0 or len(other_coords) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)

    max_r = float(np.max(radii))
    max_or = float(np.max(other_radii))
    # Pre-filter atoms near the opposite side to avoid generating irrelevant distal surface dots.
    tree_other = cKDTree(other_coords)
    near_other_idx = tree_other.query_ball_point(coords, r=max_r + max_or + band_a + 1.0)
    cand_atom_ids = [i for i, hits in enumerate(near_other_idx) if hits]
    if not cand_atom_ids:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)

    tree_self = cKDTree(coords)
    out_dots: list[Any] = []
    out_norms: list[Any] = []
    eps = 1e-4

    for ai in cand_atom_ids:
        c = coords[ai]
        r = float(radii[ai])
        dots = c[None, :] + r * sphere_dirs
        # Remove dots buried inside any neighboring atom on the same side.
        nbrs = [nb for nb in tree_self.query_ball_point(c, r=r + max_r + 0.05) if nb != ai]
        keep = np.ones(len(dots), dtype=bool)
        if nbrs:
            nc = coords[nbrs]
            nr2 = (radii[nbrs] - eps) ** 2
            d2 = ((dots[:, None, :] - nc[None, :, :]) ** 2).sum(axis=-1)
            keep &= np.all(d2 >= nr2[None, :], axis=1)
        if not np.any(keep):
            continue
        dots_kept = dots[keep]
        norms_kept = sphere_dirs[keep]
        # Keep dots within `band_a` of any opposite-side atom's vdW surface.
        onbrs = near_other_idx[ai]
        oc = other_coords[onbrs]
        orad = other_radii[onbrs]
        dist_to_o = np.sqrt(((dots_kept[:, None, :] - oc[None, :, :]) ** 2).sum(axis=-1))
        gap_to_o = dist_to_o - orad[None, :]
        iface_mask = np.min(gap_to_o, axis=1) <= band_a
        if np.any(iface_mask):
            out_dots.append(dots_kept[iface_mask])
            out_norms.append(norms_kept[iface_mask])

    if not out_dots:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    return np.concatenate(out_dots, axis=0), np.concatenate(out_norms, axis=0)


def _surface_dots_and_normals_pure(
    coords: list[tuple[float, float, float]],
    radii: list[float],
    sphere_dirs: list[tuple[float, float, float]],
    other_coords: list[tuple[float, float, float]],
    other_radii: list[float],
    band_a: float,
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """Pure-Python fallback for interface vdW surface dots + outward unit normals."""
    if not coords or not other_coords:
        return [], []
    max_r = max(radii)
    max_or = max(other_radii)
    eps = 1e-4
    out_dots: list[tuple[float, float, float]] = []
    out_norms: list[tuple[float, float, float]] = []

    for ai, (cx, cy, cz) in enumerate(coords):
        ra = radii[ai]
        # Candidate opposite-side atoms
        onbrs: list[int] = []
        cut_o2 = (ra + max_or + band_a + 1.0) ** 2
        for oj, (ox, oy, oz) in enumerate(other_coords):
            d2 = (cx - ox) ** 2 + (cy - oy) ** 2 + (cz - oz) ** 2
            if d2 <= cut_o2:
                onbrs.append(oj)
        if not onbrs:
            continue

        # Same-side neighbors
        snbrs: list[tuple[float, float, float, float]] = []
        cut_s2 = (ra + max_r + 0.05) ** 2
        for sj, (sx, sy, sz) in enumerate(coords):
            if sj == ai:
                continue
            d2 = (cx - sx) ** 2 + (cy - sy) ** 2 + (cz - sz) ** 2
            if d2 <= cut_s2:
                snbrs.append((sx, sy, sz, (radii[sj] - eps) ** 2))

        for dx, dy, dz in sphere_dirs:
            px, py, pz = cx + ra * dx, cy + ra * dy, cz + ra * dz
            buried = False
            for sx, sy, sz, sr2 in snbrs:
                if (px - sx) ** 2 + (py - sy) ** 2 + (pz - sz) ** 2 < sr2:
                    buried = True
                    break
            if buried:
                continue
            near_iface = False
            for oj in onbrs:
                ox, oy, oz = other_coords[oj]
                if math.sqrt((px - ox) ** 2 + (py - oy) ** 2 + (pz - oz) ** 2) - other_radii[oj] <= band_a:
                    near_iface = True
                    break
            if near_iface:
                out_dots.append((px, py, pz))
                out_norms.append((dx, dy, dz))
    return out_dots, out_norms


# Documented heavy-atom Connolly SES -> Rosetta explicit-H SC scale offset (16 N624-B02 calibration at
# band_a=3.0 A, rim_trim_a=2.0 A: Pearson r = 0.9564, mean_bias = -0.1856 -> MAE ~ 0.018 after offset).
SC_HEAVY_TO_ROSETTA_OFFSET: float = 0.1856


def _connolly_ses_grid_sc_numpy(
    ca: Any,
    ra: Any,
    cb: Any,
    rb: Any,
    *,
    probe_radius: float = 1.7,
    grid_spacing: float = 0.45,
    band_a: float = 3.0,
    rim_trim_a: float = 2.0,
    w_decay: float = 0.5,
    smooth_sigma: float = 1.1,
    cal_offset: float = SC_HEAVY_TO_ROSETTA_OFFSET,
) -> dict[str, Any]:
    """True 3D-grid Connolly Solvent-Excluded Surface (SES) Lawrence & Colman (1993) SC via scipy.ndimage.

    Algorithm:
    1. Build SAS occupancy mask on uniform grid (spacing `grid_spacing` A, united-atom radii + `probe_radius`=1.7 A)
       in a padded bounding box around interface atoms (<=10 A across sides).
    2. Compute half-voxel-centered inside EDT `d_in = (edt(M_sas) - 0.5) * h`; exact Connolly SES volume is
       `d_in >= probe_radius` with signed distance field `sdf = d_out - d_ses_in` (negative inside, 0 on SES).
    3. Extract boundary surface points projected sub-voxel onto `sdf_sm = 0` with smooth finite-difference
       outward unit normals from `gaussian_filter(sdf, sigma=smooth_sigma)`.
    4. Select buried interface dots (opposite-side SES distance <= `band_a`=3.0 A, retaining water-excluded
       cavities), apply `rim_trim_a` (2.0 A) peripheral boundary trim, and compute `S = (n_A . (-n_B)) * exp(-w * d^2)`.
    5. Return both `sc_raw` (uncalibrated Connolly SES median, Pearson r=0.9564 vs Rosetta) and `sc`
       (`clip(sc_raw + cal_offset, 0.0, 1.0)` aligned to Rosetta scale; strictly 0.0 when no opposing dots).
    """
    import numpy as np
    from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter, map_coordinates
    from scipy.spatial import cKDTree

    if len(ca) == 0 or len(cb) == 0:
        return {"sc": 0.0, "sc_raw": 0.0, "sc_a2b": 0.0, "sc_b2a": 0.0, "n_dots_a": 0, "n_dots_b": 0}

    # Restrict bounding box to atoms near the interface (within 10 A of opposite side) + 6 A padding
    tb_atoms = cKDTree(cb)
    ta_atoms = cKDTree(ca)
    da_to_b, _ = tb_atoms.query(ca)
    db_to_a, _ = ta_atoms.query(cb)
    near_a = ca[da_to_b <= 10.0]
    near_b = cb[db_to_a <= 10.0]
    if len(near_a) == 0 or len(near_b) == 0:
        return {"sc": 0.0, "sc_raw": 0.0, "sc_a2b": 0.0, "sc_b2a": 0.0, "n_dots_a": 0, "n_dots_b": 0}

    iface_pts = np.concatenate([near_a, near_b], axis=0)
    pad = probe_radius + 4.5
    lo = iface_pts.min(axis=0) - pad
    hi = iface_pts.max(axis=0) + pad
    h = float(grid_spacing)
    shape = tuple(int(math.ceil((hi[k] - lo[k]) / h)) + 1 for k in range(3))
    # Cap grid size safely for very large interfaces (~160^3 max)
    max_dim = max(shape)
    if max_dim > 160:
        h = h * (max_dim / 160.0)
        shape = tuple(int(math.ceil((hi[k] - lo[k]) / h)) + 1 for k in range(3))

    def _build_ses(coords: Any, radii: Any) -> tuple[Any, Any, Any]:
        # Only stamp atoms whose SAS sphere intersects the bounding box
        sas_r = radii + probe_radius
        in_box = np.all((coords + sas_r[:, None] >= lo[None, :]) & (coords - sas_r[:, None] <= hi[None, :]), axis=1)
        c_sub = coords[in_box]
        r_sub = sas_r[in_box]
        m_sas = np.zeros(shape, dtype=bool)
        for ci, ri in zip(c_sub, r_sub):
            g_lo = np.maximum(0, np.floor((ci - ri - lo) / h).astype(int))
            g_hi = np.minimum(np.array(shape) - 1, np.ceil((ci + ri - lo) / h).astype(int))
            xs = (np.arange(g_lo[0], g_hi[0] + 1) * h + lo[0]) - ci[0]
            ys = (np.arange(g_lo[1], g_hi[1] + 1) * h + lo[1]) - ci[1]
            zs = (np.arange(g_lo[2], g_hi[2] + 1) * h + lo[2]) - ci[2]
            d2 = xs[:, None, None] ** 2 + ys[None, :, None] ** 2 + zs[None, None, :] ** 2
            m_sas[g_lo[0] : g_hi[0] + 1, g_lo[1] : g_hi[1] + 1, g_lo[2] : g_hi[2] + 1] |= d2 <= (ri * ri)

        # Half-voxel offset (-0.5*h) corrects discrete EDT center-to-center inflation so SES sits at exact r_vdw
        d_in = (distance_transform_edt(m_sas) - 0.5) * h
        m_ses = d_in >= probe_radius
        if not np.any(m_ses):
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64), np.full(shape, 99.0, dtype=np.float32)

        # Signed distance field (negative inside SES, positive outside SES) with exact half-voxel centering
        d_out = np.maximum(0.0, (distance_transform_edt(~m_ses) - 0.5) * h)
        d_ses_in = np.maximum(0.0, (distance_transform_edt(m_ses) - 0.5) * h)
        sdf = (d_out - d_ses_in).astype(np.float32)
        sdf_sm = gaussian_filter(sdf, sigma=smooth_sigma)
        gx, gy, gz = np.gradient(sdf_sm, h)

        # Surface boundary shell (voxels on the SES boundary)
        surf_mask = m_ses & (~binary_erosion(m_ses))
        idx = np.argwhere(surf_mask)
        if len(idx) == 0:
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64), sdf_sm

        grads = np.stack([gx[idx[:, 0], idx[:, 1], idx[:, 2]],
                          gy[idx[:, 0], idx[:, 1], idx[:, 2]],
                          gz[idx[:, 0], idx[:, 1], idx[:, 2]]], axis=1).astype(np.float64)
        gnorm = np.linalg.norm(grads, axis=1)
        valid = gnorm > 1e-6
        idx = idx[valid]
        normals = grads[valid] / gnorm[valid, None]
        pts = lo[None, :] + idx.astype(np.float64) * h
        # Project sub-voxel onto zero-level isosurface to remove grid staircasing
        sdf_at_pts = sdf_sm[idx[:, 0], idx[:, 1], idx[:, 2]].astype(np.float64)
        pts = pts - np.clip(sdf_at_pts, -0.75 * h, 0.75 * h)[:, None] * normals
        return pts, normals, sdf_sm

    pts_a, nrm_a, sdf_a = _build_ses(ca, ra)
    pts_b, nrm_b, sdf_b = _build_ses(cb, rb)
    if len(pts_a) == 0 or len(pts_b) == 0:
        return {"sc": 0.0, "sc_raw": 0.0, "sc_a2b": 0.0, "sc_b2a": 0.0, "n_dots_a": int(len(pts_a)), "n_dots_b": int(len(pts_b))}

    def _eval_dir(src_pts: Any, src_nrm: Any, dst_pts: Any, dst_nrm: Any, dst_sdf: Any) -> tuple[float, int]:
        # Evaluate opposite-side SES signed distance at every source surface point
        g_coords = ((src_pts - lo[None, :]) / h).T
        opp_d = map_coordinates(dst_sdf, g_coords, order=1, mode="nearest")
        iface_m = opp_d <= band_a
        if not np.any(iface_m):
            return 0.0, 0
        if_pts = src_pts[iface_m]
        if_nrm = src_nrm[iface_m]
        non_if_pts = src_pts[~iface_m]

        # Lawrence & Colman (1993) peripheral boundary trim (exclude curved solvent-edge rim)
        if rim_trim_a > 0.0 and len(non_if_pts) > 0:
            t_non = cKDTree(non_if_pts)
            d_edge, _ = t_non.query(if_pts)
            core_m = d_edge >= rim_trim_a
            if int(core_m.sum()) >= 15:
                if_pts = if_pts[core_m]
                if_nrm = if_nrm[core_m]

        t_dst = cKDTree(dst_pts)
        dists, nbrs = t_dst.query(if_pts)
        dp = np.sum(if_nrm * (-dst_nrm[nbrs]), axis=1)
        s_vals = dp * np.exp(-w_decay * (dists ** 2))
        return float(np.median(s_vals)), int(len(if_pts))

    sc_ab, n_ab = _eval_dir(pts_a, nrm_a, pts_b, nrm_b, sdf_b)
    sc_ba, n_ba = _eval_dir(pts_b, nrm_b, pts_a, nrm_a, sdf_a)
    if n_ab == 0 or n_ba == 0:
        return {"sc": 0.0, "sc_raw": 0.0, "sc_a2b": sc_ab, "sc_b2a": sc_ba, "n_dots_a": n_ab, "n_dots_b": n_ba}
    sc_raw = 0.5 * (sc_ab + sc_ba)
    sc_cal = float(min(1.0, max(0.0, sc_raw + cal_offset)))
    return {
        "sc": sc_cal,
        "sc_raw": float(sc_raw),
        "sc_a2b": sc_ab,
        "sc_b2a": sc_ba,
        "n_dots_a": n_ab,
        "n_dots_b": n_ba,
    }


def compute_sc_python(
    side_a_atoms: Any,
    side_b_atoms: Any,
    *,
    dots_per_atom: int = 128,
    probe_radius: float = 1.7,
    grid_spacing: float = 0.45,
    band_a: float = 3.0,
    rim_trim_a: float = 2.0,
    w_decay: float = 0.5,
    cal_offset: float = SC_HEAVY_TO_ROSETTA_OFFSET,
) -> dict[str, Any]:
    """Compute Lawrence & Colman (1993) Shape Complementarity `SC` on smooth Connolly SES.

    Uses 3D-grid Connolly SES (`scipy.ndimage`, 1.7 A water probe, united-atom ProtOr radii,
    `band_a=3.0 A`, `rim_trim_a=2.0 A`) returning both uncalibrated `sc_raw` (Pearson r=0.9564
    vs Rosetta) and Rosetta-scale calibrated `sc = clip(sc_raw + 0.1856, 0, 1)` (0.0 if no contact).
    """
    coords_a, rad_a = _extract_coords_and_radii(side_a_atoms)
    coords_b, rad_b = _extract_coords_and_radii(side_b_atoms)
    if not coords_a or not coords_b:
        return {"sc": 0.0, "sc_raw": 0.0, "sc_a2b": 0.0, "sc_b2a": 0.0, "n_dots_a": 0, "n_dots_b": 0}

    try:
        import numpy as np
        import scipy.ndimage  # noqa: F401
        from scipy.spatial import cKDTree  # noqa: F401

        return _connolly_ses_grid_sc_numpy(
            np.asarray(coords_a, dtype=np.float64),
            np.asarray(rad_a, dtype=np.float64),
            np.asarray(coords_b, dtype=np.float64),
            np.asarray(rad_b, dtype=np.float64),
            probe_radius=probe_radius,
            grid_spacing=grid_spacing,
            band_a=band_a,
            rim_trim_a=rim_trim_a,
            w_decay=w_decay,
            cal_offset=cal_offset,
        )
    except ImportError:
        dirs_list = _unit_fibonacci_sphere(dots_per_atom)
        da_p, na_p = _surface_dots_and_normals_pure(coords_a, rad_a, dirs_list, coords_b, rad_b, min(band_a, 1.0))
        db_p, nb_p = _surface_dots_and_normals_pure(coords_b, rad_b, dirs_list, coords_a, rad_a, min(band_a, 1.0))
        if not da_p or not db_p:
            return {"sc": 0.0, "sc_raw": 0.0, "sc_a2b": 0.0, "sc_b2a": 0.0, "n_dots_a": len(da_p), "n_dots_b": len(db_p)}

        def _score_dir(
            src_d: list[tuple[float, float, float]],
            src_n: list[tuple[float, float, float]],
            dst_d: list[tuple[float, float, float]],
            dst_n: list[tuple[float, float, float]],
        ) -> list[float]:
            vals: list[float] = []
            for i, (ax, ay, az) in enumerate(src_d):
                best_d2 = float("inf")
                best_j = -1
                for j, (bx, by, bz) in enumerate(dst_d):
                    d2 = (ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2
                    if d2 < best_d2:
                        best_d2 = d2
                        best_j = j
                if best_j >= 0:
                    nx, ny, nz = src_n[i]
                    mx, my, mz = dst_n[best_j]
                    dp = -(nx * mx + ny * my + nz * mz)
                    vals.append(dp * math.exp(-w_decay * best_d2))
            return vals

        s_ab_p = _score_dir(da_p, na_p, db_p, nb_p)
        s_ba_p = _score_dir(db_p, nb_p, da_p, na_p)
        if not s_ab_p or not s_ba_p:
            return {"sc": 0.0, "sc_raw": 0.0, "sc_a2b": 0.0, "sc_b2a": 0.0, "n_dots_a": len(s_ab_p), "n_dots_b": len(s_ba_p)}
        med_ab = float(statistics.median(s_ab_p))
        med_ba = float(statistics.median(s_ba_p))
        sc_raw = 0.5 * (med_ab + med_ba)
        return {
            "sc": float(min(1.0, max(0.0, sc_raw))),
            "sc_raw": float(sc_raw),
            "sc_a2b": med_ab,
            "sc_b2a": med_ba,
            "n_dots_a": len(s_ab_p),
            "n_dots_b": len(s_ba_p),
        }


def calibrate_sc_against_rosetta(
    rosetta_tsv: Path | Sequence[Mapping[str, Any]],
    python_sc_by_name: Mapping[str, float],
    *,
    name_col: str = "name",
    rosetta_col: str = "rosetta_sc_value",
) -> dict[str, Any]:
    """Compare Python SC values against Rosetta `sc_value` rows (e.g. `results/n624_b02_overath_metrics.tsv`)."""
    if isinstance(rosetta_tsv, (str, Path)):
        rows = gb.read_tsv(Path(rosetta_tsv))
    else:
        rows = list(rosetta_tsv)

    xs: list[float] = []
    ys: list[float] = []
    matched: list[str] = []
    for r in rows:
        nm = str(r.get(name_col, "")).strip()
        if nm not in python_sc_by_name:
            continue
        raw_r = r.get(rosetta_col, "")
        if raw_r in ("", None):
            continue
        xs.append(float(python_sc_by_name[nm]))
        ys.append(float(raw_r))
        matched.append(nm)

    n = len(xs)
    if n == 0:
        return {"n": 0, "pearson_r": float("nan"), "mae": float("nan"), "mean_bias": float("nan"), "slope": 1.0, "intercept": 0.0, "matched": []}

    mx = sum(xs) / n
    my = sum(ys) / n
    mae = sum(abs(x - y) for x, y in zip(xs, ys)) / n
    bias = sum(x - y for x, y in zip(xs, ys)) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    r = (sxy / math.sqrt(sxx * syy)) if (sxx > 1e-12 and syy > 1e-12) else float("nan")
    slope = (sxy / sxx) if sxx > 1e-12 else 1.0
    intercept = my - slope * mx
    return {
        "n": n,
        "pearson_r": r,
        "mae": mae,
        "mean_bias": bias,
        "slope": slope,
        "intercept": intercept,
        "matched": matched,
    }


def compute_biotite_dsasa(side_a_atoms: Any, side_b_atoms: Any, probe_radius: float = 1.4) -> float:
    """Compute buried interface SASA = SASA(A) + SASA(B) - SASA(AB) using Biotite ProtOr (or stdlib fallback)."""
    try:
        import biotite.structure as bs
        import numpy as np

        if isinstance(side_a_atoms, bs.AtomArray) and isinstance(side_b_atoms, bs.AtomArray):
            a = side_a_atoms[side_a_atoms.element != "H"]
            b = side_b_atoms[side_b_atoms.element != "H"]
            if len(a) == 0 or len(b) == 0:
                return 0.0
            ab = bs.concatenate([a, b])
            sa = float(np.nansum(bs.sasa(a, probe_radius=probe_radius, vdw_radii="ProtOr")))
            sb = float(np.nansum(bs.sasa(b, probe_radius=probe_radius, vdw_radii="ProtOr")))
            sab = float(np.nansum(bs.sasa(ab, probe_radius=probe_radius, vdw_radii="ProtOr")))
            return max(0.0, sa + sb - sab)
    except Exception:
        pass

    a_list = gb._iter_atoms(side_a_atoms)
    b_list = gb._iter_atoms(side_b_atoms)
    if not a_list or not b_list:
        return 0.0
    ab_list = a_list + b_list
    sa_v = gb._shrake_rupley_subset_sasa_vec(a_list, range(len(a_list)), probe_radius=probe_radius)
    sb_v = gb._shrake_rupley_subset_sasa_vec(b_list, range(len(b_list)), probe_radius=probe_radius)
    sab_v = gb._shrake_rupley_subset_sasa_vec(ab_list, range(len(ab_list)), probe_radius=probe_radius)
    return max(0.0, sum(sa_v) + sum(sb_v) - sum(sab_v))


def compute_delta_e_tmol(e_int_glyco: float, e_int_bare: float) -> float:
    """Compute glycan-selective tmol interface energy delta: E_int(glyco) - E_int(bare)."""
    return float(e_int_glyco) - float(e_int_bare)


def load_structure_any(path: Path) -> Any:
    """Load `.cif`, `.cif.gz`, or `.pdb` into a single-model Biotite AtomArray (with bonds if CIF)."""
    import biotite.structure as bs
    import biotite.structure.io.pdb as pdbio
    import biotite.structure.io.pdbx as pdbx

    p = Path(path)
    low = p.name.lower()
    if low.endswith(".cif.gz"):
        with gzip.open(p, "rb") as gz:
            cf = pdbx.CIFFile.read(io.TextIOWrapper(gz, encoding="utf-8"))
        arr = pdbx.get_structure(cf, model=1, include_bonds=True)
    elif low.endswith(".cif"):
        cf = pdbx.CIFFile.read(str(p))
        arr = pdbx.get_structure(cf, model=1, include_bonds=True)
    else:
        arr = pdbio.get_structure(pdbio.PDBFile.read(str(p)), model=1)
    if isinstance(arr, bs.AtomArrayStack):
        arr = arr[0]
    return arr


def _write_relaxed_coords_to_array(arr_in: Any, ps_rel: Any) -> Any:
    """Map relaxed tmol PoseStack heavy-atom coordinates back onto a copy of `arr_in`."""
    import biotite.structure as bs
    import numpy as np

    arr_out = arr_in.copy()
    coords_rel = ps_rel.coords[0].detach().cpu().numpy()
    pbt = ps_rel.packed_block_types
    starts = bs.get_residue_starts(arr_out, add_exclusive_stop=True)
    n_blocks = int(ps_rel.block_type_ind.shape[1])
    if len(starts) - 1 != n_blocks:
        raise ValueError(f"Residue count ({len(starts) - 1}) != tmol block count ({n_blocks})")

    for bi, (s0, s1) in enumerate(zip(starts[:-1], starts[1:])):
        bti = int(ps_rel.block_type_ind[0, bi])
        if bti < 0:
            continue
        bt = pbt.active_block_types[bti]
        off = int(ps_rel.block_coord_offset[0, bi])
        a2i = bt.atom_to_idx
        for k in range(s0, s1):
            aname = str(arr_out.atom_name[k]).strip()
            if aname in a2i:
                arr_out.coord[k] = coords_rel[off + a2i[aname]]
    return arr_out


def relax_and_score_glyco_tmol(
    struct_path: Path,
    *,
    glyco_mode: bool = True,
    asn_res_id: int = 51,
    expected_n_sugars: int = 0,
    out_relaxed_cif: Path | None = None,
    num_repeats: int = 2,
    device: str = "cuda:0",
    context_cache: dict[str, Any] | None = None,
    cache_key: str | None = None,
    tmol_module: Any = None,
) -> dict[str, Any]:
    """Run GPU `tmol 0.2.0` FastRelax on a glycosylated (or bare) complex and score physics + SC.

    CRITICAL API requirement (empirically verified on `work` with `tmol 0.2.0`):
    - When `glyco_mode=True`, MUST build/reuse `ctx` via
      `pose_stack_from_atom_array(..., prepare_ligands=True, return_context=True)` and pass
      `beta2016_score_function(dev, param_db=ctx.parameter_database)` (otherwise default
      `param_db` throws `KeyError: 'Elec charge for atom NAG,C1 not found'`).
    """
    import biotite.structure as bs
    import biotite.structure.io.pdbx as pdbx
    import numpy as np
    import torch

    t0 = time.time()
    if tmol_module is None:
        from rfproteina.metrics.physics import tmol_ddg_core as tmol_module

    arr = load_structure_any(struct_path)
    if not glyco_mode:
        arr = arr[~arr.hetero & np.isin(arr.chain_id, ["A", "B"])]

    prep = tmol_module.prepare_tmol_atom_array(arr)
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")

    if glyco_mode:
        cached = context_cache.get(cache_key) if (context_cache is not None and cache_key) else None
        if cached is not None:
            ctx, sfxn = cached
            ps = tmol_module.pose_stack_from_atom_array(prep, dev, context=ctx)
        else:
            ps, ctx = tmol_module.pose_stack_from_atom_array(
                prep, dev, prepare_ligands=True, return_context=True
            )
            sfxn = tmol_module.beta2016_score_function(dev, param_db=ctx.parameter_database)
            if context_cache is not None and cache_key:
                context_cache[cache_key] = (ctx, sfxn)
    else:
        ps = tmol_module.pose_stack_from_atom_array(prep, dev)
        sfxn = tmol_module.beta2016_score_function(dev)

    t_build = time.time() - t0
    t1 = time.time()
    with torch.inference_mode(False), torch.enable_grad():
        ps_rel = tmol_module.relax_pose_stack(ps, sfxn, cartesian=True, num_repeats=num_repeats)
    t_relax = time.time() - t1

    with torch.no_grad():
        bp = sfxn.render_block_pair_scoring_module(ps_rel)(ps_rel.coords, sum_terms=False)[:, 0]
    bp_np = (bp + bp.transpose(-1, -2)).detach().cpu().numpy()

    starts = bs.get_residue_starts(arr, add_exclusive_stop=False)
    res_chains = [str(arr.chain_id[s]) for s in starts]
    b_blocks = np.array([i for i, c in enumerate(res_chains) if c == "B"], dtype=np.int64)
    other_blocks = np.array([i for i, c in enumerate(res_chains) if c != "B"], dtype=np.int64)
    e_int = float(bp_np.sum(0)[np.ix_(other_blocks, b_blocks)].sum()) if (len(b_blocks) and len(other_blocks)) else 0.0

    arr_rel = _write_relaxed_coords_to_array(arr, ps_rel)
    if out_relaxed_cif is not None:
        out_relaxed_cif.parent.mkdir(parents=True, exist_ok=True)
        cf_out = pdbx.CIFFile()
        pdbx.set_structure(cf_out, arr_rel, include_bonds=True)
        cf_out.write(str(out_relaxed_cif))

    # Complex CA RMSD shift before vs after relax
    ca0 = arr[(arr.atom_name == "CA") & (~arr.hetero)].coord
    ca1 = arr_rel[(arr_rel.atom_name == "CA") & (~arr_rel.hetero)].coord
    if len(ca0) >= 3 and len(ca0) == len(ca1):
        p0, p1 = ca0.mean(0), ca1.mean(0)
        U, _, Vt = np.linalg.svd((ca1 - p1).T @ (ca0 - p0))
        D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
        ca_rmsd = float(np.sqrt((((ca1 - p1) @ (U @ D @ Vt) - (ca0 - p0)) ** 2).sum(1).mean()))
    else:
        ca_rmsd = float("nan")

    side_a = arr_rel[arr_rel.chain_id != "B"]
    side_b = arr_rel[arr_rel.chain_id == "B"]
    dsasa = compute_biotite_dsasa(side_a, side_b)
    e_per_100 = (100.0 * e_int / dsasa) if dsasa > 1e-6 else float("nan")
    sc_res = compute_sc_python(side_a, side_b)

    out: dict[str, Any] = {
        "tmol_E_int": e_int,
        "biotite_dSASA": dsasa,
        "tmol_E_per_dSASA_x100": e_per_100,
        "sc_python": sc_res["sc"],
        "sc_raw": sc_res["sc_raw"],
        "sc_a2b": sc_res["sc_a2b"],
        "sc_b2a": sc_res["sc_b2a"],
        "ca_rmsd_shift": ca_rmsd,
        "build_sec": round(t_build, 2),
        "relax_sec": round(t_relax, 2),
        "out_relaxed_cif": str(out_relaxed_cif) if out_relaxed_cif is not None else "",
    }
    if glyco_mode and expected_n_sugars > 0:
        stereo = gb.check_glycan_stereochemistry(arr_rel, asn_res_id=asn_res_id, expected_n_sugars=expected_n_sugars)
        out["post_relax_stereo"] = stereo
        out["glyco_stereo_ok"] = stereo["glyco_stereo_ok"]
    return out


def cmd_relax_pair(args: argparse.Namespace) -> int:
    """CLI: relax paired glyco + bare structures with tmol 0.2.0 and compute ΔE_tmol + SC."""
    res_g = relax_and_score_glyco_tmol(
        Path(args.glyco_struct),
        glyco_mode=True,
        asn_res_id=args.n_pos,
        expected_n_sugars=args.expected_sugars,
        out_relaxed_cif=Path(args.out_glyco_cif) if args.out_glyco_cif else None,
        num_repeats=args.num_repeats,
        device=args.device,
    )
    out: dict[str, Any] = {"glyco": res_g}
    if args.bare_struct:
        res_b = relax_and_score_glyco_tmol(
            Path(args.bare_struct),
            glyco_mode=False,
            out_relaxed_cif=Path(args.out_bare_cif) if args.out_bare_cif else None,
            num_repeats=args.num_repeats,
            device=args.device,
        )
        out["bare"] = res_b
        out["delta_e_tmol"] = compute_delta_e_tmol(res_g["tmol_E_int"], res_b["tmol_E_int"])
    payload = json.dumps(out, indent=2)
    if args.out_json:
        Path(args.out_json).write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0


def cmd_calibrate_sc(args: argparse.Namespace) -> int:
    """CLI: compute Python SC across a directory of PDB/CIF files and calibrate against Rosetta TSV."""
    struct_dir = Path(args.struct_dir)
    sc_map: dict[str, float] = {}
    for p in sorted(list(struct_dir.glob("*.pdb")) + list(struct_dir.glob("*.cif"))):
        arr = load_structure_any(p)
        side_a = arr[arr.chain_id != "B"]
        side_b = arr[arr.chain_id == "B"]
        sc_map[p.stem] = compute_sc_python(side_a, side_b)["sc"]
    cal = calibrate_sc_against_rosetta(Path(args.rosetta_tsv), sc_map)
    print(json.dumps({"calibration": cal, "per_design": sc_map}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_rp = sub.add_parser("relax_pair")
    p_rp.add_argument("--glyco-struct", required=True)
    p_rp.add_argument("--bare-struct", default="")
    p_rp.add_argument("--n-pos", type=int, default=51)
    p_rp.add_argument("--expected-sugars", type=int, default=9)
    p_rp.add_argument("--out-glyco-cif", default="")
    p_rp.add_argument("--out-bare-cif", default="")
    p_rp.add_argument("--num-repeats", type=int, default=2)
    p_rp.add_argument("--device", default="cuda:0")
    p_rp.add_argument("--out-json", default="")
    p_rp.set_defaults(func=cmd_relax_pair)

    p_cal = sub.add_parser("calibrate_sc")
    p_cal.add_argument("--rosetta-tsv", required=True)
    p_cal.add_argument("--struct-dir", required=True)
    p_cal.set_defaults(func=cmd_calibrate_sc)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
