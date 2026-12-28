#!/usr/bin/env python3
"""Analyze 50 ns MD trajectory RMSD-vs-time equilibration curves on `work`.

Computes 4 frame-by-frame RMSD curves relative to frame 0 across the trajectory:
  a) Internal binder-trimer Cα RMSD (aligned on binder trimer Cα)
  b) Per-monomer internal Cα RMSD (mean across the 3 binder monomers)
  c) Pocket-to-Galactose heavy-atom RMSD (align each monomer pocket Cα, measure
     un-realigned heavy-atom RMSD of its bound terminal Gal)
  d) Global complex Cα RMSD (aligned on Factor C Sushi-4 Cα, measure binder trimer Cα)

Computes 0–25 ns vs 25–50 ns mean, SD, and linear slope (Å / 10 ns) for each curve,
issues an explicit equilibration verdict (`EQUILIBRATED_AT_50NS` vs
`STILL_DRIFTING_NEED_100NS`), and writes a JSON report + 2x2 publication PNG.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


DEFAULT_BINDER_CHAINS: tuple[str, ...] = ("B", "C", "D")
DEFAULT_POCKET_GAL_PAIRS: tuple[tuple[str, str], ...] = (("B", "N"), ("C", "O"), ("D", "P"))
SOLVENT_RESNAMES: frozenset[str] = frozenset({"HOH", "WAT", "TIP3", "OPC", "SOL", "NA", "CL", "K", "MG", "CA"})


def kabsch_transform(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(rot, mob_centroid, tgt_centroid)` mapping `mobile` onto `target` via `(pts - mc) @ rot + tc`."""
    mob = np.asarray(mobile, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    if mob.shape != tgt.shape or mob.ndim != 2 or mob.shape[1] != 3 or mob.shape[0] < 3:
        raise ValueError(f"kabsch_transform requires matching (N>=3, 3) arrays, got {mob.shape} vs {tgt.shape}")
    mc = mob.mean(axis=0)
    tc = tgt.mean(axis=0)
    cov = (mob - mc).T @ (tgt - tc)
    u, _, vt = np.linalg.svd(cov)
    det_sign = float(np.sign(np.linalg.det(u @ vt)))
    if det_sign == 0.0:
        det_sign = 1.0
    rot = u @ np.diag([1.0, 1.0, det_sign]) @ vt
    return rot, mc, tc


def apply_transform(pts: np.ndarray, rot: np.ndarray, mc: np.ndarray, tc: np.ndarray) -> np.ndarray:
    """Apply `(pts - mc) @ rot + tc` to `(N, 3)` coordinates."""
    return (np.asarray(pts, dtype=np.float64) - mc) @ rot + tc


def rmsd(a: np.ndarray, b: np.ndarray) -> float:
    """Compute root-mean-square deviation in Å between matching `(N, 3)` coordinate arrays."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if diff.size == 0:
        raise ValueError("Empty coordinate array for RMSD")
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def aligned_rmsd(mobile: np.ndarray, target: np.ndarray) -> float:
    """Kabsch-align `mobile` onto `target` and return RMSD in Å."""
    rot, mc, tc = kabsch_transform(mobile, target)
    return rmsd(apply_transform(mobile, rot, mc, tc), target)


def linear_window_stats(times_ns: np.ndarray, values_A: np.ndarray) -> dict[str, Any]:
    """Compute mean, SD, min, max, and linear slope (`Å / 10 ns`) over a time window."""
    t = np.asarray(times_ns, dtype=np.float64)
    y = np.asarray(values_A, dtype=np.float64)
    n = int(t.size)
    if n == 0 or y.size != n:
        raise ValueError(f"Invalid window lengths: t={t.size}, y={y.size}")
    mean_v = float(np.mean(y))
    sd_v = float(np.std(y, ddof=1)) if n > 1 else 0.0
    if n >= 2 and float(np.ptp(t)) > 0.0:
        t_centered = t - np.mean(t)
        y_centered = y - mean_v
        denom = float(np.sum(t_centered * t_centered))
        slope_per_ns = float(np.sum(t_centered * y_centered) / denom) if denom > 0.0 else 0.0
        intercept = mean_v - slope_per_ns * float(np.mean(t))
    else:
        slope_per_ns = 0.0
        intercept = mean_v
    slope_per_10ns = slope_per_ns * 10.0
    span_ns = float(t[-1] - t[0]) if n >= 2 else 0.0
    return {
        "n_frames": n,
        "t_start_ns": round(float(t[0]), 4),
        "t_end_ns": round(float(t[-1]), 4),
        "mean_A": round(mean_v, 4),
        "sd_A": round(sd_v, 4),
        "min_A": round(float(np.min(y)), 4),
        "max_A": round(float(np.max(y)), 4),
        "slope_A_per_ns": round(slope_per_ns, 6),
        "slope_A_per_10ns": round(slope_per_10ns, 4),
        "intercept_A": round(intercept, 4),
        "linear_drift_over_window_A": round(slope_per_ns * span_ns, 4),
    }


def summarize_curve_windows(
    times_ns: np.ndarray,
    values_A: np.ndarray,
    split_ns: float = 25.0,
) -> dict[str, Any]:
    """Compute `0_25ns`, `25_50ns`, `full_0_50ns`, and `delta_mean` summaries for one curve."""
    t = np.asarray(times_ns, dtype=np.float64)
    y = np.asarray(values_A, dtype=np.float64)
    mask_first = t < split_ns
    mask_second = t >= split_ns
    if not np.any(mask_first) or not np.any(mask_second):
        raise ValueError(
            f"Split at {split_ns} ns produced empty half (first={int(np.sum(mask_first))}, second={int(np.sum(mask_second))})"
        )
    w1 = linear_window_stats(t[mask_first], y[mask_first])
    w2 = linear_window_stats(t[mask_second], y[mask_second])
    w_all = linear_window_stats(t, y)
    return {
        "early_0_25ns": w1,
        "late_25_50ns": w2,
        "full_0_50ns": w_all,
        "delta_mean_late_minus_early_A": round(float(w2["mean_A"] - w1["mean_A"]), 4),
        "delta_sd_late_minus_early_A": round(float(w2["sd_A"] - w1["sd_A"]), 4),
    }


def evaluate_equilibration(
    curve_summaries: dict[str, dict[str, Any]],
    *,
    max_internal_trimer_slope_10ns: float = 0.50,
    max_internal_trimer_sd_A: float = 1.50,
    max_monomer_slope_10ns: float = 0.30,
    max_monomer_sd_A: float = 0.80,
    max_pocket_gal_slope_10ns: float = 0.30,
    max_pocket_gal_sd_A: float = 0.80,
    max_global_complex_slope_10ns: float = 2.50,
) -> dict[str, Any]:
    """Issue `EQUILIBRATED_AT_50NS` or `STILL_DRIFTING_NEED_100NS` from 25–50 ns slopes & SDs."""
    checks: dict[str, dict[str, Any]] = {}

    def _check(key: str, slope_limit: float, sd_limit: float | None) -> bool:
        late = curve_summaries[key]["late_25_50ns"]
        slope_abs = abs(float(late["slope_A_per_10ns"]))
        sd_val = float(late["sd_A"])
        slope_ok = slope_abs <= slope_limit
        sd_ok = True if sd_limit is None else (sd_val <= sd_limit)
        passed = bool(slope_ok and sd_ok)
        checks[key] = {
            "passed": passed,
            "late_slope_A_per_10ns": late["slope_A_per_10ns"],
            "abs_late_slope_limit_A_per_10ns": slope_limit,
            "slope_ok": slope_ok,
            "late_sd_A": late["sd_A"],
            "late_sd_limit_A": sd_limit,
            "sd_ok": sd_ok,
        }
        return passed

    c1 = _check("internal_trimer_ca_rmsd_A", max_internal_trimer_slope_10ns, max_internal_trimer_sd_A)
    c2 = _check("per_monomer_ca_rmsd_mean_A", max_monomer_slope_10ns, max_monomer_sd_A)
    c3 = _check("pocket_to_gal_heavy_rmsd_mean_A", max_pocket_gal_slope_10ns, max_pocket_gal_sd_A)
    c4 = _check("global_complex_ca_rmsd_A", max_global_complex_slope_10ns, None)

    internal_equilibrated = bool(c1 and c2 and c3)
    all_equilibrated = bool(internal_equilibrated and c4)
    verdict = "EQUILIBRATED_AT_50NS" if all_equilibrated else "STILL_DRIFTING_NEED_100NS"

    failing_reasons: list[str] = []
    for k, info in checks.items():
        if not info["passed"]:
            if not info["slope_ok"]:
                failing_reasons.append(
                    f"{k}: |25-50ns slope|={abs(info['late_slope_A_per_10ns']):.3f} > {info['abs_late_slope_limit_A_per_10ns']:.2f} Å/10ns"
                )
            if not info["sd_ok"]:
                failing_reasons.append(
                    f"{k}: 25-50ns SD={info['late_sd_A']:.3f} > {info['late_sd_limit_A']:.2f} Å"
                )

    return {
        "verdict": verdict,
        "internal_fold_and_pocket_equilibrated": internal_equilibrated,
        "global_complex_hinge_equilibrated": c4,
        "failing_reasons": failing_reasons,
        "criteria": checks,
    }


def _iter_pdb_models(pdb_path: Path) -> Iterable[list[tuple[str, int, str, str, tuple[float, float, float]]]]:
    """Stream heavy atoms `(chain, resseq, resname, atomname, xyz)` model-by-model from a multi-MODEL PDB."""
    atoms: list[tuple[str, int, str, str, tuple[float, float, float]]] = []
    saw_model = False
    with Path(pdb_path).open("r", encoding="utf-8") as fh:
        for ln in fh:
            if ln.startswith("MODEL"):
                if atoms:
                    yield atoms
                    atoms = []
                saw_model = True
                continue
            if ln.startswith("ENDMDL"):
                if atoms:
                    yield atoms
                    atoms = []
                continue
            if not (ln.startswith("ATOM") or ln.startswith("HETATM")):
                continue
            if len(ln) < 54:
                continue
            rn = ln[17:20].strip().upper()
            if rn in SOLVENT_RESNAMES:
                continue
            an = ln[12:16].strip().upper()
            el = (ln[76:78].strip().upper() if len(ln) >= 78 else "") or an[0]
            if el == "H" or an.startswith("H"):
                continue
            cid = ln[21:22].strip()
            rid = int(ln[22:26].strip())
            xyz = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
            atoms.append((cid, rid, rn, an, xyz))
    if atoms or not saw_model:
        if atoms:
            yield atoms


def infer_pocket_gal_pairs(summary_json: Path | None) -> tuple[tuple[str, str], ...]:
    """Extract `(binder_chain, gal_chain)` pairs from a Wave 15 MD summary JSON if present."""
    if summary_json is None or not Path(summary_json).exists():
        return DEFAULT_POCKET_GAL_PAIRS
    data = json.loads(Path(summary_json).read_text(encoding="utf-8"))
    per_gal = data.get("analysis", {}).get("per_gal", {})
    pairs: list[tuple[str, str]] = []
    for _arm, info in sorted(per_gal.items()):
        bc = str(info.get("docked_binder_chain", "")).strip()
        gc = str(info.get("gal_chain_id", "")).strip()
        if bc and gc:
            pairs.append((bc, gc))
    return tuple(pairs) if len(pairs) == 3 else DEFAULT_POCKET_GAL_PAIRS


def parse_pocket_gal_pairs_arg(raw: str | None, summary_json: Path | None = None) -> tuple[tuple[str, str], ...]:
    """Parse `B:N,C:O,D:P` CLI string or fall back to summary JSON / defaults."""
    if not raw:
        return infer_pocket_gal_pairs(summary_json)
    out: list[tuple[str, str]] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"Expected B:N pair syntax, got {tok!r}")
        bc, gc = tok.split(":", 1)
        out.append((bc.strip(), gc.strip()))
    if not out:
        raise ValueError("Empty --pocket-gal-pairs")
    return tuple(out)


def analyze_trajectory(
    traj_pdb: Path,
    *,
    summary_json: Path | None = None,
    binder_chains: Sequence[str] = DEFAULT_BINDER_CHAINS,
    pocket_gal_pairs: Sequence[tuple[str, str]] | None = None,
    target_chain: str = "A",
    target_res_min: int = 1,
    target_res_max: int = 84,
    crd_res_max: int = 138,
    stalk_res_min: int = 149,
    pocket_cutoff_A: float = 8.0,
    save_interval_ps: float | None = None,
    split_ns: float = 25.0,
) -> dict[str, Any]:
    """Stream `traj_pdb` and compute all 4 RMSD curves, window stats, and equilibration verdict."""
    traj_pdb = Path(traj_pdb)
    if pocket_gal_pairs is None:
        pocket_gal_pairs = infer_pocket_gal_pairs(summary_json)

    if save_interval_ps is None:
        if summary_json is not None and Path(summary_json).exists():
            sdata = json.loads(Path(summary_json).read_text(encoding="utf-8"))
            save_interval_ps = float(sdata.get("md_run", {}).get("save_interval_ps", 50.0))
        else:
            save_interval_ps = 50.0
    dt_ns = float(save_interval_ps) / 1000.0

    binder_set = set(binder_chains)
    gal_set = {gc for _, gc in pocket_gal_pairs}

    ref_idx_setup = False
    target_idx: list[int] = []
    trimer_ca_idx: list[int] = []
    crd_ca_idx: list[int] = []
    stalk_ca_idx: list[int] = []
    mono_ca_idx: dict[str, list[int]] = {c: [] for c in binder_chains}
    mono_crd_ca_idx: dict[str, list[int]] = {c: [] for c in binder_chains}
    pocket_ca_idx: dict[tuple[str, str], list[int]] = {}
    gal_heavy_idx: dict[tuple[str, str], list[int]] = {}
    pocket_res_map: dict[str, list[int]] = {}

    ref_xyz: np.ndarray | None = None
    expected_n_atoms: int | None = None

    curves: dict[str, list[float]] = {
        "internal_trimer_ca_rmsd_A": [],
        "crd_trimer_ca_rmsd_A": [],
        "stalk_trimer_ca_rmsd_A": [],
        "per_monomer_ca_rmsd_mean_A": [],
        "per_monomer_crd_ca_rmsd_mean_A": [],
        "pocket_to_gal_heavy_rmsd_mean_A": [],
        "global_complex_ca_rmsd_A": [],
        "target_sushi4_ca_rmsd_A": [],
    }
    per_monomer_by_chain: dict[str, list[float]] = {c: [] for c in binder_chains}
    per_pocket_by_pair: dict[str, list[float]] = {f"{bc}:{gc}": [] for bc, gc in pocket_gal_pairs}
    times_ns: list[float] = []

    for frame_idx, atoms in enumerate(_iter_pdb_models(traj_pdb)):
        coords = np.asarray([a[4] for a in atoms], dtype=np.float64)
        if not ref_idx_setup:
            expected_n_atoms = len(atoms)
            ref_xyz = coords.copy()
            for idx, (cid, rid, _rn, an, _xyz) in enumerate(atoms):
                if cid == target_chain and an == "CA" and target_res_min <= rid <= target_res_max:
                    target_idx.append(idx)
                elif cid in binder_set and an == "CA":
                    trimer_ca_idx.append(idx)
                    mono_ca_idx[cid].append(idx)
                    if rid <= crd_res_max:
                        crd_ca_idx.append(idx)
                        mono_crd_ca_idx[cid].append(idx)
                    if rid >= stalk_res_min:
                        stalk_ca_idx.append(idx)

            for bc, gc in pocket_gal_pairs:
                g_indices = [idx for idx, (cid, _rid, _rn, _an, _xyz) in enumerate(atoms) if cid == gc]
                if not g_indices:
                    raise ValueError(f"No heavy atoms found for Gal chain {gc!r} in frame 0")
                g_xyz = coords[g_indices]
                b_indices = [idx for idx, (cid, _rid, _rn, _an, _xyz) in enumerate(atoms) if cid == bc]
                b_xyz = coords[b_indices]
                # Distance from each binder heavy atom to nearest Gal heavy atom
                dmat = np.linalg.norm(b_xyz[:, None, :] - g_xyz[None, :, :], axis=2)
                min_d = np.min(dmat, axis=1)
                p_rids = sorted({atoms[b_indices[j]][1] for j in np.where(min_d <= pocket_cutoff_A)[0]})
                p_rid_set = set(p_rids)
                p_ca = [
                    idx
                    for idx, (cid, rid, _rn, an, _xyz) in enumerate(atoms)
                    if cid == bc and an == "CA" and rid in p_rid_set
                ]
                if len(p_ca) < 4:
                    raise ValueError(f"Too few pocket CA atoms ({len(p_ca)}) for {bc}:{gc}")
                pocket_ca_idx[(bc, gc)] = p_ca
                gal_heavy_idx[(bc, gc)] = g_indices
                pocket_res_map[f"{bc}:{gc}"] = p_rids

            if len(target_idx) < 10:
                raise ValueError(
                    f"Expected >=10 target CA atoms in {target_chain}:{target_res_min}-{target_res_max}, got {len(target_idx)}"
                )
            if len(trimer_ca_idx) < 10:
                raise ValueError(f"Expected >=10 trimer CA atoms, got {len(trimer_ca_idx)}")
            ref_idx_setup = True
        else:
            if len(atoms) != expected_n_atoms:
                raise ValueError(
                    f"Frame {frame_idx}: atom count changed ({len(atoms)} vs {expected_n_atoms})"
                )

        assert ref_xyz is not None
        times_ns.append(round(frame_idx * dt_ns, 6))

        # a) Internal binder-trimer Cα RMSD (+ CRD & CC-Tri sub-diagnostics)
        curves["internal_trimer_ca_rmsd_A"].append(
            aligned_rmsd(coords[trimer_ca_idx], ref_xyz[trimer_ca_idx])
        )
        curves["crd_trimer_ca_rmsd_A"].append(
            aligned_rmsd(coords[crd_ca_idx], ref_xyz[crd_ca_idx]) if len(crd_ca_idx) >= 3 else math.nan
        )
        curves["stalk_trimer_ca_rmsd_A"].append(
            aligned_rmsd(coords[stalk_ca_idx], ref_xyz[stalk_ca_idx]) if len(stalk_ca_idx) >= 3 else math.nan
        )

        # b) Per-monomer internal Cα RMSD (mean across the 3 monomers)
        mono_vals: list[float] = []
        mono_crd_vals: list[float] = []
        for bc in binder_chains:
            v = aligned_rmsd(coords[mono_ca_idx[bc]], ref_xyz[mono_ca_idx[bc]])
            per_monomer_by_chain[bc].append(v)
            mono_vals.append(v)
            if len(mono_crd_ca_idx[bc]) >= 3:
                mono_crd_vals.append(aligned_rmsd(coords[mono_crd_ca_idx[bc]], ref_xyz[mono_crd_ca_idx[bc]]))
        curves["per_monomer_ca_rmsd_mean_A"].append(float(np.mean(mono_vals)))
        curves["per_monomer_crd_ca_rmsd_mean_A"].append(
            float(np.mean(mono_crd_vals)) if mono_crd_vals else math.nan
        )

        # c) Pocket-to-Galactose RMSD (align pocket Cα, measure un-realigned Gal heavy-atom RMSD)
        p_vals: list[float] = []
        for bc, gc in pocket_gal_pairs:
            p_idx = pocket_ca_idx[(bc, gc)]
            g_idx = gal_heavy_idx[(bc, gc)]
            rot_p, mc_p, tc_p = kabsch_transform(coords[p_idx], ref_xyz[p_idx])
            gal_aligned = apply_transform(coords[g_idx], rot_p, mc_p, tc_p)
            v_pg = rmsd(gal_aligned, ref_xyz[g_idx])
            per_pocket_by_pair[f"{bc}:{gc}"].append(v_pg)
            p_vals.append(v_pg)
        curves["pocket_to_gal_heavy_rmsd_mean_A"].append(float(np.mean(p_vals)))

        # d) Global complex Cα RMSD (align on Sushi 4, measure binder trimer Cα)
        rot_t, mc_t, tc_t = kabsch_transform(coords[target_idx], ref_xyz[target_idx])
        curves["target_sushi4_ca_rmsd_A"].append(
            rmsd(apply_transform(coords[target_idx], rot_t, mc_t, tc_t), ref_xyz[target_idx])
        )
        trimer_in_target_frame = apply_transform(coords[trimer_ca_idx], rot_t, mc_t, tc_t)
        curves["global_complex_ca_rmsd_A"].append(rmsd(trimer_in_target_frame, ref_xyz[trimer_ca_idx]))

    if not times_ns:
        raise ValueError(f"No frames parsed from {traj_pdb}")

    t_arr = np.asarray(times_ns, dtype=np.float64)
    primary_keys = (
        "internal_trimer_ca_rmsd_A",
        "per_monomer_ca_rmsd_mean_A",
        "pocket_to_gal_heavy_rmsd_mean_A",
        "global_complex_ca_rmsd_A",
    )
    all_keys = tuple(curves.keys())
    summaries: dict[str, dict[str, Any]] = {}
    for k in all_keys:
        arr = np.asarray(curves[k], dtype=np.float64)
        if np.all(np.isnan(arr)):
            continue
        summaries[k] = summarize_curve_windows(t_arr, arr, split_ns=split_ns)

    for bc, vals in per_monomer_by_chain.items():
        summaries[f"monomer_{bc}_ca_rmsd_A"] = summarize_curve_windows(
            t_arr, np.asarray(vals, dtype=np.float64), split_ns=split_ns
        )
    for pair_key, vals in per_pocket_by_pair.items():
        summaries[f"pocket_{pair_key.replace(':', '_')}_gal_rmsd_A"] = summarize_curve_windows(
            t_arr, np.asarray(vals, dtype=np.float64), split_ns=split_ns
        )

    equil = evaluate_equilibration(summaries)
    return {
        "traj_pdb": str(traj_pdb),
        "summary_json": str(summary_json) if summary_json else None,
        "n_frames": len(times_ns),
        "save_interval_ps": save_interval_ps,
        "t_start_ns": times_ns[0],
        "t_end_ns": times_ns[-1],
        "split_ns": split_ns,
        "selections": {
            "target_sushi4_ca_count": len(target_idx),
            "target_chain": target_chain,
            "target_res_range": [target_res_min, target_res_max],
            "binder_chains": list(binder_chains),
            "trimer_ca_count": len(trimer_ca_idx),
            "per_monomer_ca_counts": {c: len(v) for c, v in mono_ca_idx.items()},
            "pocket_cutoff_A": pocket_cutoff_A,
            "pocket_gal_pairs": [[bc, gc] for bc, gc in pocket_gal_pairs],
            "pocket_res_ids": pocket_res_map,
            "pocket_ca_counts": {f"{bc}:{gc}": len(v) for (bc, gc), v in pocket_ca_idx.items()},
            "gal_heavy_counts": {f"{bc}:{gc}": len(v) for (bc, gc), v in gal_heavy_idx.items()},
        },
        "equilibration": equil,
        "primary_curves": list(primary_keys),
        "summaries": summaries,
        "time_ns": times_ns,
        "series": {
            **{k: [round(x, 4) for x in v] for k, v in curves.items()},
            "per_monomer_by_chain": {c: [round(x, 4) for x in v] for c, v in per_monomer_by_chain.items()},
            "per_pocket_by_pair": {p: [round(x, 4) for x in v] for p, v in per_pocket_by_pair.items()},
        },
    }


def render_rmsd_plot(report: dict[str, Any], out_png: Path) -> Path:
    """Render a clean 2x2 publication-quality PNG of the 4 RMSD curves with 0–25 vs 25–50 ns fits."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    t = np.asarray(report["time_ns"], dtype=np.float64)
    split_ns = float(report["split_ns"])
    m1 = t < split_ns
    m2 = t >= split_ns

    verdict = report["equilibration"]["verdict"]
    verdict_color = "#1b7837" if verdict == "EQUILIBRATED_AT_50NS" else "#b2182b"

    panels = [
        (
            "a) Internal Binder-Trimer Cα RMSD",
            "Aligned on binder trimer (B,C,D) Cα -> trimer fold & CC-Tri",
            "internal_trimer_ca_rmsd_A",
            "#1f5a92",
            None,
        ),
        (
            "b) Per-Monomer Internal Cα RMSD",
            "Mean across monomers B, C, D (individual traces thin)",
            "per_monomer_ca_rmsd_mean_A",
            "#2a7f62",
            ("monomers", report["series"]["per_monomer_by_chain"]),
        ),
        (
            "c) Pocket-to-Galactose Heavy-Atom RMSD",
            "Aligned on monomer pocket Cα -> bound terminal Gal (B:N, C:O, D:P)",
            "pocket_to_gal_heavy_rmsd_mean_A",
            "#b35806",
            ("pockets", report["series"]["per_pocket_by_pair"]),
        ),
        (
            "d) Global Complex Cα RMSD (Sushi-4 Aligned)",
            "Aligned on Factor C Sushi-4 (A:1–84) -> rigid hinge sway on N-glycan",
            "global_complex_ca_rmsd_A",
            "#762a83",
            None,
        ),
    ]

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), sharex=True)
    axes_flat = axes.ravel()

    for ax, (title, subtitle, key, color, sub_traces) in zip(axes_flat, panels):
        y = np.asarray(report["series"][key], dtype=np.float64)
        summ = report["summaries"][key]
        w1 = summ["early_0_25ns"]
        w2 = summ["late_25_50ns"]

        if sub_traces is not None:
            _kind, sub_dict = sub_traces
            sub_colors = ["#8da0cb", "#66c2a5", "#fc8d62"]
            for idx_s, (s_name, s_vals) in enumerate(sorted(sub_dict.items())):
                ax.plot(
                    t,
                    s_vals,
                    color=sub_colors[idx_s % len(sub_colors)],
                    lw=0.8,
                    alpha=0.55,
                    label=s_name,
                )

        ax.plot(t, y, color=color, lw=1.6, alpha=0.92, label="mean" if sub_traces else "RMSD")
        ax.axvline(split_ns, color="#555555", ls="--", lw=1.0, alpha=0.8)

        # Linear trend fits on 0-25 ns and 25-50 ns
        t1 = t[m1]
        y1_fit = w1["slope_A_per_ns"] * t1 + w1["intercept_A"]
        t2 = t[m2]
        y2_fit = w2["slope_A_per_ns"] * t2 + w2["intercept_A"]
        ax.plot(t1, y1_fit, color="#111111", ls=":", lw=1.5)
        ax.plot(t2, y2_fit, color="#d73027", ls="-.", lw=1.7)

        ax.set_title(f"{title}\n{subtitle}", loc="left", pad=8)
        ax.set_ylabel("RMSD (Å)")
        ax.grid(True, alpha=0.22, lw=0.6)

        stats_txt = (
            f"0–25 ns:  {w1['mean_A']:.2f} ± {w1['sd_A']:.2f} Å  (slope {w1['slope_A_per_10ns']:+.2f} Å/10ns)\n"
            f"25–50 ns: {w2['mean_A']:.2f} ± {w2['sd_A']:.2f} Å  (slope {w2['slope_A_per_10ns']:+.2f} Å/10ns)"
        )
        ax.text(
            0.025,
            0.96,
            stats_txt,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.7,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.90),
        )
        if sub_traces is not None:
            ax.legend(loc="lower right", frameon=True, framealpha=0.85, ncol=4, fontsize=8)

    axes_flat[2].set_xlabel("Simulation Time (ns)")
    axes_flat[3].set_xlabel("Simulation Time (ns)")

    fig.suptitle(
        f"50 ns Explicit-Solvent MD Equilibration: Gal-3C N174A H9 CC-Tri + Factor C N624 A3G3F  |  Verdict: {verdict}",
        fontsize=13,
        fontweight="bold",
        color=verdict_color,
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    return out_png


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compute 50 ns MD RMSD-vs-time equilibration curves and verdict.")
    ap.add_argument("--traj-pdb", type=Path, required=True, help="Multi-MODEL MD trajectory PDB path.")
    ap.add_argument("--summary-json", type=Path, default=None, help="Optional MD summary JSON for timing & Gal mapping.")
    ap.add_argument("--out-json", type=Path, required=True, help="Output equilibration report JSON path.")
    ap.add_argument("--out-png", type=Path, default=None, help="Output 2x2 equilibration PNG path.")
    ap.add_argument("--binder-chains", type=str, default="B,C,D")
    ap.add_argument("--pocket-gal-pairs", type=str, default=None, help="Override e.g. B:N,C:O,D:P")
    ap.add_argument("--target-chain", type=str, default="A")
    ap.add_argument("--target-res-min", type=int, default=1)
    ap.add_argument("--target-res-max", type=int, default=84)
    ap.add_argument("--pocket-cutoff-A", type=float, default=8.0)
    ap.add_argument("--save-interval-ps", type=float, default=None)
    ap.add_argument("--split-ns", type=float, default=25.0)
    args = ap.parse_args(argv)

    b_chains = tuple(c.strip() for c in args.binder_chains.split(",") if c.strip())
    pg_pairs = parse_pocket_gal_pairs_arg(args.pocket_gal_pairs, summary_json=args.summary_json)

    report = analyze_trajectory(
        args.traj_pdb,
        summary_json=args.summary_json,
        binder_chains=b_chains,
        pocket_gal_pairs=pg_pairs,
        target_chain=args.target_chain,
        target_res_min=args.target_res_min,
        target_res_max=args.target_res_max,
        pocket_cutoff_A=args.pocket_cutoff_A,
        save_interval_ps=args.save_interval_ps,
        split_ns=args.split_ns,
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.out_png is not None:
        render_rmsd_plot(report, args.out_png)

    compact = {
        "n_frames": report["n_frames"],
        "t_end_ns": report["t_end_ns"],
        "equilibration": report["equilibration"],
        "primary_summaries": {k: report["summaries"][k] for k in report["primary_curves"]},
        "out_json": str(args.out_json),
        "out_png": str(args.out_png) if args.out_png is not None else None,
    }
    print(json.dumps(compact, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
