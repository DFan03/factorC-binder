#!/usr/bin/env python3
"""Audit 0-40 ns MD trajectory (`bb08_sol01_cctri7h`) on `work` and render final-frame `.pse`."""
from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

SOLVENT_AND_ION_RESNS: frozenset[str] = frozenset({
    "HOH", "WAT", "TIP3", "TIP3P", "OPC", "SOL",
    "NA", "CL", "K", "NA+", "CL-", "K+", "MG", "ZN", "SOD", "CLA",
})

SUGAR_RESN_SEL = "+".join([
    "NAG", "BMA", "MAN", "GAL", "FUC",
    "UYB", "4YB", "0FA", "0fA", "VMB", "YMA", "2MA", "0LB",
])

A3G3F_LINKS: tuple[tuple[str, str, str, str], ...] = (
    ("E", "C1", "A", "ND2"),
    ("F", "C1", "E", "O4"),
    ("G", "C1", "E", "O6"),
    ("H", "C1", "F", "O4"),
    ("I", "C1", "H", "O3"),
    ("J", "C1", "H", "O6"),
    ("K", "C1", "I", "O2"),
    ("L", "C1", "I", "O4"),
    ("M", "C1", "J", "O2"),
    ("N", "C1", "K", "O4"),
    ("O", "C1", "L", "O4"),
    ("P", "C1", "M", "O4"),
)


def _mic_diff_A(a: np.ndarray, b: np.ndarray, box_A: np.ndarray | None) -> np.ndarray:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if box_A is not None and len(box_A) == 3 and np.all(box_A > 1e-6):
        diff = diff - np.round(diff / box_A) * box_A
    return diff


def _mic_dist_mat_A(pts_a: np.ndarray, pts_b: np.ndarray, box_A: np.ndarray | None) -> np.ndarray:
    diff = pts_a[:, None, :] - pts_b[None, :, :]
    if box_A is not None and len(box_A) == 3 and np.all(box_A > 1e-6):
        diff = diff - np.round(diff / box_A[None, None, :]) * box_A[None, None, :]
    return np.linalg.norm(diff, axis=-1)


def _mic_com_A(pts: np.ndarray, box_A: np.ndarray | None) -> np.ndarray:
    if len(pts) == 0:
        return np.zeros(3, dtype=np.float64)
    if box_A is not None and len(box_A) == 3 and np.all(box_A > 1e-6):
        anchor = pts[0]
        return np.mean(anchor + _mic_diff_A(pts, anchor, box_A), axis=0)
    return np.mean(pts, axis=0)


def _kabsch_rmsd(mob: np.ndarray, tgt: np.ndarray) -> float:
    mc = mob.mean(axis=0)
    tc = tgt.mean(axis=0)
    cov = (mob - mc).T @ (tgt - tc)
    u, _, vt = np.linalg.svd(cov)
    d = float(np.sign(np.linalg.det(u @ vt))) or 1.0
    rot = u @ np.diag([1.0, 1.0, d]) @ vt
    aligned = (mob - mc) @ rot + tc
    diff = aligned - tgt
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def _parse_pdb_solute_frames(traj_pdb: Path) -> tuple[list[tuple[str, int, str, str, str]], list[tuple[np.ndarray, np.ndarray | None]]]:
    """Stream heavy solute atoms across all MODEL frames of `traj_pdb`."""
    meta: list[tuple[str, int, str, str, str]] = []
    frames: list[tuple[np.ndarray, np.ndarray | None]] = []
    cur_xyz: list[tuple[float, float, float]] = []
    cur_box: np.ndarray | None = None
    in_model = False
    captured_meta = False

    with traj_pdb.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("MODEL"):
                in_model = True
                cur_xyz = []
                cur_box = None
            elif line.startswith("CRYST1") and in_model:
                try:
                    cur_box = np.array([float(line[6:15]), float(line[15:24]), float(line[24:33])], dtype=np.float64)
                except ValueError:
                    cur_box = None
            elif line.startswith(("ATOM", "HETATM")) and in_model:
                resn = line[17:20].strip().upper()
                if resn in SOLVENT_AND_ION_RESNS:
                    continue
                atom_name = line[12:16].strip().upper()
                elem = line[76:78].strip().upper()
                if elem == "H" or atom_name.startswith("H"):
                    continue
                ch = line[21]
                resi = int(line[22:26].strip())
                if not captured_meta:
                    meta.append((ch, resi, resn, atom_name, elem or atom_name[:1]))
                cur_xyz.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
            elif line.startswith("ENDMDL") and in_model:
                if cur_xyz:
                    if not captured_meta:
                        captured_meta = True
                    frames.append((np.asarray(cur_xyz, dtype=np.float64), cur_box))
                in_model = False
    return meta, frames


def _find_gal_trp_residue(
    pts0: np.ndarray,
    box0: np.ndarray | None,
    meta: list[tuple[str, int, str, str, str]],
    gal_chain: str,
    binder_chain: str,
) -> int:
    gal_idx = [i for i, (c, _r, _rn, _an, _el) in enumerate(meta) if c == gal_chain]
    trp_res: dict[int, list[int]] = {}
    for i, (c, r, rn, _an, _el) in enumerate(meta):
        if c == binder_chain and rn == "TRP":
            trp_res.setdefault(r, []).append(i)
    best_r = -1
    best_d = 1e9
    for r, idxs in sorted(trp_res.items()):
        d = float(_mic_dist_mat_A(pts0[gal_idx], pts0[idxs], box0).min())
        if d < best_d:
            best_d = d
            best_r = r
    return best_r


def analyze_trajectory_0_40ns(
    arm_dir: Path,
    out_json: Path,
) -> dict[str, Any]:
    """Compute 0-40 ns Gal occupancy, trp_min, and stalk COM across 0 -> 20 -> 40 ns."""
    traj_pdb = arm_dir / "pos_n624_a3g3f_traj.pdb"
    early_stop_json = arm_dir / "early_stop.json"
    wave15_json = arm_dir / "pos_n624_a3g3f_wave15_md_summary.json"

    meta, frames = _parse_pdb_solute_frames(traj_pdb)
    n_frames = len(frames)
    if n_frames == 0:
        raise RuntimeError(f"No frames parsed from {traj_pdb}")

    early_stop_data = json.loads(early_stop_json.read_text(encoding="utf-8")) if early_stop_json.exists() else {}
    w15_data = json.loads(wave15_json.read_text(encoding="utf-8")) if wave15_json.exists() else {}
    total_ns = float(early_stop_data.get("ns_elapsed") or 40.0)

    pts0, box0 = frames[0]
    binder_chains = ("B", "C", "D")
    gal_pairs = (("N", "B"), ("O", "C"), ("P", "D"))

    # Identify per-chain CA indices (full + C-term 25-res stalk + distal tip)
    ca_by_chain: dict[str, list[tuple[int, int]]] = {b: [] for b in binder_chains}
    for i, (c, r, _rn, an, _el) in enumerate(meta):
        if c in ca_by_chain and an == "CA":
            ca_by_chain[c].append((r, i))
    for b in binder_chains:
        ca_by_chain[b].sort()

    full_ca_idx = {b: [idx for _r, idx in ca_by_chain[b]] for b in binder_chains}
    stalk_ca_idx = {b: [idx for _r, idx in ca_by_chain[b][-25:]] for b in binder_chains}
    tip_ca_idx = {b: ca_by_chain[b][-1][1] for b in binder_chains}
    trimer_ca_all = [idx for b in binder_chains for idx in full_ca_idx[b]]
    stalk_ca_all = [idx for b in binder_chains for idx in stalk_ca_idx[b]]

    # Identify Gal and Trp / pocket heavy atoms
    arm_info: dict[str, dict[str, Any]] = {}
    for gch, bch in gal_pairs:
        trp_resi = _find_gal_trp_residue(pts0, box0, meta, gch, bch)
        gal_idx = [i for i, (c, _r, _rn, _an, _el) in enumerate(meta) if c == gch]
        trp_idx = [i for i, (c, r, rn, _an, _el) in enumerate(meta) if c == bch and r == trp_resi and rn == "TRP"]
        b_heavy = [i for i, (c, _r, _rn, _an, _el) in enumerate(meta) if c == bch]
        res_groups: dict[int, list[int]] = {}
        for i, (c, r, _rn, _an, _el) in enumerate(meta):
            if c == bch:
                res_groups.setdefault(r, []).append(i)
        pocket_idx = [
            i for _r, idxs in sorted(res_groups.items())
            if float(_mic_dist_mat_A(pts0[gal_idx], pts0[idxs], box0).min()) <= 6.0
            for i in idxs
        ]
        arm_info[f"{gch}->{bch}:Trp{trp_resi}"] = {
            "gal_chain": gch,
            "binder_chain": bch,
            "trp_resi": trp_resi,
            "gal_idx": gal_idx,
            "trp_idx": trp_idx,
            "pocket_idx": sorted(set(pocket_idx)),
            "binder_idx": b_heavy,
        }

    # Pre-allocate per-frame traces
    trp_min_traces: dict[str, list[float]] = {k: [] for k in arm_info}
    pocket_min_traces: dict[str, list[float]] = {k: [] for k in arm_info}
    contacts_5A_traces: dict[str, list[int]] = {k: [] for k in arm_info}
    cterm_com_max_trace: list[float] = []
    cterm_com_pairs_trace: list[dict[str, float]] = []
    cterm_tip_max_trace: list[float] = []
    full_com_max_trace: list[float] = []
    full_com_pairs_trace: list[dict[str, float]] = []
    trimer_rmsd_trace: list[float] = []
    stalk_rmsd_trace: list[float] = []

    ref_trimer_ca = pts0[trimer_ca_all]
    ref_stalk_ca = pts0[stalk_ca_all]

    for pts, bx in frames:
        for label, info in arm_info.items():
            g_pts = pts[info["gal_idx"]]
            t_min = float(_mic_dist_mat_A(g_pts, pts[info["trp_idx"]], bx).min())
            p_min = float(_mic_dist_mat_A(g_pts, pts[info["pocket_idx"]], bx).min())
            n_c5 = int((_mic_dist_mat_A(g_pts, pts[info["binder_idx"]], bx) < 5.0).any(axis=0).sum())
            trp_min_traces[label].append(t_min)
            pocket_min_traces[label].append(p_min)
            contacts_5A_traces[label].append(n_c5)

        s_coms = {b: _mic_com_A(pts[stalk_ca_idx[b]], bx) for b in binder_chains}
        f_coms = {b: _mic_com_A(pts[full_ca_idx[b]], bx) for b in binder_chains}
        s_pairs: dict[str, float] = {}
        f_pairs: dict[str, float] = {}
        t_dists: list[float] = []
        for i in range(len(binder_chains)):
            for j in range(i + 1, len(binder_chains)):
                c1, c2 = binder_chains[i], binder_chains[j]
                pk = f"{c1}-{c2}"
                s_pairs[pk] = round(float(np.linalg.norm(_mic_diff_A(s_coms[c1], s_coms[c2], bx))), 3)
                f_pairs[pk] = round(float(np.linalg.norm(_mic_diff_A(f_coms[c1], f_coms[c2], bx))), 3)
                t_dists.append(float(np.linalg.norm(_mic_diff_A(pts[tip_ca_idx[c1]], pts[tip_ca_idx[c2]], bx))))
        cterm_com_pairs_trace.append(s_pairs)
        full_com_pairs_trace.append(f_pairs)
        cterm_com_max_trace.append(max(s_pairs.values()))
        full_com_max_trace.append(max(f_pairs.values()))
        cterm_tip_max_trace.append(round(max(t_dists), 3))

        trimer_rmsd_trace.append(round(_kabsch_rmsd(pts[trimer_ca_all], ref_trimer_ca), 3))
        stalk_rmsd_trace.append(round(_kabsch_rmsd(pts[stalk_ca_all], ref_stalk_ca), 3))

    # Occupancy stats across all frames and post-equilibration frames (discarding first ~0.5 ns)
    start_post = min(10, n_frames - 1)
    per_arm_summary: dict[str, Any] = {}
    for label in arm_info:
        t_arr = np.asarray(trp_min_traces[label], dtype=np.float64)
        p_arr = np.asarray(pocket_min_traces[label], dtype=np.float64)
        c_arr = np.asarray(contacts_5A_traces[label], dtype=np.int64)
        per_arm_summary[label] = {
            "occ_trp_le_4_5A_all_pct": round(100.0 * float(np.mean(t_arr <= 4.5)), 2),
            "occ_trp_le_5_0A_all_pct": round(100.0 * float(np.mean(t_arr <= 5.0)), 2),
            "occ_pocket_lt_5_0A_all_pct": round(100.0 * float(np.mean(p_arr < 5.0)), 2),
            "occ_trp_le_4_5A_post_equil_pct": round(100.0 * float(np.mean(t_arr[start_post:] <= 4.5)), 2),
            "trp_min_mean_A": round(float(np.mean(t_arr)), 3),
            "trp_min_sd_A": round(float(np.std(t_arr, ddof=1)), 3),
            "trp_min_min_A": round(float(np.min(t_arr)), 3),
            "trp_min_max_A": round(float(np.max(t_arr)), 3),
            "pocket_min_mean_A": round(float(np.mean(p_arr)), 3),
            "contacts_5A_mean": round(float(np.mean(c_arr)), 2),
        }

    all_labels = list(arm_info.keys())
    all3_trp45 = np.all(np.vstack([np.asarray(trp_min_traces[k]) <= 4.5 for k in all_labels]), axis=0)
    all3_trp50 = np.all(np.vstack([np.asarray(trp_min_traces[k]) <= 5.0 for k in all_labels]), axis=0)
    all3_pkt50 = np.all(np.vstack([np.asarray(pocket_min_traces[k]) < 5.0 for k in all_labels]), axis=0)

    # Exact 0 -> 20 -> 40 ns snapshots
    es_hist_by_ns = {round(float(h["ns"]), 1): h for h in (early_stop_data.get("history") or [])}
    idx_0 = 0
    idx_20 = n_frames // 2
    idx_40 = n_frames - 1

    def _snapshot(idx: int, target_ns: float) -> dict[str, Any]:
        h_es = es_hist_by_ns.get(round(target_ns, 1))
        return {
            "frame_index": idx,
            "approx_ns": round(target_ns, 2),
            "cterm_25res_com_max_A": cterm_com_max_trace[idx],
            "cterm_25res_com_dists_A": cterm_com_pairs_trace[idx],
            "cterm_tip_max_A": cterm_tip_max_trace[idx],
            "full_chain_com_max_A": full_com_max_trace[idx],
            "full_chain_com_dists_A": full_com_pairs_trace[idx],
            "trimer_self_rmsd_A": trimer_rmsd_trace[idx],
            "stalk_self_rmsd_A": stalk_rmsd_trace[idx],
            "per_gal": {
                lbl: {
                    "trp_min_A": round(trp_min_traces[lbl][idx], 3),
                    "d_pocket_min_A": round(pocket_min_traces[lbl][idx], 3),
                    "n_contacts_5A": contacts_5A_traces[lbl][idx],
                }
                for lbl in all_labels
            },
            "early_stop_monitor_at_ns": h_es,
        }

    # Check 20 ns from early_stop history (exact 20.0 ns step=6666668) and 40.0 ns
    snap_0 = _snapshot(idx_0, 0.0)
    snap_20 = _snapshot(idx_20, 20.0)
    snap_40 = _snapshot(idx_40, total_ns)

    audit = {
        "run_id": arm_dir.parent.name,
        "arm": arm_dir.name,
        "traj_pdb": str(traj_pdb),
        "n_frames_traj_pdb": n_frames,
        "ns_elapsed": total_ns,
        "early_stop_recorded_reason": early_stop_data.get("reason"),
        "early_stop_was_false_positive_full_chain": bool(
            str(early_stop_data.get("reason", "")).startswith("trimer_stalk_dissociation:full:")
            and float((early_stop_data.get("metrics") or {}).get("stalk", {}).get("abs_stalk_com_max_A", 99.0)) <= 20.0
        ),
        "gal_occupancy_0_40ns": {
            "all_3_gal_trp_le_4_5A_all_frames_pct": round(100.0 * float(np.mean(all3_trp45)), 2),
            "all_3_gal_trp_le_4_5A_post_equil_pct": round(100.0 * float(np.mean(all3_trp45[start_post:])), 2),
            "all_3_gal_trp_le_5_0A_all_frames_pct": round(100.0 * float(np.mean(all3_trp50)), 2),
            "all_3_gal_pocket_lt_5_0A_all_frames_pct": round(100.0 * float(np.mean(all3_pkt50)), 2),
            "wave15_summary_f_3Gal": (w15_data.get("analysis") or {}).get("f_3Gal"),
            "wave15_summary_f_ge2Gal": (w15_data.get("analysis") or {}).get("f_ge2Gal"),
            "per_gal": per_arm_summary,
        },
        "stalk_0_40ns": {
            "stalk_residues_1based": f"{ca_by_chain['B'][-25][0]}..{ca_by_chain['B'][-1][0]}",
            "cterm_25res_com_max_mean_A": round(float(np.mean(cterm_com_max_trace)), 3),
            "cterm_25res_com_max_peak_A": round(float(np.max(cterm_com_max_trace)), 3),
            "cterm_tip_max_mean_A": round(float(np.mean(cterm_tip_max_trace)), 3),
            "cterm_tip_max_peak_A": round(float(np.max(cterm_tip_max_trace)), 3),
            "stalk_self_rmsd_mean_A": round(float(np.mean(stalk_rmsd_trace)), 3),
            "stalk_self_rmsd_max_A": round(float(np.max(stalk_rmsd_trace)), 3),
            "trimer_self_rmsd_mean_A": round(float(np.mean(trimer_rmsd_trace)), 3),
            "full_chain_com_max_peak_A": round(float(np.max(full_com_max_trace)), 3),
            "progression_0_20_40ns": {
                "0ns": {
                    "cterm_com_max_A": snap_0["cterm_25res_com_max_A"],
                    "cterm_com_dists_A": snap_0["cterm_25res_com_dists_A"],
                    "cterm_tip_max_A": snap_0["cterm_tip_max_A"],
                    "full_com_max_A": snap_0["full_chain_com_max_A"],
                },
                "20ns": {
                    "cterm_com_max_A": (es_hist_by_ns.get(20.0) or {}).get("stalk", {}).get("abs_stalk_com_max_A", snap_20["cterm_25res_com_max_A"]),
                    "cterm_com_dists_A": (es_hist_by_ns.get(20.0) or {}).get("stalk", {}).get("abs_stalk_com_dists_A", snap_20["cterm_25res_com_dists_A"]),
                    "cterm_delta_A": (es_hist_by_ns.get(20.0) or {}).get("stalk", {}).get("deltas_by_region_A", {}).get("cterm"),
                    "cterm_tip_max_A": (es_hist_by_ns.get(20.0) or {}).get("stalk", {}).get("abs_stalk_tip_max_A", snap_20["cterm_tip_max_A"]),
                    "full_delta_A": (es_hist_by_ns.get(20.0) or {}).get("stalk", {}).get("deltas_by_region_A", {}).get("full"),
                },
                "40ns": {
                    "cterm_com_max_A": (early_stop_data.get("metrics") or {}).get("stalk", {}).get("abs_stalk_com_max_A", snap_40["cterm_25res_com_max_A"]),
                    "cterm_com_dists_A": (early_stop_data.get("metrics") or {}).get("stalk", {}).get("abs_stalk_com_dists_A", snap_40["cterm_25res_com_dists_A"]),
                    "cterm_delta_A": (early_stop_data.get("metrics") or {}).get("stalk", {}).get("deltas_by_region_A", {}).get("cterm"),
                    "cterm_tip_max_A": (early_stop_data.get("metrics") or {}).get("stalk", {}).get("abs_stalk_tip_max_A", snap_40["cterm_tip_max_A"]),
                    "full_delta_A": (early_stop_data.get("metrics") or {}).get("stalk", {}).get("deltas_by_region_A", {}).get("full"),
                },
            },
        },
        "snapshots": {
            "frame_0ns": snap_0,
            "frame_20ns_mid": snap_20,
            "frame_40ns_final": snap_40,
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def render_final_frame_pse(
    final_pdb: Path,
    full_bare_cif: Path,
    out_pse: Path,
) -> dict[str, Any]:
    """Render clean PyMOL `.pse` of the 40.0 ns final frame aligned on Sushi 4-5 with intact 994-aa Factor C below."""
    import pymol
    pymol.finish_launching(["pymol", "-cq"])
    from pymol import cmd

    with tempfile.TemporaryDirectory(prefix="bb08_final_pse_") as td:
        dry_pdb = Path(td) / "final_dry.pdb"
        with final_pdb.open("r", encoding="utf-8", errors="replace") as fin, dry_pdb.open("w", encoding="utf-8") as fout:
            for ln in fin:
                if ln.startswith(("ATOM", "HETATM")):
                    resn = ln[17:20].strip().upper()
                    if resn in SOLVENT_AND_ION_RESNS:
                        continue
                    fout.write(ln)
                elif ln.startswith(("TER", "CRYST1")):
                    fout.write(ln)
            fout.write("END\n")

        cmd.reinitialize()
        cmd.bg_color("white")
        cmd.set("antialias", 1)
        cmd.set("depth_cue", 0)
        cmd.set("cartoon_fancy_helices", 1)
        cmd.set("cartoon_smooth_loops", 1)
        cmd.set("stick_radius", 0.18)
        cmd.set("static_singletons", 1)
        cmd.set("label_size", 14)
        cmd.set("label_color", "black")
        cmd.set("label_outline_color", "white")
        cmd.set("label_bg_color", "white")
        cmd.set("label_bg_transparency", 0.20)
        cmd.set("float_labels", 1)

        cmd.load(str(full_bare_cif), "factorC_full994_below")
        cmd.alter("factorC_full994_below and chain A", "resi=str(int(resi)+25)")
        cmd.sort("factorC_full994_below")

        cmd.load(str(dry_pdb), "_final_raw")
        cmd.alter("_final_raw and chain A", "resi=str(int(resi)+573)")
        cmd.sort("_final_raw")
        cmd.dss("_final_raw")

        cmd.align(
            "factorC_full994_below and chain A and resi 574-751 and name CA",
            "_final_raw and chain A and resi 574-751 and name CA",
        )

        cmd.create(
            "factorC_sushi45_N624_glycan",
            "_final_raw and (chain A or chain E+F+G+H+I+J+K+L+M+N+O+P)",
        )
        cmd.create("binder_trimer", "_final_raw and chain B+C+D")
        cmd.delete("_final_raw")

        for c1, a1, c2, a2 in A3G3F_LINKS:
            r2 = " and resi 624" if c2 == "A" else ""
            try:
                cmd.bond(
                    f"factorC_sushi45_N624_glycan and chain {c1} and name {a1}",
                    f"factorC_sushi45_N624_glycan and chain {c2}{r2} and name {a2}",
                )
            except Exception:
                pass

        cmd.hide("everything")
        cmd.show("cartoon", "factorC_full994_below")
        cmd.color("grey88", "factorC_full994_below")
        cmd.color("slate", "factorC_full994_below and resi 435-573")
        cmd.color("palegreen", "factorC_full994_below and resi 574-645")
        cmd.color("lightblue", "factorC_full994_below and resi 646-751")
        cmd.set("cartoon_transparency", 0.65, "factorC_full994_below")

        cmd.show("cartoon", "factorC_sushi45_N624_glycan and chain A")
        cmd.color("slate", "factorC_sushi45_N624_glycan and chain A")
        cmd.show("sticks", "factorC_sushi45_N624_glycan and chain A and resi 624 and not hydrogens")
        cmd.color("tv_orange", "factorC_sushi45_N624_glycan and chain A and resi 624 and elem C")
        cmd.util.cnc("factorC_sushi45_N624_glycan and chain A and resi 624")
        cmd.label("factorC_sushi45_N624_glycan and chain A and resi 624 and name CA", '"N624"')

        gly_sel = "factorC_sushi45_N624_glycan and chain E+F+G+H+I+J+K+L+M+N+O+P"
        cmd.show("sticks", f"{gly_sel} and not hydrogens")
        cmd.util.cnc(gly_sel)
        cmd.color("cyan", "factorC_sushi45_N624_glycan and chain E+F+K+L+M and elem C")
        cmd.color("palegreen", "factorC_sushi45_N624_glycan and chain H+I+J and elem C")
        cmd.color("tv_red", "factorC_sushi45_N624_glycan and chain G and elem C")
        cmd.color("gold", "factorC_sushi45_N624_glycan and chain N+O+P and elem C")
        cmd.set("stick_radius", 0.22, "factorC_sushi45_N624_glycan and chain N+O+P")
        cmd.label("factorC_sushi45_N624_glycan and chain N and name C4", '"Gal-1"')
        cmd.label("factorC_sushi45_N624_glycan and chain O and name C4", '"Gal-2"')
        cmd.label("factorC_sushi45_N624_glycan and chain P and name C4", '"Gal-3"')

        cmd.show("cartoon", "binder_trimer")
        cmd.color("teal", "binder_trimer and chain B")
        cmd.color("marine", "binder_trimer and chain C")
        cmd.color("purple", "binder_trimer and chain D")

        cmd.select(
            "_iface_aromatics",
            "byres ((binder_trimer and resn TRP+TYR) within 5.5 of (factorC_sushi45_N624_glycan and chain N+O+P))",
        )
        if cmd.count_atoms("_iface_aromatics") > 0:
            cmd.show("sticks", "_iface_aromatics and not hydrogens")
            cmd.color("hotpink", "_iface_aromatics and elem C")
            cmd.util.cnc("_iface_aromatics")
        cmd.delete("_iface_aromatics")

        for obj in ("factorC_full994_below", "factorC_sushi45_N624_glycan", "binder_trimer"):
            cmd.enable(obj)

        cmd.zoom("binder_trimer or factorC_sushi45_N624_glycan", 6.0)
        cmd.turn("y", -20)
        cmd.turn("x", 15)
        cmd.deselect()

        out_pse.parent.mkdir(parents=True, exist_ok=True)
        cmd.save(str(out_pse))

    # Reload verification
    cmd.reinitialize()
    cmd.load(str(out_pse))
    enabled = set(cmd.get_names("objects", enabled_only=1))
    sugars_enabled = int(cmd.count_atoms(f"enabled and resn {SUGAR_RESN_SEL}"))
    fc_ca = int(cmd.count_atoms("factorC_full994_below and name CA"))
    n_his = 0
    for obj in cmd.get_object_list():
        for ch in cmd.get_chains(obj):
            fa = cmd.get_fastastr(f"{obj} and chain {ch}")
            seq = "".join(fa.splitlines()[1:]) if fa else ""
            if "HHHH" in seq:
                n_his += 1
    if sugars_enabled <= 0 or fc_ca != 994 or n_his != 0:
        raise RuntimeError(f"PyMOL verify failed: sugars={sugars_enabled}, fc_ca={fc_ca}, his={n_his}")
    return {
        "pse_path": str(out_pse),
        "size_mb": round(out_pse.stat().st_size / (1024.0 * 1024.0), 2),
        "enabled_objects": sorted(enabled),
        "sugars_enabled": sugars_enabled,
        "fc_ca": fc_ca,
        "his": n_his,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm-dir", type=Path, required=True)
    ap.add_argument("--full-bare-cif", type=Path, required=True)
    ap.add_argument("--out-audit-json", type=Path, required=True)
    ap.add_argument("--out-pse", type=Path, default=None)
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--render-only", action="store_true")
    args = ap.parse_args()

    out: dict[str, Any] = {}
    if not args.render_only:
        out["audit"] = analyze_trajectory_0_40ns(args.arm_dir, args.out_audit_json)
    if not args.audit_only and args.out_pse is not None:
        out["pse"] = render_final_frame_pse(args.arm_dir / "pos_n624_a3g3f_final.pdb", args.full_bare_cif, args.out_pse)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
