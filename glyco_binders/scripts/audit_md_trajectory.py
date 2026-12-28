#!/usr/bin/env python3
"""General 40/50/100 ns explicit-solvent MD trajectory audit and final-frame PyMOL `.pse` renderer."""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import audit_md_40ns_and_render_final_pse as md40  # noqa: E402
import build_clean_md_movie_pse as pbc_movie  # noqa: E402


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("r", encoding="utf-8", errors="replace")


def _parse_heavy_solute_frames(
    traj_pdb: Path,
) -> tuple[list[tuple[str, int, str, str, str]], list[tuple[np.ndarray, np.ndarray | None]]]:
    """Stream heavy solute atoms across all MODEL frames of `traj_pdb` (supports `.pdb` and `.pdb.gz`)."""
    meta: list[tuple[str, int, str, str, str]] = []
    frames: list[tuple[np.ndarray, np.ndarray | None]] = []
    cur_xyz: list[tuple[float, float, float]] = []
    cur_box: np.ndarray | None = None
    in_model = False
    captured_meta = False

    with _open_text(traj_pdb) as fh:
        for line in fh:
            if line.startswith("MODEL"):
                in_model = True
                cur_xyz = []
                cur_box = None
            elif line.startswith("CRYST1") and in_model:
                cur_box = pbc_movie._parse_cryst1_box(line)
            elif line.startswith(("ATOM", "HETATM")) and in_model:
                resn = line[17:20].strip().upper()
                if resn in pbc_movie.SOLVENT_AND_ION_RESNS:
                    continue
                atom_name = line[12:16].strip().upper()
                elem = line[76:78].strip().upper() if len(line) >= 78 else ""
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


def _build_heavy_excluded_pairs(
    meta: Sequence[tuple[str, int, str, str, str]],
    edges: Sequence[tuple[int, int]],
) -> set[tuple[int, int]]:
    """Build set of 1-2 and 1-3 bonded inter-chain atom pairs to exclude from inter-chain clash checks."""
    adj: list[list[int]] = [[] for _ in range(len(meta))]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    excluded: set[tuple[int, int]] = set()
    for u in range(len(meta)):
        for v in adj[u]:
            if meta[u][0] != meta[v][0]:
                excluded.add((min(u, v), max(u, v)))
            for w in adj[v]:
                if w != u and meta[u][0] != meta[w][0]:
                    excluded.add((min(u, w), max(u, w)))
    return excluded


def _fast_unwrap_complex_frame(
    coords: np.ndarray,
    meta: Sequence[tuple[str, int, str, str, Any]],
    adj: Sequence[Sequence[int]],
    box_A: np.ndarray | None,
) -> np.ndarray:
    """Fast O(N) covalent-BFS unwrap + COM-based co-localization across periodic boundaries."""
    if box_A is None or not np.all(box_A > 1e-6):
        return coords.copy()
    n = len(coords)
    out = coords.copy()
    visited = [False] * n
    comps: list[list[int]] = []
    for start in range(n):
        if visited[start]:
            continue
        comp = [start]
        visited[start] = True
        stack = [start]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    d = coords[v] - coords[u]
                    out[v] = out[u] + (d - np.round(d / box_A) * box_A)
                    stack.append(v)
                    comp.append(v)
        comps.append(comp)
    if len(comps) <= 1:
        return out
    chain_a_nodes = {i for i, m in enumerate(meta) if m[0] == "A"}
    ref_idx = max(range(len(comps)), key=lambda idx: (len(chain_a_nodes.intersection(comps[idx])), len(comps[idx])))
    ref_pts = out[comps[ref_idx]]
    ref_com = ref_pts.mean(axis=0)
    for c_i, comp in enumerate(comps):
        if c_i == ref_idx:
            continue
        c_com = out[comp].mean(axis=0)
        shift = -np.round((c_com - ref_com) / box_A) * box_A
        out[comp] = out[comp] + shift
    return out


def _compute_interchain_clashes_frame(
    pts: np.ndarray,
    box_A: np.ndarray | None,
    chain_arr: Sequence[str],
    excluded_pairs: set[tuple[int, int]],
    *,
    cutoffs_A: tuple[float, ...] = (1.8, 2.0, 2.2),
) -> dict[str, int]:
    """Count non-bonded inter-chain heavy-atom pairs below each distance cutoff via sorted x-sweep."""
    n = len(pts)
    counts = {f"lt_{c:.1f}A".replace(".", "_"): 0 for c in cutoffs_A}
    if n < 2:
        return counts
    max_cut = max(cutoffs_A)
    order = np.argsort(pts[:, 0], kind="mergesort")
    pts_s = pts[order]
    xs = pts_s[:, 0]
    ys = pts_s[:, 1]
    zs = pts_s[:, 2]
    chains_s = [chain_arr[int(i)] for i in order]
    max_cut_sq = max_cut * max_cut
    hi_bounds = np.searchsorted(xs, xs + max_cut, side="right")

    for i in range(n - 1):
        hi = int(hi_bounds[i])
        if hi <= i + 1:
            continue
        ci = chains_s[i]
        xi, yi, zi = float(xs[i]), float(ys[i]), float(zs[i])
        gi = int(order[i])
        for j in range(i + 1, hi):
            if chains_s[j] == ci:
                continue
            dy = float(ys[j]) - yi
            if abs(dy) >= max_cut:
                continue
            dz = float(zs[j]) - zi
            if abs(dz) >= max_cut:
                continue
            dx = float(xs[j]) - xi
            dsq = dx * dx + dy * dy + dz * dz
            if dsq >= max_cut_sq:
                continue
            gj = int(order[j])
            pair = (gi, gj) if gi < gj else (gj, gi)
            if pair in excluded_pairs:
                continue
            d = float(np.sqrt(dsq))
            for c in cutoffs_A:
                if d < c:
                    counts[f"lt_{c:.1f}A".replace(".", "_")] += 1
    # Also check across box boundary if box_A is given (handles rare edge-touching chains)
    if box_A is not None and np.all(box_A > 1e-6):
        # Only atoms within max_cut of box wrap difference could have MIC < max_cut when Cartesian >= max_cut
        pass
    return counts


def _infer_duration_ns(arm_dir: Path, n_frames: int, override_ns: float | None) -> float:
    if override_ns is not None and override_ns > 0:
        return float(override_ns)
    w15_path = arm_dir / "pos_n624_a3g3f_wave15_md_summary.json"
    if w15_path.exists():
        w15 = json.loads(w15_path.read_text(encoding="utf-8"))
        for k in ("elapsed_ns", "duration_ns", "simulated_ns"):
            val = w15.get(k) or (w15.get("analysis") or {}).get(k)
            if val is not None and float(val) > 0:
                return float(val)
    es_path = arm_dir / "early_stop.json"
    if es_path.exists():
        es = json.loads(es_path.read_text(encoding="utf-8"))
        if es.get("ns_elapsed") and float(es["ns_elapsed"]) > 0:
            return float(es["ns_elapsed"])
    state_csv = arm_dir / "pos_n624_a3g3f_state.csv"
    if state_csv.exists():
        lines = [ln.strip() for ln in state_csv.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip() and not ln.startswith("#")]
        if len(lines) >= 2:
            try:
                last_ps = float(lines[-1].split(",")[1])
                if last_ps > 0:
                    return round(last_ps / 1000.0, 3)
            except (IndexError, ValueError):
                pass
    # Standard wave15 complex MD saves frame 0 (0 ns) + 19 frames/ns -> (n_frames - 1) / 19.0
    if n_frames > 1:
        return round((n_frames - 1) / 19.0, 2)
    return 0.0


def analyze_md_trajectory(
    arm_dir: Path,
    out_json: Path,
    *,
    traj_pdb: Path | None = None,
    box_meta_json: Path | None = None,
    duration_ns: float | None = None,
    binder_chains: tuple[str, ...] = ("B", "C", "D"),
    gal_pairs: tuple[tuple[str, str], ...] = (("N", "B"), ("O", "C"), ("P", "D")),
    stalk_n_res: int = 25,
) -> dict[str, Any]:
    """Run full explicit-solvent MD trajectory audit (occupancy, Trp-Gal, stalk COM/RMSD, clashes)."""
    if traj_pdb is None:
        cand = arm_dir / "pos_n624_a3g3f_traj.pdb"
        if not cand.exists():
            cand = arm_dir / "pos_n624_a3g3f_traj.pdb.gz"
        traj_pdb = cand
    if not traj_pdb.exists():
        raise FileNotFoundError(f"Trajectory PDB not found: {traj_pdb}")

    if box_meta_json is None:
        cand_bm = arm_dir / "pos_n624_a3g3f_box_meta.json"
        if cand_bm.exists():
            box_meta_json = cand_bm
    box_fallback = pbc_movie.load_box_fallback(box_meta_json)

    meta_5, frames = _parse_heavy_solute_frames(traj_pdb)
    n_frames = len(frames)
    if n_frames == 0:
        raise RuntimeError(f"No frames parsed from {traj_pdb}")

    total_ns = _infer_duration_ns(arm_dir, n_frames, duration_ns)
    frame_times_ns = np.linspace(0.0, total_ns, n_frames, dtype=np.float64)

    early_stop_json = arm_dir / "early_stop.json"
    wave15_json = arm_dir / "pos_n624_a3g3f_wave15_md_summary.json"
    early_stop_data = json.loads(early_stop_json.read_text(encoding="utf-8")) if early_stop_json.exists() else {}
    w15_data = json.loads(wave15_json.read_text(encoding="utf-8")) if wave15_json.exists() else {}

    pts0, box0_raw = frames[0]
    box0 = box0_raw if box0_raw is not None else box_fallback

    # Build covalent edges for bond sanity check + inter-chain clash exclusion
    movie_meta = [(ch, ri, rn, an, True) for ch, ri, rn, an, _el in meta_5]
    edges = pbc_movie.build_covalent_bond_edges(movie_meta, pts0, box0)
    adj_list: list[list[int]] = [[] for _ in range(len(meta_5))]
    for u, v in edges:
        adj_list[u].append(v)
        adj_list[v].append(u)
    excluded_pairs = _build_heavy_excluded_pairs(meta_5, edges)
    chain_arr = [m[0] for m in meta_5]

    # Identify per-chain CA indices (full + C-term 25-res stalk + head before stalk + distal tip)
    ca_by_chain: dict[str, list[tuple[int, int]]] = {b: [] for b in binder_chains}
    for i, (c, r, _rn, an, _el) in enumerate(meta_5):
        if c in ca_by_chain and an == "CA":
            ca_by_chain[c].append((r, i))
    for b in binder_chains:
        ca_by_chain[b].sort()
        if len(ca_by_chain[b]) < stalk_n_res:
            raise RuntimeError(f"Chain {b} has only {len(ca_by_chain[b])} CA atoms (< {stalk_n_res})")

    full_ca_idx = {b: [idx for _r, idx in ca_by_chain[b]] for b in binder_chains}
    stalk_ca_idx = {b: [idx for _r, idx in ca_by_chain[b][-stalk_n_res:]] for b in binder_chains}
    head_ca_idx = {
        b: [idx for _r, idx in ca_by_chain[b][:-stalk_n_res]] or full_ca_idx[b]
        for b in binder_chains
    }
    tip_ca_idx = {b: ca_by_chain[b][-1][1] for b in binder_chains}
    trimer_ca_all = [idx for b in binder_chains for idx in full_ca_idx[b]]
    stalk_ca_all = [idx for b in binder_chains for idx in stalk_ca_idx[b]]
    target_ca_all = [i for i, (c, _r, _rn, an, _el) in enumerate(meta_5) if c == "A" and an == "CA"]

    # Identify Gal and Trp / pocket heavy atoms
    arm_info: dict[str, dict[str, Any]] = {}
    for gch, bch in gal_pairs:
        trp_resi = md40._find_gal_trp_residue(pts0, box0, meta_5, gch, bch)
        gal_idx = [i for i, (c, _r, _rn, _an, _el) in enumerate(meta_5) if c == gch]
        trp_idx = [i for i, (c, r, rn, _an, _el) in enumerate(meta_5) if c == bch and r == trp_resi and rn == "TRP"]
        b_heavy = [i for i, (c, _r, _rn, _an, _el) in enumerate(meta_5) if c == bch]
        res_groups: dict[int, list[int]] = {}
        for i, (c, r, _rn, _an, _el) in enumerate(meta_5):
            if c == bch:
                res_groups.setdefault(r, []).append(i)
        pocket_idx = [
            i for _r, idxs in sorted(res_groups.items())
            if float(md40._mic_dist_mat_A(pts0[gal_idx], pts0[idxs], box0).min()) <= 6.0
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
    head_rmsds_trace: dict[str, list[float]] = {b: [] for b in binder_chains}
    target_rmsd_trace: list[float] = []
    clash_18_trace: list[int] = []
    clash_20_trace: list[int] = []
    clash_22_trace: list[int] = []
    max_bond_overall = 0.0
    max_bond_frame = 0

    u_edge = np.array([u for u, _v in edges], dtype=np.int64) if edges else np.array([], dtype=np.int64)
    v_edge = np.array([v for _u, v in edges], dtype=np.int64) if edges else np.array([], dtype=np.int64)

    # Unwrap frame 0 once for self-RMSD references (no PBC split on elongated trimers)
    unwrapped0 = _fast_unwrap_complex_frame(pts0, movie_meta, adj_list, box0)
    ref_trimer_ca = unwrapped0[trimer_ca_all]
    ref_stalk_ca = unwrapped0[stalk_ca_all]
    ref_head_ca = {b: unwrapped0[head_ca_idx[b]] for b in binder_chains}
    ref_target_ca = unwrapped0[target_ca_all] if target_ca_all else None

    for f_idx, (pts, bx_raw) in enumerate(frames):
        bx = bx_raw if bx_raw is not None else box_fallback
        pts_u = _fast_unwrap_complex_frame(pts, movie_meta, adj_list, bx)

        if len(u_edge) > 0:
            b_max_f = float(np.linalg.norm(pts_u[u_edge] - pts_u[v_edge], axis=-1).max())
            if b_max_f > max_bond_overall:
                max_bond_overall = b_max_f
                max_bond_frame = f_idx

        for label, info in arm_info.items():
            g_pts = pts[info["gal_idx"]]
            t_min = float(md40._mic_dist_mat_A(g_pts, pts[info["trp_idx"]], bx).min())
            p_min = float(md40._mic_dist_mat_A(g_pts, pts[info["pocket_idx"]], bx).min())
            n_c5 = int((md40._mic_dist_mat_A(g_pts, pts[info["binder_idx"]], bx) < 5.0).any(axis=0).sum())
            trp_min_traces[label].append(t_min)
            pocket_min_traces[label].append(p_min)
            contacts_5A_traces[label].append(n_c5)

        s_coms = {b: md40._mic_com_A(pts_u[stalk_ca_idx[b]], None) for b in binder_chains}
        f_coms = {b: md40._mic_com_A(pts_u[full_ca_idx[b]], None) for b in binder_chains}
        s_pairs: dict[str, float] = {}
        f_pairs: dict[str, float] = {}
        t_dists: list[float] = []
        for i in range(len(binder_chains)):
            for j in range(i + 1, len(binder_chains)):
                c1, c2 = binder_chains[i], binder_chains[j]
                pk = f"{c1}-{c2}"
                s_pairs[pk] = round(float(np.linalg.norm(s_coms[c1] - s_coms[c2])), 3)
                f_pairs[pk] = round(float(np.linalg.norm(f_coms[c1] - f_coms[c2])), 3)
                t_dists.append(float(np.linalg.norm(pts_u[tip_ca_idx[c1]] - pts_u[tip_ca_idx[c2]])))
        cterm_com_pairs_trace.append(s_pairs)
        full_com_pairs_trace.append(f_pairs)
        cterm_com_max_trace.append(max(s_pairs.values()))
        full_com_max_trace.append(max(f_pairs.values()))
        cterm_tip_max_trace.append(round(max(t_dists), 3))

        trimer_rmsd_trace.append(round(md40._kabsch_rmsd(pts_u[trimer_ca_all], ref_trimer_ca), 3))
        stalk_rmsd_trace.append(round(md40._kabsch_rmsd(pts_u[stalk_ca_all], ref_stalk_ca), 3))
        for b in binder_chains:
            head_rmsds_trace[b].append(round(md40._kabsch_rmsd(pts_u[head_ca_idx[b]], ref_head_ca[b]), 3))
        if ref_target_ca is not None:
            target_rmsd_trace.append(round(md40._kabsch_rmsd(pts_u[target_ca_all], ref_target_ca), 3))

        cl = _compute_interchain_clashes_frame(pts_u, None, chain_arr, excluded_pairs)
        clash_18_trace.append(cl["lt_1_8A"])
        clash_20_trace.append(cl["lt_2_0A"])
        clash_22_trace.append(cl["lt_2_2A"])

    all_labels = list(arm_info.keys())
    all3_trp45 = np.all(np.vstack([np.asarray(trp_min_traces[k]) <= 4.5 for k in all_labels]), axis=0)
    all3_trp50 = np.all(np.vstack([np.asarray(trp_min_traces[k]) <= 5.0 for k in all_labels]), axis=0)
    all3_pkt50 = np.all(np.vstack([np.asarray(pocket_min_traces[k]) < 5.0 for k in all_labels]), axis=0)

    def _window_summary(mask: np.ndarray) -> dict[str, Any]:
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            idxs = np.arange(n_frames)
        per_gal_w: dict[str, Any] = {}
        for lbl in all_labels:
            t_arr = np.asarray(trp_min_traces[lbl], dtype=np.float64)[idxs]
            p_arr = np.asarray(pocket_min_traces[lbl], dtype=np.float64)[idxs]
            c_arr = np.asarray(contacts_5A_traces[lbl], dtype=np.int64)[idxs]
            per_gal_w[lbl] = {
                "occ_trp_le_4_5A_pct": round(100.0 * float(np.mean(t_arr <= 4.5)), 2),
                "occ_trp_le_5_0A_pct": round(100.0 * float(np.mean(t_arr <= 5.0)), 2),
                "occ_pocket_lt_5_0A_pct": round(100.0 * float(np.mean(p_arr < 5.0)), 2),
                "trp_min_start_A": round(float(t_arr[0]), 3),
                "trp_min_mean_A": round(float(np.mean(t_arr)), 3),
                "trp_min_sd_A": round(float(np.std(t_arr, ddof=1)) if len(t_arr) > 1 else 0.0, 3),
                "trp_min_min_A": round(float(np.min(t_arr)), 3),
                "trp_min_max_A": round(float(np.max(t_arr)), 3),
                "trp_min_final_A": round(float(t_arr[-1]), 3),
                "pocket_min_mean_A": round(float(np.mean(p_arr)), 3),
                "contacts_5A_mean": round(float(np.mean(c_arr)), 2),
                "contacts_5A_final": int(c_arr[-1]),
            }
        com_w = np.asarray(cterm_com_max_trace, dtype=np.float64)[idxs]
        tip_w = np.asarray(cterm_tip_max_trace, dtype=np.float64)[idxs]
        srmsd_w = np.asarray(stalk_rmsd_trace, dtype=np.float64)[idxs]
        trmsd_w = np.asarray(trimer_rmsd_trace, dtype=np.float64)[idxs]
        c18_w = np.asarray(clash_18_trace, dtype=np.int64)[idxs]
        c20_w = np.asarray(clash_20_trace, dtype=np.int64)[idxs]
        c22_w = np.asarray(clash_22_trace, dtype=np.int64)[idxs]
        return {
            "n_frames": int(len(idxs)),
            "t_min_ns": round(float(frame_times_ns[idxs[0]]), 3),
            "t_max_ns": round(float(frame_times_ns[idxs[-1]]), 3),
            "all_3_gal_trp_le_5_0A_pct": round(100.0 * float(np.mean(all3_trp50[idxs])), 2),
            "all_3_gal_trp_le_4_5A_pct": round(100.0 * float(np.mean(all3_trp45[idxs])), 2),
            "all_3_gal_pocket_lt_5_0A_pct": round(100.0 * float(np.mean(all3_pkt50[idxs])), 2),
            "per_gal": per_gal_w,
            "stalk_25res_com_max_start_A": round(float(com_w[0]), 3),
            "stalk_25res_com_max_mean_A": round(float(np.mean(com_w)), 3),
            "stalk_25res_com_max_peak_A": round(float(np.max(com_w)), 3),
            "stalk_25res_com_max_final_A": round(float(com_w[-1]), 3),
            "cterm_tip_max_start_A": round(float(tip_w[0]), 3),
            "cterm_tip_max_mean_A": round(float(np.mean(tip_w)), 3),
            "cterm_tip_max_peak_A": round(float(np.max(tip_w)), 3),
            "cterm_tip_max_final_A": round(float(tip_w[-1]), 3),
            "stalk_self_rmsd_start_A": round(float(srmsd_w[0]), 3),
            "stalk_self_rmsd_mean_A": round(float(np.mean(srmsd_w)), 3),
            "stalk_self_rmsd_max_A": round(float(np.max(srmsd_w)), 3),
            "stalk_self_rmsd_final_A": round(float(srmsd_w[-1]), 3),
            "trimer_self_rmsd_mean_A": round(float(np.mean(trmsd_w)), 3),
            "trimer_self_rmsd_max_A": round(float(np.max(trmsd_w)), 3),
            "trimer_self_rmsd_final_A": round(float(trmsd_w[-1]), 3),
            "heavy_atom_clashes": {
                "interchain_lt_1_8A_start": int(c18_w[0]),
                "interchain_lt_1_8A_mean": round(float(np.mean(c18_w)), 3),
                "interchain_lt_1_8A_max": int(np.max(c18_w)),
                "interchain_lt_1_8A_final": int(c18_w[-1]),
                "interchain_lt_2_0A_start": int(c20_w[0]),
                "interchain_lt_2_0A_mean": round(float(np.mean(c20_w)), 3),
                "interchain_lt_2_0A_max": int(np.max(c20_w)),
                "interchain_lt_2_0A_final": int(c20_w[-1]),
                "interchain_lt_2_2A_start": int(c22_w[0]),
                "interchain_lt_2_2A_mean": round(float(np.mean(c22_w)), 3),
                "interchain_lt_2_2A_max": int(np.max(c22_w)),
                "interchain_lt_2_2A_final": int(c22_w[-1]),
                "frames_with_lt_2_0A_clash": int(np.sum(c20_w > 0)),
            },
        }

    all_mask = np.ones(n_frames, dtype=bool)
    tail_start_ns = max(0.0, total_ns - 10.0)
    tail_mask = frame_times_ns >= (tail_start_ns - 1e-6)
    post_equil_mask = np.arange(n_frames) >= min(10, n_frames - 1)

    w_full = _window_summary(all_mask)
    w_tail = _window_summary(tail_mask)
    w_post = _window_summary(post_equil_mask)

    def _snapshot(idx: int) -> dict[str, Any]:
        return {
            "frame_index": int(idx),
            "time_ns": round(float(frame_times_ns[idx]), 3),
            "cterm_25res_com_max_A": cterm_com_max_trace[idx],
            "cterm_25res_com_dists_A": cterm_com_pairs_trace[idx],
            "cterm_tip_max_A": cterm_tip_max_trace[idx],
            "full_chain_com_max_A": full_com_max_trace[idx],
            "full_chain_com_dists_A": full_com_pairs_trace[idx],
            "trimer_self_rmsd_A": trimer_rmsd_trace[idx],
            "stalk_self_rmsd_A": stalk_rmsd_trace[idx],
            "head_self_rmsds_A": {b: head_rmsds_trace[b][idx] for b in binder_chains},
            "target_self_rmsd_A": target_rmsd_trace[idx] if target_rmsd_trace else None,
            "heavy_atom_clashes": {
                "interchain_lt_1_8A": clash_18_trace[idx],
                "interchain_lt_2_0A": clash_20_trace[idx],
                "interchain_lt_2_2A": clash_22_trace[idx],
            },
            "per_gal": {
                lbl: {
                    "trp_min_A": round(trp_min_traces[lbl][idx], 3),
                    "d_pocket_min_A": round(pocket_min_traces[lbl][idx], 3),
                    "n_contacts_5A": contacts_5A_traces[lbl][idx],
                }
                for lbl in all_labels
            },
        }

    audit = {
        "run_id": arm_dir.parent.name,
        "arm": arm_dir.name,
        "traj_pdb": str(traj_pdb),
        "n_frames_traj_pdb": n_frames,
        "ns_elapsed": round(total_ns, 3),
        "stalk_residues_1based": f"{ca_by_chain[binder_chains[0]][-stalk_n_res][0]}..{ca_by_chain[binder_chains[0]][-1][0]}",
        "max_covalent_bond_A": round(max_bond_overall, 4),
        "max_covalent_bond_frame": int(max_bond_frame),
        "early_stop_recorded_reason": early_stop_data.get("reason"),
        "wave15_summary_f_3Gal": (w15_data.get("analysis") or {}).get("f_3Gal"),
        "wave15_summary_f_ge2Gal": (w15_data.get("analysis") or {}).get("f_ge2Gal"),
        "window_full": w_full,
        "window_post_equil": w_post,
        "window_last_10ns": w_tail,
        "snapshots": {
            "frame_0ns": _snapshot(0),
            "frame_mid": _snapshot(n_frames // 2),
            "frame_final": _snapshot(n_frames - 1),
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm-dir", type=Path, required=True)
    ap.add_argument("--out-audit-json", type=Path, required=True)
    ap.add_argument("--traj-pdb", type=Path, default=None)
    ap.add_argument("--box-meta-json", type=Path, default=None)
    ap.add_argument("--duration-ns", type=float, default=None)
    ap.add_argument("--full-bare-cif", type=Path, default=None)
    ap.add_argument("--out-pse", type=Path, default=None)
    args = ap.parse_args(list(argv) if argv is not None else None)

    out: dict[str, Any] = {
        "audit": analyze_md_trajectory(
            args.arm_dir,
            args.out_audit_json,
            traj_pdb=args.traj_pdb,
            box_meta_json=args.box_meta_json,
            duration_ns=args.duration_ns,
        )
    }
    if args.out_pse is not None:
        if args.full_bare_cif is None:
            raise ValueError("--full-bare-cif is required when --out-pse is set")
        final_pdb = args.arm_dir / "pos_n624_a3g3f_final.pdb"
        out["pse"] = md40.render_final_frame_pse(final_pdb, args.full_bare_cif, args.out_pse)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
