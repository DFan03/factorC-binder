#!/usr/bin/env python3
"""Unwrap PBC, align multi-frame MD trajectories, verify <2.5 A bonds, and render clean PyMOL movie `.pse`s."""
from __future__ import annotations

import argparse
import gzip
import json
from collections import deque
from pathlib import Path
from typing import Any, Sequence

import numpy as np

SOLVENT_AND_ION_RESNS: frozenset[str] = frozenset({
    "HOH", "WAT", "TIP3", "TIP3P", "OPC", "SOL",
    "NA", "CL", "K", "NA+", "CL-", "K+", "MG", "ZN", "SOD", "CLA",
})

GAL_RESNAMES: frozenset[str] = frozenset({"GAL", "GLA", "0LB", "4LB"})
GAL_CHAINS: frozenset[str] = frozenset({"N", "O", "P"})


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("r", encoding="utf-8", errors="replace")


def _parse_cryst1_box(line: str) -> np.ndarray | None:
    try:
        vals = np.array(
            [float(line[6:15]), float(line[15:24]), float(line[24:33])],
            dtype=np.float64,
        )
        if np.all(vals > 1e-6):
            return vals
    except ValueError:
        pass
    return None


def load_box_fallback(box_meta_json: Path | None) -> np.ndarray | None:
    """Load orthorhombic box vectors (Angstrom) from `*_box_meta.json` if available."""
    if box_meta_json is None or not box_meta_json.exists():
        return None
    data = json.loads(box_meta_json.read_text(encoding="utf-8"))
    pca = data.get("pca_meta") or {}
    if "box_A" in pca and len(pca["box_A"]) == 3:
        vals = np.asarray(pca["box_A"], dtype=np.float64)
        if np.all(vals > 1e-6):
            return vals
    topo = data.get("topo_meta") or {}
    if "box_nm" in topo and len(topo["box_nm"]) == 3:
        vals = np.asarray(topo["box_nm"], dtype=np.float64) * 10.0
        if np.all(vals > 1e-6):
            return vals
    return None


def _mic_diff(a: np.ndarray, b: np.ndarray, box_A: np.ndarray | None) -> np.ndarray:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if box_A is not None and np.all(box_A > 1e-6):
        d = d - np.round(d / box_A) * box_A
    return d


def _kabsch_align_coords(mob: np.ndarray, mob_fit: np.ndarray, tgt_fit: np.ndarray) -> np.ndarray:
    """Rigid-body align `mob` by fitting `mob_fit` onto `tgt_fit`."""
    mc = mob_fit.mean(axis=0)
    tc = tgt_fit.mean(axis=0)
    cov = (mob_fit - mc).T @ (tgt_fit - tc)
    u, _, vt = np.linalg.svd(cov)
    d = float(np.sign(np.linalg.det(u @ vt))) or 1.0
    rot = u @ np.diag([1.0, 1.0, d]) @ vt
    return (mob - mc) @ rot + tc


def _parse_atom_meta(lines: Sequence[str]) -> list[tuple[str, int, str, str, bool]]:
    """Return `(chain, resseq, resname, atom_name, is_heavy)` for non-TER ATOM/HETATM lines."""
    meta: list[tuple[str, int, str, str, bool]] = []
    for ln in lines:
        if not ln.startswith(("ATOM", "HETATM")):
            continue
        ch = ln[21]
        ri = int(ln[22:26].strip())
        rn = ln[17:20].strip().upper()
        an = ln[12:16].strip().upper()
        el = ln[76:78].strip().upper() if len(ln) >= 78 else ""
        if not el:
            el = an[:1]
        is_heavy = not (el == "H" or an.startswith("H"))
        meta.append((ch, ri, rn, an, is_heavy))
    return meta


def _extract_xyz(atom_lines: Sequence[str]) -> np.ndarray:
    return np.array(
        [[float(ln[30:38]), float(ln[38:46]), float(ln[46:54])] for ln in atom_lines],
        dtype=np.float64,
    )


def build_covalent_bond_edges(
    meta: Sequence[tuple[str, int, str, str, bool]],
    coords0: np.ndarray,
    box0: np.ndarray | None,
) -> list[tuple[int, int]]:
    """Build covalent bond edge list from Frame 0 using minimum-image geometry + topology."""
    n = len(meta)
    if n == 0:
        return []

    edges: set[tuple[int, int]] = set()
    by_res: dict[tuple[str, int, str], dict[str, int]] = {}
    res_atoms: dict[tuple[str, int, str], list[int]] = {}
    for idx, (ch, ri, rn, an, _is_heavy) in enumerate(meta):
        key = (ch, ri, rn)
        by_res.setdefault(key, {})[an] = idx
        res_atoms.setdefault(key, []).append(idx)

    # 1. Intra-residue bonds (heavy-heavy < 2.00 A, H-heavy < 1.35 A under MIC)
    for _key, idxs in res_atoms.items():
        if len(idxs) < 2:
            continue
        pts = coords0[idxs]
        diff = pts[:, None, :] - pts[None, :, :]
        if box0 is not None and np.all(box0 > 1e-6):
            diff = diff - np.round(diff / box0[None, None, :]) * box0[None, None, :]
        dmat = np.linalg.norm(diff, axis=-1)
        for a in range(len(idxs)):
            ia = idxs[a]
            ha = meta[ia][4]
            for b in range(a + 1, len(idxs)):
                ib = idxs[b]
                hb = meta[ib][4]
                if ha and hb:
                    cutoff = 2.00
                elif ha != hb:
                    cutoff = 1.35
                else:
                    continue
                if dmat[a, b] < cutoff:
                    edges.add((ia, ib))

    # 2. Sequential peptide bonds C(i) -> N(i+1) within each chain
    res_keys_by_chain: dict[str, list[tuple[str, int, str]]] = {}
    for key in by_res:
        res_keys_by_chain.setdefault(key[0], []).append(key)
    for ch, keys in res_keys_by_chain.items():
        keys.sort(key=lambda k: k[1])
        for k1, k2 in zip(keys, keys[1:]):
            if k2[1] == k1[1] + 1 and "C" in by_res[k1] and "N" in by_res[k2]:
                i_c = by_res[k1]["C"]
                i_n = by_res[k2]["N"]
                if float(np.linalg.norm(_mic_diff(coords0[i_c], coords0[i_n], box0))) < 2.35:
                    edges.add((min(i_c, i_n), max(i_c, i_n)))

    # 3. Disulfide SG-SG bonds (< 2.40 A MIC in Frame 0)
    sg_idxs = [i for i, (_c, _r, _rn, an, _h) in enumerate(meta) if an == "SG"]
    for a in range(len(sg_idxs)):
        for b in range(a + 1, len(sg_idxs)):
            ia, ib = sg_idxs[a], sg_idxs[b]
            if float(np.linalg.norm(_mic_diff(coords0[ia], coords0[ib], box0))) < 2.40:
                edges.add((min(ia, ib), max(ia, ib)))

    # 4. Inter-residue / inter-chain glycan & glycoprotein covalent links (< 2.15 A MIC)
    sugar_heavy = [
        i for i, (ch, _r, rn, _an, is_h) in enumerate(meta)
        if is_h and (ch in set("EFGHIJKLMNOP") or rn in {"UYB", "4YB", "0FA", "VMB", "YMA", "2MA", "0LB", "NAG", "BMA", "MAN", "FUC", "GAL", "GLA", "4LB"})
    ]
    nd2_idxs = [i for i, (_c, _r, _rn, an, _h) in enumerate(meta) if an == "ND2"]
    cand_targets = sorted(set(sugar_heavy + nd2_idxs))
    if sugar_heavy and cand_targets:
        pts_s = coords0[sugar_heavy]
        pts_t = coords0[cand_targets]
        diff = pts_s[:, None, :] - pts_t[None, :, :]
        if box0 is not None and np.all(box0 > 1e-6):
            diff = diff - np.round(diff / box0[None, None, :]) * box0[None, None, :]
        dmat = np.linalg.norm(diff, axis=-1)
        for a, ia in enumerate(sugar_heavy):
            for b, ib in enumerate(cand_targets):
                if ia == ib:
                    continue
                if meta[ia][:2] == meta[ib][:2]:
                    continue
                if dmat[a, b] < 2.15:
                    edges.add((min(ia, ib), max(ia, ib)))

    return sorted(edges)


def _connected_components(n_nodes: int, edges: Sequence[tuple[int, int]]) -> list[list[int]]:
    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    visited = [False] * n_nodes
    comps: list[list[int]] = []
    for start in range(n_nodes):
        if visited[start]:
            continue
        comp: list[int] = []
        q = deque([start])
        visited[start] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    q.append(v)
        comps.append(comp)
    return comps


def unwrap_complex_frame(
    coords: np.ndarray,
    meta: Sequence[tuple[str, int, str, str, bool]],
    edges: Sequence[tuple[int, int]],
    box_A: np.ndarray | None,
) -> np.ndarray:
    """Unwrap each covalent component via bond-BFS, then co-localize all components into one image."""
    if box_A is None or not np.all(box_A > 1e-6):
        return coords.copy()

    n = len(coords)
    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)

    out = coords.copy()
    visited = [False] * n
    comps: list[list[int]] = []
    for start in range(n):
        if visited[start]:
            continue
        comp = [start]
        visited[start] = True
        q = deque([start])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    out[v] = out[u] + _mic_diff(coords[v], coords[u], box_A)
                    q.append(v)
                    comp.append(v)
        comps.append(comp)

    if len(comps) <= 1:
        return out

    # Reference component: whichever contains chain A (or largest component)
    chain_a_nodes = {i for i, (ch, _r, _rn, _an, _h) in enumerate(meta) if ch == "A"}
    ref_idx = max(
        range(len(comps)),
        key=lambda idx: (len(chain_a_nodes.intersection(comps[idx])), len(comps[idx])),
    )
    ref_comp = comps[ref_idx]
    ref_heavy = [i for i in ref_comp if meta[i][4]] or ref_comp
    ref_pts = out[ref_heavy]
    ref_com = ref_pts.mean(axis=0)
    # Subsample reference points (heavy CA/glycan or stride) for fast 27-image contact evaluation
    ref_sample = ref_pts[::max(1, len(ref_pts) // 250)]

    shifts_27 = np.array(
        [[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)],
        dtype=np.float64,
    ) * box_A[None, :]

    for c_i, comp in enumerate(comps):
        if c_i == ref_idx:
            continue
        c_heavy = [i for i in comp if meta[i][4]] or comp
        c_pts = out[c_heavy]
        c_com = c_pts.mean(axis=0)
        base_shift = -np.round((c_com - ref_com) / box_A) * box_A
        c_base = c_pts + base_shift
        c_sample = c_base[::max(1, len(c_base) // 200)]

        best_shift = base_shift
        best_score = float("inf")
        for s_off in shifts_27:
            cand = c_sample + s_off
            d_min = float(np.linalg.norm(cand[:, None, :] - ref_sample[None, :, :], axis=-1).min())
            com_d = float(np.linalg.norm((c_com + base_shift + s_off) - ref_com))
            score = d_min + 0.05 * com_d
            if score < best_score:
                best_score = score
                best_shift = base_shift + s_off
        out[comp] = out[comp] + best_shift
    return out


def compute_max_covalent_bond_A(
    coords_frames: Sequence[np.ndarray],
    edges: Sequence[tuple[int, int]],
) -> tuple[float, int, tuple[int, int] | None]:
    """Return `(max_bond_A, worst_frame_idx, worst_edge)` across all frames and edges."""
    if not edges or not coords_frames:
        return 0.0, 0, None
    u_idx = np.array([u for u, _v in edges], dtype=np.int64)
    v_idx = np.array([v for _u, v in edges], dtype=np.int64)
    max_d = 0.0
    worst_f = 0
    worst_edge: tuple[int, int] | None = None
    for f_idx, xyz in enumerate(coords_frames):
        dists = np.linalg.norm(xyz[u_idx] - xyz[v_idx], axis=-1)
        idx_local = int(np.argmax(dists))
        val = float(dists[idx_local])
        if val > max_d:
            max_d = val
            worst_f = f_idx
            worst_edge = edges[idx_local]
    return max_d, worst_f, worst_edge


def stream_and_unwrap_trajectory(
    traj_pdb: Path,
    out_aligned_pdb: Path,
    *,
    stride: int = 10,
    include_last: bool = True,
    box_meta_json: Path | None = None,
    out_aligned_pdb_gz: Path | None = None,
    max_bond_cutoff_A: float = 2.5,
) -> dict[str, Any]:
    """Stream `traj_pdb`, strip solvent/ions, PBC-unwrap all molecules, align on protein CA, and assert <2.5 A bonds."""
    box_fallback = load_box_fallback(box_meta_json)
    selected: list[tuple[int, list[str], np.ndarray | None]] = []
    last_frame: tuple[int, list[str], np.ndarray | None] | None = None

    cur_lines: list[str] = []
    cur_box: np.ndarray | None = None
    in_model = False
    model_idx = -1

    with _open_text(traj_pdb) as fh:
        for line in fh:
            if line.startswith("MODEL"):
                model_idx += 1
                in_model = True
                cur_lines = []
                cur_box = None
            elif line.startswith("CRYST1") and in_model:
                cur_box = _parse_cryst1_box(line)
            elif line.startswith(("ATOM", "HETATM")) and in_model:
                resn = line[17:20].strip().upper()
                if resn in SOLVENT_AND_ION_RESNS:
                    continue
                cur_lines.append(line)
            elif line.startswith("TER") and in_model:
                cur_lines.append(line)
            elif line.startswith("ENDMDL") and in_model:
                if cur_lines:
                    frame_box = cur_box if cur_box is not None else box_fallback
                    keep = (model_idx % stride == 0)
                    if keep:
                        selected.append((model_idx, cur_lines, frame_box))
                    last_frame = (model_idx, cur_lines, frame_box)
                in_model = False

    if not selected:
        raise RuntimeError(f"No solute frames parsed from {traj_pdb}")
    if include_last and last_frame is not None and selected[-1][0] != last_frame[0]:
        selected.append(last_frame)

    # Separate atom lines vs TER positions from Frame 0
    frame0_all_lines = selected[0][1]
    is_atom_mask = [ln.startswith(("ATOM", "HETATM")) for ln in frame0_all_lines]
    atom_lines0 = [ln for ln in frame0_all_lines if ln.startswith(("ATOM", "HETATM"))]
    meta = _parse_atom_meta(atom_lines0)

    raw_coords_frames = [
        _extract_xyz([ln for ln in flines if ln.startswith(("ATOM", "HETATM"))])
        for _idx, flines, _bx in selected
    ]
    edges = build_covalent_bond_edges(meta, raw_coords_frames[0], selected[0][2])

    raw_max_bond, raw_worst_f, raw_worst_edge = compute_max_covalent_bond_A(raw_coords_frames, edges)

    # Unwrap each frame via covalent BFS + whole-complex re-imaging
    unwrapped_frames: list[np.ndarray] = []
    for xyz, (_idx, _flines, bx) in zip(raw_coords_frames, selected):
        unwrapped_frames.append(unwrap_complex_frame(xyz, meta, edges, bx))

    # Align all frames on binder trimer CA (B+C+D), fallback to all protein CA
    fit_idx = [
        i for i, (ch, _ri, _rn, an, _ih) in enumerate(meta)
        if ch in {"B", "C", "D"} and an == "CA"
    ]
    if len(fit_idx) < 10:
        fit_idx = [i for i, (_ch, _ri, _rn, an, _ih) in enumerate(meta) if an == "CA"]
    if len(fit_idx) < 3:
        raise RuntimeError(f"Too few CA alignment atoms ({len(fit_idx)}) in {traj_pdb}")

    tgt_fit = unwrapped_frames[0][fit_idx]
    aligned_frames: list[np.ndarray] = [unwrapped_frames[0]]
    for xyz in unwrapped_frames[1:]:
        aligned_frames.append(_kabsch_align_coords(xyz, xyz[fit_idx], tgt_fit))

    after_max_bond, after_worst_f, after_worst_edge = compute_max_covalent_bond_A(aligned_frames, edges)
    if after_max_bond >= max_bond_cutoff_A:
        edge_desc = (
            f"{meta[after_worst_edge[0]][:4]}--{meta[after_worst_edge[1]][:4]}"
            if after_worst_edge is not None
            else "none"
        )
        raise RuntimeError(
            f"Stretched covalent bond persists after PBC unwrap: max={after_max_bond:.3f} A "
            f"(>= {max_bond_cutoff_A:.2f} A) at frame {after_worst_f} ({edge_desc})"
        )

    # Write clean multi-state aligned PDB (with TER records preserved)
    out_aligned_pdb.parent.mkdir(parents=True, exist_ok=True)
    with out_aligned_pdb.open("w", encoding="utf-8") as fout:
        for state_i, ((_orig_idx, flines, _bx), xyz) in enumerate(zip(selected, aligned_frames), start=1):
            fout.write(f"MODEL     {state_i:4d}\n")
            atom_cursor = 0
            for ln in flines:
                if ln.startswith(("ATOM", "HETATM")):
                    x, y, z = xyz[atom_cursor]
                    fout.write(f"{ln[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{ln[54:]}")
                    atom_cursor += 1
                elif ln.startswith("TER"):
                    fout.write(ln if ln.endswith("\n") else f"{ln}\n")
            fout.write("ENDMDL\n")
        fout.write("END\n")

    if out_aligned_pdb_gz is not None:
        out_aligned_pdb_gz.parent.mkdir(parents=True, exist_ok=True)
        with out_aligned_pdb.open("rb") as fin, gzip.open(out_aligned_pdb_gz, "wb", compresslevel=6) as fgz:
            fgz.write(fin.read())

    return {
        "n_total_frames": model_idx + 1,
        "n_selected_frames": len(selected),
        "n_solute_atoms": len(meta),
        "n_covalent_edges": len(edges),
        "n_fit_atoms": len(fit_idx),
        "raw_max_bond_A": round(raw_max_bond, 4),
        "raw_worst_frame": raw_worst_f,
        "unwrapped_max_bond_A": round(after_max_bond, 4),
        "unwrapped_worst_frame": after_worst_f,
        "out_aligned_pdb": str(out_aligned_pdb),
        "out_aligned_pdb_gz": str(out_aligned_pdb_gz) if out_aligned_pdb_gz else None,
        "_meta": meta,
        "_edges": edges,
    }


def render_clean_md_movie_pse(
    aligned_pdb: Path,
    out_pse: Path,
    *,
    obj_name: str = "md_complex",
    fps: float = 15.0,
    meta: Sequence[tuple[str, int, str, str, bool]] | None = None,
    edges: Sequence[tuple[int, int]] | None = None,
    max_bond_cutoff_A: float = 2.5,
    preview_png: Path | None = None,
    cmd_mod: Any = None,
) -> dict[str, Any]:
    """Load unwrapped multi-state PDB into PyMOL, apply publication cartoon+sticks styling, verify, and save `.pse`."""
    if cmd_mod is None:
        import pymol  # noqa: PLC0415
        pymol.finish_launching(["pymol", "-cq"])
        from pymol import cmd as _cmd  # noqa: PLC0415
        cmd = _cmd
    else:
        cmd = cmd_mod

    cmd.reinitialize()
    cmd.bg_color("white")
    cmd.set("antialias", 1)
    cmd.set("depth_cue", 0)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_side_chain_helper", 1)
    cmd.set("stick_radius", 0.22)
    cmd.set("movie_fps", float(fps))
    cmd.set("movie_loop", 1)

    cmd.load(str(aligned_pdb), obj_name)
    n_states = int(cmd.count_states(obj_name))
    if n_states < 1:
        raise RuntimeError(f"Loaded 0 states from {aligned_pdb}")

    # Assign secondary structure so protein renders helices/sheets cleanly instead of flat loops
    cmd.dss(obj_name)

    # Align states in PyMOL on binder CA atoms (fallback to all protein CA)
    if int(cmd.count_atoms(f"{obj_name} and chain B+C+D and name CA")) >= 10:
        cmd.intra_fit(f"{obj_name} and chain B+C+D and name CA", 1)
    else:
        cmd.intra_fit(f"{obj_name} and polymer.protein and name CA", 1)

    cmd.hide("everything", "all")

    # Protein cartoon
    cmd.show("cartoon", f"{obj_name} and polymer.protein")
    cmd.color("gray70", f"{obj_name} and chain A")
    cmd.color("tv_blue", f"{obj_name} and chain B")
    cmd.color("aquamarine", f"{obj_name} and chain C")
    cmd.color("palegreen", f"{obj_name} and chain D")

    # A3G3F glycan sticks (stem = gray85, 3 terminal Gal = bright yellow)
    glycan_sel = f"{obj_name} and not polymer.protein and not hydrogens"
    gal_sel = (
        f"{obj_name} and not polymer.protein and not hydrogens "
        f"and (resn GAL+GLA+0LB+4LB or chain N+O+P)"
    )
    stem_sel = f"({glycan_sel}) and not ({gal_sel})"

    cmd.select("a3g3f_glycan", glycan_sel)
    cmd.select("a3g3f_gal_tips", gal_sel)
    cmd.show("sticks", glycan_sel)
    cmd.set("stick_radius", 0.22, glycan_sel)
    if int(cmd.count_atoms(stem_sel)) > 0:
        cmd.color("gray85", stem_sel)
    if int(cmd.count_atoms(gal_sel)) > 0:
        cmd.color("yellow", gal_sel)

    # 3 binding-pocket Trp residues near Gal as orange sticks
    trp_sel = (
        f"byres (({obj_name} and chain B+C+D and resn TRP) "
        f"within 6.5 of ({gal_sel}))"
    )
    cmd.select("gal_pocket_trps", trp_sel)
    if int(cmd.count_atoms("gal_pocket_trps")) > 0:
        cmd.show("sticks", "gal_pocket_trps and not hydrogens")
        cmd.color("orange", "gal_pocket_trps")

    cmd.mset(f"1 -{n_states}")
    cmd.frame(1)
    cmd.orient(obj_name)
    cmd.zoom("visible", 4.0)
    cmd.deselect()

    if preview_png is not None:
        preview_png.parent.mkdir(parents=True, exist_ok=True)
        cmd.png(str(preview_png), width=1280, height=960, dpi=150, ray=0)

    out_pse.parent.mkdir(parents=True, exist_ok=True)
    cmd.save(str(out_pse))

    # Reload verification inside PyMOL
    cmd.reinitialize()
    cmd.load(str(out_pse))
    reloaded_objs = list(cmd.get_names("objects"))
    if obj_name not in reloaded_objs:
        raise RuntimeError(f"Reloaded PSE missing object {obj_name}: {reloaded_objs}")

    reloaded_states = int(cmd.count_states(obj_name))
    if reloaded_states != n_states:
        raise RuntimeError(f"State count mismatch after reload: {reloaded_states} != {n_states}")

    n_lines = int(cmd.count_atoms(f"{obj_name} and rep lines"))
    n_cartoon = int(cmd.count_atoms(f"{obj_name} and rep cartoon"))
    n_sticks = int(cmd.count_atoms(f"{obj_name} and rep sticks"))
    n_ss_h = int(cmd.count_atoms(f"{obj_name} and ss H"))
    n_ss_s = int(cmd.count_atoms(f"{obj_name} and ss S"))
    n_trp_pocket = int(cmd.count_atoms("gal_pocket_trps"))
    fps_actual = float(cmd.get("movie_fps"))

    if n_lines != 0:
        raise RuntimeError(f"Unexpected raw lines representation active: rep_lines={n_lines}")
    if n_cartoon <= 0:
        raise RuntimeError(f"Protein cartoon representation missing: rep_cartoon={n_cartoon}")
    if n_sticks <= 0:
        raise RuntimeError(f"Glycan/Trp sticks representation missing: rep_sticks={n_sticks}")

    # Verify covalent bond lengths directly from PyMOL reloaded state coordinates when edges provided
    pymol_max_bond_A: float | None = None
    if edges and meta:
        pymol_atoms = cmd.get_model(obj_name, 1).atom
        pymol_idx_by_key = {
            (a.chain, int(a.resi), a.resn.strip().upper(), a.name.strip().upper()): idx
            for idx, a in enumerate(pymol_atoms)
        }
        mapped_edges: list[tuple[int, int]] = []
        for u, v in edges:
            ku = (meta[u][0], int(meta[u][1]), meta[u][2].upper(), meta[u][3].upper())
            kv = (meta[v][0], int(meta[v][1]), meta[v][2].upper(), meta[v][3].upper())
            pu = pymol_idx_by_key.get(ku)
            pv = pymol_idx_by_key.get(kv)
            if pu is not None and pv is not None:
                mapped_edges.append((pu, pv))
        if mapped_edges:
            state_coords = [
                np.asarray(cmd.get_coords(obj_name, state=s), dtype=np.float64)
                for s in range(1, reloaded_states + 1)
            ]
            pymol_max_bond_A, worst_st, _ = compute_max_covalent_bond_A(state_coords, mapped_edges)
            if pymol_max_bond_A >= max_bond_cutoff_A:
                raise RuntimeError(
                    f"Reloaded PSE has stretched covalent bond {pymol_max_bond_A:.3f} A at state {worst_st + 1}"
                )

    return {
        "pse_path": str(out_pse),
        "pse_bytes": int(out_pse.stat().st_size),
        "states": reloaded_states,
        "fps": fps_actual,
        "rep_lines": n_lines,
        "rep_cartoon": n_cartoon,
        "rep_sticks": n_sticks,
        "ss_H_atoms": n_ss_h,
        "ss_S_atoms": n_ss_s,
        "pocket_trp_atoms": n_trp_pocket,
        "pymol_max_bond_A": round(pymol_max_bond_A, 4) if pymol_max_bond_A is not None else None,
    }


def process_trajectory_to_clean_pse(
    *,
    traj_pdb: Path,
    out_aligned_pdb: Path,
    out_pse: Path,
    obj_name: str,
    stride: int = 10,
    include_last: bool = True,
    box_meta_json: Path | None = None,
    out_aligned_pdb_gz: Path | None = None,
    compare_broken_pdb: Path | None = None,
    fps: float = 15.0,
    preview_png: Path | None = None,
) -> dict[str, Any]:
    """End-to-end PBC unwrap + CA align + bond assertion + clean PyMOL `.pse` render."""
    compare_stats: dict[str, Any] | None = None
    if compare_broken_pdb is not None and compare_broken_pdb.exists():
        # Measure max bond in existing broken PDB for before/after verification
        prev_frames: list[np.ndarray] = []
        prev_meta: list[tuple[str, int, str, str, bool]] | None = None
        cur: list[str] = []
        in_m = False
        with _open_text(compare_broken_pdb) as fh:
            for ln in fh:
                if ln.startswith("MODEL"):
                    in_m = True
                    cur = []
                elif ln.startswith(("ATOM", "HETATM")) and in_m:
                    cur.append(ln)
                elif ln.startswith("ENDMDL") and in_m:
                    if cur:
                        if prev_meta is None:
                            prev_meta = _parse_atom_meta(cur)
                        prev_frames.append(_extract_xyz(cur))
                    in_m = False
        if prev_frames and prev_meta is not None:
            # Use frame 0 from raw trajectory or min-dist edges from prev_frames
            prev_edges = build_covalent_bond_edges(prev_meta, prev_frames[0], None)
            # Also check sequential peptide edges unconditionally in case frame 0 itself was broken!
            by_res: dict[tuple[str, int], dict[str, int]] = {}
            for i, (ch, ri, _rn, an, _ih) in enumerate(prev_meta):
                by_res.setdefault((ch, ri), {})[an] = i
            all_edges = set(prev_edges)
            res_sorted = sorted(by_res.keys())
            for k1, k2 in zip(res_sorted, res_sorted[1:]):
                if k1[0] == k2[0] and k2[1] == k1[1] + 1 and "C" in by_res[k1] and "N" in by_res[k2]:
                    all_edges.add((by_res[k1]["C"], by_res[k2]["N"]))
            b_max, b_wf, _ = compute_max_covalent_bond_A(prev_frames, sorted(all_edges))
            compare_stats = {
                "path": str(compare_broken_pdb),
                "n_frames": len(prev_frames),
                "max_bond_A": round(b_max, 4),
                "worst_frame": b_wf,
            }

    unwrap_res = stream_and_unwrap_trajectory(
        traj_pdb=traj_pdb,
        out_aligned_pdb=out_aligned_pdb,
        stride=stride,
        include_last=include_last,
        box_meta_json=box_meta_json,
        out_aligned_pdb_gz=out_aligned_pdb_gz,
    )
    meta = unwrap_res.pop("_meta")
    edges = unwrap_res.pop("_edges")

    pse_res = render_clean_md_movie_pse(
        aligned_pdb=out_aligned_pdb,
        out_pse=out_pse,
        obj_name=obj_name,
        fps=fps,
        meta=meta,
        edges=edges,
        preview_png=preview_png,
    )
    return {
        "previous_aligned_pdb": compare_stats,
        "unwrap_and_align": unwrap_res,
        "pymol_movie_pse": pse_res,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traj-pdb", type=Path, required=True)
    ap.add_argument("--out-aligned-pdb", type=Path, required=True)
    ap.add_argument("--out-pse", type=Path, required=True)
    ap.add_argument("--obj-name", type=str, default="md_complex")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--no-include-last", action="store_true")
    ap.add_argument("--box-meta-json", type=Path, default=None)
    ap.add_argument("--out-aligned-pdb-gz", type=Path, default=None)
    ap.add_argument("--compare-broken-pdb", type=Path, default=None)
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--preview-png", type=Path, default=None)
    ap.add_argument("--report-json", type=Path, default=None)
    args = ap.parse_args(list(argv) if argv is not None else None)

    summary = process_trajectory_to_clean_pse(
        traj_pdb=args.traj_pdb,
        out_aligned_pdb=args.out_aligned_pdb,
        out_pse=args.out_pse,
        obj_name=args.obj_name,
        stride=args.stride,
        include_last=not args.no_include_last,
        box_meta_json=args.box_meta_json,
        out_aligned_pdb_gz=args.out_aligned_pdb_gz,
        compare_broken_pdb=args.compare_broken_pdb,
        fps=args.fps,
        preview_png=args.preview_png,
    )
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
