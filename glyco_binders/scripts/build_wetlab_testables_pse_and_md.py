#!/usr/bin/env python3
"""Build His6-tagged PyMOL `.pse`s for all 16 wet-lab constructs and package MD trajectories (runs on `work`)."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

AA_FRAGMENT_MAP: dict[str, str] = {
    "G": "gly",
    "S": "ser",
    "H": "his",
}

SOLVENT_AND_ION_RESNS: frozenset[str] = frozenset({
    "HOH", "WAT", "TIP3", "TIP3P", "OPC", "SOL",
    "NA", "CL", "K", "NA+", "CL-", "K+", "MG", "ZN", "SOD", "CLA",
})

# Relative paths (under `<repo_root>/glyco_binders/runs/...`) to verified AF3 Holo CIFs for all 16 constructs.
HOLO_CIF_RELPATHS: dict[int, str] = {
    1: "glyco_binders/runs/wave16b_wt_n174_homotrimer/af3_out_colab/w16b_wt_n174_gal3c_c173s_h9/val_af3/w14c_tb_gal3_wt_h9_cctri_pos_n624_a3g3f_s101/w14c_tb_gal3_wt_h9_cctri_pos_n624_a3g3f_s101_model.cif",
    2: "glyco_binders/runs/wt_gal3c_trimer_s1/af3_out_colab/wt_gal3c_s1_stage2_holo_s01/val_af3/wtgal3c_s1_wt_gal3c_s1_rib_bb07_sol02_hbnet5h_pos_n624_a3g3f_s101/wtgal3c_s1_wt_gal3c_s1_rib_bb07_sol02_hbnet5h_pos_n624_a3g3f_s101_model.cif",
    3: "glyco_binders/runs/wave16b_wt_n174_homotrimer/af3_out_colab/w16b_wt_n174_104_m01_h7/val_af3/w16b_wt_16a_104_m01_h7_cctri_pos_n624_a3g3f_s101/w16b_wt_16a_104_m01_h7_cctri_pos_n624_a3g3f_s101_model.cif",
    4: "glyco_binders/runs/fixed_head_trimer_rfd4/stage1b_holo_af3_out_colab/fht_stage1b_holo3x_w1_s03/val_af3/s1_elbow_10_14_bb08_sol01_headonly_holo_3x_n624_a3g3f_s101/s1_elbow_10_14_bb08_sol01_headonly_holo_3x_n624_a3g3f_s101_model.cif",
    5: "glyco_binders/runs/fixed_head_trimer_rfd4/stage1b_holo_af3_out_colab/fht_stage1b_holo3x_w1_s03/val_af3/s1_elbow_10_14_bb06_sol02_headonly_holo_3x_n624_a3g3f_s101/s1_elbow_10_14_bb06_sol02_headonly_holo_3x_n624_a3g3f_s101_model.cif",
    6: "glyco_binders/runs/fixed_head_trimer_rfd4/stage1b_holo3x_af3_out_colab/fht_stage1b_holo3x_s2_w1_s03/val_af3/s2_cp_turn_cap_bb02_sol02_headonly_holo_3x_n624_a3g3f_s101/s2_cp_turn_cap_bb02_sol02_headonly_holo_3x_n624_a3g3f_s101_model.cif",
    7: "glyco_binders/runs/fixed_head_trimer_rfd4/stage1b_holo3x_af3_out_colab/fht_stage1b_holo3x_s2_w2_s01/val_af3/s2_cp_turn_cap_bb11_sol02_headonly_holo_3x_n624_a3g3f_s101/s2_cp_turn_cap_bb11_sol02_headonly_holo_3x_n624_a3g3f_s101_model.cif",
    8: "glyco_binders/runs/mini_gal3_v2_pilot/stage1b_holo3x/stage1b_holo3x_af3_out_colab/mg3v2_w1_stage1b_holo3x_s01/val_af3/v2_split_nc_3h_29_l1_1_sol01_holo_3x_n624_a3g3f_s101/v2_split_nc_3h_29_l1_1_sol01_holo_3x_n624_a3g3f_s101_model.cif",
    9: "glyco_binders/runs/mini_gal3_v2_pilot/stage1b_holo3x/stage1b_holo3x_af3_out_colab/mg3v2_w1_stage1b_holo3x_s01/val_af3/v2_split_nc_3h_46_l2_1_sol01_holo_3x_n624_a3g3f_s202/v2_split_nc_3h_46_l2_1_sol01_holo_3x_n624_a3g3f_s202_model.cif",
    10: "glyco_binders/runs/mini_gal3_div_75_120/stage1b_holo3x_af3_out_colab/mg3_div_s1b_w1_s02/val_af3/bin2_89_104_bb01_sol02_holo_3x_n624_a3g3f_s202/bin2_89_104_bb01_sol02_holo_3x_n624_a3g3f_s202_model.cif",
    11: "glyco_binders/runs/mini_gal3_div_75_120/stage1b_holo3x_af3_out_colab/mg3_div_s1b_w2_s02/val_af3/bin3_105_120_bb08_sol01_holo_3x_n624_a3g3f_s101/bin3_105_120_bb08_sol01_holo_3x_n624_a3g3f_s101_model.cif",
    12: "glyco_binders/runs/wave16b_wt_n174_homotrimer/af3_out_colab/w16b_wt_n174_104_m01_h7/val_af3/w16b_wt_16a_104_m01_h7_cctri_pos_n624_a3g3f_s101/w16b_wt_16a_104_m01_h7_cctri_pos_n624_a3g3f_s101_model.cif",
    13: "glyco_binders/runs/fixed_head_trimer_rfd4/stage2_s1_6h7h_af3_out_colab/fht_s1_6h7h_holo_s01/val_af3/s1_elbow_10_14_bb08_sol01_cctri7h_pos_n624_a3g3f_s101/s1_elbow_10_14_bb08_sol01_cctri7h_pos_n624_a3g3f_s101_model.cif",
    14: "glyco_binders/runs/fixed_head_trimer_rfd4/stage2_s1_6h7h_af3_out_colab/fht_s1_6h7h_holo_s01/val_af3/s1_elbow_10_14_bb06_sol02_mcmc6h_pos_n624_a3g3f_s101/s1_elbow_10_14_bb06_sol02_mcmc6h_pos_n624_a3g3f_s101_model.cif",
    15: "glyco_binders/runs/fixed_head_trimer_rfd4/stage2_s2_cp_af3_out_colab/fht_s2_stage2_holo_w1_s01/val_af3/s2_cp_turn_cap_bb02_sol02_hbnet5h_pos_n624_a3g3f_s101/s2_cp_turn_cap_bb02_sol02_hbnet5h_pos_n624_a3g3f_s101_model.cif",
    16: "glyco_binders/runs/fixed_head_trimer_rfd4/stage2_s2_cp_af3_out_colab/fht_s2_stage2_holo_w1_s03/val_af3/s2_cp_turn_cap_bb11_sol02_cctri4h_pos_n624_a3g3f_s101/s2_cp_turn_cap_bb11_sol02_cctri4h_pos_n624_a3g3f_s101_model.cif",
}

TRIMER_ORDER_INDICES: frozenset[int] = frozenset({2, 12, 13, 14, 15, 16})


def build_construct_specs(tsv_path: Path, repo_root: Path) -> list[dict[str, Any]]:
    """Parse `wetlab_testable_panel_2026-12-02.tsv` into deterministic PyMOL render specs."""
    rows = list(csv.DictReader(tsv_path.open("r", encoding="utf-8"), delimiter="\t"))
    specs: list[dict[str, Any]] = []
    for row in rows:
        idx = int(row["order_index"])
        cid = str(row["construct_id"]).strip()
        arm = str(row["arm"]).strip()
        bare_seq = str(row["sequence_bare"]).strip()
        is_trimer = idx in TRIMER_ORDER_INDICES
        if idx == 2:
            tag_mode = "nterm"
            tag_seq = "HHHHHHGS"
            expected_seq = f"{tag_seq}{bare_seq}"
        else:
            tag_mode = "cterm"
            tag_seq = "GSHHHHHH"
            expected_seq = str(row["sequence_his6"]).strip() or f"{bare_seq}{tag_seq}"
        cif_path = repo_root / HOLO_CIF_RELPATHS[idx]
        specs.append(
            {
                "order_index": idx,
                "construct_id": cid,
                "arm": arm,
                "bare_len": len(bare_seq),
                "bare_seq": bare_seq,
                "expected_seq": expected_seq,
                "tag_mode": tag_mode,
                "tag_seq": tag_seq,
                "is_trimer": is_trimer,
                "binder_chains": ["B", "C", "D"] if is_trimer else ["B"],
                "cif_path": str(cif_path),
                "pse_filename": f"{idx:02d}_{cid}_His6.pse",
            }
        )
    return specs


def _min_dist_between_selections(cmd: Any, sel_a: str, sel_b: str) -> float:
    """Return minimum Euclidean distance (Å) between two PyMOL atom selections."""
    pts_a = np.asarray(cmd.get_coords(sel_a, 1), dtype=np.float64)
    pts_b = np.asarray(cmd.get_coords(sel_b, 1), dtype=np.float64)
    if pts_a is None or pts_b is None or len(pts_a) == 0 or len(pts_b) == 0:
        return 99.9
    d = pts_a[:, None, :] - pts_b[None, :, :]
    return float(np.sqrt(np.min(np.sum(d * d, axis=-1))))


def _minimize_tag_clashes(
    cmd: Any,
    *,
    obj_name: str,
    chain: str,
    tag_mode: str,
    bare_len: int,
    clash_cutoff_A: float = 2.4,
) -> float:
    """If the extended tag comes within `clash_cutoff_A` of target/glycan/core, rotate junction dihedral."""
    if tag_mode == "cterm":
        tag_sel = f"{obj_name} and chain {chain} and resi {bare_len + 1}-{bare_len + 8} and not hydrogens"
        env_sel = (
            f"{obj_name} and not ({obj_name} and chain {chain} and resi {bare_len}-{bare_len + 8}) "
            f"and not hydrogens"
        )
        a1 = f"{obj_name} and chain {chain} and resi {bare_len} and name N"
        a2 = f"{obj_name} and chain {chain} and resi {bare_len} and name CA"
        a3 = f"{obj_name} and chain {chain} and resi {bare_len} and name C"
        a4 = f"{obj_name} and chain {chain} and resi {bare_len + 1} and name N"
    else:
        tag_sel = f"{obj_name} and chain {chain} and resi 1-8 and not hydrogens"
        env_sel = (
            f"{obj_name} and not ({obj_name} and chain {chain} and resi 1-9) "
            f"and not hydrogens"
        )
        a1 = f"{obj_name} and chain {chain} and resi 8 and name C"
        a2 = f"{obj_name} and chain {chain} and resi 9 and name N"
        a3 = f"{obj_name} and chain {chain} and resi 9 and name CA"
        a4 = f"{obj_name} and chain {chain} and resi 9 and name C"

    d0 = _min_dist_between_selections(cmd, tag_sel, env_sel)
    if d0 >= clash_cutoff_A:
        return round(d0, 3)

    best_d = d0
    try:
        orig_angle = float(cmd.get_dihedral(a1, a2, a3, a4))
    except Exception:
        return round(d0, 3)

    best_angle = orig_angle
    for step in range(1, 12):
        cand_angle = orig_angle + step * 30.0
        cmd.set_dihedral(a1, a2, a3, a4, cand_angle)
        d = _min_dist_between_selections(cmd, tag_sel, env_sel)
        if d > best_d:
            best_d = d
            best_angle = cand_angle
    cmd.set_dihedral(a1, a2, a3, a4, best_angle)
    return round(best_d, 3)


def render_his6_pse_for_construct(
    spec: Mapping[str, Any],
    out_pse: Path,
    *,
    cmd_mod: Any = None,
    editor_mod: Any = None,
) -> dict[str, Any]:
    """Render one AF3 Holo complex `.pse` with 3D-modeled bright-magenta His6 tag."""
    if cmd_mod is None or editor_mod is None:
        import pymol  # noqa: PLC0415
        pymol.finish_launching(["pymol", "-cq"])
        from pymol import cmd as _cmd, editor as _editor  # noqa: PLC0415
        cmd = _cmd
        editor = _editor
    else:
        cmd = cmd_mod
        editor = editor_mod

    cif_path = Path(spec["cif_path"])
    if not cif_path.exists():
        raise FileNotFoundError(f"Missing Holo CIF: {cif_path}")

    bare_len = int(spec["bare_len"])
    tag_mode = str(spec["tag_mode"])
    tag_seq = str(spec["tag_seq"])
    binder_chains = list(spec["binder_chains"])
    is_trimer = bool(spec["is_trimer"])

    cmd.reinitialize()
    cmd.bg_color("white")
    cmd.set("antialias", 1)
    cmd.set("depth_cue", 0)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_loop_radius", 0.22)
    cmd.set("stick_radius", 0.18)
    cmd.set("static_singletons", 1)

    cmd.load(str(cif_path), "complex")

    # Trim to monomer chain B for Arm 1 / Arm 3 constructs
    if not is_trimer:
        cmd.remove("complex and chain C+D")
    # Chop stalk suffix for constructs 01 (138 aa) and 03 (80 aa) extracted from trimers
    for ch in binder_chains:
        cmd.remove(f"complex and chain {ch} and resi {bare_len + 1}-9999")

    # Model 3D His-tag on every binder chain using PyMOL editor.attach_amino_acid
    for ch in binder_chains:
        if tag_mode == "cterm":
            cmd.remove(f"complex and chain {ch} and resi {bare_len} and name OXT")
            cmd.valence(
                2,
                f"complex and chain {ch} and resi {bare_len} and name C",
                f"complex and chain {ch} and resi {bare_len} and name O",
            )
            cmd.select("pk1", f"complex and chain {ch} and resi {bare_len} and name C")
            for aa in tag_seq:
                editor.attach_amino_acid("pk1", AA_FRAGMENT_MAP[aa], ss=4, hydro=0)
        elif tag_mode == "nterm":
            cmd.select("pk1", f"complex and chain {ch} and resi 1 and name N")
            for aa in reversed(tag_seq):
                editor.attach_amino_acid("pk1", AA_FRAGMENT_MAP[aa], ss=4, hydro=0)
            # Renumber chain so N-term HHHHHHGS is residues 1..8 (clean 1-based PDB numbering)
            cmd.alter(f"complex and chain {ch}", f"resi=str(int(resi)+{len(tag_seq)})")
        else:
            raise ValueError(f"Unsupported tag_mode: {tag_mode!r}")

    cmd.remove("complex and hydro")
    cmd.sort("complex")
    cmd.dss("complex")

    min_tag_dist_by_chain: dict[str, float] = {}
    for ch in binder_chains:
        min_tag_dist_by_chain[ch] = _minimize_tag_clashes(
            cmd,
            obj_name="complex",
            chain=ch,
            tag_mode=tag_mode,
            bare_len=bare_len,
        )

    # Named selections & visual styling
    cmd.hide("everything", "all")
    cmd.select("sushi4", "complex and chain A")
    cmd.select("a3g3f", "complex and chain E+F+G+H+I+J+K+L+M+N+O+P")
    cmd.select("gal_N_O_P", "complex and chain N+O+P")
    chain_sel = "+".join(binder_chains)
    cmd.select("binder", f"complex and chain {chain_sel}")
    if tag_mode == "cterm":
        tag_rng = f"{bare_len + 1}-{bare_len + len(tag_seq)}"
        core_rng = f"1-{bare_len}"
    else:
        tag_rng = f"1-{len(tag_seq)}"
        core_rng = f"{len(tag_seq) + 1}-{len(tag_seq) + bare_len}"

    cmd.select("his6_tag", f"complex and chain {chain_sel} and resi {tag_rng}")

    # Target Sushi 4 + N624 anchor
    cmd.show("cartoon", "sushi4")
    cmd.color("gray80", "sushi4")
    cmd.set("cartoon_transparency", 0.25, "sushi4")
    cmd.select("n624_asn", "byres (sushi4 and resn ASN within 2.5 of (complex and chain E))")
    if cmd.count_atoms("n624_asn") > 0:
        cmd.show("sticks", "n624_asn and not hydrogens")
        cmd.color("tv_orange", "n624_asn and elem C")
        cmd.util.cnc("n624_asn")

    # A3G3F glycan
    cmd.show("sticks", "a3g3f and not hydrogens")
    cmd.color("paleyellow", "complex and chain E+F+H+I+J+K+L+M")
    cmd.color("red", "complex and chain G")
    cmd.color("brightorange", "gal_N_O_P")
    cmd.set("stick_radius", 0.22, "gal_N_O_P")

    # Binder core chains
    chain_colors = {"B": "marine", "C": "slate", "D": "tv_blue"}
    for ch in binder_chains:
        cmd.show("cartoon", f"complex and chain {ch} and resi {core_rng}")
        cmd.color(chain_colors.get(ch, "marine"), f"complex and chain {ch} and resi {core_rng}")

    # Gal-contacting Trp/Tyr pockets
    cmd.select(
        "gal_pocket_trp_tyr",
        f"byres ((complex and chain {chain_sel} and resn TRP+TYR) within 4.5 of gal_N_O_P)",
    )
    if cmd.count_atoms("gal_pocket_trp_tyr") > 0:
        cmd.show("sticks", "gal_pocket_trp_tyr and not name N+C+O")
        cmd.color("yellow", "gal_pocket_trp_tyr and elem C")
        cmd.util.cnc("gal_pocket_trp_tyr")

    # Designed His6 tag: bright magenta sticks + cartoon
    cmd.show("cartoon", "his6_tag")
    cmd.show("sticks", "his6_tag and not hydrogens")
    cmd.color("magenta", "his6_tag")

    cmd.deselect()
    cmd.orient("all")
    cmd.zoom("all", 4.0)

    out_pse.parent.mkdir(parents=True, exist_ok=True)
    cmd.save(str(out_pse))

    # Reload verification
    cmd.reinitialize()
    cmd.load(str(out_pse))
    verified_seqs: dict[str, str] = {}
    for ch in binder_chains:
        fa = cmd.get_fastastr(f"complex and chain {ch}")
        seq = "".join(fa.splitlines()[1:]).strip()
        verified_seqs[ch] = seq
        if seq != spec["expected_seq"]:
            raise RuntimeError(
                f"{spec['pse_filename']} chain {ch} sequence mismatch: "
                f"got len={len(seq)} ({seq[:10]}..{seq[-10:]}), "
                f"expected len={len(spec['expected_seq'])} ({spec['expected_seq'][:10]}..{spec['expected_seq'][-10:]})"
            )
    his_atoms = int(cmd.count_atoms("his6_tag"))
    expected_his_atoms = 70 * len(binder_chains)  # G(4) + S(6) + 6*H(10) = 70 heavy atoms per chain
    if his_atoms != expected_his_atoms:
        raise RuntimeError(
            f"{spec['pse_filename']} his6_tag atom count={his_atoms}, expected={expected_his_atoms}"
        )

    return {
        "order_index": int(spec["order_index"]),
        "construct_id": spec["construct_id"],
        "pse_path": str(out_pse),
        "size_bytes": int(out_pse.stat().st_size),
        "binder_chains": binder_chains,
        "tag_mode": tag_mode,
        "tag_seq": tag_seq,
        "seq_len": len(spec["expected_seq"]),
        "his6_tag_atoms": his_atoms,
        "min_tag_dist_A": min_tag_dist_by_chain,
    }


def _kabsch_align_coords(mob: np.ndarray, mob_fit: np.ndarray, tgt_fit: np.ndarray) -> np.ndarray:
    """Rigid-body align `mob` by fitting `mob_fit` onto `tgt_fit`."""
    mc = mob_fit.mean(axis=0)
    tc = tgt_fit.mean(axis=0)
    cov = (mob_fit - mc).T @ (tgt_fit - tc)
    u, _, vt = np.linalg.svd(cov)
    d = float(np.sign(np.linalg.det(u @ vt))) or 1.0
    rot = u @ np.diag([1.0, 1.0, d]) @ vt
    return (mob - mc) @ rot + tc


def _parse_pdb_box(line: str) -> np.ndarray | None:
    try:
        vals = np.array([float(line[6:15]), float(line[15:24]), float(line[24:33])], dtype=np.float64)
        if np.all(vals > 1e-6):
            return vals
    except ValueError:
        pass
    return None


def _unwrap_frame_against_sushi4(
    coords: np.ndarray,
    atom_chains: Sequence[str],
    box_A: np.ndarray | None,
) -> np.ndarray:
    """Unwrap chains across periodic boundaries relative to chain A COM so movie frames never split."""
    if box_A is None:
        return coords
    out = coords.copy()
    a_idx = [i for i, c in enumerate(atom_chains) if c == "A"]
    if not a_idx:
        return out
    anchor = out[a_idx[0]]
    # Unwrap chain A internally first
    diff_a = out[a_idx] - anchor
    out[a_idx] = anchor + diff_a - np.round(diff_a / box_A) * box_A
    com_a = out[a_idx].mean(axis=0)

    other_chains = sorted(set(atom_chains) - {"A"})
    for ch in other_chains:
        c_idx = [i for i, c in enumerate(atom_chains) if c == ch]
        if not c_idx:
            continue
        ref = out[c_idx[0]]
        # Unwrap chain internally
        d_int = out[c_idx] - ref
        pts = ref + d_int - np.round(d_int / box_A) * box_A
        # Shift whole chain by nearest periodic image to chain A COM
        com_c = pts.mean(axis=0)
        shift = -np.round((com_c - com_a) / box_A) * box_A
        out[c_idx] = pts + shift
    return out


def build_stride_aligned_traj_pdb(
    traj_pdb: Path,
    out_aligned_pdb: Path,
    *,
    stride: int = 10,
) -> dict[str, Any]:
    """Stream `traj_pdb`, strip solvent/ions, take every `stride`-th frame, align on Frame 0 Sushi4+A3G3F."""
    selected_lines_by_frame: list[tuple[int, list[str], np.ndarray | None]] = []
    cur_lines: list[str] = []
    cur_box: np.ndarray | None = None
    in_model = False
    model_idx = -1

    with traj_pdb.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("MODEL"):
                model_idx += 1
                in_model = (model_idx % stride == 0)
                cur_lines = []
                cur_box = None
            elif line.startswith("CRYST1") and in_model:
                cur_box = _parse_pdb_box(line)
            elif line.startswith(("ATOM", "HETATM")) and in_model:
                resn = line[17:20].strip().upper()
                if resn in SOLVENT_AND_ION_RESNS:
                    continue
                cur_lines.append(line)
            elif line.startswith("ENDMDL"):
                if in_model and cur_lines:
                    selected_lines_by_frame.append((model_idx, cur_lines, cur_box))
                in_model = False

    if not selected_lines_by_frame:
        raise RuntimeError(f"No solute frames extracted from {traj_pdb}")

    # Identify alignment indices (Sushi 4 CA: chain A resi 1-72 + A3G3F heavy atoms E..P)
    frame0_lines = selected_lines_by_frame[0][1]
    atom_chains: list[str] = []
    fit_idx: list[int] = []
    glycan_chains = set("EFGHIJKLMNOP")
    for idx, ln in enumerate(frame0_lines):
        ch = ln[21]
        atom_chains.append(ch)
        an = ln[12:16].strip().upper()
        resi = int(ln[22:26].strip())
        elem = ln[76:78].strip().upper() or an[:1]
        if ch == "A" and 1 <= resi <= 72 and an == "CA":
            fit_idx.append(idx)
        elif ch in glycan_chains and elem != "H" and not an.startswith("H"):
            fit_idx.append(idx)

    if len(fit_idx) < 20:
        raise RuntimeError(f"Too few alignment atoms found ({len(fit_idx)}) in {traj_pdb}")

    def _extract_xyz(lines: Sequence[str]) -> np.ndarray:
        return np.array(
            [[float(ln[30:38]), float(ln[38:46]), float(ln[46:54])] for ln in lines],
            dtype=np.float64,
        )

    xyz0 = _unwrap_frame_against_sushi4(_extract_xyz(frame0_lines), atom_chains, selected_lines_by_frame[0][2])
    tgt_fit = xyz0[fit_idx]

    out_aligned_pdb.parent.mkdir(parents=True, exist_ok=True)
    with out_aligned_pdb.open("w", encoding="utf-8") as fout:
        for state_i, (_orig_idx, lines, box_A) in enumerate(selected_lines_by_frame, start=1):
            xyz = _unwrap_frame_against_sushi4(_extract_xyz(lines), atom_chains, box_A)
            aligned = xyz if state_i == 1 else _kabsch_align_coords(xyz, xyz[fit_idx], tgt_fit)
            fout.write(f"MODEL     {state_i:4d}\n")
            for ln, (x, y, z) in zip(lines, aligned):
                fout.write(f"{ln[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{ln[54:]}")
            fout.write("ENDMDL\n")
        fout.write("END\n")

    return {
        "n_total_frames": model_idx + 1,
        "n_selected_frames": len(selected_lines_by_frame),
        "n_solute_atoms": len(frame0_lines),
        "n_fit_atoms": len(fit_idx),
        "out_aligned_pdb": str(out_aligned_pdb),
        "size_bytes": int(out_aligned_pdb.stat().st_size),
    }


def render_md_movie_pse(
    aligned_pdb: Path,
    out_movie_pse: Path,
    *,
    obj_name: str = "bb08_40ns",
    fps: float = 12.0,
    cmd_mod: Any = None,
) -> dict[str, Any]:
    """Render ready-to-play 12 fps multi-state PyMOL movie `.pse` from aligned trajectory PDB."""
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
    cmd.set("depth_cue", 1)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("stick_radius", 0.20)
    cmd.set("movie_fps", float(fps))
    cmd.set("movie_loop", 1)

    cmd.load(str(aligned_pdb), obj_name)
    n_states = int(cmd.count_states(obj_name))
    cmd.hide("everything", "all")

    # Target Sushi 4-5
    cmd.show("cartoon", f"{obj_name} and chain A")
    cmd.color("slate", f"{obj_name} and chain A and resi 1-72")
    cmd.color("gray85", f"{obj_name} and chain A and resi 73-999")
    cmd.set("cartoon_transparency", 0.25, f"{obj_name} and chain A")

    # A3G3F glycan sticks
    cmd.show("sticks", f"{obj_name} and chain E+F+G+H+I+J+K+L+M+N+O+P and not hydrogens")
    cmd.color("gold", f"{obj_name} and chain E+F+G+H+I+J+K+L+M")
    cmd.color("magenta", f"{obj_name} and chain N+O+P")

    # Binder trimer chains B/C/D
    cmd.show("cartoon", f"{obj_name} and chain B+C+D")
    cmd.color("tv_blue", f"{obj_name} and chain B")
    cmd.color("cyan", f"{obj_name} and chain C")
    cmd.color("aquamarine", f"{obj_name} and chain D")

    cmd.mset(f"1 -{n_states}")
    cmd.orient(obj_name)
    cmd.zoom(obj_name, 3.0)
    cmd.deselect()

    out_movie_pse.parent.mkdir(parents=True, exist_ok=True)
    cmd.save(str(out_movie_pse))

    cmd.reinitialize()
    cmd.load(str(out_movie_pse))
    return {
        "movie_pse": str(out_movie_pse),
        "states": int(cmd.count_states()),
        "fps": float(cmd.get("movie_fps")),
        "size_bytes": int(out_movie_pse.stat().st_size),
    }


def gzip_file_preserve_source(src_path: Path, dst_gz_path: Path) -> dict[str, Any]:
    """Compress `src_path` to `dst_gz_path` without modifying `src_path`."""
    dst_gz_path.parent.mkdir(parents=True, exist_ok=True)
    with src_path.open("rb") as fin, gzip.open(dst_gz_path, "wb", compresslevel=6) as fout:
        shutil.copyfileobj(fin, fout, length=1024 * 1024)
    return {
        "src": str(src_path),
        "dst_gz": str(dst_gz_path),
        "size_bytes": int(dst_gz_path.stat().st_size),
    }


def package_bb08_md_dir(
    *,
    bb08_arm_dir: Path,
    bb08_final_pse_src: Path,
    out_md_subdir: Path,
    stride: int = 10,
) -> dict[str, Any]:
    """Package `bb08_sol01_cctri7h_40ns` trajectory files into `out_md_subdir`."""
    out_md_subdir.mkdir(parents=True, exist_ok=True)
    traj_pdb = bb08_arm_dir / "pos_n624_a3g3f_traj.pdb"
    aligned_pdb = out_md_subdir / "bb08_sol01_cctri7h_40ns_76frames_aligned.pdb"
    movie_pse = out_md_subdir / "bb08_sol01_cctri7h_40ns_movie.pse"
    final_pse_dst = out_md_subdir / "bb08_sol01_cctri7h_40ns_final.pse"
    traj_gz_dst = out_md_subdir / "bb08_sol01_cctri7h_40ns_traj.pdb.gz"

    align_info = build_stride_aligned_traj_pdb(traj_pdb, aligned_pdb, stride=stride)
    movie_info = render_md_movie_pse(aligned_pdb, movie_pse)
    shutil.copy2(bb08_final_pse_src, final_pse_dst)
    gz_info = gzip_file_preserve_source(traj_pdb, traj_gz_dst)
    return {
        "aligned": align_info,
        "movie": movie_info,
        "final_pse": str(final_pse_dst),
        "final_pse_bytes": int(final_pse_dst.stat().st_size),
        "traj_gz": gz_info,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, required=True)
    ap.add_argument("--tsv", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=("pse", "md", "all"), default="all")
    ap.add_argument("--bb08-arm-dir", type=Path, default=None)
    ap.add_argument("--bb08-final-pse", type=Path, default=None)
    ap.add_argument("--report-json", type=Path, default=None)
    args = ap.parse_args(list(argv) if argv is not None else None)

    summary: dict[str, Any] = {"out_dir": str(args.out_dir)}
    if args.mode in ("pse", "all"):
        specs = build_construct_specs(args.tsv, args.repo_root)
        pse_results: list[dict[str, Any]] = []
        for sp in specs:
            res = render_his6_pse_for_construct(sp, args.out_dir / sp["pse_filename"])
            pse_results.append(res)
            print(
                f"PSE_OK {sp['order_index']:02d} {sp['pse_filename']} "
                f"atoms={res['his6_tag_atoms']} min_dist={res['min_tag_dist_A']}",
                flush=True,
            )
        summary["pse_count"] = len(pse_results)
        summary["pses"] = pse_results

    if args.mode in ("md", "all"):
        if args.bb08_arm_dir is None or args.bb08_final_pse is None:
            raise ValueError("--bb08-arm-dir and --bb08-final-pse are required for --mode md/all")
        bb08_dir = args.out_dir / "md_trajectories" / "bb08_sol01_cctri7h_40ns"
        summary["bb08_md"] = package_bb08_md_dir(
            bb08_arm_dir=args.bb08_arm_dir,
            bb08_final_pse_src=args.bb08_final_pse,
            out_md_subdir=bb08_dir,
            stride=10,
        )

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
