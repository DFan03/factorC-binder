#!/usr/bin/env python3
"""Generate presentation 3D coordinate bundle (structures_3d.js) and ray-traced PyMOL PNGs."""
import argparse
import json
import os
import numpy as np
import pymol
from pymol import cmd

CX_CODES = [
    "BB25-A",
    "RFD4-25A",
    "BB23-A",
    "BB02-A",
    "BB01-A",
    "BB26-A",
    "BB27-A",
    "BB28-A",
    "BB24-A",
]
WE_CODES = [
    "BB25-A",
    "RFD4-25A",
    "BB23-A",
    "BB02-A",
    "BB27-A",
]


def dom_of(resi: int) -> str:
    if 574 <= resi <= 636:
        return "S4"
    if 436 <= resi <= 564:
        return "CTLD"
    if 565 <= resi <= 573:
        return "NECK"
    return "OTHER"


def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    return v / n


def set_orthonormal_camera(u_raw: np.ndarray, w_raw: np.ndarray, focus_sel: str, buffer_a: float) -> None:
    """Set PyMOL camera so u_raw -> +X (right) and w_raw -> +Z (toward viewer), then zoom focus_sel."""
    u = unit(u_raw)
    w_proj = w_raw - np.dot(w_raw, u) * u
    if np.linalg.norm(w_proj) < 1e-4:
        fallback = np.array([0.0, 1.0, 0.0]) if abs(u[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        w_proj = fallback - np.dot(fallback, u) * u
    w = unit(w_proj)
    v_up = unit(np.cross(w, u))
    R = np.column_stack([u, v_up, w])

    cmd.zoom(focus_sel, buffer_a)
    view = list(cmd.get_view())
    view[0:9] = [float(x) for x in R.reshape(-1)]
    cmd.set_view(view)
    cmd.zoom(focus_sel, buffer_a)


def apply_clean_ray_settings(
    label_size: float = 18.0,
    trace_mode: int = 1,
    trace_gain: float = 0.03,
) -> None:
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("antialias", 2)
    cmd.set("orthoscopic", 1)
    cmd.set("ray_shadows", 0)
    cmd.set("ray_trace_mode", trace_mode)
    cmd.set("ray_trace_gain", trace_gain)
    cmd.set("spec_reflect", 0.25)
    cmd.set("depth_cue", 0)
    cmd.set("label_font_id", 7)
    cmd.set("label_size", label_size)
    cmd.set("label_color", "firebrick")
    cmd.set("label_outline_color", "white")
    cmd.set("label_position", (-1.5, -1.5, 4.5))


def extract_struct(target_sel: str, binder_sel: str, max_if_bonds: int = 220) -> dict:
    site_atoms = cmd.get_model(f"({target_sel}) and resi 624 and not elem H").atom
    assert len(site_atoms) >= 8 and site_atoms[0].resn == "ASN", (
        f"Expected ASN624 heavy atoms in {target_sel}, got {len(site_atoms)}"
    )
    center = np.mean([a.coord for a in site_atoms], axis=0)

    def rc(coord):
        return [
            round(float(coord[0] - center[0]), 2),
            round(float(coord[1] - center[1]), 2),
            round(float(coord[2] - center[2]), 2),
        ]

    ca_a_atoms = sorted(
        cmd.get_model(f"({target_sel}) and name CA").atom,
        key=lambda a: int(a.resi),
    )
    ca_b_atoms = sorted(
        cmd.get_model(f"({binder_sel}) and name CA").atom,
        key=lambda a: int(a.resi),
    )

    ca_a = [
        [*rc(a.coord), int(a.resi), a.resn, dom_of(int(a.resi))]
        for a in ca_a_atoms
    ]
    ca_b = [
        [*rc(a.coord), int(a.resi), a.resn, a.ss if a.ss in ("H", "S") else "L"]
        for a in ca_b_atoms
    ]

    n624 = [[*rc(a.coord), a.name, a.symbol.upper()] for a in site_atoms]
    site_xyz = np.array([a.coord for a in site_atoms], dtype=float)
    n624_bonds = []
    for i in range(len(site_atoms)):
        for j in range(i + 1, len(site_atoms)):
            d = float(np.linalg.norm(site_xyz[i] - site_xyz[j]))
            if 1.05 <= d <= 1.65:
                n624_bonds.append([i, j])

    t_heavy = cmd.get_model(f"({target_sel}) and not elem H").atom
    b_heavy = cmd.get_model(f"({binder_sel}) and not elem H").atom
    T_xyz = np.array([a.coord for a in t_heavy], dtype=float)
    B_xyz = np.array([a.coord for a in b_heavy], dtype=float)
    D = np.sqrt(((T_xyz[:, None, :] - B_xyz[None, :, :]) ** 2).sum(-1))

    t_min = D.min(axis=1)
    b_min = D.min(axis=0)

    res_groups = {}
    for idx, a in enumerate(t_heavy):
        key = ("A", int(a.resi))
        res_groups.setdefault(key, {"min_d": 999.0, "atoms": []})
        if t_min[idx] < res_groups[key]["min_d"]:
            res_groups[key]["min_d"] = float(t_min[idx])
        res_groups[key]["atoms"].append(a)

    for idx, a in enumerate(b_heavy):
        key = ("B", int(a.resi))
        res_groups.setdefault(key, {"min_d": 999.0, "atoms": []})
        if b_min[idx] < res_groups[key]["min_d"]:
            res_groups[key]["min_d"] = float(b_min[idx])
        res_groups[key]["atoms"].append(a)

    if_residues = [
        (round(info["min_d"], 4), ch, resi, info["atoms"])
        for (ch, resi), info in res_groups.items()
        if info["min_d"] <= 4.5
    ]
    if_residues.sort(key=lambda item: (item[0], item[1], item[2]))

    if_sticks = []
    for _, ch, resi, atoms in if_residues:
        xyz = np.array([a.coord for a in atoms], dtype=float)
        res_bonds = []
        for i in range(len(atoms)):
            for j in range(i + 1, len(atoms)):
                d = float(np.linalg.norm(xyz[i] - xyz[j]))
                if 1.15 <= d <= 1.90:
                    res_bonds.append([
                        *rc(atoms[i].coord),
                        *rc(atoms[j].coord),
                        ch,
                        atoms[i].symbol.upper(),
                        atoms[j].symbol.upper(),
                    ])
        if len(if_sticks) + len(res_bonds) <= max_if_bonds:
            if_sticks.extend(res_bonds)
        else:
            remaining = max_if_bonds - len(if_sticks)
            if remaining > 0:
                if_sticks.extend(res_bonds[:remaining])
            break

    t_no_idx = [i for i, a in enumerate(t_heavy) if a.symbol.upper() in ("N", "O")]
    b_no_idx = [j for j, a in enumerate(b_heavy) if a.symbol.upper() in ("N", "O")]
    hb_pairs = []
    for i in t_no_idx:
        for j in b_no_idx:
            d = float(D[i, j])
            if d <= 3.5:
                hb_pairs.append((
                    round(d, 4),
                    i,
                    j,
                    [*rc(t_heavy[i].coord), *rc(b_heavy[j].coord), round(d, 2)],
                ))
    hb_pairs.sort(key=lambda x: (x[0], x[1], x[2]))
    hbonds = [item[3] for item in hb_pairs]

    return {
        "ca_a": ca_a,
        "ca_b": ca_b,
        "n624": n624,
        "n624_bonds": n624_bonds,
        "if_sticks": if_sticks,
        "hbonds": hbonds,
    }


def render_cx_png(out_png: str, width: int = 1200, height: int = 900) -> None:
    apply_clean_ray_settings(label_size=18.0, trace_mode=1, trace_gain=0.03)
    cmd.hide("labels", "all")
    cmd.label("cx and chain A and resi 624 and name CA", '"N624"')
    p_s4 = cmd.get_coords("cx and chain A and name CA", 1).mean(0)
    p_bi = cmd.get_coords("cx and chain B and name CA", 1).mean(0)
    p_site = cmd.get_coords("cx and chain A and resi 624 and not elem H", 1).mean(0)
    p_if = cmd.get_coords("(tif or bif or site) and not elem H", 1).mean(0)

    u_raw = p_bi - p_s4
    w_raw = p_site - 0.5 * (p_s4 + p_bi)
    if np.dot(w_raw, p_site - p_if) < 0:
        w_raw = p_site - p_if
    set_orthonormal_camera(u_raw, w_raw, "cx", buffer_a=0.5)
    cmd.deselect()
    cmd.png(out_png, width, height, dpi=150, ray=1)


def render_we_pngs(out_full: str, out_zoom: str, width: int = 1200, height: int = 900) -> None:
    apply_clean_ray_settings(label_size=16.0, trace_mode=0, trace_gain=0.0)
    enz_ca = cmd.get_coords("enzyme and name CA", 1)
    s4_ca = cmd.get_coords("enzyme and resi 574-636 and name CA", 1)
    bi_ca = cmd.get_coords("binder and name CA", 1)
    site_xyz = cmd.get_coords("enzyme and resi 624 and not elem H", 1)

    p_enz = enz_ca.mean(0)
    p_s4 = s4_ca.mean(0)
    p_bi = bi_ca.mean(0)
    p_site = site_xyz.mean(0)

    centered = enz_ca - p_enz
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    e1 = vt[0]
    if np.dot(e1, p_bi - p_enz) < 0:
        e1 = -e1
    w_full = 0.5 * (p_s4 + p_bi) - p_enz
    if np.dot(w_full, p_site - p_s4) < -2.0:
        w_full = p_site - p_enz
    set_orthonormal_camera(e1, w_full, "enzyme or binder", buffer_a=1.5)
    cmd.deselect()
    cmd.png(out_full, width, height, dpi=150, ray=1)

    apply_clean_ray_settings(label_size=18.0, trace_mode=1, trace_gain=0.03)
    u_zoom = p_bi - p_s4
    w_zoom = p_site - 0.5 * (p_s4 + p_bi)
    cmd.select("_zoom_nb", "byres (((enzyme and resi 624) around 22) or (enzyme and resi 565-636) or binder)")
    set_orthonormal_camera(u_zoom, w_zoom, "_zoom_nb", buffer_a=1.0)
    cmd.delete("_zoom_nb")
    cmd.deselect()
    cmd.png(out_zoom, width, height, dpi=150, ray=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pse-root", required=True)
    ap.add_argument("--js-out", default="")
    ap.add_argument("--png-dir", default="")
    ap.add_argument("--png-limit", type=int, default=0, help="0 = all, >0 = limit for quick preview")
    args = ap.parse_args()

    pymol.finish_launching(["pymol", "-cq"])
    structs = {}
    png_count = 0

    for code in CX_CODES:
        pse = os.path.join(args.pse_root, "design", f"{code}.pse")
        cmd.reinitialize()
        cmd.load(pse)
        if args.js_out:
            structs[code] = extract_struct("cx and chain A", "cx and chain B")
        if args.png_dir and (args.png_limit == 0 or png_count < args.png_limit):
            os.makedirs(args.png_dir, exist_ok=True)
            render_cx_png(os.path.join(args.png_dir, f"cx_{code}.png"))
            png_count += 1
            print(f"[cx] rendered cx_{code}.png", flush=True)

    for code in WE_CODES:
        pse = os.path.join(args.pse_root, "whole_enzyme", f"{code}.pse")
        cmd.reinitialize()
        cmd.load(pse)
        if args.js_out:
            structs[f"WE_{code}"] = extract_struct("enzyme and chain A", "binder and chain B")
        if args.png_dir and (args.png_limit == 0 or png_count < args.png_limit):
            os.makedirs(args.png_dir, exist_ok=True)
            render_we_pngs(
                os.path.join(args.png_dir, f"we_{code}.png"),
                os.path.join(args.png_dir, f"we_{code}_zoom.png"),
            )
            png_count += 1
            print(f"[we] rendered we_{code}.png + we_{code}_zoom.png", flush=True)

    if args.js_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.js_out)), exist_ok=True)
        payload = json.dumps(structs, separators=(",", ":"))
        with open(args.js_out, "w", encoding="utf-8") as fh:
            fh.write(f"window.N624_STRUCTS = {payload};")
        sz_kb = os.path.getsize(args.js_out) / 1024.0
        print(f"[js] wrote {args.js_out} ({len(structs)} entries, {sz_kb:.1f} KB)", flush=True)

    cmd.quit()


if __name__ == "__main__":
    main()
