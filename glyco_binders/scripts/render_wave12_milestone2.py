#!/usr/bin/env python3
"""Render the 4 core Wave 12 Milestone #2 PyMOL sessions (.pse + 1600x1200 ray PNG)."""
from __future__ import annotations

from pathlib import Path
from pymol import cmd

STAGING = Path(__file__).resolve().parents[2] / "glyco_binders/results/wave12_milestone2_staging"
OUT_DIR = Path(__file__).resolve().parents[2] / "docs/wave12_milestone2_renders"


def setup_pub_style() -> None:
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("ray_shadow", 0)
    cmd.set("ambient", 0.48)
    cmd.set("direct", 0.62)
    cmd.set("specular", 0.18)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_loop_radius", 0.22)
    cmd.set("stick_radius", 0.18)
    cmd.set("antialias", 2)
    cmd.set("depth_cue", 0)
    cmd.set("orthoscopic", 1)
    cmd.set("dash_color", "yellow")
    cmd.set("dash_gap", 0.22)
    cmd.set("dash_width", 2.8)


def style_glycan_gold_orange(sel: str) -> None:
    cmd.show("sticks", f"({sel}) and not hydrogens")
    cmd.color("brightorange", f"({sel})")
    cmd.color("gold", f"({sel}) and resn GAL+GLA")
    cmd.util.cnc(sel)
    cmd.set("stick_radius", 0.24, sel)


def load_full_bare_ghost(target_obj: str = "sushi45") -> None:
    cmd.load(str(STAGING / "full_bare_model.cif"), "full_bare_ghost")
    cmd.align(
        f"full_bare_ghost and resi 549-614 and name CA",
        f"{target_obj} and resi 1-66 and name CA",
    )
    cmd.hide("everything", "full_bare_ghost")
    cmd.show("cartoon", "full_bare_ghost")
    cmd.color("grey80", "full_bare_ghost")
    cmd.set("cartoon_transparency", 0.72, "full_bare_ghost")


def add_hbonds(obj_name: str, sel1: str, sel2: str, cutoff: float = 3.5, color: str = "yellow") -> int:
    cmd.distance(obj_name, f"({sel1}) and (elem N+O)", f"({sel2}) and (elem N+O)", cutoff=cutoff, mode=2)
    cmd.hide("labels", obj_name)
    cmd.color(color, obj_name)
    return 0


def frame_focus(focus_sel: str, y_rot: float = 22.0, x_rot: float = -12.0, buf: float = 5.5) -> None:
    cmd.orient(focus_sel)
    cmd.turn("y", y_rot)
    cmd.turn("x", x_rot)
    cmd.zoom(focus_sel, buffer=buf, complete=1)


def save_outputs(stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pse = OUT_DIR / f"{stem}.pse"
    png = OUT_DIR / f"{stem}.png"
    cmd.save(str(pse))
    cmd.png(str(png), width=1600, height=1200, dpi=200, ray=1)
    print(f"SAVED {stem}: pse={pse.stat().st_size}B png={png.stat().st_size}B")


def render_1_t4b_bb001_glyco_vs_bare() -> None:
    cmd.reinitialize()
    setup_pub_style()

    cmd.load(str(STAGING / "t4b_a2_step26_unanchored_bb001_nat_glyco_model.cif"), "gly_raw")
    cmd.extract("sushi45", "gly_raw and chain A")
    cmd.extract("glycan_a3g3f", "gly_raw and chain C+D+E+F+G+H+I+J+K+L+M+N")
    cmd.extract("binder_glyco", "gly_raw and chain B")
    cmd.delete("gly_raw")

    cmd.load(str(STAGING / "t4b_a2_step26_unanchored_bb001_nat_bare_model.cif"), "bare_raw")
    cmd.align("bare_raw and chain A and resi 1-66 and name CA", "sushi45 and resi 1-66 and name CA")
    cmd.extract("binder_bare", "bare_raw and chain B")
    cmd.delete("bare_raw")

    load_full_bare_ghost("sushi45")

    cmd.hide("everything")
    cmd.show("cartoon", "sushi45 or binder_glyco or binder_bare or full_bare_ghost")

    cmd.color("palecyan", "sushi45")
    cmd.show("sticks", "sushi45 and resi 51 and not hydrogens")
    cmd.util.cnc("sushi45 and resi 51")

    style_glycan_gold_orange("glycan_a3g3f")

    cmd.set_color("marine_binder", [0.06, 0.36, 0.78])
    cmd.color("marine_binder", "binder_glyco")
    cmd.select("iface_glyco", "byres (binder_glyco within 4.2 of glycan_a3g3f)")
    cmd.show("sticks", "iface_glyco and not hydrogens and not name C+N+O")
    cmd.util.cnc("iface_glyco")

    cmd.set_color("bare_salmon", [0.92, 0.46, 0.38])
    cmd.color("bare_salmon", "binder_bare")
    cmd.set("cartoon_transparency", 0.55, "binder_bare")

    add_hbonds("hb_gly_binder", "binder_glyco", "glycan_a3g3f", cutoff=3.5, color="yellow")
    cmd.deselect()

    frame_focus("sushi45 or glycan_a3g3f or binder_glyco or binder_bare", y_rot=25, x_rot=-12, buf=5.0)
    save_outputs("w12_m2_1_t4b_bb001_nat_glyco_vs_bare")


def render_glyco_pocket(cif_name: str, stem: str, y_rot: float = 20.0, x_rot: float = -10.0) -> None:
    cmd.reinitialize()
    setup_pub_style()

    cmd.load(str(STAGING / cif_name), "raw")
    cmd.extract("sushi45", "raw and chain A")
    cmd.extract("glycan_a3g3f", "raw and chain C+D+E+F+G+H+I+J+K+L+M+N")
    cmd.extract("binder", "raw and chain B")
    cmd.delete("raw")

    load_full_bare_ghost("sushi45")

    cmd.hide("everything")
    cmd.show("cartoon", "sushi45 or binder or full_bare_ghost")
    cmd.color("palecyan", "sushi45")
    cmd.show("sticks", "sushi45 and resi 51 and not hydrogens")
    cmd.util.cnc("sushi45 and resi 51")

    style_glycan_gold_orange("glycan_a3g3f")

    cmd.set_color("marine_binder", [0.06, 0.36, 0.78])
    cmd.color("marine_binder", "binder")
    cmd.select("iface", "byres (binder within 4.2 of glycan_a3g3f)")
    cmd.show("sticks", "iface and not hydrogens and not name C+N+O")
    cmd.util.cnc("iface")

    add_hbonds("hb_gly_binder", "binder", "glycan_a3g3f", cutoff=3.5, color="yellow")
    cmd.deselect()

    frame_focus("sushi45 or glycan_a3g3f or binder", y_rot=y_rot, x_rot=x_rot, buf=5.5)
    save_outputs(stem)


def render_4_1afb_2ca_gold_standard() -> None:
    cmd.reinitialize()
    setup_pub_style()

    cmd.load(str(STAGING / "wave12_1afb_tpl_s4s5_n624_2ca_s101_model.cif"), "raw")
    cmd.extract("sushi45", "raw and chain A")
    cmd.extract("glycan_a3g3f", "raw and chain C+D+E+F+G+H+I+J+K+L+M+N")
    cmd.extract("binder_1afb", "raw and chain B")
    cmd.extract("ca_ions", "raw and chain O+P")
    cmd.delete("raw")

    load_full_bare_ghost("sushi45")

    cmd.hide("everything")
    cmd.show("cartoon", "sushi45 or binder_1afb or full_bare_ghost")
    cmd.color("palecyan", "sushi45")
    cmd.show("sticks", "sushi45 and resi 51 and not hydrogens")
    cmd.util.cnc("sushi45 and resi 51")

    style_glycan_gold_orange("glycan_a3g3f")

    cmd.set_color("forest_1afb", [0.10, 0.50, 0.36])
    cmd.color("forest_1afb", "binder_1afb")

    # Highlight QDEND + Ca2+-coordinating residues + cis-Pro186 (local resi 114)
    cmd.select("ca_ligands", "binder_1afb and resi 89+93+113+115+116+126+127+138+139")
    cmd.show("sticks", "ca_ligands and not hydrogens")
    cmd.color("teal", "ca_ligands")
    cmd.util.cnc("ca_ligands")

    cmd.select("cis_pro186", "binder_1afb and resi 114")
    cmd.show("sticks", "cis_pro186 and not hydrogens")
    cmd.color("magenta", "cis_pro186")
    cmd.util.cnc("cis_pro186")

    cmd.show("spheres", "ca_ions")
    cmd.color("brightorange", "ca_ions")
    cmd.color("green", "ca_ions")
    cmd.set("sphere_scale", 0.90, "ca_ions")

    # Coordination dashes from Ca2+ spheres to QDEND + GAL(L) O3/O4
    cmd.distance("ca_coord", "ca_ions", "(ca_ligands or glycan_a3g3f) and (elem N+O)", cutoff=3.1, mode=0)
    cmd.hide("labels", "ca_coord")
    cmd.color("green", "ca_coord")

    add_hbonds("hb_gly_1afb", "binder_1afb", "glycan_a3g3f", cutoff=3.5, color="yellow")
    cmd.deselect()

    frame_focus("sushi45 or glycan_a3g3f or binder_1afb or ca_ions", y_rot=-25, x_rot=-10, buf=5.5)
    save_outputs("w12_m2_4_1afb_2ca_gold_standard")


def render_5_apo_glycan_md_clusters() -> None:
    cmd.reinitialize()
    setup_pub_style()

    apo_dir = STAGING / "apo_glycan"
    clusters = [
        ("apo_glycan_cluster_01.pdb", "gly_c01_w0333", "brightorange", 0.22),
        ("apo_glycan_cluster_02.pdb", "gly_c02_w0222", "gold", 0.19),
        ("apo_glycan_cluster_03.pdb", "gly_c03_w0222", "coral_salmon", 0.19),
        ("apo_glycan_cluster_04.pdb", "gly_c04_w0111", "violet", 0.17),
        ("apo_glycan_cluster_05.pdb", "gly_c05_w0111", "teal", 0.17),
    ]
    cmd.set_color("coral_salmon", [0.96, 0.44, 0.38])

    # Load cluster 01 as Sushi 4-5 reference
    cmd.load(str(apo_dir / clusters[0][0]), "raw_01")
    cmd.extract("sushi45", "raw_01 and chain A")
    cmd.extract(clusters[0][1], "raw_01 and chain C+D+E+F+G+H+I+J+K+L+M+N")
    cmd.delete("raw_01")

    for pdb_name, obj_name, _, _ in clusters[1:]:
        cmd.load(str(apo_dir / pdb_name), "tmp_raw")
        cmd.align("tmp_raw and chain A and resi 1-66 and name CA", "sushi45 and resi 1-66 and name CA")
        cmd.extract(obj_name, "tmp_raw and chain C+D+E+F+G+H+I+J+K+L+M+N")
        cmd.delete("tmp_raw")

    load_full_bare_ghost("sushi45")

    cmd.hide("everything")
    cmd.show("cartoon", "sushi45 or full_bare_ghost")
    cmd.color("palecyan", "sushi45")
    cmd.show("sticks", "sushi45 and resi 51 and not hydrogens")
    cmd.util.cnc("sushi45 and resi 51")

    all_gly = []
    for _, obj_name, col, rad in clusters:
        cmd.show("sticks", f"{obj_name} and not hydrogens")
        cmd.color(col, obj_name)
        cmd.set("stick_radius", rad, obj_name)
        # Subtle sphere marker on terminal GAL C1/O4 (chains L/M/N) to highlight Arm L/M/N sweep
        cmd.show("spheres", f"{obj_name} and chain L+M+N and name C1")
        cmd.set("sphere_scale", 0.38, f"{obj_name} and chain L+M+N and name C1")
        all_gly.append(obj_name)

    cmd.deselect()
    frame_focus("sushi45 or " + " or ".join(all_gly), y_rot=30, x_rot=-15, buf=6.0)
    save_outputs("w12_m2_5_apo_glycan_md_clusters")


def main() -> int:
    import os
    if os.environ.get("ONLY_PANEL5") == "1":
        render_5_apo_glycan_md_clusters()
        return 0
    render_1_t4b_bb001_glyco_vs_bare()
    render_glyco_pocket("step_0003_acc_glyco.cif", "w12_m2_2_t4d_step3_glycan_pocket", y_rot=22, x_rot=-12)
    render_glyco_pocket("step_0019_acc_glyco.cif", "w12_m2_3_t4d_step19_buns0_pocket", y_rot=22, x_rot=-12)
    render_4_1afb_2ca_gold_standard()
    render_5_apo_glycan_md_clusters()
    return 0


if __name__ in ("__main__", "pymol"):
    main()
