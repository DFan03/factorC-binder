#!/usr/bin/env python3
"""Render 4 publication-quality PyMOL `.pse` + `1600x1200` ray-traced `.png` deliverables for Wave 14D."""
from __future__ import annotations

import sys
from pathlib import Path

from pymol import cmd

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "docs" / "wave14_morning_renders"

FULL_BARE_CIF = REPO_ROOT / "glyco_binders" / "results" / "wave12_milestone2_staging" / "full_bare_model.cif"
GG_MEDOID_PDB = REPO_ROOT / "glyco_binders" / "results" / "wave12_milestone2_staging" / "apo_glycan" / "apo_glycan_cluster_03.pdb"
GT_MEDOID_PDB = REPO_ROOT / "glyco_binders" / "runs" / "wave14_apogly_5ns_gt" / "apo_glycan" / "apo_glycan_cluster_04.pdb"
MD_FINAL_PDB = REPO_ROOT / "glyco_binders" / "runs" / "wave14d_cctri_md" / "pos_n624_a3g3f" / "pos_n624_a3g3f_final.pdb"

RENDER_IN = REPO_ROOT / "glyco_binders" / "runs" / "wave14d_render_inputs"
CCTRI_A3G3F_CIF = RENDER_IN / "w14c_tb_gal3_n174a_h9_cctri_pos_n624_a3g3f_seed-104_sample-0_model.cif"
CCTRI_ISO1_CIF = RENDER_IN / "w14c_tb_gal3_n174a_h9_cctri_n624_a4g2f_iso1_seed-101_sample-0_model.cif"
CCTRI_A3G0F_CIF = RENDER_IN / "w14c_tb_gal3_n174a_h9_cctri_n624_a3g0f_seed-101_sample-1_model.cif"
CCTRI_N523_CIF = RENDER_IN / "w14c_tb_gal3_n174a_h9_cctri_n523_ctld_a3g3f_seed-101_sample-1_model.cif"
R144S_TORN_CIF = RENDER_IN / "w14c_tb_gal3_r144s_h8_gcn4_pos_n624_a3g3f_seed-105_sample-0_model.cif"


def _init_scene() -> None:
    cmd.reinitialize()
    cmd.bg_color("white")
    cmd.set("antialias", 1)
    cmd.set("ray_shadows", 0)
    cmd.set("depth_cue", 0)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("stick_radius", 0.16)
    cmd.set("sphere_scale", 0.35)
    cmd.set("dash_gap", 0.25)
    cmd.set("dash_width", 2.5)
    cmd.set("label_size", 13)
    cmd.set("label_color", "black")
    cmd.set("label_outline_color", "white")
    cmd.set("label_bg_color", "white")
    cmd.set("label_bg_transparency", 0.20)
    cmd.set("float_labels", 1)


def _shift_chain_a_to_uniprot(obj: str, offset: int) -> None:
    cmd.alter(f"({obj}) and chain A", f"resi=str(int(resi)+{offset})")
    cmd.sort(obj)


def _save_and_ray(stem: str) -> tuple[Path, Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pse_p = OUT_DIR / f"{stem}.pse"
    png_p = OUT_DIR / f"{stem}.png"
    cmd.deselect()
    cmd.save(str(pse_p))
    cmd.ray(1600, 1200)
    cmd.png(str(png_p), width=1600, height=1200, dpi=300)
    return pse_p, png_p


def _style_cctri_trimer(obj: str) -> None:
    cmd.show("cartoon", f"({obj}) and chain B+C+D")
    cmd.color("skyblue", f"({obj}) and chain B and resi 1-138")
    cmd.color("teal", f"({obj}) and chain C and resi 1-138")
    cmd.color("palegreen", f"({obj}) and chain D and resi 1-138")
    cmd.color("wheat", f"({obj}) and chain B+C+D and resi 139-147")
    cmd.color("salmon", f"({obj}) and chain B and resi 148-177")
    cmd.color("tv_orange", f"({obj}) and chain C and resi 148-177")
    cmd.color("gold", f"({obj}) and chain D and resi 148-177")


def render_1_sushi_canyon_and_triad() -> tuple[Path, Path]:
    _init_scene()
    cmd.load(str(FULL_BARE_CIF), "full_bare")
    _shift_chain_a_to_uniprot("full_bare", 25)
    assert cmd.count_atoms("full_bare and chain A and resi 523 and resn ASN and name CA") == 1
    assert cmd.count_atoms("full_bare and chain A and resi 624 and resn ASN and name CA") == 1

    cmd.load(str(GG_MEDOID_PDB), "gg_medoid")
    _shift_chain_a_to_uniprot("gg_medoid", 573)
    cmd.align("gg_medoid and chain A and resi 574-645 and name CA", "full_bare and chain A and resi 574-645 and name CA")

    cmd.load(str(GT_MEDOID_PDB), "gt_medoid")
    _shift_chain_a_to_uniprot("gt_medoid", 573)
    cmd.align("gt_medoid and chain A and resi 574-645 and name CA", "full_bare and chain A and resi 574-645 and name CA")

    cmd.hide("everything")
    cmd.show("cartoon", "full_bare")
    cmd.color("grey85", "full_bare")
    cmd.set("cartoon_transparency", 0.55, "full_bare and not resi 435-755")
    cmd.color("slate", "full_bare and resi 435-573")      # CTLD
    cmd.color("palegreen", "full_bare and resi 574-645")  # Sushi 4
    cmd.color("lightblue", "full_bare and resi 646-751")  # Sushi 5

    cmd.show("sticks", "full_bare and resi 523+624 and not hydrogens")
    cmd.show("spheres", "full_bare and resi 523+624 and name CA")
    cmd.set("sphere_scale", 0.85, "full_bare and resi 523+624 and name CA")
    cmd.color("orange", "full_bare and resi 523")
    cmd.color("red", "full_bare and resi 624")
    cmd.label("full_bare and resi 523 and name CA", '"N523 (CTLD)"')
    cmd.set("label_position", [2.5, 2.0, 0.0], "full_bare and resi 523 and name CA")
    cmd.label("full_bare and resi 624 and name CA", '"N624 (Sushi 4)"')
    cmd.set("label_position", [-4.0, 2.5, 0.0], "full_bare and resi 624 and name CA")

    for gobj in ("gg_medoid", "gt_medoid"):
        cmd.show("sticks", f"{gobj} and chain C+D+E+F+G+H+I+J+K+L+M+N and not hydrogens")
        cmd.show("spheres", f"{gobj} and chain L+M+N and name C4")
        cmd.set("sphere_scale", 0.65, f"{gobj} and chain L+M+N and name C4")
    cmd.util.cnc("gg_medoid or gt_medoid")
    cmd.color("grey72", "(gg_medoid or gt_medoid) and chain C+D+F+G+H+I+J+K and elem C")
    cmd.color("tv_green", "(gg_medoid or gt_medoid) and chain L and elem C")
    cmd.color("orange", "(gg_medoid or gt_medoid) and chain M and elem C")
    cmd.color("cyan", "gg_medoid and chain N and elem C")
    cmd.color("tv_red", "gt_medoid and chain N and elem C")
    cmd.color("magenta", "(gg_medoid or gt_medoid) and chain E and elem C")

    cmd.label("gt_medoid and chain L and name C4", '"Gal-L"')
    cmd.set("label_position", [5.0, -3.0, 0.0], "gt_medoid and chain L and name C4")
    cmd.label("gt_medoid and chain M and name C4", '"Gal-M (open 20/20)"')
    cmd.set("label_position", [-12.0, -3.5, 0.0], "gt_medoid and chain M and name C4")
    cmd.label("gt_medoid and chain N and name C4", '"Gal-N gt (canyon)"')
    cmd.set("label_position", [5.0, 0.0, 0.0], "gt_medoid and chain N and name C4")
    cmd.label("gg_medoid and chain N and name C4", '"Gal-N gg"')
    cmd.set("label_position", [5.0, 2.5, 0.0], "gg_medoid and chain N and name C4")

    cmd.zoom("full_bare and resi 435-751 or gt_medoid", 5)
    cmd.turn("y", 25)
    cmd.turn("x", -15)
    return _save_and_ray("w14_1_sushi3_5_canyon_and_gal_triad")


def render_2_cctri_intact_3gal_holo() -> tuple[Path, Path]:
    _init_scene()
    cmd.load(str(FULL_BARE_CIF), "full_bare")
    _shift_chain_a_to_uniprot("full_bare", 25)

    cmd.load(str(CCTRI_A3G3F_CIF), "af3_cctri")
    _shift_chain_a_to_uniprot("af3_cctri", 573)
    cmd.align("af3_cctri and chain A and resi 574-645 and name CA", "full_bare and chain A and resi 574-645 and name CA")

    cmd.load(str(MD_FINAL_PDB), "md_2p5ns")
    cmd.remove("md_2p5ns and resn HOH+WAT+OPC+NA+CL")
    _shift_chain_a_to_uniprot("md_2p5ns", 573)
    cmd.align("md_2p5ns and chain A and resi 574-645 and name CA", "full_bare and chain A and resi 574-645 and name CA")

    cmd.hide("everything")
    cmd.show("cartoon", "full_bare")
    cmd.color("grey88", "full_bare")
    cmd.color("palegreen", "full_bare and resi 574-645")
    cmd.color("lightblue", "full_bare and resi 646-751")
    cmd.set("cartoon_transparency", 0.55, "full_bare and not resi 574-755")

    cmd.show("cartoon", "af3_cctri and chain B+C+D")
    cmd.color("grey75", "af3_cctri and chain B+C+D")
    cmd.set("cartoon_transparency", 0.78, "af3_cctri")

    _style_cctri_trimer("md_2p5ns")
    cmd.show("sticks", "md_2p5ns and chain E+F+G+H+I+J+K+L+M+N+O+P and not hydrogens")
    cmd.util.cnc("md_2p5ns and chain E+F+G+H+I+J+K+L+M+N+O+P")
    cmd.color("grey75", "md_2p5ns and chain E+F+H+I+J+K+L+M and elem C")
    cmd.color("magenta", "md_2p5ns and chain G and elem C")
    cmd.color("tv_yellow", "md_2p5ns and chain N+O+P and elem C")

    cmd.show("sticks", "full_bare and resi 624 and not hydrogens")
    cmd.color("red", "full_bare and resi 624 and elem C")
    cmd.label("full_bare and resi 624 and name CA", '"N624"')
    cmd.set("label_position", [-3.0, 3.0, 0.0], "full_bare and resi 624 and name CA")

    cmd.show("sticks", "md_2p5ns and chain B+C+D and resi 69 and not hydrogens")
    cmd.color("hotpink", "md_2p5ns and chain B+C+D and resi 69 and elem C")
    cmd.distance("w181_chpi", "md_2p5ns and chain B+C+D and resi 69", "md_2p5ns and chain N+O+P", 4.5, mode=0)
    cmd.color("hotpink", "w181_chpi")
    cmd.hide("labels", "w181_chpi")

    cmd.distance(
        "gal_o34_hb",
        "md_2p5ns and chain B+C+D and resi 46+48+50+72 and (elem N+O)",
        "md_2p5ns and chain N+O+P and name O3+O4+O5+O6",
        3.5,
        mode=0,
    )
    cmd.color("tv_orange", "gal_o34_hb")
    cmd.hide("labels", "gal_o34_hb")

    cmd.label("md_2p5ns and chain N and name C4", '"Gal-L (100%)"')
    cmd.set("label_position", [-12.0, -5.0, 15.0], "md_2p5ns and chain N and name C4")
    cmd.label("md_2p5ns and chain O and name C4", '"Gal-M (100%)"')
    cmd.set("label_position", [12.0, -14.0, 20.0], "md_2p5ns and chain O and name C4")
    cmd.label("md_2p5ns and chain P and name C4", '"Gal-N (100%)"')
    cmd.set("label_position", [14.0, 10.0, 20.0], "md_2p5ns and chain P and name C4")
    cmd.label("md_2p5ns and chain D and resi 170 and name CA", '"CC-Tri (2.5ns f_3Gal=1.00)"')
    cmd.set("label_position", [-6.0, 8.0, 15.0], "md_2p5ns and chain D and resi 170 and name CA")

    cmd.zoom("md_2p5ns or (full_bare and resi 574-751)", 8)
    cmd.turn("y", -25)
    cmd.turn("x", 15)
    return _save_and_ray("w14_2_cctri_intact_3gal_holo")


def render_3_tear_vs_intact() -> tuple[Path, Path]:
    _init_scene()
    cmd.load(str(FULL_BARE_CIF), "fb_left")
    _shift_chain_a_to_uniprot("fb_left", 25)
    cmd.load(str(R144S_TORN_CIF), "r144s_torn")
    _shift_chain_a_to_uniprot("r144s_torn", 573)
    cmd.align("r144s_torn and chain A and resi 574-645 and name CA", "fb_left and chain A and resi 574-645 and name CA")

    cmd.load(str(FULL_BARE_CIF), "fb_right")
    _shift_chain_a_to_uniprot("fb_right", 25)
    cmd.load(str(CCTRI_A3G3F_CIF), "cctri_intact")
    _shift_chain_a_to_uniprot("cctri_intact", 573)
    cmd.align("cctri_intact and chain A and resi 574-645 and name CA", "fb_right and chain A and resi 574-645 and name CA")

    cmd.translate([115.0, 0.0, 0.0], "fb_right", camera=0)
    cmd.translate([115.0, 0.0, 0.0], "cctri_intact", camera=0)

    cmd.hide("everything")
    for fb in ("fb_left", "fb_right"):
        cmd.show("cartoon", f"{fb} and resi 520-760")
        cmd.color("grey85", fb)
        cmd.color("palegreen", f"{fb} and resi 574-645")

    cmd.show("cartoon", "r144s_torn and chain B+C+D")
    cmd.color("grey70", "r144s_torn and chain B+C+D")
    cmd.set("cartoon_transparency", 0.45, "r144s_torn")
    cmd.show("sticks", "r144s_torn and chain E+F+G+H+I+J+K+L+M+N+O+P and not hydrogens")
    cmd.color("orange", "r144s_torn and chain E+F+G+H+I+J+K+L+M+N+O+P and elem C")
    cmd.color("red", "r144s_torn and chain H+I+J+L and elem C")
    cmd.show(
        "spheres",
        "r144s_torn and ((chain H and name O6) or (chain J and name C1) or (chain I and name O4) or (chain L and name C1))",
    )
    cmd.set("sphere_scale", 0.75, "r144s_torn")
    cmd.distance("tear_HJ", "r144s_torn and chain H and name O6", "r144s_torn and chain J and name C1", 120.0, mode=0)
    cmd.distance("tear_IL", "r144s_torn and chain I and name O4", "r144s_torn and chain L and name C1", 120.0, mode=0)
    cmd.color("red", "tear_HJ")
    cmd.color("red", "tear_IL")
    cmd.hide("labels", "tear_HJ")
    cmd.hide("labels", "tear_IL")
    cmd.set("dash_width", 5.0, "tear_HJ")
    cmd.set("dash_width", 5.0, "tear_IL")
    cmd.label("r144s_torn and chain H and name O6", '"64.97 A TEAR"')
    cmd.set("label_position", [0.0, -3.0, 15.0], "r144s_torn and chain H and name O6")
    cmd.label("r144s_torn and chain I and name O4", '"59.66 A TEAR"')
    cmd.set("label_position", [0.0, -14.0, 15.0], "r144s_torn and chain I and name O4")
    com_l = cmd.centerofmass("r144s_torn")
    cmd.pseudoatom("lbl_torn", pos=[com_l[0], com_l[1] + 44.0, com_l[2]])
    cmd.hide("everything", "lbl_torn")
    cmd.label("lbl_torn", '"r144s_h8_gcn4 (TORN AF3)"')

    _style_cctri_trimer("cctri_intact")
    cmd.show("sticks", "cctri_intact and chain E+F+G+H+I+J+K+L+M+N+O+P and not hydrogens")
    cmd.color("tv_green", "cctri_intact and chain E+F+G+H+I+J+K+L+M+N+O+P and elem C")
    cmd.distance("intact_HJ", "cctri_intact and chain H and name O6", "cctri_intact and chain J and name C1", 3.0, mode=0)
    cmd.distance("intact_IL", "cctri_intact and chain I and name O4", "cctri_intact and chain L and name C1", 3.0, mode=0)
    cmd.color("tv_green", "intact_HJ")
    cmd.color("tv_green", "intact_IL")
    cmd.hide("labels", "intact_HJ")
    cmd.hide("labels", "intact_IL")
    cmd.label("cctri_intact and chain H and name O6", '"1.37 A INTACT"')
    cmd.set("label_position", [12.0, -12.0, 15.0], "cctri_intact and chain H and name O6")
    com_r = cmd.centerofmass("cctri_intact")
    cmd.pseudoatom("lbl_intact", pos=[com_r[0], com_r[1] + 44.0, com_r[2]])
    cmd.hide("everything", "lbl_intact")
    cmd.label("lbl_intact", '"n174a_h9_cctri (0 broken)"')

    cmd.zoom("all", 6)
    return _save_and_ray("w14_3_af3_glycan_tear_vs_intact_cctri")


def render_4_5state_specificity() -> tuple[Path, Path]:
    _init_scene()
    panels = [
        ("p1_a3g3f", CCTRI_A3G3F_CIF, 573, "574-645", [0.0, 0.0, 0.0], "A: N624-A3G3F (3/3 Gal, 0 clash)"),
        ("p2_iso1", CCTRI_ISO1_CIF, 573, "574-645", [130.0, 0.0, 0.0], "B: N624-A4G2F-Iso1 (2 Gal, clash=144)"),
        ("p3_a3g0f", CCTRI_A3G0F_CIF, 573, "574-645", [0.0, -110.0, 0.0], "C: N624-A3G0F (0/3 Gal)"),
        ("p4_n523", CCTRI_N523_CIF, 434, "435-573", [130.0, -110.0, 0.0], "D: N523-A3G3F (CTLD off-site warning)"),
    ]

    for tag, cif_p, offset, aln_rng, shift, title in panels:
        fb_tag = f"fb_{tag}"
        cmd.load(str(FULL_BARE_CIF), fb_tag)
        _shift_chain_a_to_uniprot(fb_tag, 25)
        cmd.load(str(cif_p), tag)
        _shift_chain_a_to_uniprot(tag, offset)
        cmd.align(f"{tag} and chain A and resi {aln_rng} and name CA", f"{fb_tag} and chain A and resi {aln_rng} and name CA")

        cmd.remove(f"{fb_tag} and not resi 435-755")
        cmd.translate(shift, fb_tag, camera=0)
        cmd.translate(shift, tag, camera=0)

        cmd.hide("everything", f"{fb_tag} or {tag}")
        cmd.show("cartoon", fb_tag)
        cmd.color("grey85", fb_tag)
        cmd.color("palegreen", f"{fb_tag} and resi 574-645")
        cmd.color("slate", f"{fb_tag} and resi 435-573")

        _style_cctri_trimer(tag)
        cmd.show("sticks", f"{tag} and not chain A+B+C+D and not hydrogens")
        cmd.color("cyan", f"{tag} and not chain A+B+C+D and elem C")
        cmd.color("magenta", f"{tag} and resn FUC and elem C")
        cmd.color("tv_yellow", f"{tag} and resn GAL and elem C")

        anchor_resi = "523" if tag == "p4_n523" else "624"
        cmd.show("sticks", f"{fb_tag} and resi {anchor_resi} and not hydrogens")
        cmd.color("orange" if anchor_resi == "523" else "red", f"{fb_tag} and resi {anchor_resi}")

        com = cmd.centerofmass(f"{fb_tag} or {tag}")
        cmd.pseudoatom(f"lbl_{tag}", pos=[com[0], com[1] + 42.0, com[2]])
        cmd.hide("everything", f"lbl_{tag}")
        cmd.label(f"lbl_{tag}", f'"{title}"')

        if tag == "p2_iso1":
            cmd.select(f"cl_{tag}", f"({tag} and chain B+C+D) within 3.0 of ({fb_tag} and not resi 574-685)")
            if cmd.count_atoms(f"cl_{tag}") > 0:
                cmd.show("spheres", f"cl_{tag}")
                cmd.color("red", f"cl_{tag}")
                cmd.set("sphere_scale", 0.55, f"cl_{tag}")

    cmd.zoom("all", 8)
    return _save_and_ray("w14_4_5state_specificity_proof")


def main() -> int:
    which = set(sys.argv[1:]) if len(sys.argv) > 1 else {"1", "2", "3", "4"}
    jobs = {
        "1": render_1_sushi_canyon_and_triad,
        "2": render_2_cctri_intact_3gal_holo,
        "3": render_3_tear_vs_intact,
        "4": render_4_5state_specificity,
    }
    renders = [fn() for k, fn in sorted(jobs.items()) if k in which]
    for pse_p, png_p in renders:
        print(f"RENDERED: pse={pse_p} ({pse_p.stat().st_size} B) png={png_p} ({png_p.stat().st_size} B)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
