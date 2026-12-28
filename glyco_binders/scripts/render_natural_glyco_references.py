#!/usr/bin/env python3
"""Render 5 experimental natural glycoprotein-binder PyMOL sessions (.pse + .png),
with optional --af3-dir overlay for 01 (3U4E), 02 (4FQC), and 04 (3SGK/3SGJ).
"""
from pathlib import Path
import argparse
import csv
import glob
import os
import sys
from pymol import cmd

REF_DIR = str(Path(__file__).resolve().parents[2] / "glyco_binders/references/natural_glycoprotein_binders")
OUT_DIR = str(Path(__file__).resolve().parents[2] / "glyco_binders/results/natural_glyco_references")


def setup_pub_style():
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("ray_shadow", 0)
    cmd.set("ambient", 0.45)
    cmd.set("direct", 0.65)
    cmd.set("specular", 0.2)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_loop_radius", 0.22)
    cmd.set("stick_radius", 0.20)
    cmd.set("sphere_scale", 0.55)
    cmd.set("antialias", 2)
    cmd.set("depth_cue", 0)
    cmd.set("orthoscopic", 1)
    cmd.set("dash_gap", 0.25)
    cmd.set("dash_width", 2.5)


def style_snfg_glycan(sel):
    cmd.show("sticks", f"({sel}) and not hydrogens")
    cmd.color("marine", f"({sel}) and resn NAG+NDG")
    cmd.color("firebrick", f"({sel}) and resn FUC+FUL")
    cmd.color("forest", f"({sel}) and resn BMA+MAN")
    cmd.color("gold", f"({sel}) and resn GAL+GLA")
    cmd.color("purple", f"({sel}) and resn SIA+SLB")
    cmd.util.cnc(sel)
    cmd.set("stick_radius", 0.22, sel)


def find_af3_cif(af3_dir, key):
    if not af3_dir or not os.path.isdir(af3_dir):
        return None
    pats = [
        os.path.join(af3_dir, key.upper(), "*s102*", "*model.cif"),
        os.path.join(af3_dir, key.upper(), "*", "*model.cif"),
        os.path.join(af3_dir, f"*{key.lower()}*s102*model.cif"),
        os.path.join(af3_dir, f"*{key.lower()}*model.cif"),
        os.path.join(af3_dir, f"*{key.upper()}*model.cif"),
    ]
    for p in pats:
        hits = sorted(glob.glob(p))
        if hits:
            return hits[0]
    return None


def overlay_af3(af3_cif, obj_name, align_mobile, align_target):
    if not af3_cif or not os.path.exists(af3_cif):
        return False
    cmd.load(af3_cif, obj_name)
    cmd.align(f"{obj_name} and ({align_mobile}) and name CA", f"({align_target}) and name CA")
    cmd.hide("everything", obj_name)
    cmd.show("cartoon", f"{obj_name} and polymer.protein")
    cmd.set_color("af3_magenta", [0.85, 0.25, 0.65])
    cmd.color("af3_magenta", f"{obj_name} and polymer.protein")
    cmd.set("cartoon_transparency", 0.45, obj_name)
    cmd.show("sticks", f"{obj_name} and not polymer.protein and not resn HOH and not hydrogens")
    cmd.color("hotpink", f"{obj_name} and not polymer.protein")
    cmd.util.cnc(f"{obj_name} and not polymer.protein")
    print(f"AF3_OVERLAY_APPLIED: {obj_name} <- {os.path.basename(af3_cif)}")
    return True


def render_01_3u4e(out_dir, af3_dir=None):
    cmd.reinitialize()
    setup_pub_style()
    cmd.load(f"{REF_DIR}/3U4E.cif", "raw")
    cmd.extract("pg9_heavy", "raw and chain H")
    cmd.extract("pg9_light", "raw and chain L")
    cmd.extract("v1v2_gp120", "raw and chain G")
    cmd.extract("glycan_N160", "raw and chain C")
    cmd.extract("glycan_N156", "raw and chain D")
    cmd.delete("raw")

    cmd.hide("everything")
    cmd.set_color("pg9_teal", [0.08, 0.56, 0.62])
    cmd.set_color("pg9_slate", [0.32, 0.46, 0.80])
    cmd.show("cartoon", "pg9_heavy or pg9_light or v1v2_gp120")
    cmd.color("pg9_teal", "pg9_heavy")
    cmd.color("pg9_slate", "pg9_light")
    cmd.color("forest", "v1v2_gp120")

    style_snfg_glycan("glycan_N160")
    style_snfg_glycan("glycan_N156")

    h_clamps = "pg9_heavy and resi 100+100B+100G+100H+100J+100K+100O+100P+100R"
    l_clamps = "pg9_light and resi 31+32+50"
    cmd.show("sticks", f"({h_clamps} or {l_clamps}) and sidechain and not hydrogens")
    cmd.color("orange", f"{h_clamps} or {l_clamps}")
    cmd.util.cnc(f"{h_clamps} or {l_clamps}")

    # Highlight V1/V2 N156 & N160 Asn anchors
    cmd.show("sticks", "v1v2_gp120 and resi 156+160 and sidechain and not hydrogens")
    cmd.color("red", "v1v2_gp120 and resi 156+160")

    af3_cif = find_af3_cif(af3_dir, "3u4e")
    if af3_cif:
        overlay_af3(af3_cif, "af3_3U4E", "(chain H and resi 1-115) or (chain L and resi 1-108)", "(pg9_heavy and resi 1-115) or (pg9_light and resi 1-108)")

    focus = "v1v2_gp120 or glycan_N160 or glycan_N156 or (pg9_heavy and resi 1-115) or (pg9_light and resi 1-108)"
    cmd.orient(focus)
    cmd.turn("y", 25)
    cmd.turn("x", -15)
    cmd.zoom(focus, buffer=2.5)
    cmd.save(os.path.join(out_dir, "01_3U4E_PG9_V1V2_Xray_vs_AF3.pse"))
    cmd.png(os.path.join(out_dir, "01_3U4E_PG9_V1V2_Xray_vs_AF3.png"), width=1400, height=1000, dpi=180, ray=1)


def render_02_4fqc(out_dir, af3_dir=None):
    cmd.reinitialize()
    setup_pub_style()
    cmd.load(f"{REF_DIR}/4FQC.cif", "raw")
    cmd.symexp("sym", "raw", "raw and chain H+L", 10.0)

    paratope = "raw and chain H and resi 31+33+52+53+56+57+58+59+96+97+99+100J+100K+100L+100M+100N+100O"
    best_mate = None
    best_cnt = 0
    for obj in cmd.get_object_list():
        if obj.startswith("sym"):
            cnt = cmd.count_atoms(f"({obj} and chain A) within 4.5 of ({paratope})")
            if cnt > best_cnt:
                best_cnt = cnt
                best_mate = obj
    if not best_mate:
        raise RuntimeError("4FQC symmetry-mate glycan near PGT121 paratope not found")

    cmd.extract("pgt121_heavy", "raw and chain H")
    cmd.extract("pgt121_light", "raw and chain L")
    cmd.extract("complex_glycan_sym", f"{best_mate} and chain A")
    for obj in list(cmd.get_object_list()):
        if obj.startswith("sym") or obj == "raw":
            cmd.delete(obj)

    cmd.hide("everything")
    cmd.set_color("pgt_teal", [0.08, 0.56, 0.62])
    cmd.set_color("pgt_slate", [0.32, 0.46, 0.80])
    cmd.show("cartoon", "pgt121_heavy or pgt121_light")
    cmd.color("pgt_teal", "pgt121_heavy")
    cmd.color("pgt_slate", "pgt121_light")

    style_snfg_glycan("complex_glycan_sym")

    h_sel = "pgt121_heavy and resi 31+33+52+53+56+57+58+59+96+97+99+100J+100K+100L+100M+100N+100O"
    l_sel = "pgt121_light and resi 95A"
    cmd.show("sticks", f"({h_sel} or {l_sel}) and sidechain and not hydrogens")
    cmd.color("orange", f"{h_sel} or {l_sel}")
    cmd.util.cnc(f"{h_sel} or {l_sel}")

    af3_cif = find_af3_cif(af3_dir, "4fqc")
    if af3_cif:
        overlay_af3(af3_cif, "af3_4FQC", "(chain H and resi 1-118) or (chain L and resi 1-108)", "(pgt121_heavy and resi 1-118) or (pgt121_light and resi 1-108)")

    focus = "complex_glycan_sym or (pgt121_heavy and resi 1-118) or (pgt121_light and resi 1-108)"
    cmd.orient(focus)
    cmd.turn("y", -20)
    cmd.turn("x", 15)
    cmd.zoom(focus, buffer=2.5)
    cmd.save(os.path.join(out_dir, "02_4FQC_PGT121_complex_glycan_Xray_vs_AF3.pse"))
    cmd.png(os.path.join(out_dir, "02_4FQC_PGT121_complex_glycan_Xray_vs_AF3.png"), width=1400, height=1000, dpi=180, ray=1)


def render_03_env_pockets(out_dir):
    cmd.reinitialize()
    setup_pub_style()
    cmd.set("ignore_case", 0)

    specs = [
        ("4TVP", "4TVP.cif", "PGT122", "chain H or chain L", [0.08, 0.56, 0.62], ["chain T", "chain C"], "resi 332+137"),
        ("5T3Z", "5T3Z.cif", "10-1074", "chain H or chain L", [0.24, 0.44, 0.82], ["chain S", "chain R", "chain J"], "resi 332+301+156"),
        ("9Q09", "9Q09.cif", "PGT121_EM", "chain h or chain l", [0.48, 0.28, 0.78], ["chain w", "chain Q"], "resi 332+137"),
    ]

    grp_names = []
    for idx, (tag, cif, ab_name, ab_sel, ab_rgb, gly_sels, asn_sel) in enumerate(specs):
        cmd.load(f"{REF_DIR}/{cif}", f"raw_{tag}")
        if idx > 0:
            cmd.align(f"raw_{tag} and chain G and name CA", "4TVP_gp120 and name CA")
        cmd.extract(f"{tag}_gp120", f"raw_{tag} and chain G")
        cmd.extract(f"{tag}_{ab_name}", f"raw_{tag} and ({ab_sel})")
        gly_union = " or ".join(f"({s})" for s in gly_sels)
        cmd.extract(f"{tag}_glycans", f"raw_{tag} and ({gly_union})")
        cmd.delete(f"raw_{tag}")
        grp_names.append((tag, ab_name, ab_rgb, asn_sel))

    cmd.hide("everything")
    for tag, ab_name, ab_rgb, asn_sel in grp_names:
        cmd.show("cartoon", f"{tag}_gp120 or {tag}_{ab_name}")
        cmd.color("forest", f"{tag}_gp120")
        cmd.set_color(f"col_{tag}", ab_rgb)
        cmd.color(f"col_{tag}", f"{tag}_{ab_name}")
        cmd.show("sticks", f"{tag}_gp120 and {asn_sel} and sidechain and not hydrogens")
        cmd.color("red", f"{tag}_gp120 and {asn_sel}")
        style_snfg_glycan(f"{tag}_glycans")
        iface = f"byres ({tag}_{ab_name} within 4.5 of {tag}_glycans)"
        cmd.show("sticks", f"({iface}) and sidechain and not hydrogens")
        cmd.color("orange", iface)
        cmd.util.cnc(iface)

    # Orient on 4TVP N332 pocket, then space 5T3Z (+90 A) and 9Q09 (+180 A) with zero overlap
    focus_4tvp = "4TVP_glycans or (4TVP_gp120 and resi 130-145+295-340) or (4TVP_PGT122 within 16 of 4TVP_glycans)"
    cmd.orient(focus_4tvp)
    cmd.turn("y", -30)
    cmd.turn("x", 15)
    cmd.translate([90.0, 0.0, 0.0], "5T3Z_gp120 or 5T3Z_10-1074 or 5T3Z_glycans", camera=1)
    cmd.translate([180.0, 0.0, 0.0], "9Q09_gp120 or 9Q09_PGT121_EM or 9Q09_glycans", camera=1)

    focus_all = (
        "4TVP_glycans or (4TVP_PGT122 within 14 of 4TVP_glycans) or (4TVP_gp120 and resi 130-145+295-340) or "
        "5T3Z_glycans or (5T3Z_10-1074 within 14 of 5T3Z_glycans) or (5T3Z_gp120 and resi 150-165+295-340) or "
        "9Q09_glycans or (9Q09_PGT121_EM within 14 of 9Q09_glycans) or (9Q09_gp120 and resi 130-145+295-340)"
    )
    cmd.zoom(focus_all, buffer=4.0)
    cmd.save(os.path.join(out_dir, "03_Env_trimers_4TVP_5T3Z_9Q09_N332_pockets.pse"))
    cmd.png(os.path.join(out_dir, "03_Env_trimers_4TVP_5T3Z_9Q09_N332_pockets.png"), width=1400, height=1000, dpi=180, ray=1)


def render_04_cd16a_switch(out_dir, af3_dir=None):
    cmd.reinitialize()
    setup_pub_style()
    cmd.load(f"{REF_DIR}/3SGK.cif", "raw_k")
    cmd.load(f"{REF_DIR}/3SGJ.cif", "raw_j")
    cmd.align("raw_j and chain C and name CA", "raw_k and chain C and name CA")

    cmd.extract("cd16a_3SGK", "raw_k and chain C")
    cmd.extract("fc_3SGK", "raw_k and (chain A or chain B)")
    cmd.extract("glycan_cd16a_N162_3SGK", "raw_k and chain F")
    cmd.extract("glycan_fc_N297_3SGK", "raw_k and chain D")
    cmd.extract("glycan_fc_N297_3SGJ_fuc", "raw_j and chain D")
    cmd.delete("raw_k or raw_j")

    cmd.hide("everything")
    cmd.show("cartoon", "cd16a_3SGK or fc_3SGK")
    cmd.color("forest", "cd16a_3SGK")
    cmd.set_color("fc_wheat", [0.92, 0.84, 0.72])
    cmd.color("fc_wheat", "fc_3SGK")

    # Key Fc GLN295 + CD16a ASN162
    cmd.show("sticks", "fc_3SGK and chain A and resi 295+297 and sidechain and not hydrogens")
    cmd.color("orange", "fc_3SGK and chain A and resi 295+297")
    cmd.show("sticks", "cd16a_3SGK and resi 162 and sidechain and not hydrogens")
    cmd.color("orange", "cd16a_3SGK and resi 162")

    # 3SGK productive glycan-glycan bridge
    style_snfg_glycan("glycan_cd16a_N162_3SGK")
    style_snfg_glycan("glycan_fc_N297_3SGK")

    # 3SGJ fucosylated N297 glycan in faint salmon sticks + FUC8 in huge RED spheres!
    cmd.show("sticks", "glycan_fc_N297_3SGJ_fuc and not hydrogens")
    cmd.color("salmon", "glycan_fc_N297_3SGJ_fuc")
    cmd.show("spheres", "glycan_fc_N297_3SGJ_fuc and resi 8 and resn FUC and not hydrogens")
    cmd.color("red", "glycan_fc_N297_3SGJ_fuc and resi 8 and resn FUC")
    cmd.set("sphere_scale", 0.65, "glycan_fc_N297_3SGJ_fuc and resi 8")

    # Highlight 3SGK/F/4 MAN4 (the clashed residue) in yellow-orange sticks/spheres
    cmd.show("spheres", "glycan_cd16a_N162_3SGK and resi 4 and name O6")
    cmd.color("yellow", "glycan_cd16a_N162_3SGK and resi 4 and name O6")
    cmd.distance("clash_1p17A", "glycan_fc_N297_3SGJ_fuc and resi 8 and name C4", "glycan_cd16a_N162_3SGK and resi 4 and name O6")
    cmd.color("red", "clash_1p17A")

    af3_cif = find_af3_cif(af3_dir, "3sgk") or find_af3_cif(af3_dir, "3sgj")
    if af3_cif:
        overlay_af3(af3_cif, "af3_CD16a_Fc", "chain C", "cd16a_3SGK")

    focus = "glycan_cd16a_N162_3SGK or glycan_fc_N297_3SGK or (glycan_fc_N297_3SGJ_fuc and resi 1-3+8) or (fc_3SGK and chain A and resi 293-301) or (cd16a_3SGK and resi 155-168)"
    cmd.orient(focus)
    cmd.turn("y", 25)
    cmd.turn("x", -10)
    cmd.zoom(focus, buffer=3.0)
    cmd.save(os.path.join(out_dir, "04_3SGK_vs_3SGJ_CD16a_fucose_switch_Xray_vs_AF3.pse"))
    cmd.png(os.path.join(out_dir, "04_3SGK_vs_3SGJ_CD16a_fucose_switch_Xray_vs_AF3.png"), width=1400, height=1000, dpi=180, ray=1)


def render_05_5vu0(out_dir):
    cmd.reinitialize()
    setup_pub_style()
    cmd.load(f"{REF_DIR}/3SGK.cif", "ref_k")
    cmd.load(f"{REF_DIR}/3SGJ.cif", "ref_j")
    cmd.load(f"{REF_DIR}/5VU0.cif", "raw_5vu0")
    cmd.align("ref_j and chain C and name CA", "ref_k and chain C and name CA")
    cmd.align("raw_5vu0 and chain C and name CA", "ref_k and chain C and name CA")

    cmd.extract("cd16a_5VU0", "raw_5vu0 and chain C and polymer.protein")
    cmd.extract("cd16a_C_NAG201_202", "raw_5vu0 and chain C and resi 201+202")
    cmd.extract("fc_5VU0", "raw_5vu0 and (chain A or chain B) and polymer.protein")
    cmd.extract("fc_glycan_D_5VU0", "raw_5vu0 and chain D")
    cmd.extract("fc_glycan_E_5VU0", "raw_5vu0 and chain E")
    cmd.extract("fuc8_clash_zone_ref", "ref_j and chain D and resi 8 and resn FUC")
    cmd.delete("ref_k or ref_j or raw_5vu0")

    cmd.hide("everything")
    cmd.show("cartoon", "cd16a_5VU0 or fc_5VU0")
    cmd.color("forest", "cd16a_5VU0")
    cmd.set_color("fc_wheat", [0.92, 0.84, 0.72])
    cmd.color("fc_wheat", "fc_5VU0")

    style_snfg_glycan("fc_glycan_D_5VU0")
    style_snfg_glycan("fc_glycan_E_5VU0")
    cmd.show("sticks", "cd16a_C_NAG201_202 and not hydrogens")
    cmd.color("cyan", "cd16a_C_NAG201_202")
    cmd.util.cnc("cd16a_C_NAG201_202")
    cmd.set("stick_radius", 0.25, "cd16a_C_NAG201_202")

    # Show 3SGJ FUC8 clash zone as semi-transparent red ghost spheres for reference
    cmd.show("spheres", "fuc8_clash_zone_ref and not hydrogens")
    cmd.color("red", "fuc8_clash_zone_ref")
    cmd.set("sphere_transparency", 0.65, "fuc8_clash_zone_ref")
    cmd.set("sphere_scale", 0.55, "fuc8_clash_zone_ref")

    cmd.show("sticks", "cd16a_5VU0 and resi 162 and sidechain and not hydrogens")
    cmd.color("orange", "cd16a_5VU0 and resi 162")
    cmd.show("sticks", "fc_5VU0 and chain A and resi 295+297 and sidechain and not hydrogens")
    cmd.color("orange", "fc_5VU0 and chain A and resi 295+297")

    focus = "cd16a_C_NAG201_202 or fc_glycan_D_5VU0 or fuc8_clash_zone_ref or (cd16a_5VU0 and resi 155-168) or (fc_5VU0 and chain A and resi 293-302)"
    cmd.orient(focus)
    cmd.turn("y", 25)
    cmd.turn("x", -10)
    cmd.zoom(focus, buffer=3.0)
    cmd.save(os.path.join(out_dir, "05_5VU0_CD16a_Man5_Fc.pse"))
    cmd.png(os.path.join(out_dir, "05_5VU0_CD16a_Man5_Fc.png"), width=1400, height=1000, dpi=180, ray=1)


def write_summary_tsv(out_dir):
    rows = [
        ("01_3U4E_PG9_V1V2_Xray_vs_AF3", "PG9 Fab + V1V2 N156/N160 glycans (CDRH3 beta-strand + sulfated Tyr clamp)", "X-ray 2.185 A; H/100..100R & L/31,32,50 highlighted"),
        ("02_4FQC_PGT121_complex_glycan_Xray_vs_AF3", "PGT121 Fab + P212121 symmetry-mate complex sialylated N-glycan", "X-ray 2.400 A; crystal-contact copy stripped cleanly"),
        ("03_Env_trimers_4TVP_5T3Z_9Q09_N332_pockets", "Side-by-side N332 glycan pockets: 4TVP (PGT122) | 5T3Z (10-1074) | 9Q09 (PGT121 EM)", "X-ray 3.1/3.5 A + Cryo-EM 3.23 A"),
        ("04_3SGK_vs_3SGJ_CD16a_fucose_switch_Xray_vs_AF3", "CD16a N162 Man5 <-> Fc N297 fucose switch (3SGK vs 3SGJ FUC8 clash)", "3SGJ FUC8 clashes 1.17 A into 3SGK F:MAN4"),
        ("05_5VU0_CD16a_Man5_Fc", "5VU0 afucosylated G1 Fc + CD16a C:NAG201 avoiding fucose clash zone", "X-ray 2.26 A; red ghost marks 3SGJ FUC8 zone"),
    ]
    with open(os.path.join(out_dir, "summary.tsv"), "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["design_id", "role", "metrics"])
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--af3-dir", default=os.environ.get("NAT_AF3_DIR"), help="Optional directory containing AF3 benchmark CIFs for overlay")
    parser.add_argument("--out-dir", default=OUT_DIR)
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    args, _ = parser.parse_known_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    render_01_3u4e(args.out_dir, args.af3_dir)
    render_02_4fqc(args.out_dir, args.af3_dir)
    render_03_env_pockets(args.out_dir)
    render_04_cd16a_switch(args.out_dir, args.af3_dir)
    render_05_5vu0(args.out_dir)
    write_summary_tsv(args.out_dir)
    print("DONE_NATURAL_GLYCO_RENDERS:", args.out_dir)


if __name__ == "__main__":
    main()
