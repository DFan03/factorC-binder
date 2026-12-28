#!/usr/bin/env python3
"""Render Move 3 Branch A (comp1 composites on full994 Factor C) PyMOL sessions (.pse + .png + summary.tsv)."""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

from pymol import cmd

BASE_DIR = Path(__file__).resolve().parents[2] / "glyco_binders/results/wave12_move3_branchA"
CIF_DIR = BASE_DIR / "cifs"
OUT_DIR = BASE_DIR / "pymol"

CASES = [
    {
        "stem": "01_optc_composite_029_m02_n624_vs_bare",
        "cand_id": "optc_composite_029_m02",
        "role": "#1 Track 4A Scaffold (Apo 91.72, 2xHD PASS 0.20/0.12)",
        "n624_cif": "optc_composite_029_m02_full994_n624_s101_model.cif",
        "bare_cif": "optc_composite_029_m02_full994_bare_s101_model.cif",
        "n624_note": "Cys/N-term (1..39), min gly 82.3 A",
        "bare_note": "Sushi5 (629..719), bare ipTM 0.16",
    },
    {
        "stem": "02_optc_composite_025_rd02_n624_vs_bare",
        "cand_id": "optc_composite_025_rd02",
        "role": "Clean Track 4B Swap (Apo 86.65, 2xHD PASS 0.21/0.14)",
        "n624_cif": "optc_composite_025_rd02_full994_n624_s101_model.cif",
        "bare_cif": "optc_composite_025_rd02_full994_bare_s101_model.cif",
        "n624_note": "LCCL (309..394), min gly 40.6 A",
        "bare_note": "EGF/LCCL/CTLD (301..532), bare ipTM 0.12",
    },
    {
        "stem": "03_optc_composite_029_rd01_n624_vs_bare",
        "cand_id": "optc_composite_029_rd01",
        "role": "Closest Glycan Approach (22.7 A on Sushi5, 2xHD FAIL 0.36/0.34)",
        "n624_cif": "optc_composite_029_rd01_full994_n624_s101_model.cif",
        "bare_cif": "optc_composite_029_rd01_full994_bare_s101_model.cif",
        "n624_note": "Sushi5 (631..719), min gly 22.7 A",
        "bare_note": "Sushi5 (632..719), bare ipTM 0.28",
    },
    {
        "stem": "04_optc_composite_025_rd01_n624_vs_bare",
        "cand_id": "optc_composite_025_rd01",
        "role": "Off-Target / B-Chain Trap & 2xHD FAIL (0.51/0.43) Comparison",
        "n624_cif": "optc_composite_025_rd01_full994_n624_s102_model.cif",
        "bare_cif": "optc_composite_025_rd01_full994_bare_s101_model.cif",
        "n624_note": "B-chain/SP (732..957), min gly 67.6 A",
        "bare_note": "B-chain/SP (733..957), bare ipTM 0.20",
    },
]


def setup_pub_style() -> None:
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
    cmd.set("antialias", 2)
    cmd.set("depth_cue", 0)
    cmd.set("orthoscopic", 1)


def style_snfg_glycan(sel: str) -> None:
    cmd.show("sticks", f"({sel}) and not hydrogens")
    cmd.color("marine", f"({sel}) and resn NAG+NDG")
    cmd.color("firebrick", f"({sel}) and resn FUC+FUL")
    cmd.color("forest", f"({sel}) and resn BMA+MAN")
    cmd.color("gold", f"({sel}) and resn GAL+GLA")
    cmd.color("purple", f"({sel}) and resn SIA+SLB")
    cmd.util.cnc(sel)
    cmd.set("stick_radius", 0.24, sel)


def render_case(case: dict[str, str]) -> dict[str, str]:
    cmd.reinitialize()
    setup_pub_style()

    n624_path = CIF_DIR / case["n624_cif"]
    bare_path = CIF_DIR / case["bare_cif"]

    cmd.load(str(n624_path), "n624_raw")
    cmd.extract("fc_enzyme", "n624_raw and chain A")
    cmd.extract("n624_glycan", "n624_raw and not chain A and not chain B")
    cmd.extract("binder_n624", "n624_raw and chain B")
    cmd.delete("n624_raw")

    cmd.load(str(bare_path), "bare_raw")
    cmd.align("bare_raw and chain A and resi 549-726 and name CA", "fc_enzyme and resi 549-726 and name CA")
    cmd.extract("binder_bare", "bare_raw and chain B")
    cmd.delete("bare_raw")

    cmd.hide("everything")
    cmd.show("cartoon", "fc_enzyme or binder_n624 or binder_bare")

    # Factor C domains (mature 994-aa numbering: N523=498, N624=599)
    cmd.color("grey85", "fc_enzyme")
    cmd.color("wheat", "fc_enzyme and resi 401-548")       # CTLD
    cmd.color("forest", "fc_enzyme and resi 549-611")      # Sushi 4 (contains N624=599)
    cmd.color("palegreen", "fc_enzyme and resi 612-726")   # Sushi 5
    cmd.color("lightblue", "fc_enzyme and resi 727-994")  # B-chain / SP

    # Highlight N624 site (mature resi 599)
    cmd.show("sticks", "fc_enzyme and resi 599 and not hydrogens")
    cmd.color("red", "fc_enzyme and resi 599")
    cmd.show("spheres", "fc_enzyme and resi 599 and name ND2")
    cmd.set("sphere_scale", 0.55, "fc_enzyme and resi 599 and name ND2")

    # Glycan A3G3F in SNFG
    style_snfg_glycan("n624_glycan")

    # Binders: n624 (crisp marine) vs bare (semi-transparent orange)
    cmd.set_color("binder_blue", [0.06, 0.42, 0.78])
    cmd.set_color("bare_orange", [0.92, 0.48, 0.14])
    cmd.color("binder_blue", "binder_n624")
    cmd.color("bare_orange", "binder_bare")
    cmd.set("cartoon_transparency", 0.45, "binder_bare")

    # Focus view showing Sushi4-5 + N624 glycan + both binder poses
    focus = "fc_enzyme and resi 549-726 or n624_glycan or binder_n624 or binder_bare"
    cmd.orient(focus)
    cmd.turn("y", 20)
    cmd.turn("x", -10)
    cmd.zoom(focus, buffer=4.0)

    pse_path = OUT_DIR / f"{case['stem']}.pse"
    png_path = OUT_DIR / f"{case['stem']}.png"
    cmd.save(str(pse_path))
    cmd.png(str(png_path), width=1400, height=1000, dpi=180, ray=1)
    return {
        "name": case["stem"],
        "cand_id": case["cand_id"],
        "role": case["role"],
        "n624_pose": case["n624_note"],
        "bare_pose": case["bare_note"],
        "pse": pse_path.name,
        "png": png_path.name,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = [render_case(c) for c in CASES]
    tsv_path = OUT_DIR / "summary.tsv"
    with tsv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"RENDERED {len(rows)} PSE+PNG files to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
