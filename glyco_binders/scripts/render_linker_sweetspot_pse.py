#!/usr/bin/env python3
"""Render publication-grade PyMOL `.pse` for a Linker Bisect sweet-spot winner (runs on `work`)."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence


def render_sweetspot_pse(
    *,
    cif_path: Path,
    out_pse: Path,
    head_len: int,
    linker_len: int,
    stalk_len: int,
    topology: str = "head_n_stalk_c",
    n624_resi: int = 76,
    out_png: Path | None = None,
) -> dict[str, str]:
    """Render `.pse` (and optional `.png`) on relaxed holo A3G3F trimer CIF."""
    from pymol import cmd  # noqa: PLC0415

    cmd.reinitialize()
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

    cmd.load(str(cif_path), "raw")
    cmd.extract("sushi4", "raw and chain A")
    cmd.extract("a3g3f", "raw and resn NAG+BMA+MAN+GAL+FUC+GLA")
    cmd.extract("binder_B", "raw and chain B")
    cmd.extract("binder_C", "raw and chain C")
    cmd.extract("binder_D", "raw and chain D")
    cmd.delete("raw")

    cmd.hide("everything")
    cmd.show("cartoon", "sushi4 or binder_B or binder_C or binder_D")

    # Sushi 4 target + N624 anchor
    cmd.color("palecyan", "sushi4")
    cmd.show("sticks", f"sushi4 and resi {int(n624_resi)} and not hydrogens")
    cmd.util.cnc(f"sushi4 and resi {int(n624_resi)}")

    # A3G3F glycan sticks
    cmd.show("sticks", "a3g3f and not hydrogens")
    cmd.color("brightorange", "a3g3f")
    cmd.color("gold", "a3g3f and resn GAL+GLA")
    cmd.util.cnc("a3g3f")
    cmd.set("stick_radius", 0.24, "a3g3f")

    if topology == "head_n_stalk_c":
        h_rng = f"1-{int(head_len)}"
        l_rng = f"{int(head_len) + 1}-{int(head_len) + int(linker_len)}"
        s_rng = f"{int(head_len) + int(linker_len) + 1}-{int(head_len) + int(linker_len) + int(stalk_len)}"
    elif topology == "stalk_n_head_c":
        s_rng = f"1-{int(stalk_len)}"
        l_rng = f"{int(stalk_len) + 1}-{int(stalk_len) + int(linker_len)}"
        h_rng = f"{int(stalk_len) + int(linker_len) + 1}-{int(stalk_len) + int(linker_len) + int(head_len)}"
    else:
        raise ValueError(f"Unsupported topology {topology!r}")

    palette = {
        "binder_B": ("marine", "slate"),
        "binder_C": ("forest", "tv_green"),
        "binder_D": ("deeppurple", "violet"),
    }
    for obj, (h_col, s_col) in palette.items():
        cmd.color(h_col, f"{obj} and resi {h_rng}")
        cmd.color("wheat", f"{obj} and resi {l_rng}")
        cmd.color(s_col, f"{obj} and resi {s_rng}")

    # Gal pocket side chains & H-bonds
    cmd.select(
        "gal_pocket_sc",
        "byres ((binder_B or binder_C or binder_D) within 4.2 of (a3g3f and resn GAL+GLA))",
    )
    cmd.show("sticks", "gal_pocket_sc and not hydrogens and not name C+N+O")
    cmd.util.cnc("gal_pocket_sc")

    cmd.distance(
        "hb_gal",
        "(binder_B or binder_C or binder_D) and (elem N+O)",
        "(a3g3f and resn GAL+GLA) and (elem N+O)",
        cutoff=3.5,
        mode=2,
    )
    cmd.hide("labels", "hb_gal")
    cmd.color("yellow", "hb_gal")
    cmd.deselect()

    cmd.orient("sushi4 or a3g3f or binder_B or binder_C or binder_D")
    cmd.turn("y", 22.0)
    cmd.turn("x", -12.0)
    cmd.zoom("sushi4 or a3g3f or binder_B or binder_C or binder_D", buffer=5.0, complete=1)

    out_pse.parent.mkdir(parents=True, exist_ok=True)
    cmd.save(str(out_pse))
    res = {"pse": str(out_pse)}
    if out_png is not None:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        cmd.png(str(out_png), width=1400, height=1050, dpi=180, ray=1)
        res["png"] = str(out_png)
    return res


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render PyMOL .pse for linker bisect winner.")
    ap.add_argument("--cif", type=Path, required=True)
    ap.add_argument("--out-pse", type=Path, required=True)
    ap.add_argument("--out-png", type=Path, default=None)
    ap.add_argument("--head-len", type=int, required=True)
    ap.add_argument("--linker-len", type=int, required=True)
    ap.add_argument("--stalk-len", type=int, required=True)
    ap.add_argument("--topology", type=str, default="head_n_stalk_c")
    ap.add_argument("--n624-resi", type=int, default=76)
    args = ap.parse_args(list(argv) if argv is not None else None)

    res = render_sweetspot_pse(
        cif_path=args.cif,
        out_pse=args.out_pse,
        out_png=args.out_png,
        head_len=args.head_len,
        linker_len=args.linker_len,
        stalk_len=args.stalk_len,
        topology=args.topology,
        n624_resi=args.n624_resi,
    )
    print(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
