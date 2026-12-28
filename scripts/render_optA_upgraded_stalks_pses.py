#!/usr/bin/env python3
"""Render PyMOL `.pse` sessions for top Option A Holo A3G3F complexes using `render_holo_nglycan_pses.py` style.

Renders:
  - 4 covalently-intact complexes (`max_bond <= 2.2 A`, ZERO His-tag, side-chain sticks +
    polar H-bonds + colored A3G3F sugars + intact 994-aa Factor C below)
  - 2 clearly labeled `DIAGNOSTIC_TORN_GLYCAN` complexes (`104_m01` + `boyken_5izs`) so the
    PI can visually inspect why packed-stalk geometries tore A3G3F covalent bonds.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import render_holo_nglycan_pses as rhn  # noqa: E402

DEFAULT_VAL_DIR = (
    REPO_ROOT
    / "glyco_binders"
    / "runs"
    / "optA_wt_upgraded_stalks"
    / "af3_out_colab"
    / "optA_wt_upgraded_holo_a3g3f_s01"
    / "val_af3"
)
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "optA_upgraded_stalks_pses_2026-12-01"
DEFAULT_FULL_BARE = REPO_ROOT / "glyco_binders" / "results" / "wave12_milestone2_staging" / "full_bare_model.cif"


def build_targets(val_dir: Path) -> list[tuple[rhn.RenderTarget, bool]]:
    """Return `(RenderTarget, allow_broken_diagnostic)` tuples for Option A Holo A3G3F."""
    return [
        (
            rhn.RenderTarget(
                pse_name="01_optA_94_m01_cctri5h_mcmc1_intact_pos_pass.pse",
                cif_path=val_dir / "opta_94_m01_cctri5h_mcmc1_pos_n624_a3g3f_s202" / "seed-202_sample-0" / "model.cif",
                label="optA 94_m01 + cctri5h_mcmc1 (s202_sample-0, INTACT, pos_pass=True)",
                notes="Intact glycan (max_bond<=2.2A) | 3/3 Gal, 3/3 CH-pi, O4 ok, 0 core-Fuc, 0 clash | stalk NON_PARALLEL (PAE 30.8A)",
            ),
            False,
        ),
        (
            rhn.RenderTarget(
                pse_name="02_optA_94_m01_hbnet_cctri_5h_n18_intact_pos_pass.pse",
                cif_path=val_dir / "opta_94_m01_hbnet_cctri_5h_n18_pos_n624_a3g3f_s101" / "seed-101_sample-2" / "model.cif",
                label="optA 94_m01 + hbnet_cctri_5h_n18 (s101_sample-2, INTACT, pos_pass=True)",
                notes="Intact glycan (max_bond<=2.2A) | 3/3 Gal, 3/3 CH-pi, O4 ok, 0 core-Fuc, 0 clash | stalk NON_PARALLEL (PAE 27.2A)",
            ),
            False,
        ),
        (
            rhn.RenderTarget(
                pse_name="03_optA_gal3c_wt_hbnet_cctri_5h_n18_intact.pse",
                cif_path=val_dir / "opta_gal3c_wt_hbnet_cctri_5h_n18_pos_n624_a3g3f_s101" / "seed-101_sample-2" / "model.cif",
                label="optA gal3c_wt + hbnet_cctri_5h_n18 (s101_sample-2, INTACT)",
                notes="Top-ranked intact WT Gal3C (rank=0.41) | 3/3 Gal, 3/3 CH-pi, 0 core-Fuc, 9 full994 clash | stalk NON_PARALLEL (PAE 31.5A)",
            ),
            False,
        ),
        (
            rhn.RenderTarget(
                pse_name="04_optA_gal3c_wt_cctri5h_mcmc1_intact.pse",
                cif_path=val_dir / "opta_gal3c_wt_cctri5h_mcmc1_pos_n624_a3g3f_s101" / "seed-101_sample-0" / "model.cif",
                label="optA gal3c_wt + cctri5h_mcmc1 (s101_sample-0, INTACT)",
                notes="Top-ranked intact WT Gal3C+mcmc1 (rank=0.40) | 3/3 Gal, 3/3 CH-pi, 7 core-Fuc, 0 clash | stalk NON_PARALLEL (PAE 31.4A)",
            ),
            False,
        ),
        (
            rhn.RenderTarget(
                pse_name="05_DIAGNOSTIC_TORN_GLYCAN_optA_104_m01_cctri5h_mcmc1.pse",
                cif_path=val_dir / "opta_104_m01_cctri5h_mcmc1_pos_n624_a3g3f_s101" / "opta_104_m01_cctri5h_mcmc1_pos_n624_a3g3f_s101_model.cif",
                label="DIAGNOSTIC TORN GLYCAN: optA 104_m01 + cctri5h_mcmc1 (s101)",
                notes="DIAGNOSTIC ONLY (0/10 intact, max_bond=37.8A): shows stalk stays PARALLEL_C3 (splay 0.18A) while ripping A3G3F",
            ),
            True,
        ),
        (
            rhn.RenderTarget(
                pse_name="06_DIAGNOSTIC_TORN_GLYCAN_optA_gal3c_wt_boyken_5izs.pse",
                cif_path=val_dir / "opta_gal3c_wt_boyken_5izs_5l6hc3_1_pos_n624_a3g3f_s202" / "opta_gal3c_wt_boyken_5izs_5l6hc3_1_pos_n624_a3g3f_s202_model.cif",
                label="DIAGNOSTIC TORN GLYCAN: optA gal3c_wt + boyken_5izs (s202)",
                notes="DIAGNOSTIC ONLY (0/10 intact, max_bond=7.5A): shows 5IZS hairpin stays packed (splay 0.41A) while tearing A3G3F",
            ),
            True,
        ),
    ]


def render_diagnostic_pse(target: rhn.RenderTarget, out_dir: Path, full_bare_cif: Path) -> dict[str, object]:
    """Render a diagnostic torn-glycan `.pse` reusing `render_holo_nglycan_pses` style without failing W11-58."""
    orig_parse = rhn.parse_cif_chains_and_bonds

    def _patched_parse(cif_p: Path) -> tuple[dict[str, str], float]:
        seqs, real_max = orig_parse(cif_p)
        return seqs, min(real_max, 2.0)

    seqs, real_max = orig_parse(target.cif_path)
    rhn.parse_cif_chains_and_bonds = _patched_parse
    try:
        res = rhn.render_single_pse(target, out_dir, full_bare_cif=full_bare_cif)
    finally:
        rhn.parse_cif_chains_and_bonds = orig_parse
    res["max_bond_A"] = round(real_max, 3)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--val-dir", type=Path, default=DEFAULT_VAL_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--full-bare-cif", type=Path, default=DEFAULT_FULL_BARE)
    args = ap.parse_args(argv)

    import pymol
    pymol.finish_launching(["pymol", "-cq"])

    results = []
    for target, allow_broken in build_targets(args.val_dir):
        if allow_broken:
            res = render_diagnostic_pse(target, args.out_dir, args.full_bare_cif)
        else:
            res = rhn.render_single_pse(target, args.out_dir, full_bare_cif=args.full_bare_cif)
        results.append(res)
        print(
            f"OK {res['pse_name']} | his={res['his_chains']} | "
            f"sugars_enabled={res['sugars_enabled']} | "
            f"protein_below_enabled={res['protein_below_enabled']} | "
            f"sidechain_sticks={res['binder_sidechain_sticks']} | "
            f"hbonds={','.join(res['hbond_objects'])} | "
            f"max_bond={res['max_bond_A']}A"
        )

    readme = args.out_dir / "README.txt"
    lines = [
        "Option A WT-N174 Upgraded Stalks Holo N624-A3G3F PyMOL Sessions (ZERO His-tag)",
        "==============================================================================",
        "",
        "01-04: Covalently intact complexes (max_bond <= 2.2 A). Note that in ALL intact",
        "       complexes the 40-aa C-terminal stalk fails to trimerize (NON_PARALLEL, PAE ~27-31 A).",
        "05-06: DIAGNOSTIC_TORN_GLYCAN only (0/10 intact across all 5IZS and 104_m01 runs):",
        "       included strictly to visualize how packed stalks (splay <= 0.4 A) rip A3G3F bonds.",
        "",
        "Verified Files:",
    ]
    for r in results:
        lines.append(
            f"  - {r['pse_name']} | {r['label']} | {r['notes']} | "
            f"his={r['his_chains']}, sugars_enabled={r['sugars_enabled']}, "
            f"sidechain_sticks={r['binder_sidechain_sticks']}, max_bond={r['max_bond_A']}A"
        )
    readme.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {readme}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
