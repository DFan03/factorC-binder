#!/usr/bin/env python3
"""Build clean, ZERO-His-tag PyMOL `.pse` sessions showing binders on N624-A3G3F
and the Factor C protein underneath.

Every object is enabled by default on open, N624 N-glycosylation covalent bonds
are explicitly bonded and verified <= 2.2 A, and all protein chains are verified
free of poly-His tags (`HHHH` / `HHHHHH`).

Usage:
    pymol-python scripts/render_holo_nglycan_pses.py
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "holo_top_runners_nglycan_2026-12-01"
FULL_BARE_CIF = REPO_ROOT / "glyco_binders" / "results" / "wave12_milestone2_staging" / "full_bare_model.cif"
W16B_IN = REPO_ROOT / "glyco_binders" / "runs" / "wave16b_render_inputs"
W14D_IN = REPO_ROOT / "glyco_binders" / "runs" / "wave14d_render_inputs"

# Canonical AF3 N624-A3G3F covalent linkage topology (chain A ASN 624 -> E..P)
A3G3F_LINKS: tuple[tuple[str, str, str, str], ...] = (
    ("E", "C1", "A", "ND2"),
    ("F", "C1", "E", "O4"),
    ("G", "C1", "E", "O6"),
    ("H", "C1", "F", "O4"),
    ("I", "C1", "H", "O3"),
    ("J", "C1", "H", "O6"),
    ("K", "C1", "I", "O2"),
    ("L", "C1", "I", "O4"),
    ("M", "C1", "J", "O2"),
    ("N", "C1", "K", "O4"),
    ("O", "C1", "L", "O4"),
    ("P", "C1", "M", "O4"),
)

SUGAR_RESNS = "NAG+BMA+MAN+GAL+FUC"
GLYCAN_CHAINS_SEL = "chain E+F+G+H+I+J+K+L+M+N+O+P"
BINDER_CHAINS: tuple[str, ...] = ("B", "C", "D")

# Conserved Gal-3C pocket motif offsets relative to "IALDF" (0-based index i)
GAL3C_MOTIF = "IALDF"
CANONICAL_GAL3C_OFFSETS: dict[str, int] = {
    "H158": 13,
    "N160": 15,
    "R162": 17,
    "N174": 29,
    "W181": 36,
    "E184": 39,
}


def find_canonical_gal3c_pocket_resis(seqs: dict[str, str]) -> dict[str, dict[str, int]]:
    """Locate 1-based residue indices of canonical Gal-3C pocket residues per binder chain."""
    out: dict[str, dict[str, int]] = {}
    for ch in BINDER_CHAINS:
        seq = seqs.get(ch, "")
        idx = seq.find(GAL3C_MOTIF)
        if idx < 0:
            continue
        found: dict[str, int] = {}
        if idx - 1 >= 0 and seq[idx - 1] == "R":
            found["R144"] = idx  # 1-based index of (idx - 1)
        for label, offset in CANONICAL_GAL3C_OFFSETS.items():
            pos = idx + offset
            if 0 <= pos < len(seq):
                found[label] = pos + 1
        if found:
            out[ch] = found
    return out


@dataclass(frozen=True)
class RenderTarget:
    pse_name: str
    cif_path: Path
    label: str
    notes: str


DEFAULT_TARGETS: tuple[RenderTarget, ...] = (
    RenderTarget(
        pse_name="01_mini_gal3_104_m01_h7_on_N624_A3G3F.pse",
        cif_path=W16B_IN / "w16b_16a_104_m01_h7_cctri_pos_n624_a3g3f_s202_seed-202_sample-4_model.cif",
        label="16A 104_m01_h7 trimer",
        notes="Wave 16b Phase A winner | 3/3 Gal, 3/3 CH-pi, 0 core-Fuc, 0 full994 clash",
    ),
    RenderTarget(
        pse_name="02_mini_gal3_104_m01_h9_on_N624_A3G3F.pse",
        cif_path=W16B_IN / "w16b_16a_104_m01_h9_cctri_pos_n624_a3g3f_s101_seed-101_sample-0_model.cif",
        label="16A 104_m01_h9 trimer",
        notes="Wave 16b Phase A winner | 3/3 Gal, 3/3 CH-pi, 0 core-Fuc, 0 full994 clash",
    ),
    RenderTarget(
        pse_name="03_mini_gal3_94_m01_h9_on_N624_A3G3F.pse",
        cif_path=W16B_IN / "w16b_16a_94_m01_h9_cctri_pos_n624_a3g3f_s101_seed-101_sample-3_model.cif",
        label="16A 94_m01_h9 trimer",
        notes="Wave 16b Phase A winner | 3/3 Gal, 3/3 CH-pi, 0 core-Fuc, 0 full994 clash",
    ),
    RenderTarget(
        pse_name="04_mini_gal3_74_m02_h9_on_N624_A3G3F.pse",
        cif_path=W16B_IN / "w16b_16a_74_m02_h9_cctri_pos_n624_a3g3f_s202_seed-202_sample-4_model.cif",
        label="16A 74_m02_h9 trimer",
        notes="Wave 16b Phase A winner | 3/3 Gal, 3/3 CH-pi, 0 core-Fuc, 0 full994 clash",
    ),
    RenderTarget(
        pse_name="05_mini_gal3_64_m02_on_N624_A3G3F.pse",
        cif_path=W16B_IN / "w16_16a_cterm_n174a_w16_16a_cterm_n174a_64_generated_m02_cctri_pos_n624_a3g3f_seed-20291601_sample-2_model.cif",
        label="16A 64_m02 trimer",
        notes="Wave 16 intact winner (seed-20291601_sample-2) | 3/3 Gal, 3/3 CH-pi, 0 core-Fuc",
    ),
    RenderTarget(
        pse_name="06_full_gal3c_n174a_h9_on_N624_A3G3F.pse",
        cif_path=W14D_IN / "w14c_tb_gal3_n174a_h9_cctri_pos_n624_a3g3f_seed-104_sample-0_model.cif",
        label="Full Gal3C N174A H9 trimer",
        notes="Wave 14c full-size Gal3C-N174A-H9 reference (+ctl; note CTLD clash on intact Factor C)",
    ),
)


def parse_cif_chains_and_bonds(cif_path: Path) -> tuple[dict[str, str], float]:
    """Return chain sequences (1-letter) and max A3G3F covalent bond distance (A)."""
    aa3_to_1 = {
        "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
        "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
        "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
        "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    }
    cols: list[str] = []
    chain_res: dict[str, dict[int, str]] = {}
    pts: dict[tuple[str, str], tuple[float, float, float]] = {}

    with cif_path.open() as fh:
        for line in fh:
            if line.startswith("_atom_site."):
                cols.append(line.strip())
            elif line.startswith(("ATOM", "HETATM")):
                row = dict(zip(cols, line.split()))
                ch = row.get("_atom_site.auth_asym_id", row.get("_atom_site.label_asym_id", ""))
                comp = row.get("_atom_site.label_comp_id", "")
                atom = row.get("_atom_site.label_atom_id", "")
                seq_s = row.get("_atom_site.auth_seq_id", row.get("_atom_site.label_seq_id", "0"))
                if comp in aa3_to_1 and seq_s.isdigit():
                    chain_res.setdefault(ch, {})[int(seq_s)] = aa3_to_1[comp]
                if ch == "A" and seq_s == "51" and atom == "ND2":
                    pts[("A", "ND2")] = (
                        float(row["_atom_site.Cartn_x"]),
                        float(row["_atom_site.Cartn_y"]),
                        float(row["_atom_site.Cartn_z"]),
                    )
                elif ch in set("EFGHIJKLMNOP") and atom in {"C1", "O2", "O3", "O4", "O6"}:
                    pts[(ch, atom)] = (
                        float(row["_atom_site.Cartn_x"]),
                        float(row["_atom_site.Cartn_y"]),
                        float(row["_atom_site.Cartn_z"]),
                    )

    seqs = {
        ch: "".join(res_map[k] for k in sorted(res_map))
        for ch, res_map in chain_res.items()
    }
    max_bond = max(
        math.dist(pts[(c1, a1)], pts[(c2, a2)])
        for c1, a1, c2, a2 in A3G3F_LINKS
    )
    return seqs, max_bond


def check_no_histag(seqs: dict[str, str]) -> list[str]:
    """Return any chain IDs containing a poly-His motif (>=4 consecutive H)."""
    return [ch for ch, s in sorted(seqs.items()) if "HHHH" in s]


def render_single_pse(target: RenderTarget, out_dir: Path, full_bare_cif: Path = FULL_BARE_CIF) -> dict[str, object]:
    """Build and verify one PyMOL `.pse` session with N-glycan + Factor C below + 0 His-tag."""
    from pymol import cmd

    if not target.cif_path.exists():
        raise FileNotFoundError(f"Missing holo CIF: {target.cif_path}")
    if not full_bare_cif.exists():
        raise FileNotFoundError(f"Missing full994 CIF: {full_bare_cif}")

    seqs, max_bond = parse_cif_chains_and_bonds(target.cif_path)
    his_chains = check_no_histag(seqs)
    if his_chains:
        raise ValueError(f"{target.pse_name}: His-tag detected in chains {his_chains}")
    if max_bond > 2.2:
        raise ValueError(f"{target.pse_name}: Broken glycan bond ({max_bond:.2f} A > 2.2 A)")

    cmd.reinitialize()
    cmd.bg_color("white")
    cmd.set("antialias", 1)
    cmd.set("depth_cue", 0)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_side_chain_helper", 1)
    cmd.set("stick_radius", 0.18)
    cmd.set("label_size", 14)
    cmd.set("label_color", "black")
    cmd.set("label_outline_color", "white")
    cmd.set("label_bg_color", "white")
    cmd.set("label_bg_transparency", 0.20)
    cmd.set("float_labels", 1)

    # 1. Load intact 994-aa Factor C underneath (UniProt P28175 numbering: +25)
    cmd.load(str(full_bare_cif), "factorC_full994_below")
    cmd.alter("factorC_full994_below and chain A", "resi=str(int(resi)+25)")
    cmd.sort("factorC_full994_below")

    # 2. Load AF3 holo complex, shift chain A (+573 -> UniProt 574-751, N51 -> N624), align on Sushi 4
    cmd.load(str(target.cif_path), "_raw_holo")
    cmd.alter("_raw_holo and chain A", "resi=str(int(resi)+573)")
    cmd.sort("_raw_holo")
    cmd.align(
        "_raw_holo and chain A and resi 574-645 and name CA",
        "factorC_full994_below and chain A and resi 574-645 and name CA",
    )

    # Split into clean ON-by-default layers, keeping chain A + glycans together so N624-ND2 -> NAG-C1 bond renders
    cmd.create("factorC_sushi45_N624_glycan", "_raw_holo and (chain A or chain E+F+G+H+I+J+K+L+M+N+O+P)")
    cmd.create("binder_trimer", "_raw_holo and chain B+C+D")
    cmd.delete("_raw_holo")

    # Explicitly bond N624 ND2 -> NAG E C1 and all 11 glycosidic linkages if not already drawn
    for c1, a1, c2, a2 in A3G3F_LINKS:
        r2 = " and resi 624" if c2 == "A" else ""
        sel1 = f"factorC_sushi45_N624_glycan and chain {c1} and name {a1}"
        sel2 = f"factorC_sushi45_N624_glycan and chain {c2}{r2} and name {a2}"
        try:
            cmd.bond(sel1, sel2)
        except Exception:
            pass

    cmd.hide("everything")

    # Style 1: Intact 994-aa Factor C protein below (ON by default, translucent context)
    cmd.show("cartoon", "factorC_full994_below")
    cmd.color("grey88", "factorC_full994_below")
    cmd.color("slate", "factorC_full994_below and resi 435-573")           # CTLD
    cmd.color("palegreen", "factorC_full994_below and resi 574-645")       # Sushi 4
    cmd.color("lightblue", "factorC_full994_below and resi 646-751")       # Sushi 5
    cmd.set("cartoon_transparency", 0.65, "factorC_full994_below")

    # Style 2: Sushi 4-5 target below glycan + N624 Asn + A3G3F 12-sugar glycan
    cmd.show("cartoon", "factorC_sushi45_N624_glycan and chain A")
    cmd.color("slate", "factorC_sushi45_N624_glycan and chain A")
    cmd.show("surface", "factorC_sushi45_N624_glycan and chain A")
    cmd.color("grey85", "factorC_sushi45_N624_glycan and chain A")
    cmd.set("transparency", 0.78, "factorC_sushi45_N624_glycan")

    cmd.show("sticks", "factorC_sushi45_N624_glycan and chain A and resi 624 and not hydrogens")
    cmd.color("tv_orange", "factorC_sushi45_N624_glycan and chain A and resi 624 and elem C")
    cmd.util.cnc("factorC_sushi45_N624_glycan and chain A and resi 624")
    cmd.label("factorC_sushi45_N624_glycan and chain A and resi 624 and name CA", '"N624"')

    gly_sel = "factorC_sushi45_N624_glycan and chain E+F+G+H+I+J+K+L+M+N+O+P"
    cmd.show("sticks", f"{gly_sel} and not hydrogens")
    cmd.util.cnc(gly_sel)
    # Stem GlcNAcs + Man core in cyan / palegreen
    cmd.color("cyan", "factorC_sushi45_N624_glycan and chain E+F+K+L+M and elem C")
    cmd.color("palegreen", "factorC_sushi45_N624_glycan and chain H+I+J and elem C")
    # Core fucose in bright red
    cmd.color("tv_red", "factorC_sushi45_N624_glycan and chain G and elem C")
    # 3 terminal Galactoses in bright gold/yellow with slightly thicker sticks
    cmd.color("gold", "factorC_sushi45_N624_glycan and chain N+O+P and elem C")
    cmd.set("stick_radius", 0.22, "factorC_sushi45_N624_glycan and chain N+O+P")
    cmd.label("factorC_sushi45_N624_glycan and chain N and name C4", '"Gal-1"')
    cmd.label("factorC_sushi45_N624_glycan and chain O and name C4", '"Gal-2"')
    cmd.label("factorC_sushi45_N624_glycan and chain P and name C4", '"Gal-3"')

    # Style 3: Binder trimer (chains B, C, D) in vibrant distinct colors + full side-chain sticks & polar H-bonds
    cmd.show("cartoon", "binder_trimer")
    cmd.color("teal", "binder_trimer and chain B")
    cmd.color("marine", "binder_trimer and chain C")
    cmd.color("purple", "binder_trimer and chain D")

    # 3a. Coiled-coil trimerization interface (inter-chain residues within 4.5 A: a/d core + e/g salt bridges)
    cc_iface_sel = (
        "(byres ((binder_trimer and chain B) within 4.5 of (binder_trimer and chain C+D)))"
        " or (byres ((binder_trimer and chain C) within 4.5 of (binder_trimer and chain B+D)))"
        " or (byres ((binder_trimer and chain D) within 4.5 of (binder_trimer and chain B+C)))"
    )
    cmd.select("sel_trimer_interface", cc_iface_sel)
    if cmd.count_atoms("sel_trimer_interface") > 0:
        cmd.show("sticks", "sel_trimer_interface and (sidechain or name CA) and not hydrogens")
        cmd.color("palegreen", "sel_trimer_interface and resn ALA+VAL+LEU+ILE+MET+PHE+TRP+TYR and elem C")
        cmd.color("lightorange", "sel_trimer_interface and resn ARG+LYS+ASP+GLU+GLN+ASN+SER+THR+HIS and elem C")
        cmd.util.cnc("sel_trimer_interface")

    # 3b. Glycan-binding pocket (within 4.5 A of N-glycan + canonical Gal-3C pocket motif residues)
    pocket_prox_sel = f"byres (binder_trimer within 4.5 of (factorC_sushi45_N624_glycan and {GLYCAN_CHAINS_SEL}))"
    canon_map = find_canonical_gal3c_pocket_resis(seqs)
    canon_terms = [
        f"(binder_trimer and chain {ch} and resi {'+'.join(str(r) for r in sorted(set(rmap.values())))})"
        for ch, rmap in sorted(canon_map.items())
        if rmap
    ]
    pocket_sel = f"({pocket_prox_sel}) or ({' or '.join(canon_terms)})" if canon_terms else pocket_prox_sel
    cmd.select("sel_glycan_pocket", pocket_sel)
    if cmd.count_atoms("sel_glycan_pocket") > 0:
        cmd.show("sticks", "sel_glycan_pocket and (sidechain or name CA) and not hydrogens")
        cmd.color("wheat", "sel_glycan_pocket and elem C")
        cmd.color("hotpink", "sel_glycan_pocket and resn TRP+TYR and elem C")
        cmd.util.cnc("sel_glycan_pocket")

    # 3c. Dashed polar H-bond contacts (yellow: binder<->glycan, magenta: inter-chain coiled-coil)
    created_hbonds: list[str] = []
    hbond_specs = (
        ("hbonds_binder_glycan", "binder_trimer", f"factorC_sushi45_N624_glycan and {GLYCAN_CHAINS_SEL}", "yellow"),
        ("hbonds_trimer_BC", "binder_trimer and chain B", "binder_trimer and chain C", "magenta"),
        ("hbonds_trimer_BD", "binder_trimer and chain B", "binder_trimer and chain D", "magenta"),
        ("hbonds_trimer_CD", "binder_trimer and chain C", "binder_trimer and chain D", "magenta"),
    )
    for hb_name, sel1, sel2, dash_col in hbond_specs:
        dist_val = cmd.distance(hb_name, sel1, sel2, 3.5, mode=2)
        has_contacts = (float(dist_val) > 0.0) if isinstance(dist_val, (int, float)) else True
        if has_contacts:
            cmd.color(dash_col, hb_name)
            cmd.set("dash_color", dash_col, hb_name)
            cmd.set("dash_width", 2.5, hb_name)
            cmd.set("dash_gap", 0.25, hb_name)
            cmd.hide("labels", hb_name)
            created_hbonds.append(hb_name)
        else:
            cmd.delete(hb_name)

    # Ensure ALL molecular and H-bond objects are explicitly enabled
    for obj in ("factorC_full994_below", "factorC_sushi45_N624_glycan", "binder_trimer", *created_hbonds):
        cmd.enable(obj)

    cmd.zoom("binder_trimer or factorC_sushi45_N624_glycan", 6.0)
    cmd.turn("y", -20)
    cmd.turn("x", 15)
    cmd.deselect()

    out_dir.mkdir(parents=True, exist_ok=True)
    pse_path = out_dir / target.pse_name
    cmd.save(str(pse_path))

    # Programmatic reload verification
    cmd.reinitialize()
    cmd.load(str(pse_path))
    enabled_objs = set(cmd.get_names("objects", enabled_only=1))
    sugar_atoms_enabled = cmd.count_atoms(f"enabled and resn {SUGAR_RESNS}")
    prot_below_enabled = (
        "factorC_full994_below" in enabled_objs
        and "factorC_sushi45_N624_glycan" in enabled_objs
        and cmd.count_atoms("factorC_full994_below and name CA") == 994
    )
    binder_sidechain_sticks = cmd.count_atoms("binder_trimer and rep sticks and sidechain and not hydrogens")
    hbond_objects = sorted(obj for obj in enabled_objs if obj.startswith("hbonds_"))
    n_his = 0
    for obj in cmd.get_object_list():
        for ch in cmd.get_chains(obj):
            fa = cmd.get_fastastr(f"{obj} and chain {ch}")
            seq = "".join(fa.splitlines()[1:]) if fa else ""
            if "HHHH" in seq:
                n_his += 1

    if n_his != 0:
        raise RuntimeError(f"Verification failed: {pse_path} has His-tag!")
    if sugar_atoms_enabled <= 0:
        raise RuntimeError(f"Verification failed: {pse_path} has 0 enabled sugar atoms!")
    if not prot_below_enabled:
        raise RuntimeError(f"Verification failed: {pse_path} missing enabled Factor C below!")
    if binder_sidechain_sticks <= 0:
        raise RuntimeError(f"Verification failed: {pse_path} has 0 visible binder side-chain stick atoms!")
    missing_hbonds = [hb for hb in created_hbonds if hb not in enabled_objs]
    if missing_hbonds or not hbond_objects:
        raise RuntimeError(f"Verification failed: {pse_path} missing enabled H-bond objects ({missing_hbonds})!")

    return {
        "pse_name": target.pse_name,
        "pse_path": str(pse_path),
        "label": target.label,
        "notes": target.notes,
        "max_bond_A": round(max_bond, 3),
        "his_chains": n_his,
        "sugars_enabled": sugar_atoms_enabled,
        "protein_below_enabled": prot_below_enabled,
        "binder_sidechain_sticks": binder_sidechain_sticks,
        "hbond_objects": hbond_objects,
        "enabled_objects": sorted(enabled_objs),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    import pymol
    pymol.finish_launching(["pymol", "-cq"])

    results = []
    for target in DEFAULT_TARGETS:
        res = render_single_pse(target, args.out_dir)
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
        "Fresh Holo N-Glycosylated PyMOL Sessions (ZERO His-tag, N624-A3G3F + Factor C Below)",
        "======================================================================================",
        "",
        "Every session opens with ALL molecular and H-bond objects enabled by default:",
        "  - binder_trimer             : Chains B/C/D (teal, marine, purple);",
        "                                 - Glycan pocket sticks (within 4.5 A + canonical Gal-3C W181/H158/N160/R162/N174/E184/R144):",
        "                                   hotpink Trp/Tyr CH-pi + wheat polar pocket side chains",
        "                                 - Coiled-coil trimer interface sticks (inter-chain <= 4.5 A):",
        "                                   palegreen hydrophobic a/d core + lightorange e/g salt bridges",
        "  - hbonds_binder_glycan      : Yellow dashed polar H-bonds (<= 3.5 A) between binder and N-glycan",
        "  - hbonds_trimer_BC/BD/CD    : Magenta dashed inter-chain polar contacts (<= 3.5 A) across coiled-coil trimer",
        "  - factorC_sushi45_N624_glycan: Sushi 4-5 (slate cartoon + light surface), N624 (orange sticks),",
        "                                 N-linked A3G3F 12-sugar glycan (cyan GlcNAc, palegreen Man,",
        "                                 red core-Fuc, bright gold 3x terminal Gal sticks)",
        "  - factorC_full994_below     : Intact 994-aa Factor C below (translucent context cartoon)",
        "",
        "Verified Files:",
    ]
    for r in results:
        lines.append(
            f"  - {r['pse_name']} | {r['label']} | {r['notes']} | "
            f"his={r['his_chains']}, sugars_enabled={r['sugars_enabled']}, "
            f"sidechain_sticks={r['binder_sidechain_sticks']}, "
            f"hbonds={','.join(r['hbond_objects'])}, max_bond={r['max_bond_A']}A"
        )
    readme.write_text("\n".join(lines) + "\n")
    print(f"Wrote {readme}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
