#!/usr/bin/env python3
"""Render His6-tagged N624 design, control, and whole-enzyme PyMOL .pse sessions (Stage 6b).

Run under PyMOL Python (`QT_QPA_PLATFORM=offscreen <DATA_ROOT>/miniforge3/envs/pymol/bin/python`):
  python scripts/pymol/render_histag_pse.py --run RUN_DIR --enzyme FULL_BARE_CIF

Generates for every pick in RUN_DIR/winner_manifest.tsv:
  1. RUN_DIR/design_pse/<name>.pse       (+ summary.tsv with `name, design_id, ...`)
  2. RUN_DIR/control_pse/<name>-ctl.pse  (+ summary.tsv with `name, parent_name, ...`)
  3. RUN_DIR/whole_enzyme_pse/<name>.pse (+ 10-col summary.tsv with `name, design_id, ...`)
Intact His6 + linker tag segments are styled in `tv_orange` cartoon with `HIS` sidechain sticks.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
from pymol import cmd

SITE = 624
EPITOPE = [574, 575, 598, 599, 622, 623, 624, 625, 626, 627, 628]
HOTSPOTS = "598+599+622+623+624+626+627+628"
CUT = 5.0
POLAR = 3.5

AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return R, t, rmsd minimizing ||P @ R.T + t - Q|| across rows."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = float(np.sign(np.linalg.det(Vt.T @ U.T)))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    t = qc - R @ pc
    rmsd = float(np.sqrt(((P @ R.T + t - Q) ** 2).sum(1).mean()))
    return R, t, rmsd


def match_offset(sub_seq: str, enz_seq: str) -> int:
    """Return unique 0-based start of sub_seq inside enz_seq."""
    i = enz_seq.find(sub_seq)
    if i < 0 or enz_seq.find(sub_seq, i + 1) >= 0:
        raise ValueError(f"Subunit sequence (len={len(sub_seq)}) not found uniquely in enzyme")
    return i


def _style_tag_segment(obj_sel: str, tag_resi: str) -> None:
    """Color the retained linker + His6 tag segment in tv_orange cartoon with HIS sidechain sticks."""
    if not tag_resi:
        return
    tsel = f"({obj_sel}) and resi {tag_resi}"
    hsel = f"({tsel}) and resn HIS and not elem H"
    cmd.color("tv_orange", tsel)
    if cmd.count_atoms(hsel) > 0:
        cmd.show("sticks", hsel)
        cmd.set("stick_radius", 0.14, hsel)
        cmd.color("tv_orange", f"({hsel}) and elem C")
        cmd.util.cnc(hsel)


def render_design_pse(pdb_path: Path, row: dict[str, str], out_dir: Path) -> dict[str, object]:
    """Render cropped Sushi4 + His-tagged binder complex PSE with tv_orange tag highlight."""
    name = row["name"]
    design_id = row["design_id"]
    tag_resi = row["tag_resi_pymol"]

    cmd.reinitialize()
    cmd.bg_color("white")
    cmd.load(str(pdb_path), "cx")
    if cmd.count_atoms(f"chain A and resi {SITE} and resn ASN and name CA") != 1:
        cas = sorted({int(a.resi): AA3.get(a.resn, "X") for a in cmd.get_model("chain A and name CA").atom}.items())
        seq = "".join(aa for _, aa in cas)
        idx = seq.find("CTTNGT")
        assert idx != -1, f"{name}: CTTNGT sequon not found in chain A"
        offset = SITE - cas[idx + 3][0]
        if offset:
            cmd.alter("chain A", f"resi=str(int(resi)+({offset}))")
            cmd.sort()
    assert cmd.count_atoms(f"chain A and resi {SITE} and resn ASN and name CA") == 1

    cmd.hide("everything", "cx")
    cmd.show("cartoon", "cx")
    cmd.color("forest", "chain A")
    cmd.color("marine", "chain B")
    cmd.select("tif", f"byres (chain A within {CUT} of chain B)")
    cmd.select("bif", f"byres (chain B within {CUT} of chain A)")
    cmd.color("palegreen", "tif")
    cmd.color("lightblue", "bif")
    cmd.show("sticks", "(tif or bif) and not hydrogens")
    cmd.set("stick_radius", 0.12)
    cmd.util.cnc("cx")

    _style_tag_segment("cx and chain B", tag_resi)

    cmd.select("site", f"chain A and resi {SITE} and resn ASN")
    cmd.show("sticks", "site")
    cmd.set("stick_radius", 0.25, "site")
    cmd.color("red", "site and elem C")
    cmd.show("spheres", "site and elem N+O")
    cmd.set("sphere_scale", 0.35, "site")
    cmd.label("site and name CA", '"N%s (glycan site)" % resi')
    cmd.set("label_size", 22)
    cmd.set("label_color", "black")

    cmd.distance("polar", "chain A and (elem N+O)", "chain B and (elem N+O)", POLAR, mode=0)
    n_pol = len(cmd.find_pairs("chain A and (elem N+O)", "chain B and (elem N+O)", cutoff=POLAR))
    cmd.hide("labels", "polar")
    cmd.color("yellow", "polar")
    cmd.set("dash_width", 3)
    cmd.set("dash_gap", 0.25)

    ti = cmd.count_atoms("tif and name CA")
    bi = cmd.count_atoms("bif and name CA")
    ep = cmd.count_atoms("tif and name CA and resi " + "+".join(map(str, EPITOPE)))
    has_sc = cmd.count_atoms("chain B and not name N+CA+C+O+CB+H*") > 0
    cmd.select("sitecont", "byres ((site and not name N+CA+C+O+H*) around 4.5 and chain B and not elem H)")
    n_site = cmd.count_atoms("sitecont and name CA") if cmd.count_atoms("sitecont") else 0
    n_bnd = cmd.count_atoms("chain B and name CA")

    cmd.orient("chain B or tif or site")
    cmd.zoom("chain B or tif or site", 8)
    cmd.set("ray_opaque_background", 1)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("antialias", 2)
    cmd.deselect()
    cmd.save(str(out_dir / f"{name}.pse"))

    return {
        "name": name,
        "design_id": design_id,
        "binder_len": n_bnd,
        "target_interface_res": ti,
        "binder_interface_res": bi,
        "epitope_res_in_interface": ep,
        "binder_res_within_4.5A_of_N624": n_site,
        "polar_contacts_le3.5A": round(n_pol),
        "binder_sidechains": "yes" if has_sc else "backbone-only",
    }


def render_control_pse(
    parent_pdb: Path, ctl_cif: Path, row: dict[str, str], out_dir: Path
) -> dict[str, object]:
    """Render His-tagged `-ctl` monomer aligned on CORE CAs onto His-tagged parent complex."""
    ctl_name = row["ctl_name"]
    parent_name = row["name"]
    p_c1, p_c2 = int(row["core_start_1"]), int(row["core_end_1"])
    c_c1, c_c2 = int(row["ctl_core_start_1"]), int(row["ctl_core_end_1"])
    p_tag_resi = row["tag_resi_pymol"]
    c_tag_resi = row["ctl_tag_resi_pymol"]
    shifted_pos = row["ctl_shifted_iface_positions"].replace(" ", "+")
    p_shifted_pos = row["parent_shifted_iface_positions"].replace(" ", "+")

    cmd.reinitialize()
    cmd.bg_color("white")
    cmd.load(str(parent_pdb), "cx")
    cmd.load(str(ctl_cif), "control")
    cmd.create("enzyme", "cx and chain A")
    cmd.create("parent", "cx and chain B")
    cmd.delete("cx")

    # Ensure control residues are numbered 1..L_ctl sequentially
    c_cas = cmd.get_model("control and name CA").atom
    if [int(a.resi) for a in c_cas] != list(range(1, len(c_cas) + 1)):
        old_resis = [a.resi for a in c_cas]
        for new_i, old_r in enumerate(old_resis, 1):
            cmd.alter(f"control and resi {old_r}", f"resi='{new_i + 2000}'")
        cmd.sort()
        cmd.alter("control", "resi=str(int(resi)-2000)")
        cmd.sort()

    assert cmd.count_atoms(f"enzyme and resi {SITE} and resn ASN and name CA") == 1
    p_core_sel = f"parent and resi {p_c1}-{p_c2} and name CA"
    c_core_sel = f"control and resi {c_c1}-{c_c2} and name CA"
    assert cmd.count_atoms(p_core_sel) == cmd.count_atoms(c_core_sel), (
        f"{ctl_name}: core CA count mismatch ({cmd.count_atoms(p_core_sel)} vs {cmd.count_atoms(c_core_sel)})"
    )
    aln = cmd.align(c_core_sel, p_core_sel, cycles=0)
    rmsd_aligned = float(aln[0])

    cmd.hide("everything")
    cmd.show("cartoon")
    cmd.color("forest", "enzyme")
    cmd.color("marine", "control")
    cmd.color("grey70", "parent")
    cmd.set("cartoon_transparency", 0.7, "parent")

    cmd.select("tif", f"byres (enzyme within {CUT} of control)")
    cmd.color("palegreen", "tif")
    cmd.select("cpos", f"control and resi {shifted_pos} and not hydrogens")
    cmd.select("ppos", f"parent and resi {p_shifted_pos} and not hydrogens")
    cmd.show("sticks", "cpos or ppos or (tif and not hydrogens)")
    cmd.set("stick_radius", 0.12)
    cmd.util.cnc("enzyme")
    cmd.color("lightblue", "cpos and elem C")
    cmd.color("magenta", "ppos and elem C")

    _style_tag_segment("control", c_tag_resi)
    _style_tag_segment("parent", p_tag_resi)

    cmd.select("site", f"enzyme and resi {SITE} and resn ASN")
    cmd.show("sticks", "site")
    cmd.set("stick_radius", 0.25, "site")
    cmd.color("red", "site and elem C")
    cmd.label("site and name CA", '"N%s (glycan site)" % resi')
    cmd.set("label_size", 22)
    cmd.set("label_color", "black")

    cmd.distance("polar", "enzyme and (elem N+O)", "control and (elem N+O)", POLAR, mode=0)
    cmd.hide("labels", "polar")
    cmd.color("yellow", "polar")
    cmd.set("dash_width", 3)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("antialias", 2)
    cmd.orient("control or tif or site")
    cmd.zoom("control or tif or site", 8)
    cmd.deselect()
    cmd.save(str(out_dir / f"{ctl_name}.pse"))

    return {
        "name": ctl_name,
        "parent_name": parent_name,
        "status": row["ctl_status"],
        "n_interface": int(row["n_interface"]),
        "rmsd_ca_aligned": round(rmsd_aligned, 3),
        "monomer_plddt": round(float(row["ctl_core_mono_plddt"]), 2),
    }


def render_whole_enzyme_pse(
    enz_path: Path, cx_path: Path, row: dict[str, str], out_dir: Path
) -> dict[str, object]:
    """Graft His-tagged Sushi4 complex onto intact 994-aa Factor C and highlight tag in tv_orange."""
    name = row["name"]
    design_id = row["design_id"]
    tag_resi = row["tag_resi_pymol"]

    cmd.reinitialize()
    cmd.bg_color("white")
    cmd.load(str(enz_path), "enzyme")
    e_cas_raw = cmd.get_model("enzyme and chain A and name CA").atom
    if int(e_cas_raw[0].resi) == 1:
        cmd.alter("enzyme", "resi=str(int(resi)+25)")
        cmd.sort()
    assert cmd.count_atoms("enzyme and chain A and resi 624 and resn ASN and name CA") == 1

    cmd.load(str(cx_path), "cx")
    e_cas = cmd.get_model("enzyme and chain A and name CA").atom
    s_cas = cmd.get_model("cx and chain A and name CA").atom
    enz_seq = "".join(AA3.get(a.resn, "X") for a in e_cas)
    sub_seq = "".join(AA3.get(a.resn, "X") for a in s_cas)
    i0 = match_offset(sub_seq, enz_seq)

    P = np.array([a.coord for a in s_cas], dtype=float)
    Q = np.array([a.coord for a in e_cas[i0 : i0 + len(s_cas)]], dtype=float)
    R, t, rmsd = kabsch(P, Q)

    cmd.create("binder", "cx and chain B")
    cmd.delete("cx")
    b_xyz = cmd.get_coords("binder", 1)
    assert b_xyz is not None and len(b_xyz) == cmd.count_atoms("binder")
    cmd.load_coords(b_xyz @ R.T + t, "binder", 1)

    e_heavy = [a for a in cmd.get_model("enzyme and not resi 573-637 and not elem H").atom if not a.name.startswith("H")]
    b_heavy = [a for a in cmd.get_model("binder and not elem H").atom if not a.name.startswith("H")]
    E_xyz = np.array([a.coord for a in e_heavy], dtype=float)
    B_xyz = np.array([a.coord for a in b_heavy], dtype=float)
    D = np.sqrt(((B_xyz[:, None, :] - E_xyz[None, :, :]) ** 2).sum(-1))
    n_clash_lt3 = int((D.min(1) < 3.0).sum())
    n_clash_lt2 = int((D.min(1) < 2.0).sum())
    clash_res_map: dict[int, tuple[str, bool]] = {}
    for j in np.where((D < 3.0).any(0))[0]:
        a = e_heavy[int(j)]
        rnum = int(a.resi)
        hard = bool((D[:, int(j)] < 2.0).any())
        prev_resn, prev_hard = clash_res_map.get(rnum, (a.resn, False))
        clash_res_map[rnum] = (prev_resn, prev_hard or hard)
    clash_res_str = ";".join(
        f"{resn}{rnum}{'*' if hard else ''}" for rnum, (resn, hard) in sorted(clash_res_map.items())
    )

    cmd.hide("everything")
    cmd.show("cartoon", "enzyme or binder")
    cmd.color("grey80", "enzyme")
    cmd.color("wheat", "enzyme and resi 436-568")
    cmd.color("forest", "enzyme and resi 574-636")
    cmd.color("marine", "binder")

    cmd.select("tif", "byres ((enzyme and not elem H) within 5 of (binder and not elem H))")
    cmd.select("bif", "byres ((binder and not elem H) within 5 of (enzyme and not elem H))")
    n_tif = cmd.count_atoms("tif and name CA")
    n_bif = cmd.count_atoms("bif and name CA")
    cmd.color("paleyellow", "tif")
    cmd.color("lightblue", "bif")
    cmd.show("sticks", "(tif or bif) and not elem H")
    cmd.set("stick_radius", 0.12)

    cmd.show("sticks", f"enzyme and resi {HOTSPOTS} and not elem H")
    cmd.color("lime", f"enzyme and resi {HOTSPOTS} and elem C")

    for s_num, col in ((624, "red"), (523, "orange"), (767, "orange")):
        sel = f"site{s_num}"
        cmd.select(sel, f"enzyme and resi {s_num} and not elem H")
        cmd.show("sticks", sel)
        cmd.set("stick_radius", 0.25 if s_num == 624 else 0.20, sel)
        cmd.color(col, f"{sel} and elem C")
        cmd.label(f"{sel} and name CA", f'"N{s_num}"')
    cmd.set("label_size", 22)
    cmd.set("label_color", "black")

    if clash_res_map:
        clash_sel = "+".join(str(r) for r in sorted(clash_res_map))
        cmd.select("clash_enz", f"enzyme and resi {clash_sel} and not elem H")
        cmd.show("sticks", "clash_enz")
        cmd.color("salmon", "clash_enz and elem C")
        cmd.delete("clash_enz")

    cmd.util.cnc("all")
    _style_tag_segment("binder", tag_resi)

    cmd.distance("polar_contacts", "enzyme and (elem N+O)", "binder and (elem N+O)", POLAR, mode=0)
    n_pol = len(cmd.find_pairs("enzyme and (elem N+O)", "binder and (elem N+O)", cutoff=POLAR))
    cmd.hide("labels", "polar_contacts")
    cmd.color("yellow", "polar_contacts")
    cmd.set("dash_width", 3)
    cmd.set("dash_gap", 0.25)

    for tmp in ("tif", "bif", "site523", "site624", "site767"):
        cmd.delete(tmp)

    cmd.set("cartoon_fancy_helices", 1)
    cmd.zoom("binder or (enzyme and resi 436-650)", 8)
    cmd.deselect()
    cmd.save(str(out_dir / f"{name}.pse"))

    n_binder = cmd.count_atoms("binder and name CA")
    return {
        "name": name,
        "design_id": design_id,
        "binder_len": n_binder,
        "sup_rmsd": f"{rmsd:.3f}",
        "non_s4_clash_lt3": n_clash_lt3,
        "non_s4_clash_lt2": n_clash_lt2,
        "clash_res": clash_res_str or "none",
        "polar_contacts": n_pol,
        "binder_if_res": n_bif,
        "enzyme_if_res": n_tif,
    }


def _write_summary(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--enzyme", type=Path, required=True)
    args = ap.parse_args()

    run = args.run
    manifest = list(csv.DictReader((run / "winner_manifest.tsv").read_text().splitlines(), delimiter="\t"))
    des_dir = run / "design_pse"
    ctl_dir = run / "control_pse"
    we_dir = run / "whole_enzyme_pse"
    for d in (des_dir, ctl_dir, we_dir):
        d.mkdir(parents=True, exist_ok=True)

    des_rows, ctl_rows, we_rows = [], [], []
    for idx, m in enumerate(manifest, 1):
        nm = m["name"]
        win_pdb = run / "winner_relaxed" / f"{nm}.pdb"
        ctl_cid = m["ctl_construct_id"]
        ctl_cif = run / "ctl_af3_mono_out" / ctl_cid / f"{ctl_cid}_model.cif"
        assert win_pdb.exists(), f"Missing winner PDB: {win_pdb}"
        assert ctl_cif.exists(), f"Missing control monomer CIF: {ctl_cif}"

        dr = render_design_pse(win_pdb, m, des_dir)
        cr = render_control_pse(win_pdb, ctl_cif, m, ctl_dir)
        wr = render_whole_enzyme_pse(args.enzyme, win_pdb, m, we_dir)
        des_rows.append(dr)
        ctl_rows.append(cr)
        we_rows.append(wr)
        print(
            f"[{idx}/{len(manifest)}] {nm}: design_len={dr['binder_len']} "
            f"ctl_rmsd={cr['rmsd_ca_aligned']}A we_clash<3={wr['non_s4_clash_lt3']}",
            flush=True,
        )

    _write_summary(des_dir / "summary.tsv", des_rows)
    _write_summary(ctl_dir / "summary.tsv", ctl_rows)
    _write_summary(we_dir / "summary.tsv", we_rows)
    print(f"Rendered {len(des_rows)} design + {len(ctl_rows)} control + {len(we_rows)} whole_enzyme PSEs", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
