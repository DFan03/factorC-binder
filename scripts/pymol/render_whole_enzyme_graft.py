"""Render relaxed Sushi4 (574-636) + binder complexes grafted onto the full-length 994-aa Factor C proenzyme AF3 model.

Run (server, env `pymol`, offscreen):
  QT_QPA_PLATFORM=offscreen <DATA_ROOT>/miniforge3/envs/pymol/bin/python \
    scripts/pymol/render_whole_enzyme_graft.py \
    --enzyme <DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_model.cif \
    --out OUTDIR \
    [NAME=]complex1.pdb ...

Creates separate clickable PyMOL objects (`enzyme`, `binder`, `polar_contacts`), checks non-Sushi4 heavy-atom
clashes (<3.0 A and <2.0 A), saves `<NAME>.pse` and `summary.tsv` (compatible with `cycle_renders.py`).
"""
import argparse
import csv
import os
import sys
import numpy as np
from pymol import cmd

AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
HOTSPOTS = "598+599+622+623+624+626+627+628"
DEFAULT_ENZYME = "<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_model.cif"


def kabsch(P, Q):
    """Return R, t, rmsd minimizing ||P @ R.T + t - Q|| across rows."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    t = qc - R @ pc
    rmsd = float(np.sqrt(((P @ R.T + t - Q) ** 2).sum(1).mean()))
    return R, t, rmsd


def match_offset(sub_seq, enz_seq):
    """Return unique 0-based start of sub_seq inside enz_seq."""
    i = enz_seq.find(sub_seq)
    if i < 0 or enz_seq.find(sub_seq, i + 1) >= 0:
        raise ValueError(f"Subunit sequence (len={len(sub_seq)}) not found uniquely in enzyme (len={len(enz_seq)})")
    return i


def parse_target(spec):
    """Parse 'NAME=PATH' or 'PATH' into (name, source_id, path)."""
    if "=" in spec:
        name, path = spec.split("=", 1)
    else:
        path = spec
        name = os.path.splitext(os.path.basename(path))[0]
    source_id = os.path.splitext(os.path.basename(path))[0]
    return name, source_id, path


def render_one(enz_path, name, source_id, cx_path, out_dir):
    """Load full-length Factor C + relaxed complex, Kabsch-graft binder onto Sushi4, style, and save .pse."""
    cmd.reinitialize()
    cmd.bg_color("white")
    cmd.load(enz_path, "enzyme")

    mn = min(int(a.resi) for a in cmd.get_model("enzyme and chain A and name CA").atom)
    if mn == 1:
        cmd.alter("enzyme and chain A", "resi=str(int(resi)+25)")
        cmd.sort("enzyme")
    for s in (523, 624, 767):
        assert cmd.count_atoms(f"enzyme and chain A and resi {s} and resn ASN and name CA") == 1, (
            f"Residue {s} is not ASN in enzyme chain A"
        )

    cmd.load(cx_path, "cx")
    e_cas = cmd.get_model("enzyme and chain A and name CA").atom
    s_cas = cmd.get_model("cx and chain A and name CA").atom
    enz_seq = "".join(AA3.get(a.resn, "X") for a in e_cas)
    sub_seq = "".join(AA3.get(a.resn, "X") for a in s_cas)
    i0 = match_offset(sub_seq, enz_seq)

    P = np.array([a.coord for a in s_cas], dtype=float)
    Q = np.array([a.coord for a in e_cas[i0:i0 + len(s_cas)]], dtype=float)
    R, t, rmsd = kabsch(P, Q)

    cmd.create("binder", "cx and chain B")
    cmd.delete("cx")

    b_xyz = cmd.get_coords("binder", 1)
    assert b_xyz is not None and len(b_xyz) == cmd.count_atoms("binder"), "Failed to extract binder coordinates"
    cmd.load_coords(b_xyz @ R.T + t, "binder", 1)

    # Heavy-atom clash check against non-Sushi4 (not resi 573-637) enzyme residues
    e_heavy = cmd.get_model("enzyme and not resi 573-637 and not elem H").atom
    b_heavy = cmd.get_model("binder and not elem H").atom
    E_xyz = np.array([a.coord for a in e_heavy], dtype=float)
    B_xyz = np.array([a.coord for a in b_heavy], dtype=float)
    D = np.sqrt(((B_xyz[:, None, :] - E_xyz[None, :, :]) ** 2).sum(-1))
    n_clash_lt3 = int((D.min(1) < 3.0).sum())
    n_clash_lt2 = int((D.min(1) < 2.0).sum())
    clash_res_map = {}
    for j in np.where((D < 3.0).any(0))[0]:
        a = e_heavy[int(j)]
        rnum = int(a.resi)
        hard = bool((D[:, int(j)] < 2.0).any())
        prev_resn, prev_hard = clash_res_map.get(rnum, (a.resn, False))
        clash_res_map[rnum] = (prev_resn, prev_hard or hard)
    clash_res_str = ";".join(f"{resn}{rnum}{'*' if hard else ''}" for rnum, (resn, hard) in sorted(clash_res_map.items()))

    # Base cartoon styling
    cmd.hide("everything")
    cmd.show("cartoon", "enzyme or binder")
    cmd.color("grey80", "enzyme")
    cmd.color("wheat", "enzyme and resi 436-568")
    cmd.color("forest", "enzyme and resi 574-636")
    cmd.color("marine", "binder")

    # Interface sticks (within 5 A heavy-atom distance)
    cmd.select("tif", "byres ((enzyme and not elem H) within 5 of (binder and not elem H))")
    cmd.select("bif", "byres ((binder and not elem H) within 5 of (enzyme and not elem H))")
    n_tif = cmd.count_atoms("tif and name CA")
    n_bif = cmd.count_atoms("bif and name CA")
    cmd.color("paleyellow", "tif")
    cmd.color("lightblue", "bif")
    cmd.show("sticks", "(tif or bif) and not elem H")
    cmd.set("stick_radius", 0.12)

    # Intact v2 hotspots on Sushi4
    cmd.show("sticks", f"enzyme and resi {HOTSPOTS} and not elem H")
    cmd.color("lime", f"enzyme and resi {HOTSPOTS} and elem C")

    # Glycosylation sites (N624 red, N523/N767 orange)
    for site, col in ((624, "red"), (523, "orange"), (767, "orange")):
        sel = f"site{site}"
        cmd.select(sel, f"enzyme and resi {site} and not elem H")
        cmd.show("sticks", sel)
        cmd.set("stick_radius", 0.25 if site == 624 else 0.20, sel)
        cmd.color(col, f"{sel} and elem C")
        cmd.label(f"{sel} and name CA", f'"N{site}"')
    cmd.set("label_size", 22)
    cmd.set("label_color", "black")

    # Sanity-check highlight for any non-Sushi4 clashes (<3.0 A)
    if clash_res_map:
        clash_sel = "+".join(str(r) for r in sorted(clash_res_map))
        cmd.select("clash_enz", f"enzyme and resi {clash_sel} and not elem H")
        cmd.show("sticks", "clash_enz")
        cmd.color("salmon", "clash_enz and elem C")
        cmd.delete("clash_enz")

    cmd.util.cnc("all")

    # Cross-chain polar contacts (<=3.5 A N/O)
    cmd.distance("polar_contacts", "enzyme and (elem N+O)", "binder and (elem N+O)", 3.5, mode=0)
    n_pol = len(cmd.find_pairs("enzyme and (elem N+O)", "binder and (elem N+O)", cutoff=3.5))
    cmd.hide("labels", "polar_contacts")
    cmd.color("yellow", "polar_contacts")
    cmd.set("dash_width", 3)
    cmd.set("dash_gap", 0.25)

    for tmp in ("tif", "bif", "site523", "site624", "site767"):
        cmd.delete(tmp)

    cmd.set("cartoon_fancy_helices", 1)
    cmd.zoom("binder or (enzyme and resi 436-650)", 8)
    cmd.deselect()

    pse_path = os.path.join(out_dir, f"{name}.pse")
    cmd.save(pse_path)

    n_binder = cmd.count_atoms("binder and name CA")
    return {
        "complex": name,
        "source_id": source_id,
        "binder_len": n_binder,
        "sup_rmsd": f"{rmsd:.3f}",
        "non_s4_clash_lt3": n_clash_lt3,
        "non_s4_clash_lt2": n_clash_lt2,
        "clash_res": clash_res_str or "none",
        "polar_contacts": n_pol,
        "binder_if_res": n_bif,
        "enzyme_if_res": n_tif,
    }


def main():
    ap = argparse.ArgumentParser(description="Render grafted whole-enzyme PyMOL sessions.")
    ap.add_argument("--enzyme", default=DEFAULT_ENZYME, help="Full-length Factor C AF3 model (.cif/.pdb)")
    ap.add_argument("--out", required=True, help="Output directory for .pse files and summary.tsv")
    ap.add_argument("targets", nargs="+", help="Complex PDB paths (or NAME=PATH)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rows = []
    for spec in args.targets:
        name, source_id, path = parse_target(spec)
        row = render_one(args.enzyme, name, source_id, path, args.out)
        rows.append(row)
        print(
            f"{row['complex']} ({row['source_id']}): len={row['binder_len']} rmsd={row['sup_rmsd']}A "
            f"clash<3={row['non_s4_clash_lt3']} clash<2={row['non_s4_clash_lt2']} "
            f"polar={row['polar_contacts']} clash_res={row['clash_res']}",
            flush=True,
        )

    tsv_path = os.path.join(args.out, "summary.tsv")
    with open(tsv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} sessions and {tsv_path}", flush=True)


if __name__ == "__main__":
    main()
