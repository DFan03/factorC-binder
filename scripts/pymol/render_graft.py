"""Render grafted binders on the WHOLE enzyme to .pse (env `pymol`, offscreen):
QT_QPA_PLATFORM=offscreen python render_graft.py ENZYME.cif GRAFT_DIR(pdb/ + graft_table.tsv) OUTDIR
enzyme grey, design-time subunit green, binder blue, clashing atoms (< 3 A of rest-of-enzyme; B-factor 1) red sticks together with the enzyme residues they hit."""
import csv, os, re, sys
from pymol import cmd
enz, gdir, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
for r in csv.DictReader(open(f"{gdir}/graft_table.tsv"), delimiter="\t"):
    cmd.reinitialize(); cmd.bg_color("white")
    cmd.load(enz, "enzyme"); cmd.load(f"{gdir}/pdb/{r['name']}.pdb", "graft")
    cmd.create("subunit", "graft and chain S"); cmd.create("binder", "graft and chain B"); cmd.delete("graft")
    cmd.alter("enzyme", "resi=str(int(resi)+25)"); cmd.sort()
    cmd.hide("everything"); cmd.show("cartoon", "enzyme or subunit or binder")
    cmd.color("grey70", "enzyme"); cmd.color("forest", "subunit"); cmd.color("marine", "binder")
    cmd.select("clash_b", "binder and b > 0.5")
    hits = "+".join(re.sub(r"^[A-Z]{3}(\d+)\*?$", r"\1", x) for x in r["clash_res"].split(";") if x)
    if hits: cmd.select("clash_e", f"enzyme and resi {hits} and not resi 574-636")
    cmd.show("sticks", "byres clash_b or clash_e") if hits else None
    cmd.color("red", "(byres clash_b or clash_e) and elem C") if hits else None
    cmd.set("stick_radius", 0.15); cmd.util.cnc("all"); cmd.zoom("binder", 15); cmd.deselect()
    cmd.save(f"{out}/{r['name']}.pse"); print("rendered", r["name"], flush=True)
