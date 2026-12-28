"""Render AF3 binder + WHOLE-enzyme complexes (chain A = 994 aa Factor C proenzyme, UniProt = idx+25; chain B = binder) to .pse. Env `pymol` (offscreen):
QT_QPA_PLATFORM=offscreen python render_full_complex.py OUTDIR model1.cif [model2.cif ...]   (name = dir name of the model, i.e. the design id)
Two separate objects, `enzyme` and `binder`: ONE CLICK on the object name in the PyMOL panel hides/shows it.
Colours: enzyme grey; Sushi4 window 574-636 forest; 11 epitope residues lime sticks; N624 red sticks+label; N523/N767 orange sticks+label; binder marine;
interface residues (5 A) light blue (binder) / pale yellow (enzyme) sticks; cross-chain polar contacts yellow dashes. View: zoomed on the binder interface."""
import os, sys
from pymol import cmd
EPI = "574+575+598+599+622+623+624+625+626+627+628"
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
for path in sys.argv[2:]:
    name = os.path.basename(os.path.dirname(path))
    cmd.reinitialize(); cmd.bg_color("white"); cmd.load(path, "cx")
    mn = min(int(a.resi) for a in cmd.get_model("chain A and name CA").atom)
    if mn == 1: cmd.alter("chain A", "resi=str(int(resi)+25)"); cmd.sort()
    for s in (523, 624, 767):
        assert cmd.count_atoms(f"chain A and resi {s} and resn ASN and name CA") == 1, f"residue {s} is not Asn: numbering wrong"
    cmd.create("enzyme", "cx and chain A"); cmd.create("binder", "cx and chain B"); cmd.delete("cx")
    cmd.hide("everything"); cmd.show("cartoon", "enzyme or binder")
    cmd.color("grey70", "enzyme"); cmd.color("forest", "enzyme and resi 574-636"); cmd.color("marine", "binder")
    cmd.select("tif", "byres (enzyme within 5 of binder)"); cmd.select("bif", "byres (binder within 5 of enzyme)")
    cmd.color("paleyellow", "tif"); cmd.color("lightblue", "bif")
    cmd.show("sticks", "(tif or bif) and not hydrogens"); cmd.set("stick_radius", 0.12)
    cmd.show("sticks", f"enzyme and resi {EPI}"); cmd.color("lime", f"enzyme and resi {EPI} and elem C")
    for s, col in ((624, "red"), (523, "orange"), (767, "orange")):
        cmd.select(f"site{s}", f"enzyme and resi {s}"); cmd.show("sticks", f"site{s}"); cmd.set("stick_radius", 0.25, f"site{s}")
        cmd.color(col, f"site{s} and elem C"); cmd.label(f"site{s} and name CA", f'"N{s}"')
    cmd.set("label_size", 22); cmd.set("label_color", "black")
    cmd.util.cnc("all")
    cmd.distance("polar", "enzyme and (elem N+O)", "binder and (elem N+O)", 3.5, mode=0); cmd.hide("labels", "polar"); cmd.color("yellow", "polar")
    cmd.delete("tif"); cmd.delete("bif")
    cmd.select("tif", "byres (enzyme within 5 of binder)")
    cmd.zoom("binder or tif", 12) if cmd.count_atoms("tif") else cmd.zoom("binder", 12)
    cmd.deselect(); cmd.save(f"{out}/{name}.pse")
    print("rendered", name, flush=True)
