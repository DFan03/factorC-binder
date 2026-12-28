"""Render binder-target complexes (chain A = Factor C target, chain B = binder) as PSE (PNG only with --png) + summary row.
Env `pymol` (offscreen):  QT_QPA_PLATFORM=offscreen python render_complexes.py [--png|--no-png] OUTDIR complex1.pdb|cif [complex2 ...]
Colours: target dark green, target interface (within 5 A of binder) light green; binder dark blue, binder interface light blue;
glycosylation Asn N624 (target) red sticks + label; polar contacts across the interface (<=3.5 A, N/O pairs) yellow dashed lines
with distance labels hidden; interface residues as thin sticks. Writes OUTDIR/<name>.png, <name>.pse and OUTDIR/summary.tsv.
"""
import os, sys
from pymol import cmd

SITE = 624
EPITOPE = [574, 575, 598, 599, 622, 623, 624, 625, 626, 627, 628]
CUT = 5.0      # interface = residue with any heavy atom within 5 A of the other chain
POLAR = 3.5
AA3_TO_1 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
            "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
            "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}

args = [a for a in sys.argv[1:] if not a.startswith("--")]
PNG = "--png" in sys.argv   # PNG is OFF by default (binders are viewed in 3D via .pse); --no-png accepted for clarity
out = args[0]; os.makedirs(out, exist_ok=True)
rows = []
for path in args[1:]:
    name = os.path.splitext(os.path.basename(path))[0]
    cmd.reinitialize(); cmd.bg_color("white"); cmd.load(path, "cx")
    # Renumber chain A to UniProt using the CTTNGT sequon (N = 624) if residue 624 is not already Asn
    if cmd.count_atoms(f"chain A and resi {SITE} and resn ASN and name CA") != 1:
        cas = sorted({int(a.resi): AA3_TO_1.get(a.resn, "X") for a in cmd.get_model("chain A and name CA").atom}.items())
        seq = "".join(aa for _, aa in cas)
        idx = seq.find("CTTNGT")
        assert idx != -1, "CTTNGT sequon not found in chain A"
        offset = SITE - cas[idx + 3][0]
        if offset:
            cmd.alter("chain A", f"resi=str(int(resi)+({offset}))"); cmd.sort()
    assert cmd.count_atoms(f"chain A and resi {SITE} and resn ASN and name CA") == 1, "residue 624 is not Asn: numbering wrong"
    cmd.hide("everything", "cx"); cmd.show("cartoon", "cx")
    cmd.color("forest", "chain A"); cmd.color("marine", "chain B")
    cmd.select("tif", "byres (chain A within %s of chain B)" % CUT)
    cmd.select("bif", "byres (chain B within %s of chain A)" % CUT)
    cmd.color("palegreen", "tif"); cmd.color("lightblue", "bif")
    cmd.show("sticks", "(tif or bif) and not hydrogens"); cmd.set("stick_radius", 0.12)
    cmd.util.cnc("cx")
    # glycosylation site
    cmd.select("site", f"chain A and resi {SITE} and resn ASN")
    cmd.show("sticks", "site"); cmd.set("stick_radius", 0.25, "site"); cmd.color("red", "site and elem C")
    cmd.show("spheres", "site and elem N+O"); cmd.set("sphere_scale", 0.35, "site")
    cmd.label("site and name CA", '"N%s (glycan site)" % resi'); cmd.set("label_size", 22); cmd.set("label_color", "black")
    # key interactions: polar contacts between chains
    cmd.distance("polar", "chain A and (elem N+O)", "chain B and (elem N+O)", POLAR, mode=0)
    n_pol = len(cmd.find_pairs("chain A and (elem N+O)", "chain B and (elem N+O)", cutoff=POLAR))
    cmd.hide("labels", "polar"); cmd.color("yellow", "polar"); cmd.set("dash_width", 3); cmd.set("dash_gap", 0.25)
    # numbers
    ti = cmd.count_atoms("tif and name CA"); bi = cmd.count_atoms("bif and name CA")
    ep = cmd.count_atoms("tif and name CA and resi " + "+".join(map(str, EPITOPE)))
    has_sc = cmd.count_atoms("chain B and not name N+CA+C+O+CB+H*") > 0
    cmd.select("sitecont", "byres ((site and not name N+CA+C+O+H*) around 4.5 and chain B and not elem H)")
    n_site = cmd.count_atoms("sitecont and name CA") if cmd.count_atoms("sitecont") else 0
    cmd.orient("tif or bif or site"); cmd.zoom("tif or bif or site", 8)
    cmd.set("ray_opaque_background", 1); cmd.set("cartoon_fancy_helices", 1); cmd.set("antialias", 2)
    if PNG: cmd.png(f"{out}/{name}.png", 1400, 1100, dpi=150, ray=1)
    cmd.save(f"{out}/{name}.pse")
    rows.append((name, cmd.count_atoms("chain B and name CA"), ti, bi, ep, n_site, round(n_pol), "yes" if has_sc else "backbone-only"))
    print(name, rows[-1][1:], flush=True)
with open(f"{out}/summary.tsv", "a") as f:
    if f.tell() == 0:
        f.write("complex\tbinder_len\ttarget_interface_res\tbinder_interface_res\tepitope_res_in_interface\tbinder_res_within_4.5A_of_N624\tpolar_contacts_le3.5A\tbinder_sidechains\n")
    for r in rows: f.write("\t".join(map(str, r)) + "\n")
