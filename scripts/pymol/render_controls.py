"""Render one PSE per control: parent target (chain A), parent binder (grey, transparent), control AF3 monomer aligned on it.
Env `pymol`, offscreen:  python render_controls.py OUTDIR CONTROLS_TSV PICKS_TSV RUN_DIR NAME [NAME ...]
Objects: enzyme (target, dark green + light-green interface, N624 red), parent (grey cartoon, magenta sticks at redesigned
positions), control (marine cartoon, light-blue sticks at redesigned positions). Alignment: cmd.align on CA atoms with
cycles=0 (no outlier rejection, so the RMSD is honest). Appends OUTDIR/summary.tsv (name, parent_name, status, n_interface,
rmsd_ca_aligned, monomer_plddt). Deterministic, no RNG.
"""
import csv, glob, os, sys
from pymol import cmd

SITE, CUT = 624, 5.0
AA3_TO_1 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
            "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
            "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}
pos_args = [x for x in sys.argv[1:] if not x.startswith("--")]
FULL = next((x.split("=", 1)[1] for x in sys.argv[1:] if x.startswith("--mono-root=")), "<DATA_ROOT>/pd/runs/2026-11-23_N624_controls/full")
REL_TPL = next((x.split("=", 1)[1] for x in sys.argv[1:] if x.startswith("--relaxed-template=")), "")
out, ctl_tsv, picks_tsv, run = pos_args[:4]
names = pos_args[4:]
os.makedirs(out, exist_ok=True)
read = lambda p: list(csv.DictReader(open(p), delimiter="\t"))
ctl = {r["name"]: r for r in read(ctl_tsv)}
picks = {r["name"]: r for r in read(picks_tsv)}

def model_path(cid):
    hits = glob.glob(f"{FULL}/af3_mono_out/{cid}/{cid}_model.cif") + glob.glob(f"{FULL}/p2/af3_mono_out/{cid}/{cid}_model.cif")
    assert len(hits) == 1, f"{cid}: {len(hits)} models found"
    return hits[0]

rows = []
for name in names:
    c = ctl[name]; p = picks[c["parent_name"]]
    cx = REL_TPL.format(**p) if REL_TPL else f"{run}/down/{p['batch']}/relaxed/{p['design_id']}.pdb"
    cmd.reinitialize(); cmd.bg_color("white")
    cmd.load(cx, "cx"); cmd.load(model_path(c["candidate_id"]), "control")
    cmd.create("enzyme", "cx and chain A"); cmd.create("parent", "cx and chain B"); cmd.delete("cx")
    if cmd.count_atoms(f"enzyme and resi {SITE} and resn ASN and name CA") != 1:
        cas = sorted({int(a.resi): AA3_TO_1.get(a.resn, "X") for a in cmd.get_model("enzyme and name CA").atom}.items())
        seq = "".join(aa for _, aa in cas)
        idx = seq.find("CTTNGT")
        assert idx != -1, "CTTNGT sequon not found in enzyme"
        offset = SITE - cas[idx + 3][0]
        if offset:
            cmd.alter("enzyme", f"resi=str(int(resi)+({offset}))"); cmd.sort()
    assert cmd.count_atoms(f"enzyme and resi {SITE} and resn ASN and name CA") == 1, "residue 624 is not Asn"
    nca_p, nca_c = cmd.count_atoms("parent and name CA"), cmd.count_atoms("control and name CA")
    assert nca_p == nca_c, f"length mismatch parent {nca_p} control {nca_c}"
    r = cmd.align("control and name CA", "parent and name CA", cycles=0)   # moves control only
    rmsd, n_al = r[0], r[1]
    pos = "+".join(c["interface_positions"].split())
    cmd.hide("everything"); cmd.show("cartoon")
    cmd.color("forest", "enzyme"); cmd.color("marine", "control"); cmd.color("grey70", "parent")
    cmd.set("cartoon_transparency", 0.7, "parent")
    cmd.select("tif", f"byres (enzyme within {CUT} of control)"); cmd.color("palegreen", "tif")
    cmd.select("cpos", f"control and resi {pos} and not hydrogens"); cmd.select("ppos", f"parent and resi {pos} and not hydrogens")
    cmd.show("sticks", "cpos or ppos or (tif and not hydrogens)"); cmd.set("stick_radius", 0.12)
    cmd.util.cnc("enzyme"); cmd.color("lightblue", "cpos and elem C"); cmd.color("magenta", "ppos and elem C")
    cmd.select("site", f"enzyme and resi {SITE} and resn ASN")
    cmd.show("sticks", "site"); cmd.set("stick_radius", 0.25, "site"); cmd.color("red", "site and elem C")
    cmd.label("site and name CA", '"N%s (glycan site)" % resi'); cmd.set("label_size", 22); cmd.set("label_color", "black")
    cmd.distance("polar", "enzyme and (elem N+O)", "control and (elem N+O)", 3.5, mode=0)
    cmd.hide("labels", "polar"); cmd.color("yellow", "polar"); cmd.set("dash_width", 3)
    cmd.set("cartoon_fancy_helices", 1); cmd.set("antialias", 2)
    cmd.orient("tif or cpos or site"); cmd.zoom("tif or cpos or site", 8)
    cmd.save(f"{out}/{name}.pse")
    rows.append((name, c["parent_name"], c["status"], c["n_interface"], round(rmsd, 3), c["monomer_pLDDT"]))
    print(name, rows[-1][1:], "aligned_atoms", n_al, flush=True)
with open(f"{out}/summary.tsv", "a") as f:
    if f.tell() == 0: f.write("name\tparent_name\tstatus\tn_interface\trmsd_ca_aligned\tmonomer_plddt\n")
    for r in rows: f.write("\t".join(map(str, r)) + "\n")
