"""Split RFD4 complexes (*_generated.cif, target chain A, binder chain B) into per-design PDBs and a manifest.
RFD4 CIFs have no B_iso column (Biopython cannot read them), so the atom_site loop is parsed directly.
Binder is renumbered 1..n, target keeps its auth numbering. Usage: rfd4_to_mpnn_input.py <inference_samples dir> <out dir>."""
import glob
import os
import sys

AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
       "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}


def parse(path):
    cols, atoms = [], []
    for line in open(path):
        if line.startswith("_atom_site."):
            cols.append(line.strip()[11:])
        elif line.startswith("ATOM"):
            t = line.split()
            d = dict(zip(cols, t))
            atoms.append((d["auth_asym_id"], int(d["auth_seq_id"]), d["label_comp_id"], d["label_atom_id"], d["type_symbol"],
                          float(d["Cartn_x"]), float(d["Cartn_y"]), float(d["Cartn_z"])))
    return atoms


src, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
rows = []
for f in sorted(glob.glob(f"{src}/**/*_generated.cif", recursive=True)):
    name = os.path.basename(f).replace("_generated.cif", "")
    atoms = [a for a in parse(f) if a[4] != "H"]
    if {a[0] for a in atoms} != {"A", "B"}:
        print("skip", name); continue
    bres = sorted({a[1] for a in atoms if a[0] == "B"}); rn = {r: k for k, r in enumerate(bres, 1)}
    seq = "".join(AA3.get(next(a[2] for a in atoms if a[0] == "B" and a[1] == r), "X") for r in bres)
    with open(f"{out}/{name}.pdb", "w") as fh:
        for n, (c, r, rname, an, el, x, y, z) in enumerate(atoms, 1):
            r = rn[r] if c == "B" else r
            fh.write(f"ATOM  {n:5d} {an:<4s} {rname:>3s} {c}{r:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {el:>2s}\n")
        fh.write("END\n")
    rows.append((name, len(seq), seq))
with open(f"{out}/rfd4_manifest.tsv", "w") as fh:
    fh.write("design\tlen\trfd4_sequence\n")
    fh.writelines("\t".join(map(str, r)) + "\n" for r in rows)
print("converted", len(rows))
