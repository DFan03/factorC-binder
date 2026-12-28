"""Pre-MPNN backbone gate (both arms): the binder must contact N624 in the design.
Pass = (a) some binder residue CB (CA for Gly) within 8 A of N624 CB AND (b) >= 2 binder residues with any heavy atom within 5 A of
the N624 side-chain atoms CG/OD1/ND2. Target = chain A, 63 residues in order (574..636; N624 = index 50); binder = chain B.
Usage: pre_mpnn_gate.py out.tsv struct1 [struct2 ...]  (pdb or cif; env mpnn/chai1). Also exposes n624_contact() for the post-refold check."""
import os
import sys

import numpy as np
from Bio.PDB import MMCIFParser, NeighborSearch, PDBParser

IDX = 624 - 574


def load(path):
    p = PDBParser(QUIET=True) if path.endswith(".pdb") else MMCIFParser(QUIET=True)
    return p.get_structure("s", path)[0]


def n624_contact(path, cb_cut=8.0, sc_cut=5.0):
    m = load(path)
    A = [r for r in m["A"] if r.id[0] == " "]; B = [r for r in m["B"] if r.id[0] == " "]
    n = A[IDX]
    assert n.get_resname() == "ASN", n.get_resname()
    cb = lambda r: (r["CB"] if "CB" in r else r["CA"]).coord
    d_cb = min(float(np.linalg.norm(cb(r) - n["CB"].coord)) for r in B)
    sc = [n[a] for a in ("CG", "OD1", "ND2") if a in n]
    ns = NeighborSearch([a for r in B for a in r if a.element != "H"])
    close = {id(h.get_parent()) for a in sc for h in ns.search(a.coord, sc_cut)}
    return d_cb, len(close)


if __name__ == "__main__":
    out, files = sys.argv[1], sys.argv[2:]
    rows = []
    for f in files:
        d, k = n624_contact(f)
        rows.append((os.path.basename(f).rsplit(".", 1)[0], round(d, 2), k, int(d <= 8.0 and k >= 2)))
    with open(out, "w") as fh:
        fh.write("backbone\tmin_binderCB_to_N624CB\tn_binder_res_within5A_of_N624_sidechain\tpass\n")
        fh.writelines("\t".join(map(str, r)) + "\n" for r in rows)
    print("backbones", len(rows), "pass", sum(r[3] for r in rows))
