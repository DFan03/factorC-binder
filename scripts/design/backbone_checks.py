"""Cheap structural sanity checks on raw generated complexes (chain A target, chain B binder), PoseBusters-style but self-contained.
Usage: backbone_checks.py <out tsv> <nproc> complex1.pdb ...   Env rfd4 (biotite, numpy).
bond_length: backbone N-CA/CA-C/C-O/C-N(peptide) max |d-ideal| over the binder; PASS if <= 0.15 A.
chirality: binder residues with CA signed volume opposite to the majority sign of the target's (natural L) residues; PASS if 0 D-residues.
clash: heavy-atom pairs < 2.2 A not in the same/adjacent residue (binder-binder and binder-target); PASS if 0.
sse: P-SEA helix+strand fraction of the binder; PASS if >= 0.40 (a loop-only chain is not a fold). These are structure-quality PROXIES, not stability."""
import csv, sys, os
from multiprocessing import Pool
import numpy as np
import biotite.structure as bs
import biotite.structure.io.pdb as pdbio

IDEAL = {("N", "CA"): 1.458, ("CA", "C"): 1.525, ("C", "O"): 1.231}
PEP = 1.329


def chir_signs(ch):
    out = []
    for r in bs.residue_iter(ch):
        g = {a: c for a, c in zip(r.atom_name, r.coord)}
        if all(k in g for k in ("N", "CA", "C", "CB")):
            out.append(np.sign(np.dot(np.cross(g["N"] - g["CA"], g["C"] - g["CA"]), g["CB"] - g["CA"])))
    return np.array(out)


def one(path):
    name = os.path.basename(path).rsplit(".", 1)[0]
    try:
        a = pdbio.PDBFile.read(path).get_structure(model=1)
        a = a[a.element != "H"]
        A, B = a[a.chain_id == "A"], a[a.chain_id == "B"]
        dev = 0.0; prev_c = None
        for r in bs.residue_iter(B):
            g = {n: c for n, c in zip(r.atom_name, r.coord)}
            for (x, y), d in IDEAL.items():
                if x in g and y in g: dev = max(dev, abs(np.linalg.norm(g[x] - g[y]) - d))
            if prev_c is not None and "N" in g: dev = max(dev, abs(np.linalg.norm(g["N"] - prev_c) - PEP))
            prev_c = g.get("C")
        ref = np.sign(chir_signs(A).sum()); sb = chir_signs(B); nd = int((sb != ref).sum())
        # clashes: heavy atoms in different non-adjacent residues
        xyz = a.coord; ch = a.chain_id; rid = a.res_id
        cl = bs.CellList(a, 2.2); pairs = set()
        for i in np.where(ch == "B")[0]:
            for j in cl.get_atoms(xyz[i], 2.2):
                if j == i: continue
                if ch[j] == "B" and abs(int(rid[j]) - int(rid[i])) <= 1: continue
                pairs.add((min(i, j), max(i, j)))
        sse = bs.annotate_sse(B)  # 'a' helix, 'b' strand, 'c' coil
        ss = float(np.mean(np.isin(sse, ["a", "b"])))
        return dict(design=name, bond_dev_max=round(dev, 3), n_D_residues=nd, n_clash_pairs=len(pairs), sse_frac_helix_strand=round(ss, 3),
                    helix_frac=round(float(np.mean(sse == "a")), 3), strand_frac=round(float(np.mean(sse == "b")), 3),
                    bond_ok=int(dev <= 0.15), chiral_ok=int(nd == 0), clash_ok=int(len(pairs) == 0), sse_ok=int(ss >= 0.40))
    except Exception as e:
        return dict(design=name, error=repr(e), bond_ok=0, chiral_ok=0, clash_ok=0, sse_ok=0)


if __name__ == "__main__":
    out, npr, files = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    with Pool(npr) as p: rows = p.map(one, files)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    w = csv.DictWriter(open(out, "w"), keys, delimiter="\t"); w.writeheader(); w.writerows(rows)
    print("checked", len(rows), "errors", sum("error" in r for r in rows))
