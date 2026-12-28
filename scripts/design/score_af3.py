"""Gate 1 + post-refold metrics from AF3 outputs (one predictor). Env chai1 or mpnn (numpy, biopython). Parallel over designs.
Usage: score_af3.py <designs.tsv> <af3 out dir> <out tsv> [nproc]
Per design: ptm, iptm, binder mean pLDDT (atom-level, binder atoms), ipSAE (Dunbrack, PAE cutoff 10, d0 per-residue
1.24*(max(L,27)-15)^(1/3)-1.8, max over both directions), interface PAE, binder CA RMSD design-vs-refold after CA superposition on the target,
n binder residues within 4.5 A of the N624 side-chain heavy atoms (post-refold N624 check)."""
import csv, json, sys
from multiprocessing import Pool
import numpy as np
from Bio.PDB import MMCIFParser, PDBParser, NeighborSearch

N624_IDX = 624 - 574   # 0-based index in the 63-aa target
CUT = 4.5
BACKBONE = {"N", "CA", "C", "O"}


def load(p):
    return (PDBParser(QUIET=True) if str(p).endswith(".pdb") else MMCIFParser(QUIET=True)).get_structure("s", str(p))[0]


def kabsch(P, Q):
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt, pc, qc


def ipsae(pae, nA, cutoff=10.0):
    best = 0.0
    d0 = lambda L: 1.24 * (max(L, 27) - 15) ** (1 / 3) - 1.8
    for blk in (pae[:nA, nA:], pae[nA:, :nA]):
        for i in range(blk.shape[0]):
            v = blk[i] < cutoff
            if v.any():
                best = max(best, float((1 / (1 + (blk[i][v] / d0(int(v.sum()))) ** 2)).mean()))
    return best


def n624_contacts(A, B):
    sc = [a for a in A[N624_IDX] if a.get_id() not in BACKBONE and a.element != "H"]
    ns = NeighborSearch([a for r in B for a in r])
    return len({ns_hit.get_parent().get_id()[1] for a in sc for ns_hit in ns.search(a.coord, CUT)})


def one(args):
    r, d = args
    i = r["design_id"]; o = {"arm": r["arm"], "design_id": i, "length": r["length"], "sequence": r["sequence"]}
    o["has_C_or_P"] = int(bool(set("CP") & set(r["sequence"])))  # user rule: C/P in binder = excluded
    try:
        s = json.load(open(f"{d}/{i}/{i}_summary_confidences.json"))
        c = json.load(open(f"{d}/{i}/{i}_confidences.json"))
        m = load(f"{d}/{i}/{i}_model.cif")
        A = [x for x in m["A"] if x.id[0] == " "]; B = [x for x in m["B"] if x.id[0] == " "]
        pae = np.array(c["pae"]); nA = len(A)
        pl = np.array(c["atom_plddts"]); ch = np.array(c["atom_chain_ids"])
        o.update(ptm=s["ptm"], iptm=s["iptm"], plddt_binder=float(pl[ch == "B"].mean()), plddt_target=float(pl[ch == "A"].mean()),
                 ipsae=ipsae(pae, nA), ipae=float(0.5 * (pae[:nA, nA:].mean() + pae[nA:, :nA].mean())))
        dm = load(r["design_struct"]); dA = [x for x in dm["A"] if x.id[0] == " "]; dB = [x for x in dm["B"] if x.id[0] == " "]
        R, pc, qc = kabsch(np.array([x["CA"].coord for x in A]), np.array([x["CA"].coord for x in dA]))
        bca = (np.array([x["CA"].coord for x in B]) - pc) @ R + qc
        dbca = np.array([x["CA"].coord for x in dB])
        o["rmsd_binder"] = float(np.sqrt(((bca - dbca) ** 2).sum(1).mean())) if len(bca) == len(dbca) else float("nan")
        o["n_binder_res_4.5A_N624sc"] = n624_contacts(A, B)
        o["n624_design_struct"] = n624_contacts(dA, dB)
    except Exception as e:
        o["error"] = repr(e)
    return o


if __name__ == "__main__":
    des, d, out = sys.argv[1:4]; npr = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    rows = list(csv.DictReader(open(des), delimiter="\t"))
    with Pool(npr) as p:
        res = p.map(one, [(r, d) for r in rows])
    keys = list(dict.fromkeys(k for r in res for k in r))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, keys, delimiter="\t"); w.writeheader()
        for r in res: w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    print("scored", len(res), "errors", sum("error" in r for r in res), "excluded for C/P", sum(r["has_C_or_P"] for r in res))
