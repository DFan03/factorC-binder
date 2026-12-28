"""Filter step 2: score refolds (Boltz-2 + Chai-1) for one arm. Env chai1 (numpy, biopython).
Usage: score_designs.py <designs.tsv> <refold arm dir> <epitope tsv> <out tsv>
Metrics per predictor: iptm, binder pLDDT, interface PAE (mean PAE over contacting residue pairs' rows/cols, both directions),
ipSAE (Dunbrack, PAE cutoff 10, max of the two directions), binder CA RMSD design-vs-refold after CA superposition on the target,
epitope residues contacted (heavy atoms < 4.5 A), fraction of contacted target residues that are epitope residues.
Pass: iptm>=0.6 in both, RMSD<=3 in both, >=3 epitope residues contacted in both."""
import csv
import json
import sys

import numpy as np
from Bio.PDB import MMCIFParser, PDBParser, NeighborSearch

NT = 63
CUT = 4.5


def load(path):
    p = PDBParser(QUIET=True) if str(path).endswith(".pdb") else MMCIFParser(QUIET=True)
    return p.get_structure("s", str(path))[0]


def chains_AB(model):
    ch = {c.id: [r for r in c if r.id[0] == " "] for c in model}
    return ch["A"], ch["B"]


def kabsch(P, Q):  # rotation/translation moving P onto Q
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(U @ Vt)); D = np.diag([1, 1, d])
    R = (U @ D @ Vt)
    return R, pc, qc


def ca(res):
    return np.array([r["CA"].coord for r in res])


def contacts(A, B):
    """target residue indices (0-based) and binder indices in contact, plus residue pairs."""
    atoms = [a for r in B for a in r]
    ns = NeighborSearch(atoms)
    ti, bi = set(), set()
    bidx = {id(r): k for k, r in enumerate(B)}
    for k, r in enumerate(A):
        for a in r:
            for hit in ns.search(a.coord, CUT):
                ti.add(k); bi.add(bidx[id(hit.get_parent())])
    return ti, bi


def ipsae(pae, nA, cutoff=10.0):
    best = 0.0
    for blk in (pae[:nA, nA:], pae[nA:, :nA]):
        nrow, ncol = blk.shape
        d0 = lambda L: 1.24 * (max(L, 27) - 15) ** (1 / 3) - 1.8
        for i in range(nrow):
            v = blk[i] < cutoff
            if v.any():
                best = max(best, float((1 / (1 + (blk[i][v] / d0(int(v.sum()))) ** 2)).mean()))
    return best


def score(struct, pae, iptm, des_ca, epi):
    A, B = chains_AB(load(struct))
    assert len(A) == NT, len(A)
    ti, bi = contacts(A, B)
    R, pc, qc = kabsch(ca(A), des_ca[0])
    bca = (ca(B) - pc) @ R + qc
    rmsd = float(np.sqrt(((bca - des_ca[1]) ** 2).sum(1).mean())) if len(bca) == len(des_ca[1]) else float("nan")
    bf = np.array([r["CA"].get_bfactor() for r in B]); bf = bf * 100 if bf.max() <= 1.0 else bf
    nA = len(A)
    if ti:
        rows = sorted(ti); cols = [nA + j for j in sorted(bi)]
        ipae = float(0.5 * (pae[np.ix_(rows, cols)].mean() + pae[np.ix_(cols, rows)].mean()))
    else:
        ipae = float("nan")
    ep_hit = {k for k in ti if epi[k]}
    return dict(iptm=iptm, plddt_binder=float(bf.mean()), ipae=ipae, ipsae=ipsae(pae, nA), rmsd=rmsd,
                n_epi=len(ep_hit), frac_epi=(len(ep_hit) / len(ti)) if ti else 0.0)


def main():
    designs, arm_dir, epitope, out = sys.argv[1:5]
    episet = {int(r["resnum"]) for r in csv.DictReader(open(epitope), delimiter="\t")}
    epi = np.array([574 + k in episet for k in range(NT)])
    rows = list(csv.DictReader(open(designs), delimiter="\t"))
    outrows = []
    for r in rows:
        i = r["design_id"]
        A, B = chains_AB(load(r["design_struct"]))
        des = (ca(A), ca(B)); dti, _ = contacts(A, B)
        rec = dict(arm=r["arm"], design_id=i, length=r["length"], sequence=r["sequence"],
                   design_n_epi=len({k for k in dti if epi[k]}))
        # Boltz-2
        try:
            b = f"{arm_dir}/boltz2_out/boltz_results_boltz2/predictions/{i}"
            conf = json.load(open(f"{b}/confidence_{i}_model_0.json"))
            pae = np.load(f"{b}/pae_{i}_model_0.npz")["pae"]
            m = score(f"{b}/{i}_model_0.cif", pae, conf["iptm"], des, epi)
        except Exception as e:  # report, do not hide
            print("boltz2 FAIL", i, repr(e)); m = {}
        rec.update({f"boltz_{k}": v for k, v in m.items()})
        # Chai-1
        try:
            c = f"{arm_dir}/chai1_out/{i}/seed-1"
            sc = np.load(f"{c}/scores.model_idx_0.npz")
            pae = np.load(f"{c}/pae.model_idx_0.npy")
            m = score(f"{c}/pred.model_idx_0.cif", pae, float(sc["iptm"]), des, epi)
        except Exception as e:
            print("chai1 FAIL", i, repr(e)); m = {}
        rec.update({f"chai_{k}": v for k, v in m.items()})
        g = lambda k: rec.get(k, float("nan"))
        rec["has_C_or_P"] = int(bool(set("CP") & set(r["sequence"])))  # user rule: C/P in binder = excluded
        rec["pass"] = int(not rec["has_C_or_P"] and g("boltz_iptm") >= 0.6 and g("chai_iptm") >= 0.6 and g("boltz_rmsd") <= 3 and g("chai_rmsd") <= 3
                          and g("boltz_n_epi") >= 3 and g("chai_n_epi") >= 3)
        outrows.append(rec)
    keys = list(dict.fromkeys(k for r in outrows for k in r))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, keys, delimiter="\t"); w.writeheader()
        for r in outrows:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    print("scored", len(outrows), "passed", sum(r["pass"] for r in outrows), "excluded for C/P", sum(r["has_C_or_P"] for r in outrows))


if __name__ == "__main__":
    main()
