"""Illustrative whole-enzyme check: where does the AF3-predicted binder sit on the whole proenzyme vs the designed (relaxed) complex?
Usage: illustrative_full_analyze.py designs.tsv (name,source_design_id,batch,sequence) af3_out_dir relaxed_root out.tsv   (env with numpy+biopython, e.g. mpnn)
AF3 chain A = 994 aa proenzyme (UniProt = idx+25), chain B = binder. Designed complex: chain A = Sushi fragment (located in the full sequence by exact match), chain B = binder.
Columns: iptm, ptm, binder_chain_ptm, ranking_score; min_dist_N624_sidechain / _CA (binder heavy atoms; side chain = non N,CA,C,O heavy atoms);
n_iface_5A (target residues with any heavy atom <=5 A of binder), frac_iface_within10_N624 (iface residues with any heavy atom <=10 A of any N624 heavy atom);
binder_ca_rmsd (AF3 binder vs designed binder, superposed on binder CA); region_rmsd_N624 (target-aligned: CA of fragment residues with CA <=12 A of N624 CA in the design,
superposed on those CAs, RMSD over them); at_N624 = frac_iface_within10_N624 >= 0.5. Single prediction per design (1 seed, 1 sample): illustrative only."""
import csv, glob, json, os, sys
import numpy as np
from Bio.PDB import MMCIFParser, PDBParser, NeighborSearch
from Bio.PDB.Polypeptide import three_to_index, index_to_one
OFF = 25
designs, out_dir, rel_root, out = sys.argv[1:5]

def seq(chain): return "".join(index_to_one(three_to_index(r.get_resname())) for r in chain if r.id[0] == " ")
def heavy(res): return [a for a in res if a.element != "H"]
def kabsch(P, Q):  # rotation+translation moving P onto Q; returns rmsd
    pc, qc = P.mean(0), Q.mean(0); H = (P - pc).T @ (Q - qc); U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T)); R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, pc, qc
def rmsd_after(P, Q):
    R, pc, qc = kabsch(P, Q); return float(np.sqrt((((P - pc) @ R.T + qc - Q) ** 2).sum(1).mean()))
def ca(res): return res["CA"].coord

rows = []
for r in csv.DictReader(open(designs), delimiter="\t"):
    n, did, batch = r["name"], r["source_design_id"], r["batch"]
    d = glob.glob(f"{out_dir}/{n.lower()}") + glob.glob(f"{out_dir}/{n}")
    m = glob.glob(f"{d[0]}/*_model.cif") if d else []
    if not m: rows.append({"name": n, "design_id": did, "status": "missing"}); continue
    af = MMCIFParser(QUIET=True).get_structure(n, m[0])[0]; dz = PDBParser(QUIET=True).get_structure(n, f"{rel_root}/{batch}/relaxed/{did}.pdb")[0]
    A = {x.id[1]: x for x in af["A"]}; B = list(af["B"].get_residues())
    assert A[624 - OFF].get_resname() == "ASN" and len(A) == 994, n
    bseq = seq(af["B"]); assert bseq == seq(dz["B"]) == r["sequence"], f"{n}: binder sequence mismatch"
    fseq = seq(dz["A"]); off = seq(af["A"]).find(fseq); assert off >= 0, f"{n}: design target not found in full sequence"
    n624 = A[624 - OFF]; side = [a for a in heavy(n624) if a.get_id() not in ("N", "CA", "C", "O")]
    bat = [a for x in B for a in heavy(x)]
    dist = lambda xs: min(float(np.linalg.norm(x.coord - y.coord)) for x in xs for y in bat)
    ns = NeighborSearch([a for x in A.values() for a in heavy(x)])
    iface = {t.id[1] for a in bat for t in ns.search(a.coord, 5.0, "R")}
    n624_atoms = np.array([a.coord for a in heavy(n624)])
    near = [i for i in iface if np.linalg.norm(np.array([a.coord for a in heavy(A[i])])[:, None] - n624_atoms[None], axis=2).min() <= 10.0]
    # binder CA RMSD (own backbone)
    bd = [x for x in dz["B"] if x.id[0] == " "]
    brm = rmsd_after(np.array([ca(x) for x in B]), np.array([ca(x) for x in bd]))
    # enzyme region around N624, target-aligned
    dres = [x for x in dz["A"] if x.id[0] == " "]; k624 = 624 - OFF - 1 - off  # index in fragment
    c624 = ca(dres[k624]); sel = [i for i, x in enumerate(dres) if np.linalg.norm(ca(x) - c624) <= 12.0]
    rrm = rmsd_after(np.array([ca(A[off + 1 + i]) for i in sel]), np.array([ca(dres[i]) for i in sel]))
    sj = json.load(open(glob.glob(f"{d[0]}/*_summary_confidences.json")[0]))
    rk = float(next(csv.DictReader(open(glob.glob(f"{d[0]}/*_ranking_scores.csv")[0])))["ranking_score"])
    f10 = len(near) / len(iface) if iface else 0.0
    rows.append({"name": n, "design_id": did, "status": "ok", "iptm": sj["iptm"], "ptm": sj["ptm"], "binder_chain_ptm": sj["chain_ptm"][1], "ranking_score": round(rk, 3),
                 "min_dist_N624_sidechain": round(dist(side), 2), "min_dist_N624_CA": round(dist([n624["CA"]]), 2), "n_iface_5A": len(iface),
                 "frac_iface_within10_N624": round(f10, 3), "binder_ca_rmsd": round(brm, 2), "region_rmsd_N624": round(rrm, 2), "n_region_res": len(sel), "at_N624": int(f10 >= 0.5)})
keys = list(dict.fromkeys(k for r in rows for k in r))
with open(out, "w") as f:
    w = csv.DictWriter(f, keys, delimiter="\t", lineterminator="\n"); w.writeheader(); w.writerows(rows)
ok = [r for r in rows if r["status"] == "ok"]
print(f"n {len(rows)} ok {len(ok)} at_N624 {sum(r['at_N624'] for r in ok)} elsewhere {sum(1 - r['at_N624'] for r in ok)}")
