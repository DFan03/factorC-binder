"""Where does the binder sit on the whole proenzyme? Reads AF3 outputs (chain A = 994 aa, UniProt = idx+25; chain B = binder).
Usage: full_specificity.py <af3 out dir> <designs.tsv (design_id)> <out tsv>. Env with numpy + biopython (mpnn/chai1).
Per design: interface = target residues with any heavy atom within 5 A of the binder. n_iface, frac in Sushi4 window 574-636, frac in epitope (574,575,598,599,622-628),
N624 side-chain contact (binder atom <=4.5 A of N624 sidechain heavy atoms), contact with N523 / N767 (same rule), main off-site region = 50-residue bin of the target
with most interface residues outside 574-636 and its share, ptm, iptm, binder pTM (chain_ptm[1]), min iPAE (chain_pair_pae_min), ipSAE-free (use iptm/min iPAE)."""
import csv, json, os, sys
import numpy as np
from Bio.PDB import MMCIFParser, NeighborSearch
EPI = {574, 575, 598, 599, 622, 623, 624, 625, 626, 627, 628}; OFF = 25
out_dir, designs, out = sys.argv[1:4]
rows = []
for r in csv.DictReader(open(designs), delimiter="\t"):
    i = r["design_id"]; p = f"{out_dir}/{i}/{i}_model.cif"
    if not os.path.exists(p): rows.append({"design_id": i, "status": "missing"}); continue
    s = MMCIFParser(QUIET=True).get_structure(i, p)[0]
    A = {res.id[1]: res for res in s["A"]}; B = list(s["B"].get_residues())
    atomsA = [a for res in A.values() for a in res if a.element != "H"]; ns = NeighborSearch(atomsA)
    iface = set(); sc = {}
    for site in (523, 624, 767):
        sc[site] = 0
    for res in B:
        for a in res:
            if a.element == "H": continue
            for t in ns.search(a.coord, 5.0, "R"):
                iface.add(t.id[1] + OFF)
    def sc_contact(site):
        res = A[site - OFF]; assert res.get_resname() == "ASN", (i, site, res.get_resname())
        side = [a for a in res if a.get_id() not in ("N", "CA", "C", "O") and a.element != "H"]
        bat = [a for rb in B for a in rb if a.element != "H"]
        return int(any(np.linalg.norm(x.coord - y.coord) <= 4.5 for x in side for y in bat))
    n = len(iface); inwin = [u for u in iface if 574 <= u <= 636]; epi = [u for u in iface if u in EPI]
    off = [u for u in iface if not 574 <= u <= 636]
    bins = {}
    for u in off: bins[u // 50 * 50] = bins.get(u // 50 * 50, 0) + 1
    topbin = max(bins, key=bins.get) if bins else ""
    sj = json.load(open(f"{out_dir}/{i}/{i}_summary_confidences.json")); m = sj["chain_pair_pae_min"]
    rows.append({"design_id": i, "status": "ok", "n_iface_target": n, "frac_iface_in_574_636": round(len(inwin) / n, 3) if n else 0,
                 "n_iface_epitope11": len(epi), "n624_sidechain_contact": sc_contact(624), "n523_sidechain_contact": sc_contact(523), "n767_sidechain_contact": sc_contact(767),
                 "n_iface_off_window": len(off), "top_off_bin_start_uniprot": topbin, "top_off_bin_n": bins.get(topbin, 0),
                 "ptm": sj["ptm"], "iptm": sj["iptm"], "binder_ptm": sj["chain_ptm"][1], "min_ipae": min(m[0][1], m[1][0])})
keys = list(dict.fromkeys(k for r in rows for k in r))
with open(out, "w") as f:
    w = csv.DictWriter(f, keys, delimiter="\t", lineterminator="\n"); w.writeheader(); w.writerows(rows)
ok = [r for r in rows if r["status"] == "ok"]
print("n", len(rows), "ok", len(ok), "N624 contact", sum(r["n624_sidechain_contact"] for r in ok), "frac_in_window>=0.8", sum(r["frac_iface_in_574_636"] >= 0.8 for r in ok))
