"""Per-site confidence of every collected model (is the epitope loop 'reproducible' or really uncertain?). Env pymol.
  python site_confidence.py [--out DIR] [--win 8]
For each model (models/*.cif, residues renumbered to UniProt) and each key Asn (523/624/767): mean/min pLDDT (CA B-factor) in the
sequence window +-win AND in the 3D patch (all residues with CA within --radius A of the Asn CA in that model, any sequence distance), vs the mean pLDDT of the whole model. Writes site_confidence.tsv. pLDDT scale of B-factor: AF3/Chai-1/Boltz-2 0-100
(checked by max value; AFDB control 0-100). Companion of compare_models.py (local RMSD heatmaps = geometric agreement)."""
import argparse, csv, json, os
import numpy as np
from pymol import cmd
REF = "<DATA_ROOT>/pd/inputs/factorC/reference/AF-P28175-F1-model_v6.cif"
MANIFEST = "<DATA_ROOT>/pd/inputs/factorC/manifest.json"
HOT = (523, 624, 767)

def load_b(path, entry, tag):
    """returns {uniprot_resi: (pLDDT, xyz of CA)}"""
    cmd.delete("all"); cmd.load(path, tag)
    chains = {c["id"]: c["start"] for c in entry["chains"]} if entry else {}
    d = {}
    for a in cmd.get_model(f"{tag} and polymer and name CA").atom:
        d[int(a.resi) + (chains.get(a.chain, 1) - 1 if entry else 0)] = (a.b, np.array(a.coord))
    return d

def patch(d, n, radius):
    """spatial epitope patch: residues whose CA is within `radius` A of the Asn CA IN THIS MODEL (any sequence distance)"""
    if n not in d: return []
    c = d[n][1]
    return [r for r, (_, x) in d.items() if np.linalg.norm(x - c) <= radius]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="<DATA_ROOT>/pd/runs/factorC_all"); ap.add_argument("--win", type=int, default=8); ap.add_argument("--radius", type=float, default=10.0)
    a = ap.parse_args()
    man = {e["name"]: e for e in json.load(open(MANIFEST))["entries"]}
    rows = list(csv.DictReader(open(f"{a.out}/index.tsv"), delimiter="\t"))
    items = [("AFDB_control", load_b(REF, None, "ref"))]
    for r in sorted(rows, key=lambda r: (r["construct"], r["tool"])):
        items.append((f'{r["tool"]}__{r["construct"]}', load_b(f'{a.out}/models/{r["tool"]}__{r["construct"]}.cif', man.get(r["construct"]), "m")))
    with open(f"{a.out}/site_confidence.tsv", "w") as f:
        f.write("model\tmodel_mean_pLDDT\t" + "\t".join(f"N{n}_win_mean\tN{n}_win_min\tN{n}_patch_mean\tN{n}_patch_min\tN{n}_patch_n" for n in HOT) + "\n")
        for name, d in items:
            allm = np.mean([v[0] for v in d.values()]); out = [name, f"{allm:.1f}"]
            for n in HOT:
                v = [d[r][0] for r in range(n - a.win, n + a.win + 1) if r in d]
                out += [f"{np.mean(v):.1f}", f"{np.min(v):.1f}"] if v else ["", ""]
                pr = patch(d, n, a.radius); pv = [d[r][0] for r in pr]
                out += [f"{np.mean(pv):.1f}", f"{np.min(pv):.1f}", str(len(pv))] if pv else ["", "", ""]
            f.write("\t".join(out) + "\n")
    print("wrote", f"{a.out}/site_confidence.tsv")
main()
