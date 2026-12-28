"""Objective model-vs-model comparison (heatmaps) for Factor C predictions. Run in env pymol (needs matplotlib):
  python compare_models.py [--out DIR] [--win 12]
Models = models/*.cif of factorC_all (+ the AFDB control), residues renumbered to UniProt.
Heatmaps (pairwise CA RMSD, A; Kabsch superposition on the compared residues only):
  enzyme_global      all common CA, one superposition (dominated by domain arrangement)
  enzyme_per_domain  mean over CTLD / Sushi4 / S1-protease of RMSD after superposing EACH domain separately (domain fold only)
  hotspot_N523/N624/N767  local window +-win residues around the Asn, local superposition (local conformation of the epitope)
Pairs with <70% of the residues in common are left blank. Also writes the matrices as TSV."""
import argparse, csv, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pymol import cmd

REF = "<DATA_ROOT>/pd/inputs/factorC/reference/AF-P28175-F1-model_v6.cif"
MANIFEST = "<DATA_ROOT>/pd/inputs/factorC/manifest.json"
DOMAINS = {"CTLD": (436, 568), "Sushi4": (574, 636), "S1": (763, 1019)}
HOT = (523, 624, 767)


def load_ca(path, man_entry, tag):
    cmd.delete("all"); cmd.load(path, tag); d = {}
    chains = {c["id"]: c["start"] for c in man_entry["chains"]} if man_entry else {}
    for a in cmd.get_model(f"{tag} and polymer and name CA").atom:
        off = chains.get(a.chain, 1) - 1 if man_entry else 0
        d[int(a.resi) + off] = np.array(a.coord)
    return d


def kabsch_rmsd(P, Q):
    P = P - P.mean(0); Q = Q - Q.mean(0); U, S, Vt = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(U @ Vt)); S[-1] *= d
    return float(np.sqrt(max((P ** 2).sum() + (Q ** 2).sum() - 2 * S.sum(), 0) / len(P)))


def rmsd_on(a, b, resi, minfrac=0.7):
    com = [r for r in resi if r in a and r in b]
    return kabsch_rmsd(np.array([a[r] for r in com]), np.array([b[r] for r in com])) if len(com) >= 5 and len(com) >= minfrac * len(resi) else np.nan


def heat(M, labels, title, path, vmax=None):
    n = len(labels); fig, ax = plt.subplots(figsize=(max(6, .55 * n + 3), max(5, .55 * n + 2)))
    im = ax.imshow(np.ma.masked_invalid(M), cmap="viridis_r", vmin=0, vmax=vmax or np.nanpercentile(M, 95) if np.isfinite(M).any() else 1)
    ax.set_xticks(range(n)); ax.set_yticks(range(n)); ax.set_xticklabels(labels, rotation=90, fontsize=7); ax.set_yticklabels(labels, fontsize=7)
    for i in range(n):
        for j in range(n):
            if np.isfinite(M[i, j]): ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=5.5, color="w" if M[i, j] > (vmax or np.nanpercentile(M, 95)) * .55 else "k")
    ax.set_title(title, fontsize=9); plt.colorbar(im, ax=ax, label="CA RMSD (A)", shrink=.7); plt.tight_layout(); plt.savefig(path, dpi=140); plt.close()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="<DATA_ROOT>/pd/runs/factorC_all"); ap.add_argument("--win", type=int, default=12)
    a = ap.parse_args(); od = f"{a.out}/compare"; os.makedirs(od, exist_ok=True)
    man = {e["name"]: e for e in json.load(open(MANIFEST))["entries"]}
    rows = list(csv.DictReader(open(f"{a.out}/index.tsv"), delimiter="\t"))
    rows.sort(key=lambda r: (r["construct"], r["tool"]))
    M = {"AFDB_control": load_ca(REF, None, "ref")}
    for r in rows: M[f'{r["tool"]}__{r["construct"]}'] = load_ca(f'{a.out}/models/{r["tool"]}__{r["construct"]}.cif', man.get(r["construct"]), "m")
    names = list(M)
    def matrix(sel_names, f):
        n = len(sel_names); X = np.full((n, n), np.nan)
        for i in range(n):
            for j in range(n): X[i, j] = 0.0 if i == j else f(M[sel_names[i]], M[sel_names[j]])
        return X
    def save(X, labs, tag, title, vmax=None):
        heat(X, labs, title, f"{od}/{tag}.png", vmax)
        with open(f"{od}/{tag}.tsv", "w") as f:
            f.write("\t".join([""] + labs) + "\n")
            for l, row in zip(labs, X): f.write(l + "\t" + "\t".join("" if np.isnan(v) else f"{v:.2f}" for v in row) + "\n")
    # enzyme: full-length models (+control)
    full = [n for n in names if n == "AFDB_control" or n.split("__")[1].startswith(("full", "activated"))]
    allr = range(1, 1020)
    save(matrix(full, lambda x, y: rmsd_on(x, y, allr)), full, "enzyme_global", "Enzyme: global CA RMSD (one superposition)")
    def perdom(x, y):
        v = [rmsd_on(x, y, range(lo, hi + 1)) for lo, hi in DOMAINS.values()]; v = [t for t in v if np.isfinite(t)]
        return float(np.mean(v)) if v else np.nan
    save(matrix(full, perdom), full, "enzyme_per_domain", "Enzyme: mean over CTLD/Sushi4/S1 of per-domain-superposed CA RMSD")
    for h in HOT:
        win = range(h - a.win, h + a.win + 1)
        sel = [n for n in names if sum(r in M[n] for r in win) >= .7 * len(win)]
        save(matrix(sel, lambda x, y: rmsd_on(x, y, win)), sel, f"hotspot_N{h}", f"N{h}: local CA RMSD, residues {h - a.win}-{h + a.win} (local superposition)")
    print("heatmaps in", od)

main()
