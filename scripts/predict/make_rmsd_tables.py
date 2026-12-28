"""Plain-language RMSD tables (markdown) from the compare_models TSVs and site_confidence TSV. Pure python, no compute.
python make_rmsd_tables.py > tables.md   (run from repo root)"""
import csv, statistics as st
H = "figures/predictions/heatmaps/"; T = ("af3", "chai1", "boltz2"); NAME = {"af3": "AF3", "chai1": "Chai-1", "boltz2": "Boltz-2"}
def mat(f):
    r = list(csv.reader(open(f), delimiter="\t")); h = r[0][1:]
    return {(row[0], h[j]): float(v) for row in r[1:] for j, v in enumerate(row[1:]) if v not in ("", "nan")}
def g(m, a, b): return m.get((a, b), m.get((b, a)))
def row(m, con):
    n = lambda t: f"{t}__{con}_bare"
    u = [g(m, "AFDB_control", n(t)) for t in T]
    p = [g(m, n("af3"), n("chai1")), g(m, n("af3"), n("boltz2")), g(m, n("chai1"), n("boltz2"))]
    return u, p
def fmt(x): return "n/a" if x is None else f"{x:.2f}"
def mean(l): l = [x for x in l if x is not None]; return sum(l) / len(l) if l else None
HEAD = "| {} | UniProt vs AF3 | UniProt vs Chai-1 | UniProt vs Boltz-2 | **UniProt vs models (mean)** | AF3 vs Chai-1 | AF3 vs Boltz-2 | Chai-1 vs Boltz-2 | **between the 3 models (mean)** |\n|---|---|---|---|---|---|---|---|---|"
def line(label, u, p): return f"| {label} | " + " | ".join(fmt(x) for x in u) + f" | **{fmt(mean(u))}** | " + " | ".join(fmt(x) for x in p) + f" | **{fmt(mean(p))}** |"
print("### Table 1. Whole enzyme (RMSD in A, lower = more similar)\n")
for fn, title in (("enzyme_global", "all residues superposed at once (dominated by how the domains are arranged relative to each other)"),
                  ("enzyme_per_domain", "each domain (CTLD, Sushi4, protease) superposed separately, then averaged (domain fold only)")):
    m = mat(H + fn + ".tsv"); print(f"**{fn}: {title}**\n\n" + HEAD.format("Form"))
    for con, lab in (("full", "full (proenzyme)"),):
        print(line(lab, *row(m, con)))
    print()
print("### Table 2. Per site, local epitope shape (window +-12 residues around the Asn, superposed on that window only)\n")
SITE = {523: ["CTLD", "CTLD-Sushi4", "full"], 624: ["Sushi4", "CTLD-Sushi4", "Sushi4-Sushi5", "full"], 767: ["S1", "Sushi5-S1", "full"]}
summ = {}
for s, cons in SITE.items():
    m = mat(f"{H}hotspot_N{s}.tsv"); print(f"**N{s}**\n\n" + HEAD.format("Construct")); us, ps = [], []
    for c in cons:
        u, p = row(m, c); us.append(mean(u)); ps.append(mean(p)); print(line(c, u, p))
    summ[s] = (st.median([x for x in us if x is not None]), st.median([x for x in ps if x is not None]), max(x for x in ps if x is not None)); print()
print("### Table 3. Summary per site (median over the constructs above)\n\n| Site | UniProt vs models (A) | between the 3 models (A) | worst construct between models (A) | Verdict |\n|---|---|---|---|---|")
V = lambda p: "stable, easiest" if p < 1 else ("partly stable" if p < 4 else "models disagree, hardest")
for s, (u, p, w) in sorted(summ.items(), key=lambda kv: kv[1][1]): print(f"| N{s} | {u:.2f} | {p:.2f} | {w:.2f} | {V(p)} |")
print("\n### Table 4. Confidence (pLDDT, 0-100; mean over the 3D patch within 10 A of the Asn)\n\n| Site | UniProt AFDB | AF3 | Chai-1 | Boltz-2 |\n|---|---|---|---|---|")
rows = list(csv.DictReader(open("results/predictions_site_confidence.tsv"), delimiter="\t"))
for s in (523, 624, 767):
    out = []
    for tag in ("AFDB_control", "af3", "chai1", "boltz2"):
        v = [float(r[f"N{s}_patch_mean"]) for r in rows if r["model"].startswith(tag) and r[f"N{s}_patch_mean"] and (tag == "AFDB_control" or r["model"].split("__")[1].rsplit("_bare", 1)[0] in SITE[s])]
        out.append(f"{st.median(v):.0f} (range {min(v):.0f}-{max(v):.0f})" if v else "n/a")
    print(f"| N{s} | " + " | ".join(out) + " |")
