"""Per-design summary of an af3_scores.tsv (min-max iptm/ptm/plddt/rmsd, n with N624 contact). Usage: diag_summary.py <scores.tsv> [group-regex-split '_s']"""
import csv, sys, collections
g = collections.defaultdict(list)
for x in csv.DictReader(open(sys.argv[1]), delimiter="\t"):
    g[x["design_id"].rsplit("_s", 1)[0]].append(x)
for k, v in g.items():
    f = lambda c: [float(y[c]) for y in v]
    print(k, len(v), "iptm %.2f-%.2f ptm %.2f-%.2f plddt %.0f-%.0f rmsd %.1f-%.1f ipsae max %.3f contact>0: %d" % (
        min(f("iptm")), max(f("iptm")), min(f("ptm")), max(f("ptm")), min(f("plddt_binder")), max(f("plddt_binder")),
        min(f("rmsd_binder")), max(f("rmsd_binder")), max(f("ipsae")), sum(int(y["n_binder_res_4.5A_N624sc"]) > 0 for y in v)))
