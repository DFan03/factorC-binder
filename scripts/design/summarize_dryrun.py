"""Join AF3 scores with tmol pre-gate energies (raw + shell) for both arms; write results tsv and print distribution/pass counts.
Usage: summarize_dryrun.py <run dir> <out tsv>. stdlib."""
import csv, sys, statistics as st
R, out = sys.argv[1:3]
rd = lambda p: list(csv.DictReader(open(p), delimiter="\t"))
sc = rd(f"{R}/refold/af3_scores_all.tsv")
en = {}
for arm, d in (("RFD4+MPNN", "armB_rfd4"), ("BoltzGen", "armA_boltzgen")):
    for mode in ("raw", "shell"):
        for r in rd(f"{R}/{d}/tmol/tmol_{mode}.tsv"):
            en[(arm, r["design"], mode)] = r
def bbname(r):  # backbone key into tmol table
    return r["design_id"].rsplit("_s", 1)[0].replace("rfd4_", "") if r["arm"] == "RFD4+MPNN" else r["design_id"]
rows = []
for r in sc:
    b = bbname(r); o = dict(r)
    for mode in ("raw", "shell"):
        e = en[(r["arm"], b, mode)]
        for k in ("total", "lj", "lk", "hbond", "elec", "n_shell_binder_res", "top5_binder_res"):
            o[f"e_{mode}_{k}"] = e[k]
    o["pre_gate_pass"] = int(float(o["e_raw_total"]) < 0)
    f = lambda k: float(o[k])
    o["g1_0.8"] = int(f("ptm") >= 0.8 and f("plddt_binder") >= 80); o["g1_0.7"] = int(f("ptm") >= 0.7 and f("plddt_binder") >= 70)
    o["n624_contact_ok"] = int(f("n_binder_res_4.5A_N624sc") >= 1)
    o["all_gates_0.7"] = int(o["pre_gate_pass"] and o["g1_0.7"] and o["n624_contact_ok"])
    rows.append(o)
keys = list(rows[0]); w = csv.DictWriter(open(out, "w"), keys, delimiter="\t"); w.writeheader(); w.writerows(rows)
for arm in ("RFD4+MPNN", "BoltzGen"):
    a = [r for r in rows if r["arm"] == arm]; g = lambda k: [float(r[k]) for r in a]
    print(arm, "n", len(a), "pre_gate", sum(r["pre_gate_pass"] for r in a), "g1_0.8", sum(r["g1_0.8"] for r in a), "g1_0.7", sum(r["g1_0.7"] for r in a),
          "n624ok", sum(r["n624_contact_ok"] for r in a), "all", sum(r["all_gates_0.7"] for r in a))
    for k in ("ptm", "iptm", "plddt_binder", "ipsae", "rmsd_binder", "n_binder_res_4.5A_N624sc", "n624_design_struct"):
        v = sorted(g(k)); print("  ", k, "min %.2f med %.2f max %.2f" % (v[0], st.median(v), v[-1]))
    print("  ptm>=0.7:", [(r["design_id"], r["ptm"], r["iptm"], r["plddt_binder"], r["n_binder_res_4.5A_N624sc"], r["pre_gate_pass"]) for r in a if float(r["ptm"]) >= 0.7])
    print("  n624 contact>=1:", [(r["design_id"], r["ptm"], r["rmsd_binder"]) for r in a if r["n624_contact_ok"]])
