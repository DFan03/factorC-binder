"""rfd4_pass.tsv: RFD4 refold pass criteria (paper S8.1; all_pass_criteria.yaml) computed from our AF3 refolds, next to our own flags. stdlib only.
RFD4 pass = binder pTM >= 0.80 AND min interface PAE <= 1.5 A AND target-aligned binder RMSD <= 2.5 A AND target sequence unchanged.
Here: binder pTM = AF3 summary chain_ptm[1] (chain B = binder; chain A = target); min iPAE = min(chain_pair_pae_min[0][1], [1][0]) (AF3 summary, 2 decimals);
RMSD = rmsd_binder_ca of master_table (CA, not all backbone atoms; fit on target CA; refold vs RFD4 design, unrelaxed); target unchanged: true by construction
(fixed AF3 input). Usage: rfd4_pass.py [run dir]"""
import csv, json, os, sys
RUN = sys.argv[1] if len(sys.argv) > 1 else "<DATA_ROOT>/pd/runs/2026-11-20_N624_big"
def rd(p): return list(csv.DictReader(open(p), delimiter="\t"))
def fl(x):
    try: return float(x)
    except (TypeError, ValueError): return float("nan")
out = []
for arm, tab in (("main", "master_table.tsv"), ("ctrl", "master_table_control.tsv")):
    for r in rd(os.path.join(RUN, tab)):
        o = {"arm": arm, "design_id": r["design_id"], "source_design": r["source_design"], "batch": r["batch"], "status": r.get("status", ""),
             "ptm_complex": r["ptm"], "rmsd_binder_ca": r["rmsd_binder_ca"], "both_pass_0.7": r["both_pass_0.7"], "both_pass_0.8": r["both_pass_0.8"]}
        p = os.path.join(RUN, "down", r["batch"], "af3_out", r["design_id"], r["design_id"] + "_summary_confidences.json")
        try:
            s = json.load(open(p)); m = s["chain_pair_pae_min"]
            o["binder_ptm"] = s["chain_ptm"][1]; o["min_ipae"] = min(m[0][1], m[1][0])
        except Exception: o["binder_ptm"] = o["min_ipae"] = float("nan")
        b, i, d = fl(o["binder_ptm"]), fl(o["min_ipae"]), fl(o["rmsd_binder_ca"])
        o["c_ptm"], o["c_ipae"], o["c_rmsd"] = int(b >= 0.8), int(i <= 1.5), int(d <= 2.5)
        o["rfd4_pass"] = o["c_ptm"] * o["c_ipae"] * o["c_rmsd"]
        out.append(o)
keys = list(out[0]); w = csv.DictWriter(open(os.path.join(RUN, "rfd4_pass.tsv"), "w"), keys, delimiter="\t"); w.writeheader(); w.writerows(out)
for arm in ("main", "ctrl"):
    ok = [o for o in out if o["arm"] == arm and o["status"] == "ok"]
    print(arm, "n_ok", len(ok), "binder_ptm>=0.8", sum(o["c_ptm"] for o in ok), "min_ipae<=1.5", sum(o["c_ipae"] for o in ok), "rmsd<=2.5", sum(o["c_rmsd"] for o in ok),
          "rfd4_pass", sum(o["rfd4_pass"] for o in ok), "| ours both_pass_0.7", sum(o["both_pass_0.7"] == "1" for o in ok),
          "| rfd4_pass & both_pass_0.7", sum(o["rfd4_pass"] and o["both_pass_0.7"] == "1" for o in ok),
          "| ptm&ipae (no rmsd)", sum(o["c_ptm"] * o["c_ipae"] for o in ok))
