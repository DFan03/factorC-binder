"""control_vs_main.tsv: main arm (master_table.tsv) vs control strata (master_table_control.tsv). stdlib only.
Rates are over status=ok sequences. both_pass_* = pipeline definition (includes the N624 buried>=0.75 filter); *_noSASA = fold proxies x pTM/pLDDT gate x
N624 contact x E_N624<0 (drops the SASA criterion, the fair comparison for stratum A). main_same_settings = main rows with the control's MPNN settings."""
import csv, os, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from big_common import RUN
COLS = ["group", "n_backbones", "n_seqs", "n_ok", "gate_0.8", "gate_0.7", "both_pass_0.8", "both_pass_0.7", "both_pass_noSASA_0.8", "both_pass_noSASA_0.7",
        "median_iptm", "median_rmsd_binder_ca", "frac_n624_contact"]
def rd(p): return list(csv.DictReader(open(p), delimiter="\t")) if os.path.exists(p) and os.path.getsize(p) else []
def fl(r, k):
    try: v = float(r.get(k, "")); return v if v == v else None
    except ValueError: return None
def frac(rows, f): return round(sum(1 for r in rows if f(r)) / len(rows), 4) if rows else ""
def med(rows, k):
    v = [x for x in (fl(r, k) for r in rows) if x is not None]; return round(statistics.median(v), 4) if v else ""
def one(r, k): return r.get(k) == "1"
def nosasa(r, t): return one(r, f"fold_pass_{t}") and one(r, "contact_ok") and one(r, "E_n624_ok")
def summarize(name, rows):
    ok = [r for r in rows if r.get("status") == "ok"]
    d = {"group": name, "n_backbones": len({r["source_design"] for r in rows}), "n_seqs": len(rows), "n_ok": len(ok)}
    for t in ("0.8", "0.7"):
        d[f"gate_{t}"] = frac(ok, lambda r: one(r, f"gate_{t}")); d[f"both_pass_{t}"] = frac(ok, lambda r: one(r, f"both_pass_{t}"))
        d[f"both_pass_noSASA_{t}"] = frac(ok, lambda r: nosasa(r, t))
    d.update(median_iptm=med(ok, "iptm"), median_rmsd_binder_ca=med(ok, "rmsd_binder_ca"), frac_n624_contact=frac(ok, lambda r: one(r, "contact_ok")))
    return d
def build(main, ctrl):
    out = [summarize("main", main)]
    if ctrl:
        sk = lambda r: (r.get("mpnn_model"), r.get("mpnn_T"), r.get("mpnn_bias"))
        same = {sk(r) for r in ctrl}; out.append(summarize("main_same_settings", [r for r in main if sk(r) in same]))
        for s in sorted({r.get("stratum", "") for r in ctrl}): out.append(summarize("control_" + s, [r for r in ctrl if r.get("stratum") == s]))
        out.append(summarize("control_all", ctrl))
    return out
def main(run=RUN):
    rows = build(rd(run + "/master_table.tsv"), rd(run + "/master_table_control.tsv")); p = run + "/control_vs_main.tsv"
    with open(p, "w") as f:
        w = csv.DictWriter(f, COLS, delimiter="\t"); w.writeheader(); w.writerows(rows)
    print(p); [print(r) for r in rows]
if __name__ == "__main__": main(sys.argv[1] if len(sys.argv) > 1 else RUN)
