"""Per-variant summary for the MPNN model-variant sweep: sequence composition + refold metrics + pass counts.
Input: dryrun_table.tsv (rows whose design_id starts '<variant>__'). Output: table.tsv (rows + variant/design/composition columns) and summary.tsv (one row per variant).
Composition per variant: ala_frac (all residues pooled), top_res_frac (mean over sequences of the most-common-residue fraction), unique_frac (distinct sequences / sequences).
Metrics per variant: median and max of ipTM, pTM, binder pLDDT, binder CA RMSD to the RFD4 design, ipSAE; counts of gate_0.7, gate_0.8, bind_pass, both_pass_0.7/0.8."""
import argparse
import logging
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dryrun_table import check_cp, read_tsv, write_rows, num

log = logging.getLogger("mpnn_tune_summary")
SEP = "__"
METRICS = ("iptm", "ptm", "plddt_binder", "rmsd_binder_ca", "ipsae")
COUNTS = ("gate_0.7", "gate_0.8", "bind_pass", "both_pass_0.7", "both_pass_0.8")


def split_id(design_id: str) -> tuple[str, str]:
    """'<variant>__<design>_sK' -> (variant, '<design>'); raises ValueError without the separator."""
    if SEP not in design_id:
        raise ValueError(f"design_id without variant prefix: {design_id}")
    variant, rest = design_id.split(SEP, 1)
    return variant, rest.rsplit("_s", 1)[0]


def composition(seqs: list[str]) -> dict:
    """ala_frac (pooled), top_res_frac (mean per-sequence max residue fraction), unique_frac of a list of one-letter sequences; NaN if empty."""
    if not seqs:
        return {"ala_frac": float("nan"), "top_res_frac": float("nan"), "unique_frac": float("nan")}
    allres = "".join(seqs)
    top = [max(Counter(s).values()) / len(s) for s in seqs]
    return {"ala_frac": allres.count("A") / len(allres), "top_res_frac": float(np.mean(top)), "unique_frac": len(set(seqs)) / len(seqs)}


def summarize(rows: list[dict], variants: list[str]) -> list[dict]:
    """One summary row per variant (in the given order); a variant with no rows gets n=0 (explicit shortfall)."""
    out = []
    for v in variants:
        rs = [r for r in rows if r["variant"] == v]
        s = {"variant": v, "n": len(rs), "cp_total": sum(r["cp_count"] for r in rs)}
        s.update(composition([r["sequence"] for r in rs]))
        for m in METRICS:
            vals = [float(r[m]) for r in rs if r[m] == r[m]]
            s[f"{m}_median"] = float(np.median(vals)) if vals else float("nan")
            s[f"{m}_max" if m != "rmsd_binder_ca" else "rmsd_binder_ca_min"] = (max(vals) if m != "rmsd_binder_ca" else min(vals)) if vals else float("nan")
        s.update({c: sum(int(r[c]) for r in rs) for c in COUNTS})
        out.append(s)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", required=True, help="dryrun_table.tsv of the whole sweep")
    ap.add_argument("--variants", required=True, help="comma-separated variant names in report order")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    random.seed(a.seed); np.random.seed(a.seed)
    rows = [{k: num(v) for k, v in r.items()} for r in read_tsv(Path(a.table))]
    check_cp([r["sequence"] for r in rows])
    for r in rows:
        r["variant"], r["source"] = split_id(r["design_id"])
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    first = ["variant", "source", "design_id"]
    write_rows([{**{k: r[k] for k in first}, **{k: v for k, v in r.items() if k not in first}} for r in rows], out / "table.tsv")
    summ = summarize(rows, a.variants.split(","))
    write_rows(summ, out / "summary.tsv")
    log.info("wrote %d rows, %d variants to %s (numpy %s, seed %d)", len(rows), len(summ), out, np.__version__, a.seed)


if __name__ == "__main__":
    main()
