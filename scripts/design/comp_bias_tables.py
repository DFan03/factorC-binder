"""Tables for the MPNN composition-bias slice (settings ctl/a05/a10/mix x designs x NSEQ sequences).
  merge   <out designs.tsv> <setting=designs.tsv> ...  : prefix design_id with '<setting>__', hard C/P check, id-collision check
  summary <table.tsv> <summary.tsv>                    : per-setting composition + refold metric median/max + pass counts
Composition: ala_frac (pooled over residues), top_res_frac (mean per-sequence most-common-residue fraction), unique_frac (distinct / total sequences).
Metrics (median, max): iptm, ptm, plddt_binder, rmsd_binder_ca (to RFD4 design; max also reported as min), ipsae. Counts: gate_0.7, gate_0.8, bind_pass, both_pass_0.7, both_pass_0.8."""
import argparse
import csv
import logging
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dryrun_table import check_cp, num, read_tsv, write_rows  # noqa: E402

log = logging.getLogger("comp_bias_tables")
SEP = "__"
METRICS = ("iptm", "ptm", "plddt_binder", "rmsd_binder_ca", "ipsae")
COUNTS = ("gate_0.7", "gate_0.8", "bind_pass", "both_pass_0.7", "both_pass_0.8")


def merge(out: Path, parts: dict[str, Path]) -> list[dict]:
    """Concatenate per-setting designs tsvs with '<setting>__' id prefix; raises on C/P or duplicate ids."""
    rows = []
    for setting, p in parts.items():
        for r in read_tsv(p):
            rows.append({**r, "design_id": f"{setting}{SEP}{r['design_id']}", "setting": setting})
    check_cp([r["sequence"] for r in rows])
    ids = [r["design_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate design ids after merge")
    keys = ["arm", "design_id", "length", "sequence", "design_struct", "setting"]
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys, delimiter="\t", extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    return rows


def composition(seqs: list[str]) -> dict:
    """ala_frac, top_res_frac, unique_frac of one-letter sequences (NaN when empty)."""
    if not seqs:
        return {"ala_frac": float("nan"), "top_res_frac": float("nan"), "unique_frac": float("nan")}
    allres = "".join(seqs)
    top = [Counter(s).most_common(1)[0][1] / len(s) for s in seqs]
    return {"ala_frac": allres.count("A") / len(allres), "top_res_frac": float(np.mean(top)), "unique_frac": len(set(seqs)) / len(seqs)}


def summarize(rows: list[dict]) -> list[dict]:
    """One summary row per setting (order of first appearance); rows are table.tsv dicts (numeric fields already converted)."""
    out = []
    for s in dict.fromkeys(r["setting"] for r in rows):
        g = [r for r in rows if r["setting"] == s]
        check_cp([r["sequence"] for r in g])
        rec = {"setting": s, "n_seq": len(g), "cp_total": sum(r["cp_count"] for r in g), **composition([r["sequence"] for r in g])}
        for m in METRICS:
            v = np.array([r[m] for r in g], float)
            rec[f"{m}_median"] = float(np.nanmedian(v)); rec[f"{m}_{'min' if m == 'rmsd_binder_ca' else 'max'}"] = float(np.nanmin(v) if m == "rmsd_binder_ca" else np.nanmax(v))
        rec.update({c: int(sum(r[c] for r in g)) for c in COUNTS})
        out.append(rec)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["merge", "summary"])
    ap.add_argument("out_or_table"); ap.add_argument("rest", nargs="+")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if a.stage == "merge":
        rows = merge(Path(a.out_or_table), {kv.split("=", 1)[0]: Path(kv.split("=", 1)[1]) for kv in a.rest})
        log.info("merged %d sequences, C/P ok", len(rows))
    else:
        rows = [{k: num(v) for k, v in r.items()} for r in read_tsv(Path(a.out_or_table))]
        for r in rows:  # table.tsv rows carry design_id '<setting>__...'
            r["setting"] = r["design_id"].split(SEP, 1)[0]
        write_rows(summarize(rows), Path(a.rest[0]))
        log.info("summary written %s", a.rest[0])


if __name__ == "__main__":
    main()
