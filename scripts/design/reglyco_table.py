"""Compact per-design table from the reglyco_score.py TSV: seed means per design x glycan, headline glycan_block_score.
glycan_block_score [SUGGESTION] = mean over seeds of frac_lt3 (fraction of target-only conformers with min glycan-binder
distance < 3 A) for the headline glycan label (saturates at ~1). glycan_block_score_v2 [SUGGESTION] = mean over seeds of v2_frac17
(mean fraction of glycan heavy atoms, first sugar excluded, within 1.7 A of the binder over target-only conformers; 0..1, no ties).
Output columns: name, glycan_block_score, glycan_block_score_v2, then per glycan label: <label>:<metric> for METRICS
(:score = acceptance-based, :v2_* from reglyco_rescore_saved.py / reglyco_score.py). Stdlib only."""
import argparse
import csv
import statistics
from collections import defaultdict

METRICS = ["frac_lt3", "frac_lt1.7", "median_mind", "score", "acc_without", "v2_frac17", "v2_n3", "v2_median_mind"]


def summarize(rows: list[dict], headline: str) -> tuple[list[str], list[list]]:
    """Seed-mean per (complex, glycan, metric); raises if the headline glycan is missing."""
    acc = defaultdict(list)
    for r in rows:
        for m in METRICS:
            acc[(r["complex"], r["glycan"], m)].append(float(r[m]))
    labels = sorted({r["glycan"] for r in rows})
    if headline not in labels:
        raise ValueError(f"headline glycan {headline!r} not in {labels}")
    head = ["name", "glycan_block_score", "glycan_block_score_v2"] + [f"{g}:{m}" for g in labels for m in METRICS]
    out = []
    for c in sorted({r["complex"] for r in rows}):
        out.append([c, round(statistics.mean(acc[(c, headline, "frac_lt3")]), 4),
                           round(statistics.mean(acc[(c, headline, "v2_frac17")]), 4)]
                   + [round(statistics.mean(acc[(c, g, m)]), 4) for g in labels for m in METRICS])
    return head, out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--headline", required=True, help="glycan label used for glycan_block_score")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.scores, newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    head, out = summarize(rows, a.headline)
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(head)
        w.writerows(out)


if __name__ == "__main__":
    main()
