"""Add the continuous v2 clash measures to an existing reglyco_score.py run WITHOUT new ReGlyco runs: re-reads
<workdir>/<complex>/<glycan>_s<seed>_none/{without/ensemble.pdb, with_binder.pdb} for every row of --scores and writes --out
(all old columns + v2_frac17, v2_n3, v2_median_mind; first sugar bonded to Asn excluded). Needs numpy."""
import argparse
import csv
from pathlib import Path

import reglyco_score as rs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--binder-chain", default="B")
    a = ap.parse_args()
    with open(a.scores, newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    for r in rows:
        wd = Path(a.workdir) / r["complex"] / f"{r['glycan']}_s{r['seed']}_{r['control']}"
        binder = [ln for ln in rs.read_pdb_lines(wd / "with_binder.pdb") if rs.chain_of(ln) == a.binder_chain]
        r.update({k: round(v, 4) for k, v in rs.continuous_metrics(rs.models_heavy_xyz(wd / "without" / "ensemble.pdb", True), binder).items()})
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
