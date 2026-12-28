#!/usr/bin/env python3
"""Build af3_hall/solubility_reference.json: natural-range thresholds of the solubility-loss features, label-free.

Input: a folder of single-chain natural protein structures (.pdb/.cif; see fetch_reference_structures.py: PDB monomers, 50-150 aa, <=2.0 A,
30%-identity representatives). For every structure the SAME features as the loss are computed (chain alone, af3_hall.solubility.chain_features);
thresholds are percentiles of the natural distribution:
The JSON stores the PERCENTILES (p1..p99) of every feature; af3_hall.solubility.thresholds_from_percentiles() turns them into targets at load time
(drivers: stretch target = natural p10 for exposed hydrophobic SASA, p90 for exposed charged SASA, 0 for the pI deficit; guards: p90/p10/p99 limits).
A structure is NOT a solubility label: natural crystallised proteins are only the ruler, the loss rewards going past the typical natural value.
Natural proteins contain Cys/Pro, designed ones do not (small composition shift). Usage: build_solubility_reference.py STRUCT_DIR [--out JSON]
"""
import argparse, datetime, glob, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from af3_hall.config import AA3_TO_1  # noqa: E402
from af3_hall import solubility as sol  # noqa: E402
import surface_residues as sr  # noqa: E402

PCTS = [1, 5, 10, 25, 50, 75, 90, 95, 99]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("struct_dir"); ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "af3_hall", "solubility_reference.json"))
    ap.add_argument("--min-len", type=int, default=50); ap.add_argument("--max-len", type=int, default=150)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.struct_dir, "*.pdb")) + glob.glob(os.path.join(a.struct_dir, "*.cif")))
    rows, used = [], []
    for f in files:
        try:
            chains = sr.read_chains(f)
            ch = next(iter(chains.values()))
            if not (a.min_len <= len(ch.resnames) <= a.max_len):
                continue
            ft = sol.chain_features(ch.resnames, ch.atom_res, ch.elements, ch.xyz, AA3_TO_1)
            rows.append(ft); used.append(os.path.basename(f).split(".")[0])
        except Exception as e:  # skip unreadable structures
            print("skip", f, e, file=sys.stderr)
    if len(rows) < 100:
        raise SystemExit(f"only {len(rows)} usable structures; need >= 100")
    col = lambda k: np.array([r[k] for r in rows], dtype=float)
    pc = lambda k: {f"p{p}": float(np.percentile(col(k), p)) for p in PCTS}
    dist = {k: pc(k) for k in ("hyd", "chg", "hyd_resfrac", "pi_deficit", "pi", "net_charge", "zdens", "max_frac", "entropy", "max_run", "length")}
    thr = sol.thresholds_from_percentiles(dist, 10)  # default stretch target (p10/p90); recomputed at load time for other targets
    out = {"built_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "n_structures": len(rows),
           "length_range": [a.min_len, a.max_len], "source": "RCSB PDB X-ray monomers <=2.0 A, 30% identity representatives (public)",
           "sasa": "Shrake-Rupley 96 pts, probe 1.4 A, chain alone", "thresholds_p10": thr, "percentiles": dist, "pdb_ids": used}
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"{len(rows)} structures -> {a.out}")
    for k, v in thr.items():
        print(f"  {k:11s} target={v['target']:.3f} sigma={v['sigma']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
