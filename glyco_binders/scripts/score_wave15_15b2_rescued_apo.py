#!/usr/bin/env python
"""Score the Wave 15 Track `15-b2` rescued-miniprotein apo AF3 batch (`mb_22`) against the `W11-62` gate.

`W11-62` recalibrated the Stage-0 apo monomer gate for small folds: for `< 90 aa` (or recipe
`15b2_s4_miniprotein`), **pLDDT >= 82, scRMSD <= 2.0 A, pTM >= 0.55** — `pTM >= 0.85` had been
mis-calibrated for `< 90 aa` domains, and an unmasked `8.0 A` polar MPNN bias had stripped the
hydrophobic core (`0/56`, scRMSD `7.6-26.8 A`). This scores the rescued batch with the production
evaluator so the fix can be judged on the same gate.

Reuses `run_wave15_multivalent_s4lock.evaluate_stage0_apo_prediction` verbatim — no reimplementation —
so the numbers are the pipeline's own.

Login-node policy: scRMSD is a Kabsch fit over every predicted and backbone CIF in the batch, which
`CLAUDE.md` classifies as compute. Run on `work`, never on `<CONTROL_HOST>`/Mac.

Usage
-----
    python score_wave15_15b2_rescued_apo.py \
        --manifest-json <DATA_ROOT>/pd/runs/wave15_multivalent_s4lock/rescued_15b2_manifest.json \
        --pred-dir <DATA_ROOT>/pd/runs/wave15_multivalent_s4lock/af3_out_colab/mb_22_15b2_rescued_apo/val_af3 \
        --out-json <DATA_ROOT>/pd/runs/wave15_multivalent_s4lock/wave15_mb22_15b2_apo_scored.json \
        --out-tsv  <DATA_ROOT>/pd/runs/wave15_multivalent_s4lock/wave15_mb22_15b2_apo_scored.tsv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_wave15_multivalent_s4lock as w15  # noqa: E402


def score_entry(entry: dict[str, Any], pred_dir: Path, design_chain: str = "Q") -> dict[str, Any]:
    """Score one manifest entry with the production `W11-62` apo evaluator."""
    name = str(entry["name"])
    d = pred_dir / name
    summ = d / f"{name}_summary_confidences.json"
    conf = d / f"{name}_confidences.json"
    cif = d / f"{name}_model.cif"
    bb = Path(str(entry.get("backbone_cif") or ""))

    row: dict[str, Any] = {
        "name": name,
        "bb_stem": entry.get("bb_stem"),
        "length": int(entry.get("length") or 0),
        "seq_source": entry.get("seq_source"),
        "is_rfd4_native": bool(entry.get("is_rfd4_native")),
        "mpnn_confidence": entry.get("confidence"),
        "hygiene_ok": bool((entry.get("hygiene") or {}).get("hygiene_ok")),
        "n_cys": (entry.get("hygiene") or {}).get("n_cys"),
        "n_pro_total": (entry.get("hygiene") or {}).get("n_pro_total"),
        "n_sequons": (entry.get("hygiene") or {}).get("n_sequons"),
    }
    if not summ.exists() or not cif.exists():
        row["error"] = f"missing prediction files in {d}"
        return row
    try:
        ev = w15.evaluate_stage0_apo_candidate(
            recipe_name="15b2_s4_miniprotein",
            seq_len=int(entry.get("length") or 0),
            summary_json=summ,
            confidences_json=conf if conf.exists() else None,
            pred_cif=cif,
            backbone_cif=bb if bb.exists() else None,
            design_chain=design_chain,
        )
    except Exception as exc:  # noqa: BLE001 - record and continue the sweep
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row
    row.update(ev)
    row["backbone_cif_present"] = bb.exists()
    row["design_chain"] = design_chain
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest-json", type=Path, required=True)
    ap.add_argument("--pred-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-tsv", type=Path, default=None)
    ap.add_argument(
        "--design-chain",
        type=str,
        default="Q",
        help=(
            "Chain ID of the DESIGNED segment inside the RFD4 backbone CIF. Track 15-b2 places the "
            "67-aa miniprotein on chain 'Q' (the assembly is A=317, B/C=138, D=133, Q=67); the "
            "pipeline default of 'B' silently yields scrmsd=None -> scrmsd_ok=False, i.e. a "
            "guaranteed fail indistinguishable from a real scRMSD failure."
        ),
    )
    args = ap.parse_args()

    man = json.loads(args.manifest_json.read_text(encoding="utf-8"))
    entries = man.get("entries") or []
    print(f"[mb22-score] {len(entries)} manifest entries", flush=True)

    rows = [score_entry(e, args.pred_dir, design_chain=args.design_chain) for e in entries]
    scored = [r for r in rows if "error" not in r]
    errs = [r for r in rows if "error" in r]
    passed = [r for r in scored if r.get("passed")]

    def _frac(key: str) -> str:
        n = sum(1 for r in scored if r.get(key))
        return f"{n}/{len(scored)}"

    no_bb = [r for r in scored if not r.get("backbone_cif_present")]
    report = {
        "scored_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gate": "W11-62 small_domain (<90 aa): pLDDT>=82, scRMSD<=2.0 A, pTM>=0.55",
        "manifest_json": str(args.manifest_json),
        "pred_dir": str(args.pred_dir),
        "design_chain": args.design_chain,
        "n_entries": len(entries),
        "n_scored": len(scored),
        "n_errors": len(errs),
        "n_passed": len(passed),
        "n_missing_backbone_cif": len(no_bb),
        "pass_ids": [r["name"] for r in passed],
        "results": rows,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=1), encoding="utf-8")

    if args.out_tsv:
        cols = [
            "name", "bb_stem", "length", "seq_source", "mpnn_confidence", "passed",
            "apo_ptm", "apo_plddt", "apo_scrmsd_A", "ptm_ok", "plddt_ok", "scrmsd_ok",
            "ptm_min", "plddt_min", "scrmsd_max", "backbone_cif_present", "design_chain",
            "hygiene_ok", "n_cys", "n_pro_total", "n_sequons", "error",
        ]
        with args.out_tsv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", extrasaction="ignore")
            w.writeheader()
            for r in sorted(rows, key=lambda x: (not x.get("passed"), x.get("apo_scrmsd_A") or 1e9)):
                w.writerow(r)

    print(f"\n=== mb_22 / Track 15-b2 rescued apo — {report['gate']} ===")
    print(f"scored {len(scored)}/{len(entries)}  errors {len(errs)}  missing backbone CIF {len(no_bb)}")
    print(f"  pTM    >= 0.55 : {_frac('ptm_ok')}")
    print(f"  pLDDT  >= 82   : {_frac('plddt_ok')}")
    print(f"  scRMSD <= 2.0 A: {_frac('scrmsd_ok')}")
    print(f"  ALL THREE      : {len(passed)}/{len(scored)}")
    if scored:
        print("\ntop 15 by scRMSD:")
        print(f"  {'name':34s} {'len':>4s} {'src':>12s} {'pTM':>6s} {'pLDDT':>6s} {'scRMSD':>7s} {'pass':>5s}")
        for r in sorted(scored, key=lambda x: (x.get("apo_scrmsd_A") is None, x.get("apo_scrmsd_A") or 1e9))[:15]:
            sr = r.get("apo_scrmsd_A")
            print(
                f"  {r['name'][:34]:34s} {r['length']:4d} {str(r['seq_source'])[:12]:>12s} "
                f"{r.get('apo_ptm', 0):6.3f} {r.get('apo_plddt', 0):6.2f} "
                f"{('%7.3f' % sr) if isinstance(sr, (int, float)) else '      -'} {str(r.get('passed')):>5s}"
            )
    for r in errs[:5]:
        print(f"  ERROR {r['name']}: {r['error']}")
    print(f"\nreport -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
