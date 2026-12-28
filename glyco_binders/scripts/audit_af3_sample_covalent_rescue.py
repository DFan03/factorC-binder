#!/usr/bin/env python
"""Audit whether AF3's non-top-ranked diffusion samples can rescue torn-glycan states (`W11-58`/`W11-64`).

Context
-------
`W11-58` requires `n_broken_glycan_bonds == 0` in every glycan AF3 scorer. The Wave 15 scorer applies
that gate to the single top-ranked model (`<state>_model.cif`) and discards the candidate-state when it
fails. But AF3 writes **5 diffusion samples per seed** (`seed-*_sample-0..4/model.cif`), and covalent
bond tears are a per-sample diffusion artefact, not a property of the design. If a lower-ranked sample
of the same state is covalently intact, the state is recoverable at **zero additional GPU cost**.

Measured tear rates that motivate this (see docs/WAVE15_ASSAY_VALIDITY_AUDIT_2026-11-30.md):
`n624_a4g2f_iso1` 44%, `n523_ctld_a3g3f` 56%, `pos_n624_a3g3f` 27%. Those rates, not the molecules,
are what failed `intra_selectivity_ok` for roughly half the round.

This script is READ-ONLY with respect to the run directory: it writes a single JSON report.

Login-node policy: this walks a whole output tree of CIFs, which `CLAUDE.md` classifies as compute.
Run it on `work`, never on `<CONTROL_HOST>`/Mac.

Usage
-----
    python audit_af3_sample_covalent_rescue.py \
        --run-dir <DATA_ROOT>/pd/runs/wave15_multivalent_s4lock \
        --out-json <DATA_ROOT>/pd/runs/wave15_multivalent_s4lock/wave15_sample_rescue_audit.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_wave14b_trivalent_designs as w14b  # noqa: E402

# `run_wave14b_trivalent_designs` sets up the af3_hall sys.path and imports `structure`; reuse that
# exact module object so this audit measures bonds the same way the production scorer does.
structure = w14b.structure

GLYCO_STATES: tuple[str, ...] = (
    "pos_n624_a3g3f",
    "n624_a3g0f",
    "n624_a3g1f",
    "n624_a4g2f_iso1",
    "n624_a4g2f_iso2",
    "n523_ctld_a3g3f",
)


def _covalent_status(cif: Path, af3_json: Path, binder_chains: tuple[str, ...]) -> dict[str, Any]:
    """Return the `W11-58` covalent verdict for one CIF against its state's `bondedAtomPairs`."""
    cx = structure.load_structure(cif, target_chain="A", binder_chain=binder_chains[0])
    chk = w14b.check_covalent_glycan_bonds(cx, af3_json=af3_json, struct_path=cif, max_bond_A=2.2)
    return {
        "n_broken": int(chk["n_broken_glycan_bonds"]),
        "max_bond_len_A": round(float(chk["max_bond_len_A"]), 3),
        "covalent_ok": bool(chk["covalent_ok"]),
    }


def audit_state_dir(state_dir: Path, binder_chains: tuple[str, ...]) -> dict[str, Any] | None:
    """Audit the chosen model plus every sibling diffusion sample inside one `<cand>_<state>/` dir."""
    data_jsons = sorted(state_dir.glob("*_data.json"))
    top_cifs = sorted(p for p in state_dir.glob("*_model.cif") if p.parent == state_dir)
    if not data_jsons or not top_cifs:
        return None
    af3_json, top_cif = data_jsons[0], top_cifs[0]

    try:
        chosen = _covalent_status(top_cif, af3_json, binder_chains)
    except Exception as exc:  # noqa: BLE001 - report, never abort the sweep
        return {"state_dir": str(state_dir), "error": f"chosen:{type(exc).__name__}:{exc}"}

    samples: dict[str, Any] = {}
    for sdir in sorted(state_dir.glob("seed-*_sample-*")):
        scif = sdir / "model.cif"
        if not scif.exists():
            continue
        try:
            samples[sdir.name] = _covalent_status(scif, af3_json, binder_chains)
        except Exception as exc:  # noqa: BLE001
            samples[sdir.name] = {"error": f"{type(exc).__name__}:{exc}"}

    intact = [k for k, v in samples.items() if v.get("covalent_ok") is True]
    return {
        "state_dir": str(state_dir),
        "chosen_model": top_cif.name,
        "chosen": chosen,
        "n_samples": len(samples),
        "n_samples_intact": len(intact),
        "intact_samples": intact,
        "samples": samples,
        # The headline: chosen model is torn, but a sibling sample of the SAME state is intact.
        "rescuable": bool((not chosen["covalent_ok"]) and intact),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument(
        "--binder-chains",
        type=str,
        default="B,C,D",
        help="Binder chain IDs (default B,C,D for the CC-Tri trimer topologies).",
    )
    ap.add_argument("--states", type=str, default=",".join(GLYCO_STATES))
    ap.add_argument("--limit", type=int, default=0, help="Audit at most N state dirs (0 = all); for smoke tests.")
    args = ap.parse_args()

    binder_chains = tuple(c.strip() for c in args.binder_chains.split(",") if c.strip())
    want_states = tuple(s.strip() for s in args.states.split(",") if s.strip())

    state_dirs: list[Path] = []
    for val_af3 in sorted((args.run_dir / "af3_out_colab").glob("*/val_af3")):
        for d in sorted(val_af3.iterdir()):
            if d.is_dir() and any(d.name.endswith(f"_{s}") for s in want_states):
                state_dirs.append(d)
    if args.limit:
        state_dirs = state_dirs[: args.limit]

    print(f"[rescue-audit] {len(state_dirs)} state dirs to audit", flush=True)
    results: list[dict[str, Any]] = []
    for i, d in enumerate(state_dirs, 1):
        r = audit_state_dir(d, binder_chains)
        if r is not None:
            results.append(r)
        if i % 20 == 0 or i == len(state_dirs):
            print(f"[rescue-audit] {i}/{len(state_dirs)}", flush=True)

    # Roll up per state.
    per_state: dict[str, dict[str, int]] = {}
    for r in results:
        if "error" in r and "chosen" not in r:
            continue
        state = next((s for s in want_states if Path(r["state_dir"]).name.endswith(f"_{s}")), "unknown")
        agg = per_state.setdefault(
            state, {"n": 0, "chosen_torn": 0, "rescuable": 0, "unrecoverable": 0, "samples_intact": 0, "samples_total": 0}
        )
        agg["n"] += 1
        agg["samples_intact"] += int(r.get("n_samples_intact", 0))
        agg["samples_total"] += int(r.get("n_samples", 0))
        if not r["chosen"]["covalent_ok"]:
            agg["chosen_torn"] += 1
            if r.get("rescuable"):
                agg["rescuable"] += 1
            else:
                agg["unrecoverable"] += 1

    report = {
        "audited_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "run_dir": str(args.run_dir),
        "binder_chains": list(binder_chains),
        "max_bond_A": 2.2,
        "n_state_dirs": len(results),
        "per_state": per_state,
        "results": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=1), encoding="utf-8")

    print("\n=== W11-58 sample-rescue potential (chosen model torn -> is a sibling sample intact?) ===")
    hdr = f"{'state':22s} {'n':>4s} {'chosenTorn':>11s} {'RESCUABLE':>10s} {'unrecov':>8s} {'intactSamples':>14s}"
    print(hdr)
    for s in want_states:
        a = per_state.get(s)
        if not a:
            continue
        frac = f"{a['samples_intact']}/{a['samples_total']}"
        print(f"{s:22s} {a['n']:4d} {a['chosen_torn']:11d} {a['rescuable']:10d} {a['unrecoverable']:8d} {frac:>14s}")
    tot_torn = sum(a["chosen_torn"] for a in per_state.values())
    tot_resc = sum(a["rescuable"] for a in per_state.values())
    print(f"\nTOTAL: {tot_torn} torn chosen models, {tot_resc} rescuable from existing samples (zero extra GPU)")
    print(f"report -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
