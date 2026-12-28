#!/usr/bin/env python
"""Measure what the Wave 15 `15c1` Stage-0 apo gate never measured: does the DESIGNED foot fold as designed?

The `15c1` Stage-0 apo gate records `stage0_apo_ptm` only (`stage0_apo_gate_min = 0.80`); the manifest
carries no scRMSD and no pLDDT. That is the same blind spot that made Track `15-b2` look survivable on
confidence metrics while its backbones were 17 A off spec (`W11-65`). Here the risk is sharper: each
Stage-0 apo prediction covers a 164/169-aa `rep1_asym_foot` domain of which only 30/31 residues are de
novo designed (`frozen_n_prefix` + `foot_len_aa` + `frozen_c_suffix` == domain length, verified), so a
global pTM is dominated by the frozen MSA-domain scaffold.

This computes, per candidate, CA RMSD of the apo prediction against the RFD4 backbone it was designed
on (apo chain `A` vs backbone chain `B`, equal lengths):
  * `rmsd_global_A`      - Kabsch over every CA (the conventional scRMSD)
  * `rmsd_frozen_A`      - Kabsch over the FROZEN residues only (did the scaffold reproduce?)
  * `rmsd_designed_on_frozen_A` - superpose on frozen residues, then measure the DESIGNED residues in
    that frame. This is the decisive number: it asks whether the designed foot sits where it was placed,
    without letting the designed region drive its own alignment.

Zero GPU cost: both CIFs already exist on disk for all 112 candidates.
Login-node policy: Kabsch over 224 CIFs is compute. Run on `work`, never on `<CONTROL_HOST>`/Mac.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


def parse_ca(path: Path) -> dict[str, np.ndarray]:
    """Return {chain_id: (n,3) CA coords} in file order from an mmCIF."""
    chains: dict[str, list[list[float]]] = collections.OrderedDict()
    hdr: list[str] = []
    with path.open() as fh:
        for ln in fh:
            if ln.startswith("loop_"):
                hdr = []
                continue
            if ln.startswith("_atom_site."):
                hdr.append(ln.strip().split(".", 1)[1])
                continue
            if hdr and (ln.startswith("ATOM") or ln.startswith("HETATM")):
                d = dict(zip(hdr, ln.split()))
                if d.get("label_atom_id") != "CA":
                    continue
                cid = d.get("auth_asym_id") or d.get("label_asym_id") or "?"
                chains.setdefault(cid, []).append(
                    [float(d["Cartn_x"]), float(d["Cartn_y"]), float(d["Cartn_z"])]
                )
    return {k: np.asarray(v, dtype=float) for k, v in chains.items()}


def kabsch_rt(mob: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation+translation that best superposes `mob` onto `ref` (both (n,3))."""
    cm, cr = mob.mean(axis=0), ref.mean(axis=0)
    p, q = mob - cm, ref - cr
    u, _, vt = np.linalg.svd(p.T @ q)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    dmat = np.diag([1.0, 1.0, d])
    rot = vt.T @ dmat @ u.T
    return rot, cr - rot @ cm


def rmsd(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(((a - b) ** 2).sum(axis=1).mean()))


def fit_rmsd(mob: np.ndarray, ref: np.ndarray) -> float:
    rot, tr = kabsch_rt(mob, ref)
    return rmsd((rot @ mob.T).T + tr, ref)


def score(entry: dict[str, Any]) -> dict[str, Any]:
    cid = str(entry["cand_id"])
    row: dict[str, Any] = {
        "cand_id": cid,
        "recipe": entry.get("rfd4_recipe"),
        "stage0_apo_ptm": entry.get("stage0_apo_ptm"),
        "stage0_apo_gate_min": entry.get("stage0_apo_gate_min"),
        "foot_len_aa": entry.get("foot_len_aa"),
        "frozen_n_prefix": entry.get("frozen_n_prefix"),
        "frozen_c_suffix": entry.get("frozen_c_suffix"),
        "mpnn_confidence": entry.get("mpnn_confidence"),
    }
    apo_p, bb_p = Path(str(entry["stage0_apo_cif"])), Path(str(entry["rfd4_backbone_cif"]))
    if not apo_p.exists() or not bb_p.exists():
        row["error"] = "missing CIF"
        return row
    apo, bb = parse_ca(apo_p), parse_ca(bb_p)
    if "A" not in apo or "B" not in bb:
        row["error"] = f"chains apo={list(apo)} bb={list(bb)}"
        return row
    m, r = apo["A"], bb["B"]
    row["n_apo_ca"], row["n_bb_ca"] = int(len(m)), int(len(r))
    if len(m) != len(r):
        # Never silently truncate to a common length: that would fabricate a correspondence.
        row["error"] = f"length mismatch apo={len(m)} bb={len(r)}"
        return row

    npre, nsuf = int(entry["frozen_n_prefix"]), int(entry["frozen_c_suffix"])
    ndes = len(m) - npre - nsuf
    if ndes != int(entry["foot_len_aa"]):
        row["error"] = f"segment arithmetic: {npre}+{ndes}+{nsuf} != foot_len_aa {entry['foot_len_aa']}"
        return row
    frozen = np.r_[np.arange(0, npre), np.arange(len(m) - nsuf, len(m))]
    designed = np.arange(npre, npre + ndes)
    row["n_designed"], row["n_frozen"] = int(ndes), int(len(frozen))

    row["rmsd_global_A"] = round(fit_rmsd(m, r), 3)
    row["rmsd_frozen_A"] = round(fit_rmsd(m[frozen], r[frozen]), 3)
    rot, tr = kabsch_rt(m[frozen], r[frozen])
    moved = (rot @ m.T).T + tr
    row["rmsd_designed_on_frozen_A"] = round(rmsd(moved[designed], r[designed]), 3)
    row["max_dev_designed_A"] = round(
        float(np.sqrt(((moved[designed] - r[designed]) ** 2).sum(axis=1)).max()), 3
    )
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-tsv", type=Path, required=True)
    ap.add_argument("--gate-A", type=float, default=2.0, help="scRMSD gate the project uses elsewhere.")
    args = ap.parse_args()

    man = json.loads(args.manifest_json.read_text(encoding="utf-8"))
    cands = [e for e in man["candidates"] if str(e.get("rfd4_recipe", "")).startswith("15c1")]
    print(f"[15c1-scrmsd] {len(cands)} candidates", flush=True)
    rows = [score(e) for e in cands]
    ok = [r for r in rows if "error" not in r]
    errs = [r for r in rows if "error" in r]

    def stats(key: str, sub: list[dict[str, Any]]) -> dict[str, float] | None:
        v = sorted(r[key] for r in sub if isinstance(r.get(key), (int, float)))
        if not v:
            return None
        return {
            "n": len(v), "min": v[0], "p25": v[len(v) // 4], "median": v[len(v) // 2],
            "p75": v[(3 * len(v)) // 4], "max": v[-1],
        }

    per_recipe: dict[str, Any] = {}
    for rec in sorted({str(r["recipe"]) for r in ok}):
        sub = [r for r in ok if r["recipe"] == rec]
        per_recipe[rec] = {
            "n": len(sub),
            "rmsd_global_A": stats("rmsd_global_A", sub),
            "rmsd_frozen_A": stats("rmsd_frozen_A", sub),
            "rmsd_designed_on_frozen_A": stats("rmsd_designed_on_frozen_A", sub),
            "n_pass_global_gate": sum(1 for r in sub if r["rmsd_global_A"] <= args.gate_A),
            "n_pass_designed_gate": sum(1 for r in sub if r["rmsd_designed_on_frozen_A"] <= args.gate_A),
        }

    report = {
        "manifest_json": str(args.manifest_json),
        "gate_A": args.gate_A,
        "note": (
            "stage0_apo_ptm was the ONLY structural gate applied to these candidates; scRMSD was never "
            "computed. rmsd_designed_on_frozen_A is the decisive number (superpose on frozen scaffold, "
            "measure the de novo designed foot in that frame)."
        ),
        "n_candidates": len(cands), "n_scored": len(ok), "n_errors": len(errs),
        "per_recipe": per_recipe, "results": rows,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=1), encoding="utf-8")

    cols = ["cand_id", "recipe", "stage0_apo_ptm", "n_apo_ca", "n_designed", "n_frozen",
            "rmsd_global_A", "rmsd_frozen_A", "rmsd_designed_on_frozen_A", "max_dev_designed_A",
            "mpnn_confidence", "error"]
    with args.out_tsv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda x: x.get("rmsd_designed_on_frozen_A") or 1e9):
            w.writerow(r)

    print(f"\n=== 15c1 Stage-0 apo: what the pTM-only gate did not measure (n={len(ok)}) ===")
    for rec, a in per_recipe.items():
        print(f"\n{rec}  (n={a['n']})")
        for k in ("rmsd_frozen_A", "rmsd_global_A", "rmsd_designed_on_frozen_A"):
            s = a[k]
            print(f"  {k:28s} min {s['min']:7.2f}  p25 {s['p25']:7.2f}  med {s['median']:7.2f}  "
                  f"p75 {s['p75']:7.2f}  max {s['max']:7.2f}")
        print(f"  pass global  <= {args.gate_A} A : {a['n_pass_global_gate']}/{a['n']}")
        print(f"  pass DESIGNED<= {args.gate_A} A : {a['n_pass_designed_gate']}/{a['n']}")
    for r in errs[:8]:
        print(f"  ERROR {r['cand_id']}: {r['error']}")
    print(f"\nreport -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
