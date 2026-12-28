#!/usr/bin/env python3
"""Wave 11 Phase 2.1 Fast 2-Seed (seed=11, 111) Step-0 AF3 Pre-Screen for 5 Candidates.

Evaluates Seed #1..#4 + rescued v1_step16 (A10S,S37L,A47R) in exact Phase 2.1 context
(Sushi4 549..632 + 12-sugar A3G3F + FullBareStericMap + bare + apo, sub-epitope [H,K,N])
using a single persistent in-memory AF3Predictor (buckets=[256, 384]) for ~2-3 min total runtime.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
HALL_ROOT = REPO_ROOT / "scripts" / "hallucination"
if str(HALL_ROOT) not in sys.path:
    sys.path.insert(0, str(HALL_ROOT))

from af3_hall import mcmc, predictor, proposals, scoring, structure  # noqa: E402
from af3_hall.config import build_states_from_config, load_config  # noqa: E402

DEFAULT_CONFIG = REPO_ROOT / "glyco_binders/configs/wave11_phase2_pilot.yaml"
DEFAULT_MANIFEST = REPO_ROOT / "glyco_binders/results/wave11_phase2_seeds/selected_top4_and_controls.tsv"
DEFAULT_RESCUED = REPO_ROOT / "glyco_binders/results/wave11_phase2_pilot_v1_halted/rescued_candidates.json"
DEFAULT_OUT_TSV = REPO_ROOT / "glyco_binders/results/wave11_phase2_seeds/wave11_phase2_step0_prescreen.tsv"

COLUMNS: list[str] = [
    "cand_id",
    "role",
    "binder_len",
    "seed_s1",
    "seed_s2",
    "g_ip_s1",
    "g_ip_s2",
    "min_2seed_g_ip",
    "ipsae_gly_min2",
    "bare_iptm",
    "apo_plddt",
    "apo_ptm",
    "apo_ca_rmsd",
    "fb_s1",
    "fb_s2",
    "fb_max",
    "clash22",
    "clash185",
    "min_bs_dist",
    "stereo_hard_fail",
    "glyco_stereo_ok",
    "periph_anomer_flips",
    "f_bur_gly_min2",
    "J_s1",
    "J_s2",
    "J_step0",
    "cys_cnt",
    "pro_cnt",
    "sequon_cnt",
    "sequence",
]


def load_5_candidates(manifest_tsv: Path, rescued_json: Path) -> list[dict[str, str]]:
    cands: list[dict[str, str]] = []
    with manifest_tsv.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            role = str(row["selection_role"]).strip()
            if "BLANK" in role.upper() or str(row.get("fold_id") or "") == "blank_control":
                continue
            did = str(row["design_id"]).strip()
            seq = str(row["sequence"]).strip().upper()
            proposals.validate_binder_seq(seq, f"prescreen {did}", exclude_aa="CP", forbid_sequon=True)
            cands.append({"cand_id": did, "role": role, "sequence": seq})
    rescued = json.loads(rescued_json.read_text(encoding="utf-8"))
    step16 = next((c for c in rescued.get("candidates", []) if int(c["step"]) == 16), None)
    if step16 is None:
        raise ValueError(f"Rescued step 16 not found in {rescued_json}")
    seq16 = str(step16["sequence"]).strip().upper()
    did16 = str(step16["design_id"]).strip()
    proposals.validate_binder_seq(seq16, f"prescreen {did16}", exclude_aa="CP", forbid_sequon=True)
    cands.append({"cand_id": did16, "role": "RESCUED_V1_STEP16", "sequence": seq16})
    if len(cands) != 5:
        raise ValueError(f"Expected 5 candidates (4 seeds + rescued step16), got {len(cands)}")
    return cands


def rank_key(row: dict[str, Any]) -> tuple[Any, ...]:
    """Strict Platinum ranking: (fb_max==0, lowest fb_max, highest min_2seed_g_ip, ipsae_gly_min2, apo_plddt>=0.85)."""
    return (
        1 if int(row["fb_max"]) == 0 else 0,
        -int(row["fb_max"]),
        float(row["min_2seed_g_ip"]),
        float(row["ipsae_gly_min2"]),
        1 if float(row["apo_plddt"]) >= 0.85 else 0,
        float(row["J_step0"]),
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 11 Phase 2.1 2-seed Step-0 AF3 pre-screen (5 candidates).")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--rescued", type=Path, default=DEFAULT_RESCUED)
    ap.add_argument("--out-tsv", type=Path, default=DEFAULT_OUT_TSV)
    ap.add_argument("--work-dir", type=Path, default=Path("<DATA_ROOT>/pd/runs/wave11_phase2_step0_prescreen"))
    ap.add_argument("--seed-s1", type=int, default=11)
    ap.add_argument("--seed-s2", type=int, default=111)
    args = ap.parse_args()

    t0_all = time.time()
    cands = load_5_candidates(args.manifest, args.rescued)
    cfg = load_config(args.config)
    state_specs = build_states_from_config(cfg)

    fb_cif = Path(str(cfg["full_bare_steric_cif"]))
    if not fb_cif.exists():
        raise FileNotFoundError(f"full_bare_steric_cif not found: {fb_cif}")
    smap = structure.load_full_bare_steric_map(
        fb_cif,
        s4_range=cfg["full_bare_s4_range"],
        exclude_ranges=cfg["full_bare_exclude_ranges"],
    )

    args.work_dir.mkdir(parents=True, exist_ok=True)
    pred = predictor.AF3Predictor(state_specs, cfg)
    rows: list[dict[str, Any]] = []

    for idx, cand in enumerate(cands, start=1):
        t0 = time.time()
        cid = cand["cand_id"]
        seq = cand["sequence"]
        seqs = {"B": seq}
        cdir = args.work_dir / f"cand_{idx:02d}_{cid}"
        if cdir.exists():
            shutil.rmtree(cdir)
        cdir.mkdir(parents=True, exist_ok=True)

        p1 = pred.predict_all(seqs, seed=args.seed_s1, work_dir=cdir / "s1", tag=f"c{idx}_s1")
        ref_cxs = {sn: structure.load_structure(p1[sn].cif_path) for sn in p1}
        ev1 = scoring.evaluate_multistate(
            state_specs,
            p1,
            ref_cxs,
            None,
            cfg,
            full_bare_steric_map=smap,
            protomer_seqs=seqs,
        )

        p2 = pred.predict_all(seqs, seed=args.seed_s2, work_dir=cdir / "s2", tag=f"c{idx}_s2")
        ev2 = scoring.evaluate_multistate(
            state_specs,
            p2,
            ref_cxs,
            None,
            cfg,
            full_bare_steric_map=smap,
            protomer_seqs=seqs,
        )

        comb, _ = mcmc._combine_two_seed_eval(ev1, p1, ev2, p2, args.seed_s1, args.seed_s2)

        g1 = float(ev1.get("glycan_iptm", 0.0))
        g2 = float(ev2.get("glycan_iptm", 0.0))
        fb1 = int(ev1.get("full_bare_clash_atoms", 0))
        fb2 = int(ev2.get("full_bare_clash_atoms", 0))
        c22 = max(int(ev1.get("binder_sugar_clash_22a", 0)), int(ev2.get("binder_sugar_clash_22a", 0)))
        c185 = max(int(ev1.get("binder_sugar_clash_185a", 0)), int(ev2.get("binder_sugar_clash_185a", 0)))
        min_bsd = min(float(ev1.get("min_binder_sugar_dist", 99.9)), float(ev2.get("min_binder_sugar_dist", 99.9)))
        hf = bool(ev1.get("stereo_hard_fail", False)) or bool(ev2.get("stereo_hard_fail", False))
        st_ok = int(bool(ev1.get("glyco_stereo_ok", 0)) and bool(ev2.get("glyco_stereo_ok", 0)))
        periph = max(int(ev1.get("peripheral_anomer_flips", 0)), int(ev2.get("peripheral_anomer_flips", 0)))
        fbur_min = min(float(ev1.get("f_bur_gly", 0.0)), float(ev2.get("f_bur_gly", 0.0)))
        bare_ip = max(float(ev1.get("iptm_bare", 0.0)), float(ev2.get("iptm_bare", 0.0)))
        apo_pl = min(float(ev1.get("apo_plddt") or 0.0), float(ev2.get("apo_plddt") or 0.0))
        apo_ptm = min(float(ev1.get("apo_ptm") or 0.0), float(ev2.get("apo_ptm") or 0.0))
        apo_rmsd = max(float(ev1.get("apo_vs_holo_ca_rmsd") or 0.0), float(ev2.get("apo_vs_holo_ca_rmsd") or 0.0))

        row = {
            "cand_id": cid,
            "role": cand["role"],
            "binder_len": len(seq),
            "seed_s1": args.seed_s1,
            "seed_s2": args.seed_s2,
            "g_ip_s1": round(g1, 4),
            "g_ip_s2": round(g2, 4),
            "min_2seed_g_ip": round(min(g1, g2), 4),
            "ipsae_gly_min2": round(float(comb.get("ipsae_glycan_min", 0.0)), 4),
            "bare_iptm": round(bare_ip, 4),
            "apo_plddt": round(apo_pl, 4),
            "apo_ptm": round(apo_ptm, 4),
            "apo_ca_rmsd": round(apo_rmsd, 4),
            "fb_s1": fb1,
            "fb_s2": fb2,
            "fb_max": max(fb1, fb2),
            "clash22": c22,
            "clash185": c185,
            "min_bs_dist": round(min_bsd, 4),
            "stereo_hard_fail": int(hf),
            "glyco_stereo_ok": st_ok,
            "periph_anomer_flips": periph,
            "f_bur_gly_min2": round(fbur_min, 4),
            "J_s1": round(float(ev1["J"]), 4),
            "J_s2": round(float(ev2["J"]), 4),
            "J_step0": round(float(comb["J"]), 4),
            "cys_cnt": seq.count("C"),
            "pro_cnt": seq.count("P"),
            "sequon_cnt": proposals.sequon_count(seq),
            "sequence": seq,
        }
        rows.append(row)
        print(
            f"[{idx}/5] {cid} ({time.time() - t0:.1f}s): g_ip=({g1:.3f},{g2:.3f}) min2={min(g1,g2):.3f} "
            f"ipsae_g={row['ipsae_gly_min2']:.3f} bare={bare_ip:.3f} apo_pl={apo_pl:.3f} "
            f"fb=({fb1},{fb2}) c22={c22} c185={c185} hf={int(hf)} st_ok={st_ok} J0={row['J_step0']:.3f}",
            flush=True,
        )

    rows.sort(key=rank_key, reverse=True)
    args.out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_tsv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    all_replan_trigger = all(int(r["fb_max"]) > 0 and float(r["min_2seed_g_ip"]) < 0.15 for r in rows)
    summary = {
        "status": "REPLAN_GUARD_TRIGGERED" if all_replan_trigger else "PRESCREEN_PASS",
        "elapsed_s": round(time.time() - t0_all, 1),
        "out_tsv": str(args.out_tsv),
        "winner": rows[0]["cand_id"],
        "winner_metrics": {k: rows[0][k] for k in COLUMNS if k != "sequence"},
        "ranked_order": [r["cand_id"] for r in rows],
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
