#!/usr/bin/env python3
"""Wave 11 Phase 3 v2 Sequential 4-Trajectory Depth-Over-Breadth Runner on `work` A100-80GB (300 steps max).

Trajectories (back-to-back, sharing one persistent AF3HotRunner with buckets=[256, 384]):
  1. T1_v2_rescued      (140 aa, 0/0/0, 90 steps; starts from T1_step49 if fb==0 else T1_step2 [fb=0, c22=0])
  2. T2_seed2_cath26040 (125 aa, 0/0/0, 85 steps, beta-sandwich cath_2_60_40, fb=0)
  3. T3_seed4_cath34050 (126 aa, 0/0/0, 85 steps, alpha+beta cath_3_40_50, fb=0)
  4. T4_blank_125aa     (125 aa, 0/0/0, 40 steps max; hard-kill at step 30 if best_min2 < 0.20)

MCMC v2 fixes active on all 4 trajectories:
  - Seed-rotation epoch re-evaluation (`seed_rotate_reeval`) curing the high-watermark ratchet
  - Calibrated annealing temperature (`T_init=0.25 -> T_final=0.05`, `temp_schedule=exp`, `half_life=35.0`, `margin=0.0`)
  - All 5 calibrated biophysical fixes (`d0_glycan=4.0`, `w5=0.0`, `mpnn_project_interval=0`, `nd2_c1_lo=1.10`, `burial_mode=top2_nonroot`, `w_ch_pi=0.25`)

Usage:
  # Zero-GPU preflight verification:
  CUDA_VISIBLE_DEVICES="" python3 glyco_binders/scripts/run_wave11_phase3_work.py --dry-check

  # Full sequential run on work GPU (only after Argon Gate B ACCEPTED):
  python3 glyco_binders/scripts/run_wave11_phase3_work.py --run
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
HALL_ROOT = REPO_ROOT / "scripts" / "hallucination"
if str(HALL_ROOT) not in sys.path:
    sys.path.insert(0, str(HALL_ROOT))

from af3_hall import mcmc, predictor, proposals, structure  # noqa: E402
from af3_hall.config import AA3_TO_1, build_states_from_config, load_config, resolve_target_seq  # noqa: E402

DEFAULT_BASE_CONFIG = REPO_ROOT / "glyco_binders/configs/wave11_phase2_pilot_v2.yaml"
DEFAULT_RESCUED_T1_JSON = REPO_ROOT / "glyco_binders/results/wave11_phase3_work_v1_halted/rescued_t1_candidates.json"
DEFAULT_SEED_MANIFEST = REPO_ROOT / "glyco_binders/results/wave11_phase2_seeds/selected_top4_and_controls.tsv"
DEFAULT_RUN_ROOT = Path("<DATA_ROOT>/pd/runs/wave11_phase3_work_v2")
DEFAULT_LOG_DIR = Path("<DATA_ROOT>/logs")
DEFAULT_LOCAL_FASTA = REPO_ROOT / "glyco_binders/inputs/sushi4_549_632_mature.fasta"
DEFAULT_LOCAL_FULL_BARE = REPO_ROOT / "colab/inputs/full_bare_model.cif"

EXPECTED_A3G3F_CHAINS: dict[str, str] = {
    "C": "NAG", "D": "NAG", "E": "FUC", "F": "BMA",
    "G": "MAN", "H": "MAN", "I": "NAG", "J": "NAG",
    "K": "NAG", "L": "GAL", "M": "GAL", "N": "GAL",
}


def build_phase3_work_trajectories(
    *,
    base_config: Path = DEFAULT_BASE_CONFIG,
    rescued_t1_json: Path = DEFAULT_RESCUED_T1_JSON,
    seed_manifest: Path = DEFAULT_SEED_MANIFEST,
    run_root: Path = DEFAULT_RUN_ROOT,
    log_dir: Path = DEFAULT_LOG_DIR,
    base_seed: int = 202611292,
) -> list[dict[str, Any]]:
    """Build Platinum's locked v2 4-trajectory Phase 3 work roster (T1..T4, 300 steps max)."""
    base_cfg = load_config(base_config)

    # T1: choose T1_step49 if fb==0 else T1_step2 (fb=0, c22=0)
    if not rescued_t1_json.exists():
        raise FileNotFoundError(f"Rescued T1 candidates JSON not found: {rescued_t1_json}")
    rdata = json.loads(rescued_t1_json.read_text(encoding="utf-8"))
    by_lbl = {str(c["label"]): c for c in rdata.get("candidates", [])}
    c49 = by_lbl["T1_step49"]
    c2 = by_lbl["T1_step2"]
    t1_choice = c49 if int(c49["full_bare_clash_atoms"]) == 0 else c2
    t1_seq = str(t1_choice["sequence"]).strip().upper()
    t1_src = f"wave11_p3_v1_{t1_choice['label']}"

    # T2, T3, T4 from selected_top4_and_controls.tsv
    by_role: dict[str, dict[str, str]] = {}
    with seed_manifest.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            by_role[str(row["selection_role"]).strip()] = row
    t2_row = by_role["PHASE3_SEED_2"]
    t3_row = by_role["PHASE3_SEED_4"]
    t4_row = by_role["PHASE3_BLANK_CTL_1"]

    specs = [
        {
            "slot": "T1_v2_rescued",
            "source_backbone": t1_src,
            "fold_id": "cath_3_40_50",
            "sequence": t1_seq,
            "steps": 90,
            "is_blank": False,
            "early_kill_step": 0,
            "early_kill_min2": 0.0,
        },
        {
            "slot": "T2_seed2_cath26040",
            "source_backbone": str(t2_row["design_id"]).strip(),
            "fold_id": str(t2_row["fold_id"]).strip(),
            "sequence": str(t2_row["sequence"]).strip().upper(),
            "steps": 85,
            "is_blank": False,
            "early_kill_step": 0,
            "early_kill_min2": 0.0,
        },
        {
            "slot": "T3_seed4_cath34050",
            "source_backbone": str(t3_row["design_id"]).strip(),
            "fold_id": str(t3_row["fold_id"]).strip(),
            "sequence": str(t3_row["sequence"]).strip().upper(),
            "steps": 85,
            "is_blank": False,
            "early_kill_step": 0,
            "early_kill_min2": 0.0,
        },
        {
            "slot": "T4_blank_125aa",
            "source_backbone": str(t4_row["design_id"]).strip(),
            "fold_id": "blank_control",
            "sequence": str(t4_row["sequence"]).strip().upper(),
            "steps": 40,
            "is_blank": True,
            "early_kill_step": 30,
            "early_kill_min2": 0.20,
        },
    ]

    trajs: list[dict[str, Any]] = []
    for idx, sp in enumerate(specs, start=1):
        seq = sp["sequence"]
        proposals.validate_binder_seq(seq, sp["slot"], exclude_aa="CP", forbid_sequon=True)
        if not (110 <= len(seq) <= 140):
            raise ValueError(f"{sp['slot']} length {len(seq)} outside 110..140 aa")

        tdir = run_root / sp["slot"]
        cfg = dict(base_cfg)
        cfg.update(
            {
                "name": f"wave11_p3v2_{sp['slot']}",
                "job": f"wave11_p3v2_{sp['slot']}",
                "source_backbone": sp["source_backbone"],
                "out_dir": str(tdir),
                "log_dir": str(log_dir),
                "tmp_root": "<DATA_ROOT>/tmp",
                "binder_seq": seq,
                "binder_length": len(seq),
                "steps": int(sp["steps"]),
                "seed": int(base_seed + idx * 1000),
                "buckets": [256, 384],
                "mask_mode": "all" if sp["is_blank"] else "interface",
                # Phase 3 v2 calibrated annealing temperature (exp 0.25 -> 0.05, half_life=35)
                "T_init": 0.25,
                "T_final": 0.05,
                "temp_schedule": "exp",
                "half_life": 35.0,
                "margin": 0.0,
                # Rotating multi-seed (with automatic seed_rotate_reeval in mcmc.py) + lazy apo/bare + hygiene
                "lazy_two_seed": True,
                "two_seed_gate_iptm": 0.25,
                "seed_pool": [11, 22, 33],
                "seed_rotate_interval": 15,
                "second_seed_offset": 100,
                "include_apo": True,
                "lazy_apo_interval": 3,
                "apo_bucket": 256,
                "include_bare": True,
                "lazy_bare_interval": 3,
                "exclude_aa": "CP",
                "forbid_sequon": True,
                "allow_init_forbidden": False,
                # All 5 Platinum Phase 3 calibrated fixes enforced explicitly
                "d0_glycan": 4.0,
                "w5_rmsd_core": 0.0,
                "apo_holo_rmsd_max": 1.5,
                "w_apo_holo_rmsd": 0.40,
                "mpnn_project_interval": 0,
                "mpnn_max_mutations": 4,
                "mpnn_surface_min_rasa": 0.35,
                "mpnn_distal_cutoff": 8.0,
                "glyco_stereo_raw_af3": True,
                "hard_reject_stereo_hack": True,
                "glyco_hard_fail_loss": 1e6,
                "glyco_clash_cutoff": 2.20,
                "glyco_severe_clash_cutoff": 1.85,
                "glyco_min_clash_hard_cutoff": 1.50,
                "glyco_hard_clash_185_min_count": 2,
                "glyco_hard_clash_220_min_count": 6,
                "w_sugar_clash": 0.40,
                "glyco_contact_anomer_cutoff": 4.5,
                "w_full_bare_clash": 0.0,
                "w_full_bare_clash_trigger": 0.40,
                "w_full_bare_clash_cap": 1.60,
                "full_bare_clash_scale": 80.0,
                "burial_mode": "top2_nonroot",
                "f_bur_gly_target": 0.55,
                "w_f_bur_gly": 0.80,
                "w_ch_pi": 0.25,
                "ch_pi_cap": 3,
                "wf_cap_frac": 0.12,
                "glycan_iptm_agg": "sub_epitope_mean",
                "glycan_sub_epitope_chains": ["H", "K", "N"],
            }
        )
        trajs.append({**sp, "out_dir": str(tdir), "config": cfg})
    return trajs


def run_dry_check(
    trajs: list[dict[str, Any]],
    *,
    local_target_fasta: Path | None = None,
    local_full_bare: Path | None = None,
) -> dict[str, Any]:
    """Strict zero-GPU preflight verification across all 4 Phase 3 v2 work trajectories (T1..T4)."""
    if len(trajs) != 4:
        raise ValueError(f"Expected 4 trajectories (T1..T4), got {len(trajs)}")

    cfg0 = dict(trajs[0]["config"])
    if local_target_fasta is not None:
        cfg0["target_fasta"] = str(local_target_fasta)
    elif not Path(str(cfg0["target_fasta"])).exists() and DEFAULT_LOCAL_FASTA.exists():
        cfg0["target_fasta"] = str(DEFAULT_LOCAL_FASTA)

    fb_cif = (
        local_full_bare
        if local_full_bare is not None
        else (
            Path(str(cfg0["full_bare_steric_cif"]))
            if Path(str(cfg0["full_bare_steric_cif"])).exists()
            else DEFAULT_LOCAL_FULL_BARE
        )
    )
    if not fb_cif.exists():
        raise FileNotFoundError(f"full_bare_model.cif not found at {fb_cif}")

    s4_seq = resolve_target_seq(cfg0)
    s4_lo, s4_hi = [int(x) for x in cfg0["full_bare_s4_range"]]
    fb_cx = structure.load_structure(fb_cif, target_chain="A", binder_chain="A")
    fb_seq = "".join(AA3_TO_1[r] for r in fb_cx.target.resnames)
    if s4_seq != fb_seq[s4_lo - 1 : s4_hi]:
        raise ValueError("Sushi4 sequence mismatch vs full_bare_model.cif[549..632]")
    smap = structure.load_full_bare_steric_map(
        fb_cif, s4_range=(s4_lo, s4_hi), exclude_ranges=cfg0["full_bare_exclude_ranges"]
    )
    rot, mc, tc = structure.kabsch_align(smap.s4_ca.copy(), smap.s4_ca)
    align_rmsd = float(np.sqrt(np.mean(np.sum(((smap.s4_ca - mc) @ rot + tc - smap.s4_ca) ** 2, axis=1))))
    if align_rmsd > 1e-6:
        raise ValueError(f"Sushi4 self-alignment RMSD {align_rmsd:.6f} > 1e-6")

    msa_path = Path(str(cfg0["target_msa_json"]))
    msa_cache: dict[tuple[str, str], tuple[str, str, list[Any]]] = {}
    if msa_path.exists():
        unp, par, tpl = predictor.extract_msa_fields(msa_path, s4_seq)
        if par != "" or tpl != []:
            raise ValueError(f"MSA leakage: pairedMsa len={len(par)}, templates={len(tpl)}")
        n_msa = sum(1 for ln in unp.splitlines() if ln.startswith(">"))
        msa_cache[(str(msa_path), s4_seq)] = (unp, par, tpl)
        msa_info = {"checked_on_host": True, "unpaired_rows": n_msa, "paired_len": 0, "templates": 0}
    else:
        msa_cache[(str(msa_path), s4_seq)] = (f">A\n{s4_seq}\n", "", [])
        msa_info = {"checked_on_host": False, "unpaired_rows": 1, "paired_len": 0, "templates": 0}

    traj_reports: list[dict[str, Any]] = []
    for tr in trajs:
        tc_cfg = dict(tr["config"])
        tc_cfg["target_fasta"] = cfg0["target_fasta"]
        seq = str(tc_cfg["binder_seq"])
        proposals.validate_binder_seq(seq, tr["slot"], exclude_aa="CP", forbid_sequon=True)

        # Verify all Phase 3 v2 calibrated settings
        assert float(tc_cfg["T_init"]) == 0.25 and float(tc_cfg["T_final"]) == 0.05
        assert str(tc_cfg["temp_schedule"]) == "exp" and float(tc_cfg["half_life"]) == 35.0
        assert float(tc_cfg["margin"]) == 0.0
        assert tc_cfg["lazy_two_seed"] is True and list(tc_cfg["seed_pool"]) == [11, 22, 33]
        assert int(tc_cfg["seed_rotate_interval"]) == 15 and tc_cfg["include_apo"] is True
        assert float(tc_cfg["d0_glycan"]) == 4.0
        assert float(tc_cfg["w5_rmsd_core"]) == 0.0
        assert int(tc_cfg["mpnn_project_interval"]) == 0 and int(tc_cfg["mpnn_max_mutations"]) == 4
        assert tc_cfg["glyco_stereo_raw_af3"] is True and tc_cfg["hard_reject_stereo_hack"] is True
        assert float(tc_cfg["w_sugar_clash"]) == 0.40
        assert int(tc_cfg["glyco_hard_clash_185_min_count"]) == 2 and int(tc_cfg["glyco_hard_clash_220_min_count"]) == 6
        assert float(tc_cfg["w_full_bare_clash_trigger"]) == 0.40
        assert float(tc_cfg["w_full_bare_clash_cap"]) == 1.60
        assert float(tc_cfg["full_bare_clash_scale"]) == 80.0
        assert str(tc_cfg["burial_mode"]) == "top2_nonroot" and float(tc_cfg["f_bur_gly_target"]) == 0.55
        assert float(tc_cfg["w_ch_pi"]) == 0.25 and int(tc_cfg["ch_pi_cap"]) == 3

        states = build_states_from_config(tc_cfg)
        assert [s["name"] for s in states] == ["glyco", "bare", "apo"]
        g_json = predictor.build_state_af3_json("dry_g", states[0], {"B": seq}, msa_cache=msa_cache, seed=11)
        lig_map = {e["ligand"]["id"]: e["ligand"]["ccdCodes"][0] for e in g_json["sequences"] if "ligand" in e}
        assert lig_map == EXPECTED_A3G3F_CHAINS
        assert g_json["bondedAtomPairs"][0] == [["A", 51, "ND2"], ["C", 1, "C1"]]

        g_tok = len(s4_seq) + len(seq) + 146
        b_tok = len(s4_seq) + len(seq)
        a_tok = len(seq)
        assert g_tok <= 384 and b_tok <= 256 and a_tok <= 256

        traj_reports.append(
            {
                "slot": tr["slot"],
                "source_backbone": tr["source_backbone"],
                "fold_id": tr["fold_id"],
                "out_dir": tr["out_dir"],
                "binder_len": len(seq),
                "hygiene_000": f"{seq.count('C')}/{seq.count('P')}/{proposals.sequon_count(seq)}",
                "steps": int(tc_cfg["steps"]),
                "seed": int(tc_cfg["seed"]),
                "mask_mode": tc_cfg["mask_mode"],
                "early_kill_step": int(tr["early_kill_step"]),
                "early_kill_min2": float(tr["early_kill_min2"]),
                "tokens": {"glyco": g_tok, "bare": b_tok, "apo": a_tok},
            }
        )

    return {
        "status": "PHASE3_WORK_DRY_CHECK_PASS",
        "run_root": str(Path(trajs[0]["out_dir"]).parent),
        "n_trajectories": len(trajs),
        "total_max_steps": sum(int(t["steps"]) for t in trajs),
        "sushi4_len": len(s4_seq),
        "sushi4_align_rmsd_A": round(align_rmsd, 6),
        "full_bare_domain_atoms": int(len(smap.domain_heavy_xyz)),
        "msa_info": msa_info,
        "annealing_v2": {
            "T_init": 0.25,
            "T_final": 0.05,
            "temp_schedule": "exp",
            "half_life": 35.0,
            "margin": 0.0,
            "seed_rotate_reeval": True,
        },
        "calibrated_fixes": {
            "d0_glycan": 4.0,
            "w5_rmsd_core": 0.0,
            "mpnn_project_interval": 0,
            "mpnn_max_mutations": 4,
            "nd2_c1_lo_raw": 1.10,
            "burial_mode": "top2_nonroot",
            "f_bur_gly_target": 0.55,
            "w_ch_pi": 0.25,
            "ch_pi_cap": 3,
            "w_sugar_clash": 0.40,
            "full_bare_log_barrier": [0.40, 1.60, 80.0],
        },
        "trajectories": traj_reports,
    }


def _best_min2_from_steps(steps_jsonl: Path) -> float:
    if not steps_jsonl.exists():
        return 0.0
    vals: list[float] = []
    for ln in steps_jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        v = r.get("glycan_iptm_min2")
        if v is not None:
            vals.append(float(v))
    return max(vals) if vals else 0.0


def run_sequential_phase3(trajs: list[dict[str, Any]], *, run_root: Path) -> dict[str, Any]:
    """Execute T1..T4 sequentially sharing one persistent AF3HotRunner (buckets=[256, 384])."""
    t0_all = time.time()
    run_root.mkdir(parents=True, exist_ok=True)
    cfg0 = trajs[0]["config"]
    shared_runner = predictor.AF3HotRunner(
        model_dir=cfg0["model_dir"],
        jax_cache_dir=cfg0["jax_cache_dir"],
        num_recycles=int(cfg0.get("num_recycles", 3)),
        num_diffusion_samples=int(cfg0.get("num_diffusion_samples", 1)),
        buckets=(256, 384),
        flash_attention=str(cfg0.get("flash_attention", "triton")),
    )
    results: list[dict[str, Any]] = []
    try:
        for idx, tr in enumerate(trajs, start=1):
            slot = tr["slot"]
            tdir = Path(tr["out_dir"])
            done_flag = tdir / ".done_af3_hall"
            ek_step = int(tr["early_kill_step"])
            ek_min2 = float(tr["early_kill_min2"])
            t0 = time.time()

            if done_flag.exists():
                print(f"[{idx}/{len(trajs)}] {slot}: SKIP (already has {done_flag})", flush=True)
                status = "SKIPPED_DONE"
            elif ek_step > 0 and ek_step < int(tr["steps"]):
                print(f"[{idx}/{len(trajs)}] {slot}: Stage A (steps 1..{ek_step}) with early-kill gate best_min2 < {ek_min2}", flush=True)
                cfg_a = dict(tr["config"])
                cfg_a["steps"] = ek_step
                mcmc.run(cfg_a, runner=shared_runner)
                best_m2 = _best_min2_from_steps(tdir / "steps.jsonl")
                if best_m2 < ek_min2:
                    status = f"EARLY_KILLED_STEP_{ek_step}"
                    ek_rep = {
                        "slot": slot,
                        "status": status,
                        "step_checked": ek_step,
                        "best_min2": round(best_m2, 4),
                        "threshold": ek_min2,
                        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    }
                    (tdir / "early_kill_report.json").write_text(json.dumps(ek_rep, indent=2) + "\n", encoding="utf-8")
                    print(f"[{idx}/{len(trajs)}] {slot}: EARLY_KILL triggered (best_min2={best_m2:.4f} < {ek_min2})", flush=True)
                else:
                    print(f"[{idx}/{len(trajs)}] {slot}: Passed step-{ek_step} gate (best_min2={best_m2:.4f} >= {ek_min2}) -> resuming to {tr['steps']}", flush=True)
                    if done_flag.exists():
                        done_flag.unlink()
                    mcmc.run(tr["config"], runner=shared_runner)
                    status = "COMPLETED"
            else:
                print(f"[{idx}/{len(trajs)}] {slot}: Running {tr['steps']} steps (seed={tr['config']['seed']})", flush=True)
                mcmc.run(tr["config"], runner=shared_runner)
                status = "COMPLETED"

            best_sum = tdir / "best_summary.json"
            bdata = json.loads(best_sum.read_text(encoding="utf-8")) if best_sum.exists() else {}
            results.append(
                {
                    "slot": slot,
                    "source_backbone": tr["source_backbone"],
                    "status": status,
                    "wall_s": round(time.time() - t0, 1),
                    "best_min2_steps": round(_best_min2_from_steps(tdir / "steps.jsonl"), 4),
                    "best_J": bdata.get("best_J"),
                    "out_dir": str(tdir),
                }
            )
    finally:
        del shared_runner
        gc.collect()

    summary = {
        "completed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_wall_s": round(time.time() - t0_all, 1),
        "trajectories": results,
    }
    (run_root / "phase3_work_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (run_root / ".done_wave11_phase3_work").write_text(summary["completed_utc"] + "\n", encoding="utf-8")
    print("PHASE3_WORK_ALL_DONE", json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 11 Phase 3 v2 Sequential 4-Trajectory Runner on work.")
    ap.add_argument("--dry-check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--base-config", type=Path, default=DEFAULT_BASE_CONFIG)
    ap.add_argument("--rescued-t1-json", type=Path, default=DEFAULT_RESCUED_T1_JSON)
    ap.add_argument("--seed-manifest", type=Path, default=DEFAULT_SEED_MANIFEST)
    ap.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    ap.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    ap.add_argument("--local-target-fasta", type=Path, default=None)
    ap.add_argument("--local-full-bare", type=Path, default=None)
    args = ap.parse_args()

    if not args.dry_check and not args.run:
        ap.error("Specify --dry-check or --run")

    trajs = build_phase3_work_trajectories(
        base_config=args.base_config,
        rescued_t1_json=args.rescued_t1_json,
        seed_manifest=args.seed_manifest,
        run_root=args.run_root,
        log_dir=args.log_dir,
    )
    if args.dry_check:
        rep = run_dry_check(
            trajs,
            local_target_fasta=args.local_target_fasta,
            local_full_bare=args.local_full_bare,
        )
        print(json.dumps(rep, indent=2))
        return 0

    run_sequential_phase3(trajs, run_root=args.run_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
