#!/usr/bin/env python3
"""Wave 11 Option A Sequential CH-pi Unlock Runner on `work` A100-80GB (2 x 90 steps, ~1.5-1.8 hr).

Starts from Phase 3 v2 clean fb=0 champions:
  1. A1_T3_step10 (126 aa, 0/0/0, unseen-5 s4 g_ip=0.670 / ipsae_g=0.480 / homodimer PASS) — 90 steps
  2. A2_T3_step5  (126 aa, 0/0/0, unseen-5 s4 g_ip=0.467 / strict_stereo=4/5 / homodimer PASS) — 90 steps

Early-kill gate at step 45 on each trajectory:
  HALT trajectory if best_s4_g_ip < 0.72 AND best_ch_pi == 0 (saves ~50% GPU on non-breakthrough branches).

Option A biophysical fixes (W11-14 + aromatic CH-pi proposal + calibrated annealing):
  - ch_pi_target_chains=None (scores ALL 12 sugars D..N, decoupled from explicit_sub!)
  - glycan_sub_epitope_chains=None (auto-tracks contacted sugars <= 5.0 A)
  - w_ch_pi=0.40, ch_pi_cap=3, ch_pi_trp_tyr_only=True, ch_pi_min_dist=3.2, ch_pi_max_dist=4.6
  - mutation_method="carb_blosum", _CARB_AA_BIAS (W:+2.8, Y:+2.0), w_max_count=4, wf_cap_frac=0.08,
    blosum_temp=1.5, mask_mode="interface", interface_dist=6.0, p_nonint=0.10
  - T_init=0.25 -> T_final=0.05 (exp, half_life=35.0, margin=0.0) + seed_rotate_reeval
  - w5_rmsd_core=0.0, mpnn_project_interval=0, glyco_stereo_raw_af3=True (nd2_c1_lo=1.10), FullBareStericMap
  - 0 Cys / 0 Pro / 0 N-X-S/T sequon enforced throughout.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
if str(HALL_DIR) not in sys.path:
    sys.path.insert(0, str(HALL_DIR))

from af3_hall import mcmc, predictor, proposals, structure  # noqa: E402
from af3_hall.config import build_states_from_config, load_config, resolve_target_seq  # noqa: E402
from af3_hall.scoring import AA3_TO_1  # noqa: E402

DEFAULT_BASE_CONFIG = REPO_ROOT / "glyco_binders/configs/wave11_phase2_pilot_v2.yaml"
DEFAULT_FINAL_VAL_JSON = REPO_ROOT / "glyco_binders/results/wave11_phase3_final_val/wave11_phase3_final_val.json"
DEFAULT_T3_STEPS_JSONL = Path("<DATA_ROOT>/pd/runs/wave11_phase3_work_v2/T3_seed4_cath34050/steps.jsonl")
DEFAULT_RUN_ROOT = Path("<DATA_ROOT>/pd/runs/wave11_optionA_chpi")
DEFAULT_LOCAL_FASTA = REPO_ROOT / "glyco_binders/inputs/sushi4_549_632_mature.fasta"
DEFAULT_LOCAL_FULL_BARE = REPO_ROOT / "colab/inputs/full_bare_model.cif"

# Verified 0 Cys / 0 Pro / 0 sequon Phase 3 v2 T3_seed4_cath34050 champion sequences (126 aa)
FALLBACK_SEEDS: dict[str, str] = {
    "T3_seed4_cath34050_step10": (
        "AKKIALVLTASATKAQAELTIELLQKQGKEIVIVTNNYASTLATAKELAAKYNIDLHVANSDTADAITATVLSLKGDGAIVFGSLAGSAAIVAKLRAAGIATIRVSSDDTDAQVRAKVDALIAQIE"
    ),
    "T3_seed4_cath34050_step5": (
        "AKKIALVLTASATKAQAELTIELLQKQGKEIVIVTNNYASTLATAKELAAKYNIDLHVANSDTADAVTATVLSLKGDGAIVFGSGAGSAAIVAKLRAAGIATIRISSDDTDAQVRAKVDALIAQIE"
    ),
}

EXPECTED_A3G3F_CHAINS: dict[str, str] = {
    "C": "NAG", "D": "NAG", "E": "FUC", "F": "BMA", "G": "MAN", "H": "MAN",
    "I": "NAG", "J": "NAG", "K": "NAG", "L": "GAL", "M": "GAL", "N": "GAL",
}


def load_optiona_seed_sequences(
    final_val_json: Path | None = DEFAULT_FINAL_VAL_JSON,
    t3_steps_jsonl: Path | None = DEFAULT_T3_STEPS_JSONL,
) -> dict[str, str]:
    """Load verified T3_step10 & T3_step5 sequences (from final_val JSON, T3 steps.jsonl, or fallback)."""
    found: dict[str, str] = {}
    if final_val_json is not None and final_val_json.exists():
        data = json.loads(final_val_json.read_text(encoding="utf-8"))
        for row in data.get("candidates_summary") or []:
            cid = str(row.get("cand_id") or "")
            if cid in FALLBACK_SEEDS and row.get("sequence"):
                found[cid] = str(row["sequence"]).strip().upper()
    if len(found) < 2 and t3_steps_jsonl is not None and t3_steps_jsonl.exists():
        for ln in t3_steps_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            st = int(r.get("step", -1))
            if st == 10 and "T3_seed4_cath34050_step10" not in found:
                found["T3_seed4_cath34050_step10"] = str(r.get("proposed_sequence") or r.get("sequence") or "").strip().upper()
            elif st == 5 and "T3_seed4_cath34050_step5" not in found:
                found["T3_seed4_cath34050_step5"] = str(r.get("proposed_sequence") or r.get("sequence") or "").strip().upper()
    for k, seq in FALLBACK_SEEDS.items():
        found.setdefault(k, seq)
        proposals.validate_binder_seq(found[k], f"OptionA seed {k}", exclude_aa="CP", forbid_sequon=True)
    return found


def build_optiona_trajectories(
    *,
    base_config: Path = DEFAULT_BASE_CONFIG,
    final_val_json: Path = DEFAULT_FINAL_VAL_JSON,
    t3_steps_jsonl: Path = DEFAULT_T3_STEPS_JSONL,
    run_root: Path = DEFAULT_RUN_ROOT,
    base_seed: int = 202611293,
) -> list[dict[str, Any]]:
    """Build Option A 2-trajectory roster (A1_T3_step10 & A2_T3_step5, 90 steps each, step-45 early kill)."""
    seqs = load_optiona_seed_sequences(final_val_json=final_val_json, t3_steps_jsonl=t3_steps_jsonl)
    base_cfg = load_config(base_config)

    specs = [
        {
            "slot": "A1_T3_step10",
            "source_backbone": "T3_seed4_cath34050_step10",
            "fold_id": "cath_3_40_50",
            "seq": seqs["T3_seed4_cath34050_step10"],
            "steps": 90,
            "early_kill_step": 45,
            "early_kill_min_g_ip": 0.72,
            "seed": base_seed + 1000,
        },
        {
            "slot": "A2_T3_step5",
            "source_backbone": "T3_seed4_cath34050_step5",
            "fold_id": "cath_3_40_50",
            "seq": seqs["T3_seed4_cath34050_step5"],
            "steps": 90,
            "early_kill_step": 45,
            "early_kill_min_g_ip": 0.72,
            "seed": base_seed + 2000,
        },
    ]

    trajs: list[dict[str, Any]] = []
    for sp in specs:
        seq = sp["seq"]
        proposals.validate_binder_seq(seq, sp["slot"], exclude_aa="CP", forbid_sequon=True)
        tdir = run_root / sp["slot"]
        cfg = dict(base_cfg)
        cfg.update(
            {
                "name": f"wave11_optA_{sp['slot']}",
                "job": f"wave11_optA_{sp['slot']}",
                "source_backbone": sp["source_backbone"],
                "out_dir": str(tdir),
                "binder_seq": seq,
                "binder_length": len(seq),
                "steps": int(sp["steps"]),
                "seed": int(sp["seed"]),
                # Calibrated Phase 3 v2 annealing + seed_rotate_reeval (automatic on seed_pool)
                "T_init": 0.25,
                "T_final": 0.05,
                "temp_schedule": "exp",
                "half_life": 35.0,
                "margin": 0.0,
                "lazy_two_seed": True,
                "seed_pool": [11, 22, 33],
                "seed_rotate_interval": 15,
                "second_seed_offset": 100,
                # Option A aromatic CH-pi unlock (W11-14 + carb_blosum W:+2.8/Y:+2.0 + w_max_count=4)
                "mutation_method": "carb_blosum",
                "blosum_temp": 1.5,
                "wf_cap_frac": 0.08,
                "w_max_count": 4,
                "mask_mode": "interface",
                "interface_dist": 6.0,
                "p_nonint": 0.10,
                "mask_refresh_interval": 10,
                "exclude_aa": "CP",
                "forbid_sequon": True,
                "allow_init_forbidden": False,
                "ch_pi_target_chains": None,
                "glycan_sub_epitope_chains": None,
                "glycan_iptm_agg": "sub_epitope_mean",
                "w_ch_pi": 0.40,
                "ch_pi_cap": 3,
                "ch_pi_trp_tyr_only": True,
                "ch_pi_min_dist": 3.2,
                "ch_pi_max_dist": 4.6,
                # Calibrated biophysical fixes
                "d0_glycan": 4.0,
                "w5_rmsd_core": 0.0,
                "mpnn_project_interval": 0,
                "mpnn_max_mutations": 4,
                "glyco_stereo_raw_af3": True,
                "hard_reject_stereo_hack": True,
                "w_sugar_clash": 0.40,
                "glyco_min_clash_hard_cutoff": 1.50,
                "glyco_hard_clash_185_min_count": 2,
                "glyco_hard_clash_220_min_count": 6,
                "w_full_bare_clash": 0.0,
                "w_full_bare_clash_trigger": 0.40,
                "w_full_bare_clash_cap": 1.60,
                "full_bare_clash_scale": 80.0,
                "burial_mode": "top2_nonroot",
                "f_bur_gly_target": 0.55,
                "w_f_bur_gly": 0.80,
                "include_apo": True,
                "apo_holo_rmsd_max": 1.5,
                "buckets": [256, 384],
            }
        )
        trajs.append({**sp, "out_dir": str(tdir), "config": cfg})
    return trajs


def _best_g_ip_and_chpi_from_steps(steps_jsonl: Path) -> tuple[float, int]:
    if not steps_jsonl.exists():
        return 0.0, 0
    best_g = 0.0
    best_ch = 0
    for ln in steps_jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("is_reeval") or r.get("reason") == "seed_rotate_reeval":
            continue
        if bool(r.get("stereo_hard_fail")) or float(r.get("J") if r.get("J") is not None else -1e9) <= -1e5:
            continue
        g_m2 = float(r.get("glycan_iptm_min2") or 0.0)
        g_st = float(((r.get("states") or {}).get("glyco") or {}).get("glycan_iptm") or 0.0)
        g_val = g_m2 if g_m2 > 0.0 else g_st
        best_g = max(best_g, g_val)
        best_ch = max(best_ch, int(r.get("ch_pi_contacts") or 0))
    return best_g, best_ch


def run_dry_check(
    trajs: list[dict[str, Any]],
    *,
    local_target_fasta: Path | None = None,
    local_full_bare: Path | None = None,
) -> dict[str, Any]:
    """Strict zero-GPU preflight check verifying both Option A trajectories, CH-pi config, MSA, and FullBareStericMap."""
    if len(trajs) != 2:
        raise ValueError(f"Expected 2 Option A trajectories, got {len(trajs)}")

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

        # Assert exact Option A W11-14 + aromatic proposal + annealing settings
        assert tc_cfg["ch_pi_target_chains"] is None
        assert tc_cfg["glycan_sub_epitope_chains"] is None
        assert float(tc_cfg["w_ch_pi"]) == 0.40 and int(tc_cfg["ch_pi_cap"]) == 3
        assert tc_cfg["ch_pi_trp_tyr_only"] is True
        assert float(tc_cfg["ch_pi_min_dist"]) == 3.2 and float(tc_cfg["ch_pi_max_dist"]) == 4.6
        assert str(tc_cfg["mutation_method"]) == "carb_blosum"
        assert float(tc_cfg["blosum_temp"]) == 1.5
        assert int(tc_cfg["w_max_count"]) == 4 and float(tc_cfg["wf_cap_frac"]) == 0.08
        assert str(tc_cfg["mask_mode"]) == "interface" and float(tc_cfg["interface_dist"]) == 6.0
        assert float(tc_cfg["p_nonint"]) == 0.10
        assert float(tc_cfg["T_init"]) == 0.25 and float(tc_cfg["T_final"]) == 0.05
        assert str(tc_cfg["temp_schedule"]) == "exp" and float(tc_cfg["half_life"]) == 35.0
        assert float(tc_cfg["d0_glycan"]) == 4.0 and float(tc_cfg["w5_rmsd_core"]) == 0.0
        assert int(tc_cfg["mpnn_project_interval"]) == 0 and tc_cfg["glyco_stereo_raw_af3"] is True
        assert proposals._CARB_AA_BIAS["W"] == 2.8 and proposals._CARB_AA_BIAS["Y"] == 2.0

        states = build_states_from_config(tc_cfg)
        assert [s["name"] for s in states] == ["glyco", "bare", "apo"]
        g_json = predictor.build_state_af3_json("dry_optA", states[0], {"B": seq}, msa_cache=msa_cache, seed=11)
        lig_map = {e["ligand"]["id"]: e["ligand"]["ccdCodes"][0] for e in g_json["sequences"] if "ligand" in e}
        assert lig_map == EXPECTED_A3G3F_CHAINS
        assert g_json["bondedAtomPairs"][0] == [["A", 51, "ND2"], ["C", 1, "C1"]]

        g_tok = len(s4_seq) + len(seq) + 146
        assert g_tok <= 384
        traj_reports.append(
            {
                "slot": tr["slot"],
                "source_backbone": tr["source_backbone"],
                "out_dir": tr["out_dir"],
                "binder_len": len(seq),
                "hygiene_000": f"{seq.count('C')}/{seq.count('P')}/{proposals.sequon_count(seq)}",
                "init_W_Y_F": f"W={seq.count('W')},Y={seq.count('Y')},F={seq.count('F')}",
                "steps": int(tc_cfg["steps"]),
                "early_kill_step": int(tr["early_kill_step"]),
                "early_kill_min_g_ip": float(tr["early_kill_min_g_ip"]),
                "seed": int(tc_cfg["seed"]),
                "tokens": {"glyco": g_tok, "bare": len(s4_seq) + len(seq), "apo": len(seq)},
            }
        )

    return {
        "status": "OPTIONA_CHPI_DRY_CHECK_PASS",
        "run_root": str(Path(trajs[0]["out_dir"]).parent),
        "n_trajectories": len(trajs),
        "total_max_steps": sum(int(t["steps"]) for t in trajs),
        "sushi4_len": len(s4_seq),
        "sushi4_align_rmsd_A": round(align_rmsd, 6),
        "full_bare_domain_atoms": int(len(smap.domain_heavy_xyz)),
        "msa_info": msa_info,
        "optionA_chpi_params": {
            "ch_pi_target_chains": None,
            "glycan_sub_epitope_chains": None,
            "w_ch_pi": 0.40,
            "ch_pi_cap": 3,
            "ch_pi_trp_tyr_only": True,
            "ch_pi_dist": [3.2, 4.6],
            "carb_bias_W_Y": [proposals._CARB_AA_BIAS["W"], proposals._CARB_AA_BIAS["Y"]],
            "w_max_count": 4,
            "wf_cap_frac": 0.08,
            "blosum_temp": 1.5,
            "mask_mode": "interface",
            "interface_dist": 6.0,
            "p_nonint": 0.10,
            "T_schedule": [0.25, 0.05, "exp", 35.0],
        },
        "trajectories": traj_reports,
    }


def run_sequential_optiona(trajs: list[dict[str, Any]], *, run_root: Path) -> dict[str, Any]:
    """Execute A1_T3_step10 & A2_T3_step5 sequentially on one persistent AF3HotRunner with step-45 early kill."""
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
            ek_g_ip = float(tr["early_kill_min_g_ip"])
            t0 = time.time()

            if done_flag.exists():
                print(f"[{idx}/{len(trajs)}] {slot}: SKIP (already has {done_flag})", flush=True)
                status = "SKIPPED_DONE"
            elif 0 < ek_step < int(tr["steps"]):
                print(
                    f"[{idx}/{len(trajs)}] {slot}: Stage A (steps 1..{ek_step}) early-kill gate: best_s4_g_ip < {ek_g_ip} AND ch_pi == 0",
                    flush=True,
                )
                cfg_a = dict(tr["config"])
                cfg_a["steps"] = ek_step
                mcmc.run(cfg_a, runner=shared_runner)
                best_g, best_ch = _best_g_ip_and_chpi_from_steps(tdir / "steps.jsonl")
                if best_g < ek_g_ip and best_ch == 0:
                    status = f"EARLY_KILLED_STEP_{ek_step}"
                    ek_rep = {
                        "slot": slot,
                        "status": status,
                        "step_checked": ek_step,
                        "best_s4_g_ip": round(best_g, 4),
                        "best_ch_pi": int(best_ch),
                        "threshold_g_ip": ek_g_ip,
                        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    }
                    (tdir / "early_kill_report.json").write_text(json.dumps(ek_rep, indent=2) + "\n", encoding="utf-8")
                    print(
                        f"[{idx}/{len(trajs)}] {slot}: EARLY_KILL triggered (best_s4_g_ip={best_g:.4f} < {ek_g_ip} and ch_pi=0)",
                        flush=True,
                    )
                else:
                    print(
                        f"[{idx}/{len(trajs)}] {slot}: PASSED step-{ek_step} gate (best_s4_g_ip={best_g:.4f}, best_ch_pi={best_ch}) -> resuming to {tr['steps']}",
                        flush=True,
                    )
                    if done_flag.exists():
                        done_flag.unlink()
                    mcmc.run(tr["config"], runner=shared_runner)
                    status = "COMPLETED"
            else:
                mcmc.run(tr["config"], runner=shared_runner)
                status = "COMPLETED"

            best_g, best_ch = _best_g_ip_and_chpi_from_steps(tdir / "steps.jsonl")
            best_sum = tdir / "best_summary.json"
            bdata = json.loads(best_sum.read_text(encoding="utf-8")) if best_sum.exists() else {}
            results.append(
                {
                    "slot": slot,
                    "source_backbone": tr["source_backbone"],
                    "status": status,
                    "wall_s": round(time.time() - t0, 1),
                    "best_s4_g_ip": round(best_g, 4),
                    "best_ch_pi": int(best_ch),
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
    (run_root / "optionA_chpi_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (run_root / ".done_wave11_optionA_chpi").write_text(summary["completed_utc"] + "\n", encoding="utf-8")
    print("OPTIONA_CHPI_ALL_DONE", json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 11 Option A Sequential CH-pi Unlock Runner on work.")
    ap.add_argument("--dry-check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--base-config", type=Path, default=DEFAULT_BASE_CONFIG)
    ap.add_argument("--final-val-json", type=Path, default=DEFAULT_FINAL_VAL_JSON)
    ap.add_argument("--t3-steps-jsonl", type=Path, default=DEFAULT_T3_STEPS_JSONL)
    ap.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    ap.add_argument("--base-seed", type=int, default=202611293)
    args = ap.parse_args()

    if not args.dry_check and not args.run:
        ap.error("Specify --dry-check or --run")

    trajs = build_optiona_trajectories(
        base_config=args.base_config,
        final_val_json=args.final_val_json,
        t3_steps_jsonl=args.t3_steps_jsonl,
        run_root=args.run_root,
        base_seed=args.base_seed,
    )
    if args.dry_check:
        rep = run_dry_check(trajs)
        print(json.dumps(rep, indent=2))
        return 0
    run_sequential_optiona(trajs, run_root=args.run_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
