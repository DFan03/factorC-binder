#!/usr/bin/env python3
"""Wave 11 Phase 3 Final Validation Suite (<= 4 candidates, ~45-50 min on work A100-80GB).

Pipeline stages:
  0. Auto-harvest <= 4 unique clean (0 Cys / 0 Pro / 0 sequon, stereo_hard_fail==False) candidates
     from wave11_phase3_work_v2/{T1_v2_rescued,T2_seed2_cath26040,T3_seed4_cath34050}/steps.jsonl,
     plus rescued T1_step49 (if diverse/unbeaten), logging T4_blank_125aa control outcome.
     Optionally generates 1 distal-surface SolubleMPNN polish variant (rASA>=0.35, >6.0 A from
     glycan & Sushi4, CPU CUDA_VISIBLE_DEVICES="", 0/0/0) ONLY for candidates with apo_sol_loss > 0.20
     when < 4 total slots are used.
  1. Sub-phase 1 (buckets=(256, 384), shared AF3HotRunner):
       - 5 unseen seeds [101..105] on Sushi4(549..632)+A3G3F, bare(Sushi4), apo (d0_glycan=4.0)
       - 2 seeds [101, 102] apo 2x homodimer (ipSAE < 0.30, ipTM < 0.25)
  2. Sub-phase 1.5 (tmol 0.2.0 beta2016_cart FastRelax):
       - Relax all 5 unseen-seed Sushi4+A3G3F poses + strict 12/12 raw_af3_mode=False stereo & clash22
  3. Sub-phase 2 (buckets=(1280, 1536), shared AF3HotRunner, intact full994, pairedMsa="", templates=[]):
       - 3 seeds [101, 102, 103] full994_n624
       - 2 seeds [101, 102] full994_bare
       - 1 seed [101] full994_n523_only (score_full994_n523_only_geometry)
       - 1 seed [101] full994_dual
  4. Evaluate Platinum's Calibrated Phase 3 GO Gate explicitly and emit JSON/TSV + .done marker.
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
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
DESIGN_DIR = REPO_ROOT / "scripts" / "design"
COLAB_DIR = REPO_ROOT / "scripts" / "colab"
for _p in (str(HALL_DIR), str(DESIGN_DIR), str(COLAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_common as cc  # noqa: E402
import n624_wave10_batch1_fusion as b1  # noqa: E402
import n624_wave10_fusion_full994_probe as fp  # noqa: E402
import n624_wave10_m1_a as m1a  # noqa: E402
import n624_wave10_recovery_dryrun as rec  # noqa: E402
import n624_wave10_wetlab_polish as wp  # noqa: E402
from af3_hall import predictor, proposals, scoring, structure  # noqa: E402
from af3_hall.config import build_states_from_config, load_config  # noqa: E402
from af3_hall.relax import TmolRelaxer  # noqa: E402
from af3_hall.scoring import AA3_TO_1  # noqa: E402

DEFAULT_PHASE3_ROOT = Path("<DATA_ROOT>/pd/runs/wave11_phase3_work_v2")
DEFAULT_RESCUED_T1_JSON = REPO_ROOT / "glyco_binders/results/wave11_phase3_work_v1_halted/rescued_t1_candidates.json"
DEFAULT_CONFIG = REPO_ROOT / "glyco_binders/configs/wave11_phase2_pilot_v2.yaml"
DEFAULT_RUN_DIR = Path("<DATA_ROOT>/pd/runs/wave11_phase3_final_val")
DEFAULT_LOCAL_FASTA = REPO_ROOT / "glyco_binders/inputs/sushi4_549_632_mature.fasta"
DEFAULT_LOCAL_FULL_BARE_CIF = REPO_ROOT / "colab/inputs/full_bare_model.cif"
DEFAULT_TMOL_PYTHON = "<DATA_ROOT>/miniforge3/envs/rfd4/bin/python"
DEFAULT_MPNN_DIR = Path("<DATA_ROOT>/pd/tools/LigandMPNN")
DEFAULT_SOL_MPNN_CKPT = Path("<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/solublempnn_v_48_020.pt")
DEFAULT_MPNN_PYTHON = "<DATA_ROOT>/miniforge3/envs/mpnn/bin/python"

PRIMARY_SLOTS: tuple[str, ...] = ("T1_v2_rescued", "T2_seed2_cath26040", "T3_seed4_cath34050")
CONTROL_SLOT = "T4_blank_125aa"

UNSEEN_SEEDS: tuple[int, ...] = (101, 102, 103, 104, 105)
HOMODIMER_SEEDS: tuple[int, ...] = (101, 102)
FULL994_N624_SEEDS: tuple[int, ...] = (101, 102, 103)
FULL994_BARE_SEEDS: tuple[int, ...] = (101, 102)

# Platinum Calibrated Phase 3 GO Gate thresholds
GO_THRESHOLDS: dict[str, float] = {
    "s4_g_ip_mean_min": 0.55,
    "s4_ipsae_gly_d4_mean_min": 0.30,
    "s4_ipsae_gly_d4_min_min": 0.25,
    "s4_top2_fbur_mean_min": 0.55,
    "s4_ch_pi_mean_min": 1.0,
    "s4_bare_mean_max": 0.20,
    "s4_apo_plddt_min_100": 85.0,
    "s4_apo_ca_rmsd_max": 1.50,
    "homodimer_ipsae_max": 0.30,
    "homodimer_iptm_max": 0.25,
    "tmol_clash22_max": 0.0,
    "f994_n624_g_ip_mean_min": 0.45,
    "f994_n624_c45_mean_min": 20.0,
    "f994_n624_clash22_max": 0.0,
    "f994_bare_ov_mean_max": 0.20,
}


def _extract_row_seq(row: dict[str, Any]) -> str:
    seq = str(row.get("proposed_sequence") or row.get("sequence") or "").strip().upper()
    if not seq and isinstance(row.get("protomers"), dict):
        seq = str(row["protomers"].get("B") or next(iter(row["protomers"].values()), "")).strip().upper()
    return seq


def _extract_apo_sol_loss(row: dict[str, Any]) -> float:
    val = row.get("apo_sol_loss")
    if val is not None:
        return float(val)
    apo_st = (row.get("states") or {}).get("apo") or {}
    if apo_st.get("sol_loss") is not None:
        return float(apo_st["sol_loss"])
    return 0.0


def _resolve_row_glyco_cif(traj_dir: Path, row: dict[str, Any]) -> Path | None:
    cand_paths: list[Path] = []
    if row.get("glyco_cif"):
        cand_paths.append(Path(str(row["glyco_cif"])))
    st = int(row.get("step", -1))
    if st >= 0:
        cand_paths.append(traj_dir / "checkpoints" / f"step_{st:04d}_glyco.cif")
    cand_paths.extend(
        [
            traj_dir / "best_clean_glyco.cif",
            traj_dir / "best_glyco.cif",
            traj_dir / "cur_glyco.cif",
        ]
    )
    for p in cand_paths:
        if p.exists():
            return p
    return None


def _is_clean_non_hardfail_row(row: dict[str, Any]) -> tuple[bool, str]:
    if bool(row.get("is_reeval")) or str(row.get("reason") or "") == "seed_rotate_reeval":
        return False, ""
    if bool(row.get("stereo_hard_fail")) or float(row.get("J", -1e9)) <= -1e5:
        return False, ""
    seq = _extract_row_seq(row)
    if not seq:
        return False, ""
    try:
        proposals.validate_binder_seq(seq, "harvest", exclude_aa="CP", forbid_sequon=True)
    except (ValueError, proposals.ForbiddenSequenceError):
        return False, ""
    return True, seq


def _candidate_rank_key(cand: dict[str, Any]) -> tuple[int, int, float, float, float, int]:
    fb = int(cand.get("train_fb", 9999))
    two_s = 1 if bool(cand.get("train_two_seed", False)) else 0
    return (
        1 if fb == 0 else 0,
        two_s,
        float(cand.get("train_J", -1e9)),
        float(cand.get("train_ipsae_g_d4", 0.0)),
        float(cand.get("train_min2", 0.0)),
        -fb,
    )


def summarize_t4_control(phase3_root: Path) -> dict[str, Any]:
    """Read T4_blank_125aa control outcome cleanly (early-kill or completed steps)."""
    t4_dir = phase3_root / CONTROL_SLOT
    if not t4_dir.exists():
        return {"present": False, "slot": CONTROL_SLOT, "status": "NOT_FOUND"}
    ek_path = t4_dir / "early_kill_report.json"
    ek_data = json.loads(ek_path.read_text(encoding="utf-8")) if ek_path.exists() else None
    steps_p = t4_dir / "steps.jsonl"
    if not steps_p.exists():
        return {
            "present": True,
            "slot": CONTROL_SLOT,
            "status": ek_data.get("status", "NO_STEPS") if ek_data else "NO_STEPS",
            "early_kill_report": ek_data,
        }
    rows = [json.loads(ln) for ln in steps_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    props = [r for r in rows if int(r.get("step", 0)) >= 1 and not r.get("is_reeval") and r.get("reason") != "seed_rotate_reeval"]
    non_re = [r for r in rows if not r.get("is_reeval") and r.get("reason") != "seed_rotate_reeval"]
    best_m2 = max((float(r.get("glycan_iptm_min2") or 0.0) for r in non_re), default=0.0)
    best_ig = max((float(r.get("ipsae_glycan_min") or 0.0) for r in non_re), default=0.0)
    best_j = max((float(r.get("J") if r.get("J") is not None else -1e9) for r in non_re), default=-1e9)
    n_acc = sum(1 for r in props if bool(r.get("accepted")))
    return {
        "present": True,
        "slot": CONTROL_SLOT,
        "status": ek_data["status"] if ek_data else ("COMPLETED" if (t4_dir / ".done_af3_hall").exists() else "PARTIAL"),
        "proposal_steps": len(props),
        "accepted_steps": n_acc,
        "best_min2": round(best_m2, 4),
        "best_ipsae_g_d4": round(best_ig, 4),
        "best_J": round(best_j, 4),
        "early_kill_report": ek_data,
    }


def load_explicit_candidates(
    candidates_json: Path,
    *,
    max_candidates: int = 8,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load an explicit candidate manifest (list or {'candidates': ...}) enforcing 0 Cys / 0 Pro / 0 sequon."""
    raw = json.loads(candidates_json.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict):
        c_raw = raw.get("candidates")
        if isinstance(c_raw, list):
            items = c_raw
        elif isinstance(c_raw, dict):
            items = [{"cand_id": k, **v} for k, v in c_raw.items()]
        else:
            raise ValueError(f"Unsupported candidates_json schema in {candidates_json}")
    else:
        raise ValueError(f"Unsupported candidates_json root type in {candidates_json}")

    cands: list[dict[str, Any]] = []
    seen_seqs: set[str] = set()
    for idx, entry in enumerate(items):
        if len(cands) >= max_candidates:
            break
        cid = str(entry.get("cand_id") or entry.get("id") or f"cand_{idx + 1}")
        seq = str(entry.get("sequence") or entry.get("best_sequence") or "").strip().upper()
        if not seq:
            raise ValueError(f"Candidate {cid} missing sequence in {candidates_json}")
        proposals.validate_binder_seq(seq, cid, exclude_aa="CP", forbid_sequon=True)
        if seq in seen_seqs:
            continue
        seen_seqs.add(seq)
        cands.append(
            {
                "cand_id": cid,
                "source_slot": str(entry.get("source_slot") or cid),
                "source_step": int(entry.get("source_step", entry.get("best_step", 0))),
                "mutations": str(entry.get("mutations") or "explicit"),
                "sequence": seq,
                "binder_len": len(seq),
                "hygiene_000": f"{seq.count('C')}/{seq.count('P')}/{proposals.sequon_count(seq)}",
                "train_J": round(float(entry.get("train_J", entry.get("best_J", 0.0))), 4),
                "train_min2": round(float(entry.get("train_min2", entry.get("best_g_ip", 0.0))), 4),
                "train_ipsae_g_d4": round(float(entry.get("train_ipsae_g_d4", 0.0)), 4),
                "train_fb": int(entry.get("train_fb", 0)),
                "train_two_seed": True,
                "train_apo_sol_loss": round(float(entry.get("train_apo_sol_loss", 0.0)), 4),
                "source_glyco_cif": entry.get("source_glyco_cif"),
                "is_polished": False,
            }
        )
    if not cands:
        raise ValueError(f"No valid clean candidates loaded from {candidates_json}")
    return cands, {"present": False, "source": str(candidates_json)}


def harvest_candidates(
    phase3_root: Path,
    *,
    rescued_t1_json: Path | None = DEFAULT_RESCUED_T1_JSON,
    max_candidates: int = 4,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Auto-harvest <= max_candidates unique clean candidates from T1..T3 + rescued T1_step49."""
    slot_dirs: list[tuple[str, Path]] = []
    for sl in PRIMARY_SLOTS:
        d = phase3_root / sl
        if (d / "steps.jsonl").exists():
            slot_dirs.append((sl, d))
    if not slot_dirs and phase3_root.exists():
        # Flexible fallback (e.g., dry-check on wave11_phase3_work_v1_halted containing T1_v2_step16)
        for d in sorted(phase3_root.iterdir()):
            if d.is_dir() and d.name != CONTROL_SLOT and d.name.startswith(("T1", "T2", "T3")) and (d / "steps.jsonl").exists():
                slot_dirs.append((d.name, d))

    per_slot_ranked: dict[str, list[dict[str, Any]]] = {}
    for slot_name, tdir in slot_dirs:
        best_by_seq: dict[str, dict[str, Any]] = {}
        for ln in (tdir / "steps.jsonl").read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            ok, seq = _is_clean_non_hardfail_row(r)
            if not ok:
                continue
            st = int(r.get("step", 0))
            two_s = bool(r.get("two_seed_evaluated", False)) or (st == 0)
            cif_p = _resolve_row_glyco_cif(tdir, r)
            cand = {
                "cand_id": f"{slot_name}_step{st}",
                "source_slot": slot_name,
                "source_step": st,
                "mutations": str(r.get("mutations") or "none"),
                "sequence": seq,
                "binder_len": len(seq),
                "hygiene_000": f"{seq.count('C')}/{seq.count('P')}/{proposals.sequon_count(seq)}",
                "train_J": round(float(r.get("J") if r.get("J") is not None else -1e9), 4),
                "train_min2": round(float(r.get("glycan_iptm_min2") or 0.0), 4),
                "train_ipsae_g_d4": round(float(r.get("ipsae_glycan_min") or 0.0), 4),
                "train_fb": int(r.get("full_bare_clash_atoms") if r.get("full_bare_clash_atoms") is not None else 9999),
                "train_two_seed": two_s,
                "train_apo_sol_loss": round(_extract_apo_sol_loss(r), 4),
                "source_glyco_cif": str(cif_p) if cif_p is not None else None,
                "is_polished": False,
            }
            prev = best_by_seq.get(seq)
            if prev is None or _candidate_rank_key(cand) > _candidate_rank_key(prev):
                best_by_seq[seq] = cand
        ranked = sorted(best_by_seq.values(), key=_candidate_rank_key, reverse=True)
        if ranked:
            per_slot_ranked[slot_name] = ranked

    selected: list[dict[str, Any]] = []
    seen_seqs: set[str] = set()

    # 1) Take top-1 clean candidate per trajectory (T1, T2, T3) for fold diversity
    for slot_name, _ in slot_dirs:
        for cand in per_slot_ranked.get(slot_name, []):
            if cand["sequence"] not in seen_seqs:
                selected.append(cand)
                seen_seqs.add(cand["sequence"])
                break
        if len(selected) >= max_candidates:
            break

    # 2) Backfill any remaining slots from fb==0 pool first (prioritizing highest ipsae_g(d4), then J)
    if len(selected) < max_candidates:
        pool_fb0 = [
            c
            for ranked in per_slot_ranked.values()
            for c in ranked
            if c["sequence"] not in seen_seqs and int(c.get("train_fb", 9999)) == 0
        ]
        pool_fb0.sort(
            key=lambda c: (
                1 if bool(c.get("train_two_seed", False)) else 0,
                float(c.get("train_ipsae_g_d4", 0.0)),
                float(c.get("train_J", -1e9)),
                float(c.get("train_min2", 0.0)),
            ),
            reverse=True,
        )
        for c in pool_fb0:
            if len(selected) >= max_candidates:
                break
            if c["sequence"] not in seen_seqs:
                selected.append(c)
                seen_seqs.add(c["sequence"])

    # 3) Consider rescued T1_step49 if slots still remain OR it strictly beats all harvested candidates on ipsae_g(d4)
    rescued_cand: dict[str, Any] | None = None
    if rescued_t1_json is not None and rescued_t1_json.exists():
        rdata = json.loads(rescued_t1_json.read_text(encoding="utf-8"))
        raw_cands = rdata.get("candidates")
        t49: dict[str, Any] | None = None
        if isinstance(raw_cands, dict):
            t49 = raw_cands.get("T1_step49")
        elif isinstance(raw_cands, list):
            for item in raw_cands:
                if isinstance(item, dict) and (str(item.get("label") or "") == "T1_step49" or int(item.get("step", -1)) == 49):
                    t49 = item
                    break
        if t49:
            seq49 = str(t49.get("sequence") or "").strip().upper()
            try:
                proposals.validate_binder_seq(seq49, "rescued T1_step49", exclude_aa="CP", forbid_sequon=True)
                if not bool(t49.get("stereo_hard_fail", False)) and seq49 not in seen_seqs:
                    cif49 = Path(str(t49["cif_path"])) if t49.get("cif_path") and Path(str(t49["cif_path"])).exists() else None
                    rescued_cand = {
                        "cand_id": "rescued_v1_T1_step49",
                        "source_slot": "wave11_p3_v1_halted",
                        "source_step": int(t49.get("step", 49)),
                        "mutations": str(t49.get("mutations") or "N38D,R97G"),
                        "sequence": seq49,
                        "binder_len": len(seq49),
                        "hygiene_000": f"{seq49.count('C')}/{seq49.count('P')}/{proposals.sequon_count(seq49)}",
                        "train_J": round(float(t49.get("J", 0.0)), 4),
                        "train_min2": round(float(t49.get("glycan_iptm_min2", t49.get("min2", 0.0))), 4),
                        "train_ipsae_g_d4": round(float(t49.get("ipsae_glycan_min", t49.get("ipsae_g_d4", 0.0))), 4),
                        "train_fb": int(t49.get("full_bare_clash_atoms", t49.get("fb", 13))),
                        "train_two_seed": True,
                        "train_apo_sol_loss": round(float(t49.get("apo_sol_loss", 0.0)), 4),
                        "source_glyco_cif": str(cif49) if cif49 is not None else None,
                        "is_polished": False,
                    }
            except (ValueError, proposals.ForbiddenSequenceError):
                rescued_cand = None

    max_selected_ipsae = max((float(c["train_ipsae_g_d4"]) for c in selected), default=0.0)
    if rescued_cand is not None:
        if len(selected) < max_candidates:
            selected.append(rescued_cand)
            seen_seqs.add(rescued_cand["sequence"])
        elif float(rescued_cand["train_ipsae_g_d4"]) > max_selected_ipsae:
            selected.sort(key=_candidate_rank_key, reverse=True)
            selected[-1] = rescued_cand
            seen_seqs = {c["sequence"] for c in selected}

    # 4) Backfill any still-empty slots from remaining non-fb0 candidates
    if len(selected) < max_candidates:
        pool_rest = [
            c
            for ranked in per_slot_ranked.values()
            for c in ranked
            if c["sequence"] not in seen_seqs
        ]
        pool_rest.sort(key=_candidate_rank_key, reverse=True)
        for c in pool_rest:
            if len(selected) >= max_candidates:
                break
            if c["sequence"] not in seen_seqs:
                selected.append(c)
                seen_seqs.add(c["sequence"])

    t4_summary = summarize_t4_control(phase3_root)
    return selected[:max_candidates], t4_summary


def maybe_append_surface_polish(
    candidates: list[dict[str, Any]],
    *,
    max_candidates: int = 4,
    sol_loss_threshold: float = 0.20,
    mpnn_dir: Path = DEFAULT_MPNN_DIR,
    mpnn_ckpt: Path = DEFAULT_SOL_MPNN_CKPT,
    mpnn_python: str = DEFAULT_MPNN_PYTHON,
    tmp_dir: Path = Path("/tmp"),
    seed: int = 20261129,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate 1 distal-surface SolubleMPNN polish variant ONLY if apo_sol_loss > 0.20 and slots remain (< max_candidates)."""
    out = list(candidates)
    seen = {c["sequence"] for c in out}
    events: list[dict[str, Any]] = []

    if len(out) >= max_candidates:
        return out, events

    eligible = [c for c in out if float(c.get("train_apo_sol_loss", 0.0)) > sol_loss_threshold]
    if not eligible:
        return out, events

    if not mpnn_dir.exists() or not mpnn_ckpt.exists():
        for c in eligible:
            events.append({"cand_id": c["cand_id"], "status": "SKIPPED_MPNN_MISSING", "apo_sol_loss": c["train_apo_sol_loss"]})
        return out, events

    tmp_dir.mkdir(parents=True, exist_ok=True)
    projector = proposals.NonInterfaceMPNNProjector(
        model_type="soluble_mpnn",
        mpnn_dir=mpnn_dir,
        checkpoint=mpnn_ckpt,
        mpnn_python=mpnn_python,
        tmp_dir=tmp_dir,
        max_mutations=4,
        surface_min_rasa=0.35,
        distal_cutoff=6.0,
    )
    for idx, parent in enumerate(eligible):
        if len(out) >= max_candidates:
            break
        cif_str = parent.get("source_glyco_cif")
        if not cif_str or not Path(cif_str).exists():
            events.append({"cand_id": parent["cand_id"], "status": "SKIPPED_NO_CIF"})
            continue
        res = projector.project(Path(cif_str), parent["sequence"], fixed_positions=[], seed=seed + idx)
        if res is None:
            events.append({"cand_id": parent["cand_id"], "status": "NO_VALID_POLISH"})
            continue
        pseq = str(res["seq"]).strip().upper()
        try:
            proposals.validate_binder_seq(pseq, f"polish {parent['cand_id']}", exclude_aa="CP", forbid_sequon=True)
        except (ValueError, proposals.ForbiddenSequenceError) as exc:
            events.append({"cand_id": parent["cand_id"], "status": f"REJECTED_HYGIENE:{exc}"})
            continue
        if pseq in seen:
            events.append({"cand_id": parent["cand_id"], "status": "SKIPPED_DUPLICATE"})
            continue
        mut_label = str(res.get("muts") or res.get("mut_str") or "")
        polished = dict(parent)
        polished.update(
            {
                "cand_id": f"{parent['cand_id']}_solpolish",
                "mutations": f"{parent['mutations']}+{mut_label or 'solpolish'}",
                "sequence": pseq,
                "hygiene_000": f"{pseq.count('C')}/{pseq.count('P')}/{proposals.sequon_count(pseq)}",
                "is_polished": True,
                "polish_parent_id": parent["cand_id"],
                "polish_positions": list(res.get("positions") or []),
            }
        )
        out.append(polished)
        seen.add(pseq)
        events.append(
            {
                "cand_id": polished["cand_id"],
                "parent_id": parent["cand_id"],
                "status": "ADDED",
                "n_mut": len(polished["polish_positions"]),
                "mut_str": mut_label,
            }
        )
    return out[:max_candidates], events


def build_apo_homodimer_af3_json(name: str, binder_seq: str, seed: int) -> dict[str, Any]:
    """Build AF3 v2 JSON for 2x apo homodimer domain-swap check (chains A & B identical, pairedMsa='')."""
    proposals.validate_binder_seq(binder_seq, f"homodimer {name}", exclude_aa="CP", forbid_sequon=True)
    return {
        "name": name,
        "modelSeeds": [int(seed)],
        "dialect": "alphafold3",
        "version": 2,
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": binder_seq,
                    "unpairedMsa": f">A\n{binder_seq}\n",
                    "pairedMsa": "",
                    "templates": [],
                }
            },
            {
                "protein": {
                    "id": "B",
                    "sequence": binder_seq,
                    "unpairedMsa": f">B\n{binder_seq}\n",
                    "pairedMsa": "",
                    "templates": [],
                }
            },
        ],
    }


def score_apo_homodimer(cif_path: Path, summary: dict[str, Any], conf: dict[str, Any]) -> dict[str, Any]:
    """Score 2x apo homodimer with Dunbrack protein ipSAE_min and conservative ipTM (gate < 0.30 / < 0.25)."""
    cx = structure.load_structure(cif_path, target_chain="A", binder_chain="B")
    pae = np.asarray(conf["pae"], dtype=np.float64)
    tok_chains = list(conf["token_chain_ids"])
    tok_coords = scoring.extract_token_coords(cx, tok_chains, protein_chains=["A", "B"])
    ipsae = scoring.compute_ipsae_min(
        pae,
        tok_chains,
        token_coords=tok_coords,
        pae_cutoff=10.0,
        dist_cutoff=10.0,
        target_chain="A",
        binder_chain="B",
        target_chains=["A"],
        glycan_chains=[],
    )
    cp = summary.get("chain_pair_iptm") or []
    pair_ab = float(cp[0][1]) if len(cp) >= 2 and len(cp[0]) >= 2 and cp[0][1] is not None else 0.0
    iptm_ov = float(summary.get("iptm") or 0.0)
    hd_iptm = max(iptm_ov, pair_ab)
    hd_ipsae = float(ipsae["ipsae_min"])
    return {
        "homodimer_ipSAE": round(hd_ipsae, 4),
        "homodimer_ipTM": round(hd_iptm, 4),
        "homodimer_pass": bool(hd_ipsae < GO_THRESHOLDS["homodimer_ipsae_max"] and hd_iptm < GO_THRESHOLDS["homodimer_iptm_max"]),
    }


def evaluate_phase3_go_gate(agg: dict[str, Any]) -> dict[str, Any]:
    """Explicitly evaluate all 16 Platinum Calibrated Phase 3 GO Gate thresholds."""
    n_unseen = int(agg.get("n_unseen_seeds", len(UNSEEN_SEEDS)))
    checks = {
        "s4_g_ip_mean_ge_0.55": float(agg["s4_g_ip_mean"]) >= GO_THRESHOLDS["s4_g_ip_mean_min"],
        "s4_ipsae_gly_d4_mean_ge_0.30": float(agg["s4_ipsae_gly_d4_mean"]) >= GO_THRESHOLDS["s4_ipsae_gly_d4_mean_min"],
        "s4_ipsae_gly_d4_min_ge_0.25": float(agg["s4_ipsae_gly_d4_min"]) >= GO_THRESHOLDS["s4_ipsae_gly_d4_min_min"],
        "s4_top2_fbur_mean_ge_0.55": float(agg["s4_top2_fbur_mean"]) >= GO_THRESHOLDS["s4_top2_fbur_mean_min"],
        "s4_ch_pi_mean_ge_1.0": float(agg["s4_ch_pi_mean"]) >= GO_THRESHOLDS["s4_ch_pi_mean_min"],
        "s4_bare_mean_lt_0.20": float(agg["s4_bare_mean"]) < GO_THRESHOLDS["s4_bare_mean_max"],
        "s4_apo_plddt_min_ge_85": float(agg["s4_apo_plddt_min_100"]) >= GO_THRESHOLDS["s4_apo_plddt_min_100"],
        "s4_apo_ca_rmsd_max_le_1.5": float(agg["s4_apo_ca_rmsd_max"]) <= GO_THRESHOLDS["s4_apo_ca_rmsd_max"],
        "homodimer_ipsae_max_lt_0.30": float(agg["homodimer_ipsae_max"]) < GO_THRESHOLDS["homodimer_ipsae_max"],
        "homodimer_iptm_max_lt_0.25": float(agg["homodimer_iptm_max"]) < GO_THRESHOLDS["homodimer_iptm_max"],
        "post_tmol_clash22_eq_0": int(agg["tmol_clash22_max"]) == 0 and int(agg["tmol_ok_cnt"]) == n_unseen,
        "post_tmol_strict_stereo_all_1": int(agg["tmol_strict_stereo_ok_cnt"]) == n_unseen and int(agg["tmol_ok_cnt"]) == n_unseen,
        "f994_n624_g_ip_mean_ge_0.45": float(agg["f994_n624_g_ip_mean"]) >= GO_THRESHOLDS["f994_n624_g_ip_mean_min"],
        "f994_n624_c45_mean_ge_20": float(agg["f994_n624_c45_mean"]) >= GO_THRESHOLDS["f994_n624_c45_mean_min"],
        "f994_n624_clash22_eq_0": int(agg["f994_n624_clash22_max"]) == 0,
        "f994_bare_ov_mean_lt_0.20": float(agg["f994_bare_ov_mean"]) < GO_THRESHOLDS["f994_bare_ov_mean_max"],
    }
    failed = [k for k, v in checks.items() if not v]
    return {
        "verdict": "GO" if not failed else "NO_GO",
        "go_pass": len(failed) == 0,
        "n_pass": sum(1 for v in checks.values() if v),
        "n_total": len(checks),
        "checks": checks,
        "failed_checks": failed,
    }


def _build_calibrated_cfg(config_path: Path, *, local_target_fasta: Path | None = None) -> dict[str, Any]:
    cfg = load_config(config_path)
    if local_target_fasta is not None:
        cfg["target_fasta"] = str(local_target_fasta)
    elif not Path(str(cfg.get("target_fasta", ""))).exists() and DEFAULT_LOCAL_FASTA.exists():
        cfg["target_fasta"] = str(DEFAULT_LOCAL_FASTA)
    cfg.update(
        {
            "d0_glycan": 4.0,
            "w5_rmsd_core": 0.0,
            "mpnn_project_interval": 0,
            "burial_mode": "top2_nonroot",
            "f_bur_gly_target": 0.55,
            "w_ch_pi": 0.25,
            "ch_pi_cap": 3,
            "ch_pi_target_chains": None,
            "glycan_sub_epitope_chains": None,
            "ch_pi_trp_tyr_only": True,
            "ch_pi_min_dist": 3.2,
            "ch_pi_max_dist": 4.6,
            "wf_cap_frac": 0.12,
            "buckets": [256, 384],
        }
    )
    return cfg


def _load_full994_seq_and_msa(
    full_bare_json: Path,
    full_bare_cif: Path,
    *,
    allow_cif_fallback: bool = False,
) -> tuple[str, tuple[str, str, list[Any]], bool]:
    if full_bare_json.exists():
        fb_seq, fb_msa = fp._load_full_bare_target(full_bare_json)
        if fb_msa[1] != "" or fb_msa[2] != []:
            raise ValueError(f"full994 target MSA leakage: pairedMsa len={len(fb_msa[1])}, templates={len(fb_msa[2])}")
        return fb_seq, fb_msa, True
    if not allow_cif_fallback:
        raise FileNotFoundError(f"full_bare_data.json not found at {full_bare_json}")
    fb_cx = structure.load_structure(full_bare_cif, target_chain="A", binder_chain="A")
    fb_seq = "".join(AA3_TO_1[r] for r in fb_cx.target.resnames)
    if len(fb_seq) != 994 or fb_seq[fp.FULL994_N624_POS - 1 : fp.FULL994_N624_POS + 2] != "NGT":
        raise ValueError(f"Unexpected full_bare_model.cif seq len={len(fb_seq)}")
    return fb_seq, (f">A\n{fb_seq}\n", "", []), False


def run_dry_check(
    *,
    phase3_root: Path,
    rescued_t1_json: Path | None,
    config_path: Path,
    full_bare_cif: Path,
    full_bare_json: Path,
    max_candidates: int = 4,
    candidates_json: Path | None = None,
) -> dict[str, Any]:
    """Strict zero-GPU preflight check verifying harvesting, 0/0/0, homodimer, full994 builders, tmol hook, and GO gate."""
    fb_cif = full_bare_cif if full_bare_cif.exists() else DEFAULT_LOCAL_FULL_BARE_CIF
    if not fb_cif.exists():
        raise FileNotFoundError(f"full_bare_model.cif not found at {full_bare_cif} or {DEFAULT_LOCAL_FULL_BARE_CIF}")

    if candidates_json is not None:
        cands, t4_ctrl = load_explicit_candidates(candidates_json, max_candidates=max_candidates)
    else:
        cands, t4_ctrl = harvest_candidates(
            phase3_root, rescued_t1_json=rescued_t1_json, max_candidates=max_candidates
        )
    if not cands:
        raise ValueError(f"No valid clean candidates harvested from {candidates_json or phase3_root}")

    cfg = _build_calibrated_cfg(config_path)
    state_specs = build_states_from_config(cfg)
    assert [s["name"] for s in state_specs] == ["glyco", "bare", "apo"]
    assert float(cfg["d0_glycan"]) == 4.0 and str(cfg["burial_mode"]) == "top2_nonroot"

    smap = structure.load_full_bare_steric_map(
        fb_cif,
        s4_range=cfg["full_bare_s4_range"],
        exclude_ranges=cfg["full_bare_exclude_ranges"],
    )
    fb_seq, fb_msa, msa_on_host = _load_full994_seq_and_msa(
        full_bare_json, fb_cif, allow_cif_fallback=True
    )

    cand_checks: list[dict[str, Any]] = []
    for c in cands:
        seq = c["sequence"]
        proposals.validate_binder_seq(seq, c["cand_id"], exclude_aa="CP", forbid_sequon=True)
        # 1) Homodimer JSON verification
        hd_pl = build_apo_homodimer_af3_json(f"dry_hd_{c['cand_id']}".lower(), seq, seed=101)
        assert len(hd_pl["sequences"]) == 2
        assert [e["protein"]["id"] for e in hd_pl["sequences"]] == ["A", "B"]
        assert hd_pl["sequences"][0]["protein"]["sequence"] == seq
        assert hd_pl["sequences"][1]["protein"]["sequence"] == seq
        assert hd_pl["sequences"][0]["protein"]["pairedMsa"] == "" and hd_pl["sequences"][1]["protein"]["pairedMsa"] == ""
        assert hd_pl["sequences"][0]["protein"]["templates"] == [] and hd_pl["sequences"][1]["protein"]["templates"] == []
        hd_tok = 2 * len(seq)
        assert hd_tok <= 384, f"Homodimer tokens {hd_tok} > 384"

        # 2) full994_{n624, bare, n523_only, dual} JSON builder verification
        b_msa = (f">B\n{seq}\n", "", [])
        pl_n624 = b1.build_batch1_af3_json(
            name="dry_n624", target_seq=fb_seq, target_msa_fields=fb_msa,
            binder_seq=seq, binder_msa_fields=b_msa, glycan_anchors_1based=(fp.FULL994_N624_POS,), seed=101,
        )
        pl_bare = b1.build_batch1_af3_json(
            name="dry_bare", target_seq=fb_seq, target_msa_fields=fb_msa,
            binder_seq=seq, binder_msa_fields=b_msa, glycan_anchors_1based=(), seed=101,
        )
        pl_n523 = b1.build_batch1_af3_json(
            name="dry_n523", target_seq=fb_seq, target_msa_fields=fb_msa,
            binder_seq=seq, binder_msa_fields=b_msa, glycan_anchors_1based=(fp.FULL994_N523_POS,), seed=101,
        )
        pl_dual = b1.build_batch1_af3_json(
            name="dry_dual", target_seq=fb_seq, target_msa_fields=fb_msa,
            binder_seq=seq, binder_msa_fields=b_msa, glycan_anchors_1based=(fp.FULL994_N523_POS, fp.FULL994_N624_POS), seed=101,
        )
        for pl in (pl_n624, pl_bare, pl_n523, pl_dual):
            prots = [e["protein"] for e in pl["sequences"] if "protein" in e]
            assert all(p["pairedMsa"] == "" and p["templates"] == [] for p in prots)
        assert len([e for e in pl_n624["sequences"] if "ligand" in e]) == 12
        assert len([e for e in pl_bare["sequences"] if "ligand" in e]) == 0
        assert len([e for e in pl_n523["sequences"] if "ligand" in e]) == 12
        assert len([e for e in pl_dual["sequences"] if "ligand" in e]) == 24
        assert pl_n624["bondedAtomPairs"][0][0] == ["A", fp.FULL994_N624_POS, "ND2"]
        assert pl_n523["bondedAtomPairs"][0][0] == ["A", fp.FULL994_N523_POS, "ND2"]

        cand_checks.append(
            {
                "cand_id": c["cand_id"],
                "source_slot": c["source_slot"],
                "source_step": c["source_step"],
                "binder_len": len(seq),
                "hygiene_000": c["hygiene_000"],
                "train_J": c["train_J"],
                "train_min2": c["train_min2"],
                "train_ipsae_g_d4": c["train_ipsae_g_d4"],
                "train_fb": c["train_fb"],
                "train_apo_sol_loss": c["train_apo_sol_loss"],
                "polish_needed": bool(float(c["train_apo_sol_loss"]) > 0.20),
                "homodimer_tokens": hd_tok,
                "full994_dual_tokens": 994 + len(seq) + 292,
            }
        )

    # 3) Verify TmolRelaxer hook instantiation (CPU, no GPU subprocess launched)
    tmol_hook_ok = callable(getattr(TmolRelaxer, "relax", None))
    assert tmol_hook_ok

    # 4) Verify GO gate evaluator on synthetic passing & failing records
    synth_pass = evaluate_phase3_go_gate(
        {
            "n_unseen_seeds": 5,
            "s4_g_ip_mean": 0.65,
            "s4_ipsae_gly_d4_mean": 0.42,
            "s4_ipsae_gly_d4_min": 0.35,
            "s4_top2_fbur_mean": 0.62,
            "s4_ch_pi_mean": 1.6,
            "s4_bare_mean": 0.14,
            "s4_apo_plddt_min_100": 90.2,
            "s4_apo_ca_rmsd_max": 0.95,
            "homodimer_ipsae_max": 0.12,
            "homodimer_iptm_max": 0.11,
            "tmol_clash22_max": 0,
            "tmol_ok_cnt": 5,
            "tmol_strict_stereo_ok_cnt": 5,
            "f994_n624_g_ip_mean": 0.58,
            "f994_n624_c45_mean": 34.0,
            "f994_n624_clash22_max": 0,
            "f994_bare_ov_mean": 0.15,
        }
    )
    assert synth_pass["go_pass"] is True and synth_pass["n_pass"] == 16

    return {
        "status": "PHASE3_FINAL_VAL_DRY_CHECK_PASS",
        "phase3_root": str(phase3_root),
        "n_candidates": len(cand_checks),
        "max_candidates": max_candidates,
        "full_bare_domain_atoms": int(len(smap.domain_heavy_xyz)),
        "full994_len": len(fb_seq),
        "full994_msa_checked_on_host": msa_on_host,
        "tmol_hook_ok": tmol_hook_ok,
        "go_gate_checks": synth_pass["n_total"],
        "t4_control": t4_ctrl,
        "candidates": cand_checks,
    }


def run_final_validation(args: argparse.Namespace) -> dict[str, Any]:
    """Execute full Phase 3 final validation suite on GPU."""
    t0_all = time.time()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.candidates_json is not None:
        cands, t4_ctrl = load_explicit_candidates(
            args.candidates_json,
            max_candidates=args.max_candidates,
        )
    else:
        cands, t4_ctrl = harvest_candidates(
            args.phase3_root,
            rescued_t1_json=args.rescued_t1_json,
            max_candidates=args.max_candidates,
        )
    if not cands:
        raise RuntimeError(f"No valid clean candidates harvested from {args.candidates_json or args.phase3_root}")

    if args.no_polish or args.candidates_json is not None:
        polish_events: list[dict[str, Any]] = []
    else:
        cands, polish_events = maybe_append_surface_polish(
            cands,
            max_candidates=args.max_candidates,
            sol_loss_threshold=0.20,
            mpnn_dir=args.mpnn_dir,
            mpnn_ckpt=args.mpnn_ckpt,
            mpnn_python=args.mpnn_python,
            tmp_dir=args.run_dir / "mpnn_polish_tmp",
        )
    print(
        f"=== HARVESTED {len(cands)} CANDIDATES (polish_events={len(polish_events)}) ===",
        [c["cand_id"] for c in cands],
        flush=True,
    )

    cfg = _build_calibrated_cfg(args.config)
    state_specs = build_states_from_config(cfg)
    smap = structure.load_full_bare_steric_map(
        args.full_bare_cif,
        s4_range=cfg["full_bare_s4_range"],
        exclude_ranges=cfg["full_bare_exclude_ranges"],
    )

    # ==================== SUB-PHASE 1: Sushi4 5-seed + Apo 2x Homodimer 2-seed ====================
    print("=== SUB-PHASE 1 (buckets=[256, 384]): 5-seed Sushi4/bare/apo + 2-seed Apo 2x Homodimer ===", flush=True)
    runner_p1 = predictor.AF3HotRunner(
        model_dir=cfg["model_dir"],
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        buckets=(256, 384),
        flash_attention="triton",
    )
    pred_p1 = predictor.AF3Predictor(state_specs, cfg, runner=runner_p1)
    s4_rows: list[dict[str, Any]] = []
    hd_rows: list[dict[str, Any]] = []
    glyco_cifs_to_relax: list[tuple[str, int, Path]] = []
    hd_cache = args.run_dir / "part1_homodimer"

    try:
        for ch in cands:
            cid = ch["cand_id"]
            seq = ch["sequence"]
            seqs = {"B": seq}
            for sd in UNSEEN_SEEDS:
                t0 = time.time()
                wdir = args.run_dir / "part1_sushi4" / cid / f"s{sd}"
                preds = pred_p1.predict_all(seqs, seed=sd, work_dir=wdir, tag=f"{cid}_s{sd}")
                ev = scoring.evaluate_multistate(
                    state_specs,
                    preds,
                    None,
                    None,
                    cfg,
                    full_bare_steric_map=smap,
                    protomer_seqs=seqs,
                )
                g_cif = Path(preds["glyco"].cif_path)
                glyco_cifs_to_relax.append((cid, sd, g_cif))
                g_ctx = ev["states"]["glyco"]
                row_s = {
                    "cand_id": cid,
                    "seed": sd,
                    "g_ip_sub": round(float(ev["glycan_iptm"]), 4),
                    "ipsae_gly_d4": round(float(ev["ipsae_glycan_min"]), 4),
                    "iptm_glyco": round(float(ev["iptm_glyco"]), 4),
                    "bare_iptm": round(float(ev["iptm_bare"]), 4),
                    "apo_plddt": round(float(ev["apo_plddt"] or 0.0), 4),
                    "apo_ptm": round(float(ev["apo_ptm"] or 0.0), 4),
                    "apo_ca_rmsd": round(float(ev["apo_vs_holo_ca_rmsd"] or 0.0), 3),
                    "apo_sol_loss": round(float(ev.get("apo_sol_loss") or 0.0), 4),
                    "top2_f_bur": round(float(ev["top2_contacted_f_bur_gly"]), 4),
                    "sub_f_bur": round(float(ev["f_bur_subepitope"]), 4),
                    "top2_sugars": list(g_ctx.get("top2_buried_sugars", [])),
                    "fb": int(ev["full_bare_clash_atoms"]),
                    "clash22": int(ev["binder_sugar_clash_22a"]),
                    "clash185": int(ev["binder_sugar_clash_185a"]),
                    "min_bs_dist": round(float(ev["min_binder_sugar_dist"]), 3),
                    "raw_stereo_ok": int(ev["glyco_stereo_ok"]),
                    "periph_flips": int(ev["peripheral_anomer_flips"]),
                    "stereo_hard_fail": int(bool(ev["stereo_hard_fail"])),
                    "hbonds": int(ev["hbonds_glycan"]),
                    "ch_pi": int(ev["ch_pi_contacts"]),
                    "ss_frac": round(float(ev["ss_frac"]), 4),
                    "J_cal": round(float(ev["J"]), 4),
                    "glyco_cif": str(g_cif),
                    "wall_s": round(time.time() - t0, 1),
                }
                s4_rows.append(row_s)
                print(
                    f"[S4 {cid} s={sd}] ({row_s['wall_s']}s) g_ip={row_s['g_ip_sub']:.3f} "
                    f"ipsae_g(d4)={row_s['ipsae_gly_d4']:.3f} bare={row_s['bare_iptm']:.3f} "
                    f"apo={row_s['apo_plddt']:.3f}/{row_s['apo_ca_rmsd']:.2f}A top2={row_s['top2_f_bur']:.3f} "
                    f"ch_pi={row_s['ch_pi']} fb={row_s['fb']} c22={row_s['clash22']} J={row_s['J_cal']:.3f}",
                    flush=True,
                )

            # 2-seed apo 2x homodimer domain-swap check
            for sd in HOMODIMER_SEEDS:
                t0 = time.time()
                jn = f"{cid}_apo_homodimer_s{sd}".lower()
                pl = build_apo_homodimer_af3_json(jn, seq, seed=sd)
                cp, sm, conf = rec._run_or_load_af3(runner_p1, hd_cache / cid, jn, pl)
                hres = score_apo_homodimer(cp, sm, conf)
                hrow = {
                    "cand_id": cid,
                    "seed": sd,
                    **hres,
                    "cif": str(cp),
                    "wall_s": round(time.time() - t0, 1),
                }
                hd_rows.append(hrow)
                print(
                    f"[HOMODIMER {cid} s={sd}] ({hrow['wall_s']}s) ipSAE={hrow['homodimer_ipSAE']:.4f} "
                    f"ipTM={hrow['homodimer_ipTM']:.4f} pass={hrow['homodimer_pass']}",
                    flush=True,
                )
    finally:
        m1a._release_af3_runner(runner_p1)
        del pred_p1, runner_p1
        gc.collect()

    # ==================== SUB-PHASE 1.5: tmol 0.2.0 beta2016_cart FastRelax ====================
    print(f"=== SUB-PHASE 1.5: tmol 0.2.0 beta2016_cart FastRelax on {len(glyco_cifs_to_relax)} poses ===", flush=True)
    relaxer = TmolRelaxer(
        python=args.tmol_python,
        device="cuda:0",
        repeats=1,
        scope="all",
        cartesian=True,
        on_fail="skip",
        timeout_s=300.0,
    )
    relax_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    try:
        for cid, sd, g_cif in glyco_cifs_to_relax:
            out_rel = g_cif.with_name(g_cif.stem + "_tmol_relaxed.cif")
            meta = relaxer.relax(g_cif, out_rel)
            if meta.get("ok") and out_rel.exists():
                rcx = structure.load_structure(out_rel)
                ev_str = structure.evaluate_glyco_stereo(
                    rcx, anchor_res_1based=51, expected_n_sugars=12, raw_af3_mode=False
                )
                rel_info = {
                    "tmol_ok": 1,
                    "tmol_E_before": meta.get("E_before"),
                    "tmol_E_after": meta.get("E_after"),
                    "tmol_ca_rmsd": meta.get("ca_rmsd"),
                    "tmol_sec": meta.get("relax_sec"),
                    "post_relax_strict_stereo_ok": int(ev_str["glyco_stereo_ok"]),
                    "post_relax_core_contacted_stereo_ok": int(
                        ev_str.get("core_contacted_stereo_ok", ev_str["glyco_stereo_ok"])
                    ),
                    "post_relax_noncontact_periph_flips": int(ev_str.get("noncontact_periph_anomer_flips", 0)),
                    "post_relax_nd2_c1": round(float(ev_str["nd2_c1_dist"]), 3) if not np.isnan(ev_str["nd2_c1_dist"]) else None,
                    "post_relax_clash22": int(ev_str["binder_sugar_clash_22a"]),
                    "post_relax_clash185": int(ev_str["binder_sugar_clash_185a"]),
                    "post_relax_min_bs_dist": round(float(ev_str["min_binder_sugar_dist"]), 3),
                    "post_relax_periph_flips": int(ev_str["peripheral_anomer_flips"]),
                    "post_relax_hard_fail": int(bool(ev_str["stereo_hard_fail"])),
                }
            else:
                rel_info = {
                    "tmol_ok": 0,
                    "post_relax_strict_stereo_ok": 0,
                    "post_relax_core_contacted_stereo_ok": 0,
                    "post_relax_noncontact_periph_flips": 0,
                    "post_relax_clash22": 999,
                    "tmol_error": str(meta.get("error") or "unknown"),
                }
            relax_by_key[(cid, sd)] = rel_info
            print(f"[TMOL {cid} s={sd}] {rel_info}", flush=True)
    finally:
        relaxer.close()
        gc.collect()

    for r in s4_rows:
        r.update(relax_by_key.get((r["cand_id"], int(r["seed"])), {}))

    # ==================== SUB-PHASE 2: Intact full994 (buckets=(1280, 1536)) ====================
    print("=== SUB-PHASE 2 (buckets=[1280, 1536]): Intact full994 (n624 x3, bare x2, n523_only x1, dual x1) ===", flush=True)
    full_bare_atoms = cc.parse_struct_heavy_atoms(args.full_bare_cif)
    fb_seq, fb_msa, _ = _load_full994_seq_and_msa(args.full_bare_json, args.full_bare_cif, allow_cif_fallback=False)

    runner_p2 = predictor.AF3HotRunner(
        model_dir=cfg["model_dir"],
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        buckets=(1280, 1536),
        flash_attention="triton",
    )
    full994_rows: list[dict[str, Any]] = []
    cache_p2 = args.run_dir / "part2_full994"
    try:
        for ch in cands:
            cid = ch["cand_id"]
            seq = ch["sequence"]
            b_msa = (f">B\n{seq}\n", "", [])
            rng_m = (1, len(seq))

            # 1) full994_n624 (3 seeds: 101, 102, 103)
            for sd in FULL994_N624_SEEDS:
                t0 = time.time()
                jn = f"{cid}_full994_n624_s{sd}".lower()
                pl = b1.build_batch1_af3_json(
                    name=jn, target_seq=fb_seq, target_msa_fields=fb_msa,
                    binder_seq=seq, binder_msa_fields=b_msa,
                    glycan_anchors_1based=(fp.FULL994_N624_POS,), seed=sd,
                )
                cp, sm, _ = rec._run_or_load_af3(runner_p2, cache_p2 / "n624", jn, pl)
                ip = b1.extract_decomposed_fusion_iptms(sm, glycan_mode="n624")
                geo = fp.score_full994_holo_geometry(cp, full_bare_atoms, m1_range=rng_m, m2_range=rng_m, glycan_mode="n624")
                row = {
                    "cand_id": cid, "mode": "full994_n624", "seed": sd,
                    "overall_iptm": float(ip["overall_ipTM"]), "prot_iptm": float(ip["prot_ipTM"]),
                    "n624_glycan_iptm": float(ip["m1_glyco_ipTM"]), "n523_glycan_iptm": 0.0,
                    "m1_n624_c45": int(geo["m1_n624_gly_c45"]), "m1_n523_c45": 0,
                    "m1_prot_c45": int(geo["m1_prot_c45"]), "ctld_c45": int(geo["m1_ctld_c45"]),
                    "clash_22A": int(geo["full994_clash_22A"]), "ctld_hinge_rmsd": float(geo["ctld_hinge_rmsd"]),
                    "cif": str(cp), "wall_s": round(time.time() - t0, 1),
                }
                full994_rows.append(row)
                print(
                    f"[F994 {cid} n624 s={sd}] ({row['wall_s']}s) ov={row['overall_iptm']:.3f} "
                    f"g_ip={row['n624_glycan_iptm']:.3f} n624_c45={row['m1_n624_c45']} "
                    f"prot_c45={row['m1_prot_c45']} ctld={row['ctld_c45']} c22={row['clash_22A']}",
                    flush=True,
                )

            # 2) full994_bare (2 seeds: 101, 102)
            for sd in FULL994_BARE_SEEDS:
                t0 = time.time()
                jn = f"{cid}_full994_bare_s{sd}".lower()
                pl = b1.build_batch1_af3_json(
                    name=jn, target_seq=fb_seq, target_msa_fields=fb_msa,
                    binder_seq=seq, binder_msa_fields=b_msa,
                    glycan_anchors_1based=(), seed=sd,
                )
                cp, sm, _ = rec._run_or_load_af3(runner_p2, cache_p2 / "bare", jn, pl)
                ip = b1.extract_decomposed_fusion_iptms(sm, glycan_mode="bare")
                geo = fp.score_full994_holo_geometry(cp, full_bare_atoms, m1_range=rng_m, m2_range=rng_m, glycan_mode="bare")
                row = {
                    "cand_id": cid, "mode": "full994_bare", "seed": sd,
                    "overall_iptm": float(ip["overall_ipTM"]), "prot_iptm": float(ip["prot_ipTM"]),
                    "n624_glycan_iptm": 0.0, "n523_glycan_iptm": 0.0,
                    "m1_n624_c45": 0, "m1_n523_c45": 0,
                    "m1_prot_c45": int(geo["m1_prot_c45"]), "ctld_c45": int(geo["m1_ctld_c45"]),
                    "clash_22A": int(geo["full994_clash_22A"]), "ctld_hinge_rmsd": float(geo["ctld_hinge_rmsd"]),
                    "cif": str(cp), "wall_s": round(time.time() - t0, 1),
                }
                full994_rows.append(row)
                print(
                    f"[F994 {cid} bare s={sd}] ({row['wall_s']}s) bare_ov={row['overall_iptm']:.3f} "
                    f"prot_c45={row['m1_prot_c45']} ctld={row['ctld_c45']} c22={row['clash_22A']}",
                    flush=True,
                )

            # 3) full994_n523_only (1 seed: 101)
            t0 = time.time()
            jn = f"{cid}_full994_n523_only_s101".lower()
            pl = b1.build_batch1_af3_json(
                name=jn, target_seq=fb_seq, target_msa_fields=fb_msa,
                binder_seq=seq, binder_msa_fields=b_msa,
                glycan_anchors_1based=(fp.FULL994_N523_POS,), seed=101,
            )
            cp, sm, _ = rec._run_or_load_af3(runner_p2, cache_p2 / "n523_only", jn, pl)
            ip = b1.extract_decomposed_fusion_iptms(sm, glycan_mode="n624")
            geo523 = wp.score_full994_n523_only_geometry(cp, full_bare_atoms, m1_range=rng_m, m2_range=rng_m)
            geo_base = fp.score_full994_holo_geometry(cp, full_bare_atoms, m1_range=rng_m, m2_range=rng_m, glycan_mode="bare")
            row = {
                "cand_id": cid, "mode": "full994_n523_only", "seed": 101,
                "overall_iptm": float(ip["overall_ipTM"]), "prot_iptm": float(ip["prot_ipTM"]),
                "n624_glycan_iptm": 0.0, "n523_glycan_iptm": float(ip["m1_glyco_ipTM"]),
                "m1_n624_c45": 0, "m1_n523_c45": int(geo523["n523_only_m1_n523"]),
                "m1_prot_c45": int(geo_base["m1_prot_c45"]), "ctld_c45": int(geo523["n523_only_m2_ctld"]),
                "clash_22A": int(geo_base["full994_clash_22A"]), "ctld_hinge_rmsd": float(geo_base["ctld_hinge_rmsd"]),
                "cif": str(cp), "wall_s": round(time.time() - t0, 1),
            }
            full994_rows.append(row)
            print(
                f"[F994 {cid} n523_only s=101] ({row['wall_s']}s) n523_g={row['n523_glycan_iptm']:.3f} "
                f"n523_c45={row['m1_n523_c45']} ctld={row['ctld_c45']} c22={row['clash_22A']}",
                flush=True,
            )

            # 4) full994_dual (1 seed: 101)
            t0 = time.time()
            jn = f"{cid}_full994_dual_s101".lower()
            pl = b1.build_batch1_af3_json(
                name=jn, target_seq=fb_seq, target_msa_fields=fb_msa,
                binder_seq=seq, binder_msa_fields=b_msa,
                glycan_anchors_1based=(fp.FULL994_N523_POS, fp.FULL994_N624_POS), seed=101,
            )
            cp, sm, _ = rec._run_or_load_af3(runner_p2, cache_p2 / "dual", jn, pl)
            ipd = fp.extract_dual_n523_n624_iptms(sm)
            geod = fp.score_full994_holo_geometry(cp, full_bare_atoms, m1_range=rng_m, m2_range=rng_m, glycan_mode="dual")
            row = {
                "cand_id": cid, "mode": "full994_dual", "seed": 101,
                "overall_iptm": float(ipd["dual_overall_ipTM"]), "prot_iptm": float(ipd["dual_prot_ipTM"]),
                "n624_glycan_iptm": float(ipd["dual_m1_n624_ipTM"]), "n523_glycan_iptm": float(ipd["dual_m1_n523_ipTM"]),
                "m1_n624_c45": int(geod["m1_n624_gly_c45"]), "m1_n523_c45": int(geod["m1_n523_gly_c45"]),
                "m1_prot_c45": int(geod["m1_prot_c45"]), "ctld_c45": int(geod["m1_ctld_c45"]),
                "clash_22A": int(geod["full994_clash_22A"]), "ctld_hinge_rmsd": float(geod["ctld_hinge_rmsd"]),
                "cif": str(cp), "wall_s": round(time.time() - t0, 1),
            }
            full994_rows.append(row)
            print(
                f"[F994 {cid} dual s=101] ({row['wall_s']}s) n624_g={row['n624_glycan_iptm']:.3f} "
                f"n523_g={row['n523_glycan_iptm']:.3f} n624_c45={row['m1_n624_c45']} n523_c45={row['m1_n523_c45']} "
                f"ctld={row['ctld_c45']} c22={row['clash_22A']}",
                flush=True,
            )
    finally:
        m1a._release_af3_runner(runner_p2)
        del runner_p2
        gc.collect()

    # ==================== AGGREGATE, EVALUATE GO GATE & WRITE OUTPUTS ====================
    agg_list: list[dict[str, Any]] = []
    for ch in cands:
        cid = ch["cand_id"]
        sub = [r for r in s4_rows if r["cand_id"] == cid]
        hsub = [r for r in hd_rows if r["cand_id"] == cid]
        f_n624 = [r for r in full994_rows if r["cand_id"] == cid and r["mode"] == "full994_n624"]
        f_bare = [r for r in full994_rows if r["cand_id"] == cid and r["mode"] == "full994_bare"]
        f_n523 = [r for r in full994_rows if r["cand_id"] == cid and r["mode"] == "full994_n523_only"]
        f_dual = [r for r in full994_rows if r["cand_id"] == cid and r["mode"] == "full994_dual"]

        f994_n624_g_ip_mean = round(float(np.mean([r["n624_glycan_iptm"] for r in f_n624])), 4)
        f994_bare_ov_mean = round(float(np.mean([r["overall_iptm"] for r in f_bare])), 4)
        apo_min = float(np.min([r["apo_plddt"] for r in sub]))
        apo_min_100 = round(apo_min * 100.0 if apo_min <= 1.0 else apo_min, 2)

        agg: dict[str, Any] = {
            "cand_id": cid,
            "source_slot": ch["source_slot"],
            "source_step": ch["source_step"],
            "mutations": ch["mutations"],
            "is_polished": bool(ch.get("is_polished", False)),
            "binder_len": len(ch["sequence"]),
            "hygiene_000": ch["hygiene_000"],
            "n_unseen_seeds": len(sub),
            "s4_g_ip_mean": round(float(np.mean([r["g_ip_sub"] for r in sub])), 4),
            "s4_g_ip_min": round(float(np.min([r["g_ip_sub"] for r in sub])), 4),
            "s4_ipsae_gly_d4_mean": round(float(np.mean([r["ipsae_gly_d4"] for r in sub])), 4),
            "s4_ipsae_gly_d4_min": round(float(np.min([r["ipsae_gly_d4"] for r in sub])), 4),
            "s4_top2_fbur_mean": round(float(np.mean([r["top2_f_bur"] for r in sub])), 4),
            "s4_ch_pi_mean": round(float(np.mean([r["ch_pi"] for r in sub])), 2),
            "s4_ch_pi_max": int(max(r["ch_pi"] for r in sub)),
            "s4_bare_mean": round(float(np.mean([r["bare_iptm"] for r in sub])), 4),
            "s4_apo_plddt_min": round(apo_min, 4),
            "s4_apo_plddt_min_100": apo_min_100,
            "s4_apo_ca_rmsd_max": round(float(np.max([r["apo_ca_rmsd"] for r in sub])), 3),
            "s4_apo_sol_loss_mean": round(float(np.mean([r["apo_sol_loss"] for r in sub])), 4),
            "s4_fb0_rate": f"{sum(1 for r in sub if r['fb'] == 0)}/{len(sub)}",
            "s4_fb_max": int(max(r["fb"] for r in sub)),
            "homodimer_ipsae_max": round(float(np.max([r["homodimer_ipSAE"] for r in hsub])), 4),
            "homodimer_iptm_max": round(float(np.max([r["homodimer_ipTM"] for r in hsub])), 4),
            "tmol_ok_cnt": int(sum(int(r.get("tmol_ok", 0)) for r in sub)),
            "tmol_strict_stereo_ok_cnt": int(sum(int(r.get("post_relax_strict_stereo_ok", 0)) for r in sub)),
            "tmol_core_contacted_stereo_ok_cnt": int(
                sum(int(r.get("post_relax_core_contacted_stereo_ok", r.get("post_relax_strict_stereo_ok", 0))) for r in sub)
            ),
            "tmol_clash22_max": int(max(int(r.get("post_relax_clash22", 999)) for r in sub)),
            "f994_n624_g_ip_mean": f994_n624_g_ip_mean,
            "f994_n624_g_ip_min": round(float(np.min([r["n624_glycan_iptm"] for r in f_n624])), 4),
            "f994_n624_c45_mean": round(float(np.mean([r["m1_n624_c45"] for r in f_n624])), 1),
            "f994_n624_prot_c45_mean": round(float(np.mean([r["m1_prot_c45"] for r in f_n624])), 1),
            "f994_n624_ctld_max": int(max(r["ctld_c45"] for r in f_n624)),
            "f994_n624_clash22_max": int(max(r["clash_22A"] for r in f_n624)),
            "f994_bare_ov_mean": f994_bare_ov_mean,
            "delta_n624_minus_bare": round(f994_n624_g_ip_mean - f994_bare_ov_mean, 4),
            "f994_n523_only_g_ip": float(f_n523[0]["n523_glycan_iptm"]),
            "f994_n523_only_c45": int(f_n523[0]["m1_n523_c45"]),
            "f994_dual_n624_g_ip": float(f_dual[0]["n624_glycan_iptm"]),
            "f994_dual_n523_g_ip": float(f_dual[0]["n523_glycan_iptm"]),
            "f994_dual_n624_c45": int(f_dual[0]["m1_n624_c45"]),
            "f994_dual_n523_c45": int(f_dual[0]["m1_n523_c45"]),
            "f994_dual_prot_c45": int(f_dual[0]["m1_prot_c45"]),
            "f994_dual_ctld_c45": int(f_dual[0]["ctld_c45"]),
            "f994_dual_clash22": int(f_dual[0]["clash_22A"]),
            "sequence": ch["sequence"],
        }
        agg["go_gate"] = evaluate_phase3_go_gate(agg)
        agg_list.append(agg)

    completed_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    summary = {
        "completed_utc": completed_utc,
        "elapsed_s": round(time.time() - t0_all, 1),
        "phase3_root": str(args.phase3_root),
        "go_thresholds": GO_THRESHOLDS,
        "t4_control": t4_ctrl,
        "polish_events": polish_events,
        "n_go_pass": sum(1 for a in agg_list if a["go_gate"]["go_pass"]),
        "candidates_summary": agg_list,
        "sushi4_unseen5_rows": s4_rows,
        "homodimer_rows": hd_rows,
        "full994_rows": full994_rows,
    }

    dest_dirs = [args.run_dir]
    if args.out_dir is not None and args.out_dir.resolve() != args.run_dir.resolve():
        dest_dirs.append(args.out_dir)

    tsv_cols = [
        "cand_id", "verdict", "go_checks", "source_slot", "binder_len", "hygiene_000",
        "s4_g_ip_mean", "s4_ipsae_gly_d4_mean", "s4_ipsae_gly_d4_min", "s4_top2_fbur_mean",
        "s4_ch_pi_mean", "s4_bare_mean", "s4_apo_plddt_min_100", "s4_apo_ca_rmsd_max",
        "homodimer_ipsae_max", "homodimer_iptm_max", "tmol_strict_stereo", "tmol_core_contacted_stereo", "tmol_clash22_max",
        "f994_n624_g_ip_mean", "f994_n624_c45_mean", "f994_n624_prot_c45_mean", "f994_n624_ctld_max",
        "f994_n624_clash22_max", "f994_bare_ov_mean", "delta_n624_minus_bare",
        "f994_n523_only_c45", "f994_dual_n624_c45", "f994_dual_n523_c45", "f994_dual_ctld_c45",
        "failed_checks", "sequence",
    ]
    for dest_dir in dest_dirs:
        dest_dir.mkdir(parents=True, exist_ok=True)
        (dest_dir / "wave11_phase3_final_val.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        tsv_p = dest_dir / "wave11_phase3_final_val.tsv"
        with tsv_p.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=tsv_cols, delimiter="\t")
            w.writeheader()
            for ag in agg_list:
                gg = ag["go_gate"]
                w.writerow(
                    {
                        "cand_id": ag["cand_id"],
                        "verdict": gg["verdict"],
                        "go_checks": f"{gg['n_pass']}/{gg['n_total']}",
                        "source_slot": ag["source_slot"],
                        "binder_len": ag["binder_len"],
                        "hygiene_000": ag["hygiene_000"],
                        "s4_g_ip_mean": ag["s4_g_ip_mean"],
                        "s4_ipsae_gly_d4_mean": ag["s4_ipsae_gly_d4_mean"],
                        "s4_ipsae_gly_d4_min": ag["s4_ipsae_gly_d4_min"],
                        "s4_top2_fbur_mean": ag["s4_top2_fbur_mean"],
                        "s4_ch_pi_mean": ag["s4_ch_pi_mean"],
                        "s4_bare_mean": ag["s4_bare_mean"],
                        "s4_apo_plddt_min_100": ag["s4_apo_plddt_min_100"],
                        "s4_apo_ca_rmsd_max": ag["s4_apo_ca_rmsd_max"],
                        "homodimer_ipsae_max": ag["homodimer_ipsae_max"],
                        "homodimer_iptm_max": ag["homodimer_iptm_max"],
                        "tmol_strict_stereo": f"{ag['tmol_strict_stereo_ok_cnt']}/{ag['n_unseen_seeds']}",
                        "tmol_core_contacted_stereo": f"{ag['tmol_core_contacted_stereo_ok_cnt']}/{ag['n_unseen_seeds']}",
                        "tmol_clash22_max": ag["tmol_clash22_max"],
                        "f994_n624_g_ip_mean": ag["f994_n624_g_ip_mean"],
                        "f994_n624_c45_mean": ag["f994_n624_c45_mean"],
                        "f994_n624_prot_c45_mean": ag["f994_n624_prot_c45_mean"],
                        "f994_n624_ctld_max": ag["f994_n624_ctld_max"],
                        "f994_n624_clash22_max": ag["f994_n624_clash22_max"],
                        "f994_bare_ov_mean": ag["f994_bare_ov_mean"],
                        "delta_n624_minus_bare": ag["delta_n624_minus_bare"],
                        "f994_n523_only_c45": ag["f994_n523_only_c45"],
                        "f994_dual_n624_c45": ag["f994_dual_n624_c45"],
                        "f994_dual_n523_c45": ag["f994_dual_n523_c45"],
                        "f994_dual_ctld_c45": ag["f994_dual_ctld_c45"],
                        "failed_checks": ",".join(gg["failed_checks"]),
                        "sequence": ag["sequence"],
                    }
                )
    (args.run_dir / ".done_wave11_phase3_final_val").write_text(completed_utc + "\n", encoding="utf-8")
    print(
        "PHASE3_FINAL_VAL_DONE",
        json.dumps(
            {
                "elapsed_s": summary["elapsed_s"],
                "n_go_pass": summary["n_go_pass"],
                "verdicts": {a["cand_id"]: f"{a['go_gate']['verdict']} ({a['go_gate']['n_pass']}/{a['go_gate']['n_total']})" for a in agg_list},
            },
            indent=2,
        ),
        flush=True,
    )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 11 Phase 3 Final Validation Suite (Sushi4 x5 + Homodimer x2 + tmol + full994).")
    ap.add_argument("--dry-check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--phase3-root", type=Path, default=DEFAULT_PHASE3_ROOT)
    ap.add_argument("--candidates-json", type=Path, default=None)
    ap.add_argument("--no-polish", action="store_true")
    ap.add_argument("--rescued-t1-json", type=Path, default=DEFAULT_RESCUED_T1_JSON)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--max-candidates", type=int, default=4)
    ap.add_argument("--full-bare-cif", type=Path, default=Path(b1.DEFAULT_FULL_BARE_CIF))
    ap.add_argument("--full-bare-json", type=Path, default=Path(b1.DEFAULT_FULL_BARE_JSON))
    ap.add_argument("--jax-cache-dir", type=str, default=str(b1.DEFAULT_JAX_CACHE))
    ap.add_argument("--tmol-python", type=str, default=DEFAULT_TMOL_PYTHON)
    ap.add_argument("--mpnn-dir", type=Path, default=DEFAULT_MPNN_DIR)
    ap.add_argument("--mpnn-ckpt", type=Path, default=DEFAULT_SOL_MPNN_CKPT)
    ap.add_argument("--mpnn-python", type=str, default=DEFAULT_MPNN_PYTHON)
    args = ap.parse_args()

    if not args.dry_check and not args.run:
        ap.error("Specify --dry-check or --run")

    if args.dry_check:
        rep = run_dry_check(
            phase3_root=args.phase3_root,
            rescued_t1_json=args.rescued_t1_json,
            config_path=args.config,
            full_bare_cif=args.full_bare_cif,
            full_bare_json=args.full_bare_json,
            max_candidates=args.max_candidates,
            candidates_json=args.candidates_json,
        )
        print(json.dumps(rep, indent=2))
        return 0

    run_final_validation(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
