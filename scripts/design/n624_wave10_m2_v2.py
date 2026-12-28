#!/usr/bin/env python3
"""Wave 10 Track A-v2 M2 Recovery Pipeline (`Sushi4` Anchor — CTLD-Resistant & 12-Sugar-Aware).

Implements `glyco_binders/docs/WAVE10_M2_RECOVERY_V2_SPEC.md` + inert empty-shell A/B test:
  - `stage_v2b_gen_mpnn`: Cavity-1 + all-12-sugar `A3G3F` (`<= 384` tokens, `62-82 aa`) RFD4 A/B split:
    `12` BBs `real_seq` (seed `3101`) + `12` BBs `inert_ser` (seed `3102`) = `24` BBs total,
    evaluated against TRUE `full_bare_model.cif` + TRUE 12-sugar `arm2_a3g3f_model.cif`,
    `sushi4_bsa >= 1100` gate + multi-chain SolubleMPNN (`<= 6` BBs, top `2` unique `0/0/0`, `ala <= 0.25`).
  - `stage_v2b_triage`: Quick single-seed `arm2_n624_a3g3f` Hot-JAX AF3 triage on top `<= 6` sequences
    (`1` per BB). Selects Seed #2 (`m2_sushi4_c45 >= 15`, `full_bare_clash_3A <= 5`, highest
    `arm2_binder_vs_target_iptm`; fallback `a2_m2_65_95_008_sol1` from `$PREV_RUN/a2/m2_a2_summary.tsv`).
  - `stage_v2a_hall_val`: Direct `arm2_n624_a3g3f` (`weight=+1.0`) + lazy `homodimer` (`weight=-0.35`,
    `lazy_bare_interval=4`, `losses="iptm"`) Hot-JAX `af3_hall` on `2` distinct backbones
    (`a1v2_s01_035_sol2` seed `31`, `a2v2_cav1_seed2` seed `32`), `2 x 25` steps + Step-25 continuation
    to `45` steps / circuit-breaker stop + orthogonal AF3 (`Sushi4`, `arm2_n624_a3g3f` [3-seed on passers],
    `apo`, `homodimer`, `full_bare` clash, `sushi4_bsa`, globularity) + both matched scrambled controls
    (`a1v2_s01_035_r5_ctl`, `a2v2_cav1_r5_ctl`, `is_ctl=1`, `0/0/0`).
  - `stage_v2_reglyco_and_finalize`: Offline CPU `ReGlyco` (`A:624`, `A:523`), Spec §5 hard pass gates,
    and `m2_v2_summary.tsv` + `m2_v2_promoted.tsv`.
  - `stage_report`: Aggregate timings, A/B stats, Step-25 decision, summary tables, and Argon audits.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
import subprocess
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

DESIGN_DIR = Path(__file__).resolve().parent
HALL_DIR = DESIGN_DIR.parent / "hallucination"
COLAB_DIR = DESIGN_DIR.parent / "colab"
REPO_ROOT = DESIGN_DIR.parent.parent
for _p in (str(DESIGN_DIR), str(HALL_DIR), str(COLAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_common as cc  # noqa: E402
import colab_m2_worker as m2_worker  # noqa: E402
import n624_glyco_bench as gb  # noqa: E402
import n624_wave10_colab_scorer as cs  # noqa: E402
import n624_wave10_dryrun as w10  # noqa: E402
import n624_wave10_recovery_dryrun as rec  # noqa: E402
import prep_m2_sushi345_crop as prep_m2  # noqa: E402
from af3_hall import config as hall_cfg  # noqa: E402
from af3_hall import mcmc as hall_mcmc  # noqa: E402
from af3_hall import predictor as hall_pred  # noqa: E402
from af3_hall import scoring as hall_score  # noqa: E402

LOG = logging.getLogger("n624_wave10_m2_v2")

# ---------------- Default Server Paths & Spec Constants ----------------
DEFAULT_RUN_DIR = "<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m2_v2"
DEFAULT_PREV_RUN_DIR = rec.DEFAULT_RUN_DIR
DEFAULT_FULL_BARE_CIF = rec.DEFAULT_FULL_BARE_CIF
DEFAULT_FULL_BARE_JSON = rec.DEFAULT_FULL_BARE_JSON
DEFAULT_ARM2_CIF = rec.DEFAULT_ARM2_CIF
DEFAULT_ARM2_MSA_JSON = rec.DEFAULT_ARM2_MSA_JSON
DEFAULT_JAX_CACHE = rec.DEFAULT_JAX_CACHE
DEFAULT_RFD4_DIR = rec.DEFAULT_RFD4_DIR
DEFAULT_RFD4_GEN = rec.DEFAULT_RFD4_GEN
DEFAULT_RFD4_DATA = rec.DEFAULT_RFD4_DATA
DEFAULT_MPNN_PY = rec.DEFAULT_MPNN_PY
DEFAULT_MPNN_DIR = rec.DEFAULT_MPNN_DIR
DEFAULT_SOL_MPNN_CKPT = rec.DEFAULT_SOL_MPNN_CKPT
DEFAULT_SC_MPNN_CKPT = rec.DEFAULT_SC_MPNN_CKPT
DEFAULT_REGLYCO_BIN = rec.DEFAULT_REGLYCO_BIN
DEFAULT_REGLYCO_GLYCANS = rec.DEFAULT_REGLYCO_GLYCANS
DEFAULT_REGLYCO_CACHE = rec.DEFAULT_REGLYCO_CACHE

ARM2_GLYCO_LOSSES = (
    "protein_iptm,ipsae_min,sushi4_contact_loss,arm2_ctld_pen,"
    "glycan_avoid,plddt,ctld_clash,rg,solubility"
)
ARM2_GLYCO_WEIGHTS = "2.2,1.2,1.2,1.5,0.6,0.4,0.3,0.3,0.4"
FALLBACK_SEED1_ID = "a1_s01_035_sol2"
FALLBACK_SEED1_BB = "s01_m2_s345_035"
FALLBACK_SEED1_SEQ = str(rec.A1_SEEDS[0]["sequence"])
FALLBACK_SEED2_ID = "a2_m2_65_95_008_sol1"
FALLBACK_SEED2_BB = "a2_m2_65_95_008"
# Clean 0/0/0 static fallback used only when neither triage nor prev_run TSV is available (e.g. offline dry-check)
FALLBACK_SEED2_STATIC_SEQ = (
    "SKEEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAEQ"
)

SHELL_AB_ARMS: tuple[dict[str, Any], ...] = (
    {
        "shell_mode": "real_seq",
        "inert_shell_aa": None,
        "crop_stem": "m2_sushi345_fullgly_cavity1_crop",
        "seed_offset": 0,
    },
    {
        "shell_mode": "inert_ser",
        "inert_shell_aa": "SER",
        "crop_stem": "m2_sushi345_fullgly_cavity1_inert_crop",
        "seed_offset": 1,
    },
)


def _as_float(val: Any, default: float = 0.0) -> float:
    return rec._as_float(val, default)


def _as_int(val: Any, default: int = 0) -> int:
    return rec._as_int(val, default)


# ---------------- Pure Helper Functions ----------------
def load_seed_from_summary_tsv(
    tsv_path: Path | None,
    design_id: str,
    *,
    fallback_seq: str | None = None,
    fallback_bb: str | None = None,
    fallback_wt_id: str | None = None,
) -> dict[str, Any]:
    """Load a `0/0/0` seed sequence by `design_id` from a prior summary TSV, with optional clean fallback."""
    target = str(design_id).strip().lower()
    if tsv_path is not None and Path(tsv_path).exists():
        for row in gb.read_tsv(Path(tsv_path)):
            if str(row.get("design_id") or "").strip().lower() == target:
                seq = str(row.get("sequence") or "").strip().upper()
                hyg = w10.count_seq_hygiene(seq)
                if hyg["hygiene_000_ok"] != 1:
                    raise ValueError(f"Seed {design_id} in {tsv_path} failed 0/0/0 hygiene: {hyg}")
                return {
                    "design_id": str(row["design_id"]).strip(),
                    "parent_backbone_id": str(row.get("parent_backbone_id") or fallback_bb or design_id).strip(),
                    "parent_wt_id": str(row.get("parent_wt_id") or row["design_id"]).strip(),
                    "sequence": seq,
                    "source": str(tsv_path),
                    "shell_mode": str(row.get("shell_mode") or ""),
                }
    if fallback_seq:
        seq = str(fallback_seq).strip().upper()
        hyg = w10.count_seq_hygiene(seq)
        if hyg["hygiene_000_ok"] != 1:
            raise ValueError(f"Fallback seed {design_id} failed 0/0/0 hygiene: {hyg}")
        return {
            "design_id": str(design_id).strip(),
            "parent_backbone_id": str(fallback_bb or design_id).strip(),
            "parent_wt_id": str(fallback_wt_id or design_id).strip(),
            "sequence": seq,
            "source": "static_fallback",
            "shell_mode": "",
        }
    raise FileNotFoundError(f"Seed {design_id!r} not found in {tsv_path} and no fallback provided")


def select_v2b_seed2(
    triage_rows: Sequence[Mapping[str, Any]],
    *,
    exclude_backbones: Sequence[str] = (FALLBACK_SEED1_BB,),
    fallback_summary_tsv: Path | None = None,
    fallback_design_id: str = FALLBACK_SEED2_ID,
    fallback_static_seq: str | None = FALLBACK_SEED2_STATIC_SEQ,
) -> dict[str, Any]:
    """Select Seed #2 from Step A-v2b triage (`m2_sushi4_c45 >= 15`, `full_bare_clash_3A <= 5`), else fallback."""
    excl = {str(b).strip().lower() for b in exclude_backbones if str(b).strip()}
    passing: list[Mapping[str, Any]] = []
    for r in triage_rows:
        seq = str(r.get("sequence") or "").strip().upper()
        bb = str(r.get("parent_backbone_id") or "").strip()
        if not seq or bb.lower() in excl:
            continue
        if w10.count_seq_hygiene(seq)["hygiene_000_ok"] != 1:
            continue
        if _as_int(r.get("m2_sushi4_c45")) >= 15 and _as_int(r.get("full_bare_clash_3A"), 999) <= 5:
            passing.append(r)

    if passing:
        passing.sort(
            key=lambda r: (
                -_as_float(r.get("arm2_binder_vs_target_iptm")),
                _as_int(r.get("full_bare_clash_3A"), 999),
                -_as_int(r.get("m2_sushi4_c45")),
                -_as_float(r.get("sushi4_bsa")),
                str(r.get("design_id") or ""),
            )
        )
        top = passing[0]
        return {
            "design_id": str(top["design_id"]).strip(),
            "parent_backbone_id": str(top.get("parent_backbone_id") or top["design_id"]).strip(),
            "parent_wt_id": str(top.get("design_id")).strip(),
            "sequence": str(top["sequence"]).strip().upper(),
            "source": "v2b_triage",
            "shell_mode": str(top.get("shell_mode") or ""),
            "triage_arm2_iptm": round(_as_float(top.get("arm2_binder_vs_target_iptm")), 4),
            "triage_m2_sushi4_c45": _as_int(top.get("m2_sushi4_c45")),
            "triage_full_bare_clash_3A": _as_int(top.get("full_bare_clash_3A")),
        }

    fb = load_seed_from_summary_tsv(
        fallback_summary_tsv,
        fallback_design_id,
        fallback_seq=fallback_static_seq,
        fallback_bb=FALLBACK_SEED2_BB,
        fallback_wt_id=fallback_design_id,
    )
    fb["source"] = "fallback_a2_tsv" if fb["source"] != "static_fallback" else "fallback_static"
    return fb


def build_v2a_af3_hall_config(
    *,
    design_id: str,
    binder_seq: str,
    arm2_seq: str,
    arm2_msa_json: Path,
    full_bare_cif: Path,
    out_dir: Path,
    jax_cache_dir: Path,
    mcmc_seed: int,
    steps: int = 25,
    tmp_root: str = "<DATA_ROOT>/tmp",
) -> dict[str, Any]:
    """Build exact Spec §4 2-state `af3_hall` config (`arm2_glyco` +1.0 + lazy `homodimer` -0.35)."""
    seq_clean = str(binder_seq).strip().upper()
    hyg = w10.count_seq_hygiene(seq_clean)
    if hyg["hygiene_000_ok"] != 1:
        raise ValueError(f"Seed {design_id} failed 0/0/0 hygiene: {hyg}")

    cfg = hall_cfg.load_config(None)
    cfg.update(
        {
            "name": design_id,
            "job": design_id,
            "out_dir": str(out_dir),
            "log_dir": str(out_dir),
            "tmp_root": str(tmp_root),
            "jax_cache_dir": str(jax_cache_dir),
            "protomers": {"B": {"sequence": seq_clean}},
            "binder_seq": seq_clean,
            "states": [
                {
                    "name": "arm2_glyco",
                    "weight": 1.0,
                    "lazy": False,
                    "losses": ARM2_GLYCO_LOSSES,
                    "loss_weights": ARM2_GLYCO_WEIGHTS,
                    "chains": [
                        {
                            "type": "protein",
                            "id": "A",
                            "mutable": False,
                            "sequence": arm2_seq.strip().upper(),
                            "msa_json": str(arm2_msa_json),
                        },
                        {"type": "protein", "id": "B", "mutable": True, "protomer": "B"},
                        {
                            "type": "glycan",
                            "anchor_chain": "A",
                            "anchor_res_1based": int(w10.ARM2_N624_POS),
                            "glycoform": "A3G3F",
                        },
                    ],
                },
                {
                    "name": "homodimer",
                    "weight": -0.35,
                    "lazy": True,
                    "losses": "iptm",
                    "loss_weights": "1.0",
                    "chains": [
                        {"type": "protein", "id": "A", "mutable": True, "protomer": "B"},
                        {"type": "protein", "id": "B", "mutable": True, "protomer": "B"},
                    ],
                },
            ],
            "losses": "iptm",
            "loss_weights": "1.0",
            "lazy_bare_interval": 4,
            "sushi4_res_range": [139, 201],
            "ctld_res_range": [1, 138],
            "ctld_clash_ref_cif": str(full_bare_cif),
            "ctld_s4_ref_range": [549, 611],
            "ctld_pred_s4_range": [139, 201],
            "ctld_hv_cutoff": 3.0,
            "ctld_ca_cutoff": 4.0,
            "ctld_clash_weight": 0.0,
            "solubility_log": True,
            "solubility_sasa_context": "monomer",
            "solubility_target_pct": 10,
            "solubility_w_hyd": 1.0,
            "solubility_w_chg": 1.0,
            "solubility_w_pi": 1.0,
            "solubility_w_comp": 1.0,
            "solubility_w_lc": 1.0,
            "solubility_w_zd": 1.0,
            "steps": int(steps),
            "proposals_per_step": 1,
            "num_recycles": 3,
            "num_diffusion_samples": 1,
            "buckets": [256, 384, 512],
            "T_init": 0.035,
            "half_life": 15.0,
            "temp_schedule": "exp",
            "mutation_rate": "3-1",
            "mutation_method": "blosum",
            "mask_mode": "all",
            "exclude_aa": "CP",
            "forbid_sequon": True,
            "save_trajectory": "accepted",
            "seed": int(mcmc_seed),
        }
    )
    return cfg


def evaluate_step25_decision(traj_metrics: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Apply Spec §4 Step-25 continuation (to 45 steps) vs circuit-breaker stop rule."""
    decisions: list[dict[str, Any]] = []
    any_cleared = False
    extend_ids: list[str] = []
    for tm in traj_metrics:
        did = str(tm["design_id"])
        arm2_ip = _as_float(tm.get("arm2_binder_vs_target_iptm"))
        s4_c45 = _as_int(tm.get("m2_sushi4_c45"))
        ctld_c45 = _as_int(tm.get("fusion_ctld_c45"), 999)
        fb3 = _as_int(tm.get("full_bare_clash_3A"), 999)
        cleared_cb = arm2_ip >= 0.35 and ctld_c45 == 0
        already_strong = arm2_ip >= 0.70 and s4_c45 >= 15 and ctld_c45 == 0 and fb3 == 0
        should_extend = (
            arm2_ip >= 0.45
            and arm2_ip < 0.70
            and s4_c45 >= 15
            and ctld_c45 == 0
            and fb3 <= 2
        )
        if cleared_cb:
            any_cleared = True
        if should_extend:
            extend_ids.append(did)
        decisions.append(
            {
                "design_id": did,
                "arm2_binder_vs_target_iptm": round(arm2_ip, 4),
                "m2_sushi4_c45": s4_c45,
                "fusion_ctld_c45": ctld_c45,
                "full_bare_clash_3A": fb3,
                "cleared_circuit_breaker": cleared_cb,
                "already_strong": already_strong,
                "should_extend": should_extend,
            }
        )
    circuit_breaker_stop = not any_cleared
    if circuit_breaker_stop:
        extend_ids = []
        for d in decisions:
            d["should_extend"] = False
    return {
        "circuit_breaker_stop": circuit_breaker_stop,
        "extend_ids": extend_ids,
        "trajectories": decisions,
    }


def evaluate_m2_v2_pass(row: Mapping[str, Any], *, require_reglyco: bool = True) -> int:
    """Evaluate all Spec §5 hard per-candidate gates on one Track A-v2 M2 candidate row."""
    if _as_int(row.get("is_ctl")) == 1:
        return 0
    s4_ip = _as_float(row.get("sushi4_ipTM"))
    a2_ip = _as_float(row.get("arm2_binder_vs_target_iptm"))
    s4_ipsae = _as_float(row.get("sushi4_ipSAE"))
    bsa = _as_float(row.get("sushi4_bsa"))
    bsa_ok = (bsa >= 1100.0) or (bsa >= 900.0 and a2_ip >= 0.75 and s4_ipsae >= 0.45)
    reg_ok = True
    if require_reglyco:
        reg_ok = (
            _as_float(row.get("reglyco_n624_accept"), 0.0) >= 0.80
            and _as_float(row.get("reglyco_n523_accept"), 0.0) >= 0.90
        )
    return int(
        s4_ip >= 0.70
        and a2_ip >= 0.70
        and s4_ipsae >= 0.35
        and _as_int(row.get("m2_sushi4_c45")) >= 15
        and _as_int(row.get("fusion_ctld_c45"), 999) == 0
        and _as_int(row.get("full_bare_clash_3A"), 999) == 0
        and bsa_ok
        and _as_float(row.get("binder_pLDDT")) >= 80.0
        and _as_float(row.get("apo_pLDDT")) >= 75.0
        and _as_int(row.get("apo_monomer_ok")) == 1
        and _as_float(row.get("homodimer_ipTM"), 1.0) < 0.25
        and _as_int(row.get("globularity_ok")) == 1
        and _as_float(row.get("rg_norm"), 99.0) <= 2.70
        and _as_int(row.get("n_ss_segments"), 0) >= 2
        and _as_float(row.get("max_single_helix_frac"), 1.0) <= 0.55
        and _as_float(row.get("d_term_glycent"), 99.0) <= 28.0
        and _as_int(row.get("cys_cnt"), 1) == 0
        and _as_int(row.get("pro_cnt"), 1) == 0
        and _as_int(row.get("sequon_cnt"), 1) == 0
        and reg_ok
    )


def build_m2_v2_promoted_table(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Build Spec §5 promoted TSV: passing candidates (deduped by seq) + all `is_ctl=1` controls."""
    cands = [dict(r) for r in rows if _as_int(r.get("is_ctl")) != 1]
    ctls = [dict(r) for r in rows if _as_int(r.get("is_ctl")) == 1]

    cands.sort(
        key=lambda r: (
            -_as_int(r.get("m2_v2_pass")),
            -_as_float(r.get("arm2_binder_vs_target_iptm")),
            -_as_float(r.get("sushi4_ipTM")),
            _as_int(r.get("full_bare_clash_3A"), 999),
            str(r.get("design_id") or ""),
        )
    )
    promoted: list[dict[str, Any]] = []
    seen_seqs: set[str] = set()
    for r in cands:
        if _as_int(r.get("m2_v2_pass")) != 1:
            continue
        seq = str(r.get("sequence") or "").strip().upper()
        if seq and seq in seen_seqs:
            continue
        if seq:
            seen_seqs.add(seq)
        promoted.append(r)
    promoted.extend(ctls)
    return promoted


def summarize_v2b_ab_gates(gate_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute per-`shell_mode` (`real_seq` vs `inert_ser`) biophysical gate statistics."""
    by_mode: dict[str, list[Mapping[str, Any]]] = {}
    for r in gate_rows:
        by_mode.setdefault(str(r.get("shell_mode") or "unknown"), []).append(r)
    summary: dict[str, Any] = {}
    for mode, grp in sorted(by_mode.items()):
        bsas = [_as_float(x.get("sushi4_bsa")) for x in grp]
        summary[mode] = {
            "n_total": len(grp),
            "n_glob_ok": sum(_as_int(x.get("globularity_ok")) for x in grp),
            "n_bsa_ok": sum(_as_int(x.get("sushi4_bsa_ok")) for x in grp),
            "n_fb_ok": sum(_as_int(x.get("full_bare_ok")) for x in grp),
            "n_gly_ok": sum(_as_int(x.get("glycan_clear_ok")) for x in grp),
            "n_term_ok": sum(_as_int(x.get("directed_term_ok")) for x in grp),
            "n_gates_pass": sum(_as_int(x.get("m2_gates_pass")) for x in grp),
            "n_shortlist_keep": sum(_as_int(x.get("m2_shortlist_keep")) for x in grp),
            "median_sushi4_bsa": round(statistics.median(bsas), 1) if bsas else 0.0,
            "max_sushi4_bsa": round(max(bsas), 1) if bsas else 0.0,
        }
    return summary


def _traj_step_done(traj_dir: Path) -> int:
    sj = traj_dir / "state.json"
    if not sj.exists():
        return -1
    try:
        return int(json.loads(sj.read_text(encoding="utf-8")).get("step_done", -1))
    except Exception:
        return -1


def run_v2b_soluble_mpnn_for_shortlist(
    shortlist: Sequence[Mapping[str, Any]],
    *,
    mpnn_py: Path,
    mpnn_dir: Path,
    mpnn_out_dir: Path,
    sol_ckpt: Path,
    sc_ckpt: Path,
    base_seed: int = 3101,
    n_samples: int = 8,
    keep_top: int = 2,
    max_ala_frac: float = 0.25,
) -> list[dict[str, Any]]:
    """Run multi-chain SolubleMPNN on shortlisted BBs, keeping top `<= keep_top` unique `0/0/0` (`ala<=0.25`) seqs."""
    sol_rows: list[dict[str, Any]] = []
    for r in shortlist:
        bb_id = str(r["parent_backbone_id"])
        b_len = int(r["binder_len"])
        mode = str(r.get("shell_mode") or "")
        s_seed = (int(base_seed) + zlib.crc32(f"v2b_{bb_id}".encode())) % 100000
        cands = m2_worker._run_soluble_mpnn(
            mpnn_py=Path(mpnn_py),
            mpnn_dir=Path(mpnn_dir),
            pdb_path=Path(r["complex_pdb"]),
            out_dir=Path(mpnn_out_dir) / bb_id,
            binder_len=b_len,
            seed=s_seed,
            bias_aa="C:-100,P:-100,A:-0.5",
            n_samples=int(n_samples),
            sol_ckpt=Path(sol_ckpt),
            sc_ckpt=Path(sc_ckpt),
        )
        kept = 0
        seen: set[str] = set()
        for c in cands:
            seq = str(c["sequence"]).strip().upper()
            if len(seq) != b_len or seq in seen:
                continue
            hyg = w10.count_seq_hygiene(seq)
            if hyg["hygiene_000_ok"] != 1 or float(hyg["ala_frac"]) > float(max_ala_frac):
                continue
            seen.add(seq)
            kept += 1
            sol_rows.append(
                {
                    **w10.make_lineage_fields(
                        module_role="M2_V2B_MPNN",
                        parent_backbone_id=bb_id,
                        sequence_track=f"solublempnn_{mode}",
                        parent_wt_id=bb_id,
                        oracle_seed=s_seed,
                        seq=seq,
                    ),
                    "design_id": f"{bb_id}_sol{kept}",
                    "shell_mode": mode,
                    **hyg,
                    "mpnn_conf": round(float(c["conf"]), 4),
                    "ala_frac": round(float(hyg["ala_frac"]), 4),
                    "struct_pdb": str(c.get("struct_pdb") or ""),
                    "sushi4_bsa_pre_af3": r["sushi4_bsa"],
                    "full_bare_clash_3A_pre_af3": r["full_bare_clash_3A"],
                    "a3g3f_glycan_clash_3A_pre_af3": r["a3g3f_glycan_clash_3A"],
                    "m2_gates_pass_pre_af3": r["m2_gates_pass"],
                    "complex_pdb": r["complex_pdb"],
                }
            )
            if kept >= int(keep_top):
                break
    return sol_rows


def _run_rfd4_arm(
    *,
    spec_yaml: Path,
    out_base: Path,
    arm_tag: str,
    num_replicates: int,
    batch_size: int,
    seed: int,
    rfd4_gen: str,
    rfd4_dir: str,
    rfd4_data: str,
) -> list[Path]:
    """Run one RFD4 A/B arm with `batch_size -> 1` OOM fallback and dual-dir resume."""
    gen_dir = out_base / f"gen_rfd4_{arm_tag}"
    gen_bs1_dir = out_base / f"gen_rfd4_{arm_tag}_bs1"
    gen_dir.mkdir(parents=True, exist_ok=True)

    existing_cifs: list[Path] = []
    chosen_dir = gen_dir
    for cand_gen in (gen_dir, gen_bs1_dir):
        cand_samples = cand_gen / "inference_samples"
        cand_cifs = sorted(cand_samples.rglob("*_generated.cif")) if cand_samples.exists() else []
        if len(cand_cifs) >= int(num_replicates):
            chosen_dir = cand_gen
            existing_cifs = cand_cifs
            break
        if len(cand_cifs) > len(existing_cifs):
            chosen_dir = cand_gen
            existing_cifs = cand_cifs

    if len(existing_cifs) < int(num_replicates):
        for bs in (int(batch_size), 1):
            out_sub = gen_dir if bs == int(batch_size) else gen_bs1_dir
            out_sub.mkdir(parents=True, exist_ok=True)
            cmd = [
                str(rfd4_gen),
                f"inputs={spec_yaml}",
                f"num_replicates={int(num_replicates)}",
                f"batch_size={min(bs, int(num_replicates))}",
                f"seed={int(seed)}",
                f"run_name_=w10_m2v2_{arm_tag}",
                f"out_dir={out_sub}",
                "recycle_strategy=thinking_medium",
                "compile_lengths=null",
                "~metrics",
            ]
            LOG.info("Running RFD4 Track A-v2b [%s]: %s", arm_tag, " ".join(cmd))
            env = os.environ.copy()
            env.update({"DATA_PATH": str(rfd4_data), "WANDB_MODE": "disabled"})
            proc = subprocess.run(cmd, cwd=str(rfd4_dir), env=env, text=True, capture_output=True)
            (out_base / f"rfd4_{arm_tag}_bs{bs}.log").write_text(
                (proc.stdout or "") + "\n--- STDERR ---\n" + (proc.stderr or ""), encoding="utf-8"
            )
            if proc.returncode == 0:
                chosen_dir = out_sub
                break
            if bs == 1 or (
                "out of memory" not in (proc.stderr or "").lower()
                and "cuda" not in (proc.stderr or "").lower()
            ):
                raise RuntimeError(
                    f"RFD4 A-v2b [{arm_tag}] failed (rc={proc.returncode}): {(proc.stderr or '')[-1500:]}"
                )
            LOG.warning("RFD4 A-v2b [%s] OOM at batch_size=%d; retrying batch_size=1", arm_tag, bs)

    return sorted((chosen_dir / "inference_samples").rglob("*_generated.cif"))


# ---------------- Stage Implementations ----------------
def cmd_dry_check(args: argparse.Namespace) -> int:
    """CPU-only verification of Cavity-1 token budget, losses, seeds, controls, and 2-state config."""
    print("=== Wave 10 Track A-v2 M2 Recovery Dry-Run Check ===")
    for lname in ("protein_iptm", "ipsae_min", "sushi4_contact_loss", "arm2_ctld_pen", "glycan_avoid", "ctld_clash", "solubility"):
        if lname not in hall_score.LOSS_REGISTRY:
            raise ValueError(f"Required loss {lname!r} missing from af3_hall.scoring.LOSS_REGISTRY")
    print("  [af3_hall] All 3 Track A-v2 losses + base losses registered OK")

    max_cav1_tokens = 156 + 146 + int(args.cav1_seg_max)
    if max_cav1_tokens > 384:
        raise ValueError(f"Cavity-1 token budget {max_cav1_tokens} > 384")
    print(
        f"  [Step A-v2b] Cavity-1 + 12-sugar A3G3F max_tokens={max_cav1_tokens} <= 384, "
        f"A/B split: {int(args.v2b_replicates_per_arm)} real_seq (seed {int(args.v2b_seed)}) + "
        f"{int(args.v2b_replicates_per_arm)} inert_ser (seed {int(args.v2b_seed) + 1})"
    )

    prev_a1 = Path(args.prev_run) / "a1" / "m2_a1_summary.tsv"
    seed1 = load_seed_from_summary_tsv(
        prev_a1 if prev_a1.exists() else None,
        FALLBACK_SEED1_ID,
        fallback_seq=FALLBACK_SEED1_SEQ,
        fallback_bb=FALLBACK_SEED1_BB,
    )
    prev_a2 = Path(args.prev_run) / "a2" / "m2_a2_summary.tsv"
    seed2_fb = load_seed_from_summary_tsv(
        prev_a2 if prev_a2.exists() else None,
        FALLBACK_SEED2_ID,
        fallback_seq=FALLBACK_SEED2_STATIC_SEQ,
        fallback_bb=FALLBACK_SEED2_BB,
    )
    ctl1 = rec.make_clean_scrambled_control(seed1["sequence"], "a1v2_s01_035_r5_ctl")
    ctl2 = rec.make_clean_scrambled_control(seed2_fb["sequence"], "a2v2_cav1_r5_ctl")
    print(f"  [Seed 1] {seed1['design_id']} len={len(seed1['sequence'])} bb={seed1['parent_backbone_id']} src={seed1['source']}")
    print(f"  [Seed 2 fallback] {seed2_fb['design_id']} len={len(seed2_fb['sequence'])} bb={seed2_fb['parent_backbone_id']} src={seed2_fb['source']}")
    print(f"  [Controls] a1v2_s01_035_r5_ctl (len={len(ctl1)}, 0/0/0), a2v2_cav1_r5_ctl (len={len(ctl2)}, 0/0/0)")

    dummy_arm2 = "A" * 188 + "NGT" + "A" * 24
    cfg = build_v2a_af3_hall_config(
        design_id="a1v2_drycheck",
        binder_seq=seed1["sequence"],
        arm2_seq=dummy_arm2,
        arm2_msa_json=Path(args.arm2_msa_json),
        full_bare_cif=Path(args.full_bare_cif),
        out_dir=Path(args.run) / "v2a" / "drycheck",
        jax_cache_dir=Path(args.jax_cache_dir),
        mcmc_seed=31,
        steps=int(args.v2a_steps),
    )
    assert len(cfg["states"]) == 2
    assert cfg["states"][0]["name"] == "arm2_glyco" and cfg["states"][0]["weight"] == 1.0
    assert cfg["states"][1]["name"] == "homodimer" and cfg["states"][1]["weight"] == -0.35 and cfg["states"][1]["lazy"] is True
    assert cfg["states"][1]["losses"] == "iptm"
    print(
        f"  [Step A-v2a config] states={[s['name'] for s in cfg['states']]} "
        f"lazy_interval={cfg['lazy_bare_interval']} steps={cfg['steps']}->{int(args.v2a_resume_steps)}"
    )
    print("DRY CHECK PASSED")
    return 0


def cmd_stage_v2b_gen_mpnn(args: argparse.Namespace) -> int:
    """Step A-v2b Part 1 (GPU RFD4 + SolubleMPNN): 12 real_seq + 12 inert_ser Cavity-1 12-sugar A/B scout."""
    run = Path(args.run)
    v2b_dir = run / "v2b"
    prep_dir = v2b_dir / "prep"
    mpnn_in_dir = v2b_dir / "mpnn_in"
    mpnn_out_dir = v2b_dir / "solmpnn_out"
    for d in (prep_dir, mpnn_in_dir, mpnn_out_dir):
        d.mkdir(parents=True, exist_ok=True)

    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    arm2_atoms = cc.parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))
    min_bsa = float(args.min_sushi4_bsa)
    n_per_arm = int(args.v2b_replicates_per_arm)

    gate_rows: list[dict[str, Any]] = []
    for arm in SHELL_AB_ARMS:
        mode = str(arm["shell_mode"])
        arm_seed = int(args.v2b_seed) + int(arm["seed_offset"])
        crop_map = prep_m2.build_m2_sushi345_crop(
            Path(args.full_bare_cif),
            prep_dir,
            arm2_a3g3f_cif=Path(args.arm2_a3g3f_cif),
            radius_a=10.0,
            min_seg_len=5,
            max_residues=156,
            seg_min=int(args.cav1_seg_min),
            seg_max=int(args.cav1_seg_max),
            hotspot_res=prep_m2.CAVITY1_HOTSPOT_RESIDUES_FULL_BARE,
            include_full_glycan=True,
            inert_shell_aa=arm["inert_shell_aa"],
            max_total_tokens=384,
            stem=str(arm["crop_stem"]),
        )
        LOG.info(
            "Built %s (%s): %d aa + %d A3G3F atoms (%d bonds), max_tokens=%d, inert_res=%d",
            crop_map["crop_cif"], mode, crop_map["n_crop_residues"],
            crop_map["n_glycan_heavy_atoms"], crop_map["n_struct_conn_bonds"],
            crop_map["max_total_tokens_with_binder"], crop_map["n_inert_shell_residues"],
        )
        cifs = _run_rfd4_arm(
            spec_yaml=Path(crop_map["spec_yaml"]),
            out_base=v2b_dir,
            arm_tag=mode,
            num_replicates=n_per_arm,
            batch_size=int(args.v2b_batch_size),
            seed=arm_seed,
            rfd4_gen=args.rfd4_gen,
            rfd4_dir=args.rfd4_dir,
            rfd4_data=args.rfd4_data,
        )
        for idx, cif_p in enumerate(cifs, 1):
            bb_id = f"v2b_{mode}_{idx:03d}"
            clean_pdb = mpnn_in_dir / f"{bb_id}.pdb"
            self_seq, b_len = m2_worker._write_clean_m2_pdb(cc, cif_p, clean_pdb)
            holo_atoms = cc.parse_struct_heavy_atoms(cif_p)
            glob = cc.compute_globularity_metrics(holo_atoms, chain_id="B")
            # Always evaluate clashes against TRUE full_bare_model.cif + TRUE 12-sugar arm2_a3g3f_model.cif!
            ev = cc.evaluate_m2_full_bare_and_terminus(
                holo_atoms, full_bare_atoms, arm2_atoms, hv_cutoff=3.0, max_d_term_glycent=28.0, min_term_rasa=0.40,
            )
            flags = m2_worker.evaluate_m2_gate_flags(ev, glob, min_sushi4_bsa=min_bsa)
            gate_rows.append(
                {
                    **w10.make_lineage_fields(
                        module_role="M2_V2B_GEN",
                        parent_backbone_id=bb_id,
                        sequence_track=f"rfd4_{mode}",
                        oracle_seed=arm_seed,
                        seq=self_seq,
                    ),
                    "design_id": bb_id,
                    "shell_mode": mode,
                    "binder_len": b_len,
                    "raw_cif": str(cif_p),
                    "complex_pdb": str(clean_pdb),
                    **glob,
                    **ev,
                    **flags,
                }
            )

    gate_rows.sort(
        key=lambda x: (
            -int(x["m2_gates_pass"]),
            -int(x["m2_shortlist_keep"]),
            -int(x["sushi4_bsa_ok"]),
            -int(x["globularity_ok"]),
            int(x["a3g3f_glycan_clash_3A"]),
            int(x["full_bare_clash_3A"]),
            -float(x["sushi4_bsa"]),
            float(x["d_term_glycent"]),
        )
    )
    w10.write_lineage_tsv(v2b_dir / "m2_v2b_gates.tsv", gate_rows)
    ab_summary = summarize_v2b_ab_gates(gate_rows)
    (v2b_dir / "m2_v2b_ab_summary.json").write_text(json.dumps(ab_summary, indent=2) + "\n", encoding="utf-8")
    LOG.info("Step A-v2b A/B gate summary: %s", json.dumps(ab_summary))

    max_bbs = int(args.v2b_max_bbs)
    shortlist = [x for x in gate_rows if int(x["m2_shortlist_keep"]) == 1][:max_bbs]
    if not shortlist:
        shortlist = [x for x in gate_rows if int(x["globularity_ok"]) == 1][:max_bbs] or gate_rows[: min(3, len(gate_rows))]
    w10.write_lineage_tsv(v2b_dir / "m2_v2b_shortlist.tsv", shortlist)

    # Multi-chain SolubleMPNN on top <= 6 distinct BBs (8 samples -> keep top 2 unique 0/0/0, ala<=0.25)
    sol_rows = run_v2b_soluble_mpnn_for_shortlist(
        shortlist,
        mpnn_py=Path(args.mpnn_py),
        mpnn_dir=Path(args.mpnn_dir),
        mpnn_out_dir=mpnn_out_dir,
        sol_ckpt=Path(args.sol_mpnn_ckpt),
        sc_ckpt=Path(args.sc_mpnn_ckpt),
        base_seed=int(args.v2b_seed),
        n_samples=8,
        keep_top=2,
        max_ala_frac=0.25,
    )

    w10.write_lineage_tsv(v2b_dir / "m2_v2b_solmpnn.tsv", sol_rows)
    LOG.info(
        "stage_v2b_gen_mpnn DONE: %d BBs (%s), %d shortlisted, %d clean 0/0/0 MPNN seqs",
        len(gate_rows),
        ", ".join(f"{k}:{v['n_gates_pass']}/{v['n_total']}" for k, v in ab_summary.items()),
        len(shortlist),
        len(sol_rows),
    )
    return 0


def cmd_stage_v2b_triage(args: argparse.Namespace) -> int:
    """Step A-v2b Part 2 (GPU AF3): Quick single-seed `arm2_n624_a3g3f` triage on <= 6 seqs (1 per BB) -> Seed #2."""
    run = Path(args.run)
    v2b_dir = run / "v2b"
    sol_tsv = v2b_dir / "m2_v2b_solmpnn.tsv"
    sol_rows = gb.read_tsv(sol_tsv) if sol_tsv.exists() else []

    # Pick top 1 sequence per distinct BB (by highest mpnn_conf) up to 6 sequences
    per_bb: dict[str, dict[str, str]] = {}
    for r in sol_rows:
        bb = str(r.get("parent_backbone_id") or "")
        if not bb:
            continue
        if bb not in per_bb or _as_float(r.get("mpnn_conf")) > _as_float(per_bb[bb].get("mpnn_conf")):
            per_bb[bb] = r
    triage_inputs = list(per_bb.values())[: int(args.v2b_max_bbs)]

    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    arm2_atoms = cc.parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))
    arm2_seq = cs._extract_chain_seq_from_atoms(arm2_atoms, "A")
    msa_p = Path(args.arm2_msa_json) if args.arm2_msa_json and Path(args.arm2_msa_json).exists() else None
    msa_arm2 = hall_pred.extract_msa_fields(msa_p, arm2_seq) if msa_p else None
    msa_arm2_cache = {("", arm2_seq): msa_arm2} if msa_arm2 is not None else None

    triage_rows: list[dict[str, Any]] = []
    if triage_inputs:
        runner = hall_pred.AF3HotRunner(
            jax_cache_dir=args.jax_cache_dir,
            num_recycles=3,
            num_diffusion_samples=1,
            flash_attention="triton",
            buckets=(256, 384, 512),
        )
        for r in triage_inputs:
            did = str(r["design_id"])
            seq = str(r["sequence"]).strip().upper()
            hyg = w10.count_seq_hygiene(seq)
            jn_a2 = f"{did}_arm2_triage_s1".lower()
            pl_a2 = cs.build_arm2_n624_a3g3f_af3_json(
                name=jn_a2, arm2_seq=arm2_seq, binder_seq=seq, msa_cache=msa_arm2_cache, seed=1,
            )
            cp_a2, sm_a2, cf_a2 = rec._run_or_load_af3(runner, v2b_dir / "af3_triage", jn_a2, pl_a2)
            m_a2 = w10.compute_m2_af3_metrics(cif_path=cp_a2, summary=sm_a2, confidences=cf_a2, ref_design_path=None)
            ip_bk = gb.extract_af3_chain_iptms(sm_a2, bare=False)
            sc_a2 = cs.score_ternary_dual_structure(
                cp_a2, m2_range=(1, len(seq)), m1_range=(0, -1), full_bare_atoms=full_bare_atoms,
            )
            a2_atoms = cc.parse_struct_heavy_atoms(cp_a2)
            glob = cc.compute_globularity_metrics(a2_atoms, chain_id="B")
            a2_prot = [a for a in a2_atoms if str(a["chain"]) in ("A", "B")]
            ev_fb = cc.evaluate_m2_full_bare_and_terminus(
                a2_prot, full_bare_atoms, arm2_atoms, hv_cutoff=3.0, max_d_term_glycent=28.0, min_term_rasa=0.40,
            )
            triage_pass = int(sc_a2["m2_sushi4_c45"] >= 15 and sc_a2["full_bare_clash_3A"] <= 5)
            triage_rows.append(
                {
                    **w10.make_lineage_fields(
                        module_role="M2_V2B_TRIAGE",
                        parent_backbone_id=str(r["parent_backbone_id"]),
                        sequence_track=str(r.get("sequence_track") or "v2b_triage"),
                        parent_wt_id=str(r.get("parent_wt_id") or did),
                        oracle_seed="1",
                        seq=seq,
                    ),
                    "design_id": did,
                    "shell_mode": str(r.get("shell_mode") or ""),
                    "mpnn_conf": r.get("mpnn_conf", ""),
                    **hyg,
                    "arm2_ipTM": m_a2["ipTM"],
                    "arm2_binder_vs_target_iptm": round(float(ip_bk["glyco_binder_vs_target_iptm"]), 4),
                    "arm2_ipSAE": m_a2["ipSAE"],
                    "arm2_binder_pLDDT": m_a2["binder_pLDDT"],
                    "m2_sushi4_c45": sc_a2["m2_sushi4_c45"],
                    "fusion_ctld_c45": sc_a2["fusion_ctld_c45"],
                    "full_bare_clash_3A": sc_a2["full_bare_clash_3A"],
                    **glob,
                    "sushi4_bsa": ev_fb["sushi4_bsa"],
                    "d_term_glycent": ev_fb["d_term_glycent"],
                    "triage_pass": triage_pass,
                    "arm2_cif": str(cp_a2),
                }
            )

    w10.write_lineage_tsv(v2b_dir / "m2_v2b_triage.tsv", triage_rows)
    w10.write_lineage_tsv(v2b_dir / "m2_v2b_summary.tsv", triage_rows)

    prev_a2 = Path(args.prev_run) / "a2" / "m2_a2_summary.tsv"
    seed2 = select_v2b_seed2(
        triage_rows,
        exclude_backbones=(FALLBACK_SEED1_BB,),
        fallback_summary_tsv=prev_a2 if prev_a2.exists() else None,
        fallback_design_id=FALLBACK_SEED2_ID,
    )
    (v2b_dir / "seed2.json").write_text(json.dumps(seed2, indent=2) + "\n", encoding="utf-8")
    LOG.info(
        "stage_v2b_triage DONE: %d triaged -> Seed #2 = %s (bb=%s, src=%s, shell_mode=%s)",
        len(triage_rows), seed2["design_id"], seed2["parent_backbone_id"], seed2["source"], seed2.get("shell_mode", ""),
    )
    return 0


def cmd_stage_v2a_hall_val(args: argparse.Namespace) -> int:
    """Step A-v2a (GPU AF3): Direct `arm2_n624_a3g3f` + lazy `homodimer` `af3_hall` (2x25->45) + orthogonal AF3 + 2 controls."""
    run = Path(args.run)
    v2a_dir = run / "v2a"
    v2a_dir.mkdir(parents=True, exist_ok=True)

    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    arm2_atoms = cc.parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))
    arm2_seq = cs._extract_chain_seq_from_atoms(arm2_atoms, "A")
    sushi4_63_seq = arm2_seq[w10.ARM2_S4_RANGE[0] - 1 : w10.ARM2_S4_RANGE[1]]

    msa_p = Path(args.arm2_msa_json) if args.arm2_msa_json and Path(args.arm2_msa_json).exists() else None
    msa_s4 = hall_pred.extract_msa_fields(msa_p, sushi4_63_seq) if msa_p else None
    msa_arm2 = hall_pred.extract_msa_fields(msa_p, arm2_seq) if msa_p else None
    msa_arm2_cache = {("", arm2_seq): msa_arm2} if msa_arm2 is not None else None

    # Load Seed #1 (evolved Track A1 a1_s01_035_sol2) & Seed #2 (Step A-v2b winner or fallback a2_m2_65_95_008_sol1)
    prev_a1 = Path(args.prev_run) / "a1" / "m2_a1_summary.tsv"
    seed1 = load_seed_from_summary_tsv(
        prev_a1 if prev_a1.exists() else None,
        FALLBACK_SEED1_ID,
        fallback_seq=FALLBACK_SEED1_SEQ,
        fallback_bb=FALLBACK_SEED1_BB,
    )
    seed2_json = run / "v2b" / "seed2.json"
    if seed2_json.exists():
        seed2 = json.loads(seed2_json.read_text(encoding="utf-8"))
    else:
        prev_a2 = Path(args.prev_run) / "a2" / "m2_a2_summary.tsv"
        seed2 = load_seed_from_summary_tsv(
            prev_a2 if prev_a2.exists() else None,
            FALLBACK_SEED2_ID,
            fallback_seq=FALLBACK_SEED2_STATIC_SEQ,
            fallback_bb=FALLBACK_SEED2_BB,
        )

    trajs: list[dict[str, Any]] = [
        {
            "design_id": "a1v2_s01_035_sol2",
            "parent_backbone_id": str(seed1["parent_backbone_id"]),
            "parent_wt_id": str(seed1["design_id"]),
            "seed_source": str(seed1["source"]),
            "shell_mode": str(seed1.get("shell_mode") or "seed1_a1"),
            "sequence": str(seed1["sequence"]).strip().upper(),
            "mcmc_seed": 31,
            "ctl_id": "a1v2_s01_035_r5_ctl",
        },
        {
            "design_id": "a2v2_cav1_seed2",
            "parent_backbone_id": str(seed2["parent_backbone_id"]),
            "parent_wt_id": str(seed2["design_id"]),
            "seed_source": str(seed2["source"]),
            "shell_mode": str(seed2.get("shell_mode") or "seed2_v2b"),
            "sequence": str(seed2["sequence"]).strip().upper(),
            "mcmc_seed": 32,
            "ctl_id": "a2v2_cav1_r5_ctl",
        },
    ]

    runner = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=(256, 384, 512),
    )

    # 1. Run 2 x 25 steps direct arm2_n624_a3g3f + lazy homodimer af3_hall
    step25_metrics: list[dict[str, Any]] = []
    traj_cfgs: dict[str, dict[str, Any]] = {}
    for tr in trajs:
        did = str(tr["design_id"])
        tdir = v2a_dir / "hall" / did
        cfg = build_v2a_af3_hall_config(
            design_id=did,
            binder_seq=tr["sequence"],
            arm2_seq=arm2_seq,
            arm2_msa_json=Path(args.arm2_msa_json),
            full_bare_cif=Path(args.full_bare_cif),
            out_dir=tdir,
            jax_cache_dir=Path(args.jax_cache_dir),
            mcmc_seed=int(tr["mcmc_seed"]),
            steps=int(args.v2a_steps),
        )
        traj_cfgs[did] = cfg
        if _traj_step_done(tdir) < int(args.v2a_steps):
            LOG.info(
                "Running Track A-v2a af3_hall: %s (%d steps, seed=%d, bb=%s, src=%s)",
                did, int(args.v2a_steps), int(tr["mcmc_seed"]), tr["parent_backbone_id"], tr["seed_source"],
            )
            hall_mcmc.run(cfg, runner=runner)
        else:
            LOG.info("Resuming Track A-v2a af3_hall %s (step_done=%d)", did, _traj_step_done(tdir))

        best_seq_25, best_met_25 = rec._best_clean_from_hall_dir(tdir, tr["sequence"])
        best_cif = tdir / "best_clean_arm2_glyco.cif"
        if not best_cif.exists():
            best_cif = tdir / "best_arm2_glyco.cif"
        sc_25 = (
            cs.score_ternary_dual_structure(
                best_cif, m2_range=(1, len(best_seq_25)), m1_range=(0, -1), full_bare_atoms=full_bare_atoms
            )
            if best_cif.exists()
            else {"m2_sushi4_c45": 0, "fusion_ctld_c45": 999, "full_bare_clash_3A": 999}
        )
        arm2_ip_25 = _as_float(best_met_25.get("protein_iptm"), 0.0)
        if arm2_ip_25 == 0.0 and isinstance(best_met_25.get("states"), dict):
            arm2_ip_25 = _as_float((best_met_25["states"].get("arm2_glyco") or {}).get("protein_iptm"), 0.0)
        step25_metrics.append(
            {
                "design_id": did,
                "arm2_binder_vs_target_iptm": round(arm2_ip_25, 4),
                "m2_sushi4_c45": int(sc_25["m2_sushi4_c45"]),
                "fusion_ctld_c45": int(sc_25["fusion_ctld_c45"]),
                "full_bare_clash_3A": int(sc_25["full_bare_clash_3A"]),
            }
        )

    decision = evaluate_step25_decision(step25_metrics)
    (v2a_dir / "step25_decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    LOG.info("Step-25 decision: %s", json.dumps(decision))

    # 2. Resume qualifying trajectories from step 25 -> step 45 via state.json (unless circuit breaker fired)
    if not decision["circuit_breaker_stop"]:
        for did in decision["extend_ids"]:
            tdir = v2a_dir / "hall" / did
            if _traj_step_done(tdir) < int(args.v2a_resume_steps):
                cfg_ext = dict(traj_cfgs[did])
                cfg_ext["steps"] = int(args.v2a_resume_steps)
                LOG.info("Extending %s via state.json: %d -> %d steps", did, _traj_step_done(tdir), int(args.v2a_resume_steps))
                hall_mcmc.run(cfg_ext, runner=runner)
    else:
        LOG.warning("Step-25 circuit breaker triggered (0/2 reached arm2_ipTM>=0.35 & ctld==0); skipping extension to 45 steps.")

    # 3. Post-MCMC orthogonal AF3 validation on BOTH trajectories + BOTH matched scrambled negative controls
    cands_to_val: list[dict[str, Any]] = []
    for tr in trajs:
        did = str(tr["design_id"])
        tdir = v2a_dir / "hall" / did
        best_seq, best_met = rec._best_clean_from_hall_dir(tdir, tr["sequence"])
        cands_to_val.append(
            {
                "design_id": did,
                "parent_backbone_id": tr["parent_backbone_id"],
                "parent_wt_id": tr["parent_wt_id"],
                "sequence_track": "af3_hall_v2a",
                "sequence": best_seq,
                "is_ctl": 0,
                "extra": {
                    "shell_mode": tr["shell_mode"],
                    "seed_source": tr["seed_source"],
                    "hall_steps_done": _traj_step_done(tdir),
                    "hall_protein_iptm": round(_as_float(best_met.get("protein_iptm")), 4),
                    "hall_dir": str(tdir),
                },
            }
        )
        ctl_seq = rec.make_clean_scrambled_control(best_seq, str(tr["ctl_id"]))
        cands_to_val.append(
            {
                "design_id": str(tr["ctl_id"]),
                "parent_backbone_id": tr["parent_backbone_id"],
                "parent_wt_id": tr["parent_wt_id"],
                "sequence_track": "scrambled_ctl",
                "sequence": ctl_seq,
                "is_ctl": 1,
                "extra": {
                    "shell_mode": tr["shell_mode"],
                    "seed_source": "scrambled_ctl",
                    "hall_steps_done": 0,
                    "hall_protein_iptm": "",
                    "hall_dir": "",
                },
            }
        )

    out_rows: list[dict[str, Any]] = []
    for c in cands_to_val:
        row = rec._evaluate_m2_candidate_af3(
            design_id=c["design_id"],
            parent_backbone_id=c["parent_backbone_id"],
            parent_wt_id=c["parent_wt_id"],
            sequence_track=c["sequence_track"],
            seq=c["sequence"],
            is_ctl=c["is_ctl"],
            af3_root=v2a_dir / "af3_val",
            reglyco_pdb_dir=v2a_dir / "reglyco_pdbs",
            arm2_seq=arm2_seq,
            sushi4_63_seq=sushi4_63_seq,
            msa_s4=msa_s4,
            msa_arm2_cache=msa_arm2_cache,
            full_bare_atoms=full_bare_atoms,
            arm2_atoms=arm2_atoms,
            runner=runner,
            run_homodimer_if_hit_only=False,
            extra_fields=c["extra"],
        )
        row["arm2_binder_vs_target_iptm_s2"] = ""
        row["arm2_binder_vs_target_iptm_s3"] = ""
        row["arm2_binder_vs_target_iptm_3seed_mean"] = ""
        row["m2_sushi4_c45_3seed_min"] = ""
        row["fusion_ctld_c45_3seed_max"] = ""
        row["m2_v2_pass"] = evaluate_m2_v2_pass(row, require_reglyco=False)

        # Spec §4: 3-seed AF3 confirmation on arm2_n624_a3g3f for pre-ReGlyco passers
        if int(row["m2_v2_pass"]) == 1 and int(c["is_ctl"]) == 0:
            ip_seeds = [float(row["arm2_binder_vs_target_iptm"])]
            s4_seeds = [int(row["m2_sushi4_c45"])]
            ctld_seeds = [int(row["fusion_ctld_c45"])]
            for extra_seed in (2, 3):
                jn_s = f"{c['design_id']}_arm2_a3g3f_s{extra_seed}".lower()
                pl_s = cs.build_arm2_n624_a3g3f_af3_json(
                    name=jn_s, arm2_seq=arm2_seq, binder_seq=c["sequence"],
                    msa_cache=msa_arm2_cache, seed=extra_seed,
                )
                cp_s, sm_s, _ = rec._run_or_load_af3(runner, v2a_dir / "af3_val" / "arm2_3seed", jn_s, pl_s)
                ip_s = round(float(gb.extract_af3_chain_iptms(sm_s, bare=False)["glyco_binder_vs_target_iptm"]), 4)
                sc_s = cs.score_ternary_dual_structure(
                    cp_s, m2_range=(1, len(c["sequence"])), m1_range=(0, -1), full_bare_atoms=full_bare_atoms,
                )
                row[f"arm2_binder_vs_target_iptm_s{extra_seed}"] = ip_s
                ip_seeds.append(ip_s)
                s4_seeds.append(int(sc_s["m2_sushi4_c45"]))
                ctld_seeds.append(int(sc_s["fusion_ctld_c45"]))
            row["arm2_binder_vs_target_iptm_3seed_mean"] = round(sum(ip_seeds) / len(ip_seeds), 4)
            row["m2_sushi4_c45_3seed_min"] = min(s4_seeds)
            row["fusion_ctld_c45_3seed_max"] = max(ctld_seeds)
        out_rows.append(row)

    w10.write_lineage_tsv(v2a_dir / "m2_v2_pre_reglyco.tsv", out_rows)
    w10.write_lineage_tsv(run / "m2_v2_summary.tsv", out_rows)
    LOG.info("stage_v2a_hall_val DONE: %d rows -> %s", len(out_rows), v2a_dir / "m2_v2_pre_reglyco.tsv")
    return 0


def cmd_stage_v2_reglyco_and_finalize(args: argparse.Namespace) -> int:
    """CPU ReGlyco (`N624`, `N523`) + Spec §5 final pass gates + `m2_v2_summary.tsv` & `m2_v2_promoted.tsv`."""
    run = Path(args.run)
    in_tsv = run / "v2a" / "m2_v2_pre_reglyco.tsv"
    if not in_tsv.exists():
        raise FileNotFoundError(f"Missing {in_tsv}; run stage_v2a_hall_val first")
    rows = gb.read_tsv(in_tsv)
    enriched = rec._run_reglyco_on_m2_rows(
        rows,
        rg_dir=run / "v2a" / "reglyco_out",
        reglyco_bin=args.reglyco_bin,
        reglyco_glycans=args.reglyco_glycans,
        reglyco_cache=args.reglyco_cache,
        jobs=int(args.jobs),
    )
    for r in enriched:
        r["m2_v2_pass"] = evaluate_m2_v2_pass(r, require_reglyco=True)
        r["m2_recovery_pass"] = r["m2_v2_pass"]

    promoted = build_m2_v2_promoted_table(enriched)
    w10.write_lineage_tsv(run / "m2_v2_summary.tsv", enriched)
    w10.write_lineage_tsv(run / "m2_v2_promoted.tsv", promoted)
    n_pass = sum(1 for r in promoted if _as_int(r.get("is_ctl")) != 1 and _as_int(r.get("m2_v2_pass")) == 1)
    n_bb = len({str(r.get("parent_backbone_id") or "") for r in promoted if _as_int(r.get("is_ctl")) != 1 and _as_int(r.get("m2_v2_pass")) == 1})
    LOG.info(
        "stage_v2_reglyco_and_finalize DONE: total=%d promoted=%d passing=%d unique_pass_bbs=%d",
        len(enriched), len(promoted), n_pass, n_bb,
    )
    return 0


def cmd_stage_report(args: argparse.Namespace) -> int:
    """Aggregate timings, A/B stats, Step-25 decision, summary tables, and Argon audit JSONs."""
    run = Path(args.run)

    def _load_json(p: Path) -> Any:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def _load_tsv(p: Path) -> list[dict[str, str]]:
        return gb.read_tsv(p) if p.exists() else []

    audits: dict[str, Any] = {}
    for aj in sorted((run / "logs").glob("audit_*.json")):
        audits[aj.stem] = _load_json(aj)

    summ = _load_tsv(run / "m2_v2_summary.tsv")
    prom = _load_tsv(run / "m2_v2_promoted.tsv")
    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_dir": str(run),
        "timings": _load_tsv(run / "timings.tsv"),
        "v2b_ab_summary": _load_json(run / "v2b" / "m2_v2b_ab_summary.json"),
        "v2b_seed2": _load_json(run / "v2b" / "seed2.json"),
        "v2a_step25_decision": _load_json(run / "v2a" / "step25_decision.json"),
        "counts": {
            "v2b_gates": len(_load_tsv(run / "v2b" / "m2_v2b_gates.tsv")),
            "v2b_triage": len(_load_tsv(run / "v2b" / "m2_v2b_triage.tsv")),
            "v2a_summary": len(summ),
            "v2a_promoted": len(prom),
            "v2a_passing": sum(1 for r in prom if _as_int(r.get("is_ctl")) != 1 and _as_int(r.get("m2_v2_pass")) == 1),
            "v2a_unique_passing_bbs": len(
                {str(r.get("parent_backbone_id") or "") for r in prom if _as_int(r.get("is_ctl")) != 1 and _as_int(r.get("m2_v2_pass")) == 1}
            ),
        },
        "argon_audits": audits,
    }
    out_p = run / "m2_v2_report.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    LOG.info("stage_report DONE -> %s", out_p)
    return 0


# ---------------- CLI ----------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Wave 10 Track A-v2 M2 Recovery Pipeline (Step A-v2b -> Step A-v2a).")
    ap.add_argument("--dry-check", action="store_true", help="CPU-only verification of configs, tokens, seeds, and controls.")
    ap.add_argument("--run", default=DEFAULT_RUN_DIR)
    ap.add_argument("--prev-run", default=DEFAULT_PREV_RUN_DIR)
    ap.add_argument("--full-bare-cif", default=DEFAULT_FULL_BARE_CIF)
    ap.add_argument("--full-bare-json", default=DEFAULT_FULL_BARE_JSON)
    ap.add_argument("--arm2-a3g3f-cif", default=DEFAULT_ARM2_CIF)
    ap.add_argument("--arm2-msa-json", default=DEFAULT_ARM2_MSA_JSON)
    ap.add_argument("--jax-cache-dir", default=DEFAULT_JAX_CACHE)
    ap.add_argument("--cav1-seg-min", type=int, default=62)
    ap.add_argument("--cav1-seg-max", type=int, default=82)
    ap.add_argument("--v2b-replicates-per-arm", type=int, default=12)
    ap.add_argument("--v2b-batch-size", type=int, default=2)
    ap.add_argument("--v2b-seed", type=int, default=3101)
    ap.add_argument("--v2b-max-bbs", type=int, default=6)
    ap.add_argument("--min-sushi4-bsa", type=float, default=1100.0)
    ap.add_argument("--v2a-steps", type=int, default=25)
    ap.add_argument("--v2a-resume-steps", type=int, default=45)
    ap.add_argument("--rfd4-dir", default=DEFAULT_RFD4_DIR)
    ap.add_argument("--rfd4-gen", default=DEFAULT_RFD4_GEN)
    ap.add_argument("--rfd4-data", default=DEFAULT_RFD4_DATA)
    ap.add_argument("--mpnn-py", default=DEFAULT_MPNN_PY)
    ap.add_argument("--mpnn-dir", default=DEFAULT_MPNN_DIR)
    ap.add_argument("--sol-mpnn-ckpt", default=DEFAULT_SOL_MPNN_CKPT)
    ap.add_argument("--sc-mpnn-ckpt", default=DEFAULT_SC_MPNN_CKPT)
    ap.add_argument("--reglyco-bin", default=DEFAULT_REGLYCO_BIN)
    ap.add_argument("--reglyco-glycans", default=DEFAULT_REGLYCO_GLYCANS)
    ap.add_argument("--reglyco-cache", default=DEFAULT_REGLYCO_CACHE)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument(
        "stage",
        nargs="?",
        choices=[
            "stage_v2b_gen_mpnn",
            "stage_v2b_triage",
            "stage_v2a_hall_val",
            "stage_v2_reglyco_and_finalize",
            "stage_report",
        ],
    )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(name)s] %(levelname)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )
    logging.Formatter.converter = time.gmtime
    args = build_parser().parse_args(argv)
    if args.dry_check:
        return cmd_dry_check(args)
    if not args.stage:
        raise SystemExit("Provide a stage subcommand or --dry-check")
    dispatch = {
        "stage_v2b_gen_mpnn": cmd_stage_v2b_gen_mpnn,
        "stage_v2b_triage": cmd_stage_v2b_triage,
        "stage_v2a_hall_val": cmd_stage_v2a_hall_val,
        "stage_v2_reglyco_and_finalize": cmd_stage_v2_reglyco_and_finalize,
        "stage_report": cmd_stage_report,
    }
    return dispatch[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())
