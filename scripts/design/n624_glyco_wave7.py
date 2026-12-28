#!/usr/bin/env python3
"""Wave 7: Direct 215-aa `arm2 + A3G3F` AF3-Hallucination Co-Evolution from Proven `w2a_bb02` Seeds.

Implements Platinum's `MODIFY & GO` Wave 7 architecture:
  - Stage 0 (`stage0_arm2_baseline`): Extract the 4 proven `0 C / 0 P / 0 sequon` `w2a_bb02`
    sequences (`p1_lmpnn4`, `p2_hybsol2`, `p2_hybsol3`, `p2_hybsol1`) from Wave 4 `wave4_master.tsv`,
    score all 4 directly in `215-aa arm2 + 12-sugar A3G3F` vs `215-aa arm2 + bare` using ONE shared
    `AF3HotRunner` (`512`/`384` buckets), and select top 2 seeds (biological abort ONLY if all 4
    have `arm2_a3g3f_ipTM < 0.15 AND glycan_contacts_45 < 10`).
  - Stage 1 (`stage1_arm2_af3hall`): Run ONE shared persistent `AF3HotRunner` directly on
    `215-aa arm2 + A3G3F` (`n_pos=189`, `include_bare=True`, `lazy_bare_interval=5`) across
    `2` seeds x `2` arms (`7A_lmpnn` + `7B_carb`) x `90` steps = `4` resumable trajectories with:
      * Scoped `Sushi4` alignment & contact range (`align_res_range=[139, 201]`, `sushi4_res_range=[139, 201]`)
      * AF3-native CTLD repulsion (`ctld_res_range=[1, 129]`, `w_arm2_ctld=0.05`, `w_arm2_ctld_trigger=0.25`)
      * NO rigid Kabsch CTLD (`ctld_clash_ref_cif=None`, `ctld_clash_weight=0.0`)
      * `w1=2.0, w2=1.2, w3=1.5, w4=0.05, w5=0.05, w_gc=0.25, w_ns=0.25, w_cp=0.25, w_plddt=0.40, w_stereo=0.0`
      * Strict checkpoint harvest: up to `2` distinct checkpoints per trajectory (`hamming >= 4`,
        `0 C / 0 P / 0 sequon`, strictly `bare_evaluated == True` AND `arm2_ctld_contacts == 0`).
  - Stage 2 Split Validation (`stage2a` -> `stage2b` -> `stage2_report`):
      * Stage 2A (`<= 16` designs = `<= 8` direct + `<= 8` exterior `SolubleMPNN` freezing `<= 6.0 A`
        pocket with `max_hydropatch <= 5`): AF3 `arm2 + A3G3F`, `arm2 + bare`, `arm2 + A1G0F` + CPU `ReGlyco`.
      * Stage 2B Finalists (`Top <= 6` passing `arm2_ctld_contacts == 0`, `glycan_contacts_45 >= 15`,
        `delta_vs_bare >= +0.15`, ordered by `arm2_a3g3f_ipTM + glyco_ipSAE_total + delta_vs_bare`):
        AF3 `N523 + A3G3F`, `N767 + A3G3F`, `arm2 + A3G0F`, `monomer`, `N-His6` & `C-His6` on
        `arm2 + A3G3F`, plus GPU `tmol` + Python `SC` + `post_relax_ring_pucker_ok` +
        `post_relax_stereo_ok` (logging exact sub-failure details from `check_glycan_stereochemistry`).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

DESIGN_DIR = Path(__file__).resolve().parent
HALL_DIR = DESIGN_DIR.parent / "hallucination"
REPO_ROOT = DESIGN_DIR.parent.parent
for _p in (str(DESIGN_DIR), str(HALL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import n624_glyco_bench as gb  # noqa: E402
import n624_glyco_mc2 as mc2  # noqa: E402
import n624_glyco_phase1 as p1  # noqa: E402
import n624_glyco_wave3 as w3  # noqa: E402
import n624_glyco_wave4 as w4  # noqa: E402
import n624_glyco_wave5 as w5  # noqa: E402
import n624_glyco_wave6 as w6  # noqa: E402

LOG = logging.getLogger("n624_glyco_wave7")

ARM2_LEN = 215
ARM2_N624_POS = 189
ARM2_S4_RANGE = (139, 201)
ARM2_CTLD_RANGE = (1, 129)
A3G3F_N_SUGARS = 12
WAVE7_BUCKETS: tuple[int, ...] = (256, 384, 512, 768, 1024, 1536, 2048)

DEFAULT_MSA_JSON = "<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3_msa_cache/msa_full/msa_full_data.json"
DEFAULT_TMP_ROOT = "<DATA_ROOT>/tmp"
DEFAULT_JAX_CACHE = "<DATA_ROOT>/tmp/jax_cache_af3"
DEFAULT_MPNN_DIR = "<DATA_ROOT>/pd/tools/LigandMPNN"
DEFAULT_MPNN_PY = "<DATA_ROOT>/miniforge3/envs/mpnn/bin/python"
DEFAULT_LIG_MPNN_CKPT = "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_v_32_010_25.pt"
DEFAULT_WAVE4_MASTER = str(REPO_ROOT / "glyco_binders" / "results" / "wave4_arm2_rfd4" / "wave4_master.tsv")

W2A_SEED_SPECS: tuple[tuple[str, str, int], ...] = (
    ("p1_lmpnn4", "w2a_bb02_hybsol1_cand01_p1_lmpnn4", 2),
    ("p2_hybsol2", "w2a_bb02_hybsol1_cand01_p1_lmpnn4_p2_hybsol2", 1),
    ("p2_hybsol3", "w2a_bb02_hybsol1_cand01_p1_lmpnn4_p2_hybsol3", 0),
    ("p2_hybsol1", "w2a_bb02_hybsol1_cand01_p1_lmpnn4_p2_hybsol1", 0),
)

WAVE7_ARMS: tuple[dict[str, Any], ...] = (
    {
        "arm": "7A_lmpnn",
        "mutation_method": "ligand_mpnn_biased",
        "mutation_rate": "3-1",
        "mpnn_refresh_interval": 5,
        "mpnn_temp": 0.3,
        "blosum_temp": 1.0,
    },
    {
        "arm": "7B_carb",
        "mutation_method": "carb_blosum",
        "mutation_rate": "2-1",
        "mpnn_refresh_interval": 5,
        "mpnn_temp": 0.3,
        "blosum_temp": 1.0,
    },
)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _hamming_distance(seq_a: str, seq_b: str) -> int:
    if len(seq_a) != len(seq_b):
        return max(len(seq_a), len(seq_b))
    return sum(1 for a, b in zip(seq_a, seq_b) if a != b)


def _ensure_arm2_fasta(run: Path, out_dir: Path, arm2_fasta_arg: str = "") -> tuple[Path, str]:
    """Resolve or write the canonical 215-aa `arm2_436_650.fasta` and return `(path, seq)`."""
    if arm2_fasta_arg and Path(arm2_fasta_arg).exists():
        fa_p = Path(arm2_fasta_arg)
        seq = "".join(
            ln.strip()
            for ln in fa_p.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith(">")
        ).upper()
        if len(seq) != ARM2_LEN:
            raise ValueError(f"Expected {ARM2_LEN}-aa arm2 FASTA at {fa_p}, got {len(seq)} aa")
        return fa_p, seq

    seq = w4._read_arm2_seq(run)
    if len(seq) != ARM2_LEN:
        raise ValueError(f"Expected {ARM2_LEN}-aa arm2 sequence from {run}, got {len(seq)} aa")
    fa_p = run / "targets" / "arm2_436_650.fasta"
    if not fa_p.exists():
        fa_p = out_dir / "inputs" / "arm2_436_650.fasta"
        fa_p.parent.mkdir(parents=True, exist_ok=True)
        fa_p.write_text(f">arm2_436_650\n{seq}\n", encoding="utf-8")
    return fa_p, seq


def _stereo_failure_reasons(stereo: Mapping[str, Any]) -> str:
    """Format exact sub-failure details from `gb.check_glycan_stereochemistry` when stereo fails."""
    if int(stereo.get("glyco_stereo_ok") or 0) == 1:
        return ""
    reasons = [str(x) for x in (stereo.get("reasons") or []) if str(x).strip()]
    if reasons:
        return ";".join(reasons)
    sub_flags: list[str] = []
    for k in ("n_sugars_ok", "o1_leak_ok", "angle_ok", "cp_pucker_ok", "anomer_ok", "bonds_ok"):
        if k in stereo and not bool(stereo[k]):
            sub_flags.append(f"{k}=False")
    return ";".join(sub_flags) if sub_flags else "unknown_stereo_fail"


# ---------------- Stage 0: Proven `w2a_bb02` 215-aa `arm2 + A3G3F` Baseline ----------------
def load_w2a_seed_candidates(wave4_master_tsv: Path) -> list[dict[str, Any]]:
    """Extract the 4 proven `0 Cys / 0 Pro / 0 sequon` `w2a_bb02` seeds from `wave4_master.tsv`."""
    if not wave4_master_tsv.exists():
        raise FileNotFoundError(f"Missing Wave 4 master TSV: {wave4_master_tsv}")
    rows = gb.read_tsv(wave4_master_tsv)
    by_id = {str(r.get("design_id") or "").strip(): r for r in rows}

    seeds: list[dict[str, Any]] = []
    for short_id, full_id, pref_prio in W2A_SEED_SPECS:
        row = by_id.get(full_id)
        if row is None:
            raise ValueError(f"Required Wave 4 w2a_bb02 seed {full_id!r} missing from {wave4_master_tsv}")
        seq = str(row.get("sequence") or "").strip().upper()
        if not seq:
            raise ValueError(f"Empty sequence for {full_id!r} in {wave4_master_tsv}")
        cys = seq.count("C")
        pro = seq.count("P")
        seq_cnt = len(gb.SEQUON_LOOKAHEAD_RE.findall(seq))
        if cys != 0 or pro != 0 or seq_cnt != 0:
            raise ValueError(
                f"Seed {full_id} violates 0 Cys / 0 Pro / 0 sequon: C={cys}, P={pro}, seq={seq_cnt}"
            )
        seeds.append(
            {
                "seed_id": short_id,
                "source_design_id": full_id,
                "source_backbone": str(row.get("source_backbone") or "w2a_bb02"),
                "preferred_priority": pref_prio,
                "binder_len": len(seq),
                "sequence": seq,
                "cys_cnt": 0,
                "pro_cnt": 0,
                "sequon_cnt": 0,
                "wave4_ref_cif": str(row.get("holo_struct") or "").strip(),
            }
        )
    return seeds


def select_stage0_top_seeds(
    baseline_rows: Sequence[Mapping[str, Any]],
    *,
    n_seeds: int = 2,
) -> tuple[list[dict[str, Any]], bool]:
    """Select top `n_seeds` Wave 7 seeds and return `(selected, biological_abort)`.

    Biological abort triggers ONLY if ALL 4 candidates have
    `arm2_a3g3f_ipTM < 0.15 AND glycan_contacts_45 < 10`.
    """
    if not baseline_rows:
        return [], True

    all_dead = all(
        (float(r["arm2_a3g3f_ipTM"]) < 0.15 and int(r["glycan_contacts_45"]) < 10)
        for r in baseline_rows
    )
    if all_dead:
        return [], True

    def _rank_key(r: Mapping[str, Any]) -> tuple[Any, ...]:
        ctld_c = int(r["arm2_ctld_contacts"])
        c45 = int(r["glycan_contacts_45"])
        ns = int(r["nonstem_sugars_hit"])
        d_iptm = float(r["arm2_a3g3f_ipTM"]) - float(r["arm2_bare_ipTM"])
        strict_ok = int(ctld_c == 0 and c45 >= 20 and ns >= 3)
        ctld_zero = int(ctld_c == 0)
        # 0.02-width delta bucket allows preferred tie-break (`p1_lmpnn4`, `p2_hybsol2`) when scores are close,
        # while any >= 0.02 margin strictly wins on `arm2_a3g3f_ipTM - arm2_bare_ipTM`.
        delta_bucket = int(round(d_iptm / 0.02))
        pref_prio = int(r.get("preferred_priority", 0))
        return (strict_ok, ctld_zero, delta_bucket, pref_prio, d_iptm, float(r["arm2_a3g3f_ipTM"]))

    ranked = sorted([dict(r) for r in baseline_rows], key=_rank_key, reverse=True)
    selected: list[dict[str, Any]] = []
    seen_seqs: set[str] = set()
    for rec in ranked:
        seq = str(rec["sequence"]).strip().upper()
        if seq in seen_seqs:
            continue
        seen_seqs.add(seq)
        w4_ref = str(rec.get("wave4_ref_cif") or "").strip()
        s0_cif = str(rec.get("stage0_a3g3f_cif") or "").strip()
        ref_cif = w4_ref if (w4_ref and Path(w4_ref).exists()) else s0_cif
        selected.append(
            {
                "seed_id": str(rec["seed_id"]),
                "source_design_id": str(rec["source_design_id"]),
                "source_backbone": str(rec["source_backbone"]),
                "target_glycoform": "A3G3F",
                "binder_len": int(rec["binder_len"]),
                "sequence": seq,
                "cys_cnt": 0,
                "pro_cnt": 0,
                "sequon_cnt": 0,
                "ref_cif": ref_cif,
                "wave4_ref_cif": w4_ref,
                "stage0_a3g3f_cif": s0_cif,
                "arm2_a3g3f_ipTM": rec["arm2_a3g3f_ipTM"],
                "arm2_bare_ipTM": rec["arm2_bare_ipTM"],
                "delta_vs_bare": rec["delta_vs_bare"],
                "glyco_ipSAE_total": rec["glyco_ipSAE_total"],
                "glycan_contacts_45": rec["glycan_contacts_45"],
                "nonstem_sugars_hit": rec["nonstem_sugars_hit"],
                "arm2_ctld_contacts": rec["arm2_ctld_contacts"],
                "glyco_ring_pucker_ok": rec["glyco_ring_pucker_ok"],
            }
        )
        if len(selected) >= int(n_seeds):
            break
    return selected, False


def run_stage0_arm2_baseline(
    *,
    run: Path,
    out_dir: Path,
    wave4_master_tsv: Path,
    msa_json: Path | None,
    arm2_fasta: str = "",
    n_seeds: int = 2,
    tmp_root: str = DEFAULT_TMP_ROOT,
    jax_cache_dir: str = DEFAULT_JAX_CACHE,
    runner: Any | None = None,
) -> dict[str, Any]:
    """Score all 4 proven `w2a_bb02` seeds directly in `215-aa arm2 + A3G3F` vs `arm2 + bare`."""
    from af3_hall import config as hall_cfg
    from af3_hall import predictor as hall_pred
    from af3_hall import structure as hall_struct

    out_dir.mkdir(parents=True, exist_ok=True)
    _, arm2_seq = _ensure_arm2_fasta(run, out_dir, arm2_fasta)
    seed_cands = load_w2a_seed_candidates(wave4_master_tsv)

    msa_opt = str(msa_json) if (msa_json is not None and Path(msa_json).exists()) else None
    states = hall_cfg.build_glyco_delta_states(
        target_seq=arm2_seq,
        anchor_res_1based=ARM2_N624_POS,
        glycoform="A3G3F",
        target_msa_json=msa_opt,
        include_bare=True,
    )
    glyco_spec = states[0]
    bare_spec = states[1]

    pred_cfg = {
        "exclude_aa": "CP",
        "forbid_sequon": True,
        "allow_init_forbidden": False,
        "target_msa_json": msa_opt,
        "buckets": list(WAVE7_BUCKETS),
        "num_recycles": 3,
        "num_diffusion_samples": 1,
        "tmp_root": tmp_root,
        "jax_cache_dir": jax_cache_dir,
    }
    pred_client = hall_pred.AF3Predictor([glyco_spec, bare_spec], pred_cfg, runner=runner)

    s0_work = out_dir / "stage0_baseline_af3"
    baseline_rows: list[dict[str, Any]] = []
    for cand in seed_cands:
        sid = str(cand["seed_id"])
        b_seq = str(cand["sequence"])
        pred_g = pred_client.predict_state(
            glyco_spec, {"B": b_seq}, seed=1, work_dir=s0_work / sid, tag=f"{sid}_arm2"
        )
        pred_b = pred_client.predict_state(
            bare_spec, {"B": b_seq}, seed=1, work_dir=s0_work / sid, tag=f"{sid}_arm2"
        )

        # Score exact 215-aa arm2 metrics using Wave 5/6/af3_hall scorers
        g_dir = pred_g.cif_path.parent
        g_stem = pred_g.cif_path.name.replace("_model.cif", "")
        g_sum_p = g_dir / f"{g_stem}_summary_confidences.json"
        g_conf_p = g_dir / f"{g_stem}_confidences.json"
        if not g_sum_p.exists():
            g_sum_p.write_text(json.dumps(pred_g.summary), encoding="utf-8")
        if not g_conf_p.exists():
            g_conf_p.write_text(json.dumps(pred_g.confidences), encoding="utf-8")

        b_dir = pred_b.cif_path.parent
        b_stem = pred_b.cif_path.name.replace("_model.cif", "")
        b_sum_p = b_dir / f"{b_stem}_summary_confidences.json"
        b_conf_p = b_dir / f"{b_stem}_confidences.json"
        if not b_sum_p.exists():
            b_sum_p.write_text(json.dumps(pred_b.summary), encoding="utf-8")
        if not b_conf_p.exists():
            b_conf_p.write_text(json.dumps(pred_b.confidences), encoding="utf-8")

        sc_g = w5.score_arm2_a3g3f_complex(
            g_sum_p, g_conf_p, pred_g.cif_path, design_s4_pdb=None, bare=False, glycoform="A3G3F"
        )
        sc_b = w5.score_arm2_a3g3f_complex(
            b_sum_p, b_conf_p, pred_b.cif_path, design_s4_pdb=None, bare=True
        )
        g_atoms = w3.parse_mmcif_heavy_atoms(pred_g.cif_path)
        nonstem_hit, mgf_hit = w6._count_nonstem_sugar_contacts(
            g_atoms, asn_res_id=ARM2_N624_POS, cutoff=4.5
        )
        ctld_c = hall_struct.count_arm2_ctld_contacts(
            pred_g.complex_coords, ctld_res_range=ARM2_CTLD_RANGE, cutoff=4.5
        )
        g_ip = float(sc_g["arm2_a3g3f_ipTM"])
        b_ip = float(sc_b["arm2_bare_ipTM"])
        g_ips = float(sc_g["glyco_ipSAE_total"])
        b_ips = float(sc_b["arm2_bare_ipSAE"])
        pl_b = w6._binder_plddt_from_conf(g_conf_p, binder_chain="B")

        baseline_rows.append(
            {
                **cand,
                "arm2_a3g3f_ipTM": f"{g_ip:.4f}",
                "arm2_bare_ipTM": f"{b_ip:.4f}",
                "delta_vs_bare": f"{(g_ip - b_ip):.4f}",
                "glyco_ipSAE_total": f"{g_ips:.4f}",
                "glyco_ipSAE_glycan": f"{float(sc_g['glyco_ipSAE_glycan']):.4f}",
                "arm2_bare_ipSAE": f"{b_ips:.4f}",
                "delta_ipSAE_vs_bare": f"{(g_ips - b_ips):.4f}",
                "binder_plddt": f"{pl_b:.2f}" if pl_b is not None else "",
                "glycan_contacts_45": int(sc_g["glycan_contacts_45"]),
                "n_sugars_contacted": int(sc_g["n_sugars_contacted"]),
                "nonstem_sugars_hit": int(nonstem_hit),
                "nonstem_man_gal_fuc_hit": int(mgf_hit),
                "glycan_hbonds_35": int(sc_g["glycan_hbonds_35"]),
                "ch_pi_contacts": int(sc_g["ch_pi_contacts"]),
                "arm2_ctld_contacts": int(ctld_c),
                "glyco_stereo_ok": int(sc_g["glyco_stereo_ok"]),
                "glyco_ring_pucker_ok": int(sc_g["glyco_ring_pucker_ok"]),
                "stage0_a3g3f_cif": str(pred_g.cif_path),
                "stage0_bare_cif": str(pred_b.cif_path),
            }
        )

    gb.write_tsv(out_dir / "stage0_w2a_a3g3f_baseline.tsv", baseline_rows)
    selected, aborted = select_stage0_top_seeds(baseline_rows, n_seeds=n_seeds)

    if aborted or not selected:
        gb.write_tsv(
            out_dir / "stage0_seeds.tsv",
            [],
            ["seed_id", "source_design_id", "source_backbone", "sequence", "ref_cif"],
        )
        summary = {
            "status": "BIOLOGICAL_ABORT",
            "reason": "all_4_w2a_seeds_below_iptm_0.15_and_c45_10",
            "n_baseline": len(baseline_rows),
            "n_seeds_selected": 0,
            "selected_seed_ids": [],
        }
        _write_json(out_dir / "stage0_summary.json", summary)
        (out_dir / ".done_stage0_abort").write_text(
            time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n", encoding="utf-8"
        )
        LOG.warning("Stage 0 BIOLOGICAL ABORT: %s", summary["reason"])
        return summary

    (out_dir / ".done_stage0_abort").unlink(missing_ok=True)
    gb.write_tsv(out_dir / "stage0_seeds.tsv", selected)
    summary = {
        "status": "OK",
        "n_baseline": len(baseline_rows),
        "n_seeds_selected": len(selected),
        "selected_seed_ids": [s["seed_id"] for s in selected],
    }
    _write_json(out_dir / "stage0_summary.json", summary)
    LOG.info(
        "stage0_arm2_baseline OK: selected top %d seeds %s",
        len(selected), summary["selected_seed_ids"],
    )
    return summary


def cmd_stage0_arm2_baseline(args: argparse.Namespace) -> int:
    run_stage0_arm2_baseline(
        run=Path(args.run),
        out_dir=Path(args.out_dir),
        wave4_master_tsv=Path(args.wave4_master),
        msa_json=Path(args.msa_json) if args.msa_json else None,
        arm2_fasta=str(args.arm2_fasta or ""),
        n_seeds=int(args.n_seeds),
        tmp_root=args.tmp_root,
        jax_cache_dir=args.jax_cache_dir,
    )
    return 0


# ---------------- Stage 1: Direct 215-aa `arm2 + A3G3F` 2-Arm `af3_hall` ----------------
def build_wave7_stage1_arm_configs(
    seed_row: Mapping[str, Any],
    *,
    stage1_dir: Path,
    arm2_fasta: Path,
    msa_json: Path | None,
    steps: int = 90,
    base_seed: int = 0,
    tmp_root: str = DEFAULT_TMP_ROOT,
    jax_cache_dir: str = DEFAULT_JAX_CACHE,
    mpnn_dir: str = DEFAULT_MPNN_DIR,
    mpnn_python: str = DEFAULT_MPNN_PY,
    mpnn_checkpoint: str = DEFAULT_LIG_MPNN_CKPT,
) -> list[dict[str, Any]]:
    """Construct exact Platinum `af3_hall` config dicts for `(7A_lmpnn, 7B_carb)` on `215-aa arm2`."""
    from af3_hall.config import load_config

    sid = str(seed_row["seed_id"]).strip()
    b_seq = str(seed_row["sequence"]).strip().upper()
    ref_raw = str(seed_row.get("ref_cif") or "").strip()
    s0_raw = str(seed_row.get("stage0_a3g3f_cif") or "").strip()
    if ref_raw and Path(ref_raw).exists():
        ref_cif = ref_raw
    elif s0_raw and Path(s0_raw).exists():
        ref_cif = s0_raw
    else:
        ref_cif = None
    msa_opt = str(msa_json) if (msa_json is not None and Path(msa_json).exists()) else None

    cfgs: list[dict[str, Any]] = []
    for arm_idx, spec in enumerate(WAVE7_ARMS):
        arm_name = str(spec["arm"])
        job_id = f"{sid}_{arm_name}"
        traj_dir = stage1_dir / "trajectories" / arm_name / sid
        cfg = load_config(None)
        cfg.update(
            {
                "name": f"wave7_{job_id}",
                "job": job_id,
                "out_dir": str(traj_dir),
                "log_dir": str(traj_dir),
                "tmp_root": tmp_root,
                "jax_cache_dir": jax_cache_dir,
                "arm": arm_name,
                "hotspot_mode": "ARM2_A3G3F_W2A_DIRECT",
                "source_backbone": str(seed_row.get("source_backbone") or "w2a_bb02"),
                "target_fasta": str(arm2_fasta),
                "target_chain": "A",
                "target_n_pos": ARM2_N624_POS,
                "target_n624_1based": ARM2_N624_POS,
                "glycoform": "A3G3F",
                "include_bare": True,
                "target_msa_json": msa_opt,
                "binder_seq": b_seq,
                "ref_cif": ref_cif,
                # CRITICAL Platinum settings: scoped Sushi4 alignment + AF3-native CTLD repulsion,
                # ZERO rigid Kabsch CTLD penalty (flexible CTLD-Sushi4 hinge!)
                "align_res_range": list(ARM2_S4_RANGE),
                "sushi4_res_range": list(ARM2_S4_RANGE),
                "ctld_res_range": list(ARM2_CTLD_RANGE),
                "ctld_clash_ref_cif": None,
                "ctld_clash_weight": 0.0,
                "w_arm2_ctld": 0.05,
                "w_arm2_ctld_trigger": 0.25,
                "backend": "in_memory",
                "num_recycles": 3,
                "num_diffusion_samples": 1,
                "flash_attention": "triton",
                "buckets": list(WAVE7_BUCKETS),
                "seed": int(base_seed) + arm_idx,
                "steps": int(steps),
                "proposals_per_step": 1,
                "T_init": 0.03,
                "half_life": 45.0,
                "temp_schedule": "exp",
                "margin": 0.0,
                "mutation_rate": str(spec["mutation_rate"]),
                "mutation_method": str(spec["mutation_method"]),
                "blosum_temp": float(spec["blosum_temp"]),
                "wf_cap_frac": 0.12,
                "mpnn_dir": mpnn_dir,
                "mpnn_python": mpnn_python,
                "mpnn_checkpoint": mpnn_checkpoint,
                "mpnn_refresh_interval": int(spec["mpnn_refresh_interval"]),
                "mpnn_temp": float(spec["mpnn_temp"]),
                "mask_mode": "interface",
                "interface_dist": 6.0,
                "p_nonint": 0.15,
                "mask_refresh_interval": 15,
                "lazy_bare_interval": 5,
                "exclude_aa": "CP",
                "forbid_sequon": True,
                "allow_init_forbidden": False,
                "save_accepted_cifs": True,
                "losses": "glyco_delta",
                "loss_weights": "1.0",
                "w1_ipsae_glyco": 2.0,
                "w2_delta_iptm": 1.2,
                "w3_delta_ipsae": 1.5,
                "w4_hbonds_glycan": 0.05,
                "w5_rmsd_core": 0.05,
                "w_glycan_contacts": 0.25,
                "w_nonstem_sugars": 0.25,
                "w_ch_pi": 0.25,
                "w_binder_plddt": 0.40,
                "w_stereo_penalty": 0.0,
                "w_rg_penalty": 0.50,
                "w_excess_sushi4": 0.03,
                "sushi4_max_contacts": 14,
                "w_forbidden_aa": 0.0,
                "export_mc2_tsv": str(traj_dir / "mc2_candidates.tsv"),
            }
        )
        cfgs.append(cfg)
    return cfgs


def harvest_wave7_checkpoints(
    traj_records: Sequence[Mapping[str, Any]],
    *,
    max_per_traj: int = 2,
    min_hamming: int = 4,
) -> list[dict[str, Any]]:
    """Harvest up to `max_per_traj` distinct clean checkpoints per trajectory.

    Strict Platinum rules:
      - `0 Cys / 0 Pro / 0 sequon`
      - `bare_evaluated == True`
      - `arm2_ctld_contacts == 0`
      - `hamming >= min_hamming` (`4`) between checkpoints selected from the same trajectory
      - Read from `best_clean_summary.json` + `steps.jsonl`.
    """
    from af3_hall.proposals import cp_count, sequon_count

    harvested: list[dict[str, Any]] = []
    for trec in traj_records:
        arm = str(trec["arm"])
        sid = str(trec["seed_id"])
        src_bb = str(trec.get("source_backbone") or "w2a_bb02")
        rdir = Path(str(trec["run_dir"]))

        pool: list[dict[str, Any]] = []

        # 1) best_clean_summary.json
        bc_sum_p = rdir / "best_clean_summary.json"
        if bc_sum_p.exists():
            bs = json.loads(bc_sum_p.read_text(encoding="utf-8"))
            seq = str(bs.get("best_sequence") or "").strip().upper()
            m = bs.get("best_metrics") or {}
            bare_ok = bool(bs.get("bare_evaluated", m.get("bare_evaluated", True)))
            ctld_c = int(bs.get("arm2_ctld_contacts", m.get("arm2_ctld_contacts", 0)))
            cif_p = Path(str((bs.get("best_cifs") or {}).get("glyco") or (rdir / "best_clean_glyco.cif")))
            if (
                seq
                and cp_count(seq) == 0
                and sequon_count(seq) == 0
                and bare_ok
                and ctld_c == 0
                and cif_p.exists()
            ):
                pool.append(
                    {
                        "step": -1,
                        "source": "best_clean",
                        "sequence": seq,
                        "stage1_J": float(bs.get("best_J", m.get("J", 0.0))),
                        "stage1_ipsae_min_glyco": float(m.get("ipsae_min_glyco", 0.0)),
                        "stage1_iptm_glyco": float(m.get("iptm_glyco", 0.0)),
                        "stage1_iptm_bare": float(m.get("iptm_bare", 0.0)),
                        "stage1_delta_iptm": float(m.get("delta_iptm", 0.0)),
                        "stage1_nonstem_sugars_hit": int(m.get("nonstem_sugars_hit", 0)),
                        "stage1_ch_pi_contacts": int(m.get("ch_pi_contacts", 0)),
                        "stage1_glycan_contacts_45": int(m.get("glycan_contacts_45", 0)),
                        "stage1_arm2_ctld_contacts": ctld_c,
                        "stage1_binder_plddt": float(m.get("binder_plddt", 0.0)),
                        "bare_evaluated": True,
                        "stage1_cif": str(cif_p),
                    }
                )

        # 2) steps.jsonl accepted steps with bare_evaluated == True and arm2_ctld_contacts == 0
        steps_p = rdir / "steps.jsonl"
        fallback_cif = rdir / "best_clean_glyco.cif"
        if not fallback_cif.exists():
            fallback_cif = rdir / "cur_glyco.cif"
        if steps_p.exists():
            for raw in steps_p.read_text(encoding="utf-8").splitlines():
                ln = raw.strip()
                if not ln:
                    continue
                rec = json.loads(ln)
                if not bool(rec.get("accepted", False)):
                    continue
                if not bool(rec.get("bare_evaluated", False)):
                    continue
                ctld_c = int(rec.get("arm2_ctld_contacts", 0))
                if ctld_c != 0:
                    continue
                seq = str(rec.get("sequence") or "").strip().upper()
                if not seq or cp_count(seq) != 0 or sequon_count(seq) != 0:
                    continue
                cif_raw = str(rec.get("glyco_cif") or "").strip()
                cif_p = Path(cif_raw) if (cif_raw and Path(cif_raw).exists()) else fallback_cif
                if not cif_p.exists():
                    continue
                pool.append(
                    {
                        "step": int(rec.get("step", 0)),
                        "source": f"step{int(rec.get('step', 0))}",
                        "sequence": seq,
                        "stage1_J": float(rec.get("J", 0.0)),
                        "stage1_ipsae_min_glyco": float(rec.get("ipsae_min_glyco", 0.0)),
                        "stage1_iptm_glyco": float(rec.get("iptm_glyco", 0.0)),
                        "stage1_iptm_bare": float(rec.get("iptm_bare", 0.0)),
                        "stage1_delta_iptm": float(rec.get("delta_iptm", 0.0)),
                        "stage1_nonstem_sugars_hit": int(rec.get("nonstem_sugars_hit", 0)),
                        "stage1_ch_pi_contacts": int(rec.get("ch_pi_contacts", 0)),
                        "stage1_glycan_contacts_45": int(rec.get("glycan_contacts_45", 0)),
                        "stage1_arm2_ctld_contacts": ctld_c,
                        "stage1_binder_plddt": float(rec.get("binder_plddt", 0.0)),
                        "bare_evaluated": True,
                        "stage1_cif": str(cif_p),
                    }
                )

        # Deduplicate exact sequences keeping highest J (and preferring best_clean on tie)
        best_by_seq: dict[str, dict[str, Any]] = {}
        for item in pool:
            s = item["sequence"]
            prev = best_by_seq.get(s)
            if prev is None or (item["stage1_J"], int(item["source"] == "best_clean")) > (
                prev["stage1_J"],
                int(prev["source"] == "best_clean"),
            ):
                best_by_seq[s] = item

        ordered = sorted(best_by_seq.values(), key=lambda x: float(x["stage1_J"]), reverse=True)
        picked_traj: list[dict[str, Any]] = []
        for item in ordered:
            if any(_hamming_distance(item["sequence"], p["sequence"]) < int(min_hamming) for p in picked_traj):
                continue
            rank_i = len(picked_traj) + 1
            ckpt_id = f"{sid}_{arm}_c{rank_i}"
            picked_traj.append(
                {
                    "checkpoint_id": ckpt_id,
                    "seed_id": sid,
                    "source_backbone": src_bb,
                    "arm": arm,
                    "ckpt_rank": rank_i,
                    "ckpt_source": item["source"],
                    "sequence": item["sequence"],
                    "cys_cnt": 0,
                    "pro_cnt": 0,
                    "sequon_cnt": 0,
                    "bare_evaluated": 1,
                    "stage1_arm2_ctld_contacts": int(item["stage1_arm2_ctld_contacts"]),
                    "stage1_J": f"{float(item['stage1_J']):.4f}",
                    "stage1_ipsae_min_glyco": f"{float(item['stage1_ipsae_min_glyco']):.4f}",
                    "stage1_iptm_glyco": f"{float(item['stage1_iptm_glyco']):.4f}",
                    "stage1_iptm_bare": f"{float(item['stage1_iptm_bare']):.4f}",
                    "stage1_delta_iptm": f"{float(item['stage1_delta_iptm']):.4f}",
                    "stage1_nonstem_sugars_hit": int(item["stage1_nonstem_sugars_hit"]),
                    "stage1_ch_pi_contacts": int(item["stage1_ch_pi_contacts"]),
                    "stage1_glycan_contacts_45": int(item["stage1_glycan_contacts_45"]),
                    "stage1_binder_plddt": f"{float(item['stage1_binder_plddt']):.4f}",
                    "stage1_cif": item["stage1_cif"],
                    "traj_dir": str(rdir),
                }
            )
            if len(picked_traj) >= int(max_per_traj):
                break
        harvested.extend(picked_traj)
    return harvested


def run_stage1_arm2_af3hall(
    *,
    run: Path,
    out_dir: Path,
    msa_json: Path | None,
    arm2_fasta: str = "",
    steps: int = 90,
    max_per_traj: int = 2,
    min_hamming: int = 4,
    base_seed: int = 0,
    tmp_root: str = DEFAULT_TMP_ROOT,
    jax_cache_dir: str = DEFAULT_JAX_CACHE,
    runner: Any | None = None,
) -> dict[str, Any]:
    """Run all Stage-1 trajectories (`2 seeds x 2 arms`) on `215-aa arm2 + A3G3F` via ONE hot runner."""
    from af3_hall import mcmc as hall_mcmc
    from af3_hall import predictor as hall_pred

    seeds_tsv = out_dir / "stage0_seeds.tsv"
    seed_rows = gb.read_tsv(seeds_tsv)
    if not seed_rows:
        raise FileNotFoundError(f"Missing or empty Stage-0 seeds TSV: {seeds_tsv}")
    arm2_fa_p, _ = _ensure_arm2_fasta(run, out_dir, arm2_fasta)

    stage1_dir = out_dir / "stage1"
    markers_dir = stage1_dir / "markers"
    markers_dir.mkdir(parents=True, exist_ok=True)

    all_cfgs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for s_idx, srow in enumerate(seed_rows):
        cfgs = build_wave7_stage1_arm_configs(
            srow,
            stage1_dir=stage1_dir,
            arm2_fasta=arm2_fa_p,
            msa_json=msa_json,
            steps=steps,
            base_seed=int(base_seed) + s_idx * 10,
            tmp_root=tmp_root,
            jax_cache_dir=jax_cache_dir,
        )
        for c in cfgs:
            all_cfgs.append((srow, c))

    shared_runner = runner
    need_run = any(
        not (
            (markers_dir / f".done_traj_{cfg['arm']}_{srow['seed_id']}").exists()
            and (Path(cfg["out_dir"]) / "best_summary.json").exists()
        )
        for srow, cfg in all_cfgs
    )
    if need_run and shared_runner is None:
        shared_runner = hall_pred.AF3HotRunner(
            jax_cache_dir=jax_cache_dir,
            num_recycles=3,
            num_diffusion_samples=1,
            flash_attention="triton",
            buckets=WAVE7_BUCKETS,
        )

    traj_records: list[dict[str, Any]] = []
    for srow, cfg in all_cfgs:
        sid = str(srow["seed_id"])
        arm = str(cfg["arm"])
        rdir = Path(cfg["out_dir"])
        marker = markers_dir / f".done_traj_{arm}_{sid}"
        t0 = time.time()
        if marker.exists() and (rdir / "best_summary.json").exists():
            LOG.info("Stage 1 SKIP %s_%s (%s exists)", arm, sid, marker.name)
            wall_s = 0.0
        else:
            hall_mcmc.run(cfg, runner=shared_runner)
            wall_s = time.time() - t0
            marker.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n", encoding="utf-8")

        bs = json.loads((rdir / "best_summary.json").read_text(encoding="utf-8"))
        bc_seq = bs.get("best_clean_sequence")
        bm = bs.get("best_clean_metrics") or bs.get("best_metrics") or {}
        traj_records.append(
            {
                "arm": arm,
                "seed_id": sid,
                "source_backbone": str(srow.get("source_backbone") or "w2a_bb02"),
                "run_dir": str(rdir),
                "has_clean": int(bool(bc_seq)),
                "best_J": round(float(bs.get("best_clean_J") if bc_seq else bs.get("best_J", 0.0)), 4),
                "ipsae_min_glyco": round(float(bm.get("ipsae_min_glyco", 0.0)), 4),
                "iptm_glyco": round(float(bm.get("iptm_glyco", 0.0)), 4),
                "delta_iptm": round(float(bm.get("delta_iptm", 0.0)), 4),
                "nonstem_sugars_hit": int(bm.get("nonstem_sugars_hit", 0)),
                "ch_pi_contacts": int(bm.get("ch_pi_contacts", 0)),
                "arm2_ctld_contacts": int(bm.get("arm2_ctld_contacts", 0)),
                "wall_s": round(wall_s, 2),
            }
        )

    candidates = harvest_wave7_checkpoints(
        traj_records, max_per_traj=max_per_traj, min_hamming=min_hamming
    )
    cand_cols = [
        "checkpoint_id", "seed_id", "source_backbone", "arm", "ckpt_rank", "ckpt_source",
        "sequence", "cys_cnt", "pro_cnt", "sequon_cnt", "bare_evaluated",
        "stage1_arm2_ctld_contacts", "stage1_J", "stage1_ipsae_min_glyco",
        "stage1_iptm_glyco", "stage1_iptm_bare", "stage1_delta_iptm",
        "stage1_nonstem_sugars_hit", "stage1_ch_pi_contacts", "stage1_glycan_contacts_45",
        "stage1_binder_plddt", "stage1_cif", "traj_dir",
    ]
    gb.write_tsv(stage1_dir / "stage1_candidates.tsv", candidates, cand_cols if not candidates else None)

    arm_rows: list[dict[str, Any]] = []
    for spec in WAVE7_ARMS:
        arm = str(spec["arm"])
        sub = [t for t in traj_records if t["arm"] == arm]
        n = max(1, len(sub))
        arm_rows.append(
            {
                "arm": arm,
                "n_trajectories": len(sub),
                "n_clean": sum(int(t["has_clean"]) for t in sub),
                "n_harvested": sum(1 for c in candidates if c["arm"] == arm),
                "mean_best_J": round(sum(float(t["best_J"]) for t in sub) / n, 4),
                "mean_iptm_glyco": round(sum(float(t["iptm_glyco"]) for t in sub) / n, 4),
                "mean_ipsae_min_glyco": round(sum(float(t["ipsae_min_glyco"]) for t in sub) / n, 4),
                "mean_delta_iptm": round(sum(float(t["delta_iptm"]) for t in sub) / n, 4),
                "mean_nonstem_sugars_hit": round(sum(int(t["nonstem_sugars_hit"]) for t in sub) / n, 2),
                "mean_ch_pi_contacts": round(sum(int(t["ch_pi_contacts"]) for t in sub) / n, 2),
                "mean_arm2_ctld_contacts": round(sum(int(t["arm2_ctld_contacts"]) for t in sub) / n, 2),
                "total_wall_s": round(sum(float(t["wall_s"]) for t in sub), 2),
            }
        )
    gb.write_tsv(stage1_dir / "stage1_arm_summary.tsv", arm_rows)
    return {
        "n_trajectories": len(traj_records),
        "n_candidates": len(candidates),
        "arms": arm_rows,
    }


def cmd_stage1_arm2_af3hall(args: argparse.Namespace) -> int:
    res = run_stage1_arm2_af3hall(
        run=Path(args.run),
        out_dir=Path(args.out_dir),
        msa_json=Path(args.msa_json) if args.msa_json else None,
        arm2_fasta=str(args.arm2_fasta or ""),
        steps=int(args.steps),
        max_per_traj=int(args.max_per_traj),
        min_hamming=int(args.min_hamming),
        base_seed=int(args.seed),
        tmp_root=args.tmp_root,
        jax_cache_dir=args.jax_cache_dir,
    )
    LOG.info("stage1_arm2_af3hall DONE: %s", res)
    return 0


# ---------------- Stage 2A: Exterior SolubleMPNN + arm2 (A3G3F, bare, A1G0F) + ReGlyco ----------------
def cmd_stage2a_prep(args: argparse.Namespace) -> int:
    """Freeze `<= 6.0 A` evolved pocket, redesign exterior via SolubleMPNN (`max_hydropatch <= 5`), prep Stage-2A AF3."""
    run = Path(args.run)
    out_dir = Path(args.out_dir)
    s2_dir = out_dir / "stage2"
    s2_dir.mkdir(parents=True, exist_ok=True)

    _, arm2_seq = _ensure_arm2_fasta(run, out_dir, str(getattr(args, "arm2_fasta", "") or ""))
    msa_json = Path(args.msa_json)
    msa_opt = msa_json if msa_json.exists() else None
    cands = gb.read_tsv(out_dir / "stage1" / "stage1_candidates.tsv")

    pdbs_dir = s2_dir / "pdbs"
    s4_dir = s2_dir / "s4_design_pdbs"
    mpnn_dir = s2_dir / "solmpnn"

    design_rows: list[dict[str, Any]] = []
    for crow in cands:
        cid = str(crow["checkpoint_id"])
        arm = str(crow["arm"])
        sid = str(crow["seed_id"])
        src_bb = str(crow.get("source_backbone") or "w2a_bb02")
        cif_path = Path(str(crow["stage1_cif"]))
        if not cif_path.exists():
            LOG.warning("stage2a_prep skipping %s: missing %s", cid, cif_path)
            continue

        direct_seq = str(crow["sequence"]).strip().upper()
        if direct_seq.count("C") != 0 or direct_seq.count("P") != 0 or gb.SEQUON_LOOKAHEAD_RE.search(direct_seq):
            raise ValueError(f"stage2a_prep dirty checkpoint {cid}: {direct_seq}")

        pdb_path = pdbs_dir / f"{cid}.pdb"
        s4_pdb_path = s4_dir / f"{cid}.pdb"
        _, bnd_len = w6._write_s4neck_complex_pdb(cif_path, pdb_path, s4_crop_pdb=s4_pdb_path)
        pocket = mc2.pocket_res_1based_from_pdb(pdb_path, cutoff=float(args.interface_dist))
        exterior = [i for i in range(1, bnd_len + 1) if i not in pocket]

        base_meta = {
            "campaign_id": "N624-G01",
            "cycle": "wave7_arm2_af3hall",
            "arm": arm,
            "seed_id": sid,
            "checkpoint_id": cid,
            "target_glycoform": "A3G3F",
            "source_backbone": src_bb,
            "binder_len": bnd_len,
            "n_pocket_frozen": len(pocket),
            "n_exterior_redesign": len(exterior),
            "design_struct": str(s4_pdb_path),
            "complex_pdb": str(pdb_path),
            "stage1_J": crow.get("stage1_J", ""),
            "stage1_ipsae_min_glyco": crow.get("stage1_ipsae_min_glyco", ""),
            "stage1_iptm_glyco": crow.get("stage1_iptm_glyco", ""),
            "stage1_delta_iptm": crow.get("stage1_delta_iptm", ""),
            "stage1_nonstem_sugars_hit": crow.get("stage1_nonstem_sugars_hit", ""),
            "stage1_ch_pi_contacts": crow.get("stage1_ch_pi_contacts", ""),
            "stage1_glycan_contacts_45": crow.get("stage1_glycan_contacts_45", ""),
            "stage1_arm2_ctld_contacts": crow.get("stage1_arm2_ctld_contacts", ""),
            "n_predicted_structures": 0,
        }

        # 1) Direct af3_hall checkpoint
        v_dir = gb.validate_glyco_binder_seq(direct_seq, "ligandmpnn")
        design_rows.append(
            {
                **base_meta,
                "design_id": f"{cid}_direct",
                "sequence_track": "af3_hall",
                "variant_type": "direct",
                "sequence": direct_seq,
                "cys_cnt": 0,
                "pro_cnt": 0,
                "sequon_cnt": 0,
                "max_hydropatch": int(v_dir.get("max_hydropatch", 0)),
                "mpnn_mode": "direct_af3hall",
            }
        )

        # 2) Exterior SolubleMPNN redesign (`T=0.15`, `--omit_AA CP`, sequon rescue, `max_hydropatch <= 5`)
        if exterior:
            pres_pdb = mpnn_dir / f"{cid}_pocket_preserved.pdb"
            mc2.prepare_pocket_preserved_pdb(
                pdb_path, pres_pdb, pocket_res_1based=pocket, new_seq=direct_seq
            )
            seen: set[str] = {direct_seq}
            sol_kept = mc2._run_mpnn_with_sequon_rescue(
                pres_pdb,
                exterior,
                mpnn_dir / cid,
                bnd_len=bnd_len,
                seen=seen,
                target_n=1,
                model_type="soluble_mpnn",
                checkpoint=mc2.SOL_MPNN_WT,
                fixed_res_1based=sorted(pocket),
                n_samples=32,
                temperature=0.15,
            )
            for idx_s, (sol_seq, v, _, mmode) in enumerate(sol_kept, 1):
                w6._assert_clean_and_pocket_preserved(sol_seq, direct_seq, pocket, f"{cid}_solmpnn{idx_s}")
                hp = int(v.get("max_hydropatch", 0))
                if hp > 5:
                    LOG.warning("stage2a_prep skipping %s_solmpnn%d: max_hydropatch=%d > 5", cid, idx_s, hp)
                    continue
                sol_did = f"{cid}_solmpnn" if idx_s == 1 else f"{cid}_solmpnn{idx_s}"
                design_rows.append(
                    {
                        **base_meta,
                        "design_id": sol_did,
                        "sequence_track": "hybrid_solmpnn",
                        "variant_type": "solmpnn",
                        "sequence": sol_seq,
                        "cys_cnt": int(v["cys_cnt"]),
                        "pro_cnt": int(v["pro_cnt"]),
                        "sequon_cnt": int(v["sequon_cnt"]),
                        "max_hydropatch": hp,
                        "mpnn_mode": f"solmpnn_ext_{mmode}",
                    }
                )

    s2_cols = [
        "campaign_id", "cycle", "arm", "seed_id", "checkpoint_id", "target_glycoform",
        "source_backbone", "binder_len", "n_pocket_frozen", "n_exterior_redesign",
        "design_struct", "complex_pdb", "stage1_J", "stage1_ipsae_min_glyco",
        "stage1_iptm_glyco", "stage1_delta_iptm", "stage1_nonstem_sugars_hit",
        "stage1_ch_pi_contacts", "stage1_glycan_contacts_45", "stage1_arm2_ctld_contacts",
        "n_predicted_structures", "design_id", "sequence_track", "variant_type",
        "sequence", "cys_cnt", "pro_cnt", "sequon_cnt", "max_hydropatch", "mpnn_mode",
    ]
    gb.write_tsv(s2_dir / "stage2a_designs.tsv", design_rows, s2_cols if not design_rows else None)

    # Write Stage-2A AF3 JSONs (`arm2 + A3G3F`, `arm2 + bare`, `arm2 + A1G0F`)
    a3g3f_in = s2_dir / "af3_a3g3f_in"
    bare_in = s2_dir / "af3_bare_in"
    a1g0f_in = s2_dir / "af3_a1g0f_in"
    for d in (a3g3f_in, bare_in, a1g0f_in):
        d.mkdir(parents=True, exist_ok=True)

    for r in design_rows:
        did_lo = str(r["design_id"]).lower()
        b_seq = str(r["sequence"]).strip().upper()
        (a3g3f_in / f"{did_lo}.json").write_text(
            json.dumps(
                gb.build_af3_glyco_json(
                    name=did_lo,
                    target_seq=arm2_seq,
                    target_n624_1based=ARM2_N624_POS,
                    glycoform="A3G3F",
                    binder_seq=b_seq,
                    target_msa_json=msa_opt,
                    seed=1,
                )
            ),
            encoding="utf-8",
        )
        (bare_in / f"{did_lo}_bare.json").write_text(
            json.dumps(
                gb.build_af3_glyco_json(
                    name=f"{did_lo}_bare",
                    target_seq=arm2_seq,
                    target_n624_1based=ARM2_N624_POS,
                    glycoform=None,
                    binder_seq=b_seq,
                    target_msa_json=msa_opt,
                    seed=1,
                )
            ),
            encoding="utf-8",
        )
        (a1g0f_in / f"{did_lo}_a1g0f.json").write_text(
            json.dumps(
                gb.build_af3_glyco_json(
                    name=f"{did_lo}_a1g0f",
                    target_seq=arm2_seq,
                    target_n624_1based=ARM2_N624_POS,
                    glycoform="A1G0F",
                    binder_seq=b_seq,
                    target_msa_json=msa_opt,
                    seed=1,
                )
            ),
            encoding="utf-8",
        )

    LOG.info(
        "stage2a_prep prepared %d variants (%d direct + %d solmpnn) -> %s",
        len(design_rows),
        sum(1 for r in design_rows if r["variant_type"] == "direct"),
        sum(1 for r in design_rows if r["variant_type"] == "solmpnn"),
        s2_dir / "stage2a_designs.tsv",
    )
    return 0


def _run_af3_json_batches(
    pairs: Sequence[tuple[str, Path, Path]],
    *,
    jax_cache_dir: str = DEFAULT_JAX_CACHE,
    runner: Any | None = None,
) -> dict[str, int]:
    """Run AF3 across multiple `(tag, in_dir, out_dir)` JSON directories sharing ONE hot runner."""
    from af3_hall import predictor as hall_pred

    pending: list[tuple[str, Path, Path]] = []
    counts: dict[str, int] = {tag: 0 for tag, _, _ in pairs}
    for tag, in_dir, out_dir in pairs:
        out_dir.mkdir(parents=True, exist_ok=True)
        if not in_dir.exists():
            continue
        for jp in sorted(in_dir.glob("*.json")):
            stem = jp.stem
            if (out_dir / stem / f"{stem}_summary_confidences.json").exists():
                continue
            pending.append((tag, jp, out_dir))

    shared_runner = runner
    if pending and shared_runner is None:
        shared_runner = hall_pred.AF3HotRunner(
            jax_cache_dir=jax_cache_dir,
            num_recycles=3,
            num_diffusion_samples=1,
            flash_attention="triton",
            buckets=WAVE7_BUCKETS,
        )

    for tag, jp, out_dir in pending:
        payload = json.loads(jp.read_text(encoding="utf-8"))
        job_name = str(payload.get("name") or jp.stem).lower()
        shared_runner.predict_json(payload, out_dir / job_name, job_name)
        counts[tag] += 1
    return counts


def run_stage2a_af3(
    s2_dir: Path,
    *,
    jax_cache_dir: str = DEFAULT_JAX_CACHE,
    runner: Any | None = None,
) -> dict[str, int]:
    """Run Stage-2A AF3 (`arm2 + A3G3F`, `arm2 + bare`, `arm2 + A1G0F`) with one hot runner."""
    return _run_af3_json_batches(
        (
            ("a3g3f", s2_dir / "af3_a3g3f_in", s2_dir / "af3_a3g3f_out"),
            ("bare", s2_dir / "af3_bare_in", s2_dir / "af3_bare_out"),
            ("a1g0f", s2_dir / "af3_a1g0f_in", s2_dir / "af3_a1g0f_out"),
        ),
        jax_cache_dir=jax_cache_dir,
        runner=runner,
    )


def cmd_stage2a_af3(args: argparse.Namespace) -> int:
    counts = run_stage2a_af3(Path(args.out_dir) / "stage2", jax_cache_dir=args.jax_cache_dir)
    LOG.info("stage2a_af3 DONE: %s", counts)
    return 0


def cmd_stage2a_prep_reglyco(args: argparse.Namespace) -> int:
    s2_dir = Path(args.out_dir) / "stage2"
    designs = gb.read_tsv(s2_dir / "stage2a_designs.tsv")
    n_pdbs = w4._write_arm2_reglyco_pdbs_w4(designs, s2_dir / "af3_a3g3f_out", s2_dir / "reglyco_pdbs")
    LOG.info("stage2a_prep_reglyco wrote %d arm2 PDBs", n_pdbs)
    return 0


# ---------------- Stage 2B: Finalist Selection & Full Decoy / His6 / Monomer / tmol ----------------
def select_stage2b_finalists(
    stage2a_rows: Sequence[Mapping[str, Any]],
    *,
    max_finalists: int = 6,
) -> list[dict[str, Any]]:
    """Select Top `<= 6` finalists passing `arm2_ctld_contacts == 0`, `c45 >= 15`, `delta_vs_bare >= +0.15`."""
    passers: list[dict[str, Any]] = []
    for r in stage2a_rows:
        ctld = w4._as_int_opt(r.get("arm2_ctld_contacts"))
        c45 = w4._as_int_opt(r.get("glycan_contacts_45"))
        d_bare = w4._as_float_opt(r.get("delta_vs_bare"))
        a3_ip = w4._as_float_opt(r.get("arm2_a3g3f_ipTM"))
        ips = w4._as_float_opt(r.get("glyco_ipSAE_total")) or 0.0
        if ctld == 0 and c45 is not None and c45 >= 15 and d_bare is not None and d_bare >= 0.15 and a3_ip is not None:
            rec = dict(r)
            rec["stage2b_rank_score"] = f"{(a3_ip + ips + d_bare):.4f}"
            passers.append(rec)

    passers.sort(
        key=lambda x: (
            (w4._as_float_opt(x.get("arm2_a3g3f_ipTM")) or 0.0)
            + (w4._as_float_opt(x.get("glyco_ipSAE_total")) or 0.0)
            + (w4._as_float_opt(x.get("delta_vs_bare")) or -9.0),
            w4._as_int_opt(x.get("glycan_contacts_45")) or 0,
        ),
        reverse=True,
    )
    return passers[: int(max_finalists)]


def score_stage2a_designs(s2_dir: Path) -> list[dict[str, Any]]:
    """Score all Stage-2A designs on `arm2 + A3G3F`, `arm2 + bare`, `arm2 + A1G0F`, and CPU `ReGlyco`."""
    designs = gb.read_tsv(s2_dir / "stage2a_designs.tsv")
    a3_dir = s2_dir / "af3_a3g3f_out"
    bare_dir = s2_dir / "af3_bare_out"
    a1_dir = s2_dir / "af3_a1g0f_out"
    rg_map = w5.parse_reglyco_summary(s2_dir / "reglyco_out" / "scores.tsv")

    scored: list[dict[str, Any]] = []
    for base in designs:
        did = str(base["design_id"])
        did_lo = did.lower()
        seq = str(base["sequence"]).strip().upper()
        if seq.count("C") != 0 or seq.count("P") != 0 or gb.SEQUON_LOOKAHEAD_RE.search(seq):
            raise ValueError(f"Stage-2A sequence hygiene violation on {did}: {seq}")

        row: dict[str, Any] = dict(base)
        ds_p = Path(str(base["design_struct"])) if base.get("design_struct") else None

        res_a3 = gb.resolve_af3_run_files(a3_dir, did, bare=False)
        a3_ip: float | None = None
        a3_ips: float | None = None
        if res_a3 is not None:
            sc_a3 = w5.score_arm2_a3g3f_complex(
                res_a3[0], res_a3[1], res_a3[2], design_s4_pdb=ds_p, bare=False, glycoform="A3G3F"
            )
            row.update(sc_a3)
            row["holo_struct"] = str(res_a3[2])
            a3_ip = float(sc_a3["arm2_a3g3f_ipTM"])
            a3_ips = float(sc_a3["glyco_ipSAE_total"])
            row["iptm"] = f"{max(0.0, min(1.0, a3_ip)):.4f}"
            row["ipsae"] = f"{max(0.0, min(1.0, a3_ips)):.4f}"
            pl_val = w6._binder_plddt_from_conf(res_a3[1], binder_chain="B")
            row["plddt"] = f"{max(0.0, min(100.0, pl_val)):.2f}" if pl_val is not None else ""
            a3_atoms = w3.parse_mmcif_heavy_atoms(res_a3[2])
            nonstem_hit, mgf_hit = w6._count_nonstem_sugar_contacts(
                a3_atoms, asn_res_id=ARM2_N624_POS, cutoff=4.5
            )
            row["nonstem_sugars_hit"] = nonstem_hit
            row["nonstem_man_gal_fuc_hit"] = mgf_hit
        else:
            row["iptm"] = ""
            row["ipsae"] = ""
            row["plddt"] = ""

        res_b = gb.resolve_af3_run_files(bare_dir, did, bare=True)
        if res_b is not None:
            sc_b = w5.score_arm2_a3g3f_complex(res_b[0], res_b[1], res_b[2], bare=True)
            b_ip = float(sc_b["arm2_bare_ipTM"])
            b_ips = float(sc_b["arm2_bare_ipSAE"])
            row["arm2_bare_ipTM"] = f"{b_ip:.4f}"
            row["arm2_bare_ipSAE"] = f"{b_ips:.4f}"
            row["bare_nc45"] = sc_b["bare_nc45"]
            row["bare_struct"] = str(res_b[2])
            if a3_ip is not None:
                row["delta_vs_bare"] = f"{(a3_ip - b_ip):.4f}"
            if a3_ips is not None:
                row["delta_ipSAE_vs_bare"] = f"{(a3_ips - b_ips):.4f}"
        else:
            for k in ("arm2_bare_ipTM", "arm2_bare_ipSAE", "bare_nc45", "delta_vs_bare", "delta_ipSAE_vs_bare"):
                row.setdefault(k, "")

        res_a1 = gb.resolve_af3_run_files(a1_dir, f"{did_lo}_a1g0f", bare=False)
        if res_a1 is not None:
            sc_a1 = w5.score_arm2_a3g3f_complex(
                res_a1[0], res_a1[1], res_a1[2], bare=False, glycoform="A1G0F"
            )
            a1_ip = float(sc_a1["arm2_a1g0f_ipTM"])
            row["arm2_a1g0f_ipTM"] = f"{a1_ip:.4f}"
            if a3_ip is not None:
                row["delta_vs_a1g0f"] = f"{(a3_ip - a1_ip):.4f}"
        else:
            row["arm2_a1g0f_ipTM"] = ""
            row["delta_vs_a1g0f"] = ""

        rg = rg_map.get(did)
        if rg:
            g_c45 = w4._as_int_opt(row.get("glycan_contacts_45")) or 0
            row["reglyco_n_glycans"] = rg["reglyco_n_glycans"]
            row["reglyco_max_block"] = f"{rg['reglyco_max_block']:.4f}"
            row["reglyco_min_block"] = f"{rg['reglyco_min_block']:.4f}"
            row["reglyco_max_frac17"] = f"{rg['reglyco_max_frac17']:.4f}"
            row["reglyco_median_mind"] = f"{rg['reglyco_median_mind']:.4f}"
            row["reglyco_pass"] = gb.evaluate_reglyco_glycan_binder(
                rg["reglyco_max_frac17"], g_c45, max_frac17=0.30, min_contacts=8
            )
            row["reglyco_profile"] = rg["reglyco_profile"]
        else:
            for k in (
                "reglyco_n_glycans", "reglyco_max_block", "reglyco_min_block",
                "reglyco_max_frac17", "reglyco_median_mind", "reglyco_pass", "reglyco_profile",
            ):
                row.setdefault(k, "")

        scored.append(row)
    return scored


def cmd_stage2a_select_and_prep_2b(args: argparse.Namespace) -> int:
    """Score Stage 2A, select `Top <= 6` Stage-2B finalists, and prep `N523+A3G3F`, `N767+A3G3F`, `A3G0F`, `mono`, `His6`."""
    run = Path(args.run)
    out_dir = Path(args.out_dir)
    s2_dir = out_dir / "stage2"
    _, arm2_seq = _ensure_arm2_fasta(run, out_dir, str(getattr(args, "arm2_fasta", "") or ""))
    msa_json = Path(args.msa_json)
    msa_opt = msa_json if msa_json.exists() else None

    scored = score_stage2a_designs(s2_dir)
    gb.write_tsv(s2_dir / "stage2a_scored.tsv", scored, ["design_id"] if not scored else None)

    finalists = select_stage2b_finalists(scored, max_finalists=int(args.max_finalists))
    fin_cols = list(finalists[0].keys()) if finalists else ["design_id", "sequence", "arm2_a3g3f_ipTM"]
    gb.write_tsv(s2_dir / "stage2b_finalists.tsv", finalists, fin_cols)

    # Resolve N523 & N767 decoy windows from MSA JSON
    decoy_seqs: dict[str, tuple[str, int]] = {}
    if msa_opt is not None:
        for dtag, (lo, hi, n_uniprot) in mc2.DECOY_SITES.items():
            dseq = p1._extract_subseq_from_msa(msa_opt, lo, hi)
            d_npos = n_uniprot - lo + 1
            if 1 <= d_npos <= len(dseq) and dseq[d_npos - 1] == "N":
                decoy_seqs[dtag] = (dseq, d_npos)
            else:
                LOG.warning("Skipping decoy %s: pos %d is not N", dtag, d_npos)

    n523_in = s2_dir / "af3_n523_in"
    n767_in = s2_dir / "af3_n767_in"
    a3g0f_in = s2_dir / "af3_a3g0f_in"
    mono_in = s2_dir / "af3_mono_in"
    histag_in = s2_dir / "af3_histag_in"
    for d in (n523_in, n767_in, a3g0f_in, mono_in, histag_in):
        d.mkdir(parents=True, exist_ok=True)

    for r in finalists:
        did_lo = str(r["design_id"]).lower()
        b_seq = str(r["sequence"]).strip().upper()

        # 1) N523 + A3G3F & N767 + A3G3F decoys (fixed decoy glycoform A3G3F!)
        for dtag, d_dir in (("N523", n523_in), ("N767", n767_in)):
            if dtag in decoy_seqs:
                dseq, d_npos = decoy_seqs[dtag]
                jname = f"{did_lo}_decoy_{dtag.lower()}"
                (d_dir / f"{jname}.json").write_text(
                    json.dumps(
                        gb.build_af3_glyco_json(
                            name=jname,
                            target_seq=dseq,
                            target_n624_1based=d_npos,
                            glycoform="A3G3F",
                            binder_seq=b_seq,
                            target_msa_json=msa_opt,
                            seed=1,
                        )
                    ),
                    encoding="utf-8",
                )

        # 2) arm2 + A3G0F (galactose-free specificity contrast)
        (a3g0f_in / f"{did_lo}_a3g0f.json").write_text(
            json.dumps(
                gb.build_af3_glyco_json(
                    name=f"{did_lo}_a3g0f",
                    target_seq=arm2_seq,
                    target_n624_1based=ARM2_N624_POS,
                    glycoform="A3G0F",
                    binder_seq=b_seq,
                    target_msa_json=msa_opt,
                    seed=1,
                )
            ),
            encoding="utf-8",
        )

        # 3) Monomer self-fold
        jm = {
            "name": f"{did_lo}_mono",
            "modelSeeds": [1],
            "dialect": "alphafold3",
            "version": 1,
            "sequences": [
                {
                    "protein": {
                        "id": "A",
                        "sequence": b_seq,
                        "unpairedMsa": f">b\n{b_seq}\n",
                        "pairedMsa": "",
                        "templates": [],
                    }
                }
            ],
        }
        (mono_in / f"{did_lo}_mono.json").write_text(json.dumps(jm), encoding="utf-8")

        # 4) N-His6 and C-His6 on arm2 + A3G3F
        ht_vars = mc2.build_histag_variants(b_seq)
        for tname, info in ht_vars.items():
            if info["seq_ok"]:
                jname = f"{did_lo}_{tname.lower()}"
                (histag_in / f"{jname}.json").write_text(
                    json.dumps(
                        gb.build_af3_glyco_json(
                            name=jname,
                            target_seq=arm2_seq,
                            target_n624_1based=ARM2_N624_POS,
                            glycoform="A3G3F",
                            binder_seq=str(info["sequence"]),
                            target_msa_json=msa_opt,
                            seed=1,
                        )
                    ),
                    encoding="utf-8",
                )

    LOG.info(
        "stage2a_select_and_prep_2b: %d scored -> %d finalists selected for Stage 2B",
        len(scored), len(finalists),
    )
    return 0


def run_stage2b_af3(
    s2_dir: Path,
    *,
    jax_cache_dir: str = DEFAULT_JAX_CACHE,
    runner: Any | None = None,
) -> dict[str, int]:
    """Run Stage-2B AF3 (`N523+A3G3F`, `N767+A3G3F`, `A3G0F`, `monomer`, `His6`) with one hot runner."""
    return _run_af3_json_batches(
        (
            ("n523", s2_dir / "af3_n523_in", s2_dir / "af3_n523_out"),
            ("n767", s2_dir / "af3_n767_in", s2_dir / "af3_n767_out"),
            ("a3g0f", s2_dir / "af3_a3g0f_in", s2_dir / "af3_a3g0f_out"),
            ("mono", s2_dir / "af3_mono_in", s2_dir / "af3_mono_out"),
            ("histag", s2_dir / "af3_histag_in", s2_dir / "af3_histag_out"),
        ),
        jax_cache_dir=jax_cache_dir,
        runner=runner,
    )


def cmd_stage2b_af3(args: argparse.Namespace) -> int:
    counts = run_stage2b_af3(Path(args.out_dir) / "stage2", jax_cache_dir=args.jax_cache_dir)
    LOG.info("stage2b_af3 DONE: %s", counts)
    return 0


# ---------------- Stage 2 Report: Unified Wave 7 Master Table & Summary ----------------
def evaluate_wave7_go_nogo(row: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate Wave 7 finalist GO/NO-GO gates on full `215-aa arm2 + A3G3F`."""
    reasons: list[str] = []
    seq = str(row.get("sequence") or "").strip().upper()
    if seq.count("C") != 0 or seq.count("P") != 0 or gb.SEQUON_LOOKAHEAD_RE.search(seq):
        reasons.append("seq_hygiene_fail")

    ctld_c = w4._as_int_opt(row.get("arm2_ctld_contacts"))
    if ctld_c is None or ctld_c != 0:
        reasons.append("arm2_ctld_contacts!=0")

    a3_ip = w4._as_float_opt(row.get("arm2_a3g3f_ipTM"))
    if a3_ip is None or a3_ip < 0.55:
        reasons.append("arm2_a3g3f_ipTM<0.55")

    d_bare = w4._as_float_opt(row.get("delta_vs_bare"))
    if d_bare is None or d_bare < 0.20:
        reasons.append("delta_vs_bare<0.20")

    c45 = w4._as_int_opt(row.get("glycan_contacts_45"))
    if c45 is None or c45 < 15:
        reasons.append("glycan_contacts_45<15")

    nsug = w4._as_int_opt(row.get("nonstem_sugars_hit"))
    if nsug is None or nsug < 2:
        reasons.append("nonstem_sugars_hit<2")

    puck = w4._as_int_opt(row.get("post_relax_ring_pucker_ok"))
    if puck is None:
        puck = w4._as_int_opt(row.get("glyco_ring_pucker_ok"))
    if puck != 1:
        reasons.append("ring_pucker_ok!=1")

    for dcol in ("decoy_n523_iptm", "decoy_n767_iptm"):
        dv = w4._as_float_opt(row.get(dcol))
        if dv is not None and dv > 0.35:
            reasons.append(f"{dcol}>0.35")

    rg_f17 = w4._as_float_opt(row.get("reglyco_max_frac17"))
    if rg_f17 is not None and rg_f17 > 0.30:
        reasons.append("reglyco_max_frac17>0.30")

    return {"go_nogo_pass": int(len(reasons) == 0), "go_nogo_reasons": reasons}


def cmd_stage2_report(args: argparse.Namespace) -> int:
    """Merge Stage 0/1/2A/2B, decoys, His6, monomer, ReGlyco, tmol/SC, stereo sub-failures -> `wave7_master.tsv`."""
    out_dir = Path(args.out_dir)
    s2_dir = out_dir / "stage2"

    scored_2a = (
        gb.read_tsv(s2_dir / "stage2a_scored.tsv")
        if (s2_dir / "stage2a_scored.tsv").exists()
        else score_stage2a_designs(s2_dir)
    )
    fin_rows = (
        gb.read_tsv(s2_dir / "stage2b_finalists.tsv")
        if (s2_dir / "stage2b_finalists.tsv").exists()
        else []
    )
    fin_ids = {str(r["design_id"]) for r in fin_rows if r.get("design_id")}

    a3_dir = s2_dir / "af3_a3g3f_out"
    n523_dir = s2_dir / "af3_n523_out"
    n767_dir = s2_dir / "af3_n767_out"
    a3g0f_dir = s2_dir / "af3_a3g0f_out"
    mono_dir = s2_dir / "af3_mono_out"
    ht_dir = s2_dir / "af3_histag_out"
    rel_dir = s2_dir / "tmol_relaxed"
    rel_map = (
        {r["design_id"]: r for r in gb.read_tsv(s2_dir / "tmol_scored.tsv")}
        if (s2_dir / "tmol_scored.tsv").exists()
        else {}
    )

    master: list[dict[str, Any]] = []
    for base in scored_2a:
        did = str(base["design_id"])
        did_lo = did.lower()
        seq = str(base["sequence"]).strip().upper()
        if seq.count("C") != 0 or seq.count("P") != 0 or gb.SEQUON_LOOKAHEAD_RE.search(seq):
            raise ValueError(f"wave7_master sequence hygiene violation on {did}: {seq}")

        row: dict[str, Any] = dict(base)
        row["is_finalist"] = int(did in fin_ids)
        a3_ip = w4._as_float_opt(row.get("arm2_a3g3f_ipTM"))

        # Stage-2B decoys: N523 + A3G3F and N767 + A3G3F
        for dtag, ddir in (("n523", n523_dir), ("n767", n767_dir)):
            d_res = gb.resolve_af3_run_files(ddir, f"{did_lo}_decoy_{dtag}", bare=False) if ddir.exists() else None
            if d_res is not None:
                ds = json.loads(d_res[0].read_text(encoding="utf-8"))
                dv = float(gb.extract_af3_chain_iptms(ds, bare=False)["glyco_ipTM"])
                row[f"decoy_{dtag}_iptm"] = f"{dv:.4f}"
            else:
                row[f"decoy_{dtag}_iptm"] = ""

        # arm2 + A3G0F (galactose contrast)
        res_a3g0f = gb.resolve_af3_run_files(a3g0f_dir, f"{did_lo}_a3g0f", bare=False) if a3g0f_dir.exists() else None
        if res_a3g0f is not None:
            sc_0f = w5.score_arm2_a3g3f_complex(
                res_a3g0f[0], res_a3g0f[1], res_a3g0f[2], bare=False, glycoform="A3G0F"
            )
            ip_0f = float(sc_0f.get("arm2_a3g0f_ipTM", sc_0f.get("arm2_glyco_ipTM", 0.0)))
            row["arm2_a3g0f_ipTM"] = f"{ip_0f:.4f}"
            row["delta_vs_a3g0f"] = f"{(a3_ip - ip_0f):.4f}" if a3_ip is not None else ""
        else:
            row["arm2_a3g0f_ipTM"] = ""
            row["delta_vs_a3g0f"] = ""

        # Monomer AF3
        row["mono_plddt"] = ""
        row["mono_rmsd"] = ""
        m_res = gb.resolve_af3_run_files(mono_dir, f"{did_lo}_mono", bare=False) if mono_dir.exists() else None
        if m_res is not None:
            mc = json.loads(m_res[1].read_text(encoding="utf-8"))
            pl = [float(x) for x in (mc.get("atom_plddts") or [])]
            if pl:
                mean_pl = sum(pl) / len(pl)
                row["mono_plddt"] = f"{(mean_pl * 100.0 if mean_pl <= 1.0 else mean_pl):.2f}"
            h_res = gb.resolve_af3_run_files(a3_dir, did, bare=False) if a3_dir.exists() else None
            if h_res is not None:
                m_atoms = w3.parse_mmcif_heavy_atoms(m_res[2])
                h_atoms = w3.parse_mmcif_heavy_atoms(h_res[2])
                m_ca = np.array(
                    [a["xyz"] for a in sorted([x for x in m_atoms if x["chain"] == "A" and x["atom"] == "CA"], key=lambda x: x["resnum"])],
                    dtype=np.float64,
                )
                h_ca = np.array(
                    [a["xyz"] for a in sorted([x for x in h_atoms if x["chain"] == "B" and x["atom"] == "CA"], key=lambda x: x["resnum"])],
                    dtype=np.float64,
                )
                if len(m_ca) >= 3 and len(m_ca) == len(h_ca):
                    _, _, m_rmsd = w3.kabsch_align(m_ca, h_ca)
                    row["mono_rmsd"] = f"{m_rmsd:.3f}"

        # His6 (N_his, C_his on arm2 + A3G3F)
        row["histag_n_iptm"] = ""
        row["histag_c_iptm"] = ""
        ht_vars = mc2.build_histag_variants(seq)
        ht_seq_ok = int(any(v["seq_ok"] for v in ht_vars.values()))
        row["histag_seq_ok"] = ht_seq_ok
        row["histag_pass"] = ""
        if ht_dir.exists():
            ht_vals: list[float] = []
            for ttag, col_k in (("n_his", "histag_n_iptm"), ("c_his", "histag_c_iptm")):
                h_res = gb.resolve_af3_run_files(ht_dir, f"{did_lo}_{ttag}", bare=False)
                if h_res is not None:
                    hv = float(gb.extract_af3_chain_iptms(json.loads(h_res[0].read_text(encoding="utf-8")), bare=False)["glyco_ipTM"])
                    row[col_k] = f"{hv:.4f}"
                    ht_vals.append(hv)
            if ht_vals:
                row["histag_pass"] = int(max(ht_vals) >= 0.45 and bool(ht_seq_ok))

        # GPU tmol + Python SC + post-relax stereo + ring pucker + exact sub-failure reasons
        rel = rel_map.get(did, {})
        for col in (
            "sc_python", "tmol_E_int_glyco", "tmol_E_int_bare", "delta_e_tmol",
            "biotite_dSASA", "tmol_E_per_dSASA_x100", "post_relax_stereo_ok",
        ):
            row[col] = rel.get(col, "")
        row["post_relax_ring_pucker_ok"] = ""
        row["post_relax_stereo_reasons"] = ""

        rel_cif = rel_dir / f"{did}_glyco_relaxed.cif"
        if rel_cif.exists():
            try:
                rel_atoms = w4._to_gb_atoms(w3.parse_mmcif_heavy_atoms(rel_cif))
                st_rel = gb.check_glycan_stereochemistry(
                    rel_atoms, asn_res_id=ARM2_N624_POS, expected_n_sugars=A3G3F_N_SUGARS
                )
                row["post_relax_ring_pucker_ok"] = w4.compute_glyco_ring_pucker_ok(st_rel)
                row["post_relax_stereo_ok"] = int(st_rel["glyco_stereo_ok"])
                row["post_relax_stereo_reasons"] = _stereo_failure_reasons(st_rel)
                row["glyco_ring_pucker_ok"] = row["post_relax_ring_pucker_ok"]
                row["glyco_stereo_ok"] = row["post_relax_stereo_ok"]
            except Exception as exc:
                LOG.warning("stage2_report post-relax stereo audit failed for %s: %s", did, exc)
                row["post_relax_stereo_reasons"] = f"audit_error:{exc}"
        elif row.get("holo_struct") and Path(str(row["holo_struct"])).exists():
            try:
                h_atoms = w4._to_gb_atoms(w3.parse_mmcif_heavy_atoms(Path(str(row["holo_struct"]))))
                st_unrel = gb.check_glycan_stereochemistry(
                    h_atoms, asn_res_id=ARM2_N624_POS, expected_n_sugars=A3G3F_N_SUGARS
                )
                row["post_relax_stereo_reasons"] = _stereo_failure_reasons(st_unrel)
            except Exception:
                pass

        ev = evaluate_wave7_go_nogo(row)
        row["go_nogo_pass"] = ev["go_nogo_pass"]
        row["go_nogo_reasons"] = ";".join(ev["go_nogo_reasons"]) if ev["go_nogo_reasons"] else "PASS"
        master.append(row)

    master.sort(
        key=lambda x: (
            int(x.get("go_nogo_pass") or 0),
            int(x.get("is_finalist") or 0),
            w4._as_float_opt(x.get("delta_vs_bare")) if w4._as_float_opt(x.get("delta_vs_bare")) is not None else -9.0,
            w4._as_float_opt(x.get("arm2_a3g3f_ipTM")) or 0.0,
        ),
        reverse=True,
    )

    preferred_cols = [
        "campaign_id", "cycle", "arm", "seed_id", "checkpoint_id", "variant_type", "is_finalist",
        "target_glycoform", "source_backbone", "sequence_track", "design_id",
        "binder_len", "n_pocket_frozen", "n_exterior_redesign",
        "iptm", "ipsae", "plddt",
        "arm2_a3g3f_ipTM", "arm2_bare_ipTM", "delta_vs_bare",
        "arm2_a1g0f_ipTM", "delta_vs_a1g0f",
        "arm2_a3g0f_ipTM", "delta_vs_a3g0f",
        "decoy_n523_iptm", "decoy_n767_iptm",
        "glyco_ipSAE_total", "glyco_ipSAE_glycan", "arm2_bare_ipSAE", "delta_ipSAE_vs_bare",
        "sushi4_aligned_core_rmsd",
        "glycan_contacts_45", "n_sugars_contacted", "nonstem_sugars_hit", "nonstem_man_gal_fuc_hit",
        "glycan_hbonds_35", "ch_pi_contacts",
        "gal_contacts_45", "n_gal_contacted", "gal_hbonds_35",
        "outer_branch_contacts_45", "stem_contacts_45", "branch_to_stem_ratio",
        "glycan_delta_rasa", "sushi4_rim_residues", "arm2_neck_contacts", "arm2_ctld_contacts",
        "intact_clash_ok",
        "mono_plddt", "mono_rmsd", "histag_n_iptm", "histag_c_iptm", "histag_seq_ok", "histag_pass",
        "reglyco_n_glycans", "reglyco_max_block", "reglyco_min_block",
        "reglyco_max_frac17", "reglyco_median_mind", "reglyco_pass", "reglyco_profile",
        "sc_python", "tmol_E_int_glyco", "tmol_E_int_bare", "delta_e_tmol",
        "biotite_dSASA", "tmol_E_per_dSASA_x100",
        "glyco_stereo_ok", "glyco_ring_pucker_ok",
        "post_relax_stereo_ok", "post_relax_ring_pucker_ok", "post_relax_stereo_reasons",
        "stage1_J", "stage1_ipsae_min_glyco", "stage1_iptm_glyco", "stage1_delta_iptm",
        "stage1_nonstem_sugars_hit", "stage1_ch_pi_contacts", "stage1_glycan_contacts_45",
        "stage1_arm2_ctld_contacts",
        "cys_cnt", "pro_cnt", "sequon_cnt", "max_hydropatch", "mpnn_mode",
        "go_nogo_pass", "go_nogo_reasons", "sequence",
    ]
    extra = [k for r in master for k in r if k not in preferred_cols]
    all_cols = list(dict.fromkeys(preferred_cols + extra))
    master_tsv = out_dir / "wave7_master.tsv"
    gb.write_tsv(master_tsv, master, all_cols)

    # Per-arm x variant_type stage summary
    grp_rows: list[dict[str, Any]] = []
    for spec in WAVE7_ARMS:
        arm = str(spec["arm"])
        for vtype in ("direct", "solmpnn"):
            sub = [r for r in master if r.get("arm") == arm and r.get("variant_type") == vtype]
            if not sub:
                continue
            a3_vals = [w4._as_float_opt(r.get("arm2_a3g3f_ipTM")) for r in sub]
            a3_clean = [v for v in a3_vals if v is not None]
            db_vals = [w4._as_float_opt(r.get("delta_vs_bare")) for r in sub]
            db_clean = [v for v in db_vals if v is not None]
            grp_rows.append(
                {
                    "arm": arm,
                    "variant_type": vtype,
                    "n_designs": len(sub),
                    "n_finalists": sum(int(r.get("is_finalist") or 0) for r in sub),
                    "n_go_nogo_pass": sum(int(r.get("go_nogo_pass") or 0) for r in sub),
                    "mean_arm2_a3g3f_ipTM": round(sum(a3_clean) / max(1, len(a3_clean)), 4) if a3_clean else "",
                    "mean_delta_vs_bare": round(sum(db_clean) / max(1, len(db_clean)), 4) if db_clean else "",
                }
            )
    gb.write_tsv(
        out_dir / "stage_summary.tsv",
        grp_rows,
        ["arm", "variant_type", "n_designs", "n_finalists", "n_go_nogo_pass", "mean_arm2_a3g3f_ipTM", "mean_delta_vs_bare"]
        if not grp_rows
        else None,
    )

    s0_sum = (
        json.loads((out_dir / "stage0_summary.json").read_text(encoding="utf-8"))
        if (out_dir / "stage0_summary.json").exists()
        else {}
    )
    s1_arm_rows = (
        gb.read_tsv(out_dir / "stage1" / "stage1_arm_summary.tsv")
        if (out_dir / "stage1" / "stage1_arm_summary.tsv").exists()
        else []
    )
    n_pass = sum(int(r.get("go_nogo_pass") or 0) for r in master)
    summary_payload = {
        "status": "COMPLETE",
        "biological_abort": (out_dir / ".done_stage0_abort").exists(),
        "go_nogo_decision": "GO" if n_pass >= 1 else "NO-GO",
        "n_master_designs": len(master),
        "n_finalists": len(fin_ids),
        "n_go_nogo_pass": n_pass,
        "stage0": s0_sum,
        "stage1_arms": s1_arm_rows,
        "stage2_groups": grp_rows,
        "master_tsv": str(master_tsv),
    }
    _write_json(out_dir / "wave7_summary.json", summary_payload)
    LOG.info(
        "stage2_report wrote %d rows to %s (finalists=%d, go_nogo_pass=%d, decision=%s)",
        len(master), master_tsv, len(fin_ids), n_pass, summary_payload["go_nogo_decision"],
    )
    return 0


# ---------------- CLI ----------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_s0 = sub.add_parser("stage0_arm2_baseline")
    p_s0.add_argument("--run", required=True)
    p_s0.add_argument("--out-dir", required=True)
    p_s0.add_argument("--wave4-master", default=DEFAULT_WAVE4_MASTER)
    p_s0.add_argument("--arm2-fasta", default="")
    p_s0.add_argument("--msa-json", default=DEFAULT_MSA_JSON)
    p_s0.add_argument("--n-seeds", type=int, default=2)
    p_s0.add_argument("--tmp-root", default=DEFAULT_TMP_ROOT)
    p_s0.add_argument("--jax-cache-dir", default=DEFAULT_JAX_CACHE)
    p_s0.set_defaults(func=cmd_stage0_arm2_baseline)

    p_s1 = sub.add_parser("stage1_arm2_af3hall")
    p_s1.add_argument("--run", required=True)
    p_s1.add_argument("--out-dir", required=True)
    p_s1.add_argument("--arm2-fasta", default="")
    p_s1.add_argument("--msa-json", default=DEFAULT_MSA_JSON)
    p_s1.add_argument("--steps", type=int, default=90)
    p_s1.add_argument("--max-per-traj", type=int, default=2)
    p_s1.add_argument("--min-hamming", type=int, default=4)
    p_s1.add_argument("--tmp-root", default=DEFAULT_TMP_ROOT)
    p_s1.add_argument("--jax-cache-dir", default=DEFAULT_JAX_CACHE)
    p_s1.set_defaults(func=cmd_stage1_arm2_af3hall)

    p_s2ap = sub.add_parser("stage2a_prep")
    p_s2ap.add_argument("--run", required=True)
    p_s2ap.add_argument("--out-dir", required=True)
    p_s2ap.add_argument("--arm2-fasta", default="")
    p_s2ap.add_argument("--msa-json", default=DEFAULT_MSA_JSON)
    p_s2ap.add_argument("--interface-dist", type=float, default=6.0)
    p_s2ap.set_defaults(func=cmd_stage2a_prep)

    p_s2aa = sub.add_parser("stage2a_af3")
    p_s2aa.add_argument("--out-dir", required=True)
    p_s2aa.add_argument("--jax-cache-dir", default=DEFAULT_JAX_CACHE)
    p_s2aa.set_defaults(func=cmd_stage2a_af3)

    p_s2rg = sub.add_parser("stage2a_prep_reglyco")
    p_s2rg.add_argument("--out-dir", required=True)
    p_s2rg.set_defaults(func=cmd_stage2a_prep_reglyco)

    p_s2sel = sub.add_parser("stage2a_select_and_prep_2b")
    p_s2sel.add_argument("--run", required=True)
    p_s2sel.add_argument("--out-dir", required=True)
    p_s2sel.add_argument("--arm2-fasta", default="")
    p_s2sel.add_argument("--msa-json", default=DEFAULT_MSA_JSON)
    p_s2sel.add_argument("--max-finalists", type=int, default=6)
    p_s2sel.set_defaults(func=cmd_stage2a_select_and_prep_2b)

    p_s2ba = sub.add_parser("stage2b_af3")
    p_s2ba.add_argument("--out-dir", required=True)
    p_s2ba.add_argument("--jax-cache-dir", default=DEFAULT_JAX_CACHE)
    p_s2ba.set_defaults(func=cmd_stage2b_af3)

    p_s2r = sub.add_parser("stage2_report")
    p_s2r.add_argument("--out-dir", required=True)
    p_s2r.set_defaults(func=cmd_stage2_report)

    for sp in (p_s0, p_s1, p_s2ap, p_s2aa, p_s2rg, p_s2sel, p_s2ba, p_s2r):
        sp.add_argument("--seed", type=int, default=argparse.SUPPRESS)

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)sZ [%(name)s] %(message)s",
    )
    logging.Formatter.converter = time.gmtime
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
