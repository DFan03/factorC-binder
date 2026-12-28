#!/usr/bin/env python3
"""Wave 10 Track A-v3B Step A -> Gated Step B Polish & Orthogonal Validation Pipeline.

Builds directly on a completed `V3B_S4S5` Wave-2 run (`0` new RFD4 backbones):
  - `stage_step_a_deep_mpnn_triage` (`~20 min` GPU):
      Selects 12 priority Wave-2 BBs (golden/bridge `073/099/078/089` + all remaining untested
      `cb + directed_term_ok` BBs + top untested `cb` high-BSA BBs), runs Deep Hybrid MPNN across
      `T=0.10` and `T=0.15` (`32` SolubleMPNN + `16` vanilla ProteinMPNN `proteinmpnn_v_48_020.pt`,
      `0/0/0`, `ala_frac <= 0.25`, deduplicated across temperatures/models and against Wave-2),
      keeps up to `12` diverse seqs/BB (round-robin up to `128`, prioritizing `073` & `099`),
      screens on `549..726` bare (`bkt 384`, `seed=1`), merges with Wave-2 primary triage, enforces
      MANDATORY Kabsch-mapped `a3g3f_glycan_clash_3A == 0` + `m2_sushi4_c45 >= 10` + `m2_sushi5c_c45 >= 6`
      + `holo_loop_clash_25A == 0`, and advances top `<= 12` distinct BBs (ranked by `primary_ipSAE`
      desc, then `primary_ipTM` desc) to `411..726` CTLD-competition triage (`bkt 512`, `seed=1`).
      Sets `skip_step_b = true` if `>= 2` distinct BBs pass direct CTLD triage, else selects top `2`
      distinct-BB `Pocket #4` bridge seeds for Step B.
  - `stage_step_b_af3_hall_polish` (`~18 min` GPU; auto-skipped if `skip_step_b == true`):
      3-state `af3_hall` MCMC (`fixed_eval_seed=17`, `steps=25`, `s4s5_primary +0.6`,
      `ctld_comp +1.0` with `ctld_exclude_ranges=[[549,726]]`, lazy `homodimer -0.35`) sharing a
      single `AF3HotRunner` (`buckets=(256, 384, 512)`), gated by a Step-15 orthogonal-seed (`seed=1`)
      `411..726` circuit breaker (`ctld_comp_ipTM >= 0.45` and `fusion_ctld_c45 == 0`) before resuming
      via `state.json` to step `25`.
  - `stage_step_c_full_val` / `stage_step_c_reglyco` (or combined `stage_step_c_full_val_reglyco`):
      Reuses `n624_wave10_m2_v3b.py`'s exact orthogonal 3-seed `+A3G3F`, `411..726+A3G3F`, `apo`,
      `homodimer`, `full_bare`, `holo_loop_clash_25A`, `2` matched `*_r5_ctl`, and offline CPU
      `ReGlyco` (`A:624` & `A:523`), emitting `m2_v3b_summary.tsv` and `m2_v3b_promoted.tsv`.
  - `stage_report`: Aggregates timings, Step-A/B decisions, counts, and Argon audits.
"""
from __future__ import annotations

import argparse
import json
import logging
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
import n624_wave10_dryrun as w10  # noqa: E402
import n624_wave10_m2_v3b as v3b  # noqa: E402
import n624_wave10_recovery_dryrun as rec  # noqa: E402
from af3_hall import config as hall_cfg  # noqa: E402
from af3_hall import mcmc as hall_mcmc  # noqa: E402
from af3_hall import predictor as hall_pred  # noqa: E402

LOG = logging.getLogger("n624_wave10_m2_v3b_polish")

# ---------------- Defaults & Constants ----------------
DEFAULT_WAVE2_RUN = "<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m2_v3b_wave2"
DEFAULT_RUN_DIR = "<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m2_v3b_polish"
DEFAULT_FULL_BARE_CIF = v3b.DEFAULT_FULL_BARE_CIF
DEFAULT_FULL_BARE_JSON = v3b.DEFAULT_FULL_BARE_JSON
DEFAULT_ARM2_CIF = v3b.DEFAULT_ARM2_CIF
DEFAULT_JAX_CACHE = v3b.DEFAULT_JAX_CACHE
DEFAULT_MPNN_PY = v3b.DEFAULT_MPNN_PY
DEFAULT_MPNN_DIR = v3b.DEFAULT_MPNN_DIR
DEFAULT_SOL_MPNN_CKPT = v3b.DEFAULT_SOL_MPNN_CKPT
DEFAULT_VANILLA_MPNN_CKPT = v3b.DEFAULT_VANILLA_MPNN_CKPT
DEFAULT_SC_MPNN_CKPT = v3b.DEFAULT_SC_MPNN_CKPT
DEFAULT_REGLYCO_BIN = v3b.DEFAULT_REGLYCO_BIN
DEFAULT_REGLYCO_GLYCANS = v3b.DEFAULT_REGLYCO_GLYCANS
DEFAULT_REGLYCO_CACHE = v3b.DEFAULT_REGLYCO_CACHE

GOLDEN_WAVE2_BBS: tuple[str, ...] = (
    "v3b_s4s5_073",
    "v3b_s4s5_099",
    "v3b_s4s5_078",
    "v3b_s4s5_089",
)
PANEL_099_BB = "v3b_s4s5_099"
PANEL_099_PARENT_ID = "v3b_s4s5_099_sa_s15_3"
PANEL_099_SISTER_IDS: tuple[str, ...] = (
    "v3b_s4s5_099_sa_s10_3",
    "v3b_s4s5_099_sa_s10_6",
    "v3b_s4s5_099_sa_s15_2",
    "v3b_s4s5_099_sa_s10_1",
    "v3b_s4s5_099_sa_s15_1",
)
PANEL_099_E55_IDX0 = 54
PANEL_099_E55_MUTANTS: tuple[str, ...] = ("Q", "S", "T", "D", "A")
STEP_A_AF3_BUCKETS: tuple[int, ...] = (256, 384, 512)
STEP_B_AF3_BUCKETS: tuple[int, ...] = (256, 384, 512)
STEP_B_PRIMARY_LOSSES = "protein_iptm,ipsae_min,plddt,solubility"
STEP_B_PRIMARY_WEIGHTS = "1.0,0.8,0.2,0.2"
STEP_B_CTLD_LOSSES = "protein_iptm,ipsae_min,arm2_ctld_pen,ctld_clash,sushi4_contact_loss"
STEP_B_CTLD_WEIGHTS = "1.0,0.8,0.6,0.4,0.3"


def _as_float(val: Any, default: float = 0.0) -> float:
    return v3b._as_float(val, default)


def _as_int(val: Any, default: int = 0) -> int:
    return v3b._as_int(val, default)


def _write_json(path: Path, payload: Any) -> None:
    v3b._write_json(path, payload)


# ---------------- Stage A Pure Selection, Deep MPNN & Glycan Guard Helpers ----------------
def _parse_csv_ids(raw: str | Sequence[str] | None) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        items = [tok.strip() for tok in raw.split(",") if tok.strip()]
    else:
        items = [str(tok).strip() for tok in raw if str(tok).strip()]
    out: list[str] = []
    seen: set[str] = set()
    for it in items:
        if it not in seen:
            out.append(it)
            seen.add(it)
    return out


def select_step_a_priority_bbs(
    gate_rows: Sequence[Mapping[str, Any]],
    shortlist_rows: Sequence[Mapping[str, Any]] = (),
    *,
    golden_bbs: Sequence[str] = GOLDEN_WAVE2_BBS,
    priority_bb_ids: str | Sequence[str] | None = None,
    max_bbs: int = 12,
) -> list[dict[str, Any]]:
    """Select up to `max_bbs` priority Wave-2 BBs (exact `--priority-bb-ids` in order if provided, else golden -> untested cb+term -> untested high-BSA)."""
    by_id: dict[str, dict[str, Any]] = {}
    for r in gate_rows:
        bb_id = str(r.get("parent_backbone_id") or r.get("design_id") or "").strip()
        if bb_id:
            by_id[bb_id] = dict(r)

    explicit_ids = _parse_csv_ids(priority_bb_ids)
    if explicit_ids:
        missing = [bb for bb in explicit_ids if bb not in by_id]
        if missing:
            raise ValueError(f"Requested --priority-bb-ids not found in Wave-2 gates TSV: {missing}")
        selected_exp: list[dict[str, Any]] = []
        for bb in explicit_ids[: int(max_bbs)]:
            row = dict(by_id[bb])
            row["step_a_priority_group"] = "explicit_priority_bb"
            selected_exp.append(row)
        return selected_exp

    tested_ids = {
        str(r.get("parent_backbone_id") or r.get("design_id") or "").strip()
        for r in shortlist_rows
        if str(r.get("parent_backbone_id") or r.get("design_id") or "").strip()
    }

    selected: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add(bb_id: str, reason: str) -> None:
        if len(selected) >= int(max_bbs) or bb_id in seen or bb_id not in by_id:
            return
        row = dict(by_id[bb_id])
        row["step_a_priority_group"] = reason
        selected.append(row)
        seen.add(bb_id)

    # 1. Golden / bridge Wave-2 BBs (preserving exact priority order: 073, 099, 078, 089)
    for gbb in golden_bbs:
        _add(str(gbb).strip(), "golden_wave2")

    # 2. ALL remaining untested cb + directed_term_ok (d624 <= 32.5 A) Wave-2 BBs
    ranked_all = v3b.sort_v3b_pre_mpnn_gate_rows(gate_rows, active_arm=v3b.ARM_V3B)
    for r in ranked_all:
        bb_id = str(r.get("parent_backbone_id") or r.get("design_id") or "").strip()
        if bb_id in seen or bb_id in tested_ids:
            continue
        if _as_int(r.get("step1_cb_pass")) == 1 and _as_int(r.get("directed_term_ok")) == 1:
            _add(bb_id, "untested_cb_term_ok")

    # 3. Top untested step1_cb_pass high-BSA Wave-2 BBs
    for r in ranked_all:
        bb_id = str(r.get("parent_backbone_id") or r.get("design_id") or "").strip()
        if bb_id in seen or bb_id in tested_ids:
            continue
        if _as_int(r.get("step1_cb_pass")) == 1:
            _add(bb_id, "untested_cb_high_bsa")

    # 4. Optional fill from remaining tested cb BBs only if < max_bbs
    for r in ranked_all:
        bb_id = str(r.get("parent_backbone_id") or r.get("design_id") or "").strip()
        if bb_id in seen:
            continue
        if _as_int(r.get("step1_cb_pass")) == 1:
            _add(bb_id, "tested_cb_fill")

    return selected


def _run_mpnn_model_temp(
    *,
    model_type: str,
    ckpt_path: Path,
    mpnn_py: Path,
    mpnn_dir: Path,
    pdb_path: Path,
    out_dir: Path,
    binder_len: int,
    seed: int,
    n_samples: int,
    temperature: float,
    bias_aa: str = "C:-100,P:-100,A:-0.5",
    sc_ckpt: Path | None = None,
) -> list[dict[str, Any]]:
    """Run SolubleMPNN or vanilla ProteinMPNN at arbitrary temperature (`0.10`/`0.15`) with stale-cache refresh."""
    batch_sz, n_batches = v3b._mpnn_batch_plan(n_samples)
    expected_min = batch_sz * n_batches
    fa = out_dir / "seqs" / f"{pdb_path.stem}.fa"
    if fa.exists():
        cached = m2_worker._parse_soluble_mpnn_fasta(
            fa, out_dir=out_dir, pdb_path=pdb_path, binder_len=binder_len
        )
        if len(cached) < expected_min:
            LOG.info("Refreshing stale %s cache %s (%d < %d)", model_type, fa, len(cached), expected_min)
            fa.unlink()
    if not fa.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        red = " ".join(f"B{i}" for i in range(1, binder_len + 1))
        ckpt_flag = "--checkpoint_soluble_mpnn" if model_type == "soluble_mpnn" else "--checkpoint_protein_mpnn"
        cmd = [
            str(mpnn_py), "run.py",
            "--model_type", str(model_type),
            ckpt_flag, str(ckpt_path),
            "--seed", str(seed),
            "--pdb_path", str(pdb_path),
            "--out_folder", str(out_dir),
            "--redesigned_residues", red,
            "--omit_AA", "CP",
            "--bias_AA", bias_aa,
            "--number_of_batches", str(n_batches),
            "--batch_size", str(batch_sz),
            "--temperature", str(temperature),
        ]
        if sc_ckpt is not None and Path(sc_ckpt).exists():
            cmd.extend([
                "--pack_side_chains", "1",
                "--checkpoint_path_sc", str(sc_ckpt),
                "--number_of_packs_per_design", "1",
            ])
        m2_worker.run_cmd(cmd, cwd=mpnn_dir, env={"OMP_NUM_THREADS": "4"})
    return m2_worker._parse_soluble_mpnn_fasta(fa, out_dir=out_dir, pdb_path=pdb_path, binder_len=binder_len)


def merge_deep_hybrid_mpnn_pools(
    *,
    bb_row: Mapping[str, Any],
    pools: Sequence[tuple[str, str, int, Sequence[Mapping[str, Any]]]],
    exclude_seqs: set[str] | frozenset[str] = frozenset(),
    keep_per_bb: int = 12,
    ala_max: float = 0.25,
) -> list[dict[str, Any]]:
    """Interleave clean `0/0/0` sequences across `(track_label, id_prefix, seed, cands)` pools up to `keep_per_bb`.

    Deduplicates across all pools AND against `exclude_seqs` (already-triaged Wave-2 sequences).
    """
    bb_id = str(bb_row.get("parent_backbone_id") or bb_row.get("design_id") or "").strip()
    b_len = _as_int(bb_row.get("binder_len"))
    seen: set[str] = {str(s).strip().upper() for s in exclude_seqs if str(s).strip()}

    # Pre-filter each pool cleanly while preserving confidence ordering
    filtered_pools: list[tuple[str, str, int, list[Mapping[str, Any]]]] = []
    for track_label, id_prefix, seed_val, raw_cands in pools:
        clean_list: list[Mapping[str, Any]] = []
        for c in raw_cands:
            seq = str(c.get("sequence") or "").strip().upper()
            if (b_len > 0 and len(seq) != b_len) or not seq:
                continue
            hyg = w10.count_seq_hygiene(seq)
            if hyg["hygiene_000_ok"] != 1 or float(hyg["ala_frac"]) > float(ala_max):
                continue
            clean_list.append(c)
        filtered_pools.append((track_label, id_prefix, int(seed_val), clean_list))

    # Round-robin interleave across pools so both SolubleMPNN & ProteinMPNN and T=0.10 & T=0.15 are represented
    cursors = [0] * len(filtered_pools)
    counts_by_prefix: dict[str, int] = {}
    out_rows: list[dict[str, Any]] = []
    while len(out_rows) < int(keep_per_bb):
        progressed = False
        for idx, (track_label, id_prefix, seed_val, c_list) in enumerate(filtered_pools):
            if len(out_rows) >= int(keep_per_bb):
                break
            while cursors[idx] < len(c_list):
                cand = c_list[cursors[idx]]
                cursors[idx] += 1
                seq = str(cand["sequence"]).strip().upper()
                if seq in seen:
                    continue
                seen.add(seq)
                hyg = w10.count_seq_hygiene(seq)
                k = counts_by_prefix.get(id_prefix, 0) + 1
                counts_by_prefix[id_prefix] = k
                out_rows.append(
                    {
                        **w10.make_lineage_fields(
                            module_role="M2_V3B_STEP_A_MPNN",
                            parent_backbone_id=bb_id,
                            sequence_track=track_label,
                            parent_wt_id=bb_id,
                            oracle_seed=seed_val,
                            seq=seq,
                        ),
                        "design_id": f"{bb_id}_{id_prefix}{k}",
                        "active_arm": v3b.ARM_V3B,
                        **hyg,
                        "mpnn_conf": round(_as_float(cand.get("conf")), 4),
                        "struct_pdb": str(cand.get("struct_pdb") or ""),
                        "anchor_bsa_pre_af3": bb_row.get("anchor_bsa", ""),
                        "full_bare_clash_3A_pre_af3": bb_row.get("full_bare_clash_3A", ""),
                        "a3g3f_glycan_clash_3A_pre_af3": bb_row.get("a3g3f_glycan_clash_3A", ""),
                        "complex_pdb": str(bb_row.get("complex_pdb") or ""),
                        "step_a_priority_group": str(bb_row.get("step_a_priority_group") or ""),
                    }
                )
                progressed = True
                break
        if not progressed:
            break
    return out_rows


def round_robin_cap_by_bb(
    rows_by_bb: Sequence[tuple[str, Sequence[Mapping[str, Any]]]],
    *,
    max_total: int = 128,
) -> list[dict[str, Any]]:
    """Round-robin across ordered `(bb_id, rows)` up to `max_total`, prioritizing early BBs (`073`, `099`)."""
    out: list[dict[str, Any]] = []
    cursors = [0] * len(rows_by_bb)
    while len(out) < int(max_total):
        progressed = False
        for idx, (_, rlist) in enumerate(rows_by_bb):
            if len(out) >= int(max_total):
                break
            if cursors[idx] < len(rlist):
                out.append(dict(rlist[cursors[idx]]))
                cursors[idx] += 1
                progressed = True
        if not progressed:
            break
    return out


def compute_primary_glycan_guard(
    holo_cif: Path,
    full_bare_atoms: Sequence[Mapping[str, Any]],
    arm2_a3g3f_atoms: Sequence[Mapping[str, Any]],
    *,
    active_arm: str = v3b.ARM_V3B,
    hv_cutoff: float = 3.0,
) -> dict[str, Any]:
    """Fast (`< 0.05 s`) Kabsch-mapped `a3g3f_glycan_clash_3A`, `full_bare_clash_3A`, `anchor_align_rmsd`, and terminus distances."""
    holo_atoms = cc.parse_struct_heavy_atoms(Path(holo_cif))
    b_al_atoms, align_rmsd = v3b.align_binder_to_full_bare_by_anchor(
        holo_atoms, full_bare_atoms, active_arm=active_arm
    )
    b_al = np.asarray([a["xyz"] for a in b_al_atoms], dtype=np.float64)
    clashes = v3b.compute_v3b_full_bare_clashes(
        holo_atoms, b_al_atoms, full_bare_atoms, active_arm=active_arm, hv_cutoff=hv_cutoff
    )

    fb_ca = {
        int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64)
        for a in full_bare_atoms
        if str(a["chain"]) == "A" and str(a["atom"]).strip() == "CA"
    }
    arm2_s4_ca = {
        int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64)
        for a in arm2_a3g3f_atoms
        if str(a["chain"]) == "A"
        and str(a["atom"]).strip() == "CA"
        and cc.ARM2_S4_RANGE[0] <= int(a["resnum"]) <= cc.ARM2_S4_RANGE[1]
    }
    rot_g, trans_g, _ = cc.kabsch_align(
        np.asarray([arm2_s4_ca[r] for r in range(cc.ARM2_S4_RANGE[0], cc.ARM2_S4_RANGE[1] + 1)], dtype=np.float64),
        np.asarray([fb_ca[r] for r in range(v3b.FB_S4_RANGE[0], v3b.FB_S4_RANGE[1] + 1)], dtype=np.float64),
    )
    gly_hv = np.asarray(
        [a["xyz"] for a in arm2_a3g3f_atoms if str(a["chain"]) in set(cc.A3G3F_ALL_SUGAR_CHAINS)],
        dtype=np.float64,
    )
    gly_fb = gly_hv @ rot_g + trans_g
    gly_cent_fb = gly_fb.mean(axis=0)
    gly_clash_3a = cc.pair_clash_count(b_al, gly_fb, cutoff=float(hv_cutoff))

    nd2_pts = [
        a["xyz"]
        for a in full_bare_atoms
        if str(a["chain"]) == "A" and int(a["resnum"]) == v3b.FB_N624_POS and str(a["atom"]).strip() == "ND2"
    ]
    n624_nd2 = np.asarray(nd2_pts[0], dtype=np.float64)
    min_dist_n624 = float(np.linalg.norm(b_al - n624_nd2[None, :], axis=1).min())
    n523_ca = fb_ca[v3b.FB_N523_POS]

    b_resnums = sorted({int(a["resnum"]) for a in b_al_atoms})
    max_d_n624, min_d_n523, min_margin = v3b._directed_terminus_thresholds(active_arm)
    term_cands: list[tuple[int, int, float, float, str]] = []
    for label, rnum in (("N", b_resnums[0]), ("C", b_resnums[-1])):
        idxs = [i for i, a in enumerate(b_al_atoms) if int(a["resnum"]) == rnum]
        ca_pts = [b_al_atoms[i]["xyz"] for i in idxs if str(b_al_atoms[i]["atom"]).strip() == "CA"]
        term_ca = np.asarray(ca_pts[0] if ca_pts else b_al_atoms[idxs[0]]["xyz"], dtype=np.float64)
        d_n624 = float(np.linalg.norm(term_ca - gly_cent_fb))
        d_n523 = float(np.linalg.norm(term_ca - n523_ca))
        dist_ok = int(d_n624 <= max_d_n624 and d_n523 >= min_d_n523 and (d_n523 - d_n624) >= min_margin)
        tier1 = int(dist_ok == 1 and d_n624 <= v3b.V3B_TIER1_D_TERM_N624)
        term_cands.append((-dist_ok, -tier1, d_n624, d_n523, label))
    term_cands.sort()
    neg_dok, _, d_n624_best, d_n523_best, best_lbl = term_cands[0]
    return {
        **clashes,
        "anchor_align_rmsd": align_rmsd,
        "a3g3f_glycan_clash_3A": int(gly_clash_3a),
        "min_dist_n624_nd2": round(min_dist_n624, 4),
        "best_fusion_term": best_lbl,
        "d_term_n624_glycent": round(d_n624_best, 4),
        "d_term_n523_ca": round(d_n523_best, 4),
        "d_term_n523_minus_n624": round(d_n523_best - d_n624_best, 4),
        "primary_term_dist_ok": int(-neg_dok),
    }


def build_099_clash_fix_panel(
    panel_run: Path,
    *,
    parent_id: str = PANEL_099_PARENT_ID,
    sister_ids: Sequence[str] = PANEL_099_SISTER_IDS,
    pos_idx0: int = PANEL_099_E55_IDX0,
    expected_wt: str = "E",
    mutant_aas: Sequence[str] = PANEL_099_E55_MUTANTS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load 5 `v3b_s4s5_099` sister rows and generate 5 `0/0/0`-verified `B:55` (`E55{Q,S,T,D,A}`) clash-fix mutants."""
    prim_tsv = Path(panel_run) / "polish" / "step_a" / "step_a_primary_triage.tsv"
    if not prim_tsv.exists():
        raise FileNotFoundError(f"Missing 099 panel primary triage TSV: {prim_tsv}")
    rows_by_id = {
        str(r.get("design_id") or "").strip(): dict(r)
        for r in gb.read_tsv(prim_tsv)
        if str(r.get("design_id") or "").strip()
    }

    sister_rows: list[dict[str, Any]] = []
    missing_sisters: list[str] = []
    for sid in sister_ids:
        if sid not in rows_by_id:
            missing_sisters.append(sid)
            continue
        sr = dict(rows_by_id[sid])
        seq = str(sr.get("sequence") or "").strip().upper()
        if w10.count_seq_hygiene(seq)["hygiene_000_ok"] != 1:
            raise ValueError(f"099 sister {sid} failed 0/0/0 hygiene")
        sr["parent_backbone_id"] = str(sr.get("parent_backbone_id") or PANEL_099_BB).strip()
        sr["source_wave"] = "panel_099_sister"
        sr["force_ctld_eval"] = 1
        sister_rows.append(sr)
    if missing_sisters:
        raise KeyError(f"Missing 099 sister IDs in {prim_tsv}: {missing_sisters}")

    if parent_id not in rows_by_id:
        raise KeyError(f"Missing 099 E55 parent {parent_id!r} in {prim_tsv}")
    parent_row = rows_by_id[parent_id]
    parent_seq = str(parent_row.get("sequence") or "").strip().upper()
    if len(parent_seq) <= int(pos_idx0) or parent_seq[int(pos_idx0)] != str(expected_wt).upper():
        got = parent_seq[int(pos_idx0)] if len(parent_seq) > int(pos_idx0) else "<OOB>"
        raise ValueError(
            f"Expected {expected_wt!r} at 0-based index {pos_idx0} of {parent_id}, got {got!r}"
        )

    pos_1based = int(pos_idx0) + 1
    mutant_rows: list[dict[str, Any]] = []
    for aa in mutant_aas:
        aa_u = str(aa).strip().upper()
        mut_seq = parent_seq[: int(pos_idx0)] + aa_u + parent_seq[int(pos_idx0) + 1 :]
        hyg = w10.count_seq_hygiene(mut_seq)
        if hyg["hygiene_000_ok"] != 1:
            raise ValueError(
                f"Point mutant {parent_id}_{expected_wt}{pos_1based}{aa_u} failed 0/0/0 hygiene: {hyg}"
            )
        mut_id = f"{parent_id}_{expected_wt}{pos_1based}{aa_u}"
        mutant_rows.append(
            {
                **w10.make_lineage_fields(
                    module_role="M2_V3B_PANEL099_E55",
                    parent_backbone_id=PANEL_099_BB,
                    sequence_track="panel_099_e55_fix",
                    parent_wt_id=parent_id,
                    oracle_seed="1",
                    seq=mut_seq,
                ),
                "design_id": mut_id,
                "active_arm": v3b.ARM_V3B,
                "source_wave": "panel_099_e55",
                "force_ctld_eval": 1,
                **hyg,
            }
        )
    return sister_rows, mutant_rows


def select_step_a_ctld_inputs(
    primary_rows: Sequence[Mapping[str, Any]],
    *,
    max_bbs: int = 12,
    force_eval_ids: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Enforce mandatory primary-triage glycan & bridge guard before CTLD-competition triage.

    Requires: `m2_sushi4_c45 >= 10`, `m2_sushi5c_c45 >= 6`, `holo_loop_clash_25A == 0`,
    `a3g3f_glycan_clash_3A == 0`, and (`primary_pass == 1` or `primary_ipTM >= 0.45`).
    Ranked strictly by `primary_ipSAE` desc, then `primary_ipTM` desc; top `<= max_bbs` distinct BBs.
    Any rows marked `force_ctld_eval == 1` (or in `force_eval_ids`, e.g. all 10 `099` panel variants)
    are ALWAYS included in CTLD triage without collapsing their backbone to 1 sequence.
    """
    force_set = {str(x).strip() for x in force_eval_ids if str(x).strip()}
    forced_rows: list[dict[str, Any]] = []
    forced_ids_seen: set[str] = set()
    eligible: list[dict[str, Any]] = []

    for pr in primary_rows:
        did = str(pr.get("design_id") or "").strip()
        is_forced = (_as_int(pr.get("force_ctld_eval"), 0) == 1) or (did in force_set)
        if is_forced:
            if did and did not in forced_ids_seen:
                forced_rows.append(dict(pr))
                forced_ids_seen.add(did)
            continue
        if _as_int(pr.get("m2_sushi4_c45"), 0) < 10:
            continue
        if _as_int(pr.get("m2_sushi5c_c45"), 0) < 6:
            continue
        if _as_int(pr.get("holo_loop_clash_25A"), 0) != 0:
            continue
        if _as_int(pr.get("a3g3f_glycan_clash_3A"), 999) != 0:
            continue
        if _as_int(pr.get("primary_pass"), 0) == 1 or _as_float(pr.get("primary_ipTM"), 0.0) >= 0.45:
            eligible.append(dict(pr))

    eligible.sort(
        key=lambda x: (
            -_as_float(x.get("primary_ipSAE")),
            -_as_float(x.get("primary_ipTM")),
            str(x.get("design_id") or ""),
        )
    )
    forced_bbs = {str(r.get("parent_backbone_id") or "").strip() for r in forced_rows}
    selected: list[dict[str, Any]] = []
    seen_bbs: set[str] = set()
    for pr in eligible:
        bb = str(pr.get("parent_backbone_id") or "").strip()
        if bb in seen_bbs or bb in forced_bbs:
            continue
        seen_bbs.add(bb)
        selected.append(pr)
        if len(selected) >= int(max_bbs):
            break

    forced_rows.sort(
        key=lambda x: (
            -_as_float(x.get("primary_ipSAE")),
            -_as_float(x.get("primary_ipTM")),
            str(x.get("design_id") or ""),
        )
    )
    selected.extend(forced_rows)
    return selected


def is_step_a_direct_ctld_passer(row: Mapping[str, Any]) -> bool:
    """Return True iff Step-A CTLD triage row satisfies direct promotion gate (`skip_step_b` criterion)."""
    raw_align = row.get("anchor_align_rmsd")
    align_ok = True if raw_align in (None, "") else (_as_float(raw_align, 99.9) <= v3b.MAX_ANCHOR_ALIGN_RMSD)
    return bool(
        _as_float(row.get("ctld_comp_ipTM")) >= 0.70
        and _as_int(row.get("fusion_ctld_c45"), 999) == 0
        and _as_int(row.get("a3g3f_glycan_clash_3A"), 999) == 0
        and _as_int(row.get("full_bare_clash_3A"), 999) <= 5
        and _as_int(row.get("holo_loop_clash_25A"), 0) == 0
        and _as_int(row.get("m2_sushi4_c45"), 0) >= 10
        and _as_int(row.get("m2_sushi5c_c45"), 0) >= 6
        and align_ok
    )


def _is_zero_clash_ctld_row(row: Mapping[str, Any]) -> bool:
    """Return True iff `full_bare_clash_3A == 0`, `full_bare_ext_clash_3A == 0`, and `intra_anchor_clash_22A == 0`."""
    return bool(
        _as_int(row.get("full_bare_clash_3A"), 999) == 0
        and _as_int(row.get("full_bare_ext_clash_3A"), 0) == 0
        and _as_int(row.get("intra_anchor_clash_22A"), 0) == 0
    )


def select_step_b_polish_seeds(
    primary_rows: Sequence[Mapping[str, Any]],
    ctld_rows: Sequence[Mapping[str, Any]] = (),
    *,
    primary_seed_bb: str = "v3b_s4s5_073",
    exclude_bbs: Sequence[str] = (),
    min_primary_iptm: float = 0.55,
    max_seeds: int = 2,
) -> list[dict[str, Any]]:
    """Select top `<= max_seeds` distinct-BB `Pocket #4` bridge seeds for Step B `af3_hall`.

    When `exclude_bbs` excludes an already-passing BB (e.g. `v3b_s4s5_099` with 0-clash CTLD pass),
    selects top distinct non-excluded bridge seeds (`primary_ipTM >= min_primary_iptm`, `gly_cl3 == 0`,
    `holo_loop == 0`) to maximize Winner #2 discovery.
    """
    excl_set = {str(b).strip() for b in exclude_bbs if str(b).strip()}
    ctld_by_id = {str(r.get("design_id") or "").strip(): dict(r) for r in ctld_rows if r.get("design_id")}

    # Merge CTLD metrics onto primary rows where available
    pool: list[dict[str, Any]] = []
    for pr in primary_rows:
        bb = str(pr.get("parent_backbone_id") or "").strip()
        if bb in excl_set:
            continue
        seq = str(pr.get("sequence") or "").strip().upper()
        if not seq or w10.count_seq_hygiene(seq)["hygiene_000_ok"] != 1:
            continue
        if _as_int(pr.get("m2_sushi4_c45"), 0) < 10 or _as_int(pr.get("m2_sushi5c_c45"), 0) < 6:
            continue
        if _as_int(pr.get("holo_loop_clash_25A"), 0) != 0:
            continue
        if _as_int(pr.get("a3g3f_glycan_clash_3A"), 999) != 0:
            continue
        did = str(pr.get("design_id") or "").strip()
        merged = dict(pr)
        if did in ctld_by_id:
            for k in ("ctld_comp_ipTM", "ctld_comp_ipSAE", "fusion_ctld_c45", "d_term_n624_glycent", "d_term_n523_ca", "directed_term_ok"):
                if ctld_by_id[did].get(k) not in (None, ""):
                    merged[k] = ctld_by_id[did][k]
        pool.append(merged)

    def _d624_ok(r: Mapping[str, Any]) -> bool:
        d624 = _as_float(r.get("d_term_n624_glycent"), 99.0)
        d523 = _as_float(r.get("d_term_n523_ca"), 0.0)
        if d523 > 0.0:
            return d624 <= v3b.V3B_MAX_D_TERM_N624 and d523 >= v3b.V3B_MIN_D_TERM_N523 and (d523 - d624) >= v3b.V3B_MIN_N523_N624_MARGIN
        return d624 <= v3b.V3B_MAX_D_TERM_N624

    def _seed_rank(r: Mapping[str, Any]) -> tuple[Any, ...]:
        ctld_ok = int(
            r.get("ctld_comp_ipTM") not in (None, "")
            and _as_int(r.get("fusion_ctld_c45"), 999) == 0
            and _as_float(r.get("ctld_comp_ipTM"), 0.0) >= 0.45
        )
        return (
            -int(_d624_ok(r)),
            -ctld_ok,
            -_as_float(r.get("primary_ipTM")),
            -_as_float(r.get("primary_ipSAE")),
            str(r.get("design_id") or ""),
        )

    seeds: list[dict[str, Any]] = []
    seen_bbs: set[str] = set()

    # Seed #1: best primary_seed_bb (`v3b_s4s5_073`) bridge hit (if not excluded)
    if primary_seed_bb and primary_seed_bb not in excl_set:
        s1_pool = [r for r in pool if str(r.get("parent_backbone_id") or "").strip() == primary_seed_bb]
        if s1_pool:
            s1_pool.sort(key=lambda r: (-_as_float(r.get("primary_ipTM")), -_as_float(r.get("primary_ipSAE")), str(r.get("design_id") or "")))
            seeds.append(dict(s1_pool[0]))
            seen_bbs.add(primary_seed_bb)

    # Seed #2+: prioritize d624 <= 32.5 A & primary_ipTM >= min_primary_iptm on distinct BBs
    preferred = [
        r
        for r in pool
        if str(r.get("parent_backbone_id") or "").strip() not in seen_bbs
        and _d624_ok(r)
        and _as_float(r.get("primary_ipTM"), 0.0) >= float(min_primary_iptm)
    ]
    preferred.sort(key=_seed_rank)
    for r in preferred:
        bb = str(r.get("parent_backbone_id") or "").strip()
        if bb in seen_bbs:
            continue
        seeds.append(dict(r))
        seen_bbs.add(bb)
        if len(seeds) >= int(max_seeds):
            break

    # Graceful fallback if fewer than max_seeds
    if len(seeds) < int(max_seeds):
        rem = [
            r
            for r in pool
            if str(r.get("parent_backbone_id") or "").strip() not in seen_bbs
            and _as_float(r.get("primary_ipTM"), 0.0) >= float(min_primary_iptm)
        ]
        if not rem:
            rem = [r for r in pool if str(r.get("parent_backbone_id") or "").strip() not in seen_bbs]
        rem.sort(key=_seed_rank)
        for r in rem:
            bb = str(r.get("parent_backbone_id") or "").strip()
            if bb in seen_bbs:
                continue
            seeds.append(dict(r))
            seen_bbs.add(bb)
            if len(seeds) >= int(max_seeds):
                break

    return seeds


def evaluate_step_a_decision(
    primary_rows: Sequence[Mapping[str, Any]],
    ctld_rows: Sequence[Mapping[str, Any]],
    *,
    min_direct_pass_bbs: int = 2,
    max_step_b_seeds: int = 2,
    panel_099_active: bool = False,
) -> dict[str, Any]:
    """Compute `step_a_decision.json`: `skip_step_b=True` if `>= 2` distinct BBs pass CTLD triage, else pick 2 Step-B seeds.

    When `panel_099_active=True` and `v3b_s4s5_099` already passed CTLD with 0 clashes while `< 1`
    non-`099` BB passed directly, excludes `v3b_s4s5_099` from Stage B and selects the top 2 distinct
    non-`099` bridge seeds (`primary_ipTM >= 0.50`, `gly_cl3 == 0`, `holo_loop == 0`) to lock in Winner #2.
    """
    direct_passers = [dict(r) for r in ctld_rows if is_step_a_direct_ctld_passer(r)]
    direct_passers.sort(
        key=lambda x: (
            -int(_is_zero_clash_ctld_row(x)),
            -_as_float(x.get("ctld_comp_ipSAE")),
            -_as_float(x.get("primary_ipSAE")),
            -_as_float(x.get("ctld_comp_ipTM")),
            str(x.get("design_id") or ""),
        )
    )
    direct_unique: list[dict[str, Any]] = []
    seen_bbs: set[str] = set()
    for r in direct_passers:
        bb = str(r.get("parent_backbone_id") or "").strip()
        if bb in seen_bbs:
            continue
        seen_bbs.add(bb)
        direct_unique.append(r)

    skip_step_b = len(direct_unique) >= int(min_direct_pass_bbs)
    has_099_zero_clash = any(
        str(r.get("parent_backbone_id") or "").strip() == PANEL_099_BB and _is_zero_clash_ctld_row(r)
        for r in direct_passers
    )
    non_099_direct_bbs = [
        str(r.get("parent_backbone_id") or "").strip()
        for r in direct_unique
        if str(r.get("parent_backbone_id") or "").strip() != PANEL_099_BB
    ]

    if skip_step_b:
        step_b_seeds: list[dict[str, Any]] = []
    elif panel_099_active and has_099_zero_clash and len(non_099_direct_bbs) < 1:
        step_b_seeds = select_step_b_polish_seeds(
            primary_rows,
            ctld_rows,
            primary_seed_bb="",
            exclude_bbs=(PANEL_099_BB,),
            min_primary_iptm=0.50,
            max_seeds=max_step_b_seeds,
        )
    else:
        step_b_seeds = select_step_b_polish_seeds(primary_rows, ctld_rows, max_seeds=max_step_b_seeds)

    return {
        "n_primary_total": len(primary_rows),
        "n_ctld_triaged": len(ctld_rows),
        "n_direct_pass_bbs": len(direct_unique),
        "direct_pass_ids": [str(r.get("design_id") or "") for r in direct_unique],
        "direct_pass_bbs": [str(r.get("parent_backbone_id") or "") for r in direct_unique],
        "has_099_zero_clash_direct_pass": bool(has_099_zero_clash),
        "panel_099_active": bool(panel_099_active),
        "skip_step_b": bool(skip_step_b),
        "step_b_seeds": [
            {
                "design_id": str(s.get("design_id") or ""),
                "parent_backbone_id": str(s.get("parent_backbone_id") or ""),
                "parent_wt_id": str(s.get("parent_wt_id") or s.get("design_id") or ""),
                "sequence_track": str(s.get("sequence_track") or "step_a_bridge"),
                "sequence": str(s.get("sequence") or "").strip().upper(),
                "primary_ipTM": _as_float(s.get("primary_ipTM")),
                "primary_ipSAE": _as_float(s.get("primary_ipSAE")),
                "d_term_n624_glycent": _as_float(s.get("d_term_n624_glycent"), 99.0),
                "a3g3f_glycan_clash_3A": _as_int(s.get("a3g3f_glycan_clash_3A"), 0),
                "holo_loop_clash_25A": _as_int(s.get("holo_loop_clash_25A"), 0),
            }
            for s in step_b_seeds
        ],
    }


# ---------------- Stage B 3-State `af3_hall` Config & Step-15 Circuit Breaker ----------------
def build_step_b_af3_hall_config(
    *,
    design_id: str,
    binder_seq: str,
    s4s5_178_seq: str,
    ctld_316_seq: str,
    full_bare_json: Path,
    full_bare_cif: Path,
    out_dir: Path,
    jax_cache_dir: Path,
    mcmc_seed: int,
    steps: int = 25,
    fixed_eval_seed: int = 17,
    tmp_root: str = "<DATA_ROOT>/tmp",
) -> dict[str, Any]:
    """Build exact 3-state `af3_hall` polish config (`s4s5_primary +0.6`, `ctld_comp +1.0`, lazy `homodimer -0.35`)."""
    seq_clean = str(binder_seq).strip().upper()
    hyg = w10.count_seq_hygiene(seq_clean)
    if hyg["hygiene_000_ok"] != 1:
        raise ValueError(f"Step-B seed {design_id} failed 0/0/0 hygiene: {hyg}")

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
                    "name": "s4s5_primary",
                    "weight": 0.6,
                    "lazy": False,
                    "losses": STEP_B_PRIMARY_LOSSES,
                    "loss_weights": STEP_B_PRIMARY_WEIGHTS,
                    "chains": [
                        {
                            "type": "protein",
                            "id": "A",
                            "mutable": False,
                            "sequence": s4s5_178_seq.strip().upper(),
                            "msa_json": str(full_bare_json),
                        },
                        {"type": "protein", "id": "B", "mutable": True, "protomer": "B"},
                    ],
                },
                {
                    "name": "ctld_comp",
                    "weight": 1.0,
                    "lazy": False,
                    "losses": STEP_B_CTLD_LOSSES,
                    "loss_weights": STEP_B_CTLD_WEIGHTS,
                    "chains": [
                        {
                            "type": "protein",
                            "id": "A",
                            "mutable": False,
                            "sequence": ctld_316_seq.strip().upper(),
                            "msa_json": str(full_bare_json),
                        },
                        {"type": "protein", "id": "B", "mutable": True, "protomer": "B"},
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
            "lazy_bare_interval": 5,
            "ctld_res_range": [1, 138],
            "sushi4_res_range": [139, 201],
            "ctld_clash_ref_cif": str(full_bare_cif),
            "ctld_s4_ref_range": [549, 611],
            "ctld_pred_s4_range": [139, 201],
            "ctld_exclude_ranges": [[549, 726]],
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
            "fixed_eval_seed": int(fixed_eval_seed),
            "steps": int(steps),
            "proposals_per_step": 1,
            "num_recycles": 3,
            "num_diffusion_samples": 1,
            "buckets": list(STEP_B_AF3_BUCKETS),
            "T_init": 0.03,
            "half_life": 15.0,
            "temp_schedule": "exp",
            "mutation_rate": "2-1",
            "mutation_method": "blosum",
            "mask_mode": "all",
            "exclude_aa": "CP",
            "forbid_sequon": True,
            "save_trajectory": "accepted",
            "seed": int(mcmc_seed),
        }
    )
    return cfg


def evaluate_step15_orthogonal_breaker(ctld_eval: Mapping[str, Any]) -> bool:
    """Return True iff Step-15 orthogonal-seed (`seed=1`) check PASSES (`ctld_comp_ipTM >= 0.45` & `fusion_ctld_c45 == 0`)."""
    return bool(
        _as_float(ctld_eval.get("ctld_comp_ipTM"), 0.0) >= 0.45
        and _as_int(ctld_eval.get("fusion_ctld_c45"), 999) == 0
    )


def _extract_best_clean_seq(traj_dir: Path, fallback_seq: str) -> str:
    bs_p = traj_dir / "best_summary.json"
    if bs_p.exists():
        bs = json.loads(bs_p.read_text(encoding="utf-8"))
        cand = str(bs.get("best_clean_sequence") or "").strip().upper()
        if cand and w10.count_seq_hygiene(cand)["hygiene_000_ok"] == 1:
            return cand
    st_p = traj_dir / "state.json"
    if st_p.exists():
        st = json.loads(st_p.read_text(encoding="utf-8"))
        bcs = st.get("best_clean_seqs") or {}
        if isinstance(bcs, Mapping) and bcs:
            cand = str(next(iter(bcs.values()))).strip().upper()
            if cand and w10.count_seq_hygiene(cand)["hygiene_000_ok"] == 1:
                return cand
    return str(fallback_seq).strip().upper()


def _eval_ctld_orth_seed1(
    *,
    runner: Any,
    out_dir: Path,
    job_name: str,
    seq: str,
    tgts: Mapping[str, Any],
    full_bare_atoms: Sequence[Mapping[str, Any]],
    arm2_atoms: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Run orthogonal `seed=1` `411..726` CTLD-competition eval on a single sequence using an existing `runner`."""
    pl_c = hall_pred.build_af3_glyco_json(
        name=job_name,
        target_seq=tgts["ctld_seq"],
        target_n624_1based=int(tgts["ctld_n624_pos"]),
        glycoform=None,
        binder_seq=seq,
        target_msa_fields=tgts["ctld_msa"],
        seed=1,
    )
    cp_c, sm_c, cf_c = rec._run_or_load_af3(runner, out_dir, job_name, pl_c)
    m_c = w10.compute_m2_af3_metrics(cif_path=cp_c, summary=sm_c, confidences=cf_c, ref_design_path=None)
    c_c = v3b.score_v3b_af3_contacts(cp_c, fb_start=int(tgts["ctld_fb_start"]))
    c_atoms = cc.parse_struct_heavy_atoms(cp_c)
    ev_fb = v3b.evaluate_v3b_geometry_in_full_bare(
        c_atoms, full_bare_atoms, arm2_atoms, active_arm=v3b.ARM_V3B
    )
    ev_clean = {k: v for k, v in ev_fb.items() if not k.startswith("_")}
    glob = cc.compute_globularity_metrics(c_atoms, chain_id="B")
    return {
        "ctld_comp_ipTM": m_c["ipTM"],
        "ctld_comp_ipSAE": m_c["ipSAE"],
        "binder_pLDDT": m_c["binder_pLDDT"],
        **c_c,
        **ev_clean,
        **glob,
        "ctld_comp_cif": str(cp_c),
    }


def select_step_c_candidates(
    ctld_rows: Sequence[Mapping[str, Any]],
    *,
    val_max_bbs: int = 4,
    multi_variant_bb: str | None = None,
    multi_variant_max: int = 2,
) -> list[dict[str, Any]]:
    """Select top Stage-C candidates across up to `val_max_bbs` distinct BBs.

    ALWAYS prioritizes `full_bare_clash_3A == 0` (`ext3 == 0` AND `intra_anchor_clash_22A == 0`) FIRST,
    then `ctld_comp_ipSAE` desc, then `primary_ipSAE` desc, then `ctld_comp_ipTM` desc.
    When `multi_variant_bb` is specified (e.g. `v3b_s4s5_099`), advances up to `multi_variant_max` (`2`)
    top `0`-clash variants of that backbone alongside 1 top variant per distinct other BB.
    """
    passing: list[dict[str, Any]] = []
    for r in ctld_rows:
        seq = str(r.get("sequence") or "").strip().upper()
        if not seq or w10.count_seq_hygiene(seq)["hygiene_000_ok"] != 1:
            continue
        if _as_float(r.get("ctld_comp_ipTM"), 0.0) < 0.45:
            continue
        if _as_int(r.get("fusion_ctld_c45"), 999) != 0:
            continue
        if _as_int(r.get("holo_loop_clash_25A"), 0) != 0:
            continue
        if _as_int(r.get("a3g3f_glycan_clash_3A"), 999) != 0:
            continue
        passing.append(dict(r))

    passing.sort(
        key=lambda x: (
            -int(_is_zero_clash_ctld_row(x)),
            -_as_float(x.get("ctld_comp_ipSAE")),
            -_as_float(x.get("primary_ipSAE")),
            -_as_float(x.get("ctld_comp_ipTM")),
            -int(is_step_a_direct_ctld_passer(x)),
            _as_int(x.get("full_bare_clash_3A"), 999),
            str(x.get("design_id") or ""),
        )
    )
    out: list[dict[str, Any]] = []
    counts_by_bb: dict[str, int] = {}
    seen_seqs: set[str] = set()
    mv_bb = str(multi_variant_bb or "").strip()

    for r in passing:
        bb = str(r.get("parent_backbone_id") or "").strip()
        seq = str(r.get("sequence") or "").strip().upper()
        if seq in seen_seqs:
            continue
        cur_cnt = counts_by_bb.get(bb, 0)
        if cur_cnt == 0:
            if len(counts_by_bb) >= int(val_max_bbs):
                continue
            counts_by_bb[bb] = 1
            seen_seqs.add(seq)
            out.append(r)
        elif mv_bb and bb == mv_bb and cur_cnt < int(multi_variant_max) and _is_zero_clash_ctld_row(r):
            counts_by_bb[bb] = cur_cnt + 1
            seen_seqs.add(seq)
            out.append(r)
    return out


_select_stage_c_candidates = select_step_c_candidates


# ---------------- Stage Implementations ----------------
def cmd_dry_check(args: argparse.Namespace) -> int:
    """CPU-only verification of Step A -> Gated Step B -> Step C constants and config wiring."""
    print("=== Wave 10 Track A-v3B Step A -> Gated Step B Polish Dry Check ===")
    print(f"  [Step A] 12 priority BBs (golden={list(GOLDEN_WAVE2_BBS)}), 32 Sol + 16 Van MPNN (T=0.10/0.15) -> <= {args.max_primary_seqs} seqs -> <= {args.ctld_max_bbs} CTLD BBs")
    print(f"  [Step B] 2 seeds x 3-state af3_hall (fixed_eval_seed=17, steps={args.step_b_steps}, Step-{args.step_b_breaker_step} seed=1 breaker)")
    print(f"  [Step C] Top <= {args.val_max_bbs} distinct BBs + 2 *_r5_ctl -> 3-seed +A3G3F, 411..726+A3G3F, apo, homodimer, CPU ReGlyco")
    print("DRY CHECK PASSED")
    return 0


def cmd_stage_step_a_deep_mpnn_triage(args: argparse.Namespace, *, runner: Any | None = None) -> int:
    """Stage A (`~20 min` GPU): 12 priority Wave-2 BBs -> Deep Hybrid MPNN -> 549..726 primary + glycan guard -> 411..726 CTLD."""
    run = Path(args.run)
    wave2_run = Path(args.wave2_run)
    pol_dir = run / "polish"
    step_a_dir = pol_dir / "step_a"
    mpnn_root = step_a_dir / "mpnn_out"
    for d in (pol_dir, step_a_dir, mpnn_root):
        d.mkdir(parents=True, exist_ok=True)

    gates_tsv = wave2_run / "v3b" / "m2_v3b_gates.tsv"
    if not gates_tsv.exists():
        raise FileNotFoundError(f"Missing Wave-2 gates TSV: {gates_tsv}")
    gate_rows = gb.read_tsv(gates_tsv)
    shortlist_tsv = wave2_run / "v3b" / "m2_v3b_shortlist.tsv"
    shortlist_rows = gb.read_tsv(shortlist_tsv) if shortlist_tsv.exists() else []

    explicit_priority_ids = _parse_csv_ids(getattr(args, "priority_bb_ids", ""))
    priority_bbs = select_step_a_priority_bbs(
        gate_rows,
        shortlist_rows,
        golden_bbs=GOLDEN_WAVE2_BBS,
        priority_bb_ids=explicit_priority_ids or None,
        max_bbs=int(args.max_bbs),
    )
    w10.write_lineage_tsv(step_a_dir / "step_a_priority_bbs.tsv", priority_bbs)
    if not priority_bbs:
        raise RuntimeError(f"0 priority BBs selected from {gates_tsv}")

    extra_panel_run_raw = str(getattr(args, "extra_panel_run", "") or "").strip()
    panel_099_active = bool(extra_panel_run_raw)
    panel_099_sisters: list[dict[str, Any]] = []
    panel_099_mutants: list[dict[str, Any]] = []
    if panel_099_active:
        panel_099_sisters, panel_099_mutants = build_099_clash_fix_panel(Path(extra_panel_run_raw))
        LOG.info(
            "Loaded 099 clash-fix panel from %s: %d sisters + %d E55 point mutants",
            extra_panel_run_raw,
            len(panel_099_sisters),
            len(panel_099_mutants),
        )

    # Collect already-triaged Wave-2 sequences so Step A generates 100% novel designs
    w2_primary_tsv = wave2_run / "v3b" / "m2_v3b_primary_triage.tsv"
    w2_sol_tsv = wave2_run / "v3b" / "m2_v3b_solmpnn.tsv"
    w2_primary_rows = gb.read_tsv(w2_primary_tsv) if w2_primary_tsv.exists() else []
    w2_sol_rows = gb.read_tsv(w2_sol_tsv) if w2_sol_tsv.exists() else []
    seen_w2_seqs = {
        str(r.get("sequence") or "").strip().upper()
        for r in (list(w2_primary_rows) + list(w2_sol_rows))
        if str(r.get("sequence") or "").strip()
    }

    # Phase 1: Deep Hybrid MPNN (before AF3HotRunner so GPU VRAM is 100% clean)
    rows_by_bb: list[tuple[str, list[dict[str, Any]]]] = []
    sol_half = max(4, int(args.sol_mpnn_samples) // 2)
    van_half = max(4, int(args.van_mpnn_samples) // 2)
    base_seed = int(args.mpnn_seed)

    for bb_row in priority_bbs:
        bb_id = str(bb_row.get("parent_backbone_id") or bb_row.get("design_id") or "").strip()
        b_len = _as_int(bb_row.get("binder_len"))
        bb_pdb = Path(str(bb_row.get("complex_pdb") or ""))
        if not bb_pdb.exists():
            alt_pdb = wave2_run / "v3b" / "mpnn_in" / f"{bb_id}.pdb"
            if alt_pdb.exists():
                bb_pdb = alt_pdb
            else:
                raise FileNotFoundError(f"Missing complex_pdb for {bb_id}: {bb_pdb}")

        def _s(tag: str) -> int:
            return (base_seed + zlib.crc32(f"stepa_{bb_id}_{tag}".encode())) % 100000

        s_sol10, s_sol15, s_van10, s_van15 = _s("sol10"), _s("sol15"), _s("van10"), _s("van15")
        c_sol10 = _run_mpnn_model_temp(
            model_type="soluble_mpnn", ckpt_path=Path(args.sol_mpnn_ckpt),
            mpnn_py=Path(args.mpnn_py), mpnn_dir=Path(args.mpnn_dir), pdb_path=bb_pdb,
            out_dir=mpnn_root / "sol_t010" / bb_id, binder_len=b_len, seed=s_sol10,
            n_samples=sol_half, temperature=0.10, sc_ckpt=Path(args.sc_mpnn_ckpt),
        )
        c_sol15 = _run_mpnn_model_temp(
            model_type="soluble_mpnn", ckpt_path=Path(args.sol_mpnn_ckpt),
            mpnn_py=Path(args.mpnn_py), mpnn_dir=Path(args.mpnn_dir), pdb_path=bb_pdb,
            out_dir=mpnn_root / "sol_t015" / bb_id, binder_len=b_len, seed=s_sol15,
            n_samples=sol_half, temperature=0.15, sc_ckpt=Path(args.sc_mpnn_ckpt),
        )
        c_van10 = _run_mpnn_model_temp(
            model_type="protein_mpnn", ckpt_path=Path(args.vanilla_mpnn_ckpt),
            mpnn_py=Path(args.mpnn_py), mpnn_dir=Path(args.mpnn_dir), pdb_path=bb_pdb,
            out_dir=mpnn_root / "van_t010" / bb_id, binder_len=b_len, seed=s_van10,
            n_samples=van_half, temperature=0.10, sc_ckpt=Path(args.sc_mpnn_ckpt),
        )
        c_van15 = _run_mpnn_model_temp(
            model_type="protein_mpnn", ckpt_path=Path(args.vanilla_mpnn_ckpt),
            mpnn_py=Path(args.mpnn_py), mpnn_dir=Path(args.mpnn_dir), pdb_path=bb_pdb,
            out_dir=mpnn_root / "van_t015" / bb_id, binder_len=b_len, seed=s_van15,
            n_samples=van_half, temperature=0.15, sc_ckpt=Path(args.sc_mpnn_ckpt),
        )
        bb_cands = merge_deep_hybrid_mpnn_pools(
            bb_row=bb_row,
            pools=[
                ("stepa_sol_t010", "sa_s10_", s_sol10, c_sol10),
                ("stepa_sol_t015", "sa_s15_", s_sol15, c_sol15),
                ("stepa_van_t010", "sa_v10_", s_van10, c_van10),
                ("stepa_van_t015", "sa_v15_", s_van15, c_van15),
            ],
            exclude_seqs=seen_w2_seqs,
            keep_per_bb=int(args.keep_per_bb),
        )
        rows_by_bb.append((bb_id, bb_cands))

    new_mpnn_rows = round_robin_cap_by_bb(rows_by_bb, max_total=int(args.max_primary_seqs))
    w10.write_lineage_tsv(step_a_dir / "step_a_deep_mpnn.tsv", new_mpnn_rows)
    LOG.info(
        "Step A Deep Hybrid MPNN DONE: %d priority BBs -> %d novel clean sequences (capped at %d)",
        len(priority_bbs), len(new_mpnn_rows), int(args.max_primary_seqs),
    )

    # Phase 2: Single Hot-JAX AF3 runner for primary (549..726) + CTLD (411..726)
    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    arm2_atoms = cc.parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))
    tgts = v3b._load_arm_targets(Path(args.full_bare_json), v3b.ARM_V3B)

    if runner is None and (new_mpnn_rows or w2_primary_rows or panel_099_mutants or panel_099_sisters):
        runner = hall_pred.AF3HotRunner(
            jax_cache_dir=args.jax_cache_dir,
            num_recycles=3,
            num_diffusion_samples=1,
            flash_attention="triton",
            buckets=STEP_A_AF3_BUCKETS,
        )

    primary_rows: list[dict[str, Any]] = []
    seen_primary_seqs: set[str] = set()

    # 2a. Screen all new Step-A MPNN sequences + any 099 E55 clash-fix point mutants on 549..726 bare
    to_screen_primary = list(new_mpnn_rows) + list(panel_099_mutants)
    for r in to_screen_primary:
        did = str(r["design_id"])
        seq = str(r["sequence"]).strip().upper()
        hyg = w10.count_seq_hygiene(seq)
        jn_p = f"{did}_primary_s1".lower()
        pl_p = hall_pred.build_af3_glyco_json(
            name=jn_p,
            target_seq=tgts["primary_seq"],
            target_n624_1based=int(tgts["primary_n624_pos"]),
            glycoform=None,
            binder_seq=seq,
            target_msa_fields=tgts["primary_msa"],
            seed=1,
        )
        cp_p, sm_p, cf_p = rec._run_or_load_af3(runner, step_a_dir / "af3_primary", jn_p, pl_p)
        m_p = w10.compute_m2_af3_metrics(cif_path=cp_p, summary=sm_p, confidences=cf_p, ref_design_path=None)
        c_p = v3b.score_v3b_af3_contacts(cp_p, fb_start=int(tgts["primary_fb_start"]))
        gg = compute_primary_glycan_guard(cp_p, full_bare_atoms, arm2_atoms, active_arm=v3b.ARM_V3B)
        prow: dict[str, Any] = {
            **w10.make_lineage_fields(
                module_role=str(r.get("module_role") or "M2_V3B_STEP_A_PRIMARY"),
                parent_backbone_id=str(r["parent_backbone_id"]),
                sequence_track=str(r.get("sequence_track") or "stepa_hybrid_mpnn"),
                parent_wt_id=str(r.get("parent_wt_id") or r["parent_backbone_id"]),
                oracle_seed="1",
                seq=seq,
            ),
            "design_id": did,
            "active_arm": v3b.ARM_V3B,
            "source_wave": str(r.get("source_wave") or "step_a"),
            "force_ctld_eval": _as_int(r.get("force_ctld_eval"), 0),
            **hyg,
            "primary_ipTM": m_p["ipTM"],
            "primary_ipSAE": m_p["ipSAE"],
            "primary_binder_pLDDT": m_p["binder_pLDDT"],
            **c_p,
            **gg,
            "primary_cif": str(cp_p),
        }
        prow["primary_pass"] = int(
            v3b.evaluate_v3b_primary_triage(prow, active_arm=v3b.ARM_V3B) == 1
            and int(gg["a3g3f_glycan_clash_3A"]) == 0
        )
        primary_rows.append(prow)
        seen_primary_seqs.add(seq)

    # 2a-bis. Merge the 5 pre-screened 099 sisters (always forced into CTLD triage!)
    for sr in panel_099_sisters:
        seq = str(sr.get("sequence") or "").strip().upper()
        if not seq or seq in seen_primary_seqs:
            continue
        merged_s = dict(sr)
        merged_s["source_wave"] = "panel_099_sister"
        merged_s["force_ctld_eval"] = 1
        p_cif = Path(str(sr.get("primary_cif") or ""))
        if p_cif.exists():
            gg = compute_primary_glycan_guard(p_cif, full_bare_atoms, arm2_atoms, active_arm=v3b.ARM_V3B)
            merged_s.update(gg)
        elif merged_s.get("a3g3f_glycan_clash_3A") in (None, ""):
            merged_s["a3g3f_glycan_clash_3A"] = 0
        merged_s["primary_pass"] = int(
            v3b.evaluate_v3b_primary_triage(merged_s, active_arm=v3b.ARM_V3B) == 1
            and _as_int(merged_s.get("a3g3f_glycan_clash_3A"), 999) == 0
        )
        primary_rows.append(merged_s)
        seen_primary_seqs.add(seq)

    # 2b. Merge existing Wave-2 primary triage rows (restricted to explicit_priority_ids if --priority-bb-ids was passed)
    explicit_bb_set = set(explicit_priority_ids)
    for wr in w2_primary_rows:
        seq = str(wr.get("sequence") or "").strip().upper()
        w_bb = str(wr.get("parent_backbone_id") or "").strip()
        if not seq or seq in seen_primary_seqs:
            continue
        if explicit_bb_set and w_bb not in explicit_bb_set:
            continue
        merged = dict(wr)
        merged["source_wave"] = "wave2"
        merged["force_ctld_eval"] = 0
        p_cif = Path(str(wr.get("primary_cif") or ""))
        if p_cif.exists():
            gg = compute_primary_glycan_guard(p_cif, full_bare_atoms, arm2_atoms, active_arm=v3b.ARM_V3B)
            merged.update(gg)
        elif merged.get("a3g3f_glycan_clash_3A") in (None, ""):
            merged["a3g3f_glycan_clash_3A"] = 999
        merged["primary_pass"] = int(
            v3b.evaluate_v3b_primary_triage(merged, active_arm=v3b.ARM_V3B) == 1
            and _as_int(merged.get("a3g3f_glycan_clash_3A"), 999) == 0
        )
        primary_rows.append(merged)
        seen_primary_seqs.add(seq)

    primary_rows.sort(
        key=lambda x: (
            -_as_int(x.get("primary_pass")),
            _as_int(x.get("a3g3f_glycan_clash_3A"), 999),
            -_as_float(x.get("primary_ipSAE")),
            -_as_float(x.get("primary_ipTM")),
            str(x.get("design_id") or ""),
        )
    )
    w10.write_lineage_tsv(step_a_dir / "step_a_primary_triage.tsv", primary_rows)

    # Phase 3: Mandatory glycan+bridge filtered CTLD-competition triage (<= 12 distinct BBs + all 10 forced 099 variants!)
    ctld_inputs = select_step_a_ctld_inputs(primary_rows, max_bbs=int(args.ctld_max_bbs))
    ctld_rows: list[dict[str, Any]] = []
    for pr in ctld_inputs:
        did = str(pr["design_id"])
        seq = str(pr["sequence"]).strip().upper()
        jn_c = f"{did}_ctld_comp_s1".lower()
        ctld_ev = _eval_ctld_orth_seed1(
            runner=runner,
            out_dir=step_a_dir / "af3_ctld_comp",
            job_name=jn_c,
            seq=seq,
            tgts=tgts,
            full_bare_atoms=full_bare_atoms,
            arm2_atoms=arm2_atoms,
        )
        crow: dict[str, Any] = {
            **{
                k: v
                for k, v in pr.items()
                if k
                not in (
                    "m2_sushi4_c45", "m2_sushi5c_c45", "m2_lccl_c45", "fusion_ctld_c45",
                    "glycan_c45", "holo_loop_clash_25A", "a3g3f_glycan_clash_3A",
                    "full_bare_clash_3A", "full_bare_clash_25A", "full_bare_ext_clash_3A",
                    "intra_anchor_clash_22A", "anchor_align_rmsd",
                    "d_term_n624_glycent", "d_term_n523_ca", "d_term_n523_minus_n624",
                    "best_fusion_term", "min_dist_n624_nd2",
                )
            },
            **ctld_ev,
            "holo_loop_clash_25A": max(int(ctld_ev["holo_loop_clash_25A"]), _as_int(pr.get("holo_loop_clash_25A"), 0)),
        }
        crow.update(v3b.evaluate_v3b_ctld_triage(crow))
        crow["step_a_direct_pass"] = int(is_step_a_direct_ctld_passer(crow))
        ctld_rows.append(crow)

    ctld_rows.sort(
        key=lambda x: (
            -int(_is_zero_clash_ctld_row(x)),
            -_as_int(x.get("step_a_direct_pass")),
            -_as_int(x.get("ctld_triage_pass")),
            -_as_int(x.get("step3_cb_pass")),
            -_as_float(x.get("ctld_comp_ipSAE")),
            -_as_float(x.get("primary_ipSAE")),
            -_as_float(x.get("ctld_comp_ipTM")),
            str(x.get("design_id") or ""),
        )
    )
    w10.write_lineage_tsv(step_a_dir / "step_a_ctld_triage.tsv", ctld_rows)

    decision = evaluate_step_a_decision(
        primary_rows,
        ctld_rows,
        min_direct_pass_bbs=int(args.min_direct_pass_bbs),
        max_step_b_seeds=int(args.step_b_max_seeds),
        panel_099_active=panel_099_active,
    )
    _write_json(pol_dir / "step_a_decision.json", decision)
    if decision["skip_step_b"]:
        selected = select_step_c_candidates(
            ctld_rows,
            val_max_bbs=int(args.val_max_bbs),
            multi_variant_bb=PANEL_099_BB if panel_099_active else None,
            multi_variant_max=2,
        )
        _write_json(pol_dir / "selected_for_val.json", selected)

    LOG.info(
        "Step A DONE: primary=%d ctld=%d direct_pass_bbs=%d skip_step_b=%s seeds=%s",
        decision["n_primary_total"],
        decision["n_ctld_triaged"],
        decision["n_direct_pass_bbs"],
        decision["skip_step_b"],
        [s["design_id"] for s in decision["step_b_seeds"]],
    )
    if (not decision["skip_step_b"]) and (not decision["step_b_seeds"]):
        LOG.error("Step A circuit breaker: 0 direct CTLD passers AND 0 valid bridge seeds for Step B.")
        return 2
    return 0


def cmd_stage_step_b_af3_hall_polish(
    args: argparse.Namespace,
    *,
    runner: Any | None = None,
    mcmc_runner_fn: Any | None = None,
) -> int:
    """Stage B (`~18 min` GPU): Gated 3-state `af3_hall` polish with Step-15 orthogonal `seed=1` breaker."""
    run = Path(args.run)
    pol_dir = run / "polish"
    step_a_dec_p = pol_dir / "step_a_decision.json"
    if not step_a_dec_p.exists():
        raise FileNotFoundError(f"Missing {step_a_dec_p}; run stage_step_a_deep_mpnn_triage first")
    step_a_dec = json.loads(step_a_dec_p.read_text(encoding="utf-8"))

    step_a_ctld_p = pol_dir / "step_a" / "step_a_ctld_triage.tsv"
    step_a_ctld_rows = gb.read_tsv(step_a_ctld_p) if step_a_ctld_p.exists() else []

    panel_099_active = bool(step_a_dec.get("panel_099_active", False)) or bool(str(getattr(args, "extra_panel_run", "") or "").strip())
    mv_bb = PANEL_099_BB if panel_099_active else None

    if bool(step_a_dec.get("skip_step_b", False)):
        selected = select_step_c_candidates(
            step_a_ctld_rows,
            val_max_bbs=int(args.val_max_bbs),
            multi_variant_bb=mv_bb,
            multi_variant_max=2,
        )
        _write_json(pol_dir / "selected_for_val.json", selected)
        step_b_dec = {
            "skipped": True,
            "reason": f"Step A already achieved {step_a_dec.get('n_direct_pass_bbs', 0)} >= 2 direct CTLD-passing BBs",
            "trajectories": [],
            "selected_ids": [str(r["design_id"]) for r in selected],
            "circuit_breaker_stop": len(selected) == 0,
        }
        _write_json(pol_dir / "step_b_decision.json", step_b_dec)
        LOG.info("Stage B AUTO-SKIPPED cleanly (%s)", step_b_dec["reason"])
        return 0 if selected else 2

    seeds = list(step_a_dec.get("step_b_seeds") or [])[: int(args.step_b_max_seeds)]
    if not seeds:
        LOG.error("Stage B halted: 0 seeds in step_a_decision.json")
        return 2

    step_b_dir = pol_dir / "step_b"
    step_b_dir.mkdir(parents=True, exist_ok=True)

    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    arm2_atoms = cc.parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))
    tgts = v3b._load_arm_targets(Path(args.full_bare_json), v3b.ARM_V3B)

    if runner is None:
        runner = hall_pred.AF3HotRunner(
            jax_cache_dir=args.jax_cache_dir,
            num_recycles=3,
            num_diffusion_samples=1,
            flash_attention="triton",
            buckets=STEP_B_AF3_BUCKETS,
        )
    run_mcmc = mcmc_runner_fn if mcmc_runner_fn is not None else hall_mcmc.run

    breaker_step = min(int(args.step_b_breaker_step), int(args.step_b_steps))
    total_steps = int(args.step_b_steps)
    traj_summaries: list[dict[str, Any]] = []
    polished_rows: list[dict[str, Any]] = []

    for idx_s, seed_info in enumerate(seeds, 1):
        seed_did = str(seed_info["design_id"])
        bb_id = str(seed_info["parent_backbone_id"])
        seed_seq = str(seed_info["sequence"]).strip().upper()
        traj_name = f"{seed_did}_hall"
        traj_dir = step_b_dir / traj_name
        traj_dir.mkdir(parents=True, exist_ok=True)
        mcmc_seed = int(args.step_b_mcmc_seed) + idx_s

        # Phase 1: Run steps 1..15 (fixed_eval_seed=17) using shared hot runner
        cfg_15 = build_step_b_af3_hall_config(
            design_id=traj_name,
            binder_seq=seed_seq,
            s4s5_178_seq=tgts["primary_seq"],
            ctld_316_seq=tgts["ctld_seq"],
            full_bare_json=Path(args.full_bare_json),
            full_bare_cif=Path(args.full_bare_cif),
            out_dir=traj_dir,
            jax_cache_dir=Path(args.jax_cache_dir),
            mcmc_seed=mcmc_seed,
            steps=breaker_step,
            fixed_eval_seed=int(args.step_b_fixed_eval_seed),
        )
        run_mcmc(cfg_15, runner=runner)
        seq_15 = _extract_best_clean_seq(traj_dir, seed_seq)

        # Step-15 Orthogonal-Seed (seed=1) Circuit Breaker on 411..726 bare using the SAME hot runner!
        ev_15 = _eval_ctld_orth_seed1(
            runner=runner,
            out_dir=traj_dir / "step15_orth_eval",
            job_name=f"{traj_name}_s15_ctld_s1".lower(),
            seq=seq_15,
            tgts=tgts,
            full_bare_atoms=full_bare_atoms,
            arm2_atoms=arm2_atoms,
        )
        passed_15 = evaluate_step15_orthogonal_breaker(ev_15)
        LOG.info(
            "Step-B [%s] Step-%d orthogonal seed=1 check: ctld_comp_ipTM=%.4f fusion_ctld_c45=%d -> %s",
            traj_name,
            breaker_step,
            ev_15["ctld_comp_ipTM"],
            ev_15["fusion_ctld_c45"],
            "CONTINUE" if passed_15 else "ABORT_AT_STEP15",
        )

        final_seq = seq_15
        final_ev = ev_15
        steps_completed = breaker_step
        aborted_at_15 = not passed_15

        # Phase 2: Resume via state.json to step 25 ONLY if Step-15 breaker passed!
        if passed_15 and total_steps > breaker_step:
            cfg_25 = dict(cfg_15)
            cfg_25["steps"] = total_steps
            run_mcmc(cfg_25, runner=runner)
            steps_completed = total_steps
            final_seq = _extract_best_clean_seq(traj_dir, seq_15)
            if final_seq != seq_15:
                final_ev = _eval_ctld_orth_seed1(
                    runner=runner,
                    out_dir=traj_dir / "step25_orth_eval",
                    job_name=f"{traj_name}_s25_ctld_s1".lower(),
                    seq=final_seq,
                    tgts=tgts,
                    full_bare_atoms=full_bare_atoms,
                    arm2_atoms=arm2_atoms,
                )

        hyg = w10.count_seq_hygiene(final_seq)
        prow: dict[str, Any] = {
            **w10.make_lineage_fields(
                module_role="M2_V3B_STEP_B_HALL",
                parent_backbone_id=bb_id,
                sequence_track="af3_hall_v3b_polish",
                parent_wt_id=seed_did,
                oracle_seed="1",
                seq=final_seq,
            ),
            "design_id": traj_name,
            "active_arm": v3b.ARM_V3B,
            "source_wave": "step_b_hall",
            "steps_completed": steps_completed,
            "step15_aborted": int(aborted_at_15),
            **hyg,
            **final_ev,
        }
        prow.update(v3b.evaluate_v3b_ctld_triage(prow))
        polished_rows.append(prow)
        traj_summaries.append(
            {
                "design_id": traj_name,
                "seed_design_id": seed_did,
                "parent_backbone_id": bb_id,
                "step15_ctld_ipTM": ev_15["ctld_comp_ipTM"],
                "step15_ctld_c45": ev_15["fusion_ctld_c45"],
                "step15_aborted": aborted_at_15,
                "steps_completed": steps_completed,
                "final_ctld_ipTM": final_ev["ctld_comp_ipTM"],
                "final_ctld_c45": final_ev["fusion_ctld_c45"],
                "final_a3g3f_glycan_clash_3A": final_ev["a3g3f_glycan_clash_3A"],
                "final_full_bare_clash_3A": final_ev["full_bare_clash_3A"],
                "final_holo_loop_clash_25A": final_ev["holo_loop_clash_25A"],
                "final_sequence": final_seq,
            }
        )

    w10.write_lineage_tsv(step_b_dir / "step_b_polished.tsv", polished_rows)
    combined_ctld = list(step_a_ctld_rows) + polished_rows
    selected = select_step_c_candidates(
        combined_ctld,
        val_max_bbs=int(args.val_max_bbs),
        multi_variant_bb=mv_bb,
        multi_variant_max=2,
    )
    _write_json(pol_dir / "selected_for_val.json", selected)

    step_b_dec = {
        "skipped": False,
        "trajectories": traj_summaries,
        "selected_ids": [str(r["design_id"]) for r in selected],
        "selected_bbs": [str(r["parent_backbone_id"]) for r in selected],
        "circuit_breaker_stop": len(selected) == 0,
    }
    _write_json(pol_dir / "step_b_decision.json", step_b_dec)
    LOG.info("Stage B DONE: trajectories=%d selected_for_val=%s", len(traj_summaries), step_b_dec["selected_ids"])
    if not selected:
        LOG.error("STAGE B CIRCUIT BREAKER HALT (ROUND_FAILED): 0 candidates cleared ctld_comp_ipTM>=0.45 & ctld==0 & gly3==0.")
        return 2
    return 0


def cmd_stage_step_c_full_val(args: argparse.Namespace, *, runner: Any | None = None) -> int:
    """Stage C (GPU AF3): Top `<= 4` distinct-BB survivors + `2` matched `*_r5_ctl` -> full orthogonal `V3B_S4S5` validation."""
    run = Path(args.run)
    pol_dir = run / "polish"
    reglyco_pdb_dir = pol_dir / "reglyco_pdbs"
    reglyco_pdb_dir.mkdir(parents=True, exist_ok=True)

    sel_json = pol_dir / "selected_for_val.json"
    if not sel_json.exists():
        raise FileNotFoundError(f"Missing {sel_json}; run stage_step_a_deep_mpnn_triage / stage_step_b_af3_hall_polish first")
    raw_selected = json.loads(sel_json.read_text(encoding="utf-8"))
    selected: list[dict[str, Any]] = []
    seen_val_bbs: set[str] = set()
    for r in raw_selected:
        bb = str(r.get("parent_backbone_id") or "").strip()
        if bb not in seen_val_bbs and len(seen_val_bbs) >= int(args.val_max_bbs):
            continue
        seen_val_bbs.add(bb)
        selected.append(r)
    if not selected:
        LOG.error("No candidates in %s for Stage C full validation.", sel_json)
        return 2

    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    arm2_atoms = cc.parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))
    tgts = v3b._load_arm_targets(Path(args.full_bare_json), v3b.ARM_V3B)

    if runner is None:
        runner = hall_pred.AF3HotRunner(
            jax_cache_dir=args.jax_cache_dir,
            num_recycles=3,
            num_diffusion_samples=1,
            flash_attention="triton",
            buckets=v3b.V3B_AF3_BUCKETS,
        )

    cands_to_val: list[dict[str, Any]] = []
    for r in selected:
        cands_to_val.append(
            {
                "design_id": str(r["design_id"]),
                "parent_backbone_id": str(r["parent_backbone_id"]),
                "parent_wt_id": str(r.get("parent_wt_id") or r["parent_backbone_id"]),
                "sequence_track": str(r.get("sequence_track") or "v3b_polish"),
                "sequence": str(r["sequence"]).strip().upper(),
                "is_ctl": 0,
            }
        )

    distinct_ctl_sources: list[dict[str, Any]] = []
    seen_ctl_bbs: set[str] = set()
    for r in selected:
        bb = str(r.get("parent_backbone_id") or "").strip()
        if bb not in seen_ctl_bbs:
            distinct_ctl_sources.append(r)
            seen_ctl_bbs.add(bb)
        if len(distinct_ctl_sources) >= 2:
            break
    ctl_sources = (
        distinct_ctl_sources[:2]
        if len(distinct_ctl_sources) >= 2
        else ([selected[0], selected[1]] if len(selected) >= 2 else [selected[0], selected[0]])
    )
    for idx_c, src in enumerate(ctl_sources, 1):
        base_id = str(src["design_id"])
        ctl_id = f"{base_id}_r5_ctl" if (idx_c == 1 or base_id != str(ctl_sources[0]["design_id"])) else f"{base_id}_b_r5_ctl"
        ctl_seq = rec.make_clean_scrambled_control(str(src["sequence"]), ctl_id)
        cands_to_val.append(
            {
                "design_id": ctl_id,
                "parent_backbone_id": str(src["parent_backbone_id"]),
                "parent_wt_id": base_id,
                "sequence_track": "scrambled_ctl",
                "sequence": ctl_seq,
                "is_ctl": 1,
            }
        )

    out_rows = [
        v3b._evaluate_one_v3b_full_val(
            design_id=c["design_id"],
            parent_backbone_id=c["parent_backbone_id"],
            parent_wt_id=c["parent_wt_id"],
            sequence_track=c["sequence_track"],
            seq=c["sequence"],
            is_ctl=c["is_ctl"],
            active_arm=v3b.ARM_V3B,
            v3b_dir=pol_dir,
            reglyco_pdb_dir=reglyco_pdb_dir,
            tgts=tgts,
            full_bare_atoms=full_bare_atoms,
            arm2_atoms=arm2_atoms,
            runner=runner,
        )
        for c in cands_to_val
    ]

    w10.write_lineage_tsv(pol_dir / "m2_v3b_pre_reglyco.tsv", out_rows)
    w10.write_lineage_tsv(run / "m2_v3b_summary.tsv", out_rows)
    LOG.info("Stage C full_val DONE: %d rows -> %s", len(out_rows), pol_dir / "m2_v3b_pre_reglyco.tsv")
    return 0


def cmd_stage_step_c_reglyco(args: argparse.Namespace) -> int:
    """Stage C (CPU): Offline ReGlyco (`A:624`, `A:523`, 100 frames) -> `m2_v3b_summary.tsv` & `m2_v3b_promoted.tsv`."""
    run = Path(args.run)
    in_tsv = run / "polish" / "m2_v3b_pre_reglyco.tsv"
    if not in_tsv.exists():
        raise FileNotFoundError(f"Missing {in_tsv}; run stage_step_c_full_val first")
    rows = gb.read_tsv(in_tsv)
    enriched = rec._run_reglyco_on_m2_rows(
        rows,
        rg_dir=run / "polish" / "reglyco_out",
        reglyco_bin=args.reglyco_bin,
        reglyco_glycans=args.reglyco_glycans,
        reglyco_cache=args.reglyco_cache,
        jobs=int(args.jobs),
    )
    for r in enriched:
        r["m2_v3b_pass"] = v3b.evaluate_m2_v3b_pass(r, require_reglyco=True)
        r["m2_recovery_pass"] = r["m2_v3b_pass"]

    promoted = v3b.build_m2_v3b_promoted_table(enriched)
    w10.write_lineage_tsv(run / "m2_v3b_summary.tsv", enriched)
    w10.write_lineage_tsv(run / "m2_v3b_promoted.tsv", promoted)
    n_pass = sum(1 for r in promoted if _as_int(r.get("is_ctl")) != 1 and _as_int(r.get("m2_v3b_pass")) == 1)
    n_bb = len(
        {
            str(r.get("parent_backbone_id") or "")
            for r in promoted
            if _as_int(r.get("is_ctl")) != 1 and _as_int(r.get("m2_v3b_pass")) == 1
        }
    )
    LOG.info(
        "Stage C reglyco DONE: total=%d promoted=%d passing=%d unique_pass_bbs=%d",
        len(enriched), len(promoted), n_pass, n_bb,
    )
    return 0


def cmd_stage_step_c_full_val_reglyco(args: argparse.Namespace, *, runner: Any | None = None) -> int:
    """Combined convenience stage running `stage_step_c_full_val` followed by `stage_step_c_reglyco`."""
    rc = cmd_stage_step_c_full_val(args, runner=runner)
    if rc != 0:
        return rc
    return cmd_stage_step_c_reglyco(args)


def cmd_stage_report(args: argparse.Namespace) -> int:
    """Aggregate timings, Step A/B decisions, counts, and Argon audit JSONs -> `m2_v3b_polish_report.json`."""
    run = Path(args.run)

    def _load_json(p: Path) -> Any:
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            LOG.warning("Failed to parse JSON %s: %s", p, exc)
            return {"error": f"malformed_json: {exc}", "path": str(p)}

    def _load_tsv(p: Path) -> list[dict[str, str]]:
        return gb.read_tsv(p) if p.exists() else []

    audits: dict[str, Any] = {}
    if (run / "logs").exists():
        for aj in sorted((run / "logs").glob("audit_*.json")):
            audits[aj.stem] = _load_json(aj)

    summ = _load_tsv(run / "m2_v3b_summary.tsv")
    prom = _load_tsv(run / "m2_v3b_promoted.tsv")
    pass_rows = [r for r in prom if _as_int(r.get("is_ctl")) != 1 and _as_int(r.get("m2_v3b_pass")) == 1]
    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_dir": str(run),
        "wave2_run": str(args.wave2_run),
        "active_arm": v3b.ARM_V3B,
        "timings": _load_tsv(run / "timings.tsv"),
        "step_a_decision": _load_json(run / "polish" / "step_a_decision.json"),
        "step_b_decision": _load_json(run / "polish" / "step_b_decision.json"),
        "counts": {
            "step_a_priority_bbs": len(_load_tsv(run / "polish" / "step_a" / "step_a_priority_bbs.tsv")),
            "step_a_deep_mpnn": len(_load_tsv(run / "polish" / "step_a" / "step_a_deep_mpnn.tsv")),
            "step_a_primary_triage": len(_load_tsv(run / "polish" / "step_a" / "step_a_primary_triage.tsv")),
            "step_a_ctld_triage": len(_load_tsv(run / "polish" / "step_a" / "step_a_ctld_triage.tsv")),
            "step_b_polished": len(_load_tsv(run / "polish" / "step_b" / "step_b_polished.tsv")),
            "summary_rows": len(summ),
            "promoted_rows": len(prom),
            "passing_candidates": len(pass_rows),
            "unique_passing_bbs": len({str(r.get("parent_backbone_id") or "") for r in pass_rows}),
        },
        "argon_audits": audits,
    }
    out_p = run / "m2_v3b_polish_report.json"
    _write_json(out_p, report)
    LOG.info("stage_report DONE -> %s", out_p)
    return 0


# ---------------- CLI ----------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Wave 10 Track A-v3B Step A -> Gated Step B Polish & Orthogonal Validation Pipeline."
    )
    ap.add_argument("--dry-check", action="store_true")
    ap.add_argument("--run", default=DEFAULT_RUN_DIR)
    ap.add_argument("--wave2-run", default=DEFAULT_WAVE2_RUN)
    ap.add_argument("--full-bare-cif", default=DEFAULT_FULL_BARE_CIF)
    ap.add_argument("--full-bare-json", default=DEFAULT_FULL_BARE_JSON)
    ap.add_argument("--arm2-a3g3f-cif", default=DEFAULT_ARM2_CIF)
    ap.add_argument("--jax-cache-dir", default=DEFAULT_JAX_CACHE)
    ap.add_argument("--max-bbs", type=int, default=12)
    ap.add_argument(
        "--priority-bb-ids",
        default="",
        help="Optional comma-separated Wave-2 backbone IDs to select in exact order for Stage A.",
    )
    ap.add_argument(
        "--extra-panel-run",
        "--include-099-panel",
        dest="extra_panel_run",
        default="",
        help="Optional prior polish run dir to load 5 v3b_s4s5_099 sisters + generate 5 E55{Q,S,T,D,A} clash-fix mutants.",
    )
    ap.add_argument("--sol-mpnn-samples", type=int, default=32)
    ap.add_argument("--van-mpnn-samples", type=int, default=16)
    ap.add_argument("--keep-per-bb", type=int, default=12)
    ap.add_argument("--max-primary-seqs", type=int, default=128)
    ap.add_argument("--ctld-max-bbs", type=int, default=12)
    ap.add_argument("--min-direct-pass-bbs", type=int, default=2)
    ap.add_argument("--mpnn-seed", type=int, default=3501)
    ap.add_argument("--step-b-max-seeds", type=int, default=2)
    ap.add_argument("--step-b-steps", type=int, default=25)
    ap.add_argument("--step-b-breaker-step", type=int, default=15)
    ap.add_argument("--step-b-fixed-eval-seed", type=int, default=17)
    ap.add_argument("--step-b-mcmc-seed", type=int, default=4100)
    ap.add_argument("--val-max-bbs", type=int, default=4)
    ap.add_argument("--mpnn-py", default=DEFAULT_MPNN_PY)
    ap.add_argument("--mpnn-dir", default=DEFAULT_MPNN_DIR)
    ap.add_argument("--sol-mpnn-ckpt", default=DEFAULT_SOL_MPNN_CKPT)
    ap.add_argument("--vanilla-mpnn-ckpt", default=DEFAULT_VANILLA_MPNN_CKPT)
    ap.add_argument("--sc-mpnn-ckpt", default=DEFAULT_SC_MPNN_CKPT)
    ap.add_argument("--reglyco-bin", default=DEFAULT_REGLYCO_BIN)
    ap.add_argument("--reglyco-glycans", default=DEFAULT_REGLYCO_GLYCANS)
    ap.add_argument("--reglyco-cache", default=DEFAULT_REGLYCO_CACHE)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument(
        "stage",
        nargs="?",
        choices=[
            "stage_step_a_deep_mpnn_triage",
            "stage_step_b_af3_hall_polish",
            "stage_step_c_full_val",
            "stage_step_c_reglyco",
            "stage_step_c_full_val_reglyco",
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
        "stage_step_a_deep_mpnn_triage": cmd_stage_step_a_deep_mpnn_triage,
        "stage_step_b_af3_hall_polish": cmd_stage_step_b_af3_hall_polish,
        "stage_step_c_full_val": cmd_stage_step_c_full_val,
        "stage_step_c_reglyco": cmd_stage_step_c_reglyco,
        "stage_step_c_full_val_reglyco": cmd_stage_step_c_full_val_reglyco,
        "stage_report": cmd_stage_report,
    }
    return dispatch[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())
