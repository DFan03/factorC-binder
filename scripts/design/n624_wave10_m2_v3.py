#!/usr/bin/env python3
"""Wave 10 Track A-v3 M2 Recovery Pipeline (`Option V3-A`: Concave `Sushi4 + LCCL` `Pocket #1`).

Implements `glyco_binders/docs/WAVE10_M2_RECOVERY_V3_DIAGNOSIS.md` (§1.3, §4, §5, §6):
  - `stage_v3_step0_apo`: Slice `LCCL+CTLD+Sushi4 (fb 305..611, 307 aa)` seq + MSA (A3M
    lowercase-insertion safe) from `full_bare_data.json`, run single-seed AF3 apo (`bucket 384`),
    verify `LCCL (1..95) + Sushi4 (245..307)` 158-CA RMSD `<= 2.0 A` & contact recall `>= 70%`
    vs `full_bare_model.cif`. Hard exit `2` with `step0_decision.json` if `CA RMSD > 2.0 A`.
  - `stage_v3_gen_mpnn`: Build void-centered `Pocket #1` crop (`R=28 A`, `real_seq`, `141` aa
    + `146` `A3G3F` atoms + `70-95 aa` binder = `382 <= 384` tok), generate `24` RFD4-Proteina
    v0.0.3 BBs (`bs=2`, `seed=3201`, distinct `run_name_` for `bs=2`/`bs=1` OOM fallback, raise
    if `0` CIFs), evaluate TRUE `full_bare_model.cif` + 12-sugar `arm2_a3g3f_model.cif` pre-MPNN
    gates, enforce Step-1 circuit breaker (`0/24` -> halt exit `2`), then multi-chain
    `SolubleMPNN` (`--bias_AA "C:-100,P:-100,A:-0.5"`, top `<= 8` BBs -> `<= 2` unique `0/0/0`
    `ala_frac <= 0.25` seqs/BB = `<= 16` seqs).
  - `stage_v3_bare_triage`: Single `AF3HotRunner` (`buckets=(256, 384, 512, 768)`) bare triage
    on contiguous `LCCL+CTLD+Sushi4 (305..611)` (`seed=1`) for all `<= 16` seqs. Enforces Step-3
    circuit breaker (`0/16` reaching `bare_ipTM >= 0.45, fusion_ctld_c45 == 0, m2_sushi4_c45 >= 10`
    -> `step3_decision.json` + exit `2`).
  - `stage_v3_full_val`: Top `<= 4` distinct passing BBs (`1` seq/BB) + `2` matched `*_r5_ctl`
    (`0/0/0`, `is_ctl=1`) on `LCCL+CTLD+Sushi4 + 12-sugar A3G3F` (`N624 = A:295`, bucket `768`,
    `seed=1` + `seed=2,3` on passers with `glyco_ipTM >= 0.65, ctld == 0, fb3 == 0`), `apo` (`256`),
    `homodimer` (`256`), `full_bare` clash (`== 0`), `anchor_bsa_total`, `sushi4_bsa`, globularity,
    `d_term_glycent`, plus optional `--enable-polish` §5 Step-4 conditional polisher hook.
  - `stage_v3_reglyco`: Offline CPU `ReGlyco` (`A:624` & `A:523`, 100 frames) -> `m2_v3_summary.tsv`
    + `m2_v3_promoted.tsv`.
  - `stage_report`: Aggregate timings, circuit-breaker decisions, summary tables, and Argon audits
    into `m2_v3_report.json`.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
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
import n624_wave10_dryrun as w10  # noqa: E402
import n624_wave10_recovery_dryrun as rec  # noqa: E402
import prep_m2_sushi345_crop as prep_m2  # noqa: E402
from af3_hall import config as hall_cfg  # noqa: E402
from af3_hall import mcmc as hall_mcmc  # noqa: E402
from af3_hall import predictor as hall_pred  # noqa: E402
from af3_hall import scoring as hall_score  # noqa: E402

LOG = logging.getLogger("n624_wave10_m2_v3")

# ---------------- Default Server Paths & Contiguous 305..611 Constants ----------------
DEFAULT_RUN_DIR = "<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m2_v3"
DEFAULT_FULL_BARE_CIF = rec.DEFAULT_FULL_BARE_CIF
DEFAULT_FULL_BARE_JSON = rec.DEFAULT_FULL_BARE_JSON
DEFAULT_ARM2_CIF = rec.DEFAULT_ARM2_CIF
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

# Contiguous LCCL+CTLD+Sushi4 module (`full_bare 305..611`, 307 aa, 7 intact disulfides, 0 unpaired Cys)
FULL_BARE_LEN = 994
TARGET_FB_START = 305
TARGET_FB_END = 611
TARGET_LEN = TARGET_FB_END - TARGET_FB_START + 1  # 307 aa
TARGET_LCCL_RANGE: tuple[int, int] = (1, 95)      # fb 305..399 (95 aa)
TARGET_CTLD_RANGE: tuple[int, int] = (107, 244)   # fb 411..548 (138 aa)
TARGET_S4_RANGE: tuple[int, int] = (245, 307)     # fb 549..611 (63 aa)
TARGET_N523_POS = 194                             # fb 498 (UniProt 523)
TARGET_N624_POS = 295                             # fb 599 (UniProt 624)

FB_LCCL_RANGE: tuple[int, int] = (305, 399)
FB_CTLD_RANGE: tuple[int, int] = (411, 548)
FB_S4_RANGE: tuple[int, int] = (549, 611)

V3_AF3_BUCKETS: tuple[int, ...] = (256, 384, 512, 768)
V3_POLISH_LOSSES = (
    "protein_iptm,ipsae_min,sushi4_contact_loss,arm2_ctld_pen,"
    "plddt,ctld_clash,rg,solubility"
)
V3_POLISH_WEIGHTS = "2.2,1.2,1.0,1.5,0.4,0.4,0.3,0.4"


def _as_float(val: Any, default: float = 0.0) -> float:
    return rec._as_float(val, default)


def _as_int(val: Any, default: int = 0) -> int:
    return rec._as_int(val, default)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# ---------------- Pure Geometry, MSA Slicing & Scoring Helpers ----------------
def slice_lccl_ctld_sushi4_msa(
    full_bare_json: Path | Mapping[str, Any],
    *,
    fb_start: int = TARGET_FB_START,
    fb_end: int = TARGET_FB_END,
) -> tuple[str, tuple[str, str, list[Any]]]:
    """Slice contiguous `LCCL+CTLD+Sushi4 (fb 305..611, 307 aa)` sequence & A3M MSAs safely.

    Uses `af3_hall.predictor.extract_msa_fields` (`crop_a3m_row`) so lowercase A3M insertions
    are handled without column-index drift, and verifies every cropped row has exact query width.
    """
    if isinstance(full_bare_json, (str, Path)):
        payload = json.loads(Path(full_bare_json).read_text(encoding="utf-8"))
    else:
        payload = dict(full_bare_json)

    prot: Mapping[str, Any] = payload
    if "sequences" in payload:
        for ent in payload["sequences"]:
            if isinstance(ent, Mapping) and "protein" in ent:
                prot = ent["protein"]
                break

    fb_seq = str(prot.get("sequence") or "").strip().upper()
    if len(fb_seq) < int(fb_end):
        raise ValueError(f"full_bare_data.json sequence length {len(fb_seq)} < {fb_end}")

    target_seq = fb_seq[int(fb_start) - 1 : int(fb_end)]
    exp_len = int(fb_end) - int(fb_start) + 1
    if len(target_seq) != exp_len:
        raise ValueError(f"Sliced target_seq length {len(target_seq)} != {exp_len}")
    if (fb_start, fb_end) == (TARGET_FB_START, TARGET_FB_END):
        if target_seq[TARGET_N624_POS - 1] != "N":
            raise ValueError(
                f"Expected N at 1-based pos {TARGET_N624_POS} (N624), got {target_seq[TARGET_N624_POS - 1]!r}"
            )
        if target_seq[TARGET_N523_POS - 1] != "N":
            raise ValueError(
                f"Expected N at 1-based pos {TARGET_N523_POS} (N523), got {target_seq[TARGET_N523_POS - 1]!r}"
            )

    unpaired, paired, templates = hall_pred.extract_msa_fields(payload, target_seq)
    for label, a3m_txt in (("unpairedMsa", unpaired), ("pairedMsa", paired)):
        if not a3m_txt.strip():
            continue
        recs = hall_pred.parse_a3m(a3m_txt)
        if not recs:
            raise ValueError(f"Empty parsed A3M for {label}")
        q_cols = "".join(ch for ch in recs[0][1] if not ch.islower()).upper()
        if q_cols != target_seq:
            raise ValueError(f"{label} query row mismatch after slicing (len={len(q_cols)})")
        for idx, (_, row) in enumerate(recs):
            n_match = sum(1 for ch in row if not ch.islower())
            if n_match != exp_len:
                raise ValueError(
                    f"{label} row {idx} has {n_match} non-lowercase columns != {exp_len}"
                )
    return target_seq, (unpaired, paired, list(templates))


def build_target_307_apo_af3_json(
    *,
    name: str,
    target_seq: str,
    target_msa_fields: tuple[str, str, list[Any]] | None = None,
    seed: int = 1,
) -> dict[str, Any]:
    """Build single-chain AF3 v1 JSON for apo `LCCL+CTLD+Sushi4 (305..611)` fold-fidelity check."""
    t_seq = str(target_seq).strip().upper()
    if target_msa_fields is not None:
        unpaired, paired, templates = target_msa_fields
    else:
        unpaired, paired, templates = f">A\n{t_seq}\n", "", []
    return {
        "name": str(name).lower(),
        "modelSeeds": [int(seed)],
        "dialect": "alphafold3",
        "version": 1,
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": t_seq,
                    "unpairedMsa": unpaired,
                    "pairedMsa": paired,
                    "templates": list(templates),
                }
            }
        ],
    }


def _domain_res_pairs_within_cutoff(
    atoms: Sequence[Mapping[str, Any]],
    *,
    range1: tuple[int, int],
    range2: tuple[int, int],
    chain_id: str = "A",
    cutoff: float = 4.5,
) -> set[tuple[int, int]]:
    """Return set of `(r1 - range1[0], r2 - range2[0])` heavy-atom residue contacts `< cutoff`."""
    r1_map: dict[int, list[np.ndarray]] = {}
    r2_map: dict[int, list[np.ndarray]] = {}
    for a in atoms:
        if str(a.get("chain")) != str(chain_id) or str(a.get("group", "ATOM")).upper() != "ATOM":
            continue
        r = int(a["resnum"])
        if range1[0] <= r <= range1[1]:
            r1_map.setdefault(r, []).append(np.asarray(a["xyz"], dtype=np.float64))
        elif range2[0] <= r <= range2[1]:
            r2_map.setdefault(r, []).append(np.asarray(a["xyz"], dtype=np.float64))
    pairs: set[tuple[int, int]] = set()
    c2 = float(cutoff) ** 2
    for r1, p1 in r1_map.items():
        a1 = np.vstack(p1)
        for r2, p2 in r2_map.items():
            a2 = np.vstack(p2)
            d2 = ((a1[:, None, :] - a2[None, :, :]) ** 2).sum(axis=-1)
            if float(d2.min()) < c2:
                pairs.add((r1 - range1[0], r2 - range2[0]))
    return pairs


def evaluate_step0_fold_fidelity(
    apo_cif: Path,
    full_bare_atoms: Sequence[Mapping[str, Any]],
    *,
    confidences: Mapping[str, Any] | None = None,
    max_rmsd: float = 2.0,
    min_contact_recall: float = 0.70,
    contact_cutoff: float = 4.5,
) -> dict[str, Any]:
    """Compute `LCCL (1..95) + Sushi4 (245..307)` 158-CA RMSD & contact recall vs `full_bare_model.cif`."""
    apo_atoms = cc.parse_struct_heavy_atoms(Path(apo_cif))
    apo_ca = {
        int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64)
        for a in apo_atoms
        if str(a.get("chain")) == "A" and str(a.get("atom")).strip() == "CA"
    }
    fb_ca = {
        int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64)
        for a in full_bare_atoms
        if str(a.get("chain")) == "A" and str(a.get("atom")).strip() == "CA"
    }

    def _subset_rmsd(pred_nums: Sequence[int]) -> tuple[float, int]:
        pairs = [
            (r, r + TARGET_FB_START - 1)
            for r in pred_nums
            if r in apo_ca and (r + TARGET_FB_START - 1) in fb_ca
        ]
        if len(pairs) < 3:
            return 99.9, len(pairs)
        mob = np.asarray([apo_ca[p[0]] for p in pairs], dtype=np.float64)
        tgt = np.asarray([fb_ca[p[1]] for p in pairs], dtype=np.float64)
        _, _, rmsd = cc.kabsch_align(mob, tgt)
        return round(float(rmsd), 4), len(pairs)

    lccl_nums = list(range(TARGET_LCCL_RANGE[0], TARGET_LCCL_RANGE[1] + 1))
    s4_nums = list(range(TARGET_S4_RANGE[0], TARGET_S4_RANGE[1] + 1))
    anchor_nums = lccl_nums + s4_nums
    all_nums = list(range(1, TARGET_LEN + 1))

    anchor_rmsd, n_anchor_ca = _subset_rmsd(anchor_nums)
    lccl_rmsd, _ = _subset_rmsd(lccl_nums)
    s4_rmsd, _ = _subset_rmsd(s4_nums)
    full_rmsd, _ = _subset_rmsd(all_nums)

    ref_pairs = _domain_res_pairs_within_cutoff(
        full_bare_atoms, range1=FB_LCCL_RANGE, range2=FB_S4_RANGE, cutoff=contact_cutoff
    )
    pred_pairs = _domain_res_pairs_within_cutoff(
        apo_atoms, range1=TARGET_LCCL_RANGE, range2=TARGET_S4_RANGE, cutoff=contact_cutoff
    )
    if ref_pairs:
        n_recalled = len(ref_pairs & pred_pairs)
        recall = round(float(n_recalled) / float(len(ref_pairs)), 4)
    else:
        n_recalled = 0
        recall = 1.0

    apo_plddt = (
        round(100.0 * float(hall_score.compute_plddt(confidences, chain_id="A")), 2)
        if confidences is not None
        else None
    )
    step0_pass = int(anchor_rmsd <= float(max_rmsd) and recall >= float(min_contact_recall))
    reasons: list[str] = []
    if anchor_rmsd > float(max_rmsd):
        reasons.append(f"lccl_s4_ca_rmsd={anchor_rmsd:.4f}>{max_rmsd:.2f}")
    if recall < float(min_contact_recall):
        reasons.append(f"lccl_s4_contact_recall={recall:.4f}<{min_contact_recall:.2f}")

    return {
        "apo_cif": str(apo_cif),
        "n_anchor_ca": int(n_anchor_ca),
        "lccl_s4_ca_rmsd": anchor_rmsd,
        "lccl_ca_rmsd": lccl_rmsd,
        "sushi4_ca_rmsd": s4_rmsd,
        "full_307_ca_rmsd": full_rmsd,
        "ref_lccl_s4_contact_pairs": len(ref_pairs),
        "pred_lccl_s4_contact_pairs": len(pred_pairs),
        "recalled_lccl_s4_contact_pairs": int(n_recalled),
        "lccl_s4_contact_recall": recall,
        "apo_target_pLDDT": apo_plddt,
        "max_rmsd_gate": float(max_rmsd),
        "min_contact_recall_gate": float(min_contact_recall),
        "step0_pass": step0_pass,
        "abort_v3a": bool(step0_pass == 0),
        "abort_reason": "; ".join(reasons) if reasons else "",
    }


def compute_anchor_bsa_total(
    binder_atoms: Sequence[Mapping[str, Any]],
    target_atoms: Sequence[Mapping[str, Any]],
    *,
    anchor_ranges: Sequence[tuple[int, int]] = (FB_LCCL_RANGE, FB_S4_RANGE),
    probe_radius: float = 1.4,
    n_points: int = 96,
) -> float:
    """Compute total BSA (A^2) between binder Chain B and combined `LCCL + Sushi4` target heavy atoms."""
    if not binder_atoms or not target_atoms:
        return 0.0
    anc_atoms = [
        a
        for a in target_atoms
        if str(a.get("chain", "A")) == "A"
        and str(a.get("group", "ATOM")).upper() == "ATOM"
        and any(int(lo) <= int(a["resnum"]) <= int(hi) for lo, hi in anchor_ranges)
    ]
    if not anc_atoms:
        return 0.0
    b_coords = np.asarray([a["xyz"] for a in binder_atoms], dtype=np.float64)
    t_coords = np.asarray([a["xyz"] for a in anc_atoms], dtype=np.float64)
    max_interact = 2.0 * (max(cc.VDW_RADII_SASA.values()) + float(probe_radius)) + 0.5
    # Restrict target atoms to <= 12 A of binder for exact SASA delta acceleration
    near_mask = np.linalg.norm(t_coords[:, None, :] - b_coords[None, :, :], axis=-1).min(axis=1) <= 12.0
    if not near_mask.any():
        return 0.0
    min_d = float(np.linalg.norm(b_coords[:, None, :] - t_coords[near_mask][None, :, :], axis=-1).min())
    if min_d > max_interact:
        return 0.0

    # Keep all anchor atoms within 12 A of the near-interface patch so SASA(target_free) matches exact full anchor
    near_t_coords = t_coords[near_mask]
    ctx_mask = np.linalg.norm(t_coords[:, None, :] - near_t_coords[None, :, :], axis=-1).min(axis=1) <= max_interact
    ctx_atoms = [anc_atoms[i] for i in np.where(ctx_mask)[0].tolist()]
    ctx_coords = np.asarray([a["xyz"] for a in ctx_atoms], dtype=np.float64)
    ctx_els = [str(a.get("el") or "C") for a in ctx_atoms]
    b_els = [str(a.get("el") or "C") for a in binder_atoms]

    sasa_t = cc.shrake_rupley_atom_sasa(ctx_coords, ctx_els, probe_radius=probe_radius, n_points=n_points)
    sasa_b = cc.shrake_rupley_atom_sasa(b_coords, b_els, probe_radius=probe_radius, n_points=n_points)
    sasa_cpx = cc.shrake_rupley_atom_sasa(
        np.vstack([ctx_coords, b_coords]),
        ctx_els + b_els,
        probe_radius=probe_radius,
        n_points=n_points,
    )
    bsa = float(sasa_t.sum() + sasa_b.sum() - sasa_cpx.sum())
    return round(max(0.0, bsa), 2)


def align_binder_to_full_bare_via_sushi4(
    holo_atoms: Sequence[Mapping[str, Any]],
    full_bare_atoms: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Transform holo Chain B heavy atoms into `full_bare_model.cif` frame via `Sushi4 (549..611)` CA alignment."""
    a_atoms = [a for a in holo_atoms if str(a["chain"]) == "A"]
    b_atoms = [a for a in holo_atoms if str(a["chain"]) == "B"]
    fb_res_comp: dict[int, str] = {}
    for a in full_bare_atoms:
        if str(a["chain"]) == "A":
            fb_res_comp.setdefault(int(a["resnum"]), str(a["comp"]).upper())
    s4_nums = list(range(FB_S4_RANGE[0], FB_S4_RANGE[1] + 1))
    s4_subseq = "".join(cc.AA3_TO_1.get(fb_res_comp[r], "X") for r in s4_nums)

    holo_res_comp: dict[int, str] = {}
    for a in a_atoms:
        holo_res_comp.setdefault(int(a["resnum"]), str(a["comp"]).upper())
    holo_ordered = sorted(holo_res_comp)
    holo_seq = "".join(cc.AA3_TO_1.get(holo_res_comp[r], "X") for r in holo_ordered)
    if set(s4_nums) <= set(holo_res_comp) and "".join(cc.AA3_TO_1.get(holo_res_comp[r], "X") for r in s4_nums) == s4_subseq:
        holo_s4_nums = s4_nums
    else:
        idx = holo_seq.find(s4_subseq)
        if idx < 0:
            raise ValueError("Sushi4 63-aa subsequence not found in holo Chain A")
        holo_s4_nums = holo_ordered[idx : idx + len(s4_subseq)]

    holo_ca = {int(a["resnum"]): a["xyz"] for a in a_atoms if str(a["atom"]).strip() == "CA"}
    fb_ca = {int(a["resnum"]): a["xyz"] for a in full_bare_atoms if str(a["chain"]) == "A" and str(a["atom"]).strip() == "CA"}
    mob = np.asarray([holo_ca[r] for r in holo_s4_nums if r in holo_ca], dtype=np.float64)
    tgt = np.asarray([fb_ca[s4_nums[k]] for k, r in enumerate(holo_s4_nums) if r in holo_ca], dtype=np.float64)
    rot, trans, _ = cc.kabsch_align(mob, tgt)
    b_hv = np.asarray([a["xyz"] for a in b_atoms], dtype=np.float64)
    b_al = b_hv @ rot + trans
    return [dict(a, xyz=b_al[i]) for i, a in enumerate(b_atoms)]


def compute_v3_pre_mpnn_full_bare_clashes(
    holo_atoms: Sequence[Mapping[str, Any]],
    b_al_atoms: Sequence[Mapping[str, Any]],
    full_bare_atoms: Sequence[Mapping[str, Any]],
    *,
    hv_cutoff: float = 3.0,
    severe_cutoff: float = 2.5,
    intra_severe_cutoff: float = 2.2,
) -> dict[str, int]:
    """Compute Pocket #1 `full_bare_clash_3A` & `full_bare_clash_25A` excluding `LCCL (305..399) U Sushi4 (549..611)`.

    Matches `score_lccl_s4_structure`: evaluates external clashes strictly against non-anchor `full_bare`
    atoms (`resnum not in 305..399 | 549..611`) and adds severe intra-anchor steric overlaps (`< 2.2 A`)
    in the RFD4 holo frame (`Chain B` vs `Chain A`) so `~2.7 A` LCCL H-bonds are not falsely penalized.
    """
    anc_fb_set = set(range(FB_LCCL_RANGE[0], FB_LCCL_RANGE[1] + 1)) | set(
        range(FB_S4_RANGE[0], FB_S4_RANGE[1] + 1)
    )
    non_anc_fb = np.asarray(
        [
            a["xyz"]
            for a in full_bare_atoms
            if not (str(a["chain"]) == "A" and int(a["resnum"]) in anc_fb_set)
        ],
        dtype=np.float64,
    )
    b_al_xyz = np.asarray([a["xyz"] for a in b_al_atoms], dtype=np.float64)
    ext_30 = cc.pair_clash_count(b_al_xyz, non_anc_fb, cutoff=float(hv_cutoff))
    ext_25 = cc.pair_clash_count(b_al_xyz, non_anc_fb, cutoff=float(severe_cutoff))

    a_holo_xyz = np.asarray(
        [a["xyz"] for a in holo_atoms if str(a["chain"]) == "A" and str(a.get("group", "ATOM")).upper() == "ATOM"],
        dtype=np.float64,
    )
    b_holo_xyz = np.asarray(
        [a["xyz"] for a in holo_atoms if str(a["chain"]) == "B" and str(a.get("group", "ATOM")).upper() == "ATOM"],
        dtype=np.float64,
    )
    intra_sev = cc.pair_clash_count(b_holo_xyz, a_holo_xyz, cutoff=float(intra_severe_cutoff))
    return {
        "full_bare_clash_3A": int(ext_30 + intra_sev),
        "full_bare_clash_25A": int(ext_25 + intra_sev),
        "full_bare_ext_clash_3A": int(ext_30),
        "intra_anchor_clash_22A": int(intra_sev),
    }


def score_lccl_s4_structure(
    cif_path: Path,
    full_bare_atoms: Sequence[Mapping[str, Any]],
    *,
    binder_chain: str = "B",
    target_chain: str = "A",
    cutoff: float = 4.5,
    clash_cutoff: float = 3.0,
) -> dict[str, Any]:
    """Score binder contacts on `LCCL (1..95)`, `Sushi4 (245..307)`, `CTLD (107..244)`, glycan, and `full_bare` clashes."""
    atoms = cc.parse_struct_heavy_atoms(Path(cif_path))
    b_atoms = [a for a in atoms if str(a["chain"]) == binder_chain and str(a.get("group", "ATOM")).upper() == "ATOM"]
    a_atoms = [a for a in atoms if str(a["chain"]) == target_chain and str(a.get("group", "ATOM")).upper() == "ATOM"]
    gly_atoms = [a for a in atoms if str(a["chain"]) in set(cc.A3G3F_ALL_SUGAR_CHAINS)]

    b_xyz = np.asarray([a["xyz"] for a in b_atoms], dtype=np.float64) if b_atoms else np.zeros((0, 3))
    s4_xyz = np.asarray(
        [a["xyz"] for a in a_atoms if TARGET_S4_RANGE[0] <= int(a["resnum"]) <= TARGET_S4_RANGE[1]],
        dtype=np.float64,
    ) if a_atoms else np.zeros((0, 3))
    lccl_xyz = np.asarray(
        [a["xyz"] for a in a_atoms if TARGET_LCCL_RANGE[0] <= int(a["resnum"]) <= TARGET_LCCL_RANGE[1]],
        dtype=np.float64,
    ) if a_atoms else np.zeros((0, 3))
    ctld_xyz = np.asarray(
        [a["xyz"] for a in a_atoms if TARGET_CTLD_RANGE[0] <= int(a["resnum"]) <= TARGET_CTLD_RANGE[1]],
        dtype=np.float64,
    ) if a_atoms else np.zeros((0, 3))
    gly_xyz = np.asarray([a["xyz"] for a in gly_atoms], dtype=np.float64) if gly_atoms else np.zeros((0, 3))

    def _pair_hits(p1: np.ndarray, p2: np.ndarray, cut: float) -> int:
        if len(p1) == 0 or len(p2) == 0:
            return 0
        dm = np.linalg.norm(p1[:, None, :] - p2[None, :, :], axis=-1)
        return int(np.sum(dm.min(axis=1) <= float(cut)))

    s4_c45 = _pair_hits(b_xyz, s4_xyz, cutoff)
    lccl_c45 = _pair_hits(b_xyz, lccl_xyz, cutoff)
    anc_xyz = (
        np.vstack([s4_xyz, lccl_xyz])
        if len(s4_xyz) and len(lccl_xyz)
        else (s4_xyz if len(s4_xyz) else lccl_xyz)
    )
    anc_c45 = _pair_hits(b_xyz, anc_xyz, cutoff)
    ctld_c45 = _pair_hits(b_xyz, ctld_xyz, cutoff)
    gly_c45 = _pair_hits(b_xyz, gly_xyz, cutoff)

    # Align predicted LCCL (1..95) + Sushi4 (245..307) CAs onto full_bare (305..399 + 549..611)
    a_ca = {int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64) for a in a_atoms if str(a["atom"]).strip() == "CA"}
    fb_ca = {
        int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64)
        for a in full_bare_atoms
        if str(a["chain"]) == "A" and str(a["atom"]).strip() == "CA"
    }
    anc_pred_nums = list(range(TARGET_LCCL_RANGE[0], TARGET_LCCL_RANGE[1] + 1)) + list(
        range(TARGET_S4_RANGE[0], TARGET_S4_RANGE[1] + 1)
    )
    common_pairs = [
        (r, r + TARGET_FB_START - 1)
        for r in anc_pred_nums
        if r in a_ca and (r + TARGET_FB_START - 1) in fb_ca
    ]
    fb_clash_3a = 999
    anchor_align_rmsd = 99.9
    if len(common_pairs) >= 3 and len(b_xyz):
        rot, trans, anchor_align_rmsd = cc.kabsch_align(
            np.asarray([a_ca[p[0]] for p in common_pairs], dtype=np.float64),
            np.asarray([fb_ca[p[1]] for p in common_pairs], dtype=np.float64),
        )
        b_fb = b_xyz @ rot + trans
        # Check whole-enzyme steric clashes against ALL full_bare residues outside the modeled LCCL+Sushi4 anchor
        # (includes 1..304 N-term/Sushi1-3, 400..548 CTLD, and 612..994 Sushi5/SerProt)
        anc_fb_set = set(range(FB_LCCL_RANGE[0], FB_LCCL_RANGE[1] + 1)) | set(
            range(FB_S4_RANGE[0], FB_S4_RANGE[1] + 1)
        )
        non_anc_fb = np.asarray(
            [
                a["xyz"]
                for a in full_bare_atoms
                if not (str(a["chain"]) == "A" and int(a["resnum"]) in anc_fb_set)
            ],
            dtype=np.float64,
        )
        ext_clash = cc.pair_clash_count(b_fb, non_anc_fb, cutoff=float(clash_cutoff))
        intra_severe = cc.pair_clash_count(b_xyz, anc_xyz, cutoff=2.2) if len(anc_xyz) else 0
        fb_clash_3a = int(ext_clash + intra_severe)

    anchor_bsa = compute_anchor_bsa_total(
        b_atoms, a_atoms, anchor_ranges=(TARGET_LCCL_RANGE, TARGET_S4_RANGE)
    )
    sushi4_bsa = cc.compute_m2_sushi4_bsa(b_atoms, a_atoms, sushi4_range=TARGET_S4_RANGE)

    return {
        "m2_sushi4_c45": int(s4_c45),
        "m2_lccl_c45": int(lccl_c45),
        "m2_anchor_c45": int(anc_c45),
        "fusion_ctld_c45": int(ctld_c45),
        "glycan_c45": int(gly_c45),
        "full_bare_clash_3A": int(fb_clash_3a),
        "full_bare_0clash_ok": int(fb_clash_3a == 0),
        "anchor_align_rmsd": round(float(anchor_align_rmsd), 4),
        "anchor_bsa_total": float(anchor_bsa),
        "sushi4_bsa": float(sushi4_bsa),
    }


def evaluate_v3_pre_mpnn_gates(
    ev: Mapping[str, Any],
    glob: Mapping[str, Any],
    anchor_bsa_total: float,
    *,
    min_anchor_bsa: float = 1250.0,
    min_sushi4_bsa: float = 450.0,
    cb_min_anchor_bsa: float = 1100.0,
) -> dict[str, int]:
    """Evaluate §5 Step-1 pre-MPNN biophysical gates & Step-1 circuit breaker criterion."""
    glob_ok = int(glob.get("globularity_ok", 0))
    anc_bsa_ok = int(
        float(anchor_bsa_total) >= float(min_anchor_bsa)
        and _as_float(ev.get("sushi4_bsa")) >= float(min_sushi4_bsa)
    )
    fb_ok = int(
        _as_int(ev.get("full_bare_clash_25A"), 999) == 0
        and _as_int(ev.get("full_bare_clash_3A"), 999) <= 2
    )
    gly_ok = int(
        _as_int(ev.get("a3g3f_glycan_clash_3A"), 999) == 0
        and _as_float(ev.get("min_dist_n624_nd2"), 0.0) >= 8.0
    )
    term_ok = int(ev.get("directed_term_ok", 0))
    strict_pass = int(glob_ok == 1 and anc_bsa_ok == 1 and fb_ok == 1 and gly_ok == 1 and term_ok == 1)
    # Exact §5 Step-1 circuit breaker criterion: fb3<=2 & gly3==0 & anchor_bsa>=1100 & glob==1
    cb_pass = int(
        _as_int(ev.get("full_bare_clash_3A"), 999) <= 2
        and _as_int(ev.get("a3g3f_glycan_clash_3A"), 999) == 0
        and float(anchor_bsa_total) >= float(cb_min_anchor_bsa)
        and glob_ok == 1
    )
    return {
        "anchor_bsa_ok": anc_bsa_ok,
        "full_bare_ok": fb_ok,
        "glycan_clear_ok": gly_ok,
        "m2_v3_gates_pass": strict_pass,
        "step1_cb_pass": cb_pass,
    }


def evaluate_v3_bare_triage_row(row: Mapping[str, Any]) -> dict[str, int]:
    """Evaluate §5 Step-3 bare triage promotion gate and Step-3 circuit breaker criterion."""
    bare_ip = _as_float(row.get("lccl_s4_bare_ipTM", row.get("bare_ipTM")))
    bare_ipsae = _as_float(row.get("lccl_s4_bare_ipSAE", row.get("bare_ipSAE")))
    s4_c45 = _as_int(row.get("m2_sushi4_c45"))
    lccl_c45 = _as_int(row.get("m2_lccl_c45"))
    ctld_c45 = _as_int(row.get("fusion_ctld_c45"), 999)
    fb3 = _as_int(row.get("full_bare_clash_3A"), 999)
    plddt = _as_float(row.get("binder_pLDDT"))

    triage_pass = int(
        bare_ip >= 0.55
        and bare_ipsae >= 0.25
        and s4_c45 >= 10
        and lccl_c45 >= 8
        and ctld_c45 == 0
        and fb3 <= 5
        and plddt >= 75.0
    )
    step3_cb_pass = int(bare_ip >= 0.45 and ctld_c45 == 0 and s4_c45 >= 10)
    return {
        "triage_pass": triage_pass,
        "step3_cb_pass": step3_cb_pass,
    }


def select_v3_triage_for_val(
    triage_rows: Sequence[Mapping[str, Any]],
    *,
    max_bbs: int = 4,
) -> list[dict[str, Any]]:
    """Select top `<= max_bbs` distinct `parent_backbone_id`s (`1` seq/BB) clearing Step-3 breaker."""
    eligible = [dict(r) for r in triage_rows if _as_int(r.get("step3_cb_pass")) == 1]
    eligible.sort(
        key=lambda r: (
            -_as_int(r.get("triage_pass")),
            -_as_float(r.get("lccl_s4_bare_ipTM", r.get("bare_ipTM"))),
            -_as_float(r.get("lccl_s4_bare_ipSAE", r.get("bare_ipSAE"))),
            _as_int(r.get("full_bare_clash_3A"), 999),
            -_as_int(r.get("m2_anchor_c45")),
            str(r.get("design_id") or ""),
        )
    )
    picked: list[dict[str, Any]] = []
    seen_bbs: set[str] = set()
    for r in eligible:
        bb = str(r.get("parent_backbone_id") or "").strip()
        if not bb or bb in seen_bbs:
            continue
        seen_bbs.add(bb)
        picked.append(r)
        if len(picked) >= int(max_bbs):
            break
    return picked


def should_trigger_v3_polish(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return qualifying seeds for §5 Step-4 conditional polisher iff 0 direct `>=0.70` hits exist."""
    cands = [dict(r) for r in rows if _as_int(r.get("is_ctl")) != 1]
    has_direct_hit = any(
        _as_float(r.get("lccl_s4_a3g3f_3seed_mean_ipTM")) >= 0.70
        and _as_int(r.get("fusion_ctld_c45_3seed_max", r.get("fusion_ctld_c45")), 999) == 0
        for r in cands
    )
    if has_direct_hit:
        return []

    qualifying: list[dict[str, Any]] = []
    seen_bbs: set[str] = set()
    for r in sorted(cands, key=lambda x: -_as_float(x.get("lccl_s4_a3g3f_3seed_mean_ipTM"))):
        g_ip = _as_float(r.get("lccl_s4_a3g3f_3seed_mean_ipTM"))
        ctld = _as_int(r.get("fusion_ctld_c45_3seed_max", r.get("fusion_ctld_c45")), 999)
        fb3 = _as_int(r.get("full_bare_clash_3A_3seed_max", r.get("full_bare_clash_3A")), 999)
        apo_ok = _as_int(r.get("apo_monomer_ok"))
        bb = str(r.get("parent_backbone_id") or "").strip()
        if 0.45 <= g_ip < 0.70 and ctld == 0 and fb3 <= 2 and apo_ok == 1 and bb and bb not in seen_bbs:
            seen_bbs.add(bb)
            qualifying.append(r)
    return qualifying


def build_v3_polish_af3_hall_config(
    *,
    design_id: str,
    binder_seq: str,
    target_307_seq: str,
    full_bare_json: Path,
    full_bare_cif: Path,
    out_dir: Path,
    jax_cache_dir: Path,
    mcmc_seed: int,
    steps: int = 15,
    fixed_eval_seed: int = 1,
    tmp_root: str = "<DATA_ROOT>/tmp",
) -> dict[str, Any]:
    """Build §5 Step-4 conditional `af3_hall` polisher config (bare `305..611` + lazy `homodimer`, fixed seed)."""
    seq_clean = str(binder_seq).strip().upper()
    hyg = w10.count_seq_hygiene(seq_clean)
    if hyg["hygiene_000_ok"] != 1:
        raise ValueError(f"Polish seed {design_id} failed 0/0/0 hygiene: {hyg}")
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
                    "name": "lccl_s4_bare",
                    "weight": 1.0,
                    "lazy": False,
                    "losses": V3_POLISH_LOSSES,
                    "loss_weights": V3_POLISH_WEIGHTS,
                    "chains": [
                        {
                            "type": "protein",
                            "id": "A",
                            "mutable": False,
                            "sequence": target_307_seq.strip().upper(),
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
            "lazy_bare_interval": 4,
            "sushi4_res_range": list(TARGET_S4_RANGE),
            "ctld_res_range": list(TARGET_CTLD_RANGE),
            "ctld_clash_ref_cif": str(full_bare_cif),
            "ctld_s4_ref_range": list(FB_S4_RANGE),
            "ctld_pred_s4_range": list(TARGET_S4_RANGE),
            "ctld_exclude_ranges": [list(FB_LCCL_RANGE)],
            "ctld_hv_cutoff": 3.0,
            "ctld_ca_cutoff": 4.0,
            "ctld_clash_weight": 0.0,
            "solubility_log": True,
            "solubility_sasa_context": "monomer",
            "solubility_target_pct": 10,
            "steps": int(steps),
            "proposals_per_step": 1,
            "num_recycles": 3,
            "num_diffusion_samples": 1,
            "buckets": list(V3_AF3_BUCKETS),
            "T_init": 0.025,
            "half_life": 10.0,
            "temp_schedule": "exp",
            "mutation_rate": "2-1",
            "mutation_method": "blosum",
            "mask_mode": "all",
            "exclude_aa": "CP",
            "forbid_sequon": True,
            "save_trajectory": "accepted",
            "seed": int(mcmc_seed),
            "fixed_eval_seed": int(fixed_eval_seed),
        }
    )
    return cfg


def evaluate_m2_v3_pass(row: Mapping[str, Any], *, require_reglyco: bool = True) -> int:
    """Evaluate all §6 Track A-v3 hard per-candidate promotion gates."""
    if _as_int(row.get("is_ctl")) == 1:
        return 0
    bare_ip = _as_float(row.get("lccl_s4_bare_ipTM", row.get("sushi4_ipTM")))
    g_mean = _as_float(row.get("lccl_s4_a3g3f_3seed_mean_ipTM"))
    g_min = _as_float(row.get("lccl_s4_a3g3f_3seed_min_ipTM", g_mean))
    ipsae = _as_float(row.get("lccl_s4_a3g3f_ipSAE", row.get("ipSAE")))
    s4_c45 = _as_int(row.get("m2_sushi4_c45"))
    lccl_c45 = _as_int(row.get("m2_lccl_c45"))
    anc_c45 = _as_int(row.get("m2_anchor_c45"))
    ctld_max = _as_int(row.get("fusion_ctld_c45_3seed_max", row.get("fusion_ctld_c45")), 999)
    fb3_max = _as_int(row.get("full_bare_clash_3A_3seed_max", row.get("full_bare_clash_3A")), 999)
    anc_bsa = _as_float(row.get("anchor_bsa_total"))
    s4_bsa = _as_float(row.get("sushi4_bsa"))

    reg_ok = True
    if require_reglyco:
        reg_ok = (
            _as_float(row.get("reglyco_n624_accept"), 0.0) >= 0.80
            and _as_float(row.get("reglyco_n523_accept"), 0.0) >= 0.90
        )

    return int(
        bare_ip >= 0.70
        and g_mean >= 0.70
        and g_min >= 0.65
        and ipsae >= 0.35
        and s4_c45 >= 10
        and lccl_c45 >= 8
        and anc_c45 >= 20
        and _as_int(row.get("fusion_ctld_c45"), 999) == 0
        and ctld_max == 0
        and _as_int(row.get("full_bare_clash_3A"), 999) == 0
        and fb3_max == 0
        and anc_bsa >= 1250.0
        and s4_bsa >= 450.0
        and _as_float(row.get("binder_pLDDT")) >= 80.0
        and _as_float(row.get("apo_pLDDT")) >= 75.0
        and _as_float(row.get("apo_ca_rmsd"), 99.0) <= 2.0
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


def build_m2_v3_promoted_table(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Build §6 promoted TSV: passing candidates (deduped by seq & distinct `parent_backbone_id`) + all `is_ctl=1`."""
    cands = [dict(r) for r in rows if _as_int(r.get("is_ctl")) != 1]
    ctls = [dict(r) for r in rows if _as_int(r.get("is_ctl")) == 1]

    cands.sort(
        key=lambda r: (
            -_as_int(r.get("m2_v3_pass")),
            -_as_float(r.get("lccl_s4_a3g3f_3seed_mean_ipTM")),
            -_as_float(r.get("lccl_s4_bare_ipTM")),
            _as_int(r.get("full_bare_clash_3A_3seed_max", r.get("full_bare_clash_3A")), 999),
            str(r.get("design_id") or ""),
        )
    )
    promoted: list[dict[str, Any]] = []
    seen_seqs: set[str] = set()
    seen_bbs: set[str] = set()
    for r in cands:
        if _as_int(r.get("m2_v3_pass")) != 1:
            continue
        seq = str(r.get("sequence") or "").strip().upper()
        bb = str(r.get("parent_backbone_id") or "").strip()
        if seq and seq in seen_seqs:
            continue
        if bb and bb in seen_bbs:
            continue
        if seq:
            seen_seqs.add(seq)
        if bb:
            seen_bbs.add(bb)
        promoted.append(r)
    promoted.extend(ctls)
    return promoted


def _run_rfd4_pocket1(
    *,
    spec_yaml: Path,
    out_base: Path,
    num_replicates: int,
    batch_size: int,
    seed: int,
    rfd4_gen: str,
    rfd4_dir: str,
    rfd4_data: str,
) -> list[Path]:
    """Run RFD4-Proteina v0.0.3 with distinct `run_name_` for `bs=2`/`bs=1` OOM fallback; raise if 0 CIFs."""
    gen_dir = out_base / "gen_rfd4_p1"
    gen_bs1_dir = out_base / "gen_rfd4_p1_bs1"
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
        bs_trials = [int(batch_size)] if int(batch_size) == 1 else [int(batch_size), 1]
        for bs in bs_trials:
            out_sub = gen_dir if bs == int(batch_size) else gen_bs1_dir
            out_sub.mkdir(parents=True, exist_ok=True)
            cmd = [
                str(rfd4_gen),
                f"inputs={spec_yaml}",
                f"num_replicates={int(num_replicates)}",
                f"batch_size={min(bs, int(num_replicates))}",
                f"seed={int(seed)}",
                f"run_name_=w10_m2v3_p1_bs{bs}",
                f"out_dir={out_sub}",
                "recycle_strategy=thinking_medium",
                "compile_lengths=null",
                "~metrics",
            ]
            LOG.info("Running RFD4 Track A-v3 Pocket #1 (bs=%d): %s", bs, " ".join(cmd))
            env = os.environ.copy()
            env.update({"DATA_PATH": str(rfd4_data), "WANDB_MODE": "disabled"})
            proc = subprocess.run(cmd, cwd=str(rfd4_dir), env=env, text=True, capture_output=True)
            (out_base / f"rfd4_p1_bs{bs}.log").write_text(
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
                    f"RFD4 A-v3 Pocket #1 failed (rc={proc.returncode}): {(proc.stderr or '')[-1500:]}"
                )
            LOG.warning("RFD4 A-v3 OOM at batch_size=%d; retrying batch_size=1 with distinct run_name_", bs)

    cifs = sorted((chosen_dir / "inference_samples").rglob("*_generated.cif"))
    if not cifs:
        raise RuntimeError(
            f"RFD4 A-v3 Pocket #1 produced 0 *_generated.cif files under {chosen_dir / 'inference_samples'}"
        )
    return cifs


def run_v3_soluble_mpnn_for_shortlist(
    shortlist: Sequence[Mapping[str, Any]],
    *,
    mpnn_py: Path,
    mpnn_dir: Path,
    mpnn_out_dir: Path,
    sol_ckpt: Path,
    sc_ckpt: Path,
    base_seed: int = 3201,
    n_samples: int = 8,
    keep_top: int = 2,
    max_ala_frac: float = 0.25,
) -> list[dict[str, Any]]:
    """Run multi-chain SolubleMPNN on shortlisted Pocket #1 BBs, keeping top `<= keep_top` unique `0/0/0` (`ala<=0.25`)."""
    sol_rows: list[dict[str, Any]] = []
    for r in shortlist:
        bb_id = str(r["parent_backbone_id"])
        b_len = int(r["binder_len"])
        s_seed = (int(base_seed) + zlib.crc32(f"v3_p1_{bb_id}".encode())) % 100000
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
                        module_role="M2_V3_MPNN",
                        parent_backbone_id=bb_id,
                        sequence_track="solublempnn_pocket1_real_seq",
                        parent_wt_id=bb_id,
                        oracle_seed=s_seed,
                        seq=seq,
                    ),
                    "design_id": f"{bb_id}_sol{kept}",
                    **hyg,
                    "mpnn_conf": round(float(c["conf"]), 4),
                    "struct_pdb": str(c.get("struct_pdb") or ""),
                    "anchor_bsa_pre_af3": r["anchor_bsa_total"],
                    "sushi4_bsa_pre_af3": r["sushi4_bsa"],
                    "full_bare_clash_3A_pre_af3": r["full_bare_clash_3A"],
                    "a3g3f_glycan_clash_3A_pre_af3": r["a3g3f_glycan_clash_3A"],
                    "m2_v3_gates_pass_pre_af3": r["m2_v3_gates_pass"],
                    "complex_pdb": r["complex_pdb"],
                }
            )
            if kept >= int(keep_top):
                break
    return sol_rows


# ---------------- Stage Implementations ----------------
def cmd_dry_check(args: argparse.Namespace) -> int:
    """CPU-only verification of Track A-v3 Pocket #1 token budget, losses, MSA slicing, and polisher config."""
    print("=== Wave 10 Track A-v3 M2 Recovery Dry-Run Check (Option V3-A: Pocket #1) ===")
    for lname in ("protein_iptm", "ipsae_min", "sushi4_contact_loss", "arm2_ctld_pen", "ctld_clash", "solubility"):
        if lname not in hall_score.LOSS_REGISTRY:
            raise ValueError(f"Required loss {lname!r} missing from af3_hall.scoring.LOSS_REGISTRY")
    # Verify normalized ctld_clash and updated arm2_ctld_pen
    assert hall_score.LOSS_REGISTRY["ctld_clash"]({"ctld_hv_buf": 2000, "ctld_ca_buf": 0}) <= 2.5
    assert abs(hall_score.LOSS_REGISTRY["arm2_ctld_pen"]({"arm2_ctld_contacts": 150}) - 2.60) < 1e-6
    print("  [af3_hall] Normalized ctld_clash (<=2.5) and arm2_ctld_pen (cap=150 -> 2.60) OK")

    max_p1_tokens = 141 + 146 + int(args.p1_seg_max)
    if max_p1_tokens > 384:
        raise ValueError(f"Pocket #1 token budget {max_p1_tokens} > 384")
    print(
        f"  [Pocket #1 Crop] 141 aa + 146 A3G3F + {int(args.p1_seg_min)}-{int(args.p1_seg_max)} aa = "
        f"{max_p1_tokens} <= 384 tokens (real_seq ONLY, R=28.0 A around {prep_m2.POCKET1_VOID_CENTER})"
    )
    print(
        f"  [Target 305..611] len={TARGET_LEN} aa: LCCL={TARGET_LCCL_RANGE}, "
        f"CTLD={TARGET_CTLD_RANGE}, Sushi4={TARGET_S4_RANGE}, N523={TARGET_N523_POS}, N624={TARGET_N624_POS}"
    )

    dummy_t307 = "A" * (TARGET_N523_POS - 1) + "NLT" + "A" * (TARGET_N624_POS - TARGET_N523_POS - 3) + "NGT" + "A" * (TARGET_LEN - TARGET_N624_POS - 2)
    dummy_b = "SKEEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAEQ"
    cfg_pol = build_v3_polish_af3_hall_config(
        design_id="v3_polish_drycheck",
        binder_seq=dummy_b,
        target_307_seq=dummy_t307,
        full_bare_json=Path(args.full_bare_json),
        full_bare_cif=Path(args.full_bare_cif),
        out_dir=Path(args.run) / "v3" / "polish_drycheck",
        jax_cache_dir=Path(args.jax_cache_dir),
        mcmc_seed=41,
        steps=15,
    )
    assert cfg_pol["fixed_eval_seed"] == 1
    assert cfg_pol["ctld_res_range"] == list(TARGET_CTLD_RANGE)
    assert cfg_pol["sushi4_res_range"] == list(TARGET_S4_RANGE)
    assert cfg_pol["ctld_exclude_ranges"] == [list(FB_LCCL_RANGE)]
    print("  [Conditional Polisher] 15-step bare LCCL+CTLD+Sushi4 + lazy homodimer (fixed_eval_seed=1) OK")
    print("DRY CHECK PASSED")
    return 0


def cmd_stage_v3_step0_apo(args: argparse.Namespace, *, runner: Any | None = None) -> int:
    """Step 0 (GPU ~15 s, Mandatory Go/No-Go): Verify `LCCL+CTLD+Sushi4 (305..611)` apo fold fidelity."""
    run = Path(args.run)
    v3_dir = run / "v3"
    step0_dir = v3_dir / "step0_apo"
    step0_dir.mkdir(parents=True, exist_ok=True)

    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    target_307_seq, target_307_msa = slice_lccl_ctld_sushi4_msa(Path(args.full_bare_json))

    if runner is None:
        runner = hall_pred.AF3HotRunner(
            jax_cache_dir=args.jax_cache_dir,
            num_recycles=3,
            num_diffusion_samples=1,
            flash_attention="triton",
            buckets=(384,),
        )

    jname = "lccl_ctld_sushi4_307_apo_s1"
    payload = build_target_307_apo_af3_json(
        name=jname, target_seq=target_307_seq, target_msa_fields=target_307_msa, seed=1
    )
    cp_apo, _, cf_apo = rec._run_or_load_af3(runner, step0_dir, jname, payload)
    decision = evaluate_step0_fold_fidelity(
        cp_apo,
        full_bare_atoms,
        confidences=cf_apo,
        max_rmsd=float(args.step0_max_rmsd),
        min_contact_recall=float(args.step0_min_contact_recall),
    )
    _write_json(v3_dir / "step0_decision.json", decision)
    LOG.info("Step 0 fold-fidelity decision: %s", json.dumps(decision))
    if decision["step0_pass"] != 1:
        LOG.error(
            "STEP 0 CIRCUIT BREAKER ABORT V3-A: %s (switch to Backup #1 Pocket #4 Sushi4-Sushi5)",
            decision["abort_reason"],
        )
        return 2
    return 0


def cmd_stage_v3_gen_mpnn(args: argparse.Namespace) -> int:
    """Step 1 + Step 2 (GPU RFD4 + SolubleMPNN): Pocket #1 void-centered crop -> 24 RFD4 BBs -> <=16 MPNN seqs."""
    run = Path(args.run)
    v3_dir = run / "v3"
    prep_dir = v3_dir / "prep"
    mpnn_in_dir = v3_dir / "mpnn_in"
    mpnn_out_dir = v3_dir / "solmpnn_out"
    for d in (prep_dir, mpnn_in_dir, mpnn_out_dir):
        d.mkdir(parents=True, exist_ok=True)

    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    arm2_atoms = cc.parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))

    crop_map = prep_m2.build_m2_sushi345_crop(
        Path(args.full_bare_cif),
        prep_dir,
        arm2_a3g3f_cif=Path(args.arm2_a3g3f_cif),
        radius_a=prep_m2.POCKET1_VOID_RADIUS_A,
        min_seg_len=5,
        max_residues=150,
        seg_min=int(args.p1_seg_min),
        seg_max=int(args.p1_seg_max),
        hotspot_res=prep_m2.POCKET1_HOTSPOTS_FULL_BARE,
        include_full_glycan=True,
        inert_shell_aa=None,  # real_seq ONLY
        max_total_tokens=384,
        void_center=prep_m2.POCKET1_VOID_CENTER,
        void_radius_a=prep_m2.POCKET1_VOID_RADIUS_A,
        stem="m2_lccl_sushi4_fullgly_p1_crop",
    )
    LOG.info(
        "Built Pocket #1 crop %s: %d aa (%d runs) + %d A3G3F atoms (%d bonds), max_tokens=%d, omitted<28A=%d",
        crop_map["crop_cif"],
        crop_map["n_crop_residues"],
        len(crop_map["segments_full_bare"]),
        crop_map["n_glycan_heavy_atoms"],
        crop_map["n_struct_conn_bonds"],
        crop_map["max_total_tokens_with_binder"],
        crop_map["n_omitted_within_void_radius"],
    )

    cifs = _run_rfd4_pocket1(
        spec_yaml=Path(crop_map["spec_yaml"]),
        out_base=v3_dir,
        num_replicates=int(args.v3_replicates),
        batch_size=int(args.v3_batch_size),
        seed=int(args.v3_seed),
        rfd4_gen=args.rfd4_gen,
        rfd4_dir=args.rfd4_dir,
        rfd4_data=args.rfd4_data,
    )

    gate_rows: list[dict[str, Any]] = []
    for idx, cif_p in enumerate(cifs, 1):
        bb_id = f"v3_p1_{idx:03d}"
        clean_pdb = mpnn_in_dir / f"{bb_id}.pdb"
        self_seq, b_len = m2_worker._write_clean_m2_pdb(cc, cif_p, clean_pdb)
        holo_atoms = cc.parse_struct_heavy_atoms(cif_p)
        glob = cc.compute_globularity_metrics(holo_atoms, chain_id="B")
        ev = cc.evaluate_m2_full_bare_and_terminus(
            holo_atoms,
            full_bare_atoms,
            arm2_atoms,
            hv_cutoff=3.0,
            max_d_term_glycent=28.0,
            min_term_rasa=0.40,
        )
        b_al_atoms = align_binder_to_full_bare_via_sushi4(holo_atoms, full_bare_atoms)
        ev.update(compute_v3_pre_mpnn_full_bare_clashes(holo_atoms, b_al_atoms, full_bare_atoms))
        anc_bsa = compute_anchor_bsa_total(b_al_atoms, full_bare_atoms)
        flags = evaluate_v3_pre_mpnn_gates(ev, glob, anc_bsa)
        gate_rows.append(
            {
                **w10.make_lineage_fields(
                    module_role="M2_V3_GEN",
                    parent_backbone_id=bb_id,
                    sequence_track="rfd4_pocket1_real_seq",
                    oracle_seed=int(args.v3_seed),
                    seq=self_seq,
                ),
                "design_id": bb_id,
                "binder_len": b_len,
                "raw_cif": str(cif_p),
                "complex_pdb": str(clean_pdb),
                **glob,
                **ev,
                "anchor_bsa_total": anc_bsa,
                **flags,
            }
        )

    gate_rows.sort(
        key=lambda x: (
            -int(x["m2_v3_gates_pass"]),
            -int(x["step1_cb_pass"]),
            int(x["full_bare_clash_3A"]),
            int(x["a3g3f_glycan_clash_3A"]),
            -float(x["anchor_bsa_total"]),
            float(x["d_term_glycent"]),
        )
    )
    w10.write_lineage_tsv(v3_dir / "m2_v3_gates.tsv", gate_rows)

    n_strict = sum(int(x["m2_v3_gates_pass"]) for x in gate_rows)
    n_cb = sum(int(x["step1_cb_pass"]) for x in gate_rows)
    step1_dec = {
        "n_total": len(gate_rows),
        "n_strict_pass": n_strict,
        "n_cb_pass": n_cb,
        "warn_lt_4": bool(0 < n_cb < 4),
        "circuit_breaker_stop": bool(n_cb == 0),
        "max_anchor_bsa": max((float(x["anchor_bsa_total"]) for x in gate_rows), default=0.0),
        "max_sushi4_bsa": max((float(x["sushi4_bsa"]) for x in gate_rows), default=0.0),
    }
    _write_json(v3_dir / "step1_decision.json", step1_dec)
    LOG.info("Step 1 pre-MPNN decision: %s", json.dumps(step1_dec))

    if n_cb == 0:
        w10.write_lineage_tsv(v3_dir / "m2_v3_shortlist.tsv", [])
        w10.write_lineage_tsv(v3_dir / "m2_v3_solmpnn.tsv", [])
        LOG.error(
            "STEP 1 CIRCUIT BREAKER HALT: 0/%d backbones passed (fb3<=2 & gly3==0 & anchor_bsa>=1100 & glob==1)",
            len(gate_rows),
        )
        return 2

    max_bbs = int(args.v3_max_bbs)
    shortlist = [x for x in gate_rows if int(x["step1_cb_pass"]) == 1][:max_bbs]
    w10.write_lineage_tsv(v3_dir / "m2_v3_shortlist.tsv", shortlist)

    sol_rows = run_v3_soluble_mpnn_for_shortlist(
        shortlist,
        mpnn_py=Path(args.mpnn_py),
        mpnn_dir=Path(args.mpnn_dir),
        mpnn_out_dir=mpnn_out_dir,
        sol_ckpt=Path(args.sol_mpnn_ckpt),
        sc_ckpt=Path(args.sc_mpnn_ckpt),
        base_seed=int(args.v3_seed),
        n_samples=8,
        keep_top=2,
        max_ala_frac=0.25,
    )
    w10.write_lineage_tsv(v3_dir / "m2_v3_solmpnn.tsv", sol_rows)
    LOG.info(
        "stage_v3_gen_mpnn DONE: %d BBs (%d strict, %d cb_pass), %d shortlisted -> %d clean 0/0/0 MPNN seqs",
        len(gate_rows),
        n_strict,
        n_cb,
        len(shortlist),
        len(sol_rows),
    )
    if not sol_rows:
        LOG.error("SolubleMPNN produced 0 clean 0/0/0 (ala<=0.25) sequences; halting before AF3.")
        return 2
    return 0


def cmd_stage_v3_bare_triage(args: argparse.Namespace, *, runner: Any | None = None) -> int:
    """Step 3 (GPU AF3): Fast contiguous `LCCL+CTLD+Sushi4 (305..611)` bare triage (`seed=1`) on `<= 16` seqs."""
    run = Path(args.run)
    v3_dir = run / "v3"
    sol_tsv = v3_dir / "m2_v3_solmpnn.tsv"
    if not sol_tsv.exists():
        raise FileNotFoundError(f"Missing {sol_tsv}; run stage_v3_gen_mpnn first")
    sol_rows = gb.read_tsv(sol_tsv)[: int(args.v3_max_triage_seqs)]

    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    target_307_seq, target_307_msa = slice_lccl_ctld_sushi4_msa(Path(args.full_bare_json))

    if runner is None and sol_rows:
        runner = hall_pred.AF3HotRunner(
            jax_cache_dir=args.jax_cache_dir,
            num_recycles=3,
            num_diffusion_samples=1,
            flash_attention="triton",
            buckets=V3_AF3_BUCKETS,
        )

    triage_rows: list[dict[str, Any]] = []
    for r in sol_rows:
        did = str(r["design_id"])
        seq = str(r["sequence"]).strip().upper()
        hyg = w10.count_seq_hygiene(seq)
        jn = f"{did}_lccl_s4_bare_s1".lower()
        pl = hall_pred.build_af3_glyco_json(
            name=jn,
            target_seq=target_307_seq,
            target_n624_1based=TARGET_N624_POS,
            glycoform=None,
            binder_seq=seq,
            target_msa_fields=target_307_msa,
            seed=1,
        )
        cp_b, sm_b, cf_b = rec._run_or_load_af3(runner, v3_dir / "af3_bare_triage", jn, pl)
        m_b = w10.compute_m2_af3_metrics(cif_path=cp_b, summary=sm_b, confidences=cf_b, ref_design_path=None)
        sc_b = score_lccl_s4_structure(cp_b, full_bare_atoms)
        b_atoms = cc.parse_struct_heavy_atoms(cp_b)
        glob = cc.compute_globularity_metrics(b_atoms, chain_id="B")

        row: dict[str, Any] = {
            **w10.make_lineage_fields(
                module_role="M2_V3_BARE_TRIAGE",
                parent_backbone_id=str(r["parent_backbone_id"]),
                sequence_track=str(r.get("sequence_track") or "solublempnn_pocket1_real_seq"),
                parent_wt_id=str(r.get("parent_wt_id") or r["parent_backbone_id"]),
                oracle_seed="1",
                seq=seq,
            ),
            "design_id": did,
            "mpnn_conf": r.get("mpnn_conf", ""),
            **hyg,
            "lccl_s4_bare_ipTM": m_b["ipTM"],
            "lccl_s4_bare_ipSAE": m_b["ipSAE"],
            "binder_pLDDT": m_b["binder_pLDDT"],
            **sc_b,
            **glob,
            "bare_cif": str(cp_b),
        }
        row.update(evaluate_v3_bare_triage_row(row))
        triage_rows.append(row)

    triage_rows.sort(
        key=lambda x: (
            -_as_int(x["triage_pass"]),
            -_as_int(x["step3_cb_pass"]),
            -_as_float(x["lccl_s4_bare_ipTM"]),
            _as_int(x["full_bare_clash_3A"], 999),
            str(x["design_id"]),
        )
    )
    w10.write_lineage_tsv(v3_dir / "m2_v3_bare_triage.tsv", triage_rows)

    selected = select_v3_triage_for_val(triage_rows, max_bbs=int(args.v3_val_max_bbs))
    n_triage_pass = sum(_as_int(r["triage_pass"]) for r in triage_rows)
    n_cb_pass = sum(_as_int(r["step3_cb_pass"]) for r in triage_rows)
    step3_dec = {
        "n_triaged": len(triage_rows),
        "n_triage_pass": n_triage_pass,
        "n_cb_pass": n_cb_pass,
        "n_selected_distinct_bbs": len(selected),
        "selected_ids": [r["design_id"] for r in selected],
        "max_bare_ipTM": max((_as_float(r["lccl_s4_bare_ipTM"]) for r in triage_rows), default=0.0),
        "circuit_breaker_stop": bool(n_cb_pass == 0),
    }
    _write_json(v3_dir / "step3_decision.json", step3_dec)
    _write_json(v3_dir / "selected_for_val.json", selected)
    LOG.info("Step 3 bare triage decision: %s", json.dumps(step3_dec))

    if n_cb_pass == 0:
        LOG.error(
            "STEP 3 CIRCUIT BREAKER HALT (ROUND_FAILED): 0/%d reached bare_ipTM>=0.45, ctld==0, m2_sushi4_c45>=10",
            len(triage_rows),
        )
        return 2
    return 0


def _evaluate_one_v3_full_val(
    *,
    design_id: str,
    parent_backbone_id: str,
    parent_wt_id: str,
    sequence_track: str,
    seq: str,
    is_ctl: int,
    bare_dir: Path,
    val_dir: Path,
    reglyco_pdb_dir: Path,
    target_307_seq: str,
    target_307_msa: tuple[str, str, list[Any]],
    full_bare_atoms: Sequence[Mapping[str, Any]],
    arm2_atoms: Sequence[Mapping[str, Any]],
    runner: Any,
    extra_fields: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run full orthogonal validation (`bare`, `+A3G3F` [3-seed on passers], `apo`, `homodimer`, geometry)."""
    hyg = w10.count_seq_hygiene(seq)

    # 1. Bare LCCL+CTLD+Sushi4 (reuses cached bare triage output for candidates; runs fresh for controls/polished)
    jn_b = f"{design_id}_lccl_s4_bare_s1".lower()
    pl_b = hall_pred.build_af3_glyco_json(
        name=jn_b,
        target_seq=target_307_seq,
        target_n624_1based=TARGET_N624_POS,
        glycoform=None,
        binder_seq=seq,
        target_msa_fields=target_307_msa,
        seed=1,
    )
    cp_b, sm_b, cf_b = rec._run_or_load_af3(runner, bare_dir, jn_b, pl_b)
    m_b = w10.compute_m2_af3_metrics(cif_path=cp_b, summary=sm_b, confidences=cf_b, ref_design_path=None)

    # 2. LCCL+CTLD+Sushi4 + 12-sugar A3G3F (N624 = A:295, bucket 768, seed=1)
    jn_g1 = f"{design_id}_lccl_s4_a3g3f_s1".lower()
    pl_g1 = hall_pred.build_af3_glyco_json(
        name=jn_g1,
        target_seq=target_307_seq,
        target_n624_1based=TARGET_N624_POS,
        glycoform="A3G3F",
        binder_seq=seq,
        target_msa_fields=target_307_msa,
        seed=1,
    )
    cp_g1, sm_g1, cf_g1 = rec._run_or_load_af3(runner, val_dir / "glyco", jn_g1, pl_g1)
    m_g1 = w10.compute_m2_af3_metrics(cif_path=cp_g1, summary=sm_g1, confidences=cf_g1, ref_design_path=None)
    ip_bk1 = gb.extract_af3_chain_iptms(sm_g1, bare=False)
    g_ip1 = round(float(ip_bk1["glyco_binder_vs_target_iptm"]), 4)
    sc_g1 = score_lccl_s4_structure(cp_g1, full_bare_atoms)

    ip_seeds = [g_ip1]
    s4_seeds = [int(sc_g1["m2_sushi4_c45"])]
    lccl_seeds = [int(sc_g1["m2_lccl_c45"])]
    anc_seeds = [int(sc_g1["m2_anchor_c45"])]
    ctld_seeds = [int(sc_g1["fusion_ctld_c45"])]
    fb3_seeds = [int(sc_g1["full_bare_clash_3A"])]
    g_ip2: Any = ""
    g_ip3: Any = ""

    # §5 Step 4: seed=2,3 on any non-control passing seed=1 with glyco_ipTM>=0.65, ctld==0, fb3==0
    if int(is_ctl) == 0 and g_ip1 >= 0.65 and int(sc_g1["fusion_ctld_c45"]) == 0 and int(sc_g1["full_bare_clash_3A"]) == 0:
        for extra_s in (2, 3):
            jn_gs = f"{design_id}_lccl_s4_a3g3f_s{extra_s}".lower()
            pl_gs = hall_pred.build_af3_glyco_json(
                name=jn_gs,
                target_seq=target_307_seq,
                target_n624_1based=TARGET_N624_POS,
                glycoform="A3G3F",
                binder_seq=seq,
                target_msa_fields=target_307_msa,
                seed=extra_s,
            )
            cp_gs, sm_gs, _ = rec._run_or_load_af3(runner, val_dir / "glyco_3seed", jn_gs, pl_gs)
            g_ips = round(float(gb.extract_af3_chain_iptms(sm_gs, bare=False)["glyco_binder_vs_target_iptm"]), 4)
            sc_gs = score_lccl_s4_structure(cp_gs, full_bare_atoms)
            if extra_s == 2:
                g_ip2 = g_ips
            else:
                g_ip3 = g_ips
            ip_seeds.append(g_ips)
            s4_seeds.append(int(sc_gs["m2_sushi4_c45"]))
            lccl_seeds.append(int(sc_gs["m2_lccl_c45"]))
            anc_seeds.append(int(sc_gs["m2_anchor_c45"]))
            ctld_seeds.append(int(sc_gs["fusion_ctld_c45"]))
            fb3_seeds.append(int(sc_gs["full_bare_clash_3A"]))

    g_mean = round(sum(ip_seeds) / len(ip_seeds), 4)
    g_min = round(min(ip_seeds), 4)

    # 3. Apo monomer (bucket 256)
    jn_apo = f"{design_id}_apo_s1".lower()
    pl_apo = {
        "name": jn_apo,
        "modelSeeds": [1],
        "dialect": "alphafold3",
        "version": 1,
        "sequences": [
            {"protein": {"id": "B", "sequence": seq, "unpairedMsa": f">B\n{seq}\n", "pairedMsa": "", "templates": []}}
        ],
    }
    cp_apo, _, cf_apo = rec._run_or_load_af3(runner, val_dir / "apo", jn_apo, pl_apo)
    apo_plddt = round(100.0 * float(hall_score.compute_plddt(cf_apo, chain_id="B")), 2)
    apo_rmsd = rec._compute_apo_ca_rmsd(cp_apo, cp_g1, binder_chain="B")
    apo_ok = int(apo_plddt >= 75.0 and apo_rmsd <= 2.0)

    # 4. Homodimer (bucket 256)
    jn_hd = f"{design_id}_homodimer_s1".lower()
    pl_hd = w10.build_homodimer_af3_json(name=jn_hd, binder_seq=seq, seed=1)
    _, sm_hd, _ = rec._run_or_load_af3(runner, val_dir / "homodimer", jn_hd, pl_hd)
    hd_iptm = round(float(sm_hd.get("iptm") or 0.0), 4)

    # 5. Globularity, directed terminus & ReGlyco PDB export (Chain A=307aa LCCL+CTLD+Sushi4 + Chain B=binder)
    g1_atoms = cc.parse_struct_heavy_atoms(cp_g1)
    glob = cc.compute_globularity_metrics(g1_atoms, chain_id="B")
    g1_prot = [a for a in g1_atoms if str(a["chain"]) in ("A", "B") and str(a.get("group", "ATOM")).upper() == "ATOM"]
    ev_fb = cc.evaluate_m2_full_bare_and_terminus(
        g1_prot, full_bare_atoms, arm2_atoms, hv_cutoff=3.0, max_d_term_glycent=28.0, min_term_rasa=0.40
    )
    cpx_pdb = rec._write_arm2_complex_pdb_from_cif(cp_g1, reglyco_pdb_dir / f"{design_id}_lccl_s4.pdb")

    row: dict[str, Any] = {
        **w10.make_lineage_fields(
            module_role="M2_V3_VAL",
            parent_backbone_id=parent_backbone_id,
            sequence_track=sequence_track,
            parent_wt_id=parent_wt_id,
            oracle_seed="1,2,3" if len(ip_seeds) == 3 else "1",
            seq=seq,
        ),
        "design_id": design_id,
        "is_ctl": int(is_ctl),
        **hyg,
        **(dict(extra_fields) if extra_fields else {}),
        # Primary Track A-v3 metrics + m2_anchor standard aliases
        "lccl_s4_bare_ipTM": m_b["ipTM"],
        "lccl_s4_bare_ipSAE": m_b["ipSAE"],
        "sushi4_ipTM": m_b["ipTM"],
        "lccl_s4_a3g3f_s1_ipTM": g_ip1,
        "lccl_s4_a3g3f_s2_ipTM": g_ip2,
        "lccl_s4_a3g3f_s3_ipTM": g_ip3,
        "lccl_s4_a3g3f_3seed_mean_ipTM": g_mean,
        "lccl_s4_a3g3f_3seed_min_ipTM": g_min,
        "n_glyco_seeds": len(ip_seeds),
        "arm2_binder_vs_target_iptm": g_mean,
        "lccl_s4_a3g3f_ipSAE": m_g1["ipSAE"],
        "ipSAE": m_g1["ipSAE"],
        "binder_pLDDT": m_g1["binder_pLDDT"],
        "bare_binder_pLDDT": m_b["binder_pLDDT"],
        "m2_sushi4_c45": sc_g1["m2_sushi4_c45"],
        "m2_lccl_c45": sc_g1["m2_lccl_c45"],
        "m2_anchor_c45": sc_g1["m2_anchor_c45"],
        "m2_sushi4_c45_3seed_min": min(s4_seeds),
        "m2_lccl_c45_3seed_min": min(lccl_seeds),
        "m2_anchor_c45_3seed_min": min(anc_seeds),
        "fusion_ctld_c45": sc_g1["fusion_ctld_c45"],
        "fusion_ctld_c45_3seed_max": max(ctld_seeds),
        "glycan_c45": sc_g1["glycan_c45"],
        "full_bare_clash_3A": sc_g1["full_bare_clash_3A"],
        "full_bare_clash_3A_3seed_max": max(fb3_seeds),
        "full_bare_0clash_ok": int(max(fb3_seeds) == 0),
        "anchor_align_rmsd": sc_g1["anchor_align_rmsd"],
        "anchor_bsa_total": sc_g1["anchor_bsa_total"],
        "sushi4_bsa": sc_g1["sushi4_bsa"],
        "apo_pLDDT": apo_plddt,
        "apo_ca_rmsd": apo_rmsd,
        "apo_monomer_ok": apo_ok,
        "homodimer_ipTM": hd_iptm,
        **glob,
        "min_dist_n624_nd2": ev_fb["min_dist_n624_nd2"],
        "best_fusion_term": ev_fb["best_fusion_term"],
        "d_term_glycent": ev_fb["d_term_glycent"],
        "geodesic_n523": ev_fb["geodesic_n523"],
        "directed_term_ok": ev_fb["directed_term_ok"],
        "reglyco_n624_accept": "",
        "reglyco_n523_accept": "",
        "reglyco_both_ok": "",
        "m2_v3_pass": 0,
        "bare_cif": str(cp_b),
        "glyco_s1_cif": str(cp_g1),
        "apo_cif": str(cp_apo),
        "arm2_complex_pdb": str(cpx_pdb),
    }
    row["m2_v3_pass"] = evaluate_m2_v3_pass(row, require_reglyco=False)
    return row


def cmd_stage_v3_full_val(args: argparse.Namespace, *, runner: Any | None = None) -> int:
    """Step 4 (GPU AF3): Top `<= 4` distinct passing BBs + `2` matched `*_r5_ctl` on `LCCL+CTLD+Sushi4 + A3G3F`."""
    run = Path(args.run)
    v3_dir = run / "v3"
    val_dir = v3_dir / "af3_val"
    bare_dir = v3_dir / "af3_bare_triage"
    reglyco_pdb_dir = v3_dir / "reglyco_pdbs"
    for d in (val_dir, bare_dir, reglyco_pdb_dir):
        d.mkdir(parents=True, exist_ok=True)

    sel_json = v3_dir / "selected_for_val.json"
    if sel_json.exists():
        selected = json.loads(sel_json.read_text(encoding="utf-8"))
    else:
        triage_tsv = v3_dir / "m2_v3_bare_triage.tsv"
        if not triage_tsv.exists():
            raise FileNotFoundError(f"Missing {sel_json} and {triage_tsv}; run stage_v3_bare_triage first")
        selected = select_v3_triage_for_val(gb.read_tsv(triage_tsv), max_bbs=int(args.v3_val_max_bbs))
    if not selected:
        raise RuntimeError("No candidates selected for stage_v3_full_val")

    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    arm2_atoms = cc.parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))
    target_307_seq, target_307_msa = slice_lccl_ctld_sushi4_msa(Path(args.full_bare_json))

    if runner is None:
        runner = hall_pred.AF3HotRunner(
            jax_cache_dir=args.jax_cache_dir,
            num_recycles=3,
            num_diffusion_samples=1,
            flash_attention="triton",
            buckets=V3_AF3_BUCKETS,
        )

    cands_to_val: list[dict[str, Any]] = []
    for r in selected:
        cands_to_val.append(
            {
                "design_id": str(r["design_id"]),
                "parent_backbone_id": str(r["parent_backbone_id"]),
                "parent_wt_id": str(r.get("parent_wt_id") or r["parent_backbone_id"]),
                "sequence_track": str(r.get("sequence_track") or "solublempnn_pocket1_real_seq"),
                "sequence": str(r["sequence"]).strip().upper(),
                "is_ctl": 0,
            }
        )

    # Always generate 2 matched composition-preserving 0/0/0 scrambled negative controls (`*_r5_ctl`, is_ctl=1)
    ctl_sources = [selected[0], selected[1]] if len(selected) >= 2 else [selected[0], selected[0]]
    for idx_c, src in enumerate(ctl_sources, 1):
        base_id = str(src["design_id"])
        ctl_id = f"{base_id}_r5_ctl" if (len(selected) >= 2 or idx_c == 1) else f"{base_id}_b_r5_ctl"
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

    out_rows: list[dict[str, Any]] = []
    for c in cands_to_val:
        row = _evaluate_one_v3_full_val(
            design_id=c["design_id"],
            parent_backbone_id=c["parent_backbone_id"],
            parent_wt_id=c["parent_wt_id"],
            sequence_track=c["sequence_track"],
            seq=c["sequence"],
            is_ctl=c["is_ctl"],
            bare_dir=bare_dir,
            val_dir=val_dir,
            reglyco_pdb_dir=reglyco_pdb_dir,
            target_307_seq=target_307_seq,
            target_307_msa=target_307_msa,
            full_bare_atoms=full_bare_atoms,
            arm2_atoms=arm2_atoms,
            runner=runner,
        )
        out_rows.append(row)

    # Optional §5 Step-4 conditional polisher (OFF by default unless --enable-polish)
    qual_seeds = should_trigger_v3_polish(out_rows)
    polish_dec: dict[str, Any] = {
        "enable_polish_flag": bool(args.enable_polish),
        "qualifying_seed_ids": [r["design_id"] for r in qual_seeds],
        "triggered": False,
        "polished_ids": [],
    }
    if args.enable_polish and qual_seeds:
        polish_dec["triggered"] = True
        for p_idx, seed_row in enumerate(qual_seeds[:2], 1):
            p_did = f"{seed_row['design_id']}_pol{p_idx}"
            p_dir = v3_dir / "polish" / p_did
            cfg_p = build_v3_polish_af3_hall_config(
                design_id=p_did,
                binder_seq=str(seed_row["sequence"]),
                target_307_seq=target_307_seq,
                full_bare_json=Path(args.full_bare_json),
                full_bare_cif=Path(args.full_bare_cif),
                out_dir=p_dir,
                jax_cache_dir=Path(args.jax_cache_dir),
                mcmc_seed=40 + p_idx,
                steps=int(args.polish_steps),
                fixed_eval_seed=1,
            )
            LOG.info("Running conditional Track A-v3 polisher on %s (%d steps)", p_did, int(args.polish_steps))
            hall_mcmc.run(cfg_p, runner=runner)
            best_seq, _ = rec._best_clean_from_hall_dir(p_dir, str(seed_row["sequence"]))
            p_row = _evaluate_one_v3_full_val(
                design_id=p_did,
                parent_backbone_id=str(seed_row["parent_backbone_id"]),
                parent_wt_id=str(seed_row["design_id"]),
                sequence_track="af3_hall_v3_polish",
                seq=best_seq,
                is_ctl=0,
                bare_dir=val_dir / "polish_bare",
                val_dir=val_dir / "polish_val",
                reglyco_pdb_dir=reglyco_pdb_dir,
                target_307_seq=target_307_seq,
                target_307_msa=target_307_msa,
                full_bare_atoms=full_bare_atoms,
                arm2_atoms=arm2_atoms,
                runner=runner,
                extra_fields={"polish_parent_id": str(seed_row["design_id"])},
            )
            out_rows.append(p_row)
            polish_dec["polished_ids"].append(p_did)

    _write_json(v3_dir / "polish_decision.json", polish_dec)
    w10.write_lineage_tsv(v3_dir / "m2_v3_pre_reglyco.tsv", out_rows)
    w10.write_lineage_tsv(run / "m2_v3_summary.tsv", out_rows)
    LOG.info("stage_v3_full_val DONE: %d rows -> %s", len(out_rows), v3_dir / "m2_v3_pre_reglyco.tsv")
    return 0


def cmd_stage_v3_reglyco(args: argparse.Namespace) -> int:
    """Offline CPU ReGlyco (`A:624`, `A:523`, 100 frames) + §6 promotion -> `m2_v3_summary.tsv` & `m2_v3_promoted.tsv`."""
    run = Path(args.run)
    in_tsv = run / "v3" / "m2_v3_pre_reglyco.tsv"
    if not in_tsv.exists():
        raise FileNotFoundError(f"Missing {in_tsv}; run stage_v3_full_val first")
    rows = gb.read_tsv(in_tsv)
    enriched = rec._run_reglyco_on_m2_rows(
        rows,
        rg_dir=run / "v3" / "reglyco_out",
        reglyco_bin=args.reglyco_bin,
        reglyco_glycans=args.reglyco_glycans,
        reglyco_cache=args.reglyco_cache,
        jobs=int(args.jobs),
    )
    for r in enriched:
        r["m2_v3_pass"] = evaluate_m2_v3_pass(r, require_reglyco=True)
        r["m2_recovery_pass"] = r["m2_v3_pass"]

    promoted = build_m2_v3_promoted_table(enriched)
    w10.write_lineage_tsv(run / "m2_v3_summary.tsv", enriched)
    w10.write_lineage_tsv(run / "m2_v3_promoted.tsv", promoted)
    n_pass = sum(1 for r in promoted if _as_int(r.get("is_ctl")) != 1 and _as_int(r.get("m2_v3_pass")) == 1)
    n_bb = len(
        {
            str(r.get("parent_backbone_id") or "")
            for r in promoted
            if _as_int(r.get("is_ctl")) != 1 and _as_int(r.get("m2_v3_pass")) == 1
        }
    )
    LOG.info(
        "stage_v3_reglyco DONE: total=%d promoted=%d passing=%d unique_pass_bbs=%d",
        len(enriched),
        len(promoted),
        n_pass,
        n_bb,
    )
    return 0


def cmd_stage_report(args: argparse.Namespace) -> int:
    """Aggregate timings, circuit-breaker decisions, summary/promoted tables, and Argon audits -> `m2_v3_report.json`."""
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

    summ = _load_tsv(run / "m2_v3_summary.tsv")
    prom = _load_tsv(run / "m2_v3_promoted.tsv")
    pass_rows = [r for r in prom if _as_int(r.get("is_ctl")) != 1 and _as_int(r.get("m2_v3_pass")) == 1]
    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_dir": str(run),
        "timings": _load_tsv(run / "timings.tsv"),
        "step0_decision": _load_json(run / "v3" / "step0_decision.json"),
        "step1_decision": _load_json(run / "v3" / "step1_decision.json"),
        "step3_decision": _load_json(run / "v3" / "step3_decision.json"),
        "polish_decision": _load_json(run / "v3" / "polish_decision.json"),
        "counts": {
            "v3_gates": len(_load_tsv(run / "v3" / "m2_v3_gates.tsv")),
            "v3_solmpnn": len(_load_tsv(run / "v3" / "m2_v3_solmpnn.tsv")),
            "v3_bare_triage": len(_load_tsv(run / "v3" / "m2_v3_bare_triage.tsv")),
            "v3_summary": len(summ),
            "v3_promoted": len(prom),
            "v3_passing": len(pass_rows),
            "v3_unique_passing_bbs": len({str(r.get("parent_backbone_id") or "") for r in pass_rows}),
        },
        "argon_audits": audits,
    }
    out_p = run / "m2_v3_report.json"
    _write_json(out_p, report)
    LOG.info("stage_report DONE -> %s", out_p)
    return 0


# ---------------- CLI ----------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Wave 10 Track A-v3 M2 Recovery Pipeline (Option V3-A: Pocket #1 Sushi4+LCCL)."
    )
    ap.add_argument("--dry-check", action="store_true", help="CPU-only verification of Pocket #1 crop budget, losses, and configs.")
    ap.add_argument("--run", default=DEFAULT_RUN_DIR)
    ap.add_argument("--full-bare-cif", default=DEFAULT_FULL_BARE_CIF)
    ap.add_argument("--full-bare-json", default=DEFAULT_FULL_BARE_JSON)
    ap.add_argument("--arm2-a3g3f-cif", default=DEFAULT_ARM2_CIF)
    ap.add_argument("--jax-cache-dir", default=DEFAULT_JAX_CACHE)
    ap.add_argument("--step0-max-rmsd", type=float, default=2.0)
    ap.add_argument("--step0-min-contact-recall", type=float, default=0.70)
    ap.add_argument("--p1-seg-min", type=int, default=70)
    ap.add_argument("--p1-seg-max", type=int, default=95)
    ap.add_argument("--v3-replicates", type=int, default=24)
    ap.add_argument("--v3-batch-size", type=int, default=2)
    ap.add_argument("--v3-seed", type=int, default=3201)
    ap.add_argument("--v3-max-bbs", type=int, default=8)
    ap.add_argument("--v3-max-triage-seqs", type=int, default=16)
    ap.add_argument("--v3-val-max-bbs", type=int, default=4)
    ap.add_argument("--enable-polish", action="store_true", help="Enable conditional §5 Step-4 15-step af3_hall polisher (OFF by default).")
    ap.add_argument("--polish-steps", type=int, default=15)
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
            "stage_v3_step0_apo",
            "stage_v3_gen_mpnn",
            "stage_v3_bare_triage",
            "stage_v3_full_val",
            "stage_v3_reglyco",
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
        "stage_v3_step0_apo": cmd_stage_v3_step0_apo,
        "stage_v3_gen_mpnn": cmd_stage_v3_gen_mpnn,
        "stage_v3_bare_triage": cmd_stage_v3_bare_triage,
        "stage_v3_full_val": cmd_stage_v3_full_val,
        "stage_v3_reglyco": cmd_stage_v3_reglyco,
        "stage_report": cmd_stage_report,
    }
    return dispatch[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())
