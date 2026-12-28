#!/usr/bin/env python3
"""Score Option A Holo A3G3F AF3 Batch (`optA_wt_upgraded_holo_a3g3f_s01`).

Reads `optA_wt_upgraded_manifest.json` and scores all 9 WT-N174 constructs
(3 heads [`gal3c_wt`, `104_m01`, `94_m01`] x 3 upgraded Step-A stalks
[`boyken_5izs_5l6hc3_1`, `hbnet_cctri_5h_n18`, `cctri5h_mcmc1`] x 2 seeds `[101, 202]`,
5 diffusion samples each = 10 samples per construct) bound to `N624 Sushi4+5 + A3G3F`.

Selects the top covalently-intact sample (`W11-58`, `n_broken_glycan_bonds == 0`)
per construct (pooled across 10 samples) and per `(construct, seed)` (out of 5),
and evaluates:
  - Glycan binding & parity: `n_intact_samples`, `n_gals_engaged` (c45, /3),
    `ch_pi_trp_tyr_gal` (/3), `o4_hbond_ok`, `gal_iptm_mean`, `core_fuc_c45`,
    `core_cf_c45`, `full_bare_clash_3A`, `pos_pass`
  - Holo stalk packing (`tip_splay_A`, `stalk_ipsae_min`, `stalk_ipsae_pae_only_min`,
    `stalk_mean_pae_max_A`, `stalk_base_pae_max_A`, `stalk_plddt_min`,
    `stalk_helix_frac_min`, `stalk_orientation_obs`, `stalk_packed`)

Writes:
  - `optA_holo_a3g3f_summary.tsv` (9-row construct-level pooled summary)
  - `optA_holo_a3g3f_per_seed.tsv` (18-row per-seed breakdown)
  - `optA_holo_a3g3f_scores.json` (full structured payload)
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_THIS_FILE = Path(__file__).resolve()
GLYCO_SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else GLYCO_SCRIPTS_DIR
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(HALL_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import scoring as af3_scoring, structure  # noqa: E402
import relax_before_score as rbs  # noqa: E402
import run_mini_gal3_v2 as mg3v2  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402
import run_wave16b_16a_homotrimer_multiseed as w16b  # noqa: E402
import score_mini_gal3_v2_stage2 as s2  # noqa: E402
import wave14_gal_triad_geometry as w14  # noqa: E402

DEFAULT_RUN_DIR = REPO_ROOT / "glyco_binders" / "runs" / "optA_wt_upgraded_stalks"
DEFAULT_SHARD_ID = "optA_wt_upgraded_holo_a3g3f_s01"
DEFAULT_HEAD_POSE_REF_CIF = (
    REPO_ROOT
    / "glyco_binders"
    / "runs"
    / "wave16b_wt_n174_homotrimer"
    / "af3_out_colab"
    / "w16b_wt_n174_104_m01_h7"
    / "val_af3"
    / "w16b_wt_16a_104_m01_h7_cctri_pos_n624_a3g3f_s101"
    / "seed-101_sample-1"
    / "model.cif"
)
BINDER_CHAINS: tuple[str, str, str] = ("B", "C", "D")
GLYCAN_CHAINS_A3G3F: tuple[str, ...] = tuple("EFGHIJKLMNOP")

STALK_META: dict[str, dict[str, Any]] = {
    "boyken_5izs_5l6hc3_1": {
        "stalk_len": 85,
        "adapter_len": 5,
        "expected_orientation": "HAIRPIN_C3_PARALLEL",
    },
    "hbnet_cctri_5h_n18": {
        "stalk_len": 40,
        "adapter_len": 5,
        "expected_orientation": "PARALLEL_C3",
    },
    "cctri5h_mcmc1": {
        "stalk_len": 40,
        "adapter_len": 5,
        "expected_orientation": "PARALLEL_C3",
    },
    "cctri6h_mcmc1": {
        "stalk_len": 47,
        "adapter_len": 5,
        "expected_orientation": "PARALLEL_C3",
    },
}

HOLO_STALK_GATES: dict[str, float] = {
    "tip_splay_max_A": 3.0,
    "c3_perm_rmsd_max_A": 2.5,
    "stalk_mean_pae_max_A": 5.5,
    "stalk_plddt_min": 80.0,
    "stalk_helix_frac_min": 0.85,
    "stalk_ipsae_pae_only_min": 0.50,
    "head_pose_rmsd_max_A": 2.0,
    "head_pose_max_rot_deg": 15.0,
}

SUMMARY_TSV_FIELDS: tuple[str, ...] = (
    "cand_id",
    "head_id",
    "stalk_id",
    "topology",
    "subunit_len",
    "optA_holo_pass",
    "pos_pass",
    "stalk_packed",
    "intact",
    "n_intact_samples",
    "n_samples_inspected",
    "best_seed",
    "best_sample",
    "ranking_score",
    "n_gals_engaged",
    "ch_pi_trp_tyr_gal",
    "o4_hbond_ok",
    "gal_iptm_mean",
    "per_gal_iptm_L",
    "per_gal_iptm_M",
    "per_gal_iptm_N",
    "min_gal_o34_dist_A",
    "core_fuc_c45",
    "core_cf_c45",
    "full_bare_clash_3A",
    "severe_clashes_18A",
    "binder_target_iptm",
    "sushi4_polar_bsa_A2",
    "sushi4_hyd_bsa_A2",
    "tip_splay_A",
    "c3_perm_rmsd_A",
    "stalk_ipsae_min",
    "stalk_ipsae_pae_only_min",
    "stalk_mean_pae_max_A",
    "stalk_base_pae_max_A",
    "stalk_plddt_min",
    "stalk_helix_frac_min",
    "stalk_orientation_obs",
    "stalk_h1_parallel_dot_min",
    "stalk_h2_parallel_dot_min",
    "stalk_intra_h1_h2_dot_mean",
    "stalk_n_term_ca_mean_A",
    "stalk_n_term_ca_asym_A",
    "stalk_c_term_ca_mean_A",
    "stalk_c_term_ca_asym_A",
    "head_pose_rmsd_A",
    "head_pose_max_rot_deg",
    "head_rotated",
    "reject_reasons",
)

PER_SEED_TSV_FIELDS: tuple[str, ...] = (
    "cand_id",
    "head_id",
    "stalk_id",
    "seed",
    "topology",
    "optA_holo_pass",
    "pos_pass",
    "stalk_packed",
    "intact",
    "n_intact_samples",
    "n_samples_inspected",
    "best_sample",
    "ranking_score",
    "n_gals_engaged",
    "ch_pi_trp_tyr_gal",
    "o4_hbond_ok",
    "gal_iptm_mean",
    "per_gal_iptm_L",
    "per_gal_iptm_M",
    "per_gal_iptm_N",
    "min_gal_o34_dist_A",
    "core_fuc_c45",
    "core_cf_c45",
    "full_bare_clash_3A",
    "severe_clashes_18A",
    "binder_target_iptm",
    "tip_splay_A",
    "c3_perm_rmsd_A",
    "stalk_ipsae_min",
    "stalk_ipsae_pae_only_min",
    "stalk_mean_pae_max_A",
    "stalk_base_pae_max_A",
    "stalk_plddt_min",
    "stalk_helix_frac_min",
    "stalk_orientation_obs",
    "head_pose_rmsd_A",
    "head_pose_max_rot_deg",
    "head_rotated",
    "reject_reasons",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_tsv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames), delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def resolve_stalk_span(construct: Mapping[str, Any]) -> dict[str, Any]:
    """Return `(cc_start_idx0, cc_len, expected_orientation)` for an Option A, GS-linker, or fixed-head construct."""
    if construct.get("cc_start_idx0") is not None and construct.get("cc_len") is not None:
        return {
            "cc_start_idx0": int(construct["cc_start_idx0"]),
            "cc_len": int(construct["cc_len"]),
            "expected_orientation": str(construct.get("expected_orientation") or "PARALLEL_C3"),
        }
    stalk_id = str(construct["stalk_id"])
    topo = str(construct["topology"])
    seq = str(construct.get("sequence") or "").strip().upper()
    sub_len = int(construct.get("subunit_len") or len(seq))
    meta = STALK_META.get(stalk_id)
    if meta is None:
        raise KeyError(f"Unknown stalk_id {stalk_id!r}")
    cc_len = int(meta["stalk_len"])
    linker_seq = str(construct.get("linker_seq") or "").strip().upper()
    expected_adapter = linker_seq if linker_seq else "AEAAK"
    ad_len = len(expected_adapter)
    if topo == "stalk_n_head_c":
        cc_start = 0
        if seq and seq[cc_len : cc_len + ad_len] != expected_adapter:
            raise ValueError(
                f"{construct['cand_id']}: expected {expected_adapter} at {cc_len}:{cc_len + ad_len}"
            )
    elif topo == "head_n_stalk_c":
        cc_start = sub_len - cc_len
        if seq and seq[cc_start - ad_len : cc_start] != expected_adapter:
            raise ValueError(
                f"{construct['cand_id']}: expected {expected_adapter} at {cc_start - ad_len}:{cc_start}"
            )
    else:
        raise ValueError(f"Unknown topology {topo!r} for {construct['cand_id']}")
    return {
        "cc_start_idx0": cc_start,
        "cc_len": cc_len,
        "expected_orientation": str(meta["expected_orientation"]),
    }


def compute_c3_perm_rmsd(
    chains: Sequence[structure.ChainAtoms],
    res_range: tuple[int, int] | None = None,
) -> float:
    """Compute cyclic-permutation (`B->C->D->B`) CA RMSD (Å) across 3 homotrimer chains after Kabsch alignment."""
    if len(chains) != 3:
        raise ValueError(f"Expected 3 chains for C3 permutation RMSD, got {len(chains)}")
    cas_list: list[np.ndarray] = []
    for ch in chains:
        if res_range is not None:
            lo, hi = int(res_range[0]), int(res_range[1])
            pts = [ch._atom_coord(ri, "CA") for ri in range(lo, min(hi, ch.n_res))]
            cas = np.asarray([p for p in pts if p is not None], dtype=np.float64)
        else:
            cas = ch.ca_coords()
        cas_list.append(cas)
    lengths = {int(len(c)) for c in cas_list}
    if len(lengths) != 1 or min(lengths) < 3:
        return 99.9
    c0, c1, c2 = cas_list
    p = np.concatenate([c0, c1, c2], axis=0)
    q = np.concatenate([c1, c2, c0], axis=0)
    rot, mc, tc = structure.kabsch_align(p, q)
    p_aligned = (p - mc) @ rot + tc
    return round(float(np.sqrt(np.mean(np.sum((p_aligned - q) ** 2, axis=-1)))), 3)


def _unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.zeros(3, dtype=np.float64)


def _compute_hairpin_tip_splay(
    chains: Sequence[structure.ChainAtoms],
    cc_start_idx0: int,
    cc_len: int,
) -> dict[str, float]:
    """Compute hairpin-axis tip splay (max across helix 1 and helix 2) for a C3 6-helix hairpin stalk."""
    cc_end = min(chains[0].n_res, int(cc_start_idx0) + int(cc_len))
    eff_len = cc_end - int(cc_start_idx0)
    if eff_len < 20:
        return {"tip_splay_A": 99.9, "h1_tip_splay_A": 99.9, "h2_tip_splay_A": 99.9}

    mid = eff_len // 2
    trim = 2
    n_cap = min(5, max(2, eff_len // 12))

    def _ring_cent(idx_range: Sequence[int]) -> np.ndarray:
        pts: list[np.ndarray] = []
        for ri in idx_range:
            c_pts = [ch._atom_coord(ri, "CA") for ch in chains]
            if not any(p is None for p in c_pts):
                pts.append(np.asarray(c_pts, dtype=np.float64).mean(axis=0))
        return np.asarray(pts, dtype=np.float64).mean(axis=0)

    n_idx = list(range(cc_start_idx0, cc_start_idx0 + n_cap))
    c_idx = list(range(cc_end - n_cap, cc_end))
    t_idx = list(range(cc_start_idx0 + max(0, mid - 2), cc_start_idx0 + min(eff_len, mid + 3)))
    nc_cap_cent = 0.5 * (_ring_cent(n_idx) + _ring_cent(c_idx))
    turn_cent = _ring_cent(t_idx)
    u_axis = _unit_vec(nc_cap_cent - turn_cent)

    def _helix_splay(idx_seq: Sequence[int]) -> float:
        ring_ca: list[np.ndarray] = []
        for ri in idx_seq:
            pts = [ch._atom_coord(ri, "CA") for ch in chains]
            if not any(p is None for p in pts):
                ring_ca.append(np.asarray(pts, dtype=np.float64))
        if len(ring_ca) < 7:
            return 99.9
        arr = np.asarray(ring_ca, dtype=np.float64)
        win = min(7, len(arr))
        radii: list[float] = []
        for k in range(0, len(arr) - win + 1):
            pts_w = arr[k : k + win].mean(axis=0)
            hc = pts_w.mean(axis=0)
            vecs = pts_w - hc[None, :]
            proj = np.outer(vecs @ u_axis, u_axis)
            radii.append(float(np.mean(np.linalg.norm(vecs - proj, axis=-1))))
        n_edge = max(1, min(3, len(radii) // 4))
        return abs(float(np.mean(radii[-n_edge:])) - float(np.mean(radii[:n_edge])))

    h1_splay = _helix_splay(range(cc_start_idx0 + trim, cc_start_idx0 + mid - 2))
    h2_splay = _helix_splay(range(cc_start_idx0 + mid + 2, cc_end - trim))
    return {
        "tip_splay_A": round(float(max(h1_splay, h2_splay)), 3),
        "h1_tip_splay_A": round(float(h1_splay), 3),
        "h2_tip_splay_A": round(float(h2_splay), 3),
    }


def score_holo_stalk_packing(
    *,
    cif_path: Path,
    confidences_json: Path | Mapping[str, Any] | None,
    cc_start_idx0: int,
    cc_len: int,
    expected_orientation: str,
    binder_chains: Sequence[str] = BINDER_CHAINS,
    gates: Mapping[str, float] = HOLO_STALK_GATES,
) -> dict[str, Any]:
    """Score whether the homotrimer stalk stays packed inside the holo A3G3F complex."""
    cx = structure.load_structure(
        cif_path, target_chain="A", binder_chain=binder_chains[0], glycan_chain_ids=None
    )
    ch_list = [cx.all_chains[cid] for cid in binder_chains]
    cc_start = int(cc_start_idx0)
    cc_end = min(ch_list[0].n_res, cc_start + int(cc_len))
    cc_idx_range = list(range(cc_start, cc_end))

    conf: Mapping[str, Any] | None
    if confidences_json is None:
        conf = None
    elif isinstance(confidences_json, (str, Path)):
        conf = json.loads(Path(confidences_json).read_text(encoding="utf-8"))
    else:
        conf = confidences_json

    stalk_ipsae_min = 0.0
    stalk_ipsae_pae_only_min = 0.0
    stalk_mean_pae_max = 99.9
    stalk_base_pae_max = 99.9

    if conf and conf.get("pae") is not None and len(cc_idx_range) > 0:
        pae_mat = np.asarray(conf["pae"], dtype=np.float64)
        tok_cids = list(conf.get("token_chain_ids") or [])
        chain_tok_cc: dict[str, list[int]] = {}
        if tok_cids and len(tok_cids) == pae_mat.shape[0]:
            for cid in binder_chains:
                all_c = [k for k, tc in enumerate(tok_cids) if str(tc) == cid]
                chain_tok_cc[cid] = all_c[cc_start:cc_end]

        if all(len(chain_tok_cc.get(cid, [])) == len(cc_idx_range) for cid in binder_chains):
            ca_by_cid = {
                cid: cx.all_chains[cid].ca_coords()[cc_start:cc_end] for cid in binder_chains
            }
            cc_base_len = min(14, len(cc_idx_range))
            pair_ipsaes_dist: list[float] = []
            pair_ipsaes_pae: list[float] = []
            dir_mean_paes: list[float] = []
            dir_base_paes: list[float] = []
            for c1, c2 in (
                (binder_chains[0], binder_chains[1]),
                (binder_chains[1], binder_chains[2]),
                (binder_chains[0], binder_chains[2]),
            ):
                t1, t2 = chain_tok_cc[c1], chain_tok_cc[c2]
                d12 = np.linalg.norm(ca_by_cid[c1][:, None, :] - ca_by_cid[c2][None, :, :], axis=-1)
                d21 = d12.T
                p12 = af3_scoring.compute_ipsae_directed(
                    pae_mat[np.ix_(t1, t2)], d12, pae_cutoff=10.0, dist_cutoff=10.0
                )
                p21 = af3_scoring.compute_ipsae_directed(
                    pae_mat[np.ix_(t2, t1)], d21, pae_cutoff=10.0, dist_cutoff=10.0
                )
                q12 = af3_scoring.compute_ipsae_directed(pae_mat[np.ix_(t1, t2)], None, pae_cutoff=10.0)
                q21 = af3_scoring.compute_ipsae_directed(pae_mat[np.ix_(t2, t1)], None, pae_cutoff=10.0)
                pair_ipsaes_dist.append(min(p12, p21))
                pair_ipsaes_pae.append(min(q12, q21))
                dir_mean_paes.append(float(np.mean(pae_mat[np.ix_(t1, t2)])))
                dir_mean_paes.append(float(np.mean(pae_mat[np.ix_(t2, t1)])))
                tb1, tb2 = t1[:cc_base_len], t2[:cc_base_len]
                dir_base_paes.append(float(np.mean(pae_mat[np.ix_(tb1, tb2)])))
                dir_base_paes.append(float(np.mean(pae_mat[np.ix_(tb2, tb1)])))
            stalk_ipsae_min = min(pair_ipsaes_dist)
            stalk_ipsae_pae_only_min = min(pair_ipsaes_pae)
            stalk_mean_pae_max = max(dir_mean_paes)
            stalk_base_pae_max = max(dir_base_paes)

    stalk_plddts = [mg3v2._extract_cc_ca_plddt(cx, cid, cc_idx_range, conf) for cid in binder_chains]
    stalk_plddt_min = min(stalk_plddts) if stalk_plddts else 0.0

    helix_fracs: list[float] = []
    for ch in ch_list:
        ss = mg3v2._assign_residue_ss(ch)
        h_cnt = sum(1 for ri in cc_idx_range if ss[ri] == "H")
        helix_fracs.append(float(h_cnt) / float(len(cc_idx_range)) if cc_idx_range else 0.0)
    stalk_helix_frac_min = min(helix_fracs)

    diag_orient = s2._compute_stalk_orientation_diag(
        cif_path, cc_start_idx0=cc_start, cc_len=cc_len, chain_ids=binder_chains
    )

    cas_cc = [ch.ca_coords()[cc_start:cc_end] for ch in ch_list]
    pairs = ((0, 1), (1, 2), (0, 2))
    n_dists = [float(np.linalg.norm(cas_cc[i][0] - cas_cc[j][0])) for i, j in pairs]
    c_dists = [float(np.linalg.norm(cas_cc[i][-1] - cas_cc[j][-1])) for i, j in pairs]

    if expected_orientation == "HAIRPIN_C3_PARALLEL":
        hp = _compute_hairpin_tip_splay(ch_list, cc_start_idx0=cc_start, cc_len=cc_len)
        tip_splay_A = hp["tip_splay_A"]
    else:
        geom = mg3v2._fit_c3_axis_and_radii(ch_list, cc_start_idx0=cc_start, cc_len=cc_len)
        tip_splay_A = float(geom["tip_splay_A"])

    c3_perm_rmsd_A = compute_c3_perm_rmsd(ch_list)

    reject_reasons: list[str] = []
    if str(diag_orient["stalk_orientation_obs"]) != str(expected_orientation):
        reject_reasons.append(
            f"stalk_orientation={diag_orient['stalk_orientation_obs']}!={expected_orientation}"
        )
    if tip_splay_A > float(gates["tip_splay_max_A"]):
        reject_reasons.append(f"tip_splay_A={tip_splay_A:.3f}>{gates['tip_splay_max_A']}")
    if c3_perm_rmsd_A > float(gates.get("c3_perm_rmsd_max_A", HOLO_STALK_GATES["c3_perm_rmsd_max_A"])):
        max_perm = float(gates.get("c3_perm_rmsd_max_A", HOLO_STALK_GATES["c3_perm_rmsd_max_A"]))
        reject_reasons.append(f"c3_perm_rmsd_A={c3_perm_rmsd_A:.3f}>{max_perm}")
    if stalk_mean_pae_max > float(gates["stalk_mean_pae_max_A"]):
        reject_reasons.append(f"stalk_mean_pae_max={stalk_mean_pae_max:.2f}>{gates['stalk_mean_pae_max_A']}")
    if stalk_plddt_min < float(gates["stalk_plddt_min"]):
        reject_reasons.append(f"stalk_plddt_min={stalk_plddt_min:.2f}<{gates['stalk_plddt_min']}")
    if stalk_helix_frac_min < float(gates["stalk_helix_frac_min"]):
        reject_reasons.append(f"stalk_helix_frac_min={stalk_helix_frac_min:.3f}<{gates['stalk_helix_frac_min']}")
    if stalk_ipsae_pae_only_min < float(gates["stalk_ipsae_pae_only_min"]):
        reject_reasons.append(
            f"stalk_ipsae_pae_only_min={stalk_ipsae_pae_only_min:.3f}<{gates['stalk_ipsae_pae_only_min']}"
        )

    return {
        "stalk_packed": len(reject_reasons) == 0,
        "tip_splay_A": round(tip_splay_A, 3),
        "c3_perm_rmsd_A": c3_perm_rmsd_A,
        "stalk_ipsae_min": round(stalk_ipsae_min, 4),
        "stalk_ipsae_pae_only_min": round(stalk_ipsae_pae_only_min, 4),
        "stalk_mean_pae_max_A": round(stalk_mean_pae_max, 3),
        "stalk_base_pae_max_A": round(stalk_base_pae_max, 3),
        "stalk_plddt_min": round(stalk_plddt_min, 2),
        "stalk_helix_frac_min": round(stalk_helix_frac_min, 4),
        "stalk_n_term_ca_mean_A": round(float(np.mean(n_dists)), 2),
        "stalk_n_term_ca_asym_A": round(max(n_dists) - min(n_dists), 2),
        "stalk_c_term_ca_mean_A": round(float(np.mean(c_dists)), 2),
        "stalk_c_term_ca_asym_A": round(max(c_dists) - min(c_dists), 2),
        **diag_orient,
        "stalk_reject_reasons": reject_reasons,
    }


def compute_interchain_severe_clashes(
    cif_path: Path,
    *,
    binder_chains: Sequence[str] = BINDER_CHAINS,
    cutoff_A: float = 1.8,
) -> int:
    """Count heavy-atom clashes (< cutoff_A) between binder chains and other chains (target, glycan, or sibling binder)."""
    cx = structure.load_structure(
        cif_path, target_chain="A", binder_chain=binder_chains[0], glycan_chain_ids=None
    )
    all_cids = sorted(cx.all_chains.keys())
    bset = set(binder_chains)
    n_clash = 0
    for i, c1 in enumerate(all_cids):
        xyz1 = cx.all_chains[c1].xyz
        if len(xyz1) == 0:
            continue
        for c2 in all_cids[i + 1 :]:
            if c1 not in bset and c2 not in bset:
                continue
            xyz2 = cx.all_chains[c2].xyz
            if len(xyz2) == 0:
                continue
            dmat = np.linalg.norm(xyz1[:, None, :] - xyz2[None, :, :], axis=-1)
            n_clash += int(np.sum(dmat < float(cutoff_A)))
    return n_clash


def _extract_chain_seq1(ch: structure.ChainAtoms) -> str:
    return "".join(w16.AA3_TO_1.get(str(rn).strip().upper(), "X") for rn in ch.resnames)


def _extract_matched_head_cas(
    pred_ch: structure.ChainAtoms,
    ref_ch: structure.ChainAtoms,
    head_ranges_1based: Sequence[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract matched CA coordinates `(pred_cas, ref_cas)` across 1+ 1-based reference head spans."""
    pred_seq = _extract_chain_seq1(pred_ch)
    ref_seq = _extract_chain_seq1(ref_ch)
    pred_cas_all = pred_ch.ca_coords()
    ref_cas_all = ref_ch.ca_coords()
    p_parts: list[np.ndarray] = []
    r_parts: list[np.ndarray] = []
    for lo, hi in head_ranges_1based:
        lo_i = max(0, int(lo) - 1)
        hi_i = min(int(hi), len(ref_seq), len(ref_cas_all))
        if hi_i <= lo_i:
            continue
        seg_seq = ref_seq[lo_i:hi_i]
        r_seg = ref_cas_all[lo_i:hi_i]
        if (
            hi_i <= len(pred_seq)
            and hi_i <= len(pred_cas_all)
            and pred_seq[lo_i:hi_i] == seg_seq
        ):
            p_seg = pred_cas_all[lo_i:hi_i]
        else:
            pos = pred_seq.find(seg_seq)
            if pos < 0 or (pos + len(seg_seq)) > len(pred_cas_all):
                raise ValueError(
                    f"Could not match reference head span ({lo}, {hi}) [{seg_seq[:12]}...] in predicted chain"
                )
            p_seg = pred_cas_all[pos : pos + len(seg_seq)]
        p_parts.append(p_seg)
        r_parts.append(r_seg)
    if not p_parts:
        raise ValueError(f"Empty head residue spans {head_ranges_1based!r}")
    return np.vstack(p_parts), np.vstack(r_parts)


def compute_head_pose_drift(
    pred_cif: Path,
    ref_cif: Path,
    *,
    target_chain: str = "A",
    glycan_chains: Sequence[str] = GLYCAN_CHAINS_A3G3F,
    binder_chains: Sequence[str] = BINDER_CHAINS,
    head_res_range_1based: tuple[int, int] | None = (1, 80),
    head_res_ranges_1based: Sequence[tuple[int, int]] | None = None,
    sushi4_max_res: int = 84,
    max_rmsd_A: float = float(HOLO_STALK_GATES["head_pose_rmsd_max_A"]),
    max_rot_deg: float = float(HOLO_STALK_GATES["head_pose_max_rot_deg"]),
) -> dict[str, Any]:
    """W11-67 `HEAD_POSE_DRIFT` gate: 3-head CA RMSD (`<=2.0 A`) and max per-head rotation (`<=15 deg`).

    Aligns `pred_cif` onto `ref_cif` via common `A3G3F` glycan heavy atoms + `Sushi 4` (`N624`) CA atoms,
    selects the minimum-RMSD bijection over the 3 homomer heads `binder_chains`, and evaluates both
    the 3-head CA RMSD and the maximum per-head Kabsch rotation angle. Flags `HEAD_ROTATED` if exceeded.
    """
    pred_cx = structure.load_structure(
        pred_cif,
        target_chain=target_chain,
        binder_chain=binder_chains[0],
        glycan_chain_ids=tuple(glycan_chains),
    )
    ref_cx = structure.load_structure(
        ref_cif,
        target_chain=target_chain,
        binder_chain=binder_chains[0],
        glycan_chain_ids=tuple(glycan_chains),
    )

    p_anchor_pts: list[np.ndarray] = []
    r_anchor_pts: list[np.ndarray] = []

    if target_chain in pred_cx.all_chains and target_chain in ref_cx.all_chains:
        p_t = pred_cx.all_chains[target_chain]
        r_t = ref_cx.all_chains[target_chain]
        n_s4 = min(int(sushi4_max_res), p_t.n_res, r_t.n_res)
        for ri in range(n_s4):
            p_ca = p_t._atom_coord(ri, "CA")
            r_ca = r_t._atom_coord(ri, "CA")
            if p_ca is not None and r_ca is not None:
                p_anchor_pts.append(p_ca)
                r_anchor_pts.append(r_ca)

    for gcid in glycan_chains:
        if gcid not in pred_cx.all_chains or gcid not in ref_cx.all_chains:
            continue
        p_g = pred_cx.all_chains[gcid]
        r_g = ref_cx.all_chains[gcid]
        p_by_an = {str(an).strip(): p_g.xyz[idx] for idx, an in enumerate(p_g.atom_names)}
        r_by_an = {str(an).strip(): r_g.xyz[idx] for idx, an in enumerate(r_g.atom_names)}
        for an in sorted(set(p_by_an) & set(r_by_an)):
            p_anchor_pts.append(p_by_an[an])
            r_anchor_pts.append(r_by_an[an])

    if len(p_anchor_pts) < 3:
        raise ValueError(
            f"Need >=3 common Sushi 4 / A3G3F anchor atoms between {pred_cif} and {ref_cif}, got {len(p_anchor_pts)}"
        )

    p_anc = np.asarray(p_anchor_pts, dtype=np.float64)
    r_anc = np.asarray(r_anchor_pts, dtype=np.float64)
    rot_anc, mc_anc, tc_anc = structure.kabsch_align(p_anc, r_anc)

    if head_res_ranges_1based is not None:
        spans = tuple((int(a), int(b)) for a, b in head_res_ranges_1based)
    elif head_res_range_1based is not None:
        spans = ((int(head_res_range_1based[0]), int(head_res_range_1based[1])),)
    else:
        r_len = ref_cx.all_chains[binder_chains[0]].n_res
        spans = ((1, r_len),)

    pred_heads: dict[str, np.ndarray] = {}
    ref_heads: dict[str, np.ndarray] = {}
    for cid in binder_chains:
        p_ch = pred_cx.all_chains[cid]
        r_ch = ref_cx.all_chains[cid]
        p_cas, r_cas = _extract_matched_head_cas(p_ch, r_ch, spans)
        pred_heads[cid] = (p_cas - mc_anc) @ rot_anc + tc_anc
        ref_heads[cid] = r_cas

    best_perm: tuple[str, ...] | None = None
    best_sq_err = float("inf")
    for perm in itertools.permutations(binder_chains):
        sq_list = [
            float(np.mean(np.sum((pred_heads[p_cid] - ref_heads[r_cid]) ** 2, axis=-1)))
            for p_cid, r_cid in zip(perm, binder_chains)
        ]
        mean_sq = float(np.mean(sq_list))
        if mean_sq < best_sq_err:
            best_sq_err = mean_sq
            best_perm = tuple(perm)

    assert best_perm is not None
    per_head_rmsd: dict[str, float] = {}
    per_head_rot: dict[str, float] = {}
    all_p: list[np.ndarray] = []
    all_r: list[np.ndarray] = []

    for p_cid, r_cid in zip(best_perm, binder_chains):
        p_h = pred_heads[p_cid]
        r_h = ref_heads[r_cid]
        all_p.append(p_h)
        all_r.append(r_h)
        per_head_rmsd[r_cid] = round(float(np.sqrt(np.mean(np.sum((p_h - r_h) ** 2, axis=-1)))), 3)
        rot_h, _, _ = structure.kabsch_align(r_h, p_h)
        cos_t = float(np.clip((np.trace(rot_h) - 1.0) / 2.0, -1.0, 1.0))
        per_head_rot[r_cid] = round(float(math.degrees(math.acos(cos_t))), 2)

    all_p_arr = np.vstack(all_p)
    all_r_arr = np.vstack(all_r)
    head_pose_rmsd_A = round(float(np.sqrt(np.mean(np.sum((all_p_arr - all_r_arr) ** 2, axis=-1)))), 3)
    head_pose_max_rot_deg = round(float(max(per_head_rot.values())), 2)
    head_rotated = bool(
        (head_pose_rmsd_A > float(max_rmsd_A)) or (head_pose_max_rot_deg > float(max_rot_deg))
    )
    return {
        "head_pose_rmsd_A": head_pose_rmsd_A,
        "head_pose_max_rot_deg": head_pose_max_rot_deg,
        "per_head_rmsd_A": per_head_rmsd,
        "per_head_rot_deg": per_head_rot,
        "best_chain_perm": list(best_perm),
        "n_anchor_atoms": int(len(p_anc)),
        "head_rotated": head_rotated,
        "head_pose_pass": not head_rotated,
        "flag": "HEAD_ROTATED" if head_rotated else "OK",
    }


def _score_seed_runs_holo(
    *,
    cand: Mapping[str, Any],
    seed_runs: Sequence[tuple[int, Path, Path]],
    full_bare_map: structure.FullBareStericMap | None,
    max_bond_len_A: float = 2.2,
    relax: bool = True,
    relaxer: rbs.PreScoreRelaxer | None = None,
    head_pose_ref_cif: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Pool samples across `seed_runs`, pick top intact sample (W11-58), relax, and score glyco + stalk."""
    pooled = w16b.select_top_intact_across_seeds(seed_runs, max_bond_len_A=max_bond_len_A)
    best = pooled["best"]
    span = resolve_stalk_span(cand)

    if best is None:
        row = {
            "cand_id": str(cand["cand_id"]),
            "head_id": str(cand["head_id"]),
            "stalk_id": str(cand["stalk_id"]),
            "topology": str(cand["topology"]),
            "subunit_len": int(cand["subunit_len"]),
            "optA_holo_pass": False,
            "pos_pass": False,
            "stalk_packed": False,
            "intact": False,
            "n_intact_samples": 0,
            "n_samples_inspected": int(pooled["n_inspected"]),
            "best_seed": "",
            "best_sample": "",
            "ranking_score": "",
            "reject_reasons": "BROKEN_GLYCAN_BONDS" if pooled["n_inspected"] > 0 else "MISSING_AF3_OUTPUTS",
        }
        return row, {"cand_id": cand["cand_id"], "status": row["reject_reasons"], "pooled": pooled}

    scored_cif = best["cif"]
    rel_meta: dict[str, Any] | None = None
    if relax:
        rel_meta = dict(rbs.relax_cif_before_score(best["cif"], af3_json=best["af3_json"], relaxer=relaxer))
        scored_cif = Path(rel_meta["relaxed_cif"])

    sc = w16.score_wave16_complex_state(
        state_name="pos_n624_a3g3f",
        struct_path=scored_cif,
        summary_json=best["summary"],
        confidences_json=best["confidences"],
        af3_json=best["af3_json"],
        binder_chains=BINDER_CHAINS,
        requires_sushi4_lock=False,
        full_bare_map=full_bare_map,
        max_bond_len_A=max_bond_len_A,
    )
    stalk_ev = score_holo_stalk_packing(
        cif_path=scored_cif,
        confidences_json=best["confidences"],
        cc_start_idx0=span["cc_start_idx0"],
        cc_len=span["cc_len"],
        expected_orientation=span["expected_orientation"],
        binder_chains=BINDER_CHAINS,
    )
    severe_clashes_18A = compute_interchain_severe_clashes(scored_cif, binder_chains=BINDER_CHAINS, cutoff_A=1.8)

    eff_ref_cif = head_pose_ref_cif
    if (
        eff_ref_cif is None
        and str(cand.get("head_id", "")) == "104_m01"
        and int(cand.get("subunit_len", 0)) >= 80
        and DEFAULT_HEAD_POSE_REF_CIF.exists()
    ):
        eff_ref_cif = DEFAULT_HEAD_POSE_REF_CIF

    head_pose_ev: dict[str, Any] | None = None
    head_rotated = False
    if eff_ref_cif is not None:
        head_ranges = cand.get("head_res_ranges_1based")
        head_pose_ev = compute_head_pose_drift(
            scored_cif,
            Path(eff_ref_cif),
            binder_chains=BINDER_CHAINS,
            head_res_range_1based=tuple(cand["head_res_range_1based"]) if cand.get("head_res_range_1based") else (1, 80),
            head_res_ranges_1based=[tuple(x) for x in head_ranges] if head_ranges else None,
        )
        head_rotated = bool(head_pose_ev["head_rotated"])

    pg = sc.get("per_gal_iptm") or {}
    pos_pass = bool(sc.get("state_pass", False)) and (severe_clashes_18A == 0)
    stalk_packed = bool(stalk_ev.get("stalk_packed", False))
    optA_pass = bool(pos_pass and stalk_packed and (not head_rotated))

    reasons: list[str] = []
    if head_rotated and head_pose_ev is not None:
        reasons.append(
            f"HEAD_ROTATED(rmsd={head_pose_ev['head_pose_rmsd_A']:.2f}A,rot={head_pose_ev['head_pose_max_rot_deg']:.1f}deg)"
        )
    if not pos_pass:
        if int(sc.get("n_gals_engaged_c45", 0)) < 3:
            reasons.append(f"n_gals_engaged={sc.get('n_gals_engaged_c45')}<3")
        if int(sc.get("ch_pi_trp_tyr_gal", 0)) < 3:
            reasons.append(f"ch_pi_trp_tyr_gal={sc.get('ch_pi_trp_tyr_gal')}<3")
        if not bool(sc.get("o4_hbond_ok", False)):
            reasons.append("o4_hbond_ok=False")
        if int(sc.get("core_fuc_c45", 0)) > 0:
            reasons.append(f"core_fuc_c45={sc.get('core_fuc_c45')}>0")
        if int(sc.get("core_cf_c45", 0)) > int(w16.WAVE16_COMPLEX_GATES["core_cf_c45_max"]):
            reasons.append(f"core_cf_c45={sc.get('core_cf_c45')}>{w16.WAVE16_COMPLEX_GATES['core_cf_c45_max']}")
        if int(sc.get("full_bare_clash_3A", 0)) > 0:
            reasons.append(f"full_bare_clash_3A={sc.get('full_bare_clash_3A')}>0")
        if severe_clashes_18A > 0:
            reasons.append(f"severe_clashes_18A={severe_clashes_18A}>0")
    reasons.extend(stalk_ev.get("stalk_reject_reasons") or [])

    row = {
        "cand_id": str(cand["cand_id"]),
        "head_id": str(cand["head_id"]),
        "stalk_id": str(cand["stalk_id"]),
        "topology": str(cand["topology"]),
        "subunit_len": int(cand["subunit_len"]),
        "optA_holo_pass": optA_pass,
        "pos_pass": pos_pass,
        "stalk_packed": stalk_packed,
        "intact": bool(sc.get("intact", False)),
        "n_intact_samples": int(pooled["n_intact"]),
        "n_samples_inspected": int(pooled["n_inspected"]),
        "best_seed": int(best["seed"]),
        "best_sample": str(best["sample_name"]),
        "ranking_score": round(float(best["ranking_score"]), 4),
        "n_gals_engaged": int(sc.get("n_gals_engaged_c45", 0)),
        "ch_pi_trp_tyr_gal": int(sc.get("ch_pi_trp_tyr_gal", 0)),
        "o4_hbond_ok": bool(sc.get("o4_hbond_ok", False)),
        "gal_iptm_mean": sc.get("gal_iptm_mean", ""),
        "per_gal_iptm_L": pg.get("L", ""),
        "per_gal_iptm_M": pg.get("M", ""),
        "per_gal_iptm_N": pg.get("N", ""),
        "min_gal_o34_dist_A": sc.get("min_gal_o34_dist_A", ""),
        "core_fuc_c45": int(sc.get("core_fuc_c45", 0)),
        "core_cf_c45": int(sc.get("core_cf_c45", 0)),
        "full_bare_clash_3A": int(sc.get("full_bare_clash_3A", 0)),
        "severe_clashes_18A": int(severe_clashes_18A),
        "binder_target_iptm": sc.get("binder_target_iptm", ""),
        "sushi4_polar_bsa_A2": sc.get("sushi4_polar_bsa_A2", ""),
        "sushi4_hyd_bsa_A2": sc.get("sushi4_hyd_bsa_A2", ""),
        "tip_splay_A": stalk_ev["tip_splay_A"],
        "c3_perm_rmsd_A": stalk_ev["c3_perm_rmsd_A"],
        "stalk_ipsae_min": stalk_ev["stalk_ipsae_min"],
        "stalk_ipsae_pae_only_min": stalk_ev["stalk_ipsae_pae_only_min"],
        "stalk_mean_pae_max_A": stalk_ev["stalk_mean_pae_max_A"],
        "stalk_base_pae_max_A": stalk_ev["stalk_base_pae_max_A"],
        "stalk_plddt_min": stalk_ev["stalk_plddt_min"],
        "stalk_helix_frac_min": stalk_ev["stalk_helix_frac_min"],
        "stalk_orientation_obs": stalk_ev["stalk_orientation_obs"],
        "stalk_h1_parallel_dot_min": stalk_ev["stalk_h1_parallel_dot_min"],
        "stalk_h2_parallel_dot_min": stalk_ev["stalk_h2_parallel_dot_min"],
        "stalk_intra_h1_h2_dot_mean": stalk_ev["stalk_intra_h1_h2_dot_mean"],
        "stalk_n_term_ca_mean_A": stalk_ev["stalk_n_term_ca_mean_A"],
        "stalk_n_term_ca_asym_A": stalk_ev["stalk_n_term_ca_asym_A"],
        "stalk_c_term_ca_mean_A": stalk_ev["stalk_c_term_ca_mean_A"],
        "stalk_c_term_ca_asym_A": stalk_ev["stalk_c_term_ca_asym_A"],
        "head_pose_rmsd_A": head_pose_ev["head_pose_rmsd_A"] if head_pose_ev is not None else "",
        "head_pose_max_rot_deg": head_pose_ev["head_pose_max_rot_deg"] if head_pose_ev is not None else "",
        "head_rotated": head_rotated if head_pose_ev is not None else "",
        "reject_reasons": "; ".join(reasons),
    }
    detail = {
        "row": row,
        "glyco_score": sc,
        "stalk_eval": stalk_ev,
        "head_pose_eval": head_pose_ev,
        "selected_cif": str(best["cif"]),
        "scored_cif": str(scored_cif),
        "relax_meta": rel_meta,
    }
    return row, detail


def score_optA_holo_a3g3f(
    *,
    run_dir: Path = DEFAULT_RUN_DIR,
    manifest_json: Path | None = None,
    shard_id: str = DEFAULT_SHARD_ID,
    full_bare_cif: Path | None = None,
    out_tsv: Path | None = None,
    max_bond_len_A: float = 2.2,
    relax: bool = True,
    relaxer: rbs.PreScoreRelaxer | None = None,
    head_pose_ref_cif: Path | None = None,
) -> dict[str, Any]:
    """Score all 9 constructs x 2 seeds in `optA_wt_upgraded_holo_a3g3f_s01`."""
    run_dir = Path(run_dir)
    mpath = Path(manifest_json) if manifest_json is not None else (run_dir / "optA_wt_upgraded_manifest.json")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))

    seeds = [int(s) for s in manifest.get("seeds", [101, 202])]
    holo_in_dir = run_dir / "inputs" / "holo_a3g3f"
    val_af3_dir = run_dir / "af3_out_colab" / shard_id / "val_af3"
    if not val_af3_dir.is_dir():
        raise FileNotFoundError(f"Missing val_af3 directory: {val_af3_dir}")

    fb_cif = w14.resolve_full_bare_cif(full_bare_cif)
    fb_map = structure.load_full_bare_steric_map(fb_cif, exclude_ranges=((549, 726),))

    summary_rows: list[dict[str, Any]] = []
    per_seed_rows: list[dict[str, Any]] = []
    details_by_cand: dict[str, Any] = {}

    owned_relaxer = rbs.PreScoreRelaxer() if (relax and relaxer is None) else None
    active_relaxer = relaxer if relaxer is not None else owned_relaxer
    try:
        for cand in manifest["constructs"]:
            cid = str(cand["cand_id"])
            seed_runs: list[tuple[int, Path, Path]] = []
            for s in seeds:
                jname = f"{cid}_pos_n624_a3g3f_s{s}"
                jp = holo_in_dir / f"{jname}.json"
                pdir = w16b._find_pred_dir(val_af3_dir, jname)
                seed_runs.append((s, pdir, jp))

                s_row, _ = _score_seed_runs_holo(
                    cand=cand,
                    seed_runs=[(s, pdir, jp)],
                    full_bare_map=fb_map,
                    max_bond_len_A=max_bond_len_A,
                    relax=relax,
                    relaxer=active_relaxer,
                    head_pose_ref_cif=head_pose_ref_cif,
                )
                s_row["seed"] = s
                per_seed_rows.append(s_row)

            pooled_row, pooled_detail = _score_seed_runs_holo(
                cand=cand,
                seed_runs=seed_runs,
                full_bare_map=fb_map,
                max_bond_len_A=max_bond_len_A,
                relax=relax,
                relaxer=active_relaxer,
                head_pose_ref_cif=head_pose_ref_cif,
            )
            summary_rows.append(pooled_row)
            details_by_cand[cid] = pooled_detail
    finally:
        relax_stats = dict(active_relaxer.stats) if active_relaxer is not None else {}
        if owned_relaxer is not None:
            owned_relaxer.close()

    summary_rows.sort(
        key=lambda r: (
            0 if r.get("optA_holo_pass") else 1,
            0 if r.get("pos_pass") else 1,
            -int(r.get("n_gals_engaged") or 0),
            -int(r.get("ch_pi_trp_tyr_gal") or 0),
            0 if (r.get("core_fuc_c45") == 0 and r.get("full_bare_clash_3A") == 0) else 1,
            0 if r.get("stalk_packed") else 1,
            -float(r.get("gal_iptm_mean") or 0.0),
            str(r["cand_id"]),
        )
    )

    summary_tsv = Path(out_tsv) if out_tsv is not None else (run_dir / "optA_holo_a3g3f_summary.tsv")
    per_seed_tsv = summary_tsv.with_name("optA_holo_a3g3f_per_seed.tsv")
    scores_json = summary_tsv.with_name("optA_holo_a3g3f_scores.json")

    _write_tsv(summary_tsv, summary_rows, SUMMARY_TSV_FIELDS)
    _write_tsv(per_seed_tsv, per_seed_rows, PER_SEED_TSV_FIELDS)
    scores_json.write_text(
        json.dumps(
            {
                "scored_utc": _utc_now(),
                "run_dir": str(run_dir),
                "shard_id": shard_id,
                "full_bare_cif": str(fb_cif),
                "n_constructs": len(summary_rows),
                "n_optA_holo_pass": sum(1 for r in summary_rows if r.get("optA_holo_pass")),
                "n_pos_pass": sum(1 for r in summary_rows if r.get("pos_pass")),
                "n_stalk_packed": sum(1 for r in summary_rows if r.get("stalk_packed")),
                "summary_rows": summary_rows,
                "per_seed_rows": per_seed_rows,
                "details": details_by_cand,
            },
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )

    return {
        "status": "OPTA_HOLO_A3G3F_SCORED",
        "run_dir": str(run_dir),
        "summary_tsv": str(summary_tsv),
        "per_seed_tsv": str(per_seed_tsv),
        "scores_json": str(scores_json),
        "n_constructs": len(summary_rows),
        "n_optA_holo_pass": sum(1 for r in summary_rows if r.get("optA_holo_pass")),
        "n_pos_pass": sum(1 for r in summary_rows if r.get("pos_pass")),
        "n_stalk_packed": sum(1 for r in summary_rows if r.get("stalk_packed")),
        "winners": [r["cand_id"] for r in summary_rows if r.get("optA_holo_pass")],
        "summary_rows": summary_rows,
    }


def score_single_probe(
    *,
    probe_json: Path,
    max_bond_len_A: float = 2.2,
    relax: bool = True,
    relaxer: rbs.PreScoreRelaxer | None = None,
) -> dict[str, Any]:
    """Score a single AF3 probe spec (used by `run_linker_bisect.py` on `work`)."""
    spec = json.loads(Path(probe_json).read_text(encoding="utf-8"))
    cand = dict(spec["cand"])
    seed = int(spec.get("seed", 101))
    af3_json = Path(spec["af3_json"])
    pred_dir = Path(spec["pred_dir"])
    out_json = Path(spec["out_json"])
    fb_cif = w14.resolve_full_bare_cif(spec.get("full_bare_cif"))
    fb_map = structure.load_full_bare_steric_map(fb_cif, exclude_ranges=((549, 726),))

    owned_relaxer = rbs.PreScoreRelaxer() if (relax and relaxer is None) else None
    active_relaxer = relaxer if relaxer is not None else owned_relaxer
    try:
        row, detail = _score_seed_runs_holo(
            cand=cand,
            seed_runs=[(seed, pred_dir, af3_json)],
            full_bare_map=fb_map,
            max_bond_len_A=max_bond_len_A,
            relax=relax,
            relaxer=active_relaxer,
            head_pose_ref_cif=Path(spec["head_pose_ref_cif"]) if spec.get("head_pose_ref_cif") else None,
        )
    finally:
        if owned_relaxer is not None:
            owned_relaxer.close()

    payload = {
        "status": "SINGLE_PROBE_SCORED",
        "scored_utc": _utc_now(),
        "cand_id": str(cand["cand_id"]),
        "seed": seed,
        "row": row,
        "detail": detail,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score Option A Holo A3G3F AF3 batch.")
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--shard-id", type=str, default=DEFAULT_SHARD_ID)
    ap.add_argument("--full-bare-cif", type=Path, default=None)
    ap.add_argument("--out-tsv", type=Path, default=None)
    ap.add_argument("--probe-json", type=Path, default=None, help="Score a single AF3 probe spec JSON.")
    ap.add_argument("--max-bond-len-A", type=float, default=2.2)
    ap.add_argument(
        "--relax",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run pre-scoring relaxation (tmol/OpenMM GLYCAM06j) before clash/H-bond scoring (default: ON).",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.probe_json is not None:
        res_probe = score_single_probe(
            probe_json=args.probe_json,
            max_bond_len_A=args.max_bond_len_A,
            relax=args.relax,
        )
        print(json.dumps({"status": res_probe["status"], "row": res_probe["row"]}, indent=2))
        return 0

    res = score_optA_holo_a3g3f(
        run_dir=args.run_dir,
        manifest_json=args.manifest,
        shard_id=args.shard_id,
        full_bare_cif=args.full_bare_cif,
        out_tsv=args.out_tsv,
        max_bond_len_A=args.max_bond_len_A,
        relax=args.relax,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "summary_rows"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
