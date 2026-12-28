#!/usr/bin/env python3
"""Score Stage 1B Holo 3x free-head AF3 outputs (`fixed_head_trimer_rfd4`) & promote passers to Stage 2 (+ CC-Tri)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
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

from af3_hall import structure  # noqa: E402
import math
import relax_before_score as rbs  # noqa: E402
import run_fixed_head_trimer_design as fht  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402
import run_wave16b_16a_homotrimer_multiseed as w16b  # noqa: E402
import score_fixed_head_stage1a_apo as s1a  # noqa: E402
import score_optA_holo_a3g3f as opta_sc  # noqa: E402
import wave14_gal_triad_geometry as w14  # noqa: E402

DEFAULT_OUT_DIR: Path = fht.DEFAULT_OUT_DIR
DEFAULT_REF_CIF: Path = fht.DEFAULT_REF_CIF
DEFAULT_REF_AF3_JSON: Path = fht.DEFAULT_REF_AF3_JSON
DEFAULT_QUEUE_DIR: Path = s1a.DEFAULT_QUEUE_DIR
BINDER_CHAINS: tuple[str, str, str] = ("B", "C", "D")
GLYCAN_CHAINS_A3G3F: tuple[str, ...] = opta_sc.GLYCAN_CHAINS_A3G3F

LANDING_ZONE_R_RANGE_A: tuple[float, float] = (7.0, 16.0)
LANDING_ZONE_Z_RANGE_A: tuple[float, float] = (12.0, 26.0)
GAL_TIP_CHAINS_A3G3F: tuple[str, ...] = ("N", "O", "P")
LOCAL_GAL_HEAD_RMSD_MAX_A: float = 2.2
JOB_NAME_RE = re.compile(r"^(?P<cand_id>.+)_headonly_holo_3x_n624_a3g3f_s(?P<seed>\d+)$")

STAGE1B_SUMMARY_FIELDS: tuple[str, ...] = (
    "rank",
    "cand_id",
    "seed",
    "job_name",
    "shard_id",
    "strategy",
    "stage1b_pass",
    "intact",
    "n_intact",
    "n_samples_inspected",
    "best_sample",
    "ranking_score",
    "n_gal_engaged",
    "ch_pi_trp_tyr_gal",
    "o4_hbond_ok",
    "gal_iptm_mean",
    "per_gal_iptm_L",
    "per_gal_iptm_M",
    "per_gal_iptm_N",
    "min_gal_o34_dist_A",
    "local_gal_head_rmsd_mean_A",
    "local_gal_head_rmsd_max_A",
    "local_gal_head_rot_max_deg",
    "local_gal_pose_ok",
    "head_aligned_cterm_r_mean_A",
    "head_aligned_cterm_z_mean_A",
    "head_aligned_cterm_r_B_A",
    "head_aligned_cterm_z_B_A",
    "head_aligned_cterm_r_C_A",
    "head_aligned_cterm_z_C_A",
    "head_aligned_cterm_r_D_A",
    "head_aligned_cterm_z_D_A",
    "head_aligned_in_landing_zone",
    "head_pose_rmsd_A",
    "head_pose_max_rot_deg",
    "head_rotated",
    "per_head_rmsd_B_A",
    "per_head_rmsd_C_A",
    "per_head_rmsd_D_A",
    "per_head_rot_B_deg",
    "per_head_rot_C_deg",
    "per_head_rot_D_deg",
    "cterm_r_B_A",
    "cterm_z_B_A",
    "cterm_r_C_A",
    "cterm_z_C_A",
    "cterm_r_D_A",
    "cterm_z_D_A",
    "cterm_r_min_A",
    "cterm_r_mean_A",
    "cterm_r_max_A",
    "cterm_z_min_A",
    "cterm_z_mean_A",
    "cterm_z_max_A",
    "cterm_pair_dist_min_A",
    "cterm_pair_dist_mean_A",
    "cterm_pair_dist_max_A",
    "cterm_in_landing_zone",
    "core_fuc_c45",
    "core_cf_c45",
    "sushi4_clash_22A",
    "glycan_clash_22A",
    "inter_binder_clash_22A",
    "severe_clashes_18A",
    "full_bare_clash_3A",
    "binder_target_iptm",
    "sushi4_polar_bsa_A2",
    "sushi4_hyd_bsa_A2",
    "reject_reasons",
    "scored_cif",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: Any, *, indent: int = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=indent, default=str) + "\n", encoding="utf-8")
    return path


def _write_tsv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fieldnames), delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: "" if r.get(k) is None else r.get(k) for k in fieldnames})
    return path


def _parse_job_name(job_name: str) -> tuple[str, int]:
    m = JOB_NAME_RE.match(str(job_name).strip())
    if not m:
        raise ValueError(f"Unrecognized Stage 1B Holo 3x job name: {job_name!r}")
    return str(m.group("cand_id")), int(m.group("seed"))


def _resolve_input_af3_json(out_dir: Path, shard_id: str, job_name: str) -> Path:
    cand_paths = [
        out_dir / "af3_ready" / "stage1_head_only" / "holo_3x_free_heads" / f"{job_name}.json",
        out_dir / "stage1b_holo3x_shards" / shard_id / f"{job_name}.json",
        out_dir / "stage1b_holo_shards" / shard_id / f"{job_name}.json",
    ]
    for p in cand_paths:
        if p.exists():
            return p
    return cand_paths[0]


def _count_chain_group_clashes(
    cx: structure.ComplexCoords,
    group_a: Sequence[str],
    group_b: Sequence[str],
    *,
    cutoff_A: float = 2.2,
) -> int:
    """Count heavy-atom pairs `< cutoff_A` between disjoint chain sets `group_a` and `group_b`."""
    n_clash = 0
    for ca in group_a:
        ch_a = cx.all_chains.get(ca)
        if ch_a is None or len(ch_a.xyz) == 0:
            continue
        for cb in group_b:
            if ca == cb:
                continue
            ch_b = cx.all_chains.get(cb)
            if ch_b is None or len(ch_b.xyz) == 0:
                continue
            dmat = np.linalg.norm(ch_a.xyz[:, None, :] - ch_b.xyz[None, :, :], axis=-1)
            n_clash += int(np.sum(dmat < float(cutoff_A)))
    return n_clash


def _count_intra_group_interchain_clashes(
    cx: structure.ComplexCoords,
    chains: Sequence[str],
    *,
    cutoff_A: float = 2.2,
) -> int:
    n_clash = 0
    for i, c1 in enumerate(chains):
        ch1 = cx.all_chains.get(c1)
        if ch1 is None or len(ch1.xyz) == 0:
            continue
        for c2 in chains[i + 1 :]:
            ch2 = cx.all_chains.get(c2)
            if ch2 is None or len(ch2.xyz) == 0:
                continue
            dmat = np.linalg.norm(ch1.xyz[:, None, :] - ch2.xyz[None, :, :], axis=-1)
            n_clash += int(np.sum(dmat < float(cutoff_A)))
    return n_clash


def compute_holo3x_cterm_cylindrical_coords(
    pred_cif: Path,
    ref_cif: Path,
    *,
    ref_geom: Mapping[str, Any] | None = None,
    target_chain: str = "A",
    glycan_chains: Sequence[str] = GLYCAN_CHAINS_A3G3F,
    binder_chains: Sequence[str] = BINDER_CHAINS,
    sushi4_max_res: int = 84,
    r_range_A: tuple[float, float] = LANDING_ZONE_R_RANGE_A,
    z_range_A: tuple[float, float] = LANDING_ZONE_Z_RANGE_A,
) -> dict[str, Any]:
    """Measure actual bound C-term `(r, z)` of chains `B, C, D` in the `Sushi4+A3G3F`-aligned `w16b` axis frame."""
    rg = dict(ref_geom) if ref_geom is not None else s1a._extract_w16b_axis_and_chain_b_ref(ref_cif)
    o_heads = np.asarray(rg["o_heads"], dtype=np.float64)
    u_hat = np.asarray(rg["u_hat"], dtype=np.float64)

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

    p_anc: list[np.ndarray] = []
    r_anc: list[np.ndarray] = []
    if target_chain in pred_cx.all_chains and target_chain in ref_cx.all_chains:
        p_t = pred_cx.all_chains[target_chain]
        r_t = ref_cx.all_chains[target_chain]
        for ri in range(min(int(sushi4_max_res), p_t.n_res, r_t.n_res)):
            p_ca = p_t._atom_coord(ri, "CA")
            r_ca = r_t._atom_coord(ri, "CA")
            if p_ca is not None and r_ca is not None:
                p_anc.append(p_ca)
                r_anc.append(r_ca)

    for gcid in glycan_chains:
        if gcid not in pred_cx.all_chains or gcid not in ref_cx.all_chains:
            continue
        p_g = pred_cx.all_chains[gcid]
        r_g = ref_cx.all_chains[gcid]
        p_by_an = {str(an).strip(): p_g.xyz[idx] for idx, an in enumerate(p_g.atom_names)}
        r_by_an = {str(an).strip(): r_g.xyz[idx] for idx, an in enumerate(r_g.atom_names)}
        for an in sorted(set(p_by_an) & set(r_by_an)):
            p_anc.append(p_by_an[an])
            r_anc.append(r_by_an[an])

    if len(p_anc) < 3:
        raise ValueError(f"Need >=3 common Sushi4/A3G3F anchor atoms for C-term (r, z), got {len(p_anc)}")

    rot_anc, mc_anc, tc_anc = structure.kabsch_align(
        np.asarray(p_anc, dtype=np.float64),
        np.asarray(r_anc, dtype=np.float64),
    )

    per_chain: dict[str, dict[str, float]] = {}
    c_pts: dict[str, np.ndarray] = {}
    for cid in binder_chains:
        ch = pred_cx.all_chains[cid]
        ca_last = np.asarray(ch.ca_coords()[-1], dtype=np.float64)
        p_aligned = (ca_last - mc_anc) @ rot_anc + tc_anc
        v = p_aligned - o_heads
        z_val = float(np.dot(v, u_hat))
        r_val = float(np.linalg.norm(v - z_val * u_hat))
        per_chain[cid] = {"r_A": round(r_val, 2), "z_A": round(z_val, 2)}
        c_pts[cid] = p_aligned

    r_vals = [per_chain[c]["r_A"] for c in binder_chains]
    z_vals = [per_chain[c]["z_A"] for c in binder_chains]
    pair_dists = [
        float(np.linalg.norm(c_pts[c1] - c_pts[c2]))
        for i, c1 in enumerate(binder_chains)
        for c2 in binder_chains[i + 1 :]
    ]
    in_zone = all(
        (float(r_range_A[0]) <= per_chain[c]["r_A"] <= float(r_range_A[1]))
        and (float(z_range_A[0]) <= per_chain[c]["z_A"] <= float(z_range_A[1]))
        for c in binder_chains
    )
    return {
        "per_chain": per_chain,
        "cterm_r_min_A": round(min(r_vals), 2),
        "cterm_r_mean_A": round(float(np.mean(r_vals)), 2),
        "cterm_r_max_A": round(max(r_vals), 2),
        "cterm_z_min_A": round(min(z_vals), 2),
        "cterm_z_mean_A": round(float(np.mean(z_vals)), 2),
        "cterm_z_max_A": round(max(z_vals), 2),
        "cterm_pair_dist_min_A": round(min(pair_dists), 2),
        "cterm_pair_dist_mean_A": round(float(np.mean(pair_dists)), 2),
        "cterm_pair_dist_max_A": round(max(pair_dists), 2),
        "cterm_in_landing_zone": in_zone,
    }


def _resolve_head_spans_for_cif(cif_path: Path) -> tuple[str, list[tuple[int, int]]]:
    cx = structure.load_structure(cif_path, target_chain="A", binder_chain="B", glycan_chain_ids=None)
    seq_b = "".join(w16.AA3_TO_1.get(str(rn).strip().upper(), "X") for rn in cx.all_chains["B"].resnames)
    seg = s1a._parse_headonly_segments(seq_b, is_posctl=False)
    strat = str(seg["strategy"])
    if strat == "strategy1_104_H3_elbow":
        return strat, [(1, 80)]
    if strat == "strategy2_CP_104_S3S4":
        return strat, [(29, 80), (1, 27)]
    return strat, [(1, 80)]


def compute_local_gal_head_pose_and_aligned_cterm(
    pred_cif: Path,
    ref_cif: Path,
    *,
    ref_geom: Mapping[str, Any] | None = None,
    head_res_ranges_1based: Sequence[tuple[int, int]] = ((1, 80),),
    binder_chains: Sequence[str] = BINDER_CHAINS,
    gal_chains: Sequence[str] = GAL_TIP_CHAINS_A3G3F,
    fallback_glycan_chains: Sequence[str] = GLYCAN_CHAINS_A3G3F,
    local_rmsd_max_A: float = LOCAL_GAL_HEAD_RMSD_MAX_A,
    local_rot_max_deg: float = 15.0,
) -> dict[str, Any]:
    """Measure per-Gal-ring-aligned head pose fidelity & head-aligned C-term `(r, z)` in `w16b` frame.

    In Stage 1B (free heads, ZERO `CC-Tri`), the 3 `A3G3F` glycan arms flex independently. Aligning each
    head via its bound Gal ring onto the matching `w16b` Gal isolates true sugar-pocket pose preservation
    from glycan-arm hinging, while aligning each head core onto `w16b` measures where its Holo C-terminus
    lands relative to the `CC-Tri` target zone `(O_heads, u_hat)`.
    """
    rg = dict(ref_geom) if ref_geom is not None else s1a._extract_w16b_axis_and_chain_b_ref(ref_cif)
    o_heads = np.asarray(rg["o_heads"], dtype=np.float64)
    u_hat = np.asarray(rg["u_hat"], dtype=np.float64)

    pred_cx = structure.load_structure(
        pred_cif, target_chain="A", binder_chain=binder_chains[0], glycan_chain_ids=tuple(fallback_glycan_chains)
    )
    ref_cx = structure.load_structure(
        ref_cif, target_chain="A", binder_chain=binder_chains[0], glycan_chain_ids=tuple(fallback_glycan_chains)
    )
    active_gals = [g for g in gal_chains if g in pred_cx.all_chains and g in ref_cx.all_chains]
    if not active_gals:
        active_gals = [g for g in fallback_glycan_chains if g in pred_cx.all_chains and g in ref_cx.all_chains]
    if not active_gals:
        raise ValueError(f"No common Gal chains between {pred_cif} and {ref_cif}")

    ref_gal_to_head: dict[str, str] = {}
    for g in active_gals:
        g_xyz = ref_cx.all_chains[g].xyz
        ref_gal_to_head[g] = min(
            binder_chains,
            key=lambda rb: float(np.min(np.linalg.norm(ref_cx.all_chains[rb].xyz[:, None, :] - g_xyz[None, :, :], axis=-1))),
        )

    loc_rmsds: list[float] = []
    loc_rots: list[float] = []
    ha_cterm: dict[str, dict[str, float]] = {}

    for cid in binder_chains:
        p_ch = pred_cx.all_chains[cid]
        bg = min(
            active_gals,
            key=lambda g: float(np.min(np.linalg.norm(p_ch.xyz[:, None, :] - pred_cx.all_chains[g].xyz[None, :, :], axis=-1))),
        )
        rb = ref_gal_to_head[bg]
        r_ch = ref_cx.all_chains[rb]

        p_cas, r_cas = opta_sc._extract_matched_head_cas(p_ch, r_ch, head_res_ranges_1based)

        pg_ch = pred_cx.all_chains[bg]
        rg_ch = ref_cx.all_chains[bg]
        p_an = {str(a).strip(): pg_ch.xyz[i] for i, a in enumerate(pg_ch.atom_names)}
        r_an = {str(a).strip(): rg_ch.xyz[i] for i, a in enumerate(rg_ch.atom_names)}
        common = sorted(set(p_an) & set(r_an))
        if len(common) >= 3:
            rot_g, mc_g, tc_g = structure.kabsch_align(
                np.asarray([p_an[a] for a in common], dtype=np.float64),
                np.asarray([r_an[a] for a in common], dtype=np.float64),
            )
            p_cas_gal = (p_cas - mc_g) @ rot_g + tc_g
            loc_rmsd = float(np.sqrt(np.mean(np.sum((p_cas_gal - r_cas) ** 2, axis=-1))))
            rot_rel, _, _ = structure.kabsch_align(r_cas, p_cas_gal)
            cos_t = float(np.clip((np.trace(rot_rel) - 1.0) / 2.0, -1.0, 1.0))
            loc_rot = float(math.degrees(math.acos(cos_t)))
        else:
            loc_rmsd = 99.9
            loc_rot = 180.0
        loc_rmsds.append(loc_rmsd)
        loc_rots.append(loc_rot)

        rot_h, mc_h, tc_h = structure.kabsch_align(p_cas, r_cas)
        c_last = np.asarray(p_ch.ca_coords()[-1], dtype=np.float64)
        p_end_aligned = (c_last - mc_h) @ rot_h + tc_h
        v = p_end_aligned - o_heads
        z_val = float(np.dot(v, u_hat))
        r_val = float(np.linalg.norm(v - z_val * u_hat))
        ha_cterm[cid] = {"r_A": round(r_val, 2), "z_A": round(z_val, 2)}

    loc_rmsd_mean = round(float(np.mean(loc_rmsds)), 3)
    loc_rmsd_max = round(float(max(loc_rmsds)), 3)
    loc_rot_max = round(float(max(loc_rots)), 2)
    ha_r_mean = round(float(np.mean([ha_cterm[c]["r_A"] for c in binder_chains])), 2)
    ha_z_mean = round(float(np.mean([ha_cterm[c]["z_A"] for c in binder_chains])), 2)
    in_zone = all(
        (LANDING_ZONE_R_RANGE_A[0] <= ha_cterm[c]["r_A"] <= LANDING_ZONE_R_RANGE_A[1])
        and (LANDING_ZONE_Z_RANGE_A[0] <= ha_cterm[c]["z_A"] <= LANDING_ZONE_Z_RANGE_A[1])
        for c in binder_chains
    )
    pose_ok = bool(loc_rmsd_mean <= float(local_rmsd_max_A) and loc_rot_max <= float(local_rot_max_deg))
    return {
        "local_gal_head_rmsd_mean_A": loc_rmsd_mean,
        "local_gal_head_rmsd_max_A": loc_rmsd_max,
        "local_gal_head_rot_max_deg": loc_rot_max,
        "local_gal_pose_ok": pose_ok,
        "head_aligned_cterm": ha_cterm,
        "head_aligned_cterm_r_mean_A": ha_r_mean,
        "head_aligned_cterm_z_mean_A": ha_z_mean,
        "head_aligned_in_landing_zone": in_zone,
    }


def score_single_stage1b_job(
    *,
    cand_id: str,
    seed: int,
    job_name: str,
    shard_id: str,
    pred_dir: Path,
    af3_json: Path,
    ref_cif: Path,
    ref_geom: Mapping[str, Any],
    full_bare_map: structure.FullBareStericMap | None,
    max_bond_len_A: float = 2.2,
    relax: bool = True,
    relaxer: rbs.PreScoreRelaxer | None = None,
    head_pose_rmsd_max_A: float = 2.0,
    head_pose_max_rot_deg: float = 15.0,
) -> dict[str, Any]:
    """Score one `(cand_id, seed)` Stage 1B Holo 3x free-head AF3 prediction directory."""
    pooled = w16b.select_top_intact_across_seeds(
        [(int(seed), Path(pred_dir), Path(af3_json))],
        max_bond_len_A=float(max_bond_len_A),
    )
    best = pooled["best"]
    if best is None:
        return {
            "cand_id": cand_id,
            "seed": int(seed),
            "job_name": job_name,
            "shard_id": shard_id,
            "strategy": "",
            "stage1b_pass": False,
            "intact": False,
            "n_intact": 0,
            "n_samples_inspected": int(pooled["n_inspected"]),
            "best_sample": "",
            "ranking_score": "",
            "reject_reasons": "BROKEN_GLYCAN_BONDS" if pooled["n_inspected"] > 0 else "MISSING_AF3_OUTPUTS",
            "scored_cif": "",
        }

    scored_cif = Path(best["cif"])
    if relax:
        rel_meta = dict(rbs.relax_cif_before_score(scored_cif, af3_json=best["af3_json"], relaxer=relaxer))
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
        max_bond_len_A=float(max_bond_len_A),
    )

    strategy, head_spans = _resolve_head_spans_for_cif(scored_cif)
    pose_ev = opta_sc.compute_head_pose_drift(
        scored_cif,
        Path(ref_cif),
        binder_chains=BINDER_CHAINS,
        head_res_ranges_1based=head_spans,
        max_rmsd_A=float(head_pose_rmsd_max_A),
        max_rot_deg=float(head_pose_max_rot_deg),
    )
    local_ev = compute_local_gal_head_pose_and_aligned_cterm(
        scored_cif,
        Path(ref_cif),
        ref_geom=ref_geom,
        head_res_ranges_1based=head_spans,
        binder_chains=BINDER_CHAINS,
        local_rot_max_deg=float(head_pose_max_rot_deg),
    )
    cterm_ev = compute_holo3x_cterm_cylindrical_coords(
        scored_cif,
        Path(ref_cif),
        ref_geom=ref_geom,
        binder_chains=BINDER_CHAINS,
    )

    cx_scored = structure.load_structure(
        scored_cif, target_chain="A", binder_chain="B", glycan_chain_ids=GLYCAN_CHAINS_A3G3F
    )
    present_gly = [c for c in GLYCAN_CHAINS_A3G3F if c in cx_scored.all_chains]
    sushi4_clash_22A = _count_chain_group_clashes(cx_scored, BINDER_CHAINS, ("A",), cutoff_A=2.2)
    glycan_clash_22A = _count_chain_group_clashes(cx_scored, BINDER_CHAINS, present_gly, cutoff_A=2.2)
    inter_binder_clash_22A = _count_intra_group_interchain_clashes(cx_scored, BINDER_CHAINS, cutoff_A=2.2)
    severe_clashes_18A = opta_sc.compute_interchain_severe_clashes(
        scored_cif, binder_chains=BINDER_CHAINS, cutoff_A=1.8
    )

    n_gal = int(sc.get("n_gals_engaged_c45", 0))
    ch_pi = int(sc.get("ch_pi_trp_tyr_gal", 0))
    o4_ok = bool(sc.get("o4_hbond_ok", False))
    core_fuc = int(sc.get("core_fuc_c45", 0))
    core_cf = int(sc.get("core_cf_c45", 0))
    fb_clash_3A = int(sc.get("full_bare_clash_3A", 0))
    head_rot = bool(pose_ev["head_rotated"])
    local_pose_ok = bool(local_ev["local_gal_pose_ok"])

    reasons: list[str] = []
    if not bool(sc.get("intact", False)):
        reasons.append("broken_glycan_bonds")
    if n_gal < 3:
        reasons.append(f"n_gal_engaged={n_gal}<3")
    if ch_pi < 3:
        reasons.append(f"ch_pi_trp_tyr_gal={ch_pi}<3")
    if not o4_ok:
        reasons.append("o4_hbond_ok=False")
    if core_fuc > 0:
        reasons.append(f"core_fuc_c45={core_fuc}>0")
    if core_cf > int(w16.WAVE16_COMPLEX_GATES["core_cf_c45_max"]):
        reasons.append(f"core_cf_c45={core_cf}>{int(w16.WAVE16_COMPLEX_GATES['core_cf_c45_max'])}")
    if sushi4_clash_22A > 0:
        reasons.append(f"sushi4_clash_22A={sushi4_clash_22A}>0")
    if glycan_clash_22A > 0:
        reasons.append(f"glycan_clash_22A={glycan_clash_22A}>0")
    if severe_clashes_18A > 0:
        reasons.append(f"severe_clashes_18A={severe_clashes_18A}>0")
    if fb_clash_3A > 0:
        reasons.append(f"full_bare_clash_3A={fb_clash_3A}>0")
    if not local_pose_ok:
        reasons.append(
            f"LOCAL_GAL_POSE_DRIFT(rmsd={local_ev['local_gal_head_rmsd_mean_A']:.2f}A,rot={local_ev['local_gal_head_rot_max_deg']:.1f}deg)"
        )

    pg = sc.get("per_gal_iptm") or {}
    per_rmsd = pose_ev.get("per_head_rmsd_A") or {}
    per_rot = pose_ev.get("per_head_rot_deg") or {}
    pc = cterm_ev["per_chain"]
    ha = local_ev["head_aligned_cterm"]

    return {
        "cand_id": cand_id,
        "seed": int(seed),
        "job_name": job_name,
        "shard_id": shard_id,
        "strategy": strategy,
        "stage1b_pass": len(reasons) == 0,
        "intact": bool(sc.get("intact", False)),
        "n_intact": int(pooled["n_intact"]),
        "n_samples_inspected": int(pooled["n_inspected"]),
        "best_sample": str(best["sample_name"]),
        "ranking_score": round(float(best["ranking_score"]), 4),
        "n_gal_engaged": n_gal,
        "ch_pi_trp_tyr_gal": ch_pi,
        "o4_hbond_ok": o4_ok,
        "gal_iptm_mean": sc.get("gal_iptm_mean", ""),
        "per_gal_iptm_L": pg.get("L", ""),
        "per_gal_iptm_M": pg.get("M", ""),
        "per_gal_iptm_N": pg.get("N", ""),
        "min_gal_o34_dist_A": sc.get("min_gal_o34_dist_A", ""),
        "local_gal_head_rmsd_mean_A": local_ev["local_gal_head_rmsd_mean_A"],
        "local_gal_head_rmsd_max_A": local_ev["local_gal_head_rmsd_max_A"],
        "local_gal_head_rot_max_deg": local_ev["local_gal_head_rot_max_deg"],
        "local_gal_pose_ok": local_pose_ok,
        "head_aligned_cterm_r_mean_A": local_ev["head_aligned_cterm_r_mean_A"],
        "head_aligned_cterm_z_mean_A": local_ev["head_aligned_cterm_z_mean_A"],
        "head_aligned_cterm_r_B_A": ha["B"]["r_A"],
        "head_aligned_cterm_z_B_A": ha["B"]["z_A"],
        "head_aligned_cterm_r_C_A": ha["C"]["r_A"],
        "head_aligned_cterm_z_C_A": ha["C"]["z_A"],
        "head_aligned_cterm_r_D_A": ha["D"]["r_A"],
        "head_aligned_cterm_z_D_A": ha["D"]["z_A"],
        "head_aligned_in_landing_zone": local_ev["head_aligned_in_landing_zone"],
        "head_pose_rmsd_A": pose_ev["head_pose_rmsd_A"],
        "head_pose_max_rot_deg": pose_ev["head_pose_max_rot_deg"],
        "head_rotated": head_rot,
        "per_head_rmsd_B_A": per_rmsd.get("B", ""),
        "per_head_rmsd_C_A": per_rmsd.get("C", ""),
        "per_head_rmsd_D_A": per_rmsd.get("D", ""),
        "per_head_rot_B_deg": per_rot.get("B", ""),
        "per_head_rot_C_deg": per_rot.get("C", ""),
        "per_head_rot_D_deg": per_rot.get("D", ""),
        "cterm_r_B_A": pc["B"]["r_A"],
        "cterm_z_B_A": pc["B"]["z_A"],
        "cterm_r_C_A": pc["C"]["r_A"],
        "cterm_z_C_A": pc["C"]["z_A"],
        "cterm_r_D_A": pc["D"]["r_A"],
        "cterm_z_D_A": pc["D"]["z_A"],
        "cterm_r_min_A": cterm_ev["cterm_r_min_A"],
        "cterm_r_mean_A": cterm_ev["cterm_r_mean_A"],
        "cterm_r_max_A": cterm_ev["cterm_r_max_A"],
        "cterm_z_min_A": cterm_ev["cterm_z_min_A"],
        "cterm_z_mean_A": cterm_ev["cterm_z_mean_A"],
        "cterm_z_max_A": cterm_ev["cterm_z_max_A"],
        "cterm_pair_dist_min_A": cterm_ev["cterm_pair_dist_min_A"],
        "cterm_pair_dist_mean_A": cterm_ev["cterm_pair_dist_mean_A"],
        "cterm_pair_dist_max_A": cterm_ev["cterm_pair_dist_max_A"],
        "cterm_in_landing_zone": cterm_ev["cterm_in_landing_zone"],
        "core_fuc_c45": core_fuc,
        "core_cf_c45": core_cf,
        "sushi4_clash_22A": sushi4_clash_22A,
        "glycan_clash_22A": glycan_clash_22A,
        "inter_binder_clash_22A": inter_binder_clash_22A,
        "severe_clashes_18A": severe_clashes_18A,
        "full_bare_clash_3A": fb_clash_3A,
        "binder_target_iptm": sc.get("binder_target_iptm", ""),
        "sushi4_polar_bsa_A2": sc.get("sushi4_polar_bsa_A2", ""),
        "sushi4_hyd_bsa_A2": sc.get("sushi4_hyd_bsa_A2", ""),
        "reject_reasons": "; ".join(reasons),
        "scored_cif": str(scored_cif),
    }


def score_stage1b_holo_outputs(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    out_colab_dir: Path | None = None,
    shard_glob: str = "fht_stage1b_holo3x_*",
    ref_cif: Path = DEFAULT_REF_CIF,
    full_bare_cif: Path | None = None,
    summary_tsv: Path | None = None,
    max_bond_len_A: float = 2.2,
    relax: bool = True,
    relaxer: rbs.PreScoreRelaxer | None = None,
    head_pose_rmsd_max_A: float = 2.0,
    head_pose_max_rot_deg: float = 15.0,
) -> dict[str, Any]:
    """Score all completed Stage 1B Holo 3x free-head shards and summarize design-level passers."""
    out_dir = Path(out_dir)
    colab_root = Path(out_colab_dir) if out_colab_dir is not None else (out_dir / "stage1b_holo_af3_out_colab")
    tsv_path = Path(summary_tsv) if summary_tsv is not None else (out_dir / "stage1b_holo3x_summary.tsv")

    ref_geom = s1a._extract_w16b_axis_and_chain_b_ref(ref_cif)
    fb_map: structure.FullBareStericMap | None = None
    try:
        fb_cif = w14.resolve_full_bare_cif(full_bare_cif)
        fb_map = structure.load_full_bare_steric_map(fb_cif, exclude_ranges=((549, 726),))
    except FileNotFoundError:
        fb_map = None

    jobs: list[tuple[str, str, int, Path]] = []
    for shard_dir in sorted(colab_root.glob(shard_glob)):
        val_dir = shard_dir / "val_af3"
        if not val_dir.is_dir():
            continue
        for pdir in sorted(val_dir.iterdir()):
            if not pdir.is_dir():
                continue
            try:
                cid, seed = _parse_job_name(pdir.name)
            except ValueError:
                continue
            if w16b._is_af3_job_complete(pdir, num_samples=1):
                jobs.append((shard_dir.name, cid, seed, pdir))

    if not jobs:
        raise FileNotFoundError(f"No completed Stage 1B Holo 3x AF3 outputs found under {colab_root}")

    owned_relaxer = (
        rbs.PreScoreRelaxer(try_tmol_for_glycans=False, openmm_platform="auto", on_fail="skip")
        if (relax and relaxer is None)
        else None
    )
    active_relaxer = relaxer if relaxer is not None else owned_relaxer
    rows: list[dict[str, Any]] = []
    try:
        for shard_id, cid, seed, pdir in jobs:
            af3_json = _resolve_input_af3_json(out_dir, shard_id, pdir.name)
            row = score_single_stage1b_job(
                cand_id=cid,
                seed=seed,
                job_name=pdir.name,
                shard_id=shard_id,
                pred_dir=pdir,
                af3_json=af3_json,
                ref_cif=ref_cif,
                ref_geom=ref_geom,
                full_bare_map=fb_map,
                max_bond_len_A=max_bond_len_A,
                relax=relax,
                relaxer=active_relaxer,
                head_pose_rmsd_max_A=head_pose_rmsd_max_A,
                head_pose_max_rot_deg=head_pose_max_rot_deg,
            )
            rows.append(row)
    finally:
        if owned_relaxer is not None:
            owned_relaxer.close()

    rows.sort(
        key=lambda r: (
            0 if r.get("stage1b_pass") else 1,
            0 if r.get("intact") else 1,
            -int(r.get("n_gal_engaged") or 0),
            float(r.get("local_gal_head_rmsd_mean_A") if r.get("local_gal_head_rmsd_mean_A") not in ("", None) else 99.9),
            -float(r.get("gal_iptm_mean") if r.get("gal_iptm_mean") != "" else 0.0),
            str(r["cand_id"]),
            int(r["seed"]),
        )
    )
    for idx, r in enumerate(rows, start=1):
        r["rank"] = idx

    _write_tsv(tsv_path, rows, STAGE1B_SUMMARY_FIELDS)

    by_cand: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_cand.setdefault(str(r["cand_id"]), []).append(r)

    passing_cands: list[str] = []
    any_seed_passing_cands: list[str] = []
    mixed_seed_cands: list[str] = []
    failing_cands: list[str] = []
    for cid in sorted(by_cand):
        c_rows = by_cand[cid]
        n_ok = sum(1 for r in c_rows if bool(r.get("stage1b_pass", False)))
        if n_ok == len(c_rows):
            passing_cands.append(cid)
        elif n_ok > 0:
            mixed_seed_cands.append(cid)
        else:
            failing_cands.append(cid)
        if n_ok > 0:
            any_seed_passing_cands.append(cid)

    payload = {
        "scored_utc": _utc_now(),
        "out_dir": str(out_dir),
        "ref_cif": str(ref_cif),
        "summary_tsv": str(tsv_path),
        "n_job_rows": len(rows),
        "n_unique_designs": len(by_cand),
        "n_job_rows_pass": sum(1 for r in rows if r.get("stage1b_pass")),
        "n_designs_all_completed_seeds_pass": len(passing_cands),
        "n_designs_any_seed_pass": len(any_seed_passing_cands),
        "passing_cand_ids": passing_cands,
        "any_seed_passing_cand_ids": any_seed_passing_cands,
        "mixed_seed_cand_ids": mixed_seed_cands,
        "failing_cand_ids": failing_cands,
        "rows": rows,
    }
    _write_json(tsv_path.with_suffix(".json"), payload)
    return payload


def _materialize_missing_stage2_jsons(
    cand_ids: Sequence[str],
    *,
    out_dir: Path,
    ref_af3_json: Path = DEFAULT_REF_AF3_JSON,
    holo_seeds: Sequence[int] = (101, 202),
) -> list[str]:
    """Ensure Stage 2 (`+ CC-Tri`) Holo + Apo 3x JSONs exist in `af3_ready/stage2_with_cctri/` for `cand_ids`."""
    s2_holo_dir = out_dir / "af3_ready" / "stage2_with_cctri" / "holo_n624_a3g3f"
    s2_apo_dir = out_dir / "af3_ready" / "stage2_with_cctri" / "apo_3x"
    s2_holo_dir.mkdir(parents=True, exist_ok=True)
    s2_apo_dir.mkdir(parents=True, exist_ok=True)

    missing = [
        cid
        for cid in cand_ids
        if not list(s2_holo_dir.glob(f"{cid}_with_cctri_pos_n624_a3g3f_s*.json"))
        or not list(s2_apo_dir.glob(f"{cid}_with_cctri_apo_3x_s*.json"))
    ]
    if not missing:
        return []

    summary_tsv = out_dir / "summary.tsv"
    if not summary_tsv.exists():
        return []
    with summary_tsv.open(encoding="utf-8", newline="") as fh:
        by_cid = {r["cand_id"]: r for r in csv.DictReader(fh, delimiter="\t")}

    if not Path(ref_af3_json).exists():
        return []
    template_holo = json.loads(Path(ref_af3_json).read_text(encoding="utf-8"))
    target_entry = dict(template_holo["sequences"][0])
    ligand_entries = [dict(x) for x in template_holo["sequences"][4:]]
    bonded_pairs = list(template_holo["bondedAtomPairs"])

    created: list[str] = []
    for cid in missing:
        meta = by_cid.get(cid)
        if not meta:
            continue
        seq_full = str(meta["sequence"]).strip().upper()
        strat = str(meta["strategy"]).strip()
        unp_msa_full = fht._build_fixed_head_msa(full_seq=seq_full, strategy=strat)

        for s in holo_seeds:
            jname = f"{cid}_with_cctri_pos_n624_a3g3f_s{int(s)}"
            hp = s2_holo_dir / f"{jname}.json"
            if not hp.exists():
                _write_json(
                    hp,
                    {
                        "name": jname,
                        "modelSeeds": [int(s)],
                        "dialect": "alphafold3",
                        "version": 1,
                        "sequences": [
                            target_entry,
                            *[
                                {
                                    "protein": {
                                        "id": ch_id,
                                        "sequence": seq_full,
                                        "unpairedMsa": unp_msa_full,
                                        "pairedMsa": "",
                                        "templates": [],
                                    }
                                }
                                for ch_id in BINDER_CHAINS
                            ],
                            *ligand_entries,
                        ],
                        "bondedAtomPairs": bonded_pairs,
                    },
                    indent=2,
                )

        apo_name = f"{cid}_with_cctri_apo_3x_s101"
        ap = s2_apo_dir / f"{apo_name}.json"
        if not ap.exists():
            _write_json(
                ap,
                {
                    "name": apo_name,
                    "modelSeeds": [101],
                    "dialect": "alphafold3",
                    "version": 1,
                    "sequences": [
                        {
                            "protein": {
                                "id": ch_id,
                                "sequence": seq_full,
                                "unpairedMsa": unp_msa_full,
                                "pairedMsa": "",
                                "templates": [],
                            }
                        }
                        for ch_id in ("A", "B", "C")
                    ],
                },
                indent=2,
            )
        created.append(cid)
    return created


def promote_stage1b_passers_to_stage2_cctri(
    score_payload: Mapping[str, Any],
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    ref_af3_json: Path = DEFAULT_REF_AF3_JSON,
    n_holo_shards: int = 2,
    n_apo_shards: int = 1,
    priority_score: int = 320,
    gpu_waterfall: Sequence[str] = ("A100", "L4"),
    allow_mixed_seed_passers: bool = False,
    materialize_missing: bool = True,
) -> dict[str, Any]:
    """Promote Stage 1B Holo 3x passers into Stage 2 (`+ CC-Tri`: Holo N624 A3G3F + Apo 3x) Colab queue."""
    import colab_pool_manager as cpm  # noqa: E402

    out_dir = Path(out_dir)
    q_dir = Path(queue_dir)
    key = "any_seed_passing_cand_ids" if allow_mixed_seed_passers else "passing_cand_ids"
    passing_cids = [str(x) for x in (score_payload.get(key) or [])]
    if not passing_cids:
        return {"status": "NO_STAGE1B_PASSERS", "n_enqueued_holo": 0, "n_enqueued_apo": 0, "shards": []}

    materialized: list[str] = []
    if materialize_missing:
        materialized = _materialize_missing_stage2_jsons(
            passing_cids, out_dir=out_dir, ref_af3_json=ref_af3_json
        )

    s2_holo_dir = out_dir / "af3_ready" / "stage2_with_cctri" / "holo_n624_a3g3f"
    s2_apo_dir = out_dir / "af3_ready" / "stage2_with_cctri" / "apo_3x"

    ledger_path = out_dir / "stage2_cctri_enqueued_ledger.json"
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        already = set(ledger.get("enqueued_names") or [])
        wave_num = int(ledger.get("wave_num") or 0) + 1
    else:
        already = set()
        wave_num = 1

    holo_jsons: list[Path] = []
    apo_jsons: list[Path] = []
    missing_cands: list[str] = []
    for cid in passing_cids:
        h_found = sorted(s2_holo_dir.glob(f"{cid}_with_cctri_pos_n624_a3g3f_s*.json"))
        a_found = sorted(s2_apo_dir.glob(f"{cid}_with_cctri_apo_3x_s*.json"))
        if not h_found and not a_found:
            missing_cands.append(cid)
            continue
        holo_jsons.extend(p for p in h_found if p.name not in already)
        apo_jsons.extend(p for p in a_found if p.name not in already)

    if not holo_jsons and not apo_jsons:
        return {
            "status": "NO_NEW_STAGE2_JSONS",
            "wave_num": wave_num - 1,
            "n_enqueued_holo": 0,
            "n_enqueued_apo": 0,
            "missing_cands": missing_cands,
            "shards": [],
        }

    shards_root = out_dir / "stage2_cctri_shards"
    out_colab_root = out_dir / "stage2_cctri_af3_out_colab"
    specs_dir = out_dir / "stage2_cctri_queue_specs"
    for d in (shards_root, out_colab_root, specs_dir):
        d.mkdir(parents=True, exist_ok=True)

    shards_meta: list[dict[str, Any]] = []

    def _enqueue_group(jsons: list[Path], *, kind: str, prefix: str, n_sh: int, label: str) -> None:
        if not jsons:
            return
        eff_sh = max(1, min(int(n_sh), len(jsons)))
        buckets_list: list[list[Path]] = [[] for _ in range(eff_sh)]
        for i, jp in enumerate(jsons):
            buckets_list[i % eff_sh].append(jp)
        for idx, chunk in enumerate(buckets_list, start=1):
            if not chunk:
                continue
            job_id = f"{prefix}_w{wave_num}_s{idx:02d}"
            shard_in = shards_root / job_id
            shard_in.mkdir(parents=True, exist_ok=True)
            for old in shard_in.glob("*.json"):
                old.unlink()
            for src in chunk:
                shutil.copy2(src, shard_in / src.name)
            shard_out = out_colab_root / job_id
            spec = cpm.build_job_spec(
                job_id=job_id,
                job_type="af3_validate",
                priority=int(priority_score),
                gpu_waterfall=list(gpu_waterfall),
                input_dir=shard_in,
                output_dir=shard_out,
            )
            spec["human_label"] = label
            _write_json(specs_dir / f"{job_id}.json", spec)
            pending_path = cpm.enqueue_job(q_dir, spec, overwrite=True)
            shards_meta.append(
                {
                    "job_id": job_id,
                    "kind": kind,
                    "n_inputs": spec["n_inputs"],
                    "max_tokens": spec["max_tokens"],
                    "buckets": spec["buckets"],
                    "priority": spec["priority"],
                    "priority_score": spec["priority_score"],
                    "gpu_waterfall": spec["gpu_waterfall"],
                    "inputs": [p.name for p in chunk],
                    "pending_json": str(pending_path),
                    "output_dir": str(shard_out),
                }
            )

    _enqueue_group(
        holo_jsons,
        kind="stage2_holo_n624_a3g3f",
        prefix="fht_stage2_holo",
        n_sh=n_holo_shards,
        label="Fixed-Head Stage 2 Full Trimer (+ CC-Tri) Holo Sushi4+A3G3F (Stage 1B Passers)",
    )
    _enqueue_group(
        apo_jsons,
        kind="stage2_apo_3x",
        prefix="fht_stage2_apo3x",
        n_sh=n_apo_shards,
        label="Fixed-Head Stage 2 Full Trimer (+ CC-Tri) Apo 3x (Stage 1B Passers)",
    )

    already.update(p.name for p in holo_jsons)
    already.update(p.name for p in apo_jsons)
    _write_json(ledger_path, {"wave_num": wave_num, "enqueued_names": sorted(already), "updated_utc": _utc_now()})
    manifest = {
        "status": "STAGE2_CCTRI_ENQUEUED",
        "enqueued_utc": _utc_now(),
        "wave_num": wave_num,
        "promoted_cand_ids": passing_cids,
        "materialized_missing_stage2": materialized,
        "n_enqueued_holo": len(holo_jsons),
        "n_enqueued_apo": len(apo_jsons),
        "n_total_enqueued": len(already),
        "missing_cands": missing_cands,
        "n_shards": len(shards_meta),
        "shards": shards_meta,
    }
    _write_json(out_dir / "stage2_cctri_enqueue_manifest.json", manifest)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score Stage 1B Holo 3x AF3 outputs & promote passers to Stage 2.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--out-colab-dir", type=Path, default=None)
    ap.add_argument("--shard-glob", type=str, default="fht_stage1b_holo3x_*")
    ap.add_argument("--ref-cif", type=Path, default=DEFAULT_REF_CIF)
    ap.add_argument("--ref-af3-json", type=Path, default=DEFAULT_REF_AF3_JSON)
    ap.add_argument("--full-bare-cif", type=Path, default=None)
    ap.add_argument("--summary-tsv", type=Path, default=None)
    ap.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    ap.add_argument("--max-bond-len-A", type=float, default=2.2)
    ap.add_argument("--head-pose-rmsd-max-A", type=float, default=2.0)
    ap.add_argument("--head-pose-max-rot-deg", type=float, default=15.0)
    ap.add_argument("--relax", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--promote-stage2", action="store_true")
    ap.add_argument("--n-holo-shards", type=int, default=2)
    ap.add_argument("--n-apo-shards", type=int, default=1)
    ap.add_argument("--allow-mixed-seed-passers", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    score_res = score_stage1b_holo_outputs(
        out_dir=args.out_dir,
        out_colab_dir=args.out_colab_dir,
        shard_glob=args.shard_glob,
        ref_cif=args.ref_cif,
        full_bare_cif=args.full_bare_cif,
        summary_tsv=args.summary_tsv,
        max_bond_len_A=args.max_bond_len_A,
        relax=args.relax,
        head_pose_rmsd_max_A=args.head_pose_rmsd_max_A,
        head_pose_max_rot_deg=args.head_pose_max_rot_deg,
    )
    out: dict[str, Any] = {"score": {k: v for k, v in score_res.items() if k != "rows"}}
    if args.promote_stage2:
        promo = promote_stage1b_passers_to_stage2_cctri(
            score_res,
            out_dir=args.out_dir,
            queue_dir=args.queue_dir,
            ref_af3_json=args.ref_af3_json,
            n_holo_shards=args.n_holo_shards,
            n_apo_shards=args.n_apo_shards,
            allow_mixed_seed_passers=args.allow_mixed_seed_passers,
        )
        out["promote_stage2"] = promo
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
