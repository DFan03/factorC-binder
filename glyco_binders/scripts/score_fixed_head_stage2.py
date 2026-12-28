#!/usr/bin/env python3
"""Score Stage 2 (`+ CC-Tri`) Apo 3x and Holo N624 A3G3F AF3 outputs for `fixed_head_trimer_rfd4`.

Runs on `work` (via `ssh work`) or in unit tests with mocked fixtures:
  1. Scores all completed Apo 3x predictions under
     `stage2_cctri_af3_out_colab/fht_stage2_apo3x_*/val_af3/*_with_cctri_apo_3x_s*`
     and evaluates the Apo 3x bundle gate:
       - `stalk_com_dist_max_A <= 16.0` (3 inter-chain stalk COM distances)
       - `stalk_tip_splay_A <= 4.0`
       - `c3_perm_rmsd_A <= 2.5`
       - `stalk_mean_pae_max_A <= 5.0`
  2. Checks for any completed Holo N624+A3G3F predictions under
     `stage2_cctri_af3_out_colab/fht_stage2_holo_*/val_af3/*_with_cctri_pos_n624_a3g3f_s*`;
     if present, scores them with `score_optA_holo_a3g3f._score_seed_runs_holo(..., relax=True)`
     (incl. `HEAD_POSE_DRIFT`, `n_intact`, `3/3` Gal, `c3_perm_rmsd`, `tip_splay`, `stalk_com`, clashes).
  3. Writes combined summary to `glyco_binders/runs/fixed_head_trimer_rfd4/stage2_summary.tsv`
     (plus `stage2_apo3x_summary.tsv`, `stage2_holo_summary.tsv`, and `stage2_summary.json`).
  4. Renders PyMOL `.pse` files (for Apo 3x passing trimers and any completed Holo trimers)
     into `glyco_binders/results/stage2_af3_trimers_2026-12-01/`.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
import shutil
import subprocess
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
import run_fixed_head_trimer_design as fht  # noqa: E402
import run_mini_gal3_v2 as mg3v2  # noqa: E402
import run_wave16b_16a_homotrimer_multiseed as w16b  # noqa: E402
import score_fixed_head_stage1a_apo as s1a  # noqa: E402
import score_mini_gal3_v2_stage2 as s2  # noqa: E402
import score_optA_holo_a3g3f as opta_sc  # noqa: E402
import wave14_gal_triad_geometry as w14  # noqa: E402

DEFAULT_OUT_DIR: Path = fht.DEFAULT_OUT_DIR
DEFAULT_REF_CIF: Path = fht.DEFAULT_REF_CIF
DEFAULT_PSE_DEST_DIR: Path = REPO_ROOT / "glyco_binders" / "results" / "stage2_af3_trimers_2026-12-01"
DEFAULT_PYMOL_PYTHON: Path = Path("<DATA_ROOT>/miniforge3/envs/pymol/bin/python")

APO3X_JOB_RE = re.compile(r"^(?P<cand_id>.+)_with_cctri_apo_3x_s(?P<seed>\d+)$")
HOLO_JOB_RE = re.compile(r"^(?P<cand_id>.+)_with_cctri_pos_n624_a3g3f_s(?P<seed>\d+)$")

APO3X_GATES: dict[str, float] = {
    "stalk_com_max_A": 16.0,
    "tip_splay_max_A": 4.0,
    "c3_perm_rmsd_max_A": 2.5,
    "stalk_mean_pae_max_A": 5.0,
}

STAGE2_SUMMARY_FIELDS: tuple[str, ...] = (
    "cand_id",
    "strategy",
    "subunit_len",
    "apo3x_pass",
    "apo3x_seed",
    "apo3x_ranking_score",
    "apo3x_ptm",
    "apo3x_iptm",
    "apo3x_stalk_tip_splay_A",
    "apo3x_stalk_com_dist_mean_A",
    "apo3x_stalk_com_dist_max_A",
    "apo3x_c3_perm_rmsd_A",
    "apo3x_stalk_c3_perm_rmsd_A",
    "apo3x_stalk_ipsae_min",
    "apo3x_stalk_ipsae_pae",
    "apo3x_stalk_mean_pae_A",
    "apo3x_stalk_mean_pae_max_A",
    "apo3x_stalk_plddt_min",
    "apo3x_stalk_plddt_mean",
    "apo3x_head_plddt_min",
    "apo3x_head_plddt_mean",
    "apo3x_stalk_orientation",
    "apo3x_head_ca_rmsd_max_A",
    "apo3x_inter_clashes_18A",
    "apo3x_reject_reasons",
    "apo3x_cif",
    "holo_status",
    "holo_pass",
    "holo_intact",
    "holo_n_intact",
    "holo_n_samples",
    "holo_best_seed",
    "holo_best_sample",
    "holo_n_gals_engaged",
    "holo_ch_pi_trp_tyr_gal",
    "holo_o4_hbond_ok",
    "holo_gal_iptm_mean",
    "holo_head_pose_rmsd_A",
    "holo_head_pose_max_rot_deg",
    "holo_head_rotated",
    "holo_tip_splay_A",
    "holo_stalk_com_dist_mean_A",
    "holo_stalk_com_dist_max_A",
    "holo_c3_perm_rmsd_A",
    "holo_stalk_ipsae_min",
    "holo_stalk_ipsae_pae",
    "holo_stalk_mean_pae_max_A",
    "holo_stalk_plddt_min",
    "holo_sushi4_polar_bsa_A2",
    "holo_sushi4_hyd_bsa_A2",
    "holo_core_fuc_c45",
    "holo_full_bare_clash_3A",
    "holo_severe_clashes_18A",
    "holo_reject_reasons",
    "holo_cif",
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


def _load_cand_meta(out_dir: Path) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    summary_tsv = out_dir / "summary.tsv"
    if summary_tsv.is_file():
        with summary_tsv.open(encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                cid = str(r.get("cand_id") or "").strip()
                if cid:
                    meta[cid] = dict(r)
    return meta


def _resolve_spans_from_seq(seq: str, strategy: str = "") -> dict[str, Any]:
    """Resolve `head_idx`, `elbow_idx`, `cc_start_idx0`, `cc_len`, and `strategy` for Stage 2 constructs."""
    s = str(seq).strip().upper()
    cc_len = 30
    cc_start = max(0, len(s) - cc_len)
    if s.startswith(fht.HEAD_104_M01_SEQ):
        head_spans = [(0, 80)]
        strat = strategy or "strategy1_104_H3_elbow"
        new_spans = [(80, cc_start)] if cc_start > 80 else []
    elif s.startswith(fht.HEAD_D29_A80_SEQ):
        s1_start = s.find(fht.HEAD_S1_G27_SEQ, len(fht.HEAD_D29_A80_SEQ))
        if s1_start < 0:
            raise ValueError(f"Could not locate S1..G27 inside CP sequence len={len(s)}")
        s1_end = s1_start + len(fht.HEAD_S1_G27_SEQ)
        head_spans = [(0, 52), (s1_start, s1_end)]
        strat = strategy or "strategy2_CP_104_S3S4"
        new_spans = []
        if s1_start > 52:
            new_spans.append((52, s1_start))
        if cc_start > s1_end:
            new_spans.append((s1_end, cc_start))
    else:
        raise ValueError(f"Unrecognized fixed-head sequence layout len={len(s)}")

    head_idx: list[int] = []
    for lo, hi in head_spans:
        head_idx.extend(range(lo, hi))
    return {
        "strategy": strat,
        "subunit_len": len(s),
        "head_spans_0based": head_spans,
        "new_spans_0based": new_spans,
        "head_idx": head_idx,
        "cc_start_idx0": cc_start,
        "cc_len": cc_len,
        "cc_idx": list(range(cc_start, cc_start + cc_len)),
    }


def _extract_chain_ca_plddts_from_conf(
    raw_cif_path: Path,
    cid: str,
    idx_range: Sequence[int],
    conf: Mapping[str, Any] | None,
) -> float:
    """Compute mean CA pLDDT (0..100) for `idx_range` on chain `cid` using raw AF3 CIF atom layout."""
    if conf is None or not idx_range:
        return 0.0
    cx_raw = structure.load_structure(raw_cif_path, target_chain="A", binder_chain=cid, glycan_chain_ids=None)
    return mg3v2._extract_cc_ca_plddt(cx_raw, cid, idx_range, conf)


def compute_stalk_com_dists(
    chains: Sequence[structure.ChainAtoms],
    cc_start_idx0: int,
    cc_len: int,
) -> dict[str, float]:
    """Compute pairwise inter-chain stalk CA COM distances across 3 chains."""
    cc_end = min(chains[0].n_res, int(cc_start_idx0) + int(cc_len))
    coms = [ch.ca_coords()[int(cc_start_idx0) : cc_end].mean(axis=0) for ch in chains]
    dists = [float(np.linalg.norm(coms[i] - coms[j])) for i, j in ((0, 1), (1, 2), (0, 2))]
    return {
        "stalk_com_dist_mean_A": round(float(np.mean(dists)), 3),
        "stalk_com_dist_max_A": round(float(np.max(dists)), 3),
        "stalk_com_dist_min_A": round(float(np.min(dists)), 3),
    }


def _compute_stalk_pae_and_ipsae(
    *,
    cx: structure.ComplexCoords,
    conf: Mapping[str, Any],
    binder_chains: Sequence[str],
    cc_start_idx0: int,
    cc_len: int,
) -> dict[str, float]:
    pae_mat = np.asarray(conf["pae"], dtype=np.float64)
    tok_cids = list(conf.get("token_chain_ids") or [])
    cc_end = int(cc_start_idx0) + int(cc_len)
    chain_tok_cc: dict[str, list[int]] = {}
    if tok_cids and len(tok_cids) == pae_mat.shape[0]:
        for cid in binder_chains:
            all_c = [k for k, tc in enumerate(tok_cids) if str(tc) == cid]
            chain_tok_cc[cid] = all_c[int(cc_start_idx0) : cc_end]

    if not all(len(chain_tok_cc.get(cid, [])) == int(cc_len) for cid in binder_chains):
        return {
            "stalk_ipsae_min": 0.0,
            "stalk_ipsae_pae": 0.0,
            "stalk_mean_pae_A": 99.9,
            "stalk_mean_pae_max_A": 99.9,
        }

    ca_by_cid = {cid: cx.all_chains[cid].ca_coords()[int(cc_start_idx0) : cc_end] for cid in binder_chains}
    pair_ipsaes_dist: list[float] = []
    pair_ipsaes_pae: list[float] = []
    dir_mean_paes: list[float] = []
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

    return {
        "stalk_ipsae_min": round(float(min(pair_ipsaes_dist)), 4),
        "stalk_ipsae_pae": round(float(min(pair_ipsaes_pae)), 4),
        "stalk_mean_pae_A": round(float(np.mean(dir_mean_paes)), 3),
        "stalk_mean_pae_max_A": round(float(max(dir_mean_paes)), 3),
    }


def score_single_apo3x_job(
    *,
    cand_id: str,
    seed: int,
    shard_id: str,
    pred_dir: Path,
    ref_b_head_ca: np.ndarray | None = None,
    cand_meta: Mapping[str, Any] | None = None,
    gates: Mapping[str, float] = APO3X_GATES,
) -> dict[str, Any]:
    """Score one completed Stage 2 Apo 3x homotrimer AF3 prediction directory."""
    run_name = pred_dir.name
    cif_path = pred_dir / f"{run_name}_model.cif"
    summ_path = pred_dir / f"{run_name}_summary_confidences.json"
    conf_path = pred_dir / f"{run_name}_confidences.json"

    summ = json.loads(summ_path.read_text(encoding="utf-8"))
    conf = json.loads(conf_path.read_text(encoding="utf-8"))

    cx = structure.load_structure(cif_path, target_chain="A", binder_chain="B", glycan_chain_ids=None)
    chains = ("A", "B", "C")
    ch_list = [cx.all_chains[c] for c in chains]
    seq_a = str(cand_meta.get("sequence") or "").strip().upper() if cand_meta else ""
    if not seq_a:
        seq_a = opta_sc._extract_chain_seq1(ch_list[0])
    strat_hint = str(cand_meta.get("strategy") or "") if cand_meta else ""
    spans = _resolve_spans_from_seq(seq_a, strategy=strat_hint)
    cc_start = int(spans["cc_start_idx0"])
    cc_len = int(spans["cc_len"])
    cc_idx = spans["cc_idx"]
    head_idx = spans["head_idx"]

    geom = mg3v2._fit_c3_axis_and_radii(ch_list, cc_start_idx0=cc_start, cc_len=cc_len)
    tip_splay_A = round(float(geom["tip_splay_A"]), 3)
    com_stats = compute_stalk_com_dists(ch_list, cc_start_idx0=cc_start, cc_len=cc_len)
    c3_perm_rmsd_A = opta_sc.compute_c3_perm_rmsd(ch_list)
    stalk_c3_perm_rmsd_A = opta_sc.compute_c3_perm_rmsd(ch_list, res_range=(cc_start, cc_start + cc_len))
    pae_stats = _compute_stalk_pae_and_ipsae(
        cx=cx, conf=conf, binder_chains=chains, cc_start_idx0=cc_start, cc_len=cc_len
    )

    stalk_plddts = [_extract_chain_ca_plddts_from_conf(cif_path, cid, cc_idx, conf) for cid in chains]
    head_plddts = [_extract_chain_ca_plddts_from_conf(cif_path, cid, head_idx, conf) for cid in chains]
    diag_orient = s2._compute_stalk_orientation_diag(cif_path, cc_start_idx0=cc_start, cc_len=cc_len, chain_ids=chains)
    inter_clashes_18A = opta_sc.compute_interchain_severe_clashes(cif_path, binder_chains=chains, cutoff_A=1.8)

    head_ca_rmsd_max = ""
    if ref_b_head_ca is not None and spans["strategy"] == "strategy1_104_H3_elbow":
        rmsds = []
        for ch in ch_list:
            ca_h = ch.ca_coords()[:80]
            if len(ca_h) == len(ref_b_head_ca):
                rot, mc, tc = structure.kabsch_align(ca_h, ref_b_head_ca)
                aligned = (ca_h - mc) @ rot + tc
                rmsds.append(float(np.sqrt(np.mean(np.sum((aligned - ref_b_head_ca) ** 2, axis=-1)))))
        if rmsds:
            head_ca_rmsd_max = round(max(rmsds), 3)

    reasons: list[str] = []
    if com_stats["stalk_com_dist_max_A"] > float(gates["stalk_com_max_A"]):
        reasons.append(f"stalk_com_max={com_stats['stalk_com_dist_max_A']:.2f}>{gates['stalk_com_max_A']}")
    if tip_splay_A > float(gates["tip_splay_max_A"]):
        reasons.append(f"tip_splay={tip_splay_A:.2f}>{gates['tip_splay_max_A']}")
    if c3_perm_rmsd_A > float(gates["c3_perm_rmsd_max_A"]):
        reasons.append(f"c3_perm_rmsd={c3_perm_rmsd_A:.2f}>{gates['c3_perm_rmsd_max_A']}")
    if pae_stats["stalk_mean_pae_max_A"] > float(gates["stalk_mean_pae_max_A"]):
        reasons.append(f"stalk_mean_pae_max={pae_stats['stalk_mean_pae_max_A']:.2f}>{gates['stalk_mean_pae_max_A']}")

    return {
        "cand_id": cand_id,
        "strategy": spans["strategy"],
        "subunit_len": spans["subunit_len"],
        "seed": int(seed),
        "shard_id": shard_id,
        "apo3x_pass": len(reasons) == 0,
        "ranking_score": round(float(summ.get("ranking_score") or 0.0), 4),
        "ptm": round(float(summ.get("ptm") or 0.0), 4),
        "iptm": round(float(summ.get("iptm") or 0.0), 4),
        "stalk_tip_splay_A": tip_splay_A,
        "stalk_com_dist_mean_A": com_stats["stalk_com_dist_mean_A"],
        "stalk_com_dist_max_A": com_stats["stalk_com_dist_max_A"],
        "c3_perm_rmsd_A": c3_perm_rmsd_A,
        "stalk_c3_perm_rmsd_A": stalk_c3_perm_rmsd_A,
        "stalk_ipsae_min": pae_stats["stalk_ipsae_min"],
        "stalk_ipsae_pae": pae_stats["stalk_ipsae_pae"],
        "stalk_mean_pae_A": pae_stats["stalk_mean_pae_A"],
        "stalk_mean_pae_max_A": pae_stats["stalk_mean_pae_max_A"],
        "stalk_plddt_min": round(float(min(stalk_plddts)), 2),
        "stalk_plddt_mean": round(float(np.mean(stalk_plddts)), 2),
        "head_plddt_min": round(float(min(head_plddts)), 2),
        "head_plddt_mean": round(float(np.mean(head_plddts)), 2),
        "stalk_orientation": diag_orient["stalk_orientation_obs"],
        "head_ca_rmsd_max_A": head_ca_rmsd_max,
        "inter_clashes_18A": int(inter_clashes_18A),
        "reject_reasons": "; ".join(reasons),
        "cif_path": str(cif_path),
        "head_spans_0based": spans["head_spans_0based"],
        "new_spans_0based": spans["new_spans_0based"],
        "cc_span_0based": (cc_start, cc_start + cc_len),
    }


def _resolve_holo_af3_json(out_dir: Path, shard_id: str, job_name: str) -> Path:
    for p in (
        out_dir / "af3_ready" / "stage2_with_cctri" / "holo_n624_a3g3f" / f"{job_name}.json",
        out_dir / "stage2_cctri_shards" / shard_id / f"{job_name}.json",
    ):
        if p.exists():
            return p
    return out_dir / "stage2_cctri_shards" / shard_id / f"{job_name}.json"


def _render_stage2_pses(
    *,
    apo_rows: Sequence[Mapping[str, Any]],
    holo_rows_by_cid: Mapping[str, Mapping[str, Any]],
    out_dir: Path,
    pse_dest_dir: Path,
    pymol_py: Path = DEFAULT_PYMOL_PYTHON,
) -> list[str]:
    """Render PyMOL `.pse` files for Apo 3x PASSING trimers and any completed Holo trimers."""
    specs: list[dict[str, Any]] = []
    pse_work_dir = out_dir / "stage2_pse_rendered"
    pse_work_dir.mkdir(parents=True, exist_ok=True)
    pse_dest_dir.mkdir(parents=True, exist_ok=True)

    for r in apo_rows:
        if not bool(r.get("apo3x_pass")):
            continue
        cid = str(r["cand_id"])
        cc_s, cc_e = r["cc_span_0based"]
        fname = f"stage2_apo3x_{cid}.pse"
        specs.append(
            {
                "kind": "apo3x",
                "cand_id": cid,
                "cif_path": str(r["cif_path"]),
                "pse_work": str(pse_work_dir / fname),
                "pse_dest": str(pse_dest_dir / fname),
                "head_ranges_1based": [(int(a) + 1, int(b)) for a, b in r["head_spans_0based"]],
                "new_ranges_1based": [(int(a) + 1, int(b)) for a, b in r["new_spans_0based"]],
                "cc_range_1based": (int(cc_s) + 1, int(cc_e)),
            }
        )

    for cid, hr in sorted(holo_rows_by_cid.items()):
        seed_render_cifs = dict(hr.get("seed_render_cifs") or {})
        if not seed_render_cifs:
            cif_p = str(hr.get("holo_cif") or "")
            seed_val = int(hr.get("holo_best_seed") or 101)
            if cif_p:
                seed_render_cifs[seed_val] = cif_p
        for seed_val, cif_p in sorted(seed_render_cifs.items()):
            if not cif_p or not Path(cif_p).exists():
                continue
            cc_s, cc_e = hr["cc_span_0based"]
            fname = f"stage2_holo_{cid}_s{int(seed_val)}.pse"
            specs.append(
                {
                    "kind": "holo",
                    "cand_id": cid,
                    "cif_path": cif_p,
                    "pse_work": str(pse_work_dir / fname),
                    "pse_dest": str(pse_dest_dir / fname),
                    "head_ranges_1based": [(int(a) + 1, int(b)) for a, b in hr["head_spans_0based"]],
                    "new_ranges_1based": [(int(a) + 1, int(b)) for a, b in hr["new_spans_0based"]],
                    "cc_range_1based": (int(cc_s) + 1, int(cc_e)),
                }
            )

    if not specs:
        return []
    if not Path(pymol_py).exists():
        raise FileNotFoundError(f"PyMOL python not found at {pymol_py}")

    spec_path = pse_work_dir / "stage2_render_specs.json"
    _write_json(spec_path, specs)

    pymol_code = """
import json, pathlib, sys
import pymol
pymol.finish_launching(['pymol', '-cq'])
from pymol import cmd

specs = json.loads(pathlib.Path(sys.argv[1]).read_text())
for sp in specs:
    cmd.reinitialize()
    cmd.bg_color("white")
    cmd.load(sp["cif_path"], "complex")
    cmd.hide("everything", "all")

    if sp["kind"] == "apo3x":
        bchains = "chain A+B+C"
    else:
        bchains = "chain B+C+D"
        cmd.show("cartoon", "chain A")
        cmd.color("gray75", "chain A")
        cmd.set("cartoon_transparency", 0.25, "chain A")
        cmd.show("sticks", "chain E+F+G+H+I+J+K+L+M+N+O+P")
        cmd.color("paleyellow", "chain E+F+G+H+I+J+K+L+M")
        cmd.color("brightorange", "chain N+O+P")
        cmd.color("red", "chain G")

    head_sel = f"({bchains}) and (" + " or ".join(f"resi {lo}-{hi}" for lo, hi in sp["head_ranges_1based"]) + ")"
    cmd.select("fixed_heads", head_sel)
    cmd.show("cartoon", "fixed_heads")
    cmd.color("marine", "fixed_heads")

    cc_lo, cc_hi = sp["cc_range_1based"]
    cmd.select("fixed_cctri", f"({bchains}) and resi {cc_lo}-{cc_hi}")
    cmd.show("cartoon", "fixed_cctri")
    cmd.color("aquamarine", "fixed_cctri")

    if sp["new_ranges_1based"]:
        new_sel = f"({bchains}) and (" + " or ".join(f"resi {lo}-{hi}" for lo, hi in sp["new_ranges_1based"]) + ")"
        cmd.select("new_elbow", new_sel)
        cmd.show("cartoon", "new_elbow")
        cmd.show("sticks", "new_elbow and not name O")
        cmd.color("magenta", "new_elbow")

    cmd.deselect()
    cmd.orient("all")
    cmd.zoom("all", 3.0)
    cmd.save(sp["pse_work"])
    print("RENDERED_PSE", sp["pse_work"], flush=True)
"""
    script_path = pse_work_dir / "_render_stage2_pse.py"
    script_path.write_text(pymol_code.lstrip(), encoding="utf-8")
    proc = subprocess.run([str(pymol_py), str(script_path), str(spec_path)], text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"PyMOL stage2 rendering failed:\n{proc.stdout}\n{proc.stderr}")

    rendered: list[str] = []
    for sp in specs:
        shutil.copy2(sp["pse_work"], sp["pse_dest"])
        rendered.append(str(sp["pse_dest"]))
    return rendered


def score_stage2_all(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    out_colab_dir: Path | None = None,
    ref_cif: Path = DEFAULT_REF_CIF,
    full_bare_cif: Path | None = None,
    pse_dest_dir: Path = DEFAULT_PSE_DEST_DIR,
    pymol_py: Path = DEFAULT_PYMOL_PYTHON,
    relax: bool = True,
    render_pse: bool = True,
) -> dict[str, Any]:
    """Score Stage 2 Apo 3x (and any completed Holo) AF3 trimer shards and write `stage2_summary.tsv`."""
    out_dir = Path(out_dir)
    colab_root = Path(out_colab_dir) if out_colab_dir is not None else (out_dir / "stage2_cctri_af3_out_colab")
    cand_meta_by_id = _load_cand_meta(out_dir)

    ref_b_head_ca: np.ndarray | None = None
    if Path(ref_cif).exists():
        ref_b_head_ca = s1a._extract_w16b_axis_and_chain_b_ref(ref_cif)["ref_b_head_ca"]

    # 1. Score Apo 3x
    apo_rows: list[dict[str, Any]] = []
    for shard_dir in sorted(colab_root.glob("fht_stage2_apo3x_*")):
        val_dir = shard_dir / "val_af3"
        if not val_dir.is_dir():
            continue
        for pdir in sorted(val_dir.iterdir()):
            if not pdir.is_dir():
                continue
            m = APO3X_JOB_RE.match(pdir.name)
            if not m:
                continue
            if not w16b._is_af3_job_complete(pdir, num_samples=1):
                continue
            cid = str(m.group("cand_id"))
            seed = int(m.group("seed"))
            apo_rows.append(
                score_single_apo3x_job(
                    cand_id=cid,
                    seed=seed,
                    shard_id=shard_dir.name,
                    pred_dir=pdir,
                    ref_b_head_ca=ref_b_head_ca,
                    cand_meta=cand_meta_by_id.get(cid),
                )
            )

    if not apo_rows:
        raise FileNotFoundError(f"No completed Stage 2 Apo 3x outputs found under {colab_root}")

    apo_rows.sort(
        key=lambda r: (
            0 if r["apo3x_pass"] else 1,
            float(r["stalk_com_dist_max_A"]),
            float(r["stalk_tip_splay_A"]),
            float(r["c3_perm_rmsd_A"]),
            str(r["cand_id"]),
        )
    )

    # 2. Check and score any completed Holo shards
    holo_jobs_by_cid: dict[str, list[tuple[int, Path, Path]]] = {}
    for shard_dir in sorted(colab_root.glob("fht_stage2_holo_*")):
        val_dir = shard_dir / "val_af3"
        if not val_dir.is_dir():
            continue
        for pdir in sorted(val_dir.iterdir()):
            if not pdir.is_dir():
                continue
            m = HOLO_JOB_RE.match(pdir.name)
            if not m:
                continue
            if not w16b._is_af3_job_complete(pdir, num_samples=1):
                continue
            cid = str(m.group("cand_id"))
            seed = int(m.group("seed"))
            jp = _resolve_holo_af3_json(out_dir, shard_dir.name, pdir.name)
            if jp.exists():
                holo_jobs_by_cid.setdefault(cid, []).append((seed, pdir, jp))

    holo_summary_by_cid: dict[str, dict[str, Any]] = {}
    if holo_jobs_by_cid:
        fb_cif = w14.resolve_full_bare_cif(full_bare_cif)
        fb_map = structure.load_full_bare_steric_map(fb_cif, exclude_ranges=((549, 726),))
        owned_relaxer = (
            rbs.PreScoreRelaxer(try_tmol_for_glycans=False, openmm_platform="auto", on_fail="skip")
            if relax
            else None
        )
        try:
            for cid, seed_runs in sorted(holo_jobs_by_cid.items()):
                apo_r = next((x for x in apo_rows if x["cand_id"] == cid), None)
                sub_len = int(apo_r["subunit_len"]) if apo_r else 124
                cc_s, cc_e = apo_r["cc_span_0based"] if apo_r else (sub_len - 30, sub_len)
                cand_spec = {
                    "cand_id": cid,
                    "head_id": "104_m01",
                    "stalk_id": "cctri_30_rfd4",
                    "topology": "head_n_stalk_c",
                    "subunit_len": sub_len,
                    "cc_start_idx0": int(cc_s),
                    "cc_len": int(cc_e - cc_s),
                    "expected_orientation": "PARALLEL_C3",
                }
                if apo_r and apo_r.get("head_spans_0based"):
                    cand_spec["head_res_ranges_1based"] = [
                        (int(a) + 1, int(b)) for a, b in apo_r["head_spans_0based"]
                    ]
                h_row, h_det = opta_sc._score_seed_runs_holo(
                    cand=cand_spec,
                    seed_runs=sorted(seed_runs, key=lambda t: t[0]),
                    full_bare_map=fb_map,
                    relax=relax,
                    relaxer=owned_relaxer,
                    head_pose_ref_cif=ref_cif if Path(ref_cif).exists() else None,
                )
                scored_cif = str(h_det.get("scored_cif") or "")
                seed_render_cifs: dict[int, str] = {}
                for s_val, pdir, _jp in sorted(seed_runs, key=lambda t: t[0]):
                    if scored_cif and int(h_row.get("best_seed") or -1) == int(s_val):
                        seed_render_cifs[int(s_val)] = scored_cif
                    else:
                        fallback_cif = pdir / f"{pdir.name}_model.cif"
                        if fallback_cif.is_file():
                            seed_render_cifs[int(s_val)] = str(fallback_cif)
                com_h = {"stalk_com_dist_mean_A": "", "stalk_com_dist_max_A": ""}
                if scored_cif and Path(scored_cif).exists():
                    cx_h = structure.load_structure(
                        Path(scored_cif), target_chain="A", binder_chain="B", glycan_chain_ids=None
                    )
                    com_h = compute_stalk_com_dists(
                        [cx_h.all_chains[c] for c in ("B", "C", "D")],
                        cc_start_idx0=int(cc_s),
                        cc_len=int(cc_e - cc_s),
                    )
                holo_summary_by_cid[cid] = {
                    "holo_status": f"SCORED({len(seed_runs)}seeds)",
                    "holo_pass": h_row.get("optA_holo_pass"),
                    "holo_intact": h_row.get("intact"),
                    "holo_n_intact": h_row.get("n_intact_samples"),
                    "holo_n_samples": h_row.get("n_samples_inspected"),
                    "holo_best_seed": h_row.get("best_seed"),
                    "holo_best_sample": h_row.get("best_sample"),
                    "holo_n_gals_engaged": h_row.get("n_gals_engaged"),
                    "holo_ch_pi_trp_tyr_gal": h_row.get("ch_pi_trp_tyr_gal"),
                    "holo_o4_hbond_ok": h_row.get("o4_hbond_ok"),
                    "holo_gal_iptm_mean": h_row.get("gal_iptm_mean"),
                    "holo_head_pose_rmsd_A": h_row.get("head_pose_rmsd_A"),
                    "holo_head_pose_max_rot_deg": h_row.get("head_pose_max_rot_deg"),
                    "holo_head_rotated": h_row.get("head_rotated"),
                    "holo_tip_splay_A": h_row.get("tip_splay_A"),
                    "holo_stalk_com_dist_mean_A": com_h["stalk_com_dist_mean_A"],
                    "holo_stalk_com_dist_max_A": com_h["stalk_com_dist_max_A"],
                    "holo_c3_perm_rmsd_A": h_row.get("c3_perm_rmsd_A"),
                    "holo_stalk_ipsae_min": h_row.get("stalk_ipsae_min"),
                    "holo_stalk_ipsae_pae": h_row.get("stalk_ipsae_pae_only_min"),
                    "holo_stalk_mean_pae_max_A": h_row.get("stalk_mean_pae_max_A"),
                    "holo_stalk_plddt_min": h_row.get("stalk_plddt_min"),
                    "holo_sushi4_polar_bsa_A2": h_row.get("sushi4_polar_bsa_A2"),
                    "holo_sushi4_hyd_bsa_A2": h_row.get("sushi4_hyd_bsa_A2"),
                    "holo_core_fuc_c45": h_row.get("core_fuc_c45"),
                    "holo_full_bare_clash_3A": h_row.get("full_bare_clash_3A"),
                    "holo_severe_clashes_18A": h_row.get("severe_clashes_18A"),
                    "holo_reject_reasons": h_row.get("reject_reasons"),
                    "holo_cif": scored_cif,
                    "seed_render_cifs": seed_render_cifs,
                    "head_spans_0based": apo_r["head_spans_0based"] if apo_r else [(0, 80)],
                    "new_spans_0based": apo_r["new_spans_0based"] if apo_r else [(80, sub_len - 30)],
                    "cc_span_0based": (int(cc_s), int(cc_e)),
                }
        finally:
            if owned_relaxer is not None:
                owned_relaxer.close()

    # 3. Render PyMOL .pse files
    rendered_pses: list[str] = []
    if render_pse:
        rendered_pses = _render_stage2_pses(
            apo_rows=apo_rows,
            holo_rows_by_cid=holo_summary_by_cid,
            out_dir=out_dir,
            pse_dest_dir=pse_dest_dir,
            pymol_py=pymol_py,
        )

    # 4. Build merged stage2_summary.tsv rows
    merged_rows: list[dict[str, Any]] = []
    for ar in apo_rows:
        cid = str(ar["cand_id"])
        hr = holo_summary_by_cid.get(cid)
        row = {
            "cand_id": cid,
            "strategy": ar["strategy"],
            "subunit_len": ar["subunit_len"],
            "apo3x_pass": ar["apo3x_pass"],
            "apo3x_seed": ar["seed"],
            "apo3x_ranking_score": ar["ranking_score"],
            "apo3x_ptm": ar["ptm"],
            "apo3x_iptm": ar["iptm"],
            "apo3x_stalk_tip_splay_A": ar["stalk_tip_splay_A"],
            "apo3x_stalk_com_dist_mean_A": ar["stalk_com_dist_mean_A"],
            "apo3x_stalk_com_dist_max_A": ar["stalk_com_dist_max_A"],
            "apo3x_c3_perm_rmsd_A": ar["c3_perm_rmsd_A"],
            "apo3x_stalk_c3_perm_rmsd_A": ar["stalk_c3_perm_rmsd_A"],
            "apo3x_stalk_ipsae_min": ar["stalk_ipsae_min"],
            "apo3x_stalk_ipsae_pae": ar["stalk_ipsae_pae"],
            "apo3x_stalk_mean_pae_A": ar["stalk_mean_pae_A"],
            "apo3x_stalk_mean_pae_max_A": ar["stalk_mean_pae_max_A"],
            "apo3x_stalk_plddt_min": ar["stalk_plddt_min"],
            "apo3x_stalk_plddt_mean": ar["stalk_plddt_mean"],
            "apo3x_head_plddt_min": ar["head_plddt_min"],
            "apo3x_head_plddt_mean": ar["head_plddt_mean"],
            "apo3x_stalk_orientation": ar["stalk_orientation"],
            "apo3x_head_ca_rmsd_max_A": ar["head_ca_rmsd_max_A"],
            "apo3x_inter_clashes_18A": ar["inter_clashes_18A"],
            "apo3x_reject_reasons": ar["reject_reasons"],
            "apo3x_cif": ar["cif_path"],
            "holo_status": "PENDING_OR_RUNNING" if hr is None else hr["holo_status"],
        }
        if hr is not None:
            row.update({k: v for k, v in hr.items() if k in STAGE2_SUMMARY_FIELDS})
        merged_rows.append(row)

    summary_tsv = out_dir / "stage2_summary.tsv"
    summary_json = out_dir / "stage2_summary.json"
    _write_tsv(summary_tsv, merged_rows, STAGE2_SUMMARY_FIELDS)
    payload = {
        "scored_utc": _utc_now(),
        "out_dir": str(out_dir),
        "n_apo3x_scored": len(apo_rows),
        "n_apo3x_pass": sum(1 for r in apo_rows if r["apo3x_pass"]),
        "apo3x_passing_cand_ids": [r["cand_id"] for r in apo_rows if r["apo3x_pass"]],
        "n_holo_scored": len(holo_summary_by_cid),
        "n_holo_pass": sum(1 for r in holo_summary_by_cid.values() if r.get("holo_pass")),
        "rendered_pses": rendered_pses,
        "summary_tsv": str(summary_tsv),
        "rows": merged_rows,
    }
    _write_json(summary_json, payload)
    return payload


def run_remote_on_work(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    pse_dest_dir: Path = DEFAULT_PSE_DEST_DIR,
    relax: bool = True,
    render_pse: bool = True,
    work_host: str = "work",
    work_repo: str = "<DATA_ROOT>/protein-design",
) -> dict[str, Any]:
    """Sync Stage 2 scripts + Colab outputs to `work`, score & render on `work`, and pull back results."""
    out_dir = Path(out_dir).resolve()
    pse_dest_dir = Path(pse_dest_dir).resolve()
    rel_out = out_dir.relative_to(REPO_ROOT)
    rel_pse = pse_dest_dir.relative_to(REPO_ROOT)
    work_out = f"{work_repo}/{rel_out}"
    work_pse = f"{work_repo}/{rel_pse}"

    subprocess.run(
        [
            "rsync",
            "-a",
            str(GLYCO_SCRIPTS_DIR / "score_optA_holo_a3g3f.py"),
            str(GLYCO_SCRIPTS_DIR / "score_fixed_head_stage2.py"),
            f"{work_host}:{work_repo}/glyco_binders/scripts/",
        ],
        check=True,
    )
    subprocess.run(
        [
            "rsync",
            "-a",
            "--exclude=*.tar.gz",
            str(out_dir / "stage2_cctri_af3_out_colab"),
            str(out_dir / "stage2_cctri_shards"),
            str(out_dir / "af3_ready"),
            f"{work_host}:{work_out}/",
        ],
        check=True,
    )
    relax_flag = "--relax" if relax else "--no-relax"
    render_flag = "--render-pse" if render_pse else "--no-render-pse"
    remote_cmd = (
        f"cd {work_repo} && <DATA_ROOT>/miniforge3/envs/afhall/bin/python "
        f"glyco_binders/scripts/score_fixed_head_stage2.py "
        f"--out-dir {work_out} --pse-dest-dir {work_pse} {relax_flag} {render_flag}"
    )
    proc = subprocess.run(["ssh", work_host, remote_cmd], text=True, capture_output=True, check=True)
    pse_dest_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "rsync",
            "-a",
            f"{work_host}:{work_out}/stage2_summary.tsv",
            f"{work_host}:{work_out}/stage2_summary.json",
            f"{out_dir}/",
        ],
        check=True,
    )
    subprocess.run(
        ["rsync", "-a", f"{work_host}:{work_pse}/", f"{pse_dest_dir}/"],
        check=True,
    )
    return json.loads(proc.stdout)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score Stage 2 Apo 3x & Holo AF3 trimers for fixed_head_trimer_rfd4.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--out-colab-dir", type=Path, default=None)
    ap.add_argument("--ref-cif", type=Path, default=DEFAULT_REF_CIF)
    ap.add_argument("--full-bare-cif", type=Path, default=None)
    ap.add_argument("--pse-dest-dir", type=Path, default=DEFAULT_PSE_DEST_DIR)
    ap.add_argument("--pymol-python", type=Path, default=DEFAULT_PYMOL_PYTHON)
    ap.add_argument("--relax", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--render-pse", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--remote-work", action="store_true", help="Sync to `work`, score/render remotely, and pull back.")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.remote_work:
        res = run_remote_on_work(
            out_dir=args.out_dir,
            pse_dest_dir=args.pse_dest_dir,
            relax=args.relax,
            render_pse=args.render_pse,
        )
        print(json.dumps(res, indent=2))
        return 0

    res = score_stage2_all(
        out_dir=args.out_dir,
        out_colab_dir=args.out_colab_dir,
        ref_cif=args.ref_cif,
        full_bare_cif=args.full_bare_cif,
        pse_dest_dir=args.pse_dest_dir,
        pymol_py=args.pymol_python,
        relax=args.relax,
        render_pse=args.render_pse,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
