#!/usr/bin/env python3
"""Score Strategy 1 5-Heptad (`hbnet_cctri_5h_n18` & `cctri5h_mcmc1`) Apo 3x, Apo 2x, and Holo AF3 shards.

Runs on `work` (via `ssh work` / `--remote-work`) or in unit tests with mocked fixtures:
  1. Scores all completed Strategy 1 5-heptad `Apo 3x` predictions under
     `stage2_s1_5h_af3_out_colab/fht_s1_5h_apo3x_*/val_af3/*_apo_3x_s*` (40-aa stalk).
  2. Scores all completed `Apo 2x` homodimer predictions under
     `stage2_s1_5h_af3_out_colab/fht_s1_5h_apo2x_*/val_af3/*_apo_2x_s*` and computes
     `Δ(3× - 2×)` trimer specificity margins (`delta_ipsae_pae_3x_minus_2x`, `delta_iptm_3x_minus_2x`).
  3. Scores all completed `Holo Sushi 4 + A3G3F` predictions under
     `stage2_s1_5h_af3_out_colab/fht_s1_5h_holo_*/val_af3/*_pos_n624_a3g3f_s*`
     with `--relax` (`PreScoreRelaxer`, `W11-58` intact check, `HEAD_POSE_DRIFT`, 3/3 Gal,
     CH-pi, O4 H-bond, core-Fuc, bare clashes, and 40-aa stalk packing).
  4. Evaluates the strict Cluster S1_H3_5h MD-promotion gate (`bb06_sol02` & `bb08_sol01` only;
     `bb16_sol02` scored for completeness but `promo_eligible=False`).
  5. Writes `glyco_binders/runs/fixed_head_trimer_rfd4/stage2_s1_5h_summary.tsv` (and `.json`).
  6. Renders all `bb06_sol02` & `bb08_sol01` 5-heptad AF3 Holo `.pse`s cumulatively into
     `glyco_binders/results/stage2_5h_af3_trimers_2026-12-01/` on `<CONTROL_HOST>`.
"""
from __future__ import annotations

import argparse
import csv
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

from af3_hall import structure  # noqa: E402
import relax_before_score as rbs  # noqa: E402
import run_fixed_head_trimer_design as fht  # noqa: E402
import run_mini_gal3_v2 as mg3v2  # noqa: E402
import run_wave16b_16a_homotrimer_multiseed as w16b  # noqa: E402
import score_fixed_head_stage1a_apo as s1a  # noqa: E402
import score_fixed_head_stage2 as s2_fht  # noqa: E402
import score_mini_gal3_v2_stage2 as s2_mg3  # noqa: E402
import score_optA_holo_a3g3f as opta_sc  # noqa: E402
import wave14_gal_triad_geometry as w14  # noqa: E402

DEFAULT_OUT_DIR: Path = fht.DEFAULT_OUT_DIR
DEFAULT_REF_CIF: Path = fht.DEFAULT_REF_CIF
DEFAULT_PSE_DEST_DIR: Path = REPO_ROOT / "glyco_binders" / "results" / "stage2_5h_af3_trimers_2026-12-01"
DEFAULT_PYMOL_PYTHON: Path = Path("<DATA_ROOT>/miniforge3/envs/pymol/bin/python")

STALK_5H_LEN: int = 40
ALLOWED_PROMOTE_BASES: tuple[str, ...] = (
    "s1_elbow_10_14_bb06_sol02",
    "s1_elbow_10_14_bb08_sol01",
)

APO3X_5H_RE = re.compile(r"^(?P<cand_id>.+)_apo_3x_s(?P<seed>\d+)$")
APO2X_5H_RE = re.compile(r"^(?P<cand_id>.+)_apo_2x_s(?P<seed>\d+)$")
HOLO_5H_RE = re.compile(r"^(?P<cand_id>.+)_pos_n624_a3g3f_s(?P<seed>\d+)$")

STRICT_S1_5H_GATES: dict[str, float] = {
    "holo_n_intact_min": 3,
    "holo_n_gal_req": 3,
    "holo_core_fuc_max": 0,
    "holo_bare_clash_max": 0,
    "holo_tip_splay_max_A": 1.0,
    "holo_stalk_com_max_A": 16.0,
    "holo_c3_perm_rmsd_max_A": 2.5,
    "apo3x_stalk_mean_pae_max_A": 5.0,
    "apo3x_tip_splay_max_A": 1.0,
}

STAGE2_S1_5H_FIELDS: tuple[str, ...] = (
    "cand_id",
    "base_cand_id",
    "stalk_id",
    "stalk_short",
    "promo_eligible",
    "strict_pass",
    "strict_reject_reasons",
    "subunit_len",
    "apo3x_seed",
    "apo3x_tip_splay_A",
    "apo3x_stalk_com_dist_mean_A",
    "apo3x_stalk_com_dist_max_A",
    "apo3x_c3_perm_rmsd_A",
    "apo3x_stalk_c3_perm_rmsd_A",
    "apo3x_stalk_mean_pae_A",
    "apo3x_stalk_mean_pae_max_A",
    "apo3x_stalk_plddt_min",
    "apo3x_stalk_plddt_mean",
    "apo3x_stalk_ipsae_pae",
    "apo3x_stalk_ipsae_min",
    "apo3x_iptm",
    "apo3x_ptm",
    "apo3x_ranking_score",
    "apo3x_stalk_orientation",
    "apo3x_head_ca_rmsd_max_A",
    "apo3x_inter_clashes_18A",
    "apo3x_cif",
    "apo2x_seed",
    "apo2x_dimer_ipsae_pae",
    "apo2x_dimer_ipsae_min",
    "apo2x_dimer_iptm",
    "apo2x_chain_pair_iptm",
    "apo2x_ptm",
    "apo2x_mean_pae_max",
    "apo2x_plddt_min",
    "apo2x_safe",
    "delta_ipsae_pae_3x_minus_2x",
    "delta_iptm_3x_minus_2x",
    "trimer_gt_dimer",
    "holo_status",
    "holo_seeds_scored",
    "holo_intact",
    "holo_n_intact",
    "holo_n_samples",
    "holo_best_seed",
    "holo_best_sample",
    "holo_n_gal",
    "holo_ch_pi",
    "holo_o4_hbond_ok",
    "holo_core_fuc",
    "holo_bare_clash",
    "holo_severe_clashes_18A",
    "holo_tip_splay_A",
    "holo_stalk_com_dist_mean_A",
    "holo_stalk_com_dist_max_A",
    "holo_c3_perm_rmsd_A",
    "holo_stalk_mean_pae_max_A",
    "holo_stalk_plddt_min",
    "holo_stalk_plddt_mean",
    "holo_stalk_ipsae_pae",
    "holo_stalk_ipsae_min",
    "holo_gal_iptm",
    "holo_per_gal_iptm_L",
    "holo_per_gal_iptm_M",
    "holo_per_gal_iptm_N",
    "holo_head_pose_rmsd_A",
    "holo_head_pose_max_rot_deg",
    "holo_head_rotated",
    "holo_sushi4_polar_bsa_A2",
    "holo_sushi4_hyd_bsa_A2",
    "holo_pass",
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


def _load_s1_5h_manifest(out_dir: Path) -> dict[str, dict[str, Any]]:
    mpath = out_dir / "stage2_s1_5h_enqueue_manifest.json"
    if not mpath.is_file():
        return {}
    data = json.loads(mpath.read_text(encoding="utf-8"))
    by_id: dict[str, dict[str, Any]] = {}
    for item in data.get("constructs") or []:
        cid = str(item.get("cand_id") or "").strip()
        if cid:
            by_id[cid] = dict(item)
    return by_id


def _infer_construct_meta(cand_id: str, seq_len: int, manifest_meta: Mapping[str, Any] | None) -> dict[str, Any]:
    if manifest_meta:
        base_cid = str(manifest_meta.get("base_cand_id") or "")
        stalk_id = str(manifest_meta.get("stalk_id") or "")
        stalk_short = str(manifest_meta.get("stalk_short") or "")
        sub_len = int(manifest_meta.get("subunit_len") or seq_len)
        stalk_len = int(manifest_meta.get("stalk_len") or STALK_5H_LEN)
    else:
        if cand_id.endswith("_hbnet5h"):
            base_cid = cand_id[: -len("_hbnet5h")]
            stalk_short = "hbnet5h"
            stalk_id = "hbnet_cctri_5h_n18"
        elif cand_id.endswith("_mcmc5h"):
            base_cid = cand_id[: -len("_mcmc5h")]
            stalk_short = "mcmc5h"
            stalk_id = "cctri5h_mcmc1"
        else:
            base_cid = cand_id
            stalk_short = "5h"
            stalk_id = "cctri_5h"
        sub_len = int(seq_len)
        stalk_len = STALK_5H_LEN

    cc_start = max(0, sub_len - stalk_len)
    head_spans = [(0, 80)]
    new_spans = [(80, cc_start)] if cc_start > 80 else []
    return {
        "cand_id": cand_id,
        "base_cand_id": base_cid,
        "stalk_id": stalk_id,
        "stalk_short": stalk_short,
        "promo_eligible": base_cid in ALLOWED_PROMOTE_BASES,
        "subunit_len": sub_len,
        "cc_start_idx0": cc_start,
        "cc_len": stalk_len,
        "cc_idx": list(range(cc_start, cc_start + stalk_len)),
        "head_spans_0based": head_spans,
        "new_spans_0based": new_spans,
        "head_idx": list(range(0, 80)),
    }


def score_apo3x_5h_job(
    *,
    cand_id: str,
    seed: int,
    shard_id: str,
    pred_dir: Path,
    ref_b_head_ca: np.ndarray | None = None,
    manifest_meta: Mapping[str, Any] | None = None,
    relax: bool = True,
    relaxer: rbs.PreScoreRelaxer | None = None,
) -> dict[str, Any]:
    """Score one completed Strategy 1 5-heptad Apo 3x AF3 prediction directory."""
    run_name = pred_dir.name
    raw_cif_path = pred_dir / f"{run_name}_model.cif"
    summ_path = pred_dir / f"{run_name}_summary_confidences.json"
    conf_path = pred_dir / f"{run_name}_confidences.json"

    cif_path = (
        Path(rbs.relax_cif_before_score(raw_cif_path, relaxer=relaxer)["relaxed_cif"])
        if relax
        else raw_cif_path
    )
    summ = json.loads(summ_path.read_text(encoding="utf-8"))
    conf = json.loads(conf_path.read_text(encoding="utf-8"))

    cx = structure.load_structure(cif_path, target_chain="A", binder_chain="B", glycan_chain_ids=None)
    chains = ("A", "B", "C")
    ch_list = [cx.all_chains[c] for c in chains]
    meta = _infer_construct_meta(cand_id, ch_list[0].n_res, manifest_meta)
    cc_start = int(meta["cc_start_idx0"])
    cc_len = int(meta["cc_len"])
    cc_idx = meta["cc_idx"]

    geom = mg3v2._fit_c3_axis_and_radii(ch_list, cc_start_idx0=cc_start, cc_len=cc_len)
    tip_splay_A = round(float(geom["tip_splay_A"]), 3)
    com_stats = s2_fht.compute_stalk_com_dists(ch_list, cc_start_idx0=cc_start, cc_len=cc_len)
    c3_perm_rmsd_A = opta_sc.compute_c3_perm_rmsd(ch_list)
    stalk_c3_perm_rmsd_A = opta_sc.compute_c3_perm_rmsd(ch_list, res_range=(cc_start, cc_start + cc_len))
    pae_stats = s2_fht._compute_stalk_pae_and_ipsae(
        cx=cx, conf=conf, binder_chains=chains, cc_start_idx0=cc_start, cc_len=cc_len
    )

    stalk_plddts = [
        s2_fht._extract_chain_ca_plddts_from_conf(raw_cif_path, cid, cc_idx, conf) for cid in chains
    ]
    diag_orient = s2_mg3._compute_stalk_orientation_diag(
        cif_path, cc_start_idx0=cc_start, cc_len=cc_len, chain_ids=chains
    )
    inter_clashes_18A = opta_sc.compute_interchain_severe_clashes(cif_path, binder_chains=chains, cutoff_A=1.8)

    head_ca_rmsd_max: float | str = ""
    if ref_b_head_ca is not None:
        rmsds = []
        for ch in ch_list:
            ca_h = ch.ca_coords()[:80]
            if len(ca_h) == len(ref_b_head_ca):
                rot, mc, tc = structure.kabsch_align(ca_h, ref_b_head_ca)
                aligned = (ca_h - mc) @ rot + tc
                rmsds.append(float(np.sqrt(np.mean(np.sum((aligned - ref_b_head_ca) ** 2, axis=-1)))))
        if rmsds:
            head_ca_rmsd_max = round(max(rmsds), 3)

    return {
        **meta,
        "apo3x_seed": int(seed),
        "apo3x_shard_id": shard_id,
        "apo3x_ranking_score": round(float(summ.get("ranking_score") or 0.0), 4),
        "apo3x_ptm": round(float(summ.get("ptm") or 0.0), 4),
        "apo3x_iptm": round(float(summ.get("iptm") or 0.0), 4),
        "apo3x_tip_splay_A": tip_splay_A,
        "apo3x_stalk_com_dist_mean_A": com_stats["stalk_com_dist_mean_A"],
        "apo3x_stalk_com_dist_max_A": com_stats["stalk_com_dist_max_A"],
        "apo3x_c3_perm_rmsd_A": c3_perm_rmsd_A,
        "apo3x_stalk_c3_perm_rmsd_A": stalk_c3_perm_rmsd_A,
        "apo3x_stalk_ipsae_min": pae_stats["stalk_ipsae_min"],
        "apo3x_stalk_ipsae_pae": pae_stats["stalk_ipsae_pae"],
        "apo3x_stalk_mean_pae_A": pae_stats["stalk_mean_pae_A"],
        "apo3x_stalk_mean_pae_max_A": pae_stats["stalk_mean_pae_max_A"],
        "apo3x_stalk_plddt_min": round(float(min(stalk_plddts)), 2),
        "apo3x_stalk_plddt_mean": round(float(np.mean(stalk_plddts)), 2),
        "apo3x_stalk_orientation": diag_orient["stalk_orientation_obs"],
        "apo3x_head_ca_rmsd_max_A": head_ca_rmsd_max,
        "apo3x_inter_clashes_18A": int(inter_clashes_18A),
        "apo3x_cif": str(cif_path),
    }


def _resolve_holo_5h_af3_json(out_dir: Path, shard_id: str, job_name: str) -> Path:
    for p in (
        out_dir / "af3_ready" / "stage2_s1_5h" / "holo_n624_a3g3f" / f"{job_name}.json",
        out_dir / "stage2_s1_5h_shards" / shard_id / f"{job_name}.json",
    ):
        if p.exists():
            return p
    return out_dir / "stage2_s1_5h_shards" / shard_id / f"{job_name}.json"


def _evaluate_strict_s1_5h_gate(row: Mapping[str, Any], gates: Mapping[str, float] = STRICT_S1_5H_GATES) -> tuple[bool, str]:
    """Evaluate strict MD promotion gate for Strategy 1 5-heptad candidates."""
    reasons: list[str] = []
    if not bool(row.get("promo_eligible", False)):
        reasons.append(f"base_not_eligible({row.get('base_cand_id')})")

    holo_status = str(row.get("holo_status") or "")
    if not holo_status.startswith("SCORED"):
        reasons.append(f"holo_status={holo_status or 'MISSING'}")
    else:
        n_intact = int(row.get("holo_n_intact") or 0)
        if n_intact < int(gates["holo_n_intact_min"]):
            reasons.append(f"holo_n_intact={n_intact}<{int(gates['holo_n_intact_min'])}")
        n_gal = int(row.get("holo_n_gal") or 0)
        if n_gal != int(gates["holo_n_gal_req"]):
            reasons.append(f"holo_n_gal={n_gal}!={int(gates['holo_n_gal_req'])}")
        core_fuc = int(row.get("holo_core_fuc") or 0)
        if core_fuc > int(gates["holo_core_fuc_max"]):
            reasons.append(f"holo_core_fuc={core_fuc}>{int(gates['holo_core_fuc_max'])}")
        bare_clash = int(row.get("holo_bare_clash") or 0)
        if bare_clash > int(gates["holo_bare_clash_max"]):
            reasons.append(f"holo_bare_clash={bare_clash}>{int(gates['holo_bare_clash_max'])}")
        h_splay = float(row["holo_tip_splay_A"]) if row.get("holo_tip_splay_A") not in (None, "") else 99.9
        if h_splay > float(gates["holo_tip_splay_max_A"]):
            reasons.append(f"holo_tip_splay={h_splay:.3f}>{gates['holo_tip_splay_max_A']}")
        h_com = float(row["holo_stalk_com_dist_max_A"]) if row.get("holo_stalk_com_dist_max_A") not in (None, "") else 99.9
        if h_com > float(gates["holo_stalk_com_max_A"]):
            reasons.append(f"holo_stalk_com={h_com:.3f}>{gates['holo_stalk_com_max_A']}")
        h_c3 = float(row["holo_c3_perm_rmsd_A"]) if row.get("holo_c3_perm_rmsd_A") not in (None, "") else 99.9
        if h_c3 > float(gates["holo_c3_perm_rmsd_max_A"]):
            reasons.append(f"holo_c3_perm_rmsd={h_c3:.3f}>{gates['holo_c3_perm_rmsd_max_A']}")

    a_pae = float(row["apo3x_stalk_mean_pae_max_A"]) if row.get("apo3x_stalk_mean_pae_max_A") not in (None, "") else 99.9
    if a_pae > float(gates["apo3x_stalk_mean_pae_max_A"]):
        reasons.append(f"apo3x_stalk_mean_pae_max={a_pae:.3f}>{gates['apo3x_stalk_mean_pae_max_A']}")
    a_splay = float(row["apo3x_tip_splay_A"]) if row.get("apo3x_tip_splay_A") not in (None, "") else 99.9
    if a_splay > float(gates["apo3x_tip_splay_max_A"]):
        reasons.append(f"apo3x_tip_splay={a_splay:.3f}>{gates['apo3x_tip_splay_max_A']}")

    if not bool(row.get("trimer_gt_dimer", False)):
        reasons.append(
            f"not_3x_gt_2x(d_ipsae_pae={row.get('delta_ipsae_pae_3x_minus_2x')},d_iptm={row.get('delta_iptm_3x_minus_2x')})"
        )

    return len(reasons) == 0, "; ".join(reasons)


def _render_s1_5h_holo_pses(
    *,
    holo_rows_by_cid: Mapping[str, Mapping[str, Any]],
    out_dir: Path,
    pse_dest_dir: Path,
    pymol_py: Path = DEFAULT_PYMOL_PYTHON,
) -> list[str]:
    """Render PyMOL `.pse` files for ALL `bb06_sol02` & `bb08_sol01` 5-heptad AF3 Holo models."""
    specs: list[dict[str, Any]] = []
    pse_work_dir = out_dir / "stage2_s1_5h_pse_rendered"
    pse_work_dir.mkdir(parents=True, exist_ok=True)
    pse_dest_dir.mkdir(parents=True, exist_ok=True)

    for cid, hr in sorted(holo_rows_by_cid.items()):
        if not bool(hr.get("promo_eligible", False)):
            continue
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
            fname = f"stage2_5h_holo_{cid}_s{int(seed_val)}.pse"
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

    spec_path = pse_work_dir / "stage2_5h_render_specs.json"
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
    cmd.select("fixed_cctri_5h", f"({bchains}) and resi {cc_lo}-{cc_hi}")
    cmd.show("cartoon", "fixed_cctri_5h")
    cmd.color("aquamarine", "fixed_cctri_5h")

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
    script_path = pse_work_dir / "_render_stage2_5h_pse.py"
    script_path.write_text(pymol_code.lstrip(), encoding="utf-8")
    proc = subprocess.run([str(pymol_py), str(script_path), str(spec_path)], text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"PyMOL stage2 5h rendering failed:\n{proc.stdout}\n{proc.stderr}")

    rendered: list[str] = []
    for sp in specs:
        shutil.copy2(sp["pse_work"], sp["pse_dest"])
        rendered.append(str(sp["pse_dest"]))
    return rendered


def score_stage2_s1_5h_all(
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
    """Score Strategy 1 5-heptad Apo 3x, Apo 2x, and Holo AF3 shards and write `stage2_s1_5h_summary.tsv`."""
    out_dir = Path(out_dir)
    colab_root = Path(out_colab_dir) if out_colab_dir is not None else (out_dir / "stage2_s1_5h_af3_out_colab")
    manifest_by_cid = _load_s1_5h_manifest(out_dir)

    ref_b_head_ca: np.ndarray | None = None
    if Path(ref_cif).exists():
        ref_b_head_ca = s1a._extract_w16b_axis_and_chain_b_ref(ref_cif)["ref_b_head_ca"]

    owned_relaxer = (
        rbs.PreScoreRelaxer(try_tmol_for_glycans=False, openmm_platform="auto", on_fail="skip")
        if relax
        else None
    )
    try:
        # 1. Score Apo 3x
        apo3x_by_cid: dict[str, dict[str, Any]] = {}
        for shard_dir in sorted(colab_root.glob("fht_s1_5h_apo3x_*")):
            val_dir = shard_dir / "val_af3"
            if not val_dir.is_dir():
                continue
            for pdir in sorted(val_dir.iterdir()):
                if not pdir.is_dir():
                    continue
                m = APO3X_5H_RE.match(pdir.name)
                if not m or not w16b._is_af3_job_complete(pdir, num_samples=1):
                    continue
                cid = str(m.group("cand_id"))
                seed = int(m.group("seed"))
                apo3x_by_cid[cid] = score_apo3x_5h_job(
                    cand_id=cid,
                    seed=seed,
                    shard_id=shard_dir.name,
                    pred_dir=pdir,
                    ref_b_head_ca=ref_b_head_ca,
                    manifest_meta=manifest_by_cid.get(cid),
                    relax=relax,
                    relaxer=owned_relaxer,
                )

        if not apo3x_by_cid:
            raise FileNotFoundError(f"No completed Strategy 1 5-heptad Apo 3x outputs found under {colab_root}")

        # 2. Score Apo 2x
        apo2x_by_cid: dict[str, dict[str, Any]] = {}
        for shard_dir in sorted(colab_root.glob("fht_s1_5h_apo2x_*")):
            val_dir = shard_dir / "val_af3"
            if not val_dir.is_dir():
                continue
            for pdir in sorted(val_dir.iterdir()):
                if not pdir.is_dir():
                    continue
                m = APO2X_5H_RE.match(pdir.name)
                if not m or not w16b._is_af3_job_complete(pdir, num_samples=1):
                    continue
                cid = str(m.group("cand_id"))
                seed = int(m.group("seed"))
                hd = s2_mg3.score_hd2x_prediction(
                    pdir,
                    monomer_id=cid,
                    seed=seed,
                    shard_id=shard_dir.name,
                    relax=relax,
                    relaxer=owned_relaxer,
                )
                apo2x_by_cid[cid] = hd

        # 3. Score all completed Holo shards (s01, and s02 if done)
        holo_jobs_by_cid: dict[str, list[tuple[int, Path, Path]]] = {}
        for shard_dir in sorted(colab_root.glob("fht_s1_5h_holo_*")):
            val_dir = shard_dir / "val_af3"
            if not val_dir.is_dir():
                continue
            for pdir in sorted(val_dir.iterdir()):
                if not pdir.is_dir():
                    continue
                m = HOLO_5H_RE.match(pdir.name)
                if not m or not w16b._is_af3_job_complete(pdir, num_samples=1):
                    continue
                cid = str(m.group("cand_id"))
                seed = int(m.group("seed"))
                jp = _resolve_holo_5h_af3_json(out_dir, shard_dir.name, pdir.name)
                if jp.exists():
                    holo_jobs_by_cid.setdefault(cid, []).append((seed, pdir, jp))

        holo_summary_by_cid: dict[str, dict[str, Any]] = {}
        if holo_jobs_by_cid:
            fb_cif = w14.resolve_full_bare_cif(full_bare_cif)
            fb_map = structure.load_full_bare_steric_map(fb_cif, exclude_ranges=((549, 726),))
            for cid, seed_runs in sorted(holo_jobs_by_cid.items()):
                ar = apo3x_by_cid.get(cid)
                meta = ar if ar is not None else _infer_construct_meta(cid, 132, manifest_by_cid.get(cid))
                sub_len = int(meta["subunit_len"])
                cc_s = int(meta["cc_start_idx0"])
                cc_len = int(meta["cc_len"])
                cand_spec = {
                    "cand_id": cid,
                    "head_id": "104_m01",
                    "stalk_id": str(meta["stalk_id"]),
                    "topology": "head_n_stalk_c",
                    "subunit_len": sub_len,
                    "cc_start_idx0": cc_s,
                    "cc_len": cc_len,
                    "expected_orientation": "PARALLEL_C3",
                    "head_res_ranges_1based": [(int(a) + 1, int(b)) for a, b in meta["head_spans_0based"]],
                }
                sorted_runs = sorted(seed_runs, key=lambda t: t[0])
                h_row, h_det = opta_sc._score_seed_runs_holo(
                    cand=cand_spec,
                    seed_runs=sorted_runs,
                    full_bare_map=fb_map,
                    relax=relax,
                    relaxer=owned_relaxer,
                    head_pose_ref_cif=ref_cif if Path(ref_cif).exists() else None,
                )
                scored_cif = str(h_det.get("scored_cif") or "")
                seed_render_cifs: dict[int, str] = {}
                for s_val, pdir, jp in sorted_runs:
                    if scored_cif and int(h_row.get("best_seed") or -1) == int(s_val):
                        seed_render_cifs[int(s_val)] = scored_cif
                    else:
                        # Relax the best intact sample for secondary seeds if needed
                        s_pooled = w16b.select_top_intact_across_seeds([(s_val, pdir, jp)], max_bond_len_A=2.2)
                        s_best = s_pooled.get("best")
                        if s_best is not None:
                            s_cif = Path(s_best["cif"])
                            if relax:
                                s_cif = Path(
                                    rbs.relax_cif_before_score(s_cif, af3_json=jp, relaxer=owned_relaxer)["relaxed_cif"]
                                )
                            seed_render_cifs[int(s_val)] = str(s_cif)
                        else:
                            fb_p = pdir / f"{pdir.name}_model.cif"
                            if fb_p.is_file():
                                seed_render_cifs[int(s_val)] = str(fb_p)

                com_h = {"stalk_com_dist_mean_A": "", "stalk_com_dist_max_A": ""}
                stalk_plddt_mean_h: float | str = ""
                if scored_cif and Path(scored_cif).exists():
                    cx_h = structure.load_structure(
                        Path(scored_cif), target_chain="A", binder_chain="B", glycan_chain_ids=None
                    )
                    com_h = s2_fht.compute_stalk_com_dists(
                        [cx_h.all_chains[c] for c in ("B", "C", "D")],
                        cc_start_idx0=cc_s,
                        cc_len=cc_len,
                    )
                    best_conf = None
                    for s_val, pdir, _jp in sorted_runs:
                        if int(h_row.get("best_seed") or -1) == int(s_val):
                            sname = str(h_row.get("best_sample") or "")
                            cfile = pdir / sname / "confidences.json"
                            if not cfile.is_file():
                                cfile = pdir / f"{pdir.name}_confidences.json"
                            if cfile.is_file():
                                best_conf = json.loads(cfile.read_text(encoding="utf-8"))
                            break
                    if best_conf is not None:
                        cc_idx = list(range(cc_s, cc_s + cc_len))
                        pl_list = [
                            mg3v2._extract_cc_ca_plddt(cx_h, bc, cc_idx, best_conf)
                            for bc in ("B", "C", "D")
                        ]
                        stalk_plddt_mean_h = round(float(np.mean(pl_list)), 2)

                holo_summary_by_cid[cid] = {
                    "promo_eligible": bool(meta["promo_eligible"]),
                    "holo_status": f"SCORED({len(sorted_runs)}seeds)",
                    "holo_seeds_scored": ",".join(str(t[0]) for t in sorted_runs),
                    "holo_pass": h_row.get("optA_holo_pass"),
                    "holo_intact": h_row.get("intact"),
                    "holo_n_intact": h_row.get("n_intact_samples"),
                    "holo_n_samples": h_row.get("n_samples_inspected"),
                    "holo_best_seed": h_row.get("best_seed"),
                    "holo_best_sample": h_row.get("best_sample"),
                    "holo_n_gal": h_row.get("n_gals_engaged"),
                    "holo_ch_pi": h_row.get("ch_pi_trp_tyr_gal"),
                    "holo_o4_hbond_ok": h_row.get("o4_hbond_ok"),
                    "holo_core_fuc": h_row.get("core_fuc_c45"),
                    "holo_bare_clash": h_row.get("full_bare_clash_3A"),
                    "holo_severe_clashes_18A": h_row.get("severe_clashes_18A"),
                    "holo_tip_splay_A": h_row.get("tip_splay_A"),
                    "holo_stalk_com_dist_mean_A": com_h["stalk_com_dist_mean_A"],
                    "holo_stalk_com_dist_max_A": com_h["stalk_com_dist_max_A"],
                    "holo_c3_perm_rmsd_A": h_row.get("c3_perm_rmsd_A"),
                    "holo_stalk_mean_pae_max_A": h_row.get("stalk_mean_pae_max_A"),
                    "holo_stalk_plddt_min": h_row.get("stalk_plddt_min"),
                    "holo_stalk_plddt_mean": stalk_plddt_mean_h,
                    "holo_stalk_ipsae_pae": h_row.get("stalk_ipsae_pae_only_min"),
                    "holo_stalk_ipsae_min": h_row.get("stalk_ipsae_min"),
                    "holo_gal_iptm": h_row.get("gal_iptm_mean"),
                    "holo_per_gal_iptm_L": h_row.get("per_gal_iptm_L"),
                    "holo_per_gal_iptm_M": h_row.get("per_gal_iptm_M"),
                    "holo_per_gal_iptm_N": h_row.get("per_gal_iptm_N"),
                    "holo_head_pose_rmsd_A": h_row.get("head_pose_rmsd_A"),
                    "holo_head_pose_max_rot_deg": h_row.get("head_pose_max_rot_deg"),
                    "holo_head_rotated": h_row.get("head_rotated"),
                    "holo_sushi4_polar_bsa_A2": h_row.get("sushi4_polar_bsa_A2"),
                    "holo_sushi4_hyd_bsa_A2": h_row.get("sushi4_hyd_bsa_A2"),
                    "holo_reject_reasons": h_row.get("reject_reasons"),
                    "holo_cif": scored_cif,
                    "seed_render_cifs": seed_render_cifs,
                    "head_spans_0based": meta["head_spans_0based"],
                    "new_spans_0based": meta["new_spans_0based"],
                    "cc_span_0based": (cc_s, cc_s + cc_len),
                }
    finally:
        if owned_relaxer is not None:
            owned_relaxer.close()

    # 4. Render PyMOL .pse files for ALL bb06_sol02 & bb08_sol01 5-heptad Holo structures
    rendered_pses: list[str] = []
    if render_pse:
        rendered_pses = _render_s1_5h_holo_pses(
            holo_rows_by_cid=holo_summary_by_cid,
            out_dir=out_dir,
            pse_dest_dir=pse_dest_dir,
            pymol_py=pymol_py,
        )

    # 5. Merge rows & evaluate strict gate
    merged_rows: list[dict[str, Any]] = []
    for cid in sorted(apo3x_by_cid.keys()):
        ar = apo3x_by_cid[cid]
        hd = apo2x_by_cid.get(cid)
        hr = holo_summary_by_cid.get(cid)

        row: dict[str, Any] = {k: ar.get(k) for k in STAGE2_S1_5H_FIELDS if k in ar}
        if hd is not None:
            d_ipsae_pae = float(hd["hd2x_ipsae_pae_only_min"])
            d_iptm = float(hd["hd2x_iptm"])
            delta_ipsae_pae = round(float(ar["apo3x_stalk_ipsae_pae"]) - d_ipsae_pae, 4)
            delta_iptm = round(float(ar["apo3x_iptm"]) - d_iptm, 4)
            trimer_gt_dimer = bool((delta_ipsae_pae > 0.0) and (delta_iptm > 0.0))
            row.update(
                {
                    "apo2x_seed": hd["seed"],
                    "apo2x_dimer_ipsae_pae": d_ipsae_pae,
                    "apo2x_dimer_ipsae_min": hd["hd2x_ipsae_min"],
                    "apo2x_dimer_iptm": d_iptm,
                    "apo2x_chain_pair_iptm": hd["hd2x_chain_pair_iptm"],
                    "apo2x_ptm": hd["hd2x_ptm"],
                    "apo2x_mean_pae_max": hd["hd2x_mean_pae_max"],
                    "apo2x_plddt_min": hd["hd2x_plddt_min"],
                    "apo2x_safe": hd["hd2x_safe"],
                    "delta_ipsae_pae_3x_minus_2x": delta_ipsae_pae,
                    "delta_iptm_3x_minus_2x": delta_iptm,
                    "trimer_gt_dimer": trimer_gt_dimer,
                }
            )
        else:
            row["trimer_gt_dimer"] = False

        if hr is not None:
            row.update({k: v for k, v in hr.items() if k in STAGE2_S1_5H_FIELDS})
        else:
            row["holo_status"] = "PENDING_OR_RUNNING"

        strict_ok, strict_reasons = _evaluate_strict_s1_5h_gate(row)
        row["strict_pass"] = strict_ok
        row["strict_reject_reasons"] = strict_reasons
        merged_rows.append(row)

    merged_rows.sort(
        key=lambda r: (
            0 if r["strict_pass"] else 1,
            0 if r["promo_eligible"] else 1,
            -(int(r.get("holo_n_gal") or 0)),
            float(r["holo_tip_splay_A"]) if r.get("holo_tip_splay_A") not in (None, "") else 99.9,
            float(r["apo3x_stalk_mean_pae_max_A"]),
            str(r["cand_id"]),
        )
    )

    summary_tsv = out_dir / "stage2_s1_5h_summary.tsv"
    summary_json = out_dir / "stage2_s1_5h_summary.json"
    _write_tsv(summary_tsv, merged_rows, STAGE2_S1_5H_FIELDS)

    strict_winners = [r["cand_id"] for r in merged_rows if r["strict_pass"]]
    payload = {
        "scored_utc": _utc_now(),
        "out_dir": str(out_dir),
        "n_constructs": len(merged_rows),
        "n_apo3x_scored": len(apo3x_by_cid),
        "n_apo2x_scored": len(apo2x_by_cid),
        "n_holo_scored": len(holo_summary_by_cid),
        "n_strict_pass": len(strict_winners),
        "strict_pass_cand_ids": strict_winners,
        "recommended_cluster_rep": strict_winners[0] if strict_winners else None,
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
    """Sync S1 5h scripts + Colab outputs to `work`, score & render on `work`, and pull back to `<CONTROL_HOST>`."""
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
            str(GLYCO_SCRIPTS_DIR / "score_fixed_head_stage2_s1_5h.py"),
            str(GLYCO_SCRIPTS_DIR / "score_mini_gal3_v2_stage2.py"),
            f"{work_host}:{work_repo}/glyco_binders/scripts/",
        ],
        check=True,
    )
    sync_items = [
        p
        for p in (
            out_dir / "stage2_s1_5h_enqueue_manifest.json",
            out_dir / "stage2_s1_5h_af3_out_colab",
            out_dir / "stage2_s1_5h_shards",
            out_dir / "af3_ready",
        )
        if p.exists()
    ]
    subprocess.run(
        [
            "rsync",
            "-a",
            "--exclude=*.tar.gz",
            *[str(p) for p in sync_items],
            f"{work_host}:{work_out}/",
        ],
        check=True,
    )
    relax_flag = "--relax" if relax else "--no-relax"
    render_flag = "--render-pse" if render_pse else "--no-render-pse"
    remote_cmd = (
        f"cd {work_repo} && <DATA_ROOT>/miniforge3/envs/afhall/bin/python "
        f"glyco_binders/scripts/score_fixed_head_stage2_s1_5h.py "
        f"--out-dir {work_out} --pse-dest-dir {work_pse} {relax_flag} {render_flag}"
    )
    proc = subprocess.run(["ssh", work_host, remote_cmd], text=True, capture_output=True, check=True)
    pse_dest_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "rsync",
            "-a",
            f"{work_host}:{work_out}/stage2_s1_5h_summary.tsv",
            f"{work_host}:{work_out}/stage2_s1_5h_summary.json",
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
    ap = argparse.ArgumentParser(description="Score Strategy 1 5-heptad Apo 3x, Apo 2x, and Holo AF3 trimers.")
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

    res = score_stage2_s1_5h_all(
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
