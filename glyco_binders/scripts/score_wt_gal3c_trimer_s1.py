#!/usr/bin/env python3
"""Score Arm 2 (`WT Gal-3C` Strategy 1 `PRO 113` rigid F-face rib + `hbnet5h`) AF3 shards on `work` (`--relax`).

Scores:
  1. `wt_gal3c_s1_stage1a_apo_s01` (`rib + Gal3C`, NO stalk)
  2. `wt_gal3c_s1_stage2_apo3x_s01` (`hbnet5h + rib + Gal3C` 3x Apo)
  3. `wt_gal3c_s1_stage2_holo_s01` (and `s02` if done; `Sushi 4+5 + A3G3F` 3x Holo, `--relax`)

Outputs:
  - `glyco_binders/runs/wt_gal3c_trimer_s1/stage2_summary.tsv` (and `.json`)
  - Cumulative Holo `.pse` renders under `glyco_binders/results/wt_gal3c_s1_trimer_2026-12-01/` on `<CONTROL_HOST>`.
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
import run_mini_gal3_v2 as mg3v2  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402
import run_wave16b_16a_homotrimer_multiseed as w16b  # noqa: E402
import run_wt_gal3c_trimer_s1 as arm2  # noqa: E402
import score_fixed_head_stage2 as s2_fht  # noqa: E402
import score_mini_gal3_v2_stage2 as s2_mg3  # noqa: E402
import score_optA_holo_a3g3f as opta_sc  # noqa: E402
import wave14_gal_triad_geometry as w14  # noqa: E402

DEFAULT_OUT_DIR: Path = arm2.DEFAULT_OUT_DIR
DEFAULT_WT_REF_CIF: Path = arm2.DEFAULT_WT_REF_CIF
DEFAULT_PSE_DEST_DIR: Path = arm2.DEFAULT_PSE_DEST_DIR
DEFAULT_PYMOL_PYTHON: Path = Path("<DATA_ROOT>/miniforge3/envs/pymol/bin/python")
DEFAULT_FULL_BARE_LINUXBOX: Path = REPO_ROOT / "colab" / "inputs" / "full_bare_model.cif"

STALK_5H_LEN: int = len(arm2.HBNET_5H_N18_SEQ)  # 40 aa at N-term
GAL3C_LEN: int = len(arm2.GAL3C_C173S_SEQ)  # 138 aa at C-term

STAGE1A_RE = re.compile(r"^wtgal3c_s1_(?P<cand_id>.+)_headonly_apo_1x_s(?P<seed>\d+)$")
STAGE2_APO3X_RE = re.compile(r"^wtgal3c_s1_(?P<cand_id>.+)_hbnet5h_apo_3x_s(?P<seed>\d+)$")
STAGE2_HOLO_RE = re.compile(r"^wtgal3c_s1_(?P<cand_id>.+)_hbnet5h_pos_n624_a3g3f_s(?P<seed>\d+)$")

ARM2_STRICT_GATES: dict[str, float] = {
    "holo_n_intact_min": 3,
    "holo_n_gal_req": 3,
    "holo_core_fuc_max": 0,
    "holo_tip_splay_max_A": 1.0,
    "holo_stalk_com_max_A": 16.0,
}

ARM2_SUMMARY_FIELDS: tuple[str, ...] = (
    "rank",
    "cand_id",
    "arm2_pass",
    "arm2_reject_reasons",
    "subunit_len",
    "rib_len",
    "rib_seq",
    "apo1x_seed",
    "apo1x_pass",
    "apo1x_ptm",
    "apo1x_plddt_mean",
    "apo1x_rib_plddt_mean",
    "apo1x_gal3c_ca_rmsd_A",
    "apo1x_cif",
    "apo3x_seed",
    "apo3x_tip_splay_A",
    "apo3x_stalk_com_dist_mean_A",
    "apo3x_stalk_com_dist_max_A",
    "apo3x_c3_perm_rmsd_A",
    "apo3x_stalk_c3_perm_rmsd_A",
    "apo3x_stalk_mean_pae_max_A",
    "apo3x_stalk_mean_pae_A",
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
    "holo_status",
    "holo_seeds_scored",
    "holo_intact",
    "holo_n_intact",
    "holo_n_samples",
    "holo_best_seed",
    "holo_best_sample",
    "holo_ranking_score",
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
    "holo_pos_pass",
    "holo_stalk_packed",
    "holo_reject_reasons",
    "holo_cif",
    "sequence",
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


def _load_wt_ref_gal3c_ca(wt_ref_cif: Path) -> np.ndarray | None:
    if not Path(wt_ref_cif).exists():
        return None
    cx = structure.load_structure(wt_ref_cif, target_chain="A", binder_chain="B", glycan_chain_ids=None)
    return np.asarray(cx.all_chains["B"].ca_coords()[:GAL3C_LEN], dtype=np.float64)


def score_stage1a_apo_job(
    *,
    cand_id: str,
    seed: int,
    pred_dir: Path,
    ref_gal3c_ca: np.ndarray | None = None,
    relax: bool = True,
    relaxer: rbs.PreScoreRelaxer | None = None,
) -> dict[str, Any]:
    """Score one Stage 1A Apo 1x (`rib + Gal3C`, NO stalk) prediction."""
    run_name = pred_dir.name
    raw_cif = pred_dir / f"{run_name}_model.cif"
    summ_path = pred_dir / f"{run_name}_summary_confidences.json"
    conf_path = pred_dir / f"{run_name}_confidences.json"

    cif_path = (
        Path(rbs.relax_cif_before_score(raw_cif, relaxer=relaxer)["relaxed_cif"])
        if relax
        else raw_cif
    )
    summ = json.loads(summ_path.read_text(encoding="utf-8"))
    conf = json.loads(conf_path.read_text(encoding="utf-8"))

    cx = structure.load_structure(cif_path, target_chain="A", binder_chain="A", glycan_chain_ids=None)
    ch = cx.all_chains["A"]
    seq = "".join(w16.AA3_TO_1.get(str(rn).strip().upper(), "X") for rn in ch.resnames)
    rib_len = max(0, len(seq) - GAL3C_LEN)
    rib_seq = seq[:rib_len]

    plddt_mean = float(summ.get("mean_plddt") or 0.0)
    if conf.get("atom_plddts"):
        plddt_mean = float(np.mean(conf["atom_plddts"]))
    if 0.0 < plddt_mean <= 1.0:
        plddt_mean *= 100.0
    rib_plddt = w16._extract_designed_ca_plddts(cx, "A", list(range(rib_len)), conf, plddt_mean)
    ptm = float(summ.get("ptm") or 0.0)

    gal3c_rmsd: float | str = ""
    rmsd_ok = True
    if ref_gal3c_ca is not None and ch.n_res >= GAL3C_LEN:
        pred_gal = ch.ca_coords()[rib_len : rib_len + GAL3C_LEN]
        if len(pred_gal) == len(ref_gal3c_ca):
            rot, mc, tc = structure.kabsch_align(pred_gal, ref_gal3c_ca)
            aligned = (pred_gal - mc) @ rot + tc
            val = float(np.sqrt(np.mean(np.sum((aligned - ref_gal3c_ca) ** 2, axis=-1))))
            gal3c_rmsd = round(val, 3)
            rmsd_ok = val <= 1.5

    apo1x_pass = bool(plddt_mean >= 80.0 and rmsd_ok)
    return {
        "cand_id": cand_id,
        "apo1x_seed": int(seed),
        "apo1x_pass": apo1x_pass,
        "apo1x_ptm": round(ptm, 4),
        "apo1x_plddt_mean": round(plddt_mean, 2),
        "apo1x_rib_plddt_mean": round(float(rib_plddt), 2),
        "apo1x_gal3c_ca_rmsd_A": gal3c_rmsd,
        "apo1x_cif": str(cif_path),
        "rib_len": rib_len,
        "rib_seq": rib_seq,
    }


def score_stage2_apo3x_job(
    *,
    cand_id: str,
    seed: int,
    pred_dir: Path,
    ref_gal3c_ca: np.ndarray | None = None,
    relax: bool = True,
    relaxer: rbs.PreScoreRelaxer | None = None,
) -> dict[str, Any]:
    """Score one Arm 2 Stage 2 Apo 3x (`hbnet5h [0:40] + rib + Gal3C`) prediction."""
    run_name = pred_dir.name
    raw_cif = pred_dir / f"{run_name}_model.cif"
    summ_path = pred_dir / f"{run_name}_summary_confidences.json"
    conf_path = pred_dir / f"{run_name}_confidences.json"

    cif_path = (
        Path(rbs.relax_cif_before_score(raw_cif, relaxer=relaxer)["relaxed_cif"])
        if relax
        else raw_cif
    )
    summ = json.loads(summ_path.read_text(encoding="utf-8"))
    conf = json.loads(conf_path.read_text(encoding="utf-8"))

    cx = structure.load_structure(cif_path, target_chain="A", binder_chain="B", glycan_chain_ids=None)
    chains = ("A", "B", "C")
    ch_list = [cx.all_chains[c] for c in chains]
    sub_len = int(ch_list[0].n_res)
    seq = "".join(w16.AA3_TO_1.get(str(rn).strip().upper(), "X") for rn in ch_list[0].resnames)
    rib_len = max(0, sub_len - STALK_5H_LEN - GAL3C_LEN)
    rib_seq = seq[STALK_5H_LEN : STALK_5H_LEN + rib_len]

    cc_start = 0
    cc_len = STALK_5H_LEN
    cc_idx = list(range(cc_start, cc_start + cc_len))

    geom = mg3v2._fit_c3_axis_and_radii(ch_list, cc_start_idx0=cc_start, cc_len=cc_len)
    com_stats = s2_fht.compute_stalk_com_dists(ch_list, cc_start_idx0=cc_start, cc_len=cc_len)
    c3_perm_rmsd_A = opta_sc.compute_c3_perm_rmsd(ch_list)
    stalk_c3_perm_rmsd_A = opta_sc.compute_c3_perm_rmsd(ch_list, res_range=(cc_start, cc_start + cc_len))
    pae_stats = s2_fht._compute_stalk_pae_and_ipsae(
        cx=cx, conf=conf, binder_chains=chains, cc_start_idx0=cc_start, cc_len=cc_len
    )
    stalk_plddts = [
        s2_fht._extract_chain_ca_plddts_from_conf(raw_cif, cid, cc_idx, conf) for cid in chains
    ]
    diag_orient = s2_mg3._compute_stalk_orientation_diag(
        cif_path, cc_start_idx0=cc_start, cc_len=cc_len, chain_ids=chains
    )
    inter_clashes_18A = opta_sc.compute_interchain_severe_clashes(cif_path, binder_chains=chains, cutoff_A=1.8)

    head_ca_rmsd_max: float | str = ""
    if ref_gal3c_ca is not None and sub_len >= STALK_5H_LEN + GAL3C_LEN:
        rmsds = []
        hd_lo = sub_len - GAL3C_LEN
        for ch in ch_list:
            ca_h = ch.ca_coords()[hd_lo : hd_lo + GAL3C_LEN]
            if len(ca_h) == len(ref_gal3c_ca):
                rot, mc, tc = structure.kabsch_align(ca_h, ref_gal3c_ca)
                aligned = (ca_h - mc) @ rot + tc
                rmsds.append(float(np.sqrt(np.mean(np.sum((aligned - ref_gal3c_ca) ** 2, axis=-1)))))
        if rmsds:
            head_ca_rmsd_max = round(max(rmsds), 3)

    return {
        "cand_id": cand_id,
        "subunit_len": sub_len,
        "rib_len": rib_len,
        "rib_seq": rib_seq,
        "sequence": seq,
        "apo3x_seed": int(seed),
        "apo3x_tip_splay_A": round(float(geom["tip_splay_A"]), 3),
        "apo3x_stalk_com_dist_mean_A": com_stats["stalk_com_dist_mean_A"],
        "apo3x_stalk_com_dist_max_A": com_stats["stalk_com_dist_max_A"],
        "apo3x_c3_perm_rmsd_A": c3_perm_rmsd_A,
        "apo3x_stalk_c3_perm_rmsd_A": stalk_c3_perm_rmsd_A,
        "apo3x_stalk_mean_pae_max_A": pae_stats["stalk_mean_pae_max_A"],
        "apo3x_stalk_mean_pae_A": pae_stats["stalk_mean_pae_A"],
        "apo3x_stalk_plddt_min": round(float(min(stalk_plddts)), 2),
        "apo3x_stalk_plddt_mean": round(float(np.mean(stalk_plddts)), 2),
        "apo3x_stalk_ipsae_pae": pae_stats["stalk_ipsae_pae"],
        "apo3x_stalk_ipsae_min": pae_stats["stalk_ipsae_min"],
        "apo3x_iptm": round(float(summ.get("iptm") or 0.0), 4),
        "apo3x_ptm": round(float(summ.get("ptm") or 0.0), 4),
        "apo3x_ranking_score": round(float(summ.get("ranking_score") or 0.0), 4),
        "apo3x_stalk_orientation": diag_orient["stalk_orientation_obs"],
        "apo3x_head_ca_rmsd_max_A": head_ca_rmsd_max,
        "apo3x_inter_clashes_18A": int(inter_clashes_18A),
        "apo3x_cif": str(cif_path),
    }


def _evaluate_arm2_gate(row: Mapping[str, Any], gates: Mapping[str, float] = ARM2_STRICT_GATES) -> tuple[bool, str]:
    reasons: list[str] = []
    h_stat = str(row.get("holo_status") or "")
    if not h_stat.startswith("SCORED"):
        reasons.append(f"holo_status={h_stat or 'MISSING'}")
        return False, "; ".join(reasons)

    n_intact = int(row.get("holo_n_intact") or 0)
    if n_intact < int(gates["holo_n_intact_min"]):
        reasons.append(f"holo_n_intact={n_intact}<{int(gates['holo_n_intact_min'])}")
    n_gal = int(row.get("holo_n_gal") or 0)
    if n_gal != int(gates["holo_n_gal_req"]):
        reasons.append(f"holo_n_gal={n_gal}!={int(gates['holo_n_gal_req'])}")
    core_fuc = int(row.get("holo_core_fuc") or 0)
    if core_fuc > int(gates["holo_core_fuc_max"]):
        reasons.append(f"holo_core_fuc={core_fuc}>{int(gates['holo_core_fuc_max'])}")
    h_splay = float(row["holo_tip_splay_A"]) if row.get("holo_tip_splay_A") not in (None, "") else 99.9
    if h_splay > float(gates["holo_tip_splay_max_A"]):
        reasons.append(f"holo_tip_splay={h_splay:.3f}>{gates['holo_tip_splay_max_A']}")
    h_com = (
        float(row["holo_stalk_com_dist_max_A"])
        if row.get("holo_stalk_com_dist_max_A") not in (None, "")
        else 99.9
    )
    if h_com > float(gates["holo_stalk_com_max_A"]):
        reasons.append(f"holo_stalk_com={h_com:.3f}>{gates['holo_stalk_com_max_A']}")
    return len(reasons) == 0, "; ".join(reasons)


def _resolve_holo_af3_json(out_dir: Path, shard_id: str, job_name: str) -> Path:
    for p in (
        out_dir / "af3_ready" / "stage2_holo_n624_a3g3f" / f"{job_name}.json",
        out_dir / "colab_shards" / shard_id / f"{job_name}.json",
    ):
        if p.exists():
            return p
    return out_dir / "colab_shards" / shard_id / f"{job_name}.json"


def _render_arm2_holo_pses(
    *,
    rows: Sequence[Mapping[str, Any]],
    out_dir: Path,
    pse_dest_dir: Path,
    pymol_py: Path = DEFAULT_PYMOL_PYTHON,
    top_k_fallback: int = 3,
) -> list[str]:
    """Render passing (or top intact fallback) Arm 2 WT Gal-3C Holo `.pse` files cumulatively."""
    passing = [r for r in rows if r.get("arm2_pass") and r.get("holo_cif")]
    selected = passing if passing else [r for r in rows if r.get("holo_intact") and r.get("holo_cif")][:top_k_fallback]
    if not selected:
        return []
    if not Path(pymol_py).exists():
        raise FileNotFoundError(f"PyMOL python not found at {pymol_py}")

    pse_work_dir = out_dir / "stage2_pse_rendered"
    pse_work_dir.mkdir(parents=True, exist_ok=True)
    pse_dest_dir.mkdir(parents=True, exist_ok=True)

    specs: list[dict[str, Any]] = []
    for r in selected:
        cid = str(r["cand_id"])
        sub_len = int(r["subunit_len"])
        rib_len = int(r["rib_len"])
        seed = int(r.get("holo_best_seed") or 101)
        tag = "PASS" if r.get("arm2_pass") else "INTACT_DIAG"
        fname = f"arm2_wt_gal3c_holo_{cid}_s{seed}_{tag}.pse"
        specs.append(
            {
                "cand_id": cid,
                "cif_path": str(r["holo_cif"]),
                "pse_work": str(pse_work_dir / fname),
                "pse_dest": str(pse_dest_dir / fname),
                "stalk_range_1based": (1, STALK_5H_LEN),
                "rib_range_1based": (STALK_5H_LEN + 1, STALK_5H_LEN + rib_len),
                "head_range_1based": (STALK_5H_LEN + rib_len + 1, sub_len),
            }
        )

    spec_path = pse_work_dir / "arm2_render_specs.json"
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
    cmd.show("cartoon", "chain A")
    cmd.color("gray75", "chain A")
    cmd.set("cartoon_transparency", 0.25, "chain A")
    cmd.show("sticks", "chain E+F+G+H+I+J+K+L+M+N+O+P")
    cmd.color("paleyellow", "chain E+F+G+H+I+J+K+L+M")
    cmd.color("brightorange", "chain N+O+P")
    cmd.color("red", "chain G")

    st_lo, st_hi = sp["stalk_range_1based"]
    cmd.select("hbnet5h_stalk", f"chain B+C+D and resi {st_lo}-{st_hi}")
    cmd.show("cartoon", "hbnet5h_stalk")
    cmd.color("aquamarine", "hbnet5h_stalk")

    hd_lo, hd_hi = sp["head_range_1based"]
    cmd.select("wt_gal3c_heads", f"chain B+C+D and resi {hd_lo}-{hd_hi}")
    cmd.show("cartoon", "wt_gal3c_heads")
    cmd.color("marine", "wt_gal3c_heads")

    rb_lo, rb_hi = sp["rib_range_1based"]
    cmd.select("fface_rib", f"chain B+C+D and resi {rb_lo}-{rb_hi}")
    cmd.show("cartoon", "fface_rib")
    cmd.show("sticks", "fface_rib and not name O")
    cmd.color("magenta", "fface_rib")

    cmd.deselect()
    cmd.orient("all")
    cmd.zoom("all", 3.0)
    cmd.save(sp["pse_work"])
    print("RENDERED_PSE", sp["pse_work"], flush=True)
"""
    script_path = pse_work_dir / "_render_arm2_pse.py"
    script_path.write_text(pymol_code.lstrip(), encoding="utf-8")
    proc = subprocess.run([str(pymol_py), str(script_path), str(spec_path)], text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"PyMOL rendering failed:\n{proc.stdout}\n{proc.stderr}")

    out_pses: list[str] = []
    for sp in specs:
        shutil.copy2(sp["pse_work"], sp["pse_dest"])
        out_pses.append(sp["pse_dest"])
    return out_pses


def score_wt_gal3c_trimer_s1_all(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    wt_ref_cif: Path = DEFAULT_WT_REF_CIF,
    full_bare_cif: Path | None = None,
    pse_dest_dir: Path = DEFAULT_PSE_DEST_DIR,
    pymol_py: Path = DEFAULT_PYMOL_PYTHON,
    relax: bool = True,
    render_pse: bool = True,
) -> dict[str, Any]:
    """Score Arm 2 Stage 1A Apo, Stage 2 Apo 3x, and Stage 2 Holo (`--relax`), write `stage2_summary.tsv`."""
    out_dir = Path(out_dir)
    colab_root = out_dir / "af3_out_colab"
    ref_gal3c_ca = _load_wt_ref_gal3c_ca(wt_ref_cif)

    owned_relaxer = (
        rbs.PreScoreRelaxer(try_tmol_for_glycans=False, openmm_platform="auto", on_fail="skip")
        if relax
        else None
    )
    try:
        apo1x_by_cid: dict[str, dict[str, Any]] = {}
        for shard_dir in sorted(colab_root.glob("wt_gal3c_s1_stage1a_apo_*")):
            val_dir = shard_dir / "val_af3"
            if not val_dir.is_dir():
                continue
            for pdir in sorted(val_dir.iterdir()):
                if not pdir.is_dir():
                    continue
                m = STAGE1A_RE.match(pdir.name)
                if not m or not w16b._is_af3_job_complete(pdir, num_samples=1):
                    continue
                cid = str(m.group("cand_id"))
                apo1x_by_cid[cid] = score_stage1a_apo_job(
                    cand_id=cid,
                    seed=int(m.group("seed")),
                    pred_dir=pdir,
                    ref_gal3c_ca=ref_gal3c_ca,
                    relax=relax,
                    relaxer=owned_relaxer,
                )

        apo3x_by_cid: dict[str, dict[str, Any]] = {}
        for shard_dir in sorted(colab_root.glob("wt_gal3c_s1_stage2_apo3x_*")):
            val_dir = shard_dir / "val_af3"
            if not val_dir.is_dir():
                continue
            for pdir in sorted(val_dir.iterdir()):
                if not pdir.is_dir():
                    continue
                m = STAGE2_APO3X_RE.match(pdir.name)
                if not m or not w16b._is_af3_job_complete(pdir, num_samples=1):
                    continue
                cid = str(m.group("cand_id"))
                apo3x_by_cid[cid] = score_stage2_apo3x_job(
                    cand_id=cid,
                    seed=int(m.group("seed")),
                    pred_dir=pdir,
                    ref_gal3c_ca=ref_gal3c_ca,
                    relax=relax,
                    relaxer=owned_relaxer,
                )

        holo_jobs_by_cid: dict[str, list[tuple[int, Path, Path]]] = {}
        for shard_dir in sorted(colab_root.glob("wt_gal3c_s1_stage2_holo_*")):
            val_dir = shard_dir / "val_af3"
            if not val_dir.is_dir():
                continue
            for pdir in sorted(val_dir.iterdir()):
                if not pdir.is_dir():
                    continue
                m = STAGE2_HOLO_RE.match(pdir.name)
                if not m or not w16b._is_af3_job_complete(pdir, num_samples=1):
                    continue
                cid = str(m.group("cand_id"))
                seed = int(m.group("seed"))
                jp = _resolve_holo_af3_json(out_dir, shard_dir.name, pdir.name)
                if jp.exists():
                    holo_jobs_by_cid.setdefault(cid, []).append((seed, pdir, jp))

        holo_by_cid: dict[str, dict[str, Any]] = {}
        if holo_jobs_by_cid:
            fb_cif = w14.resolve_full_bare_cif(full_bare_cif)
            fb_map = structure.load_full_bare_steric_map(fb_cif, exclude_ranges=((549, 726),))
            for cid, seed_runs in sorted(holo_jobs_by_cid.items()):
                ar3 = apo3x_by_cid.get(cid, {})
                sub_len = int(ar3.get("subunit_len") or (STALK_5H_LEN + 32 + GAL3C_LEN))
                cand_spec = {
                    "cand_id": cid,
                    "head_id": "gal3c_wt",
                    "stalk_id": "hbnet_cctri_5h_n18",
                    "topology": "stalk_n_head_c",
                    "subunit_len": sub_len,
                    "cc_start_idx0": 0,
                    "cc_len": STALK_5H_LEN,
                    "expected_orientation": "PARALLEL_C3",
                    "head_res_ranges_1based": [(1, GAL3C_LEN)],
                }
                sorted_runs = sorted(seed_runs, key=lambda t: t[0])
                h_row, h_det = opta_sc._score_seed_runs_holo(
                    cand=cand_spec,
                    seed_runs=sorted_runs,
                    full_bare_map=fb_map,
                    relax=relax,
                    relaxer=owned_relaxer,
                    head_pose_ref_cif=wt_ref_cif if Path(wt_ref_cif).exists() else None,
                )
                scored_cif = str(h_det.get("scored_cif") or "")
                com_h = {"stalk_com_dist_mean_A": "", "stalk_com_dist_max_A": ""}
                stalk_plddt_mean_h: float | str = ""
                if scored_cif and Path(scored_cif).exists():
                    cx_h = structure.load_structure(
                        Path(scored_cif), target_chain="A", binder_chain="B", glycan_chain_ids=None
                    )
                    com_h = s2_fht.compute_stalk_com_dists(
                        [cx_h.all_chains[c] for c in ("B", "C", "D")],
                        cc_start_idx0=0,
                        cc_len=STALK_5H_LEN,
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
                        cc_idx = list(range(0, STALK_5H_LEN))
                        pl_list = [
                            mg3v2._extract_cc_ca_plddt(cx_h, bc, cc_idx, best_conf)
                            for bc in ("B", "C", "D")
                        ]
                        stalk_plddt_mean_h = round(float(np.mean(pl_list)), 2)

                holo_by_cid[cid] = {
                    "holo_status": f"SCORED({len(sorted_runs)}seeds)",
                    "holo_seeds_scored": ",".join(str(t[0]) for t in sorted_runs),
                    "holo_pos_pass": h_row.get("pos_pass"),
                    "holo_stalk_packed": h_row.get("stalk_packed"),
                    "holo_intact": h_row.get("intact"),
                    "holo_n_intact": h_row.get("n_intact_samples"),
                    "holo_n_samples": h_row.get("n_samples_inspected"),
                    "holo_best_seed": h_row.get("best_seed"),
                    "holo_best_sample": h_row.get("best_sample"),
                    "holo_ranking_score": h_row.get("ranking_score"),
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
                }
    finally:
        if owned_relaxer is not None:
            owned_relaxer.close()

    all_cids = sorted(set(apo1x_by_cid) | set(apo3x_by_cid) | set(holo_by_cid))
    merged: list[dict[str, Any]] = []
    for cid in all_cids:
        row: dict[str, Any] = {"cand_id": cid}
        row.update(apo1x_by_cid.get(cid, {}))
        row.update(apo3x_by_cid.get(cid, {}))
        if cid in holo_by_cid:
            row.update(holo_by_cid[cid])
        else:
            row["holo_status"] = "PENDING_OR_MISSING"
        arm2_ok, arm2_reasons = _evaluate_arm2_gate(row)
        row["arm2_pass"] = arm2_ok
        row["arm2_reject_reasons"] = arm2_reasons
        merged.append(row)

    merged.sort(
        key=lambda r: (
            0 if r.get("arm2_pass") else 1,
            -(int(r.get("holo_n_gal") or 0)),
            int(r.get("holo_core_fuc") if r.get("holo_core_fuc") not in (None, "") else 99),
            float(r["holo_tip_splay_A"]) if r.get("holo_tip_splay_A") not in (None, "") else 99.9,
            float(r["holo_stalk_com_dist_max_A"])
            if r.get("holo_stalk_com_dist_max_A") not in (None, "")
            else 99.9,
            str(r["cand_id"]),
        )
    )
    for rk, r in enumerate(merged, start=1):
        r["rank"] = rk

    rendered_pses: list[str] = []
    if render_pse:
        rendered_pses = _render_arm2_holo_pses(
            rows=merged, out_dir=out_dir, pse_dest_dir=pse_dest_dir, pymol_py=pymol_py
        )

    summary_tsv = out_dir / "stage2_summary.tsv"
    summary_json = out_dir / "stage2_summary.json"
    _write_tsv(summary_tsv, merged, ARM2_SUMMARY_FIELDS)

    pass_ids = [r["cand_id"] for r in merged if r.get("arm2_pass")]
    payload = {
        "scored_utc": _utc_now(),
        "out_dir": str(out_dir),
        "n_constructs": len(merged),
        "n_apo1x_scored": len(apo1x_by_cid),
        "n_apo3x_scored": len(apo3x_by_cid),
        "n_holo_scored": len(holo_by_cid),
        "n_arm2_pass": len(pass_ids),
        "arm2_pass_cand_ids": pass_ids,
        "rendered_pses": rendered_pses,
        "summary_tsv": str(summary_tsv),
        "rows": merged,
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
    """Sync Arm 2 scripts + Colab outputs to `work`, score & render on `work`, and pull back to `<CONTROL_HOST>`."""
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
            str(GLYCO_SCRIPTS_DIR / "score_wt_gal3c_trimer_s1.py"),
            str(GLYCO_SCRIPTS_DIR / "run_wt_gal3c_trimer_s1.py"),
            str(GLYCO_SCRIPTS_DIR / "score_optA_holo_a3g3f.py"),
            str(GLYCO_SCRIPTS_DIR / "score_fixed_head_stage2.py"),
            str(GLYCO_SCRIPTS_DIR / "score_mini_gal3_v2_stage2.py"),
            f"{work_host}:{work_repo}/glyco_binders/scripts/",
        ],
        check=True,
    )
    sync_items = [
        p
        for p in (
            out_dir / "af3_out_colab",
            out_dir / "colab_shards",
            out_dir / "af3_ready",
            out_dir / "summary.tsv",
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
        f"glyco_binders/scripts/score_wt_gal3c_trimer_s1.py "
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
    ap = argparse.ArgumentParser(description="Score Arm 2 WT Gal-3C Strategy 1 AF3 outputs (`--relax`).")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--wt-ref-cif", type=Path, default=DEFAULT_WT_REF_CIF)
    ap.add_argument("--full-bare-cif", type=Path, default=None)
    ap.add_argument("--pse-dest-dir", type=Path, default=DEFAULT_PSE_DEST_DIR)
    ap.add_argument("--pymol-python", type=Path, default=DEFAULT_PYMOL_PYTHON)
    ap.add_argument("--relax", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--render-pse", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--remote-work", action="store_true")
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

    res = score_wt_gal3c_trimer_s1_all(
        out_dir=args.out_dir,
        wt_ref_cif=args.wt_ref_cif,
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
