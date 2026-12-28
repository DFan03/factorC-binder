#!/usr/bin/env python3
"""Score Strategy 2 (`CP-104_S3S4`) Stage-2 (`cctri4h` & `hbnet5h`) Apo 3x and Holo AF3 shards.

Runs on `work` (via `--remote-work`) or in mocked unit tests:
  1. Scores all completed Strategy 2 CP Apo 3x predictions under
     `stage2_s2_cp_af3_out_colab/fht_s2_stage2_apo3x_*/val_af3/*_apo_3x_s*` with `--relax`.
  2. Scores all completed Strategy 2 CP Holo predictions under
     `stage2_s2_cp_af3_out_colab/fht_s2_stage2_holo_*/val_af3/*_pos_n624_a3g3f_s*` with `--relax`
     (passing reference `104_m01` segments `[(1, 27), (29, 80)]` to `HEAD_POSE_DRIFT` so circularly
     permuted `D29..A80 + turn + S1..G27` matches the bound reference head coordinates).
  3. Writes summary to `glyco_binders/runs/fixed_head_trimer_rfd4/stage2_s2_cp_summary.tsv` (and `.json`).
  4. Renders any completed Strategy 2 CP Stage-2 Holo `.pse`s cumulatively to
     `glyco_binders/results/stage2_s2_cp_af3_trimers_2026-12-01/` on `<CONTROL_HOST>`.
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
DEFAULT_PSE_DEST_DIR: Path = REPO_ROOT / "glyco_binders" / "results" / "stage2_s2_cp_af3_trimers_2026-12-01"
DEFAULT_PYMOL_PYTHON: Path = Path("<DATA_ROOT>/miniforge3/envs/pymol/bin/python")

# Reference (`w16b_wt_16a_104_m01_h7_cctri`) 1-based head segments for CP alignment:
# `S1..G27` (1..27) and `D29..A80` (29..80).
CP_REF_HEAD_RANGES_1BASED: tuple[tuple[int, int], ...] = ((1, 27), (29, 80))

APO3X_CP_RE = re.compile(r"^(?P<cand_id>.+)_apo_3x_s(?P<seed>\d+)$")
HOLO_CP_RE = re.compile(r"^(?P<cand_id>.+)_pos_n624_a3g3f_s(?P<seed>\d+)$")

STAGE2_S2_CP_FIELDS: tuple[str, ...] = (
    "cand_id",
    "base_cand_id",
    "stalk_id",
    "stalk_short",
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
    "apo3x_head_plddt_min",
    "apo3x_head_plddt_mean",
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


def _load_s2_cp_manifest(out_dir: Path) -> dict[str, dict[str, Any]]:
    mpath = out_dir / "stage2_s2_cp_enqueue_manifest.json"
    if not mpath.is_file():
        return {}
    data = json.loads(mpath.read_text(encoding="utf-8"))
    by_id: dict[str, dict[str, Any]] = {}
    for item in data.get("constructs") or []:
        cid = str(item.get("cand_id") or "").strip()
        if cid:
            by_id[cid] = dict(item)
    return by_id


def resolve_cp_construct_meta(
    cand_id: str,
    seq: str,
    manifest_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve CP (`D29..A80 + turn + S1..G27 + cap + stalk`) spans for `cctri4h` or `hbnet5h`."""
    s = str(seq).strip().upper()
    if manifest_meta:
        base_cid = str(manifest_meta.get("base_cand_id") or "")
        stalk_id = str(manifest_meta.get("stalk_id") or "")
        stalk_short = "hbnet5h" if ("5h" in stalk_id or cand_id.endswith("_hbnet5h")) else "cctri4h"
    elif cand_id.endswith("_hbnet5h"):
        base_cid = cand_id[: -len("_hbnet5h")]
        stalk_short = "hbnet5h"
        stalk_id = "hbnet_cctri_5h_n18"
    elif cand_id.endswith("_cctri4h"):
        base_cid = cand_id[: -len("_cctri4h")]
        stalk_short = "cctri4h"
        stalk_id = "cctri_4h"
    else:
        base_cid = cand_id
        stalk_short = "hbnet5h" if s.endswith("EIAAIKQEIAA") else "cctri4h"
        stalk_id = "hbnet_cctri_5h_n18" if stalk_short == "hbnet5h" else "cctri_4h"

    cc_len = 40 if stalk_short == "hbnet5h" else 30
    cc_start = max(0, len(s) - cc_len)

    if not s.startswith(fht.HEAD_D29_A80_SEQ):
        raise ValueError(f"{cand_id}: expected HEAD_D29_A80_SEQ prefix in CP sequence")
    s1_start = s.find(fht.HEAD_S1_G27_SEQ, len(fht.HEAD_D29_A80_SEQ))
    if s1_start < 0:
        raise ValueError(f"{cand_id}: could not locate HEAD_S1_G27_SEQ inside CP sequence")
    s1_end = s1_start + len(fht.HEAD_S1_G27_SEQ)

    head_spans = [(0, 52), (s1_start, s1_end)]
    new_spans: list[tuple[int, int]] = []
    if s1_start > 52:
        new_spans.append((52, s1_start))
    if cc_start > s1_end:
        new_spans.append((s1_end, cc_start))

    head_idx: list[int] = []
    for lo, hi in head_spans:
        head_idx.extend(range(lo, hi))

    return {
        "cand_id": cand_id,
        "base_cand_id": base_cid,
        "stalk_id": stalk_id,
        "stalk_short": stalk_short,
        "subunit_len": len(s),
        "sequence": s,
        "cc_start_idx0": cc_start,
        "cc_len": cc_len,
        "cc_idx": list(range(cc_start, cc_start + cc_len)),
        "head_spans_0based": head_spans,
        "new_spans_0based": new_spans,
        "head_idx": head_idx,
        "s1_start_idx0": s1_start,
        "s1_end_idx0": s1_end,
    }


def _compute_cp_head_ca_rmsd_max(
    ch_list: Sequence[structure.ChainAtoms],
    *,
    s1_start_idx0: int,
    s1_end_idx0: int,
    ref_b_head_ca: np.ndarray | None,
) -> float | str:
    """Compare CP head CA (`S1..G27` + `D29..A80`) against `w16b` `104_m01` reference (`[0:27]` + `[28:80]`)."""
    if ref_b_head_ca is None or len(ref_b_head_ca) < 80:
        return ""
    ref_cp = np.concatenate([ref_b_head_ca[28:80], ref_b_head_ca[0:27]], axis=0)
    rmsds: list[float] = []
    for ch in ch_list:
        ca_all = ch.ca_coords()
        if len(ca_all) < s1_end_idx0:
            continue
        p_cp = np.concatenate([ca_all[0:52], ca_all[s1_start_idx0:s1_end_idx0]], axis=0)
        if len(p_cp) == len(ref_cp):
            rot, mc, tc = structure.kabsch_align(p_cp, ref_cp)
            aligned = (p_cp - mc) @ rot + tc
            rmsds.append(float(np.sqrt(np.mean(np.sum((aligned - ref_cp) ** 2, axis=-1)))))
    return round(max(rmsds), 3) if rmsds else ""


def score_apo3x_cp_job(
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
    """Score one completed Strategy 2 CP Stage-2 Apo 3x prediction directory."""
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
    seq_a = str((manifest_meta or {}).get("sequence") or "").strip().upper()
    if not seq_a:
        seq_a = opta_sc._extract_chain_seq1(ch_list[0])
    meta = resolve_cp_construct_meta(cand_id, seq_a, manifest_meta=manifest_meta)

    cc_start = int(meta["cc_start_idx0"])
    cc_len = int(meta["cc_len"])
    cc_idx = meta["cc_idx"]
    head_idx = meta["head_idx"]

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
    head_plddts = [
        s2_fht._extract_chain_ca_plddts_from_conf(raw_cif_path, cid, head_idx, conf) for cid in chains
    ]
    diag_orient = s2_mg3._compute_stalk_orientation_diag(
        cif_path, cc_start_idx0=cc_start, cc_len=cc_len, chain_ids=chains
    )
    inter_clashes_18A = opta_sc.compute_interchain_severe_clashes(cif_path, binder_chains=chains, cutoff_A=1.8)
    head_ca_rmsd_max = _compute_cp_head_ca_rmsd_max(
        ch_list,
        s1_start_idx0=int(meta["s1_start_idx0"]),
        s1_end_idx0=int(meta["s1_end_idx0"]),
        ref_b_head_ca=ref_b_head_ca,
    )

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
        "apo3x_head_plddt_min": round(float(min(head_plddts)), 2),
        "apo3x_head_plddt_mean": round(float(np.mean(head_plddts)), 2),
        "apo3x_stalk_orientation": diag_orient["stalk_orientation_obs"],
        "apo3x_head_ca_rmsd_max_A": head_ca_rmsd_max,
        "apo3x_inter_clashes_18A": int(inter_clashes_18A),
        "apo3x_cif": str(cif_path),
    }


def _resolve_holo_cp_af3_json(out_dir: Path, shard_id: str, job_name: str) -> Path:
    for p in (
        out_dir / "af3_ready" / "stage2_s2_cp_4h_5h" / "holo_n624_a3g3f" / f"{job_name}.json",
        out_dir / "stage2_s2_cp_shards" / shard_id / f"{job_name}.json",
    ):
        if p.exists():
            return p
    return out_dir / "stage2_s2_cp_shards" / shard_id / f"{job_name}.json"


def _render_s2_cp_holo_pses(
    *,
    holo_rows_by_cid: Mapping[str, Mapping[str, Any]],
    out_dir: Path,
    pse_dest_dir: Path,
    pymol_py: Path = DEFAULT_PYMOL_PYTHON,
) -> list[str]:
    """Render PyMOL `.pse` files cumulatively for ALL completed Strategy 2 CP Stage-2 Holo models."""
    specs: list[dict[str, Any]] = []
    pse_work_dir = out_dir / "stage2_s2_cp_pse_rendered"
    pse_work_dir.mkdir(parents=True, exist_ok=True)
    pse_dest_dir.mkdir(parents=True, exist_ok=True)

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
            fname = f"stage2_s2_cp_holo_{cid}_s{int(seed_val)}.pse"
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

    spec_path = pse_work_dir / "stage2_s2_cp_render_specs.json"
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
    cmd.select("fixed_cp_heads", head_sel)
    cmd.show("cartoon", "fixed_cp_heads")
    cmd.color("marine", "fixed_cp_heads")

    cc_lo, cc_hi = sp["cc_range_1based"]
    cmd.select("stalk_cc", f"({bchains}) and resi {cc_lo}-{cc_hi}")
    cmd.show("cartoon", "stalk_cc")
    cmd.color("aquamarine", "stalk_cc")

    if sp["new_ranges_1based"]:
        new_sel = f"({bchains}) and (" + " or ".join(f"resi {lo}-{hi}" for lo, hi in sp["new_ranges_1based"]) + ")"
        cmd.select("cp_turn_cap", new_sel)
        cmd.show("cartoon", "cp_turn_cap")
        cmd.show("sticks", "cp_turn_cap and not name O")
        cmd.color("magenta", "cp_turn_cap")

    cmd.deselect()
    cmd.orient("all")
    cmd.zoom("all", 3.0)
    cmd.save(sp["pse_work"])
    print("RENDERED_PSE", sp["pse_work"], flush=True)
"""
    script_path = pse_work_dir / "_render_stage2_s2_cp_pse.py"
    script_path.write_text(pymol_code.lstrip(), encoding="utf-8")
    proc = subprocess.run([str(pymol_py), str(script_path), str(spec_path)], text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"PyMOL stage2 s2 CP rendering failed:\n{proc.stdout}\n{proc.stderr}")

    rendered: list[str] = []
    for sp in specs:
        shutil.copy2(sp["pse_work"], sp["pse_dest"])
        rendered.append(str(sp["pse_dest"]))
    return rendered


def score_stage2_s2_cp_all(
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
    """Score all completed Strategy 2 CP Stage-2 shards and write `stage2_s2_cp_summary.tsv`."""
    out_dir = Path(out_dir)
    colab_root = Path(out_colab_dir) if out_colab_dir is not None else (out_dir / "stage2_s2_cp_af3_out_colab")
    manifest_by_cid = _load_s2_cp_manifest(out_dir)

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
        for shard_dir in sorted(colab_root.glob("fht_s2_stage2_apo3x_*")):
            val_dir = shard_dir / "val_af3"
            if not val_dir.is_dir():
                continue
            for pdir in sorted(val_dir.iterdir()):
                if not pdir.is_dir():
                    continue
                m = APO3X_CP_RE.match(pdir.name)
                if not m or not w16b._is_af3_job_complete(pdir, num_samples=1):
                    continue
                cid = str(m.group("cand_id"))
                seed = int(m.group("seed"))
                apo3x_by_cid[cid] = score_apo3x_cp_job(
                    cand_id=cid,
                    seed=seed,
                    shard_id=shard_dir.name,
                    pred_dir=pdir,
                    ref_b_head_ca=ref_b_head_ca,
                    manifest_meta=manifest_by_cid.get(cid),
                    relax=relax,
                    relaxer=owned_relaxer,
                )

        # 2. Score any completed Holo shards
        holo_jobs_by_cid: dict[str, list[tuple[int, Path, Path]]] = {}
        for shard_dir in sorted(colab_root.glob("fht_s2_stage2_holo_*")):
            val_dir = shard_dir / "val_af3"
            if not val_dir.is_dir():
                continue
            for pdir in sorted(val_dir.iterdir()):
                if not pdir.is_dir():
                    continue
                m = HOLO_CP_RE.match(pdir.name)
                if not m or not w16b._is_af3_job_complete(pdir, num_samples=1):
                    continue
                cid = str(m.group("cand_id"))
                seed = int(m.group("seed"))
                jp = _resolve_holo_cp_af3_json(out_dir, shard_dir.name, pdir.name)
                if jp.exists():
                    holo_jobs_by_cid.setdefault(cid, []).append((seed, pdir, jp))

        if not apo3x_by_cid and not holo_jobs_by_cid:
            raise FileNotFoundError(f"No completed Strategy 2 CP Stage-2 outputs found under {colab_root}")

        holo_summary_by_cid: dict[str, dict[str, Any]] = {}
        if holo_jobs_by_cid:
            fb_cif = w14.resolve_full_bare_cif(full_bare_cif)
            fb_map = structure.load_full_bare_steric_map(fb_cif, exclude_ranges=((549, 726),))
            for cid, seed_runs in sorted(holo_jobs_by_cid.items()):
                sorted_runs = sorted(seed_runs, key=lambda t: t[0])
                meta = apo3x_by_cid.get(cid)
                if meta is None:
                    m_item = manifest_by_cid.get(cid)
                    seq_h = str((m_item or {}).get("sequence") or "").strip().upper()
                    if not seq_h:
                        raw_j = json.loads(sorted_runs[0][2].read_text(encoding="utf-8"))
                        seq_h = str(raw_j["sequences"][1]["protein"]["sequence"]).strip().upper()
                    meta = resolve_cp_construct_meta(cid, seq_h, manifest_meta=m_item)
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
                    # Reference `w16b` residue ranges for CP segments (`S1..G27` + `D29..A80`)
                    "head_res_ranges_1based": list(CP_REF_HEAD_RANGES_1BASED),
                }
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

    # 3. Render PyMOL .pse files cumulatively for any completed Holo structures
    rendered_pses: list[str] = []
    if render_pse and holo_summary_by_cid:
        rendered_pses = _render_s2_cp_holo_pses(
            holo_rows_by_cid=holo_summary_by_cid,
            out_dir=out_dir,
            pse_dest_dir=pse_dest_dir,
            pymol_py=pymol_py,
        )

    # 4. Merge rows
    all_cids = sorted(set(apo3x_by_cid.keys()) | set(holo_summary_by_cid.keys()))
    merged_rows: list[dict[str, Any]] = []
    for cid in all_cids:
        ar = apo3x_by_cid.get(cid)
        hr = holo_summary_by_cid.get(cid)
        row: dict[str, Any] = {}
        if ar is not None:
            row.update({k: ar.get(k) for k in STAGE2_S2_CP_FIELDS if k in ar})
        else:
            m_item = manifest_by_cid.get(cid, {})
            row.update(
                {
                    "cand_id": cid,
                    "base_cand_id": m_item.get("base_cand_id", ""),
                    "stalk_id": m_item.get("stalk_id", ""),
                    "stalk_short": "hbnet5h" if cid.endswith("_hbnet5h") else "cctri4h",
                    "subunit_len": m_item.get("subunit_len", ""),
                }
            )
        if hr is not None:
            row.update({k: v for k, v in hr.items() if k in STAGE2_S2_CP_FIELDS})
        else:
            row["holo_status"] = "PENDING_OR_RUNNING"
        merged_rows.append(row)

    merged_rows.sort(
        key=lambda r: (
            0 if str(r.get("holo_status") or "").startswith("SCORED") else 1,
            float(r["apo3x_stalk_mean_pae_max_A"]) if r.get("apo3x_stalk_mean_pae_max_A") not in (None, "") else 99.9,
            float(r["apo3x_tip_splay_A"]) if r.get("apo3x_tip_splay_A") not in (None, "") else 99.9,
            str(r["cand_id"]),
        )
    )

    summary_tsv = out_dir / "stage2_s2_cp_summary.tsv"
    summary_json = out_dir / "stage2_s2_cp_summary.json"
    _write_tsv(summary_tsv, merged_rows, STAGE2_S2_CP_FIELDS)
    payload = {
        "scored_utc": _utc_now(),
        "out_dir": str(out_dir),
        "n_constructs": len(merged_rows),
        "n_apo3x_scored": len(apo3x_by_cid),
        "n_holo_scored": len(holo_summary_by_cid),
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
    """Sync S2 CP scripts + Colab outputs to `work`, score & render on `work`, and pull back to `<CONTROL_HOST>`."""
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
            str(GLYCO_SCRIPTS_DIR / "score_fixed_head_stage2_s2_cp.py"),
            str(GLYCO_SCRIPTS_DIR / "score_mini_gal3_v2_stage2.py"),
            f"{work_host}:{work_repo}/glyco_binders/scripts/",
        ],
        check=True,
    )
    sync_items = [
        p
        for p in (
            out_dir / "stage2_s2_cp_enqueue_manifest.json",
            out_dir / "stage2_s2_cp_af3_out_colab",
            out_dir / "stage2_s2_cp_shards",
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
        f"glyco_binders/scripts/score_fixed_head_stage2_s2_cp.py "
        f"--out-dir {work_out} --pse-dest-dir {work_pse} {relax_flag} {render_flag}"
    )
    proc = subprocess.run(["ssh", work_host, remote_cmd], text=True, capture_output=True, check=True)
    remote_res = json.loads(proc.stdout)
    pse_dest_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "rsync",
            "-a",
            f"{work_host}:{work_out}/stage2_s2_cp_summary.tsv",
            f"{work_host}:{work_out}/stage2_s2_cp_summary.json",
            f"{out_dir}/",
        ],
        check=True,
    )
    if remote_res.get("rendered_pses"):
        subprocess.run(
            ["rsync", "-a", f"{work_host}:{work_pse}/", f"{pse_dest_dir}/"],
            check=True,
        )
    return remote_res


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score Strategy 2 CP Stage-2 Apo 3x & Holo AF3 trimers.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--out-colab-dir", type=Path, default=None)
    ap.add_argument("--ref-cif", type=Path, default=DEFAULT_REF_CIF)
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

    res = score_stage2_s2_cp_all(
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
