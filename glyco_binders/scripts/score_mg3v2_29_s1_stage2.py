#!/usr/bin/env python3
"""Score Strategy 1 Fixed-Head `29_l1_1_sol01` Stage 2 (`Apo 3x`, `Apo 2x`, `Holo Sushi4+A3G3F`) on `work`.

Scores all completed `mg3v2_29_s1_s2_{apo3x,apo2x,holo_s101,holo_s202}_s01..02` shards under
`glyco_binders/runs/mg3v2_29_fixed_head_s1/stage2_s1_elbow/stage2_af3_out_colab` with `--relax`,
writes `glyco_binders/runs/mg3v2_29_fixed_head_s1/stage2_summary.tsv` (and `.json`), renders any
clean intact passing Holo `.pse`s into `glyco_binders/results/mg3v2_29_s1_stage2_2026-12-02/` on
`<CONTROL_HOST>` (no Mac rsync), and if ANY construct passes strict Cluster-3 gates, enqueues the #1
Cluster 3 Rep (`100 ns` MD, `priority_score=380`, `gpu_waterfall=["G4"]`, `--early-stop` ON).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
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
import run_mg3v2_29_fixed_head_s1 as r29  # noqa: E402
import run_mini_gal3_v2 as mg3v2  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402
import run_wave16b_16a_homotrimer_multiseed as w16b  # noqa: E402
import score_fixed_head_stage2 as s2_fht  # noqa: E402
import score_mg3v2_29_stage2 as s2_29  # noqa: E402
import score_mg3v2_stage1b_holo3x as s1b_mg3  # noqa: E402
import score_mini_gal3_v2_stage2 as s2_mg3  # noqa: E402
import score_optA_holo_a3g3f as opta_sc  # noqa: E402
import wave14_gal_triad_geometry as w14  # noqa: E402

DEFAULT_OUT_DIR: Path = r29.DEFAULT_OUT_DIR
DEFAULT_STAGE2_DIR: Path = DEFAULT_OUT_DIR / "stage2_s1_elbow"
DEFAULT_SUMMARY_TSV: Path = DEFAULT_OUT_DIR / "stage2_summary.tsv"
DEFAULT_PSE_DEST_DIR: Path = REPO_ROOT / "glyco_binders" / "results" / "mg3v2_29_s1_stage2_2026-12-02"
DEFAULT_QUEUE_DIR: Path = r29.DEFAULT_QUEUE_DIR
DEFAULT_FULL_BARE_LINUXBOX: Path = s2_29.DEFAULT_FULL_BARE_LINUXBOX
DEFAULT_REF_CIF: Path = fht.DEFAULT_REF_CIF
DEFAULT_PYMOL_PYTHON: Path = s2_29.DEFAULT_PYMOL_PYTHON

HEAD_29_LEN: int = len(r29.HEAD_29_SEQ)

APO3X_RE = re.compile(r"^(?P<cand_id>.+)_apo_3x_s(?P<seed>\d+)$")
APO2X_RE = re.compile(r"^(?P<cand_id>.+)_apo_2x_s(?P<seed>\d+)$")
HOLO_RE = re.compile(r"^(?P<cand_id>.+)_pos_n624_a3g3f_s(?P<seed>\d+)$")

STAGE2_S1_29_FIELDS: tuple[str, ...] = (
    "cand_id",
    "base_cand_id",
    "head_id",
    "elbow_len",
    "elbow_seq",
    "stalk_short",
    "stalk_id",
    "subunit_len",
    "cluster3_pass",
    "holo_gate_pass",
    "cluster3_reject_reasons",
    "apo3x_seed",
    "apo3x_tip_splay_A",
    "apo3x_stalk_com_dist_max_A",
    "apo3x_stalk_com_dist_mean_A",
    "apo3x_c3_perm_rmsd_A",
    "apo3x_stalk_c3_perm_rmsd_A",
    "apo3x_stalk_mean_pae_max_A",
    "apo3x_stalk_mean_pae_A",
    "apo3x_stalk_plddt_min",
    "apo3x_stalk_plddt_mean",
    "apo3x_head_plddt_min",
    "apo3x_head_plddt_mean",
    "apo3x_stalk_ipsae_min",
    "apo3x_stalk_ipsae_pae",
    "apo3x_iptm",
    "apo3x_ptm",
    "apo3x_ranking_score",
    "apo3x_stalk_orientation",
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
    "holo_stalk_com_dist_max_A",
    "holo_stalk_com_dist_mean_A",
    "holo_c3_perm_rmsd_A",
    "holo_stalk_mean_pae_max_A",
    "holo_stalk_plddt_min",
    "holo_stalk_plddt_mean",
    "holo_stalk_ipsae_min",
    "holo_stalk_ipsae_pae",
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
    "holo_selected_cif",
    "holo_af3_json",
)


def resolve_s1_construct_meta(
    cand_id: str,
    seq: str,
    manifest_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve `29_l1_1_sol01` core (`118 aa`), Strategy 1 `H3` elbow, and `5h/6h` stalk spans."""
    s = str(seq).strip().upper()
    if manifest_meta:
        base_cid = str(manifest_meta.get("base_cand_id") or "")
        stalk_short = str(
            manifest_meta.get("stalk_short") or ("hbnet5h" if cand_id.endswith("_hbnet5h") else "mcmc6h")
        )
        stalk_id = str(
            manifest_meta.get("stalk_id")
            or ("hbnet_cctri_5h_n18" if stalk_short == "hbnet5h" else "cctri6h_mcmc1")
        )
        stalk_len = int(manifest_meta.get("stalk_len") or (40 if stalk_short == "hbnet5h" else 47))
        sub_len = int(manifest_meta.get("subunit_len") or len(s))
        head_elbow_len = int(manifest_meta.get("head_elbow_len") or max(HEAD_29_LEN, sub_len - stalk_len))
    else:
        if cand_id.endswith("_hbnet5h"):
            base_cid = cand_id[: -len("_hbnet5h")]
            stalk_short = "hbnet5h"
            stalk_id = "hbnet_cctri_5h_n18"
            stalk_len = 40
        elif cand_id.endswith("_mcmc6h"):
            base_cid = cand_id[: -len("_mcmc6h")]
            stalk_short = "mcmc6h"
            stalk_id = "cctri6h_mcmc1"
            stalk_len = 47
        else:
            base_cid = cand_id
            stalk_short = "mcmc6h"
            stalk_id = "cctri6h_mcmc1"
            stalk_len = 47
        sub_len = len(s)
        head_elbow_len = max(HEAD_29_LEN, sub_len - stalk_len)

    if not base_cid:
        base_cid = re.sub(r"_(?:hbnet5h|mcmc6h)$", "", cand_id)

    meta_v2 = mg3v2.verify_v2_wt_motif_in_seq(s, label=cand_id)
    s36_idx0 = int(meta_v2["s36_start_idx0"])
    cc_start = int(head_elbow_len)
    cc_len = int(stalk_len)
    elbow_len = max(0, cc_start - HEAD_29_LEN)
    elbow_seq = s[HEAD_29_LEN:cc_start]

    return {
        "cand_id": cand_id,
        "base_cand_id": base_cid,
        "head_id": r29.HEAD_29_ID,
        "elbow_len": elbow_len,
        "elbow_seq": elbow_seq,
        "stalk_short": stalk_short,
        "stalk_id": stalk_id,
        "stalk_len": cc_len,
        "subunit_len": sub_len,
        "sequence": s,
        "s36_start_idx0": s36_idx0,
        "s36_span_0based": (s36_idx0, s36_idx0 + mg3v2.GAL3_V2_LEN),
        "head_span_0based": (0, HEAD_29_LEN),
        "elbow_span_0based": (HEAD_29_LEN, cc_start),
        "cc_start_idx0": cc_start,
        "cc_len": cc_len,
        "cc_idx": list(range(cc_start, cc_start + cc_len)),
        "head_idx": list(range(0, HEAD_29_LEN)),
    }


def _resolve_holo_af3_json(stage2_dir: Path, shard_id: str, job_name: str, pred_dir: Path) -> Path:
    for p in (
        stage2_dir / "stage2_shards" / shard_id / f"{job_name}.json",
        stage2_dir / "af3_holo_s101_inputs" / f"{job_name}.json",
        stage2_dir / "af3_holo_s202_inputs" / f"{job_name}.json",
        pred_dir / f"{job_name}_data.json",
    ):
        if p.exists():
            return p
    return stage2_dir / "stage2_shards" / shard_id / f"{job_name}.json"


def score_apo3x_s1_job(
    *,
    cand_id: str,
    seed: int,
    shard_id: str,
    pred_dir: Path,
    manifest_meta: Mapping[str, Any] | None = None,
    relax: bool = True,
    relaxer: rbs.PreScoreRelaxer | None = None,
) -> dict[str, Any]:
    """Score one completed `mg3v2_29_s1_s2_apo3x` prediction directory."""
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
    meta = resolve_s1_construct_meta(cand_id, seq_a, manifest_meta=manifest_meta)

    cc_start = int(meta["cc_start_idx0"])
    cc_len = int(meta["cc_len"])
    cc_idx = meta["cc_idx"]
    head_idx = meta["head_idx"]

    geom = mg3v2._fit_c3_axis_and_radii(ch_list, cc_start_idx0=cc_start, cc_len=cc_len)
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

    return {
        **meta,
        "apo3x_seed": int(seed),
        "apo3x_shard_id": shard_id,
        "apo3x_ranking_score": round(float(summ.get("ranking_score") or 0.0), 4),
        "apo3x_ptm": round(float(summ.get("ptm") or 0.0), 4),
        "apo3x_iptm": round(float(summ.get("iptm") or 0.0), 4),
        "apo3x_tip_splay_A": round(float(geom["tip_splay_A"]), 3),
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
        "apo3x_inter_clashes_18A": int(inter_clashes_18A),
        "apo3x_cif": str(cif_path),
    }


def evaluate_holo_passing_gate(
    row: Mapping[str, Any],
    gates: Mapping[str, float] = s2_29.CLUSTER3_GATES,
) -> tuple[bool, str]:
    """Evaluate strict Holo passing criteria (`n_intact>=3`, `3/3` Gal, `0` core-Fuc/bare clash, `tip_splay<=0.5`, `stalk_com<=12`)."""
    reasons: list[str] = []
    holo_status = str(row.get("holo_status") or "")
    if not holo_status.startswith("SCORED"):
        return False, f"holo_status={holo_status or 'MISSING'}"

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
    h_com = (
        float(row["holo_stalk_com_dist_max_A"])
        if row.get("holo_stalk_com_dist_max_A") not in (None, "")
        else 99.9
    )
    if h_com > float(gates["holo_stalk_com_max_A"]):
        reasons.append(f"holo_stalk_com_max={h_com:.2f}>{gates['holo_stalk_com_max_A']}")
    return len(reasons) == 0, "; ".join(reasons)


def _render_s1_passing_holo_pses(
    *,
    holo_rows_by_cid: Mapping[str, Mapping[str, Any]],
    stage2_dir: Path,
    pse_dest_dir: Path,
    pymol_py: Path = DEFAULT_PYMOL_PYTHON,
) -> list[str]:
    """Render PyMOL `.pse` files strictly for clean intact passing Holo `mg3v2_29_s1_s2` constructs."""
    specs: list[dict[str, Any]] = []
    pse_work_dir = Path(stage2_dir) / "stage2_pse_rendered"
    pse_work_dir.mkdir(parents=True, exist_ok=True)
    pse_dest_dir = Path(pse_dest_dir)
    pse_dest_dir.mkdir(parents=True, exist_ok=True)

    for cid, hr in sorted(holo_rows_by_cid.items()):
        if not bool(hr.get("holo_gate_pass")):
            continue
        clean_cifs = dict(hr.get("clean_intact_seed_cifs") or {})
        for seed_val, cif_p in sorted(clean_cifs.items()):
            if not cif_p or not Path(cif_p).exists():
                continue
            head_s, head_e = hr["head_span_0based"]
            s36_s, s36_e = hr["s36_span_0based"]
            elb_s, elb_e = hr["elbow_span_0based"]
            cc_s, cc_e = hr["cc_span_0based"]
            fname = f"mg3v2_29_s1_s2_holo_{cid}_s{int(seed_val)}.pse"
            specs.append(
                {
                    "cand_id": cid,
                    "seed": int(seed_val),
                    "cif_path": str(cif_p),
                    "pse_work": str(pse_work_dir / fname),
                    "pse_dest": str(pse_dest_dir / fname),
                    "head_range_1based": (int(head_s) + 1, int(head_e)),
                    "s36_range_1based": (int(s36_s) + 1, int(s36_e)),
                    "elbow_range_1based": (int(elb_s) + 1, int(elb_e)) if elb_e > elb_s else None,
                    "cc_range_1based": (int(cc_s) + 1, int(cc_e)),
                }
            )

    if not specs:
        return []
    if not Path(pymol_py).exists():
        raise FileNotFoundError(f"PyMOL python not found at {pymol_py}")

    spec_path = pse_work_dir / "stage2_29_s1_render_specs.json"
    s2_29._write_json(spec_path, specs)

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

    h_lo, h_hi = sp["head_range_1based"]
    cmd.select("mg3v2_head", f"({bchains}) and resi {h_lo}-{h_hi}")
    cmd.show("cartoon", "mg3v2_head")
    cmd.color("teal", "mg3v2_head")

    s_lo, s_hi = sp["s36_range_1based"]
    cmd.select("wt_s36_motif", f"({bchains}) and resi {s_lo}-{s_hi}")
    cmd.color("marine", "wt_s36_motif")
    cmd.show("sticks", "wt_s36_motif and resn TRP and sidechain")

    cc_lo, cc_hi = sp["cc_range_1based"]
    cmd.select("stalk_cc", f"({bchains}) and resi {cc_lo}-{cc_hi}")
    cmd.show("cartoon", "stalk_cc")
    cmd.color("aquamarine", "stalk_cc")

    if sp.get("elbow_range_1based"):
        e_lo, e_hi = sp["elbow_range_1based"]
        cmd.select("h3_elbow", f"({bchains}) and resi {e_lo}-{e_hi}")
        cmd.show("cartoon", "h3_elbow")
        cmd.show("sticks", "h3_elbow and not name O")
        cmd.color("magenta", "h3_elbow")

    cmd.deselect()
    cmd.orient("all")
    cmd.zoom("all", 3.0)
    cmd.save(sp["pse_work"])
    print("RENDERED_PSE", sp["pse_work"], flush=True)
"""
    script_path = pse_work_dir / "_render_stage2_29_s1_pse.py"
    script_path.write_text(pymol_code.lstrip(), encoding="utf-8")
    proc = subprocess.run([str(pymol_py), str(script_path), str(spec_path)], text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"PyMOL Stage 2 S1 29_l1_1_sol01 rendering failed:\n{proc.stdout}\n{proc.stderr}")

    rendered: list[str] = []
    for sp in specs:
        shutil.copy2(sp["pse_work"], sp["pse_dest"])
        rendered.append(str(sp["pse_dest"]))
    return rendered


def pick_top_cluster3_rep(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Select the SINGLE #1 Cluster-3 representative among passing rows."""
    passing = [dict(r) for r in rows if bool(r.get("cluster3_pass"))]
    if not passing:
        return None
    passing.sort(
        key=lambda r: (
            0 if bool(r.get("holo_pass")) else 1,
            0 if bool(r.get("trimer_gt_dimer")) else 1,
            float(r["holo_stalk_mean_pae_max_A"]) if r.get("holo_stalk_mean_pae_max_A") not in (None, "") else 99.9,
            float(r["holo_tip_splay_A"]) if r.get("holo_tip_splay_A") not in (None, "") else 99.9,
            -float(r["holo_gal_iptm"]) if r.get("holo_gal_iptm") not in (None, "") else 0.0,
            float(r["apo3x_stalk_mean_pae_max_A"]) if r.get("apo3x_stalk_mean_pae_max_A") not in (None, "") else 99.9,
            str(r["cand_id"]),
        )
    )
    return passing[0]


def score_mg3v2_29_s1_stage2_all(
    *,
    stage2_dir: Path = DEFAULT_STAGE2_DIR,
    summary_tsv: Path = DEFAULT_SUMMARY_TSV,
    out_colab_dir: Path | None = None,
    ref_cif: Path = DEFAULT_REF_CIF,
    full_bare_cif: Path | None = None,
    pse_dest_dir: Path = DEFAULT_PSE_DEST_DIR,
    pymol_py: Path = DEFAULT_PYMOL_PYTHON,
    relax: bool = True,
    render_pse: bool = True,
) -> dict[str, Any]:
    """Score all completed `mg3v2_29_s1_s2_{apo3x,apo2x,holo_s101,holo_s202}_s01..02` shards."""
    stage2_dir = Path(stage2_dir)
    summary_tsv = Path(summary_tsv)
    colab_root = Path(out_colab_dir) if out_colab_dir is not None else (stage2_dir / "stage2_af3_out_colab")
    manifest_by_cid = s2_29._load_manifest_constructs(stage2_dir)

    owned_relaxer = (
        rbs.PreScoreRelaxer(try_tmol_for_glycans=False, openmm_platform="auto", on_fail="skip")
        if relax
        else None
    )
    try:
        # 1. Score Apo 3x
        apo3x_by_cid: dict[str, dict[str, Any]] = {}
        for shard_dir in sorted(colab_root.glob("mg3v2_29_s1_s2_apo3x_*")):
            val_dir = shard_dir / "val_af3"
            if not val_dir.is_dir():
                continue
            for pdir in sorted(val_dir.iterdir()):
                if not pdir.is_dir():
                    continue
                m = APO3X_RE.match(pdir.name)
                if not m or not w16b._is_af3_job_complete(pdir, num_samples=1):
                    continue
                cid = str(m.group("cand_id"))
                seed = int(m.group("seed"))
                apo3x_by_cid[cid] = score_apo3x_s1_job(
                    cand_id=cid,
                    seed=seed,
                    shard_id=shard_dir.name,
                    pred_dir=pdir,
                    manifest_meta=manifest_by_cid.get(cid),
                    relax=relax,
                    relaxer=owned_relaxer,
                )

        # 2. Score Apo 2x
        apo2x_by_cid: dict[str, dict[str, Any]] = {}
        for shard_dir in sorted(colab_root.glob("mg3v2_29_s1_s2_apo2x_*")):
            val_dir = shard_dir / "val_af3"
            if not val_dir.is_dir():
                continue
            for pdir in sorted(val_dir.iterdir()):
                if not pdir.is_dir():
                    continue
                m = APO2X_RE.match(pdir.name)
                if not m or not w16b._is_af3_job_complete(pdir, num_samples=1):
                    continue
                cid = str(m.group("cand_id"))
                seed = int(m.group("seed"))
                apo2x_by_cid[cid] = s2_mg3.score_hd2x_prediction(
                    pdir,
                    monomer_id=cid,
                    seed=seed,
                    shard_id=shard_dir.name,
                    relax=relax,
                    relaxer=owned_relaxer,
                )

        # 3. Score Holo Sushi4+A3G3F (s101 + s202)
        holo_jobs_by_cid: dict[str, list[tuple[int, Path, Path]]] = {}
        for shard_dir in sorted(colab_root.glob("mg3v2_29_s1_s2_holo_*")):
            val_dir = shard_dir / "val_af3"
            if not val_dir.is_dir():
                continue
            for pdir in sorted(val_dir.iterdir()):
                if not pdir.is_dir():
                    continue
                m = HOLO_RE.match(pdir.name)
                if not m or not w16b._is_af3_job_complete(pdir, num_samples=1):
                    continue
                cid = str(m.group("cand_id"))
                seed = int(m.group("seed"))
                jp = _resolve_holo_af3_json(stage2_dir, shard_dir.name, pdir.name, pdir)
                if jp.exists():
                    holo_jobs_by_cid.setdefault(cid, []).append((seed, pdir, jp))

        if not apo3x_by_cid and not apo2x_by_cid and not holo_jobs_by_cid:
            raise FileNotFoundError(f"No completed mg3v2_29_s1_s2 outputs found under {colab_root}")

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
                    meta = resolve_s1_construct_meta(cid, seq_h, manifest_meta=m_item)

                sub_len = int(meta["subunit_len"])
                cc_s = int(meta["cc_start_idx0"])
                cc_len = int(meta["cc_len"])
                cand_spec = {
                    "cand_id": cid,
                    "head_id": str(meta["head_id"]),
                    "stalk_id": str(meta["stalk_id"]),
                    "topology": "head_n_stalk_c",
                    "subunit_len": sub_len,
                    "cc_start_idx0": cc_s,
                    "cc_len": cc_len,
                    "expected_orientation": "PARALLEL_C3",
                    "head_res_ranges_1based": list(s1b_mg3.MG3V2_REF_S36_SPAN_1BASED),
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
                selected_cif = str(h_det.get("selected_cif") or "")
                best_af3_json = ""

                clean_intact_seed_cifs: dict[int, str] = {}
                for s_val, pdir, jp in sorted_runs:
                    if scored_cif and int(h_row.get("best_seed") or -1) == int(s_val):
                        best_af3_json = str(jp)
                        if (
                            bool(h_row.get("intact"))
                            and int(h_row.get("n_gals_engaged") or 0) == 3
                            and int(h_row.get("core_fuc_c45") or 0) == 0
                            and int(h_row.get("full_bare_clash_3A") or 0) == 0
                            and int(h_row.get("severe_clashes_18A") or 0) == 0
                        ):
                            clean_intact_seed_cifs[int(s_val)] = scored_cif
                        continue

                    s_pooled = w16b.select_top_intact_across_seeds([(s_val, pdir, jp)], max_bond_len_A=2.2)
                    s_best = s_pooled.get("best")
                    if s_best is None:
                        continue
                    s_cif = Path(s_best["cif"])
                    if relax:
                        s_cif = Path(
                            rbs.relax_cif_before_score(s_cif, af3_json=jp, relaxer=owned_relaxer)["relaxed_cif"]
                        )
                    s_sc = w16.score_wave16_complex_state(
                        state_name="pos_n624_a3g3f",
                        struct_path=s_cif,
                        summary_json=s_best["summary"],
                        confidences_json=s_best["confidences"],
                        af3_json=s_best["af3_json"],
                        binder_chains=opta_sc.BINDER_CHAINS,
                        requires_sushi4_lock=False,
                        full_bare_map=fb_map,
                        max_bond_len_A=2.2,
                    )
                    s_sev = opta_sc.compute_interchain_severe_clashes(
                        s_cif, binder_chains=opta_sc.BINDER_CHAINS, cutoff_A=1.8
                    )
                    if (
                        bool(s_sc.get("intact", False))
                        and int(s_sc.get("n_gals_engaged", 0)) == 3
                        and int(s_sc.get("core_fuc_c45", 0)) == 0
                        and int(s_sc.get("full_bare_clash_3A", 0)) == 0
                        and int(s_sev) == 0
                    ):
                        clean_intact_seed_cifs[int(s_val)] = str(s_cif)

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

                h_dict = {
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
                    "holo_selected_cif": selected_cif,
                    "holo_af3_json": best_af3_json,
                    "clean_intact_seed_cifs": clean_intact_seed_cifs,
                    "head_span_0based": meta["head_span_0based"],
                    "s36_span_0based": meta["s36_span_0based"],
                    "elbow_span_0based": meta["elbow_span_0based"],
                    "cc_span_0based": (cc_s, cc_s + cc_len),
                }
                h_gate_ok, _ = evaluate_holo_passing_gate(h_dict)
                h_dict["holo_gate_pass"] = h_gate_ok
                holo_summary_by_cid[cid] = h_dict
    finally:
        if owned_relaxer is not None:
            owned_relaxer.close()

    rendered_pses: list[str] = []
    if render_pse and holo_summary_by_cid:
        rendered_pses = _render_s1_passing_holo_pses(
            holo_rows_by_cid=holo_summary_by_cid,
            stage2_dir=stage2_dir,
            pse_dest_dir=pse_dest_dir,
            pymol_py=pymol_py,
        )

    all_cids = sorted(
        set(manifest_by_cid.keys())
        | set(apo3x_by_cid.keys())
        | set(apo2x_by_cid.keys())
        | set(holo_summary_by_cid.keys())
    )
    merged_rows: list[dict[str, Any]] = []
    for cid in all_cids:
        ar = apo3x_by_cid.get(cid)
        hd = apo2x_by_cid.get(cid)
        hr = holo_summary_by_cid.get(cid)

        row: dict[str, Any] = {}
        if ar is not None:
            row.update({k: ar.get(k) for k in STAGE2_S1_29_FIELDS if k in ar})
        else:
            m_item = manifest_by_cid.get(cid, {})
            m_seq = str(m_item.get("sequence") or "").strip().upper()
            meta = resolve_s1_construct_meta(cid, m_seq, manifest_meta=m_item) if m_seq else {}
            row.update(
                {
                    "cand_id": cid,
                    "base_cand_id": m_item.get("base_cand_id", meta.get("base_cand_id", "")),
                    "head_id": m_item.get("head_id", r29.HEAD_29_ID),
                    "elbow_len": meta.get("elbow_len", ""),
                    "elbow_seq": meta.get("elbow_seq", ""),
                    "stalk_short": m_item.get("stalk_short", meta.get("stalk_short", "")),
                    "stalk_id": m_item.get("stalk_id", meta.get("stalk_id", "")),
                    "subunit_len": m_item.get("subunit_len", meta.get("subunit_len", "")),
                }
            )

        if hd is not None:
            d_ipsae_pae = float(hd["hd2x_ipsae_pae_only_min"])
            d_iptm = float(hd["hd2x_iptm"])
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
                }
            )
            if ar is not None:
                delta_ipsae_pae = round(float(ar["apo3x_stalk_ipsae_pae"]) - d_ipsae_pae, 4)
                delta_iptm = round(float(ar["apo3x_iptm"]) - d_iptm, 4)
                row["delta_ipsae_pae_3x_minus_2x"] = delta_ipsae_pae
                row["delta_iptm_3x_minus_2x"] = delta_iptm
                row["trimer_gt_dimer"] = bool((delta_ipsae_pae > 0.0) and (delta_iptm > 0.0))
            else:
                row["trimer_gt_dimer"] = False
        else:
            row["trimer_gt_dimer"] = False

        if hr is not None:
            row.update({k: v for k, v in hr.items() if k in STAGE2_S1_29_FIELDS})
        else:
            row["holo_status"] = "PENDING_OR_RUNNING"
            row["holo_gate_pass"] = False

        c3_ok, c3_reasons = s2_29.evaluate_cluster3_gate(row)
        row["cluster3_pass"] = c3_ok
        row["cluster3_reject_reasons"] = c3_reasons
        merged_rows.append(row)

    merged_rows.sort(
        key=lambda r: (
            0 if r["cluster3_pass"] else 1,
            0 if r.get("holo_gate_pass") else 1,
            float(r["holo_stalk_mean_pae_max_A"]) if r.get("holo_stalk_mean_pae_max_A") not in (None, "") else 99.9,
            float(r["holo_tip_splay_A"]) if r.get("holo_tip_splay_A") not in (None, "") else 99.9,
            float(r["apo3x_stalk_mean_pae_max_A"]) if r.get("apo3x_stalk_mean_pae_max_A") not in (None, "") else 99.9,
            str(r["cand_id"]),
        )
    )

    s2_29._write_tsv(summary_tsv, merged_rows, STAGE2_S1_29_FIELDS)
    cluster3_winners = [r["cand_id"] for r in merged_rows if r["cluster3_pass"]]
    holo_gate_winners = [r["cand_id"] for r in merged_rows if r.get("holo_gate_pass")]
    rep_row = pick_top_cluster3_rep(merged_rows)
    payload = {
        "scored_utc": s2_29._utc_now(),
        "stage2_dir": str(stage2_dir),
        "n_constructs": len(merged_rows),
        "n_apo3x_scored": len(apo3x_by_cid),
        "n_apo2x_scored": len(apo2x_by_cid),
        "n_holo_scored": len(holo_summary_by_cid),
        "n_holo_gate_pass": len(holo_gate_winners),
        "holo_gate_pass_cand_ids": holo_gate_winners,
        "n_cluster3_pass": len(cluster3_winners),
        "cluster3_pass_cand_ids": cluster3_winners,
        "recommended_cluster3_rep": rep_row["cand_id"] if rep_row is not None else None,
        "rendered_pses": rendered_pses,
        "summary_tsv": str(summary_tsv),
        "rows": merged_rows,
    }
    s2_29._write_json(summary_tsv.with_suffix(".json"), payload)
    return payload


def run_remote_on_work(
    *,
    stage2_dir: Path = DEFAULT_STAGE2_DIR,
    summary_tsv: Path = DEFAULT_SUMMARY_TSV,
    pse_dest_dir: Path = DEFAULT_PSE_DEST_DIR,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    relax: bool = True,
    render_pse: bool = True,
    enqueue_md: bool = True,
    work_host: str = "work",
    work_repo: str = "<DATA_ROOT>/protein-design",
) -> dict[str, Any]:
    """Sync `mg3v2_29_fixed_head_s1` Stage 2 outputs to `work`, score & render on `work`, pull back, and enqueue MD if passing."""
    stage2_dir = Path(stage2_dir).resolve()
    summary_tsv = Path(summary_tsv).resolve()
    pse_dest_dir = Path(pse_dest_dir).resolve()

    rel_s2 = stage2_dir.relative_to(REPO_ROOT)
    rel_sum = summary_tsv.relative_to(REPO_ROOT)
    rel_pse = pse_dest_dir.relative_to(REPO_ROOT)
    work_s2 = f"{work_repo}/{rel_s2}"
    work_sum = f"{work_repo}/{rel_sum}"
    work_pse = f"{work_repo}/{rel_pse}"

    subprocess.run(
        [
            "rsync",
            "-a",
            str(GLYCO_SCRIPTS_DIR / "score_optA_holo_a3g3f.py"),
            str(GLYCO_SCRIPTS_DIR / "score_fixed_head_stage2.py"),
            str(GLYCO_SCRIPTS_DIR / "score_mg3v2_stage1b_holo3x.py"),
            str(GLYCO_SCRIPTS_DIR / "score_mini_gal3_v2_stage2.py"),
            str(GLYCO_SCRIPTS_DIR / "score_mg3v2_29_stage2.py"),
            str(GLYCO_SCRIPTS_DIR / "run_mg3v2_29_fixed_head_s1.py"),
            str(GLYCO_SCRIPTS_DIR / "enqueue_mg3v2_29_stage2.py"),
            str(_THIS_FILE),
            f"{work_host}:{work_repo}/glyco_binders/scripts/",
        ],
        check=True,
    )
    sync_items = [
        p
        for p in (
            stage2_dir / "stage2_enqueue_manifest.json",
            stage2_dir / "stage2_shards",
            stage2_dir / "stage2_af3_out_colab",
        )
        if p.exists()
    ]
    subprocess.run(
        ["ssh", work_host, f"mkdir -p {work_s2} {Path(work_sum).parent} {work_pse}"],
        check=True,
    )
    subprocess.run(
        [
            "rsync",
            "-a",
            "--exclude=*.tar.gz",
            *[str(p) for p in sync_items],
            f"{work_host}:{work_s2}/",
        ],
        check=True,
    )
    relax_flag = "--relax" if relax else "--no-relax"
    render_flag = "--render-pse" if render_pse else "--no-render-pse"
    remote_cmd = (
        f"cd {work_repo} && <DATA_ROOT>/miniforge3/envs/afhall/bin/python "
        f"glyco_binders/scripts/{_THIS_FILE.name} "
        f"--stage2-dir {work_s2} --summary-tsv {work_sum} --pse-dest-dir {work_pse} "
        f"{relax_flag} {render_flag} --no-enqueue-md"
    )
    proc = subprocess.run(["ssh", work_host, remote_cmd], text=True, capture_output=True, check=True)
    remote_res = json.loads(proc.stdout)

    summary_tsv.parent.mkdir(parents=True, exist_ok=True)
    pse_dest_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "rsync",
            "-a",
            f"{work_host}:{work_sum}",
            f"{work_host}:{work_sum.removesuffix('.tsv') + '.json'}",
            f"{summary_tsv.parent}/",
        ],
        check=True,
    )
    if remote_res.get("rendered_pses"):
        subprocess.run(
            ["rsync", "-a", f"{work_host}:{work_pse}/", f"{pse_dest_dir}/"],
            check=True,
        )

    local_payload = json.loads(summary_tsv.with_suffix(".json").read_text(encoding="utf-8"))
    md_enqueue_res: dict[str, Any] | None = None
    if enqueue_md:
        rep_row = pick_top_cluster3_rep(local_payload.get("rows") or [])
        if rep_row is not None:
            md_enqueue_res = s2_29.enqueue_cluster3_rep_md(
                rep_row,
                stage2_dir=stage2_dir,
                pilot_dir=summary_tsv.parent,
                queue_dir=queue_dir,
            )
            local_payload["cluster3_md_enqueue"] = md_enqueue_res
            s2_29._write_json(summary_tsv.with_suffix(".json"), local_payload)

    return {**local_payload, "cluster3_md_enqueue": md_enqueue_res}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Score Strategy 1 Fixed-Head 29_l1_1_sol01 Stage 2 (Apo 3x, Apo 2x, Holo AF3)."
    )
    ap.add_argument("--stage2-dir", type=Path, default=DEFAULT_STAGE2_DIR)
    ap.add_argument("--summary-tsv", type=Path, default=DEFAULT_SUMMARY_TSV)
    ap.add_argument("--out-colab-dir", type=Path, default=None)
    ap.add_argument("--ref-cif", type=Path, default=DEFAULT_REF_CIF)
    ap.add_argument("--full-bare-cif", type=Path, default=None)
    ap.add_argument("--pse-dest-dir", type=Path, default=DEFAULT_PSE_DEST_DIR)
    ap.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    ap.add_argument("--pymol-python", type=Path, default=DEFAULT_PYMOL_PYTHON)
    ap.add_argument("--relax", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--render-pse", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--enqueue-md", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--remote-work", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.remote_work:
        res = run_remote_on_work(
            stage2_dir=args.stage2_dir,
            summary_tsv=args.summary_tsv,
            pse_dest_dir=args.pse_dest_dir,
            queue_dir=args.queue_dir,
            relax=args.relax,
            render_pse=args.render_pse,
            enqueue_md=args.enqueue_md,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=2))
        return 0

    res = score_mg3v2_29_s1_stage2_all(
        stage2_dir=args.stage2_dir,
        summary_tsv=args.summary_tsv,
        out_colab_dir=args.out_colab_dir,
        ref_cif=args.ref_cif,
        full_bare_cif=args.full_bare_cif,
        pse_dest_dir=args.pse_dest_dir,
        pymol_py=args.pymol_python,
        relax=args.relax,
        render_pse=args.render_pse,
    )
    if args.enqueue_md:
        rep_row = pick_top_cluster3_rep(res.get("rows") or [])
        if rep_row is not None:
            md_res = s2_29.enqueue_cluster3_rep_md(
                rep_row,
                stage2_dir=args.stage2_dir,
                pilot_dir=args.summary_tsv.parent,
                queue_dir=args.queue_dir,
            )
            res["cluster3_md_enqueue"] = md_res
            s2_29._write_json(Path(args.summary_tsv).with_suffix(".json"), res)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
