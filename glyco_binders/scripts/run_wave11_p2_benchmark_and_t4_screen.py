#!/usr/bin/env python3
"""Wave 11 Phase 2.1 Ground-Truth Benchmark (v2_step16 & v2_step119) + T4 Helical/a+b Seed Screen.

Sub-phase 1 (buckets=(256, 384), single persistent AF3HotRunner):
  - Part A1: v2_step16 & v2_step119 x 5 unseen seeds [101..105] on Sushi4(549..632)+A3G3F, bare, apo
             scored with calibrated d0_glycan=4.0, top2_contacted_f_bur_gly, FullBareStericMap, nd2_c1_lo=1.10.
  - Part B:  6 diverse helical/a+b reserve seeds from seed_pool_24.tsv (rk=7,8,9,10,12,13) x 2 seeds [11, 111]
             to select the cleanest fb_max == 0 T4_helical_fb0 seed.

Sub-phase 1.5 (tmol 0.2.0 beta2016_cart FastRelax):
  - Relax all 10 unseen-seed Sushi4+A3G3F CIFs (v2_step16 & v2_step119) + strict raw_af3_mode=False stereo & clash22 check.

Sub-phase 2 (buckets=(1280, 1536), single persistent AF3HotRunner):
  - Intact full994 validation for v2_step16 & v2_step119:
      * full994_n624  (2 seeds: [101, 102], 1,280 tok)
      * full994_bare  (2 seeds: [101, 102], 1,134 tok)
      * full994_n523_only (1 seed: [101], 1,280 tok)
      * full994_dual  (1 seed: [101], 1,426 tok)
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
DESIGN_DIR = REPO_ROOT / "scripts" / "design"
COLAB_DIR = REPO_ROOT / "scripts" / "colab"
for _p in (str(HALL_DIR), str(DESIGN_DIR), str(COLAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_common as cc  # noqa: E402
import n624_wave10_batch1_fusion as b1  # noqa: E402
import n624_wave10_fusion_full994_probe as fp  # noqa: E402
import n624_wave10_m1_a as m1a  # noqa: E402
import n624_wave10_recovery_dryrun as rec  # noqa: E402
import n624_wave10_wetlab_polish as wp  # noqa: E402
from af3_hall import mcmc, predictor, proposals, scoring, structure  # noqa: E402
from af3_hall.config import build_states_from_config, load_config  # noqa: E402
from af3_hall.relax import TmolRelaxer  # noqa: E402

DEFAULT_CONFIG = REPO_ROOT / "glyco_binders/configs/wave11_phase2_pilot_v2.yaml"
DEFAULT_V2_STEPS = REPO_ROOT / "glyco_binders/results/wave11_phase2_pilot_v2/steps.jsonl"
DEFAULT_POOL24 = REPO_ROOT / "glyco_binders/results/wave11_phase2_seeds/seed_pool_24.tsv"
DEFAULT_RUN_DIR = Path("<DATA_ROOT>/pd/runs/wave11_p2_benchmark")
DEFAULT_OUT_DIR = REPO_ROOT / "glyco_binders/results/wave11_p2_benchmark"

UNSEEN_SEEDS: tuple[int, ...] = (101, 102, 103, 104, 105)
T4_RESERVE_IDS: tuple[str, ...] = (
    "m1v3_opt1a_v3_cath_3_10_450_11_lmpnn08",  # rk=7, cath_3_10_450, 119 aa, H=0.36/E=0.40, apo=93.27
    "m1v3_opt1a_v3_cath_3_10_450_05_lmpnn09",  # rk=8, cath_3_10_450, 130 aa, H=0.48/E=0.36, apo=90.92
    "m1v3_opt1a_v3_cath_3_40_50_08_lmpnn12",   # rk=9, cath_3_40_50,  125 aa, H=0.54/E=0.31, apo=94.96
    "m1v3_opt1a_v3_cath_3_10_450_09_lmpnn03",  # rk=10, cath_3_10_450, 130 aa, H=0.28/E=0.45, apo=91.38
    "m1v3_opt1a_v3_cath_3_40_50_14_lmpnn12",   # rk=12, cath_3_40_50,  139 aa, H=0.55/E=0.26, apo=89.53
    "m1v3_opt1a_v3_cath_3_10_450_12_lmpnn05",  # rk=13, cath_3_10_450, 129 aa, H=0.40/E=0.39, apo=92.40
)


def load_v2_champions(steps_jsonl: Path) -> list[dict[str, Any]]:
    by_step = {
        int(json.loads(ln)["step"]): json.loads(ln)
        for ln in steps_jsonl.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    out: list[dict[str, Any]] = []
    for st, label in ((16, "v2_step16"), (119, "v2_step119")):
        r = by_step[st]
        seq = str(r.get("sequence") or "").strip().upper()
        proposals.validate_binder_seq(seq, label, exclude_aa="CP", forbid_sequon=True)
        out.append({"cand_id": label, "step": st, "mutations": r.get("mutations"), "sequence": seq})
    return out


def load_t4_candidates(pool_tsv: Path) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, str]] = {}
    with pool_tsv.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            by_id[str(row["design_id"]).strip()] = row
    cands: list[dict[str, Any]] = []
    for did in T4_RESERVE_IDS:
        row = by_id[did]
        seq = str(row["sequence"]).strip().upper()
        proposals.validate_binder_seq(seq, f"T4 {did}", exclude_aa="CP", forbid_sequon=True)
        cands.append(
            {
                "cand_id": did,
                "fold_id": row["fold_id"],
                "cath_code": row["cath_code"],
                "h_frac": float(row["h_frac"]),
                "e_frac": float(row["e_frac"]),
                "sequence": seq,
            }
        )
    return cands


def _build_calibrated_cfg(config_path: Path) -> dict[str, Any]:
    cfg = load_config(config_path)
    cfg.update(
        {
            "d0_glycan": 4.0,
            "w5_rmsd_core": 0.0,
            "mpnn_project_interval": 0,
            "burial_mode": "top2_nonroot",
            "f_bur_gly_target": 0.55,
            "w_ch_pi": 0.25,
            "ch_pi_cap": 3,
            "wf_cap_frac": 0.12,
            "buckets": [256, 384],
        }
    )
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 11 Phase 2.1 ground-truth benchmark + T4 seed screen.")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--v2-steps", type=Path, default=DEFAULT_V2_STEPS)
    ap.add_argument("--pool24", type=Path, default=DEFAULT_POOL24)
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--full-bare-cif", type=Path, default=Path(b1.DEFAULT_FULL_BARE_CIF))
    ap.add_argument("--full-bare-json", type=Path, default=Path(b1.DEFAULT_FULL_BARE_JSON))
    ap.add_argument("--jax-cache-dir", type=str, default=str(b1.DEFAULT_JAX_CACHE))
    args = ap.parse_args()

    t0_all = time.time()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    champs = load_v2_champions(args.v2_steps)
    t4_cands = load_t4_candidates(args.pool24)
    cfg = _build_calibrated_cfg(args.config)
    state_specs = build_states_from_config(cfg)

    smap = structure.load_full_bare_steric_map(
        args.full_bare_cif,
        s4_range=cfg["full_bare_s4_range"],
        exclude_ranges=cfg["full_bare_exclude_ranges"],
    )

    # ==================== SUB-PHASE 1: buckets=(256, 384) ====================
    print(f"=== SUB-PHASE 1 (buckets=[256, 384]): Part A1 (5-seed Sushi4) + Part B (6 T4 seeds) ===", flush=True)
    runner_p1 = predictor.AF3HotRunner(
        model_dir=cfg["model_dir"],
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        buckets=(256, 384),
        flash_attention="triton",
    )
    pred_p1 = predictor.AF3Predictor(state_specs, cfg, runner=runner_p1)

    part_a1_rows: list[dict[str, Any]] = []
    glyco_cifs_to_relax: list[tuple[str, int, Path]] = []
    t4_rows: list[dict[str, Any]] = []
    try:
        for ch in champs:
            cid = ch["cand_id"]
            seq = ch["sequence"]
            seqs = {"B": seq}
            per_seed: list[dict[str, Any]] = []
            for sd in UNSEEN_SEEDS:
                t0 = time.time()
                wdir = args.run_dir / "part_a1_sushi4" / cid / f"s{sd}"
                preds = pred_p1.predict_all(seqs, seed=sd, work_dir=wdir, tag=f"{cid}_s{sd}")
                ev = scoring.evaluate_multistate(
                    state_specs,
                    preds,
                    None,
                    None,
                    cfg,
                    full_bare_steric_map=smap,
                    protomer_seqs=seqs,
                )
                g_cif = Path(preds["glyco"].cif_path)
                glyco_cifs_to_relax.append((cid, sd, g_cif))
                g_ctx = ev["states"]["glyco"]
                row_s = {
                    "cand_id": cid,
                    "seed": sd,
                    "g_ip_sub": round(float(ev["glycan_iptm"]), 4),
                    "ipsae_gly_d4": round(float(ev["ipsae_glycan_min"]), 4),
                    "iptm_glyco": round(float(ev["iptm_glyco"]), 4),
                    "bare_iptm": round(float(ev["iptm_bare"]), 4),
                    "apo_plddt": round(float(ev["apo_plddt"] or 0.0), 4),
                    "apo_ptm": round(float(ev["apo_ptm"] or 0.0), 4),
                    "apo_ca_rmsd": round(float(ev["apo_vs_holo_ca_rmsd"] or 0.0), 3),
                    "top2_f_bur": round(float(ev["top2_contacted_f_bur_gly"]), 4),
                    "sub_f_bur": round(float(ev["f_bur_subepitope"]), 4),
                    "top2_sugars": list(g_ctx.get("top2_buried_sugars", [])),
                    "fb": int(ev["full_bare_clash_atoms"]),
                    "clash22": int(ev["binder_sugar_clash_22a"]),
                    "clash185": int(ev["binder_sugar_clash_185a"]),
                    "min_bs_dist": round(float(ev["min_binder_sugar_dist"]), 3),
                    "raw_stereo_ok": int(ev["glyco_stereo_ok"]),
                    "periph_flips": int(ev["peripheral_anomer_flips"]),
                    "stereo_hard_fail": int(bool(ev["stereo_hard_fail"])),
                    "hbonds": int(ev["hbonds_glycan"]),
                    "ch_pi": int(ev["ch_pi_contacts"]),
                    "ss_frac": round(float(ev["ss_frac"]), 4),
                    "J_cal": round(float(ev["J"]), 4),
                    "glyco_cif": str(g_cif),
                    "wall_s": round(time.time() - t0, 1),
                }
                per_seed.append(row_s)
                print(
                    f"[A1 {cid} s={sd}] ({row_s['wall_s']}s) g_ip={row_s['g_ip_sub']:.3f} "
                    f"ipsae_g(d4)={row_s['ipsae_gly_d4']:.3f} bare={row_s['bare_iptm']:.3f} "
                    f"apo={row_s['apo_plddt']:.3f} top2={row_s['top2_f_bur']:.3f}{row_s['top2_sugars']} "
                    f"fb={row_s['fb']} c22={row_s['clash22']} st_ok={row_s['raw_stereo_ok']} J={row_s['J_cal']:.3f}",
                    flush=True,
                )
            part_a1_rows.extend(per_seed)

        # Part B: T4 6-seed screen (2 seeds: 11, 111)
        for idx, tc in enumerate(t4_cands, start=1):
            t0 = time.time()
            did = tc["cand_id"]
            seq = tc["sequence"]
            seqs = {"B": seq}
            cdir = args.run_dir / "part_b_t4_screen" / f"{idx:02d}_{did}"
            p1 = pred_p1.predict_all(seqs, seed=11, work_dir=cdir / "s11", tag=f"t4_{idx}_s11")
            ev1 = scoring.evaluate_multistate(state_specs, p1, None, None, cfg, full_bare_steric_map=smap, protomer_seqs=seqs)
            p2 = pred_p1.predict_all(seqs, seed=111, work_dir=cdir / "s111", tag=f"t4_{idx}_s111")
            ev2 = scoring.evaluate_multistate(state_specs, p2, None, None, cfg, full_bare_steric_map=smap, protomer_seqs=seqs)
            comb, _ = mcmc._combine_two_seed_eval(ev1, p1, ev2, p2, 11, 111)
            g1, g2 = float(ev1["glycan_iptm"]), float(ev2["glycan_iptm"])
            fb1, fb2 = int(ev1["full_bare_clash_atoms"]), int(ev2["full_bare_clash_atoms"])
            t4_r = {
                "cand_id": did,
                "fold_id": tc["fold_id"],
                "cath_code": tc["cath_code"],
                "binder_len": len(seq),
                "h_frac": tc["h_frac"],
                "e_frac": tc["e_frac"],
                "g_ip_s11": round(g1, 4),
                "g_ip_s111": round(g2, 4),
                "min_2seed_g_ip": round(min(g1, g2), 4),
                "ipsae_gly_min2": round(float(comb["ipsae_glycan_min"]), 4),
                "bare_iptm": round(max(float(ev1["iptm_bare"]), float(ev2["iptm_bare"])), 4),
                "apo_plddt": round(min(float(ev1["apo_plddt"] or 0.0), float(ev2["apo_plddt"] or 0.0)), 4),
                "apo_ptm": round(min(float(ev1["apo_ptm"] or 0.0), float(ev2["apo_ptm"] or 0.0)), 4),
                "top2_f_bur_min2": round(min(float(ev1["top2_contacted_f_bur_gly"]), float(ev2["top2_contacted_f_bur_gly"])), 4),
                "fb_s11": fb1,
                "fb_s111": fb2,
                "fb_max": max(fb1, fb2),
                "clash22": max(int(ev1["binder_sugar_clash_22a"]), int(ev2["binder_sugar_clash_22a"])),
                "clash185": max(int(ev1["binder_sugar_clash_185a"]), int(ev2["binder_sugar_clash_185a"])),
                "stereo_hard_fail": int(bool(ev1["stereo_hard_fail"]) or bool(ev2["stereo_hard_fail"])),
                "J_step0": round(float(comb["J"]), 4),
                "sequence": seq,
                "wall_s": round(time.time() - t0, 1),
            }
            t4_rows.append(t4_r)
            print(
                f"[T4 {idx}/6 {did}] ({t4_r['wall_s']}s) fold={tc['fold_id']} g_ip=({g1:.3f},{g2:.3f}) "
                f"min2={t4_r['min_2seed_g_ip']:.3f} ipsae_g={t4_r['ipsae_gly_min2']:.3f} bare={t4_r['bare_iptm']:.3f} "
                f"apo={t4_r['apo_plddt']:.3f} top2={t4_r['top2_f_bur_min2']:.3f} fb=({fb1},{fb2}) hf={t4_r['stereo_hard_fail']} J0={t4_r['J_step0']:.3f}",
                flush=True,
            )
    finally:
        m1a._release_af3_runner(runner_p1)
        del pred_p1, runner_p1
        gc.collect()

    t4_rows.sort(
        key=lambda r: (
            1 if int(r["fb_max"]) == 0 else 0,
            -int(r["fb_max"]),
            1 if int(r["stereo_hard_fail"]) == 0 else 0,
            float(r["min_2seed_g_ip"]),
            float(r["ipsae_gly_min2"]),
            float(r["top2_f_bur_min2"]),
            float(r["J_step0"]),
        ),
        reverse=True,
    )

    # ==================== SUB-PHASE 1.5: tmol 0.2.0 beta2016_cart FastRelax ====================
    print("=== SUB-PHASE 1.5: tmol 0.2.0 beta2016_cart FastRelax on 10 unseen-seed glyco CIFs ===", flush=True)
    relaxer = TmolRelaxer(
        python="<DATA_ROOT>/miniforge3/envs/rfd4/bin/python",
        device="cuda:0",
        repeats=1,
        scope="all",
        cartesian=True,
        on_fail="skip",
        timeout_s=300.0,
    )
    relax_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    try:
        for cid, sd, g_cif in glyco_cifs_to_relax:
            out_rel = g_cif.with_name(g_cif.stem + "_tmol_relaxed.cif")
            meta = relaxer.relax(g_cif, out_rel)
            if meta.get("ok") and out_rel.exists():
                rcx = structure.load_structure(out_rel)
                ev_str = structure.evaluate_glyco_stereo(
                    rcx, anchor_res_1based=51, expected_n_sugars=12, raw_af3_mode=False
                )
                rel_info = {
                    "tmol_ok": 1,
                    "tmol_E_before": meta.get("E_before"),
                    "tmol_E_after": meta.get("E_after"),
                    "tmol_ca_rmsd": meta.get("ca_rmsd"),
                    "tmol_sec": meta.get("relax_sec"),
                    "post_relax_strict_stereo_ok": int(ev_str["glyco_stereo_ok"]),
                    "post_relax_nd2_c1": round(float(ev_str["nd2_c1_dist"]), 3) if not np.isnan(ev_str["nd2_c1_dist"]) else None,
                    "post_relax_clash22": int(ev_str["binder_sugar_clash_22a"]),
                    "post_relax_clash185": int(ev_str["binder_sugar_clash_185a"]),
                    "post_relax_min_bs_dist": round(float(ev_str["min_binder_sugar_dist"]), 3),
                    "post_relax_periph_flips": int(ev_str["peripheral_anomer_flips"]),
                    "post_relax_hard_fail": int(bool(ev_str["stereo_hard_fail"])),
                }
            else:
                rel_info = {"tmol_ok": 0, "tmol_error": str(meta.get("error") or "unknown")}
            relax_by_key[(cid, sd)] = rel_info
            print(f"[TMOL {cid} s={sd}] {rel_info}", flush=True)
    finally:
        relaxer.close()
        gc.collect()

    for r in part_a1_rows:
        r.update(relax_by_key.get((r["cand_id"], int(r["seed"])), {}))

    # ==================== SUB-PHASE 2: Intact full994 (buckets=(1280, 1536)) ====================
    print("=== SUB-PHASE 2 (buckets=[1280, 1536]): Intact full994 Validation (v2_step16 & v2_step119) ===", flush=True)
    full_bare_atoms = cc.parse_struct_heavy_atoms(args.full_bare_cif)
    fb_seq, fb_msa = fp._load_full_bare_target(args.full_bare_json)
    assert fb_msa[1] == "" and fb_msa[2] == [], "Target full994 MSA pairedMsa & templates must be empty!"

    runner_p2 = predictor.AF3HotRunner(
        model_dir=cfg["model_dir"],
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        buckets=(1280, 1536),
        flash_attention="triton",
    )
    full994_rows: list[dict[str, Any]] = []
    cache_p2 = args.run_dir / "part_a2_full994"
    try:
        for ch in champs:
            cid = ch["cand_id"]
            seq = ch["sequence"]
            b_msa = (f">B\n{seq}\n", "", [])
            rng_m = (1, len(seq))

            # 1) full994_n624 (2 seeds: 101, 102)
            for sd in (101, 102):
                t0 = time.time()
                jn = f"{cid}_full994_n624_s{sd}".lower()
                pl = b1.build_batch1_af3_json(
                    name=jn, target_seq=fb_seq, target_msa_fields=fb_msa,
                    binder_seq=seq, binder_msa_fields=b_msa,
                    glycan_anchors_1based=(fp.FULL994_N624_POS,), seed=sd,
                )
                cp, sm, _ = rec._run_or_load_af3(runner_p2, cache_p2 / "n624", jn, pl)
                ip = b1.extract_decomposed_fusion_iptms(sm, glycan_mode="n624")
                geo = fp.score_full994_holo_geometry(cp, full_bare_atoms, m1_range=rng_m, m2_range=rng_m, glycan_mode="n624")
                row = {
                    "cand_id": cid, "mode": "full994_n624", "seed": sd,
                    "overall_iptm": float(ip["overall_ipTM"]), "prot_iptm": float(ip["prot_ipTM"]),
                    "n624_glycan_iptm": float(ip["m1_glyco_ipTM"]), "n523_glycan_iptm": 0.0,
                    "m1_n624_c45": int(geo["m1_n624_gly_c45"]), "m1_n523_c45": 0,
                    "m1_prot_c45": int(geo["m1_prot_c45"]), "ctld_c45": int(geo["m1_ctld_c45"]),
                    "clash_22A": int(geo["full994_clash_22A"]), "ctld_hinge_rmsd": float(geo["ctld_hinge_rmsd"]),
                    "cif": str(cp), "wall_s": round(time.time() - t0, 1),
                }
                full994_rows.append(row)
                print(f"[FULL994 {cid} n624 s={sd}] ({row['wall_s']}s) ov={row['overall_iptm']:.3f} g_ip={row['n624_glycan_iptm']:.3f} prot={row['prot_iptm']:.3f} n624_c45={row['m1_n624_c45']} prot_c45={row['m1_prot_c45']} ctld={row['ctld_c45']} c22={row['clash_22A']}", flush=True)

            # 2) full994_bare (2 seeds: 101, 102)
            for sd in (101, 102):
                t0 = time.time()
                jn = f"{cid}_full994_bare_s{sd}".lower()
                pl = b1.build_batch1_af3_json(
                    name=jn, target_seq=fb_seq, target_msa_fields=fb_msa,
                    binder_seq=seq, binder_msa_fields=b_msa,
                    glycan_anchors_1based=(), seed=sd,
                )
                cp, sm, _ = rec._run_or_load_af3(runner_p2, cache_p2 / "bare", jn, pl)
                ip = b1.extract_decomposed_fusion_iptms(sm, glycan_mode="bare")
                geo = fp.score_full994_holo_geometry(cp, full_bare_atoms, m1_range=rng_m, m2_range=rng_m, glycan_mode="bare")
                row = {
                    "cand_id": cid, "mode": "full994_bare", "seed": sd,
                    "overall_iptm": float(ip["overall_ipTM"]), "prot_iptm": float(ip["prot_ipTM"]),
                    "n624_glycan_iptm": 0.0, "n523_glycan_iptm": 0.0,
                    "m1_n624_c45": 0, "m1_n523_c45": 0,
                    "m1_prot_c45": int(geo["m1_prot_c45"]), "ctld_c45": int(geo["m1_ctld_c45"]),
                    "clash_22A": int(geo["full994_clash_22A"]), "ctld_hinge_rmsd": float(geo["ctld_hinge_rmsd"]),
                    "cif": str(cp), "wall_s": round(time.time() - t0, 1),
                }
                full994_rows.append(row)
                print(f"[FULL994 {cid} bare s={sd}] ({row['wall_s']}s) bare_ov={row['overall_iptm']:.3f} prot_c45={row['m1_prot_c45']} ctld={row['ctld_c45']} c22={row['clash_22A']}", flush=True)

            # 3) full994_n523_only (1 seed: 101)
            t0 = time.time()
            jn = f"{cid}_full994_n523_only_s101".lower()
            pl = b1.build_batch1_af3_json(
                name=jn, target_seq=fb_seq, target_msa_fields=fb_msa,
                binder_seq=seq, binder_msa_fields=b_msa,
                glycan_anchors_1based=(fp.FULL994_N523_POS,), seed=101,
            )
            cp, sm, _ = rec._run_or_load_af3(runner_p2, cache_p2 / "n523_only", jn, pl)
            ip = b1.extract_decomposed_fusion_iptms(sm, glycan_mode="n624")
            geo523 = wp.score_full994_n523_only_geometry(cp, full_bare_atoms, m1_range=rng_m, m2_range=rng_m)
            geo_base = fp.score_full994_holo_geometry(cp, full_bare_atoms, m1_range=rng_m, m2_range=rng_m, glycan_mode="bare")
            row = {
                "cand_id": cid, "mode": "full994_n523_only", "seed": 101,
                "overall_iptm": float(ip["overall_ipTM"]), "prot_iptm": float(ip["prot_ipTM"]),
                "n624_glycan_iptm": 0.0, "n523_glycan_iptm": float(ip["m1_glyco_ipTM"]),
                "m1_n624_c45": 0, "m1_n523_c45": int(geo523["n523_only_m1_n523"]),
                "m1_prot_c45": int(geo_base["m1_prot_c45"]), "ctld_c45": int(geo523["n523_only_m2_ctld"]),
                "clash_22A": int(geo_base["full994_clash_22A"]), "ctld_hinge_rmsd": float(geo_base["ctld_hinge_rmsd"]),
                "cif": str(cp), "wall_s": round(time.time() - t0, 1),
            }
            full994_rows.append(row)
            print(f"[FULL994 {cid} n523_only s=101] ({row['wall_s']}s) ov={row['overall_iptm']:.3f} n523_g_ip={row['n523_glycan_iptm']:.3f} n523_c45={row['m1_n523_c45']} prot_c45={row['m1_prot_c45']} ctld={row['ctld_c45']} c22={row['clash_22A']}", flush=True)

            # 4) full994_dual (1 seed: 101)
            t0 = time.time()
            jn = f"{cid}_full994_dual_s101".lower()
            pl = b1.build_batch1_af3_json(
                name=jn, target_seq=fb_seq, target_msa_fields=fb_msa,
                binder_seq=seq, binder_msa_fields=b_msa,
                glycan_anchors_1based=(fp.FULL994_N523_POS, fp.FULL994_N624_POS), seed=101,
            )
            cp, sm, _ = rec._run_or_load_af3(runner_p2, cache_p2 / "dual", jn, pl)
            ipd = fp.extract_dual_n523_n624_iptms(sm)
            geod = fp.score_full994_holo_geometry(cp, full_bare_atoms, m1_range=rng_m, m2_range=rng_m, glycan_mode="dual")
            row = {
                "cand_id": cid, "mode": "full994_dual", "seed": 101,
                "overall_iptm": float(ipd["dual_overall_ipTM"]), "prot_iptm": float(ipd["dual_prot_ipTM"]),
                "n624_glycan_iptm": float(ipd["dual_m1_n624_ipTM"]), "n523_glycan_iptm": float(ipd["dual_m1_n523_ipTM"]),
                "m1_n624_c45": int(geod["m1_n624_gly_c45"]), "m1_n523_c45": int(geod["m1_n523_gly_c45"]),
                "m1_prot_c45": int(geod["m1_prot_c45"]), "ctld_c45": int(geod["m1_ctld_c45"]),
                "clash_22A": int(geod["full994_clash_22A"]), "ctld_hinge_rmsd": float(geod["ctld_hinge_rmsd"]),
                "cif": str(cp), "wall_s": round(time.time() - t0, 1),
            }
            full994_rows.append(row)
            print(f"[FULL994 {cid} dual s=101] ({row['wall_s']}s) ov={row['overall_iptm']:.3f} n624_g={row['n624_glycan_iptm']:.3f} n523_g={row['n523_glycan_iptm']:.3f} n624_c45={row['m1_n624_c45']} n523_c45={row['m1_n523_c45']} prot_c45={row['m1_prot_c45']} ctld={row['ctld_c45']} c22={row['clash_22A']}", flush=True)
    finally:
        m1a._release_af3_runner(runner_p2)
        del runner_p2
        gc.collect()

    # ==================== AGGREGATE & WRITE JSON + TSV ====================
    a1_agg: dict[str, dict[str, Any]] = {}
    for ch in champs:
        cid = ch["cand_id"]
        sub = [r for r in part_a1_rows if r["cand_id"] == cid]
        f_n624 = [r for r in full994_rows if r["cand_id"] == cid and r["mode"] == "full994_n624"]
        f_bare = [r for r in full994_rows if r["cand_id"] == cid and r["mode"] == "full994_bare"]
        f_n523 = [r for r in full994_rows if r["cand_id"] == cid and r["mode"] == "full994_n523_only"]
        f_dual = [r for r in full994_rows if r["cand_id"] == cid and r["mode"] == "full994_dual"]
        a1_agg[cid] = {
            "cand_id": cid,
            "mutations": ch["mutations"],
            "binder_len": len(ch["sequence"]),
            "cys_pro_seq": f"{ch['sequence'].count('C')}/{ch['sequence'].count('P')}/{proposals.sequon_count(ch['sequence'])}",
            "s4_g_ip_mean": round(float(np.mean([r["g_ip_sub"] for r in sub])), 4),
            "s4_g_ip_min": round(float(np.min([r["g_ip_sub"] for r in sub])), 4),
            "s4_g_ip_max": round(float(np.max([r["g_ip_sub"] for r in sub])), 4),
            "s4_ipsae_gly_d4_mean": round(float(np.mean([r["ipsae_gly_d4"] for r in sub])), 4),
            "s4_ipsae_gly_d4_min": round(float(np.min([r["ipsae_gly_d4"] for r in sub])), 4),
            "s4_bare_mean": round(float(np.mean([r["bare_iptm"] for r in sub])), 4),
            "s4_apo_plddt_min": round(float(np.min([r["apo_plddt"] for r in sub])), 4),
            "s4_top2_fbur_mean": round(float(np.mean([r["top2_f_bur"] for r in sub])), 4),
            "s4_fb0_rate": f"{sum(1 for r in sub if r['fb'] == 0)}/{len(sub)}",
            "s4_fb_max": int(max(r["fb"] for r in sub)),
            "s4_raw_stereo_ok": f"{sum(r['raw_stereo_ok'] for r in sub)}/{len(sub)}",
            "tmol_ok": f"{sum(r.get('tmol_ok', 0) for r in sub)}/{len(sub)}",
            "tmol_strict_stereo_ok": f"{sum(r.get('post_relax_strict_stereo_ok', 0) for r in sub)}/{len(sub)}",
            "tmol_clash22_max": int(max(r.get("post_relax_clash22", 0) for r in sub)),
            "f994_n624_g_ip_mean": round(float(np.mean([r["n624_glycan_iptm"] for r in f_n624])), 4),
            "f994_n624_c45_mean": round(float(np.mean([r["m1_n624_c45"] for r in f_n624])), 1),
            "f994_n624_prot_c45_mean": round(float(np.mean([r["m1_prot_c45"] for r in f_n624])), 1),
            "f994_n624_ctld_max": int(max(r["ctld_c45"] for r in f_n624)),
            "f994_n624_clash22_max": int(max(r["clash_22A"] for r in f_n624)),
            "f994_bare_ov_mean": round(float(np.mean([r["overall_iptm"] for r in f_bare])), 4),
            "f994_n523_only_g_ip": float(f_n523[0]["n523_glycan_iptm"]),
            "f994_n523_only_c45": int(f_n523[0]["m1_n523_c45"]),
            "f994_dual_n624_g_ip": float(f_dual[0]["n624_glycan_iptm"]),
            "f994_dual_n523_g_ip": float(f_dual[0]["n523_glycan_iptm"]),
            "f994_dual_n624_c45": int(f_dual[0]["m1_n624_c45"]),
            "f994_dual_n523_c45": int(f_dual[0]["m1_n523_c45"]),
            "f994_dual_ctld_c45": int(f_dual[0]["ctld_c45"]),
            "f994_dual_clash22": int(f_dual[0]["clash_22A"]),
        }

    summary = {
        "completed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": round(time.time() - t0_all, 1),
        "t4_winner": t4_rows[0]["cand_id"],
        "t4_winner_metrics": {k: v for k, v in t4_rows[0].items() if k != "sequence"},
        "part_a_summary": a1_agg,
        "part_a1_unseen5": part_a1_rows,
        "part_a2_full994": full994_rows,
        "part_b_t4_ranked": t4_rows,
    }

    for dest_dir in (args.run_dir, args.out_dir):
        dest_dir.mkdir(parents=True, exist_ok=True)
        (dest_dir / "benchmark_and_t4_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        # Write flat TSV combining Part A summary rows + Part B T4 ranked rows
        tsv_path = dest_dir / "benchmark_and_t4_summary.tsv"
        tsv_cols = [
            "section", "cand_id", "fold_or_mut", "binder_len",
            "g_ip_mean_or_min2", "ipsae_gly_d4", "bare_iptm", "apo_plddt", "top2_f_bur",
            "fb_summary", "clash22_or_post_tmol", "stereo_summary",
            "f994_n624_g_ip", "f994_n624_c45", "f994_n523_only_c45", "f994_dual_n624_c45",
            "f994_dual_n523_c45", "f994_dual_ctld", "f994_bare_ov", "f994_clash22", "sequence",
        ]
        with tsv_path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=tsv_cols, delimiter="\t")
            w.writeheader()
            for ch in champs:
                ag = a1_agg[ch["cand_id"]]
                w.writerow(
                    {
                        "section": "PART_A_BENCHMARK",
                        "cand_id": ag["cand_id"],
                        "fold_or_mut": ag["mutations"],
                        "binder_len": ag["binder_len"],
                        "g_ip_mean_or_min2": f"{ag['s4_g_ip_mean']:.3f} (min={ag['s4_g_ip_min']:.3f})",
                        "ipsae_gly_d4": f"{ag['s4_ipsae_gly_d4_mean']:.3f} (min={ag['s4_ipsae_gly_d4_min']:.3f})",
                        "bare_iptm": ag["s4_bare_mean"],
                        "apo_plddt": ag["s4_apo_plddt_min"],
                        "top2_f_bur": ag["s4_top2_fbur_mean"],
                        "fb_summary": f"fb0={ag['s4_fb0_rate']} max={ag['s4_fb_max']}",
                        "clash22_or_post_tmol": f"tmol_c22_max={ag['tmol_clash22_max']}",
                        "stereo_summary": f"raw={ag['s4_raw_stereo_ok']} tmol={ag['tmol_strict_stereo_ok']}",
                        "f994_n624_g_ip": ag["f994_n624_g_ip_mean"],
                        "f994_n624_c45": ag["f994_n624_c45_mean"],
                        "f994_n523_only_c45": ag["f994_n523_only_c45"],
                        "f994_dual_n624_c45": ag["f994_dual_n624_c45"],
                        "f994_dual_n523_c45": ag["f994_dual_n523_c45"],
                        "f994_dual_ctld": ag["f994_dual_ctld_c45"],
                        "f994_bare_ov": ag["f994_bare_ov_mean"],
                        "f994_clash22": ag["f994_n624_clash22_max"],
                        "sequence": ch["sequence"],
                    }
                )
            for tr in t4_rows:
                w.writerow(
                    {
                        "section": "PART_B_T4_SCREEN",
                        "cand_id": tr["cand_id"],
                        "fold_or_mut": tr["fold_id"],
                        "binder_len": tr["binder_len"],
                        "g_ip_mean_or_min2": f"{tr['min_2seed_g_ip']:.3f} ({tr['g_ip_s11']:.3f},{tr['g_ip_s111']:.3f})",
                        "ipsae_gly_d4": tr["ipsae_gly_min2"],
                        "bare_iptm": tr["bare_iptm"],
                        "apo_plddt": tr["apo_plddt"],
                        "top2_f_bur": tr["top2_f_bur_min2"],
                        "fb_summary": f"fb=({tr['fb_s11']},{tr['fb_s111']}) max={tr['fb_max']}",
                        "clash22_or_post_tmol": f"c22={tr['clash22']}/c185={tr['clash185']}",
                        "stereo_summary": f"hf={tr['stereo_hard_fail']}",
                        "f994_n624_g_ip": "",
                        "f994_n624_c45": "",
                        "f994_n523_only_c45": "",
                        "f994_dual_n624_c45": "",
                        "f994_dual_n523_c45": "",
                        "f994_dual_ctld": "",
                        "f994_bare_ov": "",
                        "f994_clash22": "",
                        "sequence": tr["sequence"],
                    }
                )

    print("BENCHMARK_AND_T4_DONE", json.dumps({"elapsed_s": summary["elapsed_s"], "t4_winner": summary["t4_winner"], "part_a_summary": a1_agg}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
