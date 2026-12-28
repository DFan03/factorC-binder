#!/usr/bin/env python3
"""Wave 10 Final Multi-Backbone Intact `full994` + `full994_dual` + `His6` Confirmation Panel.

Two-stage resumable pipeline with strict single-live-`AF3HotRunner` discipline:
  - Stage A (`stage_f0_052_*`): Calibrated M2 attenuation ladder (`R0_WT, R1_mild, R2_mid, R3_weak, R5_ctl`)
    for BB #2 (`v3b_s4s5_052_sa_s10_1_K64A_S35G`), reusing `n624_wave10_batch1_fusion.py`'s
    `StaB-ddG + ThermoMPNN-D + tmol` + `build_pan_interface_r5_ctl` + `evaluate_f0_r5_ctl_pose_gate`.
  - Stage B (`stage_full994_gpu`): 14 constructs (`6` BB #2 `052` + `4` BB #1 `099` + `4` matched controls),
    all loaded dynamically from repo TSVs + Stage A ladder (zero hardcoded sequences):
      * Sub-phase B1 (`buckets=(256, 512)`): `apo` + `homodimer` (`s1`, all 14) -> release runner.
      * Sub-phase B2 (`buckets=(1280, 1536)`):
          - Tier 1 (`s1`, all 14): `full994_n624` (`1536`) + `full994_bare` (`1280`)
          - Tier 2a (`s2, s3`, top `<= 4` non-controls, guaranteeing best `052` + best `099`):
            3-seed `full994_n624` + `full994_bare` confirmation
          - Tier 2b (`s1`, same top `<= 4` + `ctl_052_m2_dead`): intact `full994_dual` (`N523+N624`)
          - Tier 2c (`s1`, top `<= 2` champions: best `052` + best `099`): distal C-term `GSGHHHHHH`
            (`His6`) `full994_n624` confirmation -> release runner.
      * Sub-phase B3 (`buckets=(256,)`): fast `apo` non-collapse confirmation on `<= 2` `His6` champions
        -> release runner.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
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
import n624_glyco_bench as gb  # noqa: E402
import n624_wave10_batch1_fusion as b1  # noqa: E402
import n624_wave10_colab_scorer as cs  # noqa: E402
import n624_wave10_de_m1a as dem1a  # noqa: E402
import n624_wave10_dryrun as w10  # noqa: E402
import n624_wave10_dual_evolved_fusion as defus  # noqa: E402
import n624_wave10_fusion_full994_probe as fp  # noqa: E402
import n624_wave10_m1_a as m1a  # noqa: E402
import n624_wave10_recovery_dryrun as rec  # noqa: E402
import prep_m2_sushi345_crop as prep_m2  # noqa: E402
from af3_hall import predictor as hall_pred  # noqa: E402
from af3_hall import scoring as hall_score  # noqa: E402

LOG = logging.getLogger("n624_wave10_final_full994_panel")

DEFAULT_RUN_DIR = "<DATA_ROOT>/pd/runs/2026-11-28_n624_wave10_final_full994_panel"
DEFAULT_DE_M1A_TSV = defus.DEFAULT_DE_M1A_TSV
DEFAULT_M2_BB2_TSV = defus.DEFAULT_M2_BB2_TSV
DEFAULT_M2_099_LADDER_TSV = defus.DEFAULT_M2_LADDER_TSV
DEFAULT_F1_OPT_TSV = defus.DEFAULT_F1_OPT_TSV
DEFAULT_F1_DE_TSV = defus.DEFAULT_F1_DE_TSV
DEFAULT_PROBE_TSV = str(
    REPO_ROOT / "glyco_binders/results/wave10_fusion_full994_probe/fusion_full994_probe_summary.tsv"
)
DEFAULT_DUAL_EVOLVED_TSV = str(
    REPO_ROOT / "glyco_binders/results/wave10_dual_evolved_fusion/dual_evolved_fusion_summary.tsv"
)
DEFAULT_ARM2_CIF = b1.DEFAULT_ARM2_CIF
DEFAULT_FULL_BARE_CIF = b1.DEFAULT_FULL_BARE_CIF
DEFAULT_FULL_BARE_JSON = b1.DEFAULT_FULL_BARE_JSON
DEFAULT_GAL3C_MSA_JSON = b1.DEFAULT_GAL3C_MSA_JSON
DEFAULT_JAX_CACHE = b1.DEFAULT_JAX_CACHE

TARGET_052_DESIGN_ID = "v3b_s4s5_052_sa_s10_1_K64A_S35G"
HIS6_TAG_SEQ = "GSGHHHHHH"
SUBPHASE_B1_BUCKETS: tuple[int, ...] = (256, 512)
SUBPHASE_B2_BUCKETS: tuple[int, ...] = (1280, 1536)
SUBPHASE_B3_BUCKETS: tuple[int, ...] = (256,)


def _as_float(val: Any, default: float = 0.0) -> float:
    return rec._as_float(val, default)


def _as_int(val: Any, default: int = 0) -> int:
    return rec._as_int(val, default)


def _write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


# ---------------- Stage A: Calibrated M2 Attenuation Ladder for BB #2 (052) ----------------
def load_052_anchor_from_tsv(
    m2_bb2_tsv: Path,
    *,
    design_id: str = TARGET_052_DESIGN_ID,
) -> dict[str, Any]:
    """Dynamically load `v3b_s4s5_052_sa_s10_1_K64A_S35G` and its `primary_cif` from `m2_v3b_summary.tsv`."""
    rows = gb.read_tsv(Path(m2_bb2_tsv))
    hit = next((r for r in rows if str(r.get("design_id") or "").strip() == design_id), None)
    if hit is None:
        raise KeyError(f"Could not find {design_id!r} in {m2_bb2_tsv}")
    seq = str(hit.get("sequence") or "").strip().upper()
    hyg = w10.count_seq_hygiene(seq)
    if hyg["hygiene_000_ok"] != 1:
        raise ValueError(f"{design_id} failed strict 0/0/0 hygiene: {hyg}")
    primary_cif = str(hit.get("primary_cif") or "").strip()
    if not primary_cif:
        raise ValueError(f"{design_id} has empty primary_cif in {m2_bb2_tsv}")
    return {
        "design_id": design_id,
        "parent_backbone_id": str(hit.get("parent_backbone_id") or "v3b_s4s5_052").strip(),
        "sequence_track": str(hit.get("sequence_track") or "rescue_052_double_shave").strip(),
        "active_arm": str(hit.get("active_arm") or b1.ARM_V3B).strip().upper(),
        "best_fusion_term": str(hit.get("best_fusion_term") or "C").strip().upper(),
        "d_term_n624_glycent": _as_float(hit.get("d_term_n624_glycent"), 26.5701),
        "sequence": seq,
        "primary_cif": primary_cif,
    }


def _verify_052_ladder_rows_hygiene(rows: Sequence[Mapping[str, Any]]) -> None:
    """Enforce strict 0 Cys / 0 Pro / 0 sequon on every de novo 052 attenuation rung."""
    for r in rows:
        did = str(r.get("design_id") or r.get("ladder_rung") or "rung")
        seq = str(r.get("sequence") or "").strip().upper()
        hyg = w10.count_seq_hygiene(seq)
        if hyg["hygiene_000_ok"] != 1:
            raise ValueError(f"052 attenuation rung {did} violates strict 0/0/0 hygiene: {hyg}")


def cmd_stage_f0_052_prep(args: argparse.Namespace) -> int:
    """Stage A1 (CPU): Prepare `052` 1-based PDBs, rim/core enumeration, pan-interface `R5_ctl`, & StaB-ddG CSV."""
    run = Path(args.run)
    f0_dir = run / "f0_052"
    f0_dir.mkdir(parents=True, exist_ok=True)

    anc = load_052_anchor_from_tsv(Path(args.m2_bb2_tsv))
    wt_id = str(anc["design_id"])
    bb_id = str(anc["parent_backbone_id"])
    wt_seq = str(anc["sequence"])
    active_arm = str(anc["active_arm"])
    wt_cif = Path(str(anc["primary_cif"]))
    if not wt_cif.exists():
        raise FileNotFoundError(f"Primary AF3 CIF missing for {wt_id}: {wt_cif}")

    _write_json(f0_dir / "selected_052_anchor.json", anc)

    fb_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    a2_atoms = prep_m2.parse_cif_atoms(Path(args.arm2_a3g3f_cif))
    gly_fb = prep_m2.graft_core_glycan_onto_full_bare(
        prep_m2.parse_cif_atoms(Path(args.full_bare_cif)),
        a2_atoms,
        chains=prep_m2.FULL_A3G3F_GLYCAN_CHAINS,
    )
    gly_fb_xyz = np.asarray([a["xyz"] for a in gly_fb], dtype=np.float64)
    fb_ca = {
        int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64)
        for a in fb_atoms
        if str(a["chain"]) == "A" and str(a["atom"]).strip() == "CA"
    }
    arm_cfg = b1.ARM_TARGET_CONFIG[active_arm]
    fb_start = int(arm_cfg["primary_span"][0])
    anchor_ranges = arm_cfg["anchor_ca_ranges"]

    ld_sub = f0_dir / wt_id
    cpx_pdb = ld_sub / "pdbs" / f"{wt_id}_AB.pdb"
    bnd_pdb = ld_sub / f"{wt_id}_binder.pdb"
    w10._write_renumbered_1based_pdb(wt_cif, cpx_pdb, bnd_pdb)

    cpx_atoms = cc.parse_struct_heavy_atoms(cpx_pdb)
    wt_fb_start = b1._infer_target_fb_start(cpx_atoms, fb_atoms, target_chain="B", default_fb_start=fb_start)
    t_ca = {
        int(a["resnum"]) + wt_fb_start - 1: np.asarray(a["xyz"], dtype=np.float64)
        for a in cpx_atoms
        if str(a["chain"]) == "B" and str(a["atom"]).strip() == "CA"
    }
    common = [r for r in sorted(t_ca) if b1._in_ranges(r, anchor_ranges) and r in fb_ca]
    if len(common) >= 3:
        rot_inv, trans_inv, _ = cc.kabsch_align(
            np.asarray([fb_ca[r] for r in common], dtype=np.float64),
            np.asarray([t_ca[r] for r in common], dtype=np.float64),
        )
        gly_cpx_xyz = gly_fb_xyz @ rot_inv + trans_inv
    else:
        gly_cpx_xyz = None

    rim, core, distal_surf = b1.identify_m2_attenuation_rim_and_core(
        cpx_atoms, binder_chain="A", target_chain="B", glycan_xyz=gly_cpx_xyz, min_glycan_dist_a=6.0
    )
    cands = w10.build_ladder_candidates(wt_seq, rim, core_positions=core, max_singles=32, max_doubles=32)
    pan_r5 = b1.build_pan_interface_r5_ctl(wt_seq, core_positions=core, rim_residues=rim)
    cands = [c for c in cands if not c.get("is_r5_ctl")] + [pan_r5]

    cal_entries: list[dict[str, Any]] = []
    for cal_tag, pos_list in (("CAL_CORE_HOTSPOT", core), ("CAL_DISTAL_SURF", distal_surf)):
        for pos in pos_list:
            if 1 <= int(pos) <= len(wt_seq) and wt_seq[int(pos) - 1] != "A":
                wt_aa = wt_seq[int(pos) - 1]
                cal_entries.append(
                    {
                        "cal_tag": cal_tag,
                        "mutation_set": f"{wt_aa}{pos}A",
                        "stabddg_mut": f"{wt_aa}A{pos}A",
                        "sequence": wt_seq[: int(pos) - 1] + "A" + wt_seq[int(pos) :],
                        "n_mut": 1,
                    }
                )
                break

    mut_csv = ld_sub / "stabddg_mutations.csv"
    mut_csv.parent.mkdir(parents=True, exist_ok=True)
    with mut_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["#Pdb", "mutation"])
        seen_stab: set[str] = set()
        for c in cands:
            smut = str(c.get("stabddg_mut") or "")
            if not c.get("is_r5_ctl") and smut and smut not in seen_stab:
                seen_stab.add(smut)
                w.writerow([f"{wt_id}_AB_A_B", smut])
        for cal in cal_entries:
            if cal["stabddg_mut"] not in seen_stab:
                seen_stab.add(cal["stabddg_mut"])
                w.writerow([f"{wt_id}_AB_A_B", cal["stabddg_mut"]])

    cand_rows: list[dict[str, Any]] = []
    for c in cands:
        is_ctl = bool(c.get("is_r5_ctl"))
        cand_rows.append(
            {
                **w10.make_lineage_fields(
                    module_role="M2_052_LADDER",
                    parent_backbone_id=bb_id,
                    sequence_track=str(anc["sequence_track"]),
                    parent_wt_id=wt_id,
                    ladder_rung="R5_ctl" if is_ctl else "CAND",
                    mutation_set=str(c["mutation_set"]),
                    oracle_seed=0,
                    seq=str(c["sequence"]),
                ),
                "active_arm": active_arm,
                "wt_af3_cif": str(wt_cif),
                "cpx_1based_pdb": str(cpx_pdb),
                "binder_1based_pdb": str(bnd_pdb),
                "stabddg_mut": str(c["stabddg_mut"]),
                "n_mut": int(c["n_mut"]),
                "is_r5_ctl": int(is_ctl),
                "is_calibration": 0,
                "cal_tag": "",
                "sequence": str(c["sequence"]),
            }
        )
    for cal in cal_entries:
        cand_rows.append(
            {
                **w10.make_lineage_fields(
                    module_role="M2_052_LADDER_CAL",
                    parent_backbone_id=bb_id,
                    sequence_track="stabddg_sign_cal",
                    parent_wt_id=wt_id,
                    ladder_rung=cal["cal_tag"],
                    mutation_set=cal["mutation_set"],
                    oracle_seed=0,
                    seq=cal["sequence"],
                ),
                "active_arm": active_arm,
                "wt_af3_cif": str(wt_cif),
                "cpx_1based_pdb": str(cpx_pdb),
                "binder_1based_pdb": str(bnd_pdb),
                "stabddg_mut": cal["stabddg_mut"],
                "n_mut": 1,
                "is_r5_ctl": 0,
                "is_calibration": 1,
                "cal_tag": cal["cal_tag"],
                "sequence": cal["sequence"],
            }
        )

    w10.write_lineage_tsv(f0_dir / "ladder_candidates.tsv", cand_rows)
    LOG.info(
        "stage_f0_052_prep DONE: %s (rim=%d, core=%d, cands=%d, r5_muts=%d)",
        wt_id, len(rim), len(core), len(cand_rows), int(pan_r5["n_mut"]),
    )
    return 0


def cmd_stage_f0_052_tmol(args: argparse.Namespace) -> int:
    """Stage A2 (GPU `rfd4`): Delegate cleanly to `b1.cmd_stage_f0_tmol` on `<run>/f0_052` (zero logic duplication)."""
    run = Path(args.run)
    f0_dir = (run / "f0_052").resolve()
    stage_root = f0_dir / "_tmol_stage"
    stage_link = stage_root / "f0_ladder"
    stage_root.mkdir(parents=True, exist_ok=True)
    if stage_link.exists() or stage_link.is_symlink():
        stage_link.unlink()
    os.symlink(str(f0_dir), str(stage_link))
    try:
        return b1.cmd_stage_f0_tmol(SimpleNamespace(run=str(stage_root)))
    finally:
        if stage_link.exists() or stage_link.is_symlink():
            stage_link.unlink()
        shutil.rmtree(stage_root, ignore_errors=True)


def cmd_stage_f0_052_select_and_af3(args: argparse.Namespace) -> int:
    """Stage A3 (GPU `PY_AF3`): Select `052` 5-rung ladder (`R0..R3 + R5_ctl`), AF3 pose gate, & release runner."""
    run = Path(args.run)
    f0_dir = run / "f0_052"
    anc = json.loads((f0_dir / "selected_052_anchor.json").read_text(encoding="utf-8"))
    wt_id = str(anc["design_id"])
    bb_id = str(anc["parent_backbone_id"])
    wt_seq = str(anc["sequence"]).strip().upper()
    active_arm = str(anc.get("active_arm") or b1.ARM_V3B).strip().upper()

    cands = gb.read_tsv(f0_dir / "ladder_candidates.tsv")
    tmol_rows = gb.read_tsv(f0_dir / "tmol_ladder.tsv") if (f0_dir / "tmol_ladder.tsv").exists() else []
    tmol_map = {(r["parent_wt_id"], r["mutation_set"]): float(r["tmol_delta_dE_bind"]) for r in tmol_rows}

    ld_sub = f0_dir / wt_id
    tm_csv = ld_sub / f"{wt_id}_thermompnn.csv"
    tm_map = w10.parse_thermompnn_single_csv(tm_csv) if tm_csv.exists() else {}
    sd_csv = ld_sub / "stabddg_out" / "stabddg.csv"
    sd_rows = w10.parse_stabddg_output_csv(sd_csv) if sd_csv.exists() else []
    sd_map = {r["mutation_key"]: r for r in sd_rows}

    scored: list[dict[str, Any]] = []
    r5_ctl: dict[str, Any] | None = None
    cal_vals: dict[str, float] = {}
    for c in [x for x in cands if str(x["parent_wt_id"]) == wt_id]:
        if _as_int(c.get("is_calibration")) == 1:
            sd_c = sd_map.get(str(c["stabddg_mut"]), {"stabddg_mean": 0.0})
            cal_vals[str(c["cal_tag"])] = float(sd_c["stabddg_mean"])
            continue
        if _as_int(c.get("is_r5_ctl")) == 1:
            r5_ctl = dict(c)
            continue
        mset = str(c["mutation_set"])
        mut_parts = [m for m in mset.split(",") if m]
        ddg_vals: list[float] = []
        for mp in mut_parts:
            m = re.match(r"^([A-Z])(\d+)([A-Z])$", mp)
            if m:
                v = tm_map.get((int(m.group(2)), m.group(3)))
                if v is not None:
                    ddg_vals.append(float(v))
        if len(ddg_vals) == len(mut_parts) and ddg_vals:
            ddg_fold: float | None = round(sum(ddg_vals), 4)
            max_single: float | None = round(max(ddg_vals), 4)
        else:
            ddg_fold = None
            max_single = None
        sd = sd_map.get(str(c["stabddg_mut"]), {"stabddg_mean": 0.0, "stabddg_sd": 0.0})
        scored.append(
            {
                **c,
                "thermompnn_ddg_fold": ddg_fold,
                "thermompnn_max_single_ddg": max_single,
                "stabddg_mean": float(sd["stabddg_mean"]),
                "stabddg_sd": float(sd["stabddg_sd"]),
                "tmol_delta_dE_bind": tmol_map.get((wt_id, mset), 0.0),
            }
        )

    sign_ok = cal_vals.get("CAL_CORE_HOTSPOT", 1.0) > cal_vals.get("CAL_DISTAL_SURF", 0.0)
    chosen_r1_r3, rank_meta = b1.select_batch1_four_rung_ladder(scored)

    reps: list[dict[str, Any]] = [
        {
            **w10.make_lineage_fields(
                module_role="M2_052_LADDER",
                parent_backbone_id=bb_id,
                sequence_track=str(anc["sequence_track"]),
                parent_wt_id=wt_id,
                ladder_rung="R0_WT",
                mutation_set="WT",
                oracle_seed=1,
                seq=wt_seq,
            ),
            "design_id": f"{wt_id}_R0_WT",
            "active_arm": active_arm,
            "best_fusion_term": anc["best_fusion_term"],
            "d_term_n624_glycent": anc["d_term_n624_glycent"],
            "sequence": wt_seq,
            "is_ctl": 0,
            "stabddg_mean": 0.0,
            "stabddg_sd": 0.0,
            "thermompnn_ddg_fold": 0.0,
            "tmol_delta_dE_bind": 0.0,
            "rung_in_target_bin": 1,
        }
    ]
    for sr in chosen_r1_r3:
        rung = str(sr["ladder_rung"])
        reps.append(
            {
                **sr,
                **w10.make_lineage_fields(
                    module_role="M2_052_LADDER",
                    parent_backbone_id=bb_id,
                    sequence_track=str(anc["sequence_track"]),
                    parent_wt_id=wt_id,
                    ladder_rung=rung,
                    mutation_set=str(sr["mutation_set"]),
                    oracle_seed=1,
                    seq=str(sr["sequence"]),
                ),
                "design_id": f"{wt_id}_{rung}",
                "active_arm": active_arm,
                "best_fusion_term": anc["best_fusion_term"],
                "d_term_n624_glycent": anc["d_term_n624_glycent"],
                "is_ctl": 0,
            }
        )
    if r5_ctl is None:
        raise RuntimeError(f"Missing R5_ctl in {f0_dir / 'ladder_candidates.tsv'}")
    reps.append(
        {
            **r5_ctl,
            **w10.make_lineage_fields(
                module_role="M2_052_LADDER",
                parent_backbone_id=bb_id,
                sequence_track="m2_r5_ctl",
                parent_wt_id=wt_id,
                ladder_rung="R5_ctl",
                mutation_set=str(r5_ctl["mutation_set"]),
                oracle_seed=1,
                seq=str(r5_ctl["sequence"]),
            ),
            "design_id": f"{wt_id}_R5_ctl",
            "active_arm": active_arm,
            "best_fusion_term": anc["best_fusion_term"],
            "d_term_n624_glycent": anc["d_term_n624_glycent"],
            "is_ctl": 1,
            "stabddg_mean": "",
            "stabddg_sd": "",
            "thermompnn_ddg_fold": "",
            "tmol_delta_dE_bind": "",
            "rung_in_target_bin": "",
        }
    )

    _verify_052_ladder_rows_hygiene(reps)

    arm_cfg = b1.ARM_TARGET_CONFIG[active_arm]
    p_start, p_end, p_cys, _, _ = arm_cfg["primary_span"]
    prim_seq, prim_msa = b1.slice_factor_c_span_msa(
        Path(args.full_bare_json), fb_start=p_start, fb_end=p_end, expected_cys=p_cys
    )
    prim_msa = (prim_msa[0], "", [])

    runner = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=b1.F0_AF3_BUCKETS,
    )
    ladder_rows: list[dict[str, Any]] = []
    rung_pose_ok: dict[str, int] = {}
    try:
        r0_cif: Path | None = None
        for rep in reps:
            did = str(rep["design_id"])
            bseq = str(rep["sequence"]).strip().upper()
            jn = f"{did}_bare_pose_s1".lower()
            pl = b1.build_batch1_af3_json(
                name=jn,
                target_seq=prim_seq,
                target_msa_fields=prim_msa,
                binder_seq=bseq,
                binder_msa_fields=(f">B\n{bseq}\n", "", []),
                glycan_anchors_1based=(),
                seed=1,
            )
            cp, sm, _ = rec._run_or_load_af3(runner, f0_dir / "af3_pose", jn, pl)
            if rep["ladder_rung"] == "R0_WT":
                r0_cif = cp
                pose_rmsd = 0.0
            else:
                pose_rmsd = b1._compute_binder_pose_rmsd_on_target(
                    cp,
                    r0_cif or Path(anc["primary_cif"]),
                    target_fb_start=p_start,
                    anchor_ca_ranges=arm_cfg["anchor_ca_ranges"],
                )
            ip = round(float(gb.extract_af3_chain_iptms(sm, bare=True)["glyco_binder_vs_target_iptm"]), 4)
            atoms_p = cc.parse_struct_heavy_atoms(cp)
            a_at = [a for a in atoms_p if str(a["chain"]) == "A"]
            b_xyz = np.asarray([a["xyz"] for a in atoms_p if str(a["chain"]) == "B"], dtype=np.float64)
            fb_off = p_start - 1
            s4_c = b1._pair_atom_hits(
                b_xyz,
                np.asarray(
                    [a["xyz"] for a in a_at if b1.FB_S4_RANGE[0] <= int(a["resnum"]) + fb_off <= b1.FB_S4_RANGE[1]],
                    dtype=np.float64,
                ),
                4.5,
            )
            s5c_c = b1._pair_atom_hits(
                b_xyz,
                np.asarray(
                    [a["xyz"] for a in a_at if b1._in_ranges(int(a["resnum"]) + fb_off, b1.FB_S5_CORE_RANGES)],
                    dtype=np.float64,
                ),
                4.5,
            )
            lccl_c = b1._pair_atom_hits(
                b_xyz,
                np.asarray(
                    [a["xyz"] for a in a_at if b1.FB_LCCL_RANGE[0] <= int(a["resnum"]) + fb_off <= b1.FB_LCCL_RANGE[1]],
                    dtype=np.float64,
                ),
                4.5,
            )
            anc_c = (s4_c + s5c_c) if active_arm == b1.ARM_V3B else lccl_c
            if rep["ladder_rung"] == "R5_ctl":
                gate_ok = b1.evaluate_f0_r5_ctl_pose_gate(ip, anc_c, pose_rmsd)
            else:
                c_ok = (s4_c >= 8 and s5c_c >= 5) if active_arm == b1.ARM_V3B else (lccl_c >= 10)
                gate_ok = int(pose_rmsd <= 1.5 and c_ok)
            rung_pose_ok[str(rep["ladder_rung"])] = gate_ok
            rep.update(
                {
                    "bare_pose_ipTM": ip,
                    "pose_ca_rmsd_to_r0": pose_rmsd,
                    "m2_sushi4_c45": s4_c,
                    "m2_sushi5c_c45": s5c_c,
                    "m2_lccl_c45": lccl_c,
                    "m2_s4s5_c45": anc_c,
                    "pose_gate_ok": gate_ok,
                    "bare_pose_cif": str(cp),
                }
            )
            ladder_rows.append(rep)
    finally:
        m1a._release_af3_runner(runner)
        del runner
        gc.collect()

    w10.write_lineage_tsv(f0_dir / "m2_052_attenuation_ladder.tsv", ladder_rows)
    required_rungs = ("R0_WT", "R1_mild", "R2_mid", "R5_ctl")
    f0_pass = all(rung_pose_ok.get(rk, 0) == 1 for rk in required_rungs)
    breaker = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "parent_wt_id": wt_id,
        "active_arm": active_arm,
        "n_rungs": len(ladder_rows),
        "rung_pose_ok": rung_pose_ok,
        "required_rungs": list(required_rungs),
        "f0_052_breaker_pass": bool(f0_pass),
        "calibration": {**cal_vals, "sign_calibration_ok": bool(sign_ok), **rank_meta},
    }
    _write_json(f0_dir / "f0_052_breaker.json", breaker)
    LOG.info("stage_f0_052_select_and_af3 DONE: %d rungs, breaker_pass=%s (%s)", len(ladder_rows), f0_pass, rung_pose_ok)
    if not f0_pass and not getattr(args, "no_fail_breaker", False):
        LOG.error("Stage A 052 attenuation breaker HALT (exit 2): %s", json.dumps(breaker))
        return 2
    return 0


def cmd_stage_f0_052(args: argparse.Namespace) -> int:
    """Convenience entry point running `prep` (if needed) + `select_and_af3` cleanly."""
    f0_dir = Path(args.run) / "f0_052"
    if not (f0_dir / "ladder_candidates.tsv").exists() or not (f0_dir / "selected_052_anchor.json").exists():
        rc = cmd_stage_f0_052_prep(args)
        if rc != 0:
            return rc
    return cmd_stage_f0_052_select_and_af3(args)


# ---------------- Stage B: 14-Construct Multi-Backbone Panel Assembly ----------------
def _build_preview_052_ladder_for_dry_check(m2_052_wt: str) -> list[dict[str, Any]]:
    """In-memory deterministic 0/0/0 preview ladder for pre-F0 `dry_check` (never written to disk)."""
    s = str(m2_052_wt).strip().upper()

    def _mutate_positions(pos_aas: Sequence[tuple[int, str]]) -> str:
        ch = list(s)
        for p1, aa in pos_aas:
            ch[p1 - 1] = aa
        cand = "".join(ch)
        if w10.count_seq_hygiene(cand)["hygiene_000_ok"] != 1:
            raise ValueError(f"Preview 052 mutant failed 0/0/0 hygiene: {pos_aas}")
        return cand

    # Pick first non-Ala, non-Pro, non-Cys surface positions cleanly
    non_ala = [i + 1 for i, c in enumerate(s) if c not in ("A", "C", "P", "N")]
    r1_seq = _mutate_positions([(non_ala[1], "A")])
    r2_seq = _mutate_positions([(non_ala[1], "A"), (non_ala[3], "A")])
    r3_seq = _mutate_positions([(non_ala[1], "A"), (non_ala[5], "A")])
    r5 = b1.build_pan_interface_r5_ctl(s, core_positions=non_ala[:12], rim_residues=non_ala[12:24])
    return [
        {"ladder_rung": "R0_WT", "sequence": s, "mutation_set": "WT"},
        {"ladder_rung": "R1_mild", "sequence": r1_seq, "mutation_set": f"{s[non_ala[1]-1]}{non_ala[1]}A"},
        {"ladder_rung": "R2_mid", "sequence": r2_seq, "mutation_set": f"{s[non_ala[1]-1]}{non_ala[1]}A,{s[non_ala[3]-1]}{non_ala[3]}A"},
        {"ladder_rung": "R3_weak", "sequence": r3_seq, "mutation_set": f"{s[non_ala[1]-1]}{non_ala[1]}A,{s[non_ala[5]-1]}{non_ala[5]}A"},
        {"ladder_rung": "R5_ctl", "sequence": str(r5["sequence"]), "mutation_set": str(r5["mutation_set"])},
    ]


def _extract_exact_construct_from_tsv(
    rows: Sequence[Mapping[str, Any]],
    *,
    design_id: str,
    short_tag: str,
    match_design_id: str | None = None,
    match_probe_tag: str | None = None,
    m2_bb: str,
    m2_rung: str,
    m1_tag: str,
) -> dict[str, Any]:
    """Load an exact validated fusion sequence + coordinates from an existing repo summary TSV."""
    hit: Mapping[str, Any] | None = None
    for r in rows:
        did = str(r.get("design_id") or "").strip()
        ptag = str(r.get("probe_tag") or "").strip()
        if match_design_id and did == match_design_id:
            hit = r
            break
        if match_probe_tag and (ptag == match_probe_tag or did.endswith(f"__{match_probe_tag}")):
            hit = r
            break
    if hit is None:
        raise KeyError(f"Could not find construct match_design_id={match_design_id!r} / match_probe_tag={match_probe_tag!r}")

    seq = str(hit["sequence"]).strip().upper()
    m2_s, m2_e = int(hit["m2_start"]), int(hit["m2_end"])
    lnk_s, lnk_e = int(hit["linker_start"]), int(hit["linker_end"])
    m1_s, m1_e = int(hit["m1_start"]), int(hit["m1_end"])
    m2_seq = seq[m2_s - 1 : m2_e]
    lnk_seq = seq[lnk_s - 1 : lnk_e]
    m1_seq = seq[m1_s - 1 : m1_e]
    lnk_id = str(hit.get("linker_id") or f"L{len(lnk_seq)}_{lnk_seq}")
    item = defus._assemble_panel_construct(
        design_id=design_id,
        short_tag=short_tag,
        m2_bb=m2_bb,
        m2_rung=m2_rung,
        m2_seq=m2_seq,
        m1_tag=m1_tag,
        m1_seq=m1_seq,
        linker_id=lnk_id,
        linker_seq=lnk_seq,
        m2_c3_override=None,
        m1_n3_override=None,
        is_ctl=0,
        control_type="",
        is_gal3c_7a_ctl=0,
    )
    assert item["sequence"] == seq, f"{design_id}: sequence mismatch vs source TSV!"
    item["sequence_track"] = "wt_lectin_fusion"
    item["source_design_id"] = str(hit.get("design_id") or "")
    return item


def build_final_full994_panel(
    *,
    de_m1a_tsv: Path,
    m2_052_ladder_rows: Sequence[Mapping[str, Any]],
    m2_099_ladder_tsv: Path,
    f1_opt_tsv: Path,
    f1_de_tsv: Path,
    probe_tsv: Path,
    dual_evolved_tsv: Path,
) -> list[dict[str, Any]]:
    """Dynamically assemble the exact 14-construct panel (6 `052` + 4 `099` + 4 matched controls)."""
    m1_rows = gb.read_tsv(Path(de_m1a_tsv))
    lad_099_rows = gb.read_tsv(Path(m2_099_ladder_tsv))
    opt_rows = gb.read_tsv(Path(f1_opt_tsv))
    de_rows = gb.read_tsv(Path(f1_de_tsv))
    probe_rows = gb.read_tsv(Path(probe_tsv))
    dual_ev_rows = gb.read_tsv(Path(dual_evolved_tsv))

    def _find_m1(sub: str) -> str:
        r = next((x for x in m1_rows if sub in str(x.get("design_id") or "")), None)
        if r is None or not str(r.get("sequence") or "").strip():
            raise KeyError(f"Missing M1 variant {sub!r} in {de_m1a_tsv}")
        return str(r["sequence"]).strip().upper()

    m1_c03 = _find_m1("WT_LECTIN-Gal3C-DE_g08_c03")
    m1_c08 = _find_m1("WT_LECTIN-Gal3C-DE_g08_c08")
    m1_7a = m1a.GAL3C_C173S_7A_SEQ

    def _find_rung(rows: Sequence[Mapping[str, Any]], rung: str, label: str) -> str:
        r = next((x for x in rows if str(x.get("ladder_rung") or "").strip() == rung), None)
        if r is None or not str(r.get("sequence") or "").strip():
            raise KeyError(f"Missing M2 ladder rung {rung!r} in {label}")
        return str(r["sequence"]).strip().upper()

    _verify_052_ladder_rows_hygiene(m2_052_ladder_rows)
    m2_052_r0 = _find_rung(m2_052_ladder_rows, "R0_WT", "052_ladder")
    m2_052_r1 = _find_rung(m2_052_ladder_rows, "R1_mild", "052_ladder")
    m2_052_r2 = _find_rung(m2_052_ladder_rows, "R2_mid", "052_ladder")
    m2_052_r5 = _find_rung(m2_052_ladder_rows, "R5_ctl", "052_ladder")
    m2_099_r5 = _find_rung(lad_099_rows, "R5_ctl", str(m2_099_ladder_tsv))

    lnk_dsasss = defus._extract_linker_and_junctions(opt_rows, target_linker="DSASSS", target_tag="DEg7v3")
    lnk_gsasng = defus._extract_linker_and_junctions(de_rows, target_linker="GSASNG", target_tag="DEg4v1")

    def _make_052(
        design_id: str,
        short_tag: str,
        m2_rung: str,
        m2_seq: str,
        m1_tag: str,
        m1_seq: str,
        lnk: Mapping[str, str],
        *,
        is_ctl: int = 0,
        control_type: str = "",
        is_gal3c_7a_ctl: int = 0,
    ) -> dict[str, Any]:
        # Preserve 052's native C-term residues & M1 N-term identically to dual_evolved_fusion.py
        item = defus._assemble_panel_construct(
            design_id=design_id,
            short_tag=short_tag,
            m2_bb="v3b_s4s5_052",
            m2_rung=m2_rung,
            m2_seq=m2_seq,
            m1_tag=m1_tag,
            m1_seq=m1_seq,
            linker_id=lnk["linker_id"],
            linker_seq=lnk["linker_seq"],
            m2_c3_override=None,
            m1_n3_override=None,
            is_ctl=is_ctl,
            control_type=control_type,
            is_gal3c_7a_ctl=is_gal3c_7a_ctl,
        )
        item["sequence_track"] = "wt_lectin_fusion_ctl" if is_ctl else "wt_lectin_fusion"
        return item

    ctl_099_dn = defus._assemble_panel_construct(
        design_id="WT_LECTIN-Gal3C-7A__099_R5__GSASNG_ctl_double_null",
        short_tag="ctl_099_double_null",
        m2_bb="v3b_s4s5_099",
        m2_rung="R5_ctl",
        m2_seq=m2_099_r5,
        m1_tag="Gal3C_7A",
        m1_seq=m1_7a,
        linker_id=lnk_gsasng["linker_id"],
        linker_seq=lnk_gsasng["linker_seq"],
        m2_c3_override=None,
        m1_n3_override=lnk_gsasng["m1_n3"],
        is_ctl=1,
        control_type="double_null_ctl",
        is_gal3c_7a_ctl=1,
    )
    ctl_099_dn["sequence_track"] = "wt_lectin_fusion_ctl"

    panel: list[dict[str, Any]] = [
        # ---- BB #2 (052) Family: 6 candidates ----
        _make_052("WT_LECTIN-Gal3C-DEg08c03__052_R0__DSASSS", "052_R0_DSASSS_c03", "R0_WT", m2_052_r0, "g08_c03", m1_c03, lnk_dsasss),
        _make_052("WT_LECTIN-Gal3C-DEg08c03__052_R0__GSASNG", "052_R0_GSASNG_c03", "R0_WT", m2_052_r0, "g08_c03", m1_c03, lnk_gsasng),
        _make_052("WT_LECTIN-Gal3C-DEg08c03__052_R1__DSASSS", "052_R1_DSASSS_c03", "R1_mild", m2_052_r1, "g08_c03", m1_c03, lnk_dsasss),
        _make_052("WT_LECTIN-Gal3C-DEg08c03__052_R2__DSASSS", "052_R2_DSASSS_c03", "R2_mid", m2_052_r2, "g08_c03", m1_c03, lnk_dsasss),
        _make_052("WT_LECTIN-Gal3C-DEg08c03__052_R1__GSASNG", "052_R1_GSASNG_c03", "R1_mild", m2_052_r1, "g08_c03", m1_c03, lnk_gsasng),
        _make_052("WT_LECTIN-Gal3C-DEg08c08__052_R1__DSASSS", "052_R1_DSASSS_c08", "R1_mild", m2_052_r1, "g08_c08", m1_c08, lnk_dsasss),
        # ---- BB #1 (099) Family: 4 candidates (exact repo TSV sequences) ----
        _extract_exact_construct_from_tsv(
            probe_rows,
            design_id="WT_LECTIN-Gal3C-WT__099_R2__DEg4v1",
            short_tag="099_R2_DEg4v1_WT",
            match_probe_tag="DEg4v1",
            m2_bb="v3b_s4s5_099",
            m2_rung="R2_mid",
            m1_tag="WT_Gal3C",
        ),
        _extract_exact_construct_from_tsv(
            probe_rows,
            design_id="WT_LECTIN-Gal3C-WT__099_R2__DEg3v6",
            short_tag="099_R2_DEg3v6_WT",
            match_probe_tag="DEg3v6",
            m2_bb="v3b_s4s5_099",
            m2_rung="R2_mid",
            m1_tag="WT_Gal3C",
        ),
        _extract_exact_construct_from_tsv(
            dual_ev_rows,
            design_id="WT_LECTIN-Gal3C-WT__099_R2__DSASSS",
            short_tag="099_R2_DSASSS_WT",
            match_design_id="WT_LECTIN-Gal3C-WT__099_R2__DSASSS",
            m2_bb="v3b_s4s5_099",
            m2_rung="R2_mid",
            m1_tag="WT_Gal3C",
        ),
        _extract_exact_construct_from_tsv(
            dual_ev_rows,
            design_id="WT_LECTIN-Gal3C-DEg08c03__099_R2__GSASNG",
            short_tag="099_R2_GSASNG_c03",
            match_design_id="WT_LECTIN-Gal3C-DEg08c03__099_R2__GSASNG",
            m2_bb="v3b_s4s5_099",
            m2_rung="R2_mid",
            m1_tag="g08_c03",
        ),
        # ---- Matched Controls: 4 controls ----
        _make_052(
            "WT_LECTIN-Gal3C-7A__052_R0__DSASSS_ctl_m1_dead",
            "ctl_052_m1_dead",
            "R0_WT",
            m2_052_r0,
            "Gal3C_7A",
            m1_7a,
            lnk_dsasss,
            is_ctl=1,
            control_type="arm_ablation_m1",
            is_gal3c_7a_ctl=1,
        ),
        _make_052(
            "WT_LECTIN-Gal3C-DEg08c03__052_R5__DSASSS_ctl_m2_dead",
            "ctl_052_m2_dead",
            "R5_ctl",
            m2_052_r5,
            "g08_c03",
            m1_c03,
            lnk_dsasss,
            is_ctl=1,
            control_type="arm_ablation_m2",
            is_gal3c_7a_ctl=0,
        ),
        _make_052(
            "WT_LECTIN-Gal3C-7A__052_R5__DSASSS_ctl_double_null",
            "ctl_052_double_null",
            "R5_ctl",
            m2_052_r5,
            "Gal3C_7A",
            m1_7a,
            lnk_dsasss,
            is_ctl=1,
            control_type="double_null_ctl",
            is_gal3c_7a_ctl=1,
        ),
        ctl_099_dn,
    ]
    return panel


# ---------------- Scoring, Selection & His6 Helpers ----------------
def evaluate_full994_seed_dual_geom_ok(geo: Mapping[str, Any]) -> int:
    """Simultaneous intact `full994_n624` geometric gate for one seed."""
    return int(
        _as_int(geo.get("m2_sushi4_c45")) >= 15
        and _as_int(geo.get("m2_sushi5c_c45")) >= 10
        and _as_int(geo.get("m2_ctld_c45"), 999) == 0
        and _as_int(geo.get("m1_n624_gly_c45")) >= 20
        and _as_int(geo.get("full994_clash_22A"), 999) == 0
    )


def evaluate_final_full994_pass(row: Mapping[str, Any]) -> int:
    """Hard intact-proenzyme `full994` AND-gate pass criterion for non-control candidates."""
    if _as_int(row.get("is_ctl")) == 1 or str(row.get("control_type") or "").strip():
        return 0
    return int(
        _as_int(row.get("full994_m2_s4")) >= 15
        and _as_int(row.get("full994_m2_s5c")) >= 10
        and _as_int(row.get("full994_m2_ctld"), 999) == 0
        and _as_int(row.get("full994_m1_n624")) >= 20
        and _as_int(row.get("full994_clash_22A"), 999) == 0
        and _as_float(row.get("full994_n624_glyco_ipTM")) >= 0.30
        and _as_float(row.get("full994_n624_overall_ipTM")) >= 0.35
        and _as_float(row.get("full994_and_gate_delta"), -9.0) >= 0.10
        and _as_int(row.get("apo_noncollapse_ok")) == 1
        and _as_float(row.get("homodimer_ipTM"), 1.0) < 0.25
        and _as_int(row.get("cys_cnt"), 1) == 0
        and _as_int(row.get("sequon_cnt"), 1) == 0
        and _as_int(row.get("m2_pro_cnt"), 1) == 0
        and _as_int(row.get("linker_pro_cnt"), 1) == 0
    )


def evaluate_his6_ok(h6_rec: Mapping[str, Any], *, require_apo: bool = True) -> int:
    """Gate distal C-terminal `His6` verification: hygiene + holo `full994` (`m2_ctld==0`) + apo non-collapse (`<=10`)."""
    hyg_ok = (
        _as_int(h6_rec.get("cys_cnt"), 1) == 0
        and _as_int(h6_rec.get("sequon_cnt"), 1) == 0
        and _as_int(h6_rec.get("pro_cnt"), 0) == 9
        and _as_int(h6_rec.get("m2_pro_cnt"), 1) == 0
        and _as_int(h6_rec.get("linker_pro_cnt"), 1) == 0
    )
    holo_ok = (
        _as_int(h6_rec.get("his6_full994_clash_22A"), 999) == 0
        and _as_int(h6_rec.get("his6_full994_m2_s4")) >= 15
        and _as_int(h6_rec.get("his6_full994_m2_s5c")) >= 10
        and _as_int(h6_rec.get("his6_full994_m2_ctld"), 999) == 0
        and _as_int(h6_rec.get("his6_full994_m1_n624")) >= 20
    )
    if require_apo:
        apo_ok = (
            h6_rec.get("his6_apo_intra_domain_contacts") not in (None, "")
            and _as_int(h6_rec.get("his6_apo_intra_domain_contacts"), 999) <= 10
            and _as_int(h6_rec.get("his6_apo_noncollapse_ok"), 0) == 1
        )
    else:
        apo_ok = True
    return int(hyg_ok and holo_ok and apo_ok)


def select_tier2_top_candidates(
    rows: Sequence[Mapping[str, Any]],
    *,
    max_cands: int = 4,
) -> list[str]:
    """Select top `<= max_cands` non-controls, prioritizing `full994_pass` then `and_gate_delta`, guaranteeing best `052` + `099`."""
    cands = [r for r in rows if _as_int(r.get("is_ctl")) == 0]

    def _rank(r: Mapping[str, Any]) -> tuple[Any, ...]:
        return (
            -_as_int(r.get("full994_pass"), 0),
            -_as_float(r.get("full994_and_gate_delta"), -9.0),
            -_as_float(r.get("full994_n624_overall_ipTM"), 0.0),
            -int(_as_int(r.get("full994_clash_22A"), 999) == 0),
            -_as_float(r.get("full994_n624_glyco_ipTM"), 0.0),
            str(r.get("design_id") or ""),
        )

    cands_sorted = sorted(cands, key=_rank)
    picked: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    for bb_tag in ("v3b_s4s5_052", "v3b_s4s5_099"):
        best_bb = next((r for r in cands_sorted if str(r.get("parent_backbone_id") or "") == bb_tag), None)
        if best_bb is not None and str(best_bb["design_id"]) not in seen and len(picked) < int(max_cands):
            picked.append(best_bb)
            seen.add(str(best_bb["design_id"]))
    for r in cands_sorted:
        if len(picked) >= int(max_cands):
            break
        did = str(r["design_id"])
        if did not in seen:
            picked.append(r)
            seen.add(did)
    picked.sort(key=_rank)
    return [str(r["design_id"]) for r in picked]


def select_his6_champions(
    rows: Sequence[Mapping[str, Any]],
    tier2_ids: Sequence[str],
    *,
    max_champs: int = 2,
) -> list[str]:
    """Select top `<= 2` champions (best `052` + best `099`) from Tier 2a/2b results."""
    t2_set = set(tier2_ids)
    pool = [r for r in rows if str(r.get("design_id") or "") in t2_set and _as_int(r.get("is_ctl")) == 0]
    if not pool:
        pool = [r for r in rows if _as_int(r.get("is_ctl")) == 0]

    def _rank(r: Mapping[str, Any]) -> tuple[Any, ...]:
        return (
            -_as_int(r.get("full994_3seed_pass_count"), 0),
            -_as_int(r.get("full994_pass"), 0),
            -_as_int(r.get("full994_dual_n624_selectivity_ok"), 0),
            -_as_float(r.get("full994_and_gate_delta_3seed_mean"), _as_float(r.get("full994_and_gate_delta"), -9.0)),
            -_as_float(r.get("full994_n624_overall_3seed_mean"), _as_float(r.get("full994_n624_overall_ipTM"), 0.0)),
            str(r.get("design_id") or ""),
        )

    pool_sorted = sorted(pool, key=_rank)
    picked: list[str] = []
    for bb_tag in ("v3b_s4s5_052", "v3b_s4s5_099"):
        best_bb = next((r for r in pool_sorted if str(r.get("parent_backbone_id") or "") == bb_tag), None)
        if best_bb is not None and str(best_bb["design_id"]) not in picked and len(picked) < int(max_champs):
            picked.append(str(best_bb["design_id"]))
    for r in pool_sorted:
        if len(picked) >= int(max_champs):
            break
        did = str(r["design_id"])
        if did not in picked:
            picked.append(did)
    return picked


def build_his6_construct(parent_row: Mapping[str, Any]) -> dict[str, Any]:
    """Append distal C-terminal `GSGHHHHHH` to Gal3C, enforcing hygiene & `<= 1536` `full994_n624` tokens."""
    base_seq = str(parent_row["sequence"]).strip().upper()
    his6_seq = base_seq + HIS6_TAG_SEQ
    did = f"{parent_row['design_id']}_His6"
    m2_s, m2_e = int(parent_row["m2_start"]), int(parent_row["m2_end"])
    lnk_s, lnk_e = int(parent_row["linker_start"]), int(parent_row["linker_end"])
    m1_s, m1_e = int(parent_row["m1_start"]), int(parent_row["m1_end"])
    hyg = defus.verify_dual_evolved_hygiene(
        his6_seq,
        m2_start=m2_s,
        m2_end=m2_e,
        linker_start=lnk_s,
        linker_end=lnk_e,
        m1_start=m1_s,
        m1_end=m1_e,
        is_gal3c_7a_ctl=False,
        label=did,
    )
    if hyg["pro_cnt"] != 9 or HIS6_TAG_SEQ.count("P") != 0:
        raise ValueError(f"{did}: extra Proline detected in His6-tagged fusion (pro_cnt={hyg['pro_cnt']})")
    tok = fp.compute_full994_token_budget(len(his6_seq))
    if int(tok["full994_n624_tokens"]) > fp.FULL994_MAX_TOKENS:
        raise ValueError(f"{did}: full994_n624 tokens {tok['full994_n624_tokens']} > {fp.FULL994_MAX_TOKENS}")
    return {
        "design_id": did,
        "parent_design_id": str(parent_row["design_id"]),
        "short_tag": f"{parent_row['short_tag']}_His6",
        "parent_backbone_id": str(parent_row["parent_backbone_id"]),
        "parent_wt_id": str(parent_row["parent_wt_id"]),
        "ladder_rung": str(parent_row["ladder_rung"]),
        "linker_id": str(parent_row["linker_id"]),
        "linker_seq": str(parent_row["linker_seq"]),
        "m1_variant": str(parent_row["m1_variant"]),
        "sequence": his6_seq,
        "binder_len": len(his6_seq),
        "m2_start": m2_s,
        "m2_end": m2_e,
        "linker_start": lnk_s,
        "linker_end": lnk_e,
        "m1_start": m1_s,
        "m1_end": m1_e,
        "his6_tag": HIS6_TAG_SEQ,
        **hyg,
        **tok,
    }


# ---------------- CLI Stages ----------------
def cmd_dry_check(args: argparse.Namespace) -> int:
    """CPU-only verification of dynamic 052 anchor, 14-construct panel, hygiene, byte-for-byte parity, and <=1536 budgets."""
    print("=== Wave 10 Final Multi-Backbone full994 Panel Dry-Run Check ===")
    anc052 = load_052_anchor_from_tsv(Path(args.m2_bb2_tsv))
    print(f"  [052 Anchor] {anc052['design_id']} len={len(anc052['sequence'])} term={anc052['best_fusion_term']}")

    f0_ladder_path = Path(args.run) / "f0_052" / "m2_052_attenuation_ladder.tsv"
    if f0_ladder_path.exists():
        lad_052 = gb.read_tsv(f0_ladder_path)
        mode = f"post-F0 ({f0_ladder_path})"
    else:
        lad_052 = _build_preview_052_ladder_for_dry_check(anc052["sequence"])
        mode = "pre-F0 (in-memory deterministic preview 052 ladder)"
    print(f"  [052 Ladder Mode] {mode} (n={len(lad_052)} rungs)")

    panel = build_final_full994_panel(
        de_m1a_tsv=Path(args.de_m1a_tsv),
        m2_052_ladder_rows=lad_052,
        m2_099_ladder_tsv=Path(args.m2_099_ladder_tsv),
        f1_opt_tsv=Path(args.f1_opt_tsv),
        f1_de_tsv=Path(args.f1_de_tsv),
        probe_tsv=Path(args.probe_tsv),
        dual_evolved_tsv=Path(args.dual_evolved_tsv),
    )
    cands = [c for c in panel if int(c["is_ctl"]) == 0]
    ctls = [c for c in panel if int(c["is_ctl"]) == 1]
    assert len(panel) == 14 and len(cands) == 10 and len(ctls) == 4, (
        f"Expected 10 cands + 4 ctls = 14, got {len(cands)} + {len(ctls)}"
    )

    # Byte-for-byte parity check for 052_R0_DSASSS_c03 vs dual_evolved_fusion_summary.tsv
    dual_ev_rows = gb.read_tsv(Path(args.dual_evolved_tsv))
    ref_052 = next(
        (r for r in dual_ev_rows if str(r.get("design_id") or "") == "WT_LECTIN-Gal3C-DEg08c03__052_K64A_S35G__DSASSS"),
        None,
    )
    by_tag = {c["short_tag"]: c for c in panel}
    if ref_052 is not None:
        assert by_tag["052_R0_DSASSS_c03"]["sequence"] == str(ref_052["sequence"]).strip().upper(), (
            "052_R0_DSASSS_c03 is NOT byte-for-byte identical to dual_evolved_fusion_summary.tsv!"
        )
        print("  [Parity] 052_R0_DSASSS_c03 == dual_evolved_fusion_summary.tsv (BYTE-FOR-BYTE IDENTICAL)")

    # Verify His6 token budgets & hygiene on both BB #2 (052) and BB #1 (099)
    h6_052 = build_his6_construct(by_tag["052_R0_DSASSS_c03"])
    h6_099 = build_his6_construct(by_tag["099_R2_DEg4v1_WT"])
    max_n624 = max(int(c["full994_n624_tokens"]) for c in panel)
    max_dual = max(int(c["full994_dual_tokens"]) for c in panel)
    print(
        f"  [Token Budgets] max full994_n624={max_n624} <= 1536, max full994_dual={max_dual} <= 1536, "
        f"His6(052)={h6_052['full994_n624_tokens']} <= 1536, His6(099)={h6_099['full994_n624_tokens']} <= 1536"
    )
    for c in panel:
        print(
            f"    - {c['short_tag']:20s} | {c['design_id']} | len={c['binder_len']} "
            f"| n624={c['full994_n624_tokens']} dual={c['full994_dual_tokens']} | ctl={c['control_type'] or 'cand'}"
        )
    print("DRY CHECK PASSED")
    return 0


def cmd_stage_full994_gpu(args: argparse.Namespace) -> int:
    """Stage B (GPU `PY_AF3`): Strict single-runner Sub-phase B1 -> B2 (Tiers 1/2a/2b/2c) -> B3."""
    run = Path(args.run)
    cache_dir = run / "af3_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    f0_ladder_tsv = run / "f0_052" / "m2_052_attenuation_ladder.tsv"
    if not f0_ladder_tsv.exists():
        raise FileNotFoundError(f"Missing Stage A 052 attenuation ladder: {f0_ladder_tsv}")
    lad_052 = gb.read_tsv(f0_ladder_tsv)

    panel = build_final_full994_panel(
        de_m1a_tsv=Path(args.de_m1a_tsv),
        m2_052_ladder_rows=lad_052,
        m2_099_ladder_tsv=Path(args.m2_099_ladder_tsv),
        f1_opt_tsv=Path(args.f1_opt_tsv),
        f1_de_tsv=Path(args.f1_de_tsv),
        probe_tsv=Path(args.probe_tsv),
        dual_evolved_tsv=Path(args.dual_evolved_tsv),
    )

    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    fb_seq, fb_msa = fp._load_full_bare_target(Path(args.full_bare_json))
    gal3c_payload = json.loads(Path(args.gal3c_msa_json).read_text(encoding="utf-8"))

    # Precompute & assert chimeric MSAs (pairedMsa == "" and templates == [] unconditionally)
    msa_by_id: dict[str, tuple[str, str, list[Any]]] = {}
    for c in panel:
        b_msa = defus.build_dual_evolved_chimeric_msa(
            gal3c_payload,
            full_fusion_seq=c["sequence"],
            m1_start_1based=int(c["m1_start"]),
            m1_end_1based=int(c["m1_end"]),
            is_gal3c_7a_ctl=bool(int(c["is_gal3c_7a_ctl"])),
        )
        assert b_msa[1] == "" and b_msa[2] == [], f"pairedMsa/templates leaked for {c['design_id']}"
        msa_by_id[str(c["design_id"])] = b_msa

    rows_by_id: dict[str, dict[str, Any]] = {}

    # ---------------- Sub-phase B1: apo + homodimer (buckets=(256, 512)) ----------------
    runner_b1 = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=SUBPHASE_B1_BUCKETS,
    )
    try:
        for c in panel:
            did = str(c["design_id"])
            seq = str(c["sequence"])
            b_msa = msa_by_id[did]
            m2_rng = (int(c["m2_start"]), int(c["m2_end"]))
            m1_rng = (int(c["m1_start"]), int(c["m1_end"]))

            # 1) Apo monomer (bucket 256)
            jn_apo = f"{did}_apo_s1".lower()
            pl_apo = b1.build_batch1_af3_json(
                name=jn_apo,
                target_seq=None,
                target_msa_fields=None,
                binder_seq=seq,
                binder_msa_fields=b_msa,
                seed=1,
            )
            cp_apo, _, cf_apo = rec._run_or_load_af3(runner_b1, cache_dir / "apo", jn_apo, pl_apo)
            apo_m = cs.compute_apo_intra_domain_contacts(cp_apo, m2_range=m2_rng, m1_range=m1_rng)
            apo_m1_plddt = b1.compute_span_plddt(cf_apo, cp_apo, chain_id="B", res_range=m1_rng)
            apo_m2_plddt = b1.compute_span_plddt(cf_apo, cp_apo, chain_id="B", res_range=m2_rng)
            apo_plddt = round(100.0 * float(hall_score.compute_plddt(cf_apo, chain_id="B")), 2)

            # 2) Homodimer (bucket 512)
            jn_hd = f"{did}_homodimer_s1".lower()
            pl_hd = b1.build_batch1_af3_json(
                name=jn_hd,
                target_seq=None,
                target_msa_fields=None,
                binder_seq=seq,
                binder_msa_fields=b_msa,
                homodimer=True,
                seed=1,
            )
            _, sm_hd, _ = rec._run_or_load_af3(runner_b1, cache_dir / "homodimer", jn_hd, pl_hd)
            hd_iptm = round(float(sm_hd.get("iptm") or 0.0), 4)

            row: dict[str, Any] = {
                **w10.make_lineage_fields(
                    module_role="FUSION_FINAL_FULL994",
                    parent_backbone_id=str(c["parent_backbone_id"]),
                    sequence_track=str(c["sequence_track"]),
                    parent_wt_id=str(c["parent_wt_id"]),
                    ladder_rung=str(c["ladder_rung"]),
                    mutation_set=f"{c['m1_variant']}+{c['linker_seq']}",
                    linker_id=str(c["linker_id"]),
                    oracle_seed="1",
                    seq=seq,
                ),
                **{
                    k: c[k]
                    for k in (
                        "design_id", "short_tag", "m1_variant", "m2_variant",
                        "linker_seq", "linker_len", "topology", "best_fusion_term",
                        "binder_len", "m2_start", "m2_end", "linker_start", "linker_end",
                        "m1_start", "m1_end", "is_ctl", "control_type", "is_gal3c_7a_ctl",
                        "m2_pro_cnt", "linker_pro_cnt", "canonical_7_pocket_ok",
                        "full994_n624_tokens", "full994_dual_tokens",
                    )
                },
                "sequence": seq,
                "active_arm": b1.ARM_V3B,
                **apo_m,
                "apo_pLDDT": apo_plddt,
                "apo_m1_pLDDT": apo_m1_plddt,
                "apo_m2_pLDDT": apo_m2_plddt,
                "homodimer_ipTM": hd_iptm,
                "apo_cif": str(cp_apo),
            }
            rows_by_id[did] = row
            LOG.info(
                "[B1 %s] apo_intra=%d apo_ok=%d apo_pLDDT=%.1f (M1=%.1f M2=%.1f) hd_ipTM=%.3f",
                c["short_tag"], row["apo_intra_domain_contacts"], row["apo_noncollapse_ok"],
                apo_plddt, apo_m1_plddt, apo_m2_plddt, hd_iptm,
            )
    finally:
        m1a._release_af3_runner(runner_b1)
        del runner_b1
        gc.collect()

    # ---------------- Sub-phase B2: Intact full994 Tiers 1, 2a, 2b, 2c (buckets=(1280, 1536)) ----------------
    his6_records: list[dict[str, Any]] = []
    his6_msas: dict[str, tuple[str, str, list[Any]]] = {}

    runner_b2 = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=SUBPHASE_B2_BUCKETS,
    )
    try:
        # ---- Tier 1: seed=1 full994_n624 + full994_bare on ALL 14 constructs ----
        for c in panel:
            did = str(c["design_id"])
            row = rows_by_id[did]
            seq = str(row["sequence"])
            b_msa = msa_by_id[did]
            m2_rng = (int(row["m2_start"]), int(row["m2_end"]))
            m1_rng = (int(row["m1_start"]), int(row["m1_end"]))

            jn_fn = f"{did}_full994_n624_s1".lower()
            pl_fn = b1.build_batch1_af3_json(
                name=jn_fn,
                target_seq=fb_seq,
                target_msa_fields=fb_msa,
                binder_seq=seq,
                binder_msa_fields=b_msa,
                glycan_anchors_1based=(fp.FULL994_N624_POS,),
                seed=1,
            )
            cp_fn, sm_fn, _ = rec._run_or_load_af3(runner_b2, cache_dir / "full994_n624", jn_fn, pl_fn)
            ip_fn = b1.extract_decomposed_fusion_iptms(sm_fn, glycan_mode="n624")
            geo_fn = fp.score_full994_holo_geometry(
                cp_fn, full_bare_atoms, m1_range=m1_rng, m2_range=m2_rng, glycan_mode="n624"
            )

            jn_fb = f"{did}_full994_bare_s1".lower()
            pl_fb = b1.build_batch1_af3_json(
                name=jn_fb,
                target_seq=fb_seq,
                target_msa_fields=fb_msa,
                binder_seq=seq,
                binder_msa_fields=b_msa,
                glycan_anchors_1based=(),
                seed=1,
            )
            cp_fb, sm_fb, _ = rec._run_or_load_af3(runner_b2, cache_dir / "full994_bare", jn_fb, pl_fb)
            ip_fb = b1.extract_decomposed_fusion_iptms(sm_fb, glycan_mode="bare")

            and_delta = round(float(ip_fn["overall_ipTM"]) - float(ip_fb["overall_ipTM"]), 4)
            s1_geom_ok = evaluate_full994_seed_dual_geom_ok(geo_fn)

            row.update(
                {
                    # Canonical intact full994 Tier-1 metrics
                    "full994_m2_s4": int(geo_fn["m2_sushi4_c45"]),
                    "full994_m2_s5c": int(geo_fn["m2_sushi5c_c45"]),
                    "full994_m2_ctld": int(geo_fn["m2_ctld_c45"]),
                    "full994_m1_n624": int(geo_fn["m1_n624_gly_c45"]),
                    "full994_clash_22A": int(geo_fn["full994_clash_22A"]),
                    "full994_ctld_hinge_rmsd": float(geo_fn["ctld_hinge_rmsd"]),
                    "full994_n624_prot_ipTM": float(ip_fn["prot_ipTM"]),
                    "full994_n624_glyco_ipTM": float(ip_fn["m1_glyco_ipTM"]),
                    "full994_n624_overall_ipTM": float(ip_fn["overall_ipTM"]),
                    "full994_bare_overall_ipTM": float(ip_fb["overall_ipTM"]),
                    "full994_bare_prot_ipTM": float(ip_fb["prot_ipTM"]),
                    "full994_and_gate_delta": and_delta,
                    # Argon `linked_fusion` mirror columns (intact full994 geometry)
                    "m2_sushi4_c45": int(geo_fn["m2_sushi4_c45"]),
                    "m2_sushi5c_c45": int(geo_fn["m2_sushi5c_c45"]),
                    "m2_s4s5_c45": int(geo_fn["m2_sushi4_c45"]) + int(geo_fn["m2_sushi5c_c45"]),
                    "m2_ctld_c45": int(geo_fn["m2_ctld_c45"]),
                    "m1_n624_gly_c45": int(geo_fn["m1_n624_gly_c45"]),
                    "fusion_n523_gly_c45": "",
                    "dual_engagement_ok": s1_geom_ok,
                    # Tier 2a placeholders
                    "n_full994_seeds": 1,
                    "full994_n624_overall_3seed_mean": "",
                    "full994_n624_overall_3seed_min": "",
                    "full994_bare_overall_3seed_mean": "",
                    "full994_and_gate_delta_3seed_mean": "",
                    "full994_3seed_pass_count": "",
                    # Tier 2b placeholders
                    "full994_dual_evaluated": 0,
                    "full994_dual_m2_s4": "",
                    "full994_dual_m2_s5c": "",
                    "full994_dual_m2_ctld": "",
                    "full994_dual_m1_n624": "",
                    "full994_dual_m1_n523": "",
                    "full994_dual_clash_22A": "",
                    "full994_dual_overall_ipTM": "",
                    "full994_dual_prot_ipTM": "",
                    "full994_dual_m1_n624_ipTM": "",
                    "full994_dual_m1_n523_ipTM": "",
                    "full994_dual_n624_selectivity_ok": "",
                    # Tier 2c + B3 His6 placeholders
                    "his6_evaluated": 0,
                    "his6_full994_m2_s4": "",
                    "his6_full994_m2_s5c": "",
                    "his6_full994_m2_ctld": "",
                    "his6_full994_m1_n624": "",
                    "his6_full994_clash_22A": "",
                    "his6_full994_overall_ipTM": "",
                    "his6_ok": "",
                    "his6_apo_intra_domain_contacts": "",
                    "his6_apo_noncollapse_ok": "",
                    "his6_apo_pLDDT": "",
                    # Paths
                    "full994_n624_cif": str(cp_fn),
                    "full994_bare_cif": str(cp_fb),
                    "full994_dual_cif": "",
                    "_s1_geo": geo_fn,
                    "_s1_ip_fn": ip_fn,
                    "_s1_ip_fb": ip_fb,
                }
            )
            row["full994_pass"] = evaluate_final_full994_pass(row)
            if _as_int(row["is_ctl"]) == 0:
                row["dual_engagement_ok"] = int(row["full994_pass"])
            LOG.info(
                "[B2-T1 %s] pass=%d s4=%d s5c=%d ctld=%d m1=%d cl22=%d gly=%.3f ov=%.3f bare=%.3f d=%.3f",
                row["short_tag"], row["full994_pass"], row["full994_m2_s4"], row["full994_m2_s5c"],
                row["full994_m2_ctld"], row["full994_m1_n624"], row["full994_clash_22A"],
                row["full994_n624_glyco_ipTM"], row["full994_n624_overall_ipTM"],
                row["full994_bare_overall_ipTM"], row["full994_and_gate_delta"],
            )

        # ---- Tier 2a: 3-seed confirmation (s2, s3) on top <= 4 candidates ----
        ordered_rows = [rows_by_id[str(c["design_id"])] for c in panel]
        tier2_ids = select_tier2_top_candidates(ordered_rows, max_cands=int(args.top_tier2))
        LOG.info("Tier 2a 3-seed confirmation subset (%d): %s", len(tier2_ids), tier2_ids)

        for did in tier2_ids:
            row = rows_by_id[did]
            seq = str(row["sequence"])
            b_msa = msa_by_id[did]
            m2_rng = (int(row["m2_start"]), int(row["m2_end"]))
            m1_rng = (int(row["m1_start"]), int(row["m1_end"]))

            n624_ovs = [float(row["_s1_ip_fn"]["overall_ipTM"])]
            bare_ovs = [float(row["_s1_ip_fb"]["overall_ipTM"])]
            seed_pass_flags = [evaluate_full994_seed_dual_geom_ok(row["_s1_geo"])]

            for s_idx in (2, 3):
                jn_fn = f"{did}_full994_n624_s{s_idx}".lower()
                pl_fn = b1.build_batch1_af3_json(
                    name=jn_fn,
                    target_seq=fb_seq,
                    target_msa_fields=fb_msa,
                    binder_seq=seq,
                    binder_msa_fields=b_msa,
                    glycan_anchors_1based=(fp.FULL994_N624_POS,),
                    seed=s_idx,
                )
                cp_fn, sm_fn, _ = rec._run_or_load_af3(runner_b2, cache_dir / "full994_n624", jn_fn, pl_fn)
                ip_fn = b1.extract_decomposed_fusion_iptms(sm_fn, glycan_mode="n624")
                geo_fn = fp.score_full994_holo_geometry(
                    cp_fn, full_bare_atoms, m1_range=m1_rng, m2_range=m2_rng, glycan_mode="n624"
                )

                jn_fb = f"{did}_full994_bare_s{s_idx}".lower()
                pl_fb = b1.build_batch1_af3_json(
                    name=jn_fb,
                    target_seq=fb_seq,
                    target_msa_fields=fb_msa,
                    binder_seq=seq,
                    binder_msa_fields=b_msa,
                    glycan_anchors_1based=(),
                    seed=s_idx,
                )
                _, sm_fb, _ = rec._run_or_load_af3(runner_b2, cache_dir / "full994_bare", jn_fb, pl_fb)
                ip_fb = b1.extract_decomposed_fusion_iptms(sm_fb, glycan_mode="bare")

                n624_ovs.append(float(ip_fn["overall_ipTM"]))
                bare_ovs.append(float(ip_fb["overall_ipTM"]))
                seed_pass_flags.append(evaluate_full994_seed_dual_geom_ok(geo_fn))

            row["oracle_seed"] = "1,2,3"
            row["n_full994_seeds"] = len(n624_ovs)
            row["full994_n624_overall_3seed_mean"] = round(float(np.mean(n624_ovs)), 4)
            row["full994_n624_overall_3seed_min"] = round(float(min(n624_ovs)), 4)
            row["full994_bare_overall_3seed_mean"] = round(float(np.mean(bare_ovs)), 4)
            row["full994_and_gate_delta_3seed_mean"] = round(
                float(np.mean([a - b for a, b in zip(n624_ovs, bare_ovs)])), 4
            )
            row["full994_3seed_pass_count"] = int(sum(seed_pass_flags))
            LOG.info(
                "[B2-T2a %s] 3seed_pass=%d/3 n624_mean=%.3f(min=%.3f) bare_mean=%.3f delta_mean=%.3f",
                row["short_tag"], row["full994_3seed_pass_count"], row["full994_n624_overall_3seed_mean"],
                row["full994_n624_overall_3seed_min"], row["full994_bare_overall_3seed_mean"],
                row["full994_and_gate_delta_3seed_mean"],
            )

        # ---- Tier 2b: Intact full994_dual (N523+N624) on top <= 4 + ctl_052_m2_dead ----
        dual_ids = list(tier2_ids)
        ctl_m2_id = "WT_LECTIN-Gal3C-DEg08c03__052_R5__DSASSS_ctl_m2_dead"
        if ctl_m2_id in rows_by_id and ctl_m2_id not in dual_ids:
            dual_ids.append(ctl_m2_id)
        LOG.info("Tier 2b intact full994_dual subset (%d): %s", len(dual_ids), dual_ids)

        for did in dual_ids:
            row = rows_by_id[did]
            seq = str(row["sequence"])
            b_msa = msa_by_id[did]
            m2_rng = (int(row["m2_start"]), int(row["m2_end"]))
            m1_rng = (int(row["m1_start"]), int(row["m1_end"]))

            jn_fd = f"{did}_full994_dual_s1".lower()
            pl_fd = b1.build_batch1_af3_json(
                name=jn_fd,
                target_seq=fb_seq,
                target_msa_fields=fb_msa,
                binder_seq=seq,
                binder_msa_fields=b_msa,
                glycan_anchors_1based=(fp.FULL994_N523_POS, fp.FULL994_N624_POS),
                seed=1,
            )
            cp_fd, sm_fd, _ = rec._run_or_load_af3(runner_b2, cache_dir / "full994_dual", jn_fd, pl_fd)
            geo_fd = fp.score_full994_holo_geometry(
                cp_fd, full_bare_atoms, m1_range=m1_rng, m2_range=m2_rng, glycan_mode="dual"
            )
            ip_fd = fp.extract_dual_n523_n624_iptms(sm_fd)

            sel_ok = int(int(geo_fd["m1_n624_gly_c45"]) >= 20 and int(geo_fd["m1_n523_gly_c45"]) == 0)
            row["full994_dual_evaluated"] = 1
            row["full994_dual_m2_s4"] = int(geo_fd["m2_sushi4_c45"])
            row["full994_dual_m2_s5c"] = int(geo_fd["m2_sushi5c_c45"])
            row["full994_dual_m2_ctld"] = int(geo_fd["m2_ctld_c45"])
            row["full994_dual_m1_n624"] = int(geo_fd["m1_n624_gly_c45"])
            row["full994_dual_m1_n523"] = int(geo_fd["m1_n523_gly_c45"])
            row["full994_dual_clash_22A"] = int(geo_fd["full994_clash_22A"])
            row["full994_dual_overall_ipTM"] = float(ip_fd["dual_overall_ipTM"])
            row["full994_dual_prot_ipTM"] = float(ip_fd["dual_prot_ipTM"])
            row["full994_dual_m1_n624_ipTM"] = float(ip_fd["dual_m1_n624_ipTM"])
            row["full994_dual_m1_n523_ipTM"] = float(ip_fd["dual_m1_n523_ipTM"])
            row["full994_dual_n624_selectivity_ok"] = sel_ok
            row["fusion_n523_gly_c45"] = int(geo_fd["m1_n523_gly_c45"])
            row["full994_dual_cif"] = str(cp_fd)
            LOG.info(
                "[B2-T2b dual %s] sel_ok=%d s4=%d s5c=%d ctld=%d m1_n624=%d m1_n523=%d cl22=%d ov=%.3f",
                row["short_tag"], sel_ok, row["full994_dual_m2_s4"], row["full994_dual_m2_s5c"],
                row["full994_dual_m2_ctld"], row["full994_dual_m1_n624"], row["full994_dual_m1_n523"],
                row["full994_dual_clash_22A"], row["full994_dual_overall_ipTM"],
            )

        # ---- Tier 2c: Distal His6 (`GSGHHHHHH`) confirmation on top <= 2 champions ----
        his6_ids = select_his6_champions(ordered_rows, tier2_ids, max_champs=int(args.top_his6))
        LOG.info("Tier 2c His6 confirmation champions (%d): %s", len(his6_ids), his6_ids)

        for did in his6_ids:
            row = rows_by_id[did]
            h6 = build_his6_construct(row)
            h6_did = str(h6["design_id"])
            h6_seq = str(h6["sequence"])
            m2_rng = (int(h6["m2_start"]), int(h6["m2_end"]))
            m1_rng = (int(h6["m1_start"]), int(h6["m1_end"]))

            h6_msa = defus.build_dual_evolved_chimeric_msa(
                gal3c_payload,
                full_fusion_seq=h6_seq,
                m1_start_1based=m1_rng[0],
                m1_end_1based=m1_rng[1],
                is_gal3c_7a_ctl=False,
            )
            assert h6_msa[1] == "" and h6_msa[2] == []
            his6_msas[h6_did] = h6_msa

            jn_h6 = f"{h6_did}_full994_n624_s1".lower()
            pl_h6 = b1.build_batch1_af3_json(
                name=jn_h6,
                target_seq=fb_seq,
                target_msa_fields=fb_msa,
                binder_seq=h6_seq,
                binder_msa_fields=h6_msa,
                glycan_anchors_1based=(fp.FULL994_N624_POS,),
                seed=1,
            )
            cp_h6, sm_h6, _ = rec._run_or_load_af3(runner_b2, cache_dir / "his6_full994_n624", jn_h6, pl_h6)
            geo_h6 = fp.score_full994_holo_geometry(
                cp_h6, full_bare_atoms, m1_range=m1_rng, m2_range=m2_rng, glycan_mode="n624"
            )
            ip_h6 = b1.extract_decomposed_fusion_iptms(sm_h6, glycan_mode="n624")

            h6_rec: dict[str, Any] = {
                **w10.make_lineage_fields(
                    module_role="FUSION_FINAL_FULL994_HIS6",
                    parent_backbone_id=str(h6["parent_backbone_id"]),
                    sequence_track="wt_lectin_fusion",
                    parent_wt_id=str(h6["parent_wt_id"]),
                    ladder_rung=str(h6["ladder_rung"]),
                    mutation_set=f"{h6['m1_variant']}+{h6['linker_seq']}+His6",
                    linker_id=str(h6["linker_id"]),
                    oracle_seed="1",
                    seq=h6_seq,
                ),
                **h6,
                "his6_full994_m2_s4": int(geo_h6["m2_sushi4_c45"]),
                "his6_full994_m2_s5c": int(geo_h6["m2_sushi5c_c45"]),
                "his6_full994_m2_ctld": int(geo_h6["m2_ctld_c45"]),
                "his6_full994_m1_n624": int(geo_h6["m1_n624_gly_c45"]),
                "his6_full994_clash_22A": int(geo_h6["full994_clash_22A"]),
                "his6_full994_overall_ipTM": float(ip_h6["overall_ipTM"]),
                "his6_full994_glyco_ipTM": float(ip_h6["m1_glyco_ipTM"]),
                "his6_full994_n624_cif": str(cp_h6),
                "his6_apo_intra_domain_contacts": "",
                "his6_apo_noncollapse_ok": "",
                "his6_apo_pLDDT": "",
                "his6_apo_cif": "",
            }
            h6_ok_holo = evaluate_his6_ok(h6_rec, require_apo=False)
            h6_rec["his6_ok"] = h6_ok_holo

            row["his6_evaluated"] = 1
            row["his6_full994_m2_s4"] = int(geo_h6["m2_sushi4_c45"])
            row["his6_full994_m2_s5c"] = int(geo_h6["m2_sushi5c_c45"])
            row["his6_full994_m2_ctld"] = int(geo_h6["m2_ctld_c45"])
            row["his6_full994_m1_n624"] = int(geo_h6["m1_n624_gly_c45"])
            row["his6_full994_clash_22A"] = int(geo_h6["full994_clash_22A"])
            row["his6_full994_overall_ipTM"] = float(ip_h6["overall_ipTM"])
            row["his6_ok"] = h6_ok_holo
            his6_records.append(h6_rec)
            LOG.info(
                "[B2-T2c His6 %s] holo_ok=%d s4=%d s5c=%d ctld=%d m1=%d cl22=%d ov=%.3f tok=%d",
                h6["short_tag"], h6_ok_holo, h6_rec["his6_full994_m2_s4"], h6_rec["his6_full994_m2_s5c"],
                h6_rec["his6_full994_m2_ctld"], h6_rec["his6_full994_m1_n624"], h6_rec["his6_full994_clash_22A"],
                h6_rec["his6_full994_overall_ipTM"], h6["full994_n624_tokens"],
            )
    finally:
        m1a._release_af3_runner(runner_b2)
        del runner_b2
        gc.collect()

    # ---------------- Sub-phase B3: Fast apo non-collapse check on <= 2 His6 champions (bucket 256) ----------------
    if his6_records:
        runner_b3 = hall_pred.AF3HotRunner(
            jax_cache_dir=args.jax_cache_dir,
            num_recycles=3,
            num_diffusion_samples=1,
            flash_attention="triton",
            buckets=SUBPHASE_B3_BUCKETS,
        )
        try:
            for h6_rec in his6_records:
                h6_did = str(h6_rec["design_id"])
                parent_did = str(h6_rec["parent_design_id"])
                h6_seq = str(h6_rec["sequence"])
                m2_rng = (int(h6_rec["m2_start"]), int(h6_rec["m2_end"]))
                m1_rng = (int(h6_rec["m1_start"]), int(h6_rec["m1_end"]))

                jn_ha = f"{h6_did}_apo_s1".lower()
                pl_ha = b1.build_batch1_af3_json(
                    name=jn_ha,
                    target_seq=None,
                    target_msa_fields=None,
                    binder_seq=h6_seq,
                    binder_msa_fields=his6_msas[h6_did],
                    seed=1,
                )
                cp_ha, _, cf_ha = rec._run_or_load_af3(runner_b3, cache_dir / "his6_apo", jn_ha, pl_ha)
                ha_m = cs.compute_apo_intra_domain_contacts(cp_ha, m2_range=m2_rng, m1_range=m1_rng)
                ha_intra = int(ha_m["apo_intra_domain_contacts"])
                ha_ok = int(ha_m["apo_noncollapse_ok"])
                ha_plddt = round(100.0 * float(hall_score.compute_plddt(cf_ha, chain_id="B")), 2)

                h6_rec["his6_apo_intra_domain_contacts"] = ha_intra
                h6_rec["his6_apo_noncollapse_ok"] = ha_ok
                h6_rec["his6_apo_pLDDT"] = ha_plddt
                h6_rec["his6_apo_cif"] = str(cp_ha)
                h6_final_ok = evaluate_his6_ok(h6_rec, require_apo=True)
                h6_rec["his6_ok"] = h6_final_ok

                rows_by_id[parent_did]["his6_apo_intra_domain_contacts"] = ha_intra
                rows_by_id[parent_did]["his6_apo_noncollapse_ok"] = ha_ok
                rows_by_id[parent_did]["his6_apo_pLDDT"] = ha_plddt
                rows_by_id[parent_did]["his6_ok"] = h6_final_ok
                LOG.info(
                    "[B3 His6-apo %s] intra=%d (<=10 ok=%d) pLDDT=%.1f -> his6_ok=%d",
                    h6_rec["short_tag"], ha_intra, ha_ok, ha_plddt, h6_final_ok,
                )
        finally:
            m1a._release_af3_runner(runner_b3)
            del runner_b3
            gc.collect()

    final_rows = [
        {k: v for k, v in rows_by_id[str(c["design_id"])].items() if not k.startswith("_")}
        for c in panel
    ]
    promoted = [
        r
        for r in final_rows
        if (_as_int(r["is_ctl"]) == 0 and _as_int(r["full994_pass"]) == 1)
        or _as_int(r["is_ctl"]) == 1
    ]
    w10.write_lineage_tsv(run / "final_full994_panel_summary.tsv", final_rows)
    w10.write_lineage_tsv(run / "final_full994_panel_promoted.tsv", promoted)
    w10.write_lineage_tsv(run / "final_full994_panel_his6.tsv", his6_records)
    return 0


def cmd_stage_report(args: argparse.Namespace) -> int:
    """Aggregate Stage A F0 breaker, Stage B summary, His6 table, timings, & Argon audits into JSON."""
    run = Path(args.run)
    summ_p = run / "final_full994_panel_summary.tsv"
    his6_p = run / "final_full994_panel_his6.tsv"
    brk_p = run / "f0_052" / "f0_052_breaker.json"

    rows = gb.read_tsv(summ_p) if summ_p.exists() else []
    his6_rows = gb.read_tsv(his6_p) if his6_p.exists() else []
    f0_breaker = json.loads(brk_p.read_text(encoding="utf-8")) if brk_p.exists() else {}

    cands = [r for r in rows if _as_int(r.get("is_ctl")) == 0]
    ctls = [r for r in rows if _as_int(r.get("is_ctl")) == 1]
    f994_pass = [r for r in cands if _as_int(r.get("full994_pass")) == 1]
    t2a_rows = [r for r in cands if _as_int(r.get("n_full994_seeds"), 1) >= 3]
    t2b_rows = [r for r in rows if _as_int(r.get("full994_dual_evaluated")) == 1]
    t2b_sel_ok = [r for r in cands if _as_int(r.get("full994_dual_n624_selectivity_ok")) == 1]
    his6_ok = [r for r in his6_rows if _as_int(r.get("his6_ok")) == 1]

    audits: dict[str, Any] = {}
    logs_dir = run / "logs"
    if logs_dir.exists():
        for ap in sorted(logs_dir.glob("audit_*.json")):
            try:
                audits[ap.stem] = json.loads(ap.read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                audits[ap.stem] = {"error": str(exc)}
    timings = gb.read_tsv(run / "timings.tsv") if (run / "timings.tsv").exists() else []

    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_dir": str(run),
        "f0_052_breaker": f0_breaker,
        "counts": {
            "total_rows": len(rows),
            "candidates": len(cands),
            "controls": len(ctls),
            "full994_pass": len(f994_pass),
            "tier2a_3seed_evaluated": len(t2a_rows),
            "tier2b_dual_evaluated": len(t2b_rows),
            "tier2b_dual_n624_selectivity_ok": len(t2b_sel_ok),
            "his6_evaluated": len(his6_rows),
            "his6_ok": len(his6_ok),
        },
        "full994_passing_ids": [r["design_id"] for r in f994_pass],
        "his6_rows": his6_rows,
        "summary_rows": rows,
        "argon_audits": audits,
        "timings": timings,
    }
    _write_json(run / "final_full994_panel_report.json", report)
    LOG.info(
        "stage_report DONE: %d/%d full994_pass, %d 3seed, %d dual_sel_ok, %d/%d his6_ok -> %s",
        len(f994_pass), len(cands), len(t2a_rows), len(t2b_sel_ok), len(his6_ok), len(his6_rows),
        run / "final_full994_panel_report.json",
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Wave 10 Final Multi-Backbone Intact full994 + full994_dual + His6 Confirmation Panel"
    )
    ap.add_argument("--run", default=DEFAULT_RUN_DIR)
    ap.add_argument("--de-m1a-tsv", default=DEFAULT_DE_M1A_TSV)
    ap.add_argument("--m2-bb2-tsv", default=DEFAULT_M2_BB2_TSV)
    ap.add_argument("--m2-099-ladder-tsv", default=DEFAULT_M2_099_LADDER_TSV)
    ap.add_argument("--f1-opt-tsv", default=DEFAULT_F1_OPT_TSV)
    ap.add_argument("--f1-de-tsv", default=DEFAULT_F1_DE_TSV)
    ap.add_argument("--probe-tsv", default=DEFAULT_PROBE_TSV)
    ap.add_argument("--dual-evolved-tsv", default=DEFAULT_DUAL_EVOLVED_TSV)
    ap.add_argument("--arm2-a3g3f-cif", default=DEFAULT_ARM2_CIF)
    ap.add_argument("--full-bare-cif", default=DEFAULT_FULL_BARE_CIF)
    ap.add_argument("--full-bare-json", default=DEFAULT_FULL_BARE_JSON)
    ap.add_argument("--gal3c-msa-json", default=DEFAULT_GAL3C_MSA_JSON)
    ap.add_argument("--jax-cache-dir", default=DEFAULT_JAX_CACHE)
    ap.add_argument("--top-tier2", type=int, default=4)
    ap.add_argument("--top-his6", type=int, default=2)
    ap.add_argument("--no-fail-breaker", action="store_true")
    ap.add_argument("--dry-check", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("dry_check")
    sub.add_parser("stage_f0_052_prep")
    sub.add_parser("stage_f0_052_tmol")
    sub.add_parser("stage_f0_052_select_and_af3")
    sub.add_parser("stage_f0_052")
    sub.add_parser("stage_full994_gpu")
    sub.add_parser("stage_report")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(name)s] %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    if args.dry_check or args.cmd == "dry_check":
        return cmd_dry_check(args)
    if args.cmd == "stage_f0_052_prep":
        return cmd_stage_f0_052_prep(args)
    if args.cmd == "stage_f0_052_tmol":
        return cmd_stage_f0_052_tmol(args)
    if args.cmd == "stage_f0_052_select_and_af3":
        return cmd_stage_f0_052_select_and_af3(args)
    if args.cmd == "stage_f0_052":
        return cmd_stage_f0_052(args)
    if args.cmd == "stage_full994_gpu":
        return cmd_stage_full994_gpu(args)
    if args.cmd == "stage_report":
        return cmd_stage_report(args)
    raise SystemExit(
        "Specify subcommand: dry_check | stage_f0_052_prep | stage_f0_052_tmol | "
        "stage_f0_052_select_and_af3 | stage_f0_052 | stage_full994_gpu | stage_report"
    )


if __name__ == "__main__":
    raise SystemExit(main())
