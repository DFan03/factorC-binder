#!/usr/bin/env python3
"""Wave 16b: Multi-Seed Homotrimeric CC-Tri Complex Panel for Top 7 16-A Mini-Gal3 Champions.

Assembles single-gene homotrimeric CC-Tri constructs (chains B, C, D identical; 30-aa CC-Tri stalk
matching `+ctl` `w14c_tb_gal3_n174a_h9_cctri`):
  - Top 4 champions (`64_m02`, `6_m03`, `104_m01`, `113_nat`) x 2 hinges (`H7`, `H9`) = 8 constructs
  - Next 3 champions (`18_nat`, `94_m01`, `74_m02`) x `H9` = 3 constructs
  - Controls: `+ctl` (`w14c_tb_gal3_n174a_h9_cctri`) and `-ctl` (`7A_ctl`) = 2 constructs
Total = 13 constructs.

Staged resumable execution (`.done_phaseA`, `.done_phaseB`, `.done_wave16b`) with `--num_diffusion_samples=5`:
  - Phase A: `pos_n624_a3g3f` + `n624_a3g1f` across 3 seeds (`101, 202, 303`) = 78 AF3 JSONs.
    Pools all 3x5 = 15 samples per (construct, state) by descending `ranking_score`, selecting the
    top covalently-intact sample (`n_broken_glycan_bonds == 0`).
  - Phase B: Advances `+ctl`, `-ctl`, and up to top 6 Phase-A intact `pos` passers to
    glycoform decoys `n624_a3g0f`, `n624_a4g2f_iso1` (`2` seeds `[101, 202]` for designs & `-ctl`,
    `3` seeds `[101, 202, 303]` for `+ctl`; `N523` dropped per 2026-12-01 PI directive) <= 34 AF3 JSONs.
  - Outputs `wave16b_complex_summary.tsv` (compatible with `argon_audit.py --check-round`)
    and `wave16b_complex_scores.json`.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

_THIS_FILE = Path(__file__).resolve()
GLYCO_SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else GLYCO_SCRIPTS_DIR
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(HALL_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import structure  # noqa: E402
import run_wave14b_5state_counterscreen as cs5  # noqa: E402
import run_wave14b_trivalent_designs as w14b  # noqa: E402
import run_wave15_multivalent_s4lock as w15  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402
import wave14_gal_triad_geometry as w14  # noqa: E402
import wave16_overnight_runner as w16r  # noqa: E402


DEFAULT_PROD_DIR = REPO_ROOT / "results" / "wave16_denovo_gal3_prod"
DEFAULT_WORK_RUN_DIR = Path("<DATA_ROOT>/pd/runs/wave16b_16a_homotrimer_ms")

HINGE_H7: str = w14b.HINGE_SEQS.get(7, "EAAAKGS")
HINGE_H9: str = w14b.HINGE_SEQS[9]  # "EAAAKGSGS" (identical to +ctl w14c_tb_gal3_n174a_h9_cctri)

TOP4_CHAMPIONS: tuple[tuple[str, str], ...] = (
    ("64_m02", "w16_16a_cterm_n174a_w16_16a_cterm_n174a_64_generated_m02"),
    ("6_m03", "w16_16a_cterm_n174a_w16_16a_cterm_n174a_6_generated_m03"),
    ("104_m01", "w16_16a_split_nc_n174a_w16_16a_split_nc_n174a_104_generated_m01"),
    ("113_nat", "w16_16a_cterm_n174a_w16_16a_cterm_n174a_113_generated_nat"),
)
NEXT3_CHAMPIONS: tuple[tuple[str, str], ...] = (
    ("18_nat", "w16_16a_cterm_n174a_w16_16a_cterm_n174a_18_generated_nat"),
    ("94_m01", "w16_16a_split_nc_n174a_w16_16a_split_nc_n174a_94_generated_m01"),
    ("74_m02", "w16_16a_cterm_n174a_w16_16a_cterm_n174a_74_generated_m02"),
)

PHASE_A_STATES: tuple[str, ...] = ("pos_n624_a3g3f", "n624_a3g1f")
PHASE_B_STATES: tuple[str, ...] = ("n624_a3g0f", "n624_a4g2f_iso1")
ALL_STATES: tuple[str, ...] = PHASE_A_STATES + PHASE_B_STATES

PHASE_A_SEEDS: tuple[int, ...] = (101, 202, 303)
PHASE_B_SEEDS_DESIGN: tuple[int, ...] = (101, 202)
PHASE_B_SEEDS_POS_CTL: tuple[int, ...] = (101, 202, 303)

TSV_FIELDS: tuple[str, ...] = (
    "cand_id",
    "recipe_id",
    "hinge",
    "is_control",
    "control_role",
    "pos_pass",
    "panel_pass",
    "all_intact",
    "n_intact_samples_pos",
    "best_seed_pos",
    "best_sample_pos",
    "pos_gal_iptm_mean",
    "pos_n_gals_engaged_c45",
    "pos_ch_pi_trp_tyr_gal",
    "pos_o4_hbond_ok",
    "pos_min_gal_o34_dist_A",
    "pos_core_fuc_c45",
    "pos_core_cf_c45",
    "pos_full_bare_clash_3A",
    "a3g1f_pass",
    "a3g1f_intact",
    "a3g1f_n_intact_samples",
    "a3g1f_best_seed",
    "a3g1f_gal_iptm_mean",
    "a3g1f_n_gals_engaged_c45",
    "a3g1f_core_fuc_c45",
    "a3g0f_pass",
    "a3g0f_intact",
    "a3g0f_n_intact_samples",
    "a3g0f_best_seed",
    "a3g0f_gal_iptm_mean",
    "a3g0f_n_gals_engaged_c45",
    "a3g0f_core_fuc_c45",
    "iso1_pass",
    "iso1_intact",
    "iso1_n_intact_samples",
    "iso1_best_seed",
    "iso1_gal_iptm_mean",
    "iso1_n_gals_engaged_c45",
    "iso1_core_fuc_c45",
    "pos_gal_o34_steric_close_contact_DIAGNOSTIC",
    "delta_intra_DIAGNOSTIC_DO_NOT_GATE",
    "intra_comp_iptms_DIAGNOSTIC_DO_NOT_GATE",
)


def load_champion_monomers(prod_dir: Path = DEFAULT_PROD_DIR) -> dict[str, dict[str, Any]]:
    """Load exact sequences and metadata for the 7 target `16-A` Stage-0 champions from `prod_dir`."""
    prod_dir = Path(prod_dir)
    pool_path = prod_dir / "wave16_mpnn_pool.json"
    if not pool_path.exists():
        raise FileNotFoundError(f"Missing {pool_path}")

    pool_raw = json.loads(pool_path.read_text(encoding="utf-8"))
    pool_rows = pool_raw.get("candidates", pool_raw) if isinstance(pool_raw, dict) else pool_raw
    by_id = {str(r["cand_id"]): dict(r) for r in pool_rows}

    # Verify Stage-0 pass status in wave16_stage0_summary.tsv if present
    stage0_pass_set: set[str] | None = None
    s0_tsv = prod_dir / "wave16_stage0_summary.tsv"
    if s0_tsv.exists():
        with s0_tsv.open("r", newline="", encoding="utf-8") as fh:
            stage0_pass_set = {
                str(row["cand_id"])
                for row in csv.DictReader(fh, delimiter="\t")
                if str(row.get("stage0_pass", "")).strip().lower() == "true"
            }

    needed = TOP4_CHAMPIONS + NEXT3_CHAMPIONS
    out: dict[str, dict[str, Any]] = {}
    for short_name, full_cid in needed:
        if full_cid not in by_id:
            raise KeyError(f"Champion {full_cid} ({short_name}) missing from {pool_path}")
        if stage0_pass_set is not None and full_cid not in stage0_pass_set:
            raise ValueError(f"Champion {full_cid} ({short_name}) did not pass Stage-0 in {s0_tsv}")
        out[full_cid] = by_id[full_cid]
    return out


def assemble_16a_homotrimer_cctri(
    *,
    cand_id: str,
    monomer_id: str,
    monomer_seq: str,
    recipe_id: str,
    gal3_mutant: str,
    hinge_label: str,
    hinge_seq: str,
    gal3_msa_json: Path = w16.DEFAULT_GAL3_MSA_JSON,
) -> dict[str, Any]:
    """Assemble one single-gene homotrimeric CC-Tri construct (3 identical B/C/D chains)."""
    seq_m = str(monomer_seq).strip().upper()
    hinge_u = str(hinge_seq).strip().upper()
    hyg_h = w16.check_wave16_sequence_hygiene(hinge_u, label=f"{cand_id}_hinge")
    if not hyg_h["hygiene_ok"]:
        raise ValueError(f"{cand_id} hinge violated 0/0/0 hygiene: {hyg_h}")

    s36_idx0 = w16._find_s36_start_in_seq(seq_m, gal3_mutant=gal3_mutant)
    if s36_idx0 is None:
        raise ValueError(f"{cand_id}: S3-S6 ({gal3_mutant}) missing in monomer sequence")

    full_seq = seq_m + hinge_u + w14b.CC_TRI_SEQ
    nat_pro = [s36_idx0 + w16.GAL3_S3_S6_NATIVE_PRO_1BASED]
    hyg = w16.check_wave16_sequence_hygiene(full_seq, label=cand_id, native_pro_positions_1based=nat_pro)
    if not hyg["hygiene_ok"]:
        raise ValueError(f"{cand_id} violated 0 Cys / 0 de novo Pro / 0 sequon hygiene: {hyg}")

    unp_msa = w16._build_s36_block_diagonal_msa(
        full_seq=full_seq,
        s36_start_idx0=s36_idx0,
        gal3_mutant=gal3_mutant,
        gal3_msa_json=gal3_msa_json,
    )
    chains = [
        {"chain_id": c, "sequence": full_seq, "unpairedMsa": unp_msa, "pairedMsa": "", "templates": []}
        for c in ("B", "C", "D")
    ]
    return {
        "cand_id": cand_id,
        "monomer_id": monomer_id,
        "recipe_id": recipe_id,
        "hinge": hinge_label,
        "hinge_seq": hinge_u,
        "stalk": "CC-Tri",
        "gal3_mutant": gal3_mutant,
        "monomer_len": len(seq_m),
        "subunit_len": len(full_seq),
        "is_control": False,
        "control_role": "",
        "requires_sushi4_lock": False,
        "hygiene": hyg,
        "binder_chains": chains,
    }


def build_wave16b_constructs(
    *,
    prod_dir: Path = DEFAULT_PROD_DIR,
    gal3_msa_json: Path = w16.DEFAULT_GAL3_MSA_JSON,
) -> list[dict[str, Any]]:
    """Build all 13 Wave 16b constructs: 8 (top 4 x H7/H9) + 3 (next 3 x H9) + +ctl + -ctl."""
    monomers = load_champion_monomers(prod_dir=prod_dir)
    constructs: list[dict[str, Any]] = []

    hinge_specs: list[tuple[str, str, str, str]] = []
    for short_name, full_cid in TOP4_CHAMPIONS:
        hinge_specs.append((short_name, full_cid, "H7", HINGE_H7))
        hinge_specs.append((short_name, full_cid, "H9", HINGE_H9))
    for short_name, full_cid in NEXT3_CHAMPIONS:
        hinge_specs.append((short_name, full_cid, "H9", HINGE_H9))

    for short_name, full_cid, h_lbl, h_seq in hinge_specs:
        mrow = monomers[full_cid]
        cid = f"w16b_16a_{short_name}_{h_lbl.lower()}_cctri"
        constructs.append(
            assemble_16a_homotrimer_cctri(
                cand_id=cid,
                monomer_id=full_cid,
                monomer_seq=str(mrow["sequence"]),
                recipe_id=str(mrow["recipe_id"]),
                gal3_mutant=str(mrow.get("gal3_mutant", "N174A")),
                hinge_label=h_lbl,
                hinge_seq=h_seq,
                gal3_msa_json=gal3_msa_json,
            )
        )

    for ctl in w16r._build_complex_controls(gal3_msa_json=gal3_msa_json):
        ctl_copy = dict(ctl)
        ctl_copy.setdefault("hinge", "H9" if ctl_copy["cand_id"].startswith("w14c_") else "H9")
        constructs.append(ctl_copy)
    return constructs


def _resolve_af3_sample_files(sample_dir: Path) -> dict[str, Path] | None:
    """Resolve AF3 sample CIF/JSON files using `w14b.find_af3_sample_files` with bare-filename fallback."""
    files = w14b.find_af3_sample_files(sample_dir)
    if files is None:
        m_cif = sample_dir / "model.cif"
        s_json = sample_dir / "summary_confidences.json"
        c_json = sample_dir / "confidences.json"
        if m_cif.exists() and s_json.exists():
            files = {"cif": m_cif, "summary": s_json}
            if c_json.exists():
                files["confidences"] = c_json
    return files


def _is_af3_job_complete(pred_dir: Path, *, num_samples: int = 5) -> bool:
    """Return True if `pred_dir` already holds `>= num_samples` valid AF3 sample directories."""
    if not pred_dir.is_dir():
        return False
    sample_dirs = sorted(p for p in pred_dir.iterdir() if p.is_dir() and "sample-" in p.name)
    if len(sample_dirs) < max(1, int(num_samples)):
        return False
    n_valid = sum(1 for sdir in sample_dirs if _resolve_af3_sample_files(sdir) is not None)
    return n_valid >= max(1, int(num_samples))


def select_top_intact_across_seeds(
    seed_runs: Sequence[tuple[int, Path, Path]],
    *,
    max_bond_len_A: float = 2.2,
) -> dict[str, Any]:
    """Pool all diffusion samples across multiple AF3 seeds and pick top intact by `ranking_score`."""
    inspected: list[dict[str, Any]] = []
    for seed, pred_dir, af3_json_path in seed_runs:
        if not pred_dir.is_dir():
            continue
        af3_payload = json.loads(af3_json_path.read_text(encoding="utf-8")) if af3_json_path.exists() else None
        sample_dirs = sorted(p for p in pred_dir.iterdir() if p.is_dir() and "sample-" in p.name)
        for sdir in sample_dirs:
            files = _resolve_af3_sample_files(sdir)
            if files is None:
                continue
            cif_p = files["cif"]
            sum_p = files["summary"]
            conf_p = files.get("confidences")
            sum_d = json.loads(sum_p.read_text(encoding="utf-8"))
            rank_sc = float(sum_d.get("ranking_score") or 0.0)
            cx = structure.load_structure(cif_p, target_chain="A", binder_chain="B", glycan_chain_ids=None)
            cov = w14b.check_covalent_glycan_bonds(
                cx,
                af3_json=af3_payload,
                struct_path=cif_p,
                max_bond_A=float(max_bond_len_A),
            )
            inspected.append(
                {
                    "seed": int(seed),
                    "sample_name": sdir.name,
                    "ranking_score": rank_sc,
                    "cif": cif_p,
                    "summary": sum_p,
                    "confidences": (conf_p if conf_p is not None and conf_p.exists() else None),
                    "af3_json": af3_json_path,
                    "n_broken_glycan_bonds": int(cov["n_broken_glycan_bonds"]),
                    "max_glycan_bond_len_A": float(cov["max_bond_len_A"]),
                }
            )
    intact = [s for s in inspected if int(s["n_broken_glycan_bonds"]) == 0]
    intact.sort(key=lambda r: (-float(r["ranking_score"]), int(r["seed"]), str(r["sample_name"])))
    return {
        "best": intact[0] if intact else None,
        "n_intact": len(intact),
        "n_inspected": len(inspected),
    }


def _score_pooled_state(
    *,
    cand: Mapping[str, Any],
    state_name: str,
    seed_runs: Sequence[tuple[int, Path, Path]],
    full_bare_map: structure.FullBareStericMap | None,
    max_bond_len_A: float = 2.2,
    relaxer: Any | None = None,
) -> dict[str, Any]:
    pooled = select_top_intact_across_seeds(seed_runs, max_bond_len_A=max_bond_len_A)
    best = pooled["best"]
    if best is None:
        return {
            "state_name": state_name,
            "status": "MISSING_AF3_OUTPUTS" if pooled["n_inspected"] == 0 else "BROKEN_GLYCAN_BONDS",
            "intact": False,
            "n_broken_glycan_bonds": -1,
            "state_pass": False,
            "n_intact_samples": 0,
            "n_samples_inspected": pooled["n_inspected"],
            "best_seed": None,
            "best_sample": None,
        }
    b_cids = [str(bc["chain_id"]) for bc in cand["binder_chains"]]
    scored_cif = best["cif"]
    rel_meta: dict[str, Any] | None = None
    if relaxer is not None:
        rel_meta = dict(relaxer.relax(best["cif"], af3_json=best["af3_json"]))
        scored_cif = Path(rel_meta["relaxed_cif"])
    sc = w16.score_wave16_complex_state(
        state_name=state_name,
        struct_path=scored_cif,
        summary_json=best["summary"],
        confidences_json=best["confidences"],
        af3_json=best["af3_json"],
        binder_chains=b_cids,
        requires_sushi4_lock=False,
        full_bare_map=full_bare_map,
        max_bond_len_A=max_bond_len_A,
    )
    if rel_meta is not None:
        sc["relaxed_cif"] = str(scored_cif)
        sc["relax_backend"] = rel_meta.get("backend")
    sc["selected_sample"] = best["sample_name"]
    sc["ranking_score"] = best["ranking_score"]
    sc["best_seed"] = best["seed"]
    sc["best_sample"] = best["sample_name"]
    sc["n_intact_samples"] = pooled["n_intact"]
    sc["n_samples_inspected"] = pooled["n_inspected"]
    return sc


def _phase_a_rank_key(cand: Mapping[str, Any], pos_st: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        1 if bool(pos_st.get("state_pass", False)) else 0,
        int(pos_st.get("n_gals_engaged_c45", 0)),
        int(pos_st.get("ch_pi_trp_tyr_gal", 0)),
        1 if int(pos_st.get("core_fuc_c45", 99)) == 0 else 0,
        1 if int(pos_st.get("full_bare_clash_3A", 99)) == 0 else 0,
        float(pos_st.get("gal_iptm_mean", 0.0)),
        str(cand["cand_id"]),
    )


def _select_phase_b_candidates(
    constructs: Sequence[dict[str, Any]],
    phase_a_scores: Mapping[str, Mapping[str, Any]],
    *,
    max_designs: int = 6,
) -> list[dict[str, Any]]:
    controls = [c for c in constructs if c.get("is_control")]
    pos_passers: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    for c in constructs:
        if c.get("is_control"):
            continue
        pos = phase_a_scores.get(c["cand_id"], {}).get("pos_n624_a3g3f", {})
        if bool(pos.get("intact", False)) and bool(pos.get("state_pass", False)):
            pos_passers.append((_phase_a_rank_key(c, pos), c))
    pos_passers.sort(key=lambda item: item[0], reverse=True)
    selected_designs = [item[1] for item in pos_passers[: int(max_designs)]]
    return selected_designs + controls


def _find_pred_dir(out_dir: Path, job_name: str) -> Path:
    low = out_dir / job_name.lower()
    return low if low.exists() else (out_dir / job_name)


def run_wave16b(
    *,
    out_dir: Path = DEFAULT_WORK_RUN_DIR,
    prod_dir: Path = DEFAULT_PROD_DIR,
    dry_json_only: bool = False,
    rescore_only: bool = False,
    num_samples: int = 5,
    max_phase_b_designs: int = 6,
    full_bare_cif: Path | None = None,
    gal3_msa_json: Path = w16.DEFAULT_GAL3_MSA_JSON,
    af3_py: Path = w15.DEFAULT_AF3_PY,
    af3_dir: Path = w15.DEFAULT_AF3_DIR,
    af3_model_dir: Path = w15.DEFAULT_AF3_MODEL_DIR,
    af3_db_dir: Path = w15.DEFAULT_AF3_DB_DIR,
    jax_cache_dir: Path = w15.DEFAULT_JAX_CACHE_DIR,
    gpu_lock_path: Path | None = w16.DEFAULT_GPU_LOCK_PATH,
    tmp_dir: Path = Path("<DATA_ROOT>/tmp"),
    runner: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Execute staged multi-seed Wave 16b homotrimer 5-state panel."""
    out_dir = Path(out_dir)
    pA_in = out_dir / "phaseA_inputs"
    pA_out = out_dir / "phaseA_af3_out"
    pB_in = out_dir / "phaseB_inputs"
    pB_out = out_dir / "phaseB_af3_out"
    for d in (out_dir, pA_in, pA_out, pB_in, pB_out):
        d.mkdir(parents=True, exist_ok=True)
    if (not dry_json_only) and (not rescore_only):
        Path(tmp_dir).mkdir(parents=True, exist_ok=True)

    constructs = build_wave16b_constructs(prod_dir=prod_dir, gal3_msa_json=gal3_msa_json)
    n624_info = w14b.load_verified_s4s5_8ser_target(full_bare_cif=full_bare_cif)
    fb_cif = w14.resolve_full_bare_cif(full_bare_cif)
    fb_map = structure.load_full_bare_steric_map(fb_cif, exclude_ranges=((549, 726),)) if fb_cif.exists() else None

    # Emit Phase A AF3 JSONs (13 constructs x 2 states x 3 seeds = 78 JSONs)
    pA_jobs: dict[tuple[str, str], list[tuple[int, Path, Path]]] = {}
    for cand in constructs:
        cid = str(cand["cand_id"])
        for st in PHASE_A_STATES:
            runs: list[tuple[int, Path, Path]] = []
            for s in PHASE_A_SEEDS:
                jname = f"{cid}_{st}_s{s}"
                jp = pA_in / f"{jname}.json"
                if not jp.exists():
                    tgt_info = n624_info
                    gf_key = "A3G3F" if st == "pos_n624_a3g3f" else "A3G1F"
                    payload = cs5.build_counterscreen_state_af3_json(
                        name=jname,
                        target_info=tgt_info,
                        binder_chains=cand["binder_chains"],
                        glycoform_key=gf_key,
                        n_ca2_ions=0,
                        seed=int(s),
                    )
                    jp.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
                runs.append((int(s), _find_pred_dir(pA_out, jname), jp))
            pA_jobs[(cid, st)] = runs

    manifest_path = out_dir / "wave16b_manifest.json"
    manifest_payload = {
        "updated_utc": w16._utc_now(),
        "out_dir": str(out_dir),
        "prod_dir": str(prod_dir),
        "n_constructs": len(constructs),
        "n_phaseA_jsons": sum(len(v) for v in pA_jobs.values()),
        "constructs": [
            {
                "cand_id": c["cand_id"],
                "monomer_id": c.get("monomer_id", ""),
                "recipe_id": c.get("recipe_id", ""),
                "hinge": c.get("hinge", ""),
                "hinge_seq": c.get("hinge_seq", ""),
                "is_control": bool(c.get("is_control", False)),
                "control_role": c.get("control_role", ""),
                "subunit_len": len(c["binder_chains"][0]["sequence"]),
                "sequence": c["binder_chains"][0]["sequence"],
                "hygiene": c.get("hygiene", {}),
            }
            for c in constructs
        ],
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")

    if dry_json_only:
        return {
            "status": "WAVE16B_DRY_JSON_ONLY",
            "out_dir": str(out_dir),
            "manifest_json": str(manifest_path),
            "n_constructs": len(constructs),
            "n_phaseA_jsons": sum(len(v) for v in pA_jobs.values()),
        }

    # Phase A execution
    done_pA = out_dir / ".done_phaseA"
    if (not rescore_only) and (not done_pA.exists()):
        cmd_a = w15._wrap_with_flock(
            w16r._build_af3_batch_cmd(
                input_dir=pA_in,
                output_dir=pA_out,
                af3_py=af3_py,
                af3_dir=af3_dir,
                af3_model_dir=af3_model_dir,
                af3_db_dir=af3_db_dir,
                jax_cache_dir=jax_cache_dir,
                num_samples=int(num_samples),
                buckets="512,768,1024,1280",
            ),
            gpu_lock_path,
        )
        res_a = runner(cmd_a, env=w16r._af3_runtime_env(af3_py, tmp_dir), text=True, capture_output=True)
        if getattr(res_a, "returncode", 0) != 0:
            raise RuntimeError(f"Wave 16b Phase A AF3 failed: {getattr(res_a, 'stderr', '')}")
        done_pA.write_text(w16._utc_now() + "\n", encoding="utf-8")

    # Refresh pred dirs after AF3 finishes & score Phase A
    all_state_scores: dict[str, dict[str, Any]] = {}
    for cand in constructs:
        cid = str(cand["cand_id"])
        all_state_scores[cid] = {}
        for st in PHASE_A_STATES:
            runs = [(s, _find_pred_dir(pA_out, f"{cid}_{st}_s{s}"), jp) for (s, _p, jp) in pA_jobs[(cid, st)]]
            all_state_scores[cid][st] = _score_pooled_state(
                cand=cand, state_name=st, seed_runs=runs, full_bare_map=fb_map
            )

    # Phase B selection & AF3 JSON emission
    pB_cands = _select_phase_b_candidates(constructs, all_state_scores, max_designs=int(max_phase_b_designs))
    pB_jobs: dict[tuple[str, str], list[tuple[int, Path, Path]]] = {}
    gf_map_b = {
        "n624_a3g0f": (n624_info, "A3G0F"),
        "n624_a4g2f_iso1": (n624_info, "A4G2F_ISO1"),
    }
    for cand in pB_cands:
        cid = str(cand["cand_id"])
        seeds_b = PHASE_B_SEEDS_POS_CTL if cand.get("control_role") == "pos_ctl" else PHASE_B_SEEDS_DESIGN
        for st in PHASE_B_STATES:
            tgt_info, gf_key = gf_map_b[st]
            runs_b: list[tuple[int, Path, Path]] = []
            for s in seeds_b:
                jname = f"{cid}_{st}_s{s}"
                jp = pB_in / f"{jname}.json"
                if not jp.exists():
                    payload = cs5.build_counterscreen_state_af3_json(
                        name=jname,
                        target_info=tgt_info,
                        binder_chains=cand["binder_chains"],
                        glycoform_key=gf_key,
                        n_ca2_ions=0,
                        seed=int(s),
                    )
                    jp.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
                runs_b.append((int(s), _find_pred_dir(pB_out, jname), jp))
            pB_jobs[(cid, st)] = runs_b

    done_pB = out_dir / ".done_phaseB"
    done_w16b = out_dir / ".done_wave16b"
    pending_pB_jsons: list[Path] = [
        jp_b
        for runs_b in pB_jobs.values()
        for (_s, pred_dir_b, jp_b) in runs_b
        if not _is_af3_job_complete(pred_dir_b, num_samples=int(num_samples))
    ]
    if rescore_only:
        if pending_pB_jsons:
            for marker in (done_pB, done_w16b):
                if marker.exists():
                    marker.unlink()
    elif pending_pB_jsons:
        pB_pending_in = out_dir / "phaseB_inputs_pending"
        pB_pending_in.mkdir(parents=True, exist_ok=True)
        for old_p in pB_pending_in.glob("*.json"):
            old_p.unlink()
        for jp_b in pending_pB_jsons:
            shutil.copy2(jp_b, pB_pending_in / jp_b.name)
        cmd_b = w15._wrap_with_flock(
            w16r._build_af3_batch_cmd(
                input_dir=pB_pending_in,
                output_dir=pB_out,
                af3_py=af3_py,
                af3_dir=af3_dir,
                af3_model_dir=af3_model_dir,
                af3_db_dir=af3_db_dir,
                jax_cache_dir=jax_cache_dir,
                num_samples=int(num_samples),
                buckets="512,768,1024,1280",
            ),
            gpu_lock_path,
        )
        res_b = runner(cmd_b, env=w16r._af3_runtime_env(af3_py, tmp_dir), text=True, capture_output=True)
        if getattr(res_b, "returncode", 0) != 0:
            raise RuntimeError(f"Wave 16b Phase B AF3 failed: {getattr(res_b, 'stderr', '')}")
        done_pB.write_text(w16._utc_now() + "\n", encoding="utf-8")
    elif pB_jobs and not done_pB.exists():
        done_pB.write_text(w16._utc_now() + "\n", encoding="utf-8")

    # Score Phase B
    for cand in pB_cands:
        cid = str(cand["cand_id"])
        for st in PHASE_B_STATES:
            runs_b = [(s, _find_pred_dir(pB_out, f"{cid}_{st}_s{s}"), jp) for (s, _p, jp) in pB_jobs[(cid, st)]]
            all_state_scores[cid][st] = _score_pooled_state(
                cand=cand,
                state_name=st,
                seed_runs=runs_b,
                full_bare_map=fb_map,
            )

    # Assemble summary rows
    rows: list[dict[str, Any]] = []
    st_prefix = {
        "n624_a3g1f": "a3g1f",
        "n624_a3g0f": "a3g0f",
        "n624_a4g2f_iso1": "iso1",
    }
    for cand in constructs:
        cid = str(cand["cand_id"])
        st_map = all_state_scores[cid]
        panel_ev = w16.evaluate_wave16_complex_panel(st_map, requires_sushi4_lock=False)
        pos_st = st_map.get("pos_n624_a3g3f", {})
        full_5state_evaluated = all(st in st_map for st in ALL_STATES)
        panel_pass = bool(full_5state_evaluated and panel_ev["panel_pass"])
        row: dict[str, Any] = {
            "cand_id": cid,
            "recipe_id": cand.get("recipe_id", ""),
            "hinge": cand.get("hinge", ""),
            "is_control": bool(cand.get("is_control", False)),
            "control_role": cand.get("control_role", ""),
            "pos_pass": bool(panel_ev["pos_pass"]),
            "panel_pass": panel_pass,
            "all_intact": bool(panel_ev["all_intact"]),
            "n_intact_samples_pos": pos_st.get("n_intact_samples", ""),
            "best_seed_pos": pos_st.get("best_seed", ""),
            "best_sample_pos": pos_st.get("best_sample", ""),
            "pos_gal_iptm_mean": pos_st.get("gal_iptm_mean", ""),
            "pos_n_gals_engaged_c45": pos_st.get("n_gals_engaged_c45", ""),
            "pos_ch_pi_trp_tyr_gal": pos_st.get("ch_pi_trp_tyr_gal", ""),
            "pos_o4_hbond_ok": pos_st.get("o4_hbond_ok", ""),
            "pos_min_gal_o34_dist_A": pos_st.get("min_gal_o34_dist_A", ""),
            "pos_core_fuc_c45": pos_st.get("core_fuc_c45", ""),
            "pos_core_cf_c45": pos_st.get("core_cf_c45", ""),
            "pos_full_bare_clash_3A": pos_st.get("full_bare_clash_3A", ""),
            "pos_gal_o34_steric_close_contact_DIAGNOSTIC": pos_st.get(
                "gal_o34_steric_close_contact_DIAGNOSTIC", ""
            ),
            "delta_intra_DIAGNOSTIC_DO_NOT_GATE": panel_ev["delta_intra_DIAGNOSTIC_DO_NOT_GATE"],
            "intra_comp_iptms_DIAGNOSTIC_DO_NOT_GATE": json.dumps(
                panel_ev["intra_comp_iptms_DIAGNOSTIC_DO_NOT_GATE"]
            ),
        }
        for st_name, pfx in st_prefix.items():
            sd = st_map.get(st_name, {})
            row[f"{pfx}_pass"] = sd.get("state_pass", "")
            row[f"{pfx}_intact"] = sd.get("intact", "")
            row[f"{pfx}_n_intact_samples"] = sd.get("n_intact_samples", "")
            row[f"{pfx}_best_seed"] = sd.get("best_seed", "")
            row[f"{pfx}_gal_iptm_mean"] = sd.get("gal_iptm_mean", "")
            row[f"{pfx}_n_gals_engaged_c45"] = sd.get("n_gals_engaged_c45", "")
            row[f"{pfx}_core_fuc_c45"] = sd.get("core_fuc_c45", "")
        rows.append(row)

    summary_tsv = out_dir / "wave16b_complex_summary.tsv"
    w16r._write_tsv(summary_tsv, rows, TSV_FIELDS)
    scores_json = out_dir / "wave16b_complex_scores.json"
    scores_json.write_text(
        json.dumps(
            {
                "updated_utc": w16._utc_now(),
                "phase_b_candidates": [c["cand_id"] for c in pB_cands],
                "rows": rows,
                "state_scores": all_state_scores,
            },
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    if (not rescore_only) or (not pending_pB_jsons):
        done_w16b.write_text(w16._utc_now() + "\n", encoding="utf-8")

    return {
        "status": "WAVE16B_RESCORE_COMPLETE" if rescore_only else "WAVE16B_COMPLETE",
        "out_dir": str(out_dir),
        "n_constructs": len(rows),
        "n_phaseB_candidates": len(pB_cands),
        "n_phaseB_jsons": sum(len(v) for v in pB_jobs.values()),
        "n_phaseB_pending": len(pending_pB_jsons),
        "n_pos_pass_designs": sum(1 for r in rows if (not r["is_control"]) and r["pos_pass"]),
        "n_panel_pass_designs": sum(1 for r in rows if (not r["is_control"]) and r["panel_pass"]),
        "summary_tsv": str(summary_tsv),
        "scores_json": str(scores_json),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 16b Multi-Seed Homotrimeric CC-Tri 5-State Runner.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_WORK_RUN_DIR)
    ap.add_argument("--prod-dir", type=Path, default=DEFAULT_PROD_DIR)
    ap.add_argument("--dry-json-only", action="store_true")
    ap.add_argument("--rescore-only", action="store_true")
    ap.add_argument("--num-samples", type=int, default=5)
    ap.add_argument("--max-phase-b-designs", type=int, default=6)
    ap.add_argument("--full-bare-cif", type=Path, default=None)
    ap.add_argument("--gpu-lock-path", type=Path, default=w16.DEFAULT_GPU_LOCK_PATH)
    ap.add_argument("--tmp-dir", type=Path, default=Path("<DATA_ROOT>/tmp"))
    args = ap.parse_args()

    res = run_wave16b(
        out_dir=args.out_dir,
        prod_dir=args.prod_dir,
        dry_json_only=args.dry_json_only,
        rescore_only=args.rescore_only,
        num_samples=args.num_samples,
        max_phase_b_designs=args.max_phase_b_designs,
        full_bare_cif=args.full_bare_cif,
        gpu_lock_path=args.gpu_lock_path,
        tmp_dir=args.tmp_dir,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
