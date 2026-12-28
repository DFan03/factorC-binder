#!/usr/bin/env python3
"""Wave 16 Overnight Resumable 5-Stage Pipeline Runner (`.done_<stage>`, `work` A100-80GB).

Stages:
  Stage 0 (`.done_author`):   Author & validate RFD4 input CIFs (`check_annotated_cif.py`).
  Stage 1 (`.done_rfd4_*`):   Run `rfd4-generate` (`bs=8`, per-recipe counts).
  Stage 2 (`.done_mpnn`):     `filter_wave16_rfd4_backbone_bb_cb` -> top `--top-bb-per-recipe` BBs
                              -> Hybrid MPNN (`1` RFD4 native + `--n-mpnn-seq` MPNN).
  Stage 3 (`.done_stage0`):   Stage-0 `apo` AF3 (+ `+ctl` `1KJL` Gal-3C C173S & `-ctl` unfolded coil)
                              -> `evaluate_wave16_stage0_apo` -> `wave16_stage0_summary.tsv`.
  Stage 4 (`.done_hd`):       `2x` Homodimer AF3 on top `--top-hd` Stage-0 winners
                              (`ipSAE < 0.30 & ipTM < 0.25`) -> `wave16_hd_summary.tsv`.
  Stage 5 (`.done_complex`):  Staged 5-State Complex AF3 (`cs5`) on top `--top-complex` winners
                              (+ `+ctl` `w14c_tb_gal3_n174a_h9_cctri` & `-ctl` `7A_ctl`):
                              Phase 5a (`pos_n624_a3g3f` + `n624_a3g1f`) -> Phase 5b (`a3g0f`,
                              `iso1`, `n523_ctld_a3g3f`, + `n624_bare` for 16-B/16-C)
                              -> `wave16_complex_summary.tsv`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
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
import run_wave12_track3_rfd4_ca2_fixed as rfd4f  # noqa: E402
import run_wave14b_5state_counterscreen as cs5  # noqa: E402
import run_wave14b_trivalent_designs as w14b  # noqa: E402
import run_wave15_multivalent_s4lock as w15  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402
import wave14_gal_triad_geometry as w14  # noqa: E402


def _write_tsv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames), delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _parse_bb_counts(raw: str, recipe_ids: Sequence[str], default_count: int) -> dict[str, int]:
    counts = {rid: int(default_count) for rid in recipe_ids}
    txt = str(raw or "").strip()
    if not txt:
        return counts
    if txt.startswith("{"):
        parsed = json.loads(txt)
        for k, v in parsed.items():
            if k in counts:
                counts[k] = int(v)
        return counts
    for item in txt.split(","):
        if "=" in item:
            k, v = item.split("=", 1)
            k = k.strip()
            if k in counts:
                counts[k] = int(v.strip())
    return counts


def _af3_runtime_env(af3_py: Path, tmp_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    cur_path = env.get("PATH", "")
    env["PATH"] = f"{af3_py.parent}:{cur_path}" if cur_path else str(af3_py.parent)
    env["XLA_FLAGS"] = "--xla_gpu_enable_triton_gemm=false"
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env["TMPDIR"] = str(tmp_dir)
    return env


def _build_af3_batch_cmd(
    *,
    input_dir: Path,
    output_dir: Path,
    af3_py: Path,
    af3_dir: Path,
    af3_model_dir: Path,
    af3_db_dir: Path,
    jax_cache_dir: Path,
    num_samples: int = 1,
    buckets: str = "256,384",
) -> list[str]:
    return [
        str(af3_py),
        str(af3_dir / "run_alphafold.py"),
        f"--input_dir={input_dir}",
        f"--output_dir={output_dir}",
        f"--model_dir={af3_model_dir}",
        f"--db_dir={af3_db_dir}",
        f"--jax_compilation_cache_dir={jax_cache_dir}",
        "--run_data_pipeline=false",
        "--resolve_msa_overlaps=false",
        "--force_output_dir=true",
        "--num_recycles=3",
        f"--num_diffusion_samples={int(num_samples)}",
        f"--buckets={buckets}",
    ]


def _build_stage0_control_jsons(
    *,
    gal3_msa_json: Path,
    seed: int,
) -> list[dict[str, Any]]:
    """Build Stage-0 `+ctl` (native `1KJL` Gal-3C C173S with real MSA) & `-ctl` (unfolded coil)."""
    pos_seq, pos_msa, _, _ = w14b.build_gal3_chimeric_msa_fields(
        gal3_mut_key="WT", tail_seq="", gal3_msa_json=gal3_msa_json
    )
    neg_seq = w16.GAL3_S3_S6_N174A_SEQ + ("GSGS" * 10)  # 83 aa unfolded 15c1-like coil (0 Cys/Pro/sequon)
    neg_msa = w16._build_s36_block_diagonal_msa(
        full_seq=neg_seq,
        s36_start_idx0=0,
        gal3_mutant="N174A",
        gal3_msa_json=gal3_msa_json,
    )
    return [
        {
            "cand_id": "ctl_pos_1kjl_gal3c",
            "recipe_id": "control_pos",
            "gal3_mutant": "WT",
            "sequence": pos_seq,
            "is_control": True,
            "control_role": "pos_ctl",
            "payload": {
                "name": "ctl_pos_1kjl_gal3c_apo",
                "modelSeeds": [int(seed)],
                "sequences": [
                    {
                        "protein": {
                            "id": "A",
                            "sequence": pos_seq,
                            "unpairedMsa": pos_msa,
                            "pairedMsa": "",
                            "templates": [],
                        }
                    }
                ],
                "dialect": "alphafold3",
                "version": 1,
            },
        },
        {
            "cand_id": "ctl_neg_15c1_unfolded",
            "recipe_id": "control_neg",
            "gal3_mutant": "N174A",
            "sequence": neg_seq,
            "is_control": True,
            "control_role": "neg_ctl",
            "payload": {
                "name": "ctl_neg_15c1_unfolded_apo",
                "modelSeeds": [int(seed) + 1],
                "sequences": [
                    {
                        "protein": {
                            "id": "A",
                            "sequence": neg_seq,
                            "unpairedMsa": neg_msa,
                            "pairedMsa": "",
                            "templates": [],
                        }
                    }
                ],
                "dialect": "alphafold3",
                "version": 1,
            },
        },
    ]


def _build_complex_controls(gal3_msa_json: Path) -> list[dict[str, Any]]:
    """Build Stage-5 `+ctl` (`w14c_tb_gal3_n174a_h9_cctri`) & `-ctl` (`7A_ctl` pocket-ablated trimer)."""
    ctls: list[dict[str, Any]] = []
    tb_cands = w14b.build_track_b_candidates(gal3_msa_json=gal3_msa_json)
    pos_ctl = next(c for c in tb_cands if c["cand_id"] == "w14c_tb_gal3_n174a_h9_cctri")
    pos_ctl = {**pos_ctl, "recipe_id": "control_pos", "is_control": True, "control_role": "pos_ctl", "requires_sushi4_lock": False}
    ctls.append(pos_ctl)

    hinge = w14b.HINGE_SEQS[9]
    tail = hinge + w14b.CC_TRI_SEQ
    _, wt_unp, _, _ = w14b.build_gal3_chimeric_msa_fields(
        gal3_mut_key="WT", tail_seq=tail, gal3_msa_json=gal3_msa_json
    )
    seq_7a = w16.GAL3C_7A_CTL_SEQ + tail
    unp_7a = w14b._mask_a3m_positions(wt_unp, seq_7a, w16.GAL3C_7A_MASK_IDX0)
    ctls.append(
        {
            "cand_id": "7A_ctl",
            "track": "control_neg",
            "recipe_id": "control_neg",
            "is_control": True,
            "control_role": "neg_ctl",
            "requires_sushi4_lock": False,
            "binder_chains": [
                {"chain_id": c, "sequence": seq_7a, "unpairedMsa": unp_7a, "pairedMsa": "", "templates": []}
                for c in ("B", "C", "D")
            ],
        }
    )
    return ctls


def _build_n624_bare_json(
    *,
    name: str,
    target_info: Mapping[str, Any],
    binder_chains: Sequence[Mapping[str, Any]],
    seed: int = 101,
) -> dict[str, Any]:
    t_unp, t_par, t_tpl = target_info["msa_fields"]
    sequences: list[dict[str, Any]] = [
        {
            "protein": {
                "id": "A",
                "sequence": str(target_info["target_seq"]),
                "unpairedMsa": t_unp,
                "pairedMsa": t_par,
                "templates": list(t_tpl),
            }
        }
    ]
    for bspec in binder_chains:
        b_seq = str(bspec["sequence"]).strip().upper()
        b_unp = str(bspec.get("unpairedMsa") or f">{bspec['chain_id']}\n{b_seq}\n")
        sequences.append(
            {
                "protein": {
                    "id": str(bspec["chain_id"]),
                    "sequence": b_seq,
                    "unpairedMsa": b_unp,
                    "pairedMsa": "",
                    "templates": [],
                }
            }
        )
    return {
        "name": str(name).lower(),
        "modelSeeds": [int(seed)],
        "dialect": "alphafold3",
        "version": 1,
        "sequences": sequences,
    }


def _emit_complex_state_json(
    *,
    out_path: Path,
    cand: Mapping[str, Any],
    state_name: str,
    n624_info: Mapping[str, Any],
    n523_info: Mapping[str, Any],
    seed: int,
) -> dict[str, Any]:
    cid = str(cand["cand_id"])
    b_chains = cand["binder_chains"]
    jname = f"{cid}_{state_name}"
    if state_name == "n624_bare":
        payload = _build_n624_bare_json(name=jname, target_info=n624_info, binder_chains=b_chains, seed=seed)
    else:
        gf_map = {
            "pos_n624_a3g3f": (n624_info, "A3G3F"),
            "n624_a3g1f": (n624_info, "A3G1F"),
            "n624_a3g0f": (n624_info, "A3G0F"),
            "n624_a4g2f_iso1": (n624_info, "A4G2F_ISO1"),
            "n523_ctld_a3g3f": (n523_info, "A3G3F"),
        }
        tgt_info, gf_key = gf_map[state_name]
        payload = cs5.build_counterscreen_state_af3_json(
            name=jname,
            target_info=tgt_info,
            binder_chains=b_chains,
            glycoform_key=gf_key,
            n_ca2_ions=0,
            seed=seed,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    return payload


def _bb_rank_key(recipe_id: str, row: Mapping[str, Any]) -> tuple[Any, ...]:
    """Rank passing RFD4 backbones: compact S3-S6 packing (`16-A`/`16-B`) + moderate Sushi 4 contacts (`16-B`)."""
    frac = float(row.get("frac_d_le_8A_s36") or 0.0)
    rg = float(row["designed_rg_A"]) if row.get("designed_rg_A") is not None else 999.0
    cf = int(row.get("core_cf_bb_cb_c45", 99))
    fuc_d = float(row["min_dist_fuc_A"]) if row.get("min_dist_fuc_A") is not None else 99.0
    if str(recipe_id).startswith("16b"):
        s4 = int(row["sushi4_designed_bb_cb_c60"]) if row.get("sushi4_designed_bb_cb_c60") is not None else 0
        tier = 0 if (frac >= 0.25 and 5 <= s4 <= 450) else 1
        return (tier, -frac, rg, abs(s4 - 180), cf, -fuc_d)
    return (-frac, rg, cf, -fuc_d)


def _allocate_proportional_stage0(
    pool_rows: Sequence[dict[str, Any]],
    active_ids: Sequence[str],
    bb_counts: Mapping[str, int],
    max_stage0: int,
) -> list[dict[str, Any]]:
    """Allocate `max_stage0` slots proportionally to `bb_counts` across active recipes (largest-remainder + spillover)."""
    by_rec: dict[str, list[dict[str, Any]]] = {rid: [] for rid in active_ids}
    for row in pool_rows:
        by_rec.setdefault(row["recipe_id"], []).append(row)

    cap = int(max_stage0)
    weights = {rid: max(1, int(bb_counts.get(rid, 1))) for rid in active_ids}
    total_w = sum(weights.values()) or len(active_ids) or 1
    exact = {rid: cap * weights[rid] / float(total_w) for rid in active_ids}
    quotas = {rid: min(len(by_rec.get(rid, [])), int(math.floor(exact[rid]))) for rid in active_ids}

    rem = cap - sum(quotas.values())
    if rem > 0:
        for rid in sorted(active_ids, key=lambda r: -(exact[r] - math.floor(exact[r]))):
            if rem <= 0:
                break
            avail = len(by_rec.get(rid, [])) - quotas[rid]
            if avail > 0:
                quotas[rid] += 1
                rem -= 1
    while rem > 0:
        progressed = False
        for rid in active_ids:
            if rem <= 0:
                break
            if quotas[rid] < len(by_rec.get(rid, [])):
                quotas[rid] += 1
                rem -= 1
                progressed = True
        if not progressed:
            break

    selected: list[dict[str, Any]] = []
    for rid in active_ids:
        selected.extend(by_rec.get(rid, [])[: quotas[rid]])
    return selected


def run_wave16_overnight(
    *,
    out_dir: Path,
    recipes_filter: Sequence[str] = w16.DEFAULT_OVERNIGHT_RECIPES,
    n_bb_per_recipe: int = 128,
    bb_counts_override: Mapping[str, int] | None = None,
    batch_size: int = 8,
    top_bb_per_recipe: int = 16,
    n_mpnn_seq: int = 8,
    max_stage0: int | None = None,
    top_hd: int = 36,
    top_complex: int = 12,
    complex_samples: int = 5,
    stop_after: str | None = None,
    trimerize_16c: bool = False,
    seed: int = 20261601,
    pdb_1kjl: Path | None = None,
    seed104_cif: Path | None = None,
    cif_099: Path | None = None,
    cif_15d2: Path | None = None,
    full_bare_cif: Path | None = None,
    gal3_msa_json: Path = w16.DEFAULT_GAL3_MSA_JSON,
    msa_json_099: Path | None = w16.DEFAULT_099_MSA_JSON,
    rfd4_dir: Path = w16.DEFAULT_RFD4_DIR,
    rfd4_py: Path = w16.DEFAULT_RFD4_PY,
    rfd4_gen: Path = w16.DEFAULT_RFD4_GEN,
    rfd4_data: Path = w16.DEFAULT_RFD4_DATA,
    hf_cache: Path = w16.DEFAULT_HF_CACHE,
    check_script: Path = w16.DEFAULT_CHECK_SCRIPT,
    inspect_script: Path = w16.DEFAULT_INSPECT_SCRIPT,
    mpnn_py: Path = w15.DEFAULT_MPNN_PY,
    mpnn_dir: Path = w15.DEFAULT_MPNN_DIR,
    lig_ckpt: Path = w15.DEFAULT_LIG_MPNN_CKPT,
    sol_ckpt: Path = w15.DEFAULT_SOL_MPNN_CKPT,
    af3_py: Path = w15.DEFAULT_AF3_PY,
    af3_dir: Path = w15.DEFAULT_AF3_DIR,
    af3_model_dir: Path = w15.DEFAULT_AF3_MODEL_DIR,
    af3_db_dir: Path = w15.DEFAULT_AF3_DB_DIR,
    jax_cache_dir: Path = w15.DEFAULT_JAX_CACHE_DIR,
    gpu_lock_path: Path | None = w16.DEFAULT_GPU_LOCK_PATH,
    tmp_dir: Path = Path("<DATA_ROOT>/tmp"),
    runner: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Run the 5-stage `.done_<stage>` resumable Wave 16 overnight pipeline."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Stage 0: Author & Validate RFD4 Input CIFs -> .done_author
    # ------------------------------------------------------------------
    mf = w16.prepare_all_wave16_rfd4_inputs(
        out_dir=out_dir,
        pdb_1kjl=pdb_1kjl,
        seed104_cif=seed104_cif,
        cif_099=cif_099,
        cif_15d2=cif_15d2,
    )
    all_recipes = mf["recipes"]
    active_ids = [rid for rid in recipes_filter if rid in all_recipes]
    if not active_ids:
        raise ValueError(f"No requested recipes found in prepared recipes: {list(all_recipes)}")
    active_recipes = {rid: all_recipes[rid] for rid in active_ids}

    done_author = out_dir / ".done_author"
    if not done_author.exists():
        w16.author_and_validate_wave16_rfd4_cifs(
            active_recipes,
            rfd4_py=rfd4_py,
            rfd4_dir=rfd4_dir,
            rfd4_data=rfd4_data,
            check_script=check_script,
            inspect_script=inspect_script,
            verify_dataloader=True,
            runner=runner,
        )
        done_author.write_text(w16._utc_now() + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Stage 1: RFD4-Proteina Backbone Generation -> .done_rfd4_<recipe>
    # ------------------------------------------------------------------
    bb_counts = {rid: int(n_bb_per_recipe) for rid in active_ids}
    if bb_counts_override:
        for k, v in bb_counts_override.items():
            if k in bb_counts:
                bb_counts[k] = int(v)

    rfd4_env = os.environ.copy()
    rfd4_env.update(rfd4f.build_rfd4_runtime_env(rfd4_data=rfd4_data, hf_cache=hf_cache))
    rfd4_env["TMPDIR"] = str(tmp_dir)

    rfd4_cifs_by_recipe: dict[str, list[Path]] = {}
    for r_idx, rid in enumerate(active_ids):
        rec = active_recipes[rid]
        r_out = out_dir / "rfd4_runs" / rid
        r_out.mkdir(parents=True, exist_ok=True)
        done_rfd4 = out_dir / f".done_rfd4_{rid}"
        if not done_rfd4.exists():
            cmd = w16.build_wave16_rfd4_generate_cmd(
                spec_yaml=Path(rec["spec_yaml"]),
                out_dir=r_out,
                run_name=f"w16_{rid}",
                n_designs=bb_counts[rid],
                batch_size=int(batch_size),
                seed=int(seed) + r_idx * 100,
                rfd4_gen=rfd4_gen,
                gpu_lock_path=gpu_lock_path,
            )
            res = runner(cmd, env=rfd4_env, text=True, capture_output=True)
            if getattr(res, "returncode", 0) != 0:
                raise RuntimeError(f"rfd4-generate failed for {rid}: {getattr(res, 'stderr', '')}")
            done_rfd4.write_text(w16._utc_now() + "\n", encoding="utf-8")
        cifs = sorted(
            p for p in r_out.rglob("*.cif") if "traj" not in p.name.lower() and not p.name.startswith("ann_")
        )
        rfd4_cifs_by_recipe[rid] = cifs

    # ------------------------------------------------------------------
    # Stage 2: BB+CB Core-Fuc Filter + Hybrid MPNN -> .done_mpnn
    # ------------------------------------------------------------------
    mpnn_pool_json = out_dir / "wave16_mpnn_pool.json"
    done_mpnn = out_dir / ".done_mpnn"
    if not (done_mpnn.exists() and mpnn_pool_json.exists()):
        fb_cif = w14.resolve_full_bare_cif(full_bare_cif)
        fb_map = structure.load_full_bare_steric_map(fb_cif, exclude_ranges=((549, 726),)) if fb_cif.exists() else None

        pool_rows: list[dict[str, Any]] = []
        bb_filter_rows: list[dict[str, Any]] = []
        for r_idx, rid in enumerate(active_ids):
            rec = active_recipes[rid]
            d_chain = str(rec.get("design_chain", "B"))

            passing_bbs: list[dict[str, Any]] = []
            for bb_cif in rfd4_cifs_by_recipe[rid]:
                f_rep = w16.filter_wave16_rfd4_backbone_bb_cb(bb_cif, recipe=rec, full_bare_map=fb_map)
                bb_filter_rows.append(f_rep)
                if f_rep["bb_cb_pass"]:
                    passing_bbs.append(f_rep)

            passing_bbs.sort(key=lambda r: _bb_rank_key(rid, r))
            picked_bbs = passing_bbs[: int(top_bb_per_recipe)]

            for bb_i, bb_rep in enumerate(picked_bbs):
                bb_cif = Path(bb_rep["backbone_cif"])
                bb_dir = out_dir / "mpnn" / rid / bb_cif.stem
                mp_meta = w16.build_wave16_hybrid_mpnn_cmds(
                    bb_cif,
                    out_dir=bb_dir,
                    recipe=rec,
                    mpnn_py=mpnn_py,
                    mpnn_dir=mpnn_dir,
                    lig_ckpt=lig_ckpt,
                    sol_ckpt=sol_ckpt,
                    n_seqs=int(n_mpnn_seq),
                    seed=int(seed) + r_idx * 1000 + bb_i * 10,
                    gpu_lock_path=gpu_lock_path,
                )
                done_bb_mp = bb_dir / ".done_hybrid_mpnn"
                if not done_bb_mp.exists():
                    for lbl, cmd in (("ligandmpnn", mp_meta["ligandmpnn_cmd"]), ("solublempnn", mp_meta["solublempnn_cmd"])):
                        res_m = runner(cmd, cwd=str(mpnn_dir), text=True, capture_output=True)
                        if getattr(res_m, "returncode", 0) != 0:
                            raise RuntimeError(f"{lbl} failed on {bb_cif}: {getattr(res_m, 'stderr', '')}")
                    done_bb_mp.write_text(w16._utc_now() + "\n", encoding="utf-8")

                pdb_meta = mp_meta["pdb_meta"]
                mpnn_seqs: list[dict[str, Any]] = []
                for src_lbl, sub_dir in (("soluble_mpnn", bb_dir / "solublempnn_out"), ("ligand_mpnn", bb_dir / "ligandmpnn_out")):
                    seq_dir = sub_dir / "seqs" if (sub_dir / "seqs").exists() else sub_dir
                    for fa_p in sorted(seq_dir.glob("*.fa")):
                        cleaned = w16.parse_wave16_mpnn_candidates(
                            fa_p,
                            design_chain_idx=int(pdb_meta["design_chain_idx"]),
                            expected_len=int(pdb_meta["design_len"]),
                            gal3_mutant=str(rec.get("gal3_mutant", "N174A")),
                            include_native=False,
                            seq_source=src_lbl,
                        )
                        mpnn_seqs.extend(cleaned)

                ordered = w16.select_wave16_candidates_native_first(bb_cif, recipe=rec, mpnn_sequences=mpnn_seqs)
                if ordered:
                    nat_list = [r for r in ordered if r.get("is_rfd4_native")]
                    mp_list = sorted(
                        [r for r in ordered if not r.get("is_rfd4_native")],
                        key=lambda r: -float(r.get("confidence", 0.0)),
                    )[: int(n_mpnn_seq)]
                    for idx_c, crow in enumerate(nat_list + mp_list):
                        cid = f"w16_{rid}_{bb_cif.stem}_{'nat' if crow.get('is_rfd4_native') else f'm{idx_c:02d}'}"
                        pool_rows.append(
                            {
                                "cand_id": cid,
                                "recipe_id": rid,
                                "track": rec["track"],
                                "gal3_mutant": rec.get("gal3_mutant", "N174A"),
                                "design_chain": d_chain,
                                "backbone_cif": str(bb_cif),
                                "frozen_mask": bb_rep["frozen_mask"],
                                "sequence": crow["sequence"],
                                "seq_source": crow["seq_source"],
                                "is_rfd4_native": bool(crow.get("is_rfd4_native", False)),
                                "mpnn_confidence": float(crow.get("confidence", 1.0 if crow.get("is_rfd4_native") else 0.0)),
                            }
                        )

        mpnn_pool_json.write_text(
            json.dumps({"bb_filter_rows": bb_filter_rows, "candidates": pool_rows}, indent=2) + "\n",
            encoding="utf-8",
        )
        done_mpnn.write_text(w16._utc_now() + "\n", encoding="utf-8")
    else:
        pool_rows = json.loads(mpnn_pool_json.read_text(encoding="utf-8")).get("candidates", [])

    # ------------------------------------------------------------------
    # Stage 3: Stage-0 Apo AF3 (+ctl / -ctl) -> .done_stage0
    # ------------------------------------------------------------------
    s0_dir = out_dir / "stage0_apo"
    s0_in = s0_dir / "inputs"
    s0_out = s0_dir / "af3_out"
    s0_in.mkdir(parents=True, exist_ok=True)
    s0_out.mkdir(parents=True, exist_ok=True)
    s0_tsv = out_dir / "wave16_stage0_summary.tsv"
    s0_manifest_p = out_dir / "wave16_manifest.json"

    s0_pool = list(pool_rows)
    if max_stage0 is not None and len(s0_pool) > int(max_stage0):
        s0_pool = _allocate_proportional_stage0(s0_pool, active_ids, bb_counts, int(max_stage0))

    ctls_s0 = _build_stage0_control_jsons(gal3_msa_json=gal3_msa_json, seed=int(seed) + 9000)
    s0_entries: list[dict[str, Any]] = []
    for i, crow in enumerate(s0_pool):
        apo_j, _ = w16.build_wave16_stage0_apo_and_homodimer_jsons(
            cand_id=crow["cand_id"],
            sequence=crow["sequence"],
            gal3_mutant=crow.get("gal3_mutant", "N174A"),
            gal3_msa_json=gal3_msa_json,
            msa_json_099=msa_json_099,
            seed=int(seed) + i,
        )
        (s0_in / f"{apo_j['name']}.json").write_text(json.dumps(apo_j, separators=(",", ":")) + "\n", encoding="utf-8")
        s0_entries.append({**crow, "job_name": apo_j["name"], "is_control": False, "control_role": ""})
    for ctl in ctls_s0:
        pl = ctl["payload"]
        (s0_in / f"{pl['name']}.json").write_text(json.dumps(pl, separators=(",", ":")) + "\n", encoding="utf-8")
        s0_entries.append({**{k: v for k, v in ctl.items() if k != "payload"}, "job_name": pl["name"]})

    done_s0 = out_dir / ".done_stage0"
    if s0_entries and not done_s0.exists():
        cmd_s0 = w15._wrap_with_flock(
            _build_af3_batch_cmd(
                input_dir=s0_in,
                output_dir=s0_out,
                af3_py=af3_py,
                af3_dir=af3_dir,
                af3_model_dir=af3_model_dir,
                af3_db_dir=af3_db_dir,
                jax_cache_dir=jax_cache_dir,
                num_samples=1,
                buckets="256,384",
            ),
            gpu_lock_path,
        )
        res_s0 = runner(cmd_s0, env=_af3_runtime_env(af3_py, tmp_dir), text=True, capture_output=True)
        if getattr(res_s0, "returncode", 0) != 0:
            raise RuntimeError(f"Stage-0 apo AF3 failed: {getattr(res_s0, 'stderr', '')}")
        done_s0.write_text(w16._utc_now() + "\n", encoding="utf-8")

    s0_rows: list[dict[str, Any]] = []
    for entry in s0_entries:
        found = w15._find_af3_job_outputs_multi([s0_out], entry["job_name"])
        if found is None:
            s0_rows.append(
                {
                    **entry,
                    "status": "UNMEASURABLE",
                    "unmeasurable_reason": f"missing_af3_output:{entry['job_name']}",
                    "stage0_pass": False,
                }
            )
            continue
        is_wt_pos_ctl = (
            bool(entry.get("is_control"))
            and str(entry.get("control_role", "")) == "pos_ctl"
            and str(entry.get("cand_id", "")) == "ctl_pos_1kjl_gal3c"
        )
        ev = w16.evaluate_wave16_stage0_apo(
            cand_id=entry["cand_id"],
            sequence=entry["sequence"],
            apo_cif=found["cif"],
            apo_summary_json=found["summary"],
            apo_confidences_json=found.get("confidences"),
            rfd4_bb_cif=Path(entry["backbone_cif"]) if entry.get("backbone_cif") else None,
            design_chain=entry.get("design_chain", "B"),
            frozen_mask=entry.get("frozen_mask"),
            recipe_name=entry.get("recipe_id"),
            gal3_mutant=entry.get("gal3_mutant", "N174A"),
            allow_native_prolines=is_wt_pos_ctl,
            pdb_1kjl=pdb_1kjl or w16.DEFAULT_1KJL_PDB,
        )
        s0_rows.append(
            {
                **entry,
                **ev,
                "apo_cif": str(found["cif"]),
            }
        )

    s0_fields = (
        "cand_id", "recipe_id", "is_control", "control_role", "seq_source", "seq_len", "status", "stage0_pass",
        "unmeasurable_reason", "apo_ptm", "apo_plddt", "designed_ca_plddt_mean", "pocket_heavy_atom_rmsd_A",
        "frozen_ca_rmsd_A", "designed_internal_scrmsd_A", "designed_on_frozen_scrmsd_A", "designed_ss_frac",
        "pae_designed_to_frozen_mean", "pae_designed_to_frozen_ratio", "pae_designed_internal_mean", "apo_cif",
    )
    _write_tsv(s0_tsv, s0_rows, s0_fields)

    s0_passers = sorted(
        [r for r in s0_rows if r.get("stage0_pass") and not r.get("is_control")],
        key=lambda r: (
            -float(r.get("designed_ca_plddt_mean") or 0.0),
            float(r.get("designed_on_frozen_scrmsd_A") if r.get("designed_on_frozen_scrmsd_A") is not None else 99.0),
            -float(r.get("apo_ptm") or 0.0),
        ),
    )
    manifest_payload = {
        "updated_utc": w16._utc_now(),
        "out_dir": str(out_dir),
        "active_recipes": active_ids,
        "n_mpnn_pool": len(pool_rows),
        "n_stage0_evaluated": len(s0_rows),
        "n_stage0_passers": len(s0_passers),
        "stage0_summary_tsv": str(s0_tsv),
        "stage0_passers": [r["cand_id"] for r in s0_passers],
    }
    s0_manifest_p.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")

    if stop_after == "stage0":
        return {"status": "WAVE16_STOPPED_AFTER_STAGE0", **manifest_payload}

    # ------------------------------------------------------------------
    # Stage 4: 2x Homodimer AF3 on top --top-hd Stage-0 winners -> .done_hd
    # ------------------------------------------------------------------
    hd_dir = out_dir / "homodimer_2x"
    hd_in = hd_dir / "inputs"
    hd_out = hd_dir / "af3_out"
    hd_in.mkdir(parents=True, exist_ok=True)
    hd_out.mkdir(parents=True, exist_ok=True)
    hd_tsv = out_dir / "wave16_hd_summary.tsv"

    hd_pool = s0_passers[: int(top_hd)]
    for i, crow in enumerate(hd_pool):
        _, dim_j = w16.build_wave16_stage0_apo_and_homodimer_jsons(
            cand_id=crow["cand_id"],
            sequence=crow["sequence"],
            gal3_mutant=crow.get("gal3_mutant", "N174A"),
            gal3_msa_json=gal3_msa_json,
            msa_json_099=msa_json_099,
            seed=int(seed) + 20000 + i,
        )
        (hd_in / f"{dim_j['name']}.json").write_text(json.dumps(dim_j, separators=(",", ":")) + "\n", encoding="utf-8")

    done_hd = out_dir / ".done_hd"
    if hd_pool and not done_hd.exists():
        cmd_hd = w15._wrap_with_flock(
            _build_af3_batch_cmd(
                input_dir=hd_in,
                output_dir=hd_out,
                af3_py=af3_py,
                af3_dir=af3_dir,
                af3_model_dir=af3_model_dir,
                af3_db_dir=af3_db_dir,
                jax_cache_dir=jax_cache_dir,
                num_samples=1,
                buckets="256,384,512",
            ),
            gpu_lock_path,
        )
        res_hd = runner(cmd_hd, env=_af3_runtime_env(af3_py, tmp_dir), text=True, capture_output=True)
        if getattr(res_hd, "returncode", 0) != 0:
            raise RuntimeError(f"Stage-4 homodimer AF3 failed: {getattr(res_hd, 'stderr', '')}")
        done_hd.write_text(w16._utc_now() + "\n", encoding="utf-8")

    hd_rows: list[dict[str, Any]] = []
    for crow in hd_pool:
        jname = f"{crow['cand_id']}_homodimer_2x"
        found_hd = w15._find_af3_job_outputs_multi([hd_out], jname)
        if found_hd is None:
            hd_rows.append({**crow, "hd_status": "UNMEASURABLE", "homodimer_ok": False})
            continue
        ev_hd = w16.evaluate_wave16_stage0_apo(
            cand_id=crow["cand_id"],
            sequence=crow["sequence"],
            apo_cif=Path(crow["apo_cif"]),
            apo_summary_json=w15._find_af3_job_outputs_multi([s0_out], crow["job_name"])["summary"],
            homodimer_cif=found_hd["cif"],
            homodimer_summary_json=found_hd["summary"],
            homodimer_confidences_json=found_hd.get("confidences"),
            gal3_mutant=crow.get("gal3_mutant", "N174A"),
            pdb_1kjl=pdb_1kjl or w16.DEFAULT_1KJL_PDB,
        )
        hd_rows.append(
            {
                **crow,
                "homodimer_iptm": ev_hd["homodimer_iptm"],
                "homodimer_ipsae": ev_hd["homodimer_ipsae"],
                "homodimer_ok": ev_hd["homodimer_ok"],
                "hd_status": "PASS" if ev_hd["homodimer_ok"] else "FAIL",
                "homodimer_cif": str(found_hd["cif"]),
            }
        )
    _write_tsv(
        hd_tsv,
        hd_rows,
        ("cand_id", "recipe_id", "hd_status", "homodimer_ok", "homodimer_iptm", "homodimer_ipsae", "apo_ptm", "apo_plddt", "homodimer_cif"),
    )
    hd_passers = [r for r in hd_rows if r.get("homodimer_ok")]

    if stop_after == "hd":
        return {"status": "WAVE16_STOPPED_AFTER_HD", **manifest_payload, "n_hd_passers": len(hd_passers), "hd_summary_tsv": str(hd_tsv)}

    # ------------------------------------------------------------------
    # Stage 5: Staged 5-State Complex AF3 (cs5) -> .done_complex
    # ------------------------------------------------------------------
    c_dir = out_dir / "complex_5state"
    p5a_in = c_dir / "phase5a_inputs"
    p5a_out = c_dir / "phase5a_af3_out"
    p5b_in = c_dir / "phase5b_inputs"
    p5b_out = c_dir / "phase5b_af3_out"
    for d in (p5a_in, p5a_out, p5b_in, p5b_out):
        d.mkdir(parents=True, exist_ok=True)

    n624_info = w14b.load_verified_s4s5_8ser_target(full_bare_cif=full_bare_cif)
    n523_info = cs5.load_verified_n523_ctld_3ser_target(full_bare_cif=full_bare_cif)
    fb_cif = w14.resolve_full_bare_cif(full_bare_cif)
    fb_map = structure.load_full_bare_steric_map(fb_cif, exclude_ranges=((549, 726),)) if fb_cif.exists() else None

    assembled_cands: list[dict[str, Any]] = []
    for crow in hd_passers[: int(top_complex)]:
        rid = str(crow["recipe_id"])
        is_16c = rid.startswith("16c")
        requires_s4 = rid.startswith("16b") or is_16c
        if is_16c and not trimerize_16c:
            s36_idx0 = w16._find_s36_start_in_seq(crow["sequence"], gal3_mutant=crow.get("gal3_mutant", "N174A"))
            lock_pos = crow["sequence"].find(w15.ANCHOR_099_WT_SEQ[:15])
            unp_b = w16._build_s36_block_diagonal_msa(
                full_seq=crow["sequence"],
                s36_start_idx0=int(s36_idx0 or 0),
                gal3_mutant=crow.get("gal3_mutant", "N174A"),
                gal3_msa_json=gal3_msa_json,
                lock_099_start_idx0=(lock_pos if lock_pos >= 0 else None),
                lock_099_len=(79 if lock_pos >= 0 else 0),
                msa_json_099=msa_json_099,
            )
            cand_obj: dict[str, Any] = {
                "cand_id": f"{crow['cand_id']}_sc",
                "recipe_id": rid,
                "track": crow["track"],
                "is_control": False,
                "control_role": "",
                "requires_sushi4_lock": requires_s4,
                "binder_chains": [{"chain_id": "B", "sequence": crow["sequence"], "unpairedMsa": unp_b, "pairedMsa": "", "templates": []}],
            }
        else:
            cand_obj = w16.assemble_wave16_cctri_abc(
                cand_id=f"{crow['cand_id']}_cctri",
                track=crow["track"],
                subunit1_seq=crow["sequence"],
                gal3_mutant=crow.get("gal3_mutant", "N174A"),
                gal3_msa_json=gal3_msa_json,
                msa_json_099=msa_json_099,
            )
            cand_obj.update({"recipe_id": rid, "is_control": False, "control_role": "", "requires_sushi4_lock": requires_s4})
        assembled_cands.append(cand_obj)

    assembled_cands.extend(_build_complex_controls(gal3_msa_json=gal3_msa_json))

    # Phase 5a: pos_n624_a3g3f + n624_a3g1f FIRST
    p5a_states = ("pos_n624_a3g3f", "n624_a3g1f")
    p5a_jsons: dict[tuple[str, str], Path] = {}
    for c_i, cand in enumerate(assembled_cands):
        for st in p5a_states:
            jp = p5a_in / f"{cand['cand_id']}_{st}.json"
            _emit_complex_state_json(
                out_path=jp, cand=cand, state_name=st, n624_info=n624_info, n523_info=n523_info, seed=int(seed) + 30000 + c_i
            )
            p5a_jsons[(cand["cand_id"], st)] = jp

    done_5a = out_dir / ".done_complex_5a"
    if assembled_cands and not done_5a.exists():
        cmd_5a = w15._wrap_with_flock(
            _build_af3_batch_cmd(
                input_dir=p5a_in,
                output_dir=p5a_out,
                af3_py=af3_py,
                af3_dir=af3_dir,
                af3_model_dir=af3_model_dir,
                af3_db_dir=af3_db_dir,
                jax_cache_dir=jax_cache_dir,
                num_samples=int(complex_samples),
                buckets="512,768,1024,1280",
            ),
            gpu_lock_path,
        )
        res_5a = runner(cmd_5a, env=_af3_runtime_env(af3_py, tmp_dir), text=True, capture_output=True)
        if getattr(res_5a, "returncode", 0) != 0:
            raise RuntimeError(f"Phase 5a AF3 failed: {getattr(res_5a, 'stderr', '')}")
        done_5a.write_text(w16._utc_now() + "\n", encoding="utf-8")

    # Score Phase 5a and advance ONLY pos+a3g1f passers (+ controls)
    all_state_scores: dict[str, dict[str, Any]] = {}
    p5b_cands: list[dict[str, Any]] = []
    for cand in assembled_cands:
        cid = cand["cand_id"]
        b_cids = [bc["chain_id"] for bc in cand["binder_chains"]]
        st_map: dict[str, Any] = {}
        for st in p5a_states:
            jname = f"{cid}_{st}"
            pdir = p5a_out / jname.lower()
            if not pdir.exists():
                pdir = p5a_out / jname
            if pdir.is_dir():
                st_map[st] = w16.score_wave16_complex_state(
                    state_name=st,
                    pred_dir=pdir,
                    af3_json=p5a_jsons[(cid, st)],
                    binder_chains=b_cids,
                    requires_sushi4_lock=bool(cand.get("requires_sushi4_lock", False)),
                    full_bare_map=fb_map,
                )
        all_state_scores[cid] = st_map
        p5a_ok = bool(st_map.get("pos_n624_a3g3f", {}).get("state_pass") and st_map.get("n624_a3g1f", {}).get("state_pass"))
        if p5a_ok or cand.get("is_control"):
            p5b_cands.append(cand)

    # Phase 5b: a3g0f, iso1, n523_ctld_a3g3f (+ n624_bare for 16-B/16-C)
    p5b_jsons: dict[tuple[str, str], Path] = {}
    for c_i, cand in enumerate(p5b_cands):
        states_5b = ["n624_a3g0f", "n624_a4g2f_iso1", "n523_ctld_a3g3f"]
        if cand.get("requires_sushi4_lock"):
            states_5b.append("n624_bare")
        for st in states_5b:
            jp = p5b_in / f"{cand['cand_id']}_{st}.json"
            _emit_complex_state_json(
                out_path=jp, cand=cand, state_name=st, n624_info=n624_info, n523_info=n523_info, seed=int(seed) + 40000 + c_i
            )
            p5b_jsons[(cand["cand_id"], st)] = jp

    done_complex = out_dir / ".done_complex"
    if p5b_cands and not done_complex.exists():
        cmd_5b = w15._wrap_with_flock(
            _build_af3_batch_cmd(
                input_dir=p5b_in,
                output_dir=p5b_out,
                af3_py=af3_py,
                af3_dir=af3_dir,
                af3_model_dir=af3_model_dir,
                af3_db_dir=af3_db_dir,
                jax_cache_dir=jax_cache_dir,
                num_samples=int(complex_samples),
                buckets="512,768,1024,1280",
            ),
            gpu_lock_path,
        )
        res_5b = runner(cmd_5b, env=_af3_runtime_env(af3_py, tmp_dir), text=True, capture_output=True)
        if getattr(res_5b, "returncode", 0) != 0:
            raise RuntimeError(f"Phase 5b AF3 failed: {getattr(res_5b, 'stderr', '')}")
        done_complex.write_text(w16._utc_now() + "\n", encoding="utf-8")
    elif not p5b_cands and not done_complex.exists():
        done_complex.write_text(w16._utc_now() + "\n", encoding="utf-8")

    complex_rows: list[dict[str, Any]] = []
    for cand in assembled_cands:
        cid = cand["cand_id"]
        b_cids = [bc["chain_id"] for bc in cand["binder_chains"]]
        st_map = all_state_scores[cid]
        for (c_k, st), jp in p5b_jsons.items():
            if c_k != cid:
                continue
            jname = f"{cid}_{st}"
            pdir = p5b_out / jname.lower()
            if not pdir.exists():
                pdir = p5b_out / jname
            if pdir.is_dir():
                st_map[st] = w16.score_wave16_complex_state(
                    state_name=st,
                    pred_dir=pdir,
                    af3_json=jp,
                    binder_chains=b_cids,
                    requires_sushi4_lock=bool(cand.get("requires_sushi4_lock", False)),
                    full_bare_map=None if st == "n523_ctld_a3g3f" else fb_map,
                )
        panel_ev = w16.evaluate_wave16_complex_panel(
            st_map, requires_sushi4_lock=bool(cand.get("requires_sushi4_lock", False))
        )
        pos_st = st_map.get("pos_n624_a3g3f", {})
        complex_rows.append(
            {
                "cand_id": cid,
                "recipe_id": cand.get("recipe_id", ""),
                "is_control": bool(cand.get("is_control", False)),
                "control_role": cand.get("control_role", ""),
                "panel_pass": panel_ev["panel_pass"],
                "pos_pass": panel_ev["pos_pass"],
                "bare_pass": panel_ev["bare_pass"],
                "all_intact": panel_ev["all_intact"],
                "pos_n_gals_engaged_c45": pos_st.get("n_gals_engaged_c45", ""),
                "pos_ch_pi_trp_tyr_gal": pos_st.get("ch_pi_trp_tyr_gal", pos_st.get("n_gals_chpi_43A", "")),
                "pos_o4_hbond_ok": pos_st.get("o4_hbond_ok", ""),
                "pos_min_gal_o34_dist_A": pos_st.get("min_gal_o34_dist_A", ""),
                "pos_core_fuc_c45": pos_st.get("core_fuc_c45", ""),
                "pos_core_cf_c45": pos_st.get("core_cf_c45", ""),
                "pos_sushi4_polar_bsa_A2": pos_st.get("sushi4_polar_bsa_A2", ""),
                "pos_sushi4_hyd_bsa_A2": pos_st.get("sushi4_hyd_bsa_A2", ""),
                "bare_pair_iptm": st_map.get("n624_bare", {}).get("binder_target_iptm", ""),
                "delta_intra_DIAGNOSTIC_DO_NOT_GATE": panel_ev["delta_intra_DIAGNOSTIC_DO_NOT_GATE"],
                "intra_comp_iptms_DIAGNOSTIC_DO_NOT_GATE": json.dumps(panel_ev["intra_comp_iptms_DIAGNOSTIC_DO_NOT_GATE"]),
            }
        )

    c_tsv = out_dir / "wave16_complex_summary.tsv"
    _write_tsv(
        c_tsv,
        complex_rows,
        (
            "cand_id", "recipe_id", "is_control", "control_role", "panel_pass", "pos_pass", "bare_pass", "all_intact",
            "pos_n_gals_engaged_c45", "pos_ch_pi_trp_tyr_gal", "pos_o4_hbond_ok", "pos_min_gal_o34_dist_A",
            "pos_core_fuc_c45", "pos_core_cf_c45", "pos_sushi4_polar_bsa_A2", "pos_sushi4_hyd_bsa_A2", "bare_pair_iptm",
            "delta_intra_DIAGNOSTIC_DO_NOT_GATE", "intra_comp_iptms_DIAGNOSTIC_DO_NOT_GATE",
        ),
    )
    (out_dir / "wave16_complex_scores.json").write_text(
        json.dumps({"rows": complex_rows, "state_scores": all_state_scores}, indent=2, default=str) + "\n",
        encoding="utf-8",
    )

    return {
        "status": "WAVE16_OVERNIGHT_COMPLETE",
        "out_dir": str(out_dir),
        "n_stage0_passers": len(s0_passers),
        "n_hd_passers": len(hd_passers),
        "n_complex_evaluated": len(complex_rows),
        "stage0_summary_tsv": str(s0_tsv),
        "hd_summary_tsv": str(hd_tsv),
        "complex_summary_tsv": str(c_tsv),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 16 Overnight Resumable 5-Stage Pipeline Runner.")
    ap.add_argument("--out-dir", type=Path, default=w16.DEFAULT_WORK_RUN_DIR)
    ap.add_argument("--recipes", type=str, default=",".join(w16.DEFAULT_OVERNIGHT_RECIPES))
    ap.add_argument("--n-bb-per-recipe", type=int, default=128)
    ap.add_argument("--bb-counts", type=str, default="", help="Optional per-recipe counts e.g. '16b_cterm_n174a=128,16a_cterm_n174a=64'")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--top-bb-per-recipe", type=int, default=16)
    ap.add_argument("--n-mpnn-seq", type=int, default=8)
    ap.add_argument("--max-stage0", "--max-stage0-af3", dest="max_stage0", type=int, default=None)
    ap.add_argument("--top-hd", type=int, default=36)
    ap.add_argument("--top-complex", type=int, default=12)
    ap.add_argument("--complex-samples", type=int, default=5)
    ap.add_argument("--stop-after", type=str, choices=("stage0", "hd", "complex"), default=None)
    ap.add_argument("--dry-run-mode", action="store_true", help="Sets N_bb=8, top_bb=2, n_mpnn_seq=2, max_stage0=36, --stop-after stage0.")
    ap.add_argument("--trimerize-16c", action="store_true")
    ap.add_argument("--seed", type=int, default=20261601)
    ap.add_argument("--pdb-1kjl", type=Path, default=None)
    ap.add_argument("--seed104-cif", type=Path, default=None)
    ap.add_argument("--cif-099", type=Path, default=None)
    ap.add_argument("--cif-15d2", type=Path, default=None)
    ap.add_argument("--full-bare-cif", type=Path, default=None)
    ap.add_argument("--gpu-lock-path", type=Path, default=w16.DEFAULT_GPU_LOCK_PATH)
    args = ap.parse_args()

    n_bb = 8 if args.dry_run_mode else int(args.n_bb_per_recipe)
    top_bb = 2 if args.dry_run_mode else int(args.top_bb_per_recipe)
    n_mpnn = 2 if args.dry_run_mode else int(args.n_mpnn_seq)
    max_s0 = 36 if args.dry_run_mode else args.max_stage0
    stop_after = "stage0" if args.dry_run_mode else args.stop_after

    rec_list = [r.strip() for r in str(args.recipes).split(",") if r.strip()]
    bb_ov = _parse_bb_counts(args.bb_counts, rec_list, n_bb) if args.bb_counts else None

    rep = run_wave16_overnight(
        out_dir=args.out_dir,
        recipes_filter=rec_list,
        n_bb_per_recipe=n_bb,
        bb_counts_override=bb_ov,
        batch_size=int(args.batch_size),
        top_bb_per_recipe=top_bb,
        n_mpnn_seq=n_mpnn,
        max_stage0=max_s0,
        top_hd=int(args.top_hd),
        top_complex=int(args.top_complex),
        complex_samples=int(args.complex_samples),
        stop_after=stop_after,
        trimerize_16c=bool(args.trimerize_16c),
        seed=int(args.seed),
        pdb_1kjl=args.pdb_1kjl,
        seed104_cif=args.seed104_cif,
        cif_099=args.cif_099,
        cif_15d2=args.cif_15d2,
        full_bare_cif=args.full_bare_cif,
        gpu_lock_path=args.gpu_lock_path,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
