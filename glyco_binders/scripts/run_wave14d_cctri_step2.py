#!/usr/bin/env python3
"""Wave 14D Step 2: 5-Seed Verify + 5-State Counter-Screen + Intact MD Prep on `w14c_tb_gal3_n174a_h9_cctri`."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_THIS_FILE = Path(__file__).resolve()
SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else SCRIPTS_DIR
BUNDLED_HALL_DIR = SCRIPTS_DIR / "hallucination"
HALL_DIR = (
    BUNDLED_HALL_DIR
    if (BUNDLED_HALL_DIR / "af3_hall").is_dir()
    else (REPO_ROOT / "scripts" / "hallucination")
)
for _p in (str(BUNDLED_HALL_DIR), str(HALL_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import structure  # noqa: E402
import run_wave14b_5state_counterscreen as cs5  # noqa: E402
import run_wave14b_trivalent_designs as w14b  # noqa: E402
import run_wave14d_stage3_trimer_md as s3md  # noqa: E402
import wave14_gal_triad_geometry as w14  # noqa: E402


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _run_af3_batch(
    *,
    input_dir: Path,
    output_dir: Path,
    log_path: Path,
    done_flag: Path,
    gpu_lock_path: Path,
    num_recycles: int = 5,
    num_diffusion_samples: int = 2,
    force: bool = False,
) -> None:
    if done_flag.exists() and not force:
        return
    af3_py = Path("/opt/soft/anaconda3/envs/af3/bin/python")
    af3_dir = Path("/opt/soft/alphafold3")
    cmd = [
        str(af3_py),
        str(af3_dir / "run_alphafold.py"),
        f"--input_dir={input_dir}",
        f"--output_dir={output_dir}",
        f"--model_dir={af3_dir / 'models'}",
        f"--db_dir={af3_dir / 'public_databases'}",
        "--jax_compilation_cache_dir=<DATA_ROOT>/tmp/jax_cache_af3",
        "--buckets=512,768,1024,1280",
        "--run_data_pipeline=false",
        "--resolve_msa_overlaps=false",
        "--force_output_dir=true",
        f"--num_recycles={int(num_recycles)}",
        f"--num_diffusion_samples={int(num_diffusion_samples)}",
    ]
    env = dict(os.environ)
    env["TZ"] = "UTC"
    env["PATH"] = f"{af3_py.parent}:{env.get('PATH', '')}"
    env["XLA_FLAGS"] = "--xla_gpu_enable_triton_gemm=false"
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env["TMPDIR"] = "<DATA_ROOT>/tmp"
    gpu_lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_mode = fcntl.LOCK_SH if os.environ.get("ALLOW_COEXIST_MD") == "1" else fcntl.LOCK_EX
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with gpu_lock_path.open("a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), lock_mode | fcntl.LOCK_NB)
        try:
            t0 = time.time()
            with log_path.open("w", encoding="utf-8") as log_f:
                proc = subprocess.run(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, check=False)
            if proc.returncode != 0:
                tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
                raise RuntimeError(f"AF3 failed (rc={proc.returncode}):\n{tail}")
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    done_flag.write_text(f"{_utc_now()}\twall_s={time.time() - t0:.2f}\n", encoding="utf-8")


def _score_counter_samples(
    job_out_dir: Path,
    *,
    af3_json: Path,
    binder_chains: tuple[str, ...],
    fb_map: structure.FullBareStericMap | None,
) -> list[dict[str, Any]]:
    sample_dirs = sorted(d for d in job_out_dir.iterdir() if d.is_dir() and d.name.startswith("seed-"))
    if not sample_dirs and job_out_dir.exists():
        sample_dirs = [job_out_dir]
    rows: list[dict[str, Any]] = []
    for sdir in sample_dirs:
        files = w14b.find_af3_sample_files(sdir)
        if files is None:
            continue
        conf_p = files.get("confidences")
        sc = cs5.score_5state_af3_result(
            files["cif"],
            files["summary"],
            confidences_json=conf_p,
            af3_json=af3_json,
            binder_chains=binder_chains,
            full_bare_map=fb_map,
        )
        ac = w14b.extract_af3_confidence_metrics(
            files["summary"], conf_p, binder_chains=binder_chains
        )
        rows.append(
            {
                "seed_sample": sdir.name if sdir != job_out_dir else "top_ranked",
                "model_cif": str(files["cif"]),
                **ac,
                **sc,
            }
        )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 14D Step 2: CC-Tri 5-seed + 5-state verify & intact MD prep.")
    ap.add_argument("--cand-id", type=str, default="w14c_tb_gal3_n174a_h9_cctri")
    ap.add_argument(
        "--staged-5state-dir",
        type=Path,
        default=Path("<DATA_ROOT>/pd/runs/wave14c_5state_counterscreen/af3_5state_inputs"),
    )
    ap.add_argument(
        "--staged-tb-dir",
        type=Path,
        default=Path("<DATA_ROOT>/pd/runs/wave14c_track_b_prep/af3_stage1_inputs/track_b"),
    )
    ap.add_argument(
        "--stage1-pos-out",
        type=Path,
        default=Path("<DATA_ROOT>/pd/runs/wave14c_track_b_stage1/af3_pos_out"),
    )
    ap.add_argument("--work-dir", type=Path, default=Path("<DATA_ROOT>/pd/runs/wave14d_cctri_5state"))
    ap.add_argument(
        "--scores-json",
        type=Path,
        default=Path("<DATA_ROOT>/pd/runs/wave14d_cctri_5state/wave14d_cctri_5state_scores_2026-11-30.json"),
    )
    ap.add_argument("--md-prep-dir", type=Path, default=Path("<DATA_ROOT>/pd/runs/wave14d_cctri_md/prep"))
    ap.add_argument("--gpu-lock-path", type=Path, default=Path("<DATA_ROOT>/tmp/wave12_gpu.lock"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cid = str(args.cand_id)
    b_chains = ("B", "C", "D")
    in_5s_dir = args.staged_5state_dir / cid
    pos_json_src = in_5s_dir / f"{cid}_pos_n624_a3g3f.json"
    bare_json_src = args.staged_tb_dir / f"{cid}_bare_s4s5.json"
    apo_json_src = args.staged_tb_dir / f"{cid}_apo.json"

    verify_in = args.work_dir / "verify_inputs"
    verify_out = args.work_dir / "verify_out"
    counter_in = args.work_dir / "counter_inputs"
    counter_out = args.work_dir / "counter_out"
    verify_in.mkdir(parents=True, exist_ok=True)
    counter_in.mkdir(parents=True, exist_ok=True)

    # 1) 5-seed input for pos_n624_a3g3f
    pos_payload = json.loads(pos_json_src.read_text(encoding="utf-8"))
    pos_payload["modelSeeds"] = [101, 102, 103, 104, 105]
    pos_5seed_json = verify_in / f"{cid}_pos_n624_a3g3f.json"
    if args.force or not pos_5seed_json.exists():
        pos_5seed_json.write_text(json.dumps(pos_payload, indent=2) + "\n", encoding="utf-8")

    # 2) Counter-screen + bare_s4s5 + apo inputs (seed 101, 2 samples each)
    counter_states = ("n624_a3g0f", "n624_a3g1f", "n624_a4g2f_iso1", "n624_a4g2f_iso2", "n523_ctld_a3g3f")
    state_input_map: dict[str, Path] = {"pos_n624_a3g3f": pos_5seed_json}
    for st in counter_states:
        src = in_5s_dir / f"{cid}_{st}.json"
        dst = counter_in / f"{cid}_{st}.json"
        if args.force or not dst.exists():
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        state_input_map[st] = dst
    for extra, src in (("bare_s4s5", bare_json_src), ("apo", apo_json_src)):
        if src.exists():
            dst = counter_in / f"{cid}_{extra}.json"
            if args.force or not dst.exists():
                dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            state_input_map[extra] = dst

    print(f"[{_utc_now()}] Step 2A: Launching 5-seed AF3 verify (2 samples/seed = 10 models) for {cid}...", flush=True)
    _run_af3_batch(
        input_dir=verify_in,
        output_dir=verify_out,
        log_path=args.work_dir / "logs" / "cctri_5seed_af3.log",
        done_flag=args.work_dir / ".done_cctri_5seed",
        gpu_lock_path=args.gpu_lock_path,
        num_recycles=5,
        num_diffusion_samples=2,
        force=args.force,
    )

    print(f"[{_utc_now()}] Step 2B: Launching 7-state counterscreen/bare/apo AF3 (2 samples each) for {cid}...", flush=True)
    _run_af3_batch(
        input_dir=counter_in,
        output_dir=counter_out,
        log_path=args.work_dir / "logs" / "cctri_counter_af3.log",
        done_flag=args.work_dir / ".done_cctri_counter",
        gpu_lock_path=args.gpu_lock_path,
        num_recycles=5,
        num_diffusion_samples=2,
        force=args.force,
    )

    fb_cif = w14.resolve_full_bare_cif(None)
    fb_map = structure.load_full_bare_steric_map(fb_cif, exclude_ranges=((549, 726),))
    ctld_fb_map = structure.load_full_bare_steric_map(
        fb_cif, s4_range=(410, 548), exclude_ranges=((410, 548),)
    )

    # Score all pos_n624_a3g3f samples (5-seed verify + Stage 1 existing)
    pos_job_5s = verify_out / f"{cid}_pos_n624_a3g3f".lower()
    pos_res_5s = w14b.score_af3_seed_samples(
        pos_job_5s, af3_json=pos_5seed_json, binder_chains=b_chains, full_bare_map=fb_map
    )
    st1_pos_dir = args.stage1_pos_out / f"{cid}_pos_n624_a3g3f".lower()
    st1_pos_res = (
        w14b.score_af3_seed_samples(st1_pos_dir, af3_json=pos_json_src, binder_chains=b_chains, full_bare_map=fb_map)
        if st1_pos_dir.exists()
        else {"samples": []}
    )
    all_pos_samples = [
        {**s, "source": "5seed_verify"} for s in pos_res_5s.get("samples", [])
    ] + [{**s, "source": "stage1"} for s in st1_pos_res.get("samples", [])]
    intact_pos_samples = [s for s in all_pos_samples if int(s.get("n_broken_glycan_bonds", 0)) == 0]
    intact_pass3_samples = [s for s in intact_pos_samples if bool(s.get("pass_3"))]
    intact_pass3_samples.sort(
        key=lambda s: (
            -float(s.get("s4_pol_bsa", 0.0)),
            -float(s.get("gal_iptm_mean", 0.0)),
            -float(s.get("b_plddt", 0.0)),
        )
    )
    intact_pos_samples.sort(
        key=lambda s: (
            -int(bool(s.get("pass_3"))),
            int(s.get("fb_clash", 999)),
            int(s.get("fuc_c45", 999)),
            -int(s.get("n_gal", 0)),
            -float(s.get("gal_iptm_mean", 0.0)),
        )
    )

    # Score counter-states, picking best intact (n_broken_glycan_bonds == 0) per state
    state_all_samples: dict[str, list[dict[str, Any]]] = {}
    selected_states_for_5s: dict[str, dict[str, Any]] = {}
    if intact_pos_samples:
        best_p = intact_pos_samples[0]
        p_cif = Path(best_p["model_cif"])
        p_dir = p_cif.parent
        p_files = w14b.find_af3_sample_files(p_dir)
        assert p_files is not None
        p_sc = cs5.score_5state_af3_result(
            p_files["cif"],
            p_files["summary"],
            confidences_json=p_files.get("confidences"),
            af3_json=pos_5seed_json,
            binder_chains=b_chains,
            full_bare_map=fb_map,
        )
        p_ac = w14b.extract_af3_confidence_metrics(
            p_files["summary"], p_files.get("confidences"), binder_chains=b_chains
        )
        selected_states_for_5s["pos_n624_a3g3f"] = {
            "seed_sample": best_p["seed_sample"],
            "source": best_p.get("source"),
            "model_cif": str(p_files["cif"]),
            **p_ac,
            **p_sc,
        }

    for st in counter_states:
        jdir = counter_out / f"{cid}_{st}".lower()
        rows = _score_counter_samples(
            jdir,
            af3_json=state_input_map[st],
            binder_chains=b_chains,
            fb_map=ctld_fb_map if st == "n523_ctld_a3g3f" else fb_map,
        )
        state_all_samples[st] = rows
        intact_rows = [r for r in rows if int(r.get("n_broken_glycan_bonds", 0)) == 0]
        pool = intact_rows if intact_rows else rows
        if pool:
            if st == "n624_a4g2f_iso1":
                # Prefer clean intact a4g2f_iso1 with Pocket 3 empty (N == 0) or lowest broken bonds & clashes
                pool.sort(key=lambda r: (int(r.get("n_broken_glycan_bonds", 99)), int(r.get("gal_c45", {}).get("N", 0)), int(r.get("full_bare_clash_3A", 999))))
            else:
                pool.sort(key=lambda r: (int(r.get("n_broken_glycan_bonds", 99)), int(r.get("core_fuc_c45", 99))))
            selected_states_for_5s[st] = pool[0]

    # Bare_s4s5 and Apo controls
    ctrl_scores: dict[str, Any] = {}
    for extra in ("bare_s4s5", "apo"):
        jdir = counter_out / f"{cid}_{extra}".lower()
        if jdir.exists():
            sample_dirs = sorted(d for d in jdir.iterdir() if d.is_dir() and d.name.startswith("seed-")) or [jdir]
            erows = []
            for sdir in sample_dirs:
                files = w14b.find_af3_sample_files(sdir)
                if files is None:
                    continue
                ac = w14b.extract_af3_confidence_metrics(
                    files["summary"], files.get("confidences"), binder_chains=b_chains
                )
                erows.append({"seed_sample": sdir.name, "model_cif": str(files["cif"]), **ac})
            ctrl_scores[extra] = erows

    eval_5s = cs5.evaluate_5state_counterscreen(selected_states_for_5s)
    out_payload = {
        "scored_utc": _utc_now(),
        "cand_id": cid,
        "n_pos_5seed_samples": len(pos_res_5s.get("samples", [])),
        "n_pos_stage1_samples": len(st1_pos_res.get("samples", [])),
        "n_pos_intact": len(intact_pos_samples),
        "n_pos_intact_pass3": len(intact_pass3_samples),
        "best_intact_pos_sample": intact_pos_samples[0] if intact_pos_samples else None,
        "pos_5seed_samples": pos_res_5s.get("samples", []),
        "pos_stage1_samples": st1_pos_res.get("samples", []),
        "counter_state_all_samples": state_all_samples,
        "selected_intact_5state": selected_states_for_5s,
        "evaluation_5state": eval_5s,
        "controls": ctrl_scores,
        "md_prep_manifest": None,
    }

    if intact_pass3_samples:
        args.md_prep_dir.mkdir(parents=True, exist_ok=True)
        fin_dir = args.md_prep_dir / cid
        fin_dir.mkdir(parents=True, exist_ok=True)
        prep_states: dict[str, Any] = {}
        for arm in s3md.STAGE3_ARMS:
            st_row = selected_states_for_5s.get(arm)
            if st_row is None:
                raise RuntimeError(f"Missing selected sample for Stage 3 arm {arm}")
            if int(st_row.get("n_broken_glycan_bonds", 0)) != 0:
                raise RuntimeError(
                    f"Cannot prep Stage 3 MD arm {arm}: {st_row.get('n_broken_glycan_bonds')} broken glycan bonds"
                )
            cif_p = Path(st_row["model_cif"])
            af3_jp = state_input_map[arm]
            out_pdb = fin_dir / f"{cid}_{arm}_amber_glycam.pdb"
            meta = cs5.prepare_stage3_md_pdb(cif_p, af3_jp, out_pdb, binder_chains=b_chains)
            s3md.verify_pdb_glycosidic_bonds(out_pdb, meta, af3_json=af3_jp, max_bond_A=2.2, raise_on_broken=True)
            prep_states[arm] = {**meta, "source_cif": str(cif_p), "seed_sample": st_row.get("seed_sample")}

        man_p = args.md_prep_dir / "wave14d_cctri_stage3_prep_manifest.json"
        man_payload = {
            "generated_utc": _utc_now(),
            "cand_id": cid,
            "finalists": [{"cand_id": cid, "binder_chains": list(b_chains), "states": prep_states}],
        }
        man_p.write_text(json.dumps(man_payload, indent=2) + "\n", encoding="utf-8")
        out_payload["md_prep_manifest"] = str(man_p)

    args.scores_json.parent.mkdir(parents=True, exist_ok=True)
    args.scores_json.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{_utc_now()}] Step 2 complete: intact_pass3={len(intact_pass3_samples)}/{len(all_pos_samples)} "
        f"covalent_ok={eval_5s['covalent_glycan_ok']} prep_manifest={out_payload['md_prep_manifest']} -> {args.scores_json}",
        flush=True,
    )
    return 0 if intact_pass3_samples else 2


if __name__ == "__main__":
    raise SystemExit(main())
