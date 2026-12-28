#!/usr/bin/env python3
"""Wave 11 Official Database-Free AlphaFold 3 (`AF3` / `AF3H`) Orchestrator on Private Google Colab.

User-authorized ephemeral `af3.bin` workflow on private Colab (`A100,L4` standard shape, `high_mem=False` default):
  - Local cache: `<CONTROL_ROOT>/factorC-binder/glyco_binders/cache/af3_models/af3.bin` (gitignored via `.gitignore`!).
  - NEVER packs `af3.bin` into code tarballs; uploads `af3.bin` separately to `/content/af3_models/af3.bin` ONLY on `--run`.
  - Uses native Jupyter `colab exec` detached launch (`start_new_session=True, close_fds=True`) + `120–150s` poll interval.
  - Supports TWO modes:
      1. `--mode af3h`:     Plateau-driven database-free `af3_hall` (`plateau_enabled=True`, `min_steps=60`,
                            `plateau_patience=45`, `plateau_min_delta=0.05`, `max_steps=300`, `t_min=0.05`).
      2. `--mode validate`: Batched database-free `run_alphafold.py --run_data_pipeline=false` scoring of leads.
  - Mandatory `finally:` remote `rm -rf /content/af3_models` BEFORE `colab stop -s <session>` + `SIGTERM` trap!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(HALL_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_af3h_worker as af3w  # noqa: E402
import run_wave11_optionC_colab as optc  # noqa: E402
from af3_hall import proposals, structure  # noqa: E402
from af3_hall.config import load_config  # noqa: E402

DEFAULT_COLAB_BIN = optc.DEFAULT_COLAB_BIN
DEFAULT_AF3_CHUNK_MB = 16
MAX_AF3_CHUNK_MB = 18
DEFAULT_AF3_CHUNK_BYTES = DEFAULT_AF3_CHUNK_MB * 1024 * 1024
MAX_AF3_CHUNK_BYTES = MAX_AF3_CHUNK_MB * 1024 * 1024
DEFAULT_BASE_CONFIG = REPO_ROOT / "glyco_binders/configs/wave11_phase2_pilot_v2.yaml"
DEFAULT_AF3_LOCAL_CACHE = REPO_ROOT / "glyco_binders/cache/af3_models/af3.bin"
DEFAULT_WORK_AF3_BIN = "work:/opt/soft/alphafold3/models/af3.bin"
DEFAULT_SUSHI4_FASTA = REPO_ROOT / "glyco_binders/inputs/sushi4_5_549_726_8ser_mature.fasta"
DEFAULT_SUSHI4_MSA_JSON = REPO_ROOT / "glyco_binders/inputs/sushi4_5_549_726_8ser_unpaired_msa.json"
DEFAULT_FULL_BARE_CIF = REPO_ROOT / "colab/inputs/full_bare_model.cif"
DEFAULT_OUT_DIR = REPO_ROOT / "glyco_binders/results/wave11_colab_af3h"
DEFAULT_WORKER_SCRIPT = SCRIPTS_DIR / "colab_af3h_worker.py"
DEFAULT_GDRIVE_CACHE_REMOTE = af3w.DEFAULT_GDRIVE_CACHE_REMOTE
DEFAULT_LOCAL_RCLONE_BIN = Path.home() / ".local/bin/rclone"
DEFAULT_LOCAL_RCLONE_CONF = Path.home() / ".config/rclone/rclone.conf"
REMOTE_RCLONE_BIN = str(af3w.DEFAULT_RCLONE_BIN)
REMOTE_RCLONE_CONF = str(af3w.DEFAULT_RCLONE_CONF)

DEFAULT_SEED_SEQ = (
    "AKKIALVLTASATKAQAELTIELLQKQGKEIVIVTNNYASTLATAKELAAKYNIDLHVAN"
    "SDTADAITATVLSLKGDGAIVFGSLAGSAAIVAKLRAAGIATIRVSSDDTDAQVRAKVDA"
    "LIAQIE"
)


def verify_gitignore_excludes_af3_cache(repo_root: Path = REPO_ROOT) -> bool:
    """Confirm `.gitignore` ignores `glyco_binders/cache/` and `af3.bin` so weights can NEVER be committed."""
    gi = repo_root / ".gitignore"
    if not gi.exists():
        return False
    lines = {ln.strip() for ln in gi.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")}
    return ("glyco_binders/cache/" in lines) and ("af3.bin" in lines or "*.bin" in lines)


def ensure_local_af3_bin_cached(
    local_cache: Path = DEFAULT_AF3_LOCAL_CACHE,
    work_src: str = DEFAULT_WORK_AF3_BIN,
) -> Path:
    """Ensure `af3.bin` exists in gitignored local cache (fetching once via scp from `work` ONLY during `--run`)."""
    if not verify_gitignore_excludes_af3_cache():
        raise RuntimeError(".gitignore does not exclude glyco_binders/cache/ and af3.bin; refusing to cache weights!")
    if local_cache.exists() and local_cache.stat().st_size > 100_000_000:
        return local_cache
    local_cache.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = local_cache.with_suffix(".bin.tmp")
    subprocess.run(["scp", "-o", "ConnectTimeout=15", work_src, str(tmp_p)], check=True)
    tmp_p.replace(local_cache)
    return local_cache


def build_colab_af3h_config(
    *,
    job: str,
    binder_seq: str,
    seed: int = 20261129,
    min_steps: int = 60,
    plateau_patience: int = 45,
    plateau_min_delta: float = 0.05,
    max_steps: int = 300,
    t_min: float = 0.05,
    early_kill_step: int | None = 45,
    base_config: Path = DEFAULT_BASE_CONFIG,
    sushi4_fasta: Path = DEFAULT_SUSHI4_FASTA,
    sushi4_msa_json: Path = DEFAULT_SUSHI4_MSA_JSON,
    full_bare_cif: Path = DEFAULT_FULL_BARE_CIF,
) -> dict[str, Any]:
    """Build 1-to-1 Option A calibrated (`W11-03`/`W11-09`/`W11-14`/`W11-17`) + `W11-27` plateau `af3_hall` config for Colab."""
    seq = binder_seq.strip().upper()
    proposals.validate_binder_seq(seq, f"colab_af3h_{job}", exclude_aa="CP", forbid_sequon=True)
    cfg = dict(load_config(base_config))
    cfg.update(
        {
            "job": job,
            "name": job,
            "seed": int(seed),
            "binder_seq": seq,
            "binder_length": len(seq),
            "target_fasta": f"/content/af3h/inputs/{Path(sushi4_fasta).name}",
            "target_msa_json": f"/content/af3h/inputs/{Path(sushi4_msa_json).name}",
            "target_crop_range": [549, 726],
            "target_n_pos": 51,
            "target_n624_1based": 51,
            "sushi4_res_range": [1, 66],
            "glycoform": "A3G3F",
            "include_bare": True,
            "include_apo": True,
            "lazy_bare_interval": 3,
            "lazy_apo_interval": 3,
            "lazy_two_seed": True,
            "two_seed_gate_iptm": 0.25,
            "seed_pool": [11, 22, 33],
            "seed_rotate_interval": 12,
            "second_seed_offset": 100,
            "max_no_improve_steps": 18,
            # Calibrated Option A exponential annealing + W11-27 plateau-driven stopping
            "steps": None,
            "T_init": 0.25,
            "T_final": float(t_min),
            "t_min": float(t_min),
            "half_life": 35.0,
            "temp_schedule": "exp",
            "margin": 0.0,
            "plateau_enabled": True,
            "min_steps": int(min_steps),
            "plateau_patience": int(plateau_patience),
            "plateau_min_delta": float(plateau_min_delta),
            "max_steps": int(max_steps),
            "early_kill_step": early_kill_step,
            "early_kill_metric": "glycan_iptm",
            "early_kill_min_value": 0.20,
            # Option A aromatic CH-pi unlock (W11-14 + carb_blosum W:+2.8/Y:+2.0 + w_max_count=4)
            "mutation_method": "carb_blosum",
            "blosum_temp": 1.5,
            "wf_cap_frac": 0.08,
            "w_max_count": 4,
            "mask_mode": "interface",
            "interface_dist": 6.0,
            "p_nonint": 0.10,
            "mask_refresh_interval": 10,
            "exclude_aa": "CP",
            "forbid_sequon": True,
            "allow_init_forbidden": False,
            "ch_pi_target_chains": None,
            "glycan_sub_epitope_chains": None,
            "glycan_iptm_agg": "sub_epitope_mean",
            "w_ch_pi": 0.35,
            "ch_pi_cap": 3,
            "ch_pi_trp_tyr_only": True,
            "ch_pi_min_dist": 3.2,
            "ch_pi_max_dist": 4.6,
            # Option A calibrated biophysical fixes (W11-03 / W11-09 / W11-17)
            "d0_glycan": 4.0,
            "w5_rmsd_core": 0.0,
            "mpnn_project_interval": 0,
            "mpnn_max_mutations": 4,
            "glyco_stereo_raw_af3": True,
            "hard_reject_stereo_hack": True,
            "w_sugar_clash": 0.40,
            "glyco_min_clash_hard_cutoff": 1.50,
            "glyco_hard_clash_185_min_count": 2,
            "glyco_hard_clash_220_min_count": 6,
            "full_bare_steric_cif": f"/content/af3h/inputs/{Path(full_bare_cif).name}",
            "full_bare_s4_range": [549, 614],
            "full_bare_exclude_ranges": [[549, 726]],
            "full_bare_pred_s4_range": [1, 66],
            "w_full_bare_clash": 0.0,
            "w_full_bare_clash_trigger": 0.40,
            "w_full_bare_clash_cap": 1.60,
            "full_bare_clash_scale": 80.0,
            "burial_mode": "top2_nonroot",
            "f_bur_gly_target": 0.55,
            "w_f_bur_gly": 0.80,
            "apo_holo_rmsd_max": 1.5,
            "buckets": list(af3w.DEFAULT_AF3_BUCKETS),
        }
    )
    return cfg


def resolve_colab_af3h_config(args: argparse.Namespace) -> dict[str, Any]:
    """Load pre-validated JSON config via `--config` (merged with `DEFAULTS`) or build default Option A Colab config."""
    config_path = getattr(args, "config", None)
    if config_path is not None:
        cfg_p = Path(config_path)
        if not cfg_p.exists():
            raise FileNotFoundError(f"--config JSON file not found: {cfg_p}")
        cfg = dict(load_config(cfg_p))
        seq = str(cfg.get("binder_seq") or "").strip().upper()
        if seq and not bool(cfg.get("allow_init_forbidden", False)):
            proposals.validate_binder_seq(
                seq,
                f"colab_af3h_{cfg.get('job') or 'cfg'}",
                exclude_aa=str(cfg.get("exclude_aa", "CP")),
                forbid_sequon=bool(cfg.get("forbid_sequon", True)),
            )
        cfg["buckets"] = list(af3w.DEFAULT_AF3_BUCKETS)
        return cfg
    return build_colab_af3h_config(
        job=args.job,
        binder_seq=args.binder_seq,
        seed=args.seed,
        min_steps=args.min_steps,
        plateau_patience=args.plateau_patience,
        plateau_min_delta=args.plateau_min_delta,
        max_steps=args.max_steps,
        t_min=args.t_min,
        early_kill_step=args.early_kill_step,
        sushi4_fasta=getattr(args, "sushi4_fasta", DEFAULT_SUSHI4_FASTA),
        sushi4_msa_json=getattr(args, "sushi4_msa_json", DEFAULT_SUSHI4_MSA_JSON),
        full_bare_cif=getattr(args, "full_bare_cif", DEFAULT_FULL_BARE_CIF),
    )


def build_colab_af3h_bundle(
    out_dir: Path,
    *,
    mode: str,
    shard_id: str = "af3h1",
    af3h_cfg: dict[str, Any] | None = None,
    val_json_dir: Path | None = None,
    sushi4_fasta: Path = DEFAULT_SUSHI4_FASTA,
    sushi4_msa_json: Path = DEFAULT_SUSHI4_MSA_JSON,
    full_bare_cif: Path = DEFAULT_FULL_BARE_CIF,
) -> dict[str, Any]:
    """Package code + precomputed inputs tarball for Colab AF3/AF3H (ZERO `af3.bin` inside bundle tarball!)."""
    stage = out_dir / "stage"
    stage.mkdir(parents=True, exist_ok=True)
    bundle_path = stage / f"colab_af3h_{mode}_{shard_id}_bundle.tar.gz"

    files_to_pack: list[tuple[Path, str]] = [
        (DEFAULT_WORKER_SCRIPT, "colab_af3h_worker.py"),
    ]
    if mode == "af3h":
        if af3h_cfg is None:
            raise ValueError("af3h_cfg is required for --mode af3h")
        packed_cfg = dict(af3h_cfg)

        def _pick_input(cfg_key: str, arg_path: Path, default_path: Path) -> Path:
            arg_p = Path(arg_path)
            raw_cfg_val = packed_cfg.get(cfg_key)
            if raw_cfg_val and arg_p.resolve() == default_path.resolve():
                cand_p = Path(str(raw_cfg_val))
                if cand_p.exists():
                    return cand_p
            return arg_p

        src_fasta = _pick_input("target_fasta", sushi4_fasta, DEFAULT_SUSHI4_FASTA)
        src_msa = _pick_input("target_msa_json", sushi4_msa_json, DEFAULT_SUSHI4_MSA_JSON)
        src_fb = _pick_input("full_bare_steric_cif", full_bare_cif, DEFAULT_FULL_BARE_CIF)
        if not src_fasta.exists():
            raise FileNotFoundError(f"Missing target_fasta source: {src_fasta}")
        if not src_msa.exists():
            raise FileNotFoundError(f"Missing target_msa_json source: {src_msa}")
        if not src_fb.exists():
            raise FileNotFoundError(f"Missing full_bare_steric_cif source: {src_fb}")

        # Enforce cut-scar, disulfide, W10-05 MSA masking, and sequon gate on bundled target inputs
        check_cfg = dict(packed_cfg)
        check_cfg["target_fasta"] = str(src_fasta)
        check_cfg["target_msa_json"] = str(src_msa)
        check_cfg["full_bare_steric_cif"] = str(src_fb)
        structure.assert_target_cut_scar_clean(check_cfg)

        # Rewrite config paths to match packed Colab archive basenames cleanly (ZERO <DATA_ROOT>/... leakage!)
        packed_cfg["target_fasta"] = f"/content/af3h/inputs/{src_fasta.name}"
        packed_cfg["target_msa_json"] = f"/content/af3h/inputs/{src_msa.name}"
        packed_cfg["full_bare_steric_cif"] = f"/content/af3h/inputs/{src_fb.name}"
        packed_cfg.setdefault("target_crop_range", [549, 726])
        if packed_cfg.get("ref_cif"):
            src_ref = Path(str(packed_cfg["ref_cif"]))
            if src_ref.exists():
                packed_cfg["ref_cif"] = f"/content/af3h/inputs/{src_ref.name}"
                files_to_pack.append((src_ref, f"inputs/{src_ref.name}"))
            else:
                packed_cfg["ref_cif"] = None

        colab_path_rewrites = {
            "out_dir": "/content/af3h/out",
            "out_root": "/content/af3h/out",
            "log_dir": "/content/af3h/logs",
            "tmp_root": "/tmp/af3h_tmp",
            "jax_cache_dir": "/tmp/jax_cache_af3",
            "af3_dir": "/content/alphafold3",
            "model_dir": "/content/af3_models",
            "db_dir": None,
        }
        for k_rw, v_rw in colab_path_rewrites.items():
            if k_rw in packed_cfg:
                packed_cfg[k_rw] = v_rw
        for k_cfg, v_cfg in list(packed_cfg.items()):
            if isinstance(v_cfg, str) and "<DATA_ROOT>" in v_cfg:
                packed_cfg[k_cfg] = None
        if packed_cfg.get("polar_energy_rosetta_bin") is None:
            packed_cfg["polar_energy_fail_loud"] = False
            if packed_cfg.get("mutation_method") == "ligand_mpnn_biased" and packed_cfg.get("mpnn_dir") is None:
                packed_cfg["mutation_method"] = "carb_blosum"
        if packed_cfg.get("mpnn_python") is None and int(packed_cfg.get("mpnn_project_interval") or 0) > 0:
            packed_cfg["mpnn_project_interval"] = 0

        cfg_p = stage / "af3h_config.json"
        cfg_p.write_text(json.dumps(packed_cfg, indent=2) + "\n", encoding="utf-8")

        files_to_pack.extend(
            [
                (cfg_p, "inputs/af3h_config.json"),
                (src_fasta, f"inputs/{src_fasta.name}"),
                (src_msa, f"inputs/{src_msa.name}"),
                (src_fb, f"inputs/{src_fb.name}"),
            ]
        )
        manifest_cand = src_fasta.with_name(src_fasta.name.replace("_mature.fasta", "_manifest.json"))
        if manifest_cand != src_fasta and manifest_cand.exists():
            files_to_pack.append((manifest_cand, f"inputs/{manifest_cand.name}"))
    elif mode == "validate":
        if val_json_dir is None or not val_json_dir.exists():
            raise FileNotFoundError(f"--mode validate requires existing --val-json-dir: {val_json_dir}")
        val_jsons = sorted(val_json_dir.glob("*.json"))
        if not val_jsons:
            raise ValueError(f"No AF3 input *.json files found in {val_json_dir}")
        for jp in val_jsons:
            files_to_pack.append((jp, f"val_jsons/{jp.name}"))
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    with tarfile.open(bundle_path, "w:gz") as tf:
        for src, arc in files_to_pack:
            if not src.exists():
                raise FileNotFoundError(f"Missing bundle source: {src}")
            if any(bad in src.name.lower() for bad in ("af3.bin", "oauth", "rclone")):
                raise ValueError(f"Refusing to pack secret/weight/rclone file into code bundle: {src}")
            tf.add(src, arcname=arc)
        if mode == "af3h":
            # Pack pure-Python `af3_hall` package cleanly (excluding __pycache__)
            af3_hall_pkg = HALL_DIR / "af3_hall"
            for pyf in sorted(af3_hall_pkg.rglob("*")):
                if "__pycache__" in pyf.parts or pyf.suffix == ".pyc" or not pyf.is_file():
                    continue
                rel = pyf.relative_to(HALL_DIR)
                tf.add(pyf, arcname=f"hallucination/{rel.as_posix()}")

    with tarfile.open(bundle_path, "r:gz") as tf:
        names = tf.getnames()
    for nm in names:
        low = nm.lower()
        assert (
            "af3.bin" not in low
            and "drivemount" not in low
            and "oauth" not in low
            and ".env" not in low
            and "rclone" not in low
        )

    return {
        "bundle_path": str(bundle_path),
        "bundle_bytes": int(bundle_path.stat().st_size),
        "mode": mode,
        "shard_id": shard_id,
        "members_count": len(names),
        "zero_af3_bin_in_bundle": True,
        "zero_rclone_conf_in_bundle": True,
    }


def resolve_gdrive_cache_settings(
    *,
    remote: str | None = DEFAULT_GDRIVE_CACHE_REMOTE,
    no_gdrive_cache: bool = False,
    local_rclone_bin: Path = DEFAULT_LOCAL_RCLONE_BIN,
    local_rclone_conf: Path = DEFAULT_LOCAL_RCLONE_CONF,
) -> dict[str, Any]:
    """Resolve whether fast rclone Google Drive cold-start cache is active; auto-disable safely if missing."""
    clean_remote = (remote or "").strip()
    if no_gdrive_cache:
        return {"enabled": False, "remote": None, "reason": "disabled_by_flag"}
    if not clean_remote:
        return {"enabled": False, "remote": None, "reason": "empty_remote"}
    if not Path(local_rclone_bin).exists():
        return {"enabled": False, "remote": None, "reason": f"missing_rclone_bin:{local_rclone_bin}"}
    if not Path(local_rclone_conf).exists():
        return {"enabled": False, "remote": None, "reason": f"missing_rclone_conf:{local_rclone_conf}"}
    return {
        "enabled": True,
        "remote": clean_remote,
        "reason": "enabled",
        "local_rclone_bin": str(local_rclone_bin),
        "local_rclone_conf": str(local_rclone_conf),
    }


def build_remote_wipe_af3_models_py() -> str:
    """Return Python snippet executed in `finally:` via `colab exec` to wipe ephemeral secrets, models & env BEFORE `colab stop`."""
    return (
        "import pathlib, shutil, subprocess\n"
        f"pathlib.Path({REMOTE_RCLONE_CONF!r}).unlink(missing_ok=True)\n"
        f"subprocess.run(['rm', '-rf', {REMOTE_RCLONE_CONF!r}, '/content/af3_models', '/content/af3_env'], check=False)\n"
        "for _p in ('/content/af3_models', '/content/af3_env'):\n"
        "    shutil.rmtree(_p, ignore_errors=True)\n"
        "print('WIPED_AF3_MODELS_OK')\n"
    )


def upload_ephemeral_rclone_to_colab(
    colab_bin: Path,
    cfg_path: Path,
    session_name: str,
    *,
    local_rclone_bin: Path = DEFAULT_LOCAL_RCLONE_BIN,
    local_rclone_conf: Path = DEFAULT_LOCAL_RCLONE_CONF,
    chunk_bytes: int = DEFAULT_AF3_CHUNK_BYTES,
) -> dict[str, Any]:
    """Upload static `rclone` binary (chunked if > chunk_bytes) and ephemeral `/tmp/.rclone_ephemeral.conf` (`chmod 600`) AFTER provisioning."""
    if not local_rclone_bin.exists():
        raise FileNotFoundError(f"Local rclone binary not found: {local_rclone_bin}")
    if not local_rclone_conf.exists():
        raise FileNotFoundError(f"Local rclone config not found: {local_rclone_conf}")

    # 1) Upload rclone binary safely under the 32 MB Base64 GFE limit
    rclone_size = int(local_rclone_bin.stat().st_size)
    if rclone_size > int(chunk_bytes):
        tmp_chunks = Path(f"/tmp/rclone_chunks_{session_name}")
        chunk_paths, expected_sha = split_file_into_chunks(local_rclone_bin, tmp_chunks, chunk_bytes=chunk_bytes)
        remote_chunks = "/tmp/rclone_chunks"
        try:
            optc.run_colab_cmd_with_retry(
                optc.build_colab_exec_cmd(colab_bin, cfg_path, session_name, timeout_s=30.0),
                input_text=f"import pathlib; pathlib.Path({remote_chunks!r}).mkdir(parents=True, exist_ok=True); print('MK_RCLONE_OK')\n",
                max_retries=3, timeout_s=60.0,
            )
            for cp in chunk_paths:
                optc.run_colab_cmd_with_retry(
                    optc.build_colab_upload_cmd(colab_bin, cfg_path, session_name, cp, f"{remote_chunks}/{cp.name}"),
                    max_retries=4, retry_delay_s=5.0, timeout_s=120.0,
                )
            reasm_py = build_remote_reassemble_and_verify_py(
                remote_chunks_dir=remote_chunks,
                chunk_names=[cp.name for cp in chunk_paths],
                remote_dest=REMOTE_RCLONE_BIN,
                expected_sha256=expected_sha,
            )
            proc = optc.run_colab_cmd_with_retry(
                optc.build_colab_exec_cmd(colab_bin, cfg_path, session_name, timeout_s=120.0),
                input_text=reasm_py, max_retries=2, timeout_s=180.0,
            )
            if "AF3_REASSEMBLE_SHA256_OK" not in (proc.stdout or ""):
                raise RuntimeError(f"Remote rclone SHA256 verification failed:\n{(proc.stdout or '')[-500:]}")
            n_rclone_chunks = len(chunk_paths)
        finally:
            shutil.rmtree(tmp_chunks, ignore_errors=True)
    else:
        optc.run_colab_cmd_with_retry(
            optc.build_colab_upload_cmd(colab_bin, cfg_path, session_name, local_rclone_bin, REMOTE_RCLONE_BIN),
            max_retries=3, timeout_s=120.0,
        )
        n_rclone_chunks = 1

    # 2) Upload ephemeral rclone.conf directly to /tmp/.rclone_ephemeral.conf and chmod 600 (NEVER print contents!)
    optc.run_colab_cmd_with_retry(
        optc.build_colab_upload_cmd(colab_bin, cfg_path, session_name, local_rclone_conf, REMOTE_RCLONE_CONF),
        max_retries=3, timeout_s=60.0,
    )
    optc.run_colab_cmd_with_retry(
        optc.build_colab_exec_cmd(colab_bin, cfg_path, session_name, timeout_s=30.0),
        input_text=(
            "import os\n"
            f"os.chmod({REMOTE_RCLONE_BIN!r}, 0o755)\n"
            f"os.chmod({REMOTE_RCLONE_CONF!r}, 0o600)\n"
            "print('RCLONE_EPHEMERAL_READY')\n"
        ),
        max_retries=3, timeout_s=60.0,
    )
    return {
        "remote_rclone_bin": REMOTE_RCLONE_BIN,
        "remote_rclone_conf": REMOTE_RCLONE_CONF,
        "rclone_chunks": n_rclone_chunks,
    }


def build_remote_worker_body(
    *,
    mode: str,
    gdrive_cache_remote: str | None = None,
    buckets: Sequence[int] | None = None,
) -> str:
    """Build detached shell script executed on Colab VM (passing Drive cache flags & canonical /content/af3_env when active)."""
    mode_flags = (
        "--mode af3h --config-json /content/af3h/inputs/af3h_config.json"
        if mode == "af3h"
        else "--mode validate --input-dir /content/af3h/val_jsons"
    )
    if buckets and mode == "validate":
        mode_flags += f" --buckets {','.join(str(int(b)) for b in buckets)}"
    cache_flags = ""
    cleanup_line = ""
    if gdrive_cache_remote:
        cache_flags = (
            f" --venv-dir {shlex.quote(str(af3w.DEFAULT_CANONICAL_AF3_ENV))}"
            f" --gdrive-cache-remote {shlex.quote(str(gdrive_cache_remote))}"
            f" --rclone-bin {shlex.quote(REMOTE_RCLONE_BIN)}"
            f" --rclone-conf {shlex.quote(REMOTE_RCLONE_CONF)}"
        )
        cleanup_line = f"\nrm -f {shlex.quote(REMOTE_RCLONE_CONF)}"
    return (
        "mkdir -p /content/af3h && tar -xzf /content/colab_af3h_bundle.tar.gz -C /content/af3h\n"
        f"python3 -u /content/af3h/colab_af3h_worker.py {mode_flags} "
        f"--model-dir /content/af3_models --out-dir /content/af3h/out{cache_flags}\n"
        "tar -czf /content/af3h_results.tar.gz -C /content/af3h/out ."
        f"{cleanup_line}"
    )


def split_file_into_chunks(
    src: Path,
    chunks_dir: Path,
    *,
    chunk_bytes: int = DEFAULT_AF3_CHUNK_BYTES,
) -> tuple[list[Path], str]:
    """Stream `src` into <= 18 MiB (default 16 MiB -> ~21.3 MiB Base64 JSON < 32 MB GFE cap) ordered `af3_chunk_NNN.part` files."""
    if not src.exists():
        raise FileNotFoundError(f"Source file not found for chunking: {src}")
    csize = int(chunk_bytes)
    if csize <= 0 or csize > MAX_AF3_CHUNK_BYTES:
        raise ValueError(
            f"chunk_bytes must be in (0, {MAX_AF3_CHUNK_BYTES}] (<= {MAX_AF3_CHUNK_MB} MiB raw for <32 MB Base64 PUT), got {csize}"
        )

    chunks_dir.mkdir(parents=True, exist_ok=True)
    for stale in chunks_dir.glob("af3_chunk_*.part"):
        stale.unlink(missing_ok=True)

    h = hashlib.sha256()
    chunk_paths: list[Path] = []
    read_buf = 4 * 1024 * 1024
    with src.open("rb") as fin:
        idx = 0
        while True:
            rem = csize
            out_p = chunks_dir / f"af3_chunk_{idx:03d}.part"
            written = 0
            with out_p.open("wb") as fout:
                while rem > 0:
                    block = fin.read(min(read_buf, rem))
                    if not block:
                        break
                    h.update(block)
                    fout.write(block)
                    written += len(block)
                    rem -= len(block)
            if written == 0:
                out_p.unlink(missing_ok=True)
                break
            chunk_paths.append(out_p)
            idx += 1
    if not chunk_paths:
        raise ValueError(f"Source file {src} is empty (0 bytes)")
    return chunk_paths, h.hexdigest()


def build_remote_reassemble_and_verify_py(
    remote_chunks_dir: str,
    chunk_names: list[str],
    remote_dest: str,
    expected_sha256: str,
) -> str:
    """Build remote Python snippet that reassembles chunks via `cat`, deletes chunks, and fails loud on SHA256 mismatch."""
    if not chunk_names:
        raise ValueError("chunk_names must be non-empty")
    ordered_paths = [f"{remote_chunks_dir.rstrip('/')}/{name}" for name in chunk_names]
    quoted_chunks = " ".join(shlex.quote(p) for p in ordered_paths)
    quoted_dest = shlex.quote(remote_dest)
    shell_cmd = f"cat {quoted_chunks} > {quoted_dest} && rm -f {quoted_chunks}"
    return (
        "import hashlib, pathlib, subprocess, sys\n"
        f"chunks = {ordered_paths!r}\n"
        "missing = [p for p in chunks if not pathlib.Path(p).exists()]\n"
        "if missing:\n"
        "    raise SystemExit(f'MISSING_CHUNKS: {missing}')\n"
        f"dest = pathlib.Path({remote_dest!r})\n"
        "dest.parent.mkdir(parents=True, exist_ok=True)\n"
        f"subprocess.run(['sh', '-c', {shell_cmd!r}], check=True)\n"
        "h = hashlib.sha256()\n"
        "with dest.open('rb') as fh:\n"
        "    for blk in iter(lambda: fh.read(4 * 1024 * 1024), b''):\n"
        "        h.update(blk)\n"
        "actual = h.hexdigest()\n"
        "print(f'AF3_SHA256={actual}')\n"
        f"expected = {expected_sha256!r}\n"
        "if actual != expected:\n"
        "    dest.unlink(missing_ok=True)\n"
        "    raise SystemExit(f'AF3_SHA256_MISMATCH: expected={expected} actual={actual}')\n"
        "print('AF3_REASSEMBLE_SHA256_OK')\n"
    )


def upload_af3_bin_chunked(
    colab_bin: Path,
    cfg_path: Path,
    session_name: str,
    af3_bin_local: Path,
    *,
    remote_models_dir: str = "/content/af3_models",
    chunk_bytes: int = DEFAULT_AF3_CHUNK_BYTES,
    chunks_dir: Path | None = None,
) -> dict[str, Any]:
    """Upload `af3.bin` in <= 18 MiB (default 16 MiB) retry-wrapped chunks, reassemble via `cat`, and verify SHA256."""
    if int(chunk_bytes) <= 0 or int(chunk_bytes) > MAX_AF3_CHUNK_BYTES:
        raise ValueError(
            f"chunk_bytes must be in (0, {MAX_AF3_CHUNK_BYTES}] (<= {MAX_AF3_CHUNK_MB} MiB raw), got {chunk_bytes}"
        )
    local_chunks_dir = chunks_dir if chunks_dir is not None else (af3_bin_local.parent / f"chunks_{session_name}")
    remote_base = remote_models_dir.rstrip("/")
    remote_chunks_dir = f"{remote_base}/chunks"
    remote_dest = f"{remote_base}/af3.bin"

    chunk_paths, expected_sha256 = split_file_into_chunks(af3_bin_local, local_chunks_dir, chunk_bytes=chunk_bytes)
    try:
        optc.run_colab_cmd_with_retry(
            optc.build_colab_exec_cmd(colab_bin, cfg_path, session_name, timeout_s=30.0),
            input_text=(
                f"import pathlib; pathlib.Path({remote_chunks_dir!r}).mkdir(parents=True, exist_ok=True); "
                "print('MK_MODELS_OK')\n"
            ),
            max_retries=3,
            timeout_s=60.0,
        )
        n_chunks = len(chunk_paths)
        for i, cp in enumerate(chunk_paths, start=1):
            remote_cp = f"{remote_chunks_dir}/{cp.name}"
            if i == 1 or i % 10 == 0 or i == n_chunks:
                print(
                    f"[{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}] "
                    f"Uploading af3.bin chunk {i}/{n_chunks} ({cp.stat().st_size / (1024 * 1024):.1f} MiB) -> {remote_cp}",
                    flush=True,
                )
            optc.run_colab_cmd_with_retry(
                optc.build_colab_upload_cmd(colab_bin, cfg_path, session_name, cp, remote_cp),
                max_retries=4,
                retry_delay_s=5.0,
                timeout_s=120.0,
            )

        reassemble_py = build_remote_reassemble_and_verify_py(
            remote_chunks_dir=remote_chunks_dir,
            chunk_names=[cp.name for cp in chunk_paths],
            remote_dest=remote_dest,
            expected_sha256=expected_sha256,
        )
        proc = optc.run_colab_cmd_with_retry(
            optc.build_colab_exec_cmd(colab_bin, cfg_path, session_name, timeout_s=120.0),
            input_text=reassemble_py,
            max_retries=2,
            timeout_s=180.0,
        )
        stdout = proc.stdout or ""
        m = re.search(r"AF3_SHA256=([0-9a-f]{64})", stdout)
        remote_sha = m.group(1) if m else ""
        if "AF3_REASSEMBLE_SHA256_OK" not in stdout or remote_sha != expected_sha256:
            raise RuntimeError(
                f"Remote af3.bin SHA256 verification failed: expected={expected_sha256} remote={remote_sha!r}\n{stdout[-1000:]}"
            )
        print(
            f"[{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}] "
            f"af3.bin reassembled & SHA256 verified ({n_chunks} chunks, sha256={expected_sha256[:12]}...)",
            flush=True,
        )
        return {
            "n_chunks": n_chunks,
            "chunk_bytes": int(chunk_bytes),
            "sha256": expected_sha256,
            "remote_path": remote_dest,
        }
    finally:
        shutil.rmtree(local_chunks_dir, ignore_errors=True)


def run_colab_af3h(args: argparse.Namespace) -> dict[str, Any]:
    """Provision A100/L4 Colab VM, deliver ephemeral rclone or chunked `af3.bin`, run detached AF3/AF3H, wipe & stop VM in finally."""
    if not args.colab_bin.exists():
        raise FileNotFoundError(f"colab CLI not found at {args.colab_bin}")
    pubkey = optc._find_ssh_pubkey()
    gpu_priority = optc.parse_gpu_priority(args.gpu)

    local_rclone_bin = Path(getattr(args, "rclone_bin", DEFAULT_LOCAL_RCLONE_BIN))
    local_rclone_conf = Path(getattr(args, "rclone_conf", DEFAULT_LOCAL_RCLONE_CONF))
    gdrive_cfg = resolve_gdrive_cache_settings(
        remote=getattr(args, "gdrive_cache_remote", DEFAULT_GDRIVE_CACHE_REMOTE),
        no_gdrive_cache=bool(getattr(args, "no_gdrive_cache", False)),
        local_rclone_bin=local_rclone_bin,
        local_rclone_conf=local_rclone_conf,
    )
    af3_bin_on_gdrive = bool(
        gdrive_cfg["enabled"]
        and af3w.rclone_remote_file_exists(
            gdrive_cfg["remote"],
            af3w.AF3_BIN_CACHE_NAME,
            rclone_bin=local_rclone_bin,
            rclone_conf=local_rclone_conf,
        )
    )
    af3_bin_local: Path | None = None
    if not af3_bin_on_gdrive:
        af3_bin_local = ensure_local_af3_bin_cached(args.af3_bin_cache, args.work_af3_bin)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    af3h_cfg = resolve_colab_af3h_config(args) if args.mode == "af3h" else None
    bmeta = build_colab_af3h_bundle(
        out_dir,
        mode=args.mode,
        shard_id=args.shard_id,
        af3h_cfg=af3h_cfg,
        val_json_dir=args.val_json_dir,
        sushi4_fasta=args.sushi4_fasta,
        sushi4_msa_json=args.sushi4_msa_json,
        full_bare_cif=args.full_bare_cif,
    )
    bundle_path = Path(bmeta["bundle_path"])
    session_name = optc.make_shard_session_name(f"af3{args.mode}", args.shard_id)
    cfg_path = Path(f"/tmp/colab_cfg_{session_name}.json")
    gpu_used: str | None = None
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, lambda _s, _f: (_ for _ in ()).throw(SystemExit(143)))
    try:
        gpu_used = optc.provision_colab_gpu(
            args.colab_bin, cfg_path, session_name, gpu_priority,
            shard_id=args.shard_id, high_mem=bool(getattr(args, "high_mem", False)), max_attempts=60,
        )
        # Upload code bundle (ZERO secrets/weights/rclone.conf inside!)
        optc.run_colab_cmd_with_retry(
            optc.build_colab_upload_cmd(args.colab_bin, cfg_path, session_name, bundle_path, "/content/colab_af3h_bundle.tar.gz"),
            max_retries=3, timeout_s=180.0,
        )
        chunk_bytes = int(getattr(args, "chunk_mb", DEFAULT_AF3_CHUNK_MB)) * 1024 * 1024
        if gdrive_cfg["enabled"]:
            upload_ephemeral_rclone_to_colab(
                args.colab_bin,
                cfg_path,
                session_name,
                local_rclone_bin=local_rclone_bin,
                local_rclone_conf=local_rclone_conf,
                chunk_bytes=chunk_bytes,
            )
            if af3_bin_on_gdrive:
                print(
                    f"[{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}] "
                    f"Fast Drive cache active ({gdrive_cfg['remote']}/{af3w.AF3_BIN_CACHE_NAME} found): skipping 69-chunk af3.bin upload!",
                    flush=True,
                )
        if not af3_bin_on_gdrive:
            assert af3_bin_local is not None
            upload_af3_bin_chunked(
                args.colab_bin,
                cfg_path,
                session_name,
                af3_bin_local,
                remote_models_dir="/content/af3_models",
                chunk_bytes=chunk_bytes,
            )
        resolved_buckets, _max_tok = af3w.resolve_af3_buckets_for_inputs(
            args.val_json_dir if args.mode == "validate" else None,
            requested_buckets=getattr(args, "buckets", "") or None,
        )
        remote_body = build_remote_worker_body(
            mode=args.mode,
            gdrive_cache_remote=gdrive_cfg["remote"] if gdrive_cfg["enabled"] else None,
            buckets=resolved_buckets if args.mode == "validate" else None,
        )
        launch_py = optc.build_detached_launch_py("/content/af3h", remote_body)
        lp = optc.run_colab_cmd_with_retry(
            optc.build_colab_exec_cmd(args.colab_bin, cfg_path, session_name, timeout_s=30.0),
            input_text=launch_py, max_retries=3, timeout_s=60.0,
        )
        print(f"[{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}] Detached AF3H launch ok: {(lp.stdout or '').strip()}", flush=True)
        optc.poll_detached_colab_job(
            args.colab_bin, cfg_path, session_name, pubkey, "/content/af3h",
            poll_interval_s=float(args.poll_interval), ssh_timeout_s=45.0, max_consecutive_ssh_errors=5, max_polls=600,
        )
        res_tar = out_dir / "af3h_results.tar.gz"
        optc.run_colab_cmd_with_retry(
            optc.build_colab_download_cmd(args.colab_bin, cfg_path, session_name, "/content/af3h_results.tar.gz", res_tar),
            max_retries=3, timeout_s=300.0,
        )
        raw_out = out_dir / "raw_af3h_out"
        raw_out.mkdir(parents=True, exist_ok=True)
        with tarfile.open(res_tar, "r:gz") as tf:
            tf.extractall(raw_out)
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        # Mandatory ephemeral weight wipe BEFORE stopping Colab VM!
        try:
            subprocess.run(
                optc.build_colab_exec_cmd(args.colab_bin, cfg_path, session_name, timeout_s=30.0),
                input=build_remote_wipe_af3_models_py(),
                text=True, capture_output=True, timeout=45.0,
            )
        except Exception:
            pass
        subprocess.run(optc.build_colab_stop_cmd(args.colab_bin, cfg_path, session_name), text=True, capture_output=True)
        cfg_path.unlink(missing_ok=True)

    summary = {
        "completed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": args.mode,
        "session_name": session_name,
        "gpu_used": gpu_used,
        "bundle": bmeta,
        "out_dir": str(out_dir),
    }
    (out_dir / "colab_af3h_run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / ".done_wave11_colab_af3h").write_text(summary["completed_utc"] + "\n", encoding="utf-8")
    return summary


def run_dry_check(args: argparse.Namespace) -> dict[str, Any]:
    """Zero-GPU / zero-VM dry-check verifying gitignore, Carbon AF3 3.0.1 recipe, L4/A100 env, cleanup, and both modes."""
    assert verify_gitignore_excludes_af3_cache(), ".gitignore must exclude glyco_binders/cache/ and af3.bin"
    gpu_priority = optc.parse_gpu_priority(args.gpu)
    assert "--high-mem" not in optc.build_colab_provision_cmd(args.colab_bin, Path("/tmp/c.json"), "s1", "A100")

    # Verify Carbon's exact Colab AF3 3.0.1 install recipe & build_data
    steps = af3w.build_af3_install_commands()
    step_names = [s["name"] for s in steps]
    assert step_names == [
        "install_uv", "create_py311_venv", "clone_af3",
        "install_dev_reqs", "install_pinned_jax", "install_af3_nodeps", "run_build_data",
    ]
    assert "3.11" in steps[1]["cmd"]
    assert "jax[cuda12]==0.4.34" in steps[4]["cmd"] and "jax-triton==0.2.0" in steps[4]["cmd"]
    assert steps[5]["env"].get("CMAKE_TLS_VERIFY") == "0" and "--no-deps" in steps[5]["cmd"]

    # Verify GPU-aware XLA/JAX env for L4 (<28GB) vs A100-40GB (>=28GB)
    env_l4 = af3w.build_af3_gpu_env(24.0, "NVIDIA_L4_24GB")
    env_a100 = af3w.build_af3_gpu_env(40.0, "NVIDIA_A100_40GB")
    assert env_l4["TF_FORCE_UNIFIED_MEMORY"] == "true" and env_l4["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "3.2"
    assert env_a100["TF_FORCE_UNIFIED_MEMORY"] == "false" and env_a100["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "0.95"
    assert env_l4["XLA_FLAGS"] == "--xla_gpu_enable_triton_gemm=false"
    assert env_l4["JAX_COMPILATION_CACHE_DIR"] != env_a100["JAX_COMPILATION_CACHE_DIR"]

    # Verify mandatory remote wipe script & chunked upload reassembly script (1 <= chunk_mb <= 18)
    wipe_py = build_remote_wipe_af3_models_py()
    assert "/content/af3_models" in wipe_py and "/content/af3_env" in wipe_py and REMOTE_RCLONE_CONF in wipe_py and "rm" in wipe_py
    gdrive_cfg = resolve_gdrive_cache_settings(
        remote=getattr(args, "gdrive_cache_remote", DEFAULT_GDRIVE_CACHE_REMOTE),
        no_gdrive_cache=bool(getattr(args, "no_gdrive_cache", False)),
        local_rclone_bin=Path(getattr(args, "rclone_bin", DEFAULT_LOCAL_RCLONE_BIN)),
        local_rclone_conf=Path(getattr(args, "rclone_conf", DEFAULT_LOCAL_RCLONE_CONF)),
    )
    chunk_mb = int(getattr(args, "chunk_mb", DEFAULT_AF3_CHUNK_MB))
    if not (1 <= chunk_mb <= MAX_AF3_CHUNK_MB):
        raise ValueError(f"--chunk-mb must be in [1, {MAX_AF3_CHUNK_MB}] (<32 MB Base64 GFE cap), got {chunk_mb}")
    chunk_bytes = chunk_mb * 1024 * 1024
    assert 0 < chunk_bytes <= MAX_AF3_CHUNK_BYTES
    reasm_py = build_remote_reassemble_and_verify_py(
        "/content/af3_models/chunks", ["af3_chunk_000.part", "af3_chunk_001.part"], "/content/af3_models/af3.bin", "0" * 64
    )
    assert "cat " in reasm_py and "rm -f " in reasm_py and "AF3_REASSEMBLE_SHA256_OK" in reasm_py

    dry_root = args.out_dir / f"dry_check_{args.mode}"
    val_dir = args.val_json_dir
    if args.mode == "validate" and val_dir is None:
        val_dir = dry_root / "mock_val_jsons"
        val_dir.mkdir(parents=True, exist_ok=True)
        (val_dir / "mock_lead.json").write_text(json.dumps({"name": "mock_lead", "sequences": []}) + "\n", encoding="utf-8")

    af3h_cfg = resolve_colab_af3h_config(args) if args.mode == "af3h" else None
    resolved_buckets, max_tok = af3w.resolve_af3_buckets_for_inputs(
        val_dir if args.mode == "validate" else None,
        requested_buckets=getattr(args, "buckets", "") or None,
    )
    bmeta = build_colab_af3h_bundle(
        dry_root, mode=args.mode, shard_id=args.shard_id, af3h_cfg=af3h_cfg, val_json_dir=val_dir,
        sushi4_fasta=args.sushi4_fasta, sushi4_msa_json=args.sushi4_msa_json, full_bare_cif=args.full_bare_cif,
    )
    return {
        "status": "COLAB_AF3H_DRY_CHECK_PASS",
        "mode": args.mode,
        "gpu_priority": gpu_priority,
        "a100_default_standard_shape_verified": True,
        "gitignore_excludes_af3_cache": True,
        "carbon_af3_301_recipe_verified": True,
        "l4_vs_a100_env_verified": True,
        "remote_wipe_before_stop_verified": True,
        "af3_chunked_upload_verified": True,
        "gdrive_cache_enabled": bool(gdrive_cfg["enabled"]),
        "gdrive_cache_remote": gdrive_cfg["remote"],
        "gdrive_cache_reason": gdrive_cfg["reason"],
        "af3_chunk_mb": int(getattr(args, "chunk_mb", DEFAULT_AF3_CHUNK_MB)),
        "poll_interval_s": float(args.poll_interval),
        "max_input_tokens": max_tok,
        "buckets": list(resolved_buckets),
        "plateau_config": (
            {
                "plateau_enabled": af3h_cfg["plateau_enabled"],
                "min_steps": af3h_cfg["min_steps"],
                "plateau_patience": af3h_cfg["plateau_patience"],
                "plateau_min_delta": af3h_cfg["plateau_min_delta"],
                "max_steps": af3h_cfg["max_steps"],
                "t_min": af3h_cfg["t_min"],
            }
            if af3h_cfg
            else None
        ),
        "bundle": bmeta,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 11 Database-Free AF3 / AF3H on Private Colab (A100/L4).")
    ap.add_argument("--dry-check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--mode", choices=("af3h", "validate"), default="af3h")
    ap.add_argument("--gpu", type=str, default="H100,A100,L4,T4")
    ap.add_argument("--high-mem", action="store_true")
    ap.add_argument("--shard-id", type=str, default="af3h1")
    ap.add_argument("--config", type=Path, default=None, help="Optional pre-validated AF3H JSON config file.")
    ap.add_argument("--job", type=str, default="colab_af3h_a1")
    ap.add_argument("--binder-seq", type=str, default=DEFAULT_SEED_SEQ)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--min-steps", type=int, default=60)
    ap.add_argument("--plateau-patience", type=int, default=45)
    ap.add_argument("--plateau-min-delta", type=float, default=0.05)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--t-min", type=float, default=0.05)
    ap.add_argument("--early-kill-step", type=int, default=45)
    ap.add_argument("--poll-interval", type=float, default=120.0)
    ap.add_argument("--chunk-mb", type=int, default=DEFAULT_AF3_CHUNK_MB)
    ap.add_argument("--gdrive-cache-remote", type=str, default=DEFAULT_GDRIVE_CACHE_REMOTE)
    ap.add_argument("--no-gdrive-cache", action="store_true")
    ap.add_argument("--rclone-bin", type=Path, default=DEFAULT_LOCAL_RCLONE_BIN)
    ap.add_argument("--rclone-conf", type=Path, default=DEFAULT_LOCAL_RCLONE_CONF)
    ap.add_argument("--val-json-dir", type=Path, default=None)
    ap.add_argument("--af3-bin-cache", type=Path, default=DEFAULT_AF3_LOCAL_CACHE)
    ap.add_argument("--work-af3-bin", type=str, default=DEFAULT_WORK_AF3_BIN)
    ap.add_argument("--colab-bin", type=Path, default=DEFAULT_COLAB_BIN)
    ap.add_argument("--buckets", type=str, default="", help="Optional explicit AF3 buckets (auto-extends >=1280 for >1024 tokens).")
    ap.add_argument("--sushi4-fasta", type=Path, default=DEFAULT_SUSHI4_FASTA)
    ap.add_argument("--sushi4-msa-json", type=Path, default=DEFAULT_SUSHI4_MSA_JSON)
    ap.add_argument("--full-bare-cif", type=Path, default=DEFAULT_FULL_BARE_CIF)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    if not args.dry_check and not args.run:
        ap.error("Specify --dry-check or --run")
    if args.dry_check:
        rep = run_dry_check(args)
        print(json.dumps(rep, indent=2))
        return 0
    rep = run_colab_af3h(args)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
