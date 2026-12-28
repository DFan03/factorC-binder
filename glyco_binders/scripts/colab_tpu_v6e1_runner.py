#!/usr/bin/env python3
"""Dedicated Non-Blocking Google Colab TPU v6e-1 (`V6E1`-Only) Allocator & AF3H Runner.

Strictly enforces the PI's TPU v6e-1 rules:
  - Allocates & runs ONLY `V6E1` (`TPU v6e-1`, `32 GB` HBM); NEVER requests or falls back to `V5E1`.
  - Runs completely independently of `wave15-colab-pool.service` so `V6E1` `ReadTimeout` probes
    NEVER slow down GPU job dispatch (`w15-slot*` sessions are never touched or stopped).
  - Keeps live `w15-tpu-v6e1` alive (`--keep-vms-on-exit`, zero auto-stop on idle or exit).
  - Isolates TPU-claimed jobs in `<queue_dir>/tpu_running/` so `colab_pool_manager._reconcile_sessions`
    NEVER collides with or requeues TPU-owned jobs (`pending/` -> `tpu_running/` -> `done/` or `pending/`).
  - Runs `colab_af3h_tpu_worker.py` (`jax[tpu]`, XLA attention, `<= 1536` tokens, tight buckets) and
    records live `compile_s`, `sec/step`, and `CU/hr` telemetry to JSON + log.
"""
from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import shlex
import signal
import subprocess
import sys
import tarfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

_THIS_FILE = Path(__file__).resolve()
SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else SCRIPTS_DIR
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(SCRIPTS_DIR), str(HALL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_af3h_tpu_worker as tpuw  # noqa: E402
import colab_af3h_worker as af3w  # noqa: E402
import colab_pool_manager as cpm  # noqa: E402
import run_wave11_colab_af3h as af3h  # noqa: E402
import run_wave11_optionC_colab as optc  # noqa: E402

LOGGER = logging.getLogger("colab_tpu_v6e1_runner")

TPU_ACCELERATOR: str = "V6E1"
DEFAULT_SESSION_NAME: str = "w15-tpu-v6e1"
DEFAULT_QUEUE_DIR: Path = REPO_ROOT / "glyco_binders" / "runs" / "wave15_multivalent_s4lock" / "pool_queue"
DEFAULT_STATUS_JSON: Path = REPO_ROOT / "glyco_binders" / "logs" / "tpu_v6e1_status.json"
DEFAULT_LOG_PATH: Path = REPO_ROOT / "glyco_binders" / "logs" / "tpu_v6e1_runner.log"
DEFAULT_JOB_ID_PREFIX: str = "w15_15c2_"
DEFAULT_MAX_TOKENS_CAP: int = tpuw.MAX_TPU_AF3_TOKENS  # 1536
DEFAULT_PROBE_INTERVAL_S: float = 300.0
DEFAULT_MAX_BACKOFF_S: float = 1800.0
DEFAULT_PROBE_TIMEOUT_S: float = 45.0
DEFAULT_POLL_INTERVAL_S: float = 20.0
DEFAULT_IDLE_ALERT_S: float = 120.0
DEFAULT_MAX_CONSEC_HEALTH_ERRORS: int = 4

TPU_RUNNING_SUBDIR: str = "tpu_running"
WARM_TPU_MARKER: str = "/content/.warm_af3_tpu_v6e1_ready"
REMOTE_TPU_TOOLS_DIR: str = "/content/tpu_tools"
REMOTE_TPU_JOBS_DIR: str = "/content/tpu_jobs"
REMOTE_TPU_WARM_DIR: str = "/content/tpu_warm_af3"
REMOTE_TPU_AF3_ENV_DIR: str = str(tpuw.DEFAULT_CANONICAL_TPU_AF3_ENV)
REMOTE_TPU_JAX_CACHE_DIR: str = str(tpuw.DEFAULT_TPU_JAX_CACHE_DIR)
REMOTE_AF3_MODELS_DIR: str = "/content/af3_models"
REMOTE_AF3_DIR: str = "/content/alphafold3"
REMOTE_RCLONE_BIN: str = str(af3w.DEFAULT_RCLONE_BIN)
REMOTE_RCLONE_CONF: str = str(af3w.DEFAULT_RCLONE_CONF)
REMOTE_RCLONE_NOOP_CONF: str = "/tmp/.rclone_tpu_noop.conf"


def utc_now_str(ts: float | None = None) -> str:
    """Return ISO-8601 UTC timestamp string (`YYYY-MM-DDTHH:MM:SSZ`)."""
    return cpm.utc_now_str(ts)


def build_colab_tpu_new_cmd(
    colab_bin: Path,
    cfg_path: Path,
    session_name: str,
    tpu: str = TPU_ACCELERATOR,
) -> list[str]:
    """Build `colab new --tpu V6E1` command strictly rejecting `V5E1` or any non-`V6E1` accelerator."""
    norm_tpu = tpuw.validate_tpu_v6e1(tpu)
    if str(session_name).startswith("w15-slot"):
        raise ValueError(f"Refusing GPU pool session prefix in TPU runner: {session_name!r}")
    return [
        str(colab_bin),
        "--auth=oauth2",
        "--config",
        str(cfg_path),
        "new",
        "-s",
        str(session_name),
        "--tpu",
        norm_tpu,
    ]


def classify_tpu_probe_error(err_text: str, *, timed_out: bool = False) -> str:
    """Classify `colab new --tpu V6E1` errors into `'read_timeout'`, `'rate_limit'`, `'account_cap'`, `'pool_shortage'`, `'no_entitlement'`, or `'unknown_error'`."""
    low = (err_text or "").lower()
    if cpm._is_429_rate_limit(low):
        return "rate_limit"
    if timed_out or "readtimeout" in low or "read timed out" in low or "timed out" in low:
        return "read_timeout"
    kind = cpm.classify_colab_new_error(err_text)
    return kind


def compute_tpu_probe_backoff_s(
    err_kind: str,
    *,
    probe_interval_s: float = DEFAULT_PROBE_INTERVAL_S,
    max_backoff_s: float = DEFAULT_MAX_BACKOFF_S,
    consec_412: int = 0,
    consec_429: int = 0,
    consec_no_entitlement: int = 0,
) -> float:
    """Compute next wait seconds after a failed `V6E1` allocation attempt (exponential backoff on 412/429/400)."""
    base = max(1.0, float(probe_interval_s))
    cap = max(base, float(max_backoff_s))
    if err_kind == "account_cap":
        exp = max(0, int(consec_412) - 1)
        return min(cap, base * (2 ** min(4, exp)))
    if err_kind == "rate_limit":
        exp = max(0, int(consec_429) - 1)
        return min(cap, base * (2 ** min(4, exp)))
    if err_kind == "no_entitlement":
        exp = max(0, int(consec_no_entitlement) - 1)
        return min(cap, base * (2 ** min(4, exp)))
    return base


def tpu_queue_subdirs(queue_dir: Path) -> dict[str, Path]:
    """Return queue directories including isolated `tpu_running/` and `stage_tpu/`."""
    base = cpm.queue_subdirs(queue_dir)
    q = Path(queue_dir)
    base["tpu_running"] = q / TPU_RUNNING_SUBDIR
    base["stage_tpu"] = q / "stage_tpu"
    return base


def init_tpu_queue_dirs(queue_dir: Path) -> dict[str, Path]:
    """Ensure standard queue subdirs plus `tpu_running/` and `stage_tpu/` exist."""
    dirs = tpu_queue_subdirs(queue_dir)
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def estimate_job_af3h_tokens(job: Mapping[str, Any]) -> int:
    """Estimate AF3H token count from `config_json` if locally readable, else `job['max_tokens']`."""
    est = int(job.get("max_tokens") or 0)
    cfg_raw = job.get("config_json")
    if cfg_raw:
        cfg_p = Path(str(cfg_raw))
        if cfg_p.is_file():
            try:
                cfg_data = json.loads(cfg_p.read_text(encoding="utf-8"))
                est = max(est, int(tpuw.estimate_af3h_cfg_max_tokens(cfg_data)))
            except Exception:
                pass
    return est


def is_tpu_eligible_af3h_job(
    job: Mapping[str, Any],
    *,
    job_id_prefix: str = DEFAULT_JOB_ID_PREFIX,
    max_tokens_cap: int = DEFAULT_MAX_TOKENS_CAP,
) -> bool:
    """Return True iff `job` is an `af3h` task matching `job_id_prefix` (`w15_15c2_*`) and `<= 1536` tokens."""
    try:
        jtype = cpm.normalize_job_type(str(job.get("job_type", "")))
    except Exception:
        return False
    if jtype != "af3h":
        return False
    jid = str(job.get("job_id") or "")
    if not jid:
        return False
    if job_id_prefix and not jid.startswith(job_id_prefix):
        return False
    est_tok = estimate_job_af3h_tokens(job)
    if est_tok > int(max_tokens_cap):
        return False
    return True


def list_eligible_tpu_pending_jobs(
    queue_dir: Path,
    *,
    job_id_prefix: str = DEFAULT_JOB_ID_PREFIX,
    max_tokens_cap: int = DEFAULT_MAX_TOKENS_CAP,
) -> list[dict[str, Any]]:
    """List pending eligible AF3H jobs sorted by priority (`high > normal > backfill`) then FIFO."""
    dirs = tpu_queue_subdirs(queue_dir)
    pend_jobs = cpm.sort_pending_jobs(cpm._read_jobs_in_dir(dirs["pending"]))
    return [
        j for j in pend_jobs
        if is_tpu_eligible_af3h_job(j, job_id_prefix=job_id_prefix, max_tokens_cap=max_tokens_cap)
    ]


def claim_tpu_job(
    queue_dir: Path,
    job_id: str,
    *,
    session_name: str = DEFAULT_SESSION_NAME,
) -> dict[str, Any] | None:
    """Atomically move `pending/<job_id>.json` -> `tpu_running/<job_id>.json` (invisible to GPU pool reconcile)."""
    dirs = init_tpu_queue_dirs(queue_dir)
    pend_p = dirs["pending"] / f"{job_id}.json"
    tpu_run_p = dirs["tpu_running"] / f"{job_id}.json"
    if not pend_p.exists():
        return None
    try:
        os.replace(pend_p, tpu_run_p)
    except FileNotFoundError:
        return None
    data = json.loads(tpu_run_p.read_text(encoding="utf-8"))
    data["attempts"] = int(data.get("attempts", 0)) + 1
    data["status"] = "tpu_running"
    data["assigned_slot"] = session_name
    data["assigned_gpu"] = TPU_ACCELERATOR
    data["assigned_tpu"] = TPU_ACCELERATOR
    data["started_utc"] = utc_now_str()
    data.setdefault("history", []).append(
        {
            "event": "tpu_claimed",
            "slot": session_name,
            "tpu": TPU_ACCELERATOR,
            "attempt": data["attempts"],
            "utc": data["started_utc"],
        }
    )
    cpm._atomic_write_json(tpu_run_p, data)
    return data


def complete_tpu_job(
    queue_dir: Path,
    job_id: str,
    *,
    result_summary: Mapping[str, Any],
) -> Path:
    """Finalize `tpu_running/<job_id>.json` into `done/<job_id>.json`."""
    dirs = init_tpu_queue_dirs(queue_dir)
    tpu_run_p = dirs["tpu_running"] / f"{job_id}.json"
    done_p = dirs["done"] / f"{job_id}.json"
    data = json.loads(tpu_run_p.read_text(encoding="utf-8")) if tpu_run_p.exists() else {"job_id": job_id}
    data["status"] = "done"
    data["completed_utc"] = utc_now_str()
    data["result"] = dict(result_summary)
    data.setdefault("history", []).append(
        {
            "event": "tpu_completed",
            "slot": data.get("assigned_slot"),
            "tpu": TPU_ACCELERATOR,
            "utc": data["completed_utc"],
        }
    )
    cpm._atomic_write_json(done_p, data)
    tpu_run_p.unlink(missing_ok=True)
    return done_p


def requeue_tpu_job(
    queue_dir: Path,
    job_id: str,
    *,
    reason: str,
) -> tuple[str, Path]:
    """Return failed/interrupted `tpu_running/<job_id>.json` cleanly to `pending/` (or `failed/` if retries exhausted)."""
    dirs = init_tpu_queue_dirs(queue_dir)
    tpu_run_p = dirs["tpu_running"] / f"{job_id}.json"
    if not tpu_run_p.exists():
        pend_p = dirs["pending"] / f"{job_id}.json"
        if pend_p.exists():
            return "pending", pend_p
        raise FileNotFoundError(f"Job {job_id!r} not found in tpu_running/")
    data = json.loads(tpu_run_p.read_text(encoding="utf-8"))
    attempts = int(data.get("attempts", 0))
    max_retries = int(data.get("max_retries", 3))
    now_s = utc_now_str()
    data["last_error"] = reason
    prev_slot = data.pop("assigned_slot", None)
    data.pop("assigned_gpu", None)
    data.pop("assigned_tpu", None)
    data.setdefault("history", []).append(
        {
            "event": "tpu_requeued_or_failed",
            "slot": prev_slot,
            "tpu": TPU_ACCELERATOR,
            "reason": reason,
            "attempt": attempts,
            "utc": now_s,
        }
    )
    if attempts < max_retries:
        data["status"] = "pending"
        data["requeued_utc"] = now_s
        dst = dirs["pending"] / f"{job_id}.json"
        cpm._atomic_write_json(dst, data)
        tpu_run_p.unlink(missing_ok=True)
        return "pending", dst
    data["status"] = "failed"
    data["failed_utc"] = now_s
    dst = dirs["failed"] / f"{job_id}.json"
    cpm._atomic_write_json(dst, data)
    tpu_run_p.unlink(missing_ok=True)
    return "failed", dst


def build_tpu_tools_bundle(stage_dir: Path) -> Path:
    """Pack pure-Python TPU + AF3H worker scripts & `af3_hall` (ZERO `af3.bin`, ZERO `rclone.conf`)."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    bundle = stage_dir / "tpu_tools_bundle.tar.gz"
    script_names = (
        "colab_af3h_tpu_worker.py",
        "colab_af3h_worker.py",
        "run_wave11_colab_af3h.py",
        "run_wave11_optionC_colab.py",
    )
    with tarfile.open(bundle, "w:gz") as tf:
        for nm in script_names:
            src = SCRIPTS_DIR / nm
            if src.exists():
                tf.add(src, arcname=nm)
        af3_hall_pkg = HALL_DIR / "af3_hall"
        if af3_hall_pkg.is_dir():
            for pyf in sorted(af3_hall_pkg.rglob("*")):
                if "__pycache__" in pyf.parts or pyf.suffix == ".pyc" or not pyf.is_file():
                    continue
                tf.add(pyf, arcname=f"hallucination/{pyf.relative_to(HALL_DIR).as_posix()}")
    return bundle


def prepare_tpu_af3h_job_bundle(job: Mapping[str, Any], stage_dir: Path) -> Path:
    """Build isolated job bundle tarball for a TPU AF3H job cleanly (zero `af3.bin`, zero secrets)."""
    jid = str(job["job_id"])
    job_stage = stage_dir / jid
    job_stage.mkdir(parents=True, exist_ok=True)
    cfg_p = Path(str(job["config_json"]))
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    if tpuw.cfg_has_target(cfg):
        meta = af3h.build_colab_af3h_bundle(
            job_stage,
            mode="af3h",
            shard_id=jid,
            af3h_cfg=cfg,
            sushi4_fasta=Path(job.get("sushi4_fasta") or af3h.DEFAULT_SUSHI4_FASTA),
            sushi4_msa_json=Path(job.get("sushi4_msa_json") or af3h.DEFAULT_SUSHI4_MSA_JSON),
            full_bare_cif=Path(job.get("full_bare_cif") or af3h.DEFAULT_FULL_BARE_CIF),
        )
        return Path(meta["bundle_path"])

    # Targetless apo / oligo AF3H run: pack config & optional ref_cif without injecting Sushi4 inputs.
    stage = job_stage / "stage"
    stage.mkdir(parents=True, exist_ok=True)
    bundle_path = stage / f"colab_af3h_af3h_{jid}_bundle.tar.gz"
    packed_cfg = dict(cfg)
    files_to_pack: list[tuple[Path, str]] = [
        (af3h.DEFAULT_WORKER_SCRIPT, "colab_af3h_worker.py"),
    ]
    if packed_cfg.get("ref_cif"):
        src_ref = Path(str(packed_cfg["ref_cif"]))
        if src_ref.exists():
            packed_cfg["ref_cif"] = f"/content/af3h/inputs/{src_ref.name}"
            files_to_pack.append((src_ref, f"inputs/{src_ref.name}"))
        else:
            packed_cfg["ref_cif"] = None
    for k_rw, v_rw in {
        "out_dir": "/content/af3h/out",
        "out_root": "/content/af3h/out",
        "log_dir": "/content/af3h/logs",
        "tmp_root": "/tmp/af3h_tmp",
        "jax_cache_dir": "/tmp/jax_cache_af3",
        "af3_dir": "/content/alphafold3",
        "model_dir": "/content/af3_models",
        "db_dir": None,
    }.items():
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
    packed_cfg_p = stage / "af3h_config.json"
    packed_cfg_p.write_text(json.dumps(packed_cfg, indent=2) + "\n", encoding="utf-8")
    files_to_pack.append((packed_cfg_p, "inputs/af3h_config.json"))
    with tarfile.open(bundle_path, "w:gz") as tf:
        for src_p, arcname in files_to_pack:
            if src_p.exists():
                tf.add(src_p, arcname=arcname)
    return bundle_path


def build_remote_tpu_probe_py() -> str:
    """Return `colab exec` snippet verifying `TpuDevice` (`V6E1` only, zero GPU calls) and warm marker."""
    return (
        "import json, os, pathlib, subprocess\n"
        "for k in ('XLA_PYTHON_CLIENT_PREALLOCATE', 'TF_FORCE_UNIFIED_MEMORY', 'XLA_PYTHON_CLIENT_MEM_FRACTION', 'CUDA_VISIBLE_DEVICES', 'XLA_FLAGS'):\n"
        "    os.environ.pop(k, None)\n"
        "os.environ['JAX_PLATFORMS'] = 'tpu'\n"
        f"venv_py = pathlib.Path({REMOTE_TPU_AF3_ENV_DIR!r}, 'bin', 'python')\n"
        f"warm = int(pathlib.Path({WARM_TPU_MARKER!r}).exists() and pathlib.Path({REMOTE_AF3_MODELS_DIR!r}, 'af3.bin').exists() and venv_py.exists() and pathlib.Path({REMOTE_AF3_DIR!r}, 'run_alphafold.py').exists())\n"
        "probe_py = (\n"
        "    'import json, os; '\n"
        "    'os.environ[\"JAX_PLATFORMS\"] = \"tpu\"; '\n"
        "    'import jax; '\n"
        "    'devs = jax.devices(); '\n"
        "    'backend = jax.default_backend(); '\n"
        "    'tpus = [d for d in devs if \"tpu\" in type(d).__name__.lower() or getattr(d, \"platform\", \"\").lower() == \"tpu\"]; '\n"
        "    'd0 = tpus[0] if tpus else None; '\n"
        "    'mem = dict(d0.memory_stats() or {}) if d0 is not None and hasattr(d0, \"memory_stats\") else {}; '\n"
        "    'bl = float(mem.get(\"bytes_limit\") or 0.0); '\n"
        "    'print(json.dumps({\"backend\": backend, \"tpu_device_present\": bool(backend == \"tpu\" and tpus), \"device_kind\": getattr(d0, \"device_kind\", \"\") if d0 is not None else \"\", \"hbm_gb\": round(bl / (1024.0**3), 2) if bl > 0 else None}))'\n"
        ")\n"
        "res = {'warm_af3_tpu': bool(warm), 'tpu_device_present': False, 'device_kind': '', 'hbm_gb': None, 'pre_warm_pending_jax': False, 'error': None}\n"
        "py_bin = str(venv_py) if venv_py.exists() else 'python3'\n"
        "p = subprocess.run([py_bin, '-c', probe_py], text=True, capture_output=True, timeout=25)\n"
        "if p.returncode == 0 and p.stdout.strip():\n"
        "    try:\n"
        "        data = json.loads(p.stdout.strip().splitlines()[-1])\n"
        "        res.update(data)\n"
        "    except Exception as exc:\n"
        "        res['error'] = str(exc)\n"
        "else:\n"
        "    err = (p.stderr or p.stdout or '').strip()\n"
        "    if (not venv_py.exists()) and ('No module named' in err or 'jax' in err.lower()):\n"
        "        res['pre_warm_pending_jax'] = True\n"
        "    res['error'] = err[-300:]\n"
        "if (not venv_py.exists()) and (not res['tpu_device_present']):\n"
        "    has_tpu_hw = pathlib.Path('/dev/vfio/0').exists() or any(os.environ.get(k) for k in ('COLAB_TPU_ADDR', 'TPU_NAME', 'TPU_ACCELERATOR_TYPE'))\n"
        "    if has_tpu_hw and 'v5' not in str(res.get('device_kind') or '').lower():\n"
        "        res['pre_warm_pending_jax'] = True\n"
        "print('__TPU_PROBE_JSON__=' + json.dumps(res))\n"
    )


def build_remote_tpu_warmup_body(
    *,
    gdrive_cache_remote: str | None,
    af3_sha256: str = af3w.AF3_MODEL_SHA256,
) -> str:
    """Build detached shell script setting up pure-TPU `V6E1` AF3 env + `af3.bin` + `jax_cache_V6E1`."""
    gd_val = cpm.gdrive_remote_val(gdrive_cache_remote)
    py_code = f"""
import json, os, pathlib, shutil, sys
from datetime import datetime, timezone

sys.path.insert(0, {REMOTE_TPU_TOOLS_DIR!r})
import colab_af3h_worker as af3w
import colab_af3h_tpu_worker as tpuw

tpuw.strip_gpu_env_in_place()
model_dir = pathlib.Path({REMOTE_AF3_MODELS_DIR!r})
af3_dir = pathlib.Path({REMOTE_AF3_DIR!r})
venv_dir = pathlib.Path({REMOTE_TPU_AF3_ENV_DIR!r})
jax_dir = pathlib.Path({REMOTE_TPU_JAX_CACHE_DIR!r})
marker = pathlib.Path({WARM_TPU_MARKER!r})
gdrive_remote = {gd_val!r}
rclone_bin = pathlib.Path({REMOTE_RCLONE_BIN!r})
rclone_conf = pathlib.Path({REMOTE_RCLONE_CONF!r})

model_dir.mkdir(parents=True, exist_ok=True)
if not (model_dir / 'af3.bin').exists() and gdrive_remote:
    ok = af3w.pull_af3_bin_from_gdrive_cache(
        remote=gdrive_remote,
        model_dir=model_dir,
        expected_sha256={af3_sha256!r},
        rclone_bin=rclone_bin,
        rclone_conf=rclone_conf,
    )
    if not ok:
        raise RuntimeError('af3.bin missing locally and on Google Drive cache')
if not (model_dir / 'af3.bin').exists():
    raise FileNotFoundError(f'Missing {{model_dir / "af3.bin"}} after TPU warmup')

tpu_env = tpuw.build_af3_tpu_env('V6E1')
tmp_jax_link = pathlib.Path(tpu_env['JAX_COMPILATION_CACHE_DIR'])
jax_dir.mkdir(parents=True, exist_ok=True)
if gdrive_remote:
    try:
        af3w.pull_jax_cache_from_gdrive(
            remote=gdrive_remote,
            gpu_tag='V6E1',
            jax_cache_dir=jax_dir,
            rclone_bin=rclone_bin,
            rclone_conf=rclone_conf,
        )
    except Exception as exc:
        print(f'[warm-tpu-v6e1] WARNING: jax_cache_V6E1 pull failed (continuing cold): {{exc}}', flush=True)

if tmp_jax_link != jax_dir:
    if tmp_jax_link.is_symlink():
        tmp_jax_link.unlink(missing_ok=True)
    elif tmp_jax_link.exists():
        shutil.rmtree(tmp_jax_link, ignore_errors=True)
    tmp_jax_link.symlink_to(jax_dir)

venv_py = tpuw.setup_colab_af3_tpu_env(
    af3_dir=af3_dir,
    venv_dir=venv_dir,
    log_dir=pathlib.Path('/content/tpu_warm_af3/logs'),
    gdrive_cache_remote=gdrive_remote,
    rclone_bin=rclone_bin,
    rclone_conf=rclone_conf,
)
tpu_info = tpuw.detect_tpu_environment(venv_py, tpu_tag='V6E1', jax_cache_dir=jax_dir)
meta = {{
    'warmed_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
    'tpu_accelerator': 'V6E1',
    'tpu_info': tpu_info,
    'venv_py': str(venv_py),
    'model_dir': str(model_dir),
    'jax_cache_dir': str(jax_dir),
    'tmp_jax_symlink': str(tmp_jax_link),
}}
tmp_m = marker.with_name('.warm_af3_tpu_v6e1_ready.tmp')
tmp_m.write_text(json.dumps(meta, indent=2) + '\\n', encoding='utf-8')
os.replace(tmp_m, marker)
print('WARM_TPU_V6E1_READY_OK', json.dumps(meta), flush=True)
""".strip()
    b64 = base64.b64encode(py_code.encode("utf-8")).decode("ascii")
    return "python3 -u -c \"import base64; exec(base64.b64decode(" + repr(b64) + ").decode('utf-8'))\""


def build_remote_tpu_af3h_job_body(
    job: Mapping[str, Any],
    *,
    gdrive_cache_remote: str | None,
    download_chunk_bytes: int = cpm.DEFAULT_DOWNLOAD_CHUNK_BYTES,
) -> str:
    """Build detached shell script executing `colab_af3h_tpu_worker.py --mode af3h` on `w15-tpu-v6e1`."""
    jid = str(job["job_id"])
    jroot = f"{REMOTE_TPU_JOBS_DIR}/{jid}"
    wdir = f"{jroot}/work"
    odir = f"{jroot}/out"
    bundle_remote = f"{jroot}/job_bundle.tar.gz"
    res_remote = f"{jroot}/results.tar.gz"
    manifest_remote = f"{jroot}/results_manifest.json"
    clean_stale = f"rm -rf {wdir} {odir} {res_remote} {manifest_remote} {res_remote}.part_*"
    pkg_cmd = cpm._build_remote_results_packager_cmd(
        job_id=jid,
        res_remote=res_remote,
        manifest_remote=manifest_remote,
        chunk_bytes=download_chunk_bytes,
    )

    strip_gpu_env = (
        "unset XLA_PYTHON_CLIENT_PREALLOCATE TF_FORCE_UNIFIED_MEMORY "
        "XLA_PYTHON_CLIENT_MEM_FRACTION CUDA_VISIBLE_DEVICES XLA_FLAGS\n"
        "export JAX_PLATFORMS=tpu"
    )
    ensure_jax_link = (
        "python3 -c \""
        "import pathlib, shutil; "
        "p = pathlib.Path('/tmp/jax_cache_V6E1'); "
        f"c = pathlib.Path({REMOTE_TPU_JAX_CACHE_DIR!r}); c.mkdir(parents=True, exist_ok=True); "
        "(p.unlink(missing_ok=True) if p.is_symlink() else (shutil.rmtree(p, ignore_errors=True) if p.exists() else None)); "
        "(p.symlink_to(c) if p != c else None)\""
    )
    patch_cfg = (
        "python3 -c \""
        f"import json, pathlib; p = pathlib.Path({wdir!r}) / 'inputs' / 'af3h_config.json'; "
        f"txt = p.read_text(encoding='utf-8').replace('/content/af3h/inputs', {wdir + '/inputs'!r}); "
        "p.write_text(txt, encoding='utf-8')\""
    )
    job_rclone_conf = f"/tmp/.rclone_tpu_job_{jid}.conf"
    gd_remote = cpm.gdrive_remote_val(gdrive_cache_remote)
    if gd_remote:
        rclone_setup = (
            f"if [ -f {shlex.quote(REMOTE_RCLONE_CONF)} ]; then "
            f"cp {shlex.quote(REMOTE_RCLONE_CONF)} {shlex.quote(job_rclone_conf)} && chmod 600 {shlex.quote(job_rclone_conf)}; "
            f"else touch {shlex.quote(job_rclone_conf)}; fi"
        )
        cache_flags = (
            f" --gdrive-cache-remote {shlex.quote(gd_remote)}"
            f" --rclone-bin {shlex.quote(REMOTE_RCLONE_BIN)}"
            f" --rclone-conf {shlex.quote(job_rclone_conf)}"
        )
    else:
        rclone_setup = f"touch {shlex.quote(REMOTE_RCLONE_NOOP_CONF)}"
        cache_flags = f" --rclone-conf {shlex.quote(REMOTE_RCLONE_NOOP_CONF)}"

    buckets_str = ",".join(str(b) for b in tpuw.DEFAULT_TPU_AF3_BUCKETS)
    worker_cmd = (
        f"python3 -u {REMOTE_TPU_TOOLS_DIR}/colab_af3h_tpu_worker.py --mode af3h "
        f"--tpu-accelerator {TPU_ACCELERATOR} "
        f"--config-json {wdir}/inputs/af3h_config.json "
        f"--model-dir {REMOTE_AF3_MODELS_DIR} "
        f"--af3-dir {REMOTE_AF3_DIR} "
        f"--venv-dir {REMOTE_TPU_AF3_ENV_DIR} "
        f"--hall-dir {wdir}/hallucination "
        f"--buckets {buckets_str} "
        f"--out-dir {odir}{cache_flags}"
    )
    return (
        f"{strip_gpu_env}\n"
        f"{clean_stale} && mkdir -p {wdir} {odir} && tar -xzf {bundle_remote} -C {wdir}\n"
        f"{ensure_jax_link}\n"
        f"{patch_cfg}\n"
        f"{rclone_setup}\n"
        f"{worker_cmd}\n"
        f"tar -czf {res_remote} -C {odir} .\n"
        f"{pkg_cmd}"
    )


def summarize_steps_jsonl_metrics(steps_jsonl: Path, bench_json: Path | None = None) -> dict[str, Any]:
    """Extract `compile_s`, `sec_per_step`, `steps_completed`, `hbm_peak_gb`, `last_j_score` from outputs."""
    out: dict[str, Any] = {
        "steps_completed": 0,
        "compile_s": None,
        "sec_per_step": None,
        "hbm_peak_gb": None,
        "hbm_limit_gb": None,
        "last_j_score": None,
    }
    if bench_json is not None and bench_json.exists():
        try:
            bdata = json.loads(bench_json.read_text(encoding="utf-8"))
            out["steps_completed"] = int(bdata.get("n_steps_recorded") or 0)
            out["compile_s"] = bdata.get("first_step_compile_plus_run_s")
            out["sec_per_step"] = bdata.get("steady_sec_per_step")
            out["hbm_peak_gb"] = bdata.get("hbm_peak_gb")
            out["hbm_limit_gb"] = bdata.get("hbm_limit_gb")
            j_scores = bdata.get("j_scores") or []
            if j_scores:
                out["last_j_score"] = j_scores[-1]
            return out
        except Exception:
            pass
    if steps_jsonl.exists():
        bench = tpuw.summarize_tpu_benchmark(steps_jsonl)
        out["steps_completed"] = int(bench.get("n_steps_recorded") or 0)
        out["compile_s"] = bench.get("first_step_compile_plus_run_s")
        out["sec_per_step"] = bench.get("steady_sec_per_step")
        j_scores = bench.get("j_scores") or []
        if j_scores:
            out["last_j_score"] = j_scores[-1]
    return out


class ColabTpuV6E1Runner:
    """Independent `V6E1`-only allocator and AF3H runner for Google Colab TPU v6e-1 (`w15-tpu-v6e1`)."""

    def __init__(
        self,
        *,
        queue_dir: Path | None = None,
        status_json: Path | None = None,
        log_path: Path | None = None,
        colab_bin: Path | None = None,
        colab_config: Path | None = None,
        session_name: str = DEFAULT_SESSION_NAME,
        job_id_prefix: str = DEFAULT_JOB_ID_PREFIX,
        max_tokens_cap: int = DEFAULT_MAX_TOKENS_CAP,
        probe_interval_s: float = DEFAULT_PROBE_INTERVAL_S,
        max_backoff_s: float = DEFAULT_MAX_BACKOFF_S,
        probe_timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
        poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
        idle_alert_s: float = DEFAULT_IDLE_ALERT_S,
        max_consec_health_errors: int = DEFAULT_MAX_CONSEC_HEALTH_ERRORS,
        gdrive_cache_remote: str | None = None,
        no_gdrive_cache: bool = False,
        rclone_bin: Path | None = None,
        rclone_conf: Path | None = None,
        af3_bin_cache: Path | None = None,
        work_af3_bin: str | None = None,
        chunk_mb: int = cpm.DEFAULT_CHUNK_MB,
        download_chunk_mb: int = cpm.DEFAULT_DOWNLOAD_CHUNK_MB,
        keep_vms_on_exit: bool = True,
        proactive_alloc: bool = True,
        notify_desktop_popup: bool = False,
        popup_notify_fn: Callable[[dict[str, Any]], Any] | None = None,
        runner: Callable[..., Any] | None = None,
        clock_fn: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        if str(session_name).startswith("w15-slot"):
            raise ValueError(f"TPU runner must NEVER use GPU slot prefix 'w15-slot*': {session_name!r}")
        self.session_name = str(session_name)
        self.tpu_accelerator = TPU_ACCELERATOR
        self.queue_dir = Path(queue_dir) if queue_dir is not None else DEFAULT_QUEUE_DIR
        self.dirs = init_tpu_queue_dirs(self.queue_dir)
        self.status_json = Path(status_json) if status_json is not None else DEFAULT_STATUS_JSON
        self.log_path = Path(log_path) if log_path is not None else DEFAULT_LOG_PATH
        self.state_file = self.queue_dir / "tpu_v6e1_state.json"

        self.colab_bin = Path(colab_bin) if colab_bin is not None else cpm.DEFAULT_COLAB_BIN
        self.colab_config = Path(colab_config) if colab_config is not None else cpm.DEFAULT_COLAB_CONFIG
        self.job_id_prefix = str(job_id_prefix)
        self.max_tokens_cap = min(tpuw.MAX_TPU_AF3_TOKENS, max(256, int(max_tokens_cap)))
        self.probe_interval_s = max(5.0, float(probe_interval_s))
        self.max_backoff_s = max(self.probe_interval_s, float(max_backoff_s))
        self.probe_timeout_s = max(5.0, float(probe_timeout_s))
        self.poll_interval_s = max(0.1, float(poll_interval_s))
        self.idle_alert_s = max(0.0, float(idle_alert_s))
        self.max_consec_health_errors = max(1, int(max_consec_health_errors))
        self.chunk_bytes = int(chunk_mb) * 1024 * 1024
        self.download_chunk_bytes = max(1024, int(download_chunk_mb) * 1024 * 1024)
        self.keep_vms_on_exit = bool(keep_vms_on_exit)
        self.proactive_alloc = bool(proactive_alloc)
        self.notify_desktop_popup = bool(notify_desktop_popup)
        self.popup_notify_fn = popup_notify_fn

        self.runner = runner if runner is not None else subprocess.run
        self.clock_fn = clock_fn if clock_fn is not None else time.time
        self.sleep_fn = sleep_fn if sleep_fn is not None else time.sleep
        self.stop_requested = False

        eff_remote = af3h.DEFAULT_GDRIVE_CACHE_REMOTE if gdrive_cache_remote is None else gdrive_cache_remote
        self.rclone_bin = Path(rclone_bin) if rclone_bin is not None else af3h.DEFAULT_LOCAL_RCLONE_BIN
        self.rclone_conf = Path(rclone_conf) if rclone_conf is not None else af3h.DEFAULT_LOCAL_RCLONE_CONF
        self.af3_bin_cache = Path(af3_bin_cache) if af3_bin_cache is not None else af3h.DEFAULT_AF3_LOCAL_CACHE
        self.work_af3_bin = str(work_af3_bin) if work_af3_bin is not None else af3h.DEFAULT_WORK_AF3_BIN
        self.gdrive_cfg = af3h.resolve_gdrive_cache_settings(
            remote=eff_remote,
            no_gdrive_cache=no_gdrive_cache,
            local_rclone_bin=self.rclone_bin,
            local_rclone_conf=self.rclone_conf,
        )

        # Runtime state
        self.vm_state: str = "UNALLOCATED"  # UNALLOCATED | WARMING | IDLE | RUNNING
        self.tpu_verified: bool = False
        self.tpu_device_kind: str | None = None
        self.hbm_gb: float | None = None
        self.warm_af3_tpu: bool = False
        self.tools_uploaded: bool = False
        self.created_at_ts: float | None = None
        self.created_utc: str | None = None
        self.idle_since_ts: float | None = None

        self.warm_remote_dir: str | None = None
        self.warm_log_offset: int = 0
        self.current_job_id: str | None = None
        self.current_job_remote_dir: str | None = None
        self.current_job_log_offset: int = 0
        self.current_job_started_ts: float | None = None
        self.current_job_metrics: dict[str, Any] = {}

        self.probe_attempts: int = 0
        self.next_probe_ts: float = 0.0
        self.last_probe_utc: str | None = None
        self.last_probe_outcome: str | None = None
        self.last_probe_error: str | None = None
        self.consec_412: int = 0
        self.consec_429: int = 0
        self.consec_no_entitlement: int = 0
        self.consec_shortage: int = 0
        self.consec_health_errors: int = 0
        self.dead_pid_polls: int = 0

        self.completed_jobs: int = 0
        self.requeued_jobs: int = 0
        self.last_completed_metrics: dict[str, Any] = {}
        self.last_usage: dict[str, Any] = {}
        self.last_grab_alert: dict[str, Any] = {}

        self._load_persisted_state()

    def _assert_tpu_session_only(self, sess: str) -> None:
        if sess != self.session_name or sess.startswith("w15-slot"):
            raise RuntimeError(f"TPU runner safety violation: attempted access to {sess!r} (allowed={self.session_name!r})")

    def _load_persisted_state(self) -> None:
        if not self.state_file.exists():
            return
        try:
            raw = json.loads(self.state_file.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(raw, dict):
            return
        self.probe_attempts = int(raw.get("probe_attempts") or 0)
        self.next_probe_ts = float(raw.get("next_probe_ts") or 0.0)
        self.last_probe_utc = raw.get("last_probe_utc")
        self.last_probe_outcome = raw.get("last_probe_outcome")
        self.last_probe_error = raw.get("last_probe_error")
        self.consec_412 = int(raw.get("consec_412") or 0)
        self.consec_429 = int(raw.get("consec_429") or 0)
        self.consec_no_entitlement = int(raw.get("consec_no_entitlement") or 0)
        self.consec_shortage = int(raw.get("consec_shortage") or 0)
        self.completed_jobs = int(raw.get("completed_jobs") or 0)
        self.requeued_jobs = int(raw.get("requeued_jobs") or 0)
        if isinstance(raw.get("last_completed_metrics"), dict):
            self.last_completed_metrics = dict(raw["last_completed_metrics"])
        if raw.get("vm_state") in ("WARMING", "IDLE", "RUNNING"):
            self.vm_state = str(raw["vm_state"])
            self.tpu_verified = bool(raw.get("tpu_verified", False))
            self.tpu_device_kind = raw.get("tpu_device_kind")
            self.hbm_gb = raw.get("hbm_gb")
            self.warm_af3_tpu = bool(raw.get("warm_af3_tpu", False))
            self.created_at_ts = raw.get("created_at_ts")
            self.created_utc = raw.get("created_utc")
            self.idle_since_ts = raw.get("idle_since_ts")
            self.warm_remote_dir = raw.get("warm_remote_dir")
            self.warm_log_offset = int(raw.get("warm_log_offset") or 0)
            self.current_job_id = raw.get("current_job_id")
            self.current_job_remote_dir = raw.get("current_job_remote_dir")
            self.current_job_log_offset = int(raw.get("current_job_log_offset") or 0)
            self.current_job_started_ts = raw.get("current_job_started_ts")
            if isinstance(raw.get("current_job_metrics"), dict):
                self.current_job_metrics = dict(raw["current_job_metrics"])

    def _save_persisted_state(self) -> None:
        payload = {
            "updated_utc": utc_now_str(self.clock_fn()),
            "session_name": self.session_name,
            "tpu_accelerator": self.tpu_accelerator,
            "vm_state": self.vm_state,
            "tpu_verified": self.tpu_verified,
            "tpu_device_kind": self.tpu_device_kind,
            "hbm_gb": self.hbm_gb,
            "warm_af3_tpu": self.warm_af3_tpu,
            "created_at_ts": self.created_at_ts,
            "created_utc": self.created_utc,
            "idle_since_ts": self.idle_since_ts,
            "warm_remote_dir": self.warm_remote_dir,
            "warm_log_offset": self.warm_log_offset,
            "current_job_id": self.current_job_id,
            "current_job_remote_dir": self.current_job_remote_dir,
            "current_job_log_offset": self.current_job_log_offset,
            "current_job_started_ts": self.current_job_started_ts,
            "current_job_metrics": dict(self.current_job_metrics),
            "probe_attempts": self.probe_attempts,
            "next_probe_ts": self.next_probe_ts,
            "last_probe_utc": self.last_probe_utc,
            "last_probe_outcome": self.last_probe_outcome,
            "last_probe_error": self.last_probe_error,
            "consec_412": self.consec_412,
            "consec_429": self.consec_429,
            "consec_no_entitlement": self.consec_no_entitlement,
            "consec_shortage": self.consec_shortage,
            "completed_jobs": self.completed_jobs,
            "requeued_jobs": self.requeued_jobs,
            "last_completed_metrics": dict(self.last_completed_metrics),
        }
        cpm._atomic_write_json(self.state_file, payload)

    def _run_cmd(
        self,
        cmd: list[str],
        *,
        input_text: str | None = None,
        timeout_s: float = 60.0,
        env: dict[str, str] | None = None,
    ) -> Any:
        kw: dict[str, Any] = {"text": True, "capture_output": True, "timeout": timeout_s}
        if input_text is not None:
            kw["input"] = input_text
        if env is not None:
            kw["env"] = env
        return self.runner(cmd, **kw)

    def _exec_py(self, py_code: str, *, timeout_s: float = 30.0) -> Any:
        self._assert_tpu_session_only(self.session_name)
        cmd = optc.build_colab_exec_cmd(self.colab_bin, self.colab_config, self.session_name, timeout_s=timeout_s)
        return self._run_cmd(cmd, input_text=py_code, timeout_s=timeout_s + 15.0)

    def _query_sessions(self) -> dict[str, dict[str, Any]] | None:
        try:
            proc = self._run_cmd(cpm.build_colab_sessions_cmd(self.colab_bin, self.colab_config), timeout_s=45.0)
        except Exception as exc:
            LOGGER.warning("Transient colab sessions error: %s", exc)
            return None
        if getattr(proc, "returncode", 1) != 0:
            return None
        return cpm.parse_colab_sessions_output(getattr(proc, "stdout", "") or "")

    def _query_usage(self) -> dict[str, Any]:
        try:
            proc = self._run_cmd(cpm.build_colab_usage_cmd(self.colab_bin, self.colab_config), timeout_s=30.0)
            if getattr(proc, "returncode", 1) == 0:
                parsed = cpm.parse_colab_usage_output(getattr(proc, "stdout", "") or "")
                parsed["stale"] = False
                self.last_usage = parsed
                return parsed
        except Exception as exc:
            LOGGER.warning("Transient colab usage error: %s", exc)
        if self.last_usage:
            stale = dict(self.last_usage)
            stale["stale"] = True
            return stale
        return {
            "balance_cu": None,
            "usage_rate_cu_hr": None,
            "active_assignments": None,
            "fetched_utc": None,
            "stale": True,
        }

    def _probe_remote_tpu(self) -> dict[str, Any] | None:
        try:
            proc = self._exec_py(build_remote_tpu_probe_py(), timeout_s=35.0)
        except Exception as exc:
            LOGGER.warning("Remote TPU probe exception on %s: %s", self.session_name, exc)
            return None
        if getattr(proc, "returncode", 1) != 0:
            return None
        for ln in (getattr(proc, "stdout", "") or "").splitlines():
            if ln.startswith("__TPU_PROBE_JSON__="):
                try:
                    return json.loads(ln.split("=", 1)[1])
                except Exception:
                    return None
        return None

    def _verify_remote_tpu_v6e1(self) -> tuple[bool, dict[str, Any]]:
        """Probe remote VM and enforce `TpuDevice` + `V6E1` (or allow pre-warm if JAX isn't installed yet)."""
        probe = self._probe_remote_tpu()
        if probe is None:
            return False, {"error": "remote_probe_failed"}
        warm = bool(probe.get("warm_af3_tpu", False))
        present = bool(probe.get("tpu_device_present", False))
        pre_warm_pending = bool(probe.get("pre_warm_pending_jax", False))
        dev_kind = str(probe.get("device_kind") or "")
        hbm_gb = probe.get("hbm_gb")

        if present:
            try:
                tpuw.validate_tpu_v6e1(dev_kind)
            except ValueError as exc:
                probe["error"] = str(exc)
                return False, probe
            if hbm_gb is not None and float(hbm_gb) < tpuw.MIN_V6E1_HBM_GB:
                probe["error"] = f"TPU HBM {hbm_gb} GB < {tpuw.MIN_V6E1_HBM_GB} GB (non-V6E1 rejected)"
                return False, probe
            self.tpu_verified = True
            self.tpu_device_kind = dev_kind or "TPU v6e"
            self.hbm_gb = float(hbm_gb) if hbm_gb is not None else 32.0
            self.warm_af3_tpu = warm
            return True, probe

        if (not warm) and pre_warm_pending:
            self.tpu_verified = False
            self.warm_af3_tpu = False
            return True, probe

        return False, probe

    def _reset_vm_state(self) -> None:
        self.vm_state = "UNALLOCATED"
        self.tpu_verified = False
        self.tpu_device_kind = None
        self.hbm_gb = None
        self.warm_af3_tpu = False
        self.tools_uploaded = False
        self.created_at_ts = None
        self.created_utc = None
        self.idle_since_ts = None
        self.warm_remote_dir = None
        self.warm_log_offset = 0
        self.current_job_id = None
        self.current_job_remote_dir = None
        self.current_job_log_offset = 0
        self.current_job_started_ts = None
        self.current_job_metrics = {}
        self.consec_health_errors = 0
        self.dead_pid_polls = 0

    def _recover_orphaned_tpu_running(self, reason: str) -> None:
        tpu_run_jobs = cpm._read_jobs_in_dir(self.dirs["tpu_running"])
        for job in tpu_run_jobs:
            jid = str(job["job_id"])
            if self.vm_state == "RUNNING" and jid == self.current_job_id:
                continue
            outcome, dst = requeue_tpu_job(self.queue_dir, jid, reason=reason)
            self.requeued_jobs += 1
            LOGGER.warning("Recovered TPU job %s -> %s (%s)", jid, outcome, dst)

    def _handle_lost_tpu_vm(self, reason: str) -> None:
        LOGGER.warning("Lost TPU session %s (%s); recovering tpu_running/ jobs (NOT touching GPU slots)...", self.session_name, reason)
        if self.current_job_id:
            try:
                outcome, dst = requeue_tpu_job(self.queue_dir, self.current_job_id, reason=reason)
                self.requeued_jobs += 1
                LOGGER.info("Returned interrupted TPU job %s -> %s (%s)", self.current_job_id, outcome, dst)
            except FileNotFoundError:
                pass
        self._reset_vm_state()
        self._recover_orphaned_tpu_running(reason)

    def _emit_tpu_grab_popup(self, now_ts: float, *, source: str) -> dict[str, Any]:
        """Fire optional non-blocking <CONTROL_HOST> desktop popup when TPU v6e-1 is grabbed (zero iMessage)."""
        dev_kind = self.tpu_device_kind or "TPU v6e"
        hbm_str = f"{self.hbm_gb:.0f}GB HBM" if self.hbm_gb is not None else "32GB HBM"
        msg = (
            f"[Colab TPU] Grabbed {self.tpu_accelerator} ({dev_kind}, {hbm_str}) "
            f"on {self.session_name} — {self.vm_state} (warm={self.warm_af3_tpu})"
        )
        rec: dict[str, Any] = {
            "timestamp_utc": utc_now_str(now_ts),
            "session_name": self.session_name,
            "tpu_accelerator": self.tpu_accelerator,
            "device_kind": dev_kind,
            "hbm_gb": self.hbm_gb,
            "state": self.vm_state,
            "warm_af3_tpu": self.warm_af3_tpu,
            "source": source,
            "message": msg,
        }
        self.last_grab_alert = dict(rec)
        if self.popup_notify_fn is not None:
            try:
                self.popup_notify_fn(dict(rec))
            except Exception as exc:
                LOGGER.warning("TPU popup_notify_fn failed for %s: %s", self.session_name, exc)
        elif self.notify_desktop_popup:
            cpm.launch_desktop_popup("Colab GPU/TPU Grabbed", msg)
        return rec

    def _reconcile_tpu_session(self, live_sessions: dict[str, dict[str, Any]] | None, now_ts: float) -> None:
        if live_sessions is None:
            return
        # Strictly inspect ONLY self.session_name (`w15-tpu-v6e1`); NEVER touch `w15-slot*`!
        tpu_info = live_sessions.get(self.session_name)
        if tpu_info is None:
            if self.vm_state != "UNALLOCATED":
                self._handle_lost_tpu_vm(reason="tpu_session_missing_from_colab_sessions")
            else:
                self._recover_orphaned_tpu_running(reason="orphaned_tpu_running_without_live_vm")
            return

        hw = str(tpu_info.get("hardware") or "")
        try:
            tpuw.validate_tpu_v6e1(hw)
        except ValueError as exc:
            LOGGER.error("Session %s has forbidden non-V6E1 hardware %r (%s); refusing to adopt/run.", self.session_name, hw, exc)
            self.last_probe_error = str(exc)
            if self.vm_state != "UNALLOCATED":
                self._handle_lost_tpu_vm(reason=f"forbidden_tpu_hardware:{hw}")
            return

        if self.vm_state == "UNALLOCATED":
            ok, probe = self._verify_remote_tpu_v6e1()
            if not ok:
                LOGGER.warning("Adopted %s check failed TpuDevice/V6E1 verification: %s", self.session_name, probe)
                self.last_probe_error = str(probe.get("error") or "tpu_device_verification_failed")
                return
            self.created_at_ts = now_ts
            self.created_utc = utc_now_str(now_ts)
            self.consec_412 = 0
            self.consec_429 = 0
            self.consec_no_entitlement = 0
            self.consec_shortage = 0
            self.last_probe_error = None
            tpu_run_jobs = cpm._read_jobs_in_dir(self.dirs["tpu_running"])
            if len(tpu_run_jobs) == 1:
                rjob = tpu_run_jobs[0]
                self.vm_state = "RUNNING"
                self.current_job_id = str(rjob["job_id"])
                self.current_job_remote_dir = f"{REMOTE_TPU_JOBS_DIR}/{self.current_job_id}"
                self.current_job_log_offset = 0
                self.idle_since_ts = None
            else:
                self.vm_state = "IDLE"
                self.idle_since_ts = now_ts
                self._recover_orphaned_tpu_running(reason="orphaned_tpu_running_on_adopt")
            LOGGER.info(
                "Adopted live V6E1 session %s (device=%s, hbm=%s GB, warm=%s, tpu_verified=%s)",
                self.session_name,
                self.tpu_device_kind,
                self.hbm_gb,
                self.warm_af3_tpu,
                self.tpu_verified,
            )
            self._emit_tpu_grab_popup(now_ts, source="adopted")

    def _probe_allocate_v6e1(self, now_ts: float) -> bool:
        """Probe `colab new --tpu V6E1` ONLY (NEVER `V5E1`) with clean per-attempt timeout & backoff."""
        self.probe_attempts += 1
        self.last_probe_utc = utc_now_str(now_ts)
        cmd = build_colab_tpu_new_cmd(self.colab_bin, self.colab_config, self.session_name, TPU_ACCELERATOR)
        probe_env = {
            **os.environ,
            "COLAB_CLI_ASSIGN_RETRIES": "0",
            "COLAB_CLI_RETRY_BACKOFF": "1",
            "COLAB_CLI_REQUEST_TIMEOUT": str(int(self.probe_timeout_s)),
        }
        LOGGER.info(
            "Probing V6E1 ONLY (session=%s, attempt=%d, timeout=%.0fs)...",
            self.session_name,
            self.probe_attempts,
            self.probe_timeout_s,
        )
        timed_out = False
        raw_err = ""
        rc = 1
        try:
            proc = self._run_cmd(cmd, timeout_s=self.probe_timeout_s + 15.0, env=probe_env)
            rc = int(getattr(proc, "returncode", 1))
            raw_err = ((getattr(proc, "stderr", "") or "") + "\n" + (getattr(proc, "stdout", "") or "")).strip()
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            raw_err = f"ReadTimeout / subprocess.TimeoutExpired after {self.probe_timeout_s}s: {exc}"
        except Exception as exc:
            raw_err = str(exc)

        if rc == 0 and not timed_out:
            self.last_probe_outcome = "allocated"
            self.last_probe_error = None
            self.consec_412 = 0
            self.consec_429 = 0
            self.consec_no_entitlement = 0
            self.consec_shortage = 0
            self.next_probe_ts = 0.0
            self.created_at_ts = now_ts
            self.created_utc = utc_now_str(now_ts)
            ok, probe = self._verify_remote_tpu_v6e1()
            if ok:
                self.vm_state = "IDLE"
                self.idle_since_ts = now_ts
                LOGGER.info(
                    "Allocated live V6E1 session %s (device=%s, hbm=%s GB, tpu_verified=%s)",
                    self.session_name,
                    self.tpu_device_kind,
                    self.hbm_gb,
                    self.tpu_verified,
                )
            else:
                self.vm_state = "IDLE"
                self.idle_since_ts = now_ts
                self.last_probe_error = str(probe.get("error") or "post_alloc_tpu_probe_pending")
                LOGGER.warning("Allocated %s but initial remote probe reported: %s", self.session_name, probe)
            self._emit_tpu_grab_popup(now_ts, source="allocated")
            return True

        err_kind = classify_tpu_probe_error(raw_err, timed_out=timed_out)
        if err_kind == "account_cap":
            self.consec_412 += 1
        elif err_kind == "rate_limit":
            self.consec_429 += 1
        elif err_kind == "no_entitlement":
            self.consec_no_entitlement += 1
        elif err_kind in ("pool_shortage", "read_timeout"):
            self.consec_shortage += 1

        delay_s = compute_tpu_probe_backoff_s(
            err_kind,
            probe_interval_s=self.probe_interval_s,
            max_backoff_s=self.max_backoff_s,
            consec_412=self.consec_412,
            consec_429=self.consec_429,
            consec_no_entitlement=self.consec_no_entitlement,
        )
        self.next_probe_ts = now_ts + delay_s
        self.last_probe_outcome = err_kind
        brief = raw_err.splitlines()[-1][:200] if raw_err else f"rc={rc}"
        self.last_probe_error = brief
        LOGGER.info(
            "V6E1 probe outcome=%s (attempt=%d, detail=%s); next V6E1 probe in %.0fs at %s",
            err_kind,
            self.probe_attempts,
            brief,
            delay_s,
            utc_now_str(self.next_probe_ts),
        )
        return False

    def _ensure_remote_tpu_tools(self) -> None:
        if self.tools_uploaded:
            return
        self._assert_tpu_session_only(self.session_name)
        tools_tar = build_tpu_tools_bundle(self.dirs["stage_tpu"])
        remote_tar = "/tmp/tpu_tools_bundle.tar.gz"
        cpm.upload_file_chunked_safe(
            self.colab_bin,
            self.colab_config,
            self.session_name,
            tools_tar,
            remote_tar,
            chunk_bytes=self.chunk_bytes,
            scratch_dir=self.dirs["stage_tpu"],
            runner=self.runner,
            sleep_fn=self.sleep_fn,
        )
        unpack_py = (
            "import pathlib, tarfile\n"
            f"d = pathlib.Path({REMOTE_TPU_TOOLS_DIR!r})\n"
            "d.mkdir(parents=True, exist_ok=True)\n"
            f"with tarfile.open({remote_tar!r}, 'r:gz') as tf:\n"
            "    tf.extractall(d)\n"
            "print('TPU_TOOLS_READY')\n"
        )
        optc.run_colab_cmd_with_retry(
            optc.build_colab_exec_cmd(self.colab_bin, self.colab_config, self.session_name, timeout_s=30.0),
            input_text=unpack_py,
            max_retries=2,
            timeout_s=45.0,
            runner=self.runner,
            sleep_fn=self.sleep_fn,
        )
        self.tools_uploaded = True

    def _ensure_gdrive_rclone_if_enabled(self) -> None:
        if not self.gdrive_cfg["enabled"]:
            return
        self._assert_tpu_session_only(self.session_name)
        cpm.upload_rclone_to_slot_if_missing(
            self.colab_bin,
            self.colab_config,
            self.session_name,
            local_rclone_bin=self.rclone_bin,
            local_rclone_conf=self.rclone_conf,
            chunk_bytes=self.chunk_bytes,
            scratch_dir=self.dirs["stage_tpu"],
            runner=self.runner,
            sleep_fn=self.sleep_fn,
        )

    def _poll_detached_once(
        self,
        remote_dir: str,
        log_offset: int,
        job_log_path: Path | None = None,
        *,
        steps_jsonl_remote: str | None = None,
    ) -> tuple[str, int | None, int, dict[str, Any]]:
        """Non-blocking `colab exec` poll on `w15-tpu-v6e1`, also sampling `steps.jsonl` compile_s & sec/step."""
        steps_snip = ""
        if steps_jsonl_remote:
            steps_snip = (
                "import json\n"
                f"sp = pathlib.Path({steps_jsonl_remote!r})\n"
                "if sp.exists():\n"
                "    walls = []\n"
                "    last_j = None\n"
                "    for ln in sp.read_text(errors='replace').splitlines():\n"
                "        s = ln.strip()\n"
                "        if not s:\n"
                "            continue\n"
                "        try:\n"
                "            row = json.loads(s)\n"
                "            if row.get('wall_s') is not None:\n"
                "                walls.append(float(row['wall_s']))\n"
                "            if row.get('J') is not None:\n"
                "                last_j = float(row['J'])\n"
                "        except Exception:\n"
                "            pass\n"
                "    c_s = round(walls[0], 3) if walls else None\n"
                "    st = walls[1:] if len(walls) > 1 else []\n"
                "    s_s = round(sum(st)/len(st), 3) if st else None\n"
                "    print('__TPU_STEPS__=' + json.dumps({'steps_completed': len(walls), 'compile_s': c_s, 'sec_per_step': s_s, 'last_j_score': round(last_j, 4) if last_j is not None else None}))\n"
            )
        probe_py = (
            "import os, pathlib\n"
            f"w = pathlib.Path({remote_dir!r})\n"
            "ec = w / '.exit_code'\n"
            "if ec.exists():\n"
            "    print('__EXIT_CODE__=' + ec.read_text().strip())\n"
            "alive = 0\n"
            "pf = w / 'worker.pid'\n"
            "if pf.exists():\n"
            "    try:\n"
            "        os.kill(int(pf.read_text().strip()), 0)\n"
            "        alive = 1\n"
            "    except Exception:\n"
            "        alive = 0\n"
            "print(f'__ALIVE__={alive}')\n"
            f"{steps_snip}"
            "lf = w / 'worker.log'\n"
            "if lf.exists():\n"
            "    lines = lf.read_text(errors='replace').splitlines()\n"
            "    print(f'__LOG_LINES__={len(lines)}')\n"
            f"    for ln in lines[{int(log_offset)}:]:\n"
            "        print(ln)\n"
            "else:\n"
            "    print('__LOG_LINES__=0')\n"
        )
        try:
            proc = self._exec_py(probe_py, timeout_s=30.0)
        except Exception:
            self.consec_health_errors += 1
            return "transient_err", None, log_offset, {}

        stdout = getattr(proc, "stdout", "") or ""
        stderr = getattr(proc, "stderr", "") or ""
        combined = stdout + "\n" + stderr
        if getattr(proc, "returncode", 1) != 0:
            self.consec_health_errors += 1
            if cpm._is_terminal_session_error(combined):
                return "session_lost", None, log_offset, {}
            return "transient_err", None, log_offset, {}

        self.consec_health_errors = 0
        exit_code: int | None = None
        alive = True
        new_offset = int(log_offset)
        new_lines: list[str] = []
        step_metrics: dict[str, Any] = {}
        for raw_ln in stdout.splitlines():
            if raw_ln.startswith("__EXIT_CODE__="):
                val = raw_ln.split("=", 1)[1].strip()
                if val.lstrip("-").isdigit():
                    exit_code = int(val)
            elif raw_ln.startswith("__ALIVE__="):
                alive = raw_ln.split("=", 1)[1].strip() == "1"
            elif raw_ln.startswith("__TPU_STEPS__="):
                try:
                    step_metrics = json.loads(raw_ln.split("=", 1)[1])
                except Exception:
                    pass
            elif raw_ln.startswith("__LOG_LINES__="):
                val = raw_ln.split("=", 1)[1].strip()
                if val.isdigit():
                    new_offset = max(new_offset, int(val))
            else:
                new_lines.append(raw_ln)

        if new_lines and job_log_path is not None:
            job_log_path.parent.mkdir(parents=True, exist_ok=True)
            with job_log_path.open("a", encoding="utf-8") as fh:
                for ln in new_lines:
                    fh.write(ln + "\n")

        if exit_code is not None:
            self.dead_pid_polls = 0
            return "done", exit_code, new_offset, step_metrics
        if not alive:
            self.dead_pid_polls += 1
            if self.dead_pid_polls >= 2:
                return "dead_pid", None, new_offset, step_metrics
        else:
            self.dead_pid_polls = 0
        return "running", None, new_offset, step_metrics

    def _start_tpu_warmup(self, now_ts: float) -> None:
        self._assert_tpu_session_only(self.session_name)
        ok, probe = self._verify_remote_tpu_v6e1()
        if not ok:
            self.last_probe_error = str(probe.get("error") or "tpu_v6e1_verify_failed")
            LOGGER.warning("Refusing TPU warmup on %s: %s", self.session_name, probe)
            return
        if self.warm_af3_tpu and self.tpu_verified:
            self.vm_state = "IDLE"
            self.idle_since_ts = self.idle_since_ts or now_ts
            return

        self._ensure_remote_tpu_tools()
        self._ensure_gdrive_rclone_if_enabled()
        gdrive_remote = self.gdrive_cfg["remote"] if self.gdrive_cfg["enabled"] else None

        af3_on_gdrive = bool(
            gdrive_remote
            and af3w.rclone_remote_file_exists(
                gdrive_remote,
                af3w.AF3_BIN_CACHE_NAME,
                rclone_bin=self.rclone_bin,
                rclone_conf=self.rclone_conf,
            )
        )
        if not af3_on_gdrive:
            af3_local = af3h.ensure_local_af3_bin_cached(self.af3_bin_cache, self.work_af3_bin)
            cpm.upload_file_chunked_safe(
                self.colab_bin,
                self.colab_config,
                self.session_name,
                af3_local,
                f"{REMOTE_AF3_MODELS_DIR}/af3.bin",
                chunk_bytes=self.chunk_bytes,
                scratch_dir=self.dirs["stage_tpu"],
                runner=self.runner,
                sleep_fn=self.sleep_fn,
            )

        body = build_remote_tpu_warmup_body(gdrive_cache_remote=gdrive_remote)
        launch_py = optc.build_detached_launch_py(REMOTE_TPU_WARM_DIR, body)
        optc.run_colab_cmd_with_retry(
            optc.build_colab_exec_cmd(self.colab_bin, self.colab_config, self.session_name, timeout_s=30.0),
            input_text=launch_py,
            max_retries=3,
            timeout_s=60.0,
            runner=self.runner,
            sleep_fn=self.sleep_fn,
        )
        self.vm_state = "WARMING"
        self.warm_remote_dir = REMOTE_TPU_WARM_DIR
        self.warm_log_offset = 0
        self.idle_since_ts = None
        LOGGER.info("Started detached V6E1 AF3-TPU warmup on %s", self.session_name)

    def _poll_warming(self, now_ts: float) -> None:
        log_p = self.dirs["logs"] / f"{self.session_name}_warm.log"
        status, exit_code, new_off, _ = self._poll_detached_once(
            self.warm_remote_dir or REMOTE_TPU_WARM_DIR, self.warm_log_offset, log_p
        )
        self.warm_log_offset = new_off
        if status == "running":
            return
        if status == "transient_err":
            return
        if status in ("session_lost", "dead_pid") or (status == "done" and exit_code != 0):
            LOGGER.error("TPU warmup failed on %s (status=%s rc=%s)", self.session_name, status, exit_code)
            self.last_probe_error = f"warmup_{status}_rc_{exit_code}"
            self.warm_af3_tpu = False
            self.vm_state = "IDLE"
            self.idle_since_ts = now_ts
            return

        ok, probe = self._verify_remote_tpu_v6e1()
        if ok and self.tpu_verified:
            self.warm_af3_tpu = True
            self.vm_state = "IDLE"
            self.idle_since_ts = now_ts
            self.warm_remote_dir = None
            self.warm_log_offset = 0
            LOGGER.info(
                "TPU V6E1 warmup complete on %s (device=%s, hbm=%s GB)",
                self.session_name,
                self.tpu_device_kind,
                self.hbm_gb,
            )
        else:
            self.last_probe_error = f"post_warmup_tpu_verify_failed:{probe}"
            LOGGER.error("Post-warmup V6E1 TpuDevice verification failed: %s", probe)
            self.vm_state = "IDLE"
            self.idle_since_ts = now_ts

    def _dispatch_tpu_job(self, job: Mapping[str, Any], now_ts: float) -> bool:
        jid = str(job["job_id"])
        if (not self.warm_af3_tpu) or (not self.tpu_verified):
            self._start_tpu_warmup(now_ts)
            return False

        self._ensure_remote_tpu_tools()
        self._ensure_gdrive_rclone_if_enabled()

        claimed = claim_tpu_job(self.queue_dir, jid, session_name=self.session_name)
        if claimed is None:
            return False

        try:
            bundle = prepare_tpu_af3h_job_bundle(claimed, self.dirs["stage_tpu"])
            jroot = f"{REMOTE_TPU_JOBS_DIR}/{jid}"
            cpm.upload_file_chunked_safe(
                self.colab_bin,
                self.colab_config,
                self.session_name,
                bundle,
                f"{jroot}/job_bundle.tar.gz",
                chunk_bytes=self.chunk_bytes,
                scratch_dir=self.dirs["stage_tpu"],
                runner=self.runner,
                sleep_fn=self.sleep_fn,
            )
            gdrive_remote = self.gdrive_cfg["remote"] if self.gdrive_cfg["enabled"] else None
            body = build_remote_tpu_af3h_job_body(
                claimed,
                gdrive_cache_remote=gdrive_remote,
                download_chunk_bytes=self.download_chunk_bytes,
            )
            launch_py = optc.build_detached_launch_py(jroot, body)
            optc.run_colab_cmd_with_retry(
                optc.build_colab_exec_cmd(self.colab_bin, self.colab_config, self.session_name, timeout_s=30.0),
                input_text=launch_py,
                max_retries=3,
                timeout_s=60.0,
                runner=self.runner,
                sleep_fn=self.sleep_fn,
            )
        except Exception as exc:
            LOGGER.error("Failed dispatching TPU job %s to %s: %s", jid, self.session_name, exc)
            requeue_tpu_job(self.queue_dir, jid, reason=f"tpu_dispatch_error: {exc}")
            self.requeued_jobs += 1
            return False

        self.vm_state = "RUNNING"
        self.current_job_id = jid
        self.current_job_remote_dir = f"{REMOTE_TPU_JOBS_DIR}/{jid}"
        self.current_job_log_offset = 0
        self.current_job_started_ts = now_ts
        self.current_job_metrics = {}
        self.idle_since_ts = None
        self.dead_pid_polls = 0
        LOGGER.info(
            "Dispatched TPU AF3H job=%s (max_tokens=%s) -> %s (V6E1)",
            jid,
            claimed.get("max_tokens"),
            self.session_name,
        )
        return True

    def _finalize_tpu_job(self, now_ts: float, usage: Mapping[str, Any]) -> None:
        jid = self.current_job_id
        assert jid is not None and self.current_job_remote_dir is not None
        tpu_run_p = self.dirs["tpu_running"] / f"{jid}.json"
        job = json.loads(tpu_run_p.read_text(encoding="utf-8"))
        out_dir = Path(job["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        res_tar = out_dir / f"{jid}_results.tar.gz"

        try:
            dl_meta = cpm.download_file_chunked_safe(
                self.colab_bin,
                self.colab_config,
                self.session_name,
                self.current_job_remote_dir,
                res_tar,
                runner=self.runner,
                sleep_fn=self.sleep_fn,
            )
            if res_tar.exists() and res_tar.stat().st_size > 0:
                with tarfile.open(res_tar, "r:gz") as tf:
                    if sys.version_info >= (3, 12):
                        tf.extractall(out_dir, filter="data")
                    else:
                        tf.extractall(out_dir)

            metrics = summarize_steps_jsonl_metrics(
                out_dir / "af3h_run" / "steps.jsonl",
                out_dir / "tpu_benchmark_summary.json",
            )
            wall_s = round(max(0.0, now_ts - self.current_job_started_ts), 1) if self.current_job_started_ts else None
            cu_hr = usage.get("usage_rate_cu_hr")
            metrics["wall_s"] = wall_s
            metrics["cu_hr"] = cu_hr

            try:
                self._exec_py(
                    f"import shutil; shutil.rmtree({self.current_job_remote_dir!r}, ignore_errors=True); print('CLEAN_TPU_JOB_OK')",
                    timeout_s=30.0,
                )
            except Exception:
                pass

            complete_tpu_job(
                self.queue_dir,
                jid,
                result_summary={
                    "slot_name": self.session_name,
                    "session_name": self.session_name,
                    "tpu": TPU_ACCELERATOR,
                    "gpu_tier": TPU_ACCELERATOR,
                    "device_kind": self.tpu_device_kind,
                    "output_dir": str(out_dir),
                    "results_tar": str(res_tar),
                    "download": dl_meta,
                    "compile_s": metrics.get("compile_s"),
                    "sec_per_step": metrics.get("sec_per_step"),
                    "steps_completed": metrics.get("steps_completed"),
                    "hbm_peak_gb": metrics.get("hbm_peak_gb"),
                    "cu_hr": cu_hr,
                    "wall_s": wall_s,
                },
            )
            self.completed_jobs += 1
            self.last_completed_metrics = {"job_id": jid, **metrics}
            LOGGER.info(
                "TPU job %s completed on %s: steps=%s compile_s=%s sec/step=%s hbm_peak_gb=%s cu_hr=%s wall_s=%s",
                jid,
                self.session_name,
                metrics.get("steps_completed"),
                metrics.get("compile_s"),
                metrics.get("sec_per_step"),
                metrics.get("hbm_peak_gb"),
                cu_hr,
                wall_s,
            )
        except Exception as exc:
            LOGGER.error("TPU finalize/download failed for %s: %s", jid, exc)
            requeue_tpu_job(self.queue_dir, jid, reason=f"tpu_download_error: {exc}")
            self.requeued_jobs += 1
        finally:
            self.current_job_id = None
            self.current_job_remote_dir = None
            self.current_job_log_offset = 0
            self.current_job_started_ts = None
            self.current_job_metrics = {}
            self.vm_state = "IDLE"
            self.idle_since_ts = now_ts

    def _poll_running(self, now_ts: float, usage: Mapping[str, Any]) -> None:
        assert self.current_job_id and self.current_job_remote_dir
        jid = self.current_job_id
        log_p = self.dirs["logs"] / f"{jid}.tpu.log"
        steps_remote = f"{self.current_job_remote_dir}/out/af3h_run/steps.jsonl"
        status, exit_code, new_off, step_metrics = self._poll_detached_once(
            self.current_job_remote_dir,
            self.current_job_log_offset,
            log_p,
            steps_jsonl_remote=steps_remote,
        )
        self.current_job_log_offset = new_off
        if step_metrics:
            prev_steps = int(self.current_job_metrics.get("steps_completed") or 0)
            self.current_job_metrics = {**step_metrics, "cu_hr": usage.get("usage_rate_cu_hr")}
            new_steps = int(step_metrics.get("steps_completed") or 0)
            if new_steps > prev_steps:
                LOGGER.info(
                    "TPU job %s progress: steps=%d compile_s=%s sec/step=%s last_J=%s cu_hr=%s",
                    jid,
                    new_steps,
                    step_metrics.get("compile_s"),
                    step_metrics.get("sec_per_step"),
                    step_metrics.get("last_j_score"),
                    usage.get("usage_rate_cu_hr"),
                )

        if status == "running":
            return
        if status == "transient_err":
            return
        if status in ("session_lost", "dead_pid"):
            self._handle_lost_tpu_vm(reason=f"tpu_worker_{status}")
            return
        if status == "done":
            if exit_code != 0:
                try:
                    self._exec_py(
                        f"import shutil; shutil.rmtree({self.current_job_remote_dir!r}, ignore_errors=True); print('CLEAN_FAILED_TPU_JOB_OK')",
                        timeout_s=30.0,
                    )
                except Exception:
                    pass
                requeue_tpu_job(self.queue_dir, jid, reason=f"tpu_worker_exit_{exit_code}")
                self.requeued_jobs += 1
                LOGGER.warning("TPU job %s failed with exit=%s; returned to pending/", jid, exit_code)
                self.current_job_id = None
                self.current_job_remote_dir = None
                self.current_job_log_offset = 0
                self.current_job_started_ts = None
                self.current_job_metrics = {}
                self.vm_state = "IDLE"
                self.idle_since_ts = now_ts
                return
            self._finalize_tpu_job(now_ts, usage)

    def build_status_snapshot(
        self,
        now_ts: float | None = None,
        usage: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        ts = self.clock_fn() if now_ts is None else float(now_ts)
        u = dict(usage if usage is not None else (self.last_usage or {}))
        pend_all = cpm._read_jobs_in_dir(self.dirs["pending"])
        pend_eligible = list_eligible_tpu_pending_jobs(
            self.queue_dir, job_id_prefix=self.job_id_prefix, max_tokens_cap=self.max_tokens_cap
        )
        tpu_run_jobs = cpm._read_jobs_in_dir(self.dirs["tpu_running"])
        done_jobs = cpm._read_jobs_in_dir(self.dirs["done"])
        failed_jobs = cpm._read_jobs_in_dir(self.dirs["failed"])
        idle_s = (
            round(max(0.0, ts - self.idle_since_ts), 1)
            if (self.vm_state == "IDLE" and self.idle_since_ts is not None)
            else 0.0
        )
        return {
            "updated_utc": utc_now_str(ts),
            "daemon_pid": os.getpid(),
            "session_name": self.session_name,
            "tpu_accelerator": TPU_ACCELERATOR,
            "v5e1_forbidden": True,
            "keep_vms_on_exit": self.keep_vms_on_exit,
            "proactive_alloc": self.proactive_alloc,
            "notify_desktop_popup": self.notify_desktop_popup,
            "last_grab_alert": dict(self.last_grab_alert) if self.last_grab_alert else None,
            "isolated_from_gpu_slots": True,
            "tpu_running_dir": str(self.dirs["tpu_running"]),
            "state": "PROBING" if self.vm_state == "UNALLOCATED" else self.vm_state,
            "tpu_live": self.vm_state != "UNALLOCATED",
            "tpu_verified": self.tpu_verified,
            "tpu_device_kind": self.tpu_device_kind,
            "hbm_gb": self.hbm_gb,
            "warm_af3_tpu": self.warm_af3_tpu,
            "idle_seconds": idle_s,
            "idle_needs_work": bool(self.vm_state == "IDLE" and idle_s > self.idle_alert_s),
            "probe_interval_s": self.probe_interval_s,
            "probe_timeout_s": self.probe_timeout_s,
            "probe_attempts": self.probe_attempts,
            "last_probe_utc": self.last_probe_utc,
            "last_probe_outcome": self.last_probe_outcome,
            "last_probe_error": self.last_probe_error,
            "next_probe_utc": utc_now_str(self.next_probe_ts) if self.next_probe_ts > ts else None,
            "consec_412": self.consec_412,
            "consec_429": self.consec_429,
            "consec_shortage": self.consec_shortage,
            "current_job_id": self.current_job_id,
            "current_job_metrics": dict(self.current_job_metrics),
            "completed_jobs": self.completed_jobs,
            "requeued_jobs": self.requeued_jobs,
            "last_completed_metrics": dict(self.last_completed_metrics),
            "queue_counts": {
                "pending_total": len(pend_all),
                "pending_eligible_tpu": len(pend_eligible),
                "eligible_job_ids": [str(j["job_id"]) for j in pend_eligible],
                "tpu_running": len(tpu_run_jobs),
                "done": len(done_jobs),
                "failed": len(failed_jobs),
            },
            "colab_usage": {
                "balance_cu": u.get("balance_cu"),
                "usage_rate_cu_hr": u.get("usage_rate_cu_hr"),
                "active_assignments": u.get("active_assignments"),
                "fetched_utc": u.get("fetched_utc"),
                "stale": u.get("stale"),
            },
        }

    def write_status_snapshot(
        self,
        now_ts: float | None = None,
        usage: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        snap = self.build_status_snapshot(now_ts=now_ts, usage=usage)
        cpm._atomic_write_json(self.status_json, snap)
        return snap

    def step_once(self) -> dict[str, Any]:
        """Run one non-blocking tick: adopt/probe V6E1, poll warming/running, claim eligible `w15_15c2_*` jobs."""
        now_ts = self.clock_fn()
        live_sessions = self._query_sessions()
        self._reconcile_tpu_session(live_sessions, now_ts)

        session_present = bool(live_sessions and self.session_name in live_sessions)
        if self.vm_state == "UNALLOCATED" and not session_present:
            eligible_for_probe = self.proactive_alloc or bool(
                list_eligible_tpu_pending_jobs(
                    self.queue_dir, job_id_prefix=self.job_id_prefix, max_tokens_cap=self.max_tokens_cap
                )
            )
            if eligible_for_probe and now_ts >= self.next_probe_ts:
                self._probe_allocate_v6e1(now_ts)

        usage = self._query_usage()
        now_ts = self.clock_fn()

        if self.vm_state == "WARMING":
            self._poll_warming(now_ts)
        elif self.vm_state == "RUNNING":
            self._poll_running(now_ts, usage)

        if self.vm_state == "IDLE":
            eligible = list_eligible_tpu_pending_jobs(
                self.queue_dir, job_id_prefix=self.job_id_prefix, max_tokens_cap=self.max_tokens_cap
            )
            if eligible:
                self._dispatch_tpu_job(eligible[0], now_ts)

        self._save_persisted_state()
        return self.write_status_snapshot(now_ts=now_ts, usage=usage)

    def run_forever(self, *, max_ticks: int | None = None) -> dict[str, Any]:
        """Main loop (`--keep-vms-on-exit`: never stops `w15-tpu-v6e1` or any `w15-slot*` VM on exit)."""
        def _on_sig(signum: int, _frame: Any) -> None:
            LOGGER.info("Received signal %s; exiting cleanly (keep_vms_on_exit=%s)...", signum, self.keep_vms_on_exit)
            self.stop_requested = True

        prev_term = signal.signal(signal.SIGTERM, _on_sig)
        prev_int = signal.signal(signal.SIGINT, _on_sig)
        ticks = 0
        last_status: dict[str, Any] = {}
        try:
            while not self.stop_requested:
                last_status = self.step_once()
                ticks += 1
                if max_ticks is not None and ticks >= int(max_ticks):
                    break
                self.sleep_fn(self.poll_interval_s)
        finally:
            signal.signal(signal.SIGTERM, prev_term)
            signal.signal(signal.SIGINT, prev_int)
            self._save_persisted_state()
        return last_status


def _configure_logging(log_path: Path | None) -> None:
    fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%dT%H:%M:%SZ")
    fmt.converter = time.gmtime
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.INFO)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.addHandler(sh)

    if log_path is not None:
        lp = Path(log_path)
        lp.parent.mkdir(parents=True, exist_ok=True)
        lp.touch(exist_ok=True)
        try:
            out_stat = os.fstat(sys.stdout.fileno())
            err_stat = os.fstat(sys.stderr.fileno())
            file_stat = lp.stat()
            same_stream = (
                (out_stat.st_dev, out_stat.st_ino) == (file_stat.st_dev, file_stat.st_ino)
                or (err_stat.st_dev, err_stat.st_ino) == (file_stat.st_dev, file_stat.st_ino)
            )
        except Exception:
            same_stream = False
        if not same_stream:
            fh = logging.FileHandler(lp, encoding="utf-8")
            fh.setFormatter(fmt)
            root.addHandler(fh)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Dedicated Colab TPU v6e-1 (V6E1-Only) Allocator & AF3H Runner.")
    sub = ap.add_subparsers(dest="command", required=True)

    dp = sub.add_parser("daemon", help="Run non-blocking V6E1-only allocator and AF3H runner.")
    dp.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    dp.add_argument("--status-json", type=Path, default=DEFAULT_STATUS_JSON)
    dp.add_argument("--log-path", type=Path, default=DEFAULT_LOG_PATH)
    dp.add_argument("--colab-bin", type=Path, default=None)
    dp.add_argument("--colab-config", type=Path, default=None)
    dp.add_argument("--session-name", type=str, default=DEFAULT_SESSION_NAME)
    dp.add_argument("--job-id-prefix", type=str, default=DEFAULT_JOB_ID_PREFIX)
    dp.add_argument("--max-tokens-cap", type=int, default=DEFAULT_MAX_TOKENS_CAP)
    dp.add_argument("--probe-interval", type=float, default=DEFAULT_PROBE_INTERVAL_S)
    dp.add_argument("--max-backoff", type=float, default=DEFAULT_MAX_BACKOFF_S)
    dp.add_argument("--probe-timeout", type=float, default=DEFAULT_PROBE_TIMEOUT_S)
    dp.add_argument("--poll-interval", type=float, default=DEFAULT_POLL_INTERVAL_S)
    dp.add_argument("--idle-alert-sec", type=float, default=DEFAULT_IDLE_ALERT_S)
    dp.add_argument("--gdrive-cache-remote", type=str, default=None)
    dp.add_argument("--no-gdrive-cache", action="store_true")
    dp.add_argument("--rclone-bin", type=Path, default=None)
    dp.add_argument("--rclone-conf", type=Path, default=None)
    dp.add_argument("--af3-bin-cache", type=Path, default=None)
    dp.add_argument("--work-af3-bin", type=str, default=None)
    dp.add_argument("--chunk-mb", type=int, default=cpm.DEFAULT_CHUNK_MB)
    dp.add_argument("--download-chunk-mb", type=int, default=cpm.DEFAULT_DOWNLOAD_CHUNK_MB)
    dp.add_argument("--keep-vms-on-exit", action="store_true", default=True)
    pa_grp = dp.add_mutually_exclusive_group()
    pa_grp.add_argument(
        "--proactive-alloc",
        dest="proactive_alloc",
        action="store_true",
        default=True,
        help="Proactively probe & grab TPU v6e-1 even when pending/ has no matching jobs (default True).",
    )
    pa_grp.add_argument("--no-proactive-alloc", dest="proactive_alloc", action="store_false")
    np_grp = dp.add_mutually_exclusive_group()
    np_grp.add_argument(
        "--notify-desktop-popup",
        dest="notify_desktop_popup",
        action="store_true",
        default=False,
        help="Launch a non-blocking <CONTROL_HOST> desktop popup window when TPU v6e-1 is grabbed.",
    )
    np_grp.add_argument("--no-notify-desktop-popup", dest="notify_desktop_popup", action="store_false")
    dp.add_argument("--once", action="store_true", help="Run a single non-blocking tick and exit.")
    dp.add_argument("--max-ticks", type=int, default=None)

    sp = sub.add_parser("status", help="Show TPU v6e-1 runner status.")
    sp.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    sp.add_argument("--status-json", type=Path, default=DEFAULT_STATUS_JSON)
    sp.add_argument("--json", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.command == "status":
        if args.status_json.exists():
            data = json.loads(args.status_json.read_text(encoding="utf-8"))
        else:
            runner = ColabTpuV6E1Runner(queue_dir=args.queue_dir, status_json=args.status_json)
            data = runner.build_status_snapshot()
        print(json.dumps(data, indent=2))
        return 0

    _configure_logging(args.log_path)
    runner = ColabTpuV6E1Runner(
        queue_dir=args.queue_dir,
        status_json=args.status_json,
        log_path=args.log_path,
        colab_bin=args.colab_bin,
        colab_config=args.colab_config,
        session_name=args.session_name,
        job_id_prefix=args.job_id_prefix,
        max_tokens_cap=args.max_tokens_cap,
        probe_interval_s=args.probe_interval,
        max_backoff_s=args.max_backoff,
        probe_timeout_s=args.probe_timeout,
        poll_interval_s=args.poll_interval,
        idle_alert_s=args.idle_alert_sec,
        gdrive_cache_remote=args.gdrive_cache_remote,
        no_gdrive_cache=args.no_gdrive_cache,
        rclone_bin=args.rclone_bin,
        rclone_conf=args.rclone_conf,
        af3_bin_cache=args.af3_bin_cache,
        work_af3_bin=args.work_af3_bin,
        chunk_mb=args.chunk_mb,
        download_chunk_mb=args.download_chunk_mb,
        keep_vms_on_exit=args.keep_vms_on_exit,
        proactive_alloc=args.proactive_alloc,
        notify_desktop_popup=args.notify_desktop_popup,
    )
    if args.once:
        rep = runner.step_once()
        print(json.dumps(rep, indent=2))
        return 0
    rep = runner.run_forever(max_ticks=args.max_ticks)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
