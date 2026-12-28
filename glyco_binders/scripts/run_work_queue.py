#!/usr/bin/env python3
"""Polite Sequential Work-Server (`work` A100-80GB) Queue Runner.

Drains `work_queue/pending/` JSONs (moved from Colab `pool_queue/pending/`) in
strict descending `priority_score` order (`500 -> 450 -> 290 -> 280 -> ... -> 10`),
checking `nvidia-smi` before EVERY job and waiting politely whenever another user
is using the GPU (`gpu_util > 15%` or active foreign compute PID VRAM > 200 MiB;
NEVER kills or competes with other users' jobs!).
"""
from __future__ import annotations

import argparse
import getpass
import json
import logging
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

_THIS_FILE = Path(__file__).resolve()
SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else SCRIPTS_DIR

LOGGER = logging.getLogger("run_work_queue")

DEFAULT_LOCAL_REPO_ROOT = str(Path(__file__).resolve().parents[2])
DEFAULT_WORK_REPO_ROOT = "<DATA_ROOT>/protein-design"
DEFAULT_QUEUE_DIR = REPO_ROOT / "glyco_binders" / "runs" / "wave15_multivalent_s4lock" / "work_queue"
DEFAULT_STATUS_JSON = REPO_ROOT / "glyco_binders" / "logs" / "work_queue_status.json"

DEFAULT_AF3_PY = Path("/opt/soft/anaconda3/envs/af3/bin/python")
DEFAULT_AF3_DIR = Path("/opt/soft/alphafold3")
DEFAULT_AF3_MODEL_DIR = Path("/opt/soft/alphafold3/models")
DEFAULT_AF3_DB_DIR = Path("/opt/soft/alphafold3/public_databases")
DEFAULT_JAX_CACHE_DIR = Path("<DATA_ROOT>/tmp/jax_cache_af3")

DEFAULT_RFD4_BIN = Path("<DATA_ROOT>/miniforge3/envs/rfd4/bin/rfd4-generate")
DEFAULT_RFD4_DIR = Path("<DATA_ROOT>/pd/tools/rfd4_proteina")
DEFAULT_RFD4_DATA = Path("<DATA_ROOT>/pd/weights/rfd4_proteina/data_path")
DEFAULT_HF_HOME = Path("<DATA_ROOT>/hf_cache")
DEFAULT_TMPDIR = Path("<DATA_ROOT>/tmp")

DEFAULT_OPENMM_PY = Path("<DATA_ROOT>/miniforge3/envs/afhall/bin/python")
EARLY_STOP_EXIT_CODE = 42

DEFAULT_GPU_UTIL_THRESHOLD = 15.0
DEFAULT_FOREIGN_VRAM_MIB = 200.0
DEFAULT_WAIT_INTERVAL_S = 60.0
DEFAULT_POLL_INTERVAL_S = 30.0
DEFAULT_IGNORE_IDLE_RESIDENTS: tuple[str, ...] = ("codon_worker.py",)


def utc_now_str(ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(time.time() if ts is None else float(ts), tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def translate_repo_path(
    raw_path: str | Path,
    *,
    local_root: str = DEFAULT_LOCAL_REPO_ROOT,
    work_root: str = DEFAULT_WORK_REPO_ROOT,
) -> Path:
    """Translate a <CONTROL_HOST> repo path into a work-server repo path (preserving relative subpaths)."""
    s = str(raw_path).strip()
    l_root = local_root.rstrip("/")
    w_root = work_root.rstrip("/")
    if s == l_root:
        return Path(w_root)
    if s.startswith(l_root + "/"):
        return Path(w_root + s[len(l_root):])
    return Path(s)


def sort_pending_jobs(jobs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Sort pending jobs by descending `priority_score`, then `created_utc` FIFO, then `job_id`."""
    def _key(j: Mapping[str, Any]) -> tuple[int, str, str]:
        raw_p = j.get("priority_score")
        if raw_p is None:
            pmap = {"high": 300, "normal": 200, "backfill": 100}
            score = pmap.get(str(j.get("priority", "normal")).strip().lower(), 200)
        else:
            score = int(raw_p)
        return (-score, str(j.get("created_utc") or ""), str(j.get("job_id") or ""))

    return [dict(j) for j in sorted(jobs, key=_key)]


def queue_subdirs(queue_dir: Path) -> dict[str, Path]:
    q = Path(queue_dir)
    return {
        "root": q,
        "pending": q / "pending",
        "running": q / "running",
        "done": q / "done",
        "failed": q / "failed",
        "logs": q / "logs",
        "stage": q / "stage",
    }


def init_queue_dirs(queue_dir: Path) -> dict[str, Path]:
    dirs = queue_subdirs(queue_dir)
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def _read_jobs_in_dir(folder: Path) -> list[dict[str, Any]]:
    if not folder.exists():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(folder.glob("*.json")):
        if p.name.startswith("."):
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("job_id"):
                out.append(data)
        except Exception as exc:
            LOGGER.warning("Skipping unreadable queue JSON %s: %s", p, exc)
    return out


def list_queue_state(queue_dir: Path) -> dict[str, list[dict[str, Any]]]:
    dirs = queue_subdirs(queue_dir)
    return {
        "pending": sort_pending_jobs(_read_jobs_in_dir(dirs["pending"])),
        "running": _read_jobs_in_dir(dirs["running"]),
        "done": _read_jobs_in_dir(dirs["done"]),
        "failed": _read_jobs_in_dir(dirs["failed"]),
    }


def parse_nvidia_smi_gpu_csv(stdout: str) -> list[dict[str, float]]:
    gpus: list[dict[str, float]] = []
    for ln in (stdout or "").splitlines():
        s = ln.strip()
        if not s:
            continue
        parts = [p.strip() for p in s.split(",")]
        if len(parts) < 3:
            continue
        try:
            gpus.append(
                {
                    "gpu_util": float(parts[0]),
                    "mem_used_mib": float(parts[1]),
                    "mem_total_mib": float(parts[2]),
                }
            )
        except ValueError:
            continue
    return gpus


def parse_nvidia_smi_apps_csv(stdout: str) -> list[dict[str, Any]]:
    apps: list[dict[str, Any]] = []
    for ln in (stdout or "").splitlines():
        s = ln.strip()
        if not s:
            continue
        parts = [p.strip() for p in s.split(",")]
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
            pname = parts[1]
            mem_mib = float(re.sub(r"[^0-9.]", "", parts[2]) or "0")
            apps.append({"pid": pid, "process_name": pname, "used_mib": mem_mib})
        except ValueError:
            continue
    return apps


def parse_ps_output(stdout: str) -> dict[int, dict[str, Any]]:
    info: dict[int, dict[str, Any]] = {}
    for ln in (stdout or "").splitlines():
        s = ln.strip()
        if not s:
            continue
        parts = s.split(None, 3)
        if len(parts) < 4:
            continue
        try:
            pid = int(parts[0])
            user = parts[1]
            pcpu = float(parts[2])
            args = parts[3]
            info[pid] = {"pid": pid, "user": user, "pcpu": pcpu, "args": args}
        except ValueError:
            continue
    return info


def check_work_gpu_free(
    *,
    runner: Callable[..., Any] = subprocess.run,
    current_user: str | None = None,
    gpu_util_threshold: float = DEFAULT_GPU_UTIL_THRESHOLD,
    foreign_vram_mib: float = DEFAULT_FOREIGN_VRAM_MIB,
    ignore_idle_residents: Sequence[str] = DEFAULT_IGNORE_IDLE_RESIDENTS,
) -> tuple[bool, dict[str, Any]]:
    """Return `(is_free, report)` from `nvidia-smi`; waits politely whenever GPU is busy or another user holds VRAM."""
    me = current_user or os.environ.get("USER") or getpass.getuser()
    try:
        gpu_proc = runner(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            capture_output=True,
            timeout=15.0,
        )
        apps_proc = runner(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            capture_output=True,
            timeout=15.0,
        )
    except Exception as exc:
        return False, {"free": False, "reason": f"nvidia_smi_exception: {exc}", "gpus": [], "apps": []}

    if getattr(gpu_proc, "returncode", 1) != 0 or getattr(apps_proc, "returncode", 1) != 0:
        return False, {
            "free": False,
            "reason": "nvidia_smi_nonzero_exit",
            "gpus": [],
            "apps": [],
        }

    gpus = parse_nvidia_smi_gpu_csv(getattr(gpu_proc, "stdout", "") or "")
    if not gpus:
        return False, {"free": False, "reason": "nvidia_smi_no_gpus_parsed", "gpus": [], "apps": []}
    apps = parse_nvidia_smi_apps_csv(getattr(apps_proc, "stdout", "") or "")

    ps_map: dict[int, dict[str, Any]] = {}
    if apps:
        pids = ",".join(str(a["pid"]) for a in apps)
        try:
            ps_proc = runner(
                ["ps", "-p", pids, "-o", "pid=,user=,pcpu=,args="],
                text=True,
                capture_output=True,
                timeout=10.0,
            )
            if getattr(ps_proc, "returncode", 1) == 0:
                ps_map = parse_ps_output(getattr(ps_proc, "stdout", "") or "")
        except Exception:
            ps_map = {}

    max_util = max(g["gpu_util"] for g in gpus)
    blocking_apps: list[dict[str, Any]] = []
    ignored_idle: list[dict[str, Any]] = []

    for app in apps:
        pid = int(app["pid"])
        used_mib = float(app["used_mib"])
        pinfo = ps_map.get(pid, {})
        user = str(pinfo.get("user") or "unknown")
        pcpu = float(pinfo.get("pcpu") or 0.0)
        cmd = str(pinfo.get("args") or app["process_name"])
        rec = {**app, "user": user, "pcpu": pcpu, "cmd": cmd}
        if used_mib <= foreign_vram_mib:
            continue
        is_known_resident = any(pat and pat in cmd for pat in ignore_idle_residents)
        if user != me and is_known_resident and max_util <= gpu_util_threshold and pcpu < 5.0:
            ignored_idle.append(rec)
            continue
        blocking_apps.append(rec)

    if max_util > gpu_util_threshold:
        return False, {
            "free": False,
            "reason": f"gpu_util={max_util:.1f}% > {gpu_util_threshold:.1f}%",
            "max_gpu_util": max_util,
            "gpus": gpus,
            "blocking_apps": blocking_apps,
            "ignored_idle_residents": ignored_idle,
        }
    if blocking_apps:
        desc = ", ".join(f"{a['user']}:{a['pid']}({a['used_mib']:.0f}MiB)" for a in blocking_apps)
        return False, {
            "free": False,
            "reason": f"foreign_gpu_vram: {desc}",
            "max_gpu_util": max_util,
            "gpus": gpus,
            "blocking_apps": blocking_apps,
            "ignored_idle_residents": ignored_idle,
        }
    return True, {
        "free": True,
        "reason": "gpu_idle",
        "max_gpu_util": max_util,
        "gpus": gpus,
        "blocking_apps": [],
        "ignored_idle_residents": ignored_idle,
    }


def _rewrite_rfd4_inputs_for_work(
    *,
    job: Mapping[str, Any],
    input_dir: Path,
    stage_inputs_dir: Path,
) -> list[str]:
    """Copy `input_dir` into `stage_inputs_dir`, rewrite `/content/rfd4/inputs` in YAMLs and Hydra overrides."""
    if stage_inputs_dir.exists():
        shutil.rmtree(stage_inputs_dir)
    stage_inputs_dir.mkdir(parents=True, exist_ok=True)
    for src in sorted(input_dir.iterdir()):
        if not src.is_file():
            continue
        dst = stage_inputs_dir / src.name
        if src.suffix.lower() in (".yaml", ".yml", ".json"):
            txt = src.read_text(encoding="utf-8")
            txt = txt.replace("/content/rfd4/inputs", str(stage_inputs_dir))
            dst.write_text(txt, encoding="utf-8")
        else:
            shutil.copy2(src, dst)

    raw_overrides = list((job.get("rfd4_params") or {}).get("overrides") or [])
    return [str(o).replace("/content/rfd4/inputs", str(stage_inputs_dir)) for o in raw_overrides]


def build_af3_work_env(
    *,
    af3_py: Path = DEFAULT_AF3_PY,
    tmpdir: Path = DEFAULT_TMPDIR,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build AF3 runtime env prepending `af3/bin` to `PATH` (for CUDA 12.6 `ptxas`) and setting `XLA_FLAGS`."""
    env = dict(os.environ if base_env is None else base_env)
    af3_bin = str(Path(af3_py).parent)
    af3_env_root = str(Path(af3_py).parent.parent)
    cur_path = env.get("PATH", "")
    path_parts = [p for p in cur_path.split(os.pathsep) if p and p != af3_bin]
    env["PATH"] = os.pathsep.join([af3_bin, *path_parts])

    existing_xla = env.get("XLA_FLAGS", "").strip()
    required_flags = [
        "--xla_gpu_enable_triton_gemm=false",
        f"--xla_gpu_cuda_data_dir={af3_env_root}",
    ]
    tokens = existing_xla.split() if existing_xla else []
    for flag in required_flags:
        key = flag.split("=", 1)[0]
        if not any(t == flag or t.startswith(f"{key}=") for t in tokens):
            tokens.append(flag)
    env["XLA_FLAGS"] = " ".join(tokens)
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env["TMPDIR"] = str(tmpdir)
    return env


def build_af3_work_cmd(
    job: Mapping[str, Any],
    *,
    local_root: str = DEFAULT_LOCAL_REPO_ROOT,
    work_root: str = DEFAULT_WORK_REPO_ROOT,
    af3_py: Path = DEFAULT_AF3_PY,
    af3_dir: Path = DEFAULT_AF3_DIR,
    af3_model_dir: Path = DEFAULT_AF3_MODEL_DIR,
    af3_db_dir: Path = DEFAULT_AF3_DB_DIR,
    jax_cache_dir: Path = DEFAULT_JAX_CACHE_DIR,
) -> tuple[list[str], Path, Path]:
    in_dir = translate_repo_path(job["input_dir"], local_root=local_root, work_root=work_root)
    out_dir = translate_repo_path(job["output_dir"], local_root=local_root, work_root=work_root)
    val_out = out_dir / "val_af3"
    buckets_raw = job.get("buckets") or [768, 1024]
    buckets = ",".join(str(int(b)) for b in buckets_raw)
    cmd = [
        str(af3_py),
        str(af3_dir / "run_alphafold.py"),
        f"--input_dir={in_dir}",
        f"--output_dir={val_out}",
        f"--model_dir={af3_model_dir}",
        f"--db_dir={af3_db_dir}",
        f"--jax_compilation_cache_dir={jax_cache_dir}",
        "--run_data_pipeline=false",
        "--resolve_msa_overlaps=false",
        "--force_output_dir=true",
        "--num_recycles=3",
        "--num_diffusion_samples=1",
        f"--buckets={buckets}",
    ]
    return cmd, out_dir, val_out


def build_rfd4_work_cmd(
    job: Mapping[str, Any],
    *,
    stage_dir: Path,
    batch_size: int | None = None,
    local_root: str = DEFAULT_LOCAL_REPO_ROOT,
    work_root: str = DEFAULT_WORK_REPO_ROOT,
    rfd4_bin: Path = DEFAULT_RFD4_BIN,
) -> tuple[list[str], Path]:
    jid = str(job["job_id"])
    in_dir = translate_repo_path(job["input_dir"], local_root=local_root, work_root=work_root)
    out_dir = translate_repo_path(job["output_dir"], local_root=local_root, work_root=work_root)
    stage_inputs = stage_dir / jid / "rfd4_inputs"
    overrides = _rewrite_rfd4_inputs_for_work(job=job, input_dir=in_dir, stage_inputs_dir=stage_inputs)

    rfd4_params = dict(job.get("rfd4_params") or {})
    cmd: list[str] = [str(rfd4_bin)]
    if rfd4_params.get("config_name"):
        cmd.extend(["--config-name", str(rfd4_params["config_name"])])

    has_key = lambda k: any(o.startswith(f"{k}=") or o.startswith(f"+{k}=") or o.startswith(f"++{k}=") for o in overrides)
    if not has_key("out_dir"):
        cmd.append(f"out_dir={out_dir}")
    eff_bs = batch_size if batch_size is not None else (rfd4_params.get("batch_size") or 4)
    if not has_key("batch_size"):
        cmd.append(f"batch_size={int(eff_bs)}")
    if rfd4_params.get("num_replicates") is not None and not has_key("num_replicates"):
        cmd.append(f"num_replicates={int(rfd4_params['num_replicates'])}")
    if rfd4_params.get("seed") is not None and not has_key("seed"):
        cmd.append(f"seed={int(rfd4_params['seed'])}")
    if not has_key("num_workers"):
        cmd.append("num_workers=2")
    cmd.extend(overrides)
    if any("rfd3" in tok.lower() for tok in cmd):
        raise RuntimeError(f"Permanent RFD3 ban triggered in work RFD4 command: {cmd}")
    return cmd, out_dir


def stage_md_work_job(
    job: Mapping[str, Any],
    *,
    stage_dir: Path,
    local_root: str = DEFAULT_LOCAL_REPO_ROOT,
    work_root: str = DEFAULT_WORK_REPO_ROOT,
) -> tuple[Path, Path, Path]:
    """Prepare isolated `work_dir/inputs` + `md_job_config.json` with `platform='auto'` for `colab_md_worker`."""
    jid = str(job["job_id"])
    md_work = stage_dir / jid / "md_work"
    in_dir = md_work / "inputs"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir = translate_repo_path(job["output_dir"], local_root=local_root, work_root=work_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    in_struct = translate_repo_path(job["input_struct"], local_root=local_root, work_root=work_root)
    dst_struct = in_dir / in_struct.name
    shutil.copy2(in_struct, dst_struct)

    af3_json_name: str | None = None
    if job.get("af3_json"):
        af3_p = translate_repo_path(job["af3_json"], local_root=local_root, work_root=work_root)
        shutil.copy2(af3_p, in_dir / af3_p.name)
        af3_json_name = af3_p.name

    full_bare_name: str | None = None
    if job.get("full_bare_cif"):
        fb_p = translate_repo_path(job["full_bare_cif"], local_root=local_root, work_root=work_root)
        if fb_p.exists():
            shutil.copy2(fb_p, in_dir / fb_p.name)
            full_bare_name = fb_p.name

    mdp = dict(job.get("md_params") or {})
    bare_protein = bool(mdp.get("bare_protein", False))
    cfg = {
        "job_id": jid,
        "md_mode": str(mdp.get("md_mode", "wave15_complex")),
        "input_struct_name": in_struct.name,
        "af3_json_name": af3_json_name,
        "full_bare_name": full_bare_name,
        "duration_ns": float(mdp.get("duration_ns", 50.0)),
        "checkpoint_every_ns": float(mdp.get("checkpoint_every_ns", 2.5)),
        "velocity_seed": int(mdp.get("velocity_seed", 101)),
        "binder_chains": [c.strip() for c in str(mdp.get("binder_chains", "B")).split(",") if c.strip()],
        "target_chain": str(mdp.get("target_chain", "A")),
        "stage_prefix": str(mdp.get("stage_prefix", "wave15_complex")),
        "shard_id": str(mdp.get("shard_id", jid)),
        "smoke_ps": mdp.get("smoke_ps"),
        "resume_checkpoint": bool(mdp.get("resume_checkpoint", True)),
        "early_stop": bool(mdp.get("early_stop", True)),
        "early_stop_check_ns": float(mdp.get("early_stop_check_ns", 5.0)),
        "seed_alpha16_rotamer": str(mdp.get("seed_alpha16_rotamer", "native")),
        "pca_padding_nm": float(mdp.get("pca_padding_nm", 1.0)),
        "bare_protein": bare_protein,
        "protein_only_dcd": bool(mdp.get("protein_only_dcd", bare_protein)),
        "platform": "auto",
    }
    cfg_path = in_dir / "md_job_config.json"
    _atomic_write_json(cfg_path, cfg)
    return cfg_path, md_work, out_dir


def execute_work_job(
    job: Mapping[str, Any],
    *,
    stage_dir: Path,
    log_path: Path,
    local_root: str = DEFAULT_LOCAL_REPO_ROOT,
    work_root: str = DEFAULT_WORK_REPO_ROOT,
    runner: Callable[..., Any] = subprocess.run,
) -> tuple[int, dict[str, Any]]:
    """Run one queued job (`af3_validate`, `rfd4`, or `md`) sequentially on `work`."""
    jid = str(job["job_id"])
    jtype = str(job.get("job_type", "")).strip().lower()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if jtype == "af3_validate":
        cmd, out_dir, val_out = build_af3_work_cmd(job, local_root=local_root, work_root=work_root)
        val_out.mkdir(parents=True, exist_ok=True)
        env = build_af3_work_env(af3_py=DEFAULT_AF3_PY, tmpdir=DEFAULT_TMPDIR)
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(f"[{utc_now_str()}] CMD: {' '.join(shlex.quote(c) for c in cmd)}\n")
            lf.flush()
            proc = runner(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True, env=env)
        rc = int(getattr(proc, "returncode", 1))
        return rc, {"elapsed_s": round(time.time() - t0, 2), "output_dir": str(out_dir), "val_out": str(val_out)}

    if jtype == "rfd4":
        bs = int((job.get("rfd4_params") or {}).get("batch_size") or 4)
        env = {
            **os.environ,
            "HF_HOME": str(DEFAULT_HF_HOME),
            "HF_ENDPOINT": "https://hf-mirror.com",
            "DATA_PATH": str(DEFAULT_RFD4_DATA),
            "TMPDIR": str(DEFAULT_TMPDIR),
        }
        while True:
            cmd, out_dir = build_rfd4_work_cmd(
                job, stage_dir=stage_dir, batch_size=bs, local_root=local_root, work_root=work_root
            )
            out_dir.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(f"[{utc_now_str()}] CMD(bs={bs}): {' '.join(shlex.quote(c) for c in cmd)}\n")
                lf.flush()
                proc = runner(cmd, cwd=str(DEFAULT_RFD4_DIR), stdout=lf, stderr=subprocess.STDOUT, text=True, env=env)
            rc = int(getattr(proc, "returncode", 1))
            if rc == 0:
                return 0, {"elapsed_s": round(time.time() - t0, 2), "output_dir": str(out_dir), "batch_size": bs}
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:].lower()
            if ("out of memory" in tail or "cuda error: out of memory" in tail) and bs > 1:
                bs = max(1, bs // 2)
                continue
            return rc, {"elapsed_s": round(time.time() - t0, 2), "output_dir": str(out_dir), "batch_size": bs}

    if jtype == "md":
        cfg_path, md_work, out_dir = stage_md_work_job(
            job, stage_dir=stage_dir, local_root=local_root, work_root=work_root
        )
        work_scripts = Path(work_root) / "glyco_binders" / "scripts"
        work_hall = Path(work_root) / "scripts" / "hallucination"
        py_snippet = (
            "import json, pathlib, sys; "
            f"sys.path.insert(0, {str(work_scripts)!r}); "
            f"sys.path.insert(0, {str(work_hall)!r}); "
            "import colab_md_worker as mdw; "
            f"cfg = json.loads(pathlib.Path({str(cfg_path)!r}).read_text(encoding='utf-8')); "
            f"res = mdw.run_wave15_complex_openmm_md(job_cfg=cfg, work_dir=pathlib.Path({str(md_work)!r}), "
            f"out_dir=pathlib.Path({str(out_dir)!r}), gdrive_cache_remote=None); "
            "sys.exit(mdw.EARLY_STOP_EXIT_CODE if res.get('early_stopped') else 0)"
        )
        cmd = [str(DEFAULT_OPENMM_PY), "-u", "-c", py_snippet]
        env = {**os.environ, "PYTHONPATH": f"{work_scripts}:{work_hall}", "TMPDIR": str(DEFAULT_TMPDIR)}
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(f"[{utc_now_str()}] CMD(md): {jid} -> {out_dir}\n")
            lf.flush()
            proc = runner(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True, env=env)
        rc = int(getattr(proc, "returncode", 1))
        return rc, {
            "elapsed_s": round(time.time() - t0, 2),
            "output_dir": str(out_dir),
            "early_stopped": (rc == EARLY_STOP_EXIT_CODE),
        }

    raise ValueError(f"Unsupported work queue job_type {jtype!r} for job {jid}")


class WorkQueueRunner:
    """Sequential polite GPU queue runner on `work`."""

    def __init__(
        self,
        *,
        queue_dir: Path = DEFAULT_QUEUE_DIR,
        status_json: Path = DEFAULT_STATUS_JSON,
        local_repo_root: str = DEFAULT_LOCAL_REPO_ROOT,
        work_repo_root: str = DEFAULT_WORK_REPO_ROOT,
        wait_interval_s: float = DEFAULT_WAIT_INTERVAL_S,
        poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
        gpu_util_threshold: float = DEFAULT_GPU_UTIL_THRESHOLD,
        foreign_vram_mib: float = DEFAULT_FOREIGN_VRAM_MIB,
        ignore_idle_residents: Sequence[str] = DEFAULT_IGNORE_IDLE_RESIDENTS,
        runner: Callable[..., Any] = subprocess.run,
        clock_fn: Callable[[], float] = time.time,
        sleep_fn: Callable[[float], None] = time.sleep,
        dry_run: bool = False,
        requeue_running_on_start: bool = True,
    ) -> None:
        self.queue_dir = Path(queue_dir)
        self.dirs = init_queue_dirs(self.queue_dir)
        self.status_json = Path(status_json)
        self.local_repo_root = local_repo_root
        self.work_repo_root = work_repo_root
        self.wait_interval_s = max(1.0, float(wait_interval_s))
        self.poll_interval_s = max(1.0, float(poll_interval_s))
        self.gpu_util_threshold = float(gpu_util_threshold)
        self.foreign_vram_mib = float(foreign_vram_mib)
        self.ignore_idle_residents = tuple(ignore_idle_residents)
        self.runner = runner
        self.clock_fn = clock_fn
        self.sleep_fn = sleep_fn
        self.dry_run = bool(dry_run)
        self.stop_requested = False
        self.last_completed: dict[str, Any] | None = None
        if requeue_running_on_start and not self.dry_run:
            self._requeue_orphaned_running()

    def _requeue_orphaned_running(self) -> int:
        moved = 0
        for rpath in sorted(self.dirs["running"].glob("*.json")):
            if rpath.name.startswith("."):
                continue
            dst = self.dirs["pending"] / rpath.name
            os.replace(rpath, dst)
            moved += 1
            LOGGER.warning("Requeued interrupted work_queue running job %s -> pending/", rpath.name)
        return moved

    def write_status(
        self,
        *,
        state: str,
        gpu_status: Mapping[str, Any] | None = None,
        current_job: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        qs = list_queue_state(self.queue_dir)
        payload = {
            "updated_utc": utc_now_str(self.clock_fn()),
            "pid": os.getpid(),
            "queue_dir": str(self.queue_dir),
            "state": state,
            "gpu_status": dict(gpu_status or {}),
            "current_job": (
                {
                    "job_id": current_job.get("job_id"),
                    "job_type": current_job.get("job_type"),
                    "priority_score": current_job.get("priority_score"),
                }
                if current_job
                else None
            ),
            "queue_counts": {
                "pending": len(qs["pending"]),
                "running": len(qs["running"]),
                "done": len(qs["done"]),
                "failed": len(qs["failed"]),
            },
            "next_pending_job_id": qs["pending"][0]["job_id"] if qs["pending"] else None,
            "last_completed": self.last_completed,
        }
        _atomic_write_json(self.status_json, payload)
        return payload

    def step_once(self) -> dict[str, Any]:
        qs = list_queue_state(self.queue_dir)
        if not qs["pending"]:
            return self.write_status(state="IDLE")

        next_job = qs["pending"][0]
        is_free, gpu_rep = check_work_gpu_free(
            runner=self.runner,
            gpu_util_threshold=self.gpu_util_threshold,
            foreign_vram_mib=self.foreign_vram_mib,
            ignore_idle_residents=self.ignore_idle_residents,
        )
        if not is_free:
            LOGGER.info(
                "Polite GPU wait before %s (prio=%s): %s",
                next_job.get("job_id"),
                next_job.get("priority_score"),
                gpu_rep.get("reason"),
            )
            return self.write_status(state="WAITING_FOR_GPU", gpu_status=gpu_rep, current_job=next_job)

        if self.dry_run:
            return self.write_status(state="DRY_RUN_READY", gpu_status=gpu_rep, current_job=next_job)

        jid = str(next_job["job_id"])
        pend_p = self.dirs["pending"] / f"{jid}.json"
        run_p = self.dirs["running"] / f"{jid}.json"
        if not pend_p.exists():
            return self.write_status(state="IDLE", gpu_status=gpu_rep)
        os.replace(pend_p, run_p)

        job_data = json.loads(run_p.read_text(encoding="utf-8"))
        job_data["status"] = "running"
        job_data["work_started_utc"] = utc_now_str(self.clock_fn())
        _atomic_write_json(run_p, job_data)
        self.write_status(state="RUNNING", gpu_status=gpu_rep, current_job=job_data)

        log_p = self.dirs["logs"] / f"{jid}.log"
        LOGGER.info(
            "Starting work job=%s type=%s prio=%s",
            jid,
            job_data.get("job_type"),
            job_data.get("priority_score"),
        )
        try:
            rc, meta = execute_work_job(
                job_data,
                stage_dir=self.dirs["stage"],
                log_path=log_p,
                local_root=self.local_repo_root,
                work_root=self.work_repo_root,
                runner=self.runner,
            )
        except Exception as exc:
            LOGGER.exception("Work job %s raised exception: %s", jid, exc)
            rc, meta = 1, {"error": str(exc)}

        ok = rc in (0, EARLY_STOP_EXIT_CODE)
        job_data["work_finished_utc"] = utc_now_str(self.clock_fn())
        job_data["work_exit_code"] = rc
        job_data["work_result"] = meta
        job_data["status"] = (
            "done_early_stop" if rc == EARLY_STOP_EXIT_CODE else ("done" if ok else "failed")
        )
        dst_dir = self.dirs["done"] if ok else self.dirs["failed"]
        dst_p = dst_dir / f"{jid}.json"
        _atomic_write_json(run_p, job_data)
        os.replace(run_p, dst_p)

        self.last_completed = {
            "job_id": jid,
            "job_type": job_data.get("job_type"),
            "status": job_data["status"],
            "exit_code": rc,
            "finished_utc": job_data["work_finished_utc"],
        }
        LOGGER.info("Finished work job=%s status=%s rc=%s", jid, job_data["status"], rc)
        return self.write_status(state="IDLE" if not list_queue_state(self.queue_dir)["pending"] else "BETWEEN_JOBS")

    def run_forever(self, *, max_jobs: int | None = None, once: bool = False) -> dict[str, Any]:
        prev_term = signal.getsignal(signal.SIGTERM)
        prev_int = signal.getsignal(signal.SIGINT)

        def _on_sig(_signum: int, _frame: Any) -> None:
            self.stop_requested = True

        signal.signal(signal.SIGTERM, _on_sig)
        signal.signal(signal.SIGINT, _on_sig)
        jobs_ran = 0
        last_st: dict[str, Any] = {}
        try:
            while not self.stop_requested:
                last_st = self.step_once()
                if last_st.get("last_completed") and last_st.get("state") in ("IDLE", "BETWEEN_JOBS"):
                    jobs_ran += 1
                if once or (max_jobs is not None and jobs_ran >= max_jobs):
                    break
                if self.stop_requested:
                    break
                sleep_s = self.wait_interval_s if last_st.get("state") == "WAITING_FOR_GPU" else self.poll_interval_s
                if last_st.get("state") == "BETWEEN_JOBS":
                    continue
                self.sleep_fn(sleep_s)
        finally:
            signal.signal(signal.SIGTERM, prev_term)
            signal.signal(signal.SIGINT, prev_int)
        return last_st


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Polite sequential work-server queue runner.")
    ap.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    ap.add_argument("--status-json", type=Path, default=DEFAULT_STATUS_JSON)
    ap.add_argument("--local-repo-root", type=str, default=DEFAULT_LOCAL_REPO_ROOT)
    ap.add_argument("--work-repo-root", type=str, default=DEFAULT_WORK_REPO_ROOT)
    ap.add_argument("--wait-interval-s", type=float, default=DEFAULT_WAIT_INTERVAL_S)
    ap.add_argument("--poll-interval-s", type=float, default=DEFAULT_POLL_INTERVAL_S)
    ap.add_argument("--gpu-util-threshold", type=float, default=DEFAULT_GPU_UTIL_THRESHOLD)
    ap.add_argument("--foreign-vram-mib", type=float, default=DEFAULT_FOREIGN_VRAM_MIB)
    ap.add_argument(
        "--ignore-idle-resident",
        action="append",
        default=None,
        help="Process substring ignored ONLY when idle (gpu_util <= threshold and CPU < 5%).",
    )
    ap.add_argument("--max-jobs", type=int, default=None)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-requeue-running", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )
    logging.Formatter.converter = time.gmtime
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    ignore_res = tuple(args.ignore_idle_resident) if args.ignore_idle_resident else DEFAULT_IGNORE_IDLE_RESIDENTS
    runner = WorkQueueRunner(
        queue_dir=args.queue_dir,
        status_json=args.status_json,
        local_repo_root=args.local_repo_root,
        work_repo_root=args.work_repo_root,
        wait_interval_s=args.wait_interval_s,
        poll_interval_s=args.poll_interval_s,
        gpu_util_threshold=args.gpu_util_threshold,
        foreign_vram_mib=args.foreign_vram_mib,
        ignore_idle_residents=ignore_res,
        dry_run=args.dry_run,
        requeue_running_on_start=not args.no_requeue_running,
    )
    rep = runner.run_forever(max_jobs=args.max_jobs, once=args.once)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
