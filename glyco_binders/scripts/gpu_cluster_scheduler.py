#!/usr/bin/env python3
"""Unified Smart GPU Cluster Scheduler (`work:0` A100-80GB + `cloud:0..3` 4× RTX 4090).

Runs deterministically (zero LLM calls) on `<CONTROL_HOST>` as a user systemd service,
polling `work` and `cloud` every 60s via SSH:
  - Auto-probes host tool capabilities (`md`, `af3_validate`, `rfd4`)
  - Detects active foreign GPU users politely (`nvidia-smi` + `ps`, ignoring idle
    residents such as `codon_worker.py` with `pcpu < 5%`)
  - Handles NVML driver/library mismatch (`nvml_error=True`) safely: NEVER marks
    a failed `nvidia-smi` host as idle and NEVER dispatches or migrates onto it
  - Routes jobs hardware-aware (`md` -> 4090 first, `work:0` spillover only when
    all 4090s are busy/unavailable; `af3_validate <= 1200` tokens -> 4090 once
    AF3-ready else `work:0`; `af3_validate > 1200` & `rfd4` -> `work:0` A100)
  - Migrates checkpointed `md` jobs off a contested GPU (`work:0` sharing with
    `qianxi` etc.) via SIGTERM (<=15s) -> `rsync` -> OpenMM checkpoint resume
    whenever a compatible idle GPU becomes available
  - Adopts live pre-existing MD jobs cleanly without restarting them
  - Emits `cluster_status.json` every cycle and `cluster_events.jsonl` events
    (`JOB_STARTED`, `JOB_DONE`, `JOB_MIGRATED`, `JOB_FAILED`, `QUEUE_DRAINED`,
    `HOST_NVML_MISMATCH`)
"""
from __future__ import annotations

import argparse
import dataclasses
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
from typing import Any, Callable, Collection, Mapping, Sequence

_THIS_FILE = Path(__file__).resolve()
SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else SCRIPTS_DIR
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_work_queue as wq  # noqa: E402

LOGGER = logging.getLogger("gpu_cluster_scheduler")

DEFAULT_LOCAL_REPO_ROOT = str(Path(__file__).resolve().parents[2])
DEFAULT_REMOTE_REPO_ROOT = "<DATA_ROOT>/protein-design"
DEFAULT_QUEUE_DIR = REPO_ROOT / "glyco_binders" / "runs" / "wave15_multivalent_s4lock" / "cluster_queue"
DEFAULT_STATUS_JSON = REPO_ROOT / "glyco_binders" / "logs" / "cluster_status.json"
DEFAULT_EVENTS_JSONL = REPO_ROOT / "glyco_binders" / "logs" / "cluster_events.jsonl"

DEFAULT_POLL_INTERVAL_S = 60.0
DEFAULT_CAPABILITY_REFRESH_S = 300.0
DEFAULT_GPU_UTIL_THRESHOLD = 15.0
DEFAULT_FOREIGN_VRAM_MIB = 200.0
DEFAULT_MIGRATION_EXIT_TIMEOUT_S = 15.0
DEFAULT_TOKEN_LIMIT_4090 = 1200
DEFAULT_IGNORE_IDLE_RESIDENTS: tuple[str, ...] = ("codon_worker.py",)
DEFAULT_RESERVED_GPUS_FILENAME = "reserved_gpus.json"
DEFAULT_SHARED_QUEUE_REMOTE_PATH = "/data/shared_gpu_queue/dongli_queue.json"
DEFAULT_SHARED_QUEUE_PUBLISH_INTERVAL_S = 55.0
DEFAULT_SHARED_QUEUE_USER = "<USER>"
DEFAULT_SHARED_QUEUE_PROJECT = "factorC-binder"
EARLY_STOP_EXIT_CODE = 42


@dataclasses.dataclass(frozen=True)
class GpuSlotSpec:
    slot_id: str
    host: str
    gpu_idx: int
    model: str
    vram_gb: int
    tier: str  # "4090" | "A100"


@dataclasses.dataclass(frozen=True)
class HostSpec:
    name: str
    ssh_target: str
    user: str
    repo_root: str
    gpus: tuple[GpuSlotSpec, ...]
    af3_py: str
    af3_dir: str
    af3_model_dir: str
    af3_db_dir: str
    jax_cache_dir: str
    rfd4_bin: str
    rfd4_dir: str
    rfd4_data: str
    openmm_py: str
    hf_home: str
    tmpdir: str


DEFAULT_HOSTS: dict[str, HostSpec] = {
    "cloud": HostSpec(
        name="cloud",
        ssh_target="cloud",
        user="<USER>",
        repo_root="<DATA_ROOT>/protein-design",
        gpus=tuple(
            GpuSlotSpec(
                slot_id=f"cloud:{i}",
                host="cloud",
                gpu_idx=i,
                model="RTX 4090",
                vram_gb=24,
                tier="4090",
            )
            for i in range(4)
        ),
        af3_py="/data/miniforge3/envs/af3/bin/python",
        af3_dir="/data/tools/alphafold3",
        af3_model_dir="/data/tools/alphafold3/models",
        af3_db_dir="/data/tools/alphafold3/public_databases",
        jax_cache_dir="<DATA_ROOT>/tmp/jax_cache_af3",
        rfd4_bin="/data/miniforge3/envs/rfd4/bin/rfd4-generate",
        rfd4_dir="/data/tools/rfd4_proteina",
        rfd4_data="<DATA_ROOT>/pd/weights/rfd4_proteina/data_path",
        openmm_py="/data/miniforge3/envs/openmm/bin/python",
        hf_home="<DATA_ROOT>/hf_cache",
        tmpdir="<DATA_ROOT>/tmp",
    ),
    "work": HostSpec(
        name="work",
        ssh_target="work",
        user="<USER>",
        repo_root="<DATA_ROOT>/protein-design",
        gpus=(
            GpuSlotSpec(
                slot_id="work:0",
                host="work",
                gpu_idx=0,
                model="A100-80GB",
                vram_gb=80,
                tier="A100",
            ),
        ),
        af3_py="/opt/soft/anaconda3/envs/af3/bin/python",
        af3_dir="/opt/soft/alphafold3",
        af3_model_dir="/opt/soft/alphafold3/models",
        af3_db_dir="/opt/soft/alphafold3/public_databases",
        jax_cache_dir="<DATA_ROOT>/tmp/jax_cache_af3",
        rfd4_bin="<DATA_ROOT>/miniforge3/envs/rfd4/bin/rfd4-generate",
        rfd4_dir="<DATA_ROOT>/pd/tools/rfd4_proteina",
        rfd4_data="<DATA_ROOT>/pd/weights/rfd4_proteina/data_path",
        openmm_py="<DATA_ROOT>/miniforge3/envs/afhall/bin/python",
        hf_home="<DATA_ROOT>/hf_cache",
        tmpdir="<DATA_ROOT>/tmp",
    ),
}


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


def _append_jsonl(path: Path, event: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(event), sort_keys=False) + "\n")


def translate_path_between_roots(raw_path: str | Path, *, src_root: str, dst_root: str) -> Path:
    s = str(raw_path).strip()
    s_root = src_root.rstrip("/")
    d_root = dst_root.rstrip("/")
    if s == s_root:
        return Path(d_root)
    if s.startswith(s_root + "/"):
        return Path(d_root + s[len(s_root):])
    return Path(s)


def _to_host_path(
    raw_path: str | Path,
    *,
    host_repo_root: str,
    local_repo_root: str = DEFAULT_LOCAL_REPO_ROOT,
    remote_repo_root: str = DEFAULT_REMOTE_REPO_ROOT,
) -> str:
    s = str(raw_path).strip()
    for root in (local_repo_root, remote_repo_root):
        r = root.rstrip("/")
        if s == r:
            return host_repo_root.rstrip("/")
        if s.startswith(r + "/"):
            return host_repo_root.rstrip("/") + s[len(r):]
    return s


def _to_local_path(
    raw_path: str | Path,
    *,
    local_repo_root: str = DEFAULT_LOCAL_REPO_ROOT,
    remote_repo_root: str = DEFAULT_REMOTE_REPO_ROOT,
) -> Path:
    return translate_path_between_roots(raw_path, src_root=remote_repo_root, dst_root=local_repo_root)


def run_ssh_command(
    ssh_target: str,
    remote_cmd: str,
    *,
    timeout: float = 30.0,
    runner: Callable[..., Any] = subprocess.run,
) -> Any:
    return runner(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=8",
            ssh_target,
            remote_cmd,
        ],
        text=True,
        capture_output=True,
        timeout=timeout,
    )


def _extract_section(text: str, marker: str, next_markers: Sequence[str]) -> str:
    idx = text.find(marker)
    if idx < 0:
        return ""
    start = idx + len(marker)
    end = len(text)
    for nm in next_markers:
        nidx = text.find(nm, start)
        if 0 <= nidx < end:
            end = nidx
    return text[start:end].strip()


def _parse_indexed_gpus(stdout: str) -> list[dict[str, Any]]:
    gpus: list[dict[str, Any]] = []
    for ln in (stdout or "").splitlines():
        s = ln.strip()
        if not s or "Driver/library version mismatch" in s or "Failed to initialize NVML" in s:
            continue
        parts = [p.strip() for p in s.split(",")]
        if len(parts) < 5:
            continue
        try:
            idx = int(parts[0])
            gpu_uuid = parts[1]
            gpu_util = float(parts[2])
            mem_used = float(parts[3])
            mem_total = float(parts[4])
            name = parts[5] if len(parts) > 5 else ""
            gpus.append(
                {
                    "gpu_idx": idx,
                    "gpu_uuid": gpu_uuid,
                    "gpu_util": gpu_util,
                    "mem_used_mib": mem_used,
                    "mem_total_mib": mem_total,
                    "name": name,
                }
            )
        except ValueError:
            continue
    return gpus


def _parse_uuid_apps(stdout: str) -> list[dict[str, Any]]:
    apps: list[dict[str, Any]] = []
    for ln in (stdout or "").splitlines():
        s = ln.strip()
        if not s or "No running processes found" in s or "Driver/library version mismatch" in s:
            continue
        parts = [p.strip() for p in s.split(",")]
        if len(parts) < 4:
            continue
        try:
            pid = int(parts[0])
            gpu_uuid = parts[1]
            pname = parts[2]
            mem_mib = float(re.sub(r"[^0-9.]", "", parts[3]) or "0")
            apps.append({"pid": pid, "gpu_uuid": gpu_uuid, "process_name": pname, "used_mib": mem_mib})
        except ValueError:
            continue
    return apps


def _parse_ps_with_ppid(stdout: str) -> dict[int, dict[str, Any]]:
    info: dict[int, dict[str, Any]] = {}
    for ln in (stdout or "").splitlines():
        s = ln.strip()
        if not s:
            continue
        parts = s.split(None, 4)
        if len(parts) < 5:
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
            user = parts[2]
            pcpu = float(parts[3])
            args = parts[4]
            info[pid] = {"pid": pid, "ppid": ppid, "user": user, "pcpu": pcpu, "args": args}
        except ValueError:
            continue
    return info


def probe_host_capabilities(
    host: HostSpec,
    *,
    ssh_fn: Callable[..., Any] = run_ssh_command,
) -> dict[str, Any]:
    """Probe which tools (`md`, `af3_validate`, `rfd4`) are installed and verified on `host`."""
    py_probe = (
        "import json, os, pathlib, subprocess; "
        f"openmm_py = pathlib.Path({host.openmm_py!r}); "
        f"af3_py = pathlib.Path({host.af3_py!r}); "
        f"af3_dir = pathlib.Path({host.af3_dir!r}); "
        f"af3_model = pathlib.Path({host.af3_model_dir!r}); "
        f"af3_db = pathlib.Path({host.af3_db_dir!r}); "
        f"rfd4_bin = pathlib.Path({host.rfd4_bin!r}); "
        f"rfd4_data = pathlib.Path({host.rfd4_data!r}); "
        "md_ok = openmm_py.exists() and subprocess.run([str(openmm_py), '-c', 'import openmm'], capture_output=True).returncode == 0; "
        "models_ok = af3_model.is_dir() and any(af3_model.iterdir()); "
        "af3_import = af3_py.exists() and subprocess.run([str(af3_py), '-c', 'import alphafold3, jax'], capture_output=True).returncode == 0; "
        "af3_ok = bool(af3_import and (af3_dir / 'run_alphafold.py').exists() and models_ok and af3_db.is_dir()); "
        "rfd4_ok = bool(rfd4_bin.exists() and rfd4_data.exists()); "
        "caps = [k for k, ok in (('md', md_ok), ('af3_validate', af3_ok), ('rfd4', rfd4_ok)) if ok]; "
        "print(json.dumps({'capabilities': caps, 'md_ok': md_ok, 'af3_ok': af3_ok, 'rfd4_ok': rfd4_ok, "
        "'af3_import': af3_import, 'models_ok': models_ok, 'db_ok': af3_db.is_dir()}))"
    )
    cmd = f"python3 -c {shlex.quote(py_probe)}"
    try:
        proc = ssh_fn(host.ssh_target, cmd, timeout=25.0)
    except Exception as exc:
        return {"reachable": False, "capabilities": [], "error": str(exc)}
    if getattr(proc, "returncode", 1) != 0:
        return {
            "reachable": False,
            "capabilities": [],
            "error": (getattr(proc, "stderr", "") or getattr(proc, "stdout", "") or "ssh_failed").strip(),
        }
    out = (getattr(proc, "stdout", "") or "").strip()
    try:
        parsed = json.loads(out.splitlines()[-1])
        parsed["reachable"] = True
        return parsed
    except Exception as exc:
        return {"reachable": False, "capabilities": [], "error": f"cap_parse_error: {exc}"}


def probe_host_gpus(
    host: HostSpec,
    *,
    running_jobs_on_host: Sequence[Mapping[str, Any]] = (),
    capabilities: Sequence[str] = (),
    gpu_util_threshold: float = DEFAULT_GPU_UTIL_THRESHOLD,
    foreign_vram_mib: float = DEFAULT_FOREIGN_VRAM_MIB,
    ignore_idle_residents: Sequence[str] = DEFAULT_IGNORE_IDLE_RESIDENTS,
    ssh_fn: Callable[..., Any] = run_ssh_command,
) -> dict[str, Any]:
    """Probe all GPUs + `ps` on `host`; handles NVML mismatch safely without ever marking failed GPUs idle."""
    remote_cmd = (
        "echo '===GPU_OUT==='; "
        "nvidia-smi --query-gpu=index,uuid,utilization.gpu,memory.used,memory.total,name "
        "--format=csv,noheader,nounits 2>&1; echo \"GPU_RC=$?\"; "
        "echo '===APPS_OUT==='; "
        "nvidia-smi --query-compute-apps=pid,gpu_uuid,process_name,used_memory "
        "--format=csv,noheader,nounits 2>&1; echo \"APPS_RC=$?\"; "
        "echo '===PS_OUT==='; "
        "ps -eo pid=,ppid=,user=,pcpu=,args="
    )
    slots: dict[str, dict[str, Any]] = {}
    caps_list = list(capabilities)

    def _offline_slots(reason: str, *, reachable: bool, nvml_error: bool) -> dict[str, Any]:
        for g in host.gpus:
            slots[g.slot_id] = {
                "slot_id": g.slot_id,
                "host": host.name,
                "gpu_idx": g.gpu_idx,
                "model": g.model,
                "vram_gb": g.vram_gb,
                "tier": g.tier,
                "capabilities": caps_list,
                "reachable": reachable,
                "nvml_error": nvml_error,
                "free": False,
                "dispatch_eligible": False,
                "contested": False,
                "reason": reason,
                "gpu_util": None,
                "mem_used_mib": None,
                "mem_total_mib": None,
                "active_foreign_apps": [],
                "ignored_idle_residents": [],
                "managed_pids": [],
                "unmanaged_own_apps": [],
            }
        return {
            "host": host.name,
            "reachable": reachable,
            "nvml_error": nvml_error,
            "reason": reason,
            "capabilities": caps_list,
            "ps_map": {},
            "slots": slots,
        }

    try:
        proc = ssh_fn(host.ssh_target, remote_cmd, timeout=25.0)
    except Exception as exc:
        return _offline_slots(f"ssh_exception: {exc}", reachable=False, nvml_error=False)

    if getattr(proc, "returncode", 1) != 0:
        err = (getattr(proc, "stderr", "") or getattr(proc, "stdout", "") or "ssh_nonzero").strip()
        return _offline_slots(f"ssh_failed: {err}", reachable=False, nvml_error=False)

    raw = getattr(proc, "stdout", "") or ""
    gpu_sec = _extract_section(raw, "===GPU_OUT===", ("===APPS_OUT===", "===PS_OUT==="))
    apps_sec = _extract_section(raw, "===APPS_OUT===", ("===PS_OUT===",))
    ps_sec = _extract_section(raw, "===PS_OUT===", ())

    ps_map = _parse_ps_with_ppid(ps_sec)

    gpu_rc_m = re.search(r"GPU_RC=(\d+)", gpu_sec)
    apps_rc_m = re.search(r"APPS_RC=(\d+)", apps_sec)
    gpu_rc = int(gpu_rc_m.group(1)) if gpu_rc_m else 1
    apps_rc = int(apps_rc_m.group(1)) if apps_rc_m else 1

    mismatch_text = (
        "Driver/library version mismatch" in gpu_sec
        or "Failed to initialize NVML" in gpu_sec
        or "Driver/library version mismatch" in apps_sec
        or "Failed to initialize NVML" in apps_sec
    )
    parsed_gpus = _parse_indexed_gpus(gpu_sec)
    if gpu_rc != 0 or apps_rc != 0 or mismatch_text or not parsed_gpus:
        reason = "nvml_driver_mismatch" if mismatch_text else f"nvidia_smi_error(gpu_rc={gpu_rc},apps_rc={apps_rc})"
        res = _offline_slots(reason, reachable=True, nvml_error=True)
        res["ps_map"] = ps_map
        # Still attach managed_pids visibility from running_jobs_on_host
        for j in running_jobs_on_host:
            sid = str(j.get("assigned_slot") or "")
            pid = j.get("remote_pid")
            if sid in res["slots"] and pid is not None and int(pid) in ps_map:
                res["slots"][sid]["managed_pids"].append(int(pid))
        return res

    parsed_apps = _parse_uuid_apps(apps_sec)
    gpu_by_idx = {int(g["gpu_idx"]): g for g in parsed_gpus}
    uuid_to_idx = {str(g["gpu_uuid"]): int(g["gpu_idx"]) for g in parsed_gpus}

    jobs_by_slot: dict[str, list[Mapping[str, Any]]] = {}
    all_managed_pids: set[int] = set()
    for j in running_jobs_on_host:
        for pk in ("remote_pid", "wrapper_pid"):
            pv = j.get(pk)
            if pv is not None:
                try:
                    all_managed_pids.add(int(pv))
                except (TypeError, ValueError):
                    pass
        keys: set[str] = set()
        if j.get("assigned_slot"):
            keys.add(str(j["assigned_slot"]))
        if j.get("host") == host.name and j.get("gpu_idx") is not None:
            try:
                keys.add(f"{host.name}:{int(j['gpu_idx'])}")
            except (TypeError, ValueError):
                pass
        for k in keys:
            jobs_by_slot.setdefault(k, []).append(j)

    for gspec in host.gpus:
        ginfo = gpu_by_idx.get(gspec.gpu_idx)
        if ginfo is None:
            slots[gspec.slot_id] = {
                "slot_id": gspec.slot_id,
                "host": host.name,
                "gpu_idx": gspec.gpu_idx,
                "model": gspec.model,
                "vram_gb": gspec.vram_gb,
                "tier": gspec.tier,
                "capabilities": caps_list,
                "reachable": True,
                "nvml_error": True,
                "free": False,
                "dispatch_eligible": False,
                "contested": False,
                "reason": f"gpu_idx_{gspec.gpu_idx}_missing",
                "gpu_util": None,
                "mem_used_mib": None,
                "mem_total_mib": None,
                "active_foreign_apps": [],
                "ignored_idle_residents": [],
                "managed_pids": [],
                "unmanaged_own_apps": [],
            }
            continue

        gpu_util = float(ginfo["gpu_util"])
        slot_jobs = jobs_by_slot.get(gspec.slot_id, [])
        managed_job = slot_jobs[0] if slot_jobs else None
        slot_managed_pids: set[int] = set()
        for sj in slot_jobs:
            for pk in ("remote_pid", "wrapper_pid"):
                pv = sj.get(pk)
                if pv is not None:
                    try:
                        slot_managed_pids.add(int(pv))
                    except (TypeError, ValueError):
                        pass

        active_foreign: list[dict[str, Any]] = []
        ignored_idle: list[dict[str, Any]] = []
        managed_pids: list[int] = []
        unmanaged_own: list[dict[str, Any]] = []
        seen_unmanaged_pids: set[int] = set()

        for app in parsed_apps:
            if uuid_to_idx.get(app["gpu_uuid"]) != gspec.gpu_idx:
                continue
            pid = int(app["pid"])
            used_mib = float(app["used_mib"])
            pinfo = ps_map.get(pid, {})
            ppid = pinfo.get("ppid")
            user = str(pinfo.get("user") or "unknown")
            pcpu = float(pinfo.get("pcpu") or 0.0)
            cmd = str(pinfo.get("args") or app["process_name"])
            rec = {"pid": pid, "user": user, "pcpu": pcpu, "used_mib": used_mib, "cmd": cmd}

            if (pid in slot_managed_pids) or (ppid is not None and int(ppid) in slot_managed_pids):
                managed_pids.append(pid)
                continue
            if used_mib <= foreign_vram_mib:
                continue
            if user != host.user:
                is_known_res = any(pat and pat in cmd for pat in ignore_idle_residents)
                has_managed = managed_job is not None
                if is_known_res and pcpu < 5.0 and (has_managed or gpu_util <= gpu_util_threshold):
                    ignored_idle.append(rec)
                else:
                    active_foreign.append(rec)
            else:
                unmanaged_own.append(rec)
                seen_unmanaged_pids.add(pid)

        # Also catch own GPU workers in ps_map during the 30-60s CPU prep/solvation startup
        # window before VRAM allocation shows up in nvidia-smi --query-compute-apps.
        cuda_dev_pat = re.compile(rf"(?:^|[\s;'\"=])CUDA_VISIBLE_DEVICES={gspec.gpu_idx}(?:\b|$)")
        worker_markers = (
            "colab_md_worker",
            "run_wave15_complex_openmm_md",
            "run_one_md",
            "run_alphafold.py",
            "rfd4",
        )
        for pinfo in ps_map.values():
            p_pid = int(pinfo["pid"])
            p_ppid = pinfo.get("ppid")
            if p_pid in seen_unmanaged_pids or p_pid in all_managed_pids:
                continue
            if p_ppid is not None and int(p_ppid) in all_managed_pids:
                continue
            if str(pinfo.get("user") or "") != host.user:
                continue
            p_args = str(pinfo.get("args") or "")
            if cuda_dev_pat.search(p_args) and any(m in p_args for m in worker_markers):
                unmanaged_own.append(
                    {
                        "pid": p_pid,
                        "user": host.user,
                        "pcpu": float(pinfo.get("pcpu") or 0.0),
                        "used_mib": 0.0,
                        "cmd": p_args,
                    }
                )
                seen_unmanaged_pids.add(p_pid)

        contested = len(active_foreign) > 0
        busy_by_ours = (managed_job is not None) or (len(unmanaged_own) > 0)
        if contested:
            desc = ", ".join(f"{a['user']}:{a['pid']}({a['used_mib']:.0f}MiB)" for a in active_foreign)
            reason = f"foreign_active: {desc}"
            free = False
        elif busy_by_ours:
            reason = f"busy_job:{managed_job['job_id']}" if managed_job else "busy_unmanaged_own"
            free = False
        elif gpu_util > gpu_util_threshold:
            reason = f"gpu_util={gpu_util:.1f}%>{gpu_util_threshold:.1f}%"
            free = False
        else:
            reason = "gpu_idle"
            free = True

        slots[gspec.slot_id] = {
            "slot_id": gspec.slot_id,
            "host": host.name,
            "gpu_idx": gspec.gpu_idx,
            "model": gspec.model,
            "vram_gb": gspec.vram_gb,
            "tier": gspec.tier,
            "capabilities": caps_list,
            "reachable": True,
            "nvml_error": False,
            "free": free,
            "dispatch_eligible": free,
            "contested": contested,
            "reason": reason,
            "gpu_util": gpu_util,
            "mem_used_mib": float(ginfo["mem_used_mib"]),
            "mem_total_mib": float(ginfo["mem_total_mib"]),
            "active_foreign_apps": active_foreign,
            "ignored_idle_residents": ignored_idle,
            "managed_pids": managed_pids,
            "unmanaged_own_apps": unmanaged_own,
        }

    return {
        "host": host.name,
        "reachable": True,
        "nvml_error": False,
        "reason": "ok",
        "capabilities": caps_list,
        "ps_map": ps_map,
        "slots": slots,
    }


def load_reserved_gpus(path: Path | None) -> tuple[set[str], str]:
    """Load `reserved_gpus.json` (`{"reserved": ["cloud:2"], "reason": "..."}`) live; never raises."""
    if path is None or not Path(path).exists():
        return set(), ""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        LOGGER.warning("Failed parsing reserved GPUs file %s (%s); treating as empty.", path, exc)
        return set(), ""
    if isinstance(raw, list):
        slots = {str(x).strip() for x in raw if str(x).strip()}
        return slots, "reserved"
    if isinstance(raw, Mapping):
        raw_list = raw.get("reserved")
        if raw_list is None:
            raw_list = raw.get("slots") or []
        slots = {str(x).strip() for x in raw_list if str(x).strip()}
        reason = str(raw.get("reason") or ("reserved" if slots else "")).strip()
        return slots, reason
    return set(), ""


def _apply_reserved_gpus(
    slots_by_id: Mapping[str, dict[str, Any]],
    reserved_slots: set[str],
    reserved_reason: str,
) -> None:
    """Mark any slot in `reserved_slots` with `reserved=True`, `free=False`, `dispatch_eligible=False`."""
    eff_reason = reserved_reason or "reserved"
    for sid, sl in slots_by_id.items():
        if sid in reserved_slots:
            sl["reserved"] = True
            sl["reserved_reason"] = eff_reason
            sl["free"] = False
            sl["dispatch_eligible"] = False
            cur_reason = str(sl.get("reason") or "")
            if cur_reason in ("", "gpu_idle"):
                sl["reason"] = f"reserved:{eff_reason}"
            elif not cur_reason.startswith("reserved"):
                sl["reason"] = f"reserved({cur_reason}):{eff_reason}"
        else:
            sl["reserved"] = False
            sl["reserved_reason"] = None


def job_max_tokens(job: Mapping[str, Any]) -> int:
    raw = job.get("max_tokens")
    if raw is not None and int(raw) > 0:
        return int(raw)
    buckets = job.get("buckets") or []
    try:
        return max((int(b) for b in buckets), default=0)
    except (TypeError, ValueError):
        return 0


def _slot_ids_for_running_jobs(running_jobs: Sequence[Mapping[str, Any]]) -> set[str]:
    """Return all `(host, gpu_idx)` slot IDs occupied by jobs currently in `running/`."""
    occupied: set[str] = set()
    for j in running_jobs:
        sid = str(j.get("assigned_slot") or "").strip()
        if sid:
            occupied.add(sid)
        hname = str(j.get("host") or "").strip()
        gidx = j.get("gpu_idx")
        if hname and gidx is not None:
            try:
                occupied.add(f"{hname}:{int(gidx)}")
            except (TypeError, ValueError):
                pass
    return occupied


def select_slot_for_job(
    job: Mapping[str, Any],
    slots_by_id: Mapping[str, Mapping[str, Any]],
    *,
    token_limit_4090: int = DEFAULT_TOKEN_LIMIT_4090,
    occupied_slots: Collection[str] = (),
) -> str | None:
    """Hardware-aware slot selector:
    - `md` -> `4090` (`cloud:0..3`) first; `work:0` spillover ONLY when ALL `4090`s are busy/unavailable
      and `work:0` is free of foreign users.
    - `af3_validate <= 1200` tokens -> `4090` (if AF3-ready & free), else `work:0` (A100).
    - `af3_validate > 1200` tokens -> `work:0` (`A100-80GB`) ONLY.
    - `rfd4` -> `work:0` (or `4090` if `rfd4`-capable).
    """
    jtype = str(job.get("job_type") or "").strip().lower()
    max_tok = job_max_tokens(job)
    occupied_set = {str(s) for s in occupied_slots}

    eligible: list[Mapping[str, Any]] = []
    for sid in sorted(slots_by_id):
        if sid in occupied_set:
            continue
        sl = slots_by_id[sid]
        if sl.get("reserved") or not sl.get("free") or not sl.get("dispatch_eligible"):
            continue
        if sl.get("nvml_error") or sl.get("contested"):
            continue
        if sl.get("managed_pids") or sl.get("unmanaged_own_apps"):
            continue
        if jtype not in (sl.get("capabilities") or []):
            continue
        if jtype == "af3_validate" and max_tok > token_limit_4090 and sl.get("tier") == "4090":
            continue
        eligible.append(sl)

    if not eligible:
        return None

    slots_4090 = [s for s in eligible if s.get("tier") == "4090"]
    slots_a100 = [s for s in eligible if s.get("tier") == "A100"]

    if jtype == "md":
        if slots_4090:
            return str(slots_4090[0]["slot_id"])
        # Spillover to A100 ONLY when ALL 4090s are busy/unavailable
        all_4090 = [s for s in slots_by_id.values() if s.get("tier") == "4090"]
        if all(not s.get("free") for s in all_4090) and slots_a100:
            return str(slots_a100[0]["slot_id"])
        return None

    if jtype == "af3_validate":
        if max_tok > token_limit_4090:
            return str(slots_a100[0]["slot_id"]) if slots_a100 else None
        if slots_4090:
            return str(slots_4090[0]["slot_id"])
        return str(slots_a100[0]["slot_id"]) if slots_a100 else None

    if jtype == "rfd4":
        if slots_a100:
            return str(slots_a100[0]["slot_id"])
        return str(slots_4090[0]["slot_id"]) if slots_4090 else None

    return None


def _rsync_push_dir(
    local_dir: Path,
    *,
    ssh_target: str,
    remote_dir: str,
    rsync_fn: Callable[..., Any] = subprocess.run,
    ssh_fn: Callable[..., Any] = run_ssh_command,
) -> None:
    if not local_dir.exists():
        return
    ssh_fn(ssh_target, f"mkdir -p {shlex.quote(remote_dir)}", timeout=20.0)
    cmd = ["rsync", "-az", f"{str(local_dir).rstrip('/')}/", f"{ssh_target}:{remote_dir.rstrip('/')}/"]
    proc = rsync_fn(cmd, text=True, capture_output=True, timeout=180.0)
    if getattr(proc, "returncode", 1) != 0:
        raise RuntimeError(
            f"rsync push failed ({local_dir} -> {ssh_target}:{remote_dir}): "
            f"{(getattr(proc, 'stderr', '') or getattr(proc, 'stdout', '')).strip()}"
        )


def _rsync_pull_dir(
    *,
    ssh_target: str,
    remote_dir: str,
    local_dir: Path,
    rsync_fn: Callable[..., Any] = subprocess.run,
) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["rsync", "-az", f"{ssh_target}:{remote_dir.rstrip('/')}/", f"{str(local_dir).rstrip('/')}/"]
    proc = rsync_fn(cmd, text=True, capture_output=True, timeout=300.0)
    if getattr(proc, "returncode", 1) != 0:
        raise RuntimeError(
            f"rsync pull failed ({ssh_target}:{remote_dir} -> {local_dir}): "
            f"{(getattr(proc, 'stderr', '') or getattr(proc, 'stdout', '')).strip()}"
        )


def _rsync_host_to_host(
    *,
    src_host: HostSpec,
    src_dir: str,
    dst_host: HostSpec,
    dst_dir: str,
    ssh_fn: Callable[..., Any] = run_ssh_command,
    rsync_fn: Callable[..., Any] = subprocess.run,
) -> None:
    """Sync `src_host:src_dir/` -> `dst_host:dst_dir/`, using direct host->host rsync with <CONTROL_HOST> fallback."""
    if src_host.name == dst_host.name:
        if src_dir.rstrip("/") == dst_dir.rstrip("/"):
            return
        ssh_fn(
            dst_host.ssh_target,
            f"mkdir -p {shlex.quote(dst_dir)} && rsync -az {shlex.quote(src_dir.rstrip('/') + '/')} {shlex.quote(dst_dir.rstrip('/') + '/')}",
            timeout=180.0,
        )
        return

    ssh_fn(dst_host.ssh_target, f"mkdir -p {shlex.quote(dst_dir)}", timeout=20.0)
    direct_cmd = (
        f"rsync -az -e 'ssh -o BatchMode=yes -o ConnectTimeout=8' "
        f"{shlex.quote(src_dir.rstrip('/') + '/')} "
        f"{shlex.quote(dst_host.ssh_target + ':' + dst_dir.rstrip('/') + '/')}"
    )
    proc = ssh_fn(src_host.ssh_target, direct_cmd, timeout=300.0)
    if getattr(proc, "returncode", 1) == 0:
        return

    # Fallback via local <CONTROL_HOST> relay
    local_relay = _to_local_path(dst_dir, remote_repo_root=dst_host.repo_root)
    _rsync_pull_dir(ssh_target=src_host.ssh_target, remote_dir=src_dir, local_dir=local_relay, rsync_fn=rsync_fn)
    _rsync_push_dir(local_relay, ssh_target=dst_host.ssh_target, remote_dir=dst_dir, rsync_fn=rsync_fn, ssh_fn=ssh_fn)


class GPUClusterScheduler:
    """Deterministic multi-host GPU cluster scheduler (`work:0` + `cloud:0..3`)."""

    def __init__(
        self,
        *,
        queue_dir: Path = DEFAULT_QUEUE_DIR,
        status_json: Path = DEFAULT_STATUS_JSON,
        events_jsonl: Path = DEFAULT_EVENTS_JSONL,
        reserved_gpus_json: Path | None = None,
        hosts: Mapping[str, HostSpec] | None = None,
        local_repo_root: str = DEFAULT_LOCAL_REPO_ROOT,
        remote_repo_root: str = DEFAULT_REMOTE_REPO_ROOT,
        poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
        capability_refresh_s: float = DEFAULT_CAPABILITY_REFRESH_S,
        gpu_util_threshold: float = DEFAULT_GPU_UTIL_THRESHOLD,
        foreign_vram_mib: float = DEFAULT_FOREIGN_VRAM_MIB,
        migration_exit_timeout_s: float = DEFAULT_MIGRATION_EXIT_TIMEOUT_S,
        token_limit_4090: int = DEFAULT_TOKEN_LIMIT_4090,
        ignore_idle_residents: Sequence[str] = DEFAULT_IGNORE_IDLE_RESIDENTS,
        ssh_fn: Callable[..., Any] = run_ssh_command,
        rsync_fn: Callable[..., Any] = subprocess.run,
        clock_fn: Callable[[], float] = time.time,
        sleep_fn: Callable[[float], None] = time.sleep,
        sync_outputs_on_done: bool = True,
        dry_run: bool = False,
        shared_queue_remote_path: str | None = DEFAULT_SHARED_QUEUE_REMOTE_PATH,
        shared_queue_publish_interval_s: float = DEFAULT_SHARED_QUEUE_PUBLISH_INTERVAL_S,
        shared_queue_user: str = DEFAULT_SHARED_QUEUE_USER,
        shared_queue_project: str = DEFAULT_SHARED_QUEUE_PROJECT,
    ) -> None:
        self.queue_dir = Path(queue_dir)
        self.dirs = wq.init_queue_dirs(self.queue_dir)
        self.status_json = Path(status_json)
        self.events_jsonl = Path(events_jsonl)
        self.reserved_gpus_json = (
            Path(reserved_gpus_json)
            if reserved_gpus_json is not None
            else (self.queue_dir / DEFAULT_RESERVED_GPUS_FILENAME)
        )
        self._reserved_info: dict[str, Any] = {"reserved": [], "reason": ""}
        self.hosts: dict[str, HostSpec] = dict(hosts or DEFAULT_HOSTS)
        self.local_repo_root = local_repo_root
        self.remote_repo_root = remote_repo_root
        self.poll_interval_s = max(1.0, float(poll_interval_s))
        self.capability_refresh_s = max(5.0, float(capability_refresh_s))
        self.gpu_util_threshold = float(gpu_util_threshold)
        self.foreign_vram_mib = float(foreign_vram_mib)
        self.migration_exit_timeout_s = max(1.0, float(migration_exit_timeout_s))
        self.token_limit_4090 = int(token_limit_4090)
        self.ignore_idle_residents = tuple(ignore_idle_residents)
        self.ssh_fn = ssh_fn
        self.rsync_fn = rsync_fn
        self.clock_fn = clock_fn
        self.sleep_fn = sleep_fn
        self.sync_outputs_on_done = bool(sync_outputs_on_done)
        self.dry_run = bool(dry_run)
        self.shared_queue_remote_path = shared_queue_remote_path
        self.shared_queue_publish_interval_s = max(1.0, float(shared_queue_publish_interval_s))
        self.shared_queue_user = str(shared_queue_user)
        self.shared_queue_project = str(shared_queue_project)
        self.stop_requested = False

        self._cap_cache: dict[str, dict[str, Any]] = {}
        self._cap_ts: dict[str, float] = {}
        self._nvml_alerted_hosts: set[str] = set()
        self._was_active: bool = False
        self._last_shared_queue_sig: str | None = None
        self._last_shared_queue_pub_ts: float | None = None

    def emit_event(self, event_type: str, **fields: Any) -> dict[str, Any]:
        ev = {"ts_utc": utc_now_str(self.clock_fn()), "event": event_type, **fields}
        _append_jsonl(self.events_jsonl, ev)
        return ev

    def adopt_jobs(self, jobs: Sequence[Mapping[str, Any]]) -> list[str]:
        """Adopt pre-existing running jobs into `cluster_queue/running/` idempotently without restarting."""
        adopted_ids: list[str] = []
        for raw_job in jobs:
            j = dict(raw_job)
            jid = str(j["job_id"])
            if any((self.dirs[k] / f"{jid}.json").exists() for k in ("pending", "running", "done", "failed")):
                continue
            j["status"] = "running"
            j["adopted"] = True
            j.setdefault("adopted_utc", utc_now_str(self.clock_fn()))
            j.setdefault("migrations", [])
            _atomic_write_json(self.dirs["running"] / f"{jid}.json", j)
            adopted_ids.append(jid)
        return adopted_ids

    def _get_host_capabilities(self, host: HostSpec) -> list[str]:
        now = self.clock_fn()
        if host.name not in self._cap_cache or (now - self._cap_ts.get(host.name, 0.0)) >= self.capability_refresh_s:
            cap_info = probe_host_capabilities(host, ssh_fn=self.ssh_fn)
            self._cap_cache[host.name] = cap_info
            self._cap_ts[host.name] = now
        return list(self._cap_cache[host.name].get("capabilities") or [])

    def _probe_all_hosts(self, running_jobs: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        hosts_status: dict[str, Any] = {}
        slots_by_id: dict[str, dict[str, Any]] = {}
        for hname, host in self.hosts.items():
            caps = self._get_host_capabilities(host)
            h_jobs = [j for j in running_jobs if j.get("host") == hname]
            probe = probe_host_gpus(
                host,
                running_jobs_on_host=h_jobs,
                capabilities=caps,
                gpu_util_threshold=self.gpu_util_threshold,
                foreign_vram_mib=self.foreign_vram_mib,
                ignore_idle_residents=self.ignore_idle_residents,
                ssh_fn=self.ssh_fn,
            )
            nvml_err = bool(probe.get("nvml_error"))
            if nvml_err and hname not in self._nvml_alerted_hosts:
                self._nvml_alerted_hosts.add(hname)
                self.emit_event(
                    "HOST_NVML_MISMATCH",
                    host=hname,
                    reason=probe.get("reason", "nvml_driver_mismatch"),
                )
            elif not nvml_err and probe.get("reachable") and hname in self._nvml_alerted_hosts:
                self._nvml_alerted_hosts.discard(hname)
                self.emit_event("HOST_NVML_RECOVERED", host=hname)

            hosts_status[hname] = {
                "reachable": bool(probe.get("reachable")),
                "nvml_error": nvml_err,
                "reason": probe.get("reason", ""),
                "capabilities": caps,
                "ps_map": probe.get("ps_map", {}),
            }
            for sid, sl in probe["slots"].items():
                slots_by_id[sid] = sl

        reserved_slots, reserved_reason = load_reserved_gpus(self.reserved_gpus_json)
        _apply_reserved_gpus(slots_by_id, reserved_slots, reserved_reason)
        self._reserved_info = {"reserved": sorted(reserved_slots), "reason": reserved_reason}
        return hosts_status, slots_by_id

    def _inspect_md_live_progress(self, host: HostSpec, job: Mapping[str, Any]) -> dict[str, Any] | None:
        out_dir = _to_host_path(
            job.get("remote_out_dir") or job.get("output_dir") or "",
            host_repo_root=host.repo_root,
            local_repo_root=self.local_repo_root,
            remote_repo_root=self.remote_repo_root,
        )
        if not out_dir:
            return None
        stage_prefix = str((job.get("md_params") or {}).get("stage_prefix") or "pos_n624_a3g3f")
        live_json = f"{out_dir.rstrip('/')}/{stage_prefix}/{stage_prefix}_metrics_live.json"
        proc = self.ssh_fn(host.ssh_target, f"cat {shlex.quote(live_json)} 2>/dev/null || true", timeout=15.0)
        if getattr(proc, "returncode", 1) != 0:
            return None
        txt = (getattr(proc, "stdout", "") or "").strip()
        if not txt:
            return None
        try:
            data = json.loads(txt)
            return {
                "sim_time_ns": data.get("sim_time_ns"),
                "target_ns": data.get("target_ns"),
                "ns_per_day": data.get("ns_per_day"),
                "platform": data.get("platform"),
                "updated_utc": data.get("updated_utc"),
            }
        except Exception:
            return None

    def _determine_finished_rc(self, host: HostSpec, job: Mapping[str, Any]) -> int:
        exit_file = job.get("remote_exit_file")
        if exit_file:
            proc = self.ssh_fn(host.ssh_target, f"cat {shlex.quote(str(exit_file))} 2>/dev/null || true", timeout=15.0)
            txt = (getattr(proc, "stdout", "") or "").strip()
            if txt:
                try:
                    return int(txt.splitlines()[-1].strip())
                except ValueError:
                    pass

        out_dir = _to_host_path(
            job.get("remote_out_dir") or job.get("output_dir") or "",
            host_repo_root=host.repo_root,
            local_repo_root=self.local_repo_root,
            remote_repo_root=self.remote_repo_root,
        )
        stage_prefix = str((job.get("md_params") or {}).get("stage_prefix") or "pos_n624_a3g3f")
        rlog = str(job.get("remote_log") or "")
        py_chk = (
            "import json, pathlib; "
            f"out = pathlib.Path({out_dir!r}); "
            f"es = out / 'early_stop.json'; "
            f"sm = out / {stage_prefix!r} / {f'{stage_prefix}_wave15_md_summary.json'!r}; "
            f"rlog = pathlib.Path({rlog!r}) if {bool(rlog)!r} else None; "
            "rc = 1; "
            "if es.exists(): rc = 42\n"
            "elif sm.exists(): rc = 0\n"
            "elif rlog and rlog.exists():\n"
            "    txt = rlog.read_text(encoding='utf-8', errors='replace')[-2000:]\n"
            "    if 'early_stopped=True' in txt: rc = 42\n"
            "    elif 'early_stopped=False' in txt or 'DONE' in txt: rc = 0\n"
            "print(rc)"
        )
        proc = self.ssh_fn(host.ssh_target, f"python3 -c {shlex.quote(py_chk)}", timeout=15.0)
        txt = (getattr(proc, "stdout", "") or "").strip()
        try:
            return int(txt.splitlines()[-1])
        except Exception:
            return 1

    def _reconcile_running_jobs(
        self,
        hosts_status: Mapping[str, Mapping[str, Any]],
        slots_by_id: Mapping[str, Mapping[str, Any]],
    ) -> bool:
        any_finished = False
        for rpath in sorted(self.dirs["running"].glob("*.json")):
            if rpath.name.startswith("."):
                continue
            job = json.loads(rpath.read_text(encoding="utf-8"))
            jid = str(job["job_id"])
            hname = str(job.get("host") or "")
            sid = str(job.get("assigned_slot") or "")
            host = self.hosts.get(hname)
            hstatus = hosts_status.get(hname, {})
            if host is None or not hstatus.get("reachable"):
                continue

            ps_map = hstatus.get("ps_map") or {}
            pid = job.get("remote_pid")
            alive = pid is not None and int(pid) in ps_map
            sl = slots_by_id.get(sid, {})
            job["contested"] = bool(sl.get("contested", False))

            if alive:
                if str(job.get("job_type") or "").lower() == "md":
                    prog = self._inspect_md_live_progress(host, job)
                    if prog:
                        job["md_progress"] = prog
                _atomic_write_json(rpath, job)
                continue

            # Process exited! Determine outcome & move to done/ or failed/.
            rc = self._determine_finished_rc(host, job)
            ok = rc in (0, EARLY_STOP_EXIT_CODE)
            job["finished_utc"] = utc_now_str(self.clock_fn())
            job["exit_code"] = rc
            job["status"] = (
                "done_early_stop" if rc == EARLY_STOP_EXIT_CODE else ("done" if ok else "failed")
            )
            if ok and self.sync_outputs_on_done and not self.dry_run:
                remote_out = _to_host_path(
                    job.get("remote_out_dir") or job.get("output_dir") or "",
                    host_repo_root=host.repo_root,
                    local_repo_root=self.local_repo_root,
                    remote_repo_root=self.remote_repo_root,
                )
                local_out = _to_local_path(
                    job.get("output_dir") or remote_out,
                    local_repo_root=self.local_repo_root,
                    remote_repo_root=self.remote_repo_root,
                )
                try:
                    _rsync_pull_dir(
                        ssh_target=host.ssh_target,
                        remote_dir=remote_out,
                        local_dir=local_out,
                        rsync_fn=self.rsync_fn,
                    )
                except Exception as exc:
                    LOGGER.warning("Output rsync pull failed for %s: %s", jid, exc)
                    job["sync_warning"] = str(exc)

            dst_dir = self.dirs["done"] if ok else self.dirs["failed"]
            _atomic_write_json(rpath, job)
            os.replace(rpath, dst_dir / f"{jid}.json")
            any_finished = True
            ev_name = "JOB_DONE" if ok else "JOB_FAILED"
            self.emit_event(
                ev_name,
                job_id=jid,
                job_type=job.get("job_type"),
                slot=sid,
                host=hname,
                exit_code=rc,
                status=job["status"],
            )
        return any_finished

    def _build_remote_md_launch_cmd(
        self,
        *,
        host: HostSpec,
        gpu_idx: int,
        job_id: str,
        md_work: str,
        out_dir: str,
        cfg_path: str,
        log_path: str,
        exit_file: str,
    ) -> str:
        work_scripts = f"{host.repo_root.rstrip('/')}/glyco_binders/scripts"
        work_hall = f"{host.repo_root.rstrip('/')}/scripts/hallucination"
        py_snippet = (
            "import json, pathlib, sys; "
            f"sys.path.insert(0, {work_scripts!r}); "
            f"sys.path.insert(0, {work_hall!r}); "
            "import colab_md_worker as mdw; "
            f"cfg = json.loads(pathlib.Path({cfg_path!r}).read_text(encoding='utf-8')); "
            "cfg['resume_checkpoint'] = True; "
            f"res = mdw.run_wave15_complex_openmm_md(job_cfg=cfg, work_dir=pathlib.Path({md_work!r}), "
            f"out_dir=pathlib.Path({out_dir!r}), gdrive_cache_remote=None); "
            "sys.exit(mdw.EARLY_STOP_EXIT_CODE if res.get('early_stopped') else 0)"
        )
        run_body = (
            f"export CUDA_VISIBLE_DEVICES={int(gpu_idx)} TMPDIR={shlex.quote(host.tmpdir)} "
            f"PYTHONPATH={shlex.quote(work_scripts + ':' + work_hall)}; "
            f"{shlex.quote(host.openmm_py)} -u -c {shlex.quote(py_snippet)} >> {shlex.quote(log_path)} 2>&1; "
            f"echo $? > {shlex.quote(exit_file)}"
        )
        inner = (
            f"mkdir -p {shlex.quote(str(Path(log_path).parent))} {shlex.quote(str(Path(exit_file).parent))} "
            f"{shlex.quote(out_dir)} {shlex.quote(host.tmpdir)} || exit 1; "
            f"nohup bash -c {shlex.quote(run_body)} </dev/null >/dev/null 2>&1 & echo $!"
        )
        return inner

    def _migrate_contested_md_jobs(
        self,
        slots_by_id: dict[str, dict[str, Any]],
    ) -> None:
        """Migrate checkpointable running `md` jobs off contested GPUs to free compatible GPUs."""
        running_files = [p for p in sorted(self.dirs["running"].glob("*.json")) if not p.name.startswith(".")]
        running_jobs = [json.loads(p.read_text(encoding="utf-8")) for p in running_files]
        occupied_slots = _slot_ids_for_running_jobs(running_jobs)
        for osid in occupied_slots:
            if osid in slots_by_id:
                slots_by_id[osid]["free"] = False
                slots_by_id[osid]["dispatch_eligible"] = False

        for rpath, job in zip(running_files, running_jobs):
            if str(job.get("job_type") or "").lower() != "md":
                continue
            src_sid = str(job.get("assigned_slot") or "")
            src_sl = slots_by_id.get(src_sid)
            if not src_sl or not src_sl.get("contested"):
                continue

            # Choose best idle uncontested MD slot (prefer 4090, never nvml_error)
            dst_sid = select_slot_for_job(
                job,
                slots_by_id,
                token_limit_4090=self.token_limit_4090,
                occupied_slots=occupied_slots,
            )
            if dst_sid is None or dst_sid == src_sid:
                continue

            src_host = self.hosts[str(job["host"])]
            dst_sl = slots_by_id[dst_sid]
            dst_host = self.hosts[str(dst_sl["host"])]
            jid = str(job["job_id"])
            src_pid = int(job["remote_pid"])

            if self.dry_run:
                LOGGER.info("[dry-run] Would migrate contested MD %s from %s -> %s", jid, src_sid, dst_sid)
                occupied_slots.add(dst_sid)
                dst_sl["free"] = False
                dst_sl["dispatch_eligible"] = False
                continue

            occupied_slots.add(dst_sid)
            dst_sl["free"] = False
            dst_sl["dispatch_eligible"] = False
            LOGGER.info("Migrating contested MD %s (pid=%d) %s -> %s", jid, src_pid, src_sid, dst_sid)
            # 1) SIGTERM and wait up to 15s for clean exit
            self.ssh_fn(src_host.ssh_target, f"kill -TERM {src_pid} 2>/dev/null || true", timeout=15.0)
            exited = False
            deadline = self.clock_fn() + self.migration_exit_timeout_s
            while self.clock_fn() <= deadline:
                chk = self.ssh_fn(
                    src_host.ssh_target,
                    f"kill -0 {src_pid} 2>/dev/null && echo ALIVE || echo EXITED",
                    timeout=10.0,
                )
                if "EXITED" in (getattr(chk, "stdout", "") or ""):
                    exited = True
                    break
                self.sleep_fn(1.0)
            if not exited:
                LOGGER.warning("Migration aborted for %s: PID %d did not exit within %.0fs", jid, src_pid, self.migration_exit_timeout_s)
                continue

            # 2) Rsync MD out_dir (checkpoints/state.xml/system.xml/traj.dcd) & md_work stage dir
            src_out_dir = _to_host_path(
                job.get("remote_out_dir") or job.get("output_dir") or "",
                host_repo_root=src_host.repo_root,
                local_repo_root=self.local_repo_root,
                remote_repo_root=self.remote_repo_root,
            )
            dst_out_dir = _to_host_path(
                job.get("output_dir") or src_out_dir,
                host_repo_root=dst_host.repo_root,
                local_repo_root=self.local_repo_root,
                remote_repo_root=self.remote_repo_root,
            )
            src_md_work = str(
                job.get("remote_md_work")
                or f"{src_host.repo_root.rstrip('/')}/glyco_binders/runs/wave15_multivalent_s4lock/cluster_queue/stage/{jid}/md_work"
            )
            dst_stage_root = f"{dst_host.repo_root.rstrip('/')}/glyco_binders/runs/wave15_multivalent_s4lock/cluster_queue/stage/{jid}"
            dst_md_work = f"{dst_stage_root}/md_work"

            _rsync_host_to_host(
                src_host=src_host,
                src_dir=src_out_dir,
                dst_host=dst_host,
                dst_dir=dst_out_dir,
                ssh_fn=self.ssh_fn,
                rsync_fn=self.rsync_fn,
            )
            _rsync_host_to_host(
                src_host=src_host,
                src_dir=src_md_work,
                dst_host=dst_host,
                dst_dir=dst_md_work,
                ssh_fn=self.ssh_fn,
                rsync_fn=self.rsync_fn,
            )

            # Ensure md_job_config.json enables resume_checkpoint=True & platform='auto'
            dst_cfg = f"{dst_md_work}/inputs/md_job_config.json"
            patch_py = (
                "import json, pathlib; "
                f"p = pathlib.Path({dst_cfg!r}); "
                "d = json.loads(p.read_text(encoding='utf-8')); "
                "d['resume_checkpoint'] = True; d['platform'] = 'auto'; "
                "p.write_text(json.dumps(d, indent=2) + '\\n', encoding='utf-8')"
            )
            self.ssh_fn(dst_host.ssh_target, f"python3 -c {shlex.quote(patch_py)}", timeout=15.0)

            # 3) Launch OpenMM MD with checkpoint resume on dst_host
            dst_log = f"{dst_stage_root}/run.log"
            dst_exit = f"{dst_stage_root}/exit_code.txt"
            launch_cmd = self._build_remote_md_launch_cmd(
                host=dst_host,
                gpu_idx=int(dst_sl["gpu_idx"]),
                job_id=jid,
                md_work=dst_md_work,
                out_dir=dst_out_dir,
                cfg_path=dst_cfg,
                log_path=dst_log,
                exit_file=dst_exit,
            )
            lproc = self.ssh_fn(dst_host.ssh_target, launch_cmd, timeout=25.0)
            if getattr(lproc, "returncode", 1) != 0:
                raise RuntimeError(f"Failed launching migrated MD {jid} on {dst_sid}: {getattr(lproc, 'stderr', '')}")
            new_pid = int((getattr(lproc, "stdout", "") or "").strip().splitlines()[-1])

            # 4) Update job state & mark slots
            job["assigned_slot"] = dst_sid
            job["host"] = dst_host.name
            job["gpu_idx"] = int(dst_sl["gpu_idx"])
            job["remote_pid"] = new_pid
            job["wrapper_pid"] = None
            job["remote_out_dir"] = dst_out_dir
            job["remote_md_work"] = dst_md_work
            job["remote_log"] = dst_log
            job["remote_exit_file"] = dst_exit
            job["contested"] = False
            job["adopted"] = False
            job.setdefault("migrations", []).append(
                {
                    "from_slot": src_sid,
                    "to_slot": dst_sid,
                    "from_pid": src_pid,
                    "to_pid": new_pid,
                    "utc": utc_now_str(self.clock_fn()),
                    "reason": src_sl.get("reason", "foreign_active"),
                }
            )
            _atomic_write_json(rpath, job)

            dst_sl["free"] = False
            dst_sl["dispatch_eligible"] = False
            dst_sl["reason"] = f"busy_job:{jid}"
            src_sl["managed_pids"] = []

            self.emit_event(
                "JOB_MIGRATED",
                job_id=jid,
                from_slot=src_sid,
                to_slot=dst_sid,
                from_pid=src_pid,
                to_pid=new_pid,
            )

    def _launch_job_on_slot(self, job: dict[str, Any], slot: Mapping[str, Any]) -> dict[str, Any]:
        jid = str(job["job_id"])
        jtype = str(job.get("job_type") or "").strip().lower()
        host = self.hosts[str(slot["host"])]
        gpu_idx = int(slot["gpu_idx"])
        sid = str(slot["slot_id"])
        stage_root = f"{host.repo_root.rstrip('/')}/glyco_binders/runs/wave15_multivalent_s4lock/cluster_queue/stage/{jid}"
        log_path = f"{stage_root}/run.log"
        exit_file = f"{stage_root}/exit_code.txt"

        if jtype == "af3_validate":
            local_in = _to_local_path(job["input_dir"], local_repo_root=self.local_repo_root, remote_repo_root=self.remote_repo_root)
            remote_in = _to_host_path(job["input_dir"], host_repo_root=host.repo_root, local_repo_root=self.local_repo_root, remote_repo_root=self.remote_repo_root)
            remote_out = _to_host_path(job["output_dir"], host_repo_root=host.repo_root, local_repo_root=self.local_repo_root, remote_repo_root=self.remote_repo_root)
            val_out = f"{remote_out.rstrip('/')}/val_af3"
            _rsync_push_dir(local_in, ssh_target=host.ssh_target, remote_dir=remote_in, rsync_fn=self.rsync_fn, ssh_fn=self.ssh_fn)

            buckets = ",".join(str(int(b)) for b in (job.get("buckets") or [768, 1024]))
            af3_env = wq.build_af3_work_env(af3_py=Path(host.af3_py), tmpdir=Path(host.tmpdir), base_env={"PATH": "/usr/local/bin:/usr/bin:/bin"})
            cmd_tokens = [
                host.af3_py,
                f"{host.af3_dir.rstrip('/')}/run_alphafold.py",
                f"--input_dir={remote_in}",
                f"--output_dir={val_out}",
                f"--model_dir={host.af3_model_dir}",
                f"--db_dir={host.af3_db_dir}",
                f"--jax_compilation_cache_dir={host.jax_cache_dir}",
                "--run_data_pipeline=false",
                "--resolve_msa_overlaps=false",
                "--force_output_dir=true",
                "--num_recycles=3",
                "--num_diffusion_samples=1",
                f"--buckets={buckets}",
            ]
            cmd_str = " ".join(shlex.quote(c) for c in cmd_tokens)
            af3_bin = str(Path(host.af3_py).parent)
            run_body = (
                f"export CUDA_VISIBLE_DEVICES={gpu_idx} "
                f"PATH={shlex.quote(af3_bin)}:$PATH "
                f"XLA_FLAGS={shlex.quote(af3_env['XLA_FLAGS'])} "
                f"XLA_PYTHON_CLIENT_PREALLOCATE=false "
                f"TMPDIR={shlex.quote(host.tmpdir)}; "
                f"{cmd_str} >> {shlex.quote(log_path)} 2>&1; echo $? > {shlex.quote(exit_file)}"
            )
            launch_cmd = (
                f"mkdir -p {shlex.quote(stage_root)} {shlex.quote(val_out)} {shlex.quote(host.tmpdir)} || exit 1; "
                f"nohup bash -c {shlex.quote(run_body)} </dev/null >/dev/null 2>&1 & echo $!"
            )
            lproc = self.ssh_fn(host.ssh_target, launch_cmd, timeout=25.0)
            if getattr(lproc, "returncode", 1) != 0:
                raise RuntimeError(f"AF3 launch failed on {sid}: {getattr(lproc, 'stderr', '')}")
            pid = int((getattr(lproc, "stdout", "") or "").strip().splitlines()[-1])
            job.update(
                {
                    "status": "running",
                    "assigned_slot": sid,
                    "host": host.name,
                    "gpu_idx": gpu_idx,
                    "remote_pid": pid,
                    "wrapper_pid": pid,
                    "remote_out_dir": remote_out,
                    "remote_log": log_path,
                    "remote_exit_file": exit_file,
                    "started_utc": utc_now_str(self.clock_fn()),
                }
            )
            return job

        if jtype == "rfd4":
            local_in = _to_local_path(job["input_dir"], local_repo_root=self.local_repo_root, remote_repo_root=self.remote_repo_root)
            local_stage_in = self.dirs["stage"] / jid / "rfd4_inputs"
            remote_stage_in = f"{stage_root}/rfd4_inputs"
            remote_out = _to_host_path(job["output_dir"], host_repo_root=host.repo_root, local_repo_root=self.local_repo_root, remote_repo_root=self.remote_repo_root)
            # Rewrite /content/rfd4/inputs -> remote_stage_in locally then push
            overrides = wq._rewrite_rfd4_inputs_for_work(job=job, input_dir=local_in, stage_inputs_dir=local_stage_in)
            for p in local_stage_in.glob("*"):
                if p.is_file() and p.suffix.lower() in (".yaml", ".yml", ".json"):
                    p.write_text(p.read_text(encoding="utf-8").replace(str(local_stage_in), remote_stage_in), encoding="utf-8")
            overrides = [o.replace(str(local_stage_in), remote_stage_in) for o in overrides]
            _rsync_push_dir(local_stage_in, ssh_target=host.ssh_target, remote_dir=remote_stage_in, rsync_fn=self.rsync_fn, ssh_fn=self.ssh_fn)

            rfd4_params = dict(job.get("rfd4_params") or {})
            cmd_tokens: list[str] = [host.rfd4_bin]
            if rfd4_params.get("config_name"):
                cmd_tokens.extend(["--config-name", str(rfd4_params["config_name"])])
            has_key = lambda k: any(o.startswith(f"{k}=") or o.startswith(f"+{k}=") or o.startswith(f"++{k}=") for o in overrides)
            if not has_key("out_dir"):
                cmd_tokens.append(f"out_dir={remote_out}")
            bs = int(rfd4_params.get("batch_size") or 4)
            if not has_key("batch_size"):
                cmd_tokens.append(f"batch_size={bs}")
            if rfd4_params.get("num_replicates") is not None and not has_key("num_replicates"):
                cmd_tokens.append(f"num_replicates={int(rfd4_params['num_replicates'])}")
            if rfd4_params.get("seed") is not None and not has_key("seed"):
                cmd_tokens.append(f"seed={int(rfd4_params['seed'])}")
            if not has_key("num_workers"):
                cmd_tokens.append("num_workers=2")
            cmd_tokens.extend(overrides)
            if any("rfd3" in tok.lower() for tok in cmd_tokens):
                raise RuntimeError(f"Permanent RFD3 ban triggered in RFD4 command: {cmd_tokens}")

            cmd_str = " ".join(shlex.quote(c) for c in cmd_tokens)
            run_body = (
                f"cd {shlex.quote(host.rfd4_dir)} && "
                f"export CUDA_VISIBLE_DEVICES={gpu_idx} HF_HOME={shlex.quote(host.hf_home)} "
                f"HF_ENDPOINT=https://hf-mirror.com DATA_PATH={shlex.quote(host.rfd4_data)} "
                f"TMPDIR={shlex.quote(host.tmpdir)}; "
                f"{cmd_str} >> {shlex.quote(log_path)} 2>&1; echo $? > {shlex.quote(exit_file)}"
            )
            launch_cmd = (
                f"mkdir -p {shlex.quote(stage_root)} {shlex.quote(remote_out)} {shlex.quote(host.tmpdir)} || exit 1; "
                f"nohup bash -c {shlex.quote(run_body)} </dev/null >/dev/null 2>&1 & echo $!"
            )
            lproc = self.ssh_fn(host.ssh_target, launch_cmd, timeout=25.0)
            if getattr(lproc, "returncode", 1) != 0:
                raise RuntimeError(f"RFD4 launch failed on {sid}: {getattr(lproc, 'stderr', '')}")
            pid = int((getattr(lproc, "stdout", "") or "").strip().splitlines()[-1])
            job.update(
                {
                    "status": "running",
                    "assigned_slot": sid,
                    "host": host.name,
                    "gpu_idx": gpu_idx,
                    "remote_pid": pid,
                    "wrapper_pid": pid,
                    "remote_out_dir": remote_out,
                    "remote_log": log_path,
                    "remote_exit_file": exit_file,
                    "started_utc": utc_now_str(self.clock_fn()),
                }
            )
            return job

        if jtype == "md":
            # Stage inputs locally under cluster_queue/stage/<jid>/md_work, then push to host
            cfg_path_local, md_work_local, _ = wq.stage_md_work_job(
                job,
                stage_dir=self.dirs["stage"],
                local_root=self.local_repo_root,
                work_root=self.local_repo_root,
            )
            remote_md_work = f"{stage_root}/md_work"
            remote_out = _to_host_path(job["output_dir"], host_repo_root=host.repo_root, local_repo_root=self.local_repo_root, remote_repo_root=self.remote_repo_root)
            _rsync_push_dir(md_work_local, ssh_target=host.ssh_target, remote_dir=remote_md_work, rsync_fn=self.rsync_fn, ssh_fn=self.ssh_fn)
            remote_cfg = f"{remote_md_work}/inputs/md_job_config.json"
            launch_cmd = self._build_remote_md_launch_cmd(
                host=host,
                gpu_idx=gpu_idx,
                job_id=jid,
                md_work=remote_md_work,
                out_dir=remote_out,
                cfg_path=remote_cfg,
                log_path=log_path,
                exit_file=exit_file,
            )
            lproc = self.ssh_fn(host.ssh_target, launch_cmd, timeout=25.0)
            if getattr(lproc, "returncode", 1) != 0:
                raise RuntimeError(f"MD launch failed on {sid}: {getattr(lproc, 'stderr', '')}")
            pid = int((getattr(lproc, "stdout", "") or "").strip().splitlines()[-1])
            job.update(
                {
                    "status": "running",
                    "assigned_slot": sid,
                    "host": host.name,
                    "gpu_idx": gpu_idx,
                    "remote_pid": pid,
                    "wrapper_pid": pid,
                    "remote_out_dir": remote_out,
                    "remote_md_work": remote_md_work,
                    "remote_log": log_path,
                    "remote_exit_file": exit_file,
                    "started_utc": utc_now_str(self.clock_fn()),
                }
            )
            return job

        raise ValueError(f"Unsupported job_type {jtype!r} for {jid}")

    def _dispatch_pending_jobs(self, slots_by_id: dict[str, dict[str, Any]]) -> None:
        qs = wq.list_queue_state(self.queue_dir)
        occupied_slots = _slot_ids_for_running_jobs(qs["running"])
        for osid in occupied_slots:
            if osid in slots_by_id:
                slots_by_id[osid]["free"] = False
                slots_by_id[osid]["dispatch_eligible"] = False

        for job in qs["pending"]:
            jid = str(job["job_id"])
            sid = select_slot_for_job(
                job,
                slots_by_id,
                token_limit_4090=self.token_limit_4090,
                occupied_slots=occupied_slots,
            )
            if sid is None:
                continue
            # Claim slot immediately before launching so at most 1 job can EVER be
            # assigned to a (host, gpu_idx) within a single tick, even on launch failure/timeout.
            occupied_slots.add(sid)
            slots_by_id[sid]["free"] = False
            slots_by_id[sid]["dispatch_eligible"] = False

            if self.dry_run:
                LOGGER.info("[dry-run] Would dispatch %s (%s) -> %s", jid, job.get("job_type"), sid)
                continue

            pend_p = self.dirs["pending"] / f"{jid}.json"
            run_p = self.dirs["running"] / f"{jid}.json"
            if not pend_p.exists():
                continue
            os.replace(pend_p, run_p)
            job_data = json.loads(run_p.read_text(encoding="utf-8"))
            job_data["assigned_slot"] = sid
            job_data["host"] = str(slots_by_id[sid]["host"])
            job_data["gpu_idx"] = int(slots_by_id[sid]["gpu_idx"])
            _atomic_write_json(run_p, job_data)
            try:
                updated = self._launch_job_on_slot(job_data, slots_by_id[sid])
            except Exception as exc:
                LOGGER.exception("Failed launching %s on %s: %s", jid, sid, exc)
                job_data["status"] = "failed"
                job_data["last_error"] = str(exc)
                _atomic_write_json(run_p, job_data)
                os.replace(run_p, self.dirs["failed"] / f"{jid}.json")
                slots_by_id[sid]["reason"] = f"launch_error:{jid}"
                self.emit_event("JOB_FAILED", job_id=jid, job_type=job_data.get("job_type"), slot=sid, error=str(exc))
                continue

            _atomic_write_json(run_p, updated)
            slots_by_id[sid]["reason"] = f"busy_job:{jid}"
            self.emit_event(
                "JOB_STARTED",
                job_id=jid,
                job_type=updated.get("job_type"),
                slot=sid,
                host=updated.get("host"),
                remote_pid=updated.get("remote_pid"),
                priority_score=updated.get("priority_score"),
            )

    def write_status(
        self,
        *,
        hosts_status: Mapping[str, Mapping[str, Any]],
        slots_by_id: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Any]:
        qs = wq.list_queue_state(self.queue_dir)
        running_summary = [
            {
                "job_id": j.get("job_id"),
                "job_type": j.get("job_type"),
                "assigned_slot": j.get("assigned_slot"),
                "host": j.get("host"),
                "gpu_idx": j.get("gpu_idx"),
                "remote_pid": j.get("remote_pid"),
                "wrapper_pid": j.get("wrapper_pid"),
                "adopted": bool(j.get("adopted", False)),
                "contested": bool(j.get("contested", False)),
                "priority_score": j.get("priority_score"),
                "md_progress": j.get("md_progress"),
            }
            for j in qs["running"]
        ]
        clean_hosts = {
            h: {k: v for k, v in info.items() if k != "ps_map"}
            for h, info in hosts_status.items()
        }
        payload = {
            "updated_utc": utc_now_str(self.clock_fn()),
            "scheduler_pid": os.getpid(),
            "queue_dir": str(self.queue_dir),
            "poll_interval_s": self.poll_interval_s,
            "hosts": clean_hosts,
            "reserved_gpus": dict(self._reserved_info),
            "slots": dict(slots_by_id),
            "running_jobs": running_summary,
            "queue_counts": {
                "pending": len(qs["pending"]),
                "running": len(qs["running"]),
                "done": len(qs["done"]),
                "failed": len(qs["failed"]),
            },
            "next_pending_job_id": qs["pending"][0]["job_id"] if qs["pending"] else None,
        }
        _atomic_write_json(self.status_json, payload)
        return payload

    def build_shared_queue_snapshot(
        self,
        queue_state: Mapping[str, Sequence[Mapping[str, Any]]],
        *,
        updated_at: str | None = None,
    ) -> dict[str, Any]:
        """Build a compact, zero-secret shared-queue JSON snapshot for `cloud:/data/shared_gpu_queue/`."""
        ts_str = updated_at or utc_now_str(self.clock_fn())
        running_items = [
            {
                "job": str(j.get("job_id") or ""),
                "project": str(j.get("project") or self.shared_queue_project),
                "type": str(j.get("job_type") or ""),
                "priority": j.get("priority_score") if j.get("priority_score") is not None else j.get("priority"),
                "slot": j.get("assigned_slot"),
            }
            for j in queue_state.get("running", ())
        ]
        pending_items = [
            {
                "job": str(j.get("job_id") or ""),
                "project": str(j.get("project") or self.shared_queue_project),
                "type": str(j.get("job_type") or ""),
                "priority": j.get("priority_score") if j.get("priority_score") is not None else j.get("priority"),
            }
            for j in queue_state.get("pending", ())
        ]
        return {
            "user": self.shared_queue_user,
            "project": self.shared_queue_project,
            "updated_at": ts_str,
            "running": running_items,
            "pending": pending_items,
        }

    def publish_shared_queue_snapshot(self, queue_state: Mapping[str, Sequence[Mapping[str, Any]]]) -> bool:
        """Publish compact world-readable (`chmod 644`) queue snapshot to `cloud` on change or interval."""
        if self.dry_run or not self.shared_queue_remote_path:
            return False
        cloud_host = self.hosts.get("cloud")
        if cloud_host is None:
            return False

        now = self.clock_fn()
        snap = self.build_shared_queue_snapshot(queue_state, updated_at=utc_now_str(now))
        state_sig = json.dumps(
            {"running": snap["running"], "pending": snap["pending"]},
            sort_keys=True,
            separators=(",", ":"),
        )
        if (
            self._last_shared_queue_pub_ts is not None
            and state_sig == self._last_shared_queue_sig
            and (now - self._last_shared_queue_pub_ts) < self.shared_queue_publish_interval_s
        ):
            return False

        payload_str = json.dumps(snap, separators=(",", ":"))
        remote_path = str(self.shared_queue_remote_path)
        remote_dir = str(Path(remote_path).parent)
        tmp_path = f"{remote_dir}/.{Path(remote_path).name}.tmp.$$"
        remote_cmd = (
            f"mkdir -p {shlex.quote(remote_dir)} 2>/dev/null || true; "
            f"printf '%s\\n' {shlex.quote(payload_str)} > {shlex.quote(tmp_path)} && "
            f"chmod 644 {shlex.quote(tmp_path)} && "
            f"mv -f {shlex.quote(tmp_path)} {shlex.quote(remote_path)}"
        )
        try:
            proc = self.ssh_fn(cloud_host.ssh_target, remote_cmd, timeout=15.0)
        except Exception as exc:
            LOGGER.warning("Shared queue snapshot publish failed: %s", exc)
            return False
        if getattr(proc, "returncode", 1) != 0:
            err = (getattr(proc, "stderr", "") or getattr(proc, "stdout", "") or "ssh_nonzero").strip()
            LOGGER.warning("Shared queue snapshot publish returned rc!=0: %s", err)
            return False

        self._last_shared_queue_sig = state_sig
        self._last_shared_queue_pub_ts = now
        return True

    def step_once(self) -> dict[str, Any]:
        qs_before = wq.list_queue_state(self.queue_dir)
        if qs_before["pending"] or qs_before["running"]:
            self._was_active = True

        hosts_status, slots_by_id = self._probe_all_hosts(qs_before["running"])
        any_finished = self._reconcile_running_jobs(hosts_status, slots_by_id)

        if any_finished:
            qs_mid = wq.list_queue_state(self.queue_dir)
            hosts_status, slots_by_id = self._probe_all_hosts(qs_mid["running"])

        self._migrate_contested_md_jobs(slots_by_id)
        self._dispatch_pending_jobs(slots_by_id)

        qs_after = wq.list_queue_state(self.queue_dir)
        is_drained = len(qs_after["pending"]) == 0 and len(qs_after["running"]) == 0
        if self._was_active and is_drained:
            self._was_active = False
            self.emit_event(
                "QUEUE_DRAINED",
                done=len(qs_after["done"]),
                failed=len(qs_after["failed"]),
            )

        self.publish_shared_queue_snapshot(qs_after)
        return self.write_status(hosts_status=hosts_status, slots_by_id=slots_by_id)

    def run_forever(self, *, once: bool = False, max_cycles: int | None = None) -> dict[str, Any]:
        prev_term = signal.getsignal(signal.SIGTERM)
        prev_int = signal.getsignal(signal.SIGINT)

        def _on_sig(_signum: int, _frame: Any) -> None:
            self.stop_requested = True

        signal.signal(signal.SIGTERM, _on_sig)
        signal.signal(signal.SIGINT, _on_sig)
        cycles = 0
        last_st: dict[str, Any] = {}
        try:
            while not self.stop_requested:
                last_st = self.step_once()
                cycles += 1
                if once or (max_cycles is not None and cycles >= max_cycles):
                    break
                if self.stop_requested:
                    break
                self.sleep_fn(self.poll_interval_s)
        finally:
            signal.signal(signal.SIGTERM, prev_term)
            signal.signal(signal.SIGINT, prev_int)
        return last_st


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Unified Smart GPU Cluster Scheduler (work:0 + cloud:0..3).")
    ap.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    ap.add_argument("--status-json", type=Path, default=DEFAULT_STATUS_JSON)
    ap.add_argument("--events-jsonl", type=Path, default=DEFAULT_EVENTS_JSONL)
    ap.add_argument("--adopt-config", type=Path, default=None, help="Optional JSON file of live jobs to adopt on start.")
    ap.add_argument("--poll-interval-s", type=float, default=DEFAULT_POLL_INTERVAL_S)
    ap.add_argument("--capability-refresh-s", type=float, default=DEFAULT_CAPABILITY_REFRESH_S)
    ap.add_argument("--gpu-util-threshold", type=float, default=DEFAULT_GPU_UTIL_THRESHOLD)
    ap.add_argument("--foreign-vram-mib", type=float, default=DEFAULT_FOREIGN_VRAM_MIB)
    ap.add_argument("--migration-exit-timeout-s", type=float, default=DEFAULT_MIGRATION_EXIT_TIMEOUT_S)
    ap.add_argument("--token-limit-4090", type=int, default=DEFAULT_TOKEN_LIMIT_4090)
    ap.add_argument("--no-sync-outputs", action="store_true")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--max-cycles", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )
    logging.Formatter.converter = time.gmtime
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    sched = GPUClusterScheduler(
        queue_dir=args.queue_dir,
        status_json=args.status_json,
        events_jsonl=args.events_jsonl,
        poll_interval_s=args.poll_interval_s,
        capability_refresh_s=args.capability_refresh_s,
        gpu_util_threshold=args.gpu_util_threshold,
        foreign_vram_mib=args.foreign_vram_mib,
        migration_exit_timeout_s=args.migration_exit_timeout_s,
        token_limit_4090=args.token_limit_4090,
        sync_outputs_on_done=not args.no_sync_outputs,
        dry_run=args.dry_run,
    )
    if args.adopt_config is not None and args.adopt_config.exists():
        raw = json.loads(args.adopt_config.read_text(encoding="utf-8"))
        jobs = raw if isinstance(raw, list) else raw.get("jobs", [])
        adopted = sched.adopt_jobs(jobs)
        if adopted:
            LOGGER.info("Adopted %d live jobs from %s: %s", len(adopted), args.adopt_config, adopted)

    st = sched.run_forever(once=args.once, max_cycles=args.max_cycles)
    if args.once:
        print(json.dumps(st, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
