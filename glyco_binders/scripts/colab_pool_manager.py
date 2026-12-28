#!/usr/bin/env python3
"""Persistent Keep-Warm Colab GPU Pool Manager (`af3_validate`, `af3h`, `md`).

Maintains persistent named Google Colab VM slots (e.g. `w15-slot1`, `w15-slot2`)
across consecutive queued jobs WITHOUT calling `colab stop` between jobs:
  - Strict No-Empty-Allocation Guard: NEVER calls `colab new` when `pending/`
    has no compatible claimable job ready to start immediately.
  - Priority Queue (`high` > `normal` > `backfill`, FIFO tie-break): claims
    higher-priority jobs first while letting idle warm VMs soak up backfill.
  - VRAM-Tier Routing (`G4` MD flagship, `A100/L4/T4` AF3, ZERO `H100`):
      * `job_type == "md"` -> `G4,A100,L4` (NEVER `T4`, NEVER `H100`).
      * `af3_validate` / `af3h` -> `A100,L4,T4` (NEVER `G4` `sm_120` — incompatible with
        AF3 3.0.1 `jaxlib==0.4.34` / `jax-triton==0.2.0` — and NEVER `H100`),
        automatically removing `T4` whenever `max_tokens > 1024`, and keeping
        huge `full994` / `>1400`-token AF3 jobs strictly on `>= 40 GB` (`A100`).
  - One-Time Warmup per Live VM:
      * AF3/AF3H warmup populates `/content/af3_models/af3.bin`, `/content/af3_env`,
        and `/content/jax_cache` (symlinked to `/tmp/jax_cache_<GPU_TAG>`) ONCE
        and stamps `/content/.warm_af3_ready`.
      * MD warmup populates `/content/openmm_cuda_env` ONCE and stamps
        `/content/.warm_md_ready`.
      * Supports dual-warm on `A100`/`L4` VMs transitioning between AF3 and MD.
      * Subsequent jobs on the same live VM skip setup/unpacking completely.
  - Native `colab exec` / `colab upload` (<= 16 MiB chunked) / `colab download`
    transport ONLY (zero `colab ssh` calls), with detached background job
    launch and non-blocking per-tick status/log polling.
  - Dead-VM / 24h timeout detection via `colab sessions` + health checks:
    safely requeues interrupted `running/` jobs and allocates fresh slots.
  - Keep-Alive Default ("PI Time > CUs"): `--auto-stop-on-idle` defaults to
    `False` (`keep_alive=True` indefinitely for live VMs). Live VMs NEVER get
    auto-stopped while idle unless `--auto-stop-on-idle` is explicitly enabled,
    `--stop-vms-on-exit` is passed, manual `stop-slot` is invoked, or Colab
    drops/recycles a dead VM. When any live VM stays idle `> 120s`, status JSON
    flags `idle_needs_work = True` + `needs_work_slots` so the Watcher wakes
    Main to feed `backfill` or priority work.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import logging
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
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

import colab_af3h_worker as af3w  # noqa: E402
import colab_md_worker as mdw  # noqa: E402
import colab_rfd4_worker as rfd4w  # noqa: E402
import run_wave11_colab_af3h as af3h  # noqa: E402
import run_wave11_optionC_colab as optc  # noqa: E402

LOGGER = logging.getLogger("colab_pool_manager")

DEFAULT_COLAB_BIN = Path(shutil.which("colab") or (Path.home() / ".local" / "bin" / "colab"))
DEFAULT_COLAB_CONFIG = Path.home() / ".config" / "colab-cli" / "sessions.json"
DEFAULT_QUEUE_DIR = REPO_ROOT / "glyco_binders" / "runs" / "colab_pool_queue"
DEFAULT_STATUS_JSON = REPO_ROOT / "glyco_binders" / "logs" / "colab_pool_status.json"
DEFAULT_CU_LEDGER_JSON = REPO_ROOT / "glyco_binders" / "logs" / "colab_cu_ledger.json"
DEFAULT_MAX_RETRIES = 3
DEFAULT_MAX_INFRA_ATTEMPTS = 10
DEFAULT_STARTUP_INFRA_WINDOW_S = 120.0
DEFAULT_SLOT_PREFIX = "w15-slot"
DEFAULT_MAX_VMS = 8
DEFAULT_MAX_SLOTS = DEFAULT_MAX_VMS
DEFAULT_PROBE_CAP_SLOTS = 8
DEFAULT_IDLE_GRACE_MIN = 3.0
DEFAULT_IDLE_ALERT_S = 120.0
DEFAULT_POLL_INTERVAL_S = 20.0
DEFAULT_ALLOC_BASE_BACKOFF_S = 15.0
DEFAULT_ALLOC_MAX_BACKOFF_S = 300.0
DEFAULT_PROBE_BACKOFF_S = 300.0
DEFAULT_ACCOUNT_CAP_REPROBE_S = 1800.0
DEFAULT_UPGRADE_WINDOW_S = 60.0
DEFAULT_UPGRADE_RETRY_COOLDOWN_S = 300.0
DEFAULT_H100_G4_PROBE_INTERVAL_S = 180.0
DEFAULT_H100_G4_SHORTAGE_COOLDOWN_S = 300.0
DEFAULT_H100_G4_PROVEN_TTL_S = 120.0
DEFAULT_MAX_CONSEC_HEALTH_ERRORS = 4
DEFAULT_CHUNK_MB = af3h.DEFAULT_AF3_CHUNK_MB
DEFAULT_CHUNK_BYTES = DEFAULT_CHUNK_MB * 1024 * 1024
DEFAULT_DOWNLOAD_CHUNK_MB = 12
DEFAULT_DOWNLOAD_CHUNK_BYTES = DEFAULT_DOWNLOAD_CHUNK_MB * 1024 * 1024
DEFAULT_PARALLEL_ALLOC = True
DEFAULT_ALLOC_STAGGER_S = 0.5
DEFAULT_THROTTLE_WORKERS = 2
DEFAULT_THROTTLE_STAGGER_S = 2.0
DEFAULT_THROTTLE_COOLDOWN_S = 300.0
DEFAULT_DAILY_CU_TARGET: float = 400.0
DEFAULT_MAX_G4: int = 1
DEFAULT_MAX_A100: int = 1
DEFAULT_UPGRADE_FLAG_FILENAME: str = "upgrade_at_cap.flag"
LEGACY_UPGRADE_FLAG_FILENAME: str = "upgrade_lower_tiers.flag"
MAX_SPEED_ENV_VAR: str = "COLAB_MAX_SPEED"
DEFAULT_MAX_SPEED_FLAG_FILENAME: str = "max_speed.flag"

BANNED_ALLOC_GPUS: frozenset[str] = frozenset({"H100"})
# Default mode (2026-12-03 PI directive, 4x RTX 4090 cloud node online):
# Colab allocates ONLY G4 (96 GB MD) and A100 (40 GB large-VRAM AF3/RFD4); L4, T4, and H100 are excluded.
# MAX SPEED mode (explicit --max-speed, COLAB_MAX_SPEED=1, or max_speed.flag / pool_state override)
# adds L4 back into the waterfall (G4 -> A100 -> L4), still excluding T4 & H100.
DEFAULT_ALLOC_GPUS_SET: frozenset[str] = frozenset({"G4", "A100"})
MAX_SPEED_ALLOC_GPUS_SET: frozenset[str] = frozenset({"G4", "A100", "L4"})
# Blackwell G4 (sm_120) crashes AF3 3.0.1 (jax-triton computeCapability assertion + jaxlib 0.4.34 LLVM bf16->f16 abort),
# so G4 is dedicated strictly to OpenMM >= 8.4 MD (`MD_ALLOWED_GPUS`) and excluded from AF3/AF3H (`AF3_ALLOWED_GPUS`),
# while A100 is also allowed in `MD_ALLOWED_GPUS` as explicit fallback (`["G4", "A100"]`) when G4 is busy.
AF3_ALLOWED_GPUS: frozenset[str] = frozenset({"A100", "L4", "T4"})
AF3_DEFAULT_WATERFALL: tuple[str, ...] = ("A100", "L4", "T4")
AF3_NO_T4_WATERFALL: tuple[str, ...] = ("A100", "L4")
AF3_HIGH_VRAM_WATERFALL: tuple[str, ...] = ("A100",)
EXPAND_WATERFALL: tuple[str, ...] = ("G4", "A100", "L4", "T4")
MD_DEFAULT_WATERFALL: tuple[str, ...] = ("G4",)
MD_STRICT_WATERFALL: tuple[str, ...] = MD_DEFAULT_WATERFALL
MD_ALLOWED_GPUS: frozenset[str] = frozenset({"G4", "A100"})
HIGH_END_MD_GPUS: frozenset[str] = MD_ALLOWED_GPUS
HIGH_VRAM_AF3_GPUS: frozenset[str] = frozenset({"A100"})
RFD4_ALLOWED_GPUS: frozenset[str] = frozenset({"G4", "A100", "L4"})
RFD4_DEFAULT_WATERFALL: tuple[str, ...] = ("L4", "A100")
# Verified Colab CU burn rates: G4 (RTX PRO 6000 96GB ~6.7-10 CU/hr, fastest MD ns/CU), A100 (~7-13 CU/hr);
# L4 (~2.4 CU/hr) & T4 (~1.2 CU/hr) are lower-tier GPUs. H100 (~18 CU/hr) is disabled (G4-first policy).
HIGH_BURN_GPU_TIERS: tuple[str, ...] = ("G4", "A100")
HIGH_BURN_GPU_SET: frozenset[str] = frozenset(HIGH_BURN_GPU_TIERS)
FLAGSHIP_GPU_SET: frozenset[str] = frozenset({"G4", "A100"})
OPPORTUNISTIC_G4_TIERS: tuple[str, ...] = ("G4",)
OPPORTUNISTIC_G4_SET: frozenset[str] = frozenset(OPPORTUNISTIC_G4_TIERS)
OPPORTUNISTIC_H100_G4_TIERS: tuple[str, ...] = OPPORTUNISTIC_G4_TIERS
OPPORTUNISTIC_H100_G4_SET: frozenset[str] = OPPORTUNISTIC_G4_SET
LOWER_TIER_GPUS: frozenset[str] = frozenset({"L4", "T4"})
DEFAULT_ALLOC_GPU_TIERS: tuple[str, ...] = ("G4", "A100")
MAX_SPEED_ALLOC_GPU_TIERS: tuple[str, ...] = ("G4", "A100", "L4")
ALLOWED_GPU_TIERS: frozenset[str] = frozenset({"G4", "A100", "L4", "T4"})
GPU_CAPABILITY_ORDER: dict[str, int] = {"T4": 1, "L4": 2, "A100": 3, "G4": 4}
GPU_VRAM_GB_BY_TIER: dict[str, float] = {
    "A100": 40.0,
    "G4": 96.0,
    "L4": 24.0,
    "T4": 16.0,
}

WARM_AF3_MARKER = "/content/.warm_af3_ready"
WARM_MD_MARKER = "/content/.warm_md_ready"
WARM_RFD4_MARKER = str(rfd4w.WARM_RFD4_MARKER)
REMOTE_POOL_TOOLS_DIR = "/content/pool_tools"
REMOTE_POOL_JOBS_DIR = "/content/pool_jobs"
REMOTE_RCLONE_BIN = str(af3w.DEFAULT_RCLONE_BIN)
REMOTE_RCLONE_CONF = str(af3w.DEFAULT_RCLONE_CONF)
REMOTE_RCLONE_NOOP_CONF = "/tmp/.rclone_job_noop.conf"
REMOTE_AF3_ENV_DIR = str(af3w.DEFAULT_CANONICAL_AF3_ENV)
REMOTE_AF3_MODELS_DIR = "/content/af3_models"
REMOTE_AF3_DIR = "/content/alphafold3"
REMOTE_JAX_CACHE_DIR = str(af3w.DEFAULT_GDRIVE_JAX_CACHE_DIR)
REMOTE_OPENMM_ENV_DIR = str(mdw.DEFAULT_CANONICAL_OPENMM_ENV)
REMOTE_RFD4_CACHE_DIR = str(rfd4w.DEFAULT_RFD4_CACHE_DIR)
REMOTE_RFD4_ENV_DIR = str(rfd4w.DEFAULT_CANONICAL_RFD4_ENV)

PRIORITY_TIER_SCORES: dict[str, int] = {
    "high": 300,
    "normal": 200,
    "backfill": 100,
}
_PRIORITY_ALIASES: dict[str, str] = {
    "high": "high",
    "urgent": "high",
    "critical": "high",
    "normal": "normal",
    "medium": "normal",
    "default": "normal",
    "backfill": "backfill",
    "low": "backfill",
}
_JOB_TYPE_ALIASES: dict[str, str] = {
    "af3_validate": "af3_validate",
    "validate": "af3_validate",
    "af3": "af3_validate",
    "af3h": "af3h",
    "af3_hall": "af3h",
    "md": "md",
    "md_100ns": "md",
    "explicit_md": "md",
    "wave12_filter": "md",
    "wave15_complex": "md",
    "rfd4": "rfd4",
    "rfd4_proteina": "rfd4",
    "rfd4_generate": "rfd4",
}

_SESSION_LINE_RE = re.compile(
    r"^\[([^\]]+)\]\s+(\S+)\s+\|\s+Hardware:\s*(\S+)"
    r"(?:\s+\|\s+Shape:\s*([^|]+?))?"
    r"(?:\s+\|\s+Variant:\s*(\S+))?"
    r"(?:\s+\|\s+Status:\s*(.+))?$"
)


def utc_now_str(ts: float | None = None) -> str:
    """Return ISO-8601 UTC timestamp string (`YYYY-MM-DDTHH:MM:SSZ`)."""
    dt = datetime.fromtimestamp(time.time() if ts is None else float(ts), tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


_ACTIVE_POPUP_PROCS: list[Any] = []


def detect_desktop_display_env(base_env: Mapping[str, str] | None = None) -> dict[str, str] | None:
    """Return environment dict with `DISPLAY` or `WAYLAND_DISPLAY` for <CONTROL_HOST> popups, or None if headless."""
    explicit_env = base_env is not None
    env = dict(os.environ if base_env is None else base_env)
    has_display = bool((env.get("DISPLAY") or "").strip())
    has_wayland = bool((env.get("WAYLAND_DISPLAY") or "").strip())
    uid = os.getuid() if hasattr(os, "getuid") else 1000
    if not has_display and not has_wayland:
        if explicit_env:
            return None
        if Path("/tmp/.X11-unix/X0").exists():
            env["DISPLAY"] = ":0"
            has_display = True
        if Path(f"/run/user/{uid}/wayland-0").exists():
            env["WAYLAND_DISPLAY"] = "wayland-0"
            has_wayland = True
        if not has_display and not has_wayland:
            return None
    if not (env.get("DBUS_SESSION_BUS_ADDRESS") or "").strip():
        bus = Path(f"/run/user/{uid}/bus")
        if bus.exists():
            env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={bus}"
    if not (env.get("XAUTHORITY") or "").strip():
        run_user_dir = Path(f"/run/user/{uid}")
        if run_user_dir.exists():
            for cand in sorted(run_user_dir.glob(".mutter-Xwaylandauth.*")):
                env["XAUTHORITY"] = str(cand)
                break
        if not (env.get("XAUTHORITY") or "").strip():
            xauth = Path.home() / ".Xauthority"
            if xauth.exists():
                env["XAUTHORITY"] = str(xauth)
    return env


def launch_desktop_popup(
    title: str,
    text: str,
    *,
    env: Mapping[str, str] | None = None,
    popen_fn: Callable[..., Any] | None = None,
    which_fn: Callable[[str], str | None] | None = None,
) -> bool:
    """Launch a non-blocking <CONTROL_HOST> desktop popup (`zenity` -> `tkinter` -> `xmessage` -> `notify-send`)."""
    _ACTIVE_POPUP_PROCS[:] = [p for p in _ACTIVE_POPUP_PROCS if getattr(p, "poll", lambda: 0)() is None]
    pop_env = detect_desktop_display_env(env)
    if pop_env is None:
        LOGGER.debug("Skipping desktop popup (no DISPLAY/WAYLAND_DISPLAY detected): %s", title)
        return False

    which = which_fn if which_fn is not None else shutil.which
    cmd: list[str] | None = None
    zenity_bin = which("zenity")
    if zenity_bin:
        cmd = [zenity_bin, "--info", "--no-wrap", "--no-markup", f"--title={title}", f"--text={text}"]
    elif importlib.util.find_spec("tkinter") is not None:
        tk_code = (
            "import sys, tkinter as tk; from tkinter import messagebox; "
            "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
            "messagebox.showinfo(sys.argv[1], sys.argv[2]); r.destroy()"
        )
        cmd = [sys.executable, "-c", tk_code, title, text]
    else:
        xmsg_bin = which("xmessage")
        ns_bin = which("notify-send")
        if xmsg_bin and (pop_env.get("DISPLAY") or "").strip():
            cmd = [xmsg_bin, "-center", f"{title}\n\n{text}"]
        elif ns_bin:
            cmd = [ns_bin, title, text]

    if not cmd:
        LOGGER.debug("Skipping desktop popup (no zenity/tkinter/xmessage/notify-send available): %s", title)
        return False

    launcher = popen_fn if popen_fn is not None else subprocess.Popen
    try:
        proc = launcher(
            cmd,
            env=pop_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
        )
        if proc is not None and hasattr(proc, "poll"):
            _ACTIVE_POPUP_PROCS.append(proc)
        return True
    except Exception as exc:
        LOGGER.warning("Non-fatal desktop popup launch failure (%s): %s", cmd[0], exc)
        return False


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Pure Queue Schema, Priority, & VRAM-Tier Routing Helpers
# ---------------------------------------------------------------------------
def normalize_job_type(job_type: str) -> str:
    """Normalize job type alias into canonical `'af3_validate'`, `'af3h'`, or `'md'`."""
    key = str(job_type or "").strip().lower()
    if key not in _JOB_TYPE_ALIASES:
        raise ValueError(
            f"Unsupported job_type {job_type!r}; expected one of {sorted(set(_JOB_TYPE_ALIASES.values()))}"
        )
    return _JOB_TYPE_ALIASES[key]


def normalize_priority(priority: str | int | float | None) -> tuple[str, int]:
    """Normalize priority into `(tier_label, numeric_score)` with `high (300) > normal (200) > backfill (100)`."""
    if priority is None:
        return "normal", PRIORITY_TIER_SCORES["normal"]
    if isinstance(priority, (int, float)) and not isinstance(priority, bool):
        score = int(priority)
        if score >= 250:
            return "high", score
        if score >= 150:
            return "normal", score
        return "backfill", score
    raw = str(priority).strip()
    if not raw:
        return "normal", PRIORITY_TIER_SCORES["normal"]
    low = raw.lower()
    if low in _PRIORITY_ALIASES:
        lbl = _PRIORITY_ALIASES[low]
        return lbl, PRIORITY_TIER_SCORES[lbl]
    if re.fullmatch(r"-?\d+", raw):
        return normalize_priority(int(raw))
    raise ValueError(f"Unsupported priority {priority!r}; expected high, normal, backfill, or integer")


def normalize_gpu_tier(name_or_tier: str | None) -> str:
    """Normalize Colab hardware label or `nvidia-smi` GPU name into `G4`, `A100`, `L4`, `T4`, or `UNKNOWN` (H100 ignored)."""
    up = str(name_or_tier or "").strip().upper()
    if not up:
        return "UNKNOWN"
    for tier in ("A100", "G4", "T4"):
        if re.search(rf"(?<![A-Z0-9]){tier}(?![A-Z0-9])", up) or f"_{tier}_" in f"_{up}_" or tier in up:
            return tier
    if "PRO 6000" in up or "PRO_6000" in up or "BLACKWELL" in up:
        return "G4"
    if "L4" in up and "L40" not in up:
        return "L4"
    if up in ALLOWED_GPU_TIERS:
        return up
    return "UNKNOWN"


def _requires_high_vram_af3(job: Mapping[str, Any]) -> bool:
    """Return True iff an AF3/AF3H job requires >= 40 GB VRAM (`G4`/`A100`), excluding `T4` and `L4`."""
    jtype = normalize_job_type(str(job.get("job_type", "")))
    if jtype not in ("af3_validate", "af3h"):
        return False
    max_tokens = int(job.get("max_tokens") or 0)
    if max_tokens > 1400:
        return True
    jid = str(job.get("job_id") or "").lower()
    in_dir = str(job.get("input_dir") or "").lower()
    cfg_j = str(job.get("config_json") or "").lower()
    is_full994 = any("full994" in s for s in (jid, in_dir, cfg_j))
    return is_full994 and (max_tokens == 0 or max_tokens > 1024)


def effective_gpu_waterfall(
    job: Mapping[str, Any],
    *,
    default_af3_order: Sequence[str] = AF3_DEFAULT_WATERFALL,
    default_md_order: Sequence[str] = MD_DEFAULT_WATERFALL,
    default_rfd4_order: Sequence[str] = RFD4_DEFAULT_WATERFALL,
    prefer_default_when_implicit: bool = False,
) -> list[str]:
    """Return ordered allowed Colab GPU tiers (`MD: G4`; `RFD4: L4,A100[,G4]`; `AF3/AF3H: A100,L4,T4` excluding `G4` & `H100`)."""
    jtype = normalize_job_type(str(job.get("job_type", "")))
    raw_spec = job.get("gpu_waterfall")
    use_raw = bool(raw_spec) and (_job_has_explicit_waterfall(job) or not prefer_default_when_implicit)
    if use_raw:
        raw_list = raw_spec.split(",") if isinstance(raw_spec, str) else list(raw_spec)
        tiers: list[str] = []
        for item in raw_list:
            g = str(item).strip().upper()
            if not g or g in BANNED_ALLOC_GPUS:
                continue
            if g not in ALLOWED_GPU_TIERS:
                raise ValueError(f"Unsupported GPU tier {g!r} in gpu_waterfall")
            if g not in tiers:
                tiers.append(g)
    elif jtype == "md":
        tiers = [str(g).strip().upper() for g in default_md_order if str(g).strip().upper() not in BANNED_ALLOC_GPUS]
    elif jtype == "rfd4":
        tiers = [str(g).strip().upper() for g in default_rfd4_order if str(g).strip().upper() not in BANNED_ALLOC_GPUS]
    else:
        tiers = [str(g).strip().upper() for g in default_af3_order if str(g).strip().upper() not in BANNED_ALLOC_GPUS]

    if jtype == "md":
        if "T4" in tiers:
            raise ValueError(
                f"MD jobs require G4/A100 only (L4/T4/H100 forbidden); invalid gpu_waterfall={tiers}"
            )
        tiers = [g for g in tiers if g in MD_ALLOWED_GPUS]
        if not tiers:
            raise ValueError(
                f"MD jobs require G4/A100 only (L4/T4/H100 forbidden); invalid gpu_waterfall={raw_spec!r}"
            )
        return tiers

    if jtype == "rfd4":
        tiers = [g for g in tiers if g in RFD4_ALLOWED_GPUS]
        if not tiers:
            raise ValueError(
                f"RFD4 jobs require L4/A100 (or G4 if explicitly requested; T4 & H100 excluded); invalid gpu_waterfall={raw_spec!r}"
            )
        return tiers

    tiers = [g for g in tiers if g in AF3_ALLOWED_GPUS]
    max_tokens = int(job.get("max_tokens") or 0)
    if _requires_high_vram_af3(job):
        tiers = [g for g in tiers if g in HIGH_VRAM_AF3_GPUS]
    elif max_tokens > 1024:
        tiers = [g for g in tiers if g != "T4"]
    if not tiers:
        raise ValueError(f"No valid GPU tiers remain for job {job.get('job_id')} (max_tokens={max_tokens})")
    return tiers


def is_job_compatible_with_gpu(
    job: Mapping[str, Any],
    gpu_tier: str,
    *,
    default_af3_order: Sequence[str] | None = None,
) -> bool:
    """Return True iff `gpu_tier` satisfies `job`'s type (`md` -> `G4`; `rfd4` -> `L4/A100/G4`; `af3/af3h` -> `A100/L4/T4`) and VRAM constraints."""
    g = normalize_gpu_tier(gpu_tier)
    if g == "UNKNOWN" or g in BANNED_ALLOC_GPUS:
        return False
    jtype = normalize_job_type(str(job.get("job_type", "")))
    if jtype == "md":
        if g not in MD_ALLOWED_GPUS:
            return False
    elif jtype == "rfd4":
        if g not in RFD4_ALLOWED_GPUS:
            return False
    elif g not in AF3_ALLOWED_GPUS:
        return False
    if _requires_high_vram_af3(job) and g not in HIGH_VRAM_AF3_GPUS:
        return False
    max_tokens = int(job.get("max_tokens") or 0)
    if jtype in ("af3_validate", "af3h") and max_tokens > 1024 and g == "T4":
        return False
    if _job_has_explicit_waterfall(job):
        return g in effective_gpu_waterfall(job)
    eff_af3 = default_af3_order if default_af3_order is not None else AF3_DEFAULT_WATERFALL
    return g in effective_gpu_waterfall(
        job,
        default_af3_order=eff_af3,
        default_md_order=MD_DEFAULT_WATERFALL,
        default_rfd4_order=RFD4_DEFAULT_WATERFALL,
        prefer_default_when_implicit=True,
    )


def sort_pending_jobs(jobs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Sort pending jobs by priority (`high > normal > backfill`), then `created_utc` FIFO, then `job_id`."""
    def _key(j: Mapping[str, Any]) -> tuple[int, str, str]:
        _lbl, p_score = normalize_priority(j.get("priority_score", j.get("priority", "normal")))
        return (-p_score, str(j.get("created_utc") or ""), str(j.get("job_id") or ""))

    return [dict(j) for j in sorted(jobs, key=_key)]


def select_next_job_for_slot(
    pending_jobs: Sequence[Mapping[str, Any]],
    gpu_tier: str,
    *,
    default_af3_order: Sequence[str] | None = None,
) -> dict[str, Any] | None:
    """Select highest-priority pending job compatible with `gpu_tier`, or `None`."""
    for job in sort_pending_jobs(pending_jobs):
        if is_job_compatible_with_gpu(job, gpu_tier, default_af3_order=default_af3_order):
            return job
    return None


def select_allocation_waterfall(
    pending_jobs: Sequence[Mapping[str, Any]],
    active_gpus: Sequence[str],
    *,
    default_af3_order: Sequence[str] = AF3_DEFAULT_WATERFALL,
    default_md_order: Sequence[str] = MD_DEFAULT_WATERFALL,
    default_rfd4_order: Sequence[str] = RFD4_DEFAULT_WATERFALL,
) -> list[str] | None:
    """Choose GPU waterfall for a new slot; return `None` when `pending_jobs` is empty (Strict No-Empty-Allocation Guard)."""
    sorted_jobs = sort_pending_jobs(pending_jobs)
    if not sorted_jobs:
        return None
    def _pref_for(jt: str) -> Sequence[str]:
        if jt == "md":
            return default_md_order
        if jt == "rfd4":
            return default_rfd4_order
        return default_af3_order

    # Prioritize unservable pending jobs (e.g. MD or >1024-token AF3 when only T4/L4 active) to avoid starvation.
    for job in sorted_jobs:
        if not any(is_job_compatible_with_gpu(job, g, default_af3_order=default_af3_order) for g in active_gpus):
            jt = normalize_job_type(str(job["job_type"]))
            wf = effective_gpu_waterfall(
                job,
                default_af3_order=default_af3_order,
                default_md_order=default_md_order,
                default_rfd4_order=default_rfd4_order,
                prefer_default_when_implicit=True,
            )
            return wf if _job_has_explicit_waterfall(job) else _reorder_by_preferred(wf, _pref_for(jt))
    top = sorted_jobs[0]
    jt = normalize_job_type(str(top["job_type"]))
    wf = effective_gpu_waterfall(
        top,
        default_af3_order=default_af3_order,
        default_md_order=default_md_order,
        default_rfd4_order=default_rfd4_order,
        prefer_default_when_implicit=True,
    )
    return wf if _job_has_explicit_waterfall(top) else _reorder_by_preferred(wf, _pref_for(jt))


def _job_has_explicit_waterfall(job: Mapping[str, Any]) -> bool:
    return bool(job.get("explicit_gpu_waterfall"))


def _reorder_by_preferred(tiers: Sequence[str], preferred: Sequence[str]) -> list[str]:
    pref = [str(g).strip().upper() for g in preferred if str(g).strip()]
    tset = set(tiers)
    out = [g for g in pref if g in tset]
    for g in tiers:
        if g not in out:
            out.append(g)
    return out


def parse_gpu_priority_list(spec: str | Sequence[str], *, high_end_only: bool = False) -> list[str]:
    """Parse GPU priority order (`G4,A100,L4,T4` or MD `G4,A100,L4`), stripping `H100` & excluding `T4` when `high_end_only=True`."""
    raw = spec.split(",") if isinstance(spec, str) else list(spec)
    raw_tokens = [str(item).strip().upper() for item in raw if str(item).strip()]
    out: list[str] = []
    for g in raw_tokens:
        if g in BANNED_ALLOC_GPUS:
            continue
        if g not in ALLOWED_GPU_TIERS:
            raise ValueError(f"Unsupported GPU tier {g!r}; allowed: {sorted(ALLOWED_GPU_TIERS)}")
        if high_end_only:
            if g == "T4":
                raise ValueError(f"MD GPU priority requires G4/A100 only (T4 excluded), got {g!r}")
            if g not in MD_ALLOWED_GPUS:
                continue
        if g not in out:
            out.append(g)
    if raw_tokens and not out:
        raise ValueError(f"No allowed GPU tiers remain after filtering banned H100 from {raw_tokens!r}")
    if not out:
        return list(MD_DEFAULT_WATERFALL if high_end_only else AF3_DEFAULT_WATERFALL)
    return out


def fleet_tier_priority_rank(tier: str | None, *, has_flagship: bool = False) -> int:
    """Return allocation sort rank (smaller = higher priority) enforcing sweet-spot `1x G4/A100 + L4` shape."""
    nt = normalize_gpu_tier(tier)
    if has_flagship:
        order = {"G4": 0, "L4": 1, "A100": 2, "T4": 3}
    else:
        order = {"G4": 0, "A100": 1, "L4": 2, "T4": 3}
    return order.get(nt, 99)


def higher_tiers_than(tier: str | None, candidate_tiers: Sequence[str] = EXPAND_WATERFALL) -> list[str]:
    """Return candidate GPU tiers strictly more capable than `tier`, ordered highest-capability first."""
    rank = GPU_CAPABILITY_ORDER.get(normalize_gpu_tier(tier), 0)
    dedup: list[str] = []
    for raw_t in candidate_tiers:
        nt = normalize_gpu_tier(raw_t)
        if nt != "UNKNOWN" and nt not in BANNED_ALLOC_GPUS and GPU_CAPABILITY_ORDER.get(nt, 0) > rank and nt not in dedup:
            dedup.append(nt)
    return sorted(dedup, key=lambda t: (-GPU_CAPABILITY_ORDER.get(t, 0), t))


def parse_max_speed_env(env: Mapping[str, str] | None = None) -> bool:
    """Return True iff `COLAB_MAX_SPEED` is set to a truthy override (`1`, `true`, `yes`, `on`)."""
    src = os.environ if env is None else env
    raw = str(src.get(MAX_SPEED_ENV_VAR) or "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def allowed_alloc_gpus_for_mode(*, max_speed: bool = False) -> frozenset[str]:
    """Return permitted Colab allocation GPU tiers (`{G4, A100}` default; `{G4, A100, L4}` in `MAX SPEED`)."""
    return MAX_SPEED_ALLOC_GPUS_SET if max_speed else DEFAULT_ALLOC_GPUS_SET


def default_alloc_tiers_for_mode(*, max_speed: bool = False) -> tuple[str, ...]:
    """Return ordered default allocation GPU tiers (`G4,A100` default; `G4,A100,L4` in `MAX SPEED`)."""
    return MAX_SPEED_ALLOC_GPU_TIERS if max_speed else DEFAULT_ALLOC_GPU_TIERS


def parse_alloc_gpu_tiers(
    spec: str | Sequence[str] | None,
    *,
    max_speed: bool = False,
) -> list[str]:
    """Parse `--alloc-gpu-tiers` into allocation GPU tiers (`G4,A100` default; `G4,A100,L4` in `MAX SPEED`; `T4`/`H100` excluded)."""
    allowed = allowed_alloc_gpus_for_mode(max_speed=max_speed)
    default_tiers = default_alloc_tiers_for_mode(max_speed=max_speed)
    if spec is None:
        return list(default_tiers)
    if isinstance(spec, str) and not spec.strip():
        return list(default_tiers)
    raw_items = [x.strip() for x in spec.split(",")] if isinstance(spec, str) else [str(x).strip() for x in spec]
    if not any(raw_items):
        return list(default_tiers)
    parsed = parse_gpu_priority_list(raw_items, high_end_only=False)
    filtered = [g for g in parsed if g in allowed]
    if not filtered:
        mode_lbl = (
            "MAX SPEED (G4, A100, L4)"
            if max_speed
            else f"default (G4, A100 only; pass --max-speed or {MAX_SPEED_ENV_VAR}=1 for L4)"
        )
        raise ValueError(f"No allowed allocation GPU tiers remain from {raw_items!r} in {mode_lbl}")
    return filtered


def patch_pending_md_waterfalls(
    queue_dir: Path,
    *,
    target_waterfall: Sequence[str] = MD_DEFAULT_WATERFALL,
) -> list[str]:
    """Upgrade any pending `md` JSONs restricted to `H100`/`A100` (or containing `H100` / missing `G4`/`L4`) to `target_waterfall`."""
    pend_dir = Path(queue_dir) / "pending"
    if not pend_dir.is_dir():
        return []
    patched: list[str] = []
    tgt = [str(g).strip().upper() for g in target_waterfall if str(g).strip().upper() not in BANNED_ALLOC_GPUS]
    if not tgt:
        tgt = list(MD_DEFAULT_WATERFALL)
    for jp in sorted(pend_dir.glob("*.json")):
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        try:
            jtype = normalize_job_type(str(data.get("job_type", "")))
        except Exception:
            continue
        cur = [str(x).strip().upper() for x in (data.get("gpu_waterfall") or [])]
        if jtype == "md":
            if cur != tgt:
                data["gpu_waterfall"] = list(tgt)
                _atomic_write_json(jp, data)
                patched.append(jp.name)
        elif jtype == "rfd4":
            cleaned = [g for g in cur if g in RFD4_ALLOWED_GPUS]
            if cleaned and cleaned != cur:
                data["gpu_waterfall"] = cleaned
                _atomic_write_json(jp, data)
                patched.append(jp.name)
        elif "H100" in cur or "G4" in cur:
            cleaned = [g for g in cur if g in AF3_ALLOWED_GPUS]
            if cleaned and cleaned != cur:
                data["gpu_waterfall"] = cleaned
                _atomic_write_json(jp, data)
                patched.append(jp.name)
    return patched


def update_cu_ledger(
    ledger_path: Path,
    balance_cu: float | None,
    *,
    now_ts: float | None = None,
    local_date: str | None = None,
) -> dict[str, Any]:
    """Record daily starting CU balance in `ledger_path` keyed by local `YYYY-MM-DD` and compute `cu_burned_today`."""
    ts = time.time() if now_ts is None else float(now_ts)
    dt_local = datetime.fromtimestamp(ts).astimezone()
    date_key = local_date or dt_local.strftime("%Y-%m-%d")
    local_iso = dt_local.isoformat(timespec="seconds")
    utc_iso = utc_now_str(ts)
    ledger: dict[str, Any] = {}
    if ledger_path.exists():
        try:
            raw = json.loads(ledger_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                ledger = raw
        except Exception:
            ledger = {}

    entry = dict(ledger.get(date_key) or {})
    if balance_cu is not None:
        bal = round(float(balance_cu), 4)
        start_bal = entry.get("start_balance_cu")
        if start_bal is None:
            start_bal = entry.get("starting_balance_cu")
        if start_bal is None:
            start_bal_f = bal
            entry.setdefault("first_seen_utc", utc_iso)
        else:
            start_bal_f = float(start_bal)
        burned = round(max(0.0, start_bal_f - bal), 2)
        entry.update(
            {
                "date": date_key,
                "start_balance_cu": start_bal_f,
                "starting_balance_cu": start_bal_f,
                "last_balance_cu": bal,
                "latest_balance_cu": bal,
                "cu_burned_today": burned,
                "updated_local": local_iso,
                "updated_utc": utc_iso,
            }
        )
        ledger[date_key] = entry
        _atomic_write_json(ledger_path, ledger)

    eff_start = entry.get("start_balance_cu", entry.get("starting_balance_cu"))
    eff_last = entry.get("last_balance_cu", entry.get("latest_balance_cu"))
    return {
        "ledger_date": date_key,
        "start_balance_cu": eff_start,
        "starting_balance_cu": eff_start,
        "last_balance_cu": eff_last,
        "latest_balance_cu": eff_last,
        "cu_burned_today": entry.get("cu_burned_today"),
    }


# ---------------------------------------------------------------------------
# Queue Directory Operations (Atomic Pending / Running / Done / Failed)
# ---------------------------------------------------------------------------
def queue_subdirs(queue_dir: Path) -> dict[str, Path]:
    """Return canonical paths for queue subdirectories under `queue_dir`."""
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
    """Ensure `pending/`, `running/`, `done/`, `failed/`, `logs/`, and `stage/` exist."""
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
    """Return parsed job lists across `pending`, `running`, `done`, and `failed`."""
    dirs = queue_subdirs(queue_dir)
    return {
        "pending": sort_pending_jobs(_read_jobs_in_dir(dirs["pending"])),
        "running": _read_jobs_in_dir(dirs["running"]),
        "done": _read_jobs_in_dir(dirs["done"]),
        "failed": _read_jobs_in_dir(dirs["failed"]),
    }


def resolve_wave12_md_stages(
    stages_spec: Sequence[str] | str | None,
    *,
    apo_target_glycan_only: bool = False,
) -> list[str]:
    """Resolve and validate `wave12_filter` stages against `mdw.md.MD_STAGES` (never `"wave15_complex"`)."""
    if apo_target_glycan_only:
        return ["apo_glycan"]
    if stages_spec is None or (isinstance(stages_spec, str) and not stages_spec.strip()):
        return ["apo_glycan"]
    raw = stages_spec.split(",") if isinstance(stages_spec, str) else list(stages_spec)
    stages = [str(s).strip() for s in raw if str(s).strip()]
    if not stages:
        return ["apo_glycan"]
    valid = set(mdw.md.MD_STAGES)
    bad = [s for s in stages if s not in valid]
    if bad:
        raise ValueError(f"Invalid wave12_filter MD stages {bad!r}; allowed: {sorted(valid)}")
    return stages


def build_job_spec(
    *,
    job_id: str | None,
    job_type: str,
    output_dir: Path | str,
    priority: str | int = "normal",
    gpu_waterfall: Sequence[str] | str | None = None,
    high_mem: bool = False,
    max_retries: int = DEFAULT_MAX_RETRIES,
    max_infra_attempts: int = DEFAULT_MAX_INFRA_ATTEMPTS,
    input_dir: Path | str | None = None,
    buckets: Sequence[int] | str | None = None,
    max_tokens: int | None = None,
    config_json: Path | str | None = None,
    sushi4_fasta: Path | str | None = None,
    sushi4_msa_json: Path | str | None = None,
    full_bare_cif: Path | str | None = None,
    input_struct: Path | str | None = None,
    af3_json: Path | str | None = None,
    md_params: Mapping[str, Any] | None = None,
    rfd4_params: Mapping[str, Any] | None = None,
    skip_precheck: bool = False,
) -> dict[str, Any]:
    """Validate and build a canonical job spec dictionary ready for `enqueue_job`."""
    jtype = normalize_job_type(job_type)
    prio_lbl, prio_score = normalize_priority(priority)
    clean_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(job_id or "").strip())
    if not clean_id:
        clean_id = f"{jtype}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

    out_p = Path(output_dir)
    spec: dict[str, Any] = {
        "job_id": clean_id,
        "job_type": jtype,
        "priority": prio_lbl,
        "priority_score": prio_score,
        "output_dir": str(out_p),
        "high_mem": bool(high_mem),
        "max_retries": max(1, int(max_retries)),
        "attempts": 0,
        "max_infra_attempts": max(1, int(max_infra_attempts)),
        "infra_attempts": 0,
        "status": "pending",
        "created_utc": utc_now_str(),
        "history": [],
    }

    if jtype == "af3_validate":
        if input_dir is None:
            raise ValueError("af3_validate job requires input_dir")
        in_d = Path(input_dir)
        if not in_d.exists():
            raise FileNotFoundError(f"af3_validate input_dir not found: {in_d}")
        jsons = sorted(in_d.glob("*.json"))
        if not jsons:
            raise ValueError(f"No *.json files found in af3_validate input_dir: {in_d}")
        res_buckets, comp_max_tok = af3w.resolve_af3_buckets_for_inputs(in_d, requested_buckets=buckets)
        eff_max_tok = int(max_tokens) if max_tokens is not None else int(comp_max_tok)
        spec["input_dir"] = str(in_d)
        spec["n_inputs"] = len(jsons)
        spec["max_tokens"] = eff_max_tok
        spec["buckets"] = list(res_buckets)
    elif jtype == "af3h":
        if config_json is None:
            raise ValueError("af3h job requires config_json")
        cfg_p = Path(config_json)
        if not cfg_p.exists():
            raise FileNotFoundError(f"af3h config_json not found: {cfg_p}")
        cfg_data = json.loads(cfg_p.read_text(encoding="utf-8"))
        spec["config_json"] = str(cfg_p)
        spec["sushi4_fasta"] = str(sushi4_fasta) if sushi4_fasta else str(af3h.DEFAULT_SUSHI4_FASTA)
        spec["sushi4_msa_json"] = str(sushi4_msa_json) if sushi4_msa_json else str(af3h.DEFAULT_SUSHI4_MSA_JSON)
        spec["full_bare_cif"] = str(full_bare_cif) if full_bare_cif else str(af3h.DEFAULT_FULL_BARE_CIF)
        if max_tokens is not None:
            spec["max_tokens"] = int(max_tokens)
        else:
            b_len = int(cfg_data.get("binder_length") or len(str(cfg_data.get("binder_seq") or "")) or 120)
            spec["max_tokens"] = int(b_len + 178 + 130)
        if buckets:
            b_vals = [int(x.strip()) for x in str(buckets).split(",") if x.strip()] if isinstance(buckets, str) else [int(x) for x in buckets]
            spec["buckets"] = b_vals
    elif jtype == "md":
        if input_struct is None:
            raise ValueError("md job requires input_struct")
        in_s = Path(input_struct)
        if not in_s.exists():
            raise FileNotFoundError(f"md input_struct not found: {in_s}")
        mdp = dict(md_params or {})
        md_mode = str(mdp.get("md_mode", "wave15_complex"))
        if md_mode not in mdw.VALID_MD_MODES:
            raise ValueError(f"Unsupported md_mode {md_mode!r}; allowed: {mdw.VALID_MD_MODES}")
        af3_j = Path(af3_json) if af3_json else None
        if md_mode == "wave15_complex":
            if af3_j is None:
                raise ValueError("md job with md_mode='wave15_complex' requires existing non-empty --af3-json")
            if not af3_j.exists() or af3_j.stat().st_size == 0:
                raise FileNotFoundError(f"md wave15_complex requires existing non-empty af3_json: {af3_j}")
        elif md_mode == "wave12_filter":
            mdp["stages"] = resolve_wave12_md_stages(
                mdp.get("stages"),
                apo_target_glycan_only=bool(mdp.get("apo_target_glycan_only", False)),
            )
            if mdp.get("stage_prefix") in (None, "", "wave15_complex"):
                mdp["stage_prefix"] = mdp["stages"][0]
        fb_c = Path(full_bare_cif) if full_bare_cif else None
        if not skip_precheck:
            pre_cov = mdw.verify_pre_md_glycan_integrity(in_s, af3_json=af3_j, max_bond_A=2.2)
            spec["pre_md_glycan_check"] = pre_cov
        spec["input_struct"] = str(in_s)
        spec["af3_json"] = str(af3_j) if af3_j else None
        spec["full_bare_cif"] = str(fb_c) if fb_c else None
        spec["md_params"] = mdp
        spec["max_tokens"] = int(max_tokens or 0)
    elif jtype == "rfd4":
        rfd4p = dict(rfd4_params or {})
        in_d = Path(input_dir) if input_dir else None
        if in_d is not None and not in_d.exists():
            raise FileNotFoundError(f"rfd4 input_dir not found: {in_d}")
        in_s = Path(input_struct) if input_struct else None
        if in_s is not None and not in_s.exists():
            raise FileNotFoundError(f"rfd4 input_struct not found: {in_s}")
        cfg_p = Path(config_json) if config_json else None
        if cfg_p is not None:
            if not cfg_p.exists():
                raise FileNotFoundError(f"rfd4 config_json not found: {cfg_p}")
            loaded_rfd4 = json.loads(cfg_p.read_text(encoding="utf-8"))
            if isinstance(loaded_rfd4, dict):
                merged = dict(loaded_rfd4)
                merged.update({k: v for k, v in rfd4p.items() if v is not None})
                rfd4p = merged
        spec["input_dir"] = str(in_d) if in_d else None
        spec["input_struct"] = str(in_s) if in_s else None
        spec["config_json"] = str(cfg_p) if cfg_p else None
        spec["rfd4_params"] = rfd4p
        spec["max_tokens"] = int(max_tokens or rfd4p.get("max_tokens") or 0)

    if gpu_waterfall is not None:
        spec["gpu_waterfall"] = (
            [x.strip().upper() for x in gpu_waterfall.split(",") if x.strip()]
            if isinstance(gpu_waterfall, str)
            else [str(x).strip().upper() for x in gpu_waterfall if str(x).strip()]
        )
        spec["explicit_gpu_waterfall"] = True
    spec["gpu_waterfall"] = effective_gpu_waterfall(spec)
    return spec


def enqueue_job(
    queue_dir: Path,
    job_spec: Mapping[str, Any],
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically enqueue `job_spec` into `<queue_dir>/pending/<job_id>.json`."""
    dirs = init_queue_dirs(queue_dir)
    spec = dict(job_spec)
    spec["job_type"] = normalize_job_type(str(spec["job_type"]))
    lbl, score = normalize_priority(spec.get("priority_score", spec.get("priority", "normal")))
    spec["priority"] = lbl
    spec["priority_score"] = score
    spec.setdefault("created_utc", utc_now_str())
    spec.setdefault("attempts", 0)
    spec.setdefault("max_retries", DEFAULT_MAX_RETRIES)
    spec.setdefault("infra_attempts", 0)
    spec.setdefault("max_infra_attempts", DEFAULT_MAX_INFRA_ATTEMPTS)
    spec["status"] = "pending"
    spec["gpu_waterfall"] = effective_gpu_waterfall(spec)

    jid = str(spec["job_id"])
    pend_p = dirs["pending"] / f"{jid}.json"
    run_p = dirs["running"] / f"{jid}.json"
    if not overwrite and (pend_p.exists() or run_p.exists()):
        raise FileExistsError(f"Job {jid!r} already exists in pending/ or running/")
    _atomic_write_json(pend_p, spec)
    return pend_p


def claim_job(
    queue_dir: Path,
    job_id: str,
    *,
    slot_name: str,
    gpu_tier: str,
) -> dict[str, Any] | None:
    """Atomically claim `pending/<job_id>.json` -> `running/<job_id>.json` for `slot_name`."""
    dirs = init_queue_dirs(queue_dir)
    pend_p = dirs["pending"] / f"{job_id}.json"
    run_p = dirs["running"] / f"{job_id}.json"
    if not pend_p.exists():
        return None
    try:
        os.replace(pend_p, run_p)
    except FileNotFoundError:
        return None
    data = json.loads(run_p.read_text(encoding="utf-8"))
    data["attempts"] = int(data.get("attempts", 0)) + 1
    data["status"] = "running"
    data["assigned_slot"] = slot_name
    data["assigned_gpu"] = gpu_tier
    data["started_utc"] = utc_now_str()
    data.setdefault("history", []).append(
        {"event": "claimed", "slot": slot_name, "gpu": gpu_tier, "attempt": data["attempts"], "utc": data["started_utc"]}
    )
    _atomic_write_json(run_p, data)
    return data


def complete_job(
    queue_dir: Path,
    job_id: str,
    *,
    result_summary: Mapping[str, Any],
    status: str = "done",
    early_stop: Mapping[str, Any] | None = None,
) -> Path:
    """Finalize `running/<job_id>.json` into `done/<job_id>.json` (`status='done'` or `'done_early_stop'`)."""
    dirs = init_queue_dirs(queue_dir)
    run_p = dirs["running"] / f"{job_id}.json"
    done_p = dirs["done"] / f"{job_id}.json"
    data = json.loads(run_p.read_text(encoding="utf-8")) if run_p.exists() else {"job_id": job_id}
    data["status"] = str(status or "done")
    data["completed_utc"] = utc_now_str()
    data["result"] = dict(result_summary)
    if early_stop is not None:
        data["early_stop"] = dict(early_stop)
    ev_name = "completed_early_stop" if data["status"] == "done_early_stop" else "completed"
    data.setdefault("history", []).append(
        {"event": ev_name, "slot": data.get("assigned_slot"), "utc": data["completed_utc"]}
    )
    _atomic_write_json(done_p, data)
    run_p.unlink(missing_ok=True)
    return done_p


_INFRA_REASON_PREFIXES: tuple[str, ...] = (
    "worker_session_lost",
    "worker_dead_pid",
    "session_missing_from_colab_sessions",
    "dead_vm_consecutive_poll_errors",
    "lost_during_warmup",
    "session_lost_on_dispatch",
    "session_lost_on_download",
    "dispatch_error",
    "download_error",
    "orphaned_running_job_on_startup",
    "slot_stopped",
)


def is_infra_requeue_reason(
    reason: str,
    *,
    exit_code: int | None = None,
    elapsed_s: float | None = None,
    session_alive: bool = True,
) -> bool:
    """Return True if a requeue reason represents Colab VM/SSH infrastructure failure rather than a job script error."""
    if not session_alive:
        return True
    low = str(reason or "").strip().lower()
    if any(low.startswith(pref) for pref in _INFRA_REASON_PREFIXES):
        return True
    if "session_lost" in low or "tunnel" in low or "ssh" in low:
        return True
    if exit_code is not None and (int(exit_code) < 0 or int(exit_code) in (137, 143, 255)):
        return True
    if elapsed_s is not None and float(elapsed_s) < DEFAULT_STARTUP_INFRA_WINDOW_S and (
        "dead_pid" in low or "dead_vm" in low
    ):
        return True
    return False


def requeue_job(
    queue_dir: Path,
    job_id: str,
    *,
    reason: str,
    infra_failure: bool | None = None,
) -> tuple[str, Path]:
    """Requeue interrupted/failed job to `pending/` or retire to `failed/`.

    Decouples Colab infrastructure failures (`infra_attempts` vs `max_infra_attempts`) from
    genuine simulation/script errors (`attempts` vs `max_retries`). When `infra_failure` is
    True (or inferred from `reason`), the optimistic claim increment on `attempts` is rolled
    back so transient VM disconnects do not exhaust the job's error-retry budget.
    """
    dirs = init_queue_dirs(queue_dir)
    run_p = dirs["running"] / f"{job_id}.json"
    if not run_p.exists():
        pend_p = dirs["pending"] / f"{job_id}.json"
        if pend_p.exists():
            return "pending", pend_p
        raise FileNotFoundError(f"Job {job_id!r} not found in running/")
    data = json.loads(run_p.read_text(encoding="utf-8"))
    is_infra = is_infra_requeue_reason(reason) if infra_failure is None else bool(infra_failure)
    attempts = int(data.get("attempts", 0))
    max_retries = int(data.get("max_retries", DEFAULT_MAX_RETRIES))
    infra_attempts = int(data.get("infra_attempts", 0))
    max_infra_attempts = int(data.get("max_infra_attempts", DEFAULT_MAX_INFRA_ATTEMPTS))
    if is_infra:
        attempts = max(0, attempts - 1)
        infra_attempts += 1
        data["attempts"] = attempts
        data["infra_attempts"] = infra_attempts
        data["max_infra_attempts"] = max_infra_attempts
        should_retry = infra_attempts < max_infra_attempts
    else:
        should_retry = attempts < max_retries

    now_s = utc_now_str()
    data["last_error"] = reason
    data["last_failure_kind"] = "infra" if is_infra else "job_error"
    prev_slot = data.pop("assigned_slot", None)
    data.pop("assigned_gpu", None)
    data.setdefault("history", []).append(
        {
            "event": "requeued_or_failed",
            "slot": prev_slot,
            "reason": reason,
            "failure_kind": "infra" if is_infra else "job_error",
            "attempt": attempts,
            "infra_attempt": infra_attempts,
            "utc": now_s,
        }
    )
    if should_retry:
        data["status"] = "pending"
        data["requeued_utc"] = now_s
        dst = dirs["pending"] / f"{job_id}.json"
        _atomic_write_json(dst, data)
        run_p.unlink(missing_ok=True)
        return "pending", dst
    data["status"] = "failed"
    data["failed_utc"] = now_s
    dst = dirs["failed"] / f"{job_id}.json"
    _atomic_write_json(dst, data)
    run_p.unlink(missing_ok=True)
    return "failed", dst


# ---------------------------------------------------------------------------
# Colab CLI Command Builders & Parsers (Native CLI Only, Zero SSH)
# ---------------------------------------------------------------------------
def build_colab_sessions_cmd(colab_bin: Path, cfg_path: Path) -> list[str]:
    return [str(colab_bin), "--auth=oauth2", "--config", str(cfg_path), "sessions"]


def build_colab_status_cmd(colab_bin: Path, cfg_path: Path, session_name: str) -> list[str]:
    return [str(colab_bin), "--auth=oauth2", "--config", str(cfg_path), "status", "-s", session_name]


def build_colab_usage_cmd(colab_bin: Path, cfg_path: Path) -> list[str]:
    return [str(colab_bin), "--auth=oauth2", "--config", str(cfg_path), "usage"]


def parse_colab_sessions_output(stdout: str) -> dict[str, dict[str, Any]]:
    """Parse `colab sessions` output into `{session_name: {'endpoint', 'hardware', 'gpu_tier', 'shape', 'variant'}}`."""
    sessions: dict[str, dict[str, Any]] = {}
    for raw in (stdout or "").splitlines():
        ln = raw.strip()
        if not ln or ln.startswith("[colab]"):
            continue
        m = _SESSION_LINE_RE.match(ln)
        if not m:
            continue
        name, endpoint, hw, shape, variant, status_txt = m.groups()
        sessions[name] = {
            "name": name,
            "endpoint": endpoint,
            "hardware": hw,
            "gpu_tier": normalize_gpu_tier(hw),
            "shape": (shape or "").strip() or "Standard",
            "variant": (variant or "").strip() or "GPU",
            "status": (status_txt or "").strip() or None,
        }
    return sessions


def parse_colab_usage_output(stdout: str) -> dict[str, Any]:
    """Parse `colab usage` stdout into CU balance, hourly burn rate, and active assignments."""
    txt = stdout or ""
    bal_m = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", txt)
    rate_m = re.search(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)", txt)
    cnt_m = re.search(r"Active assignments:\s*([0-9]+)", txt)
    return {
        "balance_cu": float(bal_m.group(1)) if bal_m else None,
        "usage_rate_cu_hr": float(rate_m.group(1)) if rate_m else None,
        "active_assignments": int(cnt_m.group(1)) if cnt_m else None,
        "fetched_utc": utc_now_str(),
    }


def _is_terminal_session_error(text: str) -> bool:
    low = (text or "").lower()
    return (
        "not found" in low
        or "appears to be lost" in low
        or "pruned" in low
        or "404" in low
        or "401" in low
        or "no active sessions" in low
    )


def _is_429_rate_limit(text: str) -> bool:
    low = (text or "").lower()
    return (
        bool(re.search(r"\b429\b", low))
        or "too many requests" in low
        or "rate limit" in low
        or "ratelimit" in low
    )


def classify_colab_new_error(err_text: str) -> str:
    """Classify `colab new` error output into `'rate_limit'`, `'pool_shortage'`, `'no_entitlement'`, `'account_cap'`, or `'unknown_error'`.

    Based directly on installed `colab_cli` (`client.py` / `commands/session.py`):
      - HTTP 429 / Too Many Requests -> `'rate_limit'`
      - HTTP 502/503/504 / Service Unavailable / ReadTimeout / capacity unavailable -> `'pool_shortage'`
      - HTTP 400 / Backend rejected accelerator / no quota or entitlement -> `'no_entitlement'`
      - HTTP 412 (`TooManyAssignmentsError` / Allocation refused precondition failed / too many active sessions) -> `'account_cap'`
    """
    low = (err_text or "").lower()
    if _is_429_rate_limit(low):
        return "rate_limit"
    if (
        "service unavailable" in low
        or "bad gateway" in low
        or "gateway timeout" in low
        or "readtimeout" in low
        or "timed out" in low
        or bool(re.search(r"\b(?:502|503|504)\b", low))
        or "capacity unavailable" in low
        or "temporarily unavailable" in low
        or "gpu unavailable" in low
        or "no gpu available" in low
    ):
        return "pool_shortage"
    if (
        "backend rejected accelerator" in low
        or "not have quota or entitlement" in low
        or bool(re.search(r"\b400\b", low))
    ):
        return "no_entitlement"
    if (
        "too many active sessions" in low
        or "too many sessions" in low
        or ("too many" in low and "assignment" in low)
        or "precondition failed" in low
        or "allocation refused" in low
        or "session limit" in low
        or "assignment limit" in low
        or bool(re.search(r"\b412\b", low))
    ):
        return "account_cap"
    return "unknown_error"


def append_pool_event(
    events_path: Path,
    event_type: str,
    *,
    now_ts: float | None = None,
    lock: threading.Lock | None = None,
    **fields: Any,
) -> dict[str, Any]:
    """Append one JSON event record to the deprecated append-only debug log (`pool_events.jsonl`).

    Note: `colab_pool_status.json` is the sole authoritative live state; `pool_events.jsonl`
    must NOT be relied upon for active slots, allocations, or live queue state.
    """
    rec: dict[str, Any] = {
        "timestamp_utc": utc_now_str(now_ts),
        "event": str(event_type),
    }
    rec.update(fields)
    line = json.dumps(rec, sort_keys=False) + "\n"
    p = Path(events_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if lock is not None:
        with lock:
            with p.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
    else:
        with p.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
    return rec


def upload_file_chunked_safe(
    colab_bin: Path,
    cfg_path: Path,
    session_name: str,
    local_path: Path,
    remote_path: str,
    *,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    scratch_dir: Path | None = None,
    runner: Callable[..., Any] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    """Upload `local_path` to `remote_path`, splitting into `<= 16 MiB` parts + remote SHA256 reassembly when larger."""
    eff_runner = runner if runner is not None else subprocess.run
    eff_sleep = sleep_fn if sleep_fn is not None else time.sleep
    src = Path(local_path)
    if not src.exists():
        raise FileNotFoundError(f"Upload source does not exist: {src}")
    csize = int(chunk_bytes)
    if csize <= 0 or csize > af3h.MAX_AF3_CHUNK_BYTES:
        raise ValueError(f"chunk_bytes must be in (0, {af3h.MAX_AF3_CHUNK_BYTES}], got {csize}")

    remote_parent = str(Path(remote_path).parent)
    optc.run_colab_cmd_with_retry(
        optc.build_colab_exec_cmd(colab_bin, cfg_path, session_name, timeout_s=30.0),
        input_text=f"import pathlib; pathlib.Path({remote_parent!r}).mkdir(parents=True, exist_ok=True); print('MKDIR_OK')\n",
        max_retries=3,
        timeout_s=60.0,
        runner=eff_runner,
        sleep_fn=eff_sleep,
    )

    fsize = int(src.stat().st_size)
    if fsize <= csize:
        optc.run_colab_cmd_with_retry(
            optc.build_colab_upload_cmd(colab_bin, cfg_path, session_name, src, remote_path),
            max_retries=3,
            timeout_s=180.0,
            runner=eff_runner,
            sleep_fn=eff_sleep,
        )
        return {"remote_path": remote_path, "bytes": fsize, "n_chunks": 1, "chunked": False}

    tmp_chunks = (scratch_dir or src.parent) / f".chunks_{session_name}_{uuid.uuid4().hex[:6]}"
    chunk_paths, expected_sha = af3h.split_file_into_chunks(src, tmp_chunks, chunk_bytes=csize)
    remote_chunks_dir = f"/tmp/pool_chunks_{uuid.uuid4().hex[:8]}"
    try:
        optc.run_colab_cmd_with_retry(
            optc.build_colab_exec_cmd(colab_bin, cfg_path, session_name, timeout_s=30.0),
            input_text=f"import pathlib; pathlib.Path({remote_chunks_dir!r}).mkdir(parents=True, exist_ok=True); print('MKCHUNKS_OK')\n",
            max_retries=3,
            timeout_s=60.0,
            runner=eff_runner,
            sleep_fn=eff_sleep,
        )
        for cp in chunk_paths:
            optc.run_colab_cmd_with_retry(
                optc.build_colab_upload_cmd(colab_bin, cfg_path, session_name, cp, f"{remote_chunks_dir}/{cp.name}"),
                max_retries=4,
                retry_delay_s=5.0,
                timeout_s=120.0,
                runner=eff_runner,
                sleep_fn=eff_sleep,
            )
        reasm_py = af3h.build_remote_reassemble_and_verify_py(
            remote_chunks_dir=remote_chunks_dir,
            chunk_names=[cp.name for cp in chunk_paths],
            remote_dest=remote_path,
            expected_sha256=expected_sha,
        )
        proc = optc.run_colab_cmd_with_retry(
            optc.build_colab_exec_cmd(colab_bin, cfg_path, session_name, timeout_s=120.0),
            input_text=reasm_py,
            max_retries=2,
            timeout_s=180.0,
            runner=eff_runner,
            sleep_fn=eff_sleep,
        )
        stdout = getattr(proc, "stdout", "") or ""
        if "AF3_REASSEMBLE_SHA256_OK" not in stdout:
            raise RuntimeError(f"Chunked upload SHA256 verification failed for {remote_path}: {stdout[-400:]}")
        return {"remote_path": remote_path, "bytes": fsize, "n_chunks": len(chunk_paths), "chunked": True, "sha256": expected_sha}
    finally:
        shutil.rmtree(tmp_chunks, ignore_errors=True)


def upload_rclone_to_slot_if_missing(
    colab_bin: Path,
    cfg_path: Path,
    session_name: str,
    *,
    local_rclone_bin: Path,
    local_rclone_conf: Path,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    scratch_dir: Path | None = None,
    runner: Callable[..., Any] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    """Ensure `/usr/local/bin/rclone` and `/tmp/.rclone_ephemeral.conf` (`chmod 600`) exist on the Colab VM."""
    eff_runner = runner if runner is not None else subprocess.run
    eff_sleep = sleep_fn if sleep_fn is not None else time.sleep
    chk_py = (
        "import os, pathlib\n"
        f"hb = int(pathlib.Path({REMOTE_RCLONE_BIN!r}).exists() and os.access({REMOTE_RCLONE_BIN!r}, os.X_OK))\n"
        f"hc = int(pathlib.Path({REMOTE_RCLONE_CONF!r}).exists())\n"
        "print(f'RCLONE_PRESENT bin={hb} conf={hc}')\n"
    )
    chk = optc.run_colab_cmd_with_retry(
        optc.build_colab_exec_cmd(colab_bin, cfg_path, session_name, timeout_s=30.0),
        input_text=chk_py,
        max_retries=2,
        timeout_s=45.0,
        runner=eff_runner,
        sleep_fn=eff_sleep,
    )
    out_s = getattr(chk, "stdout", "") or ""
    has_bin = "bin=1" in out_s
    has_conf = "conf=1" in out_s
    if not has_bin:
        upload_file_chunked_safe(
            colab_bin,
            cfg_path,
            session_name,
            local_rclone_bin,
            REMOTE_RCLONE_BIN,
            chunk_bytes=chunk_bytes,
            scratch_dir=scratch_dir,
            runner=eff_runner,
            sleep_fn=eff_sleep,
        )
    if not has_conf:
        optc.run_colab_cmd_with_retry(
            optc.build_colab_upload_cmd(colab_bin, cfg_path, session_name, local_rclone_conf, REMOTE_RCLONE_CONF),
            max_retries=3,
            timeout_s=60.0,
            runner=eff_runner,
            sleep_fn=eff_sleep,
        )
    if not has_bin or not has_conf:
        optc.run_colab_cmd_with_retry(
            optc.build_colab_exec_cmd(colab_bin, cfg_path, session_name, timeout_s=30.0),
            input_text=(
                "import os\n"
                f"os.chmod({REMOTE_RCLONE_BIN!r}, 0o755)\n"
                f"os.chmod({REMOTE_RCLONE_CONF!r}, 0o600)\n"
                "print('RCLONE_EPHEMERAL_READY')\n"
            ),
            max_retries=3,
            timeout_s=60.0,
            runner=eff_runner,
            sleep_fn=eff_sleep,
        )
    return {"skipped_bin": has_bin, "skipped_conf": has_conf}


def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


def download_file_chunked_safe(
    colab_bin: Path,
    cfg_path: Path,
    session_name: str,
    remote_dir: str,
    local_dest: Path,
    *,
    manifest_name: str = "results_manifest.json",
    tar_name: str = "results.tar.gz",
    runner: Callable[..., Any] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    """Download remote job tarball safely (chunked `<= 12 MiB` slices + SHA256 verify via `results_manifest.json`, with direct fallback)."""
    eff_runner = runner if runner is not None else subprocess.run
    eff_sleep = sleep_fn if sleep_fn is not None else time.sleep
    dest = Path(local_dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    rdir = remote_dir.rstrip("/")
    remote_manifest = f"{rdir}/{manifest_name}"
    remote_tar = f"{rdir}/{tar_name}"
    local_manifest = dest.with_name(f".{dest.name}.manifest.{os.getpid()}.{uuid.uuid4().hex[:6]}.json")

    manifest: dict[str, Any] | None = None
    try:
        try:
            optc.run_colab_cmd_with_retry(
                optc.build_colab_download_cmd(colab_bin, cfg_path, session_name, remote_manifest, local_manifest),
                max_retries=2,
                retry_delay_s=2.0,
                timeout_s=60.0,
                runner=eff_runner,
                sleep_fn=eff_sleep,
            )
            if local_manifest.exists() and local_manifest.stat().st_size > 0:
                manifest = json.loads(local_manifest.read_text(encoding="utf-8"))
        except Exception:
            manifest = None

        if manifest is None:
            # Backwards-compatible direct single-file download when manifest is absent
            tmp_single = dest.with_name(f".{dest.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}")
            try:
                optc.run_colab_cmd_with_retry(
                    optc.build_colab_download_cmd(colab_bin, cfg_path, session_name, remote_tar, tmp_single),
                    max_retries=3,
                    timeout_s=300.0,
                    runner=eff_runner,
                    sleep_fn=eff_sleep,
                )
                os.replace(tmp_single, dest)
                return {
                    "local_path": str(dest),
                    "bytes": int(dest.stat().st_size),
                    "sha256": _sha256_path(dest),
                    "n_chunks": 1,
                    "chunked": False,
                    "manifest_used": False,
                }
            finally:
                tmp_single.unlink(missing_ok=True)

        expected_sha = str(manifest.get("sha256") or "")
        expected_size = int(manifest.get("size_bytes") or 0)
        chunks = list(manifest.get("chunks") or [])
        tmp_assembled = dest.with_name(f".{dest.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}")
        chunk_locals: list[Path] = []
        try:
            if bool(manifest.get("chunked")) and chunks:
                with tmp_assembled.open("wb") as out_fh:
                    for idx, cinfo in enumerate(chunks):
                        c_remote = str(cinfo.get("remote_path") or f"{rdir}/{cinfo['name']}")
                        c_local = dest.with_name(f".{dest.name}.part_{idx:03d}.{os.getpid()}.{uuid.uuid4().hex[:4]}")
                        chunk_locals.append(c_local)
                        optc.run_colab_cmd_with_retry(
                            optc.build_colab_download_cmd(colab_bin, cfg_path, session_name, c_remote, c_local),
                            max_retries=4,
                            retry_delay_s=3.0,
                            timeout_s=180.0,
                            runner=eff_runner,
                            sleep_fn=eff_sleep,
                        )
                        c_sha_exp = str(cinfo.get("sha256") or "")
                        if c_sha_exp and _sha256_path(c_local) != c_sha_exp:
                            raise RuntimeError(f"Chunk {c_remote} SHA256 mismatch during download")
                        with c_local.open("rb") as c_fh:
                            shutil.copyfileobj(c_fh, out_fh, 4 * 1024 * 1024)
            else:
                single_remote = str(manifest.get("remote_tar") or remote_tar)
                optc.run_colab_cmd_with_retry(
                    optc.build_colab_download_cmd(colab_bin, cfg_path, session_name, single_remote, tmp_assembled),
                    max_retries=3,
                    timeout_s=300.0,
                    runner=eff_runner,
                    sleep_fn=eff_sleep,
                )

            actual_size = int(tmp_assembled.stat().st_size)
            actual_sha = _sha256_path(tmp_assembled)
            if expected_size and actual_size != expected_size:
                raise RuntimeError(
                    f"Downloaded tarball size mismatch for {rdir}: expected={expected_size} actual={actual_size}"
                )
            if expected_sha and actual_sha != expected_sha:
                raise RuntimeError(
                    f"Downloaded tarball SHA256 mismatch for {rdir}: expected={expected_sha} actual={actual_sha}"
                )
            os.replace(tmp_assembled, dest)
            return {
                "local_path": str(dest),
                "bytes": actual_size,
                "sha256": actual_sha,
                "n_chunks": max(1, len(chunks)),
                "chunked": bool(manifest.get("chunked") and chunks),
                "manifest_used": True,
            }
        finally:
            tmp_assembled.unlink(missing_ok=True)
            for cl in chunk_locals:
                cl.unlink(missing_ok=True)
    finally:
        local_manifest.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# One-Time Warmup & Per-Job Remote Script Builders
# ---------------------------------------------------------------------------
def build_remote_probe_py() -> str:
    """Return `colab exec` snippet inspecting GPU hardware, VRAM, and warm markers on a live VM."""
    return (
        "import json, pathlib, subprocess\n"
        "hw, vram_gb = 'UNKNOWN', 0.0\n"
        "try:\n"
        "    out = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'], text=True, timeout=10)\n"
        "    parts = [x.strip() for x in out.strip().splitlines()[0].split(',')]\n"
        "    hw = parts[0]\n"
        "    vram_gb = round(float(parts[1]) / 1024.0, 2) if len(parts) > 1 else 0.0\n"
        "except Exception:\n"
        "    pass\n"
        f"waf3 = int(pathlib.Path({WARM_AF3_MARKER!r}).exists() and pathlib.Path({REMOTE_AF3_MODELS_DIR!r}, 'af3.bin').exists() and pathlib.Path({REMOTE_AF3_ENV_DIR!r}, 'bin', 'python').exists())\n"
        f"wmd = int(pathlib.Path({WARM_MD_MARKER!r}).exists() and pathlib.Path({REMOTE_OPENMM_ENV_DIR!r}, 'bin', 'python').exists())\n"
        f"wrfd4 = int(pathlib.Path({WARM_RFD4_MARKER!r}).exists() and pathlib.Path({REMOTE_RFD4_CACHE_DIR!r}, 'model', 'model.safetensors').exists() and pathlib.Path({REMOTE_RFD4_ENV_DIR!r}, 'bin', 'python').exists())\n"
        "print('__PROBE_JSON__=' + json.dumps({'gpu_name': hw, 'vram_gb': vram_gb, 'warm_af3': bool(waf3), 'warm_md': bool(wmd), 'warm_rfd4': bool(wrfd4)}))\n"
    )


def build_remote_af3_warmup_body(
    *,
    gdrive_cache_remote: str | None,
    af3_sha256: str = af3w.AF3_MODEL_SHA256,
) -> str:
    """Build detached shell script performing one-time AF3 warmup (`af3.bin` + `af3_env` + `jax_cache`) and stamping `/content/.warm_af3_ready`."""
    py_code = f"""
import json, os, pathlib, subprocess, sys
from datetime import datetime, timezone
sys.path.insert(0, {REMOTE_POOL_TOOLS_DIR!r})
import colab_af3h_worker as af3w

model_dir = pathlib.Path({REMOTE_AF3_MODELS_DIR!r})
af3_dir = pathlib.Path({REMOTE_AF3_DIR!r})
venv_dir = pathlib.Path({REMOTE_AF3_ENV_DIR!r})
jax_dir = pathlib.Path({REMOTE_JAX_CACHE_DIR!r})
marker = pathlib.Path({WARM_AF3_MARKER!r})
gdrive_remote = {gdrive_remote_val(gdrive_cache_remote)!r}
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
    raise FileNotFoundError(f'Missing {{model_dir / "af3.bin"}} after warmup')

vram_gb, gpu_tag = af3w.detect_gpu_vram_and_tag()
gpu_env = af3w.build_af3_gpu_env(vram_gb, gpu_tag)
tmp_jax_link = pathlib.Path(gpu_env['JAX_COMPILATION_CACHE_DIR'])
jax_dir.mkdir(parents=True, exist_ok=True)
if gdrive_remote:
    try:
        af3w.pull_jax_cache_from_gdrive(
            remote=gdrive_remote,
            gpu_tag=gpu_tag,
            jax_cache_dir=jax_dir,
            rclone_bin=rclone_bin,
            rclone_conf=rclone_conf,
        )
    except Exception as exc:
        print(f'[warm-af3] WARNING: jax_cache pull failed (continuing cold): {{exc}}', flush=True)

if tmp_jax_link != jax_dir:
    if tmp_jax_link.is_symlink():
        tmp_jax_link.unlink(missing_ok=True)
    elif tmp_jax_link.exists():
        import shutil
        shutil.rmtree(tmp_jax_link, ignore_errors=True)
    tmp_jax_link.symlink_to(jax_dir)

venv_py = af3w.setup_colab_af3_env(
    af3_dir=af3_dir,
    venv_dir=venv_dir,
    log_dir=pathlib.Path('/content/pool_warm_af3/logs'),
    gdrive_cache_remote=gdrive_remote,
    rclone_bin=rclone_bin,
    rclone_conf=rclone_conf,
)
meta = {{
    'warmed_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
    'gpu_tag': gpu_tag,
    'vram_gb': vram_gb,
    'venv_py': str(venv_py),
    'model_dir': str(model_dir),
    'jax_cache_dir': str(jax_dir),
    'tmp_jax_symlink': str(tmp_jax_link),
}}
tmp_m = marker.with_name('.warm_af3_ready.tmp')
tmp_m.write_text(json.dumps(meta, indent=2) + '\\n', encoding='utf-8')
os.replace(tmp_m, marker)
print('WARM_AF3_READY_OK', json.dumps(meta), flush=True)
""".strip()
    b64 = base64.b64encode(py_code.encode("utf-8")).decode("ascii")
    return (
        "python3 -u -c \"import base64; exec(base64.b64decode("
        + repr(b64)
        + ").decode('utf-8'))\""
    )


def gdrive_remote_val(val: str | None) -> str | None:
    s = (val or "").strip()
    return s if s else None


def build_remote_md_warmup_body(*, gdrive_cache_remote: str | None) -> str:
    """Build detached shell script performing one-time OpenMM CUDA warmup and stamping `/content/.warm_md_ready`."""
    py_code = f"""
import json, os, pathlib, sys
from datetime import datetime, timezone
sys.path.insert(0, {REMOTE_POOL_TOOLS_DIR!r})
sys.path.insert(0, {f'{REMOTE_POOL_TOOLS_DIR}/hallucination'!r})
import colab_md_worker as mdw

env_dir = pathlib.Path({REMOTE_OPENMM_ENV_DIR!r})
marker = pathlib.Path({WARM_MD_MARKER!r})
gdrive_remote = {gdrive_remote_val(gdrive_cache_remote)!r}
env_py = mdw.setup_colab_openmm_cuda_env(
    env_dir=env_dir,
    log_dir=pathlib.Path('/content/pool_warm_md/logs'),
    gdrive_cache_remote=gdrive_remote,
    rclone_bin=pathlib.Path({REMOTE_RCLONE_BIN!r}),
    rclone_conf=pathlib.Path({REMOTE_RCLONE_CONF!r}),
)
meta = {{
    'warmed_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
    'openmm_env': str(env_dir),
    'env_py': str(env_py),
}}
tmp_m = marker.with_name('.warm_md_ready.tmp')
tmp_m.write_text(json.dumps(meta, indent=2) + '\\n', encoding='utf-8')
os.replace(tmp_m, marker)
print('WARM_MD_READY_OK', json.dumps(meta), flush=True)
""".strip()
    b64 = base64.b64encode(py_code.encode("utf-8")).decode("ascii")
    return (
        "python3 -u -c \"import base64; exec(base64.b64decode("
        + repr(b64)
        + ").decode('utf-8'))\""
    )


def build_remote_rfd4_warmup_body(*, gdrive_cache_remote: str | None) -> str:
    """Build detached shell script performing one-time RFD4 Drive cache + env warmup and stamping `/content/.warm_rfd4_ready`."""
    py_code = f"""
import json, pathlib, sys
sys.path.insert(0, {REMOTE_POOL_TOOLS_DIR!r})
import colab_rfd4_worker as rfd4w

res = rfd4w.setup_colab_rfd4_cache_and_env(
    cache_dir=pathlib.Path({REMOTE_RFD4_CACHE_DIR!r}),
    env_dir=pathlib.Path({REMOTE_RFD4_ENV_DIR!r}),
    marker_path=pathlib.Path({WARM_RFD4_MARKER!r}),
    log_dir=pathlib.Path('/content/pool_warm_rfd4/logs'),
    gdrive_cache_remote={gdrive_remote_val(gdrive_cache_remote)!r},
    rclone_bin=pathlib.Path({REMOTE_RCLONE_BIN!r}),
    rclone_conf=pathlib.Path({REMOTE_RCLONE_CONF!r}),
)
print('WARM_RFD4_READY_OK', json.dumps(res), flush=True)
""".strip()
    b64 = base64.b64encode(py_code.encode("utf-8")).decode("ascii")
    return (
        "python3 -u -c \"import base64; exec(base64.b64decode("
        + repr(b64)
        + ").decode('utf-8'))\""
    )


def _build_remote_results_packager_cmd(
    *,
    job_id: str,
    res_remote: str,
    manifest_remote: str,
    chunk_bytes: int = DEFAULT_DOWNLOAD_CHUNK_BYTES,
) -> str:
    """Build remote command that writes `results_manifest.json` and splits `results.tar.gz` into `<= 12 MiB` slices when needed."""
    py_code = f"""
import hashlib, json, os, pathlib
res_p = pathlib.Path({res_remote!r})
man_p = pathlib.Path({manifest_remote!r})
chunk_sz = {int(chunk_bytes)}
data_size = int(res_p.stat().st_size)
h_full = hashlib.sha256()
with res_p.open('rb') as fh:
    for blk in iter(lambda: fh.read(4 * 1024 * 1024), b''):
        h_full.update(blk)
full_sha = h_full.hexdigest()
chunks = []
if data_size > chunk_sz:
    with res_p.open('rb') as fh:
        idx = 0
        while True:
            rem = chunk_sz
            part_p = res_p.with_name(f"{{res_p.name}}.part_{{idx:03d}}")
            h_part = hashlib.sha256()
            written = 0
            with part_p.open('wb') as pf:
                while rem > 0:
                    blk = fh.read(min(4 * 1024 * 1024, rem))
                    if not blk:
                        break
                    h_part.update(blk)
                    pf.write(blk)
                    written += len(blk)
                    rem -= len(blk)
            if written == 0:
                part_p.unlink(missing_ok=True)
                break
            chunks.append({{'name': part_p.name, 'remote_path': str(part_p), 'bytes': written, 'sha256': h_part.hexdigest()}})
            idx += 1
manifest = {{
    'job_id': {job_id!r},
    'tar_name': res_p.name,
    'remote_tar': str(res_p),
    'size_bytes': data_size,
    'sha256': full_sha,
    'chunk_bytes': chunk_sz,
    'chunked': bool(chunks),
    'chunks': chunks,
}}
tmp_m = man_p.with_name(man_p.name + '.tmp')
tmp_m.write_text(json.dumps(manifest, indent=2) + '\\n', encoding='utf-8')
os.replace(tmp_m, man_p)
print('RESULTS_MANIFEST_OK', data_size, len(chunks), full_sha[:12])
""".strip()
    b64 = base64.b64encode(py_code.encode("utf-8")).decode("ascii")
    return "python3 -u -c \"import base64; exec(base64.b64decode(" + repr(b64) + ").decode('utf-8'))\""


def build_remote_job_body(
    job: Mapping[str, Any],
    *,
    gdrive_cache_remote: str | None,
    download_chunk_bytes: int = DEFAULT_DOWNLOAD_CHUNK_BYTES,
) -> str:
    """Build detached shell command executing `af3_validate`, `af3h`, or `md` on an already-warm Colab VM."""
    jid = str(job["job_id"])
    jtype = normalize_job_type(str(job["job_type"]))
    jroot = f"{REMOTE_POOL_JOBS_DIR}/{jid}"
    wdir = f"{jroot}/work"
    odir = f"{jroot}/out"
    bundle_remote = f"{jroot}/job_bundle.tar.gz"
    res_remote = f"{jroot}/results.tar.gz"
    manifest_remote = f"{jroot}/results_manifest.json"
    clean_stale = f"rm -rf {wdir} {odir} {res_remote} {manifest_remote} {res_remote}.part_*"
    pkg_cmd = _build_remote_results_packager_cmd(
        job_id=jid,
        res_remote=res_remote,
        manifest_remote=manifest_remote,
        chunk_bytes=download_chunk_bytes,
    )

    if jtype in ("af3_validate", "af3h"):
        # Re-ensure /tmp/jax_cache_<GPU_TAG> symlink -> /content/jax_cache (handling dangling symlinks!),
        # and pass noop rclone conf so colab_af3h_worker.py finally: does NOT delete /tmp/.rclone_ephemeral.conf!
        pre_symlink = (
            "python3 -c \""
            f"import pathlib, shutil, sys; sys.path.insert(0, {wdir!r}); "
            "import colab_af3h_worker as w; v, t = w.detect_gpu_vram_and_tag(); "
            "e = w.build_af3_gpu_env(v, t); p = pathlib.Path(e['JAX_COMPILATION_CACHE_DIR']); "
            f"c = pathlib.Path({REMOTE_JAX_CACHE_DIR!r}); c.mkdir(parents=True, exist_ok=True); "
            "(p.unlink(missing_ok=True) if p.is_symlink() else (shutil.rmtree(p, ignore_errors=True) if p.exists() else None)); "
            "(p.symlink_to(c) if p != c else None)\""
        )
        if jtype == "af3_validate":
            b_flag = ""
            if job.get("buckets"):
                b_flag = " --buckets " + ",".join(str(int(b)) for b in job["buckets"])
            worker_cmd = (
                f"python3 -u {wdir}/colab_af3h_worker.py --mode validate "
                f"--input-dir {wdir}/val_jsons "
                f"--model-dir {REMOTE_AF3_MODELS_DIR} "
                f"--af3-dir {REMOTE_AF3_DIR} "
                f"--venv-dir {REMOTE_AF3_ENV_DIR} "
                f"--rclone-conf {REMOTE_RCLONE_NOOP_CONF} "
                f"--out-dir {odir}{b_flag}"
            )
        else:
            # Rewrite /content/af3h/inputs paths inside af3h_config.json to this job's isolated work/inputs dir
            patch_cfg = (
                "python3 -c \""
                f"import json, pathlib; p = pathlib.Path({wdir!r}) / 'inputs' / 'af3h_config.json'; "
                "txt = p.read_text(encoding='utf-8').replace('/content/af3h/inputs', "
                f"{wdir + '/inputs'!r}); "
                "p.write_text(txt, encoding='utf-8')\""
            )
            worker_cmd = (
                f"{patch_cfg}\n"
                f"python3 -u {wdir}/colab_af3h_worker.py --mode af3h "
                f"--config-json {wdir}/inputs/af3h_config.json "
                f"--model-dir {REMOTE_AF3_MODELS_DIR} "
                f"--af3-dir {REMOTE_AF3_DIR} "
                f"--venv-dir {REMOTE_AF3_ENV_DIR} "
                f"--hall-dir {wdir}/hallucination "
                f"--rclone-conf {REMOTE_RCLONE_NOOP_CONF} "
                f"--out-dir {odir}"
            )
        return (
            f"{clean_stale} && mkdir -p {wdir} {odir} && tar -xzf {bundle_remote} -C {wdir}\n"
            f"{pre_symlink}\n"
            f"{worker_cmd}\n"
            f"tar -czf {res_remote} -C {odir} .\n"
            f"{pkg_cmd}"
        )

    if jtype == "rfd4":
        cache_flags = ""
        if gdrive_cache_remote:
            cache_flags = (
                f" --gdrive-cache-remote {shlex.quote(str(gdrive_cache_remote))}"
                f" --rclone-bin {shlex.quote(REMOTE_RCLONE_BIN)}"
                f" --rclone-conf {shlex.quote(REMOTE_RCLONE_CONF)}"
            )
        return (
            f"{clean_stale} && mkdir -p {wdir} {odir} && tar -xzf {bundle_remote} -C {wdir}\n"
            f"PYTHONPATH={wdir} python3 -u {wdir}/colab_rfd4_worker.py --remote-worker "
            f"--rfd4-cache-dir {REMOTE_RFD4_CACHE_DIR} "
            f"--rfd4-env-dir {REMOTE_RFD4_ENV_DIR} "
            f"--job-config {wdir}/inputs/rfd4_job_config.json "
            f"--work-dir {wdir} --out-dir {odir}{cache_flags}\n"
            f"tar -czf {res_remote} -C {odir} .\n"
            f"{pkg_cmd}"
        )

    # jtype == "md"
    job_rclone_conf = f"/tmp/.rclone_md_job_{jid}.conf"
    cache_setup = ""
    cache_flags = ""
    if gdrive_cache_remote:
        cache_setup = (
            f"if [ -f {shlex.quote(REMOTE_RCLONE_CONF)} ]; then "
            f"cp {shlex.quote(REMOTE_RCLONE_CONF)} {shlex.quote(job_rclone_conf)} && chmod 600 {shlex.quote(job_rclone_conf)}; fi\n"
        )
        cache_flags = (
            f" --gdrive-cache-remote {shlex.quote(str(gdrive_cache_remote))}"
            f" --rclone-bin {shlex.quote(REMOTE_RCLONE_BIN)}"
            f" --rclone-conf {shlex.quote(job_rclone_conf)}"
        )
    return (
        f"{clean_stale} && mkdir -p {wdir} {odir} && tar -xzf {bundle_remote} -C {wdir}\n"
        f"{cache_setup}"
        f"set +e\n"
        f"PYTHONPATH={wdir}:{wdir}/hallucination "
        f"python3 -u {wdir}/colab_md_worker.py --remote-worker "
        f"--openmm-env-dir {REMOTE_OPENMM_ENV_DIR} "
        f"--job-config {wdir}/inputs/md_job_config.json "
        f"--work-dir {wdir} --out-dir {odir}{cache_flags}\n"
        f"_md_rc=$?\n"
        f"set -e\n"
        f"if [ \"$_md_rc\" -ne 0 ] && [ \"$_md_rc\" -ne {mdw.EARLY_STOP_EXIT_CODE} ]; then exit \"$_md_rc\"; fi\n"
        f"tar -czf {res_remote} -C {odir} .\n"
        f"{pkg_cmd}\n"
        f"exit \"$_md_rc\""
    )


def build_remote_wipe_all_py() -> str:
    """Return `colab exec` snippet wiping ephemeral secrets, `af3.bin`, envs, and warm markers BEFORE `colab stop`."""
    return (
        "import pathlib, shutil, subprocess\n"
        f"for p in ({REMOTE_RCLONE_CONF!r}, {REMOTE_RCLONE_NOOP_CONF!r}, {WARM_AF3_MARKER!r}, {WARM_MD_MARKER!r}, {WARM_RFD4_MARKER!r}):\n"
        "    pathlib.Path(p).unlink(missing_ok=True)\n"
        f"for d in ({REMOTE_AF3_MODELS_DIR!r}, {REMOTE_AF3_ENV_DIR!r}, {REMOTE_AF3_DIR!r}, {REMOTE_JAX_CACHE_DIR!r}, {REMOTE_OPENMM_ENV_DIR!r}, {REMOTE_RFD4_CACHE_DIR!r}, {REMOTE_RFD4_ENV_DIR!r}, {REMOTE_POOL_TOOLS_DIR!r}, {REMOTE_POOL_JOBS_DIR!r}):\n"
        "    shutil.rmtree(d, ignore_errors=True)\n"
        "print('WIPED_POOL_VM_OK')\n"
    )


def build_pool_tools_bundle(stage_dir: Path) -> Path:
    """Pack small pure-Python worker scripts + `af3_hall` (ZERO `af3.bin`, ZERO `rclone.conf`, ZERO secrets)."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    bundle = stage_dir / "pool_tools_bundle.tar.gz"
    script_names = (
        "colab_af3h_worker.py",
        "colab_md_worker.py",
        "colab_rfd4_worker.py",
        "run_wave11_colab_af3h.py",
        "run_wave11_optionC_colab.py",
        "run_wave12_explicit_md_filter.py",
        "run_wave14b_trivalent_designs.py",
        "run_wave14b_5state_counterscreen.py",
        "run_wave14d_stage3_trimer_md.py",
        "wave14_gal_triad_geometry.py",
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


def prepare_job_bundle(job: Mapping[str, Any], stage_dir: Path) -> Path:
    """Build local tarball bundle for an `af3_validate`, `af3h`, or `md` job cleanly using existing worker helpers."""
    jid = str(job["job_id"])
    jtype = normalize_job_type(str(job["job_type"]))
    job_stage = stage_dir / jid
    job_stage.mkdir(parents=True, exist_ok=True)

    if jtype == "af3_validate":
        meta = af3h.build_colab_af3h_bundle(
            job_stage,
            mode="validate",
            shard_id=jid,
            val_json_dir=Path(job["input_dir"]),
        )
        return Path(meta["bundle_path"])

    if jtype == "af3h":
        cfg_p = Path(job["config_json"])
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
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

    if jtype == "rfd4":
        rfd4_cfg = dict(job.get("rfd4_params") or {})
        rfd4_cfg.setdefault("job_id", jid)
        if job.get("max_tokens") and "max_tokens" not in rfd4_cfg:
            rfd4_cfg["max_tokens"] = int(job["max_tokens"])
        in_dir_val = Path(job["input_dir"]) if job.get("input_dir") else None
        in_files = [Path(job["input_struct"])] if job.get("input_struct") else []
        meta = rfd4w.build_colab_rfd4_bundle(
            job_stage,
            shard_id=jid,
            job_cfg=rfd4_cfg,
            input_dir=in_dir_val,
            input_files=in_files,
        )
        return Path(meta["bundle_path"])

    # jtype == "md"
    in_struct = Path(job["input_struct"])
    af3_j = Path(job["af3_json"]) if job.get("af3_json") else None
    fb_c = Path(job["full_bare_cif"]) if job.get("full_bare_cif") else None
    mdp = dict(job.get("md_params") or {})
    md_mode = str(mdp.get("md_mode", "wave15_complex"))
    if md_mode == "wave15_complex":
        if af3_j is None or not af3_j.exists() or af3_j.stat().st_size == 0:
            raise FileNotFoundError(
                f"md wave15_complex job {jid!r} requires existing non-empty af3_json: {af3_j}"
            )
    if md_mode == "wave12_filter":
        stages_list = resolve_wave12_md_stages(
            mdp.get("stages"),
            apo_target_glycan_only=bool(mdp.get("apo_target_glycan_only", False)),
        )
        default_prefix = stages_list[0]
        raw_pref = mdp.get("stage_prefix")
        stage_prefix = default_prefix if raw_pref in (None, "", "wave15_complex") else str(raw_pref)
    else:
        stage_prefix = str(mdp.get("stage_prefix") or f"w15_{jid}")
        stages_list = list(mdp.get("stages") or [stage_prefix])
    chk_ns = mdw.resolve_wave15_checkpoint_cadence_ns(
        float(mdp.get("checkpoint_every_ns", 2.5)),
        wave15_production=(md_mode == "wave15_complex"),
    )
    job_cfg: dict[str, Any] = {
        "md_mode": md_mode,
        "shard_id": str(mdp.get("shard_id", jid)),
        "stage_prefix": stage_prefix,
        "input_struct_name": in_struct.name,
        "af3_json_name": af3_j.name if (af3_j and af3_j.exists()) else None,
        "full_bare_name": fb_c.name if (fb_c and fb_c.exists()) else None,
        "binder_chains": mdw.parse_binder_chains_spec(mdp.get("binder_chains", ["B"])),
        "target_chain": str(mdp.get("target_chain", "A")),
        "pca_padding_nm": float(mdp.get("pca_padding_nm", 1.0)),
        "track": str(mdp.get("track", "track4_polar")),
        "forcefield": str(mdp.get("forcefield", "amber_glycam_opc")),
        "backend": "openmm",
        "platform": "CUDA",
        "apo_target_glycan_only": bool(mdp.get("apo_target_glycan_only", False)),
        "stages": stages_list,
        "duration_ns": float(mdp.get("duration_ns", 100.0)),
        "smoke_ps": mdp.get("smoke_ps"),
        "checkpoint_every_ns": chk_ns,
        "resume_checkpoint": bool(mdp.get("resume_checkpoint", True)),
        "early_stop": bool(mdp.get("early_stop", True)),
        "early_stop_check_ns": float(mdp.get("early_stop_check_ns", 5.0)),
        "drive_checkpoint_remote": mdp.get("drive_checkpoint_remote"),
        "velocity_seed": int(mdp.get("velocity_seed", 101)),
        "seed_alpha16_rotamer": str(mdp.get("seed_alpha16_rotamer", "native")),
        "n_clusters": int(mdp.get("n_clusters", 5)),
    }
    meta = mdw.build_colab_md_bundle(
        job_stage,
        shard_id=jid,
        input_struct=in_struct,
        job_cfg=job_cfg,
        full_bare_cif=fb_c,
        af3_json=af3_j,
    )
    return Path(meta["bundle_path"])


# ---------------------------------------------------------------------------
# Slot State Machine & Pool Manager
# ---------------------------------------------------------------------------
@dataclass
class SlotState:
    """In-memory and persisted state of one persistent Colab VM slot."""

    slot_name: str
    is_extra_probe: bool = False
    state: str = "EMPTY"  # EMPTY | WARMING | IDLE | RUNNING
    session_name: str | None = None
    gpu_tier: str | None = None
    vram_gb: float = 0.0
    created_at_ts: float | None = None
    created_utc: str | None = None
    warm_af3: bool = False
    warm_md: bool = False
    warm_rfd4: bool = False
    warm_kind: str | None = None
    warm_remote_dir: str | None = None
    warm_log_offset: int = 0
    tools_uploaded: bool = False
    current_job_id: str | None = None
    current_job_type: str | None = None
    current_job_priority: str | None = None
    current_job_remote_dir: str | None = None
    current_job_log_offset: int = 0
    current_job_started_ts: float | None = None
    idle_since_ts: float | None = None
    idle_alert_emitted: bool = False
    completed_count: int = 0
    alloc_failures: int = 0
    next_alloc_retry_ts: float = 0.0
    consec_health_errors: int = 0
    dead_pid_polls: int = 0
    drain_for_upgrade: bool = False
    upgrade_window_active: bool = False
    upgrade_from_tier: str | None = None
    upgrade_window_until_ts: float = 0.0
    upgrade_fallback_pending: bool = False
    upgrade_cooldown_until_ts: float = 0.0
    hold_idle: bool = False
    last_telemetry: dict[str, Any] = field(default_factory=dict)

    @property
    def drain_after_current_job(self) -> bool:
        return self.drain_for_upgrade

    @drain_after_current_job.setter
    def drain_after_current_job(self, value: bool) -> None:
        self.drain_for_upgrade = bool(value)

    @property
    def effective_session_name(self) -> str:
        return str(self.session_name or self.slot_name)

    def to_status_dict(self, now_ts: float, *, idle_alert_s: float = DEFAULT_IDLE_ALERT_S) -> dict[str, Any]:
        vm_age_s = round(max(0.0, now_ts - self.created_at_ts), 1) if self.created_at_ts else 0.0
        idle_s = (
            round(max(0.0, now_ts - self.idle_since_ts), 1)
            if (self.state == "IDLE" and self.idle_since_ts is not None)
            else 0.0
        )
        idle_needs_work = bool(self.state == "IDLE" and idle_s > float(idle_alert_s))
        return {
            "slot_name": self.slot_name,
            "session_name": self.effective_session_name,
            "is_extra_probe": self.is_extra_probe,
            "state": self.state,
            "gpu_tier": self.gpu_tier,
            "vram_gb": self.vram_gb,
            "created_utc": self.created_utc,
            "vm_age_s": vm_age_s,
            "idle_seconds": idle_s,
            "idle_needs_work": idle_needs_work,
            "warm_af3": self.warm_af3,
            "warm_md": self.warm_md,
            "warm_rfd4": self.warm_rfd4,
            "current_job_id": self.current_job_id,
            "current_job_type": self.current_job_type,
            "current_job_priority": self.current_job_priority,
            "completed_count": self.completed_count,
            "alloc_failures": self.alloc_failures,
            "consec_health_errors": self.consec_health_errors,
            "drain_for_upgrade": self.drain_for_upgrade,
            "drain_after_current_job": self.drain_for_upgrade,
            "upgrade_window_active": self.upgrade_window_active,
            "upgrade_from_tier": self.upgrade_from_tier,
            "upgrade_fallback_pending": self.upgrade_fallback_pending,
            "hold_idle": self.hold_idle,
            "last_telemetry": self.last_telemetry,
        }


class ColabPoolManager:
    """Keep-warm Colab GPU pool manager driving persistent named slots across a queue directory."""

    def __init__(
        self,
        *,
        queue_dir: Path | None = None,
        status_json: Path | None = None,
        events_jsonl: Path | None = None,
        cu_ledger_json: Path | None = None,
        colab_bin: Path | None = None,
        colab_config: Path | None = None,
        slot_prefix: str = DEFAULT_SLOT_PREFIX,
        slot_names: Sequence[str] | None = None,
        max_slots: int = DEFAULT_MAX_SLOTS,
        max_vms: int | None = None,
        max_g4: int = DEFAULT_MAX_G4,
        max_a100: int = DEFAULT_MAX_A100,
        probe_extra_slots: bool = False,
        probe_cap_slots: int = DEFAULT_PROBE_CAP_SLOTS,
        gpu_priority: Sequence[str] | str = AF3_DEFAULT_WATERFALL,
        md_gpu_priority: Sequence[str] | str = MD_DEFAULT_WATERFALL,
        alloc_gpu_tiers: Sequence[str] | str | None = None,
        max_speed: bool | None = None,
        max_speed_flag_file: Path | None = None,
        daily_cu_target: float = DEFAULT_DAILY_CU_TARGET,
        upgrade_at_cap: bool = False,
        upgrade_lower_tiers: bool | None = None,
        upgrade_flag_file: Path | None = None,
        account_cap_reprobe_s: float = DEFAULT_ACCOUNT_CAP_REPROBE_S,
        upgrade_window_s: float = DEFAULT_UPGRADE_WINDOW_S,
        upgrade_retry_cooldown_s: float = DEFAULT_UPGRADE_RETRY_COOLDOWN_S,
        h100_g4_probe_interval_s: float = DEFAULT_H100_G4_PROBE_INTERVAL_S,
        h100_g4_shortage_cooldown_s: float = DEFAULT_H100_G4_SHORTAGE_COOLDOWN_S,
        h100_g4_proven_ttl_s: float = DEFAULT_H100_G4_PROVEN_TTL_S,
        parallel_alloc: bool = DEFAULT_PARALLEL_ALLOC,
        alloc_stagger_s: float = DEFAULT_ALLOC_STAGGER_S,
        throttle_workers: int = DEFAULT_THROTTLE_WORKERS,
        throttle_stagger_s: float = DEFAULT_THROTTLE_STAGGER_S,
        throttle_cooldown_s: float = DEFAULT_THROTTLE_COOLDOWN_S,
        idle_grace_min: float = DEFAULT_IDLE_GRACE_MIN,
        idle_alert_s: float = DEFAULT_IDLE_ALERT_S,
        auto_stop_on_idle: bool = False,
        drain: bool = False,
        proactive_alloc: bool = False,
        hold_new_vms_idle: bool = False,
        notify_imessage_on_alloc: bool = False,
        notify_desktop_popup: bool = False,
        alloc_notify_fn: Callable[[dict[str, Any]], Any] | None = None,
        popup_notify_fn: Callable[[dict[str, Any]], Any] | None = None,
        poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
        alloc_base_backoff_s: float = DEFAULT_ALLOC_BASE_BACKOFF_S,
        alloc_max_backoff_s: float = DEFAULT_ALLOC_MAX_BACKOFF_S,
        probe_backoff_s: float = DEFAULT_PROBE_BACKOFF_S,
        max_consec_health_errors: int = DEFAULT_MAX_CONSEC_HEALTH_ERRORS,
        gdrive_cache_remote: str | None = None,
        no_gdrive_cache: bool = False,
        rclone_bin: Path | None = None,
        rclone_conf: Path | None = None,
        af3_bin_cache: Path | None = None,
        work_af3_bin: str | None = None,
        chunk_mb: int = DEFAULT_CHUNK_MB,
        download_chunk_mb: int = DEFAULT_DOWNLOAD_CHUNK_MB,
        high_mem: bool = False,
        stop_vms_on_exit: bool = False,
        runner: Callable[..., Any] | None = None,
        clock_fn: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.queue_dir = Path(queue_dir) if queue_dir is not None else DEFAULT_QUEUE_DIR
        self.dirs = init_queue_dirs(self.queue_dir)
        self.status_json = Path(status_json) if status_json is not None else (self.queue_dir / "pool_status.json")
        self.events_jsonl = Path(events_jsonl) if events_jsonl is not None else (self.status_json.parent / "pool_events.jsonl")
        self.cu_ledger_json = Path(cu_ledger_json) if cu_ledger_json is not None else DEFAULT_CU_LEDGER_JSON
        self.state_file = self.queue_dir / "pool_state.json"
        self.colab_bin = Path(colab_bin) if colab_bin is not None else DEFAULT_COLAB_BIN
        self.colab_config = Path(colab_config) if colab_config is not None else DEFAULT_COLAB_CONFIG
        self.slot_prefix = str(slot_prefix)
        eff_max_vms = max_vms if max_vms is not None else max_slots
        self.max_vms = max(1, int(eff_max_vms))
        self.max_slots = self.max_vms
        self.max_g4 = max(0, int(max_g4))
        self.max_a100 = max(0, int(max_a100))
        self.probe_extra_slots = bool(probe_extra_slots)
        self.probe_cap_slots = max(self.max_vms, int(probe_cap_slots))
        self.gpu_priority = parse_gpu_priority_list(gpu_priority, high_end_only=False)
        self.md_gpu_priority = parse_gpu_priority_list(md_gpu_priority, high_end_only=True)
        self.max_speed_cli: bool | None = None if max_speed is None else bool(max_speed)
        self.max_speed_flag_file = (
            Path(max_speed_flag_file)
            if max_speed_flag_file is not None
            else (self.queue_dir / DEFAULT_MAX_SPEED_FLAG_FILENAME)
        )
        if alloc_gpu_tiers is None or (isinstance(alloc_gpu_tiers, str) and not alloc_gpu_tiers.strip()):
            self._raw_alloc_gpu_tiers: list[str] | None = None
        else:
            raw_items = (
                [x.strip() for x in alloc_gpu_tiers.split(",")]
                if isinstance(alloc_gpu_tiers, str)
                else [str(x).strip() for x in alloc_gpu_tiers]
            )
            self._raw_alloc_gpu_tiers = (
                parse_gpu_priority_list(raw_items, high_end_only=False) if any(raw_items) else None
            )
        self.daily_cu_target = max(0.0, float(daily_cu_target))
        self.target_hourly_cu = self.daily_cu_target / 24.0
        eff_upgrade_cap = bool(upgrade_at_cap or (upgrade_lower_tiers if upgrade_lower_tiers is not None else False))
        self.upgrade_at_cap = eff_upgrade_cap
        self.upgrade_lower_tiers = eff_upgrade_cap
        self.upgrade_flag_file = (
            Path(upgrade_flag_file)
            if upgrade_flag_file is not None
            else (self.queue_dir / DEFAULT_UPGRADE_FLAG_FILENAME)
        )
        self.legacy_upgrade_flag_file = self.queue_dir / LEGACY_UPGRADE_FLAG_FILENAME
        self.account_cap_reprobe_s = max(5.0, float(account_cap_reprobe_s))
        self.upgrade_window_s = max(0.0, float(upgrade_window_s))
        self.upgrade_retry_cooldown_s = max(0.0, float(upgrade_retry_cooldown_s))
        self.h100_g4_probe_interval_s = max(5.0, float(h100_g4_probe_interval_s))
        self.h100_g4_shortage_cooldown_s = max(5.0, float(h100_g4_shortage_cooldown_s))
        self.h100_g4_proven_ttl_s = max(10.0, float(h100_g4_proven_ttl_s))
        self.parallel_alloc = bool(parallel_alloc)
        self.alloc_stagger_s = max(0.0, float(alloc_stagger_s))
        self.throttle_workers = max(1, int(throttle_workers))
        self.throttle_stagger_s = max(0.0, float(throttle_stagger_s))
        self.throttle_cooldown_s = max(5.0, float(throttle_cooldown_s))
        self.idle_grace_s = max(0.0, float(idle_grace_min) * 60.0)
        self.idle_grace_min = float(idle_grace_min)
        self.idle_alert_s = max(0.0, float(idle_alert_s))
        self.auto_stop_on_idle = bool(auto_stop_on_idle)
        self.drain = bool(drain)
        self.proactive_alloc = bool(proactive_alloc)
        self.hold_new_vms_idle = bool(hold_new_vms_idle)
        self.notify_imessage_on_alloc = bool(notify_imessage_on_alloc)
        self.notify_desktop_popup = bool(notify_desktop_popup)
        self.alloc_notify_fn = alloc_notify_fn
        self.popup_notify_fn = popup_notify_fn
        self.poll_interval_s = max(0.1, float(poll_interval_s))
        self.alloc_base_backoff_s = max(1.0, float(alloc_base_backoff_s))
        self.alloc_max_backoff_s = max(self.alloc_base_backoff_s, float(alloc_max_backoff_s))
        self.probe_backoff_s = max(5.0, float(probe_backoff_s))
        self.max_consec_health_errors = max(1, int(max_consec_health_errors))
        self.chunk_bytes = int(chunk_mb) * 1024 * 1024
        self.download_chunk_bytes = max(1024, int(download_chunk_mb) * 1024 * 1024)
        self.high_mem = bool(high_mem)
        self.stop_vms_on_exit = bool(stop_vms_on_exit)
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
        self.last_usage: dict[str, Any] = {}
        self.extra_probe_blocked_until_ts: float = 0.0
        self.alloc_throttled_until_ts: float = 0.0
        self.at_account_cap: bool = False
        self.detected_account_cap: int | None = None
        self.account_cap_reprobe_at_ts: float = 0.0
        self.last_alloc_error_kind: str | None = None
        self.last_alloc_meta: dict[str, Any] = {}
        self.last_h100_g4_probe_ts: float = 0.0
        self.next_h100_g4_probe_ts: float = 0.0
        self.h100_g4_shortage_cooldown_until_ts: float = 0.0
        self.h100_g4_proven_until_ts: float = 0.0
        self.h100_g4_available_tiers: list[str] = []
        self.observed_shortage_tiers: set[str] = set()
        self.tier_shortage_until_ts: dict[str, float] = {}
        self.last_h100_g4_probe_result: dict[str, Any] = {}
        self.last_alloc_alert: dict[str, Any] = {}
        self._tick_adopted_slots: list[tuple[str, bool]] = []
        self._event_lock = threading.Lock()

        base_names = (
            [s.strip() for s in slot_names if s.strip()]
            if slot_names
            else [f"{self.slot_prefix}{i}" for i in range(1, self.max_slots + 1)]
        )
        self.slots: dict[str, SlotState] = {nm: SlotState(slot_name=nm, is_extra_probe=False) for nm in base_names}
        if self.probe_extra_slots:
            for idx in range(len(base_names) + 1, self.probe_cap_slots + 1):
                enm = f"{self.slot_prefix}{idx}"
                if enm not in self.slots:
                    self.slots[enm] = SlotState(slot_name=enm, is_extra_probe=True)

        self._load_persisted_state()
        if self._raw_alloc_gpu_tiers is not None:
            parse_alloc_gpu_tiers(self._raw_alloc_gpu_tiers, max_speed=self._is_max_speed_active())

    def _read_state_max_speed_override(self) -> bool:
        """Return True iff `pool_state.json` explicitly sets `max_speed` or `max_speed_override` truthy."""
        if not self.state_file.exists():
            return False
        try:
            raw = json.loads(self.state_file.read_text(encoding="utf-8"))
        except Exception:
            return False
        if not isinstance(raw, dict):
            return False
        val = raw.get("max_speed_override", raw.get("max_speed"))
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            return val.strip().lower() in {"1", "true", "yes", "on"}
        if isinstance(val, (int, float)):
            return bool(val)
        return False

    def _is_max_speed_active(self) -> bool:
        """Return True iff `MAX SPEED` mode (`G4 -> A100 -> L4`) is enabled via CLI, env, flag file, or pool state."""
        if self.max_speed_cli is False:
            return False
        return bool(
            self.max_speed_cli is True
            or parse_max_speed_env()
            or self.max_speed_flag_file.exists()
            or self._read_state_max_speed_override()
        )

    def _effective_alloc_gpu_tiers(self) -> list[str]:
        """Return currently permitted Colab allocation tiers (`G4,A100` default; `G4,A100,L4` in `MAX SPEED`)."""
        ms = self._is_max_speed_active()
        if self._raw_alloc_gpu_tiers is None:
            return list(default_alloc_tiers_for_mode(max_speed=ms))
        allowed = allowed_alloc_gpus_for_mode(max_speed=ms)
        return [g for g in self._raw_alloc_gpu_tiers if g in allowed]

    @property
    def alloc_gpu_tiers(self) -> list[str]:
        return self._effective_alloc_gpu_tiers()

    def _prefer_l4_over_a100(self) -> bool:
        return "L4" in self.gpu_priority and (
            "A100" not in self.gpu_priority or self.gpu_priority.index("L4") < self.gpu_priority.index("A100")
        )

    def _emit_event(self, event_type: str, *, now_ts: float | None = None, **fields: Any) -> None:
        ts = self.clock_fn() if now_ts is None else float(now_ts)
        try:
            append_pool_event(self.events_jsonl, event_type, now_ts=ts, lock=self._event_lock, **fields)
        except Exception as exc:
            LOGGER.warning("Failed writing pool event %s to %s: %s", event_type, self.events_jsonl, exc)

    def _load_persisted_state(self) -> None:
        if not self.state_file.exists():
            return
        try:
            raw = json.loads(self.state_file.read_text(encoding="utf-8"))
        except Exception:
            return
        self.at_account_cap = bool(raw.get("at_account_cap", False))
        det_cap = raw.get("detected_account_cap")
        self.detected_account_cap = int(det_cap) if det_cap is not None else None
        loaded_reprobe = float(raw.get("account_cap_reprobe_at_ts") or 0.0)
        if loaded_reprobe > 0.0:
            max_allowed = self.clock_fn() + self.account_cap_reprobe_s
            if loaded_reprobe > max_allowed:
                loaded_reprobe = max_allowed
        self.account_cap_reprobe_at_ts = loaded_reprobe
        self.last_alloc_error_kind = raw.get("last_alloc_error_kind")
        self.last_h100_g4_probe_ts = float(raw.get("last_h100_g4_probe_ts") or 0.0)
        self.next_h100_g4_probe_ts = float(raw.get("next_h100_g4_probe_ts") or 0.0)
        self.h100_g4_shortage_cooldown_until_ts = float(raw.get("h100_g4_shortage_cooldown_until_ts") or 0.0)
        self.h100_g4_proven_until_ts = float(raw.get("h100_g4_proven_until_ts") or 0.0)
        self.h100_g4_available_tiers = [
            normalize_gpu_tier(t)
            for t in (raw.get("h100_g4_available_tiers") or [])
            if normalize_gpu_tier(t) in OPPORTUNISTIC_H100_G4_SET
        ]
        self.observed_shortage_tiers = {
            normalize_gpu_tier(t)
            for t in (raw.get("observed_shortage_tiers") or [])
            if normalize_gpu_tier(t) != "UNKNOWN"
        }
        self.tier_shortage_until_ts = {
            normalize_gpu_tier(k): float(v)
            for k, v in (raw.get("tier_shortage_until_ts") or {}).items()
            if normalize_gpu_tier(k) != "UNKNOWN"
        }
        if isinstance(raw.get("last_h100_g4_probe_result"), dict):
            self.last_h100_g4_probe_result = dict(raw["last_h100_g4_probe_result"])
        if isinstance(raw.get("last_alloc_alert"), dict):
            self.last_alloc_alert = dict(raw["last_alloc_alert"])
        for sname, sdata in (raw.get("slots") or {}).items():
            if sname in self.slots and isinstance(sdata, dict):
                st = self.slots[sname]
                st.completed_count = int(sdata.get("completed_count", 0))
                st.upgrade_window_active = bool(sdata.get("upgrade_window_active", False))
                st.upgrade_from_tier = sdata.get("upgrade_from_tier")
                st.upgrade_window_until_ts = float(sdata.get("upgrade_window_until_ts") or 0.0)
                st.upgrade_fallback_pending = bool(sdata.get("upgrade_fallback_pending", False))
                st.upgrade_cooldown_until_ts = float(sdata.get("upgrade_cooldown_until_ts") or 0.0)
                if sdata.get("state") in ("IDLE", "WARMING", "RUNNING"):
                    st.state = str(sdata["state"])
                    st.session_name = sdata.get("session_name")
                    st.gpu_tier = sdata.get("gpu_tier")
                    st.vram_gb = float(sdata.get("vram_gb", 0.0))
                    st.created_at_ts = sdata.get("created_at_ts")
                    st.created_utc = sdata.get("created_utc")
                    st.warm_af3 = bool(sdata.get("warm_af3", False))
                    st.warm_md = bool(sdata.get("warm_md", False))
                    st.warm_rfd4 = bool(sdata.get("warm_rfd4", False))
                    st.warm_kind = sdata.get("warm_kind")
                    st.warm_remote_dir = sdata.get("warm_remote_dir")
                    st.tools_uploaded = bool(sdata.get("tools_uploaded", False))
                    st.current_job_id = sdata.get("current_job_id")
                    st.current_job_type = sdata.get("current_job_type")
                    st.current_job_priority = sdata.get("current_job_priority")
                    st.current_job_remote_dir = sdata.get("current_job_remote_dir")
                    st.idle_since_ts = sdata.get("idle_since_ts")
                    st.idle_alert_emitted = bool(sdata.get("idle_alert_emitted", False))
                    st.hold_idle = bool(sdata.get("hold_idle", False)) if self.hold_new_vms_idle else False
                    st.drain_for_upgrade = bool(
                        sdata.get("drain_for_upgrade", sdata.get("drain_after_current_job", False))
                    )
                    if normalize_gpu_tier(st.gpu_tier) == "L4":
                        st.drain_for_upgrade = False
                elif normalize_gpu_tier(st.upgrade_from_tier) == "L4":
                    st.upgrade_window_active = False
                    st.upgrade_fallback_pending = False
                    st.upgrade_from_tier = None
                    st.upgrade_window_until_ts = 0.0

    def _save_persisted_state(self) -> None:
        state_override = self._read_state_max_speed_override()
        payload = {
            "updated_utc": utc_now_str(self.clock_fn()),
            "max_speed_active": self._is_max_speed_active(),
            "at_account_cap": self.at_account_cap,
            "detected_account_cap": self.detected_account_cap,
            "account_cap_reprobe_at_ts": self.account_cap_reprobe_at_ts,
            "last_alloc_error_kind": self.last_alloc_error_kind,
            "last_h100_g4_probe_ts": self.last_h100_g4_probe_ts,
            "next_h100_g4_probe_ts": self.next_h100_g4_probe_ts,
            "h100_g4_shortage_cooldown_until_ts": self.h100_g4_shortage_cooldown_until_ts,
            "h100_g4_proven_until_ts": self.h100_g4_proven_until_ts,
            "h100_g4_available_tiers": list(self.h100_g4_available_tiers),
            "observed_shortage_tiers": sorted(self.observed_shortage_tiers),
            "tier_shortage_until_ts": dict(self.tier_shortage_until_ts),
            "last_h100_g4_probe_result": dict(self.last_h100_g4_probe_result),
            "last_alloc_alert": dict(self.last_alloc_alert),
            "slots": {nm: asdict(st) for nm, st in self.slots.items()},
        }
        if state_override:
            payload["max_speed_override"] = True
        _atomic_write_json(self.state_file, payload)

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

    def _exec_py(
        self,
        slot_name: str,
        py_code: str,
        *,
        timeout_s: float = 30.0,
    ) -> Any:
        cmd = optc.build_colab_exec_cmd(self.colab_bin, self.colab_config, slot_name, timeout_s=timeout_s)
        return self._run_cmd(cmd, input_text=py_code, timeout_s=timeout_s + 15.0)

    def _probe_remote_slot(self, slot: SlotState) -> dict[str, Any] | None:
        sess = slot.effective_session_name
        try:
            proc = self._exec_py(sess, build_remote_probe_py(), timeout_s=30.0)
        except Exception:
            return None
        if getattr(proc, "returncode", 1) != 0:
            return None
        for ln in (getattr(proc, "stdout", "") or "").splitlines():
            if ln.startswith("__PROBE_JSON__="):
                try:
                    return json.loads(ln.split("=", 1)[1])
                except Exception:
                    return None
        return None

    def _query_sessions(self) -> dict[str, dict[str, Any]] | None:
        try:
            proc = self._run_cmd(build_colab_sessions_cmd(self.colab_bin, self.colab_config), timeout_s=45.0)
        except Exception as exc:
            LOGGER.warning("Transient colab sessions error: %s", exc)
            return None
        if getattr(proc, "returncode", 1) != 0:
            return None
        return parse_colab_sessions_output(getattr(proc, "stdout", "") or "")

    def _query_usage(self) -> dict[str, Any]:
        now_ts = self.clock_fn()
        try:
            proc = self._run_cmd(build_colab_usage_cmd(self.colab_bin, self.colab_config), timeout_s=30.0)
            if getattr(proc, "returncode", 1) == 0:
                parsed = parse_colab_usage_output(getattr(proc, "stdout", "") or "")
                ledger_info = update_cu_ledger(self.cu_ledger_json, parsed.get("balance_cu"), now_ts=now_ts)
                parsed.update(ledger_info)
                parsed["stale"] = False
                self.last_usage = parsed
                return parsed
        except Exception as exc:
            LOGGER.warning("Transient colab usage error: %s", exc)
        if self.last_usage:
            stale = dict(self.last_usage)
            stale["stale"] = True
            return stale
        ledger_info = update_cu_ledger(self.cu_ledger_json, None, now_ts=now_ts)
        return {
            "balance_cu": None,
            "usage_rate_cu_hr": None,
            "active_assignments": None,
            **ledger_info,
            "stale": True,
        }

    def _verify_session_alive(self, slot_name: str) -> bool:
        try:
            proc = self._run_cmd(build_colab_status_cmd(self.colab_bin, self.colab_config, slot_name), timeout_s=30.0)
        except Exception:
            return False
        out = ((getattr(proc, "stdout", "") or "") + "\n" + (getattr(proc, "stderr", "") or ""))
        if getattr(proc, "returncode", 1) != 0 or _is_terminal_session_error(out):
            return False
        return f"[{slot_name}]" in out

    def _handle_dead_slot(self, slot: SlotState, *, reason: str, now_ts: float | None = None) -> None:
        sess = slot.effective_session_name
        lost_job_id = slot.current_job_id
        lost_tier = slot.gpu_tier
        LOGGER.warning("Detected dead/lost slot %s (session=%s, %s); recovering...", slot.slot_name, sess, reason)
        if lost_job_id:
            try:
                outcome, dst = requeue_job(
                    self.queue_dir,
                    lost_job_id,
                    reason=reason,
                    infra_failure=True,
                )
                LOGGER.info("Recovered interrupted job %s -> %s (%s)", lost_job_id, outcome, dst)
            except FileNotFoundError:
                pass
        try:
            self._run_cmd(optc.build_colab_stop_cmd(self.colab_bin, self.colab_config, sess), timeout_s=30.0)
        except Exception:
            pass
        self._emit_event(
            "slot_lost",
            now_ts=now_ts,
            slot_id=slot.slot_name,
            session=sess,
            gpu_tier=lost_tier,
            reason=reason,
            interrupted_job_id=lost_job_id,
        )
        self._reset_slot(slot)

    def _reset_slot(self, slot: SlotState) -> None:
        slot.state = "EMPTY"
        slot.session_name = None
        slot.gpu_tier = None
        slot.vram_gb = 0.0
        slot.created_at_ts = None
        slot.created_utc = None
        slot.warm_af3 = False
        slot.warm_md = False
        slot.warm_rfd4 = False
        slot.warm_kind = None
        slot.warm_remote_dir = None
        slot.warm_log_offset = 0
        slot.tools_uploaded = False
        slot.current_job_id = None
        slot.current_job_type = None
        slot.current_job_priority = None
        slot.current_job_remote_dir = None
        slot.current_job_log_offset = 0
        slot.current_job_started_ts = None
        slot.idle_since_ts = None
        slot.idle_alert_emitted = False
        slot.consec_health_errors = 0
        slot.dead_pid_polls = 0
        slot.drain_for_upgrade = False
        slot.hold_idle = False
        slot.last_telemetry = {}

    def _find_slot_by_name_or_session(self, name: str) -> SlotState | None:
        if name in self.slots:
            return self.slots[name]
        for s in self.slots.values():
            if s.session_name == name:
                return s
        return None

    def stop_slot(self, slot_name: str) -> bool:
        """Wipe ephemeral weights/secrets on `slot_name` (or its active session) and run `colab stop -s <session>`."""
        slot = self._find_slot_by_name_or_session(slot_name)
        sess = slot.effective_session_name if slot is not None else slot_name
        if slot is not None and slot.current_job_id:
            try:
                requeue_job(self.queue_dir, slot.current_job_id, reason="slot_stopped")
            except FileNotFoundError:
                pass
        try:
            self._exec_py(sess, build_remote_wipe_all_py(), timeout_s=30.0)
        except Exception:
            pass
        stopped_ok = False
        try:
            proc = self._run_cmd(optc.build_colab_stop_cmd(self.colab_bin, self.colab_config, sess), timeout_s=45.0)
            stopped_ok = getattr(proc, "returncode", 1) == 0
        except Exception:
            stopped_ok = False
        if slot is not None:
            self._reset_slot(slot)
        self._save_persisted_state()
        return stopped_ok

    def stop_all_slots(self) -> list[str]:
        """Wipe and stop all currently live slots cleanly."""
        stopped: list[str] = []
        live_sessions = self._query_sessions() or {}
        stopped_sessions: set[str] = set()
        for nm, slot in self.slots.items():
            sess = slot.effective_session_name
            if slot.state != "EMPTY" or sess in live_sessions or nm in live_sessions:
                self.stop_slot(nm)
                stopped.append(nm)
                stopped_sessions.add(sess)
                stopped_sessions.add(nm)
        for nm in sorted(live_sessions):
            if nm not in stopped_sessions and nm.startswith(self.slot_prefix):
                self.stop_slot(nm)
                stopped.append(nm)
                stopped_sessions.add(nm)
        return stopped

    def _adopt_existing_session(self, slot: SlotState, sess_name: str, info: Mapping[str, Any], now_ts: float) -> None:
        slot.session_name = sess_name
        probe = self._probe_remote_slot(slot) or {}
        probed_tier = normalize_gpu_tier(probe.get("gpu_name"))
        if probed_tier == "UNKNOWN":
            probed_tier = normalize_gpu_tier(info.get("gpu_tier"))
        slot.gpu_tier = probed_tier
        slot.vram_gb = float(probe.get("vram_gb") or GPU_VRAM_GB_BY_TIER.get(slot.gpu_tier or "", 0.0))
        slot.warm_af3 = bool(probe.get("warm_af3", False))
        slot.warm_md = bool(probe.get("warm_md", False))
        slot.warm_rfd4 = bool(probe.get("warm_rfd4", False))
        slot.created_at_ts = slot.created_at_ts or now_ts
        slot.created_utc = slot.created_utc or utc_now_str(now_ts)
        slot.state = "IDLE"
        slot.idle_since_ts = now_ts
        slot.idle_alert_emitted = False
        self._emit_event(
            "vm_adopted",
            now_ts=now_ts,
            slot_id=slot.slot_name,
            session=sess_name,
            gpu_tier=slot.gpu_tier,
            vram_gb=slot.vram_gb,
        )
        LOGGER.info(
            "Adopted live session %s -> slot=%s (gpu=%s, warm_af3=%s, warm_md=%s, warm_rfd4=%s)",
            sess_name, slot.slot_name, slot.gpu_tier, slot.warm_af3, slot.warm_md, slot.warm_rfd4,
        )

    def _reconcile_sessions(self, live_sessions: dict[str, dict[str, Any]] | None, now_ts: float) -> None:
        if live_sessions is None:
            return
        # 1) Detect dead slots that disappeared from colab sessions
        tracked_sessions: set[str] = set()
        for slot in self.slots.values():
            if slot.state != "EMPTY":
                sess = slot.effective_session_name
                if sess not in live_sessions:
                    self._handle_dead_slot(slot, reason="session_missing_from_colab_sessions", now_ts=now_ts)
                else:
                    tracked_sessions.add(sess)

        # 2) Seamlessly adopt already-live sessions matching our named/prefixed slots without re-allocating or killing them
        unclaimed = {nm: info for nm, info in live_sessions.items() if nm not in tracked_sessions}
        # Pass A: exact match on persisted session_name or slot_name
        for slot in self.slots.values():
            if slot.state != "EMPTY":
                continue
            cand = None
            if slot.session_name and slot.session_name in unclaimed:
                cand = slot.session_name
            elif slot.slot_name in unclaimed:
                cand = slot.slot_name
            if cand is not None:
                info = unclaimed.pop(cand)
                self._adopt_existing_session(slot, cand, info, now_ts)
                tracked_sessions.add(cand)

        # Pass B: match parallel-race session names (<slot_name>-<tier>)
        for slot in self.slots.values():
            if slot.state != "EMPTY":
                continue
            pref = f"{slot.slot_name}-"
            matched = next((nm for nm in sorted(unclaimed) if nm.startswith(pref)), None)
            if matched is not None:
                info = unclaimed.pop(matched)
                self._adopt_existing_session(slot, matched, info, now_ts)
                tracked_sessions.add(matched)

        # Pass C: adopt any remaining live `<slot_prefix>*` sessions into remaining EMPTY slots
        for nm in sorted(list(unclaimed)):
            if not nm.startswith(self.slot_prefix):
                continue
            target_slot = next((s for s in self.slots.values() if s.state == "EMPTY"), None)
            if target_slot is None:
                break
            info = unclaimed.pop(nm)
            self._adopt_existing_session(target_slot, nm, info, now_ts)
            tracked_sessions.add(nm)

        # 3) Reconcile any orphaned running/*.json files whose slot is gone or no longer running them
        qstate = list_queue_state(self.queue_dir)
        claimed_ids = {s.current_job_id for s in self.slots.values() if s.current_job_id}
        for rjob in qstate["running"]:
            jid = str(rjob["job_id"])
            if jid in claimed_ids:
                continue
            aslot = str(rjob.get("assigned_slot") or "")
            s = self._find_slot_by_name_or_session(aslot) if aslot else None
            if s is not None and s.state != "EMPTY":
                s.state = "RUNNING"
                s.current_job_id = jid
                s.current_job_type = normalize_job_type(str(rjob["job_type"]))
                s.current_job_priority = str(rjob.get("priority", "normal"))
                s.current_job_remote_dir = f"{REMOTE_POOL_JOBS_DIR}/{jid}"
                s.current_job_started_ts = s.current_job_started_ts or now_ts
                s.idle_since_ts = None
                s.idle_alert_emitted = False
            else:
                requeue_job(self.queue_dir, jid, reason="orphaned_running_job_on_startup", infra_failure=True)

    def _poll_detached_once(
        self,
        slot: SlotState,
        remote_dir: str,
        log_offset: int,
        job_log_path: Path | None = None,
    ) -> tuple[str, int | None, int]:
        """Run one non-blocking `colab exec` poll on `remote_dir`. Returns `(status, exit_code, new_log_offset)` where status in `'running'|'done'|'dead_pid'|'transient_err'|'session_lost'`."""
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
            proc = self._exec_py(slot.effective_session_name, probe_py, timeout_s=30.0)
        except subprocess.TimeoutExpired:
            slot.consec_health_errors += 1
            return "transient_err", None, log_offset
        except Exception:
            slot.consec_health_errors += 1
            return "transient_err", None, log_offset

        stdout = getattr(proc, "stdout", "") or ""
        stderr = getattr(proc, "stderr", "") or ""
        combined = stdout + "\n" + stderr
        if getattr(proc, "returncode", 1) != 0:
            slot.consec_health_errors += 1
            if _is_terminal_session_error(combined):
                return "session_lost", None, log_offset
            return "transient_err", None, log_offset

        slot.consec_health_errors = 0
        exit_code: int | None = None
        alive = True
        new_offset = int(log_offset)
        new_lines: list[str] = []
        for raw_ln in stdout.splitlines():
            if raw_ln.startswith("__EXIT_CODE__="):
                val = raw_ln.split("=", 1)[1].strip()
                if val.lstrip("-").isdigit():
                    exit_code = int(val)
            elif raw_ln.startswith("__ALIVE__="):
                alive = raw_ln.split("=", 1)[1].strip() == "1"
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
            slot.dead_pid_polls = 0
            return "done", exit_code, new_offset
        if not alive:
            slot.dead_pid_polls += 1
            if slot.dead_pid_polls >= 2:
                return "dead_pid", None, new_offset
        else:
            slot.dead_pid_polls = 0
        return "running", None, new_offset

    def _ensure_remote_pool_tools(self, slot: SlotState) -> None:
        if slot.tools_uploaded:
            return
        sess = slot.effective_session_name
        tools_tar = build_pool_tools_bundle(self.dirs["stage"])
        remote_tar = "/tmp/pool_tools_bundle.tar.gz"
        upload_file_chunked_safe(
            self.colab_bin,
            self.colab_config,
            sess,
            tools_tar,
            remote_tar,
            chunk_bytes=self.chunk_bytes,
            scratch_dir=self.dirs["stage"],
            runner=self.runner,
            sleep_fn=self.sleep_fn,
        )
        unpack_py = (
            "import pathlib, tarfile\n"
            f"d = pathlib.Path({REMOTE_POOL_TOOLS_DIR!r})\n"
            "d.mkdir(parents=True, exist_ok=True)\n"
            f"with tarfile.open({remote_tar!r}, 'r:gz') as tf:\n"
            "    tf.extractall(d)\n"
            "print('POOL_TOOLS_READY')\n"
        )
        optc.run_colab_cmd_with_retry(
            optc.build_colab_exec_cmd(self.colab_bin, self.colab_config, sess, timeout_s=30.0),
            input_text=unpack_py,
            max_retries=2,
            timeout_s=45.0,
            runner=self.runner,
            sleep_fn=self.sleep_fn,
        )
        slot.tools_uploaded = True

    def _ensure_gdrive_rclone_if_enabled(self, slot: SlotState) -> None:
        if not self.gdrive_cfg["enabled"]:
            return
        upload_rclone_to_slot_if_missing(
            self.colab_bin,
            self.colab_config,
            slot.effective_session_name,
            local_rclone_bin=self.rclone_bin,
            local_rclone_conf=self.rclone_conf,
            chunk_bytes=self.chunk_bytes,
            scratch_dir=self.dirs["stage"],
            runner=self.runner,
            sleep_fn=self.sleep_fn,
        )

    def _start_warmup(self, slot: SlotState, kind: str, now_ts: float) -> None:
        """Start one-time detached warmup (`'af3'`, `'md'`, or `'rfd4'`) on `slot` if marker not already verified."""
        sess = slot.effective_session_name
        # Fast remote marker check first so adopted/already-warm VMs NEVER re-download!
        probe = self._probe_remote_slot(slot)
        if probe is not None:
            slot.warm_af3 = bool(probe.get("warm_af3", slot.warm_af3))
            slot.warm_md = bool(probe.get("warm_md", slot.warm_md))
            slot.warm_rfd4 = bool(probe.get("warm_rfd4", slot.warm_rfd4))
        if (kind == "af3" and slot.warm_af3) or (kind == "md" and slot.warm_md) or (kind == "rfd4" and slot.warm_rfd4):
            slot.state = "IDLE"
            slot.idle_since_ts = slot.idle_since_ts or now_ts
            return

        self._ensure_remote_pool_tools(slot)
        self._ensure_gdrive_rclone_if_enabled(slot)
        gdrive_remote = self.gdrive_cfg["remote"] if self.gdrive_cfg["enabled"] else None

        if kind == "af3":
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
                upload_file_chunked_safe(
                    self.colab_bin,
                    self.colab_config,
                    sess,
                    af3_local,
                    f"{REMOTE_AF3_MODELS_DIR}/af3.bin",
                    chunk_bytes=self.chunk_bytes,
                    scratch_dir=self.dirs["stage"],
                    runner=self.runner,
                    sleep_fn=self.sleep_fn,
                )
            remote_dir = "/content/pool_warm_af3"
            body = build_remote_af3_warmup_body(gdrive_cache_remote=gdrive_remote)
        elif kind == "rfd4":
            remote_dir = "/content/pool_warm_rfd4"
            body = build_remote_rfd4_warmup_body(gdrive_cache_remote=gdrive_remote)
        else:
            remote_dir = "/content/pool_warm_md"
            body = build_remote_md_warmup_body(gdrive_cache_remote=gdrive_remote)

        launch_py = optc.build_detached_launch_py(remote_dir, body)
        optc.run_colab_cmd_with_retry(
            optc.build_colab_exec_cmd(self.colab_bin, self.colab_config, sess, timeout_s=30.0),
            input_text=launch_py,
            max_retries=3,
            timeout_s=60.0,
            runner=self.runner,
            sleep_fn=self.sleep_fn,
        )
        slot.state = "WARMING"
        slot.warm_kind = kind
        slot.warm_remote_dir = remote_dir
        slot.warm_log_offset = 0
        slot.idle_since_ts = None
        slot.idle_alert_emitted = False
        LOGGER.info("Started one-time %s warmup on %s (session=%s, gpu=%s)", kind.upper(), slot.slot_name, sess, slot.gpu_tier)

    def _poll_warming_slot(self, slot: SlotState, now_ts: float) -> None:
        assert slot.warm_remote_dir and slot.warm_kind
        sess = slot.effective_session_name
        log_p = self.dirs["logs"] / f"{slot.slot_name}_warm_{slot.warm_kind}.log"
        status, exit_code, new_off = self._poll_detached_once(slot, slot.warm_remote_dir, slot.warm_log_offset, log_p)
        slot.warm_log_offset = new_off
        if status == "running":
            return
        if status == "transient_err":
            if slot.consec_health_errors >= self.max_consec_health_errors and not self._verify_session_alive(sess):
                self._handle_dead_slot(slot, reason="lost_during_warmup", now_ts=now_ts)
            return
        if status in ("session_lost", "dead_pid") or (status == "done" and exit_code != 0):
            reason = f"warmup_{slot.warm_kind}_failed_rc_{exit_code}" if status == "done" else f"warmup_{status}"
            self._handle_dead_slot(slot, reason=reason, now_ts=now_ts)
            return

        # Warmup exited 0 -> stamp verified
        if slot.warm_kind == "af3":
            slot.warm_af3 = True
        elif slot.warm_kind == "rfd4":
            slot.warm_rfd4 = True
        else:
            slot.warm_md = True
        LOGGER.info(
            "Warmup %s complete on %s (warm_af3=%s, warm_md=%s, warm_rfd4=%s)",
            slot.warm_kind, slot.slot_name, slot.warm_af3, slot.warm_md, slot.warm_rfd4,
        )
        slot.warm_kind = None
        slot.warm_remote_dir = None
        slot.warm_log_offset = 0
        slot.state = "IDLE"
        slot.idle_since_ts = now_ts
        slot.idle_alert_emitted = False

    def _dispatch_job_to_slot(self, slot: SlotState, job: Mapping[str, Any], now_ts: float) -> bool:
        jid = str(job["job_id"])
        jtype = normalize_job_type(str(job["job_type"]))
        sess = slot.effective_session_name
        need_warm = "md" if jtype == "md" else ("rfd4" if jtype == "rfd4" else "af3")
        if (
            (need_warm == "af3" and not slot.warm_af3)
            or (need_warm == "md" and not slot.warm_md)
            or (need_warm == "rfd4" and not slot.warm_rfd4)
        ):
            # Trigger one-time warmup WITHOUT claiming/removing job yet (or claim after warm);
            # double-check remote probe inside _start_warmup to skip if marker already exists!
            try:
                self._start_warmup(slot, need_warm, now_ts)
            except Exception as exc:
                LOGGER.exception("Warmup start error on slot %s for %s: %s", slot.slot_name, need_warm, exc)
                if not self._verify_session_alive(sess):
                    self._handle_dead_slot(slot, reason=f"warmup_start_error: {exc}")
                else:
                    slot.warm_kind = None
                    slot.warm_remote_dir = None
                    slot.warm_log_offset = 0
                    slot.state = "IDLE"
                    slot.idle_since_ts = slot.idle_since_ts or now_ts
                return False
            if slot.state == "WARMING":
                return False

        claimed = claim_job(self.queue_dir, jid, slot_name=slot.slot_name, gpu_tier=slot.gpu_tier or "UNKNOWN")
        if claimed is None:
            return False

        try:
            bundle = prepare_job_bundle(claimed, self.dirs["stage"])
            jroot = f"{REMOTE_POOL_JOBS_DIR}/{jid}"
            upload_file_chunked_safe(
                self.colab_bin,
                self.colab_config,
                sess,
                bundle,
                f"{jroot}/job_bundle.tar.gz",
                chunk_bytes=self.chunk_bytes,
                scratch_dir=self.dirs["stage"],
                runner=self.runner,
                sleep_fn=self.sleep_fn,
            )
            if jtype == "md":
                self._ensure_gdrive_rclone_if_enabled(slot)
            gdrive_remote = self.gdrive_cfg["remote"] if self.gdrive_cfg["enabled"] else None
            body = build_remote_job_body(
                claimed,
                gdrive_cache_remote=gdrive_remote,
                download_chunk_bytes=self.download_chunk_bytes,
            )
            launch_py = optc.build_detached_launch_py(jroot, body)
            optc.run_colab_cmd_with_retry(
                optc.build_colab_exec_cmd(self.colab_bin, self.colab_config, sess, timeout_s=30.0),
                input_text=launch_py,
                max_retries=3,
                timeout_s=60.0,
                runner=self.runner,
                sleep_fn=self.sleep_fn,
            )
        except Exception as exc:
            LOGGER.error("Failed dispatching job %s to %s: %s", jid, slot.slot_name, exc)
            requeue_job(self.queue_dir, jid, reason=f"dispatch_error: {exc}", infra_failure=True)
            if not self._verify_session_alive(sess):
                self._handle_dead_slot(slot, reason="session_lost_on_dispatch", now_ts=now_ts)
            return False

        slot.state = "RUNNING"
        slot.current_job_id = jid
        slot.current_job_type = jtype
        slot.current_job_priority = str(claimed.get("priority", "normal"))
        slot.current_job_remote_dir = f"{REMOTE_POOL_JOBS_DIR}/{jid}"
        slot.current_job_log_offset = 0
        slot.current_job_started_ts = now_ts
        slot.idle_since_ts = None
        slot.idle_alert_emitted = False
        slot.dead_pid_polls = 0
        slot.last_telemetry = {}
        self._emit_event(
            "job_started",
            now_ts=now_ts,
            slot_id=slot.slot_name,
            session=sess,
            gpu_tier=slot.gpu_tier,
            job_id=jid,
            job_type=jtype,
            priority=slot.current_job_priority,
        )
        LOGGER.info(
            "Dispatched job=%s type=%s prio=%s -> slot=%s (session=%s, gpu=%s, warm_af3=%s, warm_md=%s, warm_rfd4=%s)",
            jid, jtype, slot.current_job_priority, slot.slot_name, sess, slot.gpu_tier, slot.warm_af3, slot.warm_md, slot.warm_rfd4,
        )
        return True

    def _finalize_completed_job(self, slot: SlotState, now_ts: float, *, exit_code: int = 0) -> None:
        jid = slot.current_job_id
        assert jid is not None and slot.current_job_remote_dir is not None
        sess = slot.effective_session_name
        jtype = slot.current_job_type
        rdir = self.dirs["running"] / f"{jid}.json"
        job = json.loads(rdir.read_text(encoding="utf-8"))
        out_dir = Path(job["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        res_tar = out_dir / f"{jid}_results.tar.gz"

        try:
            dl_meta = download_file_chunked_safe(
                self.colab_bin,
                self.colab_config,
                sess,
                slot.current_job_remote_dir,
                res_tar,
                runner=self.runner,
                sleep_fn=self.sleep_fn,
            )
            if res_tar.exists() and res_tar.stat().st_size > 0:
                with tarfile.open(res_tar, "r:gz") as tf:
                    tf.extractall(out_dir)
            # Clean up ONLY this job's remote scratch dir (NEVER touch warm af3_env / af3_models / openmm_cuda_env!)
            # Best-effort only: download+extract already succeeded, so a cleanup timeout must never requeue the job.
            try:
                self._exec_py(
                    sess,
                    f"import shutil; shutil.rmtree({slot.current_job_remote_dir!r}, ignore_errors=True); print('CLEAN_JOB_OK')",
                    timeout_s=30.0,
                )
            except Exception as cleanup_exc:
                LOGGER.warning(
                    "Non-fatal remote scratch cleanup failure for completed job %s on %s: %s",
                    jid,
                    slot.slot_name,
                    cleanup_exc,
                )
            early_stop_payload: dict[str, Any] | None = None
            es_cand = out_dir / "early_stop.json"
            if not es_cand.exists():
                es_cand_found = next(out_dir.rglob("early_stop.json"), None)
                if es_cand_found is not None:
                    es_cand = es_cand_found
            if es_cand.exists():
                try:
                    loaded_es = json.loads(es_cand.read_text(encoding="utf-8"))
                    if isinstance(loaded_es, dict):
                        early_stop_payload = loaded_es
                except Exception:
                    early_stop_payload = {"early_stopped": True, "early_stop_json": str(es_cand)}
            is_early_stop = (int(exit_code) == int(mdw.EARLY_STOP_EXIT_CODE)) or bool(
                early_stop_payload and early_stop_payload.get("early_stopped")
            )
            final_status = "done_early_stop" if is_early_stop else "done"
            complete_job(
                self.queue_dir,
                jid,
                status=final_status,
                early_stop=early_stop_payload,
                result_summary={
                    "slot_name": slot.slot_name,
                    "session_name": sess,
                    "gpu_tier": slot.gpu_tier,
                    "output_dir": str(out_dir),
                    "results_tar": str(res_tar),
                    "download": dl_meta,
                    "early_stopped": is_early_stop,
                },
            )
            slot.completed_count += 1
            self._emit_event(
                "job_early_stopped" if is_early_stop else "job_completed",
                now_ts=now_ts,
                slot_id=slot.slot_name,
                session=sess,
                gpu_tier=slot.gpu_tier,
                job_id=jid,
                job_type=jtype,
                output_dir=str(out_dir),
                completed_count=slot.completed_count,
                early_stop=early_stop_payload,
            )
            if is_early_stop:
                LOGGER.info(
                    "Job %s early-stopped cleanly on %s (reason=%s) -> %s",
                    jid,
                    slot.slot_name,
                    (early_stop_payload or {}).get("reason"),
                    out_dir,
                )
            else:
                LOGGER.info("Job %s completed cleanly on %s -> %s", jid, slot.slot_name, out_dir)
        except Exception as exc:
            LOGGER.error("Download/finalize failed for job %s on %s: %s", jid, slot.slot_name, exc)
            requeue_job(self.queue_dir, jid, reason=f"download_error: {exc}", infra_failure=True)
            if not self._verify_session_alive(sess):
                self._handle_dead_slot(slot, reason="session_lost_on_download", now_ts=now_ts)
                return
        finally:
            slot.current_job_id = None
            slot.current_job_type = None
            slot.current_job_priority = None
            slot.current_job_remote_dir = None
            slot.current_job_log_offset = 0
            slot.current_job_started_ts = None
            slot.last_telemetry = {}
            if slot.state != "EMPTY":
                slot.state = "IDLE"
                slot.idle_since_ts = now_ts
                slot.idle_alert_emitted = False

    def _poll_running_slot(self, slot: SlotState, now_ts: float) -> None:
        assert slot.current_job_id and slot.current_job_remote_dir
        jid = slot.current_job_id
        sess = slot.effective_session_name
        log_p = self.dirs["logs"] / f"{jid}.log"
        status, exit_code, new_off = self._poll_detached_once(
            slot, slot.current_job_remote_dir, slot.current_job_log_offset, log_p
        )
        slot.current_job_log_offset = new_off
        if status == "running":
            return
        if status == "transient_err":
            if slot.consec_health_errors >= self.max_consec_health_errors and not self._verify_session_alive(sess):
                self._handle_dead_slot(slot, reason="dead_vm_consecutive_poll_errors", now_ts=now_ts)
            return
        if status in ("session_lost", "dead_pid"):
            self._handle_dead_slot(slot, reason=f"worker_{status}", now_ts=now_ts)
            return
        if status == "done":
            if exit_code not in (0, int(mdw.EARLY_STOP_EXIT_CODE)):
                elapsed_s = (now_ts - slot.current_job_started_ts) if slot.current_job_started_ts is not None else None
                cleanup_lost = False
                try:
                    proc_clean = self._exec_py(
                        sess,
                        f"import shutil; shutil.rmtree({slot.current_job_remote_dir!r}, ignore_errors=True); print('CLEAN_FAILED_JOB_OK')",
                        timeout_s=30.0,
                    )
                    clean_txt = (getattr(proc_clean, "stdout", "") or "") + "\n" + (getattr(proc_clean, "stderr", "") or "")
                    if getattr(proc_clean, "returncode", 1) != 0 and _is_terminal_session_error(clean_txt):
                        cleanup_lost = True
                except Exception:
                    cleanup_lost = True
                session_alive = (not cleanup_lost) and self._verify_session_alive(sess)
                if not session_alive:
                    self._handle_dead_slot(slot, reason=f"worker_exit_{exit_code}_session_lost", now_ts=now_ts)
                    return
                reason = f"remote_worker_exit_{exit_code}"
                is_infra = is_infra_requeue_reason(
                    reason,
                    exit_code=exit_code,
                    elapsed_s=elapsed_s,
                    session_alive=session_alive,
                )
                requeue_job(self.queue_dir, jid, reason=reason, infra_failure=is_infra)
                slot.current_job_id = None
                slot.current_job_type = None
                slot.current_job_priority = None
                slot.current_job_remote_dir = None
                slot.current_job_log_offset = 0
                slot.current_job_started_ts = None
                slot.state = "IDLE"
                slot.idle_since_ts = now_ts
                slot.idle_alert_emitted = False
                return
            self._finalize_completed_job(slot, now_ts, exit_code=int(exit_code or 0))

    def _adopt_newly_allocated_slot(
        self,
        slot: SlotState,
        session_name: str,
        nominal_tier: str,
        now_ts: float,
    ) -> SlotState:
        was_upgrade = bool(slot.upgrade_window_active or slot.upgrade_fallback_pending)
        old_upgrade_tier = slot.upgrade_from_tier
        slot.session_name = session_name
        probe = self._probe_remote_slot(slot) or {}
        detected_tier = normalize_gpu_tier(probe.get("gpu_name") or nominal_tier)
        if detected_tier == "UNKNOWN":
            detected_tier = normalize_gpu_tier(nominal_tier)
        slot.state = "IDLE"
        slot.gpu_tier = detected_tier
        slot.vram_gb = float(probe.get("vram_gb") or GPU_VRAM_GB_BY_TIER.get(detected_tier, 0.0))
        slot.created_at_ts = now_ts
        slot.created_utc = utc_now_str(now_ts)
        slot.warm_af3 = bool(probe.get("warm_af3", False))
        slot.warm_md = bool(probe.get("warm_md", False))
        slot.warm_rfd4 = bool(probe.get("warm_rfd4", False))
        slot.idle_since_ts = now_ts
        slot.idle_alert_emitted = False
        slot.alloc_failures = 0
        slot.next_alloc_retry_ts = 0.0
        slot.drain_for_upgrade = False
        slot.upgrade_window_active = False
        slot.upgrade_from_tier = None
        slot.upgrade_window_until_ts = 0.0
        slot.upgrade_fallback_pending = False
        slot.hold_idle = bool(self.hold_new_vms_idle)
        if all(nm != slot.slot_name for nm, _wu in self._tick_adopted_slots):
            self._tick_adopted_slots.append((slot.slot_name, was_upgrade))
        self._emit_event(
            "vm_allocated",
            now_ts=now_ts,
            slot_id=slot.slot_name,
            session=session_name,
            gpu_tier=slot.gpu_tier,
            vram_gb=slot.vram_gb,
            parallel_alloc=self.parallel_alloc,
        )
        if was_upgrade:
            old_rank = GPU_CAPABILITY_ORDER.get(normalize_gpu_tier(old_upgrade_tier), 0)
            new_rank = GPU_CAPABILITY_ORDER.get(detected_tier, 0)
            if new_rank > old_rank:
                slot.upgrade_cooldown_until_ts = 0.0
                self._emit_event(
                    "slot_upgrade_completed",
                    now_ts=now_ts,
                    slot_id=slot.slot_name,
                    session=session_name,
                    old_gpu_tier=old_upgrade_tier,
                    new_gpu_tier=detected_tier,
                )
            else:
                slot.upgrade_cooldown_until_ts = now_ts + self.upgrade_retry_cooldown_s
                self._emit_event(
                    "slot_upgrade_fallback",
                    now_ts=now_ts,
                    slot_id=slot.slot_name,
                    session=session_name,
                    old_gpu_tier=old_upgrade_tier,
                    new_gpu_tier=detected_tier,
                    cooldown_s=self.upgrade_retry_cooldown_s,
                )
        n_live_after = sum(1 for s in self.slots.values() if s.state != "EMPTY")
        if self.at_account_cap and (self.detected_account_cap is None or n_live_after > self.detected_account_cap):
            prev_cap = self.detected_account_cap
            self.at_account_cap = False
            self.detected_account_cap = None
            self.account_cap_reprobe_at_ts = 0.0
            self._emit_event(
                "account_cap_lifted",
                now_ts=now_ts,
                prev_detected_cap=prev_cap,
                new_live_vms=n_live_after,
            )
        self.last_alloc_error_kind = None
        LOGGER.info(
            "Allocated slot=%s session=%s gpu=%s (vram=%.1fGB, hold_idle=%s)",
            slot.slot_name, session_name, slot.gpu_tier, slot.vram_gb, slot.hold_idle,
        )
        return slot

    def _proactive_alloc_tiers(self) -> list[str]:
        """Return proactive GPU tiers (excluding `H100` & `T4`, and excluding `G4`/`A100` once `max_g4`/`max_a100` is reached)."""
        allowed_set = set(self.alloc_gpu_tiers) - BANNED_ALLOC_GPUS - {"T4"}
        if self._g4_cap_reached():
            allowed_set.discard("G4")
        if self._a100_cap_reached():
            allowed_set.discard("A100")
        out: list[str] = []
        if "G4" in allowed_set:
            out.append("G4")
        for t in self.gpu_priority:
            nt = normalize_gpu_tier(t)
            if nt in allowed_set and nt != "G4" and nt not in out:
                out.append(nt)
        for t in MD_DEFAULT_WATERFALL:
            if t in allowed_set and t not in out:
                out.append(t)
        for t in self.alloc_gpu_tiers:
            nt = normalize_gpu_tier(t)
            if nt in allowed_set and nt not in out:
                out.append(nt)
        return out

    def _emit_new_alloc_alerts(self, now_ts: float) -> list[dict[str, Any]]:
        """Emit `vm_allocated_alert` event and optional iMessage ping for newly adopted slots."""
        if not self._tick_adopted_slots:
            return []
        emitted: list[dict[str, Any]] = []
        for slot_name, was_upgrade in self._tick_adopted_slots:
            slot = self.slots.get(slot_name)
            if slot is None or slot.state == "EMPTY":
                continue
            vram_val = float(slot.vram_gb or 0.0)
            tier = slot.gpu_tier or "UNKNOWN"
            if slot.state == "RUNNING":
                jtype = slot.current_job_type or "job"
                status_desc = f"started {jtype} (RUNNING)"
            elif slot.state == "WARMING":
                wkind = slot.warm_kind or "job"
                status_desc = f"warming for {wkind} (WARMING)"
            else:
                held_tag = " (held)" if slot.hold_idle else ""
                status_desc = f"IDLE{held_tag} — ready for assignment. What should I run on it?"
            msg = f"[Colab] Grabbed {tier} ({vram_val:.0f}GB) on {slot.slot_name} — {status_desc}"
            rec: dict[str, Any] = {
                "timestamp_utc": utc_now_str(now_ts),
                "slot_id": slot.slot_name,
                "session": slot.effective_session_name,
                "gpu_tier": tier,
                "vram_gb": vram_val,
                "state": slot.state,
                "hold_idle": slot.hold_idle,
                "was_upgrade": was_upgrade,
                "assigned_job_id": slot.current_job_id,
                "assigned_job_type": slot.current_job_type,
                "warm_kind": slot.warm_kind,
                "message": msg,
            }
            self.last_alloc_alert = dict(rec)
            self._emit_event("vm_allocated_alert", now_ts=now_ts, **rec)
            if self.alloc_notify_fn is not None:
                try:
                    self.alloc_notify_fn(dict(rec))
                except Exception as exc:
                    LOGGER.warning("alloc_notify_fn failed for %s: %s", slot.slot_name, exc)
            if self.popup_notify_fn is not None:
                try:
                    self.popup_notify_fn(dict(rec))
                except Exception as exc:
                    LOGGER.warning("popup_notify_fn failed for %s: %s", slot.slot_name, exc)
            elif self.notify_desktop_popup:
                launch_desktop_popup("Colab GPU/TPU Grabbed", msg)
            if self.alloc_notify_fn is None and self.notify_imessage_on_alloc:
                imsg_cmd = [
                    "ssh",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=5",
                    "mac",
                    f"python3 ~/.gemini/skills/imessage-notify/scripts/imessage.py {shlex.quote(msg)}",
                ]
                try:
                    proc = self._run_cmd(imsg_cmd, timeout_s=10.0)
                    if getattr(proc, "returncode", 0) != 0:
                        LOGGER.warning(
                            "iMessage alloc alert returned rc=%s for %s: %s",
                            getattr(proc, "returncode", None),
                            slot.slot_name,
                            (getattr(proc, "stderr", "") or "").strip(),
                        )
                except Exception as exc:
                    LOGGER.warning("Failed sending iMessage alloc alert for %s: %s", slot.slot_name, exc)
            emitted.append(rec)
        self._tick_adopted_slots = []
        return emitted

    def _is_upgrade_at_cap_active(self) -> bool:
        return bool(
            self.upgrade_at_cap
            or self.upgrade_flag_file.exists()
            or self.legacy_upgrade_flag_file.exists()
        )

    def _is_upgrade_lower_tiers_active(self) -> bool:
        return self._is_upgrade_at_cap_active()

    def set_slot_drain(self, slot_name: str, enabled: bool = True) -> bool:
        """Mark `slot_name` as `drain_for_upgrade=True` (finishes current job cleanly before releasing)."""
        slot = self._find_slot_by_name_or_session(slot_name)
        if slot is None:
            return False
        slot.drain_for_upgrade = bool(enabled)
        self._save_persisted_state()
        return True

    def _release_slot_for_upgrade(
        self,
        slot: SlotState,
        now_ts: float,
        live_sessions: dict[str, dict[str, Any]],
        partner_slots: list[str],
    ) -> None:
        old_tier = slot.gpu_tier
        old_sess = slot.effective_session_name
        has_flagship_partners = any(
            self.slots[p].state != "EMPTY" and normalize_gpu_tier(self.slots[p].gpu_tier) in FLAGSHIP_GPU_SET
            for p in partner_slots
            if p in self.slots
        )
        target_higher = self._slot_higher_upgrade_tiers(
            slot,
            now_ts,
            has_flagship=has_flagship_partners,
            pending_jobs=list_queue_state(self.queue_dir)["pending"],
        )
        if not target_higher:
            target_higher = higher_tiers_than(old_tier, self.alloc_gpu_tiers)
            if self._g4_cap_reached():
                target_higher = [t for t in target_higher if t != "G4"]
            if self._a100_cap_reached():
                target_higher = [t for t in target_higher if t != "A100"]
        LOGGER.info(
            "Releasing lower-tier slot %s (session=%s, gpu=%s) for upgrade window; partners=%s target_tiers=%s",
            slot.slot_name, old_sess, old_tier, partner_slots, target_higher,
        )
        self.stop_slot(slot.slot_name)
        live_sessions.pop(old_sess, None)
        slot.alloc_failures = 0
        slot.next_alloc_retry_ts = 0.0
        slot.upgrade_window_active = True
        slot.upgrade_from_tier = old_tier
        slot.upgrade_window_until_ts = now_ts + self.upgrade_window_s
        slot.upgrade_fallback_pending = False
        self._emit_event(
            "slot_released_for_upgrade",
            now_ts=now_ts,
            slot_id=slot.slot_name,
            session=old_sess,
            old_gpu_tier=old_tier,
            target_higher_tiers=target_higher,
            partner_slots=partner_slots,
            upgrade_window_s=self.upgrade_window_s,
        )

    def _is_h100_g4_proven_available(self, now_ts: float) -> bool:
        """Return True iff `G4` recently proved available (and not subsequently hit `pool_shortage`)."""
        if now_ts >= self.h100_g4_proven_until_ts:
            return False
        return any(
            t in self.alloc_gpu_tiers and now_ts >= self.tier_shortage_until_ts.get(t, 0.0)
            for t in self.h100_g4_available_tiers
        )

    def _record_alloc_tier_outcomes(
        self,
        tier_outcomes: Sequence[tuple[str, bool, str]],
        now_ts: float,
        *,
        allow_412_as_proven: bool = True,
    ) -> None:
        """Update per-tier `pool_shortage` cooldowns and opportunistic `G4` availability signals."""
        if not tier_outcomes:
            return
        opp_outcomes: list[tuple[str, bool, str]] = []
        for raw_tier, ok, err_kind in tier_outcomes:
            nt = normalize_gpu_tier(raw_tier)
            if nt == "UNKNOWN":
                continue
            if nt in OPPORTUNISTIC_H100_G4_SET:
                opp_outcomes.append((nt, bool(ok), str(err_kind)))
            if ok:
                self.observed_shortage_tiers.discard(nt)
                self.tier_shortage_until_ts.pop(nt, None)
                if nt in OPPORTUNISTIC_H100_G4_SET:
                    if nt not in self.h100_g4_available_tiers:
                        self.h100_g4_available_tiers.append(nt)
                    self.h100_g4_proven_until_ts = max(
                        self.h100_g4_proven_until_ts, now_ts + self.h100_g4_proven_ttl_s
                    )
                    self.h100_g4_shortage_cooldown_until_ts = 0.0
            elif err_kind == "pool_shortage":
                self.observed_shortage_tiers.add(nt)
                self.tier_shortage_until_ts[nt] = max(
                    self.tier_shortage_until_ts.get(nt, 0.0), now_ts + self.h100_g4_shortage_cooldown_s
                )
                if nt in self.h100_g4_available_tiers:
                    self.h100_g4_available_tiers = [t for t in self.h100_g4_available_tiers if t != nt]
            elif err_kind == "account_cap":
                was_shortage = nt in self.observed_shortage_tiers
                self.observed_shortage_tiers.discard(nt)
                self.tier_shortage_until_ts.pop(nt, None)
                if allow_412_as_proven and nt in OPPORTUNISTIC_H100_G4_SET and was_shortage:
                    if nt not in self.h100_g4_available_tiers:
                        self.h100_g4_available_tiers.append(nt)
                    self.h100_g4_proven_until_ts = max(
                        self.h100_g4_proven_until_ts, now_ts + self.h100_g4_proven_ttl_s
                    )
                    self.h100_g4_shortage_cooldown_until_ts = 0.0
            elif err_kind == "rate_limit" and not allow_412_as_proven:
                pass

        if opp_outcomes:
            attempted_opp = {t for t, _ok, _ek in opp_outcomes}
            any_opp_non_shortage = any(ok or ek == "account_cap" for _t, ok, ek in opp_outcomes)
            all_opp_shortage = all(not ok and ek == "pool_shortage" for _t, ok, ek in opp_outcomes)
            if all_opp_shortage:
                other_opp_open = any(
                    t in self.alloc_gpu_tiers
                    and t not in attempted_opp
                    and now_ts >= self.tier_shortage_until_ts.get(t, 0.0)
                    for t in OPPORTUNISTIC_H100_G4_TIERS
                )
                if not other_opp_open:
                    self.h100_g4_shortage_cooldown_until_ts = max(
                        self.h100_g4_shortage_cooldown_until_ts, now_ts + self.h100_g4_shortage_cooldown_s
                    )
                    if not self._is_h100_g4_proven_available(now_ts):
                        self.h100_g4_proven_until_ts = 0.0
            elif any_opp_non_shortage:
                self.h100_g4_shortage_cooldown_until_ts = 0.0

        if self._is_h100_g4_proven_available(now_ts):
            for s in self.slots.values():
                if s.gpu_tier in LOWER_TIER_GPUS:
                    s.upgrade_cooldown_until_ts = 0.0

    def _probe_h100_g4_availability(
        self,
        now_ts: float,
        live_sessions: dict[str, dict[str, Any]],
        pending_now: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Periodically probe `G4` availability once `0` `T4`s remain and not in `pool_shortage` cooldown (NEVER `H100`, capped at `max_g4`)."""
        if self._g4_cap_reached():
            return {"probed": False, "reason": "g4_cap_reached"}
        probe_tiers = [
            t
            for t in OPPORTUNISTIC_H100_G4_TIERS
            if t in self.alloc_gpu_tiers
            and now_ts >= self.tier_shortage_until_ts.get(t, 0.0)
            and (
                self.proactive_alloc
                or any(is_job_compatible_with_gpu(j, t, default_af3_order=self.gpu_priority) for j in pending_now)
            )
        ]
        if not probe_tiers:
            return {"probed": False, "reason": "no_eligible_tiers"}

        used_sessions: set[str] = set(live_sessions.keys())
        used_sessions.update(s.effective_session_name for s in self.slots.values() if s.state != "EMPTY")
        probe_specs = [
            (idx, tier, self._make_probe_session_name(f"{self.slot_prefix}probe", tier, used_sessions))
            for idx, tier in enumerate(probe_tiers)
        ]
        throttled_active = now_ts < self.alloc_throttled_until_ts
        max_w = self.throttle_workers if throttled_active else len(probe_specs)
        stag = self.throttle_stagger_s if throttled_active else self.alloc_stagger_s
        results = self._run_parallel_probe_wave(probe_specs, max_workers=max_w, stagger_s=stag)
        self.last_h100_g4_probe_ts = now_ts
        self.next_h100_g4_probe_ts = now_ts + self.h100_g4_probe_interval_s

        if any(r.get("is_429") for r in results):
            self.alloc_throttled_until_ts = now_ts + self.throttle_cooldown_s
        self._record_alloc_tier_outcomes(
            [(r["tier"], bool(r["ok"]), str(r.get("err_kind", ""))) for r in results],
            now_ts,
            allow_412_as_proven=True,
        )

        winners = [r for r in results if r["ok"]]
        winners.sort(key=lambda r: (-GPU_CAPABILITY_ORDER.get(r["tier"], 0), r["idx"]))
        adopted_slot_name: str | None = None
        if winners:
            base_empty = sorted(
                (s for s in self.slots.values() if s.state == "EMPTY" and not s.is_extra_probe),
                key=lambda s: s.slot_name,
            )
            n_live_now = sum(1 for s in self.slots.values() if s.state != "EMPTY")
            to_stop = list(winners)
            if base_empty and n_live_now < self.max_vms:
                top_win = winners[0]
                if (
                    self.proactive_alloc
                    or select_next_job_for_slot(pending_now, top_win["tier"], default_af3_order=self.gpu_priority) is not None
                ):
                    target_slot = base_empty[0]
                    self._adopt_newly_allocated_slot(target_slot, top_win["session_name"], top_win["tier"], now_ts)
                    live_sessions[top_win["session_name"]] = {"gpu_tier": target_slot.gpu_tier}
                    adopted_slot_name = target_slot.slot_name
                    to_stop = winners[1:]
            for s_win in to_stop:
                s_sess = str(s_win["session_name"])
                try:
                    self._run_cmd(optc.build_colab_stop_cmd(self.colab_bin, self.colab_config, s_sess), timeout_s=30.0)
                except Exception as exc:
                    LOGGER.warning("Failed stopping G4 probe %s: %s", s_sess, exc)
            self._emit_event(
                "h100_g4_probe_succeeded",
                now_ts=now_ts,
                winning_tiers=[w["tier"] for w in winners],
                adopted_slot=adopted_slot_name,
                proven_until_utc=utc_now_str(self.h100_g4_proven_until_ts),
            )
        elif all(r.get("err_kind") == "pool_shortage" for r in results):
            self.next_h100_g4_probe_ts = max(self.next_h100_g4_probe_ts, self.h100_g4_shortage_cooldown_until_ts)
            self._emit_event(
                "h100_g4_probe_shortage",
                now_ts=now_ts,
                probed_tiers=probe_tiers,
                cooldown_s=self.h100_g4_shortage_cooldown_s,
                cooldown_until_utc=utc_now_str(self.h100_g4_shortage_cooldown_until_ts),
            )
        else:
            self._emit_event(
                "h100_g4_probe_completed",
                now_ts=now_ts,
                probed_tiers=probe_tiers,
                error_kinds_by_tier={r["tier"]: r.get("err_kind") for r in results},
                proven_available=self._is_h100_g4_proven_available(now_ts),
            )

        summary = {
            "probed": True,
            "probed_utc": utc_now_str(now_ts),
            "probed_tiers": probe_tiers,
            "winners": [w["tier"] for w in winners],
            "adopted_slot": adopted_slot_name,
            "error_kinds_by_tier": {r["tier"]: r.get("err_kind") for r in results if not r["ok"]},
            "proven_available": self._is_h100_g4_proven_available(now_ts),
        }
        self.last_h100_g4_probe_result = summary
        return summary

    def _live_g4_count(self) -> int:
        """Return number of live VMs currently running on `G4`."""
        return sum(
            1
            for s in self.slots.values()
            if s.state != "EMPTY" and normalize_gpu_tier(s.gpu_tier) == "G4"
        )

    def _g4_cap_reached(self) -> bool:
        """Return True iff live `G4` VM count has reached `self.max_g4`."""
        return self._live_g4_count() >= self.max_g4

    def _live_a100_count(self) -> int:
        """Return number of live VMs currently running on `A100`."""
        return sum(
            1
            for s in self.slots.values()
            if s.state != "EMPTY" and normalize_gpu_tier(s.gpu_tier) == "A100"
        )

    def _a100_cap_reached(self) -> bool:
        """Return True iff live `A100` VM count has reached `self.max_a100`."""
        return self._live_a100_count() >= self.max_a100

    def _has_live_flagship(self) -> bool:
        """Return True iff >= 1 live VM is already running on a flagship GPU (`G4` or `A100`)."""
        return any(
            s.state != "EMPTY" and normalize_gpu_tier(s.gpu_tier) in FLAGSHIP_GPU_SET
            for s in self.slots.values()
        )

    def _slot_higher_upgrade_tiers(
        self,
        slot: SlotState,
        now_ts: float,
        *,
        has_flagship: bool | None = None,
        pending_jobs: Sequence[Mapping[str, Any]] | None = None,
    ) -> list[str]:
        flag = self._has_live_flagship() if has_flagship is None else bool(has_flagship)
        nt = normalize_gpu_tier(slot.gpu_tier)
        if nt == "L4":
            return []
        hi = higher_tiers_than(nt, self.alloc_gpu_tiers)
        if self._g4_cap_reached():
            hi = [t for t in hi if t != "G4"]
        if self._a100_cap_reached():
            hi = [t for t in hi if t != "A100"]
        if nt == "A100":
            hi = [t for t in hi if t in OPPORTUNISTIC_H100_G4_SET]
        hi = [t for t in hi if now_ts >= self.tier_shortage_until_ts.get(t, 0.0)]
        if pending_jobs is not None and not self.proactive_alloc:
            hi = [
                t
                for t in hi
                if any(is_job_compatible_with_gpu(j, t, default_af3_order=self.gpu_priority) for j in pending_jobs)
            ]
        return sorted(hi, key=lambda t: (fleet_tier_priority_rank(t, has_flagship=flag), t))

    def _is_slot_upgrade_eligible(
        self,
        slot: SlotState,
        now_ts: float,
        *,
        has_live_t4: bool,
        has_live_l4: bool,
        has_flagship: bool,
        below_target: bool,
        h100_g4_proven: bool,
        pending_jobs: Sequence[Mapping[str, Any]] | None = None,
    ) -> bool:
        if slot.state not in ("RUNNING", "IDLE") or now_ts < slot.upgrade_cooldown_until_ts:
            return False
        tier = normalize_gpu_tier(slot.gpu_tier)
        if not higher_tiers_than(tier, self.alloc_gpu_tiers):
            return False
        if tier == "T4":
            return True
        if has_live_t4:
            return False
        if tier == "L4":
            # NEVER release or sacrifice a live L4 (neither for G4 nor for A100); only replace T4!
            return False
        if tier == "A100":
            if self._g4_cap_reached() or not h100_g4_proven:
                return False
            return any(
                t in OPPORTUNISTIC_H100_G4_SET
                for t in self._slot_higher_upgrade_tiers(
                    slot, now_ts, has_flagship=has_flagship, pending_jobs=pending_jobs
                )
            )
        return False

    def _evaluate_and_apply_upgrade_at_cap(
        self,
        now_ts: float,
        live_sessions: dict[str, dict[str, Any]] | None,
        *,
        usage_rate_cu_hr: float | None = None,
    ) -> list[str]:
        """Enforce always-replace `T4` (even >= 16.67 CU/hr) and opportunistic `G4`-only upgrades (`<= 1` slot draining at a time)."""
        if live_sessions is None:
            return []
        live_slots = [
            s
            for s in self.slots.values()
            if s.state in ("RUNNING", "WARMING", "IDLE")
            and s.consec_health_errors == 0
            and s.effective_session_name in live_sessions
        ]
        if len(live_slots) < 2:
            return []

        pending_now = list_queue_state(self.queue_dir)["pending"]
        if not pending_now and not self.proactive_alloc:
            return []

        upgrade_enabled = self._is_upgrade_at_cap_active()
        effective_at_cap = bool(self.at_account_cap or len(live_slots) >= self.max_vms)
        rate = usage_rate_cu_hr
        below_target = (rate is not None) and (float(rate) < self.target_hourly_cu)
        released: list[str] = []

        has_live_t4 = any(s.gpu_tier == "T4" for s in live_slots)
        has_live_l4 = any(s.gpu_tier == "L4" for s in live_slots)
        has_flagship = any(normalize_gpu_tier(s.gpu_tier) in FLAGSHIP_GPU_SET for s in live_slots)
        in_upgrade_window = any(
            s.upgrade_window_active or s.upgrade_fallback_pending for s in self.slots.values()
        )
        all_marked = [
            s
            for s in self.slots.values()
            if s.state in ("RUNNING", "WARMING", "IDLE")
            and s.drain_for_upgrade
            and s.effective_session_name in live_sessions
        ]

        # Periodically probe G4 availability once 0 T4s remain and live G4s < max_g4 (when not in pool_shortage cooldown)
        if (
            upgrade_enabled
            and effective_at_cap
            and not has_live_t4
            and not self._g4_cap_reached()
            and not all_marked
            and not in_upgrade_window
            and any(s.gpu_tier == "A100" and now_ts >= s.upgrade_cooldown_until_ts for s in live_slots)
            and now_ts >= self.h100_g4_shortage_cooldown_until_ts
            and now_ts >= self.alloc_throttled_until_ts
            and now_ts >= self.next_h100_g4_probe_ts
            and not self._is_h100_g4_proven_available(now_ts)
        ):
            self._probe_h100_g4_availability(now_ts, live_sessions, pending_now)
            # Recompute live_slots if probe adopted an extra VM
            live_slots = [
                s
                for s in self.slots.values()
                if s.state in ("RUNNING", "WARMING", "IDLE")
                and s.consec_health_errors == 0
                and s.effective_session_name in live_sessions
            ]
            effective_at_cap = bool(self.at_account_cap or len(live_slots) >= self.max_vms)
            has_live_l4 = any(s.gpu_tier == "L4" for s in live_slots)
            has_flagship = any(normalize_gpu_tier(s.gpu_tier) in FLAGSHIP_GPU_SET for s in live_slots)

        h100_g4_proven = self._is_h100_g4_proven_available(now_ts)
        candidates = [
            s
            for s in live_slots
            if self._is_slot_upgrade_eligible(
                s,
                now_ts,
                has_live_t4=has_live_t4,
                has_live_l4=has_live_l4,
                has_flagship=has_flagship,
                below_target=below_target,
                h100_g4_proven=h100_g4_proven,
                pending_jobs=pending_now,
            )
        ]
        min_tier_rank = (
            min(GPU_CAPABILITY_ORDER.get(s.gpu_tier or "", 99) for s in candidates)
            if candidates
            else 99
        )
        idle_lowest = sorted(
            (
                s
                for s in candidates
                if GPU_CAPABILITY_ORDER.get(s.gpu_tier or "", 99) == min_tier_rank
                and s.state == "IDLE"
                and s.current_job_id is None
            ),
            key=lambda s: s.slot_name,
        )

        # 1) If a slot is ALREADY marked drain_for_upgrade:
        #    - If it finished (IDLE), release ONLY it.
        #    - If it is still RUNNING (e.g., long AF3H job) and another lowest-tier VM finished FIRST (IDLE),
        #      transfer drain_for_upgrade to the first-finished lowest-tier slot and release it immediately!
        if all_marked:
            ready_marked = [
                s for s in all_marked if s in live_slots and s.state == "IDLE" and s.current_job_id is None
            ]
            if ready_marked:
                slot = ready_marked[0]
                partners = [o.slot_name for o in live_slots if o.slot_name != slot.slot_name]
                if partners:
                    self._release_slot_for_upgrade(slot, now_ts, live_sessions, partners)
                    released.append(slot.slot_name)
                return released
            min_marked_rank = min(GPU_CAPABILITY_ORDER.get(m.gpu_tier or "", 99) for m in all_marked)
            if (
                upgrade_enabled
                and effective_at_cap
                and not in_upgrade_window
                and idle_lowest
                and GPU_CAPABILITY_ORDER.get(idle_lowest[0].gpu_tier or "", 99) <= min_marked_rank
            ):
                winner = idle_lowest[0]
                partners = [o.slot_name for o in live_slots if o.slot_name != winner.slot_name]
                if partners:
                    prev_names = [m.slot_name for m in all_marked if m.slot_name != winner.slot_name]
                    for m in all_marked:
                        m.drain_for_upgrade = False
                    winner.drain_for_upgrade = True
                    self._emit_event(
                        "slot_marked_drain_for_upgrade",
                        now_ts=now_ts,
                        slot_id=winner.slot_name,
                        session=winner.effective_session_name,
                        gpu_tier=winner.gpu_tier,
                        usage_rate_cu_hr=rate,
                        target_hourly_cu=round(self.target_hourly_cu, 2),
                        detected_account_cap=self.detected_account_cap,
                        reassigned_from=prev_names,
                        h100_g4_proven=h100_g4_proven,
                    )
                    LOGGER.info(
                        "First-finished lowest-tier slot %s (gpu=%s) preempted busy %s for upgrade",
                        winner.slot_name, winner.gpu_tier, prev_names,
                    )
                    self._release_slot_for_upgrade(winner, now_ts, live_sessions, partners)
                    released.append(winner.slot_name)
            return released

        # 2) Otherwise, select & mark AT MOST 1 lowest-tier VM when prerequisites hold.
        if not upgrade_enabled or not effective_at_cap:
            return []
        if in_upgrade_window or not candidates:
            return []
        # Strictly T4 (rank 1) before L4 (rank 2) before A100 (rank 3); prefer already-IDLE over busy RUNNING slots
        candidates.sort(
            key=lambda s: (
                GPU_CAPABILITY_ORDER.get(s.gpu_tier or "", 99),
                0 if s.state == "IDLE" else 1,
                s.slot_name,
            )
        )
        cand = candidates[0]
        cand.drain_for_upgrade = True
        self._emit_event(
            "slot_marked_drain_for_upgrade",
            now_ts=now_ts,
            slot_id=cand.slot_name,
            session=cand.effective_session_name,
            gpu_tier=cand.gpu_tier,
            usage_rate_cu_hr=rate,
            target_hourly_cu=round(self.target_hourly_cu, 2),
            detected_account_cap=self.detected_account_cap,
            h100_g4_proven=h100_g4_proven,
        )
        LOGGER.info(
            "Marked slot %s (gpu=%s, state=%s) drain_for_upgrade=True (effective_at_cap=%s, rate=%s, h100_g4_proven=%s)",
            cand.slot_name, cand.gpu_tier, cand.state, self.detected_account_cap, rate, h100_g4_proven,
        )
        if cand.state == "IDLE" and cand.current_job_id is None:
            partners = [o.slot_name for o in live_slots if o.slot_name != cand.slot_name]
            if partners:
                self._release_slot_for_upgrade(cand, now_ts, live_sessions, partners)
                released.append(cand.slot_name)
        return released

    def _collect_eligible_tiers_for_jobs(self, jobs: Sequence[Mapping[str, Any]]) -> list[str]:
        allowed_set = set(self.alloc_gpu_tiers)
        seen: dict[str, int] = {}
        combined_af3 = list(self.gpu_priority) + [t for t in self.alloc_gpu_tiers if t not in self.gpu_priority]
        for idx_j, job in enumerate(jobs):
            jtype = normalize_job_type(str(job.get("job_type", "")))
            wf = effective_gpu_waterfall(
                job,
                default_af3_order=self.gpu_priority if (_job_has_explicit_waterfall(job) or jtype == "md") else combined_af3,
                default_md_order=self.md_gpu_priority,
                prefer_default_when_implicit=True,
            )
            for idx_t, t in enumerate(wf):
                if t in allowed_set and t not in seen:
                    seen[t] = idx_j * 100 + idx_t
        return sorted(seen.keys(), key=lambda t: (-GPU_CAPABILITY_ORDER.get(t, 0), seen[t], t))

    @staticmethod
    def _make_probe_session_name(anchor_slot_name: str, tier: str, used_sessions: set[str]) -> str:
        base = f"{anchor_slot_name}-{tier.lower()}"
        if base not in used_sessions:
            used_sessions.add(base)
            return base
        idx = 2
        while True:
            cand = f"{base}-{idx}"
            if cand not in used_sessions:
                used_sessions.add(cand)
                return cand
            idx += 1

    def _run_parallel_probe_wave(
        self,
        probe_specs: Sequence[tuple[int, str, str]],
        *,
        max_workers: int,
        stagger_s: float,
    ) -> list[dict[str, Any]]:
        fast_env = {**os.environ, "COLAB_CLI_ASSIGN_RETRIES": "0", "COLAB_CLI_RETRY_BACKOFF": "1"}
        workers = max(1, min(int(max_workers), len(probe_specs)))

        def _probe_one(idx: int, tier: str, sess_name: str) -> dict[str, Any]:
            delay = float(idx) * float(stagger_s)
            if delay > 0.0:
                self.sleep_fn(delay)
            cmd = optc.build_colab_provision_cmd(
                self.colab_bin, self.colab_config, sess_name, tier, high_mem=self.high_mem
            )
            try:
                proc = self._run_cmd(cmd, timeout_s=60.0, env=fast_env)
            except Exception as exc:
                LOGGER.warning("Parallel colab new %s --gpu %s raised: %s", sess_name, tier, exc)
                err_txt = str(exc)
                err_kind = classify_colab_new_error(err_txt)
                return {
                    "idx": idx,
                    "tier": tier,
                    "session_name": sess_name,
                    "ok": False,
                    "err_kind": err_kind,
                    "is_412": (err_kind == "account_cap"),
                    "is_429": (err_kind == "rate_limit"),
                    "err": err_txt,
                }
            rc = getattr(proc, "returncode", 1)
            err_txt = (getattr(proc, "stderr", "") or "") + "\n" + (getattr(proc, "stdout", "") or "")
            err_kind = "ok" if rc == 0 else classify_colab_new_error(err_txt)
            return {
                "idx": idx,
                "tier": tier,
                "session_name": sess_name,
                "ok": (rc == 0),
                "err_kind": err_kind,
                "is_412": (err_kind == "account_cap"),
                "is_429": (err_kind == "rate_limit"),
                "err": "" if rc == 0 else err_txt,
            }

        results: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_probe_one, idx, tier, sess_name) for idx, tier, sess_name in probe_specs]
            for fut in as_completed(futs):
                results.append(fut.result())
        results.sort(key=lambda r: (-GPU_CAPABILITY_ORDER.get(r["tier"], 0), r["idx"]))
        return results

    def _try_allocate_parallel_burst(
        self,
        open_slots: Sequence[SlotState],
        waterfall: Sequence[str],
        now_ts: float,
        *,
        uncovered_jobs: Sequence[Mapping[str, Any]] | None = None,
        live_sessions: Mapping[str, Any] | None = None,
    ) -> list[SlotState]:
        """Race all eligible tiers concurrently (`0.5s` stagger), adopt top `min(open_slots, winners)`, stop excess burst probes, guard `429`."""
        ready_slots = [
            s
            for s in open_slots
            if not (s.is_extra_probe and now_ts < self.extra_probe_blocked_until_ts) and now_ts >= s.next_alloc_retry_ts
        ]
        if not ready_slots or not waterfall:
            return []

        allowed_set = set(self.alloc_gpu_tiers) - BANNED_ALLOC_GPUS
        if self._g4_cap_reached():
            allowed_set.discard("G4")
        if self._a100_cap_reached():
            allowed_set.discard("A100")
        dedup_tiers: list[str] = []
        for t in waterfall:
            nt = normalize_gpu_tier(t)
            if nt != "UNKNOWN" and nt in allowed_set and nt not in dedup_tiers:
                dedup_tiers.append(nt)
        if not dedup_tiers:
            self.last_alloc_meta = {
                "parallel_alloc": True,
                "ordered_tiers": [],
                "alloc_gpu_tiers": list(self.alloc_gpu_tiers),
                "skipped_reason": "no_allowed_alloc_gpu_tiers",
            }
            return []
        l4_pref_af3 = self._prefer_l4_over_a100()
        proactive_list = self._proactive_alloc_tiers()
        proactive_tier_order = {t: idx for idx, t in enumerate(proactive_list)}
        proactive_tier_order.setdefault("G4", 0)
        proactive_tier_order.setdefault("A100", 10)
        proactive_tier_order.setdefault("L4", 11)
        proactive_tier_order.setdefault("T4", 12)

        def _tier_sort_key(tier_name: str, fallback_idx: int) -> tuple[int, int]:
            nt = normalize_gpu_tier(tier_name)
            if self.proactive_alloc and not uncovered_jobs:
                return (proactive_tier_order.get(nt, 99), fallback_idx)
            eff_flag = l4_pref_af3 and not any(
                normalize_job_type(str(j.get("job_type", ""))) == "md" for j in (uncovered_jobs or ())
            )
            return (fleet_tier_priority_rank(tier_name, has_flagship=eff_flag), fallback_idx)

        ordered_tiers = sorted(
            dedup_tiers,
            key=lambda t: _tier_sort_key(t, dedup_tiers.index(t)),
        )

        n_live_before = sum(1 for s in self.slots.values() if s.state != "EMPTY")
        in_upgrade_replacement = any(s.upgrade_window_active or s.upgrade_fallback_pending for s in ready_slots)

        used_sessions: set[str] = set(live_sessions.keys() if live_sessions else ())
        used_sessions.update(s.effective_session_name for s in self.slots.values() if s.state != "EMPTY")
        anchor_name = ready_slots[0].slot_name

        probe_specs = [
            (idx, tier, self._make_probe_session_name(anchor_name, tier, used_sessions))
            for idx, tier in enumerate(ordered_tiers)
        ]

        throttled_active = now_ts < self.alloc_throttled_until_ts
        init_workers = self.throttle_workers if throttled_active else len(probe_specs)
        init_stagger = self.throttle_stagger_s if throttled_active else self.alloc_stagger_s

        wave1 = self._run_parallel_probe_wave(probe_specs, max_workers=init_workers, stagger_s=init_stagger)
        winners: list[dict[str, Any]] = [r for r in wave1 if r["ok"]]
        tiers_429 = [r["tier"] for r in wave1 if r["is_429"]]
        saw_429 = bool(tiers_429)
        retried_429 = False
        eff_workers = init_workers
        eff_stagger = init_stagger

        all_results = list(wave1)
        if saw_429:
            self.alloc_throttled_until_ts = now_ts + self.throttle_cooldown_s
            LOGGER.warning(
                "HTTP 429 concurrency throttling during parallel GPU probe (%s); falling back to max_workers=%d, stagger=%.1fs",
                tiers_429, self.throttle_workers, self.throttle_stagger_s,
            )
            if len(winners) < len(ready_slots) and tiers_429:
                retried_429 = True
                eff_workers = self.throttle_workers
                eff_stagger = self.throttle_stagger_s
                retry_specs = [
                    (idx, tier, self._make_probe_session_name(anchor_name, tier, used_sessions))
                    for idx, tier in enumerate(tiers_429)
                ]
                wave2 = self._run_parallel_probe_wave(
                    retry_specs, max_workers=self.throttle_workers, stagger_s=self.throttle_stagger_s
                )
                all_results.extend(wave2)
                winners.extend(r for r in wave2 if r["ok"])

        # Prioritize winners: G4 > A100 > L4 (when proactive empty-queue) or fleet_tier_priority_rank
        winners.sort(
            key=lambda r: _tier_sort_key(r["tier"], r["idx"])
        )

        self._record_alloc_tier_outcomes(
            [(r["tier"], bool(r["ok"]), str(r.get("err_kind", ""))) for r in all_results],
            now_ts,
            allow_412_as_proven=not in_upgrade_replacement,
        )

        adopted_slots: list[SlotState] = []
        surplus_winners: list[dict[str, Any]] = []
        rem_jobs = [dict(j) for j in uncovered_jobs] if uncovered_jobs is not None else None
        slot_cursor = 0
        live_g4_running = self._live_g4_count()
        live_a100_running = self._live_a100_count()

        for win in winners:
            if slot_cursor >= len(ready_slots):
                surplus_winners.append(win)
                continue
            win_tier = normalize_gpu_tier(win["tier"])
            if win_tier == "G4" and live_g4_running >= self.max_g4:
                surplus_winners.append(win)
                continue
            if win_tier == "A100" and live_a100_running >= self.max_a100:
                surplus_winners.append(win)
                continue
            if rem_jobs is not None:
                compat = select_next_job_for_slot(rem_jobs, win["tier"], default_af3_order=self.gpu_priority)
                if compat is not None:
                    rem_jobs = [j for j in rem_jobs if j["job_id"] != compat["job_id"]]
                elif not self.proactive_alloc:
                    surplus_winners.append(win)
                    continue
            target_slot = ready_slots[slot_cursor]
            slot_cursor += 1
            self._adopt_newly_allocated_slot(target_slot, win["session_name"], win["tier"], now_ts)
            if win_tier == "G4":
                live_g4_running += 1
            elif win_tier == "A100":
                live_a100_running += 1
            adopted_slots.append(target_slot)

        # ONLY clean up simultaneous excess probes born in this same burst (NEVER touch pre-existing VMs!)
        stopped_surplus: list[str] = []
        for s_win in surplus_winners:
            s_sess = str(s_win["session_name"])
            try:
                self._run_cmd(optc.build_colab_stop_cmd(self.colab_bin, self.colab_config, s_sess), timeout_s=30.0)
                stopped_surplus.append(s_sess)
            except Exception as exc:
                LOGGER.warning("Failed stopping excess simultaneous probe %s: %s", s_sess, exc)

        burst_err_kind: str | None = None
        if not adopted_slots:
            failed = [r for r in all_results if not r["ok"]]
            cap_res = [r for r in failed if r.get("err_kind") == "account_cap"]
            shortage_res = [r for r in failed if r.get("err_kind") == "pool_shortage"]
            rate_res = [r for r in failed if r.get("err_kind") == "rate_limit"]
            non_entitle = [r for r in failed if r.get("err_kind") != "no_entitlement"]
            all_412 = bool(cap_res) and (len(cap_res) == len(failed))
            is_account_cap_burst = (
                bool(cap_res)
                and n_live_before >= 1
                and not in_upgrade_replacement
                and (
                    len(cap_res) == len(non_entitle)
                    or (any(r["tier"] in LOWER_TIER_GPUS and r.get("err_kind") == "account_cap" for r in failed) and not rate_res)
                )
            )
            if is_account_cap_burst:
                burst_err_kind = "account_cap"
                if not all(s.is_extra_probe for s in ready_slots):
                    self.at_account_cap = True
                    self.detected_account_cap = n_live_before
                    self.account_cap_reprobe_at_ts = now_ts + self.account_cap_reprobe_s
                    self._emit_event(
                        "account_cap_detected",
                        now_ts=now_ts,
                        detected_account_cap=n_live_before,
                        at_account_cap=True,
                        live_slots=[s.slot_name for s in self.slots.values() if s.state != "EMPTY"],
                        reprobe_after_s=self.account_cap_reprobe_s,
                        ordered_tiers=ordered_tiers,
                        error_kinds_by_tier={r["tier"]: r.get("err_kind") for r in failed},
                    )
            elif rate_res and not shortage_res and not cap_res:
                burst_err_kind = "rate_limit"
            elif shortage_res:
                burst_err_kind = "pool_shortage"
            elif cap_res:
                burst_err_kind = "account_cap"
            elif failed and all(r.get("err_kind") == "no_entitlement" for r in failed):
                burst_err_kind = "no_entitlement"
            elif failed:
                burst_err_kind = "unknown_error"

            self.last_alloc_error_kind = burst_err_kind
            if self.at_account_cap and not is_account_cap_burst and not in_upgrade_replacement:
                # Re-probe hit 503/429 rather than 412 cap: retry re-probe after bounded cooldown instead of 30m
                self.account_cap_reprobe_at_ts = now_ts + self.alloc_max_backoff_s

            for slot in ready_slots:
                slot.alloc_failures += 1
                if slot.is_extra_probe and all_412:
                    self.extra_probe_blocked_until_ts = now_ts + self.probe_backoff_s
                    slot.next_alloc_retry_ts = self.extra_probe_blocked_until_ts
                else:
                    backoff = min(self.alloc_max_backoff_s, self.alloc_base_backoff_s * (2 ** min(slot.alloc_failures - 1, 6)))
                    retry_ts = now_ts + backoff
                    if self.at_account_cap and self.account_cap_reprobe_at_ts > 0.0:
                        retry_ts = min(retry_ts, self.account_cap_reprobe_at_ts)
                    slot.next_alloc_retry_ts = retry_ts
            LOGGER.info(
                "Parallel burst allocation unavailable (%s, err_kind=%s, at_account_cap=%s, saw_429=%s)",
                ordered_tiers, burst_err_kind, self.at_account_cap, saw_429,
            )

        self.last_alloc_meta = {
            "parallel_alloc": True,
            "ordered_tiers": ordered_tiers,
            "initial_max_workers": init_workers,
            "initial_stagger_s": init_stagger,
            "saw_429": saw_429,
            "retried_429": retried_429,
            "effective_max_workers": eff_workers,
            "effective_stagger_s": eff_stagger,
            "error_kind": burst_err_kind,
            "error_kinds_by_tier": {r["tier"]: r.get("err_kind") for r in all_results if not r["ok"]},
            "at_account_cap": self.at_account_cap,
            "detected_account_cap": self.detected_account_cap,
            "winners": [(w["tier"], w["session_name"]) for w in winners],
            "adopted": [(s.slot_name, s.gpu_tier, s.effective_session_name) for s in adopted_slots],
            "stopped_surplus": stopped_surplus,
        }
        return adopted_slots

    def _try_allocate_slot(self, slot: SlotState, waterfall: Sequence[str], now_ts: float) -> bool:
        """Attempt non-blocking allocation across `waterfall` for `slot`; apply bounded backoff on failure."""
        if slot.is_extra_probe and now_ts < self.extra_probe_blocked_until_ts:
            return False
        if now_ts < slot.next_alloc_retry_ts:
            return False
        allowed_set = set(self.alloc_gpu_tiers) - BANNED_ALLOC_GPUS
        if self._g4_cap_reached():
            allowed_set.discard("G4")
        if self._a100_cap_reached():
            allowed_set.discard("A100")
        eff_waterfall = [t for t in waterfall if normalize_gpu_tier(t) in allowed_set]
        if not eff_waterfall:
            return False

        if self.parallel_alloc:
            return bool(self._try_allocate_parallel_burst([slot], eff_waterfall, now_ts))

        n_live_before = sum(1 for s in self.slots.values() if s.state != "EMPTY")
        in_upgrade_replacement = bool(slot.upgrade_window_active or slot.upgrade_fallback_pending)
        fast_env = {**os.environ, "COLAB_CLI_ASSIGN_RETRIES": "0", "COLAB_CLI_RETRY_BACKOFF": "1"}
        err_kinds: list[tuple[str, str]] = []
        for tier in eff_waterfall:
            cmd = optc.build_colab_provision_cmd(
                self.colab_bin, self.colab_config, slot.slot_name, tier, high_mem=self.high_mem
            )
            try:
                proc = self._run_cmd(cmd, timeout_s=60.0, env=fast_env)
            except Exception as exc:
                LOGGER.warning("colab new %s --gpu %s raised: %s", slot.slot_name, tier, exc)
                err_kinds.append((tier, classify_colab_new_error(str(exc))))
                continue
            if getattr(proc, "returncode", 1) == 0:
                self._record_alloc_tier_outcomes(
                    [(t, False, k) for t, k in err_kinds] + [(tier, True, "ok")],
                    now_ts,
                    allow_412_as_proven=not in_upgrade_replacement,
                )
                self._adopt_newly_allocated_slot(slot, slot.slot_name, tier, now_ts)
                return True
            err_txt = (getattr(proc, "stderr", "") or "") + "\n" + (getattr(proc, "stdout", "") or "")
            err_kinds.append((tier, classify_colab_new_error(err_txt)))

        self._record_alloc_tier_outcomes(
            [(t, False, k) for t, k in err_kinds],
            now_ts,
            allow_412_as_proven=not in_upgrade_replacement,
        )

        cap_kinds = [k for _t, k in err_kinds if k == "account_cap"]
        non_entitle = [k for _t, k in err_kinds if k != "no_entitlement"]
        all_412 = bool(err_kinds) and len(cap_kinds) == len(err_kinds)
        is_account_cap_seq = (
            bool(cap_kinds)
            and n_live_before >= 1
            and not in_upgrade_replacement
            and (
                len(cap_kinds) == len(non_entitle)
                or any(t in LOWER_TIER_GPUS and k == "account_cap" for t, k in err_kinds)
            )
        )
        if is_account_cap_seq and not slot.is_extra_probe:
            self.at_account_cap = True
            self.detected_account_cap = n_live_before
            self.account_cap_reprobe_at_ts = now_ts + self.account_cap_reprobe_s
            self.last_alloc_error_kind = "account_cap"
            self._emit_event(
                "account_cap_detected",
                now_ts=now_ts,
                detected_account_cap=n_live_before,
                at_account_cap=True,
                live_slots=[s.slot_name for s in self.slots.values() if s.state != "EMPTY"],
                reprobe_after_s=self.account_cap_reprobe_s,
                ordered_tiers=list(eff_waterfall),
                error_kinds_by_tier=dict(err_kinds),
            )
        elif err_kinds:
            self.last_alloc_error_kind = err_kinds[-1][1]

        slot.alloc_failures += 1
        if slot.is_extra_probe and all_412:
            self.extra_probe_blocked_until_ts = now_ts + self.probe_backoff_s
            slot.next_alloc_retry_ts = self.extra_probe_blocked_until_ts
            LOGGER.info("Extra slot probe %s hit 412 quota cap; backing off %.0fs", slot.slot_name, self.probe_backoff_s)
        else:
            backoff = min(self.alloc_max_backoff_s, self.alloc_base_backoff_s * (2 ** min(slot.alloc_failures - 1, 6)))
            retry_ts = now_ts + backoff
            if self.at_account_cap and self.account_cap_reprobe_at_ts > 0.0:
                retry_ts = min(retry_ts, self.account_cap_reprobe_at_ts)
            slot.next_alloc_retry_ts = retry_ts
            LOGGER.info("Slot %s allocation unavailable (%s); retry in %.0fs", slot.slot_name, list(eff_waterfall), max(0.0, retry_ts - now_ts))
        return False

    def write_status_snapshot(
        self,
        now_ts: float | None = None,
        *,
        pre_usage: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compute and atomically write live pool status JSON to `self.status_json`."""
        ts = self.clock_fn() if now_ts is None else float(now_ts)
        qstate = list_queue_state(self.queue_dir)
        pending = qstate["pending"]
        prio_counts = {"high": 0, "normal": 0, "backfill": 0}
        type_counts = {"af3_validate": 0, "af3h": 0, "md": 0, "rfd4": 0}
        for j in pending:
            lbl, _ = normalize_priority(j.get("priority_score", j.get("priority", "normal")))
            prio_counts[lbl] = prio_counts.get(lbl, 0) + 1
            jt = normalize_job_type(str(j["job_type"]))
            type_counts[jt] = type_counts.get(jt, 0) + 1

        active_list = [s.to_status_dict(ts, idle_alert_s=self.idle_alert_s) for s in self.slots.values() if s.state != "EMPTY"]
        inactive_list = [s.to_status_dict(ts, idle_alert_s=self.idle_alert_s) for s in self.slots.values() if s.state == "EMPTY"]
        needs_work_slots = [d for d in active_list if d.get("idle_needs_work")]
        idle_needs_work = bool(needs_work_slots)
        usage = dict(pre_usage) if pre_usage is not None else self._query_usage()
        burned_today = usage.get("cu_burned_today")
        cu_remaining = (
            round(max(0.0, self.daily_cu_target - float(burned_today)), 2)
            if burned_today is not None
            else None
        )
        draining_slot = next((s.slot_name for s in self.slots.values() if s.drain_for_upgrade), None)
        upgrade_window_slot = next(
            (s.slot_name for s in self.slots.values() if s.upgrade_window_active or s.upgrade_fallback_pending),
            None,
        )
        payload = {
            "updated_utc": utc_now_str(ts),
            "daemon_pid": os.getpid(),
            "queue_dir": str(self.queue_dir),
            "live_state_authority": str(self.status_json),
            "events_jsonl": str(self.events_jsonl),
            "events_jsonl_role": "deprecated_append_only_debug_log",
            "cu_ledger_json": str(self.cu_ledger_json),
            "keep_alive": not self.auto_stop_on_idle and not self.drain,
            "auto_stop_on_idle": self.auto_stop_on_idle,
            "drain": self.drain,
            "proactive_alloc": self.proactive_alloc,
            "hold_new_vms_idle": self.hold_new_vms_idle,
            "notify_imessage_on_alloc": self.notify_imessage_on_alloc,
            "notify_desktop_popup": self.notify_desktop_popup,
            "last_alloc_alert": dict(self.last_alloc_alert) if self.last_alloc_alert else None,
            "parallel_alloc": self.parallel_alloc,
            "idle_grace_min": self.idle_grace_min,
            "idle_alert_sec": self.idle_alert_s,
            "idle_needs_work": idle_needs_work,
            "needs_work_slots": needs_work_slots,
            "max_vms": self.max_vms,
            "max_slots": self.max_vms,
            "max_g4": self.max_g4,
            "live_g4_count": self._live_g4_count(),
            "max_a100": self.max_a100,
            "live_a100_count": self._live_a100_count(),
            "probe_extra_slots": self.probe_extra_slots,
            "gpu_priority": list(self.gpu_priority),
            "md_gpu_priority": list(self.md_gpu_priority),
            "max_speed": self._is_max_speed_active(),
            "max_speed_flag_file": str(self.max_speed_flag_file),
            "alloc_gpu_tiers": list(self.alloc_gpu_tiers),
            "high_burn_gpu_tiers": list(HIGH_BURN_GPU_TIERS),
            "has_flagship": self._has_live_flagship(),
            "sweet_spot_fleet_policy": True,
            "daily_cu_target": self.daily_cu_target,
            "target_hourly_cu": round(self.target_hourly_cu, 2),
            "target_rate_cu_hr": round(self.target_hourly_cu, 2),
            "cu_remaining_to_target": cu_remaining,
            "at_account_cap": self.at_account_cap,
            "account_cap_reached": self.at_account_cap,
            "detected_account_cap": self.detected_account_cap,
            "account_cap_reprobe_s": self.account_cap_reprobe_s,
            "account_cap_reprobe_utc": (
                utc_now_str(self.account_cap_reprobe_at_ts) if self.account_cap_reprobe_at_ts > 0.0 else None
            ),
            "last_alloc_error_kind": self.last_alloc_error_kind,
            "upgrade_at_cap": self._is_upgrade_at_cap_active(),
            "upgrade_lower_tiers": self._is_upgrade_at_cap_active(),
            "upgrade_window_s": self.upgrade_window_s,
            "draining_slot": draining_slot,
            "upgrade_window_slot": upgrade_window_slot,
            "upgrade_flag_file": str(self.upgrade_flag_file),
            "h100_g4_probe_interval_s": self.h100_g4_probe_interval_s,
            "h100_g4_shortage_cooldown_s": self.h100_g4_shortage_cooldown_s,
            "h100_g4_shortage_cooldown_until_utc": (
                utc_now_str(self.h100_g4_shortage_cooldown_until_ts)
                if self.h100_g4_shortage_cooldown_until_ts > ts
                else None
            ),
            "h100_g4_proven_available": self._is_h100_g4_proven_available(ts),
            "h100_g4_available_tiers": list(self.h100_g4_available_tiers),
            "last_h100_g4_probe_utc": (
                utc_now_str(self.last_h100_g4_probe_ts) if self.last_h100_g4_probe_ts > 0.0 else None
            ),
            "next_h100_g4_probe_utc": (
                utc_now_str(self.next_h100_g4_probe_ts) if self.next_h100_g4_probe_ts > 0.0 else None
            ),
            "observed_shortage_tiers": sorted(self.observed_shortage_tiers),
            "last_h100_g4_probe_result": dict(self.last_h100_g4_probe_result),
            "cu_burned_today": burned_today,
            "usage_rate_cu_hr": usage.get("usage_rate_cu_hr"),
            "queue_counts": {
                "pending": len(pending),
                "running": len(qstate["running"]),
                "done": len(qstate["done"]),
                "failed": len(qstate["failed"]),
                "pending_by_priority": prio_counts,
                "pending_by_type": type_counts,
            },
            "colab_usage": usage,
            "active_slots": active_list,
            "inactive_slots": inactive_list,
        }
        _atomic_write_json(self.status_json, payload)
        return payload

    def step_once(self, now_ts: float | None = None) -> dict[str, Any]:
        """Execute one non-blocking control tick across all pool slots and update telemetry JSON."""
        ts = self.clock_fn() if now_ts is None else float(now_ts)
        self._tick_adopted_slots = []
        live_sessions = self._query_sessions()
        self._reconcile_sessions(live_sessions, ts)

        # 1) Advance active RUNNING / WARMING slots
        for slot in self.slots.values():
            if slot.state == "RUNNING":
                self._poll_running_slot(slot, ts)
            elif slot.state == "WARMING":
                self._poll_warming_slot(slot, ts)

        # 1b) Upgrade policy (`G4`-first, zero `H100`):
        #     - Always replace live T4 VMs when at cap & pending > 0 (even when rate >= 16.67 CU/hr).
        #     - Once 0 T4s remain, periodically probe G4 (when not in pool_shortage cooldown)
        #       and opportunistically drain/upgrade L4 (and A100 if G4 proves available) 1-at-a-time.
        tick_usage: dict[str, Any] | None = None
        n_live_slots = sum(1 for s in self.slots.values() if s.state != "EMPTY")
        effective_at_cap = bool(self.at_account_cap or n_live_slots >= self.max_vms)
        if not self.drain and (
            (effective_at_cap and self._is_upgrade_at_cap_active()) or any(s.drain_for_upgrade for s in self.slots.values())
        ):
            tick_usage = self._query_usage()
            self._evaluate_and_apply_upgrade_at_cap(
                ts, live_sessions, usage_rate_cu_hr=tick_usage.get("usage_rate_cu_hr")
            )

        # 2) Dispatch pending jobs onto IDLE slots (disabled in --drain mode!)
        if not self.drain:
            idle_slots = [s for s in self.slots.values() if s.state == "IDLE" and not s.hold_idle]
            idle_slots.sort(key=lambda s: (GPU_CAPABILITY_ORDER.get(s.gpu_tier or "", 99), s.slot_name))
            for slot in idle_slots:
                pending_now = list_queue_state(self.queue_dir)["pending"]
                job = select_next_job_for_slot(pending_now, slot.gpu_tier or "", default_af3_order=self.gpu_priority)
                if job is not None:
                    self._dispatch_job_to_slot(slot, job, ts)

        # 3) In --drain mode, immediately release every IDLE slot once its current job finishes & downloads cleanly.
        #    Otherwise, track idle duration on IDLE slots with no compatible work (keeping live by default).
        if self.drain:
            for slot in list(self.slots.values()):
                if slot.state == "IDLE" and slot.current_job_id is None:
                    sess = slot.effective_session_name
                    tier = slot.gpu_tier
                    LOGGER.info(
                        "Drain mode active: releasing finished/idle slot %s (session=%s, gpu=%s)",
                        slot.slot_name, sess, tier,
                    )
                    self.stop_slot(slot.slot_name)
                    self._emit_event(
                        "slot_drained_released",
                        now_ts=ts,
                        slot_id=slot.slot_name,
                        session=sess,
                        gpu_tier=tier,
                    )
        else:
            pending_after_dispatch = list_queue_state(self.queue_dir)["pending"]
            for slot in self.slots.values():
                if slot.state != "IDLE":
                    continue
                compat = select_next_job_for_slot(pending_after_dispatch, slot.gpu_tier or "", default_af3_order=self.gpu_priority)
                if compat is not None:
                    continue
                if slot.idle_since_ts is None:
                    slot.idle_since_ts = ts
                    slot.idle_alert_emitted = False
                else:
                    idle_s = max(0.0, ts - slot.idle_since_ts)
                    if idle_s > self.idle_alert_s and not slot.idle_alert_emitted:
                        slot.idle_alert_emitted = True
                        self._emit_event(
                            "idle_needs_work",
                            now_ts=ts,
                            slot_id=slot.slot_name,
                            session=slot.effective_session_name,
                            gpu_tier=slot.gpu_tier,
                            idle_seconds=round(idle_s, 1),
                        )
                    if self.auto_stop_on_idle and idle_s >= self.idle_grace_s:
                        LOGGER.info(
                            "Slot %s idle %.1fs >= %.1fs grace with auto_stop_on_idle=True; stopping VM",
                            slot.slot_name, idle_s, self.idle_grace_s,
                        )
                        self.stop_slot(slot.slot_name)

        # 4) Expand-First / Upgrade-Window allocation ONLY when pending/ has claimable work (disabled in --drain mode!)
        for s in self.slots.values():
            if s.state == "EMPTY" and s.upgrade_window_active and ts >= s.upgrade_window_until_ts:
                s.upgrade_window_active = False
                s.upgrade_fallback_pending = True
                s.next_alloc_retry_ts = 0.0

        pending_for_alloc = list_queue_state(self.queue_dir)["pending"]
        uncovered_pending: list[dict[str, Any]] = list(pending_for_alloc)
        if uncovered_pending and not self.drain:
            # Match each already IDLE/WARMING (non-held) slot to at most one compatible pending job so
            # incompatible idle VMs (e.g. an idle T4 when MD is pending) never block allocation.
            covering_slots = [
                s for s in self.slots.values() if s.state in ("IDLE", "WARMING") and s.gpu_tier and not s.hold_idle
            ]
            covering_slots.sort(key=lambda s: (GPU_CAPABILITY_ORDER.get(s.gpu_tier or "", 99), s.slot_name))
            for cov_slot in covering_slots:
                match = select_next_job_for_slot(uncovered_pending, cov_slot.gpu_tier or "", default_af3_order=self.gpu_priority)
                if match is not None:
                    uncovered_pending = [j for j in uncovered_pending if j["job_id"] != match["job_id"]]

        if not self.drain and (uncovered_pending or self.proactive_alloc):
            n_live_now = sum(1 for s in self.slots.values() if s.state != "EMPTY")
            in_cap_cooldown = bool(
                self.at_account_cap
                and self.detected_account_cap is not None
                and ts < self.account_cap_reprobe_at_ts
            )
            eff_cap = min(self.max_vms, int(self.detected_account_cap)) if in_cap_cooldown else self.max_vms
            base_budget = max(0, eff_cap - n_live_now)

            base_empty = [s for s in self.slots.values() if s.state == "EMPTY" and not s.is_extra_probe]
            base_empty.sort(
                key=lambda s: (0 if (s.upgrade_window_active or s.upgrade_fallback_pending) else 1, s.slot_name)
            )
            extra_empty = [s for s in self.slots.values() if s.state == "EMPTY" and s.is_extra_probe]
            candidates = list(base_empty[:base_budget])
            if self.probe_extra_slots and not base_empty and uncovered_pending:
                candidates.extend(extra_empty)

            if candidates:
                if self.at_account_cap and not in_cap_cooldown and all(ts < s.next_alloc_retry_ts for s in candidates):
                    for s in candidates:
                        s.next_alloc_retry_ts = ts
                lead_slot = candidates[0]
                prefer_l4 = self._prefer_l4_over_a100()
                proactive_tiers = self._proactive_alloc_tiers()
                if self.proactive_alloc:
                    if uncovered_pending:
                        job_tiers = self._collect_eligible_tiers_for_jobs(uncovered_pending)
                        all_burst_tiers = list(job_tiers) + [t for t in proactive_tiers if t not in job_tiers]
                        all_burst_tiers = sorted(
                            all_burst_tiers,
                            key=lambda t: (fleet_tier_priority_rank(t, has_flagship=prefer_l4), all_burst_tiers.index(t)),
                        )
                    else:
                        all_burst_tiers = list(proactive_tiers)
                else:
                    all_burst_tiers = self._collect_eligible_tiers_for_jobs(uncovered_pending)
                    all_burst_tiers = sorted(
                        all_burst_tiers,
                        key=lambda t: (fleet_tier_priority_rank(t, has_flagship=prefer_l4), all_burst_tiers.index(t)),
                    )
                if self._g4_cap_reached():
                    all_burst_tiers = [t for t in all_burst_tiers if normalize_gpu_tier(t) != "G4"]
                if self._a100_cap_reached():
                    all_burst_tiers = [t for t in all_burst_tiers if normalize_gpu_tier(t) != "A100"]
                if lead_slot.upgrade_window_active and lead_slot.upgrade_from_tier:
                    open_slots = [lead_slot]
                    up_from = normalize_gpu_tier(lead_slot.upgrade_from_tier)
                    hi_tiers = higher_tiers_than(up_from, all_burst_tiers)
                    if up_from == "A100" or (up_from == "L4" and self._has_live_flagship()):
                        hi_tiers = [t for t in hi_tiers if t in OPPORTUNISTIC_H100_G4_SET]
                    if self._g4_cap_reached():
                        hi_tiers = [t for t in hi_tiers if normalize_gpu_tier(t) != "G4"]
                    if self._a100_cap_reached():
                        hi_tiers = [t for t in hi_tiers if normalize_gpu_tier(t) != "A100"]
                    hi_tiers = sorted(
                        hi_tiers,
                        key=lambda t: (fleet_tier_priority_rank(t, has_flagship=prefer_l4), hi_tiers.index(t)),
                    )
                    burst_tiers = hi_tiers if hi_tiers else all_burst_tiers
                elif lead_slot.upgrade_fallback_pending:
                    open_slots = [lead_slot]
                    burst_tiers = all_burst_tiers
                else:
                    open_slots = candidates if self.proactive_alloc else candidates[: len(uncovered_pending)]
                    burst_tiers = all_burst_tiers

                if self.parallel_alloc:
                    adopted = self._try_allocate_parallel_burst(
                        open_slots,
                        burst_tiers,
                        ts,
                        uncovered_jobs=uncovered_pending,
                        live_sessions=live_sessions,
                    )
                    adopted.sort(
                        key=lambda s: (fleet_tier_priority_rank(s.gpu_tier, has_flagship=prefer_l4), s.slot_name)
                    )
                    for slot in adopted:
                        if slot.hold_idle or not uncovered_pending:
                            continue
                        next_job = select_next_job_for_slot(uncovered_pending, slot.gpu_tier or "", default_af3_order=self.gpu_priority)
                        if next_job is not None:
                            self._dispatch_job_to_slot(slot, next_job, ts)
                            uncovered_pending = [j for j in uncovered_pending if j["job_id"] != next_job["job_id"]]
                        if not uncovered_pending:
                            break
                else:
                    combined_af3 = list(self.gpu_priority) + [t for t in self.alloc_gpu_tiers if t not in self.gpu_priority]
                    allowed_set = set(self.alloc_gpu_tiers) - BANNED_ALLOC_GPUS
                    for slot in open_slots:
                        has_flag_seq = self._has_live_flagship()
                        active_gpus = [s.gpu_tier for s in self.slots.values() if s.state != "EMPTY" and s.gpu_tier]
                        waterfall = (
                            select_allocation_waterfall(
                                uncovered_pending,
                                active_gpus,
                                default_af3_order=combined_af3,
                                default_md_order=self.md_gpu_priority,
                            )
                            if uncovered_pending
                            else None
                        )
                        if waterfall:
                            waterfall = [t for t in waterfall if normalize_gpu_tier(t) in allowed_set]
                            if self.proactive_alloc:
                                for pt in proactive_tiers:
                                    if pt not in waterfall:
                                        waterfall.append(pt)
                        elif self.proactive_alloc:
                            waterfall = list(proactive_tiers)
                        if waterfall and self._g4_cap_reached():
                            waterfall = [t for t in waterfall if normalize_gpu_tier(t) != "G4"]
                        if waterfall and self._a100_cap_reached():
                            waterfall = [t for t in waterfall if normalize_gpu_tier(t) != "A100"]
                        if slot.upgrade_window_active and slot.upgrade_from_tier and waterfall:
                            up_from = normalize_gpu_tier(slot.upgrade_from_tier)
                            hi_wf = higher_tiers_than(up_from, waterfall)
                            if up_from == "A100" or (up_from == "L4" and has_flag_seq):
                                hi_wf = [t for t in hi_wf if t in OPPORTUNISTIC_H100_G4_SET]
                            hi_wf = sorted(
                                hi_wf,
                                key=lambda t: (fleet_tier_priority_rank(t, has_flagship=prefer_l4), hi_wf.index(t)),
                            )
                            if hi_wf:
                                waterfall = hi_wf
                        if not waterfall:
                            break
                        if self._try_allocate_slot(slot, waterfall, ts):
                            if not slot.hold_idle and uncovered_pending:
                                next_job = select_next_job_for_slot(uncovered_pending, slot.gpu_tier or "", default_af3_order=self.gpu_priority)
                                if next_job is not None:
                                    self._dispatch_job_to_slot(slot, next_job, ts)
                                    uncovered_pending = [j for j in uncovered_pending if j["job_id"] != next_job["job_id"]]
                        if not uncovered_pending and not self.proactive_alloc:
                            break

        self._emit_new_alloc_alerts(ts)
        self._save_persisted_state()
        return self.write_status_snapshot(ts, pre_usage=tick_usage)

    def run_forever(self, *, max_ticks: int | None = None) -> dict[str, Any]:
        """Run daemon loop until stopped by signal or `max_ticks`."""
        prev_term = signal.getsignal(signal.SIGTERM)
        prev_int = signal.getsignal(signal.SIGINT)

        def _on_sig(_signum: int, _frame: Any) -> None:
            self.stop_requested = True

        signal.signal(signal.SIGTERM, _on_sig)
        signal.signal(signal.SIGINT, _on_sig)
        last_status: dict[str, Any] = {}
        ticks = 0
        try:
            while not self.stop_requested:
                try:
                    last_status = self.step_once()
                except KeyboardInterrupt:
                    raise
                except Exception as exc:
                    LOGGER.exception("Transient error in pool daemon tick; continuing: %s", exc)
                ticks += 1
                if max_ticks is not None and ticks >= max_ticks:
                    break
                if not self.stop_requested:
                    self.sleep_fn(self.poll_interval_s)
        finally:
            signal.signal(signal.SIGTERM, prev_term)
            signal.signal(signal.SIGINT, prev_int)
            if self.stop_vms_on_exit:
                self.stop_all_slots()
                last_status = self.write_status_snapshot()
            else:
                self._save_persisted_state()
        return last_status


# ---------------------------------------------------------------------------
# CLI Entrypoints (`daemon`, `enqueue`, `status`, `stop`)
# ---------------------------------------------------------------------------
def format_status_human(status: Mapping[str, Any]) -> str:
    """Format pool status dict into concise plain-text operator summary."""
    qc = status.get("queue_counts") or {}
    cu = status.get("colab_usage") or {}
    lines = [
        f"Colab Pool Status @ {status.get('updated_utc', 'N/A')} (queue={status.get('queue_dir')})",
        f"  Queue: pending={qc.get('pending', 0)} (prio={qc.get('pending_by_priority')}) "
        f"| running={qc.get('running', 0)} | done={qc.get('done', 0)} | failed={qc.get('failed', 0)}",
        f"  Colab Usage: balance={cu.get('balance_cu')} CU | rate={cu.get('usage_rate_cu_hr')} CU/hr "
        f"| cu_burned_today={cu.get('cu_burned_today')} CU ({cu.get('ledger_date', 'N/A')}) "
        f"| target={status.get('daily_cu_target', DEFAULT_DAILY_CU_TARGET)} CU/day "
        f"({status.get('target_rate_cu_hr', round(DEFAULT_DAILY_CU_TARGET / 24.0, 2))} CU/hr) "
        f"| active_assignments={cu.get('active_assignments')}",
        f"  Keep-Alive: {status.get('keep_alive', True)} (auto_stop_on_idle={status.get('auto_stop_on_idle', False)}, drain={status.get('drain', False)}) "
        f"| idle_needs_work={status.get('idle_needs_work', False)} | Max VMs: {status.get('max_vms', status.get('max_slots'))} "
        f"| At Cap: {status.get('at_account_cap', False)} (detected={status.get('detected_account_cap')}) "
        f"| Alloc Tiers: {status.get('alloc_gpu_tiers')} (max_speed={status.get('max_speed', False)}) | Upgrade@Cap: {status.get('upgrade_at_cap', False)}",
    ]
    for s in status.get("active_slots") or []:
        lines.append(
            f"  [ACTIVE] {s['slot_name']}: state={s['state']} gpu={s.get('gpu_tier')} "
            f"age={s.get('vm_age_s')}s idle={s.get('idle_seconds')}s needs_work={s.get('idle_needs_work', False)} "
            f"warm(af3={s.get('warm_af3')},md={s.get('warm_md')},rfd4={s.get('warm_rfd4', False)}) "
            f"job={s.get('current_job_id')} done={s.get('completed_count')}"
        )
    for s in status.get("inactive_slots") or []:
        lines.append(f"  [EMPTY ] {s['slot_name']}: done={s.get('completed_count')}")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Persistent Keep-Warm Colab GPU Pool Manager.")
    sub = ap.add_subparsers(dest="command", required=True)

    # daemon
    dp = sub.add_parser("daemon", help="Run persistent keep-warm Colab pool manager loop.")
    dp.add_argument("--queue-dir", type=Path, default=None)
    dp.add_argument("--status-json", type=Path, default=None)
    dp.add_argument("--events-jsonl", type=Path, default=None, help="Append-only JSONL event log path (default: <status_json_dir>/pool_events.jsonl).")
    dp.add_argument("--cu-ledger-json", type=Path, default=None)
    dp.add_argument("--colab-bin", type=Path, default=None)
    dp.add_argument("--colab-config", type=Path, default=None)
    dp.add_argument("--slot-prefix", type=str, default=DEFAULT_SLOT_PREFIX)
    dp.add_argument("--slot-names", type=str, default="")
    dp.add_argument(
        "--max-vms",
        "--max-slots",
        dest="max_vms",
        type=int,
        default=DEFAULT_MAX_VMS,
        help="Maximum concurrent VMs to expand to (default 8, up to account cap).",
    )
    dp.add_argument(
        "--max-g4",
        type=int,
        default=DEFAULT_MAX_G4,
        help="Maximum concurrent G4 (96GB MD-only) VMs allowed (default 1).",
    )
    dp.add_argument(
        "--max-a100",
        type=int,
        default=DEFAULT_MAX_A100,
        help="Maximum concurrent A100 VMs allowed (default 1).",
    )
    dp.add_argument("--probe-extra-slots", action="store_true")
    dp.add_argument("--probe-cap-slots", type=int, default=DEFAULT_PROBE_CAP_SLOTS)
    dp.add_argument("--gpu-priority", type=str, default=",".join(MAX_SPEED_ALLOC_GPU_TIERS))
    dp.add_argument("--md-gpu-priority", type=str, default=",".join(MD_DEFAULT_WATERFALL))
    dp.add_argument(
        "--alloc-gpu-tiers",
        type=str,
        default=None,
        help=(
            "Comma-separated GPU tiers permitted for NEW slot allocations "
            "(default G4,A100; with --max-speed / COLAB_MAX_SPEED=1: G4,A100,L4; T4/H100 disabled)."
        ),
    )
    ms_grp = dp.add_mutually_exclusive_group()
    ms_grp.add_argument(
        "--max-speed",
        dest="max_speed",
        action="store_true",
        default=None,
        help=(
            f"MAX SPEED override: add L4 back into Colab allocation waterfall (G4 -> A100 -> L4; "
            f"T4/H100 still excluded). Also enabled by {MAX_SPEED_ENV_VAR}=1 or <queue_dir>/{DEFAULT_MAX_SPEED_FLAG_FILENAME}."
        ),
    )
    ms_grp.add_argument(
        "--no-max-speed",
        dest="max_speed",
        action="store_false",
        help=f"Force default G4/A100-only allocation mode (overrides {MAX_SPEED_ENV_VAR}=1).",
    )
    dp.add_argument(
        "--max-speed-flag-file",
        type=Path,
        default=None,
        help=f"Optional flag file enabling MAX SPEED (L4) allocation when present (default <queue_dir>/{DEFAULT_MAX_SPEED_FLAG_FILENAME}).",
    )
    dp.add_argument(
        "--daily-cu-target",
        type=float,
        default=DEFAULT_DAILY_CU_TARGET,
        help="Target daily Compute Unit burn (default 400.0 CU/day = 16.67 CU/hr).",
    )
    u_grp = dp.add_mutually_exclusive_group()
    u_grp.add_argument(
        "--upgrade-at-cap",
        "--upgrade-lower-tiers",
        dest="upgrade_at_cap",
        action="store_true",
        default=False,
        help="Always replace T4 when pending>0; once 0 T4s remain, periodically probe G4 & opportunistically upgrade L4/A100.",
    )
    u_grp.add_argument(
        "--no-upgrade-at-cap",
        "--no-upgrade-lower-tiers",
        dest="upgrade_at_cap",
        action="store_false",
    )
    dp.add_argument(
        "--upgrade-flag-file",
        type=Path,
        default=None,
        help=f"Optional flag file enabling upgrade-at-cap when present (default <queue_dir>/{DEFAULT_UPGRADE_FLAG_FILENAME}).",
    )
    dp.add_argument(
        "--account-cap-reprobe-sec",
        type=float,
        default=DEFAULT_ACCOUNT_CAP_REPROBE_S,
        help="Periodic re-probe cooldown in seconds after hitting account concurrent-session cap (default 1800s = 30 min).",
    )
    dp.add_argument(
        "--upgrade-window-sec",
        type=float,
        default=DEFAULT_UPGRADE_WINDOW_S,
        help="Duration in seconds to race strictly higher tiers after releasing a lower-tier VM before all-tier fallback (default 60s).",
    )
    dp.add_argument(
        "--upgrade-retry-cooldown-sec",
        type=float,
        default=DEFAULT_UPGRADE_RETRY_COOLDOWN_S,
        help="Cooldown seconds before retrying upgrade on a slot that fell back to <= old tier (default 300s).",
    )
    dp.add_argument(
        "--g4-probe-interval-sec",
        "--h100-g4-probe-interval-sec",
        dest="h100_g4_probe_interval_sec",
        type=float,
        default=DEFAULT_H100_G4_PROBE_INTERVAL_S,
        help="Periodic G4 availability probe interval in seconds once 0 T4s remain (default 180s).",
    )
    dp.add_argument(
        "--g4-shortage-cooldown-sec",
        "--h100-g4-shortage-cooldown-sec",
        dest="h100_g4_shortage_cooldown_sec",
        type=float,
        default=DEFAULT_H100_G4_SHORTAGE_COOLDOWN_S,
        help="Cooldown seconds after G4 pool_shortage (503) before re-probing (default 300s).",
    )
    dp.add_argument(
        "--g4-proven-ttl-sec",
        "--h100-g4-proven-ttl-sec",
        dest="h100_g4_proven_ttl_sec",
        type=float,
        default=DEFAULT_H100_G4_PROVEN_TTL_S,
        help="TTL seconds for positive G4 availability signal before re-probing (default 120s).",
    )
    p_grp = dp.add_mutually_exclusive_group()
    p_grp.add_argument("--parallel-alloc", dest="parallel_alloc", action="store_true", default=DEFAULT_PARALLEL_ALLOC)
    p_grp.add_argument("--no-parallel-alloc", dest="parallel_alloc", action="store_false")
    dp.add_argument("--idle-grace-min", type=float, default=DEFAULT_IDLE_GRACE_MIN)
    dp.add_argument("--idle-alert-sec", type=float, default=DEFAULT_IDLE_ALERT_S)
    dp.add_argument(
        "--auto-stop-on-idle",
        action="store_true",
        default=False,
        help="Opt-in auto-stop when idle >= idle-grace-min (default False: keep live VMs warm indefinitely).",
    )
    dr_grp = dp.add_mutually_exclusive_group()
    dr_grp.add_argument(
        "--drain",
        dest="drain",
        action="store_true",
        default=False,
        help="Drain mode: keep polling/downloading running VMs, dispatch 0 new jobs, allocate 0 new VMs, and stop each VM immediately after its current job finishes.",
    )
    dr_grp.add_argument("--no-drain", dest="drain", action="store_false")
    pa_grp = dp.add_mutually_exclusive_group()
    pa_grp.add_argument(
        "--proactive-alloc",
        dest="proactive_alloc",
        action="store_true",
        default=False,
        help="Proactively allocate G4 -> A100 (or G4 -> A100 -> L4 with --max-speed) GPUs up to account cap even when pending/ is empty.",
    )
    pa_grp.add_argument("--no-proactive-alloc", dest="proactive_alloc", action="store_false")
    hi_grp = dp.add_mutually_exclusive_group()
    hi_grp.add_argument(
        "--hold-new-vms-idle",
        dest="hold_new_vms_idle",
        action="store_true",
        default=False,
        help="Hold newly allocated VMs in IDLE state for manual assignment instead of auto-claiming pending/.",
    )
    hi_grp.add_argument("--no-hold-new-vms-idle", dest="hold_new_vms_idle", action="store_false")
    ni_grp = dp.add_mutually_exclusive_group()
    ni_grp.add_argument(
        "--notify-imessage-on-alloc",
        dest="notify_imessage_on_alloc",
        action="store_true",
        default=False,
        help="Send an iMessage alert via ssh mac whenever a new GPU VM is allocated.",
    )
    ni_grp.add_argument("--no-notify-imessage-on-alloc", dest="notify_imessage_on_alloc", action="store_false")
    np_grp = dp.add_mutually_exclusive_group()
    np_grp.add_argument(
        "--notify-desktop-popup",
        dest="notify_desktop_popup",
        action="store_true",
        default=False,
        help="Launch a non-blocking <CONTROL_HOST> desktop popup window whenever a new GPU VM is allocated.",
    )
    np_grp.add_argument("--no-notify-desktop-popup", dest="notify_desktop_popup", action="store_false")
    dp.add_argument("--poll-interval", type=float, default=DEFAULT_POLL_INTERVAL_S)
    dp.add_argument("--gdrive-cache-remote", type=str, default=None)
    dp.add_argument("--no-gdrive-cache", action="store_true")
    dp.add_argument("--rclone-bin", type=Path, default=None)
    dp.add_argument("--rclone-conf", type=Path, default=None)
    dp.add_argument("--af3-bin-cache", type=Path, default=None)
    dp.add_argument("--work-af3-bin", type=str, default=None)
    dp.add_argument("--chunk-mb", type=int, default=DEFAULT_CHUNK_MB)
    dp.add_argument("--download-chunk-mb", type=int, default=DEFAULT_DOWNLOAD_CHUNK_MB)
    dp.add_argument("--high-mem", action="store_true")
    grp = dp.add_mutually_exclusive_group()
    grp.add_argument("--stop-vms-on-exit", dest="stop_vms_on_exit", action="store_true", default=False)
    grp.add_argument("--keep-vms-on-exit", dest="stop_vms_on_exit", action="store_false")
    dp.add_argument("--stop-slots", action="store_true", help="Wipe and stop all active pool VMs and exit.")
    dp.add_argument("--once", action="store_true", help="Execute a single non-blocking poll tick and exit.")
    dp.add_argument("--max-ticks", type=int, default=None)

    # enqueue
    ep = sub.add_parser("enqueue", help="Enqueue an AF3 validate shard, AF3H job, or MD job.")
    ep.add_argument("--queue-dir", type=Path, default=None)
    ep.add_argument("--job-id", type=str, default="")
    ep.add_argument("--job-type", required=True, choices=sorted(_JOB_TYPE_ALIASES.keys()))
    ep.add_argument("--priority", type=str, default="normal", help="high, normal, backfill, or integer score.")
    ep.add_argument("--gpu-waterfall", type=str, default="")
    ep.add_argument("--output-dir", type=Path, required=True)
    ep.add_argument("--high-mem", action="store_true")
    ep.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    ep.add_argument("--max-infra-attempts", type=int, default=DEFAULT_MAX_INFRA_ATTEMPTS)
    ep.add_argument("--overwrite", action="store_true")
    ep.add_argument("--input-dir", type=Path, default=None, help="Input JSON directory for af3_validate.")
    ep.add_argument("--buckets", type=str, default="")
    ep.add_argument("--max-tokens", type=int, default=None)
    ep.add_argument("--config-json", type=Path, default=None, help="Config JSON for af3h.")
    ep.add_argument("--sushi4-fasta", type=Path, default=None)
    ep.add_argument("--sushi4-msa-json", type=Path, default=None)
    ep.add_argument("--full-bare-cif", type=Path, default=None)
    ep.add_argument("--input-struct", type=Path, default=None, help="Input CIF/PDB for md.")
    ep.add_argument("--af3-json", type=Path, default=None, help="AF3 JSON topology for md.")
    ep.add_argument("--md-mode", choices=mdw.VALID_MD_MODES, default="wave15_complex")
    ep.add_argument("--stages", type=str, default="", help="Comma-separated stages for wave12_filter (e.g. apo,holo,bare).")
    ep.add_argument("--apo-target-glycan-only", action="store_true", help="Run apo_glycan stage only for wave12_filter.")
    ep.add_argument("--duration-ns", type=float, default=100.0)
    ep.add_argument("--checkpoint-every-ns", type=float, default=2.5)
    ep.add_argument("--velocity-seed", type=int, default=101)
    ep.add_argument("--binder-chains", type=str, default="B")
    ep.add_argument("--target-chain", type=str, default="A")
    ep.add_argument("--stage-prefix", type=str, default="")
    ep.add_argument("--shard-id", type=str, default="")
    ep.add_argument("--smoke-ps", type=float, default=None)
    ep.add_argument("--resume-checkpoint", action="store_true", default=True)
    ep.add_argument("--no-resume-checkpoint", dest="resume_checkpoint", action="store_false")
    ep.add_argument("--early-stop", dest="early_stop", action="store_true", default=True)
    ep.add_argument("--no-early-stop", dest="early_stop", action="store_false")
    ep.add_argument("--early-stop-check-ns", type=float, default=5.0)
    ep.add_argument("--drive-checkpoint-remote", type=str, default=None)
    ep.add_argument("--seed-alpha16-rotamer", type=str, default="native")
    ep.add_argument("--rfd4-config-name", type=str, default=None, help="Hydra config name for rfd4 jobs.")
    ep.add_argument("--rfd4-override", action="append", default=[], help="Hydra override for rfd4 (repeatable).")
    ep.add_argument("--rfd4-num-replicates", type=int, default=None)
    ep.add_argument("--rfd4-batch-size", type=int, default=None)
    ep.add_argument("--rfd4-seed", type=int, default=None)
    ep.add_argument("--skip-precheck", action="store_true")

    # status
    sp = sub.add_parser("status", help="Show queue + Colab pool status summary.")
    sp.add_argument("--queue-dir", type=Path, default=None)
    sp.add_argument("--status-json", type=Path, default=None)
    sp.add_argument("--events-jsonl", type=Path, default=None)
    sp.add_argument("--cu-ledger-json", type=Path, default=None)
    sp.add_argument("--colab-bin", type=Path, default=None)
    sp.add_argument("--colab-config", type=Path, default=None)
    sp.add_argument("--live-colab", action="store_true", help="Also query live `colab sessions` and `colab usage`.")
    sp.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")

    # stop-slot (and `stop` alias)
    stp = sub.add_parser("stop-slot", aliases=["stop"], help="Explicitly wipe and stop one or all pool VM slots.")
    stp.add_argument("-s", "--session", type=str, default="", help="Specific slot/session name to stop (default: all active pool slots).")
    stp.add_argument("--all", dest="stop_all", action="store_true", help="Stop all active pool slots.")
    stp.add_argument("--queue-dir", type=Path, default=None)
    stp.add_argument("--colab-bin", type=Path, default=None)
    stp.add_argument("--colab-config", type=Path, default=None)
    stp.add_argument("--slot-names", type=str, default="")
    stp.add_argument("--max-vms", "--max-slots", dest="max_vms", type=int, default=DEFAULT_MAX_VMS)
    stp.add_argument("--slot-prefix", type=str, default=DEFAULT_SLOT_PREFIX)

    # drain-slot
    drp = sub.add_parser("drain-slot", help="Mark or clear drain_for_upgrade on a pool slot.")
    drp.add_argument("-s", "--session", type=str, required=True, help="Target slot or session name.")
    drp.add_argument("--clear", action="store_true", help="Clear drain_for_upgrade instead of setting it.")
    drp.add_argument("--queue-dir", type=Path, default=None)
    drp.add_argument("--slot-names", type=str, default="")
    drp.add_argument("--max-vms", "--max-slots", dest="max_vms", type=int, default=DEFAULT_MAX_VMS)
    drp.add_argument("--slot-prefix", type=str, default=DEFAULT_SLOT_PREFIX)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )
    logging.Formatter.converter = time.gmtime

    ap = build_arg_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.command == "enqueue":
        qdir = args.queue_dir if args.queue_dir is not None else DEFAULT_QUEUE_DIR
        eff_stage_prefix = (
            args.stage_prefix
            if str(args.stage_prefix or "").strip()
            else ("" if args.md_mode == "wave12_filter" else "wave15_complex")
        )
        md_params = {
            "md_mode": args.md_mode,
            "stages": args.stages,
            "apo_target_glycan_only": args.apo_target_glycan_only,
            "duration_ns": args.duration_ns,
            "checkpoint_every_ns": args.checkpoint_every_ns,
            "velocity_seed": args.velocity_seed,
            "binder_chains": args.binder_chains,
            "target_chain": args.target_chain,
            "stage_prefix": eff_stage_prefix,
            "shard_id": args.shard_id or args.job_id or "md1",
            "smoke_ps": args.smoke_ps,
            "resume_checkpoint": args.resume_checkpoint,
            "early_stop": args.early_stop,
            "early_stop_check_ns": args.early_stop_check_ns,
            "drive_checkpoint_remote": args.drive_checkpoint_remote,
            "seed_alpha16_rotamer": args.seed_alpha16_rotamer,
        }
        rfd4_params = {
            "shard_id": args.shard_id or args.job_id or "rfd4_main",
            "config_name": args.rfd4_config_name,
            "overrides": list(args.rfd4_override or []),
            "num_replicates": args.rfd4_num_replicates,
            "batch_size": args.rfd4_batch_size,
            "seed": args.rfd4_seed,
        }
        spec = build_job_spec(
            job_id=args.job_id or None,
            job_type=args.job_type,
            output_dir=args.output_dir,
            priority=args.priority,
            gpu_waterfall=args.gpu_waterfall or None,
            high_mem=args.high_mem,
            max_retries=args.max_retries,
            max_infra_attempts=args.max_infra_attempts,
            input_dir=args.input_dir,
            buckets=args.buckets or None,
            max_tokens=args.max_tokens,
            config_json=args.config_json,
            sushi4_fasta=args.sushi4_fasta,
            sushi4_msa_json=args.sushi4_msa_json,
            full_bare_cif=args.full_bare_cif,
            input_struct=args.input_struct,
            af3_json=args.af3_json,
            md_params=md_params,
            rfd4_params=rfd4_params,
            skip_precheck=args.skip_precheck,
        )
        jp = enqueue_job(qdir, spec, overwrite=args.overwrite)
        print(json.dumps({"enqueued": str(jp), "job": spec}, indent=2))
        return 0

    if args.command == "status":
        qdir = args.queue_dir if args.queue_dir is not None else DEFAULT_QUEUE_DIR
        sfile = args.status_json or (
            DEFAULT_STATUS_JSON if (args.queue_dir is None and DEFAULT_STATUS_JSON.exists()) else (qdir / "pool_status.json")
        )
        mgr = ColabPoolManager(
            queue_dir=qdir,
            status_json=sfile,
            events_jsonl=args.events_jsonl,
            cu_ledger_json=args.cu_ledger_json,
            colab_bin=args.colab_bin,
            colab_config=args.colab_config,
            stop_vms_on_exit=False,
        )
        if sfile.exists() and not args.live_colab:
            payload = json.loads(sfile.read_text(encoding="utf-8"))
            qstate = list_queue_state(qdir)
            payload.setdefault("queue_counts", {})
            payload["queue_counts"]["pending"] = len(qstate["pending"])
            payload["queue_counts"]["running"] = len(qstate["running"])
            payload["queue_counts"]["done"] = len(qstate["done"])
            payload["queue_counts"]["failed"] = len(qstate["failed"])
            usage = mgr._query_usage()
            payload["colab_usage"] = usage
            payload["cu_burned_today"] = usage.get("cu_burned_today")
            payload["usage_rate_cu_hr"] = usage.get("usage_rate_cu_hr")
            payload.setdefault("daily_cu_target", mgr.daily_cu_target)
            payload.setdefault("target_hourly_cu", round(mgr.target_hourly_cu, 2))
            payload.setdefault("target_rate_cu_hr", round(mgr.target_hourly_cu, 2))
            payload.setdefault("alloc_gpu_tiers", list(mgr.alloc_gpu_tiers))
            payload.setdefault("max_speed", mgr._is_max_speed_active())
            payload.setdefault("at_account_cap", mgr.at_account_cap)
            payload.setdefault("account_cap_reached", mgr.at_account_cap)
            payload.setdefault("detected_account_cap", mgr.detected_account_cap)
            payload.setdefault("upgrade_at_cap", mgr._is_upgrade_at_cap_active())
            payload.setdefault("upgrade_lower_tiers", mgr._is_upgrade_at_cap_active())
        else:
            if args.live_colab:
                live = mgr._query_sessions()
                mgr._reconcile_sessions(live, mgr.clock_fn())
            payload = mgr.write_status_snapshot()
        print(json.dumps(payload, indent=2) if args.json else format_status_human(payload))
        return 0

    if args.command in ("stop-slot", "stop"):
        snames = [x.strip() for x in args.slot_names.split(",") if x.strip()] if args.slot_names else None
        mgr = ColabPoolManager(
            queue_dir=args.queue_dir,
            colab_bin=args.colab_bin,
            colab_config=args.colab_config,
            slot_names=snames,
            slot_prefix=args.slot_prefix,
            max_vms=args.max_vms,
            stop_vms_on_exit=False,
        )
        target_slot = str(getattr(args, "session", "") or "").strip()
        if target_slot:
            ok = mgr.stop_slot(target_slot)
            stopped = [target_slot] if ok else []
        else:
            stopped = mgr.stop_all_slots()
        print(json.dumps({"stopped_slots": stopped, "timestamp_utc": utc_now_str()}, indent=2))
        return 0

    if args.command == "drain-slot":
        snames = [x.strip() for x in args.slot_names.split(",") if x.strip()] if args.slot_names else None
        mgr = ColabPoolManager(
            queue_dir=args.queue_dir,
            slot_names=snames,
            slot_prefix=args.slot_prefix,
            max_vms=args.max_vms,
            stop_vms_on_exit=False,
        )
        ok = mgr.set_slot_drain(args.session, enabled=not args.clear)
        print(
            json.dumps(
                {
                    "slot": args.session,
                    "drain_for_upgrade": not args.clear,
                    "drain_after_current_job": not args.clear,
                    "updated": ok,
                    "timestamp_utc": utc_now_str(),
                },
                indent=2,
            )
        )
        return 0 if ok else 1

    # args.command == "daemon"
    snames = [x.strip() for x in args.slot_names.split(",") if x.strip()] if args.slot_names else None
    mgr = ColabPoolManager(
        queue_dir=args.queue_dir,
        status_json=args.status_json,
        events_jsonl=args.events_jsonl,
        cu_ledger_json=args.cu_ledger_json,
        colab_bin=args.colab_bin,
        colab_config=args.colab_config,
        slot_prefix=args.slot_prefix,
        slot_names=snames,
        max_vms=args.max_vms,
        max_g4=args.max_g4,
        max_a100=args.max_a100,
        probe_extra_slots=args.probe_extra_slots,
        probe_cap_slots=args.probe_cap_slots,
        gpu_priority=args.gpu_priority,
        md_gpu_priority=args.md_gpu_priority,
        alloc_gpu_tiers=args.alloc_gpu_tiers,
        max_speed=args.max_speed,
        max_speed_flag_file=args.max_speed_flag_file,
        daily_cu_target=args.daily_cu_target,
        upgrade_at_cap=args.upgrade_at_cap,
        upgrade_flag_file=args.upgrade_flag_file,
        account_cap_reprobe_s=args.account_cap_reprobe_sec,
        upgrade_window_s=args.upgrade_window_sec,
        upgrade_retry_cooldown_s=args.upgrade_retry_cooldown_sec,
        h100_g4_probe_interval_s=args.h100_g4_probe_interval_sec,
        h100_g4_shortage_cooldown_s=args.h100_g4_shortage_cooldown_sec,
        h100_g4_proven_ttl_s=args.h100_g4_proven_ttl_sec,
        parallel_alloc=args.parallel_alloc,
        idle_grace_min=args.idle_grace_min,
        idle_alert_s=args.idle_alert_sec,
        auto_stop_on_idle=args.auto_stop_on_idle,
        drain=args.drain,
        proactive_alloc=args.proactive_alloc,
        hold_new_vms_idle=args.hold_new_vms_idle,
        notify_imessage_on_alloc=args.notify_imessage_on_alloc,
        notify_desktop_popup=args.notify_desktop_popup,
        poll_interval_s=args.poll_interval,
        gdrive_cache_remote=args.gdrive_cache_remote,
        no_gdrive_cache=args.no_gdrive_cache,
        rclone_bin=args.rclone_bin,
        rclone_conf=args.rclone_conf,
        af3_bin_cache=args.af3_bin_cache,
        work_af3_bin=args.work_af3_bin,
        chunk_mb=args.chunk_mb,
        download_chunk_mb=args.download_chunk_mb,
        high_mem=args.high_mem,
        stop_vms_on_exit=args.stop_vms_on_exit,
    )
    if args.stop_slots:
        stopped = mgr.stop_all_slots()
        print(json.dumps({"stopped_slots": stopped, "timestamp_utc": utc_now_str()}, indent=2))
        return 0
    if args.once:
        rep = mgr.step_once()
        print(json.dumps(rep, indent=2))
        return 0
    rep = mgr.run_forever(max_ticks=args.max_ticks)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
