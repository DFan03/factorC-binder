#!/usr/bin/env python3
"""Remote Colab TPU Worker for Official Database-Free AlphaFold 3 (`AF3` / `AF3H`).

Targets Google Colab `TPU v6e-1` (`V6E1`, `32 GB` HBM) ONLY (zero `V5E1` fallback/default).
Strictly enforces all 5 TPU AlphaFold 3 rules:
  1. `jax[tpu]` ONLY (`jax==0.10.2`, `jaxlib==0.10.2`, `libtpu==0.0.43.2`), ZERO `jax-cuda*`,
     ZERO `triton`/`jax-triton`; verifies `jax.devices()` returns a `TpuDevice`.
  2. Applies the 7-line `af3_tpu/` patch pattern (`lorenzopazienza/af3-cross-platform`) to
     `alphafold3` `v3.0.4` `run_alphafold.py` (`JaxBackend.TPU` + XLA-only check) and runs
     `AF3TpuHotRunner` via `jax.local_devices(backend="tpu")` (zero `nvidia-smi` / GPU calls).
  3. Always enforces `--flash_attention_implementation=xla` (`triton` and `cudnn` rejected).
  4. Never sets CUDA/GPU-only env vars (`XLA_PYTHON_CLIENT_PREALLOCATE`,
     `TF_FORCE_UNIFIED_MEMORY`, `XLA_PYTHON_CLIENT_MEM_FRACTION`, `CUDA_VISIBLE_DEVICES`,
     `--xla_gpu_enable_triton_gemm=false`) and actively strips them from child env.
  5. Caps token length at `1536` (`MAX_TPU_AF3_TOKENS = 1536`) with tight stock XLA buckets
     `--buckets=256,512,768,1024,1536`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import functools
import importlib.util
import json
import math
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_THIS_FILE = Path(__file__).resolve()
_SCRIPTS_DIR = _THIS_FILE.parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import colab_af3h_worker as af3w  # noqa: E402

AF3_TPU_VERSION_TAG: str = "v3.0.4"
AF3_TPU_COMMIT: str = "85c4d20505fd5cef05eac22b534d4e793971ae69"
AF3_REPO_URL: str = af3w.AF3_REPO_URL
AF3_MODEL_SHA256: str = af3w.AF3_MODEL_SHA256
LIBTPU_RELEASES_URL: str = "https://storage.googleapis.com/jax-releases/libtpu_releases.html"
PINNED_TPU_JAX_VERSION: str = "0.10.2"
PINNED_TPU_LIBTPU_VERSION: str = "0.0.43.2"
PINNED_TPU_JAX_PACKAGES: tuple[str, ...] = (
    f"jax=={PINNED_TPU_JAX_VERSION}",
    f"jaxlib=={PINNED_TPU_JAX_VERSION}",
    f"libtpu=={PINNED_TPU_LIBTPU_VERSION}",
    "requests",
)
EXTRA_HALL_PACKAGES: tuple[str, ...] = ("pyyaml", "scipy")

DEFAULT_TPU_AF3_BUCKETS: tuple[int, ...] = (256, 512, 768, 1024, 1536)
MAX_TPU_AF3_TOKENS: int = 1536
TPU_V6E1_ACCELERATOR: str = "V6E1"
ALLOWED_TPU_ACCELERATORS: tuple[str, ...] = (TPU_V6E1_ACCELERATOR,)
FORBIDDEN_TPU_ACCELERATORS: tuple[str, ...] = ("V5E1", "V5E", "V5P")
MIN_V6E1_HBM_GB: float = 24.0

DEFAULT_CANONICAL_TPU_AF3_ENV: Path = Path("/content/af3_tpu_env")
DEFAULT_TPU_JAX_CACHE_DIR: Path = Path("/content/jax_cache_tpu")
AF3_TPU_ENV_CACHE_NAME: str = "af3_tpu_env_py312.tar.zst"

CUDA_FORBIDDEN_ENV_VARS: tuple[str, ...] = (
    "XLA_PYTHON_CLIENT_PREALLOCATE",
    "TF_FORCE_UNIFIED_MEMORY",
    "XLA_PYTHON_CLIENT_MEM_FRACTION",
    "CUDA_VISIBLE_DEVICES",
    "XLA_FLAGS",
)
CUDA_FORBIDDEN_PACKAGE_PREFIXES: tuple[str, ...] = (
    "jax-cuda",
    "nvidia-",
    "jax-triton",
    "triton",
)

_JAX_BACKEND_ENUM_ANCHOR = "  MPS = enum.auto()  # Apple Metal Performance Shaders (MPS)."
_JAX_BACKEND_TPU_LINE = "  TPU = enum.auto()  # Google Cloud TPU."
_JAX_BACKEND_ELSE_ANCHOR = (
    "    else:\n"
    "      raise ValueError(f'Unsupported JAX backend: {_JAX_BACKEND.value}')"
)
_JAX_BACKEND_TPU_CHECK = (
    "    elif _JAX_BACKEND.value == JaxBackend.TPU:\n"
    "      if _FLASH_ATTENTION_IMPLEMENTATION.value != 'xla':\n"
    "        raise ValueError(\n"
    "            'For TPU inference, --flash_attention_implementation must be set'\n"
    "            ' to \"xla\".'\n"
    "        )"
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] [colab-af3h-tpu] {msg}", flush=True)


def validate_tpu_v6e1(tpu_tag: str) -> str:
    """Strictly validate that `tpu_tag` refers to `V6E1` (`TPU v6e-1` / `TPU v6 lite`) and reject `V5E1` or other TPUs."""
    raw = str(tpu_tag or "").strip()
    up = raw.upper().replace("-", "").replace("_", "").replace(" ", "")
    if not up:
        raise ValueError("TPU accelerator/device_kind cannot be empty; V6E1 ONLY.")
    if "V5E" in up or "V5P" in up:
        raise ValueError(
            f"TPU accelerator {tpu_tag!r} is forbidden: V6E1 ONLY (no V5E1 fallback/default)."
        )
    if "V6E" in up or "V6LITE" in up:
        return TPU_V6E1_ACCELERATOR
    raise ValueError(
        f"Unsupported TPU accelerator {tpu_tag!r}: V6E1 ONLY (expected 'V6E1', 'TPU v6e', or 'TPU v6 lite')."
    )


def normalize_tpu_jax_cache_key(tpu_tag: str) -> str:
    """Normalize TPU v6e-1 string (e.g. 'TPU v6e', 'v6e-1', 'V6E1') to canonical 'V6E1' (rejecting V5E1)."""
    return validate_tpu_v6e1(tpu_tag)


def is_tpu_device(device: Any) -> bool:
    """Return True iff `device` represents a JAX `TpuDevice`."""
    cls_name = type(device).__name__.lower()
    plat = str(getattr(device, "platform", "") or "").lower()
    kind = str(getattr(device, "device_kind", "") or "").lower()
    return ("tpu" in cls_name) or (plat == "tpu") or ("tpu" in kind)


def build_af3_tpu_env(
    tpu_tag: str = "V6E1",
    *,
    jax_cache_dir: str | Path | None = None,
) -> dict[str, str]:
    """Build pure-TPU XLA/JAX environment dict (zero CUDA/GPU allocator or unified memory vars)."""
    key = normalize_tpu_jax_cache_key(tpu_tag)
    cache_dir_str = str(jax_cache_dir) if jax_cache_dir is not None else f"/tmp/jax_cache_{key}"
    return {
        "JAX_PLATFORMS": "tpu",
        "JAX_COMPILATION_CACHE_DIR": cache_dir_str,
        "MPLBACKEND": "Agg",
    }


def sanitize_process_env_for_tpu(
    base_env: Mapping[str, str] | None = None,
    *,
    tpu_tag: str = "V6E1",
    jax_cache_dir: str | Path | None = None,
) -> dict[str, str]:
    """Copy `base_env`, strip all CUDA/GPU-only env vars, and apply pure-TPU JAX env."""
    env = dict(os.environ if base_env is None else base_env)
    for bad_k in CUDA_FORBIDDEN_ENV_VARS:
        env.pop(bad_k, None)
    env.update(build_af3_tpu_env(tpu_tag=tpu_tag, jax_cache_dir=jax_cache_dir))
    return env


def strip_gpu_env_in_place() -> list[str]:
    """Remove forbidden GPU-only env vars from current process `os.environ` before importing JAX."""
    removed: list[str] = []
    for bad_k in CUDA_FORBIDDEN_ENV_VARS:
        if bad_k in os.environ:
            os.environ.pop(bad_k, None)
            removed.append(bad_k)
    os.environ["JAX_PLATFORMS"] = "tpu"
    return removed


def patch_run_alphafold_for_tpu(run_alphafold_path: Path) -> bool:
    """Apply the 7-line `af3_tpu/` patch (`lorenzopazienza/af3-cross-platform`) idempotently.

    Returns True if the file was modified, False if already patched.
    Raises RuntimeError if upstream `run_alphafold.py` does not match expected anchors.
    """
    p = Path(run_alphafold_path)
    if not p.exists():
        raise FileNotFoundError(f"run_alphafold.py not found: {p}")
    txt = p.read_text(encoding="utf-8")

    has_enum = _JAX_BACKEND_TPU_LINE in txt
    has_check = "JaxBackend.TPU" in txt and "For TPU inference, --flash_attention_implementation" in txt
    if has_enum and has_check:
        return False

    new_txt = txt
    if not has_enum:
        if _JAX_BACKEND_ENUM_ANCHOR not in new_txt:
            raise RuntimeError(
                f"{p} missing expected JaxBackend.MPS anchor for af3_tpu patch; check AlphaFold 3 version ({AF3_TPU_VERSION_TAG})."
            )
        new_txt = new_txt.replace(
            _JAX_BACKEND_ENUM_ANCHOR,
            f"{_JAX_BACKEND_ENUM_ANCHOR}\n{_JAX_BACKEND_TPU_LINE}",
            1,
        )

    if not has_check:
        if _JAX_BACKEND_ELSE_ANCHOR not in new_txt:
            raise RuntimeError(
                f"{p} missing expected JaxBackend else-check anchor for af3_tpu patch."
            )
        new_txt = new_txt.replace(
            _JAX_BACKEND_ELSE_ANCHOR,
            f"{_JAX_BACKEND_TPU_CHECK}\n{_JAX_BACKEND_ELSE_ANCHOR}",
            1,
        )

    p.write_text(new_txt, encoding="utf-8")
    return True


def strip_cuda_packages_from_requirements(req_text: str) -> str:
    """Strip CUDA/NVIDIA/Triton dependencies from exported requirements so TPU VM never downloads GPU wheels."""
    kept: list[str] = []
    for raw in req_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        pkg_name = re.split(r"[=<>!;\[~\s]", line, maxsplit=1)[0].strip().lower()
        if pkg_name in {"jax", "jaxlib", "libtpu"}:
            continue
        if any(pkg_name.startswith(pref) for pref in CUDA_FORBIDDEN_PACKAGE_PREFIXES):
            continue
        kept.append(raw)
    return "\n".join(kept) + ("\n" if kept else "")


def resolve_tpu_af3_buckets(
    input_source: Path | int | None = None,
    *,
    requested_buckets: str | Sequence[int] | None = None,
    max_tokens_cap: int = MAX_TPU_AF3_TOKENS,
) -> tuple[tuple[int, ...], int]:
    """Resolve tight TPU `--buckets` (default `256,512,768,1024,1536`) and hard-cap tokens <= 1536."""
    max_tok = 0
    if isinstance(input_source, int):
        max_tok = int(input_source)
    elif input_source is not None and Path(input_source).exists():
        p = Path(input_source)
        files = [p] if p.is_file() else sorted(p.glob("*.json"))
        for jp in files:
            max_tok = max(max_tok, af3w.estimate_af3_json_tokens(jp))

    if max_tok > int(max_tokens_cap):
        raise ValueError(
            f"Token count {max_tok} exceeds TPU XLA attention cap {int(max_tokens_cap)}; "
            "refusing to run to prevent TPU HBM OOM."
        )

    if requested_buckets is not None and str(requested_buckets).strip():
        if isinstance(requested_buckets, str):
            parsed = tuple(sorted({int(x.strip()) for x in requested_buckets.split(",") if x.strip()}))
        else:
            parsed = tuple(sorted({int(x) for x in requested_buckets}))
        if not parsed:
            raise ValueError("requested_buckets resolved to empty tuple")
        if max(parsed) > int(max_tokens_cap):
            raise ValueError(
                f"Requested TPU bucket {max(parsed)} exceeds TPU token cap {int(max_tokens_cap)}"
            )
        if max_tok > max(parsed):
            raise ValueError(
                f"Input max_tokens={max_tok} exceeds largest requested TPU bucket {max(parsed)}"
            )
        return parsed, max_tok

    return DEFAULT_TPU_AF3_BUCKETS, max_tok


def build_af3_tpu_validate_cmd(
    *,
    venv_py: Path | str,
    af3_dir: Path | str,
    model_dir: Path | str,
    input_dir: Path | str,
    output_dir: Path | str,
    buckets: Sequence[int] = DEFAULT_TPU_AF3_BUCKETS,
    flash_attention_implementation: str = "xla",
    jax_backend: str = "tpu",
    jax_compilation_cache_dir: Path | str | None = None,
) -> list[str]:
    """Build patched `run_alphafold.py` TPU validation command enforcing `--jax_backend=tpu` and `xla` attention."""
    if str(flash_attention_implementation).strip().lower() != "xla":
        raise ValueError(
            f"TPU AF3 requires --flash_attention_implementation=xla, got {flash_attention_implementation!r}"
        )
    if str(jax_backend).strip().lower() != "tpu":
        raise ValueError(f"TPU worker requires --jax_backend=tpu, got {jax_backend!r}")
    b_tuple, _ = resolve_tpu_af3_buckets(None, requested_buckets=list(buckets))
    b_str = ",".join(str(b) for b in b_tuple)
    cmd = [
        str(venv_py),
        str(Path(af3_dir) / "run_alphafold.py"),
        "--run_data_pipeline=false",
        "--jax_backend=tpu",
        "--flash_attention_implementation=xla",
        f"--model_dir={model_dir}",
        f"--input_dir={input_dir}",
        f"--output_dir={output_dir}",
        f"--buckets={b_str}",
    ]
    if jax_compilation_cache_dir is not None:
        cmd.append(f"--jax_compilation_cache_dir={jax_compilation_cache_dir}")
    return cmd


def check_no_cuda_packages(venv_py: Path) -> list[str]:
    """Return any forbidden CUDA/Triton packages installed in `venv_py` (empty == clean)."""
    p = subprocess.run(
        [str(venv_py), "-m", "pip", "list", "--format=json"],
        text=True, capture_output=True, check=False,
    )
    if p.returncode != 0:
        uv_bin = shutil.which("uv")
        if not uv_bin:
            raise RuntimeError(f"Failed to list installed packages in {venv_py}: {p.stderr}")
        p = subprocess.run(
            [uv_bin, "pip", "list", "--python", str(venv_py), "--format=json"],
            text=True, capture_output=True, check=True,
        )
    bad: list[str] = []
    for item in json.loads(p.stdout or "[]"):
        nm = str(item.get("name") or "").strip().lower()
        if any(nm.startswith(pref) for pref in CUDA_FORBIDDEN_PACKAGE_PREFIXES):
            bad.append(f"{item.get('name')}=={item.get('version')}")
    return bad


def detect_tpu_environment(
    python_exe: Path | None = None,
    *,
    tpu_tag: str = "V6E1",
    jax_cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Probe `jax.devices()`, verify V6E1 (`32 GB` HBM, zero V5E1), `libtpu`, and zero CUDA packages in TPU venv."""
    validate_tpu_v6e1(tpu_tag)
    py = str(python_exe or sys.executable)
    env = sanitize_process_env_for_tpu(os.environ, tpu_tag=tpu_tag, jax_cache_dir=jax_cache_dir)
    probe = (
        "import importlib.metadata as md, json, sys\n"
        "import jax\n"
        "devs = jax.devices()\n"
        "backend = jax.default_backend()\n"
        "tpu_devs = [d for d in devs if ('tpu' in type(d).__name__.lower()) or (getattr(d, 'platform', '').lower() == 'tpu')]\n"
        "if backend != 'tpu' or not tpu_devs:\n"
        "    raise SystemExit(f'NO_TPU_DEVICE: backend={backend!r} devices={[str(d) for d in devs]}')\n"
        "d0 = tpu_devs[0]\n"
        "mem = {}\n"
        "try:\n"
        "    mem = dict(d0.memory_stats() or {})\n"
        "except Exception:\n"
        "    mem = {}\n"
        "pkgs = {}\n"
        "for nm in ('jax', 'jaxlib', 'libtpu', 'tokamax', 'dm-haiku', 'alphafold3'):\n"
        "    try:\n"
        "        pkgs[nm] = md.version(nm)\n"
        "    except md.PackageNotFoundError:\n"
        "        pkgs[nm] = None\n"
        "print(json.dumps({\n"
        "    'default_backend': backend,\n"
        "    'devices': [str(d) for d in devs],\n"
        "    'device_types': [type(d).__name__ for d in devs],\n"
        "    'device_kind': getattr(d0, 'device_kind', 'TPU'),\n"
        "    'memory_stats': {k: int(v) for k, v in mem.items() if isinstance(v, (int, float))},\n"
        "    'packages': pkgs,\n"
        "}))\n"
    )
    proc = subprocess.run([py, "-c", probe], env=env, text=True, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"TPU environment verification failed (rc={proc.returncode}):\n"
            f"stdout={proc.stdout[-800:]}\nstderr={proc.stderr[-1200:]}"
        )
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    bad_pkgs = check_no_cuda_packages(Path(py))
    if bad_pkgs:
        raise RuntimeError(f"Forbidden CUDA/Triton packages present in TPU env: {bad_pkgs}")
    bytes_limit = float((info.get("memory_stats") or {}).get("bytes_limit") or 0.0)
    hbm_gb = round(bytes_limit / (1024.0 ** 3), 2) if bytes_limit > 0 else None
    info["hbm_gb"] = hbm_gb
    dev_kind = str(info.get("device_kind") or "")
    try:
        info["tpu_key"] = normalize_tpu_jax_cache_key(dev_kind)
    except ValueError as exc:
        raise RuntimeError(f"Detected non-V6E1 TPU hardware ({dev_kind!r}): {exc}") from exc
    if hbm_gb is not None and hbm_gb < MIN_V6E1_HBM_GB:
        raise RuntimeError(
            f"Detected TPU HBM {hbm_gb} GB < {MIN_V6E1_HBM_GB} GB; V6E1 (32 GB) required (V5E1 forbidden)."
        )
    info["forbidden_cuda_packages"] = []
    return info


def build_af3_tpu_install_commands(
    *,
    af3_dir: Path = Path("/content/alphafold3"),
    venv_dir: Path = DEFAULT_CANONICAL_TPU_AF3_ENV,
) -> list[dict[str, Any]]:
    """Return ordered deterministic install steps for AF3 v3.0.4 + `jax[tpu]` (zero CUDA/Triton) on Colab."""
    venv_py = venv_dir / "bin" / "python"
    build_data_bin = venv_dir / "bin" / "build_data"
    return [
        {
            "name": "install_system_build_deps",
            "cmd": ["sh", "-c", "command -v g++ >/dev/null && command -v zstd >/dev/null || (apt-get update -qq && apt-get install -y -qq git gcc g++ make zlib1g-dev zstd)"],
            "cwd": None,
            "env": {},
        },
        {
            "name": "install_uv",
            "cmd": ["python3", "-m", "pip", "install", "-q", "uv"],
            "cwd": None,
            "env": {},
        },
        {
            "name": "create_py312_venv",
            "cmd": ["uv", "venv", "--python", "3.12", "--seed", "--python-preference", "only-managed", str(venv_dir)],
            "cwd": None,
            "env": {},
        },
        {
            "name": "clone_af3",
            "cmd": ["git", "clone", "--depth", "1", "--branch", AF3_TPU_VERSION_TAG, AF3_REPO_URL, str(af3_dir)],
            "cwd": None,
            "env": {},
        },
        {
            "name": "export_frozen_non_cuda_reqs",
            "cmd": ["uv", "export", "--frozen", "--no-hashes", "--no-emit-project", "-o", str(af3_dir / "requirements_frozen_raw.txt")],
            "cwd": str(af3_dir),
            "env": {},
        },
        {
            "name": "install_non_cuda_reqs",
            "cmd": ["uv", "pip", "install", "--python", str(venv_py), "-r", str(af3_dir / "requirements_tpu_clean.txt")],
            "cwd": str(af3_dir),
            "env": {},
        },
        {
            "name": "install_pinned_tpu_jax",
            "cmd": [
                "uv", "pip", "install", "--python", str(venv_py),
                *PINNED_TPU_JAX_PACKAGES,
                *EXTRA_HALL_PACKAGES,
                "-f", LIBTPU_RELEASES_URL,
            ],
            "cwd": str(af3_dir),
            "env": {},
        },
        {
            "name": "install_af3_nodeps",
            "cmd": [str(venv_py), "-m", "pip", "install", "--no-deps", "."],
            "cwd": str(af3_dir),
            "env": {"CMAKE_TLS_VERIFY": "0"},
        },
        {
            "name": "run_build_data",
            "cmd": [str(build_data_bin)],
            "cwd": str(af3_dir),
            "env": {},
        },
    ]


def setup_colab_af3_tpu_env(
    *,
    af3_dir: Path = Path("/content/alphafold3"),
    venv_dir: Path = DEFAULT_CANONICAL_TPU_AF3_ENV,
    log_dir: Path = Path("/content/af3h_tpu/logs"),
    gdrive_cache_remote: str | None = None,
    rclone_bin: Path = af3w.DEFAULT_RCLONE_BIN,
    rclone_conf: Path = af3w.DEFAULT_RCLONE_CONF,
) -> Path:
    """Install or stream-unpack self-contained pure-TPU AF3 v3.0.4 env on Colab (idempotent)."""
    venv_py = venv_dir / "bin" / "python"
    if venv_py.exists() and ((af3_dir / "run_alphafold.py").exists() or (venv_dir / "run_alphafold.py").exists()):
        if (af3_dir / "run_alphafold.py").exists():
            patch_run_alphafold_for_tpu(af3_dir / "run_alphafold.py")
        chk = subprocess.run(
            [str(venv_py), "-c", "import alphafold3, jax, yaml, scipy; " + af3w.build_ccd_verify_py().replace("\n", "; ")],
            env=sanitize_process_env_for_tpu(os.environ),
            text=True,
            capture_output=True,
        )
        if chk.returncode == 0 and "AF3_CCD_NAG_OK" in chk.stdout and not check_no_cuda_packages(venv_py):
            log(f"Reusing existing TPU AF3 venv ({chk.stdout.strip()})")
            return venv_py

    # Check Drive TPU env cache (never touches GPU af3_env_py311.tar.zst!)
    if gdrive_cache_remote and af3w.rclone_remote_file_exists(
        gdrive_cache_remote, AF3_TPU_ENV_CACHE_NAME, rclone_bin=rclone_bin, rclone_conf=rclone_conf
    ):
        af3w.ensure_zstd_available()
        remote_obj = f"{gdrive_cache_remote.rstrip('/')}/{AF3_TPU_ENV_CACHE_NAME}"
        log(f"Pulling {AF3_TPU_ENV_CACHE_NAME} from Google Drive -> {venv_dir}...")
        shell_cmd = (
            f"set -o pipefail; "
            f"{shlex.quote(str(rclone_bin))} --config {shlex.quote(str(rclone_conf))} cat {shlex.quote(remote_obj)} "
            f"| tar --zstd -xf - -C /"
        )
        af3w.run_step_with_heartbeat(["bash", "-lc", shell_cmd])
        embedded_runner = venv_dir / "run_alphafold.py"
        if embedded_runner.exists() and not (af3_dir / "run_alphafold.py").exists():
            af3_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(embedded_runner, af3_dir / "run_alphafold.py")
        if (af3_dir / "run_alphafold.py").exists():
            patch_run_alphafold_for_tpu(af3_dir / "run_alphafold.py")
        if venv_py.exists() and not check_no_cuda_packages(venv_py):
            chk = subprocess.run(
                [str(venv_py), "-c", "import alphafold3, jax, yaml, scipy; " + af3w.build_ccd_verify_py().replace("\n", "; ")],
                env=sanitize_process_env_for_tpu(os.environ),
                text=True,
                capture_output=True,
            )
            if chk.returncode == 0 and "AF3_CCD_NAG_OK" in chk.stdout:
                log(f"AF3_TPU_ENV_GDRIVE_CACHE_HIT ({chk.stdout.strip()})")
                return venv_py

    for step in build_af3_tpu_install_commands(af3_dir=af3_dir, venv_dir=venv_dir):
        if step["name"] == "clone_af3" and af3_dir.exists():
            continue
        if step["name"] == "install_non_cuda_reqs":
            raw_txt = (af3_dir / "requirements_frozen_raw.txt").read_text(encoding="utf-8")
            clean_txt = strip_cuda_packages_from_requirements(raw_txt)
            (af3_dir / "requirements_tpu_clean.txt").write_text(clean_txt, encoding="utf-8")
        log(f"Setup step: {step['name']}...")
        af3w.run_step_with_heartbeat(
            step["cmd"], cwd=step["cwd"], env=step["env"], log_path=log_dir / f"setup_{step['name']}.log"
        )
        if step["name"] == "clone_af3":
            patched = patch_run_alphafold_for_tpu(af3_dir / "run_alphafold.py")
            log(f"Applied 7-line af3_tpu patch to {af3_dir / 'run_alphafold.py'} (modified={patched})")

    patch_run_alphafold_for_tpu(af3_dir / "run_alphafold.py")
    af3w.ensure_ccd_verified(venv_py, af3_dir, cache_dir=Path("/content/af3h_tpu/ccd_cache"), log_dir=log_dir)

    bad_pkgs = check_no_cuda_packages(venv_py)
    if bad_pkgs:
        raise RuntimeError(f"CUDA/Triton packages leaked into TPU venv: {bad_pkgs}")

    if gdrive_cache_remote and rclone_bin.exists() and rclone_conf.exists():
        try:
            sc_meta = af3w.make_af3_env_self_contained(venv_dir, af3_dir)
            log(f"Self-contained TPU env ready: {sc_meta}")
            af3w.ensure_zstd_available()
            rel_member = str(venv_dir.resolve().relative_to(Path("/")))
            tmp_obj = f"{gdrive_cache_remote.rstrip('/')}/{AF3_TPU_ENV_CACHE_NAME}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
            final_obj = f"{gdrive_cache_remote.rstrip('/')}/{AF3_TPU_ENV_CACHE_NAME}"
            af3w.run_step_with_heartbeat([str(rclone_bin), "--config", str(rclone_conf), "mkdir", gdrive_cache_remote.rstrip("/")])
            shell_cmd = (
                f"set -o pipefail; "
                f"tar --zstd -cf - -C / {shlex.quote(rel_member)} "
                f"| {shlex.quote(str(rclone_bin))} --config {shlex.quote(str(rclone_conf))} "
                f"--drive-chunk-size 128M rcat {shlex.quote(tmp_obj)}"
            )
            af3w.run_step_with_heartbeat(["bash", "-lc", shell_cmd])
            af3w.run_step_with_heartbeat([str(rclone_bin), "--config", str(rclone_conf), "moveto", tmp_obj, final_obj])
            log(f"AF3_TPU_ENV_GDRIVE_PUSH_OK -> {final_obj}")
        except Exception as exc:
            log(f"WARNING: failed to push {AF3_TPU_ENV_CACHE_NAME} to Drive cache (continuing run): {exc}")
    return venv_py


def _assert_no_nan_metrics(summary: Mapping[str, Any], conf: Mapping[str, Any], job_name: str) -> None:
    """Fail loud if AF3 summary/confidence outputs contain NaN or Inf values."""
    for key in ("iptm", "ptm", "ranking_score", "fraction_disordered"):
        if key in summary and summary[key] is not None:
            val = float(summary[key])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite AF3 summary metric {key}={val!r} for {job_name}")
    pae = conf.get("pae")
    if pae is not None:
        arr = np.asarray(pae, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite PAE matrix entries in AF3 output for {job_name}")


def _read_af3_outputs_local(out_dir: Path, job_name: str) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    safe_name = job_name.lower()
    for prefix in (job_name, safe_name):
        for base in (out_dir, out_dir / prefix):
            cif = base / f"{prefix}_model.cif"
            sum_p = base / f"{prefix}_summary_confidences.json"
            conf_p = base / f"{prefix}_confidences.json"
            if cif.exists() and sum_p.exists() and conf_p.exists():
                return (
                    cif,
                    json.loads(sum_p.read_text(encoding="utf-8")),
                    json.loads(conf_p.read_text(encoding="utf-8")),
                )
    raise FileNotFoundError(f"AF3 outputs not found in {out_dir} for job {job_name!r}")


class AF3TpuHotRunner:
    """Persistent in-memory JAX ModelRunner on Google Cloud TPU (`V6E1` / `v6e-1` ONLY, `32 GB` HBM).

    Strictly enforces:
      - `jax[tpu]` (`TpuDevice`, `V6E1` ONLY, never calls `jax.local_devices(backend='gpu')`)
      - `flash_attention == 'xla'` (rejects `'triton'` / `'cudnn'`)
      - Strips CUDA/GPU allocator env vars (`XLA_PYTHON_CLIENT_PREALLOCATE`, etc.)
      - Tight buckets `(256, 512, 768, 1024, 1536)` with `<= 1536` token cap
    """

    def __init__(
        self,
        af3_dir: str | Path = "/content/alphafold3",
        model_dir: str | Path = "/content/af3_models",
        jax_cache_dir: str | Path = "/tmp/jax_cache_V6E1",
        num_recycles: int = 3,
        num_diffusion_samples: int = 1,
        flash_attention: str = "xla",
        buckets: Sequence[int] = DEFAULT_TPU_AF3_BUCKETS,
        tpu_device: int = 0,
        max_tokens_cap: int = MAX_TPU_AF3_TOKENS,
    ) -> None:
        if str(flash_attention).strip().lower() != "xla":
            raise ValueError(
                f"AF3TpuHotRunner requires flash_attention='xla' on TPU, got {flash_attention!r}"
            )
        b_tuple, _ = resolve_tpu_af3_buckets(
            None, requested_buckets=list(buckets), max_tokens_cap=max_tokens_cap
        )
        strip_gpu_env_in_place()
        self.max_tokens_cap = int(max_tokens_cap)
        self.call_stats: list[dict[str, Any]] = []

        af3_root = Path(af3_dir)
        if "alphafold3" not in sys.modules and importlib.util.find_spec("alphafold3") is None and af3_root.exists():
            if str(af3_root) not in sys.path:
                sys.path.append(str(af3_root))

        from alphafold3.common import folding_input  # type: ignore[import-not-found]
        from alphafold3.constants import chemical_components  # type: ignore[import-not-found]
        from alphafold3.data import featurisation  # type: ignore[import-not-found]
        from alphafold3.model import model as af3_model  # type: ignore[import-not-found]
        from alphafold3.model import params as af3_params  # type: ignore[import-not-found]
        from alphafold3.model import post_processing  # type: ignore[import-not-found]
        from alphafold3.model.components import utils  # type: ignore[import-not-found]
        import haiku as hk  # type: ignore[import-not-found]
        import jax  # type: ignore[import-not-found]
        from jax import numpy as jnp  # type: ignore[import-not-found]

        Path(jax_cache_dir).mkdir(parents=True, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", str(jax_cache_dir))

        devices = jax.local_devices(backend="tpu")
        if not devices or not any(is_tpu_device(d) for d in devices):
            raise RuntimeError(f"Expected TpuDevice from jax.local_devices(backend='tpu'), got {devices!r}")
        device = devices[int(tpu_device)]
        if not is_tpu_device(device):
            raise RuntimeError(f"Selected device[{tpu_device}] is not a TpuDevice: {device!r}")
        dev_kind = str(getattr(device, "device_kind", "") or "")
        try:
            validate_tpu_v6e1(dev_kind)
        except ValueError as exc:
            raise RuntimeError(f"AF3TpuHotRunner requires V6E1 (TPU v6e-1); got {dev_kind!r}: {exc}") from exc
        try:
            mem_raw = device.memory_stats() or {}
            b_lim = float(mem_raw.get("bytes_limit") or 0.0)
            if b_lim > 0 and (b_lim / (1024.0 ** 3)) < MIN_V6E1_HBM_GB:
                raise RuntimeError(
                    f"AF3TpuHotRunner requires >= {MIN_V6E1_HBM_GB} GB HBM (V6E1); got {b_lim / (1024.0 ** 3):.2f} GB"
                )
        except RuntimeError:
            raise
        except Exception:
            pass

        cfg = af3_model.Model.Config()
        cfg.global_config.flash_attention_implementation = "xla"
        cfg.heads.diffusion.eval.num_samples = int(num_diffusion_samples)
        cfg.num_recycles = int(num_recycles)
        cfg.return_embeddings = False
        cfg.return_distogram = False

        model_params = af3_params.get_model_haiku_params(model_dir=pathlib.Path(model_dir))

        @hk.transform
        def forward_fn(batch: Any) -> Any:
            return af3_model.Model(cfg)(batch)

        jitted_apply = functools.partial(jax.jit(forward_fn.apply, device=device), model_params)

        self._folding_input = folding_input
        self._featurisation = featurisation
        self._post_processing = post_processing
        self._jax = jax
        self._buckets = b_tuple
        self._ccd = chemical_components.Ccd()
        self._device = device
        self._model_params = model_params
        self._jitted_apply = jitted_apply
        self._af3_model = af3_model
        self._utils = utils
        self._jnp = jnp

    def _call_featurise(self, fold_input: Any, ccd: Any) -> Any:
        import inspect

        fn = self._featurisation.featurise_input
        sig = inspect.signature(fn)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        ref_date = dt.date(2021, 9, 30)
        kwargs: dict[str, Any] = {
            "fold_input": fold_input,
            "buckets": self._buckets,
            "ccd": ccd,
            "verbose": False,
        }
        if has_var_kw or "ref_max_modified_date" in params:
            kwargs["ref_max_modified_date"] = ref_date
        elif "max_template_date" in params:
            kwargs["max_template_date"] = ref_date
        if has_var_kw or "resolve_msa_overlaps" in params:
            kwargs["resolve_msa_overlaps"] = False
        return fn(**kwargs)

    def _memory_snapshot(self) -> dict[str, int]:
        try:
            raw = self._device.memory_stats() or {}
            return {k: int(v) for k, v in raw.items() if isinstance(v, (int, float))}
        except Exception:
            return {}

    def predict_json(
        self, payload: dict[str, Any], out_dir: Path, job_name: str
    ) -> tuple[Path, dict[str, Any], dict[str, Any]]:
        est_tokens = af3w.estimate_af3_json_tokens(payload)
        if est_tokens > self.max_tokens_cap:
            raise ValueError(
                f"Job {job_name!r} estimated tokens {est_tokens} > TPU cap {self.max_tokens_cap}"
            )
        out_dir.mkdir(parents=True, exist_ok=True)
        fold_input = self._folding_input.Input.from_json(json.dumps(payload))
        ccd = self._ccd
        if getattr(fold_input, "user_ccd", None):
            from alphafold3.constants import chemical_components  # type: ignore[import-not-found]

            ccd = chemical_components.Ccd(user_ccd=fold_input.user_ccd)

        t0 = time.time()
        examples = self._call_featurise(fold_input, ccd)
        best_ir = None
        best_score: float | None = None
        identifier = self._model_params["__meta__"]["__identifier__"].tobytes()

        for seed, example in zip(fold_input.rng_seeds, examples):
            dev_example = self._jax.device_put(
                self._jax.tree_util.tree_map(
                    self._jnp.asarray, self._utils.remove_invalidly_typed_feats(example)
                ),
                self._device,
            )
            raw_res = self._jitted_apply(self._jax.random.PRNGKey(int(seed)), dev_example)
            res = self._jax.tree.map(
                lambda x: np.asarray(
                    x.astype(self._jnp.float32) if getattr(x, "dtype", None) == self._jnp.bfloat16 else x
                ),
                raw_res,
            )
            res_dict = dict(res)
            res_dict["__identifier__"] = identifier
            inf_results = list(
                self._af3_model.Model.get_inference_result(
                    batch=example, result=res_dict, target_name=fold_input.name
                )
            )
            for ir in inf_results:
                score = float(ir.metadata["ranking_score"])
                if best_score is None or score > best_score:
                    best_score = score
                    best_ir = ir

        if best_ir is None:
            raise RuntimeError(f"AF3 returned 0 inference results for {job_name}")

        self._post_processing.write_output(
            inference_result=best_ir,
            output_dir=str(out_dir),
            name=job_name,
        )
        cif_path, summary, conf = _read_af3_outputs_local(out_dir, job_name)
        _assert_no_nan_metrics(summary, conf, job_name)
        wall_s = time.time() - t0
        self.call_stats.append(
            {
                "job_name": job_name,
                "est_tokens": est_tokens,
                "wall_s": round(wall_s, 3),
                "memory_stats": self._memory_snapshot(),
            }
        )
        return cif_path, summary, conf


def cfg_has_target(cfg: Mapping[str, Any]) -> bool:
    """Return True iff `cfg` specifies a fixed receptor/target or glycan (False for targetless apo `af3_hall`)."""
    if str(cfg.get("target_seq") or "").strip():
        return True
    if str(cfg.get("target_fasta") or "").strip():
        return True
    if str(cfg.get("target_pdb") or "").strip():
        return True
    for st in cfg.get("states") or ():
        for ent in (st.get("chains") or () if isinstance(st, Mapping) else ()):
            if not isinstance(ent, Mapping):
                continue
            etype = str(ent.get("type") or "protein").lower()
            if etype == "glycan":
                return True
            if etype == "protein" and not ent.get("mutable") and str(ent.get("sequence") or "").strip():
                return True
    return False


def _resolve_protomer_lengths(cfg: Mapping[str, Any], protomers: Sequence[str]) -> dict[str, int]:
    """Resolve per-protomer token lengths from `binder_seq`, `seqs`, or `binder_length`."""
    ordered = list(protomers) or ["A"]
    n_p = len(ordered)
    if cfg.get("binder_seq"):
        raw_bs = str(cfg["binder_seq"]).strip()
        if n_p > 1 and "," in raw_bs:
            parts = [p.strip() for p in raw_bs.split(",") if p.strip()]
            if len(parts) == n_p:
                return {pk: len(seq) for pk, seq in zip(ordered, parts)}
        return {pk: len(raw_bs) for pk in ordered}
    if cfg.get("seqs") and isinstance(cfg["seqs"], (list, tuple)):
        seq_list = [str(s).strip() for s in cfg["seqs"] if str(s).strip()]
        if len(seq_list) == n_p:
            return {pk: len(seq) for pk, seq in zip(ordered, seq_list)}
        if seq_list:
            return {pk: len(seq_list[0]) for pk in ordered}
    raw_len = cfg.get("binder_length")
    if isinstance(raw_len, (list, tuple)):
        vals = [int(x) for x in raw_len]
    elif isinstance(raw_len, str) and "," in raw_len:
        vals = [int(x.strip()) for x in raw_len.split(",") if x.strip()]
    elif raw_len is not None:
        vals = [int(raw_len)]
    else:
        vals = [0]
    if len(vals) == 1 and n_p > 1:
        vals = vals * n_p
    if len(vals) == n_p:
        return {pk: int(v) for pk, v in zip(ordered, vals)}
    fallback = int(vals[0]) if vals else 0
    return {pk: fallback for pk in ordered}


def estimate_af3h_cfg_max_tokens(cfg: Mapping[str, Any]) -> int:
    """Estimate maximum complex token count from an `af3_hall` config (supports `states`, `oligo`, & targetless apo)."""
    gf = str(cfg.get("glycoform") or "").upper()
    gly_toks = 152 if gf == "A3G3F" else (120 if gf else 0)

    raw_states = cfg.get("states")
    if isinstance(raw_states, (list, tuple)) and raw_states:
        protomers: list[str] = []
        for st in raw_states:
            if not isinstance(st, Mapping):
                continue
            for ent in st.get("chains") or ():
                if isinstance(ent, Mapping) and str(ent.get("type") or "protein").lower() == "protein" and ent.get("mutable"):
                    pk = str(ent.get("protomer") or ent.get("id") or "A")
                    if pk not in protomers:
                        protomers.append(pk)
        p_lens = _resolve_protomer_lengths(cfg, protomers or ["A"])
        max_state_toks = 0
        for st in raw_states:
            if not isinstance(st, Mapping):
                continue
            st_toks = 0
            for ent in st.get("chains") or ():
                if not isinstance(ent, Mapping):
                    continue
                etype = str(ent.get("type") or "protein").lower()
                if etype == "protein":
                    seq = str(ent.get("sequence") or "").strip()
                    if seq:
                        st_toks += len(seq)
                    elif ent.get("mutable"):
                        pk = str(ent.get("protomer") or ent.get("id") or "A")
                        st_toks += int(p_lens.get(pk, 0))
                elif etype == "glycan":
                    egf = str(ent.get("glycoform") or gf or "").upper()
                    st_toks += 152 if egf == "A3G3F" else 120
            max_state_toks = max(max_state_toks, st_toks)
        if max_state_toks > 0:
            return max_state_toks

    oligo_raw = str(cfg.get("oligo") or "").strip()
    if oligo_raw:
        tokens = []
        protomers = []
        for raw_tok in oligo_raw.split(","):
            tok = raw_tok.strip()
            if not tok:
                continue
            chain_letters = tok[:-1] if tok.endswith(("+", "-")) else tok
            if chain_letters:
                tokens.append(chain_letters)
                for ch in chain_letters:
                    if ch not in protomers:
                        protomers.append(ch)
        if tokens:
            p_lens = _resolve_protomer_lengths(cfg, protomers or ["A"])
            return max(sum(p_lens.get(ch, 0) for ch in cl) for cl in tokens)

    t_seq = str(cfg.get("target_seq") or "").strip()
    if not t_seq and cfg.get("target_fasta"):
        fa_p = Path(str(cfg["target_fasta"]))
        if fa_p.exists():
            lines = [ln.strip() for ln in fa_p.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith(">")]
            t_seq = "".join(lines)
    b_lens = _resolve_protomer_lengths(cfg, ["A"])
    b_len = int(b_lens.get("A", 0))
    copies = max(1, int(cfg.get("binder_copies") or cfg.get("n_copies") or 1))
    return len(t_seq) + (b_len * copies) + gly_toks


def prepare_tpu_af3h_config(
    raw_cfg: Mapping[str, Any],
    *,
    af3_dir: Path,
    model_dir: Path,
    jax_cache_dir: Path,
    out_dir: Path,
    log_dir: Path,
    tmp_root: Path = Path("/tmp/af3h_tpu_tmp"),
    full_bare_cif: Path | None = None,
    max_steps_override: int | None = None,
    buckets: Sequence[int] = DEFAULT_TPU_AF3_BUCKETS,
    max_tokens_cap: int = MAX_TPU_AF3_TOKENS,
) -> tuple[dict[str, Any], int]:
    """Patch an `af3_hall` config for TPU execution (`flash_attention='xla'`, tight buckets, <= 1536 tokens)."""
    b_tuple, _ = resolve_tpu_af3_buckets(None, requested_buckets=list(buckets), max_tokens_cap=max_tokens_cap)
    cfg = dict(raw_cfg)
    est_tok = estimate_af3h_cfg_max_tokens(cfg)
    if est_tok > int(max_tokens_cap):
        raise ValueError(
            f"AF3H config estimated tokens {est_tok} exceeds TPU cap {int(max_tokens_cap)}"
        )

    cfg["af3_dir"] = str(af3_dir)
    cfg["model_dir"] = str(model_dir)
    cfg["jax_cache_dir"] = str(jax_cache_dir)
    cfg["out_dir"] = str(out_dir)
    cfg["log_dir"] = str(log_dir)
    cfg["tmp_root"] = str(tmp_root)
    cfg["flash_attention"] = "xla"
    cfg["buckets"] = list(b_tuple)
    if full_bare_cif is not None and cfg_has_target(cfg):
        cfg["full_bare_steric_cif"] = str(full_bare_cif)
    if max_steps_override is not None and int(max_steps_override) > 0:
        ms = int(max_steps_override)
        cfg["steps"] = ms
        cfg["max_steps"] = ms
        cfg["min_steps"] = min(int(cfg.get("min_steps") or ms), ms)
        cfg["plateau_enabled"] = False
        cfg["early_kill_step"] = None
    return cfg, est_tok


def summarize_tpu_benchmark(
    steps_jsonl: Path,
    *,
    tpu_info: Mapping[str, Any] | None = None,
    runner_stats: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute compile time, steady sec/step, HBM usage, and NaN sanity from an AF3H TPU run."""
    rows: list[dict[str, Any]] = []
    if steps_jsonl.exists():
        for ln in steps_jsonl.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if s:
                rows.append(json.loads(s))
    wall_times = [float(r["wall_s"]) for r in rows if r.get("wall_s") is not None]
    j_vals = [float(r["J"]) for r in rows if r.get("J") is not None]
    nan_count = sum(1 for v in j_vals if not math.isfinite(v))
    first_step_s = wall_times[0] if wall_times else None
    steady_times = wall_times[1:] if len(wall_times) > 1 else []
    steady_mean_s = round(sum(steady_times) / len(steady_times), 3) if steady_times else None

    peak_hbm_bytes = 0
    in_use_bytes = 0
    limit_bytes = int(((tpu_info or {}).get("memory_stats") or {}).get("bytes_limit") or 0)
    for st in (runner_stats or []):
        ms = st.get("memory_stats") or {}
        peak_hbm_bytes = max(peak_hbm_bytes, int(ms.get("peak_bytes_in_use") or 0))
        in_use_bytes = max(in_use_bytes, int(ms.get("bytes_in_use") or 0))
        limit_bytes = max(limit_bytes, int(ms.get("bytes_limit") or 0))

    return {
        "n_steps_recorded": len(rows),
        "first_step_compile_plus_run_s": round(first_step_s, 3) if first_step_s is not None else None,
        "steady_sec_per_step": steady_mean_s,
        "step_wall_s": [round(w, 3) for w in wall_times],
        "nan_score_count": nan_count,
        "j_scores": [round(v, 4) for v in j_vals],
        "tpu_device_kind": (tpu_info or {}).get("device_kind"),
        "hbm_limit_gb": round(limit_bytes / (1024.0 ** 3), 2) if limit_bytes > 0 else (tpu_info or {}).get("hbm_gb"),
        "hbm_peak_gb": round(peak_hbm_bytes / (1024.0 ** 3), 3) if peak_hbm_bytes > 0 else None,
        "hbm_in_use_gb": round(in_use_bytes / (1024.0 ** 3), 3) if in_use_bytes > 0 else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Colab Database-Free AF3 / AF3H TPU Worker (V6E1 / TPU v6e-1 ONLY).")
    ap.add_argument("--mode", choices=("setup-check", "af3h", "validate"), required=True)
    ap.add_argument("--tpu-accelerator", type=str, default=TPU_V6E1_ACCELERATOR, help="Must be V6E1 (V5E1 forbidden).")
    ap.add_argument("--config-json", type=Path, default=None, help="af3_hall config JSON (for --mode af3h).")
    ap.add_argument("--input-dir", type=Path, default=None, help="Directory of AF3 input JSONs (for --mode validate).")
    ap.add_argument("--full-bare-cif", type=Path, default=None, help="Optional full_bare_model.cif for cut-scar preflight.")
    ap.add_argument("--model-dir", type=Path, default=Path("/content/af3_models"))
    ap.add_argument("--af3-dir", type=Path, default=Path("/content/alphafold3"))
    ap.add_argument("--venv-dir", type=Path, default=DEFAULT_CANONICAL_TPU_AF3_ENV)
    ap.add_argument("--hall-dir", type=Path, default=Path("/content/af3h/hallucination"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--gdrive-cache-remote", type=str, default="")
    ap.add_argument("--rclone-bin", type=Path, default=af3w.DEFAULT_RCLONE_BIN)
    ap.add_argument("--rclone-conf", type=Path, default=af3w.DEFAULT_RCLONE_CONF)
    ap.add_argument("--af3-sha256", type=str, default=AF3_MODEL_SHA256)
    ap.add_argument("--buckets", type=str, default=",".join(str(b) for b in DEFAULT_TPU_AF3_BUCKETS))
    ap.add_argument("--max-steps-override", type=int, default=None, help="Optional step cap (e.g. 5 for smoke benchmark).")
    ap.add_argument("--dry-check", action="store_true", help="Run local preflight without Colab/TPU runtime.")
    args = ap.parse_args()

    tpu_accel = validate_tpu_v6e1(args.tpu_accelerator)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = args.out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_check:
        b_tuple, _ = resolve_tpu_af3_buckets(
            args.input_dir if args.mode == "validate" else None,
            requested_buckets=args.buckets,
        )
        summary: dict[str, Any] = {
            "status": "COLAB_AF3H_TPU_DRY_CHECK_PASS",
            "mode": args.mode,
            "tpu_accelerator": tpu_accel,
            "v5e1_forbidden": True,
            "buckets": list(b_tuple),
            "flash_attention": "xla",
            "jax_backend": "tpu",
            "tpu_env": build_af3_tpu_env(tpu_accel),
            "forbidden_gpu_env_vars_absent": True,
        }
        if args.mode == "af3h" and args.config_json is not None:
            raw_cfg = json.loads(args.config_json.read_text(encoding="utf-8"))
            patched_cfg, est_tok = prepare_tpu_af3h_config(
                raw_cfg,
                af3_dir=args.af3_dir,
                model_dir=args.model_dir,
                jax_cache_dir=Path("/tmp/jax_cache_V6E1"),
                out_dir=args.out_dir / "af3h_run",
                log_dir=log_dir,
                full_bare_cif=args.full_bare_cif,
                max_steps_override=args.max_steps_override,
                buckets=b_tuple,
            )
            summary["est_tokens"] = est_tok
            summary["patched_flash_attention"] = patched_cfg["flash_attention"]
            summary["patched_buckets"] = patched_cfg["buckets"]
        print(json.dumps(summary, indent=2))
        return 0

    gdrive_remote = (args.gdrive_cache_remote or "").strip() or None
    if args.mode in ("af3h", "validate"):
        if gdrive_remote and not (args.model_dir / "af3.bin").exists():
            af3w.pull_af3_bin_from_gdrive_cache(
                remote=gdrive_remote,
                model_dir=args.model_dir,
                expected_sha256=args.af3_sha256,
                rclone_bin=args.rclone_bin,
                rclone_conf=args.rclone_conf,
            )
        if not (args.model_dir / "af3.bin").exists():
            raise FileNotFoundError(f"Missing ephemeral af3.bin at {args.model_dir / 'af3.bin'}")

    venv_py = setup_colab_af3_tpu_env(
        af3_dir=args.af3_dir,
        venv_dir=args.venv_dir,
        log_dir=log_dir,
        gdrive_cache_remote=gdrive_remote,
        rclone_bin=args.rclone_bin,
        rclone_conf=args.rclone_conf,
    )
    tpu_info = detect_tpu_environment(venv_py, tpu_tag=tpu_accel)
    tpu_key = validate_tpu_v6e1(str(tpu_info["tpu_key"]))
    jax_cache_dir = DEFAULT_TPU_JAX_CACHE_DIR if gdrive_remote else Path(f"/tmp/jax_cache_{tpu_key}")
    tpu_env = sanitize_process_env_for_tpu(os.environ, tpu_tag=tpu_key, jax_cache_dir=jax_cache_dir)
    jax_cache_dir.mkdir(parents=True, exist_ok=True)
    log(f"TPU detected: {tpu_info['device_kind']} (hbm={tpu_info.get('hbm_gb')} GB, key={tpu_key}); env={build_af3_tpu_env(tpu_key, jax_cache_dir=jax_cache_dir)}")

    if args.mode == "setup-check":
        (args.out_dir / "tpu_setup_check.json").write_text(
            json.dumps(tpu_info, indent=2) + "\n", encoding="utf-8"
        )
        log("DONE: mode=setup-check")
        return 0

    jax_hit = False
    jax_pre_snap: set[tuple[str, int, int]] | None = None
    if gdrive_remote:
        try:
            jax_hit, jax_pre_snap = af3w.pull_jax_cache_from_gdrive(
                remote=gdrive_remote,
                gpu_tag=tpu_key,
                jax_cache_dir=jax_cache_dir,
                rclone_bin=args.rclone_bin,
                rclone_conf=args.rclone_conf,
            )
        except Exception as exc:
            log(f"WARNING: TPU JAX cache Drive pull failed (continuing cold): {exc}")

    try:
        if args.mode == "validate":
            if args.input_dir is None or not args.input_dir.exists():
                raise FileNotFoundError(f"--mode validate requires existing --input-dir: {args.input_dir}")
            val_out = args.out_dir / "val_af3"
            val_out.mkdir(parents=True, exist_ok=True)
            resolved_buckets, max_tok = resolve_tpu_af3_buckets(
                args.input_dir, requested_buckets=args.buckets
            )
            cmd = build_af3_tpu_validate_cmd(
                venv_py=venv_py,
                af3_dir=args.af3_dir,
                model_dir=args.model_dir,
                input_dir=args.input_dir,
                output_dir=val_out,
                buckets=resolved_buckets,
                flash_attention_implementation="xla",
                jax_backend="tpu",
                jax_compilation_cache_dir=jax_cache_dir,
            )
            log(f"Running TPU AF3 validate (max_tokens={max_tok}, buckets={resolved_buckets}): {' '.join(cmd)}")
            af3w.run_step_with_heartbeat(cmd, env=tpu_env, log_path=log_dir / "af3_tpu_validate.log")
            (args.out_dir / "colab_af3h_tpu_summary.json").write_text(
                json.dumps(
                    {
                        "mode": "validate",
                        "tpu_info": tpu_info,
                        "flash_attention_implementation": "xla",
                        "jax_backend": "tpu",
                        "max_tokens": max_tok,
                        "buckets": list(resolved_buckets),
                        "val_out": str(val_out),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            log("DONE: mode=validate")
            return 0

        # mode == "af3h"
        if args.config_json is None or not args.config_json.exists():
            raise FileNotFoundError(f"--mode af3h requires --config-json: {args.config_json}")
        raw_cfg = json.loads(args.config_json.read_text(encoding="utf-8"))
        resolved_buckets, _ = resolve_tpu_af3_buckets(None, requested_buckets=args.buckets)
        cfg, est_tok = prepare_tpu_af3h_config(
            raw_cfg,
            af3_dir=args.af3_dir,
            model_dir=args.model_dir,
            jax_cache_dir=jax_cache_dir,
            out_dir=args.out_dir / "af3h_run",
            log_dir=log_dir,
            full_bare_cif=args.full_bare_cif,
            max_steps_override=args.max_steps_override,
            buckets=resolved_buckets,
        )
        if cfg_has_target(cfg):
            preflight_rep = af3w.run_af3h_cut_scar_preflight(
                cfg,
                hall_dir=args.hall_dir,
                full_bare_cif=args.full_bare_cif,
                python_exe=venv_py,
            )
            log(
                f"Cut-scar preflight passed (est_tokens={est_tok}, buckets={cfg['buckets']}): "
                f"checked={preflight_rep.get('checked')} crop={preflight_rep.get('crop_range')}"
            )
        else:
            log(
                f"Targetless apo AF3H run detected (oligo={cfg.get('oligo')!r}, est_tokens={est_tok}, "
                f"buckets={cfg['buckets']}); bypassing Sushi4 cut-scar preflight."
            )
        patched_cfg = args.out_dir / "af3h_tpu_patched_config.json"
        patched_cfg.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

        stats_json = args.out_dir / "tpu_runner_stats.json"
        driver = (
            "import json, sys\n"
            f"sys.path.insert(0, {str(_SCRIPTS_DIR)!r})\n"
            f"sys.path.insert(0, {str(args.hall_dir)!r})\n"
            "import colab_af3h_tpu_worker as tpuw\n"
            "from af3_hall.mcmc import run\n"
            "tpuw.strip_gpu_env_in_place()\n"
            f"cfg = json.loads(open({str(patched_cfg)!r}).read())\n"
            "runner = tpuw.AF3TpuHotRunner(\n"
            "    af3_dir=cfg['af3_dir'],\n"
            "    model_dir=cfg['model_dir'],\n"
            "    jax_cache_dir=cfg['jax_cache_dir'],\n"
            "    num_recycles=int(cfg.get('num_recycles', 3)),\n"
            "    num_diffusion_samples=int(cfg.get('num_diffusion_samples', 1)),\n"
            "    flash_attention='xla',\n"
            "    buckets=cfg['buckets'],\n"
            ")\n"
            "out = run(cfg, runner=runner)\n"
            f"open({str(stats_json)!r}, 'w').write(json.dumps(runner.call_stats, indent=2))\n"
            "print('AF3H_TPU_RUN_DONE:', out)\n"
        )
        log(
            f"Launching TPU AF3H (max_steps={cfg.get('max_steps')}, "
            f"flash_attention={cfg['flash_attention']}, buckets={cfg['buckets']})..."
        )
        af3w.run_step_with_heartbeat([str(venv_py), "-u", "-c", driver], env=tpu_env, log_path=log_dir / "af3h_tpu_mcmc.log")
        runner_stats = json.loads(stats_json.read_text(encoding="utf-8")) if stats_json.exists() else []
        bench = summarize_tpu_benchmark(
            Path(cfg["out_dir"]) / "steps.jsonl",
            tpu_info=tpu_info,
            runner_stats=runner_stats,
        )
        (args.out_dir / "tpu_benchmark_summary.json").write_text(
            json.dumps(bench, indent=2) + "\n", encoding="utf-8"
        )
        log(f"DONE: mode=af3h bench={bench}")
        return 0
    finally:
        if gdrive_remote:
            try:
                af3w.push_jax_cache_to_gdrive(
                    remote=gdrive_remote,
                    gpu_tag=tpu_key,
                    jax_cache_dir=jax_cache_dir,
                    pre_snapshot=jax_pre_snap,
                    had_remote_cache=jax_hit,
                    rclone_bin=args.rclone_bin,
                    rclone_conf=args.rclone_conf,
                )
            except Exception as exc:
                log(f"WARNING: TPU JAX cache Drive push failed (non-fatal): {exc}")
        if args.rclone_conf is not None:
            Path(args.rclone_conf).unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
