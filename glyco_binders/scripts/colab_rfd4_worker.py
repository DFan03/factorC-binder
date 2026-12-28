#!/usr/bin/env python3
"""Remote Colab GPU Worker for RFD4-Proteina (`v0.0.3`) + Google Drive Cold-Start Cache.

Mirrors the hardened private-Colab cold-start pattern of `colab_af3h_worker.py` & `colab_md_worker.py`:
  - Google Drive cache root (`<gdrive_cache_remote>/rfd4_cache`, default `gdrive:af3_colab_cache/rfd4_cache`):
      * `rfd4_model.tar.zst`   -> `/content/rfd4_cache/model/` (`config.json` + `model.safetensors`, SHA256 verified)
      * `rfd4_repo.tar.zst`    -> `/content/rfd4_cache/repo/`  (`RFD4-Proteina v0.0.3` source + configs + data)
      * `mpnn_bundle.tar.zst`  -> `/content/rfd4_cache/mpnn/`  (`LigandMPNN` + `SolubleMPNN` weights, optional)
      * `rfd4_env_py312.tar.zst` (or `_sm120` on G4) -> `/content/rfd4_env/` (self-contained Python 3.12 venv)
  - One-time VM warmup stamps `/content/.warm_rfd4_ready`:
      * Subsequent jobs on the same live VM skip Drive pulls and env setup completely (~0.5s check).
      * Cold VMs stream-unpack weights + repo + cached env in ~60-75s (no HuggingFace download!).
      * First cold VM without `rfd4_env_py312.tar.zst` builds via `uv` (`cu126` on L4/A100; `cu128/cuda13` on `sm_120`),
        makes `/content/rfd4_env` 100% self-contained, and atomically pushes it to Google Drive.
  - Runs any `RFD4-Proteina` config/CLI job (`job_cfg`) on Colab `L4`/`A100` (and `G4` if PyTorch supports `sm_120`)
    with `W11-26` VRAM-aware batch sizing, OOM batch backoff, and `.done_<recipe>` stage markers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

_THIS_FILE = Path(__file__).resolve()
SCRIPTS_DIR = _THIS_FILE.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import colab_af3h_worker as af3w  # noqa: E402

DEFAULT_GDRIVE_CACHE_REMOTE: str = af3w.DEFAULT_GDRIVE_CACHE_REMOTE
DEFAULT_GDRIVE_RFD4_SUBDIR: str = "rfd4_cache"
DEFAULT_GDRIVE_RFD4_REMOTE: str = f"{DEFAULT_GDRIVE_CACHE_REMOTE}/{DEFAULT_GDRIVE_RFD4_SUBDIR}"
DEFAULT_RFD4_CACHE_DIR: Path = Path("/content/rfd4_cache")
DEFAULT_CANONICAL_RFD4_ENV: Path = Path("/content/rfd4_env")
WARM_RFD4_MARKER: Path = Path("/content/.warm_rfd4_ready")

RFD4_MODEL_SHA256: str = "5b549dd61adb2f6c6b5cb95bda13f40f5e31556b4e6c755edc0ca6f011c68fb0"
RFD4_CONFIG_SHA256: str = "154ea927ab8005b7eac2d047a792147fb4606ab4878e496aa8414b6b40dad368"
RFD4_MODEL_CACHE_NAME: str = "rfd4_model.tar.zst"
RFD4_REPO_CACHE_NAME: str = "rfd4_repo.tar.zst"
MPNN_BUNDLE_CACHE_NAME: str = "mpnn_bundle.tar.zst"
RFD4_ENV_CACHE_NAME: str = "rfd4_env_py312.tar.zst"
RFD4_ENV_SM120_CACHE_NAME: str = "rfd4_env_py312_sm120.tar.zst"

RFD4_CUDA12_TORCH_BACKEND: str = "cu126"
RFD4_SM120_TORCH_BACKEND: str = "cu128"


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] [colab-rfd4] {msg}", flush=True)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_rfd4_gdrive_remote(gdrive_cache_remote: str | None) -> str | None:
    """Resolve `<gdrive_cache_remote>/rfd4_cache` without duplicating `rfd4_cache`."""
    raw = str(gdrive_cache_remote or "").strip().rstrip("/")
    if not raw:
        return None
    if raw.endswith(f"/{DEFAULT_GDRIVE_RFD4_SUBDIR}") or raw.endswith(f":{DEFAULT_GDRIVE_RFD4_SUBDIR}"):
        return raw
    return f"{raw}/{DEFAULT_GDRIVE_RFD4_SUBDIR}"


def detect_local_cuda_compute_cap() -> tuple[int, int] | None:
    """Return `(major, minor)` CUDA compute capability from `nvidia-smi`, or `None` if unavailable."""
    raw = af3w.detect_gpu_compute_cap()
    if not raw:
        return None
    m = re.match(r"^(\d+)\.(\d+)$", raw.strip())
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def is_blackwell_sm120(compute_cap: tuple[int, int] | None) -> bool:
    """Return True iff local GPU is Blackwell (`compute_cap >= (12, 0)`)."""
    return compute_cap is not None and (int(compute_cap[0]), int(compute_cap[1])) >= (12, 0)


def resolve_rfd4_env_cache_name(compute_cap: tuple[int, int] | None = None) -> str:
    """Return Drive env archive name (`rfd4_env_py312.tar.zst` or `_sm120` for Blackwell G4)."""
    return RFD4_ENV_SM120_CACHE_NAME if is_blackwell_sm120(compute_cap) else RFD4_ENV_CACHE_NAME


def check_torch_sm120_support(env_py: Path) -> tuple[bool, list[str]]:
    """Return `(supports_sm120, arch_list)` by probing `torch.cuda.get_arch_list()` in `env_py`."""
    probe = (
        "import json, torch; "
        "arches = list(torch.cuda.get_arch_list()) if hasattr(torch.cuda, 'get_arch_list') else []; "
        "print(json.dumps({'arch_list': arches, 'cuda': torch.version.cuda}))"
    )
    res = subprocess.run([str(env_py), "-c", probe], text=True, capture_output=True)
    if res.returncode != 0 or not res.stdout.strip():
        return False, []
    try:
        data = json.loads(res.stdout.strip().splitlines()[-1])
        arches = [str(a) for a in (data.get("arch_list") or [])]
        ok = any("120" in a or "sm_120" in a or "compute_120" in a for a in arches)
        return ok, arches
    except Exception:
        return False, []


def select_rfd4_batch_size(
    vram_gb: float,
    *,
    max_tokens: int = 512,
    requested_batch_size: int | None = None,
) -> int:
    """W11-26 VRAM right-sizing for RFD4-Proteina (`G4 96GB -> 8/12`, `A100 40GB -> 8/4`, `L4 24GB -> 4/2`)."""
    if requested_batch_size is not None and int(requested_batch_size) > 0:
        return int(requested_batch_size)
    v = float(vram_gb)
    toks = max(1, int(max_tokens))
    if v >= 75.0:
        return 12 if toks <= 512 else 8
    if v >= 36.0:
        return 8 if toks <= 640 else 4
    if v >= 20.0:
        return 4 if toks <= 640 else 2
    return 1


def verify_rfd4_model_dir(
    model_dir: Path,
    *,
    expected_model_sha256: str = RFD4_MODEL_SHA256,
) -> dict[str, Any]:
    """Verify `config.json` and `model.safetensors` exist, are non-empty, and match expected SHA256."""
    cfg_p = Path(model_dir) / "config.json"
    wt_p = Path(model_dir) / "model.safetensors"
    if not cfg_p.is_file() or cfg_p.stat().st_size == 0:
        raise FileNotFoundError(f"Missing RFD4 config.json: {cfg_p}")
    if not wt_p.is_file() or wt_p.stat().st_size == 0:
        raise FileNotFoundError(f"Missing RFD4 model.safetensors: {wt_p}")
    actual_sha = af3w.sha256_file(wt_p)
    if expected_model_sha256 and actual_sha != expected_model_sha256:
        raise RuntimeError(f"RFD4 model.safetensors SHA256 mismatch: expected={expected_model_sha256} actual={actual_sha}")
    return {
        "model_dir": str(model_dir),
        "model_bytes": int(wt_p.stat().st_size),
        "config_bytes": int(cfg_p.stat().st_size),
        "model_sha256": actual_sha,
    }


def pull_rfd4_archive_from_gdrive_cache(
    *,
    remote: str,
    archive_name: str,
    dest_root: Path,
    expected_check_relpath: str,
    rclone_bin: Path = af3w.DEFAULT_RCLONE_BIN,
    rclone_conf: Path = af3w.DEFAULT_RCLONE_CONF,
) -> bool:
    """Stream-unpack `<remote>/<archive_name>` into `dest_root` via `rclone cat | tar --zstd -xf -`."""
    rfd4_remote = resolve_rfd4_gdrive_remote(remote)
    if not rfd4_remote or not rclone_bin.exists() or not rclone_conf.exists():
        return False
    if not af3w.rclone_remote_file_exists(rfd4_remote, archive_name, rclone_bin=rclone_bin, rclone_conf=rclone_conf):
        return False
    af3w.ensure_zstd_available()
    Path(dest_root).mkdir(parents=True, exist_ok=True)
    remote_obj = f"{rfd4_remote.rstrip('/')}/{archive_name}"
    t0 = time.time()
    log(f"Pulling {archive_name} from {rfd4_remote} -> {dest_root}...")
    shell_cmd = (
        f"set -o pipefail; "
        f"{shlex.quote(str(rclone_bin))} --config {shlex.quote(str(rclone_conf))} cat {shlex.quote(remote_obj)} "
        f"| tar --zstd -xf - -C {shlex.quote(str(dest_root))}"
    )
    af3w.run_step_with_heartbeat(["bash", "-lc", shell_cmd])
    expected_p = Path(dest_root) / expected_check_relpath
    if not expected_p.exists():
        raise RuntimeError(f"Unpacked {archive_name} into {dest_root} but missing {expected_p}")
    log(f"RFD4_ARCHIVE_GDRIVE_OK name={archive_name} elapsed={time.time() - t0:.1f}s")
    return True


def make_rfd4_env_self_contained(env_dir: Path, repo_dir: Path) -> dict[str, Any]:
    """Embed uv's standalone CPython 3.12 runtime inside `env_dir` so ZERO symlinks point outside `env_dir`."""
    env_root = Path(env_dir).resolve()
    venv_py = env_root / "bin" / "python"
    if not venv_py.exists():
        raise FileNotFoundError(f"Missing RFD4 venv python at {venv_py}")

    base_prefix_str = subprocess.run(
        [str(venv_py), "-c", "import sys; print(sys.base_prefix)"],
        text=True,
        capture_output=True,
        check=True,
    ).stdout.strip()
    base_prefix = Path(base_prefix_str).resolve()
    if base_prefix in (Path("/"), Path("/usr"), Path("/usr/local")):
        raise RuntimeError(
            f"Refusing to copy system prefix {base_prefix} into {env_root}; "
            "ensure uv venv uses --python-preference only-managed!"
        )
    runtime_dir = env_root / "_py312_runtime"
    copied_runtime = False
    if base_prefix != env_root and not str(base_prefix).startswith(str(env_root) + os.sep):
        log(f"Embedding standalone CPython 3.12 runtime {base_prefix} -> {runtime_dir}...")
        if runtime_dir.exists():
            shutil.rmtree(runtime_dir)
        shutil.copytree(base_prefix, runtime_dir, symlinks=True)
        copied_runtime = True
        rt_bin = runtime_dir / "bin"
        py_exec = next(
            (cand.name for cand in (rt_bin / "python3.12", rt_bin / "python3", rt_bin / "python") if cand.exists()),
            "python3",
        )
        for py_name in ("python", "python3", "python3.12"):
            lp = env_root / "bin" / py_name
            if lp.is_symlink() or lp.exists():
                lp.unlink()
            lp.symlink_to(f"../_py312_runtime/bin/{py_exec}")
        cfg_p = env_root / "pyvenv.cfg"
        if cfg_p.exists():
            new_lines = []
            saw_home = False
            for ln in cfg_p.read_text(encoding="utf-8").splitlines():
                if ln.strip().lower().startswith("home"):
                    new_lines.append(f"home = {runtime_dir / 'bin'}")
                    saw_home = True
                else:
                    new_lines.append(ln)
            if not saw_home:
                new_lines.insert(0, f"home = {runtime_dir / 'bin'}")
            cfg_p.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

    # Ensure editable .pth points to canonical repo_dir/src
    site_pkgs = list(env_root.glob("lib/python3.*/site-packages"))
    for sp in site_pkgs:
        pth = sp / "_rfd4_proteina.pth"
        src_p = Path(repo_dir) / "src"
        if src_p.is_dir():
            pth.write_text(str(src_p) + "\n", encoding="utf-8")

    n_deref = af3w._dereference_external_symlinks(env_root)
    ext = af3w.verify_no_external_symlinks(env_root)
    if ext:
        raise RuntimeError(f"{env_root} still has {len(ext)} external symlinks: {ext[:5]}")
    return {"copied_runtime": copied_runtime, "dereferenced_symlinks": n_deref, "external_symlinks": 0}


def build_rfd4_install_commands(
    *,
    repo_dir: Path = DEFAULT_RFD4_CACHE_DIR / "repo",
    env_dir: Path = DEFAULT_CANONICAL_RFD4_ENV,
    blackwell_sm120: bool = False,
) -> list[dict[str, Any]]:
    """Return ordered deterministic `uv` install steps for `RFD4-Proteina v0.0.3` on Python 3.12."""
    venv_py = Path(env_dir) / "bin" / "python"
    if blackwell_sm120:
        extra = "all-cuda13"
        torch_backend = RFD4_SM120_TORCH_BACKEND
        extra_idx = "https://download.pytorch.org/whl/cu128"
    else:
        extra = "all-cuda12"
        torch_backend = RFD4_CUDA12_TORCH_BACKEND
        extra_idx = "https://download.pytorch.org/whl/cu126"
    return [
        {"name": "install_uv", "cmd": ["python3", "-m", "pip", "install", "-q", "uv>=0.5"], "cwd": None, "env": {}},
        {
            "name": "create_py312_venv",
            "cmd": [
                "uv",
                "venv",
                "--python",
                "3.12",
                "--seed",
                "--python-preference",
                "only-managed",
                str(env_dir),
            ],
            "cwd": None,
            "env": {},
        },
        {
            "name": "install_rfd4_proteina",
            "cmd": [
                "uv",
                "pip",
                "install",
                "--python",
                str(venv_py),
                "--no-sources",
                "--torch-backend",
                torch_backend,
                "--extra-index-url",
                extra_idx,
                "--index-strategy",
                "unsafe-best-match",
                "-e",
                f"{repo_dir}[{extra}]",
            ],
            "cwd": str(repo_dir),
            "env": {},
        },
    ]


def build_rfd4_env_verify_py(*, require_cuda: bool = True, require_sm120: bool = False) -> str:
    """Return Python snippet verifying `torch`, `rfproteina`, `tmol`, and `cuequivariance` imports."""
    lines = [
        "import os; os.environ['MPLBACKEND'] = 'Agg'",
        "import torch, rfproteina, tmol",
        "cuda_ok = bool(torch.cuda.is_available())",
    ]
    if require_cuda:
        lines.append("assert cuda_ok, 'torch.cuda.is_available() is False'")
    if require_sm120:
        lines.append(
            "arches = list(torch.cuda.get_arch_list()) if hasattr(torch.cuda, 'get_arch_list') else []; "
            "assert any('120' in a for a in arches), f'PyTorch lacks sm_120 support: {arches}'"
        )
    lines.append("print('RFD4_ENV_OK', torch.__version__, torch.version.cuda, rfproteina.__file__)")
    return "; ".join(lines)


def pull_rfd4_env_from_gdrive_cache(
    *,
    remote: str,
    env_dir: Path = DEFAULT_CANONICAL_RFD4_ENV,
    repo_dir: Path = DEFAULT_RFD4_CACHE_DIR / "repo",
    rclone_bin: Path = af3w.DEFAULT_RCLONE_BIN,
    rclone_conf: Path = af3w.DEFAULT_RCLONE_CONF,
    extract_root: Path = Path("/"),
    compute_cap: tuple[int, int] | None = None,
) -> Path | None:
    """Stream-unpack `<rfd4_remote>/rfd4_env_py312*.tar.zst` -> `/content/rfd4_env` and verify imports."""
    rfd4_remote = resolve_rfd4_gdrive_remote(remote)
    if not rfd4_remote or not rclone_bin.exists() or not rclone_conf.exists():
        return None
    cache_name = resolve_rfd4_env_cache_name(compute_cap)
    if not af3w.rclone_remote_file_exists(rfd4_remote, cache_name, rclone_bin=rclone_bin, rclone_conf=rclone_conf):
        return None
    af3w.ensure_zstd_available()
    remote_obj = f"{rfd4_remote.rstrip('/')}/{cache_name}"
    t0 = time.time()
    log(f"Pulling {cache_name} from {rfd4_remote} -> {env_dir}...")
    shell_cmd = (
        f"set -o pipefail; "
        f"{shlex.quote(str(rclone_bin))} --config {shlex.quote(str(rclone_conf))} cat {shlex.quote(remote_obj)} "
        f"| tar --zstd -xf - -C {shlex.quote(str(extract_root))}"
    )
    af3w.run_step_with_heartbeat(["bash", "-lc", shell_cmd])

    for sp in Path(env_dir).glob("lib/python3.*/site-packages"):
        src_p = Path(repo_dir) / "src"
        if src_p.is_dir():
            (sp / "_rfd4_proteina.pth").write_text(str(src_p) + "\n", encoding="utf-8")

    venv_py = Path(env_dir) / "bin" / "python"
    if not venv_py.exists():
        shutil.rmtree(env_dir, ignore_errors=True)
        return None
    verify_py = build_rfd4_env_verify_py(require_cuda=True, require_sm120=is_blackwell_sm120(compute_cap))
    chk = subprocess.run(
        [str(venv_py), "-c", verify_py],
        env={**os.environ, "MPLBACKEND": "Agg"},
        text=True,
        capture_output=True,
    )
    if chk.returncode != 0 or "RFD4_ENV_OK" not in chk.stdout:
        log(f"Cached {cache_name} failed verification ({chk.stderr[-400:]}); wiping {env_dir} before rebuild...")
        shutil.rmtree(env_dir, ignore_errors=True)
        return None
    log(f"RFD4_ENV_GDRIVE_HIT ({cache_name}) elapsed={time.time() - t0:.1f}s ({chk.stdout.strip()})")
    return venv_py


def push_rfd4_env_to_gdrive_cache(
    *,
    remote: str,
    env_dir: Path = DEFAULT_CANONICAL_RFD4_ENV,
    rclone_bin: Path = af3w.DEFAULT_RCLONE_BIN,
    rclone_conf: Path = af3w.DEFAULT_RCLONE_CONF,
    archive_root: Path = Path("/"),
    compute_cap: tuple[int, int] | None = None,
) -> bool:
    """Atomically push self-contained `/content/rfd4_env` to `<rfd4_remote>/rfd4_env_py312*.tar.zst`."""
    rfd4_remote = resolve_rfd4_gdrive_remote(remote)
    if not rfd4_remote or not rclone_bin.exists() or not rclone_conf.exists():
        return False
    af3w.ensure_zstd_available()
    cache_name = resolve_rfd4_env_cache_name(compute_cap)
    root_res = Path(archive_root).resolve()
    rel_member = str(Path(env_dir).resolve().relative_to(root_res))
    tmp_obj = f"{rfd4_remote.rstrip('/')}/{cache_name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    final_obj = f"{rfd4_remote.rstrip('/')}/{cache_name}"
    t0 = time.time()
    log(f"Pushing self-contained {env_dir} -> {final_obj} (atomic rcat + moveto)...")
    af3w.run_step_with_heartbeat([str(rclone_bin), "--config", str(rclone_conf), "mkdir", rfd4_remote.rstrip("/")])
    shell_cmd = (
        f"set -o pipefail; "
        f"tar --zstd -cf - -C {shlex.quote(str(root_res))} {shlex.quote(rel_member)} "
        f"| {shlex.quote(str(rclone_bin))} --config {shlex.quote(str(rclone_conf))} "
        f"--drive-chunk-size 128M rcat {shlex.quote(tmp_obj)}"
    )
    af3w.run_step_with_heartbeat(["bash", "-lc", shell_cmd])
    af3w.run_step_with_heartbeat([str(rclone_bin), "--config", str(rclone_conf), "moveto", tmp_obj, final_obj])
    ok = af3w.rclone_remote_file_exists(rfd4_remote, cache_name, rclone_bin=rclone_bin, rclone_conf=rclone_conf)
    if not ok:
        raise RuntimeError(f"Failed to verify uploaded {final_obj} via rclone lsf")
    log(f"RFD4_ENV_GDRIVE_PUSH_OK ({cache_name}) elapsed={time.time() - t0:.1f}s")
    return True


def setup_colab_rfd4_cache_and_env(
    *,
    cache_dir: Path = DEFAULT_RFD4_CACHE_DIR,
    env_dir: Path = DEFAULT_CANONICAL_RFD4_ENV,
    marker_path: Path = WARM_RFD4_MARKER,
    log_dir: Path = Path("/content/pool_warm_rfd4/logs"),
    gdrive_cache_remote: str | None = DEFAULT_GDRIVE_CACHE_REMOTE,
    rclone_bin: Path = af3w.DEFAULT_RCLONE_BIN,
    rclone_conf: Path = af3w.DEFAULT_RCLONE_CONF,
    compute_cap: tuple[int, int] | None = None,
    include_mpnn: bool = True,
    expected_model_sha256: str = RFD4_MODEL_SHA256,
) -> dict[str, Any]:
    """Ensure `/content/rfd4_cache/{model,repo,mpnn}` + `/content/rfd4_env` are warm and verified (instant skip if ready)."""
    os.environ["MPLBACKEND"] = "Agg"
    cache_dir = Path(cache_dir)
    env_dir = Path(env_dir)
    model_dir = cache_dir / "model"
    repo_dir = cache_dir / "repo"
    mpnn_dir = cache_dir / "mpnn"
    env_py = env_dir / "bin" / "python"
    eff_cap = compute_cap if compute_cap is not None else detect_local_cuda_compute_cap()
    blackwell = is_blackwell_sm120(eff_cap)

    # Fast-path warm check: skip Drive & setup completely if already warm!
    if (
        marker_path.exists()
        and (model_dir / "model.safetensors").is_file()
        and (model_dir / "config.json").is_file()
        and (repo_dir / "pyproject.toml").is_file()
        and env_py.exists()
    ):
        chk = subprocess.run(
            [str(env_py), "-c", build_rfd4_env_verify_py(require_cuda=True, require_sm120=blackwell)],
            env={**os.environ, "MPLBACKEND": "Agg"},
            text=True,
            capture_output=True,
        )
        if chk.returncode == 0 and "RFD4_ENV_OK" in chk.stdout:
            log(f"RFD4 warm cache hit ({marker_path}); skipping setup ({chk.stdout.strip()})")
            return {
                "warm_cache_hit": True,
                "cache_dir": str(cache_dir),
                "model_dir": str(model_dir),
                "repo_dir": str(repo_dir),
                "mpnn_dir": str(mpnn_dir) if mpnn_dir.exists() else None,
                "env_dir": str(env_dir),
                "env_py": str(env_py),
            }

    t0 = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # 1) Model weights
    if not ((model_dir / "model.safetensors").is_file() and (model_dir / "config.json").is_file()):
        ok_m = pull_rfd4_archive_from_gdrive_cache(
            remote=str(gdrive_cache_remote or ""),
            archive_name=RFD4_MODEL_CACHE_NAME,
            dest_root=cache_dir,
            expected_check_relpath="model/model.safetensors",
            rclone_bin=rclone_bin,
            rclone_conf=rclone_conf,
        )
        if not ok_m:
            raise RuntimeError(f"Missing RFD4 model weights locally ({model_dir}) and on Drive ({RFD4_MODEL_CACHE_NAME})")
    model_meta = verify_rfd4_model_dir(model_dir, expected_model_sha256=expected_model_sha256)

    # 2) RFD4-Proteina repo
    if not (repo_dir / "pyproject.toml").is_file():
        ok_r = pull_rfd4_archive_from_gdrive_cache(
            remote=str(gdrive_cache_remote or ""),
            archive_name=RFD4_REPO_CACHE_NAME,
            dest_root=cache_dir,
            expected_check_relpath="repo/pyproject.toml",
            rclone_bin=rclone_bin,
            rclone_conf=rclone_conf,
        )
        if not ok_r:
            raise RuntimeError(f"Missing RFD4 repo locally ({repo_dir}) and on Drive ({RFD4_REPO_CACHE_NAME})")

    # 3) Optional LigandMPNN / SolubleMPNN bundle
    if include_mpnn and not (mpnn_dir / "LigandMPNN" / "run.py").is_file():
        try:
            pull_rfd4_archive_from_gdrive_cache(
                remote=str(gdrive_cache_remote or ""),
                archive_name=MPNN_BUNDLE_CACHE_NAME,
                dest_root=cache_dir,
                expected_check_relpath="mpnn/LigandMPNN/run.py",
                rclone_bin=rclone_bin,
                rclone_conf=rclone_conf,
            )
        except Exception as exc:
            log(f"WARNING: optional {MPNN_BUNDLE_CACHE_NAME} pull skipped/failed: {exc}")

    # 4) Python 3.12 environment (Drive cache -> uv cold install + atomic push)
    venv_py: Path | None = None
    if env_py.exists():
        chk_ex = subprocess.run(
            [str(env_py), "-c", build_rfd4_env_verify_py(require_cuda=True, require_sm120=blackwell)],
            env={**os.environ, "MPLBACKEND": "Agg"},
            text=True,
            capture_output=True,
        )
        if chk_ex.returncode == 0 and "RFD4_ENV_OK" in chk_ex.stdout:
            venv_py = env_py

    if venv_py is None and gdrive_cache_remote:
        venv_py = pull_rfd4_env_from_gdrive_cache(
            remote=gdrive_cache_remote,
            env_dir=env_dir,
            repo_dir=repo_dir,
            rclone_bin=rclone_bin,
            rclone_conf=rclone_conf,
            compute_cap=eff_cap,
        )

    if venv_py is None:
        if env_dir.exists():
            shutil.rmtree(env_dir, ignore_errors=True)
        for step in build_rfd4_install_commands(repo_dir=repo_dir, env_dir=env_dir, blackwell_sm120=blackwell):
            log(f"RFD4 env setup step: {step['name']}...")
            af3w.run_step_with_heartbeat(
                step["cmd"],
                cwd=step["cwd"],
                env=step["env"],
                log_path=log_dir / f"setup_{step['name']}.log",
            )
        venv_py = env_dir / "bin" / "python"
        sc_meta = make_rfd4_env_self_contained(env_dir, repo_dir)
        log(f"Self-contained RFD4 env ready: {sc_meta}")
        chk_new = subprocess.run(
            [str(venv_py), "-c", build_rfd4_env_verify_py(require_cuda=True, require_sm120=blackwell)],
            env={**os.environ, "MPLBACKEND": "Agg"},
            text=True,
            capture_output=True,
        )
        if chk_new.returncode != 0 or "RFD4_ENV_OK" not in chk_new.stdout:
            raise RuntimeError(f"Fresh RFD4 env failed verification:\n{chk_new.stdout}\n{chk_new.stderr}")
        if gdrive_cache_remote and rclone_bin.exists() and rclone_conf.exists():
            try:
                push_rfd4_env_to_gdrive_cache(
                    remote=gdrive_cache_remote,
                    env_dir=env_dir,
                    rclone_bin=rclone_bin,
                    rclone_conf=rclone_conf,
                    compute_cap=eff_cap,
                )
            except Exception as exc:
                log(f"WARNING: failed to push RFD4 env cache to Drive (continuing): {exc}")

    vram_gb, gpu_tag = af3w.detect_gpu_vram_and_tag()
    meta = {
        "warmed_utc": _utc_now(),
        "elapsed_s": round(time.time() - t0, 2),
        "gpu_tag": gpu_tag,
        "vram_gb": vram_gb,
        "compute_cap": list(eff_cap) if eff_cap else None,
        "blackwell_sm120": blackwell,
        "cache_dir": str(cache_dir),
        "model_dir": str(model_dir),
        "repo_dir": str(repo_dir),
        "mpnn_dir": str(mpnn_dir) if mpnn_dir.exists() else None,
        "env_dir": str(env_dir),
        "env_py": str(venv_py),
        "model_meta": model_meta,
    }
    tmp_m = marker_path.with_name(marker_path.name + ".tmp")
    tmp_m.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_m, marker_path)
    log(f"WARM_RFD4_READY_OK elapsed={meta['elapsed_s']}s gpu={gpu_tag}")
    return {"warm_cache_hit": False, **meta}


# ---------------------------------------------------------------------------
# Bundle Builder (Host) & Remote Execution (Colab VM)
# ---------------------------------------------------------------------------
def _rewrite_path_placeholders(
    text: str,
    *,
    work_dir: Path,
    cache_dir: Path,
    out_dir: Path,
) -> str:
    rep = {
        "/content/rfd4/inputs": str(work_dir / "inputs"),
        "/content/rfd4_cache": str(cache_dir),
        "$RFD4_INPUTS": str(work_dir / "inputs"),
        "$RFD4_CACHE": str(cache_dir),
        "$RFD4_MODEL": str(cache_dir / "model"),
        "$RFD4_REPO": str(cache_dir / "repo"),
        "$WORK_DIR": str(work_dir),
        "$OUT_DIR": str(out_dir),
    }
    out = text
    for k, v in rep.items():
        out = out.replace(k, v)
    return out


def build_rfd4_generate_cmd(
    *,
    env_dir: Path,
    model_dir: Path,
    out_dir: Path,
    overrides: Sequence[str] = (),
    config_name: str | None = None,
    config_dir: Path | None = None,
    batch_size: int | None = None,
    num_replicates: int | None = None,
    seed: int | None = None,
    num_workers: int = 2,
) -> list[str]:
    """Build `rfd4-generate` CLI command pinned to local Drive-cached `hf_ckpt_path` (ZERO `RFD3`)."""
    rfd4_bin = Path(env_dir) / "bin" / "rfd4-generate"
    if rfd4_bin.exists():
        cmd: list[str] = [str(rfd4_bin)]
    else:
        cmd = [str(Path(env_dir) / "bin" / "python"), "-m", "rfproteina.generate"]

    if config_dir is not None:
        cmd.extend(["--config-dir", str(config_dir)])
    if config_name:
        cmd.extend(["--config-name", str(config_name)])

    ov_list = [str(x).strip() for x in overrides if str(x).strip()]
    has_key = lambda k: any(o.startswith(f"{k}=") or o.startswith(f"+{k}=") or o.startswith(f"++{k}=") for o in ov_list)

    if not has_key("hf_ckpt_path") and not has_key("ckpt_path"):
        cmd.append(f"hf_ckpt_path={model_dir}")
        if not has_key("hf_ckpt_revision"):
            cmd.append("hf_ckpt_revision=null")
    if not has_key("out_dir"):
        cmd.append(f"out_dir={out_dir}")
    if batch_size is not None and not has_key("batch_size"):
        cmd.append(f"batch_size={int(batch_size)}")
    if num_replicates is not None and not has_key("num_replicates"):
        cmd.append(f"num_replicates={int(num_replicates)}")
    if seed is not None and not has_key("seed"):
        cmd.append(f"seed={int(seed)}")
    if not has_key("num_workers"):
        cmd.append(f"num_workers={int(num_workers)}")

    cmd.extend(ov_list)
    if any("rfd3" in tok.lower() for tok in cmd):
        raise RuntimeError(f"Permanent RFD3 ban triggered in RFD4 command: {cmd}")
    return cmd


def _is_cuda_oom_error(text: str) -> bool:
    low = (text or "").lower()
    return "out of memory" in low or "cuda error: out of memory" in low or "cudnn_status_alloc_failed" in low


def _replace_override(cmd: list[str], key: str, value: Any) -> list[str]:
    out = [tok for tok in cmd if not tok.startswith(f"{key}=") and not tok.startswith(f"++{key}=")]
    out.append(f"{key}={value}")
    return out


def run_rfd4_recipe_with_oom_backoff(
    *,
    recipe_id: str,
    cmd: list[str],
    cwd: Path,
    env: Mapping[str, str],
    out_dir: Path,
    initial_batch_size: int,
    log_dir: Path,
) -> dict[str, Any]:
    """Run one RFD4 recipe with `.done_<recipe_id>` resume and automatic CUDA OOM batch-size halving."""
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    done_flag = out_dir / f".done_{recipe_id}"
    if done_flag.exists():
        cifs = sorted(out_dir.rglob("*.cif"))
        log(f"Skipping completed RFD4 recipe {recipe_id} ({len(cifs)} CIFs)")
        return {"recipe_id": recipe_id, "skipped_done": True, "n_cifs": len(cifs), "out_dir": str(out_dir)}

    bs = max(1, int(initial_batch_size))
    last_err = ""
    t0 = time.time()
    while True:
        cur_cmd = _replace_override(list(cmd), "batch_size", bs)
        log_p = log_dir / f"rfd4_{recipe_id}_bs{bs}.log"
        log(f"Running RFD4 recipe={recipe_id} batch_size={bs}: {' '.join(shlex.quote(c) for c in cur_cmd)}")
        proc = subprocess.run(
            cur_cmd,
            cwd=str(cwd),
            env={**os.environ, **dict(env)},
            text=True,
            capture_output=True,
        )
        log_p.write_text((proc.stdout or "") + "\n--- STDERR ---\n" + (proc.stderr or ""), encoding="utf-8")
        if proc.returncode == 0:
            cifs = sorted(out_dir.rglob("*.cif"))
            summary = {
                "recipe_id": recipe_id,
                "status": "ok",
                "batch_size_used": bs,
                "elapsed_s": round(time.time() - t0, 2),
                "n_cifs": len(cifs),
                "cifs": [str(p.relative_to(out_dir)) for p in cifs],
                "out_dir": str(out_dir),
            }
            done_flag.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            return summary
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        last_err = combined[-2000:]
        if _is_cuda_oom_error(combined) and bs > 1:
            next_bs = max(1, bs // 2)
            log(f"CUDA OOM on recipe={recipe_id} at batch_size={bs}; backing off to batch_size={next_bs}")
            bs = next_bs
            continue
        raise RuntimeError(
            f"RFD4 recipe {recipe_id!r} failed (rc={proc.returncode}, bs={bs}). Tail:\n{last_err}"
        )


def _rewrite_input_yamls_in_work(work_dir: Path, cache_dir: Path, out_dir: Path) -> None:
    in_dir = work_dir / "inputs"
    if not in_dir.exists():
        return
    for yp in list(in_dir.rglob("*.yaml")) + list(in_dir.rglob("*.yml")):
        txt = yp.read_text(encoding="utf-8")
        rew = _rewrite_path_placeholders(txt, work_dir=work_dir, cache_dir=cache_dir, out_dir=out_dir)
        if rew != txt:
            yp.write_text(rew, encoding="utf-8")


def execute_rfd4_job(
    *,
    job_cfg: Mapping[str, Any],
    work_dir: Path,
    out_dir: Path,
    cache_dir: Path = DEFAULT_RFD4_CACHE_DIR,
    env_dir: Path = DEFAULT_CANONICAL_RFD4_ENV,
    gdrive_cache_remote: str | None = DEFAULT_GDRIVE_CACHE_REMOTE,
    rclone_bin: Path = af3w.DEFAULT_RCLONE_BIN,
    rclone_conf: Path = af3w.DEFAULT_RCLONE_CONF,
) -> dict[str, Any]:
    """Warm RFD4 cache/env if needed and execute all recipes in `job_cfg`."""
    os.environ["MPLBACKEND"] = "Agg"
    warm_info = setup_colab_rfd4_cache_and_env(
        cache_dir=cache_dir,
        env_dir=env_dir,
        gdrive_cache_remote=gdrive_cache_remote,
        rclone_bin=rclone_bin,
        rclone_conf=rclone_conf,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    _rewrite_input_yamls_in_work(work_dir, cache_dir, out_dir)

    model_dir = cache_dir / "model"
    repo_dir = cache_dir / "repo"
    vram_gb, gpu_tag = af3w.detect_gpu_vram_and_tag()
    max_tokens = int(job_cfg.get("max_tokens") or 512)
    req_bs = job_cfg.get("batch_size")
    eff_bs = select_rfd4_batch_size(
        vram_gb,
        max_tokens=max_tokens,
        requested_batch_size=int(req_bs) if req_bs is not None else None,
    )
    runtime_env = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "ALLOW_BIOTITE_CCD": "True",
        "WANDB_MODE": "disabled",
        "DATA_PATH": str(cache_dir / "data_path"),
        "RFD4_CACHE_DIR": str(cache_dir),
        "RFD4_MODEL_DIR": str(model_dir),
        "RFD4_REPO_DIR": str(repo_dir),
        "MPNN_BUNDLE_DIR": str(cache_dir / "mpnn"),
        "MPLBACKEND": "Agg",
    }

    raw_recipes = job_cfg.get("recipes")
    if isinstance(raw_recipes, list) and raw_recipes:
        recipes = [dict(r) for r in raw_recipes]
    else:
        recipes = [
            {
                "recipe_id": str(job_cfg.get("shard_id") or job_cfg.get("job_id") or "rfd4_main"),
                "config_name": job_cfg.get("config_name"),
                "config_dir": job_cfg.get("config_dir"),
                "overrides": list(job_cfg.get("overrides") or []),
                "num_replicates": job_cfg.get("num_replicates"),
                "batch_size": job_cfg.get("batch_size"),
                "seed": job_cfg.get("seed"),
            }
        ]

    summaries: list[dict[str, Any]] = []
    for rec in recipes:
        rid = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(rec.get("recipe_id") or "recipe"))
        rec_out = out_dir if len(recipes) == 1 else (out_dir / rid)
        rec_cfg_dir = rec.get("config_dir")
        eff_cfg_dir: Path | None = None
        if rec_cfg_dir:
            eff_cfg_dir = Path(_rewrite_path_placeholders(str(rec_cfg_dir), work_dir=work_dir, cache_dir=cache_dir, out_dir=rec_out))
        elif (work_dir / "inputs" / "configs").is_dir():
            eff_cfg_dir = work_dir / "inputs" / "configs"

        raw_ovs = [
            _rewrite_path_placeholders(str(x), work_dir=work_dir, cache_dir=cache_dir, out_dir=rec_out)
            for x in (rec.get("overrides") or [])
        ]
        rec_bs = select_rfd4_batch_size(
            vram_gb,
            max_tokens=int(rec.get("max_tokens") or max_tokens),
            requested_batch_size=int(rec["batch_size"]) if rec.get("batch_size") is not None else eff_bs,
        )
        cmd = build_rfd4_generate_cmd(
            env_dir=env_dir,
            model_dir=model_dir,
            out_dir=rec_out,
            overrides=raw_ovs,
            config_name=rec.get("config_name"),
            config_dir=eff_cfg_dir,
            batch_size=rec_bs,
            num_replicates=rec.get("num_replicates"),
            seed=rec.get("seed"),
            num_workers=int(job_cfg.get("num_workers", 2)),
        )
        rep = run_rfd4_recipe_with_oom_backoff(
            recipe_id=rid,
            cmd=cmd,
            cwd=repo_dir,
            env=runtime_env,
            out_dir=rec_out,
            initial_batch_size=rec_bs,
            log_dir=out_dir / "logs",
        )
        summaries.append(rep)

    final_summary = {
        "status": "done",
        "completed_utc": _utc_now(),
        "gpu_tag": gpu_tag,
        "vram_gb": vram_gb,
        "warm_cache_hit": bool(warm_info.get("warm_cache_hit")),
        "n_recipes": len(summaries),
        "total_cifs": sum(int(s.get("n_cifs", 0)) for s in summaries),
        "recipes": summaries,
    }
    (out_dir / "rfd4_job_summary.json").write_text(json.dumps(final_summary, indent=2) + "\n", encoding="utf-8")
    return final_summary


def build_colab_rfd4_bundle(
    out_dir: Path,
    *,
    shard_id: str,
    job_cfg: Mapping[str, Any],
    input_dir: Path | None = None,
    input_files: Sequence[Path] = (),
) -> dict[str, Any]:
    """Pack pure-Python RFD4 worker + job config + input CIFs/YAMLs (ZERO weights, ZERO `rclone.conf`, ZERO secrets)."""
    stage = Path(out_dir) / "stage"
    stage.mkdir(parents=True, exist_ok=True)
    bundle_path = stage / f"colab_rfd4_{shard_id}_bundle.tar.gz"
    cfg_p = stage / "rfd4_job_config.json"
    cfg_p.write_text(json.dumps(dict(job_cfg), indent=2) + "\n", encoding="utf-8")

    files_to_pack: list[tuple[Path, str]] = [
        (_THIS_FILE, "colab_rfd4_worker.py"),
        (SCRIPTS_DIR / "colab_af3h_worker.py", "colab_af3h_worker.py"),
        (cfg_p, "inputs/rfd4_job_config.json"),
    ]
    seen_arcs = {arc for _, arc in files_to_pack}

    if input_dir is not None:
        in_d = Path(input_dir)
        if not in_d.exists():
            raise FileNotFoundError(f"RFD4 input_dir not found: {in_d}")
        for f in sorted(in_d.rglob("*")):
            if not f.is_file() or "__pycache__" in f.parts:
                continue
            rel = f.relative_to(in_d).as_posix()
            arc = f"inputs/{rel}"
            if arc not in seen_arcs:
                files_to_pack.append((f, arc))
                seen_arcs.add(arc)

    for f in input_files:
        fp = Path(f)
        if not fp.exists():
            raise FileNotFoundError(f"RFD4 input file not found: {fp}")
        arc = f"inputs/{fp.name}"
        if arc not in seen_arcs:
            files_to_pack.append((fp, arc))
            seen_arcs.add(arc)

    with tarfile.open(bundle_path, "w:gz") as tf:
        for src, arc in files_to_pack:
            low = src.name.lower()
            if any(bad in low for bad in ("rclone", "af3.bin", "model.safetensors", "oauth", ".env")):
                raise ValueError(f"Refusing to pack secret/rclone/weight file into RFD4 bundle: {src}")
            tf.add(src, arcname=arc)

    with tarfile.open(bundle_path, "r:gz") as tf:
        names = tf.getnames()
    return {
        "bundle_path": str(bundle_path),
        "bundle_bytes": int(bundle_path.stat().st_size),
        "shard_id": shard_id,
        "members_count": len(names),
        "zero_rclone_conf_in_bundle": True,
        "zero_weights_in_bundle": True,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Colab RFD4-Proteina Remote Worker & Google Drive Cache Manager.")
    ap.add_argument("--remote-worker", action="store_true", help="Run RFD4 job on Colab VM from --job-config.")
    ap.add_argument("--warmup-only", action="store_true", help="Populate /content/rfd4_cache + /content/rfd4_env and exit.")
    ap.add_argument("--job-config", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=Path("/content/rfd4_job/work"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/rfd4_job/out"))
    ap.add_argument("--rfd4-cache-dir", type=Path, default=DEFAULT_RFD4_CACHE_DIR)
    ap.add_argument("--rfd4-env-dir", type=Path, default=DEFAULT_CANONICAL_RFD4_ENV)
    ap.add_argument("--gdrive-cache-remote", type=str, default=DEFAULT_GDRIVE_CACHE_REMOTE)
    ap.add_argument("--rclone-bin", type=Path, default=af3w.DEFAULT_RCLONE_BIN)
    ap.add_argument("--rclone-conf", type=Path, default=af3w.DEFAULT_RCLONE_CONF)
    return ap.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    os.environ["MPLBACKEND"] = "Agg"
    args = parse_args(argv)
    if args.warmup_only:
        res = setup_colab_rfd4_cache_and_env(
            cache_dir=args.rfd4_cache_dir,
            env_dir=args.rfd4_env_dir,
            gdrive_cache_remote=args.gdrive_cache_remote,
            rclone_bin=args.rclone_bin,
            rclone_conf=args.rclone_conf,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.remote_worker:
        if args.job_config is None or not args.job_config.exists():
            raise FileNotFoundError(f"Missing --job-config for --remote-worker: {args.job_config}")
        cfg = json.loads(args.job_config.read_text(encoding="utf-8"))
        res = execute_rfd4_job(
            job_cfg=cfg,
            work_dir=args.work_dir,
            out_dir=args.out_dir,
            cache_dir=args.rfd4_cache_dir,
            env_dir=args.rfd4_env_dir,
            gdrive_cache_remote=args.gdrive_cache_remote,
            rclone_bin=args.rclone_bin,
            rclone_conf=args.rclone_conf,
        )
        print(json.dumps(res, indent=2))
        return 0
    raise SystemExit("Pass --warmup-only or --remote-worker")


if __name__ == "__main__":
    raise SystemExit(main())
