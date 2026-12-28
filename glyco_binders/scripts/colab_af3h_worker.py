#!/usr/bin/env python3
"""Remote Colab GPU Worker for Official Database-Free AlphaFold 3 (`AF3` / `AF3H`).

Follows Carbon's verified Colab `alphafold3 3.0.1` install recipe:
  - Python 3.11 venv via `uv` (`/content/af3_venv`)
  - `alphafold3` v3.0.1 + `dev-requirements.txt`
  - Pinned CUDA 12 JAX stack:
      `jax[cuda12]==0.4.34`, `jaxlib==0.4.34`, `jax-cuda12-pjrt==0.4.34`,
      `jax-cuda12-plugin==0.4.34`, `jax-triton==0.2.0`
  - `CMAKE_TLS_VERIFY=0` `pip install --no-deps .`
  - Mandatory `build_data` (generates `chemical_component_sets.pickle`)
  - GPU-aware XLA/JAX env:
      * `XLA_FLAGS` includes `--xla_gpu_enable_triton_gemm=false` on all GPUs, plus
        `--xla_disable_hlo_passes=custom-kernel-fusion-rewriter` on CC 7.x (`T4`/`V100`) only
      * `JAX_COMPILATION_CACHE_DIR="/tmp/jax_cache_${GPU_TAG}"`
      * `L4` (`vram_gb < 28`): `TF_FORCE_UNIFIED_MEMORY=true`, `XLA_PYTHON_CLIENT_MEM_FRACTION=3.2`
      * `A100/H100` (`vram_gb >= 28`): `TF_FORCE_UNIFIED_MEMORY=false`, `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`
  - Tight `--buckets=256,384,512,640,768,1024`
  - Supports `--mode af3h` (plateau-driven `af3_hall`) and `--mode validate` (batched `--run_data_pipeline=false`).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

AF3_VERSION_TAG: str = "v3.0.1"
AF3_REPO_URL: str = "https://github.com/google-deepmind/alphafold3.git"
WWPDB_CCD_URL: str = "https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz"
AF3_MODEL_SHA256: str = "012c8540103e7879f214034840c45a2a2be98dad56d166c6de88c8a999a7ba4e"
DEFAULT_GDRIVE_CACHE_REMOTE: str = "gdrive:af3_colab_cache"
DEFAULT_RCLONE_BIN: Path = Path("/usr/local/bin/rclone")
DEFAULT_RCLONE_CONF: Path = Path("/tmp/.rclone_ephemeral.conf")
DEFAULT_CANONICAL_AF3_ENV: Path = Path("/content/af3_env")
DEFAULT_GDRIVE_JAX_CACHE_DIR: Path = Path("/content/jax_cache")
AF3_BIN_CACHE_NAME: str = "af3.bin.zst"
AF3_ENV_CACHE_NAME: str = "af3_env_py311.tar.zst"
DEFAULT_AF3_BUCKETS: tuple[int, ...] = (256, 384, 512, 640, 768, 1024)
EXTENDED_AF3_BUCKETS: tuple[int, ...] = (256, 384, 512, 640, 768, 1024, 1280, 1536)
_GLYCAN_CCD_TOKEN_COUNTS: dict[str, int] = {
    "NAG": 14,
    "GAL": 11,
    "MAN": 11,
    "BMA": 11,
    "FUC": 10,
}
PINNED_JAX_PACKAGES: tuple[str, ...] = (
    "jax[cuda12]==0.4.34",
    "jaxlib==0.4.34",
    "jax-cuda12-pjrt==0.4.34",
    "jax-cuda12-plugin==0.4.34",
    "jax-triton==0.2.0",
)
EXTRA_HALL_PACKAGES: tuple[str, ...] = ("pyyaml", "scipy")


XLA_DISABLE_TRITON_GEMM_FLAG: str = "--xla_gpu_enable_triton_gemm=false"
XLA_CC7X_DISABLE_CUSTOM_FUSION_FLAG: str = "--xla_disable_hlo_passes=custom-kernel-fusion-rewriter"
_KNOWN_CC8PLUS_GPU_KEYS: frozenset[str] = frozenset({"H100", "A100", "L40S", "L40", "L4", "A10G", "A10"})


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] [colab-af3h] {msg}", flush=True)


def detect_gpu_vram_and_tag() -> tuple[float, str]:
    """Query GPU VRAM (GiB) and sanitized GPU tag (e.g., A100_40GB, L4_24GB) via nvidia-smi."""
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True, capture_output=True, timeout=10.0,
        )
        if p.returncode == 0 and p.stdout.strip():
            parts = [x.strip() for x in p.stdout.strip().splitlines()[0].split(",")]
            name = parts[0] if parts else "GPU"
            mib = float(parts[1]) if len(parts) > 1 else 0.0
            vram_gb = mib / 1024.0
            clean = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") or "GPU"
            return round(vram_gb, 2), f"{clean}_{int(round(vram_gb))}GB"
    except Exception:
        pass
    return 0.0, "UNKNOWN_GPU"


def detect_gpu_compute_cap() -> str | None:
    """Query GPU compute capability (e.g. '7.5', '8.9', '8.0', '9.0') via nvidia-smi."""
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True, capture_output=True, timeout=10.0,
        )
        if p.returncode == 0 and p.stdout.strip():
            first = p.stdout.strip().splitlines()[0].split(",")[0].strip()
            if re.fullmatch(r"\d+(?:\.\d+)?", first):
                return first
    except Exception:
        pass
    return None


def normalize_jax_cache_gpu_key(gpu_tag: str) -> str:
    """Map verbose nvidia-smi tag (e.g. NVIDIA_A100_SXM4_40GB_40GB) to clean GPU-family key (A100, L4, H100, T4)."""
    up = str(gpu_tag or "").upper()
    for fam in ("H100", "A100", "L40S", "L40", "L4", "A10G", "A10", "V100", "T4"):
        if re.search(rf"(?<![A-Z0-9]){fam}(?![A-Z0-9])", up) or f"_{fam}_" in f"_{up}_":
            return fam
    safe = re.sub(r"[^A-Za-z0-9_]+", "_", str(gpu_tag or "GPU")).strip("_") or "GPU"
    return safe


def is_cc7x_gpu(gpu_tag: str = "", *, compute_cap: str | None = None) -> bool:
    """Return True iff device is compute capability 7.x (by compute_cap '7.*' or T4/V100 family)."""
    cap = str(compute_cap or "").strip()
    if cap:
        m = re.match(r"^(\d+)(?:\.\d+)?$", cap)
        if m:
            return int(m.group(1)) == 7
    key = normalize_jax_cache_gpu_key(gpu_tag)
    if key in {"T4", "V100"}:
        return True
    if key in _KNOWN_CC8PLUS_GPU_KEYS:
        return False
    detected_cap = detect_gpu_compute_cap() if compute_cap is None else None
    if detected_cap:
        m = re.match(r"^(\d+)(?:\.\d+)?$", detected_cap)
        if m:
            return int(m.group(1)) == 7
    return False


def build_af3_xla_flags(
    gpu_tag: str = "",
    *,
    compute_cap: str | None = None,
    existing_xla_flags: str | None = None,
) -> str:
    """Build XLA_FLAGS preserving existing flags and adding CC 7.x custom-kernel-fusion guard."""
    raw = os.environ.get("XLA_FLAGS", "") if existing_xla_flags is None else str(existing_xla_flags)
    cc7x = is_cc7x_gpu(gpu_tag, compute_cap=compute_cap)
    tokens: list[str] = []
    for tok in raw.strip().split():
        if not tok:
            continue
        if not cc7x and tok == XLA_CC7X_DISABLE_CUSTOM_FUSION_FLAG:
            continue
        if tok not in tokens:
            tokens.append(tok)
    if XLA_DISABLE_TRITON_GEMM_FLAG not in tokens:
        tokens.append(XLA_DISABLE_TRITON_GEMM_FLAG)
    if cc7x and XLA_CC7X_DISABLE_CUSTOM_FUSION_FLAG not in tokens:
        tokens.append(XLA_CC7X_DISABLE_CUSTOM_FUSION_FLAG)
    return " ".join(tokens)


def build_af3_gpu_env(
    vram_gb: float,
    gpu_tag: str,
    *,
    jax_cache_dir: str | Path | None = None,
    compute_cap: str | None = None,
    existing_xla_flags: str | None = None,
) -> dict[str, str]:
    """Build GPU-aware XLA/JAX environment dict for official AlphaFold 3 on Colab T4/L4 vs A100/H100."""
    safe_tag = re.sub(r"[^A-Za-z0-9_]+", "_", str(gpu_tag or "GPU")).strip("_") or "GPU"
    is_l4_class = float(vram_gb) < 28.0
    cache_dir_str = str(jax_cache_dir) if jax_cache_dir is not None else f"/tmp/jax_cache_{safe_tag}"
    return {
        "XLA_FLAGS": build_af3_xla_flags(
            gpu_tag,
            compute_cap=compute_cap,
            existing_xla_flags=existing_xla_flags,
        ),
        "JAX_COMPILATION_CACHE_DIR": cache_dir_str,
        "TF_FORCE_UNIFIED_MEMORY": "true" if is_l4_class else "false",
        "XLA_PYTHON_CLIENT_MEM_FRACTION": "3.2" if is_l4_class else "0.95",
        "MPLBACKEND": "Agg",
    }


def build_af3_install_commands(
    *,
    af3_dir: Path = Path("/content/alphafold3"),
    venv_dir: Path = Path("/content/af3_venv"),
) -> list[dict[str, Any]]:
    """Return ordered deterministic install steps for official AlphaFold 3 v3.0.1 on Colab Python 3.11 venv."""
    venv_py = venv_dir / "bin" / "python"
    build_data_bin = venv_dir / "bin" / "build_data"
    return [
        {"name": "install_uv", "cmd": ["python3", "-m", "pip", "install", "-q", "uv"], "cwd": None, "env": {}},
        {"name": "create_py311_venv", "cmd": ["uv", "venv", "--python", "3.11", "--seed", "--python-preference", "only-managed", str(venv_dir)], "cwd": None, "env": {}},
        {"name": "clone_af3", "cmd": ["git", "clone", "--depth", "1", "--branch", AF3_VERSION_TAG, AF3_REPO_URL, str(af3_dir)], "cwd": None, "env": {}},
        {"name": "install_dev_reqs", "cmd": ["uv", "pip", "install", "--python", str(venv_py), "-r", str(af3_dir / "dev-requirements.txt")], "cwd": str(af3_dir), "env": {}},
        {"name": "install_pinned_jax", "cmd": ["uv", "pip", "install", "--python", str(venv_py), *PINNED_JAX_PACKAGES, *EXTRA_HALL_PACKAGES], "cwd": str(af3_dir), "env": {}},
        {"name": "install_af3_nodeps", "cmd": [str(venv_py), "-m", "pip", "install", "--no-deps", "."], "cwd": str(af3_dir), "env": {"CMAKE_TLS_VERIFY": "0"}},
        {"name": "run_build_data", "cmd": [str(build_data_bin)], "cwd": str(af3_dir), "env": {}},
    ]


def build_ccd_verify_py() -> str:
    """Return Python check verifying `alphafold3.constants.chemical_components.Ccd()` loads and contains `'NAG'`."""
    return (
        "from alphafold3.constants import chemical_components\n"
        "ccd = chemical_components.Ccd()\n"
        "assert ccd is not None and 'NAG' in ccd, 'AF3 CCD missing NAG entry'\n"
        "print('AF3_CCD_NAG_OK', len(ccd))\n"
    )


def ensure_ccd_verified(
    venv_py: Path,
    af3_dir: Path,
    *,
    cache_dir: Path = Path("/content/af3h/ccd_cache"),
    log_dir: Path = Path("/content/af3h/logs"),
) -> None:
    """Verify AF3 CCD loads `'NAG'`; if missing, download wwPDB `components.cif.gz`, symlink to libcifpp, re-run `build_data`."""
    verify_py = build_ccd_verify_py()
    chk = subprocess.run([str(venv_py), "-c", verify_py], text=True, capture_output=True)
    if chk.returncode == 0 and "AF3_CCD_NAG_OK" in chk.stdout:
        log(f"CCD verified: {chk.stdout.strip()}")
        return

    log("AF3 CCD missing NAG after build_data; falling back to wwPDB components.cif.gz...")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_cif = cache_dir / "components.cif"
    if not cached_cif.is_file() or cached_cif.stat().st_size == 0:
        gz_tmp = cache_dir / f"components.cif.gz.tmp.{os.getpid()}"
        cif_tmp = cache_dir / f"components.cif.tmp.{os.getpid()}"
        urllib.request.urlretrieve(WWPDB_CCD_URL, gz_tmp)
        with gzip.open(gz_tmp, "rb") as src_fh, cif_tmp.open("wb") as dst_fh:
            shutil.copyfileobj(src_fh, dst_fh)
        gz_tmp.unlink(missing_ok=True)
        os.replace(cif_tmp, cached_cif)

    site_p = subprocess.run(
        [str(venv_py), "-c", "import site; print(site.getsitepackages()[0])"],
        text=True, capture_output=True, check=True,
    ).stdout.strip()
    target_cif = Path(site_p) / "share" / "libcifpp" / "components.cif"
    target_cif.parent.mkdir(parents=True, exist_ok=True)
    if target_cif.is_symlink() or target_cif.exists():
        target_cif.unlink()
    target_cif.symlink_to(cached_cif)

    build_data_bin = venv_py.parent / "build_data"
    run_step_with_heartbeat([str(build_data_bin)], cwd=str(af3_dir), log_path=log_dir / "setup_build_data_fallback.log")
    chk2 = subprocess.run([str(venv_py), "-c", verify_py], text=True, capture_output=True)
    if chk2.returncode != 0 or "AF3_CCD_NAG_OK" not in chk2.stdout:
        raise RuntimeError(f"AF3 CCD verification failed even after wwPDB components.cif fallback: {chk2.stderr}")
    log(f"CCD fallback verified: {chk2.stdout.strip()}")


def estimate_af3_json_tokens(json_path: Path | dict[str, Any]) -> int:
    """Estimate total AF3 tokens (`sum(prot_aa) + sum(ligand_heavy_atoms)`) for bucket planning."""
    payload = json.loads(Path(json_path).read_text(encoding="utf-8")) if not isinstance(json_path, dict) else json_path
    total = 0
    for ent in payload.get("sequences") or []:
        if "protein" in ent:
            p = ent["protein"]
            ids = p.get("id")
            n_copies = len(ids) if isinstance(ids, list) else 1
            total += len(str(p.get("sequence") or "")) * max(1, n_copies)
        elif "ligand" in ent:
            lig = ent["ligand"]
            ids = lig.get("id")
            n_copies = len(ids) if isinstance(ids, list) else 1
            for ccd in lig.get("ccdCodes") or ["LIG"]:
                total += _GLYCAN_CCD_TOKEN_COUNTS.get(str(ccd).strip().upper(), 15) * max(1, n_copies)
        elif "rna" in ent:
            r = ent["rna"]
            ids = r.get("id")
            n_copies = len(ids) if isinstance(ids, list) else 1
            total += len(str(r.get("sequence") or "")) * max(1, n_copies)
        elif "dna" in ent:
            d = ent["dna"]
            ids = d.get("id")
            n_copies = len(ids) if isinstance(ids, list) else 1
            total += len(str(d.get("sequence") or "")) * max(1, n_copies)
    return int(total)


def resolve_af3_buckets_for_inputs(
    input_dir: Path | None,
    *,
    requested_buckets: str | tuple[int, ...] | list[int] | None = None,
) -> tuple[tuple[int, ...], int]:
    """Resolve AF3 `--buckets` automatically extending to `(..., 1280, 1536)` if any JSON exceeds 1024 tokens."""
    max_tok = 0
    if input_dir is not None and Path(input_dir).exists():
        for jp in sorted(Path(input_dir).glob("*.json")):
            try:
                max_tok = max(max_tok, estimate_af3_json_tokens(jp))
            except Exception:
                pass
    if requested_buckets is not None and str(requested_buckets).strip():
        if isinstance(requested_buckets, str):
            parsed = tuple(sorted({int(x.strip()) for x in requested_buckets.split(",") if x.strip()}))
        else:
            parsed = tuple(sorted({int(x) for x in requested_buckets}))
        if parsed:
            if max_tok > max(parsed):
                ext = list(parsed)
                for b in EXTENDED_AF3_BUCKETS:
                    if b > max(ext) and (b >= max_tok or b <= 1536):
                        ext.append(b)
                        if b >= max_tok:
                            break
                if max_tok > max(ext):
                    ext.append(int(((max_tok + 127) // 128) * 128))
                return tuple(sorted(set(ext))), max_tok
            return parsed, max_tok
    if max_tok > max(DEFAULT_AF3_BUCKETS):
        ext = list(DEFAULT_AF3_BUCKETS)
        for b in (1280, 1536, 1792, 2048):
            ext.append(b)
            if b >= max_tok:
                break
        return tuple(ext), max_tok
    return DEFAULT_AF3_BUCKETS, max_tok


def build_af3_validate_cmd(
    *,
    venv_py: Path | str,
    af3_dir: Path | str,
    model_dir: Path | str,
    input_dir: Path | str,
    output_dir: Path | str,
    buckets: tuple[int, ...] | list[int] = DEFAULT_AF3_BUCKETS,
    flash_attention_implementation: str | None = None,
) -> list[str]:
    """Build database-free batched `run_alphafold.py --run_data_pipeline=false` command."""
    b_str = ",".join(str(int(b)) for b in buckets)
    cmd = [
        str(venv_py),
        str(Path(af3_dir) / "run_alphafold.py"),
        "--run_data_pipeline=false",
        f"--model_dir={model_dir}",
        f"--input_dir={input_dir}",
        f"--output_dir={output_dir}",
        f"--buckets={b_str}",
    ]
    if flash_attention_implementation:
        cmd.append(f"--flash_attention_implementation={flash_attention_implementation}")
    return cmd


def run_step_with_heartbeat(
    cmd: list[str],
    *,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    log_path: Path | None = None,
    heartbeat_s: float = 30.0,
) -> None:
    merged = os.environ.copy()
    if env:
        merged.update(env)
    tag = log_path.name if log_path is not None else Path(cmd[0]).name
    t0 = time.time()
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as lf:
            p = subprocess.Popen(cmd, cwd=cwd, env=merged, stdout=lf, stderr=subprocess.STDOUT)
            while True:
                try:
                    rc = p.wait(timeout=heartbeat_s)
                    break
                except subprocess.TimeoutExpired:
                    log(f"[heartbeat] {tag} elapsed={int(time.time() - t0)}s")
        txt = log_path.read_text(encoding="utf-8", errors="replace")
        if rc != 0:
            raise RuntimeError(f"Step failed (rc={rc}): {cmd}\n{txt[-2500:]}")
        return
    p = subprocess.run(cmd, cwd=cwd, env=merged, text=True, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"Step failed (rc={p.returncode}): {cmd}\n{(p.stdout + p.stderr)[-2500:]}")


def sha256_file(path: Path) -> str:
    """Stream-compute hex SHA256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


def ensure_zstd_available() -> None:
    """Ensure `zstd` binary is available on Colab VM (installing via apt-get only if missing)."""
    if shutil.which("zstd"):
        return
    log("Installing zstd via apt-get...")
    run_step_with_heartbeat(["sh", "-c", "apt-get update -qq && apt-get install -y -qq zstd"])


def rclone_remote_file_exists(
    remote: str,
    filename: str,
    *,
    rclone_bin: Path = DEFAULT_RCLONE_BIN,
    rclone_conf: Path = DEFAULT_RCLONE_CONF,
) -> bool:
    """Return True iff `<remote>/<filename>` exists on Google Drive via ephemeral rclone config (never logs conf)."""
    if not remote or not rclone_bin.exists() or not rclone_conf.exists():
        return False
    target = f"{remote.rstrip('/')}/{filename}"
    p = subprocess.run(
        [str(rclone_bin), "--config", str(rclone_conf), "lsf", target],
        text=True, capture_output=True, timeout=60.0,
    )
    if p.returncode != 0:
        return False
    lines = [ln.strip().rstrip("/") for ln in (p.stdout or "").splitlines() if ln.strip()]
    return any(ln == filename or ln.endswith(f"/{filename}") for ln in lines)


def pull_af3_bin_from_gdrive_cache(
    *,
    remote: str,
    model_dir: Path,
    expected_sha256: str = AF3_MODEL_SHA256,
    rclone_bin: Path = DEFAULT_RCLONE_BIN,
    rclone_conf: Path = DEFAULT_RCLONE_CONF,
) -> bool:
    """Stream `<remote>/af3.bin.zst` -> `zstd -d` -> `<model_dir>/af3.bin` and verify SHA256; return True if ready."""
    dest = model_dir / "af3.bin"
    if dest.exists() and dest.stat().st_size > 0:
        if not expected_sha256 or sha256_file(dest) == expected_sha256:
            log(f"Reusing verified local {dest}")
            return True
    if not rclone_remote_file_exists(remote, AF3_BIN_CACHE_NAME, rclone_bin=rclone_bin, rclone_conf=rclone_conf):
        return False
    ensure_zstd_available()
    model_dir.mkdir(parents=True, exist_ok=True)
    tmp_dest = model_dir / f"af3.bin.tmp.{os.getpid()}"
    remote_obj = f"{remote.rstrip('/')}/{AF3_BIN_CACHE_NAME}"
    shell_cmd = (
        f"set -o pipefail; "
        f"{shlex.quote(str(rclone_bin))} --config {shlex.quote(str(rclone_conf))} cat {shlex.quote(remote_obj)} "
        f"| zstd -d -f -o {shlex.quote(str(tmp_dest))}"
    )
    t0 = time.time()
    log(f"Pulling {AF3_BIN_CACHE_NAME} from Google Drive cache -> {dest}...")
    try:
        run_step_with_heartbeat(["bash", "-lc", shell_cmd])
        actual_sha = sha256_file(tmp_dest)
        if expected_sha256 and actual_sha != expected_sha256:
            tmp_dest.unlink(missing_ok=True)
            raise RuntimeError(f"Drive af3.bin SHA256 mismatch: expected={expected_sha256} actual={actual_sha}")
        os.replace(tmp_dest, dest)
        log(f"AF3_BIN_GDRIVE_OK sha256={actual_sha[:12]}... elapsed={time.time() - t0:.1f}s")
        return True
    except Exception:
        tmp_dest.unlink(missing_ok=True)
        raise


def _dereference_external_symlinks(env_dir: Path) -> int:
    """Replace any symlink (including nested ones inside copied dirs) resolving outside `env_dir` with a local copy."""
    env_root = env_dir.resolve()
    total_fixed = 0
    for _pass in range(8):
        pass_fixed = 0
        for root, dirs, files in os.walk(env_root, followlinks=False):
            root_p = Path(root)
            for name in list(dirs) + list(files):
                p = root_p / name
                if not p.is_symlink():
                    continue
                try:
                    target = p.resolve(strict=True)
                except FileNotFoundError:
                    continue
                try:
                    target.relative_to(env_root)
                    continue  # Already strictly inside env_dir!
                except ValueError:
                    pass
                if target.is_dir():
                    p.unlink()
                    shutil.copytree(target, p, symlinks=False)
                else:
                    p.unlink()
                    shutil.copy2(target, p)
                pass_fixed += 1
        total_fixed += pass_fixed
        if pass_fixed == 0:
            break
    return total_fixed


def verify_no_external_symlinks(env_dir: Path) -> list[str]:
    """Return list of symlinks inside `env_dir` that resolve outside `env_dir` (empty == 100% self-contained)."""
    env_root = env_dir.resolve()
    external: list[str] = []
    for root, dirs, files in os.walk(env_root, followlinks=False):
        root_p = Path(root)
        for name in list(dirs) + list(files):
            p = root_p / name
            if not p.is_symlink():
                continue
            raw_link = os.readlink(p)
            resolved = (p.parent / raw_link).resolve(strict=False)
            try:
                resolved.relative_to(env_root)
            except ValueError:
                external.append(f"{p} -> {raw_link} (resolves to {resolved})")
    return external


def make_af3_env_self_contained(env_dir: Path, af3_dir: Path) -> dict[str, Any]:
    """Embed uv's standalone CPython 3.11 runtime & AF3 runner inside `env_dir` so ZERO symlinks point outside `env_dir`."""
    env_root = env_dir.resolve()
    venv_py = env_root / "bin" / "python"
    if not venv_py.exists():
        raise FileNotFoundError(f"Missing venv python at {venv_py}")

    base_prefix_str = subprocess.run(
        [str(venv_py), "-c", "import sys; print(sys.base_prefix)"],
        text=True, capture_output=True, check=True,
    ).stdout.strip()
    base_prefix = Path(base_prefix_str).resolve()
    if base_prefix in (Path("/"), Path("/usr"), Path("/usr/local")):
        raise RuntimeError(
            f"Refusing to copy system prefix {base_prefix} into {env_root}; "
            "ensure uv venv uses --python-preference only-managed!"
        )
    runtime_dir = env_root / "_py311_runtime"
    copied_runtime = False
    if base_prefix != env_root and not str(base_prefix).startswith(str(env_root) + os.sep):
        log(f"Embedding standalone CPython runtime {base_prefix} -> {runtime_dir}...")
        if runtime_dir.exists():
            shutil.rmtree(runtime_dir)
        shutil.copytree(base_prefix, runtime_dir, symlinks=True)
        copied_runtime = True
        # Repoint bin/python* symlinks strictly inside env_dir using relative paths
        rt_bin = runtime_dir / "bin"
        py_exec = next(
            (cand.name for cand in (rt_bin / "python3.11", rt_bin / "python3", rt_bin / "python") if cand.exists()),
            "python3",
        )
        for py_name in ("python", "python3", "python3.11"):
            lp = env_root / "bin" / py_name
            if lp.is_symlink() or lp.exists():
                lp.unlink()
            lp.symlink_to(f"../_py311_runtime/bin/{py_exec}")
        # Rewrite pyvenv.cfg home to embedded runtime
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

    # Embed run_alphafold.py inside env_dir so cached unpack needs zero `git clone` for --mode validate
    af3_runner = af3_dir / "run_alphafold.py"
    if af3_runner.exists():
        dst_runner = env_root / "run_alphafold.py"
        shutil.copy2(af3_runner, dst_runner)

    # Dereference any remaining external symlinks (e.g. libcifpp components.cif -> /content/af3h/ccd_cache)
    n_deref = _dereference_external_symlinks(env_root)
    ext = verify_no_external_symlinks(env_root)
    if ext:
        raise RuntimeError(f"{env_root} still has {len(ext)} external symlinks: {ext[:5]}")
    return {"copied_runtime": copied_runtime, "dereferenced_symlinks": n_deref, "external_symlinks": 0}


def pull_af3_env_from_gdrive_cache(
    *,
    remote: str,
    env_dir: Path = DEFAULT_CANONICAL_AF3_ENV,
    af3_dir: Path = Path("/content/alphafold3"),
    rclone_bin: Path = DEFAULT_RCLONE_BIN,
    rclone_conf: Path = DEFAULT_RCLONE_CONF,
    extract_root: Path = Path("/"),
) -> Path | None:
    """Stream-unpack `<remote>/af3_env_py311.tar.zst` -> `/content/af3_env` and verify `AF3_CCD_NAG_OK`."""
    if not rclone_remote_file_exists(remote, AF3_ENV_CACHE_NAME, rclone_bin=rclone_bin, rclone_conf=rclone_conf):
        return None
    ensure_zstd_available()
    remote_obj = f"{remote.rstrip('/')}/{AF3_ENV_CACHE_NAME}"
    t0 = time.time()
    log(f"Pulling {AF3_ENV_CACHE_NAME} from Google Drive cache -> {env_dir}...")
    shell_cmd = (
        f"set -o pipefail; "
        f"{shlex.quote(str(rclone_bin))} --config {shlex.quote(str(rclone_conf))} cat {shlex.quote(remote_obj)} "
        f"| tar --zstd -xf - -C {shlex.quote(str(extract_root))}"
    )
    run_step_with_heartbeat(["bash", "-lc", shell_cmd])

    # Wire embedded run_alphafold.py into af3_dir so --mode validate skips git clone completely
    embedded_runner = env_dir / "run_alphafold.py"
    if embedded_runner.exists() and not (af3_dir / "run_alphafold.py").exists():
        af3_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(embedded_runner, af3_dir / "run_alphafold.py")

    venv_py = env_dir / "bin" / "python"
    if not venv_py.exists():
        log(f"Cached {AF3_ENV_CACHE_NAME} missing {venv_py}; falling back to fresh build")
        return None
    chk = subprocess.run(
        [str(venv_py), "-c", "import alphafold3, jax, yaml, scipy; " + build_ccd_verify_py().replace("\n", "; ")],
        text=True, capture_output=True,
    )
    if chk.returncode != 0 or "AF3_CCD_NAG_OK" not in chk.stdout:
        log(f"Cached {AF3_ENV_CACHE_NAME} failed AF3_CCD_NAG_OK check ({chk.stderr[-400:]}); falling back to fresh build")
        return None
    log(f"AF3_ENV_GDRIVE_CACHE_HIT elapsed={time.time() - t0:.1f}s ({chk.stdout.strip()})")
    return venv_py


def push_af3_env_to_gdrive_cache(
    *,
    remote: str,
    env_dir: Path = DEFAULT_CANONICAL_AF3_ENV,
    rclone_bin: Path = DEFAULT_RCLONE_BIN,
    rclone_conf: Path = DEFAULT_RCLONE_CONF,
    archive_root: Path = Path("/"),
) -> bool:
    """Atomically pack self-contained `/content/af3_env` via `tar --zstd | rclone rcat` + `moveto` onto Drive."""
    if not remote or not rclone_bin.exists() or not rclone_conf.exists():
        return False
    ensure_zstd_available()
    root_res = archive_root.resolve()
    rel_member = str(env_dir.resolve().relative_to(root_res))
    tmp_name = f"{AF3_ENV_CACHE_NAME}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    tmp_obj = f"{remote.rstrip('/')}/{tmp_name}"
    final_obj = f"{remote.rstrip('/')}/{AF3_ENV_CACHE_NAME}"
    t0 = time.time()
    log(f"Uploading self-contained {env_dir} -> {final_obj} (atomic rcat + moveto)...")
    run_step_with_heartbeat([str(rclone_bin), "--config", str(rclone_conf), "mkdir", remote.rstrip("/")])
    shell_cmd = (
        f"set -o pipefail; "
        f"tar --zstd -cf - -C {shlex.quote(str(root_res))} {shlex.quote(rel_member)} "
        f"| {shlex.quote(str(rclone_bin))} --config {shlex.quote(str(rclone_conf))} "
        f"--drive-chunk-size 128M rcat {shlex.quote(tmp_obj)}"
    )
    run_step_with_heartbeat(["bash", "-lc", shell_cmd])
    run_step_with_heartbeat([str(rclone_bin), "--config", str(rclone_conf), "moveto", tmp_obj, final_obj])
    ok = rclone_remote_file_exists(remote, AF3_ENV_CACHE_NAME, rclone_bin=rclone_bin, rclone_conf=rclone_conf)
    if not ok:
        raise RuntimeError(f"Failed to verify uploaded {final_obj} via rclone lsf")
    log(f"AF3_ENV_GDRIVE_PUSH_OK elapsed={time.time() - t0:.1f}s")
    return True


def _snapshot_dir_entries(root: Path) -> set[tuple[str, int, int]]:
    if not root.exists():
        return set()
    snap: set[tuple[str, int, int]] = set()
    for p in root.rglob("*"):
        if p.is_file():
            st = p.stat()
            snap.add((p.relative_to(root).as_posix(), int(st.st_size), int(st.st_mtime_ns)))
    return snap


def pull_jax_cache_from_gdrive(
    *,
    remote: str,
    gpu_tag: str,
    jax_cache_dir: Path = DEFAULT_GDRIVE_JAX_CACHE_DIR,
    rclone_bin: Path = DEFAULT_RCLONE_BIN,
    rclone_conf: Path = DEFAULT_RCLONE_CONF,
) -> tuple[bool, set[tuple[str, int, int]]]:
    """Stream-unpack GPU-keyed `jax_cache_<GPU_KEY>.tar.zst` into `jax_cache_dir` if present; return (hit, pre_snapshot)."""
    jax_cache_dir.mkdir(parents=True, exist_ok=True)
    gpu_key = normalize_jax_cache_gpu_key(gpu_tag)
    archive_name = f"jax_cache_{gpu_key}.tar.zst"
    hit = False
    if rclone_remote_file_exists(remote, archive_name, rclone_bin=rclone_bin, rclone_conf=rclone_conf):
        ensure_zstd_available()
        remote_obj = f"{remote.rstrip('/')}/{archive_name}"
        t0 = time.time()
        log(f"Pulling GPU-keyed JAX XLA cache {archive_name} -> {jax_cache_dir}...")
        shell_cmd = (
            f"set -o pipefail; "
            f"{shlex.quote(str(rclone_bin))} --config {shlex.quote(str(rclone_conf))} cat {shlex.quote(remote_obj)} "
            f"| tar --zstd -xf - -C {shlex.quote(str(jax_cache_dir))}"
        )
        run_step_with_heartbeat(["bash", "-lc", shell_cmd])
        hit = True
        log(f"JAX_CACHE_GDRIVE_HIT key={gpu_key} elapsed={time.time() - t0:.1f}s")
    return hit, _snapshot_dir_entries(jax_cache_dir)


def push_jax_cache_to_gdrive(
    *,
    remote: str,
    gpu_tag: str,
    jax_cache_dir: Path = DEFAULT_GDRIVE_JAX_CACHE_DIR,
    pre_snapshot: set[tuple[str, int, int]] | None = None,
    had_remote_cache: bool = False,
    rclone_bin: Path = DEFAULT_RCLONE_BIN,
    rclone_conf: Path = DEFAULT_RCLONE_CONF,
) -> bool:
    """Sync new/updated GPU-keyed JAX XLA cache entries back to `<remote>/jax_cache_<GPU_KEY>.tar.zst` atomically."""
    if not remote or not rclone_bin.exists() or not rclone_conf.exists() or not jax_cache_dir.exists():
        return False
    after_snap = _snapshot_dir_entries(jax_cache_dir)
    if not after_snap:
        return False
    if had_remote_cache and pre_snapshot is not None and after_snap == pre_snapshot:
        log("JAX XLA cache unchanged; skipping Drive upload")
        return False
    ensure_zstd_available()
    gpu_key = normalize_jax_cache_gpu_key(gpu_tag)
    archive_name = f"jax_cache_{gpu_key}.tar.zst"
    tmp_obj = f"{remote.rstrip('/')}/{archive_name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    final_obj = f"{remote.rstrip('/')}/{archive_name}"
    t0 = time.time()
    log(f"Syncing {len(after_snap)} JAX XLA cache files -> {final_obj}...")
    run_step_with_heartbeat([str(rclone_bin), "--config", str(rclone_conf), "mkdir", remote.rstrip("/")])
    shell_cmd = (
        f"set -o pipefail; "
        f"tar --zstd -cf - -C {shlex.quote(str(jax_cache_dir))} . "
        f"| {shlex.quote(str(rclone_bin))} --config {shlex.quote(str(rclone_conf))} "
        f"--drive-chunk-size 128M rcat {shlex.quote(tmp_obj)}"
    )
    run_step_with_heartbeat(["bash", "-lc", shell_cmd])
    run_step_with_heartbeat([str(rclone_bin), "--config", str(rclone_conf), "moveto", tmp_obj, final_obj])
    log(f"JAX_CACHE_GDRIVE_PUSH_OK key={gpu_key} files={len(after_snap)} elapsed={time.time() - t0:.1f}s")
    return True


def setup_colab_af3_env(
    *,
    af3_dir: Path = Path("/content/alphafold3"),
    venv_dir: Path = Path("/content/af3_venv"),
    log_dir: Path = Path("/content/af3h/logs"),
    gdrive_cache_remote: str | None = None,
    rclone_bin: Path = DEFAULT_RCLONE_BIN,
    rclone_conf: Path = DEFAULT_RCLONE_CONF,
) -> Path:
    """Install or stream-unpack canonical self-contained AF3 v3.0.1 Python 3.11 env on Colab (idempotent)."""
    venv_py = venv_dir / "bin" / "python"
    if venv_py.exists() and ((af3_dir / "run_alphafold.py").exists() or (venv_dir / "run_alphafold.py").exists()):
        chk = subprocess.run(
            [str(venv_py), "-c", "import alphafold3, jax, yaml, scipy; " + build_ccd_verify_py().replace("\n", "; ")],
            text=True, capture_output=True,
        )
        if chk.returncode == 0 and "AF3_CCD_NAG_OK" in chk.stdout:
            log(f"Reusing existing AF3 3.0.1 venv ({chk.stdout.strip()})")
            return venv_py

    # Fast cold-start path: stream-unpack canonical /content/af3_env from Google Drive (~30s, skips uv + build_data!)
    if gdrive_cache_remote:
        cached_py = pull_af3_env_from_gdrive_cache(
            remote=gdrive_cache_remote,
            env_dir=venv_dir,
            af3_dir=af3_dir,
            rclone_bin=rclone_bin,
            rclone_conf=rclone_conf,
        )
        if cached_py is not None:
            return cached_py

    for step in build_af3_install_commands(af3_dir=af3_dir, venv_dir=venv_dir):
        if step["name"] == "clone_af3" and af3_dir.exists():
            continue
        log(f"Setup step: {step['name']}...")
        run_step_with_heartbeat(
            step["cmd"], cwd=step["cwd"], env=step["env"], log_path=log_dir / f"setup_{step['name']}.log"
        )
    ensure_ccd_verified(venv_py, af3_dir, log_dir=log_dir)

    # First-time Drive cache population: make env 100% self-contained (zero external symlinks) and push atomically!
    if gdrive_cache_remote and rclone_bin.exists() and rclone_conf.exists():
        sc_meta = make_af3_env_self_contained(venv_dir, af3_dir)
        log(f"Self-contained env ready: {sc_meta}")
        chk_sc = subprocess.run(
            [str(venv_py), "-c", "import alphafold3, jax, yaml, scipy; " + build_ccd_verify_py().replace("\n", "; ")],
            text=True, capture_output=True,
        )
        if chk_sc.returncode != 0 or "AF3_CCD_NAG_OK" not in chk_sc.stdout:
            raise RuntimeError(f"Self-contained env failed post-relocation AF3_CCD_NAG_OK check: {chk_sc.stderr}")
        try:
            push_af3_env_to_gdrive_cache(
                remote=gdrive_cache_remote,
                env_dir=venv_dir,
                rclone_bin=rclone_bin,
                rclone_conf=rclone_conf,
            )
        except Exception as exc:
            log(f"WARNING: failed to push {AF3_ENV_CACHE_NAME} to Drive cache (continuing run): {exc}")
    return venv_py


def run_af3h_cut_scar_preflight(
    cfg: dict[str, Any],
    *,
    hall_dir: Path,
    full_bare_cif: Path | None = None,
    python_exe: Path | None = None,
) -> dict[str, Any]:
    """Run af3_hall cut-scar / disulfide / W10-05 MSA / sequon preflight before launching AF3H MCMC."""
    cfg_checked = dict(cfg)
    if full_bare_cif is not None:
        cfg_checked["full_bare_steric_cif"] = str(full_bare_cif)

    hall_str = str(hall_dir)
    if hall_str not in sys.path:
        sys.path.insert(0, hall_str)
    try:
        from af3_hall import structure  # type: ignore[import-not-found]

        return structure.assert_target_cut_scar_clean(cfg_checked)
    except ModuleNotFoundError:
        if python_exe is None:
            raise
        probe = (
            "import json, sys; "
            f"sys.path.insert(0, {json.dumps(hall_str)}); "
            "from af3_hall import structure; "
            "cfg = json.loads(sys.stdin.read()); "
            "print(json.dumps(structure.assert_target_cut_scar_clean(cfg)))"
        )
        res = subprocess.run(
            [str(python_exe), "-c", probe],
            input=json.dumps(cfg_checked),
            text=True,
            capture_output=True,
            check=False,
        )
        if res.returncode != 0:
            detail = (res.stderr or res.stdout or "").strip()
            raise ValueError(f"AF3H cut-scar preflight failed: {detail}")
        return json.loads(res.stdout)


def main() -> int:
    ap = argparse.ArgumentParser(description="Colab Database-Free AF3 / AF3H Worker.")
    ap.add_argument("--mode", choices=("af3h", "validate"), required=True)
    ap.add_argument("--config-json", type=Path, default=None, help="af3_hall config JSON (for --mode af3h).")
    ap.add_argument("--input-dir", type=Path, default=None, help="Directory of AF3 input JSONs (for --mode validate).")
    ap.add_argument(
        "--full-bare-cif",
        type=Path,
        default=None,
        help="Optional full_bare_model.cif for cut-scar & steric preflight (for --mode af3h).",
    )
    ap.add_argument("--model-dir", type=Path, default=Path("/content/af3_models"))
    ap.add_argument("--af3-dir", type=Path, default=Path("/content/alphafold3"))
    ap.add_argument("--venv-dir", type=Path, default=Path("/content/af3_venv"))
    ap.add_argument("--hall-dir", type=Path, default=Path("/content/af3h/hallucination"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--gdrive-cache-remote", type=str, default="", help="Optional rclone remote for fast cold-start cache.")
    ap.add_argument("--rclone-bin", type=Path, default=DEFAULT_RCLONE_BIN)
    ap.add_argument("--rclone-conf", type=Path, default=DEFAULT_RCLONE_CONF)
    ap.add_argument("--af3-sha256", type=str, default=AF3_MODEL_SHA256)
    ap.add_argument("--buckets", type=str, default="", help="Optional comma-separated AF3 bucket sizes (auto-extends >=1280 for >1024 tokens).")
    args = ap.parse_args()

    gdrive_remote = (args.gdrive_cache_remote or "").strip() or None
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = args.out_dir / "logs"

    # Pull af3.bin from Google Drive cache if enabled and not already present via legacy chunks
    if gdrive_remote and not (args.model_dir / "af3.bin").exists():
        pull_af3_bin_from_gdrive_cache(
            remote=gdrive_remote,
            model_dir=args.model_dir,
            expected_sha256=args.af3_sha256,
            rclone_bin=args.rclone_bin,
            rclone_conf=args.rclone_conf,
        )
    if not (args.model_dir / "af3.bin").exists():
        raise FileNotFoundError(f"Missing ephemeral af3.bin at {args.model_dir / 'af3.bin'}")

    vram_gb, gpu_tag = detect_gpu_vram_and_tag()
    compute_cap = detect_gpu_compute_cap()
    jax_cache_dir = DEFAULT_GDRIVE_JAX_CACHE_DIR if gdrive_remote else None
    gpu_env = build_af3_gpu_env(
        vram_gb,
        gpu_tag,
        jax_cache_dir=jax_cache_dir,
        compute_cap=compute_cap,
    )
    jax_dir_path = Path(gpu_env["JAX_COMPILATION_CACHE_DIR"])
    jax_dir_path.mkdir(parents=True, exist_ok=True)
    log(f"GPU detected: {gpu_tag} (cc={compute_cap or 'unknown'}, {vram_gb:.1f} GB); env={gpu_env}")

    jax_hit = False
    jax_pre_snap: set[tuple[str, int, int]] | None = None
    if gdrive_remote:
        try:
            jax_hit, jax_pre_snap = pull_jax_cache_from_gdrive(
                remote=gdrive_remote,
                gpu_tag=gpu_tag,
                jax_cache_dir=jax_dir_path,
                rclone_bin=args.rclone_bin,
                rclone_conf=args.rclone_conf,
            )
        except Exception as exc:
            log(f"WARNING: JAX cache Drive pull failed (continuing cold): {exc}")

    venv_py = setup_colab_af3_env(
        af3_dir=args.af3_dir,
        venv_dir=args.venv_dir,
        log_dir=log_dir,
        gdrive_cache_remote=gdrive_remote,
        rclone_bin=args.rclone_bin,
        rclone_conf=args.rclone_conf,
    )

    try:
        cc7x = is_cc7x_gpu(gpu_tag, compute_cap=compute_cap)
        if args.mode == "validate":
            if args.input_dir is None or not args.input_dir.exists():
                raise FileNotFoundError(f"--mode validate requires existing --input-dir: {args.input_dir}")
            val_out = args.out_dir / "val_af3"
            val_out.mkdir(parents=True, exist_ok=True)
            resolved_buckets, max_tok = resolve_af3_buckets_for_inputs(
                args.input_dir,
                requested_buckets=getattr(args, "buckets", "") or None,
            )
            if max_tok > 1400 and vram_gb > 0.0 and vram_gb < 48.0:
                log(f"WARNING: max_tokens={max_tok} exceeds 1400 on {vram_gb:.1f}GB VRAM ({gpu_tag}); recommend H100-80GB!")
            flash_impl = "xla" if cc7x else None
            cmd = build_af3_validate_cmd(
                venv_py=venv_py,
                af3_dir=args.af3_dir,
                model_dir=args.model_dir,
                input_dir=args.input_dir,
                output_dir=val_out,
                buckets=resolved_buckets,
                flash_attention_implementation=flash_impl,
            )
            log(f"Running batched AF3 validate (--run_data_pipeline=false, max_tokens={max_tok}, buckets={resolved_buckets}): {' '.join(cmd)}")
            run_step_with_heartbeat(cmd, env=gpu_env, log_path=log_dir / "af3_validate.log")
            (args.out_dir / "colab_af3h_summary.json").write_text(
                json.dumps(
                    {
                        "mode": "validate",
                        "gpu_tag": gpu_tag,
                        "compute_cap": compute_cap,
                        "vram_gb": vram_gb,
                        "flash_attention_implementation": flash_impl or "triton",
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
        cfg = json.loads(args.config_json.read_text(encoding="utf-8"))
        cfg["af3_dir"] = str(args.af3_dir)
        cfg["model_dir"] = str(args.model_dir)
        cfg["jax_cache_dir"] = gpu_env["JAX_COMPILATION_CACHE_DIR"]
        cfg["out_dir"] = str(args.out_dir / "af3h_run")
        cfg["log_dir"] = str(log_dir)
        cfg["tmp_root"] = "/tmp/af3h_tmp"
        cfg["buckets"] = list(DEFAULT_AF3_BUCKETS)
        if cc7x:
            cfg["flash_attention"] = "xla"
        if args.full_bare_cif is not None:
            cfg["full_bare_steric_cif"] = str(args.full_bare_cif)
        preflight_rep = run_af3h_cut_scar_preflight(
            cfg,
            hall_dir=args.hall_dir,
            full_bare_cif=args.full_bare_cif,
            python_exe=venv_py,
        )
        log(
            f"Cut-scar preflight passed: checked={preflight_rep.get('checked')} "
            f"crop={preflight_rep.get('crop_range')} delta_hyd_sasa={preflight_rep.get('unmitigated_delta_hyd_sasa_A2')}"
        )
        patched_cfg = args.out_dir / "af3h_patched_config.json"
        patched_cfg.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

        driver = (
            "import json, sys\n"
            f"sys.path.insert(0, {str(args.hall_dir)!r})\n"
            "from af3_hall.mcmc import run\n"
            f"cfg = json.loads(open({str(patched_cfg)!r}).read())\n"
            "out = run(cfg)\n"
            "print('AF3H_RUN_DONE:', out)\n"
        )
        log(f"Launching database-free AF3H (plateau_enabled={cfg.get('plateau_enabled', True)}, min_steps={cfg.get('min_steps')}, patience={cfg.get('plateau_patience')}, max_steps={cfg.get('max_steps')})...")
        run_step_with_heartbeat([str(venv_py), "-u", "-c", driver], env=gpu_env, log_path=log_dir / "af3h_mcmc.log")
        log("DONE: mode=af3h")
        return 0
    finally:
        if gdrive_remote:
            try:
                push_jax_cache_to_gdrive(
                    remote=gdrive_remote,
                    gpu_tag=gpu_tag,
                    jax_cache_dir=jax_dir_path,
                    pre_snapshot=jax_pre_snap,
                    had_remote_cache=jax_hit,
                    rclone_bin=args.rclone_bin,
                    rclone_conf=args.rclone_conf,
                )
            except Exception as exc:
                log(f"WARNING: JAX cache Drive push failed (non-fatal): {exc}")
        if args.rclone_conf is not None:
            Path(args.rclone_conf).unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
