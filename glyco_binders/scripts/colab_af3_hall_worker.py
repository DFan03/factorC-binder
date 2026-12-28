#!/usr/bin/env python3
"""Colab VM Worker for Wave 11 Phase 3 Constrained AF3H Trajectory Execution.

Runs inside a Google Colab GPU runtime (A100 / L4 / H100) after `run_wave11_phase3_colab.py`
mounts Google Drive (`/content/drive`) and extracts the self-contained trajectory bundle.

HARD SECURITY RULE:
  - Private AF3 weights (`af3.bin`) are NEVER uploaded in the bundle; they must already reside
    on the user's Google Drive (`--drive-af3-path` or standard Drive paths). If missing, this
    worker fails loudly (exit code 2) so the host orchestrator immediately stops the VM.
"""
from __future__ import annotations

import gzip
import json
import os
import shutil
import site
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Sequence

DEFAULT_DRIVE_AF3_CANDIDATES: tuple[str, ...] = (
    "/content/drive/MyDrive/af3/af3.bin",
    "/content/drive/MyDrive/af3/af3.bin.zst",
    "/content/drive/MyDrive/alphafold3/af3.bin",
    "/content/drive/MyDrive/alphafold3/models/af3.bin",
    "/content/drive/MyDrive/alphafold3/models/af3.bin.zst",
    "/content/drive/MyDrive/af3_models/af3.bin",
    "/content/drive/MyDrive/af3_models/af3.bin.zst",
)

DEFAULT_DRIVE_MPNN_CANDIDATES: tuple[str, ...] = (
    "/content/drive/MyDrive/mpnn",
    "/content/drive/MyDrive/LigandMPNN",
    "/content/drive/MyDrive/af3/mpnn",
    "/content/drive/MyDrive/af3_cache/LigandMPNN",
)

# Pinned AlphaFold 3 v3.0.1 build + runtime dependencies matching work:/opt/soft/alphafold3/pyproject.toml
AF3_BUILD_DEPS: tuple[str, ...] = (
    "scikit_build_core",
    "pybind11",
    "cmake>=3.28",
    "ninja",
    "numpy",
)
AF3_RUNTIME_DEPS: tuple[str, ...] = (
    "absl-py",
    "dm-haiku==0.0.13",
    "dm-tree",
    "jax==0.4.34",
    "jax[cuda12]==0.4.34",
    "jax-triton==0.2.0",
    "jaxtyping==0.2.34",
    "rdkit==2024.3.5",
    "triton==3.1.0",
    "tqdm",
    "typeguard==2.13.3",
    "zstandard",
    "biopython",
    "scipy",
    "pyyaml",
)

WWPDB_CCD_URL = "https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz"
LIGANDMPNN_REPO_URL = "https://github.com/dauparas/LigandMPNN.git"
MPNN_WEIGHT_URLS: dict[str, str] = {
    "solublempnn_v_48_020.pt": "https://files.ipd.uw.edu/pub/ligandmpnn/solublempnn_v_48_020.pt",
    "ligandmpnn_v_32_010_25.pt": "https://files.ipd.uw.edu/pub/ligandmpnn/ligandmpnn_v_32_010_25.pt",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] [colab-af3h-worker] {msg}", flush=True)


def _writable_cache_dir(preferred: Path, fallback: Path) -> Path:
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        probe = preferred / f".write_test_{os.getpid()}"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return preferred
    except OSError:
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def locate_drive_af3_weights(
    explicit_path: str | None = None,
    candidates: Sequence[str] = DEFAULT_DRIVE_AF3_CANDIDATES,
) -> Path:
    """Locate private `af3.bin` (or `.zst`) on mounted Google Drive; raise FileNotFoundError loudly if missing."""
    checked: list[str] = []
    if explicit_path:
        p = Path(explicit_path)
        checked.append(str(p))
        if p.is_file():
            return p
        if p.is_dir():
            for name in ("af3.bin", "af3.bin.zst"):
                sub = p / name
                checked.append(str(sub))
                if sub.is_file():
                    return sub
    for cand in candidates:
        p = Path(cand)
        if str(p) not in checked:
            checked.append(str(p))
        if p.is_file():
            return p
    raise FileNotFoundError(
        "AF3 weights (af3.bin / af3.bin.zst) not found on mounted Google Drive. "
        f"Checked: {checked}. Place af3.bin on Google Drive and pass --drive-af3-path."
    )


def prepare_model_dir(weight_path: Path, model_dir: Path) -> Path:
    """Expose Drive weights inside local `model_dir` (symlink `.bin` or decompress `.zst` via Python `zstandard`)."""
    model_dir.mkdir(parents=True, exist_ok=True)
    if weight_path.suffix == ".zst":
        dst = model_dir / "af3.bin"
        if not dst.exists():
            import zstandard as zstd  # noqa: PLC0415

            log(f"Decompressing {weight_path} -> {dst} via Python zstandard...")
            tmp_dst = model_dir / f".af3.bin.tmp.{os.getpid()}"
            dctx = zstd.ZstdDecompressor()
            with weight_path.open("rb") as src_fh, tmp_dst.open("wb") as dst_fh:
                dctx.copy_stream(src_fh, dst_fh)
            os.replace(tmp_dst, dst)
        return model_dir
    dst = model_dir / weight_path.name
    if not dst.exists():
        dst.symlink_to(weight_path)
    return model_dir


def _ensure_ccd_components_cif(cache_dir: Path) -> Path:
    """Ensure `components.cif` is cached and exposed under `site-packages/share/libcifpp/components.cif`."""
    cached_cif = cache_dir / "components.cif"
    if not cached_cif.is_file() or cached_cif.stat().st_size == 0:
        gz_tmp = cache_dir / f"components.cif.gz.tmp.{os.getpid()}"
        cif_tmp = cache_dir / f"components.cif.tmp.{os.getpid()}"
        log(f"Downloading wwPDB CCD components.cif.gz -> {cached_cif} ...")
        urllib.request.urlretrieve(WWPDB_CCD_URL, gz_tmp)
        with gzip.open(gz_tmp, "rb") as src_fh, cif_tmp.open("wb") as dst_fh:
            shutil.copyfileobj(src_fh, dst_fh)
        gz_tmp.unlink(missing_ok=True)
        os.replace(cif_tmp, cached_cif)

    site_dirs = site.getsitepackages()
    if not site_dirs:
        raise RuntimeError("site.getsitepackages() returned empty list; cannot place components.cif")
    target_cif = Path(site_dirs[0]) / "share" / "libcifpp" / "components.cif"
    target_cif.parent.mkdir(parents=True, exist_ok=True)
    if target_cif.is_symlink() or target_cif.exists():
        target_cif.unlink()
    target_cif.symlink_to(cached_cif)
    return target_cif


def _verify_ccd_loads() -> None:
    from alphafold3.constants import chemical_components  # type: ignore[import-not-found]

    ccd = chemical_components.Ccd()
    if ccd is None or "NAG" not in ccd:
        raise RuntimeError("AlphaFold 3 CCD loaded without NAG entry; build_data failed.")


def ensure_alphafold3_installed(cache_dir: Path) -> None:
    """Install/verify AlphaFold 3 v3.0.1 with full pinned deps, run `build_data`, and verify `Ccd()` loads."""
    try:
        _verify_ccd_loads()
        log("AlphaFold 3 package and CCD pickles already available.")
        return
    except Exception:
        pass

    wheelhouse = cache_dir / "wheelhouse"
    if wheelhouse.is_dir() and any(wheelhouse.glob("alphafold3*.whl")):
        log(f"Installing AlphaFold 3 from cached wheelhouse {wheelhouse} ...")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--find-links", str(wheelhouse), "alphafold3"],
            check=True,
        )
    else:
        log("Installing pinned AlphaFold 3 build + runtime dependencies...")
        subprocess.run([sys.executable, "-m", "pip", "install", *AF3_BUILD_DEPS], check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", *AF3_RUNTIME_DEPS], check=True)
        af3_repo = Path("/content/alphafold3")
        if not af3_repo.exists():
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/google-deepmind/alphafold3.git", str(af3_repo)],
                check=True,
            )
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps", "-e", str(af3_repo)],
            check=True,
        )

    # Ensure components.cif is placed where alphafold3.build_data expects it and run build_data (check=True)
    _ensure_ccd_components_cif(cache_dir)
    build_data_bin = shutil.which("build_data")
    if build_data_bin:
        log(f"Running {build_data_bin} ...")
        subprocess.run([build_data_bin], check=True)
    else:
        log("Running alphafold3.build_data:build_data ...")
        subprocess.run(
            [sys.executable, "-c", "from alphafold3.build_data import build_data; build_data()"],
            check=True,
        )
    _verify_ccd_loads()
    log("AlphaFold 3 + CCD verification PASSED.")


def _find_existing_mpnn_assets(work_dir: Path, drive_mpnn_dir: str | None = None) -> dict[str, str | None]:
    search_dirs: list[Path] = []
    if drive_mpnn_dir:
        search_dirs.append(Path(drive_mpnn_dir))
    search_dirs.extend(Path(p) for p in DEFAULT_DRIVE_MPNN_CANDIDATES)
    search_dirs.extend([work_dir / "mpnn", Path("/content/LigandMPNN")])

    mpnn_dir: Path | None = None
    sol_ckpt: Path | None = None
    lig_ckpt: Path | None = None
    for d in search_dirs:
        if (d / "run.py").is_file() and mpnn_dir is None:
            mpnn_dir = d
        for cand in (
            d / "solublempnn_v_48_020.pt",
            d / "model_params" / "solublempnn_v_48_020.pt",
            d / "ligandmpnn_model_params" / "solublempnn_v_48_020.pt",
        ):
            if cand.is_file() and sol_ckpt is None:
                sol_ckpt = cand
        for cand in (
            d / "ligandmpnn_v_32_010_25.pt",
            d / "model_params" / "ligandmpnn_v_32_010_25.pt",
            d / "ligandmpnn_model_params" / "ligandmpnn_v_32_010_25.pt",
        ):
            if cand.is_file() and lig_ckpt is None:
                lig_ckpt = cand
    return {
        "mpnn_dir": str(mpnn_dir) if mpnn_dir else None,
        "soluble_ckpt": str(sol_ckpt) if sol_ckpt else None,
        "ligand_ckpt": str(lig_ckpt) if lig_ckpt else None,
    }


def ensure_mpnn_assets(
    work_dir: Path,
    *,
    drive_mpnn_dir: str | None = None,
    cache_dir: Path | None = None,
    auto_fetch: bool = True,
) -> dict[str, str]:
    """Resolve or auto-install public `dauparas/LigandMPNN` + weights; raise RuntimeError loudly if incomplete."""
    found = _find_existing_mpnn_assets(work_dir, drive_mpnn_dir)
    base_dir = (cache_dir / "LigandMPNN") if cache_dir is not None else Path("/content/LigandMPNN")

    if found["mpnn_dir"] is None and auto_fetch:
        log(f"Cloning public dauparas/LigandMPNN -> {base_dir} ...")
        base_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", LIGANDMPNN_REPO_URL, str(base_dir)],
            check=True,
        )
        found["mpnn_dir"] = str(base_dir)

    mpnn_root = Path(found["mpnn_dir"]) if found["mpnn_dir"] else base_dir
    params_dir = mpnn_root / "model_params"
    if auto_fetch:
        params_dir.mkdir(parents=True, exist_ok=True)
        for key, fname in (("soluble_ckpt", "solublempnn_v_48_020.pt"), ("ligand_ckpt", "ligandmpnn_v_32_010_25.pt")):
            if found[key] is None:
                dst = params_dir / fname
                tmp = params_dir / f".{fname}.tmp.{os.getpid()}"
                log(f"Downloading public {fname} from {MPNN_WEIGHT_URLS[fname]} ...")
                urllib.request.urlretrieve(MPNN_WEIGHT_URLS[fname], tmp)
                os.replace(tmp, dst)
                found[key] = str(dst)

        # Ensure prody (required by LigandMPNN/run.py) is installed
        try:
            import prody  # noqa: F401
        except ImportError:
            log("Installing prody for LigandMPNN...")
            subprocess.run([sys.executable, "-m", "pip", "install", "prody"], check=True)

    missing = [k for k, v in found.items() if not v or not Path(v).exists()]
    if missing:
        raise RuntimeError(
            f"LigandMPNN/SolubleMPNN assets incomplete (missing={missing}); "
            "provide --drive-mpnn-dir, allow public download, or pass --allow-no-mpnn."
        )
    return {k: str(v) for k, v in found.items()}


def pack_outputs(run_dir: Path, out_tar: Path) -> None:
    """Archive trajectory outputs (logs, JSON summaries, TSVs, best CIFs) into `out_tar`."""
    keep_names = (
        "config.json",
        "steps.jsonl",
        "state.json",
        "best_summary.json",
        "best_clean_summary.json",
        "candidates.tsv",
        "mc2_candidates.tsv",
        "run.log",
        ".done_af3_hall",
    )
    with tarfile.open(out_tar, "w:gz") as tf:
        for nm in keep_names:
            p = run_dir / nm
            if p.is_file():
                tf.add(p, arcname=nm)
        for pattern in ("best_*.cif", "best_clean_*.cif", "ref_*.cif"):
            for p in sorted(run_dir.glob(pattern)):
                if p.is_file():
                    tf.add(p, arcname=p.name)
        ckpt_dir = run_dir / "checkpoints"
        if ckpt_dir.is_dir():
            for p in sorted(ckpt_dir.glob("*.cif")):
                tf.add(p, arcname=f"checkpoints/{p.name}")


def main() -> int:
    work_dir = Path(os.environ.get("W11_WORK_DIR", "/content/work_af3h"))
    out_tar = Path(os.environ.get("W11_OUT_TAR", "/content/phase3_out.tar.gz"))
    if str(work_dir) not in sys.path:
        sys.path.insert(0, str(work_dir))

    meta = json.loads((work_dir / "traj_meta.json").read_text(encoding="utf-8"))
    cfg: dict[str, Any] = json.loads((work_dir / "config.json").read_text(encoding="utf-8"))
    traj_id = str(meta["traj_id"])
    allow_no_mpnn = bool(meta.get("allow_no_mpnn", False))
    log(f"Starting trajectory {traj_id} (role={meta['selection_role']}, steps={cfg['steps']})")

    # 1) HARD SECURITY CHECK: locate user's private af3.bin on mounted Google Drive
    try:
        weight_path = locate_drive_af3_weights(meta.get("drive_af3_path"))
    except FileNotFoundError as exc:
        log(f"ERROR: {exc}")
        return 2

    # 2) Persistent Drive caches (af3_cache for CCD/wheelhouse/LigandMPNN, af3_jax_cache for XLA)
    drive_cache_root = Path(meta.get("drive_af3_cache") or "/content/drive/MyDrive/af3_cache")
    cache_dir = _writable_cache_dir(drive_cache_root, Path("/content/af3_cache"))
    drive_jax = Path(meta.get("drive_jax_cache") or "/content/drive/MyDrive/af3_jax_cache")
    jax_cache = _writable_cache_dir(drive_jax, Path("/content/jax_cache_af3"))
    cfg["jax_cache_dir"] = str(jax_cache)

    # 3) Install/verify AlphaFold 3 v3.0.1 + pinned deps + build_data + Ccd() BEFORE weight decompression/run
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["XLA_FLAGS"] = "--xla_gpu_enable_triton_gemm=false"
    ensure_alphafold3_installed(cache_dir)

    model_dir = prepare_model_dir(weight_path, work_dir / "af3_models")
    cfg["model_dir"] = str(model_dir)
    log(f"Resolved AF3 weights from Drive: {weight_path} -> {model_dir}")

    # 4) Resolve or auto-fetch public LigandMPNN + SolubleMPNN (NEVER leave work:<DATA_ROOT> paths!)
    try:
        mpnn_assets = ensure_mpnn_assets(
            work_dir,
            drive_mpnn_dir=meta.get("drive_mpnn_dir"),
            cache_dir=cache_dir,
            auto_fetch=not bool(meta.get("disable_mpnn_fetch", False)),
        )
        cfg["mpnn_dir"] = mpnn_assets["mpnn_dir"]
        cfg["mpnn_python"] = sys.executable
        cfg["mpnn_checkpoint"] = mpnn_assets["ligand_ckpt"]
        cfg["soluble_mpnn_checkpoint"] = mpnn_assets["soluble_ckpt"]
        log(f"MPNN assets verified: {mpnn_assets}")
    except Exception as exc:
        if not allow_no_mpnn:
            log(f"ERROR: MPNN setup failed and --allow-no-mpnn is False: {exc}")
            return 3
        log(f"WARN: MPNN unavailable ({exc}); --allow-no-mpnn enabled -> falling back to carb_blosum & disabling projection")
        cfg["mutation_method"] = "carb_blosum"
        cfg["mpnn_project_interval"] = 0
        cfg["mpnn_dir"] = None
        cfg["mpnn_checkpoint"] = None
        cfg["soluble_mpnn_checkpoint"] = None

    # 5) Run hardened af3_hall MCMC
    from af3_hall import mcmc  # noqa: E402

    run_dir = Path(cfg["out_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        mcmc.run(cfg)
    finally:
        if run_dir.exists():
            pack_outputs(run_dir, out_tar)
            log(f"Archived trajectory outputs -> {out_tar} ({out_tar.stat().st_size if out_tar.exists() else 0} B)")
    log(f"Trajectory {traj_id} finished cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
