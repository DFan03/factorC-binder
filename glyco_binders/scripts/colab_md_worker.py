#!/usr/bin/env python3
"""Workstream 1B: Multi-GPU Private Colab `OpenMM CUDA` Explicit-Solvent MD Fleet Launcher & Remote Worker.

Reuses the hardened private-Colab primitives from `run_wave11_colab_af3h.py`, `colab_af3h_worker.py`, and
`run_wave11_optionC_colab.py` (ephemeral `rclone.conf`, `zero_rclone_conf_in_bundle`, Drive `--drive-chunk-size 128M`
atomic uploads, detached Jupyter launch, and mandatory `finally:` wipe BEFORE `colab stop`):
  - `--gpu-fallback-order H100,A100,G4,L4,T4`: tries Colab GPU pools in priority order per replica.
  - Self-contained cached OpenMM CUDA env (`gdrive:af3_colab_cache/openmm_cuda_env.tar.zst` -> `/content/openmm_cuda_env`):
      * VM #1 builds `/content/openmm_cuda_env` via standalone `micromamba` (`openmm + cuda-version=12 + pdbfixer + scipy + numpy`),
        verifies `openmm.Platform.getPlatformByName("CUDA")`, and pushes `openmm_cuda_env.tar.zst` atomically to Drive.
      * Subsequent VMs stream-unpack in `~45s` (`rclone cat ... | tar --zstd -xf - -C /`) and verify `OPENMM_CUDA_OK`.
  - Runs `run_wave12_explicit_md_filter.py --run --platform CUDA` (supports `--apo-target-glycan-only`,
    `--seed-alpha16-rotamer native|gg|gt|tg`, `--velocity-seed`, `--duration-ns`, `--checkpoint-every-ns`, `--resume-checkpoint`).
  - Live progress polling (`ns/day`, current `ns`, `T`, density) + periodic checkpoint/metrics sync back to `<CONTROL_HOST>`.
  - Dual entrypoint: host orchestrator (`--dry-check` / `--run`) AND Colab VM worker (`--remote-worker`).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

_THIS_FILE = Path(__file__).resolve()
SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else SCRIPTS_DIR
BUNDLED_HALL_DIR = SCRIPTS_DIR / "hallucination"
HALL_DIR = BUNDLED_HALL_DIR if (BUNDLED_HALL_DIR / "af3_hall").is_dir() else (REPO_ROOT / "scripts" / "hallucination")
for _p in (str(BUNDLED_HALL_DIR), str(HALL_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_af3h_worker as af3w  # noqa: E402
import run_wave11_colab_af3h as af3h  # noqa: E402
import run_wave11_optionC_colab as optc  # noqa: E402
import run_wave12_explicit_md_filter as md  # noqa: E402

DEFAULT_GPU_FALLBACK_ORDER: tuple[str, ...] = ("H100", "A100", "G4", "L4", "T4")
WAVE15_PRODUCTION_GPU_ORDER: tuple[str, ...] = ("H100", "A100")
HIGH_END_MD_GPUS: frozenset[str] = frozenset({"H100", "A100"})
ALLOWED_MD_GPUS: frozenset[str] = frozenset({"H100", "A100", "G4", "L4", "T4"})
VALID_MD_MODES: tuple[str, ...] = ("wave12_filter", "wave15_complex")
DEFAULT_CANONICAL_OPENMM_ENV: Path = Path("/content/openmm_cuda_env")
OPENMM_ENV_CACHE_NAME: str = "openmm_cuda_env.tar.zst"
OPENMM_SM120_ENV_CACHE_NAME: str = "openmm_cuda_env_sm120.tar.zst"
MICROMAMBA_URL: str = "https://micro.mamba.pm/api/micromamba/linux-64/latest"
DEFAULT_OUT_DIR: Path = REPO_ROOT / "glyco_binders/results/wave12_colab_md"
DEFAULT_MD_SCRIPT: Path = SCRIPTS_DIR / "run_wave12_explicit_md_filter.py"
DEFAULT_WORKER_SCRIPT: Path = Path(__file__).resolve()
EARLY_STOP_EXIT_CODE: int = int(getattr(md, "EARLY_STOP_EXIT_CODE", 42))


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_md_gpu_fallback_order(
    gpu_spec: str | Sequence[str] | None,
    *,
    strict_high_end: bool = False,
) -> list[str]:
    """Parse comma-separated GPU fallback order preserving priority; enforce `H100,A100`-only when `strict_high_end=True`."""
    default_order = WAVE15_PRODUCTION_GPU_ORDER if strict_high_end else DEFAULT_GPU_FALLBACK_ORDER
    if gpu_spec is None:
        return list(default_order)
    raw = gpu_spec.split(",") if isinstance(gpu_spec, str) else list(gpu_spec)
    out: list[str] = []
    for tok in raw:
        g = str(tok).strip().upper()
        if not g:
            continue
        if g not in ALLOWED_MD_GPUS:
            raise ValueError(f"Unsupported Colab MD GPU tier {g!r}; allowed: {sorted(ALLOWED_MD_GPUS)}")
        if strict_high_end and g not in HIGH_END_MD_GPUS:
            raise ValueError(
                f"Strict H100/A100 production mode forbids lower-tier GPU fallback {g!r}; "
                f"allowed: {sorted(HIGH_END_MD_GPUS)}"
            )
        if g not in out:
            out.append(g)
    return out or list(default_order)


def parse_binder_chains_spec(chains_spec: str | Sequence[str] | None) -> list[str]:
    """Parse comma-separated binder chains (e.g. `B` single-chain or `B,C,D` multi-chain)."""
    if chains_spec is None:
        return ["B"]
    raw = chains_spec.split(",") if isinstance(chains_spec, str) else list(chains_spec)
    out: list[str] = []
    for tok in raw:
        c = str(tok).strip()
        if c and c not in out:
            out.append(c)
    return out or ["B"]


def resolve_wave15_checkpoint_cadence_ns(
    checkpoint_every_ns: float,
    *,
    wave15_production: bool = False,
) -> float:
    """Enforce `2.0–5.0 ns` Drive checkpoint cadence during Wave 15 `50–100 ns` production runs."""
    val = float(checkpoint_every_ns)
    if not wave15_production:
        return val
    return max(2.0, min(5.0, val))


def verify_pre_md_glycan_integrity(
    struct_path: Path,
    *,
    af3_json: Path | None = None,
    prep_meta: Mapping[str, Any] | None = None,
    max_bond_A: float = 2.2,
    bare_protein: bool = False,
) -> dict[str, Any]:
    """W11-58 hard guard: verify `n_broken_glycan_bonds == 0 (<= 2.2 Å)` BEFORE Colab GPU provisioning or MD."""
    p = Path(struct_path)
    if not p.exists():
        raise FileNotFoundError(f"Missing pre-MD structure: {p}")
    if bare_protein:
        return {
            "struct_path": str(p),
            "source": "bare_protein_mode",
            "bare_protein": True,
            "n_bonds_checked": 0,
            "n_broken_glycan_bonds": 0,
            "max_bond_len_A": 0.0,
            "covalent_ok": True,
            "broken_bonds": [],
        }
    suf = p.suffix.lower()
    if suf == ".pdb":
        import run_wave14d_stage3_trimer_md as s3md  # noqa: E402

        if prep_meta is not None or af3_json is not None:
            rep = s3md.verify_pdb_glycosidic_bonds(
                p, prep_meta, af3_json=af3_json, max_bond_A=max_bond_A, raise_on_broken=True
            )
            return rep
        return {
            "pdb_path": str(p),
            "source": "pdb_no_manifest",
            "n_bonds_checked": 0,
            "n_broken_glycan_bonds": 0,
            "max_bond_len_A": 0.0,
            "covalent_ok": True,
            "broken_bonds": [],
        }

    # mmCIF pre-MD check via w14b.check_covalent_glycan_bonds + af3_json bondedAtomPairs
    import numpy as np  # noqa: E402
    from af3_hall import structure  # noqa: E402
    import run_wave14b_trivalent_designs as w14b  # noqa: E402

    af3_payload = (
        json.loads(Path(af3_json).read_text(encoding="utf-8"))
        if (af3_json is not None and Path(af3_json).exists())
        else None
    )
    cx = structure.load_structure(p, target_chain="A", binder_chain="A", glycan_chain_ids=None)
    cov = w14b.check_covalent_glycan_bonds(cx, af3_json=af3_payload, max_bond_A=max_bond_A)
    # Also enforce af3_json protein-sugar (e.g. A:51.ND2 -> E:1.C1) and any non-A3G3F bondedAtomPairs explicitly
    if af3_payload is not None and (af3_payload.get("bondedAtomPairs") or []):
        broken_extra: list[dict[str, Any]] = []
        seen = {(b.get("parent"), b.get("child")) for b in cov["broken_bonds"]}
        checked_extra = int(cov["n_bonds_checked"])
        max_len = float(cov["max_bond_len_A"])
        for pair in af3_payload.get("bondedAtomPairs") or []:
            if len(pair) != 2:
                continue
            (c1, r1, a1), (c2, r2, a2) = pair[0], pair[1]
            ch1 = cx.all_chains.get(str(c1))
            ch2 = cx.all_chains.get(str(c2))
            if ch1 is None or ch2 is None:
                continue
            pt1 = next(
                (ch1._atom_coord(ri, str(a1)) for ri, rv in enumerate(ch1.resids) if int(rv) == int(r1)),
                None,
            )
            pt2 = next(
                (ch2._atom_coord(ri, str(a2)) for ri, rv in enumerate(ch2.resids) if int(rv) == int(r2)),
                None,
            )
            if pt1 is None and ch1.n_res == 1:
                pt1 = ch1._atom_coord(0, str(a1))
            if pt2 is None and ch2.n_res == 1:
                pt2 = ch2._atom_coord(0, str(a2))
            if pt1 is None or pt2 is None:
                continue
            d = float(np.linalg.norm(pt1 - pt2))
            if d > max_len:
                max_len = d
            if d > float(max_bond_A):
                p_lbl = f"{c1}:{r1}.{a1}"
                c_lbl = f"{c2}:{r2}.{a2}"
                if (p_lbl, c_lbl) not in seen:
                    broken_extra.append({"parent": p_lbl, "child": c_lbl, "dist_A": round(d, 2)})
            checked_extra += 1
        if broken_extra:
            cov["broken_bonds"].extend(broken_extra)
            cov["n_broken_glycan_bonds"] = len(cov["broken_bonds"])
            cov["covalent_ok"] = False
            cov["max_bond_len_A"] = round(max_len, 2)
    if int(cov.get("n_broken_glycan_bonds", 0)) > 0:
        raise ValueError(
            f"W11-58 pre-MD guard FAILED on {p}: n_broken_glycan_bonds={cov['n_broken_glycan_bonds']} "
            f"(> {max_bond_A} Å): {cov['broken_bonds'][:4]}"
        )
    return cov


def build_drive_md_checkpoint_remote(
    gdrive_cache_remote: str | None,
    shard_id: str,
    *,
    explicit_remote: str | None = None,
) -> str | None:
    """Resolve Google Drive per-shard checkpoint folder (`<cache_remote>/md_checkpoints/<shard_id>`)."""
    if explicit_remote and str(explicit_remote).strip():
        return str(explicit_remote).strip().rstrip("/")
    if not gdrive_cache_remote or not str(gdrive_cache_remote).strip():
        return None
    return f"{str(gdrive_cache_remote).strip().rstrip('/')}/md_checkpoints/{shard_id}"


def _rclone_atomic_copyto(
    local_file: Path,
    remote_file: str,
    *,
    rclone_bin: Path,
    rclone_conf: Path,
) -> bool:
    """Upload a single checkpoint/trajectory file atomically via `rcat --drive-chunk-size 128M` `.tmp` + `rclone moveto`."""
    if not local_file.exists() or not rclone_bin.exists() or not rclone_conf.exists():
        return False
    tmp_remote = f"{remote_file}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}"
    with local_file.open("rb") as fh:
        p_up = subprocess.run(
            [
                str(rclone_bin),
                "--config",
                str(rclone_conf),
                "--drive-chunk-size",
                "128M",
                "rcat",
                tmp_remote,
            ],
            stdin=fh,
            capture_output=True,
        )
    if p_up.returncode != 0:
        return False
    p_mv = subprocess.run(
        [str(rclone_bin), "--config", str(rclone_conf), "moveto", tmp_remote, remote_file],
        text=True,
        capture_output=True,
    )
    return p_mv.returncode == 0


MD_CHECKPOINT_SUFFIXES: tuple[str, ...] = (
    "_state.chk",
    "_state.xml",
    "_solvated.pdb",
    "_system.xml",
    "_box_meta.json",
    "_ckpt_meta.json",
    "_metrics_live.json",
    "_pca.pdb",
    "_prep_meta.json",
    "_state.csv",
    "_traj.pdb",
)


def push_md_checkpoint_to_gdrive(
    *,
    local_stage_dir: Path,
    stage_prefix: str,
    remote_dir: str,
    rclone_bin: Path = af3w.DEFAULT_RCLONE_BIN,
    rclone_conf: Path = af3w.DEFAULT_RCLONE_CONF,
) -> list[str]:
    """Push checkpoint state, solvated system/PDB, live metrics, and trajectory atomically to Drive."""
    if not remote_dir or not rclone_bin.exists() or not rclone_conf.exists():
        return []
    subprocess.run(
        [str(rclone_bin), "--config", str(rclone_conf), "mkdir", remote_dir.rstrip("/")],
        text=True,
        capture_output=True,
    )
    pushed: list[str] = []
    for suffix in MD_CHECKPOINT_SUFFIXES:
        f_local = local_stage_dir / f"{stage_prefix}{suffix}"
        if not f_local.exists() or f_local.stat().st_size == 0:
            continue
        r_dst = f"{remote_dir.rstrip('/')}/{f_local.name}"
        if _rclone_atomic_copyto(f_local, r_dst, rclone_bin=rclone_bin, rclone_conf=rclone_conf):
            pushed.append(f_local.name)
    return pushed


def pull_md_checkpoint_from_gdrive(
    *,
    remote_dir: str,
    local_stage_dir: Path,
    stage_prefix: str,
    rclone_bin: Path = af3w.DEFAULT_RCLONE_BIN,
    rclone_conf: Path = af3w.DEFAULT_RCLONE_CONF,
) -> dict[str, Any]:
    """Pull previously saved MD checkpoint, solvated topology/system & trajectory files from Drive for `--resume-checkpoint`."""
    if not remote_dir or not rclone_bin.exists() or not rclone_conf.exists():
        return {"resumed_from_drive": False, "pulled_files": []}
    local_stage_dir.mkdir(parents=True, exist_ok=True)
    has_state_xml = af3w.rclone_remote_file_exists(
        remote_dir, f"{stage_prefix}_state.xml", rclone_bin=rclone_bin, rclone_conf=rclone_conf
    )
    has_state_chk = af3w.rclone_remote_file_exists(
        remote_dir, f"{stage_prefix}_state.chk", rclone_bin=rclone_bin, rclone_conf=rclone_conf
    )
    if not (has_state_xml or has_state_chk):
        return {"resumed_from_drive": False, "pulled_files": []}

    pulled: list[str] = []
    for suffix in MD_CHECKPOINT_SUFFIXES:
        fname = f"{stage_prefix}{suffix}"
        if not af3w.rclone_remote_file_exists(remote_dir, fname, rclone_bin=rclone_bin, rclone_conf=rclone_conf):
            continue
        dst = local_stage_dir / fname
        tmp = dst.with_name(f".{fname}.tmp.{os.getpid()}")
        with tmp.open("wb") as fh:
            p = subprocess.run(
                [str(rclone_bin), "--config", str(rclone_conf), "cat", f"{remote_dir.rstrip('/')}/{fname}"],
                stdout=fh,
                stderr=subprocess.PIPE,
            )
        if p.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
            os.replace(tmp, dst)
            pulled.append(fname)
        else:
            tmp.unlink(missing_ok=True)
    return {
        "resumed_from_drive": (f"{stage_prefix}_state.xml" in pulled) or (f"{stage_prefix}_state.chk" in pulled),
        "pulled_files": pulled,
    }


def parse_compute_cap(raw: str | None) -> tuple[int, int] | None:
    """Parse `nvidia-smi --query-gpu=compute_cap` text into max `(major, minor)` tuple, or `None`."""
    caps: list[tuple[int, int]] = []
    for line in str(raw or "").splitlines():
        m = re.match(r"^\s*(\d+)\.(\d+)\s*$", line)
        if m:
            caps.append((int(m.group(1)), int(m.group(2))))
    return max(caps) if caps else None


def detect_local_cuda_compute_cap() -> tuple[int, int] | None:
    """Detect local NVIDIA GPU compute capability via `nvidia-smi`, returning `(major, minor)` or `None`."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
            capture_output=True,
            timeout=10.0,
        )
    except Exception:
        return None
    if getattr(proc, "returncode", 1) != 0:
        return None
    return parse_compute_cap(getattr(proc, "stdout", ""))


def is_blackwell_compute_cap(compute_cap: tuple[int, int] | None) -> bool:
    """Return True iff `compute_cap` indicates Blackwell or newer (`sm_120`, `major >= 12`)."""
    return bool(compute_cap is not None and int(compute_cap[0]) >= 12)


def resolve_openmm_env_cache_name(compute_cap: tuple[int, int] | None = None) -> str:
    """Return Google Drive OpenMM cache filename (`openmm_cuda_env_sm120.tar.zst` on Blackwell, else `openmm_cuda_env.tar.zst`)."""
    return OPENMM_SM120_ENV_CACHE_NAME if is_blackwell_compute_cap(compute_cap) else OPENMM_ENV_CACHE_NAME


def build_openmm_cuda_verify_py(*, require_blackwell_context: bool = False) -> str:
    """Return Python snippet verifying OpenMM `CUDA` platform + tiny Context compilation + `pdbfixer`/`scipy`/`numpy`."""
    ver_check = (
        "ver_parts = tuple(int(x) for x in openmm.__version__.split('.')[:2])\n"
        "assert ver_parts >= (8, 4), f'Blackwell sm_120 requires OpenMM >= 8.4, got {openmm.__version__}'\n"
        if require_blackwell_context
        else ""
    )
    return (
        "import numpy, scipy, pdbfixer, openmm\n"
        f"{ver_check}"
        "plat = openmm.Platform.getPlatformByName('CUDA')\n"
        "assert plat.getName() == 'CUDA'\n"
        "sys_test = openmm.System()\n"
        "sys_test.addParticle(12.0)\n"
        "integ_test = openmm.VerletIntegrator(0.001)\n"
        "ctx_test = openmm.Context(sys_test, integ_test, plat)\n"
        "del ctx_test, integ_test, sys_test\n"
        "print('OPENMM_CUDA_OK', openmm.__version__, plat.getName())\n"
    )


def build_remote_md_wipe_py() -> str:
    """Return Python snippet executed in `finally:` BEFORE `colab stop` wiping ephemeral `rclone.conf` & `/content/openmm_cuda_env`."""
    return (
        "import pathlib, shutil, subprocess\n"
        f"pathlib.Path({af3h.REMOTE_RCLONE_CONF!r}).unlink(missing_ok=True)\n"
        f"subprocess.run(['rm', '-rf', {af3h.REMOTE_RCLONE_CONF!r}, {str(DEFAULT_CANONICAL_OPENMM_ENV)!r}], check=False)\n"
        f"shutil.rmtree({str(DEFAULT_CANONICAL_OPENMM_ENV)!r}, ignore_errors=True)\n"
        "print('WIPED_COLAB_MD_OK')\n"
    )


def build_colab_md_bundle(
    out_dir: Path,
    *,
    shard_id: str,
    input_struct: Path,
    job_cfg: dict[str, Any],
    full_bare_cif: Path | None = None,
    af3_json: Path | None = None,
) -> dict[str, Any]:
    """Pack pure-Python MD worker + filter/trimer scripts + structure inputs (STRICTLY ZERO `rclone.conf` / `af3.bin` / secrets!)."""
    stage = out_dir / "stage"
    stage.mkdir(parents=True, exist_ok=True)
    bundle_path = stage / f"colab_md_{shard_id}_bundle.tar.gz"
    cfg_p = stage / "md_job_config.json"
    cfg_p.write_text(json.dumps(job_cfg, indent=2) + "\n", encoding="utf-8")

    files_to_pack: list[tuple[Path, str]] = [
        (DEFAULT_WORKER_SCRIPT, "colab_md_worker.py"),
        (DEFAULT_MD_SCRIPT, "run_wave12_explicit_md_filter.py"),
        (SCRIPTS_DIR / "run_wave14d_stage3_trimer_md.py", "run_wave14d_stage3_trimer_md.py"),
        (SCRIPTS_DIR / "run_wave14b_trivalent_designs.py", "run_wave14b_trivalent_designs.py"),
        (SCRIPTS_DIR / "run_wave14b_5state_counterscreen.py", "run_wave14b_5state_counterscreen.py"),
        (SCRIPTS_DIR / "wave14_gal_triad_geometry.py", "wave14_gal_triad_geometry.py"),
        (SCRIPTS_DIR / "colab_af3h_worker.py", "colab_af3h_worker.py"),
        (SCRIPTS_DIR / "run_wave11_colab_af3h.py", "run_wave11_colab_af3h.py"),
        (SCRIPTS_DIR / "run_wave11_optionC_colab.py", "run_wave11_optionC_colab.py"),
        (cfg_p, "inputs/md_job_config.json"),
        (input_struct, f"inputs/{input_struct.name}"),
    ]
    if full_bare_cif is not None and full_bare_cif.exists():
        files_to_pack.append((full_bare_cif, f"inputs/{full_bare_cif.name}"))
    if af3_json is not None and af3_json.exists():
        files_to_pack.append((af3_json, f"inputs/{af3_json.name}"))

    with tarfile.open(bundle_path, "w:gz") as tf:
        for src, arc in files_to_pack:
            if not src.exists():
                raise FileNotFoundError(f"Missing Colab MD bundle source: {src}")
            if any(bad in src.name.lower() for bad in ("rclone", "af3.bin", "oauth", ".env")):
                raise ValueError(f"Refusing to pack secret/rclone/weight file into MD bundle: {src}")
            tf.add(src, arcname=arc)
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
            "rclone" not in low
            and "af3.bin" not in low
            and "oauth" not in low
            and ".env" not in low
            and "drivemount" not in low
        )

    return {
        "bundle_path": str(bundle_path),
        "bundle_bytes": int(bundle_path.stat().st_size),
        "shard_id": shard_id,
        "members_count": len(names),
        "zero_rclone_conf_in_bundle": True,
        "zero_af3_bin_in_bundle": True,
    }


def build_remote_md_worker_body(*, gdrive_cache_remote: str | None = None) -> str:
    """Build detached Colab shell script unpacking MD bundle and launching `--remote-worker`."""
    cache_flags = ""
    cleanup_line = ""
    if gdrive_cache_remote:
        cache_flags = (
            f" --gdrive-cache-remote {shlex.quote(str(gdrive_cache_remote))}"
            f" --rclone-bin {shlex.quote(af3h.REMOTE_RCLONE_BIN)}"
            f" --rclone-conf {shlex.quote(af3h.REMOTE_RCLONE_CONF)}"
        )
        cleanup_line = f"\nrm -f {shlex.quote(af3h.REMOTE_RCLONE_CONF)}"
    return (
        "mkdir -p /content/colab_md && tar -xzf /content/colab_md_bundle.tar.gz -C /content/colab_md\n"
        "PYTHONPATH=/content/colab_md:/content/colab_md/hallucination "
        "python3 -u /content/colab_md/colab_md_worker.py --remote-worker "
        "--job-config /content/colab_md/inputs/md_job_config.json "
        f"--work-dir /content/colab_md --out-dir /content/colab_md/out{cache_flags}\n"
        "tar -czf /content/colab_md_results.tar.gz -C /content/colab_md/out ."
        f"{cleanup_line}"
    )


# ---------------------------------------------------------------------------
# Remote Colab Worker: Cached OpenMM CUDA Env + MD Execution
# ---------------------------------------------------------------------------
def build_openmm_micromamba_create_cmd(
    micromamba_bin: Path,
    env_dir: Path = DEFAULT_CANONICAL_OPENMM_ENV,
    *,
    compute_cap: tuple[int, int] | None = None,
) -> list[str]:
    """Build conda-forge OpenMM CUDA env install command (`openmm>=8.4` + `cuda-version>=12.8,<13.1` on Blackwell `sm_120`)."""
    if is_blackwell_compute_cap(compute_cap):
        pkgs = [
            "python=3.11",
            "openmm>=8.4",
            "cuda-version>=12.8,<13.1",
            "pdbfixer",
            "scipy",
            "numpy",
            "pip",
        ]
    else:
        pkgs = [
            "python=3.11",
            "openmm>=8.1",
            "cuda-version>=12.2,<13",
            "pdbfixer",
            "scipy",
            "numpy",
        ]
    return [
        str(micromamba_bin),
        "create",
        "-y",
        "-p",
        str(env_dir),
        "-c",
        "conda-forge",
        "--override-channels",
        *pkgs,
    ]


def build_openmm_sm120_pip_install_cmd(env_py: Path) -> list[str]:
    """Fallback pip command installing `openmm[cuda13]>=8.4` capped at CUDA 13.0 NVRTC for driver 580.x `sm_120` GPUs."""
    return [str(env_py), "-m", "pip", "install", "--upgrade", "openmm[cuda13]>=8.4", "nvidia-cuda-nvrtc>=13.0,<13.1"]


def pull_openmm_env_from_gdrive_cache(
    *,
    remote: str,
    env_dir: Path = DEFAULT_CANONICAL_OPENMM_ENV,
    rclone_bin: Path = af3w.DEFAULT_RCLONE_BIN,
    rclone_conf: Path = af3w.DEFAULT_RCLONE_CONF,
    extract_root: Path = Path("/"),
    cache_name: str = OPENMM_ENV_CACHE_NAME,
    verify_py: str | None = None,
) -> Path | None:
    """Stream-unpack `<remote>/<cache_name>` -> `/content/openmm_cuda_env` (~45s) and verify `OPENMM_CUDA_OK`."""
    if not af3w.rclone_remote_file_exists(remote, cache_name, rclone_bin=rclone_bin, rclone_conf=rclone_conf):
        return None
    af3w.ensure_zstd_available()
    remote_obj = f"{remote.rstrip('/')}/{cache_name}"
    t0 = time.time()
    af3w.log(f"[colab-md] Pulling {cache_name} from Google Drive cache -> {env_dir}...")
    shell_cmd = (
        f"set -o pipefail; "
        f"{shlex.quote(str(rclone_bin))} --config {shlex.quote(str(rclone_conf))} cat {shlex.quote(remote_obj)} "
        f"| tar --zstd -xf - -C {shlex.quote(str(extract_root))}"
    )
    af3w.run_step_with_heartbeat(["bash", "-lc", shell_cmd])
    env_py = env_dir / "bin" / "python"
    if not env_py.exists():
        shutil.rmtree(env_dir, ignore_errors=True)
        return None
    vpy = verify_py if verify_py is not None else build_openmm_cuda_verify_py()
    chk = subprocess.run([str(env_py), "-c", vpy], text=True, capture_output=True)
    if chk.returncode != 0 or "OPENMM_CUDA_OK" not in chk.stdout:
        af3w.log(f"[colab-md] Cached OpenMM env failed CUDA verification ({chk.stderr[-300:]}); wiping {env_dir} before rebuild...")
        shutil.rmtree(env_dir, ignore_errors=True)
        return None
    af3w.log(f"[colab-md] OPENMM_ENV_GDRIVE_HIT ({cache_name}) elapsed={time.time() - t0:.1f}s ({chk.stdout.strip()})")
    return env_py


def push_openmm_env_to_gdrive_cache(
    *,
    remote: str,
    env_dir: Path = DEFAULT_CANONICAL_OPENMM_ENV,
    rclone_bin: Path = af3w.DEFAULT_RCLONE_BIN,
    rclone_conf: Path = af3w.DEFAULT_RCLONE_CONF,
    archive_root: Path = Path("/"),
    cache_name: str = OPENMM_ENV_CACHE_NAME,
) -> bool:
    """Atomically pack `/content/openmm_cuda_env` via `tar --zstd | rclone --drive-chunk-size 128M rcat` + `moveto`."""
    if not remote or not rclone_bin.exists() or not rclone_conf.exists():
        return False
    af3w.ensure_zstd_available()
    root_res = archive_root.resolve()
    rel_member = str(env_dir.resolve().relative_to(root_res))
    tmp_obj = f"{remote.rstrip('/')}/{cache_name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    final_obj = f"{remote.rstrip('/')}/{cache_name}"
    t0 = time.time()
    af3w.log(f"[colab-md] Pushing self-contained {env_dir} -> {final_obj} (--drive-chunk-size 128M)...")
    af3w.run_step_with_heartbeat([str(rclone_bin), "--config", str(rclone_conf), "mkdir", remote.rstrip("/")])
    shell_cmd = (
        f"set -o pipefail; "
        f"tar --zstd -cf - -C {shlex.quote(str(root_res))} {shlex.quote(rel_member)} "
        f"| {shlex.quote(str(rclone_bin))} --config {shlex.quote(str(rclone_conf))} "
        f"--drive-chunk-size 128M rcat {shlex.quote(tmp_obj)}"
    )
    af3w.run_step_with_heartbeat(["bash", "-lc", shell_cmd])
    af3w.run_step_with_heartbeat([str(rclone_bin), "--config", str(rclone_conf), "moveto", tmp_obj, final_obj])
    ok = af3w.rclone_remote_file_exists(remote, cache_name, rclone_bin=rclone_bin, rclone_conf=rclone_conf)
    if not ok:
        raise RuntimeError(f"Failed to verify uploaded {final_obj} via rclone lsf")
    af3w.log(f"[colab-md] OPENMM_ENV_GDRIVE_PUSH_OK ({cache_name}) elapsed={time.time() - t0:.1f}s")
    return True


def setup_colab_openmm_cuda_env(
    *,
    env_dir: Path = DEFAULT_CANONICAL_OPENMM_ENV,
    log_dir: Path = Path("/content/colab_md/logs"),
    gdrive_cache_remote: str | None = None,
    rclone_bin: Path = af3w.DEFAULT_RCLONE_BIN,
    rclone_conf: Path = af3w.DEFAULT_RCLONE_CONF,
    compute_cap: tuple[int, int] | None = None,
) -> Path:
    """Ensure self-contained OpenMM CUDA environment exists at `env_dir` (sm_120-aware for Blackwell G4)."""
    eff_cap = compute_cap if compute_cap is not None else detect_local_cuda_compute_cap()
    blackwell = is_blackwell_compute_cap(eff_cap)
    cache_name = resolve_openmm_env_cache_name(eff_cap)
    verify_py = build_openmm_cuda_verify_py(require_blackwell_context=blackwell)

    env_py = env_dir / "bin" / "python"
    if env_py.exists():
        chk = subprocess.run([str(env_py), "-c", verify_py], text=True, capture_output=True)
        if chk.returncode == 0 and "OPENMM_CUDA_OK" in chk.stdout:
            af3w.log(f"[colab-md] Reusing existing OpenMM CUDA env ({chk.stdout.strip()})")
            return env_py

    if gdrive_cache_remote:
        cached_py = pull_openmm_env_from_gdrive_cache(
            remote=gdrive_cache_remote,
            env_dir=env_dir,
            rclone_bin=rclone_bin,
            rclone_conf=rclone_conf,
            cache_name=cache_name,
            verify_py=verify_py,
        )
        if cached_py is not None:
            return cached_py

    # Cold install via standalone micromamba -> completely self-contained prefix at /content/openmm_cuda_env
    if env_dir.exists():
        shutil.rmtree(env_dir, ignore_errors=True)
    mm_bin = Path("/tmp/micromamba")
    if not mm_bin.exists():
        af3w.log("[colab-md] Downloading standalone micromamba...")
        tar_bz2 = Path("/tmp/micromamba.tar.bz2")
        urllib.request.urlretrieve(MICROMAMBA_URL, tar_bz2)
        af3w.run_step_with_heartbeat(["tar", "-xjf", str(tar_bz2), "-C", "/tmp", "--strip-components=1", "bin/micromamba"])
        mm_bin.chmod(0o755)
        tar_bz2.unlink(missing_ok=True)

    cmd = build_openmm_micromamba_create_cmd(mm_bin, env_dir=env_dir, compute_cap=eff_cap)
    af3w.log(f"[colab-md] Creating OpenMM CUDA env at {env_dir} (compute_cap={eff_cap}, blackwell={blackwell})...")
    chk: subprocess.CompletedProcess[str] | None = None
    try:
        af3w.run_step_with_heartbeat(cmd, log_path=log_dir / "setup_openmm_micromamba.log")
        af3w._dereference_external_symlinks(env_dir)
        chk = subprocess.run([str(env_py), "-c", verify_py], text=True, capture_output=True)
    except Exception as mm_exc:
        if not blackwell:
            raise
        af3w.log(f"[colab-md] Blackwell conda-forge install failed ({mm_exc}); falling back to pip openmm[cuda13]>=8.4...")
        chk = None

    if blackwell and (chk is None or chk.returncode != 0 or "OPENMM_CUDA_OK" not in chk.stdout):
        if not env_py.exists():
            shutil.rmtree(env_dir, ignore_errors=True)
            base_cmd = [
                str(mm_bin),
                "create",
                "-y",
                "-p",
                str(env_dir),
                "-c",
                "conda-forge",
                "--override-channels",
                "python=3.11",
                "pdbfixer",
                "scipy",
                "numpy",
                "pip",
            ]
            af3w.run_step_with_heartbeat(base_cmd, log_path=log_dir / "setup_openmm_base_sm120.log")
        pip_cmd = build_openmm_sm120_pip_install_cmd(env_py)
        af3w.log("[colab-md] Installing openmm[cuda13]>=8.4 via pip for Blackwell sm_120...")
        af3w.run_step_with_heartbeat(pip_cmd, log_path=log_dir / "setup_openmm_pip_sm120.log")
        af3w._dereference_external_symlinks(env_dir)
        chk = subprocess.run([str(env_py), "-c", verify_py], text=True, capture_output=True)

    if chk is None or chk.returncode != 0 or "OPENMM_CUDA_OK" not in chk.stdout:
        out_s = chk.stdout if chk is not None else ""
        err_s = chk.stderr if chk is not None else ""
        raise RuntimeError(f"Installed OpenMM env failed CUDA platform verification:\n{out_s}\n{err_s}")
    af3w.log(f"[colab-md] Verified fresh OpenMM CUDA env: {chk.stdout.strip()}")

    if gdrive_cache_remote and rclone_bin.exists() and rclone_conf.exists():
        try:
            push_openmm_env_to_gdrive_cache(
                remote=gdrive_cache_remote,
                env_dir=env_dir,
                rclone_bin=rclone_bin,
                rclone_conf=rclone_conf,
                cache_name=cache_name,
            )
        except Exception as exc:
            af3w.log(f"[colab-md] WARNING: Drive push of {cache_name} failed (continuing MD run): {exc}")
    return env_py


def build_md_filter_cmd(
    *,
    env_py: Path,
    md_script: Path,
    job_cfg: dict[str, Any],
    work_dir: Path,
    out_dir: Path,
    gdrive_cache_remote: str | None = None,
    rclone_bin: Path | None = None,
    rclone_conf: Path | None = None,
) -> list[str]:
    """Construct exact OpenMM MD command (`wave12_filter` OR Wave 15 `wave15_complex` PCA-box multi/single-chain MD)."""
    in_struct = work_dir / "inputs" / str(job_cfg["input_struct_name"])
    if str(job_cfg.get("md_mode", "wave12_filter")) == "wave15_complex":
        cmd = [
            str(env_py),
            "-u",
            str(work_dir / "colab_md_worker.py"),
            "--remote-wave15-md",
            "--job-config",
            str(work_dir / "inputs" / "md_job_config.json"),
            "--work-dir",
            str(work_dir),
            "--out-dir",
            str(out_dir),
        ]
        if gdrive_cache_remote:
            cmd.extend(["--gdrive-cache-remote", str(gdrive_cache_remote)])
        if rclone_bin is not None:
            cmd.extend(["--rclone-bin", str(rclone_bin)])
        if rclone_conf is not None:
            cmd.extend(["--rclone-conf", str(rclone_conf)])
        return cmd

    cmd = [
        str(env_py),
        "-u",
        str(md_script),
        "--run",
        "--input-struct", str(in_struct),
        "--run-dir", str(out_dir),
        "--track", str(job_cfg.get("track", "track4_polar")),
        "--forcefield", str(job_cfg.get("forcefield", "amber_glycam_opc")),
        "--backend", str(job_cfg.get("backend", "openmm")),
        "--platform", str(job_cfg.get("platform", "CUDA")),
        "--duration-ns", str(job_cfg.get("duration_ns", 100.0)),
        "--checkpoint-every-ns", str(job_cfg.get("checkpoint_every_ns", 10.0)),
        "--velocity-seed", str(job_cfg.get("velocity_seed", 101)),
        "--seed-alpha16-rotamer", str(job_cfg.get("seed_alpha16_rotamer", "native")),
        "--n-clusters", str(job_cfg.get("n_clusters", 5)),
        "--gpu-lock-path", "/tmp/colab_md_gpu.lock",
    ]
    if job_cfg.get("apo_target_glycan_only"):
        cmd.append("--apo-target-glycan-only")
    elif job_cfg.get("stages"):
        cmd.extend(["--stages", ",".join(job_cfg["stages"])])
    if job_cfg.get("smoke_ps") is not None:
        cmd.extend(["--smoke-ps", str(job_cfg["smoke_ps"])])
    if job_cfg.get("resume_checkpoint"):
        cmd.append("--resume-checkpoint")
    if job_cfg.get("full_bare_name"):
        cmd.extend(["--full-bare-cif", str(work_dir / "inputs" / str(job_cfg["full_bare_name"]))])
    if bool(job_cfg.get("early_stop", True)):
        cmd.append("--early-stop")
    else:
        cmd.append("--no-early-stop")
    cmd.extend(["--early-stop-check-ns", str(float(job_cfg.get("early_stop_check_ns", 5.0)))])
    return cmd


def is_ephemeral_rclone_conf_path(path: Path | str | None) -> bool:
    """Return True ONLY for ephemeral `/tmp/...` paths (NEVER `~/.config/...` or local home credentials!)."""
    if path is None:
        return False
    p = Path(path)
    if str(p) == str(af3h.REMOTE_RCLONE_CONF):
        return True
    if ".config" in p.parts:
        return False
    try:
        p_res = p.resolve()
    except Exception:
        p_res = p
    if ".config" in p_res.parts:
        return False
    return str(p).startswith("/tmp/") and str(p_res).startswith("/tmp/")


def run_remote_colab_md_worker(args: argparse.Namespace) -> int:
    """Colab-side entrypoint: unpack/build OpenMM CUDA env, run MD filter, cleanup ONLY ephemeral `/tmp/...` rclone.conf."""
    gdrive_remote = (args.gdrive_cache_remote or "").strip() or None
    rclone_bin = Path(args.rclone_bin) if args.rclone_bin is not None else Path(af3h.REMOTE_RCLONE_BIN)
    rclone_conf = Path(args.rclone_conf) if args.rclone_conf is not None else Path(af3h.REMOTE_RCLONE_CONF)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = args.out_dir / "logs"
    job_cfg = json.loads(args.job_config.read_text(encoding="utf-8"))
    try:
        env_py = setup_colab_openmm_cuda_env(
            env_dir=args.openmm_env_dir,
            log_dir=log_dir,
            gdrive_cache_remote=gdrive_remote,
            rclone_bin=rclone_bin,
            rclone_conf=rclone_conf,
        )
        cmd = build_md_filter_cmd(
            env_py=env_py,
            md_script=args.work_dir / "run_wave12_explicit_md_filter.py",
            job_cfg=job_cfg,
            work_dir=args.work_dir,
            out_dir=args.out_dir,
            gdrive_cache_remote=gdrive_remote,
            rclone_bin=rclone_bin,
            rclone_conf=rclone_conf,
        )
        env_run = {"PYTHONPATH": f"{args.work_dir}:{args.work_dir / 'hallucination'}"}
        af3w.log(f"[colab-md] Launching OpenMM MD: {' '.join(cmd)}")
        try:
            af3w.run_step_with_heartbeat(cmd, env=env_run, log_path=log_dir / "explicit_md_run.log")
        except RuntimeError as exc:
            es_root = args.out_dir / "early_stop.json"
            es_nested = next(args.out_dir.rglob("early_stop.json"), None)
            if f"(rc={EARLY_STOP_EXIT_CODE})" in str(exc) or es_nested is not None:
                if es_nested is not None and not es_root.exists():
                    shutil.copy2(es_nested, es_root)
                af3w.log(f"[colab-md] EARLY_STOP triggered cleanly (rc={EARLY_STOP_EXIT_CODE})")
                return EARLY_STOP_EXIT_CODE
            raise
        af3w.log("[colab-md] DONE")
        return 0
    finally:
        if is_ephemeral_rclone_conf_path(rclone_conf):
            rclone_conf.unlink(missing_ok=True)


def run_wave15_complex_openmm_md(
    *,
    job_cfg: Mapping[str, Any],
    work_dir: Path,
    out_dir: Path,
    gdrive_cache_remote: str | None = None,
    rclone_bin: Path = af3w.DEFAULT_RCLONE_BIN,
    rclone_conf: Path = af3w.DEFAULT_RCLONE_CONF,
) -> dict[str, Any]:
    """Execute Wave 15 explicit-solvent (`AMBER ff14SB + GLYCAM_06j-1 + OPC`, PCA box) MD for multi/single-chain binder complexes."""
    import run_wave14b_5state_counterscreen as cs5  # noqa: E402
    import run_wave14d_stage3_trimer_md as s3md  # noqa: E402

    in_struct = work_dir / "inputs" / str(job_cfg["input_struct_name"])
    af3_json_name = job_cfg.get("af3_json_name")
    af3_json_p = (work_dir / "inputs" / str(af3_json_name)) if af3_json_name else None
    binder_chains = parse_binder_chains_spec(job_cfg.get("binder_chains", ["B"]))
    target_chain = str(job_cfg.get("target_chain", "A"))
    stage_prefix = str(job_cfg.get("stage_prefix", "wave15_complex"))
    bare_protein = bool(job_cfg.get("bare_protein", False))
    protein_only_dcd = bool(job_cfg.get("protein_only_dcd", bare_protein))
    stage_dir = out_dir / stage_prefix
    stage_dir.mkdir(parents=True, exist_ok=True)

    # 1) W11-58 Pre-MD covalent glycan check BEFORE any OpenMM solvation
    pre_cov = verify_pre_md_glycan_integrity(
        in_struct, af3_json=af3_json_p, max_bond_A=2.2, bare_protein=bare_protein
    )

    # 2) Drive checkpoint pull when resuming across Colab preemptions
    drive_remote = build_drive_md_checkpoint_remote(
        gdrive_cache_remote,
        str(job_cfg.get("shard_id", stage_prefix)),
        explicit_remote=job_cfg.get("drive_checkpoint_remote"),
    )
    pull_info = {"resumed_from_drive": False, "pulled_files": []}
    if bool(job_cfg.get("resume_checkpoint", False)) and drive_remote:
        pull_info = pull_md_checkpoint_from_gdrive(
            remote_dir=drive_remote,
            local_stage_dir=stage_dir,
            stage_prefix=stage_prefix,
            rclone_bin=rclone_bin,
            rclone_conf=rclone_conf,
        )

    raw_pdb = stage_dir / f"{stage_prefix}_input.pdb"
    prep_meta_path = stage_dir / f"{stage_prefix}_prep_meta.json"
    if bare_protein:
        if in_struct.suffix.lower() == ".pdb":
            shutil.copy2(in_struct, raw_pdb)
            prep_meta = (
                json.loads(prep_meta_path.read_text(encoding="utf-8"))
                if prep_meta_path.exists()
                else {"binder_chains": binder_chains, "target_chain": target_chain}
            )
            prep_meta["bare_protein"] = True
            prep_meta_path.write_text(json.dumps(prep_meta, indent=2) + "\n", encoding="utf-8")
        else:
            prep_meta = cs5.prepare_bare_protein_md_pdb(
                in_struct,
                raw_pdb,
                binder_chains=binder_chains,
                target_chain=target_chain,
            )
            prep_meta_path.write_text(json.dumps(prep_meta, indent=2) + "\n", encoding="utf-8")
    elif in_struct.suffix.lower() == ".pdb":
        shutil.copy2(in_struct, raw_pdb)
        prep_meta = (
            json.loads(prep_meta_path.read_text(encoding="utf-8"))
            if prep_meta_path.exists()
            else {"binder_chains": binder_chains, "target_chain": target_chain}
        )
    else:
        if af3_json_p is None or not af3_json_p.exists():
            raise FileNotFoundError(
                f"Wave 15 complex MD from CIF {in_struct} requires --af3-json for exact glycosidic topology"
            )
        prep_meta = cs5.prepare_stage3_md_pdb(
            in_struct,
            af3_json_p,
            raw_pdb,
            binder_chains=binder_chains,
            target_chain=target_chain,
        )
        prep_meta_path.write_text(json.dumps(prep_meta, indent=2) + "\n", encoding="utf-8")

    # Re-verify W11-58 on prepared GLYCAM PDB
    if not bare_protein:
        s3md.verify_pdb_glycosidic_bonds(raw_pdb, prep_meta, af3_json=af3_json_p, max_bond_A=2.2, raise_on_broken=True)

    chk_every_ns = resolve_wave15_checkpoint_cadence_ns(
        float(job_cfg.get("checkpoint_every_ns", 2.5)),
        wave15_production=True,
    )

    def _on_ckpt(cur_step: int, sim_ns: float) -> None:
        if drive_remote:
            pushed = push_md_checkpoint_to_gdrive(
                local_stage_dir=stage_dir,
                stage_prefix=stage_prefix,
                remote_dir=drive_remote,
                rclone_bin=rclone_bin,
                rclone_conf=rclone_conf,
            )
            af3w.log(f"[colab-md] Drive checkpoint synced at step={cur_step} ({sim_ns:.2f} ns): {pushed}")

    duration_ns = float(job_cfg.get("duration_ns", 100.0))
    if job_cfg.get("smoke_ps") is not None:
        duration_ns = float(job_cfg["smoke_ps"]) / 1000.0

    md_res = s3md.run_openmm_trimer_arm(
        arm_name=stage_prefix,
        raw_pdb=raw_pdb,
        prep_meta=prep_meta,
        arm_dir=stage_dir,
        binder_chains=binder_chains,
        target_chain=target_chain,
        padding_nm=float(job_cfg.get("pca_padding_nm", 1.0)),
        equil_ps=float(job_cfg.get("equil_ps", s3md.DEFAULT_EQUIL_PS)),
        duration_ns=duration_ns,
        save_interval_ps=float(job_cfg.get("save_interval_ps", s3md.DEFAULT_SAVE_INTERVAL_PS)),
        velocity_seed=int(job_cfg.get("velocity_seed", 101)),
        platform_req=str(job_cfg.get("platform", "CUDA")),
        checkpoint_every_ns=chk_every_ns,
        resume_checkpoint=bool(job_cfg.get("resume_checkpoint", False)),
        on_checkpoint=_on_ckpt if drive_remote else None,
        early_stop=bool(job_cfg.get("early_stop", True)),
        early_stop_check_ns=float(job_cfg.get("early_stop_check_ns", 5.0)),
        bare_protein=bare_protein,
        protein_only_dcd=protein_only_dcd,
    )
    effective_af3_json = af3_json_p
    if effective_af3_json is None or not effective_af3_json.exists():
        effective_af3_json = stage_dir / f"{stage_prefix}_fallback_af3.json"
        if not effective_af3_json.exists():
            effective_af3_json.write_text(
                json.dumps({"name": stage_prefix, "bondedAtomPairs": []}) + "\n", encoding="utf-8"
            )

    full_bare_map = None
    fb_name = job_cfg.get("full_bare_name")
    if fb_name:
        fb_path = work_dir / "inputs" / str(fb_name)
        if fb_path.exists():
            from af3_hall import structure as st_mod  # noqa: E402

            full_bare_map = st_mod.load_full_bare_steric_map(fb_path, exclude_ranges=((549, 726),))

    analysis = s3md.analyze_trimer_stage3_arm(
        arm_name=stage_prefix,
        traj_pdb=Path(md_res["traj_pdb"]),
        af3_json_path=effective_af3_json,
        binder_chains=binder_chains,
        target_chain=target_chain,
        full_bare_map=full_bare_map,
        bare_protein=bare_protein,
    )
    out_summary = {
        "completed_utc": _utc_now(),
        "md_mode": "wave15_complex",
        "bare_protein": bare_protein,
        "protein_only_dcd": protein_only_dcd,
        "forcefield_profile": "amber_ff14sb_tip3p" if bare_protein else "amber_ff14sb_glycam_06j_opc",
        "binder_chains": binder_chains,
        "full_bare_checked": full_bare_map is not None,
        "pre_md_glycan_check": pre_cov,
        "drive_checkpoint_remote": drive_remote,
        "drive_resume_pull": pull_info,
        "checkpoint_every_ns": chk_every_ns,
        "early_stopped": bool(md_res.get("early_stopped", False)),
        "early_stop": md_res.get("early_stop"),
        "md_run": md_res,
        "analysis": analysis,
    }
    if out_summary["early_stopped"] and isinstance(out_summary["early_stop"], Mapping):
        (out_dir / "early_stop.json").write_text(
            json.dumps(dict(out_summary["early_stop"]), indent=2) + "\n", encoding="utf-8"
        )
    (stage_dir / f"{stage_prefix}_wave15_md_summary.json").write_text(
        json.dumps(out_summary, indent=2) + "\n", encoding="utf-8"
    )
    return out_summary


def provision_strict_md_gpu(
    colab_bin: Path,
    cfg_path: Path,
    session_name: str,
    gpu_order: Sequence[str],
    *,
    shard_id: str,
    high_mem: bool = False,
    max_attempts: int = 120,
    strict_high_end: bool = False,
    verify_gpu: bool = True,
    runner: Callable[..., Any] = subprocess.run,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Provision Colab GPU retaining resilient retries until requested high-end tier allocates; verify via `nvidia-smi`."""
    tiers = list(gpu_order)
    if strict_high_end or set(tiers) <= HIGH_END_MD_GPUS:
        bad = [t for t in tiers if t not in HIGH_END_MD_GPUS]
        if bad or not tiers:
            raise ValueError(f"Strict H100/A100 mode forbids non-high-end GPU tiers: {tiers}")

    gpu_used = optc.provision_colab_gpu(
        colab_bin,
        cfg_path,
        session_name,
        tiers,
        shard_id=shard_id,
        high_mem=high_mem,
        max_attempts=int(max_attempts),
        runner=runner,
        sleep_fn=sleep_fn,
    )
    if gpu_used not in tiers:
        raise RuntimeError(f"Provisioned GPU tier {gpu_used!r} is NOT in allowed tiers {tiers}")
    if (strict_high_end or set(tiers) <= HIGH_END_MD_GPUS) and gpu_used not in HIGH_END_MD_GPUS:
        raise RuntimeError(f"Strict H100/A100 gate rejected non-high-end GPU tier {gpu_used!r}")

    hw_name = gpu_used
    if verify_gpu:
        chk_cmd = optc.build_colab_exec_cmd(colab_bin, cfg_path, session_name, timeout_s=30.0)
        p = optc.run_colab_cmd_with_retry(
            chk_cmd,
            input_text="import subprocess; print(subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'], text=True).strip())\n",
            max_retries=2,
            timeout_s=45.0,
            runner=runner,
            sleep_fn=sleep_fn,
        )
        hw_name = (getattr(p, "stdout", "") or "").strip()
        up_hw = hw_name.upper()
        if (strict_high_end or set(tiers) <= HIGH_END_MD_GPUS) and not ("H100" in up_hw or "A100" in up_hw):
            raise RuntimeError(
                f"Colab assigned unexpected hardware {hw_name!r} despite strict {tiers} request (refusing T4/L4 fallback!)"
            )
    return {"gpu_tier": gpu_used, "nvidia_smi": hw_name, "allowed_tiers": tiers}


# ---------------------------------------------------------------------------
# Host Orchestrator: Provision GPU Fleet Replica, Poll Live Telemetry, Sync & Wipe
# ---------------------------------------------------------------------------
def _atomic_download_colab_file(
    colab_bin: Path,
    cfg_path: Path,
    session_name: str,
    remote_path: str,
    local_dest: Path,
    *,
    timeout_s: float = 60.0,
) -> bool:
    """Download a remote Colab file to a temp sibling and `os.replace` atomically on success (never corrupts last good local file!)."""
    tmp_dest = local_dest.with_name(f".{local_dest.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}")
    try:
        p = subprocess.run(
            optc.build_colab_download_cmd(colab_bin, cfg_path, session_name, remote_path, tmp_dest),
            text=True,
            capture_output=True,
            timeout=timeout_s,
        )
        if p.returncode == 0 and tmp_dest.exists() and tmp_dest.stat().st_size > 0:
            os.replace(tmp_dest, local_dest)
            return True
    except (subprocess.TimeoutExpired, OSError, subprocess.CalledProcessError):
        pass
    finally:
        tmp_dest.unlink(missing_ok=True)
    return False


def _sync_live_telemetry_from_colab(
    colab_bin: Path,
    cfg_path: Path,
    session_name: str,
    remote_out_dir: str,
    local_sync_dir: Path,
    stage_names: Sequence[str],
    *,
    last_synced_steps: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Pull `<stage>_metrics_live.json` and atomically sync `_state.chk` + `_traj.pdb` ONLY when simulation `step` advances."""
    local_sync_dir.mkdir(parents=True, exist_ok=True)
    if last_synced_steps is None:
        last_synced_steps = {}
    telemetry: dict[str, Any] = {}
    for st in stage_names:
        live_fname = f"{st}_metrics_live.json"
        r_live = f"{remote_out_dir.rstrip('/')}/{st}/{live_fname}"
        l_live = local_sync_dir / live_fname
        if not _atomic_download_colab_file(colab_bin, cfg_path, session_name, r_live, l_live, timeout_s=60.0):
            continue
        try:
            data = json.loads(l_live.read_text(encoding="utf-8"))
        except Exception:
            continue
        telemetry[st] = data
        cur_step = int(data.get("step", -1))
        prev_step = int(last_synced_steps.get(st, -1))
        if cur_step > prev_step:
            chk_fname = f"{st}_state.chk"
            pdb_fname = f"{st}_traj.pdb"
            chk_ok = _atomic_download_colab_file(
                colab_bin, cfg_path, session_name,
                f"{remote_out_dir.rstrip('/')}/{st}/{chk_fname}",
                local_sync_dir / chk_fname,
                timeout_s=120.0,
            )
            pdb_ok = _atomic_download_colab_file(
                colab_bin, cfg_path, session_name,
                f"{remote_out_dir.rstrip('/')}/{st}/{pdb_fname}",
                local_sync_dir / pdb_fname,
                timeout_s=180.0,
            )
            if chk_ok or pdb_ok:
                last_synced_steps[st] = cur_step
    return telemetry


def poll_colab_md_until_done(
    colab_bin: Path,
    cfg_path: Path,
    session_name: str,
    out_dir: Path,
    stages: Sequence[str],
    *,
    poll_interval: float = 120.0,
    max_polls: int = 720,
    max_consecutive_errors: int = 5,
) -> dict[str, Any]:
    """Poll detached Colab MD job tolerating transient network blips (up to `max_consecutive_errors`) without killing healthy VMs."""
    chk_py = (
        "import pathlib\n"
        "d = pathlib.Path('/content/colab_md')\n"
        "done = (d / '.detached_done').exists()\n"
        "rc = (d / '.detached_rc').read_text().strip() if (d / '.detached_rc').exists() else ''\n"
        "print(f'DETACHED_STATUS done={int(done)} rc={rc}')\n"
    )
    consecutive_errors = 0
    last_synced_steps: dict[str, int] = {}
    last_telemetry: dict[str, Any] = {}
    for poll_i in range(1, max_polls + 1):
        if poll_interval > 0:
            time.sleep(poll_interval)
        try:
            p = subprocess.run(
                optc.build_colab_exec_cmd(colab_bin, cfg_path, session_name, timeout_s=30.0),
                input=chk_py, text=True, capture_output=True, timeout=45.0,
            )
            out_s = p.stdout or ""
            if p.returncode != 0 or "DETACHED_STATUS" not in out_s:
                raise subprocess.CalledProcessError(p.returncode, "colab exec", output=out_s, stderr=p.stderr or "")
        except (subprocess.TimeoutExpired, OSError, subprocess.CalledProcessError) as exc:
            consecutive_errors += 1
            print(
                f"[{_utc_now()}] [poll {poll_i}] transient poll error ({consecutive_errors}/{max_consecutive_errors}): {exc}",
                flush=True,
            )
            if consecutive_errors >= max_consecutive_errors:
                raise RuntimeError(
                    f"Colab MD poll aborted after {consecutive_errors} consecutive errors: {exc}"
                ) from exc
            continue

        consecutive_errors = 0
        try:
            telem = _sync_live_telemetry_from_colab(
                colab_bin,
                cfg_path,
                session_name,
                "/content/colab_md/out",
                out_dir / "live_sync",
                stages,
                last_synced_steps=last_synced_steps,
            )
            if telem:
                last_telemetry = telem
                print(f"[{_utc_now()}] [poll {poll_i}] live_telemetry={json.dumps(telem)}", flush=True)
        except Exception as exc:
            print(f"[{_utc_now()}] [poll {poll_i}] transient telemetry sync warning (continuing): {exc}", flush=True)

        if "done=1" in out_s:
            if "rc=0" not in out_s:
                raise RuntimeError(f"Remote Colab MD job failed: {out_s.strip()}")
            return {"polls": poll_i, "last_synced_steps": last_synced_steps, "last_telemetry": last_telemetry}
    raise TimeoutError(f"Colab MD poll exceeded maximum iterations ({max_polls})")


def _resolve_md_gpu_fallback_order(args: argparse.Namespace, *, strict_he: bool) -> list[str]:
    """Reset default 4-tier GPU order to `H100,A100` under `--wave15-production` unless user overrides explicitly."""
    gpu_spec = getattr(args, "gpu_fallback_order", None)
    if strict_he and gpu_spec == ",".join(DEFAULT_GPU_FALLBACK_ORDER):
        gpu_spec = None
    return parse_md_gpu_fallback_order(gpu_spec, strict_high_end=strict_he)


def run_colab_md_replica(args: argparse.Namespace) -> dict[str, Any]:
    """Provision Colab GPU (`H100,A100` strict in Wave 15 or priority list), enforce pre-MD `W11-58`, run OpenMM CUDA MD, sync checkpoints, wipe & stop."""
    if not args.colab_bin.exists():
        raise FileNotFoundError(f"colab CLI not found at {args.colab_bin}")
    if args.input_struct is None or not args.input_struct.exists():
        raise FileNotFoundError(f"--run requires existing --input-struct: {args.input_struct}")

    strict_he = bool(getattr(args, "strict_high_end_gpu", False) or getattr(args, "wave15_production", False))
    md_mode = "wave15_complex" if getattr(args, "wave15_production", False) else str(getattr(args, "md_mode", "wave12_filter"))
    rclone_bin = Path(args.rclone_bin) if args.rclone_bin is not None else af3h.DEFAULT_LOCAL_RCLONE_BIN
    rclone_conf = Path(args.rclone_conf) if args.rclone_conf is not None else af3h.DEFAULT_LOCAL_RCLONE_CONF
    gpu_order = _resolve_md_gpu_fallback_order(args, strict_he=strict_he)
    binder_chains = parse_binder_chains_spec(getattr(args, "binder_chains", "B"))
    af3_json_p = getattr(args, "af3_json", None)

    # W11-58 pre-MD guard BEFORE any Colab VM provisioning
    pre_cov = verify_pre_md_glycan_integrity(
        args.input_struct,
        af3_json=af3_json_p,
        max_bond_A=2.2,
        bare_protein=bool(getattr(args, "bare_protein", False)),
    )

    if md_mode == "wave15_complex":
        stage_prefix = str(getattr(args, "stage_prefix", "wave15_complex"))
        stages = (stage_prefix,)
    else:
        stages = ("apo_glycan",) if args.apo_target_glycan_only else tuple(s.strip() for s in args.stages.split(",") if s.strip())
    gdrive_cfg = af3h.resolve_gdrive_cache_settings(
        remote=args.gdrive_cache_remote,
        no_gdrive_cache=args.no_gdrive_cache,
        local_rclone_bin=rclone_bin,
        local_rclone_conf=rclone_conf,
    )
    chk_every_ns = resolve_wave15_checkpoint_cadence_ns(
        float(args.checkpoint_every_ns),
        wave15_production=(md_mode == "wave15_complex"),
    )

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    job_cfg: dict[str, Any] = {
        "md_mode": md_mode,
        "shard_id": str(args.shard_id),
        "stage_prefix": str(getattr(args, "stage_prefix", "wave15_complex")),
        "input_struct_name": args.input_struct.name,
        "af3_json_name": af3_json_p.name if (af3_json_p and af3_json_p.exists()) else None,
        "full_bare_name": args.full_bare_cif.name if (args.full_bare_cif and args.full_bare_cif.exists()) else None,
        "binder_chains": binder_chains,
        "target_chain": str(getattr(args, "target_chain", "A")),
        "pca_padding_nm": float(getattr(args, "pca_padding_nm", 1.0)),
        "track": args.track,
        "forcefield": args.forcefield,
        "backend": "openmm",
        "platform": "CUDA",
        "apo_target_glycan_only": bool(args.apo_target_glycan_only),
        "stages": list(stages),
        "duration_ns": float(args.duration_ns),
        "smoke_ps": args.smoke_ps,
        "checkpoint_every_ns": chk_every_ns,
        "resume_checkpoint": bool(args.resume_checkpoint),
        "early_stop": bool(getattr(args, "early_stop", True)),
        "early_stop_check_ns": float(getattr(args, "early_stop_check_ns", 5.0)),
        "bare_protein": bool(getattr(args, "bare_protein", False)),
        "protein_only_dcd": bool(getattr(args, "bare_protein", False)) if getattr(args, "protein_only_dcd", None) is None else bool(args.protein_only_dcd),
        "drive_checkpoint_remote": getattr(args, "drive_checkpoint_remote", None),
        "velocity_seed": int(args.velocity_seed),
        "seed_alpha16_rotamer": str(args.seed_alpha16_rotamer),
        "n_clusters": int(args.n_clusters),
        "pre_md_glycan_check": pre_cov,
    }
    bmeta = build_colab_md_bundle(
        out_dir,
        shard_id=args.shard_id,
        input_struct=args.input_struct,
        job_cfg=job_cfg,
        full_bare_cif=args.full_bare_cif,
        af3_json=af3_json_p,
    )
    bundle_path = Path(bmeta["bundle_path"])
    session_name = optc.make_shard_session_name("mdcuda", args.shard_id)
    cfg_path = Path(f"/tmp/colab_cfg_{session_name}.json")
    gpu_used: str | None = None
    gpu_hw: dict[str, Any] = {}
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, lambda _s, _f: (_ for _ in ()).throw(SystemExit(143)))
    try:
        gpu_hw = provision_strict_md_gpu(
            args.colab_bin,
            cfg_path,
            session_name,
            gpu_order,
            shard_id=args.shard_id,
            high_mem=bool(args.high_mem),
            max_attempts=int(getattr(args, "provision_max_attempts", 120)),
            strict_high_end=strict_he,
            verify_gpu=True,
        )
        gpu_used = str(gpu_hw["gpu_tier"])
        optc.run_colab_cmd_with_retry(
            optc.build_colab_upload_cmd(args.colab_bin, cfg_path, session_name, bundle_path, "/content/colab_md_bundle.tar.gz"),
            max_retries=3, timeout_s=180.0,
        )
        if gdrive_cfg["enabled"]:
            af3h.upload_ephemeral_rclone_to_colab(
                args.colab_bin, cfg_path, session_name,
                local_rclone_bin=rclone_bin, local_rclone_conf=rclone_conf,
                chunk_bytes=int(args.chunk_mb) * 1024 * 1024,
            )
        remote_body = build_remote_md_worker_body(
            gdrive_cache_remote=gdrive_cfg["remote"] if gdrive_cfg["enabled"] else None
        )
        launch_py = optc.build_detached_launch_py("/content/colab_md", remote_body)
        lp = optc.run_colab_cmd_with_retry(
            optc.build_colab_exec_cmd(args.colab_bin, cfg_path, session_name, timeout_s=30.0),
            input_text=launch_py, max_retries=3, timeout_s=60.0,
        )
        print(f"[{_utc_now()}] Detached Colab MD launch ok ({gpu_used}): {(lp.stdout or '').strip()}", flush=True)

        # Resilient 12h poll loop with live ns/day telemetry & step-gated atomic checkpoint/traj sync
        poll_colab_md_until_done(
            args.colab_bin,
            cfg_path,
            session_name,
            out_dir,
            stages,
            poll_interval=float(args.poll_interval),
            max_polls=720,
            max_consecutive_errors=5,
        )

        res_tar = out_dir / "colab_md_results.tar.gz"
        optc.run_colab_cmd_with_retry(
            optc.build_colab_download_cmd(args.colab_bin, cfg_path, session_name, "/content/colab_md_results.tar.gz", res_tar),
            max_retries=3, timeout_s=300.0,
        )
        raw_out = out_dir / "raw_md_out"
        raw_out.mkdir(parents=True, exist_ok=True)
        with tarfile.open(res_tar, "r:gz") as tf:
            tf.extractall(raw_out)
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        try:
            subprocess.run(
                optc.build_colab_exec_cmd(args.colab_bin, cfg_path, session_name, timeout_s=30.0),
                input=build_remote_md_wipe_py(), text=True, capture_output=True, timeout=45.0,
            )
        except Exception:
            pass
        subprocess.run(optc.build_colab_stop_cmd(args.colab_bin, cfg_path, session_name), text=True, capture_output=True)
        cfg_path.unlink(missing_ok=True)

    summary = {
        "completed_utc": _utc_now(),
        "session_name": session_name,
        "gpu_used": gpu_used,
        "gpu_fallback_order": gpu_order,
        "job_config": job_cfg,
        "bundle": bmeta,
        "out_dir": str(out_dir),
    }
    (out_dir / "colab_md_run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / ".done_colab_md").write_text(summary["completed_utc"] + "\n", encoding="utf-8")
    return summary


def run_dry_check(args: argparse.Namespace) -> dict[str, Any]:
    """Zero-GPU / zero-VM preflight verifying GPU fallback order, W11-58 glycan integrity, bundle privacy, wipe script, and CUDA env recipe."""
    strict_he = bool(getattr(args, "strict_high_end_gpu", False) or getattr(args, "wave15_production", False))
    md_mode = "wave15_complex" if getattr(args, "wave15_production", False) else str(getattr(args, "md_mode", "wave12_filter"))
    rclone_bin = Path(args.rclone_bin) if args.rclone_bin is not None else af3h.DEFAULT_LOCAL_RCLONE_BIN
    rclone_conf = Path(args.rclone_conf) if args.rclone_conf is not None else af3h.DEFAULT_LOCAL_RCLONE_CONF
    gpu_order = _resolve_md_gpu_fallback_order(args, strict_he=strict_he)
    binder_chains = parse_binder_chains_spec(getattr(args, "binder_chains", "B"))
    gdrive_cfg = af3h.resolve_gdrive_cache_settings(
        remote=args.gdrive_cache_remote,
        no_gdrive_cache=args.no_gdrive_cache,
        local_rclone_bin=rclone_bin,
        local_rclone_conf=rclone_conf,
    )
    wipe_py = build_remote_md_wipe_py()
    assert af3h.REMOTE_RCLONE_CONF in wipe_py and str(DEFAULT_CANONICAL_OPENMM_ENV) in wipe_py
    verify_py = build_openmm_cuda_verify_py()
    assert "Platform.getPlatformByName('CUDA')" in verify_py and "OPENMM_CUDA_OK" in verify_py

    dry_root = args.out_dir / f"dry_check_{args.shard_id}"
    dry_root.mkdir(parents=True, exist_ok=True)
    in_struct = args.input_struct
    if in_struct is None:
        in_struct = dry_root / "mock_input.cif"
        in_struct.write_text("data_mock\n#\n", encoding="utf-8")
    af3_json_p = getattr(args, "af3_json", None)
    pre_cov = verify_pre_md_glycan_integrity(
        in_struct,
        af3_json=af3_json_p,
        max_bond_A=2.2,
        bare_protein=bool(getattr(args, "bare_protein", False)),
    )

    stage_prefix = str(getattr(args, "stage_prefix", "wave15_complex"))
    if md_mode == "wave15_complex":
        stages = (stage_prefix,)
    else:
        stages = ("apo_glycan",) if args.apo_target_glycan_only else tuple(s.strip() for s in args.stages.split(",") if s.strip())
    chk_every_ns = resolve_wave15_checkpoint_cadence_ns(
        float(args.checkpoint_every_ns),
        wave15_production=(md_mode == "wave15_complex"),
    )
    job_cfg = {
        "md_mode": md_mode,
        "shard_id": str(args.shard_id),
        "stage_prefix": stage_prefix,
        "input_struct_name": in_struct.name,
        "af3_json_name": af3_json_p.name if (af3_json_p and af3_json_p.exists()) else None,
        "full_bare_name": args.full_bare_cif.name if (args.full_bare_cif and args.full_bare_cif.exists()) else None,
        "binder_chains": binder_chains,
        "target_chain": str(getattr(args, "target_chain", "A")),
        "pca_padding_nm": float(getattr(args, "pca_padding_nm", 1.0)),
        "track": args.track,
        "forcefield": args.forcefield,
        "backend": "openmm",
        "platform": "CUDA",
        "apo_target_glycan_only": bool(args.apo_target_glycan_only),
        "stages": list(stages),
        "duration_ns": float(args.duration_ns),
        "smoke_ps": args.smoke_ps,
        "checkpoint_every_ns": chk_every_ns,
        "resume_checkpoint": bool(args.resume_checkpoint),
        "early_stop": bool(getattr(args, "early_stop", True)),
        "early_stop_check_ns": float(getattr(args, "early_stop_check_ns", 5.0)),
        "bare_protein": bool(getattr(args, "bare_protein", False)),
        "protein_only_dcd": bool(getattr(args, "bare_protein", False)) if getattr(args, "protein_only_dcd", None) is None else bool(args.protein_only_dcd),
        "drive_checkpoint_remote": build_drive_md_checkpoint_remote(
            gdrive_cfg["remote"] if gdrive_cfg["enabled"] else None,
            str(args.shard_id),
            explicit_remote=getattr(args, "drive_checkpoint_remote", None),
        ),
        "velocity_seed": int(args.velocity_seed),
        "seed_alpha16_rotamer": str(args.seed_alpha16_rotamer),
        "n_clusters": int(args.n_clusters),
        "pre_md_glycan_check": pre_cov,
    }
    bmeta = build_colab_md_bundle(
        dry_root,
        shard_id=args.shard_id,
        input_struct=in_struct,
        job_cfg=job_cfg,
        full_bare_cif=args.full_bare_cif,
        af3_json=af3_json_p,
    )
    mm_cmd = build_openmm_micromamba_create_cmd(Path("/tmp/micromamba"))
    md_cmd = build_md_filter_cmd(
        env_py=DEFAULT_CANONICAL_OPENMM_ENV / "bin" / "python",
        md_script=Path("/content/colab_md/run_wave12_explicit_md_filter.py"),
        job_cfg=job_cfg,
        work_dir=Path("/content/colab_md"),
        out_dir=Path("/content/colab_md/out"),
        gdrive_cache_remote=gdrive_cfg["remote"] if gdrive_cfg["enabled"] else None,
    )
    return {
        "status": "COLAB_MD_WORKER_DRY_CHECK_PASS",
        "timestamp_utc": _utc_now(),
        "md_mode": md_mode,
        "strict_high_end_gpu": strict_he,
        "gpu_fallback_order": gpu_order,
        "binder_chains": binder_chains,
        "checkpoint_every_ns": chk_every_ns,
        "drive_checkpoint_remote": job_cfg["drive_checkpoint_remote"],
        "pre_md_glycan_check": pre_cov,
        "gdrive_cache_enabled": bool(gdrive_cfg["enabled"]),
        "gdrive_cache_remote": gdrive_cfg["remote"],
        "openmm_env_cache_name": OPENMM_ENV_CACHE_NAME,
        "remote_wipe_before_stop_verified": True,
        "cuda_platform_verify_wired": True,
        "micromamba_cmd_preview": mm_cmd,
        "md_filter_cmd_preview": md_cmd,
        "bundle": bmeta,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Workstream 1B: Multi-GPU Colab OpenMM CUDA MD Fleet Launcher & Remote Worker.")
    ap.add_argument("--dry-check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--remote-worker", action="store_true", help="Internal Colab VM execution mode.")
    ap.add_argument("--remote-wave15-md", action="store_true", help="Internal Colab OpenMM CUDA Wave 15 PCA complex MD entrypoint.")
    ap.add_argument("--local-md", action="store_true", help="Direct local/cloud OpenMM MD execution from --input-struct without Colab provisioning.")
    ap.add_argument("--bare-protein", action="store_true", help="Bare protein-protein mode (AMBER ff14SB + TIP3P + 150 mM NaCl, zero GLYCAM/glycan).")
    ap.add_argument("--protein-only-dcd", dest="protein_only_dcd", action="store_true", default=None, help="Write protein-only DCD trajectory (default ON when --bare-protein).")
    ap.add_argument("--platform", type=str, default="CUDA")
    ap.add_argument("--md-mode", choices=VALID_MD_MODES, default="wave12_filter")
    ap.add_argument("--wave15-production", action="store_true", help="Shortcut: strict H100/A100, wave15_complex PCA box, 2-5 ns Drive checkpointing.")
    ap.add_argument("--strict-high-end-gpu", action="store_true", help="Forbid fallback below H100/A100 (NEVER drops to T4/L4/G4).")
    ap.add_argument("--provision-max-attempts", type=int, default=120)
    ap.add_argument("--gpu-fallback-order", type=str, default=",".join(DEFAULT_GPU_FALLBACK_ORDER))
    ap.add_argument("--high-mem", action="store_true")
    ap.add_argument("--shard-id", type=str, default="md1")
    ap.add_argument("--stage-prefix", type=str, default="wave15_complex")
    ap.add_argument("--input-struct", type=Path, default=None)
    ap.add_argument("--af3-json", type=Path, default=None)
    ap.add_argument("--full-bare-cif", type=Path, default=None)
    ap.add_argument("--binder-chains", type=str, default="B", help="Single chain (`B`) or multi-chain (`B,C,D`).")
    ap.add_argument("--target-chain", type=str, default="A")
    ap.add_argument("--pca-padding-nm", type=float, default=1.0)
    ap.add_argument("--track", choices=md.VALID_TRACKS, default="track4_polar")
    ap.add_argument("--forcefield", choices=tuple(md.FORCEFIELD_PROFILES), default="amber_glycam_opc")
    ap.add_argument("--stages", type=str, default=",".join(md.FINALIST_MD_STAGES))
    ap.add_argument("--apo-target-glycan-only", action="store_true")
    ap.add_argument("--seed-alpha16-rotamer", choices=md.VALID_ALPHA16_ROTAMERS, default="native")
    ap.add_argument("--velocity-seed", type=int, default=101)
    ap.add_argument("--duration-ns", type=float, default=100.0)
    ap.add_argument("--smoke-ps", type=float, default=None)
    ap.add_argument("--checkpoint-every-ns", type=float, default=10.0)
    ap.add_argument("--resume-checkpoint", action="store_true")
    ap.add_argument("--early-stop", dest="early_stop", action="store_true", default=True, help="Enable automatic MD early-fail circuit breaker (default ON).")
    ap.add_argument("--no-early-stop", dest="early_stop", action="store_false", help="Disable automatic MD early-fail circuit breaker.")
    ap.add_argument("--early-stop-check-ns", type=float, default=5.0, help="Early-stop biophysical health check cadence (ns, default 5.0).")
    ap.add_argument("--drive-checkpoint-remote", type=str, default=None)
    ap.add_argument("--n-clusters", type=int, default=5)
    ap.add_argument("--poll-interval", type=float, default=120.0)
    ap.add_argument("--chunk-mb", type=int, default=af3h.DEFAULT_AF3_CHUNK_MB)
    ap.add_argument("--gdrive-cache-remote", type=str, default=af3h.DEFAULT_GDRIVE_CACHE_REMOTE)
    ap.add_argument("--no-gdrive-cache", action="store_true")
    ap.add_argument("--rclone-bin", type=Path, default=None)
    ap.add_argument("--rclone-conf", type=Path, default=None)
    ap.add_argument("--colab-bin", type=Path, default=af3h.DEFAULT_COLAB_BIN)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    # Remote-worker specific flags
    ap.add_argument("--job-config", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=Path("/content/colab_md"))
    ap.add_argument("--openmm-env-dir", type=Path, default=DEFAULT_CANONICAL_OPENMM_ENV)
    args = ap.parse_args()

    if args.remote_worker:
        if args.job_config is None:
            ap.error("--remote-worker requires --job-config")
        return run_remote_colab_md_worker(args)
    if args.remote_wave15_md:
        if args.job_config is None:
            ap.error("--remote-wave15-md requires --job-config")
        job_cfg = json.loads(args.job_config.read_text(encoding="utf-8"))
        gdrive_remote = (args.gdrive_cache_remote or "").strip() or None
        rc_bin = Path(args.rclone_bin) if args.rclone_bin is not None else Path(af3h.REMOTE_RCLONE_BIN)
        rc_conf = Path(args.rclone_conf) if args.rclone_conf is not None else Path(af3h.REMOTE_RCLONE_CONF)
        rep = run_wave15_complex_openmm_md(
            job_cfg=job_cfg,
            work_dir=args.work_dir,
            out_dir=args.out_dir,
            gdrive_cache_remote=gdrive_remote,
            rclone_bin=rc_bin,
            rclone_conf=rc_conf,
        )
        print(json.dumps(rep, indent=2))
        return EARLY_STOP_EXIT_CODE if rep.get("early_stopped") else 0
    if args.local_md:
        if args.input_struct is None or not args.input_struct.exists():
            ap.error("--local-md requires existing --input-struct")
        stage_dir = args.out_dir / "_work"
        in_dir = stage_dir / "inputs"
        in_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.input_struct, in_dir / args.input_struct.name)
        if args.af3_json is not None and args.af3_json.exists():
            shutil.copy2(args.af3_json, in_dir / args.af3_json.name)
        if args.full_bare_cif is not None and args.full_bare_cif.exists():
            shutil.copy2(args.full_bare_cif, in_dir / args.full_bare_cif.name)
        bare_flag = bool(args.bare_protein)
        prot_dcd = bare_flag if args.protein_only_dcd is None else bool(args.protein_only_dcd)
        job_cfg = {
            "md_mode": "wave15_complex",
            "shard_id": str(args.shard_id),
            "stage_prefix": str(args.stage_prefix),
            "input_struct_name": args.input_struct.name,
            "af3_json_name": args.af3_json.name if (args.af3_json and args.af3_json.exists()) else None,
            "full_bare_name": args.full_bare_cif.name if (args.full_bare_cif and args.full_bare_cif.exists()) else None,
            "binder_chains": parse_binder_chains_spec(args.binder_chains),
            "target_chain": str(args.target_chain),
            "pca_padding_nm": float(args.pca_padding_nm),
            "platform": str(args.platform),
            "duration_ns": float(args.duration_ns),
            "smoke_ps": args.smoke_ps,
            "checkpoint_every_ns": resolve_wave15_checkpoint_cadence_ns(float(args.checkpoint_every_ns), wave15_production=True),
            "resume_checkpoint": bool(args.resume_checkpoint),
            "early_stop": bool(args.early_stop),
            "early_stop_check_ns": float(args.early_stop_check_ns),
            "velocity_seed": int(args.velocity_seed),
            "bare_protein": bare_flag,
            "protein_only_dcd": prot_dcd,
        }
        (in_dir / "md_job_config.json").write_text(json.dumps(job_cfg, indent=2) + "\n", encoding="utf-8")
        rep = run_wave15_complex_openmm_md(
            job_cfg=job_cfg,
            work_dir=stage_dir,
            out_dir=args.out_dir,
            gdrive_cache_remote=None,
        )
        print(json.dumps(rep, indent=2))
        return EARLY_STOP_EXIT_CODE if rep.get("early_stopped") else 0
    if args.dry_check:
        print(json.dumps(run_dry_check(args), indent=2))
        return 0
    if args.run:
        print(json.dumps(run_colab_md_replica(args), indent=2))
        return 0
    ap.error("Specify --dry-check, --run, --remote-worker, or --remote-wave15-md")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
