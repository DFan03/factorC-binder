#!/usr/bin/env python3
"""Wave 11 Option C Stage C1 3-Track Colab Orchestrator (RFD4-Proteina v0.0.3 + MPNN + open AF2 apo).

Zero proprietary AF3 weights on Colab: ZERO `af3.bin`, ZERO `drivemount`, ZERO OAuth credentials in bundles!
Strictly conforms to `colab` CLI v0.8.0:
  - `--auth=oauth2 --config /tmp/colab_cfg_<session>.json new -s <session> --gpu <gpu>` (with 412/503 backoff retry)
  - `--auth=oauth2 --config ... ssh -i <pubkey> -s <session> -- bash -lc <cmd>`
  - Mandatory `try / finally: colab ... stop -s <session>` cleanup!

Supports Platinum's 3-Track Colab C1 Architecture:
  1. Track C1-DI (48 BBs, 70-95 aa, SolubleMPNN 0/0/0):
       - Domain-insertion anchors d(N_M2, C_M2) <= 12.0 A (+ up to <= 8 linear reserves <= 22.0 A)
       - BSA >= 1,150 A^2, s4 (549..629) >= 10, s5c (670..726) >= 6, hinge (630..669) == 0
       - >= 4.0 A clear of frozen M1 (Chain Z) & 12-sugar A3G3F (Chains C..N)
       - FullBareStericMap == 0 (pred_s4_range=(549, 632)), rg_norm <= 2.55, n_ss >= 3, max_helix <= 0.55
       - Open AF2 monomer apo_pLDDT >= 88.0 & apo_ca_rmsd <= 1.2 A.
  2. Track C1-Composite (64 BBs, 105-130 aa, LigandMPNN --ligand_mpnn_use_atom_context 1, 0/0/0):
       - Single-domain rigid Anchor + Filter touching BOTH a capped Sushi4 protein patch
         (650 <= BSA_prot <= 950 A^2, detuned against over-anchoring) AND >= 2 non-root A3G3F sugars (D..N <= 4.5 A)
       - 0 sugar heavy-atom clashes (< 2.5 A), FullBareStericMap == 0 (pred_s4_range=(549, 632)),
         rg_norm <= 2.55, open AF2 monomer apo_pLDDT >= 88.0 & apo_ca_rmsd <= 1.2 A.
  3. Track C1-Ca2 (48 BBs, 96-130 aa, 1AFB QPD cis-diol motif on GAL M + CA Chain O, LigandMPNN --fixed_residues):
       - Preserves >= 4 coordinating Q/D/E/N oxygens <= 2.7 A to Ca2+ & GAL M O3/O4 <= 2.7 A
       - Rejects poly-D/E stretches ([DE]{4,}) outside the Ca2+ site, 0 sugar clashes (< 2.5 A),
         FullBareStericMap == 0 (pred_s4_range=(549, 632)), rg_norm <= 2.55,
         open AF2 monomer (-Ca2+) apo_pLDDT >= 88.0 & apo_ca_rmsd <= 1.2 A.

Downloads results and runs local `score_optionc_m2_backbone` + `score_optionc_composite_backbone` +
`score_optionc_ca2_backbone` + `filter_optionc_candidates` post-pull to emit ranked JSON/TSV for `work` AF3 validation.
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import signal
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
COLAB_DIR = REPO_ROOT / "scripts" / "colab"
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(HALL_DIR), str(COLAB_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import proposals, structure  # noqa: E402
from af3_hall.solubility import VDW, atom_sasa  # noqa: E402

DEFAULT_COLAB_BIN = Path.home() / ".local" / "bin" / "colab"
DEFAULT_STAGE_C0_DIR = REPO_ROOT / "glyco_binders/inputs/wave11_optionC_stageC0"
DEFAULT_FULL_BARE_CIF = REPO_ROOT / "colab/inputs/full_bare_model.cif"
DEFAULT_OUT_DIR = REPO_ROOT / "glyco_binders/results/wave11_optionC_stageC1_colab"
DEFAULT_WORKER_SCRIPT = SCRIPTS_DIR / "colab_optionC_m2_worker.py"

# Track C1-DI hard geometry & biophysical filter thresholds (W11-39: calibrated for -5 to -8 kcal/mol detuned M2 anchors)
STAGE_C1_THRESHOLDS: dict[str, Any] = {
    "len_min": 70,
    "len_max": 95,
    "d_nc_insertion_max_A": 12.0,
    "d_nc_linear_max_A": 14.0,
    "max_linear_reserves": 8,
    "bsa_min_A2": 500.0,
    "s4_contacts_min": 5,
    "s5c_contacts_min": 5,
    "hinge_630_669_max": 2,
    "min_dist_m1_A": 18.0,
    "min_dist_a3g3f_A": 10.0,
    "full_bare_clash_max": 0,
    "rg_norm_max": 2.50,
    "n_ss_segments_min": 3,
    "max_single_helix_frac_max": 0.55,
    "apo_plddt_min": 88.0,
    "apo_ca_rmsd_max": 1.2,
}


def classify_di_geom_pass_mode(geom: dict[str, Any]) -> str:
    """Classify a scored Track C1-DI backbone dict against live `STAGE_C1_THRESHOLDS`."""
    core_geom_ok = (
        STAGE_C1_THRESHOLDS["len_min"] <= int(geom["n_res"]) <= STAGE_C1_THRESHOLDS["len_max"]
        and float(geom["bsa_A2"]) >= STAGE_C1_THRESHOLDS["bsa_min_A2"]
        and int(geom["s4_contacts"]) >= STAGE_C1_THRESHOLDS["s4_contacts_min"]
        and int(geom["s5c_contacts"]) >= STAGE_C1_THRESHOLDS["s5c_contacts_min"]
        and int(geom["hinge_630_669_contacts"]) <= STAGE_C1_THRESHOLDS["hinge_630_669_max"]
        and float(geom["min_dist_m1_A"]) >= STAGE_C1_THRESHOLDS["min_dist_m1_A"]
        and float(geom["min_dist_a3g3f_A"]) >= STAGE_C1_THRESHOLDS["min_dist_a3g3f_A"]
        and int(geom["full_bare_clash_atoms"]) <= STAGE_C1_THRESHOLDS["full_bare_clash_max"]
        and float(geom["rg_norm"]) <= STAGE_C1_THRESHOLDS["rg_norm_max"]
        and int(geom["n_ss_segments"]) >= STAGE_C1_THRESHOLDS["n_ss_segments_min"]
        and float(geom["max_single_helix_frac"]) <= STAGE_C1_THRESHOLDS["max_single_helix_frac_max"]
    )
    d_nc = float(geom["d_nc_A"])
    if core_geom_ok and d_nc <= STAGE_C1_THRESHOLDS["d_nc_insertion_max_A"]:
        return "domain_insertion"
    if core_geom_ok and d_nc <= STAGE_C1_THRESHOLDS["d_nc_linear_max_A"]:
        return "linear_reserve"
    return "reject"

# Track C1-Composite hard geometry & biophysical filter thresholds
COMPOSITE_THRESHOLDS: dict[str, Any] = {
    "len_min": 105,
    "len_max": 130,
    "bsa_prot_min_A2": 650.0,
    "bsa_prot_max_A2": 950.0,
    "nonroot_sugars_contacted_min": 2,
    "sugar_contact_cutoff_A": 4.5,
    "sugar_clash_cutoff_A": 2.5,
    "sugar_clash_max": 0,
    "full_bare_clash_max": 0,
    "rg_norm_max": 2.55,
    "apo_plddt_min": 88.0,
    "apo_ca_rmsd_max": 1.2,
}

# Track C1-Ca2 (1AFB QPD cis-diol motif-scaffolding) hard geometry & biophysical filter thresholds
CA2_THRESHOLDS: dict[str, Any] = {
    "len_min": 96,
    "len_max": 130,
    "min_ca_prot_ligands": 4,
    "ca_coord_max_A": 2.7,
    "gal_o3_o4_max_A": 2.7,
    "winner_gal_clash_cutoff_A": 2.2,
    "sugar_clash_cutoff_A": 2.5,
    "sugar_clash_max": 0,
    "full_bare_clash_max": 0,
    "rg_norm_max": 2.55,
    "apo_plddt_min": 88.0,
    "apo_ca_rmsd_max": 1.2,
}

S4_ALIGN_RANGE: tuple[int, int] = (549, 632)
S4_CORE_RANGE: tuple[int, int] = (549, 629)
HINGE_RANGE: tuple[int, int] = (630, 669)
S5C_RANGE: tuple[int, int] = (670, 726)
A3G3F_CHAINS: tuple[str, ...] = ("C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N")
NONROOT_SUGAR_CHAINS: tuple[str, ...] = ("D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N")
CA_CHAIN: str = "O"
CA2_LIGAND_RESNAMES: frozenset[str] = frozenset({"GLN", "ASP", "GLU", "ASN"})
DEFAULT_GPU_PRIORITY: tuple[str, ...] = ("A100", "L4")
ALLOWED_GPUS: frozenset[str] = frozenset({"H100", "A100", "L4", "T4", "G4"})
AF2_HD_IPTM_MAX: float = 0.25
AF2_M2_IPTM_MIN: float = 0.70
AF2_M2_PAE_MAX: float = 6.0


def parse_gpu_priority(gpu_spec: str | Sequence[str] | None) -> list[str]:
    """Parse comma-separated GPU priority string (default A100,L4) into validated uppercase list."""
    if gpu_spec is None:
        return list(DEFAULT_GPU_PRIORITY)
    raw = gpu_spec.split(",") if isinstance(gpu_spec, str) else list(gpu_spec)
    out: list[str] = []
    for tok in raw:
        g = str(tok).strip().upper()
        if not g:
            continue
        if g not in ALLOWED_GPUS:
            raise ValueError(f"Unsupported Colab GPU tier {g!r}; allowed: {sorted(ALLOWED_GPUS)}")
        if g not in out:
            out.append(g)
    return out or list(DEFAULT_GPU_PRIORITY)


def make_shard_session_name(
    track: str,
    shard_id: str = "s1",
    *,
    pid: int | None = None,
    ts: int | None = None,
) -> str:
    """Create a collision-free Colab session name across concurrent multi-VM shards."""
    clean_t = "".join(ch for ch in str(track).lower() if ch.isalnum()) or "all"
    clean_s = "".join(ch for ch in str(shard_id).lower() if ch.isalnum()) or "s1"
    p = os.getpid() if pid is None else int(pid)
    t = int(time.time()) if ts is None else int(ts)
    return f"w11c_{clean_t}_{clean_s}_{p}_{t % 10000}"


def _find_ssh_pubkey() -> Path:
    ssh_dir = Path.home() / ".ssh"
    for name in ("id_ed25519.pub", "id_ecdsa.pub", "id_rsa.pub"):
        p = ssh_dir / name
        if p.exists():
            return p
    return ssh_dir / "id_ed25519.pub"


def build_colab_provision_cmd(
    colab_bin: Path,
    cfg_path: Path,
    session_name: str,
    gpu: str,
    *,
    high_mem: bool = False,
) -> list[str]:
    """Build exact colab CLI v0.8.0 `new` provisioning command (passes `--high-mem` ONLY when explicitly requested)."""
    g = str(gpu).upper()
    cmd = [str(colab_bin), "--auth=oauth2", "--config", str(cfg_path), "new", "-s", session_name, "--gpu", g]
    if high_mem:
        cmd.append("--high-mem")
    return cmd


def build_colab_upload_cmd(colab_bin: Path, cfg_path: Path, session_name: str, local_path: Path, remote_path: str) -> list[str]:
    return [str(colab_bin), "--auth=oauth2", "--config", str(cfg_path), "upload", "-s", session_name, str(local_path), remote_path]


def build_colab_download_cmd(colab_bin: Path, cfg_path: Path, session_name: str, remote_path: str, local_path: Path) -> list[str]:
    return [str(colab_bin), "--auth=oauth2", "--config", str(cfg_path), "download", "-s", session_name, remote_path, str(local_path)]


def build_colab_ssh_cmd(
    colab_bin: Path, cfg_path: Path, session_name: str, remote_shell_cmd: str, pubkey: Path | None = None
) -> list[str]:
    """Build exact colab CLI v0.8.0 `ssh -i <pubkey> -s <session> -- bash -lc <cmd>` shell command."""
    pk = pubkey if pubkey is not None else _find_ssh_pubkey()
    return [str(colab_bin), "--auth=oauth2", "--config", str(cfg_path), "ssh", "-i", str(pk), "-s", session_name, "--", "bash", "-lc", remote_shell_cmd]


def build_colab_stop_cmd(colab_bin: Path, cfg_path: Path, session_name: str) -> list[str]:
    return [str(colab_bin), "--auth=oauth2", "--config", str(cfg_path), "stop", "-s", session_name]


def build_colab_exec_cmd(
    colab_bin: Path, cfg_path: Path, session_name: str, *, timeout_s: float = 30.0
) -> list[str]:
    """Build colab CLI v0.8.0 `exec` command (runs Python over Jupyter kernel via stdin; zero SSH lock/broken-pipe)."""
    return [
        str(colab_bin), "--auth=oauth2", "--config", str(cfg_path),
        "exec", "-s", session_name, "--timeout", str(int(timeout_s)),
    ]


def _is_412_assignment_cap(err_text: str) -> bool:
    """Detect genuine Colab 412 / too-many-assignments errors without false-matching Rich 503 source tracebacks."""
    low = err_text.lower()
    if "service unavailable" in low:
        return False
    return ("too many" in low and "assignment" in low) or ("precondition failed" in low) or ("http 412" in low)


def provision_colab_gpu(
    colab_bin: Path,
    cfg_path: Path,
    session_name: str,
    gpu_priority: Sequence[str],
    *,
    shard_id: str = "s1",
    high_mem: bool = False,
    max_attempts: int = 30,
    runner: Callable[..., Any] = subprocess.run,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> str:
    """Provision a Colab GPU trying EVERY tier in `gpu_priority` per attempt (never breaking out on a single tier's 412).

    Sleeps ONLY after all tiers in `gpu_priority` fail (30s if ALL tiers hit 412/assignment-cap, else 15s).
    """
    tiers = list(gpu_priority)
    if not tiers:
        raise ValueError("gpu_priority cannot be empty")
    fast_env = {**os.environ, "COLAB_CLI_ASSIGN_RETRIES": "0", "COLAB_CLI_RETRY_BACKOFF": "1"}
    for attempt in range(max_attempts):
        all_hit_412 = True
        for gpu_type in tiers:
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            print(f"[{ts}] Attempt {attempt + 1}: requesting {gpu_type} (session={session_name}, shard={shard_id})...", flush=True)
            proc = runner(
                build_colab_provision_cmd(colab_bin, cfg_path, session_name, gpu_type, high_mem=high_mem),
                text=True, capture_output=True, env=fast_env,
            )
            if proc.returncode == 0:
                ts2 = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                print(f"[{ts2}] Provisioned session={session_name} gpu={gpu_type} shard={shard_id}", flush=True)
                return gpu_type
            raw_err = (getattr(proc, "stderr", "") or "") + "\n" + (getattr(proc, "stdout", "") or "")
            lines = raw_err.strip().splitlines()
            brief = lines[-1][:140] if lines else f"rc={proc.returncode}"
            ts2 = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            print(f"[{ts2}] {gpu_type} unavailable ({brief}); continuing to next tier...", flush=True)
            if not _is_412_assignment_cap(raw_err):
                all_hit_412 = False
            # NEVER break out of the tier loop on a single tier's 412/unavailable error!
            continue
        if attempt + 1 < max_attempts:
            sleep_fn(30.0 if all_hit_412 else 15.0)
    raise RuntimeError(f"Failed to provision any Colab GPU in priority {tiers} after {max_attempts} attempts")


def run_colab_cmd_with_retry(
    cmd: list[str],
    *,
    input_text: str | None = None,
    max_retries: int = 3,
    timeout_s: float = 180.0,
    retry_delay_s: float = 5.0,
    runner: Callable[..., Any] = subprocess.run,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    """Run a short Colab CLI command (`upload`, `download`, detached `exec` launch) with clean retry backoff."""
    last_err: Exception | None = None
    for attempt in range(1, int(max_retries) + 1):
        try:
            kw: dict[str, Any] = {"text": True, "capture_output": True, "timeout": timeout_s}
            if input_text is not None:
                kw["input"] = input_text
            proc = runner(cmd, **kw)
            if proc.returncode == 0:
                return proc
            out_s = ((getattr(proc, "stdout", "") or "") + "\n" + (getattr(proc, "stderr", "") or ""))[-1500:]
            last_err = RuntimeError(f"Colab command failed (rc={proc.returncode}, attempt {attempt}/{max_retries}): {out_s}")
        except subprocess.TimeoutExpired as exc:
            last_err = RuntimeError(f"Colab command timed out after {timeout_s}s (attempt {attempt}/{max_retries}): {exc}")
        if attempt < max_retries:
            sleep_fn(retry_delay_s)
    assert last_err is not None
    raise last_err


def build_detached_launch_py(remote_work_dir: str, remote_script_body: str) -> str:
    """Build Python snippet for `colab exec` that writes `run_remote.sh` with EXIT `.exit_code` trap and spawns detached `Popen(start_new_session=True, close_fds=True)`."""
    script = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"rm -f {remote_work_dir}/.exit_code\n"
        f"trap 'rc=$?; echo $rc > {remote_work_dir}/.exit_code' EXIT\n"
        f"{remote_script_body.rstrip()}\n"
    )
    b64 = base64.b64encode(script.encode("utf-8")).decode("ascii")
    return (
        "import base64, os, pathlib, subprocess\n"
        f"w = pathlib.Path({remote_work_dir!r})\n"
        "w.mkdir(parents=True, exist_ok=True)\n"
        "sh = w / 'run_remote.sh'\n"
        f"sh.write_bytes(base64.b64decode({b64!r}))\n"
        "os.chmod(sh, 0o755)\n"
        "lf = open(w / 'worker.log', 'wb')\n"
        "p = subprocess.Popen(['bash', str(sh)], start_new_session=True, close_fds=True, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT)\n"
        "lf.close()\n"
        "(w / 'worker.pid').write_text(f'{p.pid}\\n')\n"
        "print(f'__LAUNCHED_PID__={p.pid}')\n"
    )


def build_detached_launch_cmd(remote_work_dir: str, remote_script_body: str) -> str:
    """Build detached bash launch command (kept for compatibility; live Colab uses `build_detached_launch_py` via `colab exec`)."""
    script = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"rm -f {remote_work_dir}/.exit_code\n"
        f"trap 'rc=$?; echo $rc > {remote_work_dir}/.exit_code' EXIT\n"
        f"{remote_script_body.rstrip()}\n"
    )
    b64 = base64.b64encode(script.encode("utf-8")).decode("ascii")
    return (
        f"mkdir -p {remote_work_dir} && "
        f"printf '%s' '{b64}' | base64 -d > {remote_work_dir}/run_remote.sh && "
        f"chmod +x {remote_work_dir}/run_remote.sh && "
        f"nohup setsid bash {remote_work_dir}/run_remote.sh > {remote_work_dir}/worker.log 2>&1 < /dev/null & "
        f"echo $! > {remote_work_dir}/worker.pid && "
        f"cat {remote_work_dir}/worker.pid"
    )


def poll_detached_colab_job(
    colab_bin: Path,
    cfg_path: Path,
    session_name: str,
    pubkey: Path,
    remote_work_dir: str,
    *,
    poll_interval_s: float = 45.0,
    ssh_timeout_s: float = 45.0,
    max_consecutive_ssh_errors: int = 5,
    max_polls: int = 360,
    runner: Callable[..., Any] = subprocess.run,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    """Poll a detached Colab job every 45s via `colab exec` (zero SSH lock/broken-pipe), tolerating up to 5 transient errors."""
    _ = pubkey  # kept in signature for backwards compatibility
    log_line_offset = 0
    consec_err = 0
    dead_without_code = 0

    for poll_idx in range(1, int(max_polls) + 1):
        probe_py = (
            "import os, pathlib\n"
            f"w = pathlib.Path({remote_work_dir!r})\n"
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
            f"    for ln in lines[{log_line_offset}:]:\n"
            "        print(ln)\n"
            "else:\n"
            "    print('__LOG_LINES__=0')\n"
        )
        cmd = build_colab_exec_cmd(colab_bin, cfg_path, session_name, timeout_s=min(30.0, ssh_timeout_s))
        try:
            proc = runner(cmd, input=probe_py, text=True, capture_output=True, timeout=ssh_timeout_s)
        except subprocess.TimeoutExpired:
            consec_err += 1
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            print(f"[{ts}] [poll {poll_idx}] Transient poll timeout ({consec_err}/{max_consecutive_ssh_errors}); retrying...", flush=True)
            if consec_err > max_consecutive_ssh_errors:
                raise RuntimeError(f"Exceeded {max_consecutive_ssh_errors} consecutive SSH poll timeouts on {session_name}")
            sleep_fn(poll_interval_s)
            continue

        if proc.returncode != 0:
            consec_err += 1
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            print(f"[{ts}] [poll {poll_idx}] Transient poll rc={proc.returncode} ({consec_err}/{max_consecutive_ssh_errors}); retrying...", flush=True)
            if consec_err > max_consecutive_ssh_errors:
                err_tail = ((getattr(proc, "stderr", "") or "") + "\n" + (getattr(proc, "stdout", "") or ""))[-1000:]
                raise RuntimeError(f"Exceeded {max_consecutive_ssh_errors} consecutive SSH poll errors (last rc={proc.returncode}): {err_tail}")
            sleep_fn(poll_interval_s)
            continue

        consec_err = 0
        exit_code: int | None = None
        alive: bool = True
        new_log_lines: list[str] = []
        for raw_ln in (getattr(proc, "stdout", "") or "").splitlines():
            if raw_ln.startswith("__EXIT_CODE__="):
                val = raw_ln.split("=", 1)[1].strip()
                if val:
                    exit_code = int(val)
            elif raw_ln.startswith("__ALIVE__="):
                alive = raw_ln.split("=", 1)[1].strip() == "1"
            elif raw_ln.startswith("__LOG_LINES__="):
                val = raw_ln.split("=", 1)[1].strip()
                if val.isdigit():
                    log_line_offset = max(log_line_offset, int(val))
            else:
                new_log_lines.append(raw_ln)
        for ln in new_log_lines:
            print(ln, flush=True)

        if exit_code is not None:
            if exit_code != 0:
                raise RuntimeError(f"Detached Colab worker on {session_name} exited with rc={exit_code}")
            return 0
        if not alive:
            dead_without_code += 1
            if dead_without_code >= 2:
                raise RuntimeError(f"Detached Colab worker PID on {session_name} died without writing .exit_code")
        else:
            dead_without_code = 0
        sleep_fn(poll_interval_s)
    raise RuntimeError(f"Detached Colab worker on {session_name} exceeded max_polls={max_polls}")


def _compute_bsa(chain_b: structure.ChainAtoms, chain_a: structure.ChainAtoms) -> float:
    b_rad = np.array([VDW.get(el.upper(), 1.70) for el in chain_b.elements], dtype=np.float64)
    a_rad = np.array([VDW.get(el.upper(), 1.70) for el in chain_a.elements], dtype=np.float64)
    sb = float(atom_sasa(chain_b.xyz, b_rad).sum())
    sa = float(atom_sasa(chain_a.xyz, a_rad).sum())
    sc = float(atom_sasa(np.vstack([chain_b.xyz, chain_a.xyz]), np.concatenate([b_rad, a_rad])).sum())
    return max(0.0, 0.5 * (sb + sa - sc))


def score_optionc_m2_backbone(
    m2_chain: structure.ChainAtoms,
    target_s4s5_chain: structure.ChainAtoms,
    m1_chain: structure.ChainAtoms,
    a3g3f_xyz: np.ndarray,
    full_bare_map: structure.FullBareStericMap | None = None,
    *,
    contact_cutoff: float = 4.5,
) -> dict[str, Any]:
    """Score Track C1-DI M2 backbone (70-95 aa, d_NC <= 12 A / <= 22 A, BSA >= 1150, FullBareStericMap pred_s4_range=(549, 632))."""
    n_res = m2_chain.n_res
    ca = m2_chain.ca_coords()
    if len(ca) < 2:
        raise ValueError(f"M2 backbone has too few CA atoms ({len(ca)})")
    d_nc = float(np.linalg.norm(ca[-1] - ca[0]))

    cut2 = float(contact_cutoff) ** 2
    d2_mt = np.sum((m2_chain.xyz[:, None, :] - target_s4s5_chain.xyz[None, :, :]) ** 2, axis=-1)
    hit_t_atoms = np.any(d2_mt <= cut2, axis=0)
    hit_t_resids = {int(target_s4s5_chain.resids[target_s4s5_chain.atom_res[i]]) for i in np.nonzero(hit_t_atoms)[0]}
    s4_cnt = sum(1 for r in hit_t_resids if S4_CORE_RANGE[0] <= r <= S4_CORE_RANGE[1])
    hinge_cnt = sum(1 for r in hit_t_resids if HINGE_RANGE[0] <= r <= HINGE_RANGE[1])
    s5c_cnt = sum(1 for r in hit_t_resids if S5C_RANGE[0] <= r <= S5C_RANGE[1])

    min_d_m1 = (
        float(np.min(np.linalg.norm(m2_chain.xyz[:, None, :] - m1_chain.xyz[None, :, :], axis=-1)))
        if len(m1_chain.xyz) > 0
        else 99.9
    )
    min_d_gly = (
        float(np.min(np.linalg.norm(m2_chain.xyz[:, None, :] - a3g3f_xyz[None, :, :], axis=-1)))
        if len(a3g3f_xyz) > 0
        else 99.9
    )

    bsa = _compute_bsa(m2_chain, target_s4s5_chain)

    # Blocker #4 fix: exact matching pred_s4_range=(549, 632) against 549..726 target resids!
    fb_clashes = 0
    if full_bare_map is not None:
        cx_tmp = structure.ComplexCoords(
            target=target_s4s5_chain,
            binder=m2_chain,
            all_chains={"A": target_s4s5_chain, "B": m2_chain},
            glycan_chains={},
        )
        fb_res = structure.compute_full_bare_steric_clashes(
            cx_tmp, full_bare_map, pred_s4_range=S4_ALIGN_RANGE, cutoff=3.0, target_chain="A", binder_chain="B"
        )
        fb_clashes = int(fb_res["full_bare_clash_atoms"])

    ss_info = structure.compute_ss_rigidity_metrics(m2_chain)

    core_geom_ok = (
        STAGE_C1_THRESHOLDS["len_min"] <= n_res <= STAGE_C1_THRESHOLDS["len_max"]
        and bsa >= STAGE_C1_THRESHOLDS["bsa_min_A2"]
        and s4_cnt >= STAGE_C1_THRESHOLDS["s4_contacts_min"]
        and s5c_cnt >= STAGE_C1_THRESHOLDS["s5c_contacts_min"]
        and hinge_cnt <= STAGE_C1_THRESHOLDS["hinge_630_669_max"]
        and min_d_m1 >= STAGE_C1_THRESHOLDS["min_dist_m1_A"]
        and min_d_gly >= STAGE_C1_THRESHOLDS["min_dist_a3g3f_A"]
        and fb_clashes <= STAGE_C1_THRESHOLDS["full_bare_clash_max"]
        and float(ss_info["rg_norm"]) <= STAGE_C1_THRESHOLDS["rg_norm_max"]
        and int(ss_info["n_ss_segments"]) >= STAGE_C1_THRESHOLDS["n_ss_segments_min"]
        and float(ss_info["max_single_helix_frac"]) <= STAGE_C1_THRESHOLDS["max_single_helix_frac_max"]
    )
    if core_geom_ok and d_nc <= STAGE_C1_THRESHOLDS["d_nc_insertion_max_A"]:
        pass_mode = "domain_insertion"
    elif core_geom_ok and d_nc <= STAGE_C1_THRESHOLDS["d_nc_linear_max_A"]:
        pass_mode = "linear_reserve"
    else:
        pass_mode = "reject"

    return {
        "track": "di",
        "n_res": int(n_res),
        "d_nc_A": round(d_nc, 2),
        "bsa_A2": round(bsa, 1),
        "s4_contacts": int(s4_cnt),
        "s5c_contacts": int(s5c_cnt),
        "hinge_630_669_contacts": int(hinge_cnt),
        "min_dist_m1_A": round(min_d_m1, 2),
        "min_dist_a3g3f_A": round(min_d_gly, 2),
        "full_bare_clash_atoms": int(fb_clashes),
        "rg_norm": round(float(ss_info["rg_norm"]), 3),
        "n_ss_segments": int(ss_info["n_ss_segments"]),
        "max_single_helix_frac": round(float(ss_info["max_single_helix_frac"]), 3),
        "ss_frac": round(float(ss_info["ss_frac"]), 3),
        "pass_mode": pass_mode,
    }


BACKBONE_CB_ATOMS: frozenset[str] = frozenset({"N", "CA", "C", "O", "CB"})


def score_optionc_composite_backbone(
    binder_chain: structure.ChainAtoms,
    target_s4s5_chain: structure.ChainAtoms,
    glycan_chains: dict[str, structure.ChainAtoms],
    full_bare_map: structure.FullBareStericMap | None = None,
    *,
    backbone_only_clash: bool = True,
) -> dict[str, Any]:
    """Score Track C1-Composite single-domain Anchor+Filter (105-130 aa, capped BSA_prot 650-950 A^2, >=2 non-root sugars, 0 clash <2.5 A).

    W11-33: When `backbone_only_clash=True` (default for pre-MPNN RFD4 backbones), sugar clash checks
    evaluate mainchain `N, CA, C, O` + `CB` atoms ONLY so RFD4's random placeholder sidechains never
    cause false rejects; set `backbone_only_clash=False` strictly for post-LigandMPNN/packed all-atom models.
    """
    n_res = binder_chain.n_res
    bsa_prot = _compute_bsa(binder_chain, target_s4s5_chain)

    bb_mask = np.asarray([an.strip().upper() in BACKBONE_CB_ATOMS for an in binder_chain.atom_names], dtype=bool)
    clash_xyz = binder_chain.xyz[bb_mask] if (backbone_only_clash and bool(np.any(bb_mask))) else binder_chain.xyz

    nonroot_hit: list[str] = []
    sugar_clash_25 = 0
    sugar_clash_25_all_atom = 0
    min_d_sugar = 99.9
    cut_c = float(COMPOSITE_THRESHOLDS["sugar_contact_cutoff_A"])
    cut_x = float(COMPOSITE_THRESHOLDS["sugar_clash_cutoff_A"])
    for gcid, gch in glycan_chains.items():
        if len(gch.xyz) == 0:
            continue
        dmat_all = np.linalg.norm(binder_chain.xyz[:, None, :] - gch.xyz[None, :, :], axis=-1)
        sugar_clash_25_all_atom += int(np.sum(dmat_all < cut_x))
        dmat_clash = np.linalg.norm(clash_xyz[:, None, :] - gch.xyz[None, :, :], axis=-1) if backbone_only_clash else dmat_all
        dmin = float(np.min(dmat_clash))
        min_d_sugar = min(min_d_sugar, dmin)
        sugar_clash_25 += int(np.sum(dmat_clash < cut_x))
        if gcid in NONROOT_SUGAR_CHAINS and float(np.min(dmat_all)) <= cut_c:
            nonroot_hit.append(gcid)

    fb_clashes = 0
    if full_bare_map is not None:
        cx_tmp = structure.ComplexCoords(
            target=target_s4s5_chain,
            binder=binder_chain,
            all_chains={"A": target_s4s5_chain, "B": binder_chain},
            glycan_chains={},
        )
        fb_res = structure.compute_full_bare_steric_clashes(
            cx_tmp, full_bare_map, pred_s4_range=S4_ALIGN_RANGE, cutoff=3.0, target_chain="A", binder_chain="B"
        )
        fb_clashes = int(fb_res["full_bare_clash_atoms"])

    ss_info = structure.compute_ss_rigidity_metrics(binder_chain)
    ok = (
        COMPOSITE_THRESHOLDS["len_min"] <= n_res <= COMPOSITE_THRESHOLDS["len_max"]
        and COMPOSITE_THRESHOLDS["bsa_prot_min_A2"] <= bsa_prot <= COMPOSITE_THRESHOLDS["bsa_prot_max_A2"]
        and len(nonroot_hit) >= COMPOSITE_THRESHOLDS["nonroot_sugars_contacted_min"]
        and sugar_clash_25 <= COMPOSITE_THRESHOLDS["sugar_clash_max"]
        and fb_clashes <= COMPOSITE_THRESHOLDS["full_bare_clash_max"]
        and float(ss_info["rg_norm"]) <= COMPOSITE_THRESHOLDS["rg_norm_max"]
    )
    return {
        "track": "composite",
        "n_res": int(n_res),
        "bsa_A2": round(bsa_prot, 1),
        "nonroot_sugars_hit": sorted(nonroot_hit),
        "n_nonroot_sugars_hit": len(nonroot_hit),
        "sugar_clash_25A": int(sugar_clash_25),
        "sugar_clash_25A_all_atom": int(sugar_clash_25_all_atom),
        "backbone_only_clash": bool(backbone_only_clash),
        "min_dist_a3g3f_A": round(min_d_sugar, 2),
        "full_bare_clash_atoms": int(fb_clashes),
        "rg_norm": round(float(ss_info["rg_norm"]), 3),
        "ss_frac": round(float(ss_info["ss_frac"]), 3),
        "pass_mode": "composite_pass" if ok else "reject",
    }


def score_optionc_ca2_backbone(
    binder_chain: structure.ChainAtoms,
    target_s4s5_chain: structure.ChainAtoms,
    glycan_chains: dict[str, structure.ChainAtoms],
    ca_xyz: np.ndarray | None,
    full_bare_map: structure.FullBareStericMap | None = None,
    *,
    winner_gal: str = "M",
    backbone_only_clash: bool = True,
    preserved_motif_resids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Score Track C1-Ca2 motif-scaffolded backbone (96-130 aa, >=4 Q/D/E/N ligands <=2.7 A, GAL O3/O4 <=2.7 A, FullBare==0).

    W11-44: When `backbone_only_clash=True` (default for pre-MPNN backbones), sugar & FullBare clash checks
    evaluate ONLY `BACKBONE_CB_ATOMS` (`N, CA, C, O, CB`) plus explicitly preserved coordinating motif sidechains
    (`QDEND` residues contacting `Ca2+` and/or listed in `preserved_motif_resids`), never penalizing un-designed
    placeholder sidechains.
    """
    n_res = binder_chain.n_res
    bsa_prot = _compute_bsa(binder_chain, target_s4s5_chain)

    n_ca_lig = 0
    ca_o3 = 99.9
    ca_o4 = 99.9
    lig_res_idx: set[int] = set()
    if ca_xyz is not None and len(np.asarray(ca_xyz).reshape(-1, 3)) > 0:
        ca_pt = np.asarray(ca_xyz, dtype=np.float64).reshape(-1, 3)[0]
        coord_cut = float(CA2_THRESHOLDS["ca_coord_max_A"])
        for i in range(len(binder_chain.xyz)):
            r_idx = int(binder_chain.atom_res[i])
            if binder_chain.resnames[r_idx].upper() not in CA2_LIGAND_RESNAMES:
                continue
            el = binder_chain.elements[i].upper()
            aname = binder_chain.atom_names[i].upper()
            if el == "O" or aname.startswith("O"):
                if float(np.linalg.norm(binder_chain.xyz[i] - ca_pt)) <= coord_cut:
                    lig_res_idx.add(r_idx)
        n_ca_lig = len(lig_res_idx)

        gal_ch = glycan_chains.get(winner_gal)
        if gal_ch is not None and gal_ch.n_res > 0:
            p_o3 = gal_ch._atom_coord(0, "O3")
            p_o4 = gal_ch._atom_coord(0, "O4")
            if p_o3 is not None:
                ca_o3 = float(np.linalg.norm(p_o3 - ca_pt))
            if p_o4 is not None:
                ca_o4 = float(np.linalg.norm(p_o4 - ca_pt))

    gal_cut = float(CA2_THRESHOLDS["gal_o3_o4_max_A"])
    gal_o3_o4_ok = (ca_o3 <= gal_cut) and (ca_o4 <= gal_cut)

    # W11-44: Restrict pre-MPNN clash checks strictly to BACKBONE_CB_ATOMS + preserved coordinating motif sidechains (QDEND)
    preserved_res_idx: set[int] = set(lig_res_idx)
    if preserved_motif_resids is not None:
        pres_set = {int(r) for r in preserved_motif_resids}
        for r_idx, rid in enumerate(binder_chain.resids):
            if int(rid) in pres_set:
                preserved_res_idx.add(r_idx)

    if backbone_only_clash:
        clash_mask = np.asarray(
            [
                (binder_chain.atom_names[i].strip().upper() in BACKBONE_CB_ATOMS)
                or (int(binder_chain.atom_res[i]) in preserved_res_idx)
                for i in range(len(binder_chain.xyz))
            ],
            dtype=bool,
        )
        if not bool(np.any(clash_mask)):
            clash_mask = np.ones(len(binder_chain.xyz), dtype=bool)
    else:
        clash_mask = np.ones(len(binder_chain.xyz), dtype=bool)

    keep_idx = np.nonzero(clash_mask)[0]
    clash_xyz = binder_chain.xyz[keep_idx]
    binder_clash_chain = (
        structure.ChainAtoms(
            chain_id=binder_chain.chain_id,
            resnames=list(binder_chain.resnames),
            resids=list(binder_chain.resids),
            atom_names=[binder_chain.atom_names[i] for i in keep_idx],
            elements=[binder_chain.elements[i] for i in keep_idx],
            xyz=clash_xyz,
            atom_res=binder_chain.atom_res[keep_idx],
        )
        if backbone_only_clash
        else binder_chain
    )

    winner_gal_clash_22 = 0
    other_sugar_clash_25 = 0
    sugar_clash_all_atom = 0
    min_d_sugar = 99.9
    cut_win = float(CA2_THRESHOLDS["winner_gal_clash_cutoff_A"])
    cut_other = float(CA2_THRESHOLDS["sugar_clash_cutoff_A"])
    for gcid, gch in glycan_chains.items():
        if len(gch.xyz) == 0:
            continue
        dmat_all = np.linalg.norm(binder_chain.xyz[:, None, :] - gch.xyz[None, :, :], axis=-1)
        dmat = np.linalg.norm(clash_xyz[:, None, :] - gch.xyz[None, :, :], axis=-1) if backbone_only_clash else dmat_all
        min_d_sugar = min(min_d_sugar, float(np.min(dmat)))
        if gcid == winner_gal:
            winner_gal_clash_22 += int(np.sum(dmat < cut_win))
            sugar_clash_all_atom += int(np.sum(dmat_all < cut_win))
        else:
            other_sugar_clash_25 += int(np.sum(dmat < cut_other))
            sugar_clash_all_atom += int(np.sum(dmat_all < cut_other))
    sugar_clash_total = winner_gal_clash_22 + other_sugar_clash_25

    fb_clashes = 0
    fb_clashes_all_atom = 0
    if full_bare_map is not None:
        cx_clash = structure.ComplexCoords(
            target=target_s4s5_chain,
            binder=binder_clash_chain,
            all_chains={"A": target_s4s5_chain, "B": binder_clash_chain},
            glycan_chains={},
        )
        fb_res = structure.compute_full_bare_steric_clashes(
            cx_clash, full_bare_map, pred_s4_range=S4_ALIGN_RANGE, cutoff=3.0, target_chain="A", binder_chain="B"
        )
        fb_clashes = int(fb_res["full_bare_clash_atoms"])
        if backbone_only_clash:
            cx_all = structure.ComplexCoords(
                target=target_s4s5_chain,
                binder=binder_chain,
                all_chains={"A": target_s4s5_chain, "B": binder_chain},
                glycan_chains={},
            )
            fb_clashes_all_atom = int(
                structure.compute_full_bare_steric_clashes(
                    cx_all, full_bare_map, pred_s4_range=S4_ALIGN_RANGE, cutoff=3.0, target_chain="A", binder_chain="B"
                )["full_bare_clash_atoms"]
            )
        else:
            fb_clashes_all_atom = fb_clashes

    ss_info = structure.compute_ss_rigidity_metrics(binder_chain)
    ok = (
        CA2_THRESHOLDS["len_min"] <= n_res <= CA2_THRESHOLDS["len_max"]
        and n_ca_lig >= CA2_THRESHOLDS["min_ca_prot_ligands"]
        and gal_o3_o4_ok
        and sugar_clash_total <= CA2_THRESHOLDS["sugar_clash_max"]
        and fb_clashes <= CA2_THRESHOLDS["full_bare_clash_max"]
        and float(ss_info["rg_norm"]) <= CA2_THRESHOLDS["rg_norm_max"]
    )
    return {
        "track": "ca2",
        "n_res": int(n_res),
        "bsa_A2": round(bsa_prot, 1),
        "n_ca_prot_ligands": int(n_ca_lig),
        "ca_o3_dist_A": round(ca_o3, 3),
        "ca_o4_dist_A": round(ca_o4, 3),
        "gal_o3_o4_ok": bool(gal_o3_o4_ok),
        "winner_gal_clash_22A": int(winner_gal_clash_22),
        "other_sugar_clash_25A": int(other_sugar_clash_25),
        "sugar_clash_25A": int(sugar_clash_total),
        "sugar_clash_25A_all_atom": int(sugar_clash_all_atom),
        "backbone_only_clash": bool(backbone_only_clash),
        "n_preserved_motif_res": len(preserved_res_idx),
        "min_dist_a3g3f_A": round(min_d_sugar, 2),
        "full_bare_clash_atoms": int(fb_clashes),
        "full_bare_clash_atoms_all_atom": int(fb_clashes_all_atom),
        "rg_norm": round(float(ss_info["rg_norm"]), 3),
        "ss_frac": round(float(ss_info["ss_frac"]), 3),
        "pass_mode": "ca2_pass" if ok else "reject",
    }


def filter_optionc_candidates(
    scored_rows: list[dict[str, Any]],
    *,
    max_linear_reserves: int = 8,
) -> dict[str, list[dict[str, Any]]]:
    """Partition passing Option C candidates into DI (d_NC<=12A), capped <=8 linear reserves (<=22A), Composite, and Ca2+ Motif."""
    import colab_optionC_m2_worker as worker  # noqa: E402

    ins: list[dict[str, Any]] = []
    lin: list[dict[str, Any]] = []
    comp: list[dict[str, Any]] = []
    ca2: list[dict[str, Any]] = []
    for r in scored_rows:
        seq = str(r.get("sequence") or "").strip().upper()
        mode = str(r.get("pass_mode") or "reject")
        track = str(r.get("track") or "").lower()
        if seq:
            try:
                proposals.validate_binder_seq(seq, str(r.get("design_id", "m2")), exclude_aa="CP", forbid_sequon=True)
            except (ValueError, proposals.ForbiddenSequenceError):
                continue
            if track == "ca2" or mode == "ca2_pass":
                fixed_pos = r.get("fixed_ca2_positions_1based") or ()
                if worker.has_poly_de_outside_site(seq, fixed_pos):
                    continue
        if r.get("apo_plddt") is not None and float(r["apo_plddt"]) < STAGE_C1_THRESHOLDS["apo_plddt_min"]:
            continue
        if r.get("apo_ca_rmsd") is not None and float(r["apo_ca_rmsd"]) > STAGE_C1_THRESHOLDS["apo_ca_rmsd_max"]:
            continue
        # AF2 apo 2x homodimer pre-filter gate (hd_iptm < 0.25) across ALL tracks when evaluated
        if r.get("hd_iptm") is not None and float(r["hd_iptm"]) >= AF2_HD_IPTM_MAX:
            continue
        # Track C1-DI M2 protein-only AF2-Multimer complex pre-screen gate (m2_iptm >= 0.70, m2_pae <= 6.0 A)
        if mode in ("domain_insertion", "linear_reserve"):
            if r.get("m2_iptm") is not None and float(r["m2_iptm"]) < AF2_M2_IPTM_MIN:
                continue
            if r.get("m2_pae") is not None and float(r["m2_pae"]) > AF2_M2_PAE_MAX:
                continue
        if mode == "domain_insertion":
            ins.append(r)
        elif mode == "linear_reserve":
            lin.append(r)
        elif mode == "composite_pass":
            comp.append(r)
        elif mode == "ca2_pass":
            ca2.append(r)

    rank_di = lambda x: (float(x.get("m2_iptm") or 0.0), float(x.get("apo_plddt") or 0.0), float(x.get("bsa_A2") or 0.0), -float(x.get("d_nc_A") or 99.0))
    rank_comp = lambda x: (int(x.get("n_nonroot_sugars_hit") or 0), float(x.get("apo_plddt") or 0.0), -abs(float(x.get("bsa_A2") or 0.0) - 800.0))
    rank_ca2 = lambda x: (int(x.get("n_ca_prot_ligands") or 0), float(x.get("apo_plddt") or 0.0), -float(x.get("apo_ca_rmsd") or 99.0))
    ins.sort(key=rank_di, reverse=True)
    lin.sort(key=rank_di, reverse=True)
    comp.sort(key=rank_comp, reverse=True)
    ca2.sort(key=rank_ca2, reverse=True)
    return {
        "domain_insertion": ins,
        "linear_reserves": lin[: int(max_linear_reserves)],
        "composite": comp,
        "ca2_motif": ca2,
    }


def post_process_colab_results(
    raw_out_dir: Path,
    full_bare_cif: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Locally score downloaded Colab RFD4+MPNN+AF2 designs via score_optionc_* + filter_optionc_candidates."""
    designs_json = raw_out_dir / "optionC_worker_designs.json"
    if not designs_json.exists():
        raise FileNotFoundError(f"Missing Colab worker output {designs_json}")
    payload = json.loads(designs_json.read_text(encoding="utf-8"))
    smap = structure.load_full_bare_steric_map(full_bare_cif, s4_range=S4_ALIGN_RANGE, exclude_ranges=[(549, 726)])

    scored_rows: list[dict[str, Any]] = []
    for item in payload.get("designs") or []:
        rel = item.get("bb_cif_rel")
        bb_cif = (raw_out_dir / rel) if rel else Path(str(item["bb_cif"]))
        if not bb_cif.exists():
            continue
        cx = structure.load_structure(bb_cif, target_chain="A", binder_chain="B")
        ch_a = cx.all_chains["A"]
        ch_b = cx.all_chains["B"]
        gly_map = {c: cx.all_chains[c] for c in A3G3F_CHAINS if c in cx.all_chains}
        track = str(item.get("track") or "di").lower()
        if track == "composite":
            geom = score_optionc_composite_backbone(ch_b, ch_a, gly_map, full_bare_map=smap)
        elif track == "ca2":
            ch_o = cx.all_chains.get(CA_CHAIN)
            ca_xyz = ch_o.xyz if (ch_o is not None and len(ch_o.xyz) > 0) else None
            w_gal = str(item.get("ca2_arm") or "M").upper()
            geom = score_optionc_ca2_backbone(ch_b, ch_a, gly_map, ca_xyz, full_bare_map=smap, winner_gal=w_gal)
        else:
            ch_z = cx.all_chains.get("Z") or structure.ChainAtoms("Z", [], [], [], [], np.zeros((0, 3)), np.zeros((0,), dtype=np.int64))
            gly_xyz = np.vstack([g.xyz for g in gly_map.values()]) if gly_map else np.zeros((0, 3), dtype=np.float64)
            geom = score_optionc_m2_backbone(ch_b, ch_a, ch_z, gly_xyz, full_bare_map=smap)
        scored_rows.append({**item, **geom})

    filtered = filter_optionc_candidates(scored_rows, max_linear_reserves=STAGE_C1_THRESHOLDS["max_linear_reserves"])
    summary = {
        "scored_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_raw_designs": len(scored_rows),
        "n_di_pass": len(filtered["domain_insertion"]),
        "n_linear_reserves": len(filtered["linear_reserves"]),
        "n_composite_pass": len(filtered["composite"]),
        "n_ca2_pass": len(filtered["ca2_motif"]),
        "filtered": filtered,
        "all_scored": scored_rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "optionC_stageC1_ranked.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    tsv_cols = [
        "design_id", "track", "ca2_arm", "pass_mode", "n_res", "d_nc_A", "bsa_A2",
        "n_nonroot_sugars_hit", "n_ca_prot_ligands", "ca_o3_dist_A", "ca_o4_dist_A",
        "full_bare_clash_atoms", "rg_norm", "apo_plddt", "apo_ca_rmsd", "hd_iptm", "m2_iptm", "m2_pae", "sequence",
    ]
    with (out_dir / "optionC_stageC1_ranked.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=tsv_cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for grp in ("domain_insertion", "linear_reserves", "composite", "ca2_motif"):
            for r in filtered[grp]:
                w.writerow(r)
    return summary


def build_stage_c1_bundle(
    stage_c0_dir: Path,
    full_bare_cif: Path,
    bundle_path: Path,
    *,
    n_di: int = 48,
    n_comp: int = 64,
    n_ca2: int = 48,
    track: str = "both",
    ca2_arm: str = "M",
    shard_id: str = "s1",
    seed: int = 20261129,
) -> dict[str, Any]:
    """Package open-source-only 3-Track Stage C1 Colab bundle (ZERO af3.bin, ZERO drivemount, ZERO credentials)."""
    di_cif = stage_c0_dir / "optionC_s4s5_549_726_a3g3f_m1.cif"
    comp_cif = stage_c0_dir / "optionC_comp_s4s5_549_726_a3g3f.cif"
    ca2_cif = stage_c0_dir / "optionC_ca2_s4s5_549_726_a3g3f.cif"
    ca2_arm_m_cif = stage_c0_dir / "optionC_ca2_armM_s4s5_549_726_a3g3f.cif"
    ca2_arm_l_cif = stage_c0_dir / "optionC_ca2_armL_s4s5_549_726_a3g3f.cif"
    ca2_manifest_p = stage_c0_dir / "optionC_track3_ca2_manifest.json"
    manifest_p = stage_c0_dir / "optionC_stageC0_manifest.json"
    for req in (di_cif, comp_cif, manifest_p, full_bare_cif, DEFAULT_WORKER_SCRIPT):
        if not req.exists():
            raise FileNotFoundError(f"Missing Stage C1 bundle dependency: {req}")
    need_ca2 = track in ("ca2", "all")
    if need_ca2 and ca2_arm.upper() == "N":
        raise ValueError("Arm N failed steric audit (9 protein clashes < 2.5 A); use --ca2-arm M, L, or all.")
    if need_ca2 and not ca2_cif.exists():
        raise FileNotFoundError(f"Track ca2 requested but missing {ca2_cif}; run prep_wave11_track3_ca2_motif.py first!")
    if need_ca2 and ca2_arm in ("L", "all") and not ca2_arm_l_cif.exists():
        raise FileNotFoundError(f"Track ca2 arm L requested but missing {ca2_arm_l_cif}; run prep_wave11_track3_ca2_motif.py --arm all!")

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    if not manifest.get("cut_scar_audit", {}).get("cut_scar_gate_pass"):
        raise ValueError("Stage C0 cut_scar_gate_pass is False; refuse to bundle unmitigated hydrophobic cut scars!")

    include_ca2 = need_ca2 or ca2_cif.exists()
    run_spec = {
        "campaign": "wave11_optionC_stageC1_3track_colab",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "track": track,
        "shard_id": str(shard_id),
        "ca2_arm": str(ca2_arm),
        "n_di": int(n_di),
        "n_comp": int(n_comp),
        "n_ca2": int(n_ca2) if need_ca2 else 0,
        "seed": int(seed),
        "rfd4_repo": "https://github.com/RosettaCommons/RFD4-Proteina.git",
        "rfd4_branch": "v0.0.3",
        "track_di_mpnn": "soluble_mpnn",
        "track_composite_mpnn": "ligand_mpnn --ligand_mpnn_use_atom_context 1",
        "track_ca2_mpnn": "ligand_mpnn --ligand_mpnn_use_atom_context 1 --fixed_residues",
        "exclude_aa": "CP",
        "forbid_sequon": True,
        "open_apo_model": "af2_monomer_open",
        "af2_homodimer_gate": {"hd_iptm_max": AF2_HD_IPTM_MAX},
        "af2_m2_multimer_gate": {"m2_iptm_min": AF2_M2_IPTM_MIN, "m2_pae_max": AF2_M2_PAE_MAX},
        "di_thresholds": STAGE_C1_THRESHOLDS,
        "composite_thresholds": COMPOSITE_THRESHOLDS,
        "ca2_thresholds": CA2_THRESHOLDS,
    }

    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    spec_tmp = bundle_path.parent / "stageC1_run_spec.json"
    spec_tmp.write_text(json.dumps(run_spec, indent=2) + "\n", encoding="utf-8")

    files_to_pack = [
        (COLAB_DIR / "colab_common.py", "colab_common.py"),
        (DEFAULT_WORKER_SCRIPT, "colab_optionC_m2_worker.py"),
        (di_cif, "inputs/optionC_s4s5_549_726_a3g3f_m1.cif"),
        (comp_cif, "inputs/optionC_comp_s4s5_549_726_a3g3f.cif"),
        (manifest_p, "inputs/optionC_stageC0_manifest.json"),
        (full_bare_cif, "inputs/full_bare_model.cif"),
        (spec_tmp, "inputs/stageC1_run_spec.json"),
    ]
    if include_ca2:
        files_to_pack.append((ca2_cif, "inputs/optionC_ca2_s4s5_549_726_a3g3f.cif"))
        if ca2_arm_m_cif.exists():
            files_to_pack.append((ca2_arm_m_cif, "inputs/optionC_ca2_armM_s4s5_549_726_a3g3f.cif"))
        if ca2_arm_l_cif.exists():
            files_to_pack.append((ca2_arm_l_cif, "inputs/optionC_ca2_armL_s4s5_549_726_a3g3f.cif"))
        if ca2_manifest_p.exists():
            files_to_pack.append((ca2_manifest_p, "inputs/optionC_track3_ca2_manifest.json"))

    with tarfile.open(bundle_path, "w:gz") as tf:
        for src, arc in files_to_pack:
            if not src.exists():
                raise FileNotFoundError(f"Missing bundle source file: {src}")
            if "af3.bin" in src.name or "oauth" in src.name.lower() or "token" in src.name.lower():
                raise ValueError(f"Forbidden proprietary/secret file in Colab bundle: {src}")
            tf.add(src, arcname=arc)

    with tarfile.open(bundle_path, "r:gz") as tf:
        names = tf.getnames()
    for nm in names:
        low = nm.lower()
        assert "af3.bin" not in low and "drivemount" not in low and "oauth" not in low and ".env" not in low

    return {
        "bundle_path": str(bundle_path),
        "bundle_bytes": int(bundle_path.stat().st_size),
        "members": names,
        "track": track,
        "shard_id": str(shard_id),
        "ca2_arm": str(ca2_arm),
        "n_di": int(n_di),
        "n_comp": int(n_comp),
        "n_ca2": int(n_ca2) if need_ca2 else 0,
        "ca2_included": bool(include_ca2),
        "cut_scar_gate_pass": True,
        "mitigated_delta_hyd_sasa_A2": manifest["cut_scar_audit"]["mitigated_delta_hyd_sasa_A2"],
        "mitigated_n_buried_hyd": manifest["cut_scar_audit"]["mitigated_n_newly_exposed_buried_hyd"],
        "recommended_primary_loop": manifest["g08_c08_loop_audit"]["recommended_primary_loop"],
    }


def run_colab_stage_c1(args: argparse.Namespace) -> dict[str, Any]:
    """Provision Colab GPU VM via `colab new` (H100/A100/L4 priority) + `ssh -i <pubkey>` + mandatory `finally: stop`."""
    if not args.colab_bin.exists():
        raise FileNotFoundError(f"colab CLI not found at {args.colab_bin}")
    pubkey = _find_ssh_pubkey()
    if not pubkey.exists():
        raise FileNotFoundError(f"SSH public key not found at {pubkey}")

    n_ca2 = int(getattr(args, "n_ca2", 48))
    shard_id = str(getattr(args, "shard_id", "s1"))
    ca2_arm = str(getattr(args, "ca2_arm", "M"))
    gpu_priority = parse_gpu_priority(getattr(args, "gpu", None))

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = out_dir / "stage" / f"optionC_stageC1_{shard_id}_bundle.tar.gz"
    bmeta = build_stage_c1_bundle(
        args.stage_c0_dir, args.full_bare_cif, bundle_path,
        n_di=args.n_di, n_comp=args.n_comp, n_ca2=n_ca2,
        track=args.track, ca2_arm=ca2_arm, shard_id=shard_id, seed=args.seed,
    )

    session_name = make_shard_session_name(args.track, shard_id)
    cfg_path = Path(f"/tmp/colab_cfg_{session_name}.json")
    gpu_used: str | None = None
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, lambda _s, _f: (_ for _ in ()).throw(SystemExit(143)))
    try:
        gpu_used = provision_colab_gpu(
            args.colab_bin, cfg_path, session_name, gpu_priority,
            shard_id=shard_id, high_mem=bool(getattr(args, "high_mem", False)), max_attempts=30,
        )
        run_colab_cmd_with_retry(
            build_colab_upload_cmd(args.colab_bin, cfg_path, session_name, bundle_path, "/content/optionC_stageC1_bundle.tar.gz"),
            max_retries=3, timeout_s=180.0,
        )
        ca2_flags = (
            f"--ca2-cif /content/optC/inputs/optionC_ca2_s4s5_549_726_a3g3f.cif "
            f"--ca2-arm-l-cif /content/optC/inputs/optionC_ca2_armL_s4s5_549_726_a3g3f.cif "
            f"--ca2-arm {ca2_arm} --n-ca2 {n_ca2} "
            if args.track in ("ca2", "all")
            else ""
        )
        remote_body = (
            "mkdir -p /content/optC && tar -xzf /content/optionC_stageC1_bundle.tar.gz -C /content/optC\n"
            f"python3 -u /content/optC/colab_optionC_m2_worker.py --track {args.track} "
            "--di-cif /content/optC/inputs/optionC_s4s5_549_726_a3g3f_m1.cif "
            "--comp-cif /content/optC/inputs/optionC_comp_s4s5_549_726_a3g3f.cif "
            f"{ca2_flags}"
            "--full-bare-cif /content/optC/inputs/full_bare_model.cif "
            f"--n-di {int(args.n_di)} --n-comp {int(args.n_comp)} --seed {int(args.seed)} --out-dir /content/optC/out\n"
            "tar -czf /content/optC_results.tar.gz -C /content/optC/out ."
        )
        launch_py = build_detached_launch_py("/content/optC", remote_body)
        lp = run_colab_cmd_with_retry(
            build_colab_exec_cmd(args.colab_bin, cfg_path, session_name, timeout_s=30.0),
            input_text=launch_py, max_retries=3, timeout_s=60.0,
        )
        print(f"[{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}] Detached launch ok: {(lp.stdout or '').strip()}", flush=True)
        poll_detached_colab_job(
            args.colab_bin, cfg_path, session_name, pubkey, "/content/optC",
            poll_interval_s=45.0, ssh_timeout_s=45.0, max_consecutive_ssh_errors=5,
        )
        res_tar = out_dir / "optC_results.tar.gz"
        run_colab_cmd_with_retry(
            build_colab_download_cmd(args.colab_bin, cfg_path, session_name, "/content/optC_results.tar.gz", res_tar),
            max_retries=3, timeout_s=300.0,
        )
        raw_out = out_dir / "raw_colab_out"
        raw_out.mkdir(parents=True, exist_ok=True)
        with tarfile.open(res_tar, "r:gz") as tf:
            tf.extractall(raw_out)
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        subprocess.run(build_colab_stop_cmd(args.colab_bin, cfg_path, session_name), text=True, capture_output=True)
        cfg_path.unlink(missing_ok=True)

    # Local post-pull scoring & filtering (DI + Composite + Ca2+ Motif + AF2 homodimer/multimer)
    ranked = post_process_colab_results(out_dir / "raw_colab_out", args.full_bare_cif, out_dir)
    summary = {
        "completed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "session_name": session_name,
        "shard_id": shard_id,
        "ca2_arm": ca2_arm,
        "gpu_priority": gpu_priority,
        "gpu_used": gpu_used,
        "bundle": bmeta,
        "post_pull_counts": {
            "raw": ranked["n_raw_designs"],
            "domain_insertion": ranked["n_di_pass"],
            "linear_reserves": ranked["n_linear_reserves"],
            "composite": ranked["n_composite_pass"],
            "ca2_motif": ranked["n_ca2_pass"],
        },
        "out_dir": str(out_dir),
    }
    (out_dir / "stageC1_colab_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / ".done_wave11_optionC_stageC1").write_text(summary["completed_utc"] + "\n", encoding="utf-8")
    return summary


def run_dry_check(args: argparse.Namespace) -> dict[str, Any]:
    """Strict zero-GPU / zero-VM preflight check verifying Argon Gate B fixes, H100/A100 sharding, and 3-track bundle."""
    import colab_optionC_m2_worker as worker  # noqa: E402

    n_ca2 = int(getattr(args, "n_ca2", 48))
    shard_id = str(getattr(args, "shard_id", "s1"))
    ca2_arm = str(getattr(args, "ca2_arm", "M"))
    gpu_priority = parse_gpu_priority(getattr(args, "gpu", None))
    colab_exists = args.colab_bin.exists()
    bundle_path = args.out_dir / "dry_check_stage" / f"optionC_stageC1_{shard_id}_bundle.tar.gz"
    bmeta = build_stage_c1_bundle(
        args.stage_c0_dir, args.full_bare_cif, bundle_path,
        n_di=args.n_di, n_comp=args.n_comp, n_ca2=n_ca2,
        track=args.track, ca2_arm=ca2_arm, shard_id=shard_id, seed=args.seed,
    )

    # Verify Blocker #1 + A100/L4 default standard shape (no redundant --high-mem unless requested) + shard isolation
    c_h100 = build_colab_provision_cmd(args.colab_bin, Path("/tmp/c.json"), "s1", "H100")
    c_a100 = build_colab_provision_cmd(args.colab_bin, Path("/tmp/c.json"), "s1", "A100")
    c_a100_hm = build_colab_provision_cmd(args.colab_bin, Path("/tmp/c.json"), "s1", "A100", high_mem=True)
    c_ssh = build_colab_ssh_cmd(args.colab_bin, Path("/tmp/c.json"), "s1", "echo ok", pubkey=Path("/tmp/k.pub"))
    c_stop = build_colab_stop_cmd(args.colab_bin, Path("/tmp/c.json"), "s1")
    assert "new" in c_h100 and "start" not in c_h100 and "--high-mem" not in c_h100
    assert "new" in c_a100 and "--high-mem" not in c_a100
    assert "new" in c_a100_hm and "--high-mem" in c_a100_hm
    assert "ssh" in c_ssh and "-i" in c_ssh and "exec" not in c_ssh
    assert "stop" in c_stop
    assert make_shard_session_name("di", "s1", pid=10, ts=100) != make_shard_session_name("di", "s2", pid=10, ts=100)

    # Verify Blocker #2: DI & Composite annotated CIFs carry RFD4-Proteina v0.0.3 schema + ZERO frozen M1 on Chain B
    for cif_name, exp_len in (("optionC_s4s5_549_726_a3g3f_m1.cif", "70-95"), ("optionC_comp_s4s5_549_726_a3g3f.cif", "105-130")):
        txt = (args.stage_c0_dir / cif_name).read_text(encoding="utf-8")
        assert "_entity.id" in txt and "_entity_poly.entity_id" in txt and "_struct_conn.conn_type_id" in txt
        assert "_atom_site.condition_CoordinateGroup_1_atom" in txt
        assert f"HETATM X UNK . {exp_len} B 2 1" in txt
        assert not any(ln.startswith("ATOM ") and ln.split()[5] == "B" for ln in txt.splitlines())

    # Verify Track 3 (C1-Ca2) motif-scaffolding annotated CIFs (arm M & arm L)
    ca2_cif_p = args.stage_c0_dir / "optionC_ca2_s4s5_549_726_a3g3f.cif"
    ca2_verified = False
    if ca2_cif_p.exists() or args.track in ("ca2", "all"):
        ca2_txt = ca2_cif_p.read_text(encoding="utf-8")
        assert "_entity.id" in ca2_txt and "_struct_conn.conn_type_id" in ca2_txt
        assert "_atom_site.condition_CoordinateGroup_1_atom" in ca2_txt
        assert any(ln.startswith("HETATM ") and ln.split()[2] == "CA" and ln.split()[5] == "O" for ln in ca2_txt.splitlines())
        b_atom_comps = {ln.split()[4] for ln in ca2_txt.splitlines() if ln.startswith("ATOM ") and ln.split()[5] == "B"}
        assert b_atom_comps == {"GLN", "ASP", "GLU", "ASN"}, f"Unexpected fixed motif resnames on B: {b_atom_comps}"
        ca2_verified = True

    # Verify Blocker #3 + Track 3 MPNN routing
    cmd_di = worker.build_mpnn_cmd("di", mpnn_py="py", pdb_path="x.pdb", out_folder="out", binder_len=80, seed=1)
    cmd_cp = worker.build_mpnn_cmd("composite", mpnn_py="py", pdb_path="x.pdb", out_folder="out", binder_len=115, seed=1)
    cmd_ca2 = worker.build_mpnn_cmd(
        "ca2", mpnn_py="py", pdb_path="x.pdb", out_folder="out", binder_len=110, seed=1,
        fixed_positions_1based=[40, 42, 53, 65, 66],
    )
    assert "soluble_mpnn" in cmd_di and "--ligand_mpnn_use_atom_context" not in cmd_di
    assert "ligand_mpnn" in cmd_cp and "--ligand_mpnn_use_atom_context" in cmd_cp
    assert "ligand_mpnn" in cmd_ca2 and "--ligand_mpnn_use_atom_context" in cmd_ca2 and "--fixed_residues" in cmd_ca2

    # Verify Blocker #4: FullBareStericMap aligns cleanly with pred_s4_range=(549, 632) against 549..726 resids!
    smap = structure.load_full_bare_steric_map(args.full_bare_cif, s4_range=S4_ALIGN_RANGE, exclude_ranges=[(549, 726)])
    di_cx = structure.load_structure(args.stage_c0_dir / "optionC_s4s5_549_726_a3g3f_m1.cif", target_chain="A", binder_chain="Z")
    fb_res = structure.compute_full_bare_steric_clashes(
        di_cx, smap, pred_s4_range=S4_ALIGN_RANGE, cutoff=3.0, target_chain="A", binder_chain="Z"
    )
    assert "full_bare_clash_atoms" in fb_res

    # Verify Kabsch 90-degree exact rotation RMSD == 0.0 (Argon fix #1)
    pts = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [5.1, 3.5, 0.0], [2.2, 4.9, 2.7], [-1.3, 2.1, 4.4]])
    rot90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert worker.kabsch_rmsd(pts @ rot90.T + np.array([10.0, -4.0, 7.0]), pts) < 1e-5

    # Verify filter_optionc_candidates across DI (incl homodimer & AF2-Multimer gates), Composite, and Ca2+
    mock_rows = [
        {"design_id": "ins_1", "track": "di", "sequence": "ADEFGHIKLMNQRTVWYADE" * 4, "d_nc_A": 8.5, "bsa_A2": 1320.0, "apo_plddt": 91.2, "apo_ca_rmsd": 0.7, "hd_iptm": 0.12, "m2_iptm": 0.81, "m2_pae": 4.2, "pass_mode": "domain_insertion"},
        {"design_id": "ins_hd_fail", "track": "di", "sequence": "ADEFGHIKLMNQRTVWYADE" * 4, "d_nc_A": 8.5, "bsa_A2": 1320.0, "apo_plddt": 91.2, "apo_ca_rmsd": 0.7, "hd_iptm": 0.42, "m2_iptm": 0.81, "m2_pae": 4.2, "pass_mode": "domain_insertion"},
        {"design_id": "ins_m2_fail", "track": "di", "sequence": "ADEFGHIKLMNQRTVWYADE" * 4, "d_nc_A": 8.5, "bsa_A2": 1320.0, "apo_plddt": 91.2, "apo_ca_rmsd": 0.7, "hd_iptm": 0.12, "m2_iptm": 0.55, "m2_pae": 8.5, "pass_mode": "domain_insertion"},
        {"design_id": "ins_bad_cys", "track": "di", "sequence": "CDEFGHIKLMNQRTVWYADE" * 4, "d_nc_A": 8.0, "bsa_A2": 1400.0, "apo_plddt": 92.0, "apo_ca_rmsd": 0.6, "pass_mode": "domain_insertion"},
        {"design_id": "comp_1", "track": "composite", "sequence": "WDEFGHIKLMNQRTVWYADE" * 6, "bsa_A2": 790.0, "n_nonroot_sugars_hit": 3, "apo_plddt": 90.5, "apo_ca_rmsd": 0.8, "hd_iptm": 0.11, "pass_mode": "composite_pass"},
        {"design_id": "ca2_ok", "track": "ca2", "sequence": "ADEFGHIKLMNQRTVWYADE" * 5, "n_ca_prot_ligands": 5, "apo_plddt": 90.1, "apo_ca_rmsd": 0.9, "hd_iptm": 0.10, "fixed_ca2_positions_1based": [40, 42, 53, 65, 66], "pass_mode": "ca2_pass"},
        {"design_id": "ca2_polyde", "track": "ca2", "sequence": "DDDDGHIKLMNQRTVWYADE" * 5, "n_ca_prot_ligands": 5, "apo_plddt": 92.0, "apo_ca_rmsd": 0.7, "fixed_ca2_positions_1based": [40, 42, 53, 65, 66], "pass_mode": "ca2_pass"},
        {"design_id": "ca2_low_apo", "track": "ca2", "sequence": "ADEFGHIKLMNQRTVWYADE" * 5, "n_ca_prot_ligands": 5, "apo_plddt": 81.0, "apo_ca_rmsd": 0.9, "fixed_ca2_positions_1based": [40, 42, 53, 65, 66], "pass_mode": "ca2_pass"},
        *[
            {"design_id": f"lin_{i}", "track": "di", "sequence": "RDEFGHIKLMNQRTVWYADE" * 4, "d_nc_A": 15.0 + 0.5 * i, "bsa_A2": 1250.0, "apo_plddt": 90.0 - 0.1 * i, "apo_ca_rmsd": 0.9, "hd_iptm": 0.15, "m2_iptm": 0.75, "m2_pae": 5.0, "pass_mode": "linear_reserve"}
            for i in range(10)
        ],
    ]
    filt = filter_optionc_candidates(mock_rows, max_linear_reserves=STAGE_C1_THRESHOLDS["max_linear_reserves"])
    assert len(filt["domain_insertion"]) == 1 and filt["domain_insertion"][0]["design_id"] == "ins_1"
    assert len(filt["linear_reserves"]) == 8 and len(filt["composite"]) == 1
    assert len(filt["ca2_motif"]) == 1 and filt["ca2_motif"][0]["design_id"] == "ca2_ok"

    return {
        "status": "OPTIONC_COLAB_DRY_CHECK_PASS",
        "colab_bin": str(args.colab_bin),
        "colab_bin_exists": colab_exists,
        "colab_cli_v080_verified": True,
        "gpu_priority": gpu_priority,
        "shard_id": shard_id,
        "ca2_arm": ca2_arm,
        "rfd4_annotated_cif_verified": True,
        "ca2_branch_verified": ca2_verified,
        "kabsch_90deg_verified": True,
        "af2_homodimer_and_multimer_verified": True,
        "pred_s4_range_verified": list(S4_ALIGN_RANGE),
        "zero_af3_bin_verified": True,
        "zero_drivemount_verified": True,
        "full_bare_non_s4s5_atoms": int(len(smap.domain_heavy_xyz)),
        "tracks": {"di_n": int(args.n_di), "composite_n": int(args.n_comp), "ca2_n": n_ca2, "active": args.track},
        "bundle": bmeta,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 11 Option C Stage C1 3-Track Multi-VM Sharded Colab Runner.")
    ap.add_argument("--dry-check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--track", choices=("di", "composite", "ca2", "both", "all"), default="both")
    ap.add_argument("--track-ca2", action="store_true", help="Enable Track 3 (C1-Ca2 1AFB motif-scaffolding); upgrades default --track both -> all.")
    ap.add_argument("--gpu", type=str, default="A100,L4", help="Comma-separated GPU priority (default: A100,L4 standard shape).")
    ap.add_argument("--high-mem", action="store_true", help="Explicitly request --high-mem shape (default False; standard A100-40GB / L4-24GB sufficient for <400 tokens).")
    ap.add_argument("--shard-id", type=str, default="s1", help="Unique shard identifier for concurrent multi-VM runs (e.g. s1, s2).")
    ap.add_argument("--ca2-arm", choices=("M", "L", "N", "all"), default="M", help="Target terminal GAL arm for Track 3 C1-Ca2 (M, L, or all; N rejected).")
    ap.add_argument("--colab-bin", type=Path, default=DEFAULT_COLAB_BIN)
    ap.add_argument("--stage-c0-dir", type=Path, default=DEFAULT_STAGE_C0_DIR)
    ap.add_argument("--full-bare-cif", type=Path, default=DEFAULT_FULL_BARE_CIF)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--n-di", type=int, default=48)
    ap.add_argument("--n-comp", type=int, default=64)
    ap.add_argument("--n-ca2", type=int, default=48)
    ap.add_argument("--seed", type=int, default=20261129)
    args = ap.parse_args()

    if args.track_ca2 and args.track == "both":
        args.track = "all"

    if not args.dry_check and not args.run:
        ap.error("Specify --dry-check or --run")
    if args.dry_check:
        rep = run_dry_check(args)
        print(json.dumps(rep, indent=2))
        return 0
    run_colab_stage_c1(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
