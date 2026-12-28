#!/usr/bin/env python3
"""Parallel Google Colab Orchestrator for Wave 10 (Dry Run + Scaled Swarm).

Strictly follows Colab CLI safety rules:
  - `--auth=oauth2` and isolated `--config /tmp/colab_cfg_<session>.json` BEFORE subcommands
  - `try / finally: colab ... stop -s <session>` for every provisioned VM
  - Smart GPU fallback (`L4` -> `G4` -> `A100` -> `H100`) + `412 TooManyAssignments` backoff retry
  - CU usage measurement before & after + `sessions == 0` post-check
  - Per-shard incremental merge + optional `rsync` to `work`
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import colab_common as cc  # noqa: E402

COLAB_BIN = Path("<HOME>/.local/bin/colab")
DEFAULT_INPUTS_DIR = REPO_ROOT / "colab" / "inputs"
DEFAULT_RUNS_DIR = REPO_ROOT / "colab" / "runs"
STOP_SWARM_FILENAME = "STOP_SWARM"


def has_stop_swarm_sentinel(out_dir: Path) -> bool:
    """Return True if a `STOP_SWARM` sentinel file exists in `out_dir` (halts new VM provisioning)."""
    return (Path(out_dir) / STOP_SWARM_FILENAME).exists()


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] [colab-swarm] {msg}", flush=True)


def parse_usage_cu(output: str) -> dict[str, Any]:
    """Parse `colab --auth=oauth2 usage` output for balance and rate."""
    bal = None
    rate = None
    active = None
    m_bal = re.search(r"Current balance:\s*([-+]?\d*\.?\d+)", output)
    if m_bal:
        bal = float(m_bal.group(1))
    m_rate = re.search(r"Usage rate:\s*([-+]?\d*\.?\d+)", output)
    if m_rate:
        rate = float(m_rate.group(1))
    m_act = re.search(r"Active assignments:\s*(\d+)", output)
    if m_act:
        active = int(m_act.group(1))
    return {"balance_cu": bal, "usage_rate_hr": rate, "active_assignments": active, "raw": output.strip()}


def query_usage(colab_bin: Path = COLAB_BIN) -> dict[str, Any]:
    proc = subprocess.run(
        [str(colab_bin), "--auth=oauth2", "usage"],
        text=True,
        capture_output=True,
        check=True,
    )
    return parse_usage_cu(proc.stdout + "\n" + proc.stderr)


def query_sessions(colab_bin: Path = COLAB_BIN) -> list[str]:
    proc = subprocess.run(
        [str(colab_bin), "--auth=oauth2", "sessions"],
        text=True,
        capture_output=True,
        check=True,
    )
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if "No active sessions found" in out:
        return []
    return [ln.strip() for ln in out.splitlines() if ln.strip() and not ln.startswith("[colab]")]


def build_input_tarballs(inputs_dir: Path, stage_dir: Path) -> dict[str, Path]:
    """Build compact `m1_inputs.tar.gz` and `m2_inputs.tar.gz` tarballs containing `colab_common.py`."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    common_py = SCRIPT_DIR / "colab_common.py"

    m1_tar = stage_dir / "m1_inputs.tar.gz"
    with tarfile.open(m1_tar, "w:gz") as tf:
        tf.add(common_py, arcname="colab_common.py")
        tf.add(SCRIPT_DIR / "colab_m1_worker.py", arcname="colab_m1_worker.py")
        tf.add(inputs_dir / "arm2_a3g3f_model.cif", arcname="inputs/arm2_a3g3f_model.cif")
        for p in sorted((inputs_dir / "m1_prep").iterdir()):
            if p.is_file():
                tf.add(p, arcname=f"inputs/m1_prep/{p.name}")

    m2_tar = stage_dir / "m2_inputs.tar.gz"
    with tarfile.open(m2_tar, "w:gz") as tf:
        tf.add(common_py, arcname="colab_common.py")
        tf.add(SCRIPT_DIR / "colab_m2_worker.py", arcname="colab_m2_worker.py")
        tf.add(inputs_dir / "full_bare_model.cif", arcname="inputs/full_bare_model.cif")
        tf.add(inputs_dir / "arm2_a3g3f_model.cif", arcname="inputs/arm2_a3g3f_model.cif")
        for p in sorted(inputs_dir.glob("m2_sushi345_*")):
            if p.is_file():
                tf.add(p, arcname=f"inputs/{p.name}")

    return {"m1": m1_tar, "m2": m2_tar}


def _colab_cmd(
    colab_bin: Path,
    cfg_path: Path,
    subargs: Sequence[str],
    *,
    log_fh: Any | None = None,
    check: bool = True,
    env_override: dict[str, str] | None = None,
    cmd_timeout: float | None = 300.0,
) -> subprocess.CompletedProcess[str]:
    cmd = [str(colab_bin), "--auth=oauth2", "--config", str(cfg_path), *subargs]
    run_env = os.environ.copy()
    if env_override:
        run_env.update(env_override)
    try:
        proc = subprocess.run(cmd, text=True, capture_output=True, env=run_env, timeout=cmd_timeout)
    except subprocess.TimeoutExpired as exc:
        if log_fh is not None:
            log_fh.write(f"$ {' '.join(cmd)}\n[TIMEOUT after {cmd_timeout}s]\n")
            log_fh.flush()
        if check:
            raise RuntimeError(f"Colab command timed out after {cmd_timeout}s: {' '.join(cmd)}") from exc
        return subprocess.CompletedProcess(cmd, 124, exc.stdout or "", exc.stderr or "timeout")
    if log_fh is not None:
        log_fh.write(f"$ {' '.join(cmd)}\n")
        if proc.stdout:
            log_fh.write(proc.stdout + "\n")
        if proc.stderr:
            log_fh.write("[STDERR]\n" + proc.stderr + "\n")
        log_fh.flush()
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Colab command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"{proc.stderr[-1500:]}\n{proc.stdout[-1500:]}"
        )
    return proc


def _find_ssh_pubkey() -> Path | None:
    ssh_dir = Path.home() / ".ssh"
    if not ssh_dir.exists():
        return None
    for name in ("id_ed25519.pub", "id_ecdsa.pub", "id_rsa.pub"):
        p = ssh_dir / name
        if p.exists():
            return p
    pubs = sorted(ssh_dir.glob("*.pub"))
    return pubs[0] if pubs else None


def run_shard_on_colab(
    shard: dict[str, Any],
    *,
    input_tar: Path,
    worker_script: Path,
    out_dir: Path,
    colab_bin: Path = COLAB_BIN,
    gpu_preference: Sequence[str] = ("L4", "A100", "H100"),
    stagger_sec: float = 0.0,
    m2_crop_cif: str = "m2_sushi345_crop.cif",
) -> dict[str, Any]:
    """Provision a Colab VM, upload tar, run worker script, download results, and ALWAYS stop VM."""
    session = str(shard["session_name"])
    track = str(shard["track"])
    shard_id = int(shard.get("shard_id", 0))
    if has_stop_swarm_sentinel(out_dir):
        log(f"[{session}] STOP_SWARM sentinel detected in {out_dir}; skipping VM provisioning cleanly.")
        return {"session": session, "track": track, "status": "STOPPED", "reason": "STOP_SWARM"}

    if stagger_sec > 0:
        time.sleep(float(stagger_sec))
        if has_stop_swarm_sentinel(out_dir):
            log(f"[{session}] STOP_SWARM sentinel detected after stagger; skipping VM provisioning cleanly.")
            return {"session": session, "track": track, "status": "STOPPED", "reason": "STOP_SWARM"}

    cfg_path = Path(f"/tmp/colab_cfg_{session}.json")
    if cfg_path.exists():
        cfg_path.unlink()

    shard_out = out_dir / session
    shard_out.mkdir(parents=True, exist_ok=True)
    host_log = shard_out / f"{session}_host.log"
    t0 = time.time()
    chosen_gpu = ""
    remote_in_tar = f"/content/{track}_inputs.tar.gz"
    remote_out_tar = f"/content/{session}_out.tar.gz"
    local_out_tar = shard_out / f"{session}_out.tar.gz"

    with host_log.open("w", encoding="utf-8") as lf:
        try:
            # 1. Provision GPU VM with fast fallback + retry on 412 TooManyAssignments OR transient 503 Service Unavailable
            fast_assign_env = {"COLAB_CLI_ASSIGN_RETRIES": "1", "COLAB_CLI_RETRY_BACKOFF": "2"}
            for wait_round in range(180):
                if has_stop_swarm_sentinel(out_dir):
                    log(f"[{session}] STOP_SWARM sentinel detected before retry round {wait_round}; halting cleanly.")
                    return {"session": session, "track": track, "status": "STOPPED", "reason": "STOP_SWARM"}
                hit_limit = False
                for gpu in gpu_preference:
                    log(f"[{session}] Provisioning GPU={gpu}...")
                    proc = _colab_cmd(
                        colab_bin, cfg_path, ["new", "-s", session, "--gpu", gpu],
                        log_fh=lf, check=False, env_override=fast_assign_env,
                    )
                    if proc.returncode == 0:
                        chosen_gpu = gpu
                        log(f"[{session}] Provisioned {gpu} cleanly.")
                        break
                    err_txt = (proc.stderr or "") + "\n" + (proc.stdout or "")
                    if (
                        any(ln.strip().startswith("TooManyAssignmentsError:") for ln in err_txt.splitlines())
                        or "too many assignments" in err_txt.lower()
                        or "precondition failed" in err_txt.lower()
                    ):
                        hit_limit = True
                        log(f"[{session}] Active VM limit reached; waiting 45s before retry ({wait_round + 1}/180)...")
                        break
                    log(f"[{session}] GPU={gpu} unavailable ({proc.stderr.strip()[:160]}); trying next...")
                if chosen_gpu:
                    break
                if wait_round >= 60 and not hit_limit:
                    break
                if not hit_limit:
                    log(f"[{session}] All GPUs transiently unavailable (503); waiting 30s before retry ({wait_round + 1}/60)...")
                    time.sleep(30.0)
                else:
                    time.sleep(45.0)
            if not chosen_gpu:
                raise RuntimeError(f"[{session}] Failed to provision any GPU from {gpu_preference}")

            # 2. Upload input tar
            log(f"[{session}] Uploading {input_tar.name} ({input_tar.stat().st_size} B) -> {remote_in_tar}")
            _colab_cmd(colab_bin, cfg_path, ["upload", "-s", session, str(input_tar), remote_in_tar], log_fh=lf)

            # 3. Launch worker detached on VM (immune to Mac Wi-Fi / websocket drops) + poll until complete
            env_map: dict[str, str] = {
                "W10_INPUT_TAR": remote_in_tar,
                "W10_OUT_TAR": remote_out_tar,
                "W10_SEED": str(int(shard["seed"])),
                "W10_SHARD_TAG": f"s{shard_id:02d}",
            }
            if track == "m1":
                n_tot = int(shard["count"])
                n_1a = int(shard["n_opt1a"])
                n_rfd4 = (n_tot + 1) // 2
                n_cpx = n_tot - n_rfd4
                n_rfd4_1a = round(n_1a * (n_rfd4 / max(1, n_tot)))
                n_rfd4_1b = n_rfd4 - n_rfd4_1a
                n_cpx_1a = n_1a - n_rfd4_1a
                n_cpx_1b = n_cpx - n_cpx_1a
                env_map.update({
                    "W10_N_RFD4_OPT1A": str(n_rfd4_1a),
                    "W10_N_RFD4_OPT1B": str(n_rfd4_1b),
                    "W10_N_CPX_OPT1A": str(n_cpx_1a),
                    "W10_N_CPX_OPT1B": str(n_cpx_1b),
                })
            else:
                env_map.update({
                    "W10_N_M2": str(int(shard["count"])),
                    "W10_CROP_CIF": m2_crop_cif,
                    "W10_M2_MAX_DTERM": os.environ.get("W10_M2_MAX_DTERM", "28.0"),
                    "W10_M2_MIN_TRASA": os.environ.get("W10_M2_MIN_TRASA", "0.40"),
                    "W10_M2_MIN_SUSHI4_BSA": os.environ.get("W10_M2_MIN_SUSHI4_BSA", "1100.0"),
                })

            work_sub = f"/content/work_{track}"
            launcher_py = shard_out / f"{session}_launch.py"
            launcher_py.write_text(
                "\n".join([
                    "import os, subprocess, sys, tarfile",
                    f"os.makedirs({work_sub!r}, exist_ok=True)",
                    f"with tarfile.open({remote_in_tar!r}, 'r:gz') as tf: tf.extractall({work_sub!r})",
                    f"env = os.environ.copy(); env.update({env_map!r})",
                    f"cmd = f'{{sys.executable}} -u {work_sub}/{worker_script.name} > /content/worker.log 2>&1; echo $? > /content/.worker_rc'",
                    "subprocess.Popen(['bash', '-c', cmd], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True, start_new_session=True)",
                    "print('DETACHED_LAUNCH_OK', flush=True)",
                ]) + "\n",
                encoding="utf-8",
            )
            poll_py = shard_out / f"{session}_poll.py"
            poll_py.write_text(
                "\n".join([
                    "import os, pathlib, subprocess",
                    "rc_p = pathlib.Path('/content/.worker_rc')",
                    "if rc_p.exists():",
                    "    print('WORKER_DONE rc=' + rc_p.read_text().strip())",
                    "else:",
                    "    proc = subprocess.run(['pgrep', '-f', 'colab_m'], capture_output=True, text=True)",
                    "    lines = pathlib.Path('/content/worker.log').read_text(errors='ignore').splitlines() if os.path.exists('/content/worker.log') else []",
                    "    tail = lines[-1] if lines else 'starting'",
                    "    print('WORKER_RUNNING alive=' + ('1' if proc.stdout.strip() else '0') + ' last=' + tail[:160])",
                ]) + "\n",
                encoding="utf-8",
            )
            log(f"[{session}] Launching detached {worker_script.name} on {chosen_gpu}...")
            ssh_pub = _find_ssh_pubkey()
            if ssh_pub is not None:
                _colab_cmd(colab_bin, cfg_path, ["upload", "-s", session, str(launcher_py), f"/content/{launcher_py.name}"], log_fh=lf, cmd_timeout=120.0)
                _colab_cmd(colab_bin, cfg_path, ["upload", "-s", session, str(poll_py), f"/content/{poll_py.name}"], log_fh=lf, cmd_timeout=120.0)
                _colab_cmd(
                    colab_bin, cfg_path,
                    ["ssh", "-i", str(ssh_pub), "-s", session, "--", f"python3 /content/{launcher_py.name}"],
                    log_fh=lf, cmd_timeout=150.0,
                )
            else:
                _colab_cmd(
                    colab_bin,
                    cfg_path,
                    ["exec", "-s", session, "--timeout", "120", "-f", str(launcher_py)],
                    log_fh=lf,
                    cmd_timeout=150.0,
                )

            worker_rc: int | None = None
            consec_poll_err = 0
            for poll_i in range(240):
                time.sleep(45.0)
                if ssh_pub is not None:
                    p_res = _colab_cmd(
                        colab_bin, cfg_path,
                        ["ssh", "-i", str(ssh_pub), "-s", session, "--", f"python3 /content/{poll_py.name}"],
                        log_fh=lf, check=False, cmd_timeout=90.0,
                    )
                else:
                    p_res = _colab_cmd(
                        colab_bin, cfg_path, ["exec", "-s", session, "--timeout", "60", "-f", str(poll_py)],
                        log_fh=lf, check=False, cmd_timeout=90.0,
                    )
                if p_res.returncode != 0:
                    consec_poll_err += 1
                    log(f"[{session}] Poll {poll_i + 1} transient error ({consec_poll_err}/15) (will retry in 45s)...")
                    if consec_poll_err >= 15:
                        raise RuntimeError(f"[{session}] Exceeded {consec_poll_err} consecutive poll failures; aborting shard to stop VM")
                    continue
                consec_poll_err = 0
                out_str = (p_res.stdout or "") + "\n" + (p_res.stderr or "")
                m_done = re.search(r"WORKER_DONE rc=(\d+)", out_str)
                if m_done:
                    worker_rc = int(m_done.group(1))
                    log(f"[{session}] Detached worker finished (rc={worker_rc}).")
                    break
                if "alive=0" in out_str and poll_i >= 2:
                    if ssh_pub is not None:
                        p2 = _colab_cmd(
                            colab_bin, cfg_path,
                            ["ssh", "-i", str(ssh_pub), "-s", session, "--", f"python3 /content/{poll_py.name}"],
                            log_fh=lf, check=False, cmd_timeout=90.0,
                        )
                    else:
                        p2 = _colab_cmd(colab_bin, cfg_path, ["exec", "-s", session, "--timeout", "60", "-f", str(poll_py)], log_fh=lf, check=False, cmd_timeout=90.0)
                    m2 = re.search(r"WORKER_DONE rc=(\d+)", (p2.stdout or ""))
                    if m2:
                        worker_rc = int(m2.group(1))
                        break
                    raise RuntimeError(f"[{session}] Detached worker exited unexpectedly without .worker_rc: {out_str}")
            if worker_rc is None:
                raise RuntimeError(f"[{session}] Detached worker timed out after 240 polls")
            _colab_cmd(colab_bin, cfg_path, ["download", "-s", session, "/content/worker.log", str(shard_out / "worker.log")], log_fh=lf, check=False)
            if worker_rc != 0:
                tail_txt = (shard_out / "worker.log").read_text(encoding="utf-8", errors="ignore")[-2000:] if (shard_out / "worker.log").exists() else ""
                raise RuntimeError(f"[{session}] Detached worker failed (rc={worker_rc}):\n{tail_txt}")

            # 4. Download output tar
            log(f"[{session}] Downloading {remote_out_tar} -> {local_out_tar}")
            _colab_cmd(colab_bin, cfg_path, ["download", "-s", session, remote_out_tar, str(local_out_tar)], log_fh=lf)
            with tarfile.open(local_out_tar, "r:gz") as tf:
                tf.extractall(shard_out)

            summary_p = shard_out / f"{track}_summary.json"
            summary = json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.exists() else {}
            return {
                "session": session,
                "shard_id": shard_id,
                "track": track,
                "status": "OK",
                "gpu": chosen_gpu,
                "host_wall_sec": round(time.time() - t0, 2),
                "out_dir": str(shard_out),
                "summary": summary,
            }
        finally:
            log(f"[{session}] Stopping VM (cleanup)...")
            stop_proc = _colab_cmd(colab_bin, cfg_path, ["stop", "-s", session], log_fh=lf, check=False)
            lf.write(f"STOP rc={stop_proc.returncode}\n")
            if cfg_path.exists():
                cfg_path.unlink()


def merge_track_outputs(
    run_dir: Path,
    track: str,
    *,
    mark_done: bool = False,
) -> dict[str, Any]:
    """Merge passing PDBs and TSVs from all finished shards of `track` into `merged_<track>/`.

    Only writes `.done_colab_merged` when `mark_done=True` (after all shards of `track` finish).
    """
    merged_dir = run_dir / f"merged_{track}"
    pdbs_dir = merged_dir / "passing_pdbs"
    pdbs_dir.mkdir(parents=True, exist_ok=True)

    tsv_name = "m1_passing.tsv" if track == "m1" else "m2_solmpnn.tsv"
    all_tsv_name = "m1_graft.tsv" if track == "m1" else "m2_gates.tsv"
    merged_pass: list[dict[str, Any]] = []
    merged_retained: list[dict[str, Any]] = []
    merged_all: list[dict[str, Any]] = []

    for shard_dir in sorted(run_dir.iterdir()):
        if not shard_dir.is_dir() or shard_dir.name.startswith("merged_"):
            continue
        p_tsv = shard_dir / tsv_name
        a_tsv = shard_dir / all_tsv_name
        shard_pdbs = shard_dir / "passing_pdbs"
        if shard_pdbs.is_dir():
            for pdb_f in sorted(shard_pdbs.glob("*.pdb")):
                shutil.copy2(pdb_f, pdbs_dir / pdb_f.name)
        if p_tsv.exists():
            for r in cc.read_tsv(p_tsv):
                rel = str(r.get("rel_pdb_path") or "").strip()
                if not rel and int(r.get("m2_gates_pass") or (1 if track == "m1" else 0)) == 1:
                    rel = f"passing_pdbs/{r.get('design_id')}.pdb"
                if rel:
                    src_p = shard_dir / rel
                    if src_p.exists():
                        dst_p = pdbs_dir / src_p.name
                        shutil.copy2(src_p, dst_p)
                        r["local_pdb"] = str(dst_p)
                r["shard_session"] = shard_dir.name
                if track == "m2" and int(r.get("m2_gates_pass") or 0) != 1:
                    if rel:
                        merged_retained.append(r)
                    continue
                merged_pass.append(r)
        if a_tsv.exists():
            for r in cc.read_tsv(a_tsv):
                r["shard_session"] = shard_dir.name
                merged_all.append(r)

    out_pass_tsv = merged_dir / f"{track}_colab_merged.tsv"
    out_all_tsv = merged_dir / f"{track}_colab_all.tsv"
    cc.write_lineage_tsv(out_pass_tsv, merged_pass)
    cc.write_lineage_tsv(out_all_tsv, merged_all)
    if track == "m2":
        cc.write_lineage_tsv(merged_dir / "m2_colab_retained.tsv", merged_retained)
    done_marker = merged_dir / ".done_colab_merged"
    if mark_done:
        done_marker.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ\n", time.gmtime()), encoding="utf-8")
    elif done_marker.exists():
        done_marker.unlink()

    return {
        "track": track,
        "merged_pass_tsv": str(out_pass_tsv),
        "merged_all_tsv": str(out_all_tsv),
        "n_passing_designs": len(merged_pass),
        "n_all_rows": len(merged_all),
        "passing_pdbs_dir": str(pdbs_dir),
        "done_marker": str(done_marker) if mark_done else "",
    }


def rsync_to_work(local_dir: Path, remote_dir: str) -> None:
    subprocess.run(["ssh", "-o", "BatchMode=yes", "work", f"mkdir -p {remote_dir}"], check=True)
    subprocess.run(["rsync", "-az", "--delay-updates", f"{local_dir}/", f"work:{remote_dir}/"], check=True)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Wave 10 M1 & M2 parallel dry-run or swarm on Google Colab.")
    ap.add_argument("--mode", choices=("dryrun", "swarm"), default="dryrun")
    ap.add_argument("--run-id", default="w10-dry")
    ap.add_argument("--inputs-dir", default=str(DEFAULT_INPUTS_DIR))
    ap.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    ap.add_argument("--m1-total", type=int, default=49)
    ap.add_argument("--m2-total", type=int, default=30)
    ap.add_argument("--m1-shards", type=int, default=1)
    ap.add_argument("--m2-shards", type=int, default=1)
    ap.add_argument("--m1-base-seed", type=int, default=1000)
    ap.add_argument("--m2-base-seed", type=int, default=2001)
    ap.add_argument("--m1-shard-id-offset", type=int, default=0)
    ap.add_argument("--m2-shard-id-offset", type=int, default=0)
    ap.add_argument("--m2-crop-cif", default="m2_sushi345_crop.cif")
    ap.add_argument("--gpu", default="L4")
    ap.add_argument("--opt1b-frac", type=float, default=0.70)
    ap.add_argument("--max-concurrent", type=int, default=8)
    ap.add_argument("--stagger-sec", type=float, default=6.0)
    ap.add_argument("--rsync-m1-work", default="", help="Remote <DATA_ROOT>/... path on work for M1 merge")
    ap.add_argument("--rsync-m2-work", default="", help="Remote <DATA_ROOT>/... path on work for M2 merge")
    ap.add_argument("--skip-existing", action="store_true", help="Skip shards that already have <track>_summary.json")
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args(argv)

    run_dir = Path(args.runs_dir) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    inputs_dir = Path(args.inputs_dir)
    tarballs = build_input_tarballs(inputs_dir, REPO_ROOT / "colab")

    m1_shards = cc.build_shard_manifest(
        run_id=args.run_id, track="m1", total_count=args.m1_total,
        n_shards=args.m1_shards, base_seed=args.m1_base_seed, gpu_type=args.gpu,
        opt1b_frac=args.opt1b_frac, shard_id_offset=args.m1_shard_id_offset,
    ) if args.m1_total > 0 else []
    m2_shards = cc.build_shard_manifest(
        run_id=args.run_id, track="m2", total_count=args.m2_total,
        n_shards=args.m2_shards, base_seed=args.m2_base_seed, gpu_type=args.gpu,
        shard_id_offset=args.m2_shard_id_offset,
    ) if args.m2_total > 0 else []
    if args.mode == "dryrun" and args.m1_shards == 1 and m1_shards:
        m1_shards[0]["session_name"] = "w10-dry-m1"
    if args.mode == "dryrun" and args.m2_shards == 1 and m2_shards:
        m2_shards[0]["session_name"] = "w10-dry-m2"

    all_shards = m1_shards + m2_shards
    if args.skip_existing:
        pending_shards = []
        for sh in all_shards:
            sum_p = run_dir / sh["session_name"] / f"{sh['track']}_summary.json"
            if sum_p.exists():
                log(f"Skipping completed shard {sh['session_name']} ({sum_p})")
            else:
                pending_shards.append(sh)
    else:
        pending_shards = all_shards
    cc.write_manifest_json(run_dir / "shard_manifest.json", {"mode": args.mode, "shards": all_shards})
    log(f"Prepared manifest ({len(all_shards)} total, {len(pending_shards)} pending) -> {run_dir / 'shard_manifest.json'}")
    if args.plan_only or not pending_shards:
        return 0
    if has_stop_swarm_sentinel(run_dir):
        log(f"STOP_SWARM sentinel detected in {run_dir}; halting before launching any Colab shards.")
        return 0

    usage_before = query_usage()
    log(f"Usage BEFORE: {usage_before['balance_cu']} CU (active={usage_before['active_assignments']})")

    gpu_pref = tuple(dict.fromkeys([args.gpu, "L4", "A100", "H100"]))
    results: list[dict[str, Any]] = []
    workers = max(1, min(int(args.max_concurrent), len(pending_shards)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = []
        for idx, sh in enumerate(pending_shards):
            if has_stop_swarm_sentinel(run_dir):
                log(f"STOP_SWARM sentinel detected in {run_dir}; skipping remaining shards from {sh['session_name']}.")
                break
            tr = sh["track"]
            worker = SCRIPT_DIR / (f"colab_{tr}_worker.py")
            futs.append(
                pool.submit(
                    run_shard_on_colab,
                    sh,
                    input_tar=tarballs[tr],
                    worker_script=worker,
                    out_dir=run_dir,
                    gpu_preference=gpu_pref,
                    stagger_sec=idx * float(args.stagger_sec),
                    m2_crop_cif=args.m2_crop_cif,
                )
            )
        for fut in concurrent.futures.as_completed(futs):
            try:
                res = fut.result()
                results.append(res)
                tr = res.get("track")
                if tr in ("m1", "m2"):
                    merge_info = merge_track_outputs(run_dir, tr, mark_done=False)
                    log(f"Local interim merge {tr}: {merge_info['n_passing_designs']} passing designs ({merge_info['n_all_rows']} total)")
            except Exception as exc:
                results.append({"status": "ERROR", "error": str(exc)})

    usage_after = query_usage()
    active_after = query_sessions()
    cu_used = (
        round(usage_before["balance_cu"] - usage_after["balance_cu"], 4)
        if usage_before["balance_cu"] is not None and usage_after["balance_cu"] is not None
        else None
    )
    merged_summaries = {}
    if m1_shards:
        m1_done = all((run_dir / s["session_name"] / "m1_summary.json").exists() for s in m1_shards)
        merged_summaries["m1"] = merge_track_outputs(run_dir, "m1", mark_done=m1_done)
        if m1_done and args.rsync_m1_work:
            rsync_to_work(Path(run_dir / "merged_m1"), args.rsync_m1_work)
    if m2_shards:
        m2_done = all((run_dir / s["session_name"] / "m2_summary.json").exists() for s in m2_shards)
        merged_summaries["m2"] = merge_track_outputs(run_dir, "m2", mark_done=m2_done)
        if m2_done and args.rsync_m2_work:
            rsync_to_work(Path(run_dir / "merged_m2"), args.rsync_m2_work)

    report = {
        "run_id": args.run_id,
        "mode": args.mode,
        "usage_before": usage_before,
        "usage_after": usage_after,
        "cu_used": cu_used,
        "active_sessions_after": active_after,
        "merged": merged_summaries,
        "results": results,
    }
    cc.write_manifest_json(run_dir / "run_report.json", report)
    log(f"Usage AFTER: {usage_after['balance_cu']} CU (used={cu_used} CU), active_sessions={len(active_after)}")
    if any(r.get("status") not in ("OK", "STOPPED") for r in results):
        for r in results:
            if r.get("status") not in ("OK", "STOPPED"):
                log(f"FAILED SHARD: {r}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
