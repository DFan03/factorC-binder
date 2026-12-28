#!/usr/bin/env python3
"""Fast mocked unit tests for `colab_tpu_v6e1_runner.py` (0 real Colab calls)."""
from __future__ import annotations

import json
import subprocess
import sys
import tarfile
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import colab_pool_manager as cpm  # noqa: E402
import colab_tpu_v6e1_runner as tpur  # noqa: E402


class FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> float:
        self.now += float(dt)
        return self.now


def _write_fake_af3h_job(
    queue_dir: Path,
    tmp_path: Path,
    job_id: str,
    *,
    job_type: str = "af3h",
    max_tokens: int = 432,
    priority: str = "backfill",
    binder_len: int = 124,
) -> tuple[Path, Path]:
    dirs = tpur.init_tpu_queue_dirs(queue_dir)
    fasta = tpur.af3h.DEFAULT_SUSHI4_FASTA
    msa = tpur.af3h.DEFAULT_SUSHI4_MSA_JSON
    fb_cif = tpur.af3h.DEFAULT_FULL_BARE_CIF

    cfg_p = tmp_path / f"{job_id}_cfg.json"
    cfg_p.write_text(
        json.dumps(
            {
                "job": job_id,
                "name": job_id,
                "target_fasta": str(fasta),
                "target_msa_json": str(msa),
                "full_bare_steric_cif": str(fb_cif),
                "full_bare_s4_range": [549, 614],
                "full_bare_exclude_ranges": [[549, 726]],
                "full_bare_pred_s4_range": [1, 66],
                "target_crop_range": [549, 726],
                "target_n_pos": 51,
                "target_n624_1based": 51,
                "glycoform": "A3G3F",
                "binder_seq": "M" * binder_len,
                "binder_length": binder_len,
                "flash_attention": "triton",
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out" / job_id
    job = {
        "job_id": job_id,
        "job_type": job_type,
        "priority": priority,
        "priority_score": 100 if priority == "backfill" else 200,
        "output_dir": str(out_dir),
        "high_mem": False,
        "max_retries": 3,
        "attempts": 0,
        "status": "pending",
        "created_utc": "2026-11-30T02:56:18Z",
        "history": [],
        "config_json": str(cfg_p),
        "sushi4_fasta": str(fasta),
        "sushi4_msa_json": str(msa),
        "full_bare_cif": str(fb_cif),
        "max_tokens": max_tokens,
    }
    jp = dirs["pending"] / f"{job_id}.json"
    jp.write_text(json.dumps(job, indent=2), encoding="utf-8")
    return jp, out_dir


def test_v5e1_never_requested_and_explicitly_rejected(tmp_path: Path) -> None:
    """(a) Assert `V5E1` is NEVER accepted or requested anywhere in TPU runner commands."""
    for bad in ("V5E1", "v5e-1", "V5E", "V5P"):
        with pytest.raises(ValueError, match="V6E1 ONLY"):
            tpur.build_colab_tpu_new_cmd(Path("colab"), tmp_path / "sess.json", "w15-tpu-v6e1", tpu=bad)

    with pytest.raises(ValueError, match="w15-slot"):
        tpur.build_colab_tpu_new_cmd(Path("colab"), tmp_path / "sess.json", "w15-slot1", tpu="V6E1")

    ok_cmd = tpur.build_colab_tpu_new_cmd(Path("colab"), tmp_path / "sess.json", "w15-tpu-v6e1", tpu="V6E1")
    assert ok_cmd[-3:] == ["w15-tpu-v6e1", "--tpu", "V6E1"]
    assert "V5E1" not in " ".join(ok_cmd)
    assert "--gpu" not in ok_cmd


def test_clean_retry_and_backoff_on_readtimeout_503_412_429(tmp_path: Path) -> None:
    """(c) Verify clean non-blocking retry on ReadTimeout, 503, 412, and 429, requesting V6E1 ONLY."""
    qdir = tmp_path / "pool_queue"
    status_p = tmp_path / "tpu_v6e1_status.json"
    log_p = tmp_path / "tpu_v6e1_runner.log"
    clk = FakeClock()

    seen_new_cmds: list[list[str]] = []
    seen_envs: list[dict[str, str]] = []
    outcome_seq = iter(["read_timeout", "503", "412", "412", "429"])

    def fake_runner(
        cmd: list[str],
        text: bool = True,
        capture_output: bool = True,
        timeout: float | None = None,
        input: str | None = None,
        env: dict[str, str] | None = None,
    ):
        sub = next((c for c in cmd if c in ("sessions", "new", "usage")), "")
        if sub == "sessions":
            return types.SimpleNamespace(
                returncode=0,
                stdout="[w15-slot2] ep2 | Hardware: L4 | Shape: Standard | Variant: GPU\n",
                stderr="",
            )
        if sub == "usage":
            return types.SimpleNamespace(
                returncode=0,
                stdout="Current balance: 2477.0 CU\nUsage rate: 24.0 CU/hr\nActive assignments: 1\n",
                stderr="",
            )
        if sub == "new":
            seen_new_cmds.append(list(cmd))
            if env is not None:
                seen_envs.append(dict(env))
            assert "--tpu" in cmd and cmd[cmd.index("--tpu") + 1] == "V6E1"
            assert "V5E1" not in " ".join(cmd)
            kind = next(outcome_seq)
            if kind == "read_timeout":
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=45.0)
            if kind == "503":
                return types.SimpleNamespace(returncode=1, stdout="", stderr="503 Service Unavailable")
            if kind == "412":
                return types.SimpleNamespace(returncode=1, stdout="", stderr="HTTP 412 TooManyAssignmentsError precondition failed")
            if kind == "429":
                return types.SimpleNamespace(returncode=1, stdout="", stderr="HTTP 429 Too Many Requests")
        raise AssertionError(f"Unexpected cmd: {cmd}")

    runner = tpur.ColabTpuV6E1Runner(
        queue_dir=qdir,
        status_json=status_p,
        log_path=log_p,
        colab_bin=Path("colab"),
        colab_config=tmp_path / "sess.json",
        probe_interval_s=300.0,
        max_backoff_s=1800.0,
        probe_timeout_s=45.0,
        no_gdrive_cache=True,
        runner=fake_runner,
        clock_fn=clk,
        sleep_fn=lambda _s: None,
    )

    # 1. ReadTimeout -> 300s retry
    s1 = runner.step_once()
    assert s1["state"] == "PROBING"
    assert s1["last_probe_outcome"] == "read_timeout"
    assert runner.next_probe_ts == pytest.approx(clk.now + 300.0)
    assert seen_envs[0]["COLAB_CLI_ASSIGN_RETRIES"] == "0"
    assert seen_envs[0]["COLAB_CLI_REQUEST_TIMEOUT"] == "45"

    # Tick before 300s does NOT probe again
    clk.advance(100.0)
    runner.step_once()
    assert len(seen_new_cmds) == 1

    # 2. 503 pool_shortage -> 300s retry
    clk.advance(200.0)
    s2 = runner.step_once()
    assert len(seen_new_cmds) == 2
    assert s2["last_probe_outcome"] == "pool_shortage"
    assert runner.next_probe_ts == pytest.approx(clk.now + 300.0)

    # 3. 412 #1 -> 300s
    clk.advance(300.0)
    s3 = runner.step_once()
    assert s3["last_probe_outcome"] == "account_cap"
    assert s3["consec_412"] == 1
    assert runner.next_probe_ts == pytest.approx(clk.now + 300.0)

    # 4. 412 #2 -> exponential backoff 600s
    clk.advance(300.0)
    s4 = runner.step_once()
    assert s4["consec_412"] == 2
    assert runner.next_probe_ts == pytest.approx(clk.now + 600.0)

    # 5. 429 -> exponential backoff starting 300s
    clk.advance(600.0)
    s5 = runner.step_once()
    assert s5["last_probe_outcome"] == "rate_limit"
    assert s5["consec_429"] == 1
    assert status_p.exists()
    persisted = json.loads(status_p.read_text(encoding="utf-8"))
    assert persisted["tpu_accelerator"] == "V6E1"
    assert persisted["v5e1_forbidden"] is True
    assert all("V5E1" not in " ".join(c) for c in seen_new_cmds)


def test_tpu_running_isolation_and_live_adoption_without_touching_gpu_slots(tmp_path: Path) -> None:
    """(b & d) Verify live `w15-tpu-v6e1` adoption, `w15-slot*` isolation, `tpu_running/` isolation from GPU pool, and done/requeue."""
    qdir = tmp_path / "pool_queue"
    status_p = tmp_path / "tpu_v6e1_status.json"
    log_p = tmp_path / "tpu_v6e1_runner.log"
    clk = FakeClock()

    # Enqueue 1 eligible <=1536 w15_15c2 job, 1 >1536 token job, and 1 non-w15_15c2 job
    jp_ok, out_ok = _write_fake_af3h_job(qdir, tmp_path, "w15_15c2_c2_02_test", max_tokens=432, binder_len=124)
    jp_big, _ = _write_fake_af3h_job(qdir, tmp_path, "w15_15c2_too_big", max_tokens=1600, binder_len=1300)
    jp_other, _ = _write_fake_af3h_job(qdir, tmp_path, "mb_22_gpu_only", job_type="af3h", max_tokens=432, binder_len=124)

    # Build a real tiny results.tar.gz to simulate download extraction on completion
    fake_res_src = tmp_path / "fake_res_src"
    (fake_res_src / "af3h_run").mkdir(parents=True, exist_ok=True)
    (fake_res_src / "af3h_run" / "steps.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"step": 0, "wall_s": 120.5, "J": 0.41}),
                json.dumps({"step": 1, "wall_s": 14.2, "J": 0.55}),
                json.dumps({"step": 2, "wall_s": 13.8, "J": 0.62}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (fake_res_src / "tpu_benchmark_summary.json").write_text(
        json.dumps(
            {
                "n_steps_recorded": 3,
                "first_step_compile_plus_run_s": 120.5,
                "steady_sec_per_step": 14.0,
                "hbm_peak_gb": 8.4,
                "hbm_limit_gb": 32.0,
                "j_scores": [0.41, 0.55, 0.62],
            }
        ),
        encoding="utf-8",
    )
    fake_res_tar = tmp_path / "fake_results.tar.gz"
    with tarfile.open(fake_res_tar, "w:gz") as tf:
        tf.add(fake_res_src / "af3h_run" / "steps.jsonl", arcname="af3h_run/steps.jsonl")
        tf.add(fake_res_src / "tpu_benchmark_summary.json", arcname="tpu_benchmark_summary.json")

    sessions_out = "\n".join(
        [
            "[w15-slot2] ep2 | Hardware: L4 | Shape: Standard | Variant: GPU",
            "[w15-slot5-a100] ep5 | Hardware: A100 | Shape: Standard | Variant: GPU",
            "[w15-slot6-g4] ep6 | Hardware: G4 | Shape: Standard | Variant: GPU",
            "[w15-tpu-v6e1] ep_tpu | Hardware: V6E1 | Shape: Standard | Variant: TPU",
        ]
    )

    touched_sessions: list[str] = []
    job_poll_count = {"n": 0}

    def fake_runner(
        cmd: list[str],
        text: bool = True,
        capture_output: bool = True,
        timeout: float | None = None,
        input: str | None = None,
        env: dict[str, str] | None = None,
    ):
        if "-s" in cmd:
            sess_arg = cmd[cmd.index("-s") + 1]
            touched_sessions.append(sess_arg)
            assert not sess_arg.startswith("w15-slot"), f"Touched GPU slot {sess_arg}!"
        sub = next((c for c in cmd if c in ("sessions", "usage", "exec", "upload", "download", "new", "stop")), "")
        if sub == "new":
            raise AssertionError("Should adopt existing live w15-tpu-v6e1 instead of calling colab new!")
        if sub == "stop":
            raise AssertionError("Must NEVER auto-stop w15-tpu-v6e1 or GPU slots!")
        if sub == "sessions":
            return types.SimpleNamespace(returncode=0, stdout=sessions_out, stderr="")
        if sub == "usage":
            return types.SimpleNamespace(
                returncode=0,
                stdout="Current balance: 2470.5 CU\nUsage rate: 26.5 CU/hr\nActive assignments: 4\n",
                stderr="",
            )
        if sub == "upload":
            return types.SimpleNamespace(returncode=0, stdout="UPLOAD_OK", stderr="")
        if sub == "download":
            remote_p = cmd[-2]
            local_p = Path(cmd[-1])
            if remote_p.endswith("results_manifest.json"):
                return types.SimpleNamespace(returncode=1, stdout="", stderr="No manifest")
            local_p.parent.mkdir(parents=True, exist_ok=True)
            local_p.write_bytes(fake_res_tar.read_bytes())
            return types.SimpleNamespace(returncode=0, stdout="DOWNLOAD_OK", stderr="")
        if sub == "exec":
            body = input or ""
            if "__TPU_PROBE_JSON__" in body:
                return types.SimpleNamespace(
                    returncode=0,
                    stdout='__TPU_PROBE_JSON__={"warm_af3_tpu": true, "tpu_device_present": true, "device_kind": "TPU v6e", "hbm_gb": 32.0, "pre_warm_pending_jax": false, "error": null}\n',
                    stderr="",
                )
            if "POOL_TOOLS_READY" in body or "TPU_TOOLS_READY" in body or "MKDIR_OK" in body or "CLEAN_TPU_JOB_OK" in body:
                return types.SimpleNamespace(returncode=0, stdout="OK\n", stderr="")
            if "__EXIT_CODE__" in body:
                job_poll_count["n"] += 1
                if job_poll_count["n"] == 1:
                    return types.SimpleNamespace(
                        returncode=0,
                        stdout=(
                            "__ALIVE__=1\n"
                            '__TPU_STEPS__={"steps_completed": 2, "compile_s": 120.5, "sec_per_step": 14.2, "last_j_score": 0.55}\n'
                            "__LOG_LINES__=1\nstep 1 ok\n"
                        ),
                        stderr="",
                    )
                return types.SimpleNamespace(
                    returncode=0,
                    stdout=(
                        "__EXIT_CODE__=0\n"
                        "__ALIVE__=0\n"
                        '__TPU_STEPS__={"steps_completed": 3, "compile_s": 120.5, "sec_per_step": 14.0, "last_j_score": 0.62}\n'
                        "__LOG_LINES__=2\ndone\n"
                    ),
                    stderr="",
                )
            return types.SimpleNamespace(returncode=0, stdout="DETACHED_LAUNCH_OK pid=4321\n", stderr="")
        raise AssertionError(f"Unexpected cmd: {cmd}")

    runner = tpur.ColabTpuV6E1Runner(
        queue_dir=qdir,
        status_json=status_p,
        log_path=log_p,
        colab_bin=Path("colab"),
        colab_config=tmp_path / "sess.json",
        no_gdrive_cache=True,
        runner=fake_runner,
        clock_fn=clk,
        sleep_fn=lambda _s: None,
    )

    # Tick 1: adopts live w15-tpu-v6e1, verifies TpuDevice, claims eligible w15_15c2_c2_02_test -> tpu_running/
    s1 = runner.step_once()
    assert s1["tpu_live"] is True
    assert s1["tpu_verified"] is True
    assert s1["tpu_device_kind"] == "TPU v6e"
    assert s1["state"] == "RUNNING"
    assert s1["current_job_id"] == "w15_15c2_c2_02_test"
    assert not jp_ok.exists()
    assert (qdir / "tpu_running" / "w15_15c2_c2_02_test.json").exists()
    # Non-eligible jobs remain untouched in pending/
    assert jp_big.exists()
    assert jp_other.exists()

    # Critical isolation check: GPU ColabPoolManager._reconcile_sessions NEVER touches tpu_running/!
    gpu_mgr = cpm.ColabPoolManager(
        queue_dir=qdir,
        colab_bin=Path("colab"),
        colab_config=tmp_path / "sess.json",
        no_gdrive_cache=True,
        runner=lambda *a, **k: types.SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    gpu_mgr._reconcile_sessions(
        {"w15-slot2": {"hardware": "L4", "gpu_tier": "L4", "variant": "GPU"}},
        clk.now,
    )
    assert (qdir / "tpu_running" / "w15_15c2_c2_02_test.json").exists()
    assert not (qdir / "pending" / "w15_15c2_c2_02_test.json").exists()

    # Tick 2: running poll captures compile_s, sec/step, CU/hr
    clk.advance(20.0)
    s2 = runner.step_once()
    assert s2["state"] == "RUNNING"
    assert s2["current_job_metrics"]["compile_s"] == pytest.approx(120.5)
    assert s2["current_job_metrics"]["sec_per_step"] == pytest.approx(14.2)
    assert s2["current_job_metrics"]["cu_hr"] == pytest.approx(26.5)

    # Tick 3: completion moves tpu_running/ -> done/ and records metrics
    clk.advance(20.0)
    s3 = runner.step_once()
    assert s3["state"] == "IDLE"
    assert s3["completed_jobs"] == 1
    assert not (qdir / "tpu_running" / "w15_15c2_c2_02_test.json").exists()
    done_p = qdir / "done" / "w15_15c2_c2_02_test.json"
    assert done_p.exists()
    done_data = json.loads(done_p.read_text(encoding="utf-8"))
    assert done_data["result"]["tpu"] == "V6E1"
    assert done_data["result"]["compile_s"] == pytest.approx(120.5)
    assert done_data["result"]["sec_per_step"] == pytest.approx(14.0)
    assert done_data["result"]["cu_hr"] == pytest.approx(26.5)
    assert (out_ok / "tpu_benchmark_summary.json").exists()
    assert set(touched_sessions) == {"w15-tpu-v6e1"}


def test_tpu_job_failure_returns_cleanly_to_pending(tmp_path: Path) -> None:
    """Verify failed remote TPU worker (`exit_code != 0` and lost session) returns `tpu_running/<job>` cleanly back to `pending/`."""
    qdir = tmp_path / "pool_queue"
    _write_fake_af3h_job(qdir, tmp_path, "w15_15c2_fail_retry", max_tokens=432, binder_len=124)
    clk = FakeClock()
    phase = {"val": "run"}

    def fake_runner(
        cmd: list[str],
        text: bool = True,
        capture_output: bool = True,
        timeout: float | None = None,
        input: str | None = None,
        env: dict[str, str] | None = None,
    ):
        sub = next((c for c in cmd if c in ("sessions", "usage", "exec", "upload", "new")), "")
        if sub == "sessions":
            if phase["val"] == "lost":
                return types.SimpleNamespace(returncode=0, stdout="", stderr="")
            return types.SimpleNamespace(
                returncode=0,
                stdout="[w15-tpu-v6e1] ep_tpu | Hardware: V6E1 | Shape: Standard | Variant: TPU\n",
                stderr="",
            )
        if sub == "new":
            return types.SimpleNamespace(returncode=1, stdout="", stderr="503 Service Unavailable")
        if sub == "usage":
            return types.SimpleNamespace(returncode=0, stdout="Current balance: 2400.0 CU\nUsage rate: 10.0 CU/hr\n", stderr="")
        if sub == "upload":
            return types.SimpleNamespace(returncode=0, stdout="UPLOAD_OK", stderr="")
        if sub == "exec":
            body = input or ""
            if "__TPU_PROBE_JSON__" in body:
                return types.SimpleNamespace(
                    returncode=0,
                    stdout='__TPU_PROBE_JSON__={"warm_af3_tpu": true, "tpu_device_present": true, "device_kind": "TPU v6e", "hbm_gb": 32.0, "pre_warm_pending_jax": false, "error": null}\n',
                    stderr="",
                )
            if "__EXIT_CODE__" in body:
                return types.SimpleNamespace(returncode=0, stdout="__EXIT_CODE__=2\n__ALIVE__=0\n__LOG_LINES__=0\n", stderr="")
            return types.SimpleNamespace(returncode=0, stdout="OK\n", stderr="")
        raise AssertionError(f"Unexpected cmd: {cmd}")

    runner = tpur.ColabTpuV6E1Runner(
        queue_dir=qdir,
        status_json=tmp_path / "status.json",
        log_path=tmp_path / "runner.log",
        colab_bin=Path("colab"),
        colab_config=tmp_path / "sess.json",
        no_gdrive_cache=True,
        runner=fake_runner,
        clock_fn=clk,
        sleep_fn=lambda _s: None,
    )
    runner.step_once()
    assert (qdir / "tpu_running" / "w15_15c2_fail_retry.json").exists()

    # Verify _poll_running handles exit_code != 0 and requeues cleanly to pending/
    clk.advance(20.0)
    runner._poll_running(clk.now, {"usage_rate_cu_hr": 10.0})
    pend_p = qdir / "pending" / "w15_15c2_fail_retry.json"
    assert pend_p.exists()
    assert not (qdir / "tpu_running" / "w15_15c2_fail_retry.json").exists()
    data = json.loads(pend_p.read_text(encoding="utf-8"))
    assert data["status"] == "pending"
    assert data["attempts"] == 1
    assert data["last_error"] == "tpu_worker_exit_2"

    # Re-claim and verify lost session on step_once recovers cleanly back to pending/
    clk.advance(20.0)
    runner.step_once()
    assert (qdir / "tpu_running" / "w15_15c2_fail_retry.json").exists()
    phase["val"] = "lost"
    clk.advance(20.0)
    s_lost = runner.step_once()
    assert s_lost["tpu_live"] is False
    assert pend_p.exists()
    assert not (qdir / "tpu_running" / "w15_15c2_fail_retry.json").exists()
    data2 = json.loads(pend_p.read_text(encoding="utf-8"))
    assert data2["attempts"] == 2
    assert data2["last_error"] == "tpu_session_missing_from_colab_sessions"


def test_tools_bundle_and_remote_job_body_enforce_tpu_rules(tmp_path: Path) -> None:
    """Verify TPU tools bundle has zero secrets and remote job body strips GPU vars + invokes TPU worker."""
    bundle = tpur.build_tpu_tools_bundle(tmp_path / "stage")
    with tarfile.open(bundle, "r:gz") as tf:
        names = tf.getnames()
    assert "colab_af3h_tpu_worker.py" in names
    assert "colab_af3h_worker.py" in names
    assert all("af3.bin" not in n.lower() and "rclone" not in n.lower() for n in names)

    body = tpur.build_remote_tpu_af3h_job_body(
        {"job_id": "w15_15c2_c2_02"},
        gdrive_cache_remote="gdrive:af3_colab_cache",
    )
    assert "unset XLA_PYTHON_CLIENT_PREALLOCATE TF_FORCE_UNIFIED_MEMORY XLA_PYTHON_CLIENT_MEM_FRACTION CUDA_VISIBLE_DEVICES XLA_FLAGS" in body
    assert "export JAX_PLATFORMS=tpu" in body
    assert "colab_af3h_tpu_worker.py --mode af3h --tpu-accelerator V6E1" in body
    assert "--buckets 256,512,768,1024,1536" in body
    assert "V5E1" not in body


def test_warmup_lifecycle_and_refuses_v5e1_session_adoption(tmp_path: Path) -> None:
    """Verify detached pre-warm -> TpuDevice verify -> dispatch flow, and strict rejection of V5E1 hardware."""
    qdir = tmp_path / "pool_queue"
    _write_fake_af3h_job(qdir, tmp_path, "w15_15c2_warm_test", max_tokens=432, binder_len=124)
    clk = FakeClock()

    # 1. If colab sessions reports Hardware: V5E1 under session name, runner MUST refuse to adopt/run
    def v5e_runner(
        cmd: list[str],
        text: bool = True,
        capture_output: bool = True,
        timeout: float | None = None,
        input: str | None = None,
        env: dict[str, str] | None = None,
    ):
        sub = next((c for c in cmd if c in ("sessions", "usage", "new", "exec")), "")
        if sub == "sessions":
            return types.SimpleNamespace(
                returncode=0,
                stdout="[w15-tpu-v6e1] ep_bad | Hardware: V5E1 | Shape: Standard | Variant: TPU\n",
                stderr="",
            )
        if sub == "usage":
            return types.SimpleNamespace(returncode=0, stdout="Current balance: 2400.0 CU\n", stderr="")
        if sub == "new":
            assert cmd[cmd.index("--tpu") + 1] == "V6E1"
            return types.SimpleNamespace(returncode=1, stdout="", stderr="503 Service Unavailable")
        raise AssertionError(f"Must never exec on V5E1 session! cmd={cmd}")

    r_bad = tpur.ColabTpuV6E1Runner(
        queue_dir=qdir,
        status_json=tmp_path / "bad_status.json",
        log_path=tmp_path / "bad.log",
        colab_bin=Path("colab"),
        colab_config=tmp_path / "sess.json",
        no_gdrive_cache=True,
        runner=v5e_runner,
        clock_fn=clk,
        sleep_fn=lambda _s: None,
    )
    sb = r_bad.step_once()
    assert sb["tpu_live"] is False
    assert "forbidden" in (sb["last_probe_error"] or "").lower()
    assert (qdir / "pending" / "w15_15c2_warm_test.json").exists()

    # 2. Pre-warm V6E1 session -> WARMING -> post-warm TpuDevice verify -> claim -> RUNNING
    warm_done = {"val": False}
    af3_bin_dummy = tmp_path / "af3.bin"
    af3_bin_dummy.write_bytes(b"weights")

    def warm_runner(
        cmd: list[str],
        text: bool = True,
        capture_output: bool = True,
        timeout: float | None = None,
        input: str | None = None,
        env: dict[str, str] | None = None,
    ):
        sub = next((c for c in cmd if c in ("sessions", "usage", "exec", "upload")), "")
        if sub == "sessions":
            return types.SimpleNamespace(
                returncode=0,
                stdout="[w15-tpu-v6e1] ep_v6 | Hardware: V6E1 | Shape: Standard | Variant: TPU\n",
                stderr="",
            )
        if sub == "usage":
            return types.SimpleNamespace(returncode=0, stdout="Current balance: 2400.0 CU\nUsage rate: 5.0 CU/hr\n", stderr="")
        if sub == "upload":
            return types.SimpleNamespace(returncode=0, stdout="UPLOAD_OK", stderr="")
        if sub == "exec":
            body = input or ""
            if "__TPU_PROBE_JSON__" in body:
                if not warm_done["val"]:
                    return types.SimpleNamespace(
                        returncode=0,
                        stdout='__TPU_PROBE_JSON__={"warm_af3_tpu": false, "tpu_device_present": false, "device_kind": "", "hbm_gb": null, "pre_warm_pending_jax": true, "error": "No module named jax"}\n',
                        stderr="",
                    )
                return types.SimpleNamespace(
                    returncode=0,
                    stdout='__TPU_PROBE_JSON__={"warm_af3_tpu": true, "tpu_device_present": true, "device_kind": "TPU v6e", "hbm_gb": 32.0, "pre_warm_pending_jax": false, "error": null}\n',
                    stderr="",
                )
            if "__EXIT_CODE__" in body:
                warm_done["val"] = True
                return types.SimpleNamespace(returncode=0, stdout="__EXIT_CODE__=0\n__ALIVE__=0\n__LOG_LINES__=1\nWARM_OK\n", stderr="")
            return types.SimpleNamespace(returncode=0, stdout="OK\n", stderr="")
        raise AssertionError(f"Unexpected cmd: {cmd}")

    r_ok = tpur.ColabTpuV6E1Runner(
        queue_dir=qdir,
        status_json=tmp_path / "ok_status.json",
        log_path=tmp_path / "ok.log",
        colab_bin=Path("colab"),
        colab_config=tmp_path / "sess.json",
        no_gdrive_cache=True,
        af3_bin_cache=af3_bin_dummy,
        runner=warm_runner,
        clock_fn=clk,
        sleep_fn=lambda _s: None,
    )
    # Monkeypatch ensure_local_af3_bin_cached via attribute on af3h if needed? Already exists on disk at af3_bin_dummy (>0 bytes? Wait: check >100MB check!)
    assert af3_bin_dummy.exists()
    # Ensure check doesn't hit scp by patching ensure_local_af3_bin_cached in module
    orig_ensure = tpur.af3h.ensure_local_af3_bin_cached
    tpur.af3h.ensure_local_af3_bin_cached = lambda local_cache, work_src: af3_bin_dummy
    try:
        s1 = r_ok.step_once()
        assert s1["state"] == "WARMING"
        assert (qdir / "pending" / "w15_15c2_warm_test.json").exists()

        clk.advance(20.0)
        s2 = r_ok.step_once()
        assert s2["tpu_verified"] is True
        assert s2["warm_af3_tpu"] is True
        assert s2["state"] == "RUNNING"
        assert (qdir / "tpu_running" / "w15_15c2_warm_test.json").exists()
    finally:
        tpur.af3h.ensure_local_af3_bin_cached = orig_ensure


def test_proactive_v6e1_grab_popup_and_targetless_apo_bundle(tmp_path: Path) -> None:
    """Verify proactive V6E1 grab when pending/ is empty, TPU v6 lite adoption, popup callback, and apo bundle."""
    qdir = tmp_path / "pool_queue"
    status_p = tmp_path / "tpu_status.json"
    log_p = tmp_path / "tpu_runner.log"
    clk = FakeClock()
    popups: list[dict] = []
    allocated = {"val": False}

    def fake_runner(
        cmd: list[str],
        text: bool = True,
        capture_output: bool = True,
        timeout: float | None = None,
        input: str | None = None,
        env: dict[str, str] | None = None,
    ):
        sub = next((c for c in cmd if c in ("sessions", "usage", "new", "exec")), "")
        if sub == "sessions":
            if not allocated["val"]:
                return types.SimpleNamespace(returncode=0, stdout="", stderr="")
            return types.SimpleNamespace(
                returncode=0,
                stdout="[w15-tpu-v6e1] ep_v6 | Hardware: V6E1 | Shape: Standard | Variant: TPU\n",
                stderr="",
            )
        if sub == "new":
            allocated["val"] = True
            return types.SimpleNamespace(returncode=0, stdout="Created w15-tpu-v6e1\n", stderr="")
        if sub == "usage":
            return types.SimpleNamespace(returncode=0, stdout="Current balance: 2200.0 CU\nUsage rate: 5.0 CU/hr\n", stderr="")
        if sub == "exec":
            body = input or ""
            if "__TPU_PROBE_JSON__" in body:
                return types.SimpleNamespace(
                    returncode=0,
                    stdout='__TPU_PROBE_JSON__={"warm_af3_tpu": false, "tpu_device_present": true, "device_kind": "TPU v6 lite", "hbm_gb": 32.0, "pre_warm_pending_jax": false, "error": null}\n',
                    stderr="",
                )
            return types.SimpleNamespace(returncode=0, stdout="OK\n", stderr="")
        raise AssertionError(f"Unexpected cmd: {cmd}")

    runner = tpur.ColabTpuV6E1Runner(
        queue_dir=qdir,
        status_json=status_p,
        log_path=log_p,
        colab_bin=Path("colab"),
        colab_config=tmp_path / "sess.json",
        no_gdrive_cache=True,
        proactive_alloc=True,
        notify_desktop_popup=True,
        popup_notify_fn=popups.append,
        runner=fake_runner,
        clock_fn=clk,
        sleep_fn=lambda _s: None,
    )
    # Empty pending/ still proactively grabs V6E1 and fires desktop popup (no iMessage)
    snap = runner.step_once()
    assert snap["proactive_alloc"] is True
    assert snap["notify_desktop_popup"] is True
    assert snap["tpu_live"] is True
    assert snap["tpu_verified"] is True
    assert snap["tpu_device_kind"] == "TPU v6 lite"
    assert snap["state"] == "IDLE"
    assert len(popups) == 1
    assert popups[0]["tpu_accelerator"] == "V6E1"
    assert popups[0]["device_kind"] == "TPU v6 lite"
    assert popups[0]["source"] == "allocated"

    # Second tick does NOT duplicate popup
    clk.advance(20.0)
    runner.step_once()
    assert len(popups) == 1

    # Targetless apo 3x trimer AF3H bundle builds cleanly without Sushi4 inputs
    apo_cfg = tmp_path / "apo_3x_cfg.json"
    apo_cfg.write_text(json.dumps({"job": "w15_15c2_apo_3x", "oligo": "AAA+", "binder_length": 120}), encoding="utf-8")
    apo_job = {
        "job_id": "w15_15c2_apo_3x",
        "job_type": "af3h",
        "config_json": str(apo_cfg),
        "max_tokens": 360,
    }
    assert tpur.is_tpu_eligible_af3h_job(apo_job) is True
    bundle = tpur.prepare_tpu_af3h_job_bundle(apo_job, tmp_path / "stage_apo")
    with tarfile.open(bundle, "r:gz") as tf:
        bnames = tf.getnames()
    assert "inputs/af3h_config.json" in bnames
    assert not any("sushi4" in n.lower() for n in bnames)

