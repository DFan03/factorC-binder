#!/usr/bin/env python3
"""100%-mocked unit tests for `run_work_queue.py` (polite work-server GPU queue runner)."""
from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_work_queue as wq  # noqa: E402


@pytest.fixture(autouse=True)
def _forbid_real_subprocess(monkeypatch: pytest.MonkeyPatch) -> None:
    def _deny(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"FORBIDDEN unmocked subprocess call: {args!r}")

    monkeypatch.setattr(subprocess, "run", _deny)
    monkeypatch.setattr(wq.subprocess, "run", _deny)


def _mk_proc(rc: int = 0, stdout: str = "", stderr: str = "") -> types.SimpleNamespace:
    return types.SimpleNamespace(returncode=rc, stdout=stdout, stderr=stderr)


def test_polite_gpu_check_waits_for_qianxi_and_handles_idle_codon_worker() -> None:
    # 1) Active qianxi gmx + idle codon_worker -> MUST wait!
    def _runner_busy(cmd: list[str], **_kw: Any) -> Any:
        if cmd[0] == "nvidia-smi" and "--query-gpu=" in cmd[1]:
            return _mk_proc(0, "87, 1411, 81920\n")
        if cmd[0] == "nvidia-smi" and "--query-compute-apps=" in cmd[1]:
            return _mk_proc(0, "338848, /opt/soft/gromacs/2024.2/bin/gmx, 454\n3927538, /opt/soft/anaconda3/envs/codon_transformer/bin/python, 920\n")
        if cmd[0] == "ps":
            return _mk_proc(
                0,
                "338848 qianxi 799.0 /opt/soft/gromacs/2024.2/bin/gmx mdrun\n"
                "3927538 cl_1 0.0 /opt/soft/anaconda3/envs/codon_transformer/bin/python -u /data/cl_1/my_file/AI_tools_web_claude/codon_worker.py\n",
            )
        raise AssertionError(cmd)

    free, rep = wq.check_work_gpu_free(runner=_runner_busy, current_user="<USER>")
    assert free is False
    assert "87.0%" in rep["reason"]

    # 2) qianxi finishes; only idle codon_worker (0.0% CPU, 2% GPU) remains -> FREE!
    def _runner_only_idle_codon(cmd: list[str], **_kw: Any) -> Any:
        if cmd[0] == "nvidia-smi" and "--query-gpu=" in cmd[1]:
            return _mk_proc(0, "2, 928, 81920\n")
        if cmd[0] == "nvidia-smi" and "--query-compute-apps=" in cmd[1]:
            return _mk_proc(0, "3927538, /opt/soft/anaconda3/envs/codon_transformer/bin/python, 920\n")
        if cmd[0] == "ps":
            return _mk_proc(0, "3927538 cl_1 0.0 /opt/soft/anaconda3/envs/codon_transformer/bin/python -u /data/cl_1/codon_worker.py\n")
        raise AssertionError(cmd)

    free2, rep2 = wq.check_work_gpu_free(runner=_runner_only_idle_codon, current_user="<USER>")
    assert free2 is True
    assert len(rep2["ignored_idle_residents"]) == 1

    # 3) codon_worker actively computing (pcpu 120%) -> MUST wait!
    def _runner_active_codon(cmd: list[str], **_kw: Any) -> Any:
        if cmd[0] == "nvidia-smi" and "--query-gpu=" in cmd[1]:
            return _mk_proc(0, "10, 928, 81920\n")
        if cmd[0] == "nvidia-smi" and "--query-compute-apps=" in cmd[1]:
            return _mk_proc(0, "3927538, /opt/soft/anaconda3/envs/codon_transformer/bin/python, 920\n")
        if cmd[0] == "ps":
            return _mk_proc(0, "3927538 cl_1 120.0 /opt/soft/anaconda3/envs/codon_transformer/bin/python -u /data/cl_1/codon_worker.py\n")
        raise AssertionError(cmd)

    free3, rep3 = wq.check_work_gpu_free(runner=_runner_active_codon, current_user="<USER>")
    assert free3 is False
    assert "foreign_gpu_vram" in rep3["reason"]

    # 4) Another unknown foreign PID > 200 MiB even at 0% util -> MUST wait!
    def _runner_other_foreign(cmd: list[str], **_kw: Any) -> Any:
        if cmd[0] == "nvidia-smi" and "--query-gpu=" in cmd[1]:
            return _mk_proc(0, "0, 500, 81920\n")
        if cmd[0] == "nvidia-smi" and "--query-compute-apps=" in cmd[1]:
            return _mk_proc(0, "99999, python, 450\n")
        if cmd[0] == "ps":
            return _mk_proc(0, "99999 bob 1.0 python train.py\n")
        raise AssertionError(cmd)

    free4, rep4 = wq.check_work_gpu_free(runner=_runner_other_foreign, current_user="<USER>")
    assert free4 is False
    assert "bob:99999" in rep4["reason"]


def test_path_translation_and_rfd4_yaml_rewriting(tmp_path: Path) -> None:
    assert wq.translate_repo_path("<HOME>/protein-design/factorC-binder/glyco_binders/x") == Path(
        "<DATA_ROOT>/protein-design/glyco_binders/x"
    )
    local_repo = tmp_path / "local_repo"
    work_repo = tmp_path / "work_repo"
    in_rfd4 = work_repo / "glyco_binders" / "runs" / "r1" / "colab_rfd4_inputs" / "s01"
    in_rfd4.mkdir(parents=True)
    (in_rfd4 / "ann_s01.cif").write_text("data_test\n", encoding="utf-8")
    (in_rfd4 / "spec_s01.yaml").write_text(
        "s01:\n  input: /content/rfd4/inputs/ann_s01.cif\n  input_as_annotated_cif: true\n",
        encoding="utf-8",
    )
    job = {
        "job_id": "rfd4_s01",
        "job_type": "rfd4",
        "input_dir": str(local_repo / "glyco_binders" / "runs" / "r1" / "colab_rfd4_inputs" / "s01"),
        "output_dir": str(local_repo / "glyco_binders" / "runs" / "r1" / "colab_rfd4_out" / "s01"),
        "rfd4_params": {
            "overrides": ["inputs=/content/rfd4/inputs/spec_s01.yaml", "run_name_=rfd4_s01"],
            "num_replicates": 16,
            "seed": 42,
        },
    }
    stage_dir = tmp_path / "stage"
    cmd, out_dir = wq.build_rfd4_work_cmd(
        job,
        stage_dir=stage_dir,
        batch_size=4,
        local_root=str(local_repo),
        work_root=str(work_repo),
    )
    assert out_dir == work_repo / "glyco_binders" / "runs" / "r1" / "colab_rfd4_out" / "s01"
    staged_in = stage_dir / "rfd4_s01" / "rfd4_inputs"
    assert f"inputs={staged_in / 'spec_s01.yaml'}" in cmd
    assert str(staged_in / "ann_s01.cif") in (staged_in / "spec_s01.yaml").read_text(encoding="utf-8")


def test_work_queue_runner_drains_in_priority_order_after_wait(tmp_path: Path) -> None:
    qdir = tmp_path / "work_queue"
    local_repo = tmp_path / "local_repo"
    work_repo = tmp_path / "work_repo"
    (qdir / "pending").mkdir(parents=True)

    # Create dummy inputs under work_repo
    af3_in = work_repo / "af3_in"
    af3_in.mkdir(parents=True)
    (af3_in / "a.json").write_text("{}", encoding="utf-8")

    rfd4_in = work_repo / "rfd4_in"
    rfd4_in.mkdir(parents=True)
    (rfd4_in / "spec.yaml").write_text("x:\n  input: /content/rfd4/inputs/a.cif\n", encoding="utf-8")
    (rfd4_in / "a.cif").write_text("data_a\n", encoding="utf-8")

    md_struct = work_repo / "md_in" / "model.cif"
    md_struct.parent.mkdir(parents=True)
    md_struct.write_text("data_m\n", encoding="utf-8")
    md_json = work_repo / "md_in" / "in.json"
    md_json.write_text("{}", encoding="utf-8")

    jobs = [
        {
            "job_id": "md_low",
            "job_type": "md",
            "priority": "backfill",
            "priority_score": 10,
            "created_utc": "2026-12-02T01:00:00Z",
            "input_struct": str(local_repo / "md_in" / "model.cif"),
            "af3_json": str(local_repo / "md_in" / "in.json"),
            "output_dir": str(local_repo / "out_md"),
            "md_params": {"duration_ns": 50.0, "binder_chains": "B,C,D", "target_chain": "A"},
        },
        {
            "job_id": "af3_top",
            "job_type": "af3_validate",
            "priority": "high",
            "priority_score": 500,
            "created_utc": "2026-12-02T02:00:00Z",
            "input_dir": str(local_repo / "af3_in"),
            "output_dir": str(local_repo / "out_af3"),
            "buckets": [768, 1024],
        },
        {
            "job_id": "rfd4_mid",
            "job_type": "rfd4",
            "priority": "high",
            "priority_score": 290,
            "created_utc": "2026-12-02T01:30:00Z",
            "input_dir": str(local_repo / "rfd4_in"),
            "output_dir": str(local_repo / "out_rfd4"),
            "rfd4_params": {"overrides": ["inputs=/content/rfd4/inputs/spec.yaml"], "num_replicates": 16, "seed": 7},
        },
    ]
    for j in jobs:
        (qdir / "pending" / f"{j['job_id']}.json").write_text(json.dumps(j), encoding="utf-8")

    gpu_busy = [True]
    executed: list[str] = []

    def _mock_runner(cmd: list[str], **kw: Any) -> Any:
        if cmd[0] == "nvidia-smi" and "--query-gpu=" in cmd[1]:
            return _mk_proc(0, "85, 1400, 81920\n" if gpu_busy[0] else "0, 920, 81920\n")
        if cmd[0] == "nvidia-smi" and "--query-compute-apps=" in cmd[1]:
            return _mk_proc(0, "338, gmx, 454\n" if gpu_busy[0] else "3927, python, 920\n")
        if cmd[0] == "ps":
            if gpu_busy[0]:
                return _mk_proc(0, "338 qianxi 700.0 /opt/soft/gromacs/bin/gmx\n")
            return _mk_proc(0, "3927 cl_1 0.0 /opt/soft/python codon_worker.py\n")
        if "run_alphafold.py" in " ".join(cmd):
            executed.append("af3_top")
            return _mk_proc(0)
        if "rfd4-generate" in cmd[0]:
            executed.append("rfd4_mid")
            return _mk_proc(0)
        if "run_wave15_complex_openmm_md" in " ".join(cmd):
            executed.append("md_low")
            return _mk_proc(wq.EARLY_STOP_EXIT_CODE)
        raise AssertionError(f"Unexpected cmd: {cmd}")

    runner = wq.WorkQueueRunner(
        queue_dir=qdir,
        status_json=tmp_path / "status.json",
        local_repo_root=str(local_repo),
        work_repo_root=str(work_repo),
        runner=_mock_runner,
        sleep_fn=lambda _s: None,
    )

    # Tick 1: GPU busy -> waits politely, nothing executed
    st1 = runner.step_once()
    assert st1["state"] == "WAITING_FOR_GPU"
    assert st1["queue_counts"]["pending"] == 3
    assert executed == []

    # GPU frees up -> run_forever drains all 3 in exact descending priority order (500 -> 290 -> 10)
    gpu_busy[0] = False
    st_end = runner.run_forever(max_jobs=3)
    assert executed == ["af3_top", "rfd4_mid", "md_low"]
    assert st_end["queue_counts"]["pending"] == 0
    assert st_end["queue_counts"]["done"] == 3
    assert st_end["queue_counts"]["failed"] == 0
    md_done = json.loads((qdir / "done" / "md_low.json").read_text(encoding="utf-8"))
    assert md_done["status"] == "done_early_stop"


def test_af3_work_env_prepends_af3_bin_and_sets_xla_flags(tmp_path: Path) -> None:
    env = wq.build_af3_work_env(
        af3_py=Path("/opt/soft/anaconda3/envs/af3/bin/python"),
        tmpdir=tmp_path / "tmp",
        base_env={"PATH": "/usr/local/cuda-12.1/bin:/usr/bin"},
    )
    assert env["PATH"].split(":")[0] == "/opt/soft/anaconda3/envs/af3/bin"
    assert "--xla_gpu_enable_triton_gemm=false" in env["XLA_FLAGS"]
    assert "--xla_gpu_cuda_data_dir=/opt/soft/anaconda3/envs/af3" in env["XLA_FLAGS"]
    assert env["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    assert env["TMPDIR"] == str(tmp_path / "tmp")

    captured_env: dict[str, str] = {}

    def _mock_af3_runner(cmd: list[str], **kw: Any) -> Any:
        captured_env.update(kw.get("env") or {})
        return _mk_proc(0)

    local_repo = tmp_path / "local"
    work_repo = tmp_path / "work"
    rc, _ = wq.execute_work_job(
        {
            "job_id": "af3_ptx_test",
            "job_type": "af3_validate",
            "input_dir": str(local_repo / "in"),
            "output_dir": str(local_repo / "out"),
        },
        stage_dir=tmp_path / "stage",
        log_path=tmp_path / "af3.log",
        local_root=str(local_repo),
        work_root=str(work_repo),
        runner=_mock_af3_runner,
    )
    assert rc == 0
    assert captured_env["PATH"].split(":")[0] == "/opt/soft/anaconda3/envs/af3/bin"
    assert "--xla_gpu_cuda_data_dir=/opt/soft/anaconda3/envs/af3" in captured_env["XLA_FLAGS"]
    assert captured_env["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
