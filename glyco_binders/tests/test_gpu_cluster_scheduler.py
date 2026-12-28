#!/usr/bin/env python3
"""100%-mocked unit tests for `gpu_cluster_scheduler.py` (zero live SSH/GPU)."""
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

import gpu_cluster_scheduler as gcs  # noqa: E402


@pytest.fixture(autouse=True)
def _forbid_real_subprocess(monkeypatch: pytest.MonkeyPatch) -> None:
    def _deny(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"FORBIDDEN unmocked subprocess call: {args!r}")

    monkeypatch.setattr(subprocess, "run", _deny)
    monkeypatch.setattr(gcs.subprocess, "run", _deny)


def _mk_proc(rc: int = 0, stdout: str = "", stderr: str = "") -> types.SimpleNamespace:
    return types.SimpleNamespace(returncode=rc, stdout=stdout, stderr=stderr)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def test_foreign_user_detection_and_idle_codon_worker() -> None:
    work = gcs.DEFAULT_HOSTS["work"]
    running = [{"job_id": "md_18", "assigned_slot": "work:0", "remote_pid": 640351}]

    # 1) qianxi gmx active + idle codon_worker + our #18 -> contested=True, codon ignored!
    def _ssh_contested(target: str, cmd: str, **_kw: Any) -> Any:
        assert target == "work"
        out = "\n".join(
            [
                "===GPU_OUT===",
                "0, GPU-W0, 100, 2023, 81920, NVIDIA A100-SXM4-80GB",
                "GPU_RC=0",
                "===APPS_OUT===",
                "640351, GPU-W0, python, 606",
                "641022, GPU-W0, gmx, 454",
                "3927538, GPU-W0, python, 920",
                "APPS_RC=0",
                "===PS_OUT===",
                "640351 462775 <USER> 99.0 <DATA_ROOT>/miniforge3/envs/afhall/bin/python -u md",
                "641022 634418 qianxi 99.0 /opt/soft/gromacs/2024.2/bin/gmx mdrun",
                "3927538 3038546 cl_1 0.0 /opt/soft/anaconda3/envs/codon_transformer/bin/python -u /data/cl_1/codon_worker.py",
            ]
        )
        return _mk_proc(0, out)

    p1 = gcs.probe_host_gpus(work, running_jobs_on_host=running, capabilities=["md", "af3_validate"], ssh_fn=_ssh_contested)
    sl1 = p1["slots"]["work:0"]
    assert sl1["contested"] is True
    assert sl1["free"] is False
    assert [a["user"] for a in sl1["active_foreign_apps"]] == ["qianxi"]
    assert len(sl1["ignored_idle_residents"]) == 1

    # 2) qianxi finishes while #18 still runs at 99% GPU and codon_worker stays idle -> contested=False!
    def _ssh_qianxi_done(target: str, cmd: str, **_kw: Any) -> Any:
        out = "\n".join(
            [
                "===GPU_OUT===",
                "0, GPU-W0, 99, 1526, 81920, NVIDIA A100-SXM4-80GB",
                "GPU_RC=0",
                "===APPS_OUT===",
                "640351, GPU-W0, python, 606",
                "3927538, GPU-W0, python, 920",
                "APPS_RC=0",
                "===PS_OUT===",
                "640351 462775 <USER> 99.0 <DATA_ROOT>/miniforge3/envs/afhall/bin/python -u md",
                "3927538 3038546 cl_1 0.0 /opt/soft/anaconda3/envs/codon_transformer/bin/python -u /data/cl_1/codon_worker.py",
            ]
        )
        return _mk_proc(0, out)

    p2 = gcs.probe_host_gpus(work, running_jobs_on_host=running, capabilities=["md", "af3_validate"], ssh_fn=_ssh_qianxi_done)
    sl2 = p2["slots"]["work:0"]
    assert sl2["contested"] is False
    assert sl2["free"] is False  # busy with our #18
    assert len(sl2["ignored_idle_residents"]) == 1

    # 3) #18 finished, codon_worker wakes up (pcpu 120%) -> NOT free!
    def _ssh_codon_active(target: str, cmd: str, **_kw: Any) -> Any:
        out = "\n".join(
            [
                "===GPU_OUT===",
                "0, GPU-W0, 10, 920, 81920, NVIDIA A100-SXM4-80GB",
                "GPU_RC=0",
                "===APPS_OUT===",
                "3927538, GPU-W0, python, 920",
                "APPS_RC=0",
                "===PS_OUT===",
                "3927538 3038546 cl_1 120.0 /opt/soft/anaconda3/envs/codon_transformer/bin/python -u /data/cl_1/codon_worker.py",
            ]
        )
        return _mk_proc(0, out)

    p3 = gcs.probe_host_gpus(work, running_jobs_on_host=[], capabilities=["md", "af3_validate"], ssh_fn=_ssh_codon_active)
    sl3 = p3["slots"]["work:0"]
    assert sl3["free"] is False
    assert sl3["contested"] is True


def test_nvml_mismatch_never_marks_idle_and_emits_once(tmp_path: Path) -> None:
    qdir = tmp_path / "cluster_queue"
    status_p = tmp_path / "cluster_status.json"
    events_p = tmp_path / "cluster_events.jsonl"
    nvml_bad = [True]

    def _mock_ssh(target: str, cmd: str, **_kw: Any) -> Any:
        if "capabilities" in cmd:
            caps = ["md"] if target == "cloud" else ["md", "af3_validate", "rfd4"]
            return _mk_proc(0, json.dumps({"capabilities": caps}))
        if target == "cloud":
            if nvml_bad[0]:
                out = "\n".join(
                    [
                        "===GPU_OUT===",
                        "Failed to initialize NVML: Driver/library version mismatch",
                        "GPU_RC=18",
                        "===APPS_OUT===",
                        "Failed to initialize NVML: Driver/library version mismatch",
                        "APPS_RC=18",
                        "===PS_OUT===",
                        "13138 13134 <USER> 99.0 /data/miniforge3/envs/openmm/bin/python -u run_one_md.py md_20",
                    ]
                )
                return _mk_proc(0, out)
            out = "\n".join(
                [
                    "===GPU_OUT===",
                    "0, GPU-C0, 0, 10, 24564, NVIDIA GeForce RTX 4090",
                    "1, GPU-C1, 0, 10, 24564, NVIDIA GeForce RTX 4090",
                    "2, GPU-C2, 0, 10, 24564, NVIDIA GeForce RTX 4090",
                    "3, GPU-C3, 0, 10, 24564, NVIDIA GeForce RTX 4090",
                    "GPU_RC=0",
                    "===APPS_OUT===",
                    "APPS_RC=0",
                    "===PS_OUT===",
                    "13138 13134 <USER> 99.0 /data/miniforge3/envs/openmm/bin/python -u run_one_md.py md_20",
                ]
            )
            return _mk_proc(0, out)
        # work busy with foreign user so no spillover
        out = "\n".join(
            [
                "===GPU_OUT===",
                "0, GPU-W0, 88, 1400, 81920, NVIDIA A100-SXM4-80GB",
                "GPU_RC=0",
                "===APPS_OUT===",
                "641022, GPU-W0, gmx, 454",
                "APPS_RC=0",
                "===PS_OUT===",
                "641022 1 qianxi 99.0 /opt/soft/gromacs/2024.2/bin/gmx mdrun",
            ]
        )
        return _mk_proc(0, out)

    sched = gcs.GPUClusterScheduler(
        queue_dir=qdir,
        status_json=status_p,
        events_jsonl=events_p,
        ssh_fn=_mock_ssh,
        rsync_fn=lambda *_a, **_kw: _mk_proc(0),
        sleep_fn=lambda _s: None,
    )
    sched.adopt_jobs([
        {"job_id": "md_20", "job_type": "md", "assigned_slot": "cloud:0", "host": "cloud", "gpu_idx": 0, "remote_pid": 13138}
    ])
    # Queue an extra MD job; MUST NOT dispatch to cloud while NVML mismatch is active!
    (qdir / "pending" / "md_new.json").write_text(
        json.dumps({"job_id": "md_new", "job_type": "md", "priority_score": 200, "input_struct": "/x/m.cif", "output_dir": "/x/o"}),
        encoding="utf-8",
    )

    st1 = sched.step_once()
    for i in range(4):
        assert st1["slots"][f"cloud:{i}"]["nvml_error"] is True
        assert st1["slots"][f"cloud:{i}"]["free"] is False
        assert st1["slots"][f"cloud:{i}"]["dispatch_eligible"] is False
    assert st1["slots"]["cloud:0"]["managed_pids"] == [13138]
    assert st1["queue_counts"]["pending"] == 1

    # Second tick still mismatched -> HOST_NVML_MISMATCH emitted ONCE only
    sched.step_once()
    evs = _read_jsonl(events_p)
    assert [e["event"] for e in evs].count("HOST_NVML_MISMATCH") == 1

    # Rebooted cloud recovers -> HOST_NVML_RECOVERED emitted
    nvml_bad[0] = False
    st3 = sched.step_once()
    assert st3["hosts"]["cloud"]["nvml_error"] is False
    assert any(e["event"] == "HOST_NVML_RECOVERED" for e in _read_jsonl(events_p))


def test_hardware_aware_routing_4090_vs_a100() -> None:
    slots = {
        "cloud:0": {"slot_id": "cloud:0", "host": "cloud", "tier": "4090", "capabilities": ["md", "af3_validate"], "free": True, "dispatch_eligible": True, "nvml_error": False, "contested": False},
        "cloud:1": {"slot_id": "cloud:1", "host": "cloud", "tier": "4090", "capabilities": ["md", "af3_validate"], "free": True, "dispatch_eligible": True, "nvml_error": False, "contested": False},
        "work:0": {"slot_id": "work:0", "host": "work", "tier": "A100", "capabilities": ["md", "af3_validate", "rfd4"], "free": True, "dispatch_eligible": True, "nvml_error": False, "contested": False},
    }
    # MD prefers 4090 first
    assert gcs.select_slot_for_job({"job_id": "m1", "job_type": "md"}, slots) == "cloud:0"
    # AF3 <= 1200 prefers 4090 if AF3-capable
    assert gcs.select_slot_for_job({"job_id": "a_sm", "job_type": "af3_validate", "max_tokens": 840}, slots) == "cloud:0"
    # AF3 > 1200 MUST go to work:0 A100
    assert gcs.select_slot_for_job({"job_id": "a_lg", "job_type": "af3_validate", "max_tokens": 1600}, slots) == "work:0"
    # RFD4 goes to work:0
    assert gcs.select_slot_for_job({"job_id": "r1", "job_type": "rfd4"}, slots) == "work:0"

    # When 4090s lack af3_validate, AF3 <= 1200 routes cleanly to work:0
    for k in ("cloud:0", "cloud:1"):
        slots[k]["capabilities"] = ["md"]
    assert gcs.select_slot_for_job({"job_id": "a_sm", "job_type": "af3_validate", "max_tokens": 840}, slots) == "work:0"

    # MD spills over to work:0 ONLY when ALL 4090s are busy/unavailable
    slots["cloud:0"]["free"] = False
    slots["cloud:0"]["dispatch_eligible"] = False
    # cloud:1 is still free -> MD still picks cloud:1 (NOT work:0)
    assert gcs.select_slot_for_job({"job_id": "m1", "job_type": "md"}, slots) == "cloud:1"
    slots["cloud:1"]["free"] = False
    slots["cloud:1"]["dispatch_eligible"] = False
    assert gcs.select_slot_for_job({"job_id": "m1", "job_type": "md"}, slots) == "work:0"


def test_checkpoint_migration_and_live_adoption_and_drain(tmp_path: Path) -> None:
    qdir = tmp_path / "cluster_queue"
    status_p = tmp_path / "cluster_status.json"
    events_p = tmp_path / "cluster_events.jsonl"
    local_repo = tmp_path / "local_repo"
    remote_repo = tmp_path / "remote_repo"
    (local_repo / "af3_in").mkdir(parents=True)
    (local_repo / "af3_in" / "x.json").write_text("{}", encoding="utf-8")

    state = {
        "cloud2_free": False,
        "md18_alive_work": True,
        "md18_alive_cloud": False,
        "md18_done_cloud": False,
        "af3_alive_work": False,
        "af3_done_work": False,
        "qianxi_alive": True,
        "ssh_cmds": [],
        "rsync_cmds": [],
    }

    def _mock_ssh(target: str, cmd: str, **_kw: Any) -> Any:
        state["ssh_cmds"].append((target, cmd))
        if "capabilities" in cmd:
            caps = ["md"] if target == "cloud" else ["md", "af3_validate", "rfd4"]
            return _mk_proc(0, json.dumps({"capabilities": caps}))
        if "kill -TERM 640351" in cmd:
            state["md18_alive_work"] = False
            return _mk_proc(0)
        if "kill -0 640351" in cmd:
            return _mk_proc(0, "EXITED\n" if not state["md18_alive_work"] else "ALIVE\n")
        if "rsync -az" in cmd:
            return _mk_proc(0)
        if "run_wave15_complex_openmm_md" in cmd and target == "cloud":
            state["md18_alive_cloud"] = True
            return _mk_proc(0, "77701\n")
        if "run_alphafold.py" in cmd and target == "work":
            state["af3_alive_work"] = True
            return _mk_proc(0, "88801\n")
        if "cat " in cmd and "exit_code.txt" in cmd:
            return _mk_proc(0, "0\n")
        if "wave15_md_summary.json" in cmd:
            return _mk_proc(0, "0\n")
        if "===GPU_OUT===" in cmd and target == "work":
            ps_lines = []
            apps_lines = []
            if state["qianxi_alive"]:
                ps_lines.append("641022 1 qianxi 99.0 /opt/soft/gromacs/bin/gmx mdrun")
                apps_lines.append("641022, GPU-W0, gmx, 454")
            if state["md18_alive_work"]:
                ps_lines.append("640351 462775 <USER> 99.0 python md_18")
                apps_lines.append("640351, GPU-W0, python, 606")
            if state["af3_alive_work"]:
                ps_lines.append("88801 1 <USER> 99.0 python run_alphafold.py")
                apps_lines.append("88801, GPU-W0, python, 12000")
            util = 95 if apps_lines else 0
            return _mk_proc(
                0,
                "\n".join(
                    [
                        "===GPU_OUT===",
                        f"0, GPU-W0, {util}, 2000, 81920, NVIDIA A100-SXM4-80GB",
                        "GPU_RC=0",
                        "===APPS_OUT===",
                        *apps_lines,
                        "APPS_RC=0",
                        "===PS_OUT===",
                        *ps_lines,
                    ]
                ),
            )
        if "===GPU_OUT===" in cmd and target == "cloud":
            ps_lines = [
                "13138 13134 <USER> 99.0 python md_20",
                "13135 1 <USER> 99.0 python md_22",
                "13137 1 <USER> 99.0 python md_2",
            ]
            apps_lines = [
                "13138, GPU-C0, python, 700",
                "13135, GPU-C1, python, 700",
                "13137, GPU-C3, python, 700",
            ]
            u2 = 0
            if not state["cloud2_free"] and not state["md18_alive_cloud"]:
                ps_lines.append("13136 1 <USER> 99.0 python md_6")
                apps_lines.append("13136, GPU-C2, python, 700")
                u2 = 95
            elif state["md18_alive_cloud"]:
                ps_lines.append("77701 1 <USER> 99.0 python md_18")
                apps_lines.append("77701, GPU-C2, python, 700")
                u2 = 95
            return _mk_proc(
                0,
                "\n".join(
                    [
                        "===GPU_OUT===",
                        "0, GPU-C0, 95, 700, 24564, NVIDIA GeForce RTX 4090",
                        "1, GPU-C1, 95, 700, 24564, NVIDIA GeForce RTX 4090",
                        f"2, GPU-C2, {u2}, {700 if u2 else 10}, 24564, NVIDIA GeForce RTX 4090",
                        "3, GPU-C3, 95, 700, 24564, NVIDIA GeForce RTX 4090",
                        "GPU_RC=0",
                        "===APPS_OUT===",
                        *apps_lines,
                        "APPS_RC=0",
                        "===PS_OUT===",
                        *ps_lines,
                    ]
                ),
            )
        return _mk_proc(0)

    def _mock_rsync(cmd: list[str], **_kw: Any) -> Any:
        state["rsync_cmds"].append(cmd)
        return _mk_proc(0)

    sched = gcs.GPUClusterScheduler(
        queue_dir=qdir,
        status_json=status_p,
        events_jsonl=events_p,
        local_repo_root=str(local_repo),
        remote_repo_root=str(remote_repo),
        ssh_fn=_mock_ssh,
        rsync_fn=_mock_rsync,
        sleep_fn=lambda _s: None,
    )

    adopted_specs = [
        {"job_id": "md_20", "job_type": "md", "assigned_slot": "cloud:0", "host": "cloud", "gpu_idx": 0, "remote_pid": 13138, "wrapper_pid": 13134, "output_dir": str(local_repo / "out20")},
        {"job_id": "md_22", "job_type": "md", "assigned_slot": "cloud:1", "host": "cloud", "gpu_idx": 1, "remote_pid": 13135, "output_dir": str(local_repo / "out22")},
        {"job_id": "md_6", "job_type": "md", "assigned_slot": "cloud:2", "host": "cloud", "gpu_idx": 2, "remote_pid": 13136, "output_dir": str(local_repo / "out6")},
        {"job_id": "md_2", "job_type": "md", "assigned_slot": "cloud:3", "host": "cloud", "gpu_idx": 3, "remote_pid": 13137, "output_dir": str(local_repo / "out2")},
        {
            "job_id": "md_18",
            "job_type": "md",
            "assigned_slot": "work:0",
            "host": "work",
            "gpu_idx": 0,
            "remote_pid": 640351,
            "remote_md_work": str(remote_repo / "work_queue/stage/md_18/md_work"),
            "output_dir": str(local_repo / "out18"),
        },
    ]
    assert len(sched.adopt_jobs(adopted_specs)) == 5
    # Idempotent second adoption adds 0; pending job is also skipped by adopt_jobs
    assert sched.adopt_jobs(adopted_specs) == []
    (qdir / "pending" / "md_pending_skip.json").write_text(json.dumps({"job_id": "md_pending_skip"}), encoding="utf-8")
    assert sched.adopt_jobs([{"job_id": "md_pending_skip", "job_type": "md", "assigned_slot": "cloud:0", "host": "cloud", "gpu_idx": 0, "remote_pid": 99999}]) == []
    (qdir / "pending" / "md_pending_skip.json").unlink()

    # Queue an AF3 job (prio 500)
    (qdir / "pending" / "af3_1.json").write_text(
        json.dumps(
            {
                "job_id": "af3_1",
                "job_type": "af3_validate",
                "priority_score": 500,
                "max_tokens": 840,
                "buckets": [768, 1024],
                "input_dir": str(local_repo / "af3_in"),
                "output_dir": str(local_repo / "af3_out"),
            }
        ),
        encoding="utf-8",
    )

    # Tick 1: all 4090s busy, work:0 contested -> #18 stays on work:0 (contested=True)
    st1 = sched.step_once()
    assert st1["queue_counts"]["running"] == 5
    assert st1["queue_counts"]["pending"] == 1
    md18_row = next(r for r in st1["running_jobs"] if r["job_id"] == "md_18")
    assert md18_row["contested"] is True

    # Tick 2: md_6 finishes on cloud:2 -> md_18 migrates from work:0 -> cloud:2!
    state["cloud2_free"] = True
    st2 = sched.step_once()
    md18_row2 = next(r for r in st2["running_jobs"] if r["job_id"] == "md_18")
    assert md18_row2["assigned_slot"] == "cloud:2"
    assert md18_row2["remote_pid"] == 77701
    assert md18_row2["contested"] is False
    evs2 = _read_jsonl(events_p)
    assert any(e["event"] == "JOB_MIGRATED" and e["job_id"] == "md_18" and e["to_slot"] == "cloud:2" for e in evs2)
    assert any(e["event"] == "JOB_DONE" and e["job_id"] == "md_6" for e in evs2)

    # Tick 3: qianxi finishes on work:0 -> af3_1 launches on work:0 with fixed PATH & XLA_FLAGS!
    state["qianxi_alive"] = False
    st3 = sched.step_once()
    assert st3["queue_counts"]["pending"] == 0
    af3_cmds = [c for t, c in state["ssh_cmds"] if t == "work" and "--run_data_pipeline=false" in c]
    assert len(af3_cmds) == 1
    assert "/opt/soft/anaconda3/envs/af3/bin" in af3_cmds[0]
    assert "--xla_gpu_cuda_data_dir=/opt/soft/anaconda3/envs/af3" in af3_cmds[0]
    assert "XLA_PYTHON_CLIENT_PREALLOCATE=false" in af3_cmds[0]

    # Tick 4: af3_1 finishes -> JOB_DONE emitted & outputs pulled via rsync; non-MD jobs never migrate
    state["af3_alive_work"] = False
    sched.step_once()
    evs4 = _read_jsonl(events_p)
    assert any(e["event"] == "JOB_DONE" and e["job_id"] == "af3_1" for e in evs4)
    assert any("af3_out" in " ".join(cmd) for cmd in state["rsync_cmds"])


def test_non_md_job_is_never_migrated_mid_run_and_queue_drains(tmp_path: Path) -> None:
    qdir = tmp_path / "cluster_queue"
    status_p = tmp_path / "cluster_status.json"
    events_p = tmp_path / "cluster_events.jsonl"
    local_repo = tmp_path / "local_repo"
    remote_repo = tmp_path / "remote_repo"
    (local_repo / "af3_in").mkdir(parents=True)
    (local_repo / "af3_in" / "x.json").write_text("{}", encoding="utf-8")

    alive = {"af3": True}

    def _mock_ssh(target: str, cmd: str, **_kw: Any) -> Any:
        if "capabilities" in cmd:
            return _mk_proc(0, json.dumps({"capabilities": ["md", "af3_validate"]}))
        if "kill -TERM" in cmd:
            raise AssertionError("Non-checkpointed AF3 job MUST NOT be killed/migrated!")
        if "cat " in cmd and "exit_code.txt" in cmd:
            return _mk_proc(0, "0\n")
        if "===GPU_OUT===" in cmd and target == "work":
            ps = ["641022 1 qianxi 99.0 gmx mdrun"]
            apps = ["641022, GPU-W0, gmx, 454"]
            if alive["af3"]:
                ps.append("9001 1 <USER> 99.0 python run_alphafold.py")
                apps.append("9001, GPU-W0, python, 10000")
            return _mk_proc(0, "\n".join(["===GPU_OUT===", "0, GPU-W0, 99, 11000, 81920, A100", "GPU_RC=0", "===APPS_OUT===", *apps, "APPS_RC=0", "===PS_OUT===", *ps]))
        if "===GPU_OUT===" in cmd and target == "cloud":
            return _mk_proc(0, "===GPU_OUT===\n0, GPU-C0, 0, 10, 24564, RTX 4090\nGPU_RC=0\n===APPS_OUT===\nAPPS_RC=0\n===PS_OUT===\n")
        return _mk_proc(0)

    sched = gcs.GPUClusterScheduler(
        queue_dir=qdir,
        status_json=status_p,
        events_jsonl=events_p,
        hosts={
            "work": gcs.DEFAULT_HOSTS["work"],
            "cloud": gcs.dataclasses.replace(gcs.DEFAULT_HOSTS["cloud"], gpus=(gcs.DEFAULT_HOSTS["cloud"].gpus[0],)),
        },
        local_repo_root=str(local_repo),
        remote_repo_root=str(remote_repo),
        ssh_fn=_mock_ssh,
        rsync_fn=lambda *_a, **_kw: _mk_proc(0),
        sleep_fn=lambda _s: None,
    )
    sched.adopt_jobs([
        {"job_id": "af3_contested", "job_type": "af3_validate", "assigned_slot": "work:0", "host": "work", "gpu_idx": 0, "remote_pid": 9001, "remote_exit_file": "/x/exit_code.txt", "output_dir": str(local_repo / "out")}
    ])
    st1 = sched.step_once()
    assert st1["queue_counts"]["running"] == 1
    assert st1["running_jobs"][0]["contested"] is True

    alive["af3"] = False
    st2 = sched.step_once()
    assert st2["queue_counts"]["running"] == 0
    evs = _read_jsonl(events_p)
    assert [e["event"] for e in evs] == ["JOB_DONE", "QUEUE_DRAINED"]


def test_reserved_gpus_live_reload_blocks_dispatch_and_migration(tmp_path: Path) -> None:
    qdir = tmp_path / "cluster_queue"
    status_p = tmp_path / "cluster_status.json"
    events_p = tmp_path / "cluster_events.jsonl"
    local_repo = tmp_path / "local_repo"
    remote_repo = tmp_path / "remote_repo"
    (local_repo / "inputs").mkdir(parents=True)
    (local_repo / "inputs" / "m.pdb").write_text("ATOM\nEND\n", encoding="utf-8")

    (qdir / "pending").mkdir(parents=True, exist_ok=True)
    reserved_p = qdir / "reserved_gpus.json"
    reserved_p.write_text(
        json.dumps({"reserved": ["cloud:2"], "reason": "PI manual testing"}),
        encoding="utf-8",
    )

    launched_slots: list[str] = []
    state = {"reserved_active": True, "md_work_alive": True}

    def _mock_ssh(target: str, cmd: str, **_kw: Any) -> Any:
        if "capabilities" in cmd:
            caps = ["md"] if target == "cloud" else ["md", "af3_validate", "rfd4"]
            return _mk_proc(0, json.dumps({"capabilities": caps}))
        if "kill -TERM 640351" in cmd:
            if state["reserved_active"]:
                raise AssertionError("Contested MD MUST NOT migrate onto reserved cloud:2!")
            state["md_work_alive"] = False
            return _mk_proc(0)
        if "kill -0 640351" in cmd:
            return _mk_proc(0, "EXITED\n" if not state["md_work_alive"] else "ALIVE\n")
        if "rsync -az" in cmd:
            return _mk_proc(0)
        if "run_wave15_complex_openmm_md" in cmd:
            m = gcs.re.search(r"CUDA_VISIBLE_DEVICES=(\d+)", cmd)
            if m:
                launched_slots.append(f"{target}:{m.group(1)}")
            return _mk_proc(0, "77702\n")
        if "===GPU_OUT===" in cmd and target == "cloud":
            # cloud:0,1,3 busy; cloud:2 physically idle!
            return _mk_proc(
                0,
                "\n".join(
                    [
                        "===GPU_OUT===",
                        "0, GPU-C0, 95, 700, 24564, RTX 4090",
                        "1, GPU-C1, 95, 700, 24564, RTX 4090",
                        "2, GPU-C2, 0, 10, 24564, RTX 4090",
                        "3, GPU-C3, 95, 700, 24564, RTX 4090",
                        "GPU_RC=0",
                        "===APPS_OUT===",
                        "13138, GPU-C0, python, 700",
                        "13135, GPU-C1, python, 700",
                        "13137, GPU-C3, python, 700",
                        "APPS_RC=0",
                        "===PS_OUT===",
                        "13138 1 <USER> 99.0 python md_0",
                        "13135 1 <USER> 99.0 python md_1",
                        "13137 1 <USER> 99.0 python md_3",
                    ]
                ),
            )
        if "===GPU_OUT===" in cmd and target == "work":
            return _mk_proc(
                0,
                "\n".join(
                    [
                        "===GPU_OUT===",
                        "0, GPU-W0, 99, 2000, 81920, A100",
                        "GPU_RC=0",
                        "===APPS_OUT===",
                        "640351, GPU-W0, python, 606",
                        "641022, GPU-W0, gmx, 454",
                        "APPS_RC=0",
                        "===PS_OUT===",
                        "640351 1 <USER> 99.0 python md_work",
                        "641022 1 qianxi 99.0 gmx mdrun",
                    ]
                ),
            )
        return _mk_proc(0)

    sched = gcs.GPUClusterScheduler(
        queue_dir=qdir,
        status_json=status_p,
        events_jsonl=events_p,
        local_repo_root=str(local_repo),
        remote_repo_root=str(remote_repo),
        ssh_fn=_mock_ssh,
        rsync_fn=lambda *_a, **_kw: _mk_proc(0),
        sleep_fn=lambda _s: None,
    )
    sched.adopt_jobs(
        [
            {"job_id": "md_0", "job_type": "md", "assigned_slot": "cloud:0", "host": "cloud", "gpu_idx": 0, "remote_pid": 13138, "output_dir": str(local_repo / "out0")},
            {"job_id": "md_1", "job_type": "md", "assigned_slot": "cloud:1", "host": "cloud", "gpu_idx": 1, "remote_pid": 13135, "output_dir": str(local_repo / "out1")},
            {"job_id": "md_3", "job_type": "md", "assigned_slot": "cloud:3", "host": "cloud", "gpu_idx": 3, "remote_pid": 13137, "output_dir": str(local_repo / "out3")},
            {"job_id": "md_work", "job_type": "md", "assigned_slot": "work:0", "host": "work", "gpu_idx": 0, "remote_pid": 640351, "output_dir": str(local_repo / "outw")},
        ]
    )
    (qdir / "pending" / "md_new.json").write_text(
        json.dumps(
            {
                "job_id": "md_new",
                "job_type": "md",
                "priority_score": 300,
                "input_struct": str(local_repo / "inputs" / "m.pdb"),
                "output_dir": str(local_repo / "out_new"),
            }
        ),
        encoding="utf-8",
    )

    st1 = sched.step_once()
    assert st1["slots"]["cloud:2"]["reserved"] is True
    assert st1["slots"]["cloud:2"]["free"] is False
    assert st1["slots"]["cloud:2"]["dispatch_eligible"] is False
    assert st1["slots"]["cloud:0"]["reserved"] is False
    assert st1["reserved_gpus"]["reserved"] == ["cloud:2"]
    assert st1["queue_counts"]["pending"] == 1
    assert launched_slots == []
    assert gcs.select_slot_for_job({"job_id": "m_test", "job_type": "md"}, st1["slots"]) is None

    # Live reload: clear reserved_gpus.json -> cloud:2 immediately becomes eligible and accepts migration
    state["reserved_active"] = False
    reserved_p.write_text(json.dumps({"reserved": [], "reason": ""}), encoding="utf-8")
    st2 = sched.step_once()
    assert st2["slots"]["cloud:2"]["reserved"] is False
    assert launched_slots == ["cloud:2"]
    assert any(e["event"] == "JOB_MIGRATED" and e["to_slot"] == "cloud:2" for e in _read_jsonl(events_p))


def test_no_stacking_on_launch_timeout_and_startup_window(tmp_path: Path) -> None:
    qdir = tmp_path / "cluster_queue"
    status_p = tmp_path / "cluster_status.json"
    events_p = tmp_path / "cluster_events.jsonl"
    local_repo = tmp_path / "local_repo"
    remote_repo = tmp_path / "remote_repo"
    (local_repo / "inputs").mkdir(parents=True)
    (local_repo / "inputs" / "m.pdb").write_text("ATOM\nEND\n", encoding="utf-8")

    launch_attempts: list[str] = []

    def _mock_ssh(target: str, cmd: str, **_kw: Any) -> Any:
        if "capabilities" in cmd:
            caps = ["md"] if target == "cloud" else ["md", "af3_validate", "rfd4"]
            return _mk_proc(0, json.dumps({"capabilities": caps}))
        if "run_wave15_complex_openmm_md" in cmd:
            launch_attempts.append(cmd)
            # Simulate SSH TimeoutExpired during the first launch attempt on cloud:2
            raise subprocess.TimeoutExpired(cmd=["ssh", target, cmd], timeout=25.0)
        if "===GPU_OUT===" in cmd and target == "cloud":
            return _mk_proc(
                0,
                "\n".join(
                    [
                        "===GPU_OUT===",
                        "0, GPU-C0, 95, 700, 24564, RTX 4090",
                        "1, GPU-C1, 95, 700, 24564, RTX 4090",
                        "2, GPU-C2, 0, 1, 24564, RTX 4090",
                        "3, GPU-C3, 95, 700, 24564, RTX 4090",
                        "GPU_RC=0",
                        "===APPS_OUT===",
                        "13138, GPU-C0, python, 700",
                        "13135, GPU-C1, python, 700",
                        "13137, GPU-C3, python, 700",
                        "APPS_RC=0",
                        "===PS_OUT===",
                        "13138 1 <USER> 99.0 python md_0",
                        "13135 1 <USER> 99.0 python md_1",
                        "13137 1 <USER> 99.0 python md_3",
                    ]
                ),
            )
        if "===GPU_OUT===" in cmd and target == "work":
            return _mk_proc(
                0,
                "\n".join(
                    [
                        "===GPU_OUT===",
                        "0, GPU-W0, 88, 1400, 81920, A100",
                        "GPU_RC=0",
                        "===APPS_OUT===",
                        "641022, GPU-W0, gmx, 454",
                        "APPS_RC=0",
                        "===PS_OUT===",
                        "641022 1 qianxi 99.0 gmx mdrun",
                    ]
                ),
            )
        return _mk_proc(0)

    sched = gcs.GPUClusterScheduler(
        queue_dir=qdir,
        status_json=status_p,
        events_jsonl=events_p,
        local_repo_root=str(local_repo),
        remote_repo_root=str(remote_repo),
        ssh_fn=_mock_ssh,
        rsync_fn=lambda *_a, **_kw: _mk_proc(0),
        sleep_fn=lambda _s: None,
    )
    sched.adopt_jobs(
        [
            {"job_id": "md_0", "job_type": "md", "assigned_slot": "cloud:0", "host": "cloud", "gpu_idx": 0, "remote_pid": 13138, "output_dir": str(local_repo / "out0")},
            {"job_id": "md_1", "job_type": "md", "assigned_slot": "cloud:1", "host": "cloud", "gpu_idx": 1, "remote_pid": 13135, "output_dir": str(local_repo / "out1")},
            {"job_id": "md_3", "job_type": "md", "assigned_slot": "cloud:3", "host": "cloud", "gpu_idx": 3, "remote_pid": 13137, "output_dir": str(local_repo / "out3")},
        ]
    )
    for idx, prio in enumerate((610, 609, 608), start=1):
        (qdir / "pending" / f"md_q{idx}.json").write_text(
            json.dumps(
                {
                    "job_id": f"md_q{idx}",
                    "job_type": "md",
                    "priority_score": prio,
                    "input_struct": str(local_repo / "inputs" / "m.pdb"),
                    "output_dir": str(local_repo / f"out_q{idx}"),
                }
            ),
            encoding="utf-8",
        )

    st = sched.step_once()
    # ONLY the highest-priority pending job attempted launch on cloud:2; the other 2 stayed pending!
    assert len(launch_attempts) == 1
    assert st["queue_counts"]["failed"] == 1
    assert st["queue_counts"]["pending"] == 2
    assert st["slots"]["cloud:2"]["free"] is False
    assert st["slots"]["cloud:2"]["dispatch_eligible"] is False
    # Verify non-hanging launch command places CUDA_VISIBLE_DEVICES inside nohup bash -c
    assert "|| exit 1; nohup bash -c " in launch_attempts[0]
    assert "CUDA_VISIBLE_DEVICES=2" in launch_attempts[0]

    # Verify startup-window protection (0 MiB VRAM, 0% GPU util):
    # 1) When a job in running/ is assigned to cloud:2 (even during 30-60s CPU prep before VRAM alloc)
    cloud = gcs.DEFAULT_HOSTS["cloud"]
    p_running = gcs.probe_host_gpus(
        cloud,
        running_jobs_on_host=[{"job_id": "md_starting", "host": "cloud", "gpu_idx": 2, "remote_pid": 55501}],
        capabilities=["md"],
        ssh_fn=lambda *_a, **_kw: _mk_proc(
            0,
            "\n".join(
                [
                    "===GPU_OUT===",
                    "0, GPU-C0, 95, 700, 24564, RTX 4090",
                    "1, GPU-C1, 95, 700, 24564, RTX 4090",
                    "2, GPU-C2, 0, 1, 24564, RTX 4090",
                    "3, GPU-C3, 95, 700, 24564, RTX 4090",
                    "GPU_RC=0",
                    "===APPS_OUT===",
                    "55502, GPU-C2, python, 480",
                    "APPS_RC=0",
                    "===PS_OUT===",
                    "55501 1 <USER> 0.0 bash -c export CUDA_VISIBLE_DEVICES=2; python",
                    "55502 55501 <USER> 99.0 python -u -c colab_md_worker",
                ]
            ),
        ),
    )
    assert p_running["slots"]["cloud:2"]["free"] is False
    assert p_running["slots"]["cloud:2"]["dispatch_eligible"] is False
    assert p_running["slots"]["cloud:2"]["managed_pids"] == [55502]

    # 2) Even if running/ has NO record (e.g. after timeout), ps_map CUDA_VISIBLE_DEVICES=2 worker blocks cloud:2 at 0 MiB VRAM
    p_orphan = gcs.probe_host_gpus(
        cloud,
        running_jobs_on_host=[],
        capabilities=["md"],
        ssh_fn=lambda *_a, **_kw: _mk_proc(
            0,
            "\n".join(
                [
                    "===GPU_OUT===",
                    "0, GPU-C0, 95, 700, 24564, RTX 4090",
                    "1, GPU-C1, 95, 700, 24564, RTX 4090",
                    "2, GPU-C2, 0, 1, 24564, RTX 4090",
                    "3, GPU-C3, 95, 700, 24564, RTX 4090",
                    "GPU_RC=0",
                    "===APPS_OUT===",
                    "APPS_RC=0",
                    "===PS_OUT===",
                    "55501 1 <USER> 99.0 bash -c export CUDA_VISIBLE_DEVICES=2; python -u -c import colab_md_worker",
                ]
            ),
        ),
    )
    assert p_orphan["slots"]["cloud:2"]["free"] is False
    assert p_orphan["slots"]["cloud:2"]["dispatch_eligible"] is False
    assert len(p_orphan["slots"]["cloud:2"]["unmanaged_own_apps"]) == 1
    assert gcs.select_slot_for_job({"job_id": "m_extra", "job_type": "md"}, p_orphan["slots"]) is None


def test_shared_queue_snapshot_published_on_change_and_interval(tmp_path: Path) -> None:
    qdir = tmp_path / "cluster_queue"
    status_p = tmp_path / "cluster_status.json"
    events_p = tmp_path / "cluster_events.jsonl"
    now = [1700000000.0]
    pub_cmds: list[str] = []
    fail_pub = [False]

    def _mock_ssh(target: str, cmd: str, **_kw: Any) -> Any:
        if "capabilities" in cmd:
            caps = ["md"] if target == "cloud" else ["md", "af3_validate", "rfd4"]
            return _mk_proc(0, json.dumps({"capabilities": caps}))
        if "/data/shared_gpu_queue/dongli_queue.json" in cmd:
            assert target == "cloud"
            if fail_pub[0]:
                return _mk_proc(1, stderr="temp ssh error")
            pub_cmds.append(cmd)
            return _mk_proc(0)
        if "===GPU_OUT===" in cmd and target == "cloud":
            return _mk_proc(
                0,
                "\n".join(
                    [
                        "===GPU_OUT===",
                        "0, GPU-C0, 95, 2400, 24564, RTX 4090",
                        "GPU_RC=0",
                        "===APPS_OUT===",
                        "9100, GPU-C0, python, 2400",
                        "APPS_RC=0",
                        "===PS_OUT===",
                        "9100 1 <USER> 99.0 python af3",
                    ]
                ),
            )
        if "===GPU_OUT===" in cmd and target == "work":
            return _mk_proc(
                0,
                "\n".join(
                    [
                        "===GPU_OUT===",
                        "0, GPU-W0, 95, 2400, 81920, A100",
                        "GPU_RC=0",
                        "===APPS_OUT===",
                        "641022, GPU-W0, gmx, 454",
                        "APPS_RC=0",
                        "===PS_OUT===",
                        "641022 1 qianxi 99.0 gmx mdrun",
                    ]
                ),
            )
        return _mk_proc(0)

    sched = gcs.GPUClusterScheduler(
        queue_dir=qdir,
        status_json=status_p,
        events_jsonl=events_p,
        hosts={
            "work": gcs.DEFAULT_HOSTS["work"],
            "cloud": gcs.dataclasses.replace(gcs.DEFAULT_HOSTS["cloud"], gpus=(gcs.DEFAULT_HOSTS["cloud"].gpus[0],)),
        },
        shared_queue_publish_interval_s=55.0,
        ssh_fn=_mock_ssh,
        rsync_fn=lambda *_a, **_kw: _mk_proc(0),
        clock_fn=lambda: now[0],
        sleep_fn=lambda _s: None,
    )
    (qdir / "pending" / "md_a.json").write_text(
        json.dumps({"job_id": "md_a", "job_type": "md", "priority_score": 605, "input_struct": "/secret/path/a.cif"}),
        encoding="utf-8",
    )

    # Tick 1: publishes immediately with chmod 644 and zero secret/input paths
    sched.step_once()
    assert len(pub_cmds) == 1
    assert "chmod 644" in pub_cmds[0]
    assert "/secret/path" not in pub_cmds[0]
    assert '"user":"<USER>"' in pub_cmds[0]
    assert '"job":"md_a"' in pub_cmds[0]
    assert '"priority":605' in pub_cmds[0]

    # Tick 2 (+10s, queue unchanged): skips redundant publish
    now[0] += 10.0
    sched.step_once()
    assert len(pub_cmds) == 1

    # Tick 3 (+5s, queue changed): publishes immediately
    now[0] += 5.0
    (qdir / "pending" / "md_b.json").write_text(
        json.dumps({"job_id": "md_b", "job_type": "md", "priority_score": 608}),
        encoding="utf-8",
    )
    sched.step_once()
    assert len(pub_cmds) == 2
    assert '"job":"md_b"' in pub_cmds[1]

    # Tick 4 (+60s, queue unchanged): publishes due to interval elapsed
    now[0] += 60.0
    sched.step_once()
    assert len(pub_cmds) == 3

    # Tick 5 (+60s, SSH error): gracefully logs warning without crashing step_once()
    now[0] += 60.0
    fail_pub[0] = True
    st = sched.step_once()
    assert st["queue_counts"]["pending"] == 2
    assert len(pub_cmds) == 3
