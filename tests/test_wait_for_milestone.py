"""Unit tests for scripts/wait_for_milestone.py (100% local/mocked, zero SSH/GPU)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import wait_for_milestone as wfm  # noqa: E402


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _make_env(tmp_path: Path) -> dict[str, Path]:
    run_dir = tmp_path / "linker_bisect"
    queue_dir = tmp_path / "pool_queue"
    for sub in ("pending", "running", "done", "failed"):
        (queue_dir / sub).mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "status.json"
    pool_status_path = tmp_path / "colab_pool_status.json"
    cursor_path = tmp_path / "milestone_cursor.json"

    _write_json(
        status_path,
        {
            "n_binders_total": 2,
            "n_binders_done": 0,
            "binders": {
                "b1": {"done": False, "outcome": "PENDING", "best_pass": None, "pse_path": ""},
                "b2": {"done": False, "outcome": "PENDING", "best_pass": None, "pse_path": ""},
            },
        },
    )
    _write_json(
        pool_status_path,
        {
            "queue_counts": {"pending": 0, "running": 1, "done": 0, "failed": 0},
            "active_slots": [
                {
                    "slot_name": "slot1",
                    "session_name": "slot1-l4",
                    "state": "IDLE",
                    "gpu_tier": "L4",
                    "idle_seconds": 120.0,
                    "warm_af3": True,
                }
            ],
        },
    )
    return {
        "run_dir": run_dir,
        "status_path": status_path,
        "queue_dir": queue_dir,
        "pool_status_path": pool_status_path,
        "cursor_path": cursor_path,
    }


def test_stays_silent_when_nothing_changed(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    svcs = lambda _s: {
        "linker-bisect.service": "active",
        "wave15-colab-pool.service": "active",
    }
    code, msg = wfm.wait_for_milestone(
        bisect_status_path=env["status_path"],
        queue_dir=env["queue_dir"],
        pool_status_path=env["pool_status_path"],
        cursor_path=env["cursor_path"],
        poll_sec=0.005,
        timeout_sec=0.025,
        check_services_fn=svcs,
    )
    assert code == 124
    assert "TIMEOUT" in msg
    assert env["cursor_path"].exists()


def test_binder_sweet_spot_and_all_done_and_no_refire(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    svcs = lambda _s: {
        "linker-bisect.service": "active",
        "wave15-colab-pool.service": "active",
    }
    polls = {"n": 0}

    def sleep_and_finish_b1(_sec: float) -> None:
        polls["n"] += 1
        if polls["n"] == 2:
            pse = env["run_dir"] / "renders" / "b1_gs10_sweetspot.pse"
            pse.parent.mkdir(parents=True, exist_ok=True)
            pse.write_bytes(b"PSE")
            _write_json(
                env["status_path"],
                {
                    "n_binders_total": 2,
                    "n_binders_done": 1,
                    "binders": {
                        "b1": {
                            "done": True,
                            "outcome": "SWEETSPOT_FOUND",
                            "best_pass": 10,
                            "pse_path": str(pse),
                        },
                        "b2": {"done": False, "outcome": "PENDING", "best_pass": None, "pse_path": ""},
                    },
                },
            )

    code, msg = wfm.wait_for_milestone(
        bisect_status_path=env["status_path"],
        queue_dir=env["queue_dir"],
        pool_status_path=env["pool_status_path"],
        cursor_path=env["cursor_path"],
        poll_sec=0.01,
        check_services_fn=svcs,
        sleep_fn=sleep_and_finish_b1,
    )
    assert code == 0
    assert polls["n"] == 2
    assert msg.startswith("SWEET_SPOT:")
    assert "b1" in msg
    assert "10aa" in msg

    # Second invocation without changes must NOT re-fire on b1.
    code2, _ = wfm.wait_for_milestone(
        bisect_status_path=env["status_path"],
        queue_dir=env["queue_dir"],
        pool_status_path=env["pool_status_path"],
        cursor_path=env["cursor_path"],
        poll_sec=0.005,
        timeout_sec=0.02,
        check_services_fn=svcs,
    )
    assert code2 == 124

    # Finishing b2 triggers ALL_DONE even as linker-bisect.service cleanly becomes inactive.
    _write_json(
        env["status_path"],
        {
            "n_binders_total": 2,
            "n_binders_done": 2,
            "binders": {
                "b1": {
                    "done": True,
                    "outcome": "SWEETSPOT_FOUND",
                    "best_pass": 10,
                    "pse_path": str(env["run_dir"] / "renders" / "b1_gs10_sweetspot.pse"),
                },
                "b2": {"done": True, "outcome": "SWEETSPOT_FOUND", "best_pass": 6, "pse_path": ""},
            },
        },
    )
    svcs_done = lambda _s: {
        "linker-bisect.service": "inactive",
        "wave15-colab-pool.service": "active",
    }
    code3, msg3 = wfm.wait_for_milestone(
        bisect_status_path=env["status_path"],
        queue_dir=env["queue_dir"],
        pool_status_path=env["pool_status_path"],
        cursor_path=env["cursor_path"],
        poll_sec=0.01,
        check_services_fn=svcs_done,
        sleep_fn=lambda _s: None,
    )
    assert code3 == 0
    assert msg3.startswith("ALL_DONE:")
    assert "ERROR" not in msg3


def test_md_done_and_md_early_stop(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    svcs = lambda _s: {
        "linker-bisect.service": "inactive",
        "wave15-colab-pool.service": "active",
    }

    # Initialize baseline cursor first
    code0, _ = wfm.wait_for_milestone(
        bisect_status_path=env["status_path"],
        queue_dir=env["queue_dir"],
        pool_status_path=env["pool_status_path"],
        cursor_path=env["cursor_path"],
        reset=True,
        timeout_sec=0.0,
        check_services_fn=svcs,
        sleep_fn=lambda _s: None,
    )
    assert code0 == 0

    # MD completes normally
    _write_json(
        env["queue_dir"] / "done" / "md_cand1_50ns.json",
        {"job_id": "md_cand1_50ns", "job_type": "md", "status": "done"},
    )
    code1, msg1 = wfm.wait_for_milestone(
        bisect_status_path=env["status_path"],
        queue_dir=env["queue_dir"],
        pool_status_path=env["pool_status_path"],
        cursor_path=env["cursor_path"],
        check_services_fn=svcs,
        sleep_fn=lambda _s: None,
    )
    assert code1 == 0
    assert msg1.startswith("MD_DONE:")
    assert "md_cand1_50ns" in msg1

    # MD early-stops
    _write_json(
        env["queue_dir"] / "done" / "md_cand2_50ns.json",
        {
            "job_id": "md_cand2_50ns",
            "job_type": "md",
            "status": "done_early_stop",
            "early_stop": {"early_stopped": True, "reason": "glycan_unbinding_at_5ns"},
        },
    )
    code2, msg2 = wfm.wait_for_milestone(
        bisect_status_path=env["status_path"],
        queue_dir=env["queue_dir"],
        pool_status_path=env["pool_status_path"],
        cursor_path=env["cursor_path"],
        check_services_fn=svcs,
        sleep_fn=lambda _s: None,
    )
    assert code2 == 0
    assert msg2.startswith("MD_EARLY_STOP:")
    assert "glycan_unbinding_at_5ns" in msg2


def test_service_dies_and_failed_job_trigger_error(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    state = {"pool": "active"}
    svcs = lambda _s: {
        "linker-bisect.service": "active",
        "wave15-colab-pool.service": state["pool"],
    }

    def sleep_kill_service(_sec: float) -> None:
        state["pool"] = "failed"

    code, msg = wfm.wait_for_milestone(
        bisect_status_path=env["status_path"],
        queue_dir=env["queue_dir"],
        pool_status_path=env["pool_status_path"],
        cursor_path=env["cursor_path"],
        check_services_fn=svcs,
        sleep_fn=sleep_kill_service,
    )
    assert code == 0
    assert msg.startswith("ERROR:")
    assert "wave15-colab-pool.service" in msg

    # Failed job in pool_queue/failed also triggers ERROR
    state["pool"] = "active"
    wfm.wait_for_milestone(
        bisect_status_path=env["status_path"],
        queue_dir=env["queue_dir"],
        pool_status_path=env["pool_status_path"],
        cursor_path=env["cursor_path"],
        reset=True,
        timeout_sec=0.0,
        check_services_fn=svcs,
        sleep_fn=lambda _s: None,
    )
    _write_json(
        env["queue_dir"] / "failed" / "md_bad.json",
        {"job_id": "md_bad", "job_type": "md", "status": "failed", "last_error": "oom_exit"},
    )
    code2, msg2 = wfm.wait_for_milestone(
        bisect_status_path=env["status_path"],
        queue_dir=env["queue_dir"],
        pool_status_path=env["pool_status_path"],
        cursor_path=env["cursor_path"],
        check_services_fn=svcs,
        sleep_fn=lambda _s: None,
    )
    assert code2 == 0
    assert msg2.startswith("ERROR:")
    assert "md_bad" in msg2


def test_idle_vm_alerts_once_per_episode_and_ignores_bisect_probe_done(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    svcs = lambda _s: {
        "linker-bisect.service": "active",
        "wave15-colab-pool.service": "active",
    }
    wfm.wait_for_milestone(
        bisect_status_path=env["status_path"],
        queue_dir=env["queue_dir"],
        pool_status_path=env["pool_status_path"],
        cursor_path=env["cursor_path"],
        reset=True,
        timeout_sec=0.0,
        check_services_fn=svcs,
        sleep_fn=lambda _s: None,
    )

    # Intermediate lb_* probe in done/ does not wake prematurely
    _write_json(
        env["queue_dir"] / "done" / "lb_b1_gs8_s101.json",
        {"job_id": "lb_b1_gs8_s101", "job_type": "af3_validate", "status": "done"},
    )
    code_silent, _ = wfm.wait_for_milestone(
        bisect_status_path=env["status_path"],
        queue_dir=env["queue_dir"],
        pool_status_path=env["pool_status_path"],
        cursor_path=env["cursor_path"],
        poll_sec=0.005,
        timeout_sec=0.02,
        check_services_fn=svcs,
    )
    assert code_silent == 124

    # Slot1 goes idle > 900s while linker-bisect.service is active -> alerts ONCE
    _write_json(
        env["pool_status_path"],
        {
            "queue_counts": {"pending": 0, "running": 0, "done": 1, "failed": 0},
            "active_slots": [
                {
                    "slot_name": "slot1",
                    "session_name": "slot1-l4",
                    "state": "IDLE",
                    "gpu_tier": "L4",
                    "idle_seconds": 950.0,
                    "warm_af3": True,
                }
            ],
        },
    )
    code1, msg1 = wfm.wait_for_milestone(
        bisect_status_path=env["status_path"],
        queue_dir=env["queue_dir"],
        pool_status_path=env["pool_status_path"],
        cursor_path=env["cursor_path"],
        check_services_fn=svcs,
        sleep_fn=lambda _s: None,
    )
    assert code1 == 0
    assert msg1.startswith("ERROR:")
    assert "slot1" in msg1

    # Still idle at 980s in same episode -> silent
    _write_json(
        env["pool_status_path"],
        {
            "queue_counts": {"pending": 0, "running": 0, "done": 1, "failed": 0},
            "active_slots": [
                {
                    "slot_name": "slot1",
                    "session_name": "slot1-l4",
                    "state": "IDLE",
                    "gpu_tier": "L4",
                    "idle_seconds": 980.0,
                    "warm_af3": True,
                }
            ],
        },
    )
    code2, _ = wfm.wait_for_milestone(
        bisect_status_path=env["status_path"],
        queue_dir=env["queue_dir"],
        pool_status_path=env["pool_status_path"],
        cursor_path=env["cursor_path"],
        poll_sec=0.005,
        timeout_sec=0.02,
        check_services_fn=svcs,
    )
    assert code2 == 124


def test_check_services_systemd_mocked() -> None:
    with patch("wait_for_milestone.subprocess.run") as mock_run:
        mock_run.return_value.stdout = "inactive\nactive\n"
        res = wfm.check_services_systemd(["linker-bisect.service", "wave15-colab-pool.service"])
    assert res == {
        "linker-bisect.service": "inactive",
        "wave15-colab-pool.service": "active",
    }


def test_new_vm_triggers_on_new_slot_and_new_session(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    svcs = lambda _s: {
        "linker-bisect.service": "inactive",
        "wave15-colab-pool.service": "active",
    }
    wfm.wait_for_milestone(
        bisect_status_path=env["status_path"],
        queue_dir=env["queue_dir"],
        pool_status_path=env["pool_status_path"],
        cursor_path=env["cursor_path"],
        reset=True,
        timeout_sec=0.0,
        check_services_fn=svcs,
        sleep_fn=lambda _s: None,
    )

    # New slot appears -> NEW_VM triggers immediately
    _write_json(
        env["pool_status_path"],
        {
            "queue_counts": {"pending": 1, "running": 1, "done": 0, "failed": 0},
            "active_slots": [
                {
                    "slot_name": "slot1",
                    "session_name": "slot1-l4",
                    "state": "IDLE",
                    "gpu_tier": "L4",
                },
                {
                    "slot_name": "w15-slot12",
                    "session_name": "w15-slot12-l4",
                    "state": "WARMING",
                    "gpu_tier": "L4",
                    "created_utc": "2026-12-01T08:43:29Z",
                },
            ],
        },
    )
    code1, msg1 = wfm.wait_for_milestone(
        bisect_status_path=env["status_path"],
        queue_dir=env["queue_dir"],
        pool_status_path=env["pool_status_path"],
        cursor_path=env["cursor_path"],
        check_services_fn=svcs,
        sleep_fn=lambda _s: None,
    )
    assert code1 == 0
    assert msg1 == "NEW_VM: w15-slot12 (L4, state=WARMING)"

    # Same slot/session transitions WARMING -> RUNNING without new session/alloc_ts -> silent
    _write_json(
        env["pool_status_path"],
        {
            "queue_counts": {"pending": 1, "running": 1, "done": 0, "failed": 0},
            "active_slots": [
                {
                    "slot_name": "slot1",
                    "session_name": "slot1-l4",
                    "state": "IDLE",
                    "gpu_tier": "L4",
                },
                {
                    "slot_name": "w15-slot12",
                    "session_name": "w15-slot12-l4",
                    "state": "RUNNING",
                    "gpu_tier": "L4",
                    "created_utc": "2026-12-01T08:43:29Z",
                },
            ],
        },
    )
    code_silent, _ = wfm.wait_for_milestone(
        bisect_status_path=env["status_path"],
        queue_dir=env["queue_dir"],
        pool_status_path=env["pool_status_path"],
        cursor_path=env["cursor_path"],
        poll_sec=0.005,
        timeout_sec=0.02,
        check_services_fn=svcs,
    )
    assert code_silent == 124

    # Existing slot gets a new session/GPU upgrade -> NEW_VM triggers again
    _write_json(
        env["pool_status_path"],
        {
            "queue_counts": {"pending": 1, "running": 1, "done": 0, "failed": 0},
            "active_slots": [
                {
                    "slot_name": "slot1",
                    "session_name": "slot1-l4",
                    "state": "IDLE",
                    "gpu_tier": "L4",
                },
                {
                    "slot_name": "w15-slot12",
                    "session_name": "w15-slot12-a100",
                    "state": "WARMING",
                    "gpu_tier": "A100",
                    "created_utc": "2026-12-01T08:55:00Z",
                },
            ],
        },
    )
    code2, msg2 = wfm.wait_for_milestone(
        bisect_status_path=env["status_path"],
        queue_dir=env["queue_dir"],
        pool_status_path=env["pool_status_path"],
        cursor_path=env["cursor_path"],
        check_services_fn=svcs,
        sleep_fn=lambda _s: None,
    )
    assert code2 == 0
    assert msg2 == "NEW_VM: w15-slot12 (A100, state=WARMING)"


def test_cluster_events_jsonl_watching(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    ce_path = tmp_path / "cluster_events.jsonl"
    # Pre-existing historical event must NOT fire after baseline init
    ce_path.write_text(
        json.dumps({"ts_utc": "2026-12-03T00:00:00Z", "event": "JOB_DONE", "job_id": "old_job", "job_type": "af3_validate", "slot": "work:0"}) + "\n",
        encoding="utf-8",
    )
    svcs = lambda _s: {"linker-bisect.service": "inactive", "wave15-colab-pool.service": "inactive"}

    code0, _ = wfm.wait_for_milestone(
        bisect_status_path=env["status_path"],
        queue_dir=env["queue_dir"],
        pool_status_path=env["pool_status_path"],
        cluster_events_path=ce_path,
        cursor_path=env["cursor_path"],
        reset=True,
        timeout_sec=0.0,
        check_services_fn=svcs,
        sleep_fn=lambda _s: None,
    )
    assert code0 == 0

    # Appending JOB_STARTED alone does not wake default filter
    with ce_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts_utc": "2026-12-03T01:00:00Z", "event": "JOB_STARTED", "job_id": "j1", "job_type": "af3_validate", "slot": "work:0"}) + "\n")
    code_silent, _ = wfm.wait_for_milestone(
        bisect_status_path=env["status_path"],
        queue_dir=env["queue_dir"],
        pool_status_path=env["pool_status_path"],
        cluster_events_path=ce_path,
        cursor_path=env["cursor_path"],
        poll_sec=0.005,
        timeout_sec=0.02,
        check_services_fn=svcs,
    )
    assert code_silent == 124

    # Appending JOB_MIGRATED + JOB_DONE wakes immediately and formats crisp lines
    with ce_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts_utc": "2026-12-03T02:00:00Z", "event": "JOB_MIGRATED", "job_id": "md_18", "from_slot": "work:0", "to_slot": "cloud:2", "to_pid": 999}) + "\n")
        fh.write(json.dumps({"ts_utc": "2026-12-03T02:05:00Z", "event": "JOB_DONE", "job_id": "j1", "job_type": "af3_validate", "slot": "work:0", "status": "done"}) + "\n")

    code1, msg1 = wfm.wait_for_milestone(
        bisect_status_path=env["status_path"],
        queue_dir=env["queue_dir"],
        pool_status_path=env["pool_status_path"],
        cluster_events_path=ce_path,
        cursor_path=env["cursor_path"],
        check_services_fn=svcs,
        sleep_fn=lambda _s: None,
    )
    assert code1 == 0
    assert "JOB_MIGRATED: md_18 work:0 -> cloud:2" in msg1
    assert "AF3_DONE: j1 (af3_validate) completed on work:0" in msg1
