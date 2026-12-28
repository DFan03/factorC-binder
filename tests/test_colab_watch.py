"""Mocked unit tests for scripts/colab_watch.py (zero live Colab CLI calls)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import time

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import colab_watch as cw  # noqa: E402


def test_format_task_description_plain_english() -> None:
    assert cw.format_task_description("w16b_wt_n174_94_m01_h9", max_len=50) == (
        "WT-N174 Mini-Gal3 #94 on A3G3F"
    )
    assert cw.format_task_description("w16b_wt_n174_gal3c_c173s_h9", max_len=50) == (
        "WT-N174 Full Gal-3C on A3G3F"
    )
    assert cw.format_task_description("mg3v2_pilot_stage1_apo_s04", max_len=50) == (
        "Mini-Gal3 v2 monomers (batch 4/4)"
    )
    assert cw.format_task_description("mg3v2_step_a_rosetta_hbnet_custom", max_len=50) == (
        "Custom Rosetta HBNet trimers (3x/2x)"
    )
    assert cw.format_task_description("mg3v2_stage2", max_len=50) == (
        "Mini-Gal3 v2 full 3x trimers"
    )
    assert cw.format_task_description("mg3v2_pilot_stage2_3x_s01", max_len=50) == (
        "Mini-Gal3 v2 full 3x trimers (batch 1)"
    )
    assert cw.format_task_description(
        "md_w14c_n174a_h9_cctri_pos_n624_50ns", max_len=50
    ) == "50ns MD: N174A H9 CCTRI on N624"
    assert (
        cw.format_task_description(
            "opaque_job_123",
            job_data={"human_label": "Custom wet-lab finalist check"},
            max_len=50,
        )
        == "Custom wet-lab finalist check"
    )


def test_format_tool_name() -> None:
    assert cw.format_tool_name("af3_validate") == "AF3"
    assert cw.format_tool_name("af3h") == "AF3H MCMC"
    assert cw.format_tool_name("md") == "OpenMM MD"
    assert cw.format_tool_name("rfd4") == "RFD4"
    assert cw.format_tool_name(None) == "-"


def test_format_eta_explicit_and_estimated() -> None:
    now = datetime(2026, 12, 1, 5, 0, 0, tzinfo=timezone.utc)
    slot = {"state": "RUNNING", "gpu_tier": "A100", "vm_age_s": 1200.0}

    # Explicit progress: 10/30 done in 5m -> 10m left
    job_progress = {
        "job_type": "af3_validate",
        "n_inputs": 30,
        "completed_inputs": 10,
        "started_utc": (now - timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    assert cw.format_eta(slot, job_progress, now) == "~10m left"

    # Model-estimated AF3 L4 job: 11 inputs @ 858 tokens, 20m elapsed -> ~37m left
    job_est = {
        "job_type": "af3_validate",
        "n_inputs": 11,
        "max_tokens": 858,
        "assigned_gpu": "L4",
        "started_utc": (now - timedelta(minutes=20)).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    eta_txt = cw.format_eta({"state": "RUNNING", "gpu_tier": "L4"}, job_est, now)
    assert eta_txt.startswith("~") and eta_txt.endswith(" left")

    # Over-estimate clamps to "finishing" instead of negative ETA
    job_over = {
        "job_type": "af3_validate",
        "n_inputs": 2,
        "max_tokens": 128,
        "assigned_gpu": "A100",
        "started_utc": (now - timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    assert cw.format_eta(slot, job_over, now) == "finishing"

    # Idle slot
    assert cw.format_eta({"state": "IDLE", "idle_seconds": 125.0}, None, now) == "idle 2m"


def test_parse_nvsmi_output() -> None:
    noisy = "⠸ Executing...\n__NVSMI__=92, 11520, 23034\n"
    sample = cw.parse_nvsmi_output(noisy)
    assert sample is not None
    assert sample.ok is True
    assert sample.gpu_pct == 92.0
    assert sample.vram_used_mib == 11520.0
    assert sample.vram_total_mib == 23034.0
    assert sample.vram_pct == pytest.approx(50.013, abs=0.1)
    assert cw.parse_nvsmi_output("error: no gpu") is None


def test_telemetry_poller_mocked_and_stale_retention() -> None:
    calls: dict[str, int] = {}

    def fake_probe(sess: str) -> cw.TelemetrySample:
        calls[sess] = calls.get(sess, 0) + 1
        if calls[sess] == 1:
            return cw.TelemetrySample(
                gpu_pct=88.0,
                vram_used_mib=10240.0,
                vram_total_mib=40960.0,
                vram_pct=25.0,
                updated_mono=time.monotonic(),
                ok=True,
            )
        return cw.TelemetrySample(
            updated_mono=time.monotonic(), ok=False, error="timeout"
        )

    poller = cw.TelemetryPoller(fake_probe, probe_interval_s=1.0)
    first = poller.probe_once(["s1", "s2"])
    assert first["s1"].gpu_pct == 88.0
    assert first["s2"].vram_pct == 25.0

    # Transient failure within 25s keeps previous valid sample
    second = poller.probe_once(["s1"])
    assert second["s1"].ok is True
    assert second["s1"].gpu_pct == 88.0

    poller.set_sessions(["s1"])
    poller.start()
    poller.stop()


def test_render_dashboard_with_mocked_queue_and_tpu(tmp_path: Path) -> None:
    queue_dir = tmp_path / "pool_queue"
    running_dir = queue_dir / "running"
    running_dir.mkdir(parents=True)
    now = datetime(2026, 12, 1, 5, 0, 0, tzinfo=timezone.utc)

    (running_dir / "w16b_wt_n174_94_m01_h9.json").write_text(
        json.dumps(
            {
                "job_id": "w16b_wt_n174_94_m01_h9",
                "job_type": "af3_validate",
                "n_inputs": 11,
                "max_tokens": 681,
                "assigned_gpu": "L4",
                "started_utc": (now - timedelta(minutes=15)).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                ),
            }
        ),
        encoding="utf-8",
    )
    (running_dir / "md_w14c_n174a_h9_cctri_pos_n624_50ns.json").write_text(
        json.dumps(
            {
                "job_id": "md_w14c_n174a_h9_cctri_pos_n624_50ns",
                "job_type": "md",
                "assigned_gpu": "A100",
                "started_utc": (now - timedelta(minutes=40)).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                ),
            }
        ),
        encoding="utf-8",
    )

    pool_data = {
        "updated_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "daemon_pid": 999999,
        "queue_dir": str(queue_dir),
        "cu_burned_today": 105.7,
        "usage_rate_cu_hr": 12.8,
        "at_account_cap": True,
        "detected_account_cap": 3,
        "colab_usage": {"balance_cu": 2252.8},
        "queue_counts": {
            "running": 2,
            "pending": 1,
            "done": 36,
            "failed": 0,
            "pending_by_priority": {"high": 1, "normal": 0, "backfill": 0},
        },
        "active_slots": [
            {
                "slot_name": "w15-slot10",
                "session_name": "w15-slot10-l4",
                "state": "RUNNING",
                "gpu_tier": "L4",
                "vram_gb": 22.5,
                "current_job_id": "w16b_wt_n174_94_m01_h9",
                "current_job_type": "af3_validate",
            },
            {
                "slot_name": "w15-slot11",
                "session_name": "w15-slot11-a100",
                "state": "RUNNING",
                "gpu_tier": "A100",
                "vram_gb": 40.0,
                "current_job_id": "md_w14c_n174a_h9_cctri_pos_n624_50ns",
                "current_job_type": "md",
            },
        ],
    }
    tpu_data = {
        "state": "PROBING",
        "tpu_live": False,
        "consec_shortage": 69,
    }
    telemetry = {
        "w15-slot10-l4": cw.TelemetrySample(
            gpu_pct=98.0,
            vram_used_mib=8192.0,
            vram_total_mib=23034.0,
            vram_pct=35.6,
            updated_mono=time.monotonic(),
            ok=True,
        ),
        "w15-slot11-a100": cw.TelemetrySample(
            gpu_pct=84.0,
            vram_used_mib=20480.0,
            vram_total_mib=40960.0,
            vram_pct=50.0,
            updated_mono=time.monotonic(),
            ok=True,
        ),
    }

    lines = cw.render_dashboard(
        pool_data,
        tpu_data,
        telemetry,
        now_utc=now,
        cols=112,
        color=False,
        probe_enabled=True,
    )
    rendered = "\n".join(lines)
    assert "COLAB-WATCH" in rendered
    assert "CU 2252.8" in rendered
    assert "TPU v6e-1: PROBING" in rendered
    assert "WT-N174 Mini-Gal3 #94 on A3G3F" in rendered
    assert "50ns MD: N174A H9 CCTRI on N624" in rendered
    assert "AF3" in rendered
    assert "OpenMM MD" in rendered
    assert "98%" in rendered
    assert "36%" in rendered
    assert "50%" in rendered
    assert "left" in rendered
    for ln in lines:
        assert len(cw.strip_ansi(ln)) <= 112


def test_cli_once_no_probe(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pool_file = tmp_path / "pool.json"
    tpu_file = tmp_path / "tpu.json"
    pool_file.write_text(
        json.dumps(
            {
                "updated_utc": "2026-12-01T05:00:00Z",
                "active_slots": [
                    {
                        "slot_name": "w15-slot1",
                        "session_name": "w15-slot1-l4-2",
                        "state": "IDLE",
                        "gpu_tier": "L4",
                        "vram_gb": 22.5,
                        "idle_seconds": 30.0,
                    }
                ],
                "queue_counts": {"running": 0, "pending": 0, "done": 1, "failed": 0},
            }
        ),
        encoding="utf-8",
    )
    tpu_file.write_text(json.dumps({"state": "IDLE", "tpu_live": True}), encoding="utf-8")

    rc = cw.main(
        [
            "--once",
            "--no-probe",
            "--no-color",
            "--pool-status",
            str(pool_file),
            "--tpu-status",
            str(tpu_file),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Waiting for next job" in out
    assert "TPU v6e-1: IDLE" in out


def test_read_colab_sessions_and_usage_parser(tmp_path: Path) -> None:
    cfg = tmp_path / "sessions.json"
    cfg.write_text(
        json.dumps(
            {
                "mtg-fast-1": {
                    "name": "mtg-fast-1",
                    "token": "secret-token-should-be-ignored",
                    "endpoint": "gpu-a100-hm-euw4a0-1",
                    "accelerator": "A100",
                    "machine_shape": "HIGH_RAM",
                },
                "mtg-fast-2": {
                    "name": "mtg-fast-2",
                    "endpoint": "gpu-l4-s-ass1a1-1",
                    "accelerator": "L4",
                    "machine_shape": "STANDARD",
                },
                "mtg-fast-3": {
                    "name": "mtg-fast-3",
                    "endpoint": "gpu-g4-xyz",
                    "accelerator": "RTX_PRO_6000",
                    "machine_shape": "HIGH_RAM",
                },
            }
        ),
        encoding="utf-8",
    )
    slots = cw.read_colab_sessions(cfg)
    assert [s["session_name"] for s in slots] == ["mtg-fast-1", "mtg-fast-2", "mtg-fast-3"]
    assert [s["gpu_tier"] for s in slots] == ["A100", "L4", "G4"]
    assert all("token" not in s for s in slots)
    assert cw.read_colab_sessions(tmp_path / "missing.json") == []

    usage_txt = (
        "Current balance: 1680.11 compute units\n"
        "Usage rate: 31.66/hr\n"
        "Active assignments: 4\n"
    )
    parsed = cw.parse_colab_usage_output(usage_txt)
    assert parsed == {"balance_cu": 1680.11, "usage_rate_cu_hr": 31.66, "active_assignments": 4}
    assert cw.parse_colab_usage_output("unrelated output") is None


def test_parse_nvsmi_with_meta_and_merge_fallback(tmp_path: Path) -> None:
    raw = (
        "__NVSMI__=89, 598, 81920\n"
        '__META__={"project":"mTGase","manifest":"vm_fast_1.json",'
        '"job_id":"w3b_s2_p3p_10ns_s101","job_type":"md","done_jobs":1,"total_jobs":4,"duration_ns":10.0}\n'
    )
    sample = cw.parse_nvsmi_output(raw)
    assert sample is not None
    assert sample.ok is True
    assert sample.project == "mTGase"
    assert sample.manifest == "vm_fast_1.json"
    assert sample.done_jobs == 1
    assert sample.total_jobs == 4
    assert sample.duration_ns == 10.0

    # Empty pool + empty sessions -> None (NO POOL STATUS)
    assert cw.merge_pool_and_colab_sessions(None, []) is None

    # Stale inactive pool + active colab sessions -> clean colab-cli fallback
    stale_pool = {
        "updated_utc": "2026-12-01T00:00:00Z",
        "daemon_pid": 999999,
        "active_slots": [],
        "colab_usage": {"balance_cu": 1715.4},
    }
    sessions = [
        {"slot_name": f"mtg-fast-{i}", "session_name": f"mtg-fast-{i}", "gpu_tier": "A100" if i in (1, 4) else "L4", "state": "ACTIVE", "vram_gb": 40.0 if i in (1, 4) else 22.5, "project": "mTGase", "_from_colab_cli": True}
        for i in range(1, 5)
    ]
    merged = cw.merge_pool_and_colab_sessions(
        stale_pool,
        sessions,
        usage_data={"balance_cu": 1680.11, "usage_rate_cu_hr": 31.66},
        now_utc=datetime(2026, 12, 8, 1, 50, 0, tzinfo=timezone.utc),
    )
    assert merged is not None
    assert merged["_source"] == "colab-cli"
    assert len(merged["active_slots"]) == 4
    assert merged["colab_usage"]["balance_cu"] == 1680.11

    lines = cw.render_dashboard(
        merged,
        None,
        {"mtg-fast-1": sample},
        now_utc=datetime(2026, 12, 8, 1, 50, 0, tzinfo=timezone.utc),
        cols=120,
        color=False,
        probe_enabled=True,
    )
    rendered = "\n".join(lines)
    assert "NO POOL STATUS" not in rendered
    assert "4 VMs (2 A100, 2 L4)" in rendered
    assert "CU 1680.1 31.7/hr" in rendered
    for i in range(1, 5):
        assert f"mtg-fast-{i}" in rendered
    assert "OpenMM MD" in rendered
    assert "mTGase/vm_fast_1 1/4" in rendered
