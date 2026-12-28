"""CPU-only unit tests for Wave 11 Phase 3 Parallel Colab AF3H Runner (ZERO Colab VMs provisioned)."""
from __future__ import annotations

import json
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import colab_af3_hall_worker as worker  # noqa: E402
import run_wave11_phase3_colab as p3  # noqa: E402


def test_resolve_colab_bin_no_hardcoded_mac_path() -> None:
    src = (SCRIPTS_DIR / "run_wave11_phase3_colab.py").read_text(encoding="utf-8")
    assert "<HOME>" not in src
    resolved = p3.resolve_colab_bin()
    assert resolved.name == "colab"


def test_phase3_dry_check_builds_6_verified_trajectories_and_bundles(tmp_path: Path) -> None:
    report = p3.run_dry_check(out_dir=tmp_path / "dry_out", steps=120)
    assert report["status"] == "PHASE3_COLAB_DRY_CHECK_PASS"
    assert report["n_trajectories"] == 6
    assert report["n_seeded"] == 4
    assert report["n_blank_controls"] == 2
    assert report["sushi4_len"] == 84
    assert report["sushi4_align_rmsd_A"] == pytest.approx(0.0, abs=1e-6)
    assert report["unpaired_msa_rows"] == 770
    assert report["paired_msa_len"] == 0
    assert report["full_bare_domain_atoms"] == 6778

    for tr in report["trajectories"]:
        assert tr["glyco_tokens"] <= 384
        assert tr["sub_epitope_chains"] == ["H", "K", "N"]
        assert tr["states"] == ["glyco", "bare", "apo"]
        tar_p = Path(tr["bundle_path"])
        assert tar_p.exists() and tar_p.stat().st_size > 10_000
        with tarfile.open(tar_p, "r:gz") as tf:
            names = set(tf.getnames())
            assert "colab_af3_hall_worker.py" in names
            assert "config.json" in names
            assert "traj_meta.json" in names
            assert "inputs/full_bare_model.cif" in names
            assert "inputs/sushi4_549_632_mature.fasta" in names
            assert "inputs/sushi4_549_632_unpaired_msa.json" in names
            assert "af3_hall/mcmc.py" in names
            assert "af3_hall/scoring.py" in names
            assert not any("af3.bin" in nm.lower() for nm in names)

    # Also verify optional --enable-decoy-n523 adds lazy decoy_n523 state cleanly
    report_dec = p3.run_dry_check(out_dir=tmp_path / "dry_dec", steps=120, enable_decoy_n523=True)
    assert all(tr["states"] == ["glyco", "bare", "decoy_n523", "apo"] for tr in report_dec["trajectories"])


def test_bundle_forbids_private_af3_weights_and_worker_fails_loudly_if_missing(tmp_path: Path) -> None:
    trajs = p3.build_phase3_trajectories()
    fake_af3_bin = tmp_path / "af3.bin"
    fake_af3_bin.write_bytes(b"fake_private_weights")
    with pytest.raises(p3.SecurityError, match="Forbidden private weight"):
        p3.build_phase3_bundle(trajs[0], tmp_path / "stage", soluble_mpnn_weights=fake_af3_bin)

    # Worker locate_drive_af3_weights fails loudly when missing, finds when present
    with pytest.raises(FileNotFoundError, match="af3.bin"):
        worker.locate_drive_af3_weights(
            explicit_path=str(tmp_path / "no_drive" / "af3.bin"),
            candidates=(str(tmp_path / "also_missing" / "af3.bin"),),
        )
    found = worker.locate_drive_af3_weights(explicit_path=str(fake_af3_bin), candidates=())
    assert found == fake_af3_bin


def test_blank_control_early_kill_logic() -> None:
    low_jsonl = "\n".join(
        json.dumps({"step": s, "glycan_iptm_min2": 0.12 if s < 50 else 0.18}) for s in range(81)
    )
    kill, reason = p3.check_blank_early_kill(low_jsonl, is_blank_control=True, kill_step=80, min2_iptm_thresh=0.25)
    assert kill is True and "EARLY_KILL_BLANK_CTL" in reason

    # Seeded lead is NEVER early-killed
    kill_seed, _ = p3.check_blank_early_kill(low_jsonl, is_blank_control=False, kill_step=80, min2_iptm_thresh=0.25)
    assert kill_seed is False

    # Blank control above 0.25 is NOT early-killed
    high_jsonl = "\n".join(
        json.dumps({"step": s, "glycan_iptm_min2": 0.31 if s == 60 else 0.10}) for s in range(81)
    )
    kill_hi, _ = p3.check_blank_early_kill(high_jsonl, is_blank_control=True, kill_step=80, min2_iptm_thresh=0.25)
    assert kill_hi is False


def test_colab_lifecycle_stop_swarm_412_retry_and_mandatory_finally_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trajs = p3.build_phase3_trajectories()
    out_dir = tmp_path / "swarm"
    out_dir.mkdir()
    bundle = p3.build_phase3_bundle(trajs[0], tmp_path / "bundles")

    # 1) STOP_SWARM sentinel skips provisioning cleanly without calling colab CLI
    (out_dir / p3.STOP_SWARM_FILENAME).write_text("stop\n", encoding="utf-8")
    res_stop = p3.run_trajectory_on_colab(
        trajs[0], bundle_tar=bundle, out_dir=out_dir, colab_bin=Path("/usr/bin/true")
    )
    assert res_stop["status"] == "STOPPED"
    (out_dir / p3.STOP_SWARM_FILENAME).unlink()

    # 2) Mocked VM: first `new` hits 412 TooManyAssignments, second succeeds, `drivemount` runs,
    #    worker exits rc=2 (missing af3.bin on Drive) -> MUST still execute `stop -s <sess>` in finally!
    calls: list[tuple[list[str], dict[str, str]]] = []
    new_attempts = {"n": 0}

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append((list(cmd), dict(kwargs.get("env") or {})))
        if "new" in cmd:
            new_attempts["n"] += 1
            if new_attempts["n"] == 1:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="TooManyAssignmentsError: 412")
            return subprocess.CompletedProcess(cmd, 0, stdout="created\n", stderr="")
        if "ssh" in cmd or "exec" in cmd:
            if any("poll" in str(a) for a in cmd):
                return subprocess.CompletedProcess(cmd, 0, stdout="WORKER_DONE rc=2 step=-1\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="DETACHED_LAUNCH_OK\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    monkeypatch.setattr(p3.subprocess, "run", _fake_run)
    monkeypatch.setattr(p3.time, "sleep", lambda _s: None)

    with pytest.raises(RuntimeError, match="Worker failed \\(rc=2\\)"):
        p3.run_trajectory_on_colab(
            trajs[0],
            bundle_tar=bundle,
            out_dir=out_dir,
            colab_bin=Path("/usr/bin/colab"),
            gpu_preference=("A100",),
            poll_interval_sec=0.0,
            max_polls=3,
        )

    subcmds = [c[0] for c in calls]
    # Verify isolated --config, --auth=oauth2, COLAB_CLI_ASSIGN_RETRIES=1, drivemount, separate ssh argv, and mandatory stop!
    new_calls = [c for c in calls if "new" in c[0]]
    assert len(new_calls) == 2
    assert all(c[1].get("COLAB_CLI_ASSIGN_RETRIES") == "1" for c in new_calls)
    assert any("drivemount" in c and "/content/drive" in c for c in subcmds)
    assert any("stop" in c and trajs[0]["meta"]["session_name"] in c for c in subcmds)
    assert all("--auth=oauth2" in c and "--config" in c for c in subcmds)

    # BLOCKER 3: verify separate ["--", "python3", "/content/..."] argv tokens for colab ssh
    ssh_calls = [c for c in subcmds if "ssh" in c]
    if ssh_calls:
        for sc in ssh_calls:
            dd = sc.index("--")
            assert sc[dd + 1] == "python3"
            assert sc[dd + 2].startswith("/content/")
            assert " " not in sc[dd + 1] and " " not in sc[dd + 2]


def test_gate_b_zstandard_decompression_mpnn_loud_fail_and_swarm_exception_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Gate B Blockers 1, 2, 3 and Minor (zstandard .zst, MPNN rc=3 loud fail, no <DATA_ROOT>, swarm isolation)."""
    # 1) ZERO <DATA_ROOT> paths in generated Colab trajectory configs
    trajs = p3.build_phase3_trajectories()
    for t in trajs:
        for k, v in t["config"].items():
            if isinstance(v, str):
                assert "<DATA_ROOT>" not in v, f"Leaked work path in Colab config[{k}]={v}"

    # 2) BLOCKER 1: prepare_model_dir uses Python zstandard (never shells out to `zstd` binary!)
    class _FakeZstdDecompressor:
        def copy_stream(self, src_fh: Any, dst_fh: Any) -> None:
            raw = src_fh.read()
            assert raw.startswith(b"ZSTD_FAKE:")
            dst_fh.write(raw[len(b"ZSTD_FAKE:") :])

    class _FakeZstdModule:
        ZstdDecompressor = _FakeZstdDecompressor

    monkeypatch.setitem(sys.modules, "zstandard", _FakeZstdModule)
    zst_in = tmp_path / "af3.bin.zst"
    zst_in.write_bytes(b"ZSTD_FAKE:MODEL_PAYLOAD_OK")
    out_mdir = worker.prepare_model_dir(zst_in, tmp_path / "models_out")
    assert (out_mdir / "af3.bin").read_bytes() == b"MODEL_PAYLOAD_OK"

    # 3) BLOCKER 2: worker.main() fails loudly with rc=3 when MPNN is missing and allow_no_mpnn=False
    work_dir = tmp_path / "w_mpnn_fail"
    work_dir.mkdir()
    fake_drive_w = tmp_path / "drive_af3.bin"
    fake_drive_w.write_bytes(b"weights")
    (work_dir / "traj_meta.json").write_text(
        json.dumps(
            {
                "traj_id": "t_mpnn_fail",
                "selection_role": "PHASE3_SEED_2",
                "drive_af3_path": str(fake_drive_w),
                "drive_af3_cache": str(tmp_path / "cache"),
                "drive_jax_cache": str(tmp_path / "jax_cache"),
                "drive_mpnn_dir": str(tmp_path / "no_mpnn_dir"),
                "disable_mpnn_fetch": True,
                "allow_no_mpnn": False,
            }
        ),
        encoding="utf-8",
    )
    (work_dir / "config.json").write_text(
        json.dumps({"steps": 1, "out_dir": str(work_dir / "run")}),
        encoding="utf-8",
    )
    monkeypatch.setenv("W11_WORK_DIR", str(work_dir))
    monkeypatch.setenv("W11_OUT_TAR", str(tmp_path / "out.tar.gz"))
    monkeypatch.setattr(worker, "ensure_alphafold3_installed", lambda _c: None)
    monkeypatch.setattr(worker, "DEFAULT_DRIVE_MPNN_CANDIDATES", ())
    assert worker.main() == 3

    # 4) Minor: run_swarm catches per-future exceptions, STILL calls query_sessions(), and writes summary JSON
    swarm_dir = tmp_path / "swarm_iso"
    fake_colab = tmp_path / "colab"
    fake_colab.write_text("#!/bin/sh\n", encoding="utf-8")
    sessions_checked = {"called": False}

    def _fake_run_traj(traj: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        if traj["meta"]["traj_index"] == 1:
            raise RuntimeError("simulated VM crash")
        return {"traj_id": traj["meta"]["traj_id"], "session": traj["meta"]["session_name"], "status": "OK"}

    def _fake_sessions(_bin: Path) -> list[str]:
        sessions_checked["called"] = True
        return []

    monkeypatch.setattr(p3, "run_trajectory_on_colab", _fake_run_traj)
    monkeypatch.setattr(p3, "query_usage", lambda _b: {"balance_cu": 100.0, "active_assignments": 0})
    monkeypatch.setattr(p3, "query_sessions", _fake_sessions)

    args = p3.build_parser().parse_args(
        ["--run", "--out-dir", str(swarm_dir), "--colab-bin", str(fake_colab), "--max-concurrent", "2", "--stagger-sec", "0"]
    )
    rc = p3.run_swarm(args)
    assert rc == 1  # non-zero because 1 trajectory failed
    assert sessions_checked["called"] is True  # leak check ALWAYS ran!
    summ_path = swarm_dir / "phase3_colab_summary.json"
    assert summ_path.exists()
    summ = json.loads(summ_path.read_text(encoding="utf-8"))
    assert summ["n_total"] == 6 and summ["n_failed"] == 1 and summ["leaked_sessions_after"] == []
    assert any(r["status"] == "FAILED" and "simulated VM crash" in r["error"] for r in summ["results"])
