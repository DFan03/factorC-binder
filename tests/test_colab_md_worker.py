"""CPU-only unit tests for Workstream 1B: Multi-GPU Colab OpenMM CUDA MD Fleet Launcher (`colab_md_worker.py`)."""
from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "glyco_binders" / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

import colab_af3h_worker as af3w  # noqa: E402
import colab_md_worker as cmdw  # noqa: E402
import run_wave11_colab_af3h as af3h  # noqa: E402
import run_wave11_optionC_colab as optc  # noqa: E402
from test_wave11_colab_af3h_chunked import _write_local_mock_rclone  # noqa: E402


def test_gpu_fallback_order_parsing_bundle_privacy_and_wipe_in_finally(tmp_path: Path) -> None:
    # 1) GPU fallback order parsing
    assert cmdw.parse_md_gpu_fallback_order(None) == ["H100", "A100", "G4", "L4", "T4"]
    assert cmdw.parse_md_gpu_fallback_order("h100, a100, g4, l4, t4, A100") == ["H100", "A100", "G4", "L4", "T4"]
    assert cmdw.parse_md_gpu_fallback_order("L4,T4") == ["L4", "T4"]
    with pytest.raises(ValueError, match="Unsupported Colab MD GPU tier"):
        cmdw.parse_md_gpu_fallback_order("RTX4090")

    # 2) Bundle hygiene: zero rclone.conf / secrets / af3.bin, rejects rclone-named input
    in_cif = tmp_path / "target_a3g3f.cif"
    in_cif.write_text("data_test\n#\n", encoding="utf-8")
    bmeta = cmdw.build_colab_md_bundle(
        tmp_path / "out",
        shard_id="rep_gg1",
        input_struct=in_cif,
        job_cfg={"input_struct_name": in_cif.name, "velocity_seed": 101},
    )
    assert bmeta["zero_rclone_conf_in_bundle"] is True
    assert bmeta["zero_af3_bin_in_bundle"] is True
    with tarfile.open(bmeta["bundle_path"], "r:gz") as tf:
        names = tf.getnames()
    assert "colab_md_worker.py" in names and "run_wave12_explicit_md_filter.py" in names
    assert all("rclone" not in nm.lower() for nm in names)

    bad_file = tmp_path / "rclone_leaked.cif"
    bad_file.write_text("secret\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Refusing to pack"):
        cmdw.build_colab_md_bundle(
            tmp_path / "out_bad", shard_id="bad", input_struct=bad_file, job_cfg={"input_struct_name": bad_file.name}
        )

    # 3) Mandatory finally: wipe /tmp/.rclone_ephemeral.conf & /content/openmm_cuda_env BEFORE colab stop!
    wipe_py = cmdw.build_remote_md_wipe_py()
    assert "/tmp/.rclone_ephemeral.conf" in wipe_py
    assert "/content/openmm_cuda_env" in wipe_py
    src = inspect.getsource(cmdw.run_colab_md_replica)
    idx_fin = src.index("finally:")
    idx_wipe = src.index("build_remote_md_wipe_py()", idx_fin)
    idx_stop = src.index("build_colab_stop_cmd(", idx_fin)
    assert idx_fin < idx_wipe < idx_stop


def test_openmm_cuda_env_gdrive_cache_roundtrip_and_micromamba_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if shutil.which("zstd") is None:
        pytest.skip("zstd not installed locally")

    store_dir = tmp_path / "gdrive_store"
    rclone_bin = tmp_path / "mock_rclone"
    rclone_conf = tmp_path / ".rclone_ephemeral.conf"
    rclone_conf.write_text("[gdrive]\ntype = drive\n", encoding="utf-8")
    _write_local_mock_rclone(rclone_bin, store_dir)
    remote = "gdrive:af3_colab_cache"

    # Build a synthetic self-contained openmm_cuda_env whose python prints OPENMM_CUDA_OK
    arch_root = tmp_path / "vm1_root"
    env_dir = arch_root / "content" / "openmm_cuda_env"
    (env_dir / "bin").mkdir(parents=True)
    py_bin = env_dir / "bin" / "python"
    py_bin.write_text("#!/bin/sh\necho 'OPENMM_CUDA_OK 8.1.1 CUDA'\n", encoding="utf-8")
    py_bin.chmod(0o755)

    # Push atomically with --drive-chunk-size 128M (asserted inside _write_local_mock_rclone!)
    assert cmdw.push_openmm_env_to_gdrive_cache(
        remote=remote, env_dir=env_dir, rclone_bin=rclone_bin, rclone_conf=rclone_conf, archive_root=arch_root
    ) is True
    assert af3w.rclone_remote_file_exists(remote, cmdw.OPENMM_ENV_CACHE_NAME, rclone_bin=rclone_bin, rclone_conf=rclone_conf) is True

    # VM #2 unpacks into fresh root -> MUST skip micromamba cold build!
    vm2_root = tmp_path / "vm2_root"
    vm2_root.mkdir()
    vm2_env = vm2_root / "content" / "openmm_cuda_env"
    orig_pull = cmdw.pull_openmm_env_from_gdrive_cache
    monkeypatch.setattr(cmdw, "pull_openmm_env_from_gdrive_cache", lambda **kw: orig_pull(**kw, extract_root=vm2_root))
    monkeypatch.setattr(
        cmdw,
        "build_openmm_micromamba_create_cmd",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("micromamba cold build MUST be skipped on Drive cache hit!")),
    )
    resolved_py = cmdw.setup_colab_openmm_cuda_env(
        env_dir=vm2_env,
        log_dir=tmp_path / "logs",
        gdrive_cache_remote=remote,
        rclone_bin=rclone_bin,
        rclone_conf=rclone_conf,
    )
    assert resolved_py == vm2_env / "bin" / "python"


def test_colab_md_worker_dry_check_and_cmd_forwarding(tmp_path: Path) -> None:
    in_cif = tmp_path / "s4s5_a3g3f.cif"
    in_cif.write_text("data_s4s5\n#\n", encoding="utf-8")
    args = argparse.Namespace(
        gpu_fallback_order="H100,A100,G4,L4,T4",
        high_mem=False,
        shard_id="gg_s101",
        input_struct=in_cif,
        full_bare_cif=None,
        track="track4_polar",
        forcefield="amber_glycam_opc",
        stages="apo,holo,neighbor_glycan,bare",
        apo_target_glycan_only=True,
        seed_alpha16_rotamer="gg",
        velocity_seed=101,
        duration_ns=100.0,
        smoke_ps=None,
        checkpoint_every_ns=10.0,
        resume_checkpoint=True,
        n_clusters=5,
        poll_interval=120.0,
        chunk_mb=16,
        gdrive_cache_remote="gdrive:af3_colab_cache",
        no_gdrive_cache=False,
        rclone_bin=af3h.DEFAULT_LOCAL_RCLONE_BIN,
        rclone_conf=af3h.DEFAULT_LOCAL_RCLONE_CONF,
        colab_bin=af3h.DEFAULT_COLAB_BIN,
        out_dir=tmp_path / "dry_md",
    )
    rep = cmdw.run_dry_check(args)
    assert rep["status"] == "COLAB_MD_WORKER_DRY_CHECK_PASS"
    assert rep["gpu_fallback_order"] == ["H100", "A100", "G4", "L4", "T4"]
    assert rep["remote_wipe_before_stop_verified"] is True
    assert rep["cuda_platform_verify_wired"] is True
    assert rep["bundle"]["zero_rclone_conf_in_bundle"] is True
    md_cmd = rep["md_filter_cmd_preview"]
    assert "--apo-target-glycan-only" in md_cmd
    assert md_cmd[md_cmd.index("--seed-alpha16-rotamer") + 1] == "gg"
    assert md_cmd[md_cmd.index("--velocity-seed") + 1] == "101"
    assert md_cmd[md_cmd.index("--checkpoint-every-ns") + 1] == "10.0"
    assert "--resume-checkpoint" in md_cmd
    assert md_cmd[md_cmd.index("--platform") + 1] == "CUDA"
    assert "cuda-version>=12.2,<13" in rep["micromamba_cmd_preview"]


def test_unpacked_colab_bundle_isolated_subprocess_imports_with_empty_pythonpath(tmp_path: Path) -> None:
    """Blocker 1: Unpack real MD tarball into isolated dir and run BOTH scripts with `PYTHONPATH=''` (zero ModuleNotFoundError!)."""
    real_c0 = REPO_ROOT / "glyco_binders/inputs/wave11_optionC_stageC0/optionC_comp_s4s5_549_726_a3g3f.cif"
    assert real_c0.exists(), f"Missing real Stage C0 CIF: {real_c0}"

    body = cmdw.build_remote_md_worker_body(gdrive_cache_remote="gdrive:af3_colab_cache")
    assert "PYTHONPATH=/content/colab_md:/content/colab_md/hallucination" in body

    bmeta = cmdw.build_colab_md_bundle(
        tmp_path / "stage_out",
        shard_id="iso1",
        input_struct=real_c0,
        job_cfg={"input_struct_name": real_c0.name, "apo_target_glycan_only": True, "velocity_seed": 101},
    )
    unpacked = tmp_path / "unpacked_colab_md"
    unpacked.mkdir()
    with tarfile.open(bmeta["bundle_path"], "r:gz") as tf:
        tf.extractall(unpacked)

    clean_env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": "",
        "HOME": str(tmp_path / "fake_home"),
    }
    p_worker = subprocess.run(
        [
            sys.executable,
            str(unpacked / "colab_md_worker.py"),
            "--dry-check",
            "--no-gdrive-cache",
            "--apo-target-glycan-only",
            "--input-struct",
            str(unpacked / "inputs" / real_c0.name),
            "--out-dir",
            str(tmp_path / "iso_worker_out"),
        ],
        cwd=str(unpacked),
        env=clean_env,
        text=True,
        capture_output=True,
        timeout=30.0,
    )
    assert p_worker.returncode == 0, f"Unpacked colab_md_worker failed:\nSTDOUT:{p_worker.stdout}\nSTDERR:{p_worker.stderr}"
    assert "COLAB_MD_WORKER_DRY_CHECK_PASS" in p_worker.stdout

    p_md = subprocess.run(
        [
            sys.executable,
            str(unpacked / "run_wave12_explicit_md_filter.py"),
            "--dry-run",
            "--apo-target-glycan-only",
            "--seed-alpha16-rotamer",
            "gg",
            "--input-struct",
            str(unpacked / "inputs" / real_c0.name),
            "--run-dir",
            str(tmp_path / "iso_md_out"),
        ],
        cwd=str(unpacked),
        env=clean_env,
        text=True,
        capture_output=True,
        timeout=30.0,
    )
    assert p_md.returncode == 0, f"Unpacked explicit_md_filter failed:\nSTDOUT:{p_md.stdout}\nSTDERR:{p_md.stderr}"
    assert "WAVE12_EXPLICIT_MD_DRY_RUN_PASS" in p_md.stdout


def test_remote_worker_finally_never_deletes_dot_config_rclone_conf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Blocker 2: `finally:` MUST NEVER unlink `~/.config/...` credentials while `/tmp/...` ephemeral conf IS unlinked."""
    cfg_like = tmp_path / "fake_home" / ".config" / "rclone" / "rclone.conf"
    cfg_like.parent.mkdir(parents=True)
    cfg_like.write_text("[gdrive]\ntoken = keep_me\n", encoding="utf-8")

    ephem_conf = tmp_path / "ephemeral_rclone.conf"
    ephem_conf.write_text("[gdrive]\ntoken = wipe_me\n", encoding="utf-8")

    assert cmdw.is_ephemeral_rclone_conf_path(af3h.DEFAULT_LOCAL_RCLONE_CONF) is False
    assert cmdw.is_ephemeral_rclone_conf_path(cfg_like) is False
    assert cmdw.is_ephemeral_rclone_conf_path(af3h.REMOTE_RCLONE_CONF) is True
    assert cmdw.is_ephemeral_rclone_conf_path(ephem_conf) is True

    job_cfg = tmp_path / "md_job_config.json"
    job_cfg.write_text(json.dumps({"input_struct_name": "a.cif"}), encoding="utf-8")
    monkeypatch.setattr(
        cmdw,
        "setup_colab_openmm_cuda_env",
        lambda **kw: (_ for _ in ()).throw(RuntimeError("simulated setup failure")),
    )

    for conf_path in (cfg_like, ephem_conf):
        ns = argparse.Namespace(
            gdrive_cache_remote="gdrive:af3_colab_cache",
            rclone_bin=Path("/usr/local/bin/rclone"),
            rclone_conf=conf_path,
            out_dir=tmp_path / "out_w",
            job_config=job_cfg,
            work_dir=tmp_path,
            openmm_env_dir=tmp_path / "env",
        )
        with pytest.raises(RuntimeError, match="simulated setup failure"):
            cmdw.run_remote_colab_md_worker(ns)

    assert cfg_like.exists(), "CRITICAL: ~/.config-like rclone.conf MUST NEVER be deleted in finally:!"
    assert not ephem_conf.exists(), "Ephemeral /tmp/... rclone.conf MUST be deleted in finally:!"


def test_resilient_poll_step_gated_atomic_sync_and_dirty_env_wipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Blocker 4: dirty cached env wipe before rebuild, step-gated atomic sync (no duplicate prefix), and resilient poll."""
    # 1) Dirty cached env failing OPENMM_CUDA_OK MUST be wiped cleanly before rebuild
    if shutil.which("zstd") is not None:
        store_dir = tmp_path / "gdrive_bad"
        rclone_bin = tmp_path / "mock_rclone"
        rclone_conf = tmp_path / "ephem.conf"
        rclone_conf.write_text("[gdrive]\ntype = drive\n", encoding="utf-8")
        _write_local_mock_rclone(rclone_bin, store_dir)

        bad_arch = tmp_path / "bad_arch"
        bad_env = bad_arch / "content" / "openmm_cuda_env"
        (bad_env / "bin").mkdir(parents=True)
        bad_py = bad_env / "bin" / "python"
        bad_py.write_text("#!/bin/sh\necho 'CUDA MISSING' >&2; exit 1\n", encoding="utf-8")
        bad_py.chmod(0o755)
        cmdw.push_openmm_env_to_gdrive_cache(
            remote="gdrive:af3_colab_cache", env_dir=bad_env, rclone_bin=rclone_bin, rclone_conf=rclone_conf, archive_root=bad_arch
        )
        dst_root = tmp_path / "dst_root"
        dst_root.mkdir()
        dst_env = dst_root / "content" / "openmm_cuda_env"
        res = cmdw.pull_openmm_env_from_gdrive_cache(
            remote="gdrive:af3_colab_cache", env_dir=dst_env, rclone_bin=rclone_bin, rclone_conf=rclone_conf, extract_root=dst_root
        )
        assert res is None
        assert not dst_env.exists(), "Dirty cached OpenMM env MUST be wiped via shutil.rmtree before rebuild!"

    # 2) Step-gated atomic sync & zero duplicate `{st}_{st}_` filename prefix
    sync_dir = tmp_path / "live_sync"
    dl_calls: list[str] = []
    remote_state: dict[str, Any] = {"step": 100, "fail_pdb": False}

    def _fake_download_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        r_path = cmd[-2]
        l_path = Path(cmd[-1])
        dl_calls.append(Path(r_path).name)
        if r_path.endswith("_metrics_live.json"):
            l_path.write_text(json.dumps({"step": remote_state["step"], "temperature_K": 300.2}), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if r_path.endswith("_state.chk"):
            l_path.write_bytes(f"CHK_STEP_{remote_state['step']}".encode())
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if r_path.endswith("_traj.pdb"):
            if remote_state["fail_pdb"]:
                raise subprocess.TimeoutExpired(cmd, 180.0)
            l_path.write_text(f"MODEL        1\nREMARK STEP {remote_state['step']}\nENDMDL\n", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.CompletedProcess(cmd, 1, "", "not found")

    monkeypatch.setattr(cmdw.subprocess, "run", _fake_download_run)
    last_steps: dict[str, int] = {}

    # Poll 1: step=100 -> downloads metrics, chk, traj.pdb directly (NO duplicate prefix!)
    t1 = cmdw._sync_live_telemetry_from_colab(
        Path("/bin/colab"), tmp_path / "c.json", "s1", "/content/colab_md/out", sync_dir, ("apo_glycan",),
        last_synced_steps=last_steps,
    )
    assert t1["apo_glycan"]["step"] == 100 and last_steps["apo_glycan"] == 100
    assert (sync_dir / "apo_glycan_metrics_live.json").exists()
    assert (sync_dir / "apo_glycan_state.chk").read_bytes() == b"CHK_STEP_100"
    assert "REMARK STEP 100" in (sync_dir / "apo_glycan_traj.pdb").read_text(encoding="utf-8")
    assert not (sync_dir / "apo_glycan_apo_glycan_metrics_live.json").exists()

    # Poll 2: step unchanged (100) -> MUST NOT re-download _state.chk or _traj.pdb!
    dl_calls.clear()
    cmdw._sync_live_telemetry_from_colab(
        Path("/bin/colab"), tmp_path / "c.json", "s1", "/content/colab_md/out", sync_dir, ("apo_glycan",),
        last_synced_steps=last_steps,
    )
    assert dl_calls == ["apo_glycan_metrics_live.json"]

    # Poll 3: step advances to 200, traj.pdb times out -> old traj.pdb preserved intact, chk updated atomically, zero stray .tmp!
    remote_state["step"] = 200
    remote_state["fail_pdb"] = True
    cmdw._sync_live_telemetry_from_colab(
        Path("/bin/colab"), tmp_path / "c.json", "s1", "/content/colab_md/out", sync_dir, ("apo_glycan",),
        last_synced_steps=last_steps,
    )
    assert (sync_dir / "apo_glycan_state.chk").read_bytes() == b"CHK_STEP_200"
    assert "REMARK STEP 100" in (sync_dir / "apo_glycan_traj.pdb").read_text(encoding="utf-8")
    assert not any(p.name.startswith(".") for p in sync_dir.iterdir())

    # 3) Resilient poll loop: recovers from transient TimeoutExpired + CalledProcessError; aborts at max_consecutive_errors=5
    poll_events: list[Any] = [
        subprocess.TimeoutExpired("colab", 45.0),
        subprocess.CompletedProcess(["colab"], 1, "", "transient 503"),
        subprocess.CompletedProcess(["colab"], 0, "DETACHED_STATUS done=0 rc=\n", ""),
        subprocess.TimeoutExpired("colab", 45.0),
        subprocess.CompletedProcess(["colab"], 0, "DETACHED_STATUS done=1 rc=0\n", ""),
    ]
    idx = {"i": 0}

    def _fake_poll_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        ev = poll_events[idx["i"]]
        idx["i"] += 1
        if isinstance(ev, Exception):
            raise ev
        return ev

    monkeypatch.setattr(cmdw.subprocess, "run", _fake_poll_run)
    monkeypatch.setattr(cmdw, "_sync_live_telemetry_from_colab", lambda *a, **kw: {})
    res_poll = cmdw.poll_colab_md_until_done(
        Path("/bin/colab"), tmp_path / "c.json", "s1", tmp_path / "out_p", ("apo_glycan",),
        poll_interval=0.0, max_polls=10, max_consecutive_errors=5,
    )
    assert res_poll["polls"] == 5

    # Now verify 5 consecutive timeouts DOES raise RuntimeError
    monkeypatch.setattr(
        cmdw.subprocess, "run", lambda *a, **kw: (_ for _ in ()).throw(subprocess.TimeoutExpired("colab", 45.0))
    )
    with pytest.raises(RuntimeError, match="5 consecutive errors"):
        cmdw.poll_colab_md_until_done(
            Path("/bin/colab"), tmp_path / "c.json", "s1", tmp_path / "out_p2", ("apo_glycan",),
            poll_interval=0.0, max_polls=10, max_consecutive_errors=5,
        )


def test_wave15_strict_h100_a100_retry_never_drops_to_t4_l4(tmp_path: Path) -> None:
    assert cmdw.parse_md_gpu_fallback_order(None, strict_high_end=True) == ["H100", "A100"]
    assert cmdw.parse_md_gpu_fallback_order("h100,a100", strict_high_end=True) == ["H100", "A100"]
    for bad in ("H100,A100,L4", "H100,T4", "G4"):
        with pytest.raises(ValueError, match="forbids lower-tier GPU fallback"):
            cmdw.parse_md_gpu_fallback_order(bad, strict_high_end=True)

    # Resilient retry loop: 3 rounds of H100/A100 412/503 before A100 allocates + passes nvidia-smi
    requested_tiers: list[str] = []
    attempt_state = {"assign_calls": 0}

    def _fake_runner(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        if "assign" in cmd or "--gpu" in cmd or "connect" in cmd:
            # Extract requested gpu tier token
            gpu = "UNKNOWN"
            for tok in cmd:
                if tok in ("H100", "A100", "G4", "L4", "T4"):
                    gpu = tok
            requested_tiers.append(gpu)
            attempt_state["assign_calls"] += 1
            if attempt_state["assign_calls"] < 6:
                return subprocess.CompletedProcess(cmd, 1, "", "HTTP 412 Too many assignments")
            return subprocess.CompletedProcess(cmd, 0, "connected", "")
        return subprocess.CompletedProcess(cmd, 0, "NVIDIA A100-SXM4-40GB, 40536 MiB\n", "")

    res = cmdw.provision_strict_md_gpu(
        Path("/bin/colab"),
        tmp_path / "cfg.json",
        "md_s1",
        ["H100", "A100"],
        shard_id="w15_1",
        max_attempts=10,
        strict_high_end=True,
        verify_gpu=True,
        runner=_fake_runner,
        sleep_fn=lambda _s: None,
    )
    assert res["gpu_tier"] == "A100"
    assert "A100-SXM4-40GB" in res["nvidia_smi"]
    assert set(requested_tiers) <= {"H100", "A100"}
    assert "T4" not in requested_tiers and "L4" not in requested_tiers and "G4" not in requested_tiers

    # Reject hardware mismatch if Colab ever attaches a T4 despite H100,A100 request
    def _fake_t4_mismatch(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        if any(tok in ("H100", "A100") for tok in cmd):
            return subprocess.CompletedProcess(cmd, 0, "connected", "")
        return subprocess.CompletedProcess(cmd, 0, "Tesla T4, 15360 MiB\n", "")

    with pytest.raises(RuntimeError, match="refusing T4/L4 fallback"):
        cmdw.provision_strict_md_gpu(
            Path("/bin/colab"),
            tmp_path / "cfg2.json",
            "md_s2",
            ["H100", "A100"],
            shard_id="w15_2",
            max_attempts=3,
            strict_high_end=True,
            verify_gpu=True,
            runner=_fake_t4_mismatch,
            sleep_fn=lambda _s: None,
        )


def test_wave15_pre_md_w11_58_guard_drive_ckpt_and_multichain_dry_check(tmp_path: Path) -> None:
    if shutil.which("zstd") is None:
        pytest.skip("zstd not installed locally")

    # 1) Pre-MD W11-58 broken glycan bond guard (> 2.2 A MUST raise ValueError before provisioning!)
    broken_pdb = tmp_path / "broken_glycan.pdb"
    broken_pdb.write_text(
        "ATOM      1  CA  ASN A  51       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  ND2 ASN A  51       1.000   0.000   0.000  1.00  0.00           N\n"
        "HETATM    3  C1  4YB E   1       5.500   0.000   0.000  1.00  0.00           C\n"
        "END\n",
        encoding="utf-8",
    )
    af3_j = tmp_path / "broken_af3.json"
    af3_j.write_text(json.dumps({"bondedAtomPairs": [[["A", 51, "ND2"], ["E", 1, "C1"]]]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Pre-MD covalent glycan gate FAILED|W11-58"):
        cmdw.verify_pre_md_glycan_integrity(broken_pdb, af3_json=af3_j, max_bond_A=2.2)

    intact_pdb = tmp_path / "intact_glycan.pdb"
    intact_pdb.write_text(
        "ATOM      1  CA  ASN A  51       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  ND2 ASN A  51       1.000   0.000   0.000  1.00  0.00           N\n"
        "HETATM    3  C1  4YB E   1       2.450   0.000   0.000  1.00  0.00           C\n"
        "END\n",
        encoding="utf-8",
    )
    rep_ok = cmdw.verify_pre_md_glycan_integrity(intact_pdb, af3_json=af3_j, max_bond_A=2.2)
    assert rep_ok["n_broken_glycan_bonds"] == 0 and rep_ok["covalent_ok"] is True

    # 2) Drive 2.0-5.0 ns checkpoint push & resume pull roundtrip
    assert cmdw.resolve_wave15_checkpoint_cadence_ns(10.0, wave15_production=True) == 5.0
    assert cmdw.resolve_wave15_checkpoint_cadence_ns(1.0, wave15_production=True) == 2.0
    assert cmdw.resolve_wave15_checkpoint_cadence_ns(2.5, wave15_production=True) == 2.5

    store_dir = tmp_path / "gdrive_ckpt_store"
    rclone_bin = tmp_path / "mock_rclone"
    rclone_conf = tmp_path / "ephem.conf"
    rclone_conf.write_text("[gdrive]\ntype = drive\n", encoding="utf-8")
    _write_local_mock_rclone(rclone_bin, store_dir)

    st_dir = tmp_path / "vm1_stage"
    st_dir.mkdir()
    (st_dir / "w15_arm_state.chk").write_bytes(b"OPENMM_CHK_2_5NS")
    (st_dir / "w15_arm_state.xml").write_text('<State stepCount="833333"/>\n', encoding="utf-8")
    (st_dir / "w15_arm_solvated.pdb").write_text("REMARK NATOMS 4\nEND\n", encoding="utf-8")
    (st_dir / "w15_arm_system.xml").write_text('<System numParticles="4"/>\n', encoding="utf-8")
    (st_dir / "w15_arm_box_meta.json").write_text('{"pca_meta": {"box_nm": [5.0, 5.0, 5.0]}}\n', encoding="utf-8")
    (st_dir / "w15_arm_ckpt_meta.json").write_text('{"step": 833333}\n', encoding="utf-8")
    (st_dir / "w15_arm_metrics_live.json").write_text('{"step": 833333, "sim_time_ns": 2.5}\n', encoding="utf-8")
    (st_dir / "w15_arm_pca.pdb").write_text(intact_pdb.read_text(encoding="utf-8"), encoding="utf-8")
    (st_dir / "w15_arm_traj.pdb").write_text("MODEL        1\nENDMDL\n", encoding="utf-8")

    drive_dir = cmdw.build_drive_md_checkpoint_remote("gdrive:af3_colab_cache", "w15_rep1")
    assert drive_dir == "gdrive:af3_colab_cache/md_checkpoints/w15_rep1"
    pushed = cmdw.push_md_checkpoint_to_gdrive(
        local_stage_dir=st_dir, stage_prefix="w15_arm", remote_dir=str(drive_dir), rclone_bin=rclone_bin, rclone_conf=rclone_conf
    )
    for expected in (
        "w15_arm_state.chk",
        "w15_arm_state.xml",
        "w15_arm_solvated.pdb",
        "w15_arm_system.xml",
        "w15_arm_box_meta.json",
        "w15_arm_ckpt_meta.json",
        "w15_arm_traj.pdb",
    ):
        assert expected in pushed

    vm2_dir = tmp_path / "vm2_stage"
    pulled = cmdw.pull_md_checkpoint_from_gdrive(
        remote_dir=str(drive_dir), local_stage_dir=vm2_dir, stage_prefix="w15_arm", rclone_bin=rclone_bin, rclone_conf=rclone_conf
    )
    assert pulled["resumed_from_drive"] is True
    assert (vm2_dir / "w15_arm_state.chk").read_bytes() == b"OPENMM_CHK_2_5NS"
    assert '<State stepCount="833333"/>' in (vm2_dir / "w15_arm_state.xml").read_text(encoding="utf-8")
    assert (vm2_dir / "w15_arm_solvated.pdb").exists()
    assert (vm2_dir / "w15_arm_system.xml").exists()
    assert (vm2_dir / "w15_arm_box_meta.json").exists()
    assert (vm2_dir / "w15_arm_ckpt_meta.json").exists()

    # Also verify pull_md_checkpoint_from_gdrive succeeds when ONLY portable _state.xml exists (no _state.chk)
    xml_only_drive = cmdw.build_drive_md_checkpoint_remote("gdrive:af3_colab_cache", "w15_xml_only")
    (st_dir / "w15_arm_state.chk").unlink()
    cmdw.push_md_checkpoint_to_gdrive(
        local_stage_dir=st_dir, stage_prefix="w15_arm", remote_dir=str(xml_only_drive), rclone_bin=rclone_bin, rclone_conf=rclone_conf
    )
    vm3_dir = tmp_path / "vm3_stage"
    pulled_xml = cmdw.pull_md_checkpoint_from_gdrive(
        remote_dir=str(xml_only_drive), local_stage_dir=vm3_dir, stage_prefix="w15_arm", rclone_bin=rclone_bin, rclone_conf=rclone_conf
    )
    assert pulled_xml["resumed_from_drive"] is True
    assert "w15_arm_state.xml" in pulled_xml["pulled_files"]
    assert "w15_arm_solvated.pdb" in pulled_xml["pulled_files"]

    # 3) Multi-chain B,C,D and single-chain B Wave 15 production dry-check + bundle check
    for b_spec in ("B", "B,C,D"):
        ns = argparse.Namespace(
            md_mode="wave15_complex",
            wave15_production=True,
            strict_high_end_gpu=True,
            gpu_fallback_order="H100,A100",
            high_mem=True,
            shard_id=f"w15_{b_spec.replace(',', '')}",
            stage_prefix="pos_n624",
            input_struct=intact_pdb,
            af3_json=af3_j,
            full_bare_cif=None,
            binder_chains=b_spec,
            target_chain="A",
            pca_padding_nm=1.0,
            track="track4_polar",
            forcefield="amber_glycam_opc",
            stages="pos_n624",
            apo_target_glycan_only=False,
            seed_alpha16_rotamer="native",
            velocity_seed=101,
            duration_ns=100.0,
            smoke_ps=None,
            checkpoint_every_ns=2.5,
            resume_checkpoint=True,
            drive_checkpoint_remote=None,
            n_clusters=5,
            poll_interval=120.0,
            chunk_mb=16,
            gdrive_cache_remote="gdrive:af3_colab_cache",
            no_gdrive_cache=False,
            rclone_bin=af3h.DEFAULT_LOCAL_RCLONE_BIN,
            rclone_conf=af3h.DEFAULT_LOCAL_RCLONE_CONF,
            colab_bin=af3h.DEFAULT_COLAB_BIN,
            out_dir=tmp_path / f"dry_w15_{b_spec.replace(',', '')}",
        )
        rep = cmdw.run_dry_check(ns)
        assert rep["md_mode"] == "wave15_complex"
        assert rep["gpu_fallback_order"] == ["H100", "A100"]
        assert rep["checkpoint_every_ns"] == 2.5
        assert rep["binder_chains"] == cmdw.parse_binder_chains_spec(b_spec)
        assert "--remote-wave15-md" in rep["md_filter_cmd_preview"]
        with tarfile.open(rep["bundle"]["bundle_path"], "r:gz") as tf:
            names = tf.getnames()
        assert "run_wave14d_stage3_trimer_md.py" in names
        assert f"inputs/{af3_j.name}" in names
        assert all("rfd3" not in nm.lower() for nm in names)


def test_wave15_complex_openmm_md_calls_analyze_with_af3_json_and_full_bare_map_and_cli_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify BLOCKER-5 (af3_json_path + full_bare_map forwarded to analyze_trimer_stage3_arm) & WARN-MD-CLI."""
    import numpy as np  # noqa: E402
    import run_wave14b_5state_counterscreen as cs5  # noqa: E402
    import run_wave14d_stage3_trimer_md as s3md  # noqa: E402
    from af3_hall import structure as st_mod  # noqa: E402

    # 1) WARN-MD-CLI: --wave15-production without explicit --gpu-fallback-order resets default 4-tier cleanly
    ns_default = argparse.Namespace(gpu_fallback_order=",".join(cmdw.DEFAULT_GPU_FALLBACK_ORDER))
    assert cmdw._resolve_md_gpu_fallback_order(ns_default, strict_he=True) == ["H100", "A100"]
    with pytest.raises(ValueError, match="Strict H100/A100"):
        cmdw._resolve_md_gpu_fallback_order(argparse.Namespace(gpu_fallback_order="H100,T4"), strict_he=True)

    # 2) BLOCKER-5: run_wave15_complex_openmm_md forwards af3_json_path & full_bare_map -> analyze_trimer_stage3_arm
    work_dir = tmp_path / "work_md"
    out_dir = tmp_path / "out_md"
    in_dir = work_dir / "inputs"
    in_dir.mkdir(parents=True)
    in_cif = in_dir / "w15_cand_pos.cif"
    in_cif.write_text("data_mock\n#\n", encoding="utf-8")
    af3_j = in_dir / "w15_cand_pos.json"
    af3_j.write_text(json.dumps({"name": "w15_cand", "bondedAtomPairs": [[["A", 51, "ND2"], ["E", 1, "C1"]]]}), encoding="utf-8")
    fb_cif = in_dir / "full_bare_model.cif"
    fb_cif.write_text("data_fb\n#\n", encoding="utf-8")

    monkeypatch.setattr(cmdw, "verify_pre_md_glycan_integrity", lambda *_a, **_kw: {"covalent_ok": True, "n_broken_glycan_bonds": 0})
    monkeypatch.setattr(
        cs5,
        "prepare_stage3_md_pdb",
        lambda _in, _j, raw_pdb, **_kw: (Path(raw_pdb).write_text("END\n", encoding="utf-8"), {"binder_chains": ["B"]})[1],
    )
    monkeypatch.setattr(s3md, "verify_pdb_glycosidic_bonds", lambda *_a, **_kw: {"n_broken_glycan_bonds": 0})

    fake_fb = st_mod.FullBareStericMap(
        s4_ca=np.zeros((1, 3), dtype=np.float64),
        domain_heavy_xyz=np.zeros((0, 3), dtype=np.float64),
        s4_range=(549, 632),
        exclude_ranges=(),
        kdtree=None,
    )
    monkeypatch.setattr(st_mod, "load_full_bare_steric_map", lambda p, **_kw: fake_fb if Path(p) == fb_cif else None)

    def _fake_openmm_arm(**kw: Any) -> dict[str, Any]:
        traj_p = Path(kw["arm_dir"]) / f"{kw['arm_name']}_traj.pdb"
        traj_p.write_text("MODEL 1\nENDMDL\n", encoding="utf-8")
        return {"traj_pdb": str(traj_p), "duration_ns": float(kw["duration_ns"])}

    captured: dict[str, Any] = {}

    def _spy_analyze(*, arm_name: str, traj_pdb: Path, af3_json_path: Path, binder_chains: Any, target_chain: str, full_bare_map: Any = None, **_kw: Any) -> dict[str, Any]:
        captured.update(
            {
                "arm_name": arm_name,
                "traj_pdb": traj_pdb,
                "af3_json_path": af3_json_path,
                "binder_chains": tuple(binder_chains),
                "target_chain": target_chain,
                "full_bare_map": full_bare_map,
            }
        )
        return {"f_3Gal": 0.92, "n_full994_clash_frames": 0}

    monkeypatch.setattr(s3md, "run_openmm_trimer_arm", _fake_openmm_arm)
    monkeypatch.setattr(s3md, "analyze_trimer_stage3_arm", _spy_analyze)

    rep = cmdw.run_wave15_complex_openmm_md(
        job_cfg={
            "md_mode": "wave15_complex",
            "shard_id": "w15_md1",
            "stage_prefix": "pos_n624",
            "input_struct_name": in_cif.name,
            "af3_json_name": af3_j.name,
            "full_bare_name": fb_cif.name,
            "binder_chains": ["B"],
            "target_chain": "A",
            "duration_ns": 100.0,
            "checkpoint_every_ns": 2.5,
        },
        work_dir=work_dir,
        out_dir=out_dir,
    )
    assert captured["af3_json_path"] == af3_j
    assert captured["full_bare_map"] is fake_fb
    assert captured["binder_chains"] == ("B",)
    assert rep["full_bare_checked"] is True
    assert rep["analysis"]["f_3Gal"] == 0.92
    assert (out_dir / "pos_n624" / "pos_n624_wave15_md_summary.json").exists()


def test_blackwell_sm120_openmm_guard_and_a100_l4_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Blackwell sm_120 (`G4`) uses `openmm>=8.4` + `cuda-version>=12.8` (with `openmm[cuda13]>=8.4` pip fallback), preserving A100/L4."""
    assert cmdw.parse_compute_cap("12.0\n") == (12, 0)
    assert cmdw.parse_compute_cap("8.0\n8.9\n") == (8, 9)
    assert cmdw.is_blackwell_compute_cap((12, 0)) is True
    assert cmdw.is_blackwell_compute_cap((8, 0)) is False
    assert cmdw.resolve_openmm_env_cache_name((12, 0)) == "openmm_cuda_env_sm120.tar.zst"
    assert cmdw.resolve_openmm_env_cache_name((8, 0)) == cmdw.OPENMM_ENV_CACHE_NAME

    sm120_cmd = cmdw.build_openmm_micromamba_create_cmd(Path("/tmp/micromamba"), compute_cap=(12, 0))
    assert "openmm>=8.4" in sm120_cmd
    assert "cuda-version>=12.8,<13.1" in sm120_cmd
    for cap in ((8, 0), (8, 9), None):
        leg_cmd = cmdw.build_openmm_micromamba_create_cmd(Path("/tmp/micromamba"), compute_cap=cap)
        assert "openmm>=8.1" in leg_cmd
        assert "cuda-version>=12.2,<13" in leg_cmd

    v_sm120 = cmdw.build_openmm_cuda_verify_py(require_blackwell_context=True)
    assert "(8, 4)" in v_sm120
    assert "openmm.Context(" in v_sm120

    # Mock nvidia-smi -> 12.0 + micromamba conda-forge failure -> verify automatic openmm[cuda13]>=8.4 pip fallback
    env_dir = tmp_path / "openmm_sm120_env"
    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    mm_bin = Path("/tmp/micromamba")
    monkeypatch.setattr(Path, "exists", lambda self: True if self == mm_bin else os.path.exists(self))
    seen_cmds: list[list[str]] = []

    def _fake_step(cmd: list[str], **_kw: Any) -> int:
        c = list(cmd)
        seen_cmds.append(c)
        if "openmm>=8.4" in c:
            raise RuntimeError("solver_unavailable")
        if "python=3.11" in c:
            (env_dir / "bin").mkdir(parents=True, exist_ok=True)
            py_p = env_dir / "bin" / "python"
            py_p.write_text("#!/bin/sh\necho 'OPENMM_CUDA_OK 8.4.0 CUDA'\n", encoding="utf-8")
            py_p.chmod(0o755)
        return 0

    real_run = subprocess.run

    def _fake_subproc(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        if cmd and cmd[0] == "nvidia-smi":
            return subprocess.CompletedProcess(cmd, 0, stdout="12.0\n", stderr="")
        return real_run(cmd, **kw)

    monkeypatch.setattr(cmdw.subprocess, "run", _fake_subproc)
    monkeypatch.setattr(af3w, "run_step_with_heartbeat", _fake_step)
    monkeypatch.setattr(af3w, "_dereference_external_symlinks", lambda *_a, **_kw: 0)

    resolved = cmdw.setup_colab_openmm_cuda_env(
        env_dir=env_dir,
        log_dir=log_dir,
        gdrive_cache_remote=None,
    )
    assert resolved == env_dir / "bin" / "python"
    assert any("openmm>=8.4" in c and "cuda-version>=12.8,<13.1" in c for c in seen_cmds)
    assert any("openmm[cuda13]>=8.4" in c and "nvidia-cuda-nvrtc>=13.0,<13.1" in c for c in seen_cmds)


def test_bare_protein_md_mode_without_af3_json_and_protein_only_analysis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bare-protein MD (`bare_protein=True`) converts bare CIF without af3_json, uses TIP3P profile, and analyzes empty-glycan traj."""
    import run_wave14b_5state_counterscreen as cs5
    import run_wave14d_stage3_trimer_md as s3md

    bare_cif = tmp_path / "bare_complex.cif"
    bare_cif.write_text(
        "\n".join(
            [
                "data_bare",
                "loop_",
                "_atom_site.group_PDB",
                "_atom_site.id",
                "_atom_site.type_symbol",
                "_atom_site.label_atom_id",
                "_atom_site.label_alt_id",
                "_atom_site.label_comp_id",
                "_atom_site.label_asym_id",
                "_atom_site.label_entity_id",
                "_atom_site.label_seq_id",
                "_atom_site.pdbx_PDB_ins_code",
                "_atom_site.Cartn_x",
                "_atom_site.Cartn_y",
                "_atom_site.Cartn_z",
                "_atom_site.occupancy",
                "_atom_site.B_iso_or_equiv",
                "_atom_site.pdbx_formal_charge",
                "_atom_site.auth_seq_id",
                "_atom_site.auth_comp_id",
                "_atom_site.auth_asym_id",
                "_atom_site.auth_atom_id",
                "_atom_site.pdbx_PDB_model_num",
                "ATOM 1 N N . CYS A 1 1 ? 0.0 0.0 0.0 1.0 10.0 ? 1 CYS A N 1",
                "ATOM 2 CA CA . CYS A 1 1 ? 1.4 0.0 0.0 1.0 10.0 ? 1 CYS A CA 1",
                "ATOM 3 C C . CYS A 1 1 ? 2.0 1.4 0.0 1.0 10.0 ? 1 CYS A C 1",
                "ATOM 4 O O . CYS A 1 1 ? 1.4 2.4 0.0 1.0 10.0 ? 1 CYS A O 1",
                "ATOM 5 CB CB . CYS A 1 1 ? 1.9 -0.8 1.2 1.0 10.0 ? 1 CYS A CB 1",
                "ATOM 6 SG SG . CYS A 1 1 ? 3.5 -0.8 1.5 1.0 10.0 ? 1 CYS A SG 1",
                "ATOM 7 N N . CYS A 1 2 ? 3.2 1.4 0.0 1.0 10.0 ? 2 CYS A N 1",
                "ATOM 8 CA CA . CYS A 1 2 ? 4.0 2.7 0.0 1.0 10.0 ? 2 CYS A CA 1",
                "ATOM 9 C C . CYS A 1 2 ? 5.5 2.7 0.0 1.0 10.0 ? 2 CYS A C 1",
                "ATOM 10 O O . CYS A 1 2 ? 6.1 3.7 0.0 1.0 10.0 ? 2 CYS A O 1",
                "ATOM 11 CB CB . CYS A 1 2 ? 3.6 3.5 1.3 1.0 10.0 ? 2 CYS A CB 1",
                "ATOM 12 SG SG . CYS A 1 2 ? 4.2 0.8 1.6 1.0 10.0 ? 2 CYS A SG 1",
                "ATOM 13 N N . ALA A 1 3 ? 6.1 1.5 0.0 1.0 10.0 ? 3 ALA A N 1",
                "ATOM 14 CA CA . ALA A 1 3 ? 7.6 1.5 0.0 1.0 10.0 ? 3 ALA A CA 1",
                "ATOM 15 C C . ALA A 1 3 ? 8.2 2.9 0.0 1.0 10.0 ? 3 ALA A C 1",
                "ATOM 16 O O . ALA A 1 3 ? 7.5 3.9 0.0 1.0 10.0 ? 3 ALA A O 1",
                "ATOM 17 N N . ASN B 2 1 ? 10.0 1.5 0.0 1.0 10.0 ? 1 ASN B N 1",
                "ATOM 18 CA CA . ASN B 2 1 ? 11.4 1.5 0.0 1.0 10.0 ? 1 ASN B CA 1",
                "ATOM 19 C C . ASN B 2 1 ? 12.0 2.9 0.0 1.0 10.0 ? 1 ASN B C 1",
                "ATOM 20 O O . ASN B 2 1 ? 11.4 3.9 0.0 10.0 ? 1 ASN B O 1",
                "ATOM 21 N N . SER B 2 2 ? 13.3 2.9 0.0 1.0 10.0 ? 2 SER B N 1",
                "ATOM 22 CA CA . SER B 2 2 ? 14.0 4.2 0.0 1.0 10.0 ? 2 SER B CA 1",
                "ATOM 23 C C . SER B 2 2 ? 15.5 4.2 0.0 1.0 10.0 ? 2 SER B C 1",
                "ATOM 24 O O . SER B 2 2 ? 16.1 5.2 0.0 1.0 10.0 ? 2 SER B O 1",
                "ATOM 25 N N . ARG B 2 3 ? 16.1 3.0 0.0 1.0 10.0 ? 3 ARG B N 1",
                "ATOM 26 CA CA . ARG B 2 3 ? 17.6 3.0 0.0 1.0 10.0 ? 3 ARG B CA 1",
                "ATOM 27 C C . ARG B 2 3 ? 18.2 4.4 0.0 1.0 10.0 ? 3 ARG B C 1",
                "ATOM 28 O O . ARG B 2 3 ? 17.5 5.4 0.0 1.0 10.0 ? 3 ARG B O 1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    work_dir = tmp_path / "md_work"
    (work_dir / "inputs").mkdir(parents=True)
    shutil.copy2(bare_cif, work_dir / "inputs" / bare_cif.name)
    out_dir = tmp_path / "md_out"

    seen: dict[str, Any] = {}

    def _fake_run_arm(
        *,
        arm_name: str,
        raw_pdb: Path,
        prep_meta: dict[str, Any],
        arm_dir: Path,
        binder_chains: list[str],
        target_chain: str,
        padding_nm: float,
        equil_ps: float,
        duration_ns: float,
        save_interval_ps: float,
        velocity_seed: int,
        platform_req: str,
        checkpoint_every_ns: float,
        resume_checkpoint: bool,
        on_checkpoint: Any,
        early_stop: bool,
        early_stop_check_ns: float,
        bare_protein: bool = False,
        protein_only_dcd: bool = False,
    ) -> dict[str, Any]:
        seen["bare_protein"] = bare_protein
        seen["protein_only_dcd"] = protein_only_dcd
        seen["raw_pdb_text"] = raw_pdb.read_text(encoding="utf-8")
        seen["prep_meta"] = prep_meta
        traj_pdb = arm_dir / f"{arm_name}_traj.pdb"
        frame_txt = "\n".join(
            ln for ln in seen["raw_pdb_text"].splitlines() if ln.startswith(("ATOM  ", "TER"))
        )
        traj_pdb.write_text(
            "\n".join(
                [
                    "MODEL        1",
                    "CRYST1   50.000   50.000   50.000  90.00  90.00  90.00 P 1           1",
                    frame_txt,
                    "ENDMDL",
                    "MODEL        2",
                    "CRYST1   50.000   50.000   50.000  90.00  90.00  90.00 P 1           1",
                    frame_txt,
                    "ENDMDL",
                    "END",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        return {"arm": arm_name, "traj_pdb": str(traj_pdb), "duration_ns": duration_ns, "early_stopped": False}

    monkeypatch.setattr(s3md, "run_openmm_trimer_arm", _fake_run_arm)

    job_cfg = {
        "md_mode": "wave15_complex",
        "shard_id": "bare_099",
        "stage_prefix": "bare_s4s5_099",
        "input_struct_name": bare_cif.name,
        "af3_json_name": None,
        "binder_chains": ["B"],
        "target_chain": "A",
        "duration_ns": 50.0,
        "checkpoint_every_ns": 2.5,
        "platform": "CUDA",
        "bare_protein": True,
        "protein_only_dcd": True,
    }
    rep = cmdw.run_wave15_complex_openmm_md(
        job_cfg=job_cfg,
        work_dir=work_dir,
        out_dir=out_dir,
        gdrive_cache_remote=None,
    )
    assert seen["bare_protein"] is True
    assert seen["protein_only_dcd"] is True
    assert "SSBOND" in seen["raw_pdb_text"]
    assert "NLN" not in seen["raw_pdb_text"]
    assert seen["prep_meta"]["n_disulfide_bonds"] == 1
    assert rep["bare_protein"] is True
    assert rep["protein_only_dcd"] is True
    assert rep["forcefield_profile"] == "amber_ff14sb_tip3p"
    assert rep["analysis"]["target_ca_rmsd_mean_A"] == 0.0
    assert rep["analysis"]["binder_trimer_ca_rmsd_mean_A"] == 0.0
    assert (out_dir / "bare_s4s5_099" / "bare_s4s5_099_wave15_md_summary.json").exists()


