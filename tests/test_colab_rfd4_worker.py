from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import colab_pool_manager as cpm  # noqa: E402
import colab_rfd4_worker as rfd4w  # noqa: E402


def test_resolve_rfd4_gdrive_remote_and_env_names() -> None:
    assert rfd4w.resolve_rfd4_gdrive_remote("gdrive:af3_colab_cache") == "gdrive:af3_colab_cache/rfd4_cache"
    assert rfd4w.resolve_rfd4_gdrive_remote("gdrive:af3_colab_cache/rfd4_cache/") == "gdrive:af3_colab_cache/rfd4_cache"
    assert rfd4w.resolve_rfd4_gdrive_remote("") is None
    assert rfd4w.resolve_rfd4_gdrive_remote(None) is None

    assert not rfd4w.is_blackwell_sm120((8, 9))
    assert rfd4w.is_blackwell_sm120((12, 0))
    assert rfd4w.resolve_rfd4_env_cache_name((8, 9)) == "rfd4_env_py312.tar.zst"
    assert rfd4w.resolve_rfd4_env_cache_name((12, 0)) == "rfd4_env_py312_sm120.tar.zst"


def test_select_rfd4_batch_size_and_install_commands() -> None:
    assert rfd4w.select_rfd4_batch_size(96.0, max_tokens=400) == 12
    assert rfd4w.select_rfd4_batch_size(40.0, max_tokens=512) == 8
    assert rfd4w.select_rfd4_batch_size(40.0, max_tokens=800) == 4
    assert rfd4w.select_rfd4_batch_size(24.0, max_tokens=512) == 4
    assert rfd4w.select_rfd4_batch_size(24.0, max_tokens=800) == 2
    assert rfd4w.select_rfd4_batch_size(24.0, requested_batch_size=3) == 3

    steps_cu12 = rfd4w.build_rfd4_install_commands(blackwell_sm120=False)
    assert any("cu126" in step["cmd"] and str(step["cmd"][-1]).endswith("[all-cuda12]") for step in steps_cu12)

    steps_sm120 = rfd4w.build_rfd4_install_commands(blackwell_sm120=True)
    assert any("cu128" in step["cmd"] and str(step["cmd"][-1]).endswith("[all-cuda13]") for step in steps_sm120)


def test_verify_rfd4_model_dir_and_generate_cmd(tmp_path: Path) -> None:
    mdir = tmp_path / "model"
    mdir.mkdir()
    (mdir / "config.json").write_text('{"model_type":"rfd4_proteina","format_version":1}\n', encoding="utf-8")
    payload = b"dummy-safetensors-bytes"
    (mdir / "model.safetensors").write_bytes(payload)
    expected_sha = hashlib.sha256(payload).hexdigest()

    meta = rfd4w.verify_rfd4_model_dir(mdir, expected_model_sha256=expected_sha)
    assert meta["model_sha256"] == expected_sha
    assert meta["model_bytes"] == len(payload)

    with pytest.raises(RuntimeError, match="SHA256 mismatch"):
        rfd4w.verify_rfd4_model_dir(mdir, expected_model_sha256="0" * 64)

    env_dir = tmp_path / "env"
    (env_dir / "bin").mkdir(parents=True)
    gen_bin = env_dir / "bin" / "rfd4-generate"
    gen_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    cmd = rfd4w.build_rfd4_generate_cmd(
        env_dir=env_dir,
        model_dir=mdir,
        out_dir=tmp_path / "out",
        overrides=["inference_experiment=demo", "num_replicates=4"],
        batch_size=4,
        seed=42,
    )
    assert cmd[0] == str(gen_bin)
    assert f"hf_ckpt_path={mdir}" in cmd
    assert "hf_ckpt_revision=null" in cmd
    assert "batch_size=4" in cmd
    assert "seed=42" in cmd

    with pytest.raises(RuntimeError, match="RFD3"):
        rfd4w.build_rfd4_generate_cmd(
            env_dir=env_dir,
            model_dir=mdir,
            out_dir=tmp_path / "out",
            overrides=["inference_experiment=rfd3_illegal"],
        )


def test_setup_colab_rfd4_cache_warm_skip_and_cold_drive_pull(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "rfd4_cache"
    env_dir = tmp_path / "rfd4_env"
    marker = tmp_path / ".warm_rfd4_ready"
    rclone_bin = tmp_path / "rclone"
    rclone_conf = tmp_path / "rclone.conf"
    rclone_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    rclone_conf.write_text("[gdrive]\ntype=drive\n", encoding="utf-8")

    # 1) Warm fast-path: skips Drive pulls completely!
    (cache_dir / "model").mkdir(parents=True)
    (cache_dir / "repo").mkdir(parents=True)
    (env_dir / "bin").mkdir(parents=True)
    (cache_dir / "model" / "model.safetensors").write_bytes(b"weights")
    (cache_dir / "model" / "config.json").write_text("{}", encoding="utf-8")
    (cache_dir / "repo" / "pyproject.toml").write_text("[project]\nname='rfd4-proteina'\n", encoding="utf-8")
    (env_dir / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    marker.write_text('{"warmed_utc":"2026-12-01T00:00:00Z"}\n', encoding="utf-8")

    monkeypatch.setattr(rfd4w.af3w, "detect_gpu_compute_cap", lambda: "8.9")
    monkeypatch.setattr(
        rfd4w.subprocess,
        "run",
        lambda cmd, **kw: SimpleNamespace(returncode=0, stdout="RFD4_ENV_OK 2.14.1+cu126 12.6 rfproteina.py\n", stderr=""),
    )
    monkeypatch.setattr(
        rfd4w,
        "pull_rfd4_archive_from_gdrive_cache",
        lambda **kw: (_ for _ in ()).throw(AssertionError("warm VM must not pull from Drive")),
    )
    warm_res = rfd4w.setup_colab_rfd4_cache_and_env(
        cache_dir=cache_dir,
        env_dir=env_dir,
        marker_path=marker,
        log_dir=tmp_path / "logs",
        gdrive_cache_remote="gdrive:af3_colab_cache",
        rclone_bin=rclone_bin,
        rclone_conf=rclone_conf,
    )
    assert warm_res["warm_cache_hit"] is True

    # 2) Cold path: pulls model + repo + mpnn + cached env from Drive
    cold_cache = tmp_path / "cold_cache"
    cold_env = tmp_path / "cold_env"
    cold_marker = tmp_path / ".warm_cold_ready"
    pulled_archives: list[str] = []
    wt_bytes = b"cold-model-weights"
    wt_sha = hashlib.sha256(wt_bytes).hexdigest()

    def _fake_pull_archive(
        *,
        remote: str,
        archive_name: str,
        dest_root: Path,
        expected_check_relpath: str,
        rclone_bin: Path,
        rclone_conf: Path,
    ) -> bool:
        pulled_archives.append(archive_name)
        if archive_name == rfd4w.RFD4_MODEL_CACHE_NAME:
            (dest_root / "model").mkdir(parents=True, exist_ok=True)
            (dest_root / "model" / "model.safetensors").write_bytes(wt_bytes)
            (dest_root / "model" / "config.json").write_text("{}", encoding="utf-8")
        elif archive_name == rfd4w.RFD4_REPO_CACHE_NAME:
            (dest_root / "repo" / "src").mkdir(parents=True, exist_ok=True)
            (dest_root / "repo" / "pyproject.toml").write_text("[project]\nname='rfd4-proteina'\n", encoding="utf-8")
        elif archive_name == rfd4w.MPNN_BUNDLE_CACHE_NAME:
            (dest_root / "mpnn" / "LigandMPNN").mkdir(parents=True, exist_ok=True)
            (dest_root / "mpnn" / "LigandMPNN" / "run.py").write_text("", encoding="utf-8")
        return True

    def _fake_pull_env(
        *,
        remote: str,
        env_dir: Path,
        repo_dir: Path,
        rclone_bin: Path,
        rclone_conf: Path,
        compute_cap: tuple[int, int] | None = None,
    ) -> Path:
        pulled_archives.append("rfd4_env_py312.tar.zst")
        (env_dir / "bin").mkdir(parents=True, exist_ok=True)
        py_p = env_dir / "bin" / "python"
        py_p.write_text("#!/bin/sh\n", encoding="utf-8")
        return py_p

    monkeypatch.setattr(rfd4w, "pull_rfd4_archive_from_gdrive_cache", _fake_pull_archive)
    monkeypatch.setattr(rfd4w, "pull_rfd4_env_from_gdrive_cache", _fake_pull_env)
    monkeypatch.setattr(rfd4w.af3w, "detect_gpu_vram_and_tag", lambda: (24.0, "NVIDIA_L4_24GB"))

    cold_res = rfd4w.setup_colab_rfd4_cache_and_env(
        cache_dir=cold_cache,
        env_dir=cold_env,
        marker_path=cold_marker,
        log_dir=tmp_path / "cold_logs",
        gdrive_cache_remote="gdrive:af3_colab_cache",
        rclone_bin=rclone_bin,
        rclone_conf=rclone_conf,
        expected_model_sha256=wt_sha,
    )
    assert cold_res["warm_cache_hit"] is False
    assert pulled_archives == [
        "rfd4_model.tar.zst",
        "rfd4_repo.tar.zst",
        "mpnn_bundle.tar.zst",
        "rfd4_env_py312.tar.zst",
    ]
    assert cold_marker.exists()


def test_run_rfd4_recipe_oom_backoff_and_bundle_hygiene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []

    def _fake_run(cmd: list[str], **kw) -> SimpleNamespace:
        calls.append(list(cmd))
        if "batch_size=4" in cmd:
            return SimpleNamespace(returncode=1, stdout="", stderr="torch.OutOfMemoryError: CUDA out of memory")
        out_dir = Path([c.split("=", 1)[1] for c in cmd if c.startswith("out_dir=")][0])
        sample = out_dir / "inference_samples" / "ex0" / "ex0_generated.cif"
        sample.parent.mkdir(parents=True, exist_ok=True)
        sample.write_text("data_ex0\n", encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="OK\n", stderr="")

    monkeypatch.setattr(rfd4w.subprocess, "run", _fake_run)
    out_dir = tmp_path / "rfd4_out"
    res = rfd4w.run_rfd4_recipe_with_oom_backoff(
        recipe_id="rec1",
        cmd=["/content/rfd4_env/bin/rfd4-generate", f"out_dir={out_dir}", "batch_size=4"],
        cwd=tmp_path,
        env={},
        out_dir=out_dir,
        initial_batch_size=4,
        log_dir=tmp_path / "logs",
    )
    assert res["batch_size_used"] == 2
    assert res["n_cifs"] == 1
    assert (out_dir / ".done_rec1").exists()
    assert len(calls) == 2

    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    (in_dir / "target.cif").write_text("data_t\n", encoding="utf-8")
    bmeta = rfd4w.build_colab_rfd4_bundle(
        tmp_path / "bundle_stage",
        shard_id="s1",
        job_cfg={"overrides": ["num_replicates=4"]},
        input_dir=in_dir,
    )
    with tarfile.open(bmeta["bundle_path"], "r:gz") as tf:
        names = set(tf.getnames())
    assert "colab_rfd4_worker.py" in names
    assert "inputs/rfd4_job_config.json" in names
    assert "inputs/target.cif" in names

    bad_dir = tmp_path / "bad_inputs"
    bad_dir.mkdir()
    (bad_dir / "model.safetensors").write_bytes(b"too-big")
    with pytest.raises(ValueError, match="Refusing to pack"):
        rfd4w.build_colab_rfd4_bundle(
            tmp_path / "bad_stage",
            shard_id="bad",
            job_cfg={},
            input_dir=bad_dir,
        )


def test_colab_pool_manager_rfd4_routing_bundle_and_dispatch(tmp_path: Path) -> None:
    assert cpm.normalize_job_type("rfd4") == "rfd4"
    assert cpm.normalize_job_type("rfd4_proteina") == "rfd4"

    in_dir = tmp_path / "rfd4_in"
    in_dir.mkdir()
    (in_dir / "scaffold.cif").write_text("data_scaf\n", encoding="utf-8")

    spec = cpm.build_job_spec(
        job_id="rfd4_smoke_1",
        job_type="rfd4",
        output_dir=tmp_path / "rfd4_out",
        input_dir=in_dir,
        rfd4_params={"overrides": ["num_replicates=4"], "batch_size": 4},
    )
    assert spec["job_type"] == "rfd4"
    assert spec["gpu_waterfall"] == ["L4", "A100"]
    assert cpm.is_job_compatible_with_gpu(spec, "L4") is True
    assert cpm.is_job_compatible_with_gpu(spec, "A100") is True
    assert cpm.is_job_compatible_with_gpu(spec, "T4") is False
    assert cpm.is_job_compatible_with_gpu(spec, "H100") is False

    spec_g4 = cpm.build_job_spec(
        job_id="rfd4_g4",
        job_type="rfd4",
        output_dir=tmp_path / "rfd4_g4_out",
        gpu_waterfall="G4,A100,L4",
        rfd4_params={"overrides": ["num_replicates=8"]},
    )
    assert spec_g4["gpu_waterfall"] == ["G4", "A100", "L4"]
    assert cpm.is_job_compatible_with_gpu(spec_g4, "G4") is True

    bundle = cpm.prepare_job_bundle(spec, tmp_path / "stage")
    assert bundle.exists()
    body = cpm.build_remote_job_body(spec, gdrive_cache_remote="gdrive:af3_colab_cache")
    assert "colab_rfd4_worker.py --remote-worker" in body
    assert "--rfd4-cache-dir /content/rfd4_cache" in body

    warm_body = cpm.build_remote_rfd4_warmup_body(gdrive_cache_remote="gdrive:af3_colab_cache")
    import base64
    b64_part = warm_body.split("b64decode('", 1)[1].split("'", 1)[0]
    decoded_warm = base64.b64decode(b64_part).decode("utf-8")
    assert "setup_colab_rfd4_cache_and_env" in decoded_warm

    tools_tar = cpm.build_pool_tools_bundle(tmp_path / "tools_stage")
    with tarfile.open(tools_tar, "r:gz") as tf:
        assert "colab_rfd4_worker.py" in tf.getnames()

    # Pool manager tick dispatches rfd4 job onto already-warm L4 slot without calling real colab CLI
    qdir = tmp_path / "pool_queue"
    cpm.enqueue_job(qdir, spec)
    rclone_bin = tmp_path / "rclone"
    rclone_conf = tmp_path / "rclone.conf"
    rclone_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    rclone_conf.write_text("[gdrive]\ntype=drive\n", encoding="utf-8")

    exec_inputs: list[str] = []

    def _fake_runner(cmd: list[str], **kw) -> SimpleNamespace:
        joined = " ".join(str(x) for x in cmd)
        if " sessions" in joined:
            return SimpleNamespace(
                returncode=0,
                stdout="[w15-slot1] gpu-l4-1 | Hardware: L4 | Shape: Standard | Variant: GPU\n",
                stderr="",
            )
        if " usage" in joined:
            return SimpleNamespace(returncode=0, stdout="Available balance: 250.0 CU\nUsage rate: 2.4 CU/hr\n", stderr="")
        if " exec " in joined:
            inp = str(kw.get("input") or "")
            exec_inputs.append(inp)
            if "__PROBE_JSON__" in inp:
                return SimpleNamespace(
                    returncode=0,
                    stdout='__PROBE_JSON__={"gpu_name":"NVIDIA L4","vram_gb":24.0,"warm_af3":false,"warm_md":false,"warm_rfd4":true}\n',
                    stderr="",
                )
            return SimpleNamespace(returncode=0, stdout="OK\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="OK\n", stderr="")

    mgr = cpm.ColabPoolManager(
        queue_dir=qdir,
        status_json=tmp_path / "status.json",
        events_jsonl=tmp_path / "events.jsonl",
        cu_ledger_json=tmp_path / "cu.json",
        colab_bin=tmp_path / "colab",
        colab_config=tmp_path / "colab.json",
        max_vms=1,
        gdrive_cache_remote="gdrive:af3_colab_cache",
        rclone_bin=rclone_bin,
        rclone_conf=rclone_conf,
        runner=_fake_runner,
        clock_fn=lambda: 1000.0,
        sleep_fn=lambda _s: None,
    )
    status = mgr.step_once(1000.0)
    assert status["queue_counts"]["running"] == 1
    assert status["active_slots"][0]["current_job_type"] == "rfd4"
    assert status["active_slots"][0]["warm_rfd4"] is True
    assert any("rfd4_smoke_1" in inp for inp in exec_inputs)


def test_rfd4_worker_forces_mplbackend_agg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MPLBACKEND", "module://matplotlib_inline.backend_inline")

    verify_py = rfd4w.build_rfd4_env_verify_py(require_cuda=True, require_sm120=False)
    assert "os.environ['MPLBACKEND'] = 'Agg'" in verify_py

    cache_dir = tmp_path / "rfd4_cache"
    env_dir = tmp_path / "rfd4_env"
    marker = tmp_path / ".warm_rfd4_ready"
    (cache_dir / "model").mkdir(parents=True)
    (cache_dir / "repo").mkdir(parents=True)
    (env_dir / "bin").mkdir(parents=True)
    (cache_dir / "model" / "model.safetensors").write_bytes(b"weights")
    (cache_dir / "model" / "config.json").write_text("{}", encoding="utf-8")
    (cache_dir / "repo" / "pyproject.toml").write_text("[project]\nname='rfd4-proteina'\n", encoding="utf-8")
    (env_dir / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    (env_dir / "bin" / "rfd4-generate").write_text("#!/bin/sh\n", encoding="utf-8")
    marker.write_text('{"warmed_utc":"2026-12-01T00:00:00Z"}\n', encoding="utf-8")

    observed_envs: list[dict[str, str]] = []

    def _fake_run(cmd: list[str], **kw) -> SimpleNamespace:
        observed_envs.append(dict(kw.get("env") or {}))
        cmd_s = " ".join(str(x) for x in cmd)
        if "RFD4_ENV_OK" in cmd_s:
            return SimpleNamespace(returncode=0, stdout="RFD4_ENV_OK 2.14.1+cu126 12.6 rfproteina.py\n", stderr="")
        out_dir = Path([c.split("=", 1)[1] for c in cmd if str(c).startswith("out_dir=")][0])
        sample = out_dir / "inference_samples" / "ex0" / "ex0_generated.cif"
        sample.parent.mkdir(parents=True, exist_ok=True)
        sample.write_text("data_ex0\n", encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="OK\n", stderr="")

    monkeypatch.setattr(rfd4w.af3w, "detect_gpu_compute_cap", lambda: "8.9")
    monkeypatch.setattr(rfd4w.af3w, "detect_gpu_vram_and_tag", lambda: (24.0, "NVIDIA_L4_24GB"))
    monkeypatch.setattr(rfd4w.subprocess, "run", _fake_run)

    warm_res = rfd4w.setup_colab_rfd4_cache_and_env(
        cache_dir=cache_dir,
        env_dir=env_dir,
        marker_path=marker,
        log_dir=tmp_path / "warm_logs",
        gdrive_cache_remote=None,
    )
    assert warm_res["warm_cache_hit"] is True
    assert rfd4w.os.environ["MPLBACKEND"] == "Agg"
    assert len(observed_envs) == 1
    assert observed_envs[0].get("MPLBACKEND") == "Agg"

    # Reset leaked Colab backend and verify execute_rfd4_job also forces MPLBACKEND=Agg
    monkeypatch.setenv("MPLBACKEND", "module://matplotlib_inline.backend_inline")
    monkeypatch.setattr(rfd4w, "setup_colab_rfd4_cache_and_env", lambda **kw: {"warm_cache_hit": True})

    res = rfd4w.execute_rfd4_job(
        job_cfg={"job_id": "mpl_test", "overrides": ["num_replicates=1"]},
        work_dir=tmp_path / "work",
        out_dir=tmp_path / "out",
        cache_dir=cache_dir,
        env_dir=env_dir,
        gdrive_cache_remote=None,
    )
    assert res["status"] == "done"
    assert rfd4w.os.environ["MPLBACKEND"] == "Agg"
    assert len(observed_envs) == 2
    assert observed_envs[1].get("MPLBACKEND") == "Agg"
