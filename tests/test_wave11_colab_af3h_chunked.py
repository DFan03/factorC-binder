"""CPU-only unit tests for chunked `af3.bin` upload, remote `cat` reassembly, and SHA256 fail-loud."""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "glyco_binders" / "scripts"))

import colab_af3h_worker as af3w  # noqa: E402
import run_wave11_colab_af3h as af3h  # noqa: E402
import run_wave11_optionC_colab as optc  # noqa: E402


def test_split_file_into_chunks_and_remote_cat_reassembly_ok(tmp_path: Path) -> None:
    # Default chunk size must be 16 MiB (<= 18 MiB max, ~21.3 MiB Base64 JSON < 32 MB Google Front End limit)
    assert af3h.DEFAULT_AF3_CHUNK_MB == 16
    assert af3h.MAX_AF3_CHUNK_MB == 18
    assert (af3h.DEFAULT_AF3_CHUNK_BYTES * 4) // 3 < 32 * 1024 * 1024
    assert (af3h.MAX_AF3_CHUNK_BYTES * 4) // 3 < 32 * 1024 * 1024

    payload = b"AF3_WEIGHT_HEADER_" + bytes(range(256)) * 500 + b"_TAIL"
    src = tmp_path / "af3.bin"
    src.write_bytes(payload)
    expected_sha = hashlib.sha256(payload).hexdigest()

    chunks_dir = tmp_path / "chunks"
    chunks_dir.mkdir()
    # Stale leftover chunk must be removed automatically
    (chunks_dir / "af3_chunk_999.part").write_bytes(b"stale")

    chunk_paths, sha = af3h.split_file_into_chunks(src, chunks_dir, chunk_bytes=32000)
    assert sha == expected_sha
    assert len(chunk_paths) == 5
    assert not (chunks_dir / "af3_chunk_999.part").exists()
    assert all(p.stat().st_size <= 32000 for p in chunk_paths)
    assert sum(p.stat().st_size for p in chunk_paths) == len(payload)

    # Reject oversized chunk (> 18 MiB) in both split_file_into_chunks and upload_af3_bin_chunked
    with pytest.raises(ValueError):
        af3h.split_file_into_chunks(src, chunks_dir, chunk_bytes=af3h.MAX_AF3_CHUNK_BYTES + 1)
    with pytest.raises(ValueError):
        af3h.upload_af3_bin_chunked(
            Path("/usr/bin/colab"), Path("/tmp/cfg.json"), "s", src, chunk_bytes=20 * 1024 * 1024
        )

    # Execute generated remote reassembly snippet locally in a real subprocess!
    remote_dest = tmp_path / "remote_models" / "af3.bin"
    py_code = af3h.build_remote_reassemble_and_verify_py(
        remote_chunks_dir=str(chunks_dir),
        chunk_names=[p.name for p in chunk_paths],
        remote_dest=str(remote_dest),
        expected_sha256=expected_sha,
    )
    proc = subprocess.run([sys.executable, "-c", py_code], text=True, capture_output=True)
    assert proc.returncode == 0, proc.stderr
    assert f"AF3_SHA256={expected_sha}" in proc.stdout
    assert "AF3_REASSEMBLE_SHA256_OK" in proc.stdout
    assert remote_dest.read_bytes() == payload
    # Remote chunk files must be deleted after cat reassembly
    assert list(chunks_dir.glob("af3_chunk_*.part")) == []


def test_remote_reassemble_sha256_mismatch_fails_loud_and_deletes_corrupt_dest(tmp_path: Path) -> None:
    payload = b"ABCD" * 5000
    src = tmp_path / "af3.bin"
    src.write_bytes(payload)
    chunks_dir = tmp_path / "chunks"
    chunk_paths, _ = af3h.split_file_into_chunks(src, chunks_dir, chunk_bytes=8000)

    # Corrupt one chunk byte before reassembly
    b1 = bytearray(chunk_paths[1].read_bytes())
    b1[0] ^= 0xFF
    chunk_paths[1].write_bytes(bytes(b1))

    remote_dest = tmp_path / "remote_models" / "af3.bin"
    wrong_expected = hashlib.sha256(payload).hexdigest()
    py_code = af3h.build_remote_reassemble_and_verify_py(
        remote_chunks_dir=str(chunks_dir),
        chunk_names=[p.name for p in chunk_paths],
        remote_dest=str(remote_dest),
        expected_sha256=wrong_expected,
    )
    proc = subprocess.run([sys.executable, "-c", py_code], text=True, capture_output=True)
    assert proc.returncode != 0
    assert "AF3_SHA256_MISMATCH" in (proc.stdout + proc.stderr)
    assert not remote_dest.exists()


def test_upload_af3_bin_chunked_orchestration_cleanup_and_mismatch_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"X" * 10000 + b"Y" * 10000 + b"Z" * 5000
    src = tmp_path / "cache" / "af3_models" / "af3.bin"
    src.parent.mkdir(parents=True)
    src.write_bytes(payload)
    expected_sha = hashlib.sha256(payload).hexdigest()
    local_chunks = tmp_path / "cache" / "af3_models" / "chunks_test"

    calls: list[tuple[list[str], str | None]] = []

    def _fake_retry_ok(
        cmd: list[str],
        *,
        input_text: str | None = None,
        max_retries: int = 3,
        timeout_s: float = 180.0,
        retry_delay_s: float = 5.0,
    ) -> subprocess.CompletedProcess[str]:
        calls.append((cmd, input_text))
        if input_text and "AF3_REASSEMBLE_SHA256_OK" in input_text:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=f"AF3_SHA256={expected_sha}\nAF3_REASSEMBLE_SHA256_OK\n", stderr=""
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="MK_MODELS_OK\n", stderr="")

    monkeypatch.setattr(optc, "run_colab_cmd_with_retry", _fake_retry_ok)

    meta = af3h.upload_af3_bin_chunked(
        Path("/usr/bin/colab"),
        Path("/tmp/cfg.json"),
        "sess_smoke",
        src,
        chunk_bytes=10000,
        chunks_dir=local_chunks,
    )
    assert meta["n_chunks"] == 3
    assert meta["sha256"] == expected_sha
    assert meta["remote_path"] == "/content/af3_models/af3.bin"
    # Local chunk directory MUST be cleaned up in finally
    assert not local_chunks.exists()
    # 1 mkdir + 3 uploads + 1 reassemble exec = 5 calls
    assert len(calls) == 5
    upload_cmds = [c for c, inp in calls if inp is None]
    assert len(upload_cmds) == 3
    assert any("af3_chunk_000.part" in " ".join(c) for c in upload_cmds)
    assert any("af3_chunk_002.part" in " ".join(c) for c in upload_cmds)

    # Failure case: remote SHA256 mismatch MUST raise RuntimeError AND still clean up local chunks!
    def _fake_retry_bad_sha(
        cmd: list[str],
        *,
        input_text: str | None = None,
        max_retries: int = 3,
        timeout_s: float = 180.0,
        retry_delay_s: float = 5.0,
    ) -> subprocess.CompletedProcess[str]:
        if input_text and "AF3_REASSEMBLE_SHA256_OK" in input_text:
            return subprocess.CompletedProcess(
                cmd, 0, stdout="AF3_SHA256=" + ("f" * 64) + "\nAF3_REASSEMBLE_SHA256_OK\n", stderr=""
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="OK\n", stderr="")

    monkeypatch.setattr(optc, "run_colab_cmd_with_retry", _fake_retry_bad_sha)
    with pytest.raises(RuntimeError, match="SHA256 verification failed"):
        af3h.upload_af3_bin_chunked(
            Path("/usr/bin/colab"),
            Path("/tmp/cfg.json"),
            "sess_smoke_bad",
            src,
            chunk_bytes=10000,
            chunks_dir=local_chunks,
        )
    assert not local_chunks.exists()


def test_call_featurise_input_v301_and_post_v301_signature_gating() -> None:
    import datetime
    import sys as _sys

    hall_root = str(REPO_ROOT / "scripts" / "hallucination")
    if hall_root not in _sys.path:
        _sys.path.insert(0, hall_root)
    from af3_hall.predictor import _call_featurise_input

    cutoff = datetime.date(2021, 9, 30)

    # 1) Official alphafold3 v3.0.1 signature (NO ref_max_modified_date, NO resolve_msa_overlaps; uses max_template_date)
    seen_v301: dict[str, object] = {}

    def _featurise_v301(fold_input, ccd, buckets, max_template_date=None, conformer_max_iterations=None, verbose=False):
        seen_v301.update(
            fold_input=fold_input,
            ccd=ccd,
            buckets=buckets,
            max_template_date=max_template_date,
            verbose=verbose,
        )
        return ["v301_batch"]

    out_v301 = _call_featurise_input(
        _featurise_v301,
        fold_input="fi",
        buckets=(512,),
        ccd="ccd",
        verbose=False,
        ref_max_modified_date=cutoff,
        resolve_msa_overlaps=False,
    )
    assert out_v301 == ["v301_batch"]
    assert seen_v301["max_template_date"] == cutoff

    # 2) Post-v3.0.1 (work / main) signature (has ref_max_modified_date AND resolve_msa_overlaps)
    seen_work: dict[str, object] = {}

    def _featurise_work(
        fold_input,
        ccd,
        buckets,
        ref_max_modified_date=None,
        conformer_max_iterations=None,
        resolve_msa_overlaps=True,
        verbose=False,
    ):
        seen_work.update(
            ref_max_modified_date=ref_max_modified_date,
            resolve_msa_overlaps=resolve_msa_overlaps,
            verbose=verbose,
        )
        return ["work_batch"]

    out_work = _call_featurise_input(
        _featurise_work,
        fold_input="fi",
        buckets=(512,),
        ccd="ccd",
        verbose=False,
        ref_max_modified_date=cutoff,
        resolve_msa_overlaps=False,
    )
    assert out_work == ["work_batch"]
    assert seen_work["ref_max_modified_date"] == cutoff
    assert seen_work["resolve_msa_overlaps"] is False

    # 3) Minimal mock omitting BOTH ref_max_modified_date and max_template_date and resolve_msa_overlaps
    def _featurise_minimal(fold_input, ccd, buckets, verbose=False):
        return ["minimal_batch"]

    assert _call_featurise_input(
        _featurise_minimal,
        fold_input="fi",
        buckets=(512,),
        ccd="ccd",
        verbose=False,
        ref_max_modified_date=cutoff,
        resolve_msa_overlaps=False,
    ) == ["minimal_batch"]


def _write_local_mock_rclone(bin_path: Path, store_dir: Path) -> None:
    """Create a real executable mock rclone backed by local `store_dir` supporting lsf/cat/rcat/moveto/mkdir."""
    store_dir.mkdir(parents=True, exist_ok=True)
    script = f"""#!/usr/bin/env python3
import os, pathlib, shutil, sys
store = pathlib.Path({str(store_dir)!r})
args = sys.argv[1:]
saw_chunk_128m = False
while args and args[0].startswith("--"):
    if args[0] == "--config":
        conf = pathlib.Path(args[1])
        if not conf.exists():
            sys.exit(2)
        args = args[2:]
    elif args[0] == "--drive-chunk-size":
        if args[1] == "128M":
            saw_chunk_128m = True
        args = args[2:]
    else:
        args = args[1:]
cmd = args[0]
def _map(spec: str) -> pathlib.Path:
    rel = spec.split(":", 1)[1].lstrip("/") if ":" in spec else spec.lstrip("/")
    return store / rel
if cmd == "mkdir":
    _map(args[1]).mkdir(parents=True, exist_ok=True)
elif cmd == "lsf":
    p = _map(args[1])
    if not p.exists():
        sys.exit(3)
    if p.is_file():
        print(p.name)
    else:
        for child in sorted(p.iterdir()):
            print(child.name + ("/" if child.is_dir() else ""))
elif cmd == "cat":
    p = _map(args[1])
    if not p.is_file():
        sys.exit(3)
    sys.stdout.buffer.write(p.read_bytes())
elif cmd == "rcat":
    if not saw_chunk_128m:
        sys.stderr.write("MISSING --drive-chunk-size 128M on rcat\\n")
        sys.exit(5)
    p = _map(args[1])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(sys.stdin.buffer.read())
elif cmd == "moveto":
    src, dst = _map(args[1]), _map(args[2])
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
else:
    sys.exit(4)
"""
    bin_path.write_text(script, encoding="utf-8")
    bin_path.chmod(0o755)


def test_gdrive_cache_cli_auto_disable_and_strict_privacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_bin = tmp_path / "rclone"
    fake_bin.write_bytes(b"ELF_MOCK_RCLONE_" * 400)
    fake_bin.chmod(0o755)
    fake_conf = tmp_path / "rclone.conf"
    secret_token = "SUPER_SECRET_OAUTH_TOKEN_NEVER_LOG_987654321"
    fake_conf.write_text(f"[gdrive]\ntype = drive\ntoken = {secret_token}\n", encoding="utf-8")

    # 1) Enabled when remote + binary + conf all exist; auto-disabled safely otherwise
    ok = af3h.resolve_gdrive_cache_settings(
        remote="gdrive:af3_colab_cache", no_gdrive_cache=False, local_rclone_bin=fake_bin, local_rclone_conf=fake_conf
    )
    assert ok["enabled"] is True and ok["remote"] == "gdrive:af3_colab_cache"
    assert af3h.resolve_gdrive_cache_settings(
        remote="gdrive:af3_colab_cache", no_gdrive_cache=True, local_rclone_bin=fake_bin, local_rclone_conf=fake_conf
    )["enabled"] is False
    assert af3h.resolve_gdrive_cache_settings(
        remote="gdrive:af3_colab_cache", no_gdrive_cache=False, local_rclone_bin=tmp_path / "no_bin", local_rclone_conf=fake_conf
    )["enabled"] is False
    assert af3h.resolve_gdrive_cache_settings(
        remote="gdrive:af3_colab_cache", no_gdrive_cache=False, local_rclone_bin=fake_bin, local_rclone_conf=tmp_path / "no_conf"
    )["enabled"] is False

    # 2) Bundle tarball NEVER packs rclone.conf (or any rclone file)
    val_dir = tmp_path / "vals"
    val_dir.mkdir()
    (val_dir / "lead.json").write_text('{"name": "lead", "sequences": []}\n', encoding="utf-8")
    bmeta = af3h.build_colab_af3h_bundle(tmp_path / "out", mode="validate", shard_id="priv1", val_json_dir=val_dir)
    assert bmeta["zero_af3_bin_in_bundle"] is True and bmeta["zero_rclone_conf_in_bundle"] is True
    # Attempting to sneak a file named rclone.conf into val_jsons/ MUST be blocked if matched
    bad_val = tmp_path / "bad_vals"
    bad_val.mkdir()
    (bad_val / "rclone_secret.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Refusing to pack"):
        af3h.build_colab_af3h_bundle(tmp_path / "out_bad", mode="validate", shard_id="priv2", val_json_dir=bad_val)

    # 3) Wipe snippet ALWAYS deletes /tmp/.rclone_ephemeral.conf, /content/af3_models, AND /content/af3_env
    wipe_py = af3h.build_remote_wipe_af3_models_py()
    assert "/tmp/.rclone_ephemeral.conf" in wipe_py
    assert "/content/af3_models" in wipe_py
    assert "/content/af3_env" in wipe_py

    # 4) upload_ephemeral_rclone_to_colab chunks rclone binary when > chunk_bytes, uploads conf to /tmp/.rclone_ephemeral.conf chmod 600, and NEVER logs token!
    calls: list[tuple[list[str], str | None]] = []

    def _fake_retry(cmd: list[str], *, input_text: str | None = None, **kw: Any) -> subprocess.CompletedProcess[str]:
        calls.append((cmd, input_text))
        if input_text and "AF3_REASSEMBLE_SHA256_OK" in input_text:
            return subprocess.CompletedProcess(cmd, 0, stdout="AF3_REASSEMBLE_SHA256_OK\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="OK\n", stderr="")

    monkeypatch.setattr(optc, "run_colab_cmd_with_retry", _fake_retry)
    up_meta = af3h.upload_ephemeral_rclone_to_colab(
        Path("/usr/bin/colab"),
        Path("/tmp/cfg.json"),
        "sess_priv",
        local_rclone_bin=fake_bin,
        local_rclone_conf=fake_conf,
        chunk_bytes=2000,  # forces chunked upload of fake_bin (6400 bytes -> 4 chunks)
    )
    assert up_meta["rclone_chunks"] == 4
    assert up_meta["remote_rclone_conf"] == "/tmp/.rclone_ephemeral.conf"
    # Verify conf uploaded directly to /tmp/.rclone_ephemeral.conf and chmod 0o600 executed
    assert any("/tmp/.rclone_ephemeral.conf" in " ".join(c) for c, inp in calls if inp is None)
    chmod_scripts = [inp for _, inp in calls if inp and "0o600" in inp]
    assert len(chmod_scripts) == 1 and "/tmp/.rclone_ephemeral.conf" in chmod_scripts[0]
    captured = capsys.readouterr()
    assert secret_token not in (captured.out + captured.err)
    assert all(secret_token not in (inp or "") for _, inp in calls)


def test_worker_gdrive_fast_cold_start_af3_bin_env_and_jax_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    if shutil.which("zstd") is None:
        pytest.skip("zstd binary not installed locally")

    store_dir = tmp_path / "gdrive_store"
    rclone_bin = tmp_path / "mock_rclone"
    rclone_conf = tmp_path / ".rclone_ephemeral.conf"
    rclone_conf.write_text("[gdrive]\ntype = drive\n", encoding="utf-8")
    _write_local_mock_rclone(rclone_bin, store_dir)
    remote = "gdrive:af3_colab_cache"

    # 1) af3.bin.zst pull + SHA256 verification (and mismatch fail-loud)
    af3_payload = b"AF3_BIN_GDRIVE_TEST_PAYLOAD_" * 500
    expected_sha = hashlib.sha256(af3_payload).hexdigest()
    raw_bin = tmp_path / "raw_af3.bin"
    raw_bin.write_bytes(af3_payload)
    zst_path = store_dir / "af3_colab_cache" / "af3.bin.zst"
    zst_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["zstd", "-q", "-f", str(raw_bin), "-o", str(zst_path)], check=True)

    model_dir = tmp_path / "models_ok"
    pulled = af3w.pull_af3_bin_from_gdrive_cache(
        remote=remote, model_dir=model_dir, expected_sha256=expected_sha, rclone_bin=rclone_bin, rclone_conf=rclone_conf
    )
    assert pulled is True
    assert (model_dir / "af3.bin").read_bytes() == af3_payload

    with pytest.raises(RuntimeError, match="SHA256 mismatch"):
        af3w.pull_af3_bin_from_gdrive_cache(
            remote=remote, model_dir=tmp_path / "models_bad", expected_sha256="0" * 64, rclone_bin=rclone_bin, rclone_conf=rclone_conf
        )
    assert not (tmp_path / "models_bad" / "af3.bin").exists()

    # 2) Self-contained /content/af3_env: dereferences external symlinks, packs/pushes, then cold unpack SKIPS install_uv/build_data!
    arch_root = tmp_path / "fake_root"
    env_dir = arch_root / "content" / "af3_env"
    (env_dir / "bin").mkdir(parents=True)
    ext_file = tmp_path / "external_components.cif"
    ext_file.write_text("data_NAG\n", encoding="utf-8")
    (env_dir / "components_link.cif").symlink_to(ext_file)
    # Minimal mock python executable inside env_dir that prints AF3_CCD_NAG_OK
    py_mock = env_dir / "bin" / "python"
    py_mock.write_text(
        f"#!/bin/sh\necho 'AF3_CCD_NAG_OK 42000'\n",
        encoding="utf-8",
    )
    py_mock.chmod(0o755)
    # Create mock af3_dir with run_alphafold.py
    af3_src_dir = tmp_path / "af3_src"
    af3_src_dir.mkdir()
    (af3_src_dir / "run_alphafold.py").write_text("# mock af3 runner\n", encoding="utf-8")

    # Dereference external symlink -> 0 external symlinks remain!
    assert len(af3w.verify_no_external_symlinks(env_dir)) == 1
    assert af3w._dereference_external_symlinks(env_dir) == 1
    assert af3w.verify_no_external_symlinks(env_dir) == []
    shutil.copy2(af3_src_dir / "run_alphafold.py", env_dir / "run_alphafold.py")

    # Push packed af3_env_py311.tar.zst atomically to Drive cache
    assert af3w.push_af3_env_to_gdrive_cache(
        remote=remote, env_dir=env_dir, rclone_bin=rclone_bin, rclone_conf=rclone_conf, archive_root=arch_root
    ) is True
    assert af3w.rclone_remote_file_exists(remote, af3w.AF3_ENV_CACHE_NAME, rclone_bin=rclone_bin, rclone_conf=rclone_conf) is True

    # Delete local env & unpack into a brand-new root via setup_colab_af3_env -> MUST NOT run install_uv / build_data!
    fresh_root = tmp_path / "fresh_vm_root"
    fresh_root.mkdir()
    fresh_env = fresh_root / "content" / "af3_env"
    fresh_af3_dir = fresh_root / "content" / "alphafold3"

    orig_pull_env = af3w.pull_af3_env_from_gdrive_cache
    monkeypatch.setattr(
        af3w,
        "pull_af3_env_from_gdrive_cache",
        lambda **kw: orig_pull_env(**kw, extract_root=fresh_root),
    )
    monkeypatch.setattr(
        af3w,
        "build_af3_install_commands",
        lambda **kw: (_ for _ in ()).throw(AssertionError("install_uv / build_data MUST be skipped on Drive cache hit!")),
    )
    resolved_py = af3w.setup_colab_af3_env(
        af3_dir=fresh_af3_dir,
        venv_dir=fresh_env,
        log_dir=tmp_path / "logs",
        gdrive_cache_remote=remote,
        rclone_bin=rclone_bin,
        rclone_conf=rclone_conf,
    )
    assert resolved_py == fresh_env / "bin" / "python"
    assert (fresh_af3_dir / "run_alphafold.py").exists()

    # 3) GPU-keyed JAX XLA cache: env wiring + cold push + warm pull + unchanged skip + update re-push
    assert af3w.normalize_jax_cache_gpu_key("NVIDIA_A100_SXM4_40GB_40GB") == "A100"
    assert af3w.normalize_jax_cache_gpu_key("NVIDIA_L4_24GB") == "L4"
    env_gd = af3w.build_af3_gpu_env(40.0, "NVIDIA_A100_40GB", jax_cache_dir="/content/jax_cache")
    assert env_gd["JAX_COMPILATION_CACHE_DIR"] == "/content/jax_cache"

    jax_dir1 = tmp_path / "jax_vm1"
    hit1, snap1 = af3w.pull_jax_cache_from_gdrive(
        remote=remote, gpu_tag="NVIDIA_A100_SXM4_40GB_40GB", jax_cache_dir=jax_dir1, rclone_bin=rclone_bin, rclone_conf=rclone_conf
    )
    assert hit1 is False and snap1 == set()
    (jax_dir1 / "xla_bucket_512.bin").write_bytes(b"COMPILED_XLA_A100_512")
    assert af3w.push_jax_cache_to_gdrive(
        remote=remote, gpu_tag="NVIDIA_A100_SXM4_40GB_40GB", jax_cache_dir=jax_dir1,
        pre_snapshot=snap1, had_remote_cache=hit1, rclone_bin=rclone_bin, rclone_conf=rclone_conf,
    ) is True
    assert af3w.rclone_remote_file_exists(remote, "jax_cache_A100.tar.zst", rclone_bin=rclone_bin, rclone_conf=rclone_conf) is True
    assert af3w.rclone_remote_file_exists(remote, "jax_cache_L4.tar.zst", rclone_bin=rclone_bin, rclone_conf=rclone_conf) is False

    # Second A100 VM pulls warm cache; unchanged cache skips re-upload!
    jax_dir2 = tmp_path / "jax_vm2"
    hit2, snap2 = af3w.pull_jax_cache_from_gdrive(
        remote=remote, gpu_tag="NVIDIA_A100_40GB", jax_cache_dir=jax_dir2, rclone_bin=rclone_bin, rclone_conf=rclone_conf
    )
    assert hit2 is True and (jax_dir2 / "xla_bucket_512.bin").read_bytes() == b"COMPILED_XLA_A100_512"
    assert af3w.push_jax_cache_to_gdrive(
        remote=remote, gpu_tag="NVIDIA_A100_40GB", jax_cache_dir=jax_dir2,
        pre_snapshot=snap2, had_remote_cache=hit2, rclone_bin=rclone_bin, rclone_conf=rclone_conf,
    ) is False


def test_run_colab_af3h_gdrive_fast_path_vs_no_gdrive_cache_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse
    import tarfile

    fake_colab = tmp_path / "colab"
    fake_colab.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_colab.chmod(0o755)
    fake_bin = tmp_path / "rclone"
    fake_bin.write_bytes(b"RCLONE_SMALL")
    fake_bin.chmod(0o755)
    fake_conf = tmp_path / "rclone.conf"
    fake_conf.write_text("[gdrive]\ntype = drive\n", encoding="utf-8")
    fake_af3_bin = tmp_path / "af3.bin"
    fake_af3_bin.write_bytes(b"AF3_LOCAL")
    val_dir = tmp_path / "val_jsons"
    val_dir.mkdir()
    (val_dir / "lead.json").write_text('{"name":"lead","sequences":[]}\n', encoding="utf-8")

    # Prepare valid empty tar.gz when mock download runs
    def _make_args(out_dir: Path, *, no_gdrive: bool) -> argparse.Namespace:
        return argparse.Namespace(
            mode="validate",
            gpu="A100,L4",
            high_mem=False,
            shard_id="gd1",
            job="j1",
            binder_seq=af3h.DEFAULT_SEED_SEQ,
            seed=1,
            min_steps=5,
            plateau_patience=5,
            plateau_min_delta=0.05,
            max_steps=5,
            t_min=0.05,
            early_kill_step=999,
            poll_interval=10.0,
            chunk_mb=16,
            gdrive_cache_remote="gdrive:af3_colab_cache",
            no_gdrive_cache=no_gdrive,
            rclone_bin=fake_bin,
            rclone_conf=fake_conf,
            val_json_dir=val_dir,
            af3_bin_cache=fake_af3_bin,
            work_af3_bin="work:/none",
            colab_bin=fake_colab,
            sushi4_fasta=af3h.DEFAULT_SUSHI4_FASTA,
            sushi4_msa_json=af3h.DEFAULT_SUSHI4_MSA_JSON,
            full_bare_cif=af3h.DEFAULT_FULL_BARE_CIF,
            out_dir=out_dir,
        )

    events: list[str] = []
    launched_bodies: list[str] = []
    finally_calls: list[tuple[list[str], str | None]] = []

    monkeypatch.setattr(optc, "_find_ssh_pubkey", lambda: "ssh-ed25519 AAAA")
    monkeypatch.setattr(optc, "provision_colab_gpu", lambda *a, **kw: (events.append("provision"), "A100")[1])
    monkeypatch.setattr(optc, "poll_detached_colab_job", lambda *a, **kw: events.append("poll"))
    monkeypatch.setattr(af3h, "ensure_local_af3_bin_cached", lambda *a, **kw: (events.append("ensure_local_af3"), fake_af3_bin)[1])
    monkeypatch.setattr(af3h, "upload_af3_bin_chunked", lambda *a, **kw: (events.append("chunked_af3_upload"), {})[1])
    monkeypatch.setattr(af3h, "upload_ephemeral_rclone_to_colab", lambda *a, **kw: (events.append("upload_ephemeral_rclone"), {})[1])
    monkeypatch.setattr(af3w, "rclone_remote_file_exists", lambda *a, **kw: True)

    orig_build_launch = optc.build_detached_launch_py

    def _spy_launch(remote_dir: str, body: str) -> str:
        launched_bodies.append(body)
        return orig_build_launch(remote_dir, body)

    monkeypatch.setattr(optc, "build_detached_launch_py", _spy_launch)

    def _fake_retry(cmd: list[str], *, input_text: str | None = None, **kw: Any) -> subprocess.CompletedProcess[str]:
        if "download" in cmd:
            dst = Path(cmd[-1])
            with tarfile.open(dst, "w:gz"):
                pass
        return subprocess.CompletedProcess(cmd, 0, stdout="OK\n", stderr="")

    def _fake_subproc_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        finally_calls.append((cmd, kw.get("input")))
        return subprocess.CompletedProcess(cmd, 0, stdout="WIPED_AF3_MODELS_OK\n", stderr="")

    monkeypatch.setattr(optc, "run_colab_cmd_with_retry", _fake_retry)
    monkeypatch.setattr(af3h.subprocess, "run", _fake_subproc_run)

    # Case A: Fast Drive cache enabled & af3.bin.zst present -> ZERO 69-chunk upload, rclone uploaded AFTER provision, wiped BEFORE stop!
    af3h.run_colab_af3h(_make_args(tmp_path / "run_fast", no_gdrive=False))
    assert "upload_ephemeral_rclone" in events
    assert events.index("provision") < events.index("upload_ephemeral_rclone")
    assert "chunked_af3_upload" not in events
    assert "ensure_local_af3" not in events
    assert launched_bodies and "--gdrive-cache-remote gdrive:af3_colab_cache" in launched_bodies[-1]
    assert "--venv-dir /content/af3_env" in launched_bodies[-1]
    assert len(finally_calls) == 2
    assert "/tmp/.rclone_ephemeral.conf" in (finally_calls[0][1] or "") and "/content/af3_env" in (finally_calls[0][1] or "")
    assert "stop" in finally_calls[1][0]

    # Case B: --no-gdrive-cache -> falls back cleanly to legacy chunked upload, ZERO rclone upload!
    events.clear()
    launched_bodies.clear()
    af3h.run_colab_af3h(_make_args(tmp_path / "run_legacy", no_gdrive=True))
    assert "upload_ephemeral_rclone" not in events
    assert "chunked_af3_upload" in events
    assert launched_bodies and "--gdrive-cache-remote" not in launched_bodies[-1]


def test_argon1_edge_cases_usr_guard_nested_symlinks_uuid_tmp_and_worker_finally_unlink(
    tmp_path: Path,
) -> None:
    import inspect

    # 1) Blocker 1: uv venv uses --python-preference only-managed AND make_af3_env_self_contained refuses /usr!
    steps = af3w.build_af3_install_commands()
    venv_cmd = next(s["cmd"] for s in steps if s["name"] == "create_py311_venv")
    assert "--python-preference" in venv_cmd and venv_cmd[venv_cmd.index("--python-preference") + 1] == "only-managed"

    bad_env = tmp_path / "bad_usr_env"
    (bad_env / "bin").mkdir(parents=True)
    fake_py = bad_env / "bin" / "python"
    fake_py.write_text("#!/bin/sh\necho /usr\n", encoding="utf-8")
    fake_py.chmod(0o755)
    with pytest.raises(RuntimeError, match="Refusing to copy system prefix /usr"):
        af3w.make_af3_env_self_contained(bad_env, tmp_path / "af3_dir")

    # 2) Blocker 3a: nested external symlink inside a symlinked external directory -> 0 external symlinks after deref!
    ext_leaf = tmp_path / "ext_leaf.txt"
    ext_leaf.write_text("hello\n", encoding="utf-8")
    ext_dir = tmp_path / "ext_dir"
    ext_dir.mkdir()
    (ext_dir / "nested_link.txt").symlink_to(ext_leaf)
    nested_env = tmp_path / "nested_env"
    nested_env.mkdir()
    (nested_env / "linked_dir").symlink_to(ext_dir)
    assert len(af3w.verify_no_external_symlinks(nested_env)) >= 1
    assert af3w._dereference_external_symlinks(nested_env) >= 1
    assert af3w.verify_no_external_symlinks(nested_env) == []
    assert (nested_env / "linked_dir" / "nested_link.txt").read_text(encoding="utf-8") == "hello\n"

    # 3) Blocker 2 & 3b: uuid4 suffix on Drive .tmp. uploads + worker finally unlinks args.rclone_conf
    worker_src = inspect.getsource(af3w)
    assert "uuid.uuid4().hex[:8]" in worker_src
    assert "Path(args.rclone_conf).unlink(missing_ok=True)" in worker_src


def test_t4_cc7x_xla_flags_gating_for_validate_and_af3h(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    # 1) Direct unit checks across T4/V100 (CC 7.x) vs L4 (8.9) / A100 (8.0) / H100 (9.0)
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    req_triton = "--xla_gpu_enable_triton_gemm=false"
    req_cc7x = "--xla_disable_hlo_passes=custom-kernel-fusion-rewriter"

    for vram, tag, cc in (
        (15.0, "Tesla_T4_15GB", "7.5"),
        (15.0, "Tesla_T4_15GB", None),
        (16.0, "Tesla_V100_SXM2_16GB_16GB", "7.0"),
        (16.0, "UNKNOWN_GPU", "7.5"),
    ):
        env = af3w.build_af3_gpu_env(vram, tag, compute_cap=cc)
        toks = env["XLA_FLAGS"].split()
        assert req_triton in toks, f"missing triton flag for {(tag, cc)}: {env}"
        assert req_cc7x in toks, f"missing cc7x flag for {(tag, cc)}: {env}"

    for vram, tag, cc in (
        (22.5, "NVIDIA_L4_22GB", "8.9"),
        (24.0, "NVIDIA_L4_24GB", None),
        (40.0, "NVIDIA_A100_SXM4_40GB_40GB", "8.0"),
        (80.0, "NVIDIA_H100_80GB_HBM3_80GB", "9.0"),
    ):
        env = af3w.build_af3_gpu_env(vram, tag, compute_cap=cc)
        toks = env["XLA_FLAGS"].split()
        assert req_triton in toks, f"missing triton flag for {(tag, cc)}: {env}"
        assert req_cc7x not in toks, f"unexpected cc7x flag for {(tag, cc)}: {env}"

    # 2) Existing XLA_FLAGS preserved cleanly without duplicate tokens; inherited cc7x stripped on >= 8.0
    t4_pres = af3w.build_af3_gpu_env(
        15.0,
        "Tesla_T4_15GB",
        compute_cap="7.5",
        existing_xla_flags="--xla_gpu_dump_to=/tmp/xla --xla_gpu_enable_triton_gemm=false",
    )["XLA_FLAGS"].split()
    assert "--xla_gpu_dump_to=/tmp/xla" in t4_pres
    assert t4_pres.count(req_triton) == 1
    assert t4_pres.count(req_cc7x) == 1

    l4_pres = af3w.build_af3_gpu_env(
        22.5,
        "NVIDIA_L4_22GB",
        compute_cap="8.9",
        existing_xla_flags=f"--xla_gpu_dump_to=/tmp/xla {req_cc7x}",
    )["XLA_FLAGS"].split()
    assert "--xla_gpu_dump_to=/tmp/xla" in l4_pres
    assert req_triton in l4_pres
    assert req_cc7x not in l4_pres

    # 3) detect_gpu_compute_cap queries nvidia-smi compute_cap and main() applies it to BOTH validate and af3h runs
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    (model_dir / "af3.bin").write_bytes(b"MOCK_AF3")
    val_dir = tmp_path / "val_in"
    val_dir.mkdir()
    (val_dir / "lead.json").write_text('{"name":"lead","sequences":[]}\n', encoding="utf-8")
    cfg_json = tmp_path / "af3h_cfg.json"
    cfg_json.write_text(json.dumps({"target_fasta": "x", "binder_seq": "A" * 60}), encoding="utf-8")

    def _run_main_with_gpu(
        *,
        gpu_name: str,
        vram_mib: str,
        compute_cap: str,
        mode: str,
    ) -> tuple[list[str], dict[str, str], Path]:
        recorded_runs: list[tuple[list[str], dict[str, str]]] = []

        def _fake_subproc_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
            cmd_str = " ".join(str(x) for x in cmd)
            if "--query-gpu=name,memory.total" in cmd_str:
                return subprocess.CompletedProcess(cmd, 0, stdout=f"{gpu_name}, {vram_mib}\n", stderr="")
            if "--query-gpu=compute_cap" in cmd_str:
                return subprocess.CompletedProcess(cmd, 0, stdout=f"{compute_cap}\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        monkeypatch.setattr(af3w.subprocess, "run", _fake_subproc_run)
        monkeypatch.setattr(af3w, "setup_colab_af3_env", lambda **kw: Path(sys.executable))
        monkeypatch.setattr(af3w, "run_af3h_cut_scar_preflight", lambda *a, **kw: {"checked": True})
        monkeypatch.setattr(
            af3w,
            "run_step_with_heartbeat",
            lambda cmd, *, env=None, **kw: recorded_runs.append((list(cmd), dict(env or {}))),
        )
        out_dir = tmp_path / f"out_{mode}_{compute_cap}"
        argv = [
            "colab_af3h_worker.py",
            "--mode",
            mode,
            "--model-dir",
            str(model_dir),
            "--out-dir",
            str(out_dir),
            "--rclone-conf",
            str(tmp_path / "noop_rclone.conf"),
        ]
        if mode == "validate":
            argv.extend(["--input-dir", str(val_dir)])
        else:
            argv.extend(["--config-json", str(cfg_json)])
        monkeypatch.setattr(sys, "argv", argv)
        assert af3w.main() == 0
        assert len(recorded_runs) == 1
        return recorded_runs[0][0], recorded_runs[0][1], out_dir

    for mode in ("validate", "af3h"):
        t4_cmd, t4_env, t4_out = _run_main_with_gpu(gpu_name="Tesla T4", vram_mib="15360", compute_cap="7.5", mode=mode)
        assert req_triton in t4_env["XLA_FLAGS"].split()
        assert req_cc7x in t4_env["XLA_FLAGS"].split()
        if mode == "validate":
            assert "--flash_attention_implementation=xla" in t4_cmd
        else:
            patched = json.loads((t4_out / "af3h_patched_config.json").read_text(encoding="utf-8"))
            assert patched.get("flash_attention") == "xla"

        for gname, mib, cc in (
            ("NVIDIA L4", "23034", "8.9"),
            ("NVIDIA A100-SXM4-40GB", "40960", "8.0"),
            ("NVIDIA H100 80GB HBM3", "81559", "9.0"),
        ):
            hi_cmd, hi_env, hi_out = _run_main_with_gpu(gpu_name=gname, vram_mib=mib, compute_cap=cc, mode=mode)
            assert req_triton in hi_env["XLA_FLAGS"].split()
            assert req_cc7x not in hi_env["XLA_FLAGS"].split()
            if mode == "validate":
                assert not any(a.startswith("--flash_attention_implementation=xla") for a in hi_cmd)
            else:
                patched = json.loads((hi_out / "af3h_patched_config.json").read_text(encoding="utf-8"))
                assert patched.get("flash_attention") != "xla"
