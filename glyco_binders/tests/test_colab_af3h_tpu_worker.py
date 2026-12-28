#!/usr/bin/env python3
"""Fast mocked unit tests for `colab_af3h_tpu_worker.py` (0 real Colab calls)."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import colab_af3h_tpu_worker as tpuw  # noqa: E402


def test_tpu_env_forbids_gpu_allocator_and_cuda_vars() -> None:
    """Rule 4: Verify TPU env NEVER sets GPU/CUDA allocator vars and strips inherited GPU vars."""
    dirty = {
        "PATH": "/usr/bin",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        "TF_FORCE_UNIFIED_MEMORY": "true",
        "XLA_PYTHON_CLIENT_MEM_FRACTION": "3.2",
        "CUDA_VISIBLE_DEVICES": "0",
        "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false",
    }
    clean = tpuw.sanitize_process_env_for_tpu(dirty, tpu_tag="TPU v6e", jax_cache_dir="/tmp/cache_tpu")
    assert clean["JAX_PLATFORMS"] == "tpu"
    assert clean["JAX_COMPILATION_CACHE_DIR"] == "/tmp/cache_tpu"
    assert clean["MPLBACKEND"] == "Agg"
    assert clean["PATH"] == "/usr/bin"
    for bad_var in (
        "XLA_PYTHON_CLIENT_PREALLOCATE",
        "TF_FORCE_UNIFIED_MEMORY",
        "XLA_PYTHON_CLIENT_MEM_FRACTION",
        "CUDA_VISIBLE_DEVICES",
        "XLA_FLAGS",
    ):
        assert bad_var not in clean


def test_normalize_tpu_cache_key_and_strip_cuda_reqs() -> None:
    """Rule 1 + V6E1-only: Verify TPU cache key accepts V6E1 only (rejecting V5E1) and strips CUDA/Triton wheels."""
    assert tpuw.normalize_tpu_jax_cache_key("TPU v6e") == "V6E1"
    assert tpuw.normalize_tpu_jax_cache_key("v6e-1") == "V6E1"
    assert tpuw.normalize_tpu_jax_cache_key("V6E1") == "V6E1"
    for bad_tpu in ("v5e-1", "V5E1", "TPU v5e", "V5P", "", "T4"):
        with pytest.raises(ValueError):
            tpuw.normalize_tpu_jax_cache_key(bad_tpu)
    raw_reqs = "\n".join(
        [
            "absl-py==2.3.1",
            "dm-haiku==0.0.16",
            "jax==0.10.2",
            "jaxlib==0.10.2",
            "jax-cuda12-pjrt==0.10.2",
            "jax-cuda12-plugin==0.10.2",
            "nvidia-cublas-cu12==12.6.0",
            "triton==3.1.0",
            "jax-triton==0.2.0",
            "rdkit==2025.9.4",
            "tokamax==0.0.12",
        ]
    )
    cleaned = tpuw.strip_cuda_packages_from_requirements(raw_reqs)
    assert "absl-py==2.3.1" in cleaned
    assert "dm-haiku==0.0.16" in cleaned
    assert "tokamax==0.0.12" in cleaned
    for bad in ("jax-cuda12", "nvidia-", "triton", "jax==0.10.2", "jaxlib==0.10.2"):
        assert bad not in cleaned


def test_patch_run_alphafold_for_tpu_7line_pattern_idempotent(tmp_path: Path) -> None:
    """Rule 2 & 3: Verify exact 7-line `af3_tpu/` patch applies cleanly and idempotently."""
    mock_run_af = tmp_path / "run_alphafold.py"
    mock_run_af.write_text(
        "\n".join(
            [
                "class JaxBackend(enum.StrEnum):",
                "  CPU = enum.auto()",
                "  GPU = enum.auto()",
                "  MPS = enum.auto()  # Apple Metal Performance Shaders (MPS).",
                "",
                "def main(_):",
                "  if _RUN_INFERENCE.value:",
                "    if _JAX_BACKEND.value in {JaxBackend.CPU, JaxBackend.MPS}:",
                "      pass",
                "    elif _JAX_BACKEND.value == JaxBackend.GPU:",
                "      pass",
                "    else:",
                "      raise ValueError(f'Unsupported JAX backend: {_JAX_BACKEND.value}')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert tpuw.patch_run_alphafold_for_tpu(mock_run_af) is True
    patched = mock_run_af.read_text(encoding="utf-8")
    assert "  TPU = enum.auto()  # Google Cloud TPU." in patched
    assert "elif _JAX_BACKEND.value == JaxBackend.TPU:" in patched
    assert "--flash_attention_implementation must be set" in patched
    # Idempotent second call
    assert tpuw.patch_run_alphafold_for_tpu(mock_run_af) is False


def test_buckets_token_cap_and_validate_cmd_rejects_triton(tmp_path: Path) -> None:
    """Rule 3 & 5: Verify tight buckets (256,512,768,1024,1536), 1536 token cap, and xla enforcement."""
    b_def, mtok = tpuw.resolve_tpu_af3_buckets(432)
    assert b_def == (256, 512, 768, 1024, 1536)
    assert mtok == 432

    with pytest.raises(ValueError, match="exceeds TPU XLA attention cap 1536"):
        tpuw.resolve_tpu_af3_buckets(1600)
    with pytest.raises(ValueError, match="exceeds TPU token cap 1536"):
        tpuw.resolve_tpu_af3_buckets(None, requested_buckets="256,512,2048")

    with pytest.raises(ValueError, match="--flash_attention_implementation=xla"):
        tpuw.build_af3_tpu_validate_cmd(
            venv_py="/content/af3_tpu_env/bin/python",
            af3_dir="/content/alphafold3",
            model_dir="/content/af3_models",
            input_dir=tmp_path,
            output_dir=tmp_path / "out",
            flash_attention_implementation="triton",
        )

    cmd = tpuw.build_af3_tpu_validate_cmd(
        venv_py="/content/af3_tpu_env/bin/python",
        af3_dir="/content/alphafold3",
        model_dir="/content/af3_models",
        input_dir=tmp_path,
        output_dir=tmp_path / "out",
    )
    assert "--jax_backend=tpu" in cmd
    assert "--flash_attention_implementation=xla" in cmd
    assert "--buckets=256,512,768,1024,1536" in cmd


def test_install_commands_use_py312_tpu_jax_and_zero_cuda() -> None:
    """Rule 1: Verify install commands pin py3.12, jax==0.10.2, jaxlib==0.10.2, libtpu==0.0.43.2, and never CUDA."""
    cmds = tpuw.build_af3_tpu_install_commands()
    flat = " ".join(" ".join(c["cmd"]) for c in cmds)
    assert "--python 3.12" in flat
    assert "jax==0.10.2" in flat
    assert "jaxlib==0.10.2" in flat
    assert "libtpu==0.0.43.2" in flat
    assert "libtpu_releases.html" in flat
    assert "jax-cuda" not in flat
    assert "jax[cuda12]" not in flat
    assert "jax-triton" not in flat


def test_prepare_tpu_af3h_config_and_summarize_benchmark(tmp_path: Path) -> None:
    """Verify AF3H config rewriting (`xla`, tight buckets, 5-step smoke override) and benchmark summary."""
    raw_cfg = {
        "job": "c2_02_test",
        "target_seq": "A" * 178,
        "binder_seq": "M" * 124,
        "glycoform": "A3G3F",
        "flash_attention": "triton",
        "buckets": [256, 384, 512, 640, 768, 1024],
        "plateau_enabled": True,
        "min_steps": 60,
        "max_steps": 260,
        "early_kill_step": 45,
    }
    patched, est_tok = tpuw.prepare_tpu_af3h_config(
        raw_cfg,
        af3_dir=Path("/content/alphafold3"),
        model_dir=Path("/content/af3_models"),
        jax_cache_dir=Path("/content/jax_cache_tpu"),
        out_dir=tmp_path / "run",
        log_dir=tmp_path / "logs",
        max_steps_override=5,
    )
    assert est_tok == 178 + 124 + 152
    assert patched["flash_attention"] == "xla"
    assert patched["buckets"] == [256, 512, 768, 1024, 1536]
    assert patched["steps"] == 5
    assert patched["max_steps"] == 5
    assert patched["plateau_enabled"] is False
    assert patched["early_kill_step"] is None

    steps_p = tmp_path / "steps.jsonl"
    steps_p.write_text(
        "\n".join(
            [
                json.dumps({"step": 0, "wall_s": 145.2, "J": 0.42}),
                json.dumps({"step": 1, "wall_s": 18.4, "J": 0.51}),
                json.dumps({"step": 2, "wall_s": 17.9, "J": 0.58}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    summary = tpuw.summarize_tpu_benchmark(
        steps_p,
        tpu_info={"device_kind": "TPU v6e", "hbm_gb": 32.0, "memory_stats": {"bytes_limit": 32 * 1024**3}},
        runner_stats=[{"memory_stats": {"peak_bytes_in_use": 8 * 1024**3, "bytes_in_use": 4 * 1024**3}}],
    )
    assert summary["n_steps_recorded"] == 3
    assert summary["first_step_compile_plus_run_s"] == pytest.approx(145.2)
    assert summary["steady_sec_per_step"] == pytest.approx(18.15)
    assert summary["nan_score_count"] == 0
    assert summary["hbm_limit_gb"] == pytest.approx(32.0)
    assert summary["hbm_peak_gb"] == pytest.approx(8.0)


def test_tpu_hot_runner_rejects_triton_and_missing_tpu_device(monkeypatch) -> None:
    """Verify AF3TpuHotRunner rejects non-xla attention and non-TPU devices without calling GPU backend."""
    with pytest.raises(ValueError, match="flash_attention='xla'"):
        tpuw.AF3TpuHotRunner(flash_attention="triton")

    fake_cpu = types.SimpleNamespace(platform="cpu", device_kind="cpu")
    fake_jnp = types.SimpleNamespace()
    fake_jax = types.SimpleNamespace(
        numpy=fake_jnp,
        config=types.SimpleNamespace(update=lambda *_a, **_k: None),
        local_devices=lambda backend=None: [fake_cpu] if backend == "tpu" else [],
    )
    fake_af3_common = types.SimpleNamespace(folding_input=types.SimpleNamespace())
    fake_af3_const = types.SimpleNamespace(chemical_components=types.SimpleNamespace(Ccd=lambda: {}))
    fake_af3_data = types.SimpleNamespace(featurisation=types.SimpleNamespace())
    fake_af3_model = types.SimpleNamespace(
        model=types.SimpleNamespace(),
        params=types.SimpleNamespace(),
        post_processing=types.SimpleNamespace(),
        components=types.SimpleNamespace(utils=types.SimpleNamespace()),
    )
    fake_hk = types.SimpleNamespace()

    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "jax.numpy", fake_jnp)
    monkeypatch.setitem(sys.modules, "haiku", fake_hk)
    monkeypatch.setitem(sys.modules, "alphafold3", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "alphafold3.common", fake_af3_common)
    monkeypatch.setitem(sys.modules, "alphafold3.constants", fake_af3_const)
    monkeypatch.setitem(sys.modules, "alphafold3.data", fake_af3_data)
    monkeypatch.setitem(sys.modules, "alphafold3.model", fake_af3_model)
    monkeypatch.setitem(sys.modules, "alphafold3.model.model", fake_af3_model.model)
    monkeypatch.setitem(sys.modules, "alphafold3.model.params", fake_af3_model.params)
    monkeypatch.setitem(sys.modules, "alphafold3.model.post_processing", fake_af3_model.post_processing)
    monkeypatch.setitem(sys.modules, "alphafold3.model.components", fake_af3_model.components)
    monkeypatch.setitem(sys.modules, "alphafold3.model.components.utils", fake_af3_model.components.utils)

    with pytest.raises(RuntimeError, match="Expected TpuDevice"):
        tpuw.AF3TpuHotRunner(flash_attention="xla")

    # Also verify AF3TpuHotRunner rejects TPU v5e-1 (V5E1) devices!
    fake_v5e = types.SimpleNamespace(
        platform="tpu",
        device_kind="TPU v5e",
        memory_stats=lambda: {"bytes_limit": 16 * 1024**3},
    )
    fake_jax_v5e = types.SimpleNamespace(
        numpy=fake_jnp,
        config=types.SimpleNamespace(update=lambda *_a, **_k: None),
        local_devices=lambda backend=None: [fake_v5e] if backend == "tpu" else [],
    )
    monkeypatch.setitem(sys.modules, "jax", fake_jax_v5e)
    with pytest.raises(RuntimeError, match="V6E1"):
        tpuw.AF3TpuHotRunner(flash_attention="xla")


def test_tpu_hot_runner_predict_json_and_token_cap(tmp_path: Path, monkeypatch) -> None:
    """Verify AF3TpuHotRunner selects TpuDevice, forces XLA attention, records HBM/wall stats, and enforces 1536 cap."""
    seen_backends: list[str | None] = []
    seen_cfgs: list[object] = []

    class TpuDevice:
        platform = "tpu"
        device_kind = "TPU v6e"

        def memory_stats(self) -> dict[str, int]:
            return {"bytes_in_use": 4 * 1024**3, "peak_bytes_in_use": 9 * 1024**3, "bytes_limit": 32 * 1024**3}

    tpu_dev = TpuDevice()

    def fake_local_devices(backend=None):
        seen_backends.append(backend)
        if backend == "gpu":
            raise RuntimeError("Unknown backend 'gpu'")
        return [tpu_dev]

    class FakeModelConfig:
        def __init__(self) -> None:
            self.global_config = types.SimpleNamespace(flash_attention_implementation="triton")
            self.heads = types.SimpleNamespace(diffusion=types.SimpleNamespace(eval=types.SimpleNamespace(num_samples=5)))
            self.num_recycles = 10
            self.return_embeddings = True
            self.return_distogram = True

    class FakeModel:
        Config = FakeModelConfig

        def __init__(self, cfg) -> None:
            seen_cfgs.append(cfg)

        def __call__(self, batch):
            return {"confidence": [0.9]}

        @staticmethod
        def get_inference_result(batch, result, target_name=""):
            return [types.SimpleNamespace(metadata={"ranking_score": 0.77})]

    def fake_write_output(inference_result, output_dir, name=None):
        od = Path(output_dir)
        od.mkdir(parents=True, exist_ok=True)
        (od / f"{name}_model.cif").write_text("data_test\n#\n", encoding="utf-8")
        (od / f"{name}_summary_confidences.json").write_text(json.dumps({"iptm": 0.65, "ptm": 0.81}), encoding="utf-8")
        (od / f"{name}_confidences.json").write_text(json.dumps({"pae": [[1.0, 2.0], [2.0, 1.0]]}), encoding="utf-8")

    fake_jnp = types.SimpleNamespace(bfloat16="bf16", float32="fp32", asarray=lambda x: x)
    fake_jax = types.SimpleNamespace(
        numpy=fake_jnp,
        config=types.SimpleNamespace(update=lambda *_a, **_k: None),
        local_devices=fake_local_devices,
        jit=lambda fn, device=None: fn,
        device_put=lambda x, dev: x,
        tree_util=types.SimpleNamespace(tree_map=lambda fn, x: fn(x)),
        tree=types.SimpleNamespace(map=lambda fn, x: {k: fn(v) for k, v in x.items()}),
        random=types.SimpleNamespace(PRNGKey=lambda s: s),
    )
    fake_hk = types.SimpleNamespace(
        transform=lambda fn: types.SimpleNamespace(apply=lambda params, rng, batch: fn(batch))
    )
    fake_fi = types.SimpleNamespace(
        Input=types.SimpleNamespace(
            from_json=lambda s: types.SimpleNamespace(name="job1", rng_seeds=[11], user_ccd=None)
        )
    )
    fake_feat = types.SimpleNamespace(
        featurise_input=lambda fold_input, buckets, ccd, verbose=False, ref_max_modified_date=None, resolve_msa_overlaps=False: [
            {"tok": 1}
        ]
    )
    import numpy as np

    fake_params = types.SimpleNamespace(
        get_model_haiku_params=lambda model_dir: {"__meta__": {"__identifier__": np.frombuffer(b"id", dtype=np.uint8)}}
    )
    fake_post = types.SimpleNamespace(write_output=fake_write_output)
    fake_utils = types.SimpleNamespace(remove_invalidly_typed_feats=lambda x: x)

    monkeypatch.setitem(sys.modules, "jax", fake_jax)
    monkeypatch.setitem(sys.modules, "jax.numpy", fake_jnp)
    monkeypatch.setitem(sys.modules, "haiku", fake_hk)
    monkeypatch.setitem(sys.modules, "alphafold3", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "alphafold3.common", types.SimpleNamespace(folding_input=fake_fi))
    monkeypatch.setitem(sys.modules, "alphafold3.constants", types.SimpleNamespace(chemical_components=types.SimpleNamespace(Ccd=lambda: {})))
    monkeypatch.setitem(sys.modules, "alphafold3.data", types.SimpleNamespace(featurisation=fake_feat))
    monkeypatch.setitem(sys.modules, "alphafold3.model", types.SimpleNamespace(model=types.SimpleNamespace(Model=FakeModel), params=fake_params, post_processing=fake_post, components=types.SimpleNamespace(utils=fake_utils)))
    monkeypatch.setitem(sys.modules, "alphafold3.model.model", types.SimpleNamespace(Model=FakeModel))
    monkeypatch.setitem(sys.modules, "alphafold3.model.params", fake_params)
    monkeypatch.setitem(sys.modules, "alphafold3.model.post_processing", fake_post)
    monkeypatch.setitem(sys.modules, "alphafold3.model.components", types.SimpleNamespace(utils=fake_utils))
    monkeypatch.setitem(sys.modules, "alphafold3.model.components.utils", fake_utils)

    hall_dir = REPO_ROOT / "scripts" / "hallucination"
    if str(hall_dir) not in sys.path:
        sys.path.insert(0, str(hall_dir))

    runner = tpuw.AF3TpuHotRunner(flash_attention="xla", jax_cache_dir=tmp_path / "jcache")
    assert seen_backends == ["tpu"]
    assert "gpu" not in seen_backends

    payload = {
        "name": "ok_tok",
        "sequences": [{"protein": {"id": "A", "sequence": "A" * 200}}],
    }
    cif_p, sum_d, conf_d = runner.predict_json(payload, tmp_path / "out", "ok_tok")
    assert cif_p.exists()
    assert sum_d["iptm"] == pytest.approx(0.65)
    assert seen_cfgs[0].global_config.flash_attention_implementation == "xla"
    assert len(runner.call_stats) == 1
    assert runner.call_stats[0]["memory_stats"]["bytes_limit"] == 32 * 1024**3

    too_big = {
        "name": "too_big",
        "sequences": [{"protein": {"id": "A", "sequence": "A" * 1600}}],
    }
    with pytest.raises(ValueError, match="> TPU cap 1536"):
        runner.predict_json(too_big, tmp_path / "out", "too_big")


def test_cli_dry_check_smoke(tmp_path: Path) -> None:
    """Verify `--dry-check` runs locally in <1s with zero Colab/TPU calls."""
    cfg_p = tmp_path / "cfg.json"
    cfg_p.write_text(
        json.dumps(
            {
                "job": "smoke_dry",
                "target_seq": "A" * 178,
                "binder_seq": "M" * 124,
                "glycoform": "A3G3F",
                "flash_attention": "triton",
            }
        ),
        encoding="utf-8",
    )
    import subprocess
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "colab_af3h_tpu_worker.py"),
            "--mode", "af3h",
            "--config-json", str(cfg_p),
            "--out-dir", str(tmp_path / "out"),
            "--max-steps-override", "5",
            "--dry-check",
        ],
        text=True, capture_output=True, check=True,
    )
    rep = json.loads(proc.stdout)
    assert rep["status"] == "COLAB_AF3H_TPU_DRY_CHECK_PASS"
    assert rep["tpu_accelerator"] == "V6E1"
    assert rep["v5e1_forbidden"] is True
    assert rep["flash_attention"] == "xla"
    assert rep["jax_backend"] == "tpu"
    assert rep["buckets"] == [256, 512, 768, 1024, 1536]
    assert rep["patched_flash_attention"] == "xla"

    bad_proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "colab_af3h_tpu_worker.py"),
            "--mode", "setup-check",
            "--tpu-accelerator", "V5E1",
            "--out-dir", str(tmp_path / "out_bad"),
            "--dry-check",
        ],
        text=True, capture_output=True, check=False,
    )
    assert bad_proc.returncode != 0
    assert "V6E1 ONLY" in (bad_proc.stderr + bad_proc.stdout)


def test_detect_tpu_environment_rejects_v5e1_and_accepts_v6e1(tmp_path: Path, monkeypatch) -> None:
    """Verify detect_tpu_environment enforces V6E1 (32 GB HBM) and rejects TPU v5e (16 GB)."""
    fake_py = tmp_path / "python"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")

    def make_fake_run(device_kind: str, hbm_gb: int):
        def _fake_run(cmd, **_kw):
            if "-m" in cmd and "pip" in cmd:
                return types.SimpleNamespace(returncode=0, stdout="[]", stderr="")
            payload = {
                "default_backend": "tpu",
                "devices": [f"TpuDevice(id=0, kind={device_kind})"],
                "device_types": ["TpuDevice"],
                "device_kind": device_kind,
                "memory_stats": {"bytes_limit": hbm_gb * 1024**3},
                "packages": {"jax": "0.10.2", "jaxlib": "0.10.2", "libtpu": "0.0.43.2"},
            }
            return types.SimpleNamespace(returncode=0, stdout=json.dumps(payload) + "\n", stderr="")
        return _fake_run

    monkeypatch.setattr(tpuw.subprocess, "run", make_fake_run("TPU v6e", 32))
    info = tpuw.detect_tpu_environment(fake_py)
    assert info["tpu_key"] == "V6E1"
    assert info["hbm_gb"] == 32.0

    monkeypatch.setattr(tpuw.subprocess, "run", make_fake_run("TPU v5e", 16))
    with pytest.raises(RuntimeError, match="non-V6E1|V5E1"):
        tpuw.detect_tpu_environment(fake_py)

    monkeypatch.setattr(tpuw.subprocess, "run", make_fake_run("TPU v6e", 16))
    with pytest.raises(RuntimeError, match="32 GB"):
        tpuw.detect_tpu_environment(fake_py)


def test_nan_metric_guard_and_strip_gpu_env_in_place(monkeypatch) -> None:
    """Verify NaN/Inf AF3 outputs fail loud and strip_gpu_env_in_place removes GPU-only vars."""
    tpuw._assert_no_nan_metrics({"iptm": 0.61, "ptm": 0.78}, {"pae": [[1.0, 2.0], [2.0, 1.0]]}, "ok_job")
    with pytest.raises(ValueError, match="Non-finite AF3 summary metric"):
        tpuw._assert_no_nan_metrics({"iptm": float("nan")}, {"pae": [[1.0]]}, "nan_sum")
    with pytest.raises(ValueError, match="Non-finite PAE matrix"):
        tpuw._assert_no_nan_metrics({"iptm": 0.5}, {"pae": [[1.0, float("nan")]]}, "nan_pae")

    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    monkeypatch.setenv("TF_FORCE_UNIFIED_MEMORY", "true")
    monkeypatch.setenv("XLA_PYTHON_CLIENT_MEM_FRACTION", "3.2")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_enable_triton_gemm=false")
    removed = tpuw.strip_gpu_env_in_place()
    assert set(removed) == set(tpuw.CUDA_FORBIDDEN_ENV_VARS)
    import os
    for k in tpuw.CUDA_FORBIDDEN_ENV_VARS:
        assert k not in os.environ
    assert os.environ["JAX_PLATFORMS"] == "tpu"


def test_validate_v6lite_and_oligo_apo_token_estimation(tmp_path: Path, monkeypatch) -> None:
    """Verify validate_tpu_v6e1 accepts 'TPU v6 lite'/'V6LITE' (keeping 24GB HBM & V5E ban) and oligo/apo tokens."""
    assert tpuw.validate_tpu_v6e1("TPU v6 lite") == "V6E1"
    assert tpuw.validate_tpu_v6e1("V6LITE") == "V6E1"
    assert tpuw.validate_tpu_v6e1("v6-lite") == "V6E1"
    assert tpuw.normalize_tpu_jax_cache_key("TPU v6 lite") == "V6E1"
    for bad in ("V5E1", "TPU v5e", "V5P"):
        with pytest.raises(ValueError, match="forbidden"):
            tpuw.validate_tpu_v6e1(bad)

    fake_py = tmp_path / "python"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")

    def _run_v6lite(cmd, **_kw):
        if "-m" in cmd and "pip" in cmd:
            return types.SimpleNamespace(returncode=0, stdout="[]", stderr="")
        payload = {
            "default_backend": "tpu",
            "devices": ["TpuDevice(id=0, kind=TPU v6 lite)"],
            "device_types": ["TpuDevice"],
            "device_kind": "TPU v6 lite",
            "memory_stats": {"bytes_limit": 32 * 1024**3},
            "packages": {"jax": "0.10.2", "jaxlib": "0.10.2", "libtpu": "0.0.43.2"},
        }
        return types.SimpleNamespace(returncode=0, stdout=json.dumps(payload) + "\n", stderr="")

    monkeypatch.setattr(tpuw.subprocess, "run", _run_v6lite)
    info = tpuw.detect_tpu_environment(fake_py)
    assert info["tpu_key"] == "V6E1"
    assert info["device_kind"] == "TPU v6 lite"
    assert info["hbm_gb"] == pytest.approx(32.0)

    # 3x trimer oligo config + targetless apo config
    trimer_cfg = {
        "job": "apo_trimer",
        "oligo": "AAA+",
        "binder_length": 120,
    }
    assert tpuw.cfg_has_target(trimer_cfg) is False
    assert tpuw.estimate_af3h_cfg_max_tokens(trimer_cfg) == 360

    patched_apo, est_apo = tpuw.prepare_tpu_af3h_config(
        trimer_cfg,
        af3_dir=Path("/content/alphafold3"),
        model_dir=Path("/content/af3_models"),
        jax_cache_dir=Path("/content/jax_cache_tpu"),
        out_dir=tmp_path / "apo_run",
        log_dir=tmp_path / "apo_logs",
        full_bare_cif=Path("/nonexistent/full_bare_model.cif"),
    )
    assert est_apo == 360
    assert "full_bare_steric_cif" not in patched_apo
    assert patched_apo["flash_attention"] == "xla"

    # Multi-state / hetero-oligo config
    hetero_cfg = {
        "oligo": "AB+,AA-",
        "binder_length": [70, 90],
    }
    assert tpuw.estimate_af3h_cfg_max_tokens(hetero_cfg) == 160

    # Target-bearing config still detects target & attaches full_bare_steric_cif
    tgt_cfg = {
        "target_seq": "A" * 178,
        "binder_length": 124,
        "glycoform": "A3G3F",
    }
    assert tpuw.cfg_has_target(tgt_cfg) is True
    assert tpuw.estimate_af3h_cfg_max_tokens(tgt_cfg) == 178 + 124 + 152


