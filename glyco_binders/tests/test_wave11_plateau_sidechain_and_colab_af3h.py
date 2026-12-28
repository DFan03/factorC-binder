#!/usr/bin/env python3
"""Unit tests for Build 1 (LigandMPNN side-chain context), Build 2 (W11-27 plateau stopping), and Build 3 (Colab AF3/AF3H)."""
from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(SCRIPTS_DIR), str(HALL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_af3h_worker as af3w  # noqa: E402
import colab_optionC_m2_worker as optc_w  # noqa: E402
import run_wave11_colab_af3h as colab_af3h  # noqa: E402
from af3_hall import config as hall_cfg  # noqa: E402
from af3_hall import mcmc  # noqa: E402
from af3_hall.predictor import AF3Prediction  # noqa: E402
from af3_hall.structure import ChainAtoms, ComplexCoords  # noqa: E402


# ---------------------------------------------------------------------------
# Build 1: LigandMPNN side-chain context flag
# ---------------------------------------------------------------------------
def test_ligandmpnn_side_chain_context_enabled_for_composite_and_ca2() -> None:
    """Verify --ligand_mpnn_use_side_chain_context 1 is present on both composite and ca2, and absent on di."""
    cmd_di = optc_w.build_mpnn_cmd("di", mpnn_py="py", pdb_path="x.pdb", out_folder="out", binder_len=80, seed=1)
    cmd_comp = optc_w.build_mpnn_cmd("composite", mpnn_py="py", pdb_path="x.pdb", out_folder="out", binder_len=115, seed=1)
    cmd_ca2 = optc_w.build_mpnn_cmd(
        "ca2", mpnn_py="py", pdb_path="x.pdb", out_folder="out", binder_len=110, seed=1,
        fixed_positions_1based=[40, 42, 53, 65, 66],
    )
    assert "--ligand_mpnn_use_side_chain_context" not in cmd_di
    for cmd in (cmd_comp, cmd_ca2):
        assert "--ligand_mpnn_use_side_chain_context" in cmd
        idx = cmd.index("--ligand_mpnn_use_side_chain_context")
        assert cmd[idx + 1] == "1"


# ---------------------------------------------------------------------------
# Build 2: W11-27 Plateau-Driven Hallucination Stopping
# ---------------------------------------------------------------------------
def _make_dummy_prediction(tmp_dir: Path, tag: str, score_iptm: float, score_gly: float = 0.20) -> AF3Prediction:
    cif = tmp_dir / f"{tag}.cif"
    cif.parent.mkdir(parents=True, exist_ok=True)
    if not cif.exists():
        cif.write_text("data_dummy\n#\n", encoding="utf-8")
    n_t, n_b = 10, 20
    xyz_a = np.array([[float(i) * 3.8, 0.0, 0.0] for i in range(n_t)], dtype=np.float64)
    xyz_b = np.array([[float(i) * 3.8, 5.0, 0.0] for i in range(n_b)], dtype=np.float64)
    ch_a = ChainAtoms("A", ["ALA"] * n_t, list(range(1, n_t + 1)), ["CA"] * n_t, ["C"] * n_t, xyz_a, np.arange(n_t, dtype=np.int64))
    ch_b = ChainAtoms("B", ["ALA"] * n_b, list(range(1, n_b + 1)), ["CA"] * n_b, ["C"] * n_b, xyz_b, np.arange(n_b, dtype=np.int64))
    cx = ComplexCoords(target=ch_a, binder=ch_b, all_chains={"A": ch_a, "B": ch_b}, glycan_chains={})
    n_tot = n_t + n_b
    pae = np.full((n_tot, n_tot), max(0.5, 25.0 * (1.0 - min(score_iptm, 0.99))), dtype=np.float64)
    return AF3Prediction(
        state_name="monomer",
        cif_path=cif,
        summary={"iptm": float(score_iptm), "glycan_iptm": float(score_gly), "ptm": float(score_iptm)},
        confidences={},
        complex_coords=cx,
        pae=pae,
        token_chain_ids=["A"] * n_t + ["B"] * n_b,
        token_coords=np.vstack([xyz_a, xyz_b]),
        iptm_binder=float(score_iptm),
        wall_s=0.01,
    )


class _ScriptedPredictor:
    """Fast deterministic mock predictor driven by a (step, tag) -> (J, glycan_iptm) callback."""

    def __init__(self, tmp_dir: Path, score_fn) -> None:
        self.tmp_dir = tmp_dir
        self.score_fn = score_fn
        self.calls: list[tuple[str, int]] = []

    def _step_from_tag(self, tag: str) -> int:
        if tag == "step0":
            return 0
        if tag.startswith("s"):
            head = tag[1:].split("_", 1)[0]
            if head.isdigit():
                return int(head)
        return 0

    def predict_state(self, state_spec: Mapping[str, Any], protomer_seqs: Mapping[str, str], *, seed: int, work_dir: Path, tag: str) -> AF3Prediction:
        st = self._step_from_tag(tag)
        self.calls.append((tag, st))
        j_val, g_val = self.score_fn(st, tag)
        return _make_dummy_prediction(self.tmp_dir, f"{tag}_{state_spec['name']}", j_val, g_val)

    def predict_all(self, protomer_seqs: Mapping[str, str], *, seed: int, work_dir: Path, tag: str) -> dict[str, AF3Prediction]:
        st = self._step_from_tag(tag)
        self.calls.append((tag, st))
        j_val, g_val = self.score_fn(st, tag)
        return {"monomer": _make_dummy_prediction(self.tmp_dir, f"{tag}_monomer", j_val, g_val)}


def _base_plateau_cfg(out_dir: Path, **overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        **hall_cfg.DEFAULTS,
        "job": "test_plateau",
        "out_dir": str(out_dir),
        "log_dir": None,
        "states": [
            {
                "name": "monomer",
                "chains": [
                    {"id": "A", "type": "protein", "sequence": "A" * 10, "mutable": False},
                    {"id": "B", "type": "protein", "mutable": True, "protomer": "B"},
                ],
            }
        ],
        "binder_seq": "ADEFGHIKLMNQRTVWYADE",
        "mask_mode": "all",
        "losses": ["iptm"],
        "loss_weights": {"iptm": 1.0},
        "T_init": 0.25,
        "T_final": None,
        "t_min": 0.05,
        "half_life": 35.0,
        "margin": 0.0,
        "save_trajectory": "accepted",
    }
    cfg.update(overrides)
    return cfg


def test_w11_27_plateau_config_defaults_and_t_min_floor() -> None:
    """Verify backward-compatible W11-27 defaults in af3_hall/config.py and t_min floor."""
    assert hall_cfg.DEFAULTS["plateau_enabled"] is True
    assert hall_cfg.DEFAULTS["min_steps"] == 60
    assert hall_cfg.DEFAULTS["plateau_patience"] == 45
    assert hall_cfg.DEFAULTS["plateau_min_delta"] == pytest.approx(0.05)
    assert hall_cfg.DEFAULTS["max_steps"] == 300
    assert hall_cfg.DEFAULTS["t_min"] == pytest.approx(0.05)
    # T floor holds at 0.05 even at step 300 when T_init=0.25
    t300 = mcmc.temperature(300, t_init=0.25, half_life=35.0, schedule="exp", total_steps=300, t_final=mcmc._resolve_t_final({"T_init": 0.25, "t_min": 0.05}))
    assert t300 == pytest.approx(0.05)


def test_w11_27_plateau_climbing_past_90_flat_stop_early_kill_and_reeval_isolation(tmp_path: Path, monkeypatch) -> None:
    """Verify (a) climbing advances past 90, (b) flat stops at max(min_steps, last+patience), (c) early kill, (d) reeval doesn't reset plateau."""
    # Patch evaluate_multistate to return exact scripted (J, glycan_iptm) so test is 100% deterministic & fast
    score_box: dict[str, Any] = {"fn": lambda st, tag: (0.20, 0.20)}

    def fake_eval(state_specs, preds, ref_cxs, core_pos, cfg, **kwargs):
        pred = next(iter(preds.values()))
        j_val = float(pred.summary["iptm"])
        g_val = float(pred.summary["glycan_iptm"])
        return {
            "J": j_val,
            "loss": -j_val,
            "glycan_iptm": g_val,
            "states": {k: {"iptm": j_val, "ipsae_min": j_val} for k in preds},
        }

    monkeypatch.setattr(mcmc, "evaluate_multistate", fake_eval)

    # (a) Climbing trajectory advances past step 90 without stopping (steps every 15 -> +0.10)
    def climb_fn(st: int, tag: str) -> tuple[float, float]:
        val = 0.20 + 0.10 * (st // 15)
        return val, val

    r_climb = mcmc.run(
        _base_plateau_cfg(tmp_path / "climb", plateau_enabled=True, min_steps=60, plateau_patience=45, plateau_min_delta=0.05, max_steps=105),
        predictor=_ScriptedPredictor(tmp_path / "p_climb", climb_fn),
    )
    bs_climb = json.loads((r_climb / "best_summary.json").read_text(encoding="utf-8"))
    assert bs_climb["steps_completed"] == 105
    assert bs_climb["stop_status"] == "COMPLETED_STEP_105"

    # (b) Flat/noisy trajectory (< plateau_min_delta) stops at exact max(min_steps, last_improve + plateau_patience)
    # Improves +0.30 at step 30, then oscillates +/-0.02 (< 0.05) -> stops at step 30 + 45 = 75!
    def flat_after_30(st: int, tag: str) -> tuple[float, float]:
        if st < 30:
            return 0.20, 0.20
        noise = 0.02 if (st % 2 == 0) else -0.01
        return 0.50 + noise, 0.50

    r_flat = mcmc.run(
        _base_plateau_cfg(tmp_path / "flat30", plateau_enabled=True, min_steps=60, plateau_patience=45, plateau_min_delta=0.05, max_steps=200),
        predictor=_ScriptedPredictor(tmp_path / "p_flat30", flat_after_30),
    )
    bs_flat = json.loads((r_flat / "best_summary.json").read_text(encoding="utf-8"))
    assert bs_flat["steps_completed"] == 75
    assert bs_flat["last_meaningful_improve_step"] == 30
    assert bs_flat["stop_status"] == "PLATEAU_CONVERGED_STEP_75"
    assert (r_flat / ".done_af3_hall").read_text(encoding="utf-8").strip() == "PLATEAU_CONVERGED_STEP_75"

    # Also test min_steps floor: improves at step 5 -> stops at max(60, 5 + 45) = 60!
    def flat_after_5(st: int, tag: str) -> tuple[float, float]:
        return (0.50, 0.50) if st >= 5 else (0.20, 0.20)

    r_min = mcmc.run(
        _base_plateau_cfg(tmp_path / "flat5", plateau_enabled=True, min_steps=60, plateau_patience=45, plateau_min_delta=0.05, max_steps=200),
        predictor=_ScriptedPredictor(tmp_path / "p_flat5", flat_after_5),
    )
    bs_min = json.loads((r_min / "best_summary.json").read_text(encoding="utf-8"))
    assert bs_min["steps_completed"] == 60
    assert bs_min["stop_status"] == "PLATEAU_CONVERGED_STEP_60"

    # (c) Dead seed kills early at early_kill_step=15 -> EARLY_KILLED_STEP_15
    def dead_fn(st: int, tag: str) -> tuple[float, float]:
        return 0.05, 0.05

    r_dead = mcmc.run(
        _base_plateau_cfg(
            tmp_path / "dead",
            plateau_enabled=True, min_steps=60, plateau_patience=45, max_steps=200,
            early_kill_step=15, early_kill_metric="glycan_iptm", early_kill_min_value=0.20,
        ),
        predictor=_ScriptedPredictor(tmp_path / "p_dead", dead_fn),
    )
    bs_dead = json.loads((r_dead / "best_summary.json").read_text(encoding="utf-8"))
    assert bs_dead["steps_completed"] == 15
    assert bs_dead["stop_status"] == "EARLY_KILLED_STEP_15"

    # (d) seed_rotate_reeval MUST NOT falsely reset plateau patience even if reeval J jumps +2.0!
    def reeval_drift_fn(st: int, tag: str) -> tuple[float, float]:
        if "reeval" in tag:
            return 2.50, 0.90  # huge reeval drift!
        return 0.30, 0.30  # flat non-reeval proposals

    r_re = mcmc.run(
        _base_plateau_cfg(
            tmp_path / "reeval",
            plateau_enabled=True, min_steps=20, plateau_patience=25, plateau_min_delta=0.05, max_steps=100,
            seed_pool=[101, 202, 303], seed_rotate_interval=10,
        ),
        predictor=_ScriptedPredictor(tmp_path / "p_reeval", reeval_drift_fn),
    )
    bs_re = json.loads((r_re / "best_summary.json").read_text(encoding="utf-8"))
    assert bs_re["last_meaningful_improve_step"] == 0
    assert bs_re["steps_completed"] == 25
    assert bs_re["stop_status"] == "PLATEAU_CONVERGED_STEP_25"


# ---------------------------------------------------------------------------
# Build 3: Official Database-Free AF3 / AF3H on Private Colab
# ---------------------------------------------------------------------------
def test_colab_af3h_recipe_gpu_env_wipe_gitignore_and_dry_checks(tmp_path: Path) -> None:
    """Verify gitignore, Carbon AF3 3.0.1 install recipe, L4/A100 XLA env, finally wipe before stop, and both dry-checks."""
    assert colab_af3h.verify_gitignore_excludes_af3_cache() is True

    # Verify Carbon's exact install steps (+ --seed on uv venv, pyyaml+scipy, and CCD NAG verification)
    steps = af3w.build_af3_install_commands()
    flat_cmds = " ".join(" ".join(s["cmd"]) for s in steps)
    assert "--python 3.11 --seed" in flat_cmds
    assert "v3.0.1" in flat_cmds
    assert "dev-requirements.txt" in flat_cmds
    for pkg in ("jax[cuda12]==0.4.34", "jaxlib==0.4.34", "jax-cuda12-pjrt==0.4.34", "jax-cuda12-plugin==0.4.34", "jax-triton==0.2.0", "pyyaml", "scipy"):
        assert pkg in flat_cmds
    assert "build_data" in flat_cmds
    nodeps_step = next(s for s in steps if s["name"] == "install_af3_nodeps")
    assert nodeps_step["env"].get("CMAKE_TLS_VERIFY") == "0"
    assert "--no-deps" in nodeps_step["cmd"]

    # Verify CCD NAG check + wwPDB components.cif fallback wiring
    ccd_py = af3w.build_ccd_verify_py()
    assert "chemical_components.Ccd()" in ccd_py and "'NAG' in ccd" in ccd_py
    setup_src = inspect.getsource(af3w.setup_colab_af3_env)
    assert "ensure_ccd_verified(" in setup_src
    ccd_fb_src = inspect.getsource(af3w.ensure_ccd_verified)
    assert "WWPDB_CCD_URL" in ccd_fb_src and "components.cif" in ccd_fb_src

    # Verify 1-to-1 Option A objective parity + W11-27 plateau stopping in build_colab_af3h_config
    cfg_a = colab_af3h.build_colab_af3h_config(job="parity_test", binder_seq=colab_af3h.DEFAULT_SEED_SEQ)
    assert cfg_a["glycoform"] == "A3G3F"
    assert cfg_a["losses"] == "glyco_delta"
    assert cfg_a["w_glycan_iptm"] == pytest.approx(1.50)
    assert cfg_a["w_ipsae_glycan"] == pytest.approx(2.50)
    assert cfg_a["w_full_bare_clash"] == pytest.approx(0.0)
    assert cfg_a["w_full_bare_clash_trigger"] == pytest.approx(0.40)
    assert cfg_a["w_full_bare_clash_cap"] == pytest.approx(1.60)
    assert cfg_a["full_bare_clash_scale"] == pytest.approx(80.0)
    assert cfg_a["w5_rmsd_core"] == pytest.approx(0.0)
    assert cfg_a["w_sugar_clash"] == pytest.approx(0.40)
    assert cfg_a["burial_mode"] == "top2_nonroot"
    assert cfg_a["w_f_bur_gly"] == pytest.approx(0.80)
    assert cfg_a["f_bur_gly_target"] == pytest.approx(0.55)
    assert cfg_a["glycan_iptm_agg"] == "sub_epitope_mean"
    assert cfg_a["ch_pi_target_chains"] is None
    assert cfg_a["glycan_sub_epitope_chains"] is None
    assert cfg_a["w_ch_pi"] == pytest.approx(0.35)
    assert cfg_a["mutation_method"] == "carb_blosum"
    assert cfg_a["w_max_count"] == 4
    assert cfg_a["wf_cap_frac"] == pytest.approx(0.08)
    assert cfg_a["seed_pool"] == [11, 22, 33]
    assert "seed_rotate_reeval" not in cfg_a
    assert set(cfg_a) <= set(hall_cfg.DEFAULTS)
    assert cfg_a["T_init"] == pytest.approx(0.25)
    assert cfg_a["T_final"] == pytest.approx(0.05)
    assert cfg_a["plateau_enabled"] is True
    assert cfg_a["min_steps"] == 60
    assert cfg_a["plateau_patience"] == 45
    assert cfg_a["plateau_min_delta"] == pytest.approx(0.05)
    assert cfg_a["max_steps"] == 300
    assert cfg_a["steps"] is None

    # Verify GPU-aware L4 vs A100 XLA/JAX env
    env_l4 = af3w.build_af3_gpu_env(24.0, "L4_24GB")
    env_a100 = af3w.build_af3_gpu_env(40.0, "A100_40GB")
    assert env_l4["TF_FORCE_UNIFIED_MEMORY"] == "true" and env_l4["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "3.2"
    assert env_a100["TF_FORCE_UNIFIED_MEMORY"] == "false" and env_a100["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "0.95"
    assert env_l4["XLA_FLAGS"] == "--xla_gpu_enable_triton_gemm=false"
    assert env_l4["JAX_COMPILATION_CACHE_DIR"] == "/tmp/jax_cache_L4_24GB"
    assert env_a100["JAX_COMPILATION_CACHE_DIR"] == "/tmp/jax_cache_A100_40GB"

    # Verify tight buckets in validate command
    vcmd = af3w.build_af3_validate_cmd(
        venv_py="/content/af3_venv/bin/python", af3_dir="/content/alphafold3",
        model_dir="/content/af3_models", input_dir="/in", output_dir="/out",
    )
    assert "--run_data_pipeline=false" in vcmd
    assert "--buckets=256,384,512,640,768,1024" in vcmd

    # Verify mandatory finally: wipe /content/af3_models runs BEFORE colab stop!
    src = inspect.getsource(colab_af3h.run_colab_af3h)
    idx_fin = src.index("finally:")
    idx_wipe = src.index("build_remote_wipe_af3_models_py()", idx_fin)
    idx_stop = src.index("build_colab_stop_cmd(", idx_fin)
    assert idx_fin < idx_wipe < idx_stop

    # Run --dry-check for BOTH --mode af3h and --mode validate
    for mode in ("af3h", "validate"):
        args = argparse.Namespace(
            mode=mode,
            gpu="A100,L4",
            high_mem=False,
            shard_id="t1",
            job="colab_af3h_test",
            binder_seq=colab_af3h.DEFAULT_SEED_SEQ,
            seed=20261129,
            min_steps=60,
            plateau_patience=45,
            plateau_min_delta=0.05,
            max_steps=300,
            t_min=0.05,
            early_kill_step=45,
            poll_interval=120.0,
            val_json_dir=None,
            af3_bin_cache=colab_af3h.DEFAULT_AF3_LOCAL_CACHE,
            work_af3_bin=colab_af3h.DEFAULT_WORK_AF3_BIN,
            colab_bin=colab_af3h.DEFAULT_COLAB_BIN,
            sushi4_fasta=colab_af3h.DEFAULT_SUSHI4_FASTA,
            sushi4_msa_json=colab_af3h.DEFAULT_SUSHI4_MSA_JSON,
            full_bare_cif=colab_af3h.DEFAULT_FULL_BARE_CIF,
            out_dir=tmp_path / f"dry_{mode}",
        )
        rep = colab_af3h.run_dry_check(args)
        assert rep["status"] == "COLAB_AF3H_DRY_CHECK_PASS"
        assert rep["mode"] == mode
        assert rep["gitignore_excludes_af3_cache"] is True
        assert rep["bundle"]["zero_af3_bin_in_bundle"] is True
        assert rep["buckets"] == [256, 384, 512, 640, 768, 1024]


def test_colab_af3h_config_flag_and_deep_polar_skip_rosetta_when_w_zero(tmp_path: Path) -> None:
    """Verify `--config` loads custom JSON cleanly AND `deep_polar_de_enabled=True, w_polar_gly_energy=0.0` skips score_jd2 while scoring BUNS_gly_OH + BSA_prot."""
    import tarfile
    from af3_hall import polar_energy, scoring, structure

    # 1) Build custom Colab Deep-Polar-DE (Rosetta-free) config JSON without invalid schema keys
    custom_cfg = colab_af3h.build_colab_af3h_config(job="colab_deep_polar_rosetta_free", binder_seq=colab_af3h.DEFAULT_SEED_SEQ)
    custom_cfg.update(
        {
            "deep_polar_de_enabled": True,
            "w_polar_gly_energy": 0.0,
            "w_buns_gly_oh": 0.25,
            "w_bsa_prot_anchor": 0.40,
            "interface_dist": 8.0,
            "polar_energy_rosetta_bin": "/nonexistent/rosetta/score_jd2",
        }
    )
    cfg_json = tmp_path / "custom_colab_af3h.json"
    cfg_json.write_text(json.dumps(custom_cfg, indent=2) + "\n", encoding="utf-8")

    # Verify --dry-check --config packs exact custom config into bundle
    args = argparse.Namespace(
        mode="af3h",
        gpu="A100,L4",
        high_mem=False,
        shard_id="t_cfg",
        config=cfg_json,
        job="ignored_when_config_given",
        binder_seq=colab_af3h.DEFAULT_SEED_SEQ,
        seed=20261129,
        min_steps=60,
        plateau_patience=45,
        plateau_min_delta=0.05,
        max_steps=300,
        t_min=0.05,
        early_kill_step=45,
        poll_interval=120.0,
        val_json_dir=None,
        af3_bin_cache=colab_af3h.DEFAULT_AF3_LOCAL_CACHE,
        work_af3_bin=colab_af3h.DEFAULT_WORK_AF3_BIN,
        colab_bin=colab_af3h.DEFAULT_COLAB_BIN,
        sushi4_fasta=colab_af3h.DEFAULT_SUSHI4_FASTA,
        sushi4_msa_json=colab_af3h.DEFAULT_SUSHI4_MSA_JSON,
        full_bare_cif=colab_af3h.DEFAULT_FULL_BARE_CIF,
        out_dir=tmp_path / "dry_cfg",
    )
    rep = colab_af3h.run_dry_check(args)
    assert rep["status"] == "COLAB_AF3H_DRY_CHECK_PASS"
    with tarfile.open(rep["bundle"]["bundle_path"], "r:gz") as tf:
        packed_cfg = json.loads(tf.extractfile("inputs/af3h_config.json").read().decode("utf-8"))
    assert packed_cfg["job"] == "colab_deep_polar_rosetta_free"
    assert packed_cfg["deep_polar_de_enabled"] is True
    assert packed_cfg["w_polar_gly_energy"] == 0.0
    assert packed_cfg["interface_dist"] == 8.0
    assert "seed_rotate_reeval" not in packed_cfg

    # 2) Verify extract_state_context + compute_objective_J skip score_jd2 when w_polar_gly_energy <= 0.0
    #    while STILL computing pure-Python BUNS_gly_OH and BSA_prot_A2!
    cif_p = tmp_path / "rosetta_free_polar.cif"
    lines = [
        "data_colab_polar",
        "loop_",
        "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol", "_atom_site.label_atom_id",
        "_atom_site.label_comp_id", "_atom_site.auth_asym_id", "_atom_site.auth_seq_id",
        "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z", "_atom_site.pdbx_PDB_model_num",
        "ATOM 1 N N ALA A 1 10.000 0.000 0.000 1",
        "ATOM 2 C CA ALA A 1 11.400 0.000 0.000 1",
        "ATOM 3 C C ALA A 1 12.000 1.400 0.000 1",
        "ATOM 4 O O ALA A 1 11.300 2.400 0.000 1",
        "ATOM 5 N N ALA B 1 10.000 3.500 0.000 1",
        "ATOM 6 C CA ALA B 1 11.400 3.500 0.000 1",
        "ATOM 7 C C ALA B 1 12.000 4.900 0.000 1",
        "ATOM 8 O O ALA B 1 11.300 5.900 0.000 1",
        "HETATM 9 C C3 GAL C 1 -1.420 0.000 0.000 1",
        "HETATM 10 O O3 GAL C 1 0.000 0.000 0.000 1",
    ]
    aid = 11
    cage_pts = [
        (0.0, 3.3, 0.0), (0.0, -3.3, 0.0), (0.0, 0.0, 3.3), (0.0, 0.0, -3.3),
        (2.4, 2.3, 0.0), (2.4, -2.3, 0.0), (2.4, 0.0, 2.3), (2.4, 0.0, -2.3),
        (-2.2, 2.5, 0.0), (-2.2, -2.5, 0.0), (-2.2, 0.0, 2.5), (-2.2, 0.0, -2.5),
        (3.4, 0.0, 0.0),
    ]
    for r_i, (x, y, z) in enumerate(cage_pts, start=2):
        lines.append(f"ATOM {aid} C CB VAL B {r_i} {x:.3f} {y:.3f} {z:.3f} 1")
        aid += 1
    cif_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cx = structure.load_structure(cif_p, target_chain="A", binder_chain="B")
    n_tok = 1 + len(cage_pts) + 1 + 1  # A(1) + B(1+13) + C(1)
    pred = AF3Prediction(
        state_name="glyco",
        cif_path=cif_p,
        summary={
            "iptm": 0.50,
            "ptm": 0.70,
            "ranking_score": 0.60,
            "chain_iptm": [0.50, 0.50, 0.40],
            "chain_pair_iptm": [[0.80, 0.20, 0.70], [0.20, 0.85, 0.55], [0.70, 0.55, 0.10]],
        },
        confidences={},
        complex_coords=cx,
        pae=np.full((n_tok, n_tok), 4.0, dtype=np.float64),
        token_chain_ids=["A"] + ["B"] * (1 + len(cage_pts)) + ["C"],
        token_coords=np.zeros((n_tok, 3), dtype=np.float64),
        iptm_binder=0.50,
        wall_s=0.01,
    )
    state_spec = {
        "name": "glyco",
        "chains": [
            {"id": "A", "type": "protein", "sequence": "A", "mutable": False},
            {"id": "B", "type": "protein", "mutable": True, "protomer": "B"},
            {"id": "C", "type": "glycan"},
        ],
    }
    cfg_eval = hall_cfg.load_config(cfg_json)
    # Must NOT raise FileNotFoundError for missing Rosetta score_jd2 when w_polar_gly_energy == 0.0!
    ctx = scoring.extract_state_context(state_spec, pred, ref_cx=None, core_positions=None, cfg=cfg_eval)
    assert ctx["delta_e_polar_gly"] == 0.0
    assert ctx["fa_rep_if_gly"] == 0.0
    assert ctx["n_buns_gly_oh"] == 1
    assert ctx["bsa_prot_A2"] > 0.0

    # Verify J uses w_buns_gly_oh + w_bsa_prot_anchor (and skips delta_e_polar_gly / fa_rep_if_gly)
    j_no_rosetta = scoring.compute_objective_J(
        0.5, 0.5, 0.1, 0.1, 2, 0.5, cfg_eval,
        delta_e_polar_gly=-50.0, fa_rep_if_gly=200.0,
        n_buns_gly_oh=ctx["n_buns_gly_oh"], bsa_prot_A2=ctx["bsa_prot_A2"],
    )
    j_zero_polar = scoring.compute_objective_J(
        0.5, 0.5, 0.1, 0.1, 2, 0.5, cfg_eval,
        delta_e_polar_gly=0.0, fa_rep_if_gly=0.0,
        n_buns_gly_oh=ctx["n_buns_gly_oh"], bsa_prot_A2=ctx["bsa_prot_A2"],
    )
    assert j_no_rosetta == pytest.approx(j_zero_polar, abs=1e-12)
    j_zero_buns_bsa = scoring.compute_objective_J(
        0.5, 0.5, 0.1, 0.1, 2, 0.5, cfg_eval,
        n_buns_gly_oh=0, bsa_prot_A2=0.0,
    )
    expected_diff = -0.25 * 1 + polar_energy.compute_protein_bsa_anchor_reward(
        ctx["bsa_prot_A2"], bsa_min=450.0, bsa_max=850.0, w_bsa_anchor=0.40
    )
    assert (j_zero_polar - j_zero_buns_bsa) == pytest.approx(expected_diff, abs=1e-9)

    # Verify 8 A interface shell mutability includes residues up to 8.0 A when interface_dist=8.0
    mut_pos = structure.compute_interface_mask(cx, interface_dist=8.0, mutable_chain="B", partner_chains=["A", "C"])
    assert len(mut_pos) > 0
