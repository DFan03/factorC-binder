"""CPU-only regression tests for Wave 16b multi-seed homotrimer AF3 sample pooling & rescore."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
GLYCO_SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
for _p in (str(HALL_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_wave16b_16a_homotrimer_multiseed as w16b  # noqa: E402


def _write_minimal_glyco_cif(path: Path, *, c1_x: float) -> None:
    """Write a minimal mmCIF with ASN A:1 ND2 and NAG C:1 C1 at distance `c1_x`."""
    lines = [
        f"data_{path.stem}",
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
        "_atom_site.pdbx_PDB_model_num",
        "ATOM 1 N ND2 . ASN A 1 1 ? 0.000 0.000 0.000 1.00 90.00 0 1 ASN A 1",
        f"HETATM 2 C C1 . NAG C 2 1 ? {c1_x:.3f} 0.000 0.000 1.00 90.00 0 1 NAG C 1",
        "#",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_job_prefixed_sample(
    pred_dir: Path,
    *,
    job_prefix: str,
    seed: int,
    sample_idx: int,
    ranking_score: float,
    c1_x: float,
) -> Path:
    """Create `<pred_dir>/seed-<seed>_sample-<idx>/<job_prefix>_seed-<seed>_sample-<idx>_{...}`."""
    sample_name = f"seed-{seed}_sample-{sample_idx}"
    sdir = pred_dir / sample_name
    sdir.mkdir(parents=True, exist_ok=True)
    stem = f"{job_prefix}_{sample_name}"
    _write_minimal_glyco_cif(sdir / f"{stem}_model.cif", c1_x=c1_x)
    (sdir / f"{stem}_summary_confidences.json").write_text(
        json.dumps({"ranking_score": ranking_score}), encoding="utf-8"
    )
    (sdir / f"{stem}_confidences.json").write_text(
        json.dumps({"atom_plddts": [92.0, 90.0]}), encoding="utf-8"
    )
    return sdir


def test_select_top_intact_across_seeds_job_prefixed_ranking_and_broken_rejection(tmp_path: Path) -> None:
    """Verify job-prefixed AF3 outputs are resolved, broken bonds rejected, and top intact ranked across seeds."""
    af3_j101 = tmp_path / "job_s101.json"
    af3_j202 = tmp_path / "job_s202.json"
    payload = {"bondedAtomPairs": [[["A", 1, "ND2"], ["C", 1, "C1"]]]}
    af3_j101.write_text(json.dumps(payload), encoding="utf-8")
    af3_j202.write_text(json.dumps(payload), encoding="utf-8")

    p101 = tmp_path / "out" / "my_job_s101"
    p202 = tmp_path / "out" / "my_job_s202"
    # Seed 101 sample-0 has highest ranking_score (0.95) but broken glycan bond (5.0 A > 2.2 A)
    _write_job_prefixed_sample(p101, job_prefix="my_job_s101", seed=101, sample_idx=0, ranking_score=0.95, c1_x=5.0)
    # Seed 101 sample-1 is intact (1.45 A) with ranking_score 0.88
    _write_job_prefixed_sample(p101, job_prefix="my_job_s101", seed=101, sample_idx=1, ranking_score=0.88, c1_x=1.45)
    # Seed 202 sample-0 is intact (1.44 A) with ranking_score 0.91 -> must win across seeds
    _write_job_prefixed_sample(p202, job_prefix="my_job_s202", seed=202, sample_idx=0, ranking_score=0.91, c1_x=1.44)

    pooled = w16b.select_top_intact_across_seeds(
        [(101, p101, af3_j101), (202, p202, af3_j202)],
        max_bond_len_A=2.2,
    )
    assert pooled["n_inspected"] == 3
    assert pooled["n_intact"] == 2
    best = pooled["best"]
    assert best is not None
    assert best["seed"] == 202
    assert best["sample_name"] == "seed-202_sample-0"
    assert best["ranking_score"] == pytest.approx(0.91)
    assert best["n_broken_glycan_bonds"] == 0
    assert best["cif"].name == "my_job_s202_seed-202_sample-0_model.cif"
    assert best["summary"].name == "my_job_s202_seed-202_sample-0_summary_confidences.json"
    assert best["confidences"] is not None
    assert best["confidences"].name == "my_job_s202_seed-202_sample-0_confidences.json"


def test_score_pooled_state_broken_vs_missing_af3_outputs(tmp_path: Path) -> None:
    """Verify `_score_pooled_state` distinguishes `MISSING_AF3_OUTPUTS` from `BROKEN_GLYCAN_BONDS`."""
    cand = {"cand_id": "cand_x", "binder_chains": [{"chain_id": "B"}, {"chain_id": "C"}, {"chain_id": "D"}]}

    # Empty / missing pred_dir -> MISSING_AF3_OUTPUTS
    empty_dir = tmp_path / "empty_pred"
    empty_dir.mkdir(parents=True, exist_ok=True)
    missing_json = tmp_path / "missing.json"
    res_missing = w16b._score_pooled_state(
        cand=cand,
        state_name="pos_n624_a3g3f",
        seed_runs=[(101, empty_dir, missing_json), (202, tmp_path / "nonexistent", missing_json)],
        full_bare_map=None,
    )
    assert res_missing["status"] == "MISSING_AF3_OUTPUTS"
    assert res_missing["intact"] is False
    assert res_missing["state_pass"] is False
    assert res_missing["n_samples_inspected"] == 0
    assert res_missing["n_intact_samples"] == 0

    # Inspected samples exist, all broken -> BROKEN_GLYCAN_BONDS
    af3_j = tmp_path / "broken.json"
    af3_j.write_text(json.dumps({"bondedAtomPairs": [[["A", 1, "ND2"], ["C", 1, "C1"]]]}), encoding="utf-8")
    broken_pred = tmp_path / "broken_pred"
    _write_job_prefixed_sample(broken_pred, job_prefix="broken_pred", seed=101, sample_idx=0, ranking_score=0.92, c1_x=4.8)
    res_broken = w16b._score_pooled_state(
        cand=cand,
        state_name="pos_n624_a3g3f",
        seed_runs=[(101, broken_pred, af3_j)],
        full_bare_map=None,
    )
    assert res_broken["status"] == "BROKEN_GLYCAN_BONDS"
    assert res_broken["intact"] is False
    assert res_broken["state_pass"] is False
    assert res_broken["n_samples_inspected"] == 1
    assert res_broken["n_intact_samples"] == 0


def test_run_wave16b_rescore_only_and_phase_b_skip_complete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `--rescore-only` skips AF3 and normal Phase B skips already-complete control dirs."""
    dummy_seq = "A" * 60
    constructs = [
        {
            "cand_id": "w16b_16a_64_m02_h9_cctri",
            "monomer_id": "64_m02",
            "recipe_id": "16A",
            "hinge": "H9",
            "hinge_seq": "EAAAKGSGS",
            "is_control": False,
            "control_role": "",
            "binder_chains": [
                {"chain_id": c, "sequence": dummy_seq, "unpairedMsa": "", "pairedMsa": "", "templates": []}
                for c in ("B", "C", "D")
            ],
        },
        {
            "cand_id": "w14c_tb_gal3_n174a_h9_cctri",
            "recipe_id": "control_pos",
            "hinge": "H9",
            "is_control": True,
            "control_role": "pos_ctl",
            "binder_chains": [
                {"chain_id": c, "sequence": dummy_seq, "unpairedMsa": "", "pairedMsa": "", "templates": []}
                for c in ("B", "C", "D")
            ],
        },
    ]
    monkeypatch.setattr(w16b, "build_wave16b_constructs", lambda **kw: constructs)
    monkeypatch.setattr(w16b.w14b, "load_verified_s4s5_8ser_target", lambda **kw: {"target": "n624"})
    monkeypatch.setattr(w16b.w14, "resolve_full_bare_cif", lambda p: tmp_path / "no_bare.cif")
    monkeypatch.setattr(
        w16b.cs5,
        "build_counterscreen_state_af3_json",
        lambda **kw: {"name": kw["name"], "bondedAtomPairs": [[["A", 1, "ND2"], ["C", 1, "C1"]]]},
    )

    def _fake_score_state(**kw: Any) -> dict[str, Any]:
        st = kw["state_name"]
        pos_pass = st == "pos_n624_a3g3f"
        other_pass = st != "pos_n624_a3g3f"
        ok = pos_pass or other_pass
        return {
            "state_name": st,
            "status": "PASS" if ok else "FAIL",
            "intact": True,
            "n_broken_glycan_bonds": 0,
            "state_pass": ok,
            "gal_iptm_mean": 0.72 if st == "pos_n624_a3g3f" else 0.12,
            "per_gal_iptm": {"L": 0.72, "M": 0.71, "N": 0.73} if st == "pos_n624_a3g3f" else {"L": 0.1, "M": 0.1, "N": 0.1},
            "n_gals_engaged_c45": 3 if st == "pos_n624_a3g3f" else 0,
            "ch_pi_trp_tyr_gal": 3 if st == "pos_n624_a3g3f" else 0,
            "o4_hbond_ok": True,
            "min_gal_o34_dist_A": 2.8,
            "core_fuc_c45": 0,
            "core_cf_c45": 0,
            "full_bare_clash_3A": 0,
            "gal_o34_steric_close_contact_DIAGNOSTIC": False,
        }

    monkeypatch.setattr(w16b.w16, "score_wave16_complex_state", _fake_score_state)

    out_dir = tmp_path / "run16b"
    pA_out = out_dir / "phaseA_af3_out"
    pB_out = out_dir / "phaseB_af3_out"
    # Pre-populate Phase A for both constructs (1 sample each, num_samples=1)
    for cand in constructs:
        cid = cand["cand_id"]
        for st in w16b.PHASE_A_STATES:
            for s in w16b.PHASE_A_SEEDS:
                jn = f"{cid}_{st}_s{s}".lower()
                _write_job_prefixed_sample(pA_out / jn, job_prefix=jn, seed=s, sample_idx=0, ranking_score=0.85, c1_x=1.45)

    # Pre-populate Phase B ONLY for +ctl (complete), leaving design Phase B pending
    for st in w16b.PHASE_B_STATES:
        for s in w16b.PHASE_B_SEEDS_POS_CTL:
            jn = f"w14c_tb_gal3_n174a_h9_cctri_{st}_s{s}".lower()
            _write_job_prefixed_sample(pB_out / jn, job_prefix=jn, seed=s, sample_idx=0, ranking_score=0.80, c1_x=1.45)

    (out_dir / ".done_phaseA").write_text("done\n", encoding="utf-8")
    (out_dir / ".done_phaseB").write_text("stale_done\n", encoding="utf-8")

    runner_calls: list[list[str]] = []

    def _forbidden_runner(cmd: list[str], **kw: Any) -> SimpleNamespace:
        runner_calls.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    res_rescore = w16b.run_wave16b(
        out_dir=out_dir,
        rescore_only=True,
        num_samples=1,
        gpu_lock_path=None,
        tmp_dir=tmp_path / "tmp",
        runner=_forbidden_runner,
    )
    assert res_rescore["status"] == "WAVE16B_RESCORE_COMPLETE"
    assert runner_calls == []
    assert res_rescore["n_pos_pass_designs"] == 1
    assert res_rescore["n_phaseB_pending"] == len(w16b.PHASE_B_STATES) * len(w16b.PHASE_B_SEEDS_DESIGN)
    assert not (out_dir / ".done_phaseB").exists()

    # Now run normal mode: must invoke AF3 ONLY for the 4 pending design Phase B jobs (2 states x 2 seeds), skipping the 6 +ctl jobs
    staged_names: list[str] = []

    def _capture_phase_b_runner(cmd: list[str], **kw: Any) -> SimpleNamespace:
        runner_calls.append(list(cmd))
        in_arg = next(a for a in cmd if a.startswith("--input_dir="))
        in_dir = Path(in_arg.split("=", 1)[1])
        staged_names.extend(sorted(p.name for p in in_dir.glob("*.json")))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    w16b.run_wave16b(
        out_dir=out_dir,
        rescore_only=False,
        num_samples=1,
        gpu_lock_path=None,
        tmp_dir=tmp_path / "tmp",
        runner=_capture_phase_b_runner,
    )
    assert len(runner_calls) == 1
    assert len(staged_names) == len(w16b.PHASE_B_STATES) * len(w16b.PHASE_B_SEEDS_DESIGN)
    assert all(name.startswith("w16b_16a_64_m02_h9_cctri_") for name in staged_names)
    assert not any(name.startswith("w14c_tb_gal3_n174a_h9_cctri_") for name in staged_names)
