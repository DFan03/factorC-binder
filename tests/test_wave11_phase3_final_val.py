"""CPU-only unit tests for Wave 11 Phase 3 Final Validation Suite."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "glyco_binders" / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "hallucination"))

import run_wave11_phase3_final_val as fv  # noqa: E402
from af3_hall import proposals  # noqa: E402


def _write_minimal_dimer_cif(path: Path, n_res: int, sep_x: float) -> None:
    lines = [
        "data_hd_test",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.pdbx_PDB_model_num",
    ]
    aid = 1
    for cid, x0 in (("A", 0.0), ("B", sep_x)):
        for i in range(n_res):
            lines.append(f"ATOM {aid} C CA ALA {cid} {i + 1} {x0:.3f} {0.15 * i:.3f} 0.000 1")
            aid += 1
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_harvest_candidates_dedup_hygiene_and_t4_control(tmp_path: Path) -> None:
    p3 = tmp_path / "wave11_phase3_work_v2"
    seq_t1_fb0 = "ADEFGHIKLMNQRTVWYADE"
    seq_t1_bad_cys = "CDEFGHIKLMNQRTVWYADE"
    seq_t1_bad_seq = "ANSTGHIKLMNQRTVWYADE"
    seq_t1_fb20 = "WDEFGHIKLMNQRTVWYADE"
    seq_t2_clean = "KDEFGHIKLMNQRTVWYADE"
    seq_t3_clean = "RDEFGHIKLMNQRTVWYADE"
    seq_t49 = "QDEFGHIKLMNQRTVWYADE"

    # T1 has: bad Cys, bad sequon, stereo_hard_fail, reeval, fb=20 higher J, and fb=0 clean winner
    t1_rows = [
        {"step": 0, "sequence": seq_t1_fb0, "J": 2.5, "glycan_iptm_min2": 0.45, "ipsae_glycan_min": 0.25, "full_bare_clash_atoms": 0, "stereo_hard_fail": False, "two_seed_evaluated": True, "apo_sol_loss": 0.05},
        {"step": 1, "sequence": seq_t1_bad_cys, "J": 9.0, "glycan_iptm_min2": 0.9, "ipsae_glycan_min": 0.9, "full_bare_clash_atoms": 0, "stereo_hard_fail": False, "two_seed_evaluated": True},
        {"step": 2, "sequence": seq_t1_bad_seq, "J": 9.0, "glycan_iptm_min2": 0.9, "ipsae_glycan_min": 0.9, "full_bare_clash_atoms": 0, "stereo_hard_fail": False, "two_seed_evaluated": True},
        {"step": 3, "sequence": seq_t1_fb20, "J": 4.0, "glycan_iptm_min2": 0.60, "ipsae_glycan_min": 0.40, "full_bare_clash_atoms": 20, "stereo_hard_fail": False, "two_seed_evaluated": True},
        {"step": 4, "sequence": seq_t1_fb20, "J": -1e6, "glycan_iptm_min2": 0.99, "ipsae_glycan_min": 0.99, "full_bare_clash_atoms": 0, "stereo_hard_fail": True, "two_seed_evaluated": True},
        {"step": 16, "is_reeval": True, "reason": "seed_rotate_reeval", "sequence": "MDEFGHIKLMNQRTVWYADE", "J": 99.0, "glycan_iptm_min2": 0.99, "ipsae_glycan_min": 0.99, "full_bare_clash_atoms": 0, "stereo_hard_fail": False},
    ]
    # T2 has duplicate of T1's winner PLUS its own clean sequence
    t2_rows = [
        {"step": 0, "sequence": seq_t1_fb0, "J": 3.0, "glycan_iptm_min2": 0.50, "ipsae_glycan_min": 0.30, "full_bare_clash_atoms": 0, "stereo_hard_fail": False, "two_seed_evaluated": True},
        {"step": 5, "sequence": seq_t2_clean, "J": 2.2, "glycan_iptm_min2": 0.42, "ipsae_glycan_min": 0.28, "full_bare_clash_atoms": 0, "stereo_hard_fail": False, "two_seed_evaluated": True},
    ]
    t3_rows = [
        {"step": 8, "sequence": seq_t3_clean, "J": 2.8, "glycan_iptm_min2": 0.48, "ipsae_glycan_min": 0.33, "full_bare_clash_atoms": 0, "stereo_hard_fail": False, "two_seed_evaluated": True},
    ]
    for slot, rows in (("T1_v2_rescued", t1_rows), ("T2_seed2_cath26040", t2_rows), ("T3_seed4_cath34050", t3_rows)):
        d = p3 / slot
        d.mkdir(parents=True)
        (d / "steps.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # T4 control with early kill at step 30
    t4_dir = p3 / "T4_blank_125aa"
    t4_dir.mkdir(parents=True)
    (t4_dir / "early_kill_report.json").write_text(
        json.dumps({"slot": "T4_blank_125aa", "status": "EARLY_KILLED_STEP_30", "best_min2": 0.12}),
        encoding="utf-8",
    )
    (t4_dir / "steps.jsonl").write_text(
        json.dumps({"step": 0, "accepted": True, "J": -1.5, "glycan_iptm_min2": 0.12, "ipsae_glycan_min": 0.0}) + "\n"
        + json.dumps({"step": 1, "accepted": False, "J": -1.8, "glycan_iptm_min2": 0.10, "ipsae_glycan_min": 0.0}) + "\n",
        encoding="utf-8",
    )

    rescued_p = tmp_path / "rescued.json"
    rescued_p.write_text(
        json.dumps(
            {
                "candidates": {
                    "T1_step49": {
                        "step": 49,
                        "mutations": "N38D,R97G",
                        "sequence": seq_t49,
                        "J": 1.78,
                        "min2": 0.527,
                        "ipsae_g_d4": 0.315,
                        "fb": 13,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    cands, t4 = fv.harvest_candidates(p3, rescued_t1_json=rescued_p, max_candidates=4)
    assert len(cands) == 4
    seqs = [c["sequence"] for c in cands]
    assert len(set(seqs)) == 4
    assert seqs == [seq_t1_fb0, seq_t2_clean, seq_t3_clean, seq_t49]
    assert all(c["hygiene_000"] == "0/0/0" for c in cands)
    assert t4["present"] is True and t4["status"] == "EARLY_KILLED_STEP_30" and t4["best_min2"] == pytest.approx(0.12)


def test_homodimer_json_and_scoring_gate(tmp_path: Path) -> None:
    seq = "ADEFGHIKLMNQRTVWYADE" * 2
    pl = fv.build_apo_homodimer_af3_json("test_hd", seq, seed=101)
    assert pl["dialect"] == "alphafold3" and pl["version"] == 2
    assert len(pl["sequences"]) == 2
    assert [e["protein"]["id"] for e in pl["sequences"]] == ["A", "B"]
    assert pl["sequences"][0]["protein"]["sequence"] == seq
    assert pl["sequences"][1]["protein"]["sequence"] == seq
    assert pl["sequences"][0]["protein"]["pairedMsa"] == "" and pl["sequences"][1]["protein"]["pairedMsa"] == ""
    assert pl["sequences"][0]["protein"]["templates"] == [] and pl["sequences"][1]["protein"]["templates"] == []

    # Rejects Cys/Pro/sequon
    with pytest.raises((ValueError, proposals.ForbiddenSequenceError)):
        fv.build_apo_homodimer_af3_json("bad_hd", "CDEFGHIKLMNQRTVWYADE", seed=101)

    n = len(seq)
    tok_chains = ["A"] * n + ["B"] * n

    # Monomeric (passing) case: chains separated by 40 A, high inter-chain PAE
    cif_pass = tmp_path / "hd_pass.cif"
    _write_minimal_dimer_cif(cif_pass, n, sep_x=40.0)
    pae_pass = np.full((2 * n, 2 * n), 24.0)
    pae_pass[:n, :n] = 2.0
    pae_pass[n:, n:] = 2.0
    res_pass = fv.score_apo_homodimer(
        cif_pass,
        {"iptm": 0.11, "chain_pair_iptm": [[0.85, 0.11], [0.11, 0.85]]},
        {"pae": pae_pass.tolist(), "token_chain_ids": tok_chains},
    )
    assert res_pass["homodimer_ipSAE"] < 0.30
    assert res_pass["homodimer_ipTM"] == pytest.approx(0.11)
    assert res_pass["homodimer_pass"] is True

    # Domain-swapped dimer (failing) case: chains 5 A apart, PAE=2.0, iptm=0.65
    cif_fail = tmp_path / "hd_fail.cif"
    _write_minimal_dimer_cif(cif_fail, n, sep_x=5.0)
    pae_fail = np.full((2 * n, 2 * n), 2.0)
    res_fail = fv.score_apo_homodimer(
        cif_fail,
        {"iptm": 0.65, "chain_pair_iptm": [[0.85, 0.65], [0.65, 0.85]]},
        {"pae": pae_fail.tolist(), "token_chain_ids": tok_chains},
    )
    assert res_fail["homodimer_ipSAE"] > 0.30
    assert res_fail["homodimer_ipTM"] == pytest.approx(0.65)
    assert res_fail["homodimer_pass"] is False


def test_surface_polish_gated_by_apo_sol_loss_and_slot_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_mpnn = tmp_path / "LigandMPNN"
    fake_mpnn.mkdir()
    (fake_mpnn / "run.py").write_text("# mock\n", encoding="utf-8")
    fake_ckpt = tmp_path / "sol.pt"
    fake_ckpt.write_text("ckpt", encoding="utf-8")

    # Minimal complex CIF: Target A at x=0, Binder B distal surface residues at x>=30
    cif_p = tmp_path / "surf.cif"
    lines = [
        "data_surf",
        "loop_",
        "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol", "_atom_site.label_atom_id",
        "_atom_site.label_comp_id", "_atom_site.auth_asym_id", "_atom_site.auth_seq_id",
        "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z", "_atom_site.pdbx_PDB_model_num",
        "ATOM 1 C CA ALA A 1 0.000 0.000 0.000 1",
    ]
    parent_seq = "VVVVVVVVVV"
    for i in range(len(parent_seq)):
        lines.append(f"ATOM {i + 2} C CA VAL B {i + 1} {30.0 + 10.0 * i:.3f} 0.000 0.000 1")
    cif_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    seen_cuda_envs: list[str | None] = []

    def _fake_mpnn(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_cuda_envs.append((kwargs.get("env") or {}).get("CUDA_VISIBLE_DEVICES"))
        out_f = Path(cmd[cmd.index("--out_folder") + 1])
        (out_f / "seqs").mkdir(parents=True, exist_ok=True)
        (out_f / "seqs" / "out.fa").write_text(f">orig\n{parent_seq}\n>pol\nEEEEEEEEEE\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(proposals.subprocess, "run", _fake_mpnn)

    # Low apo_sol_loss <= 0.20 -> no polish triggered!
    low_cands = [{"cand_id": "c1", "mutations": "none", "sequence": parent_seq, "train_apo_sol_loss": 0.15, "source_glyco_cif": str(cif_p)}]
    out_low, ev_low = fv.maybe_append_surface_polish(
        low_cands, max_candidates=4, mpnn_dir=fake_mpnn, mpnn_ckpt=fake_ckpt, mpnn_python=sys.executable, tmp_dir=tmp_path
    )
    assert len(out_low) == 1 and ev_low == [] and seen_cuda_envs == []

    # High apo_sol_loss > 0.20 with < 4 slots -> adds 1 clean distal-surface polish variant via CPU MPNN!
    hi_cands = [{"cand_id": "c1", "mutations": "none", "sequence": parent_seq, "train_apo_sol_loss": 0.35, "source_glyco_cif": str(cif_p)}]
    out_hi, ev_hi = fv.maybe_append_surface_polish(
        hi_cands, max_candidates=4, mpnn_dir=fake_mpnn, mpnn_ckpt=fake_ckpt, mpnn_python=sys.executable, tmp_dir=tmp_path
    )
    assert len(out_hi) == 2
    assert out_hi[1]["cand_id"] == "c1_solpolish" and out_hi[1]["is_polished"] is True
    assert out_hi[1]["hygiene_000"] == "0/0/0"
    assert 1 <= len(out_hi[1]["polish_positions"]) <= 4
    assert seen_cuda_envs == [""]
    assert ev_hi[0]["status"] == "ADDED"


def test_evaluate_phase3_go_gate_all_16_thresholds() -> None:
    base = {
        "n_unseen_seeds": 5,
        "s4_g_ip_mean": 0.62,
        "s4_ipsae_gly_d4_mean": 0.38,
        "s4_ipsae_gly_d4_min": 0.30,
        "s4_top2_fbur_mean": 0.60,
        "s4_ch_pi_mean": 1.4,
        "s4_bare_mean": 0.15,
        "s4_apo_plddt_min_100": 89.5,
        "s4_apo_ca_rmsd_max": 1.10,
        "homodimer_ipsae_max": 0.15,
        "homodimer_iptm_max": 0.14,
        "tmol_clash22_max": 0,
        "tmol_ok_cnt": 5,
        "tmol_strict_stereo_ok_cnt": 5,
        "f994_n624_g_ip_mean": 0.55,
        "f994_n624_c45_mean": 30.0,
        "f994_n624_clash22_max": 0,
        "f994_bare_ov_mean": 0.14,
    }
    res_ok = fv.evaluate_phase3_go_gate(base)
    assert res_ok["verdict"] == "GO" and res_ok["go_pass"] is True and res_ok["n_pass"] == 16 and res_ok["failed_checks"] == []

    for field, bad_val, expected_check in (
        ("homodimer_ipsae_max", 0.30, "homodimer_ipsae_max_lt_0.30"),
        ("homodimer_iptm_max", 0.25, "homodimer_iptm_max_lt_0.25"),
        ("tmol_clash22_max", 1, "post_tmol_clash22_eq_0"),
        ("tmol_strict_stereo_ok_cnt", 4, "post_tmol_strict_stereo_all_1"),
        ("f994_n624_c45_mean", 19.5, "f994_n624_c45_mean_ge_20"),
        ("f994_bare_ov_mean", 0.20, "f994_bare_ov_mean_lt_0.20"),
        ("s4_apo_plddt_min_100", 84.9, "s4_apo_plddt_min_ge_85"),
    ):
        bad = dict(base)
        bad[field] = bad_val
        r = fv.evaluate_phase3_go_gate(bad)
        assert r["verdict"] == "NO_GO" and r["go_pass"] is False
        assert expected_check in r["failed_checks"]


def test_dry_check_on_v1_halted_archive() -> None:
    v1_halted = REPO_ROOT / "glyco_binders" / "results" / "wave11_phase3_work_v1_halted"
    if not v1_halted.exists():
        pytest.skip("wave11_phase3_work_v1_halted archive not present locally")
    rep = fv.run_dry_check(
        phase3_root=v1_halted,
        rescued_t1_json=fv.DEFAULT_RESCUED_T1_JSON,
        config_path=fv.DEFAULT_CONFIG,
        full_bare_cif=fv.DEFAULT_LOCAL_FULL_BARE_CIF,
        full_bare_json=Path("/nonexistent/full_bare_data.json"),
        max_candidates=4,
    )
    assert rep["status"] == "PHASE3_FINAL_VAL_DRY_CHECK_PASS"
    assert 1 <= rep["n_candidates"] <= 4
    assert rep["full994_len"] == 994
    assert rep["tmol_hook_ok"] is True
    assert rep["go_gate_checks"] == 16
    assert all(c["hygiene_000"] == "0/0/0" for c in rep["candidates"])


def test_load_explicit_candidates_and_calibrated_cfg(tmp_path: Path) -> None:
    good_json = tmp_path / "cands.json"
    good_json.write_text(
        json.dumps(
            {
                "candidates": [
                    {"cand_id": "A1_step85", "sequence": "ADEFGHIKLMNQRTVWYADE", "train_J": 5.719},
                    {"cand_id": "A2_step20", "sequence": "KDEFGHIKLMNQRTVWYADE", "train_J": 4.787},
                    {"cand_id": "A1_dup", "sequence": "ADEFGHIKLMNQRTVWYADE", "train_J": 5.0},
                ]
            }
        ),
        encoding="utf-8",
    )
    cands, ctrl = fv.load_explicit_candidates(good_json, max_candidates=5)
    assert [c["cand_id"] for c in cands] == ["A1_step85", "A2_step20"]
    assert all(c["hygiene_000"] == "0/0/0" for c in cands)
    assert ctrl["present"] is False

    bad_json = tmp_path / "bad.json"
    bad_json.write_text(json.dumps([{"cand_id": "bad", "sequence": "CDEFGHIKLMNQRTVWYADE"}]), encoding="utf-8")
    with pytest.raises((ValueError, proposals.ForbiddenSequenceError)):
        fv.load_explicit_candidates(bad_json)

    cfg = fv._build_calibrated_cfg(fv.DEFAULT_CONFIG)
    assert cfg["ch_pi_target_chains"] is None
    assert cfg["glycan_sub_epitope_chains"] is None
    assert cfg["ch_pi_trp_tyr_only"] is True
    assert cfg["d0_glycan"] == pytest.approx(4.0)
