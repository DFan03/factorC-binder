"""Unit tests for Wave 14C real RFD3 + LigandMPNN + Stage 0 Apo Gate driver (`run_wave14c_rfd3_real_designs.py`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
GLYCO_SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(GLYCO_SCRIPTS_DIR), str(HALL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import predictor, structure  # noqa: E402
import run_wave14b_trivalent_designs as w14b  # noqa: E402
import run_wave14c_rfd3_real_designs as w14c  # noqa: E402
import wave14_gal_triad_geometry as w14  # noqa: E402


@pytest.fixture(autouse=True)
def _pin_static_medoid_snapshots(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin gg_open & gt_open to static cluster medoid PDB snapshots (never live-mutating apo_glycan_traj.pdb)."""
    static_gg = w14b.DEFAULT_GG05_DIR / "apo_glycan_cluster_03.pdb"
    static_gt = w14b.DEFAULT_GT_5NS_DIR / "apo_glycan_cluster_04.pdb"
    if static_gg.exists():
        monkeypatch.setattr(w14b, "DEFAULT_R1_GG_TRAJ", static_gg)
    if static_gt.exists():
        monkeypatch.setattr(w14b, "DEFAULT_GT_5NS_DIR", static_gt)


def test_rfd3_specs_enforce_zero_core_stem_hotspots_and_sface_loops(tmp_path: Path) -> None:
    open_meds = w14b.select_most_open_medoids()
    templates = w14.load_default_lectin_templates()
    assert len(open_meds) >= 1
    first_med = next(iter(open_meds.values()))

    # 1) Track C-Real CIF + RFD3 spec (410..544 + 549..726 = 313 aa, zero <1.2 A stitch overlap)
    tc_cif = tmp_path / "tc_in.cif"
    tc_meta = w14c.build_wave14c_rfd3_input_cif(first_med, tc_cif, gal3_template=None)
    assert tc_meta["n_target_res"] == 313
    assert tc_meta["n_binder_res"] == 0
    assert tc_meta["min_stitch_atom_dist_A"] >= 1.2
    cif_txt = tc_cif.read_text(encoding="utf-8")
    assert "covale12 covale sing" in cif_txt
    assert "NLN" not in cif_txt and "0LB" not in cif_txt and "C2N" not in cif_txt
    assert "C7" in cif_txt and "O7" in cif_txt and "C8" in cif_txt

    tc_spec_map = w14c.build_track_c_rfd3_spec(tc_cif)
    tc_spec = next(iter(tc_spec_map.values()))
    assert tc_spec["dialect"] == 2
    assert tc_spec["contig"] == "A410-544,A549-726,/0,120-160"
    assert set(tc_spec["select_hotspots"].keys()) == {"L1", "M1", "N1"}
    w14c.assert_zero_core_stem_hotspots(tc_spec)

    # Reject forbidden C..F core-Fuc/stem hotspots
    bad_spec = {**tc_spec, "select_hotspots": {"E1": "ALL", "L1": "O3,O4"}}
    with pytest.raises(ValueError, match="Forbidden core-Fuc/stem hotspot"):
        w14c.assert_zero_core_stem_hotspots(bad_spec)

    # 2) Track A-Real CIF + S-face loop remodeling specs (`loop175_180` and `dual_153_175`)
    ta_cif = tmp_path / "ta_in.cif"
    ta_meta = w14c.build_wave14c_rfd3_input_cif(
        first_med, ta_cif, gal3_template=templates["gal3_1kjl_c173s"]
    )
    assert ta_meta["n_target_res"] == 313
    assert ta_meta["n_binder_res"] == 138
    assert ta_meta["gal3_galm_fit_rmsd_A"] <= 0.5
    assert ta_meta["min_stitch_atom_dist_A"] >= 1.2

    ta_spec_175 = w14c.build_track_a_rfd3_spec(ta_cif, loop_mode="loop175_180")["w14c_ta_gal3_loop175"]
    assert ta_spec_175["contig"] == "A410-544,A549-726,/0,B113-174,12-24,B181-250"
    assert "B113-174" in ta_spec_175["select_fixed_atoms"]
    assert "B181-250" in ta_spec_175["select_fixed_atoms"]
    assert set(ta_spec_175["select_hotspots"].keys()) == {"L1"}

    ta_spec_dual = w14c.build_track_a_rfd3_spec(ta_cif, loop_mode="dual_153_175")["w14c_ta_gal3_loop175"]
    assert ta_spec_dual["contig"] == "A410-544,A549-726,/0,B113-152,14-24,B157-174,8-18,B181-250"
    assert set(["B113-152", "B157-174", "B181-250"]).issubset(ta_spec_dual["select_fixed_atoms"])

    # 3) Kept-segment glycan clash gate: old frozen 175..180 clashes with Gal-L (<2.5 A) on gg_open; fixed recipes pass == 0 on ALL medoids
    old_clashes = []
    for ml, md in open_meds.items():
        bad_clash = w14c.audit_track_a_kept_segment_glycan_clashes(
            md, templates["gal3_1kjl_c173s"], ((113, 152), (157, 250))
        )
        old_clashes.append(int(bad_clash["kept_seg_glycan_clashes_25A"]))
        for mode_k, rec in w14c.TRACK_A_LOOP_RECIPES.items():
            ok_clash = w14c.audit_track_a_kept_segment_glycan_clashes(
                md, templates["gal3_1kjl_c173s"], rec["kept_segments"]
            )
            assert ok_clash["kept_seg_glycan_clashes_25A"] == 0, (ml, mode_k, ok_clash)
            assert ok_clash["kept_seg_all_glycan_clashes_20A"] == 0, (ml, mode_k, ok_clash)
    assert any(c > 0 for c in old_clashes), f"Expected Gal-L clash on old frozen 175..180, got {old_clashes}"


def test_track_a_diffused_index_map_chimeric_msa_and_mpnn_filters(tmp_path: Path) -> None:
    # Simulate an RFD3 output JSON replacing B175..180 (6 aa) with a 20-aa S-face loop (+14 aa -> 152 aa)
    dmap: dict[str, str] = {}
    for orig_r in range(113, 175):
        dmap[f"B{orig_r}"] = f"B{orig_r - 112}"  # 1..62
    for orig_r in range(181, 251):
        dmap[f"B{orig_r}"] = f"B{62 + 20 + (orig_r - 180)}"  # 83..152
    rfd3_json = tmp_path / "ta_model_0.json"
    rfd3_json.write_text(json.dumps({"diffused_index_map": dmap}), encoding="utf-8")

    fix = w14c.extract_track_a_fixed_and_pocket_resids(rfd3_json, "loop175_180")
    assert fix["new_loop_range_1based"] == (63, 82)
    assert fix["new_loop_len"] == 20
    assert len(fix["fixed_positions_1based"]) == 132  # 138 - 6
    assert len(fix["pocket_new_positions_1based"]) == 9
    for p_pos in fix["pocket_new_positions_1based"]:
        assert p_pos in fix["fixed_positions_1based"]

    # Build a synthetic LigandMPNN FASTA with 1 good sequence and 1 Pro/Cys violating sequence
    loop_good = "WYDEKLKRAEEQLKKLADYL"  # 20 aa, 0/0/0, STGE=0%
    loop_bad_pro = "WYDEKLKPAEEQLKKLADYL"  # has Pro -> rejected!
    prefix = w14b.GAL3C_C173S_SEQ[: 175 - 113]  # 62 aa
    suffix = w14b.GAL3C_C173S_SEQ[181 - 113 :]  # 70 aa
    seq_good = prefix + loop_good + suffix
    seq_bad_pro = prefix + loop_bad_pro + suffix

    fa_p = tmp_path / "ta.fa"
    fa_p.write_text(
        f">native, score=1.0\n{'A'*317}:{seq_good}\n"
        f">id=1, T=0.18, overall_confidence=0.81\n{'A'*317}:{seq_good}\n"
        f">id=2, T=0.18, overall_confidence=0.90\n{'A'*317}:{seq_bad_pro}\n",
        encoding="utf-8",
    )
    kept_ta = w14c.filter_track_a_mpnn_sequences(
        fa_p,
        orig_loop_range=(175, 180),
        new_loop_range_1based=(63, 82),
    )
    assert len(kept_ta) == 1
    assert kept_ta[0]["mpnn_id"] == 1
    assert kept_ta[0]["n_msa_homologs"] >= 100
    recs = predictor.parse_a3m(kept_ta[0]["unpairedMsa"])
    assert recs[0][1] == seq_good
    for _, h_row in recs[1:20]:
        cols = [c for c in h_row if not c.islower()]
        assert len(cols) == len(seq_good)
        assert "".join(cols[62:82]) == "-" * 20

    # Verify mutating a frozen Gal-M pocket residue triggers rejection
    mutated_pocket = list(seq_good)
    mutated_pocket[31] = "A"  # R144A
    with pytest.raises(ValueError, match="mutated frozen 1KJL core or Gal-M pocket"):
        w14c.build_track_a_loop_remodel_msa(
            "".join(mutated_pocket), orig_loop_range=(175, 180), new_loop_len=20
        )


def test_track_c_mpnn_filter_stage0_apo_gate_and_dry_check(tmp_path: Path) -> None:
    # Build synthetic complex PDB with binder B (126 aa) placing 2 Trp residues within 4.5 A of Gal-L and Gal-M
    lines = ["ATOM      1  CA  ASN A   1       0.000   0.000   0.000  1.00 20.00           C\n"]
    ser = 2
    for cid, xyz in [("L", (10.0, 0.0, 10.0)), ("M", (-10.0, 0.0, 10.0)), ("N", (0.0, 12.0, 10.0))]:
        lines.append(
            f"HETATM{ser:5d}  C4  GAL {cid}   1    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 20.00           C\n"
        )
        ser += 1
    # 126-aa binder B: pos 0 near L, pos 1 near M, rest helical
    for i in range(126):
        pt = (10.0, 0.0, 14.0) if i == 0 else ((-10.0, 0.0, 14.0) if i == 1 else (0.0, 0.0, 18.0 + i * 0.1))
        lines.append(
            f"ATOM  {ser:5d}  CB  ALA B{i+1:4d}    {pt[0]:8.3f}{pt[1]:8.3f}{pt[2]:8.3f}  1.00 20.00           C\n"
        )
        ser += 1
    lines.append("END\n")
    tc_pdb = tmp_path / "tc_bb.pdb"
    tc_pdb.write_text("".join(lines), encoding="utf-8")

    # Good sequence: W at 0 & 1, 0/0/0, STGE < 35%, HYD >= 25%
    seq_good = "WY" + ("AELKQIVDKL" * 12) + "AELK"
    seq_low_wy = "AA" + ("AELKQIVDKL" * 12) + "AELK"  # 0 W/Y near L/M/N -> rejected!
    seq_high_stge = "WY" + ("STGESTGEAK" * 12) + "STGE"  # STGE > 35% -> rejected!
    fa_tc = tmp_path / "tc.fa"
    fa_tc.write_text(
        f">native, score=1.0\nA:{seq_good}\n"
        f">id=1, T=0.18, overall_confidence=0.82\nA:{seq_good}\n"
        f">id=2, T=0.18, overall_confidence=0.90\nA:{seq_low_wy}\n"
        f">id=3, T=0.18, overall_confidence=0.95\nA:{seq_high_stge}\n",
        encoding="utf-8",
    )
    kept_tc = w14c.filter_track_c_mpnn_sequences(tc_pdb, fa_tc, binder_len=126)
    assert [r["mpnn_id"] for r in kept_tc] == [1]
    assert kept_tc[0]["n_wy_near_gal"] == 2

    # Stage 0 apo AF3 gate (pTM >= 0.80, pLDDT >= 82.0)
    cand = {"cand_id": "tc_1", "track": "track_c_real", "binder_chains": [{"chain_id": "B", "sequence": seq_good}]}
    cand_low = {"cand_id": "tc_2", "track": "track_c_real", "binder_chains": [{"chain_id": "B", "sequence": seq_good}]}
    cand_pro_tc = {
        "cand_id": "tc_pro",
        "track": "track_c_real",
        "binder_chains": [{"chain_id": "B", "sequence": "P" + seq_good[1:]}],
    }
    # Track A candidate keeps native 1KJL 10 Pro (must pass with require_de_novo_000=False, 0 Cys / 0 sequon!)
    ta_seq_good = w14b.GAL3C_C173S_SEQ[:62] + ("WYDEKLKRAEEQLKKLADYL") + w14b.GAL3C_C173S_SEQ[68:]
    ta_msa, _, _ = w14c.build_track_a_loop_remodel_msa(
        ta_seq_good, orig_loop_range=(175, 180), new_loop_len=20
    )
    cand_ta_ok = {
        "cand_id": "ta_ok",
        "track": "track_a_real",
        "sequence": ta_seq_good,
        "unpairedMsa": ta_msa,
    }
    cand_ta_cys = {
        "cand_id": "ta_cys",
        "track": "track_a_real",
        "sequence": ta_seq_good[:62] + "C" + ta_seq_good[63:],
        "unpairedMsa": ta_msa,
    }
    apo_scores = {
        "tc_1": {"apo_ptm": 0.83, "apo_plddt": 84.5},
        "tc_2": {"apo_ptm": 0.79, "apo_plddt": 88.0},
        "tc_pro": {"apo_ptm": 0.90, "apo_plddt": 90.0},
        "ta_ok": {"apo_ptm": 0.84, "apo_plddt": 85.0},
        "ta_cys": {"apo_ptm": 0.90, "apo_plddt": 90.0},
    }
    passed = w14c.filter_wave14c_stage0_apo_candidates(
        [cand, cand_low, cand_pro_tc, cand_ta_ok, cand_ta_cys], apo_scores
    )
    assert [p["cand_id"] for p in passed] == ["tc_1", "ta_ok"]

    # Stage 1 holo AF3 JSON builder (Sushi 4-5 8x SER + A3G3F + Track A chimeric / Track C single-seq MSA)
    t_info = w14b.load_verified_s4s5_8ser_target()
    holo_ta = w14c.build_stage1_holo_af3_json(passed[1], target_info=t_info, glycoform="A3G3F")
    assert len(holo_ta["bondedAtomPairs"]) == 12
    assert w14b._count_a3m_homologs(holo_ta["sequences"][0]["protein"]["unpairedMsa"]) >= 2000
    assert w14b._count_a3m_homologs(holo_ta["sequences"][1]["protein"]["unpairedMsa"]) >= 100
    holo_tc = w14c.build_stage1_holo_af3_json(passed[0], target_info=t_info, glycoform="A3G3F")
    assert w14b._count_a3m_homologs(holo_tc["sequences"][1]["protein"]["unpairedMsa"]) == 0
    bare_tc = w14c.build_stage1_holo_af3_json(passed[0], target_info=t_info, glycoform=None)
    assert "bondedAtomPairs" not in bare_tc

    # End-to-end CPU dry check (exact 24 + 24 backbone totals & kept_seg_glycan_clashes_25A == 0)
    dry_dir = tmp_path / "dry"
    rep = w14c.run_dry_check(out_dir=dry_dir)
    assert rep["status"] == "WAVE14C_RFD3_DRY_CHECK_PASS"
    assert rep["gal3_1kjl_msa_homolog_rows"] >= 100
    assert rep["track_c_target_backbones_total"] == 24
    assert rep["track_a_target_backbones_total"] == 24
    for job in rep["track_a_jobs"]:
        assert job["anchor_audit"]["kept_seg_glycan_clashes_25A"] == 0
    assert (dry_dir / "wave14c_rfd3_dry_check.json").exists()


def test_dual_loop_chimeric_msa_and_done_ligandmpnn_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1) Dual-loop (153..156 -> 16 aa, 175..180 -> 10 aa) chimeric W10-05 MSA keeps W181 + Gal-M pocket
    dmap: dict[str, str] = {}
    # 113..152 (40 aa -> 1..40), 153..156 -> +16 aa (41..56), 157..174 (18 aa -> 57..74),
    # 175..180 -> +10 aa (75..84), 181..250 (70 aa -> 85..154)
    for r in range(113, 153):
        dmap[f"B{r}"] = f"B{r - 112}"
    for r in range(157, 175):
        dmap[f"B{r}"] = f"B{40 + 16 + (r - 156)}"
    for r in range(181, 251):
        dmap[f"B{r}"] = f"B{74 + 10 + (r - 180)}"
    rj = tmp_path / "dual_0.json"
    rj.write_text(json.dumps({"diffused_index_map": dmap}), encoding="utf-8")

    fix = w14c.extract_track_a_fixed_and_pocket_resids(rj, "dual_153_175")
    assert len(fix["loop_replacements"]) == 2
    assert fix["loop_replacements"][0]["new_range"] == (41, 56)
    assert fix["loop_replacements"][1]["new_range"] == (75, 84)
    assert 85 in fix["pocket_new_positions_1based"]  # W181 preserved!

    base = w14b.GAL3C_C173S_SEQ
    l1 = "WYDEKLKRAEEQLKKL"  # 16 aa, 0/0/0, STGE=0%
    l2 = "WKRDEALKKY"        # 10 aa, 0/0/0, STGE=0%
    seq_dual = base[: 153 - 113] + l1 + base[157 - 113 : 175 - 113] + l2 + base[181 - 113 :]
    fa_dual = tmp_path / "dual.fa"
    fa_dual.write_text(
        f">native\nA:{seq_dual}\n>id=1, overall_confidence=0.88\nA:{seq_dual}\n", encoding="utf-8"
    )
    kept_dual = w14c.filter_track_a_mpnn_sequences(
        fa_dual, loop_replacements=fix["loop_replacements"]
    )
    assert len(kept_dual) == 1
    recs = predictor.parse_a3m(kept_dual[0]["unpairedMsa"])
    assert recs[0][1] == seq_dual
    for _, h_row in recs[1:15]:
        cols = [c for c in h_row if not c.islower()]
        assert len(cols) == len(seq_dual)
        assert "".join(cols[40:56]) == "-" * 16
        assert "".join(cols[74:84]) == "-" * 10

    # 2) `.done_ligandmpnn` resume preserves existing candidates without running subprocesses
    run_dir = tmp_path / "resume_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / ".done_rfd3").write_text("2026-11-30T00:00:00Z\n", encoding="utf-8")
    (run_dir / ".done_ligandmpnn").write_text("2026-11-30T00:05:00Z\n", encoding="utf-8")
    seeded_cands = [
        {"cand_id": "tc_saved_01", "track": "track_c_real", "sequence": "WY" + "AELKQIVDKL" * 12},
        {"cand_id": "ta_saved_01", "track": "track_a_real", "sequence": seq_dual, "unpairedMsa": kept_dual[0]["unpairedMsa"]},
    ]
    (run_dir / "wave14c_rfd3_manifest.json").write_text(
        json.dumps({"candidates": seeded_cands}), encoding="utf-8"
    )

    def _forbid_subprocess(*args, **kwargs):
        raise AssertionError("Subprocess must NOT run when .done_rfd3 & .done_ligandmpnn exist!")

    monkeypatch.setattr(w14c, "_run_subprocess", _forbid_subprocess)
    ns = type(
        "Args",
        (),
        {
            "run_dir": run_dir,
            "full_bare_cif": None,
            "lectin_dir": w14b.DEFAULT_LECTIN_DIR,
            "gal3_msa_json": w14b.DEFAULT_GAL3C_MSA_JSON,
            "gpu_lock_path": tmp_path / "gpu.lock",
            "seed": 20261410,
            "force": False,
        },
    )()
    resumed = w14c.run_wave14c_rfd3_pipeline(ns)
    assert resumed["n_stage0_apo_candidates"] == 2
    assert [c["cand_id"] for c in resumed["candidates"]] == ["tc_saved_01", "ta_saved_01"]

    # 3) GPU lock path & AF3 PATH regression checks (wave12_gpu.lock + /opt/soft/anaconda3/envs/af3/bin)
    assert w14c.DEFAULT_GPU_LOCK_PATH == Path("<DATA_ROOT>/tmp/wave12_gpu.lock")
    assert w14c.build_af3_env_extra("/usr/bin")["PATH"].split(":")[0] == str(w14c.WORK_AF3_PY.parent)
    captured_env: list[dict[str, str]] = []

    def _capture_sub(cmd, *, log_path, cwd=None, env_extra=None):
        captured_env.append(dict(env_extra or {}))

    monkeypatch.setattr(w14c, "_run_subprocess", _capture_sub)
    w14c._run_af3_dir_with_gpu_lock(
        tmp_path / "af3_in",
        tmp_path / "af3_out",
        gpu_lock_path=tmp_path / "wave12_gpu.lock",
        log_path=tmp_path / "af3.log",
        num_recycles=5,
        num_diffusion_samples=2,
        buckets="512,768",
    )
    assert len(captured_env) == 1
    assert captured_env[0]["PATH"].split(":")[0] == str(w14c.WORK_AF3_PY.parent)

    # 4) Diversity helpers, homodimer scorer & zero-passer Stage 1 guard
    rr = w14c._round_robin_by_backbone(
        [{"cand_id": "a1", "bb_id": "bb1"}, {"cand_id": "a2", "bb_id": "bb1"}, {"cand_id": "b1", "bb_id": "bb2"}],
        max_keep=2,
    )
    assert [r["cand_id"] for r in rr] == ["a1", "b1"]
    bal = w14c._balance_two_tracks([{"cand_id": f"c{i}"} for i in range(5)], [{"cand_id": "a0"}], total_cap=4)
    assert [r["cand_id"] for r in bal] == ["c0", "c1", "c2", "a0"]

    hd_pl = w14c.build_stage1_homodimer_af3_json({"cand_id": "w1", "sequence": seq_dual})
    assert [s["protein"]["id"] for s in hd_pl["sequences"]] == ["B", "C"]
    hd_sum = tmp_path / "hd_sum.json"
    hd_conf = tmp_path / "hd_conf.json"
    hd_sum.write_text(json.dumps({"chain_pair_iptm": [[0.9, 0.12], [0.12, 0.9]], "iptm": 0.12}), encoding="utf-8")
    hd_conf.write_text(
        json.dumps({"pae": [[1.0, 25.0], [25.0, 1.0]], "token_chain_ids": ["B", "C"]}), encoding="utf-8"
    )
    hd_sc = w14c.score_stage1_homodimer_result(hd_sum, hd_conf)
    assert hd_sc["homodimer_pass"] is True
    assert hd_sc["homodimer_iptm"] == 0.12

    zero_dir = tmp_path / "zero_s0"
    zero_dir.mkdir(parents=True, exist_ok=True)
    (zero_dir / "wave14c_stage0_passed.json").write_text(json.dumps({"passed": []}), encoding="utf-8")
    z_ns = type("Args", (), {"run_dir": zero_dir})()
    z_rep = w14c.run_stage1_holo_screen(z_ns)
    assert z_rep["status"] == "ZERO_STAGE0_PASSERS"
