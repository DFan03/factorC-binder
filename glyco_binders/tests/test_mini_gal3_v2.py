"""Unit tests for Mini-Gal3 v2 pipeline (100% offline/mocked, zero live Colab/GPU compute)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
GLYCO_SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
if str(GLYCO_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(GLYCO_SCRIPTS_DIR))

HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
if str(HALL_DIR) not in sys.path:
    sys.path.insert(0, str(HALL_DIR))

from af3_hall import config as af3h_config, mcmc as af3h_mcmc  # noqa: E402
import run_mini_gal3_v2 as mg3v2  # noqa: E402
import run_wave14b_trivalent_designs as w14b  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402


def _fake_n624_target() -> dict[str, Any]:
    t_seq = "A" * 50 + "N" + "A" * 127  # 178 aa, N624 at 51
    t_msa = ">query\n" + t_seq + "\n"
    return {
        "target_id": "s4s5_8ser_549_726",
        "target_seq": t_seq,
        "n624_local_1based": 51,
        "n_homolog_rows": 500,
        "msa_fields": (t_msa, "", []),
    }


def _build_thin_hollow_v1_mock_cif(out_cif: Path) -> Path:
    """Build a thin/hollow v1-like mock: 44 aa S3-S6 + 1 short 14-aa helix with sparse/hollow core."""
    motif = mg3v2.extract_1kjl_v2_motif_and_gal(include_leaving_o1=True)
    m_res = motif["residues"]
    s36_c = motif["ca_xyz"].mean(axis=0)
    n_ff = motif["fface_outward_normal"]

    b_res = [(i + 1, comp, atoms) for i, (_r, comp, atoms) in enumerate(m_res)]
    # Single short 14-aa helix placed far (15 A away) -> 0 sheet-to-helix contacts, <2 helices, hollow core
    h1_seq = "GSGSAAKAAKAAKK"  # 14 aa hydrophilic, 0 buried hydrophobics
    h1_atoms = mg3v2._ideal_helix_ca_n_c_cb(
        len(h1_seq),
        start=s36_c + 15.0 * n_ff,
        axis=n_ff,
        radial_ref=np.array([1.0, 0.0, 0.0]),
        seq=h1_seq,
    )
    for k, (_hr, h_comp, at_list) in enumerate(h1_atoms, start=len(b_res) + 1):
        b_res.append((k, h_comp, at_list))

    w16._write_raw_wave16_cif(
        out_cif,
        protein_chains=[("B", b_res)],
        ligand_chains=[("G", "GAL", motif["gal_atoms"])],
        include_a3g3f_struct_conn=False,
    )
    return out_cif


def test_exact_intact_wt_144_187_motif_and_hygiene() -> None:
    """Verify exact WT 1KJL 144–187 motif (R144 & N174 present, C173S, 0 Cys, 0 His-tag, 0 N523)."""
    motif = mg3v2.extract_1kjl_v2_motif_and_gal(include_leaving_o1=True)
    seq = motif["sequence"]
    assert len(seq) == 44
    assert seq == "RIALDFQRGNDVAFHFNPRFNENNRRVIVSNTKLDNNWGREERQ"
    assert seq == w14b.GAL3C_C173S_SEQ[31:75]
    assert seq[0] == "R"  # R144 present
    assert seq[173 - 144] == "S"  # C173S applied
    assert seq[174 - 144] == "N"  # N174 intact WT (no N174A)
    assert seq.count("C") == 0
    assert "HHHH" not in seq
    assert len(motif["gal_atoms"]) == 12
    assert motif["n_metals"] == 0
    assert motif["n_cis_pro"] == 0

    for kjl_resid, exp_aa in (
        (144, "R"),
        (158, "H"),
        (160, "N"),
        (162, "R"),
        (165, "E"),
        (174, "N"),
        (176, "K"),
        (181, "W"),
        (184, "E"),
        (186, "R"),
    ):
        assert seq[kjl_resid - 144] == exp_aa

    # Mutating N174A, dropping R144, adding Cys, or adding His-tag must fail
    with pytest.raises(ValueError):
        mg3v2.verify_v2_wt_motif_in_seq(seq.replace("SNTKL", "SATKL"), label="bad_n174a")
    with pytest.raises(ValueError):
        mg3v2.verify_v2_wt_motif_in_seq("A" + seq[1:], label="bad_no_r144")
    with pytest.raises(ValueError):
        mg3v2.verify_v2_wt_motif_in_seq(seq + "C", label="bad_cys")
    with pytest.raises(ValueError):
        mg3v2.verify_v2_wt_motif_in_seq(seq + "HHHH", label="bad_histag")


def test_stage1_packing_gate_rejects_hollow_v1_and_accepts_packed_core(tmp_path: Path) -> None:
    """Packing gate must reject thin/hollow v1-like mock and accept well-packed 3-helix core."""
    hollow_cif = _build_thin_hollow_v1_mock_cif(tmp_path / "hollow_v1_mock.cif")
    hollow_rep = mg3v2.evaluate_v2_stage1_packing(hollow_cif, chain_id="B")
    assert hollow_rep["packing_pass"] is False
    assert hollow_rep["n_backing_helices"] < 2
    assert hollow_rep["sheet_to_helix_hyd_contacts"] < 18
    assert hollow_rep["n_buried_hyd_core"] < 14

    packed_info = mg3v2._build_smoke_packed_monomer_cif(tmp_path / "packed_v2_core.cif")
    packed_rep = mg3v2.evaluate_v2_stage1_packing(packed_info["cif_path"], chain_id="B")
    assert packed_rep["packing_pass"] is True, f"Expected packed core to pass: {packed_rep}"
    assert packed_rep["n_backing_helices"] >= 2
    assert packed_rep["designed_ss_frac"] >= 0.65
    assert packed_rep["helix_frac_designed"] >= 0.55
    assert packed_rep["rg_norm"] <= 2.35
    assert packed_rep["n_buried_hyd_core"] >= 14
    assert packed_rep["hyd_core_frac"] >= 0.25
    assert packed_rep["sheet_to_helix_hyd_contacts"] >= 18
    assert packed_rep["mean_cb_neighbors_core"] >= 11.0
    assert packed_rep["exposed_hyd_patch_frac"] <= 0.12
    assert packed_rep["exit_dist_A"] >= 18.0
    assert packed_rep["exit_cos_theta"] >= 0.30

    # Stage 1 Apo Monomer evaluation (CIF + summary JSON)
    s1_pass = mg3v2.evaluate_v2_stage1_monomer(
        cand_id="packed_v2_core",
        apo_cif=packed_info["cif_path"],
        apo_summary_json={"ptm": 0.87, "mean_plddt": 90.2},
        chain_id="B",
    )
    assert s1_pass["stage1_pass"] is True

    s1_low_ptm = mg3v2.evaluate_v2_stage1_monomer(
        cand_id="packed_v2_low_ptm",
        apo_cif=packed_info["cif_path"],
        apo_summary_json={"ptm": 0.72, "mean_plddt": 90.2},
        chain_id="B",
    )
    assert s1_low_ptm["stage1_pass"] is False


def test_deterministic_mcmc_coiled_coil_monotone_and_hygiene() -> None:
    """Deterministic MCMC improves coiled-coil heptad score monotonically and preserves 0 Cys / 0 Pro."""
    monomer_prefix = mg3v2.GAL3_V2_WT_C173S_SEQ + ("KIAELIKKLAEILKKAIELLKK" * 3) + "AEAAK"
    # Suboptimal GCN4-pII start (M@a, L@e, L@g -> clear room for salt-bridge + I@a optimization)
    res1 = mg3v2.optimize_coiled_coil_mcmc(
        "GCN4-pII-31",
        monomer_plus_adapter=monomer_prefix,
        n_steps=200,
        seed=12345,
        top_k=3,
    )
    res2 = mg3v2.optimize_coiled_coil_mcmc(
        "GCN4-pII-31",
        monomer_plus_adapter=monomer_prefix,
        n_steps=200,
        seed=12345,
        top_k=3,
    )
    # Deterministic bit-for-bit reproducibility
    assert res1["best_cc_seq"] == res2["best_cc_seq"]
    assert res1["monotone_best_trace"] == res2["monotone_best_trace"]

    # Monotonic non-decreasing best-so-far trace and net improvement
    trace = res1["monotone_best_trace"]
    assert len(trace) == 201
    assert all(trace[i] >= trace[i - 1] - 1e-12 for i in range(1, len(trace)))
    assert res1["best_J_cc"] > res1["initial_J_cc"]

    # Outer b/c/f positions must remain identical to GCN4-pII-31 template
    init_cc = res1["initial_cc_seq"]
    best_cc = res1["best_cc_seq"]
    groups = mg3v2.classify_cc_heptad_positions(len(init_cc), heptad_phase=1)
    for outer_pos in groups["b"] + groups["c"] + groups["f"]:
        assert best_cc[outer_pos] == init_cc[outer_pos]

    # Every top variant must preserve 0 Cys / 0 de novo Pro / 0 sequon / 0 His-tag
    for var in res1["top_variants"]:
        full_seq = monomer_prefix + var["cc_seq"]
        assert var["cc_seq"].count("C") == 0
        assert var["cc_seq"].count("P") == 0
        assert var["hygiene"]["hygiene_ok"] is True
        mg3v2.verify_v2_wt_motif_in_seq(full_seq, label="mcmc_var")


def test_cc_dimer_switch_penalty_i_a_l_d() -> None:
    """evaluate_cc_objective() penalizes Harbury's I@a + L@d dimer switch by +1.5 per heptad."""
    # Phase=2: a=[2,9,16,23,30], d=[5,12,19,26]
    seq_c3_ii = "GEIAAIKQEIAAIKKEIAAIKWEIAAIKQEIAA"  # I@a + I@d (C3 trimer)
    # Replace d=[5,12,19,26] with L (4x I@a + L@d dimer switches)
    chars = list(seq_c3_ii)
    for di in (5, 12, 19, 26):
        chars[di] = "L"
    seq_dimer_il = "".join(chars)

    ev_ii = mg3v2.evaluate_cc_objective(seq_c3_ii, heptad_phase=2)
    ev_il = mg3v2.evaluate_cc_objective(seq_dimer_il, heptad_phase=2)
    assert ev_ii["p_dimer_bias"] == pytest.approx(0.0, abs=1e-6)
    assert ev_il["p_dimer_bias"] == pytest.approx(4 * 1.5, abs=1e-6)
    assert ev_ii["J_cc"] > ev_il["J_cc"]


def test_step_a_stalk_jsons_and_step_c_af3h_config(tmp_path: Path) -> None:
    """Step-A emits isolated 3x vs 2x stalk JSONs (bucket=256, N_MSA=1, pairedMsa='') and Step-C locks 1..L_monomer."""
    monomer_seq = mg3v2.GAL3_V2_WT_C173S_SEQ + ("EEKAIQKLQAKIEQLQKEKQKA" * 3)
    attached = mg3v2.attach_c3_stalk_and_optimize(
        cand_id="v2_unit",
        monomer_seq=monomer_seq,
        adapters=("AEAAK",),
        stalks=("CC-Tri-32",),
        n_steps=20,
        seed=42,
        top_k=1,
    )
    assert len(attached) == 1
    var = attached[0]
    assert var["cc_heptads"] == 5
    assert var["cc_len"] == 40

    step_a = mg3v2.build_v2_step_a_stalk_af3_jsons(
        cand_id=var["cand_id"],
        cc_seq=var["cc_seq"],
        out_dir=tmp_path / "step_a",
        seeds=(101, 202),
        bucket=256,
    )
    assert step_a["bucket"] == 256
    assert step_a["buckets"] == [256]
    assert step_a["n_msa"] == 1
    assert step_a["paired_msa"] == ""
    assert len(step_a["trimer_3x_jsons"]) == 2
    assert len(step_a["dimer_2x_jsons"]) == 2
    for jp in step_a["trimer_3x_jsons"]:
        payload = json.loads(Path(jp).read_text(encoding="utf-8"))
        assert len(payload["sequences"]) == 3
        for ent in payload["sequences"]:
            prot = ent["protein"]
            assert prot["pairedMsa"] == ""
            assert prot["templates"] == []
            assert prot["unpairedMsa"].count(">") == 1
    for jp in step_a["dimer_2x_jsons"]:
        payload = json.loads(Path(jp).read_text(encoding="utf-8"))
        assert len(payload["sequences"]) == 2
        for ent in payload["sequences"]:
            assert ent["protein"]["pairedMsa"] == ""
            assert ent["protein"]["unpairedMsa"].count(">") == 1

    # Native Pro position exemption (e.g. 5J0H 2L6HC3_13 loop Pro at pos 38)
    step_a_nat_pro = mg3v2.build_v2_step_a_stalk_af3_jsons(
        cand_id="nat_pro_ctl",
        cc_seq="GTKYELRRALEELEKALRELKKSLDELERSLEELEKNPSEDALVENNRLNVENNKIIVEVLRIIAEVLKINAKSD",
        out_dir=tmp_path / "step_a_nat_pro",
        seeds=(101,),
        bucket=256,
        native_pro_positions_1based=(38,),
    )
    assert len(step_a_nat_pro["trimer_3x_jsons"]) == 1
    assert len(step_a_nat_pro["dimer_2x_jsons"]) == 1

    cfg_path = tmp_path / "step_c" / "step_c.json"
    step_c = mg3v2.build_v2_step_c_af3h_config(
        cand_id=var["cand_id"],
        monomer_seq=monomer_seq,
        adapter_seq=var["adapter_seq"],
        cc_seq=var["cc_seq"],
        heptad_phase=var["heptad_phase"],
        n_mutable_heptads=2,
        out_path=cfg_path,
        seed=42,
    )
    loaded = af3h_config.load_config(cfg_path)
    l_m = len(monomer_seq)
    l_ad = len(var["adapter_seq"])
    exp_mut_len = l_ad + int(var["heptad_phase"]) + 14  # adapter + N-cap + 2 heptads
    assert loaded["mask_exclude"] == list(range(1, l_m + 1))
    assert loaded["mask_mode"] == "explicit"
    assert loaded["explicit_positions"] == list(range(l_m + 1, l_m + exp_mut_len + 1))
    assert set(loaded["mask_exclude"]) & set(loaded["explicit_positions"]) == set()
    # Verify af3_hall mask parser excludes 1..L_monomer 100% and leaves ONLY junction + first 2 heptads
    excl = af3h_mcmc._parse_mask_exclude(loaded["mask_exclude"], {"A": var["subunit_seq"]})["A"]
    assert excl == set(range(l_m))
    mut_0based = [p - 1 for p in loaded["explicit_positions"] if (p - 1) not in excl]
    assert mut_0based == list(range(l_m, l_m + exp_mut_len))


def test_stage2_homotrimer_gate_detects_splay_and_accepts_c3_bundle(tmp_path: Path) -> None:
    """Pre-MD Apo 3x Hard Gate uses stalk-scoped confidences.json [cc_start:cc_end] + polarity/register/triangle."""
    monomer_seq = mg3v2.GAL3_V2_WT_C173S_SEQ + ("KIAELIKKLAEILKKAIELLKK" * 3)
    adapter = "AEAAK"
    cc_seq, phase, _ = mg3v2.extend_coiled_coil_heptads("CC-Tri-32", target_heptads=5)
    sub_seq = monomer_seq + adapter + cc_seq
    cc_start = len(monomer_seq) + len(adapter)

    good_cif = mg3v2._build_smoke_homotrimer_cif(
        tmp_path / "good_trimer.cif",
        subunit_seq=sub_seq,
        cc_start_idx0=cc_start,
        cc_len=len(cc_seq),
    )
    good_conf = mg3v2._build_smoke_homotrimer_confidences(
        good_cif,
        cc_start_idx0=cc_start,
        cc_len=len(cc_seq),
        cc_inter_pae=1.15,
        cc_plddt=91.0,
    )
    # Deliberately low whole-chain chain_pair_iptm (0.25) to prove stalk-scoped metrics govern pass/fail
    low_whole_sum = {
        "chain_pair_iptm": [[0.9, 0.25, 0.25], [0.25, 0.9, 0.25], [0.25, 0.25, 0.9]],
        "chain_pair_pae_min": [[0.5, 14.0, 14.0], [14.0, 0.5, 14.0], [14.0, 14.0, 0.5]],
    }
    good_rep = mg3v2.evaluate_v2_stage2_homotrimer_apo(
        cand_id="good_c3",
        trimer_cif=good_cif,
        trimer_summary_json=low_whole_sum,
        trimer_confidences_json=good_conf,
        cc_start_idx0=cc_start,
        cc_len=len(cc_seq),
        heptad_phase=phase,
    )
    assert good_rep["stage2_pass"] is True, f"Expected good C3 trimer to pass: {good_rep}"
    assert good_rep["cc_ipsae_min"] >= 0.65
    assert good_rep["cc_mean_pae_max_A"] <= 5.5
    assert good_rep["cc_base_pae_max_A"] <= 6.0
    assert good_rep["cc_plddt_min"] >= 80.0
    assert good_rep["cc_parallel_dot_min"] >= 0.85
    assert good_rep["cc_register_shift_max_A"] <= 3.5
    assert good_rep["w181_triangle_asym_A"] <= 8.0
    assert good_rep["cc_helix_frac_min"] >= 0.85
    assert good_rep["tip_splay_A"] <= 3.0

    # High whole-chain ipTM (0.90) MUST still FAIL when stalk PAE / ipSAE fails
    high_whole_sum = {
        "chain_pair_iptm": [[0.95, 0.90, 0.90], [0.90, 0.95, 0.90], [0.90, 0.90, 0.95]],
    }
    bad_stalk_conf = mg3v2._build_smoke_homotrimer_confidences(
        good_cif, cc_start_idx0=cc_start, cc_len=len(cc_seq), cc_inter_pae=7.0, cc_plddt=91.0
    )
    bad_stalk_rep = mg3v2.evaluate_v2_stage2_homotrimer_apo(
        cand_id="bad_stalk_pae",
        trimer_cif=good_cif,
        trimer_summary_json=high_whole_sum,
        trimer_confidences_json=bad_stalk_conf,
        cc_start_idx0=cc_start,
        cc_len=len(cc_seq),
        heptad_phase=phase,
    )
    assert bad_stalk_rep["stage2_pass"] is False
    assert bad_stalk_rep["cc_ipsae_min"] < 0.65
    assert bad_stalk_rep["cc_mean_pae_max_A"] > 5.5

    # Frayed N-term base (first 2 heptads PAE=7.5 > 6.0) must fail
    bad_base_conf = mg3v2._build_smoke_homotrimer_confidences(
        good_cif, cc_start_idx0=cc_start, cc_len=len(cc_seq), cc_inter_pae=1.15, cc_base_pae=7.5, cc_plddt=91.0
    )
    bad_base_rep = mg3v2.evaluate_v2_stage2_homotrimer_apo(
        cand_id="bad_base_pae",
        trimer_cif=good_cif,
        trimer_summary_json=high_whole_sum,
        trimer_confidences_json=bad_base_conf,
        cc_start_idx0=cc_start,
        cc_len=len(cc_seq),
        heptad_phase=phase,
    )
    assert bad_base_rep["stage2_pass"] is False
    assert bad_base_rep["cc_base_pae_max_A"] > 6.0

    # Low stalk pLDDT (< 80.0) must fail
    low_plddt_conf = mg3v2._build_smoke_homotrimer_confidences(
        good_cif, cc_start_idx0=cc_start, cc_len=len(cc_seq), cc_inter_pae=1.15, cc_plddt=72.0
    )
    low_plddt_rep = mg3v2.evaluate_v2_stage2_homotrimer_apo(
        cand_id="low_cc_plddt",
        trimer_cif=good_cif,
        trimer_summary_json=high_whole_sum,
        trimer_confidences_json=low_plddt_conf,
        cc_start_idx0=cc_start,
        cc_len=len(cc_seq),
        heptad_phase=phase,
    )
    assert low_plddt_rep["stage2_pass"] is False
    assert low_plddt_rep["cc_plddt_min"] < 80.0

    # Anti-parallel helix flip (2-up 1-down) must fail polarity gate
    flipped_cif = mg3v2._build_smoke_homotrimer_cif(
        tmp_path / "flipped_trimer.cif",
        subunit_seq=sub_seq,
        cc_start_idx0=cc_start,
        cc_len=len(cc_seq),
        flip_chain_c=True,
    )
    flipped_rep = mg3v2.evaluate_v2_stage2_homotrimer_apo(
        cand_id="flipped_c3",
        trimer_cif=flipped_cif,
        trimer_summary_json=low_whole_sum,
        trimer_confidences_json=good_conf,
        cc_start_idx0=cc_start,
        cc_len=len(cc_seq),
        heptad_phase=phase,
    )
    assert flipped_rep["stage2_pass"] is False
    assert flipped_rep["cc_parallel_dot_min"] < 0.85

    # Heptad register slip (6.0 A shift on chain C) must fail register alignment gate
    reg_cif = mg3v2._build_smoke_homotrimer_cif(
        tmp_path / "reg_slip_trimer.cif",
        subunit_seq=sub_seq,
        cc_start_idx0=cc_start,
        cc_len=len(cc_seq),
        register_shift_c_A=6.0,
    )
    reg_rep = mg3v2.evaluate_v2_stage2_homotrimer_apo(
        cand_id="reg_slip_c3",
        trimer_cif=reg_cif,
        trimer_summary_json=low_whole_sum,
        trimer_confidences_json=good_conf,
        cc_start_idx0=cc_start,
        cc_len=len(cc_seq),
        heptad_phase=phase,
    )
    assert reg_rep["stage2_pass"] is False
    assert reg_rep["cc_register_shift_max_A"] > 3.5

    # Asymmetric W181 triangle (max_d - min_d > 8.0 A) must fail
    asym_cif = mg3v2._build_smoke_homotrimer_cif(
        tmp_path / "asym_w181_trimer.cif",
        subunit_seq=sub_seq,
        cc_start_idx0=cc_start,
        cc_len=len(cc_seq),
        asym_w181_dx_A=10.0,
    )
    asym_rep = mg3v2.evaluate_v2_stage2_homotrimer_apo(
        cand_id="asym_w181_c3",
        trimer_cif=asym_cif,
        trimer_summary_json=low_whole_sum,
        trimer_confidences_json=good_conf,
        cc_start_idx0=cc_start,
        cc_len=len(cc_seq),
        heptad_phase=phase,
    )
    assert asym_rep["stage2_pass"] is False
    assert asym_rep["w181_triangle_asym_A"] > 8.0

    # Geometrically splayed tails (R_base=6.0 -> R_tip=10.5 A) must fail even with good stalk PAE
    splayed_cif = mg3v2._build_smoke_homotrimer_cif(
        tmp_path / "geom_splayed_trimer.cif",
        subunit_seq=sub_seq,
        cc_start_idx0=cc_start,
        cc_len=len(cc_seq),
        tip_splay_offset_A=4.5,
    )
    geom_bad_rep = mg3v2.evaluate_v2_stage2_homotrimer_apo(
        cand_id="geom_splayed_c3",
        trimer_cif=splayed_cif,
        trimer_summary_json=low_whole_sum,
        trimer_confidences_json=good_conf,
        cc_start_idx0=cc_start,
        cc_len=len(cc_seq),
        heptad_phase=phase,
    )
    assert geom_bad_rep["stage2_pass"] is False
    assert geom_bad_rep["tip_splay_A"] > 3.0


def test_coiled_coil_bundle_extension_5_and_6_heptads() -> None:
    """Bundle-length extension supports 5-6 heptad stalks cleanly with 0 Cys / 0 Pro / 0 sequon."""
    monomer_seq = mg3v2.GAL3_V2_WT_C173S_SEQ + ("IEKAIQKLQAKIEQLQKEIQKA" * 3)
    v5 = mg3v2.attach_c3_stalk_and_optimize(
        cand_id="ext_test",
        monomer_seq=monomer_seq,
        adapters=("AEAAK",),
        stalks=("CC-Tri-32", "GCN4-pII-31"),
        cc_heptads=5,
        n_steps=40,
        seed=101,
        top_k=1,
    )
    v6 = mg3v2.attach_c3_stalk_and_optimize(
        cand_id="ext_test",
        monomer_seq=monomer_seq,
        adapters=("AEAAK",),
        stalks=("CC-Tri-32", "GCN4-pII-31"),
        cc_heptads=6,
        n_steps=40,
        seed=101,
        top_k=1,
    )
    assert len(v5) == 2 and len(v6) == 2
    by_base_5 = {r["base_stalk_name"]: r for r in v5}
    by_base_6 = {r["base_stalk_name"]: r for r in v6}
    assert by_base_5["CC-Tri-32"]["cc_len"] == 40
    assert by_base_6["CC-Tri-32"]["cc_len"] == 47
    assert by_base_5["GCN4-pII-31"]["cc_len"] == 38
    assert by_base_6["GCN4-pII-31"]["cc_len"] == 45
    for r in v5 + v6:
        assert r["cc_heptads"] in (5, 6)
        assert r["cc_seq"].count("C") == 0
        assert r["cc_seq"].count("P") == 0
        mg3v2.verify_v2_wt_motif_in_seq(r["subunit_seq"], label=r["cand_id"])


def test_dry_run_n8_and_pilot_n128_with_zero_n523_and_resumability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--dry-run (N=8) builds valid RFD4 configs, Colab shard manifests, passes Argon, and skips pending queue."""
    monkeypatch.setattr(
        mg3v2.w14b,
        "load_verified_s4s5_8ser_target",
        lambda full_bare_cif=None: _fake_n624_target(),
    )

    out_dry = tmp_path / "v2_dryrun"
    rep = mg3v2.run_mini_gal3_v2_pipeline(
        out_dir=out_dry,
        mode="dry-run",
        stage="all",
        seed=20261201,
    )
    assert rep["rfd3_banned"] is True
    assert rep["total_rollouts"] == 8
    assert set(rep["stage0"]["recipes"].keys()) == {"v2_cterm_3h", "v2_split_nc_3h"}
    for rid, rec in rep["stage0"]["recipes"].items():
        assert rec["n_designs"] == 4
        assert rec["generator"] == "RFD4-Proteina"
        assert Path(rec["raw_cif"]).exists()
        assert Path(rec["author_script"]).exists()
        assert Path(rec["spec_yaml"]).exists()
        assert Path(rec["cmd_json"]).exists()
        assert "rfd3" not in " ".join(rec["rfd4_cmd"]).lower()

    # Check Stage 1..3 .done markers
    for st in ("stage0", "stage1", "stage2", "stage3"):
        assert (out_dry / f".done_{st}").exists()
    assert rep["cc_heptads"] == 5
    assert rep["stage2"]["n_passed"] >= 1
    assert len(rep["stage2"]["step_a_stalk_bundles"]) >= 1
    assert len(rep["stage2"]["step_c_af3h_configs"]) >= 1
    assert rep["stage2"]["step_a_stalk_bundles"][0]["bucket"] == 256
    assert Path(rep["stage2"]["step_c_af3h_configs"][0]["config_path"]).exists()

    # Check Stage 3 Colab shard bundle (ZERO N523, ZERO His-tag, A100->L4, ZERO H100/T4/V5E1)
    s3 = rep["stage3"]
    assert s3["n_n523_jobs"] == 0
    assert s3["n_his_tag_constructs"] == 0
    assert s3["touched_live_pending_queue"] is False
    assert s3["n_total_jsons"] > 0
    for sh in s3["shards"]:
        assert sh["gpu_waterfall"] == ["A100", "L4"]
        assert "n523" not in sh["shard_id"].lower()
        qspec = json.loads(Path(sh["queue_spec_json"]).read_text(encoding="utf-8"))
        assert qspec["job_type"] == "af3_validate"
        assert qspec["gpu_waterfall"] == ["A100", "L4"]
        for jp in Path(sh["input_dir"]).glob("*.json"):
            assert "n523" not in jp.name.lower()
            payload = json.loads(jp.read_text(encoding="utf-8"))
            for seq_ent in payload["sequences"]:
                if "protein" in seq_ent:
                    pseq = seq_ent["protein"]["sequence"]
                    assert "HHHH" not in pseq
                    assert pseq.count("C") == 0

    # Verify Argon round audit accepts summary TSV
    argon_cli = REPO_ROOT / "agents" / "argon-reviewer" / "tools" / "argon_audit.py"
    p_ar = subprocess.run(
        [sys.executable, str(argon_cli), "--check-round", rep["summary_tsv"], "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_ar.returncode == 0, f"Argon audit failed:\n{p_ar.stdout}\n{p_ar.stderr}"

    # Verify resumability: re-running without --force preserves .done_stage0 timestamp
    mtime0 = (out_dry / ".done_stage0").stat().st_mtime_ns
    mg3v2.run_mini_gal3_v2_pipeline(out_dir=out_dry, mode="dry-run", stage="all", seed=20261201)
    assert (out_dry / ".done_stage0").stat().st_mtime_ns == mtime0

    # Verify --pilot builds N=128 (64 per recipe) Stage 0 configs cleanly
    out_pilot = tmp_path / "v2_pilot"
    rep_p = mg3v2.run_mini_gal3_v2_pipeline(out_dir=out_pilot, mode="pilot", stage="0", seed=20261201)
    assert rep_p["total_rollouts"] == 128
    assert rep_p["stage0"]["recipes"]["v2_cterm_3h"]["n_designs"] == 64
    assert rep_p["stage0"]["recipes"]["v2_split_nc_3h"]["n_designs"] == 64


def test_validate_v2_rfd4_cifs_mocked(tmp_path: Path) -> None:
    """Mocked RFD4 CIF validator passes exact kwargs to runner without invoking real work Python."""
    s0 = mg3v2.prepare_v2_rfd4_recipes(out_dir=tmp_path / "rfd4_val", n_per_recipe=4, batch_size=4)
    calls: list[list[str]] = []

    def fake_runner(cmd, **kwargs):
        calls.append(list(cmd))
        cmd_str = " ".join(str(c) for c in cmd)
        if "author_" in cmd_str:
            out = 'ATOMWORKS_W16_JSON={"total_atoms": 380}\n'
        elif "check_annotated_cif.py" in cmd_str:
            out = "0 error(s), 0 warning(s), 0 note(s)\n"
        elif "inspect_cif.py" in cmd_str:
            out = "INSPECT OK\n"
        else:
            out = "DATALOADER_OK 380 12\n"
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    # Point rfd4_py to an existing file (sys.executable) so exists() succeeds in offline test
    rep = mg3v2.validate_v2_rfd4_cifs(
        s0["recipes"],
        rfd4_py=Path(sys.executable),
        verify_dataloader=True,
        runner=fake_runner,
    )
    assert set(rep.keys()) == {"v2_cterm_3h", "v2_split_nc_3h"}
    assert len(calls) == 8  # 2 recipes x (author + check + inspect + dataloader)
    for rid, rinfo in rep.items():
        assert rinfo["checker"]["strict_zero_warnings"] is True
        assert rinfo["dataloader_ok"] is True
