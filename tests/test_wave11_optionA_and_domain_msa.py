"""CPU-only unit tests for Wave 11 Option A (W11-14/W11-15/CH-pi), Option C (Stage C0/C1 + domain-insertion MSA), and Natural Glyco AF3 Bench."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "hallucination"))
sys.path.insert(0, str(REPO_ROOT / "glyco_binders" / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

from af3_hall import predictor, proposals, scoring, structure  # noqa: E402
from af3_hall.config import build_states_from_config, load_config  # noqa: E402
import run_natural_glyco_af3_bench as nat_bench  # noqa: E402
import run_wave11_optionA_chpi as optA  # noqa: E402
import run_wave11_optionC_colab as optC  # noqa: E402
from test_af3_glyco_hall import _write_full_stereo_glyco_cif  # noqa: E402


def test_w11_14_ch_pi_all_sugars_decoupled_from_subepitope(tmp_path: Path) -> None:
    """W11-14: count_ch_pi_contacts decoupled from explicit_sub via ch_pi_target_chains=None (scores all sugars)."""
    cif_p = tmp_path / "w11_14_chpi.cif"
    _write_full_stereo_glyco_cif(cif_p, include_trp_ch_pi=True)
    # In _write_full_stereo_glyco_cif, TRP B:1 stacks ~4.0 A above sugar F (not C/D/E)
    cx = structure.load_structure(cif_p, target_chain="A", binder_chain="B")
    assert structure.count_ch_pi_contacts(cx, min_dist=3.2, dist_cutoff=4.6, trp_tyr_only=True, target_glycan_chains=None) == 1
    assert structure.count_ch_pi_contacts(cx, min_dist=3.2, dist_cutoff=4.6, trp_tyr_only=True, target_glycan_chains=["C"]) == 0

    n_a = cx.all_chains["A"].n_res
    n_b = cx.all_chains["B"].n_res
    gly_ids = list(cx.glycan_chains.keys())
    tok_chains = ["A"] * n_a + ["B"] * n_b + [g for g in gly_ids for _ in range(len(cx.glycan_chains[g].xyz))]
    n_tok = len(tok_chains)
    pae = np.full((n_tok, n_tok), 5.0, dtype=np.float64)
    n_ch = 2 + len(gly_ids)
    cp = [[0.5] * n_ch for _ in range(n_ch)]
    pred = predictor.AF3Prediction(
        state_name="glyco",
        cif_path=cif_p,
        summary={"iptm": 0.6, "ptm": 0.7, "chain_iptm": [0.6] * n_ch, "chain_pair_iptm": cp},
        confidences={"pae": pae.tolist(), "token_chain_ids": tok_chains, "atom_plddts": [90.0] * n_tok},
        complex_coords=cx,
        pae=pae,
        token_chain_ids=tok_chains,
        token_coords=None,
        iptm_binder=0.6,
    )
    state_spec = {
        "name": "glyco",
        "chains": [
            {"type": "protein", "id": "A", "mutable": False},
            {"type": "protein", "id": "B", "mutable": True},
            {"type": "glycan", "anchor_res_1based": 2},
        ],
    }

    # Even if glycan_sub_epitope_chains=["C"] excludes sugar F, ch_pi_target_chains=None MUST score F!
    cfg_decoupled = load_config(
        None,
        [
            "losses=glyco_delta",
            "glycan_sub_epitope_chains=['C']",
            "ch_pi_trp_tyr_only=True",
            "ch_pi_min_dist=3.2",
            "ch_pi_max_dist=4.6",
            "w_ch_pi=0.40",
            "ch_pi_cap=3",
        ],
    )
    cfg_decoupled["ch_pi_target_chains"] = None
    st_dec = scoring.evaluate_multistate([state_spec], {"glyco": pred}, None, None, cfg_decoupled)
    assert st_dec["ch_pi_contacts"] == 1

    # Explicit ch_pi_target_chains=["C"] restricts CH-pi to C (0 hits) and lowers J by exact w_ch_pi=0.40!
    cfg_restricted = dict(cfg_decoupled, ch_pi_target_chains=["C"])
    st_res = scoring.evaluate_multistate([state_spec], {"glyco": pred}, None, None, cfg_restricted)
    assert st_res["ch_pi_contacts"] == 0
    assert st_dec["J"] - st_res["J"] == pytest.approx(0.40, abs=1e-6)

    # glycan_sub_epitope_chains=None auto-tracks contacted sugars <= 5.0 A and still scores CH-pi == 1
    cfg_auto = dict(cfg_decoupled, glycan_sub_epitope_chains=None, ch_pi_target_chains=None)
    st_auto = scoring.evaluate_multistate([state_spec], {"glyco": pred}, None, None, cfg_auto)
    assert st_auto["ch_pi_contacts"] == 1


def test_carb_aa_bias_and_w_max_count_cap() -> None:
    """Verify _CARB_AA_BIAS W=+2.8/Y=+2.0 and hard w_max_count=4 cap in carb_blosum & propose_mutant."""
    assert proposals._CARB_AA_BIAS["W"] == pytest.approx(2.8)
    assert proposals._CARB_AA_BIAS["Y"] == pytest.approx(2.0)

    cands = ["A", "D", "E", "W", "Y"]
    logits = np.zeros(len(cands), dtype=np.float64)

    # With 3 Trp (< 4), W has the highest weight (+2.8)
    seq_3w = list("WWW" + "A" * 47)
    probs_3w = proposals._apply_carb_bias_and_wf_cap(logits, cands, seq_3w, wf_cap_frac=0.50, w_max_count=4)
    assert probs_3w[cands.index("W")] > probs_3w[cands.index("Y")] > probs_3w[cands.index("A")]

    # With 4 Trp (== w_max_count), W probability MUST be strictly 0.0 even when wf_cap_frac is loose!
    seq_4w = list("WWWW" + "A" * 46)
    probs_4w = proposals._apply_carb_bias_and_wf_cap(logits, cands, seq_4w, wf_cap_frac=0.50, w_max_count=4)
    assert probs_4w[cands.index("W")] == 0.0
    assert probs_4w[cands.index("Y")] > 0.0

    # Verify sample_residue never exceeds w_max_count=4 across 150 draws
    rng = np.random.default_rng(42)
    for _ in range(150):
        aa = proposals.sample_residue(
            rng, list(seq_4w), 10, method="carb_blosum", blosum_temp=1.5, wf_cap_frac=0.50, w_max_count=4
        )
        assert aa != "W"

    # Verify propose_mutant respects w_max_count=4, wf_cap_frac=0.08, and 0/0/0 hygiene
    res = proposals.propose_mutant(
        rng, "".join(seq_4w), list(range(10, 40)), n_mut=3, method="carb_blosum",
        blosum_temp=1.5, wf_cap_frac=0.08, w_max_count=4, exclude_aa="CP", forbid_sequon=True,
    )
    assert res["seq"].count("W") <= 4
    assert proposals.cp_count(res["seq"]) == 0 and proposals.sequon_count(res["seq"]) == 0


def test_w11_15_core_contacted_stereo_ok_vs_peripheral_anomer_flip(tmp_path: Path) -> None:
    """W11-15 + W11-32: uncontacted peripheral tip N:GAL flip stays core_contacted_stereo_ok=1 & stereo_hard_fail=False; contacted flip hard-fails."""
    base_cif = tmp_path / "w11_15_base.cif"
    _write_full_stereo_glyco_cif(base_cif, include_trp_ch_pi=True)
    cx_base = structure.load_structure(base_cif)
    base_lines = base_cif.read_text(encoding="utf-8").splitlines()

    # Flip ONLY peripheral tip N:GAL (relabeling MAN F -> GAL N so exp_sign=+1 vs alpha geometry) with binder > 20 A away
    periph_lines = [
        ln.replace(" MAN F ", " GAL N ")
        for ln in base_lines
        if not ln.startswith("ATOM ") or " B " not in ln
    ] + ["ATOM 950 C CA ALA B 1 40.000 40.000 40.000 1"]
    periph_cif = tmp_path / "w11_15_periph.cif"
    periph_cif.write_text("\n".join(periph_lines) + "\n", encoding="utf-8")
    ev_strict = structure.evaluate_glyco_stereo(
        structure.load_structure(periph_cif), anchor_res_1based=2, expected_n_sugars=4, raw_af3_mode=False
    )
    assert ev_strict["core_contacted_stereo_ok"] == 1
    assert ev_strict["stereo_hard_fail"] is False
    assert ev_strict["all_sugars_anomer_ok"] == 0
    assert ev_strict["peripheral_anomer_flips"] == 1
    assert ev_strict["peripheral_anomer_flip_chains"] == ["N"]
    assert ev_strict["glyco_stereo_ok"] == 0  # backward-compatible strict flag

    # Move binder atom within 3.5 A of flipped tip N:GAL -> contacted flip MUST fail core_contacted_stereo_ok AND stereo_hard_fail!
    f_c1 = cx_base.glycan_chains["F"]._atom_coord(0, "C1")
    contact_lines = list(periph_lines) + [
        f"ATOM 951 C CB ALA B 2 {f_c1[0] + 3.2:.3f} {f_c1[1]:.3f} {f_c1[2]:.3f} 1"
    ]
    contact_cif = tmp_path / "w11_15_contact.cif"
    contact_cif.write_text("\n".join(contact_lines) + "\n", encoding="utf-8")
    ev_contact = structure.evaluate_glyco_stereo(
        structure.load_structure(contact_cif), anchor_res_1based=2, expected_n_sugars=4, raw_af3_mode=False
    )
    assert ev_contact["core_contacted_stereo_ok"] == 0
    assert ev_contact["stereo_hard_fail"] is True
    assert any(r.startswith("anomer_flip:N:GAL:") for r in ev_contact["stereo_hard_fail_reasons"])
    assert ev_contact["all_sugars_anomer_ok"] == 0

    # Strict mode clash22 > 0 (2.05 A) MUST fail core_contacted_stereo_ok!
    clash_lines = [
        ln for ln in base_lines if not ln.startswith("ATOM ") or " B " not in ln
    ] + [f"ATOM 952 C CB ALA B 2 {f_c1[0] + 2.05:.3f} {f_c1[1]:.3f} {f_c1[2]:.3f} 1"]
    clash_cif = tmp_path / "w11_15_clash.cif"
    clash_cif.write_text("\n".join(clash_lines) + "\n", encoding="utf-8")
    ev_clash = structure.evaluate_glyco_stereo(
        structure.load_structure(clash_cif), anchor_res_1based=2, expected_n_sugars=4, raw_af3_mode=False
    )
    assert ev_clash["binder_sugar_clash_22a"] >= 1
    assert ev_clash["core_contacted_stereo_ok"] == 0


def test_w11_32_core_stem_anomer_flip_hard_veto_and_peripheral_exempt(tmp_path: Path) -> None:
    """W11-32: core-stem F:BMA chiral inversion triggers stereo_hard_fail=True (J=-1e6), while uncontacted N:GAL > 4.5 A does not."""
    base_cif = tmp_path / "w11_32_base.cif"
    _write_full_stereo_glyco_cif(base_cif, include_trp_ch_pi=True)
    base_lines = base_cif.read_text(encoding="utf-8").splitlines()

    # (1) Core-stem F:BMA inversion (MAN -> BMA on alpha geometry gives sv ~ -0.70), even with binder > 20 A away!
    f_bma_lines = [
        ln.replace(" MAN F ", " BMA F ")
        for ln in base_lines
        if not ln.startswith("ATOM ") or " B " not in ln
    ] + ["ATOM 950 C CA ALA B 1 40.000 40.000 40.000 1"]
    f_bma_cif = tmp_path / "w11_32_core_f_bma_flip.cif"
    f_bma_cif.write_text("\n".join(f_bma_lines) + "\n", encoding="utf-8")
    ev_core = structure.evaluate_glyco_stereo(
        structure.load_structure(f_bma_cif), anchor_res_1based=2, expected_n_sugars=4, raw_af3_mode=True
    )
    assert ev_core["stereo_hard_fail"] is True
    assert ev_core["core_contacted_stereo_ok"] == 0
    assert ev_core["glyco_stereo_ok"] == 0
    assert any(r.startswith("anomer_flip:F:BMA:-") for r in ev_core["stereo_hard_fail_reasons"])

    cfg_hard = load_config(None, ["hard_reject_stereo_hack=True", "glyco_hard_fail_loss=1000000.0"])
    j_vetoed = scoring.compute_objective_J(
        0.85, 0.90, 0.05, 0.05, 8, 0.70, cfg_hard, stereo_hard_fail=ev_core["stereo_hard_fail"]
    )
    assert j_vetoed == pytest.approx(-1e6)

    # (2) Uncontacted peripheral tip N:GAL (> 4.5 A away) flip does NOT trigger stereo_hard_fail=True!
    n_gal_lines = [
        ln.replace(" MAN F ", " GAL N ")
        for ln in base_lines
        if not ln.startswith("ATOM ") or " B " not in ln
    ] + ["ATOM 950 C CA ALA B 1 40.000 40.000 40.000 1"]
    n_gal_cif = tmp_path / "w11_32_periph_n_gal_flip.cif"
    n_gal_cif.write_text("\n".join(n_gal_lines) + "\n", encoding="utf-8")
    ev_periph = structure.evaluate_glyco_stereo(
        structure.load_structure(n_gal_cif), anchor_res_1based=2, expected_n_sugars=4, raw_af3_mode=True
    )
    assert ev_periph["stereo_hard_fail"] is False
    assert ev_periph["stereo_hard_fail_reasons"] == []
    assert ev_periph["core_contacted_stereo_ok"] == 1
    assert ev_periph["glyco_stereo_ok"] == 1
    assert ev_periph["peripheral_anomer_flips"] == 1
    assert ev_periph["peripheral_anomer_flip_chains"] == ["N"]

    # (3) _combine_two_seed_eval propagates stereo_hard_fail if EITHER seed hard-fails!
    from af3_hall import mcmc as mcmc_mod
    comb, _ = mcmc_mod._combine_two_seed_eval(
        {"loss": -2.0, "J": 2.0, "glycan_iptm": 0.7, "stereo_hard_fail": False},
        {},
        {"loss": 1e6, "J": -1e6, "glycan_iptm": 0.8, "stereo_hard_fail": True},
        {},
        101,
        201,
    )
    assert comb["stereo_hard_fail"] is True
    assert comb["J"] == pytest.approx(-1e6)


def test_build_domain_insertion_msa_fields_exact_a3m_alignment() -> None:
    """Verify build_domain_insertion_msa_fields splits Gal3C A3M cleanly at cut_index k with '-'*len(insert)."""
    host_seq = "ACDEFGHIKL"  # len 10
    insert_seq = "GGGGMMMMGGGG"  # len 12 (L1 + M2 + L2)
    cut = 4  # ACDE | FGHIKL
    host_a3m = (
        ">query_gal3c\n"
        "ACDEFGHIKL\n"
        ">hom1_with_ins\n"
        "ACaaDEbbFGHccIKL\n"
        ">hom2_with_gaps\n"
        "A--EFG--KL\n"
    )
    insert_a3m = (
        ">ins_query\n"
        "GGGGMMMMGGGG\n"
        ">ins_hom1\n"
        "GGGGAAAA-GGG\n"
    )
    unp, par, tpl = predictor.build_domain_insertion_msa_fields(
        host_a3m, host_seq, cut_index=cut, insert_seq=insert_seq, insert_a3m=insert_a3m
    )
    assert par == "" and tpl == []
    recs = predictor.parse_a3m(unp)
    assert len(recs) == 4
    expected_fusion = "ACDE" + insert_seq + "FGHIKL"
    assert recs[0][1] == expected_fusion
    # Homolog 1: lowercase 'aa' before cut, 'bb' immediately after col 4 (before 'F'), then '-'*12 right at col 4!
    h1 = recs[1][1]
    h1_match = "".join(c for c in h1 if not c.islower())
    assert len(h1_match) == len(expected_fusion)
    assert h1_match == "ACDE" + ("-" * 12) + "FGHIKL"
    assert "aa" in h1 and "bb" in h1 and "cc" in h1
    # Homolog 2: gaps preserved exactly around the 12-dash insertion
    h2 = recs[2][1]
    assert h2 == "A--E" + ("-" * 12) + "FG--KL"
    # Insert homolog padded with '-'*4 on left and '-'*6 on right
    assert recs[3][1] == ("-" * 4) + "GGGGAAAA-GGG" + ("-" * 6)


def test_optionA_optionC_and_natural_bench_dry_checks(tmp_path: Path) -> None:
    """Verify --dry-check passes cleanly for Option A, Option C Stage C1, and Natural Glyco AF3 Bench."""
    # 1) Option A dry-check
    trajs_a = optA.build_optiona_trajectories(run_root=tmp_path / "optA_run")
    rep_a = optA.run_dry_check(trajs_a)
    assert rep_a["status"] == "OPTIONA_CHPI_DRY_CHECK_PASS"
    assert rep_a["n_trajectories"] == 2 and rep_a["total_max_steps"] == 180
    assert rep_a["optionA_chpi_params"]["ch_pi_target_chains"] is None
    assert rep_a["optionA_chpi_params"]["w_ch_pi"] == pytest.approx(0.40)
    assert rep_a["optionA_chpi_params"]["w_max_count"] == 4

    # 2) Option C Stage C1 dry-check (uses generated Stage C0 manifest & 2-track RFD4 annotated CIFs)
    class _ArgsC:
        colab_bin = optC.DEFAULT_COLAB_BIN
        stage_c0_dir = optC.DEFAULT_STAGE_C0_DIR
        full_bare_cif = optC.DEFAULT_FULL_BARE_CIF
        out_dir = tmp_path / "optC_out"
        n_di = 48
        n_comp = 64
        track = "both"
        seed = 20261129

    rep_c = optC.run_dry_check(_ArgsC())
    assert rep_c["status"] == "OPTIONC_COLAB_DRY_CHECK_PASS"
    assert rep_c["colab_cli_v080_verified"] is True
    assert rep_c["rfd4_annotated_cif_verified"] is True
    assert rep_c["pred_s4_range_verified"] == [549, 632]
    assert rep_c["zero_af3_bin_verified"] is True and rep_c["zero_drivemount_verified"] is True
    assert rep_c["bundle"]["cut_scar_gate_pass"] is True
    assert rep_c["bundle"]["mitigated_n_buried_hyd"] == 0

    # 3) Natural Glyco AF3 Bench dry-check (3U4E, 4FQC non-covalent + sym mate, 3SGK, 3SGJ)
    rep_nat = nat_bench.run_dry_check(xray_dir=nat_bench.DEFAULT_XRAY_DIR)
    assert rep_nat["status"] == "NATURAL_GLYCO_AF3_BENCH_DRY_CHECK_PASS"
    assert rep_nat["n_targets"] == 4
    by_id = {t["pdb_id"]: t for t in rep_nat["targets"]}
    assert by_id["4FQC"]["n_bonds"] == 9
    assert by_id["3U4E"]["n_bonds"] == 13
    assert by_id["3SGK"]["n_bonds"] == 26
    assert by_id["3SGJ"]["n_bonds"] == 23
    assert all(t["xray_cif_found"] for t in rep_nat["targets"])


def test_optionC_four_argon_blockers_and_two_track_colab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicitly test all 4 Argon Gate B fixes + Platinum's 2-Track Colab C1 Architecture (DI + Composite)."""
    import colab_optionC_m2_worker as worker  # noqa: E402

    # 1) RFD4-Proteina v0.0.3 annotated CIF schema parity vs colab/inputs/m2_sushi345_crop.cif
    ref_cif = REPO_ROOT / "colab" / "inputs" / "m2_sushi345_crop.cif"
    di_cif = optC.DEFAULT_STAGE_C0_DIR / "optionC_s4s5_549_726_a3g3f_m1.cif"
    comp_cif = optC.DEFAULT_STAGE_C0_DIR / "optionC_comp_s4s5_549_726_a3g3f.cif"

    def _atom_site_cols(p: Path) -> list[str]:
        return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip().startswith("_atom_site.")]

    ref_cols = _atom_site_cols(ref_cif)
    assert len(ref_cols) == 29
    assert _atom_site_cols(di_cif) == ref_cols
    assert _atom_site_cols(comp_cif) == ref_cols

    # 2) Zero Chain B collision with frozen M1: Chain B has ONLY de novo placeholder; M1 is on Chain Z (DI) or absent (Composite)
    di_lines = di_cif.read_text(encoding="utf-8").splitlines()
    comp_lines = comp_cif.read_text(encoding="utf-8").splitlines()
    assert not any(ln.startswith("ATOM ") and ln.split()[5] == "B" for ln in di_lines)
    assert not any(ln.startswith("ATOM ") and ln.split()[5] == "B" for ln in comp_lines)
    assert sum(1 for ln in di_lines if ln.startswith("HETATM X UNK . 70-95 B 2 1")) == 1
    assert sum(1 for ln in comp_lines if ln.startswith("HETATM X UNK . 105-130 B 2 1")) == 1
    assert any(ln.startswith("ATOM ") and ln.split()[5] == "Z" for ln in di_lines)
    assert not any(ln.startswith("ATOM ") and ln.split()[5] == "Z" for ln in comp_lines)
    assert sum(1 for ln in di_lines if ln.startswith("covale covale")) == 12
    assert sum(1 for ln in comp_lines if ln.startswith("covale covale")) == 12

    # 3) colab CLI v0.8.0 flags: `new`, `ssh -i <pubkey> -s <sess> -- bash -lc`, `stop` (ZERO `start`/`exec`)
    cfg_p = Path("/tmp/colab_cfg_unit.json")
    c_new = optC.build_colab_provision_cmd(optC.DEFAULT_COLAB_BIN, cfg_p, "sess1", "L4")
    c_ssh = optC.build_colab_ssh_cmd(optC.DEFAULT_COLAB_BIN, cfg_p, "sess1", "echo hi", pubkey=Path("/tmp/id.pub"))
    c_stop = optC.build_colab_stop_cmd(optC.DEFAULT_COLAB_BIN, cfg_p, "sess1")
    assert c_new[:6] == [str(optC.DEFAULT_COLAB_BIN), "--auth=oauth2", "--config", str(cfg_p), "new", "-s"]
    assert "start" not in c_new
    assert c_ssh[4:9] == ["ssh", "-i", "/tmp/id.pub", "-s", "sess1"] and c_ssh[9:12] == ["--", "bash", "-lc"]
    assert "exec" not in c_ssh
    assert c_stop[4:7] == ["stop", "-s", "sess1"]

    # 4) Track C1-Composite uses LigandMPNN --ligand_mpnn_use_atom_context 1; Track C1-DI uses SolubleMPNN
    cmd_di = worker.build_mpnn_cmd("di", mpnn_py="mpnn_py", pdb_path="di.pdb", out_folder="out_di", binder_len=80, seed=11)
    cmd_comp = worker.build_mpnn_cmd("composite", mpnn_py="mpnn_py", pdb_path="c.pdb", out_folder="out_c", binder_len=115, seed=22)
    assert "--model_type" in cmd_di and cmd_di[cmd_di.index("--model_type") + 1] == "soluble_mpnn"
    assert "--ligand_mpnn_use_atom_context" not in cmd_di
    assert "--model_type" in cmd_comp and cmd_comp[cmd_comp.index("--model_type") + 1] == "ligand_mpnn"
    assert cmd_comp[cmd_comp.index("--ligand_mpnn_use_atom_context") + 1] == "1"
    assert "--omit_AA" in cmd_di and cmd_di[cmd_di.index("--omit_AA") + 1] == "CP"
    assert "--omit_AA" in cmd_comp and cmd_comp[cmd_comp.index("--omit_AA") + 1] == "CP"

    # 5) pred_s4_range=(549, 632) steric clash call & post-pull post_process_colab_results execution
    seen_ranges: list[tuple[int, int] | None] = []
    orig_fb = structure.compute_full_bare_steric_clashes

    def _spy_fb(*a: Any, **kw: Any) -> dict[str, Any]:
        seen_ranges.append(kw.get("pred_s4_range"))
        return orig_fb(*a, **kw)

    monkeypatch.setattr(structure, "compute_full_bare_steric_clashes", _spy_fb)

    # Build a synthetic downloaded Colab raw_out dir with 1 DI CIF and 1 Composite CIF (Chain A 549..726 + Chain B synthetic)
    raw_dir = tmp_path / "raw_colab_out"
    (raw_dir / "backbones_di").mkdir(parents=True)
    (raw_dir / "backbones_composite").mkdir(parents=True)

    # Create minimal realistic CIF from di_cif replacing B placeholder with 75-aa Chain B placed cleanly away from clashes
    base_atoms = [ln for ln in di_lines if ln.startswith(("ATOM ", "HETATM ")) and not ln.startswith("HETATM X UNK")]
    header_lines = [
        "data_mock_gen", "loop_",
        "_atom_site.group_PDB", "_atom_site.type_symbol", "_atom_site.label_atom_id", "_atom_site.label_alt_id",
        "_atom_site.label_comp_id", "_atom_site.label_asym_id", "_atom_site.label_entity_id", "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code", "_atom_site.auth_seq_id", "_atom_site.auth_comp_id", "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id", "_atom_site.id", "_atom_site.B_iso_or_equiv", "_atom_site.occupancy",
        "_atom_site.pdbx_formal_charge", "_atom_site.annotation_expsegmin_1_residue", "_atom_site.annotation_expsegmax_1_residue",
        "_atom_site.condition_sequence_1_residue", "_atom_site.condition_index_1_residue", "_atom_site.condition_hotspot_1_atom",
        "_atom_site.condition_index-group_1_token", "_atom_site.condition_CoordinateGroup_1_atom", "_atom_site.atom_array_index",
        "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z", "_atom_site.pdbx_PDB_model_num",
    ]
    b_di_lines = [
        f"ATOM C  CA   . ALA  B 2 {i:<4d} . {i:<4d} ALA  B CA   {5000+i:<5d} 90.00 1.0 ? -1 -1 ALA True False 1 1 {5000+i:<5d} {60.0 + 0.5*i:.3f} 60.000 60.000 1"
        for i in range(1, 76)
    ]
    b_comp_lines = [
        f"ATOM C  CA   . ALA  B 2 {i:<4d} . {i:<4d} ALA  B CA   {6000+i:<5d} 90.00 1.0 ? -1 -1 ALA True False 1 1 {6000+i:<5d} {60.0 + 0.5*i:.3f} 65.000 60.000 1"
        for i in range(1, 111)
    ]
    (raw_dir / "backbones_di" / "optc_di_001.cif").write_text("\n".join(header_lines + base_atoms + b_di_lines) + "\n", encoding="utf-8")
    (raw_dir / "backbones_composite" / "optc_comp_001.cif").write_text("\n".join(header_lines + base_atoms + b_comp_lines) + "\n", encoding="utf-8")
    (raw_dir / "optionC_worker_designs.json").write_text(
        json.dumps(
            {
                "designs": [
                    {"design_id": "optc_di_001_m01", "track": "di", "bb_cif_rel": "backbones_di/optc_di_001.cif", "sequence": "ADEFGHIKLM" * 7 + "ADEFG", "apo_plddt": 91.0, "apo_ca_rmsd": 0.7},
                    {"design_id": "optc_comp_001_m01", "track": "composite", "bb_cif_rel": "backbones_composite/optc_comp_001.cif", "sequence": "WDEFGHIKLM" * 11, "apo_plddt": 90.0, "apo_ca_rmsd": 0.8},
                ]
            }
        ),
        encoding="utf-8",
    )

    out_ranked = tmp_path / "ranked_out"
    res = optC.post_process_colab_results(raw_dir, optC.DEFAULT_FULL_BARE_CIF, out_ranked)
    assert res["n_raw_designs"] == 2
    assert seen_ranges == [(549, 632), (549, 632)]
    assert (out_ranked / "optionC_stageC1_ranked.json").exists()
    assert (out_ranked / "optionC_stageC1_ranked.tsv").exists()

