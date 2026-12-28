"""CPU-only unit tests for Wave 12 Track 4: Deep-Polar-DE (Rosetta polar glycan energy + directional BUNS_gly_OH)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "hallucination"))
sys.path.insert(0, str(REPO_ROOT / "glyco_binders" / "scripts"))

import run_wave12_track4_deep_polar_de as t4  # noqa: E402
from af3_hall import mcmc, polar_energy, predictor, scoring, structure  # noqa: E402
from af3_hall.config import load_config  # noqa: E402


def _write_buried_sugar_oh_cif(path: Path, *, include_hbond_partner: bool, include_prot_saltbridge: bool = False) -> None:
    """Write minimal CIF where sugar C:O3 is buried (< 5 A^2 SASA) by a hydrophobic shell around +x/+y/-y/+z/-z,
    and optionally forms a directional H-bond (C3-O3...OD1 = 2.85 A, 180 deg) to binder ASP.OD1.
    """
    lines = [
        "data_buns_test",
        "loop_",
        "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol", "_atom_site.label_atom_id",
        "_atom_site.label_comp_id", "_atom_site.auth_asym_id", "_atom_site.auth_seq_id",
        "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z", "_atom_site.pdbx_PDB_model_num",
        # Target Chain A far away (plus optional ASP-ARG salt bridge to Binder B!)
        "ATOM 1 C CA ALA A 1 30.000 0.000 0.000 1",
    ]
    aid = 2
    if include_prot_saltbridge:
        # Target ARG A 2 NH1 sits 2.8 A from Binder ASP B 99 OD1 (strictly binder<->protein salt bridge!)
        lines.append(f"ATOM {aid} N NH1 ARG A 2 25.000 0.000 0.000 1")
        aid += 1
        lines.append(f"ATOM {aid} O OD1 ASP B 99 27.800 0.000 0.000 1")
        aid += 1

    # Sugar C: C3 at (-1.42, 0, 0), O3 at (0, 0, 0) -> C3-O3 vector points along +x
    lines.append(f"HETATM {aid} C C3 GAL C 1 -1.420 0.000 0.000 1")
    aid += 1
    lines.append(f"HETATM {aid} O O3 GAL C 1 0.000 0.000 0.000 1")
    aid += 1

    # Hydrophobic binder carbon cage completely burying O3 (SASA_holo < 5 A^2) without H-bonding to O3
    cage_pts = [
        (0.0, 3.3, 0.0), (0.0, -3.3, 0.0), (0.0, 0.0, 3.3), (0.0, 0.0, -3.3),
        (2.4, 2.3, 0.0), (2.4, -2.3, 0.0), (2.4, 0.0, 2.3), (2.4, 0.0, -2.3),
        (-2.2, 2.5, 0.0), (-2.2, -2.5, 0.0), (-2.2, 0.0, 2.5), (-2.2, 0.0, -2.5),
        (3.4, 0.0, 0.0) if not include_hbond_partner else (5.0, 0.0, 0.0),
    ]
    for r_i, (x, y, z) in enumerate(cage_pts, start=1):
        lines.append(f"ATOM {aid} C CB VAL B {r_i} {x:.3f} {y:.3f} {z:.3f} 1")
        aid += 1

    if include_hbond_partner:
        # Binder ASP.OD1 at (+2.85, 0, 0) -> dist=2.85 A (<=3.2), angle C3(-1.42)-O3(0)-OD1(+2.85) = 180 deg (>=120 deg)!
        lines.append(f"ATOM {aid} O OD1 ASP B 50 2.850 0.000 0.000 1")
        aid += 1

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_buns_gly_oh_zero_with_directional_hbond_vs_nonzero_on_ablation(tmp_path: Path) -> None:
    """(b) BUNS_gly_OH == 0 when buried sugar -OH has directional H-bond (2.85 A, 180 deg), >= 1 on H-bond ablation!"""
    cif_sat = tmp_path / "buns_sat.cif"
    _write_buried_sugar_oh_cif(cif_sat, include_hbond_partner=True)
    cx_sat = structure.load_structure(cif_sat, target_chain="A", binder_chain="B")
    res_sat = polar_energy.count_buns_gly_oh(cx_sat)
    assert res_sat["n_buried_polar_gly"] == 1
    assert res_sat["n_buns_gly_oh"] == 0
    assert res_sat["n_satisfied_buried_polar_gly"] == 1

    # Ablate H-bond partner while preserving hydrophobic burial cage -> buried unsatisfied -OH >= 1!
    cif_unsat = tmp_path / "buns_unsat.cif"
    _write_buried_sugar_oh_cif(cif_unsat, include_hbond_partner=False)
    cx_unsat = structure.load_structure(cif_unsat, target_chain="A", binder_chain="B")
    res_unsat = polar_energy.count_buns_gly_oh(cx_unsat)
    assert res_unsat["n_buried_polar_gly"] == 1
    assert res_unsat["n_buns_gly_oh"] == 1
    assert res_unsat["buns_details"][0]["atom"] == "O3"
    assert res_unsat["buns_details"][0]["sasa_holo"] < 5.0


def test_polar_energy_strict_isolation_from_protein_salt_bridge_and_fail_loud_on_zero(tmp_path: Path) -> None:
    """(c) Binder<->Target protein salt bridge NEVER enters bg.pdb or changes delta_e_polar_gly; zero-sugar engine fails loud!"""
    cif_no_sb = tmp_path / "no_sb.cif"
    cif_with_sb = tmp_path / "with_sb.cif"
    _write_buried_sugar_oh_cif(cif_no_sb, include_hbond_partner=True, include_prot_saltbridge=False)
    _write_buried_sugar_oh_cif(cif_with_sb, include_hbond_partner=True, include_prot_saltbridge=True)

    seen_chain_sets: list[set[str]] = []

    def _deterministic_scorer(bg_p: Path, b_p: Path, g_p: Path) -> dict[str, dict[str, float]]:
        bg_txt = bg_p.read_text(encoding="utf-8")
        # Target Chain A MUST be completely absent from bg.pdb, b.pdb, g.pdb!
        chains_in_bg = {ln[21] for ln in bg_txt.splitlines() if ln.startswith(("ATOM  ", "HETATM"))}
        seen_chain_sets.append(chains_in_bg)
        assert "A" not in chains_in_bg, f"Target Chain A leaked into bg.pdb: {chains_in_bg}"
        # Score depends strictly on binder-glycan H-bond count in bg_p (immune to protein salt bridge on Chain A!)
        return {
            "bg_0001": {"total_score": -15.0, "hbond_sc": -4.0, "hbond_bb_sc": -1.5, "fa_elec": -10.5, "fa_rep": 3.5, "fa_atr": -30.0, "fa_sol": 20.0},
            "b_0001": {"total_score": -5.0, "hbond_sc": -1.0, "hbond_bb_sc": -0.5, "fa_elec": -3.5, "fa_rep": 1.0, "fa_atr": -10.0, "fa_sol": 8.0},
            "g_0001": {"total_score": 12.0, "hbond_sc": -0.5, "hbond_bb_sc": 0.0, "fa_elec": -1.0, "fa_rep": 0.5, "fa_atr": -5.0, "fa_sol": 4.0},
        }

    r1 = polar_energy.compute_glycan_polar_interface_energy(cif_no_sb, scorer_fn=_deterministic_scorer)
    r2 = polar_energy.compute_glycan_polar_interface_energy(cif_with_sb, scorer_fn=_deterministic_scorer)
    assert r1["delta_e_polar_gly"] == pytest.approx(-9.5)  # (-4-(-1)-(-0.5)) + (-1.5-(-0.5)-0) + (-10.5-(-3.5)-(-1.0)) = -9.5
    assert r1["delta_e_polar_gly"] == pytest.approx(r2["delta_e_polar_gly"])
    assert r1["fa_rep_if_gly"] == pytest.approx(2.0)
    assert all("A" not in cs for cs in seen_chain_sets)

    # Fail-loud when scorer drops sugars (g_0001 all 0.0)
    def _zero_sugar_scorer(bg_p: Path, b_p: Path, g_p: Path) -> dict[str, dict[str, float]]:
        return {
            "bg_0001": {"total_score": -5.0, "fa_elec": -3.5, "fa_atr": -10.0},
            "b_0001": {"total_score": -5.0, "fa_elec": -3.5, "fa_atr": -10.0},
            "g_0001": {"total_score": 0.0, "fa_elec": 0.0, "fa_atr": 0.0},
        }

    with pytest.raises(RuntimeError, match="returned 0.0"):
        polar_energy.compute_glycan_polar_interface_energy(cif_no_sb, scorer_fn=_zero_sugar_scorer)


def test_deep_polar_de_objective_formula_and_legacy_zero_regression() -> None:
    """(d) Legacy deep_polar_de_enabled=False has 0 regression; True applies exact physics reward/penalty formula."""
    cfg_legacy = load_config(None)
    assert cfg_legacy["deep_polar_de_enabled"] is False
    j_leg_0 = scoring.compute_objective_J(0.5, 0.7, 0.1, 0.1, 4, 0.5, cfg_legacy)
    j_leg_1 = scoring.compute_objective_J(
        0.5, 0.7, 0.1, 0.1, 4, 0.5, cfg_legacy,
        delta_e_polar_gly=-24.0, fa_rep_if_gly=10.0, n_buns_gly_oh=5, bsa_prot_A2=650.0,
    )
    assert j_leg_0 == pytest.approx(j_leg_1, abs=1e-12)

    cfg_t4 = load_config(None, ["deep_polar_de_enabled=True"])
    # Raw-AF3 calibrated fa_rep brake: free=40.0, scale=50.0, cap=0.60
    # W11-51: bsa_prot_anchor (+0.40) requires BOTH glycan_contacts_45 >= 8 AND full_bare_clash_atoms == 0
    j_t4 = scoring.compute_objective_J(
        0.5, 0.7, 0.1, 0.1, 4, 0.5, cfg_t4,
        glycan_contacts_45=10,
        full_bare_clash_atoms=0,
        delta_e_polar_gly=-18.0,  # -(-18)/12 = +1.5 -> +0.80 * 1.5 = +1.20
        fa_rep_if_gly=59.431,     # 0.15 * (59.431 - 40.0) / 50.0 = 0.058293
        n_buns_gly_oh=2,          # -0.25 * 2 = -0.50
        bsa_prot_A2=650.0,        # inside [450, 850] & c45>=8 & fb==0 -> +0.40
    )
    j_t4_base = scoring.compute_objective_J(
        0.5, 0.7, 0.1, 0.1, 4, 0.5, cfg_legacy,
        glycan_contacts_45=10,
        full_bare_clash_atoms=0,
    )
    expected_rep_pen = 0.15 * (59.431 - 40.0) / 50.0
    assert 0.0 < expected_rep_pen <= 0.60
    expected_delta = 1.20 - expected_rep_pen - 0.50 + 0.40
    assert j_t4 - j_t4_base == pytest.approx(expected_delta, abs=1e-9)
    assert j_t4 - j_t4_base > 1.0  # Strong net positive polar gradient preserved on raw AF3 pose!

    # W11-51 anti-cut-scar gate: bsa_prot_anchor MUST be 0.0 when c45 < 8 OR full_bare_clash_atoms > 0!
    j_low_c45_bsa = scoring.compute_objective_J(
        0.5, 0.7, 0.1, 0.1, 4, 0.5, cfg_t4,
        glycan_contacts_45=7, full_bare_clash_atoms=0, bsa_prot_A2=650.0,
    )
    j_low_c45_nobs = scoring.compute_objective_J(
        0.5, 0.7, 0.1, 0.1, 4, 0.5, cfg_t4,
        glycan_contacts_45=7, full_bare_clash_atoms=0, bsa_prot_A2=0.0,
    )
    assert j_low_c45_bsa == pytest.approx(j_low_c45_nobs, abs=1e-12)

    j_clash_bsa = scoring.compute_objective_J(
        0.5, 0.7, 0.1, 0.1, 4, 0.5, cfg_t4,
        glycan_contacts_45=12, full_bare_clash_atoms=1, bsa_prot_A2=650.0,
    )
    j_clash_nobs = scoring.compute_objective_J(
        0.5, 0.7, 0.1, 0.1, 4, 0.5, cfg_t4,
        glycan_contacts_45=12, full_bare_clash_atoms=1, bsa_prot_A2=0.0,
    )
    assert j_clash_bsa == pytest.approx(j_clash_nobs, abs=1e-12)

    # Extreme raw AF3 clash (fa_rep=5000) is strictly bounded at cap=0.60 (never explodes to -8.6!)
    j_rep_cap = scoring.compute_objective_J(0.5, 0.7, 0.1, 0.1, 4, 0.5, cfg_t4, fa_rep_if_gly=5000.0, bsa_prot_A2=0.0)
    assert j_leg_0 - j_rep_cap == pytest.approx(0.60, abs=1e-9)

    # Clamping check: delta_e_polar_gly=-100 clamps at +2.0; +20 clamps at -0.5
    j_hi = scoring.compute_objective_J(0.5, 0.7, 0.1, 0.1, 4, 0.5, cfg_t4, delta_e_polar_gly=-100.0, bsa_prot_A2=0.0)
    j_lo = scoring.compute_objective_J(0.5, 0.7, 0.1, 0.1, 4, 0.5, cfg_t4, delta_e_polar_gly=+20.0, bsa_prot_A2=0.0)
    assert j_hi - j_leg_0 == pytest.approx(0.80 * 2.0, abs=1e-9)
    assert j_lo - j_leg_0 == pytest.approx(0.80 * -0.5, abs=1e-9)

    # Verify Track 4 slot config hygiene, W11-51 refinement T, preflight defaults & Gap #2/#3 weights
    slot_cfg = t4.build_track4_slot_config("T4C_A2_step26")
    assert float(slot_cfg["w_protein_iptm_pen"]) == 0.0
    assert float(slot_cfg["w_buried_unsat_oh"]) == 0.0
    assert float(slot_cfg["fa_rep_if_gly_free"]) == 40.0
    assert float(slot_cfg["fa_rep_if_gly_scale"]) == 50.0
    assert float(slot_cfg["fa_rep_if_gly_cap"]) == 0.60
    assert float(slot_cfg["w_buns_prot_pocket"]) == 0.15
    assert bool(slot_cfg["include_apo"]) is True
    assert float(slot_cfg["w_apo_holo_pocket_sc_rmsd"]) == 0.45
    assert float(slot_cfg["apo_holo_pocket_sc_rmsd_max"]) == 1.0
    assert float(slot_cfg["T_init"]) == pytest.approx(0.06)
    assert float(slot_cfg["T_final"]) == pytest.approx(0.02)
    assert float(slot_cfg["half_life"]) == pytest.approx(45.0)
    assert mcmc._resolve_t_final(slot_cfg) == pytest.approx(0.02)
    assert int(slot_cfg["preflight_step0_min_c45"]) == 5
    assert int(slot_cfg["preflight_step0_max_full_bare"]) == 0
    assert int(slot_cfg["bsa_prot_anchor_min_c45"]) == 8
    assert int(cfg_legacy["preflight_step0_min_c45"]) == 0
    assert cfg_legacy["preflight_step0_max_full_bare"] is None

    # Verify compute_objective_J exact Gap #2 and Gap #3 penalties vs legacy 0.0 defaults
    assert float(cfg_legacy["w_buns_prot_pocket"]) == 0.0
    assert float(cfg_legacy["w_apo_holo_pocket_sc_rmsd"]) == 0.0
    j_t4_gaps = scoring.compute_objective_J(
        0.5, 0.7, 0.1, 0.1, 4, 0.5, slot_cfg,
        delta_e_polar_gly=-18.0,
        fa_rep_if_gly=59.431,
        n_buns_gly_oh=2,
        n_buns_prot_pocket=3,
        bsa_prot_A2=650.0,
        apo_evaluated=True,
        apo_plddt=0.90,
        apo_ptm=0.80,
        apo_vs_holo_ca_rmsd=0.8,
        apo_holo_pocket_sc_rmsd_A=2.4,  # max(0, 2.4 - 1.0) = 1.4 -> -0.45 * 1.4 = -0.63
    )
    j_t4_zero_gaps = scoring.compute_objective_J(
        0.5, 0.7, 0.1, 0.1, 4, 0.5, slot_cfg,
        delta_e_polar_gly=-18.0,
        fa_rep_if_gly=59.431,
        n_buns_gly_oh=2,
        n_buns_prot_pocket=0,
        bsa_prot_A2=650.0,
        apo_evaluated=True,
        apo_plddt=0.90,
        apo_ptm=0.80,
        apo_vs_holo_ca_rmsd=0.8,
        apo_holo_pocket_sc_rmsd_A=0.8,  # <= 1.0 -> 0 penalty
    )
    assert j_t4_zero_gaps - j_t4_gaps == pytest.approx(0.15 * 3 + 0.45 * 1.4, abs=1e-9)


def test_real_a2_step26_rosetta_if_on_work_and_track4_dry_check() -> None:
    """(a)+(d) 4 bound-verified diverse seeds on cut-scar-free Sushi 4-5 (549..726) + unbound behind --allow-unbound-seeds."""
    expected_bound = [
        "T4C_A2_step26",
        "T4D_A2_step20",
        "T4E_T1_v2_rescued",
        "T4F_T2_seed2_beta",
    ]
    assert list(t4.TRACK4_SEEDS.keys()) == expected_bound + ["T4A_comp029_m02", "T4B_comp025_rd02"]
    assert t4.resolve_track4_slots(None, allow_unbound_seeds=False) == expected_bound
    assert t4.resolve_track4_slots(None, allow_unbound_seeds=True) == expected_bound + [
        "T4A_comp029_m02",
        "T4B_comp025_rd02",
    ]
    with pytest.raises(ValueError, match="--allow-unbound-seeds"):
        t4.resolve_track4_slots(["T4A_comp029_m02"], allow_unbound_seeds=False)

    # Default --dry-check (all 4 bound-verified diverse seeds; 0 fold-class bans)
    args_default = argparse.Namespace(
        slots=None,
        allow_unbound_seeds=False,
        base_config=t4.DEFAULT_BASE_CONFIG,
        run_dir=Path("/tmp/w12_t4_dry_def"),
        rosetta_bin=t4.DEFAULT_ROSETTA_BIN,
        full_bare_cif=t4.DEFAULT_LOCAL_FULL_BARE_CIF,
        max_steps=250,
        min_steps=0,
        plateau_patience=45,
    )
    rep_def = t4.run_dry_check(args_default)
    assert rep_def["status"] == "WAVE12_TRACK4_DEEP_POLAR_DRY_CHECK_PASS"
    assert [s["slot_id"] for s in rep_def["slots"]] == expected_bound
    assert [s["fold_class"] for s in rep_def["slots"]] == ["alpha_beta", "alpha_beta", "high_hb", "all_beta"]
    assert all(s["hygiene_000"] == "0/0/0" and s["af3_tokens"] <= 512 for s in rep_def["slots"])
    assert Path(rep_def["target_fasta"]).name == "sushi4_5_549_726_8ser_mature.fasta"
    assert Path(rep_def["target_msa_json"]).name == "sushi4_5_549_726_8ser_unpaired_msa.json"
    assert rep_def["buckets"] == [256, 384, 512]
    assert rep_def["target_crop_range"] == [549, 726]
    assert rep_def["full_bare_s4_range"] == [549, 614]
    assert rep_def["full_bare_pred_s4_range"] == [1, 66]
    assert rep_def["sushi4_res_range"] == [1, 66]
    assert rep_def["w5_rmsd_core"] == 0.0
    assert rep_def["full_bare_s4_ca_count"] == 66
    assert rep_def["cut_scar_preflight"]["checked"] is True
    assert rep_def["cut_scar_preflight"]["target_len"] == 178
    assert rep_def["cut_scar_preflight"]["unmitigated_n_newly_buried_hyd"] == 0
    assert rep_def["cut_scar_preflight"]["msa_checked"] is True
    assert rep_def["temperature_schedule"] == {"T_init": 0.06, "T_final": 0.02, "half_life": 45.0}
    assert rep_def["preflight_step0"] == {"min_c45": 5, "max_full_bare": 0}
    assert rep_def["marginal_gain_plateau"] == {
        "max_zero_improve_steps": 8,
        "min_improvements_for_plateau": 5,
        "plateau_improve_window": 5,
        "plateau_marginal_gain": 0.035,
        "plateau_min_distinct_seeds": 2,
        "plateau_tail_patience": 6,
        "max_no_improve_steps": 18,
        "seed_rotate_interval": 12,
    }

    # Explicit --allow-unbound-seeds includes optional unbound seeds while keeping T4C_A2_step26 as Slot #1
    args = argparse.Namespace(
        slots=None,
        allow_unbound_seeds=True,
        base_config=t4.DEFAULT_BASE_CONFIG,
        run_dir=Path("/tmp/w12_t4_dry"),
        rosetta_bin=t4.DEFAULT_ROSETTA_BIN,
        full_bare_cif=t4.DEFAULT_LOCAL_FULL_BARE_CIF,
        max_steps=250,
        min_steps=0,
        plateau_patience=45,
    )
    rep = t4.run_dry_check(args)
    assert rep["status"] == "WAVE12_TRACK4_DEEP_POLAR_DRY_CHECK_PASS"
    assert rep["n_slots"] == 6
    assert rep["slots"][0]["slot_id"] == "T4C_A2_step26"
    assert all(s["hygiene_000"] == "0/0/0" and s["interface_dist"] == 8.0 for s in rep["slots"])
    assert rep["polar_weights"]["w_buns_prot_pocket"] == 0.15
    assert rep["polar_weights"]["w_apo_holo_pocket_sc_rmsd"] == 0.45
    assert rep["polar_weights"]["apo_holo_pocket_sc_rmsd_max"] == 1.0
    assert rep["polar_weights"]["bsa_prot_anchor_min_c45"] == 8

    # Real Rosetta non-zero verification when executed on work host
    real_a2_cif = Path("<DATA_ROOT>/pd/runs/wave11_optionA_final_val/part1_sushi4/A2_step26/s101/glyco/a2_step26_s101_glyco_model_tmol_relaxed.cif")
    if t4.DEFAULT_ROSETTA_BIN.exists() and real_a2_cif.exists():
        res = polar_energy.compute_glycan_polar_interface_energy(real_a2_cif)
        assert res["delta_e_polar_gly"] < -5.0
        assert res["n_glycan_chains"] == 12


def _write_cif_records(path: Path, records: list[tuple[str, str, str, str, str, int, float, float, float]]) -> None:
    lines = [
        "data_gap_test",
        "loop_",
        "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol", "_atom_site.label_atom_id",
        "_atom_site.label_comp_id", "_atom_site.auth_asym_id", "_atom_site.auth_seq_id",
        "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z", "_atom_site.pdbx_PDB_model_num",
    ]
    for aid, (grp, el, an, rn, cid, rid, x, y, z) in enumerate(records, start=1):
        lines.append(f"{grp} {aid} {el} {an} {rn} {cid} {rid} {x:.4f} {y:.4f} {z:.4f} 1")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_count_buns_prot_pocket_chemistry_angle_and_speed(tmp_path: Path) -> None:
    """Gap #2: buried pocket protein N/O (bb+sc <= 5A) enforces SASA < 5 A^2, dist <= 3.2 A, donor/acceptor chemistry, and angle >= 120 deg."""
    from af3_hall.solubility import VDW, atom_sasa

    def _build_pocket_case(
        fname: str,
        *,
        pocket_res: tuple[str, str, tuple[float, float, float]],  # (resname, atom_name, parent_c_xyz)
        partner_atom: tuple[str, str, str, str, float, float, float] | None,  # (grp, resname, an, chain, x, y, z)
    ) -> structure.ComplexCoords:
        rn_p, an_p, (cx_p, cy_p, cz_p) = pocket_res
        recs: list[tuple[str, str, str, str, str, int, float, float, float]] = [
            ("ATOM", "C", "CA", "ALA", "A", 1, 30.0, 0.0, 0.0),
            # Sugar GAL C 1 at (-2.0..-3.5), O3 at (-2.0, 3.0, 0.0) so pocket residue at (2.85, 0, 0) is <= 5.0 A from C:C1 at (-1.2, 0, 0)
            ("HETATM", "C", "C1", "GAL", "C", 1, -1.20, 0.00, 0.00),
            ("HETATM", "C", "C2", "GAL", "C", 1, -1.80, 1.30, 0.00),
            # Buried pocket polar atom at (2.85, 0.0, 0.0) + covalent parent C/CG
            ("ATOM", "C", "CG", rn_p, "B", 50, cx_p, cy_p, cz_p),
            ("ATOM", an_p[0], an_p, rn_p, "B", 50, 2.85, 0.00, 0.00),
        ]
        # Cage burying (2.85, 0, 0) to SASA_holo < 5 A^2 without touching (-2.0..0) partner slot
        cage = [
            (2.85, 3.2, 0.0), (2.85, -3.2, 0.0), (2.85, 0.0, 3.2), (2.85, 0.0, -3.2),
            (5.5, 2.2, 0.0), (5.5, -2.2, 0.0), (5.5, 0.0, 2.2), (5.5, 0.0, -2.2),
            (0.4, 2.4, 0.0), (0.4, -2.4, 0.0), (0.4, 0.0, 2.4), (0.4, 0.0, -2.4),
            (6.0, 0.0, 0.0),
        ]
        for k, (x, y, z) in enumerate(cage, start=1):
            recs.append(("ATOM", "C", "CB", "VAL", "B", k, x, y, z))
        if partner_atom is not None:
            grp, p_rn, p_an, p_cid, px, py, pz = partner_atom
            recs.append((grp, p_an[0], p_an, p_rn, p_cid, 2, px, py, pz))
        p = tmp_path / fname
        _write_cif_records(p, recs)
        return structure.load_structure(p, target_chain="A", binder_chain="B")

    # 1) Satisfied: ASP OD1 (acceptor) at (2.85,0,0), CG at (4.25,0,0) + SER A:2.OG (donor/acceptor) at (0,0,0) -> 2.85 A, 180 deg!
    cx_sat = _build_pocket_case(
        "prot_sat.cif",
        pocket_res=("ASP", "OD1", (4.25, 0.0, 0.0)),
        partner_atom=("ATOM", "SER", "OG", "A", 0.0, 0.0, 0.0),
    )
    r_sat = polar_energy.count_buns_prot_pocket(cx_sat)
    assert r_sat["n_buried_polar_prot_pocket"] == 1
    assert r_sat["n_buns_prot_pocket"] == 0

    # Verify _subset_atom_sasa equals full atom_sasa bit-for-bit
    all_xyz = np.vstack([ch.xyz for ch in cx_sat.all_chains.values()])
    all_rad = np.concatenate([np.asarray([VDW.get(e, 1.70) for e in ch.elements]) for ch in cx_sat.all_chains.values()])
    full_sasa = atom_sasa(all_xyz, all_rad)
    sub_sasa = polar_energy._subset_atom_sasa(all_xyz, all_rad, [3, 4])
    assert sub_sasa == pytest.approx(full_sasa[[3, 4]], abs=1e-10)

    # 2) Bad H-bond angle (~90 deg < 120 deg): move parent CG to (2.85, 1.40, 0.0) -> BUNS == 1!
    cx_bad_ang = _build_pocket_case(
        "prot_bad_ang.cif",
        pocket_res=("ASP", "OD1", (2.85, 1.40, 0.0)),
        partner_atom=("ATOM", "SER", "OG", "A", 0.0, 0.0, 0.0),
    )
    r_bad_ang = polar_energy.count_buns_prot_pocket(cx_bad_ang)
    assert r_bad_ang["n_buried_polar_prot_pocket"] == 1
    assert r_bad_ang["n_buns_prot_pocket"] == 1

    # 3) Donor/acceptor chemistry mismatch: donor-only ASN ND2 facing donor-only LYS NZ at 2.85 A, 180 deg -> BUNS == 1!
    cx_bad_chem = _build_pocket_case(
        "prot_bad_chem.cif",
        pocket_res=("ASN", "ND2", (4.25, 0.0, 0.0)),
        partner_atom=("ATOM", "LYS", "NZ", "A", 0.0, 0.0, 0.0),
    )
    r_bad_chem = polar_energy.count_buns_prot_pocket(cx_bad_chem)
    assert r_bad_chem["n_buried_polar_prot_pocket"] == 1
    assert r_bad_chem["n_buns_prot_pocket"] == 1

    # 4) Backbone NH (2 covalent parents C_prev + CA -> bisector angle >= 120) satisfied by glycan O3 vs unsatisfied on ablation!
    bb_base = [
        ("ATOM", "C", "CA", "ALA", "A", 1, 30.0, 0.0, 0.0),
        ("HETATM", "C", "C1", "GAL", "C", 1, -1.20, 0.00, 0.00),
        ("ATOM", "C", "C", "ALA", "B", 49, 3.60, 1.15, 0.00),   # C_prev bonded to B:50 N (d~1.37)
        ("ATOM", "C", "CA", "VAL", "B", 50, 3.60, -1.25, 0.00), # CA bonded to B:50 N (d~1.46)
        ("ATOM", "N", "N", "VAL", "B", 50, 2.85, 0.00, 0.00),   # bisector points along -x toward (0,0,0)!
    ]
    cage_bb = [
        ("ATOM", "C", "CB", "LEU", "B", k, x, y, z)
        for k, (x, y, z) in enumerate([
            (2.85, 3.3, 0.0), (2.85, -3.3, 0.0), (2.85, 0.0, 3.2), (2.85, 0.0, -3.2),
            (5.5, 2.2, 0.0), (5.5, -2.2, 0.0), (5.5, 0.0, 2.2), (5.5, 0.0, -2.2),
            (0.4, 2.4, 0.0), (0.4, -2.4, 0.0), (0.4, 0.0, 2.4), (0.4, 0.0, -2.4),
            (6.0, 0.0, 0.0),
        ], start=1)
    ]
    p_bb_sat = tmp_path / "bb_sat.cif"
    _write_cif_records(p_bb_sat, bb_base + cage_bb + [("HETATM", "O", "O3", "GAL", "C", 1, 0.0, 0.0, 0.0)])
    assert polar_energy.count_buns_prot_pocket(structure.load_structure(p_bb_sat))["n_buns_prot_pocket"] == 0

    p_bb_unsat = tmp_path / "bb_unsat.cif"
    _write_cif_records(p_bb_unsat, bb_base + cage_bb)
    assert polar_energy.count_buns_prot_pocket(structure.load_structure(p_bb_unsat))["n_buns_prot_pocket"] == 1

    # 5) Speed guard (< 50 ms) on full 370-residue A2_step26 complex if present locally
    local_a2 = REPO_ROOT / "glyco_binders/results/wave11_optionA_final_val/part1_sushi4/A2_step26/s101/glyco/a2_step26_s101_glyco_model.cif"
    if local_a2.exists():
        import time
        cx_real = structure.load_structure(local_a2, target_chain="A", binder_chain="B")
        t_start = time.perf_counter()
        res_real = polar_energy.count_buns_prot_pocket(cx_real)
        dt_ms = (time.perf_counter() - t_start) * 1000.0
        assert dt_ms < 50.0
        assert res_real["n_pocket_polar_atoms"] > 0


def test_apo_vs_holo_pocket_sc_rmsd_symmetry_flip_and_evaluate_multistate(tmp_path: Path) -> None:
    """Gap #3: 180-deg ASP/GLU/PHE/TYR/ARG symmetric flips give ~0.0 A; rotamer flips give > 2.0 A & penalize J."""

    # Build a rigid 8-residue binder (res 1..8) + 1 sugar GAL C:1 near res 1..6 (<= 5 A), res 7=VAL (excluded nonpolar), res 8=ASP (> 10 A distal)
    def _build_holo_and_apo_records(
        *,
        flip_sym_sidechains: bool = False,
        rotamer_flip_tyr_asp: bool = False,
        rigid_rot_trans: bool = True,
    ) -> tuple[list[tuple[str, str, str, str, str, int, float, float, float]], list[tuple[str, str, str, str, str, int, float, float, float]]]:
        # Holo Target A (far) + Sugar C around y=0, z=0, x=0..25
        holo_recs: list[tuple[str, str, str, str, str, int, float, float, float]] = [
            ("ATOM", "C", "CA", "ALA", "A", 1, 80.0, 0.0, 0.0),
            ("HETATM", "C", "C1", "GAL", "C", 1, 10.0, 0.0, 0.0),
        ]
        # Build binder residues 1..8 on Chain B (holo) and Chain A (apo)
        res_defs = [
            (1, "ASP", 0.0, 0.0, 2.5, [("CB", 0.0, 0.0, 3.9), ("CG", 0.0, 0.0, 5.4), ("OD1", 0.0, 1.1, 6.1), ("OD2", 0.0, -1.1, 6.1)]),
            (2, "GLU", 4.0, 0.0, 2.5, [("CB", 4.0, 0.0, 3.9), ("CG", 4.0, 0.0, 5.4), ("CD", 4.0, 0.0, 6.9), ("OE1", 4.0, 1.1, 7.6), ("OE2", 4.0, -1.1, 7.6)]),
            (3, "PHE", 8.0, 0.0, 2.5, [("CB", 8.0, 0.0, 3.9), ("CG", 8.0, 0.0, 5.4), ("CD1", 8.0, 1.2, 6.1), ("CD2", 8.0, -1.2, 6.1), ("CE1", 8.0, 1.2, 7.5), ("CE2", 8.0, -1.2, 7.5), ("CZ", 8.0, 0.0, 8.2)]),
            (4, "TYR", 12.0, 0.0, 2.5, [("CB", 12.0, 0.0, 3.9), ("CG", 12.0, 0.0, 5.4), ("CD1", 12.0, 1.2, 6.1), ("CD2", 12.0, -1.2, 6.1), ("CE1", 12.0, 1.2, 7.5), ("CE2", 12.0, -1.2, 7.5), ("CZ", 12.0, 0.0, 8.2), ("OH", 12.0, 0.0, 9.6)]),
            (5, "ARG", 16.0, 0.0, 2.5, [("CB", 16.0, 0.0, 3.9), ("NH1", 16.0, 1.1, 6.0), ("NH2", 16.0, -1.1, 6.0)]),
            (6, "SER", 20.0, 0.0, 2.5, [("CB", 20.0, 0.0, 3.9), ("OG", 20.0, 0.5, 5.2)]),
            (7, "VAL", 10.0, 2.0, 2.5, [("CB", 10.0, 2.0, 3.9)]),   # hydrophobic within 5 A -> MUST be excluded from pocket polar/arom count!
            (8, "ASP", 60.0, 0.0, 2.5, [("CB", 60.0, 0.0, 3.9), ("CG", 60.0, 0.0, 5.4), ("OD1", 60.0, 1.1, 6.1), ("OD2", 60.0, -1.1, 6.1)]), # distal > 5 A -> excluded!
        ]
        # Bring res 1..6 within <= 5.0 A of sugar GAL C:1 by putting a GAL atom near each of 1..6 (0..20 along x at y=0, z=0)
        for sx in (0.0, 4.0, 8.0, 12.0, 16.0, 20.0):
            holo_recs.append(("HETATM", "C", "C2", "GAL", "C", 1, sx, 0.0, 0.0))

        # 3D rotation (90 deg around Z) + translation to test CA Kabsch alignment on apo
        rot_m = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64) if rigid_rot_trans else np.eye(3)
        trans_v = np.array([15.0, -7.0, 4.0], dtype=np.float64) if rigid_rot_trans else np.zeros(3)

        def _xform(pt: tuple[float, float, float]) -> tuple[float, float, float]:
            v = np.asarray(pt, dtype=np.float64) @ rot_m.T + trans_v
            return (float(v[0]), float(v[1]), float(v[2]))

        apo_recs: list[tuple[str, str, str, str, str, int, float, float, float]] = []
        swap_pairs = {
            "ASP": {"OD1": "OD2", "OD2": "OD1"},
            "GLU": {"OE1": "OE2", "OE2": "OE1"},
            "PHE": {"CD1": "CD2", "CD2": "CD1", "CE1": "CE2", "CE2": "CE1"},
            "TYR": {"CD1": "CD2", "CD2": "CD1", "CE1": "CE2", "CE2": "CE1"},
            "ARG": {"NH1": "NH2", "NH2": "NH1"},
        }
        for rid, rname, cax, cay, caz, sc_atoms in res_defs:
            for an, px, py, pz in [("N", cax - 1.0, cay, caz), ("CA", cax, cay, caz), ("C", cax + 1.0, cay, caz)]:
                holo_recs.append(("ATOM", an[0], an, rname, "B", rid, px, py, pz))
                ax, ay, az = _xform((px, py, pz))
                apo_recs.append(("ATOM", an[0], an, rname, "A", rid, ax, ay, az))
            # Sidechain coords for holo
            sc_map = {an: (px, py, pz) for an, px, py, pz in sc_atoms}
            for an, (px, py, pz) in sc_map.items():
                holo_recs.append(("ATOM", an[0], an, rname, "B", rid, px, py, pz))
            # Sidechain coords for apo
            for an, (px, py, pz) in sc_map.items():
                src_an = swap_pairs.get(rname, {}).get(an, an) if flip_sym_sidechains else an
                apx, apy, apz = sc_map[src_an]
                if rotamer_flip_tyr_asp and rname in ("TYR", "ASP") and an != "CB":
                    # Genuine rotamer flip: reflect z relative to CA (z=2.5 -> moves sidechain > 4 A!)
                    apz = 2.5 - (apz - 2.5)
                tx, ty, tz = _xform((apx, apy, apz))
                apo_recs.append(("ATOM", an[0], an, rname, "A", rid, tx, ty, tz))
        return holo_recs, apo_recs

    # Case A: Rigid 90-deg rotation + 180-deg symmetric flips on ALL 5 symmetric residues -> RMSD ~ 0.0 A, n_pocket_res == 6
    h_recs, a_sym_recs = _build_holo_and_apo_records(flip_sym_sidechains=True, rotamer_flip_tyr_asp=False)
    h_cif, a_sym_cif = tmp_path / "holo_sym.cif", tmp_path / "apo_sym.cif"
    _write_cif_records(h_cif, h_recs)
    _write_cif_records(a_sym_cif, a_sym_recs)
    cx_h = structure.load_structure(h_cif, target_chain="A", binder_chain="B")
    cx_a_sym = structure.load_structure(a_sym_cif, target_chain="A", binder_chain="A")
    rmsd_sym, n_res_sym = structure.compute_apo_vs_holo_pocket_sc_rmsd(cx_a_sym, cx_h, apo_chain="A", holo_chain="B")
    assert n_res_sym == 6  # ASP, GLU, PHE, TYR, ARG, SER (excludes VAL and distal ASP)
    assert rmsd_sym == pytest.approx(0.0, abs=1e-4)

    # Case B: Genuine sidechain rotamer flip on TYR + ASP -> RMSD > 2.0 A!
    _, a_rot_recs = _build_holo_and_apo_records(flip_sym_sidechains=False, rotamer_flip_tyr_asp=True)
    a_rot_cif = tmp_path / "apo_rot.cif"
    _write_cif_records(a_rot_cif, a_rot_recs)
    cx_a_rot = structure.load_structure(a_rot_cif, target_chain="A", binder_chain="A")
    rmsd_rot, n_res_rot = structure.compute_apo_vs_holo_pocket_sc_rmsd(cx_a_rot, cx_h, apo_chain="A", holo_chain="B")
    assert n_res_rot == 6
    assert rmsd_rot > 2.0

    # Case C: End-to-end evaluate_multistate (zero Rosetta, zero mocks) records n_buns_prot_pocket, apo_holo_pocket_sc_rmsd_A, n_apo_holo_pocket_res
    cfg_t4 = t4.build_track4_slot_config("T4A_comp029_m02")
    cfg_t4["w_polar_gly_energy"] = 0.0  # pure-Python mode (zero Rosetta binary needed, identical to Colab)
    cfg_t4["w_apo_solubility"] = 0.0    # isolate apo_holo_pocket_sc_rmsd penalty cleanly
    cfg_t4["apo_holo_pocket_sc_rmsd_max"] = 1.0
    cfg_t4["w_apo_holo_pocket_sc_rmsd"] = 0.45
    cfg_t4["w_buns_prot_pocket"] = 0.15

    n_h = len(cx_h.target.resids) + len(cx_h.binder.resids) + sum(c.n_res for c in cx_h.glycan_chains.values())
    n_a = len(cx_a_sym.binder.resids)

    def _fake_pred(cx_obj: structure.ComplexCoords, n_tok: int, cif_p: Path, is_apo: bool = False) -> predictor.AF3Prediction:
        if is_apo:
            t_cids = ["A"] * len(cx_obj.binder.resids)
        else:
            n_g_atoms = sum(len(ch.xyz) for ch in cx_obj.glycan_chains.values())
            t_cids = ["A"] * len(cx_obj.target.resids) + ["B"] * len(cx_obj.binder.resids) + ["C"] * n_g_atoms
        atom_cids: list[str] = []
        for cid, ch in cx_obj.all_chains.items():
            atom_cids.extend([cid] * len(ch.xyz))
        n_atoms = len(atom_cids)
        pae = np.zeros((len(t_cids), len(t_cids)), dtype=np.float64)
        atom_plddts = [90.0] * n_atoms
        pair_mat = [[0.85]] if is_apo else [[0.85, 0.45, 0.10], [0.45, 0.85, 0.40], [0.10, 0.40, 0.85]]
        return predictor.AF3Prediction(
            state_name="apo" if is_apo else "glyco",
            cif_path=cif_p,
            summary={"ptm": 0.85, "iptm": 0.45, "chain_pair_iptm": pair_mat, "ranking_score": 0.8},
            confidences={
                "pae": pae,
                "atom_plddts": atom_plddts,
                "atom_chain_ids": atom_cids,
                "token_chain_ids": t_cids,
            },
            complex_coords=cx_obj,
            pae=pae,
            token_chain_ids=t_cids,
            token_coords=None,
            iptm_binder=0.45,
        )

    state_specs = [
        {"name": "glyco", "weight": 1.0, "chains": [{"type": "protein", "id": "A", "mutable": False}, {"type": "protein", "id": "B", "mutable": True}, {"type": "glycan", "anchor_chain": "A", "anchor_res_1based": 1, "glycoform": "A1G0F"}]},
        {"name": "apo", "weight": 0.0, "is_apo": True, "chains": [{"type": "protein", "id": "A", "mutable": True, "protomer": "B"}]},
    ]
    ev_sym = scoring.evaluate_multistate(
        state_specs,
        {"glyco": _fake_pred(cx_h, n_h, h_cif), "apo": _fake_pred(cx_a_sym, n_a, a_sym_cif, is_apo=True)},
        None,
        None,
        cfg_t4,
    )
    ev_rot = scoring.evaluate_multistate(
        state_specs,
        {"glyco": _fake_pred(cx_h, n_h, h_cif), "apo": _fake_pred(cx_a_rot, n_a, a_rot_cif, is_apo=True)},
        None,
        None,
        cfg_t4,
    )
    assert ev_sym["apo_holo_pocket_sc_rmsd_A"] == pytest.approx(0.0, abs=1e-4)
    assert ev_sym["n_apo_holo_pocket_res"] == 6
    assert "n_buns_prot_pocket" in ev_sym
    assert ev_rot["apo_holo_pocket_sc_rmsd_A"] == pytest.approx(rmsd_rot, abs=1e-4)
    assert ev_rot["n_apo_holo_pocket_res"] == 6
    assert ev_sym["J"] - ev_rot["J"] == pytest.approx(0.45 * (rmsd_rot - 1.0), abs=1e-6)

    # Case D: End-to-end evaluate_multistate applies -0.15 * n_buns_prot_pocket and mcmc logs all Gap #2/#3 keys
    from af3_hall import mcmc
    for k in ("n_buns_prot_pocket", "apo_holo_pocket_sc_rmsd_A", "n_apo_holo_pocket_res"):
        assert k in mcmc._EXTRA_LOG_KEYS

    p_sat = tmp_path / "case_d_sat.cif"
    p_bad = tmp_path / "case_d_bad.cif"
    base_d = [
        ("ATOM", "C", "CA", "ALA", "A", 1, 30.0, 0.0, 0.0),
        ("HETATM", "C", "C1", "GAL", "C", 1, -1.20, 0.00, 0.00),
        ("HETATM", "C", "C2", "GAL", "C", 1, -1.80, 1.30, 0.00),
        ("ATOM", "C", "CG", "ASN", "B", 50, 4.25, 0.00, 0.00),
        ("ATOM", "N", "ND2", "ASN", "B", 50, 2.85, 0.00, 0.00),
    ] + [
        ("ATOM", "C", "CB", "VAL", "B", k, x, y, z)
        for k, (x, y, z) in enumerate([
            (2.85, 3.2, 0.0), (2.85, -3.2, 0.0), (2.85, 0.0, 3.2), (2.85, 0.0, -3.2),
            (5.5, 2.2, 0.0), (5.5, -2.2, 0.0), (5.5, 0.0, 2.2), (5.5, 0.0, -2.2),
            (0.4, 2.4, 0.0), (0.4, -2.4, 0.0), (0.4, 0.0, 2.4), (0.4, 0.0, -2.4),
            (6.0, 0.0, 0.0),
        ], start=1)
    ]
    _write_cif_records(p_sat, base_d + [("ATOM", "O", "OG", "SER", "A", 2, 0.00, 0.00, 0.00)])
    _write_cif_records(p_bad, base_d + [("ATOM", "N", "NZ", "LYS", "A", 2, 0.00, 0.00, 0.00)])
    cx_sat_d = structure.load_structure(p_sat, target_chain="A", binder_chain="B")
    cx_bad_d = structure.load_structure(p_bad, target_chain="A", binder_chain="B")
    glyco_only_spec = [state_specs[0]]
    cfg_d = dict(cfg_t4)
    cfg_d["w_bsa_prot_anchor"] = 0.0  # isolate Gap #2 BUNS_prot_pocket penalty
    ev_g_sat = scoring.evaluate_multistate(glyco_only_spec, {"glyco": _fake_pred(cx_sat_d, 0, p_sat)}, None, None, cfg_d)
    ev_g_bad = scoring.evaluate_multistate(glyco_only_spec, {"glyco": _fake_pred(cx_bad_d, 0, p_bad)}, None, None, cfg_d)
    assert ev_g_sat["n_buns_prot_pocket"] == 0 and ev_g_bad["n_buns_prot_pocket"] == 1
    assert ev_g_sat["J"] - ev_g_bad["J"] == pytest.approx(0.15, abs=1e-6)


def test_step0_preflight_early_abort_on_unbound_or_clashing_seed(tmp_path: Path) -> None:
    """W11-51: Step-0 AF3 preflight logs PREFLIGHT_STEP0_FAIL and exits cleanly before wasting MCMC steps."""
    import json

    sys.path.insert(0, str(REPO_ROOT / "tests"))
    from test_af3_glyco_hall import MockAF3Runner

    # 1) Unbound seed ('AAAGHIKL' -> MockAF3Runner puts glycan at g_y=8.0 -> c45=0 < 5) aborts at Step 0!
    run_unbound = tmp_path / "pf_unbound"
    cfg_unbound = load_config(
        None,
        [
            f"out_dir={run_unbound}",
            f"log_dir={run_unbound}",
            f"tmp_root={tmp_path}",
            "target_seq=ANAA",
            "target_n_pos=2",
            "glycoform=A1G0F",
            "binder_seq=AAAGHIKL",
            "steps=50",
            "max_steps=50",
            "preflight_step0_min_c45=5",
            "preflight_step0_max_full_bare=0",
            "losses=glyco_delta",
            "seed=7",
        ],
    )
    runner_unb = MockAF3Runner(target_len=4)
    mcmc.run(cfg_unbound, runner=runner_unb)
    bs_unb = json.loads((run_unbound / "best_summary.json").read_text(encoding="utf-8"))
    assert bs_unb["stop_status"] == "PREFLIGHT_STEP0_FAIL"
    assert bs_unb["steps_completed"] == 0
    assert (run_unbound / ".done_af3_hall").read_text(encoding="utf-8").strip() == "PREFLIGHT_STEP0_FAIL"
    assert "PREFLIGHT_STEP0_FAIL" in (run_unbound / "af3_hall_af3_hall_run.log").read_text(encoding="utf-8")
    assert len(runner_unb.calls) == 2  # Strictly Step 0 glyco + bare; 0 MCMC proposal steps wasted!

    # 2) Legacy defaults (min_c45=0, max_full_bare=None) do NOT abort on the exact same seed!
    run_leg = tmp_path / "pf_legacy"
    cfg_leg = load_config(
        None,
        [
            f"out_dir={run_leg}",
            f"log_dir={run_leg}",
            f"tmp_root={tmp_path}",
            "target_seq=ANAA",
            "target_n_pos=2",
            "glycoform=A1G0F",
            "binder_seq=AAAGHIKL",
            "steps=2",
            "max_steps=2",
            "losses=glyco_delta",
            "seed=7",
        ],
    )
    runner_leg = MockAF3Runner(target_len=4)
    mcmc.run(cfg_leg, runner=runner_leg)
    bs_leg = json.loads((run_leg / "best_summary.json").read_text(encoding="utf-8"))
    assert bs_leg["stop_status"] == "COMPLETED_STEP_2"
    assert bs_leg["steps_completed"] == 2
    assert len(runner_leg.calls) > 2

    # 3) Clashing seed (`preflight_step0_max_full_bare=0` with full_bare clash > 0) also aborts cleanly at Step 0
    fb_cif = tmp_path / "mock_full_bare.cif"
    # MockAF3Runner puts target CA at (i*3.8, 0, 0) for i=0..3 (resids 1..4) and binder at (4+j*3.8, 0, 0)
    fb_recs = [
        ("ATOM", "C", "CA", "ALA", "A", r, float(r - 1) * 3.8, 0.0, 0.0)
        for r in range(1, 5)
    ] + [
        # Distal enzyme domain heavy atom sitting directly on binder pos 0 at (4.0, 0.0, 0.0) -> clash!
        ("ATOM", "C", "CB", "ALA", "A", 99, 4.0, 0.0, 0.0),
    ]
    _write_cif_records(fb_cif, fb_recs)
    run_fb = tmp_path / "pf_fullbare_clash"
    cfg_fb = load_config(
        None,
        [
            f"out_dir={run_fb}",
            f"log_dir={run_fb}",
            f"tmp_root={tmp_path}",
            "target_seq=ANGT",
            "target_n_pos=2",
            "glycoform=A1G0F",
            "binder_seq=WEEEFGHIK",
            f"full_bare_steric_cif={fb_cif}",
            "full_bare_s4_range=[1,4]",
            "full_bare_exclude_ranges=[[1,4]]",
            "full_bare_pred_s4_range=[1,4]",
            "steps=40",
            "max_steps=40",
            "preflight_step0_min_c45=0",
            "preflight_step0_max_full_bare=0",
            "losses=glyco_delta",
            "seed=7",
        ],
    )
    runner_fb = MockAF3Runner(target_len=4)
    mcmc.run(cfg_fb, runner=runner_fb)
    bs_fb = json.loads((run_fb / "best_summary.json").read_text(encoding="utf-8"))
    assert bs_fb["stop_status"] == "PREFLIGHT_STEP0_FAIL"
    assert bs_fb["steps_completed"] == 0
    assert bs_fb["best_metrics"]["full_bare_clash_atoms"] >= 1
    assert len(runner_fb.calls) == 2


def test_cut_scar_preflight_gate_and_colab_af3h_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject raw truncated 549..632 crop & unmasked MSA; accept 549..726 8x-SER + W10-05 MSA; enforce in colab_af3h_worker."""
    import json
    import colab_af3h_worker as colab_w

    fb_cif = t4.DEFAULT_LOCAL_FULL_BARE_CIF
    s8_fasta = REPO_ROOT / "glyco_binders" / "inputs" / "sushi4_5_549_726_8ser_mature.fasta"
    s8_msa = REPO_ROOT / "glyco_binders" / "inputs" / "sushi4_5_549_726_8ser_unpaired_msa.json"
    raw_549_632_fasta = REPO_ROOT / "glyco_binders" / "inputs" / "sushi4_549_632_mature.fasta"
    raw_wt_msa = REPO_ROOT / "glyco_binders" / "inputs" / "sushi4_5_549_726_unpaired_msa.json"
    assert fb_cif.exists() and s8_fasta.exists() and s8_msa.exists()

    # 1) Clean Sushi 4-5 (549..726) 8x-SER + W10-05 masked MSA PASSES!
    rep_ok = structure.assert_target_cut_scar_clean(
        target_fasta=s8_fasta,
        full_bare_cif=fb_cif,
        crop_range=(549, 726),
        target_msa_json=s8_msa,
        glycan_site_residue=51,
        glycoform="A3G3F",
    )
    assert rep_ok["checked"] is True
    assert rep_ok["crop_range"] == [549, 726]
    assert rep_ok["target_len"] == 178
    assert rep_ok["n_mutated_vs_wt"] == 8
    assert rep_ok["mitigated_positions_1based"] == [16, 21, 24, 25, 75, 151, 152, 178]
    assert rep_ok["unmitigated_n_newly_buried_hyd"] == 0
    assert rep_ok["unmitigated_delta_hyd_sasa_A2"] < 50.0
    assert rep_ok["msa_checked"] is True

    # 2) Raw truncated Sushi4 (549..632) breaks C615-C710 and has > 250 A^2 hydrophobic cut scar -> ValueError!
    if raw_549_632_fasta.exists():
        with pytest.raises(ValueError, match="disulfide|cut scar|CUT_SCAR"):
            structure.assert_target_cut_scar_clean(
                target_fasta=raw_549_632_fasta,
                full_bare_cif=fb_cif,
                crop_range=(549, 632),
                glycan_site_residue=51,
                glycoform="A3G3F",
            )

    # 3) Unmasked WT MSA paired with 8x-SER mutated FASTA -> W10-05 ValueError!
    if raw_wt_msa.exists():
        with pytest.raises(ValueError, match="W10-05|MSA|mask"):
            structure.assert_target_cut_scar_clean(
                target_fasta=s8_fasta,
                full_bare_cif=fb_cif,
                crop_range=(549, 726),
                target_msa_json=raw_wt_msa,
                glycan_site_residue=51,
                glycoform="A3G3F",
            )

    # 4) colab_af3h_worker.py --mode af3h rejects cut-scarred config BEFORE launching AF3H subprocess!
    if raw_549_632_fasta.exists():
        model_dir = tmp_path / "models"
        model_dir.mkdir()
        (model_dir / "af3.bin").write_bytes(b"mock")
        cfg_bad_p = tmp_path / "bad_af3h_cfg.json"
        cfg_bad_p.write_text(
            json.dumps(
                {
                    "target_fasta": str(raw_549_632_fasta),
                    "full_bare_steric_cif": str(fb_cif),
                    "full_bare_s4_range": [549, 632],
                    "target_n_pos": 51,
                    "glycoform": "A3G3F",
                    "binder_seq": t4.TRACK4_SEEDS["T4C_A2_step26"]["sequence"],
                }
            ),
            encoding="utf-8",
        )
        launched = []
        monkeypatch.setattr(colab_w, "detect_gpu_vram_and_tag", lambda: (40.0, "A100"))
        monkeypatch.setattr(colab_w, "setup_colab_af3_env", lambda **kw: Path(sys.executable))
        monkeypatch.setattr(
            colab_w,
            "run_step_with_heartbeat",
            lambda *a, **kw: launched.append(a),
        )
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "colab_af3h_worker.py",
                "--mode", "af3h",
                "--config-json", str(cfg_bad_p),
                "--model-dir", str(model_dir),
                "--hall-dir", str(REPO_ROOT / "scripts" / "hallucination"),
                "--out-dir", str(tmp_path / "colab_out"),
            ],
        )
        with pytest.raises(ValueError):
            colab_w.main()
        assert launched == []


def test_marginal_gain_plateau_stopping_behavior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify true marginal-gain plateau vs 0-improve stall vs stalled-after-progress end-to-end via mcmc.run."""
    import json

    sys.path.insert(0, str(REPO_ROOT / "tests"))
    from test_af3_glyco_hall import MockAF3Runner

    def _run_trajectory(
        tag: str,
        *,
        step_scores: list[float],
        extra_overrides: list[str],
    ) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
        run_d = tmp_path / tag
        b_seq = "AAAGHIKLMNQR"
        # Distinct proposal at each step i >= 1 (0 Cys / 0 Pro / 0 sequon, zero collisions across 30 steps)
        aalist = "DEFGHIKLMQRSVWY"
        forced: dict[int, list[str]] = {}
        seq_to_score: dict[str, float] = {b_seq: float(step_scores[0])}
        for i in range(1, len(step_scores)):
            p_idx = (i - 1) // len(aalist)
            aa = aalist[(i - 1) % len(aalist)]
            cand_seq = b_seq[:p_idx] + aa + b_seq[p_idx + 1 :]
            forced[i] = [cand_seq]
            seq_to_score[cand_seq] = float(step_scores[i])
        orig_eval = mcmc.evaluate_multistate

        def _controlled_eval(
            state_specs: Any,
            preds_by_state: Any,
            step_seed: Any,
            runner_obj: Any,
            cfg_obj: Any,
            **kwargs: Any,
        ) -> dict[str, Any]:
            res = orig_eval(state_specs, preds_by_state, step_seed, runner_obj, cfg_obj, **kwargs)
            p_seqs = kwargs.get("protomer_seqs") or {}
            cand = str(p_seqs.get("B") or b_seq)
            j_val = float(seq_to_score.get(cand, step_scores[-1]))
            res["J"] = j_val
            res["loss"] = -j_val
            return res

        monkeypatch.setattr(mcmc, "evaluate_multistate", _controlled_eval)
        cfg = load_config(
            None,
            [
                f"out_dir={run_d}",
                f"log_dir={run_d}",
                f"tmp_root={tmp_path / f'{tag}_tmp'}",
                "target_seq=ANAA",
                "target_n_pos=2",
                "glycoform=A1G0F",
                f"binder_seq={b_seq}",
                "losses=glyco_delta",
                "plateau_enabled=True",
                "min_steps=0",
                "max_zero_improve_steps=8",
                "min_improvements_for_plateau=5",
                "plateau_improve_window=5",
                "plateau_marginal_gain=0.035",
                "plateau_min_distinct_seeds=2",
                "plateau_tail_patience=6",
                "max_no_improve_steps=15",
                "T_init=0.0001",
                "T_final=0.0001",
                "seed=7",
            ] + extra_overrides,
        )
        cfg["force_proposals"] = forced
        mcmc.run(cfg, runner=MockAF3Runner(target_len=4))
        bs = json.loads((run_d / "best_summary.json").read_text(encoding="utf-8"))
        sm = json.loads((run_d / "summary.json").read_text(encoding="utf-8"))
        rows = [json.loads(ln) for ln in (run_d / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
        return bs, sm, rows

    # 1) 0-improvement trajectory -> stops at step 8 with STALLED_NO_IMPROVEMENT (NEVER PLATEAU_CONVERGED!)
    bs1, sm1, rows1 = _run_trajectory(
        "zero_improve",
        step_scores=[0.50] * 25,
        extra_overrides=["steps=25", "max_steps=25", "seed_pool=[11,22]", "seed_rotate_interval=2"],
    )
    assert bs1["stop_status"] == "STALLED_NO_IMPROVEMENT"
    assert bs1["stop_reason"] == "STALLED_NO_IMPROVEMENT"
    assert sm1["stop_reason"] == "STALLED_NO_IMPROVEMENT"
    assert bs1["steps_completed"] == 8
    assert bs1["n_improvements"] == 0
    assert "marginal_gain_per_accepted_step" in rows1[-1] and "distinct_improve_seeds" in rows1[-1]

    # 2) Single-seed trajectory -> NEVER triggers PLATEAU_CONVERGED; hits STALLED_AFTER_PROGRESS instead!
    single_seed_scores = [0.50, 0.52, 0.54, 0.56, 0.58, 0.60] + [0.60] * 20
    bs2, _, _ = _run_trajectory(
        "single_seed",
        step_scores=single_seed_scores,
        extra_overrides=["steps=25", "max_steps=25", "seed_pool=[11]", "seed_rotate_interval=2"],
    )
    assert bs2["distinct_improve_seeds"] == 1
    assert bs2["stop_status"] == "STALLED_AFTER_PROGRESS"
    assert bs2["stop_reason"] != "PLATEAU_CONVERGED"

    # 3) High-gain multi-seed trajectory (gain=0.10/step >= 0.035) -> does NOT false-trigger PLATEAU_CONVERGED!
    high_gain_scores = [0.50 + 0.10 * i for i in range(1, 10)]
    bs3, _, _ = _run_trajectory(
        "high_gain",
        step_scores=high_gain_scores,
        extra_overrides=["steps=8", "max_steps=8", "seed_pool=[11,22]", "seed_rotate_interval=2"],
    )
    assert bs3["stop_status"] == "COMPLETED_STEP_8"
    assert bs3["marginal_gain_per_accepted_step"] == pytest.approx(0.10, abs=1e-6)

    # 4) True multi-seed marginal-gain plateau: 6 improvements across seeds 11 & 22 flattening (< 0.035) + 6 tail steps!
    plateau_scores = [0.50, 0.60, 0.65, 0.67, 0.69, 0.71, 0.73] + [0.73] * 10
    bs4, sm4, rows4 = _run_trajectory(
        "true_plateau",
        step_scores=plateau_scores,
        extra_overrides=["steps=25", "max_steps=25", "seed_pool=[11,22]", "seed_rotate_interval=2"],
    )
    assert bs4["stop_status"] == "PLATEAU_CONVERGED"
    assert bs4["stop_reason"] == "PLATEAU_CONVERGED"
    assert sm4["stop_reason"] == "PLATEAU_CONVERGED"
    assert bs4["n_improvements"] == 6
    assert bs4["distinct_improve_seeds"] == 2
    assert bs4["marginal_gain_per_accepted_step"] < 0.035
    assert bs4["steps_completed"] == 12  # last improve at step 6 + 6 tail steps = step 12 (< 15 stall!)
    assert rows4[-1]["stop_reason"] == "PLATEAU_CONVERGED"

    # 5) Stalled after minor progress (only 2 improvements < 5, then 15 flat) -> STALLED_AFTER_PROGRESS
    stall_after_prog = [0.50, 0.60, 0.70] + [0.70] * 20
    bs5, _, _ = _run_trajectory(
        "stall_after_progress",
        step_scores=stall_after_prog,
        extra_overrides=["steps=25", "max_steps=25", "seed_pool=[11,22]", "seed_rotate_interval=1"],
    )
    assert bs5["stop_status"] == "STALLED_AFTER_PROGRESS"
    assert bs5["stop_reason"] == "STALLED_AFTER_PROGRESS"
    assert bs5["n_improvements"] == 2
    assert bs5["steps_completed"] == 17  # last improve at step 2 + 15 = step 17


def test_blocker1_full_bare_aligns_strictly_on_folded_sushi4_549_614_not_disordered_loop(
    tmp_path: Path,
) -> None:
    """Blocker 1: FullBareStericMap aligns rigidly on folded Sushi 4 (549..614 = 66 aa), immune to 630..669 loop drift."""
    cfg = t4.build_track4_slot_config("T4C_A2_step26", run_dir=tmp_path / "t4_b1")
    assert cfg["target_crop_range"] == [549, 726]
    assert cfg["full_bare_s4_range"] == [549, 614]
    assert cfg["full_bare_pred_s4_range"] == [1, 66]
    assert cfg["full_bare_exclude_ranges"] == [[549, 726]]
    assert cfg["sushi4_res_range"] == [1, 66]
    assert float(cfg["w5_rmsd_core"]) == 0.0

    # Cut-scar gate validates full 178-aa crop (549..726), while FullBareStericMap loads only 66 CAs (549..614)!
    rep = structure.assert_target_cut_scar_clean(cfg)
    assert rep["crop_range"] == [549, 726]
    assert rep["target_len"] == 178

    fb_cif = Path(str(cfg["full_bare_steric_cif"]))
    smap = structure.load_full_bare_steric_map(
        fb_cif,
        s4_range=cfg["full_bare_s4_range"],
        exclude_ranges=cfg["full_bare_exclude_ranges"],
    )
    assert smap.s4_range == (549, 614)
    assert len(smap.s4_ca) == 66
    assert (549, 726) in smap.exclude_ranges

    # Construct a 178-aa predicted target chain from full_bare (549..726 -> resids 1..178)
    fb_cx = structure.load_structure(fb_cif, target_chain="A", binder_chain="A")
    fb_ch = fb_cx.all_chains["A"]
    crop_idx = [i for i, rid in enumerate(fb_ch.resids) if 549 <= int(rid) <= 726]
    assert len(crop_idx) == 178

    def _build_178_complex(*, loop_shift: float) -> structure.ComplexCoords:
        t_resnames: list[str] = []
        t_resids: list[int] = []
        t_atom_names: list[str] = []
        t_elements: list[str] = []
        t_xyz: list[np.ndarray] = []
        t_atom_res: list[int] = []
        for new_r0, orig_r in enumerate(crop_idx):
            orig_rid = int(fb_ch.resids[orig_r])
            t_resnames.append(fb_ch.resnames[orig_r])
            t_resids.append(new_r0 + 1)
            for ai in fb_ch._res_atom_indices[orig_r]:
                pt = fb_ch.xyz[ai].copy()
                if 630 <= orig_rid <= 669:
                    pt = pt + np.array([loop_shift, 0.0, 0.0], dtype=np.float64)
                t_atom_names.append(fb_ch.atom_names[ai])
                t_elements.append(fb_ch.elements[ai])
                t_xyz.append(pt)
                t_atom_res.append(new_r0)
        t_ch = structure.ChainAtoms(
            chain_id="A",
            resnames=t_resnames,
            resids=t_resids,
            atom_names=t_atom_names,
            elements=t_elements,
            xyz=np.asarray(t_xyz, dtype=np.float64),
            atom_res=np.asarray(t_atom_res, dtype=np.int64),
        )
        # Put a binder atom right near distal CTLD residue 450 CA so clash distance is exact!
        ctld_pt = next(fb_ch._atom_coord(i, "CA") for i, rid in enumerate(fb_ch.resids) if int(rid) == 450)
        b_ch = structure.ChainAtoms(
            chain_id="B",
            resnames=["ALA"],
            resids=[1],
            atom_names=["CA"],
            elements=["C"],
            xyz=np.asarray([ctld_pt + np.array([1.0, 0.0, 0.0])], dtype=np.float64),
            atom_res=np.asarray([0], dtype=np.int64),
        )
        return structure.ComplexCoords(target=t_ch, binder=b_ch, glycan_chains={}, all_chains={"A": t_ch, "B": b_ch})

    res_native = structure.compute_full_bare_steric_clashes(
        _build_178_complex(loop_shift=0.0), smap, pred_s4_range=(1, 66)
    )
    res_shifted_loop = structure.compute_full_bare_steric_clashes(
        _build_178_complex(loop_shift=25.0), smap, pred_s4_range=(1, 66)
    )
    assert res_native["full_bare_clash_atoms"] == 1
    assert res_shifted_loop == res_native


def test_blocker2_colab_af3h_bundle_uses_cut_scar_clean_549_726_8ser_dynamically(tmp_path: Path) -> None:
    """Blocker 2: run_wave11_colab_af3h.py packs sushi4_5_549_726_8ser_* dynamically with zero 549_632 hardcode."""
    import json
    import tarfile
    import run_wave11_colab_af3h as af3h

    assert af3h.DEFAULT_SUSHI4_FASTA.name == "sushi4_5_549_726_8ser_mature.fasta"
    assert af3h.DEFAULT_SUSHI4_MSA_JSON.name == "sushi4_5_549_726_8ser_unpaired_msa.json"

    # 1) Default build_colab_af3h_config + build_colab_af3h_bundle
    cfg_def = af3h.build_colab_af3h_config(job="t4_colab_def", binder_seq=af3h.DEFAULT_SEED_SEQ)
    assert cfg_def["target_crop_range"] == [549, 726]
    assert cfg_def["full_bare_s4_range"] == [549, 614]
    assert cfg_def["full_bare_pred_s4_range"] == [1, 66]
    assert cfg_def["full_bare_exclude_ranges"] == [[549, 726]]
    assert cfg_def["sushi4_res_range"] == [1, 66]
    assert "549_632" not in cfg_def["target_fasta"]
    assert "549_632" not in cfg_def["target_msa_json"]

    b1 = af3h.build_colab_af3h_bundle(tmp_path / "b1", mode="af3h", shard_id="s1", af3h_cfg=cfg_def)
    with tarfile.open(b1["bundle_path"], "r:gz") as tf:
        names = set(tf.getnames())
        assert "inputs/sushi4_5_549_726_8ser_mature.fasta" in names
        assert "inputs/sushi4_5_549_726_8ser_unpaired_msa.json" in names
        assert "inputs/sushi4_5_549_726_8ser_manifest.json" in names
        assert "inputs/full_bare_model.cif" in names
        assert not any("549_632" in n for n in names)
        packed_cfg = json.loads(tf.extractfile("inputs/af3h_config.json").read().decode("utf-8"))
        assert packed_cfg["target_fasta"] == "/content/af3h/inputs/sushi4_5_549_726_8ser_mature.fasta"
        assert packed_cfg["target_msa_json"] == "/content/af3h/inputs/sushi4_5_549_726_8ser_unpaired_msa.json"
        assert packed_cfg["full_bare_steric_cif"] == "/content/af3h/inputs/full_bare_model.cif"

    # 2) Bundling a Track 4 Deep-Polar-DE preset dynamically packs its configured inputs and rewrites Colab paths
    cfg_t4 = t4.build_track4_slot_config("T4C_A2_step26", run_dir=tmp_path / "t4_cfg")
    b2 = af3h.build_colab_af3h_bundle(tmp_path / "b2", mode="af3h", shard_id="t4c", af3h_cfg=cfg_t4)
    with tarfile.open(b2["bundle_path"], "r:gz") as tf:
        names2 = set(tf.getnames())
        assert "inputs/sushi4_5_549_726_8ser_mature.fasta" in names2
        assert "inputs/sushi4_5_549_726_8ser_unpaired_msa.json" in names2
        packed_t4 = json.loads(tf.extractfile("inputs/af3h_config.json").read().decode("utf-8"))
        assert packed_t4["target_fasta"] == "/content/af3h/inputs/sushi4_5_549_726_8ser_mature.fasta"
        assert packed_t4["target_crop_range"] == [549, 726]
        assert packed_t4["full_bare_s4_range"] == [549, 614]

    # 3) Bundling raw cut-scarred 549..632 target MUST fail loud!
    raw_549_632_fasta = REPO_ROOT / "glyco_binders/inputs/sushi4_549_632_mature.fasta"
    if raw_549_632_fasta.exists():
        bad_cfg = dict(cfg_def)
        bad_cfg["target_crop_range"] = [549, 632]
        with pytest.raises(ValueError, match="disulfide|cut scar|CUT_SCAR"):
            af3h.build_colab_af3h_bundle(
                tmp_path / "b_bad",
                mode="af3h",
                shard_id="bad",
                af3h_cfg=bad_cfg,
                sushi4_fasta=raw_549_632_fasta,
            )


def test_blocker3_rotating_seed_per_seed_watermark_and_min_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Blocker 3 + min_steps: rotating Seed 11 (1.50) -> Seed 22 (1.10->1.25->1.32) logs distinct_improve_seeds=2!"""
    import json

    sys.path.insert(0, str(REPO_ROOT / "tests"))
    from test_af3_glyco_hall import MockAF3Runner

    b_seq = "AAAGHIKLMNQR"
    aalist = "DEFGHIKLMQRSVWY"
    forced = {i: [aalist[i - 1] + b_seq[1:]] for i in range(1, 8)}
    seq_seed_scores = {
        (b_seq, 11): 1.00,
        (forced[1][0], 11): 1.50,  # Seed 11 global peak!
        (forced[2][0], 11): 1.50,
        (forced[3][0], 11): 1.50,
        (forced[4][0], 11): 1.50,
        # Seed 22 re-eval of forced[4][0] drops to 1.10 (< 1.50), then improves 1.10 -> 1.25 -> 1.32!
        (forced[4][0], 22): 1.10,
        (forced[5][0], 22): 1.25,
        (forced[6][0], 22): 1.32,
        (forced[7][0], 22): 1.32,
    }
    orig_eval = mcmc.evaluate_multistate

    def _seed_offset_eval(
        state_specs: Any,
        preds_by_state: Any,
        step_seed: Any,
        runner_obj: Any,
        cfg_obj: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        res = orig_eval(state_specs, preds_by_state, step_seed, runner_obj, cfg_obj, **kwargs)
        p_seqs = kwargs.get("protomer_seqs") or {}
        cand = str(p_seqs.get("B") or b_seq)
        pred0 = next(iter(preds_by_state.values()))
        # MockAF3Runner stores job_name/seed via predictor call; detect active seed from preds_by_state or default 11
        sd = int(getattr(pred0, "_test_seed", 11))
        j_val = float(seq_seed_scores.get((cand, sd), 1.10))
        res["J"] = j_val
        res["loss"] = -j_val
        return res

    class _SeedTagRunner(MockAF3Runner):
        def predict_json(self, payload: dict[str, Any], out_dir: Path, job_name: str):
            cif_p, summary, conf = super().predict_json(payload, out_dir, job_name)
            summary["_test_seed"] = int(payload["modelSeeds"][0])
            return cif_p, summary, conf

    # Inject _test_seed from summary onto AF3Prediction inside predict_all wrapper
    orig_predict_all = predictor.AF3Predictor.predict_all

    def _tagged_predict_all(self: Any, protomer_seqs: Any, *, seed: int, work_dir: Path, tag: str = "") -> dict[str, Any]:
        out = orig_predict_all(self, protomer_seqs, seed=seed, work_dir=work_dir, tag=tag)
        for p in out.values():
            p._test_seed = int(seed)
        return out

    monkeypatch.setattr(mcmc, "evaluate_multistate", _seed_offset_eval)
    monkeypatch.setattr(predictor.AF3Predictor, "predict_all", _tagged_predict_all)

    run_d = tmp_path / "rot_seed_wm"
    cfg = load_config(
        None,
        [
            f"out_dir={run_d}",
            f"log_dir={run_d}",
            f"tmp_root={tmp_path / 'rot_tmp'}",
            "target_seq=ANAA",
            "target_n_pos=2",
            "glycoform=A1G0F",
            f"binder_seq={b_seq}",
            "losses=glyco_delta",
            "steps=7",
            "max_steps=7",
            "min_steps=0",
            "seed_pool=[11,22]",
            "seed_rotate_interval=4",
            "max_no_improve_steps=8",
            "T_init=0.0001",
            "T_final=0.0001",
            "seed=7",
        ],
    )
    cfg["force_proposals"] = forced
    mcmc.run(cfg, runner=_SeedTagRunner(target_len=4))
    bs = json.loads((run_d / "best_summary.json").read_text(encoding="utf-8"))
    st = json.loads((run_d / "state.json").read_text(encoding="utf-8"))
    assert bs["distinct_improve_seeds"] == 2
    assert bs["n_improvements"] == 3  # step 1 (seed 11: +0.50), step 5 (seed 22: +0.15), step 6 (seed 22: +0.07)
    assert bs["best_J"] == pytest.approx(1.50, abs=1e-6)  # global best preserved for best_glyco.cif!
    assert bs["stop_status"] == "COMPLETED_STEP_7"
    assert bs["marginal_gain_per_accepted_step"] == pytest.approx((0.50 + 0.15 + 0.07) / 3.0, abs=1e-6)
    assert [int(x[2]) for x in st["improvement_history"]] == [11, 22, 22]

    # Also verify min_steps blocks early PLATEAU_CONVERGED / STALLED_AFTER_PROGRESS when n_improvements > 0
    ev_early = mcmc.evaluate_marginal_gain_plateau(
        step=12,
        baseline_score=0.50,
        improvement_history=[(1, 0.55, 11, 0.05), (2, 0.56, 22, 0.01), (3, 0.57, 22, 0.01), (4, 0.58, 11, 0.01), (5, 0.59, 22, 0.01)],
        last_improve_step=5,
        min_steps=20,
        plateau_tail_patience=6,
    )
    assert ev_early["should_stop"] is False and ev_early["stop_reason"] is None
    ev_after = mcmc.evaluate_marginal_gain_plateau(
        step=20,
        baseline_score=0.50,
        improvement_history=[(1, 0.55, 11, 0.05), (2, 0.56, 22, 0.01), (3, 0.57, 22, 0.01), (4, 0.58, 11, 0.01), (5, 0.59, 22, 0.01)],
        last_improve_step=5,
        min_steps=20,
        plateau_tail_patience=6,
    )
    assert ev_after["should_stop"] is True and ev_after["stop_reason"] == "PLATEAU_CONVERGED"


def test_argon1_stereo_hard_fail_metropolis_reject_and_seed_reeval_sentinel_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Argon-1 live bug guard: never accept stereo_hard_fail via delta_J==0 or inject +1e6 into marginal_gain."""
    import json

    sys.path.insert(0, str(REPO_ROOT / "tests"))
    from test_af3_glyco_hall import MockAF3Runner

    b_seq = "AAAGHIKLMNQR"
    aalist = "DEFGHIKLMQRSVWY"
    forced = {i: [aalist[i - 1] + b_seq[1:]] for i in range(1, 7)}
    orig_eval = mcmc.evaluate_multistate
    orig_predict_all = predictor.AF3Predictor.predict_all

    def _tagged_predict_all(self: Any, protomer_seqs: Any, *, seed: int, work_dir: Path, tag: str = "") -> dict[str, Any]:
        out = orig_predict_all(self, protomer_seqs, seed=seed, work_dir=work_dir, tag=tag)
        for p in out.values():
            p._test_seed = int(seed)
        return out

    monkeypatch.setattr(predictor.AF3Predictor, "predict_all", _tagged_predict_all)

    # (a) When cur_eval starts at stereo_hard_fail (-1e6), another -1e6 mutant (delta_J=0.0) MUST be rejected,
    #     and subsequent clean recovery (-0.4035 -> -0.3035) never adds +999,999.6 to marginal_gain!
    case_a_scores: dict[str, tuple[float, bool]] = {
        b_seq: (-1e6, True),
        forced[1][0]: (-1e6, True),
        forced[2][0]: (-0.4035, False),
        forced[3][0]: (-0.3035, False),
    }

    def _eval_a(state_specs: Any, preds_by_state: Any, step_seed: Any, runner_obj: Any, cfg_obj: Any, **kwargs: Any) -> dict[str, Any]:
        res = orig_eval(state_specs, preds_by_state, step_seed, runner_obj, cfg_obj, **kwargs)
        cand = str((kwargs.get("protomer_seqs") or {}).get("B") or b_seq)
        j_val, shf = case_a_scores.get(cand, (-1.0, False))
        res["J"] = float(j_val)
        res["loss"] = float(-j_val)
        res["stereo_hard_fail"] = bool(shf)
        return res

    monkeypatch.setattr(mcmc, "evaluate_multistate", _eval_a)
    run_a = tmp_path / "hard_fail_a"
    cfg_a = load_config(
        None,
        [
            f"out_dir={run_a}",
            f"log_dir={run_a}",
            f"tmp_root={tmp_path / 'hf_a_tmp'}",
            "target_seq=ANAA",
            "target_n_pos=2",
            "glycoform=A1G0F",
            f"binder_seq={b_seq}",
            "losses=glyco_delta",
            "hard_reject_stereo_hack=True",
            "steps=3",
            "max_steps=3",
            "min_steps=0",
            "seed_pool=[11]",
            "T_init=0.06",
            "T_final=0.02",
            "seed=7",
        ],
    )
    cfg_a["force_proposals"] = {i: forced[i] for i in (1, 2, 3)}
    mcmc.run(cfg_a, runner=MockAF3Runner(target_len=4))
    rows_a = [json.loads(ln) for ln in (run_a / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    bs_a = json.loads((run_a / "best_summary.json").read_text(encoding="utf-8"))
    st_a = json.loads((run_a / "state.json").read_text(encoding="utf-8"))
    assert rows_a[1]["accepted"] is False
    assert rows_a[1]["reason"] == "stereo_hard_reject"
    assert rows_a[1]["p_accept"] == 0.0
    assert bs_a["best_J"] == pytest.approx(-0.3035, abs=1e-6)
    assert bs_a["marginal_gain_per_accepted_step"] == pytest.approx(0.10, abs=1e-6)
    assert all(float(v) > -1e5 for v in st_a["seed_best_scores"].values())

    # (b) Rotating Seed 11 -> Seed 22 where SEED_ROTATE_REEVAL hits stereo_hard_fail (-1e6):
    #     never stores -1e6 in seed_best_scores[22], keeps cur_eval valid, rejects -1e6 mutants,
    #     and subsequent clean improvement on Seed 22 never injects +1e6 into marginal_gain!
    case_b_scores: dict[tuple[str, int], tuple[float, bool]] = {
        (b_seq, 11): (0.20, False),
        (forced[1][0], 11): (0.50, False),  # Seed 11 improvement (+0.30), becomes best_seqs = forced[1]
        (forced[2][0], 11): (0.40, False),  # rejected at low T
        (forced[3][0], 11): (0.40, False),  # rejected at low T
        # Rotate at step 4 to seed 22: cur_seqs=forced[1] hits stereo_hard_fail (-1e6) on reeval!
        (forced[1][0], 22): (-1e6, True),
        (forced[4][0], 22): (-1e6, True),   # stereo_hard_fail mutant MUST be rejected!
        (forced[5][0], 22): (0.55, False),  # clean recovery on Seed 22 (initializes seed 22 watermark cleanly!)
        (forced[6][0], 22): (0.60, False),  # genuine +0.05 improvement on Seed 22
    }

    def _eval_b(state_specs: Any, preds_by_state: Any, step_seed: Any, runner_obj: Any, cfg_obj: Any, **kwargs: Any) -> dict[str, Any]:
        res = orig_eval(state_specs, preds_by_state, step_seed, runner_obj, cfg_obj, **kwargs)
        cand = str((kwargs.get("protomer_seqs") or {}).get("B") or b_seq)
        sd = int(getattr(next(iter(preds_by_state.values())), "_test_seed", 11))
        j_val, shf = case_b_scores.get((cand, sd), (0.0, False))
        res["J"] = float(j_val)
        res["loss"] = float(-j_val)
        res["stereo_hard_fail"] = bool(shf)
        return res

    monkeypatch.setattr(mcmc, "evaluate_multistate", _eval_b)
    run_b = tmp_path / "hard_fail_b"
    cfg_b = load_config(
        None,
        [
            f"out_dir={run_b}",
            f"log_dir={run_b}",
            f"tmp_root={tmp_path / 'hf_b_tmp'}",
            "target_seq=ANAA",
            "target_n_pos=2",
            "glycoform=A1G0F",
            f"binder_seq={b_seq}",
            "losses=glyco_delta",
            "hard_reject_stereo_hack=True",
            "steps=6",
            "max_steps=6",
            "min_steps=0",
            "seed_pool=[11,22]",
            "seed_rotate_interval=3",
            "T_init=0.0001",
            "T_final=0.0001",
            "seed=7",
        ],
    )
    cfg_b["force_proposals"] = {i: forced[i] for i in range(1, 7)}
    mcmc.run(cfg_b, runner=MockAF3Runner(target_len=4))
    rows_b = [json.loads(ln) for ln in (run_b / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    bs_b = json.loads((run_b / "best_summary.json").read_text(encoding="utf-8"))
    st_b = json.loads((run_b / "state.json").read_text(encoding="utf-8"))

    reeval_rows = [r for r in rows_b if r.get("reason") == "seed_rotate_reeval"]
    assert len(reeval_rows) == 1
    assert reeval_rows[0]["J"] <= -1e5 and reeval_rows[0]["J_cur"] == pytest.approx(0.50, abs=1e-6)
    step4_row = [r for r in rows_b if r["step"] == 4 and not r.get("is_reeval")][0]
    assert step4_row["accepted"] is False and step4_row["reason"] == "stereo_hard_reject"
    assert bs_b["best_J"] == pytest.approx(0.60, abs=1e-6)
    assert bs_b["n_improvements"] == 2  # +0.30 (seed 11) and +0.05 (seed 22); NO +1e6 recovery spike!
    assert bs_b["distinct_improve_seeds"] == 2
    assert bs_b["marginal_gain_per_accepted_step"] == pytest.approx((0.30 + 0.05) / 2.0, abs=1e-6)
    assert all(float(v) > -1e5 for v in st_b["seed_best_scores"].values())
