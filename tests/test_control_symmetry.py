"""Control symmetry & locked gate parity tests for factorC-binder v1.0.0."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import factorc_gates as fg


def test_gates_yaml_loads_and_has_locked_values() -> None:
    cfg = fg.load_gates(use_cache=False)
    assert cfg["gates_version"] == "1.0.0"
    assert cfg["cut_scar_and_domain_swap"]["unmitigated_cut_scars_max"] == 0
    assert cfg["cut_scar_and_domain_swap"]["cut_scar_delta_hyd_sasa_max"] == 250.0
    assert cfg["cut_scar_and_domain_swap"]["apo2x_homodimer_ipsae_max"] == 0.30
    assert cfg["cut_scar_and_domain_swap"]["apo2x_homodimer_iptm_max"] == 0.25
    assert cfg["process_and_tooling"]["forbid_rfd3"] is True
    assert cfg["process_and_tooling"]["mandatory_prefilter_fastrelax"] is True
    assert cfg["process_and_tooling"]["intact_full_length_validation_required"] is True
    assert cfg["process_and_tooling"]["max_seqs_per_parent_backbone"] == 2
    assert cfg["sequence_hygiene"]["aa_only_orders"] is True
    assert cfg["md_stats"]["min_replicates"] == 3
    assert cfg["md_stats"]["equilibrated_window_required"] is True


def test_stamp_gates_metadata() -> None:
    payload: dict = {"sample": "ctl_gal3c_wt_c173s"}
    out = fg.stamp_gates_metadata(payload)
    assert out is payload
    assert payload["gates_version"] == "1.0.0"
    assert len(payload["gates_sha256"]) == 64


def test_positive_control_passes_all_hard_gates() -> None:
    hyg_ok, hyg_fails = fg.eval_sequence_hygiene(
        cys_count=0,
        pro_count=0,
        has_nxst_sequon=False,
        has_pocket_weakening=False,
    )
    assert hyg_ok and hyg_fails == []

    cs_ok, cs_fails = fg.eval_cut_scar_and_domain_swap(
        unmitigated_cut_scars=0,
        cut_scar_delta_hyd_sasa=120.0,
        apo2x_ipsae=0.12,
        apo2x_iptm=0.14,
        rg_norm=1.45,
    )
    assert cs_ok and cs_fails == []

    lec_ok, lec_fails = fg.eval_natural_lectin_parity(
        ch_pi_trp_tyr_count=1,
        ch_pi_min_dist_A=3.7,
        gal_o4_hbonds=2,
        gal_o4_max_dist_A=2.9,
        buried_oh_count=0,
        core_fuc_contacts=0,
        broken_glycan_bonds=0,
    )
    assert lec_ok and lec_fails == []

    proc_ok, proc_fails = fg.eval_process_compliance(
        used_rfd3=False,
        used_prefilter_fastrelax=True,
        intact_full_length_validated=True,
        aa_only_order=True,
        seqs_per_parent_backbone=2,
    )
    assert proc_ok and proc_fails == []


def test_negative_control_and_doa_modes_rejected() -> None:
    hyg_ok, hyg_fails = fg.eval_sequence_hygiene(
        cys_count=1,
        pro_count=1,
        has_nxst_sequon=True,
        has_pocket_weakening=True,
    )
    assert not hyg_ok
    assert set(hyg_fails) == {"HAS_CYS", "HAS_PRO", "HAS_NXST_SEQUON", "POCKET_WEAKENED"}

    cs_ok, cs_fails = fg.eval_cut_scar_and_domain_swap(
        unmitigated_cut_scars=1,
        cut_scar_delta_hyd_sasa=310.0,
        apo2x_ipsae=0.35,
        apo2x_iptm=0.28,
        rg_norm=2.95,
    )
    assert not cs_ok
    assert set(cs_fails) == {
        "UNMITIGATED_CUT_SCAR",
        "CUT_SCAR_HYD_SASA",
        "APO2X_IPSAE",
        "APO2X_IPTM",
        "ROD_COLLAPSE_RG_NORM",
    }

    # Core-Fuc stem DOA mode + missing CH-pi + torn glycan bond
    lec_ok, lec_fails = fg.eval_natural_lectin_parity(
        ch_pi_trp_tyr_count=0,
        ch_pi_min_dist_A=5.8,
        gal_o4_hbonds=1,
        gal_o4_max_dist_A=3.6,
        buried_oh_count=2,
        core_fuc_contacts=3,
        broken_glycan_bonds=1,
    )
    assert not lec_ok
    assert set(lec_fails) == {
        "CH_PI_PARITY",
        "GAL_O4_HBONDS",
        "BURIED_SUGAR_OH",
        "CORE_FUC_STEM",
        "BROKEN_GLYCAN_BOND",
    }

    proc_ok, proc_fails = fg.eval_process_compliance(
        used_rfd3=True,
        used_prefilter_fastrelax=False,
        intact_full_length_validated=False,
        aa_only_order=False,
        seqs_per_parent_backbone=3,
    )
    assert not proc_ok
    assert set(proc_fails) == {
        "RFD3_BANNED",
        "MISSING_PREFILTER_FASTRELAX",
        "MISSING_INTACT_VALIDATION",
        "NON_AA_ORDER",
        "EXCEEDS_SEQS_PER_PARENT_BACKBONE",
    }


def test_md_replicate_margin_and_equilibrated_window() -> None:
    good = fg.eval_md_replicate_margin(
        on_target_reps=[0.95, 0.92, 0.97],
        off_target_reps=[0.05, 0.08, 0.04],
        equilibrated_window=True,
    )
    assert good["pass"] is True
    assert good["margin_sigma"] is not None and good["margin_sigma"] >= 2.0

    not_eq = fg.eval_md_replicate_margin(
        on_target_reps=[0.95, 0.92, 0.97],
        off_target_reps=[0.05, 0.08, 0.04],
        equilibrated_window=False,
    )
    assert not_eq["pass"] is False
    assert "NOT_EQUILIBRATED_WINDOW" in not_eq["fails"]

    few = fg.eval_md_replicate_margin(
        on_target_reps=[0.95, 0.92],
        off_target_reps=[0.05, 0.08],
        equilibrated_window=True,
    )
    assert few["pass"] is False
    assert "INSUFFICIENT_REPLICATES" in few["fails"]

    close = fg.eval_md_replicate_margin(
        on_target_reps=[0.85, 0.45, 0.90],
        off_target_reps=[0.65, 0.25, 0.70],
        equilibrated_window=True,
    )
    assert close["pass"] is False
    assert "INSUFFICIENT_MARGIN_SIGMA" in close["fails"]
