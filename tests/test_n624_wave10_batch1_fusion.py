"""Unit tests for Wave 10 Batch-1 Heterobivalent Fusion & Attenuation Pipeline."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DESIGN_DIR = REPO_ROOT / "scripts" / "design"
COLAB_DIR = REPO_ROOT / "scripts" / "colab"
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(DESIGN_DIR), str(COLAB_DIR), str(HALL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_common as cc  # noqa: E402
import n624_glyco_bench as gb  # noqa: E402
import n624_wave10_batch1_fusion as b1  # noqa: E402
import n624_wave10_colab_scorer as cs  # noqa: E402
import n624_wave10_dryrun as w10  # noqa: E402
import n624_wave10_m1_a as m1a  # noqa: E402
import n624_wave10_m1_whole_enzyme_check as m1w  # noqa: E402
from af3_hall import predictor as hall_pred  # noqa: E402
from af3_hall import scoring as hall_score  # noqa: E402

ARGON_AUDIT = REPO_ROOT / "agents" / "argon-reviewer" / "tools" / "argon_audit.py"
SERVER_SH = REPO_ROOT / "scripts" / "server" / "run_n624_wave10_batch1_fusion.sh"

CLEAN_M2_A = "SELEELYRKGIELAEKLNDEEAKEKIEELYYKQDKEGLKELIKELEEKL"
CLEAN_M2_B = "ITISQLKYVYENYRDKLSQKELEEVEEALEKKDVSLLSKETKEKVKKILEES"


def test_input_flexible_m2_loader_v3b_and_v3f(tmp_path: Path) -> None:
    """Verify `load_m2_anchors` handles V3B_S4S5 & V3F_LCCL, distinct BBs <= 2, and strict 0/0/0."""
    tsv_v3b = tmp_path / "m2_v3b_promoted.tsv"
    rows = [
        # Duplicate BB1, lower score -> skipped in favor of higher-scoring BB1
        {
            **w10.make_lineage_fields(module_role="M2_V3B", parent_backbone_id="bb1", sequence_track="sol", seq=CLEAN_M2_A),
            "design_id": "v3b_bb1_low", "active_arm": "V3B_S4S5", "is_ctl": 0, "m2_v3b_pass": 1,
            "glyco_3seed_mean_ipTM": 0.72, "ctld_comp_ipTM": 0.75, "full_bare_clash_3A": 0,
            "best_fusion_term": "C", "d_term_n624_glycent": 18.5, "primary_cif": "/p/low.cif", "sequence": CLEAN_M2_A,
        },
        {
            **w10.make_lineage_fields(module_role="M2_V3B", parent_backbone_id="bb1", sequence_track="sol", seq=CLEAN_M2_A + "A"),
            "design_id": "v3b_bb1_hi", "active_arm": "V3B_S4S5", "is_ctl": 0, "m2_v3b_pass": 1,
            "glyco_3seed_mean_ipTM": 0.85, "ctld_comp_ipTM": 0.84, "full_bare_clash_3A": 0,
            "best_fusion_term": "C", "d_term_n624_glycent": 19.0, "primary_cif": "/p/hi.cif", "sequence": CLEAN_M2_A + "A",
        },
        # Control row -> excluded
        {
            **w10.make_lineage_fields(module_role="M2_V3B", parent_backbone_id="bb_ctl", sequence_track="ctl", seq=CLEAN_M2_B),
            "design_id": "v3b_r5_ctl", "active_arm": "V3B_S4S5", "is_ctl": 1, "m2_v3b_pass": 1,
            "glyco_3seed_mean_ipTM": 0.99, "best_fusion_term": "N", "sequence": CLEAN_M2_B,
        },
        # Sequence with Cys -> excluded
        {
            **w10.make_lineage_fields(module_role="M2_V3B", parent_backbone_id="bb_cys", sequence_track="sol", seq=CLEAN_M2_B + "C"),
            "design_id": "v3b_cys", "active_arm": "V3B_S4S5", "is_ctl": 0, "m2_v3b_pass": 1,
            "glyco_3seed_mean_ipTM": 0.95, "best_fusion_term": "N", "sequence": CLEAN_M2_B + "C",
        },
        # Distinct BB2 -> picked #2
        {
            **w10.make_lineage_fields(module_role="M2_V3B", parent_backbone_id="bb2", sequence_track="sol", seq=CLEAN_M2_B),
            "design_id": "v3b_bb2", "active_arm": "V3B_S4S5", "is_ctl": 0, "m2_v3b_pass": 1,
            "glyco_3seed_mean_ipTM": 0.79, "ctld_comp_ipTM": 0.80, "full_bare_clash_3A": 0,
            "best_fusion_term": "N", "d_term_n624_glycent": 23.4, "ctld_comp_cif": "/p/bb2.cif", "sequence": CLEAN_M2_B,
        },
    ]
    w10.write_lineage_tsv(tsv_v3b, rows)
    arm, picked = b1.load_m2_anchors(tsv_v3b, m2_arm="auto", max_parents=2)
    assert arm == b1.ARM_V3B
    assert [r["design_id"] for r in picked] == ["v3b_bb1_hi", "v3b_bb2"]
    assert picked[0]["best_fusion_term"] == "C" and picked[0]["wt_ref_cif"] == "/p/hi.cif"
    assert picked[1]["best_fusion_term"] == "N" and picked[1]["wt_ref_cif"] == "/p/bb2.cif"

    # Also verify V3F_LCCL arm loading
    tsv_v3f = tmp_path / "m2_v3f.tsv"
    w10.write_lineage_tsv(
        tsv_v3f,
        [
            {
                **w10.make_lineage_fields(module_role="M2_V3B", parent_backbone_id="lccl1", sequence_track="sol", seq=CLEAN_M2_B),
                "design_id": "v3f_01", "active_arm": "V3F_LCCL", "is_ctl": 0, "m2_v3b_pass": 1,
                "glyco_3seed_mean_ipTM": 0.76, "best_fusion_term": "N", "d_term_n624_glycent": 21.0,
                "primary_cif": "/p/v3f.cif", "sequence": CLEAN_M2_B,
            }
        ],
    )
    arm_f, picked_f = b1.load_m2_anchors(tsv_v3f, m2_arm="V3F_LCCL", max_parents=2)
    assert arm_f == b1.ARM_V3F
    assert len(picked_f) == 1 and picked_f[0]["design_id"] == "v3f_01"


def test_chimeric_gal3c_a3m_padding_both_polarities_and_7a_masked() -> None:
    """Verify lowercase-insertion-safe chimeric A3M padding on BOTH polarities, His6, and 7A-masked controls."""
    wt = cs.GAL3C_C173S_SEQ
    hom_ins = "ab" + wt[:46] + "xyz" + wt[46:72] + "q" + wt[72:] + "mn"
    gal_payload = {
        "name": "wt_gal3c",
        "sequences": [
            {
                "protein": {
                    "id": "B",
                    "sequence": wt,
                    "unpairedMsa": f">query\n{wt}\n" + "".join(f">hom{k}\n{hom_ins}\n" for k in range(1, 7)),
                    "pairedMsa": f">query\n{wt}\n>p1\n{hom_ins}\n",
                    "templates": [{"mmcif": "should_be_stripped"}],
                }
            }
        ],
    }

    # Test BOTH polarities + His6 + WT vs 7A-masked
    for term, llen, is_7a, has_his in (
        ("N", 6, False, False),
        ("C", 4, False, False),
        ("C", 6, False, True),
        ("N", 8, True, False),
        ("C", 4, True, True),
    ):
        fus = b1.assemble_batch1_fusion(
            design_id=f"WT_LECTIN-Gal3C_{term}_L{llen}_{int(is_7a)}",
            m2_seq=CLEAN_M2_A,
            m2_parent_bb="bb1",
            m2_parent_wt="wt1",
            ladder_rung="R2_mid",
            mutation_set="E5A",
            linker_len=llen,
            best_fusion_term=term,
            is_gal3c_7a_ctl=is_7a,
            append_his6=has_his,
        )
        unp, par, tpl = b1.build_chimeric_fusion_msa_fields(
            gal_payload,
            full_fusion_seq=fus["sequence"],
            m1_start_1based=fus["m1_start"],
            m1_end_1based=fus["m1_end"],
            is_gal3c_7a_ctl=is_7a,
        )
        assert par == ""  # pairedMsa ALWAYS stripped to prevent spurious Gal3C<->Factor C pairing!
        assert tpl == []  # templates=[] ALWAYS!
        fseq = fus["sequence"]
        m1_s0 = fus["m1_start"] - 1
        m1_e0 = fus["m1_end"]

        recs = hall_pred.parse_a3m(unp)
        assert len(recs) == 7
        assert recs[0][1] == fseq
        for _, hrow in recs[1:]:
            # Lowercase insertions inside Gal3C preserved verbatim
            assert [c for c in hrow if c.islower()] == list("abxyzqmn")
            match_cols = [c for c in hrow if not c.islower()]
            assert len(match_cols) == len(fseq)
            # Linker + M2 + His6 outside [m1_s0, m1_e0) strictly '-'
            assert all(ch == "-" for ch in match_cols[:m1_s0])
            assert all(ch == "-" for ch in match_cols[m1_e0:])
            # Inside Gal3C span: 7A-masked positions are '-' iff is_7a else WT letter
            m1_cols = match_cols[m1_s0:m1_e0]
            for p0 in m1a.GAL3C_7A_POSITIONS_0BASED:
                if is_7a:
                    assert m1_cols[p0] == "-"
                else:
                    assert m1_cols[p0] == wt[p0]

    # Single-sequence MSA (<5 seqs) must raise ValueError (prevents 51.54 pLDDT regression)
    tiny_payload = {
        "sequences": [{"protein": {"id": "B", "sequence": wt, "unpairedMsa": f">q\n{wt}\n", "pairedMsa": "", "templates": []}}]
    }
    with pytest.raises(ValueError, match="refusing single-seq"):
        b1.build_chimeric_fusion_msa_fields(tiny_payload, full_fusion_seq=wt, m1_start_1based=1, m1_end_1based=len(wt))


def test_polarity_linker_bounds_closed_loop_and_wetlab_mapping() -> None:
    """Verify gated C-term `L10_GGGGS2` (`std<=8, gated<=10`) / N-term `<= 12` (never >= 15), closed-loop rules, and R186S mapping."""
    bc_near = b1.get_polarity_linker_bounds("C", 19.0)
    bc_far = b1.get_polarity_linker_bounds("C", 25.0)
    bn_near = b1.get_polarity_linker_bounds("N", 20.0)
    bn_far = b1.get_polarity_linker_bounds("N", 26.0)
    assert bc_near["topology"] == "M2-Linker-M1" and bc_near["start_len"] == 4
    assert bc_near["standard_max_len"] == 8 and bc_near["max_len"] == 10 and bc_near["gated_lengths"] == (10,)
    assert bc_near["allowed_lengths"] == (4, 6, 8, 10)
    assert bc_far["start_len"] == 6 and bc_far["max_len"] == 10
    assert bn_near["topology"] == "M1-Linker-M2" and bn_near["min_len"] == 4 and bn_near["start_len"] == 6 and bn_near["max_len"] == 12
    assert bn_near["allowed_lengths"] == (4, 6, 8, 10, 12)
    assert bn_far["start_len"] == 8 and bn_far["max_len"] == 12
    assert all(llen < 15 for llen in b1.BATCH1_LINKERS)
    # N-term L4_GGSG (4 aa) & C-term gated L10_GGGGS2 (10 aa) are permitted
    fus_n4 = b1.assemble_batch1_fusion(
        design_id="ok_n4", m2_seq=CLEAN_M2_A, m2_parent_bb="b", m2_parent_wt="w",
        ladder_rung="R2_mid", mutation_set="E5A", linker_len=4, best_fusion_term="N",
    )
    assert fus_n4["linker_len"] == 4 and fus_n4["linker_id"] == "L4_GGSG"
    fus_c10 = b1.assemble_batch1_fusion(
        design_id="ok_c10", m2_seq=CLEAN_M2_A, m2_parent_bb="b", m2_parent_wt="w",
        ladder_rung="R2_mid", mutation_set="E5A", linker_len=10, best_fusion_term="C",
    )
    assert fus_c10["linker_len"] == 10 and fus_c10["linker_id"] == "L10_GGGGS2" and fus_c10["linker_seq"] == "GGGGSGGGGS"

    # Disallowed lengths raise ValueError (C-term > 10, N-term >= 15)
    with pytest.raises(ValueError):
        b1.assemble_batch1_fusion(
            design_id="bad_c12", m2_seq=CLEAN_M2_A, m2_parent_bb="b", m2_parent_wt="w",
            ladder_rung="R2_mid", mutation_set="E5A", linker_len=12, best_fusion_term="C",
        )
    with pytest.raises(ValueError):
        b1.assemble_batch1_fusion(
            design_id="bad_n16", m2_seq=CLEAN_M2_A, m2_parent_bb="b", m2_parent_wt="w",
            ladder_rung="R2_mid", mutation_set="E5A", linker_len=16, best_fusion_term="N",
        )

    # Closed-loop priority order:
    # 1) N523 roaming takes top priority -> shrink -2
    assert b1.decide_batch1_next_linker_length(
        8, {"fusion_n523_gly_c45": 3, "apo_intra_domain_contacts": 20, "dual_engagement_ok": 0}, {8}, best_fusion_term="N"
    ) == (6, "shrink_n523_roam")
    # 2) Apo collapse -> grow +2 (C-term L8 does NOT step to gated L10 when L8 already passes & unstrained!)
    assert b1.decide_batch1_next_linker_length(
        6, {"fusion_n523_gly_c45": 0, "apo_intra_domain_contacts": 15, "dual_engagement_ok": 1}, {6}, best_fusion_term="C"
    ) == (8, "grow_apo_collapse")
    assert b1.decide_batch1_next_linker_length(
        8, {"fusion_n523_gly_c45": 0, "apo_intra_domain_contacts": 15, "dual_engagement_ok": 1, "stretch_frac": 0.65}, {8}, best_fusion_term="C"
    ) == (None, "converged")
    # 3) Strain / unengaged -> grow +2 (triggers gated L10 on C-term ONLY when dual_ok==0 or stretch_frac>0.85)
    assert b1.decide_batch1_next_linker_length(
        8, {"fusion_n523_gly_c45": 0, "apo_intra_domain_contacts": 2, "dual_engagement_ok": 1, "stretch_frac": 0.90}, {8}, best_fusion_term="N"
    ) == (10, "grow_strain_or_unengaged")
    assert b1.decide_batch1_next_linker_length(
        8, {"fusion_n523_gly_c45": 0, "apo_intra_domain_contacts": 2, "dual_engagement_ok": 0, "stretch_frac": 0.70}, {8}, best_fusion_term="C"
    ) == (10, "grow_gated_c_term_l10")
    assert b1.decide_batch1_next_linker_length(
        8, {"fusion_n523_gly_c45": 0, "apo_intra_domain_contacts": 2, "dual_engagement_ok": 1, "stretch_frac": 0.88}, {8}, best_fusion_term="C"
    ) == (10, "grow_gated_c_term_l10")
    # 4) Passing & unstrained L8 on C-term -> NEVER triggers L10 (probes L6 or converges if L6 visited)
    assert b1.decide_batch1_next_linker_length(
        8, {"fusion_n523_gly_c45": 0, "apo_intra_domain_contacts": 2, "dual_engagement_ok": 1, "stretch_frac": 0.65}, {6, 8}, best_fusion_term="C"
    ) == (None, "converged")
    # 5) Passing -> probe tighter avidity (-2)
    assert b1.decide_batch1_next_linker_length(
        8, {"fusion_n523_gly_c45": 0, "apo_intra_domain_contacts": 2, "dual_engagement_ok": 1, "stretch_frac": 0.65}, {8}, best_fusion_term="N"
    ) == (6, "probe_tighter_avidity")

    # Verify wet-lab R186S mapping on 7A_ctl fusion
    ctl = b1.assemble_batch1_fusion(
        design_id="WT_LECTIN-Gal3C-7A__wt1_R2__L4_ctl_m1_dead",
        m2_seq=CLEAN_M2_A, m2_parent_bb="bb1", m2_parent_wt="wt1",
        ladder_rung="R2_mid", mutation_set="Gal3C_7A+E5A", linker_len=4, best_fusion_term="C",
        is_gal3c_7a_ctl=True, is_ctl=1, control_type="arm_ablation_m1",
    )
    assert ctl["wetlab_m1_equivalent"] == "WT_LECTIN-Gal3C-C173S-R186S"
    assert cs.GAL3C_C173S_R186S_SEQ in ctl["wetlab_sequence"]
    assert m1a.GAL3C_C173S_7A_SEQ in ctl["sequence"]
    assert ctl["m2_pro_cnt"] == 0 and ctl["linker_pro_cnt"] == 0 and ctl["pro_cnt"] == 9


def test_attenuation_rim_selection_four_rung_ladder_and_hygiene() -> None:
    """Verify peripheral rim `d_gly >= 6 A` exclusion & `StaB-ddG + tmol` 4-rung selection under `ThermoMPNN-D`."""
    # Synthetic complex: Chain A = binder (res 1..4), Chain B = target (res 1..4)
    atoms = [
        # Res 1 (core: close to 3 target residues -> excluded from rim)
        {"chain": "A", "resnum": 1, "comp": "LEU", "atom": "CA", "el": "C", "xyz": np.array([0.0, 0.0, 0.0])},
        {"chain": "A", "resnum": 1, "comp": "LEU", "atom": "CB", "el": "C", "xyz": np.array([0.0, 1.5, 0.0])},
        # Res 2 (rim near glycan at [10, 0, 0] -> d_gly < 6.0 A -> excluded!)
        {"chain": "A", "resnum": 2, "comp": "GLU", "atom": "CA", "el": "C", "xyz": np.array([8.0, 0.0, 0.0])},
        # Res 3 (clean rim far from glycan -> kept!)
        {"chain": "A", "resnum": 3, "comp": "LYS", "atom": "CA", "el": "C", "xyz": np.array([-10.0, 0.0, 0.0])},
        # Res 4 (distal surface -> calibration)
        {"chain": "A", "resnum": 4, "comp": "ASP", "atom": "CA", "el": "C", "xyz": np.array([-30.0, 0.0, 0.0])},
        # Target residues
        {"chain": "B", "resnum": 1, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([0.0, 3.5, 0.0])},
        {"chain": "B", "resnum": 2, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([1.0, 3.5, 0.0])},
        {"chain": "B", "resnum": 3, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([-1.0, 3.5, 0.0])},
        {"chain": "B", "resnum": 4, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([8.0, 3.8, 0.0])},
        {"chain": "B", "resnum": 5, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([-10.0, 3.8, 0.0])},
    ]
    gly_xyz = np.array([[10.0, 0.0, 0.0]], dtype=np.float64)
    rim, core, distal = b1.identify_m2_attenuation_rim_and_core(
        atoms, binder_chain="A", target_chain="B", glycan_xyz=gly_xyz, min_glycan_dist_a=6.0
    )
    assert 1 in core
    assert 2 not in {r["resnum"] for r in rim}  # filtered out by d_gly < 6.0 A
    assert 3 in {r["resnum"] for r in rim}
    assert 4 in distal

    # 4-rung selection strictly under ThermoMPNN-D fold gate (<=0.5 single; <=1.0 sum & each <=0.5 double)
    scored = [
        {"mutation_set": "E5A", "n_mut": 1, "thermompnn_ddg_fold": 0.9, "thermompnn_max_single_ddg": 0.9, "stabddg_mean": 1.5, "tmol_delta_dE_bind": 1.2, "sequence": CLEAN_M2_A},  # REJECT: fold > 0.5
        {"mutation_set": "E6A", "n_mut": 1, "thermompnn_ddg_fold": 0.2, "thermompnn_max_single_ddg": 0.2, "stabddg_mean": 1.4, "tmol_delta_dE_bind": 1.1, "sequence": CLEAN_M2_A},  # R1_mild
        {"mutation_set": "K9S", "n_mut": 1, "thermompnn_ddg_fold": 0.3, "thermompnn_max_single_ddg": 0.3, "stabddg_mean": 2.6, "tmol_delta_dE_bind": 2.1, "sequence": CLEAN_M2_A},  # R2_mid
        {"mutation_set": "E6A,K9S", "n_mut": 2, "thermompnn_ddg_fold": 0.8, "thermompnn_max_single_ddg": 0.7, "stabddg_mean": 3.8, "tmol_delta_dE_bind": 3.5, "sequence": CLEAN_M2_A},  # REJECT: single constituent > 0.5
        {"mutation_set": "E6A,D18Q", "n_mut": 2, "thermompnn_ddg_fold": 0.7, "thermompnn_max_single_ddg": 0.4, "stabddg_mean": 3.9, "tmol_delta_dE_bind": 3.4, "sequence": CLEAN_M2_A},  # R3_weak
    ]
    chosen, meta = b1.select_batch1_four_rung_ladder(scored)
    assert meta["n_fold_pass"] == 3
    assert meta["stab_tmol_spearman"] == pytest.approx(1.0)
    assert [(x["ladder_rung"], x["mutation_set"]) for x in chosen] == [
        ("R1_mild", "E6A"),
        ("R2_mid", "K9S"),
        ("R3_weak", "E6A,D18Q"),
    ]
    assert all(x["rung_in_target_bin"] == 1 for x in chosen)


def _write_mini_cif(path: Path, atoms: list[dict], block: str = "syn") -> Path:
    lines = [
        f"data_{block}", "#", "loop_",
        "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol", "_atom_site.label_atom_id",
        "_atom_site.label_alt_id", "_atom_site.label_comp_id", "_atom_site.label_asym_id",
        "_atom_site.label_entity_id", "_atom_site.label_seq_id", "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z",
        "_atom_site.occupancy", "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id", "_atom_site.auth_comp_id", "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id", "_atom_site.pdbx_PDB_model_num",
    ]
    chains: dict[str, int] = {}
    for serial, a in enumerate(atoms, 1):
        ch = str(a["chain"])
        ent = chains.setdefault(ch, len(chains) + 1)
        grp = str(a.get("group") or ("HETATM" if ch not in ("A", "B") else "ATOM"))
        rnum = int(a["resnum"])
        lseq = str(rnum) if grp == "ATOM" else "."
        xyz = np.asarray(a["xyz"], dtype=np.float64)
        lines.append(
            f"{grp} {serial} {a['el']} {a['atom']} . {a['comp']} {ch} {ent} {lseq} ? "
            f"{xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 1.00 88.00 {rnum} {a['comp']} {ch} {a['atom']} 1"
        )
    lines.append("#")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_stage_f1_f2_f3_mocked_af3_e2e_single_live_runner(tmp_path: Path) -> None:
    """Exercise Stage F1 -> F2 -> F3 -> Report end-to-end with mocked AF3HotRunner & peak_live_runners == 1."""
    # Minimal synthetic Factor C full_bare CIF + JSON + Gal3C MSA JSON
    fb_seq = "A" * 497 + "NGT" + "A" * 98 + "NGT" + "A" * (994 - 601)
    # Place exact expected Cys counts in 549..726 (8 Cys) and 411..548 (6 Cys)
    fb_chars = list(fb_seq)
    for idx in (415, 425, 435, 445, 455, 465):
        fb_chars[idx - 1] = "C"  # 6 Cys in CTLD 411..548
    for idx in (555, 565, 575, 585, 615, 625, 680, 690):
        fb_chars[idx - 1] = "C"  # 8 Cys in S4+S5 549..726
    fb_seq = "".join(fb_chars)
    assert len(fb_seq) == 994

    fb_json = tmp_path / "full_bare_data.json"
    fb_json.write_text(
        json.dumps({"name": "fb", "sequences": [{"protein": {"id": "A", "sequence": fb_seq, "unpairedMsa": f">q\n{fb_seq}\n>h1\n{fb_seq}\n", "pairedMsa": "", "templates": []}}]}),
        encoding="utf-8",
    )
    wt_gal = cs.GAL3C_C173S_SEQ
    gal_json = tmp_path / "gal3c_data.json"
    gal_json.write_text(
        json.dumps({"name": "gal", "sequences": [{"protein": {"id": "B", "sequence": wt_gal, "unpairedMsa": f">q\n{wt_gal}\n" + "".join(f">h{k}\n{wt_gal}\n" for k in range(1, 7)), "pairedMsa": "", "templates": []}}]}),
        encoding="utf-8",
    )

    # Full bare reference CIF with 3D coordinates for 411..726 (so Kabsch alignment & clash checks run cleanly)
    fb_atoms = []
    for r in range(411, 727):
        x = (r - 549) * 0.6
        y = 4.0 * math.sin(r * 0.3)
        z = 4.0 * math.cos(r * 0.3)
        fb_atoms.append({"group": "ATOM", "chain": "A", "resnum": r, "comp": "ASN" if r in (498, 599) else "ALA", "atom": "CA", "el": "C", "xyz": np.array([x, y, z])})
    fb_cif = _write_mini_cif(tmp_path / "full_bare.cif", fb_atoms, block="fb")

    # Seed Stage F0 output m2_attenuation_ladder.tsv for 2 distinct-BB parents
    run_dir = tmp_path / "run_b1"
    f0_dir = run_dir / "f0_ladder"
    ladder_rows = []
    for bb_id, wt_id, seq, term in (
        ("bb1", "m2_wt1", CLEAN_M2_A, "C"),
        ("bb2", "m2_wt2", CLEAN_M2_B, "N"),
    ):
        for rung, muts, is_c in (("R0_WT", "WT", 0), ("R2_mid", "E5A", 0), ("R3_weak", "E5A,K9S", 0), ("R5_ctl", "R5", 1)):
            ladder_rows.append(
                {
                    **w10.make_lineage_fields(module_role="M2_LADDER", parent_backbone_id=bb_id, sequence_track="sol", parent_wt_id=wt_id, ladder_rung=rung, mutation_set=muts, seq=seq),
                    "design_id": f"{wt_id}_{rung}", "active_arm": b1.ARM_V3B, "best_fusion_term": term,
                    "d_term_n624_glycent": 19.0, "is_ctl": is_c, "sequence": seq, "pose_gate_ok": 1,
                }
            )
    w10.write_lineage_tsv(f0_dir / "m2_attenuation_ladder.tsv", ladder_rows)

    tracker = {"live": 0, "peak": 0, "buckets": []}

    class _FakeJax:
        def clear_caches(self):
            pass

    class _MockAF3Runner:
        def __init__(self, **kwargs):
            tracker["live"] += 1
            tracker["peak"] = max(tracker["peak"], tracker["live"])
            tracker["buckets"].append(tuple(kwargs.get("buckets", ())))
            self._jax = _FakeJax()
            self._model_params = object()
            self._jitted_apply = object()
            self._device = object()

        def predict_json(self, payload, out_dir: Path, job_name: str):
            out_dir.mkdir(parents=True, exist_ok=True)
            seqs = payload["sequences"]
            is_apo = len(seqs) == 1
            is_hd = len(seqs) == 2 and seqs[0]["protein"]["sequence"] == seqs[1]["protein"]["sequence"] and "_homodimer_" in job_name
            is_double_null = "ctl_double_null" in job_name
            is_m1_dead = "ctl_m1_dead" in job_name
            is_m2_dead = "ctl_m2_dead" in job_name
            is_bare = ("_prim_bare_" in job_name) or ("_ctld_bare_" in job_name)
            is_n523_only = "_n523_only_" in job_name
            is_dual = "_dual_n523_n624_" in job_name
            is_full994 = "_full994_" in job_name

            b_seq = seqs[0]["protein"]["sequence"] if is_apo else seqs[1]["protein"]["sequence"]
            # Find M1 (138 aa Gal3C) vs M2 span from Gal3C prefix check
            if b_seq.startswith(wt_gal[:20]) or b_seq.startswith(m1a.GAL3C_C173S_7A_SEQ[:20]):
                m1_s, m1_e = 1, 138
                m2_s, m2_e = len(b_seq) - 49, len(b_seq)
                lnk_s, lnk_e = 139, m2_s - 1
            else:
                m2_s, m2_e = 1, len(b_seq) - 144
                m1_s, m1_e = len(b_seq) - 137, len(b_seq)
                lnk_s, lnk_e = m2_e + 1, m1_s - 1

            atoms: list[dict] = []
            if not is_apo and not is_hd:
                t_seq = seqs[0]["protein"]["sequence"]
                fb_start = 1 if is_full994 else (549 if len(t_seq) == 178 else 411)
                for r_loc in range(1, len(t_seq) + 1):
                    fb_r = r_loc + fb_start - 1
                    x = (fb_r - 549) * 0.6
                    y = 4.0 * math.sin(fb_r * 0.3)
                    z = 4.0 * math.cos(fb_r * 0.3)
                    atoms.append({"group": "ATOM", "chain": "A", "resnum": r_loc, "comp": "ASN" if fb_r in (498, 599) else "ALA", "atom": "CA", "el": "C", "xyz": np.array([x, y, z])})

            # Place Chain B: M2 radially outward at +3.8 A from S4 (fb 560..580) & S5c (fb 615..625) (exact 0 <3.0 clash, >=14/10 contacts!)
            m2_shift = np.array([0.0, 60.0, 60.0]) if (is_double_null or is_m2_dead) else np.array([0.0, 0.0, 0.0])
            m1_shift = np.array([0.0, 80.0, 80.0]) if (is_double_null or is_m1_dead or is_bare or is_n523_only) else np.array([0.0, 0.0, 0.0])
            for r in range(1, len(b_seq) + 1):
                if m2_s <= r <= m2_e:
                    k = r - m2_s
                    fb_t = (560 + k) if k < 15 else (615 + (k - 15) % 10)
                    base = np.array([(fb_t - 549) * 0.6, 7.8 * math.sin(fb_t * 0.3), 7.8 * math.cos(fb_t * 0.3)]) + m2_shift
                elif m1_s <= r <= m1_e:
                    k = r - m1_s
                    base = np.array([30.0 + (k % 10) * 0.4, 25.0 + (k // 10) * 0.3, 18.0]) + m1_shift
                else:
                    # Linker bridging comfortably (stretch ~ 0.50)
                    frac = (r - lnk_s) / max(1, lnk_e - lnk_s)
                    base = np.array([20.0 + 4.0 * frac, 15.0 + 3.0 * frac, 12.0])
                atoms.append({"group": "ATOM", "chain": "B", "resnum": r, "comp": "SER", "atom": "CA", "el": "C", "xyz": base})

            # Glycan chains matching payload ligands
            lig_chains = [e["ligand"]["id"] for e in seqs if "ligand" in e]
            for idx_g, cid in enumerate(lig_chains):
                if is_dual and idx_g < 12:
                    g_xyz = np.array([-40.0, -30.0, -30.0])  # N523 far away
                elif is_n523_only:
                    g_xyz = np.array([-40.0, -30.0, -30.0])  # N523 far away
                else:
                    g_xyz = np.array([31.5, 27.5, 18.0])     # N624 within 3.5 A of M1
                atoms.append({"group": "HETATM", "chain": cid, "resnum": 1, "comp": "GAL", "atom": "C1", "el": "C", "xyz": g_xyz})

            cif_p = _write_mini_cif(out_dir / f"{job_name}_model.cif", atoms, block=job_name)
            n_ch = len(seqs)
            p_ip = 0.08 if (is_double_null or is_m2_dead) else (0.12 if is_hd else 0.78)
            g_ip = 0.08 if (is_double_null or is_m1_dead or is_bare or is_n523_only) else 0.74
            pair_mat = [[0.0] * n_ch for _ in range(n_ch)]
            if n_ch >= 2:
                pair_mat[1][0] = pair_mat[0][1] = p_ip
                for j in range(2, n_ch):
                    pair_mat[1][j] = pair_mat[j][1] = g_ip
            summary = {"iptm": 0.12 if is_hd else (0.0 if is_apo else max(p_ip, g_ip)), "ptm": 0.88, "chain_iptm": [p_ip] * n_ch, "chain_pair_iptm": pair_mat}
            conf = {"atom_chain_ids": [a["chain"] for a in atoms], "atom_plddts": [88.0] * len(atoms), "token_chain_ids": ["B"], "pae": [[1.0]]}
            (out_dir / f"{job_name}_summary_confidences.json").write_text(json.dumps(summary), encoding="utf-8")
            (out_dir / f"{job_name}_confidences.json").write_text(json.dumps(conf), encoding="utf-8")
            return cif_p, summary, conf

    orig_rel = m1a._release_af3_runner

    def _track_rel(r):
        if getattr(r, "_model_params", None) is not None:
            tracker["live"] = max(0, tracker["live"] - 1)
        orig_rel(r)

    args = SimpleNamespace(
        run=str(run_dir),
        m2_summary_tsv=str(f0_dir / "m2_attenuation_ladder.tsv"),
        m2_arm=b1.ARM_V3B,
        max_parents=2,
        max_loop_iters=2,
        dual_seeds=2,
        no_fail_breaker=False,
        full_bare_cif=str(fb_cif),
        full_bare_json=str(fb_json),
        arm2_a3g3f_cif=str(fb_cif),
        gal3c_msa_json=str(gal_json),
        jax_cache_dir=str(tmp_path / "jax_cache"),
    )

    with patch.object(hall_pred, "AF3HotRunner", _MockAF3Runner), patch.object(
        m1a, "_release_af3_runner", side_effect=_track_rel
    ), patch.object(hall_score, "compute_glyco_stereo_ok", return_value=1), patch.object(
        cc,
        "compute_globularity_metrics",
        return_value={"rg": 16.5, "rg_norm": 2.20, "n_ss_segments": 6, "max_single_helix_frac": 0.18, "globularity_ok": 1},
    ):
        assert b1.cmd_stage_f1_linker_loop(args) == 0
        assert b1.cmd_stage_f2_full_ladder(args) == 0
        assert b1.cmd_stage_f3_full994(args) == 0
        assert b1.cmd_stage_report(args) == 0

    # Never > 1 live AF3HotRunner simultaneously; F3 uses dedicated (1280, 1536) bucket after F2 teardown
    assert tracker["peak"] == 1
    assert tracker["live"] == 0
    assert tracker["buckets"] == [b1.F1_F2_AF3_BUCKETS, b1.F1_F2_AF3_BUCKETS, b1.F3_FULL994_BUCKETS]

    summ = gb.read_tsv(run_dir / "batch1_fusion_summary.tsv")
    prom = gb.read_tsv(run_dir / "batch1_fusion_promoted.tsv")
    man = gb.read_tsv(run_dir / "batch1_wetlab_manifest.tsv")
    rep = json.loads((run_dir / "batch1_fusion_report.json").read_text(encoding="utf-8"))

    assert len(summ) == 7  # 4 candidates (2 BBs x R2_mid/R3_weak) + 3 controls
    assert {r["control_type"] for r in summ if r["is_ctl"] == "1"} == {
        "double_null_ctl", "arm_ablation_m1", "arm_ablation_m2",
    }
    pass_rows = [r for r in prom if r["batch1_pass"] == "1"]
    assert len(pass_rows) == 2  # Strictly the 2 full994-checked distinct-BB champions; unchecked siblings demoted!
    assert len({r["parent_backbone_id"] for r in pass_rows}) == 2
    assert all(r["full994_clash_3A"] == "0" and r["his6_dual_ok"] == "1" for r in pass_rows)
    unchecked_siblings = [r for r in summ if r["is_ctl"] == "0" and r["full994_clash_3A"] == ""]
    assert len(unchecked_siblings) == 2
    assert all(r["batch1_pass"] == "0" for r in unchecked_siblings)
    assert len(prom) == 5  # 2 passing champions + 3 controls
    assert rep["counts"]["distinct_passing_backbones"] == 2
    assert len(man) == len(prom)
    assert any(r["wetlab_m1_equivalent"] == "WT_LECTIN-Gal3C-C173S-R186S" for r in man)
    # Verify exact M1 glyco AND-gate columns are populated and Argon linked_fusion audit still exits 0!
    assert all("bare_m1_prot_ipTM" in r and "m1_glyco_delta" in r for r in summ)
    assert all(float(r["m1_glyco_delta"]) >= 0.45 for r in pass_rows)
    p_audit = subprocess.run(
        [
            sys.executable, str(ARGON_AUDIT),
            "--check-round", str(run_dir / "batch1_fusion_promoted.tsv"),
            "--profile", "linked_fusion",
            "--min-pass-count", "2",
            "--check-sequences", str(run_dir / "batch1_fusion_promoted.tsv"),
            "--name-col", "design_id",
            "--forbid-sequon",
            "--allow-wt-lectin-pro",
        ],
        capture_output=True, text=True,
    )
    assert p_audit.returncode == 0, f"argon linked_fusion audit failed:\n{p_audit.stdout}\n{p_audit.stderr}"


def test_dry_check_bash_syntax_and_privacy_audit(tmp_path: Path) -> None:
    """Verify `--dry-check`, `bash -n`, and zero privacy leaks on all 3 Batch-1 files."""
    assert b1.main(["--dry-check", "--run", str(tmp_path / "run")]) == 0

    p_sh = subprocess.run(["bash", "-n", str(SERVER_SH)], capture_output=True, text=True)
    assert p_sh.returncode == 0, p_sh.stderr

    p_priv = subprocess.run(
        [
            sys.executable, str(ARGON_AUDIT), "--check-privacy",
            str(DESIGN_DIR / "n624_wave10_batch1_fusion.py"),
            str(SERVER_SH),
            str(REPO_ROOT / "tests" / "test_n624_wave10_batch1_fusion.py"),
        ],
        capture_output=True, text=True,
    )
    assert p_priv.returncode == 0, f"privacy audit failed:\n{p_priv.stdout}\n{p_priv.stderr}"


def test_stage_f0_prep_and_select_mocked_af3(tmp_path: Path) -> None:
    """Exercise real `cmd_stage_f0_prep` and `cmd_stage_f0_select_and_af3` with mocked AF3 + StaB-ddG/ThermoMPNN CSVs."""
    fb_cif = REPO_ROOT / "colab" / "inputs" / "full_bare_model.cif"
    a2_cif = REPO_ROOT / "colab" / "inputs" / "arm2_a3g3f_model.cif"
    if not (fb_cif.exists() and a2_cif.exists()):
        pytest.skip("full_bare_model.cif / arm2_a3g3f_model.cif not staged locally")

    fb_atoms = cc.parse_struct_heavy_atoms(fb_cif)
    s4s5_atoms = [
        dict(a, resnum=int(a["resnum"]) - 548)
        for a in fb_atoms
        if str(a["chain"]) == "A" and 549 <= int(a["resnum"]) <= 726
    ]
    # Build synthetic WT M2 complex CIF: Chain A = S4S5 (1..178), Chain B = CLEAN_M2_A (1..49) near S4 & S5c
    s4_ca = {int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64) for a in s4s5_atoms if str(a["atom"]) == "CA"}
    b_atoms: list[dict] = []
    for i, aa1 in enumerate(CLEAN_M2_A, 1):
        aa3 = w10.AA1_TO_3[aa1]
        if i <= 15:
            # Core & rim contacting S4 (local res 10..24)
            t_pt = s4_ca[10 + i]
            off = np.array([3.6, 0.0, 0.0]) if i <= 5 else np.array([4.1, 0.0, 0.0])
        elif i <= 25:
            t_pt = s4_ca[65 + (i - 15)]
            off = np.array([3.9, 0.0, 0.0])
        else:
            t_pt = s4_ca[15] + np.array([15.0 + (i - 25) * 1.2, 0.0, 0.0])
            off = np.zeros(3)
        b_atoms.append({"group": "ATOM", "chain": "B", "resnum": i, "comp": aa3, "atom": "CA", "el": "C", "xyz": t_pt + off})
    wt_cif = _write_mini_cif(tmp_path / "wt_m2_s4s5.cif", s4s5_atoms + b_atoms, block="wt_m2")

    m2_tsv = tmp_path / "m2_v3b_promoted.tsv"
    w10.write_lineage_tsv(
        m2_tsv,
        [
            {
                **w10.make_lineage_fields(module_role="M2_V3B", parent_backbone_id="bb1", sequence_track="sol", seq=CLEAN_M2_A),
                "design_id": "v3b_bb1", "active_arm": b1.ARM_V3B, "is_ctl": 0, "m2_v3b_pass": 1,
                "glyco_3seed_mean_ipTM": 0.82, "ctld_comp_ipTM": 0.81, "full_bare_clash_3A": 0,
                "best_fusion_term": "C", "d_term_n624_glycent": 18.0, "primary_cif": str(wt_cif), "sequence": CLEAN_M2_A,
            }
        ],
    )
    # Build synthetic full_bare_data.json matching real full_bare_model.cif Chain A sequence
    fb_seq_chars = {}
    for a in fb_atoms:
        if str(a["chain"]) == "A":
            fb_seq_chars.setdefault(int(a["resnum"]), cc.AA3_TO_1.get(str(a["comp"]).upper(), "A"))
    fb_seq = "".join(fb_seq_chars[r] for r in sorted(fb_seq_chars))
    fb_json = tmp_path / "full_bare_data.json"
    fb_json.write_text(
        json.dumps({"name": "fb", "sequences": [{"protein": {"id": "A", "sequence": fb_seq, "unpairedMsa": f">q\n{fb_seq}\n>h1\n{fb_seq}\n", "pairedMsa": "", "templates": []}}]}),
        encoding="utf-8",
    )

    run_dir = tmp_path / "run_f0"
    args = SimpleNamespace(
        run=str(run_dir),
        m2_summary_tsv=str(m2_tsv),
        m2_arm=b1.ARM_V3B,
        max_parents=2,
        no_fail_breaker=False,
        full_bare_cif=str(fb_cif),
        full_bare_json=str(fb_json),
        arm2_a3g3f_cif=str(a2_cif),
        gal3c_msa_json=str(tmp_path / "unused.json"),
        jax_cache_dir=str(tmp_path / "jax_cache"),
    )
    assert b1.cmd_stage_f0_prep(args) == 0

    cands = gb.read_tsv(run_dir / "f0_ladder" / "ladder_candidates.tsv")
    assert len(cands) >= 4
    ld_sub = run_dir / "f0_ladder" / "v3b_bb1"
    assert (ld_sub / "stabddg_mutations.csv").exists()

    # Write synthetic ThermoMPNN-D, StaB-ddG, and tmol scores
    tm_lines = ["ddG (kcal/mol),Mutation"]
    sd_lines = ["Name,Mutation,pred_1,pred_2"]
    tmol_rows = []
    non_ctl = [c for c in cands if c["is_r5_ctl"] == "0" and c["is_calibration"] == "0"]
    for idx, c in enumerate(non_ctl):
        mset = c["mutation_set"]
        smut = c["stabddg_mut"]
        val = 1.4 if c["n_mut"] == "1" and idx % 2 == 0 else (2.6 if c["n_mut"] == "1" else 3.8)
        for mp in mset.split(","):
            tm_lines.append(f"0.20,{mp[0]}A{mp[1:]}")
        sd_lines.append(f"v3b_bb1_AB_A_B,\"{smut}\",{val},{val + 0.1}")
        tmol_rows.append({"parent_wt_id": "v3b_bb1", "mutation_set": mset, "tmol_delta_dE_bind": val * 0.9})
    for cal in [c for c in cands if c["is_calibration"] == "1"]:
        vcal = 3.2 if cal["cal_tag"] == "CAL_CORE_HOTSPOT" else 0.05
        sd_lines.append(f"v3b_bb1_AB_A_B,\"{cal['stabddg_mut']}\",{vcal},{vcal}")
    (ld_sub / "v3b_bb1_thermompnn.csv").write_text("\n".join(tm_lines) + "\n", encoding="utf-8")
    (ld_sub / "stabddg_out").mkdir(parents=True, exist_ok=True)
    (ld_sub / "stabddg_out" / "stabddg.csv").write_text("\n".join(sd_lines) + "\n", encoding="utf-8")
    w10.write_lineage_tsv(run_dir / "f0_ladder" / "tmol_ladder.tsv", tmol_rows)

    class _FakePoseAF3:
        def __init__(self, **kwargs):
            pass

        def predict_json(self, payload, out_dir: Path, job_name: str):
            out_dir.mkdir(parents=True, exist_ok=True)
            is_r5 = "r5_ctl" in job_name
            shift = np.array([60.0, 60.0, 60.0]) if is_r5 else np.zeros(3)
            b_pos = [dict(a, xyz=np.asarray(a["xyz"]) + shift) for a in b_atoms]
            cif_p = _write_mini_cif(out_dir / f"{job_name}_model.cif", s4s5_atoms + b_pos, block=job_name)
            ip = 0.08 if is_r5 else 0.79
            sm = {"iptm": ip, "ptm": 0.88, "chain_iptm": [ip, ip], "chain_pair_iptm": [[0.0, ip], [ip, 0.0]]}
            cf = {"atom_chain_ids": ["A"] * len(s4s5_atoms) + ["B"] * len(b_pos), "atom_plddts": [88.0] * (len(s4s5_atoms) + len(b_pos))}
            (out_dir / f"{job_name}_summary_confidences.json").write_text(json.dumps(sm), encoding="utf-8")
            (out_dir / f"{job_name}_confidences.json").write_text(json.dumps(cf), encoding="utf-8")
            return cif_p, sm, cf

    with patch.object(hall_pred, "AF3HotRunner", _FakePoseAF3):
        assert b1.cmd_stage_f0_select_and_af3(args) == 0

    lad = gb.read_tsv(run_dir / "f0_ladder" / "m2_attenuation_ladder.tsv")
    rungs = {r["ladder_rung"] for r in lad}
    assert {"R0_WT", "R1_mild", "R2_mid", "R3_weak", "R5_ctl"} <= rungs
    assert all(r["pose_gate_ok"] == "1" for r in lad)
    # Audit ALL de novo M2 attenuation rungs with ZERO waivers!
    p_seq = subprocess.run(
        [sys.executable, str(ARGON_AUDIT), "--check-sequences", str(run_dir / "f0_ladder" / "m2_attenuation_ladder.tsv"), "--name-col", "design_id", "--forbid-sequon"],
        capture_output=True, text=True,
    )
    assert p_seq.returncode == 0, f"m2_attenuation_ladder seq audit failed:\n{p_seq.stdout}\n{p_seq.stderr}"


def test_anchor_excluded_clash_28a_hbond_and_severe_guards(tmp_path: Path) -> None:
    """BLOCKER 1 regression: 2.8 A anchor H-bond => 0 clash on sub-module & full994; <2.2 A / <2.5 A loop / <3.0 A external caught."""
    # Build synthetic full994 Chain A along an extended helix (res 1..994)
    fb_atoms: list[dict] = []
    for r in range(1, 995):
        fb_atoms.append(
            {
                "group": "ATOM", "chain": "A", "resnum": r, "comp": "ALA", "atom": "CA", "el": "C",
                "xyz": np.array([float(r) * 3.8, 0.0, 0.0], dtype=np.float64),
            }
        )
    fb_xyz_by_res = {int(a["resnum"]): a["xyz"] for a in fb_atoms}

    def _run_score(
        *,
        active_arm: str,
        target_fb_start: int,
        target_span: tuple[int, int],
        b_positions: list[np.ndarray],
    ) -> dict:
        a_atoms = [
            {
                "group": "ATOM", "chain": "A", "resnum": r - target_fb_start + 1, "comp": "ALA",
                "atom": "CA", "el": "C", "xyz": fb_xyz_by_res[r],
            }
            for r in range(target_span[0], target_span[1] + 1)
        ]
        b_atoms = [
            {
                "group": "ATOM", "chain": "B", "resnum": idx, "comp": "SER", "atom": "CA", "el": "C",
                "xyz": pt,
            }
            for idx, pt in enumerate(b_positions, 1)
        ]
        cif = _write_mini_cif(tmp_path / f"cl_{active_arm}_{target_fb_start}_{len(a_atoms)}.cif", a_atoms + b_atoms)
        summary = {"iptm": 0.80, "ptm": 0.85, "chain_iptm": [0.8, 0.8], "chain_pair_iptm": [[0.0, 0.8], [0.8, 0.0]]}
        conf = {"atom_chain_ids": ["A"] * len(a_atoms) + ["B"] * len(b_atoms), "atom_plddts": [88.0] * (len(a_atoms) + len(b_atoms))}
        return b1.score_batch1_fusion_complex(
            cif_path=cif, summary=summary, confidences=conf, active_arm=active_arm,
            target_fb_start=target_fb_start, glycan_mode="bare",
            m2_range=(1, 2), m1_range=(4, 6), linker_range=(3, 3),
            full_bare_atoms=fb_atoms,
        )

    # 1) 2.8 A anchor H-bond on V3B_S4S5 (anchor res 560) -> full_bare_clash_3A == 0 on BOTH sub-module AND full994!
    b_hbond_s4 = [
        fb_xyz_by_res[560] + np.array([0.0, 2.8, 0.0]),  # 2.8 A H-bond to Sushi4 anchor!
        fb_xyz_by_res[565] + np.array([0.0, 3.6, 0.0]),
        fb_xyz_by_res[570] + np.array([0.0, 8.0, 0.0]),
        fb_xyz_by_res[575] + np.array([0.0, 12.0, 0.0]),
        fb_xyz_by_res[580] + np.array([0.0, 12.0, 0.0]),
        fb_xyz_by_res[585] + np.array([0.0, 12.0, 0.0]),
    ]
    sc_sub = _run_score(active_arm=b1.ARM_V3B, target_fb_start=549, target_span=(549, 726), b_positions=b_hbond_s4)
    sc_full = _run_score(active_arm=b1.ARM_V3B, target_fb_start=1, target_span=(1, 994), b_positions=b_hbond_s4)
    assert sc_sub["full_bare_clash_3A"] == 0 and sc_sub["full_bare_0clash_ok"] == 1
    assert sc_full["full_bare_clash_3A"] == 0 and sc_full["full_bare_0clash_ok"] == 1

    # 2) Same 2.8 A anchor H-bond on V3F_LCCL (anchor res 340) -> full_bare_clash_3A == 0 on BOTH sub-module & full994!
    b_hbond_lccl = [
        fb_xyz_by_res[340] + np.array([0.0, 2.8, 0.0]),
        fb_xyz_by_res[345] + np.array([0.0, 3.6, 0.0]),
        fb_xyz_by_res[350] + np.array([0.0, 8.0, 0.0]),
        fb_xyz_by_res[355] + np.array([0.0, 12.0, 0.0]),
        fb_xyz_by_res[360] + np.array([0.0, 12.0, 0.0]),
        fb_xyz_by_res[365] + np.array([0.0, 12.0, 0.0]),
    ]
    sc_vf_sub = _run_score(active_arm=b1.ARM_V3F, target_fb_start=305, target_span=(305, 611), b_positions=b_hbond_lccl)
    sc_vf_full = _run_score(active_arm=b1.ARM_V3F, target_fb_start=1, target_span=(1, 994), b_positions=b_hbond_lccl)
    assert sc_vf_sub["full_bare_clash_3A"] == 0 and sc_vf_full["full_bare_clash_3A"] == 0

    # 3) Severe < 2.2 A intra-anchor overlap (2.0 A to res 560) MUST be caught!
    b_severe = list(b_hbond_s4)
    b_severe[0] = fb_xyz_by_res[560] + np.array([0.0, 2.0, 0.0])
    sc_sev = _run_score(active_arm=b1.ARM_V3B, target_fb_start=549, target_span=(549, 726), b_positions=b_severe)
    assert sc_sev["intra_anchor_clash_22A"] >= 1 and sc_sev["full_bare_clash_3A"] >= 1

    # 4) Holo 630..669 flexible loop clash (< 2.5 A, e.g. 2.3 A to res 645) MUST be caught!
    b_loop = list(b_hbond_s4)
    b_loop[1] = fb_xyz_by_res[645] + np.array([0.0, 2.3, 0.0])
    sc_loop = _run_score(active_arm=b1.ARM_V3B, target_fb_start=549, target_span=(549, 726), b_positions=b_loop)
    assert sc_loop["intra_anchor_clash_22A"] == 0
    assert sc_loop["holo_loop_clash_25A"] >= 1 and sc_loop["full_bare_clash_3A"] >= 1

    # 5) External non-anchor clash (2.8 A to missing CTLD res 450) caught on sub-module (3.0 A);
    #    on native holo full994, 2.8 A is a normal H-bond (0 clash at 2.2 A) while 1.9 A steric overlap IS caught!
    b_ext = list(b_hbond_s4)
    b_ext[5] = fb_xyz_by_res[450] + np.array([0.0, 2.8, 0.0])
    sc_ext_sub = _run_score(active_arm=b1.ARM_V3B, target_fb_start=549, target_span=(549, 726), b_positions=b_ext)
    sc_ext_full_hb = _run_score(active_arm=b1.ARM_V3B, target_fb_start=1, target_span=(1, 994), b_positions=b_ext)
    assert sc_ext_sub["full_bare_ext_clash_3A"] >= 1 and sc_ext_sub["full_bare_clash_3A"] >= 1
    assert sc_ext_full_hb["full_bare_ext_clash_3A"] == 0 and sc_ext_full_hb["full_bare_clash_3A"] == 0
    b_ext_steric = list(b_hbond_s4)
    b_ext_steric[5] = fb_xyz_by_res[450] + np.array([0.0, 1.9, 0.0])
    sc_ext_full_bad = _run_score(active_arm=b1.ARM_V3B, target_fb_start=1, target_span=(1, 994), b_positions=b_ext_steric)
    assert sc_ext_full_bad["full_bare_ext_clash_3A"] >= 1 and sc_ext_full_bad["full_bare_clash_3A"] >= 1


def test_require_full994_strict_gate_rejects_blanks_and_low_m2_contacts() -> None:
    """BLOCKER 2 regression: require_full994=True must never treat blank full994_* or his6_dual_ok as True."""
    base = {
        "is_ctl": 0, "control_type": "", "active_arm": b1.ARM_V3B, "best_fusion_term": "C",
        "dual_engagement_ok": 1, "m2_sushi4_c45": 14, "m2_sushi5c_c45": 8, "m2_lccl_c45": 18,
        "m1_n624_gly_c45": 20, "fusion_n523_gly_c45": 0, "fusion_ctld_c45": 0, "n523_only_gly_c45": 0,
        "dual_prot_ipTM": 0.78, "dual_m1_glyco_ipTM": 0.72, "bare_m1_prot_ipTM": 0.08, "m1_glyco_delta": 0.64,
        "stretch_frac": 0.62,
        "bare_m1_prot_c45": 2, "full_bare_clash_3A": 0, "apo_noncollapse_ok": 1,
        "apo_intra_domain_contacts": 2, "apo_m1_pLDDT": 88.0, "apo_m2_pLDDT": 86.0,
        "homodimer_ipTM": 0.12, "cys_cnt": 0, "sequon_cnt": 0, "m2_pro_cnt": 0, "linker_pro_cnt": 0,
        "linker_len": 6, "glyco_stereo_ok": 1,
        "his6_dual_ok": 1, "full994_clash_3A": 0, "full994_m1_n624_gly_c45": 18, "full994_m2_s4s5_c45": 16,
    }
    assert b1.evaluate_batch1_fusion_pass(base, require_full994=True) == 1
    assert b1.evaluate_batch1_fusion_pass({**base, "m1_glyco_delta": "", "bare_m1_prot_ipTM": ""}, require_full994=True) == 0
    assert b1.evaluate_batch1_fusion_pass({**base, "full994_clash_3A": ""}, require_full994=True) == 0
    assert b1.evaluate_batch1_fusion_pass({**base, "his6_dual_ok": ""}, require_full994=True) == 0
    assert b1.evaluate_batch1_fusion_pass({**base, "full994_m1_n624_gly_c45": ""}, require_full994=True) == 0
    assert b1.evaluate_batch1_fusion_pass({**base, "full994_m2_s4s5_c45": ""}, require_full994=True) == 0
    # V3B_S4S5 requires full994_m2_s4s5_c45 >= 16; V3F_LCCL allows >= 15
    assert b1.evaluate_batch1_fusion_pass({**base, "full994_m2_s4s5_c45": 15}, require_full994=True) == 0
    assert b1.evaluate_batch1_fusion_pass(
        {**base, "active_arm": b1.ARM_V3F, "full994_m2_s4s5_c45": 15}, require_full994=True
    ) == 1


def test_missing_thermompnn_none_infer_fb_start_breaker_exit2_and_corrupt_audit_json(tmp_path: Path) -> None:
    """BLOCKER 3 + DEFECT 4b + MINOR 5 regressions."""
    # DEFECT 4b: _infer_target_fb_start detects 411..726 (ctld_comp_cif) vs 549..726 vs 305..611
    aa_cycle = "ACDEFGHIKLMNPQRSTVWY"
    rng = np.random.default_rng(42)
    fb_seq_raw = "".join(aa_cycle[int(i)] for i in rng.integers(0, 20, size=994))
    fb_atoms = [
        {"chain": "A", "resnum": r, "comp": w10.AA1_TO_3[fb_seq_raw[r - 1]], "atom": "CA", "el": "C", "xyz": np.zeros(3)}
        for r in range(1, 995)
    ]
    ctld_atoms = [dict(a, chain="B", resnum=a["resnum"] - 410) for a in fb_atoms if 411 <= a["resnum"] <= 726]
    s4s5_atoms = [dict(a, chain="B", resnum=a["resnum"] - 548) for a in fb_atoms if 549 <= a["resnum"] <= 726]
    lccl_atoms = [dict(a, chain="B", resnum=a["resnum"] - 304) for a in fb_atoms if 305 <= a["resnum"] <= 611]
    assert b1._infer_target_fb_start(ctld_atoms, fb_atoms, target_chain="B", default_fb_start=549) == 411
    assert b1._infer_target_fb_start(s4s5_atoms, fb_atoms, target_chain="B", default_fb_start=411) == 549
    assert b1._infer_target_fb_start(lccl_atoms, fb_atoms, target_chain="B", default_fb_start=549) == 305

    # BLOCKER 3 + MINOR 5: Missing ThermoMPNN-D CSV -> ddg_fold=None (never 0.0), 0 rungs selected, F0 breaker returns exit 2
    run_dir = tmp_path / "run_missing_tm"
    f0_dir = run_dir / "f0_ladder"
    f0_dir.mkdir(parents=True, exist_ok=True)
    fb_seq = fb_seq_raw
    # Force exact Cys counts for V3B S4S5 (8 Cys in 549..726)
    fb_chars = list(fb_seq)
    for r in range(549, 727):
        if fb_chars[r - 1] == "C":
            fb_chars[r - 1] = "A"
    for r in (555, 565, 575, 585, 615, 625, 680, 690):
        fb_chars[r - 1] = "C"
    fb_seq = "".join(fb_chars)
    fb_json = tmp_path / "fb.json"
    fb_json.write_text(
        json.dumps({"name": "fb", "sequences": [{"protein": {"id": "A", "sequence": fb_seq, "unpairedMsa": f">q\n{fb_seq}\n>h1\n{fb_seq}\n", "pairedMsa": "", "templates": []}}]}),
        encoding="utf-8",
    )
    (f0_dir / "selected_m2_anchors.json").write_text(
        json.dumps({
            "active_arm": b1.ARM_V3B,
            "anchors": [{
                "design_id": "m2_wt1", "parent_backbone_id": "bb1", "sequence_track": "sol", "sequence": CLEAN_M2_A,
                "best_fusion_term": "C", "d_term_n624_glycent": 18.0, "wt_ref_cif": str(tmp_path / "wt.cif"),
            }],
        }),
        encoding="utf-8",
    )
    # Candidate list WITHOUT any ThermoMPNN CSV -> must set ddg_fold=None and skip!
    w10.write_lineage_tsv(
        f0_dir / "ladder_candidates.tsv",
        [
            {"parent_wt_id": "m2_wt1", "parent_backbone_id": "bb1", "mutation_set": "E5A", "stabddg_mut": "EA5A", "n_mut": 1, "sequence": CLEAN_M2_A, "is_r5_ctl": 0, "is_calibration": 0, "cal_tag": ""},
            {"parent_wt_id": "m2_wt1", "parent_backbone_id": "bb1", "mutation_set": "R5_QUAD", "stabddg_mut": "", "n_mut": 4, "sequence": CLEAN_M2_A, "is_r5_ctl": 1, "is_calibration": 0, "cal_tag": ""},
        ],
    )
    (f0_dir / "m2_wt1" / "stabddg_out").mkdir(parents=True, exist_ok=True)
    (f0_dir / "m2_wt1" / "stabddg_out" / "stabddg.csv").write_text("Name,Mutation,pred_1\nm2_wt1_AB_A_B,EA5A,2.5\n", encoding="utf-8")

    class _MinimalAF3:
        def __init__(self, **kwargs):
            pass

        def predict_json(self, payload, out_dir: Path, job_name: str):
            out_dir.mkdir(parents=True, exist_ok=True)
            t_len = len(payload["sequences"][0]["protein"]["sequence"])
            a_a = [{"group": "ATOM", "chain": "A", "resnum": i, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([i * 1.0, 0.0, 0.0])} for i in range(1, t_len + 1)]
            b_a = [{"group": "ATOM", "chain": "B", "resnum": i, "comp": "SER", "atom": "CA", "el": "C", "xyz": np.array([i * 1.0, 40.0, 0.0])} for i in range(1, len(CLEAN_M2_A) + 1)]
            cp = _write_mini_cif(out_dir / f"{job_name}_model.cif", a_a + b_a, block=job_name)
            sm = {"iptm": 0.05, "ptm": 0.85, "chain_iptm": [0.05, 0.05], "chain_pair_iptm": [[0.0, 0.05], [0.05, 0.0]]}
            cf = {"atom_chain_ids": ["A"] * len(a_a) + ["B"] * len(b_a), "atom_plddts": [88.0] * (len(a_a) + len(b_a))}
            (out_dir / f"{job_name}_summary_confidences.json").write_text(json.dumps(sm), encoding="utf-8")
            (out_dir / f"{job_name}_confidences.json").write_text(json.dumps(cf), encoding="utf-8")
            return cp, sm, cf

    args_f0 = SimpleNamespace(
        run=str(run_dir), m2_summary_tsv="", m2_arm=b1.ARM_V3B, max_parents=2, max_loop_iters=1,
        no_fail_breaker=False, full_bare_cif=str(tmp_path / "unused.cif"), full_bare_json=str(fb_json),
        arm2_a3g3f_cif=str(tmp_path / "unused.cif"), gal3c_msa_json=str(tmp_path / "unused.json"),
        jax_cache_dir=str(tmp_path / "jax_cache"),
    )
    with patch.object(hall_pred, "AF3HotRunner", _MinimalAF3):
        rc_f0 = b1.cmd_stage_f0_select_and_af3(args_f0)
    assert rc_f0 == 2
    lad_missing = gb.read_tsv(f0_dir / "m2_attenuation_ladder.tsv")
    # E5A must NOT have been selected as R1/R2/R3 when ThermoMPNN-D was missing!
    assert {r["ladder_rung"] for r in lad_missing} == {"R0_WT", "R5_ctl"}

    # MINOR 5: Corrupt audit JSON in logs/ must not crash cmd_stage_report
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    (run_dir / "logs" / "audit_corrupt.json").write_text("{truncated json", encoding="utf-8")
    assert b1.cmd_stage_report(args_f0) == 0
    rep = json.loads((run_dir / "batch1_fusion_report.json").read_text(encoding="utf-8"))
    assert rep["argon_audits"]["audit_corrupt"] is None
    assert rep["f0_breaker"]["f0_breaker_pass"] is False


def test_gated_c_term_l10_skip_trigger_and_n523_rejection(tmp_path: Path) -> None:
    """Verify gated C-term `L10_GGGGS2` is skipped if L8 passes & unstrained, triggered on L8 fail/strain, and rejected on n523>0."""
    # Unit decision rules
    assert b1.decide_batch1_next_linker_length(
        8, {"fusion_n523_gly_c45": 0, "apo_intra_domain_contacts": 2, "dual_engagement_ok": 1, "stretch_frac": 0.78}, {6, 8}, best_fusion_term="C"
    ) == (None, "converged")
    assert b1.decide_batch1_next_linker_length(
        8, {"fusion_n523_gly_c45": 0, "apo_intra_domain_contacts": 2, "dual_engagement_ok": 0, "stretch_frac": 0.70}, {6, 8}, best_fusion_term="C"
    ) == (10, "grow_gated_c_term_l10")
    assert b1.decide_batch1_next_linker_length(
        8, {"fusion_n523_gly_c45": 0, "apo_intra_domain_contacts": 2, "dual_engagement_ok": 1, "stretch_frac": 0.89}, {6, 8}, best_fusion_term="C"
    ) == (10, "grow_gated_c_term_l10")
    # Any N523 hit on L8 shrinks rather than growing to L10
    assert b1.decide_batch1_next_linker_length(
        8, {"fusion_n523_gly_c45": 1, "apo_intra_domain_contacts": 2, "dual_engagement_ok": 0, "stretch_frac": 0.92}, {8}, best_fusion_term="C"
    ) == (6, "shrink_n523_roam")
    # Pass gate accepts C-term L10 ONLY when BOTH fusion_n523_gly_c45 == 0 and n523_only_gly_c45 == 0
    row_l10 = {
        "is_ctl": 0, "control_type": "", "active_arm": b1.ARM_V3B, "best_fusion_term": "C",
        "dual_engagement_ok": 1, "m2_sushi4_c45": 14, "m2_sushi5c_c45": 8,
        "m1_n624_gly_c45": 20, "fusion_n523_gly_c45": 0, "fusion_ctld_c45": 0, "n523_only_gly_c45": 0,
        "dual_prot_ipTM": 0.78, "dual_m1_glyco_ipTM": 0.72, "bare_m1_prot_ipTM": 0.08, "m1_glyco_delta": 0.64,
        "stretch_frac": 0.68, "bare_m1_prot_c45": 1, "full_bare_clash_3A": 0,
        "apo_noncollapse_ok": 1, "apo_intra_domain_contacts": 2, "apo_m1_pLDDT": 88.0, "apo_m2_pLDDT": 86.0,
        "homodimer_ipTM": 0.12, "cys_cnt": 0, "sequon_cnt": 0, "m2_pro_cnt": 0, "linker_pro_cnt": 0,
        "linker_len": 10, "his6_dual_ok": 1,
    }
    assert b1.evaluate_batch1_fusion_pass(row_l10, require_full994=False) == 1
    assert b1.evaluate_batch1_fusion_pass({**row_l10, "n523_only_gly_c45": 1}, require_full994=False) == 0
    assert b1.evaluate_batch1_fusion_pass({**row_l10, "fusion_n523_gly_c45": 1}, require_full994=False) == 0

    # End-to-end Stage F1 check: C-term starts at L6 (d_n624=24), L6 & L8 fail dual -> triggers L10;
    # when L10 hits N523 on n523_only, Stage F1 forces l10_n523_gate_ok == 0 & dual_engagement_ok == 0!
    fb_chars = list("A" * 497 + "NGT" + "A" * 98 + "NGT" + "A" * (994 - 601))
    for idx in (415, 425, 435, 445, 455, 465):
        fb_chars[idx - 1] = "C"
    for idx in (555, 565, 575, 585, 615, 625, 680, 690):
        fb_chars[idx - 1] = "C"
    fb_seq = "".join(fb_chars)
    fb_json = tmp_path / "fb_l10.json"
    fb_json.write_text(json.dumps({"name": "fb", "sequences": [{"protein": {"id": "A", "sequence": fb_seq, "unpairedMsa": f">q\n{fb_seq}\n>h1\n{fb_seq}\n", "pairedMsa": "", "templates": []}}]}), encoding="utf-8")
    wt_gal = cs.GAL3C_C173S_SEQ
    gal_json = tmp_path / "gal_l10.json"
    gal_json.write_text(json.dumps({"name": "gal", "sequences": [{"protein": {"id": "B", "sequence": wt_gal, "unpairedMsa": f">q\n{wt_gal}\n" + "".join(f">h{k}\n{wt_gal}\n" for k in range(1, 7)), "pairedMsa": "", "templates": []}}]}), encoding="utf-8")
    fb_atoms = [
        {"group": "ATOM", "chain": "A", "resnum": r, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([(r - 549) * 0.6, 4.0 * math.sin(r * 0.3), 4.0 * math.cos(r * 0.3)])}
        for r in range(411, 727)
    ]
    fb_cif = _write_mini_cif(tmp_path / "fb_l10.cif", fb_atoms, block="fb")

    run_dir = tmp_path / "run_l10"
    w10.write_lineage_tsv(
        run_dir / "f0_ladder" / "m2_attenuation_ladder.tsv",
        [{
            **w10.make_lineage_fields(module_role="M2_LADDER", parent_backbone_id="bb_c", sequence_track="sol", parent_wt_id="m2_c", ladder_rung="R2_mid", mutation_set="E5A", seq=CLEAN_M2_A),
            "design_id": "m2_c_R2_mid", "active_arm": b1.ARM_V3B, "best_fusion_term": "C",
            "d_term_n624_glycent": 24.0, "is_ctl": 0, "sequence": CLEAN_M2_A, "pose_gate_ok": 1,
        }],
    )

    class _L10N523MockRunner:
        def __init__(self, **kwargs):
            pass

        def predict_json(self, payload, out_dir: Path, job_name: str):
            out_dir.mkdir(parents=True, exist_ok=True)
            seqs = payload["sequences"]
            is_apo = len(seqs) == 1
            is_n523_only = "_n523_only_" in job_name
            is_dual = "_dual_n523_n624_" in job_name
            is_l10 = "__l10_" in job_name
            b_seq = seqs[0]["protein"]["sequence"] if is_apo else seqs[1]["protein"]["sequence"]
            m2_s, m2_e = 1, len(CLEAN_M2_A)
            m1_s, m1_e = len(b_seq) - 137, len(b_seq)
            lnk_s, lnk_e = m2_e + 1, m1_s - 1

            atoms: list[dict] = []
            if not is_apo:
                t_seq = seqs[0]["protein"]["sequence"]
                fb_start = 549 if len(t_seq) == 178 else 411
                for r_loc in range(1, len(t_seq) + 1):
                    fb_r = r_loc + fb_start - 1
                    atoms.append({"group": "ATOM", "chain": "A", "resnum": r_loc, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([(fb_r - 549) * 0.6, 4.0 * math.sin(fb_r * 0.3), 4.0 * math.cos(fb_r * 0.3)])})

            # L6 and L8 fail M1 engagement (shifted away); L10 engages N624 on prim/dual BUT hits N523 on n523_only!
            m1_shift = np.zeros(3) if is_l10 else np.array([0.0, 90.0, 90.0])
            for r in range(1, len(b_seq) + 1):
                if m2_s <= r <= m2_e:
                    k = r - m2_s
                    fb_t = (560 + k) if k < 15 else (615 + (k - 15) % 10)
                    base = np.array([(fb_t - 549) * 0.6, 7.8 * math.sin(fb_t * 0.3), 7.8 * math.cos(fb_t * 0.3)])
                elif m1_s <= r <= m1_e:
                    k = r - m1_s
                    base = np.array([30.0 + (k % 10) * 0.4, 25.0 + (k // 10) * 0.3, 18.0]) + m1_shift
                else:
                    frac = (r - lnk_s) / max(1, lnk_e - lnk_s)
                    base = np.array([20.0 + 4.0 * frac, 15.0 + 3.0 * frac, 12.0])
                atoms.append({"group": "ATOM", "chain": "B", "resnum": r, "comp": "SER", "atom": "CA", "el": "C", "xyz": base})

            lig_chains = [e["ligand"]["id"] for e in seqs if "ligand" in e]
            for idx_g, cid in enumerate(lig_chains):
                if is_n523_only and is_l10:
                    g_xyz = np.array([31.5, 27.5, 18.0])  # L10 roams onto N523 in n523_only -> MUST reject!
                elif is_dual and idx_g < 12:
                    g_xyz = np.array([-40.0, -30.0, -30.0])
                else:
                    g_xyz = np.array([31.5, 27.5, 18.0])
                atoms.append({"group": "HETATM", "chain": cid, "resnum": 1, "comp": "GAL", "atom": "C1", "el": "C", "xyz": g_xyz})

            cif_p = _write_mini_cif(out_dir / f"{job_name}_model.cif", atoms, block=job_name)
            n_ch = len(seqs)
            pair_mat = [[0.0] * n_ch for _ in range(n_ch)]
            if n_ch >= 2:
                pair_mat[1][0] = pair_mat[0][1] = 0.78
                for j in range(2, n_ch):
                    pair_mat[1][j] = pair_mat[j][1] = 0.74 if is_l10 else 0.10
            summary = {"iptm": 0.74, "ptm": 0.88, "chain_iptm": [0.74] * n_ch, "chain_pair_iptm": pair_mat}
            conf = {"atom_chain_ids": [a["chain"] for a in atoms], "atom_plddts": [88.0] * len(atoms)}
            (out_dir / f"{job_name}_summary_confidences.json").write_text(json.dumps(summary), encoding="utf-8")
            (out_dir / f"{job_name}_confidences.json").write_text(json.dumps(conf), encoding="utf-8")
            return cif_p, summary, conf

    args = SimpleNamespace(
        run=str(run_dir), m2_summary_tsv="", m2_arm=b1.ARM_V3B, max_parents=1, max_loop_iters=4,
        dual_seeds=1, enable_junction_de=False, no_fail_breaker=True,
        full_bare_cif=str(fb_cif), full_bare_json=str(fb_json), arm2_a3g3f_cif=str(fb_cif),
        gal3c_msa_json=str(gal_json), jax_cache_dir=str(tmp_path / "jax_cache"),
    )
    with patch.object(hall_pred, "AF3HotRunner", _L10N523MockRunner), patch.object(
        hall_score, "compute_glyco_stereo_ok", return_value=1
    ):
        assert b1.cmd_stage_f1_linker_loop(args) == 0

    trace = gb.read_tsv(run_dir / "f1_linker" / "closed_loop_trace.tsv")
    assert [int(r["linker_len"]) for r in trace] == [6, 8, 10]
    assert trace[1]["decision_reason"] == "grow_gated_c_term_l10"
    assert int(trace[2]["n523_only_gly_c45"]) > 0
    assert trace[2]["l10_n523_gate_ok"] == "0"
    assert trace[2]["dual_engagement_ok"] == "0"


def test_m1_glyco_delta_and_gate_and_pae_decomposition() -> None:
    """Verify M1-only bare PAE decomposition (`bare_m1_prot_ipTM`) and `m1_glyco_delta >= +0.45` AND-gate."""
    # Construct synthetic PAE: Chain A (100 tok), Chain B = M2 (50 tok, binds A at PAE=2.0 A) + Linker (6 tok) + M1 (138 tok)
    n_a, n_m2, n_lnk, n_m1 = 100, 50, 6, 138
    n_tot = n_a + n_m2 + n_lnk + n_m1
    tok_chains = ["A"] * n_a + ["B"] * (n_m2 + n_lnk + n_m1)
    tok_res = list(range(1, n_a + 1)) + list(range(1, n_m2 + n_lnk + n_m1 + 1))
    m1_range = (n_m2 + n_lnk + 1, n_m2 + n_lnk + n_m1)

    # Case 1: M2 binds bare Factor C strongly (PAE=2.0 A), M1 does NOT touch bare Factor C (PAE=26.0 A)
    pae_clean = np.full((n_tot, n_tot), 26.0, dtype=np.float64)
    np.fill_diagonal(pae_clean, 0.5)
    pae_clean[:n_a, n_a : n_a + n_m2] = 2.0
    pae_clean[n_a : n_a + n_m2, :n_a] = 2.0
    bare_m1_clean = b1.compute_m1_bare_prot_iptm(
        {"token_chain_ids": tok_chains, "token_res_ids": tok_res, "pae": pae_clean.tolist()},
        m1_range=m1_range,
    )
    assert bare_m1_clean < 0.12  # M2 bare binding does NOT pollute bare_m1_prot_ipTM!

    # Case 2: M1 sticks non-specifically to bare Factor C (PAE=4.0 A)
    pae_sticky = pae_clean.copy()
    m1_s = n_a + n_m2 + n_lnk
    pae_sticky[:n_a, m1_s:] = 4.0
    pae_sticky[m1_s:, :n_a] = 4.0
    bare_m1_sticky = b1.compute_m1_bare_prot_iptm(
        {"token_chain_ids": tok_chains, "token_res_ids": tok_res, "pae": pae_sticky.tolist()},
        m1_range=m1_range,
    )
    assert bare_m1_sticky > 0.65

    # Exact M1 Glyco AND-Gate: m1_glyco_delta >= +0.45, dual_m1_glyco_ipTM >= 0.60, bare_m1_prot_c45 <= 10
    base = {
        "is_ctl": 0, "control_type": "", "active_arm": b1.ARM_V3B, "best_fusion_term": "C",
        "dual_engagement_ok": 1, "m2_sushi4_c45": 14, "m2_sushi5c_c45": 8,
        "m1_n624_gly_c45": 20, "fusion_n523_gly_c45": 0, "fusion_ctld_c45": 0, "n523_only_gly_c45": 0,
        "bare_prot_ipTM": 0.84, "dual_prot_ipTM": 0.72,  # bare prot_ipTM drop MUST NOT gate!
        "dual_m1_glyco_ipTM": 0.72, "bare_m1_prot_ipTM": bare_m1_clean,
        "m1_glyco_delta": round(0.72 - bare_m1_clean, 4),
        "stretch_frac": 0.62, "bare_m1_prot_c45": 2, "full_bare_clash_3A": 0,
        "apo_noncollapse_ok": 1, "apo_intra_domain_contacts": 2, "apo_m1_pLDDT": 88.0, "apo_m2_pLDDT": 86.0,
        "homodimer_ipTM": 0.12, "cys_cnt": 0, "sequon_cnt": 0, "m2_pro_cnt": 0, "linker_pro_cnt": 0,
        "linker_len": 6,
    }
    assert b1.evaluate_batch1_fusion_pass(base, require_full994=False) == 1
    assert b1.evaluate_batch1_fusion_pass({**base, "m1_glyco_delta": 0.45}, require_full994=False) == 1
    assert b1.evaluate_batch1_fusion_pass({**base, "m1_glyco_delta": 0.4499}, require_full994=False) == 0
    assert b1.evaluate_batch1_fusion_pass(
        {**base, "bare_m1_prot_ipTM": bare_m1_sticky, "m1_glyco_delta": round(0.72 - bare_m1_sticky, 4)},
        require_full994=False,
    ) == 0
    assert b1.evaluate_batch1_fusion_pass({**base, "bare_m1_prot_c45": 11}, require_full994=False) == 0


def test_junction_de_mutator_locks_cores_preserves_9_pros_and_msa_padding() -> None:
    """Verify Junction DE NEVER touches domain cores, NEVER creates Cys/Pro/sequon on linker/M2, preserves exact 9 native Pros."""
    wt_gal = cs.GAL3C_C173S_SEQ
    gal_payload = {
        "name": "wt_gal3c",
        "sequences": [{
            "protein": {
                "id": "B", "sequence": wt_gal,
                "unpairedMsa": f">query\n{wt_gal}\n" + "".join(f">hom{k}\nab{wt_gal[:40]}xyz{wt_gal[40:]}\n" for k in range(1, 7)),
                "pairedMsa": "", "templates": [],
            }
        }],
    }
    rng = np.random.default_rng(1234)
    for term, m2_src in (("C", CLEAN_M2_A), ("N", CLEAN_M2_B)):
        seen: set[tuple[str, str, str]] = set()
        cur_m2, cur_lnk, cur_m1 = m2_src, "GGGSGGGS", wt_gal
        for _ in range(30):
            new_m2, new_lnk, new_m1 = b1.mutate_fusion_junction_and_linker(
                m2_seq=cur_m2, linker_seq=cur_lnk, m1_seq=cur_m1,
                best_fusion_term=term, rng=rng, seen_keys=seen,
            )
            seen.add((new_m2, new_lnk, new_m1))
            # Linker bounds & safe alphabet
            assert 6 <= len(new_lnk) <= 12
            assert set(new_lnk) <= set(b1.JUNCTION_DE_ALPHABET)
            # Domain cores strictly locked!
            if term == "C":
                assert new_m2[:-3] == m2_src[:-3]
                assert new_m1[3:] == wt_gal[3:]
            else:
                assert new_m2[3:] == m2_src[3:]
                assert new_m1[:-3] == wt_gal[:-3]
            # Strict 0/0/0 on M2 + linker & exact 9 native Gal3C Prolines on assembled fusion
            assert w10.count_seq_hygiene(new_m2)["hygiene_000_ok"] == 1
            assert w10.count_seq_hygiene(new_lnk)["hygiene_000_ok"] == 1
            fus = b1.assemble_batch1_fusion(
                design_id=f"WT_LECTIN-Gal3C__de_{term}",
                m2_seq=new_m2, m2_parent_bb="bb", m2_parent_wt="wt",
                ladder_rung="R2_mid", mutation_set="E5A", linker_len=len(new_lnk),
                best_fusion_term=term, custom_linker_seq=new_lnk, custom_m1_seq=new_m1, is_junction_de=1,
            )
            assert fus["cys_cnt"] == 0 and fus["sequon_cnt"] == 0
            assert fus["m2_pro_cnt"] == 0 and fus["linker_pro_cnt"] == 0 and fus["pro_cnt"] == 9
            # Chimeric MSA masks any mutated ±3 aa Gal3C junction columns without error
            unp, _, tpl = b1.build_chimeric_fusion_msa_fields(
                gal_payload, full_fusion_seq=fus["sequence"],
                m1_start_1based=fus["m1_start"], m1_end_1based=fus["m1_end"],
            )
            assert tpl == []
            recs = hall_pred.parse_a3m(unp)
            assert recs[0][1] == fus["sequence"]
            cur_m2, cur_lnk, cur_m1 = new_m2, new_lnk, new_m1

    # Illegal Gal3C core mutation MUST raise ValueError in both assemble_batch1_fusion and build_chimeric_fusion_msa_fields
    bad_core_m1 = wt_gal[:50] + ("A" if wt_gal[50] != "A" else "S") + wt_gal[51:]
    with pytest.raises(ValueError, match="locked Gal3C core"):
        b1.assemble_batch1_fusion(
            design_id="bad_core", m2_seq=CLEAN_M2_A, m2_parent_bb="b", m2_parent_wt="w",
            ladder_rung="R2_mid", mutation_set="E5A", linker_len=8, best_fusion_term="C",
            custom_linker_seq="GGGSGGGS", custom_m1_seq=bad_core_m1, is_junction_de=1,
        )
    with pytest.raises(ValueError, match="outside ±3 aa junction"):
        b1.build_chimeric_fusion_msa_fields(
            gal_payload, full_fusion_seq=CLEAN_M2_A + "GGGSGGGS" + bad_core_m1,
            m1_start_1based=len(CLEAN_M2_A) + 9, m1_end_1based=len(CLEAN_M2_A) + 8 + len(wt_gal),
        )

    # Exact Junction DE fitness formula
    assert b1.compute_junction_de_fitness({
        "dual_engagement_ok": 1, "m1_glyco_ipTM": 0.72, "prot_ipTM": 0.80,
        "fusion_n523_gly_c45": 0, "apo_intra_domain_contacts": 4,
    }) == pytest.approx(2.52)
    assert b1.compute_junction_de_fitness({
        "dual_engagement_ok": 0, "m1_glyco_ipTM": 0.50, "prot_ipTM": 0.70,
        "fusion_n523_gly_c45": 2, "apo_intra_domain_contacts": 15,
    }) == pytest.approx(-1.30)


def test_stage_f1_junction_de_fallback_bounded_and_recovers_failed_bb(tmp_path: Path) -> None:
    """Verify Stage F1 triggers bounded Junction DE ONLY when closed-loop L4..L10 fails, obeys eval cap, and rescues BB."""
    fb_chars = list("A" * 497 + "NGT" + "A" * 98 + "NGT" + "A" * (994 - 601))
    for idx in (415, 425, 435, 445, 455, 465):
        fb_chars[idx - 1] = "C"
    for idx in (555, 565, 575, 585, 615, 625, 680, 690):
        fb_chars[idx - 1] = "C"
    fb_seq = "".join(fb_chars)
    fb_json = tmp_path / "fb_de.json"
    fb_json.write_text(json.dumps({"name": "fb", "sequences": [{"protein": {"id": "A", "sequence": fb_seq, "unpairedMsa": f">q\n{fb_seq}\n>h1\n{fb_seq}\n", "pairedMsa": "", "templates": []}}]}), encoding="utf-8")
    wt_gal = cs.GAL3C_C173S_SEQ
    gal_json = tmp_path / "gal_de.json"
    gal_json.write_text(json.dumps({"name": "gal", "sequences": [{"protein": {"id": "B", "sequence": wt_gal, "unpairedMsa": f">q\n{wt_gal}\n" + "".join(f">h{k}\n{wt_gal}\n" for k in range(1, 7)), "pairedMsa": "", "templates": []}}]}), encoding="utf-8")
    fb_atoms = [
        {"group": "ATOM", "chain": "A", "resnum": r, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([(r - 549) * 0.6, 4.0 * math.sin(r * 0.3), 4.0 * math.cos(r * 0.3)])}
        for r in range(411, 727)
    ]
    fb_cif = _write_mini_cif(tmp_path / "fb_de.cif", fb_atoms, block="fb")

    run_dir = tmp_path / "run_de"
    w10.write_lineage_tsv(
        run_dir / "f0_ladder" / "m2_attenuation_ladder.tsv",
        [{
            **w10.make_lineage_fields(module_role="M2_LADDER", parent_backbone_id="bb_de", sequence_track="sol", parent_wt_id="m2_de", ladder_rung="R2_mid", mutation_set="E5A", seq=CLEAN_M2_A),
            "design_id": "m2_de_R2_mid", "active_arm": b1.ARM_V3B, "best_fusion_term": "C",
            "d_term_n624_glycent": 24.0, "is_ctl": 0, "sequence": CLEAN_M2_A, "pose_gate_ok": 1,
        }],
    )

    class _DEMockRunner:
        def __init__(self, **kwargs):
            pass

        def predict_json(self, payload, out_dir: Path, job_name: str):
            out_dir.mkdir(parents=True, exist_ok=True)
            seqs = payload["sequences"]
            is_apo = len(seqs) == 1
            is_de = "__deg" in job_name
            is_dual = "_dual_n523_n624_" in job_name
            is_n523_only = "_n523_only_" in job_name
            b_seq = seqs[0]["protein"]["sequence"] if is_apo else seqs[1]["protein"]["sequence"]
            m2_s, m2_e = 1, len(CLEAN_M2_A)
            m1_s, m1_e = len(b_seq) - 137, len(b_seq)
            lnk_s, lnk_e = m2_e + 1, m1_s - 1

            atoms: list[dict] = []
            if not is_apo:
                t_seq = seqs[0]["protein"]["sequence"]
                fb_start = 549 if len(t_seq) == 178 else 411
                for r_loc in range(1, len(t_seq) + 1):
                    fb_r = r_loc + fb_start - 1
                    atoms.append({"group": "ATOM", "chain": "A", "resnum": r_loc, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([(fb_r - 549) * 0.6, 4.0 * math.sin(fb_r * 0.3), 4.0 * math.cos(fb_r * 0.3)])})

            # Standard L6/L8/L10 fail M1 engagement; DE variant recovers clean dual engagement & apo non-collapse!
            m1_shift = np.zeros(3) if is_de else np.array([0.0, 90.0, 90.0])
            for r in range(1, len(b_seq) + 1):
                if m2_s <= r <= m2_e:
                    k = r - m2_s
                    fb_t = (560 + k) if k < 15 else (615 + (k - 15) % 10)
                    base = np.array([(fb_t - 549) * 0.6, 7.8 * math.sin(fb_t * 0.3), 7.8 * math.cos(fb_t * 0.3)])
                elif m1_s <= r <= m1_e:
                    k = r - m1_s
                    base = np.array([30.0 + (k % 10) * 0.4, 25.0 + (k // 10) * 0.3, 18.0]) + m1_shift
                else:
                    frac = (r - lnk_s) / max(1, lnk_e - lnk_s)
                    base = np.array([20.0 + 4.0 * frac, 15.0 + 3.0 * frac, 12.0])
                atoms.append({"group": "ATOM", "chain": "B", "resnum": r, "comp": "SER", "atom": "CA", "el": "C", "xyz": base})

            lig_chains = [e["ligand"]["id"] for e in seqs if "ligand" in e]
            for idx_g, cid in enumerate(lig_chains):
                if is_n523_only or (is_dual and idx_g < 12):
                    g_xyz = np.array([-40.0, -30.0, -30.0])
                else:
                    g_xyz = np.array([31.5, 27.5, 18.0])
                atoms.append({"group": "HETATM", "chain": cid, "resnum": 1, "comp": "GAL", "atom": "C1", "el": "C", "xyz": g_xyz})

            cif_p = _write_mini_cif(out_dir / f"{job_name}_model.cif", atoms, block=job_name)
            n_ch = len(seqs)
            pair_mat = [[0.0] * n_ch for _ in range(n_ch)]
            if n_ch >= 2:
                pair_mat[1][0] = pair_mat[0][1] = 0.78
                for j in range(2, n_ch):
                    pair_mat[1][j] = pair_mat[j][1] = 0.74 if is_de else 0.10
            summary = {"iptm": 0.74 if is_de else 0.10, "ptm": 0.88, "chain_iptm": [0.74] * n_ch, "chain_pair_iptm": pair_mat}
            conf = {"atom_chain_ids": [a["chain"] for a in atoms], "atom_plddts": [88.0] * len(atoms)}
            (out_dir / f"{job_name}_summary_confidences.json").write_text(json.dumps(summary), encoding="utf-8")
            (out_dir / f"{job_name}_confidences.json").write_text(json.dumps(conf), encoding="utf-8")
            return cif_p, summary, conf

    args = SimpleNamespace(
        run=str(run_dir), m2_summary_tsv="", m2_arm=b1.ARM_V3B, max_parents=1, max_loop_iters=4,
        dual_seeds=1, enable_junction_de=True, de_gens=2, de_pop=3, de_seed=7, no_fail_breaker=False,
        full_bare_cif=str(fb_cif), full_bare_json=str(fb_json), arm2_a3g3f_cif=str(fb_cif),
        gal3c_msa_json=str(gal_json), jax_cache_dir=str(tmp_path / "jax_cache"),
    )
    with patch.object(hall_pred, "AF3HotRunner", _DEMockRunner), patch.object(
        hall_score, "compute_glyco_stereo_ok", return_value=1
    ):
        assert b1.cmd_stage_f1_linker_loop(args) == 0

    de_trace = gb.read_tsv(run_dir / "f1_linker" / "junction_de_trace.tsv")
    opt = gb.read_tsv(run_dir / "f1_linker" / "f1_optimal_linkers.tsv")
    brk = json.loads((run_dir / "f1_linker" / "f1_breaker.json").read_text(encoding="utf-8"))
    assert 1 <= len(de_trace) <= 6  # strictly bounded by de_gens * de_pop (2 * 3 = 6)
    assert len(opt) == 1 and opt[0]["is_junction_de"] == "1" and opt[0]["dual_engagement_ok"] == "1"
    assert brk["f1_breaker_pass"] is True and brk["n_junction_de_selected"] == 1


def test_argon_wt_lectin_pro_waiver_accepts_junction_de_and_rejects_extra_pro(tmp_path: Path) -> None:
    """Regression: `argon_audit.py --allow-wt-lectin-pro` accepts locked 132-aa Gal3C core (`LIV->AAA`) and rejects any Pro in 0..2/linker/M2."""
    wt_gal = cs.GAL3C_C173S_SEQ
    de_gal = "AAA" + wt_gal[3:]  # Mutated Gal3C 0..2 junction (LIV -> AAA), locked 132-aa core intact!
    fus_ok = b1.assemble_batch1_fusion(
        design_id="WT_LECTIN-Gal3C__m2_de_R2__L8_DE",
        m2_seq=CLEAN_M2_A,
        m2_parent_bb="bb_de",
        m2_parent_wt="m2_de",
        ladder_rung="R2_mid",
        mutation_set="E5A",
        linker_len=8,
        best_fusion_term="C",
        custom_linker_seq="GGSGGSGS",
        custom_m1_seq=de_gal,
        is_junction_de=1,
    )
    ok_tsv = tmp_path / "de_ok.tsv"
    w10.write_lineage_tsv(ok_tsv, [fus_ok])
    p_ok = subprocess.run(
        [
            sys.executable, str(ARGON_AUDIT),
            "--check-sequences", str(ok_tsv),
            "--name-col", "design_id",
            "--forbid-sequon",
            "--allow-wt-lectin-pro",
        ],
        capture_output=True, text=True,
    )
    assert p_ok.returncode == 0, f"Junction DE fusion unexpectedly failed argon audit:\n{p_ok.stdout}\n{p_ok.stderr}"

    # Introducing Pro in Gal3C 0..2 junction, linker, or M2 MUST FAIL (exit != 0)!
    bad_cases = [
        ("bad_gal3c_junc_pro", CLEAN_M2_A + "GGSGGSGS" + ("PAA" + wt_gal[3:])),
        ("bad_linker_pro", CLEAN_M2_A + "GGPGGSGS" + de_gal),
        ("bad_m2_pro", ("P" + CLEAN_M2_A[1:]) + "GGSGGSGS" + de_gal),
    ]
    for tag, bad_seq in bad_cases:
        bad_tsv = tmp_path / f"{tag}.tsv"
        w10.write_lineage_tsv(
            bad_tsv,
            [{"design_id": f"WT_LECTIN-Gal3C__{tag}", "sequence": bad_seq, "m2_pro_cnt": 0, "linker_pro_cnt": 0}],
        )
        p_bad = subprocess.run(
            [
                sys.executable, str(ARGON_AUDIT),
                "--check-sequences", str(bad_tsv),
                "--name-col", "design_id",
                "--forbid-sequon",
                "--allow-wt-lectin-pro",
            ],
            capture_output=True, text=True,
        )
        assert p_bad.returncode != 0, f"{tag} MUST fail argon --allow-wt-lectin-pro audit!"


def test_pan_interface_r5_ctl_and_pose_gate() -> None:
    """Verify pan-interface R5_ctl mutates 10-12 spread interface residues (0/0/0) and pose gate handles displaced unbound controls."""
    wt_099 = "VTLTATASETSVTLSVTGLEDGKYELQFTNGDTFSASTTIEAKNGKAETTITGLQSGSTYTFELIKDGKVLATVTVTTL"
    assert len(wt_099) == 79 and w10.count_seq_hygiene(wt_099)["hygiene_000_ok"] == 1

    # Case 1: 18 core interface positions -> picks 12 spread from start to end of binding face (not clustered in core[:6])
    core_18 = [5, 8, 12, 16, 20, 27, 32, 34, 35, 36, 37, 45, 51, 55, 60, 66, 71, 76]
    rim_extra = [{"resnum": 3}, {"resnum": 10}, {"resnum": 40}, {"resnum": 78}]
    r5 = b1.build_pan_interface_r5_ctl(wt_099, core_positions=core_18, rim_residues=rim_extra)
    assert r5["is_r5_ctl"] is True
    assert 10 <= r5["n_mut"] <= 12
    hyg = w10.count_seq_hygiene(r5["sequence"])
    assert hyg["hygiene_000_ok"] == 1 and hyg["cys_cnt"] == 0 and hyg["pro_cnt"] == 0 and hyg["sequon_cnt"] == 0
    mut_pos = [p for p, _, _ in r5["mut_tuple"]]
    assert mut_pos[0] == core_18[0] and mut_pos[-1] == core_18[-1]
    assert set(mut_pos) <= set(core_18)
    assert all(new_aa in ("E", "D", "K", "A") for _, _, new_aa in r5["mut_tuple"])

    # Case 2: Few core positions (< 10) -> extends cleanly with rim residues to reach 10-12 muts
    core_6 = [10, 20, 30, 40, 50, 60]
    rim_8 = [{"resnum": r} for r in (4, 15, 25, 35, 45, 55, 65, 75)]
    r5_ext = b1.build_pan_interface_r5_ctl(wt_099, core_positions=core_6, rim_residues=rim_8)
    assert 10 <= r5_ext["n_mut"] <= 12
    assert set(core_6) <= {p for p, _, _ in r5_ext["mut_tuple"]}
    assert w10.count_seq_hygiene(r5_ext["sequence"])["hygiene_000_ok"] == 1

    # Stage F0c R5_ctl pose gate: ip < 0.35 and (anc_c == 0 or pose_rmsd > 5.0)
    assert b1.evaluate_f0_r5_ctl_pose_gate(0.08, anc_c=15, pose_rmsd=35.0) == 1
    assert b1.evaluate_f0_r5_ctl_pose_gate(0.08, anc_c=0, pose_rmsd=2.0) == 1
    assert b1.evaluate_f0_r5_ctl_pose_gate(0.49, anc_c=60, pose_rmsd=40.8) == 0
    assert b1.evaluate_f0_r5_ctl_pose_gate(0.35, anc_c=0, pose_rmsd=40.0) == 0
    assert b1.evaluate_f0_r5_ctl_pose_gate(0.20, anc_c=12, pose_rmsd=1.8) == 0


def test_m2_vs_m1_ctld_split_411_crop_exclusion_full994_22a_and_de_penalties(tmp_path: Path) -> None:
    """Verify m2_ctld_c45 vs m1_ctld_c45 gating, 411..726 static CTLD exclusion, full994 2.2 A cutoff, and DE fitness penalties."""
    # Synthetic full_bare Chain A (1..994) along extended x-axis with small non-collinear y/z wave for stable Kabsch
    fb_atoms: list[dict] = [
        {
            "group": "ATOM", "chain": "A", "resnum": r, "comp": "ALA", "atom": "CA", "el": "C",
            "xyz": np.array([float(r) * 3.8, 2.0 * math.sin(r * 0.2), 2.0 * math.cos(r * 0.2)], dtype=np.float64),
        }
        for r in range(1, 995)
    ]
    fb_xyz = {int(a["resnum"]): a["xyz"] for a in fb_atoms}

    # Build 411..726 crop where truncated CTLD (411..548) hinges +15 A in +y relative to rigid full_bare!
    crop_411_atoms: list[dict] = []
    for r in range(411, 727):
        pt = fb_xyz[r].copy()
        if r <= 548:
            pt = pt + np.array([0.0, 15.0, 0.0])  # hinged CTLD!
        crop_411_atoms.append({"group": "ATOM", "chain": "A", "resnum": r - 411 + 1, "comp": "ALA", "atom": "CA", "el": "C", "xyz": pt})

    def _build_and_score_411(tag: str, *, m1_hits_hinged_ctld: bool, m2_hits_hinged_ctld: bool, m1_at_static_ctld: bool = False, m1_hits_lccl: bool = False, m1_holo_ctld_clash_22a: bool = False) -> dict:
        b_atoms: list[dict] = []
        # M2 (res 1..20): 12 atoms near Sushi4 (560) and 8 near Sushi5_core (620), all at 3.3 A (no clash)
        for i in range(1, 13):
            b_atoms.append({"group": "ATOM", "chain": "B", "resnum": i, "comp": "SER", "atom": "CA", "el": "C", "xyz": fb_xyz[560] + np.array([0.05 * i, 3.3, 0.0])})
        for i in range(13, 21):
            pt = (fb_xyz[450] + np.array([0.0, 15.0 + 3.5, 0.0])) if (m2_hits_hinged_ctld and i == 20) else (fb_xyz[620] + np.array([0.05 * i, 3.3, 0.0]))
            b_atoms.append({"group": "ATOM", "chain": "B", "resnum": i, "comp": "SER", "atom": "CA", "el": "C", "xyz": pt})
        # Linker (res 21..22)
        b_atoms.append({"group": "ATOM", "chain": "B", "resnum": 21, "comp": "GLY", "atom": "CA", "el": "C", "xyz": fb_xyz[620] + np.array([0.0, 10.0, 0.0])})
        b_atoms.append({"group": "ATOM", "chain": "B", "resnum": 22, "comp": "GLY", "atom": "CA", "el": "C", "xyz": fb_xyz[620] + np.array([0.0, 13.0, 0.0])})
        # M1 (res 23..42): 20 atoms near N624 sugar (chain O in dual mode)
        n624_center = np.array([2500.0, 50.0, 0.0])
        for i in range(23, 43):
            pt = n624_center + np.array([0.05 * (i - 23), 3.0, 0.0])
            if i == 42 and m1_hits_hinged_ctld:
                pt = fb_xyz[450] + np.array([0.0, 15.0 + 3.4, 0.0])  # touches hinged CTLD at 3.4 A (contact, no clash)
            elif i == 42 and m1_at_static_ctld:
                pt = fb_xyz[450] + np.array([0.0, 2.5, 0.0])          # overlaps STATIC rigid-apo CTLD position (must NOT clash on 411..726!)
            elif i == 42 and m1_hits_lccl:
                pt = fb_xyz[350] + np.array([0.0, 2.6, 0.0])          # overlaps missing LCCL res 350 at 2.6 A (MUST clash at 3.0 A!)
            elif i == 42 and m1_holo_ctld_clash_22a:
                pt = fb_xyz[450] + np.array([0.0, 15.0 + 1.9, 0.0])   # overlaps HOLO CTLD at 1.9 A (MUST clash at 2.2 A!)
            b_atoms.append({"group": "ATOM", "chain": "B", "resnum": i, "comp": "TRP", "atom": "CA", "el": "C", "xyz": pt})
        # Dual sugars: N523 chain C far away, N624 chain O at n624_center
        sug = [
            {"group": "HETATM", "chain": "C", "resnum": 1, "comp": "GAL", "atom": "C1", "el": "C", "xyz": np.array([-500.0, 0.0, 0.0])},
            {"group": "HETATM", "chain": "O", "resnum": 1, "comp": "GAL", "atom": "C1", "el": "C", "xyz": n624_center},
        ]
        cif = _write_mini_cif(tmp_path / f"{tag}.cif", crop_411_atoms + b_atoms + sug)
        pm = [[0.0] * 26 for _ in range(26)]
        pm[0][1] = pm[1][0] = 0.78
        for j in range(14, 26):
            pm[1][j] = pm[j][1] = 0.72
        sm = {"iptm": 0.75, "ptm": 0.85, "chain_iptm": [0.75] * 26, "chain_pair_iptm": pm}
        cf = {"atom_chain_ids": ["A"] * len(crop_411_atoms) + ["B"] * len(b_atoms) + ["C", "O"], "atom_plddts": [88.0] * (len(crop_411_atoms) + len(b_atoms) + 2)}
        return b1.score_batch1_fusion_complex(
            cif_path=cif, summary=sm, confidences=cf, active_arm=b1.ARM_V3B,
            target_fb_start=411, glycan_mode="dual",
            m2_range=(1, 20), m1_range=(23, 42), linker_range=(21, 22),
            full_bare_atoms=fb_atoms,
        )

    # 1) m2_ctld_c45==0 with m1_ctld_c45>0 -> dual_engagement_ok == 1!
    sc_m1_ctld = _build_and_score_411("m1_ctld_ok", m1_hits_hinged_ctld=True, m2_hits_hinged_ctld=False)
    assert sc_m1_ctld["m2_ctld_c45"] == 0 and sc_m1_ctld["m1_ctld_c45"] >= 1 and sc_m1_ctld["fusion_ctld_c45"] >= 1
    assert sc_m1_ctld["dual_engagement_ok"] == 1

    # 2) m2_ctld_c45>0 -> dual_engagement_ok == 0!
    sc_m2_ctld = _build_and_score_411("m2_ctld_bad", m1_hits_hinged_ctld=False, m2_hits_hinged_ctld=True)
    assert sc_m2_ctld["m2_ctld_c45"] >= 1 and sc_m2_ctld["dual_engagement_ok"] == 0

    # 3) 411..726 excludes (411, 726) from static full_bare superposition (no double-counting hinged CTLD),
    #    but STILL flags missing LCCL at 3.0 A and holo CTLD at 2.2 A!
    sc_static_ctld = _build_and_score_411("static_ctld_excl", m1_hits_hinged_ctld=False, m2_hits_hinged_ctld=False, m1_at_static_ctld=True)
    assert sc_static_ctld["full_bare_ext_clash_3A"] == 0 and sc_static_ctld["full_bare_clash_3A"] == 0
    sc_lccl = _build_and_score_411("lccl_clash", m1_hits_hinged_ctld=False, m2_hits_hinged_ctld=False, m1_hits_lccl=True)
    assert sc_lccl["full_bare_ext_clash_3A"] >= 1 and sc_lccl["full_bare_clash_3A"] >= 1
    sc_holo_22 = _build_and_score_411("holo_ctld_22a", m1_hits_hinged_ctld=False, m2_hits_hinged_ctld=False, m1_holo_ctld_clash_22a=True)
    assert sc_holo_22["intra_anchor_clash_22A"] >= 1 and sc_holo_22["full_bare_clash_3A"] >= 1

    # 4) evaluate_batch1_fusion_pass accepts m2_ctld_c45==0 even if fusion_ctld_c45>0, rejects m2_ctld_c45>0,
    #    and falls back to fusion_ctld_c45==0 when m2_ctld_c45 is omitted!
    base_pass = {
        "is_ctl": 0, "control_type": "", "active_arm": b1.ARM_V3B, "best_fusion_term": "C",
        "dual_engagement_ok": 1, "m2_sushi4_c45": 14, "m2_sushi5c_c45": 9,
        "m1_n624_gly_c45": 22, "fusion_n523_gly_c45": 0, "m2_ctld_c45": 0, "fusion_ctld_c45": 45,
        "n523_only_gly_c45": 0, "dual_prot_ipTM": 0.72, "dual_m1_glyco_ipTM": 0.68,
        "m1_glyco_delta": 0.55, "stretch_frac": 0.65, "bare_m1_prot_c45": 2,
        "full_bare_clash_3A": 0, "apo_noncollapse_ok": 1, "apo_intra_domain_contacts": 4,
        "apo_m1_pLDDT": 88.0, "apo_m2_pLDDT": 82.0, "homodimer_ipTM": 0.12,
        "cys_cnt": 0, "sequon_cnt": 0, "m2_pro_cnt": 0, "linker_pro_cnt": 0, "linker_len": 8,
    }
    assert b1.evaluate_batch1_fusion_pass(base_pass) == 1
    assert b1.evaluate_batch1_fusion_pass({**base_pass, "m2_ctld_c45": 3}) == 0
    legacy_row = {k: v for k, v in base_pass.items() if k != "m2_ctld_c45"}
    assert b1.evaluate_batch1_fusion_pass(legacy_row) == 0  # fusion_ctld_c45=45 rejects when m2_ctld_c45 absent
    assert b1.evaluate_batch1_fusion_pass({**legacy_row, "fusion_ctld_c45": 0}) == 1

    # 5) compute_junction_de_fitness penalizes m2_ctld_c45 > 0 (-1.0) and full_bare_clash_3A > 0 (-0.5)
    f_clean = b1.compute_junction_de_fitness({"dual_engagement_ok": 1, "dual_m1_glyco_ipTM": 0.60, "dual_prot_ipTM": 0.70, "m2_ctld_c45": 0, "full_bare_clash_3A": 0})
    f_ctld = b1.compute_junction_de_fitness({"dual_engagement_ok": 1, "dual_m1_glyco_ipTM": 0.60, "dual_prot_ipTM": 0.70, "m2_ctld_c45": 4, "full_bare_clash_3A": 0})
    f_clash = b1.compute_junction_de_fitness({"dual_engagement_ok": 1, "dual_m1_glyco_ipTM": 0.60, "dual_prot_ipTM": 0.70, "m2_ctld_c45": 0, "full_bare_clash_3A": 3})
    f_both = b1.compute_junction_de_fitness({"dual_engagement_ok": 1, "dual_m1_glyco_ipTM": 0.60, "dual_prot_ipTM": 0.70, "m2_ctld_c45": 4, "full_bare_clash_3A": 3})
    assert f_clean == pytest.approx(2.30)
    assert f_ctld == pytest.approx(1.30)
    assert f_clash == pytest.approx(1.80)
    assert f_both == pytest.approx(0.80)


