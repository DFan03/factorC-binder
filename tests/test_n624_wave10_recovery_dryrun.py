#!/usr/bin/env python3
"""Unit tests for Wave 10 M1 & M2 Recovery Dry-Run Pipeline (`n624_wave10_recovery_dryrun.py`)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DESIGN_DIR = REPO_ROOT / "scripts" / "design"
COLAB_DIR = REPO_ROOT / "scripts" / "colab"
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(DESIGN_DIR), str(COLAB_DIR), str(HALL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import n624_wave10_colab_scorer as cs  # noqa: E402
import n624_wave10_dryrun as w10  # noqa: E402
import n624_wave10_recovery_dryrun as rec  # noqa: E402

ARGON_AUDIT = REPO_ROOT / "agents" / "argon-reviewer" / "tools" / "argon_audit.py"
RUNNER_SH = REPO_ROOT / "scripts" / "server" / "run_n624_wave10_recovery_dryrun.sh"
REC_PY = REPO_ROOT / "scripts" / "design" / "n624_wave10_recovery_dryrun.py"


def test_dry_check_and_configs_pass(capsys: pytest.CaptureFixture[str]) -> None:
    rc = rec.main(["--dry-check"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "DRY CHECK PASSED" in out
    assert "s01_035_r5_ctl" in out
    assert "ntf2_04_scrambled_ctl" in out
    assert "w_glycan_iptm=2.0" in out
    assert "w_protein_iptm_pen=1.5" in out

    # Verify exact Track A1 & Track B config weights from WAVE10_M1_M2_RECOVERY_SPEC.md
    dummy_s4 = "A" * 50 + "NGT" + "A" * 31
    cfg_a1 = rec.build_a1_af3_hall_config(
        design_id="a1_t",
        binder_seq=rec.A1_SEEDS[0]["sequence"],
        s4_crop_seq=dummy_s4,
        full_bare_json=Path("<DATA_ROOT>/tmp/fb.json"),
        full_bare_cif=Path("<DATA_ROOT>/tmp/fb.cif"),
        out_dir=Path("<DATA_ROOT>/tmp/a1"),
        jax_cache_dir=Path("<DATA_ROOT>/tmp/jax"),
        mcmc_seed=11,
    )
    assert cfg_a1["losses"] == "protein_iptm,ipsae_min,plddt,ctld_clash,rg,solubility"
    assert cfg_a1["loss_weights"] == "2.0,1.0,0.4,0.25,0.3,0.4"
    assert cfg_a1["ctld_s4_ref_range"] == [549, 611]
    assert cfg_a1["ctld_pred_s4_range"] == [1, 63]
    assert cfg_a1["steps"] == 50

    cfg_b1 = rec.build_b_af3_hall_config(
        design_id="b1_t",
        arm="B1",
        binder_seq=rec.B_SEEDS[0]["sequence"],
        s4_crop_seq=dummy_s4,
        full_bare_json=Path("<DATA_ROOT>/tmp/fb.json"),
        full_bare_cif=Path("<DATA_ROOT>/tmp/fb.cif"),
        out_dir=Path("<DATA_ROOT>/tmp/b1"),
        jax_cache_dir=Path("<DATA_ROOT>/tmp/jax"),
        mcmc_seed=21,
        mask_exclude=[5, 12, 40],
    )
    assert cfg_b1["mask_mode"] == "surface"
    assert cfg_b1["mask_exclude"] == [5, 12, 40]
    assert cfg_b1["mutation_method"] == "blosum"
    assert cfg_b1["lazy_bare_interval"] == 3
    assert cfg_b1["sushi4_max_contacts"] == 0
    assert cfg_b1["w1_ipsae_glyco"] == 0.0
    assert cfg_b1["w3_delta_ipsae"] == 0.0
    assert cfg_b1["w5_rmsd_core"] == 0.0

    cfg_b2 = rec.build_b_af3_hall_config(
        design_id="b2_t",
        arm="B2",
        binder_seq=rec.B_SEEDS[1]["sequence"],
        s4_crop_seq=dummy_s4,
        full_bare_json=Path("<DATA_ROOT>/tmp/fb.json"),
        full_bare_cif=Path("<DATA_ROOT>/tmp/fb.cif"),
        out_dir=Path("<DATA_ROOT>/tmp/b2"),
        jax_cache_dir=Path("<DATA_ROOT>/tmp/jax"),
        mcmc_seed=24,
    )
    assert cfg_b2["mask_mode"] == "all"
    assert cfg_b2["mask_exclude"] is None
    assert cfg_b2["mutation_method"] == "carb_blosum"


def test_patch_gal3c_r186s_msa_pos73_and_empty_templates(tmp_path: Path) -> None:
    """Verify R186S MSA patch mutates ONLY query row 0 pos 73 (R->S), keeps homologs intact, and clears templates."""
    wt_seq = cs.GAL3C_C173S_SEQ
    assert wt_seq[73] == "R"
    # Build synthetic WT Gal-3C data JSON with 3 homolog rows (incl. lowercase insertions in homolog) + 1 WT template
    homolog1 = wt_seq[:10] + "aa" + wt_seq[10:]
    homolog2 = wt_seq
    unpaired_a3m = f">query\n{wt_seq}\n>hom1\n{homolog1}\n>hom2\n{homolog2}\n"
    paired_a3m = f">query\n{wt_seq}\n>pair1\n{wt_seq}\n"
    wt_json = tmp_path / "wt_gal3c_c173s_data.json"
    wt_json.write_text(
        json.dumps(
            {
                "name": "wt_gal3c",
                "sequences": [
                    {
                        "protein": {
                            "id": "A",
                            "sequence": wt_seq,
                            "unpairedMsa": unpaired_a3m,
                            "pairedMsa": paired_a3m,
                            "templates": [{"mmcif": "data_9gf1\n#", "queryIndices": [0], "templateIndices": [0]}],
                        }
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    unp, prd, tmpl = rec.patch_gal3c_r186s_msa_fields(wt_json)
    assert tmpl == []
    unp_recs = rec.hall_pred.parse_a3m(unp)
    assert len(unp_recs) == 3
    assert unp_recs[0][1] == cs.GAL3C_C173S_R186S_SEQ
    assert unp_recs[0][1][73] == "S"
    # Homolog rows untouched (still carry WT R at pos 73!)
    assert unp_recs[1][1] == homolog1
    assert unp_recs[2][1] == homolog2
    assert unp_recs[2][1][73] == "R"

    prd_recs = rec.hall_pred.parse_a3m(prd)
    assert prd_recs[0][1] == cs.GAL3C_C173S_R186S_SEQ
    assert prd_recs[1][1][73] == "R"


def test_extract_pocket_mask_exclude_5a_cif_and_pdb(tmp_path: Path) -> None:
    """Verify 5.0 A heavy-atom pocket extraction returns exact 1-based binder residue indices."""
    cif = tmp_path / "free_holo.cif"
    lines = [
        "data_holo",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_asym_id",
        # Binder Chain B: res 1 (dist=3.0), res 2 (dist=4.9), res 3 (dist=5.2 -> outside), res 4 (dist=20.0 -> outside)
        "ATOM 1 C CA TRP B 1 3.000 0.000 0.000 1 B",
        "ATOM 2 C CA ASP B 2 4.900 0.000 0.000 2 B",
        "ATOM 3 C CA ALA B 3 5.200 0.000 0.000 3 B",
        "ATOM 4 C CA LEU B 4 20.000 0.000 0.000 4 B",
        # Sugar Chain C at origin
        "HETATM 5 C C1 GAL C 1 0.000 0.000 0.000 1 C",
    ]
    cif.write_text("\n".join(lines) + "\n", encoding="utf-8")
    pok = rec.extract_pocket_mask_exclude(cif, binder_chain="B", cutoff=5.0)
    assert pok == [1, 2]

    # Also test packed PDB where sugar is HETATM on Chain A
    pdb = tmp_path / "packed.pdb"
    pdb.write_text(
        "\n".join(
            [
                w10.format_pdb_line(1, "CA", "TRP", "B", 10, [0.0, 3.5, 0.0], "C", record="ATOM"),
                w10.format_pdb_line(2, "CA", "ALA", "B", 11, [0.0, 12.0, 0.0], "C", record="ATOM"),
                w10.format_pdb_line(3, "CA", "TYR", "B", 12, [0.0, 4.2, 0.0], "C", record="ATOM"),
                w10.format_pdb_line(4, "C1", "GAL", "A", 1, [0.0, 0.0, 0.0], "C", record="HETATM"),
                "END",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    pok_pdb = rec.extract_pocket_mask_exclude(pdb, binder_chain="B", cutoff=5.0)
    assert pok_pdb == [1, 3]  # 1-based index into sorted Chain B residues (10 -> 1, 12 -> 3)


def test_scrambled_control_000_hygiene_and_determinism() -> None:
    for tag, seq in (
        ("s01_035_r5_ctl", rec.A1_SEEDS[0]["sequence"]),
        ("ntf2_04_scrambled_ctl", rec.B_SEEDS[0]["sequence"]),
        ("trap_nst_ctl", "NNSTAAANNTTAAADDDKKK"),
    ):
        scr1 = rec.make_clean_scrambled_control(seq, tag)
        scr2 = rec.make_clean_scrambled_control(seq, tag)
        assert scr1 == scr2
        assert len(scr1) == len(seq)
        assert scr1 != seq
        hyg = w10.count_seq_hygiene(scr1)
        assert hyg["hygiene_000_ok"] == 1
        assert hyg["cys_cnt"] == 0 and hyg["pro_cnt"] == 0 and hyg["sequon_cnt"] == 0


def test_synthetic_tables_pass_argon_audit_check_round_and_privacy(tmp_path: Path) -> None:
    """Verify synthetic M2 promoted and Track B M1 TSVs pass `argon_audit.py --check-round` with exit 0."""
    # 1. Synthetic M2 promoted table (2 A1 + 1 distinct A2 + 2 negative controls -> ACCEPTED, exit 0)
    seq_a1_1 = rec.A1_SEEDS[0]["sequence"]
    seq_a1_2 = rec.A1_SEEDS[1]["sequence"]
    seq_a2_1 = "ADEFGKLMQRSVWYADEFGKLMQRSVWYADEFGKLMQRSVWYADEFGKLMQRSVWYADEFGKLMQRSVWY"
    ctl_a1 = rec.make_clean_scrambled_control(seq_a1_1, "s01_035_r5_ctl")
    ctl_a2 = rec.make_clean_scrambled_control(seq_a2_1, "m2_a2_r5_ctl")

    def _m2_row(did: str, bb: str, seq: str, is_ctl: int, s4_ip: float, a2_ip: float) -> dict:
        row = {
            **w10.make_lineage_fields(
                module_role="M2_RECOVERY", parent_backbone_id=bb, sequence_track="test", seq=seq,
            ),
            "design_id": did,
            "sequence": seq,
            "is_ctl": is_ctl,
            "sushi4_ipTM": s4_ip,
            "sushi4_ipSAE": 0.55 if not is_ctl else 0.02,
            "binder_pLDDT": 88.0 if not is_ctl else 65.0,
            "arm2_ipTM": a2_ip,
            "arm2_binder_vs_target_iptm": a2_ip,
            "m2_sushi4_c45": 28 if not is_ctl else 2,
            "fusion_ctld_c45": 0,
            "full_bare_clash_3A": 0,
            "apo_pLDDT": 85.0 if not is_ctl else 60.0,
            "apo_monomer_ok": 1 if not is_ctl else 0,
            "homodimer_ipTM": 0.10,
            "rg_norm": 2.25,
            "max_single_helix_frac": 0.35,
            "globularity_ok": 1,
            "d_term_glycent": 18.5,
            "reglyco_n624_accept": 0.92,
            "reglyco_n523_accept": 0.98,
        }
        row["m2_recovery_pass"] = rec.evaluate_m2_recovery_pass(row, require_reglyco=True)
        return row

    a1_rows = [
        _m2_row("a1_sol2", "s01_m2_s345_035", seq_a1_1, 0, 0.78, 0.76),
        _m2_row("a1_sol1", "s01_m2_s345_035", seq_a1_2, 0, 0.75, 0.74),
        _m2_row("a1_extra", "s01_m2_s345_035", seq_a1_2[:-1] + "A", 0, 0.71, 0.71),  # must be capped out!
        _m2_row("s01_035_r5_ctl", "s01_m2_s345_035", ctl_a1, 1, 0.08, 0.07),
    ]
    a2_rows = [
        _m2_row("a2_bb1_sol1", "a2_m2_65_95_001", seq_a2_1, 0, 0.80, 0.79),
        _m2_row("m2_a2_r5_ctl", "a2_m2_65_95_001", ctl_a2, 1, 0.06, 0.05),
    ]
    _, promoted = rec.build_promoted_m2_table(a1_rows, a2_rows, max_a1_promoted=2)
    a1_prom_ids = [r["design_id"] for r in promoted if r["design_id"].startswith("a1_")]
    assert len(a1_prom_ids) == 2 and "a1_extra" not in a1_prom_ids

    m2_tsv = tmp_path / "m2_recovery_promoted.tsv"
    w10.write_lineage_tsv(m2_tsv, promoted)
    p_m2 = subprocess.run(
        [
            sys.executable, str(ARGON_AUDIT),
            "--check-round", str(m2_tsv), "--profile", "m2_anchor", "--min-pass-count", "2",
            "--check-sequences", str(m2_tsv), "--name-col", "design_id", "--forbid-sequon",
        ],
        text=True, capture_output=True,
    )
    assert p_m2.returncode == 0, f"M2 audit failed (rc={p_m2.returncode}):\n{p_m2.stdout}\n{p_m2.stderr}"

    # 2. Synthetic Track B M1 whole-enzyme table (+ 3 mandatory controls -> ACCEPTED, exit 0)
    m1_seq = rec.B_SEEDS[0]["sequence"]
    m1_ctl = rec.make_clean_scrambled_control(m1_seq, "ntf2_04_scrambled_ctl")
    b_rows = [
        {
            **w10.make_lineage_fields(
                module_role="M1_RECOVERY_B", parent_backbone_id="m1v2_opt1a_ctx_cath_3_10_450_06",
                sequence_track="af3_hall_b2", seq=m1_seq,
            ),
            "design_id": "B2_ntf2_04_full", "binder_id": "B2_ntf2_04_full", "context": "sushi4_a3g3f",
            "sequence": m1_seq, "is_ctl": 0, "glyco_ipTM": 0.58, "protein_ipTM": 0.12,
            "bare_sushi4_ipTM": 0.10, "binder_pLDDT": 86.0, "m1_n624_gly_c45": 24, "m1_n624_hbonds": 9,
            "m1_sushi4_c45": 2, "full_bare_clash_3A": 0, "binds_glyco_ok": 1,
            "apo_pLDDT": 88.0, "apo_monomer_ok": 1, "rg_norm": 2.30, "globularity_ok": 1,
        },
        {
            **w10.make_lineage_fields(
                module_role="M1_RECOVERY_B", parent_backbone_id="WT_LECTIN-Gal3C-C173S",
                sequence_track="wt_lectin_ctrl", seq=cs.GAL3C_C173S_SEQ,
            ),
            "design_id": "WT_LECTIN-Gal3C-C173S", "binder_id": "WT_LECTIN-Gal3C-C173S", "context": "sushi4_a3g3f",
            "sequence": cs.GAL3C_C173S_SEQ, "is_ctl": 0, "glyco_ipTM": 0.85, "protein_ipTM": 0.11,
            "bare_sushi4_ipTM": 0.09, "binder_pLDDT": 90.4, "m1_n624_gly_c45": 35, "m1_n624_hbonds": 10,
            "m1_sushi4_c45": 0, "full_bare_clash_3A": 0, "binds_glyco_ok": 1,
            "apo_pLDDT": 91.0, "apo_monomer_ok": 1, "rg_norm": 2.20, "globularity_ok": 1,
        },
        {
            **w10.make_lineage_fields(
                module_role="M1_RECOVERY_B", parent_backbone_id="WT_LECTIN-Gal3C-C173S",
                sequence_track="wt_lectin_neg_ctrl", seq=cs.GAL3C_C173S_R186S_SEQ,
            ),
            "design_id": "WT_LECTIN-Gal3C-C173S-R186S", "binder_id": "WT_LECTIN-Gal3C-C173S-R186S", "context": "sushi4_a3g3f",
            "sequence": cs.GAL3C_C173S_R186S_SEQ, "is_ctl": 1, "glyco_ipTM": 0.12, "protein_ipTM": 0.10,
            "bare_sushi4_ipTM": 0.08, "binder_pLDDT": 88.0, "m1_n624_gly_c45": 3, "m1_n624_hbonds": 1,
            "m1_sushi4_c45": 0, "full_bare_clash_3A": 0, "binds_glyco_ok": 0,
            "apo_pLDDT": 89.0, "apo_monomer_ok": 1, "rg_norm": 2.20, "globularity_ok": 1,
        },
        {
            **w10.make_lineage_fields(
                module_role="M1_RECOVERY_B", parent_backbone_id="m1v2_opt1a_ctx_cath_3_10_450_06",
                sequence_track="scrambled_ctl", seq=m1_ctl,
            ),
            "design_id": "ntf2_04_scrambled_ctl", "binder_id": "ntf2_04_scrambled_ctl", "context": "sushi4_a3g3f",
            "sequence": m1_ctl, "is_ctl": 1, "glyco_ipTM": 0.07, "protein_ipTM": 0.09,
            "bare_sushi4_ipTM": 0.06, "binder_pLDDT": 62.0, "m1_n624_gly_c45": 0, "m1_n624_hbonds": 0,
            "m1_sushi4_c45": 0, "full_bare_clash_3A": 0, "binds_glyco_ok": 0,
            "apo_pLDDT": 60.0, "apo_monomer_ok": 0, "rg_norm": 2.80, "globularity_ok": 0,
        },
    ]
    for r in b_rows:
        r["m1_recovery_pass"] = rec.evaluate_m1_recovery_pass(r)
    assert b_rows[0]["m1_recovery_pass"] == 1
    assert b_rows[1]["m1_recovery_pass"] == 0  # WT_LECTIN excluded from de novo pass

    b_sum = tmp_path / "m1_b_summary.tsv"
    b_dn = tmp_path / "m1_b_denovo_only.tsv"
    w10.write_lineage_tsv(b_sum, b_rows)
    w10.write_lineage_tsv(b_dn, [r for r in b_rows if not str(r["design_id"]).startswith("WT_LECTIN")])

    p_b = subprocess.run(
        [
            sys.executable, str(ARGON_AUDIT),
            "--check-round", str(b_sum), "--profile", "whole_enzyme_check", "--min-pass-count", "1",
            "--check-sequences", str(b_dn), "--name-col", "design_id", "--forbid-sequon",
        ],
        text=True, capture_output=True,
    )
    assert p_b.returncode == 0, f"M1 B audit failed (rc={p_b.returncode}):\n{p_b.stdout}\n{p_b.stderr}"

    # 3. Privacy & server-rule audit on both new pipeline files + bash syntax check
    p_priv = subprocess.run(
        [sys.executable, str(ARGON_AUDIT), "--check-privacy", str(REC_PY), str(RUNNER_SH)],
        text=True, capture_output=True,
    )
    assert p_priv.returncode == 0, f"Privacy audit failed:\n{p_priv.stdout}\n{p_priv.stderr}"
    p_sh = subprocess.run(["bash", "-n", str(RUNNER_SH)], text=True, capture_output=True)
    assert p_sh.returncode == 0, f"bash -n failed:\n{p_sh.stderr}"

    # Verify SolubleMPNN server checkpoint paths wired in CLI defaults & runner script
    ns_a2 = rec.build_parser().parse_args(["stage_a2_gen_mpnn"])
    assert ns_a2.sol_mpnn_ckpt == "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/solublempnn_v_48_020.pt"
    assert ns_a2.sc_mpnn_ckpt == "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_sc_v_32_002_16.pt"
    runner_txt = RUNNER_SH.read_text(encoding="utf-8")
    assert "--sol-mpnn-ckpt" in runner_txt and "--sc-mpnn-ckpt" in runner_txt

