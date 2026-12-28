#!/usr/bin/env python3
"""Unit tests for Wave 10 Overnight Production & Colab Scorer (Stages S0, S1, S2, S3)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DESIGN_DIR = REPO_ROOT / "scripts" / "design"
if str(DESIGN_DIR) not in sys.path:
    sys.path.insert(0, str(DESIGN_DIR))

import n624_wave10_colab_scorer as cs  # noqa: E402
import n624_wave10_dryrun as w10  # noqa: E402
from af3_hall import config as hall_cfg  # noqa: E402


def _write_simple_pdb(path: Path, records: list[tuple[str, str, int, str, np.ndarray, str, str]]) -> None:
    lines = []
    for i, (rec, aname, resnum, rname, xyz, ch, el) in enumerate(records, 1):
        lines.append(
            w10.format_pdb_line(
                serial=i, atom_name=aname, res_name=rname, chain_id=ch,
                res_seq=resnum, xyz=xyz, element=el, record=rec,
            )
        )
    lines.append("END")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_cif_from_records(path: Path, records: list[tuple[str, str, int, str, np.ndarray, str, str]]) -> None:
    lines = [
        "data_test",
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
    ]
    for i, (rec, aname, resnum, rname, xyz, ch, el) in enumerate(records, 1):
        lines.append(
            f"{rec} {i} {el} {aname} {rname} {ch} {resnum} "
            f"{xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} {resnum} {ch}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_gal3c_wt_lectin_sequence_and_af3_json_builders() -> None:
    assert len(cs.GAL3C_C173S_SEQ) == 138
    assert cs.GAL3C_C173S_SEQ.count("C") == 0
    assert cs.GAL3C_C173S_SEQ[60] == "S"  # C173S (113 + 60 = 173)
    assert cs.GAL3C_C173S_SEQ[73] == "R"  # R186 in WGREER (113 + 73 = 186)

    assert len(cs.GAL3C_C173S_R186S_SEQ) == 138
    assert cs.GAL3C_C173S_R186S_SEQ.count("C") == 0
    assert cs.GAL3C_C173S_R186S_SEQ[68:74] == "WGREES"

    p_free = cs.build_free_a3g3f_af3_json(name="gal3c_a3g3f", binder_seq=cs.GAL3C_C173S_SEQ, seed=1)
    assert len(p_free["sequences"]) == 13  # 1 protein B + 12 A3G3F sugars C..N
    assert len(p_free["bondedAtomPairs"]) == 11  # 12 sugars -> 11 glycosidic bonds

    fake_arm2 = "A" * 188 + "NGS" + "A" * 24  # 215 aa with sequon at 189
    p_a2 = cs.build_arm2_n624_a3g3f_af3_json(name="gal3c_arm2", arm2_seq=fake_arm2, binder_seq=cs.GAL3C_C173S_SEQ, seed=2)
    assert p_a2["modelSeeds"] == [2]
    assert len(p_a2["sequences"]) == 14  # arm2 A + Gal3C B + 12 sugars C..N
    assert len(p_a2["bondedAtomPairs"]) == 12


def test_load_dryrun_m1_leads_real_if_present(tmp_path: Path) -> None:
    real_dr = REPO_ROOT / "glyco_binders" / "results" / "wave10_multivalent_dryrun"
    if (real_dr / "m1" / "m1_graft.tsv").exists():
        leads = cs.load_dryrun_m1_leads(real_dr)
        assert [r["design_id"] for r in leads] == list(cs.DEFAULT_DRYRUN_M1_LEADS)
        for r in leads:
            assert int(r["cys_cnt"]) == 0
            assert int(r["pro_cnt"]) == 0
            assert int(r["sequon_cnt"]) == 0
            assert int(r["graft_pass"]) == 1

    # Synthetic TSV test + hygiene enforcement
    m1_dir = tmp_path / "m1"
    m1_dir.mkdir(parents=True)
    w10.write_lineage_tsv(
        m1_dir / "m1_graft.tsv",
        [
            {
                **w10.make_lineage_fields(module_role="M1", parent_backbone_id="bb1", sequence_track="ligand_mpnn", seq="ADEFGKLMQRSVWY"),
                "design_id": "d_ok", "target_option": "opt1b", "sequence": "ADEFGKLMQRSVWY", "graft_pass": 1,
            },
            {
                **w10.make_lineage_fields(module_role="M1", parent_backbone_id="bb2", sequence_track="ligand_mpnn", seq="ADEFCKLMQRSVWY"),
                "design_id": "d_bad", "target_option": "opt1b", "sequence": "ADEFCKLMQRSVWY", "graft_pass": 1,
            },
        ],
    )
    ok_rows = cs.load_dryrun_m1_leads(tmp_path, lead_ids=("d_ok",))
    assert len(ok_rows) == 1
    with pytest.raises(ValueError, match="hygiene"):
        cs.load_dryrun_m1_leads(tmp_path, lead_ids=("d_bad",))


def test_select_diverse_colab_m1_shortlist_and_m2_filter(tmp_path: Path) -> None:
    # M1: deduplicate parent_backbone_id, drop bad hygiene or graft_pass=0, balance opt1b & opt1a
    pdb_ok = tmp_path / "passing_pdbs" / "b1_1.pdb"
    pdb_ok.parent.mkdir(parents=True)
    pdb_ok.write_text("END\n", encoding="utf-8")

    m1_rows = [
        {"design_id": "b1_1", "parent_backbone_id": "bb1", "target_option": "opt1b", "sequence": "ADEFGKLM", "graft_pass": "1", "distal_burial": "0.5", "sugar_contacts_45": "30", "mpnn_conf": "0.45", "rel_pdb_path": "passing_pdbs/b1_1.pdb"},
        {"design_id": "b1_2", "parent_backbone_id": "bb1", "target_option": "opt1b", "sequence": "ADEFGKLN", "graft_pass": "1", "distal_burial": "0.4", "sugar_contacts_45": "25", "mpnn_conf": "0.40"},
        {"design_id": "b2_cys", "parent_backbone_id": "bb2", "target_option": "opt1b", "sequence": "ADEFCKLM", "graft_pass": "1", "distal_burial": "0.9", "sugar_contacts_45": "40", "mpnn_conf": "0.60"},
        {"design_id": "b3_nogr", "parent_backbone_id": "bb3", "target_option": "opt1a", "sequence": "ADEFGKLM", "graft_pass": "0", "distal_burial": "0.9", "sugar_contacts_45": "40", "mpnn_conf": "0.60"},
        {"design_id": "a1_1", "parent_backbone_id": "ba1", "target_option": "opt1a", "sequence": "ADEFGKLM", "graft_pass": "1", "distal_burial": "0.45", "sugar_contacts_45": "20", "mpnn_conf": "0.50"},
    ]
    picked = cs.select_diverse_colab_m1_shortlist(m1_rows, colab_dir=tmp_path, max_total=120)
    assert [r["design_id"] for r in picked] == ["b1_1", "a1_1"]
    assert Path(picked[0]["struct_pdb"]).exists()

    # M2: filter ala<=0.25, full_bare_ok=1, directed_term_ok=1, dedup by parent_backbone_id
    m2_rows = [
        {"design_id": "m2_a", "parent_backbone_id": "m2bb1", "sequence": "DEFGKLMQRSVWYDEFGKLM", "full_bare_ok": "1", "directed_term_ok": "1", "glycan_clear_ok": "1", "mpnn_conf": "0.55"},
        {"design_id": "m2_b", "parent_backbone_id": "m2bb1", "sequence": "DEFGKLMQRSVWYDEFGKLA", "full_bare_ok": "1", "directed_term_ok": "1", "glycan_clear_ok": "1", "mpnn_conf": "0.45"},
        {"design_id": "m2_ala", "parent_backbone_id": "m2bb2", "sequence": "AAAAAAAAAAAAAAAAAAAA", "full_bare_ok": "1", "directed_term_ok": "1", "glycan_clear_ok": "1", "mpnn_conf": "0.90"},
        {"design_id": "m2_seq", "parent_backbone_id": "m2bb3", "sequence": "DEFGKLMQRSVWYNATKLMA", "full_bare_ok": "1", "directed_term_ok": "1", "glycan_clear_ok": "1", "mpnn_conf": "0.90"},
    ]
    m2_picked = cs.filter_and_dedup_colab_m2(m2_rows, colab_dir=tmp_path, max_shortlist=40)
    assert [r["design_id"] for r in m2_picked] == ["m2_a"]


def test_polish_m1_multistate_af3_hall_mocked(tmp_path: Path) -> None:
    arm2_cif = REPO_ROOT / "colab" / "inputs" / "arm2_a3g3f_model.cif"
    if not arm2_cif.exists():
        pytest.skip("arm2_a3g3f_model.cif not found locally")
    ref_arm2_atoms = w10.parse_struct_heavy_atoms(arm2_cif)

    # Extract actual G-I-L-J-M fork coordinates from arm2_a3g3f_model.cif and place a binder outward away from arm2 protein
    fork_atoms = [a for a in ref_arm2_atoms if str(a["chain"]) in w10.OPT1B_CHAINS]
    fork_cent = np.mean([a["xyz"] for a in fork_atoms], axis=0)
    prot_cent = np.mean([a["xyz"] for a in ref_arm2_atoms if str(a["chain"]) == "A"], axis=0)
    out_dir_vec = (fork_cent - prot_cent) / np.linalg.norm(fork_cent - prot_cent)
    shift = fork_cent + 14.0 * out_dir_vec  # away from arm2 protein & core/neighbor glycans

    init_seq = "MSEVYKKVYNYLVENGKKEV"
    init_pdb = tmp_path / "init.pdb"
    recs: list[tuple[str, str, int, str, np.ndarray, str, str]] = []
    for i, aa1 in enumerate(init_seq, 1):
        aa3 = {v: k for k, v in hall_cfg.AA3_TO_1.items()}.get(aa1, "ALA")
        recs.append(("ATOM", "CA", i, aa3, shift + np.array([i * 1.5, 0.0, 0.0]), "B", "C"))
    for idx, ch in enumerate(w10.OPT1B_CHAINS):
        c_new = chr(ord("C") + idx)
        for a in fork_atoms:
            if str(a["chain"]) == ch:
                recs.append(("HETATM", str(a["atom"]), 1, str(a["comp"]), np.asarray(a["xyz"]), c_new, str(a["el"])))
    _write_simple_pdb(init_pdb, recs)

    class MockRunner:
        def predict_json(self, payload: dict, out_dir: Path, job_name: str):
            out_dir.mkdir(parents=True, exist_ok=True)
            b_seq = payload["sequences"][0]["protein"]["sequence"]
            # Reward mutations containing 'W' or 'Y' in pos state
            n_sug = len(payload["sequences"]) - 1
            bonus = 0.02 * b_seq.count("W")
            if n_sug == 5:  # opt1b_pos
                ip = min(0.95, 0.72 + bonus)
                c_list = [chr(ord("C") + i) for i in range(5)]
            elif n_sug == 3 and payload["sequences"][2]["ligand"]["ccdCodes"] == ["GAL"]:
                ip = 0.55
                c_list = ["C", "D", "E"]
            else:
                ip = 0.45
                c_list = ["C", "D", "E"]

            pred_recs: list[tuple[str, str, int, str, np.ndarray, str, str]] = []
            for i, aa1 in enumerate(b_seq, 1):
                aa3 = {v: k for k, v in hall_cfg.AA3_TO_1.items()}.get(aa1, "ALA")
                pred_recs.append(("ATOM", "CA", i, aa3, shift + np.array([i * 1.5, 0.0, 0.0]), "B", "C"))
            for idx_s, c_new in enumerate(c_list):
                src_ch = w10.OPT1B_CHAINS[idx_s] if idx_s < len(w10.OPT1B_CHAINS) else "G"
                for a in fork_atoms:
                    if str(a["chain"]) == src_ch:
                        pred_recs.append(("HETATM", str(a["atom"]), 1, str(a["comp"]), np.asarray(a["xyz"]), c_new, str(a["el"])))
            cif_p = out_dir / f"{job_name}_model.cif"
            _write_cif_from_records(cif_p, pred_recs)
            n_tok = len(b_seq) + len(c_list)
            pae = np.full((n_tok, n_tok), 3.0, dtype=np.float64).tolist()
            tok_ch = ["B"] * len(b_seq) + c_list
            plddt = [92.0] * len(b_seq) + [88.0] * len(c_list)
            summ = {"iptm": ip, "chain_iptm": [ip] + [ip] * len(c_list), "ptm": 0.85}
            conf = {"pae": pae, "token_chain_ids": tok_ch, "atom_plddts": plddt}
            return cif_p, summ, conf

    res = cs.polish_m1_multistate_af3_hall(
        design_id="mock_m1",
        init_seq=init_seq,
        target_option="opt1b",
        init_struct_pdb=init_pdb,
        ref_arm2_atoms=ref_arm2_atoms,
        out_dir=tmp_path / "polish",
        runner=MockRunner(),
        steps=5,
        seed=7,
    )
    assert w10.count_seq_hygiene(res["best_seq"])["hygiene_000_ok"] == 1
    assert float(res["best_J"]) >= float(res["init_J"])
    assert int(res["polish_graft_pass"]) == 1
    assert float(res["polish_man_c1_rasa"]) >= 0.40


def test_directed_fusion_assembly_apo_and_dual_scoring(tmp_path: Path) -> None:
    m2_seq = "MKTAYIAKQRQISFVKSHFSRQ"
    m1_seq = "AEKVVVSGDDSLEEFQKAVELA"

    fus_c = cs.assemble_directed_fusion_sequence(
        m2_seq=m2_seq, m1_seq=m1_seq, linker_seq="GGGSGS", best_fusion_term="C", is_wt_lectin=False,
    )
    assert fus_c["topology"] == "M2-Linker-M1"
    assert fus_c["sequence"] == m2_seq + "GGGSGS" + m1_seq
    assert fus_c["m2_start"] == 1 and fus_c["m2_end"] == len(m2_seq)
    assert fus_c["m1_start"] == len(m2_seq) + 7 and fus_c["m1_end"] == len(fus_c["sequence"])
    assert fus_c["hygiene_000_ok"] == 1

    fus_n = cs.assemble_directed_fusion_sequence(
        m2_seq=m2_seq, m1_seq=m1_seq, linker_seq="GGGGSGGGGS", best_fusion_term="N", is_wt_lectin=False, append_his6=True,
    )
    assert fus_n["topology"] == "M1-Linker-M2"
    assert fus_n["sequence"] == m1_seq + "GGGGSGGGGS" + m2_seq + "HHHHHH"
    assert fus_n["hygiene_000_ok"] == 1
    assert fus_n["has_his6"] == 1

    # WT_LECTIN waiver allows Pro in Gal-3C while requiring 0 Cys & 0/0/0 on M2 + Linker
    fus_wt = cs.assemble_directed_fusion_sequence(
        m2_seq=m2_seq, m1_seq=cs.GAL3C_C173S_SEQ, linker_seq="GGGSGS", best_fusion_term="N", is_wt_lectin=True,
    )
    assert fus_wt["cys_cnt"] == 0
    assert fus_wt["pro_cnt"] == cs.GAL3C_C173S_SEQ.count("P")

    # Junction sequon rejection on de novo fusion
    with pytest.raises(ValueError, match="0 Cys / 0 Pro / 0 sequon"):
        cs.assemble_directed_fusion_sequence(
            m2_seq="AAAAAN", m1_seq="SAAAAA", linker_seq="A", best_fusion_term="C", is_wt_lectin=False,
        )

    # Scrambled M1 control hygiene
    scr = cs.make_scrambled_m1_control(m1_seq, "test_seed")
    assert len(scr) == len(m1_seq)
    assert scr != m1_seq
    assert w10.count_seq_hygiene(scr)["hygiene_000_ok"] == 1

    # Apo non-collapse contact check
    apo_cif_ok = tmp_path / "apo_ok.cif"
    apo_recs = [
        ("ATOM", "CA", 1, "ALA", np.array([0.0, 0.0, 0.0]), "B", "C"),
        ("ATOM", "CA", 2, "ALA", np.array([3.8, 0.0, 0.0]), "B", "C"),
        ("ATOM", "CA", 10, "ALA", np.array([25.0, 0.0, 0.0]), "B", "C"),
        ("ATOM", "CA", 11, "ALA", np.array([28.8, 0.0, 0.0]), "B", "C"),
    ]
    _write_cif_from_records(apo_cif_ok, apo_recs)
    m_ok = cs.compute_apo_intra_domain_contacts(apo_cif_ok, m2_range=(1, 5), m1_range=(8, 15))
    assert m_ok["apo_intra_domain_contacts"] == 0
    assert m_ok["apo_noncollapse_ok"] == 1

    # Dual engagement + full_bare clash scoring check
    dual_cif = tmp_path / "dual.cif"
    fb_pdb = tmp_path / "fb.pdb"
    # Build minimal arm2 Sushi4 (139..142) + CTLD (1..2) + N523 sugar C + N624 sugar O + fusion B
    dual_recs = [
        ("ATOM", "CA", 1, "ALA", np.array([100.0, 0.0, 0.0]), "A", "C"),
        ("ATOM", "CA", 139, "ALA", np.array([0.0, 0.0, 0.0]), "A", "C"),
        ("ATOM", "CA", 140, "ALA", np.array([3.8, 0.0, 0.0]), "A", "C"),
        ("ATOM", "CA", 141, "ALA", np.array([7.6, 0.0, 0.0]), "A", "C"),
        ("ATOM", "CA", 142, "ALA", np.array([11.4, 0.0, 0.0]), "A", "C"),
        ("HETATM", "C1", 1, "NAG", np.array([100.0, 50.0, 0.0]), "C", "C"),
        ("HETATM", "C1", 1, "GAL", np.array([0.0, 20.0, 0.0]), "O", "C"),
    ]
    # 16 atoms of M2 near Sushi4 (1..16) and 12 atoms of M1 near N624 O (20..31)
    for r in range(1, 17):
        dual_recs.append(("ATOM", "CA", r, "ALA", np.array([0.5 * (r % 4), 2.5, 0.0]), "B", "C"))
    for r in range(20, 32):
        dual_recs.append(("ATOM", "CA", r, "ALA", np.array([0.0, 22.5, 0.1 * (r - 20)]), "B", "C"))
    _write_cif_from_records(dual_cif, dual_recs)

    fb_atoms = [
        {"group": "ATOM", "chain": "A", "resnum": 10, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([200.0, 0.0, 0.0])},
        {"group": "ATOM", "chain": "A", "resnum": 549, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([0.0, 0.0, 0.0])},
        {"group": "ATOM", "chain": "A", "resnum": 550, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([3.8, 0.0, 0.0])},
        {"group": "ATOM", "chain": "A", "resnum": 551, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([7.6, 0.0, 0.0])},
        {"group": "ATOM", "chain": "A", "resnum": 552, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([11.4, 0.0, 0.0])},
    ]
    sc = cs.score_ternary_dual_structure(dual_cif, m2_range=(1, 16), m1_range=(20, 31), full_bare_atoms=fb_atoms)
    assert sc["m2_sushi4_c45"] == 16
    assert sc["m1_n624_gly_c45"] == 12
    assert sc["m1_prot_c45"] == 0
    assert sc["fusion_n523_gly_c45"] == 0
    assert sc["fusion_ctld_c45"] == 0
    assert sc["full_bare_clash_3A"] == 0
    assert sc["dual_engagement_ok"] == 1

    # Diagnostic m1_prot_c45 detects M1->chain A contacts without changing dual_engagement_ok
    dual_touch_cif = tmp_path / "dual_m1_prot.cif"
    touch_recs = list(dual_recs) + [
        ("ATOM", "CA", 32, "ALA", np.array([11.4, 2.0, 0.0]), "B", "C"),  # within 4.5 A of chain A res 142
    ]
    _write_cif_from_records(dual_touch_cif, touch_recs)
    sc_touch = cs.score_ternary_dual_structure(dual_touch_cif, m2_range=(1, 16), m1_range=(20, 32), full_bare_atoms=fb_atoms)
    assert sc_touch["m1_prot_c45"] == 1
    assert sc_touch["dual_engagement_ok"] == 1


def test_project_m2_crop_binder_to_arm2(tmp_path: Path) -> None:
    arm2_cif = REPO_ROOT / "colab" / "inputs" / "arm2_a3g3f_model.cif"
    if not arm2_cif.exists():
        pytest.skip("arm2_a3g3f_model.cif not found locally")
    arm2_atoms = w10.parse_struct_heavy_atoms(arm2_cif)
    s4_atoms = [a for a in arm2_atoms if str(a["chain"]) == "A" and w10.ARM2_S4_RANGE[0] <= int(a["resnum"]) <= w10.ARM2_S4_RANGE[1]]

    # Build a synthetic remapped crop PDB (chain A starting at 1 + shifted by [10, -5, 3], plus chain B)
    shift = np.array([10.0, -5.0, 3.0])
    crop_recs: list[tuple[str, str, int, str, np.ndarray, str, str]] = []
    # Prepend 2 dummy residues before Sushi4 to verify dynamic sequence search
    crop_recs.append(("ATOM", "CA", 1, "GLY", np.array([0.0, 0.0, 0.0]), "A", "C"))
    crop_recs.append(("ATOM", "CA", 2, "GLY", np.array([3.8, 0.0, 0.0]), "A", "C"))
    for a in s4_atoms:
        crop_recs.append(("ATOM", str(a["atom"]), int(a["resnum"]) - w10.ARM2_S4_RANGE[0] + 3, str(a["comp"]), np.asarray(a["xyz"]) + shift, "A", str(a["el"])))
    crop_recs.append(("ATOM", "CA", 1, "ALA", np.array([10.0, 10.0, 10.0]) + shift, "B", "C"))
    src_pdb = tmp_path / "crop.pdb"
    out_pdb = tmp_path / "arm2_aligned.pdb"
    _write_simple_pdb(src_pdb, crop_recs)

    rmsd = cs.project_m2_crop_binder_to_arm2(src_pdb, arm2_atoms, out_pdb)
    assert rmsd < 0.01
    out_atoms = w10.parse_struct_heavy_atoms(out_pdb)
    b_xyz = next(a["xyz"] for a in out_atoms if str(a["chain"]) == "B")
    assert np.allclose(b_xyz, np.array([10.0, 10.0, 10.0]), atol=0.05)


def test_cli_build_parser_all_subcommands() -> None:
    ap = cs.build_parser()
    for cmd in (
        "stage_s0",
        "stage_s1",
        "stage_s1b_complexa",
        "stage_s2_reglyco_cpu",
        "stage_s2_af3",
        "stage_s2_ladder_prep",
        "stage_s2_ladder_tmol",
        "stage_s2_ladder_select_and_af3",
        "stage_s3",
        "stage_report",
    ):
        ns = ap.parse_args([cmd])
        assert ns.cmd == cmd


def test_stage_s1b_complexa_selection_specificity_ranking_and_adaptive_linkers(tmp_path: Path) -> None:
    # 1. select_complexa_m1_shortlist: strictly arm1b_complexa, 0/0/0, graft_pass=1, all opt1a + top opt1b up to max_total
    m1_rows = []
    # 30 RFD4 rows should be excluded
    for i in range(5):
        m1_rows.append(
            {"design_id": f"rfd_{i}", "parent_backbone_id": f"rbb_{i}", "gen_arm": "arm1a_rfd4", "target_option": "opt1a", "sequence": "ADEFGKLM", "graft_pass": "1", "distal_burial": "0.9", "sugar_contacts_45": "30", "mpnn_conf": "0.5"}
        )
    # 4 opt1a complexa rows (distinct BBs) + 6 opt1b complexa rows (2 share BB)
    for i in range(4):
        m1_rows.append(
            {"design_id": f"cpx1a_{i}", "parent_backbone_id": f"cbb1a_{i}", "gen_arm": "arm1b_complexa", "target_option": "opt1a", "sequence": "ADEFGKLM", "graft_pass": "1", "distal_burial": str(0.1 * (i + 1)), "sugar_contacts_45": "15", "mpnn_conf": "0.45"}
        )
    for i in range(6):
        bb = "cbb1b_dup" if i in (0, 1) else f"cbb1b_{i}"
        m1_rows.append(
            {"design_id": f"cpx1b_{i}", "parent_backbone_id": bb, "gen_arm": "arm1b_complexa", "target_option": "opt1b", "sequence": "ADEFGKLM", "graft_pass": "1", "distal_burial": str(0.8 - 0.1 * i), "sugar_contacts_45": "25", "mpnn_conf": "0.5"}
        )
    picked_cpx = cs.select_complexa_m1_shortlist(m1_rows, colab_dir=tmp_path, max_total=7)
    assert len(picked_cpx) == 7
    assert all(r["gen_arm"] == "arm1b_complexa" for r in picked_cpx)
    # All 4 opt1a rows preserved + top 3 distinct opt1b rows (cbb1b_dup deduplicated to cpx1b_0)
    assert [r["design_id"] for r in picked_cpx[:4]] == ["cpx1a_3", "cpx1a_2", "cpx1a_1", "cpx1a_0"]
    assert "cpx1b_0" in [r["design_id"] for r in picked_cpx] and "cpx1b_1" not in [r["design_id"] for r in picked_cpx]

    # 2. select_s1b_and_s1_top_hits: Top Complexa + Top unpolished RFD4 (pos_ipTM>=0.80, min_delta>=0.04)
    cpx_screen = [
        {"design_id": "cpx_high_spec", "parent_backbone_id": "cb1", "gen_arm": "arm1b_complexa", "sequence": "ADEFGKLM", "graft_pass": "1", "pos_ipTM": "0.78", "delta_vs_neg1": "0.12", "delta_vs_neg2": "0.10", "pos_ipSAE": "0.30"},
        {"design_id": "cpx_non_spec", "parent_backbone_id": "cb2", "gen_arm": "arm1b_complexa", "sequence": "ADEFGKLM", "graft_pass": "1", "pos_ipTM": "0.86", "delta_vs_neg1": "-0.02", "delta_vs_neg2": "0.05", "pos_ipSAE": "0.35"},
    ]
    rfd_screen = [
        {"design_id": "rfd_pass", "parent_backbone_id": "rb1", "gen_arm": "arm1a_rfd4", "sequence": "ADEFGKLM", "graft_pass": "1", "pos_ipTM": "0.83", "delta_vs_neg1": "0.06", "delta_vs_neg2": "0.05", "pos_ipSAE": "0.28"},
        {"design_id": "rfd_low_delta", "parent_backbone_id": "rb2", "gen_arm": "arm1a_rfd4", "sequence": "ADEFGKLM", "graft_pass": "1", "pos_ipTM": "0.90", "delta_vs_neg1": "0.02", "delta_vs_neg2": "0.08", "pos_ipSAE": "0.32"},
        {"design_id": "rfd_low_iptm", "parent_backbone_id": "rb3", "gen_arm": "arm1a_rfd4", "sequence": "ADEFGKLM", "graft_pass": "1", "pos_ipTM": "0.79", "delta_vs_neg1": "0.10", "delta_vs_neg2": "0.10", "pos_ipSAE": "0.32"},
    ]
    top_sel = cs.select_s1b_and_s1_top_hits(cpx_screen, rfd_screen, max_complexa=4, max_rfd4=4)
    assert [r["design_id"] for r in top_sel] == ["cpx_high_spec", "cpx_non_spec", "rfd_pass"]

    # 3. select_m1_s3_winners: rank by pos_ipTM_mean + 1.5*min(delta1, delta2) with >= 0.75 floor
    pool = [
        {"design_id": "promiscuous", "parent_backbone_id": "p1", "sequence": "ADEFGKLM", "graft_pass": "1", "pos_ipTM_mean": "0.88", "delta_vs_neg1_mean": "-0.05", "delta_vs_neg2_mean": "0.02"},
        {"design_id": "selective_hi", "parent_backbone_id": "p2", "sequence": "ADEFGKLM", "graft_pass": "1", "pos_ipTM_mean": "0.82", "delta_vs_neg1_mean": "0.12", "delta_vs_neg2_mean": "0.10"},
        {"design_id": "below_floor", "parent_backbone_id": "p3", "sequence": "ADEFGKLM", "graft_pass": "1", "pos_ipTM_mean": "0.70", "delta_vs_neg1_mean": "0.25", "delta_vs_neg2_mean": "0.25"},
    ]
    s3_winners = cs.select_m1_s3_winners(pool, max_winners=3, min_pos_iptm=0.75)
    assert [r["design_id"] for r in s3_winners] == ["selective_hi", "promiscuous", "below_floor"]

    # 4. select_adaptive_linkers: 3 bands (<=16 -> L6/L8, 16-24 or missing -> L6/L10, >24 -> L10/L14), always len==2 & 0 C/P/seq
    tight_links = cs.select_adaptive_linkers(12.7)
    assert tight_links == (("L6_GGGSGS", "GGGSGS"), ("L8_GGGSGGGS", "GGGSGGGS"))
    short_links_18 = cs.select_adaptive_linkers(18.5)
    short_links_22 = cs.select_adaptive_linkers(22.3)
    short_links_0 = cs.select_adaptive_linkers(None)
    assert short_links_18 == (("L6_GGGSGS", "GGGSGS"), ("L10_GGGGS2", "GGGGSGGGGS"))
    assert short_links_22 == short_links_18
    assert short_links_0 == short_links_18
    long_links_24 = cs.select_adaptive_linkers(24.2)
    long_links_26 = cs.select_adaptive_linkers(26.1)
    assert long_links_24 == (("L10_GGGGS2", "GGGGSGGGGS"), ("L14_GGGGS2GGGS", "GGGGSGGGGSGGGS"))
    assert long_links_26 == long_links_24
    for band in (tight_links, short_links_18, long_links_24):
        assert len(band) == 2
        for _, lseq in band:
            assert w10.count_seq_hygiene(lseq)["hygiene_000_ok"] == 1


def test_bare_arm2_iptm_and_relative_proxy_symlink(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Verify gb.extract_af3_chain_iptms(bare=True) returns "glyco_ipTM" (no "bare_ipTM" KeyError)
    sm_b = {"iptm": 0.42, "chain_iptm": [0.40, 0.44], "chain_pair_iptm": [[1.0, 0.44], [0.44, 1.0]]}
    res_b = cs.gb.extract_af3_chain_iptms(sm_b, bare=True)
    assert "glyco_ipTM" in res_b
    assert abs(float(res_b["glyco_ipTM"]) - 0.44) < 1e-6

    # 2. Verify cmd_stage_s2_ladder_tmol resolves relative run paths before symlinking _s2_w10_proxy/m2
    monkeypatch.chdir(tmp_path)
    rel_run = Path("rel_prod_run")
    lad_dir = rel_run / "s2" / "ladder"
    lad_dir.mkdir(parents=True)
    w10.write_lineage_tsv(
        lad_dir / "ladder_candidates.tsv",
        [{**w10.make_lineage_fields(module_role="M2", parent_backbone_id="bb1", sequence_track="soluble_mpnn", seq="ADEFG"), "parent_wt_id": "wt1", "mutation_set": "A1K"}],
    )
    called_runs: list[str] = []

    def _fake_tmol(ns):
        called_runs.append(ns.run)
        return 0

    monkeypatch.setattr(w10, "cmd_stage_m2_ladder_tmol", _fake_tmol)
    rc = cs.cmd_stage_s2_ladder_tmol(ap_ns := type("NS", (), {"run": str(rel_run)})())
    assert rc == 0
    m2_link = rel_run / "_s2_w10_proxy" / "m2"
    assert m2_link.is_symlink()
    assert m2_link.resolve() == (tmp_path / "rel_prod_run" / "s2").resolve()
    assert called_runs == [str(rel_run / "_s2_w10_proxy")]


def test_load_stage_s3_m1_pool_v3_ntf2_and_legacy_fallback(tmp_path: Path) -> None:
    # Verify CLI default wiring on stage_s3 subparser
    ns = cs.build_parser().parse_args(["stage_s3"])
    assert ns.m1_v3_tsv == "<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m1v3_pilot/m1v2_polished_3seed_ntf2.tsv"

    # Seed legacy s1/ and s0/ M1 files with high-scoring v1 surface-touchers
    (tmp_path / "s1").mkdir(parents=True)
    (tmp_path / "s0").mkdir(parents=True)
    cs.gb.write_tsv(
        tmp_path / "s1" / "m1_selective_3seed.tsv",
        [
            {
                "design_id": "v1_legacy_s1",
                "parent_backbone_id": "bb_v1_s1",
                "sequence": "ADEFGKLMQRSVWY",
                "graft_pass": "1",
                "pos_ipTM_mean": "0.95",
                "delta_vs_neg1_mean": "0.20",
                "delta_vs_neg2_mean": "0.20",
            },
        ],
    )
    cs.gb.write_tsv(
        tmp_path / "s0" / "m1_dryrun_polished.tsv",
        [
            {
                "design_id": "v1_legacy_s0",
                "parent_backbone_id": "bb_v1_s0",
                "sequence": "AEKVVVSGDDSLEEF",
                "graft_pass": "1",
                "pos_ipTM_mean": "0.91",
                "delta_vs_neg1_mean": "0.10",
                "delta_vs_neg2_mean": "0.10",
            },
        ],
    )

    # Seed M1 v3 NTF2 polished TSV (uses pos_ipTM / delta_vs_neg* without graft_pass or *_mean cols)
    v3_tsv = tmp_path / "m1v2_polished_3seed_ntf2.tsv"
    cs.gb.write_tsv(
        v3_tsv,
        [
            {
                "design_id": "ntf2_04_v2pol",
                "parent_backbone_id": "m1v2_opt1a_ctx_cath_3_10_450_06",
                "sequence": "ADEFGKLMQRSVWY",
                "pos_ipTM": "0.84",
                "delta_vs_neg1": "0.02",
                "delta_vs_neg2": "0.04",
            },
            {
                "design_id": "ntf2_05_v2pol",
                "parent_backbone_id": "m1v3_opt1a_v3_cath_3_10_450_11",
                "sequence": "AEKVVVSGDDSLEEF",
                "pos_ipTM": "0.81",
                "delta_vs_neg1": "0.10",
                "delta_vs_neg2": "0.08",
            },
        ],
    )

    # 1. Non-empty M1 v3 TSV -> ONLY v3 rows loaded & selected (legacy v1 excluded), normalized with graft_pass=1 & pos_ipTM_mean
    v3_pool = cs.load_stage_s3_m1_pool(tmp_path, str(v3_tsv))
    assert [r["design_id"] for r in v3_pool] == ["ntf2_04_v2pol", "ntf2_05_v2pol"]
    for r in v3_pool:
        assert str(r["graft_pass"]) == "1"
        assert r["pos_ipTM_mean"] == r["pos_ipTM"]
    v3_winners = cs.select_m1_s3_winners(v3_pool, max_winners=4, min_pos_iptm=0.75)
    # ntf2_05_v2pol (0.81 + 1.5*0.08 = 0.93) ranks ahead of ntf2_04_v2pol (0.84 + 1.5*0.02 = 0.87)
    assert [r["design_id"] for r in v3_winners] == ["ntf2_05_v2pol", "ntf2_04_v2pol"]
    assert all("v1_legacy" not in r["design_id"] for r in v3_winners)

    # 2. Nonexistent M1 v3 path (and header-only empty TSV) -> falls back to legacy s1/ + s0/
    legacy_pool = cs.load_stage_s3_m1_pool(tmp_path, str(tmp_path / "does_not_exist.tsv"))
    assert [r["design_id"] for r in legacy_pool] == ["v1_legacy_s1", "v1_legacy_s0"]
    legacy_winners = cs.select_m1_s3_winners(legacy_pool, max_winners=4, min_pos_iptm=0.75)
    assert [r["design_id"] for r in legacy_winners] == ["v1_legacy_s1", "v1_legacy_s0"]

    empty_v3 = tmp_path / "empty_v3.tsv"
    empty_v3.write_text("design_id\tsequence\tpos_ipTM\n", encoding="utf-8")
    fallback_pool = cs.load_stage_s3_m1_pool(tmp_path, str(empty_v3))
    assert [r["design_id"] for r in fallback_pool] == ["v1_legacy_s1", "v1_legacy_s0"]


def test_closed_loop_linkers_stretch_frac_and_controller(tmp_path: Path) -> None:
    # 1. CLOSED_LOOP_LINKERS covers even lengths 4..16 with exact lengths & 0/0/0 hygiene
    assert sorted(cs.CLOSED_LOOP_LINKERS.keys()) == [4, 6, 8, 10, 12, 14, 16]
    for llen, (lid, lseq) in cs.CLOSED_LOOP_LINKERS.items():
        assert len(lseq) == llen, f"{lid} length mismatch"
        hyg = w10.count_seq_hygiene(lseq)
        assert hyg["cys_cnt"] == 0 and hyg["pro_cnt"] == 0 and hyg["sequon_cnt"] == 0
        assert hyg["hygiene_000_ok"] == 1

    # 2. compute_linker_stretch_frac exact Euclidean / (3.5 * n_res) & missing-atom fallback
    lnk_cif = tmp_path / "lnk.cif"
    _write_cif_from_records(
        lnk_cif,
        [
            ("ATOM", "CA", 10, "GLY", np.array([0.0, 0.0, 0.0]), "B", "C"),
            ("ATOM", "CA", 15, "SER", np.array([18.9, 0.0, 0.0]), "B", "C"),
        ],
    )
    sf = cs.compute_linker_stretch_frac(lnk_cif, linker_start=10, linker_end=15, chain_id="B")
    assert abs(sf - (18.9 / (3.5 * 6))) < 1e-6  # 0.90
    assert cs.compute_linker_stretch_frac(lnk_cif, linker_start=10, linker_end=99, chain_id="B") == 0.0

    # 3. decide_next_linker_length covers all 5 deterministic paths
    # Priority 1: shrink_n523_roam
    assert cs.decide_next_linker_length(
        10,
        {"fusion_n523_gly_c45": 3, "apo_intra_domain_contacts": 25, "dual_engagement_ok": 0, "stretch_frac": 0.95},
        visited_lengths={10},
    ) == (8, "shrink_n523_roam")

    # Priority 2: grow_apo_collapse
    assert cs.decide_next_linker_length(
        8,
        {"fusion_n523_gly_c45": 0, "apo_intra_domain_contacts": 15, "dual_engagement_ok": 1, "stretch_frac": 0.50},
        visited_lengths={8},
    ) == (10, "grow_apo_collapse")

    # Priority 3a: grow_strain_or_unengaged (dual_engagement_ok == 0)
    assert cs.decide_next_linker_length(
        8,
        {"fusion_n523_gly_c45": 0, "apo_intra_domain_contacts": 0, "dual_engagement_ok": 0, "stretch_frac": 0.40},
        visited_lengths={8},
    ) == (10, "grow_strain_or_unengaged")

    # Priority 3b: grow_strain_or_unengaged (stretch_frac > 0.85)
    assert cs.decide_next_linker_length(
        6,
        {"fusion_n523_gly_c45": 0, "apo_intra_domain_contacts": 2, "dual_engagement_ok": 1, "stretch_frac": 0.90},
        visited_lengths={6},
    ) == (8, "grow_strain_or_unengaged")

    # Priority 4: probe_tighter_avidity
    assert cs.decide_next_linker_length(
        10,
        {"fusion_n523_gly_c45": 0, "apo_intra_domain_contacts": 10, "dual_engagement_ok": 1, "stretch_frac": 0.65},
        visited_lengths={10},
    ) == (8, "probe_tighter_avidity")

    # Converged: visited, below min_len, or above max_len
    assert cs.decide_next_linker_length(
        8,
        {"fusion_n523_gly_c45": 0, "apo_intra_domain_contacts": 0, "dual_engagement_ok": 1, "stretch_frac": 0.60},
        visited_lengths={6, 8},
    ) == (None, "converged")
    assert cs.decide_next_linker_length(
        4,
        {"fusion_n523_gly_c45": 2, "apo_intra_domain_contacts": 0, "dual_engagement_ok": 1, "stretch_frac": 0.50},
        visited_lengths={4},
    ) == (None, "converged")
    assert cs.decide_next_linker_length(
        16,
        {"fusion_n523_gly_c45": 0, "apo_intra_domain_contacts": 0, "dual_engagement_ok": 0, "stretch_frac": 0.92},
        visited_lengths={16},
    ) == (None, "converged")
