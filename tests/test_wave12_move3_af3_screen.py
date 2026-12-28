"""CPU-only unit tests for Wave 12 Move 3 Official AF3 Screen (comp1 + Ca2+ + compact DI)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "glyco_binders" / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "hallucination"))

import run_wave12_move1_a2_di_probe as m1p  # noqa: E402
import run_wave12_move3_af3_screen as m3  # noqa: E402
from af3_hall import predictor, proposals, structure  # noqa: E402


def test_ca2_af3_json_schema_pos_and_neg_and_coordination_scorer(tmp_path: Path) -> None:
    fake_t = "A" * 598 + "NGT" + "A" * (994 - 601)
    t_msa = (f">A\n{fake_t}\n", "", [])
    b_seq = "ADEFGHIKLMNQRTVWY" * 6  # 102 aa, 0/0/0

    pl_pos = m3.build_ca2_af3_json(
        name="t_ca_pos", target_seq=fake_t, target_msa_fields=t_msa,
        binder_seq=b_seq, glycan_anchors_1based=(599,), include_ca2=True, seed=101,
    )
    pl_neg = m3.build_ca2_af3_json(
        name="t_ca_neg", target_seq=fake_t, target_msa_fields=t_msa,
        binder_seq=b_seq, glycan_anchors_1based=(599,), include_ca2=False, seed=101,
    )
    lig_pos = [e["ligand"] for e in pl_pos["sequences"] if "ligand" in e]
    lig_neg = [e["ligand"] for e in pl_neg["sequences"] if "ligand" in e]
    assert len(lig_pos) == 13 and len(lig_neg) == 12
    assert any(lg["id"] == "O" and lg["ccdCodes"] == ["CA"] for lg in lig_pos)
    assert not any(lg["ccdCodes"] == ["CA"] for lg in lig_neg)
    # Chain O (Ca2+) must NOT be in covalent bondedAtomPairs
    assert all(p[0][0] != "O" and p[1][0] != "O" for p in pl_pos["bondedAtomPairs"])
    assert all(e["protein"]["pairedMsa"] == "" and e["protein"]["templates"] == [] for e in pl_pos["sequences"] if "protein" in e)

    # Apo +CA & -CA
    apo_ca = m3.build_ca2_af3_json(name="apo_ca", target_seq=None, target_msa_fields=None, binder_seq=b_seq, include_ca2=True, seed=101)
    assert len(apo_ca["sequences"]) == 2 and apo_ca["sequences"][1] == {"ligand": {"id": "O", "ccdCodes": ["CA"]}}

    # Blocker #3: Ca2+ coordination scorer enforces [2.1, 2.9] A AND n_binder_ca_oxygens >= 5 + gal_cisdiol_ok
    base_header = [
        "data_ca2",
        "loop_",
        "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol", "_atom_site.label_atom_id",
        "_atom_site.label_comp_id", "_atom_site.auth_asym_id", "_atom_site.auth_seq_id",
        "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z", "_atom_site.pdbx_PDB_model_num",
        "ATOM 1 C CA ALA A 1 30.000 0.000 0.000 1",
        "ATOM 2 O OE1 GLN B 1 2.400 0.000 0.000 1",
        "ATOM 3 O OD1 ASP B 2 -2.400 0.000 0.000 1",
        "ATOM 4 O OE1 GLU B 3 0.000 2.400 0.000 1",
        "ATOM 5 O OD1 ASN B 4 0.000 -2.400 0.000 1",
        "HETATM 6 CA CA CA O 1 0.000 0.000 0.000 1",
        "HETATM 7 O O3 GAL M 1 0.000 0.000 2.500 1",
        "HETATM 8 O O4 GAL M 1 0.800 0.000 2.400 1",
    ]
    # Only 4 oxygens -> fails n_binder_ca_oxygens >= 5
    cif_4 = tmp_path / "ca2_4ox.cif"
    cif_4.write_text("\n".join(base_header) + "\n", encoding="utf-8")
    sc4 = m3.score_ca2_coordination_from_cif(cif_4, winner_gal="M")
    assert sc4["n_binder_ca_oxygens"] == 4 and sc4["gal_cisdiol_ok"] is True and sc4["ca2_bridge_ok"] is False

    # 5th oxygen (bidentate ASP B 2 OD2 at 2.35 A) -> passes!
    cif_5 = tmp_path / "ca2_5ox.cif"
    cif_5.write_text("\n".join(base_header + ["ATOM 9 O OD2 ASP B 2 -1.700 -1.650 0.000 1"]) + "\n", encoding="utf-8")
    sc5 = m3.score_ca2_coordination_from_cif(cif_5, winner_gal="M")
    assert sc5["n_binder_ca_oxygens"] == 5 and sc5["ca2_clash_lt21A"] == 0 and sc5["ca2_bridge_ok"] is True

    # Atom at 1.85 A (< 2.1 A) -> detected as clash & fails ca2_bridge_ok!
    cif_cl = tmp_path / "ca2_clash.cif"
    cif_cl.write_text(
        "\n".join(base_header + ["ATOM 9 O OD2 ASP B 2 -1.700 -1.650 0.000 1", "ATOM 10 O OD2 ASP B 5 1.850 0.000 0.000 1"]) + "\n",
        encoding="utf-8",
    )
    sc_cl = m3.score_ca2_coordination_from_cif(cif_cl, winner_gal="M")
    assert sc_cl["ca2_clash_lt21A"] == 1 and sc_cl["ca2_bridge_ok"] is False


def test_blocker2_ca2_chain_o_excluded_from_glycan_chains_and_clash22(tmp_path: Path) -> None:
    """Blocker #2: Chain O (CA) at 2.15 A from B:ASP.OD2 must NOT enter glycan_chains (12 != 13) or trigger gly_clash_22A."""
    lines = [
        "data_ca2_n624",
        "loop_",
        "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol", "_atom_site.label_atom_id",
        "_atom_site.label_comp_id", "_atom_site.auth_asym_id", "_atom_site.auth_seq_id",
        "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z", "_atom_site.pdbx_PDB_model_num",
        "ATOM 1 C CA ASN A 599 50.000 0.000 0.000 1",
        # Binder ASP.OD2 sits 2.15 A from Chain O (CA) at origin, far from all 12 sugars C..N
        "ATOM 2 O OD2 ASP B 1 2.150 0.000 0.000 1",
        "HETATM 3 CA CA CA O 1 0.000 0.000 0.000 1",
    ]
    aid = 4
    for idx, ch_id in enumerate(m3.SINGLE_GLYCAN_CHAINS):
        ccd = "GAL" if ch_id in ("L", "M", "N") else "NAG"
        lines.append(f"HETATM {aid} C C1 {ccd} {ch_id} 1 {20.0 + idx * 1.5:.3f} 0.000 0.000 1")
        aid += 1
    cif = tmp_path / "ca2_with_12_sugars.cif"
    cif.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Filtered with SINGLE_GLYCAN_CHAINS (C..N): exactly 12 sugars, 0 gly_clash_22A!
    geo = m1p.score_split_domain_full994_holo(
        cif,
        m1_ranges_1based=[(1, 1)],
        m2_ranges_1based=[],
        has_n624_glycan=True,
        glycan_chain_ids=m3.SINGLE_GLYCAN_CHAINS,
        anchor_res_1based=599,
        expected_n_sugars=12,
    )
    assert geo["n_glycan_chains_loaded"] == 12
    assert geo["gly_clash_22A"] == 0
    assert geo["clash_22A"] == 0

    # Contrast: unfiltered load WOULD pull Chain O into glycan_chains (13 != 12) and falsely trigger gly_clash_22A=1!
    geo_unfiltered = m1p.score_split_domain_full994_holo(
        cif,
        m1_ranges_1based=[(1, 1)],
        m2_ranges_1based=[],
        has_n624_glycan=True,
        glycan_chain_ids=None,
        anchor_res_1based=599,
        expected_n_sugars=12,
    )
    assert geo_unfiltered["n_glycan_chains_loaded"] == 13
    assert geo_unfiltered["gly_clash_22A"] == 1


def test_di_builder_dnc_gate_no_gs_and_split_column_msa() -> None:
    m2_seq = "ADEFGHIKLMNQRTVWY" * 5  # 85 aa, 0/0/0
    # Rejects d_NC > 12 A
    with pytest.raises(ValueError, match="d_NC"):
        m3.build_di_construct_for_host(host_name="a2_step26", m2_id="too_wide", m2_seq=m2_seq, m2_d_nc_A=12.5)
    # Rejects GS linker
    with pytest.raises(ValueError, match="GS/SG"):
        m3.build_di_construct_for_host(host_name="a2_step26", m2_id="gs_bad", m2_seq=m2_seq, m2_d_nc_A=9.0, l1="GSG", l2="AQA")

    # A2_step26 host: full 0/0/0 hygiene + exact domain reconstruction
    di_a2 = m3.build_di_construct_for_host(host_name="a2_step26", m2_id="m2_ok", m2_seq=m2_seq, m2_d_nc_A=10.2)
    assert proposals.cp_count(di_a2["sequence"]) == 0 and proposals.sequon_count(di_a2["sequence"]) == 0
    m1_rec = "".join(di_a2["sequence"][lo - 1 : hi] for lo, hi in di_a2["m1_ranges_1based"])
    m2_rec = "".join(di_a2["sequence"][lo - 1 : hi] for lo, hi in di_a2["m2_ranges_1based"])
    assert m1_rec == m3.A2_STEP26_SEQ and m2_rec == m2_seq

    # g08_c08 host: exact split-column A3M padding + Blocker #1 apo/homodimer native-Pro + split-MSA parity
    fake_a3m = f">q\n{m3.G08_C08_SEQ}\n>hom1\n" + ("A" * 138) + "\n"
    di_g08 = m3.build_di_construct_for_host(
        host_name="g08_c08", m2_id="m2_ok", m2_seq=m2_seq, m2_d_nc_A=10.2, gal3c_a3m=fake_a3m
    )
    unp, par, tpl = di_g08["binder_msa_fields"]
    assert par == "" and tpl == []
    recs = predictor.parse_a3m(unp)
    assert len(recs) == 2
    assert recs[0][1] == di_g08["sequence"]
    ins_len = len(m2_seq) + 6
    assert recs[1][1] == ("A" * 120) + ("-" * ins_len) + ("A" * 18)

    # Apo & 2x homodimer must NOT crash on g08_c08's 9 native Prolines AND must carry the 2-row split A3M!
    apo_g08 = m3.build_move3_apo_af3_json("apo_g08_ok", di_g08, seed=101)
    hd_g08 = m3.build_move3_homodimer_af3_json("hd_g08_ok", di_g08, seed=101)
    assert apo_g08["sequences"][0]["protein"]["unpairedMsa"] == unp
    assert apo_g08["sequences"][0]["protein"]["pairedMsa"] == ""
    assert len(hd_g08["sequences"]) == 2
    assert all(e["protein"]["unpairedMsa"] == unp and e["protein"]["pairedMsa"] == "" for e in hd_g08["sequences"])

    # De novo A2_step26 apo builder MUST still reject Proline!
    bad_denovo = dict(di_a2, sequence="P" + di_a2["sequence"][1:])
    with pytest.raises((ValueError, proposals.ForbiddenSequenceError)):
        m3.build_move3_apo_af3_json("bad_pro_denovo", bad_denovo, seed=101)


def test_move3_harvest_and_dry_check_local(tmp_path: Path) -> None:
    if not m3.DEFAULT_LOCAL_FULL_BARE_CIF.exists():
        pytest.skip("Local full_bare_model.cif not present")
    # Synthetic Move 2 summary with 1 Ca2+ Arm M survivor + 1 compact DI (d_NC=9.8 A) + 1 rejected wide DI (d_NC=18 A)
    m2_json = tmp_path / "move2_summary.json"
    m2_json.write_text(
        json.dumps(
            {
                "designs": [
                    {
                        "design_id": "w12_ca2_M_001_m01", "track": "ca2", "ca2_arm": "M",
                        "geom_pass": True, "apo_plddt": 92.1, "apo_ca_rmsd": 0.65, "hd_pass": True, "hd_iptm": 0.11,
                        "sequence": "ADEFGHIKLMNQRTVWY" * 6,
                    },
                    {
                        "design_id": "w12_di_001_m01", "track": "di",
                        "geom_pass": True, "geom": {"d_nc_A": 9.8}, "apo_plddt": 91.5, "apo_ca_rmsd": 0.72,
                        "hd_pass": True, "m2_multimer_pass": True, "m2_iptm": 0.81,
                        "sequence": "KDEFGHIKLMNQRTVWY" * 5,
                    },
                    {
                        "design_id": "w12_di_wide_m01", "track": "di",
                        "geom_pass": True, "geom": {"d_nc_A": 18.0}, "apo_plddt": 95.0, "apo_ca_rmsd": 0.50,
                        "hd_pass": True, "sequence": "RDEFGHIKLMNQRTVWY" * 5,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    args = argparse.Namespace(
        full_bare_cif=m3.DEFAULT_LOCAL_FULL_BARE_CIF,
        full_bare_json=Path("/nonexistent/full_bare_data.json"),
        comp1_redesign_json=Path("/nonexistent/redesign.json"),
        comp1_worker_json=m3.DEFAULT_COMP1_WORKER_JSON,
        move2_summary_json=m2_json,
        gal3c_msa_json=m3.DEFAULT_GAL3C_MSA_JSON,
        max_ca2_per_arm=4,
        max_di_anchors=3,
    )
    rep = m3.run_dry_check(args)
    assert rep["status"] == "WAVE12_MOVE3_DRY_CHECK_PASS"
    assert rep["ca2_ccd_schema_ok"] is True
    assert rep["ca2_coord_window_A"] == [2.1, 2.9]
    assert rep["ca2_min_binder_oxygens"] == 5
    assert rep["branch_a_selectivity_modes"] == ["full994_n624", "full994_bare", "full994_n523_only", "full994_dual"]
    assert rep["di_split_column_msa_ok"] is True
    assert rep["di_g08_apo_hd_msa_verified"] is True
    assert rep["harvested_counts"]["branch_b"] == 1
    assert rep["harvested_counts"]["branch_c"] == 2  # 1 compact M2 -> 2 hosts (g08_c08 + a2_step26); wide M2 excluded!
    assert rep["harvested_ids"]["branch_c"] == ["DI_g08_c08_w12_di_001_m01", "DI_a2_step26_w12_di_001_m01"]

    # Verify single-glycan n523_only extraction uses glycan_mode="n624" (indices 2..14) and returns non-zero ipTM!
    mat = [[0.0] * 14 for _ in range(14)]
    mat[0][1] = mat[1][0] = 0.18
    for k in range(2, 14):
        mat[1][k] = mat[k][1] = 0.55
    ip_n523 = m3.b1.extract_decomposed_fusion_iptms({"iptm": 0.42, "chain_pair_iptm": mat}, glycan_mode="n624")
    assert ip_n523["m1_glyco_ipTM"] == pytest.approx(0.55)


def test_fix1_fix2_move2_fallback_merge_bb_dedup_and_require_di(tmp_path: Path) -> None:
    """Fix 1 + Fix 2: fallback merge without wave12_move2_summary.json, bb_id dedup preserving 052_m01, linear reserve separation, and fail-loud --include-di."""
    m2_dir = tmp_path / "wave12_move2_work_rfd4_mpnn"
    (m2_dir / "track_di").mkdir(parents=True)
    (m2_dir / "local_af2" / "apo").mkdir(parents=True)
    (m2_dir / "local_af2" / "homodimer").mkdir(parents=True)

    seq_base = "ADEFGHIKLMNQRTVWY" * 5  # 85 aa, 0/0/0
    track_di_rows = [
        # Duplicate BB 052: m01 has higher apo_plddt (94.2 vs 91.0) -> MUST keep 052_m01!
        {"design_id": "w12_di_052_m01", "bb_id": "w12_di_052", "track": "di", "geom_pass": True, "geom_pass_mode": "domain_insertion", "geom": {"d_nc_A": 4.27, "bsa_A2": 751.5}, "sequence": "A" + seq_base[1:]},
        {"design_id": "w12_di_052_m02", "bb_id": "w12_di_052", "track": "di", "geom_pass": True, "geom_pass_mode": "domain_insertion", "geom": {"d_nc_A": 4.27, "bsa_A2": 751.5}, "sequence": "D" + seq_base[1:]},
        {"design_id": "w12_di_021_m02", "bb_id": "w12_di_021", "track": "di", "geom_pass": True, "geom_pass_mode": "domain_insertion", "geom": {"d_nc_A": 5.78, "bsa_A2": 702.6}, "sequence": "E" + seq_base[1:]},
        {"design_id": "w12_di_033_m01", "bb_id": "w12_di_033", "track": "di", "geom_pass": True, "geom_pass_mode": "domain_insertion", "geom": {"d_nc_A": 6.15, "bsa_A2": 711.5}, "sequence": "F" + seq_base[1:]},
        {"design_id": "w12_di_055_m01", "bb_id": "w12_di_055", "track": "di", "geom_pass": True, "geom_pass_mode": "domain_insertion", "geom": {"d_nc_A": 9.84, "bsa_A2": 583.5}, "sequence": "G" + seq_base[1:]},
        {"design_id": "w12_di_041_m02", "bb_id": "w12_di_041", "track": "di", "geom_pass": True, "geom_pass_mode": "domain_insertion", "geom": {"d_nc_A": 10.05, "bsa_A2": 547.7}, "sequence": "H" + seq_base[1:]},
        {"design_id": "w12_di_010_m02", "bb_id": "w12_di_010", "track": "di", "geom_pass": True, "geom_pass_mode": "domain_insertion", "geom": {"d_nc_A": 11.67, "bsa_A2": 588.7}, "sequence": "I" + seq_base[1:]},
        # Linear reserve (12 < d_NC <= 14) -> kept separate from compact DI!
        {"design_id": "w12_di_047_m02", "bb_id": "w12_di_047", "track": "di", "geom_pass": True, "geom_pass_mode": "linear_reserve", "geom": {"d_nc_A": 13.11, "bsa_A2": 640.0}, "sequence": "K" + seq_base[1:]},
        # Fails homodimer gate -> MUST be excluded!
        {"design_id": "w12_di_099_m01", "bb_id": "w12_di_099", "track": "di", "geom_pass": True, "geom_pass_mode": "domain_insertion", "geom": {"d_nc_A": 4.00, "bsa_A2": 800.0}, "sequence": "L" + seq_base[1:]},
        # Fails apo_plddt < 88 -> MUST be excluded!
        {"design_id": "w12_di_098_m01", "bb_id": "w12_di_098", "track": "di", "geom_pass": True, "geom_pass_mode": "domain_insertion", "geom": {"d_nc_A": 3.50, "bsa_A2": 810.0}, "sequence": "M" + seq_base[1:]},
    ]
    (m2_dir / "track_di" / "track_di_designs.json").write_text(json.dumps(track_di_rows), encoding="utf-8")

    apo_res = {
        "w12_di_052_m01": {"apo_plddt": 94.2, "apo_ca_rmsd": 0.62},
        "w12_di_052_m02": {"apo_plddt": 91.0, "apo_ca_rmsd": 0.70},
        "w12_di_021_m02": {"apo_plddt": 93.1, "apo_ca_rmsd": 0.58},
        "w12_di_033_m01": {"apo_plddt": 92.4, "apo_ca_rmsd": 0.65},
        "w12_di_055_m01": {"apo_plddt": 90.8, "apo_ca_rmsd": 0.81},
        "w12_di_041_m02": {"apo_plddt": 91.5, "apo_ca_rmsd": 0.74},
        "w12_di_010_m02": {"apo_plddt": 90.1, "apo_ca_rmsd": 0.85},
        "w12_di_047_m02": {"apo_plddt": 93.0, "apo_ca_rmsd": 0.60},
        "w12_di_099_m01": {"apo_plddt": 95.0, "apo_ca_rmsd": 0.50},
        "w12_di_098_m01": {"apo_plddt": 84.5, "apo_ca_rmsd": 0.70},
    }
    hd_res = {k: {"hd_iptm": 0.12, "hd_pass": True} for k in apo_res}
    hd_res["w12_di_099_m01"] = {"hd_iptm": 0.55, "hd_pass": False}
    (m2_dir / "local_af2" / "apo" / "af2_results.json").write_text(json.dumps(apo_res), encoding="utf-8")
    (m2_dir / "local_af2" / "homodimer" / "af2_hd_results.json").write_text(json.dumps(hd_res), encoding="utf-8")

    # wave12_move2_summary.json intentionally DOES NOT EXIST!
    missing_summary = m2_dir / "wave12_move2_summary.json"
    assert not missing_summary.exists()

    h = m3.harvest_move3_candidates(
        comp1_redesign_json=None,
        comp1_worker_json=None,
        move2_summary_json=missing_summary,
        gal3c_msa_json=m3.DEFAULT_GAL3C_MSA_JSON,
        include_di=True,
        require_di=True,
    )
    assert h["move2_source"] == "fallback_merge"
    assert h["branch_b"] == []  # 0 ca2 candidates -> clean empty list
    anchor_ids = [a["design_id"] for a in h["branch_c_m2_anchors"]]
    assert anchor_ids == [
        "w12_di_052_m01",
        "w12_di_021_m02",
        "w12_di_033_m01",
        "w12_di_055_m01",
        "w12_di_041_m02",
        "w12_di_010_m02",
    ]
    assert [a["design_id"] for a in h["branch_c_linear_reserve"]] == ["w12_di_047_m02"]

    # Fail-loud assertion when --include-di is active and 0 DI candidates exist!
    empty_dir = tmp_path / "empty_m2"
    empty_dir.mkdir()
    with pytest.raises(RuntimeError, match="Zero compact DI candidates"):
        m3.harvest_move3_candidates(
            comp1_redesign_json=None,
            comp1_worker_json=None,
            move2_summary_json=empty_dir / "wave12_move2_summary.json",
            include_di=True,
            require_di=True,
        )


def test_fix3_pass1_standalone_m2_triage_strict_fallback_and_zero(tmp_path: Path) -> None:
    """Fix 3: Pass-1 standalone M2 Sushi4-5 (549..726, bkt 384) JSON/scoring + strict, 0.45 fallback, and zero-pass skip."""
    fake_994 = "A" * 548 + "M" * 63 + "L" * 18 + "H" * 40 + "V" * 57 + "G" * (994 - 726)
    fake_msa = (f">q\n{fake_994}\n>hom\n" + ("A" * 994) + "\n", "", [])
    m2_seq = "ADEFGHIKLMNQRTVWY" * 5  # 85 aa

    pl = m3.build_standalone_m2_sushi45_af3_json(
        name="p1_m2_s45_test", full994_seq=fake_994, full994_msa_fields=fake_msa, m2_seq=m2_seq, seed=101
    )
    assert len(pl["sequences"]) == 2
    pA, pB = pl["sequences"][0]["protein"], pl["sequences"][1]["protein"]
    assert len(pA["sequence"]) == 178 and pA["sequence"].startswith("M" * 63) and pA["sequence"].endswith("V" * 57)
    assert len(pA["sequence"]) + len(pB["sequence"]) <= 384
    assert pA["pairedMsa"] == "" and pB["pairedMsa"] == "" and pA["templates"] == [] and pB["templates"] == []
    assert len(predictor.parse_a3m(pA["unpairedMsa"])) == 2

    # Score synthetic Sushi4-5 + M2 CIF: 12 heavy-atom pairs to S4 (res 10) + 8 to S5c (res 70) -> strict pass!
    cif_lines = [
        "data_p1_m2",
        "loop_",
        "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol", "_atom_site.label_atom_id",
        "_atom_site.label_comp_id", "_atom_site.auth_asym_id", "_atom_site.auth_seq_id",
        "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z", "_atom_site.pdbx_PDB_model_num",
    ]
    aid = 1
    # 4 target atoms in S4 (res 10) at x=0, 3 binder atoms at x=3.5 -> 12 pairs < 4.5 A
    for k in range(4):
        cif_lines.append(f"ATOM {aid} C C{k} ALA A 10 0.000 {k * 0.4:.3f} 0.000 1")
        aid += 1
    for k in range(3):
        cif_lines.append(f"ATOM {aid} C C{k} ALA B 1 3.500 {k * 0.4:.3f} 0.000 1")
        aid += 1
    # 4 target atoms in S5 core (res 70) at x=30, 2 binder atoms at x=33.5 -> 8 pairs < 4.5 A
    for k in range(4):
        cif_lines.append(f"ATOM {aid} C C{k} ALA A 70 30.000 {k * 0.4:.3f} 0.000 1")
        aid += 1
    for k in range(2):
        cif_lines.append(f"ATOM {aid} C C{k} ALA B 2 33.500 {k * 0.4:.3f} 0.000 1")
        aid += 1
    cif_p = tmp_path / "p1_s45.cif"
    cif_p.write_text("\n".join(cif_lines) + "\n", encoding="utf-8")
    sc = m3.score_standalone_m2_sushi45_cif(cif_p, {"iptm": 0.68, "chain_pair_iptm": [[0.8, 0.72], [0.72, 0.8]]})
    assert sc["prot_iptm"] == pytest.approx(0.72)
    assert sc["m2_s4"] == 12 and sc["m2_s5c"] == 8 and sc["m2_s4_res"] == 1 and sc["m2_s5c_res"] == 1

    # Case A: Strict (>= 3 pass) -> top 4 into g08_c08, top 2 into A2_step26!
    base_rows = [
        {"design_id": f"m2_{i}", "bb_id": f"bb_{i}", "sequence": m2_seq, "d_nc_A": 5.0 + i, "m2_s4": 20, "m2_s5c": 12, "prot_iptm": 0.80 - 0.04 * i}
        for i in range(6)
    ]
    dec_strict = m3.select_pass1_m2_triage_winners(base_rows)
    assert dec_strict["triage_mode"] == "strict"
    assert [r["design_id"] for r in dec_strict["selected_for_g08_c08"]] == ["m2_0", "m2_1", "m2_2", "m2_3"]
    assert [r["design_id"] for r in dec_strict["selected_for_a2_step26"]] == ["m2_0", "m2_1"]
    bc_strict = m3.build_branch_c_from_triage_winners(dec_strict, gal3c_a3m=None)
    assert len(bc_strict) == 6
    assert [c["cand_id"] for c in bc_strict] == [
        "DI_g08_c08_m2_0", "DI_g08_c08_m2_1", "DI_g08_c08_m2_2", "DI_g08_c08_m2_3",
        "DI_a2_step26_m2_0", "DI_a2_step26_m2_1",
    ]

    # Case B: Fallback (< 3 strict, e.g. 1 strict + 2 >= 0.45) -> top 2 with prot_iptm >= 0.45!
    fb_rows = [
        {"design_id": "m2_strict", "bb_id": "bb_0", "sequence": m2_seq, "d_nc_A": 5.0, "m2_s4": 15, "m2_s5c": 8, "prot_iptm": 0.58},
        {"design_id": "m2_fb1", "bb_id": "bb_1", "sequence": m2_seq, "d_nc_A": 6.0, "m2_s4": 8, "m2_s5c": 5, "prot_iptm": 0.51},
        {"design_id": "m2_fb2", "bb_id": "bb_2", "sequence": m2_seq, "d_nc_A": 7.0, "m2_s4": 4, "m2_s5c": 4, "prot_iptm": 0.47},
        {"design_id": "m2_low", "bb_id": "bb_3", "sequence": m2_seq, "d_nc_A": 8.0, "m2_s4": 2, "m2_s5c": 2, "prot_iptm": 0.30},
    ]
    dec_fb = m3.select_pass1_m2_triage_winners(fb_rows)
    assert dec_fb["triage_mode"] == "fallback_045"
    assert [r["design_id"] for r in dec_fb["selected_for_g08_c08"]] == ["m2_strict", "m2_fb1"]
    assert [r["design_id"] for r in dec_fb["selected_for_a2_step26"]] == ["m2_strict", "m2_fb1"]

    # Case C: Zero meet >= 0.45 -> clean zero_pass_skip_branch_c!
    zero_rows = [
        {"design_id": f"m2_z{i}", "bb_id": f"bb_{i}", "sequence": m2_seq, "d_nc_A": 5.0 + i, "m2_s4": 2, "m2_s5c": 1, "prot_iptm": 0.35}
        for i in range(6)
    ]
    dec_zero = m3.select_pass1_m2_triage_winners(zero_rows)
    assert dec_zero["triage_mode"] == "zero_pass_skip_branch_c"
    assert dec_zero["n_selected"] == 0 and m3.build_branch_c_from_triage_winners(dec_zero) == []


def test_fix4_fix5_hit_gated_pass2b_branch_a_and_c_and_zero_ca2_skip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix 4 + Fix 5: End-to-end mocked run_move3_screen verifies Pass 2A -> Pass 2B hit-gating (incl. full994_dual on Branch C) & 0-ca2 clean skip."""
    # Direct unit checks on should_trigger_pass2b
    assert m3.should_trigger_pass2b([{"mode": "full994_n624", "m1_n624_c45": 10, "n624_glycan_iptm": 0.10}])[0] is True
    assert m3.should_trigger_pass2b([{"mode": "full994_n624", "m1_n624_c45": 0, "n624_glycan_iptm": 0.25}])[0] is True
    assert m3.should_trigger_pass2b([{"mode": "full994_n624", "m1_n624_c45": 9, "n624_glycan_iptm": 0.24}])[0] is False

    # Build synthetic inputs: 2 Branch A comp1 (1 hit, 1 miss), 0 Branch B ca2, 1 Move 2 DI anchor -> 2 Branch C DI (g08 hit, A2 miss)
    comp1_json = tmp_path / "comp1_redesign.json"
    seq_a_hit = "ADEFGHIKLMNQRTVWY" * 6
    seq_a_miss = "KDEFGHIKLMNQRTVWY" * 6
    comp1_json.write_text(
        json.dumps(
            {
                "designs": [
                    {"cand_id": "optc_composite_029_rd01", "sequence": seq_a_hit},
                    {"cand_id": "optc_composite_029_rd13", "sequence": seq_a_miss},
                ]
            }
        ),
        encoding="utf-8",
    )
    m2_dir = tmp_path / "move2"
    (m2_dir / "track_di").mkdir(parents=True)
    (m2_dir / "local_af2" / "apo").mkdir(parents=True)
    (m2_dir / "local_af2" / "homodimer").mkdir(parents=True)
    m2_seq = "RDEFGHIKLMNQRTVWY" * 5
    (m2_dir / "track_di" / "track_di_designs.json").write_text(
        json.dumps([{"design_id": "w12_di_052_m01", "bb_id": "w12_di_052", "track": "di", "geom_pass": True, "geom": {"d_nc_A": 4.27, "bsa_A2": 751.5}, "sequence": m2_seq}]),
        encoding="utf-8",
    )
    (m2_dir / "local_af2" / "apo" / "af2_results.json").write_text(json.dumps({"w12_di_052_m01": {"apo_plddt": 93.0, "apo_ca_rmsd": 0.6}}), encoding="utf-8")
    (m2_dir / "local_af2" / "homodimer" / "af2_hd_results.json").write_text(json.dumps({"w12_di_052_m01": {"hd_iptm": 0.1, "hd_pass": True}}), encoding="utf-8")

    fake_994 = "A" * 497 + "NGT" + "A" * (598 - 500) + "NGT" + "A" * (994 - 601)
    monkeypatch.setattr(m3.fv, "_load_full994_seq_and_msa", lambda *_a, **_kw: (fake_994, (f">A\n{fake_994}\n", "", []), False))

    p2_called_modes: dict[str, list[tuple[str, int]]] = {}

    class _FakeRunner:
        def predict_json(self, payload, out_dir: Path, job_name: str):
            out_dir.mkdir(parents=True, exist_ok=True)
            cif = out_dir / f"{job_name}_model.cif"
            cif.write_text("data_mock\n", encoding="utf-8")
            # Determine glycan ipTM for Pass 2A hit-gating:
            # - optc_composite_029_rd01: HIT via m1_n624_c45=14
            # - DI_g08_c08_w12_di_052_m01: HIT via n624_glycan_iptm=0.32
            # - optc_composite_029_rd13 & DI_a2_step26_w12_di_052_m01: MISS
            n_seq = len(payload["sequences"])
            mat = [[0.0] * n_seq for _ in range(n_seq)]
            if "p1_m2_s45_" in job_name:
                mat[0][1] = mat[1][0] = 0.65
            elif "di_g08_c08_" in job_name and "full994_n624" in job_name:
                for k in range(2, min(14, n_seq)):
                    mat[1][k] = mat[k][1] = 0.32
            elif "full994_dual" in job_name:
                for k in range(14, min(26, n_seq)):
                    mat[1][k] = mat[k][1] = 0.40
                for k in range(2, min(14, n_seq)):
                    mat[1][k] = mat[k][1] = 0.05
            elif "full994_n523_only" in job_name:
                for k in range(2, min(14, n_seq)):
                    mat[1][k] = mat[k][1] = 0.04
            sm = {"iptm": 0.65 if "p1_m2_s45_" in job_name else 0.40, "ptm": 0.85, "chain_pair_iptm": mat}
            conf = {"atom_plddts": [90.0], "pae": [[1.0]]}
            (out_dir / f"{job_name}_summary_confidences.json").write_text(json.dumps(sm), encoding="utf-8")
            (out_dir / f"{job_name}_confidences.json").write_text(json.dumps(conf), encoding="utf-8")
            return cif, sm, conf

    monkeypatch.setattr(m3, "score_standalone_m2_sushi45_cif", lambda _cp, _sm: {"prot_iptm": 0.65, "m2_s4": 18, "m2_s5c": 10, "m2_hinge_c45": 0, "m2_s4_res": 7, "m2_s5c_res": 5, "prot_clash_22A": 0})
    monkeypatch.setattr(m3.m1p, "score_apo_monomer", lambda *_a, **_kw: {"apo_plddt": 91.0, "apo_ptm": 0.85})
    monkeypatch.setattr(m3.fv, "score_apo_homodimer", lambda *_a, **_kw: {"hd_iptm": 0.11, "hd_ipsae": 0.09, "hd_pass": True})

    def _fake_split_holo(cif_path: Path, **_kw):
        name = cif_path.name
        c45 = 14 if ("optc_composite_029_rd01" in name and "full994_n624" in name) else 2
        return {"m1_n624_c45": c45, "m2_s4_c45": 15, "m2_s5_c45": 8, "clash_22A": 0, "stereo_hard_fail": False}

    monkeypatch.setattr(m3.m1p, "score_split_domain_full994_holo", _fake_split_holo)

    args = argparse.Namespace(
        run_dir=tmp_path / "move3_out",
        model_dir="/unused",
        jax_cache_dir="/unused",
        full_bare_cif=tmp_path / "unused.cif",
        full_bare_json=tmp_path / "unused.json",
        comp1_redesign_json=comp1_json,
        comp1_worker_json=Path("/nonexistent/worker.json"),
        move2_summary_json=m2_dir / "wave12_move2_summary.json",
        gal3c_msa_json=Path("/nonexistent/gal3c.json"),
        max_ca2_per_arm=4,
        max_di_anchors=6,
        include_di=True,
    )
    summary = m3.run_move3_screen(args, runner_p1_override=_FakeRunner(), runner_p2_override=_FakeRunner(), allow_cif_fallback=True)

    assert (args.run_dir / "pass1_m2_triage.json").exists()
    assert summary["move2_source"] == "fallback_merge"
    assert summary["branch_counts"] == {"A_comp1": 2, "B_ca2": 0, "C_di": 2}
    assert set(summary["pass2b_triggered_ids"]) == {"optc_composite_029_rd01", "DI_g08_c08_w12_di_052_m01"}

    for r in summary["full994_rows"]:
        p2_called_modes.setdefault(r["cand_id"], []).append((r["mode"], r["seed"]))

    # Hits (BOTH Branch A comp1 AND Branch C DI!) run Pass 2A + Pass 2B (incl. full994_bare s102, n523_only, AND full994_dual)!
    expected_hit_jobs = [
        ("full994_n624", 101), ("full994_n624", 102), ("full994_bare", 101),
        ("full994_bare", 102), ("full994_n523_only", 101), ("full994_dual", 101),
    ]
    assert p2_called_modes["optc_composite_029_rd01"] == expected_hit_jobs
    assert p2_called_modes["DI_g08_c08_w12_di_052_m01"] == expected_hit_jobs

    # Non-hits run ONLY Pass 2A (3 jobs) and NEVER trigger Pass 2B!
    expected_miss_jobs = [("full994_n624", 101), ("full994_n624", 102), ("full994_bare", 101)]
    assert p2_called_modes["optc_composite_029_rd13"] == expected_miss_jobs
    assert p2_called_modes["DI_a2_step26_w12_di_052_m01"] == expected_miss_jobs


def test_w11_46_real_score_apo_monomer_single_domain_and_no_include_di_dry_check(tmp_path: Path) -> None:
    """W11-46: Non-mocked score_apo_monomer on single-domain CIF with m2_ranges_1based=[] returns apo_plddt_m2=None cleanly, and --no-include-di gives branch_a=8, branch_b=0, branch_c=0."""
    mono_cif = tmp_path / "single_domain_comp1_apo.cif"
    mono_cif.write_text(
        "\n".join(
            [
                "data_comp1_apo",
                "loop_",
                "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol", "_atom_site.label_atom_id",
                "_atom_site.label_comp_id", "_atom_site.auth_asym_id", "_atom_site.auth_seq_id",
                "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z", "_atom_site.pdbx_PDB_model_num",
                "ATOM 1 N N  ALA A 1 0.000 0.000 0.000 1",
                "ATOM 2 C CA ALA A 1 1.458 0.000 0.000 1",
                "ATOM 3 N N  GLY A 2 2.800 0.000 0.000 1",
                "ATOM 4 C CA GLY A 2 4.200 0.000 0.000 1",
                "ATOM 5 N N  VAL A 3 5.600 0.000 0.000 1",
                "ATOM 6 C CA VAL A 3 7.000 0.000 0.000 1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # 1) Real score_apo_monomer (ZERO mocks!) with m2_ranges_1based=[] and 0..100 atom_plddts
    ar = m1p.score_apo_monomer(
        mono_cif,
        {"ptm": 0.8765},
        {"atom_plddts": [92.0, 94.0, 90.0, 88.0, 96.0, 94.0]},
        m1_ranges_1based=[(1, 3)],
        m2_ranges_1based=[],
    )
    assert ar["apo_plddt"] == pytest.approx(92.33, abs=0.02)
    assert ar["apo_plddt_m1"] == pytest.approx(92.33, abs=0.02)
    assert ar["apo_plddt_m2"] is None
    assert ar["apo_ptm"] == pytest.approx(0.8765)
    assert ar["apo_intra_m1_m2_c45"] == 0
    # Verify JSON serialization succeeds cleanly with None
    assert json.loads(json.dumps(ar))["apo_plddt_m2"] is None

    # 2) Also verify empty atom_plddts branch with m2_ranges_1based=[] does NOT crash
    ar_empty = m1p.score_apo_monomer(
        mono_cif, {"ptm": 0.50}, {}, m1_ranges_1based=[(1, 3)], m2_ranges_1based=[]
    )
    assert ar_empty["apo_plddt"] == 0.0 and ar_empty["apo_plddt_m2"] is None and ar_empty["apo_intra_m1_m2_c45"] == 0

    # 3) Verify --dry-check --no-include-di gives branch_a=8, branch_b=0, branch_c=0
    if not m3.DEFAULT_LOCAL_FULL_BARE_CIF.exists():
        pytest.skip("Local full_bare_model.cif not present")
    redesign_json = tmp_path / "comp1_redesign_8.json"
    bases = ["A", "D", "E", "F", "G", "H", "I", "K"]
    redesign_json.write_text(
        json.dumps(
            {
                "designs": [
                    {"cand_id": cid, "sequence": b + ("ADEFGHIKLMNQRTVWY" * 6)}
                    for cid, b in zip(m3.DEFAULT_COMP1_CURATED_IDS, bases)
                ]
            }
        ),
        encoding="utf-8",
    )
    args = argparse.Namespace(
        full_bare_cif=m3.DEFAULT_LOCAL_FULL_BARE_CIF,
        full_bare_json=Path("/nonexistent/full_bare_data.json"),
        comp1_redesign_json=redesign_json,
        comp1_worker_json=Path("/nonexistent/worker.json"),
        move2_summary_json=Path("/nonexistent/move2_summary.json"),
        gal3c_msa_json=m3.DEFAULT_GAL3C_MSA_JSON,
        max_ca2_per_arm=4,
        max_di_anchors=6,
        include_di=False,
    )
    rep = m3.run_dry_check(args)
    assert rep["status"] == "WAVE12_MOVE3_DRY_CHECK_PASS"
    assert rep["harvested_counts"] == {"branch_a": 8, "branch_b": 0, "branch_c": 0}
