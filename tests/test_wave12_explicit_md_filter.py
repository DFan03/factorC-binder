"""Unit tests for Wave 12 Workstream 1C (Part B): Explicit-Solvent OpenMM MD Finalist Filter."""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "glyco_binders" / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "hallucination"))

import run_wave12_explicit_md_filter as md  # noqa: E402
from af3_hall import structure  # noqa: E402


def _write_synthetic_a3g3f_complex_cif(path: Path, *, include_ca2: bool = True) -> None:
    """Emit a synthetic Sushi4-5 (A, ASN51) + binder (B, Q1-cisP2-D3-E4-N5) + full 12-sugar A3G3F (C..N) + optional CA (O)."""
    lines = [
        "data_md_test",
        "loop_",
        "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol", "_atom_site.label_atom_id",
        "_atom_site.label_comp_id", "_atom_site.auth_asym_id", "_atom_site.auth_seq_id",
        "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z", "_atom_site.pdbx_PDB_model_num",
        # Target Chain A (3 residues incl. N-glycosylated ASN 51 with ND2 at (20, 0, 0))
        "ATOM 1 C CA ALA A 50 17.000 0.000 0.000 1",
        "ATOM 2 C CA ASN A 51 20.000 -2.000 0.000 1",
        "ATOM 3 N ND2 ASN A 51 20.000 0.000 0.000 1",
        "ATOM 4 C CA ALA A 52 23.000 0.000 0.000 1",
        # Binder Chain B: Q1-cisP2-D3-E4-N5-D6 coordinating Ca2+ at (0,0,0) AND H-bonding GAL(L) at (0,0,2.5)
        "ATOM 5 C CA GLN B 1 10.000 0.000 0.000 1",
        "ATOM 6 C C  GLN B 1 10.000 1.500 0.000 1",
        "ATOM 7 O OE1 GLN B 1 2.400 0.000 0.000 1",
        "ATOM 8 N N  PRO B 2 11.500 1.500 0.000 1",
        "ATOM 9 C CA PRO B 2 11.500 0.000 0.000 1",
        "ATOM 10 C CA ASP B 3 -5.000 0.000 0.000 1",
        "ATOM 11 O OD1 ASP B 3 -2.400 0.000 0.000 1",
        "ATOM 12 O OD2 ASP B 3 -1.700 -1.700 0.000 1",
        "ATOM 13 C CA GLU B 4 0.000 5.000 0.000 1",
        "ATOM 14 O OE1 GLU B 4 0.000 2.400 0.000 1",
        "ATOM 15 O OE2 GLU B 4 0.000 2.600 3.000 1",  # realistic 2.65 A direct H-bond to GAL(L) O3!
        "ATOM 16 C CA ASN B 5 0.000 -5.000 0.000 1",
        "ATOM 17 O OD1 ASN B 5 0.000 -2.400 0.000 1",
        "ATOM 18 N ND2 ASN B 5 0.700 -2.600 2.900 1",  # realistic 2.65 A direct H-bond to GAL(L) O4!
        # Full 12-sugar A3G3F tree (C..N); NAGs carry C7/O7/C8 + leaving O1 to test GLYCAM rename & O1 stripping!
        "HETATM 19 C C1 NAG C 1 20.000 1.450 0.000 1",
        "HETATM 20 O O1 NAG C 1 20.500 1.450 1.200 1",
        "HETATM 21 O O4 NAG C 1 20.000 4.000 0.000 1",
        "HETATM 22 O O6 NAG C 1 22.000 3.000 0.000 1",
        "HETATM 23 C C7 NAG C 1 19.000 2.000 1.000 1",
        "HETATM 24 O O7 NAG C 1 18.500 2.500 1.500 1",
        "HETATM 25 C C8 NAG C 1 18.000 1.500 1.000 1",
        "HETATM 26 C C1 NAG D 1 20.000 5.450 0.000 1",
        "HETATM 27 O O4 NAG D 1 20.000 8.000 0.000 1",
        "HETATM 28 C C7 NAG D 1 19.000 6.000 1.000 1",
        "HETATM 29 O O7 NAG D 1 18.500 6.500 1.500 1",
        "HETATM 30 C C8 NAG D 1 18.000 5.500 1.000 1",
        "HETATM 31 C C1 FUC E 1 23.450 3.000 0.000 1",
        "HETATM 32 C C1 BMA F 1 20.000 9.450 0.000 1",
        "HETATM 33 O O3 BMA F 1 18.500 11.000 0.000 1",
        "HETATM 34 O O6 BMA F 1 21.500 11.000 0.000 1",
        "HETATM 35 C C1 MAN G 1 17.500 12.000 0.000 1",
        "HETATM 36 O O2 MAN G 1 16.000 13.000 0.000 1",
        "HETATM 37 O O4 MAN G 1 18.000 14.000 0.000 1",
        "HETATM 38 C C1 MAN H 1 22.500 12.000 0.000 1",
        "HETATM 39 O O2 MAN H 1 23.500 13.500 0.000 1",
        "HETATM 40 C C1 NAG I 1 15.000 14.000 0.000 1",
        "HETATM 41 O O4 NAG I 1 13.500 15.000 0.000 1",
        "HETATM 42 C C7 NAG I 1 14.500 14.500 1.000 1",
        "HETATM 43 C C1 NAG J 1 18.000 15.450 0.000 1",
        "HETATM 44 O O4 NAG J 1 18.000 18.000 0.000 1",
        "HETATM 45 C C1 NAG K 1 24.500 14.500 0.000 1",
        "HETATM 46 O O4 NAG K 1 25.500 16.500 0.000 1",
        # Terminal GAL(L) coordinating Ca2+ at (0,0,0) with O3/O4 at ~2.5 A
        "HETATM 47 C C1 GAL L 1 1.000 0.000 3.800 1",
        "HETATM 48 O O3 GAL L 1 0.000 0.000 2.500 1",
        "HETATM 49 O O4 GAL L 1 0.700 0.000 2.400 1",
        "HETATM 50 C C1 GAL M 1 18.000 19.450 0.000 1",
        "HETATM 51 C C1 GAL N 1 26.500 17.500 0.000 1",
    ]
    if include_ca2:
        lines.append("HETATM 52 CA CA CA O 1 0.000 0.000 0.000 1")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_a3g3f_glycam_topology_prep_both_tracks_and_all_4_stages(tmp_path: Path) -> None:
    """Verify exact GLYCAM-06j-1 NLN/A3G3F renaming, NAG C7/O7/C8 -> C2N/O2N/CME, O1 strip, 12 CONECT bonds, and Track 3 vs Track 4 ions."""
    cif_p = tmp_path / "holo_ca2.cif"
    _write_synthetic_a3g3f_complex_cif(cif_p, include_ca2=True)

    # 1) Track 3 holo: NLN + all 12 GLYCAM residues + 12 glycosidic bonds + 1 Ca2+ ion
    holo_t3 = tmp_path / "t3_holo.pdb"
    meta_t3 = md.prepare_stage_pdb(cif_p, holo_t3, stage="holo", track="track3_ca2", forcefield="amber_glycam_opc")
    pdb_txt = holo_t3.read_text(encoding="utf-8")
    assert meta_t3["n_glyc_asn_resid"] == 51
    assert meta_t3["n_glycan_residues"] == 12
    assert meta_t3["n_glycosidic_bonds"] == 12
    assert meta_t3["n_ca2_ions"] == 1
    assert meta_t3["glycan_residue_codes"] == {
        "C": "UYB", "D": "4YB", "E": "0fA", "F": "VMB", "G": "YMA", "H": "2MA",
        "I": "4YB", "J": "4YB", "K": "4YB", "L": "0LB", "M": "0LB", "N": "0LB",
    }
    assert " NLN A  51" in pdb_txt
    assert " C2N UYB C   1" in pdb_txt and " O2N UYB C   1" in pdb_txt and " CME UYB C   1" in pdb_txt
    assert " O1  UYB" not in pdb_txt and " C7  UYB" not in pdb_txt
    assert pdb_txt.count("CONECT") == 12
    assert any(ln.startswith("HETATM") and ln[12:16].strip() == "CA" and ln[17:20].strip() == "CA" and ln[76:78].strip() == "CA" for ln in pdb_txt.splitlines())

    # 2) Track 4 holo: metal-free (0 Ca2+ ions even if present in input!), preserves all 12 GLYCAM sugars
    holo_t4 = tmp_path / "t4_holo.pdb"
    meta_t4 = md.prepare_stage_pdb(cif_p, holo_t4, stage="holo", track="track4_polar", forcefield="amber_glycam_opc")
    assert meta_t4["n_ca2_ions"] == 0 and meta_t4["n_glycan_residues"] == 12 and meta_t4["n_glycosidic_bonds"] == 12

    # 3) apo stage: binder Chain B ONLY (0 target, 0 glycan, 0 Ca2+)
    apo_p = tmp_path / "apo.pdb"
    meta_apo = md.prepare_stage_pdb(cif_p, apo_p, stage="apo", track="track3_ca2")
    assert meta_apo["include_target"] is False and meta_apo["include_glycan"] is False and meta_apo["n_ca2_ions"] == 0
    assert " A  51" not in apo_p.read_text(encoding="utf-8") and " B   1" in apo_p.read_text(encoding="utf-8")

    # 4) bare stage: target + binder ONLY (glycan stripped, ASN51 NOT renamed to NLN, 0 Ca2+)
    bare_p = tmp_path / "bare.pdb"
    meta_bare = md.prepare_stage_pdb(cif_p, bare_p, stage="bare", track="track3_ca2")
    bare_txt = bare_p.read_text(encoding="utf-8")
    assert meta_bare["include_target"] is True and meta_bare["include_glycan"] is False and meta_bare["n_ca2_ions"] == 0
    assert " ASN A  51" in bare_txt and " NLN " not in bare_txt


def test_md_trajectory_metrics_water_bridges_and_pass_fail_gating(tmp_path: Path) -> None:
    """Validate real geometric/H-bond/water-bridge/Ca2+/RMSD/bare-escape scoring & pass/fail verdicts for both tracks."""
    cif_p = tmp_path / "holo_ca2.cif"
    _write_synthetic_a3g3f_complex_cif(cif_p, include_ca2=True)

    # 1) End-to-end mock pipeline on Track 3 (passes ALL 4 gates while deriving neighbor_glycan from holo — zero duplicate MD!)
    cfg_t3 = md.MDConfig(track="track3_ca2", forcefield="amber_glycam_opc", smoke_ps=10.0, backend="mock", seed=42)
    assert cfg_t3.effective_duration_ps == 10.0 and cfg_t3.effective_equil_ps == 2.0
    assert cfg_t3.hmr_hydrogen_mass_amu == 3.0 and cfg_t3.equil_discard_frac == 0.0
    run_t3 = tmp_path / "run_t3"
    summ_t3 = md.run_explicit_md_pipeline(cif_p, run_t3, cfg_t3)
    assert summ_t3["verdict"]["md_finalist_pass"] is True, summ_t3["verdict"]
    assert all(summ_t3["verdict"]["stage_pass"][s] for s in md.FINALIST_MD_STAGES)
    assert summ_t3["stage_runs"]["neighbor_glycan"]["derived_from_stage"] == "holo"
    assert summ_t3["stage_metrics"]["neighbor_glycan"]["derived_from_holo_traj"] is True
    assert summ_t3["stage_metrics"]["holo"]["ca2_qdend_coord_mean"] >= 4.5
    assert summ_t3["stage_metrics"]["holo"]["ca2_gal_bridge_occupancy"] >= 0.85
    assert summ_t3["stage_metrics"]["holo"]["cis_pro_omega_retention"] >= 0.90
    assert summ_t3["stage_metrics"]["bare"]["bare_escaped_ok"] is True
    assert (run_t3 / ".done_wave12_explicit_md").exists()

    # Re-run without --force MUST resume all 4 stages from .done_md_<stage> checkpoints!
    summ_t3_res = md.run_explicit_md_pipeline(cif_p, run_t3, cfg_t3, force=False)
    assert all(summ_t3_res["stage_runs"][s].get("resumed") is True for s in md.FINALIST_MD_STAGES)

    # 2) End-to-end 4-stage mock pipeline on Track 4 (metal-free polar; passes ALL 4 stages!)
    cfg_t4 = md.MDConfig(track="track4_polar", forcefield="amber_glycam_opc", smoke_ps=10.0, backend="mock", seed=99)
    summ_t4 = md.run_explicit_md_pipeline(cif_p, tmp_path / "run_t4", cfg_t4)
    assert summ_t4["verdict"]["md_finalist_pass"] is True, summ_t4["verdict"]
    assert summ_t4["stage_metrics"]["holo"]["direct_hbond_persistent_count"] >= 2
    assert "ca2_qdend_coord_mean" not in summ_t4["stage_metrics"]["holo"]

    # 3) Explicit water-bridged H-bond detection: place HOH O at (0.0, 1.0, 2.5) bridging GLU4.OE1 (0,2.4,0) & GAL.O3 (0,0,2.5)
    holo_pdb = run_t3 / "holo" / "holo_input.pdb"
    wb_pdb = tmp_path / "wb_traj.pdb"
    base_atoms = [ln for ln in holo_pdb.read_text(encoding="utf-8").splitlines() if ln.startswith(("ATOM  ", "HETATM"))]
    # Place HOH O at (0.0, 1.2, 1.3): dist to GLU4.OE1(0,2.4,0)=1.77 A <= 3.5 A AND dist to GAL.O3(0,0,2.5)=1.70 A <= 3.5 A!
    hoh_line = md._format_pdb_atom("HETATM", 900, "O", "HOH", "W", 1, 0.0, 1.2, 1.3, "O").rstrip("\n")
    wb_pdb.write_text(
        "MODEL        1\n" + "\n".join(base_atoms + [hoh_line]) + "\nENDMDL\n"
        "MODEL        2\n" + "\n".join(base_atoms + [hoh_line]) + "\nENDMDL\nEND\n",
        encoding="utf-8",
    )
    wb_frames = md.load_multimodel_pdb_frames(wb_pdb)
    wb_m = md.analyze_stage_trajectory(wb_frames, stage="holo", track="track4_polar")
    assert wb_m["water_bridge_hbond_mean_count"] >= 1.0 and wb_m["water_bridge_occupancy_frac"] == 1.0

    # 4) Negative fail-loud checks: unstable apo pocket, lost Ca2+ bridge, neighbor clash, and non-specific bare lock MUST FAIL!
    bad_t3 = md.evaluate_finalist_md_gates(
        {
            "apo": {"apo_bb_rmsd_mean_A": 1.2, "apo_pocket_heavy_rmsd_mean_A": 2.3},  # > 1.5 A fail!
            "holo": {
                "holo_interface_rmsd_mean_A": 1.4,
                "sugar_bsa_retention_frac": 0.85,
                "direct_hbond_persistent_count": 2,
                "ca2_qdend_coord_mean": 2.0,          # < 4.5 fail!
                "ca2_gal_bridge_occupancy": 0.25,     # < 0.85 fail!
                "cis_pro_omega_retention": 0.50,      # < 0.90 fail!
            },
            "neighbor_glycan": {"neighbor_clash_atoms_mean": 3.5, "neighbor_ejection_drift_A": 1.0, "full_bare_clash_mean": 0.0},
            "bare": {"bare_com_drift_A": 0.4, "bare_contact_retention_frac": 0.95, "bare_escaped_ok": False},
        },
        track="track3_ca2",
    )
    assert bad_t3["md_finalist_pass"] is False
    assert all(not bad_t3["stage_pass"][s] for s in md.FINALIST_MD_STAGES)
    joined_reasons = " ".join(bad_t3["fail_reasons"])
    for key in ("apo_pocket_rmsd", "track3_ca2_qdend", "track3_ca2_gal_occ", "track3_cis_pro_occ", "neighbor_clash", "bare_nonspecific_lock"):
        assert key in joined_reasons


def test_dry_run_manifest_and_optional_real_openmm_smoke(tmp_path: Path) -> None:
    """Verify zero-GPU --dry-run manifest on both tracks (and run a real tiny OpenMM CPU step if openmm is installed)."""
    cif_p = tmp_path / "holo_ca2.cif"
    _write_synthetic_a3g3f_complex_cif(cif_p, include_ca2=True)

    for trk in md.VALID_TRACKS:
        cfg = md.MDConfig(track=trk, forcefield="amber_glycam_opc", duration_ns=100.0)
        rep = md.run_dry_run(cif_p, tmp_path / f"dry_{trk}", cfg)
        assert rep["status"] == "WAVE12_EXPLICIT_MD_DRY_RUN_PASS"
        assert rep["track"] == trk
        assert rep["protocol"]["duration_ns"] == 100.0
        assert rep["protocol"]["ionic_strength_mM"] == 150.0
        assert rep["protocol"]["hmr_hydrogen_mass_amu"] == 3.0
        assert rep["protocol"]["timestep_fs"] == 3.0
        assert rep["protocol"]["equil_discard_frac"] == 0.0
        assert rep["protocol"]["reference_frame_0_minimized"] is True
        assert rep["stages_simulated"] == ["apo", "holo", "bare"]
        assert rep["neighbor_glycan_derived_from_holo"] is True
        assert rep["stage_preps"]["holo"]["n_glycan_residues"] == 12
        assert rep["stage_preps"]["holo"]["n_glycosidic_bonds"] == 12
        assert rep["stage_preps"]["holo"]["n_ca2_ions"] == (1 if trk == "track3_ca2" else 0)
        assert rep["stage_preps"]["bare"]["n_glycan_residues"] == 0

    # If OpenMM is installed on this host (e.g. work CPU), run a real tiny 1-residue apo OpenMM CPU minimization + 2 steps!
    env = md.detect_md_environment()
    if env["ready_for_openmm"] and env["bundled_xmls_ok"].get("amber_glycam_tip3p"):
        mini_cif = tmp_path / "mini_ala.cif"
        mini_cif.write_text(
            "\n".join(
                [
                    "data_mini",
                    "loop_",
                    "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol", "_atom_site.label_atom_id",
                    "_atom_site.label_comp_id", "_atom_site.auth_asym_id", "_atom_site.auth_seq_id",
                    "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z", "_atom_site.pdbx_PDB_model_num",
                    "ATOM 1 N N ALA B 1 0.000 0.000 0.000 1",
                    "ATOM 2 C CA ALA B 1 1.458 0.000 0.000 1",
                    "ATOM 3 C C ALA B 1 2.009 1.420 0.000 1",
                    "ATOM 4 O O ALA B 1 1.251 2.390 0.000 1",
                    "ATOM 5 C CB ALA B 1 1.986 -0.760 -1.217 1",
                    "ATOM 6 N N GLY B 2 3.320 1.540 0.000 1",
                    "ATOM 7 C CA GLY B 2 3.960 2.850 0.000 1",
                    "ATOM 8 C C GLY B 2 5.470 2.750 0.000 1",
                    "ATOM 9 O O GLY B 2 6.050 1.670 0.000 1",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        cfg_real = md.MDConfig(
            track="track4_polar",
            forcefield="amber_glycam_tip3p",
            smoke_ps=0.04,
            equil_ps=0.02,
            padding_nm=1.0,
            backend="openmm",
            platform="CPU",
        )
        out_real = md.run_explicit_md_pipeline(mini_cif, tmp_path / "real_omm", cfg_real, stages=("apo",))
        assert out_real["stage_runs"]["apo"]["backend"] == "openmm"
        assert out_real["stage_runs"]["apo"]["total_solvated_atoms"] > 50


def test_argon1_blockers_pbc_recentering_disulfides_ref_frame0_and_hmr(tmp_path: Path) -> None:
    """Explicit unit tests for Argon-1 Blockers 1-5: PBC boundary crossing, SG-SG disulfides, Frame 0 ref, HMR 3.0 amu."""
    # 1) Blocker 1 & 2: PBC boundary crossing (+60 A shift on binder/Ca2+/bridging water in 60x60x60 box) -> ZERO 40 A jump or 0-H-bond artifact!
    cif_p = tmp_path / "holo_ca2.cif"
    _write_synthetic_a3g3f_complex_cif(cif_p, include_ca2=True)
    holo_pdb = tmp_path / "holo_in.pdb"
    md.prepare_stage_pdb(cif_p, holo_pdb, stage="holo", track="track3_ca2")
    base_atoms = [ln for ln in holo_pdb.read_text(encoding="utf-8").splitlines() if ln.startswith(("ATOM  ", "HETATM"))]

    box_L = 60.0
    cryst1 = f"CRYST1{box_L:9.3f}{box_L:9.3f}{box_L:9.3f}  90.00  90.00  90.00 P 1           1\n"
    hoh_bridge = md._format_pdb_atom("HETATM", 900, "O", "HOH", "W", 1, 0.0, 1.2, 1.3, "O").rstrip("\n")
    hoh_bulk_far = md._format_pdb_atom("HETATM", 901, "O", "HOH", "W", 2, 0.0, 28.0, 28.0, "O").rstrip("\n")

    # Frame 1: intact; Frame 2: binder + Ca2+ + bridging water shifted across +60 A periodic boundary in X!
    shifted_atoms: list[str] = []
    for ln in base_atoms + [hoh_bridge, hoh_bulk_far]:
        cid = ln[21:22].strip()
        rn = ln[17:20].strip().upper()
        x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
        if cid in ("B", "O") or (rn == "HOH" and ln[22:26].strip() == "1"):
            x += box_L  # Periodic image wrap across X wall!
        shifted_atoms.append(f"{ln[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{ln[54:]}")

    pbc_traj = tmp_path / "pbc_jump.pdb"
    pbc_traj.write_text(
        cryst1
        + "MODEL        1\n" + "\n".join(base_atoms + [hoh_bridge, hoh_bulk_far]) + "\nENDMDL\n"
        + "MODEL        2\n" + "\n".join(shifted_atoms) + "\nENDMDL\nEND\n",
        encoding="utf-8",
    )
    frames = md.load_multimodel_pdb_frames(pbc_traj, apply_pbc_recenter=True)
    assert len(frames) == 2
    # Distant bulk water (28 A away) MUST be filtered out by cKDTree 6.5 A shell, leaving ONLY the bridging water!
    assert len(frames[0]["water_o_xyz"]) == 1 and len(frames[1]["water_o_xyz"]) == 1
    m_holo = md.analyze_stage_trajectory(frames, stage="holo", track="track3_ca2")
    assert m_holo["holo_interface_rmsd_mean_A"] < 0.01  # ZERO false 60 A jump!
    assert m_holo["direct_hbond_persistent_count"] >= 2
    assert m_holo["water_bridge_occupancy_frac"] == 1.0
    assert m_holo["ca2_gal_bridge_occupancy"] == 1.0

    # 2) Blocker 3: Disulfide SG-SG detection (< 2.5 A) & HMR 3.0 amu (CH3 carbon mass > 6.0 amu!)
    assert md.MDConfig().hmr_hydrogen_mass_amu == 3.0
    ch3_carbon_mass = 12.011 - 3.0 * (md.MDConfig().hmr_hydrogen_mass_amu - 1.008)
    assert ch3_carbon_mass > 6.0

    ss_cif = tmp_path / "ss_test.cif"
    ss_cif.write_text(
        "\n".join(
            [
                "data_ss",
                "loop_",
                "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol", "_atom_site.label_atom_id",
                "_atom_site.label_comp_id", "_atom_site.auth_asym_id", "_atom_site.auth_seq_id",
                "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z", "_atom_site.pdbx_PDB_model_num",
                # Pair 1: CYS 551 - CYS 596 (SG-SG = 2.04 A)
                "ATOM 1 S SG CYS A 551 0.000 0.000 0.000 1",
                "ATOM 2 S SG CYS A 596 2.040 0.000 0.000 1",
                # Pair 2: CYS 582 - CYS 609 (SG-SG = 2.05 A)
                "ATOM 3 S SG CYS A 582 10.000 0.000 0.000 1",
                "ATOM 4 S SG CYS A 609 12.050 0.000 0.000 1",
                # Unpaired free CYS 700 far away (should NOT form disulfide)
                "ATOM 5 S SG CYS A 700 30.000 0.000 0.000 1",
                "ATOM 6 C CA ALA B 1 50.000 0.000 0.000 1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    ss_pdb = tmp_path / "ss_out.pdb"
    pm_ss = md.prepare_stage_pdb(ss_cif, ss_pdb, stage="bare", track="track4_polar")
    assert pm_ss["n_disulfide_bonds"] == 2
    assert {(d["resid1"], d["resid2"]) for d in pm_ss["disulfide_bonds"]} == {(551, 596), (582, 609)}
    ss_txt = ss_pdb.read_text(encoding="utf-8")
    assert ss_txt.count("SSBOND") == 2 and ss_txt.count("CONECT") == 2

    # 3) Blocker 4: Minimized Reference Frame 0 catches equilibration drift immediately & equil_discard_frac=0.0 evaluates ALL prod frames!
    apo_pdb = tmp_path / "apo_drift.pdb"
    ref_b = [ln for ln in base_atoms if ln[21:22].strip() == "B"]
    drifted_b = []
    for ln in ref_b:
        x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
        # Perturb sidechain OE1/OD1/ND2 by +3.0 A in all production frames (simulating pocket collapse during equilibration!)
        an = ln[12:16].strip().upper()
        if an in ("OE1", "OE2", "OD1", "OD2", "ND2"):
            x += 3.0
        drifted_b.append(f"{ln[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{ln[54:]}")
    models = ["MODEL        1\n" + "\n".join(ref_b) + "\nENDMDL\n"]
    for m_i in range(2, 7):
        models.append(f"MODEL     {m_i:4d}\n" + "\n".join(drifted_b) + "\nENDMDL\n")
    apo_pdb.write_text("".join(models) + "END\n", encoding="utf-8")
    apo_frames = md.load_multimodel_pdb_frames(apo_pdb, apply_pbc_recenter=False)
    m_apo = md.analyze_stage_trajectory(apo_frames, stage="apo", track="track4_polar", equil_discard_frac=0.0)
    assert m_apo["reference_frame_idx"] == 0
    assert m_apo["n_frames_total"] == 6 and m_apo["n_frames_eval"] == 5  # ALL 5 prod frames evaluated!
    assert m_apo["apo_pocket_heavy_rmsd_mean_A"] > 1.5  # Equilibration pocket collapse CAUGHT against Frame 0!


def test_pbc_sequential_unwrap_elongated_70A_chain_in_85A_box_zero_teleport() -> None:
    """Verify sequential chain unwrapping handles an elongated 70 A chain (> L/2) in an 85 A box crossing PBC with 0 teleportation."""
    box = np.asarray([85.0, 85.0, 85.0], dtype=np.float64)
    # 21 consecutive atoms spaced 3.5 A apart -> 70.0 A end-to-end (> L/2 = 42.5 A!), starting at x=50 so atoms 10..20 cross x=85!
    true_chain = np.column_stack([50.0 + 3.5 * np.arange(21), np.full(21, 42.5), np.full(21, 42.5)])
    assert float(true_chain[-1, 0] - true_chain[0, 0]) == pytest.approx(70.0)
    wrapped_chain = true_chain.copy()
    wrapped_chain[:, 0] = np.mod(wrapped_chain[:, 0], box[0])  # atoms past 85 wrap to [0, 35)
    assert float(np.max(np.abs(np.diff(wrapped_chain[:, 0])))) > 75.0  # confirms boundary crossing!

    unwrapped = md._unwrap_molecule_pbc(wrapped_chain, box)
    # Every consecutive bond step must remain exactly 3.5 A, total end-to-end length == 70.0 A, 0.000 A deviation from true_chain!
    step_dists = np.linalg.norm(np.diff(unwrapped, axis=0), axis=1)
    assert np.allclose(step_dists, 3.5, atol=1e-9)
    assert float(np.linalg.norm(unwrapped[-1] - unwrapped[0])) == pytest.approx(70.0, abs=1e-9)
    assert np.allclose(unwrapped - unwrapped[0], true_chain - true_chain[0], atol=1e-9)

    # Also verify recenter_complex_pbc keeps intact 70 A target + nearby binder wrapped across boundary with 0 teleportation
    true_binder = np.column_stack([50.0 + 3.5 * np.arange(5), np.full(5, 48.0), np.full(5, 42.5)])
    wrapped_binder = true_binder.copy()
    wrapped_binder[:, 0] = np.mod(wrapped_binder[:, 0] + box[0], box[0])
    rec = md.recenter_complex_pbc(
        target_xyz=wrapped_chain,
        glycan_xyz_map={},
        binder_xyz=wrapped_binder,
        ca2_xyz=None,
        water_o_xyz=None,
        box_A=box,
    )
    t_rec, b_rec = rec["target_xyz"], rec["binder_xyz"]
    assert float(np.linalg.norm(t_rec[-1] - t_rec[0])) == pytest.approx(70.0, abs=1e-9)
    # Exact relative vector between binder atom 0 and target atom 0 preserved!
    assert np.allclose(b_rec[0] - t_rec[0], true_binder[0] - true_chain[0], atol=1e-9)


def test_w11_54_opencl_priority_apo_glycan_sampler_clustering_and_holo_stabilization(tmp_path: Path) -> None:
    """Verify OpenCL platform priority, binder-free apo_glycan sampling, Man(a1-6) rotamers, L/M/N exposure, medoid PDBs & W11-54 holo RMSF."""
    from scipy.spatial import cKDTree

    # 1) Platform priority: auto MUST prefer CUDA -> OpenCL -> CPU (work has ['Reference', 'CPU', 'OpenCL'] -> OpenCL!)
    assert md.select_openmm_platform_name("auto", ["Reference", "CPU", "OpenCL"]) == "OpenCL"
    assert md.select_openmm_platform_name("auto", ["Reference", "CPU", "OpenCL", "CUDA"]) == "CUDA"
    assert md.select_openmm_platform_name("auto", ["Reference", "CPU"]) == "CPU"
    assert md.select_openmm_platform_name("OpenCL", ["Reference", "CPU", "OpenCL"]) == "OpenCL"

    # 2) Build a binder-free (NO Chain B!) Sushi 4-5 + A3G3F CIF with complete F(BMA) O5-C5-C6-O6 atoms
    full_cif = tmp_path / "with_b.cif"
    _write_synthetic_a3g3f_complex_cif(full_cif, include_ca2=False)
    # Strip Chain B lines & add F(BMA) O5, C5, C6 so Man(a1-6) omega torsion is computable!
    no_b_lines = [ln for ln in full_cif.read_text(encoding="utf-8").splitlines() if " B " not in ln]
    no_b_lines.extend(
        [
            "HETATM 60 O O5 BMA F 1 19.000 10.000 0.000 1",
            "HETATM 61 C C5 BMA F 1 20.000 10.000 0.000 1",
            "HETATM 62 C C6 BMA F 1 20.500 11.000 0.000 1",
        ]
    )
    apo_g_cif = tmp_path / "target_a3g3f_only.cif"
    apo_g_cif.write_text("\n".join(no_b_lines) + "\n", encoding="utf-8")

    # Verify prepare_stage_pdb works cleanly with ZERO Chain B
    prep_pdb = tmp_path / "apo_g_in.pdb"
    pm = md.prepare_stage_pdb(apo_g_cif, prep_pdb, stage="apo_glycan", track="track4_polar")
    assert pm["include_target"] is True and pm["include_binder"] is False and pm["include_glycan"] is True
    assert pm["n_glycan_residues"] == 12 and pm["n_glycosidic_bonds"] == 12 and pm["n_ca2_ions"] == 0

    # 3) Synthetic 10-frame multi-conformer apo_glycan trajectory (Frame 0 ref + 9 prod frames in 3 clusters: 5 gg, 2 gt, 2 tg)
    assert md.classify_man_a16_omega_rotamer(-60.0) == "gg"
    assert md.classify_man_a16_omega_rotamer(60.0) == "gt"
    assert md.classify_man_a16_omega_rotamer(175.0) == "tg"
    assert md.classify_man_a16_omega_rotamer(-170.0) == "tg"

    base_atoms = [ln for ln in prep_pdb.read_text(encoding="utf-8").splitlines() if ln.startswith(("ATOM  ", "HETATM"))]

    def _o6_xyz_for_rotamer(rot: str) -> tuple[float, float, float]:
        # O5=(19,10,0), C5=(20,10,0), C6=(20.5,11,0): place O6 at exact gg (-60), gt (+60), or tg (180)
        if rot == "gg":
            return (20.0, 11.5, -1.0)
        if rot == "gt":
            return (20.0, 11.5, 1.0)
        return (21.5, 11.5, 0.0)

    # 9 eval frames: 5 in cluster A (gg, Arm M folded back near Target A at (20,0,0)), 2 in cluster B (gt), 2 in cluster C (tg)
    frame_specs = [
        ("gg", 0.0, False),  # Frame 0 (minimized ref)
        ("gg", 0.0, True), ("gg", 0.1, True), ("gg", -0.1, True), ("gg", 0.05, True), ("gg", -0.05, True),
        ("gt", 6.0, False), ("gt", 6.1, False),
        ("tg", -6.0, False), ("tg", -6.1, False),
    ]
    traj_p = tmp_path / "apo_gly_multi.pdb"
    t_lines: list[str] = []
    for m_idx, (rot, l_shift, fold_m) in enumerate(frame_specs, start=1):
        t_lines.append(f"MODEL     {m_idx:4d}\n")
        ox, oy, oz = _o6_xyz_for_rotamer(rot)
        for ln in base_atoms:
            cid = ln[21:22].strip()
            an = ln[12:16].strip().upper()
            x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
            if cid == "F" and an == "O6":
                x, y, z = ox, oy, oz
            elif cid == "L":
                y += l_shift
            elif cid == "M" and fold_m:
                x, y, z = 20.0, 2.0, 0.0  # 2.0 A from Target ASN51 ND2 -> folded back (< 4.5 A)!
            t_lines.append(f"{ln[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{ln[54:]}\n")
        t_lines.append("ENDMDL\n")
    t_lines.append("END\n")
    traj_p.write_text("".join(t_lines), encoding="utf-8")

    # Synthetic FullBareStericMap with an obstacle right at Arm N (26.5, 17.5, 0) so Arm N clashes while Arm L is 100% clear!
    cx_t = structure.load_structure(apo_g_cif, target_chain="A", binder_chain="A")
    smap = structure.FullBareStericMap(
        s4_ca=cx_t.target.ca_coords().copy(),
        domain_heavy_xyz=np.asarray([[26.5, 17.5, 0.5]], dtype=np.float64),
        s4_range=(50, 52),
        exclude_ranges=(),
        kdtree=cKDTree(np.asarray([[26.5, 17.5, 0.5]], dtype=np.float64)),
    )
    frs = md.load_multimodel_pdb_frames(traj_p, apply_pbc_recenter=False)
    cl_dir = tmp_path / "apo_gly_clusters"
    res = md.analyze_apo_glycan_trajectory(frs, out_dir=cl_dir, full_bare_map=smap, n_clusters=3, equil_discard_frac=0.0)
    assert res["n_frames_eval"] == 9
    assert res["man_a16_omega_rotamers"]["gg"] == pytest.approx(5 / 9, abs=0.01)
    assert res["man_a16_omega_rotamers"]["gt"] == pytest.approx(2 / 9, abs=0.01)
    assert res["man_a16_omega_rotamers"]["tg"] == pytest.approx(2 / 9, abs=0.01)
    assert res["arm_conformer_stats"]["L"]["solvent_exposed_and_clear_frac"] == 1.0
    assert res["arm_conformer_stats"]["M"]["folded_back_frac"] == pytest.approx(5 / 9, abs=0.01)
    assert res["arm_conformer_stats"]["N"]["full_bare_non_clashing_frac"] == 0.0
    assert res["n_clusters"] == 3
    assert res["clusters"][0]["population_weight"] == pytest.approx(5 / 9, abs=0.01)
    assert sum(c["population_weight"] for c in res["clusters"]) == pytest.approx(1.0, abs=0.01)
    for rank in (1, 2, 3):
        assert (cl_dir / f"apo_glycan_cluster_{rank:02d}.pdb").exists()
    assert res["apo_glycan_rmsf_A"] > 0.0

    # 4) End-to-end apo_glycan pipeline (mock) + W11-54 holo stabilization comparison
    cfg_ag = md.MDConfig(smoke_ps=10.0, backend="mock", n_clusters=3, seed=7)
    run_ag = tmp_path / "run_apo_gly"
    summ_ag = md.run_explicit_md_pipeline(apo_g_cif, run_ag, cfg_ag, stages=("apo_glycan",))
    assert summ_ag["verdict"]["mode"] == "apo_glycan_sampling"
    assert summ_ag["verdict"]["apo_glycan_completed"] is True
    assert (run_ag / "apo_glycan" / "apo_glycan_cluster_01.pdb").exists()

    # Pass apo_glycan_metrics.json into finalist holo run -> verify W11-54 stabilization metrics populated!
    cfg_holo = md.MDConfig(
        track="track4_polar",
        smoke_ps=10.0,
        backend="mock",
        apo_glycan_metrics_json=str(run_ag / "apo_glycan" / "apo_glycan_metrics.json"),
        seed=11,
    )
    summ_holo = md.run_explicit_md_pipeline(full_cif, tmp_path / "run_holo_stab", cfg_holo, stages=("holo",))
    hm = summ_holo["stage_metrics"]["holo"]
    assert "glycan_heavy_rmsd_vs_ref_A" in hm and "holo_glycan_rmsf_A" in hm
    for arm in ("L", "M", "N"):
        assert hm[f"terminal_gal_{arm}_rmsd_A"] is not None
    stab = summ_holo["w11_54_stabilization"]
    assert stab["apo_glycan_rmsf_A"] is not None and stab["holo_glycan_rmsf_A"] is not None


def test_w11_54_alpha16_rotamer_seeding_velocity_seed_and_checkpoint_resume(tmp_path: Path) -> None:
    """Verify gg/gt/tg Man(a1-6) rigid rotation (bond lengths preserved, omega +/-1 deg), distinct velocity_seed, and checkpoint resume."""
    # 1) Verify exact connected downstream 6-arm traversal past F:C6 -> ['H', 'K', 'N'] (NOT 3-arm G/I/J/L/M!)
    assert md.get_alpha16_downstream_chains() == ["H", "K", "N"]

    # Build binder-free A3G3F CIF with complete F:O5-C5-C6-O6 atoms
    full_cif = tmp_path / "with_b.cif"
    _write_synthetic_a3g3f_complex_cif(full_cif, include_ca2=False)
    lines = [ln for ln in full_cif.read_text(encoding="utf-8").splitlines() if " B " not in ln]
    lines.extend(
        [
            "HETATM 60 O O5 BMA F 1 19.000 10.000 0.000 1",
            "HETATM 61 C C5 BMA F 1 20.000 10.000 0.000 1",
            "HETATM 62 C C6 BMA F 1 20.500 11.000 0.000 1",
        ]
    )
    apo_cif = tmp_path / "apo_a3g3f.cif"
    apo_cif.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Test on synthetic CIF AND real Stage C0 A3G3F CIF if present locally!
    test_cifs = [apo_cif]
    real_c0 = REPO_ROOT / "glyco_binders/inputs/wave11_optionC_stageC0/optionC_comp_s4s5_549_726_a3g3f.cif"
    assert real_c0.exists(), f"Expected real Stage C0 A3G3F CIF at {real_c0}"
    test_cifs.append(real_c0)

    for src_cif in test_cifs:
        cx_orig = structure.load_structure(
            src_cif, target_chain="A", binder_chain="A", glycan_chain_ids=md.SINGLE_GLYCAN_CHAINS
        )
        d_c6_o6_0 = float(np.linalg.norm(cx_orig.glycan_chains["F"]._atom_coord(0, "C6") - cx_orig.glycan_chains["F"]._atom_coord(0, "O6")))
        d_o6_hc1_0 = float(np.linalg.norm(cx_orig.glycan_chains["F"]._atom_coord(0, "O6") - cx_orig.glycan_chains["H"]._atom_coord(0, "C1")))
        d_ho2_kc1_0 = float(np.linalg.norm(cx_orig.glycan_chains["H"]._atom_coord(0, "O2") - cx_orig.glycan_chains["K"]._atom_coord(0, "C1")))
        d_ko4_nc1_0 = float(np.linalg.norm(cx_orig.glycan_chains["K"]._atom_coord(0, "O4") - cx_orig.glycan_chains["N"]._atom_coord(0, "C1")))
        d_fo3_gc1_0 = float(np.linalg.norm(cx_orig.glycan_chains["F"]._atom_coord(0, "O3") - cx_orig.glycan_chains["G"]._atom_coord(0, "C1")))
        g_xyz_0 = cx_orig.glycan_chains["G"].xyz.copy()

        for rot_name, target_deg in (("gg", -60.0), ("gt", 60.0), ("tg", 180.0)):
            rot_chains, rmeta = md.seed_alpha16_rotamer_in_complex(dict(cx_orig.glycan_chains), rot_name)
            assert rmeta["applied"] is True and rmeta["rotated_chains"] == ["H", "K", "N"]
            err = abs(((rmeta["post_omega_deg"] - target_deg + 180.0) % 360.0) - 180.0)
            assert err <= 1.0, f"{src_cif.name} {rot_name}: post={rmeta['post_omega_deg']}"
            assert md.classify_man_a16_omega_rotamer(rmeta["post_omega_deg"]) == rot_name

            # Verify ALL covalent bond lengths preserved to < 1e-6 A AND 3-arm G untouched!
            assert float(np.linalg.norm(rot_chains["F"]._atom_coord(0, "C6") - rot_chains["F"]._atom_coord(0, "O6"))) == pytest.approx(d_c6_o6_0, abs=1e-6)
            assert float(np.linalg.norm(rot_chains["F"]._atom_coord(0, "O6") - rot_chains["H"]._atom_coord(0, "C1"))) == pytest.approx(d_o6_hc1_0, abs=1e-6)
            assert float(np.linalg.norm(rot_chains["H"]._atom_coord(0, "O2") - rot_chains["K"]._atom_coord(0, "C1"))) == pytest.approx(d_ho2_kc1_0, abs=1e-6)
            assert float(np.linalg.norm(rot_chains["K"]._atom_coord(0, "O4") - rot_chains["N"]._atom_coord(0, "C1"))) == pytest.approx(d_ko4_nc1_0, abs=1e-6)
            assert float(np.linalg.norm(rot_chains["F"]._atom_coord(0, "O3") - rot_chains["G"]._atom_coord(0, "C1"))) == pytest.approx(d_fo3_gc1_0, abs=1e-6)
            assert np.allclose(rot_chains["G"].xyz, g_xyz_0, atol=1e-9)

    # 2) Distinct --velocity-seed plumbing + live checkpoint & --resume-checkpoint
    run1 = tmp_path / "rep_gg_101"
    run2 = tmp_path / "rep_gt_202"
    cfg1 = md.MDConfig(
        smoke_ps=10.0, backend="mock", velocity_seed=101, seed_alpha16_rotamer="gg", checkpoint_every_ns=5.0, n_clusters=2
    )
    cfg2 = md.MDConfig(
        smoke_ps=10.0, backend="mock", velocity_seed=202, seed_alpha16_rotamer="gt", checkpoint_every_ns=5.0, n_clusters=2
    )
    assert cfg1.effective_checkpoint_ps == pytest.approx(5.0)  # min(5000 ps, 0.5 * 10 ps) = 5.0 ps in smoke mode
    s1 = md.run_explicit_md_pipeline(apo_cif, run1, cfg1, stages=("apo_glycan",))
    s2 = md.run_explicit_md_pipeline(apo_cif, run2, cfg2, stages=("apo_glycan",))
    assert s1["config"]["velocity_seed"] == 101 and s1["stage_runs"]["apo_glycan"]["velocity_seed"] == 101
    assert s2["config"]["velocity_seed"] == 202 and s2["stage_runs"]["apo_glycan"]["velocity_seed"] == 202
    assert s1["stage_runs"]["apo_glycan"]["alpha16_rotamer_seeding"]["requested"] == "gg"
    assert s2["stage_runs"]["apo_glycan"]["alpha16_rotamer_seeding"]["requested"] == "gt"
    assert (run1 / "apo_glycan" / "apo_glycan_traj.pdb").read_text() != (run2 / "apo_glycan" / "apo_glycan_traj.pdb").read_text()

    chk1 = Path(s1["stage_runs"]["apo_glycan"]["checkpoint_path"])
    live1 = Path(s1["stage_runs"]["apo_glycan"]["live_metrics_path"])
    assert chk1.exists() and live1.exists()
    live_data = json.loads(live1.read_text(encoding="utf-8"))
    assert live_data["velocity_seed"] == 101 and live_data["progress_frac"] == 1.0

    # Resume from checkpoint with --force (simulating restart from existing .chk without .done marker!)
    (run1 / "apo_glycan" / ".done_md_apo_glycan").unlink()
    cfg1_res = dataclasses.replace(cfg1, resume_checkpoint=True)
    s1_res = md.run_explicit_md_pipeline(apo_cif, run1, cfg1_res, stages=("apo_glycan",))
    assert s1_res["stage_runs"]["apo_glycan"]["resumed_from_checkpoint"] is True


def test_opc_virtual_site_physical_dof_and_safe_checkpoint_resume(tmp_path: Path) -> None:
    """Blocker 3: OPC virtual-site DOF gives exact 300 K (not 200 K), fresh-VM `.chk` resume without `.dcd`, and `traj_pdb` truncation."""
    # 1) 1000 OPC waters = 4000 particles (1000 massless M virtual sites) + 3000 rigid constraints + CMMotionRemover
    class CMMotionRemover:
        pass

    class _FakeOPCSystem:
        def __init__(self, n_waters: int = 1000) -> None:
            self._masses: list[float] = []
            self._constraints: list[tuple[int, int, float]] = []
            for w in range(n_waters):
                base = 4 * w
                self._masses.extend([15.9994, 1.008, 1.008, 0.0])  # O, H1, H2, massless M virtual site!
                self._constraints.extend([(base, base + 1, 0.087), (base, base + 2, 0.087), (base + 1, base + 2, 0.137)])
            self._forces = [CMMotionRemover()]

        def getNumParticles(self) -> int:
            return len(self._masses)

        def getParticleMass(self, i: int) -> float:
            return self._masses[i]

        def getNumConstraints(self) -> int:
            return len(self._constraints)

        def getConstraintParameters(self, i: int) -> tuple[int, int, float]:
            return self._constraints[i]

        def getNumForces(self) -> int:
            return len(self._forces)

        def getForce(self, i: int) -> Any:
            return self._forces[i]

    opc_sys = _FakeOPCSystem(1000)
    dof = md.compute_system_physical_dof(opc_sys)
    assert dof == 5997  # 3 * 3000 massive - 3000 constraints - 3 CMMotionRemover
    ke_300k = 0.5 * dof * 0.008314462618 * 300.0
    temp_k = (2.0 * ke_300k) / (dof * 0.008314462618)
    assert temp_k == pytest.approx(300.0, abs=0.01)

    # 2) Fresh Colab VM resuming from `.chk` WITHOUT `.dcd` / `.csv` / `.pdb` -> MUST NOT pass append=True!
    missing_pdb = tmp_path / "fresh_vm" / "apo_glycan_traj.pdb"
    missing_dcd = tmp_path / "fresh_vm" / "apo_glycan_traj.dcd"
    missing_csv = tmp_path / "fresh_vm" / "apo_glycan_state.csv"
    fresh_modes = md.resolve_checkpoint_resume_modes(
        True,
        traj_pdb=missing_pdb,
        dcd_path=missing_dcd,
        state_csv=missing_csv,
        start_step_offset=1000,
        report_steps=100,
    )
    assert fresh_modes["dcd_append"] is False
    assert fresh_modes["csv_append"] is False
    assert fresh_modes["pdb_append"] is False

    # 3) Crash-resume with existing `traj_pdb` containing post-checkpoint models (16 complete + 1 partial crash frame)
    traj_pdb = tmp_path / "crash_traj.pdb"
    dcd_file = tmp_path / "crash_traj.dcd"
    csv_file = tmp_path / "crash_state.csv"
    dcd_file.write_bytes(b"DCD")
    csv_file.write_text("#step\n100\n", encoding="utf-8")
    blocks = []
    for m in range(1, 17):
        blocks.append(f"MODEL     {m:4d}\nREMARK FRAME {m}\nATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\nENDMDL\n")
    blocks.append("MODEL       17\nREMARK PARTIAL CRASH FRAME\n")  # truncated mid-write!
    blocks.append("END\n")
    traj_pdb.write_text("".join(blocks), encoding="utf-8")

    crash_modes = md.resolve_checkpoint_resume_modes(
        True,
        traj_pdb=traj_pdb,
        dcd_path=dcd_file,
        state_csv=csv_file,
        start_step_offset=1000,
        report_steps=100,
    )
    assert crash_modes["dcd_append"] is True and crash_modes["csv_append"] is True and crash_modes["pdb_append"] is True
    assert crash_modes["expected_pdb_models"] == 11  # MODEL 1 (min frame 0) + 10 frames (steps 100..1000)

    kept = md.truncate_pdb_trajectory_models(traj_pdb, crash_modes["expected_pdb_models"])
    assert kept == 11
    txt = traj_pdb.read_text(encoding="utf-8")
    assert txt.count("MODEL ") == 11 and txt.count("ENDMDL") == 11
    assert "REMARK FRAME 11" in txt and "REMARK FRAME 12" not in txt and "PARTIAL CRASH" not in txt
    assert not txt.endswith("END\n")





