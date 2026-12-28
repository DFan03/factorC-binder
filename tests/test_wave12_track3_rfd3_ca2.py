"""CPU-only unit tests for W11-42, W11-44, and Wave 12 Track 3 Single-Ca2+ RFD3 Pivot (Pivot 3B + Pivot 3A +ctl)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "glyco_binders" / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "hallucination"))

import prep_wave11_track3_ca2_motif as p3  # noqa: E402
import run_wave11_optionC_colab as optc  # noqa: E402
import run_wave12_track3_rfd3_ca2 as t3  # noqa: E402
from af3_hall import structure  # noqa: E402


def test_w11_42_full_bare_veto_rejects_arm_m_and_passes_arm_l() -> None:
    """W11-42: evaluate_all_gal_branches enforces FullBareStericMap veto, rejecting Arm M (Sushi 3 clash) while Arm L (>= 9.0 A) passes."""
    comp_cif = p3.DEFAULT_STAGE_C0_DIR / "optionC_comp_s4s5_549_726_a3g3f.cif"
    if not (p3.DEFAULT_1AFB_CIF.exists() and comp_cif.exists() and p3.DEFAULT_LOCAL_FULL_BARE_CIF.exists()):
        pytest.skip("Local 1AFB / Stage C0 / full_bare CIFs not present")

    motif = p3.extract_1afb_qpd_motif(p3.DEFAULT_1AFB_CIF)
    winner, _grafts, reps = p3.evaluate_all_gal_branches(
        motif, comp_cif, full_bare_cif=p3.DEFAULT_LOCAL_FULL_BARE_CIF
    )
    # Arm M collides with intact Factor C Sushi 3 (~1.04 A, 14 atoms < 3.0 A) -> MUST be rejected!
    assert reps["M"]["full_bare_ok"] is False
    assert reps["M"]["full_bare_clash_30A"] > 0
    assert reps["M"]["full_bare_min_dist_A"] < 3.0
    assert reps["M"]["zero_clash_ok"] is False

    # Arm L has >= 9.0 A clearance from intact full_bare -> MUST pass and win!
    assert reps["L"]["full_bare_ok"] is True
    assert reps["L"]["full_bare_clash_30A"] == 0
    assert reps["L"]["full_bare_min_dist_A"] >= 9.0
    assert reps["L"]["zero_clash_ok"] is True
    assert winner == "L"


def _make_chain(chain_id: str, atoms: list[tuple[int, str, str, str, tuple[float, float, float]]]) -> structure.ChainAtoms:
    res_order: list[tuple[int, str]] = []
    res_map: dict[int, int] = {}
    anames: list[str] = []
    els: list[str] = []
    xyz: list[tuple[float, float, float]] = []
    ares: list[int] = []
    for rid, rname, an, el, pt in atoms:
        if rid not in res_map:
            res_map[rid] = len(res_order)
            res_order.append((rid, rname))
        anames.append(an)
        els.append(el)
        xyz.append(pt)
        ares.append(res_map[rid])
    return structure.ChainAtoms(
        chain_id=chain_id,
        resnames=[r for _, r in res_order],
        resids=[rid for rid, _ in res_order],
        atom_names=anames,
        elements=els,
        xyz=np.asarray(xyz, dtype=np.float64),
        atom_res=np.asarray(ares, dtype=np.int64),
    )


def test_w11_44_ca2_backbone_clash_ignores_placeholder_sc_and_catches_bb_cb_qdend() -> None:
    """W11-44: score_optionc_ca2_backbone ignores un-designed placeholder sidechains while catching true BB+CB and preserved QDEND clashes."""
    from scipy.spatial import cKDTree

    # Target Sushi4 (3 dummy residues at 549..551) + synthetic FullBareStericMap with an obstacle at (20, 0, 0)
    t_atoms = [
        (549, "ALA", "CA", "C", (50.0, 0.0, 0.0)),
        (550, "ALA", "CA", "C", (53.8, 0.0, 0.0)),
        (551, "ALA", "CA", "C", (57.6, 0.0, 0.0)),
    ]
    t_ch = _make_chain("A", t_atoms)
    smap = structure.FullBareStericMap(
        s4_ca=t_ch.xyz.copy(),
        domain_heavy_xyz=np.asarray([[20.0, 0.0, 0.0]], dtype=np.float64),
        s4_range=(549, 551),
        exclude_ranges=(),
        kdtree=cKDTree(np.asarray([[20.0, 0.0, 0.0]], dtype=np.float64)),
    )
    # GAL(L) at (0, 0, 2.5) + Ca2+ at origin
    gal_ch = _make_chain(
        "L",
        [
            (1, "GAL", "O3", "O", (0.0, 0.0, 2.5)),
            (1, "GAL", "O4", "O", (0.6, 0.0, 2.4)),
            (1, "GAL", "C3", "C", (0.0, 1.4, 3.2)),
        ],
    )
    ca_xyz = np.asarray([[0.0, 0.0, 0.0]], dtype=np.float64)

    # 4 coordinating QDEND residues cleanly at 2.4 A from Ca2+ + 1 non-motif placeholder ARG whose sidechain NH1 clashes with BOTH GAL and FullBare!
    base_binder_atoms = [
        (1, "GLN", "CA", "C", (4.0, 0.0, -3.0)),
        (1, "GLN", "OE1", "O", (2.4, 0.0, 0.0)),
        (2, "ASP", "CA", "C", (-4.0, 0.0, -3.0)),
        (2, "ASP", "OD1", "O", (-2.4, 0.0, 0.0)),
        (3, "GLU", "CA", "C", (0.0, 4.0, -3.0)),
        (3, "GLU", "OE1", "O", (0.0, 2.4, 0.0)),
        (4, "ASN", "CA", "C", (0.0, -4.0, -3.0)),
        (4, "ASN", "OD1", "O", (0.0, -2.4, 0.0)),
        # Placeholder non-motif residue 5: CA/CB far away (10, 0, -5), but random sidechain NH1/NH2 sit at 1.0 A from GAL & 1.0 A from FullBare!
        (5, "ARG", "CA", "C", (10.0, 0.0, -5.0)),
        (5, "ARG", "CB", "C", (11.0, 0.0, -5.0)),
        (5, "ARG", "NH1", "N", (0.0, 0.0, 1.5)),   # 1.0 A from GAL O3 -> placeholder sidechain clash!
        (5, "ARG", "NH2", "N", (20.0, 1.0, 0.0)),  # 1.0 A from FullBare obstacle -> placeholder sidechain clash!
    ]
    b_placeholder = _make_chain("B", base_binder_atoms)
    sc_ok = optc.score_optionc_ca2_backbone(
        b_placeholder, t_ch, {"L": gal_ch}, ca_xyz, smap, winner_gal="L", backbone_only_clash=True
    )
    assert sc_ok["sugar_clash_25A"] == 0
    assert sc_ok["full_bare_clash_atoms"] == 0
    # Diagnostics still report the placeholder all-atom clashes for transparency
    assert sc_ok["sugar_clash_25A_all_atom"] >= 1
    assert sc_ok["full_bare_clash_atoms_all_atom"] >= 1

    # Now place a true CB atom at 1.0 A from GAL O3 -> MUST be caught!
    b_cb_clash = _make_chain("B", base_binder_atoms + [(6, "ALA", "CB", "C", (0.0, 0.0, 1.5))])
    sc_cb = optc.score_optionc_ca2_backbone(
        b_cb_clash, t_ch, {"L": gal_ch}, ca_xyz, smap, winner_gal="L", backbone_only_clash=True
    )
    assert sc_cb["sugar_clash_25A"] >= 1 and sc_cb["pass_mode"] == "reject"

    # Now place a preserved QDEND sidechain atom (res 1 GLN NE2) at 1.0 A from FullBare obstacle -> MUST be caught!
    b_qdend_clash = _make_chain("B", base_binder_atoms + [(1, "GLN", "NE2", "N", (20.0, 1.0, 0.0))])
    sc_qd = optc.score_optionc_ca2_backbone(
        b_qdend_clash, t_ch, {"L": gal_ch}, ca_xyz, smap, winner_gal="L", backbone_only_clash=True
    )
    assert sc_qd["full_bare_clash_atoms"] >= 1 and sc_qd["pass_mode"] == "reject"


def test_track3_rfd3_ca2_dry_check_hygiene_and_hard_gates(tmp_path: Path) -> None:
    """Verify Pivot 3B RFD3/MPNN/Rosetta dry-check, Pivot 3A +ctl, cis-Pro hygiene, and hard-gate scorer."""
    # 1) Sequence hygiene (0 Cys, 0 sequon, single pinned cis-Pro ONLY)
    assert t3.validate_ca2_cispro_sequence("AQPDEAN", cis_pro_pos_1based=3) == (True, "ok")
    assert not t3.validate_ca2_cispro_sequence("ACQPDEAN", cis_pro_pos_1based=4)[0]  # Cys forbidden
    assert not t3.validate_ca2_cispro_sequence("AQPNDSTAN", cis_pro_pos_1based=3)[0]  # N-X-S/T forbidden
    assert not t3.validate_ca2_cispro_sequence("AQPDEPAN", cis_pro_pos_1based=3)[0]  # Extra Pro forbidden
    assert not t3.validate_ca2_cispro_sequence("AQADEAN", cis_pro_pos_1based=3)[0]  # Missing cis-Pro rejected

    # 2) Hard-gate scorer on synthetic CIF (cis-Pro |omega|=0 deg + 5 prot O in [2.1,2.9] A + GAL O3/O4 + 0 <2.1 A)
    def _write_ca2_cif(path: Path, *, cis: bool, add_clash: bool = False) -> None:
        # Q185 CA=(10,0,0), C=(10,1.5,0); P186 N=(11.5,1.5,0)
        # cis: P186 CA=(11.5,0,0) -> omega = 0 deg; trans: P186 CA=(11.5,3.0,0) -> omega = 180 deg
        pro_ca_y = 0.0 if cis else 3.0
        lines = [
            "data_t3_gate",
            "loop_",
            "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol", "_atom_site.label_atom_id",
            "_atom_site.label_comp_id", "_atom_site.auth_asym_id", "_atom_site.auth_seq_id",
            "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z", "_atom_site.pdbx_PDB_model_num",
            "ATOM 1 C CA ALA A 549 30.000 0.000 0.000 1",
            "ATOM 2 C CA GLN B 185 10.000 0.000 0.000 1",
            "ATOM 3 C C  GLN B 185 10.000 1.500 0.000 1",
            "ATOM 4 O OE1 GLN B 185 2.400 0.000 0.000 1",
            "ATOM 5 N N  PRO B 186 11.500 1.500 0.000 1",
            f"ATOM 6 C CA PRO B 186 11.500 {pro_ca_y:.3f} 0.000 1",
            "ATOM 7 O OD1 ASP B 187 -2.400 0.000 0.000 1",
            "ATOM 8 O OD2 ASP B 187 -1.700 -1.700 0.000 1",
            "ATOM 9 O OE1 GLU B 198 0.000 2.400 0.000 1",
            "ATOM 10 O OD1 ASN B 210 0.000 -2.400 0.000 1",
            "HETATM 11 CA CA CA O 1 0.000 0.000 0.000 1",
            "HETATM 12 O O3 GAL L 1 0.000 0.000 2.500 1",
            "HETATM 13 O O4 GAL L 1 0.700 0.000 2.400 1",
        ]
        if add_clash:
            lines.append("ATOM 14 O OD2 ASN B 210 1.800 0.000 0.000 1")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cif_pass = tmp_path / "ca2_pass.cif"
    _write_ca2_cif(cif_pass, cis=True)
    # Without BSA gate (tiny 1-residue dummy target -> bsa=0): geometric cis-Pro + Ca2+ + hygiene passes; WITH BSA gate, bsa < 450 fails!
    r_pass = t3.score_track3_rfd3_ca2_design(
        cif_pass, cis_pro_resid=186, full_bare_map=None, winner_gal="L", enforce_bsa_gate=False
    )
    assert r_pass["cis_pro_omega_ok"] is True and abs(r_pass["cis_pro_omega_deg"]) < 1.0
    assert r_pass["n_binder_ca_oxygens"] == 5 and r_pass["gal_cisdiol_ok"] is True and r_pass["ca2_clash_lt21A"] == 0
    assert r_pass["hard_pass"] is True

    # Blocker 5: Default enforce_bsa_gate=True MUST fail low-BSA floating binder (< 450 A^2)!
    r_low_bsa = t3.score_track3_rfd3_ca2_design(
        cif_pass, cis_pro_resid=186, full_bare_map=None, winner_gal="L", enforce_bsa_gate=True
    )
    assert r_low_bsa["bsa_450_850_ok"] is False and r_low_bsa["hard_pass"] is False

    # Blocker 5: Auto-detect pred_s4_range (1, 84) for 1-based RFD3 Chain A vs (549, 632) for mature Chain A
    t_rfd3 = _make_chain("A", [(i, "ALA", "CA", "C", (float(i), 0.0, 0.0)) for i in range(1, 179)])
    t_mat = _make_chain("A", [(i, "ALA", "CA", "C", (float(i), 0.0, 0.0)) for i in range(549, 727)])
    assert t3.detect_pred_s4_range(t_rfd3) == (1, 84)
    assert t3.detect_pred_s4_range(t_mat) == (549, 632)

    cif_trans = tmp_path / "ca2_trans.cif"
    _write_ca2_cif(cif_trans, cis=False)
    r_trans = t3.score_track3_rfd3_ca2_design(
        cif_trans, cis_pro_resid=186, full_bare_map=None, winner_gal="L", enforce_bsa_gate=False
    )
    assert r_trans["cis_pro_omega_ok"] is False and r_trans["hard_pass"] is False

    cif_cl = tmp_path / "ca2_clash.cif"
    _write_ca2_cif(cif_cl, cis=True, add_clash=True)
    r_cl = t3.score_track3_rfd3_ca2_design(
        cif_cl, cis_pro_resid=186, full_bare_map=None, winner_gal="L", enforce_bsa_gate=False
    )
    assert r_cl["ca2_clash_lt21A"] == 1 and r_cl["hard_pass"] is False

    # Blocker 1 + Blocker 2 + Blocker 3: Renumbered Chain B (resids 35..61) -> cis-Pro detected & pinned in --fixed_residues,
    # verified LigandMPNN checkpoint path, AND dynamic Rosetta AtomPair CST uses 35B/37B/48B/60B (NEVER hardcoded 185B)!
    assert str(t3.DEFAULT_LIG_MPNN_CKPT) == "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_v_32_010_25.pt"
    renum_lines = [
        "data_renum_rfd3",
        "loop_",
        "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol", "_atom_site.label_atom_id",
        "_atom_site.label_comp_id", "_atom_site.auth_asym_id", "_atom_site.auth_seq_id",
        "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z", "_atom_site.pdbx_PDB_model_num",
        "ATOM 1 C CA ALA A 1 30.000 0.000 0.000 1",
        "ATOM 2 C CA ALA B 34 9.000 -2.000 0.000 1",
        "ATOM 3 C CA GLN B 35 10.000 0.000 0.000 1",
        "ATOM 4 C C  GLN B 35 10.000 1.500 0.000 1",
        "ATOM 5 O OE1 GLN B 35 2.400 0.000 0.000 1",
        "ATOM 6 N N  PRO B 36 11.500 1.500 0.000 1",
        "ATOM 7 C CA PRO B 36 11.500 0.000 0.000 1",
        "ATOM 8 O OD1 ASP B 37 -2.400 0.000 0.000 1",
        "ATOM 9 O OE1 GLU B 48 0.000 2.400 0.000 1",
        "ATOM 10 O OD1 ASN B 60 0.000 -2.400 0.000 1",
        "ATOM 11 O OD1 ASP B 61 0.000 0.000 -2.400 1",
        "HETATM 12 C C1 NAG C 1 40.000 0.000 0.000 1",
        "HETATM 13 O O4 NAG C 1 41.000 0.000 0.000 1",
        "HETATM 14 C C1 NAG D 1 42.400 0.000 0.000 1",
        "HETATM 15 O O3 GAL L 1 0.000 0.000 2.500 1",
        "HETATM 16 O O4 GAL L 1 0.700 0.000 2.400 1",
        "HETATM 17 CA CA CA O 1 0.000 0.000 0.000 1",
    ]
    renum_cif = tmp_path / "rfd3_renum.cif"
    renum_cif.write_text("\n".join(renum_lines) + "\n", encoding="utf-8")
    fixed_p, cis_p = t3.detect_cis_pro_and_ca2_fixed_positions(renum_cif, binder_chain="B")
    # Chain B sorted resids = [34, 35, 36, 37, 48, 60, 61] -> remapped 1-based cis-Pro (36) is position 3!
    assert cis_p == 3 and cis_p in fixed_p
    assert fixed_p == [2, 3, 4, 5, 6, 7]
    mpnn_cmd = t3.build_pivot3b_ligandmpnn_cmd(
        mpnn_py=t3.DEFAULT_MPNN_PY, mpnn_dir=t3.DEFAULT_MPNN_DIR,
        pdb_path=tmp_path / "in.pdb", out_folder=tmp_path / "out",
        fixed_positions_1based=fixed_p, cis_pro_pos_1based=cis_p,
    )
    fixed_arg = mpnn_cmd[mpnn_cmd.index("--fixed_residues") + 1].split()
    assert f"B{cis_p}" in fixed_arg and "--omit_AA" in mpnn_cmd

    ros_pdb = tmp_path / "renum_ros.pdb"
    ros_cst = tmp_path / "renum_ros.cst"
    ros_meta = t3.write_rosetta_ca2_input_pdb_and_cst(renum_cif, ros_pdb, ros_cst, winner_gal="L")
    cst_txt = ros_cst.read_text(encoding="utf-8")
    pdb_txt = ros_pdb.read_text(encoding="utf-8")
    assert "185B" not in cst_txt and "187B" not in cst_txt
    assert "AtomPair OE1 35B CA 1O HARMONIC 2.40 0.15" in cst_txt
    assert "AtomPair OD1 37B CA 1O HARMONIC 2.40 0.15" in cst_txt
    assert "AtomPair O3 1L CA 1O HARMONIC 2.40 0.15" in cst_txt
    assert ros_meta["n_binder_oxygen_csts"] == 5
    assert any(ln.startswith("LINK") and "NAG C" in ln and "NAG D" in ln for ln in pdb_txt.splitlines())
    assert any(ln.startswith("HETATM") and len(ln) >= 78 and ln[76:78].strip() == "CA" for ln in pdb_txt.splitlines())

    # 3) Full local dry-check (verifying Blocker 4 479-token <= 512 Colab L4 Pivot 3A pair + all 5 blockers!)
    if not (p3.DEFAULT_1AFB_CIF.exists() and t3.DEFAULT_LOCAL_FULL_BARE_CIF.exists()):
        pytest.skip("Local reference CIFs not present")
    args = argparse.Namespace(
        cif_1afb=p3.DEFAULT_1AFB_CIF,
        stage_c0_dir=t3.DEFAULT_STAGE_C0_DIR,
        full_bare_cif=t3.DEFAULT_LOCAL_FULL_BARE_CIF,
        rfd3_bin=t3.DEFAULT_RFD3_BIN,
        rfd3_ckpt=t3.DEFAULT_RFD3_CKPT,
        mpnn_py=t3.DEFAULT_MPNN_PY,
        mpnn_dir=t3.DEFAULT_MPNN_DIR,
        lig_mpnn_ckpt=t3.DEFAULT_LIG_MPNN_CKPT,
        rosetta_relax_bin=t3.DEFAULT_ROSETTA_RELAX_BIN,
        rosetta_db=t3.DEFAULT_ROSETTA_DB,
        n_batches=4,
        batch_size=8,
        seed=20263301,
    )
    rep = t3.run_dry_check(args)
    assert rep["status"] == "WAVE12_TRACK3_RFD3_CA2_DRY_CHECK_PASS"
    assert rep["winner_gal_after_w11_42"] == "L"
    assert rep["arm_m_rejected_by_w11_42"] is True
    assert rep["arm_l_full_bare_min_dist_A"] >= 9.0
    assert abs(rep["cis_pro186_omega_deg"]) < 30.0
    assert rep["cis_pro_fixed_in_mpnn"] is True
    assert rep["rosetta_links_count"] == 11
    assert rep["rosetta_dynamic_binder_oxygen_csts"] >= 5
    assert rep["pivot3a_colab_l4_tokens_pos_ca"] == 479 <= 512
    assert rep["rfd3_has_select_fixed_atoms"] is True
    assert rep["mpnn_hetatm_ca_and_gal_ok"] is True
    assert rep["mpnn_pack_side_chains"] is True
    assert rep["rfd3_cif_gz_gunzip_supported"] is True
    assert rep["pivot3a_native_1afb_len"] == 154


def test_fix_a_cif_gz_fix_b_mpnn_id_packing_and_run_gpu_lock(tmp_path: Path) -> None:
    """Fix A (.cif.gz gunzip), Fix B (LigandMPNN SC packing + exact id=K -> *_packed_{K}_1.pdb + fail-loud), and --run fcntl.flock guard."""
    import fcntl
    import gzip

    # 1) Fix A: .cif.gz gunzip + trajectory exclusion + deduplication on re-call
    rfd3_out = tmp_path / "rfd3_out" / "batch0"
    rfd3_out.mkdir(parents=True)
    mini_cif = (
        "data_gz_test\nloop_\n"
        "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n"
        "_atom_site.label_comp_id\n_atom_site.auth_asym_id\n_atom_site.auth_seq_id\n"
        "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.pdbx_PDB_model_num\n"
        "ATOM 1 C CA ALA A 1 0.000 0.000 0.000 1\n"
        "ATOM 2 C CA ALA B 1 5.000 0.000 0.000 1\n"
    )
    gz_path = rfd3_out / "w12_rfd3_ca2_armL_0.cif.gz"
    traj_gz = rfd3_out / "w12_rfd3_ca2_armL_0_trajectory.cif.gz"
    with gzip.open(gz_path, "wb") as fh:
        fh.write(mini_cif.encode("utf-8"))
    with gzip.open(traj_gz, "wb") as fh:
        fh.write(mini_cif.encode("utf-8"))

    bbs = t3.collect_and_gunzip_rfd3_backbones(tmp_path / "rfd3_out")
    assert len(bbs) == 1
    assert bbs[0] == rfd3_out / "w12_rfd3_ca2_armL_0.cif"
    assert bbs[0].exists() and not (rfd3_out / "w12_rfd3_ca2_armL_0_trajectory.cif").exists()
    cx_gz = structure.load_structure(bbs[0], target_chain="A", binder_chain="B")
    assert cx_gz.target.n_res == 1 and cx_gz.binder.n_res == 1
    # Re-calling deduplicates existing plain .cif + .cif.gz
    assert t3.collect_and_gunzip_rfd3_backbones(tmp_path / "rfd3_out") == bbs

    # 2) Fix B: LigandMPNN sidechain packing CLI flags + exact id=K mapping after filtering & sorting!
    mpnn_cmd = t3.build_pivot3b_ligandmpnn_cmd(
        mpnn_py=t3.DEFAULT_MPNN_PY, mpnn_dir=t3.DEFAULT_MPNN_DIR,
        pdb_path=tmp_path / "bb_in.pdb", out_folder=tmp_path / "mpnn_out",
        fixed_positions_1based=[1, 2, 3], cis_pro_pos_1based=2,
    )
    assert mpnn_cmd[mpnn_cmd.index("--pack_side_chains") + 1] == "1"
    assert mpnn_cmd[mpnn_cmd.index("--number_of_packs_per_design") + 1] == "1"
    assert mpnn_cmd[mpnn_cmd.index("--checkpoint_path_sc") + 1] == "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_sc_v_32_002_16.pt"

    mpnn_out = tmp_path / "mpnn_out"
    (mpnn_out / "seqs").mkdir(parents=True)
    (mpnn_out / "packed").mkdir(parents=True)
    fa_p = mpnn_out / "seqs" / "bb_in.fa"
    fa_p.write_text(
        "\n".join(
            [
                ">bb_in, T=0.15, seed=1",
                "AQPDEAN",
                ">bb_in, id=1, T=0.15, overall_confidence=0.9800",  # Forbidden Cys -> filtered out!
                "ACQPDEA",
                ">bb_in, id=2, T=0.15, overall_confidence=0.7100",  # Valid, lower conf
                "AQPDEVK",
                ">bb_in, id=3, T=0.15, overall_confidence=0.9300",  # Valid, highest conf -> sorted FIRST!
                "AQPDELR",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    p1 = mpnn_out / "packed" / "bb_in_packed_1_1.pdb"
    p2 = mpnn_out / "packed" / "bb_in_packed_2_1.pdb"
    p3_pdb = mpnn_out / "packed" / "bb_in_packed_3_1.pdb"
    for p in (p1, p2, p3_pdb):
        p.write_text("END\n", encoding="utf-8")

    parsed = t3._parse_mpnn_cispro_seqs(fa_p, binder_len=7, cis_pro_pos_1based=3)
    assert [(r["mpnn_id"], r["sequence"]) for r in parsed] == [(3, "AQPDELR"), (2, "AQPDEVK")]
    # Top surviving seq has id=3 -> MUST resolve bb_in_packed_3_1.pdb (NEVER packed_1_1.pdb!)
    assert t3.resolve_packed_pdb_for_mpnn_id(mpnn_out, parsed[0]["mpnn_id"]) == p3_pdb
    assert t3.resolve_packed_pdb_for_mpnn_id(mpnn_out, parsed[1]["mpnn_id"]) == p2
    # Missing packed PDB for id=99 MUST raise FileNotFoundError loudly (never fall back to bb_path!)
    with pytest.raises(FileNotFoundError, match="_packed_99_1.pdb"):
        t3.resolve_packed_pdb_for_mpnn_id(mpnn_out, 99)

    # 3) Lock Guard: non-blocking exclusive fcntl.flock ONLY inside --run (run_track3_rfd3_ca2_pipeline)
    lock_file = tmp_path / "wave12_gpu.lock"
    with lock_file.open("a+", encoding="utf-8") as holder:
        fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        args_run = argparse.Namespace(
            run_dir=tmp_path / "run_blocked",
            gpu_lock_path=lock_file,
        )
        with pytest.raises(RuntimeError, match="already holds exclusive lock"):
            t3.run_track3_rfd3_ca2_pipeline(args_run)
        fcntl.flock(holder.fileno(), fcntl.LOCK_UN)

    # 4) Folder isolation for Colab --val-json-dir: out_dir/colab_l4/*.json has STRICTLY 3 <=512 AF3 JSONs!
    if not (p3.DEFAULT_1AFB_CIF.exists() and t3.DEFAULT_LOCAL_FULL_BARE_CIF.exists()):
        pytest.skip("Local reference CIFs not present")
    import json

    prep_dir = tmp_path / "prep_isolated"
    prep = t3.prepare_arm_l_inputs_and_pivot3a_ctl(
        out_dir=prep_dir,
        cif_1afb=p3.DEFAULT_1AFB_CIF,
        stage_c0_dir=t3.DEFAULT_STAGE_C0_DIR,
        full_bare_cif=t3.DEFAULT_LOCAL_FULL_BARE_CIF,
    )
    l4_dir = prep_dir / "colab_l4"
    w1536_dir = prep_dir / "work_1536"
    l4_files = sorted(l4_dir.glob("*.json"))
    w1536_files = sorted(w1536_dir.glob("*.json"))
    assert len(l4_files) == 3
    assert len(w1536_files) == 2
    assert (prep_dir / "rfd3_ca2_armL_spec.json").exists()
    assert not (l4_dir / "rfd3_ca2_armL_spec.json").exists()
    for p in l4_files:
        pl = json.loads(p.read_text(encoding="utf-8"))
        assert pl["dialect"] == "alphafold3"
        seq_a = pl["sequences"][0]["protein"]["sequence"]
        seq_b = pl["sequences"][1]["protein"]["sequence"]
        n_lig = sum(1 for e in pl["sequences"] if "ligand" in e)
        n_sugars = sum(1 for e in pl["sequences"] if "ligand" in e and e["ligand"].get("ccdCodes") != ["CA"])
        tok_est = len(seq_a) + len(seq_b) + (146 if n_sugars == 12 else 0) + (n_lig - n_sugars)
        assert len(seq_a) == 178 and tok_est <= 512
    # Verify --run puts colab_l4_jobs.json in run_dir (OUTSIDE colab_l4_af3_bundle/)
    src_txt = (REPO_ROOT / "glyco_binders" / "scripts" / "run_wave12_track3_rfd3_ca2.py").read_text(encoding="utf-8")
    assert '(args.run_dir / "colab_l4_jobs.json")' in src_txt
    assert '(bundle_dir / "colab_l4_jobs.json")' not in src_txt


def test_w11_49_multichain_fasta_resume_skip_and_pre_rosetta_full_bare(tmp_path: Path) -> None:
    """W11-49: multi-chain TARGET_178:BINDER_92 FASTA split, LigandMPNN resume skip, and pre-Rosetta FullBare BB+CB filter."""
    from scipy.spatial import cKDTree

    target_178 = "A" * 178
    # 92-aa binders with cis-Pro at 1-based pos 36 (0-based idx 35), 0 Cys, 0 sequon, 0 extra Pro
    def _make_b92(prefix: str, *, mutate: tuple[int, str] | None = None) -> str:
        arr = list((prefix + ("ADEFGHIKLMQRVWY" * 8))[:92])
        arr[35] = "P"
        if mutate is not None:
            arr[mutate[0]] = mutate[1]
        return "".join(arr)

    b_ok1 = _make_b92("AQG")
    b_ok2 = _make_b92("EQG")
    b_cys = _make_b92("ACG")  # Cys -> rejected
    b_seq = _make_b92("ANST")  # N-X-T sequon -> rejected

    mpnn_out = tmp_path / "mpnn" / "w12_rfd3_ca2L_001"
    fa_p = mpnn_out / "seqs" / "w12_rfd3_ca2L_001_in.fa"
    # Before FASTA exists -> MUST NOT skip LigandMPNN
    assert t3.should_skip_ligandmpnn(mpnn_out, "w12_rfd3_ca2L_001", force=False) is False

    fa_p.parent.mkdir(parents=True, exist_ok=True)
    fa_p.write_text(
        "\n".join(
            [
                ">w12_rfd3_ca2L_001_in, T=0.15, seed=1",
                f"{target_178}:{b_ok1}",
                ">w12_rfd3_ca2L_001_in, id=1, T=0.15, overall_confidence=0.9500",
                f"{target_178}:{b_cys}",
                ">w12_rfd3_ca2L_001_in, id=2, T=0.15, overall_confidence=0.7200",
                f"{target_178}:{b_ok1}",
                ">w12_rfd3_ca2L_001_in, id=3, T=0.15, overall_confidence=0.9100",
                f"{target_178}/{b_ok2}",
                ">w12_rfd3_ca2L_001_in, id=4, T=0.15, overall_confidence=0.9900",
                f"{target_178}:{b_seq}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # After FASTA exists -> MUST skip LigandMPNN unless force=True!
    assert t3.should_skip_ligandmpnn(mpnn_out, "w12_rfd3_ca2L_001", force=False) is True
    assert t3.should_skip_ligandmpnn(mpnn_out, "w12_rfd3_ca2L_001", force=True) is False

    parsed = t3._parse_mpnn_cispro_seqs(fa_p, binder_len=92, cis_pro_pos_1based=36)
    assert [(r["mpnn_id"], r["sequence"]) for r in parsed] == [(3, b_ok2), (2, b_ok1)]
    assert all(len(r["sequence"]) == 92 for r in parsed)

    # Pre-Rosetta FullBare BB+CB filter: catches BB/CB clash, ignores placeholder sidechain clash
    s4_pts = np.asarray([[50.0 + 3.8 * i, 0.0, 0.0] for i in range(84)], dtype=np.float64)
    smap = structure.FullBareStericMap(
        s4_ca=s4_pts,
        domain_heavy_xyz=np.asarray([[20.0, 0.0, 0.0]], dtype=np.float64),
        s4_range=(549, 632),
        exclude_ranges=(),
        kdtree=cKDTree(np.asarray([[20.0, 0.0, 0.0]], dtype=np.float64)),
    )

    def _write_fb_cif(path: Path, *, bb_clash: bool) -> None:
        lines = [
            "data_fb",
            "loop_",
            "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol", "_atom_site.label_atom_id",
            "_atom_site.label_comp_id", "_atom_site.auth_asym_id", "_atom_site.auth_seq_id",
            "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z", "_atom_site.pdbx_PDB_model_num",
        ]
        aid = 1
        for i in range(84):
            lines.append(f"ATOM {aid} C CA ALA A {i + 1} {50.0 + 3.8 * i:.3f} 0.000 0.000 1")
            aid += 1
        ca_x = 20.5 if bb_clash else 0.0
        lines.append(f"ATOM {aid} C CA ARG B 1 {ca_x:.3f} 0.000 0.000 1")
        lines.append(f"ATOM {aid + 1} N NH1 ARG B 1 20.500 0.000 0.000 1")  # placeholder sidechain at obstacle
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    c_ok = tmp_path / "bb_ok.cif"
    c_bad = tmp_path / "bb_clash.cif"
    _write_fb_cif(c_ok, bb_clash=False)
    _write_fb_cif(c_bad, bb_clash=True)
    assert t3.compute_pre_rosetta_full_bare_bb_clashes(c_ok, smap) == 0
    assert t3.compute_pre_rosetta_full_bare_bb_clashes(c_bad, smap) >= 1


def test_gpu_lock_early_release_pure_cpu_resume_and_parallel_rosetta(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify --rosetta-workers=32, deterministic parallel Rosetta, GPU lock released BEFORE Rosetta, and pure-CPU resume without lock."""
    import fcntl
    import threading
    import time

    assert t3.DEFAULT_ROSETTA_WORKERS == 32

    # Build a valid synthetic Ca2+ + cis-Pro CIF usable by both parallel Rosetta test and lock-release test
    def _write_synth_ca2_cif(path: Path) -> None:
        lines = [
            "data_par_ros",
            "loop_",
            "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol", "_atom_site.label_atom_id",
            "_atom_site.label_comp_id", "_atom_site.auth_asym_id", "_atom_site.auth_seq_id",
            "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z", "_atom_site.pdbx_PDB_model_num",
            "ATOM 1 C CA ALA A 1 30.000 0.000 0.000 1",
            "ATOM 2 C CA GLN B 1 10.000 0.000 0.000 1",
            "ATOM 3 C C  GLN B 1 10.000 1.500 0.000 1",
            "ATOM 4 O OE1 GLN B 1 2.400 0.000 0.000 1",
            "ATOM 5 N N  PRO B 2 11.500 1.500 0.000 1",
            "ATOM 6 C CA PRO B 2 11.500 0.000 0.000 1",
            "ATOM 7 O OD1 ASP B 3 -2.400 0.000 0.000 1",
            "ATOM 8 O OD2 ASP B 3 -1.700 -1.700 0.000 1",
            "ATOM 9 O OE1 GLU B 4 0.000 2.400 0.000 1",
            "ATOM 10 O OD1 ASN B 5 0.000 -2.400 0.000 1",
            "HETATM 11 CA CA CA O 1 0.000 0.000 0.000 1",
            "HETATM 12 O O3 GAL L 1 0.000 0.000 2.500 1",
            "HETATM 13 O O4 GAL L 1 0.700 0.000 2.400 1",
        ]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    src_cif = tmp_path / "src.cif"
    _write_synth_ca2_cif(src_cif)

    # 1) Multi-worker parallel Rosetta execution + deterministic order + resume skip!
    relax_dir = tmp_path / "rosetta_relax"
    relax_dir.mkdir()
    active_lock = threading.Lock()
    active_now = 0
    peak_active = 0
    called_dids: list[str] = []

    def _fake_rosetta_cmd(cmd: list[str], *, env: dict[str, str] | None = None, log_path: Path | None = None) -> None:
        nonlocal active_now, peak_active
        assert env is not None and env.get("OMP_NUM_THREADS") == "1"
        out_dir = Path(cmd[cmd.index("-out:path:all") + 1])
        did = out_dir.name
        with active_lock:
            called_dids.append(did)
            active_now += 1
            peak_active = max(peak_active, active_now)
        # Deliberately invert sleep durations (d0 slowest, d3 fastest) to prove deterministic output ordering!
        sleep_map = {"d0": 0.12, "d1": 0.09, "d2": 0.06, "d3": 0.03}
        time.sleep(sleep_map.get(did, 0.05))
        in_pdb = Path(cmd[cmd.index("-in:file:s") + 1])
        (out_dir / f"{did}_0001.pdb").write_text(in_pdb.read_text(encoding="utf-8"), encoding="utf-8")
        with active_lock:
            active_now -= 1

    jobs = [
        {
            "did": f"d{i}",
            "bb_id": f"bb{i}",
            "seq_source": "ligandmpnn",
            "mpnn_id": i + 1,
            "mpnn_conf": 0.9 - 0.01 * i,
            "sequence": "QPDEN",
            "src_for_relax": src_cif,
            "pre_full_bare_bb_clashes": 0,
            "fixed_positions_1based": [1, 2, 3, 4, 5],
            "cis_pro_pos_1based": 2,
        }
        for i in range(4)
    ]
    res1 = t3.run_parallel_rosetta_relax_and_score(
        jobs,
        relax_dir=relax_dir,
        rosetta_relax_bin=Path("/bin/true"),
        rosetta_db=Path("/tmp"),
        full_bare_map=None,
        rosetta_workers=4,
        run_cmd_fn=_fake_rosetta_cmd,
    )
    assert [r["design_id"] for r in res1] == ["d0", "d1", "d2", "d3"]
    assert peak_active >= 2  # Proves true parallel execution across workers!
    # Re-running with force=False MUST skip all 4 Rosetta subprocesses via *_0001.pdb resume!
    called_dids.clear()
    res2 = t3.run_parallel_rosetta_relax_and_score(
        jobs,
        relax_dir=relax_dir,
        rosetta_relax_bin=Path("/bin/true"),
        rosetta_db=Path("/tmp"),
        full_bare_map=None,
        rosetta_workers=4,
        force=False,
        run_cmd_fn=_fake_rosetta_cmd,
    )
    assert [r["design_id"] for r in res2] == ["d0", "d1", "d2", "d3"]
    assert called_dids == []

    # 2) Pure-CPU RFD3 resume (.done_rfd3 + existing MPNN FASTA) MUST succeed while another process holds wave12_gpu.lock!
    # AND fresh RFD3 run MUST hold wave12_gpu.lock during RFD3/MPNN and RELEASE it BEFORE Rosetta starts!
    def _probe_lock_is_free(lp: Path) -> bool:
        with lp.open("a+", encoding="utf-8") as fh:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                return True
            except BlockingIOError:
                return False

    monkeypatch.setattr(t3.structure, "load_full_bare_steric_map", lambda *a, **kw: None)
    monkeypatch.setattr(t3, "prepare_arm_l_inputs_and_pivot3a_ctl", lambda **kw: {"rfd3_spec_json": str(tmp_path / "spec.json"), "pivot3a_af3_jsons_colab_l4": {}})
    mock_full994 = "A" * 598 + "N" + "A" * (994 - 599)
    monkeypatch.setattr(t3.fv, "_load_full994_seq_and_msa", lambda *a, **kw: (mock_full994, ("", "", []), None))

    # Case A: Pure-CPU resume while external holder keeps wave12_gpu.lock locked!
    run_cpu = tmp_path / "run_cpu_resume"
    (run_cpu / "rfd3_out").mkdir(parents=True)
    (run_cpu / ".done_rfd3").write_text("2026-11-29T00:00:00Z\n", encoding="utf-8")
    _write_synth_ca2_cif(run_cpu / "rfd3_out" / "bb_0.cif")
    mpnn_sub = run_cpu / "mpnn" / "w12_rfd3_ca2L_001"
    (mpnn_sub / "seqs").mkdir(parents=True)
    (mpnn_sub / "packed").mkdir(parents=True)
    (mpnn_sub / "seqs" / "w12_rfd3_ca2L_001_in.fa").write_text(
        ">in\nA:QPDEN\n>in, id=1, overall_confidence=0.90\nA:QPDEN\n", encoding="utf-8"
    )
    (mpnn_sub / "packed" / "w12_rfd3_ca2L_001_in_packed_1_1.pdb").write_text(src_cif.read_text(encoding="utf-8"), encoding="utf-8")
    t3.write_rosetta_ca2_input_pdb_and_cst(
        src_cif,
        mpnn_sub / "packed" / "w12_rfd3_ca2L_001_in_packed_1_1.pdb",
        tmp_path / "dummy.cst",
        winner_gal="L",
    )

    rosetta_events: list[str] = []

    def _mock_cmd_cpu(cmd: list[str], **kw: Any) -> None:
        rosetta_events.append(cmd[0])
        out_dir = Path(cmd[cmd.index("-out:path:all") + 1])
        in_pdb = Path(cmd[cmd.index("-in:file:s") + 1])
        (out_dir / f"{out_dir.name}_0001.pdb").write_text(in_pdb.read_text(encoding="utf-8"), encoding="utf-8")

    monkeypatch.setattr(t3.worker, "run_cmd", _mock_cmd_cpu)

    lock_cpu = tmp_path / "gpu_busy.lock"
    with lock_cpu.open("a+", encoding="utf-8") as ext_holder:
        fcntl.flock(ext_holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        args_cpu = argparse.Namespace(
            run_dir=run_cpu,
            gpu_lock_path=lock_cpu,
            force=False,
            full_bare_cif=src_cif,
            full_bare_json=tmp_path / "no.json",
            cif_1afb=src_cif,
            stage_c0_dir=tmp_path,
            rfd3_bin=Path("/bin/rfd3"),
            rfd3_ckpt=tmp_path / "ckpt",
            mpnn_py=Path("/bin/mpnn"),
            mpnn_dir=tmp_path,
            lig_mpnn_ckpt=tmp_path / "l.pt",
            lig_mpnn_sc_ckpt=tmp_path / "sc.pt",
            rosetta_relax_bin=Path("/bin/rosetta_relax"),
            rosetta_db=tmp_path,
            rosetta_workers=4,
            skip_rosetta_relax=False,
            n_batches=1,
            batch_size=1,
            n_mpnn=1,
            top_k_per_bb=1,
            seed=1,
        )
        summ_cpu = t3.run_track3_rfd3_ca2_pipeline(args_cpu)
        fcntl.flock(ext_holder.fileno(), fcntl.LOCK_UN)
    assert summ_cpu["n_designs_evaluated"] == 1 and summ_cpu["rosetta_workers"] == 4
    assert rosetta_events == ["/bin/rosetta_relax"]

    # Case B: Fresh run MUST hold lock during RFD3 and RELEASE lock strictly BEFORE Rosetta runs!
    run_fresh = tmp_path / "run_fresh"
    lock_fresh = tmp_path / "gpu_fresh.lock"
    stage_lock_free: dict[str, bool] = {}

    def _mock_cmd_fresh(cmd: list[str], **kw: Any) -> None:
        if cmd[0] == "/bin/rfd3":
            stage_lock_free["rfd3"] = _probe_lock_is_free(lock_fresh)
            (run_fresh / "rfd3_out").mkdir(parents=True, exist_ok=True)
            _write_synth_ca2_cif(run_fresh / "rfd3_out" / "bb_0.cif")
        elif cmd[0] == "/bin/mpnn":
            stage_lock_free["mpnn"] = _probe_lock_is_free(lock_fresh)
            out_f = Path(cmd[cmd.index("--out_folder") + 1])
            (out_f / "seqs").mkdir(parents=True, exist_ok=True)
            (out_f / "packed").mkdir(parents=True, exist_ok=True)
            (out_f / "seqs" / "w12_rfd3_ca2L_001_in.fa").write_text(
                ">in\nA:QPDEN\n>in, id=1, overall_confidence=0.90\nA:QPDEN\n", encoding="utf-8"
            )
            t3.write_rosetta_ca2_input_pdb_and_cst(
                src_cif,
                out_f / "packed" / "w12_rfd3_ca2L_001_in_packed_1_1.pdb",
                tmp_path / "dummy2.cst",
                winner_gal="L",
            )
        elif cmd[0] == "/bin/rosetta_relax":
            stage_lock_free["rosetta"] = _probe_lock_is_free(lock_fresh)
            out_dir = Path(cmd[cmd.index("-out:path:all") + 1])
            in_pdb = Path(cmd[cmd.index("-in:file:s") + 1])
            (out_dir / f"{out_dir.name}_0001.pdb").write_text(in_pdb.read_text(encoding="utf-8"), encoding="utf-8")

    monkeypatch.setattr(t3.worker, "run_cmd", _mock_cmd_fresh)
    args_fresh = argparse.Namespace(**{**vars(args_cpu), "run_dir": run_fresh, "gpu_lock_path": lock_fresh})
    t3.run_track3_rfd3_ca2_pipeline(args_fresh)
    assert stage_lock_free["rfd3"] is False     # Lock HELD during GPU RFD3!
    assert stage_lock_free["mpnn"] is False     # Lock HELD during GPU LigandMPNN!
    assert stage_lock_free["rosetta"] is True   # Lock RELEASED BEFORE CPU Rosetta!
    assert _probe_lock_is_free(lock_fresh) is True

    # Case C (W11-51): Default --skip-rosetta-relax=True skips Rosetta completely (`rosetta_relaxed=False`, 0 GPU lock on resume, emits AF3 JSONs!)
    assert t3.DEFAULT_SKIP_ROSETTA_RELAX is True
    rosetta_events.clear()
    monkeypatch.setattr(t3.worker, "run_cmd", _mock_cmd_cpu)
    orig_score = t3.score_track3_rfd3_ca2_design
    monkeypatch.setattr(
        t3,
        "score_track3_rfd3_ca2_design",
        lambda *a, **kw: orig_score(*a, **{**kw, "enforce_bsa_gate": False}),
    )
    with lock_cpu.open("a+", encoding="utf-8") as ext_holder:
        fcntl.flock(ext_holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        args_skip = argparse.Namespace(**{**vars(args_cpu), "skip_rosetta_relax": True})
        summ_skip = t3.run_track3_rfd3_ca2_pipeline(args_skip)
        fcntl.flock(ext_holder.fileno(), fcntl.LOCK_UN)
    assert rosetta_events == []  # ZERO Rosetta calls!
    assert summ_skip["skip_rosetta_relax"] is True
    assert summ_skip["n_hard_pass"] == 1
    assert summ_skip["designs"][0]["rosetta_relaxed"] is False
    assert summ_skip["designs"][0]["relaxed_pdb"] == summ_skip["designs"][0]["packed_pdb"]
    emitted = sorted((run_cpu / "colab_l4_af3_bundle").glob("*.json"))
    assert len(emitted) == 2 and any("pos_ca" in p.name for p in emitted) and any("neg_noca" in p.name for p in emitted)
