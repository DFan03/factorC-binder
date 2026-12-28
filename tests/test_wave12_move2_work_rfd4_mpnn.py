"""CPU-only unit tests for Wave 12 Move 2 (work A100-80GB RFD4 bs=8 + MPNN + AF2 bundle)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "glyco_binders" / "scripts"))

import colab_optionC_m2_worker as worker  # noqa: E402
import run_wave12_move2_work_rfd4_mpnn as m2  # noqa: E402


def _default_args(**overrides) -> argparse.Namespace:
    base = dict(
        dry_check=True,
        run=False,
        track="all",
        n_di=64,
        n_ca2_m=32,
        n_ca2_l=32,
        n_mpnn=8,
        top_k_per_bb=2,
        batch_size=8,
        seed=20261201,
        force=False,
        run_local_af2=False,
        run_dir=Path("/tmp/w12_m2_test"),
        stage_c0_dir=m2.DEFAULT_STAGE_C0_DIR,
        full_bare_cif=m2.DEFAULT_LOCAL_FULL_BARE_CIF,
        rfd4_gen=m2.DEFAULT_RFD4_GEN,
        rfd4_dir=m2.DEFAULT_RFD4_DIR,
        rfd4_data=m2.DEFAULT_RFD4_DATA,
        hf_home=m2.DEFAULT_HF_HOME,
        mpnn_py=m2.DEFAULT_MPNN_PY,
        mpnn_dir=m2.DEFAULT_MPNN_DIR,
        sol_mpnn_ckpt=m2.DEFAULT_SOL_MPNN_CKPT,
        lig_mpnn_ckpt=m2.DEFAULT_LIG_MPNN_CKPT,
        af2_py=m2.DEFAULT_AF2_PY,
        af2_params=m2.DEFAULT_AF2_PARAMS,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def test_work_mpnn_cmd_flags_and_checkpoints() -> None:
    cmd_di = m2.build_work_mpnn_cmd(
        "di",
        mpnn_py="/env/mpnn/bin/python",
        pdb_path="/tmp/in_di.pdb",
        out_folder="/tmp/out_di",
        binder_len=82,
        seed=42,
        sol_ckpt="/weights/solublempnn_v_48_020.pt",
        lig_ckpt="/weights/ligandmpnn_v_32_010_25.pt",
    )
    assert cmd_di[cmd_di.index("--model_type") + 1] == "soluble_mpnn"
    assert cmd_di[cmd_di.index("--checkpoint_soluble_mpnn") + 1] == "/weights/solublempnn_v_48_020.pt"
    assert cmd_di[cmd_di.index("--omit_AA") + 1] == "CP"
    assert cmd_di[cmd_di.index("--bias_AA") + 1] == "C:-100,P:-100,N:-2.5,A:-0.5"

    cmd_ca2 = m2.build_work_mpnn_cmd(
        "ca2",
        mpnn_py="/env/mpnn/bin/python",
        pdb_path="/tmp/in_ca2.pdb",
        out_folder="/tmp/out_ca2",
        binder_len=110,
        seed=43,
        sol_ckpt="/weights/solublempnn_v_48_020.pt",
        lig_ckpt="/weights/ligandmpnn_v_32_010_25.pt",
        fixed_positions_1based=[30, 32, 60, 62, 65],
    )
    assert cmd_ca2[cmd_ca2.index("--model_type") + 1] == "ligand_mpnn"
    assert cmd_ca2[cmd_ca2.index("--checkpoint_ligand_mpnn") + 1] == "/weights/ligandmpnn_v_32_010_25.pt"
    assert cmd_ca2[cmd_ca2.index("--ligand_mpnn_use_atom_context") + 1] == "1"
    assert cmd_ca2[cmd_ca2.index("--ligand_mpnn_use_side_chain_context") + 1] == "1"
    assert cmd_ca2[cmd_ca2.index("--omit_AA") + 1] == "CP"
    assert cmd_ca2[cmd_ca2.index("--fixed_residues") + 1] == "B30 B32 B60 B62 B65"
    red_toks = set(cmd_ca2[cmd_ca2.index("--redesigned_residues") + 1].split())
    assert not ({"B30", "B32", "B60", "B62", "B65"} & red_toks)
    assert len(red_toks) == 105


def test_poly_de_filter_and_colab_bundle_builder(tmp_path: Path) -> None:
    assert worker.has_poly_de_outside_site("AAAAEDEDAAAA", fixed_positions_1based=[]) is True
    assert worker.has_poly_de_outside_site("AAAAEDEDAAAA", fixed_positions_1based=[5, 6, 7, 8]) is False

    di_cif = m2.DEFAULT_STAGE_C0_DIR / m2.DEFAULT_DI_CIF_NAME
    if not di_cif.exists():
        pytest.skip("Stage C0 CIF not present locally")
    fake_bb = tmp_path / "w12_di_001.cif"
    fake_bb.write_text("data_fake\n", encoding="utf-8")
    rows = [
        {
            "design_id": "w12_di_001_m01",
            "track": "di",
            "tag": "di",
            "ca2_arm": "",
            "geom_pass_mode": "domain_insertion",
            "geom_pass": True,
            "sequence": "ADEFGHIKLMNQRTVWY" * 5,
            "binder_len": 85,
            "hygiene_000": "0/0/0",
            "mpnn_conf": 0.62,
            "fixed_ca2_positions": [],
            "backbone_cif": str(fake_bb),
        },
        {
            "design_id": "w12_di_002_m01",
            "track": "di",
            "tag": "di",
            "ca2_arm": "",
            "geom_pass_mode": "reject",
            "geom_pass": False,
            "sequence": "KDEFGHIKLMNQRTVWY" * 5,
            "binder_len": 85,
            "hygiene_000": "0/0/0",
            "mpnn_conf": 0.40,
            "fixed_ca2_positions": [],
            "backbone_cif": str(fake_bb),
        },
    ]
    bdir = tmp_path / "af2_bundle"
    man = m2.build_colab_af2_bundle(rows, di_target_cif=di_cif, bundle_dir=bdir)
    assert man["n_total_clean_designs"] == 2
    assert man["n_geom_pass_designs"] == 1
    assert man["n_bundle_jobs"] == 1
    assert man["di_target_len"] == 178
    assert Path(man["di_target_pdb"]).exists()
    jobs = json.loads((bdir / "af2_jobs.json").read_text(encoding="utf-8"))
    assert [j["design_id"] for j in jobs] == ["w12_di_001_m01"]
    assert jobs[0]["bb_cif"] == str(bdir / "backbones" / "w12_di_001.cif")
    assert jobs[0]["cif_path"] == jobs[0]["bb_cif"]
    assert (bdir / "backbones" / "w12_di_001.cif").exists()


def test_move2_dry_check_local() -> None:
    if not m2.DEFAULT_STAGE_C0_DIR.exists() or not m2.DEFAULT_LOCAL_FULL_BARE_CIF.exists():
        pytest.skip("Stage C0 CIFs or local full_bare_model.cif not present")
    rep = m2.run_dry_check(_default_args())
    assert rep["status"] == "WAVE12_MOVE2_DRY_CHECK_PASS"
    assert rep["batch_size"] == 8
    assert rep["tracks"]["di"]["n_bbs"] == 64
    assert rep["tracks"]["ca2_M"]["n_bbs"] == 32
    assert rep["tracks"]["ca2_L"]["n_bbs"] == 32
    assert rep["full_bare_s4_range"] == [549, 632]
    assert rep["ca2_pdb_hetatm_ca_cols77_78_ok"] is True
    assert rep["stage_c0_cifs"]["ca2_M"]["has_ca2"] is True
    assert rep["stage_c0_cifs"]["ca2_L"]["has_ca2"] is True


def test_w11_38_ca2_cifs_integer_charge_and_w11_39_di_thresholds_and_af3h_no_src_shadow(tmp_path: Path) -> None:
    import run_wave11_optionC_colab as optc

    # (a) W11-38: Regenerated armM & armL CIFs have integer formal charge '2' (ZERO '2+')
    for fname in (m2.DEFAULT_CA2_M_CIF_NAME, m2.DEFAULT_CA2_L_CIF_NAME):
        cp = m2.DEFAULT_STAGE_C0_DIR / fname
        if cp.exists():
            txt = cp.read_text(encoding="utf-8")
            ca_lines = [ln for ln in txt.splitlines() if ln.startswith("HETATM CA ")]
            assert len(ca_lines) == 1
            assert " 2+ " not in ca_lines[0]
            assert " 2 -1 -1 CA " in ca_lines[0]

    # (b) W11-39: Updated STAGE_C1_THRESHOLDS (BSA >= 500, s4 >= 5, s5c >= 5, hinge <= 2, d_NC <= 12) passes all 7 compact DI anchors
    assert optc.STAGE_C1_THRESHOLDS["bsa_min_A2"] == pytest.approx(500.0)
    assert optc.STAGE_C1_THRESHOLDS["s4_contacts_min"] == 5
    assert optc.STAGE_C1_THRESHOLDS["s5c_contacts_min"] == 5
    assert optc.STAGE_C1_THRESHOLDS["hinge_630_669_max"] == 2
    assert optc.STAGE_C1_THRESHOLDS["d_nc_insertion_max_A"] == pytest.approx(12.0)

    seven_real_di = [
        {"n_res": 80, "d_nc_A": 4.27, "bsa_A2": 751.5, "s4_contacts": 9, "s5c_contacts": 6, "hinge_630_669_contacts": 1, "min_dist_m1_A": 22.73, "min_dist_a3g3f_A": 13.82, "full_bare_clash_atoms": 0, "rg_norm": 2.349, "n_ss_segments": 6, "max_single_helix_frac": 0.175},
        {"n_res": 83, "d_nc_A": 5.78, "bsa_A2": 702.6, "s4_contacts": 5, "s5c_contacts": 10, "hinge_630_669_contacts": 1, "min_dist_m1_A": 23.42, "min_dist_a3g3f_A": 14.61, "full_bare_clash_atoms": 0, "rg_norm": 2.118, "n_ss_segments": 8, "max_single_helix_frac": 0.0},
        {"n_res": 74, "d_nc_A": 6.15, "bsa_A2": 711.5, "s4_contacts": 9, "s5c_contacts": 6, "hinge_630_669_contacts": 2, "min_dist_m1_A": 18.5, "min_dist_a3g3f_A": 10.31, "full_bare_clash_atoms": 0, "rg_norm": 2.182, "n_ss_segments": 8, "max_single_helix_frac": 0.0},
        {"n_res": 93, "d_nc_A": 9.33, "bsa_A2": 567.9, "s4_contacts": 7, "s5c_contacts": 5, "hinge_630_669_contacts": 0, "min_dist_m1_A": 21.44, "min_dist_a3g3f_A": 12.1, "full_bare_clash_atoms": 0, "rg_norm": 2.28, "n_ss_segments": 9, "max_single_helix_frac": 0.0},
        {"n_res": 70, "d_nc_A": 9.84, "bsa_A2": 583.5, "s4_contacts": 9, "s5c_contacts": 5, "hinge_630_669_contacts": 1, "min_dist_m1_A": 20.0, "min_dist_a3g3f_A": 12.42, "full_bare_clash_atoms": 0, "rg_norm": 2.055, "n_ss_segments": 4, "max_single_helix_frac": 0.271},
        {"n_res": 78, "d_nc_A": 10.05, "bsa_A2": 547.7, "s4_contacts": 5, "s5c_contacts": 5, "hinge_630_669_contacts": 0, "min_dist_m1_A": 19.72, "min_dist_a3g3f_A": 10.87, "full_bare_clash_atoms": 0, "rg_norm": 2.2, "n_ss_segments": 4, "max_single_helix_frac": 0.218},
        {"n_res": 73, "d_nc_A": 11.67, "bsa_A2": 588.7, "s4_contacts": 7, "s5c_contacts": 6, "hinge_630_669_contacts": 0, "min_dist_m1_A": 21.99, "min_dist_a3g3f_A": 13.06, "full_bare_clash_atoms": 0, "rg_norm": 2.136, "n_ss_segments": 4, "max_single_helix_frac": 0.247},
    ]
    assert all(optc.classify_di_geom_pass_mode(g) == "domain_insertion" for g in seven_real_di)

    # Verify cached .done_di resume re-scores previously-rejected rows to geom_pass=True without rerunning RFD4!
    tdir = tmp_path / "track_di"
    tdir.mkdir(parents=True)
    (tdir / ".done_di").write_text("2026-11-29T07:00:00Z\n", encoding="utf-8")
    (tdir / "track_di_designs.json").write_text(
        json.dumps([{"design_id": "w12_di_052_m01", "geom": dict(seven_real_di[0], pass_mode="reject"), "geom_pass_mode": "reject", "geom_pass": False}]),
        encoding="utf-8",
    )
    res_rows = m2.run_single_track(
        tag="di", track="di", target_cif=tmp_path / "unused.cif", n_designs=64, n_mpnn=8, top_k_seqs_per_bb=2,
        seed=1, batch_size=8, args=_default_args(run_dir=tmp_path, force=False), full_bare_map=None,  # type: ignore[arg-type]
    )
    assert res_rows[0]["geom_pass"] is True and res_rows[0]["geom_pass_mode"] == "domain_insertion"

    # (c) colab_af3h_worker.py MUST NOT inject args.af3_dir / 'src' into sys.path (avoids shadowing compiled alphafold3.cpp*.so!)
    w_src = (REPO_ROOT / "glyco_binders" / "scripts" / "colab_af3h_worker.py").read_text(encoding="utf-8")
    assert "af3_dir / 'src'" not in w_src and 'af3_dir / "src"' not in w_src


def test_w11_40_ca2_cifs_chain_b_struct_conn_bonds() -> None:
    expected_pairs = [
        ("1", "UNK", "35-48", "2", "N", "GLN"),
        ("2", "C", "GLN", "3", "UNK", "1-1"),
        ("3", "UNK", "1-1", "4", "N", "ASP"),
        ("4", "C", "ASP", "5", "UNK", "8-12"),
        ("5", "UNK", "8-12", "6", "N", "GLU"),
        ("6", "C", "GLU", "7", "UNK", "9-13"),
        ("7", "UNK", "9-13", "8", "N", "ASN"),
        ("9", "C", "ASP", "10", "UNK", "38-50"),
    ]
    for fname in (m2.DEFAULT_CA2_M_CIF_NAME, m2.DEFAULT_CA2_L_CIF_NAME):
        cp = m2.DEFAULT_STAGE_C0_DIR / fname
        assert cp.exists(), f"Missing regenerated Ca2+ CIF: {cp}"
        cov_lines = [ln.split() for ln in cp.read_text(encoding="utf-8").splitlines() if ln.startswith("covale covale")]
        assert len(cov_lines) == 20, f"{fname}: expected 20 _struct_conn rows (12 glycan + 8 Chain B), got {len(cov_lines)}"
        b_lines = [toks for toks in cov_lines if toks[8] == "B" and toks[15] == "B"]
        assert len(b_lines) == 8, f"{fname}: expected 8 Chain B UNK<->AA _struct_conn rows, got {len(b_lines)}"
        actual_pairs = [(t[9], t[11], t[12], t[16], t[18], t[19]) for t in b_lines]
        assert actual_pairs == expected_pairs
