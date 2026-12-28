"""CPU-only unit tests for Wave 12 Track 4B: Partial Diffusion + LigandMPNN + Rosetta HBNet/FastDesign."""
from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import json
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "glyco_binders" / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "hallucination"))

import run_wave12_track4_partial_diff_hbnet as t4b  # noqa: E402
from af3_hall import proposals, structure  # noqa: E402


def _write_synthetic_track4b_cif(
    path: Path,
    *,
    satisfy_sugar_oh: bool = True,
    include_second_shell_buttress: bool = True,
    include_ch_pi_trp: bool = True,
    bsa_prot_in_band: bool = True,
    violate_sequon: bool = False,
) -> None:
    """Write minimal CIF exercising BUNS_gly_OH, 2nd-shell buttress (8 A), Trp CH-pi, and Sushi4 BSA."""
    lines = [
        "data_t4b_gate_test",
        "loop_",
        "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol", "_atom_site.label_atom_id",
        "_atom_site.label_comp_id", "_atom_site.auth_asym_id", "_atom_site.auth_seq_id",
        "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z", "_atom_site.pdbx_PDB_model_num",
    ]
    aid = 1

    # Target Chain A (Sushi4-5 style protein patch at z=-10..-14 so it is far from sugar at (0,0,0))
    n_target_res = 20 if bsa_prot_in_band else 2
    for r in range(1, n_target_res + 1):
        x0 = 20.0 + (r - 1) * 3.8
        for an, el, dx, dy, dz in (
            ("N", "N", 0.0, 0.0, 0.0),
            ("CA", "C", 1.4, 0.0, 0.0),
            ("C", "C", 2.1, 1.2, 0.0),
            ("O", "O", 2.1, 2.4, 0.0),
            ("CB", "C", 1.4, -1.2, 0.8),
        ):
            lines.append(f"ATOM {aid} {el} {an} ALA A {r} {x0 + dx:.3f} {dy:.3f} {-10.0 + dz:.3f} 1")
            aid += 1
    if bsa_prot_in_band:
        # Matching Binder Chain B patch packed at z=-6.4 A (3.6 A from Chain A -> BSA ~ 550-750 A^2)
        for r in range(1, 21):
            x0 = 20.0 + (r - 1) * 3.8
            for an, el, dx, dy, dz in (
                ("N", "N", 0.0, 0.0, 0.0),
                ("CA", "C", 1.4, 0.0, 0.0),
                ("C", "C", 2.1, 1.2, 0.0),
                ("O", "O", 2.1, 2.4, 0.0),
                ("CB", "C", 1.4, -1.2, -0.8),
            ):
                lines.append(f"ATOM {aid} {el} {an} ALA B {100 + r} {x0 + dx:.3f} {dy:.3f} {-6.4 + dz:.3f} 1")
                aid += 1

    # Sugar C (GAL): pyranose ring around (-2.0, 0, 0) + C3 at (-1.42, 0, 0) + O3 at (0, 0, 0)
    sugar_atoms = [
        ("C", "C1", -2.80, -1.20, 0.00),
        ("C", "C2", -2.20, -1.20, 0.70),
        ("C", "C3", -1.42, 0.00, 0.00),
        ("C", "C4", -2.20, 1.20, -0.70),
        ("C", "C5", -3.50, 0.70, -0.70),
        ("O", "O5", -3.50, -0.60, -0.70),
        ("O", "O3", 0.00, 0.00, 0.00),
    ]
    for el, an, x, y, z in sugar_atoms:
        lines.append(f"HETATM {aid} {el} {an} GAL C 1 {x:.3f} {y:.3f} {z:.3f} 1")
        aid += 1

    # Hydrophobic cage around sugar O3 so O3 has SASA_holo < 5 A^2
    cage_pts = [
        (0.0, 3.3, 0.0), (0.0, -3.3, 0.0), (0.0, 0.0, 3.3), (0.0, 0.0, -3.3),
        (2.4, 2.3, 0.0), (2.4, -2.3, 0.0), (2.4, 0.0, 2.3), (2.4, 0.0, -2.3),
        (-2.2, 2.5, 0.0), (-2.2, -2.5, 0.0), (-2.2, 0.0, 2.5), (-2.2, 0.0, -2.5),
        (3.4, 0.0, 0.0) if not satisfy_sugar_oh else (5.2, 0.0, 0.0),
    ]
    for r_i, (x, y, z) in enumerate(cage_pts, start=1):
        lines.append(f"ATOM {aid} C CB VAL B {r_i} {x:.3f} {y:.3f} {z:.3f} 1")
        aid += 1

    # 1st-shell binder polar residue ASP B:50 donating/accepting directional H-bond to O3 (2.85 A, 180 deg)
    if satisfy_sugar_oh:
        lines.append(f"ATOM {aid} C CA ASP B 50 3.900 1.000 0.000 1")
        aid += 1
        lines.append(f"ATOM {aid} O OD1 ASP B 50 2.850 0.000 0.000 1")
        aid += 1
        lines.append(f"ATOM {aid} O OD2 ASP B 50 4.300 0.000 0.000 1")
        aid += 1

    # 2nd-shell buttress SER B:51 (~6.0 A from sugar O3, <= 8 A shell, H-bonding 2.8 A to ASP B:50 OD2)
    if include_second_shell_buttress:
        lines.append(f"ATOM {aid} C CA SER B 51 6.400 1.200 0.000 1")
        aid += 1
        lines.append(f"ATOM {aid} O OG SER B 51 5.800 0.000 1.800 1")
        aid += 1

    # CH-pi Trp face ~3.9 A directly above pyranose ring centroid
    if include_ch_pi_trp:
        trp_ring = [
            ("CG", -2.50, -0.70, 3.85),
            ("CD1", -1.60, -0.30, 3.85),
            ("CD2", -2.90, 0.55, 3.85),
            ("NE1", -1.40, 0.95, 3.85),
            ("CE2", -2.20, 1.45, 3.85),
            ("CE3", -3.90, 0.90, 3.85),
            ("CZ2", -2.40, 2.70, 3.85),
            ("CZ3", -4.10, 2.15, 3.85),
            ("CH2", -3.35, 3.00, 3.85),
        ]
        for an, x, y, z in trp_ring:
            el = "N" if an == "NE1" else "C"
            lines.append(f"ATOM {aid} {el} {an} TRP B 60 {x:.3f} {y:.3f} {z:.3f} 1")
            aid += 1

    if violate_sequon:
        for r_seq, rname in ((70, "ASN"), (71, "ALA"), (72, "SER")):
            lines.append(f"ATOM {aid} C CA {rname} B {r_seq} 30.000 {float(r_seq):.3f} 20.000 1")
            aid += 1

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_scaffold_prep_all_scaffolds_000_hygiene_and_no_fold_restriction(tmp_path: Path) -> None:
    """All starting scaffolds (029_m02, 025_rd02, 025_rd08, A2_step26) pass 0/0/0 hygiene & 0 incomplete SER."""
    assert set(t4b.SCAFFOLD_SPECS.keys()) == {
        "comp029_m02",
        "comp025_rd02",
        "comp025_rd08",
        "a2_step26_anchored",
        "a2_step26_unanchored",
    }
    fold_classes = {v["fold_class"] for v in t4b.SCAFFOLD_SPECS.values()}
    assert "alpha" in fold_classes and "alpha+beta" in fold_classes
    for sid, spec in t4b.SCAFFOLD_SPECS.items():
        proposals.validate_binder_seq(spec["sequence"], sid, exclude_aa="CP", forbid_sequon=True)

    if not (
        t4b.DEFAULT_WT_LECTIN_CIF.exists()
        and t4b.DEFAULT_029_BB_CIF.exists()
        and t4b.DEFAULT_A2_STEP26_CIF.exists()
        and t4b.DEFAULT_LOCAL_FULL_BARE_CIF.exists()
    ):
        pytest.skip("Local reference CIFs not present")

    preps = {}
    for sid in t4b.SCAFFOLD_SPECS:
        prep = t4b.prepare_scaffold_raw_complex_cif(sid, out_dir=tmp_path / sid)
        preps[sid] = prep
        assert prep["hygiene_000"] == "0/0/0"
        assert prep["incomplete_ser_count"] == 0
        assert prep["starting_full_bare_clashes"] == 0
        assert len(prep["pocket_loop_resids"]) > 0
        assert len(prep["fixed_binder_resids"]) > 0
        assert set(prep["pocket_loop_resids"]).isdisjoint(set(prep["fixed_binder_resids"]))
        if prep["anchored_to_sushi45"]:
            assert len(prep["sushi_anchor_resids"]) > 0
            assert set(prep["sushi_anchor_resids"]).issubset(set(prep["fixed_binder_resids"]))
        else:
            assert prep["sushi_anchor_resids"] == []

    # Anchored vs unanchored A2_step26 must yield distinct partial-diffusion masks
    assert preps["a2_step26_anchored"]["pocket_loop_resids"] != preps["a2_step26_unanchored"]["pocket_loop_resids"]


def test_rfd4_partial_diff_author_cli_lock_and_checker_parser(tmp_path: Path) -> None:
    """Verify partial diffusion T=10-20 CLI, AtomWorks C_CRD mask, checker parser, and wave12_gpu.lock in --run."""
    assert t4b.partial_steps_to_fraction(10) == pytest.approx(10 / 60, abs=1e-4)
    assert t4b.partial_steps_to_fraction(15) == pytest.approx(0.25, abs=1e-4)
    assert t4b.partial_steps_to_fraction(20) == pytest.approx(20 / 60, abs=1e-4)
    with pytest.raises(ValueError):
        t4b.partial_steps_to_fraction(5)
    with pytest.raises(ValueError):
        t4b.partial_steps_to_fraction(30)

    cmd = t4b.build_rfd4_partial_diff_cmd(
        rfd4_gen=t4b.DEFAULT_RFD4_GEN,
        spec_yaml=tmp_path / "spec.yaml",
        out_dir=tmp_path / "out",
        run_name="w12_t4b_test",
        n_backbones=12,
        batch_size=8,
        partial_steps=15,
    )
    assert "generation.args.partial_trajectory_fraction_steps=0.25" in cmd
    assert "num_replicates=12" in cmd and "batch_size=8" in cmd

    a_src = t4b.build_atomworks_partial_diff_author_script(
        raw_complex_cif=tmp_path / "raw.cif",
        out_annotated_cif=tmp_path / "ann.cif",
        pocket_loop_resids=[43, 44, 45],
    )
    assert 'fixed_mask = (aa.chain_id != "B") | (~np.isin(aa.res_id, pocket_loops))' in a_src
    assert 'int((cg_arr == 1).sum()) == 0' in a_src

    clean = "  WARN [struct_conn_ok] 12\n\n  0 error(s), 1 warning(s), 0 note(s)\n"
    assert t4b.parse_checker_output(clean)["clean_pass"] is True
    bad = "  WARN [formal_charge_unknown] 50\n\n  0 error(s), 1 warning(s), 0 note(s)\n"
    assert t4b.parse_checker_output(bad)["clean_pass"] is False

    lock_f = tmp_path / "wave12_gpu.lock"
    with lock_f.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="already holds exclusive lock"):
            t4b.run_pipeline(argparse.Namespace(run_dir=tmp_path / "run", gpu_lock_path=lock_f))
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def test_ligandmpnn_multichain_fasta_id_matching_and_rosetta_bma_roundtrip(tmp_path: Path) -> None:
    """Verify LigandMPNN colon-split FASTA id=K -> packed PDB matching, Rosetta XML, and BMA->MAN->BMA roundtrip."""
    mpnn_cmd = t4b.build_track4b_ligandmpnn_cmd(
        mpnn_py=t4b.DEFAULT_MPNN_PY,
        mpnn_dir=t4b.DEFAULT_MPNN_DIR,
        pdb_path=tmp_path / "in.pdb",
        out_folder=tmp_path / "mpnn_out",
        fixed_positions_1based=[1, 2, 52, 55],
        n_samples=8,
    )
    assert mpnn_cmd[mpnn_cmd.index("--pack_side_chains") + 1] == "1"
    assert mpnn_cmd[mpnn_cmd.index("--ligand_mpnn_use_atom_context") + 1] == "1"
    assert mpnn_cmd[mpnn_cmd.index("--ligand_mpnn_use_side_chain_context") + 1] == "1"
    assert "C" in mpnn_cmd[mpnn_cmd.index("--omit_AA") + 1]
    assert "B1 B2 B52 B55" in mpnn_cmd

    # Colon-separated multi-chain FASTA (`ChainA:ChainB`) matching packed/*_packed_{K}_1.pdb
    target_dummy = "A" * 178
    b_clean = t4b.SEQ_025_RD08
    b_cys = "C" + b_clean[1:]
    b_seq = "NAS" + b_clean[3:]
    fa_p = tmp_path / "seqs" / "bb001_in.fa"
    fa_p.parent.mkdir(parents=True, exist_ok=True)
    fa_p.write_text(
        f">bb001_in, T=0.15\n{target_dummy}:{b_clean}\n"
        f">bb001_in, id=1, T=0.15, overall_confidence=0.4100\n{target_dummy}:{b_cys}\n"
        f">bb001_in, id=2, T=0.15, overall_confidence=0.4900\n{target_dummy}:{b_seq}\n"
        f">bb001_in, id=3, T=0.15, overall_confidence=0.4750\n{target_dummy}:{b_clean}\n",
        encoding="utf-8",
    )
    parsed = t4b._parse_clean_mpnn_seqs(fa_p, binder_len=len(b_clean))
    assert len(parsed) == 1
    assert parsed[0]["mpnn_id"] == 3 and parsed[0]["sequence"] == b_clean
    packed_dir = tmp_path / "mpnn_out" / "packed"
    packed_dir.mkdir(parents=True, exist_ok=True)
    pk3 = packed_dir / "bb001_in_packed_3_1.pdb"
    pk3.write_text("END\n", encoding="utf-8")
    assert t4b._resolve_packed_pdb_for_mpnn_id(tmp_path / "mpnn_out", 3) == pk3

    # Rosetta XML schema invariants & BMA->MAN->BMA + O1 strip roundtrip
    xml = t4b.build_rosetta_hbnet_fastdesign_xml()
    assert 'weights="ref2015"' in xml
    assert 'disable_design="false"' in xml
    assert '<MoveMapFactory name="mm_pocket"' in xml
    assert '<Reweight scoretype="hbond_sc" weight="1.5"/>' in xml
    assert '<Reweight scoretype="hbond_bb_sc" weight="1.5"/>' in xml
    assert '<Reweight scoretype="fa_elec" weight="1.2"/>' in xml
    assert 'distance="8.0"' in xml
    assert '<HBNet ' in xml and '<FastDesign ' in xml and '<BuriedUnsatHbonds ' in xml

    raw_pdb = tmp_path / "raw_sugar.pdb"
    raw_pdb.write_text(
        "HETATM    1  C1  BMA F   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "HETATM    2  O1  MAN F   1       1.000   0.000   0.000  1.00  0.00           O\n"
        "END\n",
        encoding="utf-8",
    )
    man_pdb = t4b.prepare_rosetta_sugar_input_pdb(raw_pdb, tmp_path / "man_sugar.pdb")
    assert " MAN F " in man_pdb.read_text(encoding="utf-8")
    clean_pdb = t4b.clean_rosetta_sugar_output_pdb(man_pdb, tmp_path / "clean_sugar.pdb")
    clean_txt = clean_pdb.read_text(encoding="utf-8")
    assert " BMA F " in clean_txt and " O1 " not in clean_txt

    r_cmd = t4b.build_rosetta_hbnet_fastdesign_cmd(
        rosetta_scripts_bin=t4b.DEFAULT_ROSETTA_SCRIPTS_BIN,
        rosetta_db=t4b.DEFAULT_ROSETTA_DB,
        in_pdb=man_pdb,
        xml_path=tmp_path / "hb.xml",
        out_dir=tmp_path / "ros_out",
    )
    assert "-include_sugars" in r_cmd and "-auto_setup_metals" in r_cmd and "-beta" not in r_cmd


def test_hard_gates_buns_buttress_chpi_bsa_sequon_ablations(tmp_path: Path) -> None:
    """Verify hard gates: BUNS==0, >=1 2nd-shell buttress, >=1 Trp/Tyr CH-pi, BSA [450,850], 0/0/0 hygiene."""
    cif_pass = tmp_path / "pass.cif"
    _write_synthetic_track4b_cif(cif_pass)
    g_pass = t4b.score_track4b_design(cif_pass, enforce_bsa_gate=True)
    assert g_pass["hygiene_000"] == "0/0/0"
    assert g_pass["n_buns_gly_oh"] == 0
    assert g_pass["n_second_shell_buttresses"] >= 1
    assert g_pass["ch_pi_trp_tyr"] >= 1
    assert 450.0 <= g_pass["bsa_prot_A2"] <= 850.0
    assert g_pass["hard_pass"] is True

    cif_buns = tmp_path / "fail_buns.cif"
    _write_synthetic_track4b_cif(cif_buns, satisfy_sugar_oh=False)
    g_buns = t4b.score_track4b_design(cif_buns, enforce_bsa_gate=True)
    assert g_buns["n_buns_gly_oh"] >= 1 and g_buns["hard_pass"] is False

    cif_nobut = tmp_path / "fail_nobut.cif"
    _write_synthetic_track4b_cif(cif_nobut, include_second_shell_buttress=False)
    g_nobut = t4b.score_track4b_design(cif_nobut, enforce_bsa_gate=True)
    assert g_nobut["n_second_shell_buttresses"] == 0 and g_nobut["hard_pass"] is False

    cif_nochpi = tmp_path / "fail_nochpi.cif"
    _write_synthetic_track4b_cif(cif_nochpi, include_ch_pi_trp=False)
    g_nochpi = t4b.score_track4b_design(cif_nochpi, enforce_bsa_gate=True)
    assert g_nochpi["ch_pi_trp_tyr"] == 0 and g_nochpi["hard_pass"] is False

    cif_nobsa = tmp_path / "fail_nobsa.cif"
    _write_synthetic_track4b_cif(cif_nobsa, bsa_prot_in_band=False)
    g_nobsa = t4b.score_track4b_design(cif_nobsa, enforce_bsa_gate=True)
    assert g_nobsa["bsa_prot_A2"] < 450.0 and g_nobsa["hard_pass"] is False

    cif_seq = tmp_path / "fail_sequon.cif"
    _write_synthetic_track4b_cif(cif_seq, violate_sequon=True)
    g_seq = t4b.score_track4b_design(cif_seq, enforce_bsa_gate=True)
    assert g_seq["hygiene_ok"] is False and g_seq["hard_pass"] is False


def test_isolated_colab_l4_bundle_and_dry_check(tmp_path: Path) -> None:
    """Verify isolated colab_l4/ (<=512 tokens using 146 A3G3F atoms, manifest outside colab_l4/) and --dry-check."""
    if not t4b.DEFAULT_LOCAL_FULL_BARE_CIF.exists():
        pytest.skip("full_bare_model.cif not present locally")

    with pytest.raises(ValueError, match="exceeds 512 tokens"):
        t4b.build_s4s5_colab_af3_json(
            name="too_big",
            full994_seq="A" * 598 + "N" + "A" * 395,
            full994_msa_fields=(">A\n" + "A" * 994 + "\n", "", []),
            binder_seq="A" * 200,
            include_glycan=True,
            seed=101,
        )

    rows = [
        {
            "design_id": "t4b_comp029_m02_bb001_m01",
            "scaffold_id": "comp029_m02",
            "fold_class": "alpha",
            "sequence": t4b.SEQ_029_M02,
            "hygiene_ok": True,
            "n_buns_gly_oh": 0,
            "n_second_shell_buttresses": 2,
            "ch_pi_trp_tyr": 1,
            "bsa_prot_A2": 650.0,
            "delta_e_polar_gly": -18.5,
            "hard_pass": True,
        }
    ]
    bmeta = t4b.emit_colab_l4_bundle(
        rows,
        run_dir=tmp_path,
        full_bare_cif=t4b.DEFAULT_LOCAL_FULL_BARE_CIF,
        seeds=(101,),
    )
    assert bmeta["n_selected_designs"] == 1
    assert bmeta["n_colab_jsons"] == 2
    colab_dir = tmp_path / "colab_l4"
    assert (tmp_path / "colab_l4_jobs.json").exists()
    assert (tmp_path / "track4_de_seeds.json").exists()
    assert not (colab_dir / "colab_l4_jobs.json").exists()
    assert not (colab_dir / "track4_de_seeds.json").exists()
    json_files = sorted(colab_dir.glob("*.json"))
    assert len(json_files) == 2
    for jf in json_files:
        pl = json.loads(jf.read_text(encoding="utf-8"))
        assert len(pl["sequences"][0]["protein"]["sequence"]) == 178
        assert len(pl["sequences"][1]["protein"]["sequence"]) == len(t4b.SEQ_029_M02)

    args = argparse.Namespace(
        scaffolds=list(t4b.SCAFFOLD_SPECS.keys()),
        run_dir=tmp_path / "dry_run",
        gpu_lock_path=t4b.DEFAULT_GPU_LOCK_PATH,
        n_backbones=16,
        batch_size=8,
        partial_steps=15,
        n_mpnn=8,
        seed=20264401,
        skip_rosetta_dry=True,
        rfd4_dir=t4b.DEFAULT_RFD4_DIR,
        rfd4_py=t4b.DEFAULT_RFD4_PY,
        rfd4_gen=t4b.DEFAULT_RFD4_GEN,
        check_script=t4b.DEFAULT_CHECK_SCRIPT,
        inspect_script=t4b.DEFAULT_INSPECT_SCRIPT,
        mpnn_py=t4b.DEFAULT_MPNN_PY,
        mpnn_dir=t4b.DEFAULT_MPNN_DIR,
        lig_mpnn_ckpt=t4b.DEFAULT_LIG_MPNN_CKPT,
        sc_mpnn_ckpt=t4b.DEFAULT_SC_MPNN_CKPT,
        rosetta_scripts_bin=t4b.DEFAULT_ROSETTA_SCRIPTS_BIN,
        rosetta_db=t4b.DEFAULT_ROSETTA_DB,
        full_bare_cif=t4b.DEFAULT_LOCAL_FULL_BARE_CIF,
    )
    rep = t4b.run_dry_check(args)
    assert rep["status"] == "WAVE12_TRACK4B_PARTIAL_DIFF_HBNET_DRY_CHECK_PASS"
    assert len(rep["scaffolds"]) == 5
    assert rep["rosetta_workers"] == t4b.DEFAULT_ROSETTA_WORKERS
    assert rep["native_codesign_primary"] is True
    assert rep["also_run_ligandmpnn"] is False
    assert rep["fallback_ligandmpnn_on_hygiene_fail"] is True


def test_mpnn_fasta_colon_and_slash_reversed_chain_selection(tmp_path: Path) -> None:
    """Verify `_parse_clean_mpnn_seqs` splits on `[:/]` and picks Chain B via `reversed(parts)`."""
    b_clean = t4b.SEQ_025_RD08
    # Intentionally match Chain A length == len(Chain B) so forward scan would pick the wrong chain!
    equal_len_chain_a = "A" * len(b_clean)
    fa_p = tmp_path / "slash_colon.fa"
    fa_p.write_text(
        f">bb001_in, T=0.15\n{equal_len_chain_a}/{b_clean}\n"
        f">bb001_in, id=1, T=0.15, overall_confidence=0.4500\n{equal_len_chain_a}/{b_clean}\n"
        f">bb001_in, id=2, T=0.15, overall_confidence=0.4900\n{equal_len_chain_a}:{'V' + b_clean[1:]}\n",
        encoding="utf-8",
    )
    parsed = t4b._parse_clean_mpnn_seqs(fa_p, binder_len=len(b_clean))
    assert [r["mpnn_id"] for r in parsed] == [2, 1]
    assert parsed[0]["sequence"] == "V" + b_clean[1:]
    assert parsed[1]["sequence"] == b_clean


def test_full_bare_3a_cutoff_and_rosetta_ok_gate(tmp_path: Path) -> None:
    """Verify 3.0 A FullBare clash cutoff and explicit `rosetta_ok=False` failing `hard_pass`."""
    assert t4b.HARD_GATES["full_bare_cutoff_A"] == pytest.approx(3.0)

    cif_pass = tmp_path / "pass.cif"
    _write_synthetic_track4b_cif(cif_pass)

    # rosetta_ok=False MUST force hard_pass=False even if all geometry/polar gates pass
    g_no_ros = t4b.score_track4b_design(cif_pass, enforce_bsa_gate=True, rosetta_ok=False)
    assert g_no_ros["rosetta_ok"] is False
    assert g_no_ros["polar_network_pass"] is True
    assert g_no_ros["hard_pass"] is False

    # Construct synthetic FullBareStericMap with heavy atom at 2.60 A from Binder ALA B:101 CA
    # (misses old 2.2 A cutoff, caught by canonical 3.0 A cutoff)
    s4_ca = np.array([[20.0 + (r - 1) * 3.8 + 1.4, 0.0, -10.0] for r in range(1, 21)], dtype=np.float64)
    smap = structure.FullBareStericMap(
        s4_ca=s4_ca,
        domain_heavy_xyz=np.array([[21.4, 0.0, -3.8]], dtype=np.float64),
        s4_range=(1, 20),
        exclude_ranges=((1, 20),),
        kdtree=None,
    )
    g_fb = t4b.score_track4b_design(cif_pass, full_bare_map=smap, enforce_bsa_gate=True, rosetta_ok=True)
    assert g_fb["full_bare_min_dist_A"] == pytest.approx(2.6, abs=0.05)
    assert g_fb["full_bare_clash_3A"] >= 1
    assert g_fb["hard_pass"] is False


def _write_clean_pdb_or_cif_like_complex(path: Path, *, binder_seq: str) -> None:
    """Write minimal CIF compatible with both `structure.load_structure` and `worker.write_mpnn_input_pdb`."""
    aa1_to_3 = {v: k for k, v in t4b.AA3_TO_1.items()}
    lines = [
        "data_t4b_mock",
        "loop_",
        "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol", "_atom_site.label_atom_id",
        "_atom_site.label_comp_id", "_atom_site.label_asym_id", "_atom_site.label_seq_id",
        "_atom_site.auth_asym_id", "_atom_site.auth_seq_id",
        "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z", "_atom_site.pdbx_PDB_model_num",
    ]
    aid = 1
    for r in range(1, 21):
        x0 = 20.0 + (r - 1) * 3.8
        for an, el, dx, dy, dz in (
            ("N", "N", 0.0, 0.0, 0.0),
            ("CA", "C", 1.4, 0.0, 0.0),
            ("C", "C", 2.1, 1.2, 0.0),
            ("O", "O", 2.1, 2.4, 0.0),
            ("CB", "C", 1.4, -1.2, 0.8),
        ):
            lines.append(f"ATOM {aid} {el} {an} ALA A {r} A {r} {x0 + dx:.3f} {dy:.3f} {-10.0 + dz:.3f} 1")
            aid += 1
    for idx, aa1 in enumerate(binder_seq, start=1):
        rn = aa1_to_3[aa1]
        x0 = 20.0 + (idx - 1) * 3.8
        for an, el, dx, dy, dz in (
            ("N", "N", 0.0, 0.0, 0.0),
            ("CA", "C", 1.4, 0.0, 0.0),
            ("C", "C", 2.1, 1.2, 0.0),
            ("O", "O", 2.1, 2.4, 0.0),
        ):
            lines.append(f"ATOM {aid} {el} {an} {rn} B {idx} B {idx} {x0 + dx:.3f} {dy:.3f} {-6.4 + dz:.3f} 1")
            aid += 1
    for el, an, x, y, z in (
        ("C", "C1", -2.8, -1.2, 0.0), ("C", "C2", -2.2, -1.2, 0.7), ("C", "C3", -1.42, 0.0, 0.0),
        ("C", "C4", -2.2, 1.2, -0.7), ("C", "C5", -3.5, 0.7, -0.7), ("O", "O5", -3.5, -0.6, -0.7),
        ("O", "O3", 0.0, 0.0, 0.0),
    ):
        lines.append(f"HETATM {aid} {el} {an} GAL C 1 C 1 {x:.3f} {y:.3f} {z:.3f} 1")
        aid += 1
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _probe_flock_is_held(lock_path: Path) -> bool:
    """Return True iff another handle currently holds an exclusive flock on `lock_path`."""
    with lock_path.open("a+", encoding="utf-8") as fh:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return False


def test_gpu_lock_released_before_parallel_rosetta_and_native_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify (1) W11-49 RFD4 native primary + MPNN fallback, (2) lock released BEFORE Rosetta, (3) --rosetta-workers."""
    assert t4b.should_run_ligandmpnn_for_rfd4_bb(native_hygiene_ok=True, also_run_ligandmpnn=False, fallback_on_hygiene_fail=True) is False
    assert t4b.should_run_ligandmpnn_for_rfd4_bb(native_hygiene_ok=True, also_run_ligandmpnn=True, fallback_on_hygiene_fail=True) is True
    assert t4b.should_run_ligandmpnn_for_rfd4_bb(native_hygiene_ok=False, also_run_ligandmpnn=False, fallback_on_hygiene_fail=True) is True
    assert t4b.should_run_ligandmpnn_for_rfd4_bb(native_hygiene_ok=False, also_run_ligandmpnn=False, fallback_on_hygiene_fail=False) is False

    clean_seq = "AEKLQSTVWYAEKLQSTVWY"
    cys_seq = "CEKLQSTVWYAEKLQSTVWY"

    def _run_mocked_pipeline(
        *,
        sub_name: str,
        rfd4_seq: str,
        emit_rosetta_pdb: bool,
        rosetta_workers: int,
        also_run_mpnn: bool = False,
    ) -> tuple[dict, dict[str, int], list[bool], list[bool], list[int]]:
        run_dir = tmp_path / sub_name
        lock_path = tmp_path / f"{sub_name}_wave12_gpu.lock"
        raw_cif = tmp_path / f"{sub_name}_raw.cif"
        _write_clean_pdb_or_cif_like_complex(raw_cif, binder_seq=clean_seq)

        monkeypatch.setattr(
            t4b,
            "prepare_scaffold_raw_complex_cif",
            lambda sid, out_dir, full_bare_cif=None: {
                "scaffold_id": sid,
                "source_label": "comp1/mock",
                "fold_class": "alpha",
                "anchored_to_sushi45": True,
                "raw_complex_cif": str(raw_cif),
                "pocket_loop_resids": [1, 2, 3],
                "fixed_binder_resids": [4, 5, 6],
                "sushi_anchor_resids": [4, 5],
            },
        )
        monkeypatch.setattr(
            t4b,
            "author_and_validate_partial_diff_cif",
            lambda **kw: (kw["out_annotated_cif"].parent.mkdir(parents=True, exist_ok=True), kw["out_annotated_cif"].write_text("data_ann\n", encoding="utf-8")) and {"checker": {"clean_pass": True}},
        )
        monkeypatch.setattr(
            t4b,
            "measure_partial_diff_drift",
            lambda *a, **kw: {"pocket_ca_rmsd_A": 0.9, "fixed_ca_rmsd_A": 0.2},
        )
        monkeypatch.setattr(
            t4b.structure,
            "load_full_bare_steric_map",
            lambda *a, **kw: None,
        )
        monkeypatch.setattr(
            t4b,
            "emit_colab_l4_bundle",
            lambda rows, **kw: {"bundle_dir": str(kw["run_dir"] / "colab_l4"), "n_selected_designs": 0, "n_colab_jsons": 0},
        )

        # Spy on ThreadPoolExecutor max_workers & track parallel Rosetta concurrency
        observed_max_workers: list[int] = []
        orig_tpe = concurrent.futures.ThreadPoolExecutor

        class SpyTPE(orig_tpe):
            def __init__(self, max_workers=None, *a, **kw):
                observed_max_workers.append(int(max_workers))
                super().__init__(max_workers=max_workers, *a, **kw)

        monkeypatch.setattr(t4b, "ThreadPoolExecutor", SpyTPE)

        counts = {"rfd4": 0, "mpnn": 0, "rosetta": 0}
        ros_counter_lock = threading.Lock()
        lock_during_gpu: list[bool] = []
        lock_during_rosetta: list[bool] = []
        ros_barrier = threading.Barrier(2, timeout=3.0) if (emit_rosetta_pdb and rosetta_workers >= 2) else None

        def fake_run_cmd(cmd, *, cwd=None, env=None, log_path=None):
            cmd_str = " ".join(str(x) for x in cmd)
            if "rfd4" in cmd_str or "partial_trajectory_fraction_steps" in cmd_str:
                counts["rfd4"] += 1
                lock_during_gpu.append(_probe_flock_is_held(lock_path))
                out_dir_arg = next(str(x).split("=", 1)[1] for x in cmd if "out_dir=" in str(x))
                samp_dir = Path(out_dir_arg) / "inference_samples"
                samp_dir.mkdir(parents=True, exist_ok=True)
                n_bbs = 4 if rosetta_workers >= 2 and emit_rosetta_pdb else 1
                for bi in range(1, n_bbs + 1):
                    _write_clean_pdb_or_cif_like_complex(samp_dir / f"bb_{bi:03d}_generated.cif", binder_seq=rfd4_seq)
            elif "ligandmpnn" in cmd_str or "--omit_AA" in cmd_str:
                counts["mpnn"] += 1
                lock_during_gpu.append(_probe_flock_is_held(lock_path))
                out_folder = Path(cmd[cmd.index("--out_folder") + 1])
                in_stem = Path(cmd[cmd.index("--pdb_path") + 1]).stem
                (out_folder / "seqs").mkdir(parents=True, exist_ok=True)
                (out_folder / "packed").mkdir(parents=True, exist_ok=True)
                (out_folder / "seqs" / f"{in_stem}.fa").write_text(
                    f">{in_stem}, T=0.15\n{'A' * 20}:{rfd4_seq}\n"
                    f">{in_stem}, id=1, T=0.15, overall_confidence=0.51\n{'A' * 20}:{clean_seq}\n",
                    encoding="utf-8",
                )
                pk = out_folder / "packed" / f"{in_stem}_packed_1_1.pdb"
                pk_src = tmp_path / f"{sub_name}_pk_src.cif"
                _write_clean_pdb_or_cif_like_complex(pk_src, binder_seq=clean_seq)
                t4b.worker.write_mpnn_input_pdb(pk_src, pk, include_glycan_hetatm=True, include_ca_hetatm=False)
            elif "-include_sugars" in cmd_str:
                assert env is not None
                assert env.get("CUDA_VISIBLE_DEVICES") == ""
                assert env.get("OMP_NUM_THREADS") == "1"
                with ros_counter_lock:
                    counts["rosetta"] += 1
                    ros_idx = counts["rosetta"]
                    # Critical invariant: wave12_gpu.lock MUST be unlocked BEFORE Rosetta executes!
                    lock_during_rosetta.append(_probe_flock_is_held(lock_path))
                if ros_barrier is not None and ros_idx <= 2:
                    ros_barrier.wait()
                if emit_rosetta_pdb:
                    in_s = Path(cmd[cmd.index("-in:file:s") + 1])
                    out_p = Path(cwd) / f"{in_s.stem}_0001.pdb"
                    out_p.write_text(in_s.read_text(encoding="utf-8"), encoding="utf-8")
            else:
                raise AssertionError(f"Unexpected mocked command: {cmd_str}")

        monkeypatch.setattr(t4b.worker, "run_cmd", fake_run_cmd)

        args = argparse.Namespace(
            scaffolds=["comp029_m02"],
            run_dir=run_dir,
            gpu_lock_path=lock_path,
            n_backbones=4,
            batch_size=4,
            partial_steps=15,
            rosetta_workers=rosetta_workers,
            n_mpnn=2,
            top_k_per_bb=1,
            also_run_ligandmpnn=also_run_mpnn,
            fallback_ligandmpnn_on_hygiene_fail=True,
            seed=20264401,
            force=True,
            allow_unanchored_a2_bsa=False,
            emit_top_if_empty=False,
            rfd4_dir=tmp_path,
            rfd4_py=tmp_path / "py",
            rfd4_gen=tmp_path / "gen.py",
            rfd4_data=tmp_path / "data",
            hf_home=tmp_path / "hf",
            check_script=tmp_path / "check.py",
            inspect_script=tmp_path / "inspect.py",
            mpnn_py=tmp_path / "mpnn_py",
            mpnn_dir=tmp_path / "mpnn_dir",
            lig_mpnn_ckpt=tmp_path / "lig.pt",
            sc_mpnn_ckpt=tmp_path / "sc.pt",
            rosetta_scripts_bin=tmp_path / "ros",
            rosetta_score_bin=tmp_path / "score_missing",
            rosetta_db=tmp_path / "ros_db",
            full_bare_cif=raw_cif,
            full_bare_json=None,
        )
        res = t4b.run_pipeline(args)
        return res, counts, lock_during_gpu, lock_during_rosetta, observed_max_workers

    # Case 1: Clean 0/0/0 RFD4 native sequence -> skips LigandMPNN, runs 4 parallel Rosetta workers AFTER lock release
    res1, c1, lg1, lr1, mw1 = _run_mocked_pipeline(
        sub_name="case1_native", rfd4_seq=clean_seq, emit_rosetta_pdb=True, rosetta_workers=4
    )
    assert c1["rfd4"] == 1
    assert c1["mpnn"] == 0  # W11-49: skipped when native RFD4 sequence is already 0/0/0 clean
    assert c1["rosetta"] == 4
    assert lg1 and all(lg1)  # GPU lock WAS held during GPU phase
    assert lr1 and not any(lr1)  # GPU lock WAS RELEASED BEFORE Rosetta fan-out!
    assert mw1 == [4]
    assert res1["rosetta_workers"] == 4
    assert res1["seq_source_counts"] == {"rfd4_native": 4}
    assert all(d["rosetta_ok"] is True for d in res1["designs"])

    # Case 2: Cys-violating RFD4 native sequence -> triggers LigandMPNN fallback, AND 0 Rosetta PDBs -> rosetta_ok=False
    res2, c2, lg2, lr2, mw2 = _run_mocked_pipeline(
        sub_name="case2_fallback", rfd4_seq=cys_seq, emit_rosetta_pdb=False, rosetta_workers=3
    )
    assert c2["rfd4"] == 1
    assert c2["mpnn"] == 1  # Fallback triggered on Cys failure
    assert c2["rosetta"] == 1
    assert lg2 and all(lg2)
    assert lr2 and not any(lr2)
    assert mw2 == [3]
    assert res2["seq_source_counts"] == {"ligandmpnn_fallback": 1}
    assert res2["n_rosetta_ok"] == 0
    assert res2["designs"][0]["rosetta_ok"] is False
    assert res2["designs"][0]["hard_pass"] is False

    # Case 3: Clean native RFD4 + also_run_ligandmpnn=True -> evaluates BOTH rfd4_native and ligandmpnn head-to-head
    res3, c3, lg3, lr3, mw3 = _run_mocked_pipeline(
        sub_name="case3_both", rfd4_seq=clean_seq, emit_rosetta_pdb=True, rosetta_workers=2, also_run_mpnn=True
    )
    assert c3["rfd4"] == 1 and c3["mpnn"] == 4 and c3["rosetta"] == 8
    assert lg3 and all(lg3)
    assert lr3 and not any(lr3)
    assert mw3 == [2]
    assert res3["seq_source_counts"] == {"rfd4_native": 4, "ligandmpnn": 4}
    assert res3["n_rosetta_ok"] == 8
