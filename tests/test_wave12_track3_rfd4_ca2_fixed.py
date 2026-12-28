"""CPU-only unit tests for Option A Step 2: Fixed RFD4-Proteina v0.0.3 Arm L Single-Ca2+ Pipeline."""
from __future__ import annotations

import argparse
import fcntl
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "glyco_binders" / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "hallucination"))

import prep_wave11_track3_ca2_motif as p3  # noqa: E402
import run_wave12_track3_rfd3_ca2 as t3  # noqa: E402
import run_wave12_track3_rfd4_ca2_fixed as r4f  # noqa: E402
from af3_hall import structure  # noqa: E402


def test_parse_checker_output_clean_vs_forbidden_warnings() -> None:
    clean_out = """
/tmp/armL.cif
  1551 atoms, 15 chain(s)
  WARN  [component_ccd_atoms_missing] 12 sugars missing O1
  WARN  [component_ccd_atom_set_mismatch] 4 segments
  WARN  [ligand_all_single_bonds] 7 saturated pyranose rings
  WARN  [struct_conn_ok] 26 records verified

  0 error(s), 4 warning(s), 0 note(s)
"""
    p_ok = r4f.parse_checker_output(clean_out)
    assert p_ok["clean_pass"] is True
    assert p_ok["n_errors"] == 0 and p_ok["n_notes"] == 0 and p_ok["forbidden_hits"] == []

    for bad_line in (
        "  WARN  [formal_charge_unknown] 1550/1551 atoms unknown",
        "  WARN  [res_id_gap] gap 187 to 197",
        "  WARN  [polymer_atoms_missing] 5 incomplete SER",
        "  note  [metal_no_bonds] 1 metal atom has no bonds",
    ):
        bad_out = bad_line + "\n\n  0 error(s), 1 warning(s), 0 note(s)\n"
        p_bad = r4f.parse_checker_output(bad_out)
        assert p_bad["clean_pass"] is False and len(p_bad["forbidden_hits"]) == 1


def test_rfd4_fixed_raw_prep_author_script_cmd_lock_and_dry_check(tmp_path: Path) -> None:
    # 1) RFD4 generate cmd defaults: N=128, bs=8, thinking_medium, compile_lengths=null, ~metrics + bs<=n_designs cap
    cmd = r4f.build_rfd4_generate_cmd(
        rfd4_gen=r4f.DEFAULT_RFD4_GEN,
        spec_yaml=tmp_path / "spec.yaml",
        out_dir=tmp_path / "out",
    )
    assert "num_replicates=128" in cmd and "batch_size=8" in cmd
    assert "recycle_strategy=thinking_medium" in cmd and "compile_lengths=null" in cmd and "~metrics" in cmd
    cmd_small = r4f.build_rfd4_generate_cmd(
        rfd4_gen=r4f.DEFAULT_RFD4_GEN,
        spec_yaml=tmp_path / "spec.yaml",
        out_dir=tmp_path / "out",
        n_designs=2,
        batch_size=8,
    )
    assert "num_replicates=2" in cmd_small and "batch_size=2" in cmd_small

    # 1b) Hydra/AtomWorks runtime env: DATA_PATH (NOT RFD4_DATA_PATH), ALLOW_BIOTITE_CCD, HF_HOME, WANDB_MODE
    r_env = r4f.build_rfd4_runtime_env(rfd4_data=r4f.DEFAULT_RFD4_DATA, hf_cache=r4f.DEFAULT_HF_CACHE)
    assert r_env["DATA_PATH"] == str(r4f.DEFAULT_RFD4_DATA)
    assert "RFD4_DATA_PATH" not in r_env
    assert r_env["ALLOW_BIOTITE_CCD"] == "True"
    assert r_env["HF_HOME"] == str(r4f.DEFAULT_HF_CACHE.parent)
    assert r_env["HF_HUB_CACHE"] == str(r4f.DEFAULT_HF_CACHE)
    assert r_env["HF_HUB_OFFLINE"] == "1"
    assert r_env["WANDB_MODE"] == "disabled"

    # 2) Exclusive non-blocking fcntl.flock ONLY inside --run (run_track3_rfd4_ca2_fixed_pipeline)
    lock_file = tmp_path / "wave12_gpu.lock"
    with lock_file.open("a+", encoding="utf-8") as holder:
        fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        args_blocked = argparse.Namespace(run_dir=tmp_path / "blocked", gpu_lock_path=lock_file)
        with pytest.raises(RuntimeError, match="already holds exclusive lock"):
            r4f.run_track3_rfd4_ca2_fixed_pipeline(args_blocked)
        fcntl.flock(holder.fileno(), fcntl.LOCK_UN)

    # 3) Isolated Colab L4 bundle invariant (manifest outside colab_l4_af3_bundle/) + ALLOW_BIOTITE_CCD in validator
    src_txt = (REPO_ROOT / "glyco_binders" / "scripts" / "run_wave12_track3_rfd4_ca2_fixed.py").read_text(encoding="utf-8")
    assert '(args.run_dir / "colab_l4_jobs.json")' in src_txt
    assert '(bundle_dir / "colab_l4_jobs.json")' not in src_txt
    assert 'env["ALLOW_BIOTITE_CCD"] = "True"' in src_txt
    assert "RFD4_DATA_PATH" not in src_txt

    # 4) Raw complete Arm L prep + AtomWorks script + local dry-check
    if not (p3.DEFAULT_1AFB_CIF.exists() and t3.DEFAULT_LOCAL_FULL_BARE_CIF.exists()):
        pytest.skip("Local reference CIFs not present")

    raw_prep = r4f.prepare_rfd4_arm_l_raw_complete_cif(
        out_dir=tmp_path / "prep",
        cif_1afb=p3.DEFAULT_1AFB_CIF,
        stage_c0_dir=p3.DEFAULT_STAGE_C0_DIR,
        full_bare_cif=t3.DEFAULT_LOCAL_FULL_BARE_CIF,
    )
    assert raw_prep["winner_gal_after_w11_42"] == "L"
    assert raw_prep["arm_m_rejected_by_w11_42"] is True
    assert raw_prep["arm_l_audit"]["full_bare_min_dist_A"] >= 9.0
    assert raw_prep["mitigated_incomplete_ser_count"] == 0
    assert abs(raw_prep["cis_pro186_omega_deg"]) < 30.0

    # Verify zero incomplete SER on Chain A (every SER has 6 heavy atoms N,CA,C,O,CB,OG!) & intact cis-Pro at slot 3
    cx = structure.load_structure(Path(raw_prep["raw_complete_cif"]), target_chain="A", binder_chain="B")
    for r_idx, rn in enumerate(cx.target.resnames):
        if rn.upper() == "SER":
            atom_names = {cx.target.atom_names[i].strip().upper() for i in cx.target._res_atom_indices[r_idx]}
            assert {"N", "CA", "C", "O", "CB", "OG"}.issubset(atom_names)
    om_b3 = t3.measure_omega_deg_for_resid(cx.binder, 3)
    assert om_b3 is not None and abs(om_b3) < 30.0

    # Authoring script enforces C_CRD (CoordGroup=0), 8 BondType.COORDINATION, C_MCOORD (METAL=1, COORD=8), explicit charges
    a_src = r4f.build_atomworks_author_script(
        raw_complete_cif=Path(raw_prep["raw_complete_cif"]),
        out_annotated_cif=tmp_path / "ann.cif",
    )
    assert "BondType.COORDINATION" in a_src and "MetalCoordEnum.METAL" in a_src and "MetalCoordEnum.COORDINATING" in a_src
    assert 'int((cg_arr == 1).sum()) == 0' in a_src

    # Full local dry-check
    args = argparse.Namespace(
        cif_1afb=p3.DEFAULT_1AFB_CIF,
        stage_c0_dir=p3.DEFAULT_STAGE_C0_DIR,
        full_bare_cif=t3.DEFAULT_LOCAL_FULL_BARE_CIF,
        rfd4_py=r4f.DEFAULT_RFD4_PY,
        rfd4_gen=r4f.DEFAULT_RFD4_GEN,
        check_script=r4f.DEFAULT_CHECK_SCRIPT,
        inspect_script=r4f.DEFAULT_INSPECT_SCRIPT,
        mpnn_py=t3.DEFAULT_MPNN_PY,
        mpnn_dir=t3.DEFAULT_MPNN_DIR,
        lig_mpnn_ckpt=t3.DEFAULT_LIG_MPNN_CKPT,
        lig_mpnn_sc_ckpt=t3.DEFAULT_LIG_MPNN_SC_CKPT,
        gpu_lock_path=t3.DEFAULT_GPU_LOCK_PATH,
        n_designs=128,
        batch_size=8,
        seed=20264301,
    )
    rep = r4f.run_dry_check(args)
    assert rep["status"] == "WAVE12_TRACK3_RFD4_CA2_FIXED_DRY_CHECK_PASS"
    assert rep["default_n_designs"] == 128 and rep["default_batch_size"] == 8
    assert rep["mitigated_incomplete_ser_count"] == 0


def test_rfd4_native_codesign_candidate_extraction_and_pipeline_wiring(tmp_path: Path) -> None:
    """Verify RFD4-Proteina native co-designed Chain B extraction (0 Cys / 0 sequon + intact cis-Pro) & pipeline resume wiring."""
    def _write_rfd4_cif(path: Path, *, resnames_b: list[str], cis_pro: bool = True) -> None:
        pro_ca_y = 0.0 if cis_pro else 3.0
        lines = [
            "data_rfd4_native",
            "loop_",
            "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol", "_atom_site.label_atom_id",
            "_atom_site.label_comp_id", "_atom_site.auth_asym_id", "_atom_site.auth_seq_id",
            "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z", "_atom_site.pdbx_PDB_model_num",
            "ATOM 1 C CA ALA A 1 30.000 0.000 0.000 1",
        ]
        aid = 2
        for idx, rn in enumerate(resnames_b, start=1):
            if idx == 1:
                lines.append(f"ATOM {aid} C CA {rn} B {idx} 10.000 0.000 0.000 1"); aid += 1
                lines.append(f"ATOM {aid} C C  {rn} B {idx} 10.000 1.500 0.000 1"); aid += 1
            elif idx == 2:
                lines.append(f"ATOM {aid} N N  {rn} B {idx} 11.500 1.500 0.000 1"); aid += 1
                lines.append(f"ATOM {aid} C CA {rn} B {idx} 11.500 {pro_ca_y:.3f} 0.000 1"); aid += 1
            else:
                lines.append(f"ATOM {aid} C CA {rn} B {idx} {12.0 + 3.8 * idx:.3f} 0.000 0.000 1"); aid += 1
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 1) Clean native RFD4 co-designed sequence (0 Cys, 0 sequon, 0 extra Pro, intact cis-Pro at pos 2)
    c_clean = tmp_path / "rfd4_clean.cif"
    _write_rfd4_cif(c_clean, resnames_b=["GLN", "PRO", "ASP", "GLU", "ALA", "LYS"], cis_pro=True)
    cand = r4f.extract_rfd4_native_codesign_candidate(c_clean, cis_pro_pos_1based=2)
    assert cand is not None
    assert cand["seq_source"] == "rfd4_native"
    assert cand["sequence"] == "QPDEAK"
    assert cand["native_strict_0_extra_pro_ok"] is True
    assert cand["native_extra_pro_positions"] == []
    assert abs(cand["native_cis_pro_omega_deg"]) < 1.0

    # 2) Native sequence with an extra trans-Pro (0 Cys / 0 sequon + intact cis-Pro) is still extracted & flagged transparently
    c_xpro = tmp_path / "rfd4_xpro.cif"
    _write_rfd4_cif(c_xpro, resnames_b=["GLN", "PRO", "ASP", "GLU", "PRO", "LYS"], cis_pro=True)
    cand_x = r4f.extract_rfd4_native_codesign_candidate(c_xpro, cis_pro_pos_1based=2)
    assert cand_x is not None and cand_x["seq_source"] == "rfd4_native"
    assert cand_x["native_strict_0_extra_pro_ok"] is False and cand_x["native_extra_pro_positions"] == [5]

    # 3) Native sequences with Cys, N-X-S/T sequon, or broken trans-Pro MUST be rejected (None)
    c_cys = tmp_path / "rfd4_cys.cif"
    _write_rfd4_cif(c_cys, resnames_b=["GLN", "PRO", "CYS", "GLU", "ALA", "LYS"], cis_pro=True)
    assert r4f.extract_rfd4_native_codesign_candidate(c_cys, cis_pro_pos_1based=2) is None

    c_seq = tmp_path / "rfd4_seq.cif"
    _write_rfd4_cif(c_seq, resnames_b=["GLN", "PRO", "ASN", "ALA", "THR", "LYS"], cis_pro=True)
    assert r4f.extract_rfd4_native_codesign_candidate(c_seq, cis_pro_pos_1based=2) is None

    c_trans = tmp_path / "rfd4_trans.cif"
    _write_rfd4_cif(c_trans, resnames_b=["GLN", "PRO", "ASP", "GLU", "ALA", "LYS"], cis_pro=False)
    assert r4f.extract_rfd4_native_codesign_candidate(c_trans, cis_pro_pos_1based=2) is None

    # 4) W11-49 RFD4 Native Co-Design First policy: skip LigandMPNN when strict native_ok==True & also_run=False;
    # trigger fallback on Cys/sequon fail OR when native has extra trans-Pro (native_strict_0_extra_pro_ok=False)!
    native_ok_clean = bool(cand is not None and cand.get("native_strict_0_extra_pro_ok", False))
    native_ok_xpro = bool(cand_x is not None and cand_x.get("native_strict_0_extra_pro_ok", False))
    assert native_ok_clean is True and native_ok_xpro is False
    assert r4f.should_run_ligandmpnn_for_rfd4_bb(native_ok=native_ok_clean, also_run_ligandmpnn=False, fallback_on_hygiene_fail=True) is False
    assert r4f.should_run_ligandmpnn_for_rfd4_bb(native_ok=native_ok_xpro, also_run_ligandmpnn=False, fallback_on_hygiene_fail=True) is True
    assert r4f.should_run_ligandmpnn_for_rfd4_bb(native_ok=(r4f.extract_rfd4_native_codesign_candidate(c_cys, cis_pro_pos_1based=2) is not None), also_run_ligandmpnn=False, fallback_on_hygiene_fail=True) is True
    assert r4f.should_run_ligandmpnn_for_rfd4_bb(native_ok=(r4f.extract_rfd4_native_codesign_candidate(c_seq, cis_pro_pos_1based=2) is not None), also_run_ligandmpnn=False, fallback_on_hygiene_fail=True) is True
    assert r4f.should_run_ligandmpnn_for_rfd4_bb(native_ok=False, also_run_ligandmpnn=False, fallback_on_hygiene_fail=False) is False
    assert r4f.should_run_ligandmpnn_for_rfd4_bb(native_ok=True, also_run_ligandmpnn=True, fallback_on_hygiene_fail=False) is True

    # 5) Verify pipeline wires strict native_ok gate, native_trans_pro_only_pass, CLI flags, LigandMPNN resume skip, and pre-Rosetta FullBare filter
    src_txt = (REPO_ROOT / "glyco_binders" / "scripts" / "run_wave12_track3_rfd4_ca2_fixed.py").read_text(encoding="utf-8")
    src_txt_t3 = (REPO_ROOT / "glyco_binders" / "scripts" / "run_wave12_track3_rfd3_ca2.py").read_text(encoding="utf-8")
    assert '"rfd4_native"' in src_txt and '"ligandmpnn"' in src_txt
    assert 'native_cand.get("native_strict_0_extra_pro_ok", False)' in src_txt
    assert '"native_trans_pro_only_pass"' in src_txt_t3
    assert "--also-run-ligandmpnn" in src_txt and "--fallback-ligandmpnn-on-hygiene-fail" in src_txt
    assert '"seq_source_counts"' in src_txt
    assert "t3.should_skip_ligandmpnn" in src_txt
    assert "t3.compute_pre_rosetta_full_bare_bb_clashes" in src_txt
    assert "--rosetta-workers" in src_txt
    assert src_txt.index("gpu_lock.release()") < src_txt.index("t3.run_parallel_rosetta_relax_and_score(")


def test_rfd4_gpu_lock_released_before_parallel_rosetta(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify RFD4 holds wave12_gpu.lock during RFD4 GPU generation and releases it BEFORE parallel Rosetta FastRelax."""
    src_cif = tmp_path / "rfd4_bb0.cif"
    src_cif.write_text(
        "\n".join(
            [
                "data_rfd4_lock_test",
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
        )
        + "\n",
        encoding="utf-8",
    )

    def _probe_lock_is_free(lp: Path) -> bool:
        with lp.open("a+", encoding="utf-8") as fh:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                return True
            except BlockingIOError:
                return False

    run_dir = tmp_path / "run_rfd4"
    lock_file = tmp_path / "rfd4_gpu.lock"
    stage_lock_free: dict[str, bool] = {}

    monkeypatch.setattr(r4f.structure, "load_full_bare_steric_map", lambda *a, **kw: None)
    monkeypatch.setattr(r4f, "prepare_rfd4_arm_l_raw_complete_cif", lambda **kw: {"raw_complete_cif": str(src_cif)})
    monkeypatch.setattr(r4f, "author_and_validate_rfd4_arm_l_cif", lambda **kw: {"checker": {"clean_pass": True}})
    monkeypatch.setattr(r4f.t3, "prepare_arm_l_inputs_and_pivot3a_ctl", lambda **kw: {"pivot3a_af3_jsons_colab_l4": {}})
    monkeypatch.setattr(r4f.fv, "_load_full994_seq_and_msa", lambda *a, **kw: ("A" * 994, ("", "", []), None))

    def _mock_cmd(cmd: list[str], **kw) -> None:
        if cmd[0] == "/bin/rfd4_gen":
            stage_lock_free["rfd4"] = _probe_lock_is_free(lock_file)
            inf = run_dir / "rfd4_out" / "inference_samples"
            inf.mkdir(parents=True, exist_ok=True)
            (inf / "bb0_generated.cif").write_text(src_cif.read_text(encoding="utf-8"), encoding="utf-8")
        elif cmd[0] == "/bin/rosetta_relax":
            stage_lock_free["rosetta"] = _probe_lock_is_free(lock_file)
            out_dir = Path(cmd[cmd.index("-out:path:all") + 1])
            in_pdb = Path(cmd[cmd.index("-in:file:s") + 1])
            (out_dir / f"{out_dir.name}_0001.pdb").write_text(in_pdb.read_text(encoding="utf-8"), encoding="utf-8")
        else:
            raise AssertionError(f"Unexpected cmd (LigandMPNN should be skipped for strict native RFD4!): {cmd}")

    monkeypatch.setattr(r4f.worker, "run_cmd", _mock_cmd)
    args = argparse.Namespace(
        run_dir=run_dir,
        gpu_lock_path=lock_file,
        force=False,
        full_bare_cif=src_cif,
        full_bare_json=tmp_path / "no.json",
        cif_1afb=src_cif,
        stage_c0_dir=tmp_path,
        rfd4_dir=tmp_path,
        rfd4_py=Path("/bin/python3"),
        rfd4_gen=Path("/bin/rfd4_gen"),
        rfd4_data=tmp_path,
        hf_cache=tmp_path / "hub",
        check_script=tmp_path / "chk.py",
        inspect_script=tmp_path / "ins.py",
        mpnn_py=Path("/bin/mpnn"),
        mpnn_dir=tmp_path,
        lig_mpnn_ckpt=tmp_path / "l.pt",
        lig_mpnn_sc_ckpt=tmp_path / "sc.pt",
        rosetta_relax_bin=Path("/bin/rosetta_relax"),
        rosetta_db=tmp_path,
        rosetta_workers=32,
        skip_rosetta_relax=False,
        n_designs=1,
        batch_size=1,
        n_mpnn=1,
        top_k_per_bb=1,
        also_run_ligandmpnn=False,
        fallback_ligandmpnn_on_hygiene_fail=True,
        seed=1,
    )
    summ = r4f.run_track3_rfd4_ca2_fixed_pipeline(args)
    assert stage_lock_free["rfd4"] is False    # Lock HELD during GPU RFD4!
    assert stage_lock_free["rosetta"] is True  # Lock RELEASED BEFORE CPU Rosetta!
    assert summ["rosetta_workers"] == 32
    assert summ["skip_rosetta_relax"] is False
    assert summ["seq_source_counts"] == {"rfd4_native": 1, "ligandmpnn": 0, "ligandmpnn_hygiene_fallback": 0}
    assert "native_trans_pro_only_pass" in summ["designs"][0]
    assert _probe_lock_is_free(lock_file) is True

    # W11-51 default --skip-rosetta-relax=True on RFD4: skips Rosetta completely (`rosetta_relaxed=False`, relaxed_pdb==native CIF)!
    def _mock_no_rosetta(cmd: list[str], **kw) -> None:
        raise AssertionError(f"Neither RFD4 (resumed) nor Rosetta (skipped) should run: {cmd}")

    monkeypatch.setattr(r4f.worker, "run_cmd", _mock_no_rosetta)
    args_skip = argparse.Namespace(**{**vars(args), "skip_rosetta_relax": True})
    summ_skip = r4f.run_track3_rfd4_ca2_fixed_pipeline(args_skip)
    assert summ_skip["skip_rosetta_relax"] is True
    assert summ_skip["designs"][0]["rosetta_relaxed"] is False
    assert summ_skip["designs"][0]["relaxed_pdb"].endswith("bb0_generated.cif")
