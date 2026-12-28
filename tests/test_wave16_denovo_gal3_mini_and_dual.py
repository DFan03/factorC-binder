"""CPU-only unit tests for Wave 16 Chemistry-Seeded De Novo + Fixed-Motif Polymer Pipeline (RFD4-Proteina ONLY)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
GLYCO_SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
for _p in (str(HALL_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import structure  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402


def _write_synthetic_s36_apo_cif(
    out_cif: Path,
    *,
    prefix_len: int = 0,
    suffix_len: int = 38,
    gal3_mutant: str = "N174A",
    perturbation_A: float = 0.0,
) -> tuple[str, list[int]]:
    """Build deterministic full-atom synthetic `apo` CIF containing exact `1KJL S3-S6` + `0/0/0` de novo helices."""
    motif = w16.extract_1kjl_s3_s6_and_gal(pdb_1kjl=w16.DEFAULT_1KJL_PDB, gal3_mutant=gal3_mutant, include_leaving_o1=False)
    lines: list[str] = [
        f"data_{out_cif.stem}",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.pdbx_formal_charge",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    helix_pattern = "EELKKALEEAKKLLEEGSD"
    atom_id = 1
    seq_chars: list[str] = []

    def _place_atom(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, bond: float, angle_deg: float, dihed_deg: float) -> np.ndarray:
        bc = p3 - p2
        bc = bc / np.linalg.norm(bc)
        n = np.cross(p2 - p1, bc)
        n = n / np.linalg.norm(n)
        m = np.cross(n, bc)
        th = np.deg2rad(180.0 - angle_deg)
        ph = np.deg2rad(dihed_deg)
        return p3 + bond * (np.cos(th) * bc + np.sin(th) * (np.cos(ph) * m + np.sin(ph) * n))

    def _emit_helix_block(start_seq_num: int, count: int, origin: np.ndarray) -> int:
        nonlocal atom_id
        if count <= 0:
            return start_seq_num
        # Seed residue 0 backbone in local frame, then build idealized alpha helix (phi=-60, psi=-45, omega=180)
        p_n = origin + np.array([0.0, 0.0, 0.0])
        p_ca = origin + np.array([1.458, 0.0, 0.0])
        p_c = _place_atom(p_n - np.array([0.5, 1.2, 0.0]), p_n, p_ca, 1.525, 111.0, -60.0)
        seq_num_cur = start_seq_num
        for k in range(count):
            if k > 0:
                p_n = _place_atom(p_n, p_ca, p_c, 1.329, 116.2, -45.0)
                p_ca = _place_atom(p_ca, p_c, p_n, 1.458, 121.7, 180.0)
                p_c = _place_atom(p_c, p_n, p_ca, 1.525, 111.0, -60.0)
            p_o = _place_atom(p_n, p_ca, p_c, 1.231, 120.8, 135.0)
            aa1 = helix_pattern[k % len(helix_pattern)]
            comp = w16.AA1_TO_3[aa1]
            for an, el, pt in (("N", "N", p_n), ("CA", "C", p_ca), ("C", "C", p_c), ("O", "O", p_o)):
                lines.append(
                    f"ATOM {atom_id} {el} {an} . {comp} A 1 {seq_num_cur} ? "
                    f"{pt[0]:.3f} {pt[1]:.3f} {pt[2]:.3f} 1.00 90.00 0 {seq_num_cur} {comp} A 1"
                )
                atom_id += 1
            seq_chars.append(aa1)
            seq_num_cur += 1
        return seq_num_cur

    seq_num = _emit_helix_block(1, prefix_len, np.array([-40.0, 0.0, -25.0]))

    s36_rids: list[int] = []
    rng = np.random.default_rng(202616)
    for r_i, (_old_r, comp, atoms) in enumerate(motif["residues"]):
        for el, an, xyz in atoms:
            pt = np.asarray(xyz, dtype=np.float64)
            if perturbation_A > 0.0 and (r_i + 1) in w16.GAL3_S3_S6_POCKET_1BASED and an not in ("N", "CA", "C", "O"):
                pt = pt + rng.normal(scale=perturbation_A, size=3)
            lines.append(
                f"ATOM {atom_id} {el} {an} . {comp} A 1 {seq_num} ? "
                f"{pt[0]:.3f} {pt[1]:.3f} {pt[2]:.3f} 1.00 91.50 0 {seq_num} {comp} A 1"
            )
            atom_id += 1
        seq_chars.append(w16.AA3_TO_1[comp])
        s36_rids.append(seq_num)
        seq_num += 1

    seq_num = _emit_helix_block(seq_num, suffix_len, np.array([30.0, 0.0, -25.0]))

    lines.append("#")
    out_cif.parent.mkdir(parents=True, exist_ok=True)
    out_cif.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "".join(seq_chars), s36_rids


def test_1kjl_s3_s6_extraction_and_hygiene() -> None:
    """Verify `1KJL S3–S6` (`145–187`, `43 aa`, `C173S`) supports `N174A` & `WT`, `0` Cys, `0` cis-Pro, `0` sequon, `12`-atom `GAL`."""
    m_n174a = w16.extract_1kjl_s3_s6_and_gal(pdb_1kjl=w16.DEFAULT_1KJL_PDB, gal3_mutant="N174A", include_leaving_o1=True)
    m_wt = w16.extract_1kjl_s3_s6_and_gal(pdb_1kjl=w16.DEFAULT_1KJL_PDB, gal3_mutant="WT", include_leaving_o1=True)

    assert len(m_n174a["sequence"]) == 43
    assert len(m_wt["sequence"]) == 43
    assert m_n174a["sequence"] == w16.GAL3_S3_S6_N174A_SEQ
    assert m_wt["sequence"] == w16.GAL3_S3_S6_WT_C173S_SEQ
    assert m_n174a["n_metals"] == 0 and m_n174a["n_cis_pro"] == 0
    assert abs(m_n174a["p161_omega_deg"]) > 150.0
    assert m_n174a["hygiene"]["n_cys"] == 0
    assert m_n174a["hygiene"]["n_pro_de_novo"] == 0
    assert m_n174a["hygiene"]["n_sequons"] == 0
    assert len(m_n174a["gal_atoms"]) == 12
    assert {an for _, an, _ in m_n174a["gal_atoms"]} == {"C1", "C2", "C3", "C4", "C5", "C6", "O1", "O2", "O3", "O4", "O5", "O6"}

    # Verify SER173 has complete 6 heavy atoms including OG and N174A ALA has 5 heavy atoms
    ser173_atoms = {an for _, an, _ in m_n174a["residues"][173 - 145][2]}
    ala174_atoms = {an for _, an, _ in m_n174a["residues"][174 - 145][2]}
    assert ser173_atoms == {"N", "CA", "C", "O", "CB", "OG"}
    assert ala174_atoms == {"N", "CA", "C", "O", "CB"}

    with pytest.raises(ValueError, match="Unsupported Wave 16 S3-S6 variant"):
        w16.extract_1kjl_s3_s6_and_gal(gal3_mutant="R144S")


def test_wave16_sequence_hygiene_rejects_cys_denovo_pro_and_sequon() -> None:
    """Enforce `0 Cys / 0 de novo Pro / 0 N-X-S/T` while allowing pinned native trans-Pro `P161`."""
    seq_ok = "EELKKALEEAKKLLEE" + w16.GAL3_S3_S6_N174A_SEQ + "EELKKALEEAKKLLEE"
    s36_idx0 = seq_ok.index(w16.GAL3_S3_S6_N174A_SEQ)
    nat_pro = (s36_idx0 + w16.GAL3_S3_S6_NATIVE_PRO_1BASED,)
    assert w16.check_wave16_sequence_hygiene(seq_ok, native_pro_positions_1based=nat_pro)["hygiene_ok"]

    # De novo Pro outside S3-S6 fails
    seq_bad_pro = "PELKKALEEAKKLLEE" + w16.GAL3_S3_S6_N174A_SEQ + "EELKKALEEAKKLLEE"
    rep_pro = w16.check_wave16_sequence_hygiene(seq_bad_pro, native_pro_positions_1based=nat_pro)
    assert not rep_pro["hygiene_ok"] and rep_pro["n_pro_de_novo"] == 1

    # Any Cys fails
    seq_bad_cys = "CELKKALEEAKKLLEE" + w16.GAL3_S3_S6_N174A_SEQ + "EELKKALEEAKKLLEE"
    rep_cys = w16.check_wave16_sequence_hygiene(seq_bad_cys, native_pro_positions_1based=nat_pro)
    assert not rep_cys["hygiene_ok"] and rep_cys["n_cys"] == 1

    # Any N-X-S/T sequon fails
    seq_bad_seq = "NNTSKALEEAKKLLEE" + w16.GAL3_S3_S6_N174A_SEQ + "EELKKALEEAKKLLEE"
    rep_seq = w16.check_wave16_sequence_hygiene(seq_bad_seq, native_pro_positions_1based=nat_pro)
    assert not rep_seq["hygiene_ok"] and rep_seq["n_sequons"] == 1


def test_prepare_all_wave16_rfd4_inputs_and_author_script_invariants(tmp_path: Path) -> None:
    """Verify all 3 tracks emit valid raw CIFs, AtomWorks authoring scripts (`C_CRD`, `C_CRDGRP=0`, `C_HOT` polar-only), and ZERO `RFD3`."""
    mf = w16.prepare_all_wave16_rfd4_inputs(out_dir=tmp_path)
    assert mf["rfd3_banned"] is True
    assert mf["blank_start_af3h_banned"] is True
    recipes = mf["recipes"]
    assert "16a_cterm_n174a" in recipes
    assert "16a_cterm_wt" in recipes
    assert "16a_split_nc_n174a" in recipes
    assert "16a_split_nc_wt" in recipes
    assert "16b_cterm_n174a" in recipes
    assert "16b_split_nc_n174a" in recipes
    assert "16c_bridge_seed104" in recipes
    assert "16c_heterodimer_seed104" in recipes

    # Track 16-B polar Sushi 4 hotspot checks (0 hydrophobic, 0 >= 670, 0 N599)
    b_rec = recipes["16b_cterm_n174a"]
    assert all(549 <= r <= 632 and r != 599 and r < 670 for r in b_rec["hotspots_mature"])
    aw_16b = Path(b_rec["author_script"]).read_text(encoding="utf-8")
    assert "C_CRD.set_annotation_from_ground_truth" in aw_16b
    assert "C_CRDGRP.set_annotation" in aw_16b
    assert "Sushi 5 >= 670 hotspot leaked" in aw_16b
    assert "Hydrophobic Sushi 4 hotspot forbidden" in aw_16b
    assert "C_SEQ_PROB_" in aw_16b or "SEQUENCE_PROBABILITY_CONDITION_BY_TOKEN" in aw_16b

    # Verify Track 16-A has 0 metal/CA and 0 Sushi4, Track 16-B/C have W11-58 0 broken glycan bonds
    raw_16a = Path(recipes["16a_cterm_n174a"]["raw_cif"]).read_text(encoding="utf-8")
    assert "GAL" in raw_16a
    assert " . CA " not in raw_16a and " CA CA " not in raw_16a
    assert b_rec["raw_meta"]["glycan_check"]["n_broken_glycan_bonds"] == 0
    assert recipes["16c_bridge_seed104"]["raw_meta"]["glycan_check"]["n_broken_glycan_bonds"] == 0
    assert recipes["16c_heterodimer_seed104"]["raw_meta"]["glycan_check"]["n_broken_glycan_bonds"] == 0
    assert "rfd3" not in Path(b_rec["spec_yaml"]).read_text(encoding="utf-8").lower()


def test_parse_checker_output_and_mocked_validator(tmp_path: Path) -> None:
    """Verify checker parser rejects forbidden errors/warnings and passes clean informational outputs."""
    clean_16b = (
        "/tmp/ann_16b.cif\n"
        "  5800 atoms, 15 chain(s)\n"
        "  WARN  [component_ccd_atoms_missing] 12 non-polymer component(s)...\n"
        "  WARN  [component_ccd_atom_set_mismatch] Could not compare 1 component(s): B/45-7044.\n"
        "  WARN  [ligand_all_single_bonds] 7 non-polymer residue(s)...\n"
        "  WARN  [struct_conn_ok] _struct_conn present with 26 record(s)\n"
        "\n  0 error(s), 4 warning(s), 0 note(s)\n"
    )
    p_ok = w16.parse_wave16_checker_output(clean_16b, has_covalent_links=True)
    assert p_ok["clean_pass"] is True
    assert p_ok["forbidden_hits"] == []

    bad_out = (
        "/tmp/ann_bad.cif\n"
        "  WARN  [formal_charge_unknown] 10/100 atoms...\n"
        "  WARN  [res_id_gap] gap...\n"
        "\n  0 error(s), 2 warning(s), 0 note(s)\n"
    )
    p_bad = w16.parse_wave16_checker_output(bad_out, has_covalent_links=True)
    assert p_bad["clean_pass"] is False
    assert p_bad["forbidden_hits"] == ["formal_charge_unknown", "res_id_gap"]

    # Track 16-A must fail if GAL lost O1 (component_ccd_atoms_missing)
    bad_16a = "  WARN  [component_ccd_atoms_missing] G/GAL1 (+1)\n  0 error(s), 1 warning(s), 0 note(s)\n"
    assert w16.parse_wave16_checker_output(bad_16a, has_covalent_links=False)["clean_pass"] is False

    # Mocked runner with exact kwargs (NO **kwargs!)
    fake_py = tmp_path / "python"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    recipes = w16.prepare_track16a_recipes(out_dir=tmp_path, variants=("N174A",))
    one_rec = {"16a_cterm_n174a": recipes["16a_cterm_n174a"]}
    calls: list[list[str]] = []

    def fake_runner(
        cmd: list[str],
        *,
        env: dict[str, str] | None = None,
        text: bool = True,
        capture_output: bool = True,
        cwd: str | None = None,
    ) -> SimpleNamespace:
        calls.append(list(cmd))
        if any("author_" in str(x) for x in cmd):
            Path(one_rec["16a_cterm_n174a"]["annotated_cif"]).write_text("data_test\n", encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout='ATOMWORKS_W16_JSON={"total_atoms": 360}\n', stderr="")
        if any("check_annotated_cif.py" in str(x) for x in cmd):
            return SimpleNamespace(
                returncode=0,
                stdout="  WARN  [component_ccd_atom_set_mismatch] ...\n  WARN  [ligand_all_single_bonds] ...\n  WARN  [struct_conn_absent] ...\n\n  0 error(s), 3 warning(s), 0 note(s)\n",
                stderr="",
            )
        return SimpleNamespace(returncode=0, stdout="DATALOADER_OK 82\n", stderr="")

    rep = w16.author_and_validate_wave16_rfd4_cifs(
        one_rec, rfd4_py=fake_py, verify_dataloader=True, runner=fake_runner
    )
    assert rep["16a_cterm_n174a"]["checker"]["clean_pass"] is True
    assert rep["16a_cterm_n174a"]["dataloader_ok"] is True
    assert len(calls) == 4


def test_stage0_apo_preorganization_gate_and_homodimer(tmp_path: Path) -> None:
    """Exercise real `compute_pocket_heavy_atom_rmsd_vs_1kjl` and `evaluate_wave16_stage0_apo` on synthetic CIFs."""
    clean_cif = tmp_path / "mini_clean_apo.cif"
    seq_ok, _ = _write_synthetic_s36_apo_cif(clean_cif, prefix_len=0, suffix_len=38, gal3_mutant="N174A", perturbation_A=0.0)
    assert len(seq_ok) == 81

    # Passing apo + passing 2x homodimer
    dim_cif = tmp_path / "mini_dimer.cif"
    dim_cif.write_text(clean_cif.read_text(encoding="utf-8"), encoding="utf-8")
    ev_pass = w16.evaluate_wave16_stage0_apo(
        cand_id="w16_16a_001",
        sequence=seq_ok,
        apo_cif=clean_cif,
        apo_summary_json={"ptm": 0.78},
        apo_confidences_json={"atom_plddts": [88.5] * 20},
        homodimer_cif=dim_cif,
        homodimer_summary_json={"iptm": 0.08, "chain_pair_iptm": [[0.8, 0.09], [0.09, 0.8]]},
        gal3_mutant="N174A",
    )
    assert ev_pass["pocket_heavy_atom_rmsd_A"] <= 0.05
    assert ev_pass["stage0_pass"] is True

    # Failing size-calibrated small-domain (<90 aa) pTM (<0.65) or pLDDT (<82)
    ev_low = w16.evaluate_wave16_stage0_apo(
        cand_id="w16_16a_low",
        sequence=seq_ok,
        apo_cif=clean_cif,
        apo_summary_json={"ptm": 0.60},
        apo_confidences_json={"atom_plddts": [79.0] * 20},
        gal3_mutant="N174A",
    )
    assert ev_low["ptm_ok"] is False and ev_low["plddt_ok"] is False and ev_low["stage0_pass"] is False

    # Larger domain (>=90 aa) requires stricter pTM >= 0.70 and pLDDT >= 84
    large_cif = tmp_path / "large_clean_apo.cif"
    seq_large, _ = _write_synthetic_s36_apo_cif(large_cif, prefix_len=0, suffix_len=52, gal3_mutant="N174A")
    assert len(seq_large) == 95
    ev_large_fail = w16.evaluate_wave16_stage0_apo(
        cand_id="w16_16b_borderline",
        sequence=seq_large,
        apo_cif=large_cif,
        apo_summary_json={"ptm": 0.68},
        apo_confidences_json={"atom_plddts": [83.0] * 20},
        gal3_mutant="N174A",
    )
    assert ev_large_fail["ptm_ok"] is False and ev_large_fail["plddt_ok"] is False and ev_large_fail["stage0_pass"] is False

    # Failing pocket RMSD (> 1.0 A)
    bad_cif = tmp_path / "mini_perturbed_apo.cif"
    _write_synthetic_s36_apo_cif(bad_cif, prefix_len=0, suffix_len=38, gal3_mutant="N174A", perturbation_A=2.5)
    ev_rmsd = w16.evaluate_wave16_stage0_apo(
        cand_id="w16_16a_rmsd",
        sequence=seq_ok,
        apo_cif=bad_cif,
        apo_summary_json={"ptm": 0.82},
        apo_confidences_json={"atom_plddts": [90.0] * 20},
        gal3_mutant="N174A",
    )
    assert ev_rmsd["rmsd_ok"] is False and ev_rmsd["pocket_heavy_atom_rmsd_A"] > 1.0 and ev_rmsd["stage0_pass"] is False

    # Failing 2x homodimer (ipTM >= 0.25)
    ev_hd = w16.evaluate_wave16_stage0_apo(
        cand_id="w16_16a_hd",
        sequence=seq_ok,
        apo_cif=clean_cif,
        apo_summary_json={"ptm": 0.80},
        apo_confidences_json={"atom_plddts": [90.0] * 20},
        homodimer_summary_json={"iptm": 0.31, "chain_pair_iptm": [[0.8, 0.31], [0.31, 0.8]]},
        gal3_mutant="N174A",
    )
    assert ev_hd["homodimer_ok"] is False and ev_hd["stage0_pass"] is False


def test_trimerization_cc_tri_abc_and_masked_af3h_polisher(tmp_path: Path) -> None:
    """Verify `CC-Tri-ABC` trimerization + block-diagonal `1KJL S3-S6` MSA + masked-interface `AF3H` polisher freezing pocket & Sushi 4 interface."""
    mini_seq = w16.GAL3_S3_S6_N174A_SEQ + "EELKKALEEAKKLLEEGSDKELKKALEEAKKLLEE"
    trimer = w16.assemble_wave16_cctri_abc(
        cand_id="w16_16a_mini_cctri",
        track="track_16a_mini_gal3",
        subunit1_seq=mini_seq,
        gal3_mutant="N174A",
    )
    assert trimer["hygiene"]["n_cys"] == 0
    assert trimer["hygiene"]["n_pro_de_novo"] == 0
    assert trimer["hygiene"]["n_sequons"] == 0
    assert len(trimer["binder_chains"]) == 3
    for bc in trimer["binder_chains"]:
        assert bc["pairedMsa"] == ""
        rows = [ln for ln in bc["unpairedMsa"].splitlines() if ln and not ln.startswith(">")]
        assert len(rows) > 100
        assert all(len(r) == len(bc["sequence"]) for r in rows)

    # Track 16-C masked-interface local AF3H polisher config
    seq_099_t4, _ = w16._apply_099_tier_to_residues(
        [
            (
                i + 1,
                w16.AA1_TO_3[aa],
                [
                    ("N", "N", np.array([0.0, 0.0, 0.0])),
                    ("C", "CA", np.array([1.45, 0.0, 0.0])),
                    ("C", "C", np.array([2.2, 1.2, 0.0])),
                    ("O", "O", np.array([2.0, 2.4, 0.0])),
                    ("C", "CB", np.array([1.5, -0.8, 1.3])),
                ],
            )
            for i, aa in enumerate("VTLTATASETSVTLSVTGLEDGKYELQFTNGDTFSASTTIEAKNGKAETTITGLQSGSTYTFELIKDGKVLATVTVTTL")
        ],
        tier_name="T4_s4b",
    )
    s099 = "".join(w16.AA3_TO_1[c] for _, c, _ in seq_099_t4)
    bridge = "EELKKALEEAKKLLEEGSDKELKKALEEAKKLLEEGSDKELKKALEE"
    poly_seq = s099 + bridge + w16.GAL3_S3_S6_N174A_SEQ
    pol = w16.build_wave16_masked_af3h_polisher_config(
        job="16c_bridge_01",
        polymer_seq=poly_seq,
        gal3_mutant="N174A",
        extra_fixed_positions_1based=list(range(20, 56)),  # Sushi 4 interface positions on 099
    )
    cfg = pol["af3h_config"]
    assert cfg["mask_mode"] == "surface"
    assert cfg["exclude_aa"] == "CP"
    assert cfg["forbid_sequon"] is True
    assert set(pol["s36_fixed_positions"]).issubset(set(cfg["mask_exclude"]))
    assert set(range(20, 56)).issubset(set(cfg["mask_exclude"]))
    assert set(pol["mutable_surface_candidate_positions"]).isdisjoint(set(cfg["mask_exclude"]))
    assert len(pol["mutable_surface_candidate_positions"]) >= len(bridge)


def test_rfd4_cmd_and_hybrid_mpnn_cmds(tmp_path: Path) -> None:
    """Verify RFD4 CLI excludes RFD3, uses `flock -s` + NUMA `taskset`, and hybrid MPNN excludes C/P."""
    cmd = w16.build_wave16_rfd4_generate_cmd(
        spec_yaml=tmp_path / "spec.yaml",
        out_dir=tmp_path / "rfd4_out",
        run_name="w16_test",
    )
    assert cmd[:6] == ["flock", "-s", str(w16.DEFAULT_GPU_LOCK_PATH), "taskset", "-c", "0-47,96-143"]
    assert "rfd4-generate" in cmd[6]
    assert all("rfd3" not in str(tok).lower() for tok in cmd)

    # Test extract_rfd4_native_wave16_candidate + build_wave16_hybrid_mpnn_cmds on synthetic RFD4 CIF
    bb_cif = tmp_path / "bb_sample.cif"
    seq_ok, _ = _write_synthetic_s36_apo_cif(bb_cif, prefix_len=0, suffix_len=38, gal3_mutant="N174A")
    # Convert chain A -> B in bb_cif
    bb_cif.write_text(bb_cif.read_text(encoding="utf-8").replace(" A 1 ", " B 1 ").replace(" A 1\n", " B 1\n"), encoding="utf-8")
    rec = {"design_chain": "B", "gal3_mutant": "N174A", "frozen_prefix_len": 43, "frozen_suffix_len": 0}
    nat = w16.extract_rfd4_native_wave16_candidate(bb_cif, recipe=rec)
    assert nat is not None and nat["sequence"] == seq_ok and nat["seq_source"] == "rfd4_native"

    mp_meta = w16.build_wave16_hybrid_mpnn_cmds(bb_cif, out_dir=tmp_path / "mpnn", recipe=rec, n_seqs=4)
    assert "--omit_AA" in mp_meta["ligandmpnn_cmd"] and "CP" in mp_meta["ligandmpnn_cmd"]
    assert "soluble_mpnn" in mp_meta["solublempnn_cmd"]
    assert "B1" in mp_meta["fixed_residues_str"] and "B43" in mp_meta["fixed_residues_str"]


def test_w11_62_buried_core_zero_hydrophobic_bias_and_native_first(tmp_path: Path) -> None:
    """Enforce W11-62: buried core (`Cβ_neighbors >= 8`) gets `0.0` bias and RFD4 native scores FIRST."""
    motif = w16.extract_1kjl_s3_s6_and_gal(pdb_1kjl=w16.DEFAULT_1KJL_PDB, gal3_mutant="N174A", include_leaving_o1=False)
    lines: list[str] = [
        "data_w11_62_test",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.pdbx_formal_charge",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    atom_id = 1

    def _emit_res(chain_id: str, entity_id: int, seq_num: int, comp: str, origin: np.ndarray) -> None:
        nonlocal atom_id
        for an, el, off in (
            ("N", "N", np.array([-1.2, 0.0, 0.0])),
            ("CA", "C", np.array([0.0, 0.0, 0.0])),
            ("C", "C", np.array([1.2, 0.5, 0.0])),
            ("O", "O", np.array([1.2, 1.7, 0.0])),
            ("CB", "C", np.array([0.0, -0.5, 1.4])),
        ):
            pt = origin + off
            lines.append(
                f"ATOM {atom_id} {el} {an} . {comp} {chain_id} {entity_id} {seq_num} ? "
                f"{pt[0]:.3f} {pt[1]:.3f} {pt[2]:.3f} 1.00 90.00 0 {seq_num} {comp} {chain_id} 1"
            )
            atom_id += 1

    # Chain A (`Sushi 4` target) has contact atoms near BOTH the buried core cluster (0,0,0) and exposed residues (45,0,0)
    _emit_res("A", 1, 1, "GLU", np.array([0.0, 0.0, 0.0]))
    _emit_res("A", 1, 2, "ARG", np.array([45.0, 0.0, 0.0]))

    # Chain B (`design_chain`): first 43 aa = exact 1KJL S3-S6 shifted far away from Chain A & core
    b_seq_chars: list[str] = []
    seq_b = 1
    for _old_r, comp, atoms in motif["residues"]:
        for el, an, xyz in atoms:
            pt = np.asarray(xyz, dtype=np.float64) + np.array([-120.0, 0.0, 0.0])
            lines.append(
                f"ATOM {atom_id} {el} {an} . {comp} B 2 {seq_b} ? "
                f"{pt[0]:.3f} {pt[1]:.3f} {pt[2]:.3f} 1.00 92.00 0 {seq_b} {comp} B 1"
            )
            atom_id += 1
        b_seq_chars.append(w16.AA3_TO_1[comp])
        seq_b += 1

    # B44..B53: 10 tightly packed core residues within <= 6 A of each other AND <= 6 A of Chain A:1 -> cb_neighbors == 9 (>= 8)
    core_tokens: list[str] = []
    for k in range(10):
        ang = (2.0 * np.pi * k) / 10.0
        pos = np.array([1.8 * np.cos(ang), 1.8 * np.sin(ang), 4.2 + 0.1 * (k % 2)])
        _emit_res("B", 2, seq_b, "LEU", pos)
        core_tokens.append(f"B{seq_b}")
        b_seq_chars.append("L")
        seq_b += 1

    # B54..B55: 2 solvent-exposed interface residues near Chain A:2 (45,0,0), far from core -> cb_neighbors == 1 (< 8)
    exposed_tokens: list[str] = []
    for dx in (0.0, 3.8):
        _emit_res("B", 2, seq_b, "ASP", np.array([45.0 + dx, 0.0, 4.5]))
        exposed_tokens.append(f"B{seq_b}")
        b_seq_chars.append("D")
        seq_b += 1

    bb_cif = tmp_path / "w11_62_core_vs_exposed.cif"
    bb_cif.write_text("\n".join(lines) + "\n", encoding="utf-8")

    rec = {"recipe_id": "16b_w11_62", "design_chain": "B", "gal3_mutant": "N174A", "frozen_prefix_len": 43, "frozen_suffix_len": 0}
    mp_meta = w16.build_wave16_hybrid_mpnn_cmds(bb_cif, out_dir=tmp_path / "mpnn_w11_62", recipe=rec, n_seqs=4)
    bias_map = json.loads(Path(mp_meta["bias_json_path"]).read_text(encoding="utf-8"))

    # CRITICAL W11-62 assertions:
    # 1. Buried core residues (even within 8 A of Chain A!) MUST have 0.0 hydrophobic bias
    for tok in core_tokens:
        assert tok in mp_meta["buried_core_tokens"]
        assert tok not in bias_map, f"Buried core residue {tok} erroneously received hydrophobic bias!"
        assert tok in mp_meta["surface_polish_fixed_str"].split(), f"Buried core residue {tok} not locked in SolubleMPNN!"

    # 2. Solvent-exposed non-core interface residues (< 8 Cβ neighbors, <= 8 A from Chain A) MUST get polar bias
    for tok in exposed_tokens:
        assert tok in bias_map
        assert bias_map[tok] == w16.w15.INTERFACE_POLAR_NEGATIVE_BIAS

    # 3. RFD4 native co-designed sequence ALWAYS scores FIRST, ahead of deduplicated valid MPNN variants
    native_seq = "".join(b_seq_chars)
    valid_mpnn = native_seq[:-2] + "EE"  # modifies only exposed tail B54..B55 (0 Cys / 0 de novo Pro / 0 sequon)
    bad_cys_mpnn = native_seq[:-2] + "CE"
    bad_sequon_mpnn = native_seq[:-3] + "NKS"
    ordered = w16.select_wave16_candidates_native_first(
        bb_cif,
        recipe=rec,
        mpnn_sequences=[native_seq, bad_cys_mpnn, bad_sequon_mpnn, valid_mpnn, valid_mpnn],
    )
    assert len(ordered) == 2
    assert ordered[0]["seq_source"] == "rfd4_native"
    assert ordered[0]["is_rfd4_native"] is True
    assert ordered[0]["sequence"] == native_seq
    assert ordered[1]["seq_source"] == "hybrid_mpnn"
    assert ordered[1]["sequence"] == valid_mpnn


def test_stage0_rejects_15c1_collapsed_foot_and_w11_65_unmeasurable(tmp_path: Path) -> None:
    """Reject a `15c1`-like collapsed designed foot despite high global pTM/pLDDT AND catch `W11-65` mismatches."""
    bb_cif = tmp_path / "rfd4_bb.cif"
    seq_ok, _ = _write_synthetic_s36_apo_cif(bb_cif, prefix_len=0, suffix_len=38, gal3_mutant="N174A")
    # Convert chain A -> B in rfd4_bb.cif
    bb_cif.write_text(
        bb_cif.read_text(encoding="utf-8").replace(" A 1 ", " B 1 ").replace(" A 1\n", " B 1\n"),
        encoding="utf-8",
    )

    # Shift ONLY the designed suffix (+12 A rigid-body drift relative to frozen S3-S6) while preserving global pTM/pLDDT!
    apo_drift = tmp_path / "apo_15c1_collapsed.cif"
    apo_lines: list[str] = []
    for line in bb_cif.read_text(encoding="utf-8").splitlines():
        if line.startswith("ATOM "):
            parts = line.split()
            rid = int(parts[8])
            if rid > 43:
                x = float(parts[10]) + 12.0
                parts[10] = f"{x:.3f}"
            parts[6] = "A"
            parts[18] = "A"
            apo_lines.append(" ".join(parts))
        else:
            apo_lines.append(line)
    apo_drift.write_text("\n".join(apo_lines) + "\n", encoding="utf-8")

    n_res = len(seq_ok)
    pae = np.full((n_res, n_res), 1.6, dtype=np.float64)
    # High inter-block PAE (8.5 A) between designed (43..81) and frozen (0..43)
    pae[:43, 43:] = 8.5
    pae[43:, :43] = 8.5

    ev_col = w16.evaluate_wave16_stage0_apo(
        cand_id="15c1_collapsed",
        sequence=seq_ok,
        apo_cif=apo_drift,
        apo_summary_json={"ptm": 0.85},
        apo_confidences_json={"atom_plddts": [91.0] * 20, "pae": pae.tolist(), "token_chain_ids": ["A"] * n_res},
        rfd4_bb_cif=bb_cif,
        design_chain="B",
        frozen_mask=list(range(43)),
        recipe_name="16a_cterm_n174a",
        gal3_mutant="N174A",
    )
    assert ev_col["apo_ptm"] == 0.85
    assert ev_col["designed_internal_scrmsd_A"] <= 0.1
    assert ev_col["designed_on_frozen_scrmsd_A"] > 2.5
    assert ev_col["designed_on_frozen_scrmsd_ok"] is False
    assert ev_col["pae_df_ok"] is False and ev_col["pae_ratio_ok"] is False
    assert ev_col["stage0_pass"] is False

    # W11-65 guard: missing design_chain OR CA length mismatch -> UNMEASURABLE (never silent True/False coercion)
    ev_missing_chain = w16.evaluate_wave16_stage0_apo(
        cand_id="missing_chain",
        sequence=seq_ok,
        apo_cif=apo_drift,
        apo_summary_json={"ptm": 0.85},
        rfd4_bb_cif=bb_cif,
        design_chain="Z",
        gal3_mutant="N174A",
    )
    assert ev_missing_chain["status"] == "UNMEASURABLE"
    assert ev_missing_chain["stage0_pass"] is False
    assert "missing_design_chain:Z" in ev_missing_chain["unmeasurable_reason"]

    bb_short = tmp_path / "bb_short.cif"
    _write_synthetic_s36_apo_cif(bb_short, prefix_len=0, suffix_len=20, gal3_mutant="N174A")
    bb_short.write_text(
        bb_short.read_text(encoding="utf-8").replace(" A 1 ", " B 1 ").replace(" A 1\n", " B 1\n"),
        encoding="utf-8",
    )
    ev_len_mismatch = w16.evaluate_wave16_stage0_apo(
        cand_id="len_mismatch",
        sequence=seq_ok,
        apo_cif=apo_drift,
        apo_summary_json={"ptm": 0.85},
        rfd4_bb_cif=bb_short,
        design_chain="B",
        gal3_mutant="N174A",
    )
    assert ev_len_mismatch["status"] == "UNMEASURABLE"
    assert ev_len_mismatch["stage0_pass"] is False
    assert "ca_length_mismatch" in ev_len_mismatch["unmeasurable_reason"]


def test_w11_62_5p5a_target_and_7p5a_core_fuc_bias_and_bb_cb_filter(tmp_path: Path) -> None:
    """Verify W11-62 `<=5.5 A` target bias, `<=7.5 A` core-Fuc repulsion, and `BB+CB` core-Fuc filter."""
    motif = w16.extract_1kjl_s3_s6_and_gal(pdb_1kjl=w16.DEFAULT_1KJL_PDB, gal3_mutant="N174A", include_leaving_o1=False)
    lines: list[str] = [
        "data_fuc_bias_test",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.pdbx_formal_charge",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    atom_id = 1

    def _emit_aa(chain_id: str, ent: int, rid: int, comp: str, origin: np.ndarray) -> None:
        nonlocal atom_id
        for an, el, off in (
            ("N", "N", np.array([-1.2, 0.0, 0.0])),
            ("CA", "C", np.array([0.0, 0.0, 0.0])),
            ("C", "C", np.array([1.2, 0.5, 0.0])),
            ("O", "O", np.array([1.2, 1.7, 0.0])),
            ("CB", "C", np.array([0.0, -0.5, 1.4])),
        ):
            pt = origin + off
            lines.append(
                f"ATOM {atom_id} {el} {an} . {comp} {chain_id} {ent} {rid} ? "
                f"{pt[0]:.3f} {pt[1]:.3f} {pt[2]:.3f} 1.00 90.00 0 {rid} {comp} {chain_id} 1"
            )
            atom_id += 1

    # Chain A (Sushi 4 at 0,0,0) and Chain D (FUC at 80,0,0)
    _emit_aa("A", 1, 549, "GLU", np.array([0.0, 0.0, 0.0]))
    lines.append(f"HETATM {atom_id} C C1 . FUC D 2 1 ? 80.000 0.000 0.000 1.00 90.00 0 1 FUC D 1")
    atom_id += 1

    # Chain B: 43 aa S3-S6 far away (-120,0,0), plus B44 (at 6.5 A from A -> outside 5.5 A!), B45 (at 4.5 A from A), B46 (at 6.5 A from FUC)
    seq_b = 1
    for _old_r, comp, atoms in motif["residues"]:
        for el, an, xyz in atoms:
            pt = np.asarray(xyz, dtype=np.float64) + np.array([-120.0, 0.0, 0.0])
            lines.append(
                f"ATOM {atom_id} {el} {an} . {comp} B 3 {seq_b} ? "
                f"{pt[0]:.3f} {pt[1]:.3f} {pt[2]:.3f} 1.00 90.00 0 {seq_b} {comp} B 1"
            )
            atom_id += 1
        seq_b += 1
    _emit_aa("B", 3, 44, "ALA", np.array([8.5, 5.0, 0.0]))  # > 5.5 A from Chain A
    _emit_aa("B", 3, 45, "ASP", np.array([4.0, 0.0, 0.0]))  # <= 5.5 A from Chain A
    _emit_aa("B", 3, 46, "SER", np.array([74.5, 0.0, 0.0]))  # <= 7.5 A from FUC D (74.5+1.2=75.7 -> d=4.3 A from 80.0)

    bb_cif = tmp_path / "bb_fuc_bias.cif"
    bb_cif.write_text("\n".join(lines) + "\n", encoding="utf-8")

    rec = {"recipe_id": "16b_cterm_n174a", "design_chain": "B", "gal3_mutant": "N174A", "frozen_prefix_len": 43, "frozen_suffix_len": 0}
    mp = w16.build_wave16_hybrid_mpnn_cmds(bb_cif, out_dir=tmp_path / "mpnn_fuc", recipe=rec, n_seqs=2)
    bmap = json.loads(Path(mp["bias_json_path"]).read_text(encoding="utf-8"))
    assert "B44" not in bmap  # 6.5 A > 5.5 A cutoff!
    assert "B45" in bmap and bmap["B45"]["W"] == w16.w15.INTERFACE_POLAR_NEGATIVE_BIAS["W"]
    assert "B46" in mp["core_fuc_repulsed_tokens"] and bmap["B46"]["W"] == w16.CORE_FUC_ANTISTEM_BIAS["W"]

    # BB+CB filter should reject B46 because min_dist_fuc_A < 5.0 A (and 16b sushi4_c60 check)
    f_bad = w16.filter_wave16_rfd4_backbone_bb_cb(bb_cif, recipe=rec)
    assert f_bad["bb_cb_pass"] is False
    assert f_bad["min_dist_fuc_A"] < 5.0
    assert any("min_dist_fuc_A" in r for r in f_bad["reject_reasons"])


def test_select_top_intact_af3_sample_and_16c4_chain_q_guard(tmp_path: Path) -> None:
    """Verify `select_top_intact_af3_sample` skips broken highest-ranked sample & `16-C4` requires valid chain Q."""
    pred_dir = tmp_path / "af3_job"
    for s_idx, rank_sc, c1_x in ((0, 0.95, 5.0), (1, 0.88, 1.45)):
        sdir = pred_dir / f"seed-1_sample-{s_idx}"
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "summary_confidences.json").write_text(json.dumps({"ranking_score": rank_sc}), encoding="utf-8")
        cif_txt = "\n".join(
            [
                f"data_s{s_idx}",
                "loop_",
                "_atom_site.group_PDB",
                "_atom_site.id",
                "_atom_site.type_symbol",
                "_atom_site.label_atom_id",
                "_atom_site.label_alt_id",
                "_atom_site.label_comp_id",
                "_atom_site.label_asym_id",
                "_atom_site.label_entity_id",
                "_atom_site.label_seq_id",
                "_atom_site.pdbx_PDB_ins_code",
                "_atom_site.Cartn_x",
                "_atom_site.Cartn_y",
                "_atom_site.Cartn_z",
                "_atom_site.occupancy",
                "_atom_site.B_iso_or_equiv",
                "_atom_site.pdbx_formal_charge",
                "_atom_site.auth_seq_id",
                "_atom_site.auth_comp_id",
                "_atom_site.auth_asym_id",
                "_atom_site.pdbx_PDB_model_num",
                "ATOM 1 N ND2 . ASN A 1 1 ? 0.000 0.000 0.000 1.00 90.00 0 1 ASN A 1",
                f"HETATM 2 C C1 . NAG C 2 1 ? {c1_x:.3f} 0.000 0.000 1.00 90.00 0 1 NAG C 1",
                "#",
            ]
        )
        (sdir / "model.cif").write_text(cif_txt + "\n", encoding="utf-8")

    af3_j = {"bondedAtomPairs": [[["A", 1, "ND2"], ["C", 1, "C1"]]]}
    picked = w16.select_top_intact_af3_sample(pred_dir, af3_json=af3_j, max_bond_len_A=2.2)
    assert picked is not None
    assert picked["sample_name"] == "seed-1_sample-1"
    assert picked["ranking_score"] == pytest.approx(0.88)
    assert picked["n_broken_glycan_bonds"] == 0
    assert picked["n_samples_inspected"] == 2 and picked["n_samples_intact"] == 1

    # 16-C4 guard: rescued_15b2_chain defaults to "Q" and rejects missing chain Q cleanly
    seed104_local = w16.DEFAULT_LOCAL_SEED104_CIF
    if seed104_local.exists():
        bad_15b2 = tmp_path / "no_q_15b2.cif"
        bad_15b2.write_text(
            "\n".join(
                [
                    "data_noq",
                    "loop_",
                    "_atom_site.group_PDB",
                    "_atom_site.id",
                    "_atom_site.type_symbol",
                    "_atom_site.label_atom_id",
                    "_atom_site.label_alt_id",
                    "_atom_site.label_comp_id",
                    "_atom_site.label_asym_id",
                    "_atom_site.label_entity_id",
                    "_atom_site.label_seq_id",
                    "_atom_site.pdbx_PDB_ins_code",
                    "_atom_site.Cartn_x",
                    "_atom_site.Cartn_y",
                    "_atom_site.Cartn_z",
                    "_atom_site.occupancy",
                    "_atom_site.B_iso_or_equiv",
                    "_atom_site.pdbx_formal_charge",
                    "_atom_site.auth_seq_id",
                    "_atom_site.auth_comp_id",
                    "_atom_site.auth_asym_id",
                    "_atom_site.pdbx_PDB_model_num",
                    "ATOM 1 C CA . ALA A 1 1 ? 0.000 0.000 0.000 1.00 90.00 0 1 ALA A 1",
                    "#",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        with pytest.raises(KeyError, match="16-C4 chain 'Q' missing"):
            w16.prepare_track16c_recipes(
                out_dir=tmp_path / "r16c4",
                pdb_1kjl=w16.DEFAULT_1KJL_PDB,
                seed104_cif=seed104_local,
                rescued_15b2_cif=bad_15b2,
            )


def test_wave16_overnight_runner_dry_run_mode_mocked(tmp_path: Path) -> None:
    """Exercise `wave16_overnight_runner` dry-run stages (`.done_author`, `.done_rfd4_*`, `.done_mpnn`, `.done_stage0`) with 100% mocked runner."""
    import wave16_overnight_runner as w16_run

    bb_template = tmp_path / "bb_template.cif"
    seq_ok, _ = _write_synthetic_s36_apo_cif(bb_template, prefix_len=0, suffix_len=38, gal3_mutant="N174A")
    wt_template = tmp_path / "wt_template.cif"
    _write_synthetic_s36_apo_cif(wt_template, prefix_len=0, suffix_len=38, gal3_mutant="WT")
    bb_txt = bb_template.read_text(encoding="utf-8").replace(" A 1 ", " B 1 ").replace(" A 1\n", " B 1\n")

    def fake_runner(
        cmd: list[str],
        *,
        env: dict[str, str] | None = None,
        text: bool = True,
        capture_output: bool = True,
        cwd: str | None = None,
    ) -> SimpleNamespace:
        cmd_s = " ".join(str(x) for x in cmd)
        if "author_" in cmd_s:
            for x in cmd:
                if "author_" in str(x) and str(x).endswith(".py"):
                    rid = Path(str(x)).stem.replace("author_", "")
                    ann_p = tmp_path / "run" / "rfd4_inputs" / f"ann_{rid}.cif"
                    ann_p.parent.mkdir(parents=True, exist_ok=True)
                    ann_p.write_text("data_ann\n", encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout='ATOMWORKS_W16_JSON={"total_atoms": 360}\n', stderr="")
        if "check_annotated_cif.py" in cmd_s:
            return SimpleNamespace(returncode=0, stdout="  0 error(s), 0 warning(s), 0 note(s)\n", stderr="")
        if "inspect_cif.py" in cmd_s:
            return SimpleNamespace(returncode=0, stdout="INSPECT_OK\n", stderr="")
        if "rfd4-generate" in cmd_s:
            for x in cmd:
                if str(x).startswith("out_dir="):
                    r_out = Path(str(x).split("=", 1)[1])
                    r_out.mkdir(parents=True, exist_ok=True)
                    (r_out / "bb_000.cif").write_text(bb_txt, encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="RFD4_OK\n", stderr="")
        if "run.py" in cmd_s:
            for i, x in enumerate(cmd):
                if str(x) == "--out_folder" and i + 1 < len(cmd):
                    sdir = Path(str(cmd[i + 1])) / "seqs"
                    sdir.mkdir(parents=True, exist_ok=True)
                    (sdir / "bb_000.fa").write_text(
                        f">bb_000, T=0.2\nA:{seq_ok}\n>id=1, T=0.2, overall_confidence=0.91\nA:{seq_ok}\n",
                        encoding="utf-8",
                    )
            return SimpleNamespace(returncode=0, stdout="MPNN_OK\n", stderr="")
        if "run_alphafold.py" in cmd_s:
            in_dir = next(Path(str(x).split("=", 1)[1]) for x in cmd if str(x).startswith("--input_dir="))
            out_dir = next(Path(str(x).split("=", 1)[1]) for x in cmd if str(x).startswith("--output_dir="))
            for jp in sorted(in_dir.glob("*.json")):
                jname = jp.stem
                jdir = out_dir / jname.lower()
                jdir.mkdir(parents=True, exist_ok=True)
                tpl_cif = wt_template if "ctl_pos" in jname else bb_template
                (jdir / f"{jname.lower()}_model.cif").write_text(tpl_cif.read_text(encoding="utf-8"), encoding="utf-8")
                (jdir / f"{jname.lower()}_summary_confidences.json").write_text(json.dumps({"ptm": 0.78}), encoding="utf-8")
                (jdir / f"{jname.lower()}_confidences.json").write_text(json.dumps({"atom_plddts": [88.0] * 20}), encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="AF3_OK\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="DATALOADER_OK\n", stderr="")

    fake_py = tmp_path / "fake_python"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    run_dir = tmp_path / "run"
    rep = w16_run.run_wave16_overnight(
        out_dir=run_dir,
        recipes_filter=("16a_cterm_n174a",),
        n_bb_per_recipe=8,
        top_bb_per_recipe=2,
        n_mpnn_seq=2,
        max_stage0=36,
        stop_after="stage0",
        rfd4_py=fake_py,
        tmp_dir=tmp_path / "tmp",
        runner=fake_runner,
    )
    assert rep["status"] == "WAVE16_STOPPED_AFTER_STAGE0"
    assert (run_dir / ".done_author").exists()
    assert (run_dir / ".done_rfd4_16a_cterm_n174a").exists()
    assert (run_dir / ".done_mpnn").exists()
    assert (run_dir / ".done_stage0").exists()
    assert (run_dir / "wave16_stage0_summary.tsv").exists()
    assert (run_dir / "wave16_manifest.json").exists()
    assert rep["n_stage0_passers"] >= 1


def test_split_nc_authoring_anchors_and_middle_s36_mpnn_stage0_regression(tmp_path: Path) -> None:
    """Regression: `split_nc` keeps `1..43` contiguous `S3-S6` without off-by-one `I145` split, and MPNN parser preserves native `P161`."""
    mf = w16.prepare_all_wave16_rfd4_inputs(out_dir=tmp_path / "prep")
    recipes = mf["recipes"]

    for rid in ("16a_split_nc_n174a", "16a_split_nc_wt", "16b_split_nc_n174a"):
        rec = recipes[rid]
        aw_txt = Path(rec["author_script"]).read_text(encoding="utf-8")
        # Must insert C-term after residue 43 FIRST, then N-term before residue 1 (never anchor_resid=2!)
        assert "'anchor_resid': 43, 'insert_before': False" in aw_txt
        assert "'anchor_resid': 1, 'insert_before': True" in aw_txt
        assert "'anchor_resid': 2, 'insert_before': True" not in aw_txt
        assert "min_crd_run >= 10" in aw_txt
        assert aw_txt.index("'anchor_resid': 43") < aw_txt.index("'anchor_resid': 1")

        # Raw CIF chain B must have label_seq_id == auth_seq_id == 1..43
        raw_lines = [ln for ln in Path(rec["raw_cif"]).read_text(encoding="utf-8").splitlines() if ln.startswith("ATOM ")]
        b_resids = []
        for ln in raw_lines:
            p = ln.split()
            if p[6] == "B":
                assert p[8] == p[16], f"{rid}: label_seq_id {p[8]} != auth_seq_id {p[16]}"
                b_resids.append(int(p[8]))
        assert sorted(set(b_resids)) == list(range(1, 44))

    # Synthetic intact split_nc RFD4 backbone: 24 aa N-helix + 43 aa S3-S6 + 30 aa C-helix (97 aa total)
    bb_split = tmp_path / "w16_16b_split_nc_n174a_0_generated.cif"
    seq_split, s36_pos1 = _write_synthetic_s36_apo_cif(bb_split, prefix_len=24, suffix_len=30, gal3_mutant="N174A")
    assert s36_pos1 == list(range(25, 68))
    bb_split.write_text(
        bb_split.read_text(encoding="utf-8").replace(" A 1 ", " B 1 ").replace(" A 1\n", " B 1\n"),
        encoding="utf-8",
    )

    rec_split = recipes["16b_split_nc_n174a"]
    bb_rep = w16.filter_wave16_rfd4_backbone_bb_cb(bb_split, recipe=rec_split)
    assert bb_rep["n_designed_res"] == 54
    assert bb_rep["frozen_mask"] == list(range(24, 67))

    mp_meta = w16.build_wave16_hybrid_mpnn_cmds(bb_split, out_dir=tmp_path / "mpnn_split", recipe=rec_split, n_seqs=2)
    fixed_toks = set(mp_meta["fixed_residues_str"].split())
    assert "B25" in fixed_toks and "B67" in fixed_toks
    assert "B24" not in fixed_toks and "B68" not in fixed_toks

    # MPNN fasta with native P161 inside middle S3-S6 must pass, while de novo Pro / Cys / sequon must fail
    fa_p = tmp_path / "split_mpnn.fa"
    bad_pro = "P" + seq_split[1:]
    bad_cys = "C" + seq_split[1:]
    bad_seq = "NKT" + seq_split[3:]
    good_mpnn = "D" + seq_split[1:-1] + "R"
    fa_p.write_text(
        f">bb_nat, T=0.2\nAAAA:{seq_split}\n"
        f">bb_nat, id=1, T=0.2, overall_confidence=0.88\nAAAA:{good_mpnn}\n"
        f">bb_nat, id=2, T=0.2, overall_confidence=0.95\nAAAA:{bad_pro}\n"
        f">bb_nat, id=3, T=0.2, overall_confidence=0.96\nAAAA:{bad_cys}\n"
        f">bb_nat, id=4, T=0.2, overall_confidence=0.97\nAAAA:{bad_seq}\n",
        encoding="utf-8",
    )
    cleaned = w16.parse_wave16_mpnn_candidates(
        fa_p,
        design_chain_idx=1,
        expected_len=len(seq_split),
        gal3_mutant="N174A",
        include_native=False,
        seq_source="soluble_mpnn",
    )
    assert [r["sequence"] for r in cleaned] == [good_mpnn]

    ordered = w16.select_wave16_candidates_native_first(bb_split, recipe=rec_split, mpnn_sequences=cleaned)
    assert [r["seq_source"] for r in ordered] == ["rfd4_native", "soluble_mpnn"]

    # Stage-0 apo evaluator agrees on split_nc middle frozen_mask & native Pro
    apo_split = tmp_path / "split_apo.cif"
    _write_synthetic_s36_apo_cif(apo_split, prefix_len=24, suffix_len=30, gal3_mutant="N174A")
    ev = w16.evaluate_wave16_stage0_apo(
        cand_id="split_test",
        sequence=good_mpnn,
        apo_cif=apo_split,
        apo_summary_json={"ptm": 0.78},
        apo_confidences_json={"atom_plddts": [88.0] * 100},
        rfd4_bb_cif=bb_split,
        design_chain="B",
        frozen_mask=bb_rep["frozen_mask"],
        recipe_name="16b_split_nc_n174a",
        gal3_mutant="N174A",
    )
    assert ev["stage0_pass"] is True
    assert ev["frozen_mask"] == list(range(24, 67))


def test_wave16_pos_ctl_proline_waiver_and_argon_audit(tmp_path: Path) -> None:
    """Verify `+ctl` (`ctl_pos_1kjl_gal3c`) native Proline waiver, strict de novo Pro rejection, and `argon_audit.py --check-round`."""
    import subprocess
    import wave16_overnight_runner as w16r
    import run_wave14b_trivalent_designs as w14b

    sys.path.insert(0, str(REPO_ROOT / "agents" / "argon-reviewer" / "tools"))
    import argon_audit  # type: ignore  # noqa: E402

    # 1. WT 1KJL Gal-3C C173S (+ctl) has native Prolines outside S3-S6: passes ONLY with allow_native_prolines=True
    wt_seq, _, _, _ = w14b.build_gal3_chimeric_msa_fields(gal3_mut_key="WT", tail_seq="")
    s36_idx0 = w16._find_s36_start_in_seq(wt_seq, gal3_mutant="WT")
    assert s36_idx0 == 32
    apo_wt = tmp_path / "wt_ctl_apo.cif"
    _write_synthetic_s36_apo_cif(apo_wt, prefix_len=s36_idx0, suffix_len=len(wt_seq) - s36_idx0 - w16.GAL3_S3_S6_LEN, gal3_mutant="WT")

    ev_strict = w16.evaluate_wave16_stage0_apo(
        cand_id="ctl_pos_1kjl_gal3c",
        sequence=wt_seq,
        apo_cif=apo_wt,
        apo_summary_json={"ptm": 0.94},
        apo_confidences_json={"atom_plddts": [96.0] * len(wt_seq)},
        gal3_mutant="WT",
        allow_native_prolines=False,
    )
    assert ev_strict["stage0_pass"] is False
    assert ev_strict["hygiene"]["n_pro_de_novo"] > 0

    ev_waived = w16.evaluate_wave16_stage0_apo(
        cand_id="ctl_pos_1kjl_gal3c",
        sequence=wt_seq,
        apo_cif=apo_wt,
        apo_summary_json={"ptm": 0.94},
        apo_confidences_json={"atom_plddts": [96.0] * len(wt_seq)},
        gal3_mutant="WT",
        allow_native_prolines=True,
    )
    assert ev_waived["stage0_pass"] is True
    assert ev_waived["hygiene"]["hygiene_ok"] is True
    assert ev_waived["hygiene"]["n_pro_de_novo"] == 0

    # Even with allow_native_prolines=True, Cys or sequon still fails hygiene!
    ev_cys = w16.evaluate_wave16_stage0_apo(
        cand_id="ctl_pos_cys",
        sequence="C" + wt_seq[1:],
        apo_cif=apo_wt,
        apo_summary_json={"ptm": 0.94},
        apo_confidences_json={"atom_plddts": [96.0] * len(wt_seq)},
        gal3_mutant="WT",
        allow_native_prolines=True,
    )
    assert ev_cys["stage0_pass"] is False
    assert ev_cys["hygiene"]["n_cys"] == 1

    # Designed candidate with a de novo Pro MUST fail
    apo_des = tmp_path / "des_apo.cif"
    seq_des, _ = _write_synthetic_s36_apo_cif(apo_des, prefix_len=0, suffix_len=38, gal3_mutant="N174A")
    bad_des_seq = seq_des[:45] + "P" + seq_des[46:]
    ev_des_pro = w16.evaluate_wave16_stage0_apo(
        cand_id="w16_16a_des_bad_pro",
        sequence=bad_des_seq,
        apo_cif=apo_des,
        apo_summary_json={"ptm": 0.85},
        apo_confidences_json={"atom_plddts": [92.0] * len(bad_des_seq)},
        gal3_mutant="N174A",
        allow_native_prolines=False,
    )
    assert ev_des_pro["stage0_pass"] is False
    assert ev_des_pro["hygiene"]["n_pro_de_novo"] == 1

    # 2. argon_audit.py --check-round catches failed +ctl (ASSAY_INVALID, exit 3) and accepts valid Wave 16 TSV
    bad_tsv = tmp_path / "bad_stage0.tsv"
    bad_tsv.write_text(
        "cand_id\trecipe_id\tis_control\tcontrol_role\tstatus\tstage0_pass\n"
        "ctl_pos_1kjl_gal3c\tcontrol_pos\tTrue\tpos_ctl\tFAIL\tFalse\n"
        "ctl_neg_15c1_unfolded\tcontrol_neg\tTrue\tneg_ctl\tFAIL\tFalse\n"
        "w16_16a_cand1\t16a_cterm_n174a\tFalse\t\tPASS\tTrue\n",
        encoding="utf-8",
    )
    verdict_bad, issues_bad, _ = argon_audit.check_round_tsv(bad_tsv, round_profile="auto", min_pass_count=1)
    assert verdict_bad == "ASSAY_INVALID"
    assert any(i.rule == "ASSAY_INVALID" and "ctl_pos_1kjl_gal3c" in i.message for i in issues_bad)

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "agents/argon-reviewer/tools/argon_audit.py"), "--check-round", str(bad_tsv)],
        text=True,
        capture_output=True,
    )
    assert proc.returncode == 3

    good_tsv = tmp_path / "good_stage0.tsv"
    good_tsv.write_text(
        "cand_id\trecipe_id\tis_control\tcontrol_role\tstatus\tstage0_pass\n"
        "ctl_pos_1kjl_gal3c\tcontrol_pos\tTrue\tpos_ctl\tPASS\tTrue\n"
        "ctl_neg_15c1_unfolded\tcontrol_neg\tTrue\tneg_ctl\tFAIL\tFalse\n"
        "w16_16a_cand1\t16a_cterm_n174a\tFalse\t\tPASS\tTrue\n",
        encoding="utf-8",
    )
    verdict_good, _, stats_good = argon_audit.check_round_tsv(good_tsv, round_profile="auto", min_pass_count=1)
    assert verdict_good == "ACCEPTED"
    assert stats_good["profile"] == "wave16"
    assert stats_good["passing_candidates"] == 1

    # Complex TSV: passing -ctl must also trigger ASSAY_INVALID
    bad_cplx = tmp_path / "bad_complex.tsv"
    bad_cplx.write_text(
        "cand_id\trecipe_id\tis_control\tcontrol_role\tpanel_pass\tpos_pass\n"
        "w14c_tb_gal3_n174a_h9_cctri\tcontrol_pos\tTrue\tpos_ctl\tTrue\tTrue\n"
        "7A_ctl\tcontrol_neg\tTrue\tneg_ctl\tTrue\tTrue\n"
        "w16_16a_cand1_cctri\t16a_cterm_n174a\tFalse\t\tTrue\tTrue\n",
        encoding="utf-8",
    )
    v_cplx, _, _ = argon_audit.check_round_tsv(bad_cplx, round_profile="auto", min_pass_count=1)
    assert v_cplx == "ASSAY_INVALID"
    assert hasattr(w16r, "run_wave16_overnight")


def test_wave16_16b_bb_ranking_and_compaction_metrics(tmp_path: Path) -> None:
    """Verify `frac_d_le_8A_s36`, `c8_s36`, `designed_rg_A` and `16-B`/`16-A` BB ranking prefer compact S3-S6 packing."""
    import wave16_overnight_runner as w16r

    # 1. Synthetic CIF check on filter_wave16_rfd4_backbone_bb_cb
    mf = w16.prepare_all_wave16_rfd4_inputs(out_dir=tmp_path / "inputs")
    rec_16a = mf["recipes"]["16a_cterm_n174a"]
    bb_cif = tmp_path / "bb_16a.cif"
    # Build chain A (dummy) + chain B with S3-S6 + compact helix
    motif = w16.extract_1kjl_s3_s6_and_gal(pdb_1kjl=w16.DEFAULT_1KJL_PDB, gal3_mutant="N174A", include_leaving_o1=False)
    lines = [
        "data_bb_16a",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.auth_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.pdbx_formal_charge",
        "_atom_site.auth_asym_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    aid = 1
    # Minimal target chain A at far distance
    for an, el, xyz in (("N", "N", (-50.0, 0.0, 0.0)), ("CA", "C", (-49.0, 0.0, 0.0)), ("C", "C", (-48.0, 0.0, 0.0)), ("O", "O", (-48.0, 1.0, 0.0))):
        lines.append(f"ATOM {aid} {el} {an} . ALA A 1 549 549 ? {xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 1.00 90.0 ? A 1")
        aid += 1
    s36_ca = []
    for r_i, (_old_r, comp, atoms) in enumerate(motif["residues"], start=1):
        for el, an, xyz in atoms:
            lines.append(f"ATOM {aid} {el} {an} . {comp} B 2 {r_i} {r_i} ? {xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 1.00 90.0 ? B 1")
            if an == "CA":
                s36_ca.append(xyz)
            aid += 1
    anchor = np.mean(np.asarray(s36_ca), axis=0)
    for d_i in range(20):
        rnum = len(motif["residues"]) + 1 + d_i
        # Pack first 10 residues right next to S3-S6 center, rest slightly further
        offset = np.array([3.5, (d_i % 5) * 1.5, (d_i // 5) * 3.0], dtype=float)
        base = anchor + offset
        for an, el, dx in (("N", "N", (-0.8, 0.0, 0.0)), ("CA", "C", (0.0, 0.0, 0.0)), ("C", "C", (0.8, 0.0, 0.0)), ("O", "O", (0.8, 1.0, 0.0)), ("CB", "C", (0.0, 1.0, 0.5))):
            p = base + np.asarray(dx)
            lines.append(f"ATOM {aid} {el} {an} . ALA B 2 {rnum} {rnum} ? {p[0]:.3f} {p[1]:.3f} {p[2]:.3f} 1.00 90.0 ? B 1")
            aid += 1
    lines.append("#")
    bb_cif.write_text("\n".join(lines) + "\n", encoding="utf-8")

    rep = w16.filter_wave16_rfd4_backbone_bb_cb(bb_cif, recipe=rec_16a)
    assert rep["c8_s36"] > 0
    assert 0.0 < rep["frac_d_le_8A_s36"] <= 1.0
    assert rep["designed_rg_A"] is not None and rep["designed_rg_A"] > 0.0

    # 2. 16-B ranking prefers compact S3-S6-packed moderate s4_c60 over extended noodle (s4_c60=866, frac=0.08)
    noodle = {
        "backbone_cif": "noodle.cif",
        "sushi4_designed_bb_cb_c60": 866,
        "frac_d_le_8A_s36": 0.08,
        "designed_rg_A": 19.2,
        "core_cf_bb_cb_c45": 0,
        "min_dist_fuc_A": 10.0,
    }
    compact_16b = {
        "backbone_cif": "compact.cif",
        "sushi4_designed_bb_cb_c60": 273,
        "frac_d_le_8A_s36": 0.44,
        "designed_rg_A": 15.97,
        "core_cf_bb_cb_c45": 0,
        "min_dist_fuc_A": 10.0,
    }
    borderline = {
        "backbone_cif": "borderline.cif",
        "sushi4_designed_bb_cb_c60": 200,
        "frac_d_le_8A_s36": 0.30,
        "designed_rg_A": 14.5,
        "core_cf_bb_cb_c45": 0,
        "min_dist_fuc_A": 10.0,
    }
    ranked_16b = sorted([noodle, borderline, compact_16b], key=lambda r: w16r._bb_rank_key("16b_cterm_n174a", r))
    assert [r["backbone_cif"] for r in ranked_16b] == ["compact.cif", "borderline.cif", "noodle.cif"]

    # 3. 16-A ranking prefers higher frac_d_le_8A_s36 then lower designed_rg_A
    ranked_16a = sorted([noodle, borderline, compact_16b], key=lambda r: w16r._bb_rank_key("16a_cterm_n174a", r))
    assert [r["backbone_cif"] for r in ranked_16a] == ["compact.cif", "borderline.cif", "noodle.cif"]


def test_wave16_stage4_hd_stage5_cs5_json_and_proportional_alloc(tmp_path: Path) -> None:
    """Smoke-test Stage 4 `2x hd` + Stage 5 `cs5` 5-state JSON building, trimerization, controls & proportional Stage-0 quota."""
    import wave16_overnight_runner as w16r
    import run_wave14b_trivalent_designs as w14b
    import run_wave14b_5state_counterscreen as cs5

    # 1. Proportional Stage-0 quota (128:128:96:96 -> ~69:69:51:51 = 240)
    recs = ("16a_cterm_n174a", "16a_split_nc_n174a", "16b_cterm_n174a", "16b_split_nc_n174a")
    bb_counts = {"16a_cterm_n174a": 128, "16a_split_nc_n174a": 128, "16b_cterm_n174a": 96, "16b_split_nc_n174a": 96}
    pool = [{"cand_id": f"{rid}_{i}", "recipe_id": rid} for rid in recs for i in range(80)]
    picked = w16r._allocate_proportional_stage0(pool, recs, bb_counts, 240)
    assert len(picked) == 240
    counts_by_rec = {rid: sum(1 for r in picked if r["recipe_id"] == rid) for rid in recs}
    assert counts_by_rec == {"16a_cterm_n174a": 69, "16a_split_nc_n174a": 69, "16b_cterm_n174a": 51, "16b_split_nc_n174a": 51}

    # 2. Stage 4 2x homodimer + Stage 5 CC-Tri-ABC + cs5 5-state complex JSON builder smoke test
    mono_seq = w16.GAL3_S3_S6_N174A_SEQ + ("EAEAAAK" * 7)
    apo_j, dim_j = w16.build_wave16_stage0_apo_and_homodimer_jsons(
        cand_id="w16_16b_smoke",
        sequence=mono_seq,
        gal3_mutant="N174A",
        gal3_msa_json=w16.DEFAULT_GAL3_MSA_JSON,
        msa_json_099=None,
        seed=42,
    )
    assert dim_j["name"] == "w16_16b_smoke_homodimer_2x"
    assert dim_j["sequences"][0]["protein"]["id"] == ["A", "B"]
    assert dim_j["sequences"][0]["protein"]["pairedMsa"] == ""
    assert apo_j["sequences"][0]["protein"]["templates"] == []

    cctri_cand = w16.assemble_wave16_cctri_abc(
        cand_id="w16_16b_smoke_cctri",
        track="track_16b",
        subunit1_seq=mono_seq,
        gal3_mutant="N174A",
        gal3_msa_json=w16.DEFAULT_GAL3_MSA_JSON,
        msa_json_099=None,
    )
    cctri_cand.update({"recipe_id": "16b_cterm_n174a", "is_control": False, "control_role": "", "requires_sushi4_lock": True})
    assert [c["chain_id"] for c in cctri_cand["binder_chains"]] == ["B", "C", "D"]
    assert cctri_cand["hygiene"]["hygiene_ok"] is True

    # Controls (+ctl w14c_tb_gal3_n174a_h9_cctri and -ctl 7A_ctl with masked pocket columns)
    ctls = w16r._build_complex_controls(gal3_msa_json=w16.DEFAULT_GAL3_MSA_JSON)
    assert [c["cand_id"] for c in ctls] == ["w14c_tb_gal3_n174a_h9_cctri", "7A_ctl"]
    msa_7a_lines = ctls[1]["binder_chains"][0]["unpairedMsa"].splitlines()
    assert msa_7a_lines[1].startswith(w16.GAL3C_7A_CTL_SEQ)
    # Homolog row must mask the 7 pocket columns to '-'
    hom_cols = "".join(ch for ch in msa_7a_lines[3] if not ch.islower())
    assert all(hom_cols[idx] == "-" for idx in w16.GAL3C_7A_MASK_IDX0)

    n624_info = w14b.load_verified_s4s5_8ser_target()
    n523_info = cs5.load_verified_n523_ctld_3ser_target()
    for st in ("pos_n624_a3g3f", "n624_a3g1f", "n624_a3g0f", "n624_a4g2f_iso1", "n523_ctld_a3g3f", "n624_bare"):
        jp = tmp_path / "cs5_jsons" / f"{cctri_cand['cand_id']}_{st}.json"
        pl = w16r._emit_complex_state_json(
            out_path=jp,
            cand=cctri_cand,
            state_name=st,
            n624_info=n624_info,
            n523_info=n523_info,
            seed=101,
        )
        assert jp.exists()
        assert pl["dialect"] == "alphafold3"
        assert pl["name"] == f"w16_16b_smoke_cctri_{st}".lower()
        prot_entries = [s["protein"] for s in pl["sequences"] if "protein" in s]
        assert [p["id"] for p in prot_entries] == ["A", "B", "C", "D"]
        assert all(p["pairedMsa"] == "" and p["templates"] == [] for p in prot_entries)
        if st != "n624_bare":
            assert len(pl["bondedAtomPairs"]) > 0


def test_score_wave16_complex_state_keys_and_pos_gates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: `score_wave16_complex_state` reads `ch_pi_trp_tyr_gal` + `binder_target_iptm` and enforces pos gates."""
    import run_wave14b_5state_counterscreen as cs5

    dummy_cif = tmp_path / "dummy.cif"
    dummy_cif.write_text("data_dummy\n#\n", encoding="utf-8")
    dummy_sum = tmp_path / "dummy_summary.json"
    dummy_sum.write_text(json.dumps({"ranking_score": 0.9}), encoding="utf-8")

    mock_res_store: dict[str, Any] = {}
    mock_o4_store: dict[str, Any] = {}

    def fake_score_5state(
        struct_path: Path,
        summary_json: Path | dict[str, Any],
        *,
        confidences_json: Path | dict[str, Any] | None = None,
        af3_json: Path | dict[str, Any] | None = None,
        binder_chains: tuple[str, ...] | list[str] = ("B",),
        target_chain: str = "A",
        full_bare_map: Any = None,
    ) -> dict[str, Any]:
        return dict(mock_res_store)

    def fake_load_structure(
        path: Path,
        *,
        target_chain: str = "A",
        binder_chain: str = "B",
        glycan_chain_ids: Any = None,
    ) -> SimpleNamespace:
        return SimpleNamespace(all_chains={})

    def fake_o4_geom(
        cx: Any,
        gal_arm_chains: dict[str, str | None],
        binder_chains: tuple[str, ...] | list[str],
        *,
        max_dist_A: float = 3.2,
        min_angle_deg: float = 95.0,
    ) -> dict[str, Any]:
        return dict(mock_o4_store)

    monkeypatch.setattr(cs5, "score_5state_af3_result", fake_score_5state)
    monkeypatch.setattr(w16.structure, "load_structure", fake_load_structure)
    monkeypatch.setattr(w16, "_compute_gal_o4_hbond_geometry", fake_o4_geom)

    # 1. +ctl (3/3 Gal, 3/3 CH-pi via ch_pi_trp_tyr_gal, 0 Fuc, 0 clash) -> PASS
    mock_res_store.clear()
    mock_res_store.update(
        {
            "glycan_role_resolution": {"gal_arm_chains": {"L": "L", "M": "M", "N": "N"}},
            "n_broken_glycan_bonds": 0,
            "n_gals_engaged_c45": 3,
            "ch_pi_trp_tyr_gal": 3,
            "n_gals_chpi_43A": 3,
            "core_fuc_c45": 0,
            "core_cf_c45": 5,
            "full_bare_clash_3A": 0,
            "gal_o34_min_dist_A": {"L": 2.59, "M": 2.67, "N": 2.47},
            "binder_target_iptm": 0.13,
            "per_gal_iptm": {"L": 0.65, "M": 0.64, "N": 0.66},
        }
    )
    mock_o4_store.clear()
    mock_o4_store.update({"per_arm": {}, "o4_hbond_ok": True})

    pos_ctl = w16.score_wave16_complex_state(
        state_name="pos_n624_a3g3f",
        struct_path=dummy_cif,
        summary_json=dummy_sum,
        binder_chains=("B", "C", "D"),
    )
    assert pos_ctl["state_pass"] is True
    assert pos_ctl["ch_pi_trp_tyr_gal"] == 3
    assert pos_ctl["binder_target_iptm"] == pytest.approx(0.13)
    assert pos_ctl["min_gal_o34_dist_A"] == pytest.approx(2.47)
    assert pos_ctl["gal_o34_steric_close_contact_DIAGNOSTIC"] is False

    # 2. Steric close-contact diagnostic (< 1.8 A) flagged without breaking score output
    mock_res_store["gal_o34_min_dist_A"] = {"L": 2.50, "M": 2.16, "N": 1.15}
    close_sc = w16.score_wave16_complex_state(
        state_name="pos_n624_a3g3f",
        struct_path=dummy_cif,
        summary_json=dummy_sum,
        binder_chains=("B", "C", "D"),
    )
    assert close_sc["min_gal_o34_dist_A"] == pytest.approx(1.15)
    assert close_sc["gal_o34_steric_close_contact_DIAGNOSTIC"] is True

    # 3. Fallback to n_gals_chpi_43A when ch_pi_trp_tyr_gal absent; ch_pi < 3 fails; core_cf_c45 > 12 fails; core_fuc_c45 > 0 fails
    mock_res_store.pop("ch_pi_trp_tyr_gal")
    mock_res_store["n_gals_chpi_43A"] = 3
    assert w16.score_wave16_complex_state(
        state_name="pos_n624_a3g3f", struct_path=dummy_cif, summary_json=dummy_sum, binder_chains=("B", "C", "D")
    )["state_pass"] is True

    mock_res_store["n_gals_chpi_43A"] = 2
    assert w16.score_wave16_complex_state(
        state_name="pos_n624_a3g3f", struct_path=dummy_cif, summary_json=dummy_sum, binder_chains=("B", "C", "D")
    )["state_pass"] is False

    mock_res_store["n_gals_chpi_43A"] = 3
    mock_res_store["core_cf_c45"] = 13
    assert w16.score_wave16_complex_state(
        state_name="pos_n624_a3g3f", struct_path=dummy_cif, summary_json=dummy_sum, binder_chains=("B", "C", "D")
    )["state_pass"] is False

    mock_res_store["core_cf_c45"] = 0
    mock_res_store["core_fuc_c45"] = 1
    assert w16.score_wave16_complex_state(
        state_name="pos_n624_a3g3f", struct_path=dummy_cif, summary_json=dummy_sum, binder_chains=("B", "C", "D")
    )["state_pass"] is False

    # 4. -ctl (0 Gal, 0 CH-pi, 10 Fuc, 39 clash) -> FAIL
    mock_res_store.update(
        {
            "n_gals_engaged_c45": 0,
            "ch_pi_trp_tyr_gal": 0,
            "n_gals_chpi_43A": 0,
            "core_fuc_c45": 10,
            "core_cf_c45": 0,
            "full_bare_clash_3A": 39,
            "gal_o34_min_dist_A": {"L": 4.43, "M": 15.93, "N": 19.70},
            "binder_target_iptm": 0.10,
            "per_gal_iptm": {"L": 0.04, "M": 0.03, "N": 0.04},
        }
    )
    mock_o4_store["o4_hbond_ok"] = False
    neg_ctl = w16.score_wave16_complex_state(
        state_name="pos_n624_a3g3f",
        struct_path=dummy_cif,
        summary_json=dummy_sum,
        binder_chains=("B", "C", "D"),
    )
    assert neg_ctl["state_pass"] is False

    # 5. n624_bare reads binder_target_iptm
    mock_res_store.update({"n_broken_glycan_bonds": 0, "binder_target_iptm": 0.62})
    bare_fail = w16.score_wave16_complex_state(
        state_name="n624_bare", struct_path=dummy_cif, summary_json=dummy_sum, binder_chains=("B", "C", "D")
    )
    assert bare_fail["state_pass"] is False
    mock_res_store["binder_target_iptm"] = 0.25
    bare_pass = w16.score_wave16_complex_state(
        state_name="n624_bare", struct_path=dummy_cif, summary_json=dummy_sum, binder_chains=("B", "C", "D")
    )
    assert bare_pass["state_pass"] is True


