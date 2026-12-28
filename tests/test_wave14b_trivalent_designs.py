"""Unit tests for Wave 14B/14C Track B trimers (`run_wave14b_trivalent_designs.py`) and 5-state counter-screen (`run_wave14b_5state_counterscreen.py`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
GLYCO_SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(GLYCO_SCRIPTS_DIR), str(HALL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import predictor  # noqa: E402
import run_wave14b_5state_counterscreen as cs5  # noqa: E402
import run_wave14b_trivalent_designs as w14b  # noqa: E402


def test_verified_targets_n624_and_n523_pass_cut_scar_gate_with_real_msas() -> None:
    n624_info = w14b.load_verified_s4s5_8ser_target()
    assert len(n624_info["target_seq"]) == 178
    assert n624_info["target_seq"][50:53] == "NGT"
    assert n624_info["cut_scar_audit"]["checked"] is True
    assert n624_info["cut_scar_audit"]["unmitigated_n_newly_buried_hyd"] == 0
    assert n624_info["cut_scar_audit"]["msa_checked"] is True
    assert n624_info["n_homolog_rows"] >= 100

    n523_info = cs5.load_verified_n523_ctld_3ser_target(full_bare_json=None)
    assert len(n523_info["target_seq"]) == 139
    assert n523_info["target_seq"][88:91] == "NLT"
    assert n523_info["cut_scar_audit"]["checked"] is True
    assert n523_info["cut_scar_audit"]["unmitigated_n_newly_buried_hyd"] == 0
    assert n523_info["cut_scar_audit"]["unmitigated_delta_hyd_sasa_A2"] <= 20.0
    assert n523_info["cut_scar_audit"]["msa_checked"] is True
    assert n523_info["n_homolog_rows"] >= 100


def test_real_msa_loaders_abort_on_missing_or_one_row_dummy_msa(tmp_path: Path) -> None:
    # 1) Missing N523 MSA aborts
    with pytest.raises((FileNotFoundError, ValueError)):
        cs5.load_verified_n523_ctld_3ser_target(
            n523_msa_json=tmp_path / "missing.json", full_bare_json=tmp_path / "also_missing.json"
        )

    # 2) 1-row N523 dummy MSA aborts
    t_seq = cs5.load_verified_n523_ctld_3ser_target(full_bare_json=None)["target_seq"]
    one_row_n523 = tmp_path / "one_row_n523.json"
    one_row_n523.write_text(
        json.dumps(
            {
                "sequences": [
                    {"protein": {"id": "A", "sequence": t_seq, "unpairedMsa": f">q\n{t_seq}\n"}}
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="homolog rows"):
        cs5.load_verified_n523_ctld_3ser_target(n523_msa_json=one_row_n523, full_bare_json=None)

    # 3) 1-row Gal-3 and ASGPR MSAs abort
    one_row_g3 = tmp_path / "one_row_g3.json"
    one_row_g3.write_text(
        json.dumps(
            {
                "sequences": [
                    {
                        "protein": {
                            "id": "A",
                            "sequence": w14b.GAL3C_C173S_SEQ,
                            "unpairedMsa": f">q\n{w14b.GAL3C_C173S_SEQ}\n",
                        }
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="dummy MSAs forbidden"):
        w14b.build_gal3_chimeric_msa_fields(gal3_mut_key="WT", gal3_msa_json=one_row_g3)

    one_row_as = tmp_path / "one_row_as.json"
    one_row_as.write_text(
        json.dumps(
            {
                "sequences": [
                    {
                        "protein": {
                            "id": "A",
                            "sequence": w14b.ASGPR_H1_153_280_SEQ,
                            "unpairedMsa": f">q\n{w14b.ASGPR_H1_153_280_SEQ}\n",
                        }
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="dummy MSAs forbidden"):
        w14b.build_asgpr_msa_fields(asgpr_msa_json=one_row_as)


def test_track_b_12_trimers_canonical_1kjl_real_msas_and_toy_code_removed() -> None:
    # Ensure all toy/recycled Track A & Track C functions/strings are deleted
    for dead_attr in (
        "build_track_a_candidates",
        "build_track_c_candidates",
        "_TRACK_C_PROTOTYPES",
        "_ALPHA_GAL_L_CAPS",
        "_ALPHA_GAL_N_ARMS",
        "_SUSHI4_POLAR_TAILS",
        "HETERO_E3_SEQ",
        "HETERO_K3_SEQ",
    ):
        assert not hasattr(w14b, dead_attr), f"Toy/heterodimer attribute still present: {dead_attr}"

    # Verify canonical 1KJL Gal-3 C173S sequence (starts with PLIVPY, zero +E163b bulge)
    assert len(w14b.GAL3C_C173S_SEQ) == 138
    assert w14b.GAL3C_C173S_SEQ.startswith("PLIVPY")
    assert "FNENNR" in w14b.GAL3C_C173S_SEQ
    assert "FENENNR" not in w14b.GAL3C_C173S_SEQ
    assert w14b.GAL3C_C173S_SEQ[60] == "S"  # C173S at 1-based pos 61
    assert w14b.GAL3C_C173S_SEQ.count("C") == 0
    assert w14b.GAL3C_C173S_SEQ.count("P") == 10

    cands = w14b.build_track_b_candidates()
    assert len(cands) == 12
    gal3_cands = [c for c in cands if c["architecture"] == "c3_homotrimer_gal3"]
    asgpr_cands = [c for c in cands if c["architecture"] == "c3_homotrimer_asgpr"]
    hd_cands = [c for c in cands if "heterodimer" in c["architecture"]]
    assert len(gal3_cands) == 6
    assert len(asgpr_cands) == 6
    assert len(hd_cands) == 0

    # Both short (4-6 aa) and medium (8-10 aa) hinges present in both families
    assert any(4 <= c["hinge_len"] <= 6 for c in gal3_cands)
    assert any(8 <= c["hinge_len"] <= 10 for c in gal3_cands)
    assert any(4 <= c["hinge_len"] <= 6 for c in asgpr_cands)
    assert any(8 <= c["hinge_len"] <= 10 for c in asgpr_cands)

    # Check Gal-3 C173S R144S chimeric MSA padding & masking
    r144 = next(c for c in gal3_cands if c["gal3_mutant"] == "R144S")
    b_entry = r144["binder_chains"][0]
    assert b_entry["sequence"].count("C") == 0
    assert b_entry["sequence"][31] == "S"  # R144S at 0-idx 31 (144 - 113)
    assert r144["msa_homolog_rows"] >= 100
    recs = predictor.parse_a3m(b_entry["unpairedMsa"])
    assert len(recs) > 100
    assert recs[0][1] == b_entry["sequence"]
    tail_len = len(b_entry["sequence"]) - len(w14b.GAL3C_C173S_SEQ)
    for _, h_row in recs[1:25]:
        cols = [ch for ch in h_row if not ch.islower()]
        assert len(cols) == len(b_entry["sequence"])
        assert cols[31] == "-"
        assert "".join(cols[-tail_len:]) == "-" * tail_len

    # Check ASGPR H1 C3 trimers: real MSA (>=50 homologs), 6 Cys = 3 disulfides, 9x CA in AF3 JSON
    t_info = w14b.load_verified_s4s5_8ser_target()
    as_c = asgpr_cands[0]
    assert as_c["msa_homolog_rows"] >= 50
    assert as_c["n_ca2_ions"] == 9
    assert as_c["hygiene"]["total_cys"] == 6
    pl = w14b.build_wave14b_af3_json(
        name="test_asgpr_trimer",
        target_info=t_info,
        binder_chains=as_c["binder_chains"],
        glycoform="A3G3F",
        n_ca2_ions=as_c["n_ca2_ions"],
        seed=101,
    )
    ca_ligs = [e for e in pl["sequences"] if e.get("ligand", {}).get("ccdCodes") == ["CA"]]
    gly_ligs = [e for e in pl["sequences"] if "ligand" in e and e["ligand"]["ccdCodes"] != ["CA"]]
    assert len(ca_ligs) == 9
    assert len(gly_ligs) == 12
    assert len(pl["bondedAtomPairs"]) == 12


def test_dynamic_glycan_role_resolution_for_trimer_and_a4g2f(tmp_path: Path) -> None:
    # Build synthetic AF3 CIF for a C3 trimer (B,C,D binder; E..P 12-sugar A3G3F where FUC=G and Gal-L/M/N=N,O,P!)
    # AND test A4G2F-Iso1 / A4G2F-Iso2 bondedAtomPairs mapping!
    n624_info = w14b.load_verified_s4s5_8ser_target()
    gal3_cands = [c for c in w14b.build_track_b_candidates() if c["architecture"] == "c3_homotrimer_gal3"]
    trimer = gal3_cands[0]
    trimer_pl = w14b.build_wave14b_af3_json(
        name="trimer_pos", target_info=n624_info, binder_chains=trimer["binder_chains"], glycoform="A3G3F"
    )
    # Build a synthetic PDB matching trimer chains A, B..D, and glycan E..P with FUC on G and GAL on N,O,P!
    lines: list[str] = [
        "ATOM      1  CA  ASN A  51       0.000   0.000   0.000  1.00 20.00           C\n",
        "ATOM      2  ND2 ASN A  51       0.000   0.000   1.500  1.00 20.00           N\n",
    ]
    ser = 3
    sugar_coords = {
        "E": ("NAG", np.array([0.0, 0.0, 3.0])),
        "F": ("NAG", np.array([0.0, 0.0, 6.0])),
        "G": ("FUC", np.array([0.0, 0.0, -25.0])),  # FUC is G (NOT E!)
        "H": ("BMA", np.array([0.0, 0.0, 9.0])),
        "I": ("MAN", np.array([2.0, 0.0, 12.0])),
        "J": ("MAN", np.array([-2.0, 0.0, 12.0])),
        "K": ("NAG", np.array([5.0, 0.0, 14.0])),
        "L": ("NAG", np.array([0.0, 5.0, 14.0])),
        "M": ("NAG", np.array([-5.0, 0.0, 14.0])),
        "N": ("GAL", np.array([12.0, 0.0, 16.0])),   # Gal-L is N!
        "O": ("GAL", np.array([0.0, 12.0, 16.0])),   # Gal-M is O!
        "P": ("GAL", np.array([-12.0, 0.0, 16.0])),  # Gal-N is P!
    }
    for cid, (rn, pt) in sugar_coords.items():
        for k, off in enumerate([(0.0, 0.0, 0.0), (1.4, 0.0, 0.0), (0.0, 1.4, 0.0)]):
            lines.append(
                f"HETATM{ser:5d}  C{k+1:<2d} {rn:>3s} {cid:1s}   1    "
                f"{pt[0]+off[0]:8.3f}{pt[1]+off[1]:8.3f}{pt[2]+off[2]:8.3f}  1.00 20.00           C\n"
            )
            ser += 1
    # Place binder chains B, C, D next to N, O, P respectively (and far from G FUC!)
    for bcid, pt in [
        ("B", np.array([12.0, 0.0, 19.6])),
        ("C", np.array([0.0, 12.0, 19.6])),
        ("D", np.array([-12.0, 0.0, 19.6])),
    ]:
        rn = "TRP" if bcid == "B" else "TYR"
        for an, off in [("CA", (0.0, 0.0, 0.0)), ("CB", (0.0, 0.0, 0.5))]:
            lines.append(
                f"ATOM  {ser:5d}  {an:<3s} {rn:>3s} {bcid:1s}   1    "
                f"{pt[0]+off[0]:8.3f}{pt[1]+off[1]:8.3f}{pt[2]+off[2]:8.3f}  1.00 20.00           C\n"
            )
            ser += 1
    lines.append("END\n")
    pdb_p = tmp_path / "trimer_3gal.pdb"
    pdb_p.write_text("".join(lines), encoding="utf-8")

    sc = w14b.score_wave14b_complex_structure(
        pdb_p, binder_chains=("B", "C", "D"), af3_json=trimer_pl
    )
    roles = sc["glycan_role_resolution"]
    assert roles["fuc_chains"] == ["G"]
    assert roles["gal_arm_chains"] == {"L": "N", "M": "O", "N": "P"}
    assert sc["n_gals_engaged_c45"] == 3
    assert sc["core_fuc_c45"] == 0
    assert sc["ch_pi_trp_tyr_gal"] >= 2

    # Check A4G2F-Iso1 & Iso2 bondedAtomPairs role resolution (monomer B -> glycans C..N)
    n523_info = cs5.load_verified_n523_ctld_3ser_target(full_bare_json=None)
    dummy_cand = {"cand_id": "dummy", "n_ca2_ions": 0, "binder_chains": [{"chain_id": "B", "sequence": "A" * 50}]}
    panel = cs5.build_5state_counterscreen_panel_for_candidate(
        dummy_cand, n624_target_info=n624_info, n523_target_info=n523_info
    )
    # Build minimal dummy PDB with monomer B + C..N where M=GAL and N=GAL
    iso_lines = [lines[0], lines[1]]
    s2 = 3
    for idx_c, cid in enumerate("CDEFGHIJKLMN"):
        ccd = panel["n624_a4g2f_iso1"]["sequences"][2 + idx_c]["ligand"]["ccdCodes"][0]
        iso_lines.append(
            f"HETATM{s2:5d}  C1  {ccd:>3s} {cid:1s}   1    {idx_c*4.0:8.3f}{0.0:8.3f}{10.0:8.3f}  1.00 20.00           C\n"
        )
        s2 += 1
    iso_lines.append(f"ATOM  {999:5d}  CA  ALA B   1    {0.0:8.3f}{0.0:8.3f}{20.0:8.3f}  1.00 20.00           C\nEND\n")
    iso_pdb = tmp_path / "iso.pdb"
    iso_pdb.write_text("".join(iso_lines), encoding="utf-8")

    sc_iso1 = w14b.score_wave14b_complex_structure(iso_pdb, af3_json=panel["n624_a4g2f_iso1"])
    assert sc_iso1["glycan_role_resolution"]["gal_arm_chains"] == {"L": "M", "M": "N", "N": None}

    sc_iso2 = w14b.score_wave14b_complex_structure(iso_pdb, af3_json=panel["n624_a4g2f_iso2"])
    assert sc_iso2["glycan_role_resolution"]["gal_arm_chains"] == {"L": "M", "M": None, "N": "N"}

    # W11-63 regression: `thickness_near_N_A` is anchored to terminal-Gal ARM "N", not to the
    # glycosylation-site Asn. Glycoforms with no arm "N" have NO anchor, so the metric MUST be
    # None (missing), never 0.0 (a measured flat binder). Emitting 0.0 here previously produced a
    # spurious target-vs-decoy separation that was pure missing-arm artefact; see
    # docs/WAVE15_ASSAY_VALIDITY_AUDIT_2026-11-30.md section 4.
    assert sc_iso1["glycan_role_resolution"]["gal_arm_chains"]["N"] is None
    assert sc_iso1["thickness_near_N_A"] is None, (
        "A4G2F-Iso1 presents no Gal arm 'N', so thickness is unmeasurable and must be None, "
        "not a 0.0 sentinel that reads as a genuine measurement"
    )
    assert sc_iso1["thickness_anchor_arm"] is None

    # Iso2 DOES present arm "N" -> the quantity is measurable and must be a real float
    # (possibly 0.0, which then genuinely means "binder not over that arm").
    assert sc_iso2["glycan_role_resolution"]["gal_arm_chains"]["N"] == "N"
    assert isinstance(sc_iso2["thickness_near_N_A"], float)
    assert sc_iso2["thickness_anchor_arm"] == "N"

    # The 3-Gal target presents arm "N" (chain P) -> measurable.
    assert sc["thickness_anchor_arm"] == "N"
    assert isinstance(sc["thickness_near_N_A"], float)


def test_5state_counterscreen_per_gal_iptm_3d_gates_and_bundle(tmp_path: Path) -> None:
    n624_info = w14b.load_verified_s4s5_8ser_target()
    n523_info = cs5.load_verified_n523_ctld_3ser_target(full_bare_json=None)
    assert cs5.build_5state_counterscreen_panel_for_candidate(
        w14b.build_track_b_candidates()[0], n624_target_info=n624_info, n523_target_info=n523_info
    )["n523_ctld_a3g3f"]["bondedAtomPairs"][0][0] == ["A", 89, "ND2"]

    # Test per-Gal pair_iptm extraction with non-grouped token_chain_ids order
    chain_order = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N"]
    mat = [[0.0] * 14 for _ in range(14)]
    # Binder B (idx 1) engages L (idx 11)=0.78, M (idx 12)=0.74, N (idx 13)=0.80, E FUC (idx 4)=0.05
    mat[1][11], mat[1][12], mat[1][13], mat[1][4] = 0.78, 0.74, 0.80, 0.05
    ip = cs5.extract_pair_iptm_from_summary(
        {"chain_pair_iptm": mat},
        chain_order=chain_order,
        binder_chains=("B",),
        gal_arm_chains={"L": "L", "M": "M", "N": "N"},
        fuc_chains=("E",),
        stem_chains=("C", "D", "F", "G", "H", "I", "J", "K"),
    )
    assert ip["per_gal_iptm"] == {"L": 0.78, "M": 0.74, "N": 0.8}
    assert ip["core_fuc_iptm"] == 0.05
    assert ip["gal_iptm_mean"] == pytest.approx(0.7733, abs=1e-4)

    pass_scores = {
        "pos_n624_a3g3f": {
            "per_gal_iptm": {"L": 0.78, "M": 0.74, "N": 0.80},
            "n_gals_engaged_c45": 3,
            "core_fuc_c45": 0,
            "stem_glycan_iptm_max": 0.12,
        },
        "n624_a3g0f": {
            "per_gal_iptm": {"L": 0.0, "M": 0.0, "N": 0.0},
            "n_gals_engaged_c45": 0,
            "core_fuc_c45": 0,
            "stem_glycan_iptm_max": 0.14,
        },
        "n624_a3g1f": {
            "per_gal_iptm": {"L": 0.28, "M": 0.0, "N": 0.0},
            "gal_c45": {"L": 4, "M": 0, "N": 0},
            "n_gals_engaged_c45": 1,
            "core_fuc_c45": 0,
        },
        "n624_a4g2f_iso1": {
            "per_gal_iptm": {"L": 0.40, "M": 0.39, "N": 0.0},
            "gal_c45": {"L": 5, "M": 4, "N": 0},
            "n_gals_engaged_c45": 2,
            "core_fuc_c45": 0,
        },
        "n624_a4g2f_iso2": {
            "per_gal_iptm": {"L": 0.37, "M": 0.0, "N": 0.35},
            "gal_c45": {"L": 5, "M": 0, "N": 4},
            "n_gals_engaged_c45": 2,
            "core_fuc_c45": 0,
        },
        "n523_ctld_a3g3f": {
            "per_gal_iptm": {"L": 0.32, "M": 0.34, "N": 0.30},
            "n_gals_engaged_c45": 3,
            "core_fuc_c45": 0,
        },
    }
    ev_pass = cs5.evaluate_5state_counterscreen(pass_scores)
    assert ev_pass["all_5state_pass"] is True

    # Single-Gal-only fake hit (L=0.88, M=0.05, N=0.05, n_gals=1) MUST FAIL!
    one_gal_fake = {
        **pass_scores,
        "pos_n624_a3g3f": {
            "per_gal_iptm": {"L": 0.88, "M": 0.05, "N": 0.05},
            "n_gals_engaged_c45": 1,
            "core_fuc_c45": 0,
        },
    }
    ev_one_gal = cs5.evaluate_5state_counterscreen(one_gal_fake)
    assert ev_one_gal["pos_ok"] is False
    assert ev_one_gal["all_5state_pass"] is False

    # Pocket 3 non-empty on A4G2F-Iso1 MUST FAIL!
    leak_iso1 = {
        **pass_scores,
        "n624_a4g2f_iso1": {
            "per_gal_iptm": {"L": 0.40, "M": 0.39, "N": 0.10},
            "gal_c45": {"L": 5, "M": 4, "N": 2},
            "n_gals_engaged_c45": 2,
            "core_fuc_c45": 0,
        },
    }
    assert cs5.evaluate_5state_counterscreen(leak_iso1)["a4g2f_iso1_ok"] is False
    assert cs5.evaluate_5state_counterscreen(leak_iso1)["all_5state_pass"] is False

    # N523 off-site hit MUST FAIL!
    fail_n523 = {
        **pass_scores,
        "n523_ctld_a3g3f": {
            "per_gal_iptm": {"L": 0.72, "M": 0.70, "N": 0.68},
            "n_gals_engaged_c45": 3,
            "core_fuc_c45": 0,
        },
    }
    ev_fail_n523 = cs5.evaluate_5state_counterscreen(fail_n523)
    assert ev_fail_n523["site_selectivity_n624_over_n523_ok"] is False
    assert ev_fail_n523["all_5state_pass"] is False

    # End-to-end CPU dry-run bundle generation (12 Track B trimers -> 5-state counterscreen)
    prep_dir = tmp_path / "prep"
    manifest = w14b.build_wave14b_prep_bundle(out_dir=prep_dir)
    assert manifest["total_candidates"] == 12
    cs_dir = tmp_path / "cs"
    cs_rep = cs5.generate_counterscreen_bundle(
        design_manifest_json=prep_dir / "wave14b_design_manifest.json",
        out_dir=cs_dir,
        full_bare_json=None,
    )
    assert cs_rep["n_candidates"] == 12
    assert cs_rep["n624_msa_homolog_rows"] >= 100
    assert cs_rep["n523_msa_homolog_rows"] >= 100
    assert (cs_dir / "wave14b_5state_manifest.json").exists()


def test_o34_chpi_core_stem_bsa_and_track_b_stage1_scorer(tmp_path: Path) -> None:
    # Build synthetic monomer complex with A (Sushi4), B (Trp/Asp binder near Gal-L/M/N), and C..N A3G3F
    n624_info = w14b.load_verified_s4s5_8ser_target()
    dummy = {"cand_id": "test_b", "track": "track_b", "n_ca2_ions": 0, "binder_chains": [{"chain_id": "B", "sequence": "A" * 50}]}
    pos_pl = w14b.build_wave14b_af3_json(
        name="test_b_pos_n624_a3g3f",
        target_info=n624_info,
        binder_chains=[{"chain_id": c, "sequence": "A" * 50} for c in ("B", "C", "D")],
        glycoform="A3G3F",
    )
    # Minimal trimer PDB: E=NAG1, F=NAG2, G=FUC, H=BMA, I/J=MAN, K/L/M=NAG, N/O/P=GAL
    lines = [
        "ATOM      1  CA  ASN A  51       0.000   0.000   0.000  1.00 20.00           C\n",
        "ATOM      2  ND2 ASN A  51       0.000   0.000   1.500  1.00 20.00           N\n",
    ]
    ser = 3
    sugars = {
        "E": ("NAG", (0.0, 0.0, 3.0)),
        "F": ("NAG", (0.0, 0.0, 6.0)),
        "G": ("FUC", (0.0, 0.0, -25.0)),
        "H": ("BMA", (0.0, 0.0, 9.0)),
        "I": ("MAN", (2.0, 0.0, 12.0)),
        "J": ("MAN", (-2.0, 0.0, 12.0)),
        "K": ("NAG", (5.0, 0.0, 14.0)),
        "L": ("NAG", (0.0, 5.0, 14.0)),
        "M": ("NAG", (-5.0, 0.0, 14.0)),
        "N": ("GAL", (12.0, 0.0, 16.0)),
        "O": ("GAL", (0.0, 12.0, 16.0)),
        "P": ("GAL", (-12.0, 0.0, 16.0)),
    }
    for cid, (rn, pt) in sugars.items():
        for aname, off in [("C1", (0.0, 0.0, 0.0)), ("C4", (1.2, 0.0, 0.0)), ("O3", (0.0, 1.2, 0.0)), ("O4", (1.2, 1.2, 0.0))]:
            el = "O" if aname.startswith("O") else "C"
            lines.append(
                f"HETATM{ser:5d}  {aname:<3s} {rn:>3s} {cid:1s}   1    "
                f"{pt[0]+off[0]:8.3f}{pt[1]+off[1]:8.3f}{pt[2]+off[2]:8.3f}  1.00 20.00           {el}\n"
            )
            ser += 1
    # Place binder chains B, C, D with ASP OD1 <= 3.0 A from Gal O3/O4 and TRP CG <= 3.9 A from Gal C1
    for bcid, pt in [("B", (12.0, 1.2, 16.0)), ("C", (0.0, 13.2, 16.0)), ("D", (-12.0, 1.2, 16.0))]:
        lines.append(f"ATOM  {ser:5d}  OD1 ASP {bcid:1s}   1    {pt[0]:8.3f}{pt[1]:8.3f}{pt[2]+2.8:8.3f}  1.00 20.00           O\n"); ser += 1
        lines.append(f"ATOM  {ser:5d}  CG  TRP {bcid:1s}   2    {pt[0]:8.3f}{pt[1]-1.2:8.3f}{pt[2]+3.6:8.3f}  1.00 20.00           C\n"); ser += 1
    lines.append("END\n")
    pdb_p = tmp_path / "trimer_o34.pdb"
    pdb_p.write_text("".join(lines), encoding="utf-8")

    sc = w14b.score_wave14b_complex_structure(pdb_p, binder_chains=("B", "C", "D"), af3_json=pos_pl)
    assert sc["n_gals_engaged_c45"] == 3
    assert sc["n_gals_o34_33A"] == 3
    assert sc["ch_pi_trp_tyr_43A"] == 3
    assert sc["core_fuc_c45"] == 0
    assert sc["total_glycan_bsa_A2"] > 0.0
    assert sc["core_fuc_stem_bsa_pct"] < 5.0
    assert set(sc["glycan_role_resolution"]["core_cf_chains"]) == {"E", "F", "G", "H"}

    # Test extract_af3_confidence_metrics
    sum_p = tmp_path / "sum.json"
    conf_p = tmp_path / "conf.json"
    sum_p.write_text(json.dumps({"ptm": 0.81, "iptm": 0.72, "ranking_score": 0.75, "has_clash": 0.0}), encoding="utf-8")
    conf_p.write_text(json.dumps({"atom_plddts": [60.0, 90.0, 92.0], "atom_chain_ids": ["A", "B", "C"]}), encoding="utf-8")
    cm = w14b.extract_af3_confidence_metrics(sum_p, conf_p, binder_chains=("B", "C"))
    assert cm["ptm"] == 0.81
    assert cm["binder_plddt"] == 91.0

    # Verify Stage 2 scorer handles 6-state mmCIF + summary + confidences cleanly
    cif_lines = [
        "data_test\n",
        "loop_\n",
        "_atom_site.group_PDB\n",
        "_atom_site.id\n",
        "_atom_site.type_symbol\n",
        "_atom_site.label_atom_id\n",
        "_atom_site.label_comp_id\n",
        "_atom_site.label_asym_id\n",
        "_atom_site.label_seq_id\n",
        "_atom_site.Cartn_x\n",
        "_atom_site.Cartn_y\n",
        "_atom_site.Cartn_z\n",
        "ATOM 1 C CA ASN A 51 0.0 0.0 0.0\n",
        "ATOM 2 N ND2 ASN A 51 0.0 0.0 1.5\n",
        "ATOM 3 O OD1 ASP B 1 12.0 1.2 18.8\n",
        "ATOM 4 O OD1 ASP C 1 0.0 13.2 18.8\n",
        "ATOM 5 O OD1 ASP D 1 -12.0 1.2 18.8\n",
        "HETATM 6 C C1 GAL N 1 12.0 0.0 16.0\n",
        "HETATM 7 C C1 GAL O 1 0.0 12.0 16.0\n",
        "HETATM 8 C C1 GAL P 1 -12.0 0.0 16.0\n",
    ]
    cif_txt = "".join(cif_lines)
    cand_dummy = {"cand_id": "test_b", "track": "track_b", "binder_chains": [{"chain_id": c} for c in ("B", "C", "D")]}
    out_base = tmp_path / "af3_out"
    for st in cs5.COUNTERSCREEN_STATES:
        jd = out_base / f"test_b_{st}"
        jd.mkdir(parents=True, exist_ok=True)
        (jd / f"test_b_{st}_model.cif").write_text(cif_txt, encoding="utf-8")
        (jd / f"test_b_{st}_summary_confidences.json").write_text(
            json.dumps({"ptm": 0.7, "iptm": 0.6, "ranking_score": 0.65, "chain_pair_iptm": [[0.0] * 16 for _ in range(16)]}),
            encoding="utf-8",
        )
        (jd / f"test_b_{st}_confidences.json").write_text(
            json.dumps({"atom_plddts": [85.0] * 8, "atom_chain_ids": ["A", "A", "B", "C", "D", "N", "O", "P"], "token_chain_ids": ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P"]}),
            encoding="utf-8",
        )
    s2_res = cs5.score_stage2_5state_candidate(
        cand_dummy,
        state_inputs={"pos_n624_a3g3f": tmp_path / "missing.json"},
        af3_out_dirs=[out_base],
        full_bare_map=None,
    )
    assert s2_res["cand_id"] == "test_b"
    assert len(s2_res["states"]) == 6

    # Verify Stage 3 GLYCAM MD PDB prep across A3G3F, A4G2F-Iso1 (XMA/0YB), and A3G0F (0YB/2MA)
    n624_info = w14b.load_verified_s4s5_8ser_target()
    n523_info = cs5.load_verified_n523_ctld_3ser_target(full_bare_json=None)
    panel = cs5.build_5state_counterscreen_panel_for_candidate(
        cand_dummy | {"binder_chains": [{"chain_id": c, "sequence": "A" * 50} for c in ("B", "C", "D")]},
        n624_target_info=n624_info,
        n523_target_info=n523_info,
    )
    for st_key, exp_codes in [
        ("pos_n624_a3g3f", {"UYB", "4YB", "0fA", "VMB", "YMA", "2MA", "0LB"}),
        ("n624_a4g2f_iso1", {"UYB", "4YB", "0fA", "VMB", "YMA", "XMA", "0YB", "0LB"}),
        ("n624_a3g0f", {"UYB", "4YB", "0fA", "VMB", "YMA", "2MA", "0YB"}),
    ]:
        pl = panel[st_key]
        pl_p = tmp_path / f"{st_key}.json"
        pl_p.write_text(json.dumps(pl), encoding="utf-8")
        md_cif_lines = [ln for ln in cif_lines if not ln.startswith("HETATM")]  # A + B, C, D
        aid_n = 6
        for entry in pl["sequences"]:
            if "ligand" not in entry:
                continue
            gcid = entry["ligand"]["id"]
            ccd = entry["ligand"]["ccdCodes"][0]
            md_cif_lines.append(f"HETATM {aid_n} C C1 {ccd} {gcid} 1 0.0 0.0 0.0\n"); aid_n += 1
            md_cif_lines.append(f"HETATM {aid_n} O O2 {ccd} {gcid} 1 1.0 0.0 0.0\n"); aid_n += 1
            md_cif_lines.append(f"HETATM {aid_n} O O3 {ccd} {gcid} 1 0.0 1.0 0.0\n"); aid_n += 1
            md_cif_lines.append(f"HETATM {aid_n} O O4 {ccd} {gcid} 1 1.0 1.0 0.0\n"); aid_n += 1
            md_cif_lines.append(f"HETATM {aid_n} O O6 {ccd} {gcid} 1 0.0 0.0 1.0\n"); aid_n += 1
        mc_p = tmp_path / f"{st_key}.cif"
        mc_p.write_text("".join(md_cif_lines), encoding="utf-8")
        out_pdb = tmp_path / f"{st_key}_amber.pdb"
        prep_meta = cs5.prepare_stage3_md_pdb(mc_p, pl_p, out_pdb, binder_chains=("B", "C", "D"))
        assert set(prep_meta["glycam_codes"].values()) == exp_codes
        assert prep_meta["n_glycosidic_bonds"] == len(pl["bondedAtomPairs"])
        assert "NLN A  51" in out_pdb.read_text(encoding="utf-8")


def test_wave14d_scorer_bugfixes_and_track_b2_s4lock_variants(tmp_path: Path) -> None:
    # 1) Never match *_summary_confidences.json when globbing *_confidences.json (`b_plddt` must be real, never 0.0!)
    sdir = tmp_path / "seed-103_sample-0"
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "job_seed-103_sample-0_model.cif").write_text("data_m\n", encoding="utf-8")
    # Write summary_confidences FIRST alphabetically vs job_seed-103_sample-0_confidences.json
    (sdir / "job_seed-103_sample-0_summary_confidences.json").write_text(
        json.dumps(
            {
                "ptm": 0.32,
                "iptm": 0.21,
                "ranking_score": 0.34,
                "chain_pair_iptm": [
                    [0.58, 0.07, 0.06, 0.07],
                    [0.07, 0.74, 0.21, 0.21],
                    [0.06, 0.21, 0.74, 0.21],
                    [0.07, 0.21, 0.21, 0.74],
                ],
            }
        ),
        encoding="utf-8",
    )
    (sdir / "job_seed-103_sample-0_confidences.json").write_text(
        json.dumps(
            {
                "atom_plddts": [65.0, 82.0, 84.0, 86.0],
                "atom_chain_ids": ["A", "B", "C", "D"],
                "token_chain_ids": ["A", "B", "C", "D"],
            }
        ),
        encoding="utf-8",
    )
    resolved = w14b.find_af3_sample_files(sdir)
    assert resolved is not None
    assert resolved["confidences"].name == "job_seed-103_sample-0_confidences.json"
    cm = w14b.extract_af3_confidence_metrics(
        resolved["summary"], resolved["confidences"], binder_chains=("B", "C", "D")
    )
    assert cm["binder_plddt"] == pytest.approx(84.0, abs=1e-2)
    assert cm["iptm"] == pytest.approx(0.21, abs=1e-4)  # global / inter-trimer ipTM
    assert cm["target_chain_pair_iptm_max"] == pytest.approx(0.07, abs=1e-4)  # A<->B/C/D only!
    assert cm["inter_trimer_iptm_max"] == pytest.approx(0.21, abs=1e-4)
    with pytest.raises(ValueError, match="b_plddt=0.0"):
        w14b.extract_af3_confidence_metrics(resolved["summary"], resolved["summary"], binder_chains=("B", "C", "D"))

    # 2) Strict pass_3 enforces o34 == 3 AND chpi43 == 3 (`n_gal == 3` with o34=2, chpi43=2 is NOT pass_3!)
    flags_bad = w14b.evaluate_stage1_pass_flags(
        {
            "n_gals_engaged_c45": 3,
            "n_gals_o34_33A": 2,
            "n_gals_chpi_43A": 2,
            "full_bare_clash_3A": 0,
            "core_fuc_c45": 0,
            "core_fuc_stem_bsa_pct": 14.48,
        }
    )
    assert flags_bad["pass_ge2"] is True
    assert flags_bad["pass_3"] is False
    flags_good = w14b.evaluate_stage1_pass_flags(
        {
            "n_gals_engaged_c45": 3,
            "n_gals_o34_33A": 3,
            "n_gals_chpi_43A": 3,
            "full_bare_clash_3A": 0,
            "core_fuc_c45": 0,
            "core_fuc_stem_bsa_pct": 0.0,
        }
    )
    assert flags_good["pass_ge2"] is True
    assert flags_good["pass_3"] is True

    # 3) evaluate_5state_counterscreen compares identical metrics (`mean` vs `mean`, never `mean` vs `max_n523`)
    r144s_like = {
        "pos_n624_a3g3f": {
            "per_gal_iptm": {"L": 0.72, "M": 0.52, "N": 0.53},  # mean = 0.59
            "n_gals_engaged_c45": 3,
            "core_fuc_c45": 0,
            "sushi4_polar_bsa_A2": 65.23,
        },
        "n624_a3g0f": {"per_gal_iptm": {"L": 0.0, "M": 0.0, "N": 0.0}, "n_gals_engaged_c45": 0, "core_fuc_c45": 0},
        "n624_a3g1f": {
            "per_gal_iptm": {"L": 0.40, "M": 0.0, "N": 0.0},
            "gal_c45": {"L": 9, "M": 0, "N": 0},
            "n_gals_engaged_c45": 1,
            "core_fuc_c45": 0,
        },
        "n624_a4g2f_iso1": {
            "per_gal_iptm": {"L": 0.40, "M": 0.39, "N": 0.0},
            "gal_c45": {"L": 9, "M": 9, "N": 0},
            "n_gals_engaged_c45": 2,
            "core_fuc_c45": 0,
        },
        "n624_a4g2f_iso2": {
            "per_gal_iptm": {"L": 0.40, "M": 0.0, "N": 0.39},
            "gal_c45": {"L": 9, "M": 0, "N": 9},
            "n_gals_engaged_c45": 2,
            "core_fuc_c45": 0,
        },
        "n523_ctld_a3g3f": {
            "per_gal_iptm": {"L": 0.72, "M": 0.34, "N": 0.53},  # mean = 0.53, max = 0.72!
            "n_gals_engaged_c45": 2,
            "core_fuc_c45": 0,
            "target_polar_bsa_A2": 39.56,
        },
    }
    ev_r144 = cs5.evaluate_5state_counterscreen(r144s_like)
    assert ev_r144["pos_n624_gal_iptm_mean"] == pytest.approx(0.59, abs=1e-4)
    assert ev_r144["n523_a3g3f_gal_iptm_mean"] == pytest.approx(0.53, abs=1e-4)
    assert ev_r144["delta_n624_over_n523"] == pytest.approx(0.06, abs=1e-4)  # NOT -0.13!
    assert ev_r144["n624_gt_n523_ngal"] is True
    assert ev_r144["n624_gt_n523_s4_pol_bsa"] is True
    assert ev_r144["n624_beats_n523_strict"] is True

    # 4) Track B2 4 Sushi 4 site-lock variants preserve R144S, C173S, h8, GCN4-pII, 0/0/0 ext, and mask MSA cols
    b2_cands = w14b.build_track_b2_s4lock_candidates()
    assert [c["cand_id"] for c in b2_cands] == [
        "w14c_tb2_varA",
        "w14c_tb2_varB",
        "w14c_tb2_varB2",
        "w14c_tb2_varC",
    ]
    expected_aa = {
        "w14c_tb2_varA": {28: "K", 30: "Q", 31: "S", 51: "D", 54: "E", 60: "S", 81: "S"},
        "w14c_tb2_varB": {28: "E", 30: "E", 31: "S", 51: "D", 54: "E", 60: "S", 81: "S"},
        "w14c_tb2_varB2": {28: "E", 30: "E", 31: "S", 51: "D", 54: "E", 60: "S", 81: "E"},
        "w14c_tb2_varC": {28: "K", 30: "E", 31: "S", 51: "D", 54: "E", 60: "S", 81: "K"},
    }
    for c in b2_cands:
        seq = c["binder_chains"][0]["sequence"]
        assert len(seq) == 177
        assert c["hygiene"]["total_cys"] == 0
        assert c["hygiene"]["total_pro"] == 10
        assert c["hygiene"]["total_sequons"] == 0
        for idx0, aa in expected_aa[c["cand_id"]].items():
            assert seq[idx0] == aa, (c["cand_id"], idx0, aa, seq[idx0])
        recs = predictor.parse_a3m(c["binder_chains"][0]["unpairedMsa"])
        assert len(recs) > 100
        assert recs[0][1] == seq
        for _, h_row in recs[1:15]:
            cols = [ch for ch in h_row if not ch.islower()]
            assert len(cols) == 177
            for mcol in c["masked_cols_0based"]:
                assert cols[mcol] == "-"
            assert "".join(cols[138:]) == "-" * 39
