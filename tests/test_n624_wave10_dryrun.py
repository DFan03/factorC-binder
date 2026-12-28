"""Unit tests for Wave 10 Phase 1 Dry Run pipeline (`n624_wave10_dryrun.py`)."""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
import pytest

DESIGN_DIR = Path(__file__).resolve().parent.parent / "scripts" / "design"
if str(DESIGN_DIR) not in sys.path:
    sys.path.insert(0, str(DESIGN_DIR))

import n624_wave10_dryrun as w10  # noqa: E402


def _make_pyranose_atoms(
    chain: str,
    resnum: int,
    comp: str,
    offset_xyz: np.ndarray,
    *,
    is_nag: bool = False,
) -> list[dict]:
    """Create geometrically realistic pyranose ring + exocyclic heavy atoms (~1.45 A bond lengths)."""
    # Hexagonal ring centered at offset_xyz (bond length ~1.45 A)
    pts = {
        "C1": np.array([1.45, 0.00, 0.00]),
        "C2": np.array([0.72, 1.25, 0.25]),
        "C3": np.array([-0.72, 1.25, -0.25]),
        "C4": np.array([-1.45, 0.00, 0.25]),
        "C5": np.array([-0.72, -1.25, -0.25]),
        "O5": np.array([0.72, -1.25, 0.25]),
        "C6": np.array([-1.45, -2.50, -0.25]),
        "O6": np.array([-2.80, -2.50, -0.25]),
        "O3": np.array([-1.40, 2.50, -0.25]),
        "O4": np.array([-2.85, 0.00, 0.25]),
    }
    if is_nag:
        pts.update(
            {
                "N2": np.array([1.40, 2.50, 0.25]),
                "C7": np.array([2.75, 2.90, 0.25]),
                "O7": np.array([3.60, 2.05, 0.25]),
                "C8": np.array([3.10, 4.30, 0.25]),
            }
        )
    else:
        pts["O2"] = np.array([1.40, 2.50, 0.25])

    atoms = []
    for aname, rel in pts.items():
        el = "O" if aname.startswith("O") else ("N" if aname.startswith("N") else "C")
        atoms.append(
            {
                "group": "HETATM",
                "chain": chain,
                "resnum": resnum,
                "comp": comp,
                "atom": aname,
                "el": el,
                "xyz": offset_xyz + rel,
            }
        )
    return atoms


def _synthetic_arm2_a3g3f_cif_text() -> str:
    """Build synthetic mmCIF with Chain A (`arm2` 215 aa), core `C..F`, and antennae `G..N`."""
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
    aid = 1
    # Chain A: 215 CA atoms along X-axis
    for i in range(1, 216):
        comp = "ASN" if i in (88, 189) else "ALA"
        lines.append(
            f"ATOM {aid} C CA {comp} A {i} {i * 3.8:.3f} 0.000 0.000 {i} A"
        )
        aid += 1

    # Sugar chains positioned far from Chain A along +Y/+Z
    sugar_defs = [
        ("C", "NAG", np.array([700.0, 20.0, 0.0]), True),
        ("D", "NAG", np.array([700.0, 28.0, 0.0]), True),
        ("E", "FUC", np.array([706.0, 20.0, 0.0]), False),
        ("F", "BMA", np.array([700.0, 36.0, 0.0]), False),
        ("G", "MAN", np.array([700.0, 44.0, 0.0]), False),
        ("H", "MAN", np.array([720.0, 44.0, 0.0]), False),
        ("I", "NAG", np.array([700.0, 52.0, 0.0]), True),
        ("J", "NAG", np.array([690.0, 44.0, 0.0]), True),
        ("K", "NAG", np.array([720.0, 52.0, 0.0]), True),
        ("L", "GAL", np.array([700.0, 60.0, 0.0]), False),
        ("M", "GAL", np.array([680.0, 44.0, 0.0]), False),
        ("N", "GAL", np.array([720.0, 60.0, 0.0]), False),
    ]
    for ch, comp, off, is_nag in sugar_defs:
        for a in _make_pyranose_atoms(ch, 1, comp, off, is_nag=is_nag):
            x, y, z = a["xyz"]
            lines.append(
                f"HETATM {aid} {a['el']} {a['atom']} {comp} {ch} 1 {x:.3f} {y:.3f} {z:.3f} 1 {ch}"
            )
            aid += 1
    return "\n".join(lines) + "\n"


def test_uniprot_numbering_offsets() -> None:
    assert w10.uniprot_to_arm2(523) == 88
    assert w10.uniprot_to_arm2(624) == 189
    assert w10.uniprot_to_arm2(614) == 179
    assert w10.uniprot_to_arm2(633) == 198
    assert w10.M2_HOTSPOT_RESIDUES_ARM2 == (179, 180, 181, 182, 195, 196, 197, 198)
    assert w10.uniprot_to_full_bare(523) == 498
    assert w10.uniprot_to_full_bare(624) == 599
    assert w10.uniprot_to_full_bare(767) == 742
    with pytest.raises(ValueError):
        w10.uniprot_to_arm2(400)
    with pytest.raises(ValueError):
        w10.uniprot_to_full_bare(1025)


def test_sugar_extraction_atom_and_bond_counts(tmp_path: Path) -> None:
    cif_path = tmp_path / "arm2_a3g3f_model.cif"
    cif_path.write_text(_synthetic_arm2_a3g3f_cif_text(), encoding="utf-8")

    meta = w10.extract_m1_targets_from_cif(cif_path, tmp_path / "prep")
    assert meta["opt1a"]["n_atoms"] == 36
    assert meta["opt1a"]["n_bonds"] == 38
    assert meta["opt1b"]["n_atoms"] == 61
    assert meta["opt1b"]["n_bonds"] == 65

    p1a_text = Path(meta["opt1a"]["complexa_pdb"]).read_text(encoding="utf-8")
    p1b_text = Path(meta["opt1b"]["complexa_pdb"]).read_text(encoding="utf-8")
    # Single-chain A, heavy-atom HETATM + explicit CONECT records
    het_1a = [ln for ln in p1a_text.splitlines() if ln.startswith("HETATM")]
    con_1a = [ln for ln in p1a_text.splitlines() if ln.startswith("CONECT")]
    assert len(het_1a) == 36
    assert len(con_1a) >= 36
    assert all(ln[21] == "A" for ln in het_1a)

    # Verify centered at origin
    parsed_1a = w10.parse_pdb_atoms_text(p1a_text)
    cent_1a = np.mean([a["xyz"] for a in parsed_1a], axis=0)
    assert np.allclose(cent_1a, 0.0, atol=1e-2)

    parsed_1b = w10.parse_pdb_atoms_text(p1b_text)
    assert len(parsed_1b) == 61
    cent_1b = np.mean([a["xyz"] for a in parsed_1b], axis=0)
    assert np.allclose(cent_1b, 0.0, atol=1e-2)


def test_hygiene_0_cys_0_pro_0_sequon_guards() -> None:
    ok = w10.count_seq_hygiene("AEELKQAQDKLVAQ")
    assert ok["cys_cnt"] == 0
    assert ok["pro_cnt"] == 0
    assert ok["sequon_cnt"] == 0
    assert ok["hygiene_000_ok"] == 1

    bad_cys = w10.count_seq_hygiene("AEELCKQA")
    assert bad_cys["cys_cnt"] == 1 and bad_cys["hygiene_000_ok"] == 0

    bad_pro = w10.count_seq_hygiene("AEELPKQA")
    assert bad_pro["pro_cnt"] == 1 and bad_pro["hygiene_000_ok"] == 0

    bad_seq = w10.count_seq_hygiene("AEELNATQ")
    assert bad_seq["sequon_cnt"] == 1 and bad_seq["hygiene_000_ok"] == 0

    # Overlapping NNTTS sequon lookahead matches both N positions (NNT and NTS)
    bad_overlap = w10.count_seq_hygiene("NNTS")
    assert bad_overlap["sequon_cnt"] == 2 and bad_overlap["hygiene_000_ok"] == 0


def test_m1_exit_vector_and_graft_clash_screen() -> None:
    cif_text = _synthetic_arm2_a3g3f_cif_text()
    ref_atoms = w10.parse_cif_atoms_text(cif_text)
    sug_1a = [a for a in ref_atoms if a["chain"] in ("H", "K", "N")]

    # Binder positioned near distal GAL (N at y=60) and far from reducing Man (H at y=44)
    binder_distal = [
        {"chain": "B", "resnum": 1, "comp": "TYR", "atom": "CA", "el": "C", "xyz": np.array([725.0, 60.0, 0.0])},
        {"chain": "B", "resnum": 2, "comp": "TRP", "atom": "CA", "el": "C", "xyz": np.array([725.0, 56.5, 0.0])},
    ]
    ev = w10.compute_m1_exit_vector_and_burial(
        binder_distal, sug_1a, reducing_chain="H", distal_chains=("K", "N")
    )
    assert ev["man_c1_rasa"] >= 0.40
    assert ev["distal_burial"] > 0.0

    gr_clean = w10.graft_m1_onto_arm2_a3g3f(binder_distal, sug_1a, ref_atoms, target_option="opt1a")
    assert gr_clean["graft_total_clash_3A"] == 0
    assert gr_clean["graft_0clash_ok"] == 1

    # Binder colliding directly with Sushi4 (x~718.2, y=0.5) clashes on H-K-N; and on Opt 1B clashes directly
    binder_clash = [
        {"chain": "B", "resnum": 1, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([718.2, 0.5, 0.0])},
    ]
    gr_bad_1a = w10.graft_m1_onto_arm2_a3g3f(binder_clash, sug_1a, ref_atoms, target_option="opt1a")
    assert gr_bad_1a["clash_hkn"] >= 1

    sug_1b = [a for a in ref_atoms if a["chain"] in ("G", "I", "L", "J", "M")]
    binder_clash_1b = [
        {"chain": "B", "resnum": 1, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([699.2, 0.5, 0.0])},
    ]
    gr_bad_1b = w10.graft_m1_onto_arm2_a3g3f(binder_clash_1b, sug_1b, ref_atoms, target_option="opt1b")
    assert gr_bad_1b["graft_total_clash_3A"] >= 1
    assert gr_bad_1b["graft_0clash_ok"] == 0


def test_geodesic_surface_distance_around_obstacle() -> None:
    # Build a thick wall of protein atoms at x=10, y in [-10..10], z in [-5..5]
    wall = []
    for y in range(-8, 9, 2):
        for z in range(-4, 5, 2):
            wall.append({"chain": "A", "atom": "CA", "el": "C", "xyz": np.array([10.0, float(y), float(z)])})
    start = np.array([6.0, 0.0, 0.0])
    end = np.array([14.0, 0.0, 0.0])
    euclid = float(np.linalg.norm(end - start))
    geo = w10.compute_geodesic_surface_distance(wall, start, end)
    assert geo > euclid + 2.0  # must detour around the wall, not tunnel straight through


def test_stabddg_and_thermompnn_parsing_and_ladder_selection(tmp_path: Path) -> None:
    tm_csv = tmp_path / "wt_thermompnn.csv"
    tm_csv.write_text(
        ",ddG (kcal/mol),Mutation\n"
        "0,0.12,KA1A\n"
        "1,0.85,KA1S\n"
        "2,0.25,EA5Q\n"
        "3,0.15,DA9N\n"
        "4,0.20,LA12A\n",
        encoding="utf-8",
    )
    tm_map = w10.parse_thermompnn_single_csv(tm_csv)
    assert tm_map[(1, "A")] == pytest.approx(0.12)
    assert tm_map[(1, "S")] == pytest.approx(0.85)
    assert tm_map[(5, "Q")] == pytest.approx(0.25)

    sd_csv = tmp_path / "stabddg.csv"
    sd_csv.write_text(
        ",Name,Mutation,pred_1,pred_2,pred_3\n"
        "0,wt_AB_A_B,['KA1A'],1.60,1.70,1.80\n"
        "1,wt_AB_A_B,['KA1S'],2.50,2.50,2.50\n"
        "2,wt_AB_A_B,['EA5Q'],2.40,2.60,2.50\n"
        "3,wt_AB_A_B,\"['KA1A', 'DA9N']\",3.40,3.50,3.60\n"
        "4,wt_AB_A_B,\"['EA5Q', 'LA12A']\",4.20,4.30,4.40\n",
        encoding="utf-8",
    )
    sd_rows = w10.parse_stabddg_output_csv(sd_csv)
    assert sd_rows[0]["mutation_key"] == "KA1A"
    assert sd_rows[0]["stabddg_mean"] == pytest.approx(1.70)
    assert sd_rows[3]["mutation_key"] == "KA1A,DA9N"
    assert sd_rows[3]["stabddg_mean"] == pytest.approx(3.50)

    # Verify ladder selection respects ThermoMPNN fold gate AND string "is_r5_ctl": "0" from read_tsv
    cands = [
        {"mutation_set": "K1A", "n_mut": "1", "is_r5_ctl": "0", "thermompnn_ddg_fold": 0.12, "stabddg_mean": 1.70, "tmol_delta_dE_bind": 1.2, "sequence": "A" * 15},
        {"mutation_set": "K1S", "n_mut": "1", "is_r5_ctl": "0", "thermompnn_ddg_fold": 0.85, "stabddg_mean": 2.50, "tmol_delta_dE_bind": 2.0, "sequence": "S" + "A" * 14},
        {"mutation_set": "E5Q", "n_mut": "1", "is_r5_ctl": "0", "thermompnn_ddg_fold": 0.25, "stabddg_mean": 2.50, "tmol_delta_dE_bind": 2.1, "sequence": "A" * 4 + "Q" + "A" * 10},
        {"mutation_set": "K1A,D9N", "n_mut": "2", "is_r5_ctl": "0", "thermompnn_ddg_fold": 0.27, "stabddg_mean": 3.50, "tmol_delta_dE_bind": 3.1, "sequence": "A" * 8 + "N" + "A" * 6},
        {"mutation_set": "E5Q,L12A", "n_mut": "2", "is_r5_ctl": "0", "thermompnn_ddg_fold": 0.45, "stabddg_mean": 4.30, "tmol_delta_dE_bind": 4.0, "sequence": "A" * 4 + "Q" + "A" * 10},
    ]
    rungs = w10.select_five_rung_representatives(cands)
    assert [r["ladder_rung"] for r in rungs] == ["R1", "R2", "R3", "R4"]
    assert [r["mutation_set"] for r in rungs] == ["K1A", "E5Q", "K1A,D9N", "E5Q,L12A"]
    assert all(r["rung_in_target_bin"] == 1 for r in rungs)

    # Catch bin inversion when all candidates cluster below R3/R4 and get re-sorted R1..R4
    clustered = [
        {"mutation_set": "M1", "n_mut": "1", "is_r5_ctl": "0", "thermompnn_ddg_fold": 0.1, "stabddg_mean": 1.72, "tmol_delta_dE_bind": 1.0, "sequence": "A" * 15},
        {"mutation_set": "M2", "n_mut": "2", "is_r5_ctl": "0", "thermompnn_ddg_fold": 0.2, "stabddg_mean": 2.27, "tmol_delta_dE_bind": 1.1, "sequence": "A" * 15},
        {"mutation_set": "M3", "n_mut": "2", "is_r5_ctl": "0", "thermompnn_ddg_fold": 0.2, "stabddg_mean": 2.35, "tmol_delta_dE_bind": 1.2, "sequence": "A" * 15},
        {"mutation_set": "M4", "n_mut": "2", "is_r5_ctl": "0", "thermompnn_ddg_fold": 0.2, "stabddg_mean": 2.36, "tmol_delta_dE_bind": 1.3, "sequence": "A" * 15},
    ]
    rungs_c = w10.select_five_rung_representatives(clustered)
    assert [r["ladder_rung"] for r in rungs_c] == ["R1", "R2", "R3", "R4"]
    assert [(r["rung_target_lo"], r["rung_target_hi"]) for r in rungs_c] == [
        (1.5, 2.0), (2.3, 2.8), (3.2, 3.8), (4.0, 4.6)
    ]
    assert [r["rung_in_target_bin"] for r in rungs_c] == [1, 0, 0, 0]


def test_ladder_candidate_enumeration_hygiene_and_lineage_tsv(tmp_path: Path) -> None:
    wt_seq = "KAAAEAAADAAALAA"
    rim = [
        {"resnum": 1, "wt_aa": "K", "ca_xyz": np.array([0.0, 0.0, 0.0])},
        {"resnum": 5, "wt_aa": "E", "ca_xyz": np.array([10.0, 0.0, 0.0])},
        {"resnum": 9, "wt_aa": "D", "ca_xyz": np.array([20.0, 0.0, 0.0])},
    ]
    cands = w10.build_ladder_candidates(wt_seq, rim, core_positions=[13])
    assert any(c.get("is_r5_ctl") for c in cands)
    for c in cands:
        hyg = w10.count_seq_hygiene(c["sequence"])
        assert hyg["hygiene_000_ok"] == 1

    # Verify lineage TSV includes all mandatory columns even when empty
    empty_tsv = tmp_path / "empty_lineage.tsv"
    w10.write_lineage_tsv(empty_tsv, [])
    with empty_tsv.open(encoding="utf-8", newline="") as fh:
        hdr = next(csv.reader(fh, delimiter="\t"))
    for col in w10.CHAPERONE_LINEAGE_COLS:
        assert col in hdr

    # Verify AF3 JSON payloads for free sugar & homodimer
    j_1b = w10.build_m1_af3_json(name="test1b", binder_seq=wt_seq, state_key="opt1b_pos", seed=1)
    assert len(j_1b["sequences"]) == 6  # 1 protein + 5 sugars
    assert len(j_1b["bondedAtomPairs"]) == 4
    j_hd = w10.build_homodimer_af3_json(name="testhd", binder_seq=wt_seq, seed=1)
    assert len(j_hd["sequences"]) == 2


def test_compute_m2_af3_metrics_chain_pair_iptm_no_glycan_dilution(tmp_path: Path) -> None:
    """Verify M2 ipTM uses `chain_pair_iptm[1][0]` (not diluted `chain_iptm[1]`) across 2-chain and 14-chain AF3 outputs."""
    # Build minimal synthetic 2-chain (A + B) and 14-chain (A + B + 12 sugars C..N) mmCIFs
    cif_2ch = tmp_path / "m2_sushi4.cif"
    lines_2 = [
        "data_s4",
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
    aid = 1
    for i in range(1, 5):
        lines_2.append(f"ATOM {aid} C CA ALA A {i} {i * 3.8:.3f} 0.000 0.000 {i} A")
        aid += 1
    for i in range(1, 5):
        lines_2.append(f"ATOM {aid} C CA ALA B {i} {i * 3.8:.3f} 5.000 0.000 {i} B")
        aid += 1
    cif_2ch.write_text("\n".join(lines_2) + "\n", encoding="utf-8")

    # 14-chain CIF: Chain A (4 aa) + Chain B (4 aa) + 12 sugar chains C..N (1 atom each)
    cif_14ch = tmp_path / "m2_arm2_a3g3f.cif"
    lines_14 = list(lines_2)
    sugar_chains = [chr(ord("C") + k) for k in range(12)]
    for k, ch in enumerate(sugar_chains):
        lines_14.append(f"HETATM {aid} C C1 NAG {ch} 1 {40.0 + k * 2.0:.3f} 20.000 0.000 1 {ch}")
        aid += 1
    cif_14ch.write_text("\n".join(lines_14) + "\n", encoding="utf-8")

    # 1) 2-chain Sushi4 + binder: chain_pair_iptm[1][0] = 0.84
    n_tok_2 = 8
    conf_2 = {
        "pae": np.full((n_tok_2, n_tok_2), 2.5, dtype=np.float64).tolist(),
        "token_chain_ids": ["A"] * 4 + ["B"] * 4,
        "atom_chain_ids": ["A"] * 4 + ["B"] * 4,
        "atom_plddts": [90.0] * 4 + [88.5] * 4,
    }
    summ_2 = {
        "iptm": 0.84,
        "chain_iptm": [0.84, 0.84],
        "chain_pair_iptm": [[0.91, 0.84], [0.84, 0.90]],
    }
    m_s4 = w10.compute_m2_af3_metrics(cif_path=cif_2ch, summary=summ_2, confidences=conf_2)
    assert m_s4["ipTM"] == pytest.approx(0.84, abs=1e-4)
    assert m_s4["binder_pLDDT"] == pytest.approx(88.5, abs=1e-2)

    # 2) 14-chain arm2 + binder + 12 sugars: chain_pair_iptm[1][0] = 0.86 vs 1/13 diluted chain_iptm[1] = 0.0662
    n_tok_14 = 8 + 12
    tok_14 = ["A"] * 4 + ["B"] * 4 + sugar_chains
    conf_14 = {
        "pae": np.full((n_tok_14, n_tok_14), 2.5, dtype=np.float64).tolist(),
        "token_chain_ids": tok_14,
        "atom_chain_ids": tok_14,
        "atom_plddts": [90.0] * 4 + [89.0] * 4 + [80.0] * 12,
    }
    cp_14 = [[0.0] * 14 for _ in range(14)]
    cp_14[0][1] = 0.86
    cp_14[1][0] = 0.86
    cp_14[0][0] = 0.92
    cp_14[1][1] = 0.91
    diluted_chain_iptm = round(0.86 / 13.0, 4)
    summ_14 = {
        "iptm": 0.12,
        "chain_iptm": [0.55, diluted_chain_iptm] + [0.40] * 12,
        "chain_pair_iptm": cp_14,
    }
    m_a2 = w10.compute_m2_af3_metrics(cif_path=cif_14ch, summary=summ_14, confidences=conf_14)
    assert m_a2["ipTM"] == pytest.approx(0.86, abs=1e-4)
    assert m_a2["ipTM"] != pytest.approx(diluted_chain_iptm, abs=1e-3)

    # 3) Fallbacks when chain_pair_iptm is absent or None -> chain_iptm[1] -> iptm -> 0.0
    m_fb_chain = w10.compute_m2_af3_metrics(
        cif_path=cif_2ch,
        summary={"iptm": 0.50, "chain_iptm": [0.70, 0.77]},
        confidences=conf_2,
    )
    assert m_fb_chain["ipTM"] == pytest.approx(0.77, abs=1e-4)

    m_fb_none = w10.compute_m2_af3_metrics(
        cif_path=cif_2ch,
        summary={"iptm": 0.50, "chain_iptm": [0.70, 0.73], "chain_pair_iptm": [[0.9, None], [None, 0.9]]},
        confidences=conf_2,
    )
    assert m_fb_none["ipTM"] == pytest.approx(0.73, abs=1e-4)

    m_fb_global = w10.compute_m2_af3_metrics(
        cif_path=cif_2ch,
        summary={"iptm": 0.61},
        confidences=conf_2,
    )
    assert m_fb_global["ipTM"] == pytest.approx(0.61, abs=1e-4)

