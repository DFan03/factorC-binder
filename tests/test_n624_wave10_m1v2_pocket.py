#!/usr/bin/env python3
"""Unit tests for Wave 10 M1 v2 Stem-Context Pocket-Forming Binder Pilot."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DESIGN_DIR = REPO_ROOT / "scripts" / "design"
COLAB_DIR = REPO_ROOT / "scripts" / "colab"
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(DESIGN_DIR), str(COLAB_DIR), str(HALL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_common as cc  # noqa: E402
import n624_wave10_m1v2_pocket as m1v2  # noqa: E402
from af3_hall import config as hall_cfg  # noqa: E402


def _make_pyranose(chain: str, resnum: int, comp: str, offset: np.ndarray, *, is_nag: bool = False) -> list[dict]:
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
    out = []
    for aname, rel in pts.items():
        el = "O" if aname.startswith("O") else ("N" if aname.startswith("N") else "C")
        out.append(
            {
                "group": "HETATM",
                "chain": chain,
                "resnum": resnum,
                "comp": comp,
                "atom": aname,
                "el": el,
                "xyz": offset + rel,
            }
        )
    return out


def _write_cif(path: Path, atoms: list[dict]) -> None:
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
    for i, a in enumerate(atoms, 1):
        x, y, z = a["xyz"]
        lines.append(
            f"{a.get('group', 'ATOM')} {i} {a['el']} {a['atom']} {a['comp']} "
            f"{a['chain']} {a['resnum']} {x:.3f} {y:.3f} {z:.3f} {a['resnum']} {a['chain']}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_stem_context_targets_folds_and_af3_json_builders() -> None:
    assert len(m1v2.FOLD_SETTINGS) == 5
    for f in m1v2.FOLD_SETTINGS:
        assert 115 <= f["seg_min"] < f["seg_max"] <= 165

    # opt1a_ctx: pos (5 sugars D-F-H-K-N), neg1 (4 sugars), neg2 (4 sugars NAG-BMA-MAN3)
    p1a_pos = m1v2.build_m1v2_af3_json(name="p1a_pos", binder_seq="ADEFGKLM", target_option="opt1a_ctx", state_key="pos", seed=1)
    assert [s["ligand"]["ccdCodes"][0] for s in p1a_pos["sequences"][1:]] == ["NAG", "BMA", "MAN", "NAG", "GAL"]
    assert len(p1a_pos["bondedAtomPairs"]) == 4
    assert p1a_pos["bondedAtomPairs"][0] == [["C", 1, "O4"], ["D", 1, "C1"]]
    assert p1a_pos["bondedAtomPairs"][1] == [["D", 1, "O6"], ["E", 1, "C1"]]

    p1a_neg1 = m1v2.build_m1v2_af3_json(name="p1a_n1", binder_seq="ADEFGKLM", target_option="opt1a_ctx", state_key="neg1", seed=1)
    assert [s["ligand"]["ccdCodes"][0] for s in p1a_neg1["sequences"][1:]] == ["NAG", "BMA", "MAN", "NAG"]
    assert len(p1a_neg1["bondedAtomPairs"]) == 3

    p1a_neg2 = m1v2.build_m1v2_af3_json(name="p1a_n2", binder_seq="ADEFGKLM", target_option="opt1a_ctx", state_key="neg2", seed=1)
    assert [s["ligand"]["ccdCodes"][0] for s in p1a_neg2["sequences"][1:]] == ["NAG", "BMA", "MAN", "MAN"]
    assert len(p1a_neg2["bondedAtomPairs"]) == 3

    # opt1b_ctx: pos (6 sugars F-G-I-L-J-M), neg1 (4 sugars), neg2 (3 sugars BMA-MAN3)
    p1b_pos = m1v2.build_m1v2_af3_json(name="p1b_pos", binder_seq="ADEFGKLM", target_option="opt1b_ctx", state_key="pos", seed=2)
    assert [s["ligand"]["ccdCodes"][0] for s in p1b_pos["sequences"][1:]] == ["BMA", "MAN", "NAG", "GAL", "NAG", "GAL"]
    assert len(p1b_pos["bondedAtomPairs"]) == 5
    assert p1b_pos["modelSeeds"] == [2]

    p1b_neg1 = m1v2.build_m1v2_af3_json(name="p1b_n1", binder_seq="ADEFGKLM", target_option="opt1b_ctx", state_key="neg1", seed=1)
    assert [s["ligand"]["ccdCodes"][0] for s in p1b_neg1["sequences"][1:]] == ["BMA", "MAN", "NAG", "GAL"]
    assert len(p1b_neg1["bondedAtomPairs"]) == 3

    p1b_neg2 = m1v2.build_m1v2_af3_json(name="p1b_n2", binder_seq="ADEFGKLM", target_option="opt1b_ctx", state_key="neg2", seed=1)
    assert [s["ligand"]["ccdCodes"][0] for s in p1b_neg2["sequences"][1:]] == ["BMA", "MAN", "MAN"]
    assert len(p1b_neg2["bondedAtomPairs"]) == 2


def test_evaluate_pocket_embedding_chpi_buns_octants_enclosure_and_clashes() -> None:
    # Build opt1a_ctx D-F-H-K-N sugar geometry
    sugar_atoms = (
        _make_pyranose("D", 1, "NAG", np.array([0.0, -24.0, 0.0]), is_nag=True)
        + _make_pyranose("F", 1, "BMA", np.array([0.0, -16.0, 0.0]), is_nag=False)
        + _make_pyranose("H", 1, "MAN", np.array([0.0, -4.0, 0.0]), is_nag=False)
        + _make_pyranose("K", 1, "NAG", np.array([0.0, 0.0, 0.0]), is_nag=True)
        + _make_pyranose("N", 1, "GAL", np.array([0.0, 4.5, 0.0]), is_nag=False)
    )
    distal_pts = np.asarray([a["xyz"] for a in sugar_atoms if a["chain"] in ("H", "K", "N")])
    cent = distal_pts.mean(axis=0)

    # 1) Create an 8-octant surrounding pocket shell with HIS/TYR CH-pi + H-bonding N/O atoms
    binder_ok: list[dict] = []
    res_idx = 1
    # Place polar N/O within 3.0 A of every distal N/O atom to satisfy H-bonds & prevent BUNS
    distal_no = [a for a in sugar_atoms if a["chain"] in ("H", "K", "N") and a["el"] in ("N", "O")]
    for a in distal_no:
        v = a["xyz"] - cent
        nv = np.linalg.norm(v)
        u = v / nv if nv > 1e-6 else np.array([1.0, 0.0, 0.0])
        pt = a["xyz"] + 2.8 * u
        binder_ok.append({"chain": "B", "resnum": res_idx, "comp": "ASN", "atom": "ND2", "el": "N", "xyz": pt})
        res_idx += 1

    # Add 8 octant anchor carbons within 5.0 A of distal centroid (away from stem D/F at y=-24/-16)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                pt = cent + np.array([2.5 * sx, 2.5 * sy, 2.5 * sz])
                if pt[1] < -9.0:
                    pt[1] = -2.0
                binder_ok.append({"chain": "B", "resnum": res_idx, "comp": "SER", "atom": "CA", "el": "C", "xyz": pt})
                res_idx += 1

    # Add a HIS ring stacked 3.8 A above GAL N pyranose ring (z=+3.8)
    gal_ring = np.mean([a["xyz"] for a in sugar_atoms if a["chain"] == "N" and a["atom"] in ("C1", "C2", "C3", "C4", "C5", "O5")], axis=0)
    his_rel = {
        "CG": np.array([0.0, 0.0, 3.8]),
        "ND1": np.array([1.1, 0.5, 3.8]),
        "CD2": np.array([-1.1, 0.5, 3.8]),
        "CE1": np.array([0.7, 1.5, 3.8]),
        "NE2": np.array([-0.7, 1.5, 3.8]),
    }
    for an, rel in his_rel.items():
        binder_ok.append({"chain": "B", "resnum": res_idx, "comp": "HIS", "atom": an, "el": an[0], "xyz": gal_ring + rel})

    emb_ok = m1v2.evaluate_pocket_embedding(binder_ok, sugar_atoms, target_option="opt1a_ctx")
    assert emb_ok["octants"] == 8
    assert emb_ok["ch_pi_count"] >= 1
    assert emb_ok["glycan_hbonds"] >= 6
    assert emb_ok["lig_buns"] == 0
    assert emb_ok["stem_clash_3A"] == 0
    assert emb_ok["f_bur_distal"] > 0.50
    assert emb_ok["f_bur_gal"] > 0.60

    # 2) Test lig_buns detection: remove all polar N/O near GAL O3 and bury GAL O3 with carbons at ~3.0 A
    gal_o3 = [a["xyz"] for a in sugar_atoms if a["chain"] == "N" and a["atom"] == "O3"][0]
    binder_buns = [a for a in binder_ok if np.linalg.norm(a["xyz"] - gal_o3) > 4.0 or a["el"] not in ("N", "O")]
    for dvec in cc._fibonacci_sphere(24):
        binder_buns.append({"chain": "B", "resnum": 99, "comp": "LEU", "atom": "CD1", "el": "C", "xyz": gal_o3 + 3.0 * dvec})
    emb_buns = m1v2.evaluate_pocket_embedding(binder_buns, sugar_atoms, target_option="opt1a_ctx")
    assert emb_buns["lig_buns"] >= 1

    # 3) Test stem_clash_3A detection
    stem_c1 = [a["xyz"] for a in sugar_atoms if a["chain"] == "D" and a["atom"] == "C1"][0]
    binder_clash = binder_ok + [{"chain": "B", "resnum": 150, "comp": "ALA", "atom": "CB", "el": "C", "xyz": stem_c1 + np.array([1.5, 0.0, 0.0])}]
    emb_clash = m1v2.evaluate_pocket_embedding(binder_clash, sugar_atoms, target_option="opt1a_ctx")
    assert emb_clash["stem_clash_3A"] >= 1


def test_pre_mpnn_gate_fallback_bias_json_and_mpnn_filter() -> None:
    # Strict selection balances <=6/fold and <=30 total
    rows_strict = []
    for i in range(40):
        fid = m1v2.FOLD_SETTINGS[i % 5]["fold_id"]
        m = {
            "f_bur_distal": 0.60 + 0.001 * i,
            "f_bur_gal": 0.70,
            "octants": 7,
            "enclosure": 0.85,
            "stem_clash_3A": 0,
            "arm2_graft_clash_3A": 0,
            "n_pocket_res_5A": 14,
        }
        ok, _ = m1v2.check_pre_mpnn_geometry_gate(m)
        assert ok == 1
        rows_strict.append({"parent_backbone_id": f"bb_{i}", "fold_id": fid, **m, "pre_mpnn_strict_pass": ok})

    sel_s, fb_s = m1v2.select_pre_mpnn_backbones(rows_strict)
    assert not fb_s
    assert len(sel_s) == 30
    for fid in m1v2.FOLD_BY_ID:
        assert sum(1 for r in sel_s if r["fold_id"] == fid) <= 6

    # Fallback triggers when <20 pass strict cut, taking top 20 stem_clash_3A==0 by f_bur_distal
    rows_sparse = []
    for i in range(30):
        fid = m1v2.FOLD_SETTINGS[i % 5]["fold_id"]
        strict = 1 if i < 3 else 0
        rows_sparse.append(
            {
                "parent_backbone_id": f"sp_{i}",
                "fold_id": fid,
                "f_bur_distal": 0.45 + 0.005 * i,
                "f_bur_gal": 0.55,
                "octants": 5,
                "enclosure": 0.72,
                "stem_clash_3A": 1 if i == 29 else 0,
                "arm2_graft_clash_3A": 0,
                "n_pocket_res_5A": 14,
                "pre_mpnn_strict_pass": strict,
            }
        )
    sel_fb, used_fb = m1v2.select_pre_mpnn_backbones(rows_sparse)
    assert used_fb
    assert len(sel_fb) == 20
    assert all(r["stem_clash_3A"] == 0 for r in sel_fb)
    assert "sp_29" not in {r["parent_backbone_id"] for r in sel_fb}

    # Per-residue bias JSON format
    bias = m1v2.build_lectin_per_residue_bias_json([5, 12, 5])
    assert list(bias.keys()) == ["B5", "B12"]
    assert bias["B5"]["W"] == pytest.approx(1.5)
    assert bias["B12"]["I"] == pytest.approx(-3.0)

    # Pre-AF3 MPNN pocket composition & mandatory 0/0/0 hygiene
    pok_res = list(range(1, 13))
    good_seq = "WYDENQRKSTGG" + "E" * 20  # 2 WY, 8 polar, 0 aliphatic in 1..12, 0/0/0
    bad_aliph = "WYIIIIIIIIII" + "E" * 20
    bad_cys = "WYDENQRKSTGC" + "E" * 20
    bad_seq = "WYDENQRKNSTS" + "E" * 20  # NST sequon

    cands = []
    for did, seq in [("ok1", good_seq), ("ok2", good_seq), ("bad_a", bad_aliph), ("bad_c", bad_cys), ("bad_s", bad_seq)]:
        cands.append(
            {
                **cc.make_lineage_fields(module_role="M1_V2", parent_backbone_id="bb1", sequence_track="ligand_mpnn_lectin", seq=seq),
                "design_id": did,
                "mpnn_conf": 0.5,
                **m1v2.evaluate_pocket_sequence_composition(seq, pok_res),
            }
        )
    picked, _ = m1v2.filter_mpnn_pocket_sequences(cands, max_total=150, max_per_bb=5)
    assert [r["design_id"] for r in picked] == ["ok1"]  # deduplicated identical seqs & rejected bad_c/bad_s/bad_a


def test_pocket_embed_pass_and_af3_hall_v2_guards(tmp_path: Path) -> None:
    good_1a = {
        "hygiene_000_ok": 1,
        "binder_pLDDT": 88.0,
        "binder_CA_RMSD": 1.1,
        "ligand_distal_RMSD": 1.8,
        "pocket_overlap": 0.72,
        "f_bur_distal": 0.58,
        "f_bur_gal": 0.68,
        "dSASA_distal": 350.0,
        "octants": 6,
        "lig_buns": 1,
        "ch_pi_count": 1,
        "glycan_hbonds": 7,
        "stem_clash_3A": 0,
        "arm2_graft_clash_3A": 0,
    }
    assert m1v2.check_pocket_embed_pass(good_1a, "opt1a_ctx")[0] == 1
    # opt1b_ctx requires dSASA_distal >= 400
    assert m1v2.check_pocket_embed_pass(good_1a, "opt1b_ctx")[0] == 0
    assert m1v2.check_pocket_embed_pass({**good_1a, "dSASA_distal": 410.0}, "opt1b_ctx")[0] == 1
    assert m1v2.check_pocket_embed_pass({**good_1a, "lig_buns": 2}, "opt1a_ctx")[0] == 0

    # Objective J exact check
    j = m1v2.compute_m1v2_polish_objective(
        pos_ipTM=0.80,
        pos_ipSAE=0.40,
        neg1_ipTM=0.30,
        neg2_ipTM=0.20,
        f_bur_distal=0.60,
        ligand_distal_RMSD=2.0,
        lig_buns=1,
        ch_pi_count=2,
    )
    assert j == pytest.approx(0.80 + 0.20 - 0.45 + 0.80 - 0.0 - 0.35 + 0.50)

    # Hard MCMC acceptance guards
    assert m1v2.check_m1v2_mcmc_accept({"hygiene_000_ok": 1, "f_bur_distal": 0.52, "stem_clash_3A": 0, "ligand_distal_RMSD": 2.4}, init_rmsd=1.8, is_v2_hit=True)[0]
    assert not m1v2.check_m1v2_mcmc_accept({"hygiene_000_ok": 1, "f_bur_distal": 0.49, "stem_clash_3A": 0, "ligand_distal_RMSD": 2.0}, init_rmsd=1.8, is_v2_hit=True)[0]
    assert not m1v2.check_m1v2_mcmc_accept({"hygiene_000_ok": 1, "f_bur_distal": 0.55, "stem_clash_3A": 1, "ligand_distal_RMSD": 2.0}, init_rmsd=1.8, is_v2_hit=True)[0]
    assert not m1v2.check_m1v2_mcmc_accept({"hygiene_000_ok": 1, "f_bur_distal": 0.55, "stem_clash_3A": 0, "ligand_distal_RMSD": 2.6}, init_rmsd=2.3, is_v2_hit=True)[0]
    assert m1v2.check_m1v2_mcmc_accept({"hygiene_000_ok": 1, "f_bur_distal": 0.55, "stem_clash_3A": 0, "ligand_distal_RMSD": 3.4}, init_rmsd=3.1, is_v2_hit=False)[0]
    assert not m1v2.check_m1v2_mcmc_accept({"hygiene_000_ok": 0, "f_bur_distal": 0.55, "stem_clash_3A": 0, "ligand_distal_RMSD": 2.0}, init_rmsd=1.8, is_v2_hit=True)[0]

    # Pocket <= 6 A hydrophobic dilution protection
    assert not m1v2.is_pocket_proposal_allowed("WYYYYNNNNN", "WYYYYINNNG", [0, 5])
    assert m1v2.is_pocket_proposal_allowed("WYYYYNNNNN", "WYYYYQNNNG", [0, 5])

    # Mocked end-to-end polish_m1v2_pocket_locked + 3-seed + topology ablation
    sugar_1a = (
        _make_pyranose("D", 1, "NAG", np.array([0.0, -24.0, 0.0]), is_nag=True)
        + _make_pyranose("F", 1, "BMA", np.array([0.0, -16.0, 0.0]), is_nag=False)
        + _make_pyranose("H", 1, "MAN", np.array([0.0, -4.0, 0.0]), is_nag=False)
        + _make_pyranose("K", 1, "NAG", np.array([0.0, 0.0, 0.0]), is_nag=True)
        + _make_pyranose("N", 1, "GAL", np.array([0.0, 4.5, 0.0]), is_nag=False)
    )
    init_seq = "WYDENQRKSTAEKVVVSGDD"
    init_atoms = []
    for i, aa1 in enumerate(init_seq, 1):
        aa3 = cc.AA1_TO_3[aa1]
        init_atoms.append({"group": "ATOM", "chain": "B", "resnum": i, "comp": aa3, "atom": "CA", "el": "C", "xyz": np.array([3.0, -4.0 + i * 0.5, 2.0])})
        init_atoms.append({"group": "ATOM", "chain": "B", "resnum": i, "comp": aa3, "atom": "OG", "el": "O", "xyz": np.array([2.5, -4.0 + i * 0.5, 1.5])})
    init_cif = tmp_path / "init.cif"
    _write_cif(init_cif, init_atoms + sugar_1a)

    class MockRunner:
        def predict_json(self, payload: dict, out_dir: Path, job_name: str):
            out_dir.mkdir(parents=True, exist_ok=True)
            b_seq = payload["sequences"][0]["protein"]["sequence"]
            n_sug = len(payload["sequences"]) - 1
            ip = 0.78 + 0.01 * b_seq.count("W") if n_sug == 5 else 0.32
            pred_atoms = []
            for i, aa1 in enumerate(b_seq, 1):
                aa3 = cc.AA1_TO_3[aa1]
                pred_atoms.append({"group": "ATOM", "chain": "B", "resnum": i, "comp": aa3, "atom": "CA", "el": "C", "xyz": np.array([3.0, -4.0 + i * 0.5, 2.0])})
                pred_atoms.append({"group": "ATOM", "chain": "B", "resnum": i, "comp": aa3, "atom": "OG", "el": "O", "xyz": np.array([2.5, -4.0 + i * 0.5, 1.5])})
            c_map = [("D", "C"), ("F", "D"), ("H", "E"), ("K", "F"), ("N", "G")][:n_sug]
            for src_c, dst_c in c_map:
                for a in sugar_1a:
                    if a["chain"] == src_c:
                        pred_atoms.append({**a, "chain": dst_c})
            cif_p = out_dir / f"{job_name}_model.cif"
            _write_cif(cif_p, pred_atoms)
            c_list = [dst for _, dst in c_map]
            n_tok = len(b_seq) + len(c_list)
            pae = np.full((n_tok, n_tok), 3.0, dtype=np.float64).tolist()
            tok_ch = ["B"] * len(b_seq) + c_list
            plddt = [91.0] * len(b_seq) + [88.0] * len(c_list)
            return cif_p, {"iptm": ip, "chain_iptm": [ip] + [ip] * len(c_list)}, {"pae": pae, "token_chain_ids": tok_ch, "atom_plddts": plddt}

    pol = m1v2.polish_m1v2_pocket_locked(
        design_id="mock_v2",
        init_seq=init_seq,
        target_option="opt1a_ctx",
        ref_struct_pdb=init_cif,
        ref_arm2_atoms=[],
        out_dir=tmp_path / "pol",
        runner=MockRunner(),
        steps=4,
        seed=5,
        is_v2_hit=True,
    )
    assert cc.count_seq_hygiene(pol["best_seq"])["hygiene_000_ok"] == 1
    assert pol["best_J"] >= pol["init_J"]

    row_3s = m1v2.run_m1v2_3seed_validation(
        design_id="mock_v2_pol",
        lineage_meta={"parent_backbone_id": "bb_1", "fold_id": "cath_2_60_40", "cath_code": "2.60.40.x", "mutation_set": pol["mutations_from_init"]},
        binder_seq=pol["best_seq"],
        target_option="opt1a_ctx",
        ref_struct=init_cif,
        ref_arm2_atoms=[],
        out_root=tmp_path / "val3",
        runner=MockRunner(),
        seeds=(1, 2, 3),
    )
    for col in cc.CHAPERONE_LINEAGE_COLS:
        assert col in row_3s
    assert row_3s["cys_cnt"] == 0 and row_3s["pro_cnt"] == 0 and row_3s["sequon_cnt"] == 0

    abl = m1v2.build_topology_ablation_rows(
        [{"target_option": "opt1a_ctx", "fold_id": "cath_2_60_40", "pre_mpnn_strict_pass": 1, "selected_for_mpnn": 1, "f_bur_distal": 0.6, "f_bur_gal": 0.7, "octants": 7, "enclosure": 0.8}],
        [{"target_option": "opt1a_ctx", "fold_id": "cath_2_60_40", "hygiene_000_ok": 1, "pocket_comp_pass": 1}],
        [{"target_option": "opt1a_ctx", "fold_id": "cath_2_60_40", "pocket_embed_pass": 1, "pos_ipTM": 0.8, "delta_vs_neg1": 0.4, "delta_vs_neg2": 0.5, "f_bur_distal": 0.6, "lig_buns": 0}],
    )
    assert len(abl) == 1
    for col in cc.CHAPERONE_LINEAGE_COLS:
        assert col in abl[0]


def test_arm2_ctx_graft_clash_ss_fractions_and_p0_cli(tmp_path: Path) -> None:
    arm2_cif = REPO_ROOT / "colab" / "inputs" / "arm2_a3g3f_model.cif"
    if not arm2_cif.exists():
        pytest.skip("arm2_a3g3f_model.cif not found locally")
    ref_atoms = cc.parse_struct_heavy_atoms(arm2_cif)

    # Extract real opt1b_ctx (F-G-I-L-J-M) from arm2_a3g3f_model.cif
    sug_1b = [a for a in ref_atoms if str(a["chain"]) in ("F", "G", "I", "L", "J", "M")]
    fork_cent = np.mean([a["xyz"] for a in sug_1b], axis=0)
    prot_cent = np.mean([a["xyz"] for a in ref_atoms if str(a["chain"]) == "A"], axis=0)
    out_u = (fork_cent - prot_cent) / np.linalg.norm(fork_cent - prot_cent)

    # Binder placed outward -> 0 arm2 graft clashes; binder placed on Sushi4 residue 160 -> >0 clashes
    b_clear = [{"chain": "B", "resnum": 1, "comp": "TYR", "atom": "CA", "el": "C", "xyz": fork_cent + 12.0 * out_u}]
    emb_clear = m1v2.evaluate_pocket_embedding(b_clear, sug_1b, target_option="opt1b_ctx", ref_arm2_atoms=ref_atoms)
    assert emb_clear["arm2_graft_clash_3A"] == 0

    s4_ca = [a["xyz"] for a in ref_atoms if str(a["chain"]) == "A" and int(a["resnum"]) == 160 and a["atom"] == "CA"][0]
    b_clash = [{"chain": "B", "resnum": 1, "comp": "ALA", "atom": "CA", "el": "C", "xyz": s4_ca + np.array([1.0, 0.0, 0.0])}]
    emb_clash = m1v2.evaluate_pocket_embedding(b_clash, sug_1b, target_option="opt1b_ctx", ref_arm2_atoms=ref_atoms)
    assert emb_clash["arm2_graft_clash_3A"] >= 1

    # Helix SS geometry check (ideal alpha-helix phi=-60, psi=-45)
    ca_pts = []
    for k in range(10):
        ang = k * np.deg2rad(100.0)
        ca_pts.append({"chain": "B", "resnum": k + 1, "comp": "ALA", "atom": "N", "el": "N", "xyz": np.array([2.3 * np.cos(ang - 0.3), 2.3 * np.sin(ang - 0.3), k * 1.5 - 0.5])})
        ca_pts.append({"chain": "B", "resnum": k + 1, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([2.3 * np.cos(ang), 2.3 * np.sin(ang), k * 1.5])})
        ca_pts.append({"chain": "B", "resnum": k + 1, "comp": "ALA", "atom": "C", "el": "C", "xyz": np.array([2.3 * np.cos(ang + 0.3), 2.3 * np.sin(ang + 0.3), k * 1.5 + 0.5])})
    ss = m1v2.compute_ss_fractions(ca_pts)
    assert 0.0 <= ss["helix_frac"] <= 1.0
    assert 0.0 <= ss["sheet_frac"] <= 1.0
    assert abs((ss["helix_frac"] + ss["sheet_frac"] + ss["loop_frac"]) - 1.0) < 0.01

    # P0 calibration CLI check (--skip-rfd4-prep with synthetic calib CIF)
    cal_cif = tmp_path / "wt_cal.cif"
    sug_3 = [a for a in ref_atoms if str(a["chain"]) in ("H", "K", "N")]
    remap = {"H": "C", "K": "D", "N": "E"}
    cal_recs = [
        {"group": "ATOM", "chain": "B", "resnum": 1, "comp": "TYR", "atom": "CA", "el": "C", "xyz": np.mean([a["xyz"] for a in sug_3], axis=0) + np.array([4.0, 0.0, 0.0])},
    ] + [{**a, "group": "HETATM", "chain": remap[a["chain"]]} for a in sug_3]
    _write_cif(cal_cif, cal_recs)
    rc = m1v2.main([
        "stage_p0_calibrate",
        "--run", str(tmp_path / "run_p0"),
        "--arm2-a3g3f-cif", str(arm2_cif),
        "--wt-lectin-cif", str(cal_cif),
        "--s01-038-cif", str(tmp_path / "missing.cif"),
        "--skip-rfd4-prep",
    ])
    assert rc == 0
    cal_rows = cc.read_tsv(tmp_path / "run_p0" / "p0_calibration.tsv")
    assert len(cal_rows) == 1
    for col in cc.CHAPERONE_LINEAGE_COLS:
        assert col in cal_rows[0]


def test_v3_steric_targets_chain_a_isolation_and_mpnn_io(tmp_path: Path) -> None:
    # 1) Token cap <= 384 and 3 concave folds in [115, 145]
    assert len(m1v2.V3_FOLD_SETTINGS) == 3
    for f in m1v2.V3_FOLD_SETTINGS:
        assert 115 <= f["seg_min"] < f["seg_max"] <= 145
        assert 63 + m1v2.V3_A3G3F_EXPECTED_ATOMS + int(f["seg_max"]) <= m1v2.V3_MAX_TOKENS
    for opt in ("opt1a_v3", "opt1b_v3"):
        spec = m1v2.get_stem_context_target_spec(opt)
        assert spec["chains"] == cc.A3G3F_ALL_SUGAR_CHAINS
        assert spec["stem_chains"] == cc.A3G3F_CORE_CHAINS
        assert spec["n_rfd4_replicates"] == 15

    # 2) Chain A (Sushi4) isolation in _split_complex_atoms, evaluate_pocket_embedding, and MPNN PDB/FASTA
    sugar_12 = []
    for idx, ch in enumerate(cc.A3G3F_ALL_SUGAR_CHAINS):
        comp = "GAL" if ch in ("L", "M", "N") else ("NAG" if ch in ("C", "D", "I", "J", "K") else "MAN")
        sugar_12.extend(_make_pyranose(ch, 1, comp, np.array([idx * 5.0, 0.0, 0.0]), is_nag=(comp == "NAG")))
    # Place Chain A right next to distal sugar K/N so it would pollute SASA/pocket if NOT isolated
    kn_cent = np.mean([a["xyz"] for a in sugar_12 if a["chain"] in ("K", "N")], axis=0)
    chain_a = [
        {"group": "ATOM", "chain": "A", "resnum": 189, "comp": "ASN", "atom": "CA", "el": "C", "xyz": kn_cent + np.array([0.0, 0.0, 2.5])},
        {"group": "ATOM", "chain": "A", "resnum": 189, "comp": "ASN", "atom": "ND2", "el": "N", "xyz": kn_cent + np.array([0.0, 0.0, 2.0])},
    ]
    chain_b = [
        {"group": "ATOM", "chain": "B", "resnum": 10, "comp": "TYR", "atom": "CA", "el": "C", "xyz": kn_cent + np.array([0.0, 20.0, 0.0])},
    ]
    tp, bd, sg = m1v2._split_complex_atoms(chain_a + chain_b + sugar_12)
    assert len(tp) == 2 and len(bd) == 1 and len(sg) == len(sugar_12)

    # Even if Chain A is mistakenly passed in binder_atoms or sugar_atoms, evaluate_pocket_embedding ignores it
    emb_clean = m1v2.evaluate_pocket_embedding(chain_b, sugar_12, target_option="opt1a_v3")
    emb_polluted = m1v2.evaluate_pocket_embedding(chain_a + chain_b, chain_a + sugar_12, target_option="opt1a_v3")
    assert emb_clean["f_bur_distal"] == 0.0 and emb_clean["n_pocket_res_5A"] == 0 and emb_clean["n_sugar_contacts"] == 0
    assert emb_polluted == emb_clean

    # Clean MPNN PDB writes Chain A first, Chain B 1..L second, sugars HETATM third
    cif_v3 = tmp_path / "v3_gen.cif"
    _write_cif(cif_v3, chain_a + chain_b + sugar_12)
    mpnn_pdb = tmp_path / "mpnn_in.pdb"
    self_seq, b_len = m1v2._write_clean_mpnn_input_pdb_for_mode(cif_v3, mpnn_pdb)
    assert self_seq == "Y" and b_len == 1
    pdb_lines = mpnn_pdb.read_text(encoding="utf-8").splitlines()
    atom_chains = [ln[21] for ln in pdb_lines if ln.startswith("ATOM  ")]
    assert atom_chains[:2] == ["A", "A"] and atom_chains[2] == "B"

    # Multi-chain LigandMPNN FASTA parser picks Chain B (len=5) over Chain A (len=3)
    fa_dir = tmp_path / "mpnn_out"
    (fa_dir / "seqs").mkdir(parents=True)
    fa_p = fa_dir / "seqs" / f"{mpnn_pdb.stem}.fa"
    fa_p.write_text(">orig\nNNN:YYYYY\n>design, id=1, overall_confidence=0.45\nNNN:WQNRY\n", encoding="utf-8")
    parsed_recs = m1v2._parse_mpnn_fasta_records(fa_p, mpnn_pdb, fa_dir, binder_len=5)
    assert parsed_recs[0]["sequence"] == "WQNRY"


def test_v3_p2_arm2_first_selection_and_p4_monotonic_guards(tmp_path: Path) -> None:
    # 1) v3_steric P2 selection NEVER skips arm2==0 and penalizes >0.90 over-encapsulation
    bb_rows = [
        {"parent_backbone_id": "oversealed", "fold_id": "cath_3_40_50", "arm2_graft_clash_3A": 40, "stem_clash_3A": 0, "f_bur_distal": 0.96, "f_bur_gal": 0.98, "lig_buns": 5, "octants": 8},
        {"parent_backbone_id": "good_arm2_le5", "fold_id": "cath_3_40_50", "arm2_graft_clash_3A": 3, "stem_clash_3A": 1, "f_bur_distal": 0.68, "f_bur_gal": 0.72, "lig_buns": 1, "octants": 6},
        {"parent_backbone_id": "arm2_zero_1", "fold_id": "cath_2_60_40", "arm2_graft_clash_3A": 0, "stem_clash_3A": 0, "f_bur_distal": 0.56, "f_bur_gal": 0.64, "lig_buns": 1, "octants": 5},
        {"parent_backbone_id": "arm2_zero_2", "fold_id": "cath_2_60_40", "arm2_graft_clash_3A": 0, "stem_clash_3A": 1, "f_bur_distal": 0.72, "f_bur_gal": 0.75, "lig_buns": 2, "octants": 6},
    ]
    picked, fb = m1v2.select_pre_mpnn_backbones(bb_rows, max_strict=3, mode="v3_steric")
    assert not fb
    assert [r["parent_backbone_id"] for r in picked[:2]] == ["arm2_zero_2", "arm2_zero_1"]
    assert picked[2]["parent_backbone_id"] == "good_arm2_le5"

    # 2) Extra v2 arm2==0 backbone collector
    ex_dir = tmp_path / "v2_p1" / "gen"
    cif_ex = ex_dir / "opt1a_ctx_cath_2_60_40" / "inference_samples" / "s0" / "x_generated.cif"
    cif_ex.parent.mkdir(parents=True)
    cif_ex.write_text("data_x\n", encoding="utf-8")
    (tmp_path / "v2_p1" / "gen_manifest.json").write_text(
        json.dumps([{"parent_backbone_id": "m1v2_opt1a_ctx_cath_2_60_40_06", "target_option": "opt1a_ctx", "fold_id": "cath_2_60_40", "cath_code": "2.60.40.x", "seed": 5101, "raw_struct": str(cif_ex)}]),
        encoding="utf-8",
    )
    found_ex = m1v2._collect_extra_backbones(ex_dir, "m1v2_opt1a_ctx_cath_2_60_40_06,missing_id")
    assert len(found_ex) == 1 and found_ex[0]["is_extra_backbone"] == 1

    # 3) Bug C fix: monotonic violation acceptance in check_m1v2_mcmc_accept + clash penalty in J
    cur_viol = {"hygiene_000_ok": 1, "f_bur_distal": 0.58, "stem_clash_3A": 2, "arm2_graft_clash_3A": 12, "ligand_distal_RMSD": 3.0}
    # Improved / monotonic within tolerance -> ACCEPTED
    cand_better = {"hygiene_000_ok": 1, "f_bur_distal": 0.55, "stem_clash_3A": 1, "arm2_graft_clash_3A": 8, "ligand_distal_RMSD": 3.2}
    assert m1v2.check_m1v2_mcmc_accept(cand_better, init_rmsd=3.0, is_v2_hit=False, cur_eval=cur_viol)[0]
    # Worse stem clash -> REJECTED
    assert not m1v2.check_m1v2_mcmc_accept({**cand_better, "stem_clash_3A": 3}, init_rmsd=3.0, is_v2_hit=False, cur_eval=cur_viol)[0]
    # Worse arm2 clash -> REJECTED
    assert not m1v2.check_m1v2_mcmc_accept({**cand_better, "arm2_graft_clash_3A": 13}, init_rmsd=3.0, is_v2_hit=False, cur_eval=cur_viol)[0]
    # Exceeds RMSD monotonic tolerance (> 3.0 + 0.3) -> REJECTED
    assert not m1v2.check_m1v2_mcmc_accept({**cand_better, "ligand_distal_RMSD": 3.4}, init_rmsd=3.0, is_v2_hit=False, cur_eval=cur_viol)[0]
    # Drops f_bur_distal < 0.50 -> REJECTED
    assert not m1v2.check_m1v2_mcmc_accept({**cand_better, "f_bur_distal": 0.49}, init_rmsd=3.0, is_v2_hit=False, cur_eval=cur_viol)[0]

    j_clean = m1v2.compute_m1v2_polish_objective(pos_ipTM=0.8, pos_ipSAE=0.4, neg1_ipTM=0.2, neg2_ipTM=0.2, f_bur_distal=0.6, ligand_distal_RMSD=2.0, lig_buns=0, ch_pi_count=1, stem_clash_3A=0, arm2_graft_clash_3A=0)
    j_clash = m1v2.compute_m1v2_polish_objective(pos_ipTM=0.8, pos_ipSAE=0.4, neg1_ipTM=0.2, neg2_ipTM=0.2, f_bur_distal=0.6, ligand_distal_RMSD=2.0, lig_buns=0, ch_pi_count=1, stem_clash_3A=2, arm2_graft_clash_3A=10)
    assert j_clean - j_clash == pytest.approx(0.25 * 2 + 0.02 * 10)


def test_apo_monomer_and_full_bare_clash_gates(tmp_path: Path) -> None:
    # 1) build_m1v2_apo_af3_json: strictly single protein Chain B, 0 ligands, 0 bondedAtomPairs
    apo_js = m1v2.build_m1v2_apo_af3_json("test_apo", "AAAAWY", seed=2)
    assert apo_js["modelSeeds"] == [2]
    assert len(apo_js["sequences"]) == 1
    assert apo_js["sequences"][0]["protein"]["id"] == "B"
    assert apo_js["sequences"][0]["protein"]["sequence"] == "AAAAWY"
    assert not apo_js.get("bondedAtomPairs")

    # 2) compute_apo_monomer_metrics: matching apo vs holo CA passes, shifted pocket fails
    holo_atoms = [
        {"group": "ATOM", "chain": "B", "resnum": r, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([float(r) * 3.8, float(r % 2), 0.0])}
        for r in range(1, 7)
    ]
    holo_cif = tmp_path / "holo.cif"
    apo_ok_cif = tmp_path / "apo_ok.cif"
    apo_shift_cif = tmp_path / "apo_shift.cif"
    _write_cif(holo_cif, holo_atoms)
    _write_cif(apo_ok_cif, holo_atoms)
    shifted_atoms = [
        {**a, "xyz": a["xyz"] + (np.array([0.0, 4.0, 0.0]) if a["resnum"] in (2, 3) else np.zeros(3))}
        for a in holo_atoms
    ]
    _write_cif(apo_shift_cif, shifted_atoms)

    apo_summ = {"chain_ptm": [0.87], "ptm": 0.87}
    apo_conf = {"atom_chain_ids": ["B"] * 6, "atom_plddts": [91.0] * 6}
    m_ok = m1v2.compute_apo_monomer_metrics(
        apo_cif=apo_ok_cif,
        apo_summary=apo_summ,
        apo_confidences=apo_conf,
        holo_cif=holo_cif,
        pocket_resnums=(2, 3),
    )
    assert m_ok["apo_pLDDT"] == pytest.approx(91.0)
    assert m_ok["apo_pTM"] == pytest.approx(0.87)
    assert m_ok["apo_vs_holo_CA_RMSD"] <= 1e-4
    assert m_ok["apo_pocket_CA_RMSD"] <= 1e-4
    assert m_ok["apo_monomer_ok"] == 1

    m_shift = m1v2.compute_apo_monomer_metrics(
        apo_cif=apo_shift_cif,
        apo_summary=apo_summ,
        apo_confidences=apo_conf,
        holo_cif=holo_cif,
        pocket_resnums=(2, 3),
    )
    assert m_shift["apo_pocket_CA_RMSD"] > 1.5
    assert m_shift["apo_monomer_ok"] == 0

    # 3) compute_full_bare_graft_clash catches Sushi3/5 clashes invisible to arm2
    arm2_s4 = [
        {"group": "ATOM", "chain": "A", "resnum": 139 + i, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([float(i) * 3.8, 12.0, 0.0])}
        for i in range(4)
    ]
    arm2_sug = (
        _make_pyranose("D", 1, "NAG", np.array([0.0, 0.0, 0.0]), is_nag=True)
        + _make_pyranose("F", 1, "BMA", np.array([5.0, 0.0, 0.0]))
        + _make_pyranose("H", 1, "MAN", np.array([10.0, 0.0, 0.0]))
        + _make_pyranose("K", 1, "NAG", np.array([15.0, 0.0, 0.0]), is_nag=True)
        + _make_pyranose("N", 1, "GAL", np.array([20.0, 0.0, 0.0]))
    )
    arm2_atoms = arm2_s4 + arm2_sug
    # full_bare has matching Sushi4 at 549..552 PLUS Sushi3 domain residue 400 far from Sushi4/sugars
    fb_s4 = [{**a, "resnum": a["resnum"] - 139 + 549} for a in arm2_s4]
    fb_sushi3_res = {"group": "ATOM", "chain": "A", "resnum": 400, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([15.0, -8.0, 0.0])}
    full_bare_atoms = fb_s4 + [fb_sushi3_res]
    # Place binder right on top of Sushi3 residue 400 -> 0 clash with arm2, >=1 clash with full_bare
    binder_clash_s3 = [
        {"group": "ATOM", "chain": "B", "resnum": 1, "comp": "TYR", "atom": "CA", "el": "C", "xyz": np.array([15.0, -7.2, 0.0])},
    ]
    assert m1v2.compute_arm2_ctx_graft_clash(binder_clash_s3, arm2_sug, arm2_atoms, target_option="opt1a_ctx")["arm2_graft_clash_3A"] == 0
    assert m1v2.compute_full_bare_graft_clash(binder_clash_s3, arm2_sug, arm2_atoms, full_bare_atoms, target_option="opt1a_ctx") >= 1
    # Clean binder placed far away gives 0 clash in both
    binder_clean = [
        {"group": "ATOM", "chain": "B", "resnum": 1, "comp": "TYR", "atom": "CA", "el": "C", "xyz": np.array([15.0, 25.0, 0.0])},
    ]
    assert m1v2.compute_full_bare_graft_clash(binder_clean, arm2_sug, arm2_atoms, full_bare_atoms, target_option="opt1a_ctx") == 0

    # 4) check_pocket_embed_pass enforces full_bare_clash_3A == 0 & apo monomer gates while staying backward-compatible
    base_pass_row = {
        "hygiene_000_ok": 1,
        "binder_pLDDT": 88.0,
        "binder_CA_RMSD": 1.2,
        "ligand_distal_RMSD": 1.6,
        "pocket_overlap": 0.72,
        "f_bur_distal": 0.58,
        "f_bur_gal": 0.68,
        "dSASA_distal": 360.0,
        "octants": 6,
        "lig_buns": 1,
        "ch_pi_count": 2,
        "glycan_hbonds": 6,
        "stem_clash_3A": 0,
        "arm2_graft_clash_3A": 0,
    }
    assert m1v2.check_pocket_embed_pass(base_pass_row, "opt1a_ctx") == (1, [])
    assert m1v2.check_pocket_embed_pass(
        {**base_pass_row, "full_bare_clash_3A": 0, "apo_pLDDT": 86.0, "apo_pTM": 0.82, "apo_vs_holo_CA_RMSD": 1.1, "apo_pocket_CA_RMSD": 1.2},
        "opt1a_ctx",
    ) == (1, [])
    ok_fb, rsn_fb = m1v2.check_pocket_embed_pass({**base_pass_row, "full_bare_clash_3A": 2}, "opt1a_ctx")
    assert ok_fb == 0 and "full_bare_clash_3A>0" in rsn_fb
    ok_apo, rsn_apo = m1v2.check_pocket_embed_pass(
        {**base_pass_row, "apo_pLDDT": 82.0, "apo_pTM": 0.75, "apo_vs_holo_CA_RMSD": 1.9, "apo_pocket_CA_RMSD": 2.1},
        "opt1a_ctx",
    )
    assert ok_apo == 0
    assert {"apo_pLDDT<85", "apo_pTM<0.80", "apo_vs_holo_CA_RMSD>1.5", "apo_pocket_CA_RMSD>1.5"} <= set(rsn_apo)


def test_v3_fold_refresh_globularity_gate_and_p4_selector_upgrades() -> None:
    # 1) V3_FOLD_SETTINGS excludes cath_3_40_50 and targets cath_3_10_450, cath_2_60_40, cath_2_40_128
    v3_ids = [f["fold_id"] for f in m1v2.V3_FOLD_SETTINGS]
    assert v3_ids == ["cath_3_10_450", "cath_2_60_40", "cath_2_40_128"]
    assert "cath_3_40_50" not in v3_ids

    # 2) Pre-MPNN geometry gate rejects globularity_ok==0 and v3_steric P2 selection prioritizes globularity_ok==1
    ok_g, rsn_g = m1v2.check_pre_mpnn_geometry_gate(
        {
            "f_bur_distal": 0.65,
            "f_bur_gal": 0.72,
            "octants": 7,
            "enclosure": 0.84,
            "stem_clash_3A": 0,
            "arm2_graft_clash_3A": 0,
            "n_pocket_res_5A": 14,
            "globularity_ok": 0,
        }
    )
    assert ok_g == 0 and "globularity_ok==0" in rsn_g
    bb_rows = [
        {"parent_backbone_id": "rod_arm2_zero", "fold_id": "cath_3_10_450", "arm2_graft_clash_3A": 0, "full_bare_clash_3A": 0, "stem_clash_3A": 0, "f_bur_distal": 0.75, "f_bur_gal": 0.80, "lig_buns": 0, "octants": 7, "globularity_ok": 0},
        {"parent_backbone_id": "glob_arm2_zero", "fold_id": "cath_2_40_128", "arm2_graft_clash_3A": 0, "full_bare_clash_3A": 0, "stem_clash_3A": 0, "f_bur_distal": 0.62, "f_bur_gal": 0.70, "lig_buns": 1, "octants": 6, "globularity_ok": 1},
    ]
    picked_bb, _ = m1v2.select_pre_mpnn_backbones(bb_rows, max_strict=2, mode="v3_steric")
    assert [r["parent_backbone_id"] for r in picked_bb] == ["glob_arm2_zero", "rod_arm2_zero"]

    # 3) _select_p4_candidates: apo gate + backbone dedup + NTF2 (4.05 A, ovlp>=0.65, CHpi>=1) over 0-CHpi Rossmann duplicates
    af3_rows = [
        {
            "design_id": "ross_dup_1", "parent_backbone_id": "bb_ross", "fold_id": "cath_3_40_50",
            "pocket_embed_pass": 0, "apo_monomer_ok": 1, "ligand_distal_RMSD": 3.55, "pocket_overlap": 0.68,
            "ch_pi_count": 0, "glycan_hbonds": 5, "lig_buns": 2, "arm2_graft_clash_3A": 4, "full_bare_clash_3A": 6,
            "f_bur_distal": 0.72, "pos_ipTM": 0.76, "delta_vs_neg1": 0.14, "delta_vs_neg2": 0.16,
        },
        {
            "design_id": "ross_dup_2", "parent_backbone_id": "bb_ross", "fold_id": "cath_3_40_50",
            "pocket_embed_pass": 0, "apo_monomer_ok": 1, "ligand_distal_RMSD": 3.60, "pocket_overlap": 0.67,
            "ch_pi_count": 0, "glycan_hbonds": 4, "lig_buns": 2, "arm2_graft_clash_3A": 5, "full_bare_clash_3A": 7,
            "f_bur_distal": 0.70, "pos_ipTM": 0.75, "delta_vs_neg1": 0.13, "delta_vs_neg2": 0.15,
        },
        {
            "design_id": "ntf2_ovlp_hit", "parent_backbone_id": "bb_ntf2", "fold_id": "cath_3_10_450",
            "pocket_embed_pass": 0, "apo_monomer_ok": 1, "ligand_distal_RMSD": 4.05, "pocket_overlap": 0.70,
            "ch_pi_count": 2, "glycan_hbonds": 7, "lig_buns": 0, "arm2_graft_clash_3A": 0, "full_bare_clash_3A": 0,
            "f_bur_distal": 0.66, "pos_ipTM": 0.74, "delta_vs_neg1": 0.10, "delta_vs_neg2": 0.11,
        },
        {
            "design_id": "beta_sandwich_hit", "parent_backbone_id": "bb_26040", "fold_id": "cath_2_60_40",
            "pocket_embed_pass": 1, "apo_monomer_ok": 1, "ligand_distal_RMSD": 1.80, "pocket_overlap": 0.85,
            "ch_pi_count": 2, "glycan_hbonds": 8, "lig_buns": 0, "arm2_graft_clash_3A": 0, "full_bare_clash_3A": 0,
            "f_bur_distal": 0.64, "pos_ipTM": 0.80, "delta_vs_neg1": 0.15, "delta_vs_neg2": 0.18,
        },
        {
            "design_id": "bad_apo_passer", "parent_backbone_id": "bb_bad_apo", "fold_id": "cath_2_40_128",
            "pocket_embed_pass": 1, "apo_monomer_ok": 0, "ligand_distal_RMSD": 1.20, "pocket_overlap": 0.90,
            "ch_pi_count": 3, "glycan_hbonds": 9, "lig_buns": 0, "arm2_graft_clash_3A": 0, "full_bare_clash_3A": 0,
            "f_bur_distal": 0.70, "pos_ipTM": 0.85, "delta_vs_neg1": 0.25, "delta_vs_neg2": 0.25,
        },
    ]
    sel = m1v2._select_p4_candidates(af3_rows, max_candidates=3)
    assert [r["design_id"] for r in sel] == ["beta_sandwich_hit", "ntf2_ovlp_hit", "ross_dup_1"]
    assert len({r["parent_backbone_id"] for r in sel}) == 3

    # 4) --force-design-ids exact order + CLI flags on stage_p4_polish
    forced = m1v2._select_p4_candidates(af3_rows, force_design_ids=["ross_dup_2", "ntf2_ovlp_hit"])
    assert [r["design_id"] for r in forced] == ["ross_dup_2", "ntf2_ovlp_hit"]

    ns = m1v2.build_parser().parse_args(
        ["stage_p4_polish", "--force-design-ids", "a,b", "--skip-s01-ref", "--out-tag", "ntf2_fix"]
    )
    assert ns.force_design_ids == "a,b"
    assert ns.skip_s01_ref is True
    assert ns.out_tag == "ntf2_fix"




