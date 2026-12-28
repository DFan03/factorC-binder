"""Pure-local unit tests for Wave 4 (N624-G01) Track 4A arm2 polish + Track 4B balanced RFD4 beam (ZERO RFD3)."""
from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DESIGN_DIR = REPO_ROOT / "scripts" / "design"
if str(DESIGN_DIR) not in sys.path:
    sys.path.insert(0, str(DESIGN_DIR))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, DESIGN_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


gb = _load("n624_glyco_bench")
mc2 = _load("n624_glyco_mc2")
w3 = _load("n624_glyco_wave3")
w4 = _load("n624_glyco_wave4")


def _write_minimal_mmcif(
    path: pathlib.Path,
    rows: list[tuple[str, str, int, str, str, str, tuple[float, float, float]]],
) -> None:
    """Write a minimal valid mmCIF file with `_atom_site`."""
    lines = [
        "data_test",
        "#",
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
        "_atom_site.auth_seq_id",
        "_atom_site.auth_asym_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    chain_ent: dict[str, int] = {}
    for idx, (grp, ch, rn, comp, an, el, (x, y, z)) in enumerate(rows, 1):
        if ch not in chain_ent:
            chain_ent[ch] = len(chain_ent) + 1
        lseq = str(rn) if grp == "ATOM" else "."
        lines.append(
            f"{grp} {idx} {el} {an} . {comp} {ch} {chain_ent[ch]} {lseq} ? "
            f"{x:.3f} {y:.3f} {z:.3f} 1.00 85.00 {rn} {ch} 1"
        )
    lines.append("#")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_arm2_seq() -> str:
    # 215-aa synthetic arm2 with Asn at 1-based position 189
    arr = list("G" * 215)
    arr[188] = "N"
    return "".join(arr)


def _make_clean_binder_seq(tag: int = 0, length: int = 64) -> str:
    """Return a hygiene-passing binder sequence (0 Cys, 0 Pro, 0 sequon, Ala<=0.25, HydroPatch<=5, |Q|<=8)."""
    block = "GDEKRSTQHGDEKRSTQHLV"
    s = (block * ((length // len(block)) + 2))[:length]
    # Mutate one safe residue deterministically per tag so sequences are unique
    alt = "DEKRSTQH"
    pos = (tag * 3) % (length - 4)
    return s[:pos] + alt[tag % len(alt)] + s[pos + 1 :]


def _make_synthetic_arm2_holo_cif(
    path: pathlib.Path,
    binder_seq: str,
    *,
    n_sugars: int = 9,
    place_binder_near_sugar: bool = True,
) -> None:
    """Write a synthetic 215-aa arm2 + binder Chain B + `n_sugars` glycan chains mmCIF."""
    rows: list[tuple[str, str, int, str, str, str, tuple[float, float, float]]] = []
    # Chain A: 215 aa (CTLD 1..129 far away at x=-50..-10, Sushi4 139..201 around x=0..30)
    for r in range(1, 216):
        comp = "ASN" if r == 189 else "GLY"
        if r <= 129:
            base = (-60.0 + 0.3 * r, 30.0 + 0.2 * (r % 5), 0.0)
        else:
            t = r - 139
            base = (0.5 * t, 2.0 * np.sin(0.3 * t), 2.0 * np.cos(0.3 * t))
        rows.append(("ATOM", "A", r, comp, "N", "N", (base[0] - 0.5, base[1], base[2])))
        rows.append(("ATOM", "A", r, comp, "CA", "C", base))
        rows.append(("ATOM", "A", r, comp, "C", "C", (base[0] + 0.5, base[1], base[2])))
        rows.append(("ATOM", "A", r, comp, "O", "O", (base[0] + 0.5, base[1] + 0.5, base[2])))
        if r == 189:
            rows.append(("ATOM", "A", r, comp, "CG", "C", (base[0], base[1] + 1.5, base[2])))
            rows.append(("ATOM", "A", r, comp, "ND2", "N", (base[0], base[1] + 2.8, base[2])))

    # Chain B: binder (first 8 residues within <= 4.5 A of Sushi4/glycan pocket, rest extending out)
    aa1_to_3 = w3.AA1_TO_3
    for i, aa in enumerate(binder_seq, 1):
        comp = aa1_to_3[aa]
        if place_binder_near_sugar and i <= 8:
            base = (25.0 + 0.5 * i, 4.5 + 0.3 * i, 3.0)
        else:
            base = (25.0 + 1.5 * i, 14.0 + 0.5 * (i % 4), 12.0 + 0.4 * (i % 3))
        rows.append(("ATOM", "B", i, comp, "N", "N", (base[0] - 0.5, base[1], base[2])))
        rows.append(("ATOM", "B", i, comp, "CA", "C", base))
        rows.append(("ATOM", "B", i, comp, "C", "C", (base[0] + 0.5, base[1], base[2])))
        rows.append(("ATOM", "B", i, comp, "O", "O", (base[0] + 0.5, base[1] + 0.5, base[2])))
        if comp != "GLY":
            rows.append(("ATOM", "B", i, comp, "CB", "C", (base[0], base[1] - 1.2, base[2])))

    # Sugar chains C.. (n_sugars residues with valid 6-atom pyranose coordinates)
    sugar_ccds = ["NAG", "NAG", "FUC", "BMA", "MAN", "MAN", "NAG", "NAG", "NAG", "NAG", "GAL", "GAL"]
    for s_i in range(n_sugars):
        ch = chr(ord("C") + s_i)
        ccd = sugar_ccds[s_i]
        ox, oy, oz = (25.5 + 1.2 * s_i, 4.2, 0.5)
        # Non-planar 4C1-like chair ring + exocyclic polar atoms
        ring = [
            ("O5", "O", (ox + 0.00, oy + 0.70, oz + 0.25)),
            ("C1", "C", (ox + 1.20, oy + 0.70, oz - 0.25)),
            ("C2", "C", (ox + 1.80, oy - 0.60, oz + 0.25)),
            ("C3", "C", (ox + 0.90, oy - 1.70, oz - 0.25)),
            ("C4", "C", (ox - 0.45, oy - 1.40, oz + 0.25)),
            ("C5", "C", (ox - 0.80, oy - 0.10, oz - 0.25)),
            ("O3", "O", (ox + 1.40, oy - 2.60, oz - 0.25)),
            ("O6", "O", (ox - 1.60, oy + 0.20, oz - 0.50)),
        ]
        for an, el, xyz in ring:
            rows.append(("HETATM", ch, 1, ccd, an, el, xyz))

    _write_minimal_mmcif(path, rows)


class TestN624GlycoWave4(unittest.TestCase):
    """Pure-local unit tests for Wave 4 (Track 4A, Track 4B, scoring, finalists, Tier-1/2)."""

    def test_arm2_holo_polish_expected_len_215_and_pocket_preserved_solmpnn(self) -> None:
        """cmd_wave4_arm2_polish uses expected_target_len=215, n_pos=189, pocket-preserved SolubleMPNN & paired AF3 JSONs."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            run = root / "run"
            (run / "targets").mkdir(parents=True)
            arm2_seq = _make_arm2_seq()
            (run / "targets" / "arm2_436_650.fasta").write_text(f">arm2\n{arm2_seq}\n", encoding="utf-8")

            seed_seq = _make_clean_binder_seq(tag=0, length=64)
            holo_cif = root / "seed_holo.cif"
            _make_synthetic_arm2_holo_cif(holo_cif, seed_seq, n_sugars=9)

            seeds_tsv = root / "seeds_4a.tsv"
            gb.write_tsv(
                seeds_tsv,
                [{
                    "design_id": "w3a_bal_bb03_s2_2",
                    "arm": "track4a_seed",
                    "sub_arm": "track4a_seed",
                    "target_glycoform": "A3G0F",
                    "hotspot_mode": "BALANCED_1TO1",
                    "source_backbone": "w3a_bal_bb03",
                    "sequence": seed_seq,
                    "holo_struct": str(holo_cif),
                }],
            )

            captured_calls: list[dict] = []
            seq_counter = {"n": 1}

            def fake_mpnn(pdb_path, red_res, out_dir, *, bnd_len, seen, target_n, model_type, checkpoint, fixed_res_1based=None, **kw):
                captured_calls.append({
                    "pdb_path": pathlib.Path(pdb_path),
                    "red_res": list(red_res),
                    "fixed_res": list(fixed_res_1based) if fixed_res_1based else [],
                    "model_type": model_type,
                    "pack_side_chains": kw.get("pack_side_chains", False),
                    "target_n": target_n,
                })
                out = []
                for _ in range(target_n):
                    seq_counter["n"] += 1
                    s = _make_clean_binder_seq(tag=seq_counter["n"], length=bnd_len)
                    v = gb.validate_glyco_binder_seq(s, "ligandmpnn", max_ala_frac=0.25)
                    seen.add(s)
                    out.append((s, v, None, "standard"))
                return out

            out_dir = root / "p1"
            with mock.patch.object(mc2, "_run_mpnn_with_sequon_rescue", side_effect=fake_mpnn):
                rc = w4.cmd_wave4_arm2_polish(
                    argparse.Namespace(
                        run=str(run),
                        seeds_tsv=str(seeds_tsv),
                        out_dir=str(out_dir),
                        tag="p1",
                        track="track4a_p1",
                        seqs_per_mode=2,
                        n_samples=32,
                        temperature=0.15,
                        msa_json=str(root / "nonexistent_msa.json"),
                    )
                )
            self.assertEqual(rc, 0)
            self.assertEqual(len(captured_calls), 2)
            # Call 1: full LigandMPNN with pack_side_chains=True on all 64 residues
            self.assertEqual(captured_calls[0]["model_type"], "ligand_mpnn")
            self.assertTrue(captured_calls[0]["pack_side_chains"])
            self.assertEqual(len(captured_calls[0]["red_res"]), 64)
            # Call 2: pocket-preserved exterior SolubleMPNN with non-empty fixed pocket disjoint from exterior
            self.assertEqual(captured_calls[1]["model_type"], "soluble_mpnn")
            self.assertTrue(len(captured_calls[1]["fixed_res"]) > 0)
            self.assertEqual(set(captured_calls[1]["fixed_res"]) & set(captured_calls[1]["red_res"]), set())
            self.assertTrue(captured_calls[1]["pdb_path"].exists())

            # Check seed PDB has 215 Chain A residues and Sushi4 crop PDB has 63 Chain A residues
            seed_pdb_lines = (out_dir / "seed_pdbs" / "w3a_bal_bb03_s2_2.pdb").read_text().splitlines()
            a_res = {int(ln[22:26]) for ln in seed_pdb_lines if ln.startswith("ATOM") and ln[21] == "A"}
            self.assertEqual(len(a_res), 215)
            s4_pdb_lines = (out_dir / "s4_design_pdbs" / "w3a_bal_bb03_s2_2.pdb").read_text().splitlines()
            s4_res = {int(ln[22:26]) for ln in s4_pdb_lines if ln.startswith("ATOM") and ln[21] == "A"}
            self.assertEqual(len(s4_res), 63)

            # Check paired 215-aa arm2 glyco (n_pos=189) + bare AF3 JSONs
            rows = gb.read_tsv(out_dir / "polished_designs.tsv")
            self.assertEqual(len(rows), 4)
            for r in rows:
                did = r["design_id"].lower()
                jg = json.loads((out_dir / "af3_glyco_in" / f"{did}.json").read_text())
                jb = json.loads((out_dir / "af3_bare_in" / f"{did}_bare.json").read_text())
                self.assertEqual(len(jg["sequences"][0]["protein"]["sequence"]), 215)
                self.assertEqual(len(jb["sequences"][0]["protein"]["sequence"]), 215)
                # First covalent bond attaches Chain A residue 189 ND2 -> Chain C C1
                self.assertIn(["A", 189, "ND2"], jg["bondedAtomPairs"][0])
                self.assertNotIn("bondedAtomPairs", jb)

    def test_track4b_custom_seg_ranges_and_a4g2f_fallback(self) -> None:
        """build_arm3a_balanced_rfd4_cif accepts seg_min/seg_max and cmd_wave4_prep_4b configures 3 zero-RFD3 sub-arms."""
        sig = inspect.signature(w3.build_arm3a_balanced_rfd4_cif)
        self.assertIn("seg_min", sig.parameters)
        self.assertIn("seg_max", sig.parameters)
        self.assertEqual(sig.parameters["seg_min"].default, 60)
        self.assertEqual(sig.parameters["seg_max"].default, 100)

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            run = root / "run"
            a3_cif = run / "targets" / "af3_out" / "arm2_a3g0f" / "arm2_a3g0f_model.cif"
            a4_cif = run / "targets" / "af3_out" / "arm2_a4g2f" / "arm2_a4g2f_model.cif"
            _make_synthetic_arm2_holo_cif(a3_cif, _make_clean_binder_seq(0, 60), n_sugars=9)
            _make_synthetic_arm2_holo_cif(a4_cif, _make_clean_binder_seq(1, 60), n_sugars=12)

            calls: list[dict] = []

            def fake_build(in_cif, out_cif, *, seg_min=60, seg_max=100, **kw):
                out_cif.parent.mkdir(parents=True, exist_ok=True)
                out_cif.write_text("data_stub\n", encoding="utf-8")
                calls.append({"in_cif": pathlib.Path(in_cif), "out_cif": pathlib.Path(out_cif), "seg_min": seg_min, "seg_max": seg_max})
                return {"n_rim": 13, "n_sugar": 11, "ratio": 1.182, "n_hot_annotated": 24, "out_cif": str(out_cif)}

            # Case 1: Both A3G0F and A4G2F target CIFs exist
            out1 = root / "t4b_with_a4g2f"
            with mock.patch.object(w3, "build_arm3a_balanced_rfd4_cif", side_effect=fake_build):
                rc = w4.cmd_wave4_prep_4b(
                    argparse.Namespace(
                        run=str(run), out_dir=str(out1),
                        arm2_a3g0f_cif="", arm2_a4g2f_cif="",
                        n_compact=9, n_med=9, n_a4g2f=12,
                    )
                )
            self.assertEqual(rc, 0)
            self.assertEqual([(c["seg_min"], c["seg_max"]) for c in calls], [(60, 85), (80, 100), (60, 100)])
            self.assertEqual(calls[2]["in_cif"], a4_cif)
            mf1 = json.loads((out1 / "prep_4b_manifest.json").read_text())
            self.assertFalse(mf1["rfd3_enabled"])
            self.assertEqual(mf1["sub_arms"]["a4g2f_balanced"]["target_glycoform"], "A4G2F")
            self.assertFalse(mf1["sub_arms"]["a4g2f_balanced"]["used_a3g0f_fallback"])

            # Case 2: A4G2F CIF absent -> falls back to A3G0F CIF while keeping target_glycoform="A4G2F"
            a4_cif.unlink()
            calls.clear()
            out2 = root / "t4b_fallback"
            with mock.patch.object(w3, "build_arm3a_balanced_rfd4_cif", side_effect=fake_build):
                rc = w4.cmd_wave4_prep_4b(
                    argparse.Namespace(
                        run=str(run), out_dir=str(out2),
                        arm2_a3g0f_cif="", arm2_a4g2f_cif="",
                        n_compact=9, n_med=9, n_a4g2f=12,
                    )
                )
            self.assertEqual(rc, 0)
            self.assertEqual(calls[2]["in_cif"], a3_cif)
            mf2 = json.loads((out2 / "prep_4b_manifest.json").read_text())
            self.assertTrue(mf2["sub_arms"]["a4g2f_balanced"]["used_a3g0f_fallback"])
            self.assertEqual(mf2["sub_arms"]["a4g2f_balanced"]["target_glycoform"], "A4G2F")

    def test_select_polish_seeds_diversity_cap_and_ranking(self) -> None:
        """select_polish_seeds enforces max 2/BB cap and ranks by (gate, delta_ipTM, glyco_ipTM)."""
        o1_rows = [
            {"design_id": "bbA_1", "source_backbone": "bbA", "arm2_glyco_ipTM": "0.55", "glycan_contacts_45": "12", "holo_struct": "/h/a1.cif"},
            {"design_id": "bbA_2", "source_backbone": "bbA", "arm2_glyco_ipTM": "0.50", "glycan_contacts_45": "10", "holo_struct": "/h/a2.cif"},
            {"design_id": "bbA_3", "source_backbone": "bbA", "arm2_glyco_ipTM": "0.48", "glycan_contacts_45": "9", "holo_struct": "/h/a3.cif"},
            {"design_id": "bbB_1", "source_backbone": "bbB", "arm2_glyco_ipTM": "0.35", "glycan_contacts_45": "7", "holo_struct": "/h/b1.cif"},
            {"design_id": "bbC_nogate", "source_backbone": "bbC", "arm2_glyco_ipTM": "0.60", "glycan_contacts_45": "2", "holo_struct": "/h/c1.cif"},
        ]
        o2_map = {
            "bbA_1": {"design_id": "bbA_1", "arm2_bare_ipTM": "0.20"},  # d=+0.35, gate=1
            "bbA_2": {"design_id": "bbA_2", "arm2_bare_ipTM": "0.20"},  # d=+0.30, gate=1
            "bbA_3": {"design_id": "bbA_3", "arm2_bare_ipTM": "0.20"},  # d=+0.28, gate=1 (3rd on bbA -> capped!)
            "bbB_1": {"design_id": "bbB_1", "arm2_bare_ipTM": "0.20"},  # d=+0.15, gate=1
            "bbC_nogate": {"design_id": "bbC_nogate", "arm2_bare_ipTM": "0.10"},  # d=+0.50, c45=2 -> gate=0
        }
        chosen = w4.select_polish_seeds(o1_rows, o2_map, None, top_k=4, max_per_bb=2)
        ids = [r["design_id"] for r in chosen]
        self.assertEqual(ids, ["bbA_1", "bbA_2", "bbB_1", "bbC_nogate"])
        self.assertNotIn("bbA_3", ids)
        self.assertEqual(chosen[0]["arm2_delta_ipTM"], "0.3500")

    def test_glyco_ring_pucker_ok_and_score_arm2_complex_w4(self) -> None:
        """glyco_ring_pucker_ok tracks cp_pucker_ok & o1_leak_ok & n_sugars_ok independently of C1 noise, and A4G2F expects 12 sugars."""
        self.assertEqual(w4.expected_sugars_for_glycoform("A3G0F"), 9)
        self.assertEqual(w4.expected_sugars_for_glycoform("A4G2F"), 12)
        self.assertEqual(
            w4.compute_glyco_ring_pucker_ok({"cp_pucker_ok": True, "o1_leak_ok": True, "n_sugars_ok": True, "glyco_stereo_ok": 0}),
            1,
        )
        self.assertEqual(
            w4.compute_glyco_ring_pucker_ok({"cp_pucker_ok": False, "o1_leak_ok": True, "n_sugars_ok": True}),
            0,
        )

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            cif_a4 = root / "d1_model.cif"
            _make_synthetic_arm2_holo_cif(cif_a4, _make_clean_binder_seq(0, 60), n_sugars=12)
            sum_j = root / "d1_summary_confidences.json"
            conf_j = root / "d1_confidences.json"
            sum_j.write_text(json.dumps({
                "chain_pair_iptm": [
                    [0.80, 0.55, 0.90],
                    [0.55, 0.85, 0.65],
                    [0.90, 0.65, 0.90],
                ],
                "iptm": 0.65,
            }), encoding="utf-8")
            # Minimal PAE over 6 tokens (2 A, 2 B, 2 C)
            conf_j.write_text(json.dumps({
                "token_chain_ids": ["A", "A", "B", "B", "C", "C"],
                "pae": [[1.0] * 6 for _ in range(6)],
            }), encoding="utf-8")

            sc_g = w4.score_arm2_complex_w4(sum_j, conf_j, cif_a4, bare=False, glycoform="A4G2F")
            self.assertIn("glyco_ring_pucker_ok", sc_g)
            self.assertEqual(sc_g["arm2_ctld_contacts"], 0)
            self.assertEqual(sc_g["intact_clash_ok"], 1)
            self.assertGreater(sc_g["glycan_contacts_45"], 0)

            bare_sum_j = root / "d1_bare_summary_confidences.json"
            bare_sum_j.write_text(json.dumps({
                "chain_pair_iptm": [[0.80, 0.55], [0.55, 0.85]],
                "chain_iptm": [0.55, 0.55],
                "iptm": 0.55,
            }), encoding="utf-8")
            sc_b = w4.score_arm2_complex_w4(bare_sum_j, conf_j, cif_a4, bare=True, glycoform="A4G2F")
            self.assertAlmostEqual(sc_b["arm2_bare_ipTM"], 0.55, places=4)

    def test_prep_final_decoys_o4_histag_reglyco_and_report_tiers(self) -> None:
        """cmd_wave4_prep_final extracts N523/N767 via mc2.DECOY_SITES + p1._extract_subseq_from_msa, and wave4_report scores Tier-1/2 + Overath."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            run = root / "run"
            (run / "targets").mkdir(parents=True)
            arm2_seq = _make_arm2_seq()
            (run / "targets" / "arm2_436_650.fasta").write_text(f">arm2\n{arm2_seq}\n", encoding="utf-8")

            # Build synthetic 994-aa mature Factor C cached MSA JSON (starts at UniProt 26 -> index = uniprot - 26)
            full_fc = list("G" * 994)
            full_fc[436 - 26 : 650 - 26 + 1] = list(arm2_seq)
            full_fc[523 - 26] = "N"  # UniProt 523
            full_fc[624 - 26] = "N"  # UniProt 624
            full_fc[767 - 26] = "N"  # UniProt 767
            full_fc_seq = "".join(full_fc)
            msa_json = root / "msa_full_data.json"
            msa_json.write_text(json.dumps({
                "sequences": [{
                    "protein": {
                        "id": "A",
                        "sequence": full_fc_seq,
                        "unpairedMsa": f">fc\n{full_fc_seq}\n",
                        "pairedMsa": "",
                        "templates": [],
                    }
                }]
            }), encoding="utf-8")

            # Create 2 synthetic finalists (one Tier-1 pass, one Tier-2 pass) + 1 untested decoy fail
            s_t1 = _make_clean_binder_seq(tag=1, length=64)
            s_t2 = _make_clean_binder_seq(tag=2, length=64)

            o1_dir = root / "src_o1"
            o2_dir = root / "src_o2"
            for did, seq in (("cand_t1", s_t1), ("cand_t2", s_t2)):
                g_sub = o1_dir / did
                b_sub = o2_dir / f"{did}_bare"
                _make_synthetic_arm2_holo_cif(g_sub / f"{did}_model.cif", seq, n_sugars=9)
                _make_synthetic_arm2_holo_cif(b_sub / f"{did}_bare_model.cif", seq, n_sugars=0)
                for sub_p, nm in ((g_sub, did), (b_sub, f"{did}_bare")):
                    (sub_p / f"{nm}_summary_confidences.json").write_text(json.dumps({"iptm": 0.7}), encoding="utf-8")
                    (sub_p / f"{nm}_confidences.json").write_text(json.dumps({"atom_plddts": [90.0]}), encoding="utf-8")

            o1_tsv = root / "o1.tsv"
            o2_tsv = root / "o2.tsv"
            gb.write_tsv(o1_tsv, [
                {
                    "campaign_id": "N624-G01", "cycle": "p2", "arm": "track4a", "sub_arm": "track4a",
                    "target_glycoform": "A3G0F", "source_backbone": "bb1", "sequence_track": "ligandmpnn",
                    "design_id": "cand_t1", "binder_len": 64, "sequence": s_t1,
                    "cys_cnt": 0, "pro_cnt": 0, "sequon_cnt": 0, "track": "track4a_p2",
                    "arm2_glyco_ipTM": "0.6800", "glyco_ipSAE_total": "0.5500", "glyco_ipSAE_glycan": "0.3500",
                    "sushi4_aligned_core_rmsd": "1.2000", "glyco_stereo_ok": "1", "glyco_ring_pucker_ok": "1",
                    "glycan_contacts_45": "14", "n_sugars_contacted": "3", "glycan_hbonds_35": "4",
                    "unsat_buried_stem_polars": "1", "glycan_delta_rasa": "180.0",
                    "sushi4_rim_residues": "8", "sushi4_rim_atoms": "24",
                    "arm2_neck_contacts": "0", "arm2_ctld_contacts": "0", "intact_clash_ok": "1",
                },
                {
                    "campaign_id": "N624-G01", "cycle": "p1", "arm": "track4b_rfd4", "sub_arm": "a4g2f_balanced",
                    "target_glycoform": "A4G2F", "source_backbone": "bb2", "sequence_track": "hybrid_solmpnn",
                    "design_id": "cand_t2", "binder_len": 64, "sequence": s_t2,
                    "cys_cnt": 0, "pro_cnt": 0, "sequon_cnt": 0, "track": "track4b_p1",
                    "arm2_glyco_ipTM": "0.5700", "glyco_ipSAE_total": "0.4400", "glyco_ipSAE_glycan": "0.2400",
                    "sushi4_aligned_core_rmsd": "2.7000", "glyco_stereo_ok": "1", "glyco_ring_pucker_ok": "1",
                    "glycan_contacts_45": "7", "n_sugars_contacted": "2", "glycan_hbonds_35": "2",
                    "unsat_buried_stem_polars": "2", "glycan_delta_rasa": "110.0",
                    "sushi4_rim_residues": "6", "sushi4_rim_atoms": "18",
                    "arm2_neck_contacts": "0", "arm2_ctld_contacts": "0", "intact_clash_ok": "1",
                },
            ])
            gb.write_tsv(o2_tsv, [
                {"design_id": "cand_t1", "arm2_bare_ipTM": "0.2500", "arm2_bare_ipSAE": "0.1500", "bare_nc45": "2"},
                {"design_id": "cand_t2", "arm2_bare_ipTM": "0.3000", "arm2_bare_ipSAE": "0.2800", "bare_nc45": "3"},
            ])

            fin_dir = root / "final"
            rc = w4.cmd_wave4_prep_final(
                argparse.Namespace(
                    run=str(run),
                    out_dir=str(fin_dir),
                    source=[f"4a_p2:{o1_tsv}:{o2_tsv}:{o1_dir}:{o2_dir}"],
                    top_k=10,
                    max_per_bb=2,
                    msa_json=str(msa_json),
                )
            )
            self.assertEqual(rc, 0)
            # Verify decoys created using mc2.DECOY_SITES (N523 & N767)
            for did in ("cand_t1", "cand_t2"):
                for dtag, (lo, hi, n_u) in mc2.DECOY_SITES.items():
                    dp = fin_dir / "af3_decoy_in" / f"{did}_decoy_{dtag.lower()}.json"
                    self.assertTrue(dp.exists(), f"Missing decoy JSON {dp}")
                    dj = json.loads(dp.read_text())
                    dseq = dj["sequences"][0]["protein"]["sequence"]
                    self.assertEqual(len(dseq), hi - lo + 1)
                    self.assertEqual(dseq[n_u - lo], "N")
                # 3 O4 breadth JSONs (skipping own target_glycoform) in 215-aa arm2
                o4_jsons = list((fin_dir / "af3_o4_breadth_in").glob(f"{did}__*.json"))
                self.assertEqual(len(o4_jsons), 3)
                # Both N_his and C_his JSONs
                self.assertTrue((fin_dir / "af3_histag_in" / f"{did}_n_his.json").exists())
                self.assertTrue((fin_dir / "af3_histag_in" / f"{did}_c_his.json").exists())
                # ReGlyco PDB has +435 offset (Asn189 -> resSeq 624)
                rg_lines = (fin_dir / "reglyco_pdbs" / f"{did}.pdb").read_text().splitlines()
                asn624 = [ln for ln in rg_lines if ln.startswith("ATOM") and ln[21] == "A" and int(ln[22:26]) == 624 and ln[17:20].strip() == "ASN"]
                self.assertTrue(len(asn624) > 0)

            # Populate synthetic validation outputs for wave4_report
            gb.write_tsv(fin_dir / "tmol_scored.tsv", [
                {
                    "design_id": "cand_t1", "sc_python": "0.6800", "tmol_E_int_glyco": "-38.5000",
                    "tmol_E_int_bare": "-12.0000", "delta_e_tmol": "-26.5000", "biotite_dSASA": "1650.0",
                    "tmol_E_per_dSASA_x100": "-2.3333", "post_relax_stereo_ok": "1",
                },
                {
                    "design_id": "cand_t2", "sc_python": "0.6000", "tmol_E_int_glyco": "-22.0000",
                    "tmol_E_int_bare": "-15.0000", "delta_e_tmol": "-7.0000", "biotite_dSASA": "1200.0",
                    "tmol_E_per_dSASA_x100": "-1.8333", "post_relax_stereo_ok": "1",
                },
            ])
            # Monomer AF3 outputs (copy binder coordinates onto Chain A for ~0 A mono_rmsd)
            for did, seq in (("cand_t1", s_t1), ("cand_t2", s_t2)):
                mdir = fin_dir / "af3_mono_out" / f"{did}_mono"
                mdir.mkdir(parents=True, exist_ok=True)
                (mdir / f"{did}_mono_summary_confidences.json").write_text(json.dumps({"ptm": 0.9}), encoding="utf-8")
                (mdir / f"{did}_mono_confidences.json").write_text(json.dumps({"atom_plddts": [91.5, 92.5]}), encoding="utf-8")
                # Build monomer CIF whose Chain A CA coordinates match holo Chain B CA
                h_atoms = w3.parse_mmcif_heavy_atoms(o1_dir / did / f"{did}_model.cif")
                m_rows = [
                    ("ATOM", "A", a["resnum"], a["comp"], a["atom"], a["elem"], tuple(a["xyz"]))
                    for a in h_atoms if a["chain"] == "B"
                ]
                _write_minimal_mmcif(mdir / f"{did}_mono_model.cif", m_rows)

                # Decoy AF3 outputs (clean <= 0.20)
                for dtag in ("n523", "n767"):
                    dd = fin_dir / "af3_decoy_out" / f"{did}_decoy_{dtag}"
                    dd.mkdir(parents=True, exist_ok=True)
                    (dd / f"{did}_decoy_{dtag}_summary_confidences.json").write_text(
                        json.dumps({"chain_pair_iptm": [[0.8, 0.12, 0.9], [0.12, 0.8, 0.15], [0.9, 0.15, 0.9]], "iptm": 0.15}),
                        encoding="utf-8",
                    )
                    (dd / f"{did}_decoy_{dtag}_confidences.json").write_text("{}", encoding="utf-8")
                    (dd / f"{did}_decoy_{dtag}_model.cif").write_text("data_stub\n", encoding="utf-8")

                # O4 breadth outputs (all 4 glycoforms >= 0.65 for cand_t1 -> pan_glyco_all)
                for gf_k in ("A1G0F", "A3G0F", "A4G2F", "A3G0"):
                    od = fin_dir / "af3_o4_breadth_out" / f"{did}__{gf_k.lower()}"
                    od.mkdir(parents=True, exist_ok=True)
                    val = 0.66 if did == "cand_t1" else 0.50
                    (od / f"{did}__{gf_k.lower()}_summary_confidences.json").write_text(
                        json.dumps({"chain_pair_iptm": [[0.8, val, 0.9], [val, 0.8, val], [0.9, val, 0.9]], "iptm": val}),
                        encoding="utf-8",
                    )

                # His6 outputs
                hd = fin_dir / "af3_histag_out" / f"{did}_c_his"
                hd.mkdir(parents=True, exist_ok=True)
                (hd / f"{did}_c_his_summary_confidences.json").write_text(
                    json.dumps({"chain_pair_iptm": [[0.8, 0.62, 0.9], [0.62, 0.8, 0.64], [0.9, 0.64, 0.9]], "iptm": 0.64}),
                    encoding="utf-8",
                )
                (hd / f"{did}_c_his_confidences.json").write_text("{}", encoding="utf-8")
                (hd / f"{did}_c_his_model.cif").write_text("data_stub\n", encoding="utf-8")

            # ReGlyco scores
            gb.write_tsv(fin_dir / "reglyco_out" / "scores.tsv", [
                {"complex": "cand_t1", "glycan": "A3G0F", "v2_frac17": "0.10", "v2_median_mind": "2.4"},
                {"complex": "cand_t2", "glycan": "A4G2F", "v2_frac17": "0.25", "v2_median_mind": "2.1"},
            ])

            master_tsv = root / "wave4_master.tsv"
            rc = w4.cmd_wave4_report(
                argparse.Namespace(
                    final_dir=str(fin_dir),
                    all_paired_tsv="",
                    final_tsv="",
                    relax_tsv="",
                    out_tsv=str(master_tsv),
                )
            )
            self.assertEqual(rc, 0)
            mrows = {r["design_id"]: r for r in gb.read_tsv(master_tsv)}
            self.assertEqual(mrows["cand_t1"]["tier"], "tier1")
            self.assertEqual(mrows["cand_t1"]["tier1_pass"], "1")
            self.assertEqual(mrows["cand_t1"]["breadth_class"], "pan_glyco_all")
            self.assertEqual(mrows["cand_t1"]["histag_pass"], "1")
            self.assertEqual(mrows["cand_t1"]["reglyco_pass"], "1")
            self.assertEqual(mrows["cand_t1"]["sc_python"], "0.6800")
            self.assertEqual(mrows["cand_t1"]["tmol_E_per_dSASA_x100"], "-2.3333")
            self.assertEqual(mrows["cand_t1"]["glyco_ring_pucker_ok"], "1")

            self.assertEqual(mrows["cand_t2"]["tier"], "tier2")
            self.assertEqual(mrows["cand_t2"]["tier1_pass"], "0")
            self.assertEqual(mrows["cand_t2"]["tier2_pass"], "1")

            # Verify untested decoy cannot pass Tier-1/Tier-2
            untested = dict(mrows["cand_t1"])
            untested["decoy_n523_iptm"] = ""
            res_untested = w4.evaluate_wave4_tier(untested)
            self.assertEqual(res_untested["tier"], "fail")
            self.assertIn("decoy_n523_untested", res_untested["fail_reasons"])

            # Verify CTLD clash cannot pass Tier-1/Tier-2
            clashed = dict(mrows["cand_t1"])
            clashed["arm2_ctld_contacts"] = "4"
            clashed["intact_clash_ok"] = ""
            res_clashed = w4.evaluate_wave4_tier(clashed)
            self.assertEqual(res_clashed["tier"], "fail")
            self.assertIn("intact_clash_ok!=1", res_clashed["fail_reasons"])

    def test_prep_4a_seeds_dynamic_rglob_and_zero_rfd3_in_runner(self) -> None:
        """cmd_wave4_prep_4a_seeds dynamically discovers w2a_bb02_hybsol1_cand01 via rglob, and runner has ZERO RFD3."""
        with tempfile.TemporaryDirectory() as td:
            run = pathlib.Path(td) / "run"
            s0 = _make_clean_binder_seq(tag=0, length=60)
            s1 = _make_clean_binder_seq(tag=1, length=62)
            _make_synthetic_arm2_holo_cif(
                run / "stage2c_arm2_direct" / "val" / "oracle5" / "af3_arm2_out" / "w2a_bb02_hybsol1_cand01_arm2" / "w2a_bb02_hybsol1_cand01_arm2_model.cif",
                s0,
                n_sugars=9,
            )
            _make_synthetic_arm2_holo_cif(
                run / "wave3_dryrun" / "af3_o1_out" / "w3a_bal_bb03_s2_2" / "w3a_bal_bb03_s2_2_model.cif",
                s1,
                n_sugars=9,
            )
            out_tsv = pathlib.Path(td) / "seeds_4a.tsv"
            rc = w4.cmd_wave4_prep_4a_seeds(argparse.Namespace(run=str(run), out_tsv=str(out_tsv)))
            self.assertEqual(rc, 0)
            rows = gb.read_tsv(out_tsv)
            self.assertEqual([r["design_id"] for r in rows], ["w2a_bb02_hybsol1_cand01", "w3a_bal_bb03_s2_2"])
            self.assertEqual(rows[0]["sequence"], s0)
            self.assertEqual(rows[1]["sequence"], s1)

        # Confirm run_n624_glyco_wave4.sh contains ZERO rfd3 invocations
        sh_txt = (DESIGN_DIR / "run_n624_glyco_wave4.sh").read_text(encoding="utf-8")
        self.assertNotIn("rfd3_latest.ckpt", sh_txt)
        self.assertNotIn("FOUNDRY_CHECKPOINT_DIRS", sh_txt)
        self.assertNotIn("rfd3 design", sh_txt)


if __name__ == "__main__":
    unittest.main()
