"""Unit tests for n624_glyco_physics.py, n624_glyco_mc2.py, and .cif.gz loading (Run-2 patches)."""
from __future__ import annotations

import gzip
import importlib.util
import json
import math
import pathlib
import sys
import tempfile
import unittest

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
gp = _load("n624_glyco_physics")
mc2 = _load("n624_glyco_mc2")

TEST_S4_SEQ = ("A" * 50) + "N" + ("G" * 12)
TEST_ARM2_SEQ = ("E" * 188) + "N" + ("K" * 26)
TEST_BINDER_SEQ = (
    "MKELKEQLEKIAKEANSLSNLDKAVEELVKIIEKNKLDFLSLVQRKGNDETLAEKLKEKKSDVKIEIIE"
)


class TestN624GlycoPhysicsAndMC2(unittest.TestCase):
    """Comprehensive tests for Python SC, tmol physics, Track S2 pocket preservation, and Run-2 prep."""

    def test_python_sc_complementary_vs_separated_and_calibration(self) -> None:
        """Lawrence & Colman Python SC scores tight complementary patches high (>0.65) and separated chains 0.0."""
        # Two parallel complementary covalent-spaced (1.45 A) 5x5 atomic sheets at united-atom vdW contact (2*1.88=3.76 A)
        side_a = [
            {"chain_id": "A", "res_id": i * 5 + j + 1, "res_name": "ALA", "atom_name": "CA", "element": "C",
             "coord": (i * 1.45, j * 1.45, 0.0)}
            for i in range(5) for j in range(5)
        ]
        side_b_tight = [
            {"chain_id": "B", "res_id": i * 5 + j + 1, "res_name": "ALA", "atom_name": "CA", "element": "C",
             "coord": (i * 1.45, j * 1.45, 3.76)}
            for i in range(5) for j in range(5)
        ]
        # Gapped / poorly-packed sheet (1.1 A cavity across interface) scores sharply lower SC than tight vdW contact
        side_b_gapped = [
            dict(a, coord=(a["coord"][0], a["coord"][1], 4.86)) for a in side_b_tight
        ]
        side_b_far = [
            dict(a, coord=(a["coord"][0], a["coord"][1], 15.0)) for a in side_b_tight
        ]

        res_tight = gp.compute_sc_python(side_a, side_b_tight, dots_per_atom=128)
        res_tight_repeat = gp.compute_sc_python(side_a, side_b_tight, dots_per_atom=128)
        res_gapped = gp.compute_sc_python(side_a, side_b_gapped, dots_per_atom=128)
        self.assertIn("sc_raw", res_tight)
        self.assertGreaterEqual(res_tight["sc"], res_tight["sc_raw"])
        self.assertGreaterEqual(res_tight["sc"], 0.0)
        self.assertLessEqual(res_tight["sc"], 1.0)
        self.assertGreater(res_tight["sc"], 0.65, res_tight)
        self.assertGreater(res_tight["sc_raw"], res_gapped["sc_raw"] + 0.15, (res_tight, res_gapped))
        self.assertGreater(res_tight["sc"], res_gapped["sc"] + 0.10, (res_tight, res_gapped))
        self.assertAlmostEqual(res_tight["sc_a2b"], res_tight["sc_b2a"], places=2)
        self.assertAlmostEqual(res_tight["sc"], res_tight_repeat["sc"], places=6)
        self.assertGreater(res_tight["n_dots_a"], 20)
        self.assertGreater(res_tight["n_dots_b"], 20)

        res_far = gp.compute_sc_python(side_a, side_b_far, dots_per_atom=64)
        self.assertEqual(res_far["sc"], 0.0)
        self.assertEqual(res_far["sc_raw"], 0.0)
        self.assertEqual(res_far["n_dots_a"], 0)

        # Biotite/fallback dSASA + delta_e_tmol helper
        dsasa_tight = gp.compute_biotite_dsasa(side_a, side_b_tight)
        dsasa_far = gp.compute_biotite_dsasa(side_a, side_b_far)
        self.assertGreater(dsasa_tight, 50.0)
        self.assertAlmostEqual(dsasa_far, 0.0, places=5)
        self.assertAlmostEqual(gp.compute_delta_e_tmol(-42.5, -28.0), -14.5)

        # Calibrate against real 16-row Rosetta ground-truth TSV if present in repo
        b02_tsv = REPO_ROOT / "results" / "n624_b02_overath_metrics.tsv"
        if b02_tsv.exists():
            rows = gb.read_tsv(b02_tsv)
            self.assertEqual(len(rows), 16)
            # Synthetic linear perturbation of Rosetta sc_value verifies exact correlation/slope math
            fake_py = {r["name"]: 0.9 * float(r["rosetta_sc_value"]) + 0.05 for r in rows}
            cal = gp.calibrate_sc_against_rosetta(b02_tsv, fake_py)
            self.assertEqual(cal["n"], 16)
            self.assertAlmostEqual(cal["pearson_r"], 1.0, places=5)
            self.assertAlmostEqual(cal["slope"], 1.0 / 0.9, places=4)

    def test_track_s2_pocket_sidechain_preservation_and_fixed_positions(self) -> None:
        """prepare_pocket_preserved_pdb keeps full <=6 A pocket sidechains and strips only >6 A exterior."""
        pdb_lines = [
            # Chain A target atom at (0, 0, 0)
            "ATOM      1  CA  ASN A  51       0.000   0.000   0.000  1.00 30.00           C",
            # Sugar HETATM at (2, 0, 0)
            "HETATM    2  C1  NAG C   1       2.000   0.000   0.000  1.00 30.00           C",
            # Chain B res 1 (POCKET: within 4 A of sugar C1) with sidechain CG + OD1 + OD2
            "ATOM      3  N   ASP B   1       5.000   0.000   0.000  1.00 30.00           N",
            "ATOM      4  CA  ASP B   1       5.500   1.000   0.000  1.00 30.00           C",
            "ATOM      5  C   ASP B   1       6.500   1.000   0.000  1.00 30.00           C",
            "ATOM      6  O   ASP B   1       7.000   2.000   0.000  1.00 30.00           O",
            "ATOM      7  CB  ASP B   1       5.000   2.000   0.000  1.00 30.00           C",
            "ATOM      8  CG  ASP B   1       4.500   2.500   0.000  1.00 30.00           C",
            "ATOM      9  OD1 ASP B   1       4.000   2.000   0.000  1.00 30.00           O",
            # Chain B res 2 (EXTERIOR: 20 A away) with sidechain CG + CD + OE1 that MUST be stripped
            "ATOM     10  N   GLU B   2      20.000   0.000   0.000  1.00 30.00           N",
            "ATOM     11  CA  GLU B   2      21.000   0.000   0.000  1.00 30.00           C",
            "ATOM     12  C   GLU B   2      22.000   0.000   0.000  1.00 30.00           C",
            "ATOM     13  O   GLU B   2      22.500   1.000   0.000  1.00 30.00           O",
            "ATOM     14  CB  GLU B   2      21.000   1.500   0.000  1.00 30.00           C",
            "ATOM     15  CG  GLU B   2      21.000   2.800   0.000  1.00 30.00           C",
            "ATOM     16  OE1 GLU B   2      21.000   4.000   0.000  1.00 30.00           O",
            "END",
        ]
        with tempfile.TemporaryDirectory() as td:
            p_in = pathlib.Path(td) / "in.pdb"
            p_out = pathlib.Path(td) / "out.pdb"
            p_in.write_text("\n".join(pdb_lines) + "\n", encoding="utf-8")

            pocket = mc2.pocket_res_1based_from_pdb(p_in, cutoff=6.0)
            self.assertEqual(pocket, {1})

            # Case A: matching packed/holo pocket -> full sidechain atoms preserved!
            stats = mc2.prepare_pocket_preserved_pdb(p_in, p_out, pocket_res_1based=pocket, new_seq="DK")
            self.assertEqual(stats["n_pocket_residues"], 1)
            self.assertEqual(stats["n_pocket_sc_atoms_kept"], 2)  # CG + OD1 preserved!
            self.assertEqual(stats["n_pocket_residues_mutated"], 0)
            self.assertEqual(stats["n_exterior_sc_atoms_stripped"], 2)  # CG + OE1 stripped!
            out_txt = p_out.read_text(encoding="utf-8")
            self.assertIn("OD1 ASP B   1", out_txt)
            self.assertIn("CG  ASP B   1", out_txt)
            self.assertNotIn("OE1", out_txt)
            self.assertIn("CA  LYS B   2", out_txt)
            self.assertIn("HETATM    2  C1  NAG C   1", out_txt)

            # Case B: raw backbone mismatch (e.g. CYS pocket -> mutated to new_seq='SK', zero CYS/SG leak!)
            p_raw = pathlib.Path(td) / "raw_cys.pdb"
            p_mut = pathlib.Path(td) / "mut.pdb"
            p_raw.write_text(
                "\n".join(ln.replace("ASP B   1", "CYS B   1").replace("OD1", "SG ") for ln in pdb_lines) + "\n",
                encoding="utf-8",
            )
            stats_b = mc2.prepare_pocket_preserved_pdb(p_raw, p_mut, pocket_res_1based=pocket, new_seq="SK")
            self.assertEqual(stats_b["n_pocket_residues_mutated"], 1)
            mut_txt = p_mut.read_text(encoding="utf-8")
            self.assertIn("CA  SER B   1", mut_txt)
            self.assertNotIn("CYS", mut_txt)
            self.assertNotIn("SG ", mut_txt)

            # Verify --fixed_residues (NOT --fixed_positions!) is emitted & overlap raises ValueError
            cmd = mc2._build_mpnn_cmd(
                p_out,
                red_res_1based=[2],
                out_dir=pathlib.Path(td) / "mpnn",
                model_type="soluble_mpnn",
                checkpoint=mc2.SOL_MPNN_WT,
                seed=42,
                fixed_res_1based=[1],
            )
            self.assertIn("--fixed_residues", cmd)
            self.assertNotIn("--fixed_positions", cmd)
            self.assertEqual(cmd[cmd.index("--fixed_residues") + 1], "B1")
            self.assertEqual(cmd[cmd.index("--redesigned_residues") + 1], "B2")
            with self.assertRaises(ValueError):
                mc2._build_mpnn_cmd(
                    p_out, red_res_1based=[1, 2], out_dir=pathlib.Path(td) / "mpnn",
                    model_type="soluble_mpnn", checkpoint=mc2.SOL_MPNN_WT, seed=1, fixed_res_1based=[1],
                )

    def test_mc2_rfd3_rfd4_beam_chai1_and_oracle5_prep(self) -> None:
        """Composite Run-2 specs (50 RFD4 + 10 RFD3; zero BoltzGen/Boltz-2), optional Chai-1 finalist, and Oracle 5."""
        # 1. RFD3 composite specs include 5 Sushi4 rim hotspots + stem sugars
        r3 = mc2.build_rfd3_composite_specs(pathlib.Path("/tmp/t"), glycoforms=("A3G0F",))
        self.assertIn("a3g0f_stem_fuc", r3)
        self.assertIn("E1", r3["a3g0f_stem_fuc"]["select_hotspots"])
        self.assertNotIn("E1", r3["a3g0f_stem_nofuc"]["select_hotspots"])
        for rim_r in mc2.ARM2_COMPOSITE_RIM_RES:
            self.assertEqual(r3["a3g0f_stem_fuc"]["select_hotspots"][f"A{rim_r}"], "ALL")

        # 2. RFD4 beam search overrides (shipped sm_binder_hbond_search preset)
        ov = mc2.rfd4_beam_search_overrides()
        self.assertIn("inference_experiment=sm_binder_hbond_search", ov)
        self.assertIn("recycle_strategy=high/midpeak", ov)

        # 3. Optional Chai-1 finalist pairs (no Boltz-2) + Oracle 5 (mono, arm2, N523/N767, His6)
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            designs = [{"design_id": "d_test_1", "target_glycoform": "A3G0F", "sequence": TEST_BINDER_SEQ}]
            c3 = mc2.prep_chai1_finalist_pairs(
                designs,
                target_seq=TEST_S4_SEQ,
                target_n_pos=51,
                chai1_dir=root / "c1",
            )
            self.assertEqual(c3, {"chai1_fastas": 2})
            self.assertTrue((root / "c1" / "d_test_1_glyco.fasta").exists())
            self.assertTrue((root / "c1" / "d_test_1_glyco_restraints.csv").exists())
            self.assertTrue((root / "c1" / "d_test_1_bare.fasta").exists())

            # Oracle 5 prep
            d_n523 = ("Q" * 50) + "N" + ("S" * 50)
            d_n767 = ("D" * 50) + "N" + ("E" * 50)
            c5 = mc2.prep_oracle5_inputs(
                designs,
                arm2_seq=TEST_ARM2_SEQ,
                decoy_seqs={"N523": (d_n523, 51), "N767": (d_n767, 51)},
                msa_json=None,
                out_dir=root / "o5",
            )
            self.assertEqual(c5["mono"], 1)
            self.assertEqual(c5["arm2"], 1)
            self.assertEqual(c5["decoys"], 2)
            self.assertEqual(c5["histag_valid"], 2)
            self.assertTrue((root / "o5" / "af3_decoy_in" / "d_test_1_decoy_n523.json").exists())
            self.assertTrue((root / "o5" / "af3_decoy_in" / "d_test_1_decoy_n767.json").exists())

            # His6 tag hygiene blocks Cys/Pro
            ht_bad = mc2.build_histag_variants("P" + TEST_BINDER_SEQ[1:])
            self.assertFalse(ht_bad["N_his"]["seq_ok"])
            self.assertFalse(ht_bad["C_his"]["seq_ok"])

            # End-to-end mc2_report: verifies bare_ipTM=0.0 falsy-zero fix, Oracle 5 decoy+histag, optional Chai-1
            wd = root / "rep_wd"
            for sub in (
                wd / "oracle5" / "af3_decoy_out" / "d_test_1_decoy_n523",
                wd / "oracle5" / "af3_decoy_out" / "d_test_1_decoy_n767",
                wd / "oracle5" / "af3_histag_out" / "d_test_1_n_his",
                wd / "reglyco_out",
            ):
                sub.mkdir(parents=True, exist_ok=True)
            for p_sum, val in (
                (wd / "oracle5" / "af3_decoy_out" / "d_test_1_decoy_n523" / "d_test_1_decoy_n523_summary_confidences.json", 0.15),
                (wd / "oracle5" / "af3_decoy_out" / "d_test_1_decoy_n767" / "d_test_1_decoy_n767_summary_confidences.json", 0.20),
                (wd / "oracle5" / "af3_histag_out" / "d_test_1_n_his" / "d_test_1_n_his_summary_confidences.json", 0.62),
            ):
                p_sum.write_text(json.dumps({"chain_iptm": [0.7, val, 0.9], "chain_pair_iptm": [[0.8, val, 0.9], [val, 0.8, val]]}), encoding="utf-8")
                stem = p_sum.name.replace("_summary_confidences.json", "")
                (p_sum.parent / f"{stem}_confidences.json").write_text("{}", encoding="utf-8")
                (p_sum.parent / f"{stem}_model.cif").write_text("", encoding="utf-8")
            gb.write_tsv(wd / "reglyco_out" / "scores.tsv", [{"complex": "d_test_1", "v2_frac17": 0.12, "v2_median_mind": 2.4}])

            o1_tsv = wd / "o1.tsv"
            o2_tsv = wd / "o2.tsv"
            rel_tsv = wd / "rel.tsv"
            des_tsv = wd / "des.tsv"
            out_tsv = wd / "master.tsv"
            gb.write_tsv(des_tsv, [{"design_id": "d_test_1", "track": "track2a", "hotspot_mode": "STEM_FUC"}])
            gb.write_tsv(
                o1_tsv,
                [{
                    "campaign_id": "N624-G01", "cycle": "mc2", "arm": "A_rfd4_plain", "target_glycoform": "A3G0F",
                    "source_backbone": "bb01", "sequence_track": "ligandmpnn", "design_id": "d_test_1",
                    "binder_len": len(TEST_BINDER_SEQ), "sequence": TEST_BINDER_SEQ,
                    "cys_cnt": 0, "pro_cnt": 0, "sequon_cnt": 0, "n_predicted_structures": 1,
                    "glyco_stereo_ok": 0, "glyco_ipTM": 0.72, "glyco_ipSAE_total": 0.58, "glyco_ipSAE_glycan": 0.35,
                    "glyco_core_rmsd": 1.2, "glycan_contacts_45": 11, "n_sugars_contacted": 3, "glycan_hbonds_35": 3,
                    "ch_pi_contacts": 0, "unsat_buried_stem_polars": 1, "glycan_delta_rasa": 140.0,
                    "sushi4_rim_residues": 9, "sushi4_rim_atoms": 20, "sushi4_rim_contacts": 9,
                    "mono_plddt": 88.0, "mono_rmsd": 0.9, "intact_clash_ok": 1,
                    "arm2_glyco_ipTM": 0.61, "arm2_glycan_contacts": 8,
                }],
            )
            # bare_ipTM = 0.0 tests the falsy-zero bug fix!
            gb.write_tsv(o2_tsv, [{"design_id": "d_test_1", "bare_ipTM": 0.0, "bare_ipSAE": 0.0, "bare_nc45": 0}])
            gb.write_tsv(
                rel_tsv,
                [{
                    "design_id": "d_test_1", "sc_python": 0.70, "tmol_E_int_glyco": -45.0, "tmol_E_int_bare": -20.0,
                    "delta_e_tmol": -25.0, "biotite_dSASA": 1100.0, "tmol_E_per_dSASA_x100": -4.09, "post_relax_stereo_ok": 1,
                }],
            )
            rc = mc2.main([
                "mc2_report", "--work-dir", str(wd), "--o1-tsv", str(o1_tsv), "--o2-tsv", str(o2_tsv),
                "--relax-tsv", str(rel_tsv), "--designs-tsv", str(des_tsv), "--track", "track2a", "--out-tsv", str(out_tsv),
            ])
            self.assertEqual(rc, 0)
            mrows = gb.read_tsv(out_tsv)
            self.assertEqual(len(mrows), 1)
            r0 = mrows[0]
            self.assertEqual(r0["breadth_class"], "single_selective")  # bare=0.0 must NOT become 9.0!
            self.assertEqual(int(r0["histag_pass"]), 1)
            self.assertAlmostEqual(float(r0["decoy_n523_iptm"]), 0.15)
            self.assertAlmostEqual(float(r0["decoy_n767_iptm"]), 0.20)
            self.assertEqual(int(r0["reglyco_pass"]), 1)
            self.assertEqual(r0["tier"], "tier1", r0)
            self.assertEqual(int(r0["tier1_pass"]), 1)

    def test_mc2_select_funnel_require_intact_clash_ok(self) -> None:
        """mc2_select_funnel --require-intact-clash-ok rejects CTLD-clashing poses while passing clash-free poses."""
        import types
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            o1_dir = root / "af3_o1_out"
            # Write minimal AF3 run dirs + 63-aa Chain A + 10-aa Chain B PDB/CIF structures
            def _make_pdb_text(z_shift: float) -> str:
                lines = []
                serial = 1
                for i in range(1, 64):
                    lines.append(
                        f"ATOM  {serial:5d}  CA  ALA A{i:4d}    {i*1.5:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 50.00           C  "
                    )
                    serial += 1
                for j in range(1, 11):
                    lines.append(
                        f"ATOM  {serial:5d}  CA  ALA B{j:4d}    {j*1.5:8.3f}{10.0:8.3f}{z_shift:8.3f}  1.00 50.00           C  "
                    )
                    serial += 1
                lines.append("END")
                return "\n".join(lines) + "\n"

            for did, z_shift in (("d_clash", 0.0), ("d_clean", 50.0), ("d_low_delta", 50.0)):
                d = o1_dir / did
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{did}_summary_confidences.json").write_text("{}", encoding="utf-8")
                (d / f"{did}_confidences.json").write_text("{}", encoding="utf-8")
                # Name *_model.cif so resolve_af3_run_files finds it; content parsed via real biotite or mock
                (d / f"{did}_model.cif").write_text(_make_pdb_text(z_shift), encoding="utf-8")

            o1_tsv = root / "o1.tsv"
            o2_tsv = root / "o2.tsv"
            des_tsv = root / "designs.tsv"
            gb.write_tsv(
                des_tsv,
                [
                    {"design_id": "d_clash", "sequence": TEST_BINDER_SEQ, "target_glycoform": "A3G0F"},
                    {"design_id": "d_clean", "sequence": TEST_BINDER_SEQ, "target_glycoform": "A3G0F"},
                    {"design_id": "d_low_delta", "sequence": TEST_BINDER_SEQ, "target_glycoform": "A3G0F"},
                ],
            )
            gb.write_tsv(
                o1_tsv,
                [
                    {"design_id": "d_clash", "glyco_ipTM": "0.7800"},
                    {"design_id": "d_clean", "glyco_ipTM": "0.6500"},
                    {"design_id": "d_low_delta", "glyco_ipTM": "0.5000"},
                ],
            )
            gb.write_tsv(
                o2_tsv,
                [
                    {"design_id": "d_clash", "bare_ipTM": "0.2000"},
                    {"design_id": "d_clean", "bare_ipTM": "0.2500"},
                    {"design_id": "d_low_delta", "bare_ipTM": "0.4500"},
                ],
            )

            # Build a fake n624_v2 module whose eval_intact_clashes inspects binder Z coordinate
            mock_v2 = types.ModuleType("n624_v2")
            mock_v2.load_intact_refs = lambda: {"af3_full": "r1", "af3_ctld": "r2", "boltz_ctld": "r3", "af3_s4s5": "r4"}

            def _fake_eval(t_ca, b_hv, b_ca, refs):
                z_mean = sum(float(c[2]) for c in b_ca) / len(b_ca)
                if z_mean < 25.0:
                    return {
                        "af3_full_hv25": 18, "af3_full_ca38": 2,
                        "af3_ctld_hv25": 12, "af3_ctld_ca38": 1,
                        "boltz_ctld_hv25": 0, "boltz_ctld_ca38": 0,
                        "af3_s4s5_hv25": 0, "af3_s4s5_ca38": 0,
                    }
                return {
                    "af3_full_hv25": 0, "af3_full_ca38": 0,
                    "af3_ctld_hv25": 0, "af3_ctld_ca38": 0,
                    "boltz_ctld_hv25": 0, "boltz_ctld_ca38": 0,
                    "af3_s4s5_hv25": 0, "af3_s4s5_ca38": 0,
                }

            mock_v2.eval_intact_clashes = _fake_eval

            # Minimal structure array stub so test passes identically with or without biotite
            class _FakeArr:
                def __init__(self, rows):
                    self._rows = rows
                    self.element = _Col([r[0] for r in rows])
                    self.chain_id = _Col([r[1] for r in rows])
                    self.atom_name = _Col([r[2] for r in rows])
                    self.coord = [r[3] for r in rows]

                def __getitem__(self, mask):
                    return _FakeArr([r for r, m in zip(self._rows, mask) if m])

            class _Col(list):
                def __eq__(self, other):
                    return _Mask([x == other for x in self])

                def __ne__(self, other):
                    return _Mask([x != other for x in self])

            class _Mask(list):
                def __and__(self, other):
                    return _Mask([a and b for a, b in zip(self, other)])

            def _fake_load(p):
                rows = []
                for ln in pathlib.Path(p).read_text(encoding="utf-8").splitlines():
                    if ln.startswith("ATOM"):
                        ch = ln[21]
                        an = ln[12:16].strip()
                        el = ln[76:78].strip() or "C"
                        coord = (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
                        rows.append((el, ch, an, coord))
                return _FakeArr(rows)

            out_no_clash = root / "funnel_no_clash.tsv"
            out_with_clash = root / "funnel_with_clash.tsv"
            out_all_clash = root / "funnel_all_clash.tsv"

            with mock.patch.dict(sys.modules, {"n624_v2": mock_v2}), mock.patch.object(gp, "load_structure_any", side_effect=_fake_load):
                # 1) Without --require-intact-clash-ok: both d_clash and d_clean pass (d_low_delta dropped)
                rc1 = mc2.main([
                    "mc2_select_funnel", "--o1-tsv", str(o1_tsv), "--o2-tsv", str(o2_tsv),
                    "--designs-tsv", str(des_tsv), "--o1-dir", str(o1_dir),
                    "--delta-min", "0.15", "--top-k", "8", "--out-tsv", str(out_no_clash),
                ])
                self.assertEqual(rc1, 0)
                r_no = gb.read_tsv(out_no_clash)
                self.assertEqual([r["design_id"] for r in r_no], ["d_clash", "d_clean"])

                # 2) With --require-intact-clash-ok: d_clash is rejected, only d_clean passes
                rc2 = mc2.main([
                    "mc2_select_funnel", "--o1-tsv", str(o1_tsv), "--o2-tsv", str(o2_tsv),
                    "--designs-tsv", str(des_tsv), "--o1-dir", str(o1_dir),
                    "--delta-min", "0.15", "--top-k", "8", "--require-intact-clash-ok", "--out-tsv", str(out_with_clash),
                ])
                self.assertEqual(rc2, 0)
                r_yes = gb.read_tsv(out_with_clash)
                self.assertEqual([r["design_id"] for r in r_yes], ["d_clean"])
                self.assertEqual(int(r_yes[0]["intact_clash_ok"]), 1)
                self.assertEqual(int(r_yes[0]["intact_max_hv25"]), 0)
                self.assertEqual(int(r_yes[0]["intact_max_ca38"]), 0)

                # 3) All-clashing edge case writes header-only 0-row TSV cleanly
                o1_only_clash = root / "o1_clash.tsv"
                gb.write_tsv(o1_only_clash, [{"design_id": "d_clash", "glyco_ipTM": "0.7800"}])
                rc3 = mc2.main([
                    "mc2_select_funnel", "--o1-tsv", str(o1_only_clash), "--o2-tsv", str(o2_tsv),
                    "--designs-tsv", str(des_tsv), "--o1-dir", str(o1_dir),
                    "--delta-min", "0.15", "--top-k", "8", "--require-intact-clash-ok", "--out-tsv", str(out_all_clash),
                ])
                self.assertEqual(rc3, 0)
                self.assertEqual(gb.read_tsv(out_all_clash), [])
                self.assertIn("intact_clash_ok", out_all_clash.read_text(encoding="utf-8").splitlines()[0])

    def test_track2b_rescue_soft_boltz_min_c45_sequon_rescue_and_beam_dedup(self) -> None:
        """Verify soft-Boltz pre-polish clash, --min-glycan-c45, N:-2.5 sequon-rescue fallback, and beam rep dedup."""
        import types
        from unittest import mock

        # 1. Unique-seed beam dedup: collapses twin _rep<k>_bsc* CIFs to lowest CTLD / highest glycan per rep
        fake_cifs = [
            pathlib.Path("/d/arm2_a3g0f_rep0_bsc1_0_generated.cif"),
            pathlib.Path("/d/arm2_a3g0f_rep0_bsc1_1_generated.cif"),
            pathlib.Path("/d/arm2_a3g0f_rep1_bsc1_2_generated.cif"),
            pathlib.Path("/d/arm2_a3g0f_rep1_bsc1_3_generated.cif"),
            pathlib.Path("/d/arm2_a3g0f_rep2_bsc1_0_generated.cif"),
        ]
        scores = {
            fake_cifs[0]: (10, -200),
            fake_cifs[1]: (0, -150),   # wins rep0 (lower CTLD)
            fake_cifs[2]: (0, -120),
            fake_cifs[3]: (0, -190),   # wins rep1 (tied CTLD=0, higher glycan)
            fake_cifs[4]: (0, -100),
        }
        picked = mc2.dedup_rfd4_beam_cifs_by_rep(fake_cifs, quota=2, score_fn=lambda p: scores[p])
        self.assertEqual(picked, [fake_cifs[1], fake_cifs[3]])

        # 2. Sequon-rescue fallback triggers N:-2.5 in *_resc ONLY when Pass-1 yields < 2 valid seqs
        seq_bad_sequon = "NAT" + TEST_BINDER_SEQ[3:]
        seq_good_1 = TEST_BINDER_SEQ
        seq_good_2 = "E" + TEST_BINDER_SEQ[1:]
        calls: list[tuple[str, str]] = []

        def _fake_mpnn(pdb_p, red, out_d, **kw):
            calls.append((pathlib.Path(out_d).name, kw.get("bias_aa", "")))
            if "N:-2.5" in kw.get("bias_aa", ""):
                return [(0.9, seq_good_2, None)]
            return [(0.95, seq_bad_sequon, None), (0.85, seq_good_1, None)]

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            with mock.patch.object(mc2, "_run_mpnn_batch", side_effect=_fake_mpnn):
                res = mc2._run_mpnn_with_sequon_rescue(
                    root / "bb01.pdb", list(range(1, len(TEST_BINDER_SEQ) + 1)), root / "mpnn" / "bb01",
                    bnd_len=len(TEST_BINDER_SEQ), seen=set(), target_n=2,
                    model_type="ligand_mpnn", checkpoint=mc2.LIG_MPNN_WT, n_samples=32,
                )
            self.assertEqual(len(res), 2)
            self.assertEqual([x[3] for x in res], ["standard", "fallback_n_bias"])
            self.assertEqual(calls, [("bb01", "C:-100,P:-100,A:-1.0"), ("bb01_resc", "C:-100,P:-100,A:-1.0,N:-2.5")])

            # 3. Soft-Boltz clash flag + --min-glycan-c45 guard
            o1_dir = root / "o1"
            for did in ("d_boltz1", "d_boltz1_noc45", "d_ca_clash"):
                d = o1_dir / did
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{did}_summary_confidences.json").write_text("{}", encoding="utf-8")
                (d / f"{did}_confidences.json").write_text("{}", encoding="utf-8")
                (d / f"{did}_model.cif").write_text(did, encoding="utf-8")

            o1_tsv = root / "o1.tsv"
            o2_tsv = root / "o2.tsv"
            des_tsv = root / "des.tsv"
            gb.write_tsv(des_tsv, [{"design_id": x, "sequence": TEST_BINDER_SEQ} for x in ("d_boltz1", "d_boltz1_noc45", "d_ca_clash")])
            gb.write_tsv(
                o1_tsv,
                [
                    {"design_id": "d_boltz1", "glyco_ipTM": "0.4000", "glycan_contacts_45": "12"},
                    {"design_id": "d_boltz1_noc45", "glyco_ipTM": "0.5000", "glycan_contacts_45": "0"},
                    {"design_id": "d_ca_clash", "glyco_ipTM": "0.6000", "glycan_contacts_45": "20"},
                ],
            )
            gb.write_tsv(o2_tsv, [{"design_id": x, "bare_ipTM": "0.2000"} for x in ("d_boltz1", "d_boltz1_noc45", "d_ca_clash")])

            mock_v2 = types.ModuleType("n624_v2")
            mock_v2.load_intact_refs = lambda: {"af3_full": 1, "af3_ctld": 1, "boltz_ctld": 1, "af3_s4s5": 1}

            def _fake_eval(t_ca, b_hv, b_ca, refs):
                tag = b_ca[0]
                if tag == "d_ca_clash":
                    return {"af3_full_hv25": 0, "af3_full_ca38": 0, "af3_ctld_hv25": 0, "af3_ctld_ca38": 0,
                            "af3_s4s5_hv25": 0, "af3_s4s5_ca38": 0, "boltz_ctld_hv25": 1, "boltz_ctld_ca38": 1}
                return {"af3_full_hv25": 0, "af3_full_ca38": 0, "af3_ctld_hv25": 0, "af3_ctld_ca38": 0,
                        "af3_s4s5_hv25": 0, "af3_s4s5_ca38": 0, "boltz_ctld_hv25": 1, "boltz_ctld_ca38": 0}

            mock_v2.eval_intact_clashes = _fake_eval

            class _Col(list):
                def __eq__(self, o): return _Mask([x == o for x in self])
                def __ne__(self, o): return _Mask([x != o for x in self])

            class _Mask(list):
                def __and__(self, o): return _Mask([a and b for a, b in zip(self, o)])

            class _Arr:
                def __init__(self, rows):
                    self._rows = rows
                    self.element = _Col([r[0] for r in rows])
                    self.chain_id = _Col([r[1] for r in rows])
                    self.atom_name = _Col([r[2] for r in rows])
                    self.coord = [r[3] for r in rows]

                def __getitem__(self, m): return _Arr([r for r, ok in zip(self._rows, m) if ok])

            def _fake_load(p):
                tag = pathlib.Path(p).read_text(encoding="utf-8").strip()
                rows = [("C", "A", "CA", (0.0, 0.0, 0.0)) for _ in range(63)] + [("C", "B", "CA", tag) for _ in range(5)]
                return _Arr(rows)

            out_strict = root / "f_strict.tsv"
            out_soft = root / "f_soft.tsv"
            with mock.patch.dict(sys.modules, {"n624_v2": mock_v2}), mock.patch.object(gp, "load_structure_any", side_effect=_fake_load):
                # Default (max_boltz_hv25=0) rejects boltz_hv25=1
                mc2.main([
                    "mc2_select_funnel", "--o1-tsv", str(o1_tsv), "--o2-tsv", str(o2_tsv),
                    "--designs-tsv", str(des_tsv), "--o1-dir", str(o1_dir),
                    "--delta-min", "0.12", "--min-glycan-c45", "4", "--require-intact-clash-ok", "--out-tsv", str(out_strict),
                ])
                self.assertEqual(gb.read_tsv(out_strict), [])

                # Soft Boltz (max_boltz_hv25=5) + min-glycan-c45=4 passes ONLY d_boltz1 (rejects noc45 & ca38=1)
                mc2.main([
                    "mc2_select_funnel", "--o1-tsv", str(o1_tsv), "--o2-tsv", str(o2_tsv),
                    "--designs-tsv", str(des_tsv), "--o1-dir", str(o1_dir),
                    "--delta-min", "0.12", "--min-glycan-c45", "4", "--require-intact-clash-ok",
                    "--max-af3-hv25", "2", "--max-boltz-hv25", "5", "--out-tsv", str(out_soft),
                ])
                rows_soft = gb.read_tsv(out_soft)
                self.assertEqual([r["design_id"] for r in rows_soft], ["d_boltz1"])
                self.assertEqual(int(rows_soft[0]["intact_boltz_hv25"]), 1)
                self.assertEqual(int(rows_soft[0]["intact_max_ca38"]), 0)


if __name__ == "__main__":
    unittest.main()
