"""Unit tests for scripts/design/n624_histag_af3.py (compatible with both unittest and pytest)."""
from __future__ import annotations

import csv
import importlib.util
import pathlib
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
MOD_PATH = REPO_ROOT / "scripts" / "design" / "n624_histag_af3.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("n624_histag_af3", MOD_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["n624_histag_af3"] = mod
    spec.loader.exec_module(mod)
    return mod


ht = _load_module()


class TestN624HisTagAF3(unittest.TestCase):
    """Test Platinum construct rules, sequence safety, BB01-A arm2 pairing, and composite winner ranking."""

    def test_m1_ncap_preservation_and_no_double_met(self) -> None:
        """Stage-1 GGGSGGGS+HHHHHH standard: non-M gets M on C_his; M1-starting keeps M1 on N_his, no MM on C_his."""
        s_non_m = "SILEELKEAA"
        sp1 = ht.build_primary_construct_specs(s_non_m)
        self.assertEqual(sp1["N_his"], ("MHHHHHHGGGSGGGSSILEELKEAA", 15, 25))
        self.assertEqual(sp1["C_his"], ("MSILEELKEAAGGGSGGGSHHHHHH", 1, 11))

        s_with_m = "MELTEEQKEF"
        sp2 = ht.build_primary_construct_specs(s_with_m)
        # Platinum Rule 1: M1 preserved inside core [15:25] on N_his; never MM on C_his [0:10]
        self.assertEqual(sp2["N_his"], ("MHHHHHHGGGSGGGSMELTEEQKEF", 15, 25))
        self.assertEqual(sp2["N_his"][0][15:25], s_with_m)
        self.assertEqual(sp2["C_his"], ("MELTEEQKEFGGGSGGGSHHHHHH", 0, 10))
        self.assertFalse(sp2["C_his"][0].startswith("MM"))

    def test_bidirectional_rescue_slices(self) -> None:
        """Stage-2 rescue tests both minimal short GS and extended (GGGGS)3 with exact core slices."""
        s = "MELTEEQK"
        sp_short = ht.build_construct_specs_by_mode(s, linker_mode="short_gs")
        self.assertEqual(sp_short["N_short_gs"], ("MGSHHHHHHGSMELTEEQK", 11, 19))
        self.assertEqual(sp_short["C_short_gs"], ("MELTEEQKGSHHHHHH", 0, 8))

        sp_long = ht.build_construct_specs_by_mode(s, linker_mode="extended_ggggs3")
        self.assertEqual(sp_long["N_ggggs3"], ("MHHHHHHGGGGSGGGGSGGGGSMELTEEQK", 22, 30))
        self.assertEqual(sp_long["C_ggggs3"], ("MELTEEQKGGGGSGGGGSGGGGSHHHHHH", 0, 8))

    def test_sequence_validator_catches_cys_pro_and_junction_sequon(self) -> None:
        """Validator catches Cys, MPNN Pro, and C-junction N-G-S sequons while honoring RFD4 core Pro/sequon."""
        clean = "SILEELKEAA"
        self.assertEqual(ht.validate_tagged_sequence(clean, "MGSHHHHHHGS" + clean, 11, 21), [])
        self.assertIn("has_Cys", ht.validate_tagged_sequence(clean, "MGSHHHHHHGSCILEELKEAA", 11, 21))
        self.assertIn("core_has_Pro", ht.validate_tagged_sequence("SILEPLKEAA", "MGSHHHHHHGSSILEPLKEAA", 11, 21))

        # Binder ending in Asn + GSHHHHHH creates a junction N-G-S sequon -> must be flagged!
        ends_in_n = "SILEELKEAN"
        self.assertIn(
            "new_sequon",
            ht.validate_tagged_sequence(ends_in_n, "M" + ends_in_n + "GSHHHHHH", 1, 11),
        )

        # RFD4-25A has native Pro and native N-E-T sequon in core -> must pass unmodified, fail if tag has Pro
        rfd4_core = "SVLPKLKENETAA"
        self.assertEqual(
            ht.validate_tagged_sequence(rfd4_core, "MGSHHHHHHGS" + rfd4_core, 11, 24, is_rfd4=True),
            [],
        )
        self.assertIn(
            "tag_has_Pro",
            ht.validate_tagged_sequence(rfd4_core, "MGPHHHHHHGS" + rfd4_core, 11, 24, is_rfd4=True),
        )

    def test_all_16_b02_picks_pass_primary_construct_validation(self) -> None:
        """All 16 active N624-B02 picks produce 0-violation N_his and C_his constructs (BB24-B dropped)."""
        keep_path = REPO_ROOT / "results" / "N624_big" / "picks" / "handover_keep_N624-B02.txt"
        picks_path = REPO_ROOT / "results" / "N624_big" / "picks" / "picks.tsv"
        keep = [
            ln.strip()
            for ln in keep_path.read_text().splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        picks = {
            r["name"]: r
            for r in csv.DictReader(picks_path.read_text().splitlines(), delimiter="\t")
        }
        self.assertEqual(len(keep), 16)
        self.assertNotIn("BB24-B", keep)
        for nm in keep:
            seq = picks[nm]["sequence"]
            is_rfd4 = nm.startswith("RFD4-")
            for label, (t_seq, c0, c1) in ht.build_primary_construct_specs(seq).items():
                viol = ht.validate_tagged_sequence(seq, t_seq, c0, c1, is_rfd4=is_rfd4)
                self.assertEqual(viol, [], f"{nm} {label} unexpected violation: {viol}")

    def test_bb01a_paired_arm2_rule_and_tag_stealing_guard(self) -> None:
        """Platinum Rule 2: BB01-A passes arm2 at c45>=1 & bur>=0.35; others require >=2 & >=0.75; tag_nc45>0 fails."""
        self.assertEqual(ht.evaluate_arm2_gate("BB01-A", 1, 0, 0.39), 1)
        self.assertEqual(ht.evaluate_arm2_gate("BB25-A", 1, 0, 0.39), 0)
        self.assertEqual(ht.evaluate_arm2_gate("BB25-A", 2, 0, 0.80), 1)
        # Tag stealing N624 contact must always fail
        self.assertEqual(ht.evaluate_arm2_gate("BB25-A", 4, 1, 0.95), 0)

    def test_composite_score_and_winner_selection(self) -> None:
        """Platinum Rule 3 composite formula ranks superior clearance/retention higher."""
        sc_n = ht.compute_composite_score(
            arm2_bur_tag=0.98,
            arm2_bur_untag=0.95,
            s4_ipsae_tag=0.66,
            s4_ipsae_untag=0.64,
            core_ca_rmsd=0.80,
            tag_min_dist_intact_a=14.0,
        )
        sc_c = ht.compute_composite_score(
            arm2_bur_tag=0.90,
            arm2_bur_untag=0.95,
            s4_ipsae_tag=0.58,
            s4_ipsae_untag=0.64,
            core_ca_rmsd=1.40,
            tag_min_dist_intact_a=12.0,
        )
        self.assertGreater(sc_n, sc_c)
        win = ht.choose_winning_construct([
            {"construct_id": "c", "term_type": "C-term", "construct_pass": 1, "composite_score": sc_c},
            {"construct_id": "n", "term_type": "N-term", "construct_pass": 1, "composite_score": sc_n},
        ])
        self.assertEqual(win["construct_id"], "n")

    def test_stage6_pymol_tag_resi_and_interface_shifting(self) -> None:
        """Stage-6 helpers compute exact 1-based tag ranges, shifted interface positions, and PDB renumbering."""
        # N_his on 60-aa M1-starting BB26-A: MHHHHHHGGGSGGGS (1..15) + core (16..75)
        self.assertEqual(ht.pymol_tag_resi_range(15, 75, 75), "1-15")
        self.assertEqual(ht.shift_interface_positions("15 16 18", 15), "30 31 33")

        # C_his on 84-aa non-M BB24-A: M (1) + core (2..85) + GGGSGGGSHHHHHH (86..99)
        self.assertEqual(ht.pymol_tag_resi_range(1, 85, 99), "1+86-99")
        self.assertEqual(ht.shift_interface_positions("16 18 20", 1), "17 19 21")

        # C_his on 73-aa M1-starting BB28-A: core (1..73) + GGGSGGGSHHHHHH (74..87)
        self.assertEqual(ht.pymol_tag_resi_range(0, 73, 87), "74-87")
        self.assertEqual(ht.shift_interface_positions("16 17 19", 0), "16 17 19")

        # Synthetic 63-aa Sushi4 (with ASN at offset 50 = UniProt 624) + 3-aa tagged binder chain B
        s4_resnames = ["ALA"] * 50 + ["ASN"] + ["ALA"] * 12
        pdb_in = []
        for idx, rn in enumerate(s4_resnames, 1):
            pdb_in.append(f"ATOM  {idx:5d}  CA  {rn} A{idx:4d}       0.000   0.000   0.000  1.00  0.00           C")
        for idx, rn in enumerate(["MET", "GLY", "SER"], 101):
            pdb_in.append(f"ATOM  {idx:5d}  CA  {rn} B{idx:4d}       1.000   1.000   1.000  1.00  0.00           C")
        norm = ht.normalize_winner_complex_pdb_lines(pdb_in, expected_b_seq="MGS", target_lo=574)
        self.assertEqual(norm[-1], "END")
        b_lines = [ln for ln in norm if ln.startswith("ATOM") and ln[21] == "B"]
        self.assertEqual([int(ln[22:26]) for ln in b_lines], [1, 2, 3])
        a_624 = [ln for ln in norm if ln.startswith("ATOM") and ln[21] == "A" and int(ln[22:26]) == 624]
        self.assertEqual(len(a_624), 1)
        self.assertEqual(a_624[0][17:20], "ASN")

    def test_hydrophilic_helix_9_construct_matrix_and_bb24b_nterm_guard(self) -> None:
        """Platinum Stage-5 matrix: BB01-A direct C-term + N-term (native K1-S2), BB24-B C-term GS hinge only."""
        bb01_core = "KSKAREIAKEIFEANSLSNLDKAVEELVKIIEKNKLDFLSLVQRKGNDTTLAEKLKEKKSDVKIEIIEHDDKDNSNREELIKKIEEELLKH"
        bb24_core = "SVKEEIEKLAKKYNLNVIVERLSENKFKVYLSSNEGESKEEFLERVEKFKKELEKKGFKILSEEFTQSEKHKDKYTVTLTLEKL"
        self.assertEqual(len(bb01_core), 91)
        self.assertEqual(len(bb24_core), 84)

        # Exact 3 blueprints (NO N-term on BB24-B) x 3 helix designs = 9 constructs
        self.assertEqual(len(ht.HYDROPHILIC_HELIX_BLUEPRINTS), 3)
        self.assertNotIn(("BB24-B", "N-term"), [(bp[0], bp[1]) for bp in ht.HYDROPHILIC_HELIX_BLUEPRINTS])
        with self.assertRaises(ValueError):
            ht.build_hydrophilic_helix_construct("BB24-B", bb24_core, "N-term", "EEEKKKKE")

        # 1. BB01-A C-term: direct fusion (NO Gly hinge): M<core91>-<helix>-GSHHHHHH
        c_bb01 = ht.build_hydrophilic_helix_construct("BB01-A", bb01_core, "C-term", ht.SAH_CONTROL_SEQ)
        self.assertEqual(c_bb01["hinge_seq"], "")
        self.assertEqual(c_bb01["tagged_sequence"], f"M{bb01_core}{ht.SAH_CONTROL_SEQ}GSHHHHHH")
        self.assertEqual((c_bb01["core_start_0"], c_bb01["core_end_0"]), (1, 92))
        self.assertEqual((c_bb01["helix_start_0"], c_bb01["helix_end_0"]), (92, 104))

        # 2. BB01-A N-term: native K1-S2 hinge: MHHHHHHGS-<helix>-<core91>
        n_bb01 = ht.build_hydrophilic_helix_construct("BB01-A", bb01_core, "N-term", "EEKKEKQE")
        self.assertEqual(n_bb01["hinge_seq"], "")
        self.assertEqual(n_bb01["tagged_sequence"], f"MHHHHHHGSEEKKEKQE{bb01_core}")
        self.assertEqual((n_bb01["helix_start_0"], n_bb01["helix_end_0"]), (9, 17))
        self.assertEqual((n_bb01["core_start_0"], n_bb01["core_end_0"]), (17, 108))

        # 3. BB24-B C-term ONLY: 2-aa GS hinge + helix: M<core84>-GS-<helix>-GSHHHHHH
        c_bb24 = ht.build_hydrophilic_helix_construct("BB24-B", bb24_core, "C-term", ht.SAH_CONTROL_SEQ)
        self.assertEqual(c_bb24["hinge_seq"], "GS")
        self.assertEqual(c_bb24["tagged_sequence"], f"M{bb24_core}GS{ht.SAH_CONTROL_SEQ}GSHHHHHH")
        self.assertEqual((c_bb24["core_start_0"], c_bb24["core_end_0"]), (1, 85))
        self.assertEqual((c_bb24["helix_start_0"], c_bb24["helix_end_0"]), (87, 99))

    def test_hydrophilic_stub_filters(self) -> None:
        """Hard stub filters enforce 0 CPVILMFWY, Ala<=15%, charge in [-1,+1], >=2 salt bridges, 0 new sequon."""
        parent = "KSKAREIAKEIFEANSLSNLDKAVEELVKIIEKNKLDFLSLVQRKGNDTTLAEKLKEKKSDVKIEIIEHDDKDNSNREELIKKIEEELLKH"

        # Passing 8-aa stub: 0 hydrophobic/C/P, 12.5% Ala (1/8), charge 0 (2E, 2K), >=2 i,i+3/4 salt bridges
        good8 = "EEQKKAEK"  # E0-K3(d3), E0-K4(d4), E1-K4(d3), K3-E6(d3), K4-E6(d2), E6-K7; wait E1-K4 & E0-K3 & E0-K4 & K3-E6 = 4 pairs; 3E, 3K -> q=0; 1A/8 = 12.5%
        b_good = ht.build_hydrophilic_helix_construct("BB01-A", parent, "C-term", good8)
        f_good = ht.evaluate_hydrophilic_stub_filters(
            stub_seq=good8,
            parent_seq=parent,
            tagged_seq=str(b_good["tagged_sequence"]),
            core_start_0=int(b_good["core_start_0"]),
            core_end_0=int(b_good["core_end_0"]),
        )
        self.assertEqual(f_good["stub_pass"], 1, f"Unexpected failure: {f_good}")
        self.assertGreaterEqual(int(f_good["salt_bridge_pairs"]), 2)
        self.assertEqual(int(f_good["net_charge"]), 0)

        # Reject forbidden hydrophobic/C/P residues (CPVILMFWY)
        bad_hydro = "EEQKKLEK"  # has L
        b_h = ht.build_hydrophilic_helix_construct("BB01-A", parent, "C-term", bad_hydro)
        f_h = ht.evaluate_hydrophilic_stub_filters(
            stub_seq=bad_hydro, parent_seq=parent, tagged_seq=str(b_h["tagged_sequence"]),
            core_start_0=int(b_h["core_start_0"]), core_end_0=int(b_h["core_end_0"]),
        )
        self.assertEqual(f_h["stub_pass"], 0)
        self.assertEqual(f_h["has_forbidden_aa"], 1)

        # Reject Ala > 15% (2/8 = 25%)
        bad_ala = "EAQKKAER"
        b_a = ht.build_hydrophilic_helix_construct("BB01-A", parent, "C-term", bad_ala)
        f_a = ht.evaluate_hydrophilic_stub_filters(
            stub_seq=bad_ala, parent_seq=parent, tagged_seq=str(b_a["tagged_sequence"]),
            core_start_0=int(b_a["core_start_0"]), core_end_0=int(b_a["core_end_0"]),
        )
        self.assertEqual(f_a["stub_pass"], 0)

        # Reject net charge outside [-1, +1] (q = -3)
        bad_q = "EEEKEDEE"
        b_q = ht.build_hydrophilic_helix_construct("BB01-A", parent, "C-term", bad_q)
        f_q = ht.evaluate_hydrophilic_stub_filters(
            stub_seq=bad_q, parent_seq=parent, tagged_seq=str(b_q["tagged_sequence"]),
            core_start_0=int(b_q["core_start_0"]), core_end_0=int(b_q["core_end_0"]),
        )
        self.assertEqual(f_q["stub_pass"], 0)

        # Reject < 2 salt-bridge pairs
        bad_sb = "QQQEKQQQ"
        b_sb = ht.build_hydrophilic_helix_construct("BB01-A", parent, "C-term", bad_sb)
        f_sb = ht.evaluate_hydrophilic_stub_filters(
            stub_seq=bad_sb, parent_seq=parent, tagged_seq=str(b_sb["tagged_sequence"]),
            core_start_0=int(b_sb["core_start_0"]), core_end_0=int(b_sb["core_end_0"]),
        )
        self.assertEqual(f_sb["stub_pass"], 0)

        # Reject new junction N-X-S/T sequon (stub ending in N before GSHHHHHH -> N-G-S!)
        bad_seq = "EEQKKKEN"
        b_sq = ht.build_hydrophilic_helix_construct("BB01-A", parent, "C-term", bad_seq)
        f_sq = ht.evaluate_hydrophilic_stub_filters(
            stub_seq=bad_seq, parent_seq=parent, tagged_seq=str(b_sq["tagged_sequence"]),
            core_start_0=int(b_sq["core_start_0"]), core_end_0=int(b_sq["core_end_0"]),
        )
        self.assertEqual(f_sq["stub_pass"], 0)
        self.assertIn("new_sequon", f_sq["violations"])

    def test_hydrophilic_helix_strict_gates_and_ctld_guard(self) -> None:
        """Strict Stage-5 gates require core_nc45>=2, helix_pLDDT>=70, and CTLD==0 on BB01-A arm2."""
        base_kw = dict(
            pick_name="BB01-A",
            fold_proxies_ok=1,
            core_n_c45=3,
            tag_n_c45=0,
            n624_buried_frac=0.90,
            e_n624_10a=-4.2,
            intact_clash_ok=1,
            tag_intact_hv25=0,
            tag_intact_ca38=0,
            core_rmsd_to_untagged=1.5,
            s4_iptm=0.78,
            untagged_s4_iptm=0.84,
            core_mono_plddt=85.0,
            core_mono_rmsd=1.2,
            helix_plddt=78.0,
            arm2_core_n_c45=1,
            arm2_tag_n_c45=0,
            arm2_n624_buried=0.40,
            arm2_ctld_contacts=0,
        )
        self.assertEqual(ht.evaluate_hydrophilic_helix_gates(**base_kw)["construct_pass"], 1)
        # Failing helix_pLDDT < 70 fails
        self.assertEqual(ht.evaluate_hydrophilic_helix_gates(**{**base_kw, "helix_plddt": 69.5})["construct_pass"], 0)
        # Failing core_n_c45 < 2 fails
        self.assertEqual(ht.evaluate_hydrophilic_helix_gates(**{**base_kw, "core_n_c45": 1})["construct_pass"], 0)
        # Failing CTLD > 0 on BB01-A arm2 fails
        self.assertEqual(ht.evaluate_hydrophilic_helix_gates(**{**base_kw, "arm2_ctld_contacts": 1})["construct_pass"], 0)
        # BB24-B requires arm2_core_nc45>=2 & arm2_buried>=0.75
        self.assertEqual(ht.evaluate_hydrophilic_helix_gates(**{**base_kw, "pick_name": "BB24-B"})["construct_pass"], 0)
        self.assertEqual(
            ht.evaluate_hydrophilic_helix_gates(
                **{**base_kw, "pick_name": "BB24-B", "arm2_core_n_c45": 3, "arm2_n624_buried": 0.90}
            )["construct_pass"],
            1,
        )

    def test_mpnn_fasta_parser_and_arm2_ctld_parser(self) -> None:
        """MPNN FASTA parser ranks by overall_confidence descending and skips native record."""
        fa = (
            ">native, T=0.15\nACDE:BBBB\n"
            ">s1, id=1, overall_confidence=0.3100\nACDE:EEEE\n"
            ">s2, id=2, overall_confidence=0.4500\nACDE:KKKK\n"
        )
        parsed = ht.parse_mpnn_fasta_with_scores(fa)
        self.assertEqual(parsed, [(0.45, "KKKK"), (0.31, "EEEE")])
        self.assertEqual(ht.parse_arm2_ctld_contacts("Sushi4(CTLD=0,Neck=0,S4=22,Cf=0)"), 0)
        self.assertEqual(ht.parse_arm2_ctld_contacts("Sushi4(CTLD=3,Neck=0,S4=17,Cf=0)"), 3)

    def test_nerf_3d_helix_stub_builder_exact_dihedrals(self) -> None:
        """3D poly-Ala stub builder produces ideal (phi=-57, psi=-47, |omega|=180) on both C-term and N-term."""
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed locally")

        def _dihedral_deg(p0, p1, p2, p3) -> float:
            b0 = -1.0 * (p1 - p0)
            b1 = p2 - p1
            b2 = p3 - p2
            b1 = b1 / np.linalg.norm(b1)
            v = b0 - np.dot(b0, b1) * b1
            w = b2 - np.dot(b2, b1) * b1
            return float(np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))

        # Build a minimal synthetic Chain A (at z=+20) + 2-residue Chain B (at z=0)
        pdb_lines = [
            "ATOM      1  CA  ALA A   1       0.000   0.000  20.000  1.00 30.00           C",
            "ATOM      2  N   LYS B   1       0.000   0.000   0.000  1.00 30.00           N",
            "ATOM      3  CA  LYS B   1       1.458   0.000   0.000  1.00 30.00           C",
            "ATOM      4  C   LYS B   1       2.009   1.420   0.000  1.00 30.00           C",
            "ATOM      5  O   LYS B   1       1.251   2.390   0.000  1.00 30.00           O",
        ]
        for term, n_stub, hinge, exp_red in (
            ("C-term", 8, "", list(range(2, 10))),
            ("C-term", 8, "GS", list(range(4, 12))),
            ("N-term", 8, "", list(range(1, 9))),
        ):
            out_lines, red, _ = ht.append_ideal_helix_stub_pdb_lines(
                pdb_lines, term_type=term, n_stub=n_stub, hinge_seq=hinge
            )
            self.assertEqual(red, exp_red)
            bb: dict[int, dict[str, np.ndarray]] = {}
            for ln in out_lines:
                if ln.startswith("ATOM") and ln[21] == "B":
                    rn = int(ln[22:26])
                    an = ln[12:16].strip()
                    bb.setdefault(rn, {})[an] = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
            # Check interior stub residues have phi=-57, psi=-47, |omega|=180 within 0.5 deg
            for r in red[1:-1]:
                phi = _dihedral_deg(bb[r - 1]["C"], bb[r]["N"], bb[r]["CA"], bb[r]["C"])
                psi = _dihedral_deg(bb[r]["N"], bb[r]["CA"], bb[r]["C"], bb[r + 1]["N"])
                omg = abs(_dihedral_deg(bb[r - 1]["CA"], bb[r - 1]["C"], bb[r]["N"], bb[r]["CA"]))
                self.assertAlmostEqual(phi, -57.0, delta=0.5, msg=f"{term} r={r} phi={phi}")
                self.assertAlmostEqual(psi, -47.0, delta=0.5, msg=f"{term} r={r} psi={psi}")
                self.assertAlmostEqual(omg, 180.0, delta=0.5, msg=f"{term} r={r} omega={omg}")


if __name__ == "__main__":
    unittest.main()
