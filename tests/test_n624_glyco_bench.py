"""Unit tests for scripts/design/n624_glyco_bench.py (unittest & pytest compatible)."""
from __future__ import annotations

import importlib.util
import json
import math
import pathlib
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
MOD_PATH = REPO_ROOT / "scripts" / "design" / "n624_glyco_bench.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("n624_glyco_bench", MOD_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["n624_glyco_bench"] = mod
    spec.loader.exec_module(mod)
    return mod


gb = _load_module()

# Synthetic 63-aa Sushi4-like test sequence with 'N' at 1-based position 51 (624 - 573 = 51).
TEST_TARGET_SEQ = ("A" * 50) + "N" + ("G" * 12)
TEST_BINDER_SEQ = (
    "MKELKEQLEKIAKEANSLSNLDKAVEELVKIIEKNKLDFLSLVQRKGNDETLAEKLKEKKSDVKIEIIE"
)


def _chair_pyranose(
    origin: tuple[float, float, float],
    res_id: int,
    res_name: str,
    chain_id: str,
    *,
    flatten: bool = False,
    chair_1c4: bool = False,
) -> list[dict[str, object]]:
    """Build synthetic 6-atom Haworth-clockwise chair pyranose ring (4C1 or 1C4) + exocyclic acceptors.

    Ring atoms follow standard clockwise Haworth layout (O5=60deg, C1=0deg, C2=-60deg, C3=-120deg,
    C4=180deg, C5=120deg) so Cremer-Pople normal points along +z:
      - 4C1 (D-sugars, chair_1c4=False): even (O5, C2, C4) at +dz, odd (C1, C3, C5) at -dz -> theta ~ 0 deg.
      - 1C4 (L-Fuc,    chair_1c4=True):  even (O5, C2, C4) at -dz, odd (C1, C3, C5) at +dz -> theta ~ 180 deg.
    """
    ox, oy, oz = origin
    dz = 0.0 if flatten else (-0.25 if chair_1c4 else 0.25)
    order = [
        ("O5", "O", 60.0),
        ("C1", "C", 0.0),
        ("C2", "C", -60.0),
        ("C3", "C", -120.0),
        ("C4", "C", 180.0),
        ("C5", "C", 120.0),
    ]
    ring: list[tuple[str, str, tuple[float, float, float]]] = []
    for j, (aname, elem, ang) in enumerate(order):
        rad = math.radians(ang)
        z_off = dz if (j % 2 == 0) else -dz
        ring.append((aname, elem, (ox + 1.40 * math.cos(rad), oy + 1.40 * math.sin(rad), oz + z_off)))
    exo = [
        ("O2", "O", (ox + 1.40, oy - 2.30, oz + dz)),
        ("O3", "O", (ox - 1.40, oy - 2.30, oz - dz)),
        ("O4", "O", (ox - 2.82, oy + 0.00, oz + dz)),
        ("O6", "O", (ox - 1.40, oy + 2.30, oz - dz)),
    ]
    atoms = []
    for aname, elem, coord in ring + exo:
        atoms.append(
            {
                "chain_id": chain_id,
                "res_id": res_id,
                "res_name": res_name,
                "atom_name": aname,
                "element": elem,
                "coord": coord,
            }
        )
    return atoms


def _synthetic_a1g0f_complex(
    *,
    flatten_r1: bool = False,
    stretch_bond: bool = False,
    bad_angle: bool = False,
    invert_r1_anomer: bool = False,
    wrong_fuc_chair: bool = False,
):
    """Create a synthetic ASN + 7-sugar A1G0F complex with exact 4C1/1C4 puckers and signed beta/alpha anomers."""
    # R1 = beta-D-NAG (4C1): C1 is at (1.40, 0, -0.25). Equatorial beta-D ND2 lies along (+x, +z).
    r1_atoms = _chair_pyranose((0.0, 0.0, 0.0), 1, "NAG", "C", flatten=flatten_r1, chair_1c4=False)
    r1_map = {str(a["atom_name"]): a["coord"] for a in r1_atoms}
    r1_c1 = r1_map["C1"]  # type: ignore[assignment]

    bond_len = 2.30 if stretch_bond else 1.45
    if invert_r1_anomer:
        # Place ND2 axially DOWN (-z) -> inverted alpha-D-NAG!
        nd2 = (r1_c1[0], r1_c1[1], r1_c1[2] - bond_len)
        cg = (nd2[0] + 1.40 * math.cos(math.radians(65.0)), nd2[1] + 1.40 * math.sin(math.radians(65.0)), nd2[2])
    else:
        # Equatorial beta-D vector (+0.94, 0, +0.34) * bond_len
        ux, uy, uz = 0.940, 0.0, 0.341
        nd2 = (r1_c1[0] + ux * bond_len, r1_c1[1] + uy * bond_len, r1_c1[2] + uz * bond_len)
        if bad_angle:
            cg = (nd2[0] + ux * 1.40, nd2[1] + uy * 1.40, nd2[2] + uz * 1.40)
        else:
            # 115 deg angle CG-ND2-C1: rotate (-ux, 0, -uz) by 115 deg in x-y plane
            ang = math.radians(65.0)
            cg = (nd2[0] + 1.40 * math.cos(ang) * ux, nd2[1] + 1.40 * math.sin(ang), nd2[2] + 1.40 * math.cos(ang) * uz)

    atoms: list[dict[str, object]] = [
        {"chain_id": "A", "res_id": 51, "res_name": "ASN", "atom_name": "CG", "element": "C", "coord": cg},
        {"chain_id": "A", "res_id": 51, "res_name": "ASN", "atom_name": "ND2", "element": "N", "coord": nd2},
    ]
    atoms.extend(r1_atoms)

    def _place_sugar(
        chain_id: str,
        res_id: int,
        rname: str,
        parent_o: tuple[float, float, float],
        *,
        is_alpha_d: bool = False,
        is_fuc: bool = False,
    ):
        # Position child ring so (parent_o - C1) has length 1.43 A and the exact expected signed anomer!
        c1c4 = is_fuc and (not wrong_fuc_chair)
        dz = -0.25 if c1c4 else 0.25
        if is_fuc:
            # alpha-L-Fuc (1C4): parent_o is UP (+z) relative to C1 => C1 = parent_o - (0, 0, +1.43)
            c1_target = (parent_o[0], parent_o[1], parent_o[2] - 1.43)
        elif is_alpha_d:
            # alpha-D-Man (4C1): parent_o is DOWN (-z) relative to C1 => C1 = parent_o + (0, 0, +1.43)
            c1_target = (parent_o[0], parent_o[1], parent_o[2] + 1.43)
        else:
            # beta-D (NAG/BMA/GAL, 4C1): parent_o is equatorial (+x, +z) relative to C1
            c1_target = (parent_o[0] - 1.344, parent_o[1], parent_o[2] - 0.488)
        # In _chair_pyranose, C1 is at (ox + 1.40, oy, oz - dz)
        origin = (c1_target[0] - 1.40, c1_target[1], c1_target[2] + dz)
        s_atoms = _chair_pyranose(origin, res_id, rname, chain_id, flatten=False, chair_1c4=c1c4)
        by_name = {str(a["atom_name"]): a["coord"] for a in s_atoms}
        return s_atoms, by_name

    # Space out parent O acceptors cleanly so nearest-O lookup finds the exact glycosidic parent
    r2_atoms, r2_map = _place_sugar("D", 1, "NAG", r1_map["O4"])  # type: ignore[arg-type]
    rfuc_atoms, _ = _place_sugar("E", 1, "FUC", r1_map["O6"], is_fuc=True)  # type: ignore[arg-type]
    r3_atoms, r3_map = _place_sugar("F", 1, "BMA", r2_map["O4"])  # type: ignore[arg-type]
    r4_atoms, r4_map = _place_sugar("G", 1, "MAN", r3_map["O3"], is_alpha_d=True)  # type: ignore[arg-type]
    r5_atoms, _ = _place_sugar("H", 1, "MAN", r3_map["O6"], is_alpha_d=True)  # type: ignore[arg-type]
    r6_atoms, _ = _place_sugar("I", 1, "NAG", r4_map["O2"])  # type: ignore[arg-type]
    for grp in (r2_atoms, rfuc_atoms, r3_atoms, r4_atoms, r5_atoms, r6_atoms):
        atoms.extend(grp)
    return atoms


class TestN624GlycoBench(unittest.TestCase):
    """Comprehensive tests for Stage-2 glyco-epitope benchmark builders and scorers."""

    def test_glycoform_tree_counts_and_linkages(self) -> None:
        """Exact sugar counts: A1G0F=7, A3G0=8 (0 FUC), A3G0F=9, A4G2F=12 with valid parent links."""
        self.assertEqual(len(gb.GLYCOFORM_TREES["A1G0F"]), 7)
        self.assertEqual(len(gb.GLYCOFORM_TREES["A3G0"]), 8)
        self.assertEqual(len(gb.GLYCOFORM_TREES["A3G0F"]), 9)
        self.assertEqual(len(gb.GLYCOFORM_TREES["A4G2F"]), 12)
        self.assertTrue(all(n.ccd != "FUC" for n in gb.GLYCOFORM_TREES["A3G0"]))
        for gf, nodes in gb.GLYCOFORM_TREES.items():
            ids = {n.node_id for n in nodes}
            self.assertEqual(len(ids), len(nodes), gf)
            self.assertEqual(nodes[0].parent_id, "ASN")
            self.assertEqual(nodes[0].parent_atom, "ND2")
            for n in nodes[1:]:
                self.assertIn(n.parent_id, ids, f"{gf} missing parent {n.parent_id}")
                self.assertIn(n.ccd, gb.SUGAR_CCDS)

        # Verify A3G0 works natively across AF3, Boltz-2, and Chai-1 builders (8 sugars, 0 FUC, 8 bonds).
        af3_a3g0 = gb.build_af3_glyco_json("d_a3g0", TEST_TARGET_SEQ, 51, "A3G0", binder_seq=TEST_BINDER_SEQ)
        self.assertEqual(len([s for s in af3_a3g0["sequences"] if "ligand" in s]), 8)
        self.assertEqual(len(af3_a3g0["bondedAtomPairs"]), 8)
        self.assertNotIn("FUC", json.dumps(af3_a3g0))
        b2_a3g0 = gb.build_boltz2_glyco_yaml(TEST_TARGET_SEQ, 51, "A3G0", binder_seq=TEST_BINDER_SEQ, as_dict=True)
        self.assertEqual(len(b2_a3g0["constraints"]), 8)
        self.assertNotIn("FUC", gb.build_chai1_glyco_fasta(TEST_TARGET_SEQ, 51, "A3G0", TEST_BINDER_SEQ))

    def test_af3_json_builder_glycosylated_and_bare_negative(self) -> None:
        """AF3 JSON sets dialect='alphafold3', version=1, CCD ligands, bondedAtomPairs, and bare negative omits glycans."""
        msa_stub = {"sequences": [{"protein": {"unpairedMsa": f">t\n{TEST_TARGET_SEQ}\n", "pairedMsa": "", "templates": []}}]}
        j_a1 = gb.build_af3_glyco_json(
            "d1_a1g0f", TEST_TARGET_SEQ, 51, "A1G0F", binder_seq=TEST_BINDER_SEQ, target_msa_json=msa_stub, seed=7
        )
        self.assertEqual(j_a1["dialect"], "alphafold3")
        self.assertEqual(j_a1["version"], 1)
        self.assertEqual(j_a1["modelSeeds"], [7])
        seqs = j_a1["sequences"]
        self.assertEqual(seqs[0]["protein"]["id"], "A")
        self.assertEqual(seqs[1]["protein"]["id"], "B")
        self.assertEqual(seqs[1]["protein"]["unpairedMsa"], f">b\n{TEST_BINDER_SEQ}\n")
        ligands = [s["ligand"] for s in seqs if "ligand" in s]
        self.assertEqual(len(ligands), 7)
        self.assertEqual(ligands[0], {"id": "C", "ccdCodes": ["NAG"]})
        self.assertEqual(len(j_a1["bondedAtomPairs"]), 7)
        self.assertEqual(j_a1["bondedAtomPairs"][0], [["A", 51, "ND2"], ["C", 1, "C1"]])
        self.assertNotIn("smiles", json.dumps(j_a1).lower())

        # Bare negative (glycoform=None): ONLY chains A + B, no ligands, no bondedAtomPairs.
        j_bare = gb.build_af3_glyco_json("d1_bare", TEST_TARGET_SEQ, 51, None, binder_seq=TEST_BINDER_SEQ)
        self.assertEqual(len(j_bare["sequences"]), 2)
        self.assertNotIn("bondedAtomPairs", j_bare)

        # 994-aa -> 63-aa cached MSA auto-cropping (keeps insertions inside window, drops outside hits, clears templates).
        prefix = "M" * 548
        suffix = "V" * (994 - 548 - len(TEST_TARGET_SEQ))
        full_994 = prefix + TEST_TARGET_SEQ + suffix
        self.assertEqual(len(full_994), 994)
        hit_outside = ("K" * 548) + ("-" * len(TEST_TARGET_SEQ)) + ("L" * len(suffix))
        hit_inside = ("-" * 548) + "aa" + TEST_TARGET_SEQ[:10] + "bb" + ("-" * (len(TEST_TARGET_SEQ) - 10)) + ("-" * len(suffix))
        msa_994 = {
            "sequences": [
                {
                    "protein": {
                        "sequence": full_994,
                        "unpairedMsa": f">q\n{full_994}\n>outside\n{hit_outside}\n>inside\n{hit_inside}\n",
                        "pairedMsa": f">q\n{full_994}\n",
                        "templates": [{"mmcifPath": "dummy.cif"}],
                    }
                }
            ]
        }
        j_crop = gb.build_af3_glyco_json(
            "d1_crop", TEST_TARGET_SEQ, 51, "A1G0F", binder_seq=TEST_BINDER_SEQ, target_msa_json=msa_994
        )
        p_a = j_crop["sequences"][0]["protein"]
        self.assertEqual(p_a["templates"], [])
        self.assertIn(">q\n" + TEST_TARGET_SEQ, p_a["unpairedMsa"])
        self.assertNotIn(">outside", p_a["unpairedMsa"])
        self.assertIn(">inside", p_a["unpairedMsa"])
        self.assertIn("bb", p_a["unpairedMsa"])
        self.assertEqual(p_a["pairedMsa"], f">q\n{TEST_TARGET_SEQ}\n")

        # Mismatched target_seq must raise ValueError.
        with self.assertRaises(ValueError):
            gb.build_af3_glyco_json(
                "d1_bad", TEST_TARGET_SEQ, 51, "A1G0F", target_msa_json={"sequences": [{"protein": {"sequence": "K" * 100}}]}
            )

    def test_boltz2_boltzgen_and_chai1_builders(self) -> None:
        """Boltz-2 YAML (offline msa='empty'), BoltzGen 73-76 aa hard ban, and Chai-1 linkage notation."""
        b2_dict = gb.build_boltz2_glyco_yaml(TEST_TARGET_SEQ, 51, "A3G0F", binder_seq=TEST_BINDER_SEQ, as_dict=True)
        self.assertEqual(b2_dict["sequences"][0]["protein"]["msa"], "empty")
        self.assertEqual(b2_dict["sequences"][1]["protein"]["msa"], "empty")
        self.assertEqual(len(b2_dict["constraints"]), 9)
        self.assertEqual(b2_dict["constraints"][0]["bond"], {"atom1": ["A", 51, "ND2"], "atom2": ["C", 1, "C1"]})
        b2_yml = gb.build_boltz2_glyco_yaml(TEST_TARGET_SEQ, 51, "A1G0F", binder_seq=TEST_BINDER_SEQ)
        self.assertIn("ccd: NAG", b2_yml)
        self.assertIn("msa: empty", b2_yml)
        self.assertIn("constraints:", b2_yml)

        # BoltzGen 73-76 aa hard ban
        for bad_lo, bad_hi in ((70, 73), (73, 76), (76, 80), (60, 100)):
            with self.assertRaises(ValueError):
                gb.build_boltzgen_glyco_yaml(TEST_TARGET_SEQ, 51, "A1G0F", bad_lo, bad_hi, [51], None)

        bg_seq = gb.build_boltzgen_glyco_yaml(
            TEST_TARGET_SEQ, 51, "A1G0F", 60, 72, [49, 50, 51], [1, 2], as_dict=True
        )
        self.assertEqual(bg_seq["entities"][0]["protein"]["sequence"], "60..72")
        self.assertEqual(len(bg_seq["leaving_atoms"]), 7)
        self.assertEqual(bg_seq["leaving_atoms"][0], {"atom": ["C", 1, "O1"]})

        bg_cif = gb.build_boltzgen_glyco_yaml(
            "target_A1G0F.cif", 51, "A1G0F", 78, 95, [49, 50, 51], [1, 2], as_dict=True
        )
        self.assertIn("file", bg_cif["entities"][1])
        fblk = bg_cif["entities"][1]["file"]
        self.assertEqual(fblk["path"], "target_A1G0F.cif")
        inc_ids = [x["chain"]["id"] for x in fblk["include"]]
        # Must include Chain A + all 7 A1G0F sugar chains (C..I)
        self.assertEqual(inc_ids, ["A", "C", "D", "E", "F", "G", "H", "I"])
        # Stem sugars marked binding='all'; ZERO not_binding on any ligand chain!
        bt_by_ch = {x["chain"]["id"]: x["chain"] for x in fblk["binding_types"]}
        self.assertIn("not_binding", bt_by_ch["A"])
        for stem_ch in ("C", "D", "E", "F"):
            self.assertEqual(bt_by_ch[stem_ch].get("binding"), "all")
            self.assertNotIn("not_binding", bt_by_ch[stem_ch])
        for outer_ch in ("G", "H", "I"):
            self.assertNotIn(outer_ch, bt_by_ch)

        # Boltz-2 pair_chains_iptm parser ignores inflated global covalent iptm
        b2_mock = {
            "iptm": 0.92,
            "complex_plddt": 0.85,
            "pair_chains_iptm": {
                "0": {"0": 0.90, "1": 0.48, "2": 0.95},
                "1": {"0": 0.52, "1": 0.88, "2": 0.71},
                "2": {"0": 0.95, "1": 0.69, "2": 0.99},
            },
        }
        p_b2 = gb.parse_boltz2_confidence(b2_mock, bare=False)
        self.assertAlmostEqual(p_b2["boltz2_vs_target_iptm"], 0.50)
        self.assertAlmostEqual(p_b2["boltz2_vs_glycan_iptm"], 0.70)
        self.assertAlmostEqual(p_b2["boltz2_binder_iptm"], 0.70)
        p_b2_bare = gb.parse_boltz2_confidence(b2_mock, bare=True)
        self.assertAlmostEqual(p_b2_bare["boltz2_binder_iptm"], 0.50)

        # Chai-1 scores parser
        c1_mock = {
            "iptm": 0.90,
            "ptm": 0.82,
            "per_chain_pair_iptm": [[[0.9, 0.40, 0.95], [0.44, 0.88, 0.68], [0.95, 0.66, 0.99]]],
        }
        p_c1 = gb.parse_chai1_scores(c1_mock, bare=False)
        self.assertAlmostEqual(p_c1["chai1_vs_target_iptm"], 0.42)
        self.assertAlmostEqual(p_c1["chai1_vs_glycan_iptm"], 0.67)
        self.assertAlmostEqual(p_c1["chai1_binder_iptm"], 0.67)

        # Un-inverted ReGlyco rule: off-site decoy (c45=0, frac17=0) FAILS; on-site stem binder passes!
        self.assertEqual(gb.evaluate_reglyco_glycan_binder(0.00, 0), 0)
        self.assertEqual(gb.evaluate_reglyco_glycan_binder(0.25, 10), 1)
        self.assertEqual(gb.evaluate_reglyco_glycan_binder(0.35, 12), 0)

        chai = gb.build_chai1_glyco_fasta(TEST_TARGET_SEQ, 51, "A1G0F", TEST_BINDER_SEQ)
        self.assertIn(">protein|name=target", chai)
        self.assertIn(">protein|name=binder", chai)
        self.assertIn(">glycan|name=N51_A1G0F", chai)
        self.assertIn("NAG(6-1 FUC)(4-1 NAG(4-1 BMA(3-1 MAN(2-1 NAG))(6-1 MAN)))", chai)
        restraints = gb.build_chai1_covalent_restraints(51, glycan_chain="C")
        self.assertIn("A,N51@ND2,C,@C1,covalent,1.0,0.0,0.0,protein-glycan,bond1", restraints)

    def test_sequence_hygiene_and_ubiquitin_guard(self) -> None:
        """Sequence validator blocks Cys, HydroPatch>5 (default; configurable), |net_charge|>8, Pro/sequon/Ala, and Ubiquitin mimics."""
        clean = gb.validate_glyco_binder_seq(TEST_BINDER_SEQ, "ligandmpnn")
        self.assertTrue(clean["seq_ok"])
        self.assertEqual(clean["cys_cnt"], 0)
        self.assertLessEqual(clean["max_hydropatch"], 5)
        self.assertLessEqual(abs(clean["net_charge"]), 8)
        self.assertLess(clean["ubiquitin_seq_id"], 0.70)

        # Beta-strand core (VVL, run=3) passes default limit=5, while 6-aa insoluble patch (LLLLLL) fails
        v_beta = gb.validate_glyco_binder_seq("VVLE" + TEST_BINDER_SEQ[4:], "ligandmpnn")
        self.assertTrue(v_beta["seq_ok"], v_beta)
        self.assertEqual(v_beta["max_hydropatch"], 3)

        v_hp6 = gb.validate_glyco_binder_seq("LLLLLL" + TEST_BINDER_SEQ[6:], "ligandmpnn")
        self.assertFalse(v_hp6["seq_ok"])
        self.assertGreater(v_hp6["max_hydropatch"], 5)

        # Explicit max_hydropatch_limit=2 still rejects LLL
        v_hp2 = gb.validate_glyco_binder_seq("LLL" + TEST_BINDER_SEQ[3:], "ligandmpnn", max_hydropatch_limit=2)
        self.assertFalse(v_hp2["seq_ok"])
        self.assertGreater(v_hp2["max_hydropatch"], 2)

        # Net charge outside [-8, +8] fails
        v_chg = gb.validate_glyco_binder_seq("KKKKKKKKKKKK" + ("Q" * 48), "ligandmpnn")
        self.assertFalse(v_chg["seq_ok"])
        self.assertEqual(v_chg["net_charge"], 12)

        # Cys fails on all tracks including rfd4_raw
        self.assertFalse(gb.validate_glyco_binder_seq("C" + TEST_BINDER_SEQ[1:], "rfd4_raw")["seq_ok"])

        # Pro, sequon (NAT), and Ala>0.25 strictly FAIL across ALL tracks (including rfd4_raw!)
        with_pro_seq = "PNAT" + TEST_BINDER_SEQ[4:]
        v_mpnn = gb.validate_glyco_binder_seq(with_pro_seq, "ligandmpnn")
        self.assertFalse(v_mpnn["seq_ok"])
        v_rfd4 = gb.validate_glyco_binder_seq(with_pro_seq, "rfd4_raw")
        self.assertFalse(v_rfd4["seq_ok"])
        self.assertTrue(any("pro_cnt" in x for x in v_rfd4["violations"]))
        self.assertTrue(any("sequon_cnt" in x for x in v_rfd4["violations"]))
        v_rfd4_ala = gb.validate_glyco_binder_seq(("A" * 20) + TEST_BINDER_SEQ[20:], "rfd4_raw")
        self.assertFalse(v_rfd4_ala["seq_ok"])

        # Human Ubiquitin (with 0 Cys/0 Pro-free check still triggers ubiquitin guard!)
        ubq_no_pro = gb.HUMAN_UBIQUITIN_SEQ.replace("P", "E")
        v_ubq = gb.validate_glyco_binder_seq(ubq_no_pro, "ligandmpnn")
        self.assertFalse(v_ubq["seq_ok"])
        self.assertGreaterEqual(v_ubq["ubiquitin_seq_id"], 0.70)

    def test_glycan_stereochemistry_validator(self) -> None:
        """Stereochemistry check passes valid 7-sugar chair A1G0F and catches flat rings, stretched bonds, bad angle."""
        ok_atoms = _synthetic_a1g0f_complex()
        res_ok = gb.check_glycan_stereochemistry(ok_atoms, asn_res_id=51, expected_n_sugars=7)
        self.assertEqual(res_ok["glyco_stereo_ok"], 1, res_ok)
        self.assertGreaterEqual(res_ok["min_ring_pucker_rmsd_a"], 0.15)

        res_flat = gb.check_glycan_stereochemistry(_synthetic_a1g0f_complex(flatten_r1=True), 51, 7)
        self.assertEqual(res_flat["glyco_stereo_ok"], 0)
        self.assertFalse(res_flat["pucker_ok"])

        res_bond = gb.check_glycan_stereochemistry(_synthetic_a1g0f_complex(stretch_bond=True), 51, 7)
        self.assertEqual(res_bond["glyco_stereo_ok"], 0)
        self.assertFalse(res_bond["bonds_ok"])

        res_ang = gb.check_glycan_stereochemistry(_synthetic_a1g0f_complex(bad_angle=True), 51, 7)
        self.assertEqual(res_ang["glyco_stereo_ok"], 0)
        self.assertFalse(res_ang["angle_ok"])

        res_cnt = gb.check_glycan_stereochemistry(ok_atoms, 51, 9)
        self.assertEqual(res_cnt["glyco_stereo_ok"], 0)
        self.assertFalse(res_cnt["n_sugars_ok"])

        # O1 leaving-atom leak must fail glyco_stereo_ok
        leaked_atoms = list(ok_atoms) + [
            {"chain_id": "C", "res_id": 1, "res_name": "NAG", "atom_name": "O1", "element": "O", "coord": (2.5, 0.0, 0.5)}
        ]
        res_o1 = gb.check_glycan_stereochemistry(leaked_atoms, 51, 7)
        self.assertEqual(res_o1["glyco_stereo_ok"], 0)
        self.assertFalse(res_o1["o1_leak_ok"])

        # Strict [110, 130] deg angle and [1.35, 1.55] A bond checks + chain A ASN filtering
        non_a_asn = [
            dict(a, chain_id="B") if a["res_name"] == "ASN" else a for a in ok_atoms
        ]
        self.assertEqual(gb.check_glycan_stereochemistry(non_a_asn, 51, 7)["glyco_stereo_ok"], 0)

        borderline_bond = [
            dict(a, coord=(1.40 + 1.60, 0.0, -0.25)) if (a["res_name"] == "ASN" and a["atom_name"] == "ND2") else a
            for a in ok_atoms
        ]
        self.assertEqual(gb.check_glycan_stereochemistry(borderline_bond, 51, 7)["glyco_stereo_ok"], 0)

        # Signed C1 anomer check catches inverted alpha-NAG at R1
        res_inv = gb.check_glycan_stereochemistry(_synthetic_a1g0f_complex(invert_r1_anomer=True), 51, 7)
        self.assertEqual(res_inv["glyco_stereo_ok"], 0)
        self.assertFalse(res_inv["anomer_ok"])

        # Cremer-Pople (Q, theta) chair check catches 4C1 L-Fuc (must be 1C4!)
        res_fuc = gb.check_glycan_stereochemistry(_synthetic_a1g0f_complex(wrong_fuc_chair=True), 51, 7)
        self.assertEqual(res_fuc["glyco_stereo_ok"], 0)
        self.assertFalse(res_fuc["cp_pucker_ok"])
        self.assertTrue(res_ok["cp_pucker_ok"])
        self.assertTrue(res_ok["anomer_ok"])
        self.assertGreaterEqual(res_ok["min_cp_q_a"], 0.35)

    def test_interface_metrics_and_ipsae(self) -> None:
        """Interface scorer detects contacts, H-bonds, CH-pi stacking, SASA burial, rim contacts, and small-token ipSAE."""
        sugar1 = _chair_pyranose((0.0, 0.0, 0.0), 1, "NAG", "C")
        sugar2 = _chair_pyranose((6.0, 0.0, 0.0), 1, "MAN", "D")
        glycan_atoms = sugar1 + sugar2
        target_atoms = [
            {"chain_id": "A", "res_id": 50, "res_name": "THR", "atom_name": "OG1", "element": "O", "coord": (0.0, -4.0, 3.0)},
            {"chain_id": "A", "res_id": 51, "res_name": "ASN", "atom_name": "ND2", "element": "N", "coord": (2.8, 0.0, 0.35)},
            {"chain_id": "A", "res_id": 52, "res_name": "GLY", "atom_name": "CA", "element": "C", "coord": (20.0, 20.0, 20.0)},
        ]
        # Aromatic TYR ring stacked ~3.6 A above sugar1 centroid (z=+3.6), plus polar O/N near sugar1 & sugar2 & target rim.
        binder_atoms = [
            {"chain_id": "B", "res_id": 1, "res_name": "TYR", "atom_name": "CG", "element": "C", "coord": (0.0, 1.4, 3.6)},
            {"chain_id": "B", "res_id": 1, "res_name": "TYR", "atom_name": "CD1", "element": "C", "coord": (1.2, 0.7, 3.6)},
            {"chain_id": "B", "res_id": 1, "res_name": "TYR", "atom_name": "CD2", "element": "C", "coord": (-1.2, 0.7, 3.6)},
            {"chain_id": "B", "res_id": 1, "res_name": "TYR", "atom_name": "CE1", "element": "C", "coord": (1.2, -0.7, 3.6)},
            {"chain_id": "B", "res_id": 1, "res_name": "TYR", "atom_name": "CE2", "element": "C", "coord": (-1.2, -0.7, 3.6)},
            {"chain_id": "B", "res_id": 1, "res_name": "TYR", "atom_name": "CZ", "element": "C", "coord": (0.0, -1.4, 3.6)},
            {"chain_id": "B", "res_id": 1, "res_name": "TYR", "atom_name": "OH", "element": "O", "coord": (1.4, 2.3, 2.5)},
            {"chain_id": "B", "res_id": 2, "res_name": "ASP", "atom_name": "OD1", "element": "O", "coord": (4.6, 2.3, 2.5)},
            {"chain_id": "B", "res_id": 2, "res_name": "ASP", "atom_name": "OD2", "element": "O", "coord": (3.2, 0.0, 2.0)},
        ]
        iface = gb.compute_glycan_interface_metrics(target_atoms, glycan_atoms, binder_atoms)
        self.assertGreaterEqual(iface["glycan_contacts_45"], 7)
        self.assertEqual(iface["n_sugars_contacted"], 2)
        self.assertGreaterEqual(iface["glycan_hbonds_35"], 2)
        self.assertEqual(iface["ch_pi_contacts"], 1)
        self.assertGreater(iface["glycan_delta_rasa"], 25.0)
        self.assertEqual(iface["sushi4_rim_residues"], 2)
        self.assertEqual(iface["sushi4_rim_atoms"], 2)
        self.assertEqual(iface["sushi4_rim_contacts"], 2)
        self.assertIn("unsat_buried_stem_polars", iface)

        # Carbon-only hydrophobic burial of stem O2 without binder N/O <= 3.5 A triggers unsat_buried_stem_polars
        stem_only = _chair_pyranose((0.0, 0.0, 0.0), 1, "NAG", "C")
        o2_coord = next(a["coord"] for a in stem_only if a["atom_name"] == "O2")
        hydro_shell = [
            {"chain_id": "B", "res_id": 1, "res_name": "LEU", "atom_name": f"C{i}", "element": "C",
             "coord": (o2_coord[0] + dx, o2_coord[1] + dy, o2_coord[2] + dz)}
            for i, (dx, dy, dz) in enumerate([
                (2.4, 0.0, 0.0), (-2.4, 0.0, 0.0), (0.0, 2.4, 0.0),
                (0.0, -2.4, 0.0), (0.0, 0.0, 2.4), (0.0, 0.0, -2.4),
            ])
        ]
        iface_unsat = gb.compute_glycan_interface_metrics([], stem_only, hydro_shell)
        self.assertGreaterEqual(iface_unsat["unsat_buried_stem_polars"], 1)

        # Synthetic 15-token PAE matrix: 5 target, 3 glycan (small count!), 7 binder.
        n_tot = 15
        pae = [[15.0] * n_tot for _ in range(n_tot)]
        for i in range(n_tot):
            pae[i][i] = 0.5
        # Tight binder-glycan & binder-target PAE
        for bi in range(8, 15):
            for gi in range(5, 8):
                pae[bi][gi] = 0.8
                pae[gi][bi] = 0.8
            for ti in range(0, 5):
                pae[bi][ti] = 0.8
                pae[ti][bi] = 0.8
        ipsae = gb.compute_ipsae_from_pae(pae, list(range(8, 15)), list(range(0, 5)), list(range(5, 8)))
        self.assertGreater(ipsae["glyco_ipSAE_glycan"], 0.6)
        self.assertGreater(ipsae["glyco_ipSAE_total"], 0.5)
        empty_g = gb.compute_ipsae_from_pae(pae, list(range(8, 15)), list(range(0, 5)), [])
        self.assertEqual(empty_g["glyco_ipSAE_glycan"], 0.0)
        self.assertEqual(gb._d0_glycan(10), 2.0)
        self.assertEqual(gb._d0_glycan(100), 2.0)

        # AF3 chain_iptm[1] + chain_pair_iptm extraction + lowercase AF3 v3.0.1 resolution + core CA RMSD
        summary_mock = {
            "iptm": 0.91,  # inflated by sugar-sugar covalent bonds!
            "chain_iptm": [0.78, 0.69, 0.94, 0.95],
            "chain_pair_iptm": [
                [0.80, 0.62, 0.92, 0.90],
                [0.62, 0.85, 0.74, 0.68],
            ],
        }
        iptms = gb.extract_af3_chain_iptms(summary_mock)
        self.assertAlmostEqual(iptms["glyco_ipTM"], 0.69)
        self.assertAlmostEqual(iptms["glyco_binder_vs_target_iptm"], 0.62)
        self.assertAlmostEqual(iptms["glyco_binder_vs_glycan_iptm"], 0.74)
        self.assertAlmostEqual(iptms["glyco_binder_vs_glycan_iptm_mean"], 0.71)

        with tempfile.TemporaryDirectory() as td:
            af3_d = pathlib.Path(td)
            lower_d = af3_d / "g01_d1"
            lower_d.mkdir()
            for suffix in ("summary_confidences.json", "confidences.json", "model.cif"):
                (lower_d / f"g01_d1_{suffix}").write_text("{}", encoding="utf-8")
            resolved = gb.resolve_af3_run_files(af3_d, "G01_D1")
            self.assertIsNotNone(resolved)
            self.assertEqual(resolved[2].name, "g01_d1_model.cif")

        # Rigid translation of predicted complex preserves 0.0 core CA RMSD
        d_tgt = [
            {"chain_id": "A", "res_id": i + 1, "res_name": "ALA", "atom_name": "CA", "element": "C", "coord": (float(i), 0.0, 0.0)}
            for i in range(4)
        ]
        d_bnd = [
            {"chain_id": "B", "res_id": i + 1, "res_name": "ALA", "atom_name": "CA", "element": "C", "coord": (float(i), 5.0, 1.0)}
            for i in range(3)
        ]
        p_tgt = [dict(a, coord=(a["coord"][0] + 10.0, a["coord"][1] - 3.0, a["coord"][2] + 2.0)) for a in d_tgt]
        p_bnd = [dict(a, coord=(a["coord"][0] + 10.0, a["coord"][1] - 3.0, a["coord"][2] + 2.0)) for a in d_bnd]
        self.assertAlmostEqual(gb.compute_core_ca_rmsd(p_tgt, p_bnd, d_tgt, d_bnd), 0.0, places=5)
        self.assertEqual(gb.count_asn_sidechain_contacts(target_atoms, binder_atoms, 51, cutoff=4.5), 2)

    def test_oracle_gates_and_breadth_classification(self) -> None:
        """Run-2 Tier-1 & Tier-2 Oracle 1-5 gates strictly match N624_glyco_mc2_plan.md §6.1 (optional Oracle 3)."""
        passing_row = {
            "glyco_stereo_ok": 1,
            "glyco_ipTM": 0.60,          # §6.1 Tier-1 exact boundary (>= 0.60)
            "glyco_ipSAE_total": 0.50,   # §6.1 Tier-1 Overath ipSAE_min (>= 0.50)
            "glyco_ipSAE_glycan": 0.25,
            "glyco_core_rmsd": 2.4,
            "glycan_contacts_45": 8,
            "n_sugars_contacted": 2,
            "glycan_hbonds_35": 2,
            "ch_pi_contacts": 0,         # Non-gating bonus metric -> MUST STILL PASS Tier-1!
            "unsat_buried_stem_polars": 2,  # §6.1 Tier-1 exact boundary (<= 2)
            "glycan_delta_rasa": 125.0,
            "sushi4_rim_residues": 9,
            "sc_python": 0.62,           # §6.1 Tier-1 exact boundary (>= 0.62)
            "delta_e_tmol": -8.0,        # §6.1 Tier-1 exact boundary (<= -8.0)
            "reglyco_v2_frac17": 0.30,   # §6.1 Tier-1 exact boundary (<= 0.30 & c45>=8)
            "bare_ipTM": 0.38,
            "bare_ipSAE": 0.34,
            # Oracle 3 (optional Chai-1) INTENTIONALLY OMITTED -> MUST STILL PASS Tier-1!
            "mono_plddt": 86.0,
            "mono_rmsd": 1.1,
            "intact_clash_ok": 1,
            "arm2_glyco_ipTM": 0.50,
            "arm2_glycan_contacts": 6,
            "decoy_n523_iptm": 0.35,
            "decoy_n767_iptm": 0.35,
            "histag_pass": 1,
        }
        res = gb.evaluate_glyco_gates(passing_row)
        self.assertAlmostEqual(res["delta_ipTM"], 0.22)
        self.assertAlmostEqual(res["delta_ipSAE"], 0.16)
        self.assertEqual(res["oracle3_pass"], 1)
        self.assertEqual(res["tier"], "tier1", res)
        self.assertEqual(res["tier1_pass"], 1)
        self.assertEqual(res["all_oracles_pass"], 1)

        # Tier-2 pass (§6.1 boundaries: ipTM=0.56, ipSAE=0.42, rmsd=2.9, c45=6, unsat=3, rim=5, sc=0.58,
        # delta_e=-5.5, reglyco=0.34 w/ c45=6, delta_ipSAE=0.13, arm2=0.46, decoy=0.39)
        tier2_row = dict(
            passing_row,
            glyco_ipTM=0.56,
            glyco_ipSAE_total=0.42,
            glyco_core_rmsd=2.9,
            glycan_contacts_45=6,
            unsat_buried_stem_polars=3,
            sushi4_rim_residues=5,
            sc_python=0.58,
            delta_e_tmol=-5.5,
            reglyco_v2_frac17=0.34,
            bare_ipTM=0.35,
            bare_ipSAE=0.29,
            arm2_glyco_ipTM=0.46,
            decoy_n523_iptm=0.39,
            decoy_n767_iptm=0.39,
        )
        res_t2 = gb.evaluate_glyco_gates(tier2_row)
        self.assertEqual(res_t2["tier1_pass"], 0)
        self.assertEqual(res_t2["tier2_pass"], 1, res_t2)
        self.assertEqual(res_t2["tier"], "tier2")

        # Assay-usable Oracle 2 (§6.1): delta_ipTM >= +0.20 passes even when bare_ipTM > 0.50!
        res_high_bare = gb.evaluate_glyco_gates(
            dict(passing_row, glyco_ipTM=0.78, bare_ipTM=0.55, glyco_ipSAE_total=0.60, bare_ipSAE=0.42)
        )
        self.assertEqual(res_high_bare["oracle2_pass"], 1)
        # Or bare<=0.45 & glyco>=0.65 passes even if delta_ipTM is 0.20 (e.g. 0.65 - 0.45)
        self.assertEqual(
            gb.evaluate_glyco_gates(dict(passing_row, glyco_ipTM=0.65, bare_ipTM=0.45, glyco_ipSAE_total=0.55, bare_ipSAE=0.38))["oracle2_pass"],
            1,
        )
        # Fail cases: rim outside 6..14 / 5..16, low SC, weak ΔE_tmol, high ReGlyco, bad optional Chai-1, bad decoy, bad histag
        self.assertEqual(gb.evaluate_glyco_gates(dict(passing_row, sushi4_rim_residues=15))["oracle1_pass"], 0)
        self.assertEqual(gb.evaluate_glyco_gates(dict(passing_row, sushi4_rim_residues=17))["tier2_pass"], 0)
        self.assertEqual(gb.evaluate_glyco_gates(dict(passing_row, sc_python=0.55))["oracle1_pass"], 0)
        self.assertEqual(gb.evaluate_glyco_gates(dict(passing_row, delta_e_tmol=-4.0))["oracle1_pass"], 0)
        self.assertEqual(gb.evaluate_glyco_gates(dict(passing_row, reglyco_v2_frac17=0.40))["oracle1_pass"], 0)
        self.assertEqual(gb.evaluate_glyco_gates(dict(passing_row, cross_glyco_ipTM=0.40))["oracle3_pass"], 0)
        self.assertEqual(gb.evaluate_glyco_gates(dict(passing_row, decoy_n523_iptm=0.42))["oracle5_pass"], 0)
        self.assertEqual(gb.evaluate_glyco_gates(dict(passing_row, decoy_n767_iptm=0.42))["oracle5_tier2_pass"], 0)
        self.assertEqual(gb.evaluate_glyco_gates(dict(passing_row, histag_pass=0))["oracle5_pass"], 0)

        self.assertEqual(gb.classify_breadth(["A1G0F", "A3G0F", "A4G2F", "A3G0"]), "pan_glyco_all")
        self.assertEqual(gb.classify_breadth(["A1G0F", "A3G0F", "A4G2F"]), "pan_glyco_fuc")
        self.assertEqual(gb.classify_breadth(["A1G0F", "A3G0F"]), "partial_broad")
        self.assertEqual(gb.classify_breadth(["A4G2F"]), "single_selective")
        self.assertEqual(gb.classify_breadth([]), "none")

    def test_cli_prep_and_summarize_cycle(self) -> None:
        """CLI prep_target_jsons, prep_af3_refold, prep_bare_neg, prep_boltz2, and summarize_cycle work end-to-end."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            fasta = root / "target.fasta"
            fasta.write_text(f">Sushi4\n{TEST_TARGET_SEQ}\n", encoding="utf-8")
            designs = root / "designs.tsv"
            gb.write_tsv(
                designs,
                [
                    {
                        "design_id": "G01_d1",
                        "source_backbone": "bb_001",
                        "sequence_track": "ligandmpnn",
                        "target_glycoform": "A1G0F",
                        "sequence": TEST_BINDER_SEQ,
                    }
                ],
            )
            self.assertEqual(
                gb.main(["--seed", "3", "prep_target_jsons", "--target-fasta", str(fasta), "--out-dir", str(root / "tgt")]),
                0,
            )
            self.assertTrue((root / "tgt" / "target_A1G0F.json").exists())
            self.assertTrue((root / "tgt" / "target_bare.json").exists())

            manifest = root / "manifest.tsv"
            self.assertEqual(
                gb.main(
                    [
                        "--seed",
                        "3",
                        "prep_af3_refold",
                        "--designs-tsv",
                        str(designs),
                        "--target-fasta",
                        str(fasta),
                        "--manifest-tsv",
                        str(manifest),
                        "--out-dir",
                        str(root / "af3_in"),
                    ]
                ),
                0,
            )
            m_rows = gb.read_tsv(manifest)
            self.assertEqual(len(m_rows), 1)
            for col in gb.LINEAGE_COLS:
                self.assertIn(col, m_rows[0])

            self.assertEqual(
                gb.main(
                    [
                        "prep_bare_neg",
                        "--designs-tsv",
                        str(designs),
                        "--target-fasta",
                        str(fasta),
                        "--out-dir",
                        str(root / "bare_in"),
                    ]
                ),
                0,
            )
            self.assertTrue((root / "bare_in" / "G01_d1_bare.json").exists())

            self.assertEqual(
                gb.main(
                    [
                        "prep_boltz2",
                        "--designs-tsv",
                        str(designs),
                        "--target-fasta",
                        str(fasta),
                        "--out-dir",
                        str(root / "b2_in"),
                    ]
                ),
                0,
            )
            self.assertTrue((root / "b2_in" / "G01_d1.yaml").exists())

            scored_tsv = root / "scored.tsv"
            gb.write_tsv(
                scored_tsv,
                [
                    {
                        "campaign_id": "N624-G01",
                        "cycle": "cycle0",
                        "arm": "glyco",
                        "target_glycoform": gf,
                        "source_backbone": "bb_001",
                        "sequence_track": "ligandmpnn",
                        "design_id": "G01_d1",
                        "binder_len": len(TEST_BINDER_SEQ),
                        "sequence": TEST_BINDER_SEQ,
                        "cys_cnt": 0,
                        "pro_cnt": 0,
                        "sequon_cnt": 0,
                        "n_predicted_structures": 1,
                        "glyco_stereo_ok": 1,
                        "glyco_ipTM": 0.75,
                        "glyco_ipSAE_total": 0.62,
                        "glyco_ipSAE_glycan": 0.45,
                        "glyco_core_rmsd": 1.2,
                        "glycan_contacts_45": 11,
                        "n_sugars_contacted": 3,
                        "glycan_hbonds_35": 4,
                        "ch_pi_contacts": 1,
                        "unsat_buried_stem_polars": 0,
                        "glycan_delta_rasa": 135.0,
                        "sushi4_rim_residues": 8,
                        "sushi4_rim_atoms": 20,
                        "bare_ipTM": 0.30,
                        "bare_ipSAE": 0.10,
                        "cross_glyco_ipTM": 0.65,
                        "cross_core_rmsd": 2.0,
                        "cross_delta_ipTM": 0.30,
                        "mono_plddt": 85.0,
                        "mono_rmsd": 1.0,
                        "intact_clash_ok": 1,
                        "arm2_glyco_ipTM": 0.55,
                        "arm2_glycan_contacts": 7,
                    }
                    for gf in ("A1G0F", "A3G0F")
                ],
            )
            sum_tsv = root / "summary.tsv"
            self.assertEqual(
                gb.main(["summarize_cycle", "--scored-tsv", str(scored_tsv), "--out-tsv", str(sum_tsv)]),
                0,
            )
            s_rows = gb.read_tsv(sum_tsv)
            self.assertEqual(len(s_rows), 1)
            self.assertEqual(s_rows[0]["breadth_class"], "partial_broad")


if __name__ == "__main__":
    unittest.main()
