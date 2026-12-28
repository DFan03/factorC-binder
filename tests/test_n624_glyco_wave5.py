"""Pure-local unit tests for Wave 5 Dry-Run (FULL_A3G3F_GLYCAN + CPU ReGlyco negative screen)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DESIGN_DIR = REPO_ROOT / "scripts" / "design"
PREDICT_DIR = REPO_ROOT / "scripts" / "predict"
for d in (DESIGN_DIR, PREDICT_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))


def _load(name: str, folder: pathlib.Path = DESIGN_DIR):
    spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


gb = _load("n624_glyco_bench")
w3 = _load("n624_glyco_wave3")
w4 = _load("n624_glyco_wave4")
w5 = _load("n624_glyco_wave5")
glycan_lib = _load("glycan_lib", PREDICT_DIR)


def _write_minimal_mmcif(
    path: pathlib.Path,
    rows: list[tuple[str, str, int, str, str, str, tuple[float, float, float]]],
) -> None:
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
    arr = list("G" * 215)
    # Place CTTNGT sequon at 186..191 (Asn at 189) so auto_uniprot_624 also matches
    arr[185:191] = list("CTTNGT")
    return "".join(arr)


def _make_clean_seq(tag: int = 0, length: int = 68) -> str:
    block = "GDEKRSTQHGDEKRSTQHLV"
    s = (block * ((length // len(block)) + 2))[:length]
    alt = "DEKRSTQH"
    pos = (tag * 3) % (length - 4)
    return s[:pos] + alt[tag % len(alt)] + s[pos + 1 :]


def _make_synthetic_arm2_a3g3f_cif(
    path: pathlib.Path,
    *,
    binder_seq: str | None = None,
    binder_region: str = "gal",  # "gal" | "stem" | "far"
    chain_ids: tuple[str, ...] = ("C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N"),
) -> None:
    """Build a synthetic 215-aa arm2 + 12-sugar A3G3F mmCIF (optionally with Chain B near GAL or stem)."""
    rows: list[tuple[str, str, int, str, str, str, tuple[float, float, float]]] = []
    rim_set = set(w3.ARM3A_RIM_RES)

    # Chain A: 215 aa (CTLD 1..129 far away at x=-60..-20; Sushi4 139..201 near x=0..30; ASN-189 at x=25)
    for r in range(1, 216):
        if r == 189:
            comp = "ASN"
        elif r == 164:
            comp = "GLY"
        elif r in rim_set:
            comp = "TYR"
        else:
            comp = "GLY"

        if r <= 129:
            base = (-60.0 + 0.3 * r, 30.0, 0.0)
        else:
            t = r - 139
            base = (0.5 * t, 2.0 * np.sin(0.2 * t), 0.0)
        rows.append(("ATOM", "A", r, comp, "N", "N", (base[0] - 0.5, base[1], base[2])))
        rows.append(("ATOM", "A", r, comp, "CA", "C", base))
        rows.append(("ATOM", "A", r, comp, "C", "C", (base[0] + 0.5, base[1], base[2])))
        rows.append(("ATOM", "A", r, comp, "O", "O", (base[0] + 0.5, base[1] + 0.5, base[2])))
        if comp == "ASN":
            rows.append(("ATOM", "A", r, comp, "CG", "C", (base[0], base[1] + 1.5, base[2])))
            rows.append(("ATOM", "A", r, comp, "ND2", "N", (base[0], base[1] + 2.8, base[2])))
        elif comp == "TYR":
            rows.append(("ATOM", "A", r, comp, "CB", "C", (base[0], base[1] - 1.5, base[2])))
            rows.append(("ATOM", "A", r, comp, "OH", "O", (base[0], base[1] - 4.5, base[2])))

    # ASN-189 ND2 is at (25.0, 2*sin(10)+2.8, 0.0) ~ (25.0, 1.71, 0.0)
    asn_nd2 = np.array([25.0, 2.0 * np.sin(0.2 * 50) + 2.8, 0.0])

    # 12 A3G3F sugars arranged outward along +y from ASN-189:ND2 so stem (y~3-8) and outer GAL (y~26-30) are cleanly separated
    sugar_specs = [
        # (idx, ccd, origin_offset_from_nd2)
        (0, "NAG", np.array([0.0, 1.45, 0.0])),     # R1 (NAG1 bonded to ND2)
        (1, "NAG", np.array([0.0, 5.50, 0.0])),     # R2 (NAG2 bonded to R1:O4)
        (2, "FUC", np.array([3.5, 2.20, 1.5])),     # R_FUC (bonded to R1:O6)
        (3, "BMA", np.array([0.0, 10.0, 0.0])),     # R3
        (4, "MAN", np.array([-3.0, 14.5, 0.0])),    # R4
        (5, "MAN", np.array([3.0, 14.5, 0.0])),     # R5
        (6, "NAG", np.array([-5.0, 19.5, 0.0])),    # R6 (outer NAG a)
        (7, "NAG", np.array([-1.5, 20.0, 2.5])),    # R7 (outer NAG c)
        (8, "NAG", np.array([4.5, 19.5, 0.0])),     # R8 (outer NAG b)
        (9, "GAL", np.array([-6.0, 25.5, 0.0])),    # R10 (terminal GAL on R6)
        (10, "GAL", np.array([-1.5, 26.0, 3.0])),   # R11 (terminal GAL on R7)
        (11, "GAL", np.array([5.5, 25.5, 0.0])),    # R12 (terminal GAL on R8)
    ]

    for idx, ccd, off in sugar_specs:
        ch = chain_ids[idx]
        c1 = asn_nd2 + off
        # Ring + polar atoms cleanly positioned (C1 at c1; O4 at c1 + [0, 3.0, 0] for R1->R2)
        atom_defs = [
            ("C1", "C", c1),
            ("O5", "O", c1 + np.array([-1.2, 0.2, 0.3])),
            ("C2", "C", c1 + np.array([0.8, 0.9, -0.3])),
            ("C3", "C", c1 + np.array([0.3, 2.1, 0.3])),
            ("C4", "C", c1 + np.array([-0.9, 2.2, -0.3])),
            ("C5", "C", c1 + np.array([-1.6, 1.2, 0.3])),
            ("O2", "O", c1 + np.array([1.7, 0.8, -0.5])),
            ("O3", "O", c1 + np.array([1.1, 2.9, 0.5])),
            ("O4", "O", c1 + np.array([-0.2, 3.3, -0.2])),
            ("O6", "O", c1 + np.array([-2.6, 1.8, 0.6])),
        ]
        if ccd == "NAG":
            atom_defs.append(("N2", "N", c1 + np.array([1.8, 0.5, -0.4])))
            atom_defs.append(("O7", "O", c1 + np.array([2.5, 1.1, -0.8])))
        for an, el, xyz in atom_defs:
            rows.append(("HETATM", ch, 1, ccd, an, el, tuple(float(v) for v in xyz)))

    if binder_seq:
        if binder_region == "gal":
            # Near terminal GAL R10 (asn_nd2 + [-6, 25.5, 0]) and R11 (asn_nd2 + [-1.5, 26, 3])
            anchor = asn_nd2 + np.array([-4.5, 28.0, 0.5])
        elif binder_region == "stem":
            # Near stem NAG1/NAG2/FUC (asn_nd2 + [0..3.5, 2..5.5, 0])
            anchor = asn_nd2 + np.array([1.5, 3.8, 3.0])
        else:
            anchor = np.array([100.0, 100.0, 100.0])

        for i, aa in enumerate(binder_seq, 1):
            comp = w3.AA1_TO_3[aa]
            if i <= 6:
                pos = anchor + np.array([0.6 * (i - 1), 0.3 * (i % 2), 0.4 * (i % 3)])
            else:
                pos = anchor + np.array([10.0 + 0.8 * i, 12.0, 12.0])
            rows.append(("ATOM", "B", i, comp, "N", "N", tuple(pos + np.array([-0.5, 0.0, 0.0]))))
            rows.append(("ATOM", "B", i, comp, "CA", "C", tuple(pos)))
            rows.append(("ATOM", "B", i, comp, "C", "C", tuple(pos + np.array([0.5, 0.0, 0.0]))))
            rows.append(("ATOM", "B", i, comp, "O", "O", tuple(pos + np.array([0.5, 0.5, 0.0]))))

    _write_minimal_mmcif(path, rows)


class TestN624GlycoWave5(unittest.TestCase):
    """Pure-local tests for Wave 5 A3G3F tree, FULL_A3G3F_GLYCAN hotspots, branch decomposition, ReGlyco, and light finalists."""

    def test_a3g3f_12_sugar_tree_and_af3_chai1_parity(self) -> None:
        """A3G3F registers 12 sugars with 3 terminal GALs on R6/R7/R8 matching glycan_lib.py."""
        self.assertIn("A3G3F", gb.GLYCOFORM_TREES)
        nodes = gb.GLYCOFORM_TREES["A3G3F"]
        self.assertEqual(len(nodes), 12)
        gals = [n for n in nodes if n.ccd == "GAL"]
        self.assertEqual(len(gals), 3)
        self.assertEqual({(n.parent_id, n.parent_atom, n.child_atom) for n in gals}, {("R6", "O4", "C1"), ("R7", "O4", "C1"), ("R8", "O4", "C1")})

        # Verify AF3 JSON has 12 sugar chains (C..N) and 12 covalent bonds (Asn189 + 3 terminal GAL O4->C1)
        arm2_seq = _make_arm2_seq()
        j = gb.build_af3_glyco_json("arm2_a3g3f", arm2_seq, 189, "A3G3F", binder_seq=None, seed=1)
        ligs = [s["ligand"] for s in j["sequences"] if "ligand" in s]
        self.assertEqual(len(ligs), 12)
        self.assertEqual([lg["id"] for lg in ligs], list("CDEFGHIJKLMN"))
        self.assertEqual(len(j["bondedAtomPairs"]), 12)
        self.assertIn(["A", 189, "ND2"], j["bondedAtomPairs"][0])
        # Terminal GAL chains L, M, N covalently bonded to outer NAG chains I, J, K at O4->C1
        pair_set = {(tuple(a), tuple(b)) for a, b in j["bondedAtomPairs"]}
        self.assertIn((("I", 1, "O4"), ("L", 1, "C1")), pair_set)
        self.assertIn((("J", 1, "O4"), ("M", 1, "C1")), pair_set)
        self.assertIn((("K", 1, "O4"), ("N", 1, "C1")), pair_set)

        # Verify Chai-1 tree notation has identical monosaccharide composition & 3 terminal (4-1 GAL) leaves as glycan_lib
        chai_gb = gb.format_chai1_glycan_tree("A3G3F")
        chai_ref = glycan_lib.chai_string(glycan_lib.build("A3G3F"))
        self.assertEqual(chai_gb.count("GAL"), 3)
        self.assertEqual(chai_gb.count("4-1 GAL"), 3)
        self.assertEqual(chai_ref.count("4-1 GAL"), 3)
        self.assertEqual(chai_gb.count("NAG"), chai_ref.count("NAG"))
        self.assertEqual(chai_gb.count("FUC"), chai_ref.count("FUC"))

    def test_full_a3g3f_glycan_hotspots_include_stem_gal_and_rim_zero_0rim(self) -> None:
        """Zero 0-rim arm; both 5a_a3g3f_3to1 (7 rim) & 5b_a3g3f_2to1 (10-11 rim) cover stem+GAL+rim with cache_key=A3G3F."""
        self.assertEqual(w5.get_wave5_tmol_kwargs(), {"asn_res_id": 189, "expected_n_sugars": 12, "cache_key": "A3G3F"})
        self.assertTrue(all(cfg["mode"] != "full_glycan_only" for cfg in w5.WAVE5_SUBARMS))
        self.assertEqual([cfg["sub_arm"] for cfg in w5.WAVE5_SUBARMS], ["5a_a3g3f_3to1", "5b_a3g3f_2to1"])

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            cif = root / "arm2_a3g3f_model.cif"
            # Permute chain IDs to verify geometry-based role identification does NOT depend on alphabetical order
            perm = ("Z", "Y", "X", "W", "V", "U", "T", "S", "R", "Q", "P", "O")
            _make_synthetic_arm2_a3g3f_cif(cif, binder_seq=None, chain_ids=perm)

            # Verify 0-rim mode is rejected
            with self.assertRaises(ValueError):
                w5.select_full_a3g3f_hotspots(cif, mode="full_glycan_only")

            roles = w5.identify_a3g3f_sugar_roles(cif, asn_res_id=189, strict=True)
            self.assertEqual(roles["n_sugars"], 12)
            self.assertEqual(roles["r1_chain"], "Z")
            self.assertEqual(roles["r2_chain"], "Y")
            self.assertEqual(set(roles["stem_chains"]), {"Z", "Y", "X"})
            self.assertEqual(set(roles["core_chains"]), {"W", "V", "U"})
            self.assertEqual(set(roles["outer_nag_chains"]), {"T", "S", "R"})
            self.assertEqual(set(roles["gal_chains"]), {"Q", "P", "O"})

            # Stage 0 t0_audit passes with expected_n_sugars=12, cache_key="A3G3F", covalent ASN-C1 bond <= 2.0 A
            t0 = w5.audit_arm2_a3g3f_target(cif)
            self.assertTrue(t0["audit_ok"])
            self.assertEqual(t0["expected_n_sugars"], 12)
            self.assertEqual(t0["cache_key"], "A3G3F")
            self.assertTrue(t0["covalent_asn_bond_ok"])

            # Arm 5a: 23 full A3G3F atoms (13 stem+BMA + 10 inner/crown) + 7 Sushi4 rim (~3:1)
            hs5a = w5.select_full_a3g3f_hotspots(cif, mode="a3g3f_3to1")
            self.assertEqual(hs5a["hotspot_policy"], "FULL_A3G3F_GLYCAN_PLUS_RIM")
            self.assertEqual(hs5a["cache_key"], "A3G3F")
            self.assertEqual(hs5a["n_stem_atoms"], 11)
            self.assertEqual(hs5a["n_stem_plus_bma_atoms"], 13)
            self.assertEqual(hs5a["n_outer_nag_atoms"], 3)
            self.assertEqual(hs5a["n_gal_atoms"], 3)
            self.assertEqual(hs5a["n_sugar_total"], 23)
            self.assertEqual(hs5a["n_rim_atoms"], 7)
            self.assertIn(("A", 164, "CA"), hs5a["hot_rim"])
            self.assertGreaterEqual(hs5a["glycan_to_rim_ratio"], 2.8)
            self.assertLessEqual(hs5a["glycan_to_rim_ratio"], 3.6)

            # Arm 5b: same 23 full A3G3F atoms + 10-11 Sushi4 rim biased to N624-proximal residues (~2:1)
            hs5b = w5.select_full_a3g3f_hotspots(cif, mode="a3g3f_2to1")
            self.assertEqual(hs5b["n_stem_atoms"], 11)
            self.assertEqual(hs5b["n_gal_atoms"], 3)
            self.assertEqual(hs5b["n_sugar_total"], 23)
            self.assertIn(hs5b["n_rim_atoms"], (10, 11))
            self.assertGreaterEqual(hs5b["glycan_to_rim_ratio"], 1.9)
            self.assertLessEqual(hs5b["glycan_to_rim_ratio"], 2.4)

            # Manifest check via cmd_wave5_prep_rfd4 (mocking AtomWorks CIF writer locally)
            out_dir = root / "w5"

            def fake_build(in_cif, out_cif, *, mode, seg_min, seg_max, **kw):
                hs = w5.select_full_a3g3f_hotspots(in_cif, mode=mode)
                out_cif.parent.mkdir(parents=True, exist_ok=True)
                out_cif.write_text("data_stub\n", encoding="utf-8")
                hs["n_hot_annotated"] = hs["n_sugar_total"] + hs["n_rim_atoms"]
                hs["seg_min"] = seg_min
                hs["seg_max"] = seg_max
                hs["out_cif"] = str(out_cif)
                return hs

            with mock.patch.object(w5, "build_wave5_full_a3g3f_rfd4_cif", side_effect=fake_build):
                rc = w5.cmd_wave5_prep_rfd4(
                    argparse.Namespace(run=str(root), out_dir=str(out_dir), arm2_a3g3f_cif=str(cif), n_5a=6, n_5b=6)
                )
            self.assertEqual(rc, 0)
            mf = json.loads((out_dir / "prep_5_manifest.json").read_text())
            self.assertEqual(mf["hotspot_policy"], "FULL_A3G3F_GLYCAN_PLUS_RIM")
            self.assertFalse(mf["stem_excluded"])
            self.assertEqual(mf["zero_rim_arms"], 0)
            self.assertEqual(mf["expected_n_sugars"], 12)
            self.assertEqual(mf["cache_key"], "A3G3F")
            self.assertFalse(mf["rfd3_enabled"])
            for sa, exp_seg in (("5a_a3g3f_3to1", (65, 85)), ("5b_a3g3f_2to1", (80, 105))):
                info = mf["sub_arms"][sa]
                self.assertGreater(info["n_stem_atoms"], 0)
                self.assertGreater(info["n_gal_atoms"], 0)
                self.assertGreater(info["n_rim_atoms"], 0)
                self.assertEqual((info["seg_min"], info["seg_max"]), exp_seg)
                self.assertEqual(info["expected_n_sugars"], 12)
                self.assertEqual(info["cache_key"], "A3G3F")

    def test_branch_resolved_contact_decomposition(self) -> None:
        """Diagnostic branch decomposition accurately separates terminal GAL/outer-branch vs stem contacts."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            bseq = _make_clean_seq(0, 60)

            cif_gal = root / "pose_gal.cif"
            _make_synthetic_arm2_a3g3f_cif(cif_gal, binder_seq=bseq, binder_region="gal")
            br_gal = w5.compute_branch_resolved_contacts(cif_gal, asn_res_id=189)
            self.assertGreater(br_gal["gal_contacts_45"], 0)
            self.assertGreaterEqual(br_gal["n_gal_contacted"], 1)
            self.assertGreater(br_gal["gal_hbonds_35"], 0)
            self.assertGreaterEqual(br_gal["outer_branch_contacts_45"], br_gal["gal_contacts_45"])
            self.assertEqual(br_gal["stem_contacts_45"], 0)
            self.assertGreater(br_gal["branch_to_stem_ratio"], 1.0)

            cif_stem = root / "pose_stem.cif"
            _make_synthetic_arm2_a3g3f_cif(cif_stem, binder_seq=bseq, binder_region="stem")
            br_stem = w5.compute_branch_resolved_contacts(cif_stem, asn_res_id=189)
            self.assertGreater(br_stem["stem_contacts_45"], 0)
            self.assertEqual(br_stem["gal_contacts_45"], 0)
            self.assertEqual(br_stem["branch_to_stem_ratio"], 0.0)

    def test_reglyco_top16_and_finalist_cap6_light_only(self) -> None:
        """Stage 3 selects Top-16 (max 3/BB) + glycan-stripped PDBs; Stage 4 strictly caps at <=6 with ONLY bare + A1G0F."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            run = root / "run"
            (run / "targets").mkdir(parents=True)
            (run / "targets" / "arm2_436_650.fasta").write_text(f">arm2\n{_make_arm2_seq()}\n", encoding="utf-8")

            o1_dir = root / "af3_o1_out"
            o1_rows = []
            # 24 designs across 8 backbones (3 per BB); include both stem-only and GAL-contacting designs
            for bb_i in range(1, 9):
                for s_i in range(1, 4):
                    did = f"w5a_bb{bb_i:02d}_s{s_i}"
                    seq = _make_clean_seq(bb_i * 10 + s_i, 64)
                    sub = o1_dir / did
                    _make_synthetic_arm2_a3g3f_cif(sub / f"{did}_model.cif", binder_seq=seq, binder_region="stem" if bb_i % 2 == 0 else "gal")
                    (sub / f"{did}_summary_confidences.json").write_text(json.dumps({"iptm": 0.5}), encoding="utf-8")
                    (sub / f"{did}_confidences.json").write_text("{}", encoding="utf-8")
                    o1_rows.append({
                        "campaign_id": "N624-G01", "cycle": "wave5_dryrun", "arm": "wave5_a3g3f",
                        "sub_arm": "5a_full_glycan_rim", "target_glycoform": "A3G3F",
                        "hotspot_mode": "FULL_A3G3F_GLYCAN", "source_backbone": f"w5a_bb{bb_i:02d}",
                        "sequence_track": "ligandmpnn", "design_id": did, "binder_len": 64, "sequence": seq,
                        "arm2_a3g3f_ipTM": f"{0.20 + 0.05 * bb_i + 0.01 * s_i:.4f}",
                        "arm2_glyco_ipTM": f"{0.20 + 0.05 * bb_i + 0.01 * s_i:.4f}",
                        "glyco_ipSAE_total": "0.3500", "glycan_contacts_45": "14",
                        "glycan_hbonds_35": "4", "sushi4_rim_residues": "6", "glyco_ring_pucker_ok": "1",
                        "gal_contacts_45": "0" if bb_i % 2 == 0 else "8",
                        "stem_contacts_45": "14" if bb_i % 2 == 0 else "0",
                        "outer_branch_contacts_45": "0" if bb_i % 2 == 0 else "10",
                        "branch_to_stem_ratio": "0.000" if bb_i % 2 == 0 else "10.000",
                        "arm2_ctld_contacts": "0" if bb_i <= 6 else "15",
                    })

            o1_tsv = root / "o1_a3g3f_scored.tsv"
            gb.write_tsv(o1_tsv, o1_rows)

            rg_sel_tsv = root / "reglyco_selected.tsv"
            rg_pdbs = root / "reglyco_pdbs"
            rc = w5.cmd_wave5_prep_reglyco(
                argparse.Namespace(
                    o1_tsv=str(o1_tsv), o1_dir=str(o1_dir),
                    out_tsv=str(rg_sel_tsv), reglyco_pdbs_dir=str(rg_pdbs),
                    top_k=16, max_per_bb=3,
                )
            )
            self.assertEqual(rc, 0)
            rg_rows = gb.read_tsv(rg_sel_tsv)
            self.assertEqual(len(rg_rows), 16)
            # Confirm stem-contacting bb06 (highest ipTM among ctld=0) is NOT excluded!
            self.assertTrue(any(r["source_backbone"] == "w5a_bb06" for r in rg_rows))
            # Check glycan-stripped PDB has ASN at A:624 (+435 offset) and zero HETATM lines
            sample_pdb = (rg_pdbs / f"{rg_rows[0]['design_id']}.pdb").read_text().splitlines()
            self.assertFalse(any(ln.startswith("HETATM") for ln in sample_pdb))
            self.assertTrue(any(ln.startswith("ATOM") and ln[21] == "A" and int(ln[22:26]) == 624 and ln[17:20].strip() == "ASN" for ln in sample_pdb))

            # Stage 4: even if --top-k 10 is passed, strictly capped at <= 6 finalists with max_per_bb=2!
            rg_scores = root / "reglyco_out" / "scores.tsv"
            gb.write_tsv(rg_scores, [
                {"complex": r["design_id"], "glycan": g, "score": "0.25", "v2_frac17": "0.08", "v2_median_mind": "2.2"}
                for r in rg_rows for g in ("main", "cx", "hyb", "hm", "alt1", "alt2")
            ])

            w5_dir = root / "w5_out"
            rc = w5.cmd_wave5_prep_finalists(
                argparse.Namespace(
                    run=str(run), out_dir=str(w5_dir), o1_tsv=str(o1_tsv),
                    reglyco_selected_tsv=str(rg_sel_tsv), reglyco_scores_tsv=str(rg_scores),
                    top_k=10, max_per_bb=2, msa_json=str(root / "no_msa.json"),
                )
            )
            self.assertEqual(rc, 0)
            fins = gb.read_tsv(w5_dir / "final_candidates.tsv")
            self.assertEqual(len(fins), 6)
            # Per-BB diversity cap <= 2
            bb_cnt: dict[str, int] = {}
            for r in fins:
                bb_cnt[r["source_backbone"]] = bb_cnt.get(r["source_backbone"], 0) + 1
            self.assertTrue(all(v <= 2 for v in bb_cnt.values()))

            # ONLY arm2_bare + arm2_A1G0F JSONs written (<= 6 each); ZERO N523/N767, O4, or His6 directories!
            bare_js = list((w5_dir / "af3_bare_in").glob("*.json"))
            a1_js = list((w5_dir / "af3_a1g0f_in").glob("*.json"))
            self.assertEqual(len(bare_js), 6)
            self.assertEqual(len(a1_js), 6)
            a1_payload = json.loads(a1_js[0].read_text())
            self.assertEqual(len(a1_payload["bondedAtomPairs"]), 7)  # A1G0F has 7 sugars
            self.assertFalse((w5_dir / "af3_decoy_in").exists())
            self.assertFalse((w5_dir / "af3_o4_breadth_in").exists())
            self.assertFalse((w5_dir / "af3_histag_in").exists())

    def test_seq_hygiene_and_wave5_report_and_runner_hygiene(self) -> None:
        """0 Cys/0 Pro/0 sequon enforced, wave5_report aggregates ReGlyco + light bare/A1G0F + tmol, runner has zero heavy sweeps."""
        clean = _make_clean_seq(0, 64)
        self.assertTrue(gb.validate_glyco_binder_seq(clean, "ligandmpnn", max_ala_frac=0.25)["seq_ok"])
        self.assertFalse(gb.validate_glyco_binder_seq("C" + clean[1:], "ligandmpnn", max_ala_frac=0.25)["seq_ok"])
        self.assertFalse(gb.validate_glyco_binder_seq("P" + clean[1:], "ligandmpnn", max_ala_frac=0.25)["seq_ok"])
        self.assertFalse(gb.validate_glyco_binder_seq("NKT" + clean[3:], "ligandmpnn", max_ala_frac=0.25)["seq_ok"])

        with tempfile.TemporaryDirectory() as td:
            w5_dir = pathlib.Path(td)
            gb.write_tsv(w5_dir / "o1_a3g3f_scored.tsv", [{
                "campaign_id": "N624-G01", "cycle": "wave5_dryrun", "arm": "wave5_a3g3f",
                "sub_arm": "5a_full_glycan_rim", "target_glycoform": "A3G3F", "hotspot_mode": "FULL_A3G3F_GLYCAN",
                "source_backbone": "w5a_gr_bb01", "sequence_track": "ligandmpnn", "design_id": "w5a_gr_bb01_s1_1",
                "binder_len": 64, "sequence": clean, "cys_cnt": 0, "pro_cnt": 0, "sequon_cnt": 0,
                "arm2_a3g3f_ipTM": "0.6200", "glyco_ipSAE_total": "0.4200", "glycan_contacts_45": "22",
                "gal_contacts_45": "10", "n_gal_contacted": "2", "gal_hbonds_35": "3",
                "outer_branch_contacts_45": "14", "stem_contacts_45": "8", "branch_to_stem_ratio": "1.750",
                "arm2_ctld_contacts": "0", "intact_clash_ok": "1",
            }])
            gb.write_tsv(w5_dir / "reglyco_selected.tsv", [{"design_id": "w5a_gr_bb01_s1_1"}])
            gb.write_tsv(w5_dir / "final_candidates.tsv", [{"design_id": "w5a_gr_bb01_s1_1"}])
            gb.write_tsv(w5_dir / "reglyco_out" / "scores.tsv", [
                {"complex": "w5a_gr_bb01_s1_1", "glycan": "main", "score": "0.18", "v2_frac17": "0.05", "v2_median_mind": "2.4"},
                {"complex": "w5a_gr_bb01_s1_1", "glycan": "cx", "score": "0.42", "v2_frac17": "0.12", "v2_median_mind": "1.9"},
            ])
            gb.write_tsv(w5_dir / "final_bare_scored.tsv", [
                {"design_id": "w5a_gr_bb01_s1_1", "arm2_bare_ipTM": "0.1800", "arm2_bare_ipSAE": "0.1000", "bare_nc45": "2"}
            ])
            gb.write_tsv(w5_dir / "final_a1g0f_scored.tsv", [
                {"design_id": "w5a_gr_bb01_s1_1", "arm2_a1g0f_ipTM": "0.3100"}
            ])
            gb.write_tsv(w5_dir / "tmol_scored.tsv", [{
                "design_id": "w5a_gr_bb01_s1_1", "sc_python": "0.7100", "tmol_E_int_glyco": "-48.2000",
                "tmol_E_int_bare": "-14.0000", "delta_e_tmol": "-34.2000", "biotite_dSASA": "1550.0",
                "tmol_E_per_dSASA_x100": "-3.1097", "post_relax_stereo_ok": "1",
            }])

            out_tsv = w5_dir / "wave5_dryrun_master.tsv"
            rc = w5.cmd_wave5_report(
                argparse.Namespace(
                    out_dir=str(w5_dir), o1_tsv=str(w5_dir / "o1_a3g3f_scored.tsv"),
                    bare_tsv=str(w5_dir / "final_bare_scored.tsv"), a1g0f_tsv=str(w5_dir / "final_a1g0f_scored.tsv"),
                    relax_tsv=str(w5_dir / "tmol_scored.tsv"), out_tsv=str(out_tsv),
                )
            )
            self.assertEqual(rc, 0)
            row = gb.read_tsv(out_tsv)[0]
            self.assertEqual(row["delta_vs_bare"], "0.4400")
            self.assertEqual(row["delta_vs_a1g0f"], "0.3100")
            self.assertEqual(row["reglyco_max_block"], "0.4200")
            self.assertEqual(row["reglyco_min_block"], "0.1800")
            self.assertEqual(row["reglyco_median_mind"], "1.9000")
            self.assertEqual(row["sc_python"], "0.7100")
            self.assertEqual(row["branch_to_stem_ratio"], "1.750")

        # Runner structural hygiene: pd_watch + auto-uniprot-624 + hardened util/power/MD GPU guard; ZERO 0-rim/RFD3/Boltz/heavy AF3 sweeps
        sh = (DESIGN_DIR / "run_n624_glyco_wave5.sh").read_text(encoding="utf-8")
        self.assertIn("<DATA_ROOT>/tmp/pd_watch", sh)
        self.assertIn("--auto-uniprot-624 --site A:624", sh)
        self.assertIn("ALLOW_FOREIGN_MAX_UTIL", sh)
        self.assertIn("ALLOW_FOREIGN_MAX_POWER_W", sh)
        self.assertIn("gmx", sh)
        self.assertIn("arm2_a3g3f_5a_3to1.cif", sh)
        self.assertIn("arm2_a3g3f_5b_2to1.cif", sh)
        for banned in ("full_glycan_only", "rfd3", "boltz", "af3_decoy", "af3_o4_breadth", "af3_histag", "af3_hall"):
            self.assertNotIn(banned, sh.lower())


if __name__ == "__main__":
    unittest.main()
