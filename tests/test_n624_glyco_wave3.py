"""Pure-local unit tests for Wave 3 (N624-G01) arm2-native + bb05 motif-scaffolding pipeline."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
import tempfile
import unittest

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
w3 = _load("n624_glyco_wave3")

STAGED_CIF_DIR = pathlib.Path(
    "<HOME>/.gemini/antigravity-cli/brain/1984dc6c-fd9c-46ec-8ea1-ecf833fa187f/scratch/overnight_cifs"
)


def _write_minimal_mmcif(path: pathlib.Path, rows: list[tuple[str, str, int, str, str, str, tuple[float, float, float]]], conn_lines: list[str] | None = None) -> None:
    """Write a minimal valid mmCIF file with `_atom_site` and optional `_struct_conn`."""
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
            f"{x:.3f} {y:.3f} {z:.3f} 1.00 80.00 {rn} {ch} 1"
        )
    lines.append("#")
    if conn_lines:
        lines.extend(conn_lines)
        lines.append("#")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class TestN624GlycoWave3(unittest.TestCase):
    """Comprehensive pure-local tests for Wave 3 Arm 3A, Arm 3B, scoring, and reporting."""

    def test_arm3a_balanced_hotspots_and_gly_fallback(self) -> None:
        """Arm 3A selects ~1:1 Sushi4 rim (<=2 outermost sidechain atoms, GLY->CA) vs proximal C,D,E stem atoms."""
        synth_atoms: list[dict] = []
        # 7 rim residues (make 164 GLY to verify CA fallback, others have 3 sidechain atoms)
        for rid in w3.ARM3A_RIM_RES:
            ca = np.array([float(rid), 0.0, 0.0])
            synth_atoms.append({"chain": "A", "resnum": rid, "comp": "GLY" if rid == 164 else "TYR", "atom": "CA", "elem": "C", "xyz": ca})
            if rid != 164:
                synth_atoms.append({"chain": "A", "resnum": rid, "comp": "TYR", "atom": "CB", "elem": "C", "xyz": ca + [1.5, 0.0, 0.0]})
                synth_atoms.append({"chain": "A", "resnum": rid, "comp": "TYR", "atom": "CZ", "elem": "C", "xyz": ca + [4.0, 0.0, 0.0]})
                synth_atoms.append({"chain": "A", "resnum": rid, "comp": "TYR", "atom": "OH", "elem": "O", "xyz": ca + [5.4, 0.0, 0.0]})
        # Proximal stem sugars C, D, E
        for ch, names in (("C", ("O7", "N2", "O3", "O4", "O6")), ("D", ("O7", "N2", "O3", "O4", "O6")), ("E", ("O2", "O3", "O4"))):
            for k, an in enumerate(names):
                synth_atoms.append({"chain": ch, "resnum": 1, "comp": "NAG", "atom": an, "elem": an[0], "xyz": np.array([200.0, float(k), 0.0])})

        hs = w3.select_arm3a_balanced_hotspots(synth_atoms)
        self.assertEqual(hs["n_rim"], 13)  # 6*2 + 1 GLY CA
        self.assertEqual(hs["n_sugar"], 11)  # 4 + 4 + 3 (O4 excluded on C & D)
        self.assertIn(("A", 164, "CA"), hs["hot_rim"])
        self.assertIn(("A", 163, "OH"), hs["hot_rim"])
        self.assertIn(("A", 163, "CZ"), hs["hot_rim"])
        self.assertNotIn(("A", 163, "CB"), hs["hot_rim"])
        self.assertGreaterEqual(hs["ratio"], 0.9)
        self.assertLessEqual(hs["ratio"], 1.35)

        # Also validate on real staged arm2_a3g0f_model.cif if available locally
        real_arm2 = STAGED_CIF_DIR / "arm2_a3g0f_model.cif"
        if real_arm2.exists():
            hs_real = w3.select_arm3a_balanced_hotspots(real_arm2)
            self.assertEqual(hs_real["n_rim"], 13, hs_real)
            self.assertEqual(hs_real["n_sugar"], 11, hs_real)

    def test_graft_bb05_motif_and_rfd3_specs(self) -> None:
        """graft_bb05_motif_onto_arm2 aligns Sushi4 (<1 A), keeps 0 clashes on B25-66 & B26-43, and builds RFD3 dialect-2 specs."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            # 1) Self-contained synthetic arm2 (215 aa + C,D,E) & rotated bb05 (63 aa + B1-66 + holo C,D,E)
            arm2_rows = []
            # Create a non-collinear 3D helix-like trace for A1..215
            for r in range(1, 216):
                ang = r * 0.6
                xyz = (r * 1.5, 4.0 * np.cos(ang), 4.0 * np.sin(ang))
                comp = "ASN" if r == 189 else "ALA"
                arm2_rows.append(("ATOM", "A", r, comp, "CA", "C", xyz))
                if r == 189:
                    arm2_rows.append(("ATOM", "A", r, comp, "CB", "C", (xyz[0], xyz[1] + 1.5, xyz[2])))
                    arm2_rows.append(("ATOM", "A", r, comp, "ND2", "N", (xyz[0], xyz[1] + 3.0, xyz[2])))
            # Apo flopped glycan far away
            arm2_rows.append(("HETATM", "C", 1, "NAG", "C1", "C", (283.5, 8.0, 0.0)))
            arm2_rows.append(("HETATM", "D", 1, "NAG", "C1", "C", (283.5, 11.0, 0.0)))

            # Rotate bb05 Sushi4 + holo glycan + B1..66 by 90 deg around Z + translation
            R_syn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
            t_syn = np.array([10.0, -5.0, 3.0])
            bb05_rows = []
            for idx, r_arm2 in enumerate(range(139, 202), 1):
                ang = r_arm2 * 0.6
                xyz0 = np.array([r_arm2 * 1.5, 4.0 * np.cos(ang), 4.0 * np.sin(ang)])
                xyz1 = tuple(xyz0 @ R_syn + t_syn)
                comp = "ASN" if idx == 51 else "ALA"
                bb05_rows.append(("ATOM", "A", idx, comp, "CA", "C", xyz1))
                if idx == 51:
                    bb05_rows.append(("ATOM", "A", idx, comp, "CB", "C", tuple((xyz0 + [0.0, 1.5, 0.0]) @ R_syn + t_syn)))
                    bb05_rows.append(("ATOM", "A", idx, comp, "ND2", "N", tuple((xyz0 + [0.0, 3.0, 0.0]) @ R_syn + t_syn)))
            # Holo glycan positioned cleanly near A189:ND2
            a189_base = np.array([189 * 1.5, 4.0 * np.cos(189 * 0.6), 4.0 * np.sin(189 * 0.6)])
            bb05_rows.append(("HETATM", "C", 1, "NAG", "C1", "C", tuple((a189_base + [0.0, 4.4, 0.0]) @ R_syn + t_syn)))
            bb05_rows.append(("HETATM", "D", 1, "NAG", "C1", "C", tuple((a189_base + [0.0, 7.5, 0.0]) @ R_syn + t_syn)))
            # B1..24 clashing CTLD, B25..66 clash-free near holo glycan
            for b in range(1, 67):
                if b < 25:
                    b0 = np.array([b * 1.5, 4.0 * np.cos(b * 0.6), 4.0 * np.sin(b * 0.6)])  # clashes CTLD!
                else:
                    b0 = a189_base + np.array([(b - 35) * 1.5, 11.0, 6.0])  # clash-free!
                bb05_rows.append(("ATOM", "B", b, "GLU" if b == 26 else "THR", "CA", "C", tuple(b0 @ R_syn + t_syn)))

            arm2_cif = root / "arm2.cif"
            bb05_cif = root / "bb05.cif"
            _write_minimal_mmcif(arm2_cif, arm2_rows, conn_lines=["_struct_conn.id covale1"])
            _write_minimal_mmcif(bb05_cif, bb05_rows)

            out_c25 = root / "c25_66.cif"
            out_h26 = root / "h26_43.cif"
            meta = w3.graft_bb05_motif_onto_arm2(arm2_cif, bb05_cif, out_c25, out_h26)
            self.assertLess(meta["kabsch_rmsd_A"], 1e-3)
            self.assertEqual(meta["c25_66_clash_prot"], 0)
            self.assertEqual(meta["c25_66_clash_gly"], 0)
            self.assertEqual(meta["h26_43_clash_prot"], 0)
            self.assertEqual(meta["h26_43_clash_gly"], 0)
            self.assertEqual(meta["bb05_c25_66_len"], 42)
            self.assertEqual(meta["bb05_h26_43_len"], 18)
            self.assertIn("_struct_conn.id covale1", out_c25.read_text(encoding="utf-8"))

            # Verify RFD3 dialect-2 specs (strictly target A rim + stem C/D/E hotspots; zero B* hotspots)
            specs = w3.build_arm3b_rfd3_specs(out_c25, out_h26)
            self.assertEqual(specs["bb05_c25_66"]["dialect"], 2)
            self.assertEqual(specs["bb05_c25_66"]["contig"], "18-38,B1-42,/0,A1-215")
            self.assertEqual(specs["bb05_h26_43"]["contig"], "18-36,B1-18,18-36,/0,A1-215")
            self.assertEqual(specs["bb05_c25_66"]["ligand"], "C1,D1,E1,F1,G1,H1,I1,J1,K1")
            self.assertEqual(specs["bb05_c25_66"]["infer_ori_strategy"], "hotspots")
            hot_keys = set(specs["bb05_c25_66"]["select_hotspots"].keys())
            self.assertEqual(hot_keys, {"C1", "D1", "E1"} | {f"A{r}" for r in w3.ARM3A_RIM_RES})
            self.assertFalse(any(k.startswith("B") for k in hot_keys))

            def _assert_cif_chain_b_tables(cif_p: pathlib.Path, expected_b_len: int, expected_b_eid: int) -> None:
                txt = cif_p.read_text(encoding="utf-8")
                self.assertNotIn("_ma_", txt)
                self.assertNotIn("_pdbx_poly_seq_scheme.", txt)
                self.assertIn(f"{expected_b_eid} . polymer", txt)
                self.assertIn("_entity_poly.entity_id", txt)
                self.assertIn("1 A polypeptide(L)", txt)
                self.assertIn(f"{expected_b_eid} B polypeptide(L)", txt)
                self.assertIn(f"{expected_b_eid} B", txt)
                # Count _entity_poly_seq rows for Chain B entity
                b_seq_rows = [ln for ln in txt.splitlines() if ln.startswith(f"{expected_b_eid} n ")]
                self.assertEqual(len(b_seq_rows), expected_b_len)
                # Verify _atom_site Chain B uses expected_b_eid and auth_asym_id=B
                parsed_atoms = w3.parse_mmcif_heavy_atoms(cif_p)
                b_res = {a["resnum"] for a in parsed_atoms if a["chain"] == "B"}
                self.assertEqual(len(b_res), expected_b_len)
                # Verify Biotite CIF parser reads the file cleanly if installed
                try:
                    import biotite.structure.io.pdbx as pdbx

                    cf = pdbx.CIFFile.read(str(cif_p))
                    arr = pdbx.get_structure(cf, model=1)
                    self.assertIn("B", set(arr.chain_id.tolist()))
                except ImportError:
                    pass

            _assert_cif_chain_b_tables(out_c25, expected_b_len=42, expected_b_eid=4)
            _assert_cif_chain_b_tables(out_h26, expected_b_len=18, expected_b_eid=4)

            # 2) Also verify against the real staged arm2 + bb05 CIFs if present locally
            real_arm2 = STAGED_CIF_DIR / "arm2_a3g0f_model.cif"
            real_bb05 = STAGED_CIF_DIR / "b_a3g0f_stem_fuc_bb05_s2_2_p1_lmpnn2_p2_lmpnn2_model.cif"
            if real_arm2.exists() and real_bb05.exists():
                real_c25 = root / "real_c25.cif"
                real_h26 = root / "real_h26.cif"
                m_real = w3.graft_bb05_motif_onto_arm2(real_arm2, real_bb05, real_c25, real_h26)
                self.assertLess(m_real["kabsch_rmsd_A"], 1.0)
                self.assertEqual(m_real["c25_66_clash_prot"], 0)
                self.assertEqual(m_real["c25_66_clash_gly"], 0)
                self.assertEqual(m_real["h26_43_clash_prot"], 0)
                self.assertEqual(m_real["h26_43_clash_gly"], 0)
                self.assertEqual(m_real["holo_gly_clash_arm2"], 0)
                self.assertLess(abs(m_real["ca_cb_dist_A"] - 1.52), 0.15)
                self.assertLess(abs(m_real["nd2_c1_dist_A"] - 1.40), 0.20)
                _assert_cif_chain_b_tables(real_c25, expected_b_len=42, expected_b_eid=11)
                _assert_cif_chain_b_tables(real_h26, expected_b_len=18, expected_b_eid=11)

    def test_map_bb05_motif_positions_seq_and_ca_rmsd(self) -> None:
        """Dynamic motif mapper finds B26-43 via exact sequence match AND via 3D CA Kabsch when sequence is masked."""
        motif_seq = "DEKLQRSIVAFYWTMGHN"  # synthetic 18-aa test motif
        t = np.arange(18, dtype=np.float64)
        motif_ca = np.stack([1.5 * t, 2.3 * np.cos(t * 1.7), 2.3 * np.sin(t * 1.7)], axis=1)

        # Embed motif at 1-based positions 23..40 inside an 80-aa chain (with rigid rotation)
        n_tot = 80
        full_t = np.arange(n_tot, dtype=np.float64)
        gen_ca = np.stack([3.8 * full_t, np.zeros(n_tot), np.zeros(n_tot)], axis=1)
        R_rot = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        gen_ca[22:40] = motif_ca @ R_rot + np.array([50.0, 10.0, -5.0])

        gen_seq_exact = ("K" * 22) + motif_seq + ("E" * 40)
        res_seq = w3.map_bb05_motif_positions(gen_ca, gen_seq_exact, motif_ca, motif_seq)
        self.assertTrue(res_seq["found"])
        self.assertEqual(res_seq["match_mode"], "seq")
        self.assertEqual(res_seq["start_1based"], 23)
        self.assertEqual(res_seq["end_1based"], 40)
        self.assertEqual(res_seq["fixed_res_1based"], list(range(23, 41)))
        self.assertLess(res_seq["rmsd_A"], 1e-4)

        # Masked sequence -> falls back cleanly to 3D sliding-window CA Kabsch
        res_ca = w3.map_bb05_motif_positions(gen_ca, "A" * n_tot, motif_ca, motif_seq)
        self.assertTrue(res_ca["found"])
        self.assertEqual(res_ca["match_mode"], "ca_rmsd")
        self.assertEqual(res_ca["fixed_res_1based"], list(range(23, 41)))
        self.assertLess(res_ca["rmsd_A"], 1e-4)

        # Verify restore_motif_identities_in_pdb restores exact target aa3 onto poly-ALA masked Chain B
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            src_pdb = root / "masked.pdb"
            dst_pdb = root / "restored.pdb"
            pdb_lines = []
            serial = 0
            for r in range(1, n_tot + 1):
                for an, el in (("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O"), ("CB", "C"), ("CG", "C")):
                    serial += 1
                    pdb_lines.append(
                        f"ATOM  {serial:5d}  {an:<3s} ALA B{r:4d}    {r*1.5:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 50.00           {el}  "
                    )
            pdb_lines.append("END")
            src_pdb.write_text("\n".join(pdb_lines) + "\n", encoding="utf-8")

            w3.restore_motif_identities_in_pdb(
                src_pdb, dst_pdb, fixed_res_1based=res_ca["fixed_res_1based"], motif_seq=motif_seq
            )
            res_atoms: dict[int, tuple[str, set[str]]] = {}
            for ln in dst_pdb.read_text(encoding="utf-8").splitlines():
                if ln.startswith("ATOM  "):
                    rn = int(ln[22:26].strip())
                    rn_aa = ln[17:20].strip()
                    an = ln[12:16].strip()
                    if rn not in res_atoms:
                        res_atoms[rn] = (rn_aa, set())
                    res_atoms[rn][1].add(an)
            restored_seq = "".join(w3.AA3_TO_1[res_atoms[r][0]] for r in res_ca["fixed_res_1based"])
            self.assertEqual(restored_seq, motif_seq)
            # Non-motif residues stay untouched (ALA)
            self.assertEqual(res_atoms[1][0], "ALA")
            # GLY inside motif drops CB & CG; non-GLY mutated residue drops stale CG and keeps N/CA/C/O/CB
            gly_pos = res_ca["fixed_res_1based"][motif_seq.index("G")]
            self.assertEqual(res_atoms[gly_pos][1], {"N", "CA", "C", "O"})
            asp_pos = res_ca["fixed_res_1based"][motif_seq.index("D")]
            self.assertEqual(res_atoms[asp_pos][1], {"N", "CA", "C", "O", "CB"})

    def test_arm2_n189_json_sushi4_sliced_scoring_and_wave3_report(self) -> None:
        """Verify arm2 O2 JSON uses n_pos=189, Sushi4-sliced scoring separates neck/CTLD, and wave3_report checks exit gate."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            run = root / "run"
            (run / "targets").mkdir(parents=True)
            arm2_seq = ("E" * 188) + "N" + ("K" * 26)
            (run / "targets" / "arm2_436_650.fasta").write_text(f">arm2\n{arm2_seq}\n", encoding="utf-8")

            # Build synthetic 215-aa arm2 + binder B + glycan C AF3 output dir
            o1_dir = root / "af3_o1_out"
            d_dir = o1_dir / "w3a_bb01_s1_1"
            d_dir.mkdir(parents=True)
            sum_p = d_dir / "w3a_bb01_s1_1_summary_confidences.json"
            conf_p = d_dir / "w3a_bb01_s1_1_confidences.json"
            cif_p = d_dir / "w3a_bb01_s1_1_model.cif"
            sum_p.write_text(
                json.dumps({"chain_iptm": [0.7, 0.56, 0.9], "chain_pair_iptm": [[0.8, 0.52, 0.9], [0.52, 0.85, 0.60]]}),
                encoding="utf-8",
            )
            # Small PAE matrix: 4 target tokens (A), 3 binder tokens (B), 2 glycan tokens (C)
            n_tok = 9
            pae = [[0.5 for _ in range(n_tok)] for _ in range(n_tok)]
            conf_p.write_text(
                json.dumps({"token_chain_ids": ["A"] * 4 + ["B"] * 3 + ["C"] * 2, "pae": pae}),
                encoding="utf-8",
            )
            # Atoms: CTLD res 50 near B, Neck res 135 near B, Sushi4 res 188 near B, Glycan C near B
            rows = []
            for r in range(1, 216):
                if r == 50:
                    xyz = (0.0, 0.0, 0.0)
                elif r == 135:
                    xyz = (0.0, 3.0, 0.0)
                elif r == 188:
                    xyz = (0.0, 6.0, 0.0)
                else:
                    xyz = (500.0 + r * 2.0, 0.0, 0.0)
                rows.append(("ATOM", "A", r, "ASN" if r == 189 else "ALA", "CA", "C", xyz))
            rows.append(("ATOM", "B", 1, "GLN", "CA", "C", (0.0, 3.2, 3.0)))  # <=4.5 A to CTLD(50), Neck(135), S4(188)
            rows.append(("HETATM", "C", 1, "NAG", "O7", "O", (0.0, 3.2, 6.0)))  # <=3.5 A to B:1
            _write_minimal_mmcif(cif_p, rows)

            sc = w3.score_arm2_complex(sum_p, conf_p, cif_p, bare=False)
            self.assertAlmostEqual(sc["arm2_glyco_ipTM"], 0.56)
            self.assertGreater(sc["glyco_ipSAE_total"], 0.5)
            self.assertEqual(sc["sushi4_rim_residues"], 1)   # ONLY Sushi4 res 188 counted, not CTLD/Neck!
            self.assertEqual(sc["arm2_neck_contacts"], 1)
            self.assertEqual(sc["arm2_ctld_contacts"], 1)
            self.assertEqual(sc["glycan_contacts_45"], 1)

            sc_bare = w3.score_arm2_complex(sum_p, conf_p, cif_p, bare=True)
            self.assertAlmostEqual(sc_bare["arm2_bare_ipTM"], 0.56)
            self.assertGreater(sc_bare["arm2_bare_ipSAE"], 0.5)

            # Verify wave3_prep_o2 enforces >= min_per_arm & writes bare arm2 JSON (215 aa)
            o1_tsv = root / "o1.tsv"
            o2_sel_tsv = root / "o2_sel.tsv"
            o2_in = root / "o2_in"
            gb.write_tsv(
                o1_tsv,
                [
                    {
                        "design_id": "w3a_bb01_s1_1", "arm": "arm3a_rfd4_beam", "sequence": "M" + "KELQ" * 16,
                        "arm2_glyco_ipTM": "0.5600", "glyco_ipSAE_total": "0.5200", "glycan_contacts_45": "12",
                    },
                    {
                        "design_id": "w3b_c25_bb01_mfix_1", "arm": "arm3b_motif", "sequence": "M" + "DELK" * 16,
                        "arm2_glyco_ipTM": "0.4800", "glyco_ipSAE_total": "0.3500", "glycan_contacts_45": "8",
                    },
                ],
            )
            rc_o2 = w3.main([
                "wave3_prep_o2", "--run", str(run), "--o1-tsv", str(o1_tsv),
                "--o2-in-dir", str(o2_in), "--out-tsv", str(o2_sel_tsv),
                "--total-k", "16", "--min-per-arm", "6", "--msa-json", str(root / "no_msa.json"),
            ])
            self.assertEqual(rc_o2, 0)
            j_o2 = json.loads((o2_in / "w3a_bb01_s1_1_bare.json").read_text(encoding="utf-8"))
            self.assertEqual(len(j_o2["sequences"][0]["protein"]["sequence"]), 215)
            self.assertEqual(j_o2["sequences"][0]["protein"]["sequence"][188], "N")

            # Verify wave3_report merges O1 + O2 + tmol + decoys + Overath columns & dryrun_gate_pass
            o2_tsv = root / "o2.tsv"
            rel_tsv = root / "rel.tsv"
            master_tsv = root / "wave3_master.tsv"
            # Add a 3rd design that meets every arm2 metric EXCEPT untested decoy_n523 -> MUST fail dryrun_gate_pass!
            o1_rows_3 = gb.read_tsv(o1_tsv) + [{
                "design_id": "w3a_bb02_no_decoy", "arm": "arm3a_rfd4_beam", "sequence": "M" + "RELQ" * 16,
                "arm2_glyco_ipTM": "0.6200", "glyco_ipSAE_total": "0.5500", "glycan_contacts_45": "14",
            }]
            gb.write_tsv(o1_tsv, o1_rows_3)
            gb.write_tsv(
                o2_tsv,
                [
                    {"design_id": "w3a_bb01_s1_1", "arm2_bare_ipTM": "0.2000", "arm2_bare_ipSAE": "0.0200"},
                    {"design_id": "w3b_c25_bb01_mfix_1", "arm2_bare_ipTM": "0.4000", "arm2_bare_ipSAE": "0.3000"},
                    {"design_id": "w3a_bb02_no_decoy", "arm2_bare_ipTM": "0.1800", "arm2_bare_ipSAE": "0.0100"},
                ],
            )
            gb.write_tsv(
                rel_tsv,
                [{
                    "design_id": "w3a_bb01_s1_1", "sc_python": "0.6900", "tmol_E_int_glyco": "-52.0",
                    "tmol_E_int_bare": "-22.0", "delta_e_tmol": "-30.0", "biotite_dSASA": "1300.0",
                    "tmol_E_per_dSASA_x100": "-4.0000", "post_relax_stereo_ok": "1",
                }],
            )
            dec_dir = root / "af3_decoy_out" / "w3a_bb01_s1_1_decoy_n523"
            dec_dir.mkdir(parents=True)
            (dec_dir / "w3a_bb01_s1_1_decoy_n523_summary_confidences.json").write_text(
                json.dumps({"chain_iptm": [0.7, 0.14, 0.9], "chain_pair_iptm": [[0.8, 0.14, 0.9], [0.14, 0.8, 0.14]]}),
                encoding="utf-8",
            )
            (dec_dir / "w3a_bb01_s1_1_decoy_n523_confidences.json").write_text("{}", encoding="utf-8")
            (dec_dir / "w3a_bb01_s1_1_decoy_n523_model.cif").write_text("", encoding="utf-8")

            rc_rep = w3.main([
                "wave3_report", "--out-dir", str(root), "--o1-tsv", str(o1_tsv),
                "--o2-tsv", str(o2_tsv), "--relax-tsv", str(rel_tsv),
                "--o1-dir", str(o1_dir), "--out-tsv", str(master_tsv),
            ])
            self.assertEqual(rc_rep, 0)
            mrows = gb.read_tsv(master_tsv)
            self.assertEqual(len(mrows), 3)
            by_id = {r["design_id"]: r for r in mrows}
            top = mrows[0]
            self.assertEqual(top["design_id"], "w3a_bb01_s1_1")
            self.assertAlmostEqual(float(top["arm2_delta_ipTM"]), 0.36)
            self.assertEqual(int(top["dryrun_gate_pass"]), 1)
            self.assertAlmostEqual(float(top["sc_python"]), 0.69)
            self.assertAlmostEqual(float(top["tmol_E_per_dSASA_x100"]), -4.0)
            self.assertAlmostEqual(float(top["decoy_n523_iptm"]), 0.14)
            # Untested N523 decoy MUST NOT pass dryrun_gate_pass!
            self.assertEqual(by_id["w3a_bb02_no_decoy"]["decoy_n523_iptm"], "")
            self.assertEqual(int(by_id["w3a_bb02_no_decoy"]["dryrun_gate_pass"]), 0)
            # Low delta_ipTM fails dryrun_gate_pass
            self.assertEqual(int(by_id["w3b_c25_bb01_mfix_1"]["dryrun_gate_pass"]), 0)


if __name__ == "__main__":
    unittest.main()
