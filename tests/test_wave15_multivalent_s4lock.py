"""CPU-only unit tests for Wave 15 Tracks 15-A/B1/B2/C1/C2, W11-59, smart AF3 sharding, and N523 full994 clash check."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
GLYCO_SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
for _p in (str(HALL_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import polar_energy, predictor, scoring, structure  # noqa: E402
from af3_hall.predictor import AF3Prediction  # noqa: E402
import colab_af3h_worker as af3w  # noqa: E402
import run_wave15_af3h_multigal as w15c2  # noqa: E402
import run_wave15_multivalent_s4lock as w15  # noqa: E402


def _build_synthetic_n624_or_n523_pdb(
    path: Path,
    *,
    broken_glycan: bool = False,
    w11_59_engaged: bool = True,
    with_core_fuc_hit: bool = False,
    include_stem_tree: bool = False,
) -> None:
    """Create minimal PDB complex (`A` target, `B` binder, `E/G/L/M` sugars) for W11-58 & W11-59 unit tests."""
    lines: list[str] = [
        # Target Chain A Asn51
        "ATOM      1  CA  ASN A  51       0.000   0.000   0.000  1.00  0.00           C",
        "ATOM      2  ND2 ASN A  51       1.000   0.000   0.000  1.00  0.00           N",
        # Binder Chain B residue 1 (TRP for CH-pi to GAL L) + polar Asn/Asp H-bonding GAL L O4
        "ATOM      3  CA  TRP B   1      12.000   0.000   3.800  1.00  0.00           C",
    ]
    if w11_59_engaged:
        # Trp indole ring parallel to GAL L ring ~3.6 A above z=0
        lines.extend(
            [
                "ATOM      4  CG  TRP B   1      11.500   0.000   3.600  1.00  0.00           C",
                "ATOM      5  CD1 TRP B   1      12.800   0.000   3.600  1.00  0.00           C",
                "ATOM      6  NE1 TRP B   1      13.200   1.200   3.600  1.00  0.00           N",
                "ATOM      7  CE2 TRP B   1      12.000   1.800   3.600  1.00  0.00           C",
                "ATOM      8  CZ2 TRP B   1      11.400   3.100   3.600  1.00  0.00           C",
                "ATOM      9  CH2 TRP B   1      10.000   3.100   3.600  1.00  0.00           C",
                "ATOM     10  CZ3 TRP B   1       9.400   1.800   3.600  1.00  0.00           C",
                "ATOM     11  CE3 TRP B   1      10.100   0.600   3.600  1.00  0.00           C",
                "ATOM     12  CD2 TRP B   1      11.400   0.600   3.600  1.00  0.00           C",
                # Two directional polar N/O contacts <= 3.2 A to GAL L O4 (14.2, 0.0, 0.0)
                "ATOM     13  CA  ASP B   2      17.000   0.000   0.000  1.00  0.00           C",
                "ATOM     14  OD1 ASP B   2      16.900   0.000   0.000  1.00  0.00           O",
                "ATOM     15  OD2 ASP B   2      14.200   2.700   0.000  1.00  0.00           O",
            ]
        )
    else:
        lines.append("ATOM      4  CA  ALA B   2      35.000  35.000  35.000  1.00  0.00           C")

    if with_core_fuc_hit:
        lines.append("ATOM     16  CA  SER B   3       5.500  -3.500   0.000  1.00  0.00           C")

    # Root NAG E C1 (1.45 A from A:51 ND2 unless broken -> 5.00 A)
    e_x = 6.000 if broken_glycan else 2.450
    lines.extend(
        [
            f"HETATM   20  C1  NAG E   1       {e_x:.3f}   0.000   0.000  1.00  0.00           C",
            f"HETATM   21  C2  NAG E   1       {e_x + 1.4:.3f}   1.000   0.000  1.00  0.00           C",
            f"HETATM   22  C3  NAG E   1       {e_x + 2.8:.3f}   0.000   0.000  1.00  0.00           C",
            f"HETATM   23  C4  NAG E   1       {e_x + 2.8:.3f}  -1.400   0.000  1.00  0.00           C",
            f"HETATM   24  C5  NAG E   1       {e_x + 1.4:.3f}  -2.200   0.000  1.00  0.00           C",
            f"HETATM   25  O5  NAG E   1       {e_x + 0.2:.3f}  -1.400   0.000  1.00  0.00           O",
            f"HETATM   26  O4  NAG E   1       {e_x + 4.1:.3f}  -1.400   0.000  1.00  0.00           O",
            f"HETATM   27  O6  NAG E   1       {e_x + 1.5:.3f}  -3.500   0.000  1.00  0.00           O",
            # Core FUC G
            f"HETATM   28  C1  FUC G   1       {e_x + 2.8:.3f}  -3.500   0.000  1.00  0.00           C",
            f"HETATM   29  O5  FUC G   1       {e_x + 3.8:.3f}  -4.400   0.000  1.00  0.00           O",
            # GAL L pyranose ring around (12.0, 0.5, 0.0) with O4 at (14.2, 0.0, 0.0)
            "HETATM   30  C1  GAL L   1      10.600   0.000   0.000  1.00  0.00           C",
            "HETATM   31  C2  GAL L   1      11.300   1.200   0.000  1.00  0.00           C",
            "HETATM   32  C3  GAL L   1      12.700   1.200   0.000  1.00  0.00           C",
            "HETATM   33  C4  GAL L   1      13.400   0.000   0.000  1.00  0.00           C",
            "HETATM   34  C5  GAL L   1      12.700  -1.200   0.000  1.00  0.00           C",
            "HETATM   35  O5  GAL L   1      11.300  -1.200   0.000  1.00  0.00           O",
            "HETATM   36  O4  GAL L   1      14.200   0.000   0.000  1.00  0.00           O",
        ]
    )
    if include_stem_tree:
        lines.extend(
            [
                "HETATM   37  C1  NAG F   1       7.200  -1.400  -1.000  1.00  0.00           C",
                "HETATM   38  O4  NAG F   1       7.200  -2.600  -2.000  1.00  0.00           O",
                "HETATM   39  C1  BMA H   1       7.800  -3.500  -2.000  1.00  0.00           C",
                "HETATM   40  O3  BMA H   1       8.500  -4.500  -2.000  1.00  0.00           O",
                "HETATM   41  C1  MAN P   1       9.800  -4.500  -2.000  1.00  0.00           C",
                "HETATM   42  O2  MAN P   1       9.800  -3.100  -2.000  1.00  0.00           O",
                "HETATM   43  C1  NAG I   1       9.800  -1.800  -1.800  1.00  0.00           C",
                "HETATM   44  O4  NAG I   1      10.000  -0.900  -1.000  1.00  0.00           O",
            ]
        )
    lines.append("END")
    if path.suffix.lower() in (".cif", ".mmcif"):
        cif_lines = [
            "data_synthetic",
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
            "_atom_site.occupancy",
            "_atom_site.B_iso_or_equiv",
            "_atom_site.auth_seq_id",
            "_atom_site.auth_asym_id",
            "_atom_site.pdbx_PDB_model_num",
        ]
        atom_id = 0
        for ln in lines:
            if not (ln.startswith("ATOM  ") or ln.startswith("HETATM")):
                continue
            atom_id += 1
            grp = ln[0:6].strip()
            aname = ln[12:16].strip()
            rname = ln[17:20].strip()
            chain = ln[21].strip()
            seq = ln[22:26].strip()
            x = ln[30:38].strip()
            y = ln[38:46].strip()
            z = ln[46:54].strip()
            elem = ln[76:78].strip() or aname[0]
            cif_lines.append(
                f"{grp} {atom_id} {elem} {aname} {rname} {chain} {seq} {x} {y} {z} 1.00 0.00 {seq} {chain} 1"
            )
        cif_lines.append("#")
        path.write_text("\n".join(cif_lines) + "\n", encoding="utf-8")
        return
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_zero_rfd3_across_wave15_scripts() -> None:
    import ast

    for script_p in (
        GLYCO_SCRIPTS_DIR / "run_wave15_multivalent_s4lock.py",
        GLYCO_SCRIPTS_DIR / "run_wave15_af3h_multigal.py",
    ):
        txt = script_p.read_text(encoding="utf-8")
        tree = ast.parse(txt)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and "rfd3" in node.id.lower():
                raise AssertionError(f"Banned RFD3 symbol in {script_p.name}: {node.id}")
            if isinstance(node, ast.Attribute) and "rfd3" in node.attr.lower():
                raise AssertionError(f"Banned RFD3 attribute in {script_p.name}: {node.attr}")
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod_txt = getattr(node, "module", "") or ""
                if "rfd3" in mod_txt.lower() or any("rfd3" in a.name.lower() for a in node.names):
                    raise AssertionError(f"Banned RFD3 import in {script_p.name}: {mod_txt}")


def test_track15a_22_and_track15b1_15_hygiene_delta113_and_block_diagonal_msa() -> None:
    c15a = w15.build_track15a_candidates()
    assert len(c15a) == 22
    c15b1 = w15.build_track15b1_candidates()
    assert len(c15b1) == 15

    # Track 15-A invariants: 490-530 aa, 0 Cys, 0 de novo Pro, 0 sequons, Δ113-117 ONLY on CRD #3
    for cand in c15a:
        assert 490 <= cand["length"] <= 530, f"{cand['cand_id']} len={cand['length']}"
        assert cand["hygiene"]["n_cys"] == 0
        assert cand["hygiene"]["n_pro_de_novo"] == 0
        assert cand["hygiene"]["n_sequons"] == 0
        assert cand["hygiene"]["hygiene_ok"] is True
        assert cand["msa_homolog_rows"] >= 300
        assert len(cand["rep2_div_muts"]) >= 6 and len(cand["rep3_div_muts"]) >= 6

        rep_segs = [s for s in cand["segments_summary"] if s["kind"] == "gal3_repeat"]
        assert len(rep_segs) == 3
        trimmed_flags = {s["repeat_tag"]: s["trimmed_delta_113_117"] for s in rep_segs}
        assert trimmed_flags == {"rep1": False, "rep2": False, "rep3": True}

        # Block-diagonal MSA invariant: rows in rep1 block are all '-' in rep2 & rep3 columns!
        bc = cand["binder_chains"][0]
        entries = predictor.parse_a3m(bc["unpairedMsa"])
        assert len(entries[0][1]) == cand["length"]
        stats = {s["repeat_tag"]: s for s in cand["msa_block_stats"]}
        r1_off, r1_len = stats["rep1"]["offset"], stats["rep1"]["len"]
        r2_off, r2_len = stats["rep2"]["offset"], stats["rep2"]["len"]
        rep1_rows = [row for hdr, row in entries[1:] if hdr.startswith(">rep_rep1_")]
        assert len(rep1_rows) >= 100
        assert all(set(r[r2_off : r2_off + r2_len]) == {"-"} for r in rep1_rows[:10])
        assert any(set(r[r1_off : r1_off + r1_len]) != {"-"} for r in rep1_rows[:10])

    # Track 15-B1 invariants: 0-clash 099 3-tier ladder fused via 4-8 aa linkers
    tiers_seen = {c["anchor_099_n_muts"] for c in c15b1}
    assert tiers_seen == {2, 4, 6}
    assert any(c["anchor_attach_mode"] == "nterm_b" for c in c15b1)
    assert any(c["anchor_attach_mode"] == "cterm_b" for c in c15b1)
    for cand in c15b1:
        assert cand["hygiene"]["n_cys"] == 0
        assert cand["hygiene"]["n_pro_de_novo"] == 0
        assert cand["hygiene"]["n_sequons"] == 0


def test_rfd4_atomworks_scripts_polar_mpnn_and_15c1_chimeric_assembly(tmp_path: Path) -> None:
    raw_cif = tmp_path / "mock_raw.cif"
    raw_cif.write_text("data_mock\n#\n", encoding="utf-8")

    # 1) Track 15-B2 AtomWorks script: new Chain Q 65-75 aa, Chain A Sushi 4 hotspots only, 0 ligand hotspots
    aw_15b2 = w15.build_wave15_rfd4_atomworks_script(
        raw_cif=raw_cif,
        out_annotated_cif=tmp_path / "ann_15b2.cif",
        hotspots_chain_a=w15.TRACK15B2_SUSHI4_HOTSPOTS,
        expandable_spec={"new_chain": True, "new_chain_id": "Q", "seg_min": 65, "seg_max": 75},
    )
    assert "new_chain=True" in aw_15b2 and "new_chain_id=str(exp[\"new_chain_id\"])" in aw_15b2
    assert "assert not bool((hot_mask & aa.is_ligand).any())" in aw_15b2
    expected_aw_hots = [r - 409 for r in w15.TRACK15B2_SUSHI4_HOTSPOTS]
    assert str(expected_aw_hots) in aw_15b2
    with pytest.raises(ValueError, match="Hotspots MUST lie on Factor C Chain A"):
        w15.build_wave15_rfd4_atomworks_script(
            raw_cif=raw_cif,
            out_annotated_cif=tmp_path / "bad.cif",
            hotspots_chain_a=(12,),
            expandable_spec={"new_chain": True, "new_chain_id": "Q", "seg_min": 65, "seg_max": 75},
        )

    # 2) Polar LigandMPNN (-2.0 W,F,Y,I,L,M + --omit_AA CP + frozen pocket/core; surface-exposed <=5.5 A only)
    bb_pdb = tmp_path / "bb_15c1.pdb"
    lines = [
        f"ATOM  {589 + idx:5d}  CA  ALA A{580 + idx:4d}    {0.000:8.3f}{idx * 12.0:8.3f}   0.000  1.00  0.00           C"
        for idx in range(15)
    ]
    # Chain B: frozen 1..53 far, designed 54..68 surface-exposed near A (4.5 A, spaced 12 A apart -> 0 CB neighbors), 69..83 far, frozen 84..164 far
    serial = 20
    for rid in range(1, 165):
        if 54 <= rid <= 68:
            idx = rid - 54
            x, y = 4.5, idx * 12.0
        else:
            x, y = 40.0, (rid - 1) * 12.0
        lines.append(f"ATOM  {serial:5d}  CA  ALA B{rid:4d}    {x:8.3f}{y:8.3f}   0.000  1.00  0.00           C")
        serial += 1
    lines.append("END")
    bb_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")

    bias_json = tmp_path / "polar_bias.json"
    mp_meta = w15.build_polar_interface_mpnn_inputs(
        bb_pdb,
        design_chain="B",
        frozen_n_prefix=53,
        frozen_c_suffix=81,
        interface_dist_A=5.5,
        out_bias_json=bias_json,
    )
    assert mp_meta["n_fixed_res"] == 134
    assert mp_meta["n_designed_res"] == 30
    assert mp_meta["n_interface_biased_res"] == 15
    bias_d = json.loads(bias_json.read_text(encoding="utf-8"))
    for res_tok, aa_b in bias_d.items():
        assert res_tok.startswith("B")
        for hyd in ("W", "F", "Y", "I", "L", "M"):
            assert aa_b[hyd] == -2.0
    mp_cmd = w15.build_polar_ligandmpnn_cmd(
        pdb_path=bb_pdb,
        out_dir=tmp_path / "mpnn_out",
        design_chain="B",
        bias_json_path=bias_json,
        fixed_residues_str=mp_meta["fixed_residues_str"],
    )
    assert mp_cmd[mp_cmd.index("--omit_AA") + 1] == "CP"
    assert "--bias_AA_per_residue" in mp_cmd and "--fixed_residues" in mp_cmd

    # 3) Track 15-C1 single-chain chimeric assembly: BOTH N174A & R144S across BOTH 15c1_loop54_57 & 15c1_cterm_foot!
    from af3_hall import predictor as _pred_mod

    foot_seq = "EKEQKRDQSKETEQKRSQEDKEQKRDSKEQ"
    b_loop_seed104 = list(w15.GAL3C_C173S_SEQ[:53] + foot_seq + w15.GAL3C_C173S_SEQ[57:])
    b_loop_seed104[61 + 26] = "A"  # DEFAULT_SEED104_CIF baseline has N174A ('A') + WT R144 ('R')
    b_loop_str = "".join(b_loop_seed104)

    b_cterm_seed104 = list(w15.GAL3C_C173S_SEQ + foot_seq)
    b_cterm_seed104[61] = "A"
    b_cterm_str = "".join(b_cterm_seed104)

    for r_tag, seq_in, fn, fc, exp_r144, exp_n174 in (
        ("loop54_57", b_loop_str, 53, 81, 31, len(b_loop_str) - 138 + 61),
        ("cterm_foot", b_cterm_str, 138, 0, 31, 61),
    ):
        assert seq_in[exp_r144] == "R" and seq_in[exp_n174] == "A"
        for tier in ("N174A", "R144S"):
            c_15c1 = w15.assemble_track15c1_trivalent(
                cand_id=f"w15_15c1_{r_tag}_{tier.lower()}",
                chain_b_seq=seq_in,
                frozen_n_prefix=fn,
                frozen_c_suffix=fc,
                gal3_mutant=tier,
            )
            assert c_15c1["topology"] == "hub_cd_db"
            assert c_15c1["hygiene"]["n_cys"] == 0 and c_15c1["hygiene"]["n_pro_de_novo"] == 0
            assert c_15c1["hygiene"]["n_sequons"] == 0
            assert c_15c1["foot_len_aa"] == 30
            full_seq = c_15c1["binder_chains"][0]["sequence"]
            pos_cur = 0
            seg_slices: dict[str, str] = {}
            seg_offsets: dict[str, int] = {}
            for s_sum in c_15c1["segments_summary"]:
                s_tag = str(s_sum.get("repeat_tag") or s_sum.get("kind"))
                s_len = int(s_sum["len"])
                seg_offsets[s_tag] = pos_cur
                seg_slices[s_tag] = full_seq[pos_cur : pos_cur + s_len]
                pos_cur += s_len
            rep1_seq = seg_slices["rep1_asym_foot"]
            rep1_off = seg_offsets["rep1_asym_foot"]
            msa_rows = _pred_mod.parse_a3m(c_15c1["binder_chains"][0]["unpairedMsa"])
            homolog_rows = [r for _, r in msa_rows[1:] if len(r) == len(full_seq)]
            assert len(homolog_rows) >= 100
            if tier == "R144S":
                assert rep1_seq[exp_r144] == "S" and rep1_seq[exp_n174] == "N"
                assert all(hr[rep1_off + exp_r144] == "-" for hr in homolog_rows)
                assert any(hr[rep1_off + exp_n174] != "-" for hr in homolog_rows)
                # Repeat #2 & #3 must also carry R144S (never N174A)
                rep2_seg = seg_slices["rep2"]
                rep3_seg = seg_slices["rep3"]
                assert rep2_seg[31] == "S" and rep2_seg[61] == "N"
                assert rep3_seg[31 - 5] == "S" and rep3_seg[61 - 5] == "N"
            else:
                assert rep1_seq[exp_r144] == "R" and rep1_seq[exp_n174] == "A"
                assert all(hr[rep1_off + exp_n174] == "-" for hr in homolog_rows)
                assert any(hr[rep1_off + exp_r144] != "-" for hr in homolog_rows)

            # Also verify orthogonal CC-Tri-ABC heterotrimer assembly (Subunit #1 foot + unmodified Subunits #2-#3 Gal-3 arms)
            c_15c1_abc = w15.assemble_track15c1_cctri_abc(
                cand_id=f"w15_15c1_{r_tag}_{tier.lower()}_cctriabc",
                chain_b_seq=seq_in,
                frozen_n_prefix=fn,
                frozen_c_suffix=fc,
                gal3_mutant=tier,
            )
            assert c_15c1_abc["topology"] == "cc_tri_abc"
            assert c_15c1_abc["hygiene"]["n_cys"] == 0 and c_15c1_abc["hygiene"]["n_pro_de_novo"] == 0
            assert c_15c1_abc["hygiene"]["n_sequons"] == 0
            assert [bc["chain_id"] for bc in c_15c1_abc["binder_chains"]] == ["B", "C", "D"]
            seq_b_abc = c_15c1_abc["binder_chains"][0]["sequence"]
            seq_c_abc = c_15c1_abc["binder_chains"][1]["sequence"]
            seq_d_abc = c_15c1_abc["binder_chains"][2]["sequence"]
            assert seq_b_abc.startswith(rep1_seq) and seq_b_abc.endswith(w15.CC_TRI_ABC_SEQS["A"])
            assert seq_c_abc.endswith(w15.CC_TRI_ABC_HINGE + w15.CC_TRI_ABC_SEQS["B"])
            assert seq_d_abc.endswith(w15.CC_TRI_ABC_HINGE + w15.CC_TRI_ABC_SEQS["C"])
            assert len(seq_c_abc) == 138 + len(w15.CC_TRI_ABC_HINGE) + len(w15.CC_TRI_ABC_SEQS["B"])
            assert len(seq_d_abc) == 138 + len(w15.CC_TRI_ABC_HINGE) + len(w15.CC_TRI_ABC_SEQS["C"])

    # Also verify Track 15-B2 assemblies: single-chain hub_cd_db + 3-chain CC-Tri-ABC
    s4_clean_unit = "EKEQKRSQEDKEQKRDSKEQERKSDEKQKEQRSKED"
    c_15b2_hub = w15.assemble_track15b2_quadrivalent(
        cand_id="w15_15b2_test_hub",
        s4_miniprotein_seq=s4_clean_unit,
        gal3_mutant="N174A",
    )
    assert c_15b2_hub["topology"] == "hub_cd_db"
    assert c_15b2_hub["hygiene"]["n_cys"] == 0 and c_15b2_hub["hygiene"]["n_pro_de_novo"] == 0
    assert c_15b2_hub["hygiene"]["n_sequons"] == 0
    assert c_15b2_hub["binder_chains"][0]["sequence"].endswith(s4_clean_unit)

    c_15b2_abc = w15.assemble_track15b2_cctri_abc(
        cand_id="w15_15b2_test_abc",
        s4_miniprotein_seq=s4_clean_unit,
        gal3_mutant="N174A",
    )
    assert c_15b2_abc["topology"] == "cc_tri_abc"
    assert [bc["chain_id"] for bc in c_15b2_abc["binder_chains"]] == ["B", "C", "D"]
    assert c_15b2_abc["hygiene"]["n_cys"] == 0 and c_15b2_abc["hygiene"]["n_pro_de_novo"] == 0
    assert c_15b2_abc["hygiene"]["n_sequons"] == 0
    assert c_15b2_abc["binder_chains"][0]["sequence"].startswith(s4_clean_unit)


def test_w11_59_per_gal_scoring_core_fuc_penalty_and_broken_bond_reject(tmp_path: Path) -> None:
    good_pdb = tmp_path / "w11_59_good.pdb"
    bad_fuc_pdb = tmp_path / "w11_59_corefuc.pdb"
    torn_pdb = tmp_path / "w11_59_torn.pdb"
    _build_synthetic_n624_or_n523_pdb(good_pdb, broken_glycan=False, w11_59_engaged=True, with_core_fuc_hit=False)
    _build_synthetic_n624_or_n523_pdb(bad_fuc_pdb, broken_glycan=False, w11_59_engaged=True, with_core_fuc_hit=True)
    _build_synthetic_n624_or_n523_pdb(torn_pdb, broken_glycan=True, w11_59_engaged=True, with_core_fuc_hit=False)

    cx_good = structure.load_structure(good_pdb, target_chain="A", binder_chain="B")
    m_good = scoring.compute_w11_59_per_gal_metrics(
        cx_good, mutable_chain="B", target_chain="A", target_gal_chains=["L"], stem_chains=["E", "G"]
    )
    assert m_good["w11_59_n_gals_pass"] == 1
    assert m_good["w11_59_core_fuc_c45"] == 0
    assert m_good["w11_59_per_gal"]["L"]["ch_pi_trp_tyr_42A"] >= 1
    assert m_good["w11_59_per_gal"]["L"]["o4_hbonds_32A"] >= 2

    cx_fuc = structure.load_structure(bad_fuc_pdb, target_chain="A", binder_chain="B")
    m_fuc = scoring.compute_w11_59_per_gal_metrics(
        cx_fuc, mutable_chain="B", target_chain="A", target_gal_chains=["L"], stem_chains=["E", "G"]
    )
    assert m_fuc["w11_59_core_fuc_c45"] > 0

    cfg_w59 = {"w11_59_enabled": True, "hard_reject_stereo_hack": True, "glyco_hard_fail_loss": 1e6}
    j_keys = (
        "w11_59_n_gals_pass",
        "w11_59_n_gals_chpi_42A",
        "w11_59_o4_hbonds_total",
        "w11_59_buried_oh_gal_total",
        "w11_59_core_fuc_c45",
        "w11_59_stem_c45",
        "w11_59_twin_lm_pass",
    )
    j_good = scoring.compute_objective_J(0.5, 0.5, 0.1, 0.1, 2, 0.5, cfg_w59, **{k: m_good[k] for k in j_keys})
    j_fuc = scoring.compute_objective_J(0.5, 0.5, 0.1, 0.1, 2, 0.5, cfg_w59, **{k: m_fuc[k] for k in j_keys})
    j_torn = scoring.compute_objective_J(
        0.5, 0.5, 0.1, 0.1, 2, 0.5, cfg_w59, stereo_hard_fail=True, **{k: m_good[k] for k in j_keys}
    )
    assert j_good > j_fuc
    assert j_torn == -1e6

    # Track 15-C2 dry-check emits >= 8 W11-59 AF3H configs + sharded AF3 JSONs
    c2_out = tmp_path / "w15_15c2_dry"
    c2_mf = w15c2.build_track15c2_campaign(
        out_dir=c2_out,
        gg_traj_path=tmp_path / "missing_gg.pdb",
        gt_traj_path=tmp_path / "missing_gt.pdb",
    )
    assert c2_mf["w11_59_enforced"] is True and c2_mf["rfd3_banned"] is True
    assert c2_mf["n_af3h_jobs"] == 8
    from af3_hall.config import load_config as _load_af3h_cfg

    for j in c2_mf["af3h_jobs"]:
        cfg_p = Path(j["config_path"])
        meta_p = Path(j["meta_path"])
        assert meta_p.exists()
        cfg_j = json.loads(cfg_p.read_text(encoding="utf-8"))
        assert "wave15_medoid_meta" not in cfg_j and "wave15_s4_lock_mode" not in cfg_j
        loaded = _load_af3h_cfg(cfg_p)
        assert loaded["w11_59_enabled"] is True
        assert loaded["hard_reject_stereo_hack"] is True
        assert loaded["target_pdb"] is None and loaded["ctld_clash_ref_cif"] is None
        assert float(loaded["ctld_clash_weight"]) == 0.0 and int(loaded["mpnn_project_interval"]) == 0
        assert 120 <= cfg_j["binder_length"] <= 160
        assert "--gpu H100,A100,L4,T4" in j["colab_af3h_cmd"]


def test_emit_json_only_smart_sharding_extended_buckets_and_score_only(tmp_path: Path) -> None:
    out_d = tmp_path / "w15_dry"
    mf = w15.build_wave15_manifest_and_inputs(
        out_dir=out_d,
        states_filter=("pos_n624_a3g3f", "bare_s4s5", "homodimer_2x_diag", "apo"),
    )
    all_jsons = [Path(p) for job in mf["jobs"] for p in (job.get("states") or {}).values()]
    shards_dir = out_d / "shards"
    s_meta = w15.shard_af3_jsons_for_parallel_dispatch(
        all_jsons,
        shards_dir=shards_dir,
        n_shards=3,
        route_by_tokens=True,
    )
    assert s_meta["n_shards"] == 3
    assert s_meta["global_max_tokens"] > 1024
    # >1024-token complexes (601 aa 2x homodimers) MUST route into shard_work with >=1280 buckets and NEVER T4!
    sh_work = s_meta["shards"]["shard_work"]
    assert sh_work["n_gt1024_tokens"] > 0
    assert 1280 in sh_work["recommended_af3_buckets"]
    for nm, sinfo in s_meta["shards"].items():
        if sinfo["max_tokens"] > 768:
            assert "T4" not in sinfo["recommended_gpu_waterfall"]
        res_b, _ = af3w.resolve_af3_buckets_for_inputs(Path(sinfo["dir"]))
        assert max(res_b) >= sinfo["max_tokens"]

    # Diagnostic-only homodimer & N-term gates + W11-58 broken glycan bond gate in evaluate_wave15_candidate_gates
    good_states = {
        "pos_n624_a3g3f": {
            "ecoli_cys_ok": True,
            "n_broken_glycan_bonds": 0,
            "full_bare_clash_3A": 0,
            "gal_iptm_mean": 0.68,
            "w11_59": {"w11_59_n_gals_pass": 3, "w11_59_core_fuc_c45": 0, "w11_59_stem_c45": 0},
            "termini_diagnostic": {"nterm_min_dist_factorc_A": 2.5, "nterm_min_dist_glycan_A": 3.0},
        },
        "bare_s4s5": {"target_chain_pair_iptm_max": 0.14},
        "homodimer_2x_diag": {"iptm": 0.65},  # High homodimer ipTM MUST NOT reject (diagnostic only!)
        "n523_ctld_a3g3f": {"n_broken_glycan_bonds": 0, "full_bare_clash_3A": 425, "gal_iptm_mean": 0.55},
    }
    ev_pass = w15.evaluate_wave15_candidate_gates(good_states)
    assert ev_pass["wave15_gate_pass"] is True
    assert ev_pass["homodimer_2x_iptm_diag"] == 0.65
    assert ev_pass["n523_sterically_blocked_full994"] is True
    assert ev_pass["n523_full_bare_clash_3A"] == 425

    broken_states = dict(good_states)
    broken_states["n523_ctld_a3g3f"] = {"n_broken_glycan_bonds": 2, "full_bare_clash_3A": 425}
    assert w15.evaluate_wave15_candidate_gates(broken_states)["wave15_gate_pass"] is False


def test_score_wave15_pred_dirs_ingests_colab_and_work_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `--score-only --pred-dirs` ingests multi-source Colab + work AF3 outputs with N523 full994 & W11-58/W11-59."""
    from af3_hall import structure as st_mod

    # Minimal 2-candidate synthetic manifest & AF3 input JSONs
    cid = "w15_15a_mock_01"
    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    pos_json = in_dir / f"{cid}_pos_n624_a3g3f.json"
    bare_json = in_dir / f"{cid}_bare_s4s5.json"
    dim_json = in_dir / f"{cid}_homodimer_2x_diag.json"
    n523_json = in_dir / f"{cid}_n523_ctld_a3g3f.json"
    for p, nm in ((pos_json, "pos"), (bare_json, "bare"), (dim_json, "dim"), (n523_json, "n523")):
        p.write_text(
            json.dumps(
                {
                    "name": p.stem,
                    "sequences": [{"protein": {"id": "A", "sequence": "A" * 10}}, {"protein": {"id": "B", "sequence": "WDC"}}],
                    "bondedAtomPairs": (
                        [
                            [["A", 51, "ND2"], ["E", 1, "C1"]],
                            [["E", 1, "O6"], ["G", 1, "C1"]],
                            [["E", 1, "O4"], ["F", 1, "C1"]],
                            [["F", 1, "O4"], ["H", 1, "C1"]],
                            [["H", 1, "O3"], ["P", 1, "C1"]],
                            [["P", 1, "O2"], ["I", 1, "C1"]],
                            [["I", 1, "O4"], ["L", 1, "C1"]],
                        ]
                        if nm in ("pos", "n523")
                        else []
                    ),
                }
            ),
            encoding="utf-8",
        )
    mf_path = tmp_path / "manifest.json"
    mf_path.write_text(
        json.dumps(
            {
                "candidates": [{"cand_id": cid, "track": "track_15a_single_chain_trivalent", "topology": "hub_cd_db", "length": 3, "hygiene": {"n_cys": 0}, "binder_chain_ids": ["B"]}],
                "jobs": [
                    {
                        "cand_id": cid,
                        "hygiene": {"n_cys": 0},
                        "states": {
                            "pos_n624_a3g3f": str(pos_json),
                            "bare_s4s5": str(bare_json),
                            "homodimer_2x_diag": str(dim_json),
                            "n523_ctld_a3g3f": str(n523_json),
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # Split predictions across Colab val_af3 dir and work dir!
    # Also simulate AF3 naming `{cid}_homodimer_2x` (vs `{cid}_homodimer_2x_diag.json`) & `_data.json` fallback.
    colab_dir = tmp_path / "colab_shard1" / "val_af3"
    work_dir = tmp_path / "work_out"
    for root, p_stem, is_pos in (
        (colab_dir, pos_json.stem, True),
        (colab_dir, bare_json.stem, False),
        (work_dir, f"{cid}_homodimer_2x", False),
        (work_dir, n523_json.stem, True),
    ):
        jdir = root / p_stem
        jdir.mkdir(parents=True)
        pdb_p = jdir / f"{p_stem}_model.cif"
        _build_synthetic_n624_or_n523_pdb(pdb_p, broken_glycan=False, w11_59_engaged=is_pos, include_stem_tree=True)
        (jdir / f"{p_stem}_summary_confidences.json").write_text(
            json.dumps({"ptm": 0.88, "iptm": 0.66 if is_pos else 0.12, "ranking_score": 0.8, "chain_pair_iptm": [[0.8, 0.12], [0.12, 0.8]]}),
            encoding="utf-8",
        )
        conf_payload: dict[str, Any] = {
            "atom_plddts": [90.0] * 10,
            "atom_chain_ids": ["A"] * 2 + ["B"] * 8,
            "token_chain_ids": ["A", "B"],
        }
        if p_stem.endswith("_homodimer_2x"):
            conf_payload["pae"] = [[0.5, 2.0], [2.0, 0.5]]
        (jdir / f"{p_stem}_confidences.json").write_text(json.dumps(conf_payload), encoding="utf-8")
        if p_stem == n523_json.stem:
            (jdir / f"{p_stem}_data.json").write_text(n523_json.read_text(encoding="utf-8"), encoding="utf-8")

    # Remove n523 manifest input JSON to verify `_data.json` fallback when scoring remote outputs locally
    n523_json.unlink()

    fake_fb_map = st_mod.FullBareStericMap(
        s4_ca=np.zeros((1, 3), dtype=np.float64),
        domain_heavy_xyz=np.zeros((0, 3), dtype=np.float64),
        s4_range=(549, 632),
        exclude_ranges=(),
        kdtree=None,
    )
    monkeypatch.setattr(w15.w14, "resolve_full_bare_cif", lambda _p: tmp_path / "fb.cif")
    monkeypatch.setattr(st_mod, "load_full_bare_steric_map", lambda *_a, **_kw: fake_fb_map)

    out_scores = tmp_path / "wave15_scores.json"
    rep = w15.score_wave15_pred_dirs(manifest_json=mf_path, pred_dirs=[tmp_path / "colab_shard1", work_dir], out_scores_json=out_scores)
    assert rep["n_candidates"] == 1
    st = rep["results"][0]["states"]
    assert "pos_n624_a3g3f" in st and "bare_s4s5" in st and "homodimer_2x_diag" in st and "n523_ctld_a3g3f" in st
    assert st["homodimer_2x_diag"]["ipsae"] >= 0.0
    assert rep["results"][0]["evaluation"]["homodimer_2x_ipsae_diag"] is not None
    assert st["n523_ctld_a3g3f"]["glycan_role_resolution"]["resolution_source"] == "af3_json_bondedAtomPairs"
    assert st["pos_n624_a3g3f"]["w11_58_covalent_ok"] is True
    assert st["pos_n624_a3g3f"]["w11_59"]["w11_59_n_gals_pass"] >= 1
    assert out_scores.exists()


def test_track15c2_real_medoids_af3_hall_restraints_and_colab_bundle_zero_dongli(tmp_path: Path) -> None:
    """Verify BLOCKER-1/2/3: real gg+gt MD medoid extraction, medoid PDBs, AF3H distance restraint, & zero <DATA_ROOT> in Colab bundles."""
    import tarfile
    from af3_hall.config import load_config as _load_af3h_cfg
    import run_wave11_colab_af3h as af3h

    assert w15c2.DEFAULT_GG_10NS_TRAJ.exists() and w15c2.DEFAULT_GT_25NS_TRAJ.exists()
    out_d = tmp_path / "c2_real_medoids"
    mf = w15c2.build_track15c2_campaign(out_dir=out_d, n_per_basin=4)
    assert mf["n_medoids"] == 8
    assert mf["n_af3h_jobs"] == 8

    lm_dists = [float(m["gal_L_M_dist_A"]) for m in mf["medoids"]]
    assert any(abs(d - 16.0) > 0.25 for d in lm_dists), f"Expected real MD L-M distances, got {lm_dists}"
    assert len({round(d, 2) for d in lm_dists}) >= 3
    for m in mf["medoids"]:
        mpdb = Path(m["medoid_pdb"])
        assert mpdb.exists() and mpdb.stat().st_size > 1000
        txt = mpdb.read_text(encoding="utf-8")
        assert "ATOM  " in txt and "HETATM" in txt

    seqs = set()
    seeds = set()
    pair_dists = set()
    s4_modes = set()
    for j in mf["af3h_jobs"]:
        cfg_p = Path(j["config_path"])
        loaded = _load_af3h_cfg(cfg_p)
        seqs.add(loaded["binder_seq"])
        seeds.add(loaded["seed"])
        pair_dists.add(float(loaded["w11_59_target_gal_pair_dist_A"]))
        s4_modes.add(float(loaded["w_bsa_prot_anchor"]) > 0.0)
        assert float(loaded["w_w11_59_pair_dist_pen"]) > 0.0
    assert len(seqs) == 8 and len(seeds) == 8 and len(pair_dists) >= 3 and s4_modes == {True, False}

    # Bundle one config via build_colab_af3h_bundle -> verify ZERO <DATA_ROOT>/... leakage!
    first_cfg = json.loads(Path(mf["af3h_jobs"][0]["config_path"]).read_text(encoding="utf-8"))
    bmeta = af3h.build_colab_af3h_bundle(
        tmp_path / "colab_bundle",
        mode="af3h",
        shard_id=mf["af3h_jobs"][0]["job_id"],
        af3h_cfg=first_cfg,
    )
    with tarfile.open(bmeta["bundle_path"], "r:gz") as tf:
        raw_cfg = tf.extractfile("inputs/af3h_config.json").read().decode("utf-8")
    assert "<DATA_ROOT>" not in raw_cfg
    packed = json.loads(raw_cfg)
    assert packed["target_fasta"].startswith("/content/af3h/inputs/")
    assert packed["full_bare_steric_cif"].startswith("/content/af3h/inputs/")

    # Verify W11-59 pair-distance restraint actively modifies compute_objective_J inside af3_hall
    good_pdb = tmp_path / "pair_ref.pdb"
    _build_synthetic_n624_or_n523_pdb(good_pdb, broken_glycan=False, w11_59_engaged=True)
    # Add second GAL M at (28.0, 0.0, 0.0) -> ~16 A from L (12.4, 0, 0)
    lines_extra = good_pdb.read_text(encoding="utf-8").splitlines()[:-1] + [
        "HETATM   50  C1  GAL M   1      27.000   0.000   0.000  1.00  0.00           C",
        "HETATM   51  C4  GAL M   1      29.500   0.000   0.000  1.00  0.00           C",
        "HETATM   52  O4  GAL M   1      30.500   0.000   0.000  1.00  0.00           O",
        "END",
    ]
    good_pdb.write_text("\n".join(lines_extra) + "\n", encoding="utf-8")
    cx_p = structure.load_structure(good_pdb, target_chain="A", binder_chain="B")
    m_match = scoring.compute_w11_59_per_gal_metrics(
        cx_p, mutable_chain="B", target_chain="A", target_gal_chains=["L", "M"], target_gal_pair_dist_A=16.0, pair_dist_tol_A=2.0
    )
    m_miss = scoring.compute_w11_59_per_gal_metrics(
        cx_p, mutable_chain="B", target_chain="A", target_gal_chains=["L", "M"], target_gal_pair_dist_A=8.0, pair_dist_tol_A=2.0
    )
    assert m_match["w11_59_pair_dist_err_A"] < m_miss["w11_59_pair_dist_err_A"]
    cfg_d = {"w11_59_enabled": True, "w_w11_59_pair_dist_pen": 0.25}
    assert scoring.compute_objective_J(0.5, 0.5, 0.1, 0.1, 2, 0.5, cfg_d, w11_59_pair_dist_err_A=m_match["w11_59_pair_dist_err_A"]) > scoring.compute_objective_J(0.5, 0.5, 0.1, 0.1, 2, 0.5, cfg_d, w11_59_pair_dist_err_A=m_miss["w11_59_pair_dist_err_A"])


def test_wave15_run_rfd4_e2e_mock_gap6ab_selectivity_and_w14d_n523_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify BLOCKER-4 (--run-rfd4 end-to-end), GAP-6A (15c1 bare<0.30), GAP-6B (intra-site 5-state gates), & WARN-W14D."""
    # 1) WARN-W14D: run_wave14d_cctri_step2 checks N523 full994 with ctld_fb_map (never fb_map=None)
    step2_src = (GLYCO_SCRIPTS_DIR / "run_wave14d_cctri_step2.py").read_text(encoding="utf-8")
    assert 'fb_map=None if st == "n523_ctld_a3g3f"' not in step2_src
    assert "ctld_fb_map" in step2_src

    # 2) GAP-6B: Full intra-site competitor selectivity + GAP-6A track_15c1 bare threshold (<0.30)
    base_good = {
        "pos_n624_a3g3f": {
            "ecoli_cys_ok": True,
            "n_broken_glycan_bonds": 0,
            "full_bare_clash_3A": 0,
            "gal_iptm_mean": 0.72,
            "per_gal_iptm": {"L": 0.74, "M": 0.71, "N": 0.71},
            "w11_59": {"w11_59_n_gals_pass": 3, "w11_59_core_fuc_c45": 0, "w11_59_stem_c45": 0},
        },
        "n624_a3g0f": {"n_broken_glycan_bonds": 0, "n_gals_engaged_c45": 0, "core_fuc_c45": 0, "per_gal_iptm": {}, "binder_glycan_iptm_max": 0.12},
        "n624_a3g1f": {"n_broken_glycan_bonds": 0, "n_gals_engaged_c45": 1, "core_fuc_c45": 0, "per_gal_iptm": {"L": 0.24, "M": 0.0, "N": 0.0}, "gal_c45": {"L": 8, "M": 0, "N": 0}},
        "n624_a4g2f_iso1": {"n_broken_glycan_bonds": 0, "n_gals_engaged_c45": 2, "core_fuc_c45": 0, "per_gal_iptm": {"L": 0.28, "M": 0.27, "N": 0.0}, "gal_c45": {"L": 8, "M": 8, "N": 0}},
        "n624_a4g2f_iso2": {"n_broken_glycan_bonds": 0, "n_gals_engaged_c45": 2, "core_fuc_c45": 0, "per_gal_iptm": {"L": 0.26, "M": 0.0, "N": 0.25}, "gal_c45": {"L": 8, "M": 0, "N": 8}},
        "bare_s4s5": {"target_chain_pair_iptm_max": 0.28},
        "n523_ctld_a3g3f": {"n_broken_glycan_bonds": 0, "full_bare_clash_3A": 425, "gal_iptm_mean": 0.50},
    }
    assert w15.evaluate_wave15_candidate_gates(base_good, require_weak_s4_anchor=True, require_full_counterscreen=True)["wave15_gate_pass"] is True
    assert w15.evaluate_wave15_candidate_gates(base_good, require_weak_s4_anchor=False, require_full_counterscreen=True)["wave15_gate_pass"] is False

    bad_iso1_p3 = json.loads(json.dumps(base_good))
    bad_iso1_p3["n624_a4g2f_iso1"]["gal_c45"]["N"] = 4  # Pocket 3 NOT empty!
    assert w15.evaluate_wave15_candidate_gates(bad_iso1_p3, require_weak_s4_anchor=True, require_full_counterscreen=True)["wave15_gate_pass"] is False

    # W11-60: AF3 ipTM delta is diagnostic-only when 3D selectivity holds (pos==3, A4G2F==2 with N empty, 0 Fuc)
    high_iptm_3d_ok = json.loads(json.dumps(base_good))
    high_iptm_3d_ok["n624_a4g2f_iso1"]["per_gal_iptm"] = {"L": 0.66, "M": 0.65, "N": 0.0}
    res_hi = w15.evaluate_wave15_candidate_gates(high_iptm_3d_ok, require_weak_s4_anchor=True, require_full_counterscreen=True)
    assert res_hi["wave15_gate_pass"] is True
    assert res_hi["intra_delta"] is not None and res_hi["intra_delta"] < 0.15

    # Fails if positive A3G3F fails to engage all 3 Gal arms, or A3G0F touches Fuc, or holo22 > 2, or core_cf > 12
    bad_pos_2gal = json.loads(json.dumps(base_good))
    bad_pos_2gal["pos_n624_a3g3f"]["n_gals_engaged_c45"] = 2
    assert w15.evaluate_wave15_candidate_gates(bad_pos_2gal, require_weak_s4_anchor=True, require_full_counterscreen=True)["wave15_gate_pass"] is False

    bad_a3g0f_fuc = json.loads(json.dumps(base_good))
    bad_a3g0f_fuc["n624_a3g0f"]["core_fuc_c45"] = 1
    assert w15.evaluate_wave15_candidate_gates(bad_a3g0f_fuc, require_weak_s4_anchor=True, require_full_counterscreen=True)["wave15_gate_pass"] is False

    ok_holo22 = json.loads(json.dumps(base_good))
    ok_holo22["pos_n624_a3g3f"]["holo_prot_clash_22a"] = 2
    assert w15.evaluate_wave15_candidate_gates(ok_holo22, require_weak_s4_anchor=True, require_full_counterscreen=True)["wave15_gate_pass"] is True
    bad_holo22 = json.loads(json.dumps(base_good))
    bad_holo22["pos_n624_a3g3f"]["holo_prot_clash_22a"] = 3
    assert w15.evaluate_wave15_candidate_gates(bad_holo22, require_weak_s4_anchor=True, require_full_counterscreen=True)["wave15_gate_pass"] is False

    ok_core_cf = json.loads(json.dumps(base_good))
    ok_core_cf["pos_n624_a3g3f"]["w11_59"]["core_cf_c45"] = 12
    assert w15.evaluate_wave15_candidate_gates(ok_core_cf, require_weak_s4_anchor=True, require_full_counterscreen=True)["wave15_gate_pass"] is True
    bad_core_cf = json.loads(json.dumps(base_good))
    bad_core_cf["pos_n624_a3g3f"]["w11_59"]["core_cf_c45"] = 13
    assert w15.evaluate_wave15_candidate_gates(bad_core_cf, require_weak_s4_anchor=True, require_full_counterscreen=True)["wave15_gate_pass"] is False

    missing_comp = {k: v for k, v in base_good.items() if k != "n624_a3g0f"}
    assert w15.evaluate_wave15_candidate_gates(missing_comp, require_weak_s4_anchor=True, require_full_counterscreen=True)["wave15_gate_pass"] is False

    # 3) BLOCKER-4: Mocked RFD4-Proteina -> contiguous PDB -> LigandMPNN -> assembly -> sharded AF3 JSONs
    # Build synthetic raw seed104 CIF minimally so prepare_track15b2_and_15c1_rfd4_inputs skips work-only default paths cleanly
    mock_recipes = {
        "15b2_s4_miniprotein": {"track": "track_15b2_rfd4_s4_miniprotein", "spec_yaml": str(tmp_path / "s15b2.yaml"), "design_chain": "Q", "frozen_b_n_prefix": 0, "frozen_b_c_suffix": 0},
        "15c1_loop54_57": {"track": "track_15c1_rfd4_asym_foot", "spec_yaml": str(tmp_path / "s15c.yaml"), "design_chain": "B", "frozen_b_n_prefix": 53, "frozen_b_c_suffix": 81},
    }
    monkeypatch.setattr(
        w15,
        "build_wave15_manifest_and_inputs",
        lambda **kw: (
            (Path(kw["out_dir"]).mkdir(parents=True, exist_ok=True)),
            (Path(kw["out_dir"]) / "wave15_multivalent_manifest.json").write_text(
                json.dumps({"candidates": [], "jobs": [], "rfd4_proteina_recipes": mock_recipes}),
                encoding="utf-8",
            ),
            {"candidates": [], "jobs": [], "rfd4_proteina_recipes": mock_recipes},
        )[-1],
    )
    monkeypatch.setattr(w15, "run_atomworks_author_and_validate_recipes", lambda *a, **kw: {"mock": True})

    def _write_mock_rfd4_cif(path: Path, design_chain: str, length: int, *, seq: str | None = None) -> None:
        lines = [
            "data_mock_bb",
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
        lines.append("ATOM 1 C CA ALA A 1 0.000 0.000 0.000 1 A")
        aid = 2
        # Deliberately gapped residue numbers (10, 12, ...) to test contiguous 1..L renumbering!
        for idx_r in range(length):
            rid_gap = (idx_r + 1) * 2
            res3 = w15.AA1_TO_3.get(seq[idx_r], "SER") if seq and idx_r < len(seq) else "SER"
            lines.append(f"ATOM {aid} C CA {res3} {design_chain} {rid_gap} {1.0 + idx_r * 0.1:.3f} 0.000 0.000 {rid_gap} {design_chain}")
            aid += 1
        lines.append("HETATM 999 C C1 GAL L . 10.000 0.000 0.000 1 L")
        lines.append("#")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    s4_clean = "EKEQKRDQSKETEQKRSQEDKEQKRDSKEQDKRESKTEQKRDQSKETEQKRSQEDKEQKRDQSKET"  # 66 aa, 0 C / 0 P / 0 N-X-S/T
    s4_low_ptm = "EKEQKRDQSKETEQKRSQEDKEQKRDSKEQDKRESKTEQKRDQSKETEQKRSQEDKEQKRDQSKES"  # clean 0/0/0 but dropped by apo<0.85
    s4_bad_cys = "C" + s4_clean[1:]
    foot_30 = "EKEQKRDQSKETEQKRSQEDKEQKRDSKEQ"
    foot_30_r144s = "EKEQKRDQSKETEQKRSQEDKEQKRDSKER"
    foot_30_low = "EKEQKRDQSKETEQKRSQEDKEQKRDSKES"
    b_chars = list(w15.GAL3C_C173S_SEQ[:53] + foot_30 + w15.GAL3C_C173S_SEQ[57:])
    b_chars[61 + 26] = "A"  # seed104 A174
    b_asym = "".join(b_chars)
    b_chars2 = list(w15.GAL3C_C173S_SEQ[:53] + foot_30_r144s + w15.GAL3C_C173S_SEQ[57:])
    b_chars2[61 + 26] = "A"
    b_asym_2 = "".join(b_chars2)
    b_chars3 = list(w15.GAL3C_C173S_SEQ[:53] + foot_30_low + w15.GAL3C_C173S_SEQ[57:])
    b_chars3[61 + 26] = "A"
    b_asym_low = "".join(b_chars3)
    b_bad_pro = w15.GAL3C_C173S_SEQ[:53] + ("P" + foot_30[1:]) + w15.GAL3C_C173S_SEQ[57:]

    runner_calls: list[dict[str, Any]] = []

    def _fake_runner(cmd: Sequence[str], **kw: Any) -> Any:
        cmd_l = [str(x) for x in cmd]
        runner_calls.append({"cmd": cmd_l, "cwd": kw.get("cwd")})
        # WARN-MPNN-CWD-LOCK: every GPU-bound subprocess is wrapped with flock -s <gpu_lock>
        assert cmd_l[:3] == ["flock", "-s", str(w15.DEFAULT_GPU_LOCK_PATH)]
        c_str = " ".join(cmd_l)
        if "rfd4-generate" in cmd_l[3]:
            out_arg = next(x.split("=", 1)[1] for x in cmd_l if x.startswith("out_dir="))
            if "15b2" in out_arg:
                _write_mock_rfd4_cif(Path(out_arg) / "bb_15b2_00.cif", "Q", len(s4_clean), seq=s4_clean)
            else:
                _write_mock_rfd4_cif(Path(out_arg) / "bb_15c1_00.cif", "B", len(b_asym), seq=b_asym)
        elif "run.py" in c_str:
            assert kw.get("cwd") == str(w15.DEFAULT_MPNN_DIR)
            out_f = Path(cmd_l[cmd_l.index("--out_folder") + 1])
            seqs_d = out_f / "seqs"
            seqs_d.mkdir(parents=True, exist_ok=True)
            dch = str(cmd_l[cmd_l.index("--chains_to_design") + 1])
            if dch == "Q":
                fa_txt = (
                    f">native, T=0.2\nAAAAA:{s4_clean}\n"
                    f">bb, id=1, T=0.2, overall_confidence=0.20\nAAAAA:{s4_bad_cys}\n"
                    f">bb, id=2, T=0.2, overall_confidence=0.72\nAAAAA:{s4_clean}\n"
                    f">bb, id=3, T=0.2, overall_confidence=0.68\nAAAAA:{s4_low_ptm}\n"
                )
            else:
                fa_txt = (
                    f">native, T=0.2\nAAAAA:{b_asym}\n"
                    f">bb, id=1, T=0.2, overall_confidence=0.20\nAAAAA:{b_bad_pro}\n"
                    f">bb, id=2, T=0.2, overall_confidence=0.75\nAAAAA:{b_asym}\n"
                    f">bb, id=3, T=0.2, overall_confidence=0.71\nAAAAA:{b_asym_2}\n"
                    f">bb, id=4, T=0.2, overall_confidence=0.62\nAAAAA:{b_asym_low}\n"
                )
            (seqs_d / "designed.fa").write_text(fa_txt, encoding="utf-8")
        elif "run_alphafold.py" in c_str:
            in_dir = Path(next(x.split("=", 1)[1] for x in cmd_l if x.startswith("--input_dir=")))
            out_dir_af = Path(next(x.split("=", 1)[1] for x in cmd_l if x.startswith("--output_dir=")))
            for jp in sorted(in_dir.glob("*.json")):
                payload = json.loads(jp.read_text(encoding="utf-8"))
                jn = str(payload["name"])
                seq_in = str(payload["sequences"][0]["protein"]["sequence"])
                if "15b2" in jn:
                    # Both have pTM >= 0.55 and pLDDT >= 82, but s4_low_ptm drifts > 2.0 A scRMSD!
                    ptm_val = 0.61
                    plddt_val = 86.0 if seq_in == s4_clean else 90.3
                    drifted = seq_in != s4_clean
                else:
                    # 001 (N174A) -> 0.77 pass (>=0.75 protected!), 002 (R144S) -> 0.83 pass, 003 -> 0.72 (<0.75) drop!
                    ptm_val = 0.77 if "001" in jn else (0.83 if "002" in jn else 0.72)
                    plddt_val = 85.0
                    drifted = False
                jout = out_dir_af / jn.lower()
                jout.mkdir(parents=True, exist_ok=True)
                cif_rows = [
                    "data_mock_pred",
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
                for ri in range(len(seq_in)):
                    y_val = (12.0 * (ri % 5)) if drifted else 0.0
                    cif_rows.append(
                        f"ATOM {ri + 1} C CA SER A {ri + 1} {1.0 + ri * 0.1:.3f} {y_val:.3f} 0.000 {ri + 1} A"
                    )
                cif_rows.append("#")
                (jout / f"{jn.lower()}_model.cif").write_text("\n".join(cif_rows) + "\n", encoding="utf-8")
                (jout / f"{jn.lower()}_summary_confidences.json").write_text(json.dumps({"ptm": ptm_val}), encoding="utf-8")
                (jout / f"{jn.lower()}_confidences.json").write_text(json.dumps({"atom_plddts": [plddt_val]}), encoding="utf-8")

        class _R:
            returncode = 0
            stderr = ""
        return _R()

    rfd4_out = tmp_path / "rfd4_e2e"
    e2e = w15.run_rfd4_end_to_end(
        out_dir=rfd4_out,
        seed104_cif=tmp_path / "seed104.cif",
        n_backbones_per_recipe=2,
        n_mpnn_per_bb=4,
        n_candidates_target=2,
        states_filter=("pos_n624_a3g3f", "bare_s4s5"),
        runner=_fake_runner,
    )
    assert e2e["status"] == "WAVE15_RFD4_END_TO_END_DONE"
    # Stage 0 apo gates: 15b2 (<90 aa: pLDDT>=82, scRMSD<=2.0, pTM>=0.55 -> 1 of 2), 15c1 (pTM>=0.75 -> 2 of 3) = 6!
    assert e2e["rfd4_summary"]["15b2_s4_miniprotein"]["n_stage0_apo_submitted"] == 2
    assert e2e["rfd4_summary"]["15b2_s4_miniprotein"]["n_stage0_apo_pass"] == 1
    assert e2e["rfd4_summary"]["15c1_loop54_57"]["n_stage0_apo_submitted"] == 3
    assert e2e["rfd4_summary"]["15c1_loop54_57"]["n_stage0_apo_pass"] == 2
    assert e2e["n_rfd4_candidates"] == 6
    assert e2e["shards"]["n_total_jsons"] == 12
    mf_fin = json.loads((rfd4_out / "wave15_multivalent_manifest.json").read_text(encoding="utf-8"))
    assert len(mf_fin["candidates"]) == 6
    assert all(c["hygiene"]["n_cys"] == 0 and c["hygiene"]["n_pro_de_novo"] == 0 for c in mf_fin["candidates"])
    # Verify BOTH hub_cd_db AND CC-Tri-ABC topologies assembled, 15b2 CC-Tri-ABC uses 15-aa hinge, and R144S reverted A174 -> N!
    assert any(c["topology"] == "hub_cd_db" and "15b2_s4_miniprotein" in c["cand_id"] for c in mf_fin["candidates"])
    c_15b2_abc = next(
        c for c in mf_fin["candidates"]
        if c["topology"] == "cc_tri_abc" and "15b2_s4_miniprotein" in c["cand_id"]
    )
    assert c_15b2_abc["cctri_hinge_seq"] == w15.CC_TRI_ABC_HINGE_15AA
    assert len(c_15b2_abc["cctri_hinge_seq"]) == 15
    r144s_abc = next(
        c for c in mf_fin["candidates"]
        if "15c1_loop54_57" in c["cand_id"] and "r144s" in c["cand_id"] and c["topology"] == "cc_tri_abc"
    )
    assert list(r144s_abc["chain_lengths"].keys()) == ["B", "C", "D"]
    r144s_abc_job = next(j for j in mf_fin["jobs"] if j["cand_id"] == r144s_abc["cand_id"])
    r144s_abc_payload = json.loads(Path(r144s_abc_job["states"]["pos_n624_a3g3f"]).read_text(encoding="utf-8"))
    prot_cids = [e["protein"]["id"] for e in r144s_abc_payload["sequences"] if "protein" in e]
    assert prot_cids == ["A", "B", "C", "D"]
    assert r144s_abc["sequence"][r144s_abc["r144_rep1_idx0"]] == "S"
    assert r144s_abc["sequence"][r144s_abc["n174_rep1_idx0"]] == "N"
    r144s_hub = next(
        c for c in mf_fin["candidates"]
        if "15c1_loop54_57" in c["cand_id"] and "r144s" in c["cand_id"] and c["topology"] == "hub_cd_db"
    )
    rep1_len_hub = int(next(s["len"] for s in r144s_hub["segments_summary"] if s.get("repeat_tag") == "rep1_asym_foot"))
    rep1_hub_seq = r144s_hub["sequence"][-rep1_len_hub:]
    assert rep1_hub_seq[r144s_hub["r144_rep1_idx0"]] == "S"
    assert rep1_hub_seq[r144s_hub["n174_rep1_idx0"]] == "N"


def test_w11_60_real_1kjl_xray_and_sushi5_full994_exclusion(tmp_path: Path) -> None:
    """Regression guard on real X-ray `1KJL.pdb` (4.8 A CH-pi, 95 deg BUNS, core_cf stem) and real `full_bare_model.cif`."""
    pdb_1kjl = Path("<HOME>/protein-design/factorC-binder/glyco_binders/inputs/wave14_lectins/1KJL.pdb")
    full_cif = Path("<HOME>/protein-design/factorC-binder/colab/inputs/full_bare_model.cif")
    assert pdb_1kjl.exists(), f"Missing 1KJL X-ray PDB: {pdb_1kjl}"
    assert full_cif.exists(), f"Missing full_bare_model.cif: {full_cif}"

    # 1) Build split WT & N174A 1KJL complexes (target dummy A + binder Gal-3 B + NAG I + GAL L)
    raw_lines = pdb_1kjl.read_text(encoding="utf-8").splitlines()
    wt_lines: list[str] = []
    mut_lines: list[str] = []
    for ln in raw_lines:
        rec = ln[:6].strip()
        if rec not in ("ATOM", "HETATM"):
            continue
        alt = ln[16]
        if alt not in (" ", "A"):
            continue
        ch = ln[21]
        resname = ln[17:20].strip()
        atomname = ln[12:16].strip()
        resseq = ln[22:26].strip()
        if ch == "A" and rec == "ATOM":
            nl = ln[:16] + " " + ln[17:21] + "B" + ln[22:]
            wt_lines.append(nl)
            if resseq == "174" and resname == "ASN":
                if atomname in ("N", "CA", "C", "O", "CB"):
                    mut_lines.append(nl[:17] + "ALA" + nl[20:])
            else:
                mut_lines.append(nl)
        elif ch == "B" and resname in ("NAG", "GAL"):
            new_ch = "I" if resname == "NAG" else "L"
            nl = ln[:16] + " " + ln[17:21] + new_ch + ln[22:]
            wt_lines.append(nl)
            mut_lines.append(nl)
    dummy_a = "ATOM   9999  CA  ALA A   1     100.000 100.000 100.000  1.00 20.00           C"
    wt_pdb = tmp_path / "1kjl_wt.pdb"
    mut_pdb = tmp_path / "1kjl_n174a.pdb"
    wt_pdb.write_text("\n".join(wt_lines + [dummy_a, "END"]) + "\n", encoding="utf-8")
    mut_pdb.write_text("\n".join(mut_lines + [dummy_a, "END"]) + "\n", encoding="utf-8")

    cx_wt = structure.load_structure(wt_pdb, target_chain="A", binder_chain="B")
    cx_mut = structure.load_structure(mut_pdb, target_chain="A", binder_chain="B")

    # Bug 1: Old 4.2 A CH-pi cutoff falsely fails crystal Trp181 (4.597 A); calibrated 4.8 A passes!
    m_old_chpi = scoring.compute_w11_59_per_gal_metrics(
        cx_mut, mutable_chain="B", target_chain="A", target_gal_chains=["L"], stem_chains=[], ch_pi_max_dist=4.2
    )
    assert m_old_chpi["w11_59_n_gals_chpi_42A"] == 0
    assert m_old_chpi["w11_59_n_gals_pass"] == 0

    # Bug 2: Old 120 deg glycan BUNS falsely penalizes tetrahedral O6...Glu184 (114.3 deg) on N174A_1KJL; 95 deg gives 0 BUNS!
    buns_120 = polar_energy.count_buns_gly_oh(
        cx_mut, binder_chain="B", target_chain="A", glycan_chains=["L"], hbond_angle_min_deg=120.0
    )
    buns_95 = polar_energy.count_buns_gly_oh(
        cx_mut, binder_chain="B", target_chain="A", glycan_chains=["L"]
    )
    assert buns_120["n_buns_gly_oh"] >= 1
    assert buns_95["n_buns_gly_oh"] == 0

    # Calibrated W11-59 passes BOTH N174A and WT 1KJL X-ray complexes!
    m_cal_mut = scoring.compute_w11_59_per_gal_metrics(
        cx_mut, mutable_chain="B", target_chain="A", target_gal_chains=["L"], stem_chains=[]
    )
    m_cal_wt = scoring.compute_w11_59_per_gal_metrics(
        cx_wt, mutable_chain="B", target_chain="A", target_gal_chains=["L"], stem_chains=[]
    )
    assert m_cal_mut["w11_59_n_gals_chpi_42A"] == 1
    assert m_cal_mut["w11_59_n_gals_o4_ge2_32A"] == 1
    assert m_cal_mut["w11_59_buried_oh_gal_total"] == 0
    assert m_cal_mut["w11_59_n_gals_pass"] == 1
    assert m_cal_mut["w11_59_stem_c45"] == 0
    assert m_cal_wt["w11_59_n_gals_pass"] == 1

    # Bug 3: LacNAc GlcNAc I makes heavy crystal contacts (34 pairs <= 4.5 A), confirming core_cf exclusion necessity!
    b_xyz = cx_mut.all_chains["B"].xyz
    nag_xyz = cx_mut.glycan_chains["I"].xyz
    lacnac_nag_c45 = int(np.sum(np.linalg.norm(b_xyz[:, None, :] - nag_xyz[None, :, :], axis=-1) <= 4.5))
    assert lacnac_nag_c45 >= 25

    # Bug 5: exclude_ranges=((549, 726),) removes 440 Sushi 5 heavy atoms (670..726) & eliminates phantom clashes!
    m_with_s5 = structure.load_full_bare_steric_map(full_cif)
    m_no_s5 = structure.load_full_bare_steric_map(full_cif, exclude_ranges=((549, 726),))
    assert m_with_s5.domain_heavy_xyz.shape[0] - m_no_s5.domain_heavy_xyz.shape[0] == 440

    cx_full = structure.load_structure(full_cif, target_chain="A", binder_chain="A")
    ch_full = cx_full.all_chains["A"]
    s5_idx = next(i for i, rid in enumerate(ch_full.resids) if int(rid) == 690)
    s5_pt = ch_full._atom_coord(s5_idx, "CA")
    assert s5_pt is not None
    # Build synthetic complex in full_bare_model's own Sushi 4 frame + binder atom sitting directly on Sushi 5 res 690 CA
    s5_test_pdb = tmp_path / "sushi5_ghost.pdb"
    pdb_rows = []
    for k, xyz in enumerate(m_no_s5.s4_ca, start=549):
        pdb_rows.append(
            f"ATOM  {k:5d}  CA  ALA A{k:4d}    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 20.00           C"
        )
    pdb_rows.append(
        f"ATOM   9001  CA  SER B   1    {s5_pt[0]:8.3f}{s5_pt[1]:8.3f}{s5_pt[2]:8.3f}  1.00 20.00           C"
    )
    pdb_rows.append("END")
    s5_test_pdb.write_text("\n".join(pdb_rows) + "\n", encoding="utf-8")
    cx_s5 = structure.load_structure(s5_test_pdb, target_chain="A", binder_chain="B")
    assert structure.compute_full_bare_steric_clashes(cx_s5, m_with_s5)["full_bare_clash_atoms"] >= 1
    assert structure.compute_full_bare_steric_clashes(cx_s5, m_no_s5)["full_bare_clash_atoms"] == 0


def test_track15d_cctri_abc_emit_minibatches_and_multichain_scoring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Track 15-D (`CC-Tri-ABC + 099 T4/T6`) emission, token waterfall, high-priority queueing, and B,C,D scoring."""
    from af3_hall import structure as st_mod

    cands_15d = w15.build_track15d_candidates()
    assert len(cands_15d) == 4
    tiers = {c["anchor_099_tier"] for c in cands_15d}
    muts = {c["gal3_mutant"] for c in cands_15d}
    assert tiers == {"T4_s4a", "T4_s4b", "T6_s4a", "T6_s4b"}
    assert muts == {"N174A", "R144S"}
    for c in cands_15d:
        assert c["track"] == "track_15d_cctri_abc_099"
        assert c["topology"] == "cc_tri_abc"
        assert c["hygiene"]["n_cys"] == 0
        assert c["hygiene"]["n_pro_de_novo"] == 0
        assert c["hygiene"]["n_sequons"] == 0
        assert c["hygiene"]["hygiene_ok"] is True
        assert [b["chain_id"] for b in c["binder_chains"]] == ["B", "C", "D"]
        seq_b = c["binder_chains"][0]["sequence"]
        seq_c = c["binder_chains"][1]["sequence"]
        seq_d = c["binder_chains"][2]["sequence"]
        assert seq_b.startswith(c["anchor_sequence"])
        assert seq_b.endswith(w15.CC_TRI_ABC_HINGE + w15.CC_TRI_ABC_SEQS["A"])
        assert seq_c.endswith(w15.CC_TRI_ABC_HINGE + w15.CC_TRI_ABC_SEQS["B"])
        assert seq_d.endswith(w15.CC_TRI_ABC_HINGE + w15.CC_TRI_ABC_SEQS["C"])
        assert c["msa_homolog_rows"] >= 300

    out_d = tmp_path / "w15d_run"
    rep = w15.emit_track15d_af3_minibatches(out_dir=out_d, enqueue=True)
    assert rep["n_candidates"] == 4
    assert rep["n_jsons"] == 16
    assert len(rep["batches"]) == 2
    for b in rep["batches"]:
        assert b["priority"] == "high"
        assert b["n_jsons"] == 8
        assert b["max_tokens"] > 768
        assert b["gpu_waterfall"] == ["G4", "A100", "L4"]
        qfile = Path(b["enqueued_json"])
        assert qfile.exists()
        qspec = json.loads(qfile.read_text(encoding="utf-8"))
        assert qspec["priority"] == "high"
        assert qspec["gpu_waterfall"] == ["A100", "L4"]

    # Verify multi-chain (B, C, D) scoring & Track 15-D bare_iptm_limit=0.30 in score_wave15_pred_dirs
    cid = cands_15d[0]["cand_id"]
    mf_path = out_d / "wave15_multivalent_manifest.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    mf["candidates"] = [c for c in mf["candidates"] if c["cand_id"] == cid]
    mf["jobs"] = [j for j in mf["jobs"] if j["cand_id"] == cid]
    mf_path.write_text(json.dumps(mf, indent=2) + "\n", encoding="utf-8")

    pred_root = out_d / "af3_out_colab" / "mb_18_15d_pos_n624_and_iso1" / "val_af3"
    pos_json_p = Path(mf["jobs"][0]["states"]["pos_n624_a3g3f"])
    bare_json_p = Path(mf["jobs"][0]["states"]["bare_s4s5"])
    for st_p, is_pos in ((pos_json_p, True), (bare_json_p, False)):
        jdir = pred_root / st_p.stem
        jdir.mkdir(parents=True)
        cif_p = jdir / f"{st_p.stem}_model.cif"
        _build_synthetic_n624_or_n523_pdb(cif_p, broken_glycan=False, w11_59_engaged=is_pos, include_stem_tree=True)
        # Append chains C and D into synthetic CIF
        txt = cif_p.read_text(encoding="utf-8").splitlines()
        extra_rows = [
            "ATOM 500 C CA ALA C 1 20.000 0.000 0.000 1.00 0.00 1 C 1",
            "ATOM 501 C CA ALA D 1 25.000 0.000 0.000 1.00 0.00 1 D 1",
        ]
        cif_p.write_text("\n".join(txt[:-1] + extra_rows + ["#"]) + "\n", encoding="utf-8")
        chain_order = ["A", "B", "C", "D", "E", "G", "L"] if is_pos else ["A", "B", "C", "D"]
        n_tok = len(chain_order)
        mat = [[0.10] * n_tok for _ in range(n_tok)]
        if not is_pos:
            mat[0][1] = 0.28  # Track 15-D weak Sushi 4 anchor: 0.28 < 0.30 MUST PASS!
            mat[1][0] = 0.28
        else:
            mat[1][6] = 0.64  # B -> GAL L
            mat[6][1] = 0.64
        (jdir / f"{st_p.stem}_summary_confidences.json").write_text(
            json.dumps({"ptm": 0.85, "iptm": 0.55 if is_pos else 0.26, "ranking_score": 0.72, "chain_pair_iptm": mat}),
            encoding="utf-8",
        )
        pae_mat = [[1.5] * n_tok for _ in range(n_tok)]
        (jdir / f"{st_p.stem}_confidences.json").write_text(
            json.dumps({"atom_plddts": [90.0] * 12, "token_chain_ids": chain_order, "pae": pae_mat}),
            encoding="utf-8",
        )
        # Keep only matching edges in af3_json for synthetic CIF chains (A,E,G,L)
        if is_pos:
            (jdir / f"{st_p.stem}_data.json").write_text(
                json.dumps({
                    "name": st_p.stem,
                    "bondedAtomPairs": [
                        [["A", 51, "ND2"], ["E", 1, "C1"]],
                        [["E", 1, "O6"], ["G", 1, "C1"]],
                        [["E", 1, "O4"], ["F", 1, "C1"]],
                        [["F", 1, "O4"], ["H", 1, "C1"]],
                        [["H", 1, "O3"], ["P", 1, "C1"]],
                        [["P", 1, "O2"], ["I", 1, "C1"]],
                        [["I", 1, "O4"], ["L", 1, "C1"]],
                    ],
                }),
                encoding="utf-8",
            )
            pos_json_p.unlink()

    fake_fb_map = st_mod.FullBareStericMap(
        s4_ca=np.zeros((1, 3), dtype=np.float64),
        domain_heavy_xyz=np.zeros((0, 3), dtype=np.float64),
        s4_range=(549, 632),
        exclude_ranges=(),
        kdtree=None,
    )
    monkeypatch.setattr(w15.w14, "resolve_full_bare_cif", lambda _p: tmp_path / "fb.cif")
    monkeypatch.setattr(st_mod, "load_full_bare_steric_map", lambda *_a, **_kw: fake_fb_map)

    sc_out = tmp_path / "scores_15d.json"
    scored = w15.score_wave15_pred_dirs(
        manifest_json=mf_path,
        pred_dirs=[out_d / "af3_out_colab" / "mb_18_15d_pos_n624_and_iso1"],
        out_scores_json=sc_out,
    )
    assert scored["n_candidates"] == 1
    row = scored["results"][0]
    assert row["track"] == "track_15d_cctri_abc_099"
    assert row["evaluation"]["bare_iptm_limit"] == 0.30
    assert row["evaluation"]["bare_s4s5_ok"] is True
    assert row["states"]["pos_n624_a3g3f"]["ipSAE_gal_d4"] is not None
    assert row["states"]["pos_n624_a3g3f"]["per_gal_iptm"]["L"] == pytest.approx(0.64)


def test_track15d2_long_tether_cctri_099_emission_and_enqueuing(tmp_path: Path) -> None:
    """Verify Track 15-D2 emits 4 long-tether variants / 16 AF3 JSONs (0 Cys/Pro/sequon) and queues mb_20/mb_21 G4-first."""
    cands = w15.build_track15d2_candidates()
    assert len(cands) == 4
    expected = [
        ("w15_15d2_099_t4_s4b_n174a_l14_h15_cctri", "T4_s4b", 14, 15),
        ("w15_15d2_099_t4_s4b_n174a_l18_h16_cctri", "T4_s4b", 18, 16),
        ("w15_15d2_099_t4_s4b_r144s_l16_h16_cctri", "T4_s4b", 16, 16),
        ("w15_15d2_099_t2_s4b_r144s_l20_h18_cctri", "T2_s4b", 20, 18),
    ]
    for c, (cid, tier, l_len, h_len) in zip(cands, expected):
        assert c["cand_id"] == cid
        assert c["track"] == "track_15d2_cctri_abc_099"
        assert c["anchor_099_tier"] == tier
        assert c["anchor_linker_len"] == l_len
        assert c["cctri_hinge_len"] == h_len
        assert c["hygiene"]["n_cys"] == 0
        assert c["hygiene"]["n_pro_de_novo"] == 0
        assert c["hygiene"]["n_sequons"] == 0
        assert c["hygiene"]["hygiene_ok"] is True
        assert [b["chain_id"] for b in c["binder_chains"]] == ["B", "C", "D"]
        # Check exact sequences: Chain B=[099]-[Linker]-[Gal-3]-[Hinge]-[CC-Tri-A], C/D=[Gal-3]-[Hinge]-[CC-Tri-B/C]
        b_seq = c["binder_chains"][0]["sequence"]
        c_seq = c["binder_chains"][1]["sequence"]
        d_seq = c["binder_chains"][2]["sequence"]
        assert "C" not in b_seq + c_seq + d_seq
        assert not w15.SEQUON_RE.search(b_seq + c_seq + d_seq)
        assert b_seq.endswith(c["cctri_hinge_seq"] + w15.CC_TRI_ABC_SEQS["A"])
        assert c_seq.endswith(c["cctri_hinge_seq"] + w15.CC_TRI_ABC_SEQS["B"])
        assert d_seq.endswith(c["cctri_hinge_seq"] + w15.CC_TRI_ABC_SEQS["C"])
        assert c["anchor_linker_seq"] in b_seq
        assert c["msa_homolog_rows"] >= 300

    out_d = tmp_path / "w15d2_run"
    rep = w15.emit_track15d2_af3_minibatches(out_dir=out_d, enqueue=True)
    assert rep["n_candidates"] == 4
    assert rep["n_jsons"] == 16
    in_dir = Path(rep["inputs_dir"])
    assert in_dir.name == "track15d2_inputs"
    assert len(list(in_dir.rglob("*.json"))) == 16
    assert [b["batch"] for b in rep["batches"]] == [
        "mb_20_15d2_pos_n624_and_iso1",
        "mb_21_15d2_n523_and_bare",
    ]
    for b in rep["batches"]:
        assert b["priority"] == "high"
        assert b["n_jsons"] == 8
        assert b["gpu_waterfall"] == ["G4", "A100", "L4"]
        assert "H100" not in b["gpu_waterfall"]
        qfile = Path(b["enqueued_json"])
        assert qfile.exists()
        qspec = json.loads(qfile.read_text(encoding="utf-8"))
        assert qspec["priority"] == "high"
        assert qspec["gpu_waterfall"] == ["A100", "L4"]
    assert w15.resolve_wave15_md_gpu_waterfall() == ["G4", "A100", "L4"]
    with pytest.raises(ValueError, match="forbids"):
        w15.resolve_wave15_md_gpu_waterfall(["H100", "A100"])


def test_stage0_apo_size_calibrated_gates_and_partial_intra_scoring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `<90 aa` Stage-0 gate (pLDDT>=82, scRMSD<=2.0, pTM>=0.55), `15c1` protection (pTM>=0.75), & partial intra scoring."""
    from af3_hall import structure as st_mod

    def _write_ca_cif(path: Path, chain: str, coords: list[tuple[float, float, float]]) -> None:
        rows = [
            "data_ca",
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
        for idx, (x, y, z) in enumerate(coords, start=1):
            rows.append(f"ATOM {idx} C CA ALA {chain} {idx} {x:.3f} {y:.3f} {z:.3f} {idx} {chain}")
        rows.append("#")
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    bb_small = tmp_path / "bb_small.cif"
    pred_good = tmp_path / "pred_good.cif"
    pred_drift = tmp_path / "pred_drift.cif"
    base_pts = [(float(i), 0.0, 0.0) for i in range(67)]
    good_pts = [(float(i), 0.2 if i % 2 else -0.2, 0.0) for i in range(67)]
    drift_pts = [(float(i), 15.0 * (i % 3), 0.0) for i in range(67)]
    _write_ca_cif(bb_small, "Q", base_pts)
    _write_ca_cif(pred_good, "A", good_pts)
    _write_ca_cif(pred_drift, "A", drift_pts)

    ev_pass = w15.evaluate_stage0_apo_candidate(
        recipe_name="15b2_s4_miniprotein",
        seq_len=67,
        summary_json={"ptm": 0.60},
        confidences_json={"atom_plddts": [84.0] * 67},
        pred_cif=pred_good,
        backbone_cif=bb_small,
        design_chain="Q",
    )
    assert ev_pass["passed"] is True and ev_pass["apo_scrmsd_A"] <= 2.0

    # High pLDDT + pTM>=0.55 but scRMSD>>2.0 (046_r144s failure mode) MUST reject!
    ev_drift = w15.evaluate_stage0_apo_candidate(
        recipe_name="15b2_s4_miniprotein",
        seq_len=67,
        summary_json={"ptm": 0.61},
        confidences_json={"atom_plddts": [90.3] * 67},
        pred_cif=pred_drift,
        backbone_cif=bb_small,
        design_chain="Q",
    )
    assert ev_drift["passed"] is False and ev_drift["scrmsd_ok"] is False

    # Low pLDDT (<82) rejects even when scRMSD<=2.0 & pTM>=0.55
    ev_low_pl = w15.evaluate_stage0_apo_candidate(
        recipe_name="15b2_s4_miniprotein",
        seq_len=67,
        summary_json={"ptm": 0.65},
        confidences_json={"atom_plddts": [80.0] * 67},
        pred_cif=pred_good,
        backbone_cif=bb_small,
        design_chain="Q",
    )
    assert ev_low_pl["passed"] is False and ev_low_pl["plddt_ok"] is False

    # 15c1 (168 aa): 0.77 >= 0.75 passes while 0.72 < 0.75 fails
    bb_15c = tmp_path / "bb_15c.cif"
    pred_15c = tmp_path / "pred_15c.cif"
    pts_15c = [(float(i), 0.0, 0.0) for i in range(168)]
    _write_ca_cif(bb_15c, "B", pts_15c)
    _write_ca_cif(pred_15c, "A", pts_15c)
    ev_15c_ok = w15.evaluate_stage0_apo_candidate(
        recipe_name="15c1_loop54_57",
        seq_len=168,
        summary_json={"ptm": 0.77},
        confidences_json={"atom_plddts": [84.0] * 168},
        pred_cif=pred_15c,
        backbone_cif=bb_15c,
        design_chain="B",
    )
    ev_15c_low = w15.evaluate_stage0_apo_candidate(
        recipe_name="15c1_loop54_57",
        seq_len=168,
        summary_json={"ptm": 0.72},
        confidences_json={"atom_plddts": [84.0] * 168},
        pred_cif=pred_15c,
        backbone_cif=bb_15c,
        design_chain="B",
    )
    assert ev_15c_ok["passed"] is True
    assert ev_15c_low["passed"] is False

    # Partial-counterscreen scoring bug regression (`15d2` scheduling ONLY iso1 must NOT require unscheduled a3g0f/a3g1f/iso2)
    cid = "w15_15d2_mock_partial"
    in_dir = tmp_path / "in_15d2"
    in_dir.mkdir()
    pos_j = in_dir / f"{cid}_pos_n624_a3g3f.json"
    iso1_j = in_dir / f"{cid}_n624_a4g2f_iso1.json"
    for jp in (pos_j, iso1_j):
        jp.write_text(json.dumps({"name": jp.stem, "bondedAtomPairs": []}), encoding="utf-8")
    mf_p = tmp_path / "mf_15d2.json"
    mf_p.write_text(
        json.dumps(
            {
                "candidates": [{"cand_id": cid, "track": "track_15d2_cctri_abc_099", "topology": "cc_tri_abc", "length": 400, "hygiene": {"n_cys": 0}, "binder_chain_ids": ["B", "C", "D"]}],
                "jobs": [{"cand_id": cid, "hygiene": {"n_cys": 0}, "states": {"pos_n624_a3g3f": str(pos_j), "n624_a4g2f_iso1": str(iso1_j)}}],
            }
        ),
        encoding="utf-8",
    )
    pred_d = tmp_path / "pred_15d2"
    for stem in (pos_j.stem, iso1_j.stem):
        jd = pred_d / stem
        jd.mkdir(parents=True)
        (jd / f"{stem}_model.cif").write_text("data_mock\n#\n", encoding="utf-8")
        (jd / f"{stem}_summary_confidences.json").write_text(json.dumps({"ptm": 0.8, "iptm": 0.5}), encoding="utf-8")
        (jd / f"{stem}_confidences.json").write_text(json.dumps({"atom_plddts": [90.0]}), encoding="utf-8")

    fake_fb = st_mod.FullBareStericMap(
        s4_ca=np.zeros((1, 3), dtype=np.float64),
        domain_heavy_xyz=np.zeros((0, 3), dtype=np.float64),
        s4_range=(549, 632),
        exclude_ranges=(),
        kdtree=None,
    )
    monkeypatch.setattr(w15.w14, "resolve_full_bare_cif", lambda _p: tmp_path / "fb.cif")
    monkeypatch.setattr(st_mod, "load_full_bare_steric_map", lambda *_a, **_kw: fake_fb)
    monkeypatch.setattr(w15.w14b, "extract_af3_confidence_metrics", lambda *_a, **_kw: {"ptm": 0.8, "iptm": 0.5, "binder_plddt": 90.0})

    def _fake_score_complex(**kw: Any) -> dict[str, Any]:
        st_nm = kw["state_name"]
        if st_nm == "pos_n624_a3g3f":
            return {
                "ecoli_cys_ok": True,
                "n_broken_glycan_bonds": 0,
                "full_bare_clash_3A": 0,
                "holo_prot_clash_22a": 0,
                "n_gals_engaged_c45": 3,
                "core_fuc_c45": 0,
                "gal_iptm_mean": 0.70,
                "per_gal_iptm": {"L": 0.7, "M": 0.7, "N": 0.7},
                "w11_59": {"w11_59_n_gals_pass": 3, "w11_59_core_fuc_c45": 0, "core_cf_c45": 0},
            }
        return {
            "ecoli_cys_ok": True,
            "n_broken_glycan_bonds": 0,
            "n_gals_engaged_c45": 2,
            "core_fuc_c45": 0,
            "per_gal_iptm": {"L": 0.60, "M": 0.58, "N": 0.0},
            "gal_c45": {"L": 10, "M": 10, "N": 0},
            "w11_59": {},
        }

    monkeypatch.setattr(w15, "score_wave15_complex", _fake_score_complex)
    sc_out = tmp_path / "sc_partial.json"
    rep = w15.score_wave15_pred_dirs(manifest_json=mf_p, pred_dirs=[pred_d], out_scores_json=sc_out)
    ev_partial = rep["results"][0]["evaluation"]
    assert ev_partial["intra_selectivity_checked"] is True
    assert ev_partial["intra_per_state"] == {"n624_a4g2f_iso1": True}
    assert ev_partial["intra_selectivity_ok"] is True
    assert ev_partial["wave15_gate_pass"] is True


def test_core_preserving_polar_bias_and_rfd4_native_rescue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Buried core residues (`Cβ_neighbors >= 8`) receive 0.0 hydrophobic bias; RFD4 native + SolubleMPNN both included."""
    bb_pdb = tmp_path / "core_vs_surface.pdb"
    lines: list[str] = []
    serial = 1

    def _add_res(chain: str, rid: int, res3: str, ca_xyz: tuple[float, float, float], cb_xyz: tuple[float, float, float]) -> None:
        nonlocal serial
        for an, (x, y, z) in (("CA", ca_xyz), ("CB", cb_xyz)):
            lines.append(f"ATOM  {serial:5d}  {an:<3s} {res3:>3s} {chain}{rid:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C")
            serial += 1

    # Target Chain A placed near BOTH the buried core cluster (<=5.5 A!) and surface interface residues
    _add_res("A", 589, "SER", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    _add_res("A", 590, "GLU", (0.0, 50.0, 0.0), (0.0, 50.0, 0.0))
    _add_res("A", 591, "ARG", (0.0, 100.0, 0.0), (0.0, 100.0, 0.0))

    # Residues 1..10: tight buried hydrophobic core cluster (10 residues within 4.5 A of each other -> >=9 Cβ neighbors!)
    # Placed at x=4.0 A (<= 5.5 A from A:589!) so the old 8.0 A bug would have stripped all 10!
    core_offsets = [
        (3.5, 0.0, 0.0),
        (4.2, 1.0, 0.0),
        (4.2, -1.0, 0.0),
        (4.2, 0.0, 1.0),
        (4.2, 0.0, -1.0),
        (4.8, 1.0, 1.0),
        (4.8, -1.0, 1.0),
        (4.8, 1.0, -1.0),
        (4.8, -1.0, -1.0),
        (6.0, 0.0, 0.0),
    ]
    for rid, pos in enumerate(core_offsets, start=1):
        _add_res("Q", rid, "LEU", pos, pos)

    # Residues 11..12: genuinely surface-exposed interface residues (< 8 Cβ neighbors AND <= 5.5 A from A:590)
    _add_res("Q", 11, "GLU", (4.2, 50.0, 0.0), (4.2, 50.0, 0.0))
    _add_res("Q", 12, "LYS", (5.0, 50.0, 2.0), (5.0, 50.0, 2.0))

    # Residue 13: surface-exposed intermediate residue (6.8 A from A:591 -> outside 5.5 A cutoff, 0.0 bias!)
    _add_res("Q", 13, "ASP", (6.8, 100.0, 0.0), (6.8, 100.0, 0.0))
    lines.append("END")
    bb_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")

    bias_json = tmp_path / "fixed_bias.json"
    meta = w15.build_polar_interface_mpnn_inputs(
        bb_pdb,
        design_chain="Q",
        target_chain="A",
        out_bias_json=bias_json,
    )
    bias_map = json.loads(bias_json.read_text(encoding="utf-8"))
    # Every buried core residue (Q1..Q10, Cβ_neighbors >= 8) MUST have 0.0 hydrophobic bias!
    for core_rid in range(1, 11):
        assert f"Q{core_rid}" not in bias_map
    # Surface-exposed interface residues (Q11, Q12) get -2.0 hydrophobic bias; 6.8 A residue Q13 gets 0.0!
    assert set(bias_map.keys()) == {"Q11", "Q12"}
    assert meta["n_buried_protected_res"] == 10
    assert meta["n_buried_near_target_protected"] >= 5
    assert "Q13" not in bias_map

    # Verify SolubleMPNN CLI builder + RFD4 native sequence inclusion in parse_mpnn_clean_candidates
    sol_cmd = w15.build_polar_solublempnn_cmd(
        pdb_path=bb_pdb,
        out_dir=tmp_path / "sol_out",
        design_chain="Q",
        bias_json_path=bias_json,
    )
    assert sol_cmd[sol_cmd.index("--model_type") + 1] == "soluble_mpnn"
    assert sol_cmd[sol_cmd.index("--omit_AA") + 1] == "CP"
    assert "--checkpoint_soluble_mpnn" in sol_cmd

    s4_nat = "EKEQKRDQSKETEQKRSQEDKEQKRDSKEQDKRESKTEQKRDQSKETEQKRSQEDKEQKRDQSKEL"
    s4_sol = "DKEQKRDQSKETEQKRSQEDKEQKRDSKEQDKRESKTEQKRDQSKETEQKRSQEDKEQKRDQSKEK"
    s4_nat_bad_pro = "P" + s4_nat[1:]
    fa_p = tmp_path / "test_with_native.fa"
    fa_p.write_text(
        f">native_bb, T=0.2\nAAAAA:{s4_nat}\n"
        f">native_bb, id=1, T=0.2, overall_confidence=0.65\nAAAAA:{s4_sol}\n",
        encoding="utf-8",
    )
    parsed = w15.parse_mpnn_clean_candidates(fa_p, expected_len=len(s4_nat), include_native=True, seq_source="soluble_mpnn")
    assert [r["sequence"] for r in parsed] == [s4_nat, s4_sol]
    assert parsed[0]["is_rfd4_native"] is True and parsed[0]["seq_source"] == "rfd4_native"
    assert parsed[1]["seq_source"] == "soluble_mpnn"

    # Extract directly from CIF rejects Pro/Cys native and accepts clean 0/0/0 native
    cif_bad = tmp_path / "nat_bad.cif"
    cif_ok = tmp_path / "nat_ok.cif"
    for cp, sq in ((cif_bad, s4_nat_bad_pro), (cif_ok, s4_nat)):
        rows = [
            "data_nat",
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
        for idx_r, aa1 in enumerate(sq, start=1):
            res3 = w15.AA1_TO_3[aa1]
            rows.append(f"ATOM {idx_r} C CA {res3} Q {idx_r} {idx_r * 1.5:.3f} 0.000 0.000 {idx_r} Q")
        rows.append("#")
        cp.write_text("\n".join(rows) + "\n", encoding="utf-8")
    assert w15.extract_rfd4_native_candidate(cif_bad, design_chain="Q") is None
    nat_ok = w15.extract_rfd4_native_candidate(cif_ok, design_chain="Q")
    assert nat_ok is not None and nat_ok["sequence"] == s4_nat and nat_ok["is_rfd4_native"] is True


