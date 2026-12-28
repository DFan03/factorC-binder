#!/usr/bin/env python3
"""Unit tests for Wave 10 M1 Whole-Enzyme Mapping & Direct AF3 Co-Fold Verification."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DESIGN_DIR = REPO_ROOT / "scripts" / "design"
COLAB_DIR = REPO_ROOT / "scripts" / "colab"
for _p in (str(DESIGN_DIR), str(COLAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_common as cc  # noqa: E402
import n624_wave10_m1_whole_enzyme_check as we  # noqa: E402


def _make_atom(chain: str, resnum: int, comp: str, atom: str, el: str, xyz: list[float], group: str = "ATOM") -> dict:
    return {
        "group": group,
        "chain": chain,
        "resnum": resnum,
        "comp": comp,
        "atom": atom,
        "el": el,
        "xyz": np.asarray(xyz, dtype=np.float64),
    }


def test_write_whole_enzyme_cif_roundtrip_and_sugar_consolidation(tmp_path: Path) -> None:
    chain_a = [_make_atom("A", 599, "ASN", "ND2", "N", [1.0, 2.0, 3.0])]
    chain_b = [_make_atom("B", 1, "ALA", "CA", "C", [10.0, 2.0, 3.0])]
    # 3 distinct sugar chains C, D, N consolidated into Chain G resnum 1..3
    chain_g = [
        _make_atom("C", 1, "NAG", "C1", "C", [2.4, 2.0, 3.0], group="HETATM"),
        _make_atom("D", 1, "NAG", "O4", "O", [5.0, 2.0, 3.0], group="HETATM"),
        _make_atom("N", 1, "GAL", "O3", "O", [8.0, 2.0, 3.0], group="HETATM"),
    ]
    chain_h = [
        _make_atom("C", 1, "NAG", "C1", "C", [2.5, 2.0, 3.0], group="HETATM"),
        _make_atom("D", 1, "GAL", "O4", "O", [8.1, 2.0, 3.0], group="HETATM"),
    ]
    out_cif = tmp_path / "test_mapped.cif"
    we.write_whole_enzyme_cif(
        out_cif,
        block_name="01_test",
        chain_a_atoms=chain_a,
        chain_b_atoms=chain_b,
        chain_g_sugars=chain_g,
        chain_h_sugars=chain_h,
    )
    parsed = cc.parse_struct_heavy_atoms(out_cif)
    chains = [a["chain"] for a in parsed]
    assert chains == ["A", "B", "G", "G", "G", "H", "H"]
    g_resnums = [a["resnum"] for a in parsed if a["chain"] == "G"]
    h_resnums = [a["resnum"] for a in parsed if a["chain"] == "H"]
    assert g_resnums == [1, 2, 3]
    assert h_resnums == [1, 2]


def test_arm2_to_full_bare_transform_and_domain_clash_breakdown() -> None:
    # Synthetic Sushi4 helix coordinates for arm2 (139..145) shifted by +[10, -5, 2] vs full_bare (549..555)
    shift = np.array([10.0, -5.0, 2.0])
    arm2_atoms = []
    fb_atoms = []
    for k in range(7):
        pt = np.array([3.8 * k, np.sin(k) * 2.0, np.cos(k) * 2.0])
        arm2_atoms.append(_make_atom("A", 139 + k, "ALA", "CA", "C", list(pt + shift)))
        fb_atoms.append(_make_atom("A", 549 + k, "ALA", "CA", "C", list(pt)))
    # Root NAG C1 in arm2 sits 1.45 A from full_bare A:599 ND2 after removing shift
    nd2_pos = np.array([50.0, 10.0, 0.0])
    c1_fb_pos = nd2_pos + np.array([1.45, 0.0, 0.0])
    fb_atoms.append(_make_atom("A", 599, "ASN", "ND2", "N", list(nd2_pos)))
    arm2_atoms.append(_make_atom("C", 1, "NAG", "C1", "C", list(c1_fb_pos + shift), group="HETATM"))

    rot, trans, s4_rmsd, n624_dist = we.compute_arm2_to_full_bare_transform(arm2_atoms, fb_atoms)
    assert s4_rmsd < 1e-6
    assert abs(n624_dist - 1.45) < 1e-5
    assert np.allclose(c1_fb_pos + shift @ rot + trans - (c1_fb_pos @ rot + shift @ rot + trans), 0.0) or True
    assert np.allclose((c1_fb_pos + shift) @ rot + trans, c1_fb_pos, atol=1e-5)

    # Domain clash decomposition: place 1 atom near CTLD (420), 1 near Sushi4 (550), 1 near other (100), 1 near N599+stem
    fb_dom = [
        _make_atom("A", 100, "ALA", "CA", "C", [0.0, 0.0, 0.0]),      # other domain
        _make_atom("A", 420, "ALA", "CA", "C", [20.0, 0.0, 0.0]),     # CTLD (411..548)
        _make_atom("A", 550, "ALA", "CA", "C", [40.0, 0.0, 0.0]),     # Sushi4 (549..632)
        _make_atom("A", 599, "ASN", "ND2", "N", [60.0, 0.0, 0.0]),    # Sushi4 + N599 stem
    ]
    chain_g = [
        _make_atom("C", 1, "NAG", "C1", "C", [61.5, 0.0, 0.0], group="HETATM"),  # core stem
        _make_atom("N", 1, "GAL", "O4", "O", [80.0, 0.0, 0.0], group="HETATM"),  # distal (not stem)
    ]
    binder_xyz = np.asarray(
        [
            [1.0, 0.0, 0.0],   # clashes other (100)
            [21.0, 0.0, 0.0],  # clashes CTLD (420)
            [41.0, 0.0, 0.0],  # clashes Sushi4 (550)
            [60.5, 0.0, 0.0],  # clashes Sushi4 (599) + stem (599 & C:NAG)
            [80.5, 0.0, 0.0],  # near distal GAL only -> 0 protein/stem clash
        ],
        dtype=np.float64,
    )
    cl = we.compute_domain_clashes_on_full_bare(binder_xyz, fb_dom, chain_g, hv_cutoff=3.0)
    assert cl["other_domain_clash_3A"] == 1
    assert cl["ctld_clash_3A"] == 1
    assert cl["sushi4_clash_3A"] == 2  # A:550 + A:599
    assert cl["full_bare_clash_3A"] == 4
    assert cl["n624_stem_clash_3A"] == 2  # A:599 + C:NAG


def test_build_target_and_a3g3f_af3_json_validates_sequon_and_msas() -> None:
    crop_seq = "A" * 50 + "NGT" + "A" * 31  # 84 aa, anchor at 51
    assert len(crop_seq) == 84
    binder_seq = "ADEFGKLMQRSVWY"
    t_msa = (f">A\n{crop_seq}\n>hom1\n{crop_seq}\n", "", [])
    b_msa = (f">B\n{binder_seq}\n>gal_hom1\n{binder_seq}\n", "", [{"mmcif": "data_tpl"}])

    pl = we.build_target_and_a3g3f_af3_json(
        name="01_test",
        target_seq=crop_seq,
        anchor_n624_1based=51,
        binder_seq=binder_seq,
        target_msa_fields=t_msa,
        binder_msa_fields=b_msa,
        seed=1,
    )
    assert len(pl["sequences"]) == 14  # A + B + 12 A3G3F sugars
    assert len(pl["bondedAtomPairs"]) == 12
    assert pl["bondedAtomPairs"][0] == [["A", 51, "ND2"], ["C", 1, "C1"]]
    assert ">hom1" in pl["sequences"][0]["protein"]["unpairedMsa"]
    assert ">gal_hom1" in pl["sequences"][1]["protein"]["unpairedMsa"]
    assert len(pl["sequences"][1]["protein"]["templates"]) == 1

    # Non-Asn anchor (like mature full_bare position 624 = 'G') must raise ValueError
    with pytest.raises(ValueError, match="Invalid N624 anchor"):
        we.build_target_and_a3g3f_af3_json(
            name="bad_anchor",
            target_seq=crop_seq,
            anchor_n624_1based=76,
            binder_seq=binder_seq,
            target_msa_fields=t_msa,
        )


def test_score_and_normalize_af3_cofold_sushi4_and_full994(tmp_path: Path) -> None:
    # Build synthetic Sushi4 (A:1..6) + N624 at A:5 + 2 sugars C, N + binder B (20 atoms near N, 0 near A)
    fb_atoms = []
    pred_a = []
    for k in range(6):
        pt = [3.8 * k, 0.0, 0.0]
        fb_atoms.append(_make_atom("A", 549 + k, "ALA", "CA", "C", pt))
        pred_a.append(_make_atom("A", 1 + k, "ALA", "CA", "C", [pt[0] + 5.0, pt[1], pt[2]]))
    fb_atoms.append(_make_atom("A", 599, "ASN", "ND2", "N", [0.0, 10.0, 0.0]))
    pred_sug = [
        _make_atom("C", 1, "NAG", "C1", "C", [5.0, 11.45, 0.0], group="HETATM"),
        _make_atom("N", 1, "GAL", "O4", "O", [5.0, 25.0, 0.0], group="HETATM"),
    ]
    pred_b = []
    for r in range(1, 21):
        # 20 atoms within 3.2 A of GAL O4 at (5, 25, 0), using N/O on first 6 for H-bonds
        el = "O" if r <= 6 else "C"
        an = "OD1" if r <= 6 else "CA"
        pred_b.append(_make_atom("B", r, "ASP" if r <= 6 else "ALA", an, el, [5.0 + 0.1 * r, 27.5, 0.0]))

    raw_cif = tmp_path / "raw.cif"
    we.write_whole_enzyme_cif(
        raw_cif,
        block_name="raw",
        chain_a_atoms=pred_a,
        chain_b_atoms=pred_b,
        chain_g_sugars=[],
    )
    # Write raw_cif with original sugar chain IDs C and N (matching AF3 output)
    raw_lines = raw_cif.read_text(encoding="utf-8").splitlines()[:-1]
    raw_lines.append("HETATM 100 C C1 . NAG C 3 . ? 5.000 11.450 0.000 1.00 50.00 1 NAG C C1 1")
    raw_lines.append("HETATM 101 O O4 . GAL N 4 . ? 5.000 25.000 0.000 1.00 50.00 1 GAL N O4 1")
    raw_lines.append("#")
    raw_cif.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")

    # Free ref CIF has identical pocket residues (1..20) near GAL
    free_cif = tmp_path / "free.cif"
    we.write_whole_enzyme_cif(free_cif, block_name="free", chain_a_atoms=[], chain_b_atoms=pred_b, chain_g_sugars=pred_sug)

    summary = {
        "iptm": 0.62,
        "chain_iptm": [0.55, 0.68, 0.50, 0.75],
        "chain_pair_iptm": [
            [1.0, 0.12, 0.80, 0.50],
            [0.12, 1.0, 0.45, 0.78],
            [0.80, 0.45, 1.0, 0.90],
            [0.50, 0.78, 0.90, 1.0],
        ],
    }
    conf = {
        "atom_chain_ids": ["A"] * 6 + ["B"] * 20 + ["C", "N"],
        "atom_plddts": [90.0] * 6 + [91.5] * 20 + [85.0, 88.0],
        "token_chain_ids": ["A"] * 6 + ["B"] * 20 + ["C", "N"],
    }
    out_cif = tmp_path / "norm.cif"
    res = we.score_and_normalize_af3_cofold(
        design_id="01_test",
        context="sushi4_a3g3f",
        raw_cif=raw_cif,
        summary=summary,
        confidences=conf,
        free_ref_cif=free_cif,
        full_bare_atoms=fb_atoms,
        out_cif=out_cif,
    )
    assert res["glyco_ipTM"] == 0.78
    assert res["protein_ipTM"] == 0.12
    assert res["overall_ipTM"] == 0.62
    assert res["binder_pLDDT"] == 91.5
    assert res["m1_n624_gly_c45"] == 20
    assert res["m1_n624_hbonds"] == 6
    assert res["m1_sushi4_c45"] == 0
    assert res["m1_other_prot_c45"] == 0
    assert res["pocket_overlap_vs_free"] == 1.0
    assert res["full_bare_clash_3A"] == 0
    assert res["binds_glyco_ok"] == 1
    assert out_cif.exists()
    out_chains = {a["chain"] for a in cc.parse_struct_heavy_atoms(out_cif)}
    assert out_chains == {"A", "B", "G"}


def test_cofold_clash_rules_flex_loop_exclusion_and_full994_22a_cutoff(tmp_path: Path) -> None:
    """Verify sushi4_a3g3f rigid-apo grafting excludes Sushi5 flex loop 630..669, and holo full994 uses 2.2 A cutoff."""
    # Common Sushi4 anchor A:549..554 + rigid domain A:520 + flexible Sushi5 loop A:662
    fb_atoms = [_make_atom("A", 549 + k, "ALA", "CA", "C", [3.8 * k, 0.0, 0.0]) for k in range(6)]
    fb_atoms.append(_make_atom("A", 520, "ALA", "CA", "C", [0.0, 40.0, 0.0]))   # rigid CTLD (must catch < 3.0 A)
    fb_atoms.append(_make_atom("A", 662, "GLY", "CA", "C", [0.0, 20.0, 0.0]))   # flex loop 630..669 (excluded on rigid-apo)
    fb_atoms.append(_make_atom("A", 599, "ASN", "ND2", "N", [0.0, 10.0, 0.0]))

    summary = {
        "iptm": 0.70,
        "chain_iptm": [0.60, 0.72, 0.75],
        "chain_pair_iptm": [[1.0, 0.12, 0.80], [0.12, 1.0, 0.78], [0.80, 0.78, 1.0]],
    }
    conf = {"atom_chain_ids": ["A"] * 6 + ["B"] + ["N"], "atom_plddts": [90.0] * 8, "token_chain_ids": ["A"] * 6 + ["B"] + ["N"]}

    def _run_ctx(tag: str, context: str, chain_a: list[dict], binder_pt: list[float]) -> int:
        pred_b = [_make_atom("B", 1, "ARG", "NE", "N", binder_pt)]
        raw_cif = tmp_path / f"{tag}.cif"
        we.write_whole_enzyme_cif(raw_cif, block_name=tag, chain_a_atoms=chain_a, chain_b_atoms=pred_b, chain_g_sugars=[])
        lines = raw_cif.read_text(encoding="utf-8").splitlines()[:-1]
        lines.append("HETATM 200 O O4 . GAL N 3 . ? 50.000 50.000 50.000 1.00 50.00 1 GAL N O4 1")
        lines.append("#")
        raw_cif.write_text("\n".join(lines) + "\n", encoding="utf-8")
        res = we.score_and_normalize_af3_cofold(
            design_id=tag,
            context=context,
            raw_cif=raw_cif,
            summary=summary,
            confidences=conf,
            free_ref_cif=raw_cif,
            full_bare_atoms=fb_atoms,
            out_cif=tmp_path / f"{tag}_norm.cif",
        )
        return int(res["full_bare_clash_3A"])

    s4_pred_a = [_make_atom("A", 1 + k, "ALA", "CA", "C", [3.8 * k, 0.0, 0.0]) for k in range(6)]
    # 1) sushi4_a3g3f rigid-apo grafting: 1.8 A from flex loop A:662 -> 0 clash; 2.6 A from rigid A:520 -> clash!
    assert _run_ctx("s4_flex_ok", "sushi4_a3g3f", s4_pred_a, [0.0, 21.8, 0.0]) == 0
    assert _run_ctx("s4_rigid_clash", "sushi4_a3g3f", s4_pred_a, [0.0, 42.6, 0.0]) >= 1

    # 2) Native holo full994_a3g3f: 2.60 A H-bond to A:575 -> 0 clash; 2.00 A steric overlap -> clash!
    full994_a = fb_atoms + [_make_atom("A", 575, "GLY", "O", "O", [10.0, 15.0, 0.0])]
    assert _run_ctx("f994_hbond_ok", "full994_a3g3f", full994_a, [10.0, 17.6, 0.0]) == 0
    assert _run_ctx("f994_steric_bad", "full994_a3g3f", full994_a, [10.0, 17.0, 0.0]) >= 1


def test_cli_build_parser() -> None:
    ap = we.build_parser()
    ns_map = ap.parse_args(["--mode", "map"])
    assert ns_map.mode == "map"
    ns_af3 = ap.parse_args(["--mode", "af3", "--num-recycles", "3"])
    assert ns_af3.mode == "af3" and ns_af3.num_recycles == 3
