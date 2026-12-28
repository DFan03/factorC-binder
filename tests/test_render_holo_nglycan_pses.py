"""Mocked unit tests for scripts/render_holo_nglycan_pses.py."""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import render_holo_nglycan_pses as rhn  # noqa: E402


def _write_min_cif(path: Path, include_his6: bool = False, broken_bond: bool = False) -> None:
    cols = [
        "_atom_site.group_PDB",
        "_atom_site.auth_asym_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_atom_id",
        "_atom_site.auth_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
    ]
    rows = []
    # Chain A ASN 51 ND2
    rows.append(("ATOM", "A", "ASN", "ND2", "51", "0.0", "0.0", "0.0"))
    # Chain B binder (with or without His6)
    res_b = ["ALA", "SER"] + (["HIS"] * 6 if include_his6 else ["GLY", "VAL"])
    for idx, res in enumerate(res_b, start=1):
        rows.append(("ATOM", "B", res, "CA", str(idx), str(float(idx)), "1.0", "1.0"))
    # Canonical 12-sugar links placed at 1.4 A chain unless broken_bond
    coords = {
        ("E", "C1"): (1.4, 0.0, 0.0),
        ("E", "O4"): (2.4, 0.0, 0.0),
        ("E", "O6"): (2.4, 1.0, 0.0),
        ("F", "C1"): (3.8, 0.0, 0.0),
        ("F", "O4"): (4.8, 0.0, 0.0),
        ("G", "C1"): (3.8, 1.0, 0.0),
        ("H", "C1"): (6.2, 0.0, 0.0),
        ("H", "O3"): (7.2, 0.0, 0.0),
        ("H", "O6"): (7.2, 1.0, 0.0),
        ("I", "C1"): (8.6, 0.0, 0.0),
        ("I", "O2"): (9.6, 0.0, 0.0),
        ("I", "O4"): (9.6, 1.0, 0.0),
        ("J", "C1"): (8.6, 1.0, 0.0),
        ("J", "O2"): (9.6, 2.0, 0.0),
        ("K", "C1"): (11.0, 0.0, 0.0),
        ("K", "O4"): (12.0, 0.0, 0.0),
        ("L", "C1"): (11.0, 1.0, 0.0),
        ("L", "O4"): (12.0, 1.0, 0.0),
        ("M", "C1"): (11.0, 2.0, 0.0),
        ("M", "O4"): (12.0, 2.0, 0.0),
        ("N", "C1"): (13.4, 0.0, 0.0),
        ("O", "C1"): (13.4, 1.0, 0.0),
        ("P", "C1"): (13.4, 2.0, 0.0),
    }
    if broken_bond:
        coords[("N", "C1")] = (50.0, 0.0, 0.0)
    sugar_comp = {
        "E": "NAG", "F": "NAG", "G": "FUC", "H": "BMA", "I": "MAN", "J": "MAN",
        "K": "NAG", "L": "NAG", "M": "NAG", "N": "GAL", "O": "GAL", "P": "GAL",
    }
    for (ch, atom), (x, y, z) in coords.items():
        rows.append(("HETATM", ch, sugar_comp[ch], atom, "1", f"{x:.1f}", f"{y:.1f}", f"{z:.1f}"))
    lines = ["data_test", "loop_"] + cols + [" ".join(r) for r in rows]
    path.write_text("\n".join(lines) + "\n")


def test_parse_and_histag_guard(tmp_path: Path) -> None:
    clean_cif = tmp_path / "clean.cif"
    _write_min_cif(clean_cif, include_his6=False, broken_bond=False)
    seqs, max_bond = rhn.parse_cif_chains_and_bonds(clean_cif)
    assert rhn.check_no_histag(seqs) == []
    assert max_bond == pytest.approx(1.4, abs=1e-3)

    his_cif = tmp_path / "his.cif"
    _write_min_cif(his_cif, include_his6=True, broken_bond=False)
    seqs_his, _ = rhn.parse_cif_chains_and_bonds(his_cif)
    assert rhn.check_no_histag(seqs_his) == ["B"]

    torn_cif = tmp_path / "torn.cif"
    _write_min_cif(torn_cif, include_his6=False, broken_bond=True)
    _, max_torn = rhn.parse_cif_chains_and_bonds(torn_cif)
    assert max_torn > 10.0


def test_find_canonical_gal3c_pocket_resis() -> None:
    gal3_core = "IALDFQRGNDVAFHFNPRFNENNRRVIVSATKLDNNWGREERQ"
    seqs = {
        "B": "GR" + gal3_core + "AA",       # R144 at index 2 (1-based)
        "C": gal3_core + "AA",              # starts at IALDF -> no R144
        "D": "AAAA",                        # no Gal-3C motif
    }
    res = rhn.find_canonical_gal3c_pocket_resis(seqs)
    assert res["B"] == {
        "R144": 2, "H158": 16, "N160": 18, "R162": 20,
        "N174": 32, "W181": 39, "E184": 42,
    }
    assert res["C"] == {
        "H158": 14, "N160": 16, "R162": 18,
        "N174": 30, "W181": 37, "E184": 40,
    }
    assert "D" not in res


def test_render_single_pse_rejects_histag_and_verifies_mocked_pymol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    full_cif = tmp_path / "full.cif"
    full_cif.write_text("data_full\n")
    his_cif = tmp_path / "his.cif"
    _write_min_cif(his_cif, include_his6=True)

    fake_cmd = MagicMock()
    fake_pymol = MagicMock(cmd=fake_cmd)
    monkeypatch.setitem(sys.modules, "pymol", fake_pymol)

    bad_target = rhn.RenderTarget("bad.pse", his_cif, "bad", "has histag")
    with pytest.raises(ValueError, match="His-tag"):
        rhn.render_single_pse(bad_target, tmp_path / "out", full_bare_cif=full_cif)

    clean_cif = tmp_path / "clean.cif"
    _write_min_cif(clean_cif, include_his6=False)
    fake_cmd.get_names.return_value = [
        "factorC_full994_below",
        "factorC_sushi45_N624_glycan",
        "binder_trimer",
        "hbonds_binder_glycan",
        "hbonds_trimer_BC",
        "hbonds_trimer_CD",
    ]
    fake_cmd.get_object_list.return_value = [
        "factorC_full994_below",
        "factorC_sushi45_N624_glycan",
        "binder_trimer",
    ]
    fake_cmd.get_chains.return_value = ["A"]
    fake_cmd.get_fastastr.return_value = ">A\nMASN\n"
    fake_cmd.distance.side_effect = (
        lambda name, *_args, **_kwargs: 0.0 if name == "hbonds_trimer_BD" else 2.9
    )

    def _count_atoms(sel: str) -> int:
        if "factorC_full994_below and name CA" in sel:
            return 994
        if "rep sticks" in sel:
            return 84
        if "resn" in sel:
            return 146
        return 12

    fake_cmd.count_atoms.side_effect = _count_atoms

    good_target = rhn.RenderTarget("good.pse", clean_cif, "good", "clean holo")
    res = rhn.render_single_pse(good_target, tmp_path / "out", full_bare_cif=full_cif)
    assert res["his_chains"] == 0
    assert res["sugars_enabled"] == 146
    assert res["protein_below_enabled"] is True
    assert res["binder_sidechain_sticks"] == 84
    assert res["hbond_objects"] == [
        "hbonds_binder_glycan",
        "hbonds_trimer_BC",
        "hbonds_trimer_CD",
    ]

    show_calls = [c.args for c in fake_cmd.show.call_args_list]
    assert ("sticks", "sel_trimer_interface and (sidechain or name CA) and not hydrogens") in show_calls
    assert ("sticks", "sel_glycan_pocket and (sidechain or name CA) and not hydrogens") in show_calls
    fake_cmd.delete.assert_any_call("hbonds_trimer_BD")
    fake_cmd.set.assert_any_call("cartoon_side_chain_helper", 1)

    # Verify reload guard fails if binder side-chain sticks are missing
    fake_cmd.count_atoms.side_effect = (
        lambda sel: 0 if "rep sticks" in sel else (994 if "name CA" in sel else 146)
    )
    with pytest.raises(RuntimeError, match="side-chain stick"):
        rhn.render_single_pse(good_target, tmp_path / "out", full_bare_cif=full_cif)

    # Verify reload guard fails if enabled H-bond objects are missing
    fake_cmd.count_atoms.side_effect = _count_atoms
    fake_cmd.get_names.return_value = [
        "factorC_full994_below",
        "factorC_sushi45_N624_glycan",
        "binder_trimer",
    ]
    with pytest.raises(RuntimeError, match="H-bond"):
        rhn.render_single_pse(good_target, tmp_path / "out", full_bare_cif=full_cif)
