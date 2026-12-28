"""Mocked unit tests for scripts/render_md_traj_pse.py."""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import render_md_traj_pse as rmt  # noqa: E402


def _write_min_traj_pdb(
    path: Path,
    n_models: int = 10,
    include_his6: bool = False,
    broken_bond: bool = False,
) -> None:
    sugar_coords = {
        ("E", "UYB", "C1"): (1.4, 0.0, 0.0),
        ("E", "UYB", "O4"): (2.4, 0.0, 0.0),
        ("E", "UYB", "O6"): (2.4, 1.0, 0.0),
        ("F", "4YB", "C1"): (3.8, 0.0, 0.0),
        ("F", "4YB", "O4"): (4.8, 0.0, 0.0),
        ("G", "0FA", "C1"): (3.8, 1.0, 0.0),
        ("H", "VMB", "C1"): (6.2, 0.0, 0.0),
        ("H", "VMB", "O3"): (7.2, 0.0, 0.0),
        ("H", "VMB", "O6"): (7.2, 1.0, 0.0),
        ("I", "YMA", "C1"): (8.6, 0.0, 0.0),
        ("I", "YMA", "O2"): (9.6, 0.0, 0.0),
        ("I", "YMA", "O4"): (9.6, 1.0, 0.0),
        ("J", "2MA", "C1"): (8.6, 1.0, 0.0),
        ("J", "2MA", "O2"): (9.6, 2.0, 0.0),
        ("K", "4YB", "C1"): (11.0, 0.0, 0.0),
        ("K", "4YB", "O4"): (12.0, 0.0, 0.0),
        ("L", "4YB", "C1"): (11.0, 1.0, 0.0),
        ("L", "4YB", "O4"): (12.0, 1.0, 0.0),
        ("M", "4YB", "C1"): (11.0, 2.0, 0.0),
        ("M", "4YB", "O4"): (12.0, 2.0, 0.0),
        ("N", "0LB", "C1"): (13.4, 0.0, 0.0),
        ("O", "0LB", "C1"): (13.4, 1.0, 0.0),
        ("P", "0LB", "C1"): (13.4, 2.0, 0.0),
    }
    if broken_bond:
        sugar_coords[("N", "0LB", "C1")] = (50.0, 0.0, 0.0)

    lines: list[str] = []
    for m in range(1, n_models + 1):
        lines.append(f"MODEL     {m:4d}")
        atom_id = 1
        # Chain A ASN 51 ND2
        lines.append(
            f"ATOM  {atom_id:5d}  ND2 ASN A  51       0.000   0.000   0.000  1.00  0.00           N"
        )
        atom_id += 1
        res_b = ["ALA", "SER"] + (["HIS"] * 6 if include_his6 else ["GLY", "VAL"])
        for r_idx, resn in enumerate(res_b, start=1):
            lines.append(
                f"ATOM  {atom_id:5d}  CA  {resn:3s} B{r_idx:4d}       {float(r_idx):7.3f}   1.000   1.000  1.00  0.00           C"
            )
            atom_id += 1
        for (ch, resn, aname), (x, y, z) in sugar_coords.items():
            lines.append(
                f"HETATM{atom_id:5d} {aname:<4s} {resn:3s} {ch}   1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C"
            )
            atom_id += 1
        # Water & ions that must be stripped
        for sol_res in ("HOH", "WAT", "NA", "CL", "K"):
            lines.append(
                f"HETATM{atom_id:5d}  O   {sol_res:<3s} 1   1      30.000  30.000  30.000  1.00  0.00           O"
            )
            atom_id += 1
        lines.append("ENDMDL")
    lines.append("END")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_compute_even_frame_indices() -> None:
    idx = rmt.compute_even_frame_indices(1000, 50)
    assert len(idx) == 50
    assert idx[0] == 0
    assert idx[-1] == 999
    assert len(set(idx)) == 50
    assert idx == sorted(idx)


def test_extract_strided_dry_pdb_strips_solvent_and_checks_guards(tmp_path: Path) -> None:
    traj = tmp_path / "traj.pdb"
    _write_min_traj_pdb(traj, n_models=10, include_his6=False, broken_bond=False)
    dry = tmp_path / "dry.pdb"

    info = rmt.extract_strided_dry_pdb(traj, dry, n_frames=5)
    assert info["total_source_frames"] == 10
    assert info["extracted_frames"] == 5
    assert info["his_chains"] == 0
    assert info["n_sugar_chains"] == 12
    assert info["max_glycan_bond_A"] == pytest.approx(1.4, abs=1e-2)

    dry_resns = {
        line[17:20].strip()
        for line in dry.read_text(encoding="utf-8").splitlines()
        if line.startswith(("ATOM", "HETATM"))
    }
    assert dry_resns.isdisjoint({"HOH", "WAT", "NA", "CL", "K"})
    assert {"0LB", "0FA"}.issubset(dry_resns)

    his_traj = tmp_path / "his_traj.pdb"
    _write_min_traj_pdb(his_traj, n_models=4, include_his6=True)
    with pytest.raises(ValueError, match="His-tag"):
        rmt.extract_strided_dry_pdb(his_traj, tmp_path / "dry_his.pdb", n_frames=2)

    torn_traj = tmp_path / "torn_traj.pdb"
    _write_min_traj_pdb(torn_traj, n_models=4, broken_bond=True)
    with pytest.raises(ValueError, match="Broken glycan bond"):
        rmt.extract_strided_dry_pdb(torn_traj, tmp_path / "dry_torn.pdb", n_frames=2)


def test_render_md_traj_pse_with_mocked_pymol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    traj = tmp_path / "traj.pdb"
    _write_min_traj_pdb(traj, n_models=10, include_his6=False)
    full_cif = tmp_path / "full.cif"
    full_cif.write_text("data_full\n", encoding="utf-8")
    out_pse = tmp_path / "out" / "movie.pse"

    fake_cmd = MagicMock()
    fake_pymol = MagicMock(cmd=fake_cmd)
    monkeypatch.setitem(sys.modules, "pymol", fake_pymol)

    def _fake_save(path_str: str) -> None:
        Path(path_str).write_bytes(b"FAKE_PSE_BYTES" * 100)

    fake_cmd.save.side_effect = _fake_save
    fake_cmd.count_states.return_value = 5
    fake_cmd.get_names.return_value = [
        "factorC_full994_below",
        "factorC_sushi45_N624_glycan",
        "binder_trimer",
    ]
    fake_cmd.get_object_list.return_value = [
        "factorC_full994_below",
        "factorC_sushi45_N624_glycan",
        "binder_trimer",
    ]
    fake_cmd.get_chains.return_value = ["A"]
    fake_cmd.get_fastastr.return_value = ">A\nMASN\n"
    fake_cmd.get.return_value = "10.0"

    def _count_atoms(sel: str) -> int:
        if "factorC_full994_below and name CA" in sel:
            return 994
        if "resn " in sel:
            return 147
        return 10

    fake_cmd.count_atoms.side_effect = _count_atoms

    res = rmt.render_md_traj_pse(
        traj_pdb=traj,
        full_bare_cif=full_cif,
        out_pse=out_pse,
        n_frames=5,
        duration_ns=50.0,
        fps=10,
    )
    assert res["n_states"] == 5
    assert res["sugars_enabled"] == 147
    assert res["protein_below_enabled"] is True
    assert res["his"] == 0
    assert (out_pse.parent / "README.txt").exists()
    fake_cmd.intra_fit.assert_called_once()
    fake_cmd.mplay.assert_called_once()
