"""Mocked unit tests for glyco_binders/scripts/build_clean_md_movie_pse.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_clean_md_movie_pse as mod  # noqa: E402


def _fmt_atom(
    idx: int,
    aname: str,
    resn: str,
    chain: str,
    resi: int,
    xyz: tuple[float, float, float],
    elem: str,
    record: str = "ATOM",
) -> str:
    x, y, z = xyz
    return (
        f"{record:<6s}{idx:5d}  {aname:<3s} {resn:3s} {chain}{resi:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {elem:>2s}\n"
    )


def _write_pbc_wrapped_traj(path: Path, box: tuple[float, float, float], *, unfixable_break: bool = False) -> None:
    """Create a multi-frame trajectory with an elongated chain > box/2, PBC wraps, and solvent."""
    lx, ly, lz = box
    lines: list[str] = []
    # 50-residue chain A along Z (span = 50 * 2.6 = 130 A > lz = 80 A -> impossible for naive anchor unwrap!)
    # Plus Gal N (0LB) linked near A:50, and binder chain B with TRP 2 near Gal N.
    for m in range(1, 5):
        lines.append(f"MODEL     {m:4d}\n")
        lines.append(f"CRYST1{lx:9.3f}{ly:9.3f}{lz:9.3f}  90.00  90.00  90.00 P 1           1\n")
        atom_id = 1
        # Chain A: 40 residues spaced by 1.35 A per atom (N-CA-C along Z) => span ~ 155 A > lz=80 A
        for r in range(1, 41):
            z_base = (r - 1) * 3.8
            # Wrap atoms with z > lz into [0, lz) on frame >= 2 to simulate PBC wrapping
            for j, (an, el, dz, dx) in enumerate([("N", "N", 0.0, 0.0), ("CA", "C", 1.2, 0.5), ("C", "C", 2.4, 0.0)]):
                x, y, z = 20.0 + dx, 20.0, z_base + dz
                if m >= 2:
                    z = z % lz
                if unfixable_break and m == 3 and r == 10 and an == "CA":
                    x += 25.0  # non-PBC unfixable break
                lines.append(_fmt_atom(atom_id, an, "ALA", "A", r, (x, y, z), el))
                atom_id += 1
        lines.append("TER\n")

        # Chain B: 12 residues near A:1 (x~25, y~20), wrapped by +lx and -ly in frames 2 & 4
        shift_b = (lx, -ly, 0.0) if m in (2, 4) else (0.0, 0.0, 0.0)
        for r in range(1, 13):
            resn = "TRP" if r == 2 else "GLY"
            x_b = 26.0 + (r - 1) * 3.6 + shift_b[0]
            for an, el, dx, dy in [("N", "N", 0.0, 0.0), ("CA", "C", 1.2, 0.4), ("C", "C", 2.4, 0.0)]:
                lines.append(_fmt_atom(atom_id, an, resn, "B", r, (x_b + dx, 20.0 + dy + shift_b[1], 4.0), el))
                atom_id += 1
        lines.append("TER\n")

        # Sugar E (UYB) and Gal N (0LB) near chain B TRP 2
        lines.append(_fmt_atom(atom_id, "C1", "UYB", "E", 1, (22.0, 20.0, 2.0), "C", record="HETATM"))
        atom_id += 1
        lines.append(_fmt_atom(atom_id, "O4", "UYB", "E", 1, (23.2, 20.0, 2.5), "O", record="HETATM"))
        atom_id += 1
        # Place Gal N C1 bonded to E:O4 (1.4 A), wrapped across box on frame 3
        gal_xyz = (24.5, 20.0, 2.5) if m != 3 else (24.5 - lx, 20.0 + ly, 2.5)
        lines.append(_fmt_atom(atom_id, "C1", "0LB", "N", 1, gal_xyz, "C", record="HETATM"))
        atom_id += 1
        lines.append("TER\n")

        # Solvent/ions to strip
        for sol in ("HOH", "NA", "CL"):
            lines.append(_fmt_atom(atom_id, "O", sol, " ", 1, (5.0, 5.0, 5.0), "O", record="HETATM"))
            atom_id += 1
        lines.append("ENDMDL\n")
    lines.append("END\n")
    path.write_text("".join(lines), encoding="utf-8")


def test_stream_and_unwrap_fixes_pbc_split_on_long_chain(tmp_path: Path) -> None:
    traj = tmp_path / "pbc_traj.pdb"
    _write_pbc_wrapped_traj(traj, box=(120.0, 90.0, 80.0))
    out_pdb = tmp_path / "aligned.pdb"
    out_gz = tmp_path / "aligned.pdb.gz"

    res = mod.stream_and_unwrap_trajectory(
        traj_pdb=traj,
        out_aligned_pdb=out_pdb,
        stride=1,
        include_last=True,
        out_aligned_pdb_gz=out_gz,
    )
    assert res["n_total_frames"] == 4
    assert res["n_selected_frames"] == 4
    assert res["raw_max_bond_A"] > 50.0  # PBC wrapped in raw frames
    assert res["unwrapped_max_bond_A"] < 2.5
    assert out_pdb.exists() and out_gz.exists()

    txt = out_pdb.read_text(encoding="utf-8")
    assert "HOH" not in txt and " NA " not in txt and " CL " not in txt
    assert "TER\n" in txt


def test_stream_and_unwrap_rejects_unfixable_broken_bond(tmp_path: Path) -> None:
    traj = tmp_path / "broken_traj.pdb"
    _write_pbc_wrapped_traj(traj, box=(120.0, 90.0, 80.0), unfixable_break=True)
    with pytest.raises(RuntimeError, match="Stretched covalent bond persists"):
        mod.stream_and_unwrap_trajectory(
            traj_pdb=traj,
            out_aligned_pdb=tmp_path / "fail.pdb",
            stride=1,
        )


def test_load_box_fallback_reads_box_meta(tmp_path: Path) -> None:
    meta_path = tmp_path / "box_meta.json"
    meta_path.write_text(
        json.dumps({"pca_meta": {"box_A": [162.9, 96.8, 79.6]}}),
        encoding="utf-8",
    )
    box = mod.load_box_fallback(meta_path)
    assert box is not None
    assert np.allclose(box, [162.9, 96.8, 79.6])


def test_render_clean_md_movie_pse_with_mocked_pymol(tmp_path: Path) -> None:
    traj = tmp_path / "pbc_traj.pdb"
    _write_pbc_wrapped_traj(traj, box=(120.0, 90.0, 80.0))
    aligned = tmp_path / "aligned.pdb"
    info = mod.stream_and_unwrap_trajectory(traj, aligned, stride=1)

    fake_cmd = MagicMock()
    fake_cmd.count_states.return_value = 4
    fake_cmd.get_names.return_value = ["md_test"]
    fake_cmd.get.return_value = "15.0"

    def _count_atoms(sel: str) -> int:
        if "rep lines" in sel:
            return 0
        if "rep cartoon" in sel:
            return 120
        if "rep sticks" in sel:
            return 12
        if "ss H" in sel:
            return 30
        if "ss S" in sel:
            return 20
        return 15

    fake_cmd.count_atoms.side_effect = _count_atoms

    # Extract state coordinates from aligned.pdb for reload verification
    coords_state = np.array(
        [
            [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]
            for ln in aligned.read_text(encoding="utf-8").splitlines()
            if ln.startswith(("ATOM", "HETATM"))
        ][: info["n_solute_atoms"]],
        dtype=np.float64,
    )
    fake_cmd.get_coords.return_value = coords_state
    fake_atoms = []
    for ch, ri, rn, an, _ih in info["_meta"]:
        a = MagicMock()
        a.chain = ch
        a.resi = str(ri)
        a.resn = rn
        a.name = an
        fake_atoms.append(a)
    fake_model = MagicMock()
    fake_model.atom = fake_atoms
    fake_cmd.get_model.return_value = fake_model

    out_pse = tmp_path / "movie.pse"
    fake_cmd.save.side_effect = lambda p: Path(p).write_bytes(b"PSE_OK")

    res = mod.render_clean_md_movie_pse(
        aligned_pdb=aligned,
        out_pse=out_pse,
        obj_name="md_test",
        fps=15.0,
        meta=info["_meta"],
        edges=info["_edges"],
        cmd_mod=fake_cmd,
    )
    assert res["states"] == 4
    assert res["fps"] == 15.0
    assert res["rep_lines"] == 0
    assert res["rep_cartoon"] == 120
    assert res["rep_sticks"] == 12
    assert res["pymol_max_bond_A"] < 2.5
    fake_cmd.dss.assert_called_once_with("md_test")
    fake_cmd.intra_fit.assert_called_once()
    fake_cmd.hide.assert_called_once_with("everything", "all")
