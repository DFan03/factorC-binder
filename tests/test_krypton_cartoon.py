"""Unit tests for Krypton cartoon SS inference & SNFG pyranose ring extraction."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "agents" / "krypton-renderer" / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import extract_cartoon_json as ecj  # noqa: E402


def _make_ideal_helix(n: int = 12) -> list[dict]:
    """Generate ideal alpha-helix CA coordinates (rise 1.5 A, radius 2.3 A, 100 deg/res)."""
    residues = []
    for i in range(n):
        theta = math.radians(100.0 * i)
        x = 2.3 * math.cos(theta)
        y = 2.3 * math.sin(theta)
        z = 1.5 * i
        residues.append({"resnum": i + 1, "resname": "ALA", "ca": (x, y, z)})
    return residues


def _make_ideal_strand(n: int = 8) -> list[dict]:
    """Generate ideal beta-strand CA coordinates (~3.3 A step, zig-zag pleat)."""
    residues = []
    for i in range(n):
        x = 3.3 * i
        y = 0.95 * (1.0 if i % 2 == 0 else -1.0)
        z = 0.0
        residues.append({"resnum": i + 1, "resname": "VAL", "ca": (x, y, z)})
    return residues


def _make_tight_turn_loop(n: int = 6) -> list[dict]:
    """Generate curved loop CA coordinates outside H/S geometry."""
    residues = []
    for i in range(n):
        theta = math.radians(45.0 * i)
        x = 4.8 * math.cos(theta)
        y = 4.8 * math.sin(theta)
        z = 0.4 * math.sin(2 * theta)
        residues.append({"resnum": i + 1, "resname": "GLY", "ca": (x, y, z)})
    return residues


def test_infer_secondary_structure_helix_strand_loop():
    h_ss = ecj.infer_secondary_structure(_make_ideal_helix(12))
    assert h_ss.count("H") >= 8
    assert "S" not in h_ss

    s_ss = ecj.infer_secondary_structure(_make_ideal_strand(8))
    assert s_ss.count("S") >= 6
    assert "H" not in s_ss

    l_ss = ecj.infer_secondary_structure(_make_tight_turn_loop(6))
    assert l_ss.count("H") == 0


def test_infer_secondary_structure_edge_cases():
    assert ecj.infer_secondary_structure([]) == []
    assert ecj.infer_secondary_structure(_make_ideal_helix(2)) == ["L", "L"]


def test_detect_pyranose_rings_snfg_types():
    # Build two 6-membered pyranose rings:
    # Ring 0: NAG (5 C + 1 O + exocyclic N at C2 + C6-O6)
    # Ring 1: FUC (5 C + 1 O + C6 methyl without O6)
    atoms = [
        # Ring 0 (indices 0..5 = C1,C2,C3,C4,C5,O5; 6=N2, 7=C6, 8=O6)
        [0.0, 0.0, 0.0, "C", 0],
        [1.5, 0.0, 0.0, "C", 0],
        [2.2, 1.3, 0.0, "C", 0],
        [1.5, 2.6, 0.0, "C", 0],
        [0.0, 2.6, 0.0, "C", 0],
        [-0.7, 1.3, 0.0, "O", 0],
        [2.2, -1.2, 0.0, "N", 0],
        [-0.7, 3.8, 0.0, "C", 0],
        [-0.1, 5.1, 0.0, "O", 0],
        # Ring 1 (indices 9..14 = C1..O5; 15=C6 methyl with no O6)
        [10.0, 0.0, 0.0, "C", 1],
        [11.5, 0.0, 0.0, "C", 1],
        [12.2, 1.3, 0.0, "C", 1],
        [11.5, 2.6, 0.0, "C", 1],
        [10.0, 2.6, 0.0, "C", 1],
        [9.3, 1.3, 0.0, "O", 1],
        [9.3, 3.8, 0.0, "C", 1],
    ]
    bonds = [
        [0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0],
        [1, 6], [4, 7], [7, 8],
        [9, 10], [10, 11], [11, 12], [12, 13], [13, 14], [14, 9],
        [13, 15],
    ]
    rings = ecj.detect_pyranose_rings(atoms, bonds)
    assert len(rings) == 2
    assert rings[0]["ccd"] == "NAG"
    assert rings[0]["color"] == "#2e6fd9"
    assert len(rings[0]["indices"]) == 6
    assert rings[1]["ccd"] == "FUC"
    assert rings[1]["color"] == "#e03e3e"


def test_parse_pdb_and_mmcif_and_extract_cli(tmp_path: Path):
    # Synthetic PDB with 8-res strand on A (620..627, ASN624) + 8-res helix on B + NAG
    pdb_lines = []
    atom_id = 1
    for i, r in enumerate(_make_ideal_strand(8)):
        resnum = 620 + i
        resname = "ASN" if resnum == 624 else "VAL"
        x, y, z = r["ca"]
        pdb_lines.append(
            f"ATOM  {atom_id:5d}  CA  {resname:>3s} A{resnum:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 90.00           C"
        )
        atom_id += 1
        if resnum == 624:
            for aname, dx, el in (("N", -1.2, "N"), ("C", 1.2, "C"), ("O", 1.8, "O"), ("CB", 0.0, "C"), ("CG", 0.0, "C"), ("OD1", 0.0, "O"), ("ND2", 0.0, "N")):
                dy = 1.4 if aname in ("CB", "CG", "OD1", "ND2") else 0.5
                dz = 1.3 if aname in ("CG", "OD1", "ND2") else 0.0
                pdb_lines.append(
                    f"ATOM  {atom_id:5d}  {aname:<4s}{resname:>3s} A{resnum:4d}    {x+dx:8.3f}{y+dy:8.3f}{z+dz:8.3f}  1.00 90.00           {el}"
                )
                atom_id += 1
    for i, r in enumerate(_make_ideal_helix(8)):
        x, y, z = r["ca"]
        pdb_lines.append(
            f"ATOM  {atom_id:5d}  CA  ALA B{i+1:4d}    {x+8.0:8.3f}{y:8.3f}{z:8.3f}  1.00 90.00           C"
        )
        atom_id += 1

    pdb_path = tmp_path / "mini.pdb"
    out_json = tmp_path / "mini.json"
    pdb_path.write_text("\n".join(pdb_lines) + "\n", encoding="utf-8")

    rc = ecj.main(["--input", str(pdb_path), "--output", str(out_json)])
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(data["ca_a"]) == 8
    assert data["ca_a"][0][5] == "S4"
    assert any(row[6] == "S" for row in data["ca_a"])
    assert len(data["ca_b"]) == 8
    assert any(row[5] == "H" for row in data["ca_b"])
    assert len(data["n624"]) == 8

    # Minimal mmCIF parser smoke check
    cif_text = """data_mini
loop_
_atom_site.group_PDB
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.type_symbol
ATOM CA ALA A 624 1.0 2.0 3.0 C
ATOM CA VAL B 1 5.0 6.0 7.0 C
"""
    cif_atoms = ecj.parse_mmcif(cif_text)
    assert len(cif_atoms) == 2
    assert cif_atoms[0].chain == "A" and cif_atoms[0].resnum == 624
    assert cif_atoms[1].chain == "B" and cif_atoms[1].resname == "VAL"
