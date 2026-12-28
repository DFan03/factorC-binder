"""Toy test for scripts/design/graft_whole_enzyme.py (numpy only)."""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "design"))
g = pytest.importorskip("graft_whole_enzyme")


def rot(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def mk(chain, resn, xyz, res0=1):
    return g.Atoms([(chain, res0 + i, r, "CA", "C", tuple(x)) for i, (r, x) in enumerate(zip(resn, xyz))])


def test_kabsch_recovers_transform():
    P = np.random.default_rng(0).normal(size=(20, 3)) * 5
    R0, t0 = rot(0.7), np.array([1.0, -2, 3])
    R, t, rmsd = g.kabsch(P, P @ R0.T + t0)
    assert rmsd < 1e-6 and np.allclose(R, R0)


def test_match_offset_unique():
    assert g.match_offset("GAS", "MKGASLL") == 2
    with pytest.raises(ValueError):
        g.match_offset("GA", "GAGA")


def test_classify():
    assert g.classify(0, 5) == "compatible" and g.classify(0, 6) == "minor_clash" and g.classify(20, 40) == "blocked"


def test_graft_clash_with_rest_only():
    rng = np.random.default_rng(1)
    names = ["ALA", "GLY", "SER", "LEU", "VAL", "LYS", "GLU", "ASP"]
    sub_xyz = rng.normal(size=(8, 3)) * 6
    enz_names = ["TRP", "TRP"] + names + ["TRP"]            # subunit = enzyme residues 3..10 (index+offset 0)
    enz_xyz = np.r_[[[40, 0, 0], [41, 0, 0]], sub_xyz, [[0, 40, 0]]]
    enz = mk("A", enz_names, enz_xyz)
    # design complex in a rotated frame: subunit chain A + binder chain B (one atom 1.5 A from enzyme residue 1 after grafting)
    R0, t0 = rot(1.1), np.array([5.0, 6, 7])
    inv = lambda X: (X - t0) @ R0                              # design frame = enzyme frame rotated
    bind_pos = np.array([[39.0 + 0.0, 1.5, 0.0]])             # 1.5 A from enzyme res 1 (40,0,0) -> 'rest' clash; 
    cx = g.Atoms([("A", i + 1, n, "CA", "C", tuple(inv(sub_xyz[i:i + 1])[0])) for i, n in enumerate(names)]
                 + [("B", 1, "ALA", "CA", "C", tuple(inv(bind_pos)[0]))])
    m, sub, bnd, hit = g.graft_one(cx, enz, 0)
    assert m["superposition_rmsd"] < 1e-4 and m["enzyme_start_uniprot"] == 3
    assert m["rest_lt2"] == 1 and m["sub_lt2"] == 0 and m["class"] == "minor_clash"
    assert "TRP1*" in m["clash_res"] and hit.all()


def test_sasa_isolated_atom():
    s = g.sasa(np.zeros((1, 3)), np.array(["C"]), np.zeros((1, 3)), np.array(["C"]))
    assert s[0] == pytest.approx(4 * np.pi * 3.1 ** 2, rel=1e-6)
