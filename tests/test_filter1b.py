"""Tiny synthetic tests for scripts/design/filter1b.py pure functions (env needs numpy + biotite)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "design"))
filter1b = pytest.importorskip("filter1b")
bs = pytest.importorskip("biotite.structure")


def _res(name, resid, chain="A", x=0.0):
    atoms = [bs.Atom([x + i, 0, 0], chain_id=chain, res_id=resid, res_name=name, atom_name=n, element=n[0])
             for i, n in enumerate(["N", "CA", "C", "O", "CB"])]
    return bs.array(atoms)


def test_buried_fraction_edge_cases():
    assert filter1b.buried_fraction(100.0, 40.0) == pytest.approx(0.6)
    assert filter1b.buried_fraction(0.0, 0.0) == 0.0  # nothing exposed alone: defined as 0, never NaN


def test_sidechain_mask_gly_keeps_ca():
    arr = _res("ALA", 1) + _res("GLY", 2, x=20)
    m = filter1b.sidechain_mask(arr)
    assert m.tolist() == [False, False, False, False, True, False, True, False, False, True]  # GLY here has CB too: CA and CB kept


def test_decile_table_shape():
    assert len(filter1b.decile_table(list(range(20))).split()) == 11
