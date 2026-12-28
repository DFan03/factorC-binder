"""Pure-function tests for scripts/predict/make_inputs.py (synthetic data only; no Factor C sequence)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "predict"))
import make_inputs as mi  # noqa: E402

CFG = {"glycans": {"M3G2": {"residues": ["NAG", "NAG", "BMA", "MAN", "MAN"],
                            "edges": [[1, 2, "O4", "C1"], [2, 3, "O4", "C1"], [3, 4, "O3", "C1"], [3, 5, "O6", "C1"]]}},
       "glycan_link": {"protein_atom": "ND2", "glycan_atom": "C1"}}


def test_chai_glycan_string():
    assert mi.chai_glycan_string(CFG["glycans"]["M3G2"]) == "NAG(4-1 NAG(4-1 BMA(3-1 MAN)(6-1 MAN)))"


def test_crop_a3m_keeps_query_and_insertions():
    a3m = ">q\nACDEFG\n>h1\nAC-EaFG\n>h2\n------\n"
    out = mi.crop_a3m(a3m, 1, 5)
    assert out.splitlines()[:2] == [">q", "CDEF"]
    assert "h2" not in out and "C-EaF" in out


def test_locate_and_bonds():
    con = {"chains": [{"id": "A", "start": 26, "end": 762}, {"id": "B", "start": 763, "end": 1019}]}
    assert mi.locate(con["chains"], 767) == ("B", 5)
    doc = mi.af3_json("x", {"A": "N", "B": "NNNNN"}, con, ("N767_M3G2", (767,), "M3G2"), CFG, [1], None)
    assert doc["bondedAtomPairs"][0] == [["B", 5, "ND2"], ["C", 1, "C1"]] and len(doc["bondedAtomPairs"]) == 5
