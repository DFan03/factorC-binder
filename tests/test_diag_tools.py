"""Synthetic tests for scripts/design/diag_tools.py (numpy; score_af3 needs biopython)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "design"))
pytest.importorskip("Bio")
dg = pytest.importorskip("diag_tools")


def test_ca_rmsd_fit_rigid_and_noise():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(30, 3)) * 5
    th = 0.7
    rot = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    assert dg.ca_rmsd_fit(ref @ rot + 3.0, ref) < 1e-6
    assert dg.ca_rmsd_fit(ref + rng.normal(size=ref.shape), ref) > 0.5
    assert np.isnan(dg.ca_rmsd_fit(ref[:5], ref))


def test_mono_inputs_binder_only_and_cp_fail(tmp_path):
    t = tmp_path / "d.tsv"
    t.write_text("design_id\tsequence\tdesign_struct\tgroup\nx1\tAAKLEEG\tfoo.pdb\tg\n")
    assert dg.mono_inputs(str(t), str(tmp_path / "o")) == 1
    d = json.load(open(tmp_path / "o" / "x1.json"))
    assert [s["protein"]["id"] for s in d["sequences"]] == ["B"]
    t.write_text("design_id\tsequence\tdesign_struct\tgroup\nx2\tAAPLEEG\tfoo.pdb\tg\n")
    with pytest.raises(ValueError):
        dg.mono_inputs(str(t), str(tmp_path / "o2"))


def test_pick_best_by_iptm(tmp_path):
    (tmp_path / "d.tsv").write_text("design_id\tsequence\ta\nq1\tAAA\t1\nq2\tGGG\t2\nq3\tKKK\t3\n")
    (tmp_path / "s.tsv").write_text("design_id\tiptm\trmsd_binder\terror\nq1\t0.3\t20\t\nq2\t0.6\t10\t\nq3\t0.9\t1\tboom\n")
    b = dg.pick_best(str(tmp_path / "d.tsv"), str(tmp_path / "s.tsv"), str(tmp_path / "o.tsv"))
    assert b["design_id"] == "q2"
    assert [r["design_id"] for r in dg.read_tsv(str(tmp_path / "o.tsv"))] == ["q2"]
