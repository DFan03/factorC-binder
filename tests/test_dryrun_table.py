"""Synthetic tests for scripts/design/dryrun_table.py pure functions (numpy only; biotite for the AtomArray test)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "design"))
dt = pytest.importorskip("dryrun_table")


def test_check_cp_fails_loudly():
    assert dt.check_cp(["AAKL", "GGSE"]) == [0, 0]
    with pytest.raises(ValueError):
        dt.check_cp(["AAKL", "GPSE"])
    with pytest.raises(ValueError):
        dt.check_cp([])


def test_gate_thresholds_and_nan():
    assert dt.gate(0.85, 85.0, 0.8) == 1 and dt.gate(0.75, 90.0, 0.8) == 0 and dt.gate(0.75, 90.0, 0.7) == 1
    assert dt.gate(float("nan"), 90.0, 0.7) == 0


def test_kabsch_recovers_rigid_motion():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(20, 3))
    th = 0.7
    rot = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    mob = ref @ rot.T + np.array([3.0, -1.0, 2.0])
    r, cm, cr = dt.kabsch_rt(mob, ref)
    assert dt.rmsd((mob - cm) @ r + cr, ref) < 1e-6


def test_rmsd_edge_cases():
    assert np.isnan(dt.rmsd(np.zeros((0, 3)), np.zeros((0, 3))))
    assert np.isnan(dt.rmsd(np.zeros((2, 3)), np.zeros((3, 3))))
    assert dt.rmsd(np.zeros((1, 3)), np.array([[3.0, 4.0, 0.0]])) == pytest.approx(5.0)


def test_interface_mask():
    xyz = np.array([[0, 0, 0], [0, 0, 1], [50, 0, 0.0]])
    m = dt.interface_mask(xyz, np.array([1, 1, 2]), np.array([[3.0, 0, 0]]))
    assert m.tolist() == [True, False]


def test_pass_flags_logic():
    row = dict(cp_count=0, binder_intra_fa_per_res=-1.0, rg_ratio=1.1, bond_ok=1, chiral_ok=1, clash_ok=1, sse_ok=1, **{"n_binder_res_4.5A_N624sc": 2},
               E_n624_10A=-5.0, n624_buried_frac=0.8, ptm=0.75, plddt_binder=85.0)
    f = dt.pass_flags(row)
    assert f["fold_proxies_ok"] == 1 and f["bind_pass"] == 1 and f["both_pass_0.8"] == 0 and f["both_pass_0.7"] == 1
    assert dt.pass_flags({**row, "n624_buried_frac": 0.7})["bind_pass"] == 0
    assert dt.pass_flags({**row, "cp_count": 1})["fold_proxies_ok"] == 0
