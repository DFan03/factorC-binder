import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "design"))
import n624_v2 as v2


def test_check_binder_sequence():
    assert v2.check_binder_sequence("SELEKIIEEYFEDIREAIKNGDAVG") == []
    assert "C/P" in v2.check_binder_sequence("SELECIIDEYFEDIRE")
    assert "C/P" in v2.check_binder_sequence("SELEPIIDEYFEDIRE")
    assert any(x.startswith("ala>") for x in v2.check_binder_sequence("AAAAAAKAAAAEAAAALAAA", max_ala=0.25))
    assert "N-X-S/T" in v2.check_binder_sequence("SELEKIIENATDIREAIK")
    assert v2.check_binder_sequence("SELEKIIENKADIREAIK") == []
    assert v2.check_binder_sequence("SELEKIIENATDIREAIK", forbid_sequon=False) == []


def test_ipsae_min_vs_max():
    pae = np.full((10, 10), 25.0)
    # Chain A = 5 res, Chain B = 5 res; make A->B confident (2.0 A) on 4 cols, B->A less confident (8.0 A) on 3 cols
    pae[0, 5:9] = 2.0
    pae[5, 0:3] = 8.0
    imin, imax = v2.ipsae_pair(pae, 5, cutoff=10.0)
    assert 0.0 < imin < imax <= 1.0


def test_select_intact_hotspots_excludes_junctions():
    res_u = list(range(570, 640))
    # Put all CAs near N624 so distance <= 10 A for 574, 575, 624, 636
    ca = np.zeros((len(res_u), 3))
    sasa = {u: 50.0 for u in res_u}
    hot = v2.select_intact_hotspots(res_u, ca, sasa, site=624, radius=10.0, sasa_min=20.0)
    assert 624 in hot
    assert 574 not in hot and 575 not in hot and 636 not in hot
    assert min(hot) >= v2.HOT_SAFE_LO and max(hot) <= v2.HOT_SAFE_HI


def test_kabsch_recovery():
    rng = np.random.default_rng(42)
    Q = rng.normal(size=(63, 3))
    theta = 0.7
    R_true = np.array([[np.cos(theta), -np.sin(theta), 0.0],
                       [np.sin(theta),  np.cos(theta), 0.0],
                       [0.0,            0.0,           1.0]])
    P = Q @ R_true.T + np.array([12.0, -5.0, 3.0])
    R, pc, qc = v2.kabsch(P, Q)
    assert v2.rmsd_no_fit((P - pc) @ R + qc, Q) < 1e-6


def test_shard_id_unique():
    n1 = v2.shard_design_name("/tmp/run/arm2/shard1/complexes/binder_10.pdb")
    n2 = v2.shard_design_name("/tmp/run/arm2/shard2/complexes/binder_10.pdb")
    assert n1 == "shard1_binder_10"
    assert n2 == "shard2_binder_10"
    assert n1 != n2
