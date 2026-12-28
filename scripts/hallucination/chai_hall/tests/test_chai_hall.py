"""Unit tests (CPU only, no Chai weights): python -m pytest scripts/hallucination/chai_hall/tests -q   (env chai1)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from chai_hall import metrics, proposals, scoring, seqtools  # noqa: E402
from chai_hall.config import DEFAULTS, load_config  # noqa: E402
from chai_hall.structure import ChainData, Complex  # noqa: E402


def test_cp_assert():
    assert seqtools.cp_count("AAGSTC") == 1 and seqtools.cp_count("AAGSTP") == 1
    with pytest.raises(seqtools.ForbiddenResidueError):
        seqtools.assert_no_cp("AAPA")
    with pytest.raises(seqtools.ForbiddenResidueError):
        seqtools.apply_mutations("AAAA", {1: "C"})


def test_sampling_never_cp():
    rng = np.random.default_rng(0)
    for m in ("uniform", "frequency_adjusted"):
        got = {seqtools.sample_residue(rng, "A", m) for _ in range(2000)}
        assert not got & {"C", "P", "A"}
    assert not set(seqtools.random_sequence(500, rng)) & {"C", "P"}


def test_schedules():
    assert seqtools.mutation_count(0, 100, "3-1") == 3 and seqtools.mutation_count(99, 100, "3-1") == 1
    assert [seqtools.mutation_count(i, 100, "3-1") for i in range(100)] == sorted([seqtools.mutation_count(i, 100, "3-1") for i in range(100)], reverse=True)
    assert seqtools.temperature(150, 0.02, 150) == pytest.approx(0.01)
    assert seqtools.temperature(50, 0.02, 100, "linear", 100, 0.0) == pytest.approx(0.01)


def test_metropolis():
    rng = np.random.default_rng(1)
    assert seqtools.metropolis_accept(-0.1, 0.01, 0.0, rng)[0]
    assert not seqtools.metropolis_accept(-0.005, 0.0, 0.01, rng)[0]  # inside the margin at T=0 -> rejected
    n = sum(seqtools.metropolis_accept(0.02, 0.02, 0.0, rng)[0] for _ in range(20000))
    assert n / 20000 == pytest.approx(np.exp(-1), abs=0.02)


def _chain(res_xyz, names=("ALA",)):
    xyz, an, ar = [], [], []
    for i, atoms in enumerate(res_xyz):
        for name, p in atoms.items():
            xyz.append(p), an.append(name), ar.append(i)
    return ChainData(list(names) * len(res_xyz) if len(names) == 1 else list(names), an, np.array(xyz, float), np.array(ar))


def _res(x, sc=None):
    d = {"N": (x - 1.4, 0, 0), "CA": (x, 0, 0), "C": (x + 1.4, 0, 0), "O": (x + 1.4, 1.2, 0), "CB": (x, 1.5, 0)}
    if sc:
        d.update(sc)
    return d


def test_n624_gate_contact_and_interface():
    # target: residue 0 = ASN with side chain atoms at y=3; binder residues placed near / far
    t = ChainData(["ASN", "ALA"], ["N", "CA", "C", "O", "CB", "CG", "OD1", "ND2", "N", "CA", "C", "O", "CB"],
                  np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 1, 0], [1, 1.5, 0], [1, 3, 0], [0, 3.5, 0], [2, 3.5, 0], [5, 0, 0], [6, 0, 0], [7, 0, 0], [7, 1, 0], [6, 1.5, 0]], float),
                  np.array([0] * 8 + [1] * 5))
    near = _chain([_res(1.0)], ("ALA",))
    near.xyz += np.array([0, 6.5, 0])  # CB atoms ~ 3.5 A from the side chain tip... shift so min distance ~3.5
    far = _chain([_res(1.0), _res(5.0)], ("ALA",))
    far.xyz += np.array([0, 40.0, 0])
    g_near = metrics.n624_gate(Complex(t, near), 0, "ASN", 4.5, 8.0, 1)
    g_far = metrics.n624_gate(Complex(t, far), 0, "ASN", 4.5, 8.0, 2)
    assert g_near["gate_contact"] and g_near["gate_pass"]
    assert not g_far["gate_contact"] and not g_far["gate_interface"] and not g_far["gate_pass"]
    with pytest.raises(AssertionError):
        metrics.n624_gate(Complex(t, near), 1, "ASN")


def test_ipsae_properties():
    n_t, n_b = 30, 40
    perfect = np.full((n_t + n_b,) * 2, 0.5)
    assert metrics.ipsae(perfect, n_t)["ipsae"] > 0.9
    bad = np.full((n_t + n_b,) * 2, 30.0)
    assert metrics.ipsae(bad, n_t)["ipsae"] == 0.0
    mid = np.full((n_t + n_b,) * 2, 5.0)
    assert 0.0 < metrics.ipsae(mid, n_t)["ipsae"] < metrics.ipsae(perfect, n_t)["ipsae"]
    assert metrics.d0_array([10])[0] == pytest.approx(max(1.0, 1.24 * (26 - 15) ** (1 / 3) - 1.8))


def test_loss():
    spec = scoring.parse_loss("plddt,ipsae", "1,3")
    t = {"plddt": 0.8, "ipsae": 0.4}
    assert scoring.loss_value(t, spec) == pytest.approx((0.2 * 1 + 0.6 * 3) / 4)
    with pytest.raises(ValueError):
        scoring.parse_loss("nonsense")


def test_select_positions():
    rng = np.random.default_rng(0)
    for _ in range(200):
        pos = proposals.select_positions(rng, 3, 80, list(range(10, 30)), None, "interface", 0.0)
        assert len(set(pos)) == 3 and all(10 <= p < 30 for p in pos)
    pos = proposals.select_positions(rng, 2, 80, [], None, "interface")
    assert len(pos) == 2


def test_config():
    cfg = load_config(None, ["steps=7", "seqs=['AAAA']"])
    assert cfg["steps"] == 7 and cfg["seqs"] == ["AAAA"]
    with pytest.raises(KeyError):
        load_config(None, ["bogus=1"])
    assert set(DEFAULTS) >= {"n624_contact_dist", "n_samples", "margin"}


def test_aggregate_median_ignores_outlier():
    spec = scoring.parse_loss("plddt")
    base = dict(plddt=0.9, gate_pass=True, gate_contact=True, gate_interface=True, ptm=0.7, iptm=0.3, ipsae=0.02, ipae=12.0, i_con=0.3)
    bad = dict(base, plddt=0.5, gate_pass=False, gate_contact=False)
    s = [base, base, bad]
    assert scoring.aggregate(s, spec, "median")["loss"] == pytest.approx(0.1)
    assert scoring.aggregate(s, spec, "mean")["loss"] > 0.15
    assert scoring.aggregate(s, spec)["gate_frac"] == pytest.approx(2 / 3)
