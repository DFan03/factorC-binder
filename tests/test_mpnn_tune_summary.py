"""Synthetic tests for scripts/design/mpnn_tune_summary.py (pure functions)."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "design"))
pytest.importorskip("numpy")
ms = pytest.importorskip("mpnn_tune_summary")


def test_split_id():
    assert ms.split_id("v48_020__s0_binder_15_s3") == ("v48_020", "s0_binder_15")
    with pytest.raises(ValueError):
        ms.split_id("s0_binder_15_s3")


def test_composition_edge_cases():
    c = ms.composition(["AAAA", "AKLE", "AAAA"])
    assert c["ala_frac"] == pytest.approx(9 / 12) and c["unique_frac"] == pytest.approx(2 / 3)
    assert c["top_res_frac"] == pytest.approx((1 + 0.25 + 1) / 3)
    assert math.isnan(ms.composition([])["ala_frac"])


def _row(v, seq, **kw):
    r = {"variant": v, "sequence": seq, "cp_count": 0, "iptm": 0.5, "ptm": 0.6, "plddt_binder": 70.0, "rmsd_binder_ca": 10.0, "ipsae": 0.1,
         "gate_0.7": 0, "gate_0.8": 0, "bind_pass": 0, "both_pass_0.7": 0, "both_pass_0.8": 0}
    r.update(kw)
    return r


def test_summarize_counts_nan_and_missing_variant():
    rows = [_row("a", "AAKL", iptm=0.9, **{"gate_0.7": 1}), _row("a", "GGEK", iptm=0.3, rmsd_binder_ca=float("nan")), _row("b", "LKEV")]
    s = ms.summarize(rows, ["a", "b", "c"])
    assert s[0]["n"] == 2 and s[0]["iptm_max"] == 0.9 and s[0]["iptm_median"] == pytest.approx(0.6) and s[0]["gate_0.7"] == 1
    assert s[0]["rmsd_binder_ca_min"] == 10.0  # NaN ignored
    assert s[2]["n"] == 0 and math.isnan(s[2]["ptm_median"])
