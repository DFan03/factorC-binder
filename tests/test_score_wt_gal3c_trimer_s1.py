"""Unit tests for `glyco_binders/scripts/score_wt_gal3c_trimer_s1.py`."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import score_wt_gal3c_trimer_s1 as arm2_sc  # noqa: E402


def test_evaluate_arm2_gate_pass_and_fail() -> None:
    good = {
        "holo_status": "SCORED(2seeds)",
        "holo_n_intact": 5,
        "holo_n_gal": 3,
        "holo_core_fuc": 0,
        "holo_tip_splay_A": 0.45,
        "holo_stalk_com_dist_max_A": 12.8,
    }
    ok, reasons = arm2_sc._evaluate_arm2_gate(good)
    assert ok is True
    assert reasons == ""

    bad = {
        "holo_status": "SCORED(1seeds)",
        "holo_n_intact": 2,
        "holo_n_gal": 2,
        "holo_core_fuc": 1,
        "holo_tip_splay_A": 1.35,
        "holo_stalk_com_dist_max_A": 18.2,
    }
    ok2, reasons2 = arm2_sc._evaluate_arm2_gate(bad)
    assert ok2 is False
    assert "holo_n_intact=2<3" in reasons2
    assert "holo_n_gal=2!=3" in reasons2
    assert "holo_core_fuc=1>0" in reasons2
    assert "holo_tip_splay=1.350>1.0" in reasons2
    assert "holo_stalk_com=18.200>16.0" in reasons2


def test_regex_patterns_match_arm2_names() -> None:
    m1 = arm2_sc.STAGE1A_RE.match("wtgal3c_s1_wt_gal3c_s1_rib_bb02_sol02_headonly_apo_1x_s101")
    assert m1 is not None
    assert m1.group("cand_id") == "wt_gal3c_s1_rib_bb02_sol02"
    assert m1.group("seed") == "101"

    m2 = arm2_sc.STAGE2_APO3X_RE.match("wtgal3c_s1_wt_gal3c_s1_rib_bb02_sol02_hbnet5h_apo_3x_s101")
    assert m2 is not None
    assert m2.group("cand_id") == "wt_gal3c_s1_rib_bb02_sol02"

    m3 = arm2_sc.STAGE2_HOLO_RE.match("wtgal3c_s1_wt_gal3c_s1_rib_bb02_sol02_hbnet5h_pos_n624_a3g3f_s202")
    assert m3 is not None
    assert m3.group("cand_id") == "wt_gal3c_s1_rib_bb02_sol02"
    assert m3.group("seed") == "202"
