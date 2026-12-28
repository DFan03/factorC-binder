from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "glyco_binders" / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "glyco_binders" / "scripts"))

import score_mg3v2_29_s1_stage2 as s2_s1  # noqa: E402


def test_resolve_s1_construct_meta_from_manifest() -> None:
    mpath = (
        REPO_ROOT
        / "glyco_binders"
        / "runs"
        / "mg3v2_29_fixed_head_s1"
        / "stage2_s1_elbow"
        / "stage2_enqueue_manifest.json"
    )
    data = json.loads(mpath.read_text(encoding="utf-8"))
    constructs = data["constructs"]
    assert len(constructs) == 8
    for c in constructs:
        meta = s2_s1.resolve_s1_construct_meta(c["cand_id"], c["sequence"], manifest_meta=c)
        assert meta["head_span_0based"] == (0, 118)
        assert meta["s36_span_0based"] == (26, 70)
        assert meta["elbow_span_0based"] == (118, int(c["head_elbow_len"]))
        assert meta["elbow_len"] == int(c["head_elbow_len"]) - 118
        assert meta["cc_start_idx0"] == int(c["head_elbow_len"])
        assert meta["cc_len"] == int(c["stalk_len"])
        assert meta["stalk_short"] in ("hbnet5h", "mcmc6h")


def test_evaluate_holo_passing_gate_and_pick_rep() -> None:
    good = {
        "cand_id": "mg3v2_29_s1_elbow_10_14_bb12_sol01_hbnet5h",
        "apo3x_tip_splay_A": 0.25,
        "apo3x_stalk_com_dist_max_A": 9.1,
        "apo3x_stalk_mean_pae_max_A": 1.8,
        "trimer_gt_dimer": True,
        "holo_status": "SCORED(2seeds)",
        "holo_n_intact": 5,
        "holo_n_gal": 3,
        "holo_core_fuc": 0,
        "holo_bare_clash": 0,
        "holo_tip_splay_A": 0.31,
        "holo_stalk_com_dist_max_A": 9.4,
        "holo_stalk_mean_pae_max_A": 2.1,
        "holo_gal_iptm": 0.58,
        "holo_pass": True,
    }
    h_ok, h_reasons = s2_s1.evaluate_holo_passing_gate(good)
    assert h_ok is True
    assert h_reasons == ""

    bad = {**good, "holo_tip_splay_A": 0.65}
    h_bad, h_bad_reasons = s2_s1.evaluate_holo_passing_gate(bad)
    assert h_bad is False
    assert "holo_tip_splay=0.650>0.5" in h_bad_reasons

    rep = s2_s1.pick_top_cluster3_rep(
        [
            {**bad, "cluster3_pass": False},
            {**good, "cluster3_pass": True},
        ]
    )
    assert rep is not None
    assert rep["cand_id"] == "mg3v2_29_s1_elbow_10_14_bb12_sol01_hbnet5h"
