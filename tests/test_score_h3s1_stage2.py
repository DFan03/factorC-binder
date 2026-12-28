#!/usr/bin/env python3
"""Unit tests for `glyco_binders/scripts/score_h3s1_stage2.py`."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import score_fixed_head_stage2_s1_6h7h as s2_6h7h  # noqa: E402
import score_h3s1_stage2 as sh3  # noqa: E402


def test_schema_contains_all_6h7h_fields() -> None:
    for col in s2_6h7h.STAGE2_S1_6H7H_FIELDS:
        assert col in sh3.STAGE2_H3S1_FIELDS


def test_infer_h3s1_construct_meta_three_stalks() -> None:
    head = (
        "SALIDEVAEFVVREFNERYEEGEKAGRIALDFQRGNDVAFHFNPRFNENNRRVIVSNTKLDNNWGREERQDFDEFLEGDQLAIARRIVTSAYERTASVIGEEEARRVFTENLKALKAK"
    )
    elbow = "GEEAKKNAEEAAKAAASE"
    stream_rows = {
        "s1_v2_29_l1_1_sol01_bb03_sol01": {
            "rank": "1",
            "head_id": "v2_split_nc_3h_29_l1_1_sol01",
            "head_len": str(len(head)),
            "elbow_len": str(len(elbow)),
            "elbow_seq": elbow,
        }
    }
    for suf, exp_len, exp_id, exp_ext in (
        ("wlt7h", 54, "cctri7h_ext", "WLT7h"),
        ("mcmc6h", 47, "cctri6h_mcmc1", "MCMC6h"),
        ("hbnet5h", 40, "hbnet_cctri_5h_n18", "HBNet5h"),
    ):
        stalk = "A" * exp_len
        meta = sh3.infer_h3s1_construct_meta(
            f"s1_v2_29_l1_1_sol01_bb03_sol01_{suf}",
            f"{head}{elbow}{stalk}",
            stream_rows=stream_rows,
        )
        assert meta["stalk_short"] == suf
        assert meta["stalk_id"] == exp_id
        assert meta["stalk_ext"] == exp_ext
        assert meta["cc_len"] == exp_len
        assert meta["cc_start_idx0"] == len(head) + len(elbow)
        assert meta["elbow_len"] == len(elbow)
        assert meta["elbow_seq"] == elbow


def test_build_external_trimer_name_and_clean_winner_gate() -> None:
    bb_map = {
        "s1_v2_29_l1_1_sol01_bb03_sol01": "S1a",
        "s1_v2_29_l1_1_sol01_bb06_sol01": "S1b",
        "s1_v2_29_l1_1_sol01_bb14_sol02": "S1c",
    }
    assert (
        sh3.build_external_trimer_name(
            base_cand_id="s1_v2_29_l1_1_sol01_bb03_sol01",
            bb_bridge_map=bb_map,
            stalk_short="wlt7h",
            head_code="MG3H3a",
        )
        == "MG3H3a_S1a_SMP1_WLT7h_CHis_Tri"
    )
    assert (
        sh3.build_external_trimer_name(
            base_cand_id="s1_v2_29_l1_1_sol01_bb14_sol02",
            bb_bridge_map=bb_map,
            stalk_short="hbnet5h",
            head_code="MG3H3a",
        )
        == "MG3H3a_S1c_SMP2_HBNet5h_CHis_Tri"
    )

    good_row = {
        "holo_status": "SCORED(2seeds)",
        "holo_n_intact": 6,
        "holo_n_gal": 3,
        "holo_ch_pi": 3,
        "holo_o4_hbond_ok": True,
        "holo_core_fuc": 0,
        "holo_bare_clash": 0,
        "holo_severe_clashes_18A": 0,
        "holo_tip_splay_A": 0.12,
        "holo_stalk_com_dist_max_A": 9.4,
    }
    ok, reasons = sh3.evaluate_clean_trimer_winner(good_row)
    assert ok is True
    assert reasons == ""

    bad_row = {**good_row, "holo_core_fuc": 2, "holo_tip_splay_A": 1.4}
    ok_b, reasons_b = sh3.evaluate_clean_trimer_winner(bad_row)
    assert ok_b is False
    assert "holo_core_fuc" in reasons_b
    assert "holo_tip_splay" in reasons_b

    relaxed_splay_row = {**good_row, "holo_tip_splay_A": 2.4, "holo_stalk_com_dist_max_A": 14.5}
    ok_default, _ = sh3.evaluate_clean_trimer_winner(relaxed_splay_row)
    assert ok_default is False
    custom_gates = {**sh3.CLEAN_WINNER_GATES, "holo_tip_splay_max_A": 5.0, "holo_stalk_com_max_A": 16.0}
    ok_custom, reasons_custom = sh3.evaluate_clean_trimer_winner(relaxed_splay_row, gates=custom_gates)
    assert ok_custom is True
    assert reasons_custom == ""


def test_score_single_h3s1_stage1a_sample_supports_108aa_head(tmp_path: Path, monkeypatch) -> None:
    import json
    import types
    import numpy as np

    head_seq = (
        "SEVAERVRAIFDEILENEEELRKKGRIALDFQRGNDVAFHFNPRFNENNRRVIVSNTKLDNNWGREERQ"
        "DLDALLAQYRQARAEGRVDDFLQRFVDLYKEREKEVKEY"
    )
    assert len(head_seq) == 108
    elbow = "EEQAELRELDAI"
    full_seq = head_seq + elbow

    sdir = tmp_path / "s1_bin3_bb08_sol01_bb13_sol02_headonly_apo_1x_s101"
    sdir.mkdir()
    (sdir / f"{sdir.name}_model.cif").write_text("# dummy\n", encoding="utf-8")
    (sdir / f"{sdir.name}_confidences.json").write_text(
        json.dumps({"atom_plddts": [92.0] * len(full_seq), "atom_chain_ids": ["A"] * len(full_seq)}),
        encoding="utf-8",
    )
    (sdir / f"{sdir.name}_summary_confidences.json").write_text(
        json.dumps({"ptm": 0.88, "fraction_disordered": 0.0, "has_clash": 0.0}),
        encoding="utf-8",
    )

    aa1_to_3 = {v: k for k, v in sh3.mg3v2.AA3_TO_1.items()}
    ca_pts = np.zeros((len(full_seq), 3), dtype=np.float64)
    for idx in range(len(full_seq)):
        ca_pts[idx] = [10.0 + 2.0 * np.sin(idx * 0.2), 2.0 * np.cos(idx * 0.5), 15.0 + 0.05 * idx]
    ca_pts[-1] = [12.0, 0.0, 20.0]
    fake_ch = types.SimpleNamespace(
        resnames=[aa1_to_3[aa] for aa in full_seq],
        n_res=len(full_seq),
        ca_coords=lambda: ca_pts,
    )
    fake_cx = types.SimpleNamespace(all_chains={"A": fake_ch})

    monkeypatch.setattr(sh3.structure, "load_structure", lambda *a, **kw: fake_cx)
    monkeypatch.setattr(sh3.s1a, "_extract_chain_a_plddts", lambda cx, conf: (92.0, [92.0] * len(full_seq)))
    monkeypatch.setattr(sh3.mg3v2, "_assign_residue_ss", lambda ch: ["H"] * len(full_seq))

    ref_geom = {
        "head_id": "bin3_105_120_bb08_sol01",
        "head_seq": head_seq,
        "head_len": len(head_seq),
        "o_heads": np.array([0.0, 0.0, 0.0], dtype=np.float64),
        "u_hat": np.array([0.0, 0.0, 1.0], dtype=np.float64),
        "ref_b_g88_ca": np.array([10.0, 0.0, 20.0], dtype=np.float64),
        "ref_head_core_ca": ca_pts[: len(head_seq)],
    }
    row = sh3.score_single_h3s1_stage1a_sample(sdir, ref_geom=ref_geom, shard_id="h3s1_bin3_bb08_sol01_s1a_apo1x_s01")
    assert row["cand_id"] == "s1_bin3_bb08_sol01_bb13_sol02"
    assert row["apo_pass"] is True
    assert row["elbow_len"] == len(elbow)
    assert row["elbow_seq"] == elbow
    assert row["core_29_ca_rmsd_A"] == 0.0
    assert row["end_aim_ok"] is True
