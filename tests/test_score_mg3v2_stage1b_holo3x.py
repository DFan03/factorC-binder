from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "glyco_binders" / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "glyco_binders" / "scripts"))

import run_mini_gal3_v2 as mg3v2  # noqa: E402
import score_mg3v2_stage1b_holo3x as s1b_mg3  # noqa: E402


def test_parse_mg3v2_stage1b_job_name() -> None:
    assert s1b_mg3.parse_mg3v2_stage1b_job_name("v2_split_nc_3h_29_l1_1_sol01_holo_3x_n624_a3g3f_s101") == (
        "v2_split_nc_3h_29_l1_1_sol01",
        101,
    )
    assert s1b_mg3.parse_mg3v2_stage1b_job_name("v2_split_nc_3h_19_nat_holo_3x_n624_a3g3f_s202") == (
        "v2_split_nc_3h_19_nat",
        202,
    )
    with pytest.raises(ValueError):
        s1b_mg3.parse_mg3v2_stage1b_job_name("bad_job_name")


def test_score_mg3v2_stage1b_outputs_mocked(tmp_path: Path) -> None:
    out_dir = tmp_path / "stage1b_holo3x"
    shard_dir = out_dir / "stage1b_holo3x_af3_out_colab" / "mg3v2_w1_stage1b_holo3x_s01" / "val_af3"
    job_name = "v2_split_nc_3h_29_l1_1_sol01_holo_3x_n624_a3g3f_s101"
    pdir = shard_dir / job_name
    sdir = pdir / "seed-101_sample-0"
    sdir.mkdir(parents=True)
    cif_p = sdir / "model.cif"
    cif_p.write_text("data_mock\n", encoding="utf-8")
    sum_p = sdir / "summary_confidences.json"
    sum_p.write_text(json.dumps({"ranking_score": 0.45}), encoding="utf-8")
    conf_p = sdir / "confidences.json"
    conf_p.write_text(json.dumps({}), encoding="utf-8")
    af3_json = out_dir / "stage1b_holo3x_inputs" / f"{job_name}.json"
    af3_json.parent.mkdir(parents=True)
    af3_json.write_text(json.dumps({"name": job_name}), encoding="utf-8")

    ref_cif = tmp_path / "ref.cif"
    ref_cif.write_text("data_ref\n", encoding="utf-8")

    fake_seq = "SALIDEVAEFVVREFNERYEEGEKAG" + mg3v2.GAL3_V2_WT_C173S_SEQ + "Q" * 48

    class FakeChain:
        def __init__(self) -> None:
            self.xyz = np.zeros((10, 3), dtype=np.float64)

    class FakeCx:
        all_chains = {"A": FakeChain(), "B": FakeChain(), "C": FakeChain(), "D": FakeChain(), "N": FakeChain()}

    with (
        patch.object(s1b_mg3.s1a, "_extract_w16b_axis_and_chain_b_ref", return_value={"o_heads": [0, 0, 0], "u_hat": [0, 0, 1]}),
        patch.object(s1b_mg3.w14, "resolve_full_bare_cif", side_effect=FileNotFoundError("no fb")),
        patch.object(s1b_mg3.w16b, "_is_af3_job_complete", return_value=True),
        patch.object(
            s1b_mg3.w16b,
            "select_top_intact_across_seeds",
            return_value={
                "n_intact": 4,
                "n_inspected": 5,
                "best": {
                    "cif": str(cif_p),
                    "summary": str(sum_p),
                    "confidences": str(conf_p),
                    "af3_json": str(af3_json),
                    "sample_name": "seed-101_sample-0",
                    "ranking_score": 0.45,
                },
            },
        ),
        patch.object(s1b_mg3.rbs, "PreScoreRelaxer", return_value=type("R", (), {"close": lambda self: None})()),
        patch.object(s1b_mg3.rbs, "relax_cif_before_score", return_value={"relaxed_cif": str(cif_p)}),
        patch.object(
            s1b_mg3.w16,
            "score_wave16_complex_state",
            return_value={
                "intact": True,
                "n_gals_engaged_c45": 3,
                "ch_pi_trp_tyr_gal": 3,
                "o4_hbond_ok": True,
                "core_fuc_c45": 0,
                "core_cf_c45": 0,
                "full_bare_clash_3A": 0,
                "gal_iptm_mean": 0.64,
                "per_gal_iptm": {"L": 0.72, "M": 0.55, "N": 0.65},
                "min_gal_o34_dist_A": 2.75,
                "binder_target_iptm": 0.14,
                "sushi4_polar_bsa_A2": 220.0,
                "sushi4_hyd_bsa_A2": 10.0,
            },
        ),
        patch.object(
            s1b_mg3,
            "_extract_mg3v2_chain_b_meta",
            return_value={"sequence": fake_seq, "subunit_len": len(fake_seq), "s36_start_idx0": 26, "s36_span_1based": (27, 70)},
        ),
        patch.object(
            s1b_mg3.opta_sc,
            "compute_head_pose_drift",
            return_value={"head_pose_rmsd_A": 1.2, "head_pose_max_rot_deg": 8.0, "head_rotated": False, "per_head_rmsd_A": {}, "per_head_rot_deg": {}},
        ),
        patch.object(
            s1b_mg3.s1b_fht,
            "compute_local_gal_head_pose_and_aligned_cterm",
            return_value={
                "local_gal_head_rmsd_mean_A": 1.1,
                "local_gal_head_rmsd_max_A": 1.4,
                "local_gal_head_rot_max_deg": 6.5,
                "local_gal_pose_ok": True,
                "head_aligned_cterm": {"B": {"r_A": 12.1, "z_A": 14.5}, "C": {"r_A": 12.2, "z_A": 14.6}, "D": {"r_A": 12.3, "z_A": 14.7}},
                "head_aligned_cterm_r_mean_A": 12.2,
                "head_aligned_cterm_z_mean_A": 14.6,
                "head_aligned_in_landing_zone": True,
            },
        ),
        patch.object(
            s1b_mg3.s1b_fht,
            "compute_holo3x_cterm_cylindrical_coords",
            return_value={
                "per_chain": {"B": {"r_A": 18.0, "z_A": 14.0}, "C": {"r_A": 18.5, "z_A": 14.5}, "D": {"r_A": 19.0, "z_A": 15.0}},
                "cterm_r_min_A": 18.0,
                "cterm_r_mean_A": 18.5,
                "cterm_r_max_A": 19.0,
                "cterm_z_min_A": 14.0,
                "cterm_z_mean_A": 14.5,
                "cterm_z_max_A": 15.0,
                "cterm_pair_dist_min_A": 29.0,
                "cterm_pair_dist_mean_A": 30.0,
                "cterm_pair_dist_max_A": 31.0,
                "cterm_in_landing_zone": False,
            },
        ),
        patch.object(s1b_mg3.structure, "load_structure", return_value=FakeCx()),
        patch.object(s1b_mg3.s1b_fht, "_count_chain_group_clashes", return_value=0),
        patch.object(s1b_mg3.s1b_fht, "_count_intra_group_interchain_clashes", return_value=0),
        patch.object(s1b_mg3.opta_sc, "compute_interchain_severe_clashes", return_value=0),
    ):
        res = s1b_mg3.score_mg3v2_stage1b_outputs(
            out_dir=out_dir,
            ref_cif=ref_cif,
            relax=True,
            render_pse=False,
        )

    assert res["n_job_rows"] == 1
    assert res["n_job_rows_stage1b_pass"] == 1
    assert res["passing_cand_ids"] == ["v2_split_nc_3h_29_l1_1_sol01"]
    assert (out_dir / "stage1b_holo3x_summary.tsv").is_file()


def test_render_mg3v2_stage1b_pses_top_k_per_bin(tmp_path: Path) -> None:
    out_dir = tmp_path / "div"
    dest_dir = tmp_path / "pse_dest"
    pymol_py = tmp_path / "pymol_py"
    pymol_py.write_text("#!/bin/sh\n", encoding="utf-8")

    rows = []
    for bin_id in ("bin1_75_88", "bin2_89_104", "bin3_105_120"):
        for bb_idx, cid_suf in ((1, "sol01"), (1, "sol02"), (2, "nat"), (3, "sol01")):
            cid = f"{bin_id}_bb{bb_idx:02d}_{cid_suf}"
            cif = tmp_path / f"{cid}_s101.cif"
            cif.write_text("data_mock\n", encoding="utf-8")
            rows.append(
                {
                    "cand_id": cid,
                    "bin_id": bin_id,
                    "bb_id": f"{bin_id}_bb{bb_idx:02d}",
                    "seed": 101,
                    "core_gates_pass": True,
                    "stage1b_pass": True,
                    "scored_cif": str(cif),
                    "s36_span_1based": "18..61",
                    "subunit_len": 90,
                }
            )

    def _fake_run(cmd, text=True, capture_output=True):
        specs = json.loads(Path(cmd[2]).read_text(encoding="utf-8"))
        for sp in specs:
            Path(sp["pse_work"]).write_text("pse", encoding="utf-8")
        return type("Proc", (), {"returncode": 0, "stdout": "ok", "stderr": ""})()

    with patch.object(s1b_mg3.subprocess, "run", side_effect=_fake_run):
        rendered = s1b_mg3.render_mg3v2_stage1b_pses(
            rows,
            out_dir=out_dir,
            pse_dest_dir=dest_dir,
            pymol_py=pymol_py,
            render_all_core_pass=True,
            pse_top_k_per_bin=2,
        )
    # 3 bins * 2 unique backbones per bin = 6 .pse files (bb01_sol01, bb02_nat per bin; skips bb01_sol02 & bb03)
    assert len(rendered) == 6
    assert all(Path(p).is_file() for p in rendered)
    names = [Path(p).name for p in rendered]
    assert "mg3v2_stage1b_holo3x_bin1_75_88_bb01_sol01_s101.pse" in names
    assert "mg3v2_stage1b_holo3x_bin1_75_88_bb01_sol02_s101.pse" not in names
    assert "mg3v2_stage1b_holo3x_bin1_75_88_bb03_sol01_s101.pse" not in names


def test_score_mg3v2_stage1b_handles_broken_glycan_row_sort(tmp_path: Path) -> None:
    out_dir = tmp_path / "stage1b_holo3x"
    shard_dir = out_dir / "stage1b_holo3x_af3_out_colab" / "mg3_div_s1b_w1_s01" / "val_af3"
    j1 = "bin1_75_88_bb01_sol01_holo_3x_n624_a3g3f_s101"
    (shard_dir / j1 / "seed-101_sample-0").mkdir(parents=True)
    ref_cif = tmp_path / "ref.cif"
    ref_cif.write_text("data_ref\n", encoding="utf-8")

    with (
        patch.object(s1b_mg3.s1a, "_extract_w16b_axis_and_chain_b_ref", return_value={"o_heads": [0, 0, 0], "u_hat": [0, 0, 1]}),
        patch.object(s1b_mg3.w14, "resolve_full_bare_cif", side_effect=FileNotFoundError("no fb")),
        patch.object(s1b_mg3.w16b, "_is_af3_job_complete", return_value=True),
        patch.object(s1b_mg3.w16b, "select_top_intact_across_seeds", return_value={"n_intact": 0, "n_inspected": 5, "best": None}),
    ):
        res = s1b_mg3.score_mg3v2_stage1b_outputs(
            out_dir=out_dir,
            shard_glob="mg3_div_s1b_*",
            ref_cif=ref_cif,
            relax=False,
            render_pse=False,
        )
    assert res["n_job_rows"] == 1
    assert res["rows"][0]["reject_reasons"] == "BROKEN_GLYCAN_BONDS"
