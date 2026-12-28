from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_wt_gal3c_trimer_s1 as wt_s1  # noqa: E402


def test_parse_wt_gal3c_s1_segments_and_hygiene() -> None:
    rib = "SEELAAKLAAEALEKLKAAELEKLKAAELEK"  # 31 aa, 0 Cys, 0 Pro, 0 sequon
    seq = wt_s1.HBNET_5H_N18_SEQ + rib + wt_s1.GAL3C_C173S_SEQ
    seg = wt_s1.parse_wt_gal3c_s1_segments(seq)
    assert seg["rib_seq"] == rib
    assert seg["rib_len"] == len(rib)
    assert seg["head_only_seq"] == rib + wt_s1.GAL3C_C173S_SEQ
    hyg = wt_s1.check_wt_gal3c_seq_hygiene(seq, native_pro_positions_1based=seg["native_pro_positions_1based"])
    assert hyg == {"n_cys": 0, "n_denovo_pro": 0, "n_sequons": 0}

    # Introduce de novo Pro in rib -> must flag n_denovo_pro=1
    seq_bad = wt_s1.HBNET_5H_N18_SEQ + ("P" + rib[1:]) + wt_s1.GAL3C_C173S_SEQ
    hyg_bad = wt_s1.check_wt_gal3c_seq_hygiene(seq_bad, native_pro_positions_1based=seg["native_pro_positions_1based"])
    assert hyg_bad["n_denovo_pro"] == 1


def test_prepare_rfd4_inputs_and_no_rfd3(tmp_path: Path) -> None:
    if not wt_s1.DEFAULT_WT_REF_CIF.exists() or not wt_s1.DEFAULT_HBNET5H_CIF.exists():
        pytest.skip("Reference CIFs not present in this checkout")
    mf = wt_s1.prepare_rfd4_inputs(out_dir=tmp_path, n_designs=16, batch_size=4)
    assert mf["rfd3_banned"] is True
    assert mf["placement"]["min_dist_to_env_A"] >= 2.5
    rec = mf["recipes"][wt_s1.RECIPE_ID]
    assert rec["n_designs"] == 16
    assert rec["batch_size"] == 4
    assert all("rfd3" not in str(tok).lower() for tok in rec["rfd4_cmd"])
    assert Path(rec["raw_cif"]).is_file()
    assert Path(rec["author_script"]).is_file()
    assert Path(rec["spec_yaml"]).is_file()


def test_stage_and_enqueue_colab_jobs_mocked(tmp_path: Path) -> None:
    if not wt_s1.DEFAULT_REF_AF3_JSON.exists():
        pytest.skip("Reference AF3 JSON not present")
    rows = []
    for i in range(1, 8):
        rib = "SEELAAKLAAEALEKLKAAELEKLKAAELE" + ("A" * i)
        seq = wt_s1.HBNET_5H_N18_SEQ + rib + wt_s1.GAL3C_C173S_SEQ
        rows.append(
            {
                "cand_id": f"bb{i:02d}_sol01",
                "bb_id": f"bb{i:02d}",
                "prefilter_pass": True,
                "rib_seq": rib,
                "rib_len": len(rib),
                "head_only_seq": rib + wt_s1.GAL3C_C173S_SEQ,
                "sequence": seq,
                "c3_complex_cif": f"/tmp/bb{i:02d}.cif",
            }
        )
    af3_mf = wt_s1.stage_af3_jsons(rows, out_dir=tmp_path, top_k=6, holo_seeds=(101, 202))
    assert af3_mf["n_selected"] == 6
    assert af3_mf["n_stage1a_apo_1x"] == 6
    assert af3_mf["n_stage2_apo_3x"] == 6
    assert af3_mf["n_stage2_holo"] == 12

    fake_build = MagicMock(
        side_effect=lambda **kw: {
            "job_id": kw["job_id"],
            "n_inputs": len(list(Path(kw["input_dir"]).glob("*.json"))),
            "max_tokens": 900,
            "priority": "normal",
            "priority_score": int(kw["priority"]),
            "gpu_waterfall": list(kw["gpu_waterfall"]),
        }
    )
    fake_enq = MagicMock(side_effect=lambda qd, spec, overwrite=True: Path(qd) / "pending" / f"{spec['job_id']}.json")
    enq = wt_s1.enqueue_colab_jobs(
        out_dir=tmp_path,
        queue_dir=tmp_path / "queue",
        build_spec_fn=fake_build,
        enqueue_fn=fake_enq,
    )
    assert enq["n_shards"] == 4
    assert enq["total_jobs_enqueued"] == 24
    assert all(s["priority_score"] == 180 for s in enq["shards"])
    assert all(s["gpu_waterfall"] == ["L4", "A100"] for s in enq["shards"])
