"""Unit tests for `glyco_binders/scripts/score_mini_gal3_div_stage1a.py`."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_mini_gal3_v2 as mg3v2  # noqa: E402
import score_mini_gal3_div_stage1a as div_sc  # noqa: E402


def test_infer_bb_and_bin() -> None:
    bb, bid = div_sc._infer_bb_and_bin("bin1_75_88_bb03_sol01", "mg3_div_bin1_75_88_apo1x_s01")
    assert bb == "bin1_75_88_bb03"
    assert bid == "bin1_75_88"


def test_promote_passers_to_stage1b_deduplicates_and_uses_high_l4_a100(tmp_path: Path, monkeypatch) -> None:
    out_dir = tmp_path / "div"
    q_dir = tmp_path / "queue"
    (q_dir / "pending").mkdir(parents=True, exist_ok=True)
    ref_json = tmp_path / "ref.json"
    ref_json.write_text(
        json.dumps({"sequences": [{"protein": {"id": "A", "sequence": "AAA"}}, {}, {}, {}, {"ligand": {"id": "E"}}], "bondedAtomPairs": []}),
        encoding="utf-8",
    )
    msa_json = tmp_path / "msa.json"
    msa_json.write_text(
        json.dumps({"sequence": mg3v2.GAL3_V2_WT_C173S_SEQ, "unpairedMsa": ">q\n" + mg3v2.GAL3_V2_WT_C173S_SEQ + "\n>h1\n" + mg3v2.GAL3_V2_WT_C173S_SEQ + "\n"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(mg3v2, "_build_v2_block_diagonal_msa", lambda **kwargs: ">q\nAAA\n")

    rows = [
        {
            "cand_id": "bin1_75_88_bb03_sol01",
            "bb_id": "bin1_75_88_bb03",
            "stage1a_pass": "True",
            "sequence": "MEEEKARKAFEELLEKGEKLGR" + mg3v2.GAL3_V2_WT_C173S_SEQ + "TLRFHKDELIELLKAYKE",
        },
        {
            "cand_id": "bin1_75_88_bb04_sol02",
            "bb_id": "bin1_75_88_bb04",
            "stage1a_pass": "False",
            "sequence": "M" * 80,
        },
    ]
    res1 = div_sc.promote_passers_to_stage1b(
        rows,
        out_dir=out_dir,
        queue_dir=q_dir,
        ref_af3_json=ref_json,
        gal3_msa_json=msa_json,
        priority="high",
        enqueue=True,
    )
    assert res1["n_newly_promoted"] == 1
    assert res1["stage1b"]["shards"][0]["priority"] == "high"
    assert res1["stage1b"]["shards"][0]["gpu_waterfall"] == ["L4", "A100"]

    res2 = div_sc.promote_passers_to_stage1b(
        rows,
        out_dir=out_dir,
        queue_dir=q_dir,
        ref_af3_json=ref_json,
        gal3_msa_json=msa_json,
        priority="high",
        enqueue=True,
    )
    assert res2["n_newly_promoted"] == 0
