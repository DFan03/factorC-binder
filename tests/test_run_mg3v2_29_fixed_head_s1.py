"""Unit tests for `glyco_binders/scripts/run_mg3v2_29_fixed_head_s1.py`."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_mg3v2_29_fixed_head_s1 as r29  # noqa: E402


def test_parse_29_s1_segments_valid() -> None:
    elbow = "EELKKAKEELKK"
    full_seq = r29.HEAD_29_SEQ + elbow + r29.CCTRI_SEQ
    seg = r29.parse_29_s1_segments(full_seq)
    assert seg["elbow_seq"] == elbow
    assert seg["elbow_len"] == 12
    assert seg["head_only_seq"] == r29.HEAD_29_SEQ + elbow
    assert seg["native_pro_positions_1based"] == [44]
    assert len(seg["fixed_indices_0based"]) == len(r29.HEAD_29_SEQ) + len(r29.CCTRI_CORE_TAIL_SEQ)


def test_enqueue_stage1a_apo_mocked(tmp_path: Path) -> None:
    out_dir = tmp_path / "r29"
    s1_dir = out_dir / "af3_ready" / "stage1a_apo_1x"
    s1_dir.mkdir(parents=True, exist_ok=True)
    for i in range(1, 9):
        (s1_dir / f"bb{i:02d}_sol01_headonly_apo_1x_s101.json").write_text(
            json.dumps({"name": f"bb{i:02d}"}), encoding="utf-8"
        )
    q_dir = tmp_path / "queue"
    (q_dir / "pending").mkdir(parents=True, exist_ok=True)

    enq = r29.enqueue_stage1a_apo(out_dir=out_dir, queue_dir=q_dir, priority="high")
    assert enq["n_inputs"] == 8
    assert enq["priority"] == "high"
    assert enq["priority_score"] == 300
    assert enq["gpu_waterfall"] == ["L4", "A100"]
    assert Path(enq["pending_json"]).is_file()
