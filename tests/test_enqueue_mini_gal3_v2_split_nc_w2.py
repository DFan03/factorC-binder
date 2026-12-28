"""Unit tests for Mini-Gal3 v2 split-NC Wave 2 Stage 1 Colab sharding & enqueueing."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
GLYCO_SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
if str(GLYCO_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(GLYCO_SCRIPTS_DIR))

import enqueue_mini_gal3_v2_split_nc_w2 as eq  # noqa: E402


def _make_af3_json(name: str, seq_len: int = 128) -> dict:
    seq = "A" * seq_len
    return {
        "name": name,
        "modelSeeds": [1],
        "dialect": "alphafold3",
        "version": 1,
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": seq,
                    "unpairedMsa": f">A\n{seq}\n",
                    "pairedMsa": "",
                    "templates": [],
                }
            }
        ],
    }


def test_build_and_enqueue_w2_stage1_shards(tmp_path: Path) -> None:
    s1_dir = tmp_path / "stage1_monomer"
    in_dir = s1_dir / "af3_apo_inputs"
    in_dir.mkdir(parents=True)
    queue_dir = tmp_path / "pool_queue"

    for i in range(62):
        p = in_dir / f"v2_split_nc_3h_{i:03d}_apo.json"
        p.write_text(json.dumps(_make_af3_json(f"cand_{i:03d}", 120 + (i % 15))), encoding="utf-8")

    (s1_dir / "stage1_packing_report.json").write_text(
        json.dumps(
            {
                "n_backbones": 128,
                "n_unique_backbones_passing": 31,
                "n_selected_monomers": 60,
                "n_controls": 2,
            }
        ),
        encoding="utf-8",
    )

    manifest = eq.build_and_enqueue_w2_stage1_shards(
        stage1_dir=s1_dir,
        queue_dir=queue_dir,
        shard_size=30,
        priority_score=295,
        gpu_waterfall=("A100", "L4"),
        buckets=(256,),
        enqueue=True,
    )

    assert manifest["n_total_jsons"] == 62
    assert manifest["n_shards"] == 3
    assert [s["n_inputs"] for s in manifest["shards"]] == [30, 30, 2]
    assert manifest["enqueued_to_pending"] is True

    for s in manifest["shards"]:
        pj = Path(s["pending_json"])
        assert pj.is_file()
        spec = json.loads(pj.read_text(encoding="utf-8"))
        assert spec["priority"] == "high"
        assert spec["priority_score"] == 295
        assert spec["buckets"] == [256]
        assert spec["gpu_waterfall"] == ["A100", "L4"]
        assert spec["human_label"] == "Mini-Gal3 v2 split-NC wave2 monomers"
        assert spec["max_tokens"] <= 134
