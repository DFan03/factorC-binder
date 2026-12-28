from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import colab_pool_manager as cpm  # noqa: E402
import run_colab_rfd4_mg3_div_mpnn_stage1a as cr_s1  # noqa: E402


def test_discover_completed_colab_rfd4_shards(tmp_path: Path) -> None:
    div_dir = tmp_path / "mini_gal3_div_75_120"
    out_root = div_dir / "colab_rfd4_out"

    # Completed shard
    s1 = out_root / "rfd4_colab_mg3_75_90_s01"
    c1 = s1 / "inference_samples" / "ex0" / "rfd4_colab_mg3_75_90_s01_0_generated.cif"
    c1.parent.mkdir(parents=True, exist_ok=True)
    c1.write_text("data_test\n", encoding="utf-8")
    (s1 / f".done_{s1.name}").write_text("{}", encoding="utf-8")

    # Incomplete shard (no done marker or job summary)
    s2 = out_root / "rfd4_colab_mg3_90_105_s01"
    c2 = s2 / "inference_samples" / "ex0" / "rfd4_colab_mg3_90_105_s01_0_generated.cif"
    c2.parent.mkdir(parents=True, exist_ok=True)
    c2.write_text("data_test\n", encoding="utf-8")

    found = cr_s1.discover_completed_colab_rfd4_shards(div_dir)
    assert [x["shard_id"] for x in found] == ["rfd4_colab_mg3_75_90_s01"]
    assert found[0]["bin_id"] == "colab_75_90"
    assert found[0]["cifs"] == [c1]


def test_enqueue_colab_rfd4_stage1a_apo_shards_mocked(tmp_path: Path) -> None:
    div_dir = tmp_path / "mini_gal3_div_75_120"
    stage_dir = div_dir / cr_s1.DEFAULT_STAGE1_SUBDIR
    af3_ready = stage_dir / "af3_ready"
    af3_ready.mkdir(parents=True, exist_ok=True)

    cand_ids = [f"bb{i:02d}_sol01" for i in range(1, 35)]  # 34 staged -> capped to 32
    for cid in cand_ids:
        payload = {
            "name": f"{cid}_apo_monomer",
            "modelSeeds": [101],
            "dialect": "alphafold3",
            "version": 1,
            "sequences": [{"protein": {"id": "A", "sequence": "A" * 90}}],
        }
        (af3_ready / f"{cid}_apo_1x_s101.json").write_text(json.dumps(payload), encoding="utf-8")
    (stage_dir / "prefilter_summary.json").write_text(
        json.dumps({"chosen_cand_ids": cand_ids}), encoding="utf-8"
    )

    qdir = tmp_path / "pool_queue"
    built_calls: list[dict[str, Any]] = []

    def fake_build_spec(
        *,
        job_id: str | None,
        job_type: str,
        output_dir: Path | str,
        priority: str | int = "normal",
        gpu_waterfall: Any = None,
        input_dir: Path | str | None = None,
        buckets: Any = None,
    ) -> dict[str, Any]:
        built_calls.append(
            {
                "job_id": job_id,
                "job_type": job_type,
                "priority": priority,
                "gpu_waterfall": list(gpu_waterfall),
                "n_inputs": len(list(Path(input_dir).glob("*.json"))),
                "buckets": list(buckets),
            }
        )
        return cpm.build_job_spec(
            job_id=job_id,
            job_type=job_type,
            output_dir=output_dir,
            priority=priority,
            gpu_waterfall=gpu_waterfall,
            input_dir=input_dir,
            buckets=buckets,
        )

    res = cr_s1.enqueue_colab_rfd4_stage1a_apo_shards(
        div_dir=div_dir,
        queue_dir=qdir,
        build_spec_fn=fake_build_spec,
    )

    assert res["total_monomers"] == 32
    assert res["n_shards"] == 2
    assert len(built_calls) == 2
    assert [c["n_inputs"] for c in built_calls] == [16, 16]
    assert all(c["priority"] == "high" for c in built_calls)
    assert all(c["gpu_waterfall"] == ["A100", "L4"] for c in built_calls)
    for sh in res["shards"]:
        pj = Path(sh["pending_json"])
        assert pj.exists()
        job = json.loads(pj.read_text(encoding="utf-8"))
        assert job["priority"] == "high"
        assert job["priority_score"] == 300
        assert job["gpu_waterfall"] == ["A100", "L4"]
        assert job["explicit_gpu_waterfall"] is True
        assert job["n_inputs"] == 16
