from __future__ import annotations

import json
import sys
import tarfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import colab_pool_manager as cpm  # noqa: E402
import enqueue_colab_rfd4_mg3_div as eqr  # noqa: E402


def test_stage_and_enqueue_colab_rfd4_mg3_div_mocked(tmp_path: Path) -> None:
    div_dir = tmp_path / "mini_gal3_div_75_120"
    staged = eqr.stage_colab_rfd4_shard_sources(div_dir=div_dir)
    assert len(staged) == 4
    expected_ids = [
        "rfd4_colab_mg3_75_90_s01",
        "rfd4_colab_mg3_90_105_s01",
        "rfd4_colab_mg3_105_120_s01",
        "rfd4_colab_mg3_75_120_s02",
    ]
    assert [s["shard_id"] for s in staged] == expected_ids

    # Provide dummy validated ann_*.cif files (real authoring runs on `work`)
    for s in staged:
        ann_p = Path(s["ann_local"])
        ann_p.write_text("data_dummy_ann\n", encoding="utf-8")
        spec_txt = Path(s["spec_local"]).read_text(encoding="utf-8")
        assert f"/content/rfd4/inputs/ann_{s['shard_id']}.cif" in spec_txt
        assert "input_as_annotated_cif: true" in spec_txt

    qdir = tmp_path / "pool_queue"
    res = eqr.enqueue_all_colab_rfd4_shards(div_dir=div_dir, queue_dir=qdir)
    assert len(res) == 4

    for item in res:
        jp = Path(item["enqueued"])
        assert jp.exists()
        job = json.loads(jp.read_text(encoding="utf-8"))
        assert job["job_type"] == "rfd4"
        assert job["priority_score"] == 120
        assert job["gpu_waterfall"] == ["L4", "A100"]
        assert job["rfd4_params"]["num_replicates"] == 16
        assert all("rfd3" not in str(o).lower() for o in job["rfd4_params"]["overrides"])
        bundle = cpm.prepare_job_bundle(job, tmp_path / "stage" / job["job_id"])
        with tarfile.open(bundle, "r:gz") as tf:
            names = set(tf.getnames())
        assert "colab_rfd4_worker.py" in names
        assert "inputs/rfd4_job_config.json" in names
        assert f"inputs/ann_{job['job_id']}.cif" in names
        assert f"inputs/spec_{job['job_id']}.yaml" in names
