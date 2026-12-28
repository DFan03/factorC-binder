#!/usr/bin/env python3
"""100%-mocked unit tests for `enqueue_colab_rfd4_mg3_div_s1_h3.py` (ZERO SSH/Colab)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import colab_pool_manager as cpm  # noqa: E402
import enqueue_colab_rfd4_mg3_div_s1_h3 as s1h3  # noqa: E402


def test_head_shard_specs_cover_all_eight_thick_core_winners() -> None:
    assert s1h3.RFD3_BANNED is True
    shard_ids = [s["shard_id"] for s in s1h3.HEAD_SHARD_SPECS]
    assert shard_ids == [
        "rfd4_colab_h3_v2_46_l2_1_sol01",
        "rfd4_colab_h3_v2_29_l1_1_sol01",
        "rfd4_colab_h3_v2_19_nat",
        "rfd4_colab_h3_bin3_bb08_sol01",
        "rfd4_colab_h3_s02_13_sol02",
        "rfd4_colab_h3_bin2_bb13_sol02",
        "rfd4_colab_h3_bin2_bb11_sol02",
        "rfd4_colab_h3_s01_15_sol01",
    ]
    scores = [int(s["priority_score"]) for s in s1h3.HEAD_SHARD_SPECS]
    assert scores == [360, 350, 340, 330, 320, 315, 310, 290]
    assert all(int(s["n_designs"]) == 16 for s in s1h3.HEAD_SHARD_SPECS)
    assert len({int(s["seed"]) for s in s1h3.HEAD_SHARD_SPECS}) == 8


def test_stage_h3_elbow_shard_sources_generates_clean_raw_cifs_and_scripts(tmp_path: Path) -> None:
    out_dir = tmp_path / "s1_h3_elbow_colab"
    staged = s1h3.stage_h3_elbow_shard_sources(out_dir=out_dir)
    assert len(staged) == 8

    expected_lens = {
        "rfd4_colab_h3_v2_46_l2_1_sol01": 123,
        "rfd4_colab_h3_v2_29_l1_1_sol01": 118,
        "rfd4_colab_h3_v2_19_nat": 120,
        "rfd4_colab_h3_bin3_bb08_sol01": 108,
        "rfd4_colab_h3_s02_13_sol02": 104,
        "rfd4_colab_h3_bin2_bb13_sol02": 101,
        "rfd4_colab_h3_bin2_bb11_sol02": 104,
        "rfd4_colab_h3_s01_15_sol01": 90,
    }
    expected_elbows = {
        "rfd4_colab_h3_v2_46_l2_1_sol01": (16, 24),
        "rfd4_colab_h3_v2_29_l1_1_sol01": (12, 18),
        "rfd4_colab_h3_v2_19_nat": (16, 24),
        "rfd4_colab_h3_bin3_bb08_sol01": (10, 14),
        "rfd4_colab_h3_s02_13_sol02": (10, 14),
        "rfd4_colab_h3_bin2_bb13_sol02": (10, 14),
        "rfd4_colab_h3_bin2_bb11_sol02": (10, 14),
        "rfd4_colab_h3_s01_15_sol01": (10, 14),
    }
    for rec in staged:
        sid = rec["shard_id"]
        elo, ehi = expected_elbows[sid]
        assert rec["head_len"] == expected_lens[sid]
        assert rec["expandable_segments"] == [
            {
                "new_chain": False,
                "anchor_chain": "B",
                "anchor_resid": expected_lens[sid],
                "insert_before": False,
                "seg_min": elo,
                "seg_max": ehi,
                "force_helix": True,
            }
        ]
        assert all(v < 1.0 for v in rec["s36_rmsd_A"].values())
        raw_p = Path(rec["raw_local"])
        author_p = Path(rec["author_local"])
        spec_colab_p = Path(rec["spec_colab_local"])
        assert raw_p.is_file() and raw_p.stat().st_size > 10_000
        assert "rfd3" not in author_p.read_text(encoding="utf-8").lower()
        assert f"/content/rfd4/inputs/ann_{sid}.cif" in spec_colab_p.read_text(encoding="utf-8")


def test_enqueue_all_h3_rfd4_shards_mocked_exact_kwargs(tmp_path: Path) -> None:
    out_dir = tmp_path / "s1_h3_elbow_colab"
    q_dir = tmp_path / "pool_queue"
    for sh in s1h3.HEAD_SHARD_SPECS:
        sid = sh["shard_id"]
        in_d = out_dir / "colab_rfd4_inputs" / sid
        in_d.mkdir(parents=True, exist_ok=True)
        (in_d / f"ann_{sid}.cif").write_text("data_mock\n", encoding="utf-8")
        (in_d / f"spec_{sid}.yaml").write_text(
            f"{sid}:\n  input: /content/rfd4/inputs/ann_{sid}.cif\n  input_as_annotated_cif: true\n",
            encoding="utf-8",
        )

    built_calls: list[dict[str, Any]] = []
    enq_calls: list[tuple[Path, dict[str, Any], bool]] = []

    def fake_build_spec(
        *,
        job_id: str | None,
        job_type: str,
        output_dir: Path | str,
        priority: str | int = "normal",
        gpu_waterfall: Any = None,
        input_dir: Path | str | None = None,
        max_tokens: int | None = None,
        rfd4_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        spec = cpm.build_job_spec(
            job_id=job_id,
            job_type=job_type,
            output_dir=output_dir,
            priority=priority,
            gpu_waterfall=gpu_waterfall,
            input_dir=input_dir,
            max_tokens=max_tokens,
            rfd4_params=rfd4_params,
        )
        built_calls.append(spec)
        return spec

    def fake_enqueue(queue_dir: Path, job_spec: dict[str, Any], *, overwrite: bool = False) -> Path:
        enq_calls.append((Path(queue_dir), dict(job_spec), bool(overwrite)))
        return cpm.enqueue_job(queue_dir, job_spec, overwrite=overwrite)

    mf = s1h3.enqueue_all_h3_rfd4_shards(
        out_dir=out_dir,
        queue_dir=q_dir,
        build_spec_fn=fake_build_spec,
        enqueue_fn=fake_enqueue,
    )

    assert mf["count"] == 8
    assert mf["rfd3_banned"] is True
    assert len(built_calls) == 8
    assert len(enq_calls) == 8
    assert [spec["priority_score"] for spec in built_calls] == [360, 350, 340, 330, 320, 315, 310, 290]
    for spec in built_calls:
        assert spec["job_type"] == "rfd4"
        assert spec["priority"] == "high"
        assert spec["gpu_waterfall"] == ["L4", "A100"]
        assert spec["rfd4_params"]["num_replicates"] == 16
        assert "rfd3" not in json.dumps(spec).lower()
        assert (q_dir / "pending" / f"{spec['job_id']}.json").is_file()


def test_enqueue_requires_validated_annotated_cif(tmp_path: Path) -> None:
    out_dir = tmp_path / "s1_h3_elbow_colab"
    q_dir = tmp_path / "pool_queue"
    with pytest.raises(FileNotFoundError, match="Missing validated annotated CIF"):
        s1h3.enqueue_all_h3_rfd4_shards(out_dir=out_dir, queue_dir=q_dir)
