#!/usr/bin/env python3
"""Shard and enqueue Mini-Gal3 v2 split-NC Wave 2 Stage 1 Apo Monomer AF3 jobs onto Colab."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

_THIS_FILE = Path(__file__).resolve()
GLYCO_SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2]
if str(GLYCO_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(GLYCO_SCRIPTS_DIR))

import colab_pool_manager as cpm  # noqa: E402

DEFAULT_STAGE1_DIR = REPO_ROOT / "glyco_binders" / "runs" / "mini_gal3_v2_split_nc_w2" / "stage1_monomer"
DEFAULT_QUEUE_DIR = REPO_ROOT / "glyco_binders" / "runs" / "wave15_multivalent_s4lock" / "pool_queue"
HUMAN_LABEL = "Mini-Gal3 v2 split-NC wave2 monomers"


def chunk_paths(items: Sequence[Path], shard_size: int) -> list[list[Path]]:
    """Split `items` into sequential shards of at most `shard_size` entries."""
    sz = max(1, int(shard_size))
    return [list(items[i : i + sz]) for i in range(0, len(items), sz)]


def build_and_enqueue_w2_stage1_shards(
    *,
    stage1_dir: Path = DEFAULT_STAGE1_DIR,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    prefix: str = "mg3v2_split_nc_w2_stage1_apo",
    shard_size: int = 30,
    priority_score: int = 295,
    gpu_waterfall: Sequence[str] = ("A100", "L4"),
    buckets: Sequence[int] = (256,),
    human_label: str = HUMAN_LABEL,
    enqueue: bool = True,
) -> dict[str, Any]:
    """Shard Stage 1 apo AF3 JSONs (~30/shard) and optionally enqueue to `pool_queue/pending/`."""
    stage1_dir = Path(stage1_dir)
    af3_in_dir = stage1_dir / "af3_apo_inputs"
    if not af3_in_dir.is_dir():
        raise FileNotFoundError(f"Missing af3_apo_inputs dir: {af3_in_dir}")

    report_path = stage1_dir / "stage1_packing_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"Missing stage1_packing_report.json: {report_path}")
    packing_report = json.loads(report_path.read_text(encoding="utf-8"))

    # Keep controls first on shard 01 (or sorted consistently), then all selected monomers
    all_jsons = sorted(af3_in_dir.glob("*.json"))
    if not all_jsons:
        raise ValueError(f"No AF3 input JSONs found in {af3_in_dir}")

    shards_root = stage1_dir / "af3_shards"
    out_colab_root = stage1_dir / "af3_out_colab"
    specs_dir = stage1_dir / "stage1_colab_queue_specs"
    for d in (shards_root, out_colab_root, specs_dir):
        d.mkdir(parents=True, exist_ok=True)

    shards_meta: list[dict[str, Any]] = []
    for idx, chunk in enumerate(chunk_paths(all_jsons, shard_size), start=1):
        job_id = f"{prefix}_s{idx:02d}"
        shard_in = shards_root / job_id
        shard_in.mkdir(parents=True, exist_ok=True)
        for old in shard_in.glob("*.json"):
            old.unlink()
        for src in chunk:
            shutil.copy2(src, shard_in / src.name)

        shard_out = out_colab_root / job_id
        spec = cpm.build_job_spec(
            job_id=job_id,
            job_type="af3_validate",
            priority=int(priority_score),
            gpu_waterfall=list(gpu_waterfall),
            input_dir=shard_in,
            output_dir=shard_out,
            buckets=[int(b) for b in buckets],
        )
        spec["human_label"] = str(human_label)
        spec_path = specs_dir / f"{job_id}.json"
        spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")

        pending_path: Path | None = None
        if enqueue:
            pending_path = cpm.enqueue_job(Path(queue_dir), spec, overwrite=True)

        shards_meta.append(
            {
                "job_id": job_id,
                "n_inputs": spec["n_inputs"],
                "max_tokens": spec["max_tokens"],
                "buckets": spec["buckets"],
                "priority": spec["priority"],
                "priority_score": spec["priority_score"],
                "gpu_waterfall": spec["gpu_waterfall"],
                "human_label": spec["human_label"],
                "input_dir": str(shard_in),
                "output_dir": str(shard_out),
                "queue_spec_json": str(spec_path),
                "pending_json": str(pending_path) if pending_path is not None else None,
                "enqueued": pending_path is not None,
            }
        )

    manifest = {
        "pipeline": "mini_gal3_v2_split_nc_w2",
        "stage": "stage1_monomer_apo",
        "n_backbones": int(packing_report.get("n_backbones") or 0),
        "n_unique_backbones_passing": int(packing_report.get("n_unique_backbones_passing") or 0),
        "n_selected_monomers": int(packing_report.get("n_selected_monomers") or 0),
        "n_controls": int(packing_report.get("n_controls") or 0),
        "n_total_jsons": len(all_jsons),
        "n_shards": len(shards_meta),
        "enqueued_to_pending": bool(enqueue and shards_meta),
        "shards": shards_meta,
    }
    manifest_p = stage1_dir / "stage1_colab_shards_manifest.json"
    manifest_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest["manifest_json"] = str(manifest_p)
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Shard and enqueue Mini-Gal3 v2 split-NC wave2 Stage 1 AF3 jobs.")
    ap.add_argument("--stage1-dir", type=Path, default=DEFAULT_STAGE1_DIR)
    ap.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    ap.add_argument("--shard-size", type=int, default=30)
    ap.add_argument("--priority-score", type=int, default=295)
    ap.add_argument("--no-enqueue", action="store_true")
    args = ap.parse_args()

    manifest = build_and_enqueue_w2_stage1_shards(
        stage1_dir=args.stage1_dir,
        queue_dir=args.queue_dir,
        shard_size=args.shard_size,
        priority_score=args.priority_score,
        enqueue=not args.no_enqueue,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
