#!/usr/bin/env python3
"""Prepare and enqueue 4 Colab RFD4-Proteina Mini-Gal3 diversity shards (75-120 aa)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

_THIS_FILE = Path(__file__).resolve()
GLYCO_SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else GLYCO_SCRIPTS_DIR
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(HALL_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_pool_manager as cpm  # noqa: E402
import run_mini_gal3_div_75_120 as mg3div  # noqa: E402
import run_mini_gal3_v2 as mg3v2  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402

DEFAULT_DIV_DIR: Path = mg3div.DEFAULT_OUT_DIR
DEFAULT_QUEUE_DIR: Path = mg3div.DEFAULT_QUEUE_DIR
DEFAULT_PRIORITY_SCORE: int = 120
DEFAULT_WATERFALL: tuple[str, ...] = ("L4", "A100")

COLAB_RFD4_SHARDS: tuple[dict[str, Any], ...] = (
    {
        "shard_id": "rfd4_colab_mg3_75_90_s01",
        "label": "75-90 aa Mini-Gal3 core (w16b frame, S3-S6 intact)",
        "n_range": [15, 23],
        "c_range": [16, 23],
        "n_designs": 16,
        "seed": 20261251,
    },
    {
        "shard_id": "rfd4_colab_mg3_90_105_s01",
        "label": "90-105 aa Mini-Gal3 core (w16b frame, S3-S6 intact)",
        "n_range": [21, 29],
        "c_range": [25, 32],
        "n_designs": 16,
        "seed": 20261252,
    },
    {
        "shard_id": "rfd4_colab_mg3_105_120_s01",
        "label": "105-120 aa Mini-Gal3 core (w16b frame, S3-S6 intact)",
        "n_range": [25, 36],
        "c_range": [36, 40],
        "n_designs": 16,
        "seed": 20261253,
    },
    {
        "shard_id": "rfd4_colab_mg3_75_120_s02",
        "label": "75-120 aa Mini-Gal3 core full-span seed2 (w16b frame, S3-S6 intact)",
        "n_range": [15, 36],
        "c_range": [16, 40],
        "n_designs": 16,
        "seed": 20261254,
    },
)


def stage_colab_rfd4_shard_sources(
    *,
    div_dir: Path = DEFAULT_DIV_DIR,
    ref_cif: Path = mg3div.DEFAULT_REF_CIF,
    pdb_1kjl: Path = mg3div.DEFAULT_1KJL_PDB,
    work_repo: str = "<DATA_ROOT>/protein-design",
) -> list[dict[str, Any]]:
    """Write raw CIFs, AtomWorks author scripts (pointing to work paths), and Colab YAML specs."""
    div_dir = Path(div_dir)
    build_dir = div_dir / "colab_rfd4_build"
    inputs_root = div_dir / "colab_rfd4_inputs"
    build_dir.mkdir(parents=True, exist_ok=True)
    inputs_root.mkdir(parents=True, exist_ok=True)

    ctx = mg3div.extract_w16b_aligned_motif_and_context(ref_cif=ref_cif, pdb_1kjl=pdb_1kjl)
    if div_dir.is_relative_to(REPO_ROOT):
        work_div = Path(work_repo) / div_dir.relative_to(REPO_ROOT)
    else:
        work_div = div_dir

    staged: list[dict[str, Any]] = []
    for sh in COLAB_RFD4_SHARDS:
        sid = str(sh["shard_id"])
        in_dir = inputs_root / sid
        in_dir.mkdir(parents=True, exist_ok=True)

        raw_local = build_dir / f"raw_{sid}.cif"
        author_local = build_dir / f"author_{sid}.py"
        ann_local = in_dir / f"ann_{sid}.cif"
        spec_local = in_dir / f"spec_{sid}.yaml"

        raw_work = work_div / "colab_rfd4_build" / f"raw_{sid}.cif"
        ann_work = work_div / "colab_rfd4_inputs" / sid / f"ann_{sid}.cif"

        w16._write_raw_wave16_cif(
            raw_local,
            protein_chains=[
                ("A", ctx["chain_a"]),
                ("B", ctx["motif_b"]),
                ("C", ctx["motif_c"]),
                ("D", ctx["motif_d"]),
                ("Q", ctx["cc_q"]),
                ("R", ctx["cc_r"]),
                ("S", ctx["cc_s"]),
            ],
            ligand_chains=ctx["glycan_chains"],
            include_a3g3f_struct_conn=True,
            glycan_anchor_chain="A",
            glycan_anchor_resid=599,
        )
        exp_segs = [
            {
                "new_chain": False,
                "anchor_chain": "B",
                "anchor_resid": mg3v2.GAL3_V2_LEN,
                "insert_before": False,
                "seg_min": int(sh["c_range"][0]),
                "seg_max": int(sh["c_range"][1]),
                "force_helix": True,
            },
            {
                "new_chain": False,
                "anchor_chain": "B",
                "anchor_resid": 1,
                "insert_before": True,
                "seg_min": int(sh["n_range"][0]),
                "seg_max": int(sh["n_range"][1]),
                "force_helix": True,
            },
        ]
        author_local.write_text(
            w16.build_wave16_atomworks_author_script(
                raw_cif=raw_work,
                out_annotated_cif=ann_work,
                expandable_segments=exp_segs,
                hotspots_chain_a_seq_resids=(),
                cath_by_chain={"B": "3.30.70"},
                forbid_cys_pro_on_expandable=True,
            ),
            encoding="utf-8",
        )
        spec_local.write_text(
            f"{sid}:\n  input: /content/rfd4/inputs/ann_{sid}.cif\n  input_as_annotated_cif: true\n",
            encoding="utf-8",
        )
        staged.append(
            {
                **sh,
                "input_dir": str(in_dir),
                "ann_local": str(ann_local),
                "spec_local": str(spec_local),
                "author_work": str(work_div / "colab_rfd4_build" / f"author_{sid}.py"),
                "ann_work": str(ann_work),
            }
        )
    return staged


def enqueue_all_colab_rfd4_shards(
    *,
    div_dir: Path = DEFAULT_DIV_DIR,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    priority_score: int = DEFAULT_PRIORITY_SCORE,
    gpu_waterfall: Sequence[str] = DEFAULT_WATERFALL,
    overwrite: bool = True,
) -> list[dict[str, Any]]:
    """Enqueue all 4 validated Colab RFD4 diversity shards via `colab_pool_manager.py enqueue` CLI."""
    div_dir = Path(div_dir)
    queue_dir = Path(queue_dir)
    enqueued: list[dict[str, Any]] = []
    for sh in COLAB_RFD4_SHARDS:
        sid = str(sh["shard_id"])
        in_dir = div_dir / "colab_rfd4_inputs" / sid
        ann_cif = in_dir / f"ann_{sid}.cif"
        spec_yaml = in_dir / f"spec_{sid}.yaml"
        if not ann_cif.exists() or ann_cif.stat().st_size == 0:
            raise FileNotFoundError(f"Missing validated annotated CIF: {ann_cif}")
        if not spec_yaml.exists():
            raise FileNotFoundError(f"Missing Colab YAML spec: {spec_yaml}")
        out_dir = div_dir / "colab_rfd4_out" / sid
        cmd = [
            sys.executable,
            str(GLYCO_SCRIPTS_DIR / "colab_pool_manager.py"),
            "enqueue",
            "--queue-dir",
            str(queue_dir),
            "--job-id",
            sid,
            "--shard-id",
            sid,
            "--job-type",
            "rfd4",
            "--priority",
            str(int(priority_score)),
            "--gpu-waterfall",
            ",".join(gpu_waterfall),
            "--input-dir",
            str(in_dir),
            "--output-dir",
            str(out_dir),
            "--max-tokens",
            "450",
            "--rfd4-num-replicates",
            str(int(sh["n_designs"])),
            "--rfd4-seed",
            str(int(sh["seed"])),
            "--rfd4-override",
            f"inputs=/content/rfd4/inputs/spec_{sid}.yaml",
            "--rfd4-override",
            f"run_name_={sid}",
            "--rfd4-override",
            "recycle_strategy=thinking_medium",
            "--rfd4-override",
            "compile_lengths=null",
            "--rfd4-override",
            "~metrics",
        ]
        if overwrite:
            cmd.append("--overwrite")
        res = subprocess.run(cmd, text=True, capture_output=True, check=True)
        payload = json.loads(res.stdout)
        enqueued.append(payload)
    return enqueued


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage & enqueue 4 Colab RFD4 Mini-Gal3 diversity shards.")
    ap.add_argument("--div-dir", type=Path, default=DEFAULT_DIV_DIR)
    ap.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    ap.add_argument("--stage-only", action="store_true")
    ap.add_argument("--enqueue-only", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if not args.enqueue_only:
        staged = stage_colab_rfd4_shard_sources(div_dir=args.div_dir)
        print(json.dumps({"status": "STAGED_SOURCES", "shards": staged}, indent=2))
        if args.stage_only:
            return 0

    res = enqueue_all_colab_rfd4_shards(div_dir=args.div_dir, queue_dir=args.queue_dir)
    print(json.dumps({"status": "ENQUEUED_COLAB_RFD4", "count": len(res), "jobs": [r["enqueued"] for r in res]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
