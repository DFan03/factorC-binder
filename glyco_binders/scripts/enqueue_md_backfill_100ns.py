#!/usr/bin/env python3
"""Safely enqueue 50 -> 100 ns MD backfill extensions (priority=10) ONLY after their 50 ns job is in `done/`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import colab_pool_manager as cpm  # noqa: E402

DEFAULT_PANEL_50NS_JOB_IDS: tuple[str, ...] = (
    "md_fht_s2_cp_bb02_sol02_hbnet5h_n624_a3g3f_50ns",
    "md_fht_s1_bb06_sol02_mcmc6h_n624_a3g3f_50ns",
    "md_fht_s2_cp_bb11_sol02_cctri4h_n624_a3g3f_50ns",
    "md_arm2_wt_gal3c_s1_rib_bb07_sol02_hbnet5h_n624_a3g3f_50ns",
)


def derive_100ns_backfill_job_id(job_id_50ns: str) -> str:
    """Derive deterministic `100 ns` backfill job_id from a `50 ns` job_id."""
    if job_id_50ns.endswith("_50ns"):
        return f"{job_id_50ns[:-5]}_100ns_ext"
    return f"{job_id_50ns}_100ns_ext"


def build_100ns_backfill_spec(done_spec_50ns: Mapping[str, Any], *, priority: int = 10) -> dict[str, Any]:
    """Build `100 ns` `--resume-checkpoint` backfill spec sharing the exact `shard_id` & `stage_prefix`."""
    jid_50 = str(done_spec_50ns["job_id"])
    jid_100 = derive_100ns_backfill_job_id(jid_50)
    mdp = dict(done_spec_50ns.get("md_params") or {})
    mdp["duration_ns"] = 100.0
    mdp["resume_checkpoint"] = True
    mdp["shard_id"] = str(mdp.get("shard_id") or jid_50)
    mdp["stage_prefix"] = str(mdp.get("stage_prefix") or "pos_n624_a3g3f")

    out_50 = Path(str(done_spec_50ns["output_dir"]))
    out_100 = out_50.with_name(jid_100)

    spec = cpm.build_job_spec(
        job_id=jid_100,
        job_type="md",
        output_dir=out_100,
        priority=int(priority),
        gpu_waterfall="G4",
        high_mem=bool(done_spec_50ns.get("high_mem", False)),
        full_bare_cif=done_spec_50ns.get("full_bare_cif"),
        input_struct=done_spec_50ns["input_struct"],
        af3_json=done_spec_50ns.get("af3_json"),
        md_params=mdp,
        skip_precheck=True,
    )
    if "human_label" in done_spec_50ns:
        spec["human_label"] = f"{done_spec_50ns['human_label']} [50->100ns backfill]"
    return spec


def enqueue_ready_100ns_backfills(
    queue_dir: Path,
    *,
    job_ids_50ns: Sequence[str] = DEFAULT_PANEL_50NS_JOB_IDS,
    priority: int = 10,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Check `done/` for finished `50 ns` jobs and enqueue non-racing `100 ns` backfill extensions."""
    dirs = cpm.init_queue_dirs(queue_dir)
    enqueued: list[str] = []
    skipped: list[dict[str, str]] = []

    for jid_50 in job_ids_50ns:
        done_p = dirs["done"] / f"{jid_50}.json"
        if not done_p.exists():
            skipped.append({"job_id_50ns": jid_50, "reason": "50ns_not_done"})
            continue
        spec_50 = json.loads(done_p.read_text(encoding="utf-8"))
        if str(spec_50.get("status", "done")) == "done_early_stop":
            skipped.append({"job_id_50ns": jid_50, "reason": "50ns_early_stopped"})
            continue
        jid_100 = derive_100ns_backfill_job_id(jid_50)
        if any((dirs[sub] / f"{jid_100}.json").exists() for sub in ("pending", "running", "done")):
            skipped.append({"job_id_50ns": jid_50, "reason": "100ns_already_exists"})
            continue
        spec_100 = build_100ns_backfill_spec(spec_50, priority=priority)
        if not dry_run:
            cpm.enqueue_job(queue_dir, spec_100)
        enqueued.append(jid_100)

    return {"enqueued": enqueued, "skipped": skipped, "dry_run": dry_run}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--queue-dir", type=Path, default=cpm.DEFAULT_QUEUE_DIR)
    ap.add_argument("--priority", type=int, default=10)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)
    res = enqueue_ready_100ns_backfills(args.queue_dir, priority=args.priority, dry_run=args.dry_run)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
