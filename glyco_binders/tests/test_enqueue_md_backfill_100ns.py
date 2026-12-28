from __future__ import annotations

import json
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import colab_pool_manager as cpm  # noqa: E402
import enqueue_md_backfill_100ns as b100  # noqa: E402


def _make_done_50ns_spec(tmp_path: Path, jid: str, *, status: str = "done") -> dict:
    cif = tmp_path / "model.cif"
    af3 = tmp_path / "model.json"
    cif.write_text("data_test\n", encoding="utf-8")
    af3.write_text('{"bondedAtomPairs": []}', encoding="utf-8")
    return {
        "job_id": jid,
        "job_type": "md",
        "status": status,
        "output_dir": str(tmp_path / "md_out" / jid),
        "input_struct": str(cif),
        "af3_json": str(af3),
        "full_bare_cif": None,
        "md_params": {
            "md_mode": "wave15_complex",
            "duration_ns": 50.0,
            "resume_checkpoint": True,
            "shard_id": "shared_drive_shard_100ns",
            "stage_prefix": "pos_n624_a3g3f",
            "binder_chains": "B,C,D",
            "target_chain": "A",
        },
        "human_label": "Panel Trimer",
    }


def test_enqueue_ready_100ns_backfills_no_race_until_50ns_done(tmp_path: Path) -> None:
    qdir = tmp_path / "pool_queue"
    dirs = cpm.init_queue_dirs(qdir)

    j1 = "md_fht_s1_bb06_sol02_mcmc6h_n624_a3g3f_50ns"
    j2 = "md_fht_s2_cp_bb02_sol02_hbnet5h_n624_a3g3f_50ns"
    j3 = "md_fht_s2_cp_bb11_sol02_cctri4h_n624_a3g3f_50ns"

    # j1 in running/ (must NOT enqueue 100ns), j2 in done/ (MUST enqueue), j3 early-stopped (must NOT enqueue)
    (dirs["running"] / f"{j1}.json").write_text(json.dumps(_make_done_50ns_spec(tmp_path, j1)), encoding="utf-8")
    (dirs["done"] / f"{j2}.json").write_text(json.dumps(_make_done_50ns_spec(tmp_path, j2, status="done")), encoding="utf-8")
    (dirs["done"] / f"{j3}.json").write_text(json.dumps(_make_done_50ns_spec(tmp_path, j3, status="done_early_stop")), encoding="utf-8")

    res = b100.enqueue_ready_100ns_backfills(qdir, job_ids_50ns=(j1, j2, j3), priority=10)
    assert res["enqueued"] == ["md_fht_s2_cp_bb02_sol02_hbnet5h_n624_a3g3f_100ns_ext"]
    reasons = {item["job_id_50ns"]: item["reason"] for item in res["skipped"]}
    assert reasons[j1] == "50ns_not_done"
    assert reasons[j3] == "50ns_early_stopped"

    ext_path = dirs["pending"] / "md_fht_s2_cp_bb02_sol02_hbnet5h_n624_a3g3f_100ns_ext.json"
    ext = json.loads(ext_path.read_text(encoding="utf-8"))
    assert ext["priority_score"] == 10
    assert ext["priority"] == "backfill"
    assert ext["gpu_waterfall"] == ["G4"]
    assert ext["md_params"]["duration_ns"] == 100.0
    assert ext["md_params"]["resume_checkpoint"] is True
    assert ext["md_params"]["shard_id"] == "shared_drive_shard_100ns"
    assert ext["md_params"]["stage_prefix"] == "pos_n624_a3g3f"

    # Second run is idempotent
    res2 = b100.enqueue_ready_100ns_backfills(qdir, job_ids_50ns=(j1, j2, j3), priority=10)
    assert res2["enqueued"] == []
