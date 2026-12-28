"""Unit tests for `glyco_binders/scripts/stream_colab_rfd4_h3_elbow.py`."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_fixed_head_trimer_design as fht  # noqa: E402
import run_mg3v2_29_fixed_head_s1 as r29  # noqa: E402
import stream_colab_rfd4_h3_elbow as sh3  # noqa: E402


def test_parse_fixed_head_h3_segments_29_and_bin3() -> None:
    elbow = "EELKKAKEELKKAAA"
    seq = r29.HEAD_29_SEQ + elbow + fht.CCTRI_SEQ
    seg = sh3.parse_fixed_head_h3_segments(seq, head_seq=r29.HEAD_29_SEQ, label="test29")
    assert seg["head_len"] == 118
    assert seg["elbow_seq"] == elbow
    assert seg["elbow_len"] == 15
    assert seg["native_pro_positions_1based"] == [44]
    assert len(seg["fixed_indices_0based"]) == 118 + len(fht.CCTRI_CORE_TAIL_SEQ)


def test_discover_unstreamed_done_shards(tmp_path: Path) -> None:
    q_dir = tmp_path / "queue"
    (q_dir / "done").mkdir(parents=True)
    stream_root = tmp_path / "streamed"
    h3_root = tmp_path / "h3"
    out_dir = h3_root / "colab_rfd4_out" / "rfd4_colab_h3_v2_29_l1_1_sol01" / "inference_samples" / "s0"
    out_dir.mkdir(parents=True)
    (out_dir / "x_generated.cif").write_text("data_x\n", encoding="utf-8")

    (q_dir / "done" / "rfd4_colab_h3_v2_29_l1_1_sol01.json").write_text(
        json.dumps({"job_id": "rfd4_colab_h3_v2_29_l1_1_sol01", "output_dir": str(out_dir.parents[1])}),
        encoding="utf-8",
    )
    disc = sh3.discover_unstreamed_done_shards(queue_dir=q_dir, stream_root=stream_root, colab_h3_root=h3_root)
    assert len(disc) == 1
    assert disc[0]["shard_id"] == "rfd4_colab_h3_v2_29_l1_1_sol01"
    assert disc[0]["n_cifs"] == 1
    assert disc[0]["already_enqueued"] is False


def test_verify_af3_json_w11_58_catches_tampered_bonds(tmp_path: Path) -> None:
    ref = json.loads(sh3.DEFAULT_REF_AF3_JSON.read_text(encoding="utf-8"))
    bad = dict(ref)
    bad["sequences"] = list(ref["sequences"])
    bad["sequences"][1] = {
        "protein": {
            "id": "B",
            "sequence": r29.HEAD_29_SEQ + "EELKKAKEELKKAAA" + fht.CCTRI_SEQ,
            "unpairedMsa": "",
            "pairedMsa": "",
            "templates": [],
        }
    }
    bad["sequences"][2] = {**bad["sequences"][1], "protein": {**bad["sequences"][1]["protein"], "id": "C"}}
    bad["sequences"][3] = {**bad["sequences"][1], "protein": {**bad["sequences"][1]["protein"], "id": "D"}}
    bad["bondedAtomPairs"] = list(ref["bondedAtomPairs"])[:-1]
    jp = tmp_path / "bad_holo.json"
    jp.write_text(json.dumps(bad), encoding="utf-8")

    with pytest.raises(ValueError, match="W11-58 bondedAtomPairs mismatch"):
        sh3.verify_af3_json_w11_58(jp)


def test_stage_and_enqueue_shard_af3_mocked(tmp_path: Path) -> None:
    stream_root = tmp_path / "streamed"
    sid = "rfd4_colab_h3_v2_29_l1_1_sol01"
    sh_dir = stream_root / sid
    sh_dir.mkdir(parents=True)
    q_dir = tmp_path / "queue"
    (q_dir / "pending").mkdir(parents=True)

    rows = []
    elbows = [
        "EELKKAKEELKKAAA",
        "DAEAAAKKAAEEAAK",
        "SEELKAAAEELKAAA",
        "DAEAAKKEELKKAAA",
    ]
    for i, elb in enumerate(elbows, start=1):
        h_only = r29.HEAD_29_SEQ + elb
        full = h_only + fht.CCTRI_SEQ
        rows.append(
            {
                "rank": i,
                "cand_id": f"s1_v2_29_l1_1_sol01_bb{i:02d}_sol01",
                "shard_id": sid,
                "head_id": "v2_split_nc_3h_29_l1_1_sol01",
                "short_id": "v2_29_l1_1_sol01",
                "bb_id": f"s1_v2_29_l1_1_sol01_bb{i:02d}",
                "seq_source": "soluble_mpnn",
                "prefilter_pass": True,
                "subunit_len": len(full),
                "head_len": len(r29.HEAD_29_SEQ),
                "elbow_seq": elb,
                "elbow_len": len(elb),
                "n_cys": 0,
                "n_denovo_pro": 0,
                "n_sequons": 0,
                "clashes_new_env_22A": 0,
                "head_only_seq": h_only,
                "sequence": full,
            }
        )
    with (sh_dir / "summary.tsv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sh3.STREAM_SUMMARY_FIELDS), delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    mf = sh3.stage_and_enqueue_shard_af3(
        sid,
        stream_root=stream_root,
        queue_dir=q_dir,
        top_k_apo=4,
        top_k_stage2=2,
        stage1a_priority=455,
        stage2_priority=450,
        enqueue=True,
    )
    assert mf["w11_58_all_jsons_verified"] is True
    assert mf["stage1a_priority"] == 455
    assert mf["stage2_priority"] == 450
    assert mf["gpu_waterfall"] == ["A100", "L4"]
    assert len(mf["stage1a_apo_cand_ids"]) == 4
    assert len(mf["stage2_base_cand_ids"]) == 2
    assert mf["n_stage2_constructs"] == 6  # 2 elbows x 3 stalks (wlt7h, mcmc6h, hbnet5h)
    pending_files = list((q_dir / "pending").glob("*.json"))
    assert len(pending_files) == mf["n_af3_shards"]
    assert (sh_dir / f".done_af3_enqueued_{sid}").is_file()
