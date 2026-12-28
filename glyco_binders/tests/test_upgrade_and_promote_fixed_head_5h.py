#!/usr/bin/env python3
"""Unit tests for `upgrade_and_promote_fixed_head_5h.py` and S2 Stage-1B scoring updates."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
GLYCO_SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
if str(GLYCO_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(GLYCO_SCRIPTS_DIR))

import run_fixed_head_trimer_design as fht  # noqa: E402
import score_fixed_head_stage1b_holo as s1b  # noqa: E402
import upgrade_and_promote_fixed_head_5h as up5h  # noqa: E402


def _write_fake_summary_tsv(path: Path, rows: list[dict[str, str]]) -> Path:
    fields = ["cand_id", "strategy", "sequence"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return path


def _write_fake_ref_af3_json(path: Path) -> Path:
    payload = {
        "name": "ref_holo",
        "modelSeeds": [101],
        "dialect": "alphafold3",
        "version": 1,
        "sequences": [
            {"protein": {"id": "A", "sequence": "M" * 20, "unpairedMsa": ">q\n" + "M" * 20 + "\n", "pairedMsa": "", "templates": []}},
            {"protein": {"id": "B", "sequence": "M" * 10}},
            {"protein": {"id": "C", "sequence": "M" * 10}},
            {"protein": {"id": "D", "sequence": "M" * 10}},
            {"ligand": {"id": "N", "ccdCodes": ["GAL"]}},
        ],
        "bondedAtomPairs": [[["A", 1, "ND2"], ["E", 1, "C1"]]],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _write_fake_mcmc_json(path: Path) -> Path:
    seq = "GEIAAIKQEIAAIKKEIAAIKWEIAAIKQEIAAIKQEIAA"
    path.write_text(json.dumps({"sequences": [{"protein": {"id": "A", "sequence": seq}}]}), encoding="utf-8")
    return path


def _mock_build_spec(
    *,
    job_id: str | None,
    job_type: str,
    output_dir: Path | str,
    priority: str | int = "normal",
    gpu_waterfall=None,
    input_dir: Path | str | None = None,
    buckets=None,
) -> dict:
    jsons = sorted(Path(input_dir).glob("*.json")) if input_dir else []
    return {
        "job_id": job_id,
        "job_type": job_type,
        "priority": str(priority),
        "priority_score": 300 if str(priority) == "high" else 200,
        "output_dir": str(output_dir),
        "input_dir": str(input_dir),
        "n_inputs": len(jsons),
        "max_tokens": 720,
        "buckets": list(buckets or [768]),
        "gpu_waterfall": list(gpu_waterfall or ["A100", "L4"]),
    }


def _mock_enqueue(queue_dir: Path, spec: dict, *, overwrite: bool = False) -> Path:
    pdir = Path(queue_dir) / "pending"
    pdir.mkdir(parents=True, exist_ok=True)
    p = pdir / f"{spec['job_id']}.json"
    p.write_text(json.dumps(spec), encoding="utf-8")
    return p


def test_upgrade_s1_5h_preserves_head_elbow_and_enqueues_4_shards(tmp_path: Path) -> None:
    out_dir = tmp_path / "run"
    out_dir.mkdir(parents=True)
    q_dir = tmp_path / "pool_queue"
    ref_json = _write_fake_ref_af3_json(tmp_path / "ref.json")
    mcmc_json = _write_fake_mcmc_json(tmp_path / "mcmc.json")

    s1_rows = [
        {
            "cand_id": "s1_elbow_10_14_bb06_sol02",
            "strategy": "strategy1_104_H3_elbow",
            "sequence": fht.HEAD_104_M01_SEQ + "ERKAADEAAGKG" + fht.CCTRI_SEQ,
        },
        {
            "cand_id": "s1_elbow_10_14_bb08_sol01",
            "strategy": "strategy1_104_H3_elbow",
            "sequence": fht.HEAD_104_M01_SEQ + "EARARGAATGEGA" + fht.CCTRI_SEQ,
        },
        {
            "cand_id": "s1_elbow_10_14_bb16_sol02",
            "strategy": "strategy1_104_H3_elbow",
            "sequence": fht.HEAD_104_M01_SEQ + "ERAAAGAADITSGA" + fht.CCTRI_SEQ,
        },
    ]
    _write_fake_summary_tsv(out_dir / "summary.tsv", s1_rows)

    res = up5h.upgrade_and_enqueue_s1_5h(
        out_dir=out_dir,
        queue_dir=q_dir,
        ref_af3_json=ref_json,
        mcmc_json=mcmc_json,
        enqueue=True,
        build_spec_fn=_mock_build_spec,
        enqueue_fn=_mock_enqueue,
    )

    assert res["status"] == "S1_5H_ENQUEUED"
    assert res["n_constructs"] == 6
    assert res["n_holo_jsons"] == 12
    assert res["n_apo3x_jsons"] == 6
    assert res["n_apo2x_jsons"] == 6
    assert [s["job_id"] for s in res["shards"]] == [
        "fht_s1_5h_holo_s01",
        "fht_s1_5h_holo_s02",
        "fht_s1_5h_apo3x_s01",
        "fht_s1_5h_apo2x_s01",
    ]
    for s in res["shards"]:
        assert s["n_inputs"] == 6
        assert s["priority"] == "high"
        assert s["gpu_waterfall"] == ["A100", "L4"]
        assert Path(s["pending_json"]).is_file()

    for c in res["constructs"]:
        assert c["n_cys"] == 0
        assert c["n_denovo_pro"] == 0
        assert c["n_sequons"] == 0
        assert c["sequence"].startswith(fht.HEAD_104_M01_SEQ)
        assert c["subunit_len"] == c["head_elbow_len"] + 40

    apo2x_files = sorted((out_dir / "af3_ready" / "stage2_s1_5h" / "apo_2x").glob("*.json"))
    assert len(apo2x_files) == 6
    sample_a2 = json.loads(apo2x_files[0].read_text())
    assert [x["protein"]["id"] for x in sample_a2["sequences"]] == ["A", "B"]


def test_promote_s2_cp_stage1b_to_stage2_builds_4h_and_5h(tmp_path: Path) -> None:
    out_dir = tmp_path / "run"
    out_dir.mkdir(parents=True)
    q_dir = tmp_path / "pool_queue"
    ref_json = _write_fake_ref_af3_json(tmp_path / "ref.json")

    cp_win_seq = fht.HEAD_D29_A80_SEQ + "KSE" + fht.HEAD_S1_G27_SEQ + "GGDTSAT" + fht.CCTRI_SEQ
    cp_lose_seq = fht.HEAD_D29_A80_SEQ + "KGE" + fht.HEAD_S1_G27_SEQ + "GGDTGAT" + fht.CCTRI_SEQ
    _write_fake_summary_tsv(
        out_dir / "summary.tsv",
        [
            {"cand_id": "s2_cp_turn_cap_bb02_sol01", "strategy": "strategy2_CP_104_S3S4", "sequence": cp_win_seq},
            {"cand_id": "s2_cp_turn_cap_bb03_sol01", "strategy": "strategy2_CP_104_S3S4", "sequence": cp_lose_seq},
        ],
    )

    s1b_tsv = out_dir / "stage1b_holo3x_s2_summary.tsv"
    fields = [
        "cand_id", "seed", "stage1b_pass", "intact", "n_gal_engaged",
        "core_fuc_c45", "sushi4_clash_22A", "glycan_clash_22A", "severe_clashes_18A", "full_bare_clash_3A",
    ]
    with s1b_tsv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for sd in ("101", "202"):
            w.writerow({
                "cand_id": "s2_cp_turn_cap_bb02_sol01", "seed": sd, "stage1b_pass": "True", "intact": "True",
                "n_gal_engaged": "3", "core_fuc_c45": "0", "sushi4_clash_22A": "0",
                "glycan_clash_22A": "0", "severe_clashes_18A": "0", "full_bare_clash_3A": "0",
            })
        w.writerow({
            "cand_id": "s2_cp_turn_cap_bb03_sol01", "seed": "101", "stage1b_pass": "False", "intact": "True",
            "n_gal_engaged": "2", "core_fuc_c45": "0", "sushi4_clash_22A": "0",
            "glycan_clash_22A": "0", "severe_clashes_18A": "0", "full_bare_clash_3A": "0",
        })

    res = up5h.promote_s2_cp_stage1b_to_stage2(
        out_dir=out_dir,
        stage1b_s2_tsv=s1b_tsv,
        queue_dir=q_dir,
        ref_af3_json=ref_json,
        enqueue=True,
        build_spec_fn=_mock_build_spec,
        enqueue_fn=_mock_enqueue,
    )
    assert res["status"] == "S2_STAGE2_ENQUEUED"
    assert res["selection"]["selected_cand_ids"] == ["s2_cp_turn_cap_bb02_sol01"]
    assert res["n_constructs"] == 2
    assert res["n_enqueued_holo"] == 4
    assert res["n_enqueued_apo3x"] == 2
    assert {c["cand_id"] for c in res["constructs"]} == {
        "s2_cp_turn_cap_bb02_sol01_cctri4h",
        "s2_cp_turn_cap_bb02_sol01_hbnet5h",
    }
    for c in res["constructs"]:
        assert c["n_cys"] == 0
        assert c["n_denovo_pro"] == 0
        assert c["n_sequons"] == 0


def test_resolve_input_af3_json_finds_stage1b_holo3x_shards(tmp_path: Path) -> None:
    jp = tmp_path / "stage1b_holo3x_shards" / "fht_stage1b_holo3x_s2_w1_s01" / "job_a.json"
    jp.parent.mkdir(parents=True)
    jp.write_text("{}", encoding="utf-8")
    assert s1b._resolve_input_af3_json(tmp_path, "fht_stage1b_holo3x_s2_w1_s01", "job_a") == jp


def test_hygiene_rejects_cys_and_sequon() -> None:
    bad_cys = fht.HEAD_104_M01_SEQ + "ERKAADEAAGKC" + up5h.HBNET_5H_N18_SEQ
    with pytest.raises(ValueError, match="sequence hygiene failed"):
        up5h.verify_fixed_head_sequence_hygiene(bad_cys, strategy="strategy1_104_H3_elbow", label="bad_cys")
