from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "glyco_binders" / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "glyco_binders" / "scripts"))

import enqueue_mg3v2_29_stage2 as enq29  # noqa: E402
import run_mini_gal3_v2 as mg3v2  # noqa: E402


def test_build_29_stage2_constructs_hygiene() -> None:
    constructs = enq29.build_29_stage2_constructs()
    assert len(constructs) == 6
    for c in constructs:
        assert c["n_cys"] == 0
        assert c["n_denovo_pro"] == 0
        assert c["n_sequons"] == 0
        assert c["stalk_id"] in ("hbnet_cctri_5h_n18", "cctri6h_mcmc1")


def test_materialize_and_enqueue_29_stage2_mocked(tmp_path: Path) -> None:
    tsv_p = tmp_path / "stage1b.tsv"
    with tsv_p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "cand_id",
                "seed",
                "stage1b_pass",
                "head_aligned_cterm_r_mean_A",
                "head_aligned_cterm_z_mean_A",
                "n_intact",
                "gal_iptm_mean",
                "sequence",
            ],
            delimiter="\t",
        )
        w.writeheader()
        w.writerow(
            {
                "cand_id": enq29.HEAD_29_ID,
                "seed": "101",
                "stage1b_pass": "True",
                "head_aligned_cterm_r_mean_A": "20.88",
                "head_aligned_cterm_z_mean_A": "15.46",
                "n_intact": "5",
                "gal_iptm_mean": "0.7067",
                "sequence": enq29.HEAD_29_SEQ,
            }
        )
        w.writerow(
            {
                "cand_id": "v2_split_nc_3h_19_nat",
                "seed": "202",
                "stage1b_pass": "True",
                "head_aligned_cterm_r_mean_A": "23.43",
                "head_aligned_cterm_z_mean_A": "6.98",
                "n_intact": "5",
                "gal_iptm_mean": "0.70",
                "sequence": "S" * 120,
            }
        )

    ref_json = tmp_path / "ref.json"
    ref_json.write_text(
        json.dumps(
            {
                "sequences": [
                    {"protein": {"id": "A", "sequence": "M" * 10}},
                    {"protein": {"id": "B", "sequence": "M" * 10}},
                    {"protein": {"id": "C", "sequence": "M" * 10}},
                    {"protein": {"id": "D", "sequence": "M" * 10}},
                    {"ligand": {"id": "E", "ccdCodes": ["NAG"]}},
                ],
                "bondedAtomPairs": [],
            }
        ),
        encoding="utf-8",
    )

    enqueued_calls: list[dict] = []

    def fake_build_spec(
        *,
        job_id: str | None,
        job_type: str,
        output_dir: Path | str,
        priority: str | int = "normal",
        gpu_waterfall=None,
        input_dir: Path | str | None = None,
        buckets=None,
    ) -> dict:
        return {
            "job_id": job_id,
            "job_type": job_type,
            "output_dir": str(output_dir),
            "input_dir": str(input_dir),
            "priority": priority,
            "priority_score": 300 if priority == "high" else 150,
            "gpu_waterfall": list(gpu_waterfall or []),
            "buckets": list(buckets or []),
            "n_inputs": len(list(Path(input_dir).glob("*.json"))),
            "max_tokens": 800,
        }

    def fake_enqueue(queue_dir: Path, spec: dict, *, overwrite: bool = False) -> Path:
        enqueued_calls.append(spec)
        p = Path(queue_dir) / "pending" / f"{spec['job_id']}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(spec), encoding="utf-8")
        return p

    with patch.object(
        enq29.mg3v2,
        "_build_v2_block_diagonal_msa",
        side_effect=lambda *, full_seq, s36_start_idx0, gal3_msa_json, mask_local_idx0=(): f">q\n{full_seq}\n",
    ):
        res = enq29.materialize_and_enqueue_29_stage2(
            stage1b_tsv=tsv_p,
            out_dir=tmp_path / "stage2_out",
            queue_dir=tmp_path / "queue",
            ref_af3_json=ref_json,
            priority="high",
            enqueue=True,
            build_spec_fn=fake_build_spec,
            enqueue_fn=fake_enqueue,
        )

    assert res["n_constructs"] == 6
    assert res["n_apo_jsons"] == 6
    assert res["n_holo_jsons"] == 12
    assert res["n_shards"] == 3
    assert res["pairing_decisions"][enq29.HEAD_29_ID]["short_h3_eligible"] is True
    assert res["pairing_decisions"]["v2_split_nc_3h_19_nat"]["short_h3_eligible"] is False
    assert len(enqueued_calls) == 3
    assert all(s["priority"] == "high" and s["gpu_waterfall"] == ["A100", "L4"] for s in enqueued_calls)
