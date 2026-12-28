from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "glyco_binders" / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "glyco_binders" / "scripts"))

import enqueue_mini_gal3_div_stage2 as enq_div  # noqa: E402
import run_optA_wt_upgraded_stalks as opta  # noqa: E402


REAL_5_HEADS: list[dict[str, str]] = [
    {
        "cand_id": "bin2_89_104_bb01_sol02",
        "sequence": "AARLAEARALLAEAFARGEKLGRIALDFQRGNDVAFHFNPRFNENNRRVIVSNTKLDNNWGREERQDFDEFLARLAADAELQLALAELIRAAEEARR",
    },
    {
        "cand_id": "bin2_89_104_bb11_sol02",
        "sequence": "SRDELLQQILKWFGSYYLLNEEELKKLNRIALDFQRGNDVAFHFNPRFNENNRRVIVSNTKLDNNWGREERQDFDEVVTEAKTLSEEELEELAKKFEELKESLE",
    },
    {
        "cand_id": "bin2_89_104_bb06_sol02",
        "sequence": "DLFEKVKAYFYLEYQKNRKELEELGRIALDFQRGNDVAFHFNPRFNENNRRVIVSNTKLDNNWGREERQDFDEVLLEMERRYAEDKEAVEARAEEVKKLL",
    },
    {
        "cand_id": "bin1_75_88_bb03_sol01",
        "sequence": "MEEEKARKAFEELLEKGEKLGRIALDFQRGNDVAFHFNPRFNENNRRVIVSNTKLDNNWGREERQDFDETLRFHKDELIELLKAYKE",
    },
    {
        "cand_id": "bin3_105_120_bb08_sol01",
        "sequence": "SEVAERVRAIFDEILENEEELRKKGRIALDFQRGNDVAFHFNPRFNENNRRVIVSNTKLDNNWGREERQDLDALLAQYRQARAEGRVDDFLQRFVDLYKEREKEVKEY",
    },
]


def test_all_10_mg3_div_stage2_constructs_pass_hygiene() -> None:
    constructs = enq_div.build_mg3_div_stage2_constructs(REAL_5_HEADS)
    assert len(constructs) == 10
    assert len({c["cand_id"] for c in constructs}) == 10
    seq_5h = str(opta.HBNET_5H_N18_SEQ).strip().upper()
    for c in constructs:
        assert c["n_cys"] == 0
        assert c["n_denovo_pro"] == 0
        assert c["n_sequons"] == 0
        assert c["hygiene_ok"] is True
        assert c["linker_type"] == "direct_flush"
        assert c["linker_seq"] == ""
        assert c["subunit_len"] == c["head_len"] + c["stalk_len"]
        if c["stalk_short"] == "hbnet5h":
            assert c["stalk_id"] == "hbnet_cctri_5h_n18"
            assert c["sequence"].endswith(seq_5h)
        else:
            assert c["stalk_short"] == "mcmc6h"
            assert c["stalk_id"] == "cctri6h_mcmc1"
            assert c["stalk_len"] == 47


def test_enqueue_mg3_div_stage2_mocked(tmp_path: Path) -> None:
    tsv_p = tmp_path / "stage1b_holo3x_summary.tsv"
    with tsv_p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "cand_id",
                "seed",
                "stage1b_pass",
                "head_aligned_cterm_r_mean_A",
                "head_aligned_cterm_z_mean_A",
                "gal_iptm_mean",
                "sequence",
            ],
            delimiter="\t",
        )
        w.writeheader()
        for idx, h in enumerate(REAL_5_HEADS):
            w.writerow(
                {
                    "cand_id": h["cand_id"],
                    "seed": "101" if idx % 2 == 0 else "202",
                    "stage1b_pass": "True",
                    "head_aligned_cterm_r_mean_A": "16.0",
                    "head_aligned_cterm_z_mean_A": "13.0",
                    "gal_iptm_mean": "0.68",
                    "sequence": h["sequence"],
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

    enqueued_specs: list[dict] = []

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
        score = int(priority)
        return {
            "job_id": job_id,
            "job_type": job_type,
            "output_dir": str(output_dir),
            "input_dir": str(input_dir),
            "priority": "high" if score >= 250 else "normal",
            "priority_score": score,
            "gpu_waterfall": list(gpu_waterfall or []),
            "buckets": list(buckets or []),
            "n_inputs": len(list(Path(input_dir).glob("*.json"))),
            "max_tokens": 800,
        }

    def fake_enqueue(queue_dir: Path, spec: dict, *, overwrite: bool = False) -> Path:
        enqueued_specs.append(dict(spec))
        p = Path(queue_dir) / "pending" / f"{spec['job_id']}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(spec), encoding="utf-8")
        return p

    with patch.object(
        enq_div.mg3v2,
        "_build_v2_block_diagonal_msa",
        side_effect=lambda *, full_seq, s36_start_idx0, gal3_msa_json, mask_local_idx0=(): f">q\n{full_seq}\n",
    ):
        res = enq_div.enqueue_mg3_div_stage2(
            stage1b_tsv=tsv_p,
            out_dir=tmp_path / "stage2_out",
            queue_dir=tmp_path / "queue",
            ref_af3_json=ref_json,
            enqueue=True,
            build_spec_fn=fake_build_spec,
            enqueue_fn=fake_enqueue,
        )

    assert res["n_constructs"] == 10
    assert res["n_apo3x_jsons"] == 10
    assert res["n_apo2x_jsons"] == 10
    assert res["n_holo_jsons"] == 20
    assert res["n_shards"] == 8
    shard_ids = [s["job_id"] for s in enqueued_specs]
    assert shard_ids == [
        "mg3_div_s2_apo3x_s01",
        "mg3_div_s2_apo3x_s02",
        "mg3_div_s2_apo2x_s01",
        "mg3_div_s2_apo2x_s02",
        "mg3_div_s2_holo_s01",
        "mg3_div_s2_holo_s02",
        "mg3_div_s2_holo_s03",
        "mg3_div_s2_holo_s04",
    ]
    assert all(s["n_inputs"] == 5 for s in enqueued_specs)
    assert all(
        s["priority"] == "high"
        and s["priority_score"] == 340
        and s["gpu_waterfall"] == ["A100", "L4"]
        and s["explicit_gpu_waterfall"] is True
        for s in enqueued_specs
    )
