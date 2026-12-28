from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
GLYCO_SCRIPTS = REPO_ROOT / "glyco_binders" / "scripts"
if str(GLYCO_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(GLYCO_SCRIPTS))

import run_optA_wt_upgraded_stalks as opta  # noqa: E402
import run_wave14b_trivalent_designs as w14b  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402


def test_build_optA_constructs_topologies_hygiene_and_msa() -> None:
    constructs = opta.build_optA_constructs()
    assert len(constructs) == 9

    by_id = {c["cand_id"]: c for c in constructs}
    assert len(by_id) == 9

    for cid, c in by_id.items():
        seq = str(c["sequence"])
        assert seq.count("C") == 0
        assert "HHHH" not in seq
        assert c["hygiene"]["hygiene_ok"] is True
        assert c["hygiene"]["n_pro_de_novo"] == 0
        assert c["hygiene"]["n_sequons"] == 0
        assert w16.GAL3_S3_S6_WT_C173S_SEQ in seq
        assert w16.GAL3_S3_S6_N174A_SEQ not in seq

        # Check stalk topology & adapter
        if c["stalk_id"] == "boyken_5izs_5l6hc3_1":
            assert c["topology"] == "stalk_n_head_c"
            assert seq.startswith(opta.BOYKEN_5IZS_SEQ + "AEAAK")
        else:
            assert c["topology"] == "head_n_stalk_c"
            assert seq.endswith("AEAAK" + opta.HBNET_5H_N18_SEQ) or seq.endswith(
                "AEAAK" + opta.load_cctri5h_mcmc1_seq()
            )

        # Verify MSA lines match exact query length
        msa_lines = [ln.strip() for ln in c["unpairedMsa"].splitlines() if ln.strip()]
        assert msa_lines[0] == ">query"
        assert msa_lines[1] == seq
        for row in msa_lines[3::2]:
            cols = "".join(ch for ch in row if not ch.islower())
            assert len(cols) == len(seq)

    # Specifically verify full Gal-3C N-term 5IZS + AEAAK + GAL3C_C173S_SEQ
    c_gal3_5izs = by_id["optA_gal3c_wt_boyken_5izs_5l6hc3_1"]
    assert c_gal3_5izs["sequence"] == opta.BOYKEN_5IZS_SEQ + "AEAAK" + w14b.GAL3C_C173S_SEQ


def test_generate_and_mocked_enqueue_optA(tmp_path: Path) -> None:
    run_dir = tmp_path / "optA_run"
    built = opta.generate_optA_inputs(run_dir=run_dir)
    assert built["n_constructs"] == 9
    assert built["n_apo_jsons"] == 18
    assert built["n_holo_jsons"] == 18

    apo_dir = run_dir / "inputs" / "apo3x"
    holo_dir = run_dir / "inputs" / "holo_a3g3f"
    assert len(list(apo_dir.glob("*.json"))) == 18
    assert len(list(holo_dir.glob("*.json"))) == 18

    sample_apo = json.loads((apo_dir / "optA_gal3c_wt_boyken_5izs_5l6hc3_1_apo3x_s101.json").read_text())
    assert [s["protein"]["id"] for s in sample_apo["sequences"]] == ["A", "B", "C"]
    assert sample_apo["modelSeeds"] == [101]

    sample_holo = json.loads((holo_dir / "optA_104_m01_hbnet_cctri_5h_n18_pos_n624_a3g3f_s202.json").read_text())
    assert [s["protein"]["id"] for s in sample_holo["sequences"] if "protein" in s] == ["A", "B", "C", "D"]
    assert len([s for s in sample_holo["sequences"] if "ligand" in s]) == 12
    assert len(sample_holo["bondedAtomPairs"]) == 12
    assert sample_holo["modelSeeds"] == [202]

    qdir = tmp_path / "pool_queue"
    enq = opta.enqueue_optA_shards(
        manifest_json=Path(built["manifest_json"]),
        queue_dir=qdir,
    )
    assert len(enq["jobs"]) == 2
    j1, j2 = enq["jobs"]
    assert j1["job_id"] == "optA_wt_upgraded_apo3x_s01"
    assert j1["priority"] == "high"
    assert j1["priority_score"] == 315
    assert j1["buckets"] == [512, 768]
    assert j1["gpu_waterfall"] == ["A100", "L4"]
    assert j1["explicit_gpu_waterfall"] is True
    assert j1["n_inputs"] == 18
    assert j1["max_tokens"] == 684

    assert j2["job_id"] == "optA_wt_upgraded_holo_a3g3f_s01"
    assert j2["priority"] == "high"
    assert j2["priority_score"] == 310
    assert j2["buckets"] == [768, 1024]
    assert j2["gpu_waterfall"] == ["A100", "L4"]
    assert j2["explicit_gpu_waterfall"] is True
    assert j2["n_inputs"] == 18
    assert j2["max_tokens"] == 1008

    for j in (j1, j2):
        qdata = json.loads(Path(j["queue_file"]).read_text())
        assert qdata["human_label"] == j["human_label"]
        assert qdata["priority_score"] == j["priority_score"]
