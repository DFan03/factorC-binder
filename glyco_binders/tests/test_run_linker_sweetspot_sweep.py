from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
GLYCO_SCRIPTS = REPO_ROOT / "glyco_binders" / "scripts"
if str(GLYCO_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(GLYCO_SCRIPTS))

import run_linker_sweetspot_sweep as lss  # noqa: E402
import run_optA_wt_upgraded_stalks as opta  # noqa: E402
import run_wave14b_trivalent_designs as w14b  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402


def test_w11_66_preflight_rejects_5aa_and_insufficient_reach() -> None:
    with pytest.raises(ValueError, match="W11-66 rejected"):
        lss.preflight_reach_check_w11_66(head_id="104_m01", stalk_id="hbnet_cctri_5h_n18", linker_seq="GSGSG")
    with pytest.raises(ValueError, match="W11-66 rejected"):
        lss.preflight_reach_check_w11_66(head_id="gal3c_wt", stalk_id="boyken_5izs_5l6hc3_1", linker_seq="AEAAK")
    # 8 aa (25.6 A) is below 1.15 * 26.3 A = 30.245 A for gal3c_wt + hbnet_cctri_5h_n18
    with pytest.raises(ValueError, match="W11-66 reach check failed"):
        lss.preflight_reach_check_w11_66(head_id="gal3c_wt", stalk_id="hbnet_cctri_5h_n18", linker_seq="GGSGGSGG")

    ok = lss.preflight_reach_check_w11_66(head_id="gal3c_wt", stalk_id="hbnet_cctri_5h_n18", linker_seq="GGSGGSGGSG")
    assert ok["reach_ok"] is True
    assert ok["extended_reach_A"] == pytest.approx(32.0)
    assert ok["required_reach_A"] == pytest.approx(30.245)


def test_build_sweetspot_constructs_panel_hygiene_and_msa() -> None:
    constructs = lss.build_sweetspot_constructs()
    assert len(constructs) == 15

    by_id = {c["cand_id"]: c for c in constructs}
    assert len(by_id) == 15
    assert sum(1 for c in constructs if c["shard_key"] == "mini104") == 6
    assert sum(1 for c in constructs if c["shard_key"] == "gal3c") == 9

    for cid, c in by_id.items():
        seq = str(c["sequence"])
        assert seq.count("C") == 0
        assert "HHHH" not in seq
        assert "AEAAK" not in c["linker_seq"]
        assert c["linker_len_aa"] >= 6
        assert c["reach_preflight"]["reach_ok"] is True
        assert c["hygiene"]["hygiene_ok"] is True
        assert c["hygiene"]["n_pro_de_novo"] == 0
        assert c["hygiene"]["n_sequons"] == 0
        assert w16.GAL3_S3_S6_WT_C173S_SEQ in seq
        assert w16.GAL3_S3_S6_N174A_SEQ not in seq

        # Verify MSA lines match exact query length
        msa_lines = [ln.strip() for ln in c["unpairedMsa"].splitlines() if ln.strip()]
        assert msa_lines[0] == ">query"
        assert msa_lines[1] == seq
        for row in msa_lines[3::2]:
            cols = "".join(ch for ch in row if not ch.islower())
            assert len(cols) == len(seq)

        # Free terminus check: stalk C-term free for all except direct 5IZS comparison
        if c["topology"] == "head_n_stalk_c":
            assert c["free_distal_end"] == "stalk_c_term"
            assert seq.endswith(c["linker_seq"] + opta.HBNET_5H_N18_SEQ) or seq.endswith(
                c["linker_seq"] + opta.load_cctri5h_mcmc1_seq()
            ) or seq.endswith(c["linker_seq"] + opta.BOYKEN_5IZS_SEQ)
        else:
            assert c["stalk_id"] == "boyken_5izs_5l6hc3_1"
            assert c["head_id"] == "gal3c_wt"
            assert c["free_distal_end"] == "head_c_term"
            assert seq == opta.BOYKEN_5IZS_SEQ + c["linker_seq"] + w14b.GAL3C_C173S_SEQ


def test_generate_and_mocked_enqueue_sweetspot_shards(tmp_path: Path) -> None:
    run_dir = tmp_path / "linker_sweetspot_sweep"
    built = lss.generate_sweetspot_inputs(run_dir=run_dir)
    assert built["n_constructs"] == 15
    assert built["n_total_jsons"] == 30

    mini_dir = run_dir / "inputs" / "mini104"
    gal3c_dir = run_dir / "inputs" / "gal3c"
    assert len(list(mini_dir.glob("*.json"))) == 12
    assert len(list(gal3c_dir.glob("*.json"))) == 18

    sample_json = json.loads(
        (gal3c_dir / "lss_gal3c_wt_gs10_hbnet_cctri_5h_n18_pos_n624_a3g3f_s101.json").read_text()
    )
    assert [s["protein"]["id"] for s in sample_json["sequences"] if "protein" in s] == ["A", "B", "C", "D"]
    assert len([s for s in sample_json["sequences"] if "ligand" in s]) == 12
    assert len(sample_json["bondedAtomPairs"]) == 12
    assert sample_json["modelSeeds"] == [101]

    qdir = tmp_path / "pool_queue"
    enq = lss.enqueue_sweetspot_shards(
        manifest_json=Path(built["manifest_json"]),
        queue_dir=qdir,
    )
    assert len(enq["jobs"]) == 2
    j1, j2 = enq["jobs"]

    assert j1["job_id"] == "linker_sweetspot_mini104_s01"
    assert j1["human_label"] == "Linker sweet-spot 6-10aa: #104 + 5-hep stalks on A3G3F"
    assert j1["n_inputs"] == 12
    assert j1["buckets"] == [768, 1024]

    assert j2["job_id"] == "linker_sweetspot_gal3c_s01"
    assert j2["human_label"] == "Linker sweet-spot 8-15aa: WT Gal-3C + 5IZS/5-hep on A3G3F"
    assert j2["n_inputs"] == 18
    assert j2["max_tokens"] > 1024
    assert j2["buckets"] == [768, 1024, 1280]

    for j in (j1, j2):
        assert j["priority"] == "high"
        assert j["priority_score"] == 325
        assert j["gpu_waterfall"] == ["A100", "L4"]
        assert j["explicit_gpu_waterfall"] is True
        qdata = json.loads(Path(j["queue_file"]).read_text())
        assert qdata["priority"] == "high"
        assert qdata["priority_score"] == 325
        assert qdata["human_label"] == j["human_label"]
        assert qdata["explicit_gpu_waterfall"] is True
        assert qdata["gpu_waterfall"] == ["A100", "L4"]
        assert qdata["buckets"] == j["buckets"]
