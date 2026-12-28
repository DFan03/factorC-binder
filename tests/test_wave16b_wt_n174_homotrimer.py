"""Unit tests for Wave 16b WT-N174 restored Mini-Gal3 homotrimer panel (100% offline/mocked)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import colab_pool_manager as cpm  # noqa: E402
import run_wave14b_trivalent_designs as w14b  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402
import run_wave16b_wt_n174_homotrimer as wt16b  # noqa: E402


def test_wt_s36_pocket_motif_matches_canonical_gal3c() -> None:
    """Verify exact WT Gal-3C C173S pocket motif (...GND...H...N...R...S[N174]...DNNW...E...R...)."""
    wt16b.verify_wt_s36_pocket_motif(w16.GAL3_S3_S6_WT_C173S_SEQ, label="wt_const")
    assert w16.GAL3_S3_S6_WT_C173S_SEQ == w14b.GAL3C_C173S_SEQ[32:75]
    assert w16.GAL3_S3_S6_WT_C173S_SEQ[wt16b.S36_N174_LOCAL_IDX0] == "N"
    assert w16.GAL3_S3_S6_N174A_SEQ[wt16b.S36_N174_LOCAL_IDX0] == "A"
    with pytest.raises(ValueError):
        wt16b.verify_wt_s36_pocket_motif(w16.GAL3_S3_S6_N174A_SEQ, label="n174a_must_fail")


def test_revert_n174a_across_all_champions_and_full_gal3c() -> None:
    """Confirm exact single A->N reversion at 1KJL 174 and zero Cys/His-tag/de-novo-Pro/sequon."""
    constructs = wt16b.build_wt_n174_homotrimer_constructs(include_full_gal3c_wt=True)
    assert len(constructs) == 6
    by_id = {c["cand_id"]: c for c in constructs}
    expected_ids = {
        "w16b_wt_16a_104_m01_h7_cctri",
        "w16b_wt_16a_104_m01_h9_cctri",
        "w16b_wt_16a_94_m01_h9_cctri",
        "w16b_wt_16a_74_m02_h9_cctri",
        "w16b_wt_16a_64_m02_h9_cctri",
        "w14c_tb_gal3_wt_h9_cctri",
    }
    assert set(by_id.keys()) == expected_ids

    for cid, c in by_id.items():
        seq = c["binder_chains"][0]["sequence"]
        assert seq.count("C") == 0, f"{cid} has Cys"
        assert "HHHH" not in seq, f"{cid} has His-tag"
        assert c["hygiene"]["hygiene_ok"] is True
        assert w16.GAL3_S3_S6_WT_C173S_SEQ in seq
        assert w16.GAL3_S3_S6_N174A_SEQ not in seq
        # Confirm WT Gal-3C pocket motif around N174
        assert "HFNPRFNENNRRVIVSNTKLDNNWGREERQ" in seq
        assert "GND" in seq
        assert c["n174_reversion"]["context_before"] == "RRVIVSATKLDNN"
        assert c["n174_reversion"]["context_after"] == "RRVIVSNTKLDNN"


def test_generate_wt_n174_af3_jsons_zero_n523(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Generate 66 glycoform-only AF3 JSONs and assert zero N523 jobs and exact seeds/states."""
    fake_target_seq = "A" * 50 + "N" + "A" * 127  # 178 aa
    fake_msa = ">query\n" + fake_target_seq + "\n"
    monkeypatch.setattr(
        w14b,
        "load_verified_s4s5_8ser_target",
        lambda full_bare_cif=None: {
            "target_id": "s4s5_8ser_549_726",
            "target_seq": fake_target_seq,
            "n624_local_1based": 51,
            "n_homolog_rows": 500,
            "msa_fields": (fake_msa, "", []),
        },
    )
    out_dir = tmp_path / "wt_n174_run"
    res = wt16b.generate_wt_n174_af3_jsons(out_dir=out_dir, include_full_gal3c_wt=True)
    assert res["status"] == "WT_N174_JSONS_BUILT"
    assert res["n_constructs"] == 6
    assert res["n_total_jsons"] == 66
    assert res["n_n523_jobs"] == 0

    all_jsons = sorted((out_dir / "inputs_all").glob("*.json"))
    assert len(all_jsons) == 66
    for jp in all_jsons:
        assert "n523" not in jp.name.lower()
        assert "ctld" not in jp.name.lower()
        payload = json.loads(jp.read_text(encoding="utf-8"))
        assert "n523" not in payload["name"].lower()
        assert len(payload["sequences"][0]["protein"]["sequence"]) == 178
        for prot in payload["sequences"][1:4]:
            p = prot["protein"]
            assert p["sequence"].count("C") == 0
            assert "HHHH" not in p["sequence"]
            assert w16.GAL3_S3_S6_WT_C173S_SEQ in p["sequence"]

    assert len(res["shards"]) == 6
    for sh in res["shards"]:
        assert sh["n_jsons"] == 11
        assert len(list(Path(sh["input_dir"]).glob("*.json"))) == 11


def test_enqueue_wt_n174_to_colab_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Colab enqueue uses exact schema, priority='high', and zero H100/T4/V5E1."""
    fake_target_seq = "A" * 50 + "N" + "A" * 127
    fake_msa = ">query\n" + fake_target_seq + "\n"
    monkeypatch.setattr(
        w14b,
        "load_verified_s4s5_8ser_target",
        lambda full_bare_cif=None: {
            "target_id": "s4s5_8ser_549_726",
            "target_seq": fake_target_seq,
            "n624_local_1based": 51,
            "n_homolog_rows": 500,
            "msa_fields": (fake_msa, "", []),
        },
    )
    out_dir = tmp_path / "wt_n174_run"
    built = wt16b.generate_wt_n174_af3_jsons(out_dir=out_dir, include_full_gal3c_wt=True)

    enqueued_specs: list[dict[str, Any]] = []

    def fake_build_spec(
        *,
        job_id: str,
        job_type: str,
        priority: str,
        gpu_waterfall: Sequence[str],
        input_dir: Path,
        output_dir: Path,
    ) -> dict[str, Any]:
        spec = {
            "job_id": job_id,
            "job_type": job_type,
            "priority": priority,
            "gpu_waterfall": cpm.effective_gpu_waterfall(
                {"job_id": job_id, "job_type": job_type, "gpu_waterfall": list(gpu_waterfall), "explicit_gpu_waterfall": True}
            ),
            "input_dir": str(input_dir),
            "output_dir": str(output_dir),
            "n_inputs": len(list(Path(input_dir).glob("*.json"))),
            "max_tokens": 721,
            "buckets": [256, 384, 512, 640, 768],
        }
        return spec

    def fake_enqueue(queue_dir: Path, spec: Mapping[str, Any], *, overwrite: bool = False) -> Path:
        enqueued_specs.append(dict(spec))
        p = Path(queue_dir) / "pending" / f"{spec['job_id']}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(dict(spec)), encoding="utf-8")
        return p

    res = wt16b.enqueue_wt_n174_to_colab(
        manifest_json=Path(built["manifest_json"]),
        queue_dir=tmp_path / "pool_queue",
        build_spec_fn=fake_build_spec,
        enqueue_fn=fake_enqueue,
    )
    assert res["status"] == "WT_N174_COLAB_ENQUEUED"
    assert res["n_jobs_enqueued"] == 6
    assert len(enqueued_specs) == 6
    for sp in enqueued_specs:
        assert sp["job_type"] == "af3_validate"
        assert sp["priority"] == "high"
        assert sp["gpu_waterfall"] == ["A100", "L4"]
        assert all(bad not in sp["gpu_waterfall"] for bad in ("H100", "T4", "V5E1"))


def test_score_wt_n174_outputs_partial_and_complete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify score_wt_n174_outputs writes exact TSV/JSON schema and tracks shard completeness."""
    out_dir = tmp_path / "wt_n174_run"
    (out_dir / "inputs_all").mkdir(parents=True, exist_ok=True)
    # Mark only 1 shard complete (11 jobs x 5 samples)
    comp_shard = "w16b_wt_n174_64_m02_h9"
    comp_cid = "w16b_wt_16a_64_m02_h9_cctri"
    for st_name, _gf, seeds in wt16b.GLYCOFORM_STATES:
        for s in seeds:
            jdir = out_dir / "af3_out_colab" / comp_shard / "val_af3" / f"{comp_cid}_{st_name}_s{s}"
            for smp in range(5):
                sdir = jdir / f"seed-{s}_sample-{smp}"
                sdir.mkdir(parents=True, exist_ok=True)
                (sdir / "model.cif").write_text("data_test\n", encoding="utf-8")
                (sdir / "summary_confidences.json").write_text('{"ranking_score": 0.9}\n', encoding="utf-8")

    monkeypatch.setattr(wt16b.w14, "resolve_full_bare_cif", lambda full_bare_cif=None: tmp_path / "nonexistent.cif")

    def fake_score_state(
        *,
        cand: Mapping[str, Any],
        state_name: str,
        seed_runs: Sequence[tuple[int, Path, Path]],
        full_bare_map: Any,
        max_bond_len_A: float = 2.2,
    ) -> dict[str, Any]:
        cid = str(cand["cand_id"])
        is_complete_cand = cid == comp_cid
        if not is_complete_cand:
            return {
                "state_name": state_name,
                "status": "MISSING_AF3_OUTPUTS",
                "intact": False,
                "state_pass": False,
                "n_intact_samples": 0,
            }
        return {
            "state_name": state_name,
            "status": "OK",
            "intact": True,
            "state_pass": True,
            "n_intact_samples": 15 if state_name == "pos_n624_a3g3f" else 10,
            "best_seed": 101,
            "best_sample": "seed-101_sample-0",
            "gal_iptm_mean": 0.72 if state_name == "pos_n624_a3g3f" else 0.41,
            "n_gals_engaged_c45": 3 if state_name == "pos_n624_a3g3f" else 1,
            "ch_pi_trp_tyr_gal": 3,
            "o4_hbond_ok": True,
            "min_gal_o34_dist_A": 2.75,
            "core_fuc_c45": 0,
            "core_cf_c45": 0,
            "full_bare_clash_3A": 0,
            "gal_o34_steric_close_contact_DIAGNOSTIC": False,
            "gal_arm_iptms": {"D": 0.72},
            "core_fuc_iptm": 0.05,
        }

    res = wt16b.score_wt_n174_outputs(
        out_dir=out_dir,
        include_full_gal3c_wt=True,
        score_state_fn=fake_score_state,
    )
    assert res["status"] == "WT_N174_SCORE_COMPLETE"
    assert res["n_constructs"] == 6
    assert res["n_shards_complete"] == 1
    assert res["n_pos_pass_designs"] == 1
    assert res["n_panel_pass_designs"] == 1

    tsv_lines = Path(res["summary_tsv"]).read_text(encoding="utf-8").splitlines()
    assert len(tsv_lines) == 7
    header = tsv_lines[0].split("\t")
    assert header == list(wt16b.WT_N174_TSV_FIELDS)
    scores_doc = json.loads(Path(res["scores_json"]).read_text(encoding="utf-8"))
    assert scores_doc["n_shards_complete"] == 1

