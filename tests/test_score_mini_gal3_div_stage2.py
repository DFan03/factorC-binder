from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "glyco_binders" / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "glyco_binders" / "scripts"))

import score_mini_gal3_div_stage2 as s2_div  # noqa: E402


def test_resolve_div_construct_meta_from_manifest() -> None:
    mpath = (
        REPO_ROOT
        / "glyco_binders"
        / "runs"
        / "mini_gal3_div_75_120"
        / "stage2_stalk_fusion"
        / "stage2_enqueue_manifest.json"
    )
    data = json.loads(mpath.read_text(encoding="utf-8"))
    constructs = data["constructs"]
    assert len(constructs) == 10
    for c in constructs:
        meta = s2_div.resolve_div_construct_meta(c["cand_id"], c["sequence"], manifest_meta=c)
        hl = int(c["head_len"])
        sl = int(c["stalk_len"])
        assert 87 <= hl <= 108
        assert meta["head_span_0based"] == (0, hl)
        assert meta["cc_start_idx0"] == hl
        assert meta["cc_len"] == sl
        assert meta["subunit_len"] == hl + sl
        assert meta["s36_start_idx0"] == int(c["s36_start_idx0"])
        assert meta["stalk_short"] in ("hbnet5h", "mcmc6h")


def test_evaluate_gates_and_pick_passing_backbone_reps() -> None:
    good_a = {
        "cand_id": "bin1_75_88_bb03_sol01_hbnet5h",
        "base_cand_id": "bin1_75_88_bb03_sol01",
        "apo3x_tip_splay_A": 0.22,
        "apo3x_stalk_com_dist_max_A": 9.1,
        "apo3x_stalk_mean_pae_max_A": 1.6,
        "trimer_gt_dimer": True,
        "holo_status": "SCORED(2seeds)",
        "holo_n_intact": 6,
        "holo_n_gal": 3,
        "holo_core_fuc": 0,
        "holo_bare_clash": 0,
        "holo_severe_clashes_18A": 0,
        "holo_tip_splay_A": 0.30,
        "holo_stalk_com_dist_max_A": 9.5,
        "holo_stalk_mean_pae_max_A": 2.0,
        "holo_gal_iptm": 0.56,
        "holo_pass": True,
    }
    good_a_6h = {
        **good_a,
        "cand_id": "bin1_75_88_bb03_sol01_mcmc6h",
        "holo_stalk_mean_pae_max_A": 2.5,
    }
    bad_dimer = {
        **good_a,
        "cand_id": "bin2_89_104_bb01_sol02_hbnet5h",
        "base_cand_id": "bin2_89_104_bb01_sol02",
        "trimer_gt_dimer": False,
    }
    bad_apo_splay = {
        **good_a,
        "cand_id": "bin2_89_104_bb06_sol02_hbnet5h",
        "base_cand_id": "bin2_89_104_bb06_sol02",
        "apo3x_tip_splay_A": 1.25,
    }

    for row in (good_a, good_a_6h, bad_dimer, bad_apo_splay):
        h_ok, _ = s2_div.evaluate_holo_passing_gate(row)
        s_ok, _ = s2_div.evaluate_div_strict_gate(row)
        row["holo_gate_pass"] = h_ok
        row["strict_pass"] = s_ok

    assert good_a["strict_pass"] is True
    assert good_a_6h["strict_pass"] is True
    assert bad_dimer["holo_gate_pass"] is True
    assert bad_dimer["strict_pass"] is False
    assert bad_apo_splay["holo_gate_pass"] is True
    assert bad_apo_splay["strict_pass"] is False

    reps = s2_div.pick_passing_backbone_reps([good_a_6h, good_a, bad_dimer, bad_apo_splay])
    assert [r["cand_id"] for r in reps] == ["bin1_75_88_bb03_sol01_hbnet5h"]


def test_enqueue_div_rep_md_mocked(tmp_path: Path) -> None:
    sel_cif = tmp_path / "model.cif"
    sel_cif.write_text("data_test\n", encoding="utf-8")
    af3_json = tmp_path / "job.json"
    af3_json.write_text("{}\n", encoding="utf-8")
    fb_cif = tmp_path / "full_bare.cif"
    fb_cif.write_text("data_fb\n", encoding="utf-8")

    captured: dict[str, object] = {}

    def fake_build_spec(
        *,
        job_id: str,
        job_type: str,
        priority: int,
        gpu_waterfall: list[str],
        output_dir: Path,
        input_struct: Path,
        af3_json: Path,
        full_bare_cif: Path,
        md_params: dict[str, object],
    ) -> dict[str, object]:
        spec = {
            "job_id": job_id,
            "job_type": job_type,
            "priority": "high",
            "priority_score": priority,
            "gpu_waterfall": list(gpu_waterfall),
            "output_dir": str(output_dir),
            "input_struct": str(input_struct),
            "af3_json": str(af3_json),
            "full_bare_cif": str(full_bare_cif),
            "md_params": dict(md_params),
        }
        captured["spec"] = spec
        return spec

    def fake_enqueue(queue_dir: Path, spec: dict[str, object], *, overwrite: bool = True) -> Path:
        captured["queue_dir"] = queue_dir
        captured["overwrite"] = overwrite
        return queue_dir / "pending" / f"{spec['job_id']}.json"

    rep = {
        "cand_id": "bin1_75_88_bb03_sol01_hbnet5h",
        "base_cand_id": "bin1_75_88_bb03_sol01",
        "holo_selected_cif": str(sel_cif),
        "holo_af3_json": str(af3_json),
    }
    res = s2_div.enqueue_div_rep_md(
        rep,
        stage2_dir=tmp_path / "stage2",
        div_dir=tmp_path,
        queue_dir=tmp_path / "queue",
        full_bare_cif=fb_cif,
        build_spec_fn=fake_build_spec,
        enqueue_fn=fake_enqueue,
    )
    assert res["enqueued"] is True
    assert res["priority_score"] == 380
    assert res["gpu_waterfall"] == ["G4"]
    assert res["explicit_gpu_waterfall"] is True
    assert res["md_params"]["early_stop"] is True
    assert res["md_params"]["duration_ns"] == 100.0
