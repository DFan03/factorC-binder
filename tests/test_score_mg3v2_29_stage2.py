from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "glyco_binders" / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "glyco_binders" / "scripts"))

import enqueue_mg3v2_29_stage2 as enq29  # noqa: E402
import score_mg3v2_29_stage2 as s2_29  # noqa: E402


def test_resolve_construct_meta_for_all_6() -> None:
    constructs = enq29.build_29_stage2_constructs()
    assert len(constructs) == 6
    for c in constructs:
        meta = s2_29.resolve_construct_meta(c["cand_id"], c["sequence"], manifest_meta=c)
        assert meta["head_span_0based"] == (0, len(enq29.HEAD_29_SEQ))
        assert meta["s36_span_0based"] == (26, 70)
        assert meta["linker_span_0based"] == (len(enq29.HEAD_29_SEQ), len(enq29.HEAD_29_SEQ) + len(c["linker_seq"]))
        assert meta["cc_start_idx0"] == meta["subunit_len"] - meta["cc_len"]
        assert meta["cc_len"] in (40, 47)


def test_evaluate_cluster3_gate_and_pick_rep() -> None:
    good = {
        "cand_id": "mg3v2_29_gsaeaak_hbnet5h",
        "apo3x_tip_splay_A": 0.42,
        "apo3x_stalk_com_dist_max_A": 9.8,
        "holo_status": "SCORED(2seeds)",
        "holo_n_intact": 5,
        "holo_n_gal": 3,
        "holo_core_fuc": 0,
        "holo_bare_clash": 0,
        "holo_tip_splay_A": 0.35,
        "holo_stalk_com_dist_max_A": 10.2,
        "holo_stalk_mean_pae_max_A": 2.4,
        "holo_gal_iptm": 0.62,
        "holo_pass": True,
    }
    ok, reasons = s2_29.evaluate_cluster3_gate(good)
    assert ok is True
    assert reasons == ""

    bad_splay = {**good, "cand_id": "mg3v2_29_aeaak_hbnet5h", "holo_tip_splay_A": 0.75}
    ok_bad, reasons_bad = s2_29.evaluate_cluster3_gate(bad_splay)
    assert ok_bad is False
    assert "holo_tip_splay=0.750>0.5" in reasons_bad

    bad_apo = {**good, "apo3x_stalk_com_dist_max_A": 12.5}
    ok_apo, reasons_apo = s2_29.evaluate_cluster3_gate(bad_apo)
    assert ok_apo is False
    assert "apo3x_stalk_com_max=12.50>12.0" in reasons_apo

    rep = s2_29._pick_top_cluster3_rep(
        [
            {**bad_splay, "cluster3_pass": False},
            {**good, "cluster3_pass": True},
        ]
    )
    assert rep is not None
    assert rep["cand_id"] == "mg3v2_29_gsaeaak_hbnet5h"


def test_enqueue_cluster3_rep_md_mocked(tmp_path: Path) -> None:
    cif = tmp_path / "model.cif"
    cif.write_text("data_test\n", encoding="utf-8")
    af3_j = tmp_path / "in.json"
    af3_j.write_text(json.dumps({"name": "test"}), encoding="utf-8")
    fb_cif = tmp_path / "full_bare.cif"
    fb_cif.write_text("data_fb\n", encoding="utf-8")

    captured: dict = {}

    def fake_build_spec(
        *,
        job_id: str | None,
        job_type: str,
        output_dir: Path | str,
        priority: str | int = "normal",
        gpu_waterfall=None,
        input_struct: Path | str | None = None,
        af3_json: Path | str | None = None,
        full_bare_cif: Path | str | None = None,
        md_params=None,
    ) -> dict:
        captured["build"] = {
            "job_id": job_id,
            "job_type": job_type,
            "output_dir": str(output_dir),
            "priority": priority,
            "gpu_waterfall": list(gpu_waterfall),
            "input_struct": str(input_struct),
            "af3_json": str(af3_json),
            "full_bare_cif": str(full_bare_cif),
            "md_params": dict(md_params),
        }
        return {
            "job_id": job_id,
            "job_type": job_type,
            "priority": "high",
            "priority_score": int(priority),
            "gpu_waterfall": list(gpu_waterfall),
            "md_params": dict(md_params),
            "pre_md_glycan_check": {"covalent_ok": True},
        }

    def fake_enqueue(queue_dir: Path, spec: dict, *, overwrite: bool = False) -> Path:
        captured["enqueue"] = (Path(queue_dir), dict(spec), overwrite)
        return Path(queue_dir) / "pending" / f"{spec['job_id']}.json"

    res = s2_29.enqueue_cluster3_rep_md(
        {
            "cand_id": "mg3v2_29_gsaeaak_hbnet5h",
            "holo_selected_cif": str(cif),
            "holo_af3_json": str(af3_j),
        },
        stage2_dir=tmp_path,
        pilot_dir=tmp_path,
        queue_dir=tmp_path / "q",
        full_bare_cif=fb_cif,
        build_spec_fn=fake_build_spec,
        enqueue_fn=fake_enqueue,
    )
    assert res["enqueued"] is True
    assert res["priority"] == "high"
    assert res["priority_score"] == 380
    assert res["gpu_waterfall"] == ["G4"]
    assert captured["build"]["md_params"]["early_stop"] is True
    assert captured["build"]["md_params"]["frame0_stalk_com_max_A"] == 16.0
    assert captured["build"]["md_params"]["stalk_abs_com_max_A"] == 20.0
    assert captured["build"]["md_params"]["duration_ns"] == 100.0
