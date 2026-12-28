"""CPU-only 100%-mocked unit tests for `run_linker_bisect.py`."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Mapping

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
GLYCO_SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
for _p in (str(HALL_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_linker_bisect as lb  # noqa: E402


def _run_trajectory(oracle: Mapping[int, bool]) -> tuple[list[int], lb.BisectState]:
    st = lb.BisectState(
        binder_key="test_binder",
        head_id="104_m01",
        stalk_id="hbnet_cctri_5h_n18",
        topology="head_n_stalk_c",
    )
    seq: list[int] = []
    while not st.done and st.next_probe is not None:
        L = st.next_probe
        seq.append(L)
        st.record_result(L, oracle[L])
    return seq, st


def test_bisect_trajectory_8_fail_10_pass_9_pass_and_fail() -> None:
    """Verify `8 -> 10 -> 9` trajectory when 8 fails and 10 passes."""
    seq_p, st_p = _run_trajectory({8: False, 10: True, 9: True})
    assert seq_p == [8, 10, 9]
    assert st_p.done is True
    assert st_p.outcome == "SWEETSPOT_FOUND"
    assert st_p.best_pass == 9

    seq_f, st_f = _run_trajectory({8: False, 10: True, 9: False})
    assert seq_f == [8, 10, 9]
    assert st_f.done is True
    assert st_f.outcome == "SWEETSPOT_FOUND"
    assert st_f.best_pass == 10


def test_bisect_trajectory_8_pass_6_fail_7_pass_and_fail() -> None:
    """Verify `8 -> 6 -> 7` trajectory when 8 passes and 6 fails."""
    seq_p, st_p = _run_trajectory({8: True, 6: False, 7: True})
    assert seq_p == [8, 6, 7]
    assert st_p.done is True
    assert st_p.outcome == "SWEETSPOT_FOUND"
    assert st_p.best_pass == 7

    seq_f, st_f = _run_trajectory({8: True, 6: False, 7: False})
    assert seq_f == [8, 6, 7]
    assert st_f.done is True
    assert st_f.outcome == "SWEETSPOT_FOUND"
    assert st_f.best_pass == 8


def test_bisect_trajectory_8_pass_6_pass_4_fail_5() -> None:
    """Verify `8 -> 6 -> 4 -> 5` trajectory."""
    seq, st = _run_trajectory({8: True, 6: True, 4: False, 5: True})
    assert seq == [8, 6, 4, 5]
    assert st.done is True
    assert st.outcome == "SWEETSPOT_FOUND"
    assert st.best_pass == 5

    seq_min, st_min = _run_trajectory({8: True, 6: True, 4: True, 2: True})
    assert seq_min == [8, 6, 4, 2]
    assert st_min.done is True
    assert st_min.outcome == "SWEETSPOT_FOUND"
    assert st_min.best_pass == 2


def test_bisect_all_fail_terminates_at_18() -> None:
    """Verify all-fail termination across `8 -> 10 -> 12 -> 14 -> 16 -> 18`."""
    seq, st = _run_trajectory({8: False, 10: False, 12: False, 14: False, 16: False, 18: False})
    assert seq == [8, 10, 12, 14, 16, 18]
    assert st.done is True
    assert st.outcome == "ALL_FAILED"
    assert st.best_pass is None


def test_evaluate_bisect_pass_gates() -> None:
    """Verify PASS criteria check glycan, symmetry, splay, clashes, and stalk confidence."""
    base = {
        "intact": True,
        "pos_pass": True,
        "n_gals_engaged": 3,
        "ch_pi_trp_tyr_gal": 3,
        "o4_hbond_ok": True,
        "full_bare_clash_3A": 0,
        "severe_clashes_18A": 0,
        "stalk_orientation_obs": "PARALLEL_C3",
        "tip_splay_A": 2.4,
        "c3_perm_rmsd_A": 1.1,
        "stalk_ipsae_min": 0.42,
        "stalk_ipsae_pae_only_min": 0.72,
        "stalk_mean_pae_max_A": 3.8,
        "stalk_plddt_min": 88.0,
        "stalk_helix_frac_min": 0.95,
    }
    ok, reasons = lb.evaluate_bisect_pass(base, expected_orientation="PARALLEL_C3")
    assert ok is True
    assert reasons == []

    # Fail c3_perm_rmsd > 2.5
    bad_sym = {**base, "c3_perm_rmsd_A": 7.59}
    ok_sym, r_sym = lb.evaluate_bisect_pass(bad_sym, expected_orientation="PARALLEL_C3")
    assert ok_sym is False
    assert any("c3_perm_rmsd_A" in r for r in r_sym)

    # Fail severe clashes
    bad_cl = {**base, "severe_clashes_18A": 2}
    ok_cl, r_cl = lb.evaluate_bisect_pass(bad_cl, expected_orientation="PARALLEL_C3")
    assert ok_cl is False
    assert any("severe_clashes_18A" in r for r in r_cl)

    # Fail stalk confidence when neither ipsae>=0.50 nor pae_only>=0.65
    bad_conf = {**base, "stalk_ipsae_min": 0.45, "stalk_ipsae_pae_only_min": 0.60}
    ok_cf, r_cf = lb.evaluate_bisect_pass(bad_conf, expected_orientation="PARALLEL_C3")
    assert ok_cf is False
    assert any("stalk_conf" in r for r in r_cf)


def test_count_live_af3_gpus(tmp_path: Path) -> None:
    """Count active A100/L4 AF3-capable GPUs while excluding G4 running MD."""
    sp = tmp_path / "colab_pool_status.json"
    sp.write_text(
        json.dumps(
            {
                "active_slots": [
                    {"slot_name": "w15-slot1", "gpu_tier": "L4", "state": "IDLE", "warm_af3": True, "current_job_type": None},
                    {"slot_name": "w15-slot10", "gpu_tier": "L4", "state": "IDLE", "warm_af3": True, "current_job_type": None},
                    {"slot_name": "w15-slot11", "gpu_tier": "A100", "state": "IDLE", "warm_af3": True, "current_job_type": None},
                    {"slot_name": "w15-slot12", "gpu_tier": "G4", "state": "RUNNING", "warm_af3": False, "current_job_type": "md"},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert lb.count_live_af3_gpus(sp) == 3


def test_build_probe_construct_and_json_all_6_binders(tmp_path: Path) -> None:
    """Build real AF3 JSONs for all 6 binder+stalk pairs and verify hygiene, WT N174, and 1-seed payload."""
    res = lb.load_bisect_resources()
    for bkey, hid, sid, topo in lb.BINDER_STALK_QUEUE:
        probe = lb.build_probe_construct_and_json(
            binder_key=bkey,
            head_id=hid,
            stalk_id=sid,
            topology=topo,
            linker_len_aa=8,
            resources=res,
            run_dir=tmp_path,
        )
        jp = Path(probe["af3_json"])
        assert jp.exists()
        payload = json.loads(jp.read_text(encoding="utf-8"))
        assert payload["modelSeeds"] == [101]
        assert len(payload["sequences"]) == 1 + 3 + 12
        b_seq = payload["sequences"][1]["protein"]["sequence"]
        assert b_seq.count("C") == 0
        assert payload["sequences"][1]["protein"]["pairedMsa"] == ""


def test_run_linker_bisect_mocked_end_to_end(tmp_path: Path) -> None:
    """Verify parallel 3-GPU binary search, TSV/status persistence, and sweet-spot PSE delivery."""
    run_dir = tmp_path / "linker_bisect"
    q_dir = tmp_path / "pool_queue"
    (q_dir / "done").mkdir(parents=True, exist_ok=True)
    status_p = tmp_path / "colab_pool_status.json"
    status_p.write_text(
        json.dumps(
            {
                "active_slots": [
                    {"slot_name": "s1", "gpu_tier": "A100", "state": "IDLE", "warm_af3": True},
                    {"slot_name": "s2", "gpu_tier": "L4", "state": "IDLE", "warm_af3": True},
                    {"slot_name": "s3", "gpu_tier": "L4", "state": "IDLE", "warm_af3": True},
                ]
            }
        ),
        encoding="utf-8",
    )

    # Sweet spots: b1->7, b2->9, b3->all fail, b4->5
    specs = (
        ("mini104_hbnet5h", "104_m01", "hbnet_cctri_5h_n18", "head_n_stalk_c"),
        ("mini104_5izs", "104_m01", "boyken_5izs_5l6hc3_1", "head_n_stalk_c"),
        ("gal3c_wt_5izs", "gal3c_wt", "boyken_5izs_5l6hc3_1", "head_n_stalk_c"),
        ("mini104_mcmc5h", "104_m01", "cctri5h_mcmc1", "head_n_stalk_c"),
    )
    thresholds = {
        "mini104_hbnet5h": 7,
        "mini104_5izs": 9,
        "gal3c_wt_5izs": 99,
        "mini104_mcmc5h": 5,
    }
    delivered: list[tuple[str, int]] = []

    def fake_resources() -> dict[str, Any]:
        return {"head_seqs": {"104_m01": "A" * 80, "gal3c_wt": "A" * 138}, "stalk_map": {}, "n624_info": {"n624_local_1based": 76}}

    def fake_build_probe(
        *,
        binder_key: str,
        head_id: str,
        stalk_id: str,
        topology: str,
        linker_len_aa: int,
        resources: Mapping[str, Any],
        run_dir: Path,
    ) -> dict[str, Any]:
        cid = f"lb_{binder_key}_gs{linker_len_aa}"
        return {
            "job_id": f"{cid}_s101",
            "jname": f"{cid}_pos_n624_a3g3f_s101",
            "seed": 101,
            "cand": {
                "cand_id": cid,
                "binder_key": binder_key,
                "head_id": head_id,
                "stalk_id": stalk_id,
                "head_len": 80,
                "stalk_len": 40,
                "topology": topology,
                "linker_len_aa": linker_len_aa,
            },
            "input_dir": run_dir / "inputs" / f"{cid}_s101",
            "output_dir": run_dir / "af3_out_colab" / f"{cid}_s101",
            "af3_json": run_dir / "inputs" / f"{cid}_s101" / f"{cid}.json",
            "buckets": [768, 1024],
        }

    def fake_enqueue(probe: Mapping[str, Any], queue_dir: Path) -> Path:
        p = queue_dir / "pending" / f"{probe['job_id']}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"job_id": probe["job_id"]}), encoding="utf-8")
        return p

    def fake_wait(job_id: str, queue_dir: Path, *, poll_s: float = 0.01, timeout_s: float = 10.0) -> dict[str, Any]:
        return {"status": "done", "meta": {"job_id": job_id}}

    def fake_score(probe: Mapping[str, Any], run_dir: Path) -> dict[str, Any]:
        cand = probe["cand"]
        bkey = cand["binder_key"]
        L = int(cand["linker_len_aa"])
        ok = L >= thresholds[bkey]
        orient = "HAIRPIN_C3_PARALLEL" if cand["stalk_id"] == "boyken_5izs_5l6hc3_1" else "PARALLEL_C3"
        return {
            "work_scored_cif": f"<DATA_ROOT>/protein-design/fake/{probe['job_id']}_relaxed.cif",
            "row": {
                "cand_id": cand["cand_id"],
                "intact": True,
                "pos_pass": ok,
                "n_gals_engaged": 3 if ok else 2,
                "ch_pi_trp_tyr_gal": 3 if ok else 2,
                "o4_hbond_ok": ok,
                "full_bare_clash_3A": 0,
                "severe_clashes_18A": 0,
                "stalk_orientation_obs": orient,
                "tip_splay_A": 1.8 if ok else 6.0,
                "c3_perm_rmsd_A": 0.9 if ok else 4.5,
                "stalk_ipsae_min": 0.62 if ok else 0.25,
                "stalk_ipsae_pae_only_min": 0.78 if ok else 0.35,
                "stalk_mean_pae_max_A": 3.1 if ok else 8.2,
                "stalk_plddt_min": 91.0 if ok else 72.0,
                "stalk_helix_frac_min": 0.96,
                "ranking_score": 0.85 if ok else 0.41,
                "gal_iptm_mean": 0.74 if ok else 0.42,
                "reject_reasons": "" if ok else "too_tight",
            },
        }

    def fake_render_deliver(
        *,
        binder_key: str,
        linker_len_aa: int,
        cand: Mapping[str, Any],
        score_payload: Mapping[str, Any],
        run_dir: Path,
        n624_resi: int,
        pse_dir: Path,
        deliver_mac: bool,
    ) -> Path:
        assert deliver_mac is False
        assert pse_dir == lb.DEFAULT_PSE_DIR
        delivered.append((binder_key, linker_len_aa))
        p = run_dir / "renders" / f"{binder_key}_gs{linker_len_aa}_sweetspot.pse"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"PSE_MOCK")
        return p

    out = lb.run_linker_bisect(
        run_dir=run_dir,
        queue_dir=q_dir,
        pool_status_json=status_p,
        binder_specs=specs,
        poll_s=0.001,
        resume=False,
        sync_repo_fn=lambda: None,
        resources_fn=fake_resources,
        build_probe_fn=fake_build_probe,
        enqueue_fn=fake_enqueue,
        wait_job_fn=fake_wait,
        score_probe_fn=fake_score,
        render_deliver_fn=fake_render_deliver,
    )
    assert out["status"] == "LINKER_BISECT_COMPLETE"
    assert out["max_parallel"] == 3
    assert out["binders"]["mini104_hbnet5h"]["best_pass"] == 7
    assert out["binders"]["mini104_5izs"]["best_pass"] == 9
    assert out["binders"]["gal3c_wt_5izs"]["outcome"] == "ALL_FAILED"
    assert out["binders"]["gal3c_wt_5izs"]["best_pass"] is None
    assert out["binders"]["mini104_mcmc5h"]["best_pass"] == 5

    assert sorted(delivered) == [("mini104_5izs", 9), ("mini104_hbnet5h", 7), ("mini104_mcmc5h", 5)]
    assert Path(out["summary_tsv"]).exists()
    with Path(out["summary_tsv"]).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    assert len(rows) == 3 + 3 + 6 + 4  # 7 (3 steps) + 9 (3 steps) + all-fail (6 steps) + 5 (4 steps)


def test_run_linker_bisect_resume_skips_completed_and_queued_colab_jobs(tmp_path: Path) -> None:
    """On resume, existing `af3_out_colab/`, `done/`, and `pending/` jobs must NOT be re-enqueued."""
    run_dir = tmp_path / "linker_bisect"
    q_dir = tmp_path / "pool_queue"
    for sub in ("pending", "running", "done"):
        (q_dir / sub).mkdir(parents=True, exist_ok=True)
    status_p = tmp_path / "colab_pool_status.json"
    status_p.write_text(
        json.dumps(
            {
                "active_slots": [
                    {"slot_name": "s1", "gpu_tier": "A100", "state": "IDLE", "warm_af3": True},
                    {"slot_name": "s2", "gpu_tier": "L4", "state": "IDLE", "warm_af3": True},
                    {"slot_name": "s3", "gpu_tier": "L4", "state": "IDLE", "warm_af3": True},
                ]
            }
        ),
        encoding="utf-8",
    )

    specs = (
        ("mini104_hbnet5h", "104_m01", "hbnet_cctri_5h_n18", "head_n_stalk_c"),
        ("mini104_5izs", "104_m01", "boyken_5izs_5l6hc3_1", "head_n_stalk_c"),
        ("gal3c_wt_5izs", "gal3c_wt", "boyken_5izs_5l6hc3_1", "head_n_stalk_c"),
    )

    # Pre-populate killed state: all 3 started L=8
    run_dir.mkdir(parents=True, exist_ok=True)
    initial_status = {
        "updated_utc": "2026-12-01T06:32:21Z",
        "max_parallel": 3,
        "active_jobs": {
            "mini104_hbnet5h": {"job_id": "lb_mini104_hbnet5h_gs8_s101", "linker_len_aa": 8},
            "mini104_5izs": {"job_id": "lb_mini104_5izs_gs8_s101", "linker_len_aa": 8},
            "gal3c_wt_5izs": {"job_id": "lb_gal3c_wt_5izs_gs8_s101", "linker_len_aa": 8},
        },
        "binders": {
            bkey: lb.BisectState(
                binder_key=bkey, head_id=hid, stalk_id=sid, topology=topo
            ).to_dict()
            for bkey, hid, sid, topo in specs
        },
        "summary_rows": [],
    }
    (run_dir / "status.json").write_text(json.dumps(initial_status), encoding="utf-8")

    # 1) mini104_hbnet5h L=8 has BOTH af3_out_colab model.cif AND done JSON
    p1_dir = (
        run_dir
        / "af3_out_colab"
        / "lb_mini104_hbnet5h_gs8_s101"
        / "val_af3"
        / "lb_mini104_hbnet5h_gs8_pos_n624_a3g3f_s101"
    )
    p1_dir.mkdir(parents=True, exist_ok=True)
    (p1_dir / "lb_mini104_hbnet5h_gs8_pos_n624_a3g3f_s101_model.cif").write_text("data_x\n", encoding="utf-8")
    (q_dir / "done" / "lb_mini104_hbnet5h_gs8_s101.json").write_text(
        json.dumps({"job_id": "lb_mini104_hbnet5h_gs8_s101", "status": "done"}),
        encoding="utf-8",
    )

    # 2) mini104_5izs L=8 has ONLY af3_out_colab model.cif (even without done JSON)
    p2_dir = (
        run_dir
        / "af3_out_colab"
        / "lb_mini104_5izs_gs8_s101"
        / "val_af3"
        / "lb_mini104_5izs_gs8_pos_n624_a3g3f_s101"
    )
    p2_dir.mkdir(parents=True, exist_ok=True)
    (p2_dir / "lb_mini104_5izs_gs8_pos_n624_a3g3f_s101_model.cif").write_text("data_x\n", encoding="utf-8")

    # 3) gal3c_wt_5izs L=8 is still in pool_queue/running/
    (q_dir / "running" / "lb_gal3c_wt_5izs_gs8_s101.json").write_text(
        json.dumps({"job_id": "lb_gal3c_wt_5izs_gs8_s101", "status": "running"}),
        encoding="utf-8",
    )

    enqueued_ids: list[str] = []
    waited_ids: list[str] = []
    scored_ids: list[str] = []

    def fake_resources() -> dict[str, Any]:
        return {"head_seqs": {"104_m01": "A" * 80, "gal3c_wt": "A" * 138}, "stalk_map": {}, "n624_info": {"n624_local_1based": 76}}

    def fake_build_probe(
        *,
        binder_key: str,
        head_id: str,
        stalk_id: str,
        topology: str,
        linker_len_aa: int,
        resources: Mapping[str, Any],
        run_dir: Path,
    ) -> dict[str, Any]:
        cid = f"lb_{binder_key}_gs{linker_len_aa}"
        return {
            "job_id": f"{cid}_s101",
            "jname": f"{cid}_pos_n624_a3g3f_s101",
            "seed": 101,
            "cand": {
                "cand_id": cid,
                "binder_key": binder_key,
                "head_id": head_id,
                "stalk_id": stalk_id,
                "head_len": 80,
                "stalk_len": 40,
                "topology": topology,
                "linker_len_aa": linker_len_aa,
            },
            "input_dir": run_dir / "inputs" / f"{cid}_s101",
            "output_dir": run_dir / "af3_out_colab" / f"{cid}_s101",
            "af3_json": run_dir / "inputs" / f"{cid}_s101" / f"{cid}.json",
            "buckets": [768, 1024],
        }

    def fake_enqueue(probe: Mapping[str, Any], queue_dir: Path) -> Path:
        enqueued_ids.append(str(probe["job_id"]))
        p = queue_dir / "pending" / f"{probe['job_id']}.json"
        p.write_text(json.dumps({"job_id": probe["job_id"]}), encoding="utf-8")
        return p

    def fake_wait(job_id: str, queue_dir: Path, *, poll_s: float = 0.01, timeout_s: float = 10.0) -> dict[str, Any]:
        waited_ids.append(job_id)
        return {"status": "done", "meta": {"job_id": job_id}}

    # mini104_hbnet5h passes at 8 (->6), mini104_5izs fails at 8 (->10), gal3c_wt_5izs fails everywhere
    thresholds = {"mini104_hbnet5h": 8, "mini104_5izs": 10, "gal3c_wt_5izs": 99}

    def fake_score(probe: Mapping[str, Any], run_dir: Path) -> dict[str, Any]:
        scored_ids.append(str(probe["job_id"]))
        cand = probe["cand"]
        bkey = cand["binder_key"]
        L = int(cand["linker_len_aa"])
        ok = L >= thresholds[bkey]
        orient = "HAIRPIN_C3_PARALLEL" if cand["stalk_id"] == "boyken_5izs_5l6hc3_1" else "PARALLEL_C3"
        return {
            "work_scored_cif": f"<DATA_ROOT>/protein-design/fake/{probe['job_id']}_relaxed.cif",
            "row": {
                "cand_id": cand["cand_id"],
                "intact": True,
                "pos_pass": ok,
                "n_gals_engaged": 3 if ok else 2,
                "ch_pi_trp_tyr_gal": 3 if ok else 2,
                "o4_hbond_ok": ok,
                "full_bare_clash_3A": 0,
                "severe_clashes_18A": 0,
                "stalk_orientation_obs": orient,
                "tip_splay_A": 1.8 if ok else 6.0,
                "c3_perm_rmsd_A": 0.9 if ok else 4.5,
                "stalk_ipsae_min": 0.62 if ok else 0.25,
                "stalk_ipsae_pae_only_min": 0.78 if ok else 0.35,
                "stalk_mean_pae_max_A": 3.1 if ok else 8.2,
                "stalk_plddt_min": 91.0 if ok else 72.0,
                "stalk_helix_frac_min": 0.96,
                "ranking_score": 0.85 if ok else 0.41,
                "gal_iptm_mean": 0.74 if ok else 0.42,
                "reject_reasons": "" if ok else "too_tight",
            },
        }

    def fake_render_deliver(
        *,
        binder_key: str,
        linker_len_aa: int,
        cand: Mapping[str, Any],
        score_payload: Mapping[str, Any],
        run_dir: Path,
        n624_resi: int,
        pse_dir: Path,
        deliver_mac: bool,
    ) -> Path:
        del cand, score_payload, n624_resi, pse_dir, deliver_mac
        p = run_dir / "renders" / f"{binder_key}_gs{linker_len_aa}_sweetspot.pse"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"PSE_MOCK")
        return p

    out = lb.run_linker_bisect(
        run_dir=run_dir,
        queue_dir=q_dir,
        pool_status_json=status_p,
        binder_specs=specs,
        poll_s=0.001,
        resume=True,
        sync_repo_fn=lambda: None,
        resources_fn=fake_resources,
        build_probe_fn=fake_build_probe,
        enqueue_fn=fake_enqueue,
        wait_job_fn=fake_wait,
        score_probe_fn=fake_score,
        render_deliver_fn=fake_render_deliver,
    )
    assert out["status"] == "LINKER_BISECT_COMPLETE"
    # None of the 3 L=8 jobs should have been re-enqueued
    assert "lb_mini104_hbnet5h_gs8_s101" not in enqueued_ids
    assert "lb_mini104_5izs_gs8_s101" not in enqueued_ids
    assert "lb_gal3c_wt_5izs_gs8_s101" not in enqueued_ids
    # The 2 already-completed L=8 jobs should NOT even wait_job_fn; running job SHOULD wait
    assert "lb_mini104_hbnet5h_gs8_s101" not in waited_ids
    assert "lb_mini104_5izs_gs8_s101" not in waited_ids
    assert "lb_gal3c_wt_5izs_gs8_s101" in waited_ids
    # All 3 L=8 jobs must be scored, and Step 2 (L=6 for hbnet5h, L=10 for 5izs) enqueued
    assert "lb_mini104_hbnet5h_gs8_s101" in scored_ids
    assert "lb_mini104_5izs_gs8_s101" in scored_ids
    assert "lb_mini104_hbnet5h_gs6_s101" in enqueued_ids
    assert "lb_mini104_5izs_gs10_s101" in enqueued_ids
    assert out["binders"]["mini104_hbnet5h"]["best_pass"] == 8
    assert out["binders"]["mini104_5izs"]["best_pass"] == 10


def test_render_pse_default_no_mac_rsync_and_explicit_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default must save .pse locally under pse_dir without ops.py deliver; deliver_mac=True enables Mac rsync."""
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> Any:
        del kwargs
        calls.append(list(cmd))

        class _Res:
            returncode = 0

        return _Res()

    monkeypatch.setattr(lb.subprocess, "run", fake_run)
    monkeypatch.setattr(lb, "REPO_ROOT", tmp_path)

    cand = {"head_len": 80, "stalk_len": 40, "topology": "head_n_stalk_c"}
    score_payload = {"work_scored_cif": "<DATA_ROOT>/protein-design/fake/x_relaxed.cif"}

    out_default = lb.render_and_deliver_pse_on_work(
        binder_key="mini104_5izs",
        linker_len_aa=12,
        cand=cand,
        score_payload=score_payload,
        run_dir=tmp_path,
        n624_resi=76,
        pse_dir=tmp_path / "local_pses",
    )
    assert out_default == tmp_path / "local_pses" / "mini104_5izs_gs12_sweetspot.pse"
    assert not any("ops.py" in " ".join(c) for c in calls)
    assert any(c[0] == "rsync" and str(out_default) in c for c in calls)

    calls.clear()
    out_mac = lb.render_and_deliver_pse_on_work(
        binder_key="mini104_5izs",
        linker_len_aa=12,
        cand=cand,
        score_payload=score_payload,
        run_dir=tmp_path,
        n624_resi=76,
        pse_dir=tmp_path / "local_pses",
        deliver_mac=True,
    )
    assert out_mac == tmp_path / "local_pses" / "mini104_5izs_gs12_sweetspot.pse"
    assert any("ops.py" in " ".join(c) and "deliver" in c for c in calls)


def test_main_cli_deliver_mac_flag_defaults_false(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """CLI `--deliver-mac` defaults to False and sets deliver_mac=True only when explicitly passed."""
    seen: list[tuple[Path, bool]] = []

    def fake_run_linker_bisect(**kwargs: Any) -> dict[str, Any]:
        seen.append((Path(kwargs["pse_dir"]), bool(kwargs["deliver_mac"])))
        return {"status": "LINKER_BISECT_COMPLETE", "binders": {}}

    monkeypatch.setattr(lb, "run_linker_bisect", fake_run_linker_bisect)
    assert lb.main(["--run-dir", str(tmp_path)]) == 0
    assert seen[-1] == (lb.DEFAULT_PSE_DIR, False)

    assert lb.main(["--run-dir", str(tmp_path), "--deliver-mac"]) == 0
    assert seen[-1] == (lb.DEFAULT_PSE_DIR, True)
