#!/usr/bin/env python3
"""Unit tests for Strategy 1 6h/7h enqueuer and Strategy 2 CP Stage-2 scorer."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
GLYCO_SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(HALL_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import enqueue_fixed_head_s1_6h7h as s1_6h7h  # noqa: E402
import run_fixed_head_trimer_design as fht  # noqa: E402
import run_wave14b_trivalent_designs as w14b  # noqa: E402
import score_fixed_head_stage2_s1_6h7h as s1_6h7h_sc  # noqa: E402
import score_fixed_head_stage2_s2_cp as s2_cp  # noqa: E402
import score_optA_holo_a3g3f as opta_sc  # noqa: E402


def _make_fake_ref_json(path: Path) -> Path:
    seq_b = fht.HEAD_104_M01_SEQ + "EAAAKGS" + fht.CCTRI_SEQ
    payload = {
        "name": "ref_w16b",
        "modelSeeds": [101],
        "dialect": "alphafold3",
        "version": 1,
        "sequences": [
            {"protein": {"id": "A", "sequence": "A" * 178, "unpairedMsa": ">q\n" + "A" * 178, "pairedMsa": "", "templates": []}},
            {"protein": {"id": "B", "sequence": seq_b, "unpairedMsa": "", "pairedMsa": "", "templates": []}},
            {"protein": {"id": "C", "sequence": seq_b, "unpairedMsa": "", "pairedMsa": "", "templates": []}},
            {"protein": {"id": "D", "sequence": seq_b, "unpairedMsa": "", "pairedMsa": "", "templates": []}},
            {"ligand": {"id": "E", "ccdCodes": ["NAG"]}},
        ],
        "bondedAtomPairs": [[["A", 51, "ND2"], ["E", 1, "C1"]]],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _make_fake_summary_tsv(path: Path) -> Path:
    seq_bb06 = fht.HEAD_104_M01_SEQ + "ERKAADEAAGKG" + fht.CCTRI_SEQ
    seq_bb08 = fht.HEAD_104_M01_SEQ + "EARARGAATGEGA" + fht.CCTRI_SEQ
    lines = [
        "cand_id\tstrategy\tsequence",
        f"s1_elbow_10_14_bb06_sol02\tstrategy1_104_H3_elbow\t{seq_bb06}",
        f"s1_elbow_10_14_bb08_sol01\tstrategy1_104_H3_elbow\t{seq_bb08}",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _make_fake_mcmc6h_json(path: Path) -> Path:
    seq_6h = "GEIAAIKQEIAAIKKEIAAIKWEIAAIKQEIAAIKKEIAAIKQEIAA"
    payload = {"sequences": [{"protein": {"id": "A", "sequence": seq_6h}}]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _make_fake_gal3_msa_json(path: Path) -> Path:
    seq = w14b.GAL3C_C173S_SEQ
    lines = [">query", seq]
    for idx in range(max(10, int(w14b.MIN_GAL3_MSA_HOMOLOGS) + 2)):
        lines.append(f">homolog_{idx}")
        lines.append(seq)
    payload = {
        "sequences": [
            {
                "protein": {
                    "id": "B",
                    "sequence": seq,
                    "unpairedMsa": "\n".join(lines) + "\n",
                }
            }
        ]
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_w16b_reference_and_6h7h_enqueue_mocked(tmp_path: Path) -> None:
    out_dir = tmp_path / "fht_run"
    queue_dir = tmp_path / "pool_queue"
    ref_json = _make_fake_ref_json(tmp_path / "ref.json")
    _make_fake_summary_tsv(out_dir / "summary.tsv")
    mcmc6h_json = _make_fake_mcmc6h_json(tmp_path / "cctri6h.json")
    gal3_msa_json = _make_fake_gal3_msa_json(tmp_path / "gal3_msa.json")

    ref_info = s1_6h7h.verify_w16b_h7_cctri_reference(ref_json)
    assert ref_info["is_h7_hinge_plus_4h_cctri"] is True
    assert ref_info["hinge_seq"] == "EAAAKGS"
    assert ref_info["cctri_len"] == 30

    seq_7h = s1_6h7h.build_cctri7h_seq()
    assert len(seq_7h) == 54
    assert "C" not in seq_7h and "P" not in seq_7h

    enqueued_specs: list[dict] = []

    def fake_build_spec(
        *,
        job_id: str,
        job_type: str,
        priority: str | int,
        gpu_waterfall: list[str],
        input_dir: Path,
        output_dir: Path,
    ) -> dict:
        js = sorted(Path(input_dir).glob("*.json"))
        return {
            "job_id": job_id,
            "job_type": job_type,
            "priority": priority,
            "priority_score": 300,
            "gpu_waterfall": list(gpu_waterfall),
            "n_inputs": len(js),
            "max_tokens": 512,
            "buckets": [512],
            "input_dir": str(input_dir),
            "output_dir": str(output_dir),
        }

    def fake_enqueue(qdir: Path, spec: dict, *, overwrite: bool = True) -> Path:
        enqueued_specs.append(dict(spec))
        p = qdir / "pending" / f"{spec['job_id']}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(spec), encoding="utf-8")
        return p

    res = s1_6h7h.enqueue_s1_6h7h(
        out_dir=out_dir,
        queue_dir=queue_dir,
        ref_af3_json=ref_json,
        mcmc6h_json=mcmc6h_json,
        gal3_msa_json=gal3_msa_json,
        enqueue=True,
        build_spec_fn=fake_build_spec,
        enqueue_fn=fake_enqueue,
    )
    assert res["status"] == "S1_6H7H_ENQUEUED"
    assert res["n_constructs"] == 4
    assert res["n_apo3x_jsons"] == 4
    assert res["n_apo2x_jsons"] == 4
    assert res["n_holo_jsons"] == 8
    assert [s["job_id"] for s in enqueued_specs] == [
        "fht_s1_6h7h_apo3x_s01",
        "fht_s1_6h7h_apo2x_s01",
        "fht_s1_6h7h_holo_s01",
        "fht_s1_6h7h_holo_s02",
    ]
    for c in res["constructs"]:
        assert c["n_cys"] == 0
        assert c["n_denovo_pro"] == 0
        assert c["n_sequons"] == 0
        assert c["hygiene_ok"] is True
        assert c["sequence"].startswith(fht.HEAD_104_M01_SEQ)


def test_cp_construct_meta_and_head_rmsd() -> None:
    seq_4h = (
        fht.HEAD_D29_A80_SEQ
        + "GAGTG"
        + fht.HEAD_S1_G27_SEQ
        + "AG"
        + fht.CCTRI_SEQ
    )
    m4 = s2_cp.resolve_cp_construct_meta("s2_cp_turn_cap_bb02_sol02_cctri4h", seq_4h)
    assert m4["stalk_short"] == "cctri4h"
    assert m4["cc_len"] == 30
    assert m4["head_spans_0based"] == [(0, 52), (57, 84)]
    assert m4["new_spans_0based"] == [(52, 57), (84, 86)]

    seq_5h = (
        fht.HEAD_D29_A80_SEQ
        + "GAGTG"
        + fht.HEAD_S1_G27_SEQ
        + "AG"
        + "GEIAAIKQEIAAIKKENAAIKWEIAAIKQEIAAIKQEIAA"
    )
    m5 = s2_cp.resolve_cp_construct_meta("s2_cp_turn_cap_bb02_sol02_hbnet5h", seq_5h)
    assert m5["stalk_short"] == "hbnet5h"
    assert m5["cc_len"] == 40
    assert m5["cc_start_idx0"] == len(seq_5h) - 40
    assert s2_cp.CP_REF_HEAD_RANGES_1BASED == ((1, 27), (29, 80))

    # Verify _extract_matched_head_cas can find CP segments in permuted order
    class _FakeChain:
        def __init__(self, seq: str, cas: np.ndarray) -> None:
            self.resnames = np.array([
                next(k for k, v in opta_sc.w16.AA3_TO_1.items() if v == ch) for ch in seq
            ])
            self._cas = cas
            self.n_res = len(seq)

        def ca_coords(self) -> np.ndarray:
            return self._cas

    rng = np.random.default_rng(0)
    ref_seq = fht.HEAD_104_M01_SEQ + "EAAAKGS" + fht.CCTRI_SEQ
    ref_ca = rng.normal(size=(len(ref_seq), 3))
    pred_ca = np.zeros((len(seq_4h), 3), dtype=np.float64)
    pred_ca[0:52] = ref_ca[28:80]
    pred_ca[57:84] = ref_ca[0:27]
    p_cas, r_cas = opta_sc._extract_matched_head_cas(
        _FakeChain(seq_4h, pred_ca),
        _FakeChain(ref_seq, ref_ca),
        s2_cp.CP_REF_HEAD_RANGES_1BASED,
    )
    assert np.allclose(p_cas, r_cas)
    rmsd = s2_cp._compute_cp_head_ca_rmsd_max(
        [_FakeChain(seq_4h, pred_ca)],
        s1_start_idx0=57,
        s1_end_idx0=84,
        ref_b_head_ca=ref_ca[:80],
    )
    assert rmsd == 0.0


def test_s1_6h7h_meta_and_cluster1_gate() -> None:
    m6 = s1_6h7h_sc.infer_6h7h_construct_meta("s1_elbow_10_14_bb06_sol02_mcmc6h", 139)
    assert m6["cc_len"] == 47
    assert m6["cc_start_idx0"] == 92
    assert m6["promo_eligible"] is True

    m7 = s1_6h7h_sc.infer_6h7h_construct_meta("s1_elbow_10_14_bb08_sol01_cctri7h", 147)
    assert m7["cc_len"] == 54
    assert m7["cc_start_idx0"] == 93
    assert m7["promo_eligible"] is True

    ok_row = {
        "promo_eligible": True,
        "base_cand_id": "s1_elbow_10_14_bb06_sol02",
        "holo_status": "SCORED(1seeds)",
        "holo_n_intact": 4,
        "holo_n_gal": 3,
        "holo_core_fuc": 0,
        "holo_bare_clash": 0,
        "holo_tip_splay_A": 0.12,
        "holo_stalk_com_dist_max_A": 10.4,
        "trimer_gt_dimer": True,
    }
    passed, reasons = s1_6h7h_sc.evaluate_cluster1_s1_6h7h_gate(ok_row)
    assert passed is True
    assert reasons == ""

    bad_row = dict(ok_row, holo_tip_splay_A=0.65, trimer_gt_dimer=False)
    passed2, reasons2 = s1_6h7h_sc.evaluate_cluster1_s1_6h7h_gate(bad_row)
    assert passed2 is False
    assert "holo_tip_splay" in reasons2
    assert "not_3x_gt_2x" in reasons2
