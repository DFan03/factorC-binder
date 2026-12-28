"""Unit tests for `score_fixed_head_stage1b_holo.py` (Stage 1B Holo 3x scoring & Stage 2 + CC-Tri promotion)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
GLYCO_SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(HALL_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_fixed_head_trimer_design as fht  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402
import score_fixed_head_stage1a_apo as s1a  # noqa: E402
import score_fixed_head_stage1b_holo as s1b  # noqa: E402

AA1_TO_3 = {v: k for k, v in w16.AA3_TO_1.items()}


def _make_ref_trimer_cif(path: Path) -> Path:
    """Create a synthetic w16b-like C3 reference CIF with Chain A, B, C, D (117 aa each) + sugar chain E."""
    seq = fht.HEAD_104_M01_SEQ + ("G" * 7) + fht.CCTRI_SEQ
    assert len(seq) == 117
    prot_chains = []
    a_res = [
        (i + 1, "ALA", [("CA", "CA", np.array([float(i % 5), float((i // 5) % 4), -35.0 - 0.1 * i]))])
        for i in range(40)
    ]
    prot_chains.append(("A", a_res))

    for k, cid in enumerate(("B", "C", "D")):
        ang = 2.0 * np.pi * k / 3.0
        r_head = 20.0
        r_cc = 9.0
        res_list = []
        for i, aa in enumerate(seq):
            if i < 80:
                x = r_head * np.cos(ang + 0.02 * i)
                y = r_head * np.sin(ang + 0.02 * i)
                z = -5.0 + 17.0 * (i / 79.0)
            elif i < 87:
                t = (i - 79) / 8.0
                x = (r_head * (1 - t) + r_cc * t) * np.cos(ang)
                y = (r_head * (1 - t) + r_cc * t) * np.sin(ang)
                z = 12.0 + 7.0 * t
            else:
                z = 19.0 + 1.5 * (i - 87)
                x = r_cc * np.cos(ang)
                y = r_cc * np.sin(ang)
            comp = AA1_TO_3[aa]
            res_list.append(
                (
                    i + 1,
                    comp,
                    [
                        ("N", "N", np.array([x - 1.0, y, z])),
                        ("CA", "CA", np.array([x, y, z])),
                        ("C", "C", np.array([x + 1.0, y, z])),
                    ],
                )
            )
        prot_chains.append((cid, res_list))

    gly_chains = [
        (
            g,
            "GAL",
            [
                ("C", "C1", np.array([15.0 * np.cos(2.0 * np.pi * k / 3.0), 15.0 * np.sin(2.0 * np.pi * k / 3.0), -6.0])),
                ("O", "O3", np.array([15.0 * np.cos(2.0 * np.pi * k / 3.0) + 1.2, 15.0 * np.sin(2.0 * np.pi * k / 3.0), -6.0])),
                ("O", "O4", np.array([15.0 * np.cos(2.0 * np.pi * k / 3.0), 15.0 * np.sin(2.0 * np.pi * k / 3.0) + 1.2, -6.0])),
            ],
        )
        for k, g in enumerate(("N", "O", "P"))
    ]
    w16._write_raw_wave16_cif(path, protein_chains=prot_chains, ligand_chains=gly_chains, include_a3g3f_struct_conn=False)
    return path


def _make_headonly_holo_cif(path: Path, ref_cif: Path, *, target_r: float, target_z: float, rot_deg: float = 0.0) -> Path:
    """Create a synthetic Stage 1B Holo 3x head-only CIF in the same reference frame."""
    ref_geom = s1a._extract_w16b_axis_and_chain_b_ref(ref_cif)
    o_heads = np.asarray(ref_geom["o_heads"], dtype=np.float64)
    u_hat = np.asarray(ref_geom["u_hat"], dtype=np.float64)

    seq_head = fht.HEAD_104_M01_SEQ + "EAEAAKAAEAAK"
    prot_chains = [
        (
            "A",
            [
                (i + 1, "ALA", [("CA", "CA", np.array([float(i % 5), float((i // 5) % 4), -35.0 - 0.1 * i]))])
                for i in range(40)
            ],
        )
    ]
    th = np.deg2rad(rot_deg)
    rz_mat = np.array([[np.cos(th), -np.sin(th), 0.0], [np.sin(th), np.cos(th), 0.0], [0.0, 0.0, 1.0]])

    for k, cid in enumerate(("B", "C", "D")):
        ang = 2.0 * np.pi * k / 3.0
        r_head = 20.0
        res_list = []
        for i, aa in enumerate(seq_head):
            if i < 80:
                x0 = r_head * np.cos(ang + 0.02 * i)
                y0 = r_head * np.sin(ang + 0.02 * i)
                z0 = -5.0 + 17.0 * (i / 79.0)
                pt = np.array([x0, y0, z0]) @ rz_mat.T
            else:
                rad_dir = np.array([np.cos(ang), np.sin(ang), 0.0])
                pt = o_heads + target_z * u_hat + target_r * rad_dir
            comp = AA1_TO_3[aa]
            res_list.append(
                (
                    i + 1,
                    comp,
                    [
                        ("N", "N", pt + np.array([-1.0, 0.0, 0.0])),
                        ("CA", "CA", pt),
                        ("C", "C", pt + np.array([1.0, 0.0, 0.0])),
                    ],
                )
            )
        prot_chains.append((cid, res_list))

    gly_chains = [
        (
            g,
            "GAL",
            [
                ("C", "C1", np.array([15.0 * np.cos(2.0 * np.pi * k / 3.0), 15.0 * np.sin(2.0 * np.pi * k / 3.0), -6.0])),
                ("O", "O3", np.array([15.0 * np.cos(2.0 * np.pi * k / 3.0) + 1.2, 15.0 * np.sin(2.0 * np.pi * k / 3.0), -6.0])),
                ("O", "O4", np.array([15.0 * np.cos(2.0 * np.pi * k / 3.0), 15.0 * np.sin(2.0 * np.pi * k / 3.0) + 1.2, -6.0])),
            ],
        )
        for k, g in enumerate(("N", "O", "P"))
    ]
    w16._write_raw_wave16_cif(path, protein_chains=prot_chains, ligand_chains=gly_chains, include_a3g3f_struct_conn=False)
    return path


def test_cterm_cylindrical_coords_and_landing_zone(tmp_path: Path) -> None:
    ref_cif = _make_ref_trimer_cif(tmp_path / "ref.cif")
    pred_ok = _make_headonly_holo_cif(tmp_path / "pred_ok.cif", ref_cif, target_r=11.0, target_z=18.0)
    ev = s1b.compute_holo3x_cterm_cylindrical_coords(pred_ok, ref_cif, glycan_chains=("N", "O", "P"))
    assert ev["cterm_r_mean_A"] == pytest.approx(11.0, abs=0.2)
    assert ev["cterm_z_mean_A"] == pytest.approx(18.0, abs=0.2)
    assert ev["cterm_in_landing_zone"] is True

    pred_far = _make_headonly_holo_cif(tmp_path / "pred_far.cif", ref_cif, target_r=28.0, target_z=4.0)
    ev_far = s1b.compute_holo3x_cterm_cylindrical_coords(pred_far, ref_cif, glycan_chains=("N", "O", "P"))
    assert ev_far["cterm_r_mean_A"] == pytest.approx(28.0, abs=0.2)
    assert ev_far["cterm_in_landing_zone"] is False


def test_score_stage1b_and_promote_passers_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ref_cif = _make_ref_trimer_cif(tmp_path / "ref.cif")
    out_dir = tmp_path / "run"
    q_dir = tmp_path / "pool_queue"

    # Build val_af3 dirs for 2 candidates x 2 seeds
    val_dir = out_dir / "stage1b_holo_af3_out_colab" / "fht_stage1b_holo3x_w1_s01" / "val_af3"
    holo_in = out_dir / "af3_ready" / "stage1_head_only" / "holo_3x_free_heads"
    holo_in.mkdir(parents=True, exist_ok=True)

    # Pre-stage Stage 2 ONLY for pass_cand (fail_cand shouldn't be promoted even if staged; also test materializing)
    s2_holo = out_dir / "af3_ready" / "stage2_with_cctri" / "holo_n624_a3g3f"
    s2_apo = out_dir / "af3_ready" / "stage2_with_cctri" / "apo_3x"
    s2_holo.mkdir(parents=True, exist_ok=True)
    s2_apo.mkdir(parents=True, exist_ok=True)

    for cid, is_pass in [("pass_cand", True), ("fail_cand", False)]:
        for seed in (101, 202):
            jname = f"{cid}_headonly_holo_3x_n624_a3g3f_s{seed}"
            (holo_in / f"{jname}.json").write_text(json.dumps({"name": jname, "modelSeeds": [seed]}), encoding="utf-8")
            sdir = val_dir / jname / f"seed-{seed}_sample-0"
            sdir.mkdir(parents=True, exist_ok=True)
            _make_headonly_holo_cif(
                sdir / "model.cif",
                ref_cif,
                target_r=11.5 if is_pass else 22.0,
                target_z=19.0,
                rot_deg=0.0 if is_pass else 35.0,
            )
            (sdir / "summary_confidences.json").write_text(json.dumps({"ranking_score": 0.9}), encoding="utf-8")
            (sdir / "confidences.json").write_text(json.dumps({}), encoding="utf-8")

            # Stage 2 dummy files for both (only pass_cand should get promoted!)
            h2 = s2_holo / f"{cid}_with_cctri_pos_n624_a3g3f_s{seed}.json"
            h2.write_text(
                json.dumps(
                    {
                        "name": h2.stem,
                        "modelSeeds": [seed],
                        "sequences": [{"protein": {"id": "A", "sequence": "A" * 178}}, {"protein": {"id": "B", "sequence": "A" * 120}}],
                    }
                ),
                encoding="utf-8",
            )
        a2 = s2_apo / f"{cid}_with_cctri_apo_3x_s101.json"
        a2.write_text(
            json.dumps(
                {
                    "name": a2.stem,
                    "modelSeeds": [101],
                    "sequences": [{"protein": {"id": c, "sequence": "A" * 120}} for c in ("A", "B", "C")],
                }
            ),
            encoding="utf-8",
        )

    def _fake_select_top(seed_runs, *, max_bond_len_A: float = 2.2):
        seed, pred_dir, af3_json = seed_runs[0]
        sdir = pred_dir / f"seed-{seed}_sample-0"
        return {
            "best": {
                "seed": seed,
                "sample_name": sdir.name,
                "ranking_score": 0.9,
                "cif": sdir / "model.cif",
                "summary": sdir / "summary_confidences.json",
                "confidences": sdir / "confidences.json",
                "af3_json": af3_json,
            },
            "n_intact": 5,
            "n_inspected": 5,
        }

    def _fake_score_state(
        *,
        state_name: str,
        struct_path: Path | None = None,
        summary_json=None,
        confidences_json=None,
        af3_json=None,
        binder_chains=("B", "C", "D"),
        requires_sushi4_lock: bool = False,
        full_bare_map=None,
        max_bond_len_A: float = 2.2,
    ):
        is_pass = "pass_cand" in str(struct_path)
        return {
            "intact": True,
            "n_gals_engaged_c45": 3 if is_pass else 2,
            "ch_pi_trp_tyr_gal": 3 if is_pass else 2,
            "o4_hbond_ok": is_pass,
            "core_fuc_c45": 0,
            "core_cf_c45": 0,
            "full_bare_clash_3A": 0,
            "gal_iptm_mean": 0.62 if is_pass else 0.30,
            "per_gal_iptm": {"L": 0.6, "M": 0.6, "N": 0.65},
            "min_gal_o34_dist_A": 2.7,
            "binder_target_iptm": 0.12,
            "sushi4_polar_bsa_A2": 0.0,
            "sushi4_hyd_bsa_A2": 0.0,
        }

    monkeypatch.setattr(s1b.w16b, "select_top_intact_across_seeds", _fake_select_top)
    monkeypatch.setattr(s1b.w16, "score_wave16_complex_state", _fake_score_state)
    monkeypatch.setattr(s1b, "GLYCAN_CHAINS_A3G3F", ("N", "O", "P"))
    monkeypatch.setattr(s1b.opta_sc, "GLYCAN_CHAINS_A3G3F", ("N", "O", "P"))

    res = s1b.score_stage1b_holo_outputs(
        out_dir=out_dir,
        ref_cif=ref_cif,
        relax=False,
    )
    assert res["n_job_rows"] == 4
    assert res["passing_cand_ids"] == ["pass_cand"]
    assert res["failing_cand_ids"] == ["fail_cand"]

    tsv_rows = list(csv.DictReader((out_dir / "stage1b_holo3x_summary.tsv").open(encoding="utf-8"), delimiter="\t"))
    assert len(tsv_rows) == 4
    pass_rows = [r for r in tsv_rows if r["cand_id"] == "pass_cand"]
    assert all(r["stage1b_pass"] == "True" for r in pass_rows)
    assert all(float(r["cterm_r_mean_A"]) == pytest.approx(11.5, abs=0.3) for r in pass_rows)

    promo = s1b.promote_stage1b_passers_to_stage2_cctri(
        res,
        out_dir=out_dir,
        queue_dir=q_dir,
        materialize_missing=False,
    )
    assert promo["n_enqueued_holo"] == 2
    assert promo["n_enqueued_apo"] == 1
    pending = sorted((q_dir / "pending").glob("*.json"))
    assert len(pending) == 3
    enqueued_names: list[str] = []
    for pf in pending:
        spec = json.loads(pf.read_text(encoding="utf-8"))
        assert spec["priority"] == "high"
        assert spec["gpu_waterfall"] == ["A100", "L4"]
        enqueued_names.extend(p.name for p in Path(spec["input_dir"]).glob("*.json"))
    assert len(enqueued_names) == 3
    assert all("pass_cand" in n for n in enqueued_names)
    assert all("fail_cand" not in n for n in enqueued_names)
