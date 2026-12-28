"""Unit tests for `score_fixed_head_stage1a_apo.py` (Stage 1A Apo scoring & Stage 1B Holo 3x promotion)."""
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

from af3_hall import structure  # noqa: E402
import run_fixed_head_trimer_design as fht  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402
import score_fixed_head_stage1a_apo as s1a  # noqa: E402


AA1_TO_3 = {v: k for k, v in w16.AA3_TO_1.items()}


def _make_monomer_sample(
    shard_val_dir: Path,
    job_name: str,
    *,
    ca_coords: np.ndarray,
    seq: str,
    plddt_core: float = 92.0,
    plddt_ext: float = 88.0,
    ext_start: int | None = None,
    ext_indices: list[int] | None = None,
    ptm: float = 0.84,
) -> Path:
    assert len(ca_coords) == len(seq)
    d = shard_val_dir / job_name
    d.mkdir(parents=True, exist_ok=True)
    res_list = []
    atom_plddts = []
    ext_set = set(ext_indices or [])
    if ext_start is not None:
        ext_set.update(range(ext_start, len(seq)))
    for i, (aa, ca) in enumerate(zip(seq, ca_coords)):
        comp = AA1_TO_3[aa]
        atoms = [
            ("N", "N", ca + np.array([-1.2, 0.0, 0.0])),
            ("CA", "CA", ca),
            ("C", "C", ca + np.array([1.2, 0.0, 0.0])),
            ("O", "O", ca + np.array([1.2, 1.1, 0.0])),
        ]
        res_list.append((i + 1, comp, atoms))
        val = plddt_ext if i in ext_set else plddt_core
        atom_plddts.extend([val] * len(atoms))

    w16._write_raw_wave16_cif(
        d / f"{job_name}_model.cif",
        protein_chains=[("A", res_list)],
        ligand_chains=[],
        include_a3g3f_struct_conn=False,
    )
    (d / f"{job_name}_confidences.json").write_text(
        json.dumps({"atom_plddts": atom_plddts, "atom_chain_ids": ["A"] * len(atom_plddts)}) + "\n",
        encoding="utf-8",
    )
    (d / f"{job_name}_summary_confidences.json").write_text(
        json.dumps({"ptm": ptm, "fraction_disordered": 0.0, "has_clash": 0.0}) + "\n",
        encoding="utf-8",
    )
    return d


def _make_ref_trimer_cif(path: Path) -> Path:
    """Create a synthetic w16b-like C3 reference CIF with Chain A, B, C, D (117 aa each)."""
    seq = fht.HEAD_104_M01_SEQ + ("G" * 7) + fht.CCTRI_SEQ
    assert len(seq) == 117
    prot_chains = []
    # Chain A target along -z
    a_res = [
        (i + 1, "ALA", [("CA", "CA", np.array([float(i % 5), 0.0, -35.0 - 0.1 * i]))])
        for i in range(20)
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

    w16._write_raw_wave16_cif(path, protein_chains=prot_chains, ligand_chains=[], include_a3g3f_struct_conn=False)
    return path


def test_score_stage1a_apo_and_promote_passers_only(tmp_path: Path) -> None:
    ref_cif = _make_ref_trimer_cif(tmp_path / "ref_w16b.cif")
    ref_geom = s1a._extract_w16b_axis_and_chain_b_ref(ref_cif)
    ref_b_ca = np.asarray(ref_geom["ref_b_head_ca"], dtype=np.float64)
    o_heads = np.asarray(ref_geom["o_heads"], dtype=np.float64)
    u_hat = np.asarray(ref_geom["u_hat"], dtype=np.float64)

    out_dir = tmp_path / "run"
    val_dir = out_dir / "stage1a_apo_af3_out_colab" / "fht_stage1a_apo_w1_s01" / "val_af3"
    holo_dir = out_dir / "af3_ready" / "stage1_head_only" / "holo_3x_free_heads"
    holo_dir.mkdir(parents=True, exist_ok=True)
    q_dir = tmp_path / "pool_queue"

    # 1. WT positive control
    _make_monomer_sample(
        val_dir,
        "ctl_wt_104_m01_apo_1x_s101",
        ca_coords=ref_b_ca,
        seq=fht.HEAD_104_M01_SEQ,
        plddt_core=91.5,
    )

    # 2. Strategy 1 passing candidate aimed at (r=10, z=19)
    s1_pass_seq = fht.HEAD_104_M01_SEQ + "EAEAAKAAEAAK"
    ext_ca = np.array([o_heads + 19.0 * u_hat + np.array([10.0, 0.0, 0.0]) for _ in range(12)])
    _make_monomer_sample(
        val_dir,
        "s1_pass_cand_headonly_apo_1x_s101",
        ca_coords=np.vstack([ref_b_ca, ext_ca]),
        seq=s1_pass_seq,
        plddt_core=90.0,
        plddt_ext=85.0,
        ext_start=80,
    )

    # 3. Strategy 2 CP passing candidate
    turn_seq = "GSGS"
    cap_seq = "EAAAK"
    s2_pass_seq = fht.HEAD_D29_A80_SEQ + turn_seq + fht.HEAD_S1_G27_SEQ + cap_seq
    s2_ca = np.vstack(
        [
            ref_b_ca[28:80],
            np.tile(ref_b_ca[79] + np.array([0.0, 1.0, 0.0]), (len(turn_seq), 1)),
            ref_b_ca[0:27],
            np.array([o_heads + 18.0 * u_hat + np.array([11.0, 0.0, 0.0]) for _ in range(len(cap_seq))]),
        ]
    )
    _make_monomer_sample(
        val_dir,
        "s2_pass_cp_headonly_apo_1x_s101",
        ca_coords=s2_ca,
        seq=s2_pass_seq,
        plddt_core=88.0,
        plddt_ext=84.0,
        ext_indices=list(range(52, 56)) + list(range(83, 88)),
    )

    # 4. Failing candidate (low pLDDT + deformed core)
    bad_ca = ref_b_ca.copy()
    bad_ca[:40] += 6.0
    _make_monomer_sample(
        val_dir,
        "s1_fail_cand_headonly_apo_1x_s101",
        ca_coords=np.vstack([bad_ca, ext_ca]),
        seq=s1_pass_seq,
        plddt_core=74.0,
        plddt_ext=65.0,
        ext_start=80,
    )

    # Stage dummy holo_3x JSONs for all 3 designs (only 2 passers should be promoted!)
    for cid, seq_h in [("s1_pass_cand", s1_pass_seq), ("s2_pass_cp", s2_pass_seq), ("s1_fail_cand", s1_pass_seq)]:
        for seed in (101, 202):
            jp = holo_dir / f"{cid}_headonly_holo_3x_n624_a3g3f_s{seed}.json"
            jp.write_text(
                json.dumps(
                    {
                        "name": jp.stem,
                        "modelSeeds": [seed],
                        "sequences": [
                            {"protein": {"id": "A", "sequence": "A" * 178}},
                            {"protein": {"id": "B", "sequence": seq_h}},
                            {"protein": {"id": "C", "sequence": seq_h}},
                            {"protein": {"id": "D", "sequence": seq_h}},
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )

    res = s1a.score_stage1a_apo_outputs(out_dir=out_dir, ref_cif=ref_cif)
    assert res["wt_104_posctl_pass"] is True
    assert res["n_designs"] == 3
    assert res["n_pass"] == 2
    assert res["n_fail"] == 1
    assert set(res["passing_cand_ids"]) == {"s1_pass_cand", "s2_pass_cp"}
    assert res["failing_cand_ids"] == ["s1_fail_cand"]

    by_id = {r["cand_id"]: r for r in res["rows"]}
    assert by_id["s1_pass_cand"]["core_104_ca_rmsd_A"] == pytest.approx(0.0, abs=0.05)
    assert by_id["s1_pass_cand"]["end_point_r_A"] == pytest.approx(10.0, abs=0.3)
    assert by_id["s1_pass_cand"]["end_point_z_A"] == pytest.approx(19.0, abs=0.3)
    assert by_id["s1_pass_cand"]["end_aim_ok"] is True
    assert by_id["s2_pass_cp"]["core_104_ca_rmsd_A"] == pytest.approx(0.0, abs=0.05)
    assert by_id["s2_pass_cp"]["end_point_r_A"] == pytest.approx(11.0, abs=0.3)
    assert by_id["s2_pass_cp"]["end_point_z_A"] == pytest.approx(18.0, abs=0.3)

    tsv_rows = list(csv.DictReader((out_dir / "stage1a_apo_summary.tsv").open(encoding="utf-8"), delimiter="\t"))
    assert len(tsv_rows) == 4

    promo = s1a.promote_stage1a_passers_to_stage1b_holo(res, out_dir=out_dir, queue_dir=q_dir, n_shards=2)
    assert promo["n_enqueued_jsons"] == 4  # 2 passers * 2 seeds, NOT s1_fail_cand
    pending_files = sorted((q_dir / "pending").glob("*.json"))
    assert len(pending_files) == 2
    all_enqueued_names = []
    for pf in pending_files:
        spec = json.loads(pf.read_text(encoding="utf-8"))
        assert spec["priority"] == "high"
        assert spec["gpu_waterfall"] == ["A100", "L4"]
        all_enqueued_names.extend(p.name for p in Path(spec["input_dir"]).glob("*.json"))
    assert len(all_enqueued_names) == 4
    assert all("s1_fail_cand" not in n for n in all_enqueued_names)
    assert all("cctri" not in n for n in all_enqueued_names)
