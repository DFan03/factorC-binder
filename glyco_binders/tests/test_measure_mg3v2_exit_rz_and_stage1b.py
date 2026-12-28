"""Unit tests for `measure_mg3v2_exit_rz_and_stage1b.py`."""
from __future__ import annotations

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

import measure_mg3v2_exit_rz_and_stage1b as mrz  # noqa: E402
import run_fixed_head_trimer_design as fht  # noqa: E402
import run_mini_gal3_v2 as mg3v2  # noqa: E402
import run_wave14b_trivalent_designs as w14b  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402

AA1_TO_3 = {v: k for k, v in w16.AA3_TO_1.items()}


def _make_monomer_cif(path: Path, seq: str, ca_pts: np.ndarray) -> Path:
    res_list = []
    for i, (aa, ca) in enumerate(zip(seq, ca_pts)):
        comp = AA1_TO_3[aa]
        atoms = [
            ("N", "N", ca + np.array([-1.2, 0.0, 0.0])),
            ("CA", "CA", ca),
            ("C", "C", ca + np.array([1.2, 0.0, 0.0])),
            ("O", "O", ca + np.array([1.2, 1.1, 0.0])),
        ]
        res_list.append((i + 1, comp, atoms))
    w16._write_raw_wave16_cif(
        path,
        protein_chains=[("A", res_list)],
        ligand_chains=[],
        include_a3g3f_struct_conn=False,
    )
    return path


def _make_ref_w16b_cif(path: Path) -> Path:
    seq = fht.HEAD_104_M01_SEQ + ("G" * 7) + fht.CCTRI_SEQ
    prot_chains = []
    a_res = [(i + 1, "ALA", [("CA", "CA", np.array([0.0, 0.0, -30.0 - i * 0.2]))]) for i in range(10)]
    prot_chains.append(("A", a_res))
    for k, cid in enumerate(("B", "C", "D")):
        ang = 2.0 * np.pi * k / 3.0
        res_list = []
        for i, aa in enumerate(seq):
            if i < 80:
                x = 20.0 * np.cos(ang + 0.02 * i)
                y = 20.0 * np.sin(ang + 0.02 * i)
                z = -2.0 + 14.0 * (i / 79.0)
            elif i < 87:
                t = (i - 79) / 8.0
                r = 20.0 + (9.0 - 20.0) * t
                x = r * np.cos(ang + 0.02 * 79)
                y = r * np.sin(ang + 0.02 * 79)
                z = 12.0 + 6.0 * t
            else:
                x = 9.0 * np.cos(ang + 0.02 * 79)
                y = 9.0 * np.sin(ang + 0.02 * 79)
                z = 18.0 + 1.5 * (i - 87)
            res_list.append((i + 1, AA1_TO_3[aa], [("CA", "CA", np.array([x, y, z]))]))
        prot_chains.append((cid, res_list))
    w16._write_raw_wave16_cif(
        path,
        protein_chains=prot_chains,
        ligand_chains=[],
        include_a3g3f_struct_conn=False,
    )
    return path


def test_measure_monomer_w16b_exit_coords(tmp_path: Path) -> None:
    ref_cif = _make_ref_w16b_cif(tmp_path / "ref_w16b.cif")
    ref_geom = mrz.extract_w16b_multihead_reference(ref_cif)

    # Construct a split-NC sequence whose S3-S6 (idx 19..61) matches ref Chain B [19:62]
    # and whose C-term lands at r=12.0, z=15.0 (direct 5h ready)
    prefix = "A" * 10
    suffix = "E" * 10
    mon_seq = prefix + mg3v2.GAL3_V2_WT_C173S_SEQ + suffix
    ref_s36 = ref_geom["ref_s36_by_chain"]["B"]  # 43 aa
    ca_pts = np.zeros((len(mon_seq), 3), dtype=np.float64)
    # Place prefix N-term at (r=30, z=2)
    for i in range(11):
        ca_pts[i] = np.array([30.0 - 0.5 * i, 0.0, 2.0 + 0.3 * i])
    ca_pts[11 : 11 + 43] = ref_s36
    # Place suffix C-term ending at r=12, z=15 relative to o_heads ~ (0, 0, 5)
    o_heads = ref_geom["o_heads"]
    u_hat = ref_geom["u_hat"]
    c_target = o_heads + 15.0 * u_hat + np.array([12.0, 0.0, 0.0])
    for j in range(10):
        t = (j + 1) / 10.0
        ca_pts[54 + j] = (1.0 - t) * ref_s36[-1] + t * c_target

    cif = _make_monomer_cif(tmp_path / "mon.cif", mon_seq, ca_pts)
    res = mrz.measure_monomer_w16b_exit_coords(cif, ref_geom=ref_geom, chain_id="A")
    assert res["superpose_s36_rmsd_A"] < 1e-3
    assert res["c_term_r_A"] == pytest.approx(12.0, abs=0.1)
    assert res["c_term_z_A"] == pytest.approx(15.0, abs=0.1)
    assert res["stalk_5h_direct_ready"] is True
    assert res["target_heavy_clashes_22A"] == 0


def test_build_mg3v2_stage1b_holo3x_bundle_normal_l4_a100(tmp_path: Path) -> None:
    ref_json = tmp_path / "ref_holo.json"
    ref_json.write_text(
        json.dumps(
            {
                "name": "ref",
                "modelSeeds": [101],
                "dialect": "alphafold3",
                "version": 1,
                "sequences": [
                    {"protein": {"id": "A", "sequence": "A" * 178, "unpairedMsa": ">A\n" + "A" * 178 + "\n", "pairedMsa": "", "templates": []}},
                    {"protein": {"id": "B", "sequence": "G" * 80}},
                    {"protein": {"id": "C", "sequence": "G" * 80}},
                    {"protein": {"id": "D", "sequence": "G" * 80}},
                    {"ligand": {"id": "E", "ccdCodes": ["NAG"]}},
                ],
                "bondedAtomPairs": [[["A", 51, "ND2"], ["E", 1, "C1"]]],
            }
        ),
        encoding="utf-8",
    )
    msa_json = tmp_path / "gal3_msa.json"
    msa_rows = [">q", w14b.GAL3C_C173S_SEQ]
    for i in range(110):
        msa_rows.extend([f">h{i}", w14b.GAL3C_C173S_SEQ])
    msa_json.write_text(json.dumps({"unpairedMsa": "\n".join(msa_rows) + "\n"}), encoding="utf-8")

    seq = "SLEELAEQAKENLKHV" + mg3v2.GAL3_V2_WT_C173S_SEQ + "EDVYKGVEEMAESLRE"
    cands = [
        {"cand_id": "v2_split_nc_3h_19_nat", "bb_id": "v2_split_nc_3h_19", "sequence": seq},
        {"cand_id": "v2_split_nc_3h_19_sol", "bb_id": "v2_split_nc_3h_19", "sequence": seq},  # dup bb -> deduped
    ]
    qdir = tmp_path / "pool_queue"
    out_dir = tmp_path / "stage1b_out"
    res = mrz.build_mg3v2_stage1b_holo3x_bundle(
        cands,
        out_dir=out_dir,
        queue_dir=qdir,
        ref_af3_json=ref_json,
        gal3_msa_json=msa_json,
        enqueue=True,
    )
    assert res["n_candidates"] == 1
    assert res["n_total_jsons"] == 2
    assert res["enqueued_to_pending"] is True
    pend_file = Path(res["shards"][0]["pending_json"])
    assert pend_file.is_file()
    spec = json.loads(pend_file.read_text(encoding="utf-8"))
    assert spec["priority"] == "normal"
    assert spec["priority_score"] == 150
    assert spec["gpu_waterfall"] == ["L4", "A100"]
    assert spec["buckets"] == [768, 1024]
    # Verify zero stalk and exact 3 free heads (B, C, D)
    af3_in = json.loads((out_dir / "stage1b_holo3x_inputs" / "v2_split_nc_3h_19_nat_holo_3x_n624_a3g3f_s101.json").read_text())
    assert [list(x.values())[0]["id"] for x in af3_in["sequences"]] == ["A", "B", "C", "D", "E"]
    assert af3_in["sequences"][1]["protein"]["sequence"] == seq
