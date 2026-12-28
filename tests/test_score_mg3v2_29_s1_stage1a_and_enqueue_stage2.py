"""Unit tests for `glyco_binders/scripts/score_mg3v2_29_s1_stage1a_and_enqueue_stage2.py`."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "glyco_binders" / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "glyco_binders" / "scripts"))

import score_mg3v2_29_s1_stage1a_and_enqueue_stage2 as s29  # noqa: E402


def test_score_29_stage1a_and_enqueue_stage2_mocked(tmp_path: Path) -> None:
    out_dir = tmp_path / "mg3v2_29_fixed_head_s1"
    val_dir = out_dir / "stage1a_apo_af3_out_colab" / "mg3v2_29_s1_elbow_stage1a_apo_s01" / "val_af3"
    queue_dir = tmp_path / "pool_queue"
    ref_af3 = tmp_path / "ref_af3.json"
    msa_json = tmp_path / "gal3_msa.json"
    mcmc6h_json = tmp_path / "cctri6h_mcmc1.json"

    ref_af3.write_text(
        json.dumps(
            {
                "name": "ref",
                "sequences": [
                    {"protein": {"id": "A", "sequence": "A" * 10}},
                    {"protein": {"id": "B", "sequence": "A" * 10}},
                    {"protein": {"id": "C", "sequence": "A" * 10}},
                    {"protein": {"id": "D", "sequence": "A" * 10}},
                    {"ligand": {"id": "E", "ccdCodes": ["NAG"]}},
                ],
                "bondedAtomPairs": [],
            }
        ),
        encoding="utf-8",
    )
    msa_json.write_text(
        json.dumps({"sequences": [{"protein": {"id": "A", "sequence": "X" * 44, "unpairedMsa": ">q\n" + "X" * 44 + "\n"}}]}),
        encoding="utf-8",
    )
    mcmc6h_json.write_text(
        json.dumps(
            {
                "sequences": [
                    {
                        "protein": {
                            "id": "A",
                            "sequence": "GEIAAIKQEIAAIKKEIAAIKWEIAAIKQEIAAIKKEIAAIKQEIAA",
                        }
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    elbow = "EELAAKAAEAAL"  # 12 aa, 0 C/P/sequon
    full_head = s29.HEAD_29_SEQ + elbow
    n_res = len(full_head)

    class FakeChain:
        def __init__(self, seq: str, z_end: float) -> None:
            self.resnames = [s29.mg3v2.AA1_TO_3.get(aa, "ALA") if hasattr(s29.mg3v2, "AA1_TO_3") else "ALA" for aa in seq]
            self.n_res = len(seq)
            cas = np.zeros((self.n_res, 3), dtype=np.float64)
            cas[:, 0] = np.arange(self.n_res) * 3.8
            cas[-1] = np.array([10.0, 0.0, z_end], dtype=np.float64)
            self._cas = cas
            self.xyz = cas.copy()
            self.atom_res = np.arange(self.n_res, dtype=np.int64)
            self.atom_names = np.array(["CA"] * self.n_res)

        def ca_coords(self) -> np.ndarray:
            return self._cas

    aa1_to_3 = {
        "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
        "E": "GLU", "Q": "GLN", "G": "GLY", "H": "HIS", "I": "ILE",
        "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
        "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
    }

    cand_z = {
        "bb01_sol01": (92.0, 18.0),
        "bb02_sol01": (90.0, 16.0),
        "bb03_sol01": (88.0, 14.0),
        "bb04_sol01": (86.0, 13.0),
        "bb05_sol01": (84.0, 5.0),
        "bb06_sol01": (72.0, 18.0),  # fails pLDDT < 80
    }
    for cid, (pl, _z) in cand_z.items():
        jname = f"{cid}_headonly_apo_monomer"
        sdir = val_dir / jname
        sdir.mkdir(parents=True)
        (sdir / f"{jname}_model.cif").write_text("data_mock\n", encoding="utf-8")
        (sdir / f"{jname}_confidences.json").write_text(json.dumps({"atom_plddts": [pl] * n_res}), encoding="utf-8")
        (sdir / f"{jname}_summary_confidences.json").write_text(json.dumps({"ptm": 0.85, "fraction_disordered": 0.0, "has_clash": 0.0}), encoding="utf-8")

    def _fake_load(cif_p, target_chain="A", binder_chain="A", glycan_chain_ids=None):
        name = Path(cif_p).parent.name
        cid = name.replace("_headonly_apo_monomer", "")
        _pl, zv = cand_z[cid]
        ch = FakeChain(full_head, zv)
        ch.resnames = [aa1_to_3[a] for a in full_head]
        return type("Cx", (), {"all_chains": {"A": ch}})()

    ref_ca = np.zeros((s29.HEAD_29_LEN, 3), dtype=np.float64)
    ref_ca[:, 0] = np.arange(s29.HEAD_29_LEN) * 3.8
    fake_ref_geom = {
        "o_heads": np.array([0.0, 0.0, 0.0]),
        "u_hat": np.array([0.0, 0.0, 1.0]),
        "ref_b_g88_ca": np.array([10.0, 0.0, 18.0]),
        "ref_29_core_ca": ref_ca,
    }

    with (
        patch.object(s29, "_extract_29_reference_geom", return_value=fake_ref_geom),
        patch.object(s29.structure, "load_structure", side_effect=_fake_load),
        patch.object(s29.mg3v2, "_assign_residue_ss", return_value=["E"] * s29.HEAD_29_LEN + ["H"] * len(elbow)),
        patch.object(s29.mg3v2, "_build_v2_block_diagonal_msa", return_value=">q\n" + full_head + "\n"),
        patch.object(s29.cpm.af3w, "resolve_af3_buckets_for_inputs", return_value=([512, 768], 600)),
    ):
        res = s29.score_29_stage1a_outputs(out_dir=out_dir, top_k_stage2=4)
        assert res["n_scored"] == 6
        assert res["n_pass"] == 5
        assert res["selected_stage2_cand_ids"] == ["bb01_sol01", "bb02_sol01", "bb03_sol01", "bb04_sol01"]
        tsv_rows = list(csv.DictReader((out_dir / "stage1a_apo_summary.tsv").open(encoding="utf-8"), delimiter="\t"))
        assert len(tsv_rows) == 6
        assert [r["cand_id"] for r in tsv_rows if r["selected_stage2"] == "True"] == [
            "bb01_sol01",
            "bb02_sol01",
            "bb03_sol01",
            "bb04_sol01",
        ]

        enq = s29.enqueue_29_s1_stage2_from_apo_summary(
            out_dir=out_dir,
            queue_dir=queue_dir,
            ref_af3_json=ref_af3,
            gal3_msa_json=msa_json,
            mcmc6h_json=mcmc6h_json,
            top_k_stage2=4,
            priority_score=350,
            enqueue=True,
        )
    assert enq["n_constructs"] == 8
    assert enq["n_shards"] == 8
    assert enq["priority_score"] == 350
    assert enq["gpu_waterfall"] == ["A100", "L4"]
    pending_files = sorted((queue_dir / "pending").glob("*.json"))
    assert len(pending_files) == 8
    sample_spec = json.loads(pending_files[0].read_text(encoding="utf-8"))
    assert sample_spec["priority"] == "high"
    assert sample_spec["priority_score"] == 350
    assert sample_spec["gpu_waterfall"] == ["A100", "L4"]
