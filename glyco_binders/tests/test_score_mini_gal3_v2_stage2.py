#!/usr/bin/env python3
"""Unit tests for Mini-Gal3 v2 Stage 2 3x/2x AF3 directory scorer (no live Colab calls)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_mini_gal3_v2 as mg3v2  # noqa: E402
import score_mini_gal3_v2_stage2 as s2_scorer  # noqa: E402


def _write_hd2x_fixture(pred_dir: Path, *, monomer_seq: str, inter_pae: float, iptm: float) -> None:
    pred_dir.mkdir(parents=True, exist_ok=True)
    name = pred_dir.name
    # Reuse 3x smoke builder and strip chain C from CIF, or build simple 2-chain CIF
    full_cif = pred_dir / f"{name}_full3.cif"
    # Build synthetic 2-chain CIF from smoke monomer coordinates separated by 30 A
    sm = mg3v2._build_smoke_packed_monomer_cif(pred_dir / "tmp_m.cif")
    from af3_hall import structure
    cx = structure.load_structure(sm["cif_path"], target_chain="B", binder_chain="B", glycan_chain_ids=None)
    ch = cx.all_chains["B"]
    chains_out = []
    for idx_c, cid in enumerate(("A", "B")):
        shift = np.array([idx_c * 45.0, 0.0, 0.0], dtype=np.float64)
        res_list = []
        for ri in range(ch.n_res):
            atoms = []
            for ai in np.nonzero(ch.atom_res == ri)[0]:
                atoms.append((str(ch.elements[ai]), str(ch.atom_names[ai]), ch.xyz[ai] + shift))
            res_list.append((ri + 1, str(ch.resnames[ri]), atoms))
        chains_out.append((cid, res_list))
    mg3v2.w16._write_raw_wave16_cif(
        pred_dir / f"{name}_model.cif",
        protein_chains=chains_out,
        ligand_chains=[],
        include_a3g3f_struct_conn=False,
    )
    (pred_dir / "tmp_m.cif").unlink(missing_ok=True)

    n_res = ch.n_res
    n_tok = 2 * n_res
    pae = np.full((n_tok, n_tok), float(inter_pae), dtype=np.float64)
    pae[:n_res, :n_res] = 1.2
    pae[n_res:, n_res:] = 1.2
    cx2 = structure.load_structure(pred_dir / f"{name}_model.cif", target_chain="A", binder_chain="B", glycan_chain_ids=None)
    n_atoms = sum(len(cx2.all_chains[c].xyz) for c in ("A", "B"))
    conf = {
        "atom_plddts": [91.0] * n_atoms,
        "token_chain_ids": (["A"] * n_res) + (["B"] * n_res),
        "pae": pae.tolist(),
    }
    summ = {
        "iptm": float(iptm),
        "ptm": 0.90,
        "ranking_score": 0.85,
        "chain_pair_iptm": [[0.90, float(iptm)], [float(iptm), 0.90]],
    }
    (pred_dir / f"{name}_confidences.json").write_text(json.dumps(conf), encoding="utf-8")
    (pred_dir / f"{name}_summary_confidences.json").write_text(json.dumps(summ), encoding="utf-8")


def test_score_stage2_directory_scores_3x_and_2x_and_writes_tsvs(tmp_path: Path) -> None:
    """Verify Stage 2 scorer evaluates 3x trimer + 2x hd2x fixtures with exact W181/stalk/hd2x metrics."""
    monomer_seq = mg3v2.GAL3_V2_WT_C173S_SEQ + ("KIAELIKKLAEILKKAIELLKK" * 3)
    adapter = "AEAAK"
    cc_seq, _phase, _ = mg3v2.extend_coiled_coil_heptads("CC-Tri-32", target_heptads=5)
    sub_seq = monomer_seq + adapter + cc_seq
    cc_start = len(monomer_seq) + len(adapter)
    cand_id = "test_mon01_aeaak_cc_tri_32"

    stage2_dir = tmp_path / "stage2_homotrimer"
    stage2_dir.mkdir(parents=True)
    manifest = {
        "constructs": [
            {
                "cand_id": cand_id,
                "monomer_id": "test_mon01",
                "bb_id": "test_bb01",
                "stalk_id": "CC-Tri-32",
                "stalk_orientation": "PARALLEL_C3",
                "cc_start_idx0": cc_start,
                "cc_len": len(cc_seq),
            }
        ]
    }
    (stage2_dir / "stage2_colab_shards_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # 3x prediction fixture
    p3x = stage2_dir / "af3_out_colab" / "shard_3x_s01" / "val_af3" / f"{cand_id}_apo3x_s101"
    p3x.mkdir(parents=True)
    cif3 = mg3v2._build_smoke_homotrimer_cif(
        p3x / f"{p3x.name}_model.cif",
        subunit_seq=sub_seq,
        cc_start_idx0=cc_start,
        cc_len=len(cc_seq),
    )
    conf3 = mg3v2._build_smoke_homotrimer_confidences(
        cif3,
        cc_start_idx0=cc_start,
        cc_len=len(cc_seq),
        cc_inter_pae=1.15,
        cc_plddt=91.0,
    )
    sum3 = {
        "iptm": 0.45,
        "ptm": 0.78,
        "ranking_score": 0.61,
        "chain_pair_iptm": [[0.9, 0.44, 0.45], [0.44, 0.9, 0.43], [0.45, 0.43, 0.9]],
    }
    (p3x / f"{p3x.name}_confidences.json").write_text(json.dumps(conf3), encoding="utf-8")
    (p3x / f"{p3x.name}_summary_confidences.json").write_text(json.dumps(sum3), encoding="utf-8")

    # 2x bare monomer homodimer fixture
    phd = stage2_dir / "af3_out_colab" / "shard_hd2x_s01" / "val_af3" / "test_mon01_hd2x_s101"
    _write_hd2x_fixture(phd, monomer_seq=monomer_seq, inter_pae=24.0, iptm=0.14)

    rep = s2_scorer.score_stage2_directory(stage2_dir=stage2_dir, relax=False)
    assert rep["n_trimer_models_scored"] == 1
    assert rep["n_trimer_models_pass"] == 1
    assert rep["n_hd2x_models_scored"] == 1
    assert rep["n_hd2x_models_safe"] == 1

    with Path(rep["out_tsv"]).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    assert len(rows) == 1
    r0 = rows[0]
    assert r0["stage2_pass"] == "True"
    assert float(r0["cc_ipsae_min"]) >= 0.65
    assert float(r0["tip_splay_A"]) <= 3.0
    assert int(r0["inter_head_clashes_22A"]) == 0
    assert r0["hd2x_safe"] == "True"
    assert float(r0["hd2x_iptm_max"]) == 0.14
