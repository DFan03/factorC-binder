"""Unit tests for Stage 1 Apo scorer + Stage 2 Full-Binder 3x Apo Trimerization shard builder."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
GLYCO_SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
if str(GLYCO_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(GLYCO_SCRIPTS_DIR))

import run_mini_gal3_v2 as mg3v2  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402
import stage1_to_stage2_mini_gal3_v2 as s12  # noqa: E402


def _write_af3_monomer_dir(
    parent_val_dir: Path,
    run_name: str,
    *,
    src_cif: Path,
    ptm: float,
    mean_plddt: float,
    pae_val: float = 2.5,
    src_chain: str = "B",
) -> Path:
    from af3_hall import structure  # noqa: E402

    d = parent_val_dir / run_name
    d.mkdir(parents=True, exist_ok=True)
    cif_dst = d / f"{run_name}_model.cif"

    cx_src = structure.load_structure(src_cif, target_chain=src_chain, binder_chain=src_chain, glycan_chain_ids=None)
    ch_src = cx_src.all_chains[src_chain]
    res_list: list[tuple[int, str, list[tuple[str, str, np.ndarray]]]] = []
    for ri in range(ch_src.n_res):
        comp = str(ch_src.resnames[ri]).strip().upper()
        atoms = [
            (
                str(ch_src.elements[ai]).strip().upper(),
                str(ch_src.atom_names[ai]).strip(),
                np.asarray(ch_src.xyz[ai], dtype=np.float64),
            )
            for ai in np.nonzero(ch_src.atom_res == ri)[0]
        ]
        res_list.append((ri + 1, comp, atoms))
    w16._write_raw_wave16_cif(cif_dst, protein_chains=[("A", res_list)], ligand_chains=[], include_a3g3f_struct_conn=False)

    cx = structure.load_structure(cif_dst, target_chain="A", binder_chain="A", glycan_chain_ids=None)
    ch = cx.all_chains["A"]
    n_atoms = len(ch.xyz)
    n_res = ch.n_res

    (d / f"{run_name}_summary_confidences.json").write_text(
        json.dumps({"ptm": ptm, "mean_plddt": mean_plddt}) + "\n",
        encoding="utf-8",
    )
    pae = np.full((n_res, n_res), pae_val, dtype=float)
    np.fill_diagonal(pae, 0.8)
    (d / f"{run_name}_confidences.json").write_text(
        json.dumps(
            {
                "atom_plddts": [mean_plddt] * n_atoms,
                "token_chain_ids": ["A"] * n_res,
                "pae": pae.tolist(),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return d


def _build_wt_and_7a_control_cifs(tmp_dir: Path) -> tuple[Path, Path]:
    """Build single-chain WT Gal3C (+ctl) and 7A-ablated Gal3C (-ctl) CIFs from 1KJL."""
    from af3_hall import structure  # noqa: E402

    cx_1kjl = structure.load_structure(
        mg3v2.DEFAULT_1KJL_PDB, target_chain="A", binder_chain="A", glycan_chain_ids=None
    )
    ch_a = cx_1kjl.all_chains["A"]
    wt_res: list[tuple[int, str, list[tuple[str, str, np.ndarray]]]] = []
    neg_res: list[tuple[int, str, list[tuple[str, str, np.ndarray]]]] = []
    mut_7a = set(mg3v2.GAL3_V2_7A_CTL_MUTS_1KJL.keys())
    for ri in range(ch_a.n_res):
        rnum = int(ch_a.resids[ri])
        comp = str(ch_a.resnames[ri]).strip().upper()
        if comp not in mg3v2.AA3_TO_1:
            continue
        if comp == "CYS" and rnum == 173:
            comp = "SER"
        atoms = [
            (
                str(ch_a.elements[ai]).strip().upper(),
                str(ch_a.atom_names[ai]).strip(),
                np.asarray(ch_a.xyz[ai], dtype=np.float64),
            )
            for ai in np.nonzero(ch_a.atom_res == ri)[0]
        ]
        wt_res.append((ri + 1, comp, atoms))
        if rnum in mut_7a:
            bb_atoms = [a for a in atoms if a[1] in ("N", "CA", "C", "O", "CB")]
            neg_res.append((ri + 1, "ALA", bb_atoms))
        else:
            neg_res.append((ri + 1, comp, atoms))

    wt_cif = tmp_dir / "wt_gal3c.cif"
    neg_cif = tmp_dir / "neg_7a_gal3c.cif"
    w16._write_raw_wave16_cif(wt_cif, protein_chains=[("A", wt_res)], ligand_chains=[], include_a3g3f_struct_conn=False)
    w16._write_raw_wave16_cif(neg_cif, protein_chains=[("A", neg_res)], ligand_chains=[], include_a3g3f_struct_conn=False)
    return wt_cif, neg_cif


def test_stage1_scorer_controls_and_argon_and_stage2_sharding(tmp_path: Path) -> None:
    """End-to-end offline test: Stage 1 scoring (+ctl/-ctl/Argon), bb dedup <=12, verified stalks only, Stage 2 shards."""
    s1_dir = tmp_path / "stage1_monomer"
    s2_dir = tmp_path / "stage2_homotrimer"
    q_dir = tmp_path / "pool_queue"
    out_colab = s1_dir / "af3_out_colab"
    val_s1 = out_colab / "mg3v2_pilot_stage1_apo_s01" / "val_af3"
    val_s2 = out_colab / "mg3v2_pilot_stage1_apo_s02" / "val_af3"
    val_s1.mkdir(parents=True)
    val_s2.mkdir(parents=True)

    packed_info = mg3v2._build_smoke_packed_monomer_cif(tmp_path / "packed_ref.cif")
    wt_cif, neg_cif = _build_wt_and_7a_control_cifs(tmp_path)

    # Controls: +ctl PASS, -ctl FAIL
    _write_af3_monomer_dir(val_s2, "ctl_pos_wt_gal3c_apo", src_cif=wt_cif, ptm=0.94, mean_plddt=95.5, src_chain="A")
    _write_af3_monomer_dir(val_s1, "ctl_neg_7a_gal3c_apo", src_cif=neg_cif, ptm=0.80, mean_plddt=78.0, src_chain="A")

    # Create 14 passing designs across 13 unique backbones (bb_0 has 2 siblings -> must dedup to 12 unique backbones)
    # Plus 2 failing designs (low pTM / low pLDDT)
    selected_meta: list[dict[str, Any]] = []
    for i in range(13):
        bb_id = f"v2_cterm_3h_{i}"
        cid = f"{bb_id}_nat"
        _write_af3_monomer_dir(
            val_s1 if i < 7 else val_s2,
            f"{cid}_apo",
            src_cif=packed_info["cif_path"],
            ptm=0.88 - i * 0.003,
            mean_plddt=91.5 - i * 0.2,
            pae_val=2.4 + i * 0.05,
        )
        selected_meta.append(
            {
                "cand_id": cid,
                "bb_id": bb_id,
                "recipe_id": "v2_cterm_3h",
                "seq_source": "rfd4_native",
                "is_rfd4_native": True,
                "struct_path": str(packed_info["cif_path"]),
            }
        )

    # Sibling on bb_0 (better pLDDT? no, slightly worse pLDDT so bb_0 keeps the better one)
    sib_id = "v2_cterm_3h_0_l1_1_sol01"
    _write_af3_monomer_dir(
        val_s1, f"{sib_id}_apo", src_cif=packed_info["cif_path"], ptm=0.86, mean_plddt=88.0, pae_val=3.2
    )
    selected_meta.append(
        {
            "cand_id": sib_id,
            "bb_id": "v2_cterm_3h_0",
            "recipe_id": "v2_cterm_3h",
            "seq_source": "hybrid_lig_sol_mpnn",
            "is_rfd4_native": False,
            "struct_path": str(packed_info["cif_path"]),
        }
    )

    # Failing candidates
    for fail_i in (90, 91):
        fcid = f"v2_split_nc_3h_{fail_i}_l1_1_sol01"
        _write_af3_monomer_dir(
            val_s2, f"{fcid}_apo", src_cif=packed_info["cif_path"], ptm=0.45, mean_plddt=64.0, pae_val=15.0
        )
        selected_meta.append(
            {
                "cand_id": fcid,
                "bb_id": f"v2_split_nc_3h_{fail_i}",
                "recipe_id": "v2_split_nc_3h",
                "seq_source": "hybrid_lig_sol_mpnn",
                "is_rfd4_native": False,
                "struct_path": str(packed_info["cif_path"]),
            }
        )

    (s1_dir / "stage1_packing_report.json").write_text(
        json.dumps({"selected_monomers": selected_meta}, indent=2) + "\n", encoding="utf-8"
    )
    manifest_s1 = {
        "n_shards": 2,
        "shards": [
            {"job_id": "mg3v2_pilot_stage1_apo_s01", "n_inputs": 9, "output_dir": str(out_colab / "mg3v2_pilot_stage1_apo_s01")},
            {"job_id": "mg3v2_pilot_stage1_apo_s02", "n_inputs": 9, "output_dir": str(out_colab / "mg3v2_pilot_stage1_apo_s02")},
        ],
    }
    (s1_dir / "stage1_colab_shards_manifest.json").write_text(json.dumps(manifest_s1, indent=2) + "\n", encoding="utf-8")

    res = s12.run_stage1_to_stage2(
        stage1_dir=s1_dir,
        stage2_dir=s2_dir,
        queue_dir=q_dir,
        max_backbones=12,
        score_only=False,
        enqueue=True,
    )
    s1_rep = res["stage1_report"]
    assert s1_rep["n_total_scored"] == 18
    assert s1_rep["n_designs_scored"] == 16
    assert s1_rep["n_stage1_pass"] == 14
    assert s1_rep["n_unique_backbones_pass"] == 13
    assert s1_rep["pos_ctl"][0]["status"] == "PASS"
    assert s1_rep["neg_ctl"][0]["status"] == "FAIL"

    # Argon round audit MUST accept
    assert res["argon_audit"] is not None
    assert res["argon_audit"]["returncode"] == 0, res["argon_audit"]
    assert res["argon_audit"]["verdict"] == "ACCEPTED"

    # Check TSV columns and des_on_froz_rmsd
    tsv_path = Path(s1_rep["out_tsv"])
    assert tsv_path.is_file()
    with tsv_path.open(encoding="utf-8") as fh:
        tsv_rows = list(csv.DictReader(fh, delimiter="\t"))
    assert len(tsv_rows) == 18
    design_row = next(r for r in tsv_rows if r["cand_id"] == "v2_cterm_3h_0_nat")
    assert float(design_row["des_on_froz_rmsd"]) < 0.05
    assert float(design_row["pae_d2f"]) == pytest.approx(2.4, abs=0.05)

    # Check Stage 2 manifest: <= 12 unique backbones, verified stalks ONLY (NO GCN4-pII)
    s2 = res["stage2_manifest"]
    assert s2 is not None
    assert s2["n_selected_monomers"] == 12
    assert len({m["bb_id"] for m in s2["selected_monomers"]}) == 12
    assert s2["stalks"] == ["hbnet_cctri_5h_n18", "cctri5h_mcmc1", "boyken_5izs_5l6hc3_1"]
    assert s2["n_constructs_3x"] == 36
    assert s2["n_hd2x_jsons"] == 24
    assert s2["n_trimer3x_jsons"] == 108
    assert s2["enqueued_to_pending"] is True

    for c in s2["constructs"]:
        assert "gcn4" not in c["cand_id"].lower()
        assert c["adapter_seq"] == "AEAAK"
        assert c["subunit_seq"].count("C") == 0
        assert "HHHH" not in c["subunit_seq"]
        mg3v2.verify_v2_wt_motif_in_seq(c["subunit_seq"], label=c["cand_id"])

    # Verify AF3 JSON structure & Colab pending queue specs
    for sh in s2["shards"]:
        assert sh["priority"] == "high"
        assert sh["gpu_waterfall"] == ["A100", "L4"]
        assert Path(sh["pending_json"]).is_file()
        q_spec = json.loads(Path(sh["pending_json"]).read_text(encoding="utf-8"))
        assert q_spec["job_type"] == "af3_validate"
        assert q_spec["priority"] == "high"
        assert q_spec["gpu_waterfall"] == ["A100", "L4"]
        if sh["kind"] == "homodimer_2x":
            assert sh["buckets"] == [512]
        else:
            assert all(b in (512, 768) for b in sh["buckets"])

        for jp in Path(sh["input_dir"]).glob("*.json"):
            payload = json.loads(jp.read_text(encoding="utf-8"))
            expected_n = 2 if sh["kind"] == "homodimer_2x" else 3
            assert len(payload["sequences"]) == expected_n
            for ent in payload["sequences"]:
                prot = ent["protein"]
                assert prot["pairedMsa"] == ""
                assert prot["templates"] == []
                assert prot["unpairedMsa"].count(">") == 1

    # Also verify --score-only never creates Stage 2 manifest or enqueues
    q_dir_only = tmp_path / "pool_queue_only"
    s2_dir_only = tmp_path / "stage2_only"
    res_only = s12.run_stage1_to_stage2(
        stage1_dir=s1_dir,
        stage2_dir=s2_dir_only,
        queue_dir=q_dir_only,
        score_only=True,
        enqueue=True,
    )
    assert res_only["stage2_manifest"] is None
    assert not (s2_dir_only / "stage2_colab_shards_manifest.json").exists()
    assert not (q_dir_only / "pending").exists()

    # Also verify incomplete shards never enqueue even when enqueue=True
    manifest_s1["shards"][1]["n_inputs"] = 99
    (s1_dir / "stage1_colab_shards_manifest.json").write_text(json.dumps(manifest_s1, indent=2) + "\n", encoding="utf-8")
    q_dir_inc = tmp_path / "pool_queue_inc"
    s2_dir_inc = tmp_path / "stage2_inc"
    res_inc = s12.run_stage1_to_stage2(
        stage1_dir=s1_dir,
        stage2_dir=s2_dir_inc,
        queue_dir=q_dir_inc,
        score_only=False,
        enqueue=True,
    )
    assert res_inc["stage1_report"]["shard_summary"]["all_shards_complete"] is False
    assert res_inc["stage2_manifest"]["enqueued_to_pending"] is False
    assert not list((q_dir_inc / "pending").glob("*.json")) if (q_dir_inc / "pending").exists() else True
