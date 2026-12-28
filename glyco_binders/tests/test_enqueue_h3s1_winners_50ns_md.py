from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import colab_pool_manager as cpm  # noqa: E402
import enqueue_h3s1_winners_50ns_md as e3  # noqa: E402


def _write_mock_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    fb = repo / "colab" / "inputs" / "full_bare_model.cif"
    fb.parent.mkdir(parents=True, exist_ok=True)
    fb.write_text("data_fb\n", encoding="utf-8")

    for tgt in e3.H3S1_WINNER_MD_SPECS:
        tsv = repo / tgt.summary_rel
        tsv.parent.mkdir(parents=True, exist_ok=True)
        cif = tsv.parent / "af3_out_colab" / tgt.cand_id / "model.cif"
        af3 = tsv.parent / "af3_shards" / f"{tgt.cand_id}.json"
        cif.parent.mkdir(parents=True, exist_ok=True)
        af3.parent.mkdir(parents=True, exist_ok=True)
        cif.write_text("data_test\n", encoding="utf-8")
        af3.write_text(json.dumps({"name": tgt.cand_id, "bondedAtomPairs": []}), encoding="utf-8")

        head_len = 120 if tgt.stalk_len_aa == 47 else 139
        seq = ("A" * head_len) + ("GEIAAIK" + "Q" * (tgt.stalk_len_aa - 7))
        rows = []
        if tsv.exists():
            with tsv.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh, delimiter="\t"))
        rows.append(
            {
                "cand_id": tgt.cand_id,
                "stalk_short": tgt.stalk_short,
                "holo_selected_cif": f"<DATA_ROOT>/protein-design/{cif.relative_to(repo)}",
                "holo_af3_json": f"<DATA_ROOT>/protein-design/{af3.relative_to(repo)}",
                "sequence": seq,
            }
        )
        with tsv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(
                fh,
                fieldnames=["cand_id", "stalk_short", "holo_selected_cif", "holo_af3_json", "sequence"],
                delimiter="\t",
            )
            w.writeheader()
            w.writerows(rows)
    return repo


def test_enqueue_h3s1_winners_priority_order_and_idempotency(tmp_path: Path) -> None:
    repo = _write_mock_repo(tmp_path)
    qdir = tmp_path / "pool_queue"
    dirs = cpm.init_queue_dirs(qdir)

    # Seed existing pending MD jobs with priorities 240, 230, 10
    for jid, prio in (
        ("md_fht_s2_cp_bb11_sol02_cctri4h_n624_a3g3f_50ns", 240),
        ("md_arm2_wt_gal3c_s1_rib_bb07_sol02_hbnet5h_n624_a3g3f_50ns", 230),
        ("md_fht_s2_cp_bb02_sol02_hbnet5h_n624_a3g3f_100ns_ext", 10),
    ):
        (dirs["pending"] / f"{jid}.json").write_text(
            json.dumps(
                {
                    "job_id": jid,
                    "job_type": "md",
                    "priority": "normal" if prio >= 150 else "backfill",
                    "priority_score": prio,
                    "gpu_waterfall": ["G4"],
                    "md_params": {"duration_ns": 50.0 if prio >= 150 else 100.0},
                }
            ),
            encoding="utf-8",
        )

    def _ok_cov(struct_path: Path, *, af3_json: Path | None = None, max_bond_A: float = 2.0) -> dict:
        assert max_bond_A == 2.0
        assert struct_path.exists()
        assert af3_json is not None and af3_json.exists()
        return {
            "source": "af3_json_bondedAtomPairs",
            "n_bonds_checked": 12,
            "n_broken_glycan_bonds": 0,
            "max_bond_len_A": 1.37,
            "covalent_ok": True,
            "broken_bonds": [],
        }

    def _ok_stalk(
        cif_path: Path,
        *,
        sequence: str,
        stalk_len_aa: int,
        expected_stalk_prefix: str = "GEIAAIK",
    ) -> dict:
        n = len(sequence)
        return {
            "subunit_len_aa": n,
            "stalk_res_range_1based": f"{n - stalk_len_aa + 1}-{n}",
            "monitor_cterm_res_range_1based": f"{n - 24}-{n}",
            "monitor_region_autodetect": "cterm",
            "monitor_strictly_inside_stalk": True,
            "cterm_25_com_max_A": 10.7,
        }

    res = e3.enqueue_h3s1_winners_50ns_md(
        qdir,
        repo_root=repo,
        precheck_fn=_ok_cov,
        stalk_check_fn=_ok_stalk,
    )
    assert [e["job_id"] for e in res["enqueued"]] == [
        "md_h3s1_mg3db_s1a_mcmc6h_n624_a3g3f_50ns",
        "md_h3s1_mg3h3c_s1b_hbnet5h_n624_a3g3f_50ns",
        "md_h3s1_mg3h3c_s1c_mcmc6h_n624_a3g3f_50ns",
    ]
    assert [x["job_id"] for x in res["pending_md_order"]] == [
        "md_h3s1_mg3db_s1a_mcmc6h_n624_a3g3f_50ns",
        "md_h3s1_mg3h3c_s1b_hbnet5h_n624_a3g3f_50ns",
        "md_h3s1_mg3h3c_s1c_mcmc6h_n624_a3g3f_50ns",
        "md_fht_s2_cp_bb11_sol02_cctri4h_n624_a3g3f_50ns",
        "md_arm2_wt_gal3c_s1_rib_bb07_sol02_hbnet5h_n624_a3g3f_50ns",
        "md_fht_s2_cp_bb02_sol02_hbnet5h_n624_a3g3f_100ns_ext",
    ]
    assert [x["priority_score"] for x in res["pending_md_order"]] == [280, 275, 270, 240, 230, 10]

    # Idempotent re-run
    res2 = e3.enqueue_h3s1_winners_50ns_md(
        qdir,
        repo_root=repo,
        precheck_fn=_ok_cov,
        stalk_check_fn=_ok_stalk,
    )
    assert res2["enqueued"] == []
    assert len(res2["skipped"]) == 3


def test_enqueue_h3s1_winners_rejects_broken_glycan_bond(tmp_path: Path) -> None:
    repo = _write_mock_repo(tmp_path)
    qdir = tmp_path / "pool_queue"

    def _bad_cov(struct_path: Path, *, af3_json: Path | None = None, max_bond_A: float = 2.0) -> dict:
        return {
            "n_bonds_checked": 12,
            "n_broken_glycan_bonds": 1,
            "max_bond_len_A": 2.15,
            "covalent_ok": False,
            "broken_bonds": [{"parent": "A:51.ND2", "child": "E:1.C1", "dist_A": 2.15}],
        }

    with pytest.raises(ValueError, match="W11-58 failed"):
        e3.enqueue_h3s1_winners_50ns_md(qdir, repo_root=repo, precheck_fn=_bad_cov)
