#!/usr/bin/env python3
"""Unit tests for Wave 10 Colab pipeline: Sushi3-4-5 crop, 0/0/0 hygiene, shard manifest, and VM cleanup."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
COLAB_SCRIPTS = REPO_ROOT / "scripts" / "colab"
if str(COLAB_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(COLAB_SCRIPTS))

import colab_common as cc  # noqa: E402
import colab_m2_worker as m2_worker  # noqa: E402
import prep_m2_sushi345_crop as prep_m2  # noqa: E402
import run_colab_swarm as swarm  # noqa: E402

CROP_CIF = REPO_ROOT / "colab" / "inputs" / "m2_sushi345_crop.cif"
CROP_MAP = REPO_ROOT / "colab" / "inputs" / "m2_sushi345_crop_map.json"
GLYCORE_CIF = REPO_ROOT / "colab" / "inputs" / "m2_sushi345_glycore_crop.cif"
GLYCORE_MAP = REPO_ROOT / "colab" / "inputs" / "m2_sushi345_glycore_crop_map.json"


def _parse_annotated_atom_site(cif_path: Path) -> list[dict[str, str]]:
    cols: list[str] = []
    rows: list[dict[str, str]] = []
    in_loop = False
    for raw in cif_path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s:
            continue
        if s == "loop_":
            in_loop = False
            cols = []
            continue
        if s.startswith("_atom_site."):
            in_loop = True
            cols.append(s.split(".", 1)[1].strip())
            continue
        if in_loop and (s.startswith("ATOM ") or s.startswith("HETATM ")):
            vals = cc._split_cif_row(s)
            rows.append(dict(zip(cols, vals)))
        elif in_loop and (s.startswith("#") or s.startswith("_")):
            in_loop = False
    return rows


def test_m2_sushi345_crop_cif_constraints_and_annotations() -> None:
    if not CROP_CIF.exists():
        pytest.skip("m2_sushi345_crop.cif not staged locally")

    rows = _parse_annotated_atom_site(CROP_CIF)
    chain_a = [r for r in rows if r["label_asym_id"] == "A"]
    chain_b = [r for r in rows if r["label_asym_id"] == "B"]
    assert len(chain_b) == 1
    assert chain_b[0]["annotation_expsegmin_1_residue"] == "60"
    assert chain_b[0]["annotation_expsegmax_1_residue"] == "85"

    res_ids = sorted({int(r["label_seq_id"]) for r in chain_a})
    assert len(res_ids) <= 255
    assert len(chain_a) == 1895
    assert set(range(549, 612)).issubset(res_ids)  # full Sushi4
    assert 331 in res_ids  # Sushi3 LEU356
    assert 671 in res_ids  # Sushi5 THR696
    assert 498 in res_ids  # N523
    assert 599 in res_ids  # N624

    # Contiguous segments >= 5 aa
    runs = prep_m2._to_runs(set(res_ids))
    assert all((b - a + 1) >= 5 for a, b in runs)

    # C_CRDGRP strictly on backbone N,CA,C,O of Chain A
    crd_bb = [r for r in chain_a if r["condition_CoordinateGroup_1_atom"] == "1"]
    crd_sc = [r for r in chain_a if r["condition_CoordinateGroup_1_atom"] == "-1"]
    assert all(r["label_atom_id"] in ("N", "CA", "C", "O") for r in crd_bb)
    assert all(r["label_atom_id"] not in ("N", "CA", "C", "O") for r in crd_sc)
    assert len(crd_bb) == 4 * len(res_ids)

    # C_SEQ on all Chain A
    assert all(r["condition_sequence_1_residue"] == r["label_comp_id"] for r in chain_a)

    # C_HOT strictly on 589-592 (SER614-GLU617) + 605-608 (PRO630-ARG633)
    hot_rows = [r for r in chain_a if r["condition_hotspot_1_atom"] == "True"]
    hot_res = sorted({int(r["label_seq_id"]) for r in hot_rows})
    assert hot_res == [589, 590, 591, 592, 605, 606, 607, 608]
    assert len(hot_rows) == 60

    mapping = json.loads(CROP_MAP.read_text(encoding="utf-8"))
    assert mapping["n_crop_residues"] == len(res_ids)
    assert mapping["max_total_tokens_with_binder"] <= 384
    assert mapping["uniprot_offset"] == -25


def test_m2_sushi345_glycore_crop_constraints() -> None:
    if not GLYCORE_CIF.exists():
        pytest.skip("m2_sushi345_glycore_crop.cif not staged locally")

    rows = _parse_annotated_atom_site(GLYCORE_CIF)
    chain_a = [r for r in rows if r["label_asym_id"] == "A"]
    glycan = [r for r in rows if r["label_asym_id"] in ("C", "D", "E", "F")]
    assert len(glycan) == 49
    assert all(r["condition_CoordinateGroup_1_atom"] == "1" for r in glycan)
    res_ids = sorted({int(r["label_seq_id"]) for r in chain_a})
    assert len(res_ids) <= 220
    assert set(range(549, 612)).issubset(res_ids)
    assert 331 in res_ids and 671 in res_ids and 498 in res_ids and 599 in res_ids
    hot_res = sorted({int(r["label_seq_id"]) for r in chain_a if r["condition_hotspot_1_atom"] == "True"})
    assert hot_res == [589, 590, 591, 592, 605, 606, 607, 608]
    mapping = json.loads(GLYCORE_MAP.read_text(encoding="utf-8"))
    assert mapping["max_total_tokens_with_binder"] <= 355


def test_hygiene_000_filter_and_sequon_edges() -> None:
    assert cc.count_seq_hygiene("ADEFGHI")["hygiene_000_ok"] == 1
    assert cc.count_seq_hygiene("ACDEFGH")["cys_cnt"] == 1
    assert cc.count_seq_hygiene("ACDEFGH")["hygiene_000_ok"] == 0
    assert cc.count_seq_hygiene("APDEFGH")["pro_cnt"] == 1
    assert cc.count_seq_hygiene("APDEFGH")["hygiene_000_ok"] == 0
    # N-X-S/T sequon (X != P)
    assert cc.count_seq_hygiene("GNASDEF")["sequon_cnt"] == 1
    assert cc.count_seq_hygiene("GNASDEF")["hygiene_000_ok"] == 0
    # N-X-S/T overlapping lookahead (`NNS` + `NST` = 2) and `NPT` allowed (X==P)
    assert cc.count_seq_hygiene("GNNST")["sequon_cnt"] == 2
    assert cc.count_seq_hygiene("GNPST")["sequon_cnt"] == 0
    # Empty rejected
    assert cc.count_seq_hygiene("")["hygiene_000_ok"] == 0


def test_colab_shard_manifest_disjoint_and_mix() -> None:
    m1_sh = cc.build_shard_manifest(
        run_id="w10-swarm", track="m1", total_count=500, n_shards=4, base_seed=1000, opt1b_frac=0.70
    )
    assert len(m1_sh) == 4
    assert sum(s["count"] for s in m1_sh) == 500
    assert sum(s["n_opt1b"] + s["n_opt1a"] for s in m1_sh) == 500
    assert all(s["n_opt1b"] == round(s["count"] * 0.70) for s in m1_sh)
    assert len({s["seed"] for s in m1_sh}) == 4
    assert len({s["session_name"] for s in m1_sh}) == 4

    # Dry-run 49 -> 70% Opt1B (34) / 30% Opt1A (15)
    dry = cc.build_shard_manifest(
        run_id="w10-dry", track="m1", total_count=49, n_shards=1, base_seed=1000, opt1b_frac=0.70
    )
    assert dry[0]["count"] == 49
    assert dry[0]["n_opt1b"] == 34
    assert dry[0]["n_opt1a"] == 15


def test_parse_usage_cu_and_always_stop_on_error(tmp_path: Path) -> None:
    sample = "Current balance: 987.65 compute units\nUsage rate: 4.80/hr\nActive assignments: 1\n"
    parsed = swarm.parse_usage_cu(sample)
    assert parsed["balance_cu"] == 987.65
    assert parsed["usage_rate_hr"] == 4.80
    assert parsed["active_assignments"] == 1

    calls: list[list[str]] = []

    def fake_run(cmd, text=True, capture_output=True, env=None, timeout=None):
        calls.append(list(cmd))
        # Fail on exec, succeed on new (L4), upload, and stop
        if "exec" in cmd:
            return SimpleNamespace(returncode=1, stdout="", stderr="simulated worker crash")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    in_tar = tmp_path / "m2_inputs.tar.gz"
    in_tar.write_bytes(b"tar")
    worker = tmp_path / "worker.py"
    worker.write_text("print(1)\n", encoding="utf-8")

    shard = {"session_name": "test-stop-vm", "track": "m2", "seed": 42, "count": 5}
    with patch.object(swarm.subprocess, "run", side_effect=fake_run), patch.object(swarm.time, "sleep"), patch.object(swarm, "_find_ssh_pubkey", return_value=None):
        with pytest.raises(RuntimeError, match="simulated worker crash"):
            swarm.run_shard_on_colab(shard, input_tar=in_tar, worker_script=worker, out_dir=tmp_path)

    # Verify --auth=oauth2 and --config precede subcommands, and `stop` was called in finally!
    assert any("stop" in c and "-s" in c and "test-stop-vm" in c for c in calls)
    for c in calls:
        assert c[1] == "--auth=oauth2"
        assert c[2] == "--config"


def test_kabsch_and_pair_clash_synthetic() -> None:
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    rot, trans, rmsd = cc.kabsch_align(pts + np.array([5.0, -3.0, 2.0]), pts)
    assert rmsd < 1e-10
    assert np.allclose((pts + np.array([5.0, -3.0, 2.0])) @ rot + trans, pts, atol=1e-8)
    assert cc.pair_clash_count(np.array([[0.0, 0.0, 0.0]]), np.array([[2.5, 0.0, 0.0], [3.5, 0.0, 0.0]]), cutoff=3.0) == 1


def test_merge_done_marker_and_rsync_delay_updates(tmp_path: Path) -> None:
    s0 = tmp_path / "run-m1-s00"
    (s0 / "passing_pdbs").mkdir(parents=True)
    (s0 / "passing_pdbs" / "d1.pdb").write_text("ATOM\nEND\n", encoding="utf-8")
    cc.write_lineage_tsv(
        s0 / "m1_passing.tsv",
        [{**cc.make_lineage_fields(module_role="M1", parent_backbone_id="b1", sequence_track="ligand_mpnn", seq="ADEF"), "design_id": "d1"}],
    )
    cc.write_lineage_tsv(s0 / "m1_graft.tsv", [])

    info_interim = swarm.merge_track_outputs(tmp_path, "m1", mark_done=False)
    assert info_interim["n_passing_designs"] == 1
    assert not (tmp_path / "merged_m1" / ".done_colab_merged").exists()

    info_done = swarm.merge_track_outputs(tmp_path, "m1", mark_done=True)
    assert info_done["n_passing_designs"] == 1
    assert (tmp_path / "merged_m1" / ".done_colab_merged").exists()

    cmds: list[list[str]] = []
    with patch.object(swarm.subprocess, "run", side_effect=lambda cmd, check=True: cmds.append(list(cmd))):
        swarm.rsync_to_work(tmp_path / "merged_m1", "<DATA_ROOT>/tmp/test_m1")
    assert any("rsync" in c and "--delay-updates" in c for c in cmds)


def test_gpu_fallback_not_fooled_by_session_py_traceback(tmp_path: Path) -> None:
    calls: list[list[str]] = []
    traceback_503 = "  170 │   except TooManyAssignmentsError:\nColabRequestError: Failed ... Service Unavailable\n"

    def fake_run(cmd, text=True, capture_output=True, env=None, timeout=None):
        calls.append(list(cmd))
        if "--gpu" in cmd and cmd[cmd.index("--gpu") + 1] == "L4":
            return SimpleNamespace(returncode=1, stdout="", stderr=traceback_503)
        if "download" in cmd:
            out_path = Path(cmd[-1])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if out_path.name.endswith(".tar.gz"):
                import tarfile
                with tarfile.open(out_path, "w:gz"):
                    pass
            else:
                out_path.write_text("done\n", encoding="utf-8")
        if "exec" in cmd and any("poll" in str(a) for a in cmd):
            return SimpleNamespace(returncode=0, stdout="WORKER_DONE rc=0\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    in_tar = tmp_path / "m2_inputs.tar.gz"
    in_tar.write_bytes(b"tar")
    worker = tmp_path / "worker.py"
    worker.write_text("print(1)\n", encoding="utf-8")
    shard = {"session_name": "test-fb", "shard_id": 0, "track": "m2", "seed": 1, "count": 1}
    with patch.object(swarm.subprocess, "run", side_effect=fake_run), patch.object(swarm.time, "sleep"), patch.object(swarm, "_find_ssh_pubkey", return_value=None):
        res = swarm.run_shard_on_colab(
            shard, input_tar=in_tar, worker_script=worker, out_dir=tmp_path, gpu_preference=("L4", "A100")
        )
    assert res["gpu"] == "A100"
    assert any("--gpu" in c and "A100" in c for c in calls)


def test_m2_max_d_term_glycent_28_and_worker_shortlist_retention(tmp_path: Path) -> None:
    if not (REPO_ROOT / "colab" / "inputs" / "full_bare_model.cif").exists():
        pytest.skip("full_bare_model.cif not staged locally")
    if not (REPO_ROOT / "colab" / "inputs" / "arm2_a3g3f_model.cif").exists():
        pytest.skip("arm2_a3g3f_model.cif not staged locally")

    fb_atoms = cc.parse_struct_heavy_atoms(REPO_ROOT / "colab" / "inputs" / "full_bare_model.cif")
    arm2_atoms = cc.parse_struct_heavy_atoms(REPO_ROOT / "colab" / "inputs" / "arm2_a3g3f_model.cif")
    # Build minimal Chain A Sushi4 (549..611) + Chain B binder with termini ~24 A from projected A3G3F centroid
    s4_atoms = [dict(a) for a in fb_atoms if str(a["chain"]) == "A" and 549 <= int(a["resnum"]) <= 611]
    fb_ca = {int(a["resnum"]): a["xyz"] for a in s4_atoms if str(a["atom"]).strip() == "CA"}
    arm2_s4_ca = {
        int(a["resnum"]): a["xyz"]
        for a in arm2_atoms
        if str(a["chain"]) == "A" and str(a["atom"]).strip() == "CA" and cc.ARM2_S4_RANGE[0] <= int(a["resnum"]) <= cc.ARM2_S4_RANGE[1]
    }
    rot_g, trans_g, _ = cc.kabsch_align(
        np.asarray([arm2_s4_ca[r] for r in range(cc.ARM2_S4_RANGE[0], cc.ARM2_S4_RANGE[1] + 1)]),
        np.asarray([fb_ca[r] for r in range(549, 612)]),
    )
    gly_fb = np.asarray([a["xyz"] for a in arm2_atoms if str(a["chain"]) in set(cc.A3G3F_ALL_SUGAR_CHAINS)]) @ rot_g + trans_g
    gly_cent = gly_fb.mean(axis=0)
    n523_ca = next(a["xyz"] for a in fb_atoms if str(a["chain"]) == "A" and int(a["resnum"]) == cc.FULL_BARE_N523_POS and str(a["atom"]).strip() == "CA")
    # Pick a point ~24 A from gly_cent pointing away from N523 so geodesic >= 36 A and SASA exposed
    away = gly_cent - n523_ca
    away = away / np.linalg.norm(away)
    ca1 = gly_cent + 24.0 * away
    ca2 = ca1 + 3.8 * away
    b_atoms = [
        {"group": "ATOM", "chain": "B", "resnum": 1, "comp": "GLY", "atom": "CA", "el": "C", "xyz": ca1},
        {"group": "ATOM", "chain": "B", "resnum": 2, "comp": "GLY", "atom": "CA", "el": "C", "xyz": ca2},
    ]
    holo = s4_atoms + b_atoms
    ev20 = cc.evaluate_m2_full_bare_and_terminus(holo, fb_atoms, arm2_atoms, max_d_term_glycent=20.0)
    ev28 = cc.evaluate_m2_full_bare_and_terminus(holo, fb_atoms, arm2_atoms)
    assert 22.0 <= ev28["d_term_glycent"] <= 26.0
    assert ev20["directed_term_ok"] == 0
    assert ev28["directed_term_ok"] == 1


def test_poll_failure_cap_and_m2_dterm_env_and_merge_retention(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("W10_M2_MAX_DTERM", "29.5")
    calls: list[list[str]] = []

    def fake_run(cmd, text=True, capture_output=True, env=None, timeout=None):
        calls.append(list(cmd))
        if "exec" in cmd and any("_poll.py" in str(a) for a in cmd):
            return SimpleNamespace(returncode=1, stdout="", stderr="ssh/exec down")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    in_tar = tmp_path / "m2_inputs.tar.gz"
    in_tar.write_bytes(b"tar")
    worker = tmp_path / "worker.py"
    worker.write_text("print(1)\n", encoding="utf-8")
    shard = {"session_name": "test-poll-cap", "shard_id": 0, "track": "m2", "seed": 1, "count": 5}
    with patch.object(swarm.subprocess, "run", side_effect=fake_run), patch.object(swarm.time, "sleep"), patch.object(swarm, "_find_ssh_pubkey", return_value=None):
        with pytest.raises(RuntimeError, match="consecutive poll failures"):
            swarm.run_shard_on_colab(shard, input_tar=in_tar, worker_script=worker, out_dir=tmp_path)

    poll_calls = [c for c in calls if "exec" in c and any("_poll.py" in str(a) for a in c)]
    assert len(poll_calls) == 15
    assert any("stop" in c and "test-poll-cap" in c for c in calls)
    launch_txt = (tmp_path / "test-poll-cap" / "test-poll-cap_launch.py").read_text(encoding="utf-8")
    assert "'W10_M2_MAX_DTERM': '29.5'" in launch_txt

    # Merge retains both strict m2_gates_pass==1 and shortlisted rel_pdb_path PDBs
    s0 = tmp_path / "merge_m2" / "run-m2-s00"
    (s0 / "passing_pdbs").mkdir(parents=True)
    (s0 / "passing_pdbs" / "bb1.pdb").write_text("ATOM\nEND\n", encoding="utf-8")
    (s0 / "passing_pdbs" / "bb1_sol1.pdb").write_text("ATOM\nEND\n", encoding="utf-8")
    (s0 / "passing_pdbs" / "bb2_sol1.pdb").write_text("ATOM\nEND\n", encoding="utf-8")
    cc.write_lineage_tsv(
        s0 / "m2_solmpnn.tsv",
        [
            {
                **cc.make_lineage_fields(module_role="M2", parent_backbone_id="bb1", sequence_track="soluble_mpnn", seq="ADEF"),
                "design_id": "bb1_sol1", "m2_gates_pass": 0, "rel_pdb_path": "passing_pdbs/bb1_sol1.pdb",
            },
            {
                **cc.make_lineage_fields(module_role="M2", parent_backbone_id="bb2", sequence_track="soluble_mpnn", seq="ADEF"),
                "design_id": "bb2_sol1", "m2_gates_pass": 1, "rel_pdb_path": "passing_pdbs/bb2_sol1.pdb",
            },
        ],
    )
    cc.write_lineage_tsv(s0 / "m2_gates.tsv", [])
    info = swarm.merge_track_outputs(tmp_path / "merge_m2", "m2", mark_done=True)
    assert info["n_passing_designs"] == 1
    assert (tmp_path / "merge_m2" / "merged_m2" / "passing_pdbs" / "bb1.pdb").exists()
    assert (tmp_path / "merge_m2" / "merged_m2" / "passing_pdbs" / "bb1_sol1.pdb").exists()
    assert (tmp_path / "merge_m2" / "merged_m2" / "passing_pdbs" / "bb2_sol1.pdb").exists()
    assert (tmp_path / "merge_m2" / "merged_m2" / "m2_colab_retained.tsv").exists()


def test_open_patch_crop_and_min_trasa_and_pre_af3_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    open_cif = REPO_ROOT / "colab" / "inputs" / "m2_sushi345_glycore_open_crop.cif"
    open_map = REPO_ROOT / "colab" / "inputs" / "m2_sushi345_glycore_open_crop_map.json"
    if not open_cif.exists():
        pytest.skip("m2_sushi345_glycore_open_crop.cif not staged locally")

    rows = _parse_annotated_atom_site(open_cif)
    chain_a = [r for r in rows if r["label_asym_id"] == "A"]
    chain_b = [r for r in rows if r["label_asym_id"] == "B"]
    glycan = [r for r in rows if r["label_asym_id"] in ("C", "D", "E", "F")]
    assert len(glycan) == 49
    assert chain_b[0]["annotation_expsegmin_1_residue"] == "65"
    assert chain_b[0]["annotation_expsegmax_1_residue"] == "95"
    hot_res = sorted({int(r["label_seq_id"]) for r in chain_a if r["condition_hotspot_1_atom"] == "True"})
    assert hot_res == [592, 593, 594, 605, 607, 608]
    for bad in (589, 590, 591, 599, 606):
        assert bad not in hot_res
    mapping = json.loads(open_map.read_text(encoding="utf-8"))
    assert mapping["hotspot_uniprot"] == [617, 618, 619, 630, 632, 633]
    assert mapping["binder_seg_range"] == [65, 95]
    assert mapping["max_total_tokens_with_binder"] <= 384
    assert mapping["max_residues"] + len(glycan) + 95 == 364 <= 384

    # Verify prep_m2.main CLI defaults build 65-95 aa open-patch crop within 384 token budget
    cli_out = tmp_path / "cli_open_crop"
    rc = prep_m2.main([
        "--full-bare-cif", str(REPO_ROOT / "colab" / "inputs" / "full_bare_model.cif"),
        "--arm2-a3g3f-cif", str(REPO_ROOT / "colab" / "inputs" / "arm2_a3g3f_model.cif"),
        "--out-dir", str(cli_out),
        "--open-patch",
    ])
    assert rc == 0
    cli_map = json.loads((cli_out / "m2_sushi345_glycore_open_crop_map.json").read_text(encoding="utf-8"))
    assert cli_map["binder_seg_range"] == [65, 95]
    assert cli_map["max_total_tokens_with_binder"] <= 384

    # Verify min_term_rasa=0.40 relaxes RASA gate vs 0.50 when terminus is partially occluded (~0.42-0.48)
    fb_atoms = cc.parse_struct_heavy_atoms(REPO_ROOT / "colab" / "inputs" / "full_bare_model.cif")
    arm2_atoms = cc.parse_struct_heavy_atoms(REPO_ROOT / "colab" / "inputs" / "arm2_a3g3f_model.cif")
    s4_atoms = [dict(a) for a in fb_atoms if str(a["chain"]) == "A" and 549 <= int(a["resnum"]) <= 611]
    fb_ca = {int(a["resnum"]): a["xyz"] for a in s4_atoms if str(a["atom"]).strip() == "CA"}
    arm2_s4_ca = {
        int(a["resnum"]): a["xyz"]
        for a in arm2_atoms
        if str(a["chain"]) == "A" and str(a["atom"]).strip() == "CA" and cc.ARM2_S4_RANGE[0] <= int(a["resnum"]) <= cc.ARM2_S4_RANGE[1]
    }
    rot_g, trans_g, _ = cc.kabsch_align(
        np.asarray([arm2_s4_ca[r] for r in range(cc.ARM2_S4_RANGE[0], cc.ARM2_S4_RANGE[1] + 1)]),
        np.asarray([fb_ca[r] for r in range(549, 612)]),
    )
    gly_cent = (np.asarray([a["xyz"] for a in arm2_atoms if str(a["chain"]) in set(cc.A3G3F_ALL_SUGAR_CHAINS)]) @ rot_g + trans_g).mean(axis=0)
    n523_ca = next(a["xyz"] for a in fb_atoms if str(a["chain"]) == "A" and int(a["resnum"]) == cc.FULL_BARE_N523_POS and str(a["atom"]).strip() == "CA")
    away = (gly_cent - n523_ca)
    away = away / np.linalg.norm(away)
    ca1 = gly_cent + 18.0 * away
    # Pack 1 CA + 2 shielding C atoms ~2.8 A away so single-residue SASA drops into ~0.42..0.48 (<0.50, >=0.40)
    perp = np.array([1.0, 0.0, 0.0]) if abs(away[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    perp = np.cross(away, perp)
    perp = perp / np.linalg.norm(perp)
    b_atoms = [
        {"group": "ATOM", "chain": "B", "resnum": 1, "comp": "GLY", "atom": "CA", "el": "C", "xyz": ca1},
        {"group": "ATOM", "chain": "B", "resnum": 2, "comp": "GLY", "atom": "CA", "el": "C", "xyz": ca1 + 2.5 * perp},
        {"group": "ATOM", "chain": "B", "resnum": 3, "comp": "GLY", "atom": "CA", "el": "C", "xyz": ca1 - 2.5 * perp},
        {"group": "ATOM", "chain": "B", "resnum": 4, "comp": "GLY", "atom": "CA", "el": "C", "xyz": ca1 + 2.5 * away},
        {"group": "ATOM", "chain": "B", "resnum": 5, "comp": "GLY", "atom": "CA", "el": "C", "xyz": ca1 - 2.5 * away},
    ]
    holo = s4_atoms + b_atoms
    ev_def = cc.evaluate_m2_full_bare_and_terminus(holo, fb_atoms, arm2_atoms)
    ev_strict = cc.evaluate_m2_full_bare_and_terminus(holo, fb_atoms, arm2_atoms, min_term_rasa=0.99)
    assert ev_def["term_rasa_complex"] >= 0.40
    assert ev_def["directed_term_ok"] == 1
    assert ev_strict["directed_term_ok"] == 0

    # Verify W10_M2_MIN_TRASA env propagation and relaxed pre-AF3 fb_ok gate in colab_m2_worker.py
    worker_src = (COLAB_SCRIPTS / "colab_m2_worker.py").read_text(encoding="utf-8")
    assert 'os.environ.get("W10_M2_MIN_TRASA", "0.40")' in worker_src
    assert 'int(ev["full_bare_clash_25A"]) == 0 and int(ev["full_bare_clash_3A"]) <= 2' in worker_src
    swarm_src = (COLAB_SCRIPTS / "run_colab_swarm.py").read_text(encoding="utf-8")
    assert '"W10_M2_MIN_TRASA"' in swarm_src


def _build_nerf_backbone(torsions: list[tuple[float, float]]) -> list[dict]:
    import math

    def _place(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: float, theta: float, phi_rad: float) -> np.ndarray:
        bc = (c - b) / np.linalg.norm(c - b)
        n = np.cross(b - a, bc)
        n = n / np.linalg.norm(n)
        m = np.cross(n, bc)
        return c + d * (-math.cos(theta) * bc + math.sin(theta) * math.cos(phi_rad) * m + math.sin(theta) * math.sin(phi_rad) * n)

    pts = [
        np.array([0.0, 0.0, 0.0]),
        np.array([1.46, 0.0, 0.0]),
        np.array([1.46 + 1.52 * math.cos(math.radians(69.0)), 1.52 * math.sin(math.radians(69.0)), 0.0]),
    ]
    atoms = [
        {"group": "ATOM", "chain": "B", "resnum": 1, "comp": "ALA", "atom": "N", "el": "N", "xyz": pts[0]},
        {"group": "ATOM", "chain": "B", "resnum": 1, "comp": "ALA", "atom": "CA", "el": "C", "xyz": pts[1]},
        {"group": "ATOM", "chain": "B", "resnum": 1, "comp": "ALA", "atom": "C", "el": "C", "xyz": pts[2]},
    ]
    for idx, (phi, _psi) in enumerate(torsions[1:], 2):
        prev_psi = math.radians(torsions[idx - 2][1])
        n_xyz = _place(pts[-3], pts[-2], pts[-1], 1.33, math.radians(116.0), prev_psi)
        ca_xyz = _place(pts[-2], pts[-1], n_xyz, 1.46, math.radians(121.0), math.pi)
        c_xyz = _place(pts[-1], n_xyz, ca_xyz, 1.52, math.radians(111.0), math.radians(phi))
        pts.extend([n_xyz, ca_xyz, c_xyz])
        atoms.extend(
            [
                {"group": "ATOM", "chain": "B", "resnum": idx, "comp": "ALA", "atom": "N", "el": "N", "xyz": n_xyz},
                {"group": "ATOM", "chain": "B", "resnum": idx, "comp": "ALA", "atom": "CA", "el": "C", "xyz": ca_xyz},
                {"group": "ATOM", "chain": "B", "resnum": idx, "comp": "ALA", "atom": "C", "el": "C", "xyz": c_xyz},
            ]
        )
    return atoms


def _write_pdb(path: Path, atoms: list[dict]) -> None:
    lines = []
    for idx, a in enumerate(atoms, 1):
        x, y, z = a["xyz"]
        lines.append(
            f"ATOM  {idx:5d}  {a['atom']:<3s} {a['comp']:>3s} {a['chain']:1s}{a['resnum']:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 50.00           {a['el']:>2s}"
        )
    lines.append("END")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_globularity_metrics_and_m2_rod_rejection(tmp_path: Path) -> None:
    design_dir = str(REPO_ROOT / "scripts" / "design")
    if design_dir not in sys.path:
        sys.path.insert(0, design_dir)
    import n624_wave10_colab_scorer as cs  # noqa: E402

    # 1) Synthetic single-helix rod vs compact multi-segment bundle
    rod_atoms = _build_nerf_backbone([(-60.0, -45.0)] * 48)
    g_rod = cc.compute_globularity_metrics(rod_atoms, chain_id="B")
    assert g_rod["rg_norm"] > 2.70
    assert g_rod["n_ss_segments"] == 1
    assert g_rod["max_single_helix_frac"] > 0.55
    assert g_rod["globularity_ok"] == 0

    bundle_torsions = [(-60.0, -45.0)] * 12 + [(90.0, 90.0)] * 3 + [(-60.0, -45.0)] * 12 + [(90.0, 90.0)] * 3 + [(-60.0, -45.0)] * 12
    bundle_atoms = _build_nerf_backbone(bundle_torsions)
    g_bundle = cc.compute_globularity_metrics(bundle_atoms, chain_id="B")
    assert g_bundle["rg_norm"] <= 2.70
    assert g_bundle["n_ss_segments"] >= 2
    assert g_bundle["max_single_helix_frac"] <= 0.55
    assert g_bundle["globularity_ok"] == 1

    # 2) filter_and_dedup_colab_m2 rejects single-helix rod via PDB or TSV globularity_ok=0
    rod_pdb = tmp_path / "passing_pdbs" / "rod_sol1.pdb"
    bundle_pdb = tmp_path / "passing_pdbs" / "bundle_sol1.pdb"
    rod_pdb.parent.mkdir(parents=True)
    _write_pdb(rod_pdb, rod_atoms)
    _write_pdb(bundle_pdb, bundle_atoms)

    good_seq = "DEFGKLMQRSVWYDEFGKLM"
    rows = [
        {
            "design_id": "rod_sol1",
            "parent_backbone_id": "bb_rod",
            "sequence": good_seq,
            "full_bare_ok": "1",
            "directed_term_ok": "1",
            "glycan_clear_ok": "1",
            "mpnn_conf": "0.95",
            "rel_pdb_path": "passing_pdbs/rod_sol1.pdb",
        },
        {
            "design_id": "rod_tsv_flagged",
            "parent_backbone_id": "bb_rod_tsv",
            "sequence": good_seq,
            "full_bare_ok": "1",
            "directed_term_ok": "1",
            "glycan_clear_ok": "1",
            "globularity_ok": "0",
            "mpnn_conf": "0.92",
            "rel_pdb_path": "passing_pdbs/bundle_sol1.pdb",
        },
        {
            "design_id": "bundle_sol1",
            "parent_backbone_id": "bb_bundle",
            "sequence": good_seq,
            "full_bare_ok": "1",
            "directed_term_ok": "1",
            "glycan_clear_ok": "1",
            "mpnn_conf": "0.55",
            "rel_pdb_path": "passing_pdbs/bundle_sol1.pdb",
        },
    ]
    kept = cs.filter_and_dedup_colab_m2(rows, colab_dir=tmp_path, max_shortlist=40)
    assert [r["design_id"] for r in kept] == ["bundle_sol1"]
    assert int(kept[0]["globularity_ok"]) == 1

    # 3) Worker enforces globularity_ok==1 in both m2_pass and retain_bb
    worker_src = (COLAB_SCRIPTS / "colab_m2_worker.py").read_text(encoding="utf-8")
    assert 'cc.compute_globularity_metrics(holo_atoms, chain_id="B")' in worker_src
    assert 'int(glob["globularity_ok"]) == 1' in worker_src


def test_stop_swarm_sentinel_halts_without_provisioning_vm(tmp_path: Path) -> None:
    """Presence of STOP_SWARM in out_dir must cleanly short-circuit run_shard_on_colab with zero VM calls."""
    (tmp_path / "STOP_SWARM").write_text("circuit breaker triggered\n", encoding="utf-8")
    in_tar = tmp_path / "m2_inputs.tar.gz"
    in_tar.write_bytes(b"tar")
    worker = tmp_path / "worker.py"
    worker.write_text("print(1)\n", encoding="utf-8")
    shard = {"session_name": "test-stopped-shard", "shard_id": 0, "track": "m2", "seed": 1, "count": 5}

    calls: list[list[str]] = []
    with patch.object(swarm.subprocess, "run", side_effect=lambda *a, **kw: calls.append(list(a[0]))):
        res = swarm.run_shard_on_colab(
            shard, input_tar=in_tar, worker_script=worker, out_dir=tmp_path, stagger_sec=10.0,
        )
    assert res["status"] == "STOPPED"
    assert res["reason"] == "STOP_SWARM"
    assert calls == []
    assert swarm.has_stop_swarm_sentinel(tmp_path) is True


def _write_synthetic_multichain_cif(path: Path, atom_rows: list[tuple[str, int, str, str, str, np.ndarray]]) -> None:
    lines = [
        "data_syn",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_asym_id",
    ]
    for aid, (ch, resnum, comp, atom, el, xyz) in enumerate(atom_rows, 1):
        lines.append(
            f"ATOM {aid} {el} {atom} {comp} {ch} {resnum} "
            f"{xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} {resnum} {ch}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_residue_bb(ch: str, resnum: int, comp: str, origin: np.ndarray) -> list[tuple[str, int, str, str, str, np.ndarray]]:
    """Build contiguous peptide backbone (N, CA, C, O) advancing +3.8 A along X per residue."""
    return [
        (ch, resnum, comp, "N", "N", origin + np.array([0.0, 0.0, 0.0])),
        (ch, resnum, comp, "CA", "C", origin + np.array([1.45, 0.0, 0.0])),
        (ch, resnum, comp, "C", "C", origin + np.array([2.50, 0.0, 0.0])),
        (ch, resnum, comp, "O", "O", origin + np.array([2.50, 1.23, 0.0])),
    ]


def test_write_clean_m2_pdb_splits_discontinuous_segments_and_ter(tmp_path: Path) -> None:
    """Discontinuous Chain A segments must split into `A, C, D, ...` with `TER` and zero fake peptide bonds across gaps."""
    # 10 discontinuous segments separated by ~25 A gaps (matching m2_sushi345_crop geometry) + 5-aa Chain B binder
    seg_starts = [299, 322, 347, 379, 432, 473, 496, 537, 666, 710]
    rows: list[tuple[str, int, str, str, str, np.ndarray]] = []
    for s_idx, r0 in enumerate(seg_starts):
        seg_origin = np.array([0.0, float(s_idx) * 25.0, 0.0])
        for k in range(3):
            rows.extend(_make_residue_bb("A", r0 + k, "ALA", seg_origin + np.array([k * 3.8, 0.0, 0.0])))
    for k in range(1, 6):
        rows.extend(_make_residue_bb("B", k, "LEU", np.array([k * 3.8, -15.0, 10.0])))

    cif_p = tmp_path / "m2_10seg.cif"
    out_pdb = tmp_path / "m2_10seg_clean.pdb"
    _write_synthetic_multichain_cif(cif_p, rows)

    self_seq, b_len = m2_worker._write_clean_m2_pdb(cc, cif_p, out_pdb)
    assert self_seq == "LLLLL"
    assert b_len == 5

    pdb_lines = out_pdb.read_text(encoding="utf-8").splitlines()
    ter_lines = [ln for ln in pdb_lines if ln.startswith("TER")]
    assert len(ter_lines) == 11  # 10 target segments + 1 binder Chain B
    assert pdb_lines[-1] == "END"

    parsed = cc.parse_pdb_atoms_text("\n".join(pdb_lines))
    chains_seen = list(dict.fromkeys(str(a["chain"]) for a in parsed))
    assert chains_seen == ["A", "C", "D", "E", "F", "G", "H", "I", "J", "K", "B"]

    # Zero fake peptide bonds across gaps: every consecutive residue within any chain has C(i)-N(i+1) <= 2.0 A
    by_ch_res: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    for a in parsed:
        by_ch_res.setdefault((str(a["chain"]), int(a["resnum"])), {})[str(a["atom"])] = np.asarray(a["xyz"])
    for ch in chains_seen:
        rnums = sorted(r for c, r in by_ch_res if c == ch)
        assert rnums == list(range(1, len(rnums) + 1))
        for r1, r2 in zip(rnums, rnums[1:]):
            d_cn = float(np.linalg.norm(by_ch_res[(ch, r1)]["C"] - by_ch_res[(ch, r2)]["N"]))
            assert d_cn <= 2.0, f"Fake peptide bond in chain {ch} ({r1}->{r2}): {d_cn:.2f} A"

    # Also catches geometric gap even if residue numbers were sequentially renumbered 1..6
    renum_rows: list[tuple[str, int, str, str, str, np.ndarray]] = []
    for k in range(3):
        renum_rows.extend(_make_residue_bb("A", k + 1, "ALA", np.array([k * 3.8, 0.0, 0.0])))
    for k in range(3):
        renum_rows.extend(_make_residue_bb("A", k + 4, "ALA", np.array([k * 3.8, 22.0, 0.0])))
    renum_rows.extend(_make_residue_bb("B", 1, "VAL", np.array([0.0, -10.0, 0.0])))
    cif_renum = tmp_path / "m2_renum_gap.cif"
    pdb_renum = tmp_path / "m2_renum_gap.pdb"
    _write_synthetic_multichain_cif(cif_renum, renum_rows)
    m2_worker._write_clean_m2_pdb(cc, cif_renum, pdb_renum)
    renum_chains = list(dict.fromkeys(str(a["chain"]) for a in cc.parse_pdb_atoms_text(pdb_renum.read_text(encoding="utf-8"))))
    assert renum_chains == ["A", "C", "B"]

    # Verify downstream project_m2_crop_binder_to_arm2 locates Sushi4 on a non-A split target chain (e.g. Chain C)
    arm2_cif = REPO_ROOT / "colab" / "inputs" / "arm2_a3g3f_model.cif"
    if arm2_cif.exists():
        design_dir = str(REPO_ROOT / "scripts" / "design")
        if design_dir not in sys.path:
            sys.path.insert(0, design_dir)
        import n624_wave10_colab_scorer as cs  # noqa: E402

        arm2_atoms = cc.parse_struct_heavy_atoms(arm2_cif)
        s4_atoms = [a for a in arm2_atoms if str(a["chain"]) == "A" and cc.ARM2_S4_RANGE[0] <= int(a["resnum"]) <= cc.ARM2_S4_RANGE[1]]
        shift = np.array([5.0, -8.0, 4.0])
        multi_lines = [
            cc.format_pdb_line(1, "CA", "GLY", "A", 1, np.array([0.0, 0.0, 0.0]), "C"),
            "TER       2      GLY A   1",
        ]
        ser = 3
        for a in s4_atoms:
            multi_lines.append(
                cc.format_pdb_line(ser, a["atom"], a["comp"], "C", int(a["resnum"]) - cc.ARM2_S4_RANGE[0] + 1, np.asarray(a["xyz"]) + shift, a["el"])
            )
            ser += 1
        multi_lines.append(f"TER   {ser:5d}      ALA C  63")
        ser += 1
        multi_lines.append(cc.format_pdb_line(ser, "CA", "ALA", "B", 1, np.array([10.0, 10.0, 10.0]) + shift, "C"))
        multi_lines.append("END")
        multi_pdb = tmp_path / "multi_seg_s4_on_C.pdb"
        multi_pdb.write_text("\n".join(multi_lines) + "\n", encoding="utf-8")
        rmsd = cs.project_m2_crop_binder_to_arm2(multi_pdb, arm2_atoms, tmp_path / "projected_arm2.pdb")
        assert rmsd < 0.01


def test_soluble_mpnn_extracts_chain_b_with_multichain_and_length_collision(tmp_path: Path) -> None:
    """SolubleMPNN parser must extract binder Chain B even with >2 chains and exact 82-aa target/binder length collision."""
    # 10 target chains (A, C..K) where chain I is 82 aa (like Sushi4 segment 537..618) + binder Chain B also 82 aa!
    target_seqs = {
        "A": "A" * 16,
        "C": "D" * 16,
        "D": "E" * 20,
        "E": "F" * 9,
        "F": "G" * 17,
        "G": "H" * 8,
        "H": "I" * 5,
        "I": "K" * 82,  # Exact length collision with 82-aa binder!
        "J": "L" * 24,
        "K": "M" * 7,
    }
    native_b = "Q" * 82
    des_b1 = "R" * 41 + "S" * 41
    des_b2 = "T" * 41 + "V" * 41

    # Write matching 11-chain PDB in PDB order (A, C..K, B)
    pdb_p = tmp_path / "m2_collide.pdb"
    pdb_lines: list[str] = []
    ser = 1
    aa1_to_3 = cc.AA1_TO_3
    for ch, seq in list(target_seqs.items()) + [("B", native_b)]:
        for idx, aa in enumerate(seq, 1):
            pdb_lines.append(
                cc.format_pdb_line(ser, "CA", aa1_to_3[aa], ch, idx, np.array([float(idx), 0.0, 0.0]), "C")
            )
            ser += 1
        pdb_lines.append(f"TER   {ser:5d}      ALA {ch}{len(seq):4d}")
        ser += 1
    pdb_lines.append("END")
    pdb_p.write_text("\n".join(pdb_lines) + "\n", encoding="utf-8")

    # Case 1: LigandMPNN outputs chains in PDB appearance order (A, C..K, B)
    out1 = tmp_path / "mpnn_pdb_order"
    fa1 = out1 / "seqs" / f"{pdb_p.stem}.fa"
    fa1.parent.mkdir(parents=True)
    order_pdb = list(target_seqs.keys()) + ["B"]
    nat_line_1 = ":".join(target_seqs[c] if c != "B" else native_b for c in order_pdb)
    d1_line_1 = ":".join(target_seqs[c] if c != "B" else des_b1 for c in order_pdb)
    d2_line_1 = ":".join(target_seqs[c] if c != "B" else des_b2 for c in order_pdb)
    fa1.write_text(
        f">m2_collide, T=0.15\n{nat_line_1}\n"
        f">m2_collide, id=1, T=0.15, overall_confidence=0.62\n{d1_line_1}\n"
        f">m2_collide, id=2, T=0.15, overall_confidence=0.71\n{d2_line_1}\n",
        encoding="utf-8",
    )
    parsed_1 = m2_worker._parse_soluble_mpnn_fasta(fa1, out_dir=out1, pdb_path=pdb_p, binder_len=82)
    assert [x["sequence"] for x in parsed_1] == [des_b2, des_b1]
    assert all(x["sequence"] != target_seqs["I"] for x in parsed_1)

    # Case 2: LigandMPNN outputs chains in alphabetical order (A, B, C..K)
    out2 = tmp_path / "mpnn_alpha_order"
    fa2 = out2 / "seqs" / f"{pdb_p.stem}.fa"
    fa2.parent.mkdir(parents=True)
    order_alpha = sorted(order_pdb)
    nat_line_2 = ":".join(target_seqs[c] if c != "B" else native_b for c in order_alpha)
    d1_line_2 = ":".join(target_seqs[c] if c != "B" else des_b1 for c in order_alpha)
    fa2.write_text(
        f">m2_collide, T=0.15\n{nat_line_2}\n"
        f">m2_collide, id=1, T=0.15, overall_confidence=0.68\n{d1_line_2}\n",
        encoding="utf-8",
    )
    parsed_2 = m2_worker._parse_soluble_mpnn_fasta(fa2, out_dir=out2, pdb_path=pdb_p, binder_len=82)
    assert [x["sequence"] for x in parsed_2] == [des_b1]

    # Case 3: Missing PDB fallback — redesigned-chain diff detection still resolves Chain B over colliding target I
    parsed_3 = m2_worker._parse_soluble_mpnn_fasta(fa1, out_dir=out1, pdb_path=tmp_path / "missing.pdb", binder_len=82)
    assert [x["sequence"] for x in parsed_3] == [des_b2, des_b1]


def test_m2_sushi4_bsa_calculation_and_1100_gate() -> None:
    """Verify `compute_m2_sushi4_bsa` accuracy and `>= 1100.0 A^2` enforcement in `m2_gates_pass` & `m2_shortlist_keep`."""
    # 1. Synthetic Sushi4 patch (res 549..588, 8x5 grid) vs separated, sparse, and large tightly packed binders
    s4_atoms: list[dict] = []
    for idx in range(40):
        resnum = 549 + idx
        row = idx // 8
        col = idx % 8
        for z_off, aname in ((0.0, "N"), (1.5, "CA"), (3.0, "C"), (4.5, "CB")):
            s4_atoms.append({
                "chain": "A", "resnum": resnum, "comp": "ALA", "atom": aname, "el": "C",
                "xyz": np.array([col * 3.8, row * 3.8, z_off]),
            })
    # Add non-Sushi4 Chain A atoms (res 400) that must be ignored when sushi4_range=(549, 611)
    non_s4_atom = {"chain": "A", "resnum": 400, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([0.0, 0.0, 50.0])}
    target_all = s4_atoms + [non_s4_atom]

    # Far binder (near res 400, 45 A away from Sushi4) -> BSA against Sushi4 must be 0.0
    far_binder = [
        {"chain": "B", "resnum": 1, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([0.0, 0.0, 53.5])},
    ]
    assert cc.compute_m2_sushi4_bsa(far_binder, target_all) == 0.0
    assert cc.compute_m2_sushi4_bsa([], target_all) == 0.0

    # Sparse contact (2 atoms near Sushi4) -> small positive BSA < 1100
    sparse_binder = [
        {"chain": "B", "resnum": 1, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([3.8, 3.8, 8.2])},
        {"chain": "B", "resnum": 2, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([7.6, 3.8, 8.2])},
    ]
    bsa_sparse = cc.compute_m2_sushi4_bsa(sparse_binder, target_all)
    assert 0.0 < bsa_sparse < 1100.0

    # Large complementary patch packed 3.6 A above the Sushi4 slab -> BSA >= 1100 A^2
    large_binder = [
        {
            "chain": "B", "resnum": i + 1, "comp": "LEU", "atom": a["atom"], "el": "C",
            "xyz": a["xyz"] + np.array([0.0, 0.0, 8.1]),
        }
        for i, a in enumerate(s4_atoms)
    ]
    bsa_large = cc.compute_m2_sushi4_bsa(large_binder, target_all)
    assert bsa_large >= 1100.0

    # 2. Gate flags enforce sushi4_bsa >= 1100.0 in BOTH m2_gates_pass and m2_shortlist_keep
    base_ev = {
        "full_bare_clash_25A": 0,
        "full_bare_clash_3A": 0,
        "a3g3f_glycan_clash_3A": 0,
        "min_dist_n624_nd2": 12.0,
        "directed_term_ok": 1,
        "sushi4_bsa": 1099.9,
    }
    good_glob = {"globularity_ok": 1}

    f_low = m2_worker.evaluate_m2_gate_flags(base_ev, good_glob)
    assert f_low["sushi4_bsa_ok"] == 0
    assert f_low["m2_gates_pass"] == 0
    assert f_low["m2_shortlist_keep"] == 0

    f_pass = m2_worker.evaluate_m2_gate_flags({**base_ev, "sushi4_bsa": 1100.0}, good_glob)
    assert f_pass["sushi4_bsa_ok"] == 1
    assert f_pass["m2_gates_pass"] == 1
    assert f_pass["m2_shortlist_keep"] == 1

    # Custom threshold override
    f_custom = m2_worker.evaluate_m2_gate_flags(base_ev, good_glob, min_sushi4_bsa=900.0)
    assert f_custom["sushi4_bsa_ok"] == 1
    assert f_custom["m2_gates_pass"] == 1

    # Env var wiring in worker and swarm
    worker_src = (COLAB_SCRIPTS / "colab_m2_worker.py").read_text(encoding="utf-8")
    assert 'os.environ.get("W10_M2_MIN_SUSHI4_BSA", "1100.0")' in worker_src
    swarm_src = (COLAB_SCRIPTS / "run_colab_swarm.py").read_text(encoding="utf-8")
    assert '"W10_M2_MIN_SUSHI4_BSA"' in swarm_src


def test_run_soluble_mpnn_custom_ckpt_forwarding(tmp_path: Path) -> None:
    """Verify `_run_soluble_mpnn` forwards custom `sol_ckpt`/`sc_ckpt` paths while preserving Colab defaults."""
    pdb_p = tmp_path / "bb1.pdb"
    pdb_p.write_text(
        cc.format_pdb_line(1, "CA", "ALA", "A", 1, [0.0, 0.0, 0.0], "C") + "\n"
        + cc.format_pdb_line(2, "CA", "LEU", "B", 1, [5.0, 0.0, 0.0], "C") + "\nEND\n",
        encoding="utf-8",
    )
    custom_sol = tmp_path / "weights" / "solublempnn_v_48_020.pt"
    custom_sc = tmp_path / "weights" / "ligandmpnn_sc_v_32_002_16.pt"
    custom_sol.parent.mkdir(parents=True)
    custom_sol.write_bytes(b"sol")
    custom_sc.write_bytes(b"sc")

    seen_cmds: list[list[str]] = []

    def _fake_run_cmd(cmd, *, cwd=None, env=None, log_path=None):
        seen_cmds.append(list(cmd))
        out_dir = Path(cmd[cmd.index("--out_folder") + 1])
        fa = out_dir / "seqs" / f"{pdb_p.stem}.fa"
        fa.parent.mkdir(parents=True, exist_ok=True)
        fa.write_text(">bb1, T=0.15\nA:L\n>bb1, id=1, overall_confidence=0.80\nA:V\n", encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    with patch.object(m2_worker, "run_cmd", side_effect=_fake_run_cmd):
        # 1. Custom server checkpoints
        res1 = m2_worker._run_soluble_mpnn(
            mpnn_py=Path("/usr/bin/python3"),
            mpnn_dir=tmp_path / "mpnn",
            pdb_path=pdb_p,
            out_dir=tmp_path / "out_custom",
            binder_len=1,
            seed=7,
            sol_ckpt=custom_sol,
            sc_ckpt=custom_sc,
        )
        assert res1[0]["sequence"] == "V"
        cmd1 = seen_cmds[0]
        assert cmd1[cmd1.index("--checkpoint_soluble_mpnn") + 1] == str(custom_sol)
        assert "--pack_side_chains" in cmd1
        assert cmd1[cmd1.index("--checkpoint_path_sc") + 1] == str(custom_sc)

        # 2. Default Colab checkpoints when omitted
        m2_worker._run_soluble_mpnn(
            mpnn_py=Path("/usr/bin/python3"),
            mpnn_dir=tmp_path / "mpnn",
            pdb_path=pdb_p,
            out_dir=tmp_path / "out_default",
            binder_len=1,
            seed=7,
        )
        cmd2 = seen_cmds[1]
        assert cmd2[cmd2.index("--checkpoint_soluble_mpnn") + 1] == "./model_params/solublempnn_v_48_020.pt"
        assert "--pack_side_chains" not in cmd2


def test_cavity1_full_12sugar_crop_and_inert_shell_mode(tmp_path: Path) -> None:
    """Verify --cavity1-fullgly (all 12 A3G3F sugars <=384 tokens) and --cavity1-inert-shell (non-Sushi4 SER backbone)."""
    fb_cif = REPO_ROOT / "colab" / "inputs" / "full_bare_model.cif"
    a2_cif = REPO_ROOT / "colab" / "inputs" / "arm2_a3g3f_model.cif"
    if not (fb_cif.exists() and a2_cif.exists()):
        pytest.skip("full_bare_model.cif / arm2_a3g3f_model.cif not staged locally")

    out_dir = tmp_path / "cav1_crops"
    rc = prep_m2.main([
        "--full-bare-cif", str(fb_cif),
        "--arm2-a3g3f-cif", str(a2_cif),
        "--out-dir", str(out_dir),
        "--cavity1-fullgly",
        "--cavity1-inert-shell",
    ])
    assert rc == 0

    real_cif = out_dir / "m2_sushi345_fullgly_cavity1_crop.cif"
    real_map = json.loads((out_dir / "m2_sushi345_fullgly_cavity1_crop_map.json").read_text(encoding="utf-8"))
    inert_cif = out_dir / "m2_sushi345_fullgly_cavity1_inert_crop.cif"
    inert_map = json.loads((out_dir / "m2_sushi345_fullgly_cavity1_inert_crop_map.json").read_text(encoding="utf-8"))

    # 1) Real-seq Cavity-1 + all 12 A3G3F sugars
    assert real_map["n_crop_residues"] <= 156
    assert real_map["n_glycan_heavy_atoms"] == 146
    assert real_map["n_glycan_chains"] == 12
    assert real_map["n_struct_conn_bonds"] == 12
    assert real_map["binder_seg_range"] == [62, 82]
    assert real_map["max_total_tokens_with_binder"] <= 384
    assert real_map["hotspot_full_bare"] == [558, 559, 592, 607, 608, 609]
    assert real_map["hotspot_uniprot"] == [583, 584, 617, 632, 633, 634]
    assert real_map["inert_shell_aa"] is None
    assert real_map["n_inert_shell_residues"] == 0

    real_txt = real_cif.read_text(encoding="utf-8")
    assert "MAN MAN 'D-SACCHARIDE, ALPHA LINKING'" in real_txt
    assert "FUC FUC 'L-SACCHARIDE, ALPHA LINKING'" in real_txt
    conn_lines = [ln for ln in real_txt.splitlines() if ln.startswith("covale covale")]
    assert len(conn_lines) == 12
    assert "A 599 A ND2 ASN 599 1_555 C 1 C C1 NAG" in conn_lines[0]
    assert "K 1 K O4 NAG . 1_555 N 1 N C1 GAL" in conn_lines[-1]

    real_rows = _parse_annotated_atom_site(real_cif)
    real_a = [r for r in real_rows if r["label_asym_id"] == "A"]
    real_b = [r for r in real_rows if r["label_asym_id"] == "B"]
    real_gly = [r for r in real_rows if r["label_asym_id"] in set(prep_m2.FULL_A3G3F_GLYCAN_CHAINS)]
    assert len(real_gly) == 146
    assert real_b[0]["annotation_expsegmin_1_residue"] == "62"
    assert real_b[0]["annotation_expsegmax_1_residue"] == "82"
    real_hot = sorted({int(r["label_seq_id"]) for r in real_a if r["condition_hotspot_1_atom"] == "True"})
    assert real_hot == [558, 559, 592, 607, 608, 609]

    # 2) Inert-SER shell Cavity-1 + all 12 A3G3F sugars
    assert inert_map["n_crop_residues"] == real_map["n_crop_residues"]
    assert inert_map["n_glycan_heavy_atoms"] == 146
    assert inert_map["n_struct_conn_bonds"] == 12
    assert inert_map["max_total_tokens_with_binder"] <= 384
    assert inert_map["inert_shell_aa"] == "SER"
    assert inert_map["n_inert_shell_residues"] == real_map["n_crop_residues"] - 63  # 63 Sushi4 residues stay native

    inert_rows = _parse_annotated_atom_site(inert_cif)
    inert_a = [r for r in inert_rows if r["label_asym_id"] == "A"]
    inert_shell = [r for r in inert_a if not (549 <= int(r["label_seq_id"]) <= 611)]
    inert_s4 = [r for r in inert_a if 549 <= int(r["label_seq_id"]) <= 611]
    real_s4 = [r for r in real_a if 549 <= int(r["label_seq_id"]) <= 611]

    assert len(inert_shell) > 0
    for r in inert_shell:
        assert r["label_comp_id"] == "SER"
        assert r["condition_sequence_1_residue"] == "SER"
        assert r["condition_index_1_residue"] == "True"
        assert r["condition_hotspot_1_atom"] == "False"
        assert r["condition_CoordinateGroup_1_atom"] == "1"
        assert r["label_atom_id"] in {"N", "CA", "C", "O"}

    # Sushi4 (549..611) is 100% identical (native sequence, sidechains, and Cavity-1 hotspots)
    assert len(inert_s4) == len(real_s4)
    assert [(r["label_seq_id"], r["label_comp_id"], r["label_atom_id"], r["condition_hotspot_1_atom"]) for r in inert_s4] == [
        (r["label_seq_id"], r["label_comp_id"], r["label_atom_id"], r["condition_hotspot_1_atom"]) for r in real_s4
    ]

    # 3) Budget & validation guards
    with pytest.raises(ValueError, match="max_total_tokens"):
        prep_m2.build_m2_sushi345_crop(
            fb_cif,
            tmp_path / "overflow",
            arm2_a3g3f_cif=a2_cif,
            radius_a=10.0,
            max_residues=156,
            seg_min=62,
            seg_max=82,
            include_full_glycan=True,
            max_total_tokens=300,
            stem="overflow_crop",
        )
    with pytest.raises(ValueError, match="inert_shell_aa"):
        prep_m2.build_m2_sushi345_crop(
            fb_cif,
            tmp_path / "bad_inert",
            arm2_a3g3f_cif=a2_cif,
            radius_a=10.0,
            max_residues=156,
            include_full_glycan=True,
            inert_shell_aa="ZZZ",
            stem="bad_inert_crop",
        )




