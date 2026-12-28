#!/usr/bin/env python3
"""Unit tests for H100/A100 multi-VM sharding, multi-arm Ca2+, AF2 homodimer/multimer pre-filters, and Protenix 4-control calibration."""
from __future__ import annotations

import argparse
import base64
import inspect
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(SCRIPTS_DIR), str(HALL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_optionC_m2_worker as worker  # noqa: E402
import run_wave11_colab_protenix_cal as ptx  # noqa: E402
import run_wave11_optionC_colab as optc  # noqa: E402
from af3_hall import structure  # noqa: E402


def test_gpu_priority_high_mem_and_shard_isolation() -> None:
    """Verify A100,L4 default priority, NO redundant --high-mem on A100 by default, VRAM batch ladder, and shard isolation."""
    assert optc.parse_gpu_priority(None) == ["A100", "L4"]
    assert optc.parse_gpu_priority("h100, a100, H100") == ["H100", "A100"]
    with pytest.raises(ValueError):
        optc.parse_gpu_priority("V100")

    c_h100 = optc.build_colab_provision_cmd(optc.DEFAULT_COLAB_BIN, Path("/tmp/c1.json"), "s1", "H100")
    c_a100 = optc.build_colab_provision_cmd(optc.DEFAULT_COLAB_BIN, Path("/tmp/c2.json"), "s2", "A100")
    c_a100_hm = optc.build_colab_provision_cmd(optc.DEFAULT_COLAB_BIN, Path("/tmp/c2.json"), "s2", "A100", high_mem=True)
    c_l4 = optc.build_colab_provision_cmd(optc.DEFAULT_COLAB_BIN, Path("/tmp/c3.json"), "s3", "L4")
    assert "--high-mem" not in c_h100
    assert "--high-mem" not in c_a100
    assert "--high-mem" in c_a100_hm
    assert "--high-mem" not in c_l4

    # VRAM-scaled RFD4 batch_size ladder
    assert worker.select_rfd4_batch_ladder(40.0) == (8, 4, 2, 1)
    assert worker.select_rfd4_batch_ladder(36.0) == (8, 4, 2, 1)
    assert worker.select_rfd4_batch_ladder(24.0) == (4, 2, 1)
    assert worker.select_rfd4_batch_ladder(20.0) == (4, 2, 1)
    assert worker.select_rfd4_batch_ladder(16.0) == (2, 1)
    assert worker.select_rfd4_batch_ladder(0.0) == (2, 1)

    s1 = optc.make_shard_session_name("di", "s1", pid=1234, ts=9999)
    s2 = optc.make_shard_session_name("di", "s2", pid=1234, ts=9999)
    s3 = optc.make_shard_session_name("ca2", "s1", pid=1234, ts=9999)
    assert len({s1, s2, s3}) == 3
    assert s1.startswith("w11c_di_s1_")


def test_multi_arm_ca2_manifest_cifs_and_bundle(tmp_path: Path) -> None:
    """Verify GAL M & L clean arms emitted (29-col CIF, 0 clashes), GAL N rejected, and bundle packs both arms."""
    c0_dir = REPO_ROOT / "glyco_binders" / "inputs" / "wave11_optionC_stageC0"
    man = json.loads((c0_dir / "optionC_track3_ca2_manifest.json").read_text(encoding="utf-8"))
    assert man["clean_arms"] == ["M", "L"]
    assert "N" in man["rejected_arms"]

    for arm in ("M", "L"):
        arm_cif = c0_dir / f"optionC_ca2_arm{arm}_s4s5_549_726_a3g3f.cif"
        assert arm_cif.exists(), f"Missing clean arm CIF: {arm_cif}"
        cx = structure.load_structure(arm_cif, target_chain="A", binder_chain="B")
        raw_b = cx.all_chains["B"]
        keep_r = [i for i, rn in enumerate(raw_b.resnames) if rn != "UNK"]
        r_map = {old: new for new, old in enumerate(keep_r)}
        keep_a = [k for k in range(len(raw_b.xyz)) if int(raw_b.atom_res[k]) in r_map and np.all(np.isfinite(raw_b.xyz[k]))]
        ch_b = structure.ChainAtoms(
            "B",
            [raw_b.resnames[i] for i in keep_r],
            [raw_b.resids[i] for i in keep_r],
            [raw_b.atom_names[k] for k in keep_a],
            [raw_b.elements[k] for k in keep_a],
            raw_b.xyz[keep_a],
            np.array([r_map[int(raw_b.atom_res[k])] for k in keep_a], dtype=np.int64),
        )
        gly_map = {c: cx.all_chains[c] for c in optc.A3G3F_CHAINS if c in cx.all_chains}
        sc = optc.score_optionc_ca2_backbone(ch_b, cx.all_chains["A"], gly_map, cx.all_chains["O"].xyz, winner_gal=arm)
        assert sc["n_ca_prot_ligands"] == 5
        assert sc["gal_o3_o4_ok"] is True
        assert sc["winner_gal_clash_22A"] == 0
        assert sc["other_sugar_clash_25A"] == 0

    bmeta = optc.build_stage_c1_bundle(
        c0_dir, optc.DEFAULT_FULL_BARE_CIF, tmp_path / "b.tar.gz",
        track="all", ca2_arm="all", shard_id="s2",
    )
    assert "inputs/optionC_ca2_armM_s4s5_549_726_a3g3f.cif" in bmeta["members"]
    assert "inputs/optionC_ca2_armL_s4s5_549_726_a3g3f.cif" in bmeta["members"]

    with pytest.raises(ValueError):
        optc.build_stage_c1_bundle(c0_dir, optc.DEFAULT_FULL_BARE_CIF, tmp_path / "bad.tar.gz", track="ca2", ca2_arm="N")


def test_af2_homodimer_and_multimer_hoisting_and_filtering(tmp_path: Path) -> None:
    """Verify hoisted AF2 homodimer + AF2-Multimer M2 drivers, target Chain A extraction, and filter gates."""
    hd_src = inspect.getsource(worker.run_open_af2_homodimer_batch)
    assert hd_src.index("mk_afdesign_model(") < hd_src.index("for j in jobs:")
    assert "use_multimer=True" in hd_src
    assert 'key=lambda x: len(x["sequence"])' in hd_src
    assert "m.prep_inputs(length=L, copies=2)" in hd_src

    m2_src = inspect.getsource(worker.run_open_af2_multimer_m2_batch)
    assert m2_src.index("mk_afdesign_model(") < m2_src.index("for j in jobs:")
    assert 'protocol="binder"' in m2_src and "use_multimer=True" in m2_src
    assert "m.prep_inputs(pdb_filename=str(target_pdb), chain=\"A\", binder_len=L, use_binder_template=False)" in m2_src

    di_cif = optc.DEFAULT_STAGE_C0_DIR / "optionC_s4s5_549_726_a3g3f_m1.cif"
    n_a = worker.write_target_chain_a_pdb(di_cif, tmp_path / "target_a.pdb")
    assert n_a == 178  # 549..726 inclusive

    rows = [
        {"design_id": "di_pass", "track": "di", "sequence": "ADEFGHIKLMNQRTVWYADE" * 4, "apo_plddt": 91.0, "apo_ca_rmsd": 0.7, "hd_iptm": 0.14, "m2_iptm": 0.79, "m2_pae": 4.5, "pass_mode": "domain_insertion"},
        {"design_id": "di_hd_bad", "track": "di", "sequence": "ADEFGHIKLMNQRTVWYADE" * 4, "apo_plddt": 91.0, "apo_ca_rmsd": 0.7, "hd_iptm": 0.28, "m2_iptm": 0.79, "m2_pae": 4.5, "pass_mode": "domain_insertion"},
        {"design_id": "di_pae_bad", "track": "di", "sequence": "ADEFGHIKLMNQRTVWYADE" * 4, "apo_plddt": 91.0, "apo_ca_rmsd": 0.7, "hd_iptm": 0.14, "m2_iptm": 0.79, "m2_pae": 7.2, "pass_mode": "domain_insertion"},
        {"design_id": "comp_hd_bad", "track": "composite", "sequence": "WDEFGHIKLMNQRTVWYADE" * 6, "apo_plddt": 90.0, "apo_ca_rmsd": 0.8, "hd_iptm": 0.31, "pass_mode": "composite_pass"},
        {"design_id": "ca2_hd_bad", "track": "ca2", "sequence": "ADEFGHIKLMNQRTVWYADE" * 5, "apo_plddt": 90.0, "apo_ca_rmsd": 0.8, "hd_iptm": 0.26, "pass_mode": "ca2_pass"},
    ]
    filt = optc.filter_optionc_candidates(rows)
    assert [r["design_id"] for r in filt["domain_insertion"]] == ["di_pass"]
    assert filt["composite"] == []
    assert filt["ca2_motif"] == []


def test_protenix_4control_calibration_bundle_dry_check_and_scoring(tmp_path: Path) -> None:
    """Verify Deliverable B Protenix 4-control bundle, dry-check, chain_pair_iptm parsing, and PASS/FAIL gates."""
    args = argparse.Namespace(
        colab_bin=ptx.DEFAULT_COLAB_BIN,
        sushi4_fasta=ptx.DEFAULT_SUSHI4_FASTA,
        sushi4_msa_json=ptx.DEFAULT_SUSHI4_MSA_JSON,
        out_dir=tmp_path / "ptx_out",
        gpu="H100,A100",
        shard_id="cal1",
        model_name=ptx.DEFAULT_PROTENIX_MODEL,
        seed=101,
    )
    rep = ptx.run_dry_check(args)
    assert rep["status"] == "PROTENIX_CAL_DRY_CHECK_PASS"
    assert rep["gpu_priority"] == ["H100", "A100"]
    assert rep["a100_default_standard_shape_verified"] is True
    assert rep["zero_af3_bin_verified"] is True
    assert rep["bundle"]["n_tasks"] == 4
    assert "msas/sushi4/non_pairing.a3m" in rep["bundle"]["members"]
    assert "msas/sushi4/pairing.a3m" in rep["bundle"]["members"]

    # Simulate Protenix raw output directory with 14x14 chain_pair_iptm matrices
    raw_dir = tmp_path / "raw_ptx"
    scores_pass = {"WT_Gal3C": 0.82, "7A_ctl": 0.14, "T3_step10": 0.61, "T4_blank": 0.15}
    for ctl, gscore in scores_pass.items():
        d = raw_dir / f"ptx_cal_{ctl}" / "seed_101" / "predictions"
        d.mkdir(parents=True, exist_ok=True)
        mat = np.full((14, 14), 0.05, dtype=np.float64)
        mat[1, 12] = gscore
        mat[12, 1] = gscore
        mat[0, 1] = mat[1, 0] = 0.35
        (d / f"ptx_cal_{ctl}_seed_101_summary_confidence_sample_0.json").write_text(
            json.dumps({"iptm": gscore, "ptm": 0.85, "chain_pair_iptm": mat.tolist()}),
            encoding="utf-8",
        )
    v_pass = ptx.collect_and_evaluate_protenix_dir(raw_dir)
    assert v_pass["verdict"] == "PASS" and v_pass["calibration_pass"] is True
    assert v_pass["summary_scores"]["WT_Gal3C_gly_iptm"] == pytest.approx(0.82)
    assert v_pass["summary_scores"]["T3_minus_T4"] == pytest.approx(0.46)

    # Verify FAIL when broken covalent bond > 0 or margin <= 0.30
    v_fail_bond = ptx.evaluate_protenix_calibration(
        {
            "WT_Gal3C": {"glycan_iptm": 0.85, "n_broken_bonds": 1},
            "7A_ctl": {"glycan_iptm": 0.10, "n_broken_bonds": 0},
            "T3_step10": {"glycan_iptm": 0.65, "n_broken_bonds": 0},
            "T4_blank": {"glycan_iptm": 0.12, "n_broken_bonds": 0},
        }
    )
    assert v_fail_bond["verdict"] == "FAIL" and v_fail_bond["gates"]["zero_broken_bonds_pass"] is False

    v_fail_margin = ptx.evaluate_protenix_calibration(
        {
            "WT_Gal3C": {"glycan_iptm": 0.85, "n_broken_bonds": 0},
            "7A_ctl": {"glycan_iptm": 0.10, "n_broken_bonds": 0},
            "T3_step10": {"glycan_iptm": 0.40, "n_broken_bonds": 0},
            "T4_blank": {"glycan_iptm": 0.15, "n_broken_bonds": 0},
        }
    )
    assert v_fail_margin["verdict"] == "FAIL" and v_fail_margin["gates"]["t3_vs_t4_pass"] is False


def test_protenix_msa_hygiene_wt_gal3c_7a_masked_and_denovo_single_seq(tmp_path: Path) -> None:
    """Verify W10-02/W11-19 & W10-05: WT_Gal3C >1,000 rows, 7A_ctl masked '-' on all 7 Ala cols, T3/T4 N_MSA=1."""
    bmeta = ptx.build_protenix_cal_bundle(tmp_path / "ptx_msa")
    counts = bmeta["msa_row_counts"]
    assert counts["WT_Gal3C"] > 1000
    assert counts["7A_ctl"] == counts["WT_Gal3C"]
    assert counts["T3_step10"] == 1
    assert counts["T4_blank"] == 1

    msa_root = tmp_path / "ptx_msa" / "stage" / "msas"
    # Verify query-only pairing.a3m on all chains (0 cross-species pairedMsa)
    for ch in ("sushi4", "WT_Gal3C", "7A_ctl", "T3_step10", "T4_blank"):
        assert ptx.count_a3m_rows((msa_root / ch / "pairing.a3m").read_text(encoding="utf-8")) == 1

    # Verify 7A_ctl query row stays 7A_ctl while ALL homolog rows have '-' at all 7 Ala pocket columns
    lines_7a = [ln.strip() for ln in (msa_root / "7A_ctl" / "non_pairing.a3m").read_text(encoding="utf-8").splitlines() if ln.strip()]
    recs: list[str] = []
    buf: list[str] = []
    for ln in lines_7a:
        if ln.startswith(">"):
            if buf:
                recs.append("".join(buf))
                buf = []
        else:
            buf.append(ln)
    if buf:
        recs.append("".join(buf))
    assert len(recs) == counts["7A_ctl"]
    assert recs[0] == ptx.CONTROL_SEQUENCES["7A_ctl"]
    for idx in ptx.GAL3C_7A_MASK_IDX0:
        assert recs[0][idx] == "A"
    # Check every homolog row (1..N-1): match columns at GAL3C_7A_MASK_IDX0 MUST be '-'
    mask_set = set(ptx.GAL3C_7A_MASK_IDX0)
    for hseq in recs[1:]:
        match_cols = [ch for ch in hseq if not ch.islower()]
        assert len(match_cols) == len(ptx.CONTROL_SEQUENCES["7A_ctl"])
        for idx in mask_set:
            assert match_cols[idx] == "-", f"Unmasked 7A pocket col {idx} in homolog row!"


def test_provision_gpu_412_falls_through_same_attempt_and_sleeps_only_after_all_tiers() -> None:
    """Bug 1 regression: 412 on first GPU tier must NEVER break out of tier loop; falls through to A100/L4 in same attempt."""
    called_gpus: list[str] = []
    sleeps: list[float] = []

    def fake_runner_fallthrough(cmd, **kwargs):
        gpu = cmd[cmd.index("--gpu") + 1]
        called_gpus.append(gpu)
        if gpu == "H100":
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Error: HTTP 412 Too many assignments")
        return subprocess.CompletedProcess(cmd, 0, stdout="OK", stderr="")

    used = optc.provision_colab_gpu(
        optc.DEFAULT_COLAB_BIN, Path("/tmp/c.json"), "s1", ["H100", "A100", "L4"],
        max_attempts=3, runner=fake_runner_fallthrough, sleep_fn=sleeps.append,
    )
    assert used == "A100"
    assert called_gpus == ["H100", "A100"]
    assert sleeps == []

    # When ALL tiers hit 412, sleep 30s AFTER trying all tiers, then succeed on attempt 2
    called2: list[str] = []
    sleeps2: list[float] = []

    def fake_runner_all412(cmd, **kwargs):
        gpu = cmd[cmd.index("--gpu") + 1]
        called2.append(gpu)
        if len(called2) <= 2:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Too many active assignments (Precondition Failed)")
        return subprocess.CompletedProcess(cmd, 0, stdout="OK", stderr="")

    used2 = optc.provision_colab_gpu(
        optc.DEFAULT_COLAB_BIN, Path("/tmp/c.json"), "s2", ["A100", "L4"],
        max_attempts=3, runner=fake_runner_all412, sleep_fn=sleeps2.append,
    )
    assert used2 == "A100"
    assert called2 == ["A100", "L4", "A100"]
    assert sleeps2 == [30.0]

    # When tiers return Rich 503 tracebacks containing `except TooManyAssignmentsError:`, sleep 15s (not 30s!)
    called3: list[str] = []
    sleeps3: list[float] = []

    def fake_runner_503(cmd, **kwargs):
        gpu = cmd[cmd.index("--gpu") + 1]
        called3.append(gpu)
        if len(called3) <= 2:
            return subprocess.CompletedProcess(
                cmd, 1, stdout="",
                stderr="170 except TooManyAssignmentsError:\nColabRequestError: Service Unavailable",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="OK", stderr="")

    used3 = optc.provision_colab_gpu(
        optc.DEFAULT_COLAB_BIN, Path("/tmp/c.json"), "s3", ["A100", "L4"],
        max_attempts=3, runner=fake_runner_503, sleep_fn=sleeps3.append,
    )
    assert used3 == "A100"
    assert sleeps3 == [15.0]


def test_detached_launch_cmd_and_ssh_255_poll_retries() -> None:
    """Bug 2 regression: detached setsid launch + .exit_code trap + poll tolerating 5 consecutive transient SSH 255 errors."""
    launch = optc.build_detached_launch_cmd("/content/optC", "echo hello_gpu")
    assert "nohup setsid bash /content/optC/run_remote.sh" in launch
    assert "/content/optC/worker.log" in launch
    assert "/content/optC/worker.pid" in launch
    m = re.search(r"printf '%s' '([^']+)' \| base64 -d", launch)
    assert m is not None
    decoded = base64.b64decode(m.group(1)).decode("utf-8")
    assert "trap 'rc=$?; echo $rc > /content/optC/.exit_code' EXIT" in decoded
    assert "echo hello_gpu" in decoded

    # Verify Jupyter-kernel `colab exec` detached launcher (immune to SSH HTTP 429 & FD hang!)
    launch_py = optc.build_detached_launch_py("/content/optC", "echo hello_exec")
    assert "start_new_session=True, close_fds=True" in launch_py
    assert "__LAUNCHED_PID__=" in launch_py
    c_exec = optc.build_colab_exec_cmd(optc.DEFAULT_COLAB_BIN, Path("/tmp/c.json"), "s1", timeout_s=30.0)
    assert "exec" in c_exec and "--timeout" in c_exec and "ssh" not in c_exec

    # Tolerate 5 consecutive SSH 255 Broken pipe errors, then stream log, then finish with __EXIT_CODE__=0
    seq_responses = [
        subprocess.CompletedProcess([], 255, stdout="", stderr="client_loop: send disconnect: Broken pipe"),
        subprocess.CompletedProcess([], 255, stdout="", stderr="Broken pipe"),
        subprocess.CompletedProcess([], 255, stdout="", stderr="Broken pipe"),
        subprocess.CompletedProcess([], 255, stdout="", stderr="Broken pipe"),
        subprocess.CompletedProcess([], 255, stdout="", stderr="Broken pipe"),
        subprocess.CompletedProcess([], 0, stdout="__ALIVE__=1\n__LOG_LINES__=2\nline1\nline2\n", stderr=""),
        subprocess.TimeoutExpired(cmd=["colab", "ssh"], timeout=45.0),
        subprocess.CompletedProcess([], 0, stdout="__EXIT_CODE__=0\n__ALIVE__=0\n__LOG_LINES__=3\nline3\n", stderr=""),
    ]
    idx = {"i": 0}
    sleeps: list[float] = []

    def fake_poll_runner(cmd, **kwargs):
        item = seq_responses[idx["i"]]
        idx["i"] += 1
        if isinstance(item, Exception):
            raise item
        return item

    rc = optc.poll_detached_colab_job(
        optc.DEFAULT_COLAB_BIN, Path("/tmp/c.json"), "s1", Path("/tmp/k.pub"), "/content/optC",
        poll_interval_s=45.0, ssh_timeout_s=45.0, max_consecutive_ssh_errors=5,
        runner=fake_poll_runner, sleep_fn=sleeps.append,
    )
    assert rc == 0
    assert idx["i"] == len(seq_responses)

    # 6 consecutive SSH 255 errors must raise RuntimeError
    def always_255(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 255, stdout="", stderr="Broken pipe")

    with pytest.raises(RuntimeError, match="consecutive SSH poll errors"):
        optc.poll_detached_colab_job(
            optc.DEFAULT_COLAB_BIN, Path("/tmp/c.json"), "s1", Path("/tmp/k.pub"), "/content/optC",
            poll_interval_s=1.0, max_consecutive_ssh_errors=5, runner=always_255, sleep_fn=lambda _: None,
        )

    # Non-zero remote .exit_code must raise RuntimeError
    def remote_fail(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout="__EXIT_CODE__=1\n__ALIVE__=0\n__LOG_LINES__=1\nOOM\n", stderr="")

    with pytest.raises(RuntimeError, match="exited with rc=1"):
        optc.poll_detached_colab_job(
            optc.DEFAULT_COLAB_BIN, Path("/tmp/c.json"), "s1", Path("/tmp/k.pub"), "/content/optC",
            poll_interval_s=1.0, runner=remote_fail, sleep_fn=lambda _: None,
        )

    # Verify retry wrapper recovers from 2 transient failures and succeeds on attempt 3
    tries = {"n": 0}

    def flaky_upload(cmd, **kwargs):
        tries["n"] += 1
        return subprocess.CompletedProcess(cmd, 0 if tries["n"] == 3 else 255, stdout="ok", stderr="err")

    optc.run_colab_cmd_with_retry(["colab", "upload"], max_retries=3, runner=flaky_upload, sleep_fn=lambda _: None)
    assert tries["n"] == 3


