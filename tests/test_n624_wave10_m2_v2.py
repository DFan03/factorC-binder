"""Unit tests for Wave 10 Track A-v2 M2 Recovery Pipeline (`scripts/design/n624_wave10_m2_v2.py`)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DESIGN_DIR = REPO_ROOT / "scripts" / "design"
COLAB_DIR = REPO_ROOT / "scripts" / "colab"
for _p in (str(DESIGN_DIR), str(COLAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_common as cc  # noqa: E402
import colab_m2_worker as m2_worker  # noqa: E402
import n624_wave10_dryrun as w10  # noqa: E402
import n624_wave10_m2_v2 as v2  # noqa: E402
import n624_wave10_recovery_dryrun as rec  # noqa: E402

ARGON_AUDIT = REPO_ROOT / "agents" / "argon-reviewer" / "tools" / "argon_audit.py"
SERVER_SH = REPO_ROOT / "scripts" / "server" / "run_n624_wave10_m2_v2.sh"


def _make_passing_m2_v2_row(
    design_id: str,
    bb_id: str,
    seq: str,
    *,
    is_ctl: int = 0,
    sushi4_bsa: float = 1240.0,
    arm2_ip: float = 0.76,
    s4_ipsae: float = 0.48,
) -> dict:
    hyg = w10.count_seq_hygiene(seq)
    row = {
        **w10.make_lineage_fields(
            module_role="M2_RECOVERY",
            parent_backbone_id=bb_id,
            sequence_track="scrambled_ctl" if is_ctl else "af3_hall_v2a",
            parent_wt_id=bb_id,
            oracle_seed="1",
            seq=seq,
        ),
        "design_id": design_id,
        "is_ctl": is_ctl,
        "shell_mode": "inert_ser" if "cav1" in design_id else "seed1_a1",
        **hyg,
        "sushi4_ipTM": 0.14 if is_ctl else 0.78,
        "sushi4_ipSAE": 0.02 if is_ctl else s4_ipsae,
        "binder_pLDDT": 84.0,
        "arm2_ipTM": 0.12 if is_ctl else arm2_ip,
        "arm2_binder_vs_target_iptm": 0.12 if is_ctl else arm2_ip,
        "arm2_ipSAE": 0.01 if is_ctl else 0.46,
        "arm2_binder_pLDDT": 85.0,
        "m2_sushi4_c45": 0 if is_ctl else 24,
        "fusion_ctld_c45": 0,
        "full_bare_clash_3A": 0,
        "full_bare_0clash_ok": 1,
        "apo_pLDDT": 86.0,
        "apo_ca_rmsd": 0.65,
        "apo_monomer_ok": 1,
        "homodimer_ipTM": 0.12,
        "rg_norm": 2.25,
        "n_ss_segments": 3,
        "max_single_helix_frac": 0.38,
        "globularity_ok": 1,
        "sushi4_bsa": 0.0 if is_ctl else sushi4_bsa,
        "min_dist_n624_nd2": 11.4,
        "best_fusion_term": "C",
        "d_term_glycent": 21.5,
        "geodesic_n523": 42.0,
        "directed_term_ok": 1,
        "reglyco_n624_accept": "" if is_ctl else 0.94,
        "reglyco_n523_accept": "" if is_ctl else 1.00,
        "reglyco_both_ok": "" if is_ctl else 1,
    }
    row["m2_v2_pass"] = v2.evaluate_m2_v2_pass(row, require_reglyco=True)
    return row


def test_m2_v2_dry_check_and_hall_config(tmp_path: Path) -> None:
    rc = v2.main(["--dry-check", "--run", str(tmp_path / "run"), "--prev-run", str(tmp_path / "missing_prev")])
    assert rc == 0

    dummy_arm2 = "A" * 188 + "NGT" + "A" * 24
    cfg = v2.build_v2a_af3_hall_config(
        design_id="a1v2_s01_035_sol2",
        binder_seq=v2.FALLBACK_SEED1_SEQ,
        arm2_seq=dummy_arm2,
        arm2_msa_json=tmp_path / "arm2.json",
        full_bare_cif=tmp_path / "full_bare.cif",
        out_dir=tmp_path / "out",
        jax_cache_dir=tmp_path / "jax",
        mcmc_seed=31,
        steps=25,
    )
    assert len(cfg["states"]) == 2
    s_pos, s_hd = cfg["states"]
    assert s_pos["name"] == "arm2_glyco" and s_pos["weight"] == 1.0 and s_pos["lazy"] is False
    assert s_pos["losses"] == v2.ARM2_GLYCO_LOSSES
    assert s_pos["loss_weights"] == v2.ARM2_GLYCO_WEIGHTS
    assert s_hd["name"] == "homodimer" and s_hd["weight"] == pytest.approx(-0.35)
    assert s_hd["lazy"] is True and s_hd["losses"] == "iptm" and s_hd["loss_weights"] == "1.0"
    assert cfg["lazy_bare_interval"] == 4
    assert cfg["sushi4_res_range"] == [139, 201]
    assert cfg["ctld_res_range"] == [1, 138]
    assert cfg["ctld_s4_ref_range"] == [549, 611]
    assert cfg["ctld_pred_s4_range"] == [139, 201]
    assert cfg["ctld_hv_cutoff"] == pytest.approx(3.0)
    assert cfg["ctld_ca_cutoff"] == pytest.approx(4.0)
    assert cfg["solubility_log"] is True
    assert cfg["T_init"] == pytest.approx(0.035)
    assert cfg["half_life"] == pytest.approx(15.0)
    assert cfg["buckets"] == [256, 384, 512]
    assert cfg["exclude_aa"] == "CP" and cfg["forbid_sequon"] is True


def test_seed2_selection_and_fallback_and_ab_summary(tmp_path: Path) -> None:
    seq_real = v2.FALLBACK_SEED2_STATIC_SEQ
    seq_inert = "SREEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAER"
    triage_rows = [
        {
            "design_id": "v2b_real_seq_001_sol1",
            "parent_backbone_id": "v2b_real_seq_001",
            "shell_mode": "real_seq",
            "sequence": seq_real,
            "m2_sushi4_c45": 18,
            "full_bare_clash_3A": 2,
            "arm2_binder_vs_target_iptm": 0.42,
            "sushi4_bsa": 1180.0,
        },
        {
            "design_id": "v2b_inert_ser_003_sol1",
            "parent_backbone_id": "v2b_inert_ser_003",
            "shell_mode": "inert_ser",
            "sequence": seq_inert,
            "m2_sushi4_c45": 22,
            "full_bare_clash_3A": 1,
            "arm2_binder_vs_target_iptm": 0.54,
            "sushi4_bsa": 1290.0,
        },
        {
            "design_id": "v2b_inert_ser_004_sol1",
            "parent_backbone_id": "v2b_inert_ser_004",
            "shell_mode": "inert_ser",
            "sequence": seq_inert,
            "m2_sushi4_c45": 10,  # fails >= 15
            "full_bare_clash_3A": 0,
            "arm2_binder_vs_target_iptm": 0.80,
            "sushi4_bsa": 1400.0,
        },
    ]
    picked = v2.select_v2b_seed2(triage_rows)
    assert picked["design_id"] == "v2b_inert_ser_003_sol1"
    assert picked["shell_mode"] == "inert_ser"
    assert picked["source"] == "v2b_triage"

    # Fallback to prev_run a2 summary TSV when 0 triage rows pass
    prev_a2 = tmp_path / "m2_a2_summary.tsv"
    w10.write_lineage_tsv(
        prev_a2,
        [
            {
                "design_id": "a2_m2_65_95_008_sol1",
                "parent_backbone_id": "a2_m2_65_95_008",
                "parent_wt_id": "a2_m2_65_95_008",
                "sequence": seq_real,
            }
        ],
    )
    fb = v2.select_v2b_seed2([], fallback_summary_tsv=prev_a2)
    assert fb["design_id"] == "a2_m2_65_95_008_sol1"
    assert fb["source"] == "fallback_a2_tsv"

    # A/B summary stats
    ab = v2.summarize_v2b_ab_gates(
        [
            {"shell_mode": "real_seq", "globularity_ok": 1, "sushi4_bsa_ok": 1, "full_bare_ok": 1, "glycan_clear_ok": 1, "directed_term_ok": 1, "m2_gates_pass": 1, "m2_shortlist_keep": 1, "sushi4_bsa": 1200.0},
            {"shell_mode": "real_seq", "globularity_ok": 1, "sushi4_bsa_ok": 0, "full_bare_ok": 0, "glycan_clear_ok": 1, "directed_term_ok": 1, "m2_gates_pass": 0, "m2_shortlist_keep": 0, "sushi4_bsa": 900.0},
            {"shell_mode": "inert_ser", "globularity_ok": 1, "sushi4_bsa_ok": 1, "full_bare_ok": 1, "glycan_clear_ok": 1, "directed_term_ok": 1, "m2_gates_pass": 1, "m2_shortlist_keep": 1, "sushi4_bsa": 1350.0},
        ]
    )
    assert ab["real_seq"]["n_total"] == 2 and ab["real_seq"]["n_gates_pass"] == 1
    assert ab["inert_ser"]["n_total"] == 1 and ab["inert_ser"]["max_sushi4_bsa"] == 1350.0


def test_step25_continuation_and_circuit_breaker() -> None:
    # 1) One extends (0.52), one already strong (0.74)
    d1 = v2.evaluate_step25_decision(
        [
            {"design_id": "t1", "arm2_binder_vs_target_iptm": 0.52, "m2_sushi4_c45": 18, "fusion_ctld_c45": 0, "full_bare_clash_3A": 1},
            {"design_id": "t2", "arm2_binder_vs_target_iptm": 0.74, "m2_sushi4_c45": 22, "fusion_ctld_c45": 0, "full_bare_clash_3A": 0},
        ]
    )
    assert d1["circuit_breaker_stop"] is False
    assert d1["extend_ids"] == ["t1"]

    # 2) Circuit breaker fires when 0/2 reach arm2_ipTM >= 0.35 & ctld == 0
    d2 = v2.evaluate_step25_decision(
        [
            {"design_id": "t1", "arm2_binder_vs_target_iptm": 0.55, "m2_sushi4_c45": 18, "fusion_ctld_c45": 3, "full_bare_clash_3A": 0},
            {"design_id": "t2", "arm2_binder_vs_target_iptm": 0.30, "m2_sushi4_c45": 16, "fusion_ctld_c45": 0, "full_bare_clash_3A": 0},
        ]
    )
    assert d2["circuit_breaker_stop"] is True
    assert d2["extend_ids"] == []


def test_m2_v2_pass_gates_and_argon_audit_end_to_end(tmp_path: Path) -> None:
    seq1 = v2.FALLBACK_SEED1_SEQ
    seq2 = v2.FALLBACK_SEED2_STATIC_SEQ
    ctl1 = rec.make_clean_scrambled_control(seq1, "a1v2_s01_035_r5_ctl")
    ctl2 = rec.make_clean_scrambled_control(seq2, "a2v2_cav1_r5_ctl")

    # Standard >= 1100 BSA passes
    r1 = _make_passing_m2_v2_row("a1v2_s01_035_sol2", "s01_m2_s345_035", seq1, sushi4_bsa=1210.0)
    assert r1["m2_v2_pass"] == 1
    # Diagnostic 950 BSA passes ONLY when arm2_ipTM >= 0.75 and sushi4_ipSAE >= 0.45
    r_diag_ok = _make_passing_m2_v2_row("a2v2_cav1_seed2", "v2b_inert_ser_003", seq2, sushi4_bsa=950.0, arm2_ip=0.76, s4_ipsae=0.46)
    r_diag_fail = _make_passing_m2_v2_row("a2v2_cav1_weak", "v2b_inert_ser_004", seq2, sushi4_bsa=950.0, arm2_ip=0.72, s4_ipsae=0.40)
    assert r_diag_ok["m2_v2_pass"] == 1
    assert r_diag_fail["m2_v2_pass"] == 0
    # CTLD contact or homodimer >= 0.25 fails
    assert v2.evaluate_m2_v2_pass({**r1, "fusion_ctld_c45": 1}) == 0
    assert v2.evaluate_m2_v2_pass({**r1, "homodimer_ipTM": 0.25}) == 0
    assert v2.evaluate_m2_v2_pass({**r1, "reglyco_n624_accept": 0.79}) == 0

    c1 = _make_passing_m2_v2_row("a1v2_s01_035_r5_ctl", "s01_m2_s345_035", ctl1, is_ctl=1)
    c2 = _make_passing_m2_v2_row("a2v2_cav1_r5_ctl", "v2b_inert_ser_003", ctl2, is_ctl=1)
    promoted = v2.build_m2_v2_promoted_table([r1, r_diag_ok, r_diag_fail, c1, c2])
    assert [r["design_id"] for r in promoted] == [
        "a1v2_s01_035_sol2",
        "a2v2_cav1_seed2",
        "a1v2_s01_035_r5_ctl",
        "a2v2_cav1_r5_ctl",
    ]

    prom_tsv = tmp_path / "m2_v2_promoted.tsv"
    w10.write_lineage_tsv(prom_tsv, promoted)
    proc = subprocess.run(
        [
            sys.executable,
            str(ARGON_AUDIT),
            "--check-round",
            str(prom_tsv),
            "--profile",
            "m2_anchor",
            "--min-pass-count",
            "2",
            "--check-sequences",
            str(prom_tsv),
            "--name-col",
            "design_id",
            "--forbid-sequon",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"argon_audit failed:\n{proc.stdout}\n{proc.stderr}"


def test_v2b_soluble_mpnn_signature_and_hygiene_filtering(tmp_path: Path) -> None:
    """Exercise the real `m2_worker._run_soluble_mpnn` signature, filtering (len/dedup/0-0-0/ala<=0.25), and cap=2."""
    pdb_p = tmp_path / "v2b_inert_ser_001.pdb"
    pdb_p.write_text(
        cc.format_pdb_line(1, "CA", "ALA", "A", 1, [0.0, 0.0, 0.0], "C") + "\n"
        + "".join(
            cc.format_pdb_line(i + 2, "CA", "LEU", "B", i + 1, [5.0 + i, 0.0, 0.0], "C") + "\n"
            for i in range(10)
        )
        + "END\n",
        encoding="utf-8",
    )
    sol_ckpt = tmp_path / "solublempnn_v_48_020.pt"
    sc_ckpt = tmp_path / "ligandmpnn_sc_v_32_002_16.pt"
    sol_ckpt.write_bytes(b"sol")
    sc_ckpt.write_bytes(b"sc")

    seen_cmds: list[list[str]] = []

    def _fake_run_cmd(cmd, *, cwd=None, env=None, log_path=None):
        seen_cmds.append(list(cmd))
        out_dir = Path(cmd[cmd.index("--out_folder") + 1])
        fa = out_dir / "seqs" / f"{pdb_p.stem}.fa"
        fa.parent.mkdir(parents=True, exist_ok=True)
        fa.write_text(
            ">v2b_inert_ser_001, T=0.15\nA:LLLLLLLLLL\n"
            ">v2b_inert_ser_001, id=1, overall_confidence=0.95\nA:DEKRCGHILM\n"   # has Cys -> reject
            ">v2b_inert_ser_001, id=2, overall_confidence=0.94\nA:AAAAAAAAKL\n"   # ala=0.80 > 0.25 -> reject
            ">v2b_inert_ser_001, id=3, overall_confidence=0.93\nA:DEKNGSTILM\n"   # has N-X-S sequon -> reject
            ">v2b_inert_ser_001, id=4, overall_confidence=0.92\nA:DEKRQGHIL\n"    # wrong len (9 != 10) -> reject
            ">v2b_inert_ser_001, id=5, overall_confidence=0.91\nA:ADEKRQGHIL\n"   # clean #1 (ala=0.10) -> keep
            ">v2b_inert_ser_001, id=6, overall_confidence=0.90\nA:ADEKRQGHIL\n"   # duplicate #1 -> skip
            ">v2b_inert_ser_001, id=7, overall_confidence=0.88\nA:AADEKRQGHI\n"   # clean #2 (ala=0.20) -> keep
            ">v2b_inert_ser_001, id=8, overall_confidence=0.85\nA:VDEKRQGHIL\n",  # clean #3 -> capped at keep_top=2
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    shortlist = [
        {
            "parent_backbone_id": "v2b_inert_ser_001",
            "binder_len": 10,
            "shell_mode": "inert_ser",
            "complex_pdb": str(pdb_p),
            "sushi4_bsa": 1250.0,
            "full_bare_clash_3A": 0,
            "a3g3f_glycan_clash_3A": 0,
            "m2_gates_pass": 1,
        }
    ]
    with patch.object(m2_worker, "run_cmd", side_effect=_fake_run_cmd):
        rows = v2.run_v2b_soluble_mpnn_for_shortlist(
            shortlist,
            mpnn_py=Path("/usr/bin/python3"),
            mpnn_dir=tmp_path / "mpnn",
            mpnn_out_dir=tmp_path / "mpnn_out",
            sol_ckpt=sol_ckpt,
            sc_ckpt=sc_ckpt,
            base_seed=3101,
            n_samples=8,
            keep_top=2,
            max_ala_frac=0.25,
        )

    assert len(seen_cmds) == 1
    cmd = seen_cmds[0]
    bs = int(cmd[cmd.index("--batch_size") + 1])
    nb = int(cmd[cmd.index("--number_of_batches") + 1])
    assert bs * nb == 8
    assert cmd[cmd.index("--bias_AA") + 1] == "C:-100,P:-100,A:-0.5"
    assert cmd[cmd.index("--checkpoint_soluble_mpnn") + 1] == str(sol_ckpt)
    assert cmd[cmd.index("--checkpoint_path_sc") + 1] == str(sc_ckpt)

    assert len(rows) == 2
    assert [r["design_id"] for r in rows] == ["v2b_inert_ser_001_sol1", "v2b_inert_ser_001_sol2"]
    assert [r["sequence"] for r in rows] == ["ADEKRQGHIL", "AADEKRQGHI"]
    assert rows[0]["ala_frac"] == pytest.approx(0.10)
    assert rows[1]["ala_frac"] == pytest.approx(0.20)
    assert rows[0]["shell_mode"] == "inert_ser"
    assert rows[0]["hygiene_000_ok"] == 1 and rows[1]["hygiene_000_ok"] == 1


def test_server_wrapper_syntax_and_privacy() -> None:
    p_sh = subprocess.run(["bash", "-n", str(SERVER_SH)], capture_output=True, text=True)
    assert p_sh.returncode == 0, p_sh.stderr
    p_priv = subprocess.run(
        [
            sys.executable,
            str(ARGON_AUDIT),
            "--check-privacy",
            str(DESIGN_DIR / "n624_wave10_m2_v2.py"),
            str(SERVER_SH),
            str(REPO_ROOT / "scripts" / "colab" / "prep_m2_sushi345_crop.py"),
            str(REPO_ROOT / "scripts" / "hallucination" / "af3_hall" / "scoring.py"),
        ],
        capture_output=True,
        text=True,
    )
    assert p_priv.returncode == 0, f"privacy audit failed:\n{p_priv.stdout}\n{p_priv.stderr}"
