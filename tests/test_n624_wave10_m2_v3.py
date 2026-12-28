"""Unit tests for Wave 10 Track A-v3 M2 Recovery Pipeline (`Option V3-A`: Pocket #1 `Sushi4 + LCCL`)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DESIGN_DIR = REPO_ROOT / "scripts" / "design"
COLAB_DIR = REPO_ROOT / "scripts" / "colab"
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(DESIGN_DIR), str(COLAB_DIR), str(HALL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_common as cc  # noqa: E402
import n624_wave10_dryrun as w10  # noqa: E402
import n624_wave10_m2_v3 as v3  # noqa: E402
import n624_wave10_recovery_dryrun as rec  # noqa: E402
import prep_m2_sushi345_crop as prep_m2  # noqa: E402
from af3_hall import scoring as hall_score  # noqa: E402
from af3_hall import structure as hall_struct  # noqa: E402

ARGON_AUDIT = REPO_ROOT / "agents" / "argon-reviewer" / "tools" / "argon_audit.py"
SERVER_SH = REPO_ROOT / "scripts" / "server" / "run_n624_wave10_m2_v3.sh"
FULL_BARE_CIF = REPO_ROOT / "colab" / "inputs" / "full_bare_model.cif"
ARM2_CIF = REPO_ROOT / "colab" / "inputs" / "arm2_a3g3f_model.cif"


def _write_minimal_cif(path: Path, atoms: list[dict]) -> None:
    lines = [
        "data_test",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_seq_id",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_asym_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
    ]
    for idx, a in enumerate(atoms, 1):
        x, y, z = a["xyz"]
        grp = a.get("group", "ATOM")
        ch = a["chain"]
        rn = int(a["resnum"])
        comp = a["comp"]
        an = a["atom"]
        el = a.get("el", "C")
        lines.append(f"{grp} {idx} {el} {an} {comp} {ch} {rn} {rn} {ch} {x:.3f} {y:.3f} {z:.3f}")
    lines.append("#")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_passing_v3_row(
    design_id: str,
    bb_id: str,
    seq: str,
    *,
    is_ctl: int = 0,
    bare_ip: float = 0.78,
    glyco_mean: float = 0.75,
    glyco_min: float = 0.71,
    s4_c45: int = 12,
    lccl_c45: int = 11,
) -> dict:
    hyg = w10.count_seq_hygiene(seq)
    row = {
        **w10.make_lineage_fields(
            module_role="M2_V3_VAL",
            parent_backbone_id=bb_id,
            sequence_track="scrambled_ctl" if is_ctl else "solublempnn_pocket1_real_seq",
            parent_wt_id=bb_id,
            oracle_seed="1" if is_ctl else "1,2,3",
            seq=seq,
        ),
        "design_id": design_id,
        "is_ctl": is_ctl,
        **hyg,
        "lccl_s4_bare_ipTM": 0.14 if is_ctl else bare_ip,
        "lccl_s4_bare_ipSAE": 0.02 if is_ctl else 0.44,
        "sushi4_ipTM": 0.14 if is_ctl else bare_ip,
        "lccl_s4_a3g3f_s1_ipTM": 0.12 if is_ctl else glyco_mean,
        "lccl_s4_a3g3f_s2_ipTM": "" if is_ctl else glyco_mean,
        "lccl_s4_a3g3f_s3_ipTM": "" if is_ctl else glyco_min,
        "lccl_s4_a3g3f_3seed_mean_ipTM": 0.12 if is_ctl else glyco_mean,
        "lccl_s4_a3g3f_3seed_min_ipTM": 0.12 if is_ctl else glyco_min,
        "n_glyco_seeds": 1 if is_ctl else 3,
        "arm2_binder_vs_target_iptm": 0.12 if is_ctl else glyco_mean,
        "lccl_s4_a3g3f_ipSAE": 0.01 if is_ctl else 0.46,
        "ipSAE": 0.01 if is_ctl else 0.46,
        "binder_pLDDT": 84.5,
        "m2_sushi4_c45": 0 if is_ctl else s4_c45,
        "m2_lccl_c45": 0 if is_ctl else lccl_c45,
        "m2_anchor_c45": 0 if is_ctl else (s4_c45 + lccl_c45),
        "fusion_ctld_c45": 0,
        "fusion_ctld_c45_3seed_max": 0,
        "full_bare_clash_3A": 0,
        "full_bare_clash_3A_3seed_max": 0,
        "full_bare_0clash_ok": 1,
        "anchor_bsa_total": 0.0 if is_ctl else 1520.0,
        "sushi4_bsa": 0.0 if is_ctl else 640.0,
        "apo_pLDDT": 86.2,
        "apo_ca_rmsd": 0.72,
        "apo_monomer_ok": 1,
        "homodimer_ipTM": 0.13,
        "rg_norm": 2.21,
        "n_ss_segments": 3,
        "max_single_helix_frac": 0.36,
        "globularity_ok": 1,
        "d_term_glycent": 21.8,
        "directed_term_ok": 1,
        "reglyco_n624_accept": "" if is_ctl else 0.92,
        "reglyco_n523_accept": "" if is_ctl else 0.99,
        "reglyco_both_ok": "" if is_ctl else 1,
    }
    row["m2_v3_pass"] = v3.evaluate_m2_v3_pass(row, require_reglyco=True)
    return row


def test_argon_audit_zero_candidate_control_only_fails_round_failed(tmp_path: Path) -> None:
    """§1.3 fix: control-only promoted.tsv with 0 candidates must exit 2 (ROUND_FAILED_ZERO_PASS)."""
    seq1 = "SKEEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAEQ"
    ctl1 = rec.make_clean_scrambled_control(seq1, "v3_ctl_1")
    ctl2 = rec.make_clean_scrambled_control(seq1, "v3_ctl_2")
    ctl_only = [
        _make_passing_v3_row("v3_p1_001_r5_ctl", "v3_p1_001", ctl1, is_ctl=1),
        _make_passing_v3_row("v3_p1_002_r5_ctl", "v3_p1_002", ctl2, is_ctl=1),
    ]
    tsv = tmp_path / "control_only_promoted.tsv"
    w10.write_lineage_tsv(tsv, ctl_only)

    p_fail = subprocess.run(
        [
            sys.executable, str(ARGON_AUDIT),
            "--check-round", str(tsv), "--profile", "m2_anchor", "--min-pass-count", "2",
            "--check-sequences", str(tsv), "--name-col", "design_id", "--forbid-sequon",
            "--json",
        ],
        capture_output=True, text=True,
    )
    assert p_fail.returncode == 2, f"Expected exit 2, got {p_fail.returncode}:\n{p_fail.stdout}"
    payload = json.loads(p_fail.stdout)
    assert payload["verdict"] == "ROUND_FAILED"
    rules = {i["rule"] for i in payload["issues"]}
    assert "ROUND_FAILED_ZERO_PASS" in rules
    assert any("0 non-control candidate rows present" in i["message"] for i in payload["issues"])

    # Explicit --min-pass-count 0 allows control-only table
    p_ok0 = subprocess.run(
        [
            sys.executable, str(ARGON_AUDIT),
            "--check-round", str(tsv), "--profile", "m2_anchor", "--min-pass-count", "0",
            "--json",
        ],
        capture_output=True, text=True,
    )
    assert p_ok0.returncode == 0, p_ok0.stdout

    # Negative control with glyco_ipTM >= 0.35 (even if bare_ipTM < 0.35) triggers ASSAY_INVALID (exit 3)
    bad_ctl = dict(ctl_only[0])
    bad_ctl["lccl_s4_a3g3f_3seed_mean_ipTM"] = 0.42
    bad_ctl["arm2_binder_vs_target_iptm"] = 0.42
    tsv_bad = tmp_path / "bad_ctl.tsv"
    w10.write_lineage_tsv(tsv_bad, [bad_ctl])
    p_inv = subprocess.run(
        [
            sys.executable, str(ARGON_AUDIT),
            "--check-round", str(tsv_bad), "--profile", "m2_anchor", "--min-pass-count", "0",
            "--json",
        ],
        capture_output=True, text=True,
    )
    assert p_inv.returncode == 3, p_inv.stdout
    assert json.loads(p_inv.stdout)["verdict"] == "ASSAY_INVALID"


def test_pocket1_lccl_s4_fullgly_crop_exact_geometry(tmp_path: Path) -> None:
    """§4.2: Verify exact 141 prot + 146 gly + 95 binder = 382 tokens, 7 runs, 12 bonds, MAN chem_comp, 0 omitted <28 A."""
    if not FULL_BARE_CIF.exists() or not ARM2_CIF.exists():
        pytest.skip("full_bare_model.cif or arm2_a3g3f_model.cif not staged locally")

    rc = prep_m2.main([
        "--full-bare-cif", str(FULL_BARE_CIF),
        "--arm2-a3g3f-cif", str(ARM2_CIF),
        "--out-dir", str(tmp_path),
        "--pocket1-lccl-s4-fullgly",
    ])
    assert rc == 0

    cif_p = tmp_path / "m2_lccl_sushi4_fullgly_p1_crop.cif"
    spec_p = tmp_path / "m2_lccl_sushi4_fullgly_p1_crop_spec.yaml"
    map_p = tmp_path / "m2_lccl_sushi4_fullgly_p1_crop_map.json"
    assert cif_p.exists() and spec_p.exists() and map_p.exists()

    mp = json.loads(map_p.read_text(encoding="utf-8"))
    assert mp["n_crop_residues"] == 141
    assert mp["n_glycan_heavy_atoms"] == 146
    assert mp["binder_seg_range"] == [70, 95]
    assert mp["max_total_tokens_with_binder"] == 382 <= 384
    assert mp["segments_full_bare"] == [
        [302, 306], [325, 346], [349, 365], [377, 387], [394, 410], [548, 611], [667, 671]
    ]
    assert mp["n_struct_conn_bonds"] == 12
    assert mp["n_omitted_within_void_radius"] == 0
    assert mp["inert_shell_aa"] is None
    assert mp["n_inert_shell_residues"] == 0
    assert mp["hot_residues_present"] == [359, 380, 381, 382, 552, 553, 556, 558, 606, 608]

    cif_txt = cif_p.read_text(encoding="utf-8")
    assert "MAN MAN 'D-SACCHARIDE, ALPHA LINKING'" in cif_txt
    assert sum(1 for ln in cif_txt.splitlines() if ln.startswith("covale covale")) == 12

    # Independent verification: 0 full_bare heavy atoms < 28.0 A of POCKET1_VOID_CENTER omitted
    fb_atoms = prep_m2.parse_cif_atoms(FULL_BARE_CIF)
    kept_set = set(mp["kept_resids_full_bare"])
    center = np.asarray(prep_m2.POCKET1_VOID_CENTER, dtype=np.float64)
    omitted_atoms = [
        a for a in fb_atoms
        if a["chain"] == "A" and int(a["resnum"]) not in kept_set
        and float(np.linalg.norm(a["xyz"] - center)) < 28.0
    ]
    assert omitted_atoms == []


def test_normalized_ctld_clash_and_arm2_ctld_pen_losses() -> None:
    """§4.3: Normalized _loss_ctld_clash O(1) <= 2.5 and raised _loss_arm2_ctld_pen cap=150 -> 2.60."""
    f_clash = hall_score.LOSS_REGISTRY["ctld_clash"]
    assert f_clash({"ctld_hv_buf": 0, "ctld_ca_buf": 0}) == pytest.approx(0.0)
    assert f_clash({"ctld_hv_buf": 40, "ctld_ca_buf": 0}) == pytest.approx(1.0)
    assert f_clash({"ctld_hv_buf": 20, "ctld_ca_buf": 40}) == pytest.approx(1.0)
    assert f_clash({"ctld_hv_buf": 3309, "ctld_ca_buf": 500}) == pytest.approx(2.5)

    f_pen = hall_score.LOSS_REGISTRY["arm2_ctld_pen"]
    assert f_pen({"arm2_ctld_contacts": 0}) == pytest.approx(0.0)
    assert f_pen({"arm2_ctld_contacts": 1}) == pytest.approx(0.365)
    assert f_pen({"arm2_ctld_contacts": 100}) == pytest.approx(1.85)
    assert f_pen({"arm2_ctld_contacts": 150}) == pytest.approx(2.60)
    assert f_pen({"arm2_ctld_contacts": 248}) == pytest.approx(2.60)


def test_305_611_msa_slicing_a3m_lowercase_insertion_safe(tmp_path: Path) -> None:
    """Verify A3M slicing of 305..611 drops out-of-window lowercase insertions and preserves interior ones."""
    # Construct synthetic 994-aa Factor C-like sequence with N523 (498) and N624 (599)
    chars = ["A"] * 994
    chars[497:500] = list("NLT")
    chars[595:601] = list("CTTNGT")
    fb_seq = "".join(chars)
    # Build hit row with lowercase insertions BEFORE 305, INSIDE 305..611, and AFTER 611
    hit_row = (
        "M" * 100 + "xxx" + "M" * 204
        + "L" * 50 + "yy" + "L" * 257
        + "zz" + "V" * 383
    )
    a3m = f">query\n{fb_seq}\n>hit1\n{hit_row}\n>empty_in_window\n{'A' * 304}{'-' * 307}{'A' * 383}\n"
    fb_json = {
        "name": "full_bare",
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": fb_seq,
                    "unpairedMsa": a3m,
                    "pairedMsa": f">query\n{fb_seq}\n>pair1\n{hit_row}\n",
                    "templates": [{"mmcif": "dummy"}],
                }
            }
        ],
    }
    p_json = tmp_path / "full_bare_data.json"
    p_json.write_text(json.dumps(fb_json), encoding="utf-8")

    t_seq, (unp, pair, tmpls) = v3.slice_lccl_ctld_sushi4_msa(p_json)
    assert len(t_seq) == 307
    assert t_seq[v3.TARGET_N523_POS - 1 : v3.TARGET_N523_POS + 2] == "NLT"
    assert t_seq[v3.TARGET_N624_POS - 1 : v3.TARGET_N624_POS + 2] == "NGT"
    assert tmpls == []  # templates cleared when slicing substring

    recs_u = v3.hall_pred.parse_a3m(unp)
    assert len(recs_u) == 2  # empty_in_window dropped cleanly
    assert recs_u[0][1] == t_seq
    assert recs_u[1][1] == "L" * 50 + "yy" + "L" * 257
    assert "xxx" not in recs_u[1][1] and "zz" not in recs_u[1][1]
    assert sum(1 for c in recs_u[1][1] if not c.islower()) == 307

    recs_p = v3.hall_pred.parse_a3m(pair)
    assert len(recs_p) == 2 and recs_p[1][1] == "L" * 50 + "yy" + "L" * 257


def test_step0_fold_fidelity_gate_pass_and_abort(tmp_path: Path) -> None:
    """Step 0 passes when LCCL+Sushi4 CA RMSD <= 2.0 A & recall >= 0.70, and aborts (rc=2) when > 2.0 A."""
    if not FULL_BARE_CIF.exists():
        pytest.skip("full_bare_model.cif not staged locally")

    fb_atoms = cc.parse_struct_heavy_atoms(FULL_BARE_CIF)
    fb_res_comp = {}
    for a in fb_atoms:
        if a["chain"] == "A":
            fb_res_comp.setdefault(int(a["resnum"]), a["comp"])
    fb_seq = "".join(cc.AA3_TO_1[fb_res_comp[r]] for r in range(1, 995))
    fb_json_p = tmp_path / "full_bare_data.json"
    fb_json_p.write_text(
        json.dumps({"sequences": [{"protein": {"id": "A", "sequence": fb_seq, "unpairedMsa": f">q\n{fb_seq}\n", "pairedMsa": "", "templates": []}}]}),
        encoding="utf-8",
    )

    # Extract true 305..611 atoms renumbered 1..307
    sub_atoms = [
        dict(a, resnum=int(a["resnum"]) - 304)
        for a in fb_atoms
        if a["chain"] == "A" and 305 <= int(a["resnum"]) <= 611
    ]
    good_cif = tmp_path / "good_apo.cif"
    _write_minimal_cif(good_cif, sub_atoms)

    # Perturb Sushi4 (245..307) by +8.0 A -> breaks LCCL-Sushi4 RMSD (> 2.0 A) & contacts
    bad_atoms = [
        dict(a, xyz=a["xyz"] + np.array([8.0, 0.0, 0.0])) if int(a["resnum"]) >= 245 else a
        for a in sub_atoms
    ]
    bad_cif = tmp_path / "bad_apo.cif"
    _write_minimal_cif(bad_cif, bad_atoms)

    class _MockStep0Runner:
        def __init__(self, cif_to_emit: Path) -> None:
            self.cif_to_emit = cif_to_emit

        def predict_json(self, payload, out_dir, job_name):
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            dst_cif = out_dir / f"{job_name}_model.cif"
            dst_cif.write_text(self.cif_to_emit.read_text(encoding="utf-8"), encoding="utf-8")
            sm = {"iptm": 0.0, "ptm": 0.90}
            cf = {"atom_chain_ids": ["A"] * 10, "atom_plddts": [90.0] * 10}
            (out_dir / f"{job_name}_summary_confidences.json").write_text(json.dumps(sm), encoding="utf-8")
            (out_dir / f"{job_name}_confidences.json").write_text(json.dumps(cf), encoding="utf-8")
            return dst_cif, sm, cf

    args_ok = v3.build_parser().parse_args([
        "--run", str(tmp_path / "run_ok"),
        "--full-bare-cif", str(FULL_BARE_CIF),
        "--full-bare-json", str(fb_json_p),
        "stage_v3_step0_apo",
    ])
    rc_ok = v3.cmd_stage_v3_step0_apo(args_ok, runner=_MockStep0Runner(good_cif))
    assert rc_ok == 0
    dec_ok = json.loads((tmp_path / "run_ok" / "v3" / "step0_decision.json").read_text(encoding="utf-8"))
    assert dec_ok["step0_pass"] == 1 and dec_ok["n_anchor_ca"] == 158
    assert dec_ok["lccl_s4_ca_rmsd"] == pytest.approx(0.0, abs=1e-3)
    assert dec_ok["lccl_s4_contact_recall"] == pytest.approx(1.0)

    args_bad = v3.build_parser().parse_args([
        "--run", str(tmp_path / "run_bad"),
        "--full-bare-cif", str(FULL_BARE_CIF),
        "--full-bare-json", str(fb_json_p),
        "stage_v3_step0_apo",
    ])
    rc_bad = v3.cmd_stage_v3_step0_apo(args_bad, runner=_MockStep0Runner(bad_cif))
    assert rc_bad == 2
    dec_bad = json.loads((tmp_path / "run_bad" / "v3" / "step0_decision.json").read_text(encoding="utf-8"))
    assert dec_bad["step0_pass"] == 0 and dec_bad["abort_v3a"] is True
    assert dec_bad["lccl_s4_ca_rmsd"] > 2.0


def test_pre_mpnn_gates_and_rfd4_oom_distinct_run_name_and_zero_cif_raise(tmp_path: Path) -> None:
    """Verify §5 Step-1 pre-MPNN gates, distinct bs=2/bs=1 run_name_, and RuntimeError on 0 CIFs."""
    ev_ok = {"sushi4_bsa": 520.0, "full_bare_clash_25A": 0, "full_bare_clash_3A": 1, "a3g3f_glycan_clash_3A": 0, "min_dist_n624_nd2": 9.8, "directed_term_ok": 1}
    glob_ok = {"globularity_ok": 1}
    f1 = v3.evaluate_v3_pre_mpnn_gates(ev_ok, glob_ok, anchor_bsa_total=1380.0)
    assert f1["m2_v3_gates_pass"] == 1 and f1["step1_cb_pass"] == 1

    # Low sushi4_bsa fails strict anchor_bsa_ok (<450), though still clears cb (>=1100 total)
    f2 = v3.evaluate_v3_pre_mpnn_gates({**ev_ok, "sushi4_bsa": 300.0}, glob_ok, anchor_bsa_total=1300.0)
    assert f2["anchor_bsa_ok"] == 0 and f2["m2_v3_gates_pass"] == 0 and f2["step1_cb_pass"] == 1

    # Glycan clash fails both strict and Step-1 circuit breaker
    f3 = v3.evaluate_v3_pre_mpnn_gates({**ev_ok, "a3g3f_glycan_clash_3A": 1}, glob_ok, anchor_bsa_total=1500.0)
    assert f3["m2_v3_gates_pass"] == 0 and f3["step1_cb_pass"] == 0

    # RFD4 OOM fallback must use distinct run_name_ and raise if 0 CIFs produced
    seen_run_names: list[str] = []

    def _fake_rfd4(cmd, cwd=None, env=None, text=True, capture_output=True):
        rn = next(a for a in cmd if a.startswith("run_name_="))
        seen_run_names.append(rn)
        if "batch_size=2" in cmd:
            return SimpleNamespace(returncode=1, stdout="", stderr="CUDA out of memory")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    with patch.object(v3.subprocess, "run", side_effect=_fake_rfd4):
        with pytest.raises(RuntimeError, match="produced 0"):
            v3._run_rfd4_pocket1(
                spec_yaml=tmp_path / "spec.yaml",
                out_base=tmp_path / "v3",
                num_replicates=4,
                batch_size=2,
                seed=3201,
                rfd4_gen="rfd4-generate",
                rfd4_dir=str(tmp_path),
                rfd4_data=str(tmp_path),
            )
    assert len(seen_run_names) == 2 and len(set(seen_run_names)) == 2


def test_triage_and_full_val_mocked_af3_end_to_end_and_argon_acceptance(tmp_path: Path) -> None:
    """Mocked-AF3 end-to-end test: bare triage -> full val (3-seed + 2 controls) -> promoted -> argon_audit exit 0."""
    if not FULL_BARE_CIF.exists() or not ARM2_CIF.exists():
        pytest.skip("full_bare_model.cif or arm2_a3g3f_model.cif not staged locally")

    fb_atoms = cc.parse_struct_heavy_atoms(FULL_BARE_CIF)
    fb_res_comp = {}
    for a in fb_atoms:
        if a["chain"] == "A":
            fb_res_comp.setdefault(int(a["resnum"]), a["comp"])
    fb_seq = "".join(cc.AA3_TO_1[fb_res_comp[r]] for r in range(1, 995))
    fb_json_p = tmp_path / "full_bare_data.json"
    fb_json_p.write_text(
        json.dumps({"sequences": [{"protein": {"id": "A", "sequence": fb_seq, "unpairedMsa": f">q\n{fb_seq}\n", "pairedMsa": "", "templates": []}}]}),
        encoding="utf-8",
    )

    # Build a synthetic Pocket #1 docked pose (Chain A = true 305..611, Chain B = compact multi-helix bundle in Pocket #1)
    target_atoms = [
        dict(a, resnum=int(a["resnum"]) - 304)
        for a in fb_atoms
        if a["chain"] == "A" and 305 <= int(a["resnum"]) <= 611
    ]
    # Place compact synthetic binder inside Pocket #1 void (0 clashes vs full_bare, >=10 Sushi4 & >=8 LCCL contacts)
    void_c = np.asarray(prep_m2.POCKET1_VOID_CENTER, dtype=np.float64)
    fb_all_xyz = np.asarray([a["xyz"] for a in fb_atoms], dtype=np.float64)
    s4_xyz = np.asarray([a["xyz"] for a in target_atoms if 245 <= int(a["resnum"]) <= 307], dtype=np.float64)
    lccl_xyz = np.asarray([a["xyz"] for a in target_atoms if 1 <= int(a["resnum"]) <= 95], dtype=np.float64)

    def _find_contact_point(dom_xyz: np.ndarray) -> np.ndarray:
        """Find a clash-free point (`>= 3.4 A` from all full_bare) within `<= 4.2 A` of `dom_xyz`."""
        d_void = np.linalg.norm(dom_xyz - void_c[None, :], axis=1)
        for idx_a in np.argsort(d_void)[:40]:
            p_dom = dom_xyz[idx_a]
            v = void_c - p_dom
            v = v / (np.linalg.norm(v) + 1e-8)
            cand = p_dom + 3.8 * v
            if float(np.linalg.norm(fb_all_xyz - cand[None, :], axis=1).min()) >= 3.3:
                return cand
        return void_c

    pt_s4 = _find_contact_point(s4_xyz)
    pt_lccl = _find_contact_point(lccl_xyz)

    def _make_binder_atoms(seq: str, near_pocket: bool = True) -> list[dict]:
        b_atoms: list[dict] = []
        base = void_c if near_pocket else (void_c + np.array([60.0, 0.0, 0.0]))
        for i in range(len(seq)):
            if near_pocket and i < 5:
                ca = pt_s4 + np.array([0.05 * i, 0.0, 0.0])
            elif near_pocket and i < 10:
                ca = pt_lccl + np.array([0.05 * (i - 5), 0.0, 0.0])
            else:
                # Tightly packed inside R <= 5 A of void_c (well inside R_void = 15.3 A, guaranteed 0 clash!)
                theta = i * 0.6
                ca = base + np.array([3.0 * np.cos(theta), 3.0 * np.sin(theta), ((i % 10) - 5) * 0.5])
            b_atoms.append({"group": "ATOM", "chain": "B", "resnum": i + 1, "comp": "ALA", "atom": "N", "el": "N", "xyz": ca + np.array([-0.15, 0.05, -0.05])})
            b_atoms.append({"group": "ATOM", "chain": "B", "resnum": i + 1, "comp": "ALA", "atom": "CA", "el": "C", "xyz": ca})
            b_atoms.append({"group": "ATOM", "chain": "B", "resnum": i + 1, "comp": "ALA", "atom": "C", "el": "C", "xyz": ca + np.array([0.15, -0.05, 0.05])})
        return b_atoms

    seq1 = "SKEEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAEQ"
    seq2 = "SREEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAER"
    assert len(seq1) == 69 and w10.count_seq_hygiene(seq1)["hygiene_000_ok"] == 1
    assert len(seq2) == 69 and w10.count_seq_hygiene(seq2)["hygiene_000_ok"] == 1

    class _MockAF3V3Runner:
        def __init__(self, fail_triage: bool = False) -> None:
            self.fail_triage = fail_triage
            self.calls: list[str] = []

        def predict_json(self, payload, out_dir, job_name):
            self.calls.append(job_name)
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            is_ctl = "_r5_ctl" in job_name
            is_apo = "_apo_" in job_name
            is_hd = "_homodimer_" in job_name
            is_glyco = "_a3g3f_" in job_name

            b_ent = next((e["protein"] for e in payload["sequences"] if "protein" in e and e["protein"]["id"] == "B"), None)
            b_seq = b_ent["sequence"] if b_ent else seq1
            if is_apo or is_hd:
                atoms_out = _make_binder_atoms(b_seq, near_pocket=True)
            else:
                atoms_out = target_atoms + _make_binder_atoms(b_seq, near_pocket=(not is_ctl and not self.fail_triage))

            cif_p = out_dir / f"{job_name}_model.cif"
            _write_minimal_cif(cif_p, atoms_out)

            if is_hd:
                sm = {"iptm": 0.12, "ptm": 0.85}
                n_tok = 4
                chains = ["A", "A", "B", "B"]
            elif is_apo:
                sm = {"iptm": 0.0, "ptm": 0.88}
                n_tok = 4
                chains = ["B", "B", "B", "B"]
            else:
                ip = 0.11 if (is_ctl or self.fail_triage) else (0.76 if is_glyco else 0.78)
                n_ch = len(payload["sequences"])
                pair_row = [ip if j == 0 else (0.05 if j > 1 else 0.0) for j in range(n_ch)]
                pair_mat = [[0.0] * n_ch for _ in range(n_ch)]
                pair_mat[1] = pair_row
                pair_mat[0][1] = ip
                sm = {"iptm": ip, "ptm": 0.85, "chain_iptm": [ip, ip] + [0.05] * (n_ch - 2), "chain_pair_iptm": pair_mat}
                n_tok = 6
                chains = ["A", "A", "A", "B", "B", "B"]

            pae_val = 25.0 if (is_ctl or self.fail_triage) else 2.5
            pae = [[1.0 if chains[i] == chains[j] else pae_val for j in range(n_tok)] for i in range(n_tok)]
            cf = {
                "token_chain_ids": chains,
                "pae": pae,
                "atom_chain_ids": [a["chain"] for a in atoms_out],
                "atom_plddts": [86.0] * len(atoms_out),
            }
            (out_dir / f"{job_name}_summary_confidences.json").write_text(json.dumps(sm), encoding="utf-8")
            (out_dir / f"{job_name}_confidences.json").write_text(json.dumps(cf), encoding="utf-8")
            return cif_p, sm, cf

    # 1) Step-3 circuit breaker halts cleanly (rc=2) when 0 seqs pass bare triage
    run_cb = tmp_path / "run_cb"
    w10.write_lineage_tsv(
        run_cb / "v3" / "m2_v3_solmpnn.tsv",
        [
            {**w10.make_lineage_fields(module_role="M2_V3_MPNN", parent_backbone_id="v3_p1_001", sequence_track="solublempnn_pocket1_real_seq", seq=seq1), "design_id": "v3_p1_001_sol1", "sequence": seq1, "mpnn_conf": 0.91},
        ],
    )
    args_cb = v3.build_parser().parse_args([
        "--run", str(run_cb), "--full-bare-cif", str(FULL_BARE_CIF),
        "--full-bare-json", str(fb_json_p), "--arm2-a3g3f-cif", str(ARM2_CIF),
        "stage_v3_bare_triage",
    ])
    rc_cb = v3.cmd_stage_v3_bare_triage(args_cb, runner=_MockAF3V3Runner(fail_triage=True))
    assert rc_cb == 2
    assert json.loads((run_cb / "v3" / "step3_decision.json").read_text(encoding="utf-8"))["circuit_breaker_stop"] is True

    # 2) Passing bare triage -> full val (3-seed + 2 controls)
    run_ok = tmp_path / "run_e2e"
    w10.write_lineage_tsv(
        run_ok / "v3" / "m2_v3_solmpnn.tsv",
        [
            {**w10.make_lineage_fields(module_role="M2_V3_MPNN", parent_backbone_id="v3_p1_001", sequence_track="solublempnn_pocket1_real_seq", seq=seq1), "design_id": "v3_p1_001_sol1", "sequence": seq1, "mpnn_conf": 0.91},
            {**w10.make_lineage_fields(module_role="M2_V3_MPNN", parent_backbone_id="v3_p1_002", sequence_track="solublempnn_pocket1_real_seq", seq=seq2), "design_id": "v3_p1_002_sol1", "sequence": seq2, "mpnn_conf": 0.89},
        ],
    )
    mock_runner = _MockAF3V3Runner(fail_triage=False)
    args_tri = v3.build_parser().parse_args([
        "--run", str(run_ok), "--full-bare-cif", str(FULL_BARE_CIF),
        "--full-bare-json", str(fb_json_p), "--arm2-a3g3f-cif", str(ARM2_CIF),
        "stage_v3_bare_triage",
    ])
    assert v3.cmd_stage_v3_bare_triage(args_tri, runner=mock_runner) == 0
    dec3 = json.loads((run_ok / "v3" / "step3_decision.json").read_text(encoding="utf-8"))
    assert dec3["circuit_breaker_stop"] is False and dec3["n_selected_distinct_bbs"] == 2

    args_val = v3.build_parser().parse_args([
        "--run", str(run_ok), "--full-bare-cif", str(FULL_BARE_CIF),
        "--full-bare-json", str(fb_json_p), "--arm2-a3g3f-cif", str(ARM2_CIF),
        "stage_v3_full_val",
    ])
    assert v3.cmd_stage_v3_full_val(args_val, runner=mock_runner) == 0
    val_rows = v3.gb.read_tsv(run_ok / "v3" / "m2_v3_pre_reglyco.tsv")
    assert len(val_rows) == 4  # 2 candidates + 2 matched *_r5_ctl negative controls
    assert sum(int(r["is_ctl"]) for r in val_rows) == 2
    assert any("_lccl_s4_a3g3f_s2" in c for c in mock_runner.calls)
    assert any("_lccl_s4_a3g3f_s3" in c for c in mock_runner.calls)

    # 3) Synthetic passing m2_v3_promoted.tsv passes argon_audit.py --profile m2_anchor --min-pass-count 2 (exit 0)
    ctl1 = rec.make_clean_scrambled_control(seq1, "v3_p1_001_sol1_r5_ctl")
    ctl2 = rec.make_clean_scrambled_control(seq2, "v3_p1_002_sol1_r5_ctl")
    p1 = _make_passing_v3_row("v3_p1_001_sol1", "v3_p1_001", seq1, s4_c45=12, lccl_c45=10)
    p2 = _make_passing_v3_row("v3_p1_002_sol1", "v3_p1_002", seq2, s4_c45=14, lccl_c45=11)
    c1 = _make_passing_v3_row("v3_p1_001_sol1_r5_ctl", "v3_p1_001", ctl1, is_ctl=1)
    c2 = _make_passing_v3_row("v3_p1_002_sol1_r5_ctl", "v3_p1_002", ctl2, is_ctl=1)
    assert p1["m2_v3_pass"] == 1 and p2["m2_v3_pass"] == 1
    assert v3.evaluate_m2_v3_pass({**p1, "m2_lccl_c45": 7}) == 0
    assert v3.evaluate_m2_v3_pass({**p1, "anchor_bsa_total": 1200.0}) == 0
    assert v3.evaluate_m2_v3_pass({**p1, "lccl_s4_a3g3f_3seed_min_ipTM": 0.64}) == 0

    promoted = v3.build_m2_v3_promoted_table([p1, p2, c1, c2])
    prom_tsv = tmp_path / "m2_v3_promoted.tsv"
    w10.write_lineage_tsv(prom_tsv, promoted)
    proc = subprocess.run(
        [
            sys.executable, str(ARGON_AUDIT),
            "--check-round", str(prom_tsv), "--profile", "m2_anchor", "--min-pass-count", "2",
            "--check-sequences", str(prom_tsv), "--name-col", "design_id", "--forbid-sequon",
            "--json",
        ],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, f"argon_audit failed:\n{proc.stdout}\n{proc.stderr}"
    assert json.loads(proc.stdout)["verdict"] == "ACCEPTED"

    # Conditional polisher trigger test (§5 Step 4)
    assert v3.should_trigger_v3_polish([p1, c1]) == []
    mid = _make_passing_v3_row("v3_mid", "v3_p1_003", seq1, glyco_mean=0.58, glyco_min=0.58)
    assert [x["design_id"] for x in v3.should_trigger_v3_polish([mid, c1])] == ["v3_mid"]


def test_pre_mpnn_lccl_hbond_27A_zero_clash_and_intra_22A_guard() -> None:
    """Blocker 1: `2.7 A` LCCL H-bond gives 0 full_bare clashes, while `<2.2 A` intra-anchor or `<3.0 A` CTLD is caught."""
    if not FULL_BARE_CIF.exists():
        pytest.skip("full_bare_model.cif not staged locally")

    fb_atoms = cc.parse_struct_heavy_atoms(FULL_BARE_CIF)
    void_c = np.asarray(prep_m2.POCKET1_VOID_CENTER, dtype=np.float64)
    # Find an exposed atom on LCCL hotspot 381 (or 359, 380, 382) such that a point 2.7 A toward void_c
    # is >= 2.3 A from all holo anchor atoms and >= 3.5 A from all non-anchor full_bare atoms.
    anc_fb_set = set(range(305, 400)) | set(range(549, 612))
    anc_atoms = [a for a in fb_atoms if a["chain"] == "A" and int(a["resnum"]) in anc_fb_set]
    non_anc_xyz = np.asarray(
        [a["xyz"] for a in fb_atoms if not (a["chain"] == "A" and int(a["resnum"]) in anc_fb_set)],
        dtype=np.float64,
    )
    anc_xyz = np.asarray([a["xyz"] for a in anc_atoms], dtype=np.float64)

    hbond_pt: np.ndarray | None = None
    lccl_atom_pt: np.ndarray | None = None
    for a in anc_atoms:
        if int(a["resnum"]) not in (359, 380, 381, 382):
            continue
        p = np.asarray(a["xyz"], dtype=np.float64)
        v = void_c - p
        v = v / (np.linalg.norm(v) + 1e-8)
        cand = p + 2.7 * v
        d_anc = float(np.linalg.norm(anc_xyz - cand[None, :], axis=1).min())
        d_ext = float(np.linalg.norm(non_anc_xyz - cand[None, :], axis=1).min())
        if d_anc >= 2.55 and d_ext >= 3.5:
            hbond_pt = cand
            lccl_atom_pt = p
            break
    assert hbond_pt is not None and lccl_atom_pt is not None

    # 1) Legitimate 2.7 A LCCL H-bond -> 0 full_bare_clash_3A and 0 full_bare_clash_25A
    b_hb = [{"group": "ATOM", "chain": "B", "resnum": 1, "comp": "SER", "atom": "OG", "el": "O", "xyz": hbond_pt}]
    cl_hb = v3.compute_v3_pre_mpnn_full_bare_clashes(anc_atoms + b_hb, b_hb, fb_atoms)
    assert cl_hb["full_bare_clash_3A"] == 0
    assert cl_hb["full_bare_clash_25A"] == 0
    assert cl_hb["intra_anchor_clash_22A"] == 0

    # 2) Severe 1.9 A intra-anchor steric overlap -> caught by intra_anchor_clash_22A
    v_dir = (void_c - lccl_atom_pt) / (np.linalg.norm(void_c - lccl_atom_pt) + 1e-8)
    b_sev = [{"group": "ATOM", "chain": "B", "resnum": 1, "comp": "SER", "atom": "OG", "el": "O", "xyz": lccl_atom_pt + 1.9 * v_dir}]
    cl_sev = v3.compute_v3_pre_mpnn_full_bare_clashes(anc_atoms + b_sev, b_sev, fb_atoms)
    assert cl_sev["intra_anchor_clash_22A"] >= 1
    assert cl_sev["full_bare_clash_3A"] >= 1
    assert cl_sev["full_bare_clash_25A"] >= 1

    # 3) Non-anchor CTLD clash (2.7 A from CTLD res 450) -> caught by full_bare_ext_clash_3A
    ctld_pt = next(np.asarray(a["xyz"], dtype=np.float64) for a in fb_atoms if a["chain"] == "A" and int(a["resnum"]) == 450)
    b_ctld = [{"group": "ATOM", "chain": "B", "resnum": 1, "comp": "ALA", "atom": "CB", "el": "C", "xyz": ctld_pt + np.array([2.7, 0.0, 0.0])}]
    cl_ctld = v3.compute_v3_pre_mpnn_full_bare_clashes(anc_atoms + b_ctld, b_ctld, fb_atoms)
    assert cl_ctld["full_bare_ext_clash_3A"] >= 1
    assert cl_ctld["full_bare_clash_3A"] >= 1


def test_load_ctld_clash_ref_excludes_lccl_305_399(tmp_path: Path) -> None:
    """Blocker 2: `ctld_exclude_ranges=[[305, 399]]` excludes LCCL atoms while preserving CTLD/non-anchor domains."""
    if not FULL_BARE_CIF.exists():
        pytest.skip("full_bare_model.cif not staged locally")

    ref_base = hall_struct.load_ctld_clash_ref(FULL_BARE_CIF, s4_range=(549, 611))
    ref_excl = hall_struct.load_ctld_clash_ref(
        FULL_BARE_CIF, s4_range=(549, 611), exclude_ranges=[[305, 399]]
    )
    assert len(ref_excl.s4_ca) == 63
    assert len(ref_excl.ctld_ca_xyz) == len(ref_base.ctld_ca_xyz) - 95

    fb_atoms = cc.parse_struct_heavy_atoms(FULL_BARE_CIF)
    lccl_hv = np.asarray(
        [a["xyz"] for a in fb_atoms if a["chain"] == "A" and 305 <= int(a["resnum"]) <= 399],
        dtype=np.float64,
    )
    ctld_hv = np.asarray(
        [a["xyz"] for a in fb_atoms if a["chain"] == "A" and 411 <= int(a["resnum"]) <= 548],
        dtype=np.float64,
    )
    assert len(ref_excl.ctld_heavy_xyz) == len(ref_base.ctld_heavy_xyz) - len(lccl_hv)
    # Zero LCCL atoms remain in ref_excl.ctld_heavy_xyz; CTLD atoms remain present (min dist == 0)
    assert float(np.linalg.norm(ref_excl.ctld_heavy_xyz[:, None, :] - lccl_hv[None, :5, :], axis=-1).min()) > 0.5
    assert float(np.linalg.norm(ref_excl.ctld_heavy_xyz[:, None, :] - ctld_hv[None, :5, :], axis=-1).min()) < 1e-3

    # Verify build_v3_polish_af3_hall_config wires ctld_exclude_ranges=[[305, 399]]
    dummy_t307 = "A" * 193 + "NLT" + "A" * 98 + "NGT" + "A" * 10
    cfg = v3.build_v3_polish_af3_hall_config(
        design_id="v3_pol_test",
        binder_seq="SKEEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAEQ",
        target_307_seq=dummy_t307,
        full_bare_json=tmp_path / "fb.json",
        full_bare_cif=FULL_BARE_CIF,
        out_dir=tmp_path / "pol",
        jax_cache_dir=tmp_path / "jax",
        mcmc_seed=41,
    )
    assert cfg["ctld_exclude_ranges"] == [[305, 399]]


def test_dry_check_and_server_wrapper_syntax_and_privacy(tmp_path: Path) -> None:
    """Verify --dry-check, malformed JSON guard in stage_report, bash -n on run_n624_wave10_m2_v3.sh, and Argon privacy audit."""
    assert v3.main(["--dry-check", "--run", str(tmp_path / "run")]) == 0

    # Defect 3: malformed JSON in run/logs/audit_bad.json must not crash stage_report
    rep_run = tmp_path / "rep_run"
    (rep_run / "logs").mkdir(parents=True)
    (rep_run / "logs" / "audit_bad.json").write_text("{truncated", encoding="utf-8")
    assert v3.main(["--run", str(rep_run), "stage_report"]) == 0
    rep = json.loads((rep_run / "m2_v3_report.json").read_text(encoding="utf-8"))
    assert "error" in rep["argon_audits"]["audit_bad"]

    p_sh = subprocess.run(["bash", "-n", str(SERVER_SH)], capture_output=True, text=True)
    assert p_sh.returncode == 0, p_sh.stderr

    p_priv = subprocess.run(
        [
            sys.executable, str(ARGON_AUDIT),
            "--check-privacy",
            str(DESIGN_DIR / "n624_wave10_m2_v3.py"),
            str(SERVER_SH),
            str(COLAB_DIR / "prep_m2_sushi345_crop.py"),
            str(HALL_DIR / "af3_hall" / "scoring.py"),
            str(HALL_DIR / "af3_hall" / "structure.py"),
            str(HALL_DIR / "af3_hall" / "mcmc.py"),
            str(HALL_DIR / "af3_hall" / "config.py"),
            str(ARGON_AUDIT),
        ],
        capture_output=True, text=True,
    )
    assert p_priv.returncode == 0, f"privacy audit failed:\n{p_priv.stdout}\n{p_priv.stderr}"
