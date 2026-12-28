"""Unit tests for Wave 10 Track A-v3B Rigid-Anchor M2 Recovery (`V3B_S4S5` -> Auto-Fallback `V3F_LCCL`)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DESIGN_DIR = REPO_ROOT / "scripts" / "design"
COLAB_DIR = REPO_ROOT / "scripts" / "colab"
for _p in (str(DESIGN_DIR), str(COLAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_common as cc  # noqa: E402
import n624_wave10_dryrun as w10  # noqa: E402
import n624_wave10_m2_v3b as v3b  # noqa: E402
import n624_wave10_recovery_dryrun as rec  # noqa: E402
import prep_m2_sushi345_crop as prep_m2  # noqa: E402
import reglyco_score as rs  # noqa: E402

ARGON_AUDIT = REPO_ROOT / "agents" / "argon-reviewer" / "tools" / "argon_audit.py"
SERVER_SH = REPO_ROOT / "scripts" / "server" / "run_n624_wave10_m2_v3b.sh"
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
        lines.append(
            f"{a.get('group', 'ATOM')} {idx} {a.get('el', 'C')} {a['atom']} {a['comp']} "
            f"{a['chain']} {int(a['resnum'])} {int(a['resnum'])} {a['chain']} {x:.3f} {y:.3f} {z:.3f}"
        )
    lines.append("#")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _extract_fb_seq(fb_atoms: list[dict]) -> str:
    res_comp = {}
    for a in fb_atoms:
        if a["chain"] == "A":
            res_comp.setdefault(int(a["resnum"]), a["comp"])
    return "".join(cc.AA3_TO_1[res_comp[r]] for r in range(1, 995))


def _make_passing_v3b_row(
    design_id: str,
    bb_id: str,
    seq: str,
    *,
    active_arm: str = v3b.ARM_V3B,
    is_ctl: int = 0,
    d_n624: float = 24.0,
    d_n523: float = 35.0,
) -> dict:
    hyg = w10.count_seq_hygiene(seq)
    is_v3f = active_arm == v3b.ARM_V3F
    row = {
        **w10.make_lineage_fields(
            module_role="M2_V3B_VAL",
            parent_backbone_id=bb_id,
            sequence_track="scrambled_ctl" if is_ctl else f"solublempnn_{active_arm.lower()}",
            parent_wt_id=bb_id,
            oracle_seed="1" if is_ctl else "1,2,3",
            seq=seq,
        ),
        "design_id": design_id,
        "active_arm": active_arm,
        "is_ctl": is_ctl,
        **hyg,
        "primary_ipTM": 0.12 if is_ctl else 0.80,
        "primary_ipSAE": 0.01 if is_ctl else 0.48,
        "ctld_comp_ipTM": 0.11 if is_ctl else 0.77,
        "ctld_comp_ipSAE": 0.01 if is_ctl else 0.45,
        "glyco_s1_ipTM": 0.10 if is_ctl else 0.76,
        "glyco_s2_ipTM": "" if is_ctl else 0.75,
        "glyco_s3_ipTM": "" if is_ctl else 0.72,
        "glyco_3seed_mean_ipTM": 0.10 if is_ctl else 0.7433,
        "glyco_3seed_min_ipTM": 0.10 if is_ctl else 0.72,
        "n_glyco_seeds": 1 if is_ctl else 3,
        "glyco_ipSAE": 0.01 if is_ctl else 0.44,
        "ipSAE": 0.01 if is_ctl else 0.44,
        "binder_pLDDT": 85.2,
        "m2_sushi4_c45": 0 if (is_ctl or is_v3f) else 12,
        "m2_sushi5c_c45": 0 if (is_ctl or is_v3f) else 9,
        "m2_lccl_c45": 0 if (is_ctl or not is_v3f) else 18,
        "fusion_ctld_c45": 0,
        "fusion_ctld_c45_3seed_max": 0,
        "full_bare_clash_3A": 0,
        "full_bare_clash_3A_3seed_max": 0,
        "a3g3f_glycan_clash_3A": 0,
        "a3g3f_glycan_clash_3A_3seed_max": 0,
        "holo_loop_clash_25A": 0,
        "holo_loop_clash_25A_3seed_max": 0,
        "anchor_align_rmsd": 0.42,
        "anchor_align_rmsd_3seed_max": 0.48,
        "anchor_bsa": 0.0 if is_ctl else 1320.0,
        "sushi4_bsa": 0.0 if (is_ctl or is_v3f) else 620.0,
        "sushi5_core_bsa": 0.0 if (is_ctl or is_v3f) else 700.0,
        "lccl_bsa": 0.0 if (is_ctl or not is_v3f) else 1320.0,
        "apo_pLDDT": 86.5,
        "apo_ca_rmsd": 0.68,
        "apo_monomer_ok": 1,
        "homodimer_ipTM": 0.12,
        "rg_norm": 2.24,
        "n_ss_segments": 3,
        "max_single_helix_frac": 0.37,
        "globularity_ok": 1,
        "term_rasa_complex": 0.65,
        "d_term_n624_glycent": d_n624,
        "d_term_glycent": d_n624,
        "d_term_n523_ca": d_n523,
        "d_term_n523_minus_n624": round(d_n523 - d_n624, 4),
        "directed_term_ok": 1,
        "reglyco_n624_accept": "" if is_ctl else 0.91,
        "reglyco_n523_accept": "" if is_ctl else 0.99,
        "reglyco_both_ok": "" if is_ctl else 1,
    }
    row["m2_v3b_pass"] = v3b.evaluate_m2_v3b_pass(row, require_reglyco=True)
    return row


def test_both_crops_pocket4_and_lccl_patch2_exact_geometry(tmp_path: Path) -> None:
    """Verify exact 356-tok V3B_S4S5 & 375-tok V3F_LCCL crops, 0 omitted walls, 12 bonds, MAN alpha, roundtrip."""
    if not FULL_BARE_CIF.exists() or not ARM2_CIF.exists():
        pytest.skip("full_bare_model.cif or arm2_a3g3f_model.cif not staged locally")

    rc = prep_m2.main([
        "--full-bare-cif", str(FULL_BARE_CIF),
        "--arm2-a3g3f-cif", str(ARM2_CIF),
        "--out-dir", str(tmp_path),
        "--pocket4-s4-s5-fullgly",
        "--lccl-patch2-fullgly",
    ])
    assert rc == 0

    fb_atoms = prep_m2.parse_cif_atoms(FULL_BARE_CIF)

    # 1) V3B_S4S5 Pocket #4 crop
    p4_map = json.loads((tmp_path / "m2_s4_s5_fullgly_p4_crop_map.json").read_text(encoding="utf-8"))
    assert p4_map["n_crop_residues"] == 120
    assert p4_map["n_glycan_heavy_atoms"] == 146
    assert p4_map["binder_seg_range"] == [70, 90]
    assert p4_map["max_total_tokens_with_binder"] == 356 <= 384
    assert p4_map["segments_full_bare"] == [[327, 331], [379, 385], [549, 616], [637, 644], [668, 688], [708, 718]]
    assert p4_map["n_struct_conn_bonds"] == 12
    assert p4_map["n_omitted_within_void_radius"] == 0
    assert p4_map["inert_shell_aa"] is None
    assert p4_map["hot_residues_present"] == [558, 559, 587, 608, 610, 611, 613, 712, 713, 715]
    rt_p4 = v3b.verify_rfd4_annotated_cif_roundtrip(
        tmp_path / "m2_s4_s5_fullgly_p4_crop.cif",
        expected_hotspots=prep_m2.POCKET4_HOTSPOTS_FULL_BARE,
        expected_n_crop_residues=120,
    )
    assert rt_p4["n_glycan_atoms"] == 146 and rt_p4["n_bonds"] == 12
    p4_txt = (tmp_path / "m2_s4_s5_fullgly_p4_crop.cif").read_text(encoding="utf-8")
    assert all(" ? ? ? ? ? sing " in ln for ln in p4_txt.splitlines() if ln.startswith("covale covale"))
    c_p4 = np.asarray(prep_m2.POCKET4_VOID_CENTER, dtype=np.float64)
    kept_p4 = set(p4_map["kept_resids_full_bare"])
    assert not [a for a in fb_atoms if a["chain"] == "A" and int(a["resnum"]) not in kept_p4 and float(np.linalg.norm(a["xyz"] - c_p4)) < 27.0]

    # 2) V3F_LCCL Patch #2_wide crop
    lccl_map = json.loads((tmp_path / "m2_lccl_fullgly_p2_crop_map.json").read_text(encoding="utf-8"))
    assert lccl_map["n_crop_residues"] == 144
    assert lccl_map["n_glycan_heavy_atoms"] == 146
    assert lccl_map["binder_seg_range"] == [68, 85]
    assert lccl_map["max_total_tokens_with_binder"] == 375 <= 384
    assert lccl_map["segments_full_bare"] == [[305, 408], [549, 558], [569, 583], [592, 596], [598, 602], [604, 608]]
    assert lccl_map["n_struct_conn_bonds"] == 12
    assert lccl_map["n_omitted_within_void_radius"] == 0
    assert lccl_map["inert_shell_aa"] is None
    assert lccl_map["hot_residues_present"] == [355, 357, 358, 359, 377, 379, 380, 381, 382, 385]
    rt_lccl = v3b.verify_rfd4_annotated_cif_roundtrip(
        tmp_path / "m2_lccl_fullgly_p2_crop.cif",
        expected_hotspots=prep_m2.LCCL_PATCH2_HOTSPOTS_FULL_BARE,
        expected_n_crop_residues=144,
    )
    assert rt_lccl["n_glycan_atoms"] == 146 and rt_lccl["n_bonds"] == 12
    # Explicitly verify C_IDXGRP == 0 on Chain A + glycans and 1 on Chain B in annotated CIF
    for cif_check in (tmp_path / "m2_s4_s5_fullgly_p4_crop.cif", tmp_path / "m2_lccl_fullgly_p2_crop.cif"):
        cols, in_l = [], False
        for raw in cif_check.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if s == "loop_":
                in_l, cols = False, []
            elif s.startswith("_atom_site."):
                in_l = True
                cols.append(s.split(".", 1)[1].strip())
            elif in_l and (s.startswith("ATOM ") or s.startswith("HETATM ")):
                row = dict(zip(cols, cc._split_cif_row(s)))
                if row["label_asym_id"] == "B":
                    assert row["condition_index-group_1_token"] == "1"
                else:
                    assert row["condition_index-group_1_token"] == "0"
            elif in_l and (s.startswith("#") or s.startswith("_")):
                in_l = False
    c_lccl = np.asarray(prep_m2.LCCL_PATCH2_VOID_CENTER, dtype=np.float64)
    kept_lccl = set(lccl_map["kept_resids_full_bare"])
    assert not [a for a in fb_atoms if a["chain"] == "A" and int(a["resnum"]) not in kept_lccl and float(np.linalg.norm(a["xyz"] - c_lccl)) < 26.0]


def test_disulfide_complete_slicing_549_726_and_411_726_excludes_c727(tmp_path: Path) -> None:
    """Verify 549..726 (178 aa, 8 Cys, 4 SS) and 411..726 (316 aa, 14 Cys, 7 SS) exclude C727 & slice A3M safely."""
    if not FULL_BARE_CIF.exists():
        pytest.skip("full_bare_model.cif not staged locally")

    fb_atoms = cc.parse_struct_heavy_atoms(FULL_BARE_CIF)
    fb_seq = _extract_fb_seq(fb_atoms)
    assert fb_seq[726] == "C"  # fb 727 is the inter-domain C727-C860 bond that must be excluded!
    hit = "A" * 400 + "xx" + "L" * 200 + "yy" + "V" * 394
    payload = {
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": fb_seq,
                    "unpairedMsa": f">q\n{fb_seq}\n>h1\n{hit}\n",
                    "pairedMsa": "",
                    "templates": [{"mmcif": "x"}],
                }
            }
        ]
    }
    p_json = tmp_path / "fb.json"
    p_json.write_text(json.dumps(payload), encoding="utf-8")

    s178, (unp178, _, tmpl178) = v3b.slice_factor_c_msa(
        p_json, fb_start=549, fb_end=726, expected_cys=8, n624_pos_1based=51
    )
    assert len(s178) == 178 and s178.count("C") == 8 and tmpl178 == []
    assert s178[47:53] == "CTTNGT"
    assert sum(1 for c in v3b.hall_pred.parse_a3m(unp178)[1][1] if not c.islower()) == 178

    s316, (unp316, _, _) = v3b.slice_factor_c_msa(
        p_json, fb_start=411, fb_end=726, expected_cys=14, n523_pos_1based=88, n624_pos_1based=189
    )
    assert len(s316) == 316 and s316.count("C") == 14
    assert s316[87:90] == "NLT" and s316[185:191] == "CTTNGT"
    assert sum(1 for c in v3b.hall_pred.parse_a3m(unp316)[1][1] if not c.islower()) == 316


def test_step0_router_v3b_rigid_and_hinge_auto_fallback_to_v3f(tmp_path: Path) -> None:
    """Step-0 router picks V3B_S4S5 when rigid (138 CAs, 16 non-cov pairs) and auto-routes to V3F_LCCL on hinge."""
    if not FULL_BARE_CIF.exists():
        pytest.skip("full_bare_model.cif not staged locally")

    fb_atoms = cc.parse_struct_heavy_atoms(FULL_BARE_CIF)
    fb_seq = _extract_fb_seq(fb_atoms)
    fb_json = tmp_path / "fb.json"
    fb_json.write_text(
        json.dumps({"sequences": [{"protein": {"id": "A", "sequence": fb_seq, "unpairedMsa": f">q\n{fb_seq}\n", "pairedMsa": "", "templates": []}}]}),
        encoding="utf-8",
    )

    def _slice_atoms(fb_lo: int, fb_hi: int, shift_s5: float = 0.0) -> list[dict]:
        out = []
        for a in fb_atoms:
            if a["chain"] == "A" and fb_lo <= int(a["resnum"]) <= fb_hi:
                xyz = np.asarray(a["xyz"], dtype=np.float64)
                if shift_s5 != 0.0 and int(a["resnum"]) >= 612:
                    xyz = xyz + np.array([shift_s5, 0.0, 0.0])
                out.append(dict(a, resnum=int(a["resnum"]) - fb_lo + 1, xyz=xyz))
        return out

    class _MockRouterRunner:
        def __init__(self, shift_s5: float) -> None:
            self.shift_s5 = shift_s5

        def predict_json(self, payload, out_dir, job_name):
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            is_178 = "549_726" in job_name
            atoms = _slice_atoms(549, 726, self.shift_s5) if is_178 else _slice_atoms(411, 726, self.shift_s5)
            cif_p = out_dir / f"{job_name}_model.cif"
            _write_minimal_cif(cif_p, atoms)
            sm = {"iptm": 0.0, "ptm": 0.88}
            cf = {"atom_chain_ids": ["A"] * 10, "atom_plddts": [89.0] * 10}
            (out_dir / f"{job_name}_summary_confidences.json").write_text(json.dumps(sm), encoding="utf-8")
            (out_dir / f"{job_name}_confidences.json").write_text(json.dumps(cf), encoding="utf-8")
            return cif_p, sm, cf

    # 1) Rigid -> routes to V3B_S4S5
    args_r = v3b.build_parser().parse_args([
        "--run", str(tmp_path / "run_rigid"), "--full-bare-cif", str(FULL_BARE_CIF),
        "--full-bare-json", str(fb_json), "stage_v3b_step0_router",
    ])
    assert v3b.cmd_stage_v3b_step0_router(args_r, runner=_MockRouterRunner(0.0)) == 0
    dec_r = json.loads((tmp_path / "run_rigid" / "v3b" / "step0_router.json").read_text(encoding="utf-8"))
    assert dec_r["active_arm"] == v3b.ARM_V3B and dec_r["hinge_detected"] is False
    assert dec_r["eval_549_726"]["n_anchor_ca"] == 138
    assert dec_r["eval_549_726"]["ref_s4_s5c_noncov_pairs"] == 16
    assert dec_r["eval_549_726"]["contact_recall"] == pytest.approx(1.0)

    # 2) Hinged (+10 A on Sushi5) -> logs V3B_HINGE_DETECTED and auto-routes to V3F_LCCL
    args_h = v3b.build_parser().parse_args([
        "--run", str(tmp_path / "run_hinge"), "--full-bare-cif", str(FULL_BARE_CIF),
        "--full-bare-json", str(fb_json), "stage_v3b_step0_router",
    ])
    assert v3b.cmd_stage_v3b_step0_router(args_h, runner=_MockRouterRunner(10.0)) == 0
    dec_h = json.loads((tmp_path / "run_hinge" / "v3b" / "step0_router.json").read_text(encoding="utf-8"))
    assert dec_h["active_arm"] == v3b.ARM_V3F and dec_h["hinge_detected"] is True
    assert dec_h["routing_tag"] == "V3B_HINGE_DETECTED"
    assert dec_h["eval_549_726"]["s4_s5c_ca_rmsd"] > 2.5


def test_anchor_excluded_clashes_directed_terminus_and_reglyco_mapping(tmp_path: Path) -> None:
    """Verify 2.7 A anchor H-bond -> 0 clash, <2.2 A intra -> caught, CTLD -> caught, V3F N624<N523-4A, ReGlyco +25."""
    if not FULL_BARE_CIF.exists() or not ARM2_CIF.exists():
        pytest.skip("full_bare_model.cif or arm2_a3g3f_model.cif not staged locally")

    fb_atoms = cc.parse_struct_heavy_atoms(FULL_BARE_CIF)
    arm2_atoms = cc.parse_struct_heavy_atoms(ARM2_CIF)

    for arm, void_c, hot_res, excl_ranges in (
        (v3b.ARM_V3B, prep_m2.POCKET4_VOID_CENTER, (613, 712, 713, 715), v3b.FB_S4S5_ANCHOR_RANGES),
        (v3b.ARM_V3F, prep_m2.LCCL_PATCH2_VOID_CENTER, (359, 380, 381, 382), (v3b.FB_LCCL_RANGE,)),
    ):
        vc = np.asarray(void_c, dtype=np.float64)
        anc_set = {r for lo, hi in excl_ranges for r in range(lo, hi + 1)}
        anc_atoms = [a for a in fb_atoms if a["chain"] == "A" and int(a["resnum"]) in anc_set]
        anc_xyz = np.asarray([a["xyz"] for a in anc_atoms], dtype=np.float64)
        non_anc_xyz = np.asarray(
            [a["xyz"] for a in fb_atoms if not (a["chain"] == "A" and int(a["resnum"]) in anc_set)],
            dtype=np.float64,
        )
        hb_pt, src_pt = None, None
        for a in anc_atoms:
            if int(a["resnum"]) not in hot_res:
                continue
            p = np.asarray(a["xyz"], dtype=np.float64)
            v = vc - p
            v = v / (np.linalg.norm(v) + 1e-8)
            cand = p + 2.7 * v
            if float(np.linalg.norm(anc_xyz - cand[None, :], axis=1).min()) >= 2.55 and float(np.linalg.norm(non_anc_xyz - cand[None, :], axis=1).min()) >= 3.5:
                hb_pt, src_pt = cand, p
                break
        assert hb_pt is not None and src_pt is not None

        b_hb = [{"group": "ATOM", "chain": "B", "resnum": 1, "comp": "SER", "atom": "OG", "el": "O", "xyz": hb_pt}]
        cl_hb = v3b.compute_v3b_full_bare_clashes(anc_atoms + b_hb, b_hb, fb_atoms, active_arm=arm)
        assert cl_hb["full_bare_clash_3A"] == 0 and cl_hb["full_bare_clash_25A"] == 0

        v_dir = (vc - src_pt) / (np.linalg.norm(vc - src_pt) + 1e-8)
        b_sev = [{"group": "ATOM", "chain": "B", "resnum": 1, "comp": "SER", "atom": "OG", "el": "O", "xyz": src_pt + 1.9 * v_dir}]
        cl_sev = v3b.compute_v3b_full_bare_clashes(anc_atoms + b_sev, b_sev, fb_atoms, active_arm=arm)
        assert cl_sev["intra_anchor_clash_22A"] >= 1 and cl_sev["full_bare_clash_3A"] >= 1

        ctld_pt = next(np.asarray(a["xyz"], dtype=np.float64) for a in fb_atoms if a["chain"] == "A" and int(a["resnum"]) == 450)
        b_ctld = [{"group": "ATOM", "chain": "B", "resnum": 1, "comp": "ALA", "atom": "CB", "el": "C", "xyz": ctld_pt + np.array([2.7, 0.0, 0.0])}]
        cl_ctld = v3b.compute_v3b_full_bare_clashes(anc_atoms + b_ctld, b_ctld, fb_atoms, active_arm=arm)
        assert cl_ctld["full_bare_ext_clash_3A"] >= 1 and cl_ctld["full_bare_clash_3A"] >= 1

        # Verify full_bare-mapped complex PDB maps BOTH A:624 and A:523 via reglyco_score --auto-uniprot-624
        pdb_out = v3b.write_full_bare_mapped_complex_pdb(fb_atoms, b_hb, tmp_path / f"{arm}_mapped.pdb")
        tgt_lines, bnd_lines = rs.split_chains(rs.read_pdb_lines(pdb_out), "A", "B")
        assert len(bnd_lines) == 1
        offset = rs.auto_uniprot_624_offset(tgt_lines)
        assert offset == 25
        ren = rs.renumber(tgt_lines, offset)
        rmap = {int(ln[22:26]): ln[17:20].strip() for ln in ren}
        assert rmap[624] == "ASN" and rmap[523] == "ASN"

    # Directed terminus N624 <= N523 - 4.0 A margin gate for V3F_LCCL
    seq = "SKEEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAEQ"
    r_v3f_ok = _make_passing_v3b_row("f_ok", "bb1", seq, active_arm=v3b.ARM_V3F, d_n624=27.5, d_n523=32.5)
    r_v3f_fail_margin = _make_passing_v3b_row("f_bad", "bb2", seq, active_arm=v3b.ARM_V3F, d_n624=28.0, d_n523=31.5)
    r_v3f_fail_margin2 = _make_passing_v3b_row("f_bad2", "bb3", seq, active_arm=v3b.ARM_V3F, d_n624=28.0, d_n523=31.9)
    r_v3f_fail_margin3 = _make_passing_v3b_row("f_bad3", "bb4", seq, active_arm=v3b.ARM_V3F, d_n624=28.0, d_n523=31.99)
    r_v3f_fail_4a = _make_passing_v3b_row("f_bad4", "bb5", seq, active_arm=v3b.ARM_V3F, d_n624=28.0, d_n523=31.0)
    r_v3f_close_n523 = _make_passing_v3b_row("f_bad5", "bb6", seq, active_arm=v3b.ARM_V3F, d_n624=28.0, d_n523=32.0)  # 28 <= 32-4 == 28 -> OK!
    r_v3f_fail_39 = _make_passing_v3b_row("f_bad6", "bb7", seq, active_arm=v3b.ARM_V3F, d_n624=28.0, d_n523=31.5)
    r_v3f_fail_only_margin = _make_passing_v3b_row("f_bad7", "bb8", seq, active_arm=v3b.ARM_V3F, d_n624=29.0, d_n523=34.0)  # >28
    r_v3f_tight = _make_passing_v3b_row("f_tight", "bb9", seq, active_arm=v3b.ARM_V3F, d_n624=28.0, d_n523=32.0)
    r_v3f_fail_pure_margin = _make_passing_v3b_row("f_pm", "bb10", seq, active_arm=v3b.ARM_V3F, d_n624=28.0, d_n523=31.8)
    assert r_v3f_ok["m2_v3b_pass"] == 1
    assert r_v3f_tight["m2_v3b_pass"] == 1
    assert r_v3f_fail_margin["m2_v3b_pass"] == 0
    assert r_v3f_fail_only_margin["m2_v3b_pass"] == 0
    assert v3b.evaluate_m2_v3b_pass({**r_v3f_ok, "d_term_n624_glycent": 27.5, "d_term_n523_ca": 31.0}) == 0
    assert v3b.evaluate_m2_v3b_pass({**r_v3f_ok, "d_term_n624_glycent": 28.0, "d_term_n523_ca": 32.0}) == 1
    assert v3b.evaluate_m2_v3b_pass({**r_v3f_ok, "d_term_n624_glycent": 28.0, "d_term_n523_ca": 31.9}) == 0
    # Explicitly test N523 >= 32.0 passing while N624 > N523 - 4.0 fails (e.g. d_n624=28.0, d_n523=31.9 fails both; d_n624=29.0 fails d_n624<=28; wait: 28.0 + 4.0 == 32.0, so d_n624=27.5 & d_n523=31.0 fails N523, while d_n624=28.0 & d_n523=32.0 is the boundary! For V3F, check evaluate_v3b_geometry_in_full_bare with max_d_term_n624=30.0 & d_n624=28.5, d_n523=32.0 -> fails margin!)
    assert r_v3f_fail_4a["m2_v3b_pass"] == 0 and r_v3f_fail_pure_margin["m2_v3b_pass"] == 0 and r_v3f_close_n523["m2_v3b_pass"] == 1 and r_v3f_fail_39["m2_v3b_pass"] == 0 and r_v3f_fail_margin2["m2_v3b_pass"] == 0 and r_v3f_fail_margin3["m2_v3b_pass"] == 0


@pytest.mark.parametrize("active_arm", [v3b.ARM_V3B, v3b.ARM_V3F])
def test_mocked_af3_triage_and_full_val_both_arms(tmp_path: Path, active_arm: str) -> None:
    """Mocked-AF3 end-to-end test on BOTH V3B_S4S5 and V3F_LCCL: triage -> full_val (3-seed + 2 controls)."""
    if not FULL_BARE_CIF.exists() or not ARM2_CIF.exists():
        pytest.skip("full_bare_model.cif or arm2_a3g3f_model.cif not staged locally")

    fb_atoms = cc.parse_struct_heavy_atoms(FULL_BARE_CIF)
    fb_seq = _extract_fb_seq(fb_atoms)
    fb_json = tmp_path / "fb.json"
    fb_json.write_text(
        json.dumps({"sequences": [{"protein": {"id": "A", "sequence": fb_seq, "unpairedMsa": f">q\n{fb_seq}\n", "pairedMsa": "", "templates": []}}]}),
        encoding="utf-8",
    )

    void_c = np.asarray(
        prep_m2.POCKET4_VOID_CENTER if active_arm == v3b.ARM_V3B else prep_m2.LCCL_PATCH2_VOID_CENTER,
        dtype=np.float64,
    )
    fb_all_xyz = np.asarray([a["xyz"] for a in fb_atoms], dtype=np.float64)

    def _find_pt(ranges: tuple[tuple[int, int], ...]) -> np.ndarray:
        dom = np.asarray(
            [a["xyz"] for a in fb_atoms if a["chain"] == "A" and any(lo <= int(a["resnum"]) <= hi for lo, hi in ranges)],
            dtype=np.float64,
        )
        for idx in np.argsort(np.linalg.norm(dom - void_c[None, :], axis=1))[:60]:
            p = dom[idx]
            v = void_c - p
            v = v / (np.linalg.norm(v) + 1e-8)
            cand = p + 3.8 * v
            if float(np.linalg.norm(fb_all_xyz - cand[None, :], axis=1).min()) >= 3.3:
                return cand
        return void_c

    if active_arm == v3b.ARM_V3B:
        pt1 = _find_pt((v3b.FB_S4_RANGE,))
        pt2 = _find_pt(v3b.FB_S5_CORE_RANGES)
    else:
        pt1 = _find_pt((v3b.FB_LCCL_RANGE,))
        pt2 = pt1 + np.array([0.1, 0.1, 0.1])

    def _binder_atoms(seq: str, near: bool) -> list[dict]:
        out = []
        base = void_c if near else (void_c + np.array([60.0, 0.0, 0.0]))
        for i in range(len(seq)):
            if near and i < 5:
                ca = pt1 + np.array([0.04 * i, 0.0, 0.0])
            elif near and i < 10:
                ca = pt2 + np.array([0.04 * (i - 5), 0.0, 0.0])
            else:
                th = i * 0.6
                ca = base + np.array([2.5 * np.cos(th), 2.5 * np.sin(th), ((i % 8) - 4) * 0.4])
            out.append({"group": "ATOM", "chain": "B", "resnum": i + 1, "comp": "ALA", "atom": "N", "el": "N", "xyz": ca + np.array([-0.15, 0.05, -0.05])})
            out.append({"group": "ATOM", "chain": "B", "resnum": i + 1, "comp": "ALA", "atom": "CA", "el": "C", "xyz": ca})
            out.append({"group": "ATOM", "chain": "B", "resnum": i + 1, "comp": "ALA", "atom": "C", "el": "C", "xyz": ca + np.array([0.15, -0.05, 0.05])})
        return out

    def _target_atoms_for_seq(t_seq: str) -> list[dict]:
        idx0 = fb_seq.index(t_seq)
        lo, hi = idx0 + 1, idx0 + len(t_seq)
        return [dict(a, resnum=int(a["resnum"]) - lo + 1) for a in fb_atoms if a["chain"] == "A" and lo <= int(a["resnum"]) <= hi]

    seq1 = "SKEEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAEQ"
    seq2 = "SREEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAER"

    class _MockRunner:
        def __init__(self, fail_ctld: bool = False) -> None:
            self.fail_ctld = fail_ctld
            self.calls: list[str] = []

        def predict_json(self, payload, out_dir, job_name):
            self.calls.append(job_name)
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            is_ctl = "_iface_ctl" in job_name or "_r5_ctl" in job_name
            is_apo = "_apo_" in job_name
            is_hd = "_homodimer_" in job_name
            b_ent = next((e["protein"] for e in payload["sequences"] if "protein" in e and e["protein"]["id"] == "B"), None)
            a_ent = next((e["protein"] for e in payload["sequences"] if "protein" in e and e["protein"]["id"] == "A"), None)
            b_seq = b_ent["sequence"] if b_ent else seq1
            if is_apo or is_hd:
                atoms_out = _binder_atoms(b_seq, near=True)
            else:
                atoms_out = _target_atoms_for_seq(a_ent["sequence"]) + _binder_atoms(b_seq, near=(not is_ctl))
            cif_p = out_dir / f"{job_name}_model.cif"
            _write_minimal_cif(cif_p, atoms_out)
            if is_hd:
                sm, chains = {"iptm": 0.11, "ptm": 0.86}, ["A", "A", "B", "B"]
            elif is_apo:
                sm, chains = {"iptm": 0.0, "ptm": 0.88}, ["B", "B", "B", "B"]
            else:
                ip = 0.12 if (is_ctl or (self.fail_ctld and "ctld_comp" in job_name)) else 0.78
                n_ch = len(payload["sequences"])
                pair_mat = [[0.0] * n_ch for _ in range(n_ch)]
                pair_mat[1] = [ip if j == 0 else (0.04 if j > 1 else 0.0) for j in range(n_ch)]
                pair_mat[0][1] = ip
                sm = {"iptm": ip, "ptm": 0.85, "chain_iptm": [ip, ip] + [0.04] * (n_ch - 2), "chain_pair_iptm": pair_mat}
                chains = ["A", "A", "A", "B", "B", "B"]
            pae_v = 25.0 if (is_ctl or (self.fail_ctld and "ctld_comp" in job_name)) else 2.2
            pae = [[1.0 if chains[i] == chains[j] else pae_v for j in range(len(chains))] for i in range(len(chains))]
            cf = {"token_chain_ids": chains, "pae": pae, "atom_chain_ids": [a["chain"] for a in atoms_out], "atom_plddts": [86.0] * len(atoms_out)}
            (out_dir / f"{job_name}_summary_confidences.json").write_text(json.dumps(sm), encoding="utf-8")
            (out_dir / f"{job_name}_confidences.json").write_text(json.dumps(cf), encoding="utf-8")
            return cif_p, sm, cf

    run = tmp_path / f"run_{active_arm}"
    w10.write_lineage_tsv(
        run / "v3b" / "m2_v3b_solmpnn.tsv",
        [
            {**w10.make_lineage_fields(module_role="M2_V3B_MPNN", parent_backbone_id="bb1", sequence_track="sol", seq=seq1), "design_id": "d1_sol1", "sequence": seq1},
            {**w10.make_lineage_fields(module_role="M2_V3B_MPNN", parent_backbone_id="bb2", sequence_track="sol", seq=seq2), "design_id": "d2_sol1", "sequence": seq2},
        ],
    )
    runner = _MockRunner(fail_ctld=False)
    args_t = v3b.build_parser().parse_args([
        "--run", str(run), "--force-arm", active_arm, "--full-bare-cif", str(FULL_BARE_CIF),
        "--full-bare-json", str(fb_json), "--arm2-a3g3f-cif", str(ARM2_CIF), "stage_v3b_triage",
    ])
    assert v3b.cmd_stage_v3b_triage(args_t, runner=runner) == 0

    args_v = v3b.build_parser().parse_args([
        "--run", str(run), "--force-arm", active_arm, "--full-bare-cif", str(FULL_BARE_CIF),
        "--full-bare-json", str(fb_json), "--arm2-a3g3f-cif", str(ARM2_CIF), "stage_v3b_full_val",
    ])
    assert v3b.cmd_stage_v3b_full_val(args_v, runner=runner) == 0
    rows = v3b.gb.read_tsv(run / "v3b" / "m2_v3b_pre_reglyco.tsv")
    assert len(rows) == 4 and sum(int(r["is_ctl"]) for r in rows) == 2
    ctl_rows = [r for r in rows if int(r["is_ctl"]) == 1]
    assert all(r["design_id"].endswith("_iface_ctl") and r["sequence_track"] == "folded_iface_ctl" for r in ctl_rows)
    assert all(float(r["ctld_comp_iface_pae"]) <= v3b.MAX_CTLD_IFACE_PAE for r in rows if int(r["is_ctl"]) == 0)
    assert any("_glyco_s2" in c for c in runner.calls) and any("_glyco_s3" in c for c in runner.calls)
    if active_arm == v3b.ARM_V3B:
        assert any("_ctld_glyco_s1" in c for c in runner.calls)

    # Step-3 breaker test (exit 2 when 0 pass ctld_comp)
    run_cb = tmp_path / f"run_cb_{active_arm}"
    w10.write_lineage_tsv(
        run_cb / "v3b" / "m2_v3b_solmpnn.tsv",
        [{**w10.make_lineage_fields(module_role="M2_V3B_MPNN", parent_backbone_id="bb1", sequence_track="sol", seq=seq1), "design_id": "d1_sol1", "sequence": seq1}],
    )
    args_cb = v3b.build_parser().parse_args([
        "--run", str(run_cb), "--force-arm", active_arm, "--full-bare-cif", str(FULL_BARE_CIF),
        "--full-bare-json", str(fb_json), "--arm2-a3g3f-cif", str(ARM2_CIF), "stage_v3b_triage",
    ])
    assert v3b.cmd_stage_v3b_triage(args_cb, runner=_MockRunner(fail_ctld=True)) == 2


def test_argon_audit_accepts_passing_v3b_and_v3f_and_rejects_zero_pass(tmp_path: Path) -> None:
    """Verify argon_audit.py --profile m2_anchor --min-pass-count 2 accepts both V3B & V3F, and exits 2 on 0-pass."""
    seq1 = "SKEEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAEQ"
    seq2 = "SREEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAER"
    ctl1 = rec.make_clean_scrambled_control(seq1, "v3b_ctl1")
    ctl2 = rec.make_clean_scrambled_control(seq2, "v3b_ctl2")

    for arm in (v3b.ARM_V3B, v3b.ARM_V3F):
        p1 = _make_passing_v3b_row(f"{arm}_d1", "bb1", seq1, active_arm=arm)
        p2 = _make_passing_v3b_row(f"{arm}_d2", "bb2", seq2, active_arm=arm)
        c1 = _make_passing_v3b_row(f"{arm}_d1_r5_ctl", "bb1", ctl1, active_arm=arm, is_ctl=1)
        c2 = _make_passing_v3b_row(f"{arm}_d2_r5_ctl", "bb2", ctl2, active_arm=arm, is_ctl=1)
        assert p1["m2_v3b_pass"] == 1 and p2["m2_v3b_pass"] == 1

        prom = v3b.build_m2_v3b_promoted_table([p1, p2, c1, c2])
        tsv_ok = tmp_path / f"{arm}_promoted.tsv"
        w10.write_lineage_tsv(tsv_ok, prom)
        res = subprocess.run(
            [
                sys.executable, str(ARGON_AUDIT),
                "--check-round", str(tsv_ok), "--profile", "m2_anchor", "--min-pass-count", "2",
                "--check-sequences", str(tsv_ok), "--name-col", "design_id", "--forbid-sequon",
                "--json",
            ],
            capture_output=True, text=True,
        )
        assert res.returncode == 0, f"{arm} failed audit:\n{res.stdout}\n{res.stderr}"
        assert json.loads(res.stdout)["verdict"] == "ACCEPTED"

    # Regression: seed-1 has 0 clash, seed-2 has clash > 0 (full_bare OR glycan) -> rejected by BOTH evaluate_m2_v3b_pass & argon_audit
    for clash_col in ("full_bare_clash_3A_3seed_max", "a3g3f_glycan_clash_3A_3seed_max"):
        seed2_bad = {**_make_passing_v3b_row("v3b_s2_clash", "bb1", seq1, active_arm=v3b.ARM_V3B), clash_col: 3}
        assert seed2_bad["full_bare_clash_3A"] == 0 and seed2_bad["a3g3f_glycan_clash_3A"] == 0
        assert v3b.evaluate_m2_v3b_pass(seed2_bad, require_reglyco=True) == 0
        s2_tsv = tmp_path / f"s2_{clash_col}.tsv"
        w10.write_lineage_tsv(
            s2_tsv,
            [seed2_bad, _make_passing_v3b_row("d1_r5_ctl", "bb1", ctl1, is_ctl=1)],
        )
        res_s2 = subprocess.run(
            [sys.executable, str(ARGON_AUDIT), "--check-round", str(s2_tsv), "--profile", "m2_anchor", "--min-pass-count", "1", "--json"],
            capture_output=True, text=True,
        )
        assert res_s2.returncode == 2, f"Expected ROUND_FAILED for {clash_col}>0:\n{res_s2.stdout}"
        assert json.loads(res_s2.stdout)["verdict"] == "ROUND_FAILED"

    # Control-only promoted.tsv exits 2 (ROUND_FAILED_ZERO_PASS)
    ctl_only_tsv = tmp_path / "ctl_only.tsv"
    w10.write_lineage_tsv(
        ctl_only_tsv,
        [
            _make_passing_v3b_row("d1_r5_ctl", "bb1", ctl1, is_ctl=1),
            _make_passing_v3b_row("d2_r5_ctl", "bb2", ctl2, is_ctl=1),
        ],
    )
    res0 = subprocess.run(
        [sys.executable, str(ARGON_AUDIT), "--check-round", str(ctl_only_tsv), "--profile", "m2_anchor", "--min-pass-count", "2", "--json"],
        capture_output=True, text=True,
    )
    assert res0.returncode == 2
    assert json.loads(res0.stdout)["verdict"] == "ROUND_FAILED"

    # Broken negative control (primary_ipTM >= 0.35) exits 3 (ASSAY_INVALID)
    bad_ctl_tsv = tmp_path / "bad_ctl.tsv"
    w10.write_lineage_tsv(bad_ctl_tsv, [{**_make_passing_v3b_row("d1_r5_ctl", "bb1", ctl1, is_ctl=1), "primary_ipTM": 0.45}])
    res3 = subprocess.run(
        [sys.executable, str(ARGON_AUDIT), "--check-round", str(bad_ctl_tsv), "--profile", "m2_anchor", "--min-pass-count", "0", "--json"],
        capture_output=True, text=True,
    )
    assert res3.returncode == 3
    assert json.loads(res3.stdout)["verdict"] == "ASSAY_INVALID"


def test_dry_check_report_malformed_json_bash_syntax_and_privacy(tmp_path: Path) -> None:
    """Verify --dry-check, malformed JSON guard in stage_report, bash -n, and Argon privacy audit."""
    assert v3b.main(["--dry-check", "--run", str(tmp_path / "run")]) == 0

    rep_run = tmp_path / "rep_run"
    (rep_run / "logs").mkdir(parents=True)
    (rep_run / "logs" / "audit_bad.json").write_text("{broken", encoding="utf-8")
    assert v3b.main(["--run", str(rep_run), "stage_report"]) == 0
    rep = json.loads((rep_run / "m2_v3b_report.json").read_text(encoding="utf-8"))
    assert "error" in rep["argon_audits"]["audit_bad"]

    p_sh = subprocess.run(["bash", "-n", str(SERVER_SH)], capture_output=True, text=True)
    assert p_sh.returncode == 0, p_sh.stderr

    p_priv = subprocess.run(
        [
            sys.executable, str(ARGON_AUDIT),
            "--check-privacy",
            str(DESIGN_DIR / "n624_wave10_m2_v3b.py"),
            str(SERVER_SH),
            str(COLAB_DIR / "prep_m2_sushi345_crop.py"),
            str(ARGON_AUDIT),
        ],
        capture_output=True, text=True,
    )
    assert p_priv.returncode == 0, f"privacy audit failed:\n{p_priv.stdout}\n{p_priv.stderr}"


def test_v3b_disordered_loop_630_669_exclusion_and_holo_loop_clash_rejection(tmp_path: Path) -> None:
    """In V3B_S4S5 ONLY, 630..669 is excluded on rigid-apo full_bare, while <2.5 A holo loop clash is rejected."""
    if not FULL_BARE_CIF.exists():
        pytest.skip("full_bare_model.cif not staged locally")

    fb_atoms = cc.parse_struct_heavy_atoms(FULL_BARE_CIF)
    non_s4s5_xyz = np.asarray(
        [a["xyz"] for a in fb_atoms if not (a["chain"] == "A" and 549 <= int(a["resnum"]) <= 726)],
        dtype=np.float64,
    )
    loop_atoms = [a for a in fb_atoms if a["chain"] == "A" and 630 <= int(a["resnum"]) <= 669]
    assert loop_atoms
    # Pick a disordered-loop atom far from all non-(549..726) atoms
    loop_pt = None
    for a in loop_atoms:
        p = np.asarray(a["xyz"], dtype=np.float64)
        if float(np.linalg.norm(non_s4s5_xyz - p[None, :], axis=1).min()) >= 6.0:
            loop_pt = p
            break
    assert loop_pt is not None

    # Binder atom placed 2.0 A from disordered loop 630..669 in full_bare frame (with holo Chain A having only rigid anchor)
    s4_only_holo = [a for a in fb_atoms if a["chain"] == "A" and 549 <= int(a["resnum"]) <= 611]
    b_on_loop = [{"group": "ATOM", "chain": "B", "resnum": 1, "comp": "ALA", "atom": "CB", "el": "C", "xyz": loop_pt + np.array([2.0, 0.0, 0.0])}]

    cl_v3b = v3b.compute_v3b_full_bare_clashes(s4_only_holo + b_on_loop, b_on_loop, fb_atoms, active_arm=v3b.ARM_V3B)
    assert cl_v3b["full_bare_ext_clash_3A"] == 0
    assert cl_v3b["full_bare_clash_3A"] == 0

    # V3F_LCCL does NOT exclude 630..669 -> still flagged as external clash
    lccl_holo = [a for a in fb_atoms if a["chain"] == "A" and 305 <= int(a["resnum"]) <= 399]
    cl_v3f = v3b.compute_v3b_full_bare_clashes(lccl_holo + b_on_loop, b_on_loop, fb_atoms, active_arm=v3b.ARM_V3F)
    assert cl_v3f["full_bare_ext_clash_3A"] >= 1
    assert cl_v3f["full_bare_clash_3A"] >= 1

    # Holo AF3 complex (549..726 with 630..669 physically present): < 2.5 A rejected, >= 2.6 A accepted
    s4s5_holo = [
        dict(a, resnum=int(a["resnum"]) - 549 + 1)
        for a in fb_atoms
        if a["chain"] == "A" and 549 <= int(a["resnum"]) <= 726
    ]
    cif_clash = tmp_path / "holo_loop_clash.cif"
    _write_minimal_cif(cif_clash, s4s5_holo + b_on_loop)
    c_clash = v3b.score_v3b_af3_contacts(cif_clash, fb_start=549)
    assert c_clash["holo_loop_clash_25A"] >= 1

    # Place binder atom safely far (> 20 A) from 630..669 -> 0 holo_loop_clash_25A
    b_clear = [{"group": "ATOM", "chain": "B", "resnum": 1, "comp": "ALA", "atom": "CB", "el": "C", "xyz": loop_pt + np.array([25.0, 25.0, 25.0])}]
    cif_clear = tmp_path / "holo_loop_clear.cif"
    _write_minimal_cif(cif_clear, s4s5_holo + b_clear)
    c_clear = v3b.score_v3b_af3_contacts(cif_clear, fb_start=549)
    assert c_clear["holo_loop_clash_25A"] == 0

    # Verify evaluate_v3b_primary_triage, evaluate_v3b_ctld_triage, evaluate_m2_v3b_pass, and argon_audit reject holo_loop_clash_25A > 0
    seq = "SKEEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAEQ"
    ctl = rec.make_clean_scrambled_control(seq, "loop_ctl")
    base = _make_passing_v3b_row("v3b_loop_ok", "bb1", seq, active_arm=v3b.ARM_V3B)
    assert base["m2_v3b_pass"] == 1
    assert v3b.evaluate_v3b_primary_triage({**base, "holo_loop_clash_25A": 1}, active_arm=v3b.ARM_V3B) == 0
    assert v3b.evaluate_v3b_ctld_triage({**base, "holo_loop_clash_25A": 1}) == {"ctld_triage_pass": 0, "step3_cb_pass": 0}
    assert v3b.evaluate_m2_v3b_pass({**base, "holo_loop_clash_25A": 1}, require_reglyco=True) == 0
    assert v3b.evaluate_m2_v3b_pass({**base, "holo_loop_clash_25A_3seed_max": 2}, require_reglyco=True) == 0

    bad_loop_tsv = tmp_path / "bad_loop.tsv"
    w10.write_lineage_tsv(
        bad_loop_tsv,
        [{**base, "holo_loop_clash_25A_3seed_max": 1}, _make_passing_v3b_row("d1_r5_ctl", "bb1", ctl, is_ctl=1)],
    )
    res_l = subprocess.run(
        [sys.executable, str(ARGON_AUDIT), "--check-round", str(bad_loop_tsv), "--profile", "m2_anchor", "--min-pass-count", "1", "--json"],
        capture_output=True, text=True,
    )
    assert res_l.returncode == 2
    assert json.loads(res_l.stdout)["verdict"] == "ROUND_FAILED"


def test_v3b_anchor_align_rmsd_and_32_5_10a_terminus_gate_and_tier1_sort(tmp_path: Path) -> None:
    """Verify anchor_align_rmsd <= 1.0 A (rejects 7.49 A outlier), V3B 32.5 A / 34.0 A / 10 A margin + Tier-1 sort."""
    ev_base = {
        "anchor_align_rmsd": 0.65,
        "full_bare_clash_25A": 0,
        "full_bare_clash_3A": 0,
        "a3g3f_glycan_clash_3A": 0,
        "min_dist_n624_nd2": 12.0,
        "anchor_bsa": 1350.0,
        "sushi4_bsa": 600.0,
        "sushi5_core_bsa": 450.0,
        "directed_term_ok": 1,
    }
    glob_ok = {"globularity_ok": 1}
    g_ok = v3b.evaluate_v3b_pre_mpnn_gates(ev_base, glob_ok, active_arm=v3b.ARM_V3B)
    assert g_ok["anchor_align_ok"] == 1 and g_ok["m2_v3b_gates_pass"] == 1 and g_ok["step1_cb_pass"] == 1

    # Misaligned outlier v3b_s4s5_004 at 7.49 A MUST be rejected by BOTH strict & step1_cb_pass!
    g_bad = v3b.evaluate_v3b_pre_mpnn_gates({**ev_base, "anchor_align_rmsd": 7.49}, glob_ok, active_arm=v3b.ARM_V3B)
    assert g_bad["anchor_align_ok"] == 0 and g_bad["m2_v3b_gates_pass"] == 0 and g_bad["step1_cb_pass"] == 0

    seq1 = "SKEEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAEQ"
    seq2 = "SREEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAER"
    ctl1 = rec.make_clean_scrambled_control(seq1, "align_ctl")

    # V3B_S4S5 Tier-2 passer (d_n624=31.2 <= 32.5, d_n523=43.5 >= 34.0, margin=12.3 >= 10.0)
    r_tier2 = _make_passing_v3b_row("v3b_t2", "bb1", seq1, active_arm=v3b.ARM_V3B, d_n624=31.2, d_n523=43.5)
    assert r_tier2["m2_v3b_pass"] == 1
    # V3B_S4S5 Tier-1 passer (d_n624=26.5 <= 28.0, slightly lower ipTM) MUST sort ahead of Tier-2 in promoted table!
    r_tier1 = {
        **_make_passing_v3b_row("v3b_t1", "bb2", seq2, active_arm=v3b.ARM_V3B, d_n624=26.5, d_n523=39.0),
        "glyco_3seed_mean_ipTM": 0.72,
    }
    r_tier2_hi = {**r_tier2, "glyco_3seed_mean_ipTM": 0.85}
    prom = v3b.build_m2_v3b_promoted_table([r_tier2_hi, r_tier1])
    assert [r["design_id"] for r in prom] == ["v3b_t1", "v3b_t2"]

    # Boundary rejections for V3B_S4S5:
    assert v3b.evaluate_m2_v3b_pass({**r_tier2, "d_term_n624_glycent": 32.6, "d_term_n523_ca": 45.0}) == 0  # > 32.5
    assert v3b.evaluate_m2_v3b_pass({**r_tier2, "d_term_n624_glycent": 23.0, "d_term_n523_ca": 33.9}) == 0  # < 34.0
    assert v3b.evaluate_m2_v3b_pass({**r_tier2, "d_term_n624_glycent": 30.0, "d_term_n523_ca": 39.5}) == 0  # margin 9.5 < 10.0
    assert v3b.evaluate_m2_v3b_pass({**r_tier2, "term_rasa_complex": 0.35}) == 0  # RASA < 0.40
    assert v3b.evaluate_m2_v3b_pass({**r_tier2, "anchor_align_rmsd": 1.25}) == 0  # align > 1.0
    # V3F_LCCL remains STRICT at <= 28.0 A!
    r_v3f_over28 = _make_passing_v3b_row("v3f_bad", "bb3", seq1, active_arm=v3b.ARM_V3F, d_n624=29.0, d_n523=42.0)
    assert r_v3f_over28["m2_v3b_pass"] == 0

    # Argon audit accepts V3B_S4S5 at 31.2 A (margin 12.3 A >= 10 A) and rejects margin < 10 A or align > 1.0 A
    ok_tsv = tmp_path / "v3b_t2_ok.tsv"
    w10.write_lineage_tsv(ok_tsv, [r_tier2, _make_passing_v3b_row("d1_r5_ctl", "bb1", ctl1, is_ctl=1)])
    res_ok = subprocess.run(
        [sys.executable, str(ARGON_AUDIT), "--check-round", str(ok_tsv), "--profile", "m2_anchor", "--min-pass-count", "1", "--json"],
        capture_output=True, text=True,
    )
    assert res_ok.returncode == 0, res_ok.stdout
    assert json.loads(res_ok.stdout)["verdict"] == "ACCEPTED"

    bad_margin_tsv = tmp_path / "v3b_bad_margin.tsv"
    w10.write_lineage_tsv(
        bad_margin_tsv,
        [{**r_tier2, "d_term_n624_glycent": 30.0, "d_term_n523_ca": 39.5}, _make_passing_v3b_row("d1_r5_ctl", "bb1", ctl1, is_ctl=1)],
    )
    res_bm = subprocess.run(
        [sys.executable, str(ARGON_AUDIT), "--check-round", str(bad_margin_tsv), "--profile", "m2_anchor", "--min-pass-count", "1", "--json"],
        capture_output=True, text=True,
    )
    assert res_bm.returncode == 2
    assert json.loads(res_bm.stdout)["verdict"] == "ROUND_FAILED"


def test_run_rfd4_v3b_reuses_existing_24_cifs_without_rerunning_rfd4(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When 24 CIFs already exist under gen_rfd4_v3b_s4s5/inference_samples, _run_rfd4_v3b skips subprocess rfd4-generate."""
    samples_dir = tmp_path / "gen_rfd4_v3b_s4s5" / "inference_samples"
    samples_dir.mkdir(parents=True)
    for idx in range(24):
        (samples_dir / f"sample_{idx:03d}_generated.cif").write_text("data_stub\n#\n", encoding="utf-8")

    def _forbid_subprocess(*args, **kwargs):
        raise AssertionError("rfd4-generate subprocess MUST NOT be called when 24 CIFs already exist on disk!")

    monkeypatch.setattr(v3b.subprocess, "run", _forbid_subprocess)
    cifs = v3b._run_rfd4_v3b(
        spec_yaml=tmp_path / "spec.yaml",
        out_base=tmp_path,
        arm_tag="v3b_s4s5",
        num_replicates=24,
        batch_size=2,
        seed=3301,
        rfd4_gen="/nonexistent/rfd4-generate",
        rfd4_dir=str(tmp_path),
        rfd4_data=str(tmp_path),
    )
    assert len(cifs) == 24
    assert cifs[0].name == "sample_000_generated.cif"

    # Verify --mpnn-samples & --keep-per-bb CLI exposure + defaults + custom override
    p_def = v3b.build_parser().parse_args(["stage_v3b_gen_mpnn"])
    assert p_def.mpnn_samples == 8 and p_def.keep_per_bb == 2
    p_hi = v3b.build_parser().parse_args(
        ["--mpnn-samples", "12", "--keep-per-bb", "8", "--max-bbs", "8", "--max-triage-seqs", "64", "stage_v3b_gen_mpnn"]
    )
    assert p_hi.mpnn_samples == 12 and p_hi.keep_per_bb == 8 and p_hi.max_triage_seqs == 64

    # Verify stale solmpnn_out/<bb_id> cache (< mpnn_samples) is cleanly refreshed and up to keep_per_bb seqs kept
    sh_txt = SERVER_SH.read_text(encoding="utf-8")
    assert 'MPNN_SAMPLES="${MPNN_SAMPLES:-8}"' in sh_txt
    assert 'KEEP_PER_BB="${KEEP_PER_BB:-2}"' in sh_txt
    assert '--mpnn-samples "$MPNN_SAMPLES"' in sh_txt
    assert '--keep-per-bb "$KEEP_PER_BB"' in sh_txt


def test_wave2_hotspots_shortlist_priority_hybrid_mpnn_and_bridge_ctld_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify all 4 Wave-2 V3B_S4S5 upgrades: wave2 hotspots (589 in/715 out, 361 tok), d624<=32.5 priority sort, hybrid MPNN dedup, and bridge-only CTLD triage."""
    # 1) Wave-2 hotspots (589 in, 715 out, 78-95 aa -> 361 <= 384 tok)
    assert prep_m2.POCKET4_WAVE2_HOTSPOTS_FULL_BARE == (558, 559, 587, 589, 608, 610, 611, 613, 712, 713)
    assert 589 in prep_m2.POCKET4_WAVE2_HOTSPOTS_FULL_BARE
    assert 715 not in prep_m2.POCKET4_WAVE2_HOTSPOTS_FULL_BARE
    a_w1 = v3b.build_parser().parse_args(["stage_v3b_gen_mpnn"])
    a_w2 = v3b.build_parser().parse_args(["--p4-hotspot-preset", "wave2", "--p4-seg-min", "78", "--p4-seg-max", "95", "stage_v3b_gen_mpnn"])
    assert v3b._resolve_p4_hotspots(a_w1) == prep_m2.POCKET4_HOTSPOTS_FULL_BARE
    assert v3b._resolve_p4_hotspots(a_w2) == prep_m2.POCKET4_WAVE2_HOTSPOTS_FULL_BARE
    assert v3b.cmd_dry_check(a_w2) == 0

    if FULL_BARE_CIF.exists() and ARM2_CIF.exists():
        rc = prep_m2.main([
            "--full-bare-cif", str(FULL_BARE_CIF),
            "--arm2-a3g3f-cif", str(ARM2_CIF),
            "--out-dir", str(tmp_path),
            "--pocket4-s4-s5-fullgly",
            "--p4-wave2-hotspots",
            "--p4-seg-min", "78",
            "--p4-seg-max", "95",
        ])
        assert rc == 0
        p4_w2 = json.loads((tmp_path / "m2_s4_s5_fullgly_p4_crop_map.json").read_text(encoding="utf-8"))
        assert p4_w2["n_crop_residues"] == 120
        assert p4_w2["binder_seg_range"] == [78, 95]
        assert p4_w2["max_total_tokens_with_binder"] == 361 <= 384
        assert p4_w2["hot_residues_present"] == [558, 559, 587, 589, 608, 610, 611, 613, 712, 713]
        rt = v3b.verify_rfd4_annotated_cif_roundtrip(
            tmp_path / "m2_s4_s5_fullgly_p4_crop.cif",
            expected_hotspots=prep_m2.POCKET4_WAVE2_HOTSPOTS_FULL_BARE,
            expected_n_crop_residues=120,
        )
        assert rt["n_glycan_atoms"] == 146 and rt["n_bonds"] == 12

    # 2) Pre-MPNN shortlist priority: directed_term_ok (Tier-1 <=28 A, then Tier-2 <=32.5 A) FIRST,
    #    then (anchor_bsa>=1350 & sushi4_bsa>=550), then descending anchor_bsa; d624>32.5 NEVER displaces!
    def _g(did: str, cb: int, dok: int, t1: int, anc: float, s4: float, d624: float) -> dict:
        return {
            "design_id": did,
            "step1_cb_pass": cb,
            "directed_term_ok": dok,
            "directed_term_tier1": t1,
            "anchor_bsa": anc,
            "sushi4_bsa": s4,
            "m2_v3b_gates_pass": int(cb and dok and anc >= 1200 and s4 >= 450),
            "full_bare_clash_3A": 0,
            "a3g3f_glycan_clash_3A": 0,
            "d_term_n624_glycent": d624,
        }

    ranked = v3b.sort_v3b_pre_mpnn_gate_rows(
        [
            _g("huge_bsa_bad_term", 1, 0, 0, 1950.0, 900.0, 36.0),
            _g("tier2_low_s4", 1, 1, 0, 1500.0, 480.0, 30.5),
            _g("tier2_hi_bsa_a", 1, 1, 0, 1420.0, 600.0, 31.0),
            _g("tier2_hi_bsa_b", 1, 1, 0, 1580.0, 620.0, 31.5),
            _g("tier1_mid_bsa", 1, 1, 1, 1280.0, 520.0, 26.0),
            _g("tier1_hi_bsa", 1, 1, 1, 1450.0, 610.0, 27.0),
            _g("cb_fail", 0, 1, 1, 2000.0, 900.0, 22.0),
        ],
        active_arm=v3b.ARM_V3B,
    )
    assert [r["design_id"] for r in ranked] == [
        "tier1_hi_bsa",
        "tier1_mid_bsa",
        "tier2_hi_bsa_b",
        "tier2_hi_bsa_a",
        "tier2_low_s4",
        "huge_bsa_bad_term",
        "cb_fail",
    ]

    # 3) Hybrid SolubleMPNN (6) + vanilla ProteinMPNN (2) = 8/BB with dedup + 0/0/0 + ala<=0.25 filtering
    assert v3b._mpnn_batch_plan(6) == (3, 2)
    assert v3b._mpnn_batch_plan(12) == (4, 3)
    assert v3b._mpnn_batch_plan(8) == (4, 2)
    base_seq = "SKEEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAEQ"
    aas = "DEFGHIKLMNQRTVWY"
    sol_seqs = [base_seq[:i] + aas[i] + base_seq[i + 1 :] for i in range(6)]
    van_dup = sol_seqs[0]  # exact duplicate of SolubleMPNN -> must be skipped!
    van_cys = "C" + base_seq[1:]  # Cys -> must be rejected!
    van_pro = "P" + base_seq[1:]  # Pro -> must be rejected!
    van_seq = "NAS" + base_seq[3:]  # N-X-S sequon -> must be rejected!
    van_ala = "A" * 25 + base_seq[25:]  # ala_frac > 0.25 -> must be rejected!
    van_ok1 = base_seq[:20] + "W" + base_seq[21:]
    van_ok2 = base_seq[:21] + "Y" + base_seq[22:]
    van_ok3 = base_seq[:22] + "F" + base_seq[23:]

    bb_stub = {
        "parent_backbone_id": "v3b_s4s5_011",
        "binder_len": len(base_seq),
        "anchor_bsa": 1480.0,
        "full_bare_clash_3A": 0,
        "a3g3f_glycan_clash_3A": 0,
        "complex_pdb": str(tmp_path / "bb11.pdb"),
    }
    merged = v3b.merge_hybrid_mpnn_candidates(
        bb_row=bb_stub,
        active_arm=v3b.ARM_V3B,
        arm_tag="v3b_s4s5",
        sol_cands=[{"sequence": s, "conf": 0.45 - 0.01 * i, "struct_pdb": ""} for i, s in enumerate(sol_seqs)],
        sol_seed=101,
        keep_sol=6,
        van_cands=[
            {"sequence": s, "conf": 0.50 - 0.01 * i, "struct_pdb": ""}
            for i, s in enumerate([van_dup, van_cys, van_pro, van_seq, van_ala, van_ok1, van_ok2, van_ok3])
        ],
        van_seed=202,
        keep_van=2,
    )
    assert len(merged) == 8
    assert [r["design_id"] for r in merged] == [f"v3b_s4s5_011_sol{i}" for i in range(1, 7)] + [
        "v3b_s4s5_011_van1",
        "v3b_s4s5_011_van2",
    ]
    assert [r["sequence_track"] for r in merged[:6]] == ["solublempnn_v3b_s4s5"] * 6
    assert [r["sequence_track"] for r in merged[6:]] == ["proteinmpnn_v3b_s4s5"] * 2
    assert len({r["sequence"] for r in merged}) == 8
    assert all(r["hygiene_000_ok"] == 1 for r in merged)

    # Verify _run_vanilla_protein_mpnn invokes LigandMPNN run.py with --model_type protein_mpnn & T=0.1
    captured_cmd: list[str] = []

    def _fake_run_cmd(cmd, cwd=None, env=None, **kwargs):
        captured_cmd.extend(cmd)
        out_f = Path(cmd[cmd.index("--out_folder") + 1]) / "seqs" / "bb11.fa"
        out_f.parent.mkdir(parents=True, exist_ok=True)
        out_f.write_text(f">bb11, T=0.1\nAAA:{base_seq}\n>bb11, id=1, overall_confidence=0.44\nAAA:{van_ok1}\n", encoding="utf-8")

    monkeypatch.setattr(v3b.m2_worker, "run_cmd", _fake_run_cmd)
    van_res = v3b._run_vanilla_protein_mpnn(
        mpnn_py=Path("/fake/python"),
        mpnn_dir=tmp_path,
        pdb_path=tmp_path / "bb11.pdb",
        out_dir=tmp_path / "van_out",
        binder_len=len(base_seq),
        seed=202,
        n_samples=6,
        temperature=0.1,
        protein_ckpt=Path(v3b.DEFAULT_VANILLA_MPNN_CKPT),
        sc_ckpt=tmp_path / "no_sc.pt",
    )
    assert "--model_type" in captured_cmd and captured_cmd[captured_cmd.index("--model_type") + 1] == "protein_mpnn"
    assert "--checkpoint_protein_mpnn" in captured_cmd
    assert captured_cmd[captured_cmd.index("--temperature") + 1] == "0.1"
    assert captured_cmd[captured_cmd.index("--batch_size") + 1] == "3"
    assert captured_cmd[captured_cmd.index("--number_of_batches") + 1] == "2"
    assert len(van_res) == 1 and van_res[0]["sequence"] == van_ok1

    # 4) Bridge-only CTLD triage selection (s4>=10 & s5c>=6 & holo_loop==0, ranked by ipSAE desc then ipTM desc)
    primary_pool = [
        # S5-backside decoys (s4==0 or s4<10) with high ipTM/ipSAE MUST be excluded!
        {"design_id": "decoy_s4_zero", "parent_backbone_id": "bb_decoy1", "m2_sushi4_c45": 0, "m2_sushi5c_c45": 24, "holo_loop_clash_25A": 0, "primary_ipTM": 0.89, "primary_ipSAE": 0.62, "primary_pass": 0},
        {"design_id": "decoy_s4_low", "parent_backbone_id": "bb_decoy2", "m2_sushi4_c45": 9, "m2_sushi5c_c45": 15, "holo_loop_clash_25A": 0, "primary_ipTM": 0.85, "primary_ipSAE": 0.55, "primary_pass": 0},
        {"design_id": "decoy_s5_low", "parent_backbone_id": "bb_decoy3", "m2_sushi4_c45": 18, "m2_sushi5c_c45": 5, "holo_loop_clash_25A": 0, "primary_ipTM": 0.84, "primary_ipSAE": 0.50, "primary_pass": 0},
        {"design_id": "decoy_loop_clash", "parent_backbone_id": "bb_decoy4", "m2_sushi4_c45": 14, "m2_sushi5c_c45": 12, "holo_loop_clash_25A": 1, "primary_ipTM": 0.88, "primary_ipSAE": 0.58, "primary_pass": 0},
        # True bridge hits: bb1 has 2 seqs (higher ipSAE wins), bb2 has higher ipSAE than bb1 despite slightly lower ipTM!
        {"design_id": "bb1_sol1", "parent_backbone_id": "bb1", "m2_sushi4_c45": 12, "m2_sushi5c_c45": 9, "holo_loop_clash_25A": 0, "primary_ipTM": 0.78, "primary_ipSAE": 0.38, "primary_pass": 1},
        {"design_id": "bb1_van1", "parent_backbone_id": "bb1", "m2_sushi4_c45": 13, "m2_sushi5c_c45": 8, "holo_loop_clash_25A": 0, "primary_ipTM": 0.74, "primary_ipSAE": 0.42, "primary_pass": 1},
        {"design_id": "bb2_sol1", "parent_backbone_id": "bb2", "m2_sushi4_c45": 10, "m2_sushi5c_c45": 6, "holo_loop_clash_25A": 0, "primary_ipTM": 0.68, "primary_ipSAE": 0.49, "primary_pass": 1},
        {"design_id": "bb3_sol1", "parent_backbone_id": "bb3", "m2_sushi4_c45": 11, "m2_sushi5c_c45": 7, "holo_loop_clash_25A": 0, "primary_ipTM": 0.52, "primary_ipSAE": 0.22, "primary_pass": 0},
    ]
    ctld_sel = v3b.select_ctld_triage_inputs(primary_pool, active_arm=v3b.ARM_V3B, max_bbs=12)
    assert [r["design_id"] for r in ctld_sel] == ["bb2_sol1", "bb1_van1", "bb3_sol1"]
    assert len(v3b.select_ctld_triage_inputs(primary_pool, active_arm=v3b.ARM_V3B, max_bbs=2)) == 2

    # Verify runner exposes all Wave-2 env knobs & skips Step 0 cleanly when FORCE_ARM is set
    sh_txt = SERVER_SH.read_text(encoding="utf-8")
    for token in (
        'P4_HOTSPOT_PRESET="${P4_HOTSPOT_PRESET:-wave1}"',
        'P4_SEG_MIN="${P4_SEG_MIN:-70}"',
        'P4_SEG_MAX="${P4_SEG_MAX:-90}"',
        'VANILLA_MPNN_SAMPLES="${VANILLA_MPNN_SAMPLES:-0}"',
        'VANILLA_KEEP_PER_BB="${VANILLA_KEEP_PER_BB:-0}"',
        'CTLD_TRIAGE_MAX_BBS="${CTLD_TRIAGE_MAX_BBS:-8}"',
        'SKIP_STEP0_IF_FORCED="${SKIP_STEP0_IF_FORCED:-1}"',
        '--ctld-triage-max-bbs "$CTLD_TRIAGE_MAX_BBS"',
    ):
        assert token in sh_txt, f"Missing {token!r} in {SERVER_SH}"


def test_wetlab_anti_drift_hardening_all_beta_iface_pae_and_folded_iface_ctl(tmp_path: Path) -> None:
    """Verify unbiased MPNN default, `--require-all-beta`, `ctld_comp_iface_pae <= 8.0` gate, and folded `*_iface_ctl`."""
    # 1) Unbiased MPNN default: falsified anionic/charge-bias CLI flags & env vars removed; --require-all-beta default OFF
    parsed_def = v3b.build_parser().parse_args([])
    assert parsed_def.require_all_beta is False
    assert parsed_def.max_beta_helix_frac == pytest.approx(0.15)
    for removed_attr in ("anionic_mpnn_bias", "max_net_charge", "max_basic_frac", "max_charged_frac"):
        assert not hasattr(parsed_def, removed_attr)
    assert v3b.STANDARD_MPNN_BIAS_AA == "C:-100,P:-100,A:-0.5"
    sh_txt = SERVER_SH.read_text(encoding="utf-8")
    assert 'REQUIRE_ALL_BETA="${REQUIRE_ALL_BETA:-0}"' in sh_txt
    assert 'MAX_BETA_HELIX_FRAC="${MAX_BETA_HELIX_FRAC:-0.15}"' in sh_txt
    for removed_env in ("ANIONIC_MPNN_BIAS", "MAX_NET_CHARGE", "MAX_BASIC_FRAC", "MAX_CHARGED_FRAC"):
        assert removed_env not in sh_txt

    # 2) --require-all-beta keeps all-beta (hfrac=0.0, n_ss=8) & rejects helical (hfrac=0.45) or low-SS (n_ss=4)
    gates = [
        {"design_id": "bb_beta", "max_single_helix_frac": 0.0, "n_ss_segments": 8},
        {"design_id": "bb_beta_edge", "max_single_helix_frac": 0.15, "n_ss_segments": 6},
        {"design_id": "bb_helix", "max_single_helix_frac": 0.45, "n_ss_segments": 7},
        {"design_id": "bb_few_ss", "max_single_helix_frac": 0.05, "n_ss_segments": 4},
    ]
    kept_beta = v3b.filter_all_beta_gate_rows(gates, max_beta_helix_frac=0.15, min_ss_segments=6)
    assert [r["design_id"] for r in kept_beta] == ["bb_beta", "bb_beta_edge"]

    # 3) Wet-lab anti-drift gate: ctld_comp_iface_pae <= 8.0 enforced in compute_interface_pae, triage & evaluate_m2_v3b_pass
    cif_pae = tmp_path / "pae_test.cif"
    _write_minimal_cif(
        cif_pae,
        [
            {"group": "ATOM", "chain": "A", "resnum": 1, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([0.0, 0.0, 0.0])},
            {"group": "ATOM", "chain": "A", "resnum": 2, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([25.0, 0.0, 0.0])},
            {"group": "ATOM", "chain": "B", "resnum": 1, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([3.5, 0.0, 0.0])},
            {"group": "ATOM", "chain": "B", "resnum": 2, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([28.0, 20.0, 0.0])},
        ],
    )
    cf_good = {
        "token_chain_ids": ["A", "A", "B", "B"],
        "token_res_ids": [1, 2, 1, 2],
        "pae": [
            [1.0, 2.0, 5.4, 24.0],
            [2.0, 1.0, 22.0, 28.0],
            [5.8, 22.0, 1.0, 2.0],
            [24.0, 28.0, 2.0, 1.0],
        ],
    }
    assert v3b.compute_interface_pae(cif_pae, cf_good) == pytest.approx(5.6, abs=1e-3)
    # Missing/None CIF and non-finite (NaN/Inf) PAE entries must safely return 31.75 (never crash or emit NaN)
    assert v3b.compute_interface_pae(None, cf_good) == pytest.approx(31.75)
    assert v3b.compute_interface_pae(tmp_path / "missing_model.cif", cf_good) == pytest.approx(31.75)
    cf_nan = {
        **cf_good,
        "pae": [
            [1.0, 2.0, float("nan"), 24.0],
            [2.0, 1.0, 22.0, 28.0],
            [5.8, 22.0, 1.0, 2.0],
            [24.0, 28.0, 2.0, 1.0],
        ],
    }
    cf_inf = {
        **cf_good,
        "pae": [
            [1.0, 2.0, 5.4, 24.0],
            [2.0, 1.0, 22.0, 28.0],
            [float("inf"), 22.0, 1.0, 2.0],
            [24.0, 28.0, 2.0, 1.0],
        ],
    }
    res_nan = v3b.compute_interface_pae(cif_pae, cf_nan)
    res_inf = v3b.compute_interface_pae(cif_pae, cf_inf)
    assert np.isfinite(res_nan) and res_nan == pytest.approx(31.75)
    assert np.isfinite(res_inf) and res_inf == pytest.approx(31.75)

    seq_wt = "SKEEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAEQ"
    pass_row = _make_passing_v3b_row("d_ok", "bb1", seq_wt)
    assert v3b.evaluate_m2_v3b_pass({**pass_row, "ctld_comp_iface_pae": 5.6}, require_reglyco=True) == 1
    assert v3b.evaluate_m2_v3b_pass({**pass_row, "ctld_comp_iface_pae": 8.0}, require_reglyco=True) == 1
    assert v3b.evaluate_m2_v3b_pass({**pass_row, "ctld_comp_iface_pae": 8.1}, require_reglyco=True) == 0
    assert v3b.evaluate_m2_v3b_pass({**pass_row, "ctld_comp_iface_pae": 19.6}, require_reglyco=True) == 0
    assert v3b.evaluate_v3b_ctld_triage({"ctld_comp_ipTM": 0.72, "fusion_ctld_c45": 0, "full_bare_clash_3A": 0, "holo_loop_clash_25A": 0, "ctld_comp_iface_pae": 5.6})["ctld_triage_pass"] == 1
    assert v3b.evaluate_v3b_ctld_triage({"ctld_comp_ipTM": 0.72, "fusion_ctld_c45": 0, "full_bare_clash_3A": 0, "holo_loop_clash_25A": 0, "ctld_comp_iface_pae": 12.5})["ctld_triage_pass"] == 0

    # 4) Folded, core-preserved, interface-point-mutated control (*_iface_ctl):
    # Build synthetic complex with buried hydrophobic core (res 1..4 inside tight shell) + 10 exposed interface residues (res 20..29 near chain A)
    ctl_seq_wt = "VVLL" + "S" * 15 + "YFWILVKRQE" + "S" * 30  # len=59, 0/0/0 clean
    synth_atoms: list[dict] = []
    # Chain A sits at z = -3.6 near binder residues 20..29 (placed on exposed plane z = 0)
    for j in range(10):
        synth_atoms.append({"group": "ATOM", "chain": "A", "resnum": j + 1, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([j * 3.8, 0.0, -3.5])})
    # Buried core residues 1..4 packed tightly inside a dense shell of surrounding residues 5..19
    core_pts = [np.array([0.0, 20.0, 20.0]), np.array([1.8, 20.0, 20.0]), np.array([0.9, 21.6, 20.0]), np.array([0.9, 20.8, 21.5])]
    for idx_c, pt in enumerate(core_pts, 1):
        synth_atoms.append({"group": "ATOM", "chain": "B", "resnum": idx_c, "comp": "VAL", "atom": "CA", "el": "C", "xyz": pt})
    # Dense shell around core center (0.9, 20.6, 20.4) at radius 2.4 A to bury res 1..4 completely (RASA < 0.20)
    shell_center = np.array([0.9, 20.6, 20.4])
    shell_dirs = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]
    for s_i in range(15):
        res_id = 5 + s_i
        for sub_k in range(2):
            vec = np.asarray(shell_dirs[(2 * s_i + sub_k) % len(shell_dirs)], dtype=float)
            vec = vec / np.linalg.norm(vec) * 2.5
            synth_atoms.append({"group": "ATOM", "chain": "B", "resnum": res_id, "comp": "SER", "atom": f"C{sub_k}", "el": "C", "xyz": shell_center + vec})
    # Exposed target-contacting interface residues 20..29 well separated along x at z = 0 (3.5 A from chain A!)
    for j in range(10):
        synth_atoms.append({"group": "ATOM", "chain": "B", "resnum": 20 + j, "comp": "TYR", "atom": "CA", "el": "C", "xyz": np.array([j * 3.8, 0.0, 0.0])})
    # Remaining non-contacting distal surface residues 30..59
    for j in range(30):
        synth_atoms.append({"group": "ATOM", "chain": "B", "resnum": 30 + j, "comp": "SER", "atom": "CA", "el": "C", "xyz": np.array([j * 4.0, 40.0, 40.0])})

    synth_cif = tmp_path / "synth_complex.cif"
    _write_minimal_cif(synth_cif, synth_atoms)

    ctl_seq, muts = v3b.build_folded_interface_control(ctl_seq_wt, synth_cif)
    assert len(ctl_seq) == len(ctl_seq_wt)
    assert 6 <= len(muts) <= 8
    assert w10.count_seq_hygiene(ctl_seq)["hygiene_000_ok"] == 1
    assert ctl_seq[:4] == ctl_seq_wt[:4], "Buried core residues 1..4 must remain strictly untouched!"
    diffs = [(i + 1, ctl_seq_wt[i], ctl_seq[i]) for i in range(len(ctl_seq_wt)) if ctl_seq_wt[i] != ctl_seq[i]]
    assert len(diffs) == len(muts)
    assert all(20 <= pos <= 29 for pos, _, _ in diffs), f"Expected mutations on interface 20..29, got {diffs}"
    assert all(new_aa in ("A", "S", "D", "E") for _, _, new_aa in diffs)

    # Distinct variant_index=1 produces a second valid distinct control on the same backbone
    ctl_seq_b, muts_b = v3b.build_folded_interface_control(ctl_seq_wt, synth_cif, variant_index=1)
    assert ctl_seq_b != ctl_seq and 6 <= len(muts_b) <= 8 and w10.count_seq_hygiene(ctl_seq_b)["hygiene_000_ok"] == 1

    # Verify argon_audit.py automatically detects *_iface_ctl as a negative control (even without is_ctl=1) & accepts round!
    p1 = {**_make_passing_v3b_row("v3b_d1", "bb1", seq_wt), "ctld_comp_iface_pae": 5.2}
    p2 = {**_make_passing_v3b_row("v3b_d2", "bb2", "SREEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAER"), "ctld_comp_iface_pae": 6.1}
    c1 = _make_passing_v3b_row("v3b_d1_iface_ctl", "bb1", ctl_seq, is_ctl=1)
    c2 = _make_passing_v3b_row("v3b_d2_iface_ctl", "bb2", ctl_seq_b, is_ctl=1)
    tsv_ctl = tmp_path / "iface_ctl_round.tsv"
    w10.write_lineage_tsv(tsv_ctl, v3b.build_m2_v3b_promoted_table([p1, p2, c1, c2]))
    res_ok = subprocess.run(
        [sys.executable, str(ARGON_AUDIT), "--check-round", str(tsv_ctl), "--profile", "m2_anchor", "--min-pass-count", "2", "--json"],
        capture_output=True, text=True,
    )
    assert res_ok.returncode == 0, f"argon_audit failed on *_iface_ctl:\n{res_ok.stdout}\n{res_ok.stderr}"
    assert json.loads(res_ok.stdout)["verdict"] == "ACCEPTED"

    # If *_iface_ctl leaks high ipTM (>=0.35), argon_audit MUST fire ASSAY_INVALID (exit 3) even if is_ctl column is omitted!
    bad_ctl_row = {k: v for k, v in _make_passing_v3b_row("v3b_d1_iface_ctl", "bb1", ctl_seq, is_ctl=1).items() if k != "is_ctl"}
    bad_ctl_row["primary_ipTM"] = 0.55
    tsv_bad_ctl = tmp_path / "iface_ctl_leak.tsv"
    w10.write_lineage_tsv(tsv_bad_ctl, [bad_ctl_row])
    res_bad = subprocess.run(
        [sys.executable, str(ARGON_AUDIT), "--check-round", str(tsv_bad_ctl), "--profile", "m2_anchor", "--min-pass-count", "0", "--json"],
        capture_output=True, text=True,
    )
    assert res_bad.returncode == 3, f"Expected ASSAY_INVALID for *_iface_ctl leak:\n{res_bad.stdout}"
    assert json.loads(res_bad.stdout)["verdict"] == "ASSAY_INVALID"


def test_glyco_3seed_mean_ipsae_gating(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _evaluate_one_v3b_full_val computes 3-seed mean glyco_ipSAE and gates m2_v3b_pass cleanly."""
    seq = "SKEEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAEQ"
    tgts = {
        "primary_seq": "A" * 50 + "N" + "G" + "T" + "A" * 125,
        "primary_msa": (">q\n" + "A" * 50 + "NGT" + "A" * 125 + "\n", "", []),
        "primary_fb_start": 549,
        "primary_n624_pos": 51,
        "ctld_seq": "A" * 87 + "NLT" + "A" * 98 + "NGT" + "A" * 125,
        "ctld_msa": (">q\n" + "A" * 87 + "NLT" + "A" * 98 + "NGT" + "A" * 125 + "\n", "", []),
        "ctld_fb_start": 411,
        "ctld_n624_pos": 189,
    }

    def _run_case(case_name: str, glyco_ipsaes: tuple[float, float, float], *, is_ctl: int = 0) -> dict:
        s1_v, s2_v, s3_v = glyco_ipsaes

        class _StubRunner:
            def predict_json(self, payload, out_dir, job_name):
                out_dir = Path(out_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                cif_p = out_dir / f"{job_name}_model.cif"
                cif_p.write_text("data_stub\n#\n", encoding="utf-8")
                if "_homodimer_" in job_name:
                    sm = {"iptm": 0.12, "ptm": 0.85}
                    cf = {"atom_chain_ids": ["B"], "atom_plddts": [90.0]}
                elif "_apo_" in job_name:
                    sm = {"iptm": 0.0, "ptm": 0.90}
                    cf = {"atom_chain_ids": ["B"], "atom_plddts": [91.0]}
                else:
                    ip = 0.10 if is_ctl else 0.88
                    n_ch = len(payload["sequences"])
                    pair_mat = [[0.0] * n_ch for _ in range(n_ch)]
                    pair_mat[1] = [ip if j == 0 else (0.04 if j > 1 else 0.0) for j in range(n_ch)]
                    pair_mat[0][1] = ip
                    sm = {"iptm": ip, "ptm": 0.86, "chain_iptm": [ip, ip] + [0.04] * (n_ch - 2), "chain_pair_iptm": pair_mat}
                    cf = {"job_name": job_name}
                (out_dir / f"{job_name}_summary_confidences.json").write_text(json.dumps(sm), encoding="utf-8")
                (out_dir / f"{job_name}_confidences.json").write_text(json.dumps(cf), encoding="utf-8")
                return cif_p, sm, cf

        def _fake_metrics(cif_path, summary, confidences, ref_design_path=None):
            jn = str(confidences.get("job_name") or Path(cif_path).stem)
            if "_primary_s1" in jn:
                return {"ipTM": 0.10 if is_ctl else 0.88, "ipSAE": 0.0 if is_ctl else 0.3637, "binder_pLDDT": 91.0}
            if "_ctld_comp_s1" in jn:
                return {"ipTM": 0.10 if is_ctl else 0.85, "ipSAE": 0.0 if is_ctl else 0.1653, "binder_pLDDT": 91.0}
            if "_glyco_s1" in jn:
                return {"ipTM": 0.10 if is_ctl else 0.88, "ipSAE": s1_v, "binder_pLDDT": 91.14}
            if "_glyco_s2" in jn:
                return {"ipTM": 0.88, "ipSAE": s2_v, "binder_pLDDT": 91.10}
            if "_glyco_s3" in jn:
                return {"ipTM": 0.88, "ipSAE": s3_v, "binder_pLDDT": 91.20}
            return {"ipTM": 0.84, "ipSAE": 0.35, "binder_pLDDT": 90.0}

        monkeypatch.setattr(v3b.w10, "compute_m2_af3_metrics", _fake_metrics)
        monkeypatch.setattr(v3b, "compute_interface_pae", lambda cp, cf: 25.0 if is_ctl else 5.2)
        monkeypatch.setattr(
            v3b,
            "score_v3b_af3_contacts",
            lambda cp, fb_start: {
                "m2_sushi4_c45": 42,
                "m2_sushi5c_c45": 53,
                "m2_lccl_c45": 0,
                "fusion_ctld_c45": 0,
                "glycan_c45": 0,
                "holo_loop_clash_25A": 0,
            },
        )
        monkeypatch.setattr(v3b.cc, "parse_struct_heavy_atoms", lambda cp: [])
        monkeypatch.setattr(
            v3b,
            "evaluate_v3b_geometry_in_full_bare",
            lambda holo, fb, arm2, active_arm: {
                "full_bare_clash_3A": 0,
                "full_bare_clash_25A": 0,
                "full_bare_ext_clash_3A": 0,
                "intra_anchor_clash_22A": 0,
                "full_bare_0clash_ok": 1,
                "anchor_align_rmsd": 0.37,
                "a3g3f_glycan_clash_3A": 0,
                "min_dist_n624_nd2": 17.9,
                "anchor_bsa": 1754.0,
                "sushi4_bsa": 768.0,
                "sushi5_core_bsa": 1218.0,
                "lccl_bsa": 0.0,
                "best_fusion_term": "C",
                "term_rasa_complex": 0.74,
                "d_term_n624_glycent": 26.57,
                "d_term_glycent": 26.57,
                "d_term_n523_ca": 44.48,
                "d_term_n523_minus_n624": 17.91,
                "directed_term_ok": 1,
                "directed_term_tier1": 1,
                "_b_al_atoms": [],
            },
        )
        monkeypatch.setattr(
            v3b.cc,
            "compute_globularity_metrics",
            lambda atoms, chain_id="B": {
                "rg": 11.89,
                "rg_norm": 2.26,
                "n_ss_segments": 9,
                "max_single_helix_frac": 0.0,
                "globularity_ok": 1,
            },
        )
        monkeypatch.setattr(v3b, "write_full_bare_mapped_complex_pdb", lambda fb, b_al, out_p: out_p)
        monkeypatch.setattr(v3b.hall_score, "compute_plddt", lambda cf, chain_id="B": 0.922)
        monkeypatch.setattr(v3b.rec, "_compute_apo_ca_rmsd", lambda cp_apo, cp_g1, binder_chain="B": 0.31)

        case_dir = tmp_path / case_name
        return v3b._evaluate_one_v3b_full_val(
            design_id=case_name,
            parent_backbone_id="v3b_s4s5_099",
            parent_wt_id="v3b_s4s5_099",
            sequence_track="test_track",
            seq=seq,
            is_ctl=is_ctl,
            active_arm=v3b.ARM_V3B,
            v3b_dir=case_dir,
            reglyco_pdb_dir=case_dir / "reglyco_pdbs",
            tgts=tgts,
            full_bare_atoms=[],
            arm2_atoms=[],
            runner=_StubRunner(),
        )

    # Pass case: primary_ipSAE=0.3637, glyco seeds 0.3432 / 0.3570 / 0.3580 -> mean=0.3527 >= 0.35 -> PASS
    r_pass = _run_case("cand_pass", (0.3432, 0.3570, 0.3580), is_ctl=0)
    assert r_pass["glyco_s1_ipSAE"] == pytest.approx(0.3432)
    assert r_pass["glyco_s2_ipSAE"] == pytest.approx(0.3570)
    assert r_pass["glyco_s3_ipSAE"] == pytest.approx(0.3580)
    assert r_pass["glyco_ipSAE"] == pytest.approx(0.3527)
    assert r_pass["ipSAE"] == pytest.approx(0.3527)
    assert r_pass["m2_v3b_pass"] == 1

    # Fail case: 3-seed mean = 0.3457 < 0.35 -> FAIL
    r_fail = _run_case("cand_fail", (0.3432, 0.3460, 0.3480), is_ctl=0)
    assert r_fail["glyco_s1_ipSAE"] == pytest.approx(0.3432)
    assert r_fail["glyco_s2_ipSAE"] == pytest.approx(0.3460)
    assert r_fail["glyco_s3_ipSAE"] == pytest.approx(0.3480)
    assert r_fail["glyco_ipSAE"] == pytest.approx(0.3457)
    assert r_fail["ipSAE"] == pytest.approx(0.3457)
    assert r_fail["m2_v3b_pass"] == 0

    # Control case (1-seed only): s2/s3 stay empty string
    r_ctl = _run_case("cand_ctl", (0.01, 0.0, 0.0), is_ctl=1)
    assert r_ctl["glyco_s1_ipSAE"] == pytest.approx(0.01)
    assert r_ctl["glyco_s2_ipSAE"] == ""
    assert r_ctl["glyco_s3_ipSAE"] == ""
    assert r_ctl["glyco_ipSAE"] == pytest.approx(0.01)
    assert r_ctl["ipSAE"] == pytest.approx(0.01)
    assert r_ctl["m2_v3b_pass"] == 0


def test_mpnn_sequon_rescue_fallback_triggers_only_on_zero_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify N:-2.5 sequon-rescue triggers ONLY when primary pass yields 0 clean 0/0/0 sequences."""
    assert v3b.SEQUON_RESCUE_MPNN_BIAS_AA == "C:-100,P:-100,A:-0.5,N:-2.5"

    clean_seq_a = "SKEEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAEQ"
    clean_seq_b = "SREEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAER"
    clean_seq_c = "SDEEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAED"
    sequon_seq = "NAS" + clean_seq_a[3:]
    assert w10.count_seq_hygiene(clean_seq_a)["hygiene_000_ok"] == 1
    assert w10.count_seq_hygiene(sequon_seq)["sequon_cnt"] >= 1

    cif1 = tmp_path / "sample_001_generated.cif"
    cif2 = tmp_path / "sample_002_generated.cif"
    cif1.write_text("data_1\n#\n", encoding="utf-8")
    cif2.write_text("data_2\n#\n", encoding="utf-8")

    monkeypatch.setattr(v3b.cc, "parse_struct_heavy_atoms", lambda p: [])
    monkeypatch.setattr(
        v3b.prep_m2,
        "build_m2_sushi345_crop",
        lambda *a, **kw: {
            "crop_cif": str(tmp_path / "crop.cif"),
            "spec_yaml": str(tmp_path / "spec.yaml"),
            "n_crop_residues": 120,
            "n_glycan_heavy_atoms": 146,
            "max_total_tokens_with_binder": 356,
        },
    )
    monkeypatch.setattr(v3b, "verify_rfd4_annotated_cif_roundtrip", lambda *a, **kw: {"ok": True})
    monkeypatch.setattr(v3b, "_run_rfd4_v3b", lambda **kw: [cif1, cif2])
    monkeypatch.setattr(
        v3b.m2_worker,
        "_write_clean_m2_pdb",
        lambda cc_mod, cif_p, clean_pdb: (clean_seq_a, len(clean_seq_a)),
    )
    monkeypatch.setattr(
        v3b.cc,
        "compute_globularity_metrics",
        lambda atoms, chain_id="B": {
            "rg": 11.5,
            "rg_norm": 2.20,
            "n_ss_segments": 8,
            "max_single_helix_frac": 0.0,
            "globularity_ok": 1,
        },
    )
    monkeypatch.setattr(
        v3b,
        "evaluate_v3b_geometry_in_full_bare",
        lambda *a, **kw: {
            "full_bare_clash_3A": 0,
            "full_bare_clash_25A": 0,
            "a3g3f_glycan_clash_3A": 0,
            "min_dist_n624_nd2": 14.0,
            "anchor_bsa": 1450.0,
            "sushi4_bsa": 650.0,
            "sushi5_core_bsa": 800.0,
            "directed_term_ok": 1,
            "directed_term_tier1": 1,
            "d_term_n624_glycent": 25.0,
            "anchor_align_rmsd": 0.45,
        },
    )
    monkeypatch.setattr(
        v3b,
        "evaluate_v3b_pre_mpnn_gates",
        lambda *a, **kw: {"anchor_align_ok": 1, "m2_v3b_gates_pass": 1, "step1_cb_pass": 1},
    )

    sol_calls: list[dict] = []
    van_calls: list[dict] = []

    def _fake_sol_mpnn(**kw):
        out_name = Path(kw["out_dir"]).name
        sol_calls.append({"out_name": out_name, "bias_aa": kw["bias_aa"], "seed": kw["seed"]})
        if out_name == "v3b_s4s5_001":
            return [{"sequence": clean_seq_a, "conf": 0.45, "struct_pdb": ""}]
        if out_name == "v3b_s4s5_002":
            return [{"sequence": sequon_seq, "conf": 0.48, "struct_pdb": ""}]
        if out_name == "v3b_s4s5_002_nrescue":
            return [{"sequence": clean_seq_b, "conf": 0.43, "struct_pdb": ""}]
        raise AssertionError(f"Unexpected SolubleMPNN out_dir: {out_name}")

    def _fake_van_mpnn(**kw):
        out_name = Path(kw["out_dir"]).name
        van_calls.append({"out_name": out_name, "bias_aa": kw["bias_aa"], "seed": kw["seed"]})
        if out_name == "v3b_s4s5_001":
            return [{"sequence": sequon_seq, "conf": 0.40, "struct_pdb": ""}]
        if out_name == "v3b_s4s5_002":
            return [{"sequence": sequon_seq, "conf": 0.41, "struct_pdb": ""}]
        if out_name == "v3b_s4s5_002_nrescue":
            return [{"sequence": clean_seq_c, "conf": 0.42, "struct_pdb": ""}]
        raise AssertionError(f"Unexpected ProteinMPNN out_dir: {out_name}")

    monkeypatch.setattr(v3b.m2_worker, "_run_soluble_mpnn", _fake_sol_mpnn)
    monkeypatch.setattr(v3b, "_run_vanilla_protein_mpnn", _fake_van_mpnn)

    run_dir = tmp_path / "run_nrescue"
    args = v3b.build_parser().parse_args([
        "--run", str(run_dir),
        "--force-arm", v3b.ARM_V3B,
        "--max-bbs", "2",
        "--keep-per-bb", "2",
        "--vanilla-mpnn-samples", "4",
        "--vanilla-keep-per-bb", "1",
        "stage_v3b_gen_mpnn",
    ])
    rc = v3b.cmd_stage_v3b_gen_mpnn(args)
    assert rc == 0

    # BB 001 had >=1 clean seq in primary pass -> NO _nrescue call!
    assert [c["out_name"] for c in sol_calls] == ["v3b_s4s5_001", "v3b_s4s5_002", "v3b_s4s5_002_nrescue"]
    assert [c["out_name"] for c in van_calls] == ["v3b_s4s5_001", "v3b_s4s5_002", "v3b_s4s5_002_nrescue"]
    assert sol_calls[0]["bias_aa"] == v3b.STANDARD_MPNN_BIAS_AA
    assert sol_calls[1]["bias_aa"] == v3b.STANDARD_MPNN_BIAS_AA
    assert sol_calls[2]["bias_aa"] == v3b.SEQUON_RESCUE_MPNN_BIAS_AA
    assert sol_calls[2]["seed"] == sol_calls[1]["seed"] + 17
    assert van_calls[2]["bias_aa"] == v3b.SEQUON_RESCUE_MPNN_BIAS_AA
    assert van_calls[2]["seed"] == van_calls[1]["seed"] + 17

    out_rows = v3b.gb.read_tsv(run_dir / "v3b" / "m2_v3b_solmpnn.tsv")
    assert len(out_rows) == 3
    assert {r["parent_backbone_id"] for r in out_rows} == {"v3b_s4s5_001", "v3b_s4s5_002"}
    assert all(int(r["hygiene_000_ok"]) == 1 and int(r["sequon_cnt"]) == 0 for r in out_rows)


