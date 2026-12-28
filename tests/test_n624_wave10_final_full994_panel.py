"""Unit tests for Wave 10 Final Multi-Backbone Intact `full994` Confirmation Panel (`n624_wave10_final_full994_panel.py`)."""
from __future__ import annotations

import csv
import json
import math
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

import n624_glyco_bench as gb  # noqa: E402
import n624_wave10_batch1_fusion as b1  # noqa: E402
import n624_wave10_colab_scorer as cs  # noqa: E402
import n624_wave10_dryrun as w10  # noqa: E402
import n624_wave10_final_full994_panel as fpanel  # noqa: E402
import n624_wave10_m1_a as m1a  # noqa: E402
from af3_hall import predictor as hall_pred  # noqa: E402

ARGON_AUDIT = REPO_ROOT / "agents" / "argon-reviewer" / "tools" / "argon_audit.py"
SERVER_SH = REPO_ROOT / "scripts" / "server" / "run_n624_wave10_final_full994_panel.sh"


def _write_mini_cif(path: Path, atoms: list[dict], block: str = "syn") -> Path:
    lines = [
        f"data_{block}", "#", "loop_",
        "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol", "_atom_site.label_atom_id",
        "_atom_site.label_alt_id", "_atom_site.label_comp_id", "_atom_site.label_asym_id",
        "_atom_site.label_entity_id", "_atom_site.label_seq_id", "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z",
        "_atom_site.occupancy", "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id", "_atom_site.auth_comp_id", "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id", "_atom_site.pdbx_PDB_model_num",
    ]
    chains: dict[str, int] = {}
    for serial, a in enumerate(atoms, 1):
        ch = str(a["chain"])
        ent = chains.setdefault(ch, len(chains) + 1)
        grp = str(a.get("group") or ("HETATM" if ch not in ("A", "B") else "ATOM"))
        rnum = int(a["resnum"])
        lseq = str(rnum) if grp == "ATOM" else "."
        xyz = np.asarray(a["xyz"], dtype=np.float64)
        lines.append(
            f"{grp} {serial} {a['el']} {a['atom']} . {a['comp']} {ch} {ent} {lseq} ? "
            f"{xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 1.00 88.00 {rnum} {a['comp']} {ch} {a['atom']} 1"
        )
    lines.append("#")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _make_synthetic_inputs(tmp_path: Path) -> dict[str, Any]:
    wt = cs.GAL3C_C173S_SEQ
    c03_l = list(wt)
    for pos1, aa in ((52, "M"), (65, "A"), (71, "F"), (73, "D")):
        c03_l[pos1 - 1] = aa
    c03 = "".join(c03_l)
    c08_l = list(wt)
    for pos1, aa in ((52, "I"), (65, "Y"), (68, "F"), (73, "T")):
        c08_l[pos1 - 1] = aa
    c08 = "".join(c08_l)

    m2_099_r2 = "VTLTATASATSVTLSVTGLEDGKYELQFTNGDTFSASTTIEAKNGKAETTITGLNSGSTYTFELIKDGKVLATVTVTTL"
    m2_099_r5 = "VTLTATASKTSVTLSVTGLEDGKYELDFTNGKTAEDKATIEAKNGKAETTEDKLASGSTYTFELIKDGKVLATVTVTTL"
    m2_052 = "SVTITQSATRSGSTVTVSYSITSSSAIEAVAVEYGSEDSDWVTVDLSSTSSTGSITLTGLDTSATYTFRVVVKVNGEWYSSEDVTVS"

    # Synthetic 994-aa Factor C with exact Cys counts for 549..726 (8 Cys) and N523/N624
    rng = np.random.default_rng(29)
    aa_no_c = "ADEFGHIKLMNPQRSTVWY"
    fb_chars = [aa_no_c[int(i)] for i in rng.integers(0, len(aa_no_c), size=994)]
    for idx in (415, 425, 435, 445, 455, 465, 555, 565, 575, 585, 615, 625, 680, 690):
        fb_chars[idx - 1] = "C"
    fb_chars[497] = "N"  # N523
    fb_chars[598] = "N"  # N624
    fb_seq = "".join(fb_chars)

    fb_json = tmp_path / "full_bare_data.json"
    fb_json.write_text(
        json.dumps({"sequences": [{"protein": {"id": "A", "sequence": fb_seq, "unpairedMsa": f">A\n{fb_seq}\n>h1\n{fb_seq}\n", "pairedMsa": "", "templates": []}}]}),
        encoding="utf-8",
    )
    fb_atoms = [
        {"group": "ATOM", "chain": "A", "resnum": r, "comp": w10.AA1_TO_3[fb_seq[r - 1]], "atom": "CA", "el": "C", "xyz": np.array([r * 3.8, 2.0 * math.sin(r * 0.2), 2.0 * math.cos(r * 0.2)])}
        for r in range(1, 995)
    ]
    fb_xyz = {int(a["resnum"]): a["xyz"] for a in fb_atoms}
    fb_cif = _write_mini_cif(tmp_path / "full_bare.cif", fb_atoms)

    # Synthetic arm2_a3g3f CIF (192..215 covers N624 anchor on Sushi4 549..608, plus sugar chains C..N)
    arm2_atoms: list[dict] = []
    for rl, fb_r in enumerate(range(411, 626), 1):
        arm2_atoms.append({"group": "ATOM", "chain": "A", "resnum": rl, "comp": w10.AA1_TO_3[fb_seq[fb_r - 1]], "atom": "CA", "el": "C", "xyz": fb_xyz[fb_r]})
    for idx_g, cid in enumerate("CDEFGHIJKLMN"):
        arm2_atoms.append({"group": "HETATM", "chain": cid, "resnum": 1, "comp": "GAL", "atom": "C1", "el": "C", "xyz": fb_xyz[599] + np.array([0.0, 25.0 + idx_g, 0.0])})
    arm2_cif = _write_mini_cif(tmp_path / "arm2_a3g3f.cif", arm2_atoms)

    # Synthetic 052 primary CIF: Chain A = target 549..726 (178 aa), Chain B = 052 binder (87 aa)
    # Place 052 residues 1..16 as core (>=3 contacts to target), 17..34 as rim (1-2 contacts to target), 35..87 distal
    p052_atoms: list[dict] = []
    for rl in range(1, 179):
        fb_r = 548 + rl
        p052_atoms.append({"group": "ATOM", "chain": "A", "resnum": rl, "comp": w10.AA1_TO_3[fb_seq[fb_r - 1]], "atom": "CA", "el": "C", "xyz": fb_xyz[fb_r]})
        p052_atoms.append({"group": "ATOM", "chain": "A", "resnum": rl, "comp": w10.AA1_TO_3[fb_seq[fb_r - 1]], "atom": "CB", "el": "C", "xyz": fb_xyz[fb_r] + np.array([0.0, 1.5, 0.0])})
    for bi in range(1, len(m2_052) + 1):
        aa3 = w10.AA1_TO_3[m2_052[bi - 1]]
        if bi <= 14:
            # Core: close to several target atoms (both S4 and S5)
            t_r = 560 if bi <= 8 else 620
            base = fb_xyz[t_r] + np.array([0.1 * bi, 2.8, 0.0])
            p052_atoms.append({"group": "ATOM", "chain": "B", "resnum": bi, "comp": aa3, "atom": "CA", "el": "C", "xyz": base})
            p052_atoms.append({"group": "ATOM", "chain": "B", "resnum": bi, "comp": aa3, "atom": "CB", "el": "C", "xyz": base + np.array([0.0, 0.8, 0.0])})
            p052_atoms.append({"group": "ATOM", "chain": "B", "resnum": bi, "comp": aa3, "atom": "CG", "el": "C", "xyz": base + np.array([0.5, 0.5, 0.0])})
            p052_atoms.append({"group": "ATOM", "chain": "B", "resnum": bi, "comp": aa3, "atom": "CD", "el": "C", "xyz": base + np.array([-0.5, 0.5, 0.0])})
        elif bi <= 34:
            # Rim: 1 contact to a distinct target residue (565 + bi - 15)
            t_r = 565 + (bi - 15)
            base = fb_xyz[t_r] + np.array([0.0, 4.1, 0.0])
            p052_atoms.append({"group": "ATOM", "chain": "B", "resnum": bi, "comp": aa3, "atom": "CA", "el": "C", "xyz": base})
        else:
            # Distal surface
            base = fb_xyz[560] + np.array([bi * 2.0, 35.0, 15.0])
            p052_atoms.append({"group": "ATOM", "chain": "B", "resnum": bi, "comp": aa3, "atom": "CA", "el": "C", "xyz": base})
    p052_cif = _write_mini_cif(tmp_path / "052_primary_s1_model.cif", p052_atoms)

    gal_json = tmp_path / "wt_gal3c_c173s_data.json"
    gal_json.write_text(
        json.dumps({"sequences": [{"protein": {"id": "B", "sequence": wt, "unpairedMsa": f">q\n{wt}\n" + "".join(f">h{k}\n{wt}\n" for k in range(1, 7)), "pairedMsa": f">q\n{wt}\n>p1\n{wt}\n", "templates": [{"mmcif": "strip"}]}}]}),
        encoding="utf-8",
    )

    p_m1 = tmp_path / "de_m1a_promoted.tsv"
    w10.write_lineage_tsv(p_m1, [
        {"design_id": "WT_LECTIN-Gal3C-C173S_WT_masked", "sequence": wt, "control_type": "wt_baseline"},
        {"design_id": "WT_LECTIN-Gal3C-DE_g08_c03", "sequence": c03, "control_type": ""},
        {"design_id": "WT_LECTIN-Gal3C-DE_g08_c08", "sequence": c08, "control_type": ""},
    ])
    p_bb2 = tmp_path / "m2_v3b_summary.tsv"
    w10.write_lineage_tsv(p_bb2, [
        {
            "design_id": fpanel.TARGET_052_DESIGN_ID,
            "parent_backbone_id": "v3b_s4s5_052",
            "sequence_track": "rescue_052_double_shave",
            "active_arm": "V3B_S4S5",
            "best_fusion_term": "C",
            "d_term_n624_glycent": 26.5701,
            "sequence": m2_052,
            "primary_cif": str(p052_cif),
        },
    ])
    p_lad99 = tmp_path / "m2_099_ladder.tsv"
    w10.write_lineage_tsv(p_lad99, [
        {"design_id": "099_R2", "ladder_rung": "R2_mid", "sequence": m2_099_r2},
        {"design_id": "099_R5", "ladder_rung": "R5_ctl", "sequence": m2_099_r5},
    ])
    p_opt = tmp_path / "f1_optimal_linkers.tsv"
    w10.write_lineage_tsv(p_opt, [
        {
            "design_id": "WT_LECTIN-Gal3C__099_R2__DEg7v3",
            "linker_id": "L6_DE_65aa",
            "linker_seq": "DSASSS",
            "m2_evolved_seq": m2_099_r2[:-3] + "NTD",
            "m1_seq": "DIV" + wt[3:],
            "sequence": m2_099_r2[:-3] + "NTD" + "DSASSS" + "DIV" + wt[3:],
            "m2_start": 1, "m2_end": 79, "linker_start": 80, "linker_end": 85, "m1_start": 86, "m1_end": 223,
        }
    ])
    p_de = tmp_path / "junction_de_trace.tsv"
    w10.write_lineage_tsv(p_de, [
        {
            "design_id": "WT_LECTIN-Gal3C__099_R2__DEg4v1",
            "linker_id": "L6_DE_fc7c",
            "linker_seq": "GSASNG",
            "m2_evolved_seq": m2_099_r2[:-3] + "TND",
            "m1_seq": "DIV" + wt[3:],
            "sequence": m2_099_r2[:-3] + "TND" + "GSASNG" + "DIV" + wt[3:],
            "m2_start": 1, "m2_end": 79, "linker_start": 80, "linker_end": 85, "m1_start": 86, "m1_end": 223,
        }
    ])
    p_probe = tmp_path / "fusion_full994_probe_summary.tsv"
    w10.write_lineage_tsv(p_probe, [
        {
            "design_id": "WT_LECTIN-Gal3C__v3b_s4s5_099_R2_mid__DEg4v1",
            "probe_tag": "DEg4v1",
            "linker_id": "L6_DE_fc7c",
            "sequence": m2_099_r2[:-3] + "TND" + "GSASNG" + "DIV" + wt[3:],
            "m2_start": 1, "m2_end": 79, "linker_start": 80, "linker_end": 85, "m1_start": 86, "m1_end": 223,
        },
        {
            "design_id": "WT_LECTIN-Gal3C__v3b_s4s5_099_R2_mid__DEg3v6",
            "probe_tag": "DEg3v6",
            "linker_id": "L6_DE_34a4",
            "sequence": m2_099_r2[:-3] + "TND" + "GSNSGG" + "DIV" + wt[3:],
            "m2_start": 1, "m2_end": 79, "linker_start": 80, "linker_end": 85, "m1_start": 86, "m1_end": 223,
        },
    ])
    p_dualev = tmp_path / "dual_evolved_fusion_summary.tsv"
    w10.write_lineage_tsv(p_dualev, [
        {
            "design_id": "WT_LECTIN-Gal3C-WT__099_R2__DSASSS",
            "linker_id": "L6_DE_65aa",
            "sequence": m2_099_r2[:-3] + "NTD" + "DSASSS" + "DIV" + wt[3:],
            "m2_start": 1, "m2_end": 79, "linker_start": 80, "linker_end": 85, "m1_start": 86, "m1_end": 223,
        },
        {
            "design_id": "WT_LECTIN-Gal3C-DEg08c03__099_R2__GSASNG",
            "linker_id": "L6_DE_fc7c",
            "sequence": m2_099_r2[:-3] + "TND" + "GSASNG" + "DIV" + c03[3:],
            "m2_start": 1, "m2_end": 79, "linker_start": 80, "linker_end": 85, "m1_start": 86, "m1_end": 223,
        },
        {
            "design_id": "WT_LECTIN-Gal3C-DEg08c03__052_K64A_S35G__DSASSS",
            "linker_id": "L6_DE_65aa",
            "sequence": m2_052 + "DSASSS" + c03,
            "m2_start": 1, "m2_end": 87, "linker_start": 88, "linker_end": 93, "m1_start": 94, "m1_end": 231,
        },
    ])
    return {
        "de_m1a": p_m1,
        "m2_bb2": p_bb2,
        "m2_099_lad": p_lad99,
        "f1_opt": p_opt,
        "f1_de": p_de,
        "probe": p_probe,
        "dual_ev": p_dualev,
        "arm2_cif": arm2_cif,
        "fb_cif": fb_cif,
        "fb_json": fb_json,
        "fb_seq": fb_seq,
        "fb_xyz": fb_xyz,
        "gal_json": gal_json,
        "m2_052": m2_052,
    }


def test_panel_assembly_selection_his6_and_real_repo_dry_check(tmp_path: Path) -> None:
    """Verify 14-construct assembly, byte-for-byte parity, selection logic, His6 budgets, and real-repo dry_check."""
    inp = _make_synthetic_inputs(tmp_path)
    lad_052 = fpanel._build_preview_052_ladder_for_dry_check(inp["m2_052"])
    panel = fpanel.build_final_full994_panel(
        de_m1a_tsv=inp["de_m1a"],
        m2_052_ladder_rows=lad_052,
        m2_099_ladder_tsv=inp["m2_099_lad"],
        f1_opt_tsv=inp["f1_opt"],
        f1_de_tsv=inp["f1_de"],
        probe_tsv=inp["probe"],
        dual_evolved_tsv=inp["dual_ev"],
    )
    cands = [c for c in panel if c["is_ctl"] == 0]
    ctls = [c for c in panel if c["is_ctl"] == 1]
    assert len(panel) == 14 and len(cands) == 10 and len(ctls) == 4
    assert sum(1 for c in cands if c["parent_backbone_id"] == "v3b_s4s5_052") == 6
    assert sum(1 for c in cands if c["parent_backbone_id"] == "v3b_s4s5_099") == 4
    assert [c["control_type"] for c in ctls] == [
        "arm_ablation_m1", "arm_ablation_m2", "double_null_ctl", "double_null_ctl",
    ]
    for c in panel:
        assert c["cys_cnt"] == 0 and c["sequon_cnt"] == 0 and c["pro_cnt"] == 9
        assert c["m2_pro_cnt"] == 0 and c["linker_pro_cnt"] == 0
        assert c["full994_n624_tokens"] <= 1536 and c["full994_dual_tokens"] <= 1536

    by_tag = {c["short_tag"]: c for c in panel}
    # Byte-for-byte parity of 052_R0_DSASSS_c03
    ref_052 = next(r for r in gb.read_tsv(inp["dual_ev"]) if "052_K64A_S35G" in r["design_id"])
    assert by_tag["052_R0_DSASSS_c03"]["sequence"] == ref_052["sequence"]
    assert by_tag["052_R0_DSASSS_c03"]["m2_seq"].endswith("TVS")
    assert by_tag["052_R0_DSASSS_c03"]["m1_seq"].startswith("LIV")

    # His6 construction & <= 1536 token check
    h6 = fpanel.build_his6_construct(by_tag["052_R0_DSASSS_c03"])
    assert h6["sequence"].endswith("GSGHHHHHH")
    assert h6["cys_cnt"] == 0 and h6["sequon_cnt"] == 0 and h6["pro_cnt"] == 9
    assert h6["full994_n624_tokens"] == 994 + 240 + 146 == 1380 <= 1536

    # Gate edge cases
    good_row = {
        "is_ctl": 0, "control_type": "", "full994_m2_s4": 30, "full994_m2_s5c": 20,
        "full994_m2_ctld": 0, "full994_m1_n624": 35, "full994_clash_22A": 0,
        "full994_n624_glyco_ipTM": 0.44, "full994_n624_overall_ipTM": 0.48,
        "full994_and_gate_delta": 0.14, "apo_noncollapse_ok": 1, "homodimer_ipTM": 0.11,
        "cys_cnt": 0, "sequon_cnt": 0, "m2_pro_cnt": 0, "linker_pro_cnt": 0,
    }
    assert fpanel.evaluate_final_full994_pass(good_row) == 1
    assert fpanel.evaluate_final_full994_pass({**good_row, "homodimer_ipTM": 0.24}) == 1
    assert fpanel.evaluate_final_full994_pass({**good_row, "homodimer_ipTM": 0.25}) == 0
    assert fpanel.evaluate_final_full994_pass({**good_row, "homodimer_ipTM": 0.26}) == 0
    assert fpanel.evaluate_final_full994_pass({**good_row, "is_ctl": 1}) == 0
    assert fpanel.evaluate_final_full994_pass({**good_row, "full994_and_gate_delta": 0.09}) == 0
    assert fpanel.evaluate_final_full994_pass({**good_row, "full994_m2_ctld": 1}) == 0

    # His6 gate edge cases: m2_ctld == 0 AND his6_apo_intra_domain_contacts <= 10 (aligned with Argon)
    good_h6 = {
        **h6,
        "his6_full994_clash_22A": 0,
        "his6_full994_m2_s4": 30,
        "his6_full994_m2_s5c": 18,
        "his6_full994_m2_ctld": 0,
        "his6_full994_m1_n624": 32,
        "his6_apo_intra_domain_contacts": 10,
        "his6_apo_noncollapse_ok": 1,
    }
    assert fpanel.evaluate_his6_ok(good_h6, require_apo=True) == 1
    assert fpanel.evaluate_his6_ok({**good_h6, "his6_full994_m2_ctld": 1}, require_apo=False) == 0
    assert fpanel.evaluate_his6_ok({**good_h6, "his6_full994_m2_ctld": 1}, require_apo=True) == 0
    assert fpanel.evaluate_his6_ok({**good_h6, "his6_apo_intra_domain_contacts": 11, "his6_apo_noncollapse_ok": 0}, require_apo=True) == 0
    assert fpanel.evaluate_his6_ok({**good_h6, "his6_apo_intra_domain_contacts": 11, "his6_apo_noncollapse_ok": 1}, require_apo=True) == 0
    assert fpanel.evaluate_his6_ok({**good_h6, "his6_apo_intra_domain_contacts": 4, "his6_apo_noncollapse_ok": 0}, require_apo=True) == 0

    # Tier 2a selection guarantees best 052 + best 099 even if all 052s rank above 099s
    mock_rows = [
        {
            "design_id": c["design_id"],
            "parent_backbone_id": c["parent_backbone_id"],
            "is_ctl": c["is_ctl"],
            "full994_pass": 1 if (c["is_ctl"] == 0 and c["parent_backbone_id"] == "v3b_s4s5_052") else 0,
            "full994_and_gate_delta": 0.20 if c["parent_backbone_id"] == "v3b_s4s5_052" else 0.12,
            "full994_n624_overall_ipTM": 0.48,
            "full994_clash_22A": 0,
            "full994_n624_glyco_ipTM": 0.42,
        }
        for c in panel
    ]
    t2 = fpanel.select_tier2_top_candidates(mock_rows, max_cands=4)
    assert len(t2) == 4
    assert any("052_" in d for d in t2) and any("099_" in d for d in t2)

    # Real repo TSV dry_check (pre-F0 mode on fresh run dir)
    real_tsvs = (
        fpanel.DEFAULT_DE_M1A_TSV, fpanel.DEFAULT_M2_BB2_TSV, fpanel.DEFAULT_M2_099_LADDER_TSV,
        fpanel.DEFAULT_F1_OPT_TSV, fpanel.DEFAULT_F1_DE_TSV, fpanel.DEFAULT_PROBE_TSV, fpanel.DEFAULT_DUAL_EVOLVED_TSV,
    )
    if all(Path(p).exists() for p in real_tsvs):
        assert fpanel.main(["--run", str(tmp_path / "fresh_real_run"), "dry_check"]) == 0


def test_e2e_mocked_stage_a_f0_052_and_stage_b_full994_argon_bash_privacy(tmp_path: Path) -> None:
    """Exercise Stage A (052 F0 ladder) -> Stage B (B1/B2/B3 single-runner) -> Argon linked_fusion ACCEPTED -> bash -n & privacy."""
    inp = _make_synthetic_inputs(tmp_path)
    run_dir = tmp_path / "run_final_panel"

    args = SimpleNamespace(
        run=str(run_dir),
        de_m1a_tsv=str(inp["de_m1a"]),
        m2_bb2_tsv=str(inp["m2_bb2"]),
        m2_099_ladder_tsv=str(inp["m2_099_lad"]),
        f1_opt_tsv=str(inp["f1_opt"]),
        f1_de_tsv=str(inp["f1_de"]),
        probe_tsv=str(inp["probe"]),
        dual_evolved_tsv=str(inp["dual_ev"]),
        arm2_a3g3f_cif=str(inp["arm2_cif"]),
        full_bare_cif=str(inp["fb_cif"]),
        full_bare_json=str(inp["fb_json"]),
        gal3c_msa_json=str(inp["gal_json"]),
        jax_cache_dir=str(tmp_path / "jax_cache"),
        top_tier2=4,
        top_his6=2,
        no_fail_breaker=False,
    )

    # 1) Stage A1 prep
    assert fpanel.cmd_stage_f0_052_prep(args) == 0
    f0_dir = run_dir / "f0_052"
    wt_id = fpanel.TARGET_052_DESIGN_ID
    ld_sub = f0_dir / wt_id
    cands = gb.read_tsv(f0_dir / "ladder_candidates.tsv")
    assert len(cands) >= 6

    # Synthesize ThermoMPNN-D, StaB-ddG, and tmol scores for the enumerated 052 candidates
    tm_csv = ld_sub / f"{wt_id}_thermompnn.csv"
    with tm_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ddG (kcal/mol)", "Mutation"])
        for i in range(1, len(inp["m2_052"]) + 1):
            wt_aa = inp["m2_052"][i - 1]
            for aa in ("A", "S", "G", "D", "E", "N", "Q", "T", "K", "V"):
                w.writerow(["0.15", f"{wt_aa}A{i}{aa}"])

    sd_csv = ld_sub / "stabddg_out" / "stabddg.csv"
    sd_csv.parent.mkdir(parents=True, exist_ok=True)
    tmol_rows: list[dict[str, Any]] = []
    with sd_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Name", "Mutation", "pred_trial_0", "pred_trial_1"])
        k_idx = 0
        for c in cands:
            smut = str(c["stabddg_mut"])
            if not smut:
                continue
            if int(c["is_calibration"]) == 1:
                val = 3.5 if c["cal_tag"] == "CAL_CORE_HOTSPOT" else 0.1
            else:
                # Spread across R1 (1..2), R2 (2..3.2), R3 (3.2..4.5)
                val = 1.2 + 0.35 * (k_idx % 10)
                k_idx += 1
                tmol_rows.append({
                    "parent_wt_id": wt_id,
                    "mutation_set": c["mutation_set"],
                    "tmol_delta_dE_bind": round(0.5 + 0.25 * (k_idx % 8), 4),
                })
            w.writerow([f"{wt_id}_AB_A_B", smut, f"{val:.4f}", f"{val + 0.05:.4f}"])
    w10.write_lineage_tsv(f0_dir / "tmol_ladder.tsv", tmol_rows)

    # 2) Mock AF3HotRunner tracking strict single live runner + empty pairedMsa/templates
    fb_seq = inp["fb_seq"]
    fb_xyz = inp["fb_xyz"]
    tracker = {"live": 0, "peak": 0, "buckets": [], "jobs": []}

    class _FakeJax:
        def clear_caches(self):
            pass

    class _MockRunner:
        def __init__(self, **kwargs):
            tracker["live"] += 1
            tracker["peak"] = max(tracker["peak"], tracker["live"])
            tracker["buckets"].append(tuple(kwargs.get("buckets", ())))
            self._jax = _FakeJax()
            self._model_params = object()
            self._jitted_apply = object()
            self._device = object()

        def predict_json(self, payload, out_dir: Path, job_name: str):
            tracker["jobs"].append(job_name)
            out_dir.mkdir(parents=True, exist_ok=True)
            for ent in payload["sequences"]:
                if "protein" in ent:
                    assert ent["protein"]["pairedMsa"] == "", f"pairedMsa leaked in {job_name}"
                    assert ent["protein"]["templates"] == []

            seqs = payload["sequences"]
            is_apo = len(seqs) == 1
            is_hd = "_homodimer_" in job_name
            is_bare_pose = "_bare_pose_" in job_name
            is_r5 = "_r5_ctl" in job_name or "_ctl_m2_dead" in job_name or "_ctl_double_null" in job_name
            is_m1_dead = "_ctl_m1_dead" in job_name or "_ctl_double_null" in job_name
            is_dual = "_full994_dual_" in job_name
            is_full_bare = "_full994_bare_" in job_name

            b_seq = seqs[0]["protein"]["sequence"] if is_apo else seqs[1]["protein"]["sequence"]
            atoms: list[dict] = []
            if not is_apo and not is_hd:
                t_seq = seqs[0]["protein"]["sequence"]
                fb_s = 1 if len(t_seq) == 994 else 549
                for rl in range(1, len(t_seq) + 1):
                    atoms.append({"group": "ATOM", "chain": "A", "resnum": rl, "comp": w10.AA1_TO_3[fb_seq[fb_s + rl - 2]], "atom": "CA", "el": "C", "xyz": fb_xyz[fb_s + rl - 1]})

            n624_pt = np.array([2500.0, 90.0, 0.0])
            for i in range(1, len(b_seq) + 1):
                if i <= 18:
                    pt = (fb_xyz[560] + np.array([0.05 * i, 3.3, 0.0])) if not is_r5 else np.array([5000.0 + i, 5000.0, 0.0])
                elif i <= 32:
                    pt = (fb_xyz[620] + np.array([0.05 * i, 3.3, 0.0])) if not is_r5 else np.array([5000.0 + i, 5000.0, 0.0])
                elif not is_bare_pose and 100 <= i < 125:
                    pt = (n624_pt + np.array([0.05 * (i - 100), 3.0, 0.0])) if not is_m1_dead else np.array([6000.0 + i, 6000.0, 0.0])
                elif i <= 79:
                    pt = np.array([2000.0 + (i % 10) * 1.5, 110.0 + (i // 10) * 1.5, 10.0])
                elif i <= 87:
                    pt = np.array([2300.0 + (i % 10) * 1.5, 110.0 + (i // 10) * 1.5, 10.0])
                else:
                    pt = np.array([2600.0 + (i % 10) * 1.5, 110.0 + (i // 10) * 1.5, 10.0])
                atoms.append({"group": "ATOM", "chain": "B", "resnum": i, "comp": "SER", "atom": "CA", "el": "C", "xyz": pt})

            ligs = [e["ligand"]["id"] for e in seqs if "ligand" in e]
            for idx_g, cid in enumerate(ligs):
                g_xyz = np.array([-500.0, -500.0, 0.0]) if (is_dual and idx_g < 12) else n624_pt
                atoms.append({"group": "HETATM", "chain": cid, "resnum": 1, "comp": "GAL", "atom": "C1", "el": "C", "xyz": g_xyz})

            cp = _write_mini_cif(out_dir / f"{job_name}_model.cif", atoms, block=job_name)
            n_ch = len(seqs)
            pm = [[0.0] * n_ch for _ in range(n_ch)]
            if is_hd:
                sm = {"iptm": 0.11, "ptm": 0.88}
            elif is_apo:
                sm = {"iptm": 0.0, "ptm": 0.90}
            elif is_bare_pose:
                ip_v = 0.12 if is_r5 else 0.86
                pm[0][1] = pm[1][0] = ip_v
                sm = {"iptm": ip_v, "ptm": 0.88, "chain_iptm": [ip_v, ip_v], "chain_pair_iptm": pm}
            else:
                prot_ip = 0.12 if is_r5 else 0.44
                gly_ip = 0.04 if is_m1_dead else 0.46
                pm[0][1] = pm[1][0] = prot_ip
                if is_dual and n_ch >= 26:
                    for j in range(14, 26):
                        pm[1][j] = pm[j][1] = gly_ip
                elif len(ligs) == 12 and n_ch >= 14:
                    for j in range(2, 14):
                        pm[1][j] = pm[j][1] = gly_ip
                if is_full_bare:
                    ov = 0.14 if is_r5 else 0.24
                else:
                    ov = 0.16 if (is_r5 and is_m1_dead) else (0.31 if (is_r5 or is_m1_dead) else 0.48)
                sm = {"iptm": ov, "ptm": 0.85, "chain_iptm": [prot_ip] * n_ch, "chain_pair_iptm": pm}

            cf = {
                "atom_chain_ids": [a["chain"] for a in atoms],
                "atom_plddts": [89.0] * len(atoms),
                "token_chain_ids": ["A", "B"],
                "token_res_ids": [1, 100],
                "pae": [[1.0, 26.0], [26.0, 1.0]],
            }
            (out_dir / f"{job_name}_summary_confidences.json").write_text(json.dumps(sm), encoding="utf-8")
            (out_dir / f"{job_name}_confidences.json").write_text(json.dumps(cf), encoding="utf-8")
            return cp, sm, cf

    orig_rel = m1a._release_af3_runner

    def _track_rel(r):
        if getattr(r, "_model_params", None) is not None:
            tracker["live"] = max(0, tracker["live"] - 1)
        orig_rel(r)

    with patch.object(hall_pred, "AF3HotRunner", _MockRunner), patch.object(
        m1a, "_release_af3_runner", side_effect=_track_rel
    ):
        assert fpanel.cmd_stage_f0_052_select_and_af3(args) == 0
        # Post-F0 dry_check must also pass!
        assert fpanel.cmd_dry_check(args) == 0
        assert fpanel.cmd_stage_full994_gpu(args) == 0
        assert fpanel.cmd_stage_report(args) == 0

    assert tracker["peak"] == 1 and tracker["live"] == 0
    assert tracker["buckets"] == [
        b1.F0_AF3_BUCKETS,
        fpanel.SUBPHASE_B1_BUCKETS,
        fpanel.SUBPHASE_B2_BUCKETS,
        fpanel.SUBPHASE_B3_BUCKETS,
    ]

    brk = json.loads((f0_dir / "f0_052_breaker.json").read_text(encoding="utf-8"))
    assert brk["f0_052_breaker_pass"] is True
    lad_rows = gb.read_tsv(f0_dir / "m2_052_attenuation_ladder.tsv")
    assert {r["ladder_rung"] for r in lad_rows} == {"R0_WT", "R1_mild", "R2_mid", "R3_weak", "R5_ctl"}

    summ_p = run_dir / "final_full994_panel_summary.tsv"
    his6_p = run_dir / "final_full994_panel_his6.tsv"
    rep = json.loads((run_dir / "final_full994_panel_report.json").read_text(encoding="utf-8"))
    assert rep["counts"]["total_rows"] == 14
    assert rep["counts"]["candidates"] == 10
    assert rep["counts"]["controls"] == 4
    assert rep["counts"]["full994_pass"] == 10
    assert rep["counts"]["tier2a_3seed_evaluated"] == 4
    assert rep["counts"]["tier2b_dual_evaluated"] == 5  # top 4 + ctl_052_m2_dead
    assert rep["counts"]["tier2b_dual_n624_selectivity_ok"] == 4
    assert rep["counts"]["his6_evaluated"] == 2
    assert rep["counts"]["his6_ok"] == 2

    # Real Argon audits MUST return ACCEPTED (exit 0)!
    p_f0 = subprocess.run(
        [sys.executable, str(ARGON_AUDIT), "--check-sequences", str(f0_dir / "m2_052_attenuation_ladder.tsv"), "--name-col", "design_id", "--forbid-sequon", "--json"],
        capture_output=True, text=True,
    )
    assert p_f0.returncode == 0, f"Argon f0_052 audit failed:\n{p_f0.stdout}\n{p_f0.stderr}"

    p_sum = subprocess.run(
        [
            sys.executable, str(ARGON_AUDIT),
            "--check-sequences", str(summ_p), "--name-col", "design_id", "--forbid-sequon", "--allow-wt-lectin-pro",
            "--check-metrics", str(summ_p),
            "--check-round", str(summ_p), "--profile", "linked_fusion", "--json",
        ],
        capture_output=True, text=True,
    )
    assert p_sum.returncode == 0, f"Argon linked_fusion audit failed:\n{p_sum.stdout}\n{p_sum.stderr}"

    p_h6 = subprocess.run(
        [sys.executable, str(ARGON_AUDIT), "--check-sequences", str(his6_p), "--name-col", "design_id", "--forbid-sequon", "--allow-wt-lectin-pro", "--json"],
        capture_output=True, text=True,
    )
    assert p_h6.returncode == 0, f"Argon His6 audit failed:\n{p_h6.stdout}\n{p_h6.stderr}"

    p_sh = subprocess.run(["bash", "-n", str(SERVER_SH)], capture_output=True, text=True)
    assert p_sh.returncode == 0, p_sh.stderr
    p_priv = subprocess.run(
        [sys.executable, str(ARGON_AUDIT), "--check-privacy", str(DESIGN_DIR / "n624_wave10_final_full994_panel.py"), str(SERVER_SH)],
        capture_output=True, text=True,
    )
    assert p_priv.returncode == 0, f"privacy audit failed:\n{p_priv.stdout}\n{p_priv.stderr}"
