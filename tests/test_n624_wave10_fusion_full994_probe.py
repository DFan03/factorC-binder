"""Unit tests for Wave 10 Intact-Proenzyme `full994` Probe (`n624_wave10_fusion_full994_probe.py`)."""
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
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(DESIGN_DIR), str(COLAB_DIR), str(HALL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import n624_glyco_bench as gb  # noqa: E402
import n624_wave10_batch1_fusion as b1  # noqa: E402
import n624_wave10_colab_scorer as cs  # noqa: E402
import n624_wave10_dryrun as w10  # noqa: E402
import n624_wave10_fusion_full994_probe as prb  # noqa: E402
import n624_wave10_m1_a as m1a  # noqa: E402

ARGON_AUDIT = REPO_ROOT / "agents" / "argon-reviewer" / "tools" / "argon_audit.py"
SERVER_SH = REPO_ROOT / "scripts" / "server" / "run_n624_wave10_fusion_full994_probe.sh"

M2_CLEAN = "VTLTATASATSVTLSVTGLEDGKYELQFTNGDTFSASTTIEAKNGKAETTITGLNSGSTYTFELIKDGKVLATVTVTTL"
M2_R5 = "VTLTATASKTSVTLSVTGLEDGKYELDFTNGKTAEDKATIEAKNGKAETTEDKLASGSTYTFELIKDGKVLATVTVTTL"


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


def _make_source_tsvs(tmp_path: Path) -> tuple[Path, Path, Path]:
    wt_gal = cs.GAL3C_C173S_SEQ
    de_gal = "LA" + wt_gal[2:]  # valid ±3 aa N-junction DE edit (0 extra Pro, locked core intact)
    de_rows = [
        {
            "design_id": "WT_LECTIN-Gal3C__099_R2_mid__DEg3v2",
            "parent_backbone_id": "v3b_s4s5_099",
            "parent_wt_id": "v3b_s4s5_099_E55Q_R27Q",
            "sequence_track": "wt_lectin_fusion",
            "ladder_rung": "R2_mid",
            "mutation_set": "E9A,Q55N",
            "linker_id": "L7_DE_1",
            "topology": "M2-Linker-M1",
            "best_fusion_term": "C",
            "sequence": M2_CLEAN + "GGGSGQS" + de_gal,
            "m2_start": 1, "m2_end": len(M2_CLEAN),
            "linker_start": len(M2_CLEAN) + 1, "linker_end": len(M2_CLEAN) + 7,
            "m1_start": len(M2_CLEAN) + 8, "m1_end": len(M2_CLEAN) + 7 + len(de_gal),
        },
        {
            "design_id": "WT_LECTIN-Gal3C__099_R2_mid__DEg3v6",
            "parent_backbone_id": "v3b_s4s5_099",
            "parent_wt_id": "v3b_s4s5_099_E55Q_R27Q",
            "sequence_track": "wt_lectin_fusion",
            "ladder_rung": "R2_mid",
            "mutation_set": "E9A,Q55N",
            "linker_id": "L6_DE_2",
            "topology": "M2-Linker-M1",
            "best_fusion_term": "C",
            "sequence": M2_CLEAN + "DGESGS" + wt_gal,
            "m2_start": 1, "m2_end": len(M2_CLEAN),
            "linker_start": len(M2_CLEAN) + 1, "linker_end": len(M2_CLEAN) + 6,
            "m1_start": len(M2_CLEAN) + 7, "m1_end": len(M2_CLEAN) + 6 + len(wt_gal),
        },
    ]
    cl_rows = [
        {
            "design_id": "WT_LECTIN-Gal3C__099_R2_mid__L8",
            "parent_backbone_id": "v3b_s4s5_099",
            "parent_wt_id": "v3b_s4s5_099_E55Q_R27Q",
            "sequence_track": "wt_lectin_fusion",
            "ladder_rung": "R2_mid",
            "mutation_set": "E9A,Q55N",
            "linker_id": "L8_GGGSGGGS",
            "topology": "M2-Linker-M1",
            "best_fusion_term": "C",
            "sequence": M2_CLEAN + "GGGSGGGS" + wt_gal,
            "m2_start": 1, "m2_end": len(M2_CLEAN),
            "linker_start": len(M2_CLEAN) + 1, "linker_end": len(M2_CLEAN) + 8,
            "m1_start": len(M2_CLEAN) + 9, "m1_end": len(M2_CLEAN) + 8 + len(wt_gal),
        },
    ]
    lad_rows = [
        {"design_id": "099_R0_WT", "ladder_rung": "R0_WT", "is_r5_ctl": 0, "sequence": M2_CLEAN},
        {"design_id": "099_R5_ctl", "ladder_rung": "R5_ctl", "is_r5_ctl": 1, "sequence": M2_R5},
    ]
    de_p = tmp_path / "junction_de_trace.tsv"
    cl_p = tmp_path / "closed_loop_trace.tsv"
    lad_p = tmp_path / "m2_attenuation_ladder.tsv"
    w10.write_lineage_tsv(de_p, de_rows)
    w10.write_lineage_tsv(cl_p, cl_rows)
    w10.write_lineage_tsv(lad_p, lad_rows)
    return de_p, cl_p, lad_p


def test_load_constructs_matched_controls_hygiene_and_token_budget(tmp_path: Path) -> None:
    """Verify dynamic loading, 7A_ctl/R5_ctl synthesis (0/0/9-native-Pro), Argon seq check, and 1536 token budget."""
    de_p, cl_p, lad_p = _make_source_tsvs(tmp_path)
    constructs = prb.load_probe_constructs(
        junction_de_tsv=de_p,
        closed_loop_tsv=cl_p,
        m2_ladder_tsv=lad_p,
        design_ids=["DEg3v2", "DEg3v6", "L8"],
    )
    assert len(constructs) == 5  # 3 candidates + 2 matched controls from #1 (DEg3v2)
    assert [c["probe_tag"] for c in constructs] == ["DEg3v2", "DEg3v6", "L8", "DEg3v2_7A_ctl", "DEg3v2_R5_ctl"]

    ctl_7a, ctl_r5 = constructs[3], constructs[4]
    assert ctl_7a["is_ctl"] == 1 and ctl_7a["control_type"] == "arm_ablation_m1" and ctl_7a["is_gal3c_7a_ctl"] == 1
    assert ctl_7a["m1_seq"] == m1a.GAL3C_C173S_7A_SEQ
    assert ctl_7a["m2_seq"] == constructs[0]["m2_seq"]
    assert ctl_r5["is_ctl"] == 1 and ctl_r5["control_type"] == "arm_ablation_m2" and ctl_r5["is_gal3c_7a_ctl"] == 0
    assert ctl_r5["m2_seq"] == M2_R5
    assert ctl_r5["m1_seq"] == constructs[0]["m1_seq"]

    for c in constructs:
        assert c["cys_cnt"] == 0 and c["sequon_cnt"] == 0 and c["pro_cnt"] == 9
        assert c["m2_pro_cnt"] == 0 and c["linker_pro_cnt"] == 0
        assert c["full994_dual_tokens"] <= 1536 and c["fits_1536_bucket"] == 1

    # Exceeding 1536 tokens raises ValueError
    with pytest.raises(ValueError, match="token budget exceeded"):
        prb.compute_full994_token_budget(260)

    # All 5 synthesized constructs pass Argon --allow-wt-lectin-pro --forbid-sequon with 0 defects
    seq_tsv = tmp_path / "probe_seqs.tsv"
    w10.write_lineage_tsv(seq_tsv, constructs)
    res = subprocess.run(
        [
            sys.executable, str(ARGON_AUDIT),
            "--check-sequences", str(seq_tsv), "--name-col", "design_id",
            "--forbid-sequon", "--allow-wt-lectin-pro", "--json",
        ],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, f"Argon seq check failed:\n{res.stdout}\n{res.stderr}"


def test_clash_22a_ctld_hinge_rmsd_and_full994_dual_pass_logic(tmp_path: Path) -> None:
    """Verify <2.2 A clash vs 2.6 A H-bond, CTLD hinge RMSD after S4+S5 alignment, and full994_dual_pass boundaries."""
    # Reference full_bare atoms: CTLD (411..420), Sushi4 (549..560), Sushi5_core (612..620)
    fb_atoms: list[dict] = []
    for r in range(411, 421):
        fb_atoms.append({"group": "ATOM", "chain": "A", "resnum": r, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([-30.0 + (r - 411) * 1.5, 5.0 * np.sin(r), 2.0 * np.cos(r)])})
    for r in range(549, 561):
        fb_atoms.append({"group": "ATOM", "chain": "A", "resnum": r, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([(r - 549) * 2.0, 3.0 * np.sin(r), 2.0 * np.cos(r)])})
    for r in range(612, 621):
        fb_atoms.append({"group": "ATOM", "chain": "A", "resnum": r, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([30.0 + (r - 612) * 2.0, 3.0 * np.cos(r), 2.0 * np.sin(r)])})

    # Holo intact (rigid CTLD, M2 near S4+S5 at 2.6 A H-bond -> 0 clash_22A; M1 near N624 sugar O)
    holo_ok = list(fb_atoms)
    holo_ok.append({"group": "ATOM", "chain": "B", "resnum": 1, "comp": "SER", "atom": "OG", "el": "O", "xyz": fb_atoms[10]["xyz"] + np.array([0.0, 2.6, 0.0])})  # M2 near S4 (549) at 2.6 A
    holo_ok.append({"group": "ATOM", "chain": "B", "resnum": 2, "comp": "SER", "atom": "OG", "el": "O", "xyz": fb_atoms[-1]["xyz"] + np.array([0.0, 3.2, 0.0])})  # M2 near S5c (620) at 3.2 A
    holo_ok.append({"group": "ATOM", "chain": "B", "resnum": 100, "comp": "TRP", "atom": "CA", "el": "C", "xyz": np.array([80.0, 0.0, 0.0])})  # M1 near N624 sugar
    holo_ok.append({"group": "HETATM", "chain": "O", "resnum": 1, "comp": "GAL", "atom": "C1", "el": "C", "xyz": np.array([82.5, 0.0, 0.0])})  # Dual N624 sugar
    holo_ok.append({"group": "HETATM", "chain": "C", "resnum": 1, "comp": "GAL", "atom": "C1", "el": "C", "xyz": np.array([-80.0, 0.0, 0.0])})  # Dual N523 sugar far away
    cif_ok = _write_mini_cif(tmp_path / "holo_ok.cif", holo_ok)

    g_ok = prb.score_full994_holo_geometry(cif_ok, fb_atoms, m1_range=(90, 220), m2_range=(1, 79), glycan_mode="dual")
    assert g_ok["full994_clash_22A"] == 0
    assert g_ok["ctld_hinge_rmsd"] < 1e-3
    assert g_ok["m2_sushi4_c45"] >= 1 and g_ok["m2_sushi5c_c45"] >= 1 and g_ok["m2_ctld_c45"] == 0
    assert g_ok["m1_n624_gly_c45"] >= 1 and g_ok["m1_n523_gly_c45"] == 0

    # Hinged CTLD (+12 A shift on 411..420) + 1.9 A steric clash -> hinge_rmsd ~ 12.0 & clash_22A >= 1
    holo_bad = [
        dict(a, xyz=a["xyz"] + np.array([0.0, 12.0, 0.0])) if (a["chain"] == "A" and 411 <= a["resnum"] <= 420) else dict(a)
        for a in fb_atoms
    ]
    holo_bad.append({"group": "ATOM", "chain": "B", "resnum": 1, "comp": "ALA", "atom": "CB", "el": "C", "xyz": fb_atoms[10]["xyz"] + np.array([0.0, 1.9, 0.0])})
    cif_bad = _write_mini_cif(tmp_path / "holo_bad.cif", holo_bad)
    g_bad = prb.score_full994_holo_geometry(cif_bad, fb_atoms, m1_range=(90, 220), m2_range=(1, 79), glycan_mode="dual")
    assert g_bad["full994_clash_22A"] >= 1
    assert g_bad["ctld_hinge_rmsd"] == pytest.approx(12.0, abs=0.05)

    # full994_dual_pass boundary checks
    base_row = {
        "is_ctl": 0, "control_type": "",
        "m2_sushi4_c45": 10, "m2_sushi5c_c45": 6, "m2_ctld_c45": 0,
        "m1_n624_gly_c45": 15, "m1_n523_gly_c45": 0,
        "full994_clash_22A": 0, "dual_m1_n624_ipTM": 0.30,
        "cys_cnt": 0, "sequon_cnt": 0, "m2_pro_cnt": 0, "linker_pro_cnt": 0,
    }
    assert prb.evaluate_full994_dual_pass(base_row) == 1
    for k, v in (
        ("is_ctl", 1),
        ("m2_sushi4_c45", 9),
        ("m2_sushi5c_c45", 5),
        ("m2_ctld_c45", 1),
        ("m1_n624_gly_c45", 14),
        ("m1_n523_gly_c45", 1),
        ("full994_clash_22A", 1),
        ("dual_m1_n624_ipTM", 0.29),
    ):
        assert prb.evaluate_full994_dual_pass({**base_row, k: v}) == 0


def test_e2e_mocked_probe_gpu_paired_msa_empty_report_and_shell_hygiene(tmp_path: Path) -> None:
    """Exercise dry_check, mocked stage_probe_gpu (pairedMsa=='' verified), stage_report, bash -n, and privacy audit."""
    de_p, cl_p, lad_p = _make_source_tsvs(tmp_path)

    # Build minimal 994-aa Factor C + Gal3C MSA JSONs
    fb_chars = ["A"] * 994
    fb_chars[prb.FULL994_N523_POS - 1] = "N"
    fb_chars[prb.FULL994_N624_POS - 1] = "N"
    fb_seq = "".join(fb_chars)
    fb_json = tmp_path / "full_bare_data.json"
    fb_json.write_text(
        json.dumps({"sequences": [{"protein": {"id": "A", "sequence": fb_seq, "unpairedMsa": f">A\n{fb_seq}\n>h1\n{fb_seq}\n", "pairedMsa": f">A\n{fb_seq}\n>p1\n{fb_seq}\n", "templates": []}}]}),
        encoding="utf-8",
    )
    fb_atoms: list[dict] = []
    for r in (411, 415, 420, 549, 555, 560, 612, 616, 620):
        fb_atoms.append({"group": "ATOM", "chain": "A", "resnum": r, "comp": "ALA", "atom": "CA", "el": "C", "xyz": np.array([float(r), 2.0 * np.sin(r), 2.0 * np.cos(r)])})
    fb_cif = _write_mini_cif(tmp_path / "full_bare.cif", fb_atoms)

    wt_gal = cs.GAL3C_C173S_SEQ
    gal_json = tmp_path / "wt_gal3c_c173s_data.json"
    gal_json.write_text(
        json.dumps({"sequences": [{"protein": {"id": "B", "sequence": wt_gal, "unpairedMsa": f">q\n{wt_gal}\n" + "".join(f">h{k}\n{wt_gal}\n" for k in range(1, 7)), "pairedMsa": f">q\n{wt_gal}\n>p1\n{wt_gal}\n", "templates": [{"mmcif": "x"}]}}]}),
        encoding="utf-8",
    )

    seen_paired: list[tuple[str, str]] = []

    class _MockFull994Runner:
        def predict_json(self, payload, out_dir: Path, job_name: str):
            out_dir.mkdir(parents=True, exist_ok=True)
            for ent in payload["sequences"]:
                if "protein" in ent:
                    seen_paired.append((job_name, ent["protein"]["pairedMsa"]))
                    assert ent["protein"]["pairedMsa"] == "", f"Non-empty pairedMsa in {job_name}!"
                    assert ent["protein"]["templates"] == []
            is_7a = "_7a_ctl_" in job_name
            is_r5 = "_r5_ctl_" in job_name
            is_dual = "_full994_dual_" in job_name
            is_n624 = "_full994_n624_" in job_name
            atoms = list(fb_atoms)
            # Place 15 M2 atoms near Sushi4 (549) & 10 near Sushi5 (612) unless R5_ctl
            for k in range(1, 16):
                pt = (np.array([549.0, 2.0 * np.sin(549) + 3.2, 2.0 * np.cos(549)]) if not is_r5 else np.array([999.0, 999.0, 999.0])) + np.array([0.02 * k, 0.0, 0.0])
                atoms.append({"group": "ATOM", "chain": "B", "resnum": k, "comp": "SER", "atom": "CA", "el": "C", "xyz": pt})
            for k in range(16, 26):
                pt = (np.array([612.0, 2.0 * np.sin(612) + 3.2, 2.0 * np.cos(612)]) if not is_r5 else np.array([999.0, 999.0, 999.0])) + np.array([0.02 * k, 0.0, 0.0])
                atoms.append({"group": "ATOM", "chain": "B", "resnum": k, "comp": "SER", "atom": "CA", "el": "C", "xyz": pt})
            # Place 20 M1 atoms (res 100..119) near N624 sugar (chain O if dual else chain C) unless 7A_ctl
            for k in range(100, 120):
                pt = (np.array([750.0, 0.0, 0.0]) if not is_7a else np.array([950.0, 950.0, 950.0])) + np.array([0.02 * (k - 100), 0.0, 0.0])
                atoms.append({"group": "ATOM", "chain": "B", "resnum": k, "comp": "TRP", "atom": "CA", "el": "C", "xyz": pt})
            if is_dual:
                atoms.append({"group": "HETATM", "chain": "C", "resnum": 1, "comp": "GAL", "atom": "C1", "el": "C", "xyz": np.array([-200.0, 0.0, 0.0])})
                atoms.append({"group": "HETATM", "chain": "O", "resnum": 1, "comp": "GAL", "atom": "C1", "el": "C", "xyz": np.array([752.5, 0.0, 0.0])})
            elif is_n624:
                atoms.append({"group": "HETATM", "chain": "C", "resnum": 1, "comp": "GAL", "atom": "C1", "el": "C", "xyz": np.array([752.5, 0.0, 0.0])})
            cp = _write_mini_cif(out_dir / f"{job_name}_model.cif", atoms, block=job_name)
            n_ch = len(payload["sequences"])
            pm = [[0.0] * n_ch for _ in range(n_ch)]
            prot_ip = 0.08 if is_r5 else 0.72
            gly_ip = 0.04 if is_7a else 0.42
            pm[0][1] = pm[1][0] = prot_ip
            if is_dual and n_ch >= 26:
                for j in range(2, 14):
                    pm[1][j] = pm[j][1] = 0.02
                for j in range(14, 26):
                    pm[1][j] = pm[j][1] = gly_ip
            elif is_n624 and n_ch >= 14:
                for j in range(2, 14):
                    pm[1][j] = pm[j][1] = gly_ip
            sm = {"iptm": max(prot_ip, gly_ip), "ptm": 0.85, "chain_iptm": [prot_ip] * n_ch, "chain_pair_iptm": pm}
            cf = {
                "atom_chain_ids": [a["chain"] for a in atoms],
                "atom_plddts": [88.0] * len(atoms),
                "token_chain_ids": ["A"] * 9 + ["B"] * 45,
                "token_res_ids": [411, 415, 420, 549, 555, 560, 612, 616, 620] + list(range(1, 26)) + list(range(100, 120)),
                "pae": [[1.0 if i == j else 26.0 for j in range(54)] for i in range(54)],
            }
            (out_dir / f"{job_name}_summary_confidences.json").write_text(json.dumps(sm), encoding="utf-8")
            (out_dir / f"{job_name}_confidences.json").write_text(json.dumps(cf), encoding="utf-8")
            return cp, sm, cf

    run_dir = tmp_path / "run_probe"
    common = [
        "--run", str(run_dir),
        "--junction-de-tsv", str(de_p),
        "--closed-loop-tsv", str(cl_p),
        "--m2-ladder-tsv", str(lad_p),
        "--design-ids", "DEg3v2,L8",
        "--full-bare-cif", str(fb_cif),
        "--full-bare-json", str(fb_json),
        "--gal3c-msa-json", str(gal_json),
    ]
    assert prb.main(common + ["dry_check"]) == 0
    args_gpu = prb.build_parser().parse_args(common + ["stage_probe_gpu"])
    assert prb.cmd_stage_probe_gpu(args_gpu, runner=_MockFull994Runner()) == 0
    assert prb.main(common + ["stage_report"]) == 0

    rows = gb.read_tsv(run_dir / "fusion_full994_probe_summary.tsv")
    assert len(rows) == 4  # DEg3v2, L8, DEg3v2_7A_ctl, DEg3v2_R5_ctl
    assert len(seen_paired) == 4 * 3 * 2  # 4 constructs * 3 states * 2 protein chains, all pairedMsa==""
    rep = json.loads((run_dir / "fusion_full994_probe_report.json").read_text(encoding="utf-8"))
    assert rep["counts"]["candidates"] == 2 and rep["counts"]["controls"] == 2
    assert rep["counts"]["full994_dual_pass"] == 2

    p_sh = subprocess.run(["bash", "-n", str(SERVER_SH)], capture_output=True, text=True)
    assert p_sh.returncode == 0, p_sh.stderr
    p_priv = subprocess.run(
        [sys.executable, str(ARGON_AUDIT), "--check-privacy", str(DESIGN_DIR / "n624_wave10_fusion_full994_probe.py"), str(SERVER_SH)],
        capture_output=True, text=True,
    )
    assert p_priv.returncode == 0, f"privacy audit failed:\n{p_priv.stdout}\n{p_priv.stderr}"
