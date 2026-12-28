"""Unit tests for Wave 10 Dual-Evolved Heterobivalent Fusion Evaluation (`n624_wave10_dual_evolved_fusion.py`)."""
from __future__ import annotations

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
import n624_wave10_colab_scorer as cs  # noqa: E402
import n624_wave10_de_m1a as dem1a  # noqa: E402
import n624_wave10_dryrun as w10  # noqa: E402
import n624_wave10_dual_evolved_fusion as defus  # noqa: E402
import n624_wave10_m1_a as m1a  # noqa: E402
from af3_hall import predictor as hall_pred  # noqa: E402

ARGON_AUDIT = REPO_ROOT / "agents" / "argon-reviewer" / "tools" / "argon_audit.py"
SERVER_SH = REPO_ROOT / "scripts" / "server" / "run_n624_wave10_dual_evolved_fusion.sh"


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


def _make_synthetic_source_tsvs(tmp_path: Path) -> dict[str, Path]:
    wt = cs.GAL3C_C173S_SEQ
    c03_l = list(wt)
    for pos1, aa in ((52, "M"), (65, "A"), (71, "F"), (73, "D")):
        c03_l[pos1 - 1] = aa
    c03 = "".join(c03_l)
    c08_l = list(wt)
    for pos1, aa in ((52, "I"), (65, "Y"), (68, "F"), (73, "T")):
        c08_l[pos1 - 1] = aa
    c08 = "".join(c08_l)

    m2_r0 = "VTLTATASETSVTLSVTGLEDGKYELQFTNGDTFSASTTIEAKNGKAETTITGLQSGSTYTFELIKDGKVLATVTVTTL"
    m2_r1 = "VTLTATASETSVTLSVTGLEDGKYELQFTNGDTFSASTTIEAKNGKAETTITGLNSGSTYTFELIKDGKVLATVTVTTL"
    m2_r2 = "VTLTATASATSVTLSVTGLEDGKYELQFTNGDTFSASTTIEAKNGKAETTITGLNSGSTYTFELIKDGKVLATVTVTTL"
    m2_r5 = "VTLTATASKTSVTLSVTGLEDGKYELDFTNGKTAEDKATIEAKNGKAETTEDKLASGSTYTFELIKDGKVLATVTVTTL"
    m2_052 = "SVTITQSATRSGSTVTVSYSITSSSAIEAVAVEYGSEDSDWVTVDLSSTSSTGSITLTGLDTSATYTFRVVVKVNGEWYSSEDVTVS"

    p_m1 = tmp_path / "de_m1a_promoted.tsv"
    w10.write_lineage_tsv(p_m1, [
        {"design_id": "WT_LECTIN-Gal3C-C173S_WT_masked", "sequence": wt, "control_type": "wt_baseline"},
        {"design_id": "WT_LECTIN-Gal3C-DE_g08_c03", "sequence": c03, "control_type": ""},
        {"design_id": "WT_LECTIN-Gal3C-DE_g08_c08", "sequence": c08, "control_type": ""},
    ])
    p_lad = tmp_path / "m2_attenuation_ladder.tsv"
    w10.write_lineage_tsv(p_lad, [
        {"design_id": "099_R0", "ladder_rung": "R0_WT", "sequence": m2_r0},
        {"design_id": "099_R1", "ladder_rung": "R1_mild", "sequence": m2_r1},
        {"design_id": "099_R2", "ladder_rung": "R2_mid", "sequence": m2_r2},
        {"design_id": "099_R5", "ladder_rung": "R5_ctl", "sequence": m2_r5},
    ])
    p_bb2 = tmp_path / "m2_v3b_summary.tsv"
    w10.write_lineage_tsv(p_bb2, [
        {"design_id": "v3b_s4s5_052_sa_s10_1_K64A_S35G", "sequence": m2_052, "best_fusion_term": "C"},
    ])
    p_opt = tmp_path / "f1_optimal_linkers.tsv"
    w10.write_lineage_tsv(p_opt, [
        {
            "design_id": "WT_LECTIN-Gal3C__099_R2__DEg7v3",
            "linker_id": "L6_DE_65aa",
            "linker_seq": "DSASSS",
            "m2_evolved_seq": m2_r2[:-3] + "NTD",
            "m1_seq": "DIV" + wt[3:],
            "sequence": m2_r2[:-3] + "NTD" + "DSASSS" + "DIV" + wt[3:],
            "m2_start": 1, "m2_end": 79, "m1_start": 86, "m1_end": 223,
        }
    ])
    p_de = tmp_path / "junction_de_trace.tsv"
    w10.write_lineage_tsv(p_de, [
        {
            "design_id": "WT_LECTIN-Gal3C__099_R2__DEg4v1",
            "linker_id": "L6_DE_fc7c",
            "linker_seq": "GSASNG",
            "m2_evolved_seq": m2_r2[:-3] + "TND",
            "m1_seq": "DIV" + wt[3:],
            "sequence": m2_r2[:-3] + "TND" + "GSASNG" + "DIV" + wt[3:],
            "m2_start": 1, "m2_end": 79, "m1_start": 86, "m1_end": 223,
        }
    ])
    return {"de_m1a": p_m1, "m2_lad": p_lad, "m2_bb2": p_bb2, "f1_opt": p_opt, "f1_de": p_de}


def test_panel_assembly_hygiene_chimeric_msa_and_real_repo_tsvs(tmp_path: Path) -> None:
    """Verify 10+3 panel assembly, hygiene, chimeric MSA masking (pairedMsa==''), and real repo TSV dry_check."""
    paths = _make_synthetic_source_tsvs(tmp_path)
    panel = defus.build_dual_evolved_panel(
        de_m1a_tsv=paths["de_m1a"],
        m2_ladder_tsv=paths["m2_lad"],
        m2_bb2_tsv=paths["m2_bb2"],
        f1_opt_tsv=paths["f1_opt"],
        f1_de_tsv=paths["f1_de"],
    )
    cands = [c for c in panel if c["is_ctl"] == 0]
    ctls = [c for c in panel if c["is_ctl"] == 1]
    assert len(panel) == 13 and len(cands) == 10 and len(ctls) == 3
    assert {c["control_type"] for c in ctls} == {"arm_ablation_m1", "arm_ablation_m2", "double_null_ctl"}

    for c in panel:
        assert c["cys_cnt"] == 0 and c["sequon_cnt"] == 0 and c["pro_cnt"] == 9
        assert c["m2_pro_cnt"] == 0 and c["linker_pro_cnt"] == 0
        assert c["full994_n624_tokens"] <= 1536 and c["full994_dual_tokens"] <= 1536

    # Verify 052 preserves plain C-term 'TVS' (no 099 junction transfer) & 099_R2_DSASSS_c03 carries both NTD/DIV + g08_c03 muts
    by_tag = {c["short_tag"]: c for c in panel}
    assert by_tag["052_DSASSS_c03"]["m2_seq"].endswith("TVS")
    assert by_tag["052_GSASNG_c03"]["m2_seq"].endswith("TVS")
    c03_fus = by_tag["099R2_DSASSS_c03"]
    assert c03_fus["m2_seq"].endswith("NTD") and c03_fus["m1_seq"].startswith("DIV")
    assert c03_fus["m1_seq"][51] == "M" and c03_fus["m1_seq"][64] == "A" and c03_fus["m1_seq"][70] == "F" and c03_fus["m1_seq"][72] == "D"

    # Chimeric MSA builder: pairedMsa=='', templates==[], masks BOTH DE outer-groove AND ±3 aa junction cols + preserves lowercase insertions
    wt = cs.GAL3C_C173S_SEQ
    hom_ins = "ab" + wt[:45] + "xyz" + wt[45:80] + "q" + wt[80:] + "mn"
    gal_payload = {
        "sequences": [{
            "protein": {
                "id": "B", "sequence": wt,
                "unpairedMsa": f">query\n{wt}\n" + "".join(f">h{k}\n{hom_ins}\n" for k in range(1, 7)),
                "pairedMsa": f">query\n{wt}\n>p1\n{hom_ins}\n",
                "templates": [{"mmcif": "strip_me"}],
            }
        }]
    }
    unp, par, tpl = defus.build_dual_evolved_chimeric_msa(
        gal_payload,
        full_fusion_seq=c03_fus["sequence"],
        m1_start_1based=c03_fus["m1_start"],
        m1_end_1based=c03_fus["m1_end"],
        is_gal3c_7a_ctl=False,
    )
    assert par == "" and tpl == []
    recs = hall_pred.parse_a3m(unp)
    assert len(recs) == 7 and recs[0][1] == c03_fus["sequence"]
    m1_s0, m1_e0 = c03_fus["m1_start"] - 1, c03_fus["m1_end"]
    for _, hrow in recs[1:]:
        assert [ch for ch in hrow if ch.islower()] == list("abxyzqmn")
        mcols = [ch for ch in hrow if not ch.islower()]
        assert len(mcols) == len(c03_fus["sequence"])
        assert all(ch == "-" for ch in mcols[:m1_s0])
        m1_cols = mcols[m1_s0:m1_e0]
        # Masked: idx0=0 (L1D junction) + idx0 in {51,64,70,72} (g08_c03 muts)
        for p0 in (0, 51, 64, 70, 72):
            assert m1_cols[p0] == "-"
        assert m1_cols[44] == wt[44]  # canonical pocket unmasked for non-7A

    # 7A_ctl masks 7 canonical pocket residues too
    ctl_7a = by_tag["ctl_m1_dead"]
    unp7, par7, tpl7 = defus.build_dual_evolved_chimeric_msa(
        gal_payload,
        full_fusion_seq=ctl_7a["sequence"],
        m1_start_1based=ctl_7a["m1_start"],
        m1_end_1based=ctl_7a["m1_end"],
        is_gal3c_7a_ctl=True,
    )
    assert par7 == "" and tpl7 == []
    m1_7cols = [ch for ch in hall_pred.parse_a3m(unp7)[1][1] if not ch.islower()][ctl_7a["m1_start"] - 1 : ctl_7a["m1_end"]]
    for p0 in dem1a.GAL3C_CANONICAL_7_POCKET_IDX0:
        assert m1_7cols[p0] == "-"

    # Phase 2 selection guarantees both best 099 and best 052 + ctl_m1_dead + ctl_m2_dead
    mock_rows = [
        {"design_id": c["design_id"], "parent_backbone_id": c["parent_backbone_id"], "is_ctl": c["is_ctl"], "control_type": c["control_type"], "dual_engagement_ok": 1 if c["parent_backbone_id"] == "v3b_s4s5_099" and c["is_ctl"] == 0 else 0, "full_bare_clash_3A": 0, "apo_noncollapse_ok": 1, "dual_iptm": 0.65, "prim_n624_m1_glyco_ipTM": 0.70}
        for c in panel
    ]
    p2_sel = defus.select_phase2_full994_subset(mock_rows, max_cands=4)
    assert len(p2_sel) == 6
    assert any("052_K64A_S35G" in did for did in p2_sel)
    assert any("099_" in did and "ctl" not in did for did in p2_sel)
    assert "WT_LECTIN-Gal3C-7A__099_R2__DSASSS_ctl_m1_dead" in p2_sel
    assert "WT_LECTIN-Gal3C-DEg08c03__099_R5__DSASSS_ctl_m2_dead" in p2_sel

    # Verify dry_check succeeds on REAL repo TSVs if staged locally
    if all(Path(p).exists() for p in (defus.DEFAULT_DE_M1A_TSV, defus.DEFAULT_M2_LADDER_TSV, defus.DEFAULT_M2_BB2_TSV, defus.DEFAULT_F1_OPT_TSV, defus.DEFAULT_F1_DE_TSV)):
        assert defus.main(["dry_check"]) == 0


def test_e2e_mocked_two_phase_single_runner_report_bash_and_privacy(tmp_path: Path) -> None:
    """Exercise full two-phase mocked GPU eval (peak_live_runners==1, pairedMsa==''), stage_report, bash -n, and privacy."""
    paths = _make_synthetic_source_tsvs(tmp_path)

    # Synthetic 994-aa Factor C with exact Cys counts for 411..726 (6 CTLD + 8 S4S5)
    rng = np.random.default_rng(17)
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

    wt_gal = cs.GAL3C_C173S_SEQ
    gal_json = tmp_path / "wt_gal3c_c173s_data.json"
    gal_json.write_text(
        json.dumps({"sequences": [{"protein": {"id": "B", "sequence": wt_gal, "unpairedMsa": f">q\n{wt_gal}\n" + "".join(f">h{k}\n{wt_gal}\n" for k in range(1, 7)), "pairedMsa": f">q\n{wt_gal}\n>p1\n{wt_gal}\n", "templates": [{"mmcif": "x"}]}}]}),
        encoding="utf-8",
    )

    tracker = {"live": 0, "peak": 0, "buckets": [], "calls": 0}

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
            tracker["calls"] += 1
            out_dir.mkdir(parents=True, exist_ok=True)
            for ent in payload["sequences"]:
                if "protein" in ent:
                    assert ent["protein"]["pairedMsa"] == "", f"pairedMsa leaked in {job_name}"
                    assert ent["protein"]["templates"] == []
            seqs = payload["sequences"]
            is_apo = len(seqs) == 1
            is_hd = "_homodimer_" in job_name
            is_m1_dead = "_ctl_m1_dead" in job_name or "_ctl_double_null" in job_name
            is_m2_dead = "_ctl_m2_dead" in job_name or "_ctl_double_null" in job_name
            is_dual = "_dual_s" in job_name
            is_n523_only = "_n523_only_" in job_name
            is_full994 = "_full994_" in job_name

            b_seq = seqs[0]["protein"]["sequence"] if is_apo else seqs[1]["protein"]["sequence"]
            atoms: list[dict] = []
            if not is_apo and not is_hd:
                t_seq = seqs[0]["protein"]["sequence"]
                fb_s = 1 if len(t_seq) == 994 else (411 if len(t_seq) == 316 else 549)
                for rl in range(1, len(t_seq) + 1):
                    atoms.append({"group": "ATOM", "chain": "A", "resnum": rl, "comp": w10.AA1_TO_3[fb_seq[fb_s + rl - 2]], "atom": "CA", "el": "C", "xyz": fb_xyz[fb_s + rl - 1]})

            # M2 atoms (1..79) near Sushi4 (560) & Sushi5 (620); M1 atoms (86..223) near distal N624 sugar (far from protein)
            n624_pt = np.array([2500.0, 90.0, 0.0])
            for i in range(1, len(b_seq) + 1):
                if i <= 15:
                    pt = (fb_xyz[560] + np.array([0.05 * i, 3.3, 0.0])) if not is_m2_dead else np.array([5000.0 + i, 5000.0, 0.0])
                elif i <= 25:
                    pt = (fb_xyz[620] + np.array([0.05 * i, 3.3, 0.0])) if not is_m2_dead else np.array([5000.0 + i, 5000.0, 0.0])
                elif i >= 100 and i < 120:
                    pt = (n624_pt + np.array([0.05 * (i - 100), 3.0, 0.0])) if not is_m1_dead else np.array([6000.0 + i, 6000.0, 0.0])
                else:
                    pt = np.array([2600.0 + (i % 10) * 1.5, 110.0 + (i // 10) * 1.5, 10.0])
                atoms.append({"group": "ATOM", "chain": "B", "resnum": i, "comp": "SER", "atom": "CA", "el": "C", "xyz": pt})

            ligs = [e["ligand"]["id"] for e in seqs if "ligand" in e]
            for idx_g, cid in enumerate(ligs):
                if is_n523_only or (is_dual and idx_g < 12):
                    g_xyz = np.array([-500.0, -500.0, 0.0])
                else:
                    g_xyz = n624_pt
                atoms.append({"group": "HETATM", "chain": cid, "resnum": 1, "comp": "GAL", "atom": "C1", "el": "C", "xyz": g_xyz})

            cp = _write_mini_cif(out_dir / f"{job_name}_model.cif", atoms, block=job_name)
            n_ch = len(seqs)
            pm = [[0.0] * n_ch for _ in range(n_ch)]
            if is_hd:
                sm = {"iptm": 0.12, "ptm": 0.88}
            elif is_apo:
                sm = {"iptm": 0.0, "ptm": 0.90}
            else:
                prot_ip = 0.09 if is_m2_dead else (0.55 if is_full994 else 0.72)
                gly_ip = 0.04 if is_m1_dead else (0.42 if is_full994 else 0.68)
                pm[0][1] = pm[1][0] = prot_ip
                if is_dual and n_ch >= 26:
                    for j in range(14, 26):
                        pm[1][j] = pm[j][1] = gly_ip
                elif len(ligs) == 12 and not is_n523_only and n_ch >= 14:
                    for j in range(2, 14):
                        pm[1][j] = pm[j][1] = gly_ip
                sm = {"iptm": max(prot_ip, gly_ip) if ligs else prot_ip * 0.5, "ptm": 0.86, "chain_iptm": [prot_ip] * n_ch, "chain_pair_iptm": pm}
            cf = {
                "atom_chain_ids": [a["chain"] for a in atoms],
                "atom_plddts": [88.0] * len(atoms),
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

    run_dir = tmp_path / "run_dual_evolved"
    args = SimpleNamespace(
        run=str(run_dir),
        de_m1a_tsv=str(paths["de_m1a"]),
        m2_ladder_tsv=str(paths["m2_lad"]),
        m2_bb2_tsv=str(paths["m2_bb2"]),
        f1_opt_tsv=str(paths["f1_opt"]),
        f1_de_tsv=str(paths["f1_de"]),
        full_bare_cif=str(fb_cif),
        full_bare_json=str(fb_json),
        gal3c_msa_json=str(gal_json),
        jax_cache_dir=str(tmp_path / "jax_cache"),
        top_3seed=2,
        top_full994=4,
    )
    with patch.object(hall_pred, "AF3HotRunner", _MockRunner), patch.object(
        m1a, "_release_af3_runner", side_effect=_track_rel
    ), patch.object(defus.hall_score, "compute_glyco_stereo_ok", return_value=1):
        assert defus.cmd_stage_eval_gpu(args) == 0
        assert defus.cmd_stage_report(args) == 0

    assert tracker["peak"] == 1 and tracker["live"] == 0
    assert tracker["buckets"] == [defus.PHASE1_BUCKETS, defus.PHASE2_BUCKETS]
    rows = gb.read_tsv(run_dir / "dual_evolved_fusion_summary.tsv")
    assert len(rows) == 13
    rep = json.loads((run_dir / "dual_evolved_fusion_report.json").read_text(encoding="utf-8"))
    assert rep["counts"]["candidates"] == 10 and rep["counts"]["controls"] == 3
    assert rep["counts"]["full994_evaluated_cands"] == 4
    assert rep["counts"]["full994_pass"] == 4

    p_sh = subprocess.run(["bash", "-n", str(SERVER_SH)], capture_output=True, text=True)
    assert p_sh.returncode == 0, p_sh.stderr
    p_priv = subprocess.run(
        [sys.executable, str(ARGON_AUDIT), "--check-privacy", str(DESIGN_DIR / "n624_wave10_dual_evolved_fusion.py"), str(SERVER_SH)],
        capture_output=True, text=True,
    )
    assert p_priv.returncode == 0, f"privacy audit failed:\n{p_priv.stdout}\n{p_priv.stderr}"
