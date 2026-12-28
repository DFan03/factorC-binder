"""Unit tests for Wave 10 G01 Freeze-Validation (`n624_wave10_g01_freeze_val.py`)."""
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
import n624_wave10_dryrun as w10  # noqa: E402
import n624_wave10_dual_evolved_fusion as defus  # noqa: E402
import n624_wave10_g01_freeze_val as fv  # noqa: E402
import n624_wave10_m1_a as m1a  # noqa: E402
from af3_hall import predictor as hall_pred  # noqa: E402

ARGON_AUDIT = REPO_ROOT / "agents" / "argon-reviewer" / "tools" / "argon_audit.py"
SERVER_SH = REPO_ROOT / "scripts" / "server" / "run_n624_wave10_g01_freeze_val.sh"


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
    m1_7a = m1a.GAL3C_C173S_7A_SEQ

    m2_099_r1 = "VTLTATASETSVTLSVTGLEDGKYELQFTNGDTFSASTTIEAKNGKAETTITGLNSGSTYTFELIKDGKVLATVTVTTL"
    m2_099_r2 = "VTLTATASATSVTLSVTGLEDGKYELQFTNGDTFSASTTIEAKNGKAETTITGLNSGSTYTFELIKDGKVLATVTVTTL"
    m2_099_r5 = "VTLTATASKTSVTLSVTGLEDGKYELDFTNGKTAEDKATIEAKNGKAETTEDKLASGSTYTFELIKDGKVLATVTVTTL"
    m2_052_r2 = "AVTITQSATRSGSTVTVSYSITSSSAIEAVAVEYGSEDNDWVTVDLSSTSSTGSITLTGLDTSATYTFRVVVKVNGEWYSSEDVTVS"
    m2_052_r5 = "EVTITQSATRSGSTVTVSYSITSSSAIEAVAVEYGSKDKKWVEVDLSSTSSTGSITLTGLDTSATYTFEVVVKVNKKEDKSEKVTVS"

    def _base_rec(did, st, bb, rung, m1v, m2v, lid, lseq, seq, m2e, is_ctl=0, ctype="", is_7a=0, ov=0.44, bare=0.16):
        lnk_s, lnk_e = m2e + 1, m2e + len(lseq)
        m1_s, m1_e = lnk_e + 1, len(seq)
        return {
            "design_id": did, "short_tag": st, "parent_backbone_id": bb,
            "parent_wt_id": f"{bb}_{rung}__{m1v}", "ladder_rung": rung,
            "m1_variant": m1v, "m2_variant": f"{bb}_{rung}",
            "linker_id": lid, "linker_seq": lseq, "linker_len": len(lseq),
            "topology": "M2-Linker-M1", "best_fusion_term": "C",
            "sequence": seq, "m2_start": 1, "m2_end": m2e,
            "linker_start": lnk_s, "linker_end": lnk_e, "m1_start": m1_s, "m1_end": m1_e,
            "is_ctl": is_ctl, "control_type": ctype, "is_gal3c_7a_ctl": is_7a,
            "apo_intra_domain_contacts": 2, "apo_noncollapse_ok": 1,
            "apo_pLDDT": 88.5, "apo_m1_pLDDT": 90.0, "apo_m2_pLDDT": 86.0, "homodimer_ipTM": 0.10,
            "full994_m2_s4": 40, "full994_m2_s5c": 30, "full994_m2_ctld": 0,
            "full994_m1_n624": 42, "full994_clash_22A": 0, "full994_ctld_hinge_rmsd": 7.5,
            "full994_n624_prot_ipTM": 0.41, "full994_n624_glyco_ipTM": 0.44,
            "full994_n624_overall_ipTM": ov, "full994_bare_overall_ipTM": bare,
            "full994_bare_prot_ipTM": bare, "full994_and_gate_delta": round(ov - bare, 4),
            "full994_n624_cif": "/fake/s1_n624.cif", "full994_bare_cif": "/fake/s1_bare.cif",
        }

    p_fp = tmp_path / "final_full994_panel_summary.tsv"
    w10.write_lineage_tsv(p_fp, [
        _base_rec("WT_LECTIN-Gal3C-WT__099_R2__DEg4v1", "099_R2_DEg4v1_WT", "v3b_s4s5_099", "R2_mid", "WT_Gal3C", "099", "L6_DE_fc7c", "GSASNG", m2_099_r2[:-3] + "TND" + "GSASNG" + "DIV" + wt[3:], 79, ov=0.46, bare=0.15),
        _base_rec("WT_LECTIN-Gal3C-WT__099_R2__DEg3v6", "099_R2_DEg3v6_WT", "v3b_s4s5_099", "R2_mid", "WT_Gal3C", "099", "L6_DE_34a4", "GSNSGG", m2_099_r2[:-3] + "TND" + "GSNSGG" + "DIV" + wt[3:], 79, ov=0.39, bare=0.15),
        _base_rec("WT_LECTIN-Gal3C-DEg08c03__052_R2__DSASSS", "052_R2_DSASSS_c03", "v3b_s4s5_052", "R2_mid", "g08_c03", "052", "L6_DE_65aa", "DSASSS", m2_052_r2 + "DSASSS" + c03, 87, ov=0.48, bare=0.35),
        _base_rec("WT_LECTIN-Gal3C-7A__099_R5__GSASNG_ctl_double_null", "ctl_099_double_null", "v3b_s4s5_099", "R5_ctl", "Gal3C_7A", "099", "L6_DE_fc7c", "GSASNG", m2_099_r5 + "GSASNG" + "DIV" + m1_7a[3:], 79, is_ctl=1, ctype="double_null_ctl", is_7a=1),
        _base_rec("WT_LECTIN-Gal3C-7A__052_R5__DSASSS_ctl_double_null", "ctl_052_double_null", "v3b_s4s5_052", "R5_ctl", "Gal3C_7A", "052", "L6_DE_65aa", "DSASSS", m2_052_r5 + "DSASSS" + m1_7a, 87, is_ctl=1, ctype="double_null_ctl", is_7a=1),
    ])

    p_wp = tmp_path / "wetlab_polish_summary.tsv"
    w10.write_lineage_tsv(p_wp, [
        _base_rec("WT_LECTIN-Gal3C-WT__099_R1__DEg4v1", "099_R1_DEg4v1_WT", "v3b_s4s5_099", "R1_mild", "WT_Gal3C", "099", "L6_DE_fc7c", "GSASNG", m2_099_r1[:-3] + "TND" + "GSASNG" + "DIV" + wt[3:], 79, ov=0.39, bare=0.14),
        _base_rec("WT_LECTIN-Gal3C-DEg08c08__099_R1__DEg4v1", "099_R1_DEg4v1_c08", "v3b_s4s5_099", "R1_mild", "g08_c08", "099", "L6_DE_fc7c", "GSASNG", m2_099_r1[:-3] + "TND" + "GSASNG" + "DIV" + c08[3:], 79, ov=0.38, bare=0.20),
        _base_rec("WT_LECTIN-Gal3C-WT__052_R2__DSASSS", "052_R2_DSASSS_WT", "v3b_s4s5_052", "R2_mid", "WT_Gal3C", "052", "L6_DE_65aa", "DSASSS", m2_052_r2 + "DSASSS" + wt, 87, ov=0.47, bare=0.36),
    ])

    rng = np.random.default_rng(71)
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

    hom_ins = "ab" + wt[:45] + "xyz" + wt[45:] + "mn"
    gal_json = tmp_path / "wt_gal3c_c173s_data.json"
    gal_json.write_text(
        json.dumps({"sequences": [{"protein": {"id": "B", "sequence": wt, "unpairedMsa": f">q\n{wt}\n" + "".join(f">h{k}\n{hom_ins}\n" for k in range(1, 7)), "pairedMsa": f">q\n{wt}\n>p1\n{hom_ins}\n", "templates": [{"mmcif": "strip"}]}}]}),
        encoding="utf-8",
    )

    return {
        "final_panel": p_fp,
        "wetlab_polish": p_wp,
        "fb_cif": fb_cif,
        "fb_json": fb_json,
        "fb_seq": fb_seq,
        "fb_xyz": fb_xyz,
        "gal_json": gal_json,
    }


def test_panel_assembly_selection_msa_padding_and_real_repo_dry_check(tmp_path: Path) -> None:
    """Verify Part 1 (3) + Part 2 (14), right-padded A3M, tag selection, holo gate, & real-repo dry_check."""
    inp = _make_synthetic_inputs(tmp_path)
    part1, part2 = fv.load_freeze_val_panels(
        final_panel_tsv=inp["final_panel"], wetlab_polish_tsv=inp["wetlab_polish"]
    )
    assert len(part1) == 3
    assert len(part2) == 14
    p2_cands = [c for c in part2 if c["is_ctl"] == 0]
    p2_ctls = [c for c in part2 if c["is_ctl"] == 1]
    assert len(p2_cands) == 12 and len(p2_ctls) == 2
    assert {c["short_tag"] for c in p2_ctls} == {"ctl_099_double_null_C_H6", "ctl_052_double_null_C_H6"}
    assert max(c["full994_n624_tokens"] for c in part2) == 1380 <= 1536

    # Right-padded chimeric MSA check on 052_R2_DSASSS_c03_C_GSGH6 (+9 right gap pad, pairedMsa=="")
    c_gsg = next(c for c in part2 if c["short_tag"] == "052_R2_DSASSS_c03_C_GSGH6")
    unp, par, tpl = defus.build_dual_evolved_chimeric_msa(
        inp["gal_json"],
        full_fusion_seq=c_gsg["sequence"],
        m1_start_1based=c_gsg["m1_start"],
        m1_end_1based=c_gsg["m1_end"],
        is_gal3c_7a_ctl=False,
    )
    assert par == "" and tpl == []
    recs = hall_pred.parse_a3m(unp)
    assert recs[0][1] == c_gsg["sequence"]
    mcols = [ch for ch in recs[1][1] if not ch.islower()]
    assert len(mcols) == len(c_gsg["sequence"]) and "".join(mcols[-9:]) == "-" * 9

    # Selection picks exactly 1 best tag per 6 parents + 2 controls = 8
    mock_p2 = []
    for c in part2:
        is_h6 = c["tag_name"] == "C_H6"
        mock_p2.append({
            **c,
            "apo_3seed_pass_count": 3 if is_h6 else 1,
            "apo_intra_median": 2.0 if is_h6 else 25.0,
            "apo_tag_contacts_c45": 0.0 if is_h6 else 15.0,
        })
    sel8 = fv.select_best_tag_per_champion(mock_p2)
    assert len(sel8) == 8
    assert all(did.endswith("_C_H6") for did in sel8)

    # Gate edge cases
    good_h6 = {
        **c_gsg,
        "full994_clash_22A": 0, "full994_m2_s4": 40, "full994_m2_s5c": 22,
        "full994_m2_ctld": 0, "full994_m1_n624": 38,
        "full994_n624_glyco_ipTM": 0.44, "full994_n624_overall_ipTM": 0.46,
        "full994_and_gate_delta": 0.14, "homodimer_ipTM": 0.12,
    }
    assert fv.evaluate_his6_holo_ok(good_h6) == 1
    assert fv.evaluate_his6_holo_ok({**good_h6, "full994_m2_ctld": 1}) == 0
    assert fv.evaluate_his6_holo_ok({**good_h6, "homodimer_ipTM": 0.25}) == 0
    assert fv.evaluate_his6_holo_ok({**good_h6, "full994_and_gate_delta": 0.09}) == 0
    assert fv.evaluate_his6_holo_ok({**good_h6, "is_ctl": 1}) == 0

    # Real repo TSV dry_check
    if Path(fv.DEFAULT_FINAL_PANEL_TSV).exists() and Path(fv.DEFAULT_WETLAB_POLISH_TSV).exists():
        assert fv.main(["dry_check"]) == 0


def test_e2e_mocked_two_subphase_single_runner_argon_bash_and_privacy(tmp_path: Path) -> None:
    """Exercise full mocked GPU eval (peak==1, pairedMsa=='', P1->P2, Part1 3seed, Part2 His6 + n523) + Argon ACCEPTED + bash -n + privacy."""
    inp = _make_synthetic_inputs(tmp_path)
    run_dir = tmp_path / "run_g01_freeze_val"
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
            is_ctl = "_ctl_double_null" in job_name
            is_n523_only = "_full994_n523_only_" in job_name
            is_bare = "_full994_bare_" in job_name

            b_seq = seqs[0]["protein"]["sequence"] if is_apo else seqs[1]["protein"]["sequence"]
            atoms: list[dict] = []
            if not is_apo and not is_hd:
                t_seq = seqs[0]["protein"]["sequence"]
                for rl in range(1, len(t_seq) + 1):
                    atoms.append({"group": "ATOM", "chain": "A", "resnum": rl, "comp": w10.AA1_TO_3[fb_seq[rl - 1]], "atom": "CA", "el": "C", "xyz": fb_xyz[rl]})

            n624_pt = np.array([2500.0, 90.0, 0.0])
            for i in range(1, len(b_seq) + 1):
                if i <= 18:
                    pt = (fb_xyz[560] + np.array([0.05 * i, 3.3, 0.0])) if not is_ctl else np.array([5000.0 + i, 5000.0, 0.0])
                elif i <= 32:
                    pt = (fb_xyz[620] + np.array([0.05 * i, 3.3, 0.0])) if not is_ctl else np.array([5000.0 + i, 5000.0, 0.0])
                elif 100 <= i < 125:
                    pt = (n624_pt + np.array([0.05 * (i - 100), 3.0, 0.0])) if (not is_ctl and not is_n523_only) else np.array([6000.0 + i, 6000.0, 0.0])
                elif i <= 78:
                    pt = np.array([2000.0 + (i % 10) * 1.5, 110.0 + (i // 10) * 1.5, 10.0])
                elif i <= 87:
                    pt = np.array([2300.0 + (i % 10) * 1.5, 110.0 + (i // 10) * 1.5, 10.0])
                else:
                    pt = np.array([2600.0 + (i % 10) * 1.5, 110.0 + (i // 10) * 1.5, 10.0])
                atoms.append({"group": "ATOM", "chain": "B", "resnum": i, "comp": "SER", "atom": "CA", "el": "C", "xyz": pt})

            ligs = [e["ligand"]["id"] for e in seqs if "ligand" in e]
            for cid in ligs:
                g_xyz = np.array([-500.0, -500.0, 0.0]) if is_n523_only else n624_pt
                atoms.append({"group": "HETATM", "chain": cid, "resnum": 1, "comp": "GAL", "atom": "C1", "el": "C", "xyz": g_xyz})

            cp = _write_mini_cif(out_dir / f"{job_name}_model.cif", atoms, block=job_name)
            n_ch = len(seqs)
            pm = [[0.0] * n_ch for _ in range(n_ch)]
            if is_hd:
                sm = {"iptm": 0.10, "ptm": 0.88}
            elif is_apo:
                sm = {"iptm": 0.0, "ptm": 0.90}
            else:
                prot_ip = 0.12 if is_ctl else 0.43
                gly_ip = 0.04 if (is_ctl or is_n523_only) else 0.45
                pm[0][1] = pm[1][0] = prot_ip
                if len(ligs) == 12 and n_ch >= 14:
                    for j in range(2, 14):
                        pm[1][j] = pm[j][1] = gly_ip
                ov = 0.14 if is_ctl else (0.21 if is_bare else (0.22 if is_n523_only else 0.46))
                sm = {"iptm": ov, "ptm": 0.86, "chain_iptm": [prot_ip] * n_ch, "chain_pair_iptm": pm}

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

    args = SimpleNamespace(
        run=str(run_dir),
        final_panel_tsv=str(inp["final_panel"]),
        wetlab_polish_tsv=str(inp["wetlab_polish"]),
        full_bare_cif=str(inp["fb_cif"]),
        full_bare_json=str(inp["fb_json"]),
        gal3c_msa_json=str(inp["gal_json"]),
        jax_cache_dir=str(tmp_path / "jax_cache"),
        top_n523=2,
    )
    with patch.object(hall_pred, "AF3HotRunner", _MockRunner), patch.object(
        m1a, "_release_af3_runner", side_effect=_track_rel
    ):
        assert fv.cmd_stage_freeze_val_gpu(args) == 0
        assert fv.cmd_stage_report(args) == 0

    assert tracker["peak"] == 1 and tracker["live"] == 0
    assert tracker["buckets"] == [fv.SUBPHASE_P1_BUCKETS, fv.SUBPHASE_P2_BUCKETS]

    rep = json.loads((run_dir / "g01_freeze_val_report.json").read_text(encoding="utf-8"))
    assert rep["counts"]["part1_total"] == 3
    assert rep["counts"]["part1_full994_pass"] == 3
    assert rep["counts"]["part1_3seed_2plus"] == 3
    assert rep["counts"]["part2_total"] == 14
    assert rep["counts"]["part2_candidates"] == 12 and rep["counts"]["part2_controls"] == 2
    assert rep["counts"]["part2_holo_evaluated"] == 6
    assert rep["counts"]["part2_his6_holo_ok"] == 6
    assert rep["counts"]["part2_his6_full_pass"] == 6
    assert rep["counts"]["part2_n523_evaluated"] == 2

    p1_tsv = run_dir / "g01_freeze_part1_3seed.tsv"
    p2_tsv = run_dir / "g01_freeze_his6_summary.tsv"
    for tsv_p, min_pass in ((p1_tsv, "1"), (p2_tsv, "0"), (p2_tsv, "1")):
        p_aud = subprocess.run(
            [
                sys.executable, str(ARGON_AUDIT),
                "--check-sequences", str(tsv_p), "--name-col", "design_id", "--forbid-sequon", "--allow-wt-lectin-pro",
                "--check-metrics", str(tsv_p),
                "--check-round", str(tsv_p), "--profile", "linked_fusion", "--min-pass-count", min_pass, "--json",
            ],
            capture_output=True, text=True,
        )
        assert p_aud.returncode == 0, f"Argon audit failed on {tsv_p.name}:\n{p_aud.stdout}\n{p_aud.stderr}"

    p_sh = subprocess.run(["bash", "-n", str(SERVER_SH)], capture_output=True, text=True)
    assert p_sh.returncode == 0, p_sh.stderr
    p_priv = subprocess.run(
        [sys.executable, str(ARGON_AUDIT), "--check-privacy", str(DESIGN_DIR / "n624_wave10_g01_freeze_val.py"), str(SERVER_SH)],
        capture_output=True, text=True,
    )
    assert p_priv.returncode == 0, f"privacy audit failed:\n{p_priv.stdout}\n{p_priv.stderr}"
