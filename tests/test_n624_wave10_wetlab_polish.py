"""Unit tests for Wave 10 Wet-Lab Polish (`n624_wave10_wetlab_polish.py`)."""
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
import n624_wave10_m1_a as m1a  # noqa: E402
import n624_wave10_wetlab_polish as wp  # noqa: E402
from af3_hall import predictor as hall_pred  # noqa: E402

ARGON_AUDIT = REPO_ROOT / "agents" / "argon-reviewer" / "tools" / "argon_audit.py"
SERVER_SH = REPO_ROOT / "scripts" / "server" / "run_n624_wave10_wetlab_polish.sh"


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

    m2_099_r1 = "VTLTATASETSVTLSVTGLEDGKYELQFTNGDTFSASTTIEAKNGKAETTITGLNSGSTYTFELIKDGKVLATVTVTTL"
    m2_099_r2 = "VTLTATASATSVTLSVTGLEDGKYELQFTNGDTFSASTTIEAKNGKAETTITGLNSGSTYTFELIKDGKVLATVTVTTL"
    m2_099_r5 = "VTLTATASKTSVTLSVTGLEDGKYELDFTNGKTAEDKATIEAKNGKAETTEDKLASGSTYTFELIKDGKVLATVTVTTL"
    m2_052_r0 = "SVTITQSATRSGSTVTVSYSITSSSAIEAVAVEYGSEDSDWVTVDLSSTSSTGSITLTGLDTSATYTFRVVVKVNGEWYSSEDVTVS"
    m2_052_r2 = "AVTITQSATRSGSTVTVSYSITSSSAIEAVAVEYGSEDNDWVTVDLSSTSSTGSITLTGLDTSATYTFRVVVKVNGEWYSSEDVTVS"

    p_m1 = tmp_path / "de_m1a_promoted.tsv"
    w10.write_lineage_tsv(p_m1, [
        {"design_id": "WT_LECTIN-Gal3C-C173S_WT_masked", "sequence": wt},
        {"design_id": "WT_LECTIN-Gal3C-DE_g08_c03", "sequence": c03},
        {"design_id": "WT_LECTIN-Gal3C-DE_g08_c08", "sequence": c08},
    ])
    p_099 = tmp_path / "m2_099_ladder.tsv"
    w10.write_lineage_tsv(p_099, [
        {"design_id": "099_R1", "ladder_rung": "R1_mild", "sequence": m2_099_r1},
        {"design_id": "099_R2", "ladder_rung": "R2_mid", "sequence": m2_099_r2},
        {"design_id": "099_R5", "ladder_rung": "R5_ctl", "sequence": m2_099_r5},
    ])
    p_052 = tmp_path / "m2_052_ladder.tsv"
    w10.write_lineage_tsv(p_052, [
        {"design_id": "052_R0", "ladder_rung": "R0_WT", "sequence": m2_052_r0},
        {"design_id": "052_R2", "ladder_rung": "R2_mid", "sequence": m2_052_r2},
    ])
    p_fp = tmp_path / "final_full994_panel_summary.tsv"
    w10.write_lineage_tsv(p_fp, [
        {
            "design_id": "WT_LECTIN-Gal3C-WT__099_R2__DEg4v1",
            "short_tag": "099_R2_DEg4v1_WT",
            "parent_backbone_id": "v3b_s4s5_099",
            "parent_wt_id": "v3b_s4s5_099_R2_mid__WT_Gal3C",
            "ladder_rung": "R2_mid",
            "m1_variant": "WT_Gal3C",
            "m2_variant": "v3b_s4s5_099_R2_mid",
            "linker_id": "L6_DE_fc7c",
            "linker_seq": "GSASNG",
            "linker_len": 6,
            "topology": "M2-Linker-M1",
            "best_fusion_term": "C",
            "m2_start": 1, "m2_end": 79, "linker_start": 80, "linker_end": 85, "m1_start": 86, "m1_end": 223,
            "sequence": m2_099_r2[:-3] + "TND" + "GSASNG" + "DIV" + wt[3:],
            "full994_n624_overall_ipTM": 0.46,
            "full994_n624_glyco_ipTM": 0.48,
            "full994_m1_n624": 43,
            "full994_bare_overall_ipTM": 0.15,
        },
        {
            "design_id": "WT_LECTIN-Gal3C-WT__099_R2__DEg3v6",
            "short_tag": "099_R2_DEg3v6_WT",
            "parent_backbone_id": "v3b_s4s5_099",
            "parent_wt_id": "v3b_s4s5_099_R2_mid__WT_Gal3C",
            "ladder_rung": "R2_mid",
            "m1_variant": "WT_Gal3C",
            "m2_variant": "v3b_s4s5_099_R2_mid",
            "linker_id": "L6_DE_34a4",
            "linker_seq": "GSNSGG",
            "linker_len": 6,
            "topology": "M2-Linker-M1",
            "best_fusion_term": "C",
            "m2_start": 1, "m2_end": 79, "linker_start": 80, "linker_end": 85, "m1_start": 86, "m1_end": 223,
            "sequence": m2_099_r2[:-3] + "TND" + "GSNSGG" + "DIV" + wt[3:],
            "full994_n624_overall_ipTM": 0.39,
            "full994_n624_glyco_ipTM": 0.49,
            "full994_m1_n624": 46,
            "full994_bare_overall_ipTM": 0.15,
        },
        {
            "design_id": "WT_LECTIN-Gal3C-DEg08c03__052_R2__DSASSS",
            "short_tag": "052_R2_DSASSS_c03",
            "parent_backbone_id": "v3b_s4s5_052",
            "parent_wt_id": "v3b_s4s5_052_R2_mid__g08_c03",
            "ladder_rung": "R2_mid",
            "m1_variant": "g08_c03",
            "m2_variant": "v3b_s4s5_052_R2_mid",
            "linker_id": "L6_DE_65aa",
            "linker_seq": "DSASSS",
            "linker_len": 6,
            "topology": "M2-Linker-M1",
            "best_fusion_term": "C",
            "m2_start": 1, "m2_end": 87, "linker_start": 88, "linker_end": 93, "m1_start": 94, "m1_end": 231,
            "sequence": m2_052_r2 + "DSASSS" + c03,
            "full994_n624_overall_ipTM": 0.48,
            "full994_n624_glyco_ipTM": 0.43,
            "full994_m1_n624": 33,
            "full994_bare_overall_ipTM": 0.35,
        },
        {
            "design_id": "WT_LECTIN-Gal3C-DEg08c03__052_R0__DSASSS",
            "short_tag": "052_R0_DSASSS_c03",
            "parent_backbone_id": "v3b_s4s5_052",
            "parent_wt_id": "v3b_s4s5_052_R0_WT__g08_c03",
            "ladder_rung": "R0_WT",
            "m1_variant": "g08_c03",
            "m2_variant": "v3b_s4s5_052_R0_WT",
            "linker_id": "L6_DE_65aa",
            "linker_seq": "DSASSS",
            "linker_len": 6,
            "topology": "M2-Linker-M1",
            "best_fusion_term": "C",
            "m2_start": 1, "m2_end": 87, "linker_start": 88, "linker_end": 93, "m1_start": 94, "m1_end": 231,
            "sequence": m2_052_r0 + "DSASSS" + c03,
            "full994_n624_overall_ipTM": 0.48,
            "full994_n624_glyco_ipTM": 0.42,
            "full994_m1_n624": 50,
            "full994_bare_overall_ipTM": 0.38,
        },
    ])

    rng = np.random.default_rng(43)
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
        "de_m1a": p_m1,
        "m2_099": p_099,
        "m2_052": p_052,
        "fb_cif": fb_cif,
        "fb_json": fb_json,
        "fb_seq": fb_seq,
        "fb_xyz": fb_xyz,
        "gal_json": gal_json,
    }


def test_panel_assembly_nterm_shift_msa_padding_n523_scorer_and_real_repo_dry_check(tmp_path: Path) -> None:
    """Verify 16 constructs, N-term +10 shift + chimeric MSA padding, n523_only scorer, selection, and real-repo dry_check."""
    inp = _make_synthetic_inputs(tmp_path)
    panel = wp.build_wetlab_polish_panel(
        final_panel_tsv=inp["final_panel"],
        de_m1a_tsv=inp["de_m1a"],
        m2_099_ladder_tsv=inp["m2_099"],
        m2_052_ladder_tsv=inp["m2_052"],
    )
    part_a = [c for c in panel if c["panel_part"] == "part_a_his6"]
    part_b_cands = [c for c in panel if c["panel_part"] == "part_b_n523_screen" and c["is_ctl"] == 0]
    part_b_ctls = [c for c in panel if c["panel_part"] == "part_b_n523_screen" and c["is_ctl"] == 1]
    assert len(panel) == 16 and len(part_a) == 8 and len(part_b_cands) == 6 and len(part_b_ctls) == 2

    by_id = {c["design_id"]: c for c in panel}
    # N-term His6 (+10 shift) verified on 099 ONLY; 052 is C-term ONLY
    n_h6 = by_id["WT_LECTIN-Gal3C-WT__099_R2__DEg4v1_N_His6"]
    assert n_h6["sequence"].startswith("MHHHHHHGSG")
    assert (n_h6["m2_start"], n_h6["m2_end"]) == (11, 89)
    assert (n_h6["linker_start"], n_h6["linker_end"]) == (90, 95)
    assert (n_h6["m1_start"], n_h6["m1_end"]) == (96, 233)
    assert n_h6["m2_seq"].endswith("TND") and n_h6["m1_seq"].startswith("DIV")
    for c in part_a:
        if c["parent_backbone_id"] == "v3b_s4s5_052":
            assert c["tag_pos"] == "C" and c["m2_start"] == 1

    # Verify Part B 5-aa linkers & 099_R1 junction transfer
    assert by_id["WT_LECTIN-Gal3C-WT__099_R2__GSASG5"]["linker_seq"] == "GSASG"
    assert by_id["WT_LECTIN-Gal3C-DEg08c03__052_R2__DSASS5"]["linker_seq"] == "DSASS"
    assert by_id["WT_LECTIN-Gal3C-DEg08c03__052_R2__DSASS5"]["m2_seq"].endswith("TVS")
    assert by_id["WT_LECTIN-Gal3C-WT__099_R1__DEg4v1"]["m2_seq"].endswith("TND")

    # Chimeric MSA on N-term His6: left-padded through tag+M2+linker (95 '-'), pairedMsa=="", templates==[], insertions preserved
    unp, par, tpl = defus.build_dual_evolved_chimeric_msa(
        inp["gal_json"],
        full_fusion_seq=n_h6["sequence"],
        m1_start_1based=n_h6["m1_start"],
        m1_end_1based=n_h6["m1_end"],
        is_gal3c_7a_ctl=False,
    )
    assert par == "" and tpl == []
    recs = hall_pred.parse_a3m(unp)
    assert recs[0][1] == n_h6["sequence"]
    mcols = [ch for ch in recs[1][1] if not ch.islower()]
    assert len(mcols) == len(n_h6["sequence"])
    assert "".join(mcols[:95]) == "-" * 95
    assert [ch for ch in recs[1][1] if ch.islower()] == list("abxyzmn")

    # Verify score_full994_n523_only_geometry actually counts single-glycan C..N atoms as n523_only_m1_n523!
    fb_atoms = [
        {"group": "ATOM", "chain": "A", "resnum": r, "comp": "ALA", "atom": "CA", "el": "C", "xyz": inp["fb_xyz"][r]}
        for r in range(1, 995)
    ]
    n523_pt = np.array([2500.0, 90.0, 0.0])
    syn_atoms = list(fb_atoms)
    for i in range(1, n_h6["binder_len"] + 1):
        if n_h6["m1_start"] <= i < n_h6["m1_start"] + 12:
            pt = n523_pt + np.array([0.05 * (i - n_h6["m1_start"]), 3.0, 0.0])
        else:
            pt = np.array([4000.0 + i, 4000.0, 0.0])
        syn_atoms.append({"group": "ATOM", "chain": "B", "resnum": i, "comp": "SER", "atom": "CA", "el": "C", "xyz": pt})
    for cid in "CDEFGHIJKLMN":
        syn_atoms.append({"group": "HETATM", "chain": cid, "resnum": 1, "comp": "GAL", "atom": "C1", "el": "C", "xyz": n523_pt})
    cp_523 = _write_mini_cif(tmp_path / "syn_n523_only.cif", syn_atoms)
    g523 = wp.score_full994_n523_only_geometry(
        cp_523, fb_atoms, m1_range=(n_h6["m1_start"], n_h6["m1_end"]), m2_range=(n_h6["m2_start"], n_h6["m2_end"])
    )
    assert g523["n523_only_m1_n523"] == 12

    # Selection & His6 gate checks
    mock_part_a = [
        {
            "design_id": c["design_id"],
            "panel_part": "part_a_his6",
            "parent_backbone_id": c["parent_backbone_id"],
            "is_ctl": 0,
            "apo_3seed_pass_count": 3 if c["parent_backbone_id"] == "v3b_s4s5_099" else 1,
            "apo_intra_min": 0,
            "apo_intra_mean": 1.0,
            "homodimer_ipTM": 0.10,
            "apo_pLDDT": 89.0,
        }
        for c in part_a
    ]
    sel5 = wp.select_part_a_holo_subset(mock_part_a, max_cands=5)
    assert len(sel5) == 5
    assert sum(1 for d in sel5 if "099_" in d) >= 2 and sum(1 for d in sel5 if "052_" in d) >= 2

    good_h6_row = {
        **n_h6,
        "full994_clash_22A": 0, "full994_m2_s4": 30, "full994_m2_s5c": 20,
        "full994_m2_ctld": 0, "full994_m1_n624": 35,
        "full994_n624_glyco_ipTM": 0.44, "full994_n624_overall_ipTM": 0.46,
        "full994_and_gate_delta": 0.25, "homodimer_ipTM": 0.10,
        "apo_3seed_pass_count": 3, "apo_intra_min": 0,
    }
    assert wp.evaluate_wetlab_his6_ok(good_h6_row) == 1
    assert wp.evaluate_wetlab_his6_ok({**good_h6_row, "full994_m2_ctld": 1}) == 0
    assert wp.evaluate_wetlab_his6_ok({**good_h6_row, "homodimer_ipTM": 0.25}) == 0
    assert wp.evaluate_wetlab_his6_ok({**good_h6_row, "full994_and_gate_delta": 0.09}) == 0
    assert wp.evaluate_wetlab_his6_ok({**good_h6_row, "apo_3seed_pass_count": 1}) == 0

    # Real repo TSV dry_check
    real_tsvs = (
        wp.DEFAULT_FINAL_PANEL_TSV, wp.DEFAULT_DE_M1A_TSV,
        wp.DEFAULT_M2_099_LADDER_TSV, wp.DEFAULT_M2_052_LADDER_TSV,
    )
    if all(Path(p).exists() for p in real_tsvs):
        assert wp.main(["dry_check"]) == 0


def test_e2e_mocked_two_subphase_single_runner_argon_bash_and_privacy(tmp_path: Path) -> None:
    """Exercise full mocked GPU eval (peak==1, pairedMsa=='', P1->P2, n523_only, dual, 3seed) + Argon ACCEPTED + bash -n + privacy."""
    inp = _make_synthetic_inputs(tmp_path)
    run_dir = tmp_path / "run_wetlab_polish"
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
            is_m1_dead = "_ctl_m1_dead" in job_name or "_ctl_double_null" in job_name
            is_m2_dead = "_ctl_double_null" in job_name
            is_dual = "_full994_dual_" in job_name
            is_n523_only = "_full994_n523_only_" in job_name
            is_bare = "_full994_bare_" in job_name
            is_nterm = "_n_his6_" in job_name
            shift = 10 if is_nterm else 0

            b_seq = seqs[0]["protein"]["sequence"] if is_apo else seqs[1]["protein"]["sequence"]
            atoms: list[dict] = []
            if not is_apo and not is_hd:
                t_seq = seqs[0]["protein"]["sequence"]
                for rl in range(1, len(t_seq) + 1):
                    atoms.append({"group": "ATOM", "chain": "A", "resnum": rl, "comp": w10.AA1_TO_3[fb_seq[rl - 1]], "atom": "CA", "el": "C", "xyz": fb_xyz[rl]})

            n624_pt = np.array([2500.0, 90.0, 0.0])
            for i in range(1, len(b_seq) + 1):
                if is_nterm and i <= 10:
                    pt = np.array([1500.0 + i * 2.0, 110.0, 0.0])
                elif (1 + shift) <= i <= (18 + shift):
                    pt = (fb_xyz[560] + np.array([0.05 * i, 3.3, 0.0])) if not is_m2_dead else np.array([5000.0 + i, 5000.0, 0.0])
                elif (19 + shift) <= i <= (32 + shift):
                    pt = (fb_xyz[620] + np.array([0.05 * i, 3.3, 0.0])) if not is_m2_dead else np.array([5000.0 + i, 5000.0, 0.0])
                elif (100 + shift) <= i < (125 + shift):
                    pt = (n624_pt + np.array([0.05 * (i - 100 - shift), 3.0, 0.0])) if (not is_m1_dead and not is_n523_only) else np.array([6000.0 + i, 6000.0, 0.0])
                elif i <= (78 + shift):
                    pt = np.array([2000.0 + (i % 10) * 1.5, 110.0 + (i // 10) * 1.5, 10.0])
                elif i <= (87 + shift):
                    pt = np.array([2300.0 + (i % 10) * 1.5, 110.0 + (i // 10) * 1.5, 10.0])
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
                sm = {"iptm": 0.10, "ptm": 0.88}
            elif is_apo:
                sm = {"iptm": 0.0, "ptm": 0.90}
            else:
                prot_ip = 0.12 if is_m2_dead else 0.44
                gly_ip = 0.04 if (is_m1_dead or is_n523_only) else 0.46
                pm[0][1] = pm[1][0] = prot_ip
                if is_dual and n_ch >= 26:
                    for j in range(14, 26):
                        pm[1][j] = pm[j][1] = gly_ip
                elif len(ligs) == 12 and n_ch >= 14:
                    for j in range(2, 14):
                        pm[1][j] = pm[j][1] = gly_ip
                if is_bare:
                    ov = 0.14 if is_m2_dead else 0.22
                elif is_n523_only:
                    ov = 0.21
                else:
                    ov = 0.15 if (is_m2_dead and is_m1_dead) else (0.31 if is_m1_dead else 0.47)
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
        de_m1a_tsv=str(inp["de_m1a"]),
        m2_099_ladder_tsv=str(inp["m2_099"]),
        m2_052_ladder_tsv=str(inp["m2_052"]),
        full_bare_cif=str(inp["fb_cif"]),
        full_bare_json=str(inp["fb_json"]),
        gal3c_msa_json=str(inp["gal_json"]),
        jax_cache_dir=str(tmp_path / "jax_cache"),
        top_his6_holo=5,
        top_his6_pass=2,
        top_part_b_pass=3,
    )
    with patch.object(hall_pred, "AF3HotRunner", _MockRunner), patch.object(
        m1a, "_release_af3_runner", side_effect=_track_rel
    ):
        assert wp.cmd_stage_polish_gpu(args) == 0
        assert wp.cmd_stage_report(args) == 0

    assert tracker["peak"] == 1 and tracker["live"] == 0
    assert tracker["buckets"] == [wp.SUBPHASE_P1_BUCKETS, wp.SUBPHASE_P2_BUCKETS]

    rep = json.loads((run_dir / "wetlab_polish_report.json").read_text(encoding="utf-8"))
    assert rep["counts"]["total_rows"] == 16
    assert rep["counts"]["candidates"] == 14 and rep["counts"]["controls"] == 2
    assert rep["counts"]["part_a_his6_total"] == 8 and rep["counts"]["part_a_his6_ok"] == 5
    assert rep["counts"]["part_b_full994_pass"] == 6
    assert rep["counts"]["n523_specificity_evaluated"] == 8  # 3 baselines + 2 His6 + 3 Part B
    assert rep["counts"]["dual_evaluated"] == 5  # 3 Part B + 2 His6
    assert rep["counts"]["dual_n624_selectivity_ok"] == 5
    assert rep["counts"]["his6_3seed_evaluated"] == 2

    summ_p = run_dir / "wetlab_polish_summary.tsv"
    his6_p = run_dir / "wetlab_polish_his6.tsv"
    p_sum = subprocess.run(
        [
            sys.executable, str(ARGON_AUDIT),
            "--check-sequences", str(summ_p), "--name-col", "design_id", "--forbid-sequon", "--allow-wt-lectin-pro",
            "--check-metrics", str(summ_p),
            "--check-round", str(summ_p), "--profile", "linked_fusion", "--min-pass-count", "1", "--json",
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
        [sys.executable, str(ARGON_AUDIT), "--check-privacy", str(DESIGN_DIR / "n624_wave10_wetlab_polish.py"), str(SERVER_SH)],
        capture_output=True, text=True,
    )
    assert p_priv.returncode == 0, f"privacy audit failed:\n{p_priv.stdout}\n{p_priv.stderr}"
