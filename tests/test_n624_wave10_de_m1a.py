"""Unit tests for Wave 10 Phase B — Track DE-M1A (Gal3C-C173S Outer-Loop Directed Evolution)."""
from __future__ import annotations

import ast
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

import colab_common as cc  # noqa: E402
import n624_glyco_bench as gb  # noqa: E402
import n624_wave10_de_m1a as de  # noqa: E402
import n624_wave10_dryrun as w10  # noqa: E402
import n624_wave10_m1_a as m1a  # noqa: E402
from af3_hall import predictor as hall_pred  # noqa: E402
from af3_hall import scoring as hall_score  # noqa: E402

ARGON_AUDIT = REPO_ROOT / "agents" / "argon-reviewer" / "tools" / "argon_audit.py"
SERVER_SH = REPO_ROOT / "scripts" / "server" / "run_n624_wave10_de_m1a.sh"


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


def test_locked_residues_outer_groove_selection_and_hygiene(tmp_path: Path) -> None:
    """Verify 9 native Pros, 7 canonical pocket residues, and buried core are strictly locked & 0/0/exact-9-Pro enforced."""
    # Fallback selection
    fb_pos, fb_meta = de.select_outer_groove_positions(None, max_positions=18)
    assert len(fb_pos) == 18
    assert fb_meta["source"] == "deterministic_fallback"
    locked = set(de.GAL3C_NATIVE_PRO_IDX0) | set(de.GAL3C_CANONICAL_7_POCKET_IDX0)
    assert set(fb_pos).isdisjoint(locked)

    # Synthetic WT Gal3C CIF: place a buried core cluster + surface residues in 4-10 A shell from branches I-L/J-M/K-N
    atoms: list[dict] = []
    # Branch sugar atoms near origin [0, 0, 0]
    for k, cid in enumerate(de.A3G3F_BRANCH_CHAINS):
        atoms.append({"group": "HETATM", "chain": cid, "resnum": 1, "comp": "GAL", "atom": "C1", "el": "C", "xyz": np.array([k * 0.5, 0.0, 0.0])})

    # Place Gal3C Chain B (138 aa):
    # - idx0 in [10, 11, 12] surrounded by dense cage atoms of another residue (res 138) -> RASA ~ 0 -> locked buried!
    # - idx0 in locked (Pro + 7 pocket) placed at 5.5 A -> MUST still be locked!
    # - 22 clean surface positions placed spaced apart at 5.0..9.5 A with sidechain atoms -> top 18 selected!
    buried_set = {10, 11, 12}
    shell_cands = [i for i in range(137) if i not in locked and i not in buried_set][:22]
    for idx0, aa1 in enumerate(de.GAL3C_WT_SEQ):
        rnum = idx0 + 1
        comp = w10.AA1_TO_3[aa1]
        if idx0 in buried_set:
            center = np.array([6.0, 6.0, 0.0]) + np.array([0.0, 0.0, (idx0 - 10) * 0.2])
            atoms.append({"group": "ATOM", "chain": "B", "resnum": rnum, "comp": comp, "atom": "CA", "el": "C", "xyz": center})
            # Cage with atoms belonging to residue 138 so buried_set residues have ~0 SASA!
            for dx in (-1.6, 0.0, 1.6):
                for dy in (-1.6, 0.0, 1.6):
                    for dz in (-1.6, 0.0, 1.6):
                        if (dx, dy, dz) != (0.0, 0.0, 0.0):
                            atoms.append({"group": "ATOM", "chain": "B", "resnum": 138, "comp": "ILE", "atom": "CB", "el": "C", "xyz": center + np.array([dx, dy, dz])})
        elif idx0 in locked:
            # Place right in 5.5 A shell -> MUST be excluded by hard lock!
            base = np.array([5.5, 0.0, float(idx0) * 0.01])
            atoms.append({"group": "ATOM", "chain": "B", "resnum": rnum, "comp": comp, "atom": "CA", "el": "C", "xyz": base})
            atoms.append({"group": "ATOM", "chain": "B", "resnum": rnum, "comp": comp, "atom": "CB", "el": "C", "xyz": base + np.array([1.5, 0.0, 0.0])})
        elif idx0 in shell_cands:
            pos_k = shell_cands.index(idx0)
            dist = 5.5 + (pos_k % 5) * 0.8
            ang = pos_k * (2.0 * math.pi / len(shell_cands))
            base = np.array([dist * math.cos(ang), dist * math.sin(ang), -4.0 + (pos_k % 4) * 2.5])
            atoms.append({"group": "ATOM", "chain": "B", "resnum": rnum, "comp": comp, "atom": "CA", "el": "C", "xyz": base})
            atoms.append({"group": "ATOM", "chain": "B", "resnum": rnum, "comp": comp, "atom": "CB", "el": "C", "xyz": base + np.array([0.0, 0.0, 1.5])})
        else:
            # Far outside 10 A shell
            atoms.append({"group": "ATOM", "chain": "B", "resnum": rnum, "comp": comp, "atom": "CA", "el": "C", "xyz": np.array([50.0 + idx0 * 2.0, 50.0, 0.0])})

    wt_cif = _write_mini_cif(tmp_path / "wt_gal3c_s4.cif", atoms, block="wtg")
    sel_pos, meta = de.select_outer_groove_positions(wt_cif, max_positions=18)
    assert meta["source"] == "wt_gal3c_cif_outer_groove"
    assert len(sel_pos) == 18
    assert set(sel_pos).isdisjoint(locked)
    assert set(sel_pos).isdisjoint(buried_set)

    # Hygiene checks: WT passes; 7A_ctl passes ONLY with allow_7a_ctl=True; Cys/extra Pro/missing Pro/sequon/pocket-mut rejected!
    assert de.check_gal3c_de_hygiene(de.GAL3C_WT_SEQ)["de_m1a_hygiene_ok"] == 1
    assert de.check_gal3c_de_hygiene(de.GAL3C_7A_SEQ, allow_7a_ctl=False)["de_m1a_hygiene_ok"] == 0
    assert de.check_gal3c_de_hygiene(de.GAL3C_7A_SEQ, allow_7a_ctl=True)["de_m1a_hygiene_ok"] == 1

    s_cys = de.GAL3C_WT_SEQ[:31] + "C" + de.GAL3C_WT_SEQ[32:]
    s_extra_pro = de.GAL3C_WT_SEQ[:31] + "P" + de.GAL3C_WT_SEQ[32:]
    s_del_pro = de.GAL3C_WT_SEQ[:3] + "A" + de.GAL3C_WT_SEQ[4:]
    s_pocket_mut = de.GAL3C_WT_SEQ[:44] + "A" + de.GAL3C_WT_SEQ[45:]
    s_sequon = de.GAL3C_WT_SEQ[:30] + "N" + "A" + "T" + de.GAL3C_WT_SEQ[33:]
    for bad in (s_cys, s_extra_pro, s_del_pro, s_pocket_mut, s_sequon):
        assert de.check_gal3c_de_hygiene(bad)["de_m1a_hygiene_ok"] == 0

    # Proposal generator respects all locks & hygiene across 24 children
    rng = np.random.default_rng(11)
    children = de.propose_next_generation(
        [{"design_id": "wt", "sequence": de.GAL3C_WT_SEQ}],
        designable_idx0=sel_pos, seen_seqs={de.GAL3C_WT_SEQ}, pop_size=24, generation=1, rng=rng,
    )
    assert len(children) == 24
    sel_set = set(sel_pos)
    for ch in children:
        assert ch["de_m1a_hygiene_ok"] == 1
        diffs = {i for i, (a, b) in enumerate(zip(de.GAL3C_WT_SEQ, ch["sequence"])) if a != b}
        assert 1 <= len(diffs) <= 2
        assert diffs <= sel_set


def test_homolog_msa_masking_preserves_insertions_and_clears_templates() -> None:
    """Verify query updated to candidate, all designable cols masked '-' in homologs (>=1), lowercase insertions preserved, templates=[]."""
    wt = de.GAL3C_WT_SEQ
    designable = list(de.FALLBACK_OUTER_GROOVE_IDX0)
    cand_chars = list(wt)
    cand_chars[designable[0]] = "Y" if wt[designable[0]] != "Y" else "W"
    cand_chars[designable[1]] = "E" if wt[designable[1]] != "E" else "D"
    cand_seq = "".join(cand_chars)

    hom_with_ins = "ab" + wt[:45] + "xyz" + wt[45:90] + "q" + wt[90:] + "mn"
    msa_payload = {
        "name": "wt_gal3c",
        "sequences": [
            {
                "protein": {
                    "id": "B",
                    "sequence": wt,
                    "unpairedMsa": f">query\n{wt}\n" + "".join(f">h{k}\n{hom_with_ins}\n" for k in range(1, 7)),
                    "pairedMsa": f">query\n{wt}\n>p1\n{hom_with_ins}\n",
                    "templates": [{"mmcif": "must_be_removed"}],
                }
            }
        ],
    }

    unp, par, tpl = de.build_de_m1a_masked_msa_fields(
        msa_payload, cand_seq=cand_seq, designable_idx0=designable, is_7a_ctl=False
    )
    assert par == ""  # pairedMsa ALWAYS stripped to prevent spurious Gal3C<->Factor C pairing!
    assert tpl == []
    des_set = set(designable)
    recs = hall_pred.parse_a3m(unp)
    assert len(recs) == 7
    assert recs[0][1] == cand_seq
    for _, hrow in recs[1:]:
        assert [c for c in hrow if c.islower()] == list("abxyzqmn")
        mcols = [c for c in hrow if not c.islower()]
        assert len(mcols) == len(wt)
        for idx0, ch in enumerate(mcols):
            if idx0 in des_set:
                assert ch == "-"
            else:
                assert ch == wt[idx0]

    # 7A_ctl masks BOTH designable AND 7 canonical pocket cols in homologs (and strips pairedMsa)
    unp7, par7, tpl7 = de.build_de_m1a_masked_msa_fields(
        msa_payload, cand_seq=de.GAL3C_7A_SEQ, designable_idx0=designable, is_7a_ctl=True
    )
    assert par7 == "" and tpl7 == []
    recs7 = hall_pred.parse_a3m(unp7)
    assert recs7[0][1] == de.GAL3C_7A_SEQ
    mcols7 = [c for c in recs7[1][1] if not c.islower()]
    for idx0 in set(designable) | set(de.GAL3C_CANONICAL_7_POCKET_IDX0):
        assert mcols7[idx0] == "-"

    # Single-seq MSA (<5 seqs) raises ValueError
    tiny = {"sequences": [{"protein": {"id": "B", "sequence": wt, "unpairedMsa": f">q\n{wt}\n", "pairedMsa": "", "templates": []}}]}
    with pytest.raises(ValueError, match="refusing single-seq"):
        de.build_de_m1a_masked_msa_fields(tiny, cand_seq=cand_seq, designable_idx0=designable)


def test_objective_scoring_hard_bare_rejection_and_gen3_stop_gate() -> None:
    """Verify exact §2 Phase B objective math, bare_S4_ipTM >= 0.20 hard kill, and Gen-3 seed=2 stop gate."""
    # Exact formula check:
    # 1.0*0.86 + 1.0*0.70 + 0.5*1 - 2.0*0 - 1.0*(0.35-0.30) - 0.8*(0.75-0.70) = 2.06 - 0.05 - 0.04 = 1.97
    obj = de.compute_de_m1a_objective(
        a3g3f_glyco_ipTM=0.86, ipsae_gly=0.70, multi_antenna_gal_cnt=2,
        bare_S4_ipTM=0.14, man3_glyco_ipTM=0.35, a2g2f_glyco_ipTM=0.75, full_bare_clash_3A=0,
    )
    assert obj["hard_rejected"] == 0
    assert obj["de_m1a_raw_score"] == pytest.approx(1.97, abs=1e-4)
    assert obj["de_m1a_fitness"] == pytest.approx(1.97, abs=1e-4)
    assert obj["a3g3f_minus_a2g2f"] == pytest.approx(0.11, abs=1e-4)

    # Hard rejection on bare_S4_ipTM >= 0.20 (boundary 0.20 and 0.25), clash > 0, or glyco < 0.70
    assert de.compute_de_m1a_objective(a3g3f_glyco_ipTM=0.90, ipsae_gly=0.80, multi_antenna_gal_cnt=3, bare_S4_ipTM=0.20)["hard_rejected"] == 1
    assert de.compute_de_m1a_objective(a3g3f_glyco_ipTM=0.90, ipsae_gly=0.80, multi_antenna_gal_cnt=3, bare_S4_ipTM=0.28)["hard_rejected"] == 1
    assert de.compute_de_m1a_objective(a3g3f_glyco_ipTM=0.90, ipsae_gly=0.80, multi_antenna_gal_cnt=2, bare_S4_ipTM=0.10, full_bare_clash_3A=1)["hard_rejected"] == 1
    assert de.compute_de_m1a_objective(a3g3f_glyco_ipTM=0.69, ipsae_gly=0.60, multi_antenna_gal_cnt=2, bare_S4_ipTM=0.10)["hard_rejected"] == 1

    # Gen-3 stop gate:
    # Pass via A3G3F - A2G2F > +0.05
    g_pass_sel = de.evaluate_gen3_stop_gate([
        {"design_id": "e1", "a3g3f_glyco_ipTM": 0.86, "a3g3f_s2_glyco_ipTM": 0.82, "bare_S4_ipTM": 0.12, "full_bare_clash_3A": 0, "a2g2f_glyco_ipTM": 0.78, "multi_antenna_gal_cnt": 1}
    ])
    assert g_pass_sel["gen3_gate_passed"] is True

    # Pass via multi_antenna >= 2 even when A3G3F - A2G2F <= 0.05
    g_pass_ma = de.evaluate_gen3_stop_gate([
        {"design_id": "e2", "a3g3f_glyco_ipTM": 0.84, "a3g3f_s2_glyco_ipTM": 0.81, "bare_S4_ipTM": 0.15, "full_bare_clash_3A": 0, "a2g2f_glyco_ipTM": 0.82, "multi_antenna_gal_cnt": 2}
    ])
    assert g_pass_ma["gen3_gate_passed"] is True

    # Fail when seed=2 drops below 0.80 OR bare >= 0.20 OR neither selectivity nor multi-antenna
    g_fail = de.evaluate_gen3_stop_gate([
        {"design_id": "f1", "a3g3f_glyco_ipTM": 0.88, "a3g3f_s2_glyco_ipTM": 0.74, "bare_S4_ipTM": 0.10, "full_bare_clash_3A": 0, "a2g2f_glyco_ipTM": 0.70, "multi_antenna_gal_cnt": 2},
        {"design_id": "f2", "a3g3f_glyco_ipTM": 0.86, "a3g3f_s2_glyco_ipTM": 0.84, "bare_S4_ipTM": 0.21, "full_bare_clash_3A": 0, "a2g2f_glyco_ipTM": 0.70, "multi_antenna_gal_cnt": 2},
        {"design_id": "f3", "a3g3f_glyco_ipTM": 0.85, "a3g3f_s2_glyco_ipTM": 0.83, "bare_S4_ipTM": 0.12, "full_bare_clash_3A": 0, "a2g2f_glyco_ipTM": 0.82, "multi_antenna_gal_cnt": 1},
    ])
    assert g_fail["gen3_gate_passed"] is False and g_fail["n_elites_passed"] == 0

    # Argon BLOCKER regression: _extract_glyco_iptm MUST return max(vals), matching gb.extract_af3_chain_iptms!
    non_uniform_summary = {
        "chain_pair_iptm": [
            [0.0, 0.10, 0.0, 0.0, 0.0],
            [0.10, 0.0, 0.30, 0.45, 0.85],
            [0.0, 0.30, 0.0, 0.0, 0.0],
            [0.0, 0.45, 0.0, 0.0, 0.0],
            [0.0, 0.85, 0.0, 0.0, 0.0],
        ]
    }
    assert de._extract_glyco_iptm(non_uniform_summary, n_sugars=3) == pytest.approx(0.85, abs=1e-4)

    # Anti-reward-hack: unevaluated selectivity (man3=None, a2g2f=None) defaults pessimistically to 1.0,
    # so A3G3F=0.76 with skipped selectivity can NEVER beat evaluated A3G3F=0.92 / man3=0.94 / a2g2f=0.83!
    obj_skipped = de.compute_de_m1a_objective(
        a3g3f_glyco_ipTM=0.76, ipsae_gly=0.60, multi_antenna_gal_cnt=1, bare_S4_ipTM=0.10,
        man3_glyco_ipTM=None, a2g2f_glyco_ipTM=None, full_bare_clash_3A=0,
    )
    obj_eval = de.compute_de_m1a_objective(
        a3g3f_glyco_ipTM=0.92, ipsae_gly=0.60, multi_antenna_gal_cnt=1, bare_S4_ipTM=0.10,
        man3_glyco_ipTM=0.94, a2g2f_glyco_ipTM=0.83, full_bare_clash_3A=0,
    )
    assert obj_skipped["hard_rejected"] == 0 and obj_eval["hard_rejected"] == 0
    assert obj_skipped["de_m1a_fitness"] == pytest.approx(0.76 + 0.60 - 0.70 - 0.24, abs=1e-4)
    assert obj_eval["de_m1a_fitness"] > obj_skipped["de_m1a_fitness"]

    # Updated evaluate_de_m1a_pass: glyco_stereo_ok diagnostic-only; mean>=0.85, min>=0.80, full994>=0.30 & c45>=25
    base_pass = {
        "is_ctl": 0,
        "control_type": "",
        "de_m1a_hygiene_ok": 1,
        "hard_rejected": 0,
        "glyco_3seed_mean_ipTM": 0.85,
        "glyco_3seed_min_ipTM": 0.80,
        "bare_S4_ipTM": 0.12,
        "m1_n624_gly_c45": 24,
        "glyco_stereo_ok": 0,
        "full_bare_clash_3A": 0,
        "full994_clash_3A": 0,
        "full994_glyco_ipTM": 0.30,
        "full994_n624_gly_c45": 25,
        "dual_n523_gly_c45": 0,
        "apo_pLDDT": 88.0,
        "apo_ca_rmsd": 0.85,
    }
    assert de.evaluate_de_m1a_pass(base_pass) == 1
    assert de.evaluate_de_m1a_pass({**base_pass, "glyco_3seed_mean_ipTM": 0.84}) == 0
    assert de.evaluate_de_m1a_pass({**base_pass, "full994_glyco_ipTM": 0.29}) == 0
    assert de.evaluate_de_m1a_pass({**base_pass, "full994_n624_gly_c45": 24}) == 0
    assert de.evaluate_de_m1a_pass({**base_pass, "full994_clash_3A": 1}) == 0
    assert de.evaluate_de_m1a_pass({**base_pass, "is_ctl": 1}) == 0
    assert de.evaluate_de_m1a_pass({**base_pass, "control_type": "wt_baseline"}) == 0


def test_e2e_de_m1a_gpu_single_live_runner_gen3_stop_and_final_val(tmp_path: Path) -> None:
    """Exercise full DE-M1A GPU search + Gen-3 stop gate + final 3-seed/dual/apo/full994 with peak_live_runners == 1."""
    # Build minimal Factor C full_bare (994 aa, exact Cys counts for 411..726) + Gal3C MSA JSON
    rng = np.random.default_rng(5)
    aa_no_c = "ADEFGHIKLMNPQRSTVWY"
    fb_chars = [aa_no_c[int(i)] for i in rng.integers(0, len(aa_no_c), size=994)]
    for idx in (415, 425, 435, 445, 455, 465, 555, 565, 575, 585, 615, 625, 680, 690):
        fb_chars[idx - 1] = "C"  # 14 Cys in 411..726
    fb_chars[497] = "N"  # N523
    fb_chars[598] = "N"  # N624
    fb_seq = "".join(fb_chars)
    fb_json = tmp_path / "full_bare_data.json"
    fb_json.write_text(
        json.dumps({"name": "fb", "sequences": [{"protein": {"id": "A", "sequence": fb_seq, "unpairedMsa": f">q\n{fb_seq}\n>h1\n{fb_seq}\n", "pairedMsa": "", "templates": []}}]}),
        encoding="utf-8",
    )
    fb_atoms = [
        {"group": "ATOM", "chain": "A", "resnum": r, "comp": w10.AA1_TO_3[fb_seq[r - 1]], "atom": "CA", "el": "C", "xyz": np.array([r * 1.5, 0.0, 0.0])}
        for r in range(1, 995)
    ]
    fb_cif = _write_mini_cif(tmp_path / "full_bare.cif", fb_atoms, block="fb")

    wt = de.GAL3C_WT_SEQ
    gal_json = tmp_path / "wt_gal3c_c173s_data.json"
    gal_json.write_text(
        json.dumps({"name": "gal", "sequences": [{"protein": {"id": "B", "sequence": wt, "unpairedMsa": f">q\n{wt}\n" + "".join(f">h{k}\n{wt}\n" for k in range(1, 7)), "pairedMsa": "", "templates": []}}]}),
        encoding="utf-8",
    )

    def _run_e2e(run_subdir: Path, *, generations: int, gen3_gate_gen: int, s2_iptm_val: float) -> tuple[dict, list[dict], list[dict], list[dict]]:
        tracker = {"live": 0, "peak": 0, "buckets": []}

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
                out_dir.mkdir(parents=True, exist_ok=True)
                seqs = payload["sequences"]
                is_apo = len(seqs) == 1
                is_7a = "7a_ctl" in job_name
                is_bare = "_s4_bare_" in job_name
                is_man3 = "_s4_man3_" in job_name
                is_a2g2f = "_s4_a2g2f_" in job_name
                is_dual = "_dual_n523_n624_" in job_name
                is_s2 = "_s4_a3g3f_s2" in job_name
                is_bad_bare = "_c01_" in job_name and "_g01_" in job_name  # force c01 in gen 1 to fail bare >= 0.20!

                b_seq = seqs[0]["protein"]["sequence"] if is_apo else seqs[1]["protein"]["sequence"]
                atoms: list[dict] = []
                if not is_apo:
                    t_seq = seqs[0]["protein"]["sequence"]
                    fb_s = 1 if len(t_seq) == 994 else (411 if len(t_seq) == 316 else 549)
                    for rl in range(1, len(t_seq) + 1):
                        atoms.append({"group": "ATOM", "chain": "A", "resnum": rl, "comp": w10.AA1_TO_3[fb_seq[fb_s + rl - 2]], "atom": "CA", "el": "C", "xyz": np.array([(fb_s + rl - 1) * 1.5, 0.0, 0.0])})

                b_shift = np.array([0.0, 80.0, 80.0]) if (is_7a or is_bare) else np.zeros(3)
                for i in range(1, len(b_seq) + 1):
                    atoms.append({"group": "ATOM", "chain": "B", "resnum": i, "comp": "SER", "atom": "CA", "el": "C", "xyz": np.array([900.0 + (i % 10) * 0.4, 20.0 + (i // 10) * 0.3, 12.0]) + b_shift})

                ligs = [e["ligand"]["id"] for e in seqs if "ligand" in e]
                for idx_g, cid in enumerate(ligs):
                    if is_dual and idx_g < 12:
                        g_xyz = np.array([-50.0, -50.0, -50.0])  # N523 far away
                    else:
                        g_xyz = np.array([901.5, 22.0, 12.0])    # N624 L/M/N all contacted!
                    atoms.append({"group": "HETATM", "chain": cid, "resnum": 1, "comp": "GAL", "atom": "C1", "el": "C", "xyz": g_xyz})

                cp = _write_mini_cif(out_dir / f"{job_name}_model.cif", atoms, block=job_name)
                n_ch = len(seqs)
                if is_apo:
                    ip = 0.0
                elif is_7a:
                    ip = 0.08
                elif is_bare:
                    ip = 0.25 if is_bad_bare else 0.11
                elif is_man3:
                    ip = 0.20
                elif is_a2g2f:
                    ip = 0.74
                elif is_s2:
                    ip = float(s2_iptm_val)
                else:
                    ip = 0.86
                pm = [[0.0] * n_ch for _ in range(n_ch)]
                if n_ch >= 2:
                    pm[0][1] = pm[1][0] = 0.12 if not is_bad_bare else 0.25
                    for j in range(2, n_ch):
                        pm[1][j] = pm[j][1] = ip
                sm = {"iptm": ip, "ptm": 0.89, "chain_iptm": [ip] * n_ch, "chain_pair_iptm": pm}
                cf = {"atom_chain_ids": [a["chain"] for a in atoms], "atom_plddts": [88.0] * len(atoms), "token_chain_ids": ["B"], "pae": [[1.0]]}
                (out_dir / f"{job_name}_summary_confidences.json").write_text(json.dumps(sm), encoding="utf-8")
                (out_dir / f"{job_name}_confidences.json").write_text(json.dumps(cf), encoding="utf-8")
                return cp, sm, cf

        orig_rel = m1a._release_af3_runner

        def _track_rel(r):
            if getattr(r, "_model_params", None) is not None:
                tracker["live"] = max(0, tracker["live"] - 1)
            orig_rel(r)

        def _mock_score_cofold(*, design_id, context, raw_cif, summary, confidences, full_bare_atoms, out_norm_cif):
            is_7a = "7a_ctl" in str(raw_cif.name).lower()
            is_s2 = "_s4_a3g3f_s2" in str(raw_cif.name).lower()
            g_ip = 0.08 if is_7a else (float(s2_iptm_val) if is_s2 else 0.86)
            return {
                "glyco_ipTM": g_ip, "protein_ipTM": 0.12, "ipsae_glycan_min": 0.05 if is_7a else 0.70,
                "m1_n624_gly_c45": 0 if is_7a else 30, "m1_sushi4_c45": 2, "glyco_stereo_ok": 1,
                "full_bare_clash_3A": 0, "binder_pLDDT": 88.0, "rg_norm": 2.1, "max_single_helix_frac": 0.10, "globularity_ok": 1,
            }

        args = SimpleNamespace(
            run=str(run_subdir), wt_gal3c_cif="", gal3c_msa_json=str(gal_json),
            full_bare_cif=str(fb_cif), full_bare_json=str(fb_json),
            jax_cache_dir=str(tmp_path / "jax_cache"),
            generations=generations, pop_size=3, elites=2, max_designable=18,
            gen3_gate_gen=gen3_gate_gen, no_gen3_stop_gate=False, seed=4301,
        )
        with patch.object(hall_pred, "AF3HotRunner", _MockRunner), patch.object(
            m1a, "_release_af3_runner", side_effect=_track_rel
        ), patch.object(
            m1a, "score_m1_a_cofold", side_effect=_mock_score_cofold
        ), patch.object(
            hall_score, "compute_plddt", return_value=0.88
        ):
            assert de.cmd_stage_de_m1a_gpu(args) == 0
            assert de.cmd_stage_report(args) == 0

        assert tracker["peak"] == 1 and tracker["live"] == 0
        assert tracker["buckets"] == [de.DE_M1A_SEARCH_BUCKETS, de.DE_M1A_FULL994_BUCKETS]
        return (
            json.loads((run_subdir / "de_m1a_report.json").read_text(encoding="utf-8")),
            gb.read_tsv(run_subdir / "de_m1a_generations.tsv"),
            gb.read_tsv(run_subdir / "de_m1a_summary.tsv"),
            gb.read_tsv(run_subdir / "de_m1a_promoted.tsv"),
        )

    # (a) Passing run: 2 gens + final validation; g01_c01 rejected on bare_S4_ipTM=0.25 >= 0.20!
    rep_a, gens_a, summ_a, prom_a = _run_e2e(tmp_path / "run_pass", generations=2, gen3_gate_gen=3, s2_iptm_val=0.84)
    g1_c1 = [r for r in gens_a if r["design_id"] == "WT_LECTIN-Gal3C-DE_g01_c01"][0]
    assert g1_c1["hard_rejected"] == "1"
    assert all(r["design_id"] != "WT_LECTIN-Gal3C-DE_g01_c01" for r in summ_a)
    assert rep_a["counts"]["passing_elites"] == 2
    assert len(summ_a) == 4  # 2 elites + WT + 7A_ctl
    assert len(prom_a) == 4

    # (b) Gen-3 stop gate halts early at Gen 3 when seed=2 drops to 0.60 < 0.80 (never runs Gen 4..5!)
    rep_b, gens_b, _, _ = _run_e2e(tmp_path / "run_gen3_stop", generations=5, gen3_gate_gen=3, s2_iptm_val=0.60)
    assert rep_b["search_meta"]["stopped_at_gen3"] is True
    assert rep_b["gen3_gate"]["gen3_gate_passed"] is False
    assert max(int(r["generation"]) for r in gens_b) == 3


def test_dry_check_bash_syntax_ast_attrs_and_privacy_audit(tmp_path: Path) -> None:
    """Verify `--dry-check`, `bash -n`, zero missing imported attributes, and zero privacy leaks."""
    assert de.main(["--dry-check", "--run", str(tmp_path / "run")]) == 0

    p_sh = subprocess.run(["bash", "-n", str(SERVER_SH)], capture_output=True, text=True)
    assert p_sh.returncode == 0, p_sh.stderr

    src = (DESIGN_DIR / "n624_wave10_de_m1a.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    mods = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for a in node.names:
                alias = a.asname or a.name
                if hasattr(de, alias):
                    mods[alias] = getattr(de, alias)
        elif isinstance(node, ast.ImportFrom) and node.module:
            for a in node.names:
                alias = a.asname or a.name
                if hasattr(de, alias):
                    mods[alias] = getattr(de, alias)
    missing = [
        (node.lineno, f"{node.value.id}.{node.attr}")
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id in mods
        and not hasattr(mods[node.value.id], node.attr)
    ]
    assert missing == [], f"Missing imported attributes: {missing}"

    p_priv = subprocess.run(
        [
            sys.executable, str(ARGON_AUDIT), "--check-privacy",
            str(DESIGN_DIR / "n624_wave10_de_m1a.py"),
            str(SERVER_SH),
            str(REPO_ROOT / "tests" / "test_n624_wave10_de_m1a.py"),
        ],
        capture_output=True, text=True,
    )
    assert p_priv.returncode == 0, f"privacy audit failed:\n{p_priv.stdout}\n{p_priv.stderr}"
