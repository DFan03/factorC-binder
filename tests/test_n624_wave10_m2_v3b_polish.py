"""Unit tests for Wave 10 Track A-v3B Step A -> Gated Step B Polish & Orthogonal Validation."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DESIGN_DIR = REPO_ROOT / "scripts" / "design"
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
COLAB_DIR = REPO_ROOT / "scripts" / "colab"
for _p in (str(DESIGN_DIR), str(HALL_DIR), str(COLAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_common as cc  # noqa: E402
import n624_wave10_dryrun as w10  # noqa: E402
import n624_wave10_m2_v3b as v3b  # noqa: E402
import n624_wave10_m2_v3b_polish as pol  # noqa: E402
import n624_wave10_recovery_dryrun as rec  # noqa: E402
import prep_m2_sushi345_crop as prep_m2  # noqa: E402
from af3_hall import scoring as hall_score  # noqa: E402

ARGON_AUDIT = REPO_ROOT / "agents" / "argon-reviewer" / "tools" / "argon_audit.py"
SERVER_SH = REPO_ROOT / "scripts" / "server" / "run_n624_wave10_m2_v3b_polish.sh"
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


def test_step_a_12_bb_priority_selection_deep_mpnn_dedup_and_round_robin() -> None:
    """Verify 12-BB selection (4 golden + 4 untested cb+term + 4 untested high-BSA), deep MPNN dedup, and 073/099 round-robin cap."""
    base = "SKEEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAEQ"

    def _gate(bb: str, cb: int, dok: int, anc: float, s4: float, d624: float) -> dict:
        return {
            "design_id": bb,
            "parent_backbone_id": bb,
            "binder_len": len(base),
            "step1_cb_pass": cb,
            "directed_term_ok": dok,
            "directed_term_tier1": int(dok and d624 <= 28.0),
            "anchor_bsa": anc,
            "sushi4_bsa": s4,
            "m2_v3b_gates_pass": int(cb and dok and anc >= 1200 and s4 >= 450),
            "full_bare_clash_3A": 0,
            "a3g3f_glycan_clash_3A": 0,
            "d_term_n624_glycent": d624,
            "complex_pdb": f"/fake/{bb}.pdb",
        }

    gates = [
        # 4 golden Wave-2 BBs (already tested in shortlist!)
        _gate("v3b_s4s5_073", 1, 1, 1480.0, 620.0, 29.0),
        _gate("v3b_s4s5_099", 1, 1, 1410.0, 580.0, 31.0),
        _gate("v3b_s4s5_078", 1, 1, 1390.0, 570.0, 27.5),
        _gate("v3b_s4s5_089", 1, 1, 1360.0, 560.0, 30.0),
        # Another tested BB that should NOT displace untested BBs
        _gate("v3b_s4s5_010", 1, 1, 1900.0, 800.0, 24.0),
        # 4 untested cb + directed_term_ok BBs
        _gate("v3b_s4s5_101", 1, 1, 1300.0, 520.0, 31.2),
        _gate("v3b_s4s5_102", 1, 1, 1290.0, 510.0, 30.8),
        _gate("v3b_s4s5_103", 1, 1, 1280.0, 500.0, 27.0),
        _gate("v3b_s4s5_104", 1, 1, 1270.0, 490.0, 29.5),
        # 6 untested cb-only high-BSA BBs (top 4 should fill slots 9..12)
        _gate("v3b_s4s5_111", 1, 0, 1750.0, 700.0, 36.0),
        _gate("v3b_s4s5_112", 1, 0, 1680.0, 650.0, 37.0),
        _gate("v3b_s4s5_113", 1, 0, 1620.0, 620.0, 35.0),
        _gate("v3b_s4s5_114", 1, 0, 1590.0, 600.0, 35.5),
        _gate("v3b_s4s5_115", 1, 0, 1150.0, 400.0, 38.0),
        _gate("v3b_s4s5_116", 0, 1, 1950.0, 850.0, 23.0),  # cb_fail -> excluded
    ]
    shortlist = [
        {"parent_backbone_id": "v3b_s4s5_073"},
        {"parent_backbone_id": "v3b_s4s5_099"},
        {"parent_backbone_id": "v3b_s4s5_078"},
        {"parent_backbone_id": "v3b_s4s5_089"},
        {"parent_backbone_id": "v3b_s4s5_010"},
    ]
    picked = pol.select_step_a_priority_bbs(gates, shortlist, max_bbs=12)
    ids = [r["parent_backbone_id"] for r in picked]
    assert len(ids) == 12
    # Golden 4 first in exact priority order (073, 099, 078, 089)
    assert ids[:4] == ["v3b_s4s5_073", "v3b_s4s5_099", "v3b_s4s5_078", "v3b_s4s5_089"]
    # Next 4 are ALL untested cb + directed_term_ok BBs
    assert set(ids[4:8]) == {"v3b_s4s5_101", "v3b_s4s5_102", "v3b_s4s5_103", "v3b_s4s5_104"}
    # Final 4 are top untested cb high-BSA BBs (115 & tested 010 & cb-fail 116 excluded)
    assert set(ids[8:12]) == {"v3b_s4s5_111", "v3b_s4s5_112", "v3b_s4s5_113", "v3b_s4s5_114"}

    # Deep hybrid MPNN deduplication across temperatures/models AND Wave-2 seen seqs
    base = "SKEEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAEQ"
    aas = "DEFGHIKLMNQRTVWY"
    mk = lambda idx, aa: base[:idx] + aa + base[idx + 1 :]
    w2_seen = {mk(0, "D"), mk(1, "E")}
    sol10 = [{"sequence": mk(0, "D"), "conf": 0.60}, {"sequence": mk(2, "F"), "conf": 0.55}, {"sequence": "C" + base[1:], "conf": 0.99}, {"sequence": mk(3, "G"), "conf": 0.50}]
    sol15 = [{"sequence": mk(2, "F"), "conf": 0.58}, {"sequence": mk(4, "H"), "conf": 0.54}, {"sequence": "P" + base[1:], "conf": 0.99}]
    van10 = [{"sequence": mk(1, "E"), "conf": 0.61}, {"sequence": mk(5, "I"), "conf": 0.52}, {"sequence": "NAS" + base[3:], "conf": 0.99}]
    van15 = [{"sequence": mk(6, "K"), "conf": 0.51}, {"sequence": "A" * 25 + base[25:], "conf": 0.99}, {"sequence": mk(7, "L"), "conf": 0.49}]

    merged = pol.merge_deep_hybrid_mpnn_pools(
        bb_row=picked[0],
        pools=[
            ("stepa_sol_t010", "sa_s10_", 1, sol10),
            ("stepa_sol_t015", "sa_s15_", 2, sol15),
            ("stepa_van_t010", "sa_v10_", 3, van10),
            ("stepa_van_t015", "sa_v15_", 4, van15),
        ],
        exclude_seqs=w2_seen,
        keep_per_bb=12,
    )
    seqs = [r["sequence"] for r in merged]
    assert len(seqs) == 6  # exact 6 novel clean unique sequences across 4 pools
    assert len(set(seqs)) == 6
    assert not (set(seqs) & w2_seen)
    assert all(r["hygiene_000_ok"] == 1 for r in merged)
    # All 4 temperature/model pools represented
    assert {r["sequence_track"] for r in merged} == {"stepa_sol_t010", "stepa_sol_t015", "stepa_van_t010", "stepa_van_t015"}

    # Round-robin cap across 12 BBs (12 seqs each = 144 -> cap 128 prioritizes 073 & 099 with 11 each while later BBs get 10-11)
    by_bb = [(bb, [{"design_id": f"{bb}_s{k}", "parent_backbone_id": bb} for k in range(12)]) for bb in ids]
    capped = pol.round_robin_cap_by_bb(by_bb, max_total=128)
    assert len(capped) == 128
    counts = {bb: sum(1 for r in capped if r["parent_backbone_id"] == bb) for bb in ids}
    assert counts["v3b_s4s5_073"] == 11 and counts["v3b_s4s5_099"] == 11
    assert min(counts.values()) == 10 and max(counts.values()) == 11


def test_primary_glycan_guard_rejects_bare_n624_decoys_and_step_a_branching() -> None:
    """Verify mandatory a3g3f_glycan_clash_3A == 0 guard rejects 095_sol1-style decoys, plus Step-A skip vs Step-B trigger."""
    seq_a = "SKEEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAEQ"
    seq_b = "SREEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAER"
    seq_c = "SDEEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAED"

    primary_rows = [
        # 095_sol1-style bare-N624 decoy: high ipTM/ipSAE and bridge contacts, BUT clashes N624 A3G3F glycan -> MUST BE REJECTED!
        {
            "design_id": "v3b_s4s5_095_sol1", "parent_backbone_id": "v3b_s4s5_095", "sequence": seq_a,
            "m2_sushi4_c45": 18, "m2_sushi5c_c45": 14, "holo_loop_clash_25A": 0, "a3g3f_glycan_clash_3A": 12,
            "primary_ipTM": 0.89, "primary_ipSAE": 0.61, "primary_pass": 0, "d_term_n624_glycent": 24.0, "d_term_n523_ca": 40.0,
        },
        # Backside decoy (s4==0) -> MUST BE REJECTED!
        {
            "design_id": "v3b_s4s5_088_sol1", "parent_backbone_id": "v3b_s4s5_088", "sequence": seq_b,
            "m2_sushi4_c45": 0, "m2_sushi5c_c45": 22, "holo_loop_clash_25A": 0, "a3g3f_glycan_clash_3A": 0,
            "primary_ipTM": 0.86, "primary_ipSAE": 0.54, "primary_pass": 0, "d_term_n624_glycent": 28.0, "d_term_n523_ca": 42.0,
        },
        # Golden Wave-2 hit 073_sol6 (glycan-clean bridge hit)
        {
            "design_id": "v3b_s4s5_073_sol6", "parent_backbone_id": "v3b_s4s5_073", "sequence": seq_a,
            "m2_sushi4_c45": 14, "m2_sushi5c_c45": 10, "holo_loop_clash_25A": 0, "a3g3f_glycan_clash_3A": 0,
            "primary_ipTM": 0.85, "primary_ipSAE": 0.44, "primary_pass": 1, "d_term_n624_glycent": 30.5, "d_term_n523_ca": 43.0,
        },
        # Second distinct-BB d624 <= 32.5 A glycan-clean bridge hit
        {
            "design_id": "v3b_s4s5_099_sa_s10_1", "parent_backbone_id": "v3b_s4s5_099", "sequence": seq_b,
            "m2_sushi4_c45": 12, "m2_sushi5c_c45": 8, "holo_loop_clash_25A": 0, "a3g3f_glycan_clash_3A": 0,
            "primary_ipTM": 0.72, "primary_ipSAE": 0.51, "primary_pass": 1, "d_term_n624_glycent": 27.5, "d_term_n523_ca": 41.0,
        },
        # Third BB with d624 > 32.5 A (should rank behind 099 for Step B seed #2)
        {
            "design_id": "v3b_s4s5_111_sa_s10_1", "parent_backbone_id": "v3b_s4s5_111", "sequence": seq_c,
            "m2_sushi4_c45": 11, "m2_sushi5c_c45": 7, "holo_loop_clash_25A": 0, "a3g3f_glycan_clash_3A": 0,
            "primary_ipTM": 0.80, "primary_ipSAE": 0.48, "primary_pass": 1, "d_term_n624_glycent": 36.0, "d_term_n523_ca": 48.0,
        },
    ]

    ctld_in = pol.select_step_a_ctld_inputs(primary_rows, max_bbs=12)
    # 095_sol1 (glycan clash) and 088_sol1 (s4==0) are STRICTLY excluded; remaining 3 ranked by ipSAE desc!
    assert [r["design_id"] for r in ctld_in] == [
        "v3b_s4s5_099_sa_s10_1",
        "v3b_s4s5_111_sa_s10_1",
        "v3b_s4s5_073_sol6",
    ]

    # Case A: >= 2 distinct BBs pass direct CTLD -> skip_step_b == True!
    ctld_two_pass = [
        {**primary_rows[2], "ctld_comp_ipTM": 0.78, "fusion_ctld_c45": 0, "full_bare_clash_3A": 0, "anchor_align_rmsd": 0.55},
        {**primary_rows[3], "ctld_comp_ipTM": 0.74, "fusion_ctld_c45": 0, "full_bare_clash_3A": 2, "anchor_align_rmsd": 0.62},
    ]
    dec_skip = pol.evaluate_step_a_decision(primary_rows, ctld_two_pass, min_direct_pass_bbs=2)
    assert dec_skip["skip_step_b"] is True
    assert dec_skip["n_direct_pass_bbs"] == 2
    assert dec_skip["step_b_seeds"] == []

    # Case B: < 2 direct CTLD passers (only 1 passes, or 073 has CTLD contacts) -> skip_step_b == False & picks 073 + 099 (d624<=32.5)!
    ctld_one_pass = [
        {**primary_rows[2], "ctld_comp_ipTM": 0.65, "fusion_ctld_c45": 5, "full_bare_clash_3A": 0, "anchor_align_rmsd": 0.55},
        {**primary_rows[3], "ctld_comp_ipTM": 0.74, "fusion_ctld_c45": 0, "full_bare_clash_3A": 2, "anchor_align_rmsd": 0.62},
    ]
    dec_run_b = pol.evaluate_step_a_decision(primary_rows, ctld_one_pass, min_direct_pass_bbs=2)
    assert dec_run_b["skip_step_b"] is False
    assert dec_run_b["n_direct_pass_bbs"] == 1
    assert [s["design_id"] for s in dec_run_b["step_b_seeds"]] == ["v3b_s4s5_073_sol6", "v3b_s4s5_099_sa_s10_1"]


def test_step_b_3state_config_loss_signs_and_step15_breaker(tmp_path: Path) -> None:
    """Verify exact 3-state af3_hall config (`ctld_exclude_ranges=[[549,726]]`, `fixed_eval_seed=17`, loss signs) & Step-15 breaker."""
    seq = "SKEEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAEQ"
    cfg = pol.build_step_b_af3_hall_config(
        design_id="v3b_s4s5_073_sol6_hall",
        binder_seq=seq,
        s4s5_178_seq="A" * 178,
        ctld_316_seq="A" * 316,
        full_bare_json=tmp_path / "fb.json",
        full_bare_cif=tmp_path / "fb.cif",
        out_dir=tmp_path / "traj",
        jax_cache_dir=tmp_path / "jax",
        mcmc_seed=4101,
        steps=25,
        fixed_eval_seed=17,
    )
    assert cfg["fixed_eval_seed"] == 17
    assert cfg["steps"] == 25 and cfg["proposals_per_step"] == 1
    assert cfg["num_recycles"] == 3 and cfg["num_diffusion_samples"] == 1
    assert cfg["buckets"] == [256, 384, 512]
    assert cfg["mutation_rate"] == "2-1" and cfg["mutation_method"] == "blosum"
    assert cfg["exclude_aa"] == "CP" and cfg["forbid_sequon"] is True
    assert cfg["T_init"] == pytest.approx(0.03) and cfg["half_life"] == pytest.approx(15.0)
    assert cfg["lazy_bare_interval"] == 5
    assert cfg["ctld_res_range"] == [1, 138] and cfg["sushi4_res_range"] == [139, 201]
    assert cfg["ctld_s4_ref_range"] == [549, 611] and cfg["ctld_pred_s4_range"] == [139, 201]
    assert cfg["ctld_exclude_ranges"] == [[549, 726]]

    states = {s["name"]: s for s in cfg["states"]}
    assert list(states.keys()) == ["s4s5_primary", "ctld_comp", "homodimer"]
    assert states["s4s5_primary"]["weight"] == pytest.approx(0.6) and states["s4s5_primary"]["lazy"] is False
    assert states["s4s5_primary"]["losses"] == "protein_iptm,ipsae_min,plddt,solubility"
    assert states["s4s5_primary"]["loss_weights"] == "1.0,0.8,0.2,0.2"
    assert states["ctld_comp"]["weight"] == pytest.approx(1.0) and states["ctld_comp"]["lazy"] is False
    assert states["ctld_comp"]["losses"] == "protein_iptm,ipsae_min,arm2_ctld_pen,ctld_clash,sushi4_contact_loss"
    assert states["ctld_comp"]["loss_weights"] == "1.0,0.8,0.6,0.4,0.3"
    assert states["homodimer"]["weight"] == pytest.approx(-0.35) and states["homodimer"]["lazy"] is True
    assert states["homodimer"]["losses"] == "iptm" and states["homodimer"]["loss_weights"] == "1.0"

    # Verify exact loss signs in af3_hall.scoring.evaluate_multistate:
    # Higher primary/ctld ipTM & lower CTLD contacts & lower homodimer ipTM MUST LOWER total loss (higher J)!
    good_ctx = {
        "s4s5_primary": {"protein_iptm": 0.85, "ipsae_min": 0.50, "plddt": 0.88, "sol_loss": 0.10, "ctld_hv25": 0, "ctld_ca38": 0, "ctld_hv_buf": 0, "ctld_ca_buf": 0, "intact_clash_ok": 1},
        "ctld_comp": {"protein_iptm": 0.82, "ipsae_min": 0.48, "arm2_ctld_contacts": 0, "ctld_hv25": 0, "ctld_ca38": 0, "ctld_hv_buf": 0, "ctld_ca_buf": 0, "intact_clash_ok": 1, "sushi4_contacts": 16},
        "homodimer": {"iptm": 0.10, "ctld_hv25": 0, "ctld_ca38": 0, "ctld_hv_buf": 0, "ctld_ca_buf": 0, "intact_clash_ok": 1},
    }
    bad_ctld_ctx = {
        **good_ctx,
        "ctld_comp": {**good_ctx["ctld_comp"], "arm2_ctld_contacts": 15, "ctld_hv_buf": 10},
    }
    bad_homodimer_ctx = {
        **good_ctx,
        "homodimer": {**good_ctx["homodimer"], "iptm": 0.75},
    }
    ev_good = hall_score.evaluate_multistate(cfg["states"], {}, None, None, cfg, precomputed_state_ctx=good_ctx)
    ev_bad_ctld = hall_score.evaluate_multistate(cfg["states"], {}, None, None, cfg, precomputed_state_ctx=bad_ctld_ctx)
    ev_bad_hd = hall_score.evaluate_multistate(cfg["states"], {}, None, None, cfg, precomputed_state_ctx=bad_homodimer_ctx)
    assert ev_good["loss"] < ev_bad_ctld["loss"]
    assert ev_good["loss"] < ev_bad_hd["loss"]

    # Step-15 orthogonal seed=1 breaker
    assert pol.evaluate_step15_orthogonal_breaker({"ctld_comp_ipTM": 0.50, "fusion_ctld_c45": 0}) is True
    assert pol.evaluate_step15_orthogonal_breaker({"ctld_comp_ipTM": 0.44, "fusion_ctld_c45": 0}) is False
    assert pol.evaluate_step15_orthogonal_breaker({"ctld_comp_ipTM": 0.78, "fusion_ctld_c45": 1}) is False


def test_mocked_e2e_step_a_b_c_and_step15_abort_and_argon_audit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Mocked-AF3 end-to-end test: Stage A -> Stage B (1 seed passes Step 15 -> 25, 1 aborts at Step 15) -> Stage C -> Argon audit."""
    if not FULL_BARE_CIF.exists() or not ARM2_CIF.exists():
        pytest.skip("full_bare_model.cif or arm2_a3g3f_model.cif not staged locally")

    fb_atoms = cc.parse_struct_heavy_atoms(FULL_BARE_CIF)
    fb_seq = _extract_fb_seq(fb_atoms)
    fb_json = tmp_path / "fb.json"
    fb_json.write_text(
        json.dumps({"sequences": [{"protein": {"id": "A", "sequence": fb_seq, "unpairedMsa": f">q\n{fb_seq}\n", "pairedMsa": "", "templates": []}}]}),
        encoding="utf-8",
    )

    void_c = np.asarray(prep_m2.POCKET4_VOID_CENTER, dtype=np.float64)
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

    pt_s4 = _find_pt((v3b.FB_S4_RANGE,))
    pt_s5 = _find_pt(v3b.FB_S5_CORE_RANGES)
    ctld_pt = next(np.asarray(a["xyz"], dtype=np.float64) for a in fb_atoms if a["chain"] == "A" and int(a["resnum"]) == 450)

    def _binder_atoms(seq: str, mode: str = "bridge") -> list[dict]:
        out = []
        base = void_c if mode != "far" else (void_c + np.array([60.0, 0.0, 0.0]))
        for i in range(len(seq)):
            if mode == "bridge" and i < 5:
                ca = pt_s4 + np.array([0.04 * i, 0.0, 0.0])
            elif mode == "bridge" and i < 10:
                ca = pt_s5 + np.array([0.04 * (i - 5), 0.0, 0.0])
            elif mode == "ctld_hit" and i < 5:
                ca = ctld_pt + np.array([3.6 + 0.04 * i, 0.0, 0.0])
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

    seq_073 = "SKEEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAEQ"
    seq_099 = "SREEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAER"
    seq_073_new = "SKEEVLKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAEQ"
    seq_099_new = "SREEVLKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAER"
    seq_073_hall = "SKEEFLKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAEQ"

    # Build minimal Wave-2 run fixture
    w2_run = tmp_path / "wave2"
    (w2_run / "v3b" / "mpnn_in").mkdir(parents=True)
    for bb in ("v3b_s4s5_073", "v3b_s4s5_099"):
        (w2_run / "v3b" / "mpnn_in" / f"{bb}.pdb").write_text("END\n", encoding="utf-8")
    w10.write_lineage_tsv(
        w2_run / "v3b" / "m2_v3b_gates.tsv",
        [
            {"design_id": "v3b_s4s5_073", "parent_backbone_id": "v3b_s4s5_073", "binder_len": len(seq_073), "step1_cb_pass": 1, "directed_term_ok": 1, "directed_term_tier1": 0, "anchor_bsa": 1480.0, "sushi4_bsa": 620.0, "m2_v3b_gates_pass": 1, "full_bare_clash_3A": 0, "a3g3f_glycan_clash_3A": 0, "d_term_n624_glycent": 30.0, "complex_pdb": str(w2_run / "v3b" / "mpnn_in" / "v3b_s4s5_073.pdb")},
            {"design_id": "v3b_s4s5_099", "parent_backbone_id": "v3b_s4s5_099", "binder_len": len(seq_099), "step1_cb_pass": 1, "directed_term_ok": 1, "directed_term_tier1": 1, "anchor_bsa": 1410.0, "sushi4_bsa": 590.0, "m2_v3b_gates_pass": 1, "full_bare_clash_3A": 0, "a3g3f_glycan_clash_3A": 0, "d_term_n624_glycent": 27.0, "complex_pdb": str(w2_run / "v3b" / "mpnn_in" / "v3b_s4s5_099.pdb")},
        ],
    )
    # Seed Wave-2 primary triage with 073_sol6 CIF
    w2_cif_073 = w2_run / "v3b" / "af3_primary" / "v3b_s4s5_073_sol6_primary_s1_model.cif"
    _write_minimal_cif(w2_cif_073, _target_atoms_for_seq(fb_seq[548:726]) + _binder_atoms(seq_073, mode="bridge"))
    w10.write_lineage_tsv(
        w2_run / "v3b" / "m2_v3b_primary_triage.tsv",
        [{
            **w10.make_lineage_fields(module_role="M2_V3B_PRIMARY", parent_backbone_id="v3b_s4s5_073", sequence_track="sol", seq=seq_073),
            "design_id": "v3b_s4s5_073_sol6", "active_arm": v3b.ARM_V3B,
            "primary_ipTM": 0.85, "primary_ipSAE": 0.44, "primary_binder_pLDDT": 86.0,
            "m2_sushi4_c45": 15, "m2_sushi5c_c45": 15, "m2_lccl_c45": 0, "fusion_ctld_c45": 0,
            "glycan_c45": 0, "holo_loop_clash_25A": 0, "primary_cif": str(w2_cif_073), "primary_pass": 1,
        }],
    )

    # Stub MPNN to return novel clean sequences for 073 & 099
    def _fake_mpnn(**kw):
        seq_out = seq_073_new if "073" in str(kw["pdb_path"]) else seq_099_new
        return [{"sequence": seq_out, "conf": 0.52, "struct_pdb": str(kw["pdb_path"])}]

    monkeypatch.setattr(pol, "_run_mpnn_model_temp", _fake_mpnn)

    class _MockRunner:
        def predict_json(self, payload, out_dir, job_name):
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            is_ctl = "_r5_ctl" in job_name
            is_apo = "_apo_" in job_name
            is_hd = "_homodimer_" in job_name
            b_ent = next((e["protein"] for e in payload["sequences"] if "protein" in e and e["protein"]["id"] == "B"), None)
            a_ent = next((e["protein"] for e in payload["sequences"] if "protein" in e and e["protein"]["id"] == "A"), None)
            b_seq = b_ent["sequence"] if b_ent else seq_073
            # In Stage A CTLD, make 099 fail CTLD so Stage B is triggered (<2 direct pass BBs),
            # and in Stage B Step-15 make 099_hall abort at Step 15 while 073_hall passes to Step 25!
            is_099_ctld_fail = ("099" in job_name) and ("ctld" in job_name)
            if is_apo or is_hd:
                atoms_out = _binder_atoms(b_seq, mode="bridge")
            elif is_ctl:
                atoms_out = _target_atoms_for_seq(a_ent["sequence"]) + _binder_atoms(b_seq, mode="far")
            elif is_099_ctld_fail:
                atoms_out = _target_atoms_for_seq(a_ent["sequence"]) + _binder_atoms(b_seq, mode="ctld_hit")
            else:
                atoms_out = _target_atoms_for_seq(a_ent["sequence"]) + _binder_atoms(b_seq, mode="bridge")
            cif_p = out_dir / f"{job_name}_model.cif"
            _write_minimal_cif(cif_p, atoms_out)
            if is_hd:
                sm, chains = {"iptm": 0.11, "ptm": 0.86}, ["A", "A", "B", "B"]
            elif is_apo:
                sm, chains = {"iptm": 0.0, "ptm": 0.88}, ["B", "B", "B", "B"]
            else:
                ip = 0.12 if is_ctl else (0.38 if is_099_ctld_fail else 0.79)
                n_ch = len(payload["sequences"])
                pair_mat = [[0.0] * n_ch for _ in range(n_ch)]
                pair_mat[1] = [ip if j == 0 else (0.04 if j > 1 else 0.0) for j in range(n_ch)]
                pair_mat[0][1] = ip
                sm = {"iptm": ip, "ptm": 0.85, "chain_iptm": [ip, ip] + [0.04] * (n_ch - 2), "chain_pair_iptm": pair_mat}
                chains = ["A", "A", "A", "B", "B", "B"]
            pae_v = 25.0 if (is_ctl or is_099_ctld_fail) else 2.2
            pae = [[1.0 if chains[i] == chains[j] else pae_v for j in range(len(chains))] for i in range(len(chains))]
            cf = {"token_chain_ids": chains, "pae": pae, "atom_chain_ids": [a["chain"] for a in atoms_out], "atom_plddts": [86.5] * len(atoms_out)}
            (out_dir / f"{job_name}_summary_confidences.json").write_text(json.dumps(sm), encoding="utf-8")
            (out_dir / f"{job_name}_confidences.json").write_text(json.dumps(cf), encoding="utf-8")
            return cif_p, sm, cf

    runner = _MockRunner()
    run_dir = tmp_path / "polish_run"

    # Stage A
    args_a = pol.build_parser().parse_args([
        "--run", str(run_dir), "--wave2-run", str(w2_run),
        "--full-bare-cif", str(FULL_BARE_CIF), "--full-bare-json", str(fb_json),
        "--arm2-a3g3f-cif", str(ARM2_CIF), "stage_step_a_deep_mpnn_triage",
    ])
    assert pol.cmd_stage_step_a_deep_mpnn_triage(args_a, runner=runner) == 0
    dec_a = json.loads((run_dir / "polish" / "step_a_decision.json").read_text(encoding="utf-8"))
    assert dec_a["skip_step_b"] is False  # only 073 passed CTLD (1 < 2)
    assert dec_a["n_direct_pass_bbs"] == 1
    assert len(dec_a["step_b_seeds"]) == 2

    # Stage B with mocked af3_hall.mcmc.run tracking exact steps called per trajectory!
    mcmc_calls: list[tuple[str, int]] = []

    def _fake_mcmc(cfg, runner=None):
        tdir = Path(cfg["out_dir"])
        tdir.mkdir(parents=True, exist_ok=True)
        mcmc_calls.append((cfg["name"], int(cfg["steps"])))
        out_seq = seq_073_hall if "073" in cfg["name"] else cfg["binder_seq"]
        (tdir / "best_summary.json").write_text(json.dumps({"best_clean_sequence": out_seq}), encoding="utf-8")
        (tdir / "state.json").write_text(json.dumps({"step_done": int(cfg["steps"])}), encoding="utf-8")
        return tdir

    args_b = pol.build_parser().parse_args([
        "--run", str(run_dir), "--wave2-run", str(w2_run),
        "--full-bare-cif", str(FULL_BARE_CIF), "--full-bare-json", str(fb_json),
        "--arm2-a3g3f-cif", str(ARM2_CIF), "stage_step_b_af3_hall_polish",
    ])
    assert pol.cmd_stage_step_b_af3_hall_polish(args_b, runner=runner, mcmc_runner_fn=_fake_mcmc) == 0
    dec_b = json.loads((run_dir / "polish" / "step_b_decision.json").read_text(encoding="utf-8"))
    assert dec_b["skipped"] is False
    # 073 passed Step 15 -> resumed to Step 25; 099 aborted at Step 15 (NEVER ran Step 25)!
    by_traj = {t["parent_backbone_id"]: t for t in dec_b["trajectories"]}
    assert by_traj["v3b_s4s5_073"]["step15_aborted"] is False and by_traj["v3b_s4s5_073"]["steps_completed"] == 25
    assert by_traj["v3b_s4s5_099"]["step15_aborted"] is True and by_traj["v3b_s4s5_099"]["steps_completed"] == 15
    assert sum(1 for name, st in mcmc_calls if "099" in name and st == 25) == 0
    assert sum(1 for name, st in mcmc_calls if "073" in name and st == 25) == 1

    # Stage C1 full_val (produces 1 passing survivor + 2 matched *_r5_ctl)
    args_c = pol.build_parser().parse_args([
        "--run", str(run_dir), "--wave2-run", str(w2_run),
        "--full-bare-cif", str(FULL_BARE_CIF), "--full-bare-json", str(fb_json),
        "--arm2-a3g3f-cif", str(ARM2_CIF), "stage_step_c_full_val",
    ])
    assert pol.cmd_stage_step_c_full_val(args_c, runner=runner) == 0
    val_rows = v3b.gb.read_tsv(run_dir / "polish" / "m2_v3b_pre_reglyco.tsv")
    assert len(val_rows) == 3 and sum(int(r["is_ctl"]) for r in val_rows) == 2

    # Stage report + dry_check + bash -n + privacy audit
    assert pol.main(["--dry-check", "--run", str(run_dir)]) == 0
    assert pol.main(["--run", str(run_dir), "--wave2-run", str(w2_run), "stage_report"]) == 0
    rep = json.loads((run_dir / "m2_v3b_polish_report.json").read_text(encoding="utf-8"))
    assert rep["counts"]["step_a_priority_bbs"] == 2
    assert rep["counts"]["step_b_polished"] == 2

    p_sh = subprocess.run(["bash", "-n", str(SERVER_SH)], capture_output=True, text=True)
    assert p_sh.returncode == 0, p_sh.stderr

    p_priv = subprocess.run(
        [
            sys.executable, str(ARGON_AUDIT), "--check-privacy",
            str(DESIGN_DIR / "n624_wave10_m2_v3b_polish.py"),
            str(SERVER_SH),
        ],
        capture_output=True, text=True,
    )
    assert p_priv.returncode == 0, f"privacy audit failed:\n{p_priv.stdout}\n{p_priv.stderr}"


def test_compute_primary_glycan_guard_step_b_autoskip_and_stage_c_argon_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Kabsch primary glycan guard catches <3 A sugar clash, Stage B auto-skips when skip_step_b=True, and Stage C reglyco passes Argon audit."""
    if FULL_BARE_CIF.exists() and ARM2_CIF.exists():
        fb_atoms = cc.parse_struct_heavy_atoms(FULL_BARE_CIF)
        arm2_atoms = cc.parse_struct_heavy_atoms(ARM2_CIF)
        # Project a real A3G3F sugar atom into full_bare frame via Sushi4 CA alignment
        fb_ca = {int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64) for a in fb_atoms if a["chain"] == "A" and a["atom"] == "CA"}
        a2_ca = {int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64) for a in arm2_atoms if a["chain"] == "A" and a["atom"] == "CA" and cc.ARM2_S4_RANGE[0] <= int(a["resnum"]) <= cc.ARM2_S4_RANGE[1]}
        rot_g, trans_g, _ = cc.kabsch_align(
            np.asarray([a2_ca[r] for r in range(cc.ARM2_S4_RANGE[0], cc.ARM2_S4_RANGE[1] + 1)], dtype=np.float64),
            np.asarray([fb_ca[r] for r in range(v3b.FB_S4_RANGE[0], v3b.FB_S4_RANGE[1] + 1)], dtype=np.float64),
        )
        sug_pt = next(np.asarray(a["xyz"], dtype=np.float64) for a in arm2_atoms if a["chain"] == "C") @ rot_g + trans_g
        s4s5_holo = [dict(a, resnum=int(a["resnum"]) - 549 + 1) for a in fb_atoms if a["chain"] == "A" and 549 <= int(a["resnum"]) <= 726]
        b_clash = [{"group": "ATOM", "chain": "B", "resnum": 1, "comp": "ALA", "atom": "CA", "el": "C", "xyz": sug_pt + np.array([1.5, 0.0, 0.0])}]
        cif_cl = tmp_path / "gly_clash.cif"
        _write_minimal_cif(cif_cl, s4s5_holo + b_clash)
        gg = pol.compute_primary_glycan_guard(cif_cl, fb_atoms, arm2_atoms)
        assert gg["a3g3f_glycan_clash_3A"] >= 1

    # Stage B auto-skip when step_a_decision.json has skip_step_b == True (zero MCMC or AF3 calls!)
    seq1 = "SKEEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAEQ"
    seq2 = "SREEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAER"
    skip_run = tmp_path / "skip_run"
    (skip_run / "polish" / "step_a").mkdir(parents=True)
    w10.write_lineage_tsv(
        skip_run / "polish" / "step_a" / "step_a_ctld_triage.tsv",
        [
            {"design_id": "bb1_s1", "parent_backbone_id": "bb1", "sequence": seq1, "ctld_comp_ipTM": 0.78, "ctld_comp_ipSAE": 0.45, "fusion_ctld_c45": 0, "holo_loop_clash_25A": 0, "a3g3f_glycan_clash_3A": 0, "full_bare_clash_3A": 0, "m2_sushi4_c45": 12, "m2_sushi5c_c45": 8, "directed_term_ok": 1},
            {"design_id": "bb2_s1", "parent_backbone_id": "bb2", "sequence": seq2, "ctld_comp_ipTM": 0.75, "ctld_comp_ipSAE": 0.42, "fusion_ctld_c45": 0, "holo_loop_clash_25A": 0, "a3g3f_glycan_clash_3A": 0, "full_bare_clash_3A": 0, "m2_sushi4_c45": 11, "m2_sushi5c_c45": 7, "directed_term_ok": 1},
        ],
    )
    (skip_run / "polish" / "step_a_decision.json").write_text(
        json.dumps({"skip_step_b": True, "n_direct_pass_bbs": 2, "step_b_seeds": []}), encoding="utf-8"
    )
    args_skip = pol.build_parser().parse_args(["--run", str(skip_run), "stage_step_b_af3_hall_polish"])
    assert pol.cmd_stage_step_b_af3_hall_polish(args_skip, runner=None, mcmc_runner_fn=lambda *a, **k: (_ for _ in ()).throw(AssertionError("MCMC must not run!"))) == 0
    dec_skip = json.loads((skip_run / "polish" / "step_b_decision.json").read_text(encoding="utf-8"))
    assert dec_skip["skipped"] is True and dec_skip["selected_ids"] == ["bb1_s1", "bb2_s1"]

    # Stage C reglyco promotion -> Argon audit ACCEPTED (exit 0) on 2 passing distinct-BB candidates + 2 matched *_r5_ctl
    ctl1 = rec.make_clean_scrambled_control(seq1, "p_ctl1")
    ctl2 = rec.make_clean_scrambled_control(seq2, "p_ctl2")

    def _mk_pre(did: str, bb: str, seq: str, is_ctl: int) -> dict:
        hyg = w10.count_seq_hygiene(seq)
        return {
            **w10.make_lineage_fields(module_role="M2_V3B_VAL", parent_backbone_id=bb, sequence_track="scrambled_ctl" if is_ctl else "v3b_polish", parent_wt_id=bb, oracle_seed="1" if is_ctl else "1,2,3", seq=seq),
            "design_id": did, "active_arm": v3b.ARM_V3B, "is_ctl": is_ctl, **hyg,
            "primary_ipTM": 0.11 if is_ctl else 0.82, "primary_ipSAE": 0.01 if is_ctl else 0.48,
            "ctld_comp_ipTM": 0.12 if is_ctl else 0.78, "ctld_comp_ipSAE": 0.01 if is_ctl else 0.44,
            "glyco_s1_ipTM": 0.10 if is_ctl else 0.77, "glyco_3seed_mean_ipTM": 0.10 if is_ctl else 0.75, "glyco_3seed_min_ipTM": 0.10 if is_ctl else 0.72,
            "ipSAE": 0.01 if is_ctl else 0.44, "binder_pLDDT": 86.0,
            "m2_sushi4_c45": 0 if is_ctl else 12, "m2_sushi5c_c45": 0 if is_ctl else 9, "m2_lccl_c45": 0,
            "fusion_ctld_c45": 0, "fusion_ctld_c45_3seed_max": 0, "full_bare_clash_3A": 0, "full_bare_clash_3A_3seed_max": 0,
            "a3g3f_glycan_clash_3A": 0, "a3g3f_glycan_clash_3A_3seed_max": 0, "holo_loop_clash_25A": 0, "holo_loop_clash_25A_3seed_max": 0,
            "anchor_align_rmsd": 0.45, "anchor_align_rmsd_3seed_max": 0.50, "anchor_bsa": 0.0 if is_ctl else 1340.0,
            "apo_pLDDT": 85.0, "apo_ca_rmsd": 0.72, "apo_monomer_ok": 1, "homodimer_ipTM": 0.11,
            "rg_norm": 2.25, "n_ss_segments": 3, "max_single_helix_frac": 0.38, "globularity_ok": 1,
            "term_rasa_complex": 0.65, "d_term_n624_glycent": 29.5, "d_term_glycent": 29.5, "d_term_n523_ca": 42.0,
            "directed_term_ok": 1, "reglyco_n624_accept": "", "reglyco_n523_accept": "", "reglyco_both_ok": "",
        }

    c_run = tmp_path / "c_run"
    w10.write_lineage_tsv(
        c_run / "polish" / "m2_v3b_pre_reglyco.tsv",
        [_mk_pre("d1", "bb1", seq1, 0), _mk_pre("d2", "bb2", seq2, 0), _mk_pre("d1_r5_ctl", "bb1", ctl1, 1), _mk_pre("d2_r5_ctl", "bb2", ctl2, 1)],
    )
    monkeypatch.setattr(
        rec,
        "_run_reglyco_on_m2_rows",
        lambda rows, **kw: [
            {**r, "reglyco_n624_accept": "" if int(r["is_ctl"]) else 0.92, "reglyco_n523_accept": "" if int(r["is_ctl"]) else 0.99, "reglyco_both_ok": "" if int(r["is_ctl"]) else 1}
            for r in rows
        ],
    )
    args_rg = pol.build_parser().parse_args(["--run", str(c_run), "stage_step_c_reglyco"])
    assert pol.cmd_stage_step_c_reglyco(args_rg) == 0

    res = subprocess.run(
        [
            sys.executable, str(ARGON_AUDIT),
            "--check-round", str(c_run / "m2_v3b_promoted.tsv"), "--profile", "m2_anchor", "--min-pass-count", "2",
            "--check-sequences", str(c_run / "m2_v3b_promoted.tsv"), "--name-col", "design_id", "--forbid-sequon", "--json",
        ],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, f"Argon audit failed:\n{res.stdout}\n{res.stderr}"
    assert json.loads(res.stdout)["verdict"] == "ACCEPTED"


def test_beta2_priority_bb_ids_099_e55_panel_all10_ctld_0clash_stage_c_and_non099_step_b(tmp_path: Path) -> None:
    """Verify --priority-bb-ids, E55{Q,S,T,D,A} 0/0/0 panel, all-10 099 CTLD eval, 0-clash-first Stage C, and non-099 Stage B seeds."""
    # 1) --priority-bb-ids selects exact Wave-2 BBs in exact given order & raises on unknown BB
    beta12 = [
        "v3b_s4s5_086", "v3b_s4s5_052", "v3b_s4s5_062", "v3b_s4s5_083",
        "v3b_s4s5_039", "v3b_s4s5_023", "v3b_s4s5_110", "v3b_s4s5_111",
        "v3b_s4s5_008", "v3b_s4s5_013", "v3b_s4s5_098", "v3b_s4s5_075",
    ]
    gates = [{"design_id": bb, "parent_backbone_id": bb, "step1_cb_pass": 1, "directed_term_ok": 1, "anchor_bsa": 1300.0} for bb in reversed(beta12)]
    gates.append({"design_id": "v3b_s4s5_073", "parent_backbone_id": "v3b_s4s5_073", "step1_cb_pass": 1, "directed_term_ok": 1, "anchor_bsa": 1800.0})
    picked = pol.select_step_a_priority_bbs(gates, [], priority_bb_ids=",".join(beta12), max_bbs=12)
    assert [r["parent_backbone_id"] for r in picked] == beta12
    assert all(r["step_a_priority_group"] == "explicit_priority_bb" for r in picked)
    with pytest.raises(ValueError, match="not found"):
        pol.select_step_a_priority_bbs(gates, [], priority_bb_ids="v3b_s4s5_086,v3b_s4s5_999")

    # 2) build_099_clash_fix_panel loads all 5 sisters + generates 5 0/0/0-verified E55{Q,S,T,D,A} mutants (asserting seq[54]=='E')
    # Build a 79-aa clean sequence with exact 'GLESGS' at 52..58 (idx0=54 == 'E')
    seq_099_parent = ("SKEEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREEL" + "GLESGS" + "HARKLLEKAEQSVTKLQDLKA")
    assert len(seq_099_parent) == 79 and seq_099_parent[54] == "E"
    assert w10.count_seq_hygiene(seq_099_parent)["hygiene_000_ok"] == 1

    panel_run = tmp_path / "prior_polish"
    panel_rows = [
        {"design_id": pol.PANEL_099_PARENT_ID, "parent_backbone_id": pol.PANEL_099_BB, "sequence": seq_099_parent, "primary_ipTM": 0.88, "primary_ipSAE": 0.43, "m2_sushi4_c45": 14, "m2_sushi5c_c45": 10, "holo_loop_clash_25A": 0, "a3g3f_glycan_clash_3A": 0},
    ]
    for i, sid in enumerate(pol.PANEL_099_SISTER_IDS):
        sis_seq = seq_099_parent[:i] + "R" + seq_099_parent[i + 1 :]
        panel_rows.append(
            {"design_id": sid, "parent_backbone_id": pol.PANEL_099_BB, "sequence": sis_seq, "primary_ipTM": 0.87, "primary_ipSAE": 0.38 - 0.01 * i, "m2_sushi4_c45": 13, "m2_sushi5c_c45": 9, "holo_loop_clash_25A": 0, "a3g3f_glycan_clash_3A": 0}
        )
    w10.write_lineage_tsv(panel_run / "polish" / "step_a" / "step_a_primary_triage.tsv", panel_rows)

    sisters, mutants = pol.build_099_clash_fix_panel(panel_run)
    assert len(sisters) == 5 and len(mutants) == 5
    assert [m["design_id"] for m in mutants] == [
        f"{pol.PANEL_099_PARENT_ID}_E55{aa}" for aa in ("Q", "S", "T", "D", "A")
    ]
    for m, aa in zip(mutants, ("Q", "S", "T", "D", "A")):
        assert m["sequence"][54] == aa
        assert m["hygiene_000_ok"] == 1
        assert m["force_ctld_eval"] == 1

    # 3) All 10 (5 sisters + 5 E55 mutants) 099 variants pass through select_step_a_ctld_inputs WITHOUT collapsing to 1 seq!
    beta_seq_1 = "SKEEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAEQ"
    beta_seq_2 = "SREEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAER"
    prim_all = [
        *sisters,
        *[{**m, "primary_ipTM": 0.86, "primary_ipSAE": 0.41, "m2_sushi4_c45": 14, "m2_sushi5c_c45": 10, "holo_loop_clash_25A": 0, "a3g3f_glycan_clash_3A": 0} for m in mutants],
        {"design_id": "v3b_s4s5_086_sa_s10_1", "parent_backbone_id": "v3b_s4s5_086", "sequence": beta_seq_1, "primary_ipTM": 0.72, "primary_ipSAE": 0.40, "m2_sushi4_c45": 12, "m2_sushi5c_c45": 8, "holo_loop_clash_25A": 0, "a3g3f_glycan_clash_3A": 0, "primary_pass": 1, "d_term_n624_glycent": 28.0, "d_term_n523_ca": 41.0},
        {"design_id": "v3b_s4s5_052_sa_s10_1", "parent_backbone_id": "v3b_s4s5_052", "sequence": beta_seq_2, "primary_ipTM": 0.64, "primary_ipSAE": 0.34, "m2_sushi4_c45": 11, "m2_sushi5c_c45": 7, "holo_loop_clash_25A": 0, "a3g3f_glycan_clash_3A": 0, "primary_pass": 1, "d_term_n624_glycent": 29.5, "d_term_n523_ca": 42.0},
    ]
    ctld_in = pol.select_step_a_ctld_inputs(prim_all, max_bbs=12)
    ctld_099 = [r for r in ctld_in if r["parent_backbone_id"] == pol.PANEL_099_BB]
    assert len(ctld_099) == 10
    assert {"v3b_s4s5_086_sa_s10_1", "v3b_s4s5_052_sa_s10_1"} <= {r["design_id"] for r in ctld_in}

    # 4) Zero-clash-first Stage C selection: 0-clash variants beat higher-ipSAE clashing variants, AND up to 2 0-clash 099 variants advance alongside beta2 BBs!
    ctld_pool = [
        # Higher ipSAE/ipTM 099 variant WITH 1 intra clash -> MUST lose to 0-clash 099 variants!
        {"design_id": "099_clash_hi", "parent_backbone_id": pol.PANEL_099_BB, "sequence": seq_099_parent, "ctld_comp_ipTM": 0.90, "ctld_comp_ipSAE": 0.55, "primary_ipSAE": 0.45, "fusion_ctld_c45": 0, "holo_loop_clash_25A": 0, "a3g3f_glycan_clash_3A": 0, "full_bare_clash_3A": 1, "full_bare_ext_clash_3A": 0, "intra_anchor_clash_22A": 1, "m2_sushi4_c45": 14, "m2_sushi5c_c45": 10},
        # Two 0-clash 099 variants + a 3rd lower-ipSAE 0-clash 099 variant (only top 2 should advance!)
        {"design_id": "099_E55Q", "parent_backbone_id": pol.PANEL_099_BB, "sequence": mutants[0]["sequence"], "ctld_comp_ipTM": 0.86, "ctld_comp_ipSAE": 0.46, "primary_ipSAE": 0.42, "fusion_ctld_c45": 0, "holo_loop_clash_25A": 0, "a3g3f_glycan_clash_3A": 0, "full_bare_clash_3A": 0, "full_bare_ext_clash_3A": 0, "intra_anchor_clash_22A": 0, "m2_sushi4_c45": 14, "m2_sushi5c_c45": 10},
        {"design_id": "099_E55A", "parent_backbone_id": pol.PANEL_099_BB, "sequence": mutants[4]["sequence"], "ctld_comp_ipTM": 0.85, "ctld_comp_ipSAE": 0.42, "primary_ipSAE": 0.40, "fusion_ctld_c45": 0, "holo_loop_clash_25A": 0, "a3g3f_glycan_clash_3A": 0, "full_bare_clash_3A": 0, "full_bare_ext_clash_3A": 0, "intra_anchor_clash_22A": 0, "m2_sushi4_c45": 14, "m2_sushi5c_c45": 10},
        {"design_id": "099_E55S", "parent_backbone_id": pol.PANEL_099_BB, "sequence": mutants[1]["sequence"], "ctld_comp_ipTM": 0.84, "ctld_comp_ipSAE": 0.36, "primary_ipSAE": 0.35, "fusion_ctld_c45": 0, "holo_loop_clash_25A": 0, "a3g3f_glycan_clash_3A": 0, "full_bare_clash_3A": 0, "full_bare_ext_clash_3A": 0, "intra_anchor_clash_22A": 0, "m2_sushi4_c45": 14, "m2_sushi5c_c45": 10},
        # Beta2 BB 086 0-clash passer
        {"design_id": "086_s1", "parent_backbone_id": "v3b_s4s5_086", "sequence": beta_seq_1, "ctld_comp_ipTM": 0.80, "ctld_comp_ipSAE": 0.44, "primary_ipSAE": 0.40, "fusion_ctld_c45": 0, "holo_loop_clash_25A": 0, "a3g3f_glycan_clash_3A": 0, "full_bare_clash_3A": 0, "full_bare_ext_clash_3A": 0, "intra_anchor_clash_22A": 0, "m2_sushi4_c45": 12, "m2_sushi5c_c45": 8},
    ]
    sel_c = pol.select_step_c_candidates(ctld_pool, val_max_bbs=4, multi_variant_bb=pol.PANEL_099_BB, multi_variant_max=2)
    assert [r["design_id"] for r in sel_c] == ["099_E55Q", "086_s1", "099_E55A"]

    # 5) Stage B non-099 seed selection when 099 already passed CTLD with 0 clashes and 0 non-099 BBs passed CTLD directly!
    ctld_only_099 = [ctld_pool[1], ctld_pool[2]]  # only 099 passed CTLD (1 distinct BB < 2 -> Stage B runs!)
    dec_b_non099 = pol.evaluate_step_a_decision(
        prim_all, ctld_only_099, min_direct_pass_bbs=2, max_step_b_seeds=2, panel_099_active=True
    )
    assert dec_b_non099["skip_step_b"] is False
    assert dec_b_non099["has_099_zero_clash_direct_pass"] is True
    assert [s["parent_backbone_id"] for s in dec_b_non099["step_b_seeds"]] == ["v3b_s4s5_086", "v3b_s4s5_052"]
    assert pol.PANEL_099_BB not in {s["parent_backbone_id"] for s in dec_b_non099["step_b_seeds"]}

    # Verify runner exposes PRIORITY_BB_IDS and INCLUDE_099_PANEL_RUN
    sh_txt = SERVER_SH.read_text(encoding="utf-8")
    assert 'PRIORITY_BB_IDS="${PRIORITY_BB_IDS:-}"' in sh_txt
    assert 'INCLUDE_099_PANEL_RUN="${INCLUDE_099_PANEL_RUN:-}"' in sh_txt
    assert '--priority-bb-ids "$PRIORITY_BB_IDS"' in sh_txt
    assert '--include-099-panel "$INCLUDE_099_PANEL_RUN"' in sh_txt
