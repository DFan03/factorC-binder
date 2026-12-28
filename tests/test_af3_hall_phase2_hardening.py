"""CPU-only unit tests for Phase 2 af3_hall anti-overfitting & physical-pocket hardening (all 6 fixes)."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
HALL_ROOT = REPO_ROOT / "scripts" / "hallucination"
sys.path.insert(0, str(HALL_ROOT))

from af3_hall import mcmc, predictor, proposals, scoring, structure  # noqa: E402
from af3_hall.config import (  # noqa: E402
    EXAMPLE_CONFIGS,
    build_glyco_delta_states,
    build_states_from_config,
    load_config,
)

# Reuse synthetic CIF helper from existing test suite
sys.path.insert(0, str(REPO_ROOT / "tests"))
from test_af3_glyco_hall import (  # noqa: E402
    MockAF3Runner,
    _write_full_stereo_glyco_cif,
    _write_synthetic_cif,
)


def _write_cif_from_atom_tuples(
    path: Path,
    atoms: list[tuple[str, str, str, str, str, int, float, float, float]],
) -> None:
    """Write an mmCIF from (group_PDB, element, atom_name, resname, chain, resid, x, y, z) tuples."""
    lines = [
        "data_phase2_test",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.pdbx_PDB_model_num",
    ]
    for aid, (grp, el, aname, rname, cid, rid, x, y, z) in enumerate(atoms, start=1):
        lines.append(f"{grp} {aid} {el} {aname} {rname} {cid} {rid} {x:.3f} {y:.3f} {z:.3f} 1")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _nerf_atom(a: np.ndarray, b: np.ndarray, c: np.ndarray, bond_len: float, angle_deg: float, dihedral_deg: float) -> np.ndarray:
    """Natural Extension Reference Frame (NeRF) atomic placement for ideal peptide geometry."""
    bc = c - b
    bc_u = bc / np.linalg.norm(bc)
    ab = b - a
    n_vec = np.cross(ab, bc_u)
    n_u = n_vec / np.linalg.norm(n_vec)
    m_vec = np.cross(n_u, bc_u)
    theta = math.radians(180.0 - angle_deg)
    phi = math.radians(dihedral_deg)
    d = (
        bond_len * math.cos(theta) * bc_u
        + bond_len * math.sin(theta) * math.cos(phi) * m_vec
        + bond_len * math.sin(theta) * math.sin(phi) * n_u
    )
    return c + d


def _build_peptide_chain(
    chain_id: str,
    phi_psi_list: list[tuple[float, float]],
) -> structure.ChainAtoms:
    """Generate ideal all-backbone (N, CA, C) ChainAtoms from exact (phi, psi) angles."""
    resnames: list[str] = []
    resids: list[int] = []
    atom_names: list[str] = []
    elements: list[str] = []
    xyz: list[np.ndarray] = []
    atom_res: list[int] = []

    n0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    ca0 = np.array([1.458, 0.0, 0.0], dtype=np.float64)
    c0 = np.array([1.458 + 1.525 * math.cos(math.radians(180.0 - 111.2)), 1.525 * math.sin(math.radians(180.0 - 111.2)), 0.0], dtype=np.float64)
    prev_n, prev_ca, prev_c = n0, ca0, c0

    for idx, (phi, psi) in enumerate(phi_psi_list):
        if idx == 0:
            cur_n, cur_ca, cur_c = n0, ca0, c0
        else:
            prev_psi = phi_psi_list[idx - 1][1]
            cur_n = _nerf_atom(prev_n, prev_ca, prev_c, 1.329, 116.2, prev_psi)
            cur_ca = _nerf_atom(prev_ca, prev_c, cur_n, 1.458, 121.7, 180.0)
            cur_c = _nerf_atom(prev_c, cur_n, cur_ca, 1.525, 111.2, phi)
        resnames.append("ALA")
        resids.append(idx + 1)
        for aname, el, pt in (("N", "N", cur_n), ("CA", "C", cur_ca), ("C", "C", cur_c)):
            atom_names.append(aname)
            elements.append(el)
            xyz.append(pt)
            atom_res.append(idx)
        prev_n, prev_ca, prev_c = cur_n, cur_ca, cur_c

    return structure.ChainAtoms(
        chain_id=chain_id,
        resnames=resnames,
        resids=resids,
        atom_names=atom_names,
        elements=elements,
        xyz=np.asarray(xyz, dtype=np.float64),
        atom_res=np.asarray(atom_res, dtype=np.int64),
    )


# ---------------- Fix 1: Lazy 2-seed min(s1, s2) gating + rotating seed pool ----------------
def test_fix1_rotating_seed_pool_and_lazy_two_seed_min_gating(tmp_path: Path) -> None:
    # 1) Seed pool rotation every 15 steps + orthogonal s2
    cfg_rot = load_config(
        None,
        ["seed_pool=[11,22,33]", "seed_rotate_interval=15", "second_seed_offset=100"],
    )
    assert mcmc.resolve_eval_seeds(cfg_rot, 0, 0) == (11, 111)
    assert mcmc.resolve_eval_seeds(cfg_rot, 0, 1) == (11, 111)
    assert mcmc.resolve_eval_seeds(cfg_rot, 0, 15) == (11, 111)
    assert mcmc.resolve_eval_seeds(cfg_rot, 0, 16) == (22, 122)
    assert mcmc.resolve_eval_seeds(cfg_rot, 0, 30) == (22, 122)
    assert mcmc.resolve_eval_seeds(cfg_rot, 0, 31) == (33, 133)
    assert mcmc.resolve_eval_seeds(cfg_rot, 0, 46) == (11, 111)

    # 2) Seed-sensitive runner:
    #    - 'Y...' overfits s1=11 (glycan_iptm=0.80) but collapses on s2=111 (glycan_iptm=0.05) -> REJECTED!
    #    - 'W...' is robust on both s1=11 and s2=111 (glycan_iptm=0.75) -> ACCEPTED!
    #    - 'A...' is low (< 0.25) and non-improving -> skips s2 completely!
    class _SeedSensitiveRunner(MockAF3Runner):
        def predict_json(self, payload: dict[str, Any], out_dir: Path, job_name: str):
            cif_p, summary, conf = super().predict_json(payload, out_dir, job_name)
            seed_used = int(payload["modelSeeds"][0])
            prots = [e["protein"] for e in payload["sequences"] if "protein" in e]
            ligs = [e["ligand"] for e in payload["sequences"] if "ligand" in e]
            if not ligs:
                return cif_p, summary, conf
            b_seq = prots[-1]["sequence"]
            if b_seq[0] == "Y":
                g_iptm = 0.80 if seed_used < 100 else 0.05
                if seed_used >= 100:
                    pae_arr = np.asarray(conf["pae"], dtype=float)
                    pae_arr[:, :] = 18.0
                    np.fill_diagonal(pae_arr, 0.5)
                    conf["pae"] = pae_arr.tolist()
            elif b_seq[0] == "W":
                g_iptm = 0.75
            else:
                g_iptm = 0.10
            n_ch = len(prots) + len(ligs)
            cp = [[0.0] * n_ch for _ in range(n_ch)]
            cp[1][0] = cp[0][1] = 0.12
            for j in range(len(prots), n_ch):
                cp[1][j] = cp[j][1] = g_iptm
            summary["chain_pair_iptm"] = cp
            summary["iptm"] = g_iptm
            summary["chain_iptm"] = [g_iptm, g_iptm] + [g_iptm] * len(ligs)
            return cif_p, summary, conf

    run_dir = tmp_path / "two_seed_run"
    cfg = load_config(
        None,
        [
            f"out_dir={run_dir}",
            f"log_dir={tmp_path}",
            f"tmp_root={tmp_path}",
            "target_seq=ANAA",
            "target_n_pos=2",
            "glycoform=A1G0F",
            "binder_seq=ADEFGHIK",
            "steps=3",
            "losses=glyco_delta",
            "w_glycan_iptm=3.0",
            "lazy_two_seed=True",
            "two_seed_gate_iptm=0.25",
            "seed_pool=[11,22,33]",
            "seed_rotate_interval=15",
            "second_seed_offset=100",
            "T_init=0.0001",
            "seed=7",
        ],
    )
    cfg["force_proposals"] = {
        1: ["YDEFGHIK"],  # overfits s1=11 (0.80) -> triggers s2=111 (0.05) -> min(s1,s2) rejects!
        2: ["WDEFGHIK"],  # robust on s1=11 & s2=111 (0.75) -> triggers s2=111 -> accepted!
        3: ["ADDFGHIK"],  # non-improving & glycan_iptm=0.10 < 0.25 -> skips s2!
    }
    runner = _SeedSensitiveRunner(target_len=4)
    mcmc.run(cfg, runner=runner)

    rows = [json.loads(ln) for ln in (run_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[0]["eval_seed_s1"] == 11 and rows[0]["two_seed_evaluated"] is False
    # Step 1: overfit mutant triggered s2=111, scored on min(0.80, 0.05)=0.05, and was REJECTED
    assert rows[1]["two_seed_evaluated"] is True
    assert rows[1]["eval_seed_s1"] == 11 and rows[1]["eval_seed_s2"] == 111
    assert rows[1]["glycan_iptm_min2"] == pytest.approx(0.05, abs=1e-6)
    assert rows[1]["accepted"] is False
    # Step 2: robust mutant triggered s2=111, scored 0.75 on both, and was ACCEPTED
    assert rows[2]["two_seed_evaluated"] is True
    assert rows[2]["glycan_iptm_min2"] == pytest.approx(0.75, abs=1e-6)
    assert rows[2]["accepted"] is True
    # Step 3: weak mutant skipped s2
    assert rows[3]["two_seed_evaluated"] is False
    assert rows[3]["accepted"] is False


# ---------------- Fix 2: In-loop lazy apo monomer state ----------------
def test_fix2_in_loop_apo_monomer_state_and_scoring(tmp_path: Path) -> None:
    states = build_glyco_delta_states("ANAA", 2, "A1G0F", include_apo=True, apo_bucket=256)
    assert [s["name"] for s in states] == ["glyco", "bare", "apo"]
    apo_spec = states[2]
    assert apo_spec["bucket"] == 256
    assert apo_spec["lazy"] is True
    assert apo_spec["is_apo"] is True
    assert apo_spec["chains"] == [{"type": "protein", "id": "A", "mutable": True, "protomer": "B"}]

    # Check apo scoring penalties directly in compute_objective_J
    cfg_apo = load_config(
        None,
        [
            "w_apo_plddt=1.5",
            "w_apo_ptm=1.0",
            "w_apo_holo_rmsd=0.4",
            "w_apo_solubility=0.5",
            "apo_plddt_target=0.85",
            "apo_ptm_target=0.70",
            "apo_holo_rmsd_max=1.5",
        ],
    )
    j_good = scoring.compute_objective_J(
        0.5, 0.7, 0.2, 0.1, 4, 0.5, cfg_apo,
        apo_evaluated=True, apo_plddt=0.90, apo_ptm=0.80, apo_vs_holo_ca_rmsd=0.8, apo_sol_loss=0.0,
    )
    j_bad = scoring.compute_objective_J(
        0.5, 0.7, 0.2, 0.1, 4, 0.5, cfg_apo,
        apo_evaluated=True, apo_plddt=0.65, apo_ptm=0.50, apo_vs_holo_ca_rmsd=3.0, apo_sol_loss=0.8,
    )
    expected_pen = 1.5 * 0.20 + 1.0 * 0.20 + 0.4 * 1.5 + 0.5 * 0.8
    assert j_good - j_bad == pytest.approx(expected_pen, abs=1e-9)

    # End-to-end MCMC with include_apo=True, lazy_apo_interval=3, lazy_bare_interval=5
    run_dir = tmp_path / "apo_mcmc"
    cfg_run = load_config(
        None,
        [
            f"out_dir={run_dir}",
            f"log_dir={tmp_path}",
            f"tmp_root={tmp_path}",
            "target_seq=ANAA",
            "target_n_pos=2",
            "glycoform=A1G0F",
            "binder_seq=ADEFGHIK",
            "include_apo=True",
            "lazy_apo_interval=3",
            "lazy_bare_interval=5",
            "w_apo_plddt=1.5",
            "w_apo_ptm=1.0",
            "w_apo_holo_rmsd=0.4",
            "w_apo_solubility=0.45",
            "steps=4",
            "losses=glyco_delta",
            "T_init=0.0001",
            "seed=5",
        ],
    )
    cfg_run["force_proposals"] = {
        1: ["ADDFGHIK"],  # non-improving -> skips BOTH bare & apo
        2: ["WEEFGHIK"],  # improves glyco -> eager BOTH bare & apo!
        3: ["ADDFGHIK"],  # step % 3 == 0 -> evaluates apo, skips bare!
        4: ["ADDFGHIK"],  # non-improving -> skips BOTH bare & apo
    }
    runner = MockAF3Runner(target_len=4)
    mcmc.run(cfg_run, runner=runner)
    rows = [json.loads(ln) for ln in (run_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["apo_evaluated"] for r in rows] == [True, False, True, True, False]
    assert [r["bare_evaluated"] for r in rows] == [True, False, True, False, False]
    assert (run_dir / "best_apo.cif").exists()
    assert rows[0]["apo_plddt"] is not None and rows[0]["apo_ptm"] is not None
    assert rows[0]["apo_vs_holo_ca_rmsd"] == pytest.approx(0.0, abs=1e-5)
    assert rows[0]["apo_sol_loss"] is not None


# ---------------- Fix 3: f_bur_gly + buried_unsat_oh + hbonds cap <= 12 + CH-pi ----------------
def test_fix3_glycan_burial_unsat_oh_hbond_cap_and_ch_pi(tmp_path: Path) -> None:
    # Build a shell of 18 directions around sugar O4 at (0, 0, 0) at radius 3.0 A
    shell_dirs = [
        (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
        (0.7, 0.7, 0), (-0.7, -0.7, 0), (0.7, -0.7, 0), (-0.7, 0.7, 0),
        (0, 0.7, 0.7), (0, -0.7, -0.7), (0, 0.7, -0.7), (0, -0.7, 0.7),
        (0.7, 0, 0.7), (-0.7, 0, -0.7), (0.7, 0, -0.7), (-0.7, 0, 0.7),
    ]

    # 1) Far binder -> f_bur_gly == 0.0, buried_unsat_oh == 0
    far_atoms = [
        ("ATOM", "C", "CA", "ALA", "A", 1, 50.0, 0.0, 0.0),
        ("ATOM", "C", "CA", "ALA", "B", 1, 30.0, 0.0, 0.0),
        ("HETATM", "C", "C1", "NAG", "C", 1, -1.4, 0.0, 0.0),
        ("HETATM", "O", "O4", "NAG", "C", 1, 0.0, 0.0, 0.0),
    ]
    far_cif = tmp_path / "far.cif"
    _write_cif_from_atom_tuples(far_cif, far_atoms)
    b_far = structure.compute_glycan_burial_and_unsat_oh(structure.load_structure(far_cif))
    assert b_far["f_bur_gly"] == pytest.approx(0.0, abs=1e-4)
    assert b_far["buried_unsat_oh"] == 0

    # 2) Hydrophobic cage (only C atoms at r=3.0 A around O4): high f_bur_gly >= 0.60, buried_unsat_oh >= 1!
    hyd_atoms = [
        ("ATOM", "C", "CA", "ALA", "A", 1, 50.0, 0.0, 0.0),
        ("HETATM", "C", "C1", "NAG", "C", 1, -1.4, 0.0, 0.0),
        ("HETATM", "O", "O4", "NAG", "C", 1, 0.0, 0.0, 0.0),
    ]
    for i, (dx, dy, dz) in enumerate(shell_dirs, start=1):
        hyd_atoms.append(("ATOM", "C", "CB", "LEU", "B", i, 3.0 * dx, 3.0 * dy, 3.0 * dz))
    hyd_cif = tmp_path / "hyd_cage.cif"
    _write_cif_from_atom_tuples(hyd_cif, hyd_atoms)
    b_hyd = structure.compute_glycan_burial_and_unsat_oh(structure.load_structure(hyd_cif))
    assert b_hyd["f_bur_gly"] >= 0.60
    assert b_hyd["buried_unsat_oh"] == 1

    # 3) Same cage but with one polar O atom at 2.9 A from O4 -> high f_bur_gly >= 0.60 AND buried_unsat_oh == 0!
    pol_atoms = list(hyd_atoms)
    pol_atoms[3] = ("ATOM", "O", "OG", "SER", "B", 1, 2.9, 0.0, 0.0)
    pol_cif = tmp_path / "pol_cage.cif"
    _write_cif_from_atom_tuples(pol_cif, pol_atoms)
    b_pol = structure.compute_glycan_burial_and_unsat_oh(structure.load_structure(pol_cif))
    assert b_pol["f_bur_gly"] >= 0.60
    assert b_pol["buried_unsat_oh"] == 0

    # 4) Capped hbonds_glycan <= 12 + burial reward + unsat -OH penalty in compute_objective_J
    cfg_p3 = load_config(
        None,
        ["w4_hbonds_glycan=0.05", "hbonds_glycan_cap=12", "w_f_bur_gly=0.80", "f_bur_gly_target=0.60", "w_buried_unsat_oh=0.15"],
    )
    j_hb12 = scoring.compute_objective_J(0.5, 0.7, 0.2, 0.1, 12, 0.0, cfg_p3, f_bur_gly=0.60, buried_unsat_oh=0)
    j_hb30 = scoring.compute_objective_J(0.5, 0.7, 0.2, 0.1, 30, 0.0, cfg_p3, f_bur_gly=0.60, buried_unsat_oh=0)
    assert j_hb30 == pytest.approx(j_hb12, abs=1e-12)
    j_unsat = scoring.compute_objective_J(0.5, 0.7, 0.2, 0.1, 12, 0.0, cfg_p3, f_bur_gly=0.60, buried_unsat_oh=2)
    assert j_hb12 - j_unsat == pytest.approx(0.30, abs=1e-9)

    # 5) CH-pi Trp/Tyr 3.5-4.5 A check
    stereo_cif = tmp_path / "ch_pi_trp.cif"
    _write_full_stereo_glyco_cif(stereo_cif, include_trp_ch_pi=True)
    cx_st = structure.load_structure(stereo_cif)
    assert structure.count_ch_pi_contacts(cx_st, min_dist=3.5, dist_cutoff=4.5, trp_tyr_only=True) == 1


# ---------------- Fix 4: Rigidity / secondary-structure guard ----------------
def test_fix4_ss_rigidity_guard_rod_vs_three_helix_bundle() -> None:
    # 1) Single 60-residue alpha-helix rod -> fails max_single_helix_frac, n_ss_segments, rg_norm!
    rod_chain = _build_peptide_chain("B", [(-60.0, -45.0)] * 60)
    m_rod = structure.compute_ss_rigidity_metrics(rod_chain)
    assert m_rod["ss_frac"] > 0.85
    assert m_rod["n_ss_segments"] == 1
    assert m_rod["max_single_helix_frac"] > 0.85
    assert m_rod["rg_norm"] > 2.55
    assert m_rod["rigidity_ok"] == 0

    # 2) Compact 3-helix fold: 3 x 15-aa helices separated by sharp 5-aa hairpin turns (total 55 aa)
    helix15 = [(-60.0, -45.0)] * 15
    turn5 = [(60.0, 40.0), (80.0, -20.0), (-90.0, 120.0), (65.0, 35.0), (75.0, -10.0)]
    bundle_chain = _build_peptide_chain("B", helix15 + turn5 + helix15 + turn5 + helix15)
    m_bun = structure.compute_ss_rigidity_metrics(bundle_chain)
    assert m_bun["ss_frac"] >= 0.55
    assert m_bun["n_ss_segments"] == 3
    assert m_bun["max_single_helix_frac"] <= 0.55
    assert m_bun["rg_norm"] < m_rod["rg_norm"]

    # Check compute_objective_J penalties
    cfg_rig = load_config(
        None,
        ["w_ss_frac=1.5", "w_ss_segments=0.5", "w_single_helix=2.0", "w_rg_norm=1.0"],
    )
    j_rod = scoring.compute_objective_J(
        0.5, 0.7, 0.2, 0.1, 4, 0.0, cfg_rig,
        ss_frac=m_rod["ss_frac"], n_ss_segments=m_rod["n_ss_segments"],
        max_single_helix_frac=m_rod["max_single_helix_frac"], rg_norm=m_rod["rg_norm"],
        ss_n_res=m_rod["n_res"],
    )
    j_ok = scoring.compute_objective_J(
        0.5, 0.7, 0.2, 0.1, 4, 0.0, cfg_rig,
        ss_frac=0.75, n_ss_segments=3, max_single_helix_frac=0.30, rg_norm=2.10, ss_n_res=60,
    )
    assert j_ok > j_rod + 1.5


# ---------------- Fix 5: Raw AF3 glyco_stereo_ok fix + hard-reject hacks (+1e6) ----------------
def test_fix5_raw_af3_stereo_tolerance_and_hard_reject_hacks(tmp_path: Path) -> None:
    base_cif = tmp_path / "stereo_base.cif"
    _write_full_stereo_glyco_cif(base_cif, include_trp_ch_pi=True)
    cx_base = structure.load_structure(base_cif)
    ref_gly_rg = structure.compute_glycan_rg(cx_base)
    assert ref_gly_rg > 1.5

    # 1) Raw unrelaxed AF3 CIF: shift target ASN CG/ND2 by (-1.30, 0, 0) so ND2-C1 ~ 2.65 A (<= 3.2 A)
    #    Strict relaxed mode returns 0, raw_af3_mode=True returns 1 with stereo_hard_fail=False!
    lines = base_cif.read_text(encoding="utf-8").splitlines()
    raw_lines: list[str] = []
    for ln in lines:
        if ln.startswith("ATOM ") and (" ND2 ASN A 2 " in ln or " CG ASN A 2 " in ln):
            toks = ln.split()
            toks[7] = f"{float(toks[7]) - 1.30:.3f}"
            ln = " ".join(toks)
        raw_lines.append(ln)
    raw_cif = tmp_path / "stereo_raw_af3.cif"
    raw_cif.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")
    cx_raw = structure.load_structure(raw_cif)

    assert structure.compute_glyco_stereo_ok(cx_raw, anchor_res_1based=2, expected_n_sugars=4, raw_af3_mode=False) == 0
    ev_raw = structure.evaluate_glyco_stereo(
        cx_raw, anchor_res_1based=2, expected_n_sugars=4, raw_af3_mode=True, ref_glycan_rg=ref_gly_rg
    )
    assert ev_raw["glyco_stereo_ok"] == 1
    assert ev_raw["stereo_hard_fail"] is False
    assert 2.2 <= ev_raw["nd2_c1_dist"] <= 3.2

    cfg_hard = load_config(None, ["hard_reject_stereo_hack=True", "glyco_hard_fail_loss=1000000.0"])

    # 2a) Hack #1: Binder-sugar heavy-atom clash < 2.2 A
    clash_lines = list(lines)
    # Place binder atom right next to sugar C C1 (1.0 A away)
    c_c1 = cx_base.glycan_chains["C"]._atom_coord(0, "C1")
    clash_lines.append(f"ATOM 999 C CB ALA B 2 {c_c1[0] + 1.0:.3f} {c_c1[1]:.3f} {c_c1[2]:.3f} 1")
    clash_cif = tmp_path / "hack_clash.cif"
    clash_cif.write_text("\n".join(clash_lines) + "\n", encoding="utf-8")
    ev_clash = structure.evaluate_glyco_stereo(
        structure.load_structure(clash_cif), anchor_res_1based=2, expected_n_sugars=4, ref_glycan_rg=ref_gly_rg
    )
    assert ev_clash["stereo_hard_fail"] is True and ev_clash["binder_sugar_clash_22a"] > 0
    j_clash = scoring.compute_objective_J(0.9, 0.9, 0.0, 0.0, 10, 0.0, cfg_hard, stereo_hard_fail=ev_clash["stereo_hard_fail"])
    assert j_clash == pytest.approx(-1e6)

    # 2b) Hack #2: Broken inter-sugar glycosidic bond (> 2.2 A) — move sugar F (MAN) away by +5.0 A
    broken_lines = []
    for ln in lines:
        if ln.startswith("HETATM ") and " MAN F 1 " in ln:
            toks = ln.split()
            toks[9] = f"{float(toks[9]) + 5.0:.3f}"
            ln = " ".join(toks)
        broken_lines.append(ln)
    broken_cif = tmp_path / "hack_broken.cif"
    broken_cif.write_text("\n".join(broken_lines) + "\n", encoding="utf-8")
    ev_broken = structure.evaluate_glyco_stereo(
        structure.load_structure(broken_cif), anchor_res_1based=2, expected_n_sugars=4, ref_glycan_rg=ref_gly_rg
    )
    assert ev_broken["stereo_hard_fail"] is True and ev_broken["max_inter_sugar_bond"] > 2.2

    # 2c) Hack #3: Collapsed glycan Rg (< 0.60 * ref_gly_rg)
    ev_collapse = structure.evaluate_glyco_stereo(
        cx_base, anchor_res_1based=2, expected_n_sugars=4, ref_glycan_rg=ref_gly_rg * 2.5
    )
    assert ev_collapse["stereo_hard_fail"] is True and ev_collapse["glycan_rg_ratio"] < 0.60


# ---------------- Fix 6: Sub-epitope mean glycan_iptm + full_bare < 5ms steric map + MPNN projection ----------------
def test_fix6_sub_epitope_mean_full_bare_steric_map_and_mpnn_projection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) Verify constrained preset weights & sub-epitope mean glycan_iptm
    preset = EXAMPLE_CONFIGS["glyco_constrained"]
    assert preset["w_ipsae_glycan"] >= 2.0
    assert preset["glycan_iptm_agg"] == "sub_epitope_mean"
    assert preset["lazy_two_seed"] is True and preset["include_apo"] is True
    assert preset["hard_reject_stereo_hack"] is True

    sugar_cids = [chr(ord("C") + k) for k in range(12)]
    gly_atoms = [(cid, "C1", "C", (4.0 + k * 0.5, 2.5, 0.0)) for k, cid in enumerate(sugar_cids)]
    cif_14 = tmp_path / "sub_ep_14.cif"
    _write_synthetic_cif(cif_14, binder_seq="ADEFGHIK", glycan_coords=gly_atoms, include_target=True)
    cx_14 = structure.load_structure(cif_14, target_chain="A", binder_chain="B", glycan_chain_ids=sugar_cids)
    tok_14 = ["A"] * 4 + ["B"] * 8 + sugar_cids
    pae_14 = np.full((len(tok_14), len(tok_14)), 3.0)
    np.fill_diagonal(pae_14, 0.5)
    cp_14 = [[0.0] * 14 for _ in range(14)]
    cp_14[1][0] = cp_14[0][1] = 0.10
    # C=0.10, D=0.20, E=0.30, F=0.60, G=0.90, H..N=0.05 -> max=0.90, sub(E,F,G) mean=0.60!
    scores = [0.10, 0.20, 0.30, 0.60, 0.90] + [0.05] * 7
    for j, val in enumerate(scores, start=2):
        cp_14[1][j] = cp_14[j][1] = val
    pred_14 = predictor.AF3Prediction(
        state_name="glyco",
        cif_path=cif_14,
        summary={"ptm": 0.80, "iptm": 0.40, "chain_iptm": [0.40, 0.40] + [0.40] * 12, "chain_pair_iptm": cp_14},
        confidences={
            "pae": pae_14.tolist(),
            "token_chain_ids": tok_14,
            "atom_chain_ids": [c for c in sorted(cx_14.all_chains) for _ in range(len(cx_14.all_chains[c].xyz))],
            "atom_plddts": [88.0] * sum(len(cx_14.all_chains[c].xyz) for c in sorted(cx_14.all_chains)),
        },
        complex_coords=cx_14,
        pae=pae_14,
        token_chain_ids=tok_14,
        token_coords=None,
        iptm_binder=0.40,
    )
    spec_14 = {
        "name": "glyco",
        "weight": 1.0,
        "chains": [
            {"type": "protein", "id": "A", "mutable": False, "sequence": "AAAA"},
            {"type": "protein", "id": "B", "mutable": True},
            {"type": "glycan", "anchor_chain": "A", "anchor_res_1based": 2, "glycoform": "A3G3F"},
        ],
    }
    cfg_sub = load_config(None, ["glycan_iptm_agg=sub_epitope_mean", "glycan_sub_epitope_chains=[E,F,G]"])
    ctx_sub = scoring.extract_state_context(spec_14, pred_14, None, None, cfg_sub)
    assert ctx_sub["glycan_iptm_max"] == pytest.approx(0.90, abs=1e-6)
    assert ctx_sub["glycan_iptm_sub_mean"] == pytest.approx(0.60, abs=1e-6)
    assert ctx_sub["glycan_iptm"] == pytest.approx(0.60, abs=1e-6)

    # 2) Real full_bare_model.cif CPU < 5 ms steric exclusion map (Kabsch on Sushi4 549..632, excluding 549..632 & 630..669)
    full_bare_cif = REPO_ROOT / "colab" / "inputs" / "full_bare_model.cif"
    assert full_bare_cif.exists(), f"Missing {full_bare_cif}"
    smap = structure.load_full_bare_steric_map(
        full_bare_cif, s4_range=(549, 632), exclude_ranges=((549, 632), (630, 669))
    )
    assert smap.s4_ca.shape == (84, 3)  # 632 - 549 + 1 == 84 Sushi4 CAs
    assert smap.kdtree is not None

    # Build a Sushi4 target complex rotated+translated in space to verify Kabsch alignment!
    fb_cx = structure.load_structure(full_bare_cif, target_chain="A", binder_chain="A")
    fb_ch = fb_cx.all_chains["A"]
    # Grab one intact CTLD atom (res 450, NOT excluded), one flexible 630..669 atom (res 650, EXCLUDED)
    ctld_pt = next(
        fb_ch._atom_coord(i, "CA") for i, rid in enumerate(fb_ch.resids) if rid == 450
    )
    flex_pt = next(
        fb_ch._atom_coord(i, "CA") for i, rid in enumerate(fb_ch.resids) if rid == 650
    )
    # Apply an arbitrary 90-deg Z rotation + translation to Sushi4 + binder
    rot90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    shift = np.array([25.0, -13.0, 7.0], dtype=np.float64)
    s4_rot = smap.s4_ca @ rot90 + shift

    def _make_aligned_cx(binder_pts_in_fb_frame: np.ndarray) -> structure.ComplexCoords:
        b_rot = binder_pts_in_fb_frame @ rot90 + shift
        t_ch = structure.ChainAtoms(
            chain_id="A",
            resnames=["ALA"] * len(s4_rot),
            resids=list(range(1, len(s4_rot) + 1)),
            atom_names=["CA"] * len(s4_rot),
            elements=["C"] * len(s4_rot),
            xyz=s4_rot,
            atom_res=np.arange(len(s4_rot), dtype=np.int64),
        )
        b_ch = structure.ChainAtoms(
            chain_id="B",
            resnames=["ALA"] * len(b_rot),
            resids=list(range(1, len(b_rot) + 1)),
            atom_names=["CA"] * len(b_rot),
            elements=["C"] * len(b_rot),
            xyz=b_rot,
            atom_res=np.arange(len(b_rot), dtype=np.int64),
        )
        return structure.ComplexCoords(target=t_ch, binder=b_ch, glycan_chains={})

    # Binder colliding with intact CTLD (res 450) -> clash detected!
    cx_clash_fb = _make_aligned_cx(np.vstack([ctld_pt + np.array([0.2 * k, 0.0, 0.0]) for k in range(5)]))
    r_clash = structure.compute_full_bare_steric_clashes(cx_clash_fb, smap, cutoff=3.0)
    assert r_clash["full_bare_clash_atoms"] == 5 and r_clash["full_bare_clash_ok"] == 0

    # Binder inside excluded flexible 630..669 region (far from other domains) -> 0 clashes!
    # Verify flex_pt itself has min distance >= 3.0 A from non-excluded domain atoms
    d_flex, _ = smap.kdtree.query(flex_pt)
    if d_flex >= 3.0:
        cx_flex = _make_aligned_cx(np.array([flex_pt]))
        r_flex = structure.compute_full_bare_steric_clashes(cx_flex, smap, cutoff=3.0)
        assert r_flex["full_bare_clash_atoms"] == 0 and r_flex["full_bare_clash_ok"] == 1

    # Solvent binder (700 heavy atoms far from Factor C) -> 0 clashes AND < 5.0 ms query latency!
    solv_pts = np.tile(np.array([[200.0, 200.0, 200.0]]), (700, 1)) + np.linspace(0.0, 10.0, 700)[:, None]
    cx_solv = _make_aligned_cx(solv_pts)
    times_ms: list[float] = []
    for _ in range(20):
        t0 = time.perf_counter()
        r_solv = structure.compute_full_bare_steric_clashes(cx_solv, smap, cutoff=3.0)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    assert r_solv["full_bare_clash_atoms"] == 0 and r_solv["full_bare_clash_ok"] == 1
    assert float(np.median(times_ms)) < 5.0, f"Median query {np.median(times_ms):.2f} ms >= 5.0 ms"

    # 3) Periodic SolubleMPNN/LigandMPNN non-interface projection hook (0 Cys / 0 Pro / 0 sequon, interface locked!)
    fake_mpnn_dir = tmp_path / "LigandMPNN"
    fake_mpnn_dir.mkdir()
    (fake_mpnn_dir / "run.py").write_text("# mock\n", encoding="utf-8")
    fake_ckpt = tmp_path / "solublempnn_v_48_020.pt"
    fake_ckpt.write_text("ckpt", encoding="utf-8")
    proj_calls: list[list[str]] = []

    def _fake_proj_subprocess(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        proj_calls.append(list(cmd))
        out_folder = Path(cmd[cmd.index("--out_folder") + 1])
        seqs_dir = out_folder / "seqs"
        seqs_dir.mkdir(parents=True, exist_ok=True)
        # Deliberately emit C, P, and an N-A-T sequon on non-interface positions 2..7 + try to mutate interface 0..1!
        (seqs_dir / "out.fa").write_text(">orig\nADEFGHIK\n>proj\nQQCPNATK\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(proposals.subprocess, "run", _fake_proj_subprocess)
    projector = proposals.NonInterfaceMPNNProjector(
        model_type="soluble_mpnn",
        mpnn_dir=fake_mpnn_dir,
        checkpoint=fake_ckpt,
        mpnn_python=sys.executable,
        temperature=0.1,
        tmp_dir=tmp_path,
    )
    run_dir = tmp_path / "mpnn_proj_run"
    cfg_proj = load_config(
        None,
        [
            f"out_dir={run_dir}",
            f"log_dir={tmp_path}",
            f"tmp_root={tmp_path}",
            "target_seq=ANAA",
            "target_n_pos=2",
            "glycoform=A1G0F",
            "binder_seq=ADEFGHIK",
            "steps=2",
            "losses=glyco_delta",
            "mpnn_project_interval=2",
            "T_init=10.0",
            "seed=9",
        ],
    )
    mcmc.run(cfg_proj, runner=MockAF3Runner(target_len=4), mpnn_projector=projector)
    assert len(proj_calls) == 1
    assert "--model_type" in proj_calls[0] and "soluble_mpnn" in proj_calls[0]
    assert "--fixed_residues" in proj_calls[0]
    rows = [json.loads(ln) for ln in (run_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[1]["mpnn_projected"] is False
    assert rows[2]["mpnn_projected"] is True
    # Interface positions 0, 1 from step 1 MUST remain locked during step 2 MPNN projection!
    seq_before_proj = rows[1]["sequence"]
    seq_proposed = rows[2]["proposed_sequence"]
    assert seq_proposed[:2] == seq_before_proj[:2]
    assert proposals.cp_count(seq_proposed) == 0
    assert proposals.sequon_count(seq_proposed) == 0


def test_gate_b_loud_failures_and_mpnn_project_warn(tmp_path: Path) -> None:
    """Verify loud FileNotFoundError/ValueError guards (Argon Gate B Defects 1 & 2) + MPNN warn + clean preset."""
    # Minor 2: glyco_constrained preset does not point at a missing placeholder FASTA
    assert EXAMPLE_CONFIGS["glyco_constrained"]["target_fasta"] is None

    # Defect 1: missing full_bare_steric_cif MUST raise FileNotFoundError loudly (never silently skip!)
    missing_cif = tmp_path / "does_not_exist_full_bare.cif"
    cfg_missing = load_config(
        None,
        [
            f"out_dir={tmp_path / 'missing_fb_run'}",
            f"log_dir={tmp_path}",
            f"tmp_root={tmp_path}",
            "target_seq=ANAA",
            "target_n_pos=2",
            "glycoform=A1G0F",
            "binder_seq=ADEFGHIK",
            f"full_bare_steric_cif={missing_cif}",
            "steps=1",
            "losses=glyco_delta",
        ],
    )
    with pytest.raises(FileNotFoundError, match="full_bare_steric_cif not found"):
        mcmc.run(cfg_missing, runner=MockAF3Runner(target_len=4))

    # Defect 2: target Sushi4 CA-count mismatch (63 aa vs 84 aa in 549..632) MUST raise ValueError loudly!
    full_bare_cif = REPO_ROOT / "colab" / "inputs" / "full_bare_model.cif"
    smap = structure.load_full_bare_steric_map(
        full_bare_cif, s4_range=(549, 632), exclude_ranges=((549, 632), (630, 669))
    )
    t_63 = structure.ChainAtoms(
        chain_id="A",
        resnames=["ALA"] * 63,
        resids=list(range(1, 64)),
        atom_names=["CA"] * 63,
        elements=["C"] * 63,
        xyz=smap.s4_ca[:63].copy(),
        atom_res=np.arange(63, dtype=np.int64),
    )
    b_1 = structure.ChainAtoms(
        chain_id="B",
        resnames=["ALA"],
        resids=[1],
        atom_names=["CA"],
        elements=["C"],
        xyz=np.array([[200.0, 200.0, 200.0]], dtype=np.float64),
        atom_res=np.array([0], dtype=np.int64),
    )
    cx_63 = structure.ComplexCoords(target=t_63, binder=b_1, glycan_chains={})
    with pytest.raises(ValueError, match="FullBareStericMap alignment CA mismatch"):
        structure.compute_full_bare_steric_clashes(cx_63, smap, cutoff=3.0)
    with pytest.raises(ValueError, match="FullBareStericMap alignment CA mismatch"):
        structure.compute_full_bare_steric_clashes(cx_63, smap, pred_s4_range=(1, 50), cutoff=3.0)

    # Minor 1: mpnn_projector.project() returning None logs explicit WARN MPNN_PROJECT
    class _NoneProjector:
        def is_available(self) -> bool:
            return False

        def project(self, *args: Any, **kwargs: Any) -> None:
            return None

    warn_dir = tmp_path / "mpnn_warn_run"
    cfg_warn = load_config(
        None,
        [
            f"out_dir={warn_dir}",
            f"log_dir={warn_dir}",
            f"tmp_root={tmp_path}",
            "target_seq=ANAA",
            "target_n_pos=2",
            "glycoform=A1G0F",
            "binder_seq=ADEFGHIK",
            "steps=2",
            "losses=glyco_delta",
            "mpnn_project_interval=2",
            "seed=3",
        ],
    )
    mcmc.run(cfg_warn, runner=MockAF3Runner(target_len=4), mpnn_projector=_NoneProjector())
    log_txt = (warn_dir / "af3_hall_af3_hall_run.log").read_text(encoding="utf-8")
    assert "WARN MPNN_PROJECT step=2 returned None" in log_txt


def test_extract_msa_strips_paired_and_mpnn_uses_cpu_only_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Gate B BLOCKER 1 (pairedMsa='' & templates=[] default) and CUDA_VISIBLE_DEVICES='' in MPNN subprocesses."""
    full_seq = "MMMMAAANGTAAAKKK"
    sub_seq = "AAANGTAAA"
    fake_msa = {
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": full_seq,
                    "unpairedMsa": f">q\n{full_seq}\n>h1\n----AAANGTAAA---\n",
                    "pairedMsa": f">q\n{full_seq}\n>p1\n----AAANGTAAA---\n",
                    "templates": [{"mmcif": "dummy"}],
                }
            }
        ]
    }
    msa_file = tmp_path / "msa_with_paired.json"
    msa_file.write_text(json.dumps(fake_msa), encoding="utf-8")

    # 1a) Default strip_paired=True, strip_templates=True on cropped substring AND exact match
    u_sub, p_sub, t_sub = predictor.extract_msa_fields(msa_file, sub_seq)
    assert f">q\n{sub_seq}\n" in u_sub
    assert p_sub == "" and t_sub == []

    u_ex, p_ex, t_ex = predictor.extract_msa_fields(msa_file, full_seq)
    assert f">q\n{full_seq}\n" in u_ex
    assert p_ex == "" and t_ex == []

    # 1b) Opt-in strip_paired=False, strip_templates=False preserves legacy fields
    _, p_sub_keep, _ = predictor.extract_msa_fields(msa_file, sub_seq, strip_paired=False)
    assert f">q\n{sub_seq}\n" in p_sub_keep
    _, p_ex_keep, t_ex_keep = predictor.extract_msa_fields(
        msa_file, full_seq, strip_paired=False, strip_templates=False
    )
    assert f">q\n{full_seq}\n" in p_ex_keep and len(t_ex_keep) == 1

    # 2) MPNN subprocesses MUST set CUDA_VISIBLE_DEVICES="" to avoid A100 VRAM contention with JAX
    fake_mpnn = tmp_path / "LigandMPNN"
    fake_mpnn.mkdir()
    (fake_mpnn / "run.py").write_text("# mock\n", encoding="utf-8")
    fake_ckpt = tmp_path / "ckpt.pt"
    fake_ckpt.write_text("ckpt", encoding="utf-8")
    cif_p = tmp_path / "holo.cif"
    _write_synthetic_cif(cif_p, binder_seq="ADEFGHIK", glycan_coords=[("C", "C1", "C", (3.8, 3.0, 0.0))])

    seen_envs: list[str | None] = []

    def _capture_env(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        env = kwargs.get("env") or {}
        seen_envs.append(env.get("CUDA_VISIBLE_DEVICES"))
        if "--out_folder" in cmd:
            out_folder = Path(cmd[cmd.index("--out_folder") + 1])
            (out_folder / "seqs").mkdir(parents=True, exist_ok=True)
            (out_folder / "seqs" / "out.fa").write_text(">orig\nADEFGHIK\n>proj\nADEFGHIK\n", encoding="utf-8")
        else:
            out_d = Path(cmd[5])
            lp = np.zeros((8, 21), dtype=np.float64)
            np.savez(out_d / "logits.npz", log_probs=lp, chain_mask=np.ones(8, dtype=bool))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(proposals.subprocess, "run", _capture_env)
    biased = proposals.LigandMPNNBiasedSampler(
        mpnn_dir=fake_mpnn, checkpoint=fake_ckpt, mpnn_python=sys.executable, tmp_dir=tmp_path
    )
    assert biased.get_log_probs(cif_p, 8, step=0, seed=1) is not None
    proj = proposals.NonInterfaceMPNNProjector(
        mpnn_dir=fake_mpnn, checkpoint=fake_ckpt, mpnn_python=sys.executable, tmp_dir=tmp_path
    )
    assert proj.project(cif_p, "ADEFGHIK", [0, 1], seed=1) is not None
    assert seen_envs == ["", ""]


def test_phase2_1_two_tier_clash_bounded_fb_and_scoped_anomer(tmp_path: Path) -> None:
    """Verify Platinum Phase 2.1 patches: (a) two-tier clash, (b) bounded log fb barrier, (c) scoped raw-AF3 anomer."""
    base_cif = tmp_path / "p21_base.cif"
    _write_full_stereo_glyco_cif(base_cif, include_trp_ch_pi=True)
    cx_base = structure.load_structure(base_cif)
    ref_gly_rg = structure.compute_glycan_rg(cx_base)
    base_lines = base_cif.read_text(encoding="utf-8").splitlines()
    # Pick distal sugar F C1 (far from other sugars) to place controlled binder probe atoms at exact distances
    f_c1 = cx_base.glycan_chains["F"]._atom_coord(0, "C1")
    # Find a unit vector pointing away from all other glycan atoms so probe atoms only clash with F:C1
    all_g = cx_base.glycan_xyz
    best_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    best_clearance = -1.0
    for dvec in (
        (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
        (1, 1, 1), (-1, 1, 1), (1, -1, 1), (1, 1, -1),
    ):
        u = np.asarray(dvec, dtype=np.float64)
        u = u / np.linalg.norm(u)
        pt = f_c1 + 2.05 * u
        dists = np.linalg.norm(all_g - pt, axis=1)
        other_dists = np.sort(dists)[1:]  # exclude F:C1 itself
        clr = float(other_dists[0]) if len(other_dists) else 99.0
        if clr > best_clearance:
            best_clearance = clr
            best_dir = u
    assert best_clearance > 2.30, f"Could not find isolated probe direction (clearance={best_clearance:.2f})"

    def _with_binder_probes(name: str, dists_along_dir: list[float]) -> dict[str, Any]:
        # Offset probes slightly along perpendicular circle so each hits ONLY F:C1 at desired distance
        perp1 = np.cross(best_dir, np.array([1.0, 0.0, 0.0]) if abs(best_dir[0]) < 0.8 else np.array([0.0, 1.0, 0.0]))
        perp1 = perp1 / np.linalg.norm(perp1)
        perp2 = np.cross(best_dir, perp1)
        lines = list(base_lines)
        for i, d_target in enumerate(dists_along_dir):
            ang = 2.0 * math.pi * i / max(1, len(dists_along_dir))
            # Tiny lateral offset (0.05 A) still keeps exact distance d_target from F:C1
            lat = 0.05 if len(dists_along_dir) > 1 else 0.0
            rad_dir = math.sqrt(max(0.0, d_target * d_target - lat * lat))
            pt = f_c1 + rad_dir * best_dir + lat * (math.cos(ang) * perp1 + math.sin(ang) * perp2)
            lines.append(f"ATOM {900 + i} C CB ALA B {10 + i} {pt[0]:.3f} {pt[1]:.3f} {pt[2]:.3f} 1")
        p = tmp_path / f"{name}.cif"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return structure.evaluate_glyco_stereo(
            structure.load_structure(p), anchor_res_1based=2, expected_n_sugars=4, ref_glycan_rg=ref_gly_rg
        )

    cfg_p21 = load_config(
        None,
        ["hard_reject_stereo_hack=True", "glyco_hard_fail_loss=1000000.0", "w_sugar_clash=0.40"],
    )
    j_clean = scoring.compute_objective_J(0.5, 0.7, 0.2, 0.1, 6, 0.0, cfg_p21)

    # (a1) Single minor contact at 2.05 A -> clash22=1, clash185=0, NO hard-fail, soft penalty = -0.10!
    ev_soft1 = _with_binder_probes("soft_1_205", [2.05])
    assert ev_soft1["stereo_hard_fail"] is False
    assert ev_soft1["glyco_stereo_ok"] == 1
    assert ev_soft1["binder_sugar_clash_22a"] == 1
    assert ev_soft1["binder_sugar_clash_185a"] == 0
    assert ev_soft1["min_binder_sugar_dist"] == pytest.approx(2.05, abs=0.02)
    j_soft1 = scoring.compute_objective_J(
        0.5, 0.7, 0.2, 0.1, 6, 0.0, cfg_p21,
        binder_sugar_clash_22a=ev_soft1["binder_sugar_clash_22a"],
        binder_sugar_clash_185a=ev_soft1["binder_sugar_clash_185a"],
        stereo_hard_fail=ev_soft1["stereo_hard_fail"],
    )
    assert j_clean - j_soft1 == pytest.approx(0.10, abs=1e-9)

    # (a2) Single contact at 1.70 A (1.50 <= d < 1.85) -> clash22=1, clash185=1 (<2), NO hard-fail, soft = 0.40!
    ev_soft185 = _with_binder_probes("soft_1_170", [1.70])
    assert ev_soft185["stereo_hard_fail"] is False
    assert ev_soft185["binder_sugar_clash_22a"] == 1 and ev_soft185["binder_sugar_clash_185a"] == 1
    assert scoring.compute_sugar_clash_penalty(1, 1, cfg_p21) == pytest.approx(0.40, abs=1e-9)

    # (a3) Hard-fail triggers: min_dist < 1.50 A, OR clash185 >= 2, OR clash22 >= 6 -> J == -1e6
    ev_hf_min = _with_binder_probes("hf_min_130", [1.30])
    assert ev_hf_min["stereo_hard_fail"] is True
    assert scoring.compute_objective_J(0.5, 0.7, 0.2, 0.1, 6, 0.0, cfg_p21, stereo_hard_fail=True) == pytest.approx(-1e6)

    ev_hf_185 = _with_binder_probes("hf_two_170", [1.70, 1.72])
    assert ev_hf_185["stereo_hard_fail"] is True and ev_hf_185["binder_sugar_clash_185a"] >= 2

    ev_hf_220 = _with_binder_probes("hf_six_205", [2.05] * 6)
    assert ev_hf_220["stereo_hard_fail"] is True and ev_hf_220["binder_sugar_clash_22a"] >= 6

    # (b) Bounded logarithmic FullBareStericMap barrier curve: 0->0.00, 1->~0.65, 32->~1.67, 68->~1.94, 799->2.00
    cfg_fb = load_config(None)
    assert scoring.compute_full_bare_clash_penalty(0, cfg_fb) == pytest.approx(0.00, abs=1e-9)
    assert scoring.compute_full_bare_clash_penalty(1, cfg_fb) == pytest.approx(0.6524, abs=1e-3)
    assert scoring.compute_full_bare_clash_penalty(32, cfg_fb) == pytest.approx(1.6731, abs=1e-3)
    assert scoring.compute_full_bare_clash_penalty(68, cfg_fb) == pytest.approx(1.9416, abs=1e-3)
    assert scoring.compute_full_bare_clash_penalty(80, cfg_fb) == pytest.approx(2.00, abs=1e-9)
    assert scoring.compute_full_bare_clash_penalty(799, cfg_fb) == pytest.approx(2.00, abs=1e-9)
    j_fb0 = scoring.compute_objective_J(0.5, 0.7, 0.2, 0.1, 6, 0.0, cfg_fb, full_bare_clash_atoms=0)
    j_fb799 = scoring.compute_objective_J(0.5, 0.7, 0.2, 0.1, 6, 0.0, cfg_fb, full_bare_clash_atoms=799)
    assert j_fb0 - j_fb799 == pytest.approx(2.00, abs=1e-9)

    # Verify pilot YAML + glyco_constrained preset carry exact Phase 2.1 weights
    pilot_cfg = load_config(REPO_ROOT / "glyco_binders" / "configs" / "wave11_phase2_pilot.yaml")
    for cobj in (pilot_cfg, EXAMPLE_CONFIGS["glyco_constrained"]):
        assert cobj["w_sugar_clash"] == pytest.approx(0.40)
        assert cobj["w_full_bare_clash_trigger"] == pytest.approx(0.40)
        assert cobj["w_full_bare_clash_cap"] == pytest.approx(1.60)
        assert cobj["full_bare_clash_scale"] == pytest.approx(80.0)
        assert cobj["glyco_min_clash_hard_cutoff"] == pytest.approx(1.50)
        assert cobj["glyco_hard_clash_185_min_count"] == 2
        assert cobj["glyco_hard_clash_220_min_count"] == 6

    # (c) Raw unrelaxed AF3 anomer scope (W11-32): peripheral uncontacted tip (N:GAL > 4.5 A) passes in raw_af3_mode=True
    #     with stereo_hard_fail=False, fails glyco_stereo_ok in raw_af3_mode=False; contacted (<4.5 A), core-stem
    #     (C,D,F,G,H), or root R1 flip ALWAYS fails AND triggers stereo_hard_fail=True!
    # Relabel chain F from MAN (exp_sign=-1) to peripheral tip N:GAL (exp_sign=+1) on identical coords -> guaranteed flip!
    periph_lines = [
        ln.replace(" MAN F ", " GAL N ")
        for ln in base_lines
        if not ln.startswith("ATOM ") or " B " not in ln
    ]
    # Place binder far (> 20 A) from all sugars
    periph_lines.append("ATOM 950 C CA ALA B 1 40.000 40.000 40.000 1")
    periph_cif = tmp_path / "anomer_periph.cif"
    periph_cif.write_text("\n".join(periph_lines) + "\n", encoding="utf-8")
    cx_periph = structure.load_structure(periph_cif)
    ev_raw_periph = structure.evaluate_glyco_stereo(cx_periph, anchor_res_1based=2, expected_n_sugars=4, raw_af3_mode=True)
    assert ev_raw_periph["glyco_stereo_ok"] == 1
    assert ev_raw_periph["stereo_hard_fail"] is False
    assert ev_raw_periph["peripheral_anomer_flips"] == 1
    assert ev_raw_periph["peripheral_anomer_flip_chains"] == ["N"]
    ev_strict_periph = structure.evaluate_glyco_stereo(cx_periph, anchor_res_1based=2, expected_n_sugars=4, raw_af3_mode=False)
    assert ev_strict_periph["glyco_stereo_ok"] == 0
    assert ev_strict_periph["stereo_hard_fail"] is False
    assert ev_strict_periph["peripheral_anomer_flips"] == 1

    # Contacted sugar flip (< 4.5 A from binder): place binder atom 3.5 A from N:C1 -> MUST hard-fail even in raw_af3_mode=True!
    pt_contact = f_c1 + 3.5 * best_dir
    contact_lines = list(periph_lines) + [
        f"ATOM 951 C CB ALA B 2 {pt_contact[0]:.3f} {pt_contact[1]:.3f} {pt_contact[2]:.3f} 1"
    ]
    contact_cif = tmp_path / "anomer_contacted.cif"
    contact_cif.write_text("\n".join(contact_lines) + "\n", encoding="utf-8")
    ev_raw_contact = structure.evaluate_glyco_stereo(
        structure.load_structure(contact_cif), anchor_res_1based=2, expected_n_sugars=4, raw_af3_mode=True
    )
    assert ev_raw_contact["glyco_stereo_ok"] == 0
    assert ev_raw_contact["stereo_hard_fail"] is True
    assert any(r.startswith("anomer_flip:N:GAL:") for r in ev_raw_contact["stereo_hard_fail_reasons"])
    assert ev_raw_contact["peripheral_anomer_flips"] == 0

    # Root R1 (chain C, NAG exp_sign=+1 -> relabel MAN exp_sign=-1) flip MUST hard-fail even when binder is far away!
    root_lines = [
        ln.replace(" NAG C ", " MAN C ")
        for ln in base_lines
        if not ln.startswith("ATOM ") or " B " not in ln
    ] + ["ATOM 950 C CA ALA B 1 40.000 40.000 40.000 1"]
    root_cif = tmp_path / "anomer_root.cif"
    root_cif.write_text("\n".join(root_lines) + "\n", encoding="utf-8")
    ev_raw_root = structure.evaluate_glyco_stereo(
        structure.load_structure(root_cif), anchor_res_1based=2, expected_n_sugars=4, raw_af3_mode=True
    )
    assert ev_raw_root["glyco_stereo_ok"] == 0
    assert ev_raw_root["stereo_hard_fail"] is True
    assert any(r.startswith("anomer_flip:C:MAN:") for r in ev_raw_root["stereo_hard_fail_reasons"])


def test_phase3_five_calibration_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Platinum's 5 Phase 3 calibration fixes: d0_glycan=4.0, w5=0, MPNN cap<=4 distal surface, nd2_c1=1.18A, top2 burial + w_ch_pi=0.25."""
    sys.path.insert(0, str(REPO_ROOT / "glyco_binders" / "scripts"))
    import run_wave11_phase3_colab as p3  # noqa: E402

    # --- Fix 1: Ligand-scaled d0_glycan = 4.0 A ONLY on glycan block; d0_protein untouched ---
    n_t, n_b, n_g = 30, 30, 10
    chains_prot = ["A"] * n_t + ["B"] * n_b
    pae_prot = np.full((n_t + n_b, n_t + n_b), 4.0)
    coords_prot = np.zeros((n_t + n_b, 3), dtype=np.float64)
    coords_prot[n_t:, 0] = 5.0
    res_prot = scoring.compute_ipsae_min(
        pae_prot, chains_prot, token_coords=coords_prot, pae_cutoff=10.0, dist_cutoff=10.0, d0_glycan=4.0
    )
    exp_d0_p = scoring.d0_protein(30)
    assert res_prot["ipsae_min"] == pytest.approx(1.0 / (1.0 + (4.0 / exp_d0_p) ** 2), abs=1e-6)

    chains_g = ["A"] * n_t + ["B"] * n_b + ["C"] * n_g
    coords_g = np.zeros((len(chains_g), 3), dtype=np.float64)
    coords_g[n_t : n_t + n_b, 0] = 5.0
    coords_g[n_t + n_b :, 0] = 6.0
    for pae_val, exp_score in ((4.0, 0.500), (7.0, 1.0 / (1.0 + (7.0 / 4.0) ** 2)), (10.0, 0.0)):
        pae_g = np.full((len(chains_g), len(chains_g)), 20.0)
        pae_g[n_t : n_t + n_b, n_t + n_b :] = pae_val
        pae_g[n_t + n_b :, n_t : n_t + n_b] = pae_val
        r_g = scoring.compute_ipsae_min(
            pae_g, chains_g, token_coords=coords_g, pae_cutoff=10.0, dist_cutoff=10.0, glycan_chains=["C"], d0_glycan=4.0
        )
        assert r_g["ipsae_glycan_min"] == pytest.approx(exp_score, abs=1e-6)

    # --- Fix 2 & Fix 5 preset/Phase 3 config parity: w5_rmsd_core=0.0, mpnn_project_interval=0, w_ch_pi=0.25 (cap 3) ---
    preset = EXAMPLE_CONFIGS["glyco_constrained"]
    assert preset["d0_glycan"] == pytest.approx(4.0)
    assert preset["w5_rmsd_core"] == pytest.approx(0.0)
    assert preset["mpnn_project_interval"] == 0
    assert preset["mpnn_max_mutations"] == 4
    assert preset["burial_mode"] == "top2_nonroot"
    assert preset["f_bur_gly_target"] == pytest.approx(0.55)
    assert preset["w_ch_pi"] == pytest.approx(0.25)
    assert preset["ch_pi_cap"] == 3

    trajs = p3.build_phase3_trajectories()
    for t in trajs:
        tc = t["config"]
        assert tc["d0_glycan"] == pytest.approx(4.0)
        assert tc["w5_rmsd_core"] == pytest.approx(0.0)
        assert tc["apo_holo_rmsd_max"] == pytest.approx(1.5)
        assert tc["mpnn_project_interval"] == 0
        assert tc["mpnn_max_mutations"] == 4
        assert tc["burial_mode"] == "top2_nonroot"
        assert tc["f_bur_gly_target"] == pytest.approx(0.55)
        assert tc["w_ch_pi"] == pytest.approx(0.25)
        assert tc["ch_pi_cap"] == 3

    cfg_zero_rmsd = load_config(None, ["w5_rmsd_core=0.0", "w_ch_pi=0.25", "ch_pi_cap=3"])
    j_r0 = scoring.compute_objective_J(0.5, 0.6, 0.1, 0.0, 5, 0.0, cfg_zero_rmsd, ch_pi_contacts=3)
    j_r45 = scoring.compute_objective_J(0.5, 0.6, 0.1, 0.0, 5, 45.0, cfg_zero_rmsd, ch_pi_contacts=3)
    j_ch6 = scoring.compute_objective_J(0.5, 0.6, 0.1, 0.0, 5, 0.0, cfg_zero_rmsd, ch_pi_contacts=6)
    j_ch0 = scoring.compute_objective_J(0.5, 0.6, 0.1, 0.0, 5, 0.0, cfg_zero_rmsd, ch_pi_contacts=0)
    assert j_r0 == pytest.approx(j_r45, abs=1e-12)
    assert j_ch6 == pytest.approx(j_r0, abs=1e-12)
    assert j_r0 - j_ch0 == pytest.approx(0.75, abs=1e-9)

    # --- Fix 3: NonInterfaceMPNNProjector hard cap <= 4 + distal (>8 A) exposed surface (rASA>=0.35) only ---
    # Target A at (0,0,0), Glycan C at (0,3,0); Binder B has 16 residues:
    #   res 1..4 (idx 0..3): proximal to target/glycan (d <= 6 A) -> MUST stay locked
    #   res 5..6 (idx 4..5): distal (~25 A) but tightly buried by a cage of neighbor atoms (rASA < 0.35) -> MUST stay locked
    #   res 7..16 (idx 6..15): distal (>= 40 A) and widely spaced exposed surface (rASA >= 0.35) -> ONLY eligible pool!
    mpnn_atoms: list[tuple[str, str, str, str, str, int, float, float, float]] = [
        ("ATOM", "C", "CA", "ALA", "A", 1, 0.0, 0.0, 0.0),
        ("HETATM", "C", "C1", "NAG", "C", 1, 0.0, 3.0, 0.0),
    ]
    # Proximal residues 1..4 (idx 0..3) within 5 A of target/glycan
    for i in range(4):
        mpnn_atoms.append(("ATOM", "C", "CA", "ALA", "B", i + 1, 4.0 + 0.5 * i, 1.5, 0.0))
    # Buried distal residue 5 (idx 4) at (25, 0, 0) surrounded by a tight shell of atoms on residue 6 (idx 5)
    mpnn_atoms.append(("ATOM", "C", "CA", "ALA", "B", 5, 25.0, 0.0, 0.0))
    shell_dirs = [
        (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
        (0.7, 0.7, 0), (-0.7, -0.7, 0), (0.7, -0.7, 0), (-0.7, 0.7, 0),
        (0, 0.7, 0.7), (0, -0.7, -0.7), (0, 0.7, -0.7), (0, -0.7, 0.7),
    ]
    for k, (dx, dy, dz) in enumerate(shell_dirs):
        mpnn_atoms.append(("ATOM", "C", f"C{k}", "LEU", "B", 6, 25.0 + 2.4 * dx, 2.4 * dy, 2.4 * dz))
    # Distal exposed surface residues 7..16 (idx 6..15) spaced 10 A apart starting at x=45 A
    for j in range(10):
        mpnn_atoms.append(("ATOM", "C", "CA", "ALA", "B", 7 + j, 45.0 + 10.0 * j, 0.0, 0.0))

    mpnn_cif = tmp_path / "mpnn_distal_cap.cif"
    _write_cif_from_atom_tuples(mpnn_cif, mpnn_atoms)
    fake_mpnn_dir = tmp_path / "LigandMPNN_p3"
    fake_mpnn_dir.mkdir()
    (fake_mpnn_dir / "run.py").write_text("# mock\n", encoding="utf-8")
    fake_ckpt = tmp_path / "sol_p3.pt"
    fake_ckpt.write_text("ckpt", encoding="utf-8")

    cur_seq_16 = "AAAAALAAAAAAAAAA"
    shock_seq_16 = "WWWWWWWWWWWWWWWW"  # 16 simultaneous shock mutations across ALL residues!

    def _fake_shock_mpnn(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        out_folder = Path(cmd[cmd.index("--out_folder") + 1])
        (out_folder / "seqs").mkdir(parents=True, exist_ok=True)
        (out_folder / "seqs" / "out.fa").write_text(f">orig\n{cur_seq_16}\n>shock\n{shock_seq_16}\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(proposals.subprocess, "run", _fake_shock_mpnn)
    proj_cap = proposals.NonInterfaceMPNNProjector(
        model_type="soluble_mpnn",
        mpnn_dir=fake_mpnn_dir,
        checkpoint=fake_ckpt,
        mpnn_python=sys.executable,
        tmp_dir=tmp_path,
        max_mutations=4,
        surface_min_rasa=0.35,
        distal_cutoff=8.0,
    )
    res_proj = proj_cap.project(mpnn_cif, cur_seq_16, fixed_positions=[], seed=11)
    assert res_proj is not None
    mut_pos = res_proj["positions"]
    assert 1 <= len(mut_pos) <= 4
    # Proximal idx 0..3 and buried core idx 4 MUST remain completely untouched!
    assert all(i >= 5 for i in mut_pos), f"Mutated proximal/buried positions: {mut_pos}"
    assert res_proj["seq"][:5] == cur_seq_16[:5]
    assert proposals.cp_count(res_proj["seq"]) == 0 and proposals.sequon_count(res_proj["seq"]) == 0

    # --- Fix 4: Consistent raw AF3 nd2_c1_lo = 1.10 A (1.18 A passes raw_af3_mode=True, fails raw_af3_mode=False) ---
    base_cif = tmp_path / "p3_stereo.cif"
    _write_full_stereo_glyco_cif(base_cif, include_trp_ch_pi=True)
    cx_b = structure.load_structure(base_cif)
    nd2_pt = cx_b.all_chains["A"]._atom_coord(1, "ND2")
    c1_pt = cx_b.glycan_chains["C"]._atom_coord(0, "C1")
    u_nc = (c1_pt - nd2_pt) / np.linalg.norm(c1_pt - nd2_pt)
    # Shift CG and ND2 toward C1 so new ND2-C1 distance == 1.18 A (preserving CG-ND2-C1 angle!)
    delta_shift = (float(np.linalg.norm(c1_pt - nd2_pt)) - 1.18) * u_nc
    short_lines: list[str] = []
    for ln in base_cif.read_text(encoding="utf-8").splitlines():
        if ln.startswith("ATOM ") and (" ND2 ASN A 2 " in ln or " CG ASN A 2 " in ln):
            toks = ln.split()
            toks[7] = f"{float(toks[7]) + delta_shift[0]:.3f}"
            toks[8] = f"{float(toks[8]) + delta_shift[1]:.3f}"
            toks[9] = f"{float(toks[9]) + delta_shift[2]:.3f}"
            ln = " ".join(toks)
        short_lines.append(ln)
    short_cif = tmp_path / "p3_nd2_c1_118.cif"
    short_cif.write_text("\n".join(short_lines) + "\n", encoding="utf-8")
    cx_short = structure.load_structure(short_cif)
    ev_s_raw = structure.evaluate_glyco_stereo(cx_short, anchor_res_1based=2, expected_n_sugars=4, raw_af3_mode=True)
    ev_s_str = structure.evaluate_glyco_stereo(cx_short, anchor_res_1based=2, expected_n_sugars=4, raw_af3_mode=False)
    assert ev_s_raw["nd2_c1_dist"] == pytest.approx(1.18, abs=0.02)
    assert ev_s_raw["glyco_stereo_ok"] == 1
    assert structure.compute_glyco_stereo_ok(cx_short, anchor_res_1based=2, expected_n_sugars=4, raw_af3_mode=True) == 1
    assert ev_s_str["glyco_stereo_ok"] == 0
    assert structure.compute_glyco_stereo_ok(cx_short, anchor_res_1based=2, expected_n_sugars=4, raw_af3_mode=False) == 0

    # --- Fix 5: top2_contacted_f_bur_gly excludes root R1 and averages top-2 buried non-root sugars ---
    # 4 sugars: C (root, near A:2 ASN ND2, heavily buried by binder), D (non-root, heavily buried),
    #           E (non-root, moderately buried), F (non-root, completely solvent-exposed at x=80)
    bur_atoms: list[tuple[str, str, str, str, str, int, float, float, float]] = [
        ("ATOM", "N", "ND2", "ASN", "A", 2, 0.0, 0.0, 0.0),
        ("HETATM", "C", "C1", "NAG", "C", 1, 1.4, 0.0, 0.0),
        ("HETATM", "C", "C1", "NAG", "D", 1, 20.0, 0.0, 0.0),
        ("HETATM", "C", "C1", "MAN", "E", 1, 45.0, 0.0, 0.0),
        ("HETATM", "C", "C1", "GAL", "F", 1, 80.0, 0.0, 0.0),
    ]
    rid_b = 1
    # Full cage around root C (should be EXCLUDED from top2_nonroot!) and non-root D
    for center_x in (1.4, 20.0):
        for dx, dy, dz in shell_dirs:
            bur_atoms.append(("ATOM", "C", "CB", "LEU", "B", rid_b, center_x + 2.8 * dx, 2.8 * dy, 2.8 * dz))
            rid_b += 1
    # Half cage around non-root E (moderate burial ~0.4-0.6)
    for dx, dy, dz in shell_dirs[:6]:
        bur_atoms.append(("ATOM", "C", "CB", "LEU", "B", rid_b, 45.0 + 2.8 * dx, 2.8 * dy, 2.8 * dz))
        rid_b += 1

    bur_cif = tmp_path / "p3_top2_burial.cif"
    _write_cif_from_atom_tuples(bur_cif, bur_atoms)
    cx_bur = structure.load_structure(bur_cif, target_chain="A", binder_chain="B", glycan_chain_ids=["C", "D", "E", "F"])
    b_res = structure.compute_glycan_burial_and_unsat_oh(
        cx_bur, target_glycan_chains=["E", "F"], anchor_res_1based=2
    )
    # Root C must be excluded; top-2 non-root must be D and E (NOT C, NOT F)!
    assert b_res["top2_buried_sugars"] == ["D", "E"]
    assert b_res["top2_contacted_f_bur_gly"] > b_res["f_bur_subepitope"] + 0.25
    assert b_res["top2_contacted_f_bur_gly"] >= 0.55


def test_phase3_v2_seed_rotate_reeval_and_calibrated_temperature(tmp_path: Path) -> None:
    """Verify Phase 3 v2 MCMC fixes: (1) seed_rotate_reeval cures seed-epoch ratchet, (2) calibrated T_init=0.25->0.05."""
    sys.path.insert(0, str(REPO_ROOT / "glyco_binders" / "scripts"))
    import run_wave11_phase3_colab as p3_colab  # noqa: E402
    import run_wave11_phase3_work as p3_work  # noqa: E402

    # --- Fix 1: Seed-epoch re-evaluation cures rotating-seed high-watermark ratchet ---
    # Epoch 1 (seeds 11/111, steps 0..2): initial seq 'ADEFGHIK' scores high (g_iptm=0.80).
    # Epoch 2 (seeds 22/122, steps 3..4): 'ADEFGHIK' drops to 0.20, while mutant 'WDEFGHIK' scores 0.45
    # (strictly lower than Epoch 1's 0.80, strictly higher than Epoch 2's 0.20!).
    # Without seed_rotate_reeval, T_init=1e-4 would reject 'WDEFGHIK' forever; WITH reeval, it MUST ACCEPT!
    class _EpochShiftRunner(MockAF3Runner):
        def predict_json(self, payload: dict[str, Any], out_dir: Path, job_name: str):
            cif_p, summary, conf = super().predict_json(payload, out_dir, job_name)
            seed_used = int(payload["modelSeeds"][0])
            prots = [e["protein"] for e in payload["sequences"] if "protein" in e]
            ligs = [e["ligand"] for e in payload["sequences"] if "ligand" in e]
            if not ligs:
                return cif_p, summary, conf
            b_seq = prots[-1]["sequence"]
            if seed_used in (11, 111):
                g_iptm = 0.80 if b_seq[0] == "A" else 0.70
            else:
                g_iptm = 0.45 if b_seq[0] == "W" else 0.20
            n_ch = len(prots) + len(ligs)
            cp = [[0.0] * n_ch for _ in range(n_ch)]
            cp[1][0] = cp[0][1] = 0.12
            for j in range(len(prots), n_ch):
                cp[1][j] = cp[j][1] = g_iptm
            summary["chain_pair_iptm"] = cp
            summary["iptm"] = g_iptm
            summary["chain_iptm"] = [g_iptm, g_iptm] + [g_iptm] * len(ligs)
            return cif_p, summary, conf

    run_dir = tmp_path / "ratchet_cure_run"
    cfg = load_config(
        None,
        [
            f"out_dir={run_dir}",
            f"log_dir={tmp_path}",
            f"tmp_root={tmp_path}",
            "target_seq=ANAA",
            "target_n_pos=2",
            "glycoform=A1G0F",
            "binder_seq=ADEFGHIK",
            "steps=4",
            "losses=glyco_delta",
            "w_glycan_iptm=3.0",
            "lazy_two_seed=True",
            "two_seed_gate_iptm=0.25",
            "seed_pool=[11,22]",
            "seed_rotate_interval=2",
            "second_seed_offset=100",
            "T_init=0.0001",
            "T_final=0.0001",
            "margin=0.0",
            "seed=17",
        ],
    )
    cfg["force_proposals"] = {
        1: ["YDEFGHIK"],  # Epoch 1 (0.70 < 0.80) -> rejected
        2: ["FDEFGHIK"],  # Epoch 1 (0.70 < 0.80) -> rejected
        3: ["WDEFGHIK"],  # Epoch 2 (0.45 > re-evaluated 0.20, even though 0.45 < Epoch 1's 0.80!) -> MUST ACCEPT!
        4: ["ADEFGHIK"],  # Epoch 2 (0.20 < 0.45) -> rejected
    }
    mcmc.run(cfg, runner=_EpochShiftRunner(target_len=4))

    rows = [json.loads(ln) for ln in (run_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    reeval_rows = [r for r in rows if r.get("reason") == "seed_rotate_reeval"]
    prop_rows = [r for r in rows if r["step"] >= 1 and not r.get("is_reeval")]

    assert len(reeval_rows) == 1
    re_r = reeval_rows[0]
    assert re_r["step"] == 3
    assert re_r["is_reeval"] is True
    assert re_r["accepted"] is False
    assert re_r["eval_seed_s1"] == 22 and re_r["eval_seed_s2"] == 122
    assert re_r["two_seed_evaluated"] is True
    assert re_r["glycan_iptm_min2"] == pytest.approx(0.20, abs=1e-6)
    # Global best_J from Epoch 1 must remain strictly preserved (> refreshed cur J)
    assert re_r["best_J"] > re_r["J_cur"] + 1.0

    # All 4 proposal steps executed (reeval did not consume a proposal step)
    assert [r["step"] for r in prop_rows] == [1, 2, 3, 4]
    # Step 3 proposal WDEFGHIK MUST be accepted on Epoch 2 despite scoring below Epoch 1's best_J!
    s3 = prop_rows[2]
    assert s3["accepted"] is True
    assert s3["reason"] == "improved"
    assert s3["eval_seed_s1"] == 22 and s3["eval_seed_s2"] == 122
    assert s3["glycan_iptm_min2"] == pytest.approx(0.45, abs=1e-6)
    assert s3["J"] < s3["best_J"]

    # --- Fix 2: Calibrated exponential annealing (T_init=0.25 -> T_final=0.05, half_life=35.0, margin=0.0) ---
    assert mcmc.temperature(1, t_init=0.25, half_life=35.0, schedule="exp", t_final=0.05) == pytest.approx(0.25)
    assert mcmc.temperature(36, t_init=0.25, half_life=35.0, schedule="exp", t_final=0.05) == pytest.approx(0.125)
    assert mcmc.temperature(71, t_init=0.25, half_life=35.0, schedule="exp", t_final=0.05) == pytest.approx(0.0625)
    assert mcmc.temperature(90, t_init=0.25, half_life=35.0, schedule="exp", t_final=0.05) == pytest.approx(0.05)
    assert mcmc.temperature(100, t_init=0.25, half_life=35.0, schedule="exp", t_final=0.05) == pytest.approx(0.05)

    # Config parity across glyco_constrained preset, Colab runner, and work v2 runner
    for label, cobj in (
        ("glyco_constrained", EXAMPLE_CONFIGS["glyco_constrained"]),
        *[(f"colab:{t.get('name', i)}", t["config"]) for i, t in enumerate(p3_colab.build_phase3_trajectories())],
        *[(f"work_v2:{t['slot']}", t["config"]) for t in p3_work.build_phase3_work_trajectories()],
    ):
        assert cobj["T_init"] == pytest.approx(0.25), label
        assert cobj["T_final"] == pytest.approx(0.05), label
        assert cobj["temp_schedule"] == "exp", label
        assert cobj["half_life"] == pytest.approx(35.0), label
        assert cobj["margin"] == pytest.approx(0.0), label

    work_trajs = p3_work.build_phase3_work_trajectories()
    assert len(work_trajs) == 4
    assert sum(int(t["steps"]) for t in work_trajs) == 300
    assert [t["slot"] for t in work_trajs] == [
        "T1_v2_rescued",
        "T2_seed2_cath26040",
        "T3_seed4_cath34050",
        "T4_blank_125aa",
    ]
    assert [int(t["steps"]) for t in work_trajs] == [90, 85, 85, 40]
    assert work_trajs[0]["source_backbone"] == "wave11_p3_v1_T1_step2"
    assert work_trajs[3]["early_kill_step"] == 30 and work_trajs[3]["early_kill_min2"] == pytest.approx(0.20)
    assert "/wave11_phase3_work_v2/" in work_trajs[0]["out_dir"]

