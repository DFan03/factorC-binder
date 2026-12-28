#!/usr/bin/env python3
"""Unit tests for Argon's 3 Colab worker surgical fixes (Kabsch R.T, AF2 JIT hoist, tar unlink) and Track 3 (C1-Ca2)."""
from __future__ import annotations

import argparse
import inspect
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(SCRIPTS_DIR), str(HALL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_optionC_m2_worker as worker  # noqa: E402
import run_wave11_optionC_colab as optc  # noqa: E402
from af3_hall import structure  # noqa: E402


def _extract_driver_kabsch_fn():
    """Extract and compile the exact `kabsch_rmsd` function embedded inside `run_open_af2_apo_batch`'s driver string."""
    src = inspect.getsource(worker.run_open_af2_apo_batch)
    m = re.search(r"(def kabsch_rmsd\(P, Q\):.*?return float\([^\n]+)", src, flags=re.S)
    assert m is not None, "Could not locate inline kabsch_rmsd in run_open_af2_apo_batch"
    ns: dict[str, object] = {"np": np}
    exec(m.group(1), ns)
    return ns["kabsch_rmsd"]


def test_kabsch_rmsd_exact_90deg_rotation_zero_both_top_level_and_driver() -> None:
    """Argon Fix #1: Kabsch RMSD must return 0.0 (<1e-5) on an exact 90-degree rotated + translated point cloud."""
    rng = np.random.default_rng(42)
    Q = rng.normal(scale=12.0, size=(85, 3))
    rot_z_90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rot_x_90 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    shift = np.array([17.5, -9.2, 31.4], dtype=np.float64)

    P_z = Q @ rot_z_90.T + shift
    P_xz = Q @ (rot_x_90 @ rot_z_90).T - shift

    driver_kabsch = _extract_driver_kabsch_fn()
    for fn in (worker.kabsch_rmsd, driver_kabsch):
        assert fn(P_z, Q) < 1e-5
        assert fn(Q, P_z) < 1e-5
        assert fn(P_xz, Q) < 1e-5
        # Non-zero perturbation must still report accurate non-zero RMSD
        noisy = P_z + rng.normal(scale=0.5, size=P_z.shape)
        assert 0.3 < fn(noisy, Q) < 1.5


def test_af2_driver_hoists_model_sorts_by_len_and_unlinks_tar() -> None:
    """Argon Fixes #1, #2, #3: verify Pc @ R.T - Qc, hoisted mk_afdesign_model, sorted lengths, and tar_p.unlink."""
    src = inspect.getsource(worker.run_open_af2_apo_batch)
    # Fix #1: row-vector transpose R.T
    assert "Pc @ R.T - Qc" in src
    assert "Pc @ R - Qc" not in src
    # Fix #2: hoist mk_afdesign_model outside `for j in jobs:` + sort by len + conditional prep_inputs
    idx_mk = src.index('mk_afdesign_model(protocol="hallucination"')
    idx_for = src.index("for j in jobs:")
    assert idx_mk < idx_for, "mk_afdesign_model must be hoisted before the `for j in jobs:` loop"
    assert 'key=lambda x: len(x["sequence"])' in src
    assert "if L != cur_len:" in src
    assert "m.prep_inputs(length=L)" in src
    # Fix #3: disk reclaim after extracting alphafold params tar
    idx_extract = src.index("tf.extractall(params_d)")
    idx_unlink = src.index("tar_p.unlink(missing_ok=True)")
    assert idx_unlink > idx_extract


def test_track3_ca2_manifest_and_annotated_cif_audit() -> None:
    """Track 3 (C1-Ca2): 1AFB QPD graft on GAL M has 0 clashes, exact 2.2-2.7 A coordination, 0/0/0 motif, 29-col CIF."""
    c0_dir = REPO_ROOT / "glyco_binders" / "inputs" / "wave11_optionC_stageC0"
    manifest_p = c0_dir / "optionC_track3_ca2_manifest.json"
    ca2_cif_p = c0_dir / "optionC_ca2_s4s5_549_726_a3g3f.cif"
    assert manifest_p.exists(), f"Missing {manifest_p}"
    assert ca2_cif_p.exists(), f"Missing {ca2_cif_p}"

    man = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert man["motif_1afb_qpd"]["fixed_motif_seq"] == "QDEND"
    assert man["motif_1afb_qpd"]["fixed_motif_hygiene_000"] == "0/0/0"
    winner = man["winner_gal_chain"]
    assert winner == "M"
    wa = man["branch_audit"][winner]
    assert wa["clash_prot_25A"] == 0
    assert wa["clash_other_gly_25A"] == 0
    assert wa["zero_clash_ok"] is True
    assert wa["coord_22_27_ok"] is True
    assert 2.2 <= wa["ca_o3_dist_A"] <= 2.7
    assert 2.2 <= wa["ca_o4_dist_A"] <= 2.7
    for k, d in wa["protein_coord_dists_A"].items():
        assert 2.2 <= d <= 2.7, f"Ligand {k} distance out of 2.2-2.7 A: {d}"

    txt = ca2_cif_p.read_text(encoding="utf-8")
    atom_site_cols = [ln.strip() for ln in txt.splitlines() if ln.strip().startswith("_atom_site.")]
    assert len(atom_site_cols) == 29
    assert "_struct_conn.conn_type_id" in txt
    assert any(ln.startswith("HETATM ") and ln.split()[2] == "CA" and ln.split()[5] == "O" for ln in txt.splitlines())
    b_atom_comps = {ln.split()[4] for ln in txt.splitlines() if ln.startswith("ATOM ") and ln.split()[5] == "B"}
    assert b_atom_comps == {"GLN", "ASP", "GLU", "ASN"}
    assert "CYS" not in b_atom_comps and "PRO" not in b_atom_comps


def test_track3_ligandmpnn_cmd_and_poly_de_filter() -> None:
    """Track 3 LigandMPNN command keeps atom context, omits C/P, fixes Ca2+ motif residues, and rejects poly-D/E outside site."""
    cmd = worker.build_mpnn_cmd(
        "ca2",
        mpnn_py="py",
        pdb_path="bb.pdb",
        out_folder="out",
        binder_len=112,
        seed=7,
        fixed_positions_1based=[40, 42, 53, 65, 66],
    )
    assert "ligand_mpnn" in cmd
    assert "--ligand_mpnn_use_atom_context" in cmd
    assert "--omit_AA" in cmd and "CP" in cmd
    assert "--fixed_residues" in cmd
    idx_fix = cmd.index("--fixed_residues")
    assert cmd[idx_fix + 1] == "B40 B42 B53 B65 B66"

    # Poly-D/E outside site must be rejected; clean sequence with fixed motif D/E must pass
    clean = "A" * 39 + "QAD" + "A" * 10 + "E" + "A" * 11 + "ND" + "A" * 44
    assert not worker.has_poly_de_outside_site(clean, fixed_positions_1based=[40, 42, 53, 65, 66])
    bad = "A" * 10 + "DEDE" + clean[14:]
    assert worker.has_poly_de_outside_site(bad, fixed_positions_1based=[40, 42, 53, 65, 66])


def test_score_optionc_ca2_backbone_and_dry_check_all(tmp_path: Path) -> None:
    """Verify score_optionc_ca2_backbone and full 3-track --dry-check (--track all)."""
    # Build a synthetic compact 105-aa binder with 5 Q/D/E/N oxygens <= 2.5 A from CA and GAL M O3/O4 at 2.5 A
    ca_pt = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    gal_xyz = np.array([[2.50, 0.0, 0.0], [0.0, 2.52, 0.0], [3.6, 1.2, 0.0]], dtype=np.float64)
    gal_ch = structure.ChainAtoms(
        chain_id="M",
        resnames=["GAL"],
        resids=[1],
        atom_names=["O3", "O4", "C3"],
        elements=["O", "O", "C"],
        xyz=gal_xyz,
        atom_res=np.array([0, 0, 0], dtype=np.int64),
    )
    # 5 ligand residues + 100 compact scaffold CA/O atoms well away from GAL
    resnames: list[str] = []
    resids: list[int] = []
    atom_names: list[str] = []
    elements: list[str] = []
    xyz_list: list[list[float]] = []
    atom_res: list[int] = []

    lig_specs = [
        ("GLN", [-2.45, 0.0, 0.0]),
        ("ASP", [0.0, -2.42, 0.0]),
        ("GLU", [0.0, 0.0, 2.40]),
        ("ASN", [0.0, 0.0, -2.46]),
        ("ASP", [-1.7, -1.7, 0.0]),
    ]
    for idx, (rn, oxy) in enumerate(lig_specs):
        resnames.append(rn)
        resids.append(idx + 1)
        # CA offset away from GAL
        atom_names.extend(["CA", "OE1" if rn in ("GLN", "GLU") else "OD1"])
        elements.extend(["C", "O"])
        xyz_list.extend([[oxy[0] - 4.0, oxy[1] - 4.0, oxy[2] - 4.0], oxy])
        atom_res.extend([idx, idx])
    for j in range(5, 105):
        ang = 0.35 * j
        r = 6.0 + (j % 5) * 1.2
        pt = [-12.0 + r * np.cos(ang), -12.0 + r * np.sin(ang), -8.0 + (j // 10) * 1.5]
        resnames.append("ALA")
        resids.append(j + 1)
        atom_names.append("CA")
        elements.append("C")
        xyz_list.append(pt)
        atom_res.append(j)
    binder = structure.ChainAtoms("B", resnames, resids, atom_names, elements, np.asarray(xyz_list), np.asarray(atom_res))
    target = structure.ChainAtoms(
        "A", ["ALA"], [550], ["CA"], ["C"], np.array([[-30.0, -30.0, -30.0]]), np.array([0])
    )
    sc = optc.score_optionc_ca2_backbone(binder, target, {"M": gal_ch}, ca_pt, full_bare_map=None, winner_gal="M")
    assert sc["n_ca_prot_ligands"] == 5
    assert sc["gal_o3_o4_ok"] is True
    assert sc["sugar_clash_25A"] == 0
    assert sc["pass_mode"] == "ca2_pass"

    # Full 3-track dry-check
    args = argparse.Namespace(
        colab_bin=optc.DEFAULT_COLAB_BIN,
        stage_c0_dir=optc.DEFAULT_STAGE_C0_DIR,
        full_bare_cif=optc.DEFAULT_FULL_BARE_CIF,
        out_dir=tmp_path / "dry_out",
        track="all",
        n_di=48,
        n_comp=64,
        n_ca2=48,
        seed=20261129,
    )
    rep = optc.run_dry_check(args)
    assert rep["status"] == "OPTIONC_COLAB_DRY_CHECK_PASS"
    assert rep["ca2_branch_verified"] is True
    assert rep["kabsch_90deg_verified"] is True
    assert rep["zero_af3_bin_verified"] is True
    assert "inputs/optionC_ca2_s4s5_549_726_a3g3f.cif" in rep["bundle"]["members"]


def test_ca2_coord_hbond_2476A_passes_and_true_clash_rejected() -> None:
    """Verify native 1AFB ASP.OD2-GAL.O4 coord H-bond (2.476 A) passes winner_gal 2.2 A cutoff while true clashes fail."""
    ca2_cif_p = REPO_ROOT / "glyco_binders" / "inputs" / "wave11_optionC_stageC0" / "optionC_ca2_s4s5_549_726_a3g3f.cif"
    cx = structure.load_structure(ca2_cif_p, target_chain="A", binder_chain="B")
    ch_a = cx.all_chains["A"]
    raw_b = cx.all_chains["B"]
    # Input RFD4 annotated CIF has `HETATM UNK` length-range spacer rows with `?` (NaN) coords;
    # keep the 5 real fixed 1AFB QDEND residues (exact finite atoms that RFD4 scaffolds around).
    keep_res_old = [i for i, rn in enumerate(raw_b.resnames) if rn != "UNK"]
    old_to_new = {old: new for new, old in enumerate(keep_res_old)}
    keep_atoms = [
        k for k in range(len(raw_b.xyz))
        if int(raw_b.atom_res[k]) in old_to_new and np.all(np.isfinite(raw_b.xyz[k]))
    ]
    ch_b = structure.ChainAtoms(
        chain_id="B",
        resnames=[raw_b.resnames[i] for i in keep_res_old],
        resids=[raw_b.resids[i] for i in keep_res_old],
        atom_names=[raw_b.atom_names[k] for k in keep_atoms],
        elements=[raw_b.elements[k] for k in keep_atoms],
        xyz=raw_b.xyz[keep_atoms],
        atom_res=np.array([old_to_new[int(raw_b.atom_res[k])] for k in keep_atoms], dtype=np.int64),
    )
    gly_map = {c: cx.all_chains[c] for c in optc.A3G3F_CHAINS if c in cx.all_chains}
    ca_xyz = cx.all_chains["O"].xyz

    # Confirm exact native 1AFB B:ASP.OD2 -> M:GAL.O4 coordination H-bond is ~2.476 A (< 2.50 A)
    dmat_bm = np.linalg.norm(ch_b.xyz[:, None, :] - gly_map["M"].xyz[None, :, :], axis=-1)
    min_bm = float(np.min(dmat_bm))
    assert 2.40 <= min_bm <= 2.50, f"Expected native 1AFB ASP.OD2-GAL.O4 ~2.476 A, got {min_bm:.3f} A"

    # Real grafted 5-residue motif must report 0 clashes under 2.2 A winner_gal / 2.5 A other-sugar gates
    sc_motif = optc.score_optionc_ca2_backbone(ch_b, ch_a, gly_map, ca_xyz, full_bare_map=None, winner_gal="M")
    assert sc_motif["n_ca_prot_ligands"] == 5
    assert sc_motif["gal_o3_o4_ok"] is True
    assert sc_motif["winner_gal_clash_22A"] == 0
    assert sc_motif["other_sugar_clash_25A"] == 0
    assert sc_motif["sugar_clash_25A"] == 0

    # Pad to a compact 105-aa scaffold placed cleanly away from A3G3F -> full ca2_pass with 2.476 A H-bond intact
    resnames = list(ch_b.resnames)
    resids = list(ch_b.resids)
    atom_names = list(ch_b.atom_names)
    elements = list(ch_b.elements)
    xyz_list = ch_b.xyz.tolist()
    atom_res = ch_b.atom_res.tolist()
    base_center = ch_b.xyz.mean(axis=0) + np.array([-14.0, -14.0, -10.0])
    n0 = len(resnames)
    for j in range(100):
        r_idx = n0 + j
        ang = 0.35 * j
        rad = 5.0 + (j % 5) * 1.1
        pt = base_center + np.array([rad * np.cos(ang), rad * np.sin(ang), (j // 10) * 1.4])
        resnames.append("ALA")
        resids.append(100 + j)
        atom_names.append("CA")
        elements.append("C")
        xyz_list.append(pt.tolist())
        atom_res.append(r_idx)
    full_binder = structure.ChainAtoms(
        "B", resnames, resids, atom_names, elements, np.asarray(xyz_list), np.asarray(atom_res)
    )
    sc_full = optc.score_optionc_ca2_backbone(full_binder, ch_a, gly_map, ca_xyz, full_bare_map=None, winner_gal="M")
    assert sc_full["winner_gal_clash_22A"] == 0
    assert sc_full["other_sugar_clash_25A"] == 0
    assert sc_full["sugar_clash_25A"] == 0
    assert sc_full["pass_mode"] == "ca2_pass"

    # True steric clash at 2.10 A against GAL M must be rejected
    bad_m_xyz = np.vstack([xyz_list, (gly_map["M"].xyz[0] + np.array([2.10, 0.0, 0.0])).tolist()])
    bad_m_binder = structure.ChainAtoms(
        "B",
        resnames + ["ALA"],
        resids + [201],
        atom_names + ["CA"],
        elements + ["C"],
        bad_m_xyz,
        np.asarray(atom_res + [len(resnames)]),
    )
    sc_bad_m = optc.score_optionc_ca2_backbone(bad_m_binder, ch_a, gly_map, ca_xyz, full_bare_map=None, winner_gal="M")
    assert sc_bad_m["winner_gal_clash_22A"] >= 1
    assert sc_bad_m["sugar_clash_25A"] >= 1
    assert sc_bad_m["pass_mode"] == "reject"

    # True non-coordinated sugar clash at 2.35 A against GAL L must also be rejected (2.5 A cutoff on other sugars)
    bad_l_xyz = np.vstack([xyz_list, (gly_map["L"].xyz[0] + np.array([2.35, 0.0, 0.0])).tolist()])
    bad_l_binder = structure.ChainAtoms(
        "B",
        resnames + ["ALA"],
        resids + [202],
        atom_names + ["CA"],
        elements + ["C"],
        bad_l_xyz,
        np.asarray(atom_res + [len(resnames)]),
    )
    sc_bad_l = optc.score_optionc_ca2_backbone(bad_l_binder, ch_a, gly_map, ca_xyz, full_bare_map=None, winner_gal="M")
    assert sc_bad_l["other_sugar_clash_25A"] >= 1
    assert sc_bad_l["sugar_clash_25A"] >= 1
    assert sc_bad_l["pass_mode"] == "reject"

