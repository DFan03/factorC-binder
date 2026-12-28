"""Unit tests for Wave 14 Phase 1 `wave14_gal_triad_geometry.py`."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
GLYCO_SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(GLYCO_SCRIPTS_DIR), str(HALL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import structure  # noqa: E402
import wave14_gal_triad_geometry as w14  # noqa: E402


# Representative 4C1 beta-D-Galactopyranose ring template (Angstroms)
_GAL_TEMPLATE: dict[str, np.ndarray] = {
    "C1": np.array([1.40, 0.00, 0.00]),
    "C2": np.array([0.70, 1.25, 0.35]),
    "C3": np.array([-0.75, 1.20, -0.15]),
    "C4": np.array([-1.45, -0.05, 0.35]),
    "C5": np.array([-0.70, -1.30, -0.10]),
    "O5": np.array([0.65, -1.20, 0.25]),
    "C6": np.array([-1.35, -2.55, 0.45]),
    "O2": np.array([1.35, 2.40, -0.15]),
    "O3": np.array([-1.40, 2.38, 0.25]),
    "O4": np.array([-1.45, -0.05, 1.78]),  # axial -O4 on +z (opposite B-face)
    "O6": np.array([-0.65, -3.70, 0.05]),
}


def _make_gal_chain(chain_id: str, shift: np.ndarray, rot: np.ndarray | None = None) -> structure.ChainAtoms:
    r = np.eye(3) if rot is None else rot
    names = list(_GAL_TEMPLATE.keys())
    xyz = np.asarray([(_GAL_TEMPLATE[an] @ r.T) + shift for an in names], dtype=np.float64)
    els = [an[0] for an in names]
    return structure.ChainAtoms(
        chain_id=chain_id,
        resnames=["0LB"],
        resids=[1],
        atom_names=names,
        elements=els,
        xyz=xyz,
        atom_res=np.zeros(len(names), dtype=np.int64),
    )


def _make_protein_chain(
    chain_id: str,
    resids: list[int],
    resnames: list[str],
    ca_coords: np.ndarray,
) -> structure.ChainAtoms:
    atom_names: list[str] = []
    elements: list[str] = []
    xyz: list[np.ndarray] = []
    atom_res: list[int] = []
    for idx, ca in enumerate(ca_coords):
        for an, el, off in (
            ("N", "N", np.array([-1.2, 0.0, 0.0])),
            ("CA", "C", np.array([0.0, 0.0, 0.0])),
            ("C", "C", np.array([1.2, 0.0, 0.0])),
            ("CB", "C", np.array([0.0, 1.4, 0.0])),
        ):
            atom_names.append(an)
            elements.append(el)
            xyz.append(ca + off)
            atom_res.append(idx)
    return structure.ChainAtoms(
        chain_id=chain_id,
        resnames=resnames,
        resids=resids,
        atom_names=atom_names,
        elements=elements,
        xyz=np.asarray(xyz, dtype=np.float64),
        atom_res=np.asarray(atom_res, dtype=np.int64),
    )


def _make_synthetic_frame(
    frame_idx: int,
    gal_shifts: dict[str, np.ndarray],
    *,
    gal_rots: dict[str, np.ndarray] | None = None,
    shift_all: np.ndarray | None = None,
    s4_polar_ca: np.ndarray | None = None,
) -> tuple[dict[str, object], structure.ChainAtoms]:
    """Create matched synthetic `full994` and MD Sushi 4-5 + A3G3F frame."""
    full_rids = list(range(540, 635))
    full_rns = ["ALA"] * len(full_rids)
    # Put polar residues inside Sushi 4 [549..620] and N599 anchor
    for i, rid in enumerate(full_rids):
        if rid == 599:
            full_rns[i] = "ASN"
        elif rid in (580, 585, 590, 605):
            full_rns[i] = "GLU" if rid % 2 == 0 else "LYS"

    # Place Sushi 4-5 along x-axis at z = -15 A, with residue 540..548 (Sushi 3 proxy) at (-20..0, 20, 0)
    full_cas = []
    for rid in full_rids:
        if rid < 549:
            full_cas.append(np.array([float(rid - 549) * 3.8, 12.0, -5.0]))
        else:
            full_cas.append(np.array([float(rid - 549) * 0.5, 0.0, -15.0]))
    full_cas_arr = np.asarray(full_cas, dtype=np.float64)
    if s4_polar_ca is not None:
        # Move residue 585 (index 585 - 540 = 45) to requested location
        full_cas_arr[585 - 540] = s4_polar_ca

    fb_target = _make_protein_chain("A", full_rids, full_rns, full_cas_arr)

    # MD crop (1..78 corresponds to 549..626, offset +548)
    s45_rids = list(range(1, 79))
    s45_rns = [full_rns[rid + 548 - 540] for rid in s45_rids]
    s45_cas = full_cas_arr[9:9 + len(s45_rids)].copy()
    if shift_all is not None:
        s45_cas = s45_cas + shift_all
    md_target = _make_protein_chain("A", s45_rids, s45_rns, s45_cas)
    # Add ND2 on N599 (crop resid 51 -> index 50)
    # Not strictly needed since CA is used for anchor, but keep glycan C..N
    g_chains: dict[str, structure.ChainAtoms] = {}
    sh = np.zeros(3) if shift_all is None else shift_all
    for cid in ("C", "D", "E", "F", "G", "H", "I", "J", "K"):
        base_shift = np.array([15.0 + 2.0 * (ord(cid) - ord("C")), -6.0, -8.0]) + sh
        ch = _make_gal_chain(cid, base_shift)
        resn = "VMB" if cid == "F" else ("2MA" if cid == "H" else "4YB")
        ch = structure.ChainAtoms(
            chain_id=cid,
            resnames=[resn],
            resids=[1],
            atom_names=ch.atom_names,
            elements=ch.elements,
            xyz=ch.xyz,
            atom_res=ch.atom_res,
        )
        g_chains[cid] = ch
    for arm in ("L", "M", "N"):
        rot = None if gal_rots is None else gal_rots.get(arm)
        g_chains[arm] = _make_gal_chain(arm, gal_shifts[arm] + sh, rot=rot)

    frame = {
        "frame_idx": frame_idx,
        "target": md_target,
        "glycan_chains": g_chains,
    }
    return frame, fb_target


def test_joint_distance_distribution_and_kmedoids_filtering() -> None:
    triples = [
        (15.0, 20.0, 25.0),
        (15.2, 20.1, 25.2),
        (22.0, 22.5, 23.0),
    ]
    weights = [0.4, 0.4, 0.2]
    dist = w14.compute_joint_distance_distribution(triples, weights, bin_width_A=5.0)
    assert abs(sum(b["probability"] for b in dist["joint_bins"]) - 1.0) < 1e-6
    assert dist["joint_bins"][0]["probability"] == pytest.approx(0.8, abs=1e-4)
    assert dist["marginals"]["d_LM"]["median"] == pytest.approx(15.2, abs=0.3)

    # K-medoids on 4 frames: 3 tight cluster-1 frames + 1 outlier (0.25 >= 0.15)
    shifts_a = {
        "L": np.array([0.0, 0.0, 0.0]),
        "M": np.array([18.0, 0.0, 0.0]),
        "N": np.array([9.0, 15.0, 0.0]),
    }
    shifts_b = {
        "L": np.array([0.0, 0.0, 0.0]),
        "M": np.array([28.0, 0.0, 0.0]),
        "N": np.array([14.0, 22.0, 0.0]),
    }
    frames = []
    fb_target = None
    for i in range(3):
        fr, fb_target = _make_synthetic_frame(i + 1, {k: v + i * 0.1 for k, v in shifts_a.items()})
        frames.append(fr)
    fr_out, _ = _make_synthetic_frame(4, shifts_b)
    frames.append(fr_out)
    assert fb_target is not None
    meds = w14.cluster_basin_kmedoids(frames, fb_target, n_clusters=2, min_weight=0.15)
    assert len(meds) == 2
    assert meds[0]["population_weight"] == pytest.approx(0.75, abs=1e-3)
    assert meds[1]["population_weight"] == pytest.approx(0.25, abs=1e-3)
    assert all(m["selected_ge_min_weight"] for m in meds)


def test_gal_vectors_bface_normal_and_bouquet_geometry() -> None:
    # Verify B-face normal points opposite axial O4 in 4C1 Gal
    gal_l = _make_gal_chain("L", np.array([0.0, 0.0, 0.0]))
    vec = w14.compute_gal_vectors_and_normals(gal_l)
    assert float(np.dot(vec["o4"] - vec["c4"], vec["n_b"])) < 0.0
    assert float(np.linalg.norm(vec["v_14"])) == pytest.approx(1.0, abs=1e-6)
    assert float(np.linalg.norm(vec["n_b"])) == pytest.approx(1.0, abs=1e-6)

    # Rotate M by 90 deg around z, verify v_14 angle ~90 deg
    rot90_z = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    gal_m = _make_gal_chain("M", np.array([20.0, 0.0, 0.0]), rot=rot90_z)
    vec_m = w14.compute_gal_vectors_and_normals(gal_m)
    assert w14._angle_deg(vec["v_14"], vec_m["v_14"]) == pytest.approx(90.0, abs=1.0)


def test_approach_solid_angle_and_sasa_obstruction() -> None:
    rays = w14.fibonacci_sphere(128)
    cen = np.array([0.0, 0.0, 0.0])
    # Place dense wall in +z half-space at z = 10 A covering x,y in [-30, 30]
    grid = np.array(
        [[x, y, 10.0] for x in np.linspace(-25, 25, 11) for y in np.linspace(-25, 25, 11)],
        dtype=np.float64,
    )
    from scipy.spatial import cKDTree

    frac_half = w14._compute_approach_solid_angle(cen, cKDTree(grid), rays, clear_radius_A=4.0)
    assert 0.35 <= frac_half <= 0.65
    assert w14._compute_approach_solid_angle(cen, None, rays) == 1.0

    # Verify Shrake-Rupley SASA drops when an obstacle sits next to Gal
    fr, fb = _make_synthetic_frame(
        1,
        {
            "L": np.array([15.0, 0.0, 0.0]),
            "M": np.array([-15.0, 0.0, 0.0]),
            "N": np.array([0.0, 18.0, 0.0]),
        },
        shift_all=np.array([12.0, -4.0, 5.0]),
    )
    fb_split = w14._split_full_bare_domains(fb)
    res_clear = w14.compute_frame_geometry_and_sasa(fr, fb, fb_split, rays)
    assert res_clear["sushi4_align_rmsd_A"] == pytest.approx(0.0, abs=1e-3)
    assert res_clear["per_gal"]["L"]["O4_sasa_A2"] > 10.0
    assert res_clear["man_H_O6_sasa_A2"] > 0.0


def test_clash_gate_crd_crd_full994_hub_and_sushi4_proximity() -> None:
    # Build synthetic single-site lectin template whose pocket surrounds Gal and extends 15 A in -x
    gal_ring = np.asarray([_GAL_TEMPLATE[an] for an in w14.RING_ALIGN_ATOMS], dtype=np.float64)
    # 4-residue dummy lectin with N-term at (-5, 0, -6) and C-term at (-5, 0, -10), body extending to (-12, 0, 0)
    p_cas = np.array([[-5.0, 0.0, -6.0], [-9.0, 0.0, -3.0], [-11.0, 0.0, -5.0], [-5.0, 0.0, -10.0]])
    p_ch = _make_protein_chain("A", [1, 2, 3, 4], ["ALA", "SER", "ASP", "LEU"], p_cas)
    tpl = w14.LectinTemplate(
        name="gal3_1kjl_c173s",
        pdb_id="SYN1",
        protein_xyz=p_ch.xyz,
        protein_resids=np.asarray([1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4], dtype=np.int64),
        protein_resnames=("ALA",) * 4 + ("SER",) * 4 + ("ASP",) * 4 + ("LEU",) * 4,
        protein_atom_names=("N", "CA", "C", "CB") * 4,
        protein_elements=("N", "C", "C", "C") * 4,
        n_term_ca=p_cas[0],
        c_term_ca=p_cas[-1],
        n_term_resid=1,
        c_term_resid=4,
        n_res=4,
        n_cys=0,
        n_pro=0,
        sites=(w14.LectinSugarSite("s1", "B", "GAL", 1, gal_ring),),
    )

    # Case A: Too-close Gal arms (5 A apart -> CRD-CRD clashes > 0)
    fr_close, fb = _make_synthetic_frame(
        1,
        {
            "L": np.array([0.0, 0.0, 20.0]),
            "M": np.array([4.0, 0.0, 20.0]),
            "N": np.array([2.0, 3.0, 20.0]),
        },
        s4_polar_ca=np.array([0.0, 0.0, 10.0]),
    )
    fb_split = w14._split_full_bare_domains(fb)
    cg_close = w14.run_clash_gate_on_medoid(
        fr_close, {"cluster_id": 1, "population_weight": 0.5}, {"gal3_1kjl_c173s": tpl}, fb, fb_split
    )
    assert cg_close["scaffolds"]["3x_gal3_1kjl_c173s"]["crd_crd_clashes_25A"] > 0
    assert cg_close["scaffolds"]["3x_gal3_1kjl_c173s"]["clash_gate_pass"] is False

    # Case B: Well-separated Gal arms (25 A apart, high above full994, near Sushi 4 polar res 585 at z=10)
    fr_clear, fb2 = _make_synthetic_frame(
        2,
        {
            "L": np.array([0.0, 0.0, 20.0]),
            "M": np.array([25.0, 0.0, 20.0]),
            "N": np.array([12.5, 22.0, 20.0]),
        },
        s4_polar_ca=np.array([2.0, 0.0, 10.0]),
    )
    fb2_split = w14._split_full_bare_domains(fb2)
    cg_clear = w14.run_clash_gate_on_medoid(
        fr_clear, {"cluster_id": 1, "population_weight": 0.5}, {"gal3_1kjl_c173s": tpl}, fb2, fb2_split
    )
    sc = cg_clear["scaffolds"]["3x_gal3_1kjl_c173s"]
    assert sc["crd_crd_clashes_25A"] == 0
    assert sc["crd_full994_clashes_25A"] == 0
    assert sc["clash_gate_pass"] is True
    # Polar Sushi 4 residue 585 (mature 585 -> UniProt 610) sits ~4-8 A from N/C/CRD_L -> captured in proximity map!
    r585 = [p for p in sc["sushi4_proximity_map"]["polar_residues_within_14A"] if p["mature_resid"] == 585]
    assert len(r585) == 1
    assert r585[0]["uniprot_resid"] == 610

    # Regression Case C: ring_fit_rmsd > 1.5 A MUST fail clash_gate_pass even with 0 clashes
    al_clear = w14._align_frame_to_full994(fr_clear, fb2)
    ev_bad_rmsd = w14._eval_placed_modules_against_target(
        "bad_rmsd_test",
        {"mod1": {"xyz": np.array([[50.0, 50.0, 50.0]]), "n_ca": np.array([50.0, 50.0, 50.0]), "c_ca": np.array([52.0, 50.0, 50.0])}},
        {"L": 1.65},
        al_clear,
        fb2_split,
    )
    assert ev_bad_rmsd["crd_crd_clashes_25A"] == 0
    assert ev_bad_rmsd["crd_full994_clashes_25A"] == 0
    assert ev_bad_rmsd["clash_gate_pass"] is False

    # Regression Case D: Sushi 4 [549..620] clash < 2.5 A MUST fail clash_gate_pass
    s4_ca = al_clear["target"]._atom_coord(585 - 549, "CA")
    assert s4_ca is not None
    ev_s4_clash = w14._eval_placed_modules_against_target(
        "s4_clash_test",
        {"mod1": {"xyz": np.array([s4_ca + np.array([1.0, 0.0, 0.0])]), "n_ca": s4_ca, "c_ca": s4_ca + np.array([5.0, 0.0, 0.0])}},
        {"L": 0.1},
        al_clear,
        fb2_split,
    )
    assert ev_s4_clash["crd_sushi4_patch_clashes_25A"] == 1
    assert ev_s4_clash["crd_full994_clashes_25A"] == 0
    assert ev_s4_clash["clash_gate_pass"] is False

    # Regression Case E: core_stem_CH (C..H) clash fails clash_gate_pass, whereas link_glcnac_IJK (I/J/K) is diagnostic only
    h_pt = al_clear["glycan_chains"]["H"].xyz[0]
    ev_ch_clash = w14._eval_placed_modules_against_target(
        "ch_clash_test",
        {"mod1": {"xyz": np.array([h_pt + np.array([0.8, 0.0, 0.0])]), "n_ca": h_pt, "c_ca": h_pt + np.array([5.0, 0.0, 0.0])}},
        {"L": 0.1},
        al_clear,
        fb2_split,
    )
    assert ev_ch_clash["crd_core_stem_CH_clashes_25A"] == 1
    assert ev_ch_clash["clash_gate_pass"] is False

    i_pt = al_clear["glycan_chains"]["I"].xyz[0]
    ev_ijk_clash = w14._eval_placed_modules_against_target(
        "ijk_clash_test",
        {"mod1": {"xyz": np.array([i_pt + np.array([0.8, 0.0, 0.0])]), "n_ca": i_pt, "c_ca": i_pt + np.array([5.0, 0.0, 0.0])}},
        {"L": 0.1},
        al_clear,
        fb2_split,
    )
    assert ev_ijk_clash["crd_core_stem_CH_clashes_25A"] == 0
    assert ev_ijk_clash["crd_link_glcnac_IJK_clashes_25A"] == 1
    assert ev_ijk_clash["clash_gate_pass"] is True
    assert ev_ijk_clash["clash_gate_strict_pass"] is False


def test_real_crystal_lectins_and_preclustered_medoid_loader(tmp_path: Path) -> None:
    lectin_dir = REPO_ROOT / "glyco_binders" / "inputs" / "wave14_lectins"
    if not (lectin_dir / "1KJL.pdb").exists():
        pytest.skip("Crystal lectin PDBs not present")
    templates = w14.load_default_lectin_templates(lectin_dir)
    assert templates["gal3_1kjl_c173s"].n_cys == 0
    assert templates["gal3_3zsj_c173s"].n_cys == 0
    assert templates["asgpr_5jpv"].n_res == 128
    assert templates["asgpr_5jpv"].n_cys == 6
    assert templates["asgpr_1dv8"].n_res == 128
    assert templates["asgpr_1dv8"].n_cys == 6
    assert len(templates["ew29ch_2zqn"].sites) == 2
    assert len(templates["mitsuba1_5xg5"].sites) == 3
    assert templates["mitsuba1_5xg5"].n_res == 143
    assert templates["mitsuba1_5xg5"].n_term_resid == 1
    assert templates["mitsuba1_5xg5"].c_term_resid == 143
    assert templates["mitsuba1_5xg5"].n_cys == 0

    # Test preclustered medoid directory loader if local gg_05ns staging dir exists
    gg_dir = REPO_ROOT / "glyco_binders" / "results" / "wave12_milestone2_staging" / "apo_glycan"
    if gg_dir.exists():
        ens = w14.load_md_ensemble(gg_dir)
        assert ens["source_mode"] == "preclustered_medoids"
        assert len(ens["frames"]) == 5
        assert sum(ens["weights"]) == pytest.approx(1.0, abs=1e-3)
        out_json = tmp_path / "out.json"
        fb_path = w14.resolve_full_bare_cif()
        fb_cx = structure.load_structure(fb_path, target_chain="A", binder_chain="A")
        fb_t = fb_cx.all_chains.get("A", fb_cx.target)
        res = w14.analyze_basin_ensemble(
            "gg_test",
            ens,
            fb_t,
            w14._split_full_bare_domains(fb_t),
            templates=templates,
            run_clash_gate=True,
        )
        out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
        assert res["clustering"]["n_selected_medoids"] >= 3
        assert len(res["clash_gate"]) == res["clustering"]["n_selected_medoids"]
        cg0 = res["clash_gate"][0]["scaffolds"]
        assert "mixed_gal3_asgpr_best" in cg0
        assert cg0["mitsuba1_5xg5_3site_best"]["termini_and_hub"]["single_chain_intrinsic"] is True
        assert cg0["mitsuba1_5xg5_3site_best"]["termini_and_hub"]["best_linear_max_cn_gap_A"] == 0.0

    # Test single-module termini metrics directly & multi-model traj Frame-0 skip + CLI
    single_term = w14._compute_termini_and_hub_metrics(
        {"single": (np.array([0.0, 0.0, 0.0]), np.array([10.0, 0.0, 0.0]))},
        None,
    )
    assert single_term["single_chain_intrinsic"] is True
    assert single_term["nc_distances_A"]["single_intrinsic_NC"] == pytest.approx(10.0, abs=1e-2)

    r1_traj = REPO_ROOT / "glyco_binders" / "runs" / "wave13_colab_md_apogly_r1_gg" / "live_sync" / "apo_glycan_traj.pdb"
    if r1_traj.exists():
        ens_no_ref = w14.load_md_ensemble(r1_traj, include_ref_frame=False)
        ens_with_ref = w14.load_md_ensemble(r1_traj, include_ref_frame=True)
        assert len(ens_with_ref["frames"]) == len(ens_no_ref["frames"]) + 1
        cli_out = tmp_path / "cli_out.json"
        argv_save = sys.argv
        try:
            sys.argv = [
                "wave14_gal_triad_geometry.py",
                "--ensemble",
                f"r1={r1_traj}",
                "--run-clash-gate",
                "--out-json",
                str(cli_out),
            ]
            assert w14.main() == 0
        finally:
            sys.argv = argv_save
        loaded = json.loads(cli_out.read_text(encoding="utf-8"))
        assert "r1" in loaded["basins"]
