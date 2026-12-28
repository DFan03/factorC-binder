"""Unit and mock integration tests for Wave 14D Stage 3 paired explicit-solvent trimer MD."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from af3_hall import structure  # noqa: E402
import run_wave14b_5state_counterscreen as cs5  # noqa: E402
import run_wave14b_trivalent_designs as w14b  # noqa: E402
import run_wave14d_stage3_trimer_md as s3md  # noqa: E402


def _fmt_atom(
    serial: int,
    name: str,
    resname: str,
    chain: str,
    resid: int,
    xyz: tuple[float, float, float],
    element: str,
    het: bool = False,
) -> str:
    rec = "HETATM" if het else "ATOM  "
    an = f" {name:<3s}" if len(name) < 4 else f"{name:<4s}"
    return (
        f"{rec}{serial:5d} {an} {resname:>3s} {chain:1s}{resid:4d}    "
        f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 20.00          {element:>2s}\n"
    )


def _write_minimal_full_bare_cif(path: Path, s4_ca_coords: list[tuple[float, float, float]]) -> None:
    lines = [
        "data_full_bare_mock\n",
        "loop_\n",
        "_atom_site.group_PDB\n",
        "_atom_site.id\n",
        "_atom_site.type_symbol\n",
        "_atom_site.label_atom_id\n",
        "_atom_site.label_comp_id\n",
        "_atom_site.label_asym_id\n",
        "_atom_site.label_seq_id\n",
        "_atom_site.Cartn_x\n",
        "_atom_site.Cartn_y\n",
        "_atom_site.Cartn_z\n",
        "_atom_site.occupancy\n",
        "_atom_site.B_iso_or_equiv\n",
        "_atom_site.auth_seq_id\n",
        "_atom_site.auth_asym_id\n",
    ]
    aid = 1
    for i, (x, y, z) in enumerate(s4_ca_coords):
        rid = 549 + i
        lines.append(
            f"ATOM {aid} C CA ALA A {rid} {x:.3f} {y:.3f} {z:.3f} 1.00 20.00 {rid} A\n"
        )
        aid += 1
    # Distant outside domain residue so domain_heavy_xyz is non-empty and clash-free
    lines.append(f"ATOM {aid} C CA ALA A 300 250.000 250.000 250.000 1.00 20.00 300 A\n")
    path.write_text("".join(lines), encoding="utf-8")


def _build_binder_chain_lines(
    serial_start: int,
    chain: str,
    center: np.ndarray,
    *,
    gal_center: np.ndarray,
    sb_partner_pt: np.ndarray | None = None,
) -> tuple[list[str], int]:
    """Build synthetic binder chain `chain` containing resids 35 (GLU), 62, 69 (W181), 72 (E184)."""
    lines: list[str] = []
    s = serial_start
    #GLU 35 (salt bridge partner near A:ARG22 if provided)
    glu35 = sb_partner_pt if sb_partner_pt is not None else (center + np.array([2.0, -4.0, 0.0]))
    lines.append(_fmt_atom(s, "CA", "GLU", chain, 35, tuple(glu35 + np.array([2.5, 0.0, 0.0])), "C"))
    s += 1
    lines.append(_fmt_atom(s, "OE1", "GLU", chain, 35, tuple(glu35), "O"))
    s += 1

    # Pocket 46, 50, 62, 74 CA anchors
    for rid in (46, 50, 62, 74):
        pt = gal_center + np.array([3.6 + 0.1 * (rid - 46), 2.5, 0.0])
        lines.append(_fmt_atom(s, "CA", "ASN" if rid == 62 else "ARG", chain, rid, tuple(pt), "C"))
        s += 1

    # W181 at local resid 69 (TRP aromatic ring within <= 4.0 A of Gal C3/C5)
    w_base = gal_center + np.array([0.0, 0.0, 3.8])
    lines.append(_fmt_atom(s, "CA", "TRP", chain, 69, tuple(w_base + np.array([0.0, 2.0, 1.0])), "C"))
    s += 1
    ring_offsets = {
        "CG": (0.0, 0.0, 0.0),
        "CD1": (1.2, 0.0, 0.0),
        "CD2": (-0.6, 1.1, 0.0),
        "NE1": (1.5, 1.2, 0.0),
        "CE2": (0.4, 1.9, 0.0),
        "CE3": (-1.9, 1.5, 0.0),
        "CZ2": (0.1, 3.2, 0.0),
        "CZ3": (-2.2, 2.8, 0.0),
        "CH2": (-1.2, 3.6, 0.0),
    }
    for an, off in ring_offsets.items():
        el = "N" if an == "NE1" else "C"
        lines.append(_fmt_atom(s, an, "TRP", chain, 69, tuple(w_base + np.array(off)), el))
        s += 1

    # E184 at local resid 72 (OE1/OE2 within <= 2.9 A of Gal O3/O4)
    e_base = gal_center + np.array([0.8, 2.7, 0.0])
    lines.append(_fmt_atom(s, "CA", "GLU", chain, 72, tuple(e_base + np.array([1.2, 1.2, 0.0])), "C"))
    s += 1
    lines.append(_fmt_atom(s, "OE1", "GLU", chain, 72, tuple(e_base), "O"))
    s += 1
    lines.append(_fmt_atom(s, "OE2", "GLU", chain, 72, tuple(e_base + np.array([1.1, 0.2, 0.0])), "O"))
    s += 1
    return lines, s


def _build_sugar_chain_lines(
    serial_start: int,
    chain: str,
    resname: str,
    center: np.ndarray,
    *,
    atom_overrides: dict[str, np.ndarray] | None = None,
) -> tuple[list[str], int]:
    lines: list[str] = []
    s = serial_start
    ov = atom_overrides or {}
    atoms = [
        ("C1", (0.0, 0.0, 0.0), "C"),
        ("C2", (1.4, 0.0, 0.0), "C"),
        ("C3", (2.0, 1.2, 0.0), "C"),
        ("C4", (1.2, 2.4, 0.0), "C"),
        ("C5", (-0.2, 2.3, 0.0), "C"),
        ("O5", (-0.7, 1.1, 0.0), "O"),
        ("O3", (1.6, 1.6, 0.0), "O"),
        ("O4", (0.8, 2.6, 0.0), "O"),
        ("O6", (-1.1, 3.3, 0.0), "O"),
    ]
    for an, off, el in atoms:
        pt = ov.get(an, center + np.array(off))
        lines.append(_fmt_atom(s, an, resname, chain, 1, tuple(pt), el, het=True))
        s += 1
    for extra_an, pt in sorted(ov.items()):
        if all(extra_an != a[0] for a in atoms):
            el = "O" if extra_an.startswith("O") else "C"
            lines.append(_fmt_atom(s, extra_an, resname, chain, 1, tuple(pt), el, het=True))
            s += 1
    return lines, s


def _write_synthetic_arm_pdb_and_json(
    pdb_path: Path,
    json_path: Path,
    *,
    arm_name: str,
    s4_ca_coords: list[tuple[float, float, float]],
) -> None:
    lines: list[str] = []
    s = 1
    # Target Chain A: residues 1..84 (local 1..72 = mature 549..620; 22 = ARG570; 76 = NLN624)
    for i, (x, y, z) in enumerate(s4_ca_coords):
        rid = 1 + i
        if rid == 22:
            lines.append(_fmt_atom(s, "CA", "ARG", "A", rid, (x, y, z), "C"))
            s += 1
            lines.append(_fmt_atom(s, "NH1", "ARG", "A", rid, (x + 1.5, y + 0.5, z), "N"))
            s += 1
        elif rid == 76:
            lines.append(_fmt_atom(s, "CA", "NLN", "A", rid, (x, y, z), "C"))
            s += 1
            lines.append(_fmt_atom(s, "ND2", "NLN", "A", rid, (37.5, 18.0, 0.6), "N"))
            s += 1
        else:
            lines.append(_fmt_atom(s, "CA", "SER", "A", rid, (x, y, z), "C"))
            s += 1

    # Gal positions around trimer
    gal_centers = {
        "L": np.array([25.0, 10.0, 20.0]),
        "M": np.array([50.0, 10.0, 20.0]),
        "N": np.array([37.5, 32.0, 20.0]),
    }
    arg22_nh1 = np.array(s4_ca_coords[21]) + np.array([1.5, 0.5, 0.0])

    # Binders B, C, D docked to L, M, N slots respectively
    for bcid, slot in (("B", "L"), ("C", "M"), ("D", "N")):
        sb_pt = (arg22_nh1 + np.array([2.8, 0.0, 0.0])) if bcid == "B" else None
        blines, s = _build_binder_chain_lines(
            s,
            bcid,
            center=gal_centers[slot] + np.array([0.0, 3.0, 4.0]),
            gal_center=gal_centers[slot],
            sb_partner_pt=sb_pt,
        )
        lines.extend(blines)

    # Glycan chains matching AF3 bondedAtomPairs
    sequences = [
        {"protein": {"id": "A", "sequence": "S" * 84}},
        {"protein": {"id": "B", "sequence": "G" * 80}},
        {"protein": {"id": "C", "sequence": "G" * 80}},
        {"protein": {"id": "D", "sequence": "G" * 80}},
    ]
    gly_defs: list[tuple[str, str, str, np.ndarray]] = [
        ("E", "4YB", "NAG", np.array([37.5, 18.0, 2.0])),
        ("P", "4YB", "NAG", np.array([37.5, 18.0, 5.5])),
        ("F", "VMB", "BMA", np.array([37.5, 18.0, 10.0])),
        ("G", "2MA", "MAN", np.array([30.0, 14.0, 14.0])),
        ("H", "XMA" if arm_name == "n624_a4g2f_iso1" else "2MA", "MAN", np.array([45.0, 14.0, 14.0])),
        ("I", "4YB", "NAG", gal_centers["L"] - np.array([0.0, 4.0, 0.0])),
        ("J", "4YB", "NAG", gal_centers["M"] - np.array([0.0, 4.0, 0.0])),
        ("O", "0fA", "FUC", np.array([37.5, 18.0, -3.0])),
    ]
    bonded = [
        [["A", 76, "ND2"], ["E", 1, "C1"]],
        [["E", 1, "O6"], ["O", 1, "C1"]],
        [["E", 1, "O4"], ["P", 1, "C1"]],
        [["P", 1, "O4"], ["F", 1, "C1"]],
        [["F", 1, "O3"], ["G", 1, "C1"]],
        [["F", 1, "O6"], ["H", 1, "C1"]],
        [["G", 1, "O2"], ["I", 1, "C1"]],
        [["G", 1, "O4"], ["J", 1, "C1"]],
    ]

    if arm_name == "pos_n624_a3g3f":
        gly_defs.extend(
            [
                ("K", "4YB", "NAG", gal_centers["N"] - np.array([0.0, 4.0, 0.0])),
                ("L", "0LB", "GAL", gal_centers["L"]),
                ("M", "0LB", "GAL", gal_centers["M"]),
                ("N", "0LB", "GAL", gal_centers["N"]),
            ]
        )
        bonded.extend(
            [
                [["H", 1, "O2"], ["K", 1, "C1"]],
                [["I", 1, "O4"], ["L", 1, "C1"]],
                [["J", 1, "O4"], ["M", 1, "C1"]],
                [["K", 1, "O4"], ["N", 1, "C1"]],
            ]
        )
    elif arm_name == "n624_a4g2f_iso1":
        # Pocket 3 (chain D slot) has NO Gal-N -> D stays empty (>15 A)
        gly_defs.extend(
            [
                ("L", "0LB", "GAL", gal_centers["L"]),
                ("M", "0LB", "GAL", gal_centers["M"]),
            ]
        )
        bonded.extend(
            [
                [["I", 1, "O4"], ["L", 1, "C1"]],
                [["J", 1, "O4"], ["M", 1, "C1"]],
            ]
        )
    elif arm_name == "n624_a3g0f":
        # Terminal 0YB caps, zero Gal residues
        gly_defs = [
            (c, "0YB" if c in ("I", "J") else rn, ccd, pt)
            for c, rn, ccd, pt in gly_defs
        ]

    center_by_cid = {cid: center for cid, _, _, center in gly_defs}
    ov_by_cid: dict[str, dict[str, np.ndarray]] = {}
    for p, c in bonded:
        pc, pa = str(p[0]), str(p[2])
        cc = str(c[0])
        if pc in center_by_cid and cc in center_by_cid:
            ov_by_cid.setdefault(pc, {})[pa] = center_by_cid[cc] - np.array([0.0, 0.0, 1.4])

    for cid, glycam_rn, ccd, center in gly_defs:
        glines, s = _build_sugar_chain_lines(
            s, cid, glycam_rn, center, atom_overrides=ov_by_cid.get(cid)
        )
        lines.extend(glines)
        sequences.append({"ligand": {"id": cid, "ccdCodes": [ccd]}})

    lines.append("TER\nEND\n")
    pdb_path.parent.mkdir(parents=True, exist_ok=True)
    pdb_path.write_text("".join(lines), encoding="utf-8")

    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps({"name": f"test_trimer_{arm_name}", "sequences": sequences, "bondedAtomPairs": bonded}, indent=2),
        encoding="utf-8",
    )


def test_pca_box_transform_and_pdb_preserves_chirality_and_geometry(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    # Build an elongated oblique point cloud so PCA rectangular volume << cubic diagonal volume
    in_pdb = tmp_path / "raw.pdb"
    lines: list[str] = []
    for i in range(40):
        t = (i - 20) * 3.5
        x = 50.0 + 0.70 * t + float(rng.normal(0.0, 2.0))
        y = 30.0 + 0.65 * t + float(rng.normal(0.0, 2.0))
        z = -10.0 + 0.28 * t + float(rng.normal(0.0, 1.5))
        lines.append(_fmt_atom(i + 1, "CA", "ALA", "A", i + 1, (x, y, z), "C"))
    lines.append("SSBOND   1 CYS A    5    CYS A   35                          1555   1555  2.03\n")
    lines.append("CONECT    5   35\nEND\n")
    in_pdb.write_text("".join(lines), encoding="utf-8")

    out_pdb = tmp_path / "aligned.pdb"
    meta = s3md.pca_align_pdb(in_pdb, out_pdb, padding_nm=0.95)
    assert meta["det_R"] == pytest.approx(1.0, abs=1e-5)
    assert meta["max_internal_dist_err_A"] < 1e-3
    assert meta["pca_rect_vol_nm3"] < meta["est_unaligned_cubic_vol_nm3"] * 0.55

    out_text = out_pdb.read_text(encoding="utf-8")
    assert "SSBOND   1 CYS A    5" in out_text
    assert "CONECT    5   35" in out_text
    box_A = meta["box_A"]
    for ln in out_text.splitlines():
        if ln.startswith(("ATOM  ", "HETATM")):
            x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
            assert 0.0 <= x <= box_A[0] + 1e-2
            assert 0.0 <= y <= box_A[1] + 1e-2
            assert 0.0 <= z <= box_A[2] + 1e-2


def test_budget_arm_durations_scales_cleanly_for_high_and_tight_budgets() -> None:
    high = s3md.budget_arm_durations(80.0, remaining_wall_s=8600.0)
    assert 3.0 <= high["pos_n624_a3g3f"] <= 4.0
    assert 1.5 <= high["n624_a4g2f_iso1"] <= 2.0
    assert high["n624_a3g0f"] == pytest.approx(1.5)

    med = s3md.budget_arm_durations(52.0, remaining_wall_s=9500.0)
    for arm in s3md.STAGE3_ARMS:
        assert s3md.MIN_ARM_DURATIONS_NS[arm] <= med[arm] <= s3md.MAX_ARM_DURATIONS_NS[arm]

    tight = s3md.budget_arm_durations(24.0, remaining_wall_s=2400.0)
    for arm in s3md.STAGE3_ARMS:
        assert tight[arm] > 0.5
    assert sum(tight.values()) < sum(high.values())


def test_run_stage3_paired_trimer_md_mock_3arms(tmp_path: Path) -> None:
    s4_ca = [(10.0 + (i % 12) * 2.0, 20.0 + (i // 12) * 3.0, 8.0) for i in range(84)]
    fb_cif = tmp_path / "full_bare.cif"
    _write_minimal_full_bare_cif(fb_cif, s4_ca)

    af3_dir = tmp_path / "af3_inputs"
    pdb_dir = tmp_path / "prep_pdbs"
    states_man = {}
    for arm in s3md.STAGE3_ARMS:
        pdb_p = pdb_dir / f"test_trimer_{arm}.pdb"
        json_p = af3_dir / f"test_trimer_{arm}.json"
        _write_synthetic_arm_pdb_and_json(pdb_p, json_p, arm_name=arm, s4_ca_coords=s4_ca)
        states_man[arm] = {"pdb_path": str(pdb_p)}

    man_p = tmp_path / "prep_manifest.json"
    man_p.write_text(
        json.dumps({"finalists": [{"cand_id": "test_trimer", "binder_chains": ["B", "C", "D"], "states": states_man}]}),
        encoding="utf-8",
    )

    work_dir = tmp_path / "md_work"
    summary_p = tmp_path / "md_summary.json"
    summary = s3md.run_stage3_paired_trimer_md(
        cand_id="test_trimer",
        prep_manifest_json=man_p,
        af3_inputs_dir=af3_dir,
        work_dir=work_dir,
        out_summary_json=summary_p,
        full_bare_cif=fb_cif,
        mock=True,
        save_interval_ps=100.0,
        seed=101,
    )
    assert summary_p.exists()
    for arm in s3md.STAGE3_ARMS:
        assert (work_dir / arm / f".done_md_{arm}").exists()
        assert (work_dir / arm / f"{arm}_md_metrics.json").exists()

    m_pos = summary["arm_metrics"]["pos_n624_a3g3f"]
    m_iso = summary["arm_metrics"]["n624_a4g2f_iso1"]
    m_g0 = summary["arm_metrics"]["n624_a3g0f"]

    assert m_pos["f_3Gal"] >= 0.85
    assert m_pos["per_gal"]["L"]["locked_occ"] >= 0.85
    assert m_pos["per_gal"]["M"]["locked_occ"] >= 0.85
    assert m_pos["per_gal"]["N"]["locked_occ"] >= 0.85
    assert m_pos["core_fuc_c45_max"] == 0
    assert m_pos["full_bare_clash_3A_max"] == 0
    assert len(m_pos["sushi4_salt_bridges"]) >= 1

    assert m_iso["f_3Gal"] == 0.0
    assert m_iso["pocket3_empty_45A_frac"] == 1.0
    assert m_iso["pocket3_chain"] == "D"

    assert m_g0["f_3Gal"] == 0.0
    assert m_g0["total_sugar_hbond_mean"] == 0.0
    assert m_g0["binder_trimer_ca_rmsd_mean_A"] > m_pos["binder_trimer_ca_rmsd_mean_A"]


def test_broken_glycosidic_bond_fails_scorer_and_pre_md_guard(tmp_path: Path) -> None:
    """Prove a 65 A torn glycosidic bond fails BOTH AF3 scorers (Stage 1 & 5-state) and Stage 3 pre-MD guard."""
    s4_ca = [(10.0 + (i % 12) * 2.0, 20.0 + (i // 12) * 3.0, 8.0) for i in range(84)]
    fb_cif = tmp_path / "full_bare.cif"
    _write_minimal_full_bare_cif(fb_cif, s4_ca)

    af3_dir = tmp_path / "af3_inputs"
    pdb_dir = tmp_path / "prep_pdbs"
    states_man = {}
    for arm in s3md.STAGE3_ARMS:
        pdb_p = pdb_dir / f"torn_trimer_{arm}.pdb"
        json_p = af3_dir / f"torn_trimer_{arm}.json"
        _write_synthetic_arm_pdb_and_json(pdb_p, json_p, arm_name=arm, s4_ca_coords=s4_ca)
        states_man[arm] = {"pdb_path": str(pdb_p)}

    # Inject a 65.0 A torn glycosidic bond into chain N (Gal-N moved +65 A away from K:O4!) in pos_n624_a3g3f
    pos_pdb = pdb_dir / "torn_trimer_pos_n624_a3g3f.pdb"
    pos_json = af3_dir / "torn_trimer_pos_n624_a3g3f.json"
    torn_lines = []
    for ln in pos_pdb.read_text(encoding="utf-8").splitlines(True):
        if ln.startswith(("ATOM  ", "HETATM")) and ln[21:22] == "N":
            x, y, z = float(ln[30:38]) + 65.0, float(ln[38:46]), float(ln[46:54])
            ln = f"{ln[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{ln[54:]}"
        torn_lines.append(ln)
    pos_pdb.write_text("".join(torn_lines), encoding="utf-8")

    # 1) Pre-MD guard MUST abort cleanly BEFORE solvating or starting OpenMM MD
    man_p = tmp_path / "prep_manifest.json"
    man_p.write_text(
        json.dumps({"finalists": [{"cand_id": "torn_trimer", "binder_chains": ["B", "C", "D"], "states": states_man}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="covalent glycan gate FAILED"):
        s3md.run_stage3_paired_trimer_md(
            cand_id="torn_trimer",
            prep_manifest_json=man_p,
            af3_inputs_dir=af3_dir,
            work_dir=tmp_path / "md_work",
            out_summary_json=tmp_path / "md_summary.json",
            full_bare_cif=fb_cif,
            mock=True,
        )

    # 2) Convert torn PDB coordinates to synthetic CIF & prove BOTH Stage 1 & 5-state scorers fail it
    torn_cif = tmp_path / "torn_pos.cif"
    cif_lines = [
        "data_torn_pos\n",
        "loop_\n",
        "_atom_site.group_PDB\n",
        "_atom_site.id\n",
        "_atom_site.type_symbol\n",
        "_atom_site.label_atom_id\n",
        "_atom_site.label_comp_id\n",
        "_atom_site.label_asym_id\n",
        "_atom_site.label_seq_id\n",
        "_atom_site.Cartn_x\n",
        "_atom_site.Cartn_y\n",
        "_atom_site.Cartn_z\n",
        "_atom_site.occupancy\n",
        "_atom_site.B_iso_or_equiv\n",
        "_atom_site.auth_seq_id\n",
        "_atom_site.auth_asym_id\n",
    ]
    aid = 1
    for ln in torn_lines:
        if ln.startswith(("ATOM  ", "HETATM")):
            grp = ln[:6].strip()
            an = ln[12:16].strip()
            rn = ln[17:20].strip()
            cid = ln[21:22].strip()
            rid = ln[22:26].strip()
            x, y, z = ln[30:38].strip(), ln[38:46].strip(), ln[46:54].strip()
            el = ln[76:78].strip() or an[0]
            cif_lines.append(f"{grp} {aid} {el} {an} {rn} {cid} {rid} {x} {y} {z} 1.00 20.00 {rid} {cid}\n")
            aid += 1
    torn_cif.write_text("".join(cif_lines), encoding="utf-8")

    sc_torn = w14b.score_wave14b_complex_structure(
        torn_cif, af3_json=pos_json, binder_chains=("B", "C", "D")
    )
    assert sc_torn["n_broken_glycan_bonds"] >= 1
    assert sc_torn["max_glycan_bond_len_A"] >= 64.0
    assert sc_torn["glycan_covalent_ok"] is False

    fake_pass_metrics = {
        **sc_torn,
        "n_gals_engaged_c45": 3,
        "n_gals_o34_33A": 3,
        "n_gals_chpi_43A": 3,
        "full_bare_clash_3A": 0,
        "core_fuc_c45": 0,
        "core_fuc_stem_bsa_pct": 0.0,
    }
    flags = w14b.evaluate_stage1_pass_flags(fake_pass_metrics)
    assert flags["pass_3"] is False
    assert flags["pass_ge2"] is False

    eval_torn = cs5.evaluate_5state_counterscreen(
        {
            "pos_n624_a3g3f": {
                **fake_pass_metrics,
                "per_gal_iptm": {"L": 0.85, "M": 0.85, "N": 0.85},
                "sushi4_polar_bsa_A2": 200.0,
            },
            "n624_a3g0f": {"n_gals_engaged_c45": 0, "core_fuc_c45": 0, "per_gal_iptm": {}},
            "n624_a3g1f": {"n_gals_engaged_c45": 1, "core_fuc_c45": 0, "per_gal_iptm": {"L": 0.55}, "gal_c45": {"L": 8}},
            "n624_a4g2f_iso1": {"n_gals_engaged_c45": 2, "core_fuc_c45": 0, "per_gal_iptm": {"L": 0.55, "M": 0.55}, "gal_c45": {"L": 8, "M": 8}},
            "n624_a4g2f_iso2": {"n_gals_engaged_c45": 2, "core_fuc_c45": 0, "per_gal_iptm": {"L": 0.55, "N": 0.55}, "gal_c45": {"L": 8, "N": 8}},
            "n523_ctld_a3g3f": {"n_gals_engaged_c45": 1, "core_fuc_c45": 0, "per_gal_iptm": {"L": 0.5, "M": 0.2, "N": 0.2}, "target_polar_bsa_A2": 40.0},
        }
    )
    assert eval_torn["total_broken_glycan_bonds"] >= 1
    assert eval_torn["covalent_glycan_ok"] is False
    assert eval_torn["pos_ok"] is False
    assert eval_torn["all_5state_pass"] is False


def test_run_openmm_trimer_arm_resume_modes_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise `run_openmm_trimer_arm` fresh + `.chk` resume without `traj_pdb`/`dcd`/`csv` via mocked OpenMM."""
    import types

    raw_pdb = tmp_path / "raw_trimer.pdb"
    raw_pdb.write_text(
        "".join(
            [
                _fmt_atom(1, "CA", "ALA", "A", 1, (0.0, 0.0, 0.0), "C"),
                _fmt_atom(2, "CA", "ALA", "B", 1, (10.0, 0.0, 0.0), "C"),
                _fmt_atom(3, "CA", "ALA", "C", 1, (0.0, 10.0, 0.0), "C"),
                _fmt_atom(4, "CA", "ALA", "D", 1, (0.0, 0.0, 10.0), "C"),
                "END\n",
            ]
        ),
        encoding="utf-8",
    )

    class _FakeUnitVal:
        def __init__(self, v: Any) -> None:
            self._v = v

        def value_in_unit(self, _u: Any) -> Any:
            return self._v

        def __mul__(self, other: Any) -> Any:
            return _FakeUnitVal(self._v * other)

        def __rmul__(self, other: Any) -> Any:
            return _FakeUnitVal(other * self._v)

        def __rtruediv__(self, other: Any) -> Any:
            return _FakeUnitVal(other / self._v)

        def __pow__(self, other: Any) -> Any:
            return _FakeUnitVal(self._v**other)

    fake_unit = types.ModuleType("openmm.unit")
    fake_unit.amu = 1.0
    fake_unit.nanometer = 1.0
    fake_unit.atmosphere = 1.0
    fake_unit.kelvin = 1.0
    fake_unit.picosecond = 1.0
    fake_unit.femtosecond = 1.0
    fake_unit.dalton = 1.0
    fake_unit.kilojoule_per_mole = 1.0
    fake_unit.angstrom = 1.0

    reporter_calls: list[tuple[str, dict[str, Any]]] = []

    class _FakeState:
        def __init__(self, step_count: int) -> None:
            self._step = step_count

        def getStepCount(self) -> int:
            return self._step

        def getPositions(self, asNumpy: bool = False) -> _FakeUnitVal:  # noqa: N803
            pts = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
            return _FakeUnitVal(pts if asNumpy else pts.tolist())

        def getPeriodicBoxVectors(self, asNumpy: bool = False) -> _FakeUnitVal:  # noqa: N803
            mat = np.diag([50.0, 50.0, 50.0])
            return _FakeUnitVal(mat if asNumpy else mat.tolist())

        def getPeriodicBoxVolume(self) -> _FakeUnitVal:
            return _FakeUnitVal(125.0)

        def getKineticEnergy(self) -> _FakeUnitVal:
            return _FakeUnitVal(10.0)

    class _FakeContext:
        def __init__(self) -> None:
            self.params: dict[str, float] = {}
            self.step_count = 0

        def setPositions(self, _pos: Any) -> None:
            pass

        def setParameter(self, k: str, v: float) -> None:
            self.params[k] = float(v)

        def setVelocitiesToTemperature(self, _t: Any, _s: int) -> None:
            pass

        def getState(self, **_kwargs: Any) -> _FakeState:
            return _FakeState(self.step_count)

    class _FakeSimulation:
        def __init__(self, topology: Any, system: Any, integrator: Any, platform: Any, props: Any = None) -> None:
            self.topology = topology
            self.system = system
            self.integrator = integrator
            self.platform = platform
            self.props = props
            self.context = _FakeContext()
            self.reporters: list[Any] = []
            self.currentStep = 0

        def minimizeEnergy(self, maxIterations: int = 1000) -> None:  # noqa: N803
            pass

        def step(self, n: int) -> None:
            self.currentStep += int(n)
            self.context.step_count = self.currentStep

        def loadCheckpoint(self, _path: str) -> None:
            self.context.step_count = 1000
            self.currentStep = 1000

        def saveCheckpoint(self, path: str) -> None:
            Path(path).write_bytes(b"CHK")

    class _FakeStateDataReporter:
        def __init__(self, path: str, interval: int, **kwargs: Any) -> None:
            reporter_calls.append(("state", {"path": path, "interval": interval, **kwargs}))

    class _FakeDCDReporter:
        def __init__(self, path: str, interval: int, **kwargs: Any) -> None:
            reporter_calls.append(("dcd", {"path": path, "interval": interval, **kwargs}))

    class _FakeCheckpointReporter:
        def __init__(self, path: str, interval: int) -> None:
            reporter_calls.append(("chk", {"path": path, "interval": interval}))

    class _FakePDBFile:
        @staticmethod
        def writeFile(_topo: Any, _pos: Any, fh: Any, keepIds: bool = True) -> None:  # noqa: N803
            fh.write("END\n")

    fake_app = types.ModuleType("openmm.app")
    fake_app.PME = "PME"
    fake_app.HBonds = "HBonds"
    fake_app.Simulation = _FakeSimulation
    fake_app.CheckpointReporter = _FakeCheckpointReporter
    fake_app.StateDataReporter = _FakeStateDataReporter
    fake_app.DCDReporter = _FakeDCDReporter
    fake_app.PDBFile = _FakePDBFile

    class _FakePlatform:
        def __init__(self, name: str) -> None:
            self._name = name

        def getName(self) -> str:
            return self._name

    class _FakeForce:
        def addGlobalParameter(self, *_a: Any) -> None:
            pass

        def addPerParticleParameter(self, *_a: Any) -> None:
            pass

        def addParticle(self, *_a: Any) -> None:
            pass

        def setRandomNumberSeed(self, *_a: Any) -> None:
            pass

    class _FakeSystem:
        def addForce(self, *_a: Any) -> None:
            pass

        def getNumParticles(self) -> int:
            return 4

        def getParticleMass(self, _i: int) -> _FakeUnitVal:
            return _FakeUnitVal(12.0)

        def getNumConstraints(self) -> int:
            return 0

        def getNumForces(self) -> int:
            return 0

        def getNumConstraints(self) -> int:
            return 0

        def getNumForces(self) -> int:
            return 0

    class _FakeAtom:
        def __init__(self, idx: int, cid: str) -> None:
            self.index = idx
            self.name = "CA"
            self.element = types.SimpleNamespace(symbol="C")
            self.residue = types.SimpleNamespace(name="ALA", id="1", chain=types.SimpleNamespace(id=cid))

    fake_openmm = types.ModuleType("openmm")
    fake_openmm.app = fake_app
    fake_openmm.unit = fake_unit
    fake_openmm.CustomExternalForce = lambda *_a: _FakeForce()
    fake_openmm.MonteCarloBarostat = lambda *_a: _FakeForce()
    fake_openmm.LangevinMiddleIntegrator = lambda *_a: _FakeForce()
    fake_openmm.Platform = types.SimpleNamespace(
        getNumPlatforms=lambda: 1,
        getPlatform=lambda _i: _FakePlatform("CUDA"),
        getPlatformByName=lambda name: _FakePlatform(name),
    )

    class _FakeFF:
        def createSystem(self, *_a: Any, **_kw: Any) -> _FakeSystem:
            return _FakeSystem()

    class _FakeModeller:
        def __init__(self) -> None:
            self.positions = _FakeUnitVal([[0.0, 0.0, 0.0]] * 4)
            self.topology = types.SimpleNamespace(
                atoms=lambda: [_FakeAtom(0, "A"), _FakeAtom(1, "B"), _FakeAtom(2, "C"), _FakeAtom(3, "D")]
            )

    monkeypatch.setitem(sys.modules, "openmm", fake_openmm)
    monkeypatch.setitem(sys.modules, "openmm.app", fake_app)
    monkeypatch.setitem(sys.modules, "openmm.unit", fake_unit)
    monkeypatch.setattr(s3md, "verify_pdb_glycosidic_bonds", lambda *_a, **_kw: {"covalent_ok": True})
    monkeypatch.setattr(
        s3md,
        "build_trimer_openmm_solvated",
        lambda *_a, **_kw: (_FakeModeller(), _FakeFF(), {"total_solvated_atoms": 4, "box_nm": [5.0, 5.0, 5.0]}),
    )

    arm_dir = tmp_path / "arm_out"
    res1 = s3md.run_openmm_trimer_arm(
        arm_name="pos_n624_a3g3f",
        raw_pdb=raw_pdb,
        prep_meta={},
        arm_dir=arm_dir,
        duration_ns=0.05,
        save_interval_ps=10.0,
        platform_req="CUDA",
        resume_checkpoint=True,
    )
    assert res1["platform"] == "CUDA"
    assert Path(res1["checkpoint_path"]).exists()
    assert dict(reporter_calls)["state"]["append"] is False
    assert dict(reporter_calls)["dcd"]["append"] is False

    # Simulate fresh Colab VM resuming from `.chk` ONLY (no traj_pdb, dcd, or state.csv)
    reporter_calls.clear()
    for p in (arm_dir / "pos_n624_a3g3f_traj.pdb", arm_dir / "pos_n624_a3g3f_traj.dcd", arm_dir / "pos_n624_a3g3f_state.csv"):
        p.unlink(missing_ok=True)
    res2 = s3md.run_openmm_trimer_arm(
        arm_name="pos_n624_a3g3f",
        raw_pdb=raw_pdb,
        prep_meta={},
        arm_dir=arm_dir,
        duration_ns=0.05,
        save_interval_ps=10.0,
        platform_req="CUDA",
        resume_checkpoint=True,
    )
    assert res2["platform"] == "CUDA"
    assert dict(reporter_calls)["state"]["append"] is False
    assert dict(reporter_calls)["dcd"]["append"] is False
    assert Path(res2["traj_pdb"]).read_text(encoding="utf-8").count("MODEL ") >= 1


def _install_portable_fake_openmm(
    monkeypatch: pytest.MonkeyPatch,
    *,
    num_particles: int = 4,
    fail_load_checkpoint_exc: Exception | None = None,
) -> dict[str, Any]:
    """Install mocked OpenMM supporting XmlSerializer, PDBFile(path), saveState/loadState, and optional loadCheckpoint error."""
    import sys
    import types

    calls: dict[str, Any] = {
        "build_solvated": 0,
        "load_state": [],
        "load_checkpoint": [],
        "minimize": 0,
    }

    class _FakeUnitVal:
        def __init__(self, v: Any) -> None:
            self._v = v

        def __mul__(self, _other: Any) -> _FakeUnitVal:
            return self

        def __rmul__(self, _other: Any) -> _FakeUnitVal:
            return self

        def __truediv__(self, _other: Any) -> _FakeUnitVal:
            return self

        def __rtruediv__(self, _other: Any) -> _FakeUnitVal:
            return self

        def value_in_unit(self, _u: Any) -> Any:
            return self._v

    fake_unit = types.ModuleType("openmm.unit")
    for uname in ("nanometer", "angstrom", "amu", "kelvin", "picosecond", "femtosecond", "atmosphere", "kilojoule_per_mole", "dalton"):
        setattr(fake_unit, uname, _FakeUnitVal(1.0))

    class _FakeState:
        def __init__(self, step_count: int) -> None:
            self._step = step_count

        def getStepCount(self) -> int:
            return self._step

        def getPeriodicBoxVolume(self) -> _FakeUnitVal:
            return _FakeUnitVal(125.0)

        def getKineticEnergy(self) -> _FakeUnitVal:
            return _FakeUnitVal(30.0)

        def getPositions(self, asNumpy: bool = False) -> _FakeUnitVal:  # noqa: N803
            pts = [[10.0, 20.0, 30.0]] * num_particles
            return _FakeUnitVal(np.asarray(pts) if asNumpy else pts)

        def getPeriodicBoxVectors(self, asNumpy: bool = False) -> _FakeUnitVal:  # noqa: N803
            mat = [[50.0, 0.0, 0.0], [0.0, 50.0, 0.0], [0.0, 0.0, 50.0]]
            return _FakeUnitVal(np.asarray(mat) if asNumpy else mat)

    class _FakeContext:
        def __init__(self) -> None:
            self.step_count = 0
            self.params: dict[str, float] = {}

        def setPositions(self, _pos: Any) -> None:
            pass

        def setParameter(self, k: str, v: float) -> None:
            self.params[k] = float(v)

        def setVelocitiesToTemperature(self, _t: Any, _s: int) -> None:
            pass

        def getState(self, **_kwargs: Any) -> _FakeState:
            return _FakeState(self.step_count)

    class _FakeSimulation:
        def __init__(self, topology: Any, system: Any, integrator: Any, platform: Any, props: Any = None) -> None:
            self.topology = topology
            self.system = system
            self.integrator = integrator
            self.platform = platform
            self.props = props
            self.context = _FakeContext()
            self.reporters: list[Any] = []
            self.currentStep = 0

        def minimizeEnergy(self, maxIterations: int = 1000) -> None:  # noqa: N803
            calls["minimize"] += 1

        def step(self, n: int) -> None:
            self.currentStep += int(n)
            self.context.step_count = self.currentStep

        def saveState(self, path: str) -> None:
            Path(path).write_text(f"<State stepCount=\"{self.currentStep}\"/>\n", encoding="utf-8")

        def loadState(self, path: str) -> None:
            txt = Path(path).read_text(encoding="utf-8")
            calls["load_state"].append(path)
            import re

            m = re.search(r'stepCount="(\d+)"', txt)
            step_val = int(m.group(1)) if m else 0
            self.context.step_count = step_val
            self.currentStep = step_val

        def loadCheckpoint(self, path: str) -> None:
            calls["load_checkpoint"].append(path)
            if fail_load_checkpoint_exc is not None:
                raise fail_load_checkpoint_exc
            self.context.step_count = 1000
            self.currentStep = 1000

        def saveCheckpoint(self, path: str) -> None:
            Path(path).write_bytes(b"CHK")

    class _FakeAtom:
        def __init__(self, idx: int, cid: str) -> None:
            self.index = idx
            self.name = "CA"
            self.element = types.SimpleNamespace(symbol="C")
            self.residue = types.SimpleNamespace(name="ALA", id="1", chain=types.SimpleNamespace(id=cid))

    class _FakeTopology:
        def __init__(self, n: int) -> None:
            self._n = n
            cids = ["A", "B", "C", "D"]
            self._atoms = [_FakeAtom(i, cids[i % len(cids)]) for i in range(n)]

        def atoms(self) -> list[_FakeAtom]:
            return self._atoms

        def getNumAtoms(self) -> int:
            return self._n

    class _FakePDBFile:
        def __init__(self, path: str) -> None:
            txt = Path(path).read_text(encoding="utf-8")
            import re

            m = re.search(r"NATOMS\s+(\d+)", txt)
            n = int(m.group(1)) if m else num_particles
            self.topology = _FakeTopology(n)
            self.positions = _FakeUnitVal([[0.0, 0.0, 0.0]] * n)

        @staticmethod
        def writeFile(topo: Any, _pos: Any, fh: Any, keepIds: bool = True) -> None:  # noqa: N803
            fh.write(f"REMARK NATOMS {topo.getNumAtoms()}\nEND\n")

    class _FakeSystem:
        def __init__(self, n: int = num_particles) -> None:
            self._n = n

        def addForce(self, *_a: Any) -> None:
            pass

        def getNumParticles(self) -> int:
            return self._n

        def getParticleMass(self, _i: int) -> _FakeUnitVal:
            return _FakeUnitVal(12.0)

        def getNumConstraints(self) -> int:
            return 0

        def getNumForces(self) -> int:
            return 0

    class _FakeXmlSerializer:
        @staticmethod
        def serialize(system: Any) -> str:
            return f"<System numParticles=\"{system.getNumParticles()}\"/>\n"

        @staticmethod
        def deserialize(xml_str: str) -> _FakeSystem:
            import re

            m = re.search(r'numParticles="(\d+)"', xml_str)
            return _FakeSystem(int(m.group(1)) if m else num_particles)

    class _FakeReporter:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

    class _FakeForce:
        def addGlobalParameter(self, *_a: Any) -> None:
            pass

        def addPerParticleParameter(self, *_a: Any) -> None:
            pass

        def addParticle(self, *_a: Any) -> None:
            pass

        def setRandomNumberSeed(self, *_a: Any) -> None:
            pass

    class _FakePlatform:
        def __init__(self, name: str) -> None:
            self._name = name

        def getName(self) -> str:
            return self._name

    class _FakeFF:
        def createSystem(self, *_a: Any, **_kw: Any) -> _FakeSystem:
            return _FakeSystem(num_particles)

    class _FakeModeller:
        def __init__(self) -> None:
            self.positions = _FakeUnitVal([[0.0, 0.0, 0.0]] * num_particles)
            self.topology = _FakeTopology(num_particles)

    fake_app = types.ModuleType("openmm.app")
    fake_app.PME = "PME"
    fake_app.HBonds = "HBonds"
    fake_app.Simulation = _FakeSimulation
    fake_app.CheckpointReporter = _FakeReporter
    fake_app.StateDataReporter = _FakeReporter
    fake_app.DCDReporter = _FakeReporter
    fake_app.PDBFile = _FakePDBFile

    fake_openmm = types.ModuleType("openmm")
    fake_openmm.app = fake_app
    fake_openmm.unit = fake_unit
    fake_openmm.XmlSerializer = _FakeXmlSerializer
    fake_openmm.CustomExternalForce = lambda *_a: _FakeForce()
    fake_openmm.MonteCarloBarostat = lambda *_a: _FakeForce()
    fake_openmm.LangevinMiddleIntegrator = lambda *_a: _FakeForce()
    fake_openmm.Platform = types.SimpleNamespace(
        getNumPlatforms=lambda: 1,
        getPlatform=lambda _i: _FakePlatform("CUDA"),
        getPlatformByName=lambda name: _FakePlatform(name),
    )

    monkeypatch.setitem(sys.modules, "openmm", fake_openmm)
    monkeypatch.setitem(sys.modules, "openmm.app", fake_app)
    monkeypatch.setitem(sys.modules, "openmm.unit", fake_unit)
    monkeypatch.setattr(s3md, "verify_pdb_glycosidic_bonds", lambda *_a, **_kw: {"covalent_ok": True})

    def _fake_build_solv(*_a: Any, **_kw: Any) -> tuple[Any, Any, dict[str, Any]]:
        calls["build_solvated"] += 1
        return _FakeModeller(), _FakeFF(), {"total_solvated_atoms": num_particles, "box_nm": [5.0, 5.0, 5.0]}

    monkeypatch.setattr(s3md, "build_trimer_openmm_solvated", _fake_build_solv)
    return calls


def test_run_openmm_trimer_arm_saves_and_resumes_via_solvated_pdb_system_xml_and_state_xml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_pdb = tmp_path / "raw.pdb"
    raw_pdb.write_text(
        "".join(_fmt_atom(i + 1, "CA", "ALA", c, 1, (float(i), 0.0, 0.0), "C") for i, c in enumerate(("A", "B", "C", "D")))
        + "END\n",
        encoding="utf-8",
    )
    calls = _install_portable_fake_openmm(monkeypatch, num_particles=4)
    arm_dir = tmp_path / "arm_portable"

    res1 = s3md.run_openmm_trimer_arm(
        arm_name="n523_ctld_a3g3f",
        raw_pdb=raw_pdb,
        prep_meta={},
        arm_dir=arm_dir,
        duration_ns=0.05,
        save_interval_ps=10.0,
        platform_req="CUDA",
        resume_checkpoint=True,
    )
    assert calls["build_solvated"] == 1
    assert calls["minimize"] == 1
    assert res1["resumed_from_checkpoint"] is False
    for k in ("solvated_pdb", "system_xml_path", "state_xml_path", "box_meta_path", "ckpt_meta_path", "checkpoint_path"):
        assert Path(res1[k]).exists(), f"Missing {k}"

    # Simulate fresh Colab VM pulling Drive artifacts (no local traj_pdb/dcd/state.csv)
    for p in (arm_dir / "n523_ctld_a3g3f_traj.pdb", arm_dir / "n523_ctld_a3g3f_traj.dcd", arm_dir / "n523_ctld_a3g3f_state.csv"):
        p.unlink(missing_ok=True)
    res2 = s3md.run_openmm_trimer_arm(
        arm_name="n523_ctld_a3g3f",
        raw_pdb=raw_pdb,
        prep_meta={},
        arm_dir=arm_dir,
        duration_ns=0.05,
        save_interval_ps=10.0,
        platform_req="CUDA",
        resume_checkpoint=True,
    )
    # MUST reuse saved solvated.pdb + system.xml without re-solvating, and load portable state.xml (not .chk)
    assert calls["build_solvated"] == 1
    assert calls["minimize"] == 1
    assert len(calls["load_state"]) == 1
    assert calls["load_checkpoint"] == []
    assert res2["resumed_from_checkpoint"] is True


def test_run_openmm_trimer_arm_falls_back_cleanly_on_legacy_chk_particle_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    raw_pdb = tmp_path / "raw.pdb"
    raw_pdb.write_text(
        "".join(_fmt_atom(i + 1, "CA", "ALA", c, 1, (float(i), 0.0, 0.0), "C") for i, c in enumerate(("A", "B", "C", "D")))
        + "END\n",
        encoding="utf-8",
    )
    calls = _install_portable_fake_openmm(
        monkeypatch,
        num_particles=4,
        fail_load_checkpoint_exc=RuntimeError("loadCheckpoint: Checkpoint contains the wrong number of particles"),
    )
    arm_dir = tmp_path / "arm_legacy"
    arm_dir.mkdir(parents=True)
    # Seed legacy Drive pull state: ONLY _state.chk exists (no _solvated.pdb / _system.xml / _state.xml)
    (arm_dir / "n523_ctld_a3g3f_state.chk").write_bytes(b"LEGACY_WRONG_N_PARTICLES_CHK")

    res = s3md.run_openmm_trimer_arm(
        arm_name="n523_ctld_a3g3f",
        raw_pdb=raw_pdb,
        prep_meta={},
        arm_dir=arm_dir,
        duration_ns=0.05,
        save_interval_ps=10.0,
        platform_req="CUDA",
        resume_checkpoint=True,
    )
    captured = capsys.readouterr().out
    assert "WARNING: checkpoint resume failed" in captured
    assert "wrong number of particles" in captured
    assert len(calls["load_checkpoint"]) == 1
    assert calls["minimize"] == 1
    assert res["resumed_from_checkpoint"] is False
    assert Path(res["solvated_pdb"]).exists()
    assert Path(res["system_xml_path"]).exists()
    assert Path(res["state_xml_path"]).exists()



