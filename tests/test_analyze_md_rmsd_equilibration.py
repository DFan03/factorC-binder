#!/usr/bin/env python3
"""Unit tests for `scripts/analyze_md_rmsd_equilibration.py`."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import analyze_md_rmsd_equilibration as md_eq  # noqa: E402


def _fmt_pdb_atom(serial: int, aname: str, resname: str, chain: str, resseq: int, x: float, y: float, z: float, elem: str = "C") -> str:
    return (
        f"ATOM  {serial:5d} {aname:<4s} {resname:>3s} {chain:1s}{resseq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem:>2s}\n"
    )


def _rot_z(theta_rad: float) -> np.ndarray:
    c, s = np.cos(theta_rad), np.sin(theta_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _write_synthetic_traj(
    pdb_path: Path,
    *,
    n_frames: int = 20,
    pocket_gal_drift_per_frame: float = 0.0,
    global_hinge_rad_per_frame: float = 0.0,
) -> None:
    rng = np.random.default_rng(42)
    # 12 target Sushi-4 CA atoms on chain A (res 1..12)
    target_pts = np.column_stack([np.linspace(0, 11, 12), np.sin(np.arange(12)), np.cos(np.arange(12))])

    # 3 binder chains B, C, D, each with 8 CA atoms (res 1..8) near distinct Gal anchors
    base_mono = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [3.5, 0.0, 1.5],
            [1.0, 2.5, 1.5],
            [0.5, 1.2, 3.0],
            [3.0, 2.2, 2.8],
            [10.0, 0.0, 0.0],
            [13.0, 1.0, 0.5],
        ],
        dtype=np.float64,
    )
    offsets = {"B": np.array([20.0, 0.0, 0.0]), "C": np.array([20.0, 15.0, 0.0]), "D": np.array([20.0, 0.0, 15.0])}
    gal_pairs = [("B", "N"), ("C", "O"), ("D", "P")]
    base_gal = np.array([[1.2, 1.0, 0.8], [1.8, 1.4, 1.2], [2.2, 0.9, 1.5], [1.5, 0.6, 1.1]], dtype=np.float64)

    lines: list[str] = []
    for f in range(n_frames):
        lines.append(f"MODEL     {f + 1:4d}\n")
        serial = 1
        # Target slightly translated globally to verify Kabsch invariance
        t_shift = np.array([0.2 * f, -0.1 * f, 0.05 * f])
        for i, p in enumerate(target_pts + t_shift, start=1):
            lines.append(_fmt_pdb_atom(serial, "CA", "ALA", "A", i, p[0], p[1], p[2]))
            serial += 1

        hinge_rot = _rot_z(global_hinge_rad_per_frame * f)
        for bc, gc in gal_pairs:
            mono_pts = base_mono + offsets[bc]
            if f > 0:
                mono_pts = mono_pts + rng.normal(scale=0.05, size=mono_pts.shape)
            mono_rot = (mono_pts - np.array([15.0, 0.0, 0.0])) @ hinge_rot + np.array([15.0, 0.0, 0.0]) + t_shift
            for i, p in enumerate(mono_rot, start=1):
                lines.append(_fmt_pdb_atom(serial, "CA", "GLY", bc, i, p[0], p[1], p[2]))
                serial += 1

            g_pts = base_gal + offsets[bc] + np.array([pocket_gal_drift_per_frame * f, 0.0, 0.0])
            g_rot = (g_pts - np.array([15.0, 0.0, 0.0])) @ hinge_rot + np.array([15.0, 0.0, 0.0]) + t_shift
            for j, p in enumerate(g_rot, start=1):
                lines.append(_fmt_pdb_atom(serial, f"C{j}", "0LB", gc, 1, p[0], p[1], p[2]))
                serial += 1
        lines.append("ENDMDL\n")
    pdb_path.write_text("".join(lines), encoding="utf-8")


def test_analyze_equilibrated_synthetic_trajectory(tmp_path: Path) -> None:
    traj_pdb = tmp_path / "eq_traj.pdb"
    _write_synthetic_traj(traj_pdb, n_frames=20, pocket_gal_drift_per_frame=0.0, global_hinge_rad_per_frame=0.01)

    report = md_eq.analyze_trajectory(
        traj_pdb,
        save_interval_ps=2500.0,  # 2.5 ns/frame -> 0..47.5 ns
        split_ns=25.0,
        target_res_min=1,
        target_res_max=12,
        crd_res_max=6,
        stalk_res_min=7,
    )
    assert report["n_frames"] == 20
    assert report["equilibration"]["verdict"] == "EQUILIBRATED_AT_50NS"
    assert report["summaries"]["internal_trimer_ca_rmsd_A"]["late_25_50ns"]["mean_A"] < 0.3
    assert report["summaries"]["pocket_to_gal_heavy_rmsd_mean_A"]["late_25_50ns"]["mean_A"] < 0.3
    # Global complex RMSD reflects hinge rotation even while internal & pocket stay near 0
    assert report["summaries"]["global_complex_ca_rmsd_A"]["late_25_50ns"]["mean_A"] > 1.0

    if HAS_MATPLOTLIB:
        out_png = tmp_path / "eq.png"
        md_eq.render_rmsd_plot(report, out_png)
        assert out_png.exists() and out_png.stat().st_size > 10_000


def test_detects_still_drifting_pocket_and_hinge(tmp_path: Path) -> None:
    traj_pdb = tmp_path / "drift_traj.pdb"
    _write_synthetic_traj(
        traj_pdb,
        n_frames=20,
        pocket_gal_drift_per_frame=0.35,  # strong unbinding drift -> slope > 0.3 Å/10ns
        global_hinge_rad_per_frame=0.05,
    )
    report = md_eq.analyze_trajectory(
        traj_pdb,
        save_interval_ps=2500.0,
        split_ns=25.0,
        target_res_min=1,
        target_res_max=12,
    )
    eq = report["equilibration"]
    assert eq["verdict"] == "STILL_DRIFTING_NEED_100NS"
    assert eq["internal_fold_and_pocket_equilibrated"] is False
    assert any("pocket_to_gal_heavy_rmsd_mean_A" in r for r in eq["failing_reasons"])


def test_cli_main_roundtrip(tmp_path: Path) -> None:
    traj_pdb = tmp_path / "cli_traj.pdb"
    _write_synthetic_traj(traj_pdb, n_frames=12)
    out_json = tmp_path / "out.json"
    argv = [
        "--traj-pdb",
        str(traj_pdb),
        "--out-json",
        str(out_json),
        "--target-res-max",
        "12",
        "--save-interval-ps",
        "5000",
        "--split-ns",
        "25.0",
    ]
    out_png = tmp_path / "out.png"
    if HAS_MATPLOTLIB:
        argv.extend(["--out-png", str(out_png)])
    rc = md_eq.main(argv)
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["n_frames"] == 12
    if HAS_MATPLOTLIB:
        assert out_png.exists()
