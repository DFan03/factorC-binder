"""Mocked unit tests for glyco_binders/scripts/audit_md_trajectory.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import audit_md_trajectory as amt  # noqa: E402


def _fmt_atom(
    idx: int,
    aname: str,
    resn: str,
    chain: str,
    resi: int,
    xyz: tuple[float, float, float],
    elem: str,
    record: str = "ATOM",
) -> str:
    x, y, z = xyz
    return (
        f"{record:<6s}{idx:5d}  {aname:<3s} {resn:3s} {chain}{resi:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {elem:>2s}\n"
    )


def _write_trimer_traj(
    path: Path,
    *,
    n_frames: int = 4,
    drop_p_on_last: bool = False,
    add_clash_on_last: bool = False,
) -> None:
    """Create minimal 3-chain trimer + chain A + Gal N/O/P trajectory with 30-aa chains."""
    lines: list[str] = []
    box = (120.0, 120.0, 120.0)
    for m in range(1, n_frames + 1):
        lines.append(f"MODEL     {m:4d}\n")
        lines.append(f"CRYST1{box[0]:9.3f}{box[1]:9.3f}{box[2]:9.3f}  90.00  90.00  90.00 P 1           1\n")
        aid = 1
        # Chain A: 2 residues (with ND2 at res 1)
        lines.append(_fmt_atom(aid, "CA", "ASN", "A", 1, (10.0, 10.0, 10.0), "C"))
        aid += 1
        lines.append(_fmt_atom(aid, "ND2", "ASN", "A", 1, (11.2, 10.0, 10.0), "N"))
        aid += 1
        lines.append("TER\n")

        # Chains B, C, D: 28 residues each (so >=25 CA stalk), Trp at resi 3
        offsets = {"B": (20.0, 20.0), "C": (20.0, 30.0), "D": (30.0, 25.0)}
        for ch, (bx, by) in offsets.items():
            for r in range(1, 29):
                rn = "TRP" if r == 3 else "ALA"
                z = 10.0 + (r - 1) * 3.8
                lines.append(_fmt_atom(aid, "N", rn, ch, r, (bx, by, z), "N"))
                aid += 1
                lines.append(_fmt_atom(aid, "CA", rn, ch, r, (bx + 1.0, by, z + 1.2), "C"))
                aid += 1
                lines.append(_fmt_atom(aid, "C", rn, ch, r, (bx + 2.0, by, z + 2.4), "C"))
                aid += 1
                if r == 3:
                    # Place NE1 >2.1 A from backbone N/CA/C in this minimal synthetic fixture
                    if add_clash_on_last and m == n_frames and ch == "B":
                        # Put B:Trp3 NE1 within 1.5 A of C:N(3) -> inter-chain heavy-atom clash
                        lines.append(_fmt_atom(aid, "NE1", rn, ch, r, (20.0, 29.0, 17.6), "N"))
                    else:
                        lines.append(_fmt_atom(aid, "NE1", rn, ch, r, (bx + 4.5, by, z + 1.2), "N"))
                    aid += 1
            lines.append("TER\n")

        # Sugar E bonded to A:1 ND2, plus terminal Gal N, O, P near B/C/D Trp3
        lines.append(_fmt_atom(aid, "C1", "UYB", "E", 1, (12.6, 10.0, 10.0), "C", record="HETATM"))
        aid += 1
        gal_map = {"N": (24.5 + 3.4, 20.0, 18.8), "O": (24.5 + 3.4, 30.0, 18.8), "P": (34.5 + 3.4, 25.0, 18.8)}
        for gch, (gx, gy, gz) in gal_map.items():
            if drop_p_on_last and m == n_frames and gch == "P":
                gx += 5.0
            lines.append(_fmt_atom(aid, "C4", "0LB", gch, 1, (gx, gy, gz), "C", record="HETATM"))
            aid += 1
        lines.append("TER\n")
        lines.append("ENDMDL\n")
    lines.append("END\n")
    path.write_text("".join(lines), encoding="utf-8")


def test_analyze_md_trajectory_occupancy_and_clashes(tmp_path: Path) -> None:
    arm_dir = tmp_path / "run1" / "pos_n624_a3g3f"
    arm_dir.mkdir(parents=True)
    traj = arm_dir / "pos_n624_a3g3f_traj.pdb"
    _write_trimer_traj(traj, n_frames=5, drop_p_on_last=True, add_clash_on_last=True)
    (arm_dir / "pos_n624_a3g3f_wave15_md_summary.json").write_text(
        json.dumps({"analysis": {"f_3Gal": 0.8, "f_ge2Gal": 1.0}}),
        encoding="utf-8",
    )

    out_json = arm_dir / "cp_bb02_50ns_audit.json"
    res = amt.analyze_md_trajectory(arm_dir, out_json, duration_ns=50.0)

    assert out_json.exists()
    assert res["n_frames_traj_pdb"] == 5
    assert res["ns_elapsed"] == 50.0
    assert res["max_covalent_bond_A"] < 2.5

    wf = res["window_full"]
    assert wf["all_3_gal_trp_le_5_0A_pct"] == 80.0
    assert wf["all_3_gal_trp_le_4_5A_pct"] == 80.0
    assert wf["stalk_self_rmsd_start_A"] == 0.0
    assert wf["stalk_25res_com_max_start_A"] > 0.0
    assert wf["heavy_atom_clashes"]["interchain_lt_2_0A_start"] == 0
    assert wf["heavy_atom_clashes"]["interchain_lt_2_0A_final"] >= 1
    assert wf["heavy_atom_clashes"]["frames_with_lt_2_0A_clash"] == 1
    assert res["snapshots"]["frame_final"]["heavy_atom_clashes"]["interchain_lt_2_0A"] >= 1


def test_main_invokes_render_final_frame_pse_when_requested(tmp_path: Path) -> None:
    arm_dir = tmp_path / "run2" / "pos_n624_a3g3f"
    arm_dir.mkdir(parents=True)
    _write_trimer_traj(arm_dir / "pos_n624_a3g3f_traj.pdb", n_frames=2)
    (arm_dir / "pos_n624_a3g3f_final.pdb").write_text("END\n", encoding="utf-8")
    cif = tmp_path / "full_bare.cif"
    cif.write_text("data_test\n", encoding="utf-8")
    out_json = tmp_path / "audit.json"
    out_pse = tmp_path / "final.pse"

    with patch.object(amt.md40, "render_final_frame_pse", return_value={"pse_path": str(out_pse), "fc_ca": 994}) as mock_render:
        rc = amt.main([
            "--arm-dir", str(arm_dir),
            "--out-audit-json", str(out_json),
            "--duration-ns", "50.0",
            "--full-bare-cif", str(cif),
            "--out-pse", str(out_pse),
        ])
    assert rc == 0
    mock_render.assert_called_once_with(arm_dir / "pos_n624_a3g3f_final.pdb", cif, out_pse)
