"""Pure-local CPU unit tests for Wave 6 (Sushi4+neck Stage 0, 3-arm af3_hall Stage 1, post-hall SolubleMPNN Stage 2)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import pathlib
import subprocess
import sys
import tempfile
import unittest
from typing import Any
from unittest import mock

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DESIGN_DIR = REPO_ROOT / "scripts" / "design"
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
AUDIT_TOOL = REPO_ROOT / "agents" / "argon-reviewer" / "tools" / "argon_audit.py"
RUNNER_CHECK_TOOL = REPO_ROOT / "agents" / "neon-coder" / "tools" / "check_stage_runner.py"

for _d in (DESIGN_DIR, HALL_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))


def _load(name: str, folder: pathlib.Path = DESIGN_DIR):
    spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


gb = _load("n624_glyco_bench")
mc2 = _load("n624_glyco_mc2")
w3 = _load("n624_glyco_wave3")
w6 = _load("n624_glyco_wave6")
from af3_hall import proposals, structure  # noqa: E402


# ---------------- Geometry & Synthetic Fixture Builders ----------------
def _make_arm2_seq() -> str:
    arr = list("G" * 215)
    arr[87] = "N"  # N523 in mature Factor C sits inside 436..650 at offset 87
    arr[185:191] = list("CTTNGT")  # N624 at 1-based 189
    return "".join(arr)


def _make_full_fc_msa_json(path: pathlib.Path, arm2_seq: str) -> None:
    """Write a synthetic 994-aa mature Factor C MSA JSON embedding `arm2_seq` at 436..650 and N523 decoy."""
    full = list("A" * 994)
    # Mature starts at UniProt 26; arm2 436..650 -> 0-based [410:625]
    full[410:625] = list(arm2_seq)
    full_s = "".join(full)
    payload = {
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": full_s,
                    "unpairedMsa": f">q\n{full_s}\n",
                    "pairedMsa": "",
                    "templates": [],
                }
            }
        ]
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _chair_pyranose_atoms(
    origin: tuple[float, float, float],
    ccd: str,
    cid: str,
    *,
    chair_1c4: bool = False,
    rot_z_deg: float = 0.0,
) -> tuple[list[tuple[str, str, str, np.ndarray]], dict[str, np.ndarray]]:
    """Build valid 4C1 (or 1C4 for FUC) pyranose ring + exocyclic atoms, rotated `rot_z_deg` around z."""
    ox, oy, oz = origin
    dz = -0.25 if chair_1c4 else 0.25
    th = math.radians(rot_z_deg)
    ct, st = math.cos(th), math.sin(th)

    def _rot(dx: float, dy: float, dz_v: float) -> np.ndarray:
        return np.array([ox + dx * ct - dy * st, oy + dx * st + dy * ct, oz + dz_v], dtype=np.float64)

    order = [
        ("O5", 60.0),
        ("C1", 0.0),
        ("C2", -60.0),
        ("C3", -120.0),
        ("C4", 180.0),
        ("C5", 120.0),
    ]
    pts: list[tuple[str, str, str, np.ndarray]] = []
    amap: dict[str, np.ndarray] = {}
    for j, (aname, ang) in enumerate(order):
        rad = math.radians(ang)
        z_off = dz if (j % 2 == 0) else -dz
        xyz = _rot(1.40 * math.cos(rad), 1.40 * math.sin(rad), z_off)
        pts.append((cid, ccd, aname, xyz))
        amap[aname] = xyz
    exo = [
        ("O2", _rot(1.40, -2.30, dz)),
        ("O3", _rot(-1.40, -2.30, -dz)),
        ("O4", _rot(-2.82, 0.00, dz)),
        ("O6", _rot(-1.40, 2.30, -dz)),
    ]
    if ccd == "NAG":
        exo.extend([
            ("N2", _rot(2.20, -2.30, dz)),
            ("O7", _rot(3.00, -2.80, dz)),
        ])
    for aname, xyz in exo:
        pts.append((cid, ccd, aname, xyz))
        amap[aname] = xyz
    return pts, amap


def _build_12_sugar_tree(asn_nd2: np.ndarray, cg_xyz: np.ndarray) -> tuple[list[tuple[str, str, str, np.ndarray]], np.ndarray, np.ndarray]:
    """Build 12 A3G3F sugars (C..N) satisfying exact covalent bonds [1.35, 1.55], 115 deg ASN angle, 4C1/1C4 puckers, and C1 anomers."""
    r1_pts, r1_map = _chair_pyranose_atoms((0.0, 0.0, 0.0), "NAG", "C", chair_1c4=False, rot_z_deg=0.0)
    r1_c1 = r1_map["C1"]
    ux, uy, uz = 0.940, 0.0, 0.341
    nd2_rel = r1_c1 + np.array([ux * 1.45, uy * 1.45, uz * 1.45])
    ang = math.radians(65.0)
    cg_rel = nd2_rel + np.array([1.40 * math.cos(ang) * ux, 1.40 * math.sin(ang), 1.40 * math.cos(ang) * uz])

    all_pts: list[tuple[str, str, str, np.ndarray]] = list(r1_pts)
    maps: dict[str, dict[str, np.ndarray]] = {"R1": r1_map}

    def _add_child(
        nid: str,
        cid: str,
        ccd: str,
        parent_o: np.ndarray,
        *,
        mode: str = "beta_d",
        chair_1c4: bool = False,
        rot_z_deg: float = 0.0,
    ) -> None:
        dz = -0.25 if chair_1c4 else 0.25
        th = math.radians(rot_z_deg)
        ct, st = math.cos(th), math.sin(th)
        if mode == "fuc":
            # alpha-L-Fuc (1C4): parent_o is +z relative to C1
            c1_target = parent_o - np.array([0.0, 0.0, 1.43])
        elif mode == "alpha_d":
            # alpha-D-Man (4C1): parent_o is -z relative to C1
            c1_target = parent_o + np.array([0.0, 0.0, 1.43])
        else:
            # beta-D (4C1): parent_o is equatorial (+1.344 rotated by rot_z_deg, +0.488 z) relative to C1
            c1_target = parent_o - np.array([1.344 * ct, 1.344 * st, 0.488])
        # C1 in local frame before shift is (1.40*ct, 1.40*st, -dz)
        origin = (
            float(c1_target[0] - 1.40 * ct),
            float(c1_target[1] - 1.40 * st),
            float(c1_target[2] + dz),
        )
        pts, amap = _chair_pyranose_atoms(origin, ccd, cid, chair_1c4=chair_1c4, rot_z_deg=rot_z_deg)
        all_pts.extend(pts)
        maps[nid] = amap

    _add_child("R2", "D", "NAG", r1_map["O4"], mode="beta_d", rot_z_deg=0.0)
    _add_child("R_FUC", "E", "FUC", r1_map["O6"], mode="fuc", chair_1c4=True, rot_z_deg=0.0)
    _add_child("R3", "F", "BMA", maps["R2"]["O4"], mode="beta_d", rot_z_deg=0.0)
    # R4 (on R3:O3, y<0) extends -y (rot_z=+90); R5 (on R3:O6, y>0) extends +y (rot_z=-90)
    _add_child("R4", "G", "MAN", maps["R3"]["O3"], mode="alpha_d", rot_z_deg=90.0)
    _add_child("R5", "H", "MAN", maps["R3"]["O6"], mode="alpha_d", rot_z_deg=-90.0)
    # Outer NAGs extending further along each branch (verified glyco_stereo_ok == 1 across all 12 sugars)
    _add_child("R6", "I", "NAG", maps["R4"]["O2"], mode="beta_d", rot_z_deg=-120.0)
    _add_child("R7", "J", "NAG", maps["R4"]["O4"], mode="beta_d", rot_z_deg=-180.0)
    _add_child("R8", "K", "NAG", maps["R5"]["O4"], mode="beta_d", rot_z_deg=-90.0)
    # Terminal GALs extending outward along each antenna
    _add_child("R10", "L", "GAL", maps["R6"]["O4"], mode="beta_d", rot_z_deg=-120.0)
    _add_child("R11", "M", "GAL", maps["R7"]["O4"], mode="beta_d", rot_z_deg=-180.0)
    _add_child("R12", "N", "GAL", maps["R8"]["O4"], mode="beta_d", rot_z_deg=-90.0)

    shift = asn_nd2 - nd2_rel
    shifted_pts = [(cid, ccd, an, xyz + shift) for cid, ccd, an, xyz in all_pts]
    return shifted_pts, nd2_rel + shift, cg_rel + shift


def _helix_binder_coords(seq: str, origin: np.ndarray) -> list[tuple[int, str, str, str, tuple[float, float, float]]]:
    """Generate ideal alpha-helical Chain B coordinates (SS ~ 90%) starting near `origin`."""
    rows: list[tuple[int, str, str, str, tuple[float, float, float]]] = []
    # Ideal alpha helix: 3.6 res/turn, 1.5 A rise/res, radius 2.3 A -> d(i, i+3) ~ 5.1 A, d(i, i+4) ~ 6.2 A
    for i, aa in enumerate(seq, 1):
        comp = w3.AA1_TO_3.get(aa, "ALA")
        ang = math.radians(100.0 * (i - 1))
        ca = origin + np.array([2.3 * math.cos(ang), 1.5 * (i - 1), 2.3 * math.sin(ang)])
        n_pt = ca + np.array([-0.6, -0.5, 0.0])
        c_pt = ca + np.array([0.6, 0.5, 0.0])
        o_pt = c_pt + np.array([0.0, 0.2, 0.9])
        cb_pt = ca + np.array([1.2 * math.cos(ang), 0.0, 1.2 * math.sin(ang)])
        for an, el, pt in (("N", "N", n_pt), ("CA", "C", ca), ("C", "C", c_pt), ("O", "O", o_pt)):
            rows.append((i, comp, an, el, tuple(float(v) for v in pt)))
        if aa != "G":
            rows.append((i, comp, "CB", "C", tuple(float(v) for v in cb_pt)))
        if aa in ("W", "Y", "F"):
            rows.append((i, comp, "CG", "C", tuple(float(v) for v in cb_pt + np.array([1.0, 0.0, 0.0]))))
            rows.append((i, comp, "CD1", "C", tuple(float(v) for v in cb_pt + np.array([1.5, 1.1, 0.0]))))
            rows.append((i, comp, "CD2", "C", tuple(float(v) for v in cb_pt + np.array([1.5, -1.1, 0.0]))))
            rows.append((i, comp, "CE1", "C", tuple(float(v) for v in cb_pt + np.array([2.7, 1.1, 0.0]))))
        elif aa in ("N", "Q", "D", "E", "S", "T", "K", "R"):
            rows.append((i, comp, "OG", "O", tuple(float(v) for v in cb_pt + np.array([1.0, 0.0, 0.0]))))
    return rows


def _write_mmcif_with_meta(
    path: pathlib.Path,
    rows: list[tuple[str, str, int, str, str, str, tuple[float, float, float]]],
    *,
    chain_a_len: int,
    asn_res_id: int,
) -> None:
    lines = ["data_test", "#"]
    # _entity_poly_seq for Chain A so slicer test covers _entity_poly_seq + _struct_conn re-indexing
    lines.extend([
        "loop_",
        "_entity_poly_seq.entity_id",
        "_entity_poly_seq.num",
        "_entity_poly_seq.mon_id",
        "_entity_poly_seq.hetero",
    ])
    seen_a: dict[int, str] = {}
    for grp, ch, rn, comp, _, _, _ in rows:
        if grp == "ATOM" and ch == "A" and rn not in seen_a:
            seen_a[rn] = comp
    for rn in sorted(seen_a):
        lines.append(f"1 {rn} {seen_a[rn]} n")
    lines.append("#")
    lines.extend([
        "loop_",
        "_struct_conn.id",
        "_struct_conn.conn_type_id",
        "_struct_conn.ptnr1_auth_asym_id",
        "_struct_conn.ptnr1_auth_seq_id",
        "_struct_conn.ptnr1_label_atom_id",
        "_struct_conn.ptnr2_auth_asym_id",
        "_struct_conn.ptnr2_auth_seq_id",
        "_struct_conn.ptnr2_label_atom_id",
        f"covale1 covale A {asn_res_id} ND2 C 1 C1",
        "#",
    ])
    lines.extend([
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_asym_id",
        "_atom_site.pdbx_PDB_model_num",
    ])
    chain_ent: dict[str, int] = {}
    for idx, (grp, ch, rn, comp, an, el, (x, y, z)) in enumerate(rows, 1):
        if ch not in chain_ent:
            chain_ent[ch] = len(chain_ent) + 1
        lseq = str(rn) if grp == "ATOM" else "."
        lines.append(
            f"{grp} {idx} {el} {an} . {comp} {ch} {chain_ent[ch]} {lseq} ? "
            f"{x:.3f} {y:.3f} {z:.3f} 1.00 85.00 {rn} {ch} 1"
        )
    lines.append("#")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_synthetic_arm2_a3g3f_chair_cif(
    path: pathlib.Path,
    *,
    binder_seq: str | None = None,
    binder_mode: str = "good",  # "good" | "ctld_clash" | "bb_clash" | "coil" | "far"
    start_res: int = 1,
    end_res: int = 215,
) -> None:
    """Build synthetic `arm2` (or `Sushi4+neck`) + 12-sugar chair `A3G3F` mmCIF."""
    rows: list[tuple[str, str, int, str, str, str, tuple[float, float, float]]] = []
    rim_set = set(w3.ARM3A_RIM_RES)
    offset = start_res - 1
    asn_arm2 = 189

    for r in range(start_res, end_res + 1):
        r_out = r - offset
        comp = "ASN" if r == asn_arm2 else ("TYR" if (r in rim_set and r != 164) else "GLY")
        if r <= 129:
            base = (-60.0 + 0.35 * r, 35.0, 0.0)
        else:
            t = r - 139
            base = (0.5 * t, 2.0 * math.sin(0.2 * t), 0.0)
        rows.append(("ATOM", "A", r_out, comp, "N", "N", (base[0] - 0.5, base[1], base[2])))
        rows.append(("ATOM", "A", r_out, comp, "CA", "C", base))
        rows.append(("ATOM", "A", r_out, comp, "C", "C", (base[0] + 0.5, base[1], base[2])))
        rows.append(("ATOM", "A", r_out, comp, "O", "O", (base[0] + 0.5, base[1] + 0.5, base[2])))
        if comp == "ASN":
            rows.append(("ATOM", "A", r_out, comp, "CG", "C", (base[0], base[1] + 1.45, base[2])))
            rows.append(("ATOM", "A", r_out, comp, "ND2", "N", (base[0], base[1] + 2.80, base[2])))
        elif comp == "TYR":
            rows.append(("ATOM", "A", r_out, comp, "CB", "C", (base[0], base[1] - 1.5, base[2])))
            rows.append(("ATOM", "A", r_out, comp, "OH", "O", (base[0], base[1] - 4.5, base[2])))

    asn_nd2 = np.array([0.5 * (189 - 139), 2.0 * math.sin(0.2 * 50) + 2.80, 0.0])
    asn_cg = np.array([0.5 * (189 - 139), 2.0 * math.sin(0.2 * 50) + 1.45, 0.0])
    sugar_pts, nd2_exact, cg_exact = _build_12_sugar_tree(asn_nd2, asn_cg)
    # Replace ASN-189 CG & ND2 with exact tree-aligned coordinates
    rows = [
        r for r in rows
        if not (r[1] == "A" and r[2] == (asn_arm2 - offset) and r[4] in ("CG", "ND2"))
    ]
    rows.append(("ATOM", "A", asn_arm2 - offset, "ASN", "CG", "C", tuple(float(v) for v in cg_exact)))
    rows.append(("ATOM", "A", asn_arm2 - offset, "ASN", "ND2", "N", tuple(float(v) for v in nd2_exact)))

    for cid, ccd, an, xyz in sugar_pts:
        rows.append(("HETATM", cid, 1, ccd, an, "N" if an.startswith("N") else ("O" if an.startswith("O") else "C"), tuple(float(v) for v in xyz)))

    if binder_seq:
        if binder_mode == "good":
            # Helix hugging outer MAN/NAG/GAL crown cleanly (no clash < 1.8 A, well away from CTLD x=-60..-15)
            origin = asn_nd2 + np.array([-11.0, -3.5, 5.7])
            for rn, comp, an, el, xyz in _helix_binder_coords(binder_seq, origin):
                rows.append(("ATOM", "B", rn, comp, an, el, xyz))
        elif binder_mode == "ctld_clash":
            # Overlaps arm2 CTLD atoms at x = -50..-20, y = 35, z = 0
            origin = np.array([-45.0, 35.0, 0.0])
            for rn, comp, an, el, xyz in _helix_binder_coords(binder_seq, origin):
                rows.append(("ATOM", "B", rn, comp, an, el, xyz))
        elif binder_mode == "bb_clash":
            # Directly collides (< 1.0 A) with R1 sugar atoms
            origin = asn_nd2 + np.array([-1.5, 0.0, 0.0])
            for rn, comp, an, el, xyz in _helix_binder_coords(binder_seq, origin):
                rows.append(("ATOM", "B", rn, comp, an, el, xyz))
        elif binder_mode == "coil":
            # Extended linear chain (0% helix/sheet) hugging sugars
            origin = asn_nd2 + np.array([-11.0, -3.5, 5.7])
            for i, aa in enumerate(binder_seq, 1):
                comp = w3.AA1_TO_3.get(aa, "ALA")
                p = origin + np.array([0.0, 3.8 * (i - 1), 0.0])
                rows.append(("ATOM", "B", i, comp, "N", "N", tuple(p + np.array([-0.5, 0.0, 0.0]))))
                rows.append(("ATOM", "B", i, comp, "CA", "C", tuple(p)))
                rows.append(("ATOM", "B", i, comp, "C", "C", tuple(p + np.array([0.5, 0.0, 0.0]))))
                rows.append(("ATOM", "B", i, comp, "O", "O", tuple(p + np.array([0.5, 0.5, 0.0]))))
        else:
            origin = np.array([120.0, 120.0, 120.0])
            for rn, comp, an, el, xyz in _helix_binder_coords(binder_seq, origin):
                rows.append(("ATOM", "B", rn, comp, an, el, xyz))

    _write_mmcif_with_meta(path, rows, chain_a_len=(end_res - start_res + 1), asn_res_id=(asn_arm2 - offset))


class _Wave6MockAF3Runner:
    """Deterministic mock AF3 runner for Sushi4+neck (86 aa), arm2 (215 aa), and N523 decoy (101 aa)."""

    def __init__(
        self,
        *,
        fail_foldback: bool = False,
        binder_mode_override: str | None = None,
        short_nd2_c1: bool = False,
        binder_plddt: float = 88.0,
        iptm_by_seq: dict[str, float] | None = None,
        mode_by_seq: dict[str, str] | None = None,
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self.fail_foldback = fail_foldback
        self.binder_mode_override = binder_mode_override
        self.short_nd2_c1 = short_nd2_c1
        self.binder_plddt = float(binder_plddt)
        self.iptm_by_seq = dict(iptm_by_seq or {})
        self.mode_by_seq = dict(mode_by_seq or {})

    def predict_json(
        self, payload: dict[str, Any], out_dir: pathlib.Path, job_name: str
    ) -> tuple[pathlib.Path, dict[str, Any], dict[str, Any]]:
        self.calls.append(payload)
        out_dir.mkdir(parents=True, exist_ok=True)
        seqs = payload["sequences"]
        prots = [e["protein"] for e in seqs if "protein" in e]
        ligs = [e["ligand"] for e in seqs if "ligand" in e]
        t_seq = prots[0]["sequence"]
        b_seq = prots[1]["sequence"]
        t_len = len(t_seq)
        is_glyco = len(ligs) > 0

        # Map target numbering: Sushi4+neck -> start 130 (86 aa), arm2 -> start 1 (215 aa), N523 -> 101 aa
        cif_path = out_dir / f"{job_name}_model.cif"
        if t_len == 86:
            b_mode = self.mode_by_seq.get(
                b_seq,
                self.binder_mode_override
                if self.binder_mode_override is not None
                else ("far" if self.fail_foldback else "good"),
            )
            _make_synthetic_arm2_a3g3f_chair_cif(
                cif_path,
                binder_seq=b_seq,
                binder_mode=b_mode,
                start_res=130,
                end_res=215,
            )
            if self.short_nd2_c1 and is_glyco:
                # Pull ASN-60 ND2 to 1.28 A from R1:C1 (reproducing unrelaxed AF3 ND2-C1 < 1.35 A
                # where strict glyco_stereo_ok == 0 while Cremer-Pople ring_pucker_ok == 1).
                lines_raw = cif_path.read_text(encoding="utf-8").splitlines()
                c1_xyz = None
                for ln in lines_raw:
                    toks = ln.split()
                    if ln.startswith("HETATM") and len(toks) >= 13 and toks[6] == "C" and toks[3] == "C1":
                        c1_xyz = np.array([float(toks[10]), float(toks[11]), float(toks[12])], dtype=np.float64)
                        break
                if c1_xyz is not None:
                    patched: list[str] = []
                    for ln in lines_raw:
                        toks = ln.split()
                        if (
                            ln.startswith("ATOM")
                            and len(toks) >= 13
                            and toks[6] == "A"
                            and toks[8] == "60"
                            and toks[3] == "ND2"
                        ):
                            nd2_old = np.array([float(toks[10]), float(toks[11]), float(toks[12])], dtype=np.float64)
                            vec = nd2_old - c1_xyz
                            nd2_new = c1_xyz + vec / np.linalg.norm(vec) * 1.28
                            toks[10] = f"{nd2_new[0]:.3f}"
                            toks[11] = f"{nd2_new[1]:.3f}"
                            toks[12] = f"{nd2_new[2]:.3f}"
                            patched.append(" ".join(toks))
                        else:
                            patched.append(ln)
                    cif_path.write_text("\n".join(patched) + "\n", encoding="utf-8")
            # If bare, remove HETATM sugar lines
            if not is_glyco:
                kept = [ln for ln in cif_path.read_text(encoding="utf-8").splitlines() if not ln.startswith("HETATM")]
                cif_path.write_text("\n".join(kept) + "\n", encoding="utf-8")
        elif t_len == 215:
            _make_synthetic_arm2_a3g3f_chair_cif(
                cif_path,
                binder_seq=b_seq,
                binder_mode="good",
                start_res=1,
                end_res=215,
            )
            if not is_glyco:
                kept = [ln for ln in cif_path.read_text(encoding="utf-8").splitlines() if not ln.startswith("HETATM")]
                cif_path.write_text("\n".join(kept) + "\n", encoding="utf-8")
            elif len(ligs) == 7:
                # Keep only first 7 sugars (A1G0F)
                keep_cids = set("CDEFGHI")
                kept = []
                for ln in cif_path.read_text(encoding="utf-8").splitlines():
                    if ln.startswith("HETATM") and ln.split()[6] not in keep_cids:
                        continue
                    kept.append(ln)
                cif_path.write_text("\n".join(kept) + "\n", encoding="utf-8")
        else:
            # N523 decoy (101 aa)
            _make_synthetic_arm2_a3g3f_chair_cif(
                cif_path,
                binder_seq=b_seq,
                binder_mode="far",
                start_res=130,
                end_res=215,
            )
            # Adjust to 101 aa synthetic chain A
            lines = cif_path.read_text(encoding="utf-8").splitlines()
            cif_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        cx = structure.load_structure(cif_path)
        token_chains: list[str] = []
        atom_chains: list[str] = []
        atom_plddts: list[float] = []
        for cid in sorted(cx.all_chains):
            ch = cx.all_chains[cid]
            if cid in ("A", "B"):
                token_chains.extend([cid] * ch.n_res)
            else:
                token_chains.extend([cid] * len(ch.xyz))
            atom_chains.extend([cid] * len(ch.xyz))
            atom_plddts.extend([self.binder_plddt if cid == "B" else 85.0] * len(ch.xyz))

        clean_bonus = 0.15 if (b_seq.count("C") == 0 and b_seq.count("P") == 0) else 0.0
        if b_seq in self.iptm_by_seq and is_glyco and t_len == 86:
            iptm_b = float(self.iptm_by_seq[b_seq])
            pae_val = 5.0 if iptm_b >= 0.40 else 18.0
        elif t_len == 101:
            iptm_b = 0.18
            pae_val = 18.0
        elif not is_glyco:
            iptm_b = 0.22
            pae_val = 15.0
        elif self.fail_foldback:
            iptm_b = 0.15
            pae_val = 20.0
        elif len(ligs) == 7:
            iptm_b = 0.42
            pae_val = 9.0
        else:
            iptm_b = 0.62 + clean_bonus
            pae_val = 3.5

        n_tok = len(token_chains)
        pae = np.full((n_tok, n_tok), pae_val, dtype=float)
        np.fill_diagonal(pae, 0.5)
        summary = {
            "ptm": 0.80,
            "iptm": iptm_b,
            "chain_iptm": [iptm_b, iptm_b],
            "ranking_score": 0.85 if is_glyco else 0.45,
        }
        conf = {
            "pae": pae.tolist(),
            "token_chain_ids": token_chains,
            "atom_plddts": atom_plddts,
            "atom_chain_ids": atom_chains,
        }
        (out_dir / f"{job_name}_summary_confidences.json").write_text(json.dumps(summary), encoding="utf-8")
        (out_dir / f"{job_name}_confidences.json").write_text(json.dumps(conf), encoding="utf-8")
        return cif_path, summary, conf


class TestN624GlycoWave6(unittest.TestCase):
    """Comprehensive synthetic-fixture unit tests for Wave 6."""

    def test_stage0_slicing_t0_audit_hotspots_and_geometry_filters(self) -> None:
        """Stage 0 slices 86-aa Sushi4+neck (N624=60, S4=10..72), passes strict t0_audit, and filters RFD4 geometry."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            arm2_cif = root / "arm2_a3g3f_model.cif"
            _make_synthetic_arm2_a3g3f_chair_cif(arm2_cif, binder_seq=None, start_res=1, end_res=215)

            # 1) Target slicing + t0_audit
            s4neck_cif = root / "inputs" / "sushi4_neck_a3g3f.cif"
            sinfo = w6.slice_arm2_cif_to_sushi4_neck(arm2_cif, s4neck_cif)
            self.assertEqual(sinfo["target_len"], 86)
            self.assertEqual(sinfo["n_pos"], 60)
            self.assertEqual(sinfo["s4_range"], [10, 72])
            self.assertEqual(sinfo["n_sugars"], 12)
            self.assertEqual(sinfo["sequence"][59], "N")

            t0_arm2 = w6.audit_a3g3f_target_cif(arm2_cif, asn_res_id=189, require_strict_stereo=True)
            self.assertTrue(t0_arm2["audit_ok"])
            self.assertEqual(t0_arm2["glyco_stereo_ok"], 1)

            t0_s4n = w6.audit_a3g3f_target_cif(s4neck_cif, asn_res_id=60, require_strict_stereo=True)
            self.assertTrue(t0_s4n["audit_ok"])
            self.assertEqual(t0_s4n["n_sugars"], 12)
            self.assertTrue(t0_s4n["o1_leak_ok"])
            self.assertLessEqual(t0_s4n["asn_nd2_r1_c1_dist_a"], 2.0)
            self.assertEqual(t0_s4n["glyco_stereo_ok"], 1)

            # 2) Hotspots: 23 sugar : 8 Sushi4 rim -> ratio 2.875 in [2.5, 3.0]
            hs = w6.select_wave6_sushi4_neck_hotspots(s4neck_cif)
            self.assertEqual(hs["n_sugar_total"], 23)
            self.assertEqual(hs["n_rim_atoms"], 8)
            self.assertGreaterEqual(hs["glycan_to_rim_ratio"], 2.5)
            self.assertLessEqual(hs["glycan_to_rim_ratio"], 3.0)

            # 3) Geometry pocket filter + Kabsch clash + severe bb clash + SS >= 45%
            arm2_atoms = w3.parse_mmcif_heavy_atoms(arm2_cif)
            samples = root / "rfd4" / "out" / "inference_samples"
            good_seq = ("WYKQDENSTQ" * 7)[:68]
            _make_synthetic_arm2_a3g3f_chair_cif(
                samples / "bb_good_1_generated.cif", binder_seq=good_seq, binder_mode="good", start_res=130, end_res=215
            )
            _make_synthetic_arm2_a3g3f_chair_cif(
                samples / "bb_ctld_2_generated.cif", binder_seq=good_seq, binder_mode="ctld_clash", start_res=130, end_res=215
            )
            _make_synthetic_arm2_a3g3f_chair_cif(
                samples / "bb_clash_3_generated.cif", binder_seq=good_seq, binder_mode="bb_clash", start_res=130, end_res=215
            )
            _make_synthetic_arm2_a3g3f_chair_cif(
                samples / "bb_coil_4_generated.cif", binder_seq=good_seq, binder_mode="coil", start_res=130, end_res=215
            )
            _make_synthetic_arm2_a3g3f_chair_cif(
                samples / "bb_far_5_generated.cif", binder_seq=good_seq, binder_mode="far", start_res=130, end_res=215
            )

            g_good = w6.evaluate_stage0_geometry(samples / "bb_good_1_generated.cif", arm2_atoms)
            self.assertEqual(g_good["geom_pass"], 1)
            self.assertGreaterEqual(g_good["glycan_contacts_45"], 12)
            self.assertGreaterEqual(g_good["n_sugars_contacted"], 3)
            self.assertGreaterEqual(g_good["nonstem_man_gal_fuc_hit"], 1)
            self.assertGreaterEqual(g_good["glycan_delta_rasa"], 150.0)
            self.assertGreaterEqual(g_good["ss_frac"], 0.45)
            self.assertLessEqual(g_good["rigid_ctld_hv25"], 2)
            self.assertEqual(g_good["severe_bb_clashes"], 0)

            g_ctld = w6.evaluate_stage0_geometry(samples / "bb_ctld_2_generated.cif", arm2_atoms)
            self.assertEqual(g_ctld["geom_pass"], 0)
            self.assertGreater(g_ctld["rigid_ctld_hv25"], 2)

            g_bb = w6.evaluate_stage0_geometry(samples / "bb_clash_3_generated.cif", arm2_atoms)
            self.assertEqual(g_bb["geom_pass"], 0)
            self.assertGreater(g_bb["severe_bb_clashes"], 0)

            g_coil = w6.evaluate_stage0_geometry(samples / "bb_coil_4_generated.cif", arm2_atoms)
            self.assertEqual(g_coil["geom_pass"], 0)
            self.assertLess(g_coil["ss_frac"], 0.45)

            # 4) Biological abort when < 2 geometric passers
            rc = w6.cmd_stage0_filter(
                argparse.Namespace(
                    run=str(root), out_dir=str(root / "w6"), arm2_a3g3f_cif=str(arm2_cif),
                    rfd4_samples_dir=str(samples), max_foldback=12, min_seeds=2,
                    min_glycan_c45=12, min_sugars=3, min_nonstem_mgf=1, min_delta_rasa=150.0,
                    min_ss_frac=0.45, max_ctld_hv25=2,
                )
            )
            self.assertEqual(rc, 0)
            self.assertTrue((root / "w6" / ".done_stage0_abort").exists())
            s0_sum = json.loads((root / "w6" / "stage0_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(s0_sum["status"], "BIOLOGICAL_ABORT")
            self.assertEqual(s0_sum["n_geom_pass"], 1)

    def test_stage0_foldback_biological_abort_and_pass_selection(self) -> None:
        """Stage 0 fold-back triggers clean biological abort if < 2 pass, or picks top 2 distinct seeds."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            arm2_cif = root / "arm2_a3g3f_model.cif"
            _make_synthetic_arm2_a3g3f_chair_cif(arm2_cif, start_res=1, end_res=215)
            s4neck_fa = root / "s4neck.fasta"
            s4neck_fa.write_text(f">s4neck\n{_make_arm2_seq()[129:]}\n", encoding="utf-8")

            samples = root / "rfd4" / "out" / "inference_samples"
            seq1 = ("WYKQDEGRSTQ" * 7)[:68]
            seq2 = ("EYKQDENSTQG" * 7)[:68]
            _make_synthetic_arm2_a3g3f_chair_cif(
                samples / "bb1_generated.cif", binder_seq=seq1, binder_mode="good", start_res=130, end_res=215
            )
            _make_synthetic_arm2_a3g3f_chair_cif(
                samples / "bb2_generated.cif", binder_seq=seq2, binder_mode="good", start_res=130, end_res=215
            )

            # Case A: Strict holo mode biological abort when binder drifts far from glycan
            w6_abort = root / "w6_abort"
            w6.cmd_stage0_filter(
                argparse.Namespace(
                    run=str(root), out_dir=str(w6_abort), arm2_a3g3f_cif=str(arm2_cif),
                    rfd4_samples_dir=str(samples), max_foldback=12, min_seeds=2,
                    min_glycan_c45=12, min_sugars=3, min_nonstem_mgf=1, min_delta_rasa=150.0,
                    min_ss_frac=0.45, max_ctld_hv25=2,
                )
            )
            self.assertFalse((w6_abort / ".done_stage0_abort").exists())
            sum_abort = w6.run_stage0_foldback(
                out_dir=w6_abort, arm2_cif=arm2_cif, s4neck_fasta=s4neck_fa, msa_json=None,
                foldback_mode="holo",
                runner=_Wave6MockAF3Runner(fail_foldback=True),
            )
            self.assertEqual(sum_abort["status"], "BIOLOGICAL_ABORT")
            self.assertEqual(sum_abort["foldback_mode"], "holo")
            self.assertTrue((w6_abort / ".done_stage0_abort").exists())
            self.assertTrue((w6_abort / "stage0_diagnostics.tsv").exists())

            # Case A2: Default Option-A monomer mode biological abort when monomer fails to fold (coil) or pLDDT < 0.65
            w6_mono_abort = root / "w6_mono_abort"
            w6.cmd_stage0_filter(
                argparse.Namespace(
                    run=str(root), out_dir=str(w6_mono_abort), arm2_a3g3f_cif=str(arm2_cif),
                    rfd4_samples_dir=str(samples), max_foldback=12, min_seeds=2,
                    min_glycan_c45=12, min_sugars=3, min_nonstem_mgf=1, min_delta_rasa=150.0,
                    min_ss_frac=0.45, max_ctld_hv25=2,
                )
            )
            sum_mono_abort = w6.run_stage0_foldback(
                out_dir=w6_mono_abort, arm2_cif=arm2_cif, s4neck_fasta=s4neck_fa, msa_json=None,
                runner=_Wave6MockAF3Runner(binder_mode_override="coil"),
            )
            self.assertEqual(sum_mono_abort["status"], "BIOLOGICAL_ABORT")
            self.assertEqual(sum_mono_abort["foldback_mode"], "monomer")
            self.assertTrue((w6_mono_abort / ".done_stage0_abort").exists())
            diag_abort = gb.read_tsv(w6_mono_abort / "stage0_diagnostics.tsv")
            self.assertGreater(float(diag_abort[0]["foldback_mono_rmsd"]), 3.5)
            self.assertIn("mono_rmsd>3.5", diag_abort[0]["reject_reason"])

            # Case B: Option-A default monomer mode PASSES monomer-folded drifted/unrelaxed seeds
            # (ca_rmsd > 3.5, fb_c45 == 0, fb_ctld > 2, unrelaxed ND2-C1 = 1.28 A -> fb_stereo == 0,
            #  but foldback_mono_rmsd <= 3.5, pLDDT >= 0.65, foldback_ring_pucker_ok == 1)
            # and ranks by (iptm + 0.5*ipsae, -ca_rmsd, -mono_rmsd, plddt), while holo mode rejects them.
            seq3 = ("DYKQDEKRSTQ" * 7)[:68]
            samples3 = root / "rfd4_3" / "out" / "inference_samples"
            _make_synthetic_arm2_a3g3f_chair_cif(
                samples3 / "bb1_generated.cif", binder_seq=seq1, binder_mode="good", start_res=130, end_res=215
            )
            _make_synthetic_arm2_a3g3f_chair_cif(
                samples3 / "bb2_generated.cif", binder_seq=seq2, binder_mode="good", start_res=130, end_res=215
            )
            _make_synthetic_arm2_a3g3f_chair_cif(
                samples3 / "bb3_generated.cif", binder_seq=seq3, binder_mode="good", start_res=130, end_res=215
            )
            w6_opt_a = root / "w6_opt_a"
            w6.cmd_stage0_filter(
                argparse.Namespace(
                    run=str(root), out_dir=str(w6_opt_a), arm2_a3g3f_cif=str(arm2_cif),
                    rfd4_samples_dir=str(samples3), max_foldback=12, min_seeds=2,
                    min_glycan_c45=12, min_sugars=3, min_nonstem_mgf=1, min_delta_rasa=150.0,
                    min_ss_frac=0.45, max_ctld_hv25=2,
                )
            )
            runner_opt_a = _Wave6MockAF3Runner(
                short_nd2_c1=True,
                binder_plddt=85.0,
                iptm_by_seq={seq1: 0.14, seq2: 0.36, seq3: 0.22},
                mode_by_seq={seq1: "far", seq2: "ctld_clash", seq3: "far"},
            )
            # First confirm strict holo rejects all 3 (due to drift + short ND2-C1 stereo)
            sum_holo_rej = w6.run_stage0_foldback(
                out_dir=w6_opt_a, arm2_cif=arm2_cif, s4neck_fasta=s4neck_fa, msa_json=None,
                foldback_mode="holo", runner=runner_opt_a,
            )
            self.assertEqual(sum_holo_rej["status"], "BIOLOGICAL_ABORT")
            self.assertTrue((w6_opt_a / ".done_stage0_abort").exists())

            # Now run Option-A default monomer mode: clears stale abort sentinel, passes all 3, picks seq2 then seq3!
            sum_opt_a = w6.run_stage0_foldback(
                out_dir=w6_opt_a, arm2_cif=arm2_cif, s4neck_fasta=s4neck_fa, msa_json=None,
                runner=runner_opt_a,
            )
            self.assertEqual(sum_opt_a["status"], "OK")
            self.assertEqual(sum_opt_a["foldback_mode"], "monomer")
            self.assertFalse((w6_opt_a / ".done_stage0_abort").exists())
            self.assertEqual(sum_opt_a["n_foldback_pass"], 3)
            self.assertEqual(sum_opt_a["n_seeds_selected"], 2)
            seeds_a = gb.read_tsv(w6_opt_a / "stage0_seeds.tsv")
            self.assertEqual([s["sequence"] for s in seeds_a], [seq2, seq3])
            for s in seeds_a:
                self.assertLessEqual(float(s["foldback_mono_rmsd"]), 0.01)
                self.assertGreater(float(s["foldback_ca_rmsd"]), 3.5)
                self.assertEqual(int(s["foldback_ring_pucker_ok"]), 1)
            diag_a = gb.read_tsv(w6_opt_a / "stage0_diagnostics.tsv")
            self.assertTrue(all(int(r["foldback_glyco_stereo_ok"]) == 0 for r in diag_a))
            self.assertTrue(all(int(r["foldback_ring_pucker_ok"]) == 1 for r in diag_a))

            # Verify cached Stage-0 AF3 reload (runner=None) reuses all 3 cached predictions cleanly on CPU
            sum_cached = w6.run_stage0_foldback(
                out_dir=w6_opt_a, arm2_cif=arm2_cif, s4neck_fasta=s4neck_fa, msa_json=None,
                runner=None,
            )
            self.assertEqual(sum_cached["status"], "OK")
            self.assertEqual(sum_cached["n_foldback_reused_cache"], 3)
            self.assertEqual(sum_cached["selected_seed_ids"], sum_opt_a["selected_seed_ids"])

            # Case C: Passing 2 distinct well-docked seeds in strict holo mode too
            w6_ok = root / "w6_ok"
            w6.cmd_stage0_filter(
                argparse.Namespace(
                    run=str(root), out_dir=str(w6_ok), arm2_a3g3f_cif=str(arm2_cif),
                    rfd4_samples_dir=str(samples), max_foldback=12, min_seeds=2,
                    min_glycan_c45=12, min_sugars=3, min_nonstem_mgf=1, min_delta_rasa=150.0,
                    min_ss_frac=0.45, max_ctld_hv25=2,
                )
            )
            sum_ok = w6.run_stage0_foldback(
                out_dir=w6_ok, arm2_cif=arm2_cif, s4neck_fasta=s4neck_fa, msa_json=None,
                foldback_mode="holo",
                runner=_Wave6MockAF3Runner(fail_foldback=False),
            )
            self.assertEqual(sum_ok["status"], "OK")
            self.assertEqual(sum_ok["n_seeds_selected"], 2)
            seeds = gb.read_tsv(w6_ok / "stage0_seeds.tsv")
            self.assertEqual(len(seeds), 2)
            self.assertEqual(len({s["sequence"] for s in seeds}), 2)

    def test_stage1_shared_runner_3_arms_and_stage2_solmpnn_master_argon_audit(self) -> None:
        """End-to-end Stage 1 (shared runner, 3 arms, resumable) -> Stage 2 (<=6A pocket freeze + arm2 + Argon Gate B)."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            run = root / "run"
            out_dir = root / "w6"
            (run / "targets").mkdir(parents=True)
            arm2_seq = _make_arm2_seq()
            (run / "targets" / "arm2_436_650.fasta").write_text(f">arm2\n{arm2_seq}\n", encoding="utf-8")
            msa_json = root / "msa_full_data.json"
            _make_full_fc_msa_json(msa_json, arm2_seq)

            arm2_cif = root / "arm2_a3g3f_model.cif"
            _make_synthetic_arm2_a3g3f_chair_cif(arm2_cif, start_res=1, end_res=215)
            s4neck_fa = out_dir / "inputs" / "sushi4_neck_565_650.fasta"
            s4neck_fa.parent.mkdir(parents=True, exist_ok=True)
            s4neck_fa.write_text(f">s4neck\n{arm2_seq[129:]}\n", encoding="utf-8")

            # Dirty raw RFD4 seeds (contain C, P, and NAT sequon) to verify allow_init_forbidden=True purging
            dirty1 = "CPNATGDEKRSTQHGDEKRSTQHLVGDEKRSTQHGDEKRSTQHLVGDEKRSTQHGDEKRSTQHLVG"
            dirty2 = "CPNSTGDEKRSTQHGDEKRSTQHLVGDEKRSTQHGDEKRSTQHLVGDEKRSTQHGDEKRSTQHLVK"
            holo1 = out_dir / "seed1_holo.cif"
            holo2 = out_dir / "seed2_holo.cif"
            _make_synthetic_arm2_a3g3f_chair_cif(holo1, binder_seq=dirty1, binder_mode="good", start_res=130, end_res=215)
            _make_synthetic_arm2_a3g3f_chair_cif(holo2, binder_seq=dirty2, binder_mode="good", start_res=130, end_res=215)

            gb.write_tsv(
                out_dir / "stage0_seeds.tsv",
                [
                    {
                        "seed_id": "w6_rfd4_bb001", "design_id": "w6_rfd4_bb001",
                        "source_backbone": "w6_rfd4_bb001", "target_glycoform": "A3G3F",
                        "hotspot_mode": "S4NECK_A3G3F_2P8TO1", "binder_len": len(dirty1),
                        "sequence": dirty1, "holo_struct": str(holo1),
                    },
                    {
                        "seed_id": "w6_rfd4_bb002", "design_id": "w6_rfd4_bb002",
                        "source_backbone": "w6_rfd4_bb002", "target_glycoform": "A3G3F",
                        "hotspot_mode": "S4NECK_A3G3F_2P8TO1", "binder_len": len(dirty2),
                        "sequence": dirty2, "holo_struct": str(holo2),
                    },
                ],
            )

            # Verify 3-arm configs match exact specification
            cfgs = w6.build_wave6_stage1_arm_configs(
                gb.read_tsv(out_dir / "stage0_seeds.tsv")[0],
                stage1_dir=out_dir / "stage1",
                s4neck_fasta=s4neck_fa,
                arm2_cif=arm2_cif,
                msa_json=msa_json,
                steps=45,
                tmp_root=str(root),
                jax_cache_dir=str(root / "jax"),
            )
            by_arm = {c["arm"]: c for c in cfgs}
            self.assertEqual(set(by_arm), {"1A_ctrl", "1B_carb", "1C_lmpnn"})
            self.assertIn(384, by_arm["1B_carb"]["buckets"])
            self.assertEqual(by_arm["1A_ctrl"]["ctld_pred_s4_range"], [10, 72])
            self.assertTrue(by_arm["1A_ctrl"]["allow_init_forbidden"])
            self.assertEqual(by_arm["1A_ctrl"]["w_forbidden_aa"], 2.0)
            self.assertEqual(by_arm["1A_ctrl"]["w_glycan_contacts"], 0.0)
            self.assertEqual(by_arm["1A_ctrl"]["w_stereo_penalty"], 0.0)
            self.assertEqual(by_arm["1A_ctrl"]["lazy_bare_interval"], 1)
            self.assertEqual(by_arm["1A_ctrl"]["mask_refresh_interval"], 0)
            self.assertEqual(by_arm["1B_carb"]["mutation_method"], "carb_blosum")
            self.assertEqual(by_arm["1B_carb"]["mutation_rate"], "2-1")
            self.assertEqual(by_arm["1B_carb"]["w_glycan_contacts"], 0.25)
            self.assertEqual(by_arm["1B_carb"]["w_stereo_penalty"], 0.0)
            self.assertEqual(by_arm["1B_carb"]["mask_refresh_interval"], 15)
            self.assertEqual(by_arm["1B_carb"]["p_nonint"], 0.15)
            self.assertEqual(by_arm["1B_carb"]["lazy_bare_interval"], 5)
            self.assertEqual(by_arm["1C_lmpnn"]["mutation_method"], "ligand_mpnn_biased")
            self.assertEqual(by_arm["1C_lmpnn"]["mpnn_refresh_interval"], 5)
            self.assertEqual(by_arm["1C_lmpnn"]["mutation_rate"], "4-1")
            self.assertEqual(by_arm["1C_lmpnn"]["w_stereo_penalty"], 0.0)
            self.assertEqual(by_arm["1B_carb"]["ref_cif"], str(holo1))
            # Prefer rfd4_cif over holo_struct when rfd4_cif exists (so RMSD_core guides toward glycan pocket)
            rfd4_ref = out_dir / "seed1_rfd4.cif"
            _make_synthetic_arm2_a3g3f_chair_cif(rfd4_ref, binder_seq=dirty1, binder_mode="good", start_res=130, end_res=215)
            seed_with_rfd4 = {**gb.read_tsv(out_dir / "stage0_seeds.tsv")[0], "rfd4_cif": str(rfd4_ref)}
            cfgs_rfd4 = w6.build_wave6_stage1_arm_configs(
                seed_with_rfd4,
                stage1_dir=out_dir / "stage1",
                s4neck_fasta=s4neck_fa,
                arm2_cif=arm2_cif,
                msa_json=msa_json,
                steps=45,
                tmp_root=str(root),
                jax_cache_dir=str(root / "jax"),
            )
            self.assertEqual(cfgs_rfd4[0]["ref_cif"], str(rfd4_ref))

            # Run Stage 1 with single shared mock runner (6 steps so dirty C/P/N-X-S/T purges to 0/0/0)
            mock_runner = _Wave6MockAF3Runner()
            s1_res = w6.run_stage1_evolve(
                out_dir=out_dir, arm2_cif=arm2_cif, s4neck_fasta=s4neck_fa, msa_json=msa_json,
                steps=6, top_per_arm=2, tmp_root=str(root), jax_cache_dir=str(root / "jax"),
                runner=mock_runner,
            )
            self.assertEqual(s1_res["n_trajectories"], 6)
            self.assertGreaterEqual(s1_res["n_candidates"], 3)

            # Resumability check: second call executes 0 new AF3 predictions
            calls_after_s1 = len(mock_runner.calls)
            w6.run_stage1_evolve(
                out_dir=out_dir, arm2_cif=arm2_cif, s4neck_fasta=s4neck_fa, msa_json=msa_json,
                steps=6, top_per_arm=2, tmp_root=str(root), jax_cache_dir=str(root / "jax"),
                runner=mock_runner,
            )
            self.assertEqual(len(mock_runner.calls), calls_after_s1)

            s1_cands = gb.read_tsv(out_dir / "stage1" / "stage1_candidates.tsv")
            for r in s1_cands:
                self.assertEqual(r["cys_cnt"], "0")
                self.assertEqual(r["pro_cnt"], "0")
                self.assertEqual(r["sequon_cnt"], "0")
                self.assertEqual(proposals.cp_count(r["sequence"]), 0)
                self.assertEqual(proposals.sequon_count(r["sequence"]), 0)

            # Stage 2: mock SolubleMPNN exterior redesign preserving <= 6.0 A pocket residues
            captured_fixed: list[list[int]] = []

            def _fake_mpnn(
                pdb_path, red_res, mpnn_out, *, bnd_len, seen, target_n,
                model_type, checkpoint, fixed_res_1based=None, **kw
            ):
                captured_fixed.append(sorted(fixed_res_1based or []))
                src_seq = next(iter(seen))
                buf = list(src_seq)
                for pos1 in red_res[:4]:
                    buf[pos1 - 1] = "Q" if buf[pos1 - 1] != "Q" else "E"
                new_s = "".join(buf)
                v = gb.validate_glyco_binder_seq(new_s, "ligandmpnn", max_ala_frac=0.25)
                return [(new_s, v, None, "standard")]

            with mock.patch.object(mc2, "_run_mpnn_with_sequon_rescue", side_effect=_fake_mpnn):
                rc_s2p = w6.cmd_stage2_prep(
                    argparse.Namespace(
                        run=str(run), out_dir=str(out_dir), msa_json=str(msa_json), interface_dist=6.0
                    )
                )
            self.assertEqual(rc_s2p, 0)
            self.assertTrue(all(len(fx) > 0 for fx in captured_fixed))

            s2_designs = gb.read_tsv(out_dir / "stage2" / "stage2_designs.tsv")
            self.assertGreaterEqual(len(s2_designs), 6)
            by_ckpt: dict[str, dict[str, str]] = {}
            for r in s2_designs:
                self.assertEqual(proposals.cp_count(r["sequence"]), 0)
                self.assertEqual(proposals.sequon_count(r["sequence"]), 0)
                by_ckpt.setdefault(r["checkpoint_id"], {})[r["variant_type"]] = r["sequence"]
            # Confirm pocket residues identical between direct and solmpnn, while exterior changed
            for idx, (cid, vmap) in enumerate(by_ckpt.items()):
                if "direct" in vmap and "solmpnn" in vmap:
                    self.assertNotEqual(vmap["direct"], vmap["solmpnn"])
                    pocket = mc2.pocket_res_1based_from_pdb(out_dir / "stage2" / "pdbs" / f"{cid}.pdb", cutoff=6.0)
                    for p1 in pocket:
                        self.assertEqual(vmap["direct"][p1 - 1], vmap["solmpnn"][p1 - 1])

            # Stage 2 AF3 + ReGlyco prep + synthetic ReGlyco/tmol + Report
            s2_counts = w6.run_stage2_af3(out_dir / "stage2", runner=mock_runner)
            self.assertEqual(s2_counts["a3g3f"], len(s2_designs))
            self.assertEqual(s2_counts["bare"], len(s2_designs))
            self.assertEqual(s2_counts["a1g0f"], len(s2_designs))
            self.assertEqual(s2_counts["n523"], len(s2_designs))

            w6.cmd_stage2_prep_reglyco(argparse.Namespace(out_dir=str(out_dir)))
            self.assertEqual(len(list((out_dir / "stage2" / "reglyco_pdbs").glob("*.pdb"))), len(s2_designs))

            gb.write_tsv(
                out_dir / "stage2" / "reglyco_out" / "scores.tsv",
                [
                    {"complex": r["design_id"], "glycan": g, "score": "0.20", "v2_frac17": "0.08", "v2_median_mind": "2.1"}
                    for r in s2_designs
                    for g in ("main", "cx", "hyb", "hm", "alt1", "alt2")
                ],
            )
            gb.write_tsv(
                out_dir / "stage2" / "tmol_scored.tsv",
                [
                    {
                        "design_id": r["design_id"], "sc_python": "0.7000", "tmol_E_int_glyco": "-40.0",
                        "tmol_E_int_bare": "-12.0", "delta_e_tmol": "-28.0", "biotite_dSASA": "1400.0",
                        "tmol_E_per_dSASA_x100": "-2.8571", "post_relax_stereo_ok": "1",
                    }
                    for r in s2_designs
                ],
            )

            rc_rep = w6.cmd_stage2_report(argparse.Namespace(out_dir=str(out_dir)))
            self.assertEqual(rc_rep, 0)
            master_tsv = out_dir / "wave6_dryrun_master.tsv"
            self.assertTrue(master_tsv.exists())
            self.assertTrue((out_dir / "stage_summary.tsv").exists())
            w6_sum = json.loads((out_dir / "wave6_dryrun_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(w6_sum["go_nogo_decision"], "GO")
            self.assertGreaterEqual(w6_sum["n_go_nogo_pass"], 1)

            # Verify Argon Gate-B sequence + metrics audit passes cleanly (NEVER passing --check-privacy)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(AUDIT_TOOL),
                    "--check-sequences", str(master_tsv),
                    "--name-col", "design_id",
                    "--forbid-sequon",
                    "--check-metrics", str(master_tsv),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"argon_audit failed:\n{proc.stdout}\n{proc.stderr}")

    def test_shell_runner_syntax_gate_b_and_guardrails(self) -> None:
        """run_n624_glyco_wave6.sh passes bash -n, check_stage_runner.py, and contains required guardrails."""
        runner_sh = DESIGN_DIR / "run_n624_glyco_wave6.sh"
        p1 = subprocess.run(["bash", "-n", str(runner_sh)], capture_output=True, text=True, check=False)
        self.assertEqual(p1.returncode, 0, p1.stderr)
        p2 = subprocess.run(
            [sys.executable, str(RUNNER_CHECK_TOOL), str(runner_sh)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p2.returncode, 0, p2.stdout + p2.stderr)
        txt = runner_sh.read_text(encoding="utf-8")
        for req in (
            ".done_stage0_abort",
            "USER_APPROVED",
            "ALLOW_COEXIST_MD",
            "flock -s",
            "taskset -c 0-47,96-143",
            "<DATA_ROOT>/tmp/pd_watch",
            "timings.tsv",
        ):
            self.assertIn(req, txt)

    def test_cli_build_parser_all_runner_invocations_and_seed_precedence(self) -> None:
        """All 8 n624_glyco_wave6.py invocations from run_n624_glyco_wave6.sh parse cleanly, including --seed before/after subcommand."""
        parser = w6.build_parser()
        invocations: list[tuple[str, list[str], int]] = [
            (
                "stage0_prep",
                [
                    "stage0_prep",
                    "--run", "<DATA_ROOT>/pd/runs/r",
                    "--out-dir", "<DATA_ROOT>/pd/runs/r/w6",
                    "--arm2-a3g3f-cif", "<DATA_ROOT>/pd/runs/r/arm2.cif",
                    "--seg-min", "65",
                    "--seg-max", "95",
                ],
                0,
            ),
            (
                "stage0_filter",
                [
                    "stage0_filter",
                    "--run", "<DATA_ROOT>/pd/runs/r",
                    "--out-dir", "<DATA_ROOT>/pd/runs/r/w6",
                    "--arm2-a3g3f-cif", "<DATA_ROOT>/pd/runs/r/arm2.cif",
                    "--max-foldback", "12",
                    "--min-seeds", "2",
                ],
                0,
            ),
            (
                "stage0_foldback",
                [
                    "stage0_foldback",
                    "--run", "<DATA_ROOT>/pd/runs/r",
                    "--out-dir", "<DATA_ROOT>/pd/runs/r/w6",
                    "--arm2-a3g3f-cif", "<DATA_ROOT>/pd/runs/r/arm2.cif",
                    "--msa-json", "<DATA_ROOT>/pd/runs/msa.json",
                    "--min-seeds", "2",
                    "--n-seeds", "2",
                    "--foldback-mode", "monomer",
                    "--tmp-root", "<DATA_ROOT>/tmp",
                    "--jax-cache-dir", "<DATA_ROOT>/tmp/jax_cache_af3",
                ],
                0,
            ),
            (
                "stage1_evolve",
                [
                    "stage1_evolve",
                    "--run", "<DATA_ROOT>/pd/runs/r",
                    "--out-dir", "<DATA_ROOT>/pd/runs/r/w6",
                    "--arm2-a3g3f-cif", "<DATA_ROOT>/pd/runs/r/arm2.cif",
                    "--msa-json", "<DATA_ROOT>/pd/runs/msa.json",
                    "--steps", "45",
                    "--top-per-arm", "2",
                    "--seed", "0",
                    "--tmp-root", "<DATA_ROOT>/tmp",
                    "--jax-cache-dir", "<DATA_ROOT>/tmp/jax_cache_af3",
                ],
                0,
            ),
            (
                "stage2_prep",
                [
                    "stage2_prep",
                    "--run", "<DATA_ROOT>/pd/runs/r",
                    "--out-dir", "<DATA_ROOT>/pd/runs/r/w6",
                    "--msa-json", "<DATA_ROOT>/pd/runs/msa.json",
                    "--interface-dist", "6.0",
                ],
                0,
            ),
            (
                "stage2_af3",
                [
                    "stage2_af3",
                    "--out-dir", "<DATA_ROOT>/pd/runs/r/w6",
                    "--jax-cache-dir", "<DATA_ROOT>/tmp/jax_cache_af3",
                ],
                0,
            ),
            (
                "stage2_prep_reglyco",
                [
                    "stage2_prep_reglyco",
                    "--out-dir", "<DATA_ROOT>/pd/runs/r/w6",
                ],
                0,
            ),
            (
                "stage2_report",
                [
                    "stage2_report",
                    "--out-dir", "<DATA_ROOT>/pd/runs/r/w6",
                ],
                0,
            ),
        ]

        runner_txt = (DESIGN_DIR / "run_n624_glyco_wave6.sh").read_text(encoding="utf-8")
        for subcmd, argv, expected_seed in invocations:
            self.assertIn(subcmd, runner_txt)
            ns = parser.parse_args(argv)
            self.assertEqual(ns.cmd, subcmd)
            self.assertEqual(ns.seed, expected_seed)
            # Pre-subcommand --seed must not be overwritten by subparser default
            ns_pre = parser.parse_args(["--seed", "7", *argv]) if "--seed" not in argv else parser.parse_args(
                ["--seed", "7", *[a for i, a in enumerate(argv) if a != "--seed" and (i == 0 or argv[i - 1] != "--seed")]]
            )
            self.assertEqual(ns_pre.seed, 7, f"pre-subcommand --seed overwritten for {subcmd}")
            # Post-subcommand --seed must also work on every subparser
            ns_post = parser.parse_args([*argv, "--seed", "7"])
            self.assertEqual(ns_post.seed, 7, f"post-subcommand --seed failed for {subcmd}")

        # Explicit Challenger reproduction: stage1_evolve ... --seed 7 and --seed 7 stage1_evolve
        s1_base = [
            "stage1_evolve",
            "--run", "<DATA_ROOT>/pd/runs/2026-11-24_N624_glyco_bench",
            "--out-dir", "<DATA_ROOT>/pd/runs/2026-11-24_N624_glyco_bench/wave6_a3g3f_af3hall_dryrun",
            "--arm2-a3g3f-cif", "<DATA_ROOT>/pd/runs/2026-11-24_N624_glyco_bench/targets/af3_out/arm2_a3g3f/arm2_a3g3f_model.cif",
            "--msa-json", "<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3_msa_cache/msa_full/msa_full_data.json",
            "--steps", "45",
            "--top-per-arm", "2",
            "--tmp-root", "<DATA_ROOT>/tmp",
            "--jax-cache-dir", "<DATA_ROOT>/tmp/jax_cache_af3",
        ]
        self.assertEqual(parser.parse_args(["--seed", "7", *s1_base]).seed, 7)
        self.assertEqual(parser.parse_args([*s1_base, "--seed", "7"]).seed, 7)
        self.assertEqual(parser.parse_args([*s1_base, "--seed", "0"]).seed, 0)
        # Verify --foldback-mode default and choices
        s0fb_base = ["stage0_foldback", "--run", "<DATA_ROOT>/pd/runs/r", "--out-dir", "<DATA_ROOT>/pd/runs/r/w6"]
        self.assertEqual(parser.parse_args(s0fb_base).foldback_mode, "monomer")
        self.assertEqual(parser.parse_args([*s0fb_base, "--foldback-mode", "holo"]).foldback_mode, "holo")


if __name__ == "__main__":
    unittest.main()
