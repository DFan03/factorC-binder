"""Physics-based glycan polar interface energy (Rosetta 2021.16 -include_sugars) & directional BUNS_gly_OH.

Empirically validated on work CPU (`a2_step26_s101_glyco_model_tmol_relaxed.cif`):
  - `tmol 0.2.0` has 0 carbohydrate CCD types (312 residue types, no NAG/BMA/MAN/GAL/FUC) -> skips sugars.
  - `Rosetta 2021.16 score_jd2.mpi.linuxgccrelease -include_sugars -auto_setup_metals -no_optH false`
    scores all 12 A3G3F sugars cleanly in ~5-7 s/call (single-process, no mpirun) and returns
    `dE_polar_gly = -20.764 REU` (`d_hbond_sc=-3.697, d_hbond_bb_sc=-1.374, d_fa_elec=-15.693`)
    and `fa_rep_if_gly = +3.699 REU`.

Strict isolation guarantee:
  `compute_glycan_polar_interface_energy` writes ONLY `{bg.pdb (binder+glycan), b.pdb (binder), g.pdb (glycan)}`
  excluding target protein Chain A entirely, so binder<->protein salt bridges NEVER leak into `delta_e_polar_gly`!
"""
from __future__ import annotations

import math
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .solubility import _POINTS, VDW, atom_sasa
from .structure import ComplexCoords, load_structure

DEFAULT_ROSETTA_SCORE_BIN = (
    "/opt/soft/rosetta/rosetta_bin_linux_2021.16.61629_bundle/main/source/bin/score_jd2.mpi.linuxgccrelease"
)
# Sugar polar atoms capable of H-bonding (hydroxyls O2/O3/O4/O6 + NAc amide N2/O7; ring O5 excluded as weak ether)
SUGAR_POLAR_HBOND_ATOMS: frozenset[str] = frozenset({"O2", "O3", "O4", "O6", "N2", "O7"})


def _format_pdb_atom(
    *,
    serial: int,
    atom_name: str,
    res_name: str,
    chain_id: str,
    res_seq: int,
    xyz: np.ndarray,
    element: str,
    record: str = "ATOM",
) -> str:
    an = atom_name.strip()
    if len(an) < 4 and len(element.strip()) == 1:
        an_f = f" {an:<3s}"
    else:
        an_f = f"{an:<4s}"[:4]
    el_f = element.strip().upper()[:2]
    return (
        f"{record:<6s}{serial:5d} {an_f} {res_name.strip()[:3]:>3s} {chain_id[:1]:1s}{int(res_seq):4d}    "
        f"{float(xyz[0]):8.3f}{float(xyz[1]):8.3f}{float(xyz[2]):8.3f}  1.00 20.00          {el_f:>2s}"
    )


def _write_chain_subset_pdb(
    cx: ComplexCoords,
    out_pdb: Path,
    chain_ids: Sequence[str],
    glycan_set: set[str],
) -> int:
    """Write selected chains from ComplexCoords to a clean PDB (ATOM for protein, HETATM for glycans)."""
    lines: list[str] = []
    serial = 1
    n_atoms = 0
    for cid in chain_ids:
        ch = cx.all_chains.get(cid)
        if ch is None or len(ch.xyz) == 0:
            continue
        rec = "HETATM" if cid in glycan_set else "ATOM"
        for i in range(len(ch.xyz)):
            r_idx = int(ch.atom_res[i])
            lines.append(
                _format_pdb_atom(
                    serial=serial,
                    atom_name=ch.atom_names[i],
                    res_name=ch.resnames[r_idx],
                    chain_id=cid,
                    res_seq=int(ch.resids[r_idx]),
                    xyz=ch.xyz[i],
                    element=ch.elements[i],
                    record=rec,
                )
            )
            serial += 1
            n_atoms += 1
        lines.append(f"TER   {serial:5d}")
        serial += 1
    lines.append("END")
    out_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return n_atoms


def _parse_rosetta_scorefile(sc_path: Path) -> dict[str, dict[str, float]]:
    """Parse Rosetta `score.sc` into `{description: {term: float}}`."""
    if not sc_path.exists():
        raise RuntimeError(f"Rosetta scorefile not produced: {sc_path}")
    lines = [ln.strip() for ln in sc_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    hdr: list[str] | None = None
    out: dict[str, dict[str, float]] = {}
    for ln in lines:
        if not ln.startswith("SCORE:"):
            continue
        toks = ln.split()
        if hdr is None:
            hdr = toks
            continue
        if len(toks) != len(hdr):
            continue
        rec = dict(zip(hdr, toks))
        desc = rec.get("description", "")
        vals: dict[str, float] = {}
        for k, v in rec.items():
            if k in ("SCORE:", "description"):
                continue
            try:
                vals[k] = float(v)
            except ValueError:
                pass
        if desc:
            out[desc] = vals
    return out


def compute_glycan_polar_interface_energy(
    cx_or_cif: ComplexCoords | str | Path,
    *,
    binder_chain: str = "B",
    glycan_chains: Sequence[str] | None = None,
    rosetta_bin: str | Path = DEFAULT_ROSETTA_SCORE_BIN,
    fail_loud_on_zero_glycan: bool = True,
    timeout_s: float = 90.0,
    scorer_fn: Callable[[Path, Path, Path], dict[str, dict[str, float]]] | None = None,
) -> dict[str, Any]:
    """Compute strictly isolated `binder <-> glycan` polar interface energy `(E_BG - E_B - E_G)`.

    Terms:
      - `delta_e_polar_gly = d_hbond_sc + d_hbond_bb_sc + d_fa_elec` (REU; negative = favorable)
      - `fa_rep_if_gly = d_fa_rep` (REU; positive = steric clash across binder-glycan interface)

    Target protein Chain A is excluded from `{bg.pdb, b.pdb, g.pdb}` so binder<->protein salt bridges
    can NEVER change `delta_e_polar_gly`. Fails loud if Rosetta drops sugars (`g` energy all `0.0`).
    """
    t0 = time.time()
    cx = (
        cx_or_cif
        if isinstance(cx_or_cif, ComplexCoords)
        else load_structure(cx_or_cif, target_chain="A", binder_chain=binder_chain)
    )
    gly_ids = (
        [c for c in glycan_chains if c in cx.glycan_chains]
        if glycan_chains is not None
        else sorted(cx.glycan_chains.keys())
    )
    if binder_chain not in cx.all_chains or not gly_ids:
        return {
            "delta_e_polar_gly": 0.0,
            "d_hbond_sc": 0.0,
            "d_hbond_bb_sc": 0.0,
            "d_fa_elec": 0.0,
            "fa_rep_if_gly": 0.0,
            "d_fa_atr": 0.0,
            "d_fa_sol": 0.0,
            "d_total_score": 0.0,
            "n_glycan_chains": len(gly_ids),
            "engine": "rosetta_2021_16_include_sugars",
            "wall_s": round(time.time() - t0, 3),
        }

    gly_set = set(gly_ids)
    with tempfile.TemporaryDirectory(prefix="polar_gly_") as td:
        tdir = Path(td)
        bg_p = tdir / "bg.pdb"
        b_p = tdir / "b.pdb"
        g_p = tdir / "g.pdb"
        _write_chain_subset_pdb(cx, bg_p, [binder_chain, *gly_ids], gly_set)
        _write_chain_subset_pdb(cx, b_p, [binder_chain], gly_set)
        _write_chain_subset_pdb(cx, g_p, gly_ids, gly_set)

        if scorer_fn is not None:
            scores = scorer_fn(bg_p, b_p, g_p)
        else:
            rbin = Path(rosetta_bin)
            if not rbin.exists():
                raise FileNotFoundError(
                    f"Rosetta score_jd2 binary not found at {rbin}; Track 4 Deep-Polar-DE requires non-zero sugar scorer"
                )
            sc_p = tdir / "score.sc"
            cmd = [
                str(rbin),
                "-in:file:s", str(bg_p), str(b_p), str(g_p),
                "-include_sugars",
                "-auto_setup_metals",
                "-ignore_unrecognized_res", "false",
                "-no_optH", "false",
                "-out:file:scorefile", str(sc_p),
                "-mute", "all",
            ]
            proc = subprocess.run(cmd, cwd=str(tdir), text=True, capture_output=True, timeout=float(timeout_s))
            if proc.returncode != 0:
                tail = ((proc.stdout or "") + "\n" + (proc.stderr or ""))[-1500:]
                raise RuntimeError(f"Rosetta score_jd2 -include_sugars failed (rc={proc.returncode}):\n{tail}")
            scores = _parse_rosetta_scorefile(sc_p)

    bg_row = scores.get("bg_0001") or scores.get("bg")
    b_row = scores.get("b_0001") or scores.get("b")
    g_row = scores.get("g_0001") or scores.get("g")
    if bg_row is None or b_row is None or g_row is None:
        raise RuntimeError(f"Missing expected Rosetta score rows in {sorted(scores.keys())}")

    # Fail-loud check: verify carbohydrates were actually scored non-zero!
    if fail_loud_on_zero_glycan:
        g_abs = abs(g_row.get("total_score", 0.0)) + abs(g_row.get("fa_elec", 0.0)) + abs(g_row.get("fa_atr", 0.0))
        if g_abs < 1e-6:
            raise RuntimeError(
                f"Glycan energy engine returned 0.0 on {len(gly_ids)} sugar chains (sugars skipped/dropped!): g_row={g_row}"
            )

    def _delta(term: str) -> float:
        return float(bg_row.get(term, 0.0)) - float(b_row.get(term, 0.0)) - float(g_row.get(term, 0.0))

    d_hb_sc = _delta("hbond_sc")
    d_hb_bb_sc = _delta("hbond_bb_sc")
    d_elec = _delta("fa_elec")
    d_rep = _delta("fa_rep")
    d_atr = _delta("fa_atr")
    d_sol = _delta("fa_sol")
    d_tot = _delta("total_score")
    d_polar = d_hb_sc + d_hb_bb_sc + d_elec

    return {
        "delta_e_polar_gly": round(float(d_polar), 4),
        "d_hbond_sc": round(float(d_hb_sc), 4),
        "d_hbond_bb_sc": round(float(d_hb_bb_sc), 4),
        "d_fa_elec": round(float(d_elec), 4),
        "fa_rep_if_gly": round(float(d_rep), 4),
        "d_fa_atr": round(float(d_atr), 4),
        "d_fa_sol": round(float(d_sol), 4),
        "d_total_score": round(float(d_tot), 4),
        "n_glycan_chains": len(gly_ids),
        "engine": "rosetta_2021_16_include_sugars",
        "wall_s": round(time.time() - t0, 3),
    }


def count_buns_gly_oh(
    cx: ComplexCoords,
    *,
    binder_chain: str = "B",
    binder_chains: Sequence[str] | None = None,
    target_chain: str = "A",
    glycan_chains: Sequence[str] | None = None,
    sasa_holo_cutoff: float = 5.0,
    hbond_dist_max: float = 3.2,
    hbond_angle_min_deg: float = 95.0,
    probe: float = 1.4,
) -> dict[str, Any]:
    """Count buried unsatisfied sugar -OH / NAc N/O atoms (`BUNS_gly_OH`).

    A sugar polar atom (`O2, O3, O4, O6, N2, O7`, excluding glycosidic-bridged oxygens covalently
    bonded to another sugar C1 `< 1.8 A`) is counted as a BUNS iff:
      1. `SASA_holo < sasa_holo_cutoff` (default `5.0 A^2`, Shrake-Rupley), AND
      2. It was buried by the binder (either `SASA_apo - SASA_holo >= 1.0 A^2` OR a binder heavy atom
         lies within `4.5 A` of it), AND
      3. It lacks ANY directional H-bond (`dist <= 3.2 A` AND heavy-atom `C_parent-X_sugar...Y_partner >= 95 deg`
         matching tetrahedral sp3 `C-O...X` crystal `1KJL` `100.0`/`114.3` deg geometry)
         to a polar `N`/`O` partner on binder, target protein, or another sugar chain.
    """
    gly_ids = (
        [c for c in glycan_chains if c in cx.glycan_chains]
        if glycan_chains is not None
        else sorted(cx.glycan_chains.keys())
    )
    if not gly_ids:
        return {
            "n_buns_gly_oh": 0,
            "n_buried_polar_gly": 0,
            "n_satisfied_buried_polar_gly": 0,
            "buns_details": [],
        }

    # Build combined atom arrays for holo (A + B... + sugars) and apo (A + sugars) SASA
    g_xyz_list: list[np.ndarray] = []
    g_rad_list: list[np.ndarray] = []
    g_meta: list[tuple[str, str, str, int, np.ndarray]] = []  # (cid, ccd, aname, local_idx, xyz)
    g_chain_offsets: dict[str, tuple[int, int]] = {}
    cur = 0
    for cid in gly_ids:
        ch = cx.glycan_chains[cid]
        if len(ch.xyz) == 0:
            continue
        g_xyz_list.append(ch.xyz)
        g_rad_list.append(np.asarray([VDW.get(e.upper(), 1.70) for e in ch.elements], dtype=np.float64))
        ccd = ch.resnames[0] if ch.resnames else "SUG"
        for i in range(len(ch.xyz)):
            g_meta.append((cid, ccd, ch.atom_names[i].strip().upper(), i, ch.xyz[i]))
        g_chain_offsets[cid] = (cur, cur + len(ch.xyz))
        cur += len(ch.xyz)
    if not g_xyz_list:
        return {"n_buns_gly_oh": 0, "n_buried_polar_gly": 0, "n_satisfied_buried_polar_gly": 0, "buns_details": []}

    g_xyz = np.vstack(g_xyz_list)
    g_rad = np.concatenate(g_rad_list)
    n_g = len(g_xyz)

    t_ch = cx.all_chains.get(target_chain)
    b_chain_ids = tuple(binder_chains) if binder_chains is not None else (binder_chain,)
    b_chs = [cx.all_chains.get(cid) for cid in b_chain_ids if cx.all_chains.get(cid) is not None and len(cx.all_chains[cid].xyz) > 0]
    t_xyz = t_ch.xyz if (t_ch is not None and len(t_ch.xyz) > 0) else np.zeros((0, 3), dtype=np.float64)
    t_rad = np.asarray([VDW.get(e.upper(), 1.70) for e in t_ch.elements], dtype=np.float64) if len(t_xyz) else np.zeros((0,), dtype=np.float64)
    b_xyz = np.vstack([ch.xyz for ch in b_chs]) if b_chs else np.zeros((0, 3), dtype=np.float64)
    b_rad = (
        np.concatenate([np.asarray([VDW.get(e.upper(), 1.70) for e in ch.elements], dtype=np.float64) for ch in b_chs])
        if b_chs
        else np.zeros((0,), dtype=np.float64)
    )

    apo_xyz = np.vstack([g_xyz, t_xyz]) if len(t_xyz) else g_xyz
    apo_rad = np.concatenate([g_rad, t_rad]) if len(t_xyz) else g_rad
    sasa_apo = atom_sasa(apo_xyz, apo_rad, probe=probe)[:n_g]

    holo_parts_xyz = [g_xyz] + ([t_xyz] if len(t_xyz) else []) + ([b_xyz] if len(b_xyz) else [])
    holo_parts_rad = [g_rad] + ([t_rad] if len(t_rad) else []) + ([b_rad] if len(b_rad) else [])
    sasa_holo = atom_sasa(np.vstack(holo_parts_xyz), np.concatenate(holo_parts_rad), probe=probe)[:n_g]

    # Collect all protein polar N/O partner coordinates (binder chains + target)
    prot_polar_parts: list[np.ndarray] = []
    for ch in (*b_chs, t_ch):
        if ch is None or len(ch.xyz) == 0:
            continue
        pmask = np.asarray([e.upper() in ("N", "O") for e in ch.elements], dtype=bool)
        if np.any(pmask):
            prot_polar_parts.append(ch.xyz[pmask])
    prot_polar_xyz = np.vstack(prot_polar_parts) if prot_polar_parts else np.zeros((0, 3), dtype=np.float64)

    # Identify all sugar C1 coordinates to skip glycosidic-linked bridge oxygens (< 1.8 A to another sugar's C1)
    other_c1_by_chain: dict[str, list[np.ndarray]] = {}
    for cid, _ccd, aname, _li, pt in g_meta:
        if aname == "C1":
            other_c1_by_chain.setdefault(cid, []).append(pt)

    n_buried = 0
    n_buns = 0
    buns_details: list[dict[str, Any]] = []
    cos_min = math.cos(math.radians(float(hbond_angle_min_deg)))

    for g_idx, (cid, ccd, aname, local_i, pt) in enumerate(g_meta):
        if aname not in SUGAR_POLAR_HBOND_ATOMS:
            continue
        # Skip glycosidic-bridged oxygens covalently attached to another sugar's C1 (< 1.8 A)
        is_glyco_bridge = False
        for o_cid, c1_pts in other_c1_by_chain.items():
            if o_cid == cid:
                continue
            if any(float(np.linalg.norm(pt - c1p)) < 1.8 for c1p in c1_pts):
                is_glyco_bridge = True
                break
        if is_glyco_bridge:
            continue

        sh = float(sasa_holo[g_idx])
        sa = float(sasa_apo[g_idx])
        if sh >= float(sasa_holo_cutoff):
            continue

        # Must be buried by binder (lost >= 1.0 A^2 SASA upon docking OR within 4.5 A of binder)
        near_binder = len(b_xyz) > 0 and bool(np.any(np.sum((b_xyz - pt[None, :]) ** 2, axis=-1) <= 4.5 ** 2))
        if (sa - sh) < 1.0 and not near_binder:
            continue

        n_buried += 1

        # Find parent carbon on same sugar chain (< 1.75 A) for directional angle C_parent-O_sugar...Y_partner
        ch = cx.glycan_chains[cid]
        parent_c: np.ndarray | None = None
        best_cd = 1.75
        for j in range(len(ch.xyz)):
            if j == local_i or ch.elements[j].upper() != "C":
                continue
            d_c = float(np.linalg.norm(ch.xyz[j] - pt))
            if d_c < best_cd:
                best_cd = d_c
                parent_c = ch.xyz[j]

        # Collect candidate polar partners: all protein N/O + polar N/O on OTHER sugar chains
        partner_pts: list[np.ndarray] = []
        if len(prot_polar_xyz) > 0:
            d_p = np.linalg.norm(prot_polar_xyz - pt[None, :], axis=-1)
            for k in np.where((d_p > 1.8) & (d_p <= float(hbond_dist_max)))[0]:
                partner_pts.append(prot_polar_xyz[k])
        for o_idx, (o_cid, _occd, _oan, _oli, opt) in enumerate(g_meta):
            if o_cid == cid:
                continue
            if cx.glycan_chains[o_cid].elements[_oli].upper() not in ("N", "O"):
                continue
            d_o = float(np.linalg.norm(opt - pt))
            if 1.8 < d_o <= float(hbond_dist_max):
                partner_pts.append(opt)

        satisfied = False
        for y_pt in partner_pts:
            if parent_c is None:
                satisfied = True
                break
            v1 = parent_c - pt
            v2 = y_pt - pt
            denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
            if denom < 1e-9:
                continue
            cos_ang = float(np.dot(v1, v2)) / denom
            # angle >= hbond_angle_min_deg (default 95 deg, sp3 C-O...X) <=> cos(angle) <= cos(hbond_angle_min_deg)
            if cos_ang <= cos_min:
                satisfied = True
                break

        if not satisfied:
            n_buns += 1
            buns_details.append(
                {"chain": cid, "ccd": ccd, "atom": aname, "sasa_holo": round(sh, 2), "sasa_apo": round(sa, 2)}
            )

    return {
        "n_buns_gly_oh": int(n_buns),
        "n_buried_polar_gly": int(n_buried),
        "n_satisfied_buried_polar_gly": int(n_buried - n_buns),
        "buns_details": buns_details,
    }


_SIDECHAIN_POLAR_ROLES: dict[tuple[str, str], tuple[bool, bool]] = {
    # (is_donor, is_acceptor)
    ("SER", "OG"): (True, True),
    ("THR", "OG1"): (True, True),
    ("TYR", "OH"): (True, True),
    ("HIS", "ND1"): (True, True),
    ("HIS", "NE2"): (True, True),
    ("HID", "ND1"): (True, False),
    ("HID", "NE2"): (False, True),
    ("HIE", "ND1"): (False, True),
    ("HIE", "NE2"): (True, False),
    ("HIP", "ND1"): (True, False),
    ("HIP", "NE2"): (True, False),
    ("ASN", "ND2"): (True, False),
    ("ASN", "OD1"): (False, True),
    ("GLN", "NE2"): (True, False),
    ("GLN", "OE1"): (False, True),
    ("ASP", "OD1"): (False, True),
    ("ASP", "OD2"): (False, True),
    ("GLU", "OE1"): (False, True),
    ("GLU", "OE2"): (False, True),
    ("LYS", "NZ"): (True, False),
    ("ARG", "NE"): (True, False),
    ("ARG", "NH1"): (True, False),
    ("ARG", "NH2"): (True, False),
    ("TRP", "NE1"): (True, False),
}
_GLYCAN_ACCEPTOR_ONLY_ATOMS: frozenset[str] = frozenset({"O5", "O1", "O7", "O1A", "O1B", "O7N"})


def _subset_atom_sasa(
    xyz: np.ndarray,
    radii: np.ndarray,
    query_indices: Sequence[int],
    *,
    probe: float = 1.4,
) -> np.ndarray:
    """Exact bit-for-bit subset Shrake-Rupley SASA matching `atom_sasa` in < 10 ms."""
    q_idx = np.asarray(query_indices, dtype=np.int64)
    if len(q_idx) == 0 or len(xyz) == 0:
        return np.zeros((0,), dtype=np.float64)
    r_all = np.asarray(radii, dtype=np.float64) + float(probe)
    out = np.zeros((len(q_idx),), dtype=np.float64)
    all_idx = np.arange(len(xyz))
    for k, qi in enumerate(q_idx):
        d2 = np.sum((xyz - xyz[qi][None, :]) ** 2, axis=-1)
        nb = np.where((d2 < (r_all[qi] + r_all) ** 2) & (all_idx != qi))[0]
        surf = xyz[qi] + r_all[qi] * _POINTS
        if len(nb):
            dist2 = np.sum((surf[:, None, :] - xyz[nb][None, :, :]) ** 2, axis=-1)
            free = (dist2 >= (r_all[nb] ** 2)[None, :]).all(axis=1)
            frac = float(np.mean(free))
        else:
            frac = 1.0
        out[k] = 4.0 * math.pi * (r_all[qi] ** 2) * frac
    return out


def _polar_atom_role(
    resname: str,
    atom_name: str,
    element: str,
    *,
    is_glycan: bool = False,
    is_glyco_bridge: bool = False,
) -> tuple[bool, bool]:
    """Return `(is_donor, is_acceptor)` for heavy `N`/`O` atoms (backbone, sidechain, or glycan)."""
    el = element.strip().upper()
    an = atom_name.strip().upper()
    rn = resname.strip().upper()
    if el not in ("N", "O"):
        return (False, False)
    if is_glycan:
        if el == "N":
            return (True, False)
        if is_glyco_bridge or an in _GLYCAN_ACCEPTOR_ONLY_ATOMS:
            return (False, True)
        return (True, True)
    if an == "N":
        return (False, False) if rn == "PRO" else (True, False)
    if an in ("O", "OXT"):
        return (False, True)
    if (rn, an) in _SIDECHAIN_POLAR_ROLES:
        return _SIDECHAIN_POLAR_ROLES[(rn, an)]
    return (True, True)


def count_buns_prot_pocket(
    cx: ComplexCoords,
    *,
    binder_chain: str = "B",
    target_chain: str = "A",
    glycan_chains: Sequence[str] | None = None,
    pocket_cutoff_A: float = 5.0,
    sasa_holo_cutoff: float = 5.0,
    hbond_dist_max: float = 3.2,
    hbond_angle_min_deg: float = 120.0,
    probe: float = 1.4,
) -> dict[str, Any]:
    """Count buried unsatisfied binder pocket polar heavy atoms (`N`/`O` bb + sc) `<= 5 A` from glycans.

    Pure-Python/NumPy (< 15 ms, zero Rosetta dependency):
      1. Select binder `N`/`O` atoms (backbone + sidechain) within `pocket_cutoff_A` (5.0 A) of glycan atoms.
      2. Compute holo Shrake-Rupley SASA via the exact `_POINTS`/`VDW` geometry used by `count_buns_gly_oh`.
      3. Atoms with `SASA_holo < sasa_holo_cutoff` (`5.0 A^2`) must have >= 1 valid H-bond partner
         (`1.85 < dist <= 3.2 A`, compatible donor/acceptor chemistry, not 1-3 bonded, and parent angle `>= 120 deg`).
    """
    zero: dict[str, Any] = {
        "n_buns_prot_pocket": 0,
        "n_buried_polar_prot_pocket": 0,
        "n_satisfied_buried_polar_prot_pocket": 0,
        "n_pocket_polar_atoms": 0,
        "buns_details": [],
    }
    b_ch = cx.all_chains.get(binder_chain, cx.binder)
    gly_ids = (
        [c for c in glycan_chains if c in cx.glycan_chains]
        if glycan_chains is not None
        else sorted(cx.glycan_chains.keys())
    )
    if b_ch is None or len(b_ch.xyz) == 0 or not gly_ids:
        return zero
    g_parts = [cx.glycan_chains[c].xyz for c in gly_ids if len(cx.glycan_chains[c].xyz) > 0]
    if not g_parts:
        return zero
    g_xyz = np.vstack(g_parts)

    # Identify binder polar N/O atoms within pocket_cutoff_A of glycans
    d_bg = np.min(np.linalg.norm(b_ch.xyz[:, None, :] - g_xyz[None, :, :], axis=-1), axis=1)
    cand_local: list[tuple[int, str, int, str, str, bool, bool, float]] = []
    for li in range(len(b_ch.xyz)):
        el = b_ch.elements[li].upper()
        if el not in ("N", "O") or float(d_bg[li]) > float(pocket_cutoff_A):
            continue
        r_idx = int(b_ch.atom_res[li])
        rn = b_ch.resnames[r_idx].upper()
        rid = int(b_ch.resids[r_idx])
        an = b_ch.atom_names[li].strip().upper()
        is_d, is_a = _polar_atom_role(rn, an, el, is_glycan=False)
        if not (is_d or is_a):
            continue
        cand_local.append((li, rn, rid, an, el, is_d, is_a, float(d_bg[li])))

    if not cand_local:
        return zero

    # Build combined holo coordinates & track covalent bond topology on binder chain
    holo_xyz_parts: list[np.ndarray] = []
    holo_rad_parts: list[np.ndarray] = []
    b_offset = 0
    seen_binder = False
    for cid, ch in cx.all_chains.items():
        if len(ch.xyz) == 0:
            continue
        if cid == binder_chain:
            b_offset = sum(len(p) for p in holo_xyz_parts)
            seen_binder = True
        holo_xyz_parts.append(ch.xyz)
        holo_rad_parts.append(np.asarray([VDW.get(e.upper(), 1.70) for e in ch.elements], dtype=np.float64))
    if not seen_binder:
        b_offset = sum(len(p) for p in holo_xyz_parts)
        holo_xyz_parts.append(b_ch.xyz)
        holo_rad_parts.append(np.asarray([VDW.get(e.upper(), 1.70) for e in b_ch.elements], dtype=np.float64))

    holo_xyz = np.vstack(holo_xyz_parts)
    holo_rad = np.concatenate(holo_rad_parts)
    cand_holo_idx = [b_offset + rec[0] for rec in cand_local]
    sasa_vals = _subset_atom_sasa(holo_xyz, holo_rad, cand_holo_idx, probe=probe)

    # Glycan C1 coords & target ASN ND2 coords to detect glycosidic-bridged sugar oxygens
    gly_c1_by_chain: dict[str, np.ndarray] = {}
    for gcid in gly_ids:
        gch = cx.glycan_chains[gcid]
        c1_pts = [gch.xyz[k] for k in range(len(gch.xyz)) if gch.atom_names[k].strip().upper() == "C1"]
        if c1_pts:
            gly_c1_by_chain[gcid] = np.asarray(c1_pts, dtype=np.float64)

    # Collect all polar partner coordinates + roles + chain origin
    partner_xyz_list: list[np.ndarray] = []
    partner_roles: list[tuple[bool, bool, str, int]] = []  # (is_donor, is_acceptor, chain_id, local_idx)
    gly_set = set(cx.glycan_chains.keys())
    for cid, ch in cx.all_chains.items():
        if len(ch.xyz) == 0:
            continue
        is_gly = cid in gly_set
        for j in range(len(ch.xyz)):
            el = ch.elements[j].upper()
            if el not in ("N", "O"):
                continue
            rn = ch.resnames[int(ch.atom_res[j])].upper()
            an = ch.atom_names[j].strip().upper()
            is_bridge = False
            if is_gly and el == "O":
                for ocid, oc1 in gly_c1_by_chain.items():
                    if ocid != cid and bool(np.any(np.linalg.norm(oc1 - ch.xyz[j][None, :], axis=-1) < 1.8)):
                        is_bridge = True
                        break
            pd, pa = _polar_atom_role(rn, an, el, is_glycan=is_gly, is_glyco_bridge=is_bridge)
            if not (pd or pa):
                continue
            partner_xyz_list.append(ch.xyz[j])
            partner_roles.append((pd, pa, cid, j))

    partner_xyz = np.vstack(partner_xyz_list) if partner_xyz_list else np.zeros((0, 3), dtype=np.float64)

    # Precompute heavy-atom covalent adjacency on binder chain (< 1.85 A) for parent vector & 1-3 exclusion
    b_dmat = np.linalg.norm(b_ch.xyz[:, None, :] - b_ch.xyz[None, :, :], axis=-1)
    b_heavy = np.asarray([e.upper() not in ("H", "D") for e in b_ch.elements], dtype=bool)
    b_adj = (b_dmat > 0.4) & (b_dmat < 1.85) & b_heavy[None, :]

    cos_min = math.cos(math.radians(float(hbond_angle_min_deg)))
    n_buried = 0
    n_buns = 0
    buns_details: list[dict[str, Any]] = []

    for c_k, (li, rn, rid, an, _el, is_d, is_a, dg) in enumerate(cand_local):
        sh = float(sasa_vals[c_k])
        if sh >= float(sasa_holo_cutoff):
            continue
        n_buried += 1
        pt = b_ch.xyz[li]

        cov_idx = np.where(b_adj[li])[0]
        excluded_b_idx: set[int] = {li}
        for c_i in cov_idx:
            excluded_b_idx.add(int(c_i))
            for cc_i in np.where(b_adj[c_i])[0]:
                excluded_b_idx.add(int(cc_i))  # exclude 1-3 bonded intra-chain neighbors

        u_back: np.ndarray | None = None
        if len(cov_idx) == 1:
            v = b_ch.xyz[cov_idx[0]] - pt
            nv = float(np.linalg.norm(v))
            if nv > 1e-9:
                u_back = v / nv
        elif len(cov_idx) >= 2:
            vecs = []
            for c_i in cov_idx:
                v = b_ch.xyz[c_i] - pt
                nv = float(np.linalg.norm(v))
                if nv > 1e-9:
                    vecs.append(v / nv)
            if vecs:
                v_avg = np.mean(vecs, axis=0)
                nva = float(np.linalg.norm(v_avg))
                if nva > 1e-9:
                    u_back = v_avg / nva

        satisfied = False
        if len(partner_xyz) > 0:
            d_all = np.linalg.norm(partner_xyz - pt[None, :], axis=-1)
            for p_i in np.where((d_all > 1.85) & (d_all <= float(hbond_dist_max)))[0]:
                pd, pa, pcid, pj = partner_roles[int(p_i)]
                if pcid == binder_chain and pj in excluded_b_idx:
                    continue
                if not ((is_d and pa) or (is_a and pd)):
                    continue
                if u_back is None:
                    satisfied = True
                    break
                v2 = (partner_xyz[int(p_i)] - pt) / float(d_all[int(p_i)])
                if float(np.dot(u_back, v2)) <= cos_min:
                    satisfied = True
                    break

        if not satisfied:
            n_buns += 1
            buns_details.append(
                {
                    "resid": rid,
                    "resname": rn,
                    "atom": an,
                    "sasa_holo": round(sh, 2),
                    "min_gly_dist_A": round(dg, 2),
                }
            )

    return {
        "n_buns_prot_pocket": int(n_buns),
        "n_buried_polar_prot_pocket": int(n_buried),
        "n_satisfied_buried_polar_prot_pocket": int(n_buried - n_buns),
        "n_pocket_polar_atoms": int(len(cand_local)),
        "buns_details": buns_details,
    }


def compute_binder_target_bsa(
    cx: ComplexCoords,
    *,
    target_chain: str = "A",
    binder_chain: str = "B",
    probe: float = 1.4,
) -> float:
    """Compute buried surface area (A^2) strictly between binder protein and target protein (excluding glycans)."""
    t_ch = cx.all_chains.get(target_chain)
    b_ch = cx.all_chains.get(binder_chain)
    if t_ch is None or b_ch is None or len(t_ch.xyz) == 0 or len(b_ch.xyz) == 0:
        return 0.0
    t_rad = np.asarray([VDW.get(e.upper(), 1.70) for e in t_ch.elements], dtype=np.float64)
    b_rad = np.asarray([VDW.get(e.upper(), 1.70) for e in b_ch.elements], dtype=np.float64)
    sa = float(atom_sasa(t_ch.xyz, t_rad, probe=probe).sum())
    sb = float(atom_sasa(b_ch.xyz, b_rad, probe=probe).sum())
    sc = float(atom_sasa(np.vstack([t_ch.xyz, b_ch.xyz]), np.concatenate([t_rad, b_rad]), probe=probe).sum())
    return round(max(0.0, 0.5 * (sa + sb - sc)), 2)


def compute_protein_bsa_anchor_reward(
    bsa_prot_A2: float,
    *,
    bsa_min: float = 450.0,
    bsa_max: float = 850.0,
    w_bsa_anchor: float = 0.40,
) -> float:
    """Capped Sushi4 anchor BSA reward in [450, 850] A^2 (ramps up to bsa_min, flat inside band, penalizes excess > bsa_max)."""
    w = float(w_bsa_anchor)
    if w <= 0.0:
        return 0.0
    bsa = float(bsa_prot_A2)
    lo = max(1.0, float(bsa_min))
    hi = max(lo, float(bsa_max))
    if bsa <= lo:
        return w * max(0.0, bsa / lo)
    if bsa <= hi:
        return w
    # Soft excess penalty above bsa_max so protein contacts don't take over bare binding
    return w - w * min(2.0, (bsa - hi) / 400.0)
