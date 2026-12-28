#!/usr/bin/env python3
"""Pre-scoring structure relaxation helper (`tmol 0.2.0` + OpenMM AMBER+GLYCAM06j).

Routing policy:
  - Protein-only structures (e.g., Apo 3x homotrimers, 2x homodimers):
    uses GPU `tmol 0.2.0` FastRelax (`rfd4` env) via `af3_hall.relax.TmolRelaxer`.
  - Glycoprotein complexes (`NAG`, `BMA`, `MAN`, `GAL`, `FUC`):
    tries `tmol 0.2.0` first when enabled and verifies all heavy atoms + covalent
    glycan bonds (`<= 2.0 A`); if `tmol` drops/rejects glycan CCDs or breaks any
    bond, automatically falls back to fast OpenMM `AMBER ff14SB + GLYCAM_06j-1 + OBC2`
    energy minimization (`afhall` env, `OpenCL` GPU with `CPU` fallback), preserving
    all `NLN` N-linked, glycosidic, and `CYX` disulfide bonds.
  - Always writes `*_relaxed.cif` alongside the input CIF so original AF3 outputs
    are never overwritten.
"""
from __future__ import annotations

import argparse
import json
import math
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

_THIS_FILE = Path(__file__).resolve()
GLYCO_SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else GLYCO_SCRIPTS_DIR
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(HALL_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import structure  # noqa: E402
from af3_hall.relax import RelaxError, TmolRelaxer  # noqa: E402

DEFAULT_TMOL_PYTHON = "<DATA_ROOT>/miniforge3/envs/rfd4/bin/python"
DEFAULT_OPENMM_PYTHON = "<DATA_ROOT>/miniforge3/envs/afhall/bin/python"
SUGAR_CCDS: frozenset[str] = frozenset(structure.SUGAR_CCDS)

_GLYCAM_LINK_MAP: dict[tuple[str, frozenset[str]], str] = {
    ("FUC", frozenset()): "0fA",
    ("GAL", frozenset()): "0LB",
    ("GAL", frozenset({"O2"})): "2LB",
    ("GAL", frozenset({"O3"})): "3LB",
    ("GAL", frozenset({"O4"})): "4LB",
    ("GAL", frozenset({"O6"})): "6LB",
    ("BMA", frozenset({"O3", "O6"})): "VMB",
    ("BMA", frozenset({"O3"})): "3MB",
    ("BMA", frozenset({"O6"})): "6MB",
    ("BMA", frozenset()): "0MB",
    ("NAG", frozenset({"O4", "O6"})): "UYB",
    ("NAG", frozenset({"O3", "O4"})): "VYB",
    ("NAG", frozenset({"O3"})): "3YB",
    ("NAG", frozenset({"O4"})): "4YB",
    ("NAG", frozenset({"O6"})): "6YB",
    ("NAG", frozenset()): "0YB",
    ("MAN", frozenset({"O2"})): "2MA",
    ("MAN", frozenset({"O3"})): "3MA",
    ("MAN", frozenset({"O4"})): "4MA",
    ("MAN", frozenset({"O6"})): "6MA",
    ("MAN", frozenset({"O2", "O4"})): "YMA",
    ("MAN", frozenset({"O2", "O6"})): "XMA",
    ("MAN", frozenset({"O3", "O6"})): "VMA",
    ("MAN", frozenset()): "0MA",
}
_GLYCAM_NAG_RENAME: dict[str, str] = {"C7": "C2N", "O7": "O2N", "C8": "CME"}
_GLYCAM_TO_CCD_ATOM: dict[str, str] = {v: k for k, v in _GLYCAM_NAG_RENAME.items()}


def relaxed_cif_path(in_cif: str | Path) -> Path:
    """Return sibling `*_relaxed.cif` path without overwriting `in_cif`."""
    p = Path(in_cif)
    if p.stem.endswith("_relaxed"):
        return p
    return p.with_name(f"{p.stem}_relaxed{p.suffix or '.cif'}")


def cif_has_glycans(cif_path: str | Path) -> bool:
    """Return True if any residue in `cif_path` belongs to `SUGAR_CCDS`."""
    cx = structure.load_structure(cif_path, target_chain="A", binder_chain="B", glycan_chain_ids=None)
    for ch in cx.all_chains.values():
        for rn in ch.resnames:
            if str(rn).strip().upper() in SUGAR_CCDS:
                return True
    return False


def _split_cif_row(line: str) -> list[str]:
    if "'" not in line and '"' not in line:
        return line.split()
    return shlex.split(line)


def extract_covale_pairs_from_cif(
    cif_path: str | Path,
) -> list[tuple[tuple[str, int, str], tuple[str, int, str]]]:
    """Extract covalent (`covale`) `(chain, resid, atom)` bond pairs from `_struct_conn`."""
    lines = Path(cif_path).read_text(encoding="utf-8").splitlines()
    pairs: list[tuple[tuple[str, int, str], tuple[str, int, str]]] = []
    i = 0
    while i < len(lines):
        if lines[i].strip() == "loop_":
            j = i + 1
            cols: list[str] = []
            while j < len(lines) and lines[j].strip().startswith("_"):
                cols.append(lines[j].strip())
                j += 1
            if cols and any(c.startswith("_struct_conn.") for c in cols):
                cidx = {c.split(".", 1)[1]: k for k, c in enumerate(cols)}
                i_type = cidx.get("conn_type_id")
                i_c1 = cidx.get("ptnr1_auth_asym_id", cidx.get("ptnr1_label_asym_id"))
                i_r1 = cidx.get("ptnr1_auth_seq_id", cidx.get("ptnr1_label_seq_id"))
                i_a1 = cidx.get("ptnr1_label_atom_id", cidx.get("ptnr1_auth_atom_id"))
                i_c2 = cidx.get("ptnr2_auth_asym_id", cidx.get("ptnr2_label_asym_id"))
                i_r2 = cidx.get("ptnr2_auth_seq_id", cidx.get("ptnr2_label_seq_id"))
                i_a2 = cidx.get("ptnr2_label_atom_id", cidx.get("ptnr2_auth_atom_id"))
                while j < len(lines):
                    raw = lines[j].strip()
                    if not raw or raw.startswith(("#", "loop_", "_")) or raw.startswith("data_"):
                        break
                    toks = _split_cif_row(raw)
                    j += 1
                    if len(toks) < len(cols):
                        continue
                    ctype = toks[i_type].strip().lower() if i_type is not None else "covale"
                    if ctype != "covale":
                        continue
                    if None in (i_c1, i_r1, i_a1, i_c2, i_r2, i_a2):
                        continue
                    r1_s, r2_s = toks[i_r1], toks[i_r2]
                    r1 = int(r1_s) if r1_s not in (".", "?") else 1
                    r2 = int(r2_s) if r2_s not in (".", "?") else 1
                    pairs.append(
                        (
                            (toks[i_c1], r1, toks[i_a1].strip().upper()),
                            (toks[i_c2], r2, toks[i_a2].strip().upper()),
                        )
                    )
                break
            i = j
            continue
        i += 1
    return pairs


def _resolve_bond_pairs(
    cif_path: Path,
    af3_json: Path | Mapping[str, Any] | None = None,
) -> list[tuple[tuple[str, int, str], tuple[str, int, str]]]:
    if af3_json is not None:
        payload = (
            json.loads(Path(af3_json).read_text(encoding="utf-8"))
            if isinstance(af3_json, (str, Path))
            else dict(af3_json)
        )
        out: list[tuple[tuple[str, int, str], tuple[str, int, str]]] = []
        for pair in payload.get("bondedAtomPairs") or []:
            if len(pair) != 2:
                continue
            p_c, p_r, p_a = str(pair[0][0]), int(pair[0][1]), str(pair[0][2]).strip().upper()
            c_c, c_r, c_a = str(pair[1][0]), int(pair[1][1]), str(pair[1][2]).strip().upper()
            out.append(((p_c, p_r, p_a), (c_c, c_r, c_a)))
        if out:
            return out
    return extract_covale_pairs_from_cif(cif_path)


def _ca_rmsd_cx(cx0: structure.ComplexCoords, cx1: structure.ComplexCoords) -> float:
    pts0: list[np.ndarray] = []
    pts1: list[np.ndarray] = []
    for cid in sorted(cx0.all_chains):
        c0 = cx0.all_chains[cid]
        c1 = cx1.all_chains.get(cid)
        if c1 is None or c0.n_res == 0 or not all(rn in structure.STANDARD_AA3 for rn in c0.resnames):
            continue
        for ri in range(min(c0.n_res, c1.n_res)):
            p0 = c0._atom_coord(ri, "CA")
            p1 = c1._atom_coord(ri, "CA")
            if p0 is not None and p1 is not None:
                pts0.append(p0)
                pts1.append(p1)
    if len(pts0) < 3:
        return 0.0
    a0 = np.asarray(pts0, dtype=np.float64)
    a1 = np.asarray(pts1, dtype=np.float64)
    m0, m1 = a0.mean(axis=0), a1.mean(axis=0)
    u, _, vt = np.linalg.svd((a1 - m1).T @ (a0 - m0))
    d = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    aligned = (a1 - m1) @ (u @ d @ vt)
    return float(np.sqrt(np.mean(np.sum((aligned - (a0 - m0)) ** 2, axis=1))))


def _check_glycan_bonds_cx(
    cx: structure.ComplexCoords,
    bond_pairs: Sequence[tuple[tuple[str, int, str], tuple[str, int, str]]],
    *,
    max_bond_len_A: float = 2.0,
) -> dict[str, Any]:
    def _find(cid: str, rid: int, aname: str) -> np.ndarray | None:
        ch = cx.all_chains.get(cid)
        if ch is None or len(ch.xyz) == 0:
            return None
        for idx, (ri, an) in enumerate(zip(ch.atom_res, ch.atom_names)):
            if int(ch.resids[int(ri)]) == rid and str(an).strip().upper() == aname:
                return ch.xyz[idx]
        if ch.n_res == 1:
            for idx, an in enumerate(ch.atom_names):
                if str(an).strip().upper() == aname:
                    return ch.xyz[idx]
        return None

    broken: list[dict[str, Any]] = []
    max_len = 0.0
    for (c1, r1, a1), (c2, r2, a2) in bond_pairs:
        p1, p2 = _find(c1, r1, a1), _find(c2, r2, a2)
        if p1 is None or p2 is None:
            broken.append({"pair": f"{c1}:{r1}:{a1}-{c2}:{r2}:{a2}", "reason": "missing_atom"})
            continue
        dist = float(np.linalg.norm(p1 - p2))
        max_len = max(max_len, dist)
        if dist > float(max_bond_len_A):
            broken.append({"pair": f"{c1}:{r1}:{a1}-{c2}:{r2}:{a2}", "dist_A": round(dist, 3)})
    return {
        "n_bonds_checked": len(bond_pairs),
        "n_broken_glycan_bonds": len(broken),
        "max_bond_len_A": round(max_len, 4),
        "broken_bonds": broken,
    }


def verify_relaxed_glycan_cif(
    out_cif: Path,
    *,
    in_cif: Path,
    af3_json: Path | Mapping[str, Any] | None = None,
    max_bond_len_A: float = 2.0,
    max_ca_rmsd_A: float = 3.0,
) -> tuple[bool, dict[str, Any]]:
    """Verify relaxed CIF kept all chains/heavy atoms, CA geometry, and covalent glycan bonds."""
    if not out_cif.exists():
        return False, {"reason": "missing_out_cif"}
    cx0 = structure.load_structure(in_cif, target_chain="A", binder_chain="B", glycan_chain_ids=None)
    cx1 = structure.load_structure(out_cif, target_chain="A", binder_chain="B", glycan_chain_ids=None)
    if sorted(cx0.all_chains.keys()) != sorted(cx1.all_chains.keys()):
        return False, {"reason": "chain_mismatch"}
    n0 = sum(len(ch.xyz) for ch in cx0.all_chains.values())
    n1 = sum(len(ch.xyz) for ch in cx1.all_chains.values())
    if n1 < int(0.98 * n0):
        return False, {"reason": f"dropped_atoms:{n1}/{n0}"}
    pairs = _resolve_bond_pairs(in_cif, af3_json=af3_json)
    cov = _check_glycan_bonds_cx(cx1, pairs, max_bond_len_A=max_bond_len_A)
    if cov["n_broken_glycan_bonds"] > 0:
        return False, {"reason": "broken_glycan_bonds", **cov}
    ca_rmsd = _ca_rmsd_cx(cx0, cx1)
    if not math.isfinite(ca_rmsd) or ca_rmsd > float(max_ca_rmsd_A):
        return False, {"reason": f"ca_rmsd_exceeded:{ca_rmsd:.3f}"}
    return True, {**cov, "ca_rmsd": round(ca_rmsd, 4), "n_atoms": n1}


def patch_cif_coords(
    in_cif: Path,
    out_cif: Path,
    coord_map: Mapping[tuple[str, int, str], tuple[float, float, float]],
) -> tuple[int, int]:
    """Patch `Cartn_x/y/z` in `_atom_site` of `in_cif` using `coord_map` and write `out_cif`."""
    lines = in_cif.read_text(encoding="utf-8").splitlines()
    out_lines: list[str] = []
    n_heavy = 0
    n_mapped = 0
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.strip() == "loop_":
            j = i + 1
            headers: list[str] = []
            while j < len(lines) and lines[j].strip().startswith("_"):
                headers.append(lines[j].strip())
                j += 1
            if headers and all(h.startswith("_atom_site.") for h in headers):
                out_lines.append(ln)
                out_lines.extend(lines[i + 1 : j])
                col = {h.split(".", 1)[1]: k for k, h in enumerate(headers)}
                i_atom = col.get("label_atom_id", col.get("auth_atom_id"))
                i_asym = col.get("auth_asym_id", col.get("label_asym_id"))
                i_seq = col.get("auth_seq_id", col.get("label_seq_id"))
                i_sym = col.get("type_symbol")
                i_x, i_y, i_z = col["Cartn_x"], col["Cartn_y"], col["Cartn_z"]
                while j < len(lines):
                    raw = lines[j]
                    s = raw.strip()
                    if not s or s.startswith("#"):
                        out_lines.append(raw)
                        j += 1
                        continue
                    if s == "loop_" or s.startswith("_") or s.startswith("data_"):
                        break
                    toks = _split_cif_row(s)
                    if len(toks) >= len(headers) and i_atom is not None and i_asym is not None:
                        an = toks[i_atom].strip().upper()
                        el = toks[i_sym].strip().upper() if i_sym is not None else an[:1]
                        if el not in ("H", "D"):
                            n_heavy += 1
                            cid = toks[i_asym].strip()
                            seq_tok = toks[i_seq].strip() if i_seq is not None else "1"
                            rid = int(seq_tok) if seq_tok not in (".", "?") else 1
                            xyz = coord_map.get((cid, rid, an))
                            if xyz is not None:
                                toks[i_x] = f"{xyz[0]:.3f}"
                                toks[i_y] = f"{xyz[1]:.3f}"
                                toks[i_z] = f"{xyz[2]:.3f}"
                                n_mapped += 1
                    out_lines.append(" ".join(toks))
                    j += 1
                i = j
                continue
        out_lines.append(ln)
        i += 1
    if n_heavy == 0 or n_mapped < int(0.95 * n_heavy):
        raise ValueError(f"OpenMM mapped only {n_mapped}/{n_heavy} heavy atoms back into {in_cif}")
    out_cif.parent.mkdir(parents=True, exist_ok=True)
    out_cif.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return n_mapped, n_heavy


def _fmt_pdb_atom(
    rec: str,
    serial: int,
    aname: str,
    rname: str,
    chain_id: str,
    resid: int,
    x: float,
    y: float,
    z: float,
    el: str,
) -> str:
    afmt = f" {aname:<3s}" if len(aname) < 4 else aname[:4]
    return (
        f"{rec:<6s}{serial:5d} {afmt} {rname:>3s} {chain_id:1s}{resid:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {el:>2s}\n"
    )


def _build_glycam_pdb_from_cif(
    in_cif: Path,
    out_pdb: Path,
    *,
    af3_json: Path | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert any multi-chain AF3 glycoprotein CIF into an OpenMM GLYCAM-06j-1 PDB."""
    cx = structure.load_structure(in_cif, target_chain="A", binder_chain="B", glycan_chain_ids=None)
    bond_pairs = _resolve_bond_pairs(in_cif, af3_json=af3_json)

    sugar_chains: dict[str, structure.ChainAtoms] = {
        cid: ch
        for cid, ch in cx.all_chains.items()
        if ch.n_res > 0 and all(rn.strip().upper() in SUGAR_CCDS for rn in ch.resnames)
    }
    prot_chains: dict[str, structure.ChainAtoms] = {
        cid: ch for cid, ch in cx.all_chains.items() if cid not in sugar_chains and ch.n_res > 0
    }

    child_ox: dict[str, set[str]] = {cid: set() for cid in sugar_chains}
    gly_edges: list[tuple[str, int, str, str, int, str]] = []
    nln_sites: set[tuple[str, int]] = set()
    for (p_c, p_r, p_a), (c_c, c_r, c_a) in bond_pairs:
        if p_c in prot_chains and c_c in sugar_chains:
            nln_sites.add((p_c, p_r))
            gly_edges.append((p_c, p_r, p_a, c_c, int(sugar_chains[c_c].resids[0]), c_a))
        elif p_c in sugar_chains and c_c in sugar_chains:
            child_ox[p_c].add(p_a)
            gly_edges.append(
                (p_c, int(sugar_chains[p_c].resids[0]), p_a, c_c, int(sugar_chains[c_c].resids[0]), c_a)
            )

    disulfides: list[tuple[str, int, int, float]] = []
    for cid in sorted(prot_chains):
        ch_obj = prot_chains[cid]
        cys_sg = [
            (int(rid), pt)
            for r_idx, (rn, rid) in enumerate(zip(ch_obj.resnames, ch_obj.resids))
            if rn.strip().upper() == "CYS" and (pt := ch_obj._atom_coord(r_idx, "SG")) is not None
        ]
        for i in range(len(cys_sg)):
            for j in range(i + 1, len(cys_sg)):
                d = float(np.linalg.norm(cys_sg[i][1] - cys_sg[j][1]))
                if d <= 2.5:
                    disulfides.append((cid, cys_sg[i][0], cys_sg[j][0], round(d, 2)))

    lines: list[str] = []
    for idx_ss, (scid, r1, r2, d_a) in enumerate(disulfides, start=1):
        lines.append(
            f"SSBOND {idx_ss:3d} CYS {scid:1s} {r1:4d}    CYS {scid:1s} {r2:4d}                          1555   1555 {d_a:5.2f}\n"
        )

    serial = 0
    atom_serial_map: dict[tuple[str, int, str], int] = {}
    for cid in sorted(prot_chains):
        ch_obj = prot_chains[cid]
        for r_idx, (rn, rid) in enumerate(zip(ch_obj.resnames, ch_obj.resids)):
            rn_u = rn.strip().upper()
            out_rn = "NLN" if (cid, int(rid)) in nln_sites else rn_u
            for ai in ch_obj._res_atom_indices[r_idx]:
                an = ch_obj.atom_names[ai].strip().upper()
                el = ch_obj.elements[ai].strip().upper() or an[0]
                if el in ("H", "D") or an.startswith("H"):
                    continue
                serial += 1
                xyz = ch_obj.xyz[ai]
                lines.append(_fmt_pdb_atom("ATOM", serial, an, out_rn, cid, int(rid), xyz[0], xyz[1], xyz[2], el))
                atom_serial_map[(cid, int(rid), an)] = serial
        lines.append("TER\n")

    for gcid in sorted(sugar_chains):
        gch = sugar_chains[gcid]
        ccd = gch.resnames[0].strip().upper()
        key = (ccd, frozenset(child_ox.get(gcid, set())))
        if key not in _GLYCAM_LINK_MAP:
            raise ValueError(f"Unsupported GLYCAM sugar linkage {key!r} on chain {gcid} in {in_cif}")
        gly_rn = _GLYCAM_LINK_MAP[key]
        rid = int(gch.resids[0])
        for ai in gch._res_atom_indices[0]:
            raw_an = gch.atom_names[ai].strip().upper()
            el = gch.elements[ai].strip().upper() or raw_an[0]
            if el in ("H", "D") or raw_an.startswith("H") or raw_an == "O1":
                continue
            an = _GLYCAM_NAG_RENAME.get(raw_an, raw_an) if ccd == "NAG" else raw_an
            serial += 1
            xyz = gch.xyz[ai]
            lines.append(_fmt_pdb_atom("HETATM", serial, an, gly_rn, gcid, rid, xyz[0], xyz[1], xyz[2], el))
            atom_serial_map[(gcid, rid, an)] = serial
        lines.append("TER\n")

    glycosidic_bonds: list[dict[str, Any]] = []
    for p_c, p_r, p_a, c_c, c_r, c_a in gly_edges:
        if (p_c, p_r, p_a) in atom_serial_map and (c_c, c_r, c_a) in atom_serial_map:
            lines.append(f"CONECT{atom_serial_map[(p_c, p_r, p_a)]:5d}{atom_serial_map[(c_c, c_r, c_a)]:5d}\n")
            glycosidic_bonds.append(
                {
                    "parent": {"chain": p_c, "resid": p_r, "atom": p_a},
                    "child": {"chain": c_c, "resid": c_r, "atom": c_a},
                }
            )
    disulfide_bonds: list[dict[str, Any]] = []
    for scid, r1, r2, d_a in disulfides:
        if (scid, r1, "SG") in atom_serial_map and (scid, r2, "SG") in atom_serial_map:
            lines.append(f"CONECT{atom_serial_map[(scid, r1, 'SG')]:5d}{atom_serial_map[(scid, r2, 'SG')]:5d}\n")
            disulfide_bonds.append({"chain": scid, "resid1": r1, "resid2": r2, "sg_dist_A": d_a})
    lines.append("END\n")
    out_pdb.write_text("".join(lines), encoding="utf-8")
    return {
        "sugar_chains": set(sugar_chains),
        "glycosidic_bonds": glycosidic_bonds,
        "disulfide_bonds": disulfide_bonds,
    }


def openmm_glycam_relax_one(req: Mapping[str, Any]) -> dict[str, Any]:
    """Run OpenMM `AMBER ff14SB + GLYCAM_06j-1 + OBC2` energy minimization in `afhall` env."""
    import openmm  # type: ignore[import-not-found]
    import openmm.app as app  # type: ignore[import-not-found]
    import openmm.unit as unit  # type: ignore[import-not-found]
    from pdbfixer import PDBFixer  # type: ignore[import-not-found]

    in_cif = Path(req["in_cif"])
    out_cif = Path(req["out_cif"])
    af3_json = Path(req["af3_json"]) if req.get("af3_json") else None
    max_iters = int(req.get("max_iterations", 250))
    plat_req = str(req.get("platform", "auto"))

    t0 = time.time()
    xml_dir = Path(app.__file__).parent / "data"
    gly_h_xml = xml_dir / "glycam-hydrogens.xml"
    if gly_h_xml.exists():
        app.Modeller.loadHydrogenDefinitions(str(gly_h_xml))
    gly_tree = ET.parse(xml_dir / "amber14/GLYCAM_06j-1.xml")
    gly_bonds = {
        el.attrib["name"]: [(b.attrib["atomName1"], b.attrib["atomName2"]) for b in el.findall("Bond")]
        for el in gly_tree.findall(".//Residue")
    }

    with tempfile.TemporaryDirectory(prefix="omm_glycam_") as td:
        tmp_pdb = Path(td) / "complex_glycam.pdb"
        meta = _build_glycam_pdb_from_cif(in_cif, tmp_pdb, af3_json=af3_json)
        fixer = PDBFixer(filename=str(tmp_pdb))
        fixer.missingResidues = {}
        fixer.findMissingAtoms()
        fixer.missingAtoms = {r: a for r, a in fixer.missingAtoms.items() if r.name not in gly_bonds}
        fixer.missingTerminals = {r: a for r, a in fixer.missingTerminals.items() if r.name not in gly_bonds}
        fixer.addMissingAtoms()
        modeller = app.Modeller(fixer.topology, fixer.positions)

    ff = app.ForceField("amber14/protein.ff14SB.xml", "amber14/GLYCAM_06j-1.xml", "implicit/obc2.xml")
    existing = {(b[0].index, b[1].index) for b in modeller.topology.bonds()}
    existing |= {(j, i) for i, j in existing}

    def _add_bond(a1: Any, a2: Any) -> None:
        if a1 is not None and a2 is not None and (a1.index, a2.index) not in existing:
            modeller.topology.addBond(a1, a2)
            existing.add((a1.index, a2.index))
            existing.add((a2.index, a1.index))

    atom_lookup: dict[tuple[str, str, str], Any] = {}
    for ch in modeller.topology.chains():
        rlist = list(ch.residues())
        for idx, res in enumerate(rlist):
            amap = {a.name.strip().upper(): a for a in res.atoms()}
            for an, a in amap.items():
                atom_lookup[(ch.id, str(res.id).strip(), an)] = a
            if res.name in gly_bonds:
                for n1, n2 in gly_bonds[res.name]:
                    _add_bond(amap.get(n1.upper()), amap.get(n2.upper()))
            if res.name == "NLN":
                if idx > 0:
                    _add_bond({a.name.strip().upper(): a for a in rlist[idx - 1].atoms()}.get("C"), amap.get("N"))
                if idx + 1 < len(rlist):
                    _add_bond(amap.get("C"), {a.name.strip().upper(): a for a in rlist[idx + 1].atoms()}.get("N"))

    paired_cys: set[tuple[str, str]] = set()
    for ds in meta["disulfide_bonds"]:
        c1, c2 = (ds["chain"], str(ds["resid1"])), (ds["chain"], str(ds["resid2"]))
        a1, a2 = atom_lookup.get((c1[0], c1[1], "SG")), atom_lookup.get((c2[0], c2[1], "SG"))
        _add_bond(a1, a2)
        if a1 is not None and a2 is not None:
            paired_cys.update((c1, c2))
    for bs in meta["glycosidic_bonds"]:
        _add_bond(
            atom_lookup.get((bs["parent"]["chain"], str(bs["parent"]["resid"]), bs["parent"]["atom"])),
            atom_lookup.get((bs["child"]["chain"], str(bs["child"]["resid"]), bs["child"]["atom"])),
        )

    modeller.addHydrogens(ff, pH=7.4)
    for ch in modeller.topology.chains():
        for res in ch.residues():
            if (ch.id, str(res.id).strip()) in paired_cys and any(a.name.strip().upper() == "HG" for a in res.atoms()):
                raise RuntimeError(f"Disulfide failed on {ch.id}:{res.id}: spurious HG added")

    system = ff.createSystem(
        modeller.topology,
        nonbondedMethod=app.CutoffNonPeriodic,
        nonbondedCutoff=1.2 * unit.nanometer,
        constraints=None,
    )
    integrator = openmm.LangevinMiddleIntegrator(300 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds)
    avail = [openmm.Platform.getPlatform(k).getName() for k in range(openmm.Platform.getNumPlatforms())]
    plat_name = next((p for p in ("OpenCL", "CUDA", "CPU") if p in avail), "CPU") if plat_req == "auto" else plat_req
    plat = openmm.Platform.getPlatformByName(plat_name)
    ctx = openmm.Context(system, integrator, plat)
    ctx.setPositions(modeller.positions)
    t_setup = time.time() - t0
    e0 = float(ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole))

    t1 = time.time()
    openmm.LocalEnergyMinimizer.minimize(ctx, 10.0 * unit.kilojoules_per_mole / unit.nanometer, max_iters)
    st = ctx.getState(getPositions=True, getEnergy=True)
    e1 = float(st.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole))
    t_min = time.time() - t1

    pos_nm = st.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    coord_map: dict[tuple[str, int, str], tuple[float, float, float]] = {}
    sugar_chains = meta["sugar_chains"]
    for atom in modeller.topology.atoms():
        el = atom.element.symbol.upper() if atom.element is not None else ""
        if el in ("H", "D"):
            continue
        cid = atom.residue.chain.id
        rid = int(str(atom.residue.id).strip())
        an = atom.name.strip().upper()
        if cid in sugar_chains:
            an = _GLYCAM_TO_CCD_ATOM.get(an, an)
        x, y, z = pos_nm[atom.index] * 10.0
        coord_map[(cid, rid, an)] = (float(x), float(y), float(z))

    n_mapped, n_heavy = patch_cif_coords(in_cif, out_cif, coord_map)
    ok_cov, cov_meta = verify_relaxed_glycan_cif(out_cif, in_cif=in_cif, af3_json=af3_json)
    if not ok_cov:
        out_cif.unlink(missing_ok=True)
        raise RuntimeError(f"Post-OpenMM verification failed: {cov_meta}")

    return {
        "ok": True,
        "backend": "openmm_glycam",
        "platform": plat_name,
        "E_before": round(e0, 2),
        "E_after": round(e1, 2),
        "ca_rmsd": cov_meta["ca_rmsd"],
        "setup_sec": round(t_setup, 3),
        "relax_sec": round(t_min, 3),
        "n_atoms": n_heavy,
        "n_mapped": n_mapped,
        "n_glycosidic_bonds": cov_meta["n_bonds_checked"],
        "n_broken_glycan_bonds": cov_meta["n_broken_glycan_bonds"],
        "max_bond_len_A": cov_meta["max_bond_len_A"],
        "n_disulfide_bonds": len(meta["disulfide_bonds"]),
    }


def _run_openmm_worker_loop() -> int:
    real_stdout = sys.stdout
    sys.stdout = sys.stderr
    for line in sys.stdin:
        s = line.strip()
        if not s:
            continue
        try:
            reply = openmm_glycam_relax_one(json.loads(s))
        except Exception as exc:
            reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-1500:]}
        real_stdout.write(json.dumps(reply) + "\n")
        real_stdout.flush()
    return 0


class _OpenMMGlycamRelaxer:
    """Persistent OpenMM AMBER+GLYCAM06j worker client running in `afhall` env."""

    def __init__(
        self,
        *,
        python: str = DEFAULT_OPENMM_PYTHON,
        platform: str = "auto",
        max_iterations: int = 250,
        timeout_s: float = 300.0,
        cmd_prefix: Sequence[str] = (),
    ) -> None:
        self.python = python
        self.platform = platform
        self.max_iterations = int(max_iterations)
        self.timeout_s = float(timeout_s)
        self.cmd_prefix = list(cmd_prefix)
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()

    def _start(self) -> subprocess.Popen:
        if self._proc is None or self._proc.poll() is not None:
            cmd = [*self.cmd_prefix, self.python, str(_THIS_FILE), "--openmm-worker"]
            self._proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, text=True, bufsize=1
            )
        return self._proc

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                assert self._proc.stdin is not None
                self._proc.stdin.close()
                self._proc.wait(timeout=15)
            except Exception:
                self._proc.kill()
        self._proc = None

    def relax(self, in_cif: Path, out_cif: Path, *, af3_json: Path | None = None) -> dict[str, Any]:
        req = {
            "in_cif": str(in_cif),
            "out_cif": str(out_cif),
            "af3_json": str(af3_json) if af3_json is not None else None,
            "platform": self.platform,
            "max_iterations": self.max_iterations,
        }
        t0 = time.time()
        with self._lock:
            proc = self._start()
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps(req) + "\n")
            proc.stdin.flush()
            box: list[str] = []
            th = threading.Thread(target=lambda: box.append(proc.stdout.readline()), daemon=True)  # type: ignore[union-attr]
            th.start()
            th.join(self.timeout_s)
            if th.is_alive() or not box or not box[0].strip():
                proc.kill()
                self._proc = None
                return {"ok": False, "error": f"OpenMM worker timeout after {self.timeout_s:.0f}s", "wall_sec": round(time.time() - t0, 3)}
            meta = json.loads(box[0])
        meta["wall_sec"] = round(time.time() - t0, 3)
        return meta


class PreScoreRelaxer:
    """Reusable pre-scoring relaxer (`tmol 0.2.0` primary; OpenMM AMBER+GLYCAM06j fallback for glycans)."""

    def __init__(
        self,
        *,
        tmol_python: str = DEFAULT_TMOL_PYTHON,
        openmm_python: str = DEFAULT_OPENMM_PYTHON,
        device: str = "cuda:0",
        tmol_scope: str = "all",
        tmol_repeats: int = 1,
        try_tmol_for_glycans: bool = True,
        openmm_platform: str = "auto",
        max_iterations: int = 250,
        on_fail: str = "raise",
        cache: bool = True,
        timeout_s: float = 900.0,
        tmol_relaxer_factory: Callable[..., Any] | None = None,
        openmm_relaxer_factory: Callable[..., Any] | None = None,
    ) -> None:
        if on_fail not in ("raise", "skip"):
            raise ValueError(f"on_fail must be 'raise' or 'skip', got {on_fail!r}")
        self.tmol_python = tmol_python
        self.openmm_python = openmm_python
        self.device = device
        self.tmol_scope = tmol_scope
        self.tmol_repeats = int(tmol_repeats)
        self.try_tmol_for_glycans = bool(try_tmol_for_glycans)
        self.openmm_platform = openmm_platform
        self.max_iterations = int(max_iterations)
        self.on_fail = on_fail
        self.cache = bool(cache)
        self.timeout_s = float(timeout_s)
        self._tmol_factory = tmol_relaxer_factory
        self._openmm_factory = openmm_relaxer_factory
        self._tmol: Any = None
        self._openmm: Any = None
        self.stats: dict[str, int] = {"tmol": 0, "openmm_glycam": 0, "cached": 0, "failed": 0}

    def __enter__(self) -> "PreScoreRelaxer":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def close(self) -> None:
        for worker in (self._tmol, self._openmm):
            if worker is not None and hasattr(worker, "close"):
                worker.close()
        self._tmol = None
        self._openmm = None

    def _get_tmol(self, *, on_fail: str) -> Any:
        if self._tmol is None:
            if self._tmol_factory is not None:
                self._tmol = self._tmol_factory()
            else:
                self._tmol = TmolRelaxer(
                    python=self.tmol_python,
                    device=self.device,
                    repeats=self.tmol_repeats,
                    scope=self.tmol_scope,
                    cartesian=True,
                    on_fail=on_fail,
                    timeout_s=self.timeout_s,
                )
        elif hasattr(self._tmol, "on_fail"):
            self._tmol.on_fail = on_fail
        return self._tmol

    def _get_openmm(self) -> Any:
        if self._openmm is None:
            if self._openmm_factory is not None:
                self._openmm = self._openmm_factory()
            else:
                self._openmm = _OpenMMGlycamRelaxer(
                    python=self.openmm_python,
                    platform=self.openmm_platform,
                    max_iterations=self.max_iterations,
                    timeout_s=min(300.0, self.timeout_s),
                )
        return self._openmm

    def relax(
        self,
        in_cif: str | Path,
        out_cif: str | Path | None = None,
        *,
        af3_json: str | Path | None = None,
        focus_chains: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Relax `in_cif` -> `out_cif` (`*_relaxed.cif` by default) and return metadata."""
        src = Path(in_cif)
        dst = Path(out_cif) if out_cif is not None else relaxed_cif_path(src)
        af3_jp = Path(af3_json) if af3_json is not None else None
        has_glycans = cif_has_glycans(src)

        if self.cache and dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
            if not has_glycans or verify_relaxed_glycan_cif(dst, in_cif=src, af3_json=af3_jp)[0]:
                self.stats["cached"] += 1
                return {"ok": True, "backend": "cached", "has_glycans": has_glycans, "in_cif": str(src), "relaxed_cif": str(dst)}

        if not has_glycans:
            tm = self._get_tmol(on_fail=self.on_fail)
            meta = dict(tm.relax(src, dst, focus_chains=focus_chains))
            meta["has_glycans"] = False
            meta["in_cif"] = str(src)
            meta["relaxed_cif"] = str(dst)
            if meta.get("ok") and dst.exists():
                meta.setdefault("backend", "tmol")
                self.stats["tmol"] += 1
                return meta
            self.stats["failed"] += 1
            return meta

        fallback_reason: str | None = None
        if self.try_tmol_for_glycans:
            tm = self._get_tmol(on_fail="skip")
            tmeta = dict(tm.relax(src, dst, focus_chains=focus_chains))
            if tmeta.get("ok") and dst.exists():
                ok_cov, cov_info = verify_relaxed_glycan_cif(dst, in_cif=src, af3_json=af3_jp)
                if ok_cov:
                    self.stats["tmol"] += 1
                    tmeta.update(cov_info)
                    tmeta["backend"] = "tmol"
                    tmeta["has_glycans"] = True
                    tmeta["in_cif"] = str(src)
                    tmeta["relaxed_cif"] = str(dst)
                    return tmeta
                fallback_reason = f"tmol_postcheck_failed:{cov_info.get('reason')}"
                dst.unlink(missing_ok=True)
            else:
                fallback_reason = f"tmol_rejected:{tmeta.get('error', 'unknown')}"
                dst.unlink(missing_ok=True)

        om = self._get_openmm()
        ometa = dict(om.relax(src, dst, af3_json=af3_jp))
        ometa["has_glycans"] = True
        ometa["in_cif"] = str(src)
        ometa["relaxed_cif"] = str(dst)
        if fallback_reason:
            ometa["tmol_fallback_reason"] = fallback_reason
        if ometa.get("ok") and dst.exists():
            ometa.setdefault("backend", "openmm_glycam")
            self.stats["openmm_glycam"] += 1
            return ometa

        self.stats["failed"] += 1
        if self.on_fail == "raise":
            raise RelaxError(f"Pre-score relaxation failed for {src}: {ometa.get('error')}")
        return ometa


def relax_cif_before_score(
    in_cif: str | Path,
    out_cif: str | Path | None = None,
    *,
    af3_json: str | Path | None = None,
    relaxer: PreScoreRelaxer | None = None,
    **relaxer_kwargs: Any,
) -> dict[str, Any]:
    """Convenience wrapper to relax one CIF before scoring (reusing `relaxer` if supplied)."""
    if relaxer is not None:
        return relaxer.relax(in_cif, out_cif, af3_json=af3_json)
    with PreScoreRelaxer(**relaxer_kwargs) as rx:
        return rx.relax(in_cif, out_cif, af3_json=af3_json)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pre-scoring structure relaxation (tmol + OpenMM AMBER+GLYCAM06j).")
    ap.add_argument("--openmm-worker", action="store_true", help="Run persistent OpenMM GLYCAM06j JSON worker loop.")
    ap.add_argument("--in-cif", type=Path, default=None)
    ap.add_argument("--out-cif", type=Path, default=None)
    ap.add_argument("--af3-json", type=Path, default=None)
    ap.add_argument("--no-try-tmol-glycan", action="store_true")
    ap.add_argument("--platform", default="auto")
    ap.add_argument("--max-iterations", type=int, default=250)
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.openmm_worker:
        return _run_openmm_worker_loop()
    if args.in_cif is None:
        ap.error("--in-cif is required unless --openmm-worker is specified")

    res = relax_cif_before_score(
        args.in_cif,
        args.out_cif,
        af3_json=args.af3_json,
        try_tmol_for_glycans=(not args.no_try_tmol_glycan),
        openmm_platform=args.platform,
        max_iterations=args.max_iterations,
        cache=(not args.no_cache),
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
