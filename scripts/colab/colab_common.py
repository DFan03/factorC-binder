#!/usr/bin/env python3
"""Shared pure-Python/NumPy geometry, hygiene, grafting, and shard-manifest utilities for Colab Wave 10."""
from __future__ import annotations

import csv
import heapq
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

AA3_TO_1: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
AA1_TO_3: dict[str, str] = {v: k for k, v in AA3_TO_1.items()}

SEQUON_LOOKAHEAD_RE = re.compile(r"N(?=[A-OQ-Z][ST])")

VDW_RADII_SASA: dict[str, float] = {
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
    "P": 1.80,
}

# Verified Factor C numbering
UNIPROT_TO_ARM2_OFFSET = 435
UNIPROT_TO_FULL_BARE_OFFSET = 25
ARM2_S4_RANGE = (139, 201)
ARM2_N523_POS = 88
ARM2_N624_POS = 189
FULL_BARE_S4_RANGE = (549, 611)
FULL_BARE_N523_POS = 498
FULL_BARE_N624_POS = 599

# Option 1A (LacNAc-Man) and Option 1B (Triantennary Fork) on arm2_a3g3f_model.cif
OPT1A_CHAINS: tuple[str, ...] = ("H", "K", "N")
OPT1A_DISTAL_CHAINS: tuple[str, ...] = ("K", "N")
OPT1B_CHAINS: tuple[str, ...] = ("G", "I", "L", "J", "M")
OPT1B_DISTAL_CHAINS: tuple[str, ...] = ("I", "L", "J", "M")
OPT1A_GRAFTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("H-K-N", ("H", "K", "N")),
    ("G-I-L", ("G", "I", "L")),
    ("G-J-M", ("G", "J", "M")),
)
A3G3F_CORE_CHAINS: tuple[str, ...] = ("C", "D", "E", "F")
A3G3F_ALL_SUGAR_CHAINS: tuple[str, ...] = ("C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N")

CHAPERONE_LINEAGE_COLS: tuple[str, ...] = (
    "module_role",
    "parent_backbone_id",
    "sequence_track",
    "parent_wt_id",
    "ladder_rung",
    "mutation_set",
    "linker_id",
    "oracle_seed",
    "cys_cnt",
    "pro_cnt",
    "sequon_cnt",
)


def count_seq_hygiene(seq: str) -> dict[str, Any]:
    """Return exact Cys, Pro, N-X-S/T (!=Pro) sequon counts, Ala fraction, and `0/0/0` pass flag."""
    s = str(seq).strip().upper()
    cys = s.count("C")
    pro = s.count("P")
    sequon = len(SEQUON_LOOKAHEAD_RE.findall(s))
    ala_frac = (s.count("A") / len(s)) if s else 0.0
    return {
        "sequence": s,
        "binder_len": len(s),
        "cys_cnt": int(cys),
        "pro_cnt": int(pro),
        "sequon_cnt": int(sequon),
        "ala_frac": round(float(ala_frac), 4),
        "hygiene_000_ok": int(bool(s) and cys == 0 and pro == 0 and sequon == 0),
    }


def make_lineage_fields(
    *,
    module_role: str,
    parent_backbone_id: str,
    sequence_track: str,
    parent_wt_id: str = "",
    ladder_rung: str = "",
    mutation_set: str = "",
    linker_id: str = "none",
    oracle_seed: int | str = 1,
    seq: str = "",
) -> dict[str, Any]:
    """Construct mandatory Chaperone lineage columns with verified `cys/pro/sequon` counts."""
    hyg = count_seq_hygiene(seq) if seq else {"cys_cnt": 0, "pro_cnt": 0, "sequon_cnt": 0}
    return {
        "module_role": str(module_role),
        "parent_backbone_id": str(parent_backbone_id),
        "sequence_track": str(sequence_track),
        "parent_wt_id": str(parent_wt_id),
        "ladder_rung": str(ladder_rung),
        "mutation_set": str(mutation_set),
        "linker_id": str(linker_id),
        "oracle_seed": oracle_seed,
        "cys_cnt": int(hyg["cys_cnt"]),
        "pro_cnt": int(hyg["pro_cnt"]),
        "sequon_cnt": int(hyg["sequon_cnt"]),
    }


def write_lineage_tsv(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    extra_cols: Sequence[str] | None = None,
) -> None:
    """Write TSV guaranteed to include all `CHAPERONE_LINEAGE_COLS`."""
    cols = list(CHAPERONE_LINEAGE_COLS)
    seen = set(cols)
    for c in extra_cols or ():
        if c not in seen:
            cols.append(c)
            seen.add(c)
    for r in rows:
        for k in r.keys():
            if k not in seen:
                cols.append(k)
                seen.add(k)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({c: r.get(c, "") for c in cols})
    os.replace(tmp, path)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _split_cif_row(line: str) -> list[str]:
    tokens: list[str] = []
    n = len(line)
    i = 0
    while i < n:
        while i < n and line[i].isspace():
            i += 1
        if i >= n:
            break
        q = line[i]
        if q in ("'", '"'):
            j = i + 1
            while j < n and line[j] != q:
                j += 1
            tokens.append(line[i + 1 : j])
            i = j + 1
        else:
            j = i
            while j < n and not line[j].isspace():
                j += 1
            tokens.append(line[i:j])
            i = j
    return tokens


def parse_cif_atoms_text(cif_text: str) -> list[dict[str, Any]]:
    """Parse heavy atoms from mmCIF text (supports both auth_* and label_* columns)."""
    col_names: list[str] = []
    atoms: list[dict[str, Any]] = []
    in_atom_loop = False
    for raw in cif_text.splitlines():
        s = raw.strip()
        if not s:
            continue
        if s == "loop_":
            in_atom_loop = False
            col_names = []
            continue
        if s.startswith("_atom_site."):
            in_atom_loop = True
            col_names.append(s.split(".", 1)[1].strip())
            continue
        if in_atom_loop and (s.startswith("ATOM ") or s.startswith("HETATM ")):
            vals = _split_cif_row(s)
            if len(vals) < len(col_names):
                continue
            row = dict(zip(col_names, vals))
            el = str(row.get("type_symbol") or "").strip().upper()
            if el == "H":
                continue
            chain = str(row.get("auth_asym_id") or row.get("label_asym_id") or "A").strip()
            seq_raw = row.get("auth_seq_id") or row.get("label_seq_id") or "1"
            if seq_raw in (".", "?"):
                seq_raw = row.get("label_seq_id") or "1"
            resnum = int(seq_raw) if str(seq_raw).lstrip("-").isdigit() else 1
            comp = str(row.get("label_comp_id") or row.get("auth_comp_id") or "UNK").strip()
            atom = str(row.get("label_atom_id") or row.get("auth_atom_id") or "X").strip()
            group = str(row.get("group_PDB") or "ATOM").strip()
            xs, ys, zs = row.get("Cartn_x", "nan"), row.get("Cartn_y", "nan"), row.get("Cartn_z", "nan")
            if "nan" in (xs.lower(), ys.lower(), zs.lower()):
                continue
            if not el:
                el = re.sub(r"[^A-Z]", "", atom[:2].upper())[:1] or "C"
            atoms.append(
                {
                    "group": group,
                    "chain": chain,
                    "resnum": resnum,
                    "comp": comp,
                    "atom": atom,
                    "el": el,
                    "xyz": np.array([float(xs), float(ys), float(zs)], dtype=np.float64),
                }
            )
        elif in_atom_loop and (s.startswith("#") or s.startswith("_")):
            in_atom_loop = False
    return atoms


def parse_pdb_atoms_text(pdb_text: str) -> list[dict[str, Any]]:
    """Parse heavy atoms from PDB text (`ATOM` and `HETATM`)."""
    atoms: list[dict[str, Any]] = []
    for raw in pdb_text.splitlines():
        if not raw.startswith(("ATOM  ", "HETATM")):
            continue
        group = raw[:6].strip()
        atom = raw[12:16].strip()
        comp = raw[17:20].strip()
        chain = raw[21].strip() or "A"
        resnum = int(raw[22:26])
        x = float(raw[30:38])
        y = float(raw[38:46])
        z = float(raw[46:54])
        el = raw[76:78].strip().upper() if len(raw) >= 78 else ""
        if not el:
            el = re.sub(r"[^A-Z]", "", atom[:2].upper())[:1] or "C"
        if el == "H" or atom.startswith("H"):
            continue
        atoms.append(
            {
                "group": group,
                "chain": chain,
                "resnum": resnum,
                "comp": comp,
                "atom": atom,
                "el": el,
                "xyz": np.array([x, y, z], dtype=np.float64),
            }
        )
    return atoms


def parse_struct_heavy_atoms(path: Path) -> list[dict[str, Any]]:
    text = Path(path).read_text(encoding="utf-8")
    if Path(path).suffix.lower() in (".cif", ".mmcif"):
        return parse_cif_atoms_text(text)
    return parse_pdb_atoms_text(text)


def format_pdb_line(
    serial: int,
    atom_name: str,
    res_name: str,
    chain_id: str,
    res_seq: int,
    xyz: Sequence[float],
    element: str,
    *,
    record: str = "ATOM",
) -> str:
    an = str(atom_name).strip()
    an_fmt = f" {an:<3s}" if len(an) < 4 else f"{an:<4s}"
    rn = str(res_name).strip()[:3]
    ch = (str(chain_id).strip() or "A")[0]
    el = str(element).strip().upper()[:2]
    rec = f"{record:<6s}"[:6]
    return (
        f"{rec}{serial:5d} {an_fmt} {rn:>3s} {ch}{int(res_seq):4d}    "
        f"{float(xyz[0]):8.3f}{float(xyz[1]):8.3f}{float(xyz[2]):8.3f}  1.00  0.00          {el:>2s}"
    )


def extract_chain_seq(atoms: Sequence[Mapping[str, Any]], chain: str = "B") -> str:
    res_map: dict[int, str] = {}
    for a in atoms:
        if str(a["chain"]) == chain:
            res_map.setdefault(int(a["resnum"]), str(a["comp"]).upper())
    return "".join(AA3_TO_1.get(res_map[r], "X") for r in sorted(res_map))


def kabsch_align(mob: np.ndarray, tgt: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return `(rot, trans, rmsd)` such that `mob @ rot + trans` aligns onto `tgt`."""
    mob = np.asarray(mob, dtype=np.float64)
    tgt = np.asarray(tgt, dtype=np.float64)
    mc = mob.mean(axis=0)
    tc = tgt.mean(axis=0)
    m0 = mob - mc
    t0 = tgt - tc
    h = m0.T @ t0
    u, _, vt = np.linalg.svd(h)
    d = np.linalg.det(vt.T @ u.T)
    corr = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    rot = u @ corr @ vt
    trans = tc - mc @ rot
    al = mob @ rot + trans
    rmsd = float(np.sqrt(((al - tgt) ** 2).sum(axis=1).mean()))
    return rot, trans, rmsd


def pair_clash_count(pts_a: np.ndarray, pts_b: np.ndarray, *, cutoff: float = 3.0) -> int:
    """Count atom pairs `(a, b)` with Euclidean distance `< cutoff`."""
    if len(pts_a) == 0 or len(pts_b) == 0:
        return 0
    d2 = ((pts_a[:, None, :] - pts_b[None, :, :]) ** 2).sum(axis=-1)
    return int((d2 < float(cutoff) ** 2).sum())


def _fibonacci_sphere(n_points: int) -> np.ndarray:
    idx = np.arange(n_points, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / float(n_points))
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    return np.column_stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)])


def shrake_rupley_atom_sasa(
    coords: np.ndarray,
    elements: Sequence[str],
    *,
    probe_radius: float = 1.4,
    n_points: int = 96,
) -> np.ndarray:
    """Compute per-atom Shrake-Rupley SASA (A^2) in NumPy."""
    n = len(coords)
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    radii = np.array([VDW_RADII_SASA.get(str(el).upper(), 1.70) + probe_radius for el in elements], dtype=np.float64)
    sphere = _fibonacci_sphere(n_points)
    dist_mat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    sasa = np.zeros(n, dtype=np.float64)
    for i in range(n):
        ri = radii[i]
        nbrs = [j for j in range(n) if j != i and dist_mat[i, j] < (ri + radii[j] + 1e-6)]
        pts = coords[i][None, :] + ri * sphere
        if nbrs:
            nc = coords[nbrs]
            nr2 = (radii[nbrs] - 1e-4) ** 2
            d2 = ((pts[:, None, :] - nc[None, :, :]) ** 2).sum(axis=-1)
            frac = float(np.all(d2 >= nr2[None, :], axis=1).mean())
        else:
            frac = 1.0
        sasa[i] = 4.0 * math.pi * (ri ** 2) * frac
    return sasa


def compute_m1_exit_vector_and_burial(
    binder_atoms: Sequence[Mapping[str, Any]],
    sugar_atoms: Sequence[Mapping[str, Any]],
    *,
    reducing_chain: str,
    distal_chains: Sequence[str],
) -> dict[str, Any]:
    """Compute reducing-end `Man C1` RASA, virtual `O1` exit clearance, and distal `Gal+GlcNAc` burial."""
    if not binder_atoms or not sugar_atoms:
        return {
            "man_c1_rasa": 0.0,
            "man_c1_exit_clear_a": 0.0,
            "distal_burial": 0.0,
            "sugar_contacts_45": 0,
        }

    s_coords = np.asarray([a["xyz"] for a in sugar_atoms], dtype=np.float64)
    s_els = [str(a.get("el") or "C") for a in sugar_atoms]
    b_coords = np.asarray([a["xyz"] for a in binder_atoms], dtype=np.float64)
    b_els = [str(a.get("el") or "C") for a in binder_atoms]

    sasa_free = shrake_rupley_atom_sasa(s_coords, s_els)
    sasa_bound = shrake_rupley_atom_sasa(np.vstack([s_coords, b_coords]), s_els + b_els)[: len(sugar_atoms)]

    c1_idx = [
        i for i, a in enumerate(sugar_atoms)
        if str(a["chain"]) == str(reducing_chain) and str(a["atom"]).strip() in ("C1", "O1")
    ]
    if not c1_idx:
        c1_idx = [
            i for i, a in enumerate(sugar_atoms)
            if int(a["resnum"]) == 1 and str(a["atom"]).strip() in ("C1", "O1")
        ]
    if c1_idx:
        free_c1 = float(sasa_free[c1_idx].sum())
        bound_c1 = float(sasa_bound[c1_idx].sum())
        man_c1_rasa = (bound_c1 / free_c1) if free_c1 > 1e-6 else 0.0
    else:
        man_c1_rasa = 0.0

    man_atoms = {
        str(a["atom"]).strip(): np.asarray(a["xyz"], dtype=np.float64)
        for a in sugar_atoms
        if (str(a["chain"]) == str(reducing_chain) or int(a["resnum"]) == 1)
    }
    if "O1" in man_atoms:
        exit_pt = man_atoms["O1"]
        exit_clear = float(np.linalg.norm(b_coords - exit_pt[None, :], axis=1).min())
    elif "C1" in man_atoms and "C2" in man_atoms and "O5" in man_atoms:
        c1 = man_atoms["C1"]
        v = (c1 - man_atoms["C2"]) + (c1 - man_atoms["O5"])
        nv = float(np.linalg.norm(v))
        exit_pt = c1 + (1.42 * v / nv) if nv > 1e-6 else c1
        exit_clear = float(np.linalg.norm(b_coords - exit_pt[None, :], axis=1).min())
    else:
        exit_clear = 0.0

    dist_set = set(str(c) for c in distal_chains)
    single_sugar_chain = len({str(x["chain"]) for x in sugar_atoms}) == 1
    dist_idx = [
        i for i, a in enumerate(sugar_atoms)
        if str(a["chain"]) in dist_set or (single_sugar_chain and int(a["resnum"]) > 1)
    ]
    if dist_idx:
        free_d = float(sasa_free[dist_idx].sum())
        bound_d = float(sasa_bound[dist_idx].sum())
        distal_burial = max(0.0, 1.0 - (bound_d / free_d)) if free_d > 1e-6 else 0.0
    else:
        distal_burial = 0.0

    dmat = np.linalg.norm(b_coords[:, None, :] - s_coords[None, :, :], axis=-1)
    n_c45 = int((dmat <= 4.5).any(axis=0).sum())
    return {
        "man_c1_rasa": round(float(man_c1_rasa), 4),
        "man_c1_exit_clear_a": round(float(exit_clear), 4),
        "distal_burial": round(float(distal_burial), 4),
        "sugar_contacts_45": n_c45,
    }


def _match_sugar_atoms_for_kabsch(
    cand_sugar: Sequence[Mapping[str, Any]],
    ref_atoms: Sequence[Mapping[str, Any]],
    ref_chain_order: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    cand_chains = list(dict.fromkeys(str(a["chain"]) for a in cand_sugar))
    if len(cand_chains) == 1 and len(ref_chain_order) > 1:
        cand_map = {
            (int(a["resnum"]), str(a["atom"]).strip()): np.asarray(a["xyz"], dtype=np.float64)
            for a in cand_sugar
        }
    else:
        cand_by_chain: dict[str, list[Mapping[str, Any]]] = {}
        for a in cand_sugar:
            cand_by_chain.setdefault(str(a["chain"]), []).append(a)
        if set(ref_chain_order) <= set(cand_by_chain):
            cand_map = {
                (idx + 1, str(a["atom"]).strip()): np.asarray(a["xyz"], dtype=np.float64)
                for idx, ch in enumerate(ref_chain_order)
                for a in cand_by_chain[ch]
            }
        else:
            ordered_c = sorted(cand_by_chain)
            cand_map = {
                (idx + 1, str(a["atom"]).strip()): np.asarray(a["xyz"], dtype=np.float64)
                for idx, ch in enumerate(ordered_c[: len(ref_chain_order)])
                for a in cand_by_chain[ch]
            }

    ref_map = {
        (idx + 1, str(a["atom"]).strip()): np.asarray(a["xyz"], dtype=np.float64)
        for idx, ch in enumerate(ref_chain_order)
        for a in ref_atoms
        if str(a["chain"]) == ch
    }
    common_keys = sorted(set(cand_map) & set(ref_map))
    if len(common_keys) < 6:
        raise ValueError(f"Insufficient matched sugar atoms ({len(common_keys)}) for Kabsch graft")
    return (
        np.asarray([cand_map[k] for k in common_keys], dtype=np.float64),
        np.asarray([ref_map[k] for k in common_keys], dtype=np.float64),
    )


def graft_m1_onto_arm2_a3g3f(
    binder_atoms: Sequence[Mapping[str, Any]],
    cand_sugar: Sequence[Mapping[str, Any]],
    ref_atoms: Sequence[Mapping[str, Any]],
    *,
    target_option: str,
    clash_cutoff: float = 3.0,
) -> dict[str, Any]:
    """Superimpose M1 candidate onto `arm2_a3g3f_model.cif` and count `< 3.0 A` heavy-atom clashes."""
    b_xyz = np.asarray([a["xyz"] for a in binder_atoms], dtype=np.float64)
    if len(b_xyz) == 0:
        raise ValueError("Empty binder_atoms in graft_m1_onto_arm2_a3g3f")

    if target_option == "opt1a":
        trials = OPT1A_GRAFTS
    elif target_option == "opt1b":
        trials = (("G-I-L-J-M", OPT1B_CHAINS),)
    else:
        raise ValueError(f"Unsupported target_option={target_option!r}")

    prot_all = np.asarray([a["xyz"] for a in ref_atoms if str(a["chain"]) == "A"], dtype=np.float64)
    prot_s4 = np.asarray(
        [a["xyz"] for a in ref_atoms if str(a["chain"]) == "A" and ARM2_S4_RANGE[0] <= int(a["resnum"]) <= ARM2_S4_RANGE[1]],
        dtype=np.float64,
    )
    core_xyz = np.asarray([a["xyz"] for a in ref_atoms if str(a["chain"]) in A3G3F_CORE_CHAINS], dtype=np.float64)

    per_arm: dict[str, dict[str, Any]] = {}
    best_key = ""
    best_tuple: tuple[int, int, float] | None = None

    for arm_label, ref_chains in trials:
        mob, tgt = _match_sugar_atoms_for_kabsch(cand_sugar, ref_atoms, ref_chains)
        rot, trans, graft_rmsd = kabsch_align(mob, tgt)
        b_al = b_xyz @ rot + trans

        neigh_chains = [c for c in A3G3F_ALL_SUGAR_CHAINS if c not in set(ref_chains) and c not in set(A3G3F_CORE_CHAINS)]
        neigh_xyz = np.asarray([a["xyz"] for a in ref_atoms if str(a["chain"]) in set(neigh_chains)], dtype=np.float64)

        c_s4 = pair_clash_count(b_al, prot_s4, cutoff=float(clash_cutoff)) if len(prot_s4) else 0
        c_prot = pair_clash_count(b_al, prot_all, cutoff=float(clash_cutoff)) if len(prot_all) else 0
        c_core = pair_clash_count(b_al, core_xyz, cutoff=float(clash_cutoff)) if len(core_xyz) else 0
        c_neigh = pair_clash_count(b_al, neigh_xyz, cutoff=float(clash_cutoff)) if len(neigh_xyz) else 0
        c_tot = int(c_prot + c_core + c_neigh)
        per_arm[arm_label] = {
            "graft_rmsd": round(float(graft_rmsd), 4),
            "sushi4_clash_3A": int(c_s4),
            "arm2_prot_clash_3A": int(c_prot),
            "core_clash_3A": int(c_core),
            "neighbor_clash_3A": int(c_neigh),
            "total_clash_3A": c_tot,
        }
        rank_t = (c_tot, c_s4, float(graft_rmsd))
        if best_tuple is None or rank_t < best_tuple:
            best_tuple = rank_t
            best_key = arm_label

    best = per_arm[best_key]
    return {
        "best_antenna": best_key,
        "graft_rmsd": best["graft_rmsd"],
        "sushi4_clash_3A": best["sushi4_clash_3A"],
        "arm2_prot_clash_3A": best["arm2_prot_clash_3A"],
        "core_clash_3A": best["core_clash_3A"],
        "neighbor_clash_3A": best["neighbor_clash_3A"],
        "graft_total_clash_3A": best["total_clash_3A"],
        "graft_0clash_ok": int(best["total_clash_3A"] == 0),
        "clash_hkn": per_arm["H-K-N"]["total_clash_3A"] if target_option == "opt1a" else "",
        "clash_gil": per_arm["G-I-L"]["total_clash_3A"] if target_option == "opt1a" else "",
        "clash_gjm": per_arm["G-J-M"]["total_clash_3A"] if target_option == "opt1a" else "",
    }


def compute_geodesic_surface_distance(
    surface_atoms: Sequence[Mapping[str, Any]],
    start_xyz: np.ndarray,
    end_xyz: np.ndarray,
    *,
    probe_offset: float = 1.6,
    edge_cutoff: float = 5.2,
) -> float:
    """Compute shortest exterior surface-mesh geodesic path (A) over protein heavy atoms."""
    coords = np.asarray([a["xyz"] for a in surface_atoms], dtype=np.float64)
    if len(coords) == 0:
        return float(np.linalg.norm(np.asarray(end_xyz) - np.asarray(start_xyz)))

    els = [str(a.get("el") or "C").upper() for a in surface_atoms]
    sel_idx = [
        i for i, a in enumerate(surface_atoms)
        if str(a.get("atom", "")).strip() in ("CA", "CB", "CG", "CD", "CE", "CZ", "ND2", "OD1", "OG", "NZ", "OE1", "NH1")
    ] or list(range(len(surface_atoms)))

    dirs = _fibonacci_sphere(20)
    pts = np.vstack([coords[i][None, :] + (VDW_RADII_SASA.get(els[i], 1.70) + probe_offset) * dirs for i in sel_idx])
    radii = np.array([VDW_RADII_SASA.get(e, 1.70) + 0.85 for e in els], dtype=np.float64)
    keep = np.all(np.linalg.norm(pts[:, None, :] - coords[None, :, :], axis=-1) >= radii[None, :], axis=1)
    shell = pts[keep]
    if len(shell) < 4:
        return float(np.linalg.norm(np.asarray(end_xyz) - np.asarray(start_xyz)))

    grid_keys: dict[tuple[int, int, int], int] = {}
    dedup_idx: list[int] = []
    for idx, p in enumerate(shell):
        k = (int(round(p[0] / 1.6)), int(round(p[1] / 1.6)), int(round(p[2] / 1.6)))
        if k not in grid_keys:
            grid_keys[k] = idx
            dedup_idx.append(idx)
    nodes = shell[dedup_idx]

    s_pt = np.asarray(start_xyz, dtype=np.float64)
    e_pt = np.asarray(end_xyz, dtype=np.float64)
    start_node = int(np.argmin(np.linalg.norm(nodes - s_pt[None, :], axis=1)))
    end_node = int(np.argmin(np.linalg.norm(nodes - e_pt[None, :], axis=1)))
    d_start_proj = float(np.linalg.norm(nodes[start_node] - s_pt))
    d_end_proj = float(np.linalg.norm(nodes[end_node] - e_pt))

    d_nn = np.linalg.norm(nodes[:, None, :] - nodes[None, :, :], axis=-1)
    n_nodes = len(nodes)
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n_nodes)]
    rows_i, cols_j = np.where((d_nn > 0.0) & (d_nn <= float(edge_cutoff)))
    upper = rows_i < cols_j
    ui, uj = rows_i[upper], cols_j[upper]
    if len(ui) > 0:
        mids = 0.5 * (nodes[ui] + nodes[uj])
        valid_e = np.all(np.linalg.norm(mids[:, None, :] - coords[None, :, :], axis=-1) >= radii[None, :], axis=1)
        for i, j, ok_e in zip(ui.tolist(), uj.tolist(), valid_e.tolist()):
            if ok_e:
                w = float(d_nn[i, j])
                adj[i].append((j, w))
                adj[j].append((i, w))

    dist = [math.inf] * n_nodes
    dist[start_node] = 0.0
    pq: list[tuple[float, int]] = [(0.0, start_node)]
    while pq:
        d_cur, u = heapq.heappop(pq)
        if d_cur > dist[u]:
            continue
        if u == end_node:
            break
        for v, w in adj[u]:
            nd = d_cur + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))

    if math.isinf(dist[end_node]):
        return float(np.linalg.norm(e_pt - s_pt))
    return float(dist[end_node] + d_start_proj + d_end_proj)


def compute_m2_sushi4_bsa(
    binder_atoms: Sequence[Mapping[str, Any]],
    target_atoms: Sequence[Mapping[str, Any]],
    *,
    sushi4_range: tuple[int, int] | None = FULL_BARE_S4_RANGE,
    probe_radius: float = 1.4,
    n_points: int = 96,
) -> float:
    """Compute total buried surface area (A^2) between binder Chain B and Sushi4 heavy atoms.

    Formula: `SASA(Sushi4) + SASA(Binder) - SASA(Sushi4 + Binder)` via Shrake-Rupley SASA.
    When `sushi4_range` is provided (default `FULL_BARE_S4_RANGE = (549, 611)`), filters
    `target_atoms` to Chain `A` residues in `[lo, hi]`; pass `sushi4_range=None` if
    `target_atoms` already contains pre-sliced Sushi4 residues.
    """
    if not binder_atoms or not target_atoms:
        return 0.0
    if sushi4_range is not None:
        lo, hi = int(sushi4_range[0]), int(sushi4_range[1])
        s4_atoms = [
            a for a in target_atoms
            if str(a.get("chain", "A")) == "A" and lo <= int(a["resnum"]) <= hi
        ]
    else:
        s4_atoms = list(target_atoms)
    if not s4_atoms:
        return 0.0

    b_coords = np.asarray([a["xyz"] for a in binder_atoms], dtype=np.float64)
    s_coords = np.asarray([a["xyz"] for a in s4_atoms], dtype=np.float64)
    # Two spheres of max radius (1.80 + probe_radius) cannot occlude each other beyond 2*r_max
    max_interact = 2.0 * (max(VDW_RADII_SASA.values()) + float(probe_radius)) + 0.5
    min_d = float(np.linalg.norm(b_coords[:, None, :] - s_coords[None, :, :], axis=-1).min())
    if min_d > max_interact:
        return 0.0

    b_els = [str(a.get("el") or "C") for a in binder_atoms]
    s_els = [str(a.get("el") or "C") for a in s4_atoms]
    sasa_s = shrake_rupley_atom_sasa(s_coords, s_els, probe_radius=probe_radius, n_points=n_points)
    sasa_b = shrake_rupley_atom_sasa(b_coords, b_els, probe_radius=probe_radius, n_points=n_points)
    sasa_cpx = shrake_rupley_atom_sasa(
        np.vstack([s_coords, b_coords]),
        s_els + b_els,
        probe_radius=probe_radius,
        n_points=n_points,
    )
    bsa = float(sasa_s.sum() + sasa_b.sum() - sasa_cpx.sum())
    return round(max(0.0, bsa), 2)


def evaluate_m2_full_bare_and_terminus(
    holo_atoms: Sequence[Mapping[str, Any]],
    full_bare_atoms: Sequence[Mapping[str, Any]],
    arm2_a3g3f_atoms: Sequence[Mapping[str, Any]],
    *,
    hv_cutoff: float = 3.0,
    max_d_term_glycent: float = 28.0,
    min_term_rasa: float = 0.40,
) -> dict[str, Any]:
    """Graft M2 onto 994-aa `full_bare_model.cif` (`Sushi4` `549-611`) + compute clashes & directed terminus."""
    a_atoms = [a for a in holo_atoms if str(a["chain"]) == "A"]
    b_atoms = [a for a in holo_atoms if str(a["chain"]) == "B"]
    if not a_atoms or not b_atoms:
        raise ValueError("Missing Chain A or B in M2 design")

    # Identify Sushi4 (549..611) in full_bare
    fb_res_comp: dict[int, str] = {}
    for a in full_bare_atoms:
        if str(a["chain"]) == "A":
            fb_res_comp.setdefault(int(a["resnum"]), str(a["comp"]).upper())
    s4_lo, s4_hi = FULL_BARE_S4_RANGE
    s4_resnums = list(range(s4_lo, s4_hi + 1))
    s4_subseq = "".join(AA3_TO_1.get(fb_res_comp[r], "X") for r in s4_resnums)

    # Match Sushi4 residues in holo Chain A (preserving residue numbers or subsequence match)
    holo_res_comp: dict[int, str] = {}
    for a in a_atoms:
        holo_res_comp.setdefault(int(a["resnum"]), str(a["comp"]).upper())
    holo_ordered = sorted(holo_res_comp)
    holo_seq = "".join(AA3_TO_1.get(holo_res_comp[r], "X") for r in holo_ordered)

    if set(s4_resnums) <= set(holo_res_comp) and "".join(AA3_TO_1.get(holo_res_comp[r], "X") for r in s4_resnums) == s4_subseq:
        holo_s4_resnums = s4_resnums
    else:
        idx = holo_seq.find(s4_subseq)
        if idx < 0:
            raise ValueError("Sushi4 63-aa subsequence not found in M2 Chain A")
        holo_s4_resnums = holo_ordered[idx : idx + len(s4_subseq)]

    holo_ca = {int(a["resnum"]): a["xyz"] for a in a_atoms if str(a["atom"]).strip() == "CA"}
    fb_ca = {int(a["resnum"]): a["xyz"] for a in full_bare_atoms if str(a["chain"]) == "A" and str(a["atom"]).strip() == "CA"}
    mob = np.asarray([holo_ca[r] for r in holo_s4_resnums if r in holo_ca], dtype=np.float64)
    tgt = np.asarray([fb_ca[s4_resnums[k]] for k, r in enumerate(holo_s4_resnums) if r in holo_ca], dtype=np.float64)
    rot, trans, s4_rmsd = kabsch_align(mob, tgt)

    b_hv = np.asarray([a["xyz"] for a in b_atoms], dtype=np.float64)
    b_al = b_hv @ rot + trans

    fb_s4_set = set(s4_resnums)
    non_s4_hv = np.asarray(
        [a["xyz"] for a in full_bare_atoms if not (str(a["chain"]) == "A" and int(a["resnum"]) in fb_s4_set)],
        dtype=np.float64,
    )
    c30 = pair_clash_count(b_al, non_s4_hv, cutoff=float(hv_cutoff))
    c25 = pair_clash_count(b_al, non_s4_hv, cutoff=2.5)

    # Project arm2 A3G3F glycan into full_bare frame via Sushi4 alignment
    arm2_s4_ca = {
        int(a["resnum"]): a["xyz"]
        for a in arm2_a3g3f_atoms
        if str(a["chain"]) == "A" and str(a["atom"]).strip() == "CA" and ARM2_S4_RANGE[0] <= int(a["resnum"]) <= ARM2_S4_RANGE[1]
    }
    arm2_s4_nums = list(range(ARM2_S4_RANGE[0], ARM2_S4_RANGE[1] + 1))
    rot_g, trans_g, _ = kabsch_align(
        np.asarray([arm2_s4_ca[r] for r in arm2_s4_nums], dtype=np.float64),
        np.asarray([fb_ca[r] for r in s4_resnums], dtype=np.float64),
    )
    gly_hv = np.asarray([a["xyz"] for a in arm2_a3g3f_atoms if str(a["chain"]) in set(A3G3F_ALL_SUGAR_CHAINS)], dtype=np.float64)
    gly_fb = gly_hv @ rot_g + trans_g
    gly_cent_fb = gly_fb.mean(axis=0)
    gly_clash_3a = pair_clash_count(b_al, gly_fb, cutoff=float(hv_cutoff))

    # N624 ND2 distance in full_bare frame
    nd2_pts = [a["xyz"] for a in full_bare_atoms if str(a["chain"]) == "A" and int(a["resnum"]) == FULL_BARE_N624_POS and str(a["atom"]).strip() == "ND2"]
    n624_nd2 = np.asarray(nd2_pts[0], dtype=np.float64)
    min_dist_n624 = float(np.linalg.norm(b_al - n624_nd2[None, :], axis=1).min())

    # Directed terminus in full_bare frame
    n523_ca = np.asarray(fb_ca[FULL_BARE_N523_POS], dtype=np.float64)
    b_al_atoms = [dict(a, xyz=b_al[i]) for i, a in enumerate(b_atoms)]
    b_els = [str(a.get("el") or "C") for a in b_al_atoms]
    fb_coords_all = np.asarray([a["xyz"] for a in full_bare_atoms], dtype=np.float64)
    # Only atoms within 12.0 A of any binder atom can occlude binder SASA (exact equivalence, 100x faster)
    near_mask = np.linalg.norm(fb_coords_all[:, None, :] - b_al[None, :, :], axis=-1).min(axis=1) <= 12.0
    fb_coords = fb_coords_all[near_mask]
    fb_els = [str(full_bare_atoms[i].get("el") or "C") for i in np.where(near_mask)[0].tolist()]

    sasa_mono = shrake_rupley_atom_sasa(b_al, b_els)
    sasa_cpx = shrake_rupley_atom_sasa(np.vstack([b_al, fb_coords]), b_els + fb_els)[: len(b_al)]
    sasa_ref_max = 160.0

    # Surface atoms for geodesic around Sushi4/neighbor region (450..690 in full_bare)
    geo_atoms = [
        a for a in full_bare_atoms
        if str(a["chain"]) == "A" and 450 <= int(a["resnum"]) <= 690
    ]

    b_resnums = sorted({int(a["resnum"]) for a in b_al_atoms})
    n_res, c_res = b_resnums[0], b_resnums[-1]
    term_stats: dict[str, dict[str, Any]] = {}
    for label, rnum in (("N", n_res), ("C", c_res)):
        idxs = [i for i, a in enumerate(b_al_atoms) if int(a["resnum"]) == rnum]
        ca_pts = [b_al_atoms[i]["xyz"] for i in idxs if str(b_al_atoms[i]["atom"]).strip() == "CA"]
        term_ca = np.asarray(ca_pts[0] if ca_pts else b_al_atoms[idxs[0]]["xyz"], dtype=np.float64)
        rasa_mono = min(1.0, float(sasa_mono[idxs].sum()) / sasa_ref_max)
        rasa_cpx = min(1.0, float(sasa_cpx[idxs].sum()) / sasa_ref_max)
        d_gly = float(np.linalg.norm(term_ca - gly_cent_fb))
        geo_523 = compute_geodesic_surface_distance(geo_atoms, term_ca, n523_ca)
        term_ok = int(
            rasa_mono >= float(min_term_rasa)
            and rasa_cpx >= float(min_term_rasa)
            and d_gly <= float(max_d_term_glycent)
            and geo_523 >= 36.0
        )
        term_stats[label] = {
            "rasa_mono": round(rasa_mono, 4),
            "rasa_cpx": round(rasa_cpx, 4),
            "d_term_glycent": round(d_gly, 4),
            "geodesic_n523": round(geo_523, 4),
            "term_ok": term_ok,
        }

    best_term = min(
        ("N", "C"),
        key=lambda t: (
            -term_stats[t]["term_ok"],
            -(1 if term_stats[t]["geodesic_n523"] >= 36.0 else 0),
            term_stats[t]["d_term_glycent"],
        ),
    )
    bs = term_stats[best_term]
    sushi4_bsa = compute_m2_sushi4_bsa(b_al_atoms, full_bare_atoms, sushi4_range=FULL_BARE_S4_RANGE)
    return {
        "full_bare_clash_3A": int(c30),
        "full_bare_clash_25A": int(c25),
        "full_bare_s4_rmsd": round(float(s4_rmsd), 4),
        "a3g3f_glycan_clash_3A": int(gly_clash_3a),
        "min_dist_n624_nd2": round(min_dist_n624, 4),
        "sushi4_bsa": sushi4_bsa,
        "best_fusion_term": best_term,
        "term_rasa_mono": bs["rasa_mono"],
        "term_rasa_complex": bs["rasa_cpx"],
        "d_term_glycent": bs["d_term_glycent"],
        "geodesic_n523": bs["geodesic_n523"],
        "directed_term_ok": bs["term_ok"],
        "n_term_d_glycent": term_stats["N"]["d_term_glycent"],
        "n_term_geodesic_n523": term_stats["N"]["geodesic_n523"],
        "c_term_d_glycent": term_stats["C"]["d_term_glycent"],
        "c_term_geodesic_n523": term_stats["C"]["geodesic_n523"],
    }


def _dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Compute signed torsion dihedral angle in degrees for four 3D points."""
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1_n = np.linalg.norm(b1)
    if b1_n < 1e-8:
        return 0.0
    b1_u = b1 / b1_n
    v = b0 - np.dot(b0, b1_u) * b1_u
    w = b2 - np.dot(b2, b1_u) * b1_u
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1_u, v), w))
    return float(math.degrees(math.atan2(y, x)))


def _contiguous_run_lengths(seq: Sequence[str], target: str, min_len: int) -> list[int]:
    """Return lengths of contiguous runs of `target` with `length >= min_len`."""
    runs: list[int] = []
    cur = 0
    for code in seq:
        if code == target:
            cur += 1
        else:
            if cur >= min_len:
                runs.append(cur)
            cur = 0
    if cur >= min_len:
        runs.append(cur)
    return runs


def compute_globularity_metrics(atoms: Sequence[Mapping[str, Any]], chain_id: str = "B") -> dict[str, Any]:
    """Compute Rg_norm, multi-segment secondary structure count, and single-helix rod guard."""
    zero = {"rg": 0.0, "rg_norm": 0.0, "n_ss_segments": 0, "max_single_helix_frac": 0.0, "globularity_ok": 0}
    by_res: dict[int, dict[str, np.ndarray]] = {}
    for a in atoms:
        if str(a.get("chain")) != str(chain_id):
            continue
        if str(a.get("group", "ATOM")).strip().upper() != "ATOM":
            continue
        an = str(a.get("atom")).strip()
        if an in ("N", "CA", "C"):
            by_res.setdefault(int(a["resnum"]), {})[an] = np.asarray(a["xyz"], dtype=np.float64)

    resids = sorted(by_res)
    n_res = len(resids)
    if n_res < 10:
        return zero

    ca_pts = np.asarray([by_res[r]["CA"] for r in resids if "CA" in by_res[r]], dtype=np.float64)
    if len(ca_pts) < 10:
        return zero

    ca_cent = ca_pts.mean(axis=0)
    rg = float(np.sqrt(np.mean(np.sum((ca_pts - ca_cent) ** 2, axis=1))))
    rg_norm = rg / (float(n_res) ** 0.38)

    ss_codes: list[str] = []
    for idx, r in enumerate(resids):
        cur = by_res[r]
        if not all(k in cur for k in ("N", "CA", "C")):
            ss_codes.append("L")
            continue
        phi = (
            _dihedral_deg(by_res[resids[idx - 1]]["C"], cur["N"], cur["CA"], cur["C"])
            if idx > 0 and "C" in by_res[resids[idx - 1]]
            else -65.0
        )
        psi = (
            _dihedral_deg(cur["N"], cur["CA"], cur["C"], by_res[resids[idx + 1]]["N"])
            if idx + 1 < n_res and "N" in by_res[resids[idx + 1]]
            else -40.0
        )
        if -120.0 <= phi <= -25.0 and -80.0 <= psi <= 15.0:
            ss_codes.append("H")
        elif -175.0 <= phi <= -60.0 and (65.0 <= psi <= 180.0 or -180.0 <= psi <= -140.0):
            ss_codes.append("E")
        else:
            ss_codes.append("L")

    helix_runs = _contiguous_run_lengths(ss_codes, "H", 5)
    sheet_runs = _contiguous_run_lengths(ss_codes, "E", 3)
    n_ss_segments = len(helix_runs) + len(sheet_runs)
    max_single_helix_frac = (max(helix_runs) / float(n_res)) if helix_runs else 0.0
    glob_ok = int(rg_norm <= 2.70 and n_ss_segments >= 2 and max_single_helix_frac <= 0.55)
    return {
        "rg": round(rg, 4),
        "rg_norm": round(rg_norm, 4),
        "n_ss_segments": int(n_ss_segments),
        "max_single_helix_frac": round(max_single_helix_frac, 4),
        "globularity_ok": glob_ok,
    }


def build_shard_manifest(
    *,
    run_id: str,
    track: str,
    total_count: int,
    n_shards: int,
    base_seed: int,
    gpu_type: str = "L4",
    opt1b_frac: float = 0.70,
    shard_id_offset: int = 0,
) -> list[dict[str, Any]]:
    """Generate deterministic disjoint Colab VM shard manifest with unique seeds and session names."""
    if n_shards <= 0:
        raise ValueError("n_shards must be >= 1")
    if total_count < 0:
        raise ValueError("total_count must be >= 0")

    base_q, rem = divmod(int(total_count), int(n_shards))
    manifest: list[dict[str, Any]] = []
    offset = 0
    for idx in range(int(n_shards)):
        n_shard = base_q + (1 if idx < rem else 0)
        if n_shard == 0:
            continue
        eff_idx = idx + int(shard_id_offset)
        n_opt1b = int(round(n_shard * float(opt1b_frac))) if track == "m1" else 0
        n_opt1a = n_shard - n_opt1b if track == "m1" else 0
        manifest.append(
            {
                "shard_id": eff_idx,
                "session_name": f"{run_id}-{track}-s{eff_idx:02d}",
                "track": track,
                "gpu_type": gpu_type,
                "seed": int(base_seed) + idx * 100,
                "start_index": offset,
                "count": n_shard,
                "n_opt1b": n_opt1b,
                "n_opt1a": n_opt1a,
            }
        )
        offset += n_shard
    return manifest


def write_manifest_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
