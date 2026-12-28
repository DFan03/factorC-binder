#!/usr/bin/env python3
"""Build M2 Sushi3-4-5 steric-context crops from `full_bare_model.cif` (+ optional N624 core glycan).

Generates:
  1. `m2_sushi345_crop.cif` (bare `16.0 A` crop, `<= 255 aa`, `C_CRDGRP` on `N,CA,C,O`,
     `C_SEQ` on A, `C_HOT` on `589-592` [`SER614-GLU617`] + `605-608` [`PRO630-ARG633`]).
  2. `m2_sushi345_glycore_crop.cif` (`14.0 A` crop, `<= 220 aa` + `4`-sugar `N624` core
     `NAG-NAG-FUC-BMA` [`C..F`, `49` heavy atoms] grafted from `arm2_a3g3f_model.cif` onto
     `N624 = 599`, keeping total tokens `<= 355 <= 384`).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np

UNIPROT_TO_FULL_BARE_OFFSET = 25
FULL_BARE_LEN = 994
SUSHI4_RANGE = (549, 611)
ARM2_S4_RANGE = (139, 201)
SUSHI3_ANCHOR = 331  # UniProt LEU356
SUSHI5_ANCHOR = 671  # UniProt THR696
N523_FULL_BARE = 498
N624_FULL_BARE = 599
HOTSPOT_RESIDUES_FULL_BARE: tuple[int, ...] = (589, 590, 591, 592, 605, 606, 607, 608)
OPEN_HOTSPOT_RESIDUES_FULL_BARE: tuple[int, ...] = (592, 593, 594, 605, 607, 608)  # GLU617, THR618, VAL619, PRO630, PRO632, ARG633
CAVITY1_HOTSPOT_RESIDUES_FULL_BARE: tuple[int, ...] = (558, 559, 592, 607, 608, 609)  # GLU583, ASN584, GLU617, PRO632, ARG633, CYS634
POCKET1_VOID_CENTER: tuple[float, float, float] = (-7.9, -31.9, -5.1)
POCKET1_VOID_RADIUS_A: float = 28.0
POCKET1_HOTSPOTS_FULL_BARE: tuple[int, ...] = (359, 380, 381, 382, 552, 553, 556, 558, 606, 608)  # UniProt 384,405,406,407,577,578,581,583,631,633
POCKET4_VOID_CENTER: tuple[float, float, float] = (-17.9, -37.9, 8.9)
POCKET4_VOID_RADIUS_A: float = 27.0
POCKET4_HOTSPOTS_FULL_BARE: tuple[int, ...] = (558, 559, 587, 608, 610, 611, 613, 712, 713, 715)
# Wave-2 Pocket #4 hotspots: swap distal Sushi5 715 -> Sushi4 589 (SER614) to pull binder toward Sushi4/N624
POCKET4_WAVE2_HOTSPOTS_FULL_BARE: tuple[int, ...] = (558, 559, 587, 589, 608, 610, 611, 613, 712, 713)
POCKET4_HOTSPOT_PRESETS: dict[str, tuple[int, ...]] = {
    "wave1": POCKET4_HOTSPOTS_FULL_BARE,
    "wave2": POCKET4_WAVE2_HOTSPOTS_FULL_BARE,
}
LCCL_RANGE: tuple[int, int] = (305, 399)
LCCL_PATCH2_VOID_CENTER: tuple[float, float, float] = (-6.6, -28.0, -11.6)
LCCL_PATCH2_VOID_RADIUS_A: float = 26.0
LCCL_PATCH2_HOTSPOTS_FULL_BARE: tuple[int, ...] = (355, 357, 358, 359, 377, 379, 380, 381, 382, 385)
CORE_GLYCAN_CHAINS: tuple[str, ...] = ("C", "D", "E", "F")
FULL_A3G3F_GLYCAN_CHAINS: tuple[str, ...] = ("C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N")
A3G3F_COVALENT_BONDS: tuple[tuple[str, int | None, str, str, str, str, str], ...] = (
    # (ptnr1_chain, ptnr1_seq_or_None_for_nonpoly, ptnr1_atom, ptnr1_comp, ptnr2_chain, ptnr2_atom, ptnr2_comp)
    ("A", N624_FULL_BARE, "ND2", "ASN", "C", "C1", "NAG"),
    ("C", None, "O4", "NAG", "D", "C1", "NAG"),
    ("C", None, "O6", "NAG", "E", "C1", "FUC"),
    ("D", None, "O4", "NAG", "F", "C1", "BMA"),
    ("F", None, "O3", "BMA", "G", "C1", "MAN"),
    ("F", None, "O6", "BMA", "H", "C1", "MAN"),
    ("G", None, "O2", "MAN", "I", "C1", "NAG"),
    ("G", None, "O4", "MAN", "J", "C1", "NAG"),
    ("H", None, "O2", "MAN", "K", "C1", "NAG"),
    ("I", None, "O4", "NAG", "L", "C1", "GAL"),
    ("J", None, "O4", "NAG", "M", "C1", "GAL"),
    ("K", None, "O4", "NAG", "N", "C1", "GAL"),
)

AA3_TO_1: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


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


def parse_cif_atoms(cif_path: Path) -> list[dict[str, Any]]:
    """Parse heavy atoms from an mmCIF file."""
    lines = Path(cif_path).read_text(encoding="utf-8").splitlines()
    col_names: list[str] = []
    atoms: list[dict[str, Any]] = []
    in_atom_loop = False
    for raw in lines:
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
            chain = str(row.get("label_asym_id") or row.get("auth_asym_id") or "A").strip()
            seq_raw = row.get("label_seq_id") or row.get("auth_seq_id") or "1"
            if seq_raw in (".", "?"):
                seq_raw = row.get("auth_seq_id") or "1"
            resnum = int(seq_raw) if str(seq_raw).lstrip("-").isdigit() else 1
            comp = str(row.get("label_comp_id") or row.get("auth_comp_id") or "UNK").strip()
            atom = str(row.get("label_atom_id") or row.get("auth_atom_id") or "X").strip()
            group = str(row.get("group_PDB") or "ATOM").strip()
            b_iso = str(row.get("B_iso_or_equiv") or "50.0").strip()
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
                    "b_iso": b_iso,
                    "xyz": np.array(
                        [float(row["Cartn_x"]), float(row["Cartn_y"]), float(row["Cartn_z"])],
                        dtype=np.float64,
                    ),
                }
            )
        elif in_atom_loop and (s.startswith("#") or s.startswith("_")):
            in_atom_loop = False
    return atoms


def _kabsch_align(mob: np.ndarray, tgt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mc = mob.mean(axis=0)
    tc = tgt.mean(axis=0)
    h = (mob - mc).T @ (tgt - tc)
    u, _, vt = np.linalg.svd(h)
    d = np.linalg.det(vt.T @ u.T)
    rot = u @ np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0]) @ vt
    trans = tc - mc @ rot
    return rot, trans


def _to_runs(res_set: set[int]) -> list[tuple[int, int]]:
    runs: list[list[int]] = []
    for r in sorted(res_set):
        if not runs or r > runs[-1][1] + 1:
            runs.append([r, r])
        else:
            runs[-1][1] = r
    return [(a, b) for a, b in runs]


def select_sushi345_crop_residues(
    atoms: Sequence[dict[str, Any]],
    *,
    radius_a: float = 16.0,
    min_seg_len: int = 5,
    max_residues: int = 255,
    sushi4_range: tuple[int, int] = SUSHI4_RANGE,
    required_anchors: tuple[int, ...] = (SUSHI3_ANCHOR, SUSHI5_ANCHOR, N523_FULL_BARE),
) -> tuple[list[int], list[tuple[int, int]], dict[int, float]]:
    """Select `Sushi4` + `<= radius_a` neighbors as `>= min_seg_len` runs capped at `<= max_residues`."""
    res_coords: dict[int, list[np.ndarray]] = {}
    for a in atoms:
        if str(a["chain"]) == "A":
            res_coords.setdefault(int(a["resnum"]), []).append(a["xyz"])
    if not res_coords:
        raise ValueError("No Chain A residues found in full_bare_model.cif")

    max_res_id = max(res_coords)
    min_res_id = min(res_coords)
    s4_lo, s4_hi = sushi4_range
    s4_pts = [pt for r in range(s4_lo, s4_hi + 1) if r in res_coords for pt in res_coords[r]]
    if not s4_pts:
        raise ValueError(f"Sushi4 range {sushi4_range} missing from Chain A")
    s4_xyz = np.vstack(s4_pts)

    min_d: dict[int, float] = {}
    for r, pts in res_coords.items():
        p = np.vstack(pts)
        min_d[r] = float(np.linalg.norm(p[:, None, :] - s4_xyz[None, :, :], axis=-1).min())

    selected = {r for r, d in min_d.items() if d <= float(radius_a)} | set(range(s4_lo, s4_hi + 1))
    for req in required_anchors:
        if req in res_coords:
            selected.add(int(req))

    expanded: set[int] = set()
    for a, b in _to_runs(selected):
        lo, hi = a, b
        while (hi - lo + 1) < int(min_seg_len):
            if lo > min_res_id and (lo - 1) not in expanded:
                lo -= 1
            elif hi < max_res_id:
                hi += 1
            else:
                break
        for r in range(lo, hi + 1):
            if r in res_coords:
                expanded.add(r)

    runs = _to_runs(expanded)
    run_records: list[dict[str, Any]] = []
    req_set = set(required_anchors) | set(range(s4_lo, s4_hi + 1))
    for a, b in runs:
        r_span = set(range(a, b + 1))
        is_core = bool(r_span & req_set)
        d_min = min(min_d[r] for r in r_span)
        run_records.append(
            {
                "a": a,
                "b": b,
                "len": b - a + 1,
                "is_core": is_core,
                "min_dist_to_s4": d_min,
            }
        )

    total_len = sum(x["len"] for x in run_records)
    while total_len > int(max_residues):
        non_core = [x for x in run_records if not x["is_core"]]
        if not non_core:
            raise ValueError(
                f"Core segments alone exceed max_residues={max_residues}: total={total_len}"
            )
        worst = max(non_core, key=lambda x: (x["min_dist_to_s4"], -x["len"]))
        run_records.remove(worst)
        total_len -= worst["len"]

    run_records.sort(key=lambda x: x["a"])
    kept_runs = [(x["a"], x["b"]) for x in run_records]
    kept_res = [r for a, b in kept_runs for r in range(a, b + 1)]
    return kept_res, kept_runs, min_d


def select_void_centered_crop_residues(
    atoms: Sequence[dict[str, Any]],
    *,
    void_center: Sequence[float] = POCKET1_VOID_CENTER,
    void_radius_a: float = POCKET1_VOID_RADIUS_A,
    min_seg_len: int = 5,
    sushi4_range: tuple[int, int] = SUSHI4_RANGE,
    required_residues: Sequence[int] = POCKET1_HOTSPOTS_FULL_BARE,
) -> tuple[list[int], list[tuple[int, int]], dict[int, float]]:
    """Select all Chain A residues within `void_radius_a` of `void_center` union `Sushi4` + hotspots, expanded to `>= min_seg_len`."""
    res_coords: dict[int, list[np.ndarray]] = {}
    for a in atoms:
        if str(a["chain"]) == "A":
            res_coords.setdefault(int(a["resnum"]), []).append(a["xyz"])
    if not res_coords:
        raise ValueError("No Chain A residues found in full_bare_model.cif")

    center = np.asarray(void_center, dtype=np.float64)
    if center.shape != (3,):
        raise ValueError(f"void_center must have shape (3,), got {center.shape}")

    min_res_id = min(res_coords)
    max_res_id = max(res_coords)
    s4_lo, s4_hi = sushi4_range

    min_d_void: dict[int, float] = {}
    for r, pts in res_coords.items():
        p = np.vstack(pts)
        min_d_void[r] = float(np.linalg.norm(p - center[None, :], axis=-1).min())

    selected = {r for r, d in min_d_void.items() if d <= float(void_radius_a)}
    selected |= {r for r in range(s4_lo, s4_hi + 1) if r in res_coords}
    selected |= {int(r) for r in required_residues if int(r) in res_coords}

    expanded: set[int] = set()
    for a, b in _to_runs(selected):
        lo, hi = a, b
        while (hi - lo + 1) < int(min_seg_len):
            if lo > min_res_id and (lo - 1) not in expanded:
                lo -= 1
            elif hi < max_res_id:
                hi += 1
            else:
                break
        for r in range(lo, hi + 1):
            if r in res_coords:
                expanded.add(r)

    kept_runs = _to_runs(expanded)
    kept_res = [r for a, b in kept_runs for r in range(a, b + 1)]
    return kept_res, kept_runs, min_d_void


def graft_core_glycan_onto_full_bare(
    full_bare_atoms: Sequence[dict[str, Any]],
    arm2_atoms: Sequence[dict[str, Any]],
    *,
    chains: Sequence[str] = CORE_GLYCAN_CHAINS,
) -> list[dict[str, Any]]:
    """Project `arm2` N624 core glycan chains (`C..F`) into `full_bare` frame via Sushi4 CA alignment."""
    fb_ca = {
        int(a["resnum"]): a["xyz"]
        for a in full_bare_atoms
        if str(a["chain"]) == "A" and str(a["atom"]).strip() == "CA" and SUSHI4_RANGE[0] <= int(a["resnum"]) <= SUSHI4_RANGE[1]
    }
    a2_ca = {
        int(a["resnum"]): a["xyz"]
        for a in arm2_atoms
        if str(a["chain"]) == "A" and str(a["atom"]).strip() == "CA" and ARM2_S4_RANGE[0] <= int(a["resnum"]) <= ARM2_S4_RANGE[1]
    }
    fb_nums = list(range(SUSHI4_RANGE[0], SUSHI4_RANGE[1] + 1))
    a2_nums = list(range(ARM2_S4_RANGE[0], ARM2_S4_RANGE[1] + 1))
    rot, trans = _kabsch_align(
        np.asarray([a2_ca[r] for r in a2_nums], dtype=np.float64),
        np.asarray([fb_ca[r] for r in fb_nums], dtype=np.float64),
    )
    out: list[dict[str, Any]] = []
    for ch in chains:
        for a in arm2_atoms:
            if str(a["chain"]) == ch:
                ac = dict(a)
                ac["xyz"] = np.asarray(a["xyz"], dtype=np.float64) @ rot + trans
                ac["resnum"] = 1
                out.append(ac)
    return out


def _wrap_seq(seq: str, width: int = 80) -> str:
    return "\n".join(seq[i : i + width] for i in range(0, len(seq), width))


def write_annotated_m2_crop_cif(
    atoms: Sequence[dict[str, Any]],
    kept_res: Sequence[int],
    out_cif: Path,
    *,
    seg_min: int = 60,
    seg_max: int = 85,
    hotspot_res: Sequence[int] = HOTSPOT_RESIDUES_FULL_BARE,
    glycan_atoms: Sequence[dict[str, Any]] = (),
    inert_shell_aa: str | None = None,
) -> dict[str, Any]:
    """Write RFD4-compatible annotated mmCIF (`C_CRDGRP`, `C_SEQ`, `C_HOT`, `C_IDX`, `C_IDXGRP`).

    When `inert_shell_aa` (e.g. `"SER"`) is set, non-Sushi4 target residues (`r < 549 or r > 611`)
    are mutated to `inert_shell_aa` with only backbone `N,CA,C,O` atoms retained (`C_CRDGRP=1`,
    `C_SEQ=true`, `C_HOT=false`), while `Sushi4 (549..611)` retains 100% native sequence & hotspots.
    """
    inert_aa = str(inert_shell_aa).strip().upper() if inert_shell_aa else None
    if inert_aa is not None and inert_aa not in AA3_TO_1:
        raise ValueError(f"Unsupported inert_shell_aa={inert_shell_aa!r}; must be standard 3-letter AA")

    kept_set = set(int(r) for r in kept_res)
    hot_set = set(int(r) for r in hotspot_res)
    bb_names = {"N", "CA", "C", "O"}
    s4_lo, s4_hi = SUSHI4_RANGE

    raw_crop_atoms = [a for a in atoms if str(a["chain"]) == "A" and int(a["resnum"]) in kept_set]
    raw_crop_atoms.sort(key=lambda a: int(a["resnum"]))
    crop_atoms: list[dict[str, Any]] = []
    inert_res_seen: set[int] = set()
    for a in raw_crop_atoms:
        rnum = int(a["resnum"])
        an = str(a["atom"]).strip()
        is_shell = inert_aa is not None and not (s4_lo <= rnum <= s4_hi)
        if is_shell:
            if an not in bb_names:
                continue
            ac = dict(a)
            ac["comp"] = inert_aa
            crop_atoms.append(ac)
            inert_res_seen.add(rnum)
        else:
            crop_atoms.append(a)

    res_comp: dict[int, str] = {}
    for a in crop_atoms:
        res_comp.setdefault(int(a["resnum"]), str(a["comp"]).upper())
    ordered_res = sorted(res_comp)
    seq1 = "".join(AA3_TO_1.get(res_comp[r], "X") for r in ordered_res)
    exp_tag = f"{int(seg_min)}-{int(seg_max)}"

    glycan_chains = list(dict.fromkeys(str(a["chain"]) for a in glycan_atoms))
    glycan_chain_set = set(glycan_chains)
    glycan_entity_map = {ch: 3 + idx for idx, ch in enumerate(glycan_chains)}
    glycan_idxgrp_map = {ch: 0 for ch in glycan_chains}

    lines: list[str] = [
        f"data_{out_cif.name}",
        "#",
        f"_entry.id       {out_cif.name}",
        "_entry.author   neon",
        "#",
        "loop_",
        "_entity.id",
        "_entity.type",
        "_entity.pdbx_description",
        "1 polymer .",
        "2 polymer .",
    ]
    for ch in glycan_chains:
        lines.append(f"{glycan_entity_map[ch]} non-polymer .")
    lines.extend(
        [
            "#",
            "loop_",
            "_entity_poly.entity_id",
            "_entity_poly.type",
            "_entity_poly.nstd_linkage",
            "_entity_poly.nstd_monomer",
            "_entity_poly.pdbx_seq_one_letter_code",
            "_entity_poly.pdbx_seq_one_letter_code_can",
            "_entity_poly.pdbx_strand_id",
            "_entity_poly.pdbx_target_identifier",
            "1 polypeptide(L) no no",
            f";{_wrap_seq(seq1)}\n;",
            f";{_wrap_seq(seq1)}\n;",
            "A ?",
            "2 polypeptide(L) no yes X X B ?",
            "#",
            "loop_",
            "_entity_poly_seq.entity_id",
            "_entity_poly_seq.hetero",
            "_entity_poly_seq.mon_id",
            "_entity_poly_seq.num",
        ]
    )
    for r in ordered_res:
        lines.append(f"1 n {res_comp[r]:<4s} {r}")
    lines.append(f"2 n {exp_tag} 1")
    lines.extend(
        [
            "#",
            "loop_",
            "_chem_comp.id",
            "_chem_comp.name",
            "_chem_comp.type",
            "_chem_comp.formula",
            "_chem_comp.mon_nstd_parent_comp_id",
            "_chem_comp.pdbx_synonyms",
            "_chem_comp.formula_weight",
            f"{exp_tag} {exp_tag} NON-POLYMER ? ? ? ?",
        ]
    )
    for comp in sorted(set(res_comp.values())):
        lines.append(f"{comp} {comp} 'L-PEPTIDE LINKING' ? ? ? ?")
    glycan_comps = sorted({str(a["comp"]).upper() for a in glycan_atoms})
    for comp in glycan_comps:
        if comp == "FUC":
            ctype = "'L-SACCHARIDE, ALPHA LINKING'"
        elif comp == "MAN":
            ctype = "'D-SACCHARIDE, ALPHA LINKING'"
        else:
            ctype = "'D-SACCHARIDE, BETA LINKING'"
        lines.append(f"{comp} {comp} {ctype} ? ? ? ?")

    n_struct_conn = 0
    if glycan_atoms:
        active_bonds = [
            b
            for b in A3G3F_COVALENT_BONDS
            if b[4] in glycan_chain_set and (b[0] == "A" or b[0] in glycan_chain_set)
        ]
        if active_bonds:
            lines.extend(
                [
                    "#",
                    "loop_",
                    "_struct_conn.conn_type_id",
                    "_struct_conn.id",
                    "_struct_conn.pdbx_ptnr1_PDB_ins_code",
                    "_struct_conn.pdbx_ptnr1_label_alt_id",
                    "_struct_conn.pdbx_ptnr2_PDB_ins_code",
                    "_struct_conn.pdbx_ptnr2_label_alt_id",
                    "_struct_conn.pdbx_role",
                    "_struct_conn.pdbx_value_order",
                    "_struct_conn.ptnr1_auth_asym_id",
                    "_struct_conn.ptnr1_auth_seq_id",
                    "_struct_conn.ptnr1_label_asym_id",
                    "_struct_conn.ptnr1_label_atom_id",
                    "_struct_conn.ptnr1_label_comp_id",
                    "_struct_conn.ptnr1_label_seq_id",
                    "_struct_conn.ptnr1_symmetry",
                    "_struct_conn.ptnr2_auth_asym_id",
                    "_struct_conn.ptnr2_auth_seq_id",
                    "_struct_conn.ptnr2_label_asym_id",
                    "_struct_conn.ptnr2_label_atom_id",
                    "_struct_conn.ptnr2_label_comp_id",
                    "_struct_conn.ptnr2_label_seq_id",
                    "_struct_conn.ptnr2_symmetry",
                ]
            )
            for idx_b, (c1, seq1_id, a1, comp1, c2, a2, comp2) in enumerate(active_bonds, start=1):
                auth_s1 = str(seq1_id) if seq1_id is not None else "1"
                lbl_s1 = str(seq1_id) if seq1_id is not None else "."
                lines.append(
                    f"covale covale{idx_b} ? ? ? ? ? sing {c1} {auth_s1} {c1} {a1} {comp1} {lbl_s1} 1_555 "
                    f"{c2} 1 {c2} {a2} {comp2} . 1_555"
                )
            n_struct_conn = len(active_bonds)

    lines.extend(
        [
            "#",
            "loop_",
            "_atom_site.group_PDB",
            "_atom_site.type_symbol",
            "_atom_site.label_atom_id",
            "_atom_site.label_alt_id",
            "_atom_site.label_comp_id",
            "_atom_site.label_asym_id",
            "_atom_site.label_entity_id",
            "_atom_site.label_seq_id",
            "_atom_site.pdbx_PDB_ins_code",
            "_atom_site.auth_seq_id",
            "_atom_site.auth_comp_id",
            "_atom_site.auth_asym_id",
            "_atom_site.auth_atom_id",
            "_atom_site.id",
            "_atom_site.B_iso_or_equiv",
            "_atom_site.occupancy",
            "_atom_site.pdbx_formal_charge",
            "_atom_site.annotation_expsegmin_1_residue",
            "_atom_site.annotation_expsegmax_1_residue",
            "_atom_site.condition_sequence_1_residue",
            "_atom_site.condition_index_1_residue",
            "_atom_site.condition_hotspot_1_atom",
            "_atom_site.condition_index-group_1_token",
            "_atom_site.condition_CoordinateGroup_1_atom",
            "_atom_site.atom_array_index",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
            "_atom_site.pdbx_PDB_model_num",
        ]
    )

    n_crdgrp_bb = 0
    n_crdgrp_glycan = 0
    n_hot = 0
    hot_res_seen: set[int] = set()
    atom_idx = 0

    for a in crop_atoms:
        rnum = int(a["resnum"])
        comp = str(a["comp"]).upper()
        an = str(a["atom"]).strip()
        el = str(a["el"]).upper()
        is_bb = an in bb_names
        is_hot = (rnum in hot_set) and (el != "H") and (rnum not in inert_res_seen)
        crd_grp = 1 if is_bb else -1
        if is_bb:
            n_crdgrp_bb += 1
        if is_hot:
            n_hot += 1
            hot_res_seen.add(rnum)
        x, y, z = a["xyz"]
        lines.append(
            f"ATOM {el:<2s} {an:<4s} . {comp:<4s} A 1 {rnum:<4d} . {rnum:<4d} {comp:<4s} A {an:<4s} "
            f"{atom_idx:<5d} {a['b_iso']} 1.0 ? -1 -1 {comp} True {str(is_hot)} 0 {crd_grp} {atom_idx:<5d} "
            f"{x:.3f} {y:.3f} {z:.3f} 1"
        )
        atom_idx += 1

    lines.append(
        f"HETATM X UNK . {exp_tag} B 2 1 . 1 {exp_tag} B UNK "
        f"{atom_idx:<5d} nan 0.0 ? {int(seg_min)} {int(seg_max)} <M> True False 1 -1 {atom_idx:<5d} "
        "nan nan nan 1"
    )
    atom_idx += 1

    for a in glycan_atoms:
        ch = str(a["chain"])
        comp = str(a["comp"]).upper()
        an = str(a["atom"]).strip()
        el = str(a["el"]).upper()
        ent_id = glycan_entity_map[ch]
        idxgrp = glycan_idxgrp_map[ch]
        x, y, z = a["xyz"]
        n_crdgrp_glycan += 1
        lines.append(
            f"HETATM {el:<2s} {an:<4s} . {comp:<4s} {ch} {ent_id} 1 . 1 {comp:<4s} {ch} {an:<4s} "
            f"{atom_idx:<5d} {a['b_iso']} 1.0 ? -1 -1 {comp} True False {idxgrp} 1 {atom_idx:<5d} "
            f"{x:.3f} {y:.3f} {z:.3f} 1"
        )
        atom_idx += 1

    lines.append("#")

    out_cif.parent.mkdir(parents=True, exist_ok=True)
    out_cif.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "n_crop_residues": len(ordered_res),
        "n_crop_heavy_atoms": len(crop_atoms),
        "n_glycan_heavy_atoms": len(glycan_atoms),
        "n_glycan_chains": len(glycan_chains),
        "n_struct_conn_bonds": n_struct_conn,
        "n_crdgrp_bb_atoms": n_crdgrp_bb,
        "n_crdgrp_glycan_atoms": n_crdgrp_glycan,
        "n_hot_atoms": n_hot,
        "hot_residues_present": sorted(hot_res_seen),
        "inert_shell_aa": inert_aa,
        "n_inert_shell_residues": len(inert_res_seen),
        "seq1": seq1,
    }


def build_m2_sushi345_crop(
    full_bare_cif: Path,
    out_dir: Path,
    *,
    arm2_a3g3f_cif: Path | None = None,
    radius_a: float = 16.0,
    min_seg_len: int = 5,
    max_residues: int = 255,
    seg_min: int = 60,
    seg_max: int = 85,
    hotspot_res: Sequence[int] = HOTSPOT_RESIDUES_FULL_BARE,
    include_glycan_core: bool = False,
    include_full_glycan: bool = False,
    inert_shell_aa: str | None = None,
    max_total_tokens: int | None = None,
    void_center: Sequence[float] | None = None,
    void_radius_a: float | None = None,
    core_union_range: tuple[int, int] = SUSHI4_RANGE,
    stem: str = "m2_sushi345_crop",
) -> dict[str, Any]:
    """Build annotated M2 crop CIF, mapping JSON, and RFD4 YAML spec."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    atoms = parse_cif_atoms(Path(full_bare_cif))
    if void_center is not None:
        eff_void_r = float(void_radius_a if void_radius_a is not None else radius_a)
        kept_res, kept_runs, min_d = select_void_centered_crop_residues(
            atoms,
            void_center=void_center,
            void_radius_a=eff_void_r,
            min_seg_len=min_seg_len,
            sushi4_range=core_union_range,
            required_residues=hotspot_res,
        )
        omitted_lt_void = [r for r, d in min_d.items() if d < eff_void_r and r not in set(kept_res)]
        if omitted_lt_void:
            raise ValueError(
                f"Void-centered crop omitted {len(omitted_lt_void)} residues < {eff_void_r} A: {omitted_lt_void[:10]}"
            )
    else:
        kept_res, kept_runs, min_d = select_sushi345_crop_residues(
            atoms,
            radius_a=radius_a,
            min_seg_len=min_seg_len,
            max_residues=max_residues,
        )
        omitted_lt_void = []
    glycan_atoms: list[dict[str, Any]] = []
    if include_full_glycan:
        if arm2_a3g3f_cif is None:
            raise ValueError("arm2_a3g3f_cif is required when include_full_glycan=True")
        arm2_atoms = parse_cif_atoms(Path(arm2_a3g3f_cif))
        glycan_atoms = graft_core_glycan_onto_full_bare(
            atoms, arm2_atoms, chains=FULL_A3G3F_GLYCAN_CHAINS
        )
    elif include_glycan_core:
        if arm2_a3g3f_cif is None:
            raise ValueError("arm2_a3g3f_cif is required when include_glycan_core=True")
        arm2_atoms = parse_cif_atoms(Path(arm2_a3g3f_cif))
        glycan_atoms = graft_core_glycan_onto_full_bare(
            atoms, arm2_atoms, chains=CORE_GLYCAN_CHAINS
        )

    hot_list = [int(r) for r in hotspot_res]
    cif_path = out_dir / f"{stem}.cif"
    stats = write_annotated_m2_crop_cif(
        atoms,
        kept_res,
        cif_path,
        seg_min=seg_min,
        seg_max=seg_max,
        hotspot_res=hot_list,
        glycan_atoms=glycan_atoms,
        inert_shell_aa=inert_shell_aa,
    )
    total_tokens = int(stats["n_crop_residues"]) + int(stats["n_glycan_heavy_atoms"]) + int(seg_max)
    token_limit = max_total_tokens if max_total_tokens is not None else (384 if include_full_glycan else None)
    if token_limit is not None and total_tokens > int(token_limit):
        raise ValueError(
            f"Crop {stem} exceeds max_total_tokens={token_limit}: "
            f"{stats['n_crop_residues']} res + {stats['n_glycan_heavy_atoms']} gly + {seg_max} binder = {total_tokens}"
        )

    spec_path = out_dir / f"{stem}_spec.yaml"
    spec_path.write_text(
        f"{stem}:\n  input: {cif_path}\n  input_as_annotated_cif: true\n",
        encoding="utf-8",
    )

    mapping = {
        "source_cif": str(full_bare_cif),
        "crop_cif": str(cif_path),
        "spec_yaml": str(spec_path),
        "full_bare_len": FULL_BARE_LEN,
        "uniprot_offset": -UNIPROT_TO_FULL_BARE_OFFSET,
        "radius_a": float(radius_a),
        "min_seg_len": int(min_seg_len),
        "max_residues": int(max_residues),
        "include_glycan_core": bool(include_glycan_core or include_full_glycan),
        "include_full_glycan": bool(include_full_glycan),
        "binder_seg_range": [int(seg_min), int(seg_max)],
        "max_total_tokens_with_binder": total_tokens,
        "sushi4_full_bare_range": list(SUSHI4_RANGE),
        "sushi3_anchor_full_bare": SUSHI3_ANCHOR,
        "sushi5_anchor_full_bare": SUSHI5_ANCHOR,
        "n523_full_bare": N523_FULL_BARE,
        "n624_full_bare": N624_FULL_BARE,
        "hotspot_full_bare": hot_list,
        "hotspot_uniprot": [r + UNIPROT_TO_FULL_BARE_OFFSET for r in hot_list],
        "segments_full_bare": [[int(a), int(b)] for a, b in kept_runs],
        "kept_resids_full_bare": [int(r) for r in kept_res],
        "res_id_to_uniprot": {str(r): int(r) + UNIPROT_TO_FULL_BARE_OFFSET for r in kept_res},
        "anchors_min_dist_to_s4": {
            "331": round(min_d[SUSHI3_ANCHOR], 4) if SUSHI3_ANCHOR in min_d else None,
            "671": round(min_d[SUSHI5_ANCHOR], 4) if SUSHI5_ANCHOR in min_d else None,
            "498": round(min_d[N523_FULL_BARE], 4) if N523_FULL_BARE in min_d else None,
        },
        "selection_mode": "void_centered" if void_center is not None else "sushi4_radial",
        "void_center": [float(x) for x in void_center] if void_center is not None else None,
        "void_radius_a": float(void_radius_a if void_radius_a is not None else radius_a) if void_center is not None else None,
        "n_omitted_within_void_radius": len(omitted_lt_void),
        **stats,
    }
    map_path = out_dir / f"{stem}_map.json"
    map_path.write_text(json.dumps(mapping, indent=2) + "\n", encoding="utf-8")
    return mapping


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build M2 Sushi3-4-5 steric-context crops for RFD4.")
    ap.add_argument("--full-bare-cif", default="<HOME>/Desktop/protein-design/colab/inputs/full_bare_model.cif")
    ap.add_argument("--arm2-a3g3f-cif", default="<HOME>/Desktop/protein-design/colab/inputs/arm2_a3g3f_model.cif")
    ap.add_argument("--out-dir", default="<HOME>/Desktop/protein-design/colab/inputs")
    ap.add_argument("--radius-a", type=float, default=16.0)
    ap.add_argument("--min-seg-len", type=int, default=5)
    ap.add_argument("--max-residues", type=int, default=255)
    ap.add_argument("--seg-min", type=int, default=60)
    ap.add_argument("--seg-max", type=int, default=85)
    ap.add_argument("--open-seg-min", type=int, default=65)
    ap.add_argument("--open-seg-max", type=int, default=95)
    ap.add_argument("--cav1-seg-min", type=int, default=62)
    ap.add_argument("--cav1-seg-max", type=int, default=82)
    ap.add_argument("--p1-seg-min", type=int, default=70)
    ap.add_argument("--p1-seg-max", type=int, default=95)
    ap.add_argument("--p4-seg-min", type=int, default=70)
    ap.add_argument("--p4-seg-max", type=int, default=90)
    ap.add_argument(
        "--p4-hotspot-preset",
        choices=["wave1", "wave2"],
        default="wave1",
        help="Pocket #4 hotspot preset: wave1 (incl 715) or wave2 (swaps 715->589 SER614 toward Sushi4/N624).",
    )
    ap.add_argument(
        "--p4-wave2-hotspots",
        action="store_true",
        help="Shortcut for --p4-hotspot-preset wave2 (558,559,587,589,608,610,611,613,712,713).",
    )
    ap.add_argument("--lccl-seg-min", type=int, default=68)
    ap.add_argument("--lccl-seg-max", type=int, default=85)
    ap.add_argument("--inert-shell-aa", default=None, help="Optional 3-letter AA (e.g. SER) to mutate non-Sushi4 shell residues to backbone-only inert shell")
    ap.add_argument("--build-glycore", action="store_true", help="Also build m2_sushi345_glycore_crop.cif (14A<=220aa + N624 4-sugar core)")
    ap.add_argument("--open-patch", action="store_true", help="Also build m2_sushi345_glycore_open_crop.cif (open patch 592-594,605,607-608, 65-95aa)")
    ap.add_argument("--cavity1-fullgly", action="store_true", help="Also build m2_sushi345_fullgly_cavity1_crop.cif (10A<=156aa + all 12 A3G3F sugars + Cavity-1 hotspots, 62-82aa, <=384 tokens)")
    ap.add_argument("--cavity1-inert-shell", action="store_true", help="Also build m2_sushi345_fullgly_cavity1_inert_crop.cif (Cavity-1 full-12-sugar crop with non-Sushi4 shell set to SER backbone)")
    ap.add_argument("--pocket1-lccl-s4-fullgly", action="store_true", help="Also build m2_lccl_sushi4_fullgly_p1_crop.cif (void-centered R=28A LCCL+Sushi4 real_seq + all 12 A3G3F sugars, 70-95aa, 382<=384 tokens)")
    ap.add_argument("--pocket4-s4-s5-fullgly", action="store_true", help="Also build m2_s4_s5_fullgly_p4_crop.cif (void-centered R=27A Sushi4+Sushi5 Pocket #4 real_seq + all 12 A3G3F sugars, 70-90aa, 356<=384 tokens)")
    ap.add_argument("--lccl-patch2-fullgly", action="store_true", help="Also build m2_lccl_fullgly_p2_crop.cif (void-centered R=26A LCCL Patch #2_wide real_seq + all 12 A3G3F sugars, 68-85aa, 375<=384 tokens)")
    args = ap.parse_args(argv)

    m_bare = build_m2_sushi345_crop(
        Path(args.full_bare_cif),
        Path(args.out_dir),
        radius_a=args.radius_a,
        min_seg_len=args.min_seg_len,
        max_residues=args.max_residues,
        seg_min=args.seg_min,
        seg_max=args.seg_max,
        include_glycan_core=False,
        inert_shell_aa=args.inert_shell_aa,
        stem="m2_sushi345_crop",
    )
    print(
        f"Built {m_bare['crop_cif']}: {m_bare['n_crop_residues']} aa, "
        f"max_tokens={m_bare['max_total_tokens_with_binder']}, C_HOT={m_bare['n_hot_atoms']}"
    )
    if args.build_glycore:
        m_gly = build_m2_sushi345_crop(
            Path(args.full_bare_cif),
            Path(args.out_dir),
            arm2_a3g3f_cif=Path(args.arm2_a3g3f_cif),
            radius_a=14.0,
            min_seg_len=args.min_seg_len,
            max_residues=220,
            seg_min=args.seg_min,
            seg_max=args.seg_max,
            include_glycan_core=True,
            inert_shell_aa=args.inert_shell_aa,
            stem="m2_sushi345_glycore_crop",
        )
        print(
            f"Built {m_gly['crop_cif']}: {m_gly['n_crop_residues']} aa + "
            f"{m_gly['n_glycan_heavy_atoms']} core glycan atoms, "
            f"max_tokens={m_gly['max_total_tokens_with_binder']}, C_CRDGRP_gly={m_gly['n_crdgrp_glycan_atoms']}"
        )
    if args.open_patch:
        m_open = build_m2_sushi345_crop(
            Path(args.full_bare_cif),
            Path(args.out_dir),
            arm2_a3g3f_cif=Path(args.arm2_a3g3f_cif),
            radius_a=14.0,
            min_seg_len=args.min_seg_len,
            max_residues=220,
            seg_min=args.open_seg_min,
            seg_max=args.open_seg_max,
            hotspot_res=OPEN_HOTSPOT_RESIDUES_FULL_BARE,
            include_glycan_core=True,
            inert_shell_aa=args.inert_shell_aa,
            stem="m2_sushi345_glycore_open_crop",
        )
        print(
            f"Built {m_open['crop_cif']}: {m_open['n_crop_residues']} aa + "
            f"{m_open['n_glycan_heavy_atoms']} core glycan atoms, "
            f"max_tokens={m_open['max_total_tokens_with_binder']}, C_HOT={m_open['n_hot_atoms']}, hot_fb={m_open['hotspot_full_bare']}"
        )
    if args.cavity1_fullgly:
        m_cav1 = build_m2_sushi345_crop(
            Path(args.full_bare_cif),
            Path(args.out_dir),
            arm2_a3g3f_cif=Path(args.arm2_a3g3f_cif),
            radius_a=10.0,
            min_seg_len=args.min_seg_len,
            max_residues=156,
            seg_min=args.cav1_seg_min,
            seg_max=args.cav1_seg_max,
            hotspot_res=CAVITY1_HOTSPOT_RESIDUES_FULL_BARE,
            include_full_glycan=True,
            inert_shell_aa=args.inert_shell_aa,
            max_total_tokens=384,
            stem="m2_sushi345_fullgly_cavity1_crop",
        )
        print(
            f"Built {m_cav1['crop_cif']}: {m_cav1['n_crop_residues']} aa + "
            f"{m_cav1['n_glycan_heavy_atoms']} A3G3F atoms ({m_cav1['n_struct_conn_bonds']} bonds), "
            f"max_tokens={m_cav1['max_total_tokens_with_binder']}, C_HOT={m_cav1['n_hot_atoms']}, "
            f"inert_shell={m_cav1['inert_shell_aa']} ({m_cav1['n_inert_shell_residues']} res)"
        )
    if args.cavity1_inert_shell:
        m_cav1_in = build_m2_sushi345_crop(
            Path(args.full_bare_cif),
            Path(args.out_dir),
            arm2_a3g3f_cif=Path(args.arm2_a3g3f_cif),
            radius_a=10.0,
            min_seg_len=args.min_seg_len,
            max_residues=156,
            seg_min=args.cav1_seg_min,
            seg_max=args.cav1_seg_max,
            hotspot_res=CAVITY1_HOTSPOT_RESIDUES_FULL_BARE,
            include_full_glycan=True,
            inert_shell_aa=args.inert_shell_aa or "SER",
            max_total_tokens=384,
            stem="m2_sushi345_fullgly_cavity1_inert_crop",
        )
        print(
            f"Built {m_cav1_in['crop_cif']}: {m_cav1_in['n_crop_residues']} aa + "
            f"{m_cav1_in['n_glycan_heavy_atoms']} A3G3F atoms ({m_cav1_in['n_struct_conn_bonds']} bonds), "
            f"max_tokens={m_cav1_in['max_total_tokens_with_binder']}, C_HOT={m_cav1_in['n_hot_atoms']}, "
            f"inert_shell={m_cav1_in['inert_shell_aa']} ({m_cav1_in['n_inert_shell_residues']} res)"
        )
    if args.pocket1_lccl_s4_fullgly:
        m_p1 = build_m2_sushi345_crop(
            Path(args.full_bare_cif),
            Path(args.out_dir),
            arm2_a3g3f_cif=Path(args.arm2_a3g3f_cif),
            radius_a=POCKET1_VOID_RADIUS_A,
            min_seg_len=args.min_seg_len,
            max_residues=150,
            seg_min=args.p1_seg_min,
            seg_max=args.p1_seg_max,
            hotspot_res=POCKET1_HOTSPOTS_FULL_BARE,
            include_full_glycan=True,
            inert_shell_aa=None,  # real_seq ONLY per Track A-v3 §4.2
            max_total_tokens=384,
            void_center=POCKET1_VOID_CENTER,
            void_radius_a=POCKET1_VOID_RADIUS_A,
            stem="m2_lccl_sushi4_fullgly_p1_crop",
        )
        print(
            f"Built {m_p1['crop_cif']}: {m_p1['n_crop_residues']} aa ({len(m_p1['segments_full_bare'])} runs) + "
            f"{m_p1['n_glycan_heavy_atoms']} A3G3F atoms ({m_p1['n_struct_conn_bonds']} bonds), "
            f"max_tokens={m_p1['max_total_tokens_with_binder']}, C_HOT={m_p1['n_hot_atoms']}, "
            f"omitted_lt_28A={m_p1['n_omitted_within_void_radius']}, inert_shell={m_p1['inert_shell_aa']}"
        )
    if args.pocket4_s4_s5_fullgly:
        p4_preset = "wave2" if (args.p4_wave2_hotspots or args.p4_hotspot_preset == "wave2") else "wave1"
        p4_hotspots = POCKET4_HOTSPOT_PRESETS[p4_preset]
        m_p4 = build_m2_sushi345_crop(
            Path(args.full_bare_cif),
            Path(args.out_dir),
            arm2_a3g3f_cif=Path(args.arm2_a3g3f_cif),
            radius_a=POCKET4_VOID_RADIUS_A,
            min_seg_len=args.min_seg_len,
            max_residues=150,
            seg_min=args.p4_seg_min,
            seg_max=args.p4_seg_max,
            hotspot_res=p4_hotspots,
            include_full_glycan=True,
            inert_shell_aa=None,  # real_seq ONLY per Track A-v3B Spec
            max_total_tokens=384,
            void_center=POCKET4_VOID_CENTER,
            void_radius_a=POCKET4_VOID_RADIUS_A,
            core_union_range=SUSHI4_RANGE,
            stem="m2_s4_s5_fullgly_p4_crop",
        )
        print(
            f"Built {m_p4['crop_cif']} [{p4_preset}]: {m_p4['n_crop_residues']} aa ({len(m_p4['segments_full_bare'])} runs) + "
            f"{m_p4['n_glycan_heavy_atoms']} A3G3F atoms ({m_p4['n_struct_conn_bonds']} bonds), "
            f"max_tokens={m_p4['max_total_tokens_with_binder']}, C_HOT={m_p4['n_hot_atoms']}, "
            f"omitted_lt_27A={m_p4['n_omitted_within_void_radius']}, inert_shell={m_p4['inert_shell_aa']}"
        )
    if args.lccl_patch2_fullgly:
        m_lccl = build_m2_sushi345_crop(
            Path(args.full_bare_cif),
            Path(args.out_dir),
            arm2_a3g3f_cif=Path(args.arm2_a3g3f_cif),
            radius_a=LCCL_PATCH2_VOID_RADIUS_A,
            min_seg_len=args.min_seg_len,
            max_residues=150,
            seg_min=args.lccl_seg_min,
            seg_max=args.lccl_seg_max,
            hotspot_res=LCCL_PATCH2_HOTSPOTS_FULL_BARE,
            include_full_glycan=True,
            inert_shell_aa=None,  # real_seq ONLY per Track A-v3B Spec
            max_total_tokens=384,
            void_center=LCCL_PATCH2_VOID_CENTER,
            void_radius_a=LCCL_PATCH2_VOID_RADIUS_A,
            core_union_range=LCCL_RANGE,
            stem="m2_lccl_fullgly_p2_crop",
        )
        print(
            f"Built {m_lccl['crop_cif']}: {m_lccl['n_crop_residues']} aa ({len(m_lccl['segments_full_bare'])} runs) + "
            f"{m_lccl['n_glycan_heavy_atoms']} A3G3F atoms ({m_lccl['n_struct_conn_bonds']} bonds), "
            f"max_tokens={m_lccl['max_total_tokens_with_binder']}, C_HOT={m_lccl['n_hot_atoms']}, "
            f"omitted_lt_26A={m_lccl['n_omitted_within_void_radius']}, inert_shell={m_lccl['inert_shell_aa']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
