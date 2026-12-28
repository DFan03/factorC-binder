#!/usr/bin/env python3
"""Stage-2 Wave 3 (N624-G01) arm2-Native + bb05 Motif-Scaffolding Pipeline.

Implements Platinum's Wave 3 Dry-Run spec (`glyco_binders/docs/N624_glyco_wave3_plan.md`):
- Arm 3A: `arm2`-native balanced ~1:1 Sushi4 rim (163,164,187,188,191,192,193 -> 13 atoms)
  + proximal A3G0F stem (C,D,E -> 11 atoms) RFD4 step-30 H-bond beam (`6` unique BBs in dry-run).
- Arm 3B: Clash-free `bb05_p2_lmpnn2` interface-preserved motif scaffolding (`B25-66`, `B26-43`)
  grafted onto `arm2` with holo `A3G0F` glycan & `N624` rotamer (`0` clashes < 2.5 A), using RFD3
  dialect-2 + RFD4 motif scaffolding with automatic RFD3 fallback (`6` BBs in dry-run).
- Sequence design: Arm 3A (full LigandMPNN + pocket-preserved SolubleMPNN) & Arm 3B
  (`motif_fixed` LigandMPNN dynamically fixing `B26-43` + full LigandMPNN + pocket-preserved
  SolubleMPNN), strict 0-Cys/0-Pro/0-sequon/Ala<=0.25/HydroPatch<=5 + N:-2.5 sequon rescue.
- Evaluation: Direct 215-aa `arm2` AF3 O1 (`n_pos=189`) & O2 bare, `Sushi4`-sliced (`139-201`)
  rim/RMSD metrics, continuous soft CTLD/neck diagnostics (`rigid_neck_hv25`, `rigid_ctld_hv25`),
  GPU `tmol 0.2.0` (`asn_res_id=189`) + Python SC + Overath `ipSAE_min` + `E/dSASA*100` + decoys.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import n624_glyco_bench as gb  # noqa: E402
import n624_glyco_mc2 as mc2  # noqa: E402
import n624_glyco_phase1 as p1  # noqa: E402
import n624_glyco_physics as gp  # noqa: E402

LOG = logging.getLogger("n624_glyco_wave3")

# 215-aa arm2 (UniProt 436..650) domain boundaries (1-based)
ARM2_OFFSET = 435          # arm2_1based + 435 == UniProt numbering
ARM2_CTLD_HI = 129         # 1..129 = CTLD core (436..564)
ARM2_NECK_LO = 130         # 130..138 = CTLD-Sushi4 neck linker (565..573)
ARM2_NECK_HI = 138
ARM2_S4_LO = 139           # 139..201 = Sushi4 (574..636, 63 aa)
ARM2_S4_HI = 201
ARM2_N624_POS = 189        # Asn624 in 215-aa arm2 (574+51-1 = 624; 139+51-1 = 189)
S4_N624_POS = 51           # Asn624 in 63-aa Sushi4

# Arm 3A balanced ~1:1 hotspots (13 rim atoms : 11 proximal stem atoms)
ARM3A_RIM_RES: tuple[int, ...] = (163, 164, 187, 188, 191, 192, 193)  # UniProt 598,599,622,623,626,627,628
ARM3A_STEM_ATOMS: dict[str, tuple[str, ...]] = {
    "C": ("O7", "N2", "O3", "O6"),  # NAG1: 4 exposed polar atoms (excl glycosidic O4)
    "D": ("O7", "N2", "O3", "O6"),  # NAG2: 4 exposed polar atoms (excl glycosidic O4)
    "E": ("O2", "O3", "O4"),        # FUC:  3 exposed hydroxyls
}
BACKBONE_ATOMS = frozenset({"N", "CA", "C", "O", "OXT"})

# Arm 3B bb05 clash-free motif segments (1-based on 66-aa bb05_p2_lmpnn2 Chain B)
BB05_C25_66_RANGE: tuple[int, int] = (25, 66)
BB05_H26_43_RANGE: tuple[int, int] = (26, 43)
BB05_KEY_CONTACT_RES: tuple[int, ...] = (30, 31, 34, 35, 37, 38, 39)  # B26-43 primary S4+glycan contacts

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
AA1_TO_3 = {v: k for k, v in AA3_TO_1.items()}


# ---------------- 1. Pure-Python mmCIF Parsing & Kabsch Helpers ----------------
def parse_mmcif_heavy_atoms(cif_path: Path) -> list[dict[str, Any]]:
    """Parse non-H model-1 `_atom_site` records from an mmCIF file (zero external deps)."""
    cols: list[str] = []
    atoms: list[dict[str, Any]] = []
    in_atom = False
    for raw in cif_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw.strip()
        if s.startswith("_atom_site."):
            cols.append(s.split(".", 1)[1].split()[0])
            in_atom = True
        elif in_atom and (s.startswith("ATOM") or s.startswith("HETATM")):
            parts = s.split()
            if len(parts) < len(cols):
                continue
            d = dict(zip(cols, parts))
            if d.get("pdbx_PDB_model_num", "1") != "1":
                continue
            elem = (d.get("type_symbol") or "").strip().upper()
            if elem in ("H", "D"):
                continue
            ch = (d.get("auth_asym_id") or d.get("label_asym_id") or "").strip()
            rn_raw = d.get("auth_seq_id") or d.get("label_seq_id") or "0"
            rn = int(rn_raw) if rn_raw.lstrip("-").isdigit() else 0
            an = (d.get("auth_atom_id") or d.get("label_atom_id") or "").strip().strip('"')
            comp = (d.get("label_comp_id") or d.get("auth_comp_id") or "").strip().upper()
            grp = d.get("group_PDB", "ATOM").strip().upper()
            xyz = np.array(
                [float(d["Cartn_x"]), float(d["Cartn_y"]), float(d["Cartn_z"])],
                dtype=np.float64,
            )
            atoms.append({
                "group": grp,
                "chain": ch,
                "resnum": rn,
                "comp": comp,
                "atom": an,
                "elem": elem,
                "xyz": xyz,
            })
        elif in_atom and s.startswith("#") and atoms:
            break
    return atoms


def kabsch_align(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute rigid transform `(R, t, rmsd)` mapping `mobile @ R + t -> target`."""
    if mobile.shape != target.shape or mobile.shape[0] < 3:
        raise ValueError(f"Invalid Kabsch shapes: mobile={mobile.shape}, target={target.shape}")
    cm = mobile.mean(axis=0)
    ct = target.mean(axis=0)
    P = mobile - cm
    Q = target - ct
    U, _, Vt = np.linalg.svd(P.T @ Q)
    det_sign = -1.0 if np.linalg.det(Vt.T @ U.T) < 0 else 1.0
    R = U @ np.diag([1.0, 1.0, det_sign]) @ Vt
    t = ct - cm @ R
    aligned = mobile @ R + t
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - target) ** 2, axis=1))))
    return R, t, rmsd


def _pair_clash_count(coords_a: np.ndarray, coords_b: np.ndarray, cutoff: float = 2.5) -> int:
    if len(coords_a) == 0 or len(coords_b) == 0:
        return 0
    dm = np.linalg.norm(coords_a[:, None, :] - coords_b[None, :, :], axis=-1)
    return int((dm < cutoff).sum())


def _pair_contact_count(coords_a: np.ndarray, coords_b: np.ndarray, cutoff: float = 4.5) -> int:
    if len(coords_a) == 0 or len(coords_b) == 0:
        return 0
    dm = np.linalg.norm(coords_a[:, None, :] - coords_b[None, :, :], axis=-1)
    return int((dm <= cutoff).sum())


# ---------------- 2. Arm 3A: Balanced ~1:1 Rim + Stem RFD4 Builder ----------------
def select_arm3a_balanced_hotspots(
    atoms_or_cif: Path | Sequence[Mapping[str, Any]],
    *,
    rim_res: Sequence[int] = ARM3A_RIM_RES,
    stem_atoms_map: Mapping[str, Sequence[str]] = ARM3A_STEM_ATOMS,
    max_atoms_per_rim_res: int = 2,
) -> dict[str, Any]:
    """Select balanced ~1:1 Arm-3A hotspot atoms (~12-14 Sushi4 rim : ~10-12 proximal A3G0F stem)."""
    atoms = parse_mmcif_heavy_atoms(atoms_or_cif) if isinstance(atoms_or_cif, (str, Path)) else list(atoms_or_cif)
    hot_rim: list[tuple[str, int, str]] = []
    for rid in rim_res:
        sub = [a for a in atoms if a["chain"] == "A" and int(a["resnum"]) == int(rid)]
        if not sub:
            continue
        ca_atoms = [a for a in sub if a["atom"] == "CA"]
        ca_xyz = np.asarray(ca_atoms[0]["xyz"], dtype=np.float64) if ca_atoms else np.asarray(sub[0]["xyz"], dtype=np.float64)
        sc = [a for a in sub if a["atom"] not in BACKBONE_ATOMS]
        if sc:
            sc_sorted = sorted(
                sc,
                key=lambda a: (-float(np.linalg.norm(np.asarray(a["xyz"], dtype=np.float64) - ca_xyz)), a["atom"]),
            )
            for a in sc_sorted[:max_atoms_per_rim_res]:
                hot_rim.append(("A", int(rid), str(a["atom"])))
        elif ca_atoms:
            hot_rim.append(("A", int(rid), "CA"))

    hot_sugar: list[tuple[str, int, str]] = []
    for ch, want_names in stem_atoms_map.items():
        want_set = set(want_names)
        sub = [a for a in atoms if a["chain"] == ch and a["atom"] in want_set]
        sub.sort(key=lambda a: (int(a["resnum"]), a["atom"]))
        for a in sub:
            hot_sugar.append((str(ch), int(a["resnum"]), str(a["atom"])))

    return {
        "hot_rim": hot_rim,
        "hot_sugar": hot_sugar,
        "n_rim": len(hot_rim),
        "n_sugar": len(hot_sugar),
        "ratio": round(len(hot_rim) / max(len(hot_sugar), 1), 3),
    }


def build_arm3a_balanced_rfd4_cif(
    in_cif: Path,
    out_cif: Path,
    *,
    rim_res: Sequence[int] = ARM3A_RIM_RES,
    stem_atoms_map: Mapping[str, Sequence[str]] = ARM3A_STEM_ATOMS,
    seg_min: int = 60,
    seg_max: int = 100,
) -> dict[str, Any]:
    """Build dedicated Wave-3 Arm-3A RFD4 annotated mmCIF with balanced ~1:1 rim + stem hotspots.

    Does NOT modify `mc2._build_rfd4_composite_cif`.
    """
    import rfproteina.conditions  # noqa: F401
    from atomworks.enums import ChainType
    from atomworks.io import parse
    from atomworks.io.utils.annotator import ensure_annotations
    from atomworks.io.utils.atom_array_plus import as_atom_array_plus
    from atomworks.io.utils.io_utils import to_cif_file
    from atomworks.ml.conditions import C_CRD, C_IDX, C_SEQ
    from atomworks.ml.utils.expandable_segment import insert_expandable_segment
    from rfproteina.conditions import C_CRDGRP, C_HOT
    from rfproteina.conditions_reporting import sync_index_groups
    from rfproteina.utils.parse_presets import DISTILLATION

    hs = select_arm3a_balanced_hotspots(in_cif, rim_res=rim_res, stem_atoms_map=stem_atoms_map)
    hot_set = set(hs["hot_rim"]) | set(hs["hot_sugar"])

    out_cif.parent.mkdir(parents=True, exist_ok=True)
    parsed = parse(str(in_cif), config=DISTILLATION)
    aa = as_atom_array_plus(parsed["assemblies"]["1"][0])
    aa = insert_expandable_segment(
        aa, seg_min=seg_min, seg_max=seg_max, new_chain=True, new_chain_id="B", new_chain_type=ChainType.POLYPEPTIDE_L
    )
    ensure_annotations(aa, "is_protein", "is_ligand")

    target_prot = (aa.chain_id == "A") & aa.is_protein
    target_bb = target_prot & np.isin(aa.atom_name, ["N", "CA", "C", "O"]) & np.isfinite(aa.coord).all(axis=1)
    glycan_heavy = aa.is_ligand & (aa.element != "H") & np.isfinite(aa.coord).all(axis=1)

    C_SEQ.set_annotation_from_ground_truth(aa, target_prot | glycan_heavy)
    C_CRD.set_annotation_from_ground_truth(aa, glycan_heavy)
    crd_groups = np.full(aa.array_length(), -1, dtype=np.int64)
    crd_groups[target_bb] = 1
    crd_groups[glycan_heavy] = 0
    C_CRDGRP.set_annotation(aa, crd_groups)

    hot_mask = np.zeros(aa.array_length(), dtype=bool)
    for idx in range(aa.array_length()):
        key = (str(aa.chain_id[idx]), int(aa.res_id[idx]), str(aa.atom_name[idx]).strip())
        if key in hot_set:
            hot_mask[idx] = True
    C_HOT.set_annotation(aa, hot_mask)
    C_IDX.set_annotation(aa, np.ones(aa.array_length(), dtype=bool))
    sync_index_groups(aa, preserve_manual_edits=True)
    to_cif_file(aa, str(out_cif), save_standard_annotations=True, chain_disambiguation="chain_iid")
    hs["n_hot_annotated"] = int(hot_mask.sum())
    hs["out_cif"] = str(out_cif)
    LOG.info(
        "build_arm3a_balanced_rfd4_cif wrote %s (hot_rim=%d, hot_sugar=%d, ratio=%.2f, annotated=%d)",
        out_cif, hs["n_rim"], hs["n_sugar"], hs["ratio"], hs["n_hot_annotated"],
    )
    return hs


# ---------------- 3. Arm 3B: bb05 Holo Motif Graft + RFD3/RFD4 Specs ----------------
def _write_grafted_arm2_cif(
    arm2_cif: Path,
    out_cif: Path,
    *,
    a189_sc_coords: Mapping[str, np.ndarray],
    holo_gly_coords: Mapping[tuple[str, str], np.ndarray],
    motif_atoms: Sequence[Mapping[str, Any]],
) -> None:
    """Write grafted mmCIF registering Chain B consistently across `_entity`, `_entity_poly`, `_entity_poly_seq`, `_struct_asym`, and `_atom_site`.

    Preserves `_chem_comp`, `_struct_conn`, `_struct_conn_type`, `_pdbx_nonpoly_scheme` and strips
    stale AF3-only `_ma_*` & `_pdbx_poly_seq_scheme` blocks so `atomworks`/`RFD3`/`RFD4` parse cleanly.
    """
    raw_lines = arm2_cif.read_text(encoding="utf-8", errors="replace").splitlines()
    # Split into '#' delimited blocks
    blocks: list[list[str]] = []
    cur_blk: list[str] = []
    for ln in raw_lines:
        if ln.strip() == "#":
            if cur_blk:
                blocks.append(cur_blk)
                cur_blk = []
        else:
            cur_blk.append(ln)
    if cur_blk:
        blocks.append(cur_blk)

    # Pre-scan max entity_id & Chain A residue sequence from _atom_site
    max_entity_id = 1
    chain_a_seq_res: list[tuple[int, str]] = []
    seen_a_rn: set[int] = set()
    nonpoly_entities: list[tuple[int, str]] = []
    seen_np_ch: set[str] = set()
    for blk in blocks:
        hdrs = [x.strip() for x in blk if x.strip().startswith("_")]
        if any(h.startswith("_atom_site.") for h in hdrs):
            cols = [h.split(".", 1)[1].split()[0] for h in hdrs if h.startswith("_atom_site.")]
            imap = {c: i for i, c in enumerate(cols)}
            for ln in blk:
                s = ln.strip()
                if not (s.startswith("ATOM") or s.startswith("HETATM")):
                    continue
                parts = s.split()
                if len(parts) < len(cols):
                    continue
                eid_s = parts[imap["label_entity_id"]] if "label_entity_id" in imap else "1"
                eid = int(eid_s) if eid_s.isdigit() else 1
                if eid > max_entity_id:
                    max_entity_id = eid
                ch = parts[imap["auth_asym_id"] if "auth_asym_id" in imap else imap["label_asym_id"]]
                rn_s = parts[imap["auth_seq_id"] if "auth_seq_id" in imap else imap["label_seq_id"]]
                rn = int(rn_s) if rn_s.lstrip("-").isdigit() else 0
                comp = parts[imap["label_comp_id"] if "label_comp_id" in imap else imap["auth_comp_id"]]
                if ch == "A" and rn not in seen_a_rn:
                    seen_a_rn.add(rn)
                    chain_a_seq_res.append((rn, comp))
                elif ch not in ("A", "B") and ch not in seen_np_ch:
                    seen_np_ch.add(ch)
                    nonpoly_entities.append((eid, ch))
        elif any(h.startswith("_entity.id") for h in hdrs):
            cols = [h.split(".", 1)[1].split()[0] for h in hdrs if h.startswith("_entity.")]
            if "id" in cols:
                id_idx = cols.index("id")
                for ln in blk:
                    s = ln.strip()
                    if not s or s.startswith(("loop_", "_")):
                        continue
                    parts = s.split()
                    if len(parts) > id_idx and parts[id_idx].isdigit():
                        max_entity_id = max(max_entity_id, int(parts[id_idx]))

    b_entity_id = max_entity_id + 1
    b_res_map: dict[int, str] = {}
    for a in motif_atoms:
        rn = int(a["resnum"])
        if rn not in b_res_map:
            b_res_map[rn] = str(a["comp"])
    kept_b_res = sorted(b_res_map.items(), key=lambda x: x[0])  # [(auth_seq_id, comp), ...]
    res_to_label_seq = {rn: i for i, (rn, _) in enumerate(kept_b_res, 1)}

    has_entity = False
    has_entity_poly = False
    has_entity_poly_seq = False
    has_struct_asym = False

    def _emit_entity_row(cols: list[str], eid: int, etype: str) -> str:
        vals = []
        for c in cols:
            if c == "id":
                vals.append(str(eid))
            elif c == "type":
                vals.append(etype)
            elif c == "pdbx_description":
                vals.append(".")
            else:
                vals.append("?")
        return " ".join(vals)

    def _emit_poly_seq_row(cols: list[str], eid: int, num: int, comp: str) -> str:
        vals = []
        for c in cols:
            if c == "entity_id":
                vals.append(str(eid))
            elif c == "num":
                vals.append(str(num))
            elif c == "mon_id":
                vals.append(comp)
            elif c == "hetero":
                vals.append("n")
            else:
                vals.append("?")
        return " ".join(vals)

    def _emit_struct_asym_row(cols: list[str], eid: int, asym_id: str) -> str:
        vals = []
        for c in cols:
            if c == "entity_id":
                vals.append(str(eid))
            elif c == "id":
                vals.append(asym_id)
            else:
                vals.append("?")
        return " ".join(vals)

    out_blocks: list[list[str]] = []
    for blk in blocks:
        hdrs = [x.strip() for x in blk if x.strip().startswith("_")]
        first_hdr = hdrs[0] if hdrs else ""

        # Strip stale AF3-only _ma_* and _pdbx_poly_seq_scheme blocks
        if first_hdr.startswith("_ma_") or first_hdr.startswith("_pdbx_poly_seq_scheme."):
            continue

        if first_hdr.startswith("_entity."):
            has_entity = True
            cols = [h.split(".", 1)[1].split()[0] for h in hdrs if h.startswith("_entity.")]
            new_blk = list(blk)
            if not any(x.strip() == "loop_" for x in new_blk):
                # Convert single-row _entity block to loop_
                row_vals = {}
                for h in hdrs:
                    toks = h.split(None, 1)
                    row_vals[toks[0].split(".", 1)[1]] = toks[1].strip() if len(toks) > 1 else "?"
                new_blk = ["loop_"] + [f"_entity.{c}" for c in cols] + [" ".join(row_vals.get(c, "?") for c in cols)]
            new_blk.append(_emit_entity_row(cols, b_entity_id, "polymer"))
            out_blocks.append(new_blk)
            continue

        if first_hdr.startswith("_entity_poly."):
            has_entity_poly = True
            new_blk = [
                "loop_",
                "_entity_poly.entity_id",
                "_entity_poly.pdbx_strand_id",
                "_entity_poly.type",
                "1 A polypeptide(L)",
                f"{b_entity_id} B polypeptide(L)",
            ]
            out_blocks.append(new_blk)
            continue

        if first_hdr.startswith("_entity_poly_seq."):
            has_entity_poly_seq = True
            cols = [h.split(".", 1)[1].split()[0] for h in hdrs if h.startswith("_entity_poly_seq.")]
            new_blk = list(blk)
            for seq_idx, (_, comp) in enumerate(kept_b_res, 1):
                new_blk.append(_emit_poly_seq_row(cols, b_entity_id, seq_idx, comp))
            out_blocks.append(new_blk)
            continue

        if first_hdr.startswith("_struct_asym."):
            has_struct_asym = True
            cols = [h.split(".", 1)[1].split()[0] for h in hdrs if h.startswith("_struct_asym.")]
            new_blk = list(blk)
            if not any(x.strip() == "loop_" for x in new_blk):
                row_vals = {}
                for h in hdrs:
                    toks = h.split(None, 1)
                    row_vals[toks[0].split(".", 1)[1]] = toks[1].strip() if len(toks) > 1 else "?"
                new_blk = ["loop_"] + [f"_struct_asym.{c}" for c in cols] + [" ".join(row_vals.get(c, "?") for c in cols)]
            new_blk.append(_emit_struct_asym_row(cols, b_entity_id, "B"))
            out_blocks.append(new_blk)
            continue

        if first_hdr.startswith("_atom_site."):
            cols = [h.split(".", 1)[1].split()[0] for h in hdrs if h.startswith("_atom_site.")]
            imap = {c: i for i, c in enumerate(cols)}
            new_blk: list[str] = []
            max_atom_id = 0
            for ln in blk:
                s = ln.strip()
                if s.startswith("ATOM") or s.startswith("HETATM"):
                    parts = s.split()
                    if len(parts) >= len(cols):
                        aid = int(parts[imap["id"]]) if "id" in imap and parts[imap["id"]].isdigit() else 0
                        if aid > max_atom_id:
                            max_atom_id = aid
                        ch = parts[imap["auth_asym_id"] if "auth_asym_id" in imap else imap["label_asym_id"]]
                        rn_s = parts[imap["auth_seq_id"] if "auth_seq_id" in imap else imap["label_seq_id"]]
                        rn = int(rn_s) if rn_s.lstrip("-").isdigit() else 0
                        an = parts[imap["auth_atom_id"] if "auth_atom_id" in imap else imap["label_atom_id"]].strip('"')
                        new_xyz: np.ndarray | None = None
                        if ch == "A" and rn == ARM2_N624_POS and an in a189_sc_coords:
                            new_xyz = a189_sc_coords[an]
                        elif ch not in ("A", "B") and (ch, an) in holo_gly_coords:
                            new_xyz = holo_gly_coords[(ch, an)]
                        if new_xyz is not None:
                            parts[imap["Cartn_x"]] = f"{float(new_xyz[0]):.3f}"
                            parts[imap["Cartn_y"]] = f"{float(new_xyz[1]):.3f}"
                            parts[imap["Cartn_z"]] = f"{float(new_xyz[2]):.3f}"
                            new_blk.append(" ".join(parts))
                        else:
                            new_blk.append(ln)
                        continue
                new_blk.append(ln)

            # Append Chain B motif atoms cleanly
            cur_id = max_atom_id
            for a in motif_atoms:
                cur_id += 1
                xyz = np.asarray(a["xyz"], dtype=np.float64)
                vals: list[str] = []
                for c in cols:
                    if c == "group_PDB":
                        vals.append("ATOM")
                    elif c == "id":
                        vals.append(str(cur_id))
                    elif c == "type_symbol":
                        vals.append(str(a["elem"]))
                    elif c in ("label_atom_id", "auth_atom_id"):
                        vals.append(str(a["atom"]))
                    elif c == "label_alt_id":
                        vals.append(".")
                    elif c in ("label_comp_id", "auth_comp_id"):
                        vals.append(str(a["comp"]))
                    elif c in ("label_asym_id", "auth_asym_id"):
                        vals.append("B")
                    elif c == "label_entity_id":
                        vals.append(str(b_entity_id))
                    elif c == "label_seq_id":
                        vals.append(str(res_to_label_seq[int(a["resnum"])]))
                    elif c == "auth_seq_id":
                        vals.append(str(int(a["resnum"])))
                    elif c == "pdbx_PDB_ins_code":
                        vals.append("?")
                    elif c == "Cartn_x":
                        vals.append(f"{float(xyz[0]):.3f}")
                    elif c == "Cartn_y":
                        vals.append(f"{float(xyz[1]):.3f}")
                    elif c == "Cartn_z":
                        vals.append(f"{float(xyz[2]):.3f}")
                    elif c == "occupancy":
                        vals.append("1.00")
                    elif c == "B_iso_or_equiv":
                        vals.append("85.00")
                    elif c == "pdbx_PDB_model_num":
                        vals.append("1")
                    else:
                        vals.append("?")
                new_blk.append(" ".join(vals))
            out_blocks.append(new_blk)
            continue

        out_blocks.append(blk)

    # Synthesize missing entity/asym blocks cleanly for minimal CIF inputs (e.g. unit-test fixtures)
    synth_blocks: list[list[str]] = []
    if not has_entity:
        ent_blk = ["loop_", "_entity.id", "_entity.pdbx_description", "_entity.type", "1 . polymer"]
        for eid, _ in sorted(nonpoly_entities):
            ent_blk.append(f"{eid} . non-polymer")
        ent_blk.append(f"{b_entity_id} . polymer")
        synth_blocks.append(ent_blk)
    if not has_entity_poly:
        synth_blocks.append([
            "loop_", "_entity_poly.entity_id", "_entity_poly.pdbx_strand_id", "_entity_poly.type",
            "1 A polypeptide(L)", f"{b_entity_id} B polypeptide(L)",
        ])
    if not has_entity_poly_seq:
        ps_blk = ["loop_", "_entity_poly_seq.entity_id", "_entity_poly_seq.hetero", "_entity_poly_seq.mon_id", "_entity_poly_seq.num"]
        for seq_idx, (_, comp) in enumerate(sorted(chain_a_seq_res), 1):
            ps_blk.append(f"1 n {comp} {seq_idx}")
        for seq_idx, (_, comp) in enumerate(kept_b_res, 1):
            ps_blk.append(f"{b_entity_id} n {comp} {seq_idx}")
        synth_blocks.append(ps_blk)
    if not has_struct_asym:
        sa_blk = ["loop_", "_struct_asym.entity_id", "_struct_asym.id", "1 A"]
        for eid, ch in sorted(nonpoly_entities):
            sa_blk.append(f"{eid} {ch}")
        sa_blk.append(f"{b_entity_id} B")
        synth_blocks.append(sa_blk)

    if synth_blocks:
        # Insert synthesized metadata blocks right after data_ block (before _atom_site)
        insert_pos = 1 if (out_blocks and any(x.strip().startswith("data_") for x in out_blocks[0])) else 0
        out_blocks = out_blocks[:insert_pos] + synth_blocks + out_blocks[insert_pos:]

    out_text = "\n#\n".join("\n".join(b) for b in out_blocks) + "\n#\n"
    out_cif.parent.mkdir(parents=True, exist_ok=True)
    out_cif.write_text(out_text, encoding="utf-8")


def graft_bb05_motif_onto_arm2(
    arm2_cif: Path,
    bb05_cif: Path,
    out_c25_66: Path,
    out_h26_43: Path,
    *,
    max_rmsd: float = 1.0,
) -> dict[str, Any]:
    """Kabsch-graft clash-free `bb05` motif (`B25-66`, `B26-43`) + holo `A3G0F` glycan onto `215-aa arm2`.

    Aligns `bb05` 63-aa Sushi4 CA onto `arm2` 139..201 CA, then applies the tiny `A189:CA` anchor shift
    to `bb05`'s holo `A51` sidechain (`CB/CG/OD1/ND2`), holo `A3G0F` glycan (`C-K`), and kept Chain B
    motif so both peptide bonds (`A1-215`) and the `A189:CA-CB`/`ND2-C1` holo glycan pocket have 0 clashes.
    """
    arm2_atoms = parse_mmcif_heavy_atoms(arm2_cif)
    bb05_atoms = parse_mmcif_heavy_atoms(bb05_cif)

    arm2_s4_ca_atoms = sorted(
        [a for a in arm2_atoms if a["chain"] == "A" and ARM2_S4_LO <= a["resnum"] <= ARM2_S4_HI and a["atom"] == "CA"],
        key=lambda a: a["resnum"],
    )
    bb05_s4_ca_atoms = sorted(
        [a for a in bb05_atoms if a["chain"] == "A" and a["atom"] == "CA"],
        key=lambda a: a["resnum"],
    )
    if len(arm2_s4_ca_atoms) != 63 or len(bb05_s4_ca_atoms) != 63:
        raise ValueError(f"Expected 63 Sushi4 CA atoms, got arm2={len(arm2_s4_ca_atoms)}, bb05={len(bb05_s4_ca_atoms)}")

    R, t, rmsd = kabsch_align(
        np.array([a["xyz"] for a in bb05_s4_ca_atoms], dtype=np.float64),
        np.array([a["xyz"] for a in arm2_s4_ca_atoms], dtype=np.float64),
    )
    if rmsd >= max_rmsd:
        raise RuntimeError(f"bb05 -> arm2 Sushi4 Kabsch RMSD {rmsd:.3f} A >= {max_rmsd:.2f} A")

    a189_ca = next(a["xyz"] for a in arm2_atoms if a["chain"] == "A" and a["resnum"] == ARM2_N624_POS and a["atom"] == "CA")
    b51_ca = next(a["xyz"] @ R + t for a in bb05_atoms if a["chain"] == "A" and a["resnum"] == S4_N624_POS and a["atom"] == "CA")
    dshift = a189_ca - b51_ca

    # Grafted A189 sidechain + holo glycan C-K coordinates
    a189_sc_coords: dict[str, np.ndarray] = {}
    for a in bb05_atoms:
        if a["chain"] == "A" and a["resnum"] == S4_N624_POS and a["atom"] not in BACKBONE_ATOMS:
            a189_sc_coords[a["atom"]] = a["xyz"] @ R + t + dshift

    holo_gly_coords: dict[tuple[str, str], np.ndarray] = {}
    holo_gly_list: list[np.ndarray] = []
    for a in bb05_atoms:
        if a["chain"] not in ("A", "B"):
            c_new = a["xyz"] @ R + t + dshift
            holo_gly_coords[(a["chain"], a["atom"])] = c_new
            holo_gly_list.append(c_new)
    holo_gly_arr = np.array(holo_gly_list, dtype=np.float64)

    arm2_prot_all = np.array([a["xyz"] for a in arm2_atoms if a["chain"] == "A"], dtype=np.float64)
    arm2_prot_no189 = np.array([a["xyz"] for a in arm2_atoms if a["chain"] == "A" and a["resnum"] != ARM2_N624_POS], dtype=np.float64)
    holo_gly_clash_arm2 = _pair_clash_count(holo_gly_arr, arm2_prot_no189, cutoff=2.5)

    def _transform_segment(lo: int, hi: int) -> tuple[list[dict[str, Any]], int, int, str]:
        seg = [a for a in bb05_atoms if a["chain"] == "B" and lo <= a["resnum"] <= hi]
        out_seg: list[dict[str, Any]] = []
        for a in seg:
            out_seg.append({**a, "xyz": a["xyz"] @ R + t + dshift})
        seg_arr = np.array([a["xyz"] for a in out_seg], dtype=np.float64)
        c_prot = _pair_clash_count(seg_arr, arm2_prot_all, cutoff=2.5)
        c_gly = _pair_clash_count(seg_arr, holo_gly_arr, cutoff=2.5)
        ca_res = sorted([a for a in out_seg if a["atom"] == "CA"], key=lambda x: x["resnum"])
        seq = "".join(AA3_TO_1.get(a["comp"], "X") for a in ca_res)
        return out_seg, c_prot, c_gly, seq

    seg_c25, c25_prot, c25_gly, seq_c25 = _transform_segment(*BB05_C25_66_RANGE)
    seg_h26, h26_prot, h26_gly, seq_h26 = _transform_segment(*BB05_H26_43_RANGE)

    if c25_prot > 0 or c25_gly > 0 or h26_prot > 0 or h26_gly > 0 or holo_gly_clash_arm2 > 0:
        raise RuntimeError(
            f"Graft clash check failed: c25=(prot:{c25_prot},gly:{c25_gly}) "
            f"h26=(prot:{h26_prot},gly:{h26_gly}) gly_vs_arm2={holo_gly_clash_arm2}"
        )

    _write_grafted_arm2_cif(arm2_cif, out_c25_66, a189_sc_coords=a189_sc_coords, holo_gly_coords=holo_gly_coords, motif_atoms=seg_c25)
    _write_grafted_arm2_cif(arm2_cif, out_h26_43, a189_sc_coords=a189_sc_coords, holo_gly_coords=holo_gly_coords, motif_atoms=seg_h26)

    nd2_c1 = float(np.linalg.norm(a189_sc_coords["ND2"] - holo_gly_coords[("C", "C1")])) if ("ND2" in a189_sc_coords and ("C", "C1") in holo_gly_coords) else float("nan")
    ca_cb = float(np.linalg.norm(a189_ca - a189_sc_coords["CB"])) if "CB" in a189_sc_coords else float("nan")

    meta = {
        "kabsch_rmsd_A": round(rmsd, 4),
        "anchor_shift_A": round(float(np.linalg.norm(dshift)), 4),
        "ca_cb_dist_A": round(ca_cb, 3),
        "nd2_c1_dist_A": round(nd2_c1, 3),
        "c25_66_clash_prot": c25_prot,
        "c25_66_clash_gly": c25_gly,
        "h26_43_clash_prot": h26_prot,
        "h26_43_clash_gly": h26_gly,
        "holo_gly_clash_arm2": holo_gly_clash_arm2,
        "bb05_c25_66_len": len(seq_c25),
        "bb05_h26_43_len": len(seq_h26),
        "bb05_h26_43_seq": seq_h26,
        "out_c25_66": str(out_c25_66),
        "out_h26_43": str(out_h26_43),
    }
    LOG.info(
        "graft_bb05_motif_onto_arm2 OK: rmsd=%.3f A, shift=%.3f A, CA-CB=%.3f A, ND2-C1=%.3f A, clashes=0/0",
        rmsd, float(np.linalg.norm(dshift)), ca_cb, nd2_c1,
    )
    return meta


def build_arm3b_rfd3_specs(
    c25_66_cif: Path,
    h26_43_cif: Path,
    *,
    stem_hotspots: Mapping[str, Sequence[str]] = ARM3A_STEM_ATOMS,
    rim_res: Sequence[int] = ARM3A_RIM_RES,
) -> dict[str, Any]:
    """Build RFD3 dialect-2 specs for Arm 3B (`bb05_c25_66` & `bb05_h26_43`) on `arm2 + A3G0F`.

    `select_hotspots` targets strictly non-diffused Chain A Sushi4 rim + proximal stem sugars C,D,E
    (never Chain B motif residues, which are already fixed in `contig`).
    """
    all_chains = mc2.ALL_CHAINS_BY_GF["A3G0F"]
    stem_chs = mc2.STEM_FUC_CHAINS
    outer_chs = mc2.OUTER_CHAINS_BY_GF["A3G0F"]
    hot_dict: dict[str, str] = {f"{ch}1": ",".join(atoms) for ch, atoms in stem_hotspots.items()}
    for r_id in rim_res:
        hot_dict[f"A{int(r_id)}"] = "ALL"

    common = {
        "dialect": 2,
        "ligand": ",".join(f"{ch}1" for ch in all_chains),
        "infer_ori_strategy": "hotspots",
        "is_non_loopy": True,
        "select_hotspots": hot_dict,
        "select_partially_buried": {f"{ch}1": "ALL" for ch in stem_chs},
        "select_exposed": {f"{ch}1": "ALL" for ch in outer_chs},
    }
    return {
        "bb05_c25_66": {
            **common,
            "input": str(c25_66_cif),
            # atomworks numbers grafted Chain B via label_seq_id (1..42 = bb05 B25-66)
            "contig": "18-38,B1-42,/0,A1-215",
        },
        "bb05_h26_43": {
            **common,
            "input": str(h26_43_cif),
            # atomworks numbers grafted Chain B via label_seq_id (1..18 = bb05 B26-43)
            "contig": "18-36,B1-18,18-36,/0,A1-215",
        },
    }


def build_arm3b_rfd4_motif_cif(
    c25_66_cif: Path,
    out_cif: Path,
    *,
    seg_min: int = 18,
    seg_max: int = 38,
) -> dict[str, Any]:
    """Build experimental RFD4 motif-scaffolding CIF prepending 18-38 aa N-term onto `B25-66`.

    If `RFD4 v0.0.3` / `atomworks` rejects expandable N-terminal insertion on an existing chain,
    raises cleanly so the shell runner auto-routes those 2 BBs to RFD3 (`+1 bb05_c25_66`, `+1 bb05_h26_43`).
    """
    import rfproteina.conditions  # noqa: F401
    from atomworks.io import parse
    from atomworks.io.utils.annotator import ensure_annotations
    from atomworks.io.utils.atom_array_plus import as_atom_array_plus
    from atomworks.io.utils.io_utils import to_cif_file
    from atomworks.ml.conditions import C_CRD, C_IDX, C_SEQ
    from atomworks.ml.utils.expandable_segment import insert_expandable_segment
    from rfproteina.conditions import C_CRDGRP, C_HOT
    from rfproteina.conditions_reporting import sync_index_groups
    from rfproteina.utils.parse_presets import DISTILLATION

    hs = select_arm3a_balanced_hotspots(c25_66_cif)
    hot_set = set(hs["hot_rim"]) | set(hs["hot_sugar"])

    out_cif.parent.mkdir(parents=True, exist_ok=True)
    parsed = parse(str(c25_66_cif), config=DISTILLATION)
    aa = as_atom_array_plus(parsed["assemblies"]["1"][0])

    # Prepend expandable N-term segment (18-38 aa) directly before existing Chain B motif
    b_indices = np.where(aa.chain_id == "B")[0]
    if len(b_indices) == 0:
        raise ValueError(f"No Chain B motif found in {c25_66_cif}")
    aa = insert_expandable_segment(
        aa,
        seg_min=seg_min,
        seg_max=seg_max,
        new_chain=False,
        insert_before_idx=int(b_indices[0]),
    )
    ensure_annotations(aa, "is_protein", "is_ligand")

    target_prot = (aa.chain_id == "A") & aa.is_protein
    motif_prot = (aa.chain_id == "B") & aa.is_protein & np.isfinite(aa.coord).all(axis=1)
    fixed_bb = (target_prot | motif_prot) & np.isin(aa.atom_name, ["N", "CA", "C", "O"]) & np.isfinite(aa.coord).all(axis=1)
    glycan_heavy = aa.is_ligand & (aa.element != "H") & np.isfinite(aa.coord).all(axis=1)

    C_SEQ.set_annotation_from_ground_truth(aa, target_prot | motif_prot | glycan_heavy)
    C_CRD.set_annotation_from_ground_truth(aa, glycan_heavy)
    crd_groups = np.full(aa.array_length(), -1, dtype=np.int64)
    crd_groups[fixed_bb] = 1
    crd_groups[glycan_heavy] = 0
    C_CRDGRP.set_annotation(aa, crd_groups)

    hot_mask = np.zeros(aa.array_length(), dtype=bool)
    for idx in range(aa.array_length()):
        key = (str(aa.chain_id[idx]), int(aa.res_id[idx]), str(aa.atom_name[idx]).strip())
        if key in hot_set:
            hot_mask[idx] = True
    C_HOT.set_annotation(aa, hot_mask)
    C_IDX.set_annotation(aa, np.ones(aa.array_length(), dtype=bool))
    sync_index_groups(aa, preserve_manual_edits=True)
    to_cif_file(aa, str(out_cif), save_standard_annotations=True, chain_disambiguation="chain_iid")
    return {"out_cif": str(out_cif), "n_motif_atoms": int(motif_prot.sum()), "n_hot_annotated": int(hot_mask.sum())}


# ---------------- 4. Dynamic bb05 Motif Mapping & Wave 3 Sequence Design ----------------
def map_bb05_motif_positions(
    gen_chain_b_ca: np.ndarray,
    gen_seq: str,
    motif_ca: np.ndarray,
    motif_seq: str,
    *,
    max_rmsd: float = 2.0,
) -> dict[str, Any]:
    """Dynamically locate preserved `bb05` `B26-43` (18-aa) motif inside generated Chain B.

    Checks exact motif sequence match first; falls back to sliding-window CA Kabsch alignment.
    Returns 1-based `fixed_res_1based` list (or empty list if motif not preserved within `max_rmsd`).
    """
    m_len = len(motif_seq)
    g_len = len(gen_chain_b_ca)
    if m_len == 0 or g_len < m_len:
        return {"found": False, "start_1based": 0, "end_1based": 0, "fixed_res_1based": [], "match_mode": "none", "rmsd_A": float("nan")}

    # 1) Exact motif sequence match (fast & exact for RFD3 motif-scaffolded chains)
    idx = gen_seq.upper().find(motif_seq.upper())
    if idx >= 0 and idx + m_len <= g_len:
        _, _, rmsd = kabsch_align(gen_chain_b_ca[idx : idx + m_len], motif_ca)
        return {
            "found": True,
            "start_1based": idx + 1,
            "end_1based": idx + m_len,
            "fixed_res_1based": list(range(idx + 1, idx + m_len + 1)),
            "match_mode": "seq",
            "rmsd_A": round(rmsd, 4),
        }

    # 2) Sliding-window 3D CA Kabsch match (handles sequence-masked diffused outputs)
    best_rmsd = float("inf")
    best_i = -1
    for i in range(0, g_len - m_len + 1):
        _, _, rmsd = kabsch_align(gen_chain_b_ca[i : i + m_len], motif_ca)
        if rmsd < best_rmsd:
            best_rmsd = rmsd
            best_i = i
    if best_i >= 0 and best_rmsd <= max_rmsd:
        return {
            "found": True,
            "start_1based": best_i + 1,
            "end_1based": best_i + m_len,
            "fixed_res_1based": list(range(best_i + 1, best_i + m_len + 1)),
            "match_mode": "ca_rmsd",
            "rmsd_A": round(best_rmsd, 4),
        }
    return {
        "found": False,
        "start_1based": 0,
        "end_1based": 0,
        "fixed_res_1based": [],
        "match_mode": "none",
        "rmsd_A": round(best_rmsd, 4) if math.isfinite(best_rmsd) else float("nan"),
    }


def restore_motif_identities_in_pdb(
    src_pdb: Path,
    dst_pdb: Path,
    *,
    fixed_res_1based: Sequence[int],
    motif_seq: str,
) -> Path:
    """Restore target 3-letter residue identities onto Chain B `fixed_res_1based` before `motif_fixed` MPNN.

    When RFD3/RFD4 emits ALA/GLY-masked residues on a diffused backbone (`match_mode == "ca_rmsd"`),
    passing the raw PDB with `--fixed_residues` would freeze ALA/GLY instead of `motif_seq`.
    For mutated residues, keeps `{N, CA, C, O}` (for GLY) or `{N, CA, C, O, CB}` (for non-GLY)
    so LigandMPNN reads the exact target amino acid identity without stale sidechain geometry.
    """
    ordered_fixed = sorted(int(r) for r in fixed_res_1based)
    clean_motif = motif_seq.strip().upper()
    if len(ordered_fixed) != len(clean_motif):
        raise ValueError(f"fixed_res_1based len ({len(ordered_fixed)}) != motif_seq len ({len(clean_motif)})")
    target_aa3_by_res = {rn: AA1_TO_3[aa] for rn, aa in zip(ordered_fixed, clean_motif)}

    out_lines: list[str] = []
    serial = 0
    for ln in src_pdb.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith(("ATOM  ", "HETATM")):
            ch = ln[21:22]
            rn_s = ln[22:26].strip()
            if ln.startswith("ATOM  ") and ch == "B" and rn_s.lstrip("-").isdigit():
                rn = int(rn_s)
                if rn in target_aa3_by_res:
                    tgt_aa3 = target_aa3_by_res[rn]
                    cur_aa3 = ln[17:20].strip().upper()
                    an = ln[12:16].strip()
                    if cur_aa3 != tgt_aa3:
                        keep_atoms = {"N", "CA", "C", "O"} if tgt_aa3 == "GLY" else {"N", "CA", "C", "O", "CB"}
                        if an not in keep_atoms:
                            continue
                        ln = f"{ln[:17]}{tgt_aa3:>3s}{ln[20:]}"
            serial += 1
            out_lines.append(f"{ln[:6]}{serial:5d}{ln[11:]}")
        else:
            out_lines.append(ln)
    dst_pdb.parent.mkdir(parents=True, exist_ok=True)
    dst_pdb.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return dst_pdb


def compute_rigid_arm2_clash_diagnostics(pdb_path: Path) -> dict[str, int]:
    """Compute continuous soft clash diagnostics on a 215-aa arm2 complex PDB (never drops backbones!)."""
    arr = gp.load_structure_any(pdb_path)
    arr = arr[arr.element != "H"]
    a_prot = arr[(arr.chain_id == "A") & (~arr.hetero)]
    b_prot = arr[(arr.chain_id == "B") & (~arr.hetero)]
    neck = a_prot[(a_prot.res_id >= ARM2_NECK_LO) & (a_prot.res_id <= ARM2_NECK_HI)].coord
    ctld = a_prot[a_prot.res_id <= ARM2_CTLD_HI].coord
    b_hv = b_prot.coord
    neck_hv25 = _pair_clash_count(b_hv, neck, cutoff=2.5)
    ctld_hv25 = _pair_clash_count(b_hv, ctld, cutoff=2.5)
    return {
        "rigid_neck_hv25": neck_hv25,
        "rigid_ctld_hv25": ctld_hv25,
        "rigid_clash_ok": int(neck_hv25 == 0 and ctld_hv25 == 0),
    }


def _extract_chain_b_ca_from_pdb(pdb_path: Path) -> np.ndarray:
    arr = gp.load_structure_any(pdb_path)
    sub = arr[(arr.chain_id == "B") & (~arr.hetero) & (arr.atom_name == "CA")]
    return np.asarray(sub.coord, dtype=np.float64)


def cmd_wave3_prep(args: argparse.Namespace) -> int:
    """Prepare Arm 3A balanced RFD4 CIF + Arm 3B grafted `bb05` CIFs & RFD3/RFD4 specs."""
    run = Path(args.run)
    w3 = Path(args.out_dir)
    arm2_cif = Path(args.arm2_cif) if args.arm2_cif else (run / "targets" / "af3_out" / "arm2_a3g0f" / "arm2_a3g0f_model.cif")
    bb05_cif = (
        Path(args.bb05_cif)
        if args.bb05_cif
        else (
            run / "mc2" / "track2a" / "p2" / "af3_glyco_out"
            / "b_a3g0f_stem_fuc_bb05_s2_2_p1_lmpnn2_p2_lmpnn2"
            / "b_a3g0f_stem_fuc_bb05_s2_2_p1_lmpnn2_p2_lmpnn2_model.cif"
        )
    )
    w3.mkdir(parents=True, exist_ok=True)
    arm3a_dir = w3 / "arm3a_rfd4_beam"
    arm3b_dir = w3 / "arm3b_motif"
    arm3a_dir.mkdir(parents=True, exist_ok=True)
    arm3b_dir.mkdir(parents=True, exist_ok=True)

    # 1) Arm 3A balanced ~1:1 RFD4 CIF
    arm3a_meta = build_arm3a_balanced_rfd4_cif(arm2_cif, arm3a_dir / "arm2_a3g0f_balanced.cif")

    # 2) Arm 3B bb05 holo motif graft -> RFD3 dialect-2 specs
    c25_cif = arm3b_dir / "arm2_bb05_c25_66.cif"
    h26_cif = arm3b_dir / "arm2_bb05_h26_43.cif"
    graft_meta = graft_bb05_motif_onto_arm2(arm2_cif, bb05_cif, c25_cif, h26_cif)
    rfd3_specs = build_arm3b_rfd3_specs(c25_cif, h26_cif)
    (arm3b_dir / "arm3b_rfd3_specs.json").write_text(json.dumps(rfd3_specs, indent=2) + "\n", encoding="utf-8")

    # 3) Experimental Arm 3B RFD4 motif CIF (clean fallback flag if atomworks/RFD4 rejects)
    rfd4_motif_status = "OK"
    rfd4_motif_meta: dict[str, Any] = {}
    try:
        rfd4_motif_meta = build_arm3b_rfd4_motif_cif(c25_cif, arm3b_dir / "arm2_bb05_c25_66_rfd4.cif")
    except Exception as exc:
        rfd4_motif_status = f"FALLBACK_RFD3:{exc}"
        LOG.warning("Arm 3B RFD4 motif prep fell back to RFD3: %s", exc)
    (arm3b_dir / ".rfd4_motif_prep_status").write_text(rfd4_motif_status + "\n", encoding="utf-8")

    summary = {
        "arm3a": arm3a_meta,
        "arm3b_graft": graft_meta,
        "arm3b_rfd4_motif_status": rfd4_motif_status,
        "arm3b_rfd4_motif": rfd4_motif_meta,
    }
    (w3 / "wave3_prep_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    LOG.info("wave3_prep complete -> %s", w3 / "wave3_prep_summary.json")
    return 0


def cmd_wave3_seq_design(args: argparse.Namespace) -> int:
    """Design sequences for Arm 3A (6 BBs) & Arm 3B (6 BBs) and prep direct 215-aa `arm2 + A3G0F` O1 AF3 JSONs."""
    run = Path(args.run)
    w3 = Path(args.out_dir)
    arm2_seq = (run / "targets" / "arm2_436_650.fasta").read_text(encoding="utf-8").splitlines()[1].strip()
    if len(arm2_seq) != 215:
        raise ValueError(f"Expected 215-aa arm2 FASTA, got len={len(arm2_seq)}")
    msa_json = Path(args.msa_json)

    # Load bb05 H26-43 motif CA + seq for dynamic Arm 3B motif_fixed mapping
    h26_ref_cif = w3 / "arm3b_motif" / "arm2_bb05_h26_43.cif"
    h26_atoms = parse_mmcif_heavy_atoms(h26_ref_cif)
    h26_ca_atoms = sorted([a for a in h26_atoms if a["chain"] == "B" and a["atom"] == "CA"], key=lambda x: x["resnum"])
    motif_ca = np.array([a["xyz"] for a in h26_ca_atoms], dtype=np.float64)
    motif_seq = "".join(AA3_TO_1.get(a["comp"], "X") for a in h26_ca_atoms)

    pdbs_dir = w3 / "complex_pdbs"
    s4_pdbs_dir = w3 / "s4_design_pdbs"
    mpnn_dir = w3 / "mpnn"
    o1_in = w3 / "af3_o1_in"
    o1_in.mkdir(parents=True, exist_ok=True)

    n_arm3a = int(args.n_arm3a)
    n_c25 = int(args.n_arm3b_c25)
    n_h26 = int(args.n_arm3b_h26)
    n_rfd4_m = int(args.n_arm3b_rfd4)

    backbones: list[tuple[str, str, str, Path]] = []
    # Arm 3A: RFD4 balanced beam (deduped to 1 best CIF per unique replicate seed)
    a3a_sdir = w3 / "arm3a_rfd4_beam" / "out" / "inference_samples"
    if a3a_sdir.exists():
        picked_3a = mc2.dedup_rfd4_beam_cifs_by_rep(sorted(a3a_sdir.rglob("*_generated.cif")), quota=n_arm3a)
        for idx, cif in enumerate(picked_3a, 1):
            backbones.append(("arm3a_rfd4_beam", "balanced_1to1", f"w3a_bal_bb{idx:02d}", cif))

    # Arm 3B RFD4 motif (if generated cleanly; otherwise fallback BBs are in RFD3)
    a3b_rfd4_sdir = w3 / "arm3b_motif" / "rfd4_out" / "inference_samples"
    rfd4_m_picked: list[Path] = []
    if a3b_rfd4_sdir.exists() and n_rfd4_m > 0:
        rfd4_m_picked = sorted(a3b_rfd4_sdir.rglob("*_generated.cif"))[:n_rfd4_m]
        for idx, cif in enumerate(rfd4_m_picked, 1):
            backbones.append(("arm3b_motif", "rfd4_c25_66", f"w3b_rfd4m_bb{idx:02d}", cif))

    # If RFD4 motif yielded fewer than n_rfd4_m BBs, automatically top up RFD3 quotas
    shortfall = max(0, n_rfd4_m - len(rfd4_m_picked))
    q_c25 = n_c25 + (shortfall + 1) // 2
    q_h26 = n_h26 + shortfall // 2

    a3b_rfd3_out = w3 / "arm3b_motif" / "rfd3_out"
    if a3b_rfd3_out.exists():
        for key, sub_arm, q in (("bb05_c25_66", "rfd3_c25_66", q_c25), ("bb05_h26_43", "rfd3_h26_43", q_h26)):
            cifs = sorted(
                p for p in (list(a3b_rfd3_out.rglob(f"*{key}*.cif")) + list(a3b_rfd3_out.rglob(f"*{key}*.cif.gz")))
                if not p.name.endswith("_input.cif")
            )
            for idx, cif in enumerate(cifs[:q], 1):
                backbones.append(("arm3b_motif", sub_arm, f"w3b_{key}_bb{idx:02d}", cif))

    design_rows: list[dict[str, Any]] = []
    for arm, sub_arm, bb_id, cif_path in backbones:
        pdb_path = pdbs_dir / f"{bb_id}.pdb"
        s4_pdb_path = s4_pdbs_dir / f"{bb_id}.pdb"
        try:
            native_seq, bnd_len = p1._write_clean_complex_pdb_with_sugars(
                cif_path, pdb_path, expected_target_len=215, s4_crop_pdb=s4_pdb_path
            )
        except Exception as exc:
            LOG.warning("wave3_seq_design skip %s (%s): %s", bb_id, cif_path.name, exc)
            continue

        # Soft rigid-clash diagnostics (NEVER drop backbones!)
        rc_diag = compute_rigid_arm2_clash_diagnostics(pdb_path)
        all_b = list(range(1, bnd_len + 1))
        seen: set[str] = set()

        def _append_row(did: str, seq_trk: str, seq: str, v: Mapping[str, Any], mpnn_mode: str, m_range: str) -> None:
            design_rows.append({
                "campaign_id": "N624-G01",
                "cycle": "wave3",
                "arm": arm,
                "sub_arm": sub_arm,
                "target_glycoform": "A3G0F",
                "hotspot_mode": "BALANCED_1TO1" if arm == "arm3a_rfd4_beam" else "BB05_MOTIF",
                "source_backbone": bb_id,
                "sequence_track": seq_trk,
                "design_id": did,
                "binder_len": bnd_len,
                "sequence": seq,
                "cys_cnt": v["cys_cnt"],
                "pro_cnt": v["pro_cnt"],
                "sequon_cnt": v["sequon_cnt"],
                "n_predicted_structures": 0,
                "design_struct": str(s4_pdb_path),
                "complex_pdb": str(pdb_path),
                "track": "wave3_dryrun",
                "mpnn_mode": mpnn_mode,
                "max_hydropatch": v["max_hydropatch"],
                "motif_fixed_range": m_range,
                "rigid_neck_hv25": rc_diag["rigid_neck_hv25"],
                "rigid_ctld_hv25": rc_diag["rigid_ctld_hv25"],
                "rigid_clash_ok": rc_diag["rigid_clash_ok"],
            })

        if arm == "arm3b_motif":
            gen_b_ca = _extract_chain_b_ca_from_pdb(pdb_path)
            mmap = map_bb05_motif_positions(gen_b_ca, native_seq, motif_ca, motif_seq)
            fixed_motif = mmap["fixed_res_1based"]
            m_range = f"{mmap['start_1based']}-{mmap['end_1based']}({mmap['match_mode']},{mmap['rmsd_A']})" if mmap["found"] else "none"
            s1_packed_for_s2: Path | None = None
            s1_seq_for_s2: str | None = None

            # Track M1: motif_fixed LigandMPNN (1-2/BB fixing mapped B26-43, redesigning diffused scaffold)
            if fixed_motif:
                red_scaffold = [i for i in all_b if i not in set(fixed_motif)]
                if red_scaffold:
                    mfix_pdb = pdb_path
                    if mmap["match_mode"] == "ca_rmsd":
                        mfix_pdb = restore_motif_identities_in_pdb(
                            pdb_path,
                            mpnn_dir / "motif_fixed" / f"{bb_id}_motif_restored.pdb",
                            fixed_res_1based=fixed_motif,
                            motif_seq=motif_seq,
                        )
                    m_res = mc2._run_mpnn_with_sequon_rescue(
                        mfix_pdb, red_scaffold, mpnn_dir / "motif_fixed" / bb_id,
                        bnd_len=bnd_len, seen=seen, target_n=2,
                        model_type="ligand_mpnn", checkpoint=mc2.LIG_MPNN_WT,
                        fixed_res_1based=sorted(fixed_motif), n_samples=32, pack_side_chains=True,
                    )
                    for idx_m, (seq, v, packed_p, mmode) in enumerate(m_res, 1):
                        if s1_seq_for_s2 is None:
                            s1_seq_for_s2 = seq
                            s1_packed_for_s2 = packed_p
                        _append_row(f"{bb_id}_mfix_{idx_m}", "ligandmpnn", seq, v, f"motif_fixed_{mmode}", m_range)

            # Track S1: full LigandMPNN (1/BB)
            f_res = mc2._run_mpnn_with_sequon_rescue(
                pdb_path, all_b, mpnn_dir / "full" / bb_id,
                bnd_len=bnd_len, seen=seen, target_n=1,
                model_type="ligand_mpnn", checkpoint=mc2.LIG_MPNN_WT,
                n_samples=32, pack_side_chains=True,
            )
            for idx_f, (seq, v, packed_p, mmode) in enumerate(f_res, 1):
                if s1_seq_for_s2 is None:
                    s1_seq_for_s2 = seq
                    s1_packed_for_s2 = packed_p
                _append_row(f"{bb_id}_full_{idx_f}", "ligandmpnn", seq, v, mmode, m_range)

            # Track S2: pocket-preserved exterior SolubleMPNN (1/BB)
            if s1_seq_for_s2 is not None:
                src_s2 = s1_packed_for_s2 if s1_packed_for_s2 is not None else pdb_path
                pocket = mc2.pocket_res_1based_from_pdb(src_s2, cutoff=6.0)
                exterior = [i for i in all_b if i not in pocket]
                if exterior:
                    s2_pdb = mpnn_dir / "sol" / f"{bb_id}_pocket_preserved.pdb"
                    mc2.prepare_pocket_preserved_pdb(src_s2, s2_pdb, pocket_res_1based=pocket, new_seq=s1_seq_for_s2)
                    s2_res = mc2._run_mpnn_with_sequon_rescue(
                        s2_pdb, exterior, mpnn_dir / "sol" / bb_id,
                        bnd_len=bnd_len, seen=seen, target_n=1,
                        model_type="soluble_mpnn", checkpoint=mc2.SOL_MPNN_WT,
                        fixed_res_1based=sorted(pocket), n_samples=32,
                    )
                    for idx_s2, (seq, v, _, mmode) in enumerate(s2_res, 1):
                        _append_row(f"{bb_id}_sol_{idx_s2}", "hybrid_solmpnn", seq, v, mmode, m_range)
        else:
            # Arm 3A: 2 full LigandMPNN + 2 pocket-preserved exterior SolubleMPNN
            s1_res = mc2._run_mpnn_with_sequon_rescue(
                pdb_path, all_b, mpnn_dir / "full" / bb_id,
                bnd_len=bnd_len, seen=seen, target_n=2,
                model_type="ligand_mpnn", checkpoint=mc2.LIG_MPNN_WT,
                n_samples=32, pack_side_chains=True,
            )
            s1_kept: list[str] = []
            s1_packed: list[Path | None] = []
            for idx_s1, (seq, v, packed_p, mmode) in enumerate(s1_res, 1):
                s1_kept.append(seq)
                s1_packed.append(packed_p)
                _append_row(f"{bb_id}_s1_{idx_s1}", "ligandmpnn", seq, v, mmode, "none")

            if s1_kept:
                src_s2 = s1_packed[0] if s1_packed[0] is not None else pdb_path
                pocket = mc2.pocket_res_1based_from_pdb(src_s2, cutoff=6.0)
                exterior = [i for i in all_b if i not in pocket]
                if exterior:
                    s2_pdb = mpnn_dir / "sol" / f"{bb_id}_pocket_preserved.pdb"
                    mc2.prepare_pocket_preserved_pdb(src_s2, s2_pdb, pocket_res_1based=pocket, new_seq=s1_kept[0])
                    s2_res = mc2._run_mpnn_with_sequon_rescue(
                        s2_pdb, exterior, mpnn_dir / "sol" / bb_id,
                        bnd_len=bnd_len, seen=seen, target_n=2,
                        model_type="soluble_mpnn", checkpoint=mc2.SOL_MPNN_WT,
                        fixed_res_1based=sorted(pocket), n_samples=32,
                    )
                    for idx_s2, (seq, v, _, mmode) in enumerate(s2_res, 1):
                        _append_row(f"{bb_id}_s2_{idx_s2}", "hybrid_solmpnn", seq, v, mmode, "none")

    extra_cols = [
        "sub_arm", "hotspot_mode", "design_struct", "complex_pdb", "track",
        "mpnn_mode", "max_hydropatch", "motif_fixed_range",
        "rigid_neck_hv25", "rigid_ctld_hv25", "rigid_clash_ok",
    ]
    gb.write_tsv(w3 / "designs_wave3.tsv", design_rows, gb.LINEAGE_COLS + extra_cols)

    # Prep DIRECT 215-aa arm2 + A3G0F AF3 O1 JSONs (target_n624_1based = 189!)
    msa_opt = msa_json if msa_json.exists() else None
    for row in design_rows:
        did = str(row["design_id"]).lower()
        j = gb.build_af3_glyco_json(
            name=did,
            target_seq=arm2_seq,
            target_n624_1based=ARM2_N624_POS,
            glycoform="A3G0F",
            binder_seq=str(row["sequence"]),
            target_msa_json=msa_opt,
            seed=1,
        )
        (o1_in / f"{did}.json").write_text(json.dumps(j), encoding="utf-8")

    n_bbs = len({r["source_backbone"] for r in design_rows})
    LOG.info("wave3_seq_design wrote %d designs from %d/%d backbones (arm2 n_pos=%d)", len(design_rows), n_bbs, len(backbones), ARM2_N624_POS)
    return 0


# ---------------- 5. Direct 215-aa arm2 Scoring (Sushi4-Sliced RMSD & Rim) ----------------
def score_arm2_complex(
    sum_json: Path,
    conf_json: Path,
    cif_path: Path,
    *,
    design_s4_pdb: Path | None = None,
    bare: bool = False,
) -> dict[str, Any]:
    """Score a 215-aa `arm2` AF3 complex cleanly with `n_pos=189` and Sushi4-sliced (`139-201`) metrics."""
    sdata = json.loads(sum_json.read_text(encoding="utf-8"))
    cdata = json.loads(conf_json.read_text(encoding="utf-8"))
    iptms = gb.extract_af3_chain_iptms(sdata, bare=bare)

    # Compute ipSAE_min from token PAE
    tok_ch = cdata.get("token_chain_ids") or []
    pae = cdata.get("pae")
    t_idx = [i for i, c in enumerate(tok_ch) if c == "A"]
    b_idx = [i for i, c in enumerate(tok_ch) if c == "B"]
    g_idx = [i for i, c in enumerate(tok_ch) if c not in ("A", "B")]
    ips = gb.compute_ipsae_from_pae(pae, b_idx, t_idx, g_idx) if (pae is not None and b_idx and t_idx) else {
        "glyco_ipSAE_total": 0.0, "glyco_ipSAE_glycan": 0.0,
    }

    atoms = parse_mmcif_heavy_atoms(cif_path)
    a_prot = [a for a in atoms if a["chain"] == "A" and a["group"] == "ATOM"]
    b_prot = [a for a in atoms if a["chain"] == "B" and a["group"] == "ATOM"]
    gly = [a for a in atoms if a["chain"] not in ("A", "B")]

    # Slice Chain A into CTLD (1..129), Neck (130..138), and Sushi4 (139..201)
    s4_atoms = [a for a in a_prot if ARM2_S4_LO <= a["resnum"] <= ARM2_S4_HI]
    neck_xyz = np.array([a["xyz"] for a in a_prot if ARM2_NECK_LO <= a["resnum"] <= ARM2_NECK_HI], dtype=np.float64)
    ctld_xyz = np.array([a["xyz"] for a in a_prot if a["resnum"] <= ARM2_CTLD_HI], dtype=np.float64)
    b_xyz = np.array([a["xyz"] for a in b_prot], dtype=np.float64)

    def _to_gb_atoms(lst: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "chain_id": a["chain"],
                "res_id": int(a["resnum"]),
                "res_name": a["comp"],
                "atom_name": a["atom"],
                "element": a["elem"],
                "coord": tuple(float(x) for x in a["xyz"]),
            }
            for a in lst
        ]

    if bare:
        # Count Sushi4 & total bare contacts
        s4_xyz = np.array([a["xyz"] for a in s4_atoms], dtype=np.float64)
        return {
            "arm2_bare_ipTM": iptms["glyco_ipTM"],
            "arm2_bare_ipSAE": ips["glyco_ipSAE_total"],
            "bare_nc45": _pair_contact_count(s4_xyz, b_xyz, cutoff=4.5),
        }

    # Glyco interface metrics strictly against Sushi4 (139..201) + glycan
    gm = gb.compute_glycan_interface_metrics(_to_gb_atoms(s4_atoms), _to_gb_atoms(gly), _to_gb_atoms(b_prot))
    stereo = gb.check_glycan_stereochemistry(_to_gb_atoms(atoms), asn_res_id=ARM2_N624_POS, expected_n_sugars=9)

    # Sushi4-aligned core RMSD (aligning predicted arm2 139..201 CA -> design Sushi4 CA)
    s4_rmsd = float("nan")
    if design_s4_pdb is not None and design_s4_pdb.exists():
        try:
            d_arr = gp.load_structure_any(design_s4_pdb)
            d_arr = d_arr[(d_arr.element != "H") & (~d_arr.hetero)]
            d_a_ca = d_arr[(d_arr.chain_id == "A") & (d_arr.atom_name == "CA")]
            if len(d_a_ca) == 215:
                d_s4_ca = d_a_ca[(d_a_ca.res_id >= ARM2_S4_LO) & (d_a_ca.res_id <= ARM2_S4_HI)].coord
            else:
                d_s4_ca = d_a_ca.coord
            d_b_ca = d_arr[(d_arr.chain_id == "B") & (d_arr.atom_name == "CA")].coord

            p_s4_ca = np.array(
                [a["xyz"] for a in sorted([x for x in s4_atoms if x["atom"] == "CA"], key=lambda x: x["resnum"])],
                dtype=np.float64,
            )
            p_b_ca = np.array(
                [a["xyz"] for a in sorted([x for x in b_prot if x["atom"] == "CA"], key=lambda x: x["resnum"])],
                dtype=np.float64,
            )
            if len(p_s4_ca) == 63 and len(d_s4_ca) == 63 and len(p_b_ca) == len(d_b_ca) and len(p_b_ca) >= 3:
                R_al, t_al, _ = kabsch_align(p_s4_ca, np.asarray(d_s4_ca, dtype=np.float64))
                p_b_al = p_b_ca @ R_al + t_al
                s4_rmsd = float(np.sqrt(np.mean(np.sum((p_b_al - np.asarray(d_b_ca, dtype=np.float64)) ** 2, axis=1))))
        except Exception:
            s4_rmsd = float("nan")

    return {
        "glyco_stereo_ok": int(stereo["glyco_stereo_ok"]),
        "arm2_glyco_ipTM": iptms["glyco_ipTM"],
        "glyco_binder_vs_target_iptm": iptms["glyco_binder_vs_target_iptm"],
        "glyco_binder_vs_glycan_iptm": iptms["glyco_binder_vs_glycan_iptm"],
        "glyco_ipSAE_total": ips["glyco_ipSAE_total"],
        "glyco_ipSAE_glycan": ips["glyco_ipSAE_glycan"],
        "sushi4_aligned_core_rmsd": round(s4_rmsd, 4) if math.isfinite(s4_rmsd) else "",
        "glycan_contacts_45": gm["glycan_contacts_45"],
        "n_sugars_contacted": gm["n_sugars_contacted"],
        "glycan_hbonds_35": gm["glycan_hbonds_35"],
        "ch_pi_contacts": gm["ch_pi_contacts"],
        "unsat_buried_stem_polars": gm["unsat_buried_stem_polars"],
        "glycan_delta_rasa": round(float(gm["glycan_delta_rasa"]), 3),
        "sushi4_rim_residues": gm["sushi4_rim_residues"],
        "sushi4_rim_atoms": gm["sushi4_rim_atoms"],
        "arm2_neck_contacts": _pair_contact_count(b_xyz, neck_xyz, cutoff=4.5),
        "arm2_ctld_contacts": _pair_contact_count(b_xyz, ctld_xyz, cutoff=4.5),
    }


def cmd_wave3_score_arm2(args: argparse.Namespace) -> int:
    """Score a directory of 215-aa `arm2` AF3 outputs (`--bare` for O2)."""
    des_rows = gb.read_tsv(Path(args.designs_tsv))
    af3_dir = Path(args.af3_dir)
    bare = bool(args.bare)
    out_rows: list[dict[str, Any]] = []
    for r in des_rows:
        did = r["design_id"]
        res = gb.resolve_af3_run_files(af3_dir, did, bare=bare)
        if res is None:
            LOG.warning("wave3_score_arm2 missing AF3 output for %s (bare=%s)", did, bare)
            continue
        ds_p = Path(r["design_struct"]) if r.get("design_struct") else None
        sc = score_arm2_complex(res[0], res[1], res[2], design_s4_pdb=ds_p, bare=bare)
        row = dict(r)
        row.update(sc)
        out_rows.append(row)
    gb.write_tsv(Path(args.out_tsv), out_rows)
    LOG.info("wave3_score_arm2 wrote %d rows to %s (bare=%s)", len(out_rows), args.out_tsv, bare)
    return 0


def cmd_wave3_prep_o2(args: argparse.Namespace) -> int:
    """Select top `total_k` (default 16, >= `min_per_arm` = 6 per arm) from arm2 O1 and prep 215-aa arm2 bare O2 JSONs."""
    run = Path(args.run)
    arm2_seq = (run / "targets" / "arm2_436_650.fasta").read_text(encoding="utf-8").splitlines()[1].strip()
    o1_rows = gb.read_tsv(Path(args.o1_tsv))
    msa_json = Path(args.msa_json)
    total_k = int(args.total_k)
    min_per_arm = int(args.min_per_arm)

    def _rank_key(r: Mapping[str, Any]) -> tuple[float, float]:
        g = float(r.get("arm2_glyco_ipTM") or 0.0)
        c45 = int(float(r.get("glycan_contacts_45") or 0))
        return (g + (0.05 if c45 >= 5 else 0.0), float(r.get("glyco_ipSAE_total") or 0.0))

    by_arm: dict[str, list[dict[str, str]]] = {}
    for r in o1_rows:
        by_arm.setdefault(r.get("arm", "unknown"), []).append(r)

    chosen: list[dict[str, str]] = []
    chosen_ids: set[str] = set()
    for arm_rows in by_arm.values():
        arm_rows.sort(key=_rank_key, reverse=True)
        for r in arm_rows[:min_per_arm]:
            chosen.append(r)
            chosen_ids.add(r["design_id"])

    rest = [r for r in o1_rows if r["design_id"] not in chosen_ids]
    rest.sort(key=_rank_key, reverse=True)
    for r in rest:
        if len(chosen) >= total_k:
            break
        chosen.append(r)
        chosen_ids.add(r["design_id"])

    chosen.sort(key=_rank_key, reverse=True)
    gb.write_tsv(Path(args.out_tsv), chosen)

    o2_in = Path(args.o2_in_dir)
    o2_in.mkdir(parents=True, exist_ok=True)
    msa_opt = msa_json if msa_json.exists() else None
    for r in chosen:
        did = str(r["design_id"]).lower()
        j = gb.build_af3_glyco_json(
            name=f"{did}_bare",
            target_seq=arm2_seq,
            target_n624_1based=ARM2_N624_POS,
            glycoform=None,
            binder_seq=str(r["sequence"]),
            target_msa_json=msa_opt,
            seed=1,
        )
        (o2_in / f"{did}_bare.json").write_text(json.dumps(j), encoding="utf-8")

    LOG.info("wave3_prep_o2 selected %d designs into %s", len(chosen), o2_in)
    return 0


def _write_arm2_reglyco_pdbs(designs: Sequence[Mapping[str, Any]], o1_dir: Path, rg_dir: Path) -> int:
    """Write clean Chain A (436..650, offset=+435) + Chain B (1..L) PDBs for `reglyco_score.py --site A:624`."""
    import biotite.structure as bs

    rg_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for r in designs:
        did = str(r["design_id"])
        res = gb.resolve_af3_run_files(o1_dir, did, bare=False)
        if res is None:
            continue
        arr = gp.load_structure_any(res[2])
        arr = arr[(arr.element != "H") & (~arr.hetero) & ((arr.chain_id == "A") | (arr.chain_id == "B"))]
        lines: list[str] = []
        serial = 0
        for ch, offset in (("A", ARM2_OFFSET), ("B", 0)):
            sub = arr[arr.chain_id == ch]
            starts = bs.get_residue_starts(sub, add_exclusive_stop=True)
            for r_i, (s0, s1) in enumerate(zip(starts[:-1], starts[1:]), 1):
                for k in range(s0, s1):
                    serial += 1
                    an = str(sub.atom_name[k]).strip()
                    an_f = f" {an:<3s}" if len(an) < 4 else an[:4]
                    rn = str(sub.res_name[k]).strip()[:3]
                    el = str(sub.element[k]).strip().upper()[:2]
                    x, y, z = sub.coord[k]
                    lines.append(
                        f"ATOM  {serial:5d} {an_f} {rn:>3s} {ch}{r_i + offset:4d}    "
                        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 50.00          {el:>2s}"
                    )
            lines.append("TER")
        lines.append("END")
        (rg_dir / f"{did}.pdb").write_text("\n".join(lines) + "\n", encoding="utf-8")
        written += 1
    return written


def cmd_wave3_prep_top_eval(args: argparse.Namespace) -> int:
    """Select top `top_k` (default 8, >=2/arm) from paired arm2 O1+O2 and prep mono, N523/N767 decoys, & ReGlyco."""
    w3 = Path(args.out_dir)
    o1_rows = gb.read_tsv(Path(args.o1_tsv))
    o2_map = {r["design_id"]: r for r in gb.read_tsv(Path(args.o2_tsv))}
    msa_json = Path(args.msa_json)
    top_k = int(args.top_k)

    paired: list[dict[str, Any]] = []
    for r1 in o1_rows:
        did = r1["design_id"]
        if did not in o2_map:
            continue
        r2 = o2_map[did]
        g = float(r1.get("arm2_glyco_ipTM") or 0.0)
        b = float(r2.get("arm2_bare_ipTM") or 0.0)
        d = g - b
        row = dict(r1)
        row["arm2_bare_ipTM"] = f"{b:.4f}"
        row["arm2_delta_ipTM"] = f"{d:.4f}"
        paired.append(row)

    def _sel_key(r: Mapping[str, Any]) -> tuple[int, float]:
        g = float(r.get("arm2_glyco_ipTM") or 0.0)
        d = float(r.get("arm2_delta_ipTM") or 0.0)
        return (int(g >= 0.35), d + 0.5 * g)

    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in paired:
        by_arm.setdefault(r.get("arm", "unknown"), []).append(r)

    chosen: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for arm_rows in by_arm.values():
        arm_rows.sort(key=_sel_key, reverse=True)
        for r in arm_rows[:2]:
            chosen.append(r)
            seen_ids.add(r["design_id"])
    rest = [r for r in paired if r["design_id"] not in seen_ids]
    rest.sort(key=_sel_key, reverse=True)
    for r in rest:
        if len(chosen) >= top_k:
            break
        chosen.append(r)
        seen_ids.add(r["design_id"])
    chosen.sort(key=_sel_key, reverse=True)

    gb.write_tsv(w3 / "top_eval.tsv", chosen)

    mono_in = w3 / "af3_mono_in"
    decoy_in = w3 / "af3_decoy_in"
    mono_in.mkdir(parents=True, exist_ok=True)
    decoy_in.mkdir(parents=True, exist_ok=True)

    decoy_seqs: dict[str, tuple[str, int]] = {}
    if msa_json.exists():
        for dtag, (lo, hi, n_uniprot) in mc2.DECOY_SITES.items():
            d_seq = p1._extract_subseq_from_msa(msa_json, lo, hi)
            d_npos = n_uniprot - lo + 1
            if 1 <= d_npos <= len(d_seq) and d_seq[d_npos - 1] == "N":
                decoy_seqs[dtag] = (d_seq, d_npos)

    for r in chosen:
        did = str(r["design_id"]).lower()
        b_seq = str(r["sequence"]).strip().upper()
        # Monomer AF3
        jm = {
            "name": f"{did}_mono",
            "modelSeeds": [1],
            "sequences": [{"protein": {"id": "A", "sequence": b_seq, "unpairedMsa": f">b\n{b_seq}\n", "pairedMsa": "", "templates": []}}],
            "dialect": "alphafold3",
            "version": 1,
        }
        (mono_in / f"{did}_mono.json").write_text(json.dumps(jm), encoding="utf-8")
        # N523 / N767 A3G0F decoys
        for dtag, (d_seq, d_npos) in decoy_seqs.items():
            jd = gb.build_af3_glyco_json(
                name=f"{did}_decoy_{dtag.lower()}",
                target_seq=d_seq,
                target_n624_1based=d_npos,
                glycoform="A3G0F",
                binder_seq=b_seq,
                target_msa_json=msa_json,
                seed=1,
            )
            (decoy_in / f"{did}_decoy_{dtag.lower()}.json").write_text(json.dumps(jd), encoding="utf-8")

    n_rg = _write_arm2_reglyco_pdbs(chosen, Path(args.o1_dir), w3 / "reglyco_pdbs")
    LOG.info("wave3_prep_top_eval selected %d designs (decoys=%d, reglyco_pdbs=%d)", len(chosen), len(chosen) * len(decoy_seqs), n_rg)
    return 0


def cmd_wave3_report(args: argparse.Namespace) -> int:
    """Aggregate Wave 3 arm2 O1, O2, `tmol 0.2.0` (n=189), SC, Overath metrics, mono, decoys, & ReGlyco."""
    w3 = Path(args.out_dir)
    o1_rows = gb.read_tsv(Path(args.o1_tsv))
    o2_map = {r["design_id"]: r for r in gb.read_tsv(Path(args.o2_tsv))} if args.o2_tsv and Path(args.o2_tsv).exists() else {}
    rel_map = {r["design_id"]: r for r in gb.read_tsv(Path(args.relax_tsv))} if args.relax_tsv and Path(args.relax_tsv).exists() else {}
    o1_dir = Path(args.o1_dir)
    mono_dir = w3 / "af3_mono_out"
    decoy_dir = w3 / "af3_decoy_out"

    rg_map: dict[str, tuple[float, float]] = {}
    rg_tsv = w3 / "reglyco_out" / "scores.tsv"
    if rg_tsv.exists():
        by_c: dict[str, list[dict[str, str]]] = {}
        for r in gb.read_tsv(rg_tsv):
            by_c.setdefault(r["complex"], []).append(r)
        for did, grp in by_c.items():
            rg_map[did] = (
                max(float(x.get("v2_frac17") or 0.0) for x in grp),
                min(float(x.get("v2_median_mind") or 0.0) for x in grp),
            )

    master: list[dict[str, Any]] = []
    for r1 in o1_rows:
        did = r1["design_id"]
        did_lo = did.lower()
        row: dict[str, Any] = dict(r1)

        g_ip = float(r1.get("arm2_glyco_ipTM") or 0.0)
        g_ips = float(r1.get("glyco_ipSAE_total") or 0.0)
        g_c45 = int(float(r1.get("glycan_contacts_45") or 0))

        b_ip: float | None = None
        d_ip: float | None = None
        d_ips: float | None = None
        if did in o2_map:
            r2 = o2_map[did]
            b_ip = float(r2.get("arm2_bare_ipTM") or 0.0)
            b_ips = float(r2.get("arm2_bare_ipSAE") or 0.0)
            d_ip = g_ip - b_ip
            d_ips = g_ips - b_ips
            row["arm2_bare_ipTM"] = f"{b_ip:.4f}"
            row["arm2_bare_ipSAE"] = f"{b_ips:.4f}"
            row["arm2_delta_ipTM"] = f"{d_ip:.4f}"
            row["arm2_delta_ipSAE"] = f"{d_ips:.4f}"
        else:
            row["arm2_bare_ipTM"] = ""
            row["arm2_bare_ipSAE"] = ""
            row["arm2_delta_ipTM"] = ""
            row["arm2_delta_ipSAE"] = ""

        # tmol + Python SC + Overath physics
        rel = rel_map.get(did, {})
        for col in (
            "sc_python", "tmol_E_int_glyco", "tmol_E_int_bare", "delta_e_tmol",
            "biotite_dSASA", "tmol_E_per_dSASA_x100", "post_relax_stereo_ok",
        ):
            row[col] = rel.get(col, "")
        if rel.get("post_relax_stereo_ok") not in ("", None):
            row["glyco_stereo_ok"] = int(float(rel["post_relax_stereo_ok"]))

        # Monomer AF3
        row["mono_plddt"] = ""
        row["mono_rmsd"] = ""
        m_res = gb.resolve_af3_run_files(mono_dir, f"{did_lo}_mono", bare=False) if mono_dir.exists() else None
        if m_res is not None:
            mc = json.loads(m_res[1].read_text(encoding="utf-8"))
            pl = [float(x) for x in (mc.get("atom_plddts") or [])]
            if pl:
                row["mono_plddt"] = f"{sum(pl)/len(pl):.2f}"
            o1_res = gb.resolve_af3_run_files(o1_dir, did, bare=False)
            if o1_res is not None:
                m_atoms = parse_mmcif_heavy_atoms(m_res[2])
                h_atoms = parse_mmcif_heavy_atoms(o1_res[2])
                m_ca = np.array([a["xyz"] for a in sorted([x for x in m_atoms if x["chain"] == "A" and x["atom"] == "CA"], key=lambda x: x["resnum"])], dtype=np.float64)
                h_ca = np.array([a["xyz"] for a in sorted([x for x in h_atoms if x["chain"] == "B" and x["atom"] == "CA"], key=lambda x: x["resnum"])], dtype=np.float64)
                if len(m_ca) >= 3 and len(m_ca) == len(h_ca):
                    _, _, m_rmsd = kabsch_align(m_ca, h_ca)
                    row["mono_rmsd"] = f"{m_rmsd:.3f}"

        # Off-target N523 / N767 decoys
        n523_v: float | None = None
        for dtag in ("n523", "n767"):
            d_res = gb.resolve_af3_run_files(decoy_dir, f"{did_lo}_decoy_{dtag}", bare=False) if decoy_dir.exists() else None
            if d_res is not None:
                ds = json.loads(d_res[0].read_text(encoding="utf-8"))
                val = gb.extract_af3_chain_iptms(ds, bare=False)["glyco_ipTM"]
                row[f"decoy_{dtag}_iptm"] = f"{val:.4f}"
                if dtag == "n523":
                    n523_v = val
            else:
                row[f"decoy_{dtag}_iptm"] = ""

        # ReGlyco (un-inverted)
        if did in rg_map:
            f17, mm = rg_map[did]
            row["reglyco_v2_frac17"] = f"{f17:.4f}"
            row["reglyco_v2_median_mind"] = f"{mm:.4f}"
            row["reglyco_pass"] = gb.evaluate_reglyco_glycan_binder(f17, g_c45)
        else:
            row["reglyco_v2_frac17"] = ""
            row["reglyco_v2_median_mind"] = ""
            row["reglyco_pass"] = ""

        # Wave 3 Dry-Run Exit Gate (Platinum §4 — requires tested N523 decoy <= 0.35)
        decoy_ok = (n523_v is not None) and (n523_v <= 0.35)
        row["dryrun_gate_pass"] = int(
            g_ip >= 0.45
            and (d_ip is not None and d_ip >= 0.15)
            and g_c45 >= 5
            and g_ips >= 0.25
            and decoy_ok
        )
        master.append(row)

    master.sort(
        key=lambda r: (
            int(r.get("dryrun_gate_pass") or 0),
            float(r.get("arm2_delta_ipTM") or -9.0),
            float(r.get("arm2_glyco_ipTM") or 0.0),
        ),
        reverse=True,
    )
    gb.write_tsv(Path(args.out_tsv), master)
    n_pass = sum(int(r["dryrun_gate_pass"]) for r in master)
    LOG.info("wave3_report wrote %d rows to %s (dryrun_gate_pass=%d)", len(master), args.out_tsv, n_pass)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("wave3_prep")
    p_prep.add_argument("--run", required=True)
    p_prep.add_argument("--out-dir", required=True)
    p_prep.add_argument("--arm2-cif", default="")
    p_prep.add_argument("--bb05-cif", default="")
    p_prep.set_defaults(func=cmd_wave3_prep)

    p_seq = sub.add_parser("wave3_seq_design")
    p_seq.add_argument("--run", required=True)
    p_seq.add_argument("--out-dir", required=True)
    p_seq.add_argument("--n-arm3a", type=int, default=6)
    p_seq.add_argument("--n-arm3b-c25", type=int, default=2)
    p_seq.add_argument("--n-arm3b-h26", type=int, default=2)
    p_seq.add_argument("--n-arm3b-rfd4", type=int, default=2)
    p_seq.add_argument("--msa-json", default=p1.DEFAULT_MSA_JSON)
    p_seq.set_defaults(func=cmd_wave3_seq_design)

    p_sc = sub.add_parser("wave3_score_arm2")
    p_sc.add_argument("--designs-tsv", required=True)
    p_sc.add_argument("--af3-dir", required=True)
    p_sc.add_argument("--bare", action="store_true")
    p_sc.add_argument("--out-tsv", required=True)
    p_sc.set_defaults(func=cmd_wave3_score_arm2)

    p_o2 = sub.add_parser("wave3_prep_o2")
    p_o2.add_argument("--run", required=True)
    p_o2.add_argument("--o1-tsv", required=True)
    p_o2.add_argument("--o2-in-dir", required=True)
    p_o2.add_argument("--out-tsv", required=True)
    p_o2.add_argument("--total-k", type=int, default=16)
    p_o2.add_argument("--min-per-arm", type=int, default=6)
    p_o2.add_argument("--msa-json", default=p1.DEFAULT_MSA_JSON)
    p_o2.set_defaults(func=cmd_wave3_prep_o2)

    p_top = sub.add_parser("wave3_prep_top_eval")
    p_top.add_argument("--out-dir", required=True)
    p_top.add_argument("--o1-tsv", required=True)
    p_top.add_argument("--o2-tsv", required=True)
    p_top.add_argument("--o1-dir", required=True)
    p_top.add_argument("--top-k", type=int, default=8)
    p_top.add_argument("--msa-json", default=p1.DEFAULT_MSA_JSON)
    p_top.set_defaults(func=cmd_wave3_prep_top_eval)

    p_rep = sub.add_parser("wave3_report")
    p_rep.add_argument("--out-dir", required=True)
    p_rep.add_argument("--o1-tsv", required=True)
    p_rep.add_argument("--o2-tsv", default="")
    p_rep.add_argument("--relax-tsv", default="")
    p_rep.add_argument("--o1-dir", required=True)
    p_rep.add_argument("--out-tsv", required=True)
    p_rep.set_defaults(func=cmd_wave3_report)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ [n624_glyco_wave3] %(message)s")
    logging.Formatter.converter = time.gmtime
    gb.seed_everything(args.seed)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
