#!/usr/bin/env python3
"""Wave 11 Option C Stage C0: CPU Target Prep (Sushi4+Sushi5 549..726 + A3G3F + g08_c08 M1) & Loop/Cut-Scar Audit.

Inspects intact g08_c08 + full994_n624 (`wt_lectin-gal3c-de_g08_c08_full994_a3g3f_s1.cif`):
  1. Audits hydrophobic cut scars for cropping 1..994 -> Sushi4+Sushi5 (549..726, 178 aa):
     computes ΔHydrophobic_SASA and newly exposed buried hydrophobic residues (`< 3` and `<= 250 A^2` hard gate).
  2. Measures exact Shrake-Rupley rASA, Pocket #4 distance & outward-vector cosine alignment, and
     glycan/target clearances for g08_c08 distal F-face loops:
       - F4-F5 (120-126 SKLGISG)
       - F3-F4 (108-111 QYNH)
       - S6b-F3 (95-98 DHFK)
  3. Freezes RFD4-Proteina target mmCIF (`optionC_s4s5_549_726_a3g3f_m1.cif`) containing:
       - Chain A: Factor C Sushi4+Sushi5 (549..726, 178 aa) with RFD4 C_CRDGRP / C_SEQ / C_HOT on Pocket #4
         (Wave-2 hotspots 558,559,587,589,608,610,611,613,712,713; 0 hotspots in 630..669 hinge!)
       - Chain B: frozen M1 g08_c08 (138 aa, fixed steric exclusion body; 4-6 A clearance cushion in Stage C1)
       - Chain G: frozen 12-sugar A3G3F glycan (146 heavy atoms)
     and writes `optionC_stageC0_manifest.json`.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
if str(HALL_DIR) not in sys.path:
    sys.path.insert(0, str(HALL_DIR))

from af3_hall import structure  # noqa: E402
from af3_hall.scoring import AA3_TO_1  # noqa: E402
from af3_hall.solubility import HYDROPHOBIC, MAX_ASA, VDW, atom_sasa  # noqa: E402

DEFAULT_INPUT_CIF = REPO_ROOT / "glyco_binders/inputs/wave11_optionC_stageC0/wt_lectin-gal3c-de_g08_c08_full994_a3g3f_s1.cif"
DEFAULT_OUT_DIR = REPO_ROOT / "glyco_binders/inputs/wave11_optionC_stageC0"

S4S5_RANGE: tuple[int, int] = (549, 726)
EXCLUDE_HINGE_RANGE: tuple[int, int] = (630, 669)
POCKET4_HOTSPOTS_FULL_BARE: tuple[int, ...] = (558, 559, 587, 589, 608, 610, 611, 613, 712, 713)
# Track C1-Composite capped Sushi4 anchor patch (detuned against over-anchoring) + non-root sugars D,F,H,K,N
COMPOSITE_S4_HOTSPOTS_FULL_BARE: tuple[int, ...] = (587, 589, 592, 608, 610, 611)
COMPOSITE_SUGAR_HOTSPOT_CHAINS: tuple[str, ...] = ("D", "F", "H", "K", "N")

A3G3F_CHAIN_IDS: tuple[str, ...] = ("C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N")
A3G3F_EXPECTED_CCDS: tuple[str, ...] = ("NAG", "NAG", "FUC", "BMA", "MAN", "MAN", "NAG", "NAG", "NAG", "GAL", "GAL", "GAL")
A3G3F_COVALENT_BONDS: tuple[tuple[str, int | None, str, str, str, str, str], ...] = (
    ("A", 599, "ND2", "ASN", "C", "C1", "NAG"),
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

G08_LOOPS: dict[str, tuple[int, int, str]] = {
    "F4-F5": (120, 126, "SKLGISG"),
    "F3-F4": (108, 111, "QYNH"),
    "S6b-F3": (95, 98, "DHFK"),
}


def _chain_radii(ch: structure.ChainAtoms) -> np.ndarray:
    return np.array([VDW.get(el.upper(), 1.70) for el in ch.elements], dtype=np.float64)


def audit_crop_cut_scars(
    target_ch: structure.ChainAtoms,
    crop_range: tuple[int, int] = S4S5_RANGE,
    pocket4_hotspots: tuple[int, ...] = POCKET4_HOTSPOTS_FULL_BARE,
    mitigate_dist_min_A: float = 12.0,
) -> dict[str, Any]:
    """Compute exact Shrake-Rupley ΔHydrophobic_SASA & newly exposed buried hydrophobic residues on crop, plus SER resurfacing mitigation."""
    lo, hi = int(crop_range[0]), int(crop_range[1])
    full_radii = _chain_radii(target_ch)
    sasa_full = atom_sasa(target_ch.xyz, full_radii)

    crop_mask = np.array([lo <= target_ch.resids[r] <= hi for r in target_ch.atom_res], dtype=bool)
    crop_xyz = target_ch.xyz[crop_mask]
    crop_rad = full_radii[crop_mask]
    sasa_crop_sub = atom_sasa(crop_xyz, crop_rad)
    sasa_crop = np.zeros_like(sasa_full)
    sasa_crop[crop_mask] = sasa_crop_sub

    hot_set = set(int(h) for h in pocket4_hotspots)
    hot_ca = np.asarray(
        [target_ch._atom_coord(i, "CA") for i, rid in enumerate(target_ch.resids) if int(rid) in hot_set and target_ch._atom_coord(i, "CA") is not None],
        dtype=np.float64,
    )

    delta_hyd_sasa = 0.0
    newly_exposed_buried: list[dict[str, Any]] = []
    boundary_scars: list[dict[str, Any]] = []
    mitigated_to_ser: list[int] = []
    unmitigated_delta_hyd_sasa = 0.0
    unmitigated_buried: list[dict[str, Any]] = []

    for r_idx, (rname, rid) in enumerate(zip(target_ch.resnames, target_ch.resids)):
        if not (lo <= rid <= hi):
            continue
        aa = AA3_TO_1.get(rname, "X")
        if aa not in HYDROPHOBIC:
            continue
        amask = target_ch.atom_res == r_idx
        sf = float(sasa_full[amask].sum())
        sc = float(sasa_crop[amask].sum())
        ds = max(0.0, sc - sf)
        if ds > 1e-6:
            delta_hyd_sasa += ds
        max_s = float(MAX_ASA.get(aa, 180.0))
        rasa_full = sf / max_s
        rasa_crop = sc / max_s
        ca = target_ch._atom_coord(r_idx, "CA")
        d_hot = float(np.min(np.linalg.norm(hot_ca - ca, axis=1))) if (ca is not None and len(hot_ca)) else 99.9
        can_mitigate = (ds > 15.0) and (int(rid) not in hot_set) and (d_hot >= float(mitigate_dist_min_A))
        if can_mitigate:
            mitigated_to_ser.append(int(rid))
        else:
            if ds > 1e-6:
                unmitigated_delta_hyd_sasa += ds
        if ds > 15.0:
            rec = {
                "resid": int(rid),
                "aa": aa,
                "sasa_full": round(sf, 2),
                "sasa_crop": round(sc, 2),
                "delta_sasa": round(ds, 2),
                "rasa_full": round(rasa_full, 3),
                "rasa_crop": round(rasa_crop, 3),
                "min_dist_to_p4_hot_A": round(d_hot, 2),
                "mitigated_to_SER": bool(can_mitigate),
            }
            boundary_scars.append(rec)
            if rasa_full < 0.20 and rasa_crop >= 0.25:
                newly_exposed_buried.append(rec)
                if not can_mitigate:
                    unmitigated_buried.append(rec)

    raw_pass = (len(newly_exposed_buried) < 3) and (delta_hyd_sasa <= 250.0)
    mitigated_pass = (len(unmitigated_buried) < 3) and (unmitigated_delta_hyd_sasa <= 250.0)
    return {
        "crop_range": [lo, hi],
        "crop_len": hi - lo + 1,
        "raw_delta_hyd_sasa_A2": round(delta_hyd_sasa, 2),
        "raw_n_newly_exposed_buried_hyd": len(newly_exposed_buried),
        "raw_cut_scar_gate_pass": bool(raw_pass),
        "mitigated_ser_resids": sorted(mitigated_to_ser),
        "mitigated_delta_hyd_sasa_A2": round(unmitigated_delta_hyd_sasa, 2),
        "mitigated_n_newly_exposed_buried_hyd": len(unmitigated_buried),
        "cut_scar_gate_pass": bool(mitigated_pass),
        "all_hyd_delta_gt15": boundary_scars,
    }


def measure_g08_loops_to_pocket4(
    cx: structure.ComplexCoords,
    crop_range: tuple[int, int] = S4S5_RANGE,
    pocket4_hotspots: tuple[int, ...] = POCKET4_HOTSPOTS_FULL_BARE,
) -> dict[str, Any]:
    """Measure rASA, Pocket #4 vectors, outward alignment, and clearances for g08_c08 distal F-face loops."""
    ch_a = cx.all_chains["A"]
    ch_b = cx.all_chains["B"]
    ch_g = cx.all_chains["G"]

    b_seq = "".join(AA3_TO_1.get(r, "X") for r in ch_b.resnames)
    b_ca = ch_b.ca_coords()
    b_centroid = b_ca.mean(axis=0)

    # Shrake-Rupley SASA of M1 (chain B) in full holo complex (A + B + G)
    all_xyz = np.vstack([ch_a.xyz, ch_b.xyz, ch_g.xyz])
    all_rad = np.concatenate([_chain_radii(ch_a), _chain_radii(ch_b), _chain_radii(ch_g)])
    all_sasa = atom_sasa(all_xyz, all_rad)
    b_offset = len(ch_a.xyz)
    b_sasa_holo = all_sasa[b_offset : b_offset + len(ch_b.xyz)]
    b_sasa_apo = atom_sasa(ch_b.xyz, _chain_radii(ch_b))

    # Pocket #4 hotspot CA centroid on Chain A
    hot_set = set(int(h) for h in pocket4_hotspots)
    hot_pts: list[np.ndarray] = []
    for r_idx, rid in enumerate(ch_a.resids):
        if int(rid) in hot_set:
            ca = ch_a._atom_coord(r_idx, "CA")
            if ca is not None:
                hot_pts.append(ca)
    p4_center = np.mean(np.asarray(hot_pts, dtype=np.float64), axis=0)

    # Sushi4+Sushi5 heavy atoms
    lo, hi = int(crop_range[0]), int(crop_range[1])
    s4s5_mask = np.array([lo <= ch_a.resids[r] <= hi for r in ch_a.atom_res], dtype=bool)
    s4s5_xyz = ch_a.xyz[s4s5_mask]

    loop_results: dict[str, dict[str, Any]] = {}
    for lname, (r_lo, r_hi, expected_motif) in G08_LOOPS.items():
        obs_motif = b_seq[r_lo - 1 : r_hi]
        if obs_motif != expected_motif:
            raise ValueError(f"Loop {lname} ({r_lo}..{r_hi}) expected {expected_motif!r}, got {obs_motif!r}")

        r_idxs = [i for i, rid in enumerate(ch_b.resids) if r_lo <= int(rid) <= r_hi]
        per_res: list[dict[str, Any]] = []
        loop_ca_pts: list[np.ndarray] = []
        loop_atom_idxs: list[int] = []

        for r_idx in r_idxs:
            aa = AA3_TO_1.get(ch_b.resnames[r_idx], "X")
            max_s = float(MAX_ASA.get(aa, 180.0))
            amask = ch_b.atom_res == r_idx
            loop_atom_idxs.extend(np.nonzero(amask)[0].tolist())
            sf_holo = float(b_sasa_holo[amask].sum())
            sf_apo = float(b_sasa_apo[amask].sum())
            ca = ch_b._atom_coord(r_idx, "CA")
            if ca is not None:
                loop_ca_pts.append(ca)
            per_res.append(
                {
                    "resid": int(ch_b.resids[r_idx]),
                    "aa": aa,
                    "rasa_holo": round(sf_holo / max_s, 3),
                    "rasa_apo": round(sf_apo / max_s, 3),
                    "sasa_holo": round(sf_holo, 2),
                }
            )

        l_center = np.mean(np.asarray(loop_ca_pts, dtype=np.float64), axis=0)
        l_xyz = ch_b.xyz[np.asarray(loop_atom_idxs, dtype=np.int64)]
        vec_p4 = p4_center - l_center
        dist_p4 = float(np.linalg.norm(vec_p4))
        u_p4 = vec_p4 / max(1e-9, dist_p4)

        outward = l_center - b_centroid
        u_out = outward / max(1e-9, float(np.linalg.norm(outward)))
        cos_align = float(np.dot(u_out, u_p4))

        d_gly = float(np.min(np.linalg.norm(l_xyz[:, None, :] - ch_g.xyz[None, :, :], axis=-1)))
        d_s4s5 = float(np.min(np.linalg.norm(l_xyz[:, None, :] - s4s5_xyz[None, :, :], axis=-1)))

        # Recommended cut index (0-based into 138-aa g08_c08) at highest-rASA midpoint residue
        mid_res = max(per_res, key=lambda x: x["rasa_holo"])
        loop_results[lname] = {
            "range_1based": [r_lo, r_hi],
            "motif": obs_motif,
            "mean_rasa_holo": round(float(np.mean([x["rasa_holo"] for x in per_res])), 3),
            "mean_rasa_apo": round(float(np.mean([x["rasa_apo"] for x in per_res])), 3),
            "max_rasa_res": mid_res,
            "recommended_cut_index_0based": int(mid_res["resid"]),
            "loop_centroid": [round(float(v), 3) for v in l_center],
            "dist_to_pocket4_A": round(dist_p4, 2),
            "vec_to_pocket4_unit": [round(float(v), 4) for v in u_p4],
            "outward_cosine_to_pocket4": round(cos_align, 3),
            "min_dist_to_a3g3f_A": round(d_gly, 2),
            "min_dist_to_s4s5_A": round(d_s4s5, 2),
            "per_residue": per_res,
        }

    # Rank loops by Pocket #4 proximity + outward alignment + exposure
    ranked = sorted(
        loop_results.items(),
        key=lambda kv: (kv[1]["outward_cosine_to_pocket4"], -kv[1]["dist_to_pocket4_A"], kv[1]["mean_rasa_holo"]),
        reverse=True,
    )
    return {
        "g08_c08_len": len(b_seq),
        "g08_c08_seq": b_seq,
        "pocket4_hotspot_centroid": [round(float(v), 3) for v in p4_center],
        "recommended_primary_loop": ranked[0][0],
        "loop_ranking": [k for k, _ in ranked],
        "loops": loop_results,
    }


def _wrap_seq(seq: str, width: int = 80) -> str:
    return "\n".join(seq[i : i + width] for i in range(0, len(seq), width))


def write_frozen_stage_c0_cif(
    src_cif: Path,
    out_cif: Path,
    *,
    crop_range: tuple[int, int] = S4S5_RANGE,
    hotspot_resids: tuple[int, ...] = POCKET4_HOTSPOTS_FULL_BARE,
    mitigated_ser_resids: tuple[int, ...] | list[int] = (),
    seg_min: int = 70,
    seg_max: int = 95,
    include_m1_steric_chain_z: bool = True,
    sugar_hotspot_chains: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Write 100% RFD4-Proteina v0.0.3 compliant `input_as_annotated_cif` matching `m2_sushi345_crop.cif`.

    Chain layout (ZERO collision with de novo Chain B):
      - Chain A (entity 1, polymer): Sushi4+Sushi5 (549..726, boundary scars -> polar SER)
      - Chain B (entity 2, polymer): `HETATM X UNK . {seg_min}-{seg_max} B 2 1 ...` de novo placeholder
      - Chains C..N (entities 3..14, non-polymer): 12 A3G3F sugars + 12 `_struct_conn` glycosidic bonds
      - Chain Z (entity 15, polymer, optional): frozen M1 g08_c08 (138 aa steric exclusion body, hotspot=False)
    """
    cx = structure.load_structure(src_cif, target_chain="A", binder_chain="B")
    ch_a = cx.all_chains["A"]
    ch_b = cx.all_chains["B"]
    ch_g = cx.all_chains["G"]

    lo, hi = int(crop_range[0]), int(crop_range[1])
    hot_set = set(int(h) for h in hotspot_resids)
    ser_set = set(int(r) for r in mitigated_ser_resids)
    sugar_hot_set = set(str(c).upper() for c in sugar_hotspot_chains)
    hinge_lo, hinge_hi = EXCLUDE_HINGE_RANGE
    if any(hinge_lo <= h <= hinge_hi for h in hot_set):
        raise ValueError(f"Hotspots overlap excluded hinge {EXCLUDE_HINGE_RANGE}")
    if hot_set & ser_set:
        raise ValueError(f"Cannot mitigate hotspot residues {sorted(hot_set & ser_set)} to SER")

    if ch_g.n_res != 12:
        raise ValueError(f"Expected 12 A3G3F sugars in chain G, got {ch_g.n_res}")
    obs_ccds = tuple(str(r).upper() for r in ch_g.resnames)
    if obs_ccds != A3G3F_EXPECTED_CCDS:
        raise ValueError(f"Unexpected A3G3F sugar order: {obs_ccds} != {A3G3F_EXPECTED_CCDS}")

    exp_tag = f"{int(seg_min)}-{int(seg_max)}"
    bb_names = {"N", "CA", "C", "O"}

    # Collect Chain A (549..726, mitigated scars -> SER)
    a_ordered_res: list[tuple[int, str, list[tuple[str, str, np.ndarray]]]] = []
    for r_idx, (rname, rid) in enumerate(zip(ch_a.resnames, ch_a.resids)):
        rnum = int(rid)
        if not (lo <= rnum <= hi):
            continue
        is_ser = rnum in ser_set
        comp = "SER" if is_ser else str(rname).upper()
        atoms_r: list[tuple[str, str, np.ndarray]] = []
        for idx in np.nonzero(ch_a.atom_res == r_idx)[0]:
            an = str(ch_a.atom_names[idx]).strip()
            if is_ser and an not in ("N", "CA", "C", "O", "CB"):
                continue
            atoms_r.append((str(ch_a.elements[idx]).upper(), an, ch_a.xyz[idx]))
        a_ordered_res.append((rnum, comp, atoms_r))
    a_seq1 = "".join(AA3_TO_1[c] for _, c, _ in a_ordered_res)

    # Collect optional Chain Z (frozen M1 g08_c08)
    z_ordered_res: list[tuple[int, str, list[tuple[str, str, np.ndarray]]]] = []
    if include_m1_steric_chain_z:
        for r_idx, (rname, rid) in enumerate(zip(ch_b.resnames, ch_b.resids)):
            comp = str(rname).upper()
            atoms_r = [
                (str(ch_b.elements[idx]).upper(), str(ch_b.atom_names[idx]).strip(), ch_b.xyz[idx])
                for idx in np.nonzero(ch_b.atom_res == r_idx)[0]
            ]
            z_ordered_res.append((int(rid), comp, atoms_r))
    z_seq1 = "".join(AA3_TO_1[c] for _, c, _ in z_ordered_res)

    glycan_entity_map = {cid: 3 + i for i, cid in enumerate(A3G3F_CHAIN_IDS)}
    glycan_idxgrp_map = {cid: 2 + i for i, cid in enumerate(A3G3F_CHAIN_IDS)}
    z_entity_id = 3 + len(A3G3F_CHAIN_IDS)  # 15
    z_idxgrp = 2 + len(A3G3F_CHAIN_IDS)     # 14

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
    for cid in A3G3F_CHAIN_IDS:
        lines.append(f"{glycan_entity_map[cid]} non-polymer .")
    if include_m1_steric_chain_z:
        lines.append(f"{z_entity_id} polymer .")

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
            f";{_wrap_seq(a_seq1)}\n;",
            f";{_wrap_seq(a_seq1)}\n;",
            "A ?",
            "2 polypeptide(L) no yes X X B ?",
        ]
    )
    if include_m1_steric_chain_z:
        lines.extend(
            [
                f"{z_entity_id} polypeptide(L) no no",
                f";{_wrap_seq(z_seq1)}\n;",
                f";{_wrap_seq(z_seq1)}\n;",
                "Z ?",
            ]
        )

    lines.extend(
        [
            "#",
            "loop_",
            "_entity_poly_seq.entity_id",
            "_entity_poly_seq.hetero",
            "_entity_poly_seq.mon_id",
            "_entity_poly_seq.num",
        ]
    )
    for rnum, comp, _ in a_ordered_res:
        lines.append(f"1 n {comp:<4s} {rnum}")
    lines.append(f"2 n {exp_tag} 1")
    if include_m1_steric_chain_z:
        for rnum, comp, _ in z_ordered_res:
            lines.append(f"{z_entity_id} n {comp:<4s} {rnum}")

    all_prot_comps = sorted({c for _, c, _ in a_ordered_res} | {c for _, c, _ in z_ordered_res})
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
    for comp in all_prot_comps:
        lines.append(f"{comp} {comp} 'L-PEPTIDE LINKING' ? ? ? ?")
    for comp in sorted(set(A3G3F_EXPECTED_CCDS)):
        if comp == "FUC":
            ctype = "'L-SACCHARIDE, ALPHA LINKING'"
        elif comp == "MAN":
            ctype = "'D-SACCHARIDE, ALPHA LINKING'"
        else:
            ctype = "'D-SACCHARIDE, BETA LINKING'"
        lines.append(f"{comp} {comp} {ctype} ? ? ? ?")

    # _struct_conn: all 12 covalent glycosidic bonds on A:599 -> C..N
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
    for idx_b, (c1, seq1_id, a1, comp1, c2, a2, comp2) in enumerate(A3G3F_COVALENT_BONDS, start=1):
        auth_s1 = str(seq1_id) if seq1_id is not None else "1"
        lbl_s1 = str(seq1_id) if seq1_id is not None else "."
        lines.append(
            f"covale covale{idx_b} ? ? ? ? ? sing {c1} {auth_s1} {c1} {a1} {comp1} {lbl_s1} 1_555 "
            f"{c2} 1 {c2} {a2} {comp2} . 1_555"
        )

    # Exact 29-column RFD4-Proteina v0.0.3 _atom_site block (identical to m2_sushi345_crop.cif)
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

    atom_idx = 0
    n_hot_atoms = 0
    # 1) Chain A: Sushi4+Sushi5 (549..726, boundary scars -> SER)
    for rnum, comp, atoms_r in a_ordered_res:
        for el, an, xyz in atoms_r:
            is_bb = an in bb_names
            is_hot = (rnum in hot_set) and (el != "H")
            crd_grp = 1 if is_bb else -1
            if is_hot:
                n_hot_atoms += 1
            lines.append(
                f"ATOM {el:<2s} {an:<4s} . {comp:<4s} A 1 {rnum:<4d} . {rnum:<4d} {comp:<4s} A {an:<4s} "
                f"{atom_idx:<5d} 90.00 1.0 ? -1 -1 {comp} True {str(is_hot)} 0 {crd_grp} {atom_idx:<5d} "
                f"{xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 1"
            )
            atom_idx += 1

    # 2) Chain B: RFD4-Proteina v0.0.3 de novo binder length placeholder (NEVER frozen M1!)
    lines.append(
        f"HETATM X UNK . {exp_tag} B 2 1 . 1 {exp_tag} B UNK "
        f"{atom_idx:<5d} nan 0.0 ? {int(seg_min)} {int(seg_max)} <M> True False 1 -1 {atom_idx:<5d} "
        "nan nan nan 1"
    )
    atom_idx += 1

    # 3) Chains C..N: 12 A3G3F sugars (individual non-polymer chains matching _struct_conn)
    n_gly_atoms = 0
    for s_idx, (g_cid, ccd) in enumerate(zip(A3G3F_CHAIN_IDS, A3G3F_EXPECTED_CCDS)):
        ent_id = glycan_entity_map[g_cid]
        idxgrp = glycan_idxgrp_map[g_cid]
        is_shot = g_cid in sugar_hot_set
        for idx in np.nonzero(ch_g.atom_res == s_idx)[0]:
            el = str(ch_g.elements[idx]).upper()
            an = str(ch_g.atom_names[idx]).strip()
            xyz = ch_g.xyz[idx]
            if is_shot and el != "H":
                n_hot_atoms += 1
            n_gly_atoms += 1
            lines.append(
                f"HETATM {el:<2s} {an:<4s} . {ccd:<4s} {g_cid} {ent_id} 1 . 1 {ccd:<4s} {g_cid} {an:<4s} "
                f"{atom_idx:<5d} 90.00 1.0 ? -1 -1 {ccd} True {str(is_shot and el != 'H')} {idxgrp} 1 {atom_idx:<5d} "
                f"{xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 1"
            )
            atom_idx += 1

    # 4) Chain Z (optional): frozen M1 g08_c08 steric exclusion body (hotspot=False)
    if include_m1_steric_chain_z:
        for rnum, comp, atoms_r in z_ordered_res:
            for el, an, xyz in atoms_r:
                crd_grp = 1 if an in bb_names else -1
                lines.append(
                    f"ATOM {el:<2s} {an:<4s} . {comp:<4s} Z {z_entity_id} {rnum:<4d} . {rnum:<4d} {comp:<4s} Z {an:<4s} "
                    f"{atom_idx:<5d} 90.00 1.0 ? -1 -1 {comp} True False {z_idxgrp} {crd_grp} {atom_idx:<5d} "
                    f"{xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 1"
                )
                atom_idx += 1

    lines.append("#")
    out_cif.parent.mkdir(parents=True, exist_ok=True)
    out_cif.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "cif_path": str(out_cif),
        "rfd4_schema_version": "rfd4_proteina_v0.0.3_annotated_cif",
        "total_atoms": atom_idx,
        "chain_A_s4s5_res": len(a_ordered_res),
        "chain_B_denovo_placeholder": exp_tag,
        "chain_C_to_N_a3g3f_sugars": len(A3G3F_CHAIN_IDS),
        "chain_C_to_N_a3g3f_atoms": n_gly_atoms,
        "struct_conn_bonds": len(A3G3F_COVALENT_BONDS),
        "chain_Z_m1_res": len(z_ordered_res),
        "hotspots_full_bare": list(hotspot_resids),
        "sugar_hotspot_chains": list(sugar_hotspot_chains),
        "n_hot_atoms": n_hot_atoms,
        "mitigated_ser_resids": list(mitigated_ser_resids),
        "m1_clearance_cushion_A": [4.0, 6.0] if include_m1_steric_chain_z else None,
    }


def run_stage_c0(src_cif: Path = DEFAULT_INPUT_CIF, out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    cx = structure.load_structure(src_cif, target_chain="A", binder_chain="B")
    cut_scar = audit_crop_cut_scars(cx.all_chains["A"], crop_range=S4S5_RANGE)
    loops = measure_g08_loops_to_pocket4(cx, crop_range=S4S5_RANGE, pocket4_hotspots=POCKET4_HOTSPOTS_FULL_BARE)

    # Track C1-DI target CIF: Sushi4+Sushi5 (549..726, mitigated) on A + 70-95 placeholder on B + A3G3F on C..N + M1 on Z
    di_cif = out_dir / "optionC_s4s5_549_726_a3g3f_m1.cif"
    di_meta = write_frozen_stage_c0_cif(
        src_cif,
        di_cif,
        crop_range=S4S5_RANGE,
        hotspot_resids=POCKET4_HOTSPOTS_FULL_BARE,
        mitigated_ser_resids=cut_scar["mitigated_ser_resids"],
        seg_min=70,
        seg_max=95,
        include_m1_steric_chain_z=True,
        sugar_hotspot_chains=(),
    )

    # Track C1-Composite target CIF: Sushi4+Sushi5 (549..726, mitigated) on A + 105-130 placeholder on B + A3G3F on C..N (no M1!)
    comp_cif = out_dir / "optionC_comp_s4s5_549_726_a3g3f.cif"
    comp_meta = write_frozen_stage_c0_cif(
        src_cif,
        comp_cif,
        crop_range=S4S5_RANGE,
        hotspot_resids=COMPOSITE_S4_HOTSPOTS_FULL_BARE,
        mitigated_ser_resids=cut_scar["mitigated_ser_resids"],
        seg_min=105,
        seg_max=130,
        include_m1_steric_chain_z=False,
        sugar_hotspot_chains=COMPOSITE_SUGAR_HOTSPOT_CHAINS,
    )

    manifest = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_cif": str(src_cif),
        "cut_scar_audit": cut_scar,
        "g08_c08_loop_audit": loops,
        "frozen_target_cif": di_meta,
        "frozen_target_cif_di": di_meta,
        "frozen_target_cif_composite": comp_meta,
    }
    manifest_p = out_dir / "optionC_stageC0_manifest.json"
    manifest_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 11 Option C Stage C0 target prep & loop/cut-scar audit.")
    ap.add_argument("--src-cif", type=Path, default=DEFAULT_INPUT_CIF)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()
    manifest = run_stage_c0(src_cif=args.src_cif, out_dir=args.out_dir)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
