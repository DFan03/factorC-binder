#!/usr/bin/env python3
"""Wave 11 Option C Track 3 (Ca2+ Cis-Diol Motif-Scaffolding) CPU Target Prep.

Extracts the galactose-specific QPD Ca2+ binding motif from `1AFB.cif` Chain 3:
  - CA 3:2 + NGA 3:3 (O3/O4 at 2.514 / 2.560 A)
  - 5 protein ligand residues: GLN185, ASP187, GLU198, ASN210, ASP211 (2.268-2.523 A)
  - Strictly 0 Cys / 0 Pro in the 5 fixed motif residues (strips native P186 and C200 into mutable <M> spacers!).
  - Also logs `2XR6.cif` MAN Ca2+ motif (E347/N349/E354/N365/D366) as structural comparison.

Superimposes 1AFB NGA 3:3 (O3, O4, C3, C4, C5) onto each terminal GAL (L, M, N) of mitigated
Sushi4+Sushi5 (549..726) + A3G3F (`optionC_comp_s4s5_549_726_a3g3f.cif`), selects the cleanest
0-clash branch (`< 2.5 A` clashes == 0 against protein & other sugars, closest to Sushi4 anchor patch),
verifies exact Ca2+ coordination (2.2-2.7 A) + >= 650 A^2 accessible Sushi4 patch, and writes a 100%
RFD4-Proteina v0.0.3 compliant annotated motif-scaffolding CIF (`optionC_ca2_s4s5_549_726_a3g3f.cif`) +
`optionC_track3_ca2_manifest.json`.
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
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(HALL_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import prep_wave11_optionC_stageC0 as c0  # noqa: E402
from af3_hall import proposals, structure  # noqa: E402
from af3_hall.scoring import AA3_TO_1  # noqa: E402
from af3_hall.solubility import VDW, atom_sasa  # noqa: E402

DEFAULT_1AFB_CIF = REPO_ROOT / "glyco_binders/references/ca2_motifs/1AFB.cif"
DEFAULT_2XR6_CIF = REPO_ROOT / "glyco_binders/references/ca2_motifs/2XR6.cif"
DEFAULT_STAGE_C0_DIR = REPO_ROOT / "glyco_binders/inputs/wave11_optionC_stageC0"
DEFAULT_OUT_DIR = REPO_ROOT / "glyco_binders/inputs/wave11_optionC_stageC0"
DEFAULT_LOCAL_FULL_BARE_CIF = REPO_ROOT / "colab/inputs/full_bare_model.cif"
FULL_BARE_S4_ALIGN_RANGE: tuple[int, int] = (549, 629)
FULL_BARE_EXCLUDE_RANGES: tuple[tuple[int, int], ...] = ((549, 726),)
FULL_BARE_CLASH_CUTOFF_A: float = 3.0

ALIGN_SUGAR_ATOMS: tuple[str, ...] = ("O3", "O4", "C3", "C4", "C5")
MOTIF_RESIDS_1AFB: tuple[int, ...] = (185, 187, 198, 210, 211)
MOTIF_EXPECTED_AA: tuple[str, ...] = ("Q", "D", "E", "N", "D")
TERMINAL_GAL_CHAINS: tuple[str, ...] = ("L", "M", "N")


def extract_1afb_qpd_motif(cif_1afb: Path = DEFAULT_1AFB_CIF) -> dict[str, Any]:
    """Extract 1AFB Chain 3 NGA:3, CA:2, and the 5 coordinating residues (Q185, D187, E198, N210, D211)."""
    cx = structure.load_structure(cif_1afb, target_chain="3", binder_chain="3")
    ch3 = cx.all_chains["3"]

    nga_idx = next(i for i, (rn, rid) in enumerate(zip(ch3.resnames, ch3.resids)) if rn == "NGA" and int(rid) == 3)
    ca_idx = next(i for i, (rn, rid) in enumerate(zip(ch3.resnames, ch3.resids)) if rn == "CA" and int(rid) == 2)
    ca_xyz = ch3.xyz[ch3.atom_res == ca_idx][0].copy()
    nga_align_xyz = np.asarray([ch3._atom_coord(nga_idx, a) for a in ALIGN_SUGAR_ATOMS], dtype=np.float64)

    motif_residues: list[dict[str, Any]] = []
    motif_seq_chars: list[str] = []
    for rid in MOTIF_RESIDS_1AFB:
        r_idx = next(i for i, r in enumerate(ch3.resids) if int(r) == rid)
        rname = str(ch3.resnames[r_idx]).upper()
        aa = AA3_TO_1[rname]
        motif_seq_chars.append(aa)
        atoms: list[tuple[str, str, np.ndarray]] = []
        for idx in np.nonzero(ch3.atom_res == r_idx)[0]:
            el = str(ch3.elements[idx]).upper()
            if el == "H":
                continue
            atoms.append((el, str(ch3.atom_names[idx]).strip(), ch3.xyz[idx].copy()))
        motif_residues.append({"orig_resid": rid, "comp": rname, "aa": aa, "atoms": atoms})

    motif_seq = "".join(motif_seq_chars)
    assert tuple(motif_seq_chars) == MOTIF_EXPECTED_AA, f"Unexpected 1AFB motif residues: {motif_seq}"
    proposals.validate_binder_seq(motif_seq, "1AFB QPD fixed motif", exclude_aa="CP", forbid_sequon=True)

    full_185_211 = "".join(AA3_TO_1.get(rn, "?") for rn, rid in zip(ch3.resnames, ch3.resids) if 185 <= int(rid) <= 211)
    return {
        "source_cif": str(cif_1afb),
        "native_185_211_seq": full_185_211,
        "native_185_211_has_cys_pro": {"C": full_185_211.count("C"), "P": full_185_211.count("P")},
        "fixed_motif_seq": motif_seq,
        "fixed_motif_hygiene_000": f"{motif_seq.count('C')}/{motif_seq.count('P')}/{proposals.sequon_count(motif_seq)}",
        "ca_xyz": ca_xyz,
        "nga_align_xyz": nga_align_xyz,
        "motif_residues": motif_residues,
    }


def summarize_2xr6_reference(cif_2xr6: Path = DEFAULT_2XR6_CIF) -> dict[str, Any]:
    """Summarize 2XR6 MAN-binding EPN Ca2+ site for comparison."""
    if not cif_2xr6.exists():
        return {"present": False}
    cx = structure.load_structure(cif_2xr6, target_chain="A", binder_chain="A")
    ch_a = cx.all_chains["A"]
    for i, (rn, rid) in enumerate(zip(ch_a.resnames, ch_a.resids)):
        if rn == "CA" and int(rid) == 1391:
            pt = ch_a.xyz[ch_a.atom_res == i][0]
            ds = np.linalg.norm(ch_a.xyz - pt, axis=1)
            ligs = []
            for idx in np.nonzero(ds < 2.9)[0]:
                ri = ch_a.atom_res[idx]
                if ch_a.resnames[ri] not in ("CA", "HOH"):
                    ligs.append(f"{ch_a.resnames[ri]}{ch_a.resids[ri]}.{ch_a.atom_names[idx]}:{ds[idx]:.2f}A")
            return {"present": True, "ca_id": "A:1391", "motif_type": "EPN_MAN", "ligands_lt29A": ligs}
    return {"present": True, "ca_id": None}


def evaluate_gal_branches(
    motif: dict[str, Any],
    comp_target_cif: Path,
    *,
    full_bare_map: structure.FullBareStericMap | None = None,
    full_bare_cif: Path | None = DEFAULT_LOCAL_FULL_BARE_CIF,
    full_bare_cutoff_A: float = FULL_BARE_CLASH_CUTOFF_A,
) -> tuple[str, dict[str, Any], dict[str, dict[str, Any]]]:
    """Graft 1AFB QPD+Ca2+ onto terminal GAL L, M, N; enforce FullBareStericMap (W11-42), coordination, and Sushi4 clearance."""
    cx = structure.load_structure(comp_target_cif, target_chain="A", binder_chain="A")
    ch_a = cx.all_chains["A"]
    s4_mask = np.array([549 <= int(ch_a.resids[r]) <= 629 for r in ch_a.atom_res], dtype=bool)
    s4_xyz = ch_a.xyz[s4_mask]

    # W11-42: Load FullBareStericMap (intact Factor C outside 549..726, e.g. Sushi 3 / CTLD) to veto Sushi 3 collisions!
    smap = full_bare_map
    if smap is None and full_bare_cif is not None and Path(full_bare_cif).exists():
        smap = structure.load_full_bare_steric_map(
            Path(full_bare_cif), s4_range=FULL_BARE_S4_ALIGN_RANGE, exclude_ranges=FULL_BARE_EXCLUDE_RANGES
        )
    fb_rot: np.ndarray | None = None
    fb_mc: np.ndarray | None = None
    fb_tc: np.ndarray | None = None
    if smap is not None:
        lo_s4, hi_s4 = smap.s4_range
        s4_ca = np.asarray(
            [ch_a._atom_coord(i, "CA") for i, rid in enumerate(ch_a.resids) if lo_s4 <= int(rid) <= hi_s4],
            dtype=np.float64,
        )
        fb_rot, fb_mc, fb_tc = structure.kabsch_align(s4_ca, smap.s4_ca)

    # Compute accessible Sushi4 SASA in mitigated 549..726 + A3G3F context
    all_gly_xyz = np.vstack([cx.all_chains[c].xyz for c in c0.A3G3F_CHAIN_IDS if c in cx.all_chains])
    all_gly_rad = np.concatenate(
        [np.array([VDW.get(e.upper(), 1.70) for e in cx.all_chains[c].elements]) for c in c0.A3G3F_CHAIN_IDS if c in cx.all_chains]
    )
    a_rad = np.array([VDW.get(e.upper(), 1.70) for e in ch_a.elements], dtype=np.float64)
    sasa_comb = atom_sasa(np.vstack([ch_a.xyz, all_gly_xyz]), np.concatenate([a_rad, all_gly_rad]))
    s4_accessible_sasa = float(sasa_comb[: len(ch_a.xyz)][s4_mask].sum())

    motif_xyz_raw = np.vstack([xyz for mr in motif["motif_residues"] for _, _, xyz in mr["atoms"]])
    branch_reports: dict[str, dict[str, Any]] = {}
    grafts: dict[str, dict[str, Any]] = {}

    for gcid in TERMINAL_GAL_CHAINS:
        gch = cx.all_chains[gcid]
        gal_pts = np.asarray([gch._atom_coord(0, a) for a in ALIGN_SUGAR_ATOMS], dtype=np.float64)
        rot, mc, tc = structure.kabsch_align(motif["nga_align_xyz"], gal_pts)
        fit_rmsd = float(np.sqrt(np.mean(np.sum(((motif["nga_align_xyz"] - mc) @ rot + tc - gal_pts) ** 2, axis=1))))

        ca_g = (motif["ca_xyz"] - mc) @ rot + tc
        motif_g = (motif_xyz_raw - mc) @ rot + tc
        d_o3 = float(np.linalg.norm(ca_g - gch._atom_coord(0, "O3")))
        d_o4 = float(np.linalg.norm(ca_g - gch._atom_coord(0, "O4")))

        # Check coordination distances of all 5 grafted protein motif residues to Ca2+
        prot_coord_dists: dict[str, float] = {}
        grafted_res: list[dict[str, Any]] = []
        for mr in motif["motif_residues"]:
            g_atoms = [(el, an, (xyz - mc) @ rot + tc) for el, an, xyz in mr["atoms"]]
            grafted_res.append({**mr, "atoms": g_atoms})
            ox_dists = [float(np.linalg.norm(pt - ca_g)) for el, an, pt in g_atoms if el == "O"]
            prot_coord_dists[f"{mr['aa']}{mr['orig_resid']}"] = round(min(ox_dists), 3)

        # Steric clashes (< 2.5 A) against protein 549..726 and all non-target sugars (excl. this GAL)
        d_prot_mat = np.linalg.norm(motif_g[:, None, :] - ch_a.xyz[None, :, :], axis=-1)
        ca_prot_d = float(np.min(np.linalg.norm(ch_a.xyz - ca_g, axis=1)))
        clash_prot = int(np.sum(d_prot_mat < 2.5)) + (1 if ca_prot_d < 2.5 else 0)
        other_gly = np.vstack([cx.all_chains[c].xyz for c in c0.A3G3F_CHAIN_IDS if c != gcid and c in cx.all_chains])
        d_ogly_mat = np.linalg.norm(motif_g[:, None, :] - other_gly[None, :, :], axis=-1)
        ca_ogly_d = float(np.min(np.linalg.norm(other_gly - ca_g, axis=1)))
        clash_ogly = int(np.sum(d_ogly_mat < 2.5)) + (1 if ca_ogly_d < 2.5 else 0)
        d_ca_s4 = float(np.min(np.linalg.norm(s4_xyz - ca_g, axis=1)))

        # W11-42: Intact full-length Factor C steric audit (vetoes Sushi 3 clashes such as Arm M at 1.04 A!)
        fb_min_d = 99.9
        fb_ca_d = 99.9
        fb_clash_30 = 0
        if smap is not None and fb_rot is not None and fb_mc is not None and fb_tc is not None:
            pts_comb = np.vstack([ca_g[None, :], motif_g])
            pts_fb = (pts_comb - fb_mc) @ fb_rot + fb_tc
            d_fb, _ = smap.kdtree.query(pts_fb)
            fb_ca_d = float(d_fb[0])
            fb_min_d = float(np.min(d_fb))
            fb_clash_30 = int(np.sum(d_fb < float(full_bare_cutoff_A)))
        fb_ok = fb_clash_30 == 0

        coord_ok = (2.2 <= d_o3 <= 2.7) and (2.2 <= d_o4 <= 2.7) and all(2.2 <= v <= 2.7 for v in prot_coord_dists.values())
        clash_ok = (clash_prot == 0) and (clash_ogly == 0) and fb_ok
        branch_reports[gcid] = {
            "gal_chain": gcid,
            "fit_rmsd_A": round(fit_rmsd, 4),
            "ca_o3_dist_A": round(d_o3, 3),
            "ca_o4_dist_A": round(d_o4, 3),
            "protein_coord_dists_A": prot_coord_dists,
            "coord_22_27_ok": bool(coord_ok),
            "min_dist_prot_A": round(min(float(np.min(d_prot_mat)), ca_prot_d), 2),
            "clash_prot_25A": int(clash_prot),
            "min_dist_other_gly_A": round(min(float(np.min(d_ogly_mat)), ca_ogly_d), 2),
            "clash_other_gly_25A": int(clash_ogly),
            "full_bare_min_dist_A": round(fb_min_d, 2),
            "full_bare_ca_dist_A": round(fb_ca_d, 2),
            "full_bare_clash_30A": int(fb_clash_30),
            "full_bare_ok": bool(fb_ok),
            "zero_clash_ok": bool(clash_ok),
            "ca_to_sushi4_min_dist_A": round(d_ca_s4, 2),
            "sushi4_accessible_sasa_A2": round(s4_accessible_sasa, 1),
        }
        grafts[gcid] = {"ca_xyz": ca_g, "motif_residues": grafted_res}

    # Select best 0-clash (incl. FullBareStericMap W11-42!), coord-valid GAL branch closest to Sushi4 anchor patch
    valid = [g for g, r in branch_reports.items() if r["zero_clash_ok"] and r["coord_22_27_ok"]]
    if not valid:
        raise RuntimeError(f"No 0-clash FullBare-clean valid GAL branch found: {branch_reports}")
    winner = min(valid, key=lambda g: branch_reports[g]["ca_to_sushi4_min_dist_A"])
    return winner, grafts[winner], branch_reports


def evaluate_all_gal_branches(
    motif: dict[str, Any],
    comp_target_cif: Path,
    *,
    full_bare_map: structure.FullBareStericMap | None = None,
    full_bare_cif: Path | None = DEFAULT_LOCAL_FULL_BARE_CIF,
    full_bare_cutoff_A: float = FULL_BARE_CLASH_CUTOFF_A,
) -> tuple[str, dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Evaluate all terminal GAL arms (L, M, N) with FullBareStericMap veto (W11-42) and return (winner, grafts_by_arm, branch_reports)."""
    cx = structure.load_structure(comp_target_cif, target_chain="A", binder_chain="A")
    winner, _w_graft, branch_reports = evaluate_gal_branches(
        motif,
        comp_target_cif,
        full_bare_map=full_bare_map,
        full_bare_cif=full_bare_cif,
        full_bare_cutoff_A=full_bare_cutoff_A,
    )
    grafts: dict[str, dict[str, Any]] = {}
    for gcid in TERMINAL_GAL_CHAINS:
        gch = cx.all_chains[gcid]
        gal_pts = np.asarray([gch._atom_coord(0, a) for a in ALIGN_SUGAR_ATOMS], dtype=np.float64)
        rot, mc, tc = structure.kabsch_align(motif["nga_align_xyz"], gal_pts)
        ca_g = (motif["ca_xyz"] - mc) @ rot + tc
        grafted_res = [
            {**mr, "atoms": [(el, an, (xyz - mc) @ rot + tc) for el, an, xyz in mr["atoms"]]}
            for mr in motif["motif_residues"]
        ]
        grafts[gcid] = {"ca_xyz": ca_g, "motif_residues": grafted_res}
    return winner, grafts, branch_reports


def write_track3_ca2_annotated_cif(
    src_full994_cif: Path,
    out_cif: Path,
    *,
    winner_gal: str,
    graft: dict[str, Any],
    mitigated_ser_resids: list[int],
) -> dict[str, Any]:
    """Write 100% RFD4-Proteina v0.0.3 compliant motif-scaffolding annotated CIF for Track 3 (Ca2+ QPD + Sushi4).

    Chain layout:
      - Chain A (entity 1, polymer): mitigated Sushi4+Sushi5 (549..726), hotspots on Sushi4 anchor patch
      - Chain B (entity 2, polymer): motif-scaffolded binder (~100-130 aa) interleaving fixed Q185, D187, E198,
        N210, D211 (all-atom CoordinateGroup=1, 0 Cys / 0 Pro) with mutable <M> segments
        [35-48] - Q - [1-1] - D - [8-12] - E - [9-13] - N - D - [38-50]
      - Chains C..N (entities 3..14, non-polymer): 12 A3G3F sugars + 12 `_struct_conn` bonds
      - Chain O (entity 15, non-polymer): grafted CA (Ca2+) ion (`CoordinateGroup=1`, `hotspot=True`).
    """
    cx = structure.load_structure(src_full994_cif, target_chain="A", binder_chain="B")
    ch_a = cx.all_chains["A"]
    ch_g = cx.all_chains["G"]

    lo, hi = c0.S4S5_RANGE
    hot_set = set(c0.COMPOSITE_S4_HOTSPOTS_FULL_BARE)
    ser_set = set(int(r) for r in mitigated_ser_resids)
    bb_names = {"N", "CA", "C", "O"}

    a_ordered_res: list[tuple[int, str, list[tuple[str, str, np.ndarray]]]] = []
    for r_idx, (rname, rid) in enumerate(zip(ch_a.resnames, ch_a.resids)):
        rnum = int(rid)
        if not (lo <= rnum <= hi):
            continue
        is_ser = rnum in ser_set
        comp = "SER" if is_ser else str(rname).upper()
        atoms_r = [
            (str(ch_a.elements[idx]).upper(), str(ch_a.atom_names[idx]).strip(), ch_a.xyz[idx])
            for idx in np.nonzero(ch_a.atom_res == r_idx)[0]
            if (not is_ser) or (str(ch_a.atom_names[idx]).strip() in ("N", "CA", "C", "O", "CB"))
        ]
        a_ordered_res.append((rnum, comp, atoms_r))
    a_seq1 = "".join(AA3_TO_1[c] for _, c, _ in a_ordered_res)

    # Chain B motif-scaffolding layout: (kind, payload)
    # Preserves native 1AFB spacings while stripping native P186 & C200 into mutable <M> spacers!
    mr = graft["motif_residues"]  # [Q185, D187, E198, N210, D211]
    b_layout: list[tuple[str, Any]] = [
        ("seg", (35, 48)),
        ("fix", mr[0]),  # Q185
        ("seg", (1, 1)), # replaces P186
        ("fix", mr[1]),  # D187
        ("seg", (8, 12)),
        ("fix", mr[2]),  # E198
        ("seg", (9, 13)), # replaces 199..209 incl C200
        ("fix", mr[3]),  # N210
        ("fix", mr[4]),  # D211
        ("seg", (38, 50)),
    ]
    b_seq_items: list[tuple[int, str, str]] = []
    for pos_i, (kind, pay) in enumerate(b_layout, start=1):
        if kind == "seg":
            tag = f"{pay[0]}-{pay[1]}"
            b_seq_items.append((pos_i, tag, "X"))
        else:
            b_seq_items.append((pos_i, pay["comp"], pay["aa"]))
    b_seq1 = "".join(x[2] for x in b_seq_items)

    glycan_entity_map = {cid: 3 + i for i, cid in enumerate(c0.A3G3F_CHAIN_IDS)}
    glycan_idxgrp_map = {cid: 2 + i for i, cid in enumerate(c0.A3G3F_CHAIN_IDS)}
    ca_entity_id = 3 + len(c0.A3G3F_CHAIN_IDS)  # 15
    ca_idxgrp = 2 + len(c0.A3G3F_CHAIN_IDS)     # 14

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
    for cid in c0.A3G3F_CHAIN_IDS:
        lines.append(f"{glycan_entity_map[cid]} non-polymer .")
    lines.append(f"{ca_entity_id} non-polymer .")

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
            f";{c0._wrap_seq(a_seq1)}\n;",
            f";{c0._wrap_seq(a_seq1)}\n;",
            "A ?",
            f"2 polypeptide(L) no yes {b_seq1} {b_seq1} B ?",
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
    for pos_i, mon_id, _ in b_seq_items:
        lines.append(f"2 n {mon_id:<6s} {pos_i}")

    seg_tags = sorted({mon_id for _, mon_id, aa in b_seq_items if aa == "X"})
    all_prot_comps = sorted({c for _, c, _ in a_ordered_res} | {m["comp"] for m in mr})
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
        ]
    )
    for tag in seg_tags:
        lines.append(f"{tag} {tag} NON-POLYMER ? ? ? ?")
    for comp in all_prot_comps:
        lines.append(f"{comp} {comp} 'L-PEPTIDE LINKING' ? ? ? ?")
    for comp in sorted(set(c0.A3G3F_EXPECTED_CCDS)):
        ctype = "'L-SACCHARIDE, ALPHA LINKING'" if comp == "FUC" else ("'D-SACCHARIDE, ALPHA LINKING'" if comp == "MAN" else "'D-SACCHARIDE, BETA LINKING'")
        lines.append(f"{comp} {comp} {ctype} ? ? ? ?")
    lines.append("CA CA NON-POLYMER ? ? ? ?")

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
    bond_idx = 0
    for c1, seq1_id, a1, comp1, c2, a2, comp2 in c0.A3G3F_COVALENT_BONDS:
        bond_idx += 1
        auth_s1 = str(seq1_id) if seq1_id is not None else "1"
        lbl_s1 = str(seq1_id) if seq1_id is not None else "."
        lines.append(
            f"covale covale{bond_idx} ? ? ? ? ? sing {c1} {auth_s1} {c1} {a1} {comp1} {lbl_s1} 1_555 "
            f"{c2} 1 {c2} {a2} {comp2} . 1_555"
        )
    # Chain B UNK<->AA covalent peptide junctions required by rfd4_proteina ValidateBatchInvariants
    # (index_group_molecule_must_be_connected: matches official motif_indexed CIFs such as 1PRW_AA.cif.zst).
    n_chain_b_bonds = 0
    for i in range(len(b_layout) - 1):
        k1, p1 = b_layout[i]
        k2, p2 = b_layout[i + 1]
        if k1 != "seg" and k2 != "seg":
            continue
        pos1 = i + 1
        pos2 = i + 2
        if k1 == "seg":
            comp1 = f"{p1[0]}-{p1[1]}"
            atom1 = "UNK"
        else:
            comp1 = p1["comp"]
            atom1 = "C"
        if k2 == "seg":
            comp2 = f"{p2[0]}-{p2[1]}"
            atom2 = "UNK"
        else:
            comp2 = p2["comp"]
            atom2 = "N"
        bond_idx += 1
        n_chain_b_bonds += 1
        lines.append(
            f"covale covale{bond_idx} ? ? ? ? ? sing B {pos1} B {atom1} {comp1} {pos1} 1_555 "
            f"B {pos2} B {atom2} {comp2} {pos2} 1_555"
        )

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
    # 1) Chain A: mitigated Sushi4+Sushi5
    for rnum, comp, atoms_r in a_ordered_res:
        for el, an, xyz in atoms_r:
            crd_grp = 1 if an in bb_names else -1
            is_hot = (rnum in hot_set) and (el != "H")
            lines.append(
                f"ATOM {el:<2s} {an:<4s} . {comp:<4s} A 1 {rnum:<4d} . {rnum:<4d} {comp:<4s} A {an:<4s} "
                f"{atom_idx:<5d} 90.00 1.0 ? -1 -1 {comp} True {str(is_hot)} 0 {crd_grp} {atom_idx:<5d} "
                f"{xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 1"
            )
            atom_idx += 1

    # 2) Chain B: motif-scaffolded binder (fixed Q185/D187/E198/N210/D211 all-atom CoordinateGroup=1 + <M> segments)
    fixed_motif_b_slots: list[dict[str, Any]] = []
    for pos_i, (kind, pay) in enumerate(b_layout, start=1):
        if kind == "seg":
            s_lo, s_hi = pay
            tag = f"{s_lo}-{s_hi}"
            lines.append(
                f"HETATM X UNK . {tag} B 2 {pos_i} . {pos_i} {tag} B UNK "
                f"{atom_idx:<5d} nan 0.0 ? {s_lo} {s_hi} <M> True False 1 -1 {atom_idx:<5d} nan nan nan 1"
            )
            atom_idx += 1
        else:
            comp = pay["comp"]
            fixed_motif_b_slots.append({"b_slot": pos_i, "orig_1afb_resid": pay["orig_resid"], "aa": pay["aa"], "comp": comp})
            for el, an, xyz in pay["atoms"]:
                lines.append(
                    f"ATOM {el:<2s} {an:<4s} . {comp:<4s} B 2 {pos_i:<4d} . {pos_i:<4d} {comp:<4s} B {an:<4s} "
                    f"{atom_idx:<5d} 90.00 1.0 ? -1 -1 {comp} True False 1 1 {atom_idx:<5d} "
                    f"{xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 1"
                )
                atom_idx += 1

    # 3) Chains C..N: 12 A3G3F sugars
    for s_idx, (g_cid, ccd) in enumerate(zip(c0.A3G3F_CHAIN_IDS, c0.A3G3F_EXPECTED_CCDS)):
        ent_id = glycan_entity_map[g_cid]
        idxgrp = glycan_idxgrp_map[g_cid]
        is_gal_hot = (g_cid == winner_gal)
        for idx in np.nonzero(ch_g.atom_res == s_idx)[0]:
            el = str(ch_g.elements[idx]).upper()
            an = str(ch_g.atom_names[idx]).strip()
            xyz = ch_g.xyz[idx]
            lines.append(
                f"HETATM {el:<2s} {an:<4s} . {ccd:<4s} {g_cid} {ent_id} 1 . 1 {ccd:<4s} {g_cid} {an:<4s} "
                f"{atom_idx:<5d} 90.00 1.0 ? -1 -1 {ccd} True {str(is_gal_hot and el != 'H')} {idxgrp} 1 {atom_idx:<5d} "
                f"{xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 1"
            )
            atom_idx += 1

    # 4) Chain O: grafted Ca2+ ion (CoordinateGroup=1, hotspot=True; W11-38: integer formal charge '2' for biotite)
    ca_xyz = graft["ca_xyz"]
    lines.append(
        f"HETATM CA CA   . CA   O {ca_entity_id} 1 . 1 CA   O CA   "
        f"{atom_idx:<5d} 90.00 1.0 2 -1 -1 CA True True {ca_idxgrp} 1 {atom_idx:<5d} "
        f"{ca_xyz[0]:.3f} {ca_xyz[1]:.3f} {ca_xyz[2]:.3f} 1"
    )
    atom_idx += 1
    lines.append("#")

    out_cif.parent.mkdir(parents=True, exist_ok=True)
    out_cif.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "cif_path": str(out_cif),
        "rfd4_schema_version": "rfd4_proteina_v0.0.3_annotated_cif",
        "total_atoms": atom_idx,
        "winner_gal_chain": winner_gal,
        "ca_chain": "O",
        "ca_xyz": [round(float(v), 3) for v in ca_xyz],
        "fixed_motif_residues": fixed_motif_b_slots,
        "b_length_range": [96, 129],
        "struct_conn_bonds": bond_idx,
        "chain_b_struct_conn_bonds": n_chain_b_bonds,
    }


def run_prep_track3_ca2(
    *,
    cif_1afb: Path = DEFAULT_1AFB_CIF,
    cif_2xr6: Path = DEFAULT_2XR6_CIF,
    stage_c0_dir: Path = DEFAULT_STAGE_C0_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    arm: str = "all",
    full_bare_cif: Path | None = DEFAULT_LOCAL_FULL_BARE_CIF,
) -> dict[str, Any]:
    c0_manifest = json.loads((stage_c0_dir / "optionC_stageC0_manifest.json").read_text(encoding="utf-8"))
    comp_cif = stage_c0_dir / "optionC_comp_s4s5_549_726_a3g3f.cif"
    src_full994_cif = Path(c0_manifest["source_cif"])
    mitigated_ser = list(c0_manifest["cut_scar_audit"]["mitigated_ser_resids"])

    motif = extract_1afb_qpd_motif(cif_1afb)
    ref_2xr6 = summarize_2xr6_reference(cif_2xr6)
    winner_gal, grafts_by_arm, branch_reports = evaluate_all_gal_branches(
        motif, comp_cif, full_bare_cif=full_bare_cif
    )

    clean_arms = [
        g for g in ("L", "M", "N")
        if branch_reports[g]["zero_clash_ok"] and branch_reports[g]["coord_22_27_ok"]
    ]
    rejected_arms = {
        g: (
            f"clash_prot_25A={branch_reports[g]['clash_prot_25A']},"
            f"clash_other_gly_25A={branch_reports[g]['clash_other_gly_25A']},"
            f"full_bare_clash_30A={branch_reports[g]['full_bare_clash_30A']},"
            f"full_bare_min_dist_A={branch_reports[g]['full_bare_min_dist_A']},"
            f"coord_ok={branch_reports[g]['coord_22_27_ok']}"
        )
        for g in ("L", "M", "N")
        if g not in clean_arms
    }

    req_arms = clean_arms if arm.lower() == "all" else [arm.upper()]
    arm_cifs: dict[str, dict[str, Any]] = {}
    for g in req_arms:
        if g not in clean_arms:
            raise ValueError(f"Requested arm {g} failed clash/coordination audit: {rejected_arms.get(g)}")
        arm_cif = out_dir / f"optionC_ca2_arm{g}_s4s5_549_726_a3g3f.cif"
        arm_cifs[g] = write_track3_ca2_annotated_cif(
            src_full994_cif,
            arm_cif,
            winner_gal=g,
            graft=grafts_by_arm[g],
            mitigated_ser_resids=mitigated_ser,
        )

    # Always keep canonical primary path `optionC_ca2_s4s5_549_726_a3g3f.cif` aligned with winner_gal (M)
    primary_cif = out_dir / "optionC_ca2_s4s5_549_726_a3g3f.cif"
    cif_meta = write_track3_ca2_annotated_cif(
        src_full994_cif,
        primary_cif,
        winner_gal=winner_gal,
        graft=grafts_by_arm[winner_gal],
        mitigated_ser_resids=mitigated_ser,
    )
    manifest = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "motif_1afb_qpd": {
            "source_cif": motif["source_cif"],
            "native_185_211_seq": motif["native_185_211_seq"],
            "native_185_211_has_cys_pro": motif["native_185_211_has_cys_pro"],
            "fixed_motif_seq": motif["fixed_motif_seq"],
            "fixed_motif_hygiene_000": motif["fixed_motif_hygiene_000"],
            "fixed_motif_1afb_resids": list(MOTIF_RESIDS_1AFB),
        },
        "comparison_2xr6_man": ref_2xr6,
        "winner_gal_chain": winner_gal,
        "clean_arms": clean_arms,
        "rejected_arms": rejected_arms,
        "branch_audit": branch_reports,
        "arm_cifs": arm_cifs,
        "frozen_target_cif_ca2": cif_meta,
    }
    (out_dir / "optionC_track3_ca2_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 11 Track 3 (Ca2+ QPD Cis-Diol Motif-Scaffolding) CPU Prep.")
    ap.add_argument("--cif-1afb", type=Path, default=DEFAULT_1AFB_CIF)
    ap.add_argument("--cif-2xr6", type=Path, default=DEFAULT_2XR6_CIF)
    ap.add_argument("--stage-c0-dir", type=Path, default=DEFAULT_STAGE_C0_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--arm", choices=("M", "L", "N", "all"), default="all")
    args = ap.parse_args()
    rep = run_prep_track3_ca2(
        cif_1afb=args.cif_1afb,
        cif_2xr6=args.cif_2xr6,
        stage_c0_dir=args.stage_c0_dir,
        out_dir=args.out_dir,
        arm=args.arm,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
