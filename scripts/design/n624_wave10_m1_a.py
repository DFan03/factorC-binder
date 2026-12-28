#!/usr/bin/env python3
"""Wave 10 Option M1-A Dry-Run Pipeline (Inert-SER-Wall Sushi4 + 12-Sugar A3G3F RFD4 -> LigandMPNN -> 2-Seed AF3).

Implements `glyco_binders/docs/WAVE10_M1_RECOVERY_V2_DIAGNOSIS.md` (Option M1-A):
  - `stage_m1a_ctrl_smoke`: Pre-run ~30 s AF3 calibration check on `WT_LECTIN-Gal3C-C173S-7A_ctl`
    (0-based indices `44,46,48,61,68,71,73` mutated to `Ala`, `templates=[]`, ALL homolog rows
    masked to `'-'` at those 7 query-aligned A3M columns): must fold (`apo_pLDDT >= 75`) and
    fail binding (`glyco_ipTM < 0.35`, `binds_glyco_ok == 0`).
  - `stage_m1a_gen_mpnn`: Build `<= 365`-token inert-`SER`-wall `Sushi4(549..632)` (`84 aa`,
    keeping `A:51` = `N624` as `ASN` for covalent `_struct_conn`) + all `12` `A3G3F` sugars
    (`146` atoms, `12` bonds, `C_HOT=true` on distal LacNAc `K,N` / `I,L`) + `115-135 aa`
    `cath_3_10_450` expandable scaffold -> `24` RFD4-Proteina v0.0.3 BBs (`bs=2`, `seed=4101`,
    dual-dir resume on `gen_rfd4*` & `gen_rfd4*_bs1`) -> Pre-MPNN gates (`full_bare_clash_3A <= 2`,
    `sushi4_clash_3A == 0`, `rg_norm <= 2.70`, `f_bur_gal >= 0.65`) -> lectin-biased LigandMPNN
    (`0 Cys / 0 Pro / 0 sequon`, `ala_frac <= 0.25`, top `<= 6` unique seqs across distinct BBs).
  - `stage_m1a_af3`: 2-seed orthogonal AF3 (`seed=1` & `seed=2`) on `Sushi4(549..632)+N624 A3G3F`
    + `bare_sushi4` + `apo` (+ `full994_a3g3f` on passers) with strict `min_seed` gating, plus
    all 3 calibrated controls (`WT_LECTIN-Gal3C-C173S`, `WT_LECTIN-Gal3C-C173S-7A_ctl`,
    `ntf2_04_pocket_ala_ctl`). Emits `m1_a_summary.tsv`, `m1_a_promoted.tsv`, `m1_a_denovo_only.tsv`.
  - `stage_report`: Aggregate timings, control calibration, circuit-breaker status, and Argon audits.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import logging
import os
import subprocess
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

DESIGN_DIR = Path(__file__).resolve().parent
HALL_DIR = DESIGN_DIR.parent / "hallucination"
COLAB_DIR = DESIGN_DIR.parent / "colab"
REPO_ROOT = DESIGN_DIR.parent.parent
for _p in (str(DESIGN_DIR), str(HALL_DIR), str(COLAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_common as cc  # noqa: E402
import n624_glyco_bench as gb  # noqa: E402
import n624_wave10_colab_scorer as cs  # noqa: E402
import n624_wave10_dryrun as w10  # noqa: E402
import n624_wave10_m1_whole_enzyme_check as m1w  # noqa: E402
import n624_wave10_m1v2_pocket as m1p  # noqa: E402
import n624_wave10_recovery_dryrun as rec  # noqa: E402
import prep_m2_sushi345_crop as prep_m2  # noqa: E402
from af3_hall import predictor as hall_pred  # noqa: E402
from af3_hall import scoring as hall_score  # noqa: E402
from af3_hall import structure as hall_struct  # noqa: E402

LOG = logging.getLogger("n624_wave10_m1_a")

# ---------------- Default Server Paths & Spec Constants ----------------
DEFAULT_RUN_DIR = "<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m1_a"
DEFAULT_FULL_BARE_CIF = rec.DEFAULT_FULL_BARE_CIF
DEFAULT_FULL_BARE_JSON = rec.DEFAULT_FULL_BARE_JSON
DEFAULT_ARM2_CIF = rec.DEFAULT_ARM2_CIF
DEFAULT_GAL3C_MSA_JSON = rec.DEFAULT_GAL3C_MSA_JSON
DEFAULT_PILOT_DIR = rec.DEFAULT_M1V3_PILOT_DIR
DEFAULT_JAX_CACHE = rec.DEFAULT_JAX_CACHE
DEFAULT_RFD4_DIR = rec.DEFAULT_RFD4_DIR
DEFAULT_RFD4_GEN = rec.DEFAULT_RFD4_GEN
DEFAULT_RFD4_DATA = rec.DEFAULT_RFD4_DATA
DEFAULT_MPNN_PY = rec.DEFAULT_MPNN_PY
DEFAULT_MPNN_DIR = rec.DEFAULT_MPNN_DIR
DEFAULT_LIG_MPNN_CKPT = "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_v_32_010_25.pt"
DEFAULT_SC_MPNN_CKPT = rec.DEFAULT_SC_MPNN_CKPT

M1_A_CATH_CODE = "3.10.450.x"
M1_A_SEG_MIN = 115
M1_A_SEG_MAX = 135
M1_A_WALL_RANGE = (m1w.SUSHI4_CROP_START, m1w.SUSHI4_CROP_END)  # (549, 632), 84 aa
M1_A_N624_LOCAL_RES = m1w.SUSHI4_CROP_N624_RES  # 51 (599 - 549 + 1)
M1_A_MAX_TOKENS = 365  # 84 + 146 + 135 <= 384

GAL3C_7A_POSITIONS_0BASED: tuple[int, ...] = (44, 46, 48, 61, 68, 71, 73)
GAL3C_7A_EXPECTED_WT: tuple[str, ...] = ("H", "N", "R", "N", "W", "E", "R")

# Fallback 1-based pocket positions on ntf2_04 if pilot CIF is absent in offline unit tests
DEFAULT_NTF2_04_POCKET_1BASED: tuple[int, ...] = (12, 15, 29, 34, 38, 41, 56, 60, 74, 78, 92, 96)

M1_A_BRANCH_ARMS: dict[str, tuple[dict[str, Any], ...]] = {
    "split_kn_il": (
        {"tag": "kn", "distal_hotspot_chains": ("K", "N"), "gal_chains": ("N",), "seed_offset": 0},
        {"tag": "il", "distal_hotspot_chains": ("I", "L"), "gal_chains": ("L",), "seed_offset": 1},
    ),
    "kn_only": (
        {"tag": "kn", "distal_hotspot_chains": ("K", "N"), "gal_chains": ("N",), "seed_offset": 0},
    ),
}


def _as_float(val: Any, default: float = 0.0) -> float:
    return rec._as_float(val, default)


def _as_int(val: Any, default: int = 0) -> int:
    return rec._as_int(val, default)


# ---------------- Calibrated In-Silico Controls (Spec §2.2) ----------------
def build_gal3c_7a_sequence(wt_seq: str = cs.GAL3C_C173S_SEQ) -> str:
    """Mutate canonical 7 beta-Gal pocket residues (`44,46,48,61,68,71,73`) of `GAL3C_C173S_SEQ` to `A`."""
    seq = str(wt_seq).strip().upper()
    chars = list(seq)
    for pos, exp_wt in zip(GAL3C_7A_POSITIONS_0BASED, GAL3C_7A_EXPECTED_WT):
        if pos >= len(chars) or chars[pos] != exp_wt:
            got = chars[pos] if pos < len(chars) else "<OOB>"
            raise ValueError(f"Expected {exp_wt!r} at 0-based index {pos} in WT Gal3C, got {got!r}")
        chars[pos] = "A"
    return "".join(chars)


GAL3C_C173S_7A_SEQ: str = build_gal3c_7a_sequence(cs.GAL3C_C173S_SEQ)


def mask_a3m_columns(
    a3m_text: str,
    mask_cols_0based: Sequence[int],
    *,
    query_mut_aa: str = "A",
    homolog_mask_char: str = "-",
    expected_query_wt: Mapping[int, str] | None = None,
) -> str:
    """Mask query-aligned columns in an A3M alignment while preserving lowercase insertions untouched.

    - Record 0 (query): replaces match columns in `mask_cols_0based` with `query_mut_aa` (default `'A'`).
    - Records 1..N-1 (homologs): replaces match columns (uppercase letters or `'-'`) at those exact
      query-aligned column indices with `homolog_mask_char` (default `'-'`), leaving lowercase
      insertion characters untouched without advancing the match-column cursor.
    """
    if not str(a3m_text or "").strip():
        return str(a3m_text or "")
    recs = hall_pred.parse_a3m(a3m_text)
    if not recs:
        return a3m_text
    mask_set = {int(c) for c in mask_cols_0based}
    max_col = max(mask_set) if mask_set else -1

    out_chunks: list[str] = []
    for rec_idx, (hdr, seq) in enumerate(recs):
        chars = list(seq)
        col = 0
        for i, ch in enumerate(chars):
            if ch.islower():
                continue
            if col in mask_set:
                if rec_idx == 0:
                    if expected_query_wt and col in expected_query_wt:
                        if ch.upper() != str(expected_query_wt[col]).upper():
                            raise ValueError(
                                f"A3M query col {col} is {ch!r}, expected {expected_query_wt[col]!r}"
                            )
                    chars[i] = query_mut_aa.upper()
                else:
                    chars[i] = homolog_mask_char
            col += 1
        if rec_idx == 0 and col <= max_col:
            raise ValueError(f"A3M query row has only {col} match columns; need > {max_col}")
        out_chunks.append(f"{hdr}\n{''.join(chars)}\n")
    return "".join(out_chunks)


def mask_gal3c_7a_msa_payload(
    gal3c_msa_json: Path | Mapping[str, Any],
    *,
    wt_seq: str = cs.GAL3C_C173S_SEQ,
    positions_0based: Sequence[int] = GAL3C_7A_POSITIONS_0BASED,
) -> dict[str, Any]:
    """Build `WT_LECTIN-Gal3C-C173S-7A_ctl` AF3 MSA JSON: 7 Ala in query, `'-'` in all homologs, `templates=[]`."""
    if isinstance(gal3c_msa_json, (str, Path)):
        payload = json.loads(Path(gal3c_msa_json).read_text(encoding="utf-8"))
    else:
        payload = copy.deepcopy(dict(gal3c_msa_json))

    mut_seq = build_gal3c_7a_sequence(wt_seq)
    exp_map = {int(p): str(wt_seq).strip().upper()[int(p)] for p in positions_0based}

    prot: dict[str, Any] | None = None
    if "sequences" in payload:
        for ent in payload["sequences"]:
            if isinstance(ent, dict) and "protein" in ent:
                prot = ent["protein"]
                break
    elif isinstance(payload, dict):
        prot = payload
    if prot is None:
        raise ValueError("No protein entry found in Gal3C MSA JSON payload")

    prot["sequence"] = mut_seq
    raw_unpaired = str(prot.get("unpairedMsa") or "")
    prot["unpairedMsa"] = (
        mask_a3m_columns(
            raw_unpaired,
            positions_0based,
            query_mut_aa="A",
            homolog_mask_char="-",
            expected_query_wt=exp_map,
        )
        if raw_unpaired.strip()
        else f">query\n{mut_seq}\n"
    )
    raw_paired = str(prot.get("pairedMsa") or "")
    prot["pairedMsa"] = (
        mask_a3m_columns(
            raw_paired,
            positions_0based,
            query_mut_aa="A",
            homolog_mask_char="-",
            expected_query_wt=exp_map,
        )
        if raw_paired.strip()
        else ""
    )
    prot["templates"] = []
    return payload


def build_gal3c_7a_msa_fields(
    gal3c_msa_json: Path | Mapping[str, Any],
    *,
    wt_seq: str = cs.GAL3C_C173S_SEQ,
) -> tuple[str, str, list[Any]]:
    """Return `(unpairedMsa, pairedMsa, [])` for `WT_LECTIN-Gal3C-C173S-7A_ctl`."""
    patched = mask_gal3c_7a_msa_payload(gal3c_msa_json, wt_seq=wt_seq)
    mut_seq = build_gal3c_7a_sequence(wt_seq)
    unpaired, paired, templates = hall_pred.extract_msa_fields(patched, mut_seq)
    return unpaired, paired, list(templates)


def make_ntf2_pocket_ala_control(
    wt_seq: str,
    pocket_positions_1based: Sequence[int],
) -> str:
    """Mutate ONLY sugar-pocket positions of `ntf2_04` to `Ala`/`Ser`, preserving NTF2 core & `0/0/0` hygiene."""
    src = str(wt_seq).strip().upper()
    chars = list(src)
    valid_pos = sorted({int(p) for p in pocket_positions_1based if 1 <= int(p) <= len(chars)})
    if not valid_pos:
        raise ValueError("No valid 1-based pocket positions provided for ntf2_04_pocket_ala_ctl")
    for idx_k, pos1 in enumerate(valid_pos):
        p0 = pos1 - 1
        cand_aa = "A" if (idx_k % 2 == 0) else "S"
        # Avoid introducing an N-X-S/T sequon when writing 'S'
        if cand_aa == "S" and p0 >= 2 and chars[p0 - 2] == "N":
            cand_aa = "A"
        chars[p0] = cand_aa
    out_seq = "".join(chars)
    hyg = w10.count_seq_hygiene(out_seq)
    if hyg["hygiene_000_ok"] != 1:
        # Fallback: set any sequon-participating pocket site to 'A'
        for pos1 in valid_pos:
            chars[pos1 - 1] = "A"
        out_seq = "".join(chars)
        hyg = w10.count_seq_hygiene(out_seq)
    if hyg["hygiene_000_ok"] != 1 or out_seq == src:
        raise ValueError(f"Failed to create clean 0/0/0 ntf2_04_pocket_ala_ctl: {hyg}")
    return out_seq


# ---------------- Inert-SER-Wall Sushi4 + 12-Sugar A3G3F Crop Generator ----------------
def build_m1_a_inert_wall_crop(
    full_bare_cif: Path,
    arm2_a3g3f_cif: Path,
    out_dir: Path,
    *,
    wall_range: tuple[int, int] = M1_A_WALL_RANGE,
    n624_full_bare: int = m1w.FULL_BARE_N624_RES,
    seg_min: int = M1_A_SEG_MIN,
    seg_max: int = M1_A_SEG_MAX,
    cath_code: str = M1_A_CATH_CODE,
    distal_hotspot_chains: Sequence[str] = ("K", "N"),
    wall_aa: str = "SER",
    max_total_tokens: int = M1_A_MAX_TOKENS,
    stem: str = "m1_a_sushi4_inert_a3g3f_kn_crop",
) -> dict[str, Any]:
    """Build RFD4 v0.0.3 annotated mmCIF for Option M1-A (`<= 365 <= 384` tokens).

    - Chain A: `Sushi4(549..632)` renumbered `1..84`. All residues except `A:51` (`N624`) are
      mutated to inert `SER` with backbone `N,CA,C,O` atoms only (`C_CRDGRP=1`, `C_SEQ=SER`,
      `C_HOT=False`). Residue `A:51` stays `ASN` (full heavy atoms, backbone `C_CRDGRP=1`,
      sidechain `-1`, `C_HOT=False`) so the covalent `A:51 ND2 -> C:1 C1 NAG` bond is valid.
    - Chains `C..N`: all `12` `A3G3F` sugars (`146` heavy atoms, `12` `_struct_conn` bonds,
      `C_CRDGRP=1`, `C_HOT=True` + `C_HB=BOTH` + `C_PISTACK=True` ONLY on `distal_hotspot_chains`).
    - Chain B: expandable `115-135 aa` `cath_3_10_450` (`3.10.450.x`) scaffold segment.
    """
    wall_comp = str(wall_aa).strip().upper()
    if wall_comp not in prep_m2.AA3_TO_1:
        raise ValueError(f"Unsupported wall_aa={wall_aa!r}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fb_atoms = prep_m2.parse_cif_atoms(Path(full_bare_cif))
    a2_atoms = prep_m2.parse_cif_atoms(Path(arm2_a3g3f_cif))

    w_lo, w_hi = int(wall_range[0]), int(wall_range[1])
    n624_local = int(n624_full_bare) - w_lo + 1
    bb_names = {"N", "CA", "C", "O"}

    wall_atoms_raw = [
        a for a in fb_atoms if str(a["chain"]) == "A" and w_lo <= int(a["resnum"]) <= w_hi
    ]
    wall_atoms_raw.sort(key=lambda a: int(a["resnum"]))
    if not wall_atoms_raw:
        raise ValueError(f"No Chain A residues found in {wall_range} of {full_bare_cif}")

    wall_atoms: list[dict[str, Any]] = []
    n_inert_res: set[int] = set()
    n_asn_atoms = 0
    for a in wall_atoms_raw:
        local_r = int(a["resnum"]) - w_lo + 1
        an = str(a["atom"]).strip()
        ac = dict(a)
        ac["resnum"] = local_r
        if local_r == n624_local:
            ac["comp"] = "ASN"
            wall_atoms.append(ac)
            n_asn_atoms += 1
        else:
            if an not in bb_names:
                continue
            ac["comp"] = wall_comp
            wall_atoms.append(ac)
            n_inert_res.add(local_r)

    res_comp: dict[int, str] = {}
    for a in wall_atoms:
        res_comp.setdefault(int(a["resnum"]), str(a["comp"]).upper())
    ordered_res = sorted(res_comp)
    if n624_local not in res_comp or res_comp[n624_local] != "ASN":
        raise ValueError(f"N624 anchor A:{n624_local} missing or not ASN in {full_bare_cif}")

    glycan_atoms = prep_m2.graft_core_glycan_onto_full_bare(
        fb_atoms, a2_atoms, chains=prep_m2.FULL_A3G3F_GLYCAN_CHAINS
    )
    if len(glycan_atoms) != 146:
        raise ValueError(f"Expected 146 A3G3F heavy atoms across C..N, got {len(glycan_atoms)}")

    total_tokens = len(ordered_res) + len(glycan_atoms) + int(seg_max)
    if total_tokens > int(max_total_tokens) or total_tokens > 384:
        raise ValueError(
            f"Crop {stem} exceeds token cap ({max_total_tokens}/384): "
            f"{len(ordered_res)} wall + {len(glycan_atoms)} gly + {seg_max} binder = {total_tokens}"
        )

    seq1 = "".join(prep_m2.AA3_TO_1.get(res_comp[r], "X") for r in ordered_res)
    exp_tag = f"{int(seg_min)}-{int(seg_max)}"
    glycan_chains = list(dict.fromkeys(str(a["chain"]) for a in glycan_atoms))
    glycan_chain_set = set(glycan_chains)
    glycan_entity_map = {ch: 3 + idx for idx, ch in enumerate(glycan_chains)}
    hot_chains = {str(c).strip() for c in distal_hotspot_chains}
    hb_atom_set = set(m1p.V3_HBOND_SUGAR_ATOMS)
    pi_atom_set = set(hall_struct.PYRANOSE_RING_ATOMS)

    cif_path = out_dir / f"{stem}.cif"
    lines: list[str] = [
        f"data_{cif_path.name}",
        "#",
        f"_entry.id       {cif_path.name}",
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
            f";{prep_m2._wrap_seq(seq1)}\n;",
            f";{prep_m2._wrap_seq(seq1)}\n;",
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
    for comp in sorted({str(a["comp"]).upper() for a in glycan_atoms}):
        if comp == "FUC":
            ctype = "'L-SACCHARIDE, ALPHA LINKING'"
        elif comp == "MAN":
            ctype = "'D-SACCHARIDE, ALPHA LINKING'"
        else:
            ctype = "'D-SACCHARIDE, BETA LINKING'"
        lines.append(f"{comp} {comp} {ctype} ? ? ? ?")

    # 12 covalent _struct_conn bonds (covale1 anchored at local A:51 ASN ND2 -> C:1 C1 NAG)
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
    n_struct_conn = 0
    for idx_b, (c1, seq1_id, a1, comp1, c2, a2, comp2) in enumerate(prep_m2.A3G3F_COVALENT_BONDS, start=1):
        if c2 not in glycan_chain_set:
            continue
        if c1 == "A":
            auth_s1 = str(n624_local)
            lbl_s1 = str(n624_local)
        else:
            auth_s1 = "1"
            lbl_s1 = "."
        lines.append(
            f"covale covale{idx_b} ? ? ? ? ? sing {c1} {auth_s1} {c1} {a1} {comp1} {lbl_s1} 1_555 "
            f"{c2} 1 {c2} {a2} {comp2} . 1_555"
        )
        n_struct_conn += 1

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
            "_atom_site.condition_rasa-binned_1_atom",
            "_atom_site.condition_hbond_1_atom",
            "_atom_site.condition_pistack_1_atom",
            "_atom_site.condition_index-group_1_token",
            "_atom_site.condition_cath-label_1_residue",
            "_atom_site.condition_CoordinateGroup_1_atom",
            "_atom_site.atom_array_index",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
            "_atom_site.pdbx_PDB_model_num",
        ]
    )

    atom_idx = 0
    n_crdgrp_bb = 0
    n_hot_gly = 0
    n_hb_gly = 0
    n_pi_gly = 0

    for a in wall_atoms:
        rnum = int(a["resnum"])
        comp = str(a["comp"]).upper()
        an = str(a["atom"]).strip()
        el = str(a["el"]).upper()
        is_bb = an in bb_names
        crd_grp = 1 if is_bb else -1
        if is_bb:
            n_crdgrp_bb += 1
        x, y, z = a["xyz"]
        lines.append(
            f"ATOM {el:<2s} {an:<4s} . {comp:<4s} A 1 {rnum:<4d} . {rnum:<4d} {comp:<4s} A {an:<4s} "
            f"{atom_idx:<5d} {a['b_iso']} 1.0 ? -1 -1 {comp} True False 0 0 False 0 x.x.x.x {crd_grp} "
            f"{atom_idx:<5d} {x:.3f} {y:.3f} {z:.3f} 1"
        )
        atom_idx += 1

    lines.append(
        f"HETATM X UNK . {exp_tag} B 2 1 . 1 {exp_tag} B UNK "
        f"{atom_idx:<5d} nan 0.0 ? {int(seg_min)} {int(seg_max)} <M> True False 0 0 False 1 {cath_code} -1 "
        f"{atom_idx:<5d} nan nan nan 1"
    )
    atom_idx += 1

    for a in glycan_atoms:
        ch = str(a["chain"])
        comp = str(a["comp"]).upper()
        an = str(a["atom"]).strip()
        el = str(a["el"]).upper()
        ent_id = glycan_entity_map[ch]
        is_hot = ch in hot_chains
        hb_val = 3 if (is_hot and an in hb_atom_set) else 0
        is_pi = is_hot and (an in pi_atom_set)
        if is_hot:
            n_hot_gly += 1
        if hb_val > 0:
            n_hb_gly += 1
        if is_pi:
            n_pi_gly += 1
        x, y, z = a["xyz"]
        lines.append(
            f"HETATM {el:<2s} {an:<4s} . {comp:<4s} {ch} {ent_id} 1 . 1 {comp:<4s} {ch} {an:<4s} "
            f"{atom_idx:<5d} {a['b_iso']} 1.0 ? -1 -1 {comp} True {str(is_hot)} 0 {hb_val} {str(is_pi)} "
            f"0 x.x.x.x 1 {atom_idx:<5d} {x:.3f} {y:.3f} {z:.3f} 1"
        )
        atom_idx += 1

    lines.append("#")
    cif_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    spec_path = out_dir / f"{stem}_spec.yaml"
    spec_path.write_text(
        f"{stem}:\n  input: {cif_path}\n  input_as_annotated_cif: true\n",
        encoding="utf-8",
    )

    mapping = {
        "source_full_bare_cif": str(full_bare_cif),
        "source_arm2_cif": str(arm2_a3g3f_cif),
        "crop_cif": str(cif_path),
        "spec_yaml": str(spec_path),
        "wall_full_bare_range": [w_lo, w_hi],
        "n_wall_residues": len(ordered_res),
        "n_inert_wall_residues": len(n_inert_res),
        "wall_aa": wall_comp,
        "n624_local_res": n624_local,
        "n_n624_asn_atoms": n_asn_atoms,
        "n_glycan_heavy_atoms": len(glycan_atoms),
        "n_glycan_chains": len(glycan_chains),
        "n_struct_conn_bonds": n_struct_conn,
        "binder_seg_range": [int(seg_min), int(seg_max)],
        "cath_code": str(cath_code),
        "distal_hotspot_chains": sorted(hot_chains),
        "max_total_tokens_with_binder": total_tokens,
        "n_crdgrp_bb_atoms": n_crdgrp_bb,
        "n_hot_glycan_atoms": n_hot_gly,
        "n_hb_glycan_atoms": n_hb_gly,
        "n_pistack_glycan_atoms": n_pi_gly,
        "seq1": seq1,
    }
    (out_dir / f"{stem}_map.json").write_text(json.dumps(mapping, indent=2) + "\n", encoding="utf-8")
    return mapping


def verify_rfd4_annotated_cif_roundtrip(
    cif_path: Path,
    *,
    distal_hotspot_chains: Sequence[str],
    cath_code: str = M1_A_CATH_CODE,
    expected_n_glycan_atoms: int = 146,
) -> dict[str, int]:
    """Assert exact RFD4 v0.0.3 `load_condition_spec_inputs` + `run_pipeline_validation` roundtrip."""
    from atomworks.io.utils.annotator import ensure_annotations
    from rfproteina.conditions import (
        C_CATH,
        C_CRDGRP,
        C_HB,
        C_HOT,
        C_IDXGRP,
        C_PISTACK,
        C_RAS,
        HBondEnum,
        RasaEnum,
    )
    from rfproteina.conditions_reporting import run_pipeline_validation
    from rfproteina.inference_utils.condition_spec import load_condition_spec_inputs

    reloaded = load_condition_spec_inputs([Path(cif_path)], as_annotated_cif=True)
    ensure_annotations(reloaded, "is_ligand")
    run_pipeline_validation(reloaded)

    distal_list = [str(c) for c in distal_hotspot_chains]
    gly_mask = reloaded.is_ligand & (reloaded.element != "H")
    if int(gly_mask.sum()) != int(expected_n_glycan_atoms):
        raise AssertionError(
            f"Roundtrip glycan heavy atom count mismatch in {cif_path}: "
            f"{int(gly_mask.sum())} != {int(expected_n_glycan_atoms)}"
        )

    distal_mask = gly_mask & np.isin(reloaded.chain_id, distal_list)
    non_target = (reloaded.chain_id == "A") | (gly_mask & (~np.isin(reloaded.chain_id, distal_list)))

    stats: dict[str, int] = {"n_atoms": int(len(reloaded)), "n_glycan_atoms": int(gly_mask.sum())}
    for cond in (C_HOT, C_HB, C_PISTACK):
        m = cond.mask(reloaded, default="generate")
        n_on = int(m[distal_mask].sum())
        n_off = int(m[non_target].sum())
        if n_on == 0:
            raise AssertionError(f"Roundtrip dropped {cond.name} on distal chains {distal_list} in {cif_path}")
        if n_off != 0:
            raise AssertionError(f"Roundtrip leaked {cond.name} onto wall/non-target ({n_off}) in {cif_path}")
        stats[f"n_{cond.name}"] = n_on

    hb_ann = C_HB.annotation(reloaded, default="generate")
    if not np.any(hb_ann[distal_mask] == int(HBondEnum.BOTH)):
        raise AssertionError(f"Roundtrip missing HBondEnum.BOTH ({int(HBondEnum.BOTH)}) in {cif_path}")

    ras_mask = C_RAS.mask(reloaded, default="generate")
    ras_ann = C_RAS.annotation(reloaded, default="generate")
    if int(ras_mask.sum()) != 0 or not np.all(ras_ann == int(RasaEnum.UNSPECIFIED)):
        raise AssertionError(f"Roundtrip has non-UNSPECIFIED C_RAS in {cif_path}")

    b_mask = reloaded.chain_id == "B"
    cath_ann = C_CATH.annotation(reloaded, default="generate")
    if not np.any(b_mask) or not np.all(cath_ann[b_mask] == str(cath_code)):
        raise AssertionError(f"Roundtrip C_CATH on Chain B != {cath_code!r} in {cif_path}")

    crd_ann = C_CRDGRP.annotation(reloaded, default="generate")
    if not np.all(crd_ann[gly_mask] == 1) or not np.all(crd_ann[b_mask] == -1):
        raise AssertionError(f"Roundtrip C_CRDGRP mismatch on glycan/Chain B in {cif_path}")

    idxgrp_ann = C_IDXGRP.annotation(reloaded, default="generate")
    if not np.all(idxgrp_ann[reloaded.chain_id == "A"] == 0) or not np.all(idxgrp_ann[gly_mask] == 0):
        raise AssertionError(f"Roundtrip C_IDXGRP must be 0 across covalently linked A+glycans in {cif_path}")
    if not np.all(idxgrp_ann[b_mask] == 1):
        raise AssertionError(f"Roundtrip C_IDXGRP must be 1 on Chain B in {cif_path}")

    n_bonds = int(len(reloaded.bonds.as_array())) if reloaded.bonds is not None else 0
    if n_bonds == 0:
        raise AssertionError(f"Roundtrip loaded 0 covalent bonds in {cif_path}")
    stats["n_bonds"] = n_bonds
    return stats


# ---------------- Pre-MPNN & 2-Seed AF3 Pass Gates (Spec §4) ----------------
def evaluate_m1_a_pre_mpnn_gate(metrics: Mapping[str, Any]) -> int:
    """Spec §4 Step 2 pre-MPNN gate: `full_bare_clash_3A <= 2`, `sushi4_clash_3A == 0`, `rg_norm <= 2.70`, `f_bur_gal >= 0.65`."""
    return int(
        _as_int(metrics.get("full_bare_clash_3A"), 999) <= 2
        and _as_int(metrics.get("sushi4_clash_3A"), 999) == 0
        and _as_float(metrics.get("rg_norm"), 99.0) <= 2.70
        and _as_float(metrics.get("f_bur_gal"), 0.0) >= 0.65
        and _as_int(metrics.get("globularity_ok"), 0) == 1
    )


def evaluate_m1_a_pass(row: Mapping[str, Any]) -> int:
    """Spec §4 Step 3 hard 2-seed pass gate (BOTH seeds must pass — zero single-seed flukes)."""
    if _as_int(row.get("is_ctl")) == 1 or str(row.get("design_id", "")).upper().startswith("WT_LECTIN"):
        return 0
    g_ip = _as_float(row.get("glyco_ipTM"))
    b_ip = _as_float(row.get("bare_sushi4_ipTM"), 1.0)
    return int(
        _as_int(row.get("binds_glyco_ok")) == 1
        and g_ip >= 0.40
        and _as_float(row.get("ipsae_glycan_min")) >= 0.20
        and _as_int(row.get("glyco_stereo_ok")) == 1
        and _as_int(row.get("m1_n624_gly_c45")) >= 15
        and _as_int(row.get("m1_n624_hbonds")) >= 6
        and _as_int(row.get("m1_sushi4_c45"), 999) <= 5
        and _as_float(row.get("protein_ipTM"), 1.0) <= 0.20
        and b_ip < 0.25
        and (g_ip - b_ip) >= 0.25
        and _as_int(row.get("full_bare_clash_3A"), 999) == 0
        and _as_float(row.get("binder_pLDDT")) >= 75.0
        and _as_float(row.get("apo_pLDDT")) >= 75.0
        and _as_int(row.get("apo_monomer_ok")) == 1
        and _as_float(row.get("rg_norm"), 99.0) <= 2.70
        and (
            row.get("max_single_helix_frac") in (None, "")
            or _as_float(row.get("max_single_helix_frac"), 1.0) <= 0.55
        )
        and (
            row.get("globularity_ok") in (None, "")
            or _as_int(row.get("globularity_ok"), 0) == 1
        )
        and _as_int(row.get("cys_cnt"), 1) == 0
        and _as_int(row.get("pro_cnt"), 1) == 0
        and _as_int(row.get("sequon_cnt"), 1) == 0
    )


def evaluate_m1_a_circuit_breaker(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Spec §4 circuit breaker: if 0 de novo rows reach 2-seed `glyco_ipTM >= 0.25` & `glyco_stereo_ok == 1`, STOP."""
    denovo = [
        r for r in rows
        if _as_int(r.get("is_ctl")) != 1 and not str(r.get("design_id", "")).upper().startswith("WT_LECTIN")
    ]
    n_025_stereo = sum(
        1 for r in denovo
        if _as_float(r.get("glyco_ipTM")) >= 0.25 and _as_int(r.get("glyco_stereo_ok")) == 1
    )
    n_pass = sum(1 for r in denovo if _as_int(r.get("m1_a_pass")) == 1)
    return {
        "n_denovo_evaluated": len(denovo),
        "n_reach_025_stereo": n_025_stereo,
        "n_hard_pass": n_pass,
        "circuit_breaker_stop": n_025_stereo == 0,
    }


def _compute_m1_a_bb_metrics(
    cif_path: Path,
    full_bare_atoms: Sequence[Mapping[str, Any]],
    *,
    gal_chains: Sequence[str],
    n624_local_res: int = M1_A_N624_LOCAL_RES,
) -> dict[str, Any]:
    """Compute pre-MPNN geometry/clash/gal-burial metrics for one generated RFD4 M1-A backbone."""
    atoms = cc.parse_struct_heavy_atoms(cif_path)
    wall_a = [a for a in atoms if str(a["chain"]) == "A"]
    b_atoms = [a for a in atoms if str(a["chain"]) == "B"]
    s_atoms = [a for a in atoms if str(a["chain"]) in set(cc.A3G3F_ALL_SUGAR_CHAINS)]
    if not b_atoms or not s_atoms:
        raise ValueError(f"Missing binder or sugar atoms in {cif_path}")

    glob = cc.compute_globularity_metrics(atoms, chain_id="B")
    b_xyz = np.asarray([a["xyz"] for a in b_atoms], dtype=np.float64)

    # Clash against Sushi4(549..632) wall in generated frame
    if wall_a:
        w_xyz = np.asarray([a["xyz"] for a in wall_a], dtype=np.float64)
        sushi4_clash_3a = int(np.sum(np.linalg.norm(b_xyz[:, None, :] - w_xyz[None, :, :], axis=-1) < 3.0))
    else:
        sushi4_clash_3a = 0

    # Clash against full 994-aa Factor C (Kabsch-aligning local Sushi4 1..63 onto full_bare 549..611)
    fb_s4_ca = {
        int(a["resnum"]): a["xyz"]
        for a in full_bare_atoms
        if str(a["chain"]) == "A" and str(a["atom"]).strip() == "CA" and 549 <= int(a["resnum"]) <= 611
    }
    pred_s4_ca = {
        int(a["resnum"]): a["xyz"]
        for a in wall_a
        if str(a["atom"]).strip() == "CA" and 1 <= int(a["resnum"]) <= 63
    }
    common_pairs = [(r, r + 548) for r in range(1, 64) if r in pred_s4_ca and (r + 548) in fb_s4_ca]
    if len(common_pairs) >= 3:
        rot, trans, _ = cc.kabsch_align(
            np.asarray([pred_s4_ca[p] for p, _ in common_pairs], dtype=np.float64),
            np.asarray([fb_s4_ca[f] for _, f in common_pairs], dtype=np.float64),
        )
        b_fb = b_xyz @ rot + trans
        fb_xyz = np.asarray([a["xyz"] for a in full_bare_atoms if str(a["chain"]) == "A"], dtype=np.float64)
        full_bare_clash_3a = int(np.sum(np.linalg.norm(b_fb[:, None, :] - fb_xyz[None, :, :], axis=-1) < 3.0))
    else:
        full_bare_clash_3a = 999

    # Target Gal burial fraction f_bur_gal (Shrake-Rupley SASA in A^2 via cc.shrake_rupley_atom_sasa)
    gal_set = set(gal_chains)
    gal_idx = [i for i, a in enumerate(s_atoms) if str(a["chain"]) in gal_set]
    if gal_idx:
        s_xyz = np.asarray([a["xyz"] for a in s_atoms], dtype=np.float64)
        s_els = [str(a.get("el") or "C").upper() for a in s_atoms]
        sasa_free = cc.shrake_rupley_atom_sasa(s_xyz, s_els, probe_radius=1.4, n_points=96)
        d_bs = np.linalg.norm(b_xyz[:, None, :] - s_xyz[None, :, :], axis=-1)
        near_b_idx = np.where(d_bs.min(axis=1) <= 12.0)[0].tolist()
        if near_b_idx:
            nb_xyz = b_xyz[near_b_idx]
            nb_els = [str(b_atoms[i].get("el") or "C").upper() for i in near_b_idx]
            sasa_cpx = cc.shrake_rupley_atom_sasa(
                np.vstack([s_xyz, nb_xyz]),
                s_els + nb_els,
                probe_radius=1.4,
                n_points=96,
            )[: len(s_atoms)]
        else:
            sasa_cpx = sasa_free.copy()
        tot_free = float(sasa_free[gal_idx].sum())
        tot_cpx = float(sasa_cpx[gal_idx].sum())
        f_bur_gal = round(max(0.0, (tot_free - tot_cpx) / tot_free), 4) if tot_free > 1e-6 else 0.0
        gal_c45 = int((d_bs[:, gal_idx] <= 4.5).sum())
    else:
        f_bur_gal = 0.0
        gal_c45 = 0

    out = {
        **glob,
        "sushi4_clash_3A": sushi4_clash_3a,
        "full_bare_clash_3A": full_bare_clash_3a,
        "f_bur_gal": f_bur_gal,
        "gal_c45": gal_c45,
        "n624_local_res": int(n624_local_res),
    }
    out["m1_a_pre_mpnn_ok"] = evaluate_m1_a_pre_mpnn_gate(out)
    return out


def run_m1_a_ligand_mpnn_for_shortlist(
    shortlist: Sequence[Mapping[str, Any]],
    *,
    mpnn_py: str,
    mpnn_dir: Path,
    mpnn_out_dir: Path,
    lig_ckpt: str,
    sc_ckpt: str,
    base_seed: int = 4101,
    keep_top_per_bb: int = 1,
    max_ala_frac: float = 0.25,
) -> list[dict[str, Any]]:
    """Run lectin-biased LigandMPNN on shortlisted M1-A BBs, filtering `0/0/0` & `ala_frac <= 0.25`."""
    sol_rows: list[dict[str, Any]] = []
    for r in shortlist:
        bb_id = str(r["parent_backbone_id"])
        b_len = int(r["binder_len"])
        pdb_p = Path(r["complex_pdb"])
        bb_out = Path(mpnn_out_dir) / bb_id
        bb_out.mkdir(parents=True, exist_ok=True)
        # Build per-residue lectin pocket bias for Chain B residues within 5.0 A of distal sugars
        atoms_pdb = cc.parse_struct_heavy_atoms(pdb_p)
        _, b_at, s_at = m1p._split_complex_atoms(atoms_pdb)
        t_opt = "opt1b_v3" if str(r.get("branch_tag") or "").lower() == "il" else "opt1a_v3"
        pocket_res = m1p.get_pocket_residues(b_at, s_at, target_option=t_opt, cutoff=5.0)
        bias_payload = m1p.build_lectin_per_residue_bias_json(pocket_res, chain_id="B")
        bias_json = bb_out / "pocket_bias.json"
        bias_json.write_text(json.dumps(bias_payload, indent=2) + "\n", encoding="utf-8")

        s_seed = (int(base_seed) + zlib.crc32(f"m1a_{bb_id}".encode())) % 100000
        cands = m1p._run_lectin_mpnn_single_bb(
            pdb_path=pdb_p,
            out_dir=bb_out,
            binder_len=b_len,
            bias_json=bias_json,
            mpnn_py=str(mpnn_py),
            mpnn_dir=Path(mpnn_dir),
            checkpoint=str(lig_ckpt),
            sc_checkpoint=str(sc_ckpt),
            seed=s_seed,
        )
        kept = 0
        seen: set[str] = set()
        for c in cands:
            seq = str(c["sequence"]).strip().upper()
            if len(seq) != b_len or seq in seen:
                continue
            hyg = w10.count_seq_hygiene(seq)
            if hyg["hygiene_000_ok"] != 1 or float(hyg["ala_frac"]) > float(max_ala_frac):
                continue
            seen.add(seq)
            kept += 1
            sol_rows.append(
                {
                    **w10.make_lineage_fields(
                        module_role="M1_A_MPNN",
                        parent_backbone_id=bb_id,
                        sequence_track=f"ligandmpnn_{r.get('branch_tag', 'kn')}",
                        parent_wt_id=bb_id,
                        oracle_seed=s_seed,
                        seq=seq,
                    ),
                    "design_id": f"{bb_id}_lmpnn{kept}",
                    "branch_tag": str(r.get("branch_tag") or "kn"),
                    **hyg,
                    "mpnn_conf": round(float(c["conf"]), 4),
                    "ala_frac": round(float(hyg["ala_frac"]), 4),
                    "struct_pdb": str(c.get("struct_pdb") or ""),
                    "f_bur_gal_pre_af3": r.get("f_bur_gal", ""),
                    "full_bare_clash_3A_pre_af3": r.get("full_bare_clash_3A", ""),
                    "sushi4_clash_3A_pre_af3": r.get("sushi4_clash_3A", ""),
                    "m1_a_pre_mpnn_ok": r.get("m1_a_pre_mpnn_ok", 0),
                }
            )
            if kept >= int(keep_top_per_bb):
                break
    return sol_rows


def _release_af3_runner(runner: Any) -> None:
    """Explicitly release AF3HotRunner GPU weights and JAX caches before instantiating another runner."""
    if runner is None:
        return
    jax_mod = getattr(runner, "_jax", None)
    if jax_mod is not None and hasattr(jax_mod, "clear_caches"):
        try:
            jax_mod.clear_caches()
        except Exception:
            pass
    for attr in ("_jitted_apply", "_model_params", "_device"):
        if hasattr(runner, attr):
            try:
                setattr(runner, attr, None)
            except Exception:
                pass
    gc.collect()


def score_m1_a_cofold(
    *,
    design_id: str,
    context: str,
    raw_cif: Path,
    summary: Mapping[str, Any],
    confidences: Mapping[str, Any],
    full_bare_atoms: Sequence[Mapping[str, Any]],
    out_norm_cif: Path,
) -> dict[str, Any]:
    """Score one M1-A AF3 co-fold (`sushi4_a3g3f` or `full994_a3g3f`) via real `m1w` + `hall_score` + `cc` APIs."""
    anchor_res = (
        int(m1w.SUSHI4_CROP_N624_RES)
        if str(context) == "sushi4_a3g3f"
        else int(m1w.FULL_BARE_N624_RES)
    )
    met = m1w.score_and_normalize_af3_cofold(
        design_id=design_id,
        context=context,
        raw_cif=raw_cif,
        summary=summary,
        confidences=confidences,
        free_ref_cif=raw_cif,
        full_bare_atoms=full_bare_atoms,
        out_cif=out_norm_cif,
    )
    cx = hall_struct.load_structure(raw_cif, target_chain="A", binder_chain="B")
    gly_cids = list(cx.glycan_chains.keys())
    tok_ids = list(confidences.get("token_chain_ids") or [])
    if not tok_ids:
        for cid in ("A", "B"):
            if cid in cx.all_chains:
                tok_ids.extend([cid] * cx.all_chains[cid].n_res)
        for cid in gly_cids:
            tok_ids.extend([cid] * len(cx.glycan_chains[cid].xyz))
    pae = np.asarray(confidences.get("pae") or [], dtype=np.float64)
    if pae.size > 0 and len(tok_ids) == pae.shape[0]:
        tok_coords = hall_struct.extract_token_coords(cx, tok_ids, protein_chains=["A", "B"])
        ipsae = hall_score.compute_ipsae_min(
            pae,
            tok_ids,
            token_coords=tok_coords,
            target_chain="A",
            binder_chain="B",
            target_chains=["A"],
            glycan_chains=gly_cids,
        )
    else:
        ipsae = {"ipsae_glycan_min": 0.0}
    stereo_ok = hall_score.compute_glyco_stereo_ok(
        cx, anchor_res_1based=anchor_res, expected_n_sugars=12, target_chain="A"
    )
    glob = cc.compute_globularity_metrics(cc.parse_struct_heavy_atoms(raw_cif), chain_id="B")
    return {
        "cif_path": str(raw_cif),
        "norm_cif_path": str(out_norm_cif),
        "glyco_ipTM": round(float(met["glyco_ipTM"]), 4),
        "protein_ipTM": round(float(met["protein_ipTM"]), 4),
        "ipsae_glycan_min": round(float(ipsae["ipsae_glycan_min"]), 4),
        "glyco_stereo_ok": int(stereo_ok),
        "m1_n624_gly_c45": int(met["m1_n624_gly_c45"]),
        "m1_n624_hbonds": int(met["m1_n624_hbonds"]),
        "m1_sushi4_c45": int(met["m1_sushi4_c45"]),
        "m1_other_prot_c45": int(met["m1_other_prot_c45"]),
        "full_bare_clash_3A": int(met["full_bare_clash_3A"]),
        "binder_pLDDT": round(float(met["binder_pLDDT"]), 2),
        "rg_norm": round(float(glob["rg_norm"]), 3),
        "max_single_helix_frac": round(float(glob["max_single_helix_frac"]), 4),
        "globularity_ok": int(glob["globularity_ok"]),
        "binds_glyco_ok": int(met["binds_glyco_ok"]),
    }


def _score_m1_a_single_glyco_seed(
    *,
    design_id: str,
    seq: str,
    seed: int,
    s4_crop_seq: str,
    s4_msa: tuple[str, str, list[Any]],
    binder_msa_fields: tuple[str, str, list[Any]] | None,
    full_bare_atoms: Sequence[Mapping[str, Any]],
    runner: Any,
    af3_root: Path,
) -> dict[str, Any]:
    """Run one AF3 seed on `Sushi4(549..632)+N624 A3G3F` and extract chain-pair + ipSAE + stereo + clash + glob."""
    jn = f"{design_id}_sushi4_a3g3f_s{seed}".lower()
    pl = hall_pred.build_af3_glyco_json(
        name=jn,
        target_seq=s4_crop_seq,
        target_n624_1based=int(m1w.SUSHI4_CROP_N624_RES),
        glycoform="A3G3F",
        binder_seq=seq,
        target_msa_fields=s4_msa,
        seed=int(seed),
    )
    if binder_msa_fields is not None:
        unp, par, tpl = binder_msa_fields
        for ent in pl["sequences"]:
            if isinstance(ent, dict) and "protein" in ent and ent["protein"].get("id") == "B":
                ent["protein"]["unpairedMsa"] = unp
                ent["protein"]["pairedMsa"] = par
                ent["protein"]["templates"] = list(tpl)
                break

    cp, sm, cf = rec._run_or_load_af3(runner, af3_root / "sushi4_a3g3f", jn, pl)
    return score_m1_a_cofold(
        design_id=f"{design_id}_s{seed}",
        context="sushi4_a3g3f",
        raw_cif=cp,
        summary=sm,
        confidences=cf,
        full_bare_atoms=full_bare_atoms,
        out_norm_cif=af3_root / "whole_enzyme_cifs" / f"{jn}.cif",
    )


def _run_apo_and_bare_af3(
    *,
    design_id: str,
    seq: str,
    bound_cif: Path,
    s4_crop_seq: str,
    s4_msa: tuple[str, str, list[Any]],
    binder_msa_fields: tuple[str, str, list[Any]] | None,
    runner: Any,
    af3_root: Path,
) -> dict[str, Any]:
    """Run `bare_sushi4` and `apo` monomer AF3 (`seed=1`) for one M1-A construct."""
    jn_b = f"{design_id}_bare_sushi4_s1".lower()
    pl_b = hall_pred.build_af3_glyco_json(
        name=jn_b,
        target_seq=s4_crop_seq,
        target_n624_1based=int(m1w.SUSHI4_CROP_N624_RES),
        glycoform=None,
        binder_seq=seq,
        target_msa_fields=s4_msa,
        seed=1,
    )
    if binder_msa_fields is not None:
        unp, par, tpl = binder_msa_fields
        for ent in pl_b["sequences"]:
            if isinstance(ent, dict) and "protein" in ent and ent["protein"].get("id") == "B":
                ent["protein"]["unpairedMsa"] = unp
                ent["protein"]["pairedMsa"] = par
                ent["protein"]["templates"] = list(tpl)
                break
    _, sm_b, _ = rec._run_or_load_af3(runner, af3_root / "bare_sushi4", jn_b, pl_b)
    bare_ip = round(float(gb.extract_af3_chain_iptms(sm_b, bare=True)["glyco_binder_vs_target_iptm"]), 4)

    jn_a = f"{design_id}_apo_s1".lower()
    unp_a, par_a, tpl_a = (
        binder_msa_fields if binder_msa_fields is not None else (f">B\n{seq}\n", "", [])
    )
    pl_a = {
        "name": jn_a,
        "modelSeeds": [1],
        "dialect": "alphafold3",
        "version": 1,
        "sequences": [
            {"protein": {"id": "B", "sequence": seq, "unpairedMsa": unp_a, "pairedMsa": par_a, "templates": list(tpl_a)}}
        ],
    }
    cp_a, _, cf_a = rec._run_or_load_af3(runner, af3_root / "apo", jn_a, pl_a)
    apo_plddt = round(100.0 * float(hall_score.compute_plddt(cf_a, chain_id="B")), 2)
    apo_rmsd = rec._compute_apo_ca_rmsd(cp_a, bound_cif, binder_chain="B")
    apo_ok = int(apo_plddt >= 75.0 and apo_rmsd <= 2.0)
    return {
        "bare_sushi4_ipTM": bare_ip,
        "apo_pLDDT": apo_plddt,
        "apo_ca_rmsd": apo_rmsd,
        "apo_monomer_ok": apo_ok,
        "apo_cif": str(cp_a),
    }


def _run_rfd4_m1a_branch(
    *,
    spec_yaml: Path,
    out_base: Path,
    branch_tag: str,
    use_plain_gen_dir: bool,
    num_replicates: int,
    batch_size: int,
    seed: int,
    rfd4_gen: str,
    rfd4_dir: str,
    rfd4_data: str,
) -> list[Path]:
    """Run one RFD4 branch checking both `gen_rfd4*` and `gen_rfd4*_bs1` on resume."""
    gen_dir = out_base / ("gen_rfd4" if use_plain_gen_dir else f"gen_rfd4_{branch_tag}")
    gen_bs1_dir = out_base / ("gen_rfd4_bs1" if use_plain_gen_dir else f"gen_rfd4_{branch_tag}_bs1")
    gen_dir.mkdir(parents=True, exist_ok=True)

    existing_cifs: list[Path] = []
    chosen_dir = gen_dir
    for cand_gen in (gen_dir, gen_bs1_dir):
        cand_samples = cand_gen / "inference_samples"
        cand_cifs = sorted(cand_samples.rglob("*_generated.cif")) if cand_samples.exists() else []
        if len(cand_cifs) >= int(num_replicates):
            chosen_dir = cand_gen
            existing_cifs = cand_cifs
            break
        if len(cand_cifs) > len(existing_cifs):
            chosen_dir = cand_gen
            existing_cifs = cand_cifs

    if len(existing_cifs) < int(num_replicates):
        bs_trials = [int(batch_size)] + ([1] if int(batch_size) > 1 else [])
        for bs in bs_trials:
            out_sub = gen_dir if bs == int(batch_size) else gen_bs1_dir
            out_sub.mkdir(parents=True, exist_ok=True)
            cmd = [
                str(rfd4_gen),
                f"inputs={spec_yaml}",
                f"num_replicates={int(num_replicates)}",
                f"batch_size={min(bs, int(num_replicates))}",
                f"seed={int(seed)}",
                f"run_name_=w10_m1a_{branch_tag}_bs{bs}",
                f"out_dir={out_sub}",
                "recycle_strategy=thinking_medium",
                "compile_lengths=null",
                "~metrics",
            ]
            LOG.info("Running RFD4 Option M1-A [%s]: %s", branch_tag, " ".join(cmd))
            env = os.environ.copy()
            env.update({"DATA_PATH": str(rfd4_data), "WANDB_MODE": "disabled"})
            proc = subprocess.run(cmd, cwd=str(rfd4_dir), env=env, text=True, capture_output=True)
            (out_base / f"rfd4_{branch_tag}_bs{bs}.log").write_text(
                (proc.stdout or "") + "\n--- STDERR ---\n" + (proc.stderr or ""), encoding="utf-8"
            )
            if proc.returncode == 0:
                chosen_dir = out_sub
                break
            if bs == 1 or (
                "out of memory" not in (proc.stderr or "").lower()
                and "cuda" not in (proc.stderr or "").lower()
            ):
                raise RuntimeError(
                    f"RFD4 Option M1-A [{branch_tag}] failed (rc={proc.returncode}): {(proc.stderr or '')[-1500:]}"
                )
            LOG.warning("RFD4 M1-A [%s] OOM at batch_size=%d; retrying batch_size=1", branch_tag, bs)

    return sorted((chosen_dir / "inference_samples").rglob("*_generated.cif"))


# ---------------- Stage Implementations ----------------
def cmd_dry_check(args: argparse.Namespace) -> int:
    """CPU-only verification of Option M1-A crop tokens, controls, A3M 7-col masking, and gates."""
    print("=== Wave 10 Option M1-A Dry-Run Check ===")
    max_tok = (M1_A_WALL_RANGE[1] - M1_A_WALL_RANGE[0] + 1) + 146 + int(args.seg_max)
    if max_tok > M1_A_MAX_TOKENS or max_tok > 384:
        raise ValueError(f"M1-A token budget {max_tok} exceeds {M1_A_MAX_TOKENS}/384")
    print(
        f"  [Crop] Sushi4(549..632)=84aa (inert SER wall + A:51 ASN) + 12-sugar A3G3F=146 + "
        f"NTF2({int(args.seg_min)}-{int(args.seg_max)}aa, CATH={M1_A_CATH_CODE}) => max_tokens={max_tok} <= 365 <= 384"
    )
    print(
        f"  [RFD4] branch_mode={args.branch_mode}, total_replicates={int(args.num_replicates)}, "
        f"bs={int(args.batch_size)}, seed={int(args.rfd4_seed)}"
    )

    assert len(GAL3C_C173S_7A_SEQ) == len(cs.GAL3C_C173S_SEQ)
    for pos in GAL3C_7A_POSITIONS_0BASED:
        assert GAL3C_C173S_7A_SEQ[pos] == "A"
    # Verify A3M lowercase-insertion-safe 7-column masking on a synthetic A3M
    syn_a3m = f">query\n{cs.GAL3C_C173S_SEQ}\n>hom1\n" + "abc" + cs.GAL3C_C173S_SEQ[:50] + "xyz" + cs.GAL3C_C173S_SEQ[50:] + "\n"
    masked_a3m = mask_a3m_columns(syn_a3m, GAL3C_7A_POSITIONS_0BASED)
    parsed = hall_pred.parse_a3m(masked_a3m)
    assert parsed[0][1] == GAL3C_C173S_7A_SEQ
    hom_match = [ch for ch in parsed[1][1] if not ch.islower()]
    for pos in GAL3C_7A_POSITIONS_0BASED:
        assert hom_match[pos] == "-"

    ntf2_ctl = make_ntf2_pocket_ala_control(str(rec.B_SEEDS[0]["sequence"]), DEFAULT_NTF2_04_POCKET_1BASED)
    hyg = w10.count_seq_hygiene(ntf2_ctl)
    assert hyg["hygiene_000_ok"] == 1
    print(
        f"  [Controls] +ctl WT_LECTIN-Gal3C-C173S (len={len(cs.GAL3C_C173S_SEQ)}), "
        f"-ctl WT_LECTIN-Gal3C-C173S-7A_ctl (7-col A3M mask OK), "
        f"-ctl ntf2_04_pocket_ala_ctl (len={len(ntf2_ctl)}, hyg000=1)"
    )
    print("DRY CHECK PASSED")
    return 0


def cmd_stage_m1a_ctrl_smoke(args: argparse.Namespace) -> int:
    """Pre-run ~30 s AF3 calibration smoke check on `WT_LECTIN-Gal3C-C173S-7A_ctl`."""
    run = Path(args.run)
    smoke_dir = run / "ctrl_smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)

    _, s4_crop_seq, _, s4_msa = rec._load_factor_c_msas(Path(args.full_bare_json))
    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    gal7a_msa = build_gal3c_7a_msa_fields(Path(args.gal3c_msa_json))

    runner = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=(256, 384, 512),
    )
    try:
        s1 = _score_m1_a_single_glyco_seed(
            design_id="WT_LECTIN-Gal3C-C173S-7A_ctl",
            seq=GAL3C_C173S_7A_SEQ,
            seed=1,
            s4_crop_seq=s4_crop_seq,
            s4_msa=s4_msa,
            binder_msa_fields=gal7a_msa,
            full_bare_atoms=full_bare_atoms,
            runner=runner,
            af3_root=smoke_dir / "af3",
        )
        ab = _run_apo_and_bare_af3(
            design_id="WT_LECTIN-Gal3C-C173S-7A_ctl",
            seq=GAL3C_C173S_7A_SEQ,
            bound_cif=Path(s1["cif_path"]),
            s4_crop_seq=s4_crop_seq,
            s4_msa=s4_msa,
            binder_msa_fields=gal7a_msa,
            runner=runner,
            af3_root=smoke_dir / "af3",
        )
    finally:
        _release_af3_runner(runner)
        del runner
        gc.collect()
    smoke_ok = bool(
        float(ab["apo_pLDDT"]) >= 75.0
        and float(s1["glyco_ipTM"]) < 0.35
        and int(s1["binds_glyco_ok"]) == 0
    )
    payload = {
        "design_id": "WT_LECTIN-Gal3C-C173S-7A_ctl",
        "smoke_ok": smoke_ok,
        "apo_pLDDT": ab["apo_pLDDT"],
        "apo_ca_rmsd": ab["apo_ca_rmsd"],
        "glyco_ipTM": s1["glyco_ipTM"],
        "protein_ipTM": s1["protein_ipTM"],
        "bare_sushi4_ipTM": ab["bare_sushi4_ipTM"],
        "m1_n624_gly_c45": s1["m1_n624_gly_c45"],
        "m1_n624_hbonds": s1["m1_n624_hbonds"],
        "binds_glyco_ok": s1["binds_glyco_ok"],
    }
    (smoke_dir / "gal3c_7a_smoke.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    LOG.info("stage_m1a_ctrl_smoke DONE: %s", json.dumps(payload))
    if not smoke_ok:
        raise RuntimeError(f"7A negative control smoke calibration FAILED: {payload}")
    return 0


def cmd_stage_m1a_gen_mpnn(args: argparse.Namespace) -> int:
    """Build inert-SER-wall Sushi4+A3G3F crops, generate 24 RFD4 BBs, gate, and run LigandMPNN."""
    run = Path(args.run)
    gen_root = run / "gen"
    prep_dir = gen_root / "prep"
    mpnn_in_dir = gen_root / "mpnn_in"
    mpnn_out_dir = gen_root / "lmpnn_out"
    for d in (prep_dir, mpnn_in_dir, mpnn_out_dir):
        d.mkdir(parents=True, exist_ok=True)

    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    arms = M1_A_BRANCH_ARMS[str(args.branch_mode)]
    total_reps = int(args.num_replicates)
    reps_per_arm = max(1, total_reps // len(arms))

    gate_rows: list[dict[str, Any]] = []
    for arm_idx, arm in enumerate(arms):
        tag = str(arm["tag"])
        n_rep = reps_per_arm if arm_idx < len(arms) - 1 else (total_reps - reps_per_arm * (len(arms) - 1))
        arm_seed = int(args.rfd4_seed) + int(arm["seed_offset"])
        stem = f"m1_a_sushi4_inert_a3g3f_{tag}_crop"
        cmap = build_m1_a_inert_wall_crop(
            Path(args.full_bare_cif),
            Path(args.arm2_a3g3f_cif),
            prep_dir,
            seg_min=int(args.seg_min),
            seg_max=int(args.seg_max),
            cath_code=M1_A_CATH_CODE,
            distal_hotspot_chains=arm["distal_hotspot_chains"],
            wall_aa="SER",
            max_total_tokens=M1_A_MAX_TOKENS,
            stem=stem,
        )
        LOG.info(
            "Built %s: %d wall aa (%d inert SER + A:%d ASN) + %d A3G3F (%d bonds), max_tokens=%d",
            cmap["crop_cif"], cmap["n_wall_residues"], cmap["n_inert_wall_residues"],
            cmap["n624_local_res"], cmap["n_glycan_heavy_atoms"], cmap["n_struct_conn_bonds"],
            cmap["max_total_tokens_with_binder"],
        )
        rt_stats = verify_rfd4_annotated_cif_roundtrip(
            Path(cmap["crop_cif"]),
            distal_hotspot_chains=arm["distal_hotspot_chains"],
            cath_code=M1_A_CATH_CODE,
            expected_n_glycan_atoms=int(cmap["n_glycan_heavy_atoms"]),
        )
        LOG.info("Verified RFD4 roundtrip on %s: %s", cmap["crop_cif"], json.dumps(rt_stats))
        cifs = _run_rfd4_m1a_branch(
            spec_yaml=Path(cmap["spec_yaml"]),
            out_base=gen_root,
            branch_tag=tag,
            use_plain_gen_dir=(len(arms) == 1),
            num_replicates=n_rep,
            batch_size=int(args.batch_size),
            seed=arm_seed,
            rfd4_gen=args.rfd4_gen,
            rfd4_dir=args.rfd4_dir,
            rfd4_data=args.rfd4_data,
        )
        if not cifs:
            raise RuntimeError(
                f"RFD4 Option M1-A branch [{tag}] produced 0 *_generated.cif files under {gen_root}"
            )
        for idx, cif_p in enumerate(cifs, 1):
            bb_id = f"m1a_{tag}_{idx:03d}"
            clean_pdb = mpnn_in_dir / f"{bb_id}.pdb"
            self_seq, b_len = m1p._write_clean_mpnn_input_pdb_for_mode(cif_p, clean_pdb)
            met = _compute_m1_a_bb_metrics(cif_p, full_bare_atoms, gal_chains=arm["gal_chains"])
            gate_rows.append(
                {
                    **w10.make_lineage_fields(
                        module_role="M1_A_GEN",
                        parent_backbone_id=bb_id,
                        sequence_track=f"rfd4_m1a_{tag}",
                        oracle_seed=arm_seed,
                        seq=self_seq,
                    ),
                    "design_id": bb_id,
                    "branch_tag": tag,
                    "binder_len": b_len,
                    "raw_cif": str(cif_p),
                    "complex_pdb": str(clean_pdb),
                    **met,
                }
            )

    if not gate_rows:
        raise RuntimeError(
            f"stage_m1a_gen_mpnn produced 0 generated backbones (len(gate_rows)==0) under {gen_root}"
        )

    gate_rows.sort(
        key=lambda x: (
            -int(x["m1_a_pre_mpnn_ok"]),
            -int(x["globularity_ok"]),
            int(x["sushi4_clash_3A"]),
            int(x["full_bare_clash_3A"]),
            -float(x["f_bur_gal"]),
            -int(x["gal_c45"]),
        )
    )
    w10.write_lineage_tsv(gen_root / "m1_a_gates.tsv", gate_rows)

    max_bbs = int(args.max_bbs)
    shortlist = [x for x in gate_rows if int(x["m1_a_pre_mpnn_ok"]) == 1][:max_bbs]
    if not shortlist:
        shortlist = [x for x in gate_rows if int(x["globularity_ok"]) == 1][:max_bbs] or gate_rows[: min(3, len(gate_rows))]
    w10.write_lineage_tsv(gen_root / "m1_a_shortlist.tsv", shortlist)

    mpnn_rows = run_m1_a_ligand_mpnn_for_shortlist(
        shortlist,
        mpnn_py=args.mpnn_py,
        mpnn_dir=Path(args.mpnn_dir),
        mpnn_out_dir=mpnn_out_dir,
        lig_ckpt=args.lig_mpnn_ckpt,
        sc_ckpt=args.sc_mpnn_ckpt,
        base_seed=int(args.rfd4_seed),
        keep_top_per_bb=1,
        max_ala_frac=0.25,
    )
    w10.write_lineage_tsv(gen_root / "m1_a_mpnn.tsv", mpnn_rows)
    LOG.info(
        "stage_m1a_gen_mpnn DONE: %d BBs (%d passed pre-MPNN), %d shortlisted, %d clean 0/0/0 LigandMPNN seqs",
        len(gate_rows),
        sum(int(x["m1_a_pre_mpnn_ok"]) for x in gate_rows),
        len(shortlist),
        len(mpnn_rows),
    )
    return 0


def cmd_stage_m1a_af3(args: argparse.Namespace) -> int:
    """2-seed orthogonal AF3 on `Sushi4(549..632)+N624 A3G3F` + `bare` + `apo` (+ `full994` on passers) + 3 controls."""
    run = Path(args.run)
    af3_root = run / "af3_val"
    af3_root.mkdir(parents=True, exist_ok=True)

    fb_seq, s4_crop_seq, fb_msa, s4_msa = rec._load_factor_c_msas(Path(args.full_bare_json))
    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    gal_wt_msa = hall_pred.extract_msa_fields(Path(args.gal3c_msa_json), cs.GAL3C_C173S_SEQ)
    gal_7a_msa = build_gal3c_7a_msa_fields(Path(args.gal3c_msa_json))

    mpnn_tsv = run / "gen" / "m1_a_mpnn.tsv"
    denovo_inputs = gb.read_tsv(mpnn_tsv)[: int(args.max_bbs)] if mpnn_tsv.exists() else []

    # Build folded pocket-Ala ntf2_04 negative control (5 A pocket from pilot CIF, else deterministic fallback)
    pilot_dir = Path(args.pilot_dir)
    ntf2_seed = rec.B_SEEDS[0]
    ntf2_pocket_pos: list[int] = list(DEFAULT_NTF2_04_POCKET_1BASED)
    for rel_key in ("free_holo_rel", "fallback_packed_rel"):
        cand_p = pilot_dir / str(ntf2_seed[rel_key])
        if cand_p.exists():
            try:
                ntf2_pocket_pos = rec.extract_pocket_mask_exclude(cand_p, binder_chain="B", cutoff=5.0)
                break
            except Exception as exc:
                LOG.warning("Could not extract ntf2_04 pocket from %s (%s); using fallback", cand_p, exc)
    ntf2_ctl_seq = make_ntf2_pocket_ala_control(str(ntf2_seed["sequence"]), ntf2_pocket_pos)

    eval_items: list[dict[str, Any]] = []
    for r in denovo_inputs:
        eval_items.append(
            {
                "design_id": str(r["design_id"]),
                "parent_backbone_id": str(r["parent_backbone_id"]),
                "parent_wt_id": str(r.get("parent_wt_id") or r["parent_backbone_id"]),
                "sequence_track": str(r.get("sequence_track") or "m1_a_lmpnn"),
                "branch_tag": str(r.get("branch_tag") or ""),
                "sequence": str(r["sequence"]).strip().upper(),
                "is_ctl": 0,
                "binder_msa": None,
                "seeds": (1, 2),
            }
        )
    eval_items.extend(
        [
            {
                "design_id": "WT_LECTIN-Gal3C-C173S",
                "parent_backbone_id": "WT_Gal3C_C173S",
                "parent_wt_id": "WT_Gal3C_C173S",
                "sequence_track": "wt_positive_ctl",
                "branch_tag": "ctrl_pos",
                "sequence": cs.GAL3C_C173S_SEQ,
                "is_ctl": 0,
                "binder_msa": gal_wt_msa,
                "seeds": (1,),
            },
            {
                "design_id": "WT_LECTIN-Gal3C-C173S-7A_ctl",
                "parent_backbone_id": "WT_Gal3C_C173S",
                "parent_wt_id": "WT_Gal3C_C173S",
                "sequence_track": "wt_7a_masked_neg_ctl",
                "branch_tag": "ctrl_neg_7a",
                "sequence": GAL3C_C173S_7A_SEQ,
                "is_ctl": 1,
                "binder_msa": gal_7a_msa,
                "seeds": (1,),
            },
            {
                "design_id": "ntf2_04_pocket_ala_ctl",
                "parent_backbone_id": str(ntf2_seed["parent_backbone_id"]),
                "parent_wt_id": str(ntf2_seed["source_id"]),
                "sequence_track": "folded_pocket_ala_neg_ctl",
                "branch_tag": "ctrl_neg_ntf2",
                "sequence": ntf2_ctl_seq,
                "is_ctl": 1,
                "binder_msa": None,
                "seeds": (1,),
            },
        ]
    )

    runner = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=(256, 384, 512),
    )

    rows: list[dict[str, Any]] = []
    passers_for_full994: list[dict[str, Any]] = []
    try:
        for item in eval_items:
            did = item["design_id"]
            seq = item["sequence"]
            hyg = w10.count_seq_hygiene(seq)
            seed_res = [
                _score_m1_a_single_glyco_seed(
                    design_id=did,
                    seq=seq,
                    seed=sd,
                    s4_crop_seq=s4_crop_seq,
                    s4_msa=s4_msa,
                    binder_msa_fields=item["binder_msa"],
                    full_bare_atoms=full_bare_atoms,
                    runner=runner,
                    af3_root=af3_root,
                )
                for sd in item["seeds"]
            ]
            s1 = seed_res[0]
            s2 = seed_res[1] if len(seed_res) > 1 else None
            ab = _run_apo_and_bare_af3(
                design_id=did,
                seq=seq,
                bound_cif=Path(s1["cif_path"]),
                s4_crop_seq=s4_crop_seq,
                s4_msa=s4_msa,
                binder_msa_fields=item["binder_msa"],
                runner=runner,
                af3_root=af3_root,
            )

            # Conservative min_seed / max_seed aggregation across (seed=1, seed=2)
            g_ip = min(r["glyco_ipTM"] for r in seed_res)
            prot_ip = max(r["protein_ipTM"] for r in seed_res)
            ipsae_gly = min(r["ipsae_glycan_min"] for r in seed_res)
            stereo_ok = min(r["glyco_stereo_ok"] for r in seed_res)
            gc45 = min(r["m1_n624_gly_c45"] for r in seed_res)
            hb = min(r["m1_n624_hbonds"] for r in seed_res)
            s4_c45 = max(r["m1_sushi4_c45"] for r in seed_res)
            fb3 = max(r["full_bare_clash_3A"] for r in seed_res)
            b_plddt = min(r["binder_pLDDT"] for r in seed_res)
            binds_ok = min(r["binds_glyco_ok"] for r in seed_res)
            rg_norm = max(r["rg_norm"] for r in seed_res)
            max_helix_frac = max(r["max_single_helix_frac"] for r in seed_res)
            glob_ok = min(r["globularity_ok"] for r in seed_res)

            row: dict[str, Any] = {
                **w10.make_lineage_fields(
                    module_role="M1_A_DRYRUN",
                    parent_backbone_id=item["parent_backbone_id"],
                    sequence_track=item["sequence_track"],
                    parent_wt_id=item["parent_wt_id"],
                    oracle_seed="1,2" if s2 is not None else "1",
                    seq=seq,
                ),
                "design_id": did,
                "branch_tag": item["branch_tag"],
                "is_ctl": int(item["is_ctl"]),
                **hyg,
                "glyco_ipTM": round(g_ip, 4),
                "glyco_ipTM_s1": s1["glyco_ipTM"],
                "glyco_ipTM_s2": s2["glyco_ipTM"] if s2 is not None else "",
                "ipsae_glycan_min": round(ipsae_gly, 4),
                "ipsae_glycan_min_s1": s1["ipsae_glycan_min"],
                "ipsae_glycan_min_s2": s2["ipsae_glycan_min"] if s2 is not None else "",
                "glyco_stereo_ok": int(stereo_ok),
                "glyco_stereo_ok_s1": s1["glyco_stereo_ok"],
                "glyco_stereo_ok_s2": s2["glyco_stereo_ok"] if s2 is not None else "",
                "protein_ipTM": round(prot_ip, 4),
                "bare_sushi4_ipTM": ab["bare_sushi4_ipTM"],
                "delta_glyco_minus_bare": round(g_ip - float(ab["bare_sushi4_ipTM"]), 4),
                "m1_n624_gly_c45": int(gc45),
                "m1_n624_hbonds": int(hb),
                "m1_sushi4_c45": int(s4_c45),
                "full_bare_clash_3A": int(fb3),
                "binder_pLDDT": round(b_plddt, 2),
                "apo_pLDDT": ab["apo_pLDDT"],
                "apo_ca_rmsd": ab["apo_ca_rmsd"],
                "apo_monomer_ok": ab["apo_monomer_ok"],
                "rg_norm": round(rg_norm, 3),
                "max_single_helix_frac": round(max_helix_frac, 4),
                "globularity_ok": int(glob_ok),
                "binds_glyco_ok": int(binds_ok),
                "full994_glyco_ipTM": "",
                "full994_binds_glyco_ok": "",
                "sushi4_a3g3f_cif_s1": s1["cif_path"],
                "sushi4_a3g3f_cif_s2": s2["cif_path"] if s2 is not None else "",
                "apo_cif": ab["apo_cif"],
            }
            row["m1_a_pass"] = evaluate_m1_a_pass(row)
            rows.append(row)
            if int(row["m1_a_pass"]) == 1:
                passers_for_full994.append(row)
    finally:
        # Release first AF3HotRunner BEFORE instantiating larger full994 buckets (never hold 2 on GPU)
        _release_af3_runner(runner)
        del runner
        gc.collect()

    # Run full994_a3g3f on any passing de novo candidates
    if passers_for_full994:
        runner_full = hall_pred.AF3HotRunner(
            jax_cache_dir=args.jax_cache_dir,
            num_recycles=3,
            num_diffusion_samples=1,
            flash_attention="triton",
            buckets=(1280, 1536),
        )
        try:
            for row in passers_for_full994:
                did = str(row["design_id"])
                seq = str(row["sequence"])
                jn_f = f"{did}_full994_a3g3f_s1".lower()
                pl_f = hall_pred.build_af3_glyco_json(
                    name=jn_f,
                    target_seq=fb_seq,
                    target_n624_1based=int(m1w.FULL_BARE_N624_RES),
                    glycoform="A3G3F",
                    binder_seq=seq,
                    target_msa_fields=fb_msa,
                    seed=1,
                )
                cp_f, sm_f, cf_f = rec._run_or_load_af3(runner_full, af3_root / "full994", jn_f, pl_f)
                met_f = score_m1_a_cofold(
                    design_id=f"{did}_full994",
                    context="full994_a3g3f",
                    raw_cif=cp_f,
                    summary=sm_f,
                    confidences=cf_f,
                    full_bare_atoms=full_bare_atoms,
                    out_norm_cif=af3_root / "whole_enzyme_cifs" / f"{jn_f}.cif",
                )
                row["full994_glyco_ipTM"] = met_f["glyco_ipTM"]
                row["full994_binds_glyco_ok"] = met_f["binds_glyco_ok"]
        finally:
            _release_af3_runner(runner_full)
            del runner_full
            gc.collect()

    denovo_only = [r for r in rows if not str(r["design_id"]).upper().startswith("WT_LECTIN")]
    passing = [r for r in rows if int(r["m1_a_pass"]) == 1]
    ctrls = [r for r in rows if int(r["is_ctl"]) == 1 or str(r["design_id"]).upper().startswith("WT_LECTIN")]
    promoted = (passing + ctrls) if passing else list(rows)

    w10.write_lineage_tsv(run / "m1_a_summary.tsv", rows)
    w10.write_lineage_tsv(run / "m1_a_promoted.tsv", promoted)
    w10.write_lineage_tsv(run / "m1_a_denovo_only.tsv", denovo_only)

    cb = evaluate_m1_a_circuit_breaker(rows)
    (run / "m1_a_circuit_breaker.json").write_text(json.dumps(cb, indent=2) + "\n", encoding="utf-8")
    LOG.info("stage_m1a_af3 DONE: %d rows (%d de novo), circuit_breaker=%s", len(rows), len(denovo_only), json.dumps(cb))
    return 0


def cmd_stage_report(args: argparse.Namespace) -> int:
    """Aggregate timings, control smoke calibration, gate counts, circuit breaker, and Argon audits."""
    run = Path(args.run)

    def _load_json(p: Path) -> Any:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def _load_tsv(p: Path) -> list[dict[str, str]]:
        return gb.read_tsv(p) if p.exists() else []

    audits: dict[str, Any] = {}
    for aj in sorted((run / "logs").glob("audit_*.json")):
        audits[aj.stem] = _load_json(aj)

    gates = _load_tsv(run / "gen" / "m1_a_gates.tsv")
    summ = _load_tsv(run / "m1_a_summary.tsv")
    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_dir": str(run),
        "timings": _load_tsv(run / "timings.tsv"),
        "ctrl_smoke": _load_json(run / "ctrl_smoke" / "gal3c_7a_smoke.json"),
        "circuit_breaker": _load_json(run / "m1_a_circuit_breaker.json"),
        "counts": {
            "rfd4_bbs": len(gates),
            "pre_mpnn_pass": sum(_as_int(r.get("m1_a_pre_mpnn_ok")) for r in gates),
            "mpnn_seqs": len(_load_tsv(run / "gen" / "m1_a_mpnn.tsv")),
            "summary_rows": len(summ),
            "hard_pass": sum(_as_int(r.get("m1_a_pass")) for r in summ),
        },
        "argon_audits": audits,
    }
    out_p = run / "m1_a_report.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    LOG.info("stage_report DONE -> %s", out_p)
    return 0


# ---------------- CLI ----------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Wave 10 Option M1-A Dry-Run Pipeline (Inert-SER-Wall RFD4 -> LigandMPNN -> 2-Seed AF3).")
    ap.add_argument("--dry-check", action="store_true", help="CPU-only validation of crop budget, controls, and A3M masking.")
    ap.add_argument("--run", default=DEFAULT_RUN_DIR)
    ap.add_argument("--full-bare-cif", default=DEFAULT_FULL_BARE_CIF)
    ap.add_argument("--full-bare-json", default=DEFAULT_FULL_BARE_JSON)
    ap.add_argument("--arm2-a3g3f-cif", default=DEFAULT_ARM2_CIF)
    ap.add_argument("--gal3c-msa-json", default=DEFAULT_GAL3C_MSA_JSON)
    ap.add_argument("--pilot-dir", default=DEFAULT_PILOT_DIR)
    ap.add_argument("--jax-cache-dir", default=DEFAULT_JAX_CACHE)
    ap.add_argument("--seg-min", type=int, default=M1_A_SEG_MIN)
    ap.add_argument("--seg-max", type=int, default=M1_A_SEG_MAX)
    ap.add_argument("--branch-mode", choices=sorted(M1_A_BRANCH_ARMS.keys()), default="split_kn_il")
    ap.add_argument("--num-replicates", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--rfd4-seed", type=int, default=4101)
    ap.add_argument("--max-bbs", type=int, default=6)
    ap.add_argument("--rfd4-dir", default=DEFAULT_RFD4_DIR)
    ap.add_argument("--rfd4-gen", default=DEFAULT_RFD4_GEN)
    ap.add_argument("--rfd4-data", default=DEFAULT_RFD4_DATA)
    ap.add_argument("--mpnn-py", default=DEFAULT_MPNN_PY)
    ap.add_argument("--mpnn-dir", default=DEFAULT_MPNN_DIR)
    ap.add_argument("--lig-mpnn-ckpt", default=DEFAULT_LIG_MPNN_CKPT)
    ap.add_argument("--sc-mpnn-ckpt", default=DEFAULT_SC_MPNN_CKPT)
    ap.add_argument(
        "stage",
        nargs="?",
        choices=[
            "stage_m1a_ctrl_smoke",
            "stage_m1a_gen_mpnn",
            "stage_m1a_af3",
            "stage_report",
        ],
    )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(name)s] %(levelname)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )
    logging.Formatter.converter = time.gmtime
    args = build_parser().parse_args(argv)
    if args.dry_check:
        return cmd_dry_check(args)
    if not args.stage:
        raise SystemExit("Provide a stage subcommand or --dry-check")
    dispatch = {
        "stage_m1a_ctrl_smoke": cmd_stage_m1a_ctrl_smoke,
        "stage_m1a_gen_mpnn": cmd_stage_m1a_gen_mpnn,
        "stage_m1a_af3": cmd_stage_m1a_af3,
        "stage_report": cmd_stage_report,
    }
    return dispatch[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())
