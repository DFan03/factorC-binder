#!/usr/bin/env python3
"""Wave 10 M1 Whole-Enzyme Mapping (`--mode map`) & Direct AF3 Co-Fold Verification (`--mode af3`).

Part 1 (`--mode map`):
  Superimpose 8 standalone M1 AF3 holo structures onto `994-aa` mature Factor C (`full_bare_model.cif`)
  via exact 2-step alignment (`M1 holo sugars -> arm2 N624 A3G3F`, then `arm2 Sushi4 139..201 ->
  full_bare Sushi4 549..611`), verify `Chain G root NAG C1 <-> A:599 ND2 <= 2.8 A`, write PyMOL-ready
  combined `.cif` files (`A=Factor C 1..994`, `B=M1 binder`, `G=intact 12-sugar N624 A3G3F`,
  `H=M1 holo sugar ligand`), and write `mapped/summary.tsv`.

Part 2 (`--mode af3`):
  Run 6 direct AF3 co-folds reusing precomputed Factor C MSA (`full_bare_data.json`, mature 994-aa
  Factor C with `P28175 N624` at `A:599 = NGT`, and `Sushi4+N624` crop `549..632` 84 aa with `N624`
  at `A:51 = NGT`) and real `WT_Gal3C_C173S` MSA (`wt_gal3c_c173s_data.json`). Write normalized
  whole-enzyme `.cif` files (`A=full 994-aa Factor C`, `B=M1 binder`, `G=12-sugar N624 A3G3F`) and
  `af3/summary.tsv`.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

DESIGN_DIR = Path(__file__).resolve().parent
HALL_DIR = DESIGN_DIR.parent / "hallucination"
COLAB_DIR = DESIGN_DIR.parent / "colab"
for _p in (str(DESIGN_DIR), str(HALL_DIR), str(COLAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_common as cc  # noqa: E402
import n624_glyco_bench as gb  # noqa: E402
import n624_glyco_wave8 as w8  # noqa: E402
import n624_wave10_colab_scorer as cs  # noqa: E402
import n624_wave10_dryrun as w10  # noqa: E402
import n624_wave10_m1v2_pocket as m1p  # noqa: E402
from af3_hall import predictor as hall_pred  # noqa: E402
from af3_hall import scoring as hall_score  # noqa: E402

LOG = logging.getLogger("n624_wave10_m1_whole_enzyme")

DEFAULT_RUN_DIR = "<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m1_whole_enzyme"
DEFAULT_M1V3_PILOT_DIR = "<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m1v3_pilot"
DEFAULT_PROD_S0_DIR = "<DATA_ROOT>/pd/runs/2026-11-26_n624_wave10_prod/s0"
DEFAULT_FULL_BARE_CIF = str(m1p.DEFAULT_FULL_BARE_CIF)
DEFAULT_FULL_BARE_JSON = "<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_data.json"
DEFAULT_GAL3C_MSA_JSON = f"{DEFAULT_RUN_DIR}/wt_gal3c_c173s_data.json"

# Mature 994-aa Factor C (P28175 26..1019, -25 aa signal peptide offset)
FULL_BARE_LEN = 994
FULL_BARE_N624_RES = 599  # 1-based NGT in full_bare_model.cif / full_bare_data.json (P28175 N624)
SUSHI4_CROP_START = 549   # 1-based inclusive in full_bare
SUSHI4_CROP_END = 632     # 1-based inclusive in full_bare (84 aa)
SUSHI4_CROP_N624_RES = FULL_BARE_N624_RES - SUSHI4_CROP_START + 1  # 51 (crop[50:53] == 'NGT')

# Domain residue ranges in mature 994-aa full_bare Chain A (1-based inclusive)
SUSHI4_DOMAIN_RANGE = (549, 632)
CTLD_DOMAIN_RANGE = (411, 548)
FB_S5_FLEX_LOOP_RANGE = (630, 669)  # Flexible Sushi5 loop excluded on rigid-apo full_bare grafting
CORE_STEM_SUGAR_CHAINS = ("C", "D", "E", "F")  # NAG1, NAG2, FUC, BMA root core of arm2 A3G3F

WHOLE_ENZYME_AF3_BUCKETS: tuple[int, ...] = (256, 384, 512, 768, 1024, 1280, 1536)

# 8 standalone M1 binders for Part 1 (--mode map)
MAP_SPECS: tuple[dict[str, str], ...] = (
    {
        "design_id": "00_WT_Gal3C_C173S",
        "source_id": "wt_lectin_gal3c_c173s_lacnac",
        "source_table": "p0_calib",
        "target_option": "opt1a",
        "fold_id": "wt_lectin",
    },
    {
        "design_id": "01_ntf2_04_v2pol_s1",
        "source_id": "m1v2_opt1a_ctx_cath_3_10_450_06_lmpnn03_v2pol",
        "source_table": "p4_ntf2",
        "target_option": "opt1a_ctx",
        "fold_id": "cath_3_10_450",
    },
    {
        "design_id": "02_ntf2_04_p3",
        "source_id": "m1v2_opt1a_ctx_cath_3_10_450_06_lmpnn03",
        "source_table": "p3_screen",
        "target_option": "opt1a_ctx",
        "fold_id": "cath_3_10_450",
    },
    {
        "design_id": "03_ntf2_04_lmpnn06_p3",
        "source_id": "m1v2_opt1a_ctx_cath_3_10_450_06_lmpnn06",
        "source_table": "p3_screen",
        "target_option": "opt1a_ctx",
        "fold_id": "cath_3_10_450",
    },
    {
        "design_id": "04_ntf2_04_lmpnn09_p3",
        "source_id": "m1v2_opt1a_ctx_cath_3_10_450_06_lmpnn09",
        "source_table": "p3_screen",
        "target_option": "opt1a_ctx",
        "fold_id": "cath_3_10_450",
    },
    {
        "design_id": "05_m1v3_ross07_lmpnn03",
        "source_id": "m1v3_opt1a_v3_cath_3_40_50_07_lmpnn03",
        "source_table": "p3_screen",
        "target_option": "opt1a_v3",
        "fold_id": "cath_3_40_50",
    },
    {
        "design_id": "06_m1v3_ross06_lmpnn06",
        "source_id": "m1v3_opt1b_v3_cath_3_40_50_06_lmpnn06",
        "source_table": "p3_screen",
        "target_option": "opt1b_v3",
        "fold_id": "cath_3_40_50",
    },
    {
        "design_id": "07_ntf2_05_v2pol_s1",
        "source_id": "m1v3_opt1a_v3_cath_3_10_450_11_lmpnn09_v2pol",
        "source_table": "p4_ntf2",
        "target_option": "opt1a_v3",
        "fold_id": "cath_3_10_450",
    },
)

# 6 direct AF3 co-fold jobs for Part 2 (--mode af3)
AF3_SPECS: tuple[dict[str, Any], ...] = (
    {
        "design_id": "01_WT_Gal3C_on_sushi4_a3g3f",
        "context": "sushi4_a3g3f",
        "binder_id": "WT_LECTIN-Gal3C-C173S",
        "source_id": "wt_lectin_gal3c_c173s_lacnac",
        "source_table": "p0_calib",
        "target_option": "opt1a",
        "use_gal3c_msa": True,
    },
    {
        "design_id": "02_ntf2_04_v2pol_on_sushi4_a3g3f",
        "context": "sushi4_a3g3f",
        "binder_id": "m1v2_opt1a_ctx_cath_3_10_450_06_lmpnn03_v2pol",
        "source_id": "m1v2_opt1a_ctx_cath_3_10_450_06_lmpnn03_v2pol",
        "source_table": "p4_ntf2",
        "target_option": "opt1a_ctx",
        "use_gal3c_msa": False,
    },
    {
        "design_id": "03_ntf2_04_p3_on_sushi4_a3g3f",
        "context": "sushi4_a3g3f",
        "binder_id": "m1v2_opt1a_ctx_cath_3_10_450_06_lmpnn03",
        "source_id": "m1v2_opt1a_ctx_cath_3_10_450_06_lmpnn03",
        "source_table": "p3_screen",
        "target_option": "opt1a_ctx",
        "use_gal3c_msa": False,
    },
    {
        "design_id": "04_m1v3_ross07_on_sushi4_a3g3f",
        "context": "sushi4_a3g3f",
        "binder_id": "m1v3_opt1a_v3_cath_3_40_50_07_lmpnn03",
        "source_id": "m1v3_opt1a_v3_cath_3_40_50_07_lmpnn03",
        "source_table": "p3_screen",
        "target_option": "opt1a_v3",
        "use_gal3c_msa": False,
    },
    {
        "design_id": "05_WT_Gal3C_on_full994_a3g3f",
        "context": "full994_a3g3f",
        "binder_id": "WT_LECTIN-Gal3C-C173S",
        "source_id": "wt_lectin_gal3c_c173s_lacnac",
        "source_table": "p0_calib",
        "target_option": "opt1a",
        "use_gal3c_msa": True,
    },
    {
        "design_id": "06_ntf2_04_v2pol_on_full994_a3g3f",
        "context": "full994_a3g3f",
        "binder_id": "m1v2_opt1a_ctx_cath_3_10_450_06_lmpnn03_v2pol",
        "source_id": "m1v2_opt1a_ctx_cath_3_10_450_06_lmpnn03_v2pol",
        "source_table": "p4_ntf2",
        "target_option": "opt1a_ctx",
        "use_gal3c_msa": False,
    },
)


def _cif_tok(val: Any) -> str:
    s = str(val).strip()
    if not s:
        return "."
    if any(ch in s for ch in (" ", "\t", "'", '"')):
        if "'" not in s:
            return f"'{s}'"
        return f'"{s}"'
    return s


def write_whole_enzyme_cif(
    out_path: Path,
    *,
    block_name: str,
    chain_a_atoms: Sequence[Mapping[str, Any]],
    chain_b_atoms: Sequence[Mapping[str, Any]],
    chain_g_sugars: Sequence[Mapping[str, Any]],
    chain_h_sugars: Sequence[Mapping[str, Any]] | None = None,
) -> Path:
    """Write a PyMOL- and mmCIF-compliant combined structure with chains A, B, G (and optional H).

    `chain_g_sugars` and `chain_h_sugars` consolidate multi-chain sugar atoms into single chains
    `G` and `H` with sequential residue numbers `1..N_sugars` (preserving original chain order).
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    safe_block = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in str(block_name)) or "whole_enzyme"
    lines = [
        f"data_{safe_block}",
        "#",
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
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    serial = 0

    def _emit_protein(atoms: Sequence[Mapping[str, Any]], chain_id: str, entity_id: int) -> None:
        nonlocal serial
        for a in atoms:
            serial += 1
            xyz = np.asarray(a["xyz"], dtype=np.float64)
            el = _cif_tok(a.get("el") or "C")
            an = _cif_tok(a.get("atom") or "CA")
            comp = _cif_tok(a.get("comp") or "ALA")
            resnum = int(a["resnum"])
            lines.append(
                f"ATOM {serial} {el} {an} . {comp} {chain_id} {entity_id} {resnum} ? "
                f"{xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 1.00 50.00 {resnum} {comp} {chain_id} {an} 1"
            )

    def _emit_consolidated_sugars(atoms: Sequence[Mapping[str, Any]], chain_id: str, entity_id: int) -> None:
        nonlocal serial
        # Preserve sequential sugar identity by original (chain, resnum) order -> 1..N
        key_to_resnum: dict[tuple[str, int], int] = {}
        for a in atoms:
            k = (str(a["chain"]), int(a["resnum"]))
            if k not in key_to_resnum:
                key_to_resnum[k] = len(key_to_resnum) + 1
            r_idx = key_to_resnum[k]
            serial += 1
            xyz = np.asarray(a["xyz"], dtype=np.float64)
            el = _cif_tok(a.get("el") or "C")
            an = _cif_tok(a.get("atom") or "C1")
            comp = _cif_tok(a.get("comp") or "NAG")
            lines.append(
                f"HETATM {serial} {el} {an} . {comp} {chain_id} {entity_id} . ? "
                f"{xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 1.00 50.00 {r_idx} {comp} {chain_id} {an} 1"
            )

    _emit_protein(chain_a_atoms, "A", 1)
    _emit_protein(chain_b_atoms, "B", 2)
    _emit_consolidated_sugars(chain_g_sugars, "G", 3)
    if chain_h_sugars:
        _emit_consolidated_sugars(chain_h_sugars, "H", 4)

    lines.append("#")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def _transform_atoms(atoms: Sequence[Mapping[str, Any]], rot: np.ndarray, trans: np.ndarray) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for a in atoms:
        na = dict(a)
        na["xyz"] = np.asarray(a["xyz"], dtype=np.float64) @ rot + trans
        out.append(na)
    return out


def compute_arm2_to_full_bare_transform(
    arm2_atoms: Sequence[Mapping[str, Any]],
    full_bare_atoms: Sequence[Mapping[str, Any]],
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Align `arm2` Sushi4 CA (`139..201`) -> `full_bare` Sushi4 CA (`549..611`) and verify `A:599 ND2 <-> NAG C1`."""
    a2_lo, a2_hi = cc.ARM2_S4_RANGE
    fb_lo, fb_hi = cc.FULL_BARE_S4_RANGE
    arm2_s4_ca = {
        int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64)
        for a in arm2_atoms
        if str(a["chain"]) == "A" and str(a["atom"]).strip() == "CA" and a2_lo <= int(a["resnum"]) <= a2_hi
    }
    fb_s4_ca = {
        int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64)
        for a in full_bare_atoms
        if str(a["chain"]) == "A" and str(a["atom"]).strip() == "CA" and fb_lo <= int(a["resnum"]) <= fb_hi
    }
    common_k = [k for k in range(a2_hi - a2_lo + 1) if (a2_lo + k) in arm2_s4_ca and (fb_lo + k) in fb_s4_ca]
    if len(common_k) < 3:
        raise ValueError(f"Insufficient Sushi4 CA pairs ({len(common_k)}) for arm2 -> full_bare alignment")
    rot_fb, trans_fb, s4_rmsd = cc.kabsch_align(
        np.asarray([arm2_s4_ca[a2_lo + k] for k in common_k], dtype=np.float64),
        np.asarray([fb_s4_ca[fb_lo + k] for k in common_k], dtype=np.float64),
    )

    # Check root NAG (chain C) C1 vs full_bare A:599 (P28175 N624) ND2
    c1_matches = [
        np.asarray(a["xyz"], dtype=np.float64)
        for a in arm2_atoms
        if str(a["chain"]) == "C" and str(a["atom"]).strip() == "C1"
    ]
    nd2_matches = [
        np.asarray(a["xyz"], dtype=np.float64)
        for a in full_bare_atoms
        if str(a["chain"]) == "A" and int(a["resnum"]) == FULL_BARE_N624_RES and str(a["atom"]).strip() == "ND2"
    ]
    if not c1_matches or not nd2_matches:
        raise ValueError(
            f"Missing N624 attachment atoms (root NAG C1={len(c1_matches)}, A:{FULL_BARE_N624_RES} ND2={len(nd2_matches)})"
        )
    c1_fb = c1_matches[0] @ rot_fb + trans_fb
    n624_dist = float(np.linalg.norm(c1_fb - nd2_matches[0]))
    return rot_fb, trans_fb, float(s4_rmsd), n624_dist


def compute_distal_lacnac_rmsd(
    cand_sugars: Sequence[Mapping[str, Any]],
    ref_arm2_atoms: Sequence[Mapping[str, Any]],
    target_option: str,
) -> float:
    """Compute independent 2-sugar terminal Gal-GlcNAc (`LacNAc`) Kabsch RMSD against `arm2` A3G3F."""
    s_chains = list(dict.fromkeys(str(a["chain"]) for a in cand_sugars))
    opt = str(target_option).strip()
    if opt in ("opt1a", "opt1a_ctx", "opt1a_v3"):
        if len(s_chains) < 2:
            return 99.9
        cand_lacnac = [a for a in cand_sugars if str(a["chain"]) in s_chains[-2:]]
        candidates = [("K", "N"), ("I", "L"), ("J", "M")] if len(s_chains) == 3 else [("K", "N")]
        best = 99.9
        for ref_pair in candidates:
            try:
                mob, tgt = cc._match_sugar_atoms_for_kabsch(cand_lacnac, ref_arm2_atoms, ref_pair)
                _, _, rmsd = cc.kabsch_align(mob, tgt)
                best = min(best, float(rmsd))
            except ValueError:
                continue
        return round(best, 4)

    if opt in ("opt1b", "opt1b_ctx", "opt1b_v3"):
        # 6-sugar (F,G,I,L,J,M) or 5-sugar (G,I,L,J,M) -> terminal LacNAc pairs are (I,L) and (J,M)
        if len(s_chains) >= 4:
            pair1_cand = [a for a in cand_sugars if str(a["chain"]) in s_chains[-4:-2]]
            pair2_cand = [a for a in cand_sugars if str(a["chain"]) in s_chains[-2:]]
            rmsds: list[float] = []
            for sub_c, ref_pair in ((pair1_cand, ("I", "L")), (pair2_cand, ("J", "M"))):
                try:
                    mob, tgt = cc._match_sugar_atoms_for_kabsch(sub_c, ref_arm2_atoms, ref_pair)
                    _, _, r = cc.kabsch_align(mob, tgt)
                    rmsds.append(float(r))
                except ValueError:
                    continue
            if rmsds:
                return round(float(min(rmsds)), 4)
    return 99.9


def align_m1_to_arm2(
    binder_atoms: Sequence[Mapping[str, Any]],
    sugar_atoms: Sequence[Mapping[str, Any]],
    arm2_atoms: Sequence[Mapping[str, Any]],
    *,
    target_option: str,
    hv_cutoff: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, float, tuple[str, ...], int]:
    """Align M1 holo binder+sugars into `arm2` frame matching `m1p.compute_full_bare_graft_clash` 1-to-1."""
    b_xyz = np.asarray([a["xyz"] for a in binder_atoms], dtype=np.float64)
    opt = str(target_option).strip()
    s_chains = list(dict.fromkeys(str(a["chain"]) for a in sugar_atoms))

    if opt in ("opt1a_ctx", "opt1a") and len(s_chains) == 3:
        prot_all = np.asarray([a["xyz"] for a in arm2_atoms if str(a["chain"]) == "A"], dtype=np.float64)
        best: tuple[int, float, np.ndarray, np.ndarray, tuple[str, ...]] | None = None
        for _, ref_chains in cc.OPT1A_GRAFTS:
            mob, tgt = cc._match_sugar_atoms_for_kabsch(sugar_atoms, arm2_atoms, ref_chains)
            rot_s, trans_s, rmsd_s = cc.kabsch_align(mob, tgt)
            b_al = b_xyz @ rot_s + trans_s
            c_p = cc.pair_clash_count(b_al, prot_all, cutoff=float(hv_cutoff)) if len(prot_all) else 0
            key = (c_p, float(rmsd_s))
            if best is None or key < (best[0], best[1]):
                best = (c_p, float(rmsd_s), rot_s, trans_s, tuple(ref_chains))
        assert best is not None
        _, rmsd_s, rot_s, trans_s, ref_order = best
    else:
        ref_order, mob, tgt = m1p._match_ctx_sugar_for_arm2_graft(sugar_atoms, arm2_atoms, opt)
        rot_s, trans_s, rmsd_s = cc.kabsch_align(mob, tgt)

    b_al = b_xyz @ rot_s + trans_s
    ref_set = set(ref_order)
    prot_xyz = np.asarray([a["xyz"] for a in arm2_atoms if str(a["chain"]) == "A"], dtype=np.float64)
    other_sug_xyz = np.asarray(
        [
            a["xyz"]
            for a in arm2_atoms
            if str(a["chain"]) in set(cc.A3G3F_ALL_SUGAR_CHAINS) and str(a["chain"]) not in ref_set
        ],
        dtype=np.float64,
    )
    c_prot = cc.pair_clash_count(b_al, prot_xyz, cutoff=float(hv_cutoff)) if len(prot_xyz) else 0
    c_sug = cc.pair_clash_count(b_al, other_sug_xyz, cutoff=float(hv_cutoff)) if len(other_sug_xyz) else 0
    return rot_s, trans_s, float(rmsd_s), tuple(ref_order), int(c_prot + c_sug)


def compute_domain_clashes_on_full_bare(
    binder_fb_xyz: np.ndarray,
    full_bare_atoms: Sequence[Mapping[str, Any]],
    chain_g_fb_atoms: Sequence[Mapping[str, Any]],
    *,
    hv_cutoff: float = 3.0,
) -> dict[str, int]:
    """Break down `< hv_cutoff` heavy-atom clashes across Factor C domains and N624 stem."""
    chain_a = [a for a in full_bare_atoms if str(a["chain"]) == "A"]
    all_a_xyz = np.asarray([a["xyz"] for a in chain_a], dtype=np.float64)
    s4_xyz = np.asarray(
        [a["xyz"] for a in chain_a if SUSHI4_DOMAIN_RANGE[0] <= int(a["resnum"]) <= SUSHI4_DOMAIN_RANGE[1]],
        dtype=np.float64,
    )
    ctld_xyz = np.asarray(
        [a["xyz"] for a in chain_a if CTLD_DOMAIN_RANGE[0] <= int(a["resnum"]) <= CTLD_DOMAIN_RANGE[1]],
        dtype=np.float64,
    )
    other_xyz = np.asarray(
        [
            a["xyz"]
            for a in chain_a
            if not (SUSHI4_DOMAIN_RANGE[0] <= int(a["resnum"]) <= SUSHI4_DOMAIN_RANGE[1])
            and not (CTLD_DOMAIN_RANGE[0] <= int(a["resnum"]) <= CTLD_DOMAIN_RANGE[1])
        ],
        dtype=np.float64,
    )
    n599_xyz = [a["xyz"] for a in chain_a if int(a["resnum"]) == FULL_BARE_N624_RES]
    stem_sug_xyz = [a["xyz"] for a in chain_g_fb_atoms if str(a["chain"]) in set(CORE_STEM_SUGAR_CHAINS)]
    stem_all = np.asarray(n599_xyz + stem_sug_xyz, dtype=np.float64)

    def _cl(target: np.ndarray) -> int:
        if len(binder_fb_xyz) == 0 or len(target) == 0:
            return 0
        return int(cc.pair_clash_count(binder_fb_xyz, target, cutoff=float(hv_cutoff)))

    return {
        "full_bare_clash_3A": _cl(all_a_xyz),
        "sushi4_clash_3A": _cl(s4_xyz),
        "ctld_clash_3A": _cl(ctld_xyz),
        "other_domain_clash_3A": _cl(other_xyz),
        "n624_stem_clash_3A": _cl(stem_all),
    }


def load_source_tables(pilot_dir: Path, prod_s0_dir: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Load `p0_calib`, `p3_screen`, `p4_ntf2`, and `wt_lectin` TSV tables indexed by ID."""
    tables: dict[str, dict[str, dict[str, Any]]] = {
        "p0_calib": {},
        "p3_screen": {},
        "p4_ntf2": {},
        "wt_lectin": {},
    }
    p0_p = pilot_dir / "p0_calibration.tsv"
    if p0_p.exists():
        for r in gb.read_tsv(p0_p):
            tables["p0_calib"][str(r.get("calibration_id") or r.get("design_id") or "")] = dict(r)
    p3_p = pilot_dir / "m1v2_af3_screen.tsv"
    if p3_p.exists():
        for r in gb.read_tsv(p3_p):
            tables["p3_screen"][str(r.get("design_id") or "")] = dict(r)
    p4_p = pilot_dir / "m1v2_polished_3seed_ntf2.tsv"
    if p4_p.exists():
        for r in gb.read_tsv(p4_p):
            tables["p4_ntf2"][str(r.get("design_id") or "")] = dict(r)
    wt_p = prod_s0_dir / "wt_lectin_gal3c_af3.tsv"
    if wt_p.exists():
        for r in gb.read_tsv(wt_p):
            tables["wt_lectin"][str(r.get("design_id") or "")] = dict(r)
    return tables


def _resolve_holo_cif(row: Mapping[str, Any], source_table: str) -> Path:
    for col in ("best_pos_cif", "pos_cif", "struct_cif"):
        val = str(row.get(col) or "").strip()
        if val:
            return Path(val)
    raise ValueError(f"No holo CIF column found for source_table={source_table}, keys={list(row.keys())}")


def run_mode_map(args: argparse.Namespace) -> int:
    """Part 1 (`--mode map`): Map 8 standalone M1 binders onto 994-aa Factor C + write combined CIFs & summary.tsv."""
    run = Path(args.run)
    mapped_dir = run / "mapped"
    mapped_dir.mkdir(parents=True, exist_ok=True)

    arm2_atoms = cc.parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))
    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    rot_fb, trans_fb, s4_rmsd, n624_dist = compute_arm2_to_full_bare_transform(arm2_atoms, full_bare_atoms)
    LOG.info(
        "arm2 -> full_bare Sushi4 CA RMSD=%.4f A, Chain G root NAG C1 <-> A:%d ND2=%.4f A",
        s4_rmsd,
        FULL_BARE_N624_RES,
        n624_dist,
    )
    if n624_dist > float(args.max_n624_dist):
        raise RuntimeError(
            f"STOP: Chain G root NAG C1 <-> full_bare A:{FULL_BARE_N624_RES} ND2 distance {n624_dist:.4f} A "
            f"> {float(args.max_n624_dist):.2f} A"
        )

    chain_a_fb = [a for a in full_bare_atoms if str(a["chain"]) == "A"]
    arm2_sugars_ordered = [
        a
        for ch in cc.A3G3F_ALL_SUGAR_CHAINS
        for a in arm2_atoms
        if str(a["chain"]) == ch
    ]
    chain_g_fb = _transform_atoms(arm2_sugars_ordered, rot_fb, trans_fb)

    tables = load_source_tables(Path(args.pilot_dir), Path(args.prod_s0_dir))
    wt_row = tables["wt_lectin"].get("WT_LECTIN-Gal3C-C173S", {})

    summary_rows: list[dict[str, Any]] = []
    for spec in MAP_SPECS:
        did = spec["design_id"]
        sid = spec["source_id"]
        stbl = spec["source_table"]
        opt = spec["target_option"]
        src_row = tables[stbl].get(sid)
        if src_row is None:
            raise FileNotFoundError(f"Missing {sid!r} in table {stbl!r} (pilot_dir={args.pilot_dir})")

        holo_cif = _resolve_holo_cif(src_row, stbl)
        if not holo_cif.exists():
            raise FileNotFoundError(f"Holo CIF does not exist for {did}: {holo_cif}")

        holo_atoms = cc.parse_struct_heavy_atoms(holo_cif)
        binder_atoms = [a for a in holo_atoms if str(a["chain"]) == "B"]
        sugar_atoms = [a for a in holo_atoms if str(a["chain"]) not in ("A", "B")]

        rot_s, trans_s, sugar_rmsd, _, arm2_cl = align_m1_to_arm2(
            binder_atoms, sugar_atoms, arm2_atoms, target_option=opt, hv_cutoff=3.0,
        )
        if sugar_rmsd > float(args.max_sugar_rmsd):
            raise RuntimeError(
                f"STOP: {did} sugar_graft_rmsd={sugar_rmsd:.4f} A > {float(args.max_sugar_rmsd):.2f} A"
            )
        distal_rmsd = compute_distal_lacnac_rmsd(sugar_atoms, arm2_atoms, opt)

        # Compose transforms: arm2 = holo @ rot_s + trans_s; fb = arm2 @ rot_fb + trans_fb
        binder_arm2 = _transform_atoms(binder_atoms, rot_s, trans_s)
        binder_fb = _transform_atoms(binder_arm2, rot_fb, trans_fb)
        holo_sug_arm2 = _transform_atoms(sugar_atoms, rot_s, trans_s)
        holo_sug_fb = _transform_atoms(holo_sug_arm2, rot_fb, trans_fb)

        b_fb_xyz = np.asarray([a["xyz"] for a in binder_fb], dtype=np.float64)
        clashes = compute_domain_clashes_on_full_bare(b_fb_xyz, full_bare_atoms, chain_g_fb, hv_cutoff=3.0)

        out_cif = mapped_dir / f"{did}.cif"
        write_whole_enzyme_cif(
            out_cif,
            block_name=did,
            chain_a_atoms=chain_a_fb,
            chain_b_atoms=binder_fb,
            chain_g_sugars=chain_g_fb,
            chain_h_sugars=holo_sug_fb,
        )

        pos_iptm = src_row.get("pos_ipTM")
        if pos_iptm in (None, ""):
            pos_iptm = wt_row.get("lacnac_ipTM_mean") or ""

        summary_rows.append(
            {
                "design_id": did,
                "source_id": sid,
                "fold_id": str(src_row.get("fold_id") or spec["fold_id"]),
                "pos_ipTM": pos_iptm,
                "f_bur_distal": src_row.get("f_bur_distal", ""),
                "f_bur_gal": src_row.get("f_bur_gal", ""),
                "glycan_hbonds": src_row.get("glycan_hbonds", ""),
                "sugar_graft_rmsd": round(sugar_rmsd, 4),
                "distal_lacnac_rmsd": round(distal_rmsd, 4),
                "arm2_clash_3A": int(arm2_cl),
                "full_bare_clash_3A": clashes["full_bare_clash_3A"],
                "sushi4_clash_3A": clashes["sushi4_clash_3A"],
                "ctld_clash_3A": clashes["ctld_clash_3A"],
                "other_domain_clash_3A": clashes["other_domain_clash_3A"],
                "n624_stem_clash_3A": clashes["n624_stem_clash_3A"],
            }
        )
        LOG.info(
            "MAPPED %s | graft_rmsd=%.3f distal_rmsd=%.3f arm2_cl=%d fb_cl=%d (s4=%d ctld=%d other=%d stem=%d) -> %s",
            did,
            sugar_rmsd,
            distal_rmsd,
            arm2_cl,
            clashes["full_bare_clash_3A"],
            clashes["sushi4_clash_3A"],
            clashes["ctld_clash_3A"],
            clashes["other_domain_clash_3A"],
            clashes["n624_stem_clash_3A"],
            out_cif.name,
        )

    gb.write_tsv(mapped_dir / "summary.tsv", summary_rows)
    (run / ".done_map").write_text(datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ\n"), encoding="utf-8")
    LOG.info("Part 1 (--mode map) DONE: %d mapped CIFs -> %s", len(summary_rows), mapped_dir / "summary.tsv")
    return 0


def build_target_and_a3g3f_af3_json(
    *,
    name: str,
    target_seq: str,
    anchor_n624_1based: int,
    binder_seq: str,
    target_msa_fields: tuple[str, str, list[Any]],
    binder_msa_fields: tuple[str, str, list[Any]] | None = None,
    seed: int = 1,
) -> dict[str, Any]:
    """Build AF3 v1 JSON for `(Factor C or Sushi4 crop) + covalent N624 A3G3F (12 sugars) + M1 binder`."""
    t_seq = target_seq.strip().upper()
    b_seq = binder_seq.strip().upper()
    idx0 = int(anchor_n624_1based) - 1
    if not (0 <= idx0 < len(t_seq)) or t_seq[idx0] != "N":
        raise ValueError(
            f"Invalid N624 anchor {anchor_n624_1based} in target_seq (len={len(t_seq)}): "
            f"res={t_seq[idx0] if 0 <= idx0 < len(t_seq) else 'OOB'!r}"
        )
    if idx0 + 2 >= len(t_seq) or t_seq[idx0 + 1] == "P" or t_seq[idx0 + 2] not in ("S", "T"):
        raise ValueError(f"Anchor {anchor_n624_1based} ({t_seq[idx0:idx0+3]!r}) is not a valid N-X-S/T sequon")

    msa_cache: dict[tuple[str, str], tuple[str, str, list[Any]]] = {("", t_seq): target_msa_fields}
    if binder_msa_fields is not None:
        msa_cache[("", b_seq)] = binder_msa_fields

    state_spec = {
        "name": name,
        "chains": [
            {"type": "protein", "id": "A", "mutable": False, "sequence": t_seq},
            {"type": "protein", "id": "B", "mutable": False, "sequence": b_seq},
            {
                "type": "glycan",
                "anchor_chain": "A",
                "anchor_res_1based": int(anchor_n624_1based),
                "glycoform": "A3G3F",
            },
        ],
    }
    return hall_pred.build_state_af3_json(
        name=name,
        state_spec=state_spec,
        protomer_seqs={},
        msa_cache=msa_cache,
        seed=int(seed),
    )


def _pair_atom_hits(p1: np.ndarray, p2: np.ndarray, cutoff: float) -> int:
    if len(p1) == 0 or len(p2) == 0:
        return 0
    dm = np.linalg.norm(p1[:, None, :] - p2[None, :, :], axis=-1)
    return int(np.sum(dm.min(axis=1) <= float(cutoff)))


def _count_polar_hbonds(
    binder_atoms: Sequence[Mapping[str, Any]],
    sugar_atoms: Sequence[Mapping[str, Any]],
    cutoff: float = 3.5,
) -> int:
    b_no = np.asarray([a["xyz"] for a in binder_atoms if str(a["el"]).upper() in ("N", "O")], dtype=np.float64)
    s_no = np.asarray([a["xyz"] for a in sugar_atoms if str(a["el"]).upper() in ("N", "O")], dtype=np.float64)
    if len(b_no) == 0 or len(s_no) == 0:
        return 0
    dm = np.linalg.norm(b_no[:, None, :] - s_no[None, :, :], axis=-1)
    return int((dm <= float(cutoff)).sum())


def _pocket_res_set(
    binder_atoms: Sequence[Mapping[str, Any]],
    sugar_atoms: Sequence[Mapping[str, Any]],
    cutoff: float = 5.0,
) -> set[int]:
    if not binder_atoms or not sugar_atoms:
        return set()
    s_xyz = np.asarray([a["xyz"] for a in sugar_atoms], dtype=np.float64)
    b_xyz = np.asarray([a["xyz"] for a in binder_atoms], dtype=np.float64)
    dmin = np.linalg.norm(b_xyz[:, None, :] - s_xyz[None, :, :], axis=-1).min(axis=1)
    return {int(binder_atoms[i]["resnum"]) for i in range(len(binder_atoms)) if float(dmin[i]) <= float(cutoff)}


def score_and_normalize_af3_cofold(
    *,
    design_id: str,
    context: str,
    raw_cif: Path,
    summary: Mapping[str, Any],
    confidences: Mapping[str, Any],
    free_ref_cif: Path,
    full_bare_atoms: Sequence[Mapping[str, Any]],
    out_cif: Path,
    max_n624_dist: float = 2.8,
) -> dict[str, Any]:
    """Score one direct AF3 co-fold and write a normalized whole-enzyme `.cif` (`A=994`, `B=M1`, `G=A3G3F`)."""
    pred_atoms = cc.parse_struct_heavy_atoms(raw_cif)
    pred_a = [a for a in pred_atoms if str(a["chain"]) == "A"]
    pred_b = [a for a in pred_atoms if str(a["chain"]) == "B"]
    pred_sug = [a for a in pred_atoms if str(a["chain"]) not in ("A", "B")]

    b_xyz = np.asarray([a["xyz"] for a in pred_b], dtype=np.float64)
    sug_xyz = np.asarray([a["xyz"] for a in pred_sug], dtype=np.float64)
    if context == "sushi4_a3g3f":
        s4_xyz = np.asarray([a["xyz"] for a in pred_a], dtype=np.float64)
        other_prot_xyz = np.zeros((0, 3), dtype=np.float64)
    else:
        s4_xyz = np.asarray(
            [a["xyz"] for a in pred_a if SUSHI4_DOMAIN_RANGE[0] <= int(a["resnum"]) <= SUSHI4_DOMAIN_RANGE[1]],
            dtype=np.float64,
        )
        other_prot_xyz = np.asarray(
            [a["xyz"] for a in pred_a if not (SUSHI4_DOMAIN_RANGE[0] <= int(a["resnum"]) <= SUSHI4_DOMAIN_RANGE[1])],
            dtype=np.float64,
        )

    m1_gly_c45 = _pair_atom_hits(b_xyz, sug_xyz, 4.5)
    m1_hbonds = _count_polar_hbonds(pred_b, pred_sug, 3.5)
    m1_s4_c45 = _pair_atom_hits(b_xyz, s4_xyz, 4.5)
    m1_other_c45 = _pair_atom_hits(b_xyz, other_prot_xyz, 4.5)

    # Pocket overlap vs free holo reference
    ref_atoms = cc.parse_struct_heavy_atoms(free_ref_cif)
    ref_b = [a for a in ref_atoms if str(a["chain"]) == "B"]
    ref_sug = [a for a in ref_atoms if str(a["chain"]) not in ("A", "B")]
    pred_pok = _pocket_res_set(pred_b, pred_sug, cutoff=5.0)
    ref_pok = _pocket_res_set(ref_b, ref_sug, cutoff=5.0)
    union = pred_pok | ref_pok
    pocket_overlap = round((len(pred_pok & ref_pok) / len(union)) if union else 0.0, 4)

    # ipTM decomposition & binder pLDDT
    ip_bk = gb.extract_af3_chain_iptms(summary, bare=False)
    glyco_iptm = round(float(ip_bk["glyco_binder_vs_glycan_iptm"]), 4)
    prot_iptm = round(float(ip_bk["glyco_binder_vs_target_iptm"]), 4)
    overall_iptm = round(float(summary.get("iptm") or 0.0), 4)
    binder_plddt = round(100.0 * float(hall_score.compute_plddt(confidences, chain_id="B")), 2)

    # Normalize output CIF to whole-enzyme frame (A=994 aa Factor C, B=M1 binder, G=12-sugar A3G3F)
    fb_chain_a = [a for a in full_bare_atoms if str(a["chain"]) == "A"]
    if context == "sushi4_a3g3f":
        # Align predicted Sushi4 (A:1..63) CA onto full_bare_model.cif (A:549..611) CA
        pred_s4_ca = {
            int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64)
            for a in pred_a
            if str(a["atom"]).strip() == "CA" and 1 <= int(a["resnum"]) <= 63
        }
        fb_s4_ca = {
            int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64)
            for a in fb_chain_a
            if str(a["atom"]).strip() == "CA" and 549 <= int(a["resnum"]) <= 611
        }
        common_k = [k for k in range(63) if (1 + k) in pred_s4_ca and (549 + k) in fb_s4_ca]
        if len(common_k) < 3:
            raise ValueError(f"Insufficient Sushi4 CA pairs ({len(common_k)}) for {design_id}")
        rot, trans, _ = cc.kabsch_align(
            np.asarray([pred_s4_ca[1 + k] for k in common_k], dtype=np.float64),
            np.asarray([fb_s4_ca[549 + k] for k in common_k], dtype=np.float64),
        )
        out_a = fb_chain_a
        out_b = _transform_atoms(pred_b, rot, trans)
        out_g = _transform_atoms(pred_sug, rot, trans)
        b_fb_xyz = np.asarray([a["xyz"] for a in out_b], dtype=np.float64)
        # Exclude flexible apo Sushi5 loop (630..669) during rigid-apo full_bare grafting (consistent with M2 v3b & Batch-1)
        fb_prot_xyz = np.asarray(
            [
                a["xyz"]
                for a in fb_chain_a
                if not (FB_S5_FLEX_LOOP_RANGE[0] <= int(a["resnum"]) <= FB_S5_FLEX_LOOP_RANGE[1])
            ],
            dtype=np.float64,
        )
        full_bare_clash = (
            cc.pair_clash_count(b_fb_xyz, fb_prot_xyz, cutoff=3.0)
            if len(b_fb_xyz) and len(fb_prot_xyz)
            else 0
        )
    else:
        out_a = pred_a
        out_b = pred_b
        out_g = pred_sug
        a_xyz = np.asarray([a["xyz"] for a in pred_a], dtype=np.float64)
        # On native holo full994_a3g3f, use true heavy-atom steric clash cutoff 2.2 A (so normal 2.5-3.0 A H-bonds are not flagged)
        holo_clash_cutoff = 2.2 if str(context) == "full994_a3g3f" else 3.0
        full_bare_clash = cc.pair_clash_count(b_xyz, a_xyz, cutoff=holo_clash_cutoff) if len(b_xyz) and len(a_xyz) else 0

    # Verify N624 covalent attachment (A:599 ND2 <-> Chain G first NAG C1)
    c1_pts = [np.asarray(a["xyz"], dtype=np.float64) for a in out_g if str(a["chain"]) == "C" and str(a["atom"]).strip() == "C1"]
    nd2_pts = [
        np.asarray(a["xyz"], dtype=np.float64)
        for a in out_a
        if int(a["resnum"]) == FULL_BARE_N624_RES and str(a["atom"]).strip() == "ND2"
    ]
    if c1_pts and nd2_pts:
        n624_dist = float(np.linalg.norm(c1_pts[0] - nd2_pts[0]))
        if n624_dist > float(max_n624_dist):
            LOG.warning("%s: Chain G NAG C1 <-> A:%d ND2 = %.3f A (> %.2f A)", design_id, FULL_BARE_N624_RES, n624_dist, max_n624_dist)

    write_whole_enzyme_cif(
        out_cif,
        block_name=design_id,
        chain_a_atoms=out_a,
        chain_b_atoms=out_b,
        chain_g_sugars=out_g,
        chain_h_sugars=None,
    )

    binds_ok = int(m1_gly_c45 >= 15 and glyco_iptm >= 0.40)
    return {
        "glyco_ipTM": glyco_iptm,
        "protein_ipTM": prot_iptm,
        "overall_ipTM": overall_iptm,
        "binder_pLDDT": binder_plddt,
        "m1_n624_gly_c45": int(m1_gly_c45),
        "m1_n624_hbonds": int(m1_hbonds),
        "m1_sushi4_c45": int(m1_s4_c45),
        "m1_other_prot_c45": int(m1_other_c45),
        "pocket_overlap_vs_free": pocket_overlap,
        "full_bare_clash_3A": int(full_bare_clash),
        "binds_glyco_ok": binds_ok,
    }


def run_mode_af3(args: argparse.Namespace) -> int:
    """Part 2 (`--mode af3`): Run 6 direct AF3 co-folds (4 Sushi4+A3G3F + 2 full994+A3G3F) with real MSAs."""
    run = Path(args.run)
    af3_dir = run / "af3"
    raw_dir = af3_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    full_bare_json = Path(args.full_bare_json)
    gal3c_msa_json = Path(args.gal3c_msa_json)
    if not full_bare_json.exists():
        raise FileNotFoundError(f"Missing Factor C MSA JSON: {full_bare_json}")
    if not gal3c_msa_json.exists():
        raise FileNotFoundError(
            f"STOP: Missing real Gal3C MSA JSON at {gal3c_msa_json}; do NOT fold WT_Gal3C without real MSA!"
        )

    fb_payload = json.loads(full_bare_json.read_text(encoding="utf-8"))
    fb_seq = str(fb_payload["sequences"][0]["protein"]["sequence"]).strip().upper()
    if len(fb_seq) != FULL_BARE_LEN or fb_seq[FULL_BARE_N624_RES - 1 : FULL_BARE_N624_RES + 2] != "NGT":
        raise ValueError(
            f"Unexpected full_bare_data.json sequence (len={len(fb_seq)}, res599..601={fb_seq[598:601]!r})"
        )
    s4_crop_seq = fb_seq[SUSHI4_CROP_START - 1 : SUSHI4_CROP_END]
    if len(s4_crop_seq) != 84 or s4_crop_seq[SUSHI4_CROP_N624_RES - 1 : SUSHI4_CROP_N624_RES + 2] != "NGT":
        raise ValueError(
            f"Unexpected Sushi4 crop 549..632 (len={len(s4_crop_seq)}, res51..53={s4_crop_seq[50:53]!r})"
        )

    LOG.info("Extracting Factor C MSA fields (full 994 aa + Sushi4+N624 84 aa crop) from %s", full_bare_json)
    fb_msa = hall_pred.extract_msa_fields(fb_payload, fb_seq)
    s4_msa = hall_pred.extract_msa_fields(fb_payload, s4_crop_seq)

    LOG.info("Extracting real WT_Gal3C_C173S MSA + templates from %s", gal3c_msa_json)
    gal3c_msa = hall_pred.extract_msa_fields(gal3c_msa_json, cs.GAL3C_C173S_SEQ)
    gal3c_n_seqs = len(hall_pred.parse_a3m(gal3c_msa[0]))
    if gal3c_n_seqs < 5:
        raise ValueError(f"WT_Gal3C MSA in {gal3c_msa_json} has only {gal3c_n_seqs} sequences (expected real MSA)")
    LOG.info("WT_Gal3C MSA verified: %d unpaired sequences, %d templates", gal3c_n_seqs, len(gal3c_msa[2]))

    tables = load_source_tables(Path(args.pilot_dir), Path(args.prod_s0_dir))
    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))

    runner = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=int(args.num_recycles),
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=WHOLE_ENZYME_AF3_BUCKETS,
    )

    summary_rows: list[dict[str, Any]] = []
    for spec in AF3_SPECS:
        did = str(spec["design_id"])
        ctx = str(spec["context"])
        bid = str(spec["binder_id"])
        sid = str(spec["source_id"])
        stbl = str(spec["source_table"])
        src_row = tables[stbl].get(sid)
        if src_row is None:
            raise FileNotFoundError(f"Missing {sid!r} in table {stbl!r}")

        free_ref_cif = _resolve_holo_cif(src_row, stbl)
        b_seq = cs.GAL3C_C173S_SEQ if bool(spec["use_gal3c_msa"]) else str(src_row["sequence"]).strip().upper()
        if not b_seq:
            raise ValueError(f"Empty binder sequence for {did}")

        if ctx == "sushi4_a3g3f":
            t_seq, t_anchor, t_msa = s4_crop_seq, SUSHI4_CROP_N624_RES, s4_msa
        elif ctx == "full994_a3g3f":
            t_seq, t_anchor, t_msa = fb_seq, FULL_BARE_N624_RES, fb_msa
        else:
            raise ValueError(f"Unknown context {ctx!r}")

        jname = did.lower()
        job_dir = raw_dir / jname
        if (job_dir / f"{jname}_summary_confidences.json").exists():
            LOG.info("Resuming cached AF3 co-fold: %s", jname)
            cp_raw, sm, cf = hall_pred._read_af3_outputs(job_dir, jname)
        else:
            payload = build_target_and_a3g3f_af3_json(
                name=jname,
                target_seq=t_seq,
                anchor_n624_1based=t_anchor,
                binder_seq=b_seq,
                target_msa_fields=t_msa,
                binder_msa_fields=gal3c_msa if bool(spec["use_gal3c_msa"]) else None,
                seed=int(args.af3_seed),
            )
            LOG.info("Running AF3 co-fold: %s (context=%s, target_len=%d, binder_len=%d)", did, ctx, len(t_seq), len(b_seq))
            cp_raw, sm, cf = runner.predict_json(payload, job_dir, jname)

        metrics = score_and_normalize_af3_cofold(
            design_id=did,
            context=ctx,
            raw_cif=cp_raw,
            summary=sm,
            confidences=cf,
            free_ref_cif=free_ref_cif,
            full_bare_atoms=full_bare_atoms,
            out_cif=af3_dir / f"{did}.cif",
            max_n624_dist=float(args.max_n624_dist),
        )
        row = {
            "design_id": did,
            "context": ctx,
            "binder_id": bid,
            **metrics,
        }
        summary_rows.append(row)
        LOG.info(
            "AF3 %s | glyco_ipTM=%.4f prot_ipTM=%.4f overall=%.4f pLDDT=%.1f gly_c45=%d hb=%d s4_c45=%d other=%d ovlp=%.3f fb_cl=%d ok=%d",
            did,
            row["glyco_ipTM"],
            row["protein_ipTM"],
            row["overall_ipTM"],
            row["binder_pLDDT"],
            row["m1_n624_gly_c45"],
            row["m1_n624_hbonds"],
            row["m1_sushi4_c45"],
            row["m1_other_prot_c45"],
            row["pocket_overlap_vs_free"],
            row["full_bare_clash_3A"],
            row["binds_glyco_ok"],
        )
        # Write progressive summary after each fold so partial results survive any OOM
        gb.write_tsv(af3_dir / "summary.tsv", summary_rows)

    (run / ".done_af3").write_text(datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ\n"), encoding="utf-8")
    LOG.info("Part 2 (--mode af3) DONE: %d co-folds -> %s", len(summary_rows), af3_dir / "summary.tsv")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("map", "af3"), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--af3-seed", type=int, default=1)
    ap.add_argument("--num-recycles", type=int, default=3)
    ap.add_argument("--run", default=DEFAULT_RUN_DIR)
    ap.add_argument("--pilot-dir", default=DEFAULT_M1V3_PILOT_DIR)
    ap.add_argument("--prod-s0-dir", default=DEFAULT_PROD_S0_DIR)
    ap.add_argument("--arm2-a3g3f-cif", default=w10.DEFAULT_ARM2_A3G3F_CIF)
    ap.add_argument("--full-bare-cif", default=DEFAULT_FULL_BARE_CIF)
    ap.add_argument("--full-bare-json", default=DEFAULT_FULL_BARE_JSON)
    ap.add_argument("--gal3c-msa-json", default=DEFAULT_GAL3C_MSA_JSON)
    ap.add_argument("--jax-cache-dir", default=w8.DEFAULT_JAX_CACHE)
    ap.add_argument("--max-sugar-rmsd", type=float, default=10.0)
    ap.add_argument("--max-n624-dist", type=float, default=2.8)
    return ap


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ [%(name)s] %(message)s")
    logging.Formatter.converter = time.gmtime
    ap = build_parser()
    args = ap.parse_args(argv)
    w10.seed_all(int(args.seed))
    if args.mode == "map":
        return run_mode_map(args)
    return run_mode_af3(args)


if __name__ == "__main__":
    raise SystemExit(main())
