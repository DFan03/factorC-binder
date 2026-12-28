#!/usr/bin/env python3
"""Stage-2 Wave 5 Dry-Run (N624-G01): Full `A3G3F` (12-Sugar) + `Sushi4` Rim Campaign & CPU `ReGlyco` Negative Screen.

Platinum `MODIFY & GO` + User 2026-11-25 specification:
- **100% Full `A3G3F` (12 sugars, stem kept) + `Sushi4` Rim (ZERO `0`-rim arms, ZERO stem exclusion!)**:
  - **Arm `5a_a3g3f_3to1`** (`6` BBs, compact `65-85 aa`, `~3:1` glycan:rim): `23` full `A3G3F` polar atoms
    (`13` stem/core [`C NAG1: O7,N2,O3,O6`; `D NAG2: O7,N2,O3,O6`; `E FUC: O2,O3,O4`; `F BMA: O2,O4`] +
    `10` inner/crown [`G/H MAN4/5`: 2/ring; `I,J,K NAG6/7/8`: 1/ring; `L,M,N GAL10/11/12`: 1/ring])
    + `7` `Sushi4` rim tip atoms (`1`/res across `arm2 163, 164, 187, 188, 191, 192, 193`).
  - **Arm `5b_a3g3f_2to1`** (`6` BBs, medium `80-105 aa`, `~2:1` glycan:rim): same `23` full `A3G3F` polar atoms
    + `10-11` `Sushi4` rim tip atoms (`2`/res on `N624`-proximal `187, 188, 191, 192` + `1`/res on `163, 164, 193`).
- **Lightweight Negative Controls (User 2026-11-25):**
  - Stage 0 (`wave5_prep_target_json` + single AF3 + `wave5_prep_rfd4`): `arm2_a3g3f_model.cif` (`12` sugars, `n_pos=189`),
    `t0_audit` (`expected_n_sugars=12`, covalent connectivity), `cache_key="A3G3F"`.
  - Stage 1 (RFD4 beam in runner): `6 + 6 = 12` unique-seed BBs (`sm_binder_hbond_search`, `high/midpeak`, `ZERO RFD3`).
  - Stage 2 (`wave5_seq_design` + single `arm2+A3G3F` AF3 O1 + `wave5_score_arm2`): `4` seqs/BB (`2` LigandMPNN +
    `2` pocket-preserved SolubleMPNN, `0-Cys/0-Pro/0-sequon`), plus diagnostic branch metrics (`gal_contacts_45`,
    `outer_branch_contacts_45`, `stem_contacts_45`, `branch_to_stem_ratio`, `glyco_ring_pucker_ok`).
  - Stage 3 (`wave5_prep_reglyco` + CPU-only `reglyco_score.py`): Top `16` (`max_per_bb=3`, preferring `ctld==0`,
    `glycan_contacts_45>=8`, `hbonds>=2`, `sushi4_rim>=4`, `glyco_ring_pucker_ok==1`), offline CPU `ReGlyco`
    (`--auto-uniprot-624 --site A:624`, `6` cached glycans).
  - Stage 4 (`wave5_prep_finalists` + light Top `<= 6` confirmation): `<= 6` `arm2_bare` + `<= 6` `arm2_A1G0F`
    + GPU `tmol 0.2.0` (`asn_res_id=189, expected_n_sugars=12, cache_key="A3G3F"`) + Python `SC` + `E/dSASA*100`
    + `ipSAE_min`. (ZERO `N523`/`N767`/`O4`/`His6`/`af3_hall`/`RFD3`/`BoltzGen`/`Boltz-2` in dry-run.)
  - Stage 5 (`wave5_report`): Writes `wave5_dryrun_master.tsv`.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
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
import n624_glyco_wave3 as w3  # noqa: E402
import n624_glyco_wave4 as w4  # noqa: E402

LOG = logging.getLogger("n624_glyco_wave5")

ARM2_N624_POS = w3.ARM2_N624_POS  # 189
ARM2_LEN = 215
A3G3F_N_SUGARS = len(gb.GLYCOFORM_TREES["A3G3F"])  # 12
WAVE5_CACHE_KEY = "A3G3F"

# N624-proximal Sushi4 rim residues (2 outermost tip atoms in 5b_a3g3f_2to1 -> 10-11 rim atoms total)
PROXIMAL_N624_RIM_DOUBLE: frozenset[int] = frozenset({187, 188, 191, 192})

# Wave 5 dry-run sub-arms: 100% Full A3G3F + Sushi4 Rim (ZERO 0-rim arm, ZERO stem exclusion!)
WAVE5_SUBARMS: tuple[dict[str, Any], ...] = (
    {
        "sub_arm": "5a_a3g3f_3to1",
        "mode": "a3g3f_3to1",
        "glycoform": "A3G3F",
        "seg_min": 65,
        "seg_max": 85,
        "cif_name": "arm2_a3g3f_5a_3to1.cif",
        "out_subdir": "rfd4_5a_3to1",
        "prefix": "w5a_3to1",
        "default_n": 6,
    },
    {
        "sub_arm": "5b_a3g3f_2to1",
        "mode": "a3g3f_2to1",
        "glycoform": "A3G3F",
        "seg_min": 80,
        "seg_max": 105,
        "cif_name": "arm2_a3g3f_5b_2to1.cif",
        "out_subdir": "rfd4_5b_2to1",
        "prefix": "w5b_2to1",
        "default_n": 6,
    },
)


def get_wave5_tmol_kwargs() -> dict[str, Any]:
    """Return explicit Wave 5 `tmol 0.2.0` kwargs enforcing `expected_n_sugars=12` and `cache_key='A3G3F'`."""
    return {
        "asn_res_id": ARM2_N624_POS,
        "expected_n_sugars": A3G3F_N_SUGARS,
        "cache_key": WAVE5_CACHE_KEY,
    }


# ---------------- 1. Dynamic A3G3F Sugar Role Classification ----------------
def identify_a3g3f_sugar_roles(
    atoms_or_cif: Path | Sequence[Mapping[str, Any]],
    *,
    asn_res_id: int = ARM2_N624_POS,
    strict: bool = False,
) -> dict[str, Any]:
    """Dynamically classify the 12 `A3G3F` sugar chains from 3D bonding geometry + CCD names.

    Returns exact chain lists for:
    - `stem_chains`: `[R1_NAG1, R2_NAG2, R_FUC]` (3 proximal stem chains closest/bonded to `ASN-189`)
    - `bma_chains`: `[R3_BMA]` (1 core beta-mannose chain)
    - `man_chains`: `[R4_MAN, R5_MAN]` (2 core alpha-mannose chains)
    - `core_chains`: `bma_chains + man_chains` (3 trimannose core chains)
    - `outer_nag_chains`: 3 antenna `NAG` chains (`R6, R7, R8`)
    - `gal_chains`: 3 terminal `GAL` chains (`R10, R11, R12`)
    """
    atoms = w3.parse_mmcif_heavy_atoms(atoms_or_cif) if isinstance(atoms_or_cif, (str, Path)) else list(atoms_or_cif)

    by_ch: dict[str, list[Mapping[str, Any]]] = {}
    ch_comp: dict[str, str] = {}
    for a in atoms:
        comp = str(a["comp"]).strip().upper()
        ch = str(a["chain"]).strip()
        if comp in gb.SUGAR_CCDS or (ch not in ("A", "B") and str(a.get("group", "HETATM")) == "HETATM"):
            by_ch.setdefault(ch, []).append(a)
            ch_comp[ch] = comp

    n_total = len(by_ch)
    if strict and n_total != A3G3F_N_SUGARS:
        raise ValueError(f"Expected {A3G3F_N_SUGARS} A3G3F sugar chains, found {n_total}: {sorted(by_ch)}")

    asn_atoms = [a for a in atoms if str(a["chain"]).strip() == "A" and int(a["resnum"]) == int(asn_res_id)]
    nd2_list = [a for a in asn_atoms if str(a["atom"]).strip() == "ND2"]
    if nd2_list:
        nd2_xyz = np.asarray(nd2_list[0]["xyz"], dtype=np.float64)
    elif asn_atoms:
        nd2_xyz = np.mean([np.asarray(a["xyz"], dtype=np.float64) for a in asn_atoms], axis=0)
    else:
        nd2_xyz = None

    def _atom_xyz(ch: str, name: str) -> np.ndarray | None:
        for a in by_ch.get(ch, []):
            if str(a["atom"]).strip() == name:
                return np.asarray(a["xyz"], dtype=np.float64)
        return None

    def _centroid(ch: str) -> np.ndarray:
        return np.mean([np.asarray(a["xyz"], dtype=np.float64) for a in by_ch[ch]], axis=0)

    nag_chs = sorted(ch for ch, comp in ch_comp.items() if comp == "NAG")
    fuc_chs = sorted(ch for ch, comp in ch_comp.items() if comp == "FUC")
    gal_chs = sorted(ch for ch, comp in ch_comp.items() if comp == "GAL")
    bma_chs = sorted(ch for ch, comp in ch_comp.items() if comp == "BMA")
    man_chs = sorted(ch for ch, comp in ch_comp.items() if comp == "MAN")

    r1_ch: str | None = None
    r2_ch: str | None = None
    if nag_chs:
        if nd2_xyz is not None:
            r1_ch = min(
                nag_chs,
                key=lambda ch: float(np.linalg.norm((_atom_xyz(ch, "C1") if _atom_xyz(ch, "C1") is not None else _centroid(ch)) - nd2_xyz)),
            )
        else:
            r1_ch = nag_chs[0]

        rem_nags = [ch for ch in nag_chs if ch != r1_ch]
        if rem_nags:
            r1_ref = _atom_xyz(r1_ch, "O4")
            if r1_ref is None:
                r1_ref = _centroid(r1_ch)
            r2_ch = min(
                rem_nags,
                key=lambda ch: float(np.linalg.norm((_atom_xyz(ch, "C1") if _atom_xyz(ch, "C1") is not None else _centroid(ch)) - r1_ref)),
            )

    stem_chains = [ch for ch in (r1_ch, r2_ch) if ch is not None] + fuc_chs
    stem_set = set(stem_chains)
    outer_nag_chains = [ch for ch in nag_chs if ch not in stem_set]
    core_chains = bma_chs + man_chs

    if strict:
        if (
            len(stem_chains) != 3
            or len(bma_chs) != 1
            or len(man_chs) != 2
            or len(outer_nag_chains) != 3
            or len(gal_chs) != 3
        ):
            raise ValueError(
                f"Unexpected A3G3F role partition: stem={stem_chains}, bma={bma_chs}, man={man_chs}, "
                f"outer_nag={outer_nag_chains}, gal={gal_chs}"
            )

    asn_r1_dist = float("nan")
    if nd2_xyz is not None and r1_ch is not None:
        r1_c1 = _atom_xyz(r1_ch, "C1")
        if r1_c1 is not None:
            asn_r1_dist = float(np.linalg.norm(r1_c1 - nd2_xyz))

    return {
        "n_sugars": n_total,
        "r1_chain": r1_ch,
        "r2_chain": r2_ch,
        "fuc_chains": fuc_chs,
        "bma_chains": bma_chs,
        "man_chains": man_chs,
        "stem_chains": stem_chains,
        "core_chains": core_chains,
        "outer_nag_chains": outer_nag_chains,
        "gal_chains": gal_chs,
        "all_sugar_chains": sorted(by_ch.keys()),
        "asn_nd2_r1_c1_dist_a": round(asn_r1_dist, 4) if math.isfinite(asn_r1_dist) else None,
    }


# ---------------- 2. FULL_A3G3F_GLYCAN + Sushi4 Rim Hotspot Selector (ZERO 0-Rim Arm!) ----------------
def select_full_a3g3f_hotspots(
    atoms_or_cif: Path | Sequence[Mapping[str, Any]],
    *,
    mode: str = "a3g3f_3to1",
    rim_res: Sequence[int] = w3.ARM3A_RIM_RES,
    asn_res_id: int = ARM2_N624_POS,
) -> dict[str, Any]:
    """Select FULL `A3G3F` (12 sugars, stem kept) + `Sushi4` Rim hotspots per Platinum `MODIFY & GO`.

    Modes (ZERO `0`-rim arms!):
    - `a3g3f_3to1` (`~3:1` glycan:rim): `23` full `A3G3F` polar atoms (`13` stem/core: `C NAG1 O7,N2,O3,O6` [4] +
      `D NAG2 O7,N2,O3,O6` [4] + `E FUC O2,O3,O4` [3] + `F BMA O2,O4` [2]; plus `10` inner/crown:
      `G/H MAN4/5` 2/ring [4] + `I,J,K NAG6/7/8` 1/ring [3] + `L,M,N GAL10/11/12` 1/ring [3])
      + `7` `Sushi4` rim tip atoms (`1`/res across `163, 164, 187, 188, 191, 192, 193`).
    - `a3g3f_2to1` (`~2:1` glycan:rim): same `23` full `A3G3F` polar atoms
      + `10-11` `Sushi4` rim tip atoms (`2`/res on `N624`-proximal `187, 188, 191, 192` + `1`/res on `163, 164, 193`).
    """
    if mode not in ("a3g3f_3to1", "a3g3f_2to1"):
        raise ValueError(f"Unsupported Wave 5 hotspot mode {mode!r}; expected 'a3g3f_3to1' or 'a3g3f_2to1' (0-rim dropped)")

    atoms = w3.parse_mmcif_heavy_atoms(atoms_or_cif) if isinstance(atoms_or_cif, (str, Path)) else list(atoms_or_cif)
    roles = identify_a3g3f_sugar_roles(atoms, asn_res_id=asn_res_id, strict=False)

    def _pick_sugar_atoms(ch: str, preferred_names: Sequence[str], max_n: int) -> list[tuple[str, int, str]]:
        sub = [a for a in atoms if str(a["chain"]).strip() == ch]
        by_name = {str(a["atom"]).strip(): a for a in sub}
        picked: list[tuple[str, int, str]] = []
        for nm in preferred_names:
            if nm in by_name:
                picked.append((ch, int(by_name[nm]["resnum"]), nm))
                if len(picked) >= max_n:
                    break
        if len(picked) < max_n:
            for a in sorted(sub, key=lambda x: str(x["atom"])):
                nm = str(a["atom"]).strip()
                el = str(a.get("elem", "")).strip().upper()
                tup = (ch, int(a["resnum"]), nm)
                if el in ("O", "N") and nm != "O5" and tup not in picked:
                    picked.append(tup)
                    if len(picked) >= max_n:
                        break
        return picked

    # Conserved stem: C NAG1 (4) + D NAG2 (4) + E FUC (3) = 11 atoms
    hot_stem: list[tuple[str, int, str]] = []
    if roles["r1_chain"]:
        hot_stem.extend(_pick_sugar_atoms(roles["r1_chain"], ("O7", "N2", "O3", "O6"), 4))
    if roles["r2_chain"]:
        hot_stem.extend(_pick_sugar_atoms(roles["r2_chain"], ("O7", "N2", "O3", "O6"), 4))
    for fch in roles["fuc_chains"]:
        hot_stem.extend(_pick_sugar_atoms(fch, ("O2", "O3", "O4"), 3))

    # Core trimannose: F BMA (2: O2,O4) + G/H MAN4/5 (2/ring: O4,O6 / O3,O4) = 6 atoms (13 stem+BMA, 4 MAN)
    hot_bma: list[tuple[str, int, str]] = []
    for bch in roles["bma_chains"]:
        hot_bma.extend(_pick_sugar_atoms(bch, ("O2", "O4", "O6", "O3"), 2))

    hot_man: list[tuple[str, int, str]] = []
    for idx_m, mch in enumerate(roles["man_chains"]):
        prefs = ("O4", "O6", "O3") if idx_m == 0 else ("O3", "O4", "O6")
        hot_man.extend(_pick_sugar_atoms(mch, prefs, 2))
    hot_core = hot_bma + hot_man

    # Outer antenna NAG6/7/8 (I,J,K): 1/ring from (O7, N2, O6) = 3 atoms
    hot_outer_nag: list[tuple[str, int, str]] = []
    for nch in roles["outer_nag_chains"]:
        hot_outer_nag.extend(_pick_sugar_atoms(nch, ("O7", "N2", "O6"), 1))

    # Terminal GAL10/11/12 (L,M,N): 1/ring from (O3, O4, O6) = 3 atoms
    hot_gal: list[tuple[str, int, str]] = []
    for gch in roles["gal_chains"]:
        hot_gal.extend(_pick_sugar_atoms(gch, ("O3", "O4", "O6"), 1))

    # Sushi4 rim: ALWAYS > 0! 7 atoms in a3g3f_3to1 (1/res); 10-11 atoms in a3g3f_2to1 (2/res on 187,188,191,192)
    hot_rim: list[tuple[str, int, str]] = []
    for rid in rim_res:
        sub = [a for a in atoms if str(a["chain"]).strip() == "A" and int(a["resnum"]) == int(rid)]
        if not sub:
            continue
        k_res = 2 if (mode == "a3g3f_2to1" and int(rid) in PROXIMAL_N624_RIM_DOUBLE) else 1
        ca_atoms = [a for a in sub if str(a["atom"]).strip() == "CA"]
        ca_xyz = np.asarray(ca_atoms[0]["xyz"], dtype=np.float64) if ca_atoms else np.asarray(sub[0]["xyz"], dtype=np.float64)
        sc = [a for a in sub if str(a["atom"]).strip() not in w3.BACKBONE_ATOMS]
        if sc:
            sc_sorted = sorted(
                sc,
                key=lambda a: (-float(np.linalg.norm(np.asarray(a["xyz"], dtype=np.float64) - ca_xyz)), str(a["atom"])),
            )
            for a in sc_sorted[:k_res]:
                hot_rim.append(("A", int(rid), str(a["atom"]).strip()))
        elif ca_atoms:
            hot_rim.append(("A", int(rid), "CA"))

    hot_sugar = hot_stem + hot_core + hot_outer_nag + hot_gal
    if not hot_stem or not hot_gal or not hot_rim:
        raise ValueError(
            f"FULL_A3G3F_GLYCAN + Rim requires stem>0, gal>0, rim>0 "
            f"(got stem={len(hot_stem)}, gal={len(hot_gal)}, rim={len(hot_rim)})"
        )

    n_sugar = len(hot_sugar)
    n_rim = len(hot_rim)
    return {
        "mode": mode,
        "hotspot_policy": "FULL_A3G3F_GLYCAN_PLUS_RIM",
        "cache_key": WAVE5_CACHE_KEY,
        "roles": roles,
        "hot_stem": hot_stem,
        "hot_bma": hot_bma,
        "hot_man": hot_man,
        "hot_core": hot_core,
        "hot_outer_nag": hot_outer_nag,
        "hot_gal": hot_gal,
        "hot_sugar": hot_sugar,
        "hot_rim": hot_rim,
        "n_stem_atoms": len(hot_stem),
        "n_stem_plus_bma_atoms": len(hot_stem) + len(hot_bma),
        "n_core_atoms": len(hot_core),
        "n_outer_nag_atoms": len(hot_outer_nag),
        "n_gal_atoms": len(hot_gal),
        "n_sugar_total": n_sugar,
        "n_rim_atoms": n_rim,
        "glycan_to_rim_ratio": round(n_sugar / max(n_rim, 1), 3),
    }


def build_wave5_full_a3g3f_rfd4_cif(
    in_cif: Path,
    out_cif: Path,
    *,
    mode: str = "a3g3f_3to1",
    seg_min: int = 65,
    seg_max: int = 85,
    rim_res: Sequence[int] = w3.ARM3A_RIM_RES,
) -> dict[str, Any]:
    """Build AtomWorks-annotated RFD4 mmCIF targeting FULL `A3G3F` (12 sugars) + `Sushi4` rim (`C_CRDGRP=1` on A1-215 bb, `0` on sugars)."""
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

    hs = select_full_a3g3f_hotspots(in_cif, mode=mode, rim_res=rim_res)
    hot_set = set(hs["hot_sugar"]) | set(hs["hot_rim"])
    stem_set = set(hs["roles"]["stem_chains"])
    gal_set = set(hs["roles"]["gal_chains"])

    out_cif.parent.mkdir(parents=True, exist_ok=True)
    parsed = parse(str(in_cif), config=DISTILLATION)
    aa = as_atom_array_plus(parsed["assemblies"]["1"][0])
    aa = insert_expandable_segment(
        aa, seg_min=int(seg_min), seg_max=int(seg_max), new_chain=True, new_chain_id="B", new_chain_type=ChainType.POLYPEPTIDE_L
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
    n_ann_stem = 0
    n_ann_gal = 0
    n_ann_rim = 0
    for idx in range(aa.array_length()):
        ch = str(aa.chain_id[idx])
        key = (ch, int(aa.res_id[idx]), str(aa.atom_name[idx]).strip())
        if key in hot_set:
            hot_mask[idx] = True
            if ch in stem_set:
                n_ann_stem += 1
            elif ch in gal_set:
                n_ann_gal += 1
            elif ch == "A":
                n_ann_rim += 1

    assert n_ann_stem > 0 and n_ann_gal > 0 and n_ann_rim > 0, (
        f"FULL_A3G3F_GLYCAN_PLUS_RIM missing stem({n_ann_stem})/gal({n_ann_gal})/rim({n_ann_rim}) in {out_cif}"
    )

    C_HOT.set_annotation(aa, hot_mask)
    C_IDX.set_annotation(aa, np.ones(aa.array_length(), dtype=bool))
    sync_index_groups(aa, preserve_manual_edits=True)
    to_cif_file(aa, str(out_cif), save_standard_annotations=True, chain_disambiguation="chain_iid")

    hs["n_hot_annotated"] = int(hot_mask.sum())
    hs["n_annotated_stem"] = n_ann_stem
    hs["n_annotated_gal"] = n_ann_gal
    hs["n_annotated_rim"] = n_ann_rim
    hs["seg_min"] = int(seg_min)
    hs["seg_max"] = int(seg_max)
    hs["out_cif"] = str(out_cif)
    LOG.info(
        "build_wave5_full_a3g3f_rfd4_cif wrote %s (mode=%s, stem=%d, core=%d, outer_nag=%d, gal=%d, rim=%d, ratio=%.2f, annotated=%d)",
        out_cif, mode, hs["n_stem_atoms"], hs["n_core_atoms"], hs["n_outer_nag_atoms"],
        hs["n_gal_atoms"], hs["n_rim_atoms"], hs["glycan_to_rim_ratio"], hs["n_hot_annotated"],
    )
    return hs


# ---------------- 3. Stage 0: Target AF3 JSON, t0_audit & RFD4 Input Prep ----------------
def cmd_wave5_prep_target_json(args: argparse.Namespace) -> int:
    """Write single `arm2_a3g3f.json` (`215-aa arm2`, `n_pos=189`, `A3G3F` 12 sugars, cached MSA, `modelSeeds=[1]`)."""
    run = Path(args.run)
    arm2_seq = w4._read_arm2_seq(run)
    msa_json = Path(args.msa_json)
    msa_opt = msa_json if msa_json.exists() else None
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = gb.build_af3_glyco_json(
        name="arm2_a3g3f",
        target_seq=arm2_seq,
        target_n624_1based=ARM2_N624_POS,
        glycoform="A3G3F",
        binder_seq=None,
        target_msa_json=msa_opt,
        seed=1,
    )
    out_json.write_text(json.dumps(payload), encoding="utf-8")
    LOG.info(
        "wave5_prep_target_json wrote %s (arm2=%d aa, n_pos=%d, A3G3F=%d sugars, cache_key=%s)",
        out_json, len(arm2_seq), ARM2_N624_POS, A3G3F_N_SUGARS, WAVE5_CACHE_KEY,
    )
    return 0


def audit_arm2_a3g3f_target(cif_path: Path, *, max_asn_c1_dist_a: float = 2.0) -> dict[str, Any]:
    """Run Stage 0 `t0_audit` on `arm2_a3g3f_model.cif`: verifies `expected_n_sugars=12` and covalent `ASN-189:ND2-C1` bond."""
    atoms = w3.parse_mmcif_heavy_atoms(cif_path)
    roles = identify_a3g3f_sugar_roles(atoms, asn_res_id=ARM2_N624_POS, strict=True)
    stereo = gb.check_glycan_stereochemistry(
        w4._to_gb_atoms(atoms), asn_res_id=ARM2_N624_POS, expected_n_sugars=A3G3F_N_SUGARS
    )
    dist = roles["asn_nd2_r1_c1_dist_a"]
    covalent_ok = bool(dist is not None and float(dist) <= max_asn_c1_dist_a)
    n_sugars_ok = bool(stereo["n_sugars_ok"])
    o1_leak_ok = bool(stereo["o1_leak_ok"])
    audit_ok = bool(n_sugars_ok and o1_leak_ok and covalent_ok)
    return {
        "audit_ok": audit_ok,
        "expected_n_sugars": A3G3F_N_SUGARS,
        "cache_key": WAVE5_CACHE_KEY,
        "n_sugars": roles["n_sugars"],
        "n_sugars_ok": n_sugars_ok,
        "o1_leak_ok": o1_leak_ok,
        "asn_nd2_r1_c1_dist_a": dist,
        "covalent_asn_bond_ok": covalent_ok,
        "ring_pucker_ok": w4.compute_glyco_ring_pucker_ok(stereo),
        "strict_stereo_ok": int(stereo["glyco_stereo_ok"]),
        "roles": roles,
    }


def cmd_wave5_prep_rfd4(args: argparse.Namespace) -> int:
    """Run Stage 0 `t0_audit` on `arm2_a3g3f_model.cif` (12 covalent sugars), build 5a (`3:1`) & 5b (`2:1`) RFD4 CIFs."""
    run = Path(args.run)
    out_dir = Path(args.out_dir)
    cifs_dir = out_dir / "inputs"
    cifs_dir.mkdir(parents=True, exist_ok=True)

    a3g3f_cif = Path(args.arm2_a3g3f_cif) if args.arm2_a3g3f_cif else (
        run / "targets" / "af3_out" / "arm2_a3g3f" / "arm2_a3g3f_model.cif"
    )
    if not a3g3f_cif.exists():
        raise FileNotFoundError(f"Missing arm2 A3G3F target CIF: {a3g3f_cif}")

    t0 = audit_arm2_a3g3f_target(a3g3f_cif)
    if not t0["audit_ok"]:
        raise RuntimeError(
            f"Stage 0 t0_audit FAILED on {a3g3f_cif}: n_sugars={t0['n_sugars']}/{A3G3F_N_SUGARS}, "
            f"o1_leak_ok={t0['o1_leak_ok']}, asn_nd2_r1_c1_dist_a={t0['asn_nd2_r1_c1_dist_a']}"
        )

    quotas = {
        "5a_a3g3f_3to1": int(args.n_5a),
        "5b_a3g3f_2to1": int(args.n_5b),
    }

    manifest: dict[str, Any] = {
        "hotspot_policy": "FULL_A3G3F_GLYCAN_PLUS_RIM",
        "stem_excluded": False,
        "zero_rim_arms": 0,
        "rfd3_enabled": False,
        "expected_n_sugars": A3G3F_N_SUGARS,
        "cache_key": WAVE5_CACHE_KEY,
        "target_cif": str(a3g3f_cif),
        "t0_audit": t0,
        "sub_arms": {},
    }

    for cfg in WAVE5_SUBARMS:
        sa = cfg["sub_arm"]
        out_cif = cifs_dir / cfg["cif_name"]
        hs = build_wave5_full_a3g3f_rfd4_cif(
            a3g3f_cif,
            out_cif,
            mode=cfg["mode"],
            seg_min=int(cfg["seg_min"]),
            seg_max=int(cfg["seg_max"]),
        )
        assert hs["n_stem_atoms"] > 0 and hs["n_gal_atoms"] > 0 and hs["n_rim_atoms"] > 0
        manifest["sub_arms"][sa] = {
            "mode": cfg["mode"],
            "target_glycoform": "A3G3F",
            "expected_n_sugars": A3G3F_N_SUGARS,
            "cache_key": WAVE5_CACHE_KEY,
            "out_cif": str(out_cif),
            "seg_min": int(cfg["seg_min"]),
            "seg_max": int(cfg["seg_max"]),
            "n_replicates": quotas[sa],
            "n_stem_atoms": hs["n_stem_atoms"],
            "n_stem_plus_bma_atoms": hs["n_stem_plus_bma_atoms"],
            "n_core_atoms": hs["n_core_atoms"],
            "n_outer_nag_atoms": hs["n_outer_nag_atoms"],
            "n_gal_atoms": hs["n_gal_atoms"],
            "n_sugar_total": hs["n_sugar_total"],
            "n_rim_atoms": hs["n_rim_atoms"],
            "glycan_to_rim_ratio": hs["glycan_to_rim_ratio"],
            "n_hot_annotated": hs["n_hot_annotated"],
        }

    (out_dir / "prep_5_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    LOG.info("wave5_prep_rfd4 t0_audit PASSED & wrote 5a(3:1)+5b(2:1) FULL_A3G3F_GLYCAN CIFs under %s", out_dir)
    return 0


# ---------------- 4. Stage 2: Sequence Design & Branch-Resolved A3G3F Scoring ----------------
def cmd_wave5_seq_design(args: argparse.Namespace) -> int:
    """Discover up to 12 unique-seed RFD4 beam BBs (6+6), run 2 LigandMPNN + 2 pocket-preserved SolMPNN, prep single arm2+A3G3F O1."""
    run = Path(args.run)
    out_dir = Path(args.out_dir)
    arm2_seq = w4._read_arm2_seq(run)
    msa_json = Path(args.msa_json)
    msa_opt = msa_json if msa_json.exists() else None

    quotas = {
        "5a_a3g3f_3to1": int(args.n_5a),
        "5b_a3g3f_2to1": int(args.n_5b),
    }

    backbones: list[tuple[str, str, Path]] = []
    for cfg in WAVE5_SUBARMS:
        sa = cfg["sub_arm"]
        q = quotas[sa]
        sdir = out_dir / cfg["out_subdir"] / "out" / "inference_samples"
        if sdir.exists() and q > 0:
            raw_cifs = sorted(sdir.rglob("*_generated.cif"))
            picked = mc2.dedup_rfd4_beam_cifs_by_rep(raw_cifs, quota=q)
            for idx, cif in enumerate(picked, 1):
                backbones.append((sa, f"{cfg['prefix']}_bb{idx:02d}", cif))

    pdbs_dir = out_dir / "complex_pdbs"
    s4_pdbs_dir = out_dir / "s4_design_pdbs"
    mpnn_dir = out_dir / "mpnn"
    o1_in = out_dir / "af3_o1_in"
    o1_in.mkdir(parents=True, exist_ok=True)

    n_full = int(args.n_full_mpnn)
    n_sol = int(args.n_sol_mpnn)
    design_rows: list[dict[str, Any]] = []

    for sub_arm, bb_id, cif_path in backbones:
        pdb_path = pdbs_dir / f"{bb_id}.pdb"
        s4_pdb_path = s4_pdbs_dir / f"{bb_id}.pdb"
        try:
            _, bnd_len = w4._write_clean_complex_pdb_w4(
                cif_path, pdb_path, expected_target_len=ARM2_LEN, s4_crop_pdb=s4_pdb_path
            )
        except Exception as exc:
            LOG.warning("wave5_seq_design skip %s (%s): %s", bb_id, cif_path.name, exc)
            continue

        rc_diag = w3.compute_rigid_arm2_clash_diagnostics(pdb_path)
        all_b = list(range(1, bnd_len + 1))
        seen: set[str] = set()

        def _append_row(did: str, seq_track: str, seq: str, v: Mapping[str, Any], mpnn_mode: str) -> None:
            design_rows.append({
                "campaign_id": "N624-G01",
                "cycle": "wave5_dryrun",
                "arm": "wave5_a3g3f",
                "sub_arm": sub_arm,
                "target_glycoform": "A3G3F",
                "hotspot_mode": "FULL_A3G3F_GLYCAN_PLUS_RIM",
                "source_backbone": bb_id,
                "sequence_track": seq_track,
                "design_id": did,
                "binder_len": bnd_len,
                "sequence": seq,
                "cys_cnt": v["cys_cnt"],
                "pro_cnt": v["pro_cnt"],
                "sequon_cnt": v["sequon_cnt"],
                "n_predicted_structures": 0,
                "design_struct": str(s4_pdb_path if s4_pdb_path.exists() else pdb_path),
                "complex_pdb": str(pdb_path),
                "track": "wave5_dryrun",
                "mpnn_mode": mpnn_mode,
                "max_hydropatch": v["max_hydropatch"],
                "rigid_neck_hv25": rc_diag["rigid_neck_hv25"],
                "rigid_ctld_hv25": rc_diag["rigid_ctld_hv25"],
                "rigid_clash_ok": rc_diag["rigid_clash_ok"],
            })

        # 2 full LigandMPNN (n_samples=32, T=0.15, pack_side_chains=True, N:-2.5 rescue)
        s1_res = mc2._run_mpnn_with_sequon_rescue(
            pdb_path,
            all_b,
            mpnn_dir / "full" / bb_id,
            bnd_len=bnd_len,
            seen=seen,
            target_n=n_full,
            model_type="ligand_mpnn",
            checkpoint=mc2.LIG_MPNN_WT,
            n_samples=32,
            temperature=0.15,
            pack_side_chains=True,
        )
        s1_seq: str | None = None
        s1_packed: Path | None = None
        for idx_s1, (seq, v, packed_p, mmode) in enumerate(s1_res, 1):
            if s1_seq is None:
                s1_seq = seq
                s1_packed = packed_p
            _append_row(f"{bb_id}_s1_{idx_s1}", "ligandmpnn", seq, v, mmode)

        # 2 pocket-preserved exterior SolubleMPNN (<= 6.0 A fixed)
        src_s2 = s1_packed if s1_packed is not None else pdb_path
        pocket = mc2.pocket_res_1based_from_pdb(src_s2, cutoff=6.0)
        exterior = [i for i in all_b if i not in pocket]
        if exterior:
            s2_pdb = mpnn_dir / "sol" / f"{bb_id}_pocket_preserved.pdb"
            mc2.prepare_pocket_preserved_pdb(src_s2, s2_pdb, pocket_res_1based=pocket, new_seq=s1_seq)
            s2_res = mc2._run_mpnn_with_sequon_rescue(
                s2_pdb,
                exterior,
                mpnn_dir / "sol" / bb_id,
                bnd_len=bnd_len,
                seen=seen,
                target_n=n_sol,
                model_type="soluble_mpnn",
                checkpoint=mc2.SOL_MPNN_WT,
                fixed_res_1based=sorted(pocket),
                n_samples=32,
                temperature=0.15,
            )
            for idx_s2, (seq, v, _, mmode) in enumerate(s2_res, 1):
                _append_row(f"{bb_id}_s2_{idx_s2}", "hybrid_solmpnn", seq, v, mmode)

    extra_cols = [
        "sub_arm", "hotspot_mode", "design_struct", "complex_pdb", "track",
        "mpnn_mode", "max_hydropatch", "rigid_neck_hv25", "rigid_ctld_hv25", "rigid_clash_ok",
    ]
    gb.write_tsv(out_dir / "designs_wave5.tsv", design_rows, gb.LINEAGE_COLS + extra_cols)

    # Single AF3 screening pass: arm2 + A3G3F ONLY (zero negative AF3 runs in Stage 2!)
    for row in design_rows:
        did = str(row["design_id"]).lower()
        j = gb.build_af3_glyco_json(
            name=did,
            target_seq=arm2_seq,
            target_n624_1based=ARM2_N624_POS,
            glycoform="A3G3F",
            binder_seq=str(row["sequence"]),
            target_msa_json=msa_opt,
            seed=1,
        )
        (o1_in / f"{did}.json").write_text(json.dumps(j), encoding="utf-8")

    n_bbs = len({r["source_backbone"] for r in design_rows})
    LOG.info(
        "wave5_seq_design wrote %d designs from %d/%d RFD4 BBs (single arm2+A3G3F O1 pass)",
        len(design_rows), n_bbs, len(backbones),
    )
    return 0


def compute_branch_resolved_contacts(
    atoms_or_cif: Path | Sequence[Mapping[str, Any]],
    *,
    asn_res_id: int = ARM2_N624_POS,
) -> dict[str, Any]:
    """Compute informative branch-resolved contact decomposition on a 12-sugar `arm2 + A3G3F` complex.

    Strictly diagnostic (NOT an exclusion gate):
    - `gal_contacts_45`: binder heavy atoms within <= 4.5 A of the 3 terminal `GAL` chains
    - `n_gal_contacted`: count (0..3) of terminal `GAL` chains contacted <= 4.5 A
    - `gal_hbonds_35`: polar `(binder N/O, GAL N/O)` atom pairs <= 3.5 A
    - `outer_branch_contacts_45`: binder heavy atoms within <= 4.5 A of outer `NAG + GAL` (6 chains)
    - `stem_contacts_45`: binder heavy atoms within <= 4.5 A of proximal stem `NAG1/NAG2/FUC` (3 chains)
    - `branch_to_stem_ratio`: `outer_branch_contacts_45 / max(stem_contacts_45, 1)`
    """
    atoms = w3.parse_mmcif_heavy_atoms(atoms_or_cif) if isinstance(atoms_or_cif, (str, Path)) else list(atoms_or_cif)
    roles = identify_a3g3f_sugar_roles(atoms, asn_res_id=asn_res_id, strict=False)
    b_atoms = [a for a in atoms if str(a["chain"]).strip() == "B" and str(a.get("group", "ATOM")) == "ATOM"]
    if not b_atoms:
        return {
            "gal_contacts_45": 0,
            "n_gal_contacted": 0,
            "gal_hbonds_35": 0,
            "outer_branch_contacts_45": 0,
            "stem_contacts_45": 0,
            "branch_to_stem_ratio": 0.0,
        }

    b_xyz = np.array([a["xyz"] for a in b_atoms], dtype=np.float64)
    b_pol = np.array(
        [a["xyz"] for a in b_atoms if str(a.get("elem", "")).strip().upper() in ("N", "O")],
        dtype=np.float64,
    )

    def _binder_atoms_within(ch_set: set[str], cutoff: float = 4.5) -> int:
        sub = [a for a in atoms if str(a["chain"]).strip() in ch_set]
        if not sub:
            return 0
        s_xyz = np.array([a["xyz"] for a in sub], dtype=np.float64)
        dm = np.linalg.norm(b_xyz[:, None, :] - s_xyz[None, :, :], axis=-1)
        return int((dm.min(axis=1) <= cutoff).sum())

    gal_set = set(roles["gal_chains"])
    outer_set = gal_set | set(roles["outer_nag_chains"])
    stem_set = set(roles["stem_chains"])

    gal_c45 = _binder_atoms_within(gal_set, cutoff=4.5)
    outer_c45 = _binder_atoms_within(outer_set, cutoff=4.5)
    stem_c45 = _binder_atoms_within(stem_set, cutoff=4.5)

    n_gal_contacted = 0
    for gch in roles["gal_chains"]:
        if _binder_atoms_within({gch}, cutoff=4.5) > 0:
            n_gal_contacted += 1

    gal_hb35 = 0
    if len(b_pol) > 0 and gal_set:
        g_pol = np.array(
            [
                a["xyz"]
                for a in atoms
                if str(a["chain"]).strip() in gal_set and str(a.get("elem", "")).strip().upper() in ("N", "O")
            ],
            dtype=np.float64,
        )
        if len(g_pol) > 0:
            dm_hb = np.linalg.norm(b_pol[:, None, :] - g_pol[None, :, :], axis=-1)
            gal_hb35 = int((dm_hb <= 3.5).sum())

    ratio = round(float(outer_c45) / float(max(stem_c45, 1)), 3) if outer_c45 > 0 else 0.0
    return {
        "gal_contacts_45": gal_c45,
        "n_gal_contacted": n_gal_contacted,
        "gal_hbonds_35": gal_hb35,
        "outer_branch_contacts_45": outer_c45,
        "stem_contacts_45": stem_c45,
        "branch_to_stem_ratio": ratio,
    }


def score_arm2_a3g3f_complex(
    sum_json: Path,
    conf_json: Path,
    cif_path: Path,
    *,
    design_s4_pdb: Path | None = None,
    bare: bool = False,
    glycoform: str = "A3G3F",
) -> dict[str, Any]:
    """Score a Wave 5 `215-aa arm2` complex (`A3G3F`, `A1G0F`, or `bare`) with branch-resolved diagnostics on `A3G3F`."""
    sc = w4.score_arm2_complex_w4(
        sum_json, conf_json, cif_path, design_s4_pdb=design_s4_pdb, bare=bare, glycoform=glycoform
    )
    if bare:
        return sc
    gf = str(glycoform or "A3G3F").upper()
    if gf == "A3G3F":
        sc["arm2_a3g3f_ipTM"] = sc["arm2_glyco_ipTM"]
        sc.update(compute_branch_resolved_contacts(cif_path, asn_res_id=ARM2_N624_POS))
    elif gf == "A1G0F":
        sc["arm2_a1g0f_ipTM"] = sc["arm2_glyco_ipTM"]
    return sc


def cmd_wave5_score_arm2(args: argparse.Namespace) -> int:
    """Score a directory of Wave 5 `215-aa arm2` AF3 outputs (`A3G3F`, `A1G0F`, or `--bare`)."""
    des_rows = gb.read_tsv(Path(args.designs_tsv))
    af3_dir = Path(args.af3_dir)
    bare = bool(args.bare)
    suffix = str(args.id_suffix or "")
    gf_override = str(args.glycoform or "").strip().upper()

    out_rows: list[dict[str, Any]] = []
    for r in des_rows:
        did = str(r["design_id"])
        lookup_id = f"{did}{suffix}" if suffix else did
        gf = gf_override or str(r.get("target_glycoform") or "A3G3F").upper()
        res = gb.resolve_af3_run_files(af3_dir, lookup_id, bare=bare)
        if res is None:
            LOG.warning("wave5_score_arm2 missing AF3 output for %s (lookup=%s, bare=%s)", did, lookup_id, bare)
            continue
        ds_p = Path(r["design_struct"]) if r.get("design_struct") else None
        sc = score_arm2_a3g3f_complex(res[0], res[1], res[2], design_s4_pdb=ds_p, bare=bare, glycoform=gf)
        row = dict(r)
        row.update(sc)
        if bare:
            row["bare_struct"] = str(res[2])
        elif gf == "A1G0F":
            row["a1g0f_struct"] = str(res[2])
        else:
            row["holo_struct"] = str(res[2])
        out_rows.append(row)

    gb.write_tsv(Path(args.out_tsv), out_rows)
    LOG.info("wave5_score_arm2 wrote %d rows to %s (bare=%s, gf=%s)", len(out_rows), args.out_tsv, bare, gf_override or "row")
    return 0


# ---------------- 5. Stage 3: CPU-Only ReGlyco Negative Screen (Top 16) ----------------
def select_top_for_reglyco(
    o1_rows: Sequence[Mapping[str, Any]],
    *,
    top_k: int = 16,
    max_per_bb: int = 3,
) -> list[dict[str, Any]]:
    """Select Top `top_k` (default 16, `max_per_bb=3`) for CPU `ReGlyco` profiling per Platinum §3.

    Prefers `ctld == 0`, `glycan_contacts_45 >= 8`, `glycan_hbonds_35 >= 2`, `sushi4_rim_residues >= 4`,
    `glyco_ring_pucker_ok == 1`, then highest `arm2_a3g3f_ipTM` (does NOT exclude stem-binding designs).
    """
    def _rank_key(r: Mapping[str, Any]) -> tuple[int, int, int, float, int, str]:
        ctld = w4._as_int_opt(r.get("arm2_ctld_contacts"))
        ctld0 = int(ctld == 0) if ctld is not None else 0
        c45 = w4._as_int_opt(r.get("glycan_contacts_45")) or 0
        hb = w4._as_int_opt(r.get("glycan_hbonds_35")) or 0
        rim = w4._as_int_opt(r.get("sushi4_rim_residues")) or 0
        puck = w4._as_int_opt(r.get("glyco_ring_pucker_ok")) or 0
        full_o1_ok = int(ctld0 and c45 >= 8 and hb >= 2 and rim >= 4 and puck == 1)
        g_ip = w4._as_float_opt(r.get("arm2_a3g3f_ipTM"))
        if g_ip is None:
            g_ip = w4._as_float_opt(r.get("arm2_glyco_ipTM")) or 0.0
        return (full_o1_ok, ctld0, int(c45 >= 8), g_ip, c45, str(r.get("design_id", "")))

    ordered = sorted([dict(r) for r in o1_rows], key=_rank_key, reverse=True)
    chosen: list[dict[str, Any]] = []
    bb_counts: dict[str, int] = {}
    for row in ordered:
        if len(chosen) >= int(top_k):
            break
        bb = str(row.get("source_backbone") or row["design_id"])
        if bb_counts.get(bb, 0) >= int(max_per_bb):
            continue
        bb_counts[bb] = bb_counts.get(bb, 0) + 1
        chosen.append(row)
    return chosen


def cmd_wave5_prep_reglyco(args: argparse.Namespace) -> int:
    """Select Top 16 (`max_per_bb=3`) and write glycan-stripped `+435`-offset `arm2` PDBs for CPU `ReGlyco`."""
    o1_rows = gb.read_tsv(Path(args.o1_tsv))
    chosen = select_top_for_reglyco(o1_rows, top_k=int(args.top_k), max_per_bb=int(args.max_per_bb))
    gb.write_tsv(Path(args.out_tsv), chosen)
    n_pdbs = w4._write_arm2_reglyco_pdbs_w4(chosen, Path(args.o1_dir), Path(args.reglyco_pdbs_dir))
    LOG.info("wave5_prep_reglyco selected %d designs (wrote %d glycan-stripped arm2 PDBs)", len(chosen), n_pdbs)
    return 0


def parse_reglyco_summary(rg_tsv: Path) -> dict[str, dict[str, Any]]:
    """Aggregate per-complex CPU `ReGlyco` profiles across all 6 cached glycans."""
    if not rg_tsv.exists():
        return {}
    by_c: dict[str, list[dict[str, str]]] = {}
    for r in gb.read_tsv(rg_tsv):
        by_c.setdefault(r["complex"], []).append(r)
    out: dict[str, dict[str, Any]] = {}
    for cid, grp in by_c.items():
        scores = [float(x.get("score") or 0.0) for x in grp]
        f17s = [float(x.get("v2_frac17") or 0.0) for x in grp]
        mmds = [float(x.get("v2_median_mind") or 0.0) for x in grp]
        prof = ";".join(
            f"{x.get('glycan', '?')}={float(x.get('score') or 0.0):.3f}/{float(x.get('v2_frac17') or 0.0):.3f}"
            for x in sorted(grp, key=lambda y: str(y.get("glycan", "")))
        )
        out[cid] = {
            "reglyco_n_glycans": len(grp),
            "reglyco_max_block": max(scores) if scores else float("nan"),
            "reglyco_min_block": min(scores) if scores else float("nan"),
            "reglyco_max_frac17": max(f17s) if f17s else float("nan"),
            "reglyco_median_mind": min(mmds) if mmds else float("nan"),
            "reglyco_profile": prof,
        }
    return out


# ---------------- 6. Stage 4: Light Top-<=6 Finalist Confirmation ----------------
def select_wave5_finalists(
    pool_rows: Sequence[Mapping[str, Any]],
    rg_map: Mapping[str, Mapping[str, Any]],
    *,
    top_k: int = 6,
    max_per_bb: int = 2,
) -> list[dict[str, Any]]:
    """Strictly select Top `<= 6` (`max_per_bb=2`) ReGlyco-clean Wave 5 finalists for light `bare` + `A1G0F` + `tmol` check."""
    capped_k = min(int(top_k), 6)

    def _rank(r: Mapping[str, Any]) -> tuple[int, int, int, float, int, str]:
        did = str(r["design_id"])
        ctld = w4._as_int_opt(r.get("arm2_ctld_contacts"))
        ctld0 = int(ctld == 0) if ctld is not None else 0
        c45 = w4._as_int_opt(r.get("glycan_contacts_45")) or 0
        g_ip = w4._as_float_opt(r.get("arm2_a3g3f_ipTM"))
        if g_ip is None:
            g_ip = w4._as_float_opt(r.get("arm2_glyco_ipTM")) or 0.0
        rg = rg_map.get(did)
        rg_clean = int(rg is not None and float(rg.get("reglyco_max_frac17", 1.0)) <= 0.30)
        return (ctld0, rg_clean, int(c45 >= 8), g_ip, c45, did)

    ordered = sorted([dict(r) for r in pool_rows], key=_rank, reverse=True)
    chosen: list[dict[str, Any]] = []
    bb_counts: dict[str, int] = {}
    for row in ordered:
        if len(chosen) >= capped_k:
            break
        bb = str(row.get("source_backbone") or row["design_id"])
        if bb_counts.get(bb, 0) >= int(max_per_bb):
            continue
        bb_counts[bb] = bb_counts.get(bb, 0) + 1
        did = str(row["design_id"])
        # Strictly guarantee target_glycoform="A3G3F" so mc2_tmol_relax_score uses expected_n_sugars=12, cache_key="A3G3F"!
        row["target_glycoform"] = WAVE5_CACHE_KEY
        if did in rg_map:
            row.update(rg_map[did])
        chosen.append(row)
    return chosen


def cmd_wave5_prep_finalists(args: argparse.Namespace) -> int:
    """Select Top `<= 6` finalists (`max_per_bb=2`) and prep ONLY `arm2_bare` + `arm2_A1G0F` AF3 JSONs (`<= 12` total)."""
    run = Path(args.run)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arm2_seq = w4._read_arm2_seq(run)
    msa_json = Path(args.msa_json)
    msa_opt = msa_json if msa_json.exists() else None

    pool_tsv = Path(args.reglyco_selected_tsv) if args.reglyco_selected_tsv and Path(args.reglyco_selected_tsv).exists() else Path(args.o1_tsv)
    pool_rows = gb.read_tsv(pool_tsv)
    rg_map = parse_reglyco_summary(Path(args.reglyco_scores_tsv)) if args.reglyco_scores_tsv else {}

    finalists = select_wave5_finalists(
        pool_rows, rg_map, top_k=int(args.top_k), max_per_bb=int(args.max_per_bb)
    )
    gb.write_tsv(out_dir / "final_candidates.tsv", finalists)

    bare_in = out_dir / "af3_bare_in"
    a1g0f_in = out_dir / "af3_a1g0f_in"
    bare_in.mkdir(parents=True, exist_ok=True)
    a1g0f_in.mkdir(parents=True, exist_ok=True)

    for r in finalists:
        did = str(r["design_id"]).lower()
        b_seq = str(r["sequence"]).strip().upper()
        jb = gb.build_af3_glyco_json(
            name=f"{did}_bare",
            target_seq=arm2_seq,
            target_n624_1based=ARM2_N624_POS,
            glycoform=None,
            binder_seq=b_seq,
            target_msa_json=msa_opt,
            seed=1,
        )
        (bare_in / f"{did}_bare.json").write_text(json.dumps(jb), encoding="utf-8")

        ja1 = gb.build_af3_glyco_json(
            name=f"{did}_a1g0f",
            target_seq=arm2_seq,
            target_n624_1based=ARM2_N624_POS,
            glycoform="A1G0F",
            binder_seq=b_seq,
            target_msa_json=msa_opt,
            seed=1,
        )
        (a1g0f_in / f"{did}_a1g0f.json").write_text(json.dumps(ja1), encoding="utf-8")

    LOG.info(
        "wave5_prep_finalists selected %d finalists (<=6 cap, cache_key=%s) -> %d bare + %d A1G0F AF3 JSONs",
        len(finalists), WAVE5_CACHE_KEY, len(finalists), len(finalists),
    )
    return 0


# ---------------- 7. Stage 5: Master Dry-Run Report ----------------
def cmd_wave5_report(args: argparse.Namespace) -> int:
    """Aggregate all Wave 5 O1 (`arm2+A3G3F`), CPU `ReGlyco` Top-16, and Top-<=6 light-check + `tmol`/`SC` -> `wave5_dryrun_master.tsv`."""
    w5 = Path(args.out_dir)
    o1_rows = gb.read_tsv(Path(args.o1_tsv))
    rg_sel_ids = {r["design_id"] for r in gb.read_tsv(w5 / "reglyco_selected.tsv")} if (w5 / "reglyco_selected.tsv").exists() else set()
    fin_ids = {r["design_id"] for r in gb.read_tsv(w5 / "final_candidates.tsv")} if (w5 / "final_candidates.tsv").exists() else set()
    rg_map = parse_reglyco_summary(w5 / "reglyco_out" / "scores.tsv")
    bare_map = {r["design_id"]: r for r in gb.read_tsv(Path(args.bare_tsv))} if args.bare_tsv and Path(args.bare_tsv).exists() else {}
    a1g0f_map = {r["design_id"]: r for r in gb.read_tsv(Path(args.a1g0f_tsv))} if args.a1g0f_tsv and Path(args.a1g0f_tsv).exists() else {}
    rel_map = {r["design_id"]: r for r in gb.read_tsv(Path(args.relax_tsv))} if args.relax_tsv and Path(args.relax_tsv).exists() else {}
    rel_dir = w5 / "tmol_relaxed"

    master: list[dict[str, Any]] = []
    for r1 in o1_rows:
        did = str(r1["design_id"])
        row: dict[str, Any] = dict(r1)
        row["in_reglyco_top16"] = int(did in rg_sel_ids)
        row["is_finalist"] = int(did in fin_ids)

        g_ip = w4._as_float_opt(r1.get("arm2_a3g3f_ipTM"))
        if g_ip is None:
            g_ip = w4._as_float_opt(r1.get("arm2_glyco_ipTM")) or 0.0
            row["arm2_a3g3f_ipTM"] = f"{g_ip:.4f}"
        g_ips = w4._as_float_opt(r1.get("glyco_ipSAE_total")) or 0.0
        g_c45 = w4._as_int_opt(r1.get("glycan_contacts_45")) or 0

        rg = rg_map.get(did)
        if rg:
            row["reglyco_n_glycans"] = rg["reglyco_n_glycans"]
            row["reglyco_max_block"] = f"{rg['reglyco_max_block']:.4f}"
            row["reglyco_min_block"] = f"{rg['reglyco_min_block']:.4f}"
            row["reglyco_max_frac17"] = f"{rg['reglyco_max_frac17']:.4f}"
            row["reglyco_median_mind"] = f"{rg['reglyco_median_mind']:.4f}"
            row["reglyco_pass"] = gb.evaluate_reglyco_glycan_binder(rg["reglyco_max_frac17"], g_c45, max_frac17=0.30, min_contacts=8)
            row["reglyco_profile"] = rg["reglyco_profile"]
        else:
            for k in ("reglyco_n_glycans", "reglyco_max_block", "reglyco_min_block", "reglyco_max_frac17", "reglyco_median_mind", "reglyco_pass", "reglyco_profile"):
                row[k] = ""

        rb = bare_map.get(did)
        if rb:
            b_ip = w4._as_float_opt(rb.get("arm2_bare_ipTM")) or 0.0
            b_ips = w4._as_float_opt(rb.get("arm2_bare_ipSAE")) or 0.0
            row["arm2_bare_ipTM"] = f"{b_ip:.4f}"
            row["delta_vs_bare"] = f"{(g_ip - b_ip):.4f}"
            row["arm2_bare_ipSAE"] = f"{b_ips:.4f}"
            row["delta_ipSAE_vs_bare"] = f"{(g_ips - b_ips):.4f}"
            row["bare_nc45"] = rb.get("bare_nc45", "")
        else:
            for k in ("arm2_bare_ipTM", "delta_vs_bare", "arm2_bare_ipSAE", "delta_ipSAE_vs_bare", "bare_nc45"):
                row[k] = ""

        ra1 = a1g0f_map.get(did)
        if ra1:
            a1_ip = w4._as_float_opt(ra1.get("arm2_a1g0f_ipTM"))
            if a1_ip is None:
                a1_ip = w4._as_float_opt(ra1.get("arm2_glyco_ipTM")) or 0.0
            row["arm2_a1g0f_ipTM"] = f"{a1_ip:.4f}"
            row["delta_vs_a1g0f"] = f"{(g_ip - a1_ip):.4f}"
        else:
            row["arm2_a1g0f_ipTM"] = ""
            row["delta_vs_a1g0f"] = ""

        rel = rel_map.get(did, {})
        for col in (
            "sc_python", "tmol_E_int_glyco", "tmol_E_int_bare", "delta_e_tmol",
            "biotite_dSASA", "tmol_E_per_dSASA_x100", "post_relax_stereo_ok",
        ):
            row[col] = rel.get(col, "")
        if rel.get("post_relax_stereo_ok") not in ("", None):
            row["glyco_stereo_ok"] = int(float(rel["post_relax_stereo_ok"]))

        row["post_relax_ring_pucker_ok"] = ""
        rel_cif = rel_dir / f"{did}_glyco_relaxed.cif"
        if rel_cif.exists():
            try:
                rel_atoms = w4._to_gb_atoms(w3.parse_mmcif_heavy_atoms(rel_cif))
                st_rel = gb.check_glycan_stereochemistry(
                    rel_atoms, asn_res_id=ARM2_N624_POS, expected_n_sugars=A3G3F_N_SUGARS
                )
                row["post_relax_ring_pucker_ok"] = w4.compute_glyco_ring_pucker_ok(st_rel)
            except Exception as exc:
                LOG.warning("wave5_report post-relax pucker check failed for %s: %s", did, exc)

        master.append(row)

    master.sort(
        key=lambda x: (
            int(x.get("is_finalist") or 0),
            w4._as_float_opt(x.get("delta_vs_bare")) if w4._as_float_opt(x.get("delta_vs_bare")) is not None else -9.0,
            w4._as_float_opt(x.get("arm2_a3g3f_ipTM")) or 0.0,
        ),
        reverse=True,
    )

    preferred_cols = [
        "campaign_id", "cycle", "arm", "sub_arm", "target_glycoform", "hotspot_mode",
        "source_backbone", "sequence_track", "design_id", "binder_len",
        "in_reglyco_top16", "is_finalist",
        "arm2_a3g3f_ipTM", "arm2_bare_ipTM", "delta_vs_bare",
        "arm2_a1g0f_ipTM", "delta_vs_a1g0f",
        "glyco_binder_vs_target_iptm", "glyco_binder_vs_glycan_iptm",
        "glyco_ipSAE_total", "glyco_ipSAE_glycan", "arm2_bare_ipSAE", "delta_ipSAE_vs_bare",
        "sushi4_aligned_core_rmsd",
        "glycan_contacts_45", "n_sugars_contacted", "glycan_hbonds_35", "ch_pi_contacts",
        "gal_contacts_45", "n_gal_contacted", "gal_hbonds_35",
        "outer_branch_contacts_45", "stem_contacts_45", "branch_to_stem_ratio",
        "unsat_buried_stem_polars", "glycan_delta_rasa",
        "sushi4_rim_residues", "sushi4_rim_atoms", "arm2_neck_contacts", "arm2_ctld_contacts", "intact_clash_ok",
        "reglyco_n_glycans", "reglyco_max_block", "reglyco_min_block", "reglyco_max_frac17",
        "reglyco_median_mind", "reglyco_pass", "reglyco_profile",
        "sc_python", "tmol_E_int_glyco", "tmol_E_int_bare", "delta_e_tmol",
        "biotite_dSASA", "tmol_E_per_dSASA_x100",
        "glyco_stereo_ok", "glyco_ring_pucker_ok", "post_relax_stereo_ok", "post_relax_ring_pucker_ok",
        "cys_cnt", "pro_cnt", "sequon_cnt", "mpnn_mode", "max_hydropatch",
        "rigid_neck_hv25", "rigid_ctld_hv25", "rigid_clash_ok", "sequence",
    ]
    extra = [k for row in master for k in row if k not in preferred_cols]
    all_cols = list(dict.fromkeys(preferred_cols + extra))
    gb.write_tsv(Path(args.out_tsv), master, all_cols)
    LOG.info("wave5_report wrote %d rows to %s (reglyco_top16=%d, finalists=%d)", len(master), args.out_tsv, len(rg_sel_ids), len(fin_ids))
    return 0


# ---------------- 8. CLI ----------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_tj = sub.add_parser("wave5_prep_target_json")
    p_tj.add_argument("--run", required=True)
    p_tj.add_argument("--out-json", required=True)
    p_tj.add_argument("--msa-json", default=p1.DEFAULT_MSA_JSON)
    p_tj.set_defaults(func=cmd_wave5_prep_target_json)

    p_r4 = sub.add_parser("wave5_prep_rfd4")
    p_r4.add_argument("--run", required=True)
    p_r4.add_argument("--out-dir", required=True)
    p_r4.add_argument("--arm2-a3g3f-cif", default="")
    p_r4.add_argument("--n-5a", type=int, default=6)
    p_r4.add_argument("--n-5b", type=int, default=6)
    p_r4.set_defaults(func=cmd_wave5_prep_rfd4)

    p_seq = sub.add_parser("wave5_seq_design")
    p_seq.add_argument("--run", required=True)
    p_seq.add_argument("--out-dir", required=True)
    p_seq.add_argument("--n-5a", type=int, default=6)
    p_seq.add_argument("--n-5b", type=int, default=6)
    p_seq.add_argument("--n-full-mpnn", type=int, default=2)
    p_seq.add_argument("--n-sol-mpnn", type=int, default=2)
    p_seq.add_argument("--msa-json", default=p1.DEFAULT_MSA_JSON)
    p_seq.set_defaults(func=cmd_wave5_seq_design)

    p_sc = sub.add_parser("wave5_score_arm2")
    p_sc.add_argument("--designs-tsv", required=True)
    p_sc.add_argument("--af3-dir", required=True)
    p_sc.add_argument("--bare", action="store_true")
    p_sc.add_argument("--id-suffix", default="")
    p_sc.add_argument("--glycoform", default="")
    p_sc.add_argument("--out-tsv", required=True)
    p_sc.set_defaults(func=cmd_wave5_score_arm2)

    p_rg = sub.add_parser("wave5_prep_reglyco")
    p_rg.add_argument("--o1-tsv", required=True)
    p_rg.add_argument("--o1-dir", required=True)
    p_rg.add_argument("--out-tsv", required=True)
    p_rg.add_argument("--reglyco-pdbs-dir", required=True)
    p_rg.add_argument("--top-k", type=int, default=16)
    p_rg.add_argument("--max-per-bb", type=int, default=3)
    p_rg.set_defaults(func=cmd_wave5_prep_reglyco)

    p_fin = sub.add_parser("wave5_prep_finalists")
    p_fin.add_argument("--run", required=True)
    p_fin.add_argument("--out-dir", required=True)
    p_fin.add_argument("--o1-tsv", required=True)
    p_fin.add_argument("--reglyco-selected-tsv", default="")
    p_fin.add_argument("--reglyco-scores-tsv", default="")
    p_fin.add_argument("--top-k", type=int, default=6)
    p_fin.add_argument("--max-per-bb", type=int, default=2)
    p_fin.add_argument("--msa-json", default=p1.DEFAULT_MSA_JSON)
    p_fin.set_defaults(func=cmd_wave5_prep_finalists)

    p_rep = sub.add_parser("wave5_report")
    p_rep.add_argument("--out-dir", required=True)
    p_rep.add_argument("--o1-tsv", required=True)
    p_rep.add_argument("--bare-tsv", default="")
    p_rep.add_argument("--a1g0f-tsv", default="")
    p_rep.add_argument("--relax-tsv", default="")
    p_rep.add_argument("--out-tsv", required=True)
    p_rep.set_defaults(func=cmd_wave5_report)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ [n624_glyco_wave5] %(message)s")
    logging.Formatter.converter = time.gmtime
    gb.seed_everything(args.seed)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
