#!/usr/bin/env python3
"""Streamlined 3-Stage Wave 6 Pipeline (N624 + A3G3F, af3_hall Co-Evolution + Post-af3_hall SolubleMPNN).

Architecture:
- Stage 0 (HT RFD4 on 86-aa Sushi4+neck + 12-sugar A3G3F, NO pre-MPNN):
  * Slice `arm2_a3g3f_model.cif` (`130..215` -> `1..86`, `N624` at pos `60`, `Sushi4` at `10..72`),
    verify `t0_audit` (`n_sugars=12`, `o1_leak_ok`, `asn_nd2_r1_c1_dist_a<=2.0`, `glyco_stereo_ok`),
    annotate `~2.5:1-3:1` glycan:Sushi4-rim hotspots (`23` full A3G3F : `8` Sushi4 rim).
  * Pure-geometry pocket filter on raw RFD4 backbones (`65-95 aa`):
    `glycan_contacts_45 >= 12`, `n_sugars_contacted >= 3`, `nonstem_man_gal_fuc_hit >= 1`,
    `glycan_delta_rasa >= 150 A^2`, `SS >= 45%`, Kabsch-grafted `arm2` `rigid_ctld_hv25 <= 2`,
    and `0` severe backbone clashes (`< 1.8 A`).
  * 1-pass holo AF3 fold-back check (`Sushi4+neck + A3G3F`, `384` bucket) on top `<= 12` geometric
    passers -> select top `2` distinct seeds straight into Stage 1.
  * Biological Abort Guard: if `< 2` distinct seeds pass, write `stage0_diagnostics.tsv`,
    `stage0_summary.json`, and `wave6_dryrun_summary.json`, touch `.done_stage0_abort`, and exit `0`.

- Stage 1 (`af3_hall` 3-arm co-evolution on the same `2` seeds, `2 x 45` steps/arm, `PY_AF3`):
  * Single shared persistent `AF3HotRunner` (`buckets=(256, 384, 512, 768, 1024, 1536, 2048)`),
    `ctld_clash_ref_cif=arm2_a3g3f_model.cif`, `ctld_pred_s4_range=[10, 72]`,
    `allow_init_forbidden=True`, `w_forbidden_aa=2.0`:
    - `1A_ctrl`: legacy `J`, static mask, `blosum`, `3-1`, every-step `-bare` (`lazy_bare_interval=1`)
    - `1B_carb`: custom `J`, dynamic mask/15 (`p_nonint=0.15`), `carb_blosum`, `2-1`, lazy `-bare` (`K=5`)
    - `1C_lmpnn`: custom `J`, dynamic mask/15 (`p_nonint=0.15`), `ligand_mpnn_biased` (`5`-step refresh),
      `4-1`, lazy `-bare` (`K=5`)
  * Resumable per-trajectory via `.done_traj_<arm>_<seed_id>` + `state.json`.

- Stage 2 (Post-`af3_hall` Non-Interface `SolubleMPNN` + Full `215-aa arm2` Re-Prediction):
  * Top `2` clean (`0 Cys / 0 Pro / 0 sequon`) checkpoints per arm (`<= 6` total).
  * Freeze evolved `A3G3F + Sushi4` interface (`<= 6.0 A`) via `n624_glyco_mc2` and redesign ONLY
    non-interface backbone with `SolubleMPNN` (`--omit_AA CP`, sequon-rescue fallback).
  * Re-predict BOTH direct and post-`SolubleMPNN` variants on full `215-aa arm2` (`A3G3F`, `bare`,
    `A1G0F`, `N523` decoy) + CPU `ReGlyco` (`6` cached glycans) + GPU `tmol`/`SC` (`--n-pos 189`).
  * Emit `wave6_dryrun_master.tsv`, `stage_summary.tsv`, and `wave6_dryrun_summary.json`.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import re
import shlex
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (THIS_DIR, HALL_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import n624_glyco_bench as gb  # noqa: E402
import n624_glyco_mc2 as mc2  # noqa: E402
import n624_glyco_phase1 as p1  # noqa: E402
import n624_glyco_wave3 as w3  # noqa: E402
import n624_glyco_wave4 as w4  # noqa: E402
import n624_glyco_wave5 as w5  # noqa: E402

LOG = logging.getLogger("n624_glyco_wave6")

# ---------------- Constants & Wave 6 Configuration ----------------
ARM2_N624_POS = w3.ARM2_N624_POS  # 189
ARM2_LEN = 215
ARM2_CTLD_HI = 129
S4NECK_START = 130
S4NECK_END = 215
S4NECK_OFFSET = S4NECK_START - 1  # 129
S4NECK_LEN = S4NECK_END - S4NECK_START + 1  # 86
S4NECK_N624_POS = ARM2_N624_POS - S4NECK_OFFSET  # 60
S4NECK_S4_RANGE: tuple[int, int] = (w3.ARM2_S4_LO - S4NECK_OFFSET, w3.ARM2_S4_HI - S4NECK_OFFSET)  # (10, 72)
S4NECK_RIM_RES: tuple[int, ...] = tuple(r - S4NECK_OFFSET for r in w3.ARM3A_RIM_RES)  # (34,35,58,59,62,63,64)
S4NECK_DOUBLE_RIM_RES: frozenset[int] = frozenset({187 - S4NECK_OFFSET})  # {58} -> 8 rim atoms (23/8=2.875)

A3G3F_N_SUGARS = len(gb.GLYCOFORM_TREES["A3G3F"])  # 12
WAVE6_BUCKETS: tuple[int, ...] = (256, 384, 512, 768, 1024, 1536, 2048)
MAN_GAL_FUC_CCDS: frozenset[str] = frozenset({"MAN", "GAL", "FUC"})

DEFAULT_TMP_ROOT = "<DATA_ROOT>/tmp"
DEFAULT_JAX_CACHE = "<DATA_ROOT>/tmp/jax_cache_af3"
DEFAULT_MSA_JSON = p1.DEFAULT_MSA_JSON
DEFAULT_MPNN_DIR = "<DATA_ROOT>/pd/tools/LigandMPNN"
DEFAULT_MPNN_PY = "<DATA_ROOT>/miniforge3/envs/mpnn/bin/python"
DEFAULT_LIG_MPNN_CKPT = "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_v_32_010_25.pt"

WAVE6_ARMS: tuple[dict[str, Any], ...] = (
    {
        "arm": "1A_ctrl",
        "mutation_method": "blosum",
        "mutation_rate": "3-1",
        "mask_refresh_interval": 0,
        "p_nonint": 0.0,
        "lazy_bare_interval": 1,
        "mpnn_refresh_interval": 5,
        "w_glycan_contacts": 0.0,
        "w_nonstem_sugars": 0.0,
        "w_ch_pi": 0.0,
        "w_binder_plddt": 0.0,
        "w_stereo_penalty": 0.0,
        "w_rg_penalty": 0.0,
        "w_excess_sushi4": 0.0,
        "w_forbidden_aa": 2.0,
    },
    {
        "arm": "1B_carb",
        "mutation_method": "carb_blosum",
        "mutation_rate": "2-1",
        "mask_refresh_interval": 15,
        "p_nonint": 0.15,
        "lazy_bare_interval": 5,
        "mpnn_refresh_interval": 5,
        "w_glycan_contacts": 0.25,
        "w_nonstem_sugars": 0.20,
        "w_ch_pi": 0.10,
        "w_binder_plddt": 0.15,
        "w_stereo_penalty": 0.0,
        "w_rg_penalty": 0.50,
        "w_excess_sushi4": 0.03,
        "w_forbidden_aa": 2.0,
    },
    {
        "arm": "1C_lmpnn",
        "mutation_method": "ligand_mpnn_biased",
        "mutation_rate": "4-1",
        "mask_refresh_interval": 15,
        "p_nonint": 0.15,
        "lazy_bare_interval": 5,
        "mpnn_refresh_interval": 5,
        "w_glycan_contacts": 0.25,
        "w_nonstem_sugars": 0.20,
        "w_ch_pi": 0.10,
        "w_binder_plddt": 0.15,
        "w_stereo_penalty": 0.0,
        "w_rg_penalty": 0.50,
        "w_excess_sushi4": 0.03,
        "w_forbidden_aa": 2.0,
    },
)


def _split_cif_row(line: str) -> list[str]:
    if "'" not in line and '"' not in line:
        return line.split()
    return shlex.split(line)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


# ---------------- Stage 0: Target Slicing, t0_audit & Hotspot CIF ----------------
def slice_arm2_cif_to_sushi4_neck(
    arm2_cif: Path,
    out_cif: Path,
    *,
    start_res: int = S4NECK_START,
    end_res: int = S4NECK_END,
) -> dict[str, Any]:
    """Slice 215-aa `arm2 + A3G3F` mmCIF to `Sushi4+neck` (`130..215` -> `1..86`) + all 12 `A3G3F` sugars.

    Re-indexes Chain A residue numbers by `-(start_res - 1)` across `_atom_site`, `_entity_poly_seq`,
    and `_struct_conn`, strips stale AF3 `_ma_*` / `_pdbx_poly_seq_scheme.` blocks for clean AtomWorks
    parsing, and returns target metadata (`target_len=86`, `n_pos=60`, `s4_range=[10, 72]`).
    """
    offset = int(start_res) - 1
    expected_len = int(end_res) - int(start_res) + 1
    raw_lines = Path(arm2_cif).read_text(encoding="utf-8", errors="replace").splitlines()

    blocks: list[list[str]] = []
    cur: list[str] = []
    for ln in raw_lines:
        if ln.strip() == "#":
            if cur:
                blocks.append(cur)
                cur = []
        else:
            cur.append(ln)
    if cur:
        blocks.append(cur)

    # Discover which entity_id corresponds to Chain A protein
    chain_a_eids: set[str] = set()
    chain_a_res: dict[int, str] = {}
    sugar_chains: set[str] = set()

    for blk in blocks:
        hdrs = [x.strip() for x in blk if x.strip().startswith("_")]
        if not hdrs or not hdrs[0].startswith("_atom_site."):
            continue
        cols = [h.split(".", 1)[1].split()[0] for h in hdrs if h.startswith("_atom_site.")]
        imap = {c: i for i, c in enumerate(cols)}
        for ln in blk:
            s = ln.strip()
            if not s.startswith(("ATOM", "HETATM")):
                continue
            toks = _split_cif_row(s)
            if len(toks) < len(cols):
                continue
            ch = toks[imap.get("auth_asym_id", imap.get("label_asym_id", 0))]
            rn_tok = toks[imap.get("auth_seq_id", imap.get("label_seq_id", 0))]
            comp = toks[imap.get("label_comp_id", imap.get("auth_comp_id", 0))].upper()
            if ch == "A" and rn_tok.lstrip("-").isdigit():
                rn = int(rn_tok)
                if "label_entity_id" in imap:
                    chain_a_eids.add(toks[imap["label_entity_id"]])
                if start_res <= rn <= end_res:
                    chain_a_res[rn] = comp
            elif comp in gb.SUGAR_CCDS or (ch not in ("A", "B") and s.startswith("HETATM")):
                sugar_chains.add(ch)

    if len(chain_a_res) != expected_len:
        raise ValueError(
            f"Expected {expected_len} Chain A residues in [{start_res},{end_res}] from {arm2_cif}, "
            f"found {len(chain_a_res)}"
        )
    s4neck_seq = "".join(w3.AA3_TO_1[chain_a_res[r]] for r in sorted(chain_a_res))
    n_pos_sliced = ARM2_N624_POS - offset
    if s4neck_seq[n_pos_sliced - 1] != "N":
        raise ValueError(f"Expected ASN at sliced pos {n_pos_sliced}, got {s4neck_seq[n_pos_sliced - 1]}")

    out_blocks: list[list[str]] = []
    for blk in blocks:
        hdrs = [x.strip() for x in blk if x.strip().startswith("_")]
        first_hdr = hdrs[0] if hdrs else ""

        if first_hdr.startswith("_ma_") or first_hdr.startswith("_pdbx_poly_seq_scheme."):
            continue

        if first_hdr.startswith("_entity_poly_seq."):
            cols = [h.split(".", 1)[1].split()[0] for h in hdrs if h.startswith("_entity_poly_seq.")]
            imap = {c: i for i, c in enumerate(cols)}
            new_blk = [ln for ln in blk if ln.strip() == "loop_" or ln.strip().startswith("_")]
            for ln in blk:
                s = ln.strip()
                if not s or s == "loop_" or s.startswith("_"):
                    continue
                toks = _split_cif_row(s)
                if len(toks) < len(cols):
                    continue
                eid = toks[imap["entity_id"]] if "entity_id" in imap else "1"
                num_s = toks[imap["num"]] if "num" in imap else ""
                if (eid in chain_a_eids or not chain_a_eids and eid == "1") and num_s.isdigit():
                    num_i = int(num_s)
                    if not (start_res <= num_i <= end_res):
                        continue
                    toks[imap["num"]] = str(num_i - offset)
                new_blk.append(" ".join(toks))
            out_blocks.append(new_blk)
            continue

        if first_hdr.startswith("_struct_conn."):
            cols = [h.split(".", 1)[1].split()[0] for h in hdrs if h.startswith("_struct_conn.")]
            imap = {c: i for i, c in enumerate(cols)}
            new_blk = [ln for ln in blk if ln.strip() == "loop_" or ln.strip().startswith("_")]
            for ln in blk:
                s = ln.strip()
                if not s or s == "loop_" or s.startswith("_"):
                    continue
                toks = _split_cif_row(s)
                if len(toks) < len(cols):
                    continue
                drop_row = False
                for pfx in ("ptnr1_", "ptnr2_"):
                    ch_col = f"{pfx}auth_asym_id" if f"{pfx}auth_asym_id" in imap else f"{pfx}label_asym_id"
                    if ch_col in imap and toks[imap[ch_col]] == "A":
                        for seq_col in (f"{pfx}auth_seq_id", f"{pfx}label_seq_id"):
                            if seq_col in imap and toks[imap[seq_col]].lstrip("-").isdigit():
                                rv = int(toks[imap[seq_col]])
                                if start_res <= rv <= end_res:
                                    toks[imap[seq_col]] = str(rv - offset)
                                else:
                                    drop_row = True
                if not drop_row:
                    new_blk.append(" ".join(toks))
            out_blocks.append(new_blk)
            continue

        if first_hdr.startswith("_atom_site."):
            cols = [h.split(".", 1)[1].split()[0] for h in hdrs if h.startswith("_atom_site.")]
            imap = {c: i for i, c in enumerate(cols)}
            new_blk = [ln for ln in blk if ln.strip() == "loop_" or ln.strip().startswith("_")]
            atom_id = 0
            for ln in blk:
                s = ln.strip()
                if not s.startswith(("ATOM", "HETATM")):
                    continue
                toks = _split_cif_row(s)
                if len(toks) < len(cols):
                    continue
                ch = toks[imap.get("auth_asym_id", imap.get("label_asym_id", 0))]
                rn_col = imap.get("auth_seq_id", imap.get("label_seq_id"))
                rn_tok = toks[rn_col] if rn_col is not None else "1"
                if ch == "A":
                    if not rn_tok.lstrip("-").isdigit():
                        continue
                    rn = int(rn_tok)
                    if not (start_res <= rn <= end_res):
                        continue
                    new_rn = str(rn - offset)
                    if "auth_seq_id" in imap:
                        toks[imap["auth_seq_id"]] = new_rn
                    if "label_seq_id" in imap:
                        toks[imap["label_seq_id"]] = new_rn
                atom_id += 1
                if "id" in imap:
                    toks[imap["id"]] = str(atom_id)
                new_blk.append(" ".join(toks))
            out_blocks.append(new_blk)
            continue

        out_blocks.append(blk)

    out_cif.parent.mkdir(parents=True, exist_ok=True)
    out_cif.write_text("\n#\n".join("\n".join(b) for b in out_blocks) + "\n#\n", encoding="utf-8")
    return {
        "out_cif": str(out_cif),
        "target_len": expected_len,
        "n_pos": n_pos_sliced,
        "s4_range": list(S4NECK_S4_RANGE),
        "n_sugars": len(sugar_chains),
        "sequence": s4neck_seq,
    }


def audit_a3g3f_target_cif(
    cif_path: Path,
    *,
    asn_res_id: int,
    max_asn_c1_dist_a: float = 2.0,
    require_strict_stereo: bool = False,
) -> dict[str, Any]:
    """Run Stage-0 `t0_audit` verifying 12 `A3G3F` sugars, zero O1 leak, ASN:ND2-C1<=2.0 A, and stereo."""
    atoms = w3.parse_mmcif_heavy_atoms(cif_path)
    roles = w5.identify_a3g3f_sugar_roles(atoms, asn_res_id=asn_res_id, strict=True)
    stereo = gb.check_glycan_stereochemistry(
        w4._to_gb_atoms(atoms), asn_res_id=asn_res_id, expected_n_sugars=A3G3F_N_SUGARS
    )
    dist = roles["asn_nd2_r1_c1_dist_a"]
    covalent_ok = bool(dist is not None and float(dist) <= max_asn_c1_dist_a)
    n_sugars_ok = bool(stereo["n_sugars_ok"])
    o1_leak_ok = bool(stereo["o1_leak_ok"])
    glyco_stereo_ok = int(stereo["glyco_stereo_ok"])
    audit_ok = bool(n_sugars_ok and o1_leak_ok and covalent_ok)
    if require_strict_stereo:
        audit_ok = audit_ok and bool(glyco_stereo_ok)
    return {
        "audit_ok": audit_ok,
        "asn_res_id": int(asn_res_id),
        "expected_n_sugars": A3G3F_N_SUGARS,
        "n_sugars": roles["n_sugars"],
        "n_sugars_ok": n_sugars_ok,
        "o1_leak_ok": o1_leak_ok,
        "asn_nd2_r1_c1_dist_a": dist,
        "covalent_asn_bond_ok": covalent_ok,
        "ring_pucker_ok": w4.compute_glyco_ring_pucker_ok(stereo),
        "glyco_stereo_ok": glyco_stereo_ok,
        "roles": roles,
    }


def select_wave6_sushi4_neck_hotspots(
    atoms_or_cif: Path | Sequence[Mapping[str, Any]],
    *,
    rim_res: Sequence[int] = S4NECK_RIM_RES,
    double_rim_res: frozenset[int] = S4NECK_DOUBLE_RIM_RES,
    asn_res_id: int = S4NECK_N624_POS,
) -> dict[str, Any]:
    """Select `~2.5:1-3:1` full-A3G3F (`23` atoms) : Sushi4-rim (`8` atoms) hotspots on `Sushi4+neck`."""
    hs = w5.select_full_a3g3f_hotspots(
        atoms_or_cif, mode="a3g3f_3to1", rim_res=rim_res, asn_res_id=asn_res_id
    )
    atoms = (
        w3.parse_mmcif_heavy_atoms(atoms_or_cif)
        if isinstance(atoms_or_cif, (str, Path))
        else list(atoms_or_cif)
    )
    hot_rim: list[tuple[str, int, str]] = []
    for rid in rim_res:
        sub = [a for a in atoms if str(a["chain"]).strip() == "A" and int(a["resnum"]) == int(rid)]
        if not sub:
            continue
        k_res = 2 if int(rid) in double_rim_res else 1
        ca_atoms = [a for a in sub if str(a["atom"]).strip() == "CA"]
        ca_xyz = (
            np.asarray(ca_atoms[0]["xyz"], dtype=np.float64)
            if ca_atoms
            else np.asarray(sub[0]["xyz"], dtype=np.float64)
        )
        sc = [a for a in sub if str(a["atom"]).strip() not in w3.BACKBONE_ATOMS]
        if sc:
            sc_sorted = sorted(
                sc,
                key=lambda a: (
                    -float(np.linalg.norm(np.asarray(a["xyz"], dtype=np.float64) - ca_xyz)),
                    str(a["atom"]),
                ),
            )
            for a in sc_sorted[:k_res]:
                hot_rim.append(("A", int(rid), str(a["atom"]).strip()))
        elif ca_atoms:
            hot_rim.append(("A", int(rid), "CA"))

    n_sugar = len(hs["hot_sugar"])
    n_rim = len(hot_rim)
    hs["mode"] = "s4neck_a3g3f_2p8to1"
    hs["hot_rim"] = hot_rim
    hs["n_rim_atoms"] = n_rim
    hs["glycan_to_rim_ratio"] = round(n_sugar / max(n_rim, 1), 3)
    return hs


def build_wave6_rfd4_cif(
    in_cif: Path,
    out_cif: Path,
    *,
    seg_min: int = 65,
    seg_max: int = 95,
    rim_res: Sequence[int] = S4NECK_RIM_RES,
) -> dict[str, Any]:
    """Build AtomWorks-annotated RFD4 mmCIF on `86-aa Sushi4+neck + A3G3F` (`65-95 aa` binder)."""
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

    hs = select_wave6_sushi4_neck_hotspots(in_cif, rim_res=rim_res, asn_res_id=S4NECK_N624_POS)
    hot_set = set(hs["hot_sugar"]) | set(hs["hot_rim"])

    out_cif.parent.mkdir(parents=True, exist_ok=True)
    parsed = parse(str(in_cif), config=DISTILLATION)
    aa = as_atom_array_plus(parsed["assemblies"]["1"][0])
    aa = insert_expandable_segment(
        aa,
        seg_min=int(seg_min),
        seg_max=int(seg_max),
        new_chain=True,
        new_chain_id="B",
        new_chain_type=ChainType.POLYPEPTIDE_L,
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
    hs["seg_min"] = int(seg_min)
    hs["seg_max"] = int(seg_max)
    hs["out_cif"] = str(out_cif)
    return hs


def cmd_stage0_prep(args: argparse.Namespace) -> int:
    """Audit `arm2_a3g3f_model.cif`, slice `Sushi4+neck` (86 aa + 12 A3G3F), and build RFD4 CIF."""
    run = Path(args.run)
    out_dir = Path(args.out_dir)
    inputs_dir = out_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)

    arm2_cif = (
        Path(args.arm2_a3g3f_cif)
        if args.arm2_a3g3f_cif
        else (run / "targets" / "af3_out" / "arm2_a3g3f" / "arm2_a3g3f_model.cif")
    )
    if not arm2_cif.exists():
        raise FileNotFoundError(f"Missing arm2 A3G3F target CIF: {arm2_cif}")

    t0_arm2 = audit_a3g3f_target_cif(
        arm2_cif, asn_res_id=ARM2_N624_POS, require_strict_stereo=bool(args.require_strict_stereo)
    )
    if not t0_arm2["audit_ok"]:
        raise RuntimeError(f"Stage 0 arm2 t0_audit FAILED: {t0_arm2}")

    s4neck_cif = inputs_dir / "sushi4_neck_a3g3f.cif"
    slice_info = slice_arm2_cif_to_sushi4_neck(arm2_cif, s4neck_cif)
    s4neck_fa = inputs_dir / "sushi4_neck_565_650.fasta"
    s4neck_fa.write_text(f">sushi4_neck_565_650\n{slice_info['sequence']}\n", encoding="utf-8")

    t0_s4neck = audit_a3g3f_target_cif(
        s4neck_cif, asn_res_id=S4NECK_N624_POS, require_strict_stereo=bool(args.require_strict_stereo)
    )
    if not t0_s4neck["audit_ok"]:
        raise RuntimeError(f"Stage 0 Sushi4+neck t0_audit FAILED: {t0_s4neck}")

    rfd4_cif = inputs_dir / "sushi4_neck_a3g3f_rfd4.cif"
    hs = build_wave6_rfd4_cif(
        s4neck_cif, rfd4_cif, seg_min=int(args.seg_min), seg_max=int(args.seg_max)
    )

    manifest = {
        "target_slice": "Sushi4+neck",
        "arm2_range": [S4NECK_START, S4NECK_END],
        "target_len": S4NECK_LEN,
        "n624_pos_1based": S4NECK_N624_POS,
        "sushi4_range_1based": list(S4NECK_S4_RANGE),
        "arm2_cif": str(arm2_cif),
        "sushi4_neck_cif": str(s4neck_cif),
        "sushi4_neck_fasta": str(s4neck_fa),
        "rfd4_input_cif": str(rfd4_cif),
        "t0_audit_arm2": t0_arm2,
        "t0_audit_s4neck": t0_s4neck,
        "hotspots": {
            "mode": hs["mode"],
            "n_sugar_total": hs["n_sugar_total"],
            "n_rim_atoms": hs["n_rim_atoms"],
            "glycan_to_rim_ratio": hs["glycan_to_rim_ratio"],
            "n_hot_annotated": hs["n_hot_annotated"],
            "seg_min": int(args.seg_min),
            "seg_max": int(args.seg_max),
        },
    }
    _write_json(out_dir / "stage0_prep_manifest.json", manifest)
    LOG.info(
        "stage0_prep OK: Sushi4+neck=%d aa (N624=%d, S4=%s), sugars=%d, ratio=%.2f -> %s",
        S4NECK_LEN, S4NECK_N624_POS, list(S4NECK_S4_RANGE),
        hs["n_sugar_total"], hs["glycan_to_rim_ratio"], rfd4_cif,
    )
    return 0


# ---------------- Stage 0: Pure-Geometry Filter & 1-Pass Holo Fold-Back ----------------
def _dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    n1 = float(np.linalg.norm(b1))
    if n1 < 1e-8:
        return float("nan")
    b1 /= n1
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1, v), w))
    return float(math.degrees(math.atan2(y, x)))


def compute_binder_ss_frac(
    atoms: Sequence[Mapping[str, Any]],
    *,
    struct_path: Path | None = None,
    binder_chain: str = "B",
) -> float:
    """Compute secondary-structure (helix + strand) fraction on Chain B via Biotite or pure-NumPy fallback."""
    if struct_path is not None and Path(struct_path).exists():
        try:
            import biotite.structure as bs
            import biotite.structure.io as bsio

            arr = bsio.load_structure(str(struct_path))
            if isinstance(arr, bs.AtomArrayStack):
                arr = arr[0]
            sub = arr[(arr.chain_id == binder_chain) & (~arr.hetero) & (arr.element != "H")]
            if len(sub) > 0:
                sse = bs.annotate_sse(sub)
                if len(sse) > 0:
                    return float(sum(1 for x in sse if x in ("a", "b")) / len(sse))
        except Exception:
            pass

    by_res: dict[int, dict[str, np.ndarray]] = {}
    for a in atoms:
        if str(a["chain"]).strip() == binder_chain and str(a.get("group", "ATOM")) == "ATOM":
            by_res.setdefault(int(a["resnum"]), {})[str(a["atom"]).strip()] = np.asarray(
                a["xyz"], dtype=np.float64
            )
    rids = sorted(by_res.keys())
    n = len(rids)
    if n < 3:
        return 0.0

    ss_flags = [False] * n
    ca_pts = [by_res[r].get("CA") for r in rids]

    # Check Ramachandran (phi, psi) helix/strand regions when N, CA, C are present
    for i in range(n):
        cur = by_res[rids[i]]
        if i > 0 and i + 1 < n:
            prv, nxt = by_res[rids[i - 1]], by_res[rids[i + 1]]
            if (
                "C" in prv and "N" in cur and "CA" in cur and "C" in cur and "N" in nxt
            ):
                phi = _dihedral_deg(prv["C"], cur["N"], cur["CA"], cur["C"])
                psi = _dihedral_deg(cur["N"], cur["CA"], cur["C"], nxt["N"])
                if not (math.isnan(phi) or math.isnan(psi)):
                    in_helix = (-125.0 <= phi <= -25.0) and (-75.0 <= psi <= 15.0)
                    in_sheet = (-175.0 <= phi <= -65.0) and (85.0 <= psi <= 180.0 or psi <= -150.0)
                    if in_helix or in_sheet:
                        ss_flags[i] = True

    # Geometric CA i..i+3/i+4 helix & paired extended-strand backup
    if all(p is not None for p in ca_pts):
        ca_arr = np.asarray(ca_pts, dtype=np.float64)
        for i in range(n - 3):
            d13 = float(np.linalg.norm(ca_arr[i + 3] - ca_arr[i]))
            d14 = float(np.linalg.norm(ca_arr[i + 4] - ca_arr[i])) if i + 4 < n else 6.0
            if 4.3 <= d13 <= 6.2 and 5.2 <= d14 <= 7.2:
                for k in range(i, min(n, i + 4)):
                    ss_flags[k] = True
        for i in range(1, n - 1):
            d12 = float(np.linalg.norm(ca_arr[i + 1] - ca_arr[i - 1]))
            if 5.8 <= d12 <= 7.6:
                dists = np.linalg.norm(ca_arr - ca_arr[i], axis=1)
                dists[max(0, i - 3) : min(n, i + 4)] = 999.0
                if float(dists.min()) <= 5.8:
                    ss_flags[i] = True

    return float(sum(1 for f in ss_flags if f) / n)


def compute_rigid_arm2_clash_on_s4neck(
    s4neck_atoms: Sequence[Mapping[str, Any]],
    arm2_atoms: Sequence[Mapping[str, Any]],
    *,
    s4neck_s4_range: tuple[int, int] = S4NECK_S4_RANGE,
    arm2_s4_range: tuple[int, int] = (w3.ARM2_S4_LO, w3.ARM2_S4_HI),
    arm2_ctld_hi: int = ARM2_CTLD_HI,
) -> dict[str, int]:
    """Kabsch-align `Sushi4+neck` onto `215-aa arm2` and count rigid CTLD & neck clashes `< 2.5 A`."""
    a_prot = [a for a in s4neck_atoms if str(a["chain"]) == "A" and str(a.get("group", "ATOM")) == "ATOM"]
    b_hv = np.array(
        [a["xyz"] for a in s4neck_atoms if str(a["chain"]) == "B" and str(a.get("group", "ATOM")) == "ATOM"],
        dtype=np.float64,
    )
    if len(b_hv) == 0:
        return {"rigid_ctld_hv25": 999, "rigid_neck_hv25": 999, "rigid_clash_ok": 0}

    a_res_ids = {int(a["resnum"]) for a in a_prot}
    lo_m, hi_m = (arm2_s4_range if len(a_res_ids) >= ARM2_LEN else s4neck_s4_range)
    mob_ca = np.array(
        [
            a["xyz"]
            for a in sorted(
                [x for x in a_prot if lo_m <= int(x["resnum"]) <= hi_m and str(x["atom"]) == "CA"],
                key=lambda x: int(x["resnum"]),
            )
        ],
        dtype=np.float64,
    )
    arm2_a = [a for a in arm2_atoms if str(a["chain"]) == "A" and str(a.get("group", "ATOM")) == "ATOM"]
    tgt_ca = np.array(
        [
            a["xyz"]
            for a in sorted(
                [
                    x
                    for x in arm2_a
                    if arm2_s4_range[0] <= int(x["resnum"]) <= arm2_s4_range[1] and str(x["atom"]) == "CA"
                ],
                key=lambda x: int(x["resnum"]),
            )
        ],
        dtype=np.float64,
    )
    if len(mob_ca) < 3 or len(mob_ca) != len(tgt_ca):
        return {"rigid_ctld_hv25": 999, "rigid_neck_hv25": 999, "rigid_clash_ok": 0}

    rot, trans, _ = w3.kabsch_align(mob_ca, tgt_ca)
    b_aligned = b_hv @ rot + trans

    ctld_hv = np.array([a["xyz"] for a in arm2_a if int(a["resnum"]) <= arm2_ctld_hi], dtype=np.float64)
    neck_hv = np.array(
        [a["xyz"] for a in arm2_a if S4NECK_START <= int(a["resnum"]) <= (arm2_s4_range[0] - 1)],
        dtype=np.float64,
    )
    ctld_hv25 = w3._pair_clash_count(b_aligned, ctld_hv, cutoff=2.5)
    neck_hv25 = w3._pair_clash_count(b_aligned, neck_hv, cutoff=2.5)
    return {
        "rigid_ctld_hv25": ctld_hv25,
        "rigid_neck_hv25": neck_hv25,
        "rigid_clash_ok": int(ctld_hv25 <= 2),
    }


def _extract_binder_seq_from_atoms(atoms: Sequence[Mapping[str, Any]], binder_chain: str = "B") -> str:
    seen: dict[int, str] = {}
    for a in atoms:
        if str(a["chain"]).strip() == binder_chain and str(a.get("group", "ATOM")) == "ATOM":
            rn = int(a["resnum"])
            if rn not in seen and str(a["comp"]).strip().upper() in w3.AA3_TO_1:
                seen[rn] = w3.AA3_TO_1[str(a["comp"]).strip().upper()]
    return "".join(seen[k] for k in sorted(seen))


def _count_nonstem_sugar_contacts(
    atoms: Sequence[Mapping[str, Any]],
    *,
    asn_res_id: int,
    cutoff: float = 4.5,
    binder_chain: str = "B",
) -> tuple[int, int]:
    """Return `(nonstem_sugars_hit, nonstem_man_gal_fuc_hit)` for sugars contacted <= `cutoff` A."""
    roles = w5.identify_a3g3f_sugar_roles(atoms, asn_res_id=asn_res_id, strict=False)
    r1_r2 = {c for c in (roles.get("r1_chain"), roles.get("r2_chain")) if c is not None}
    b_xyz = np.array(
        [a["xyz"] for a in atoms if str(a["chain"]).strip() == binder_chain and str(a.get("group", "ATOM")) == "ATOM"],
        dtype=np.float64,
    )
    if len(b_xyz) == 0:
        return 0, 0
    by_ch: dict[str, list[Mapping[str, Any]]] = {}
    for a in atoms:
        ch = str(a["chain"]).strip()
        comp = str(a["comp"]).strip().upper()
        if comp in gb.SUGAR_CCDS or (ch not in ("A", "B") and str(a.get("group", "HETATM")) == "HETATM"):
            by_ch.setdefault(ch, []).append(a)

    nonstem_hit = 0
    mgf_hit = 0
    for ch, grp in by_ch.items():
        if ch in r1_r2:
            continue
        g_xyz = np.array([a["xyz"] for a in grp], dtype=np.float64)
        if float(np.linalg.norm(b_xyz[:, None, :] - g_xyz[None, :, :], axis=-1).min()) <= cutoff:
            nonstem_hit += 1
            if any(str(a["comp"]).strip().upper() in MAN_GAL_FUC_CCDS for a in grp):
                mgf_hit += 1
    return nonstem_hit, mgf_hit


def evaluate_stage0_geometry(
    cif_path: Path,
    arm2_atoms: Sequence[Mapping[str, Any]],
    *,
    asn_res_id: int = S4NECK_N624_POS,
    min_glycan_c45: int = 12,
    min_sugars: int = 3,
    min_nonstem_mgf: int = 1,
    min_delta_rasa: float = 150.0,
    min_ss_frac: float = 0.45,
    max_ctld_hv25: int = 2,
    severe_clash_cutoff: float = 1.8,
) -> dict[str, Any]:
    """Evaluate Wave 6 Stage-0 pure-geometry pocket filter on a raw RFD4 CIF."""
    atoms = w3.parse_mmcif_heavy_atoms(cif_path)
    b_seq = _extract_binder_seq_from_atoms(atoms, binder_chain="B")
    t_atoms = [a for a in atoms if str(a["chain"]) == "A" and str(a.get("group", "ATOM")) == "ATOM"]
    b_atoms = [a for a in atoms if str(a["chain"]) == "B" and str(a.get("group", "ATOM")) == "ATOM"]
    g_atoms = [
        a
        for a in atoms
        if str(a["comp"]).upper() in gb.SUGAR_CCDS
        or (str(a["chain"]) not in ("A", "B") and str(a.get("group", "HETATM")) == "HETATM")
    ]

    if not t_atoms or not b_atoms or not g_atoms:
        return {
            "cif_path": str(cif_path),
            "binder_seq": b_seq,
            "binder_len": len(b_seq),
            "geom_pass": 0,
            "reject_reason": "missing_chains",
        }

    gm = gb.compute_glycan_interface_metrics(
        w4._to_gb_atoms(t_atoms), w4._to_gb_atoms(g_atoms), w4._to_gb_atoms(b_atoms)
    )
    nonstem_hit, mgf_hit = _count_nonstem_sugar_contacts(atoms, asn_res_id=asn_res_id, cutoff=4.5)
    ss_frac = compute_binder_ss_frac(atoms, struct_path=cif_path, binder_chain="B")
    rc = compute_rigid_arm2_clash_on_s4neck(atoms, arm2_atoms)

    b_bb = np.array(
        [a["xyz"] for a in b_atoms if str(a["atom"]) in ("N", "CA", "C", "O")],
        dtype=np.float64,
    )
    other_hv = np.array([a["xyz"] for a in (t_atoms + g_atoms)], dtype=np.float64)
    severe_bb_clashes = (
        w3._pair_clash_count(b_bb, other_hv, cutoff=severe_clash_cutoff)
        if (len(b_bb) and len(other_hv))
        else 999
    )

    c45 = int(gm["glycan_contacts_45"])
    nsug = int(gm["n_sugars_contacted"])
    drasa = float(gm["glycan_delta_rasa"])
    ctld_hv25 = int(rc["rigid_ctld_hv25"])

    reasons: list[str] = []
    if c45 < min_glycan_c45:
        reasons.append(f"c45<{min_glycan_c45}")
    if nsug < min_sugars:
        reasons.append(f"n_sugars<{min_sugars}")
    if mgf_hit < min_nonstem_mgf:
        reasons.append(f"nonstem_mgf<{min_nonstem_mgf}")
    if drasa < min_delta_rasa:
        reasons.append(f"drasa<{min_delta_rasa:.0f}")
    if ss_frac < min_ss_frac:
        reasons.append(f"ss<{min_ss_frac:.2f}")
    if ctld_hv25 > max_ctld_hv25:
        reasons.append(f"ctld_hv25>{max_ctld_hv25}")
    if severe_bb_clashes > 0:
        reasons.append(f"bb_clash={severe_bb_clashes}")

    return {
        "cif_path": str(cif_path),
        "binder_seq": b_seq,
        "binder_len": len(b_seq),
        "cys_cnt": b_seq.count("C"),
        "pro_cnt": b_seq.count("P"),
        "sequon_cnt": len(gb.SEQUON_LOOKAHEAD_RE.findall(b_seq)),
        "glycan_contacts_45": c45,
        "n_sugars_contacted": nsug,
        "nonstem_sugars_hit": nonstem_hit,
        "nonstem_man_gal_fuc_hit": mgf_hit,
        "glycan_delta_rasa": round(drasa, 3),
        "glycan_hbonds_35": int(gm["glycan_hbonds_35"]),
        "ch_pi_contacts": int(gm["ch_pi_contacts"]),
        "sushi4_rim_residues": int(gm["sushi4_rim_residues"]),
        "ss_frac": round(ss_frac, 4),
        "rigid_ctld_hv25": ctld_hv25,
        "rigid_neck_hv25": int(rc["rigid_neck_hv25"]),
        "severe_bb_clashes": int(severe_bb_clashes),
        "geom_pass": int(len(reasons) == 0),
        "reject_reason": ";".join(reasons) if reasons else "PASS",
    }


def _write_stage0_abort(
    out_dir: Path,
    *,
    diag_rows: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
) -> None:
    if diag_rows:
        gb.write_tsv(out_dir / "stage0_diagnostics.tsv", diag_rows)
    else:
        gb.write_tsv(
            out_dir / "stage0_diagnostics.tsv",
            [],
            ["bb_id", "binder_len", "geom_pass", "foldback_pass", "reject_reason"],
        )
    _write_json(out_dir / "stage0_summary.json", summary)
    _write_json(
        out_dir / "wave6_dryrun_summary.json",
        {
            "status": "BIOLOGICAL_ABORT_STAGE0",
            "biological_abort": True,
            "go_nogo_decision": "NO-GO_STAGE0_ABORT",
            "stage0": summary,
        },
    )
    (out_dir / ".done_stage0_abort").write_text(
        time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n", encoding="utf-8"
    )


def cmd_stage0_filter(args: argparse.Namespace) -> int:
    """Apply Stage-0 pure-geometry pocket filter on raw RFD4 CIFs -> top `<= 12` fold-back candidates."""
    out_dir = Path(args.out_dir)
    run = Path(args.run)
    arm2_cif = (
        Path(args.arm2_a3g3f_cif)
        if args.arm2_a3g3f_cif
        else (run / "targets" / "af3_out" / "arm2_a3g3f" / "arm2_a3g3f_model.cif")
    )
    arm2_atoms = w3.parse_mmcif_heavy_atoms(arm2_cif)

    rfd4_samples_dir = (
        Path(args.rfd4_samples_dir)
        if args.rfd4_samples_dir
        else (out_dir / "rfd4" / "out" / "inference_samples")
    )
    raw_cifs = sorted(rfd4_samples_dir.rglob("*_generated.cif")) if rfd4_samples_dir.exists() else []
    if not raw_cifs and rfd4_samples_dir.exists():
        raw_cifs = sorted(rfd4_samples_dir.rglob("*.cif"))
    picked_cifs = mc2.dedup_rfd4_beam_cifs_by_rep(raw_cifs, quota=len(raw_cifs)) if raw_cifs else []

    diag_rows: list[dict[str, Any]] = []
    passers: list[dict[str, Any]] = []
    seen_seqs: set[str] = set()
    for idx, cif in enumerate(picked_cifs, 1):
        bb_id = f"w6_rfd4_bb{idx:03d}"
        res = evaluate_stage0_geometry(
            cif,
            arm2_atoms,
            min_glycan_c45=int(args.min_glycan_c45),
            min_sugars=int(args.min_sugars),
            min_nonstem_mgf=int(args.min_nonstem_mgf),
            min_delta_rasa=float(args.min_delta_rasa),
            min_ss_frac=float(args.min_ss_frac),
            max_ctld_hv25=int(args.max_ctld_hv25),
        )
        row = {"bb_id": bb_id, "rfd4_cif": str(cif), **res}
        diag_rows.append(row)
        b_seq = str(row.get("binder_seq") or "")
        if row["geom_pass"] == 1 and b_seq and b_seq not in seen_seqs:
            seen_seqs.add(b_seq)
            passers.append(row)

    passers.sort(
        key=lambda r: (
            int(r["glycan_contacts_45"]),
            int(r["nonstem_man_gal_fuc_hit"]),
            float(r["glycan_delta_rasa"]),
            -int(r["rigid_ctld_hv25"]),
        ),
        reverse=True,
    )
    top_foldback = passers[: int(args.max_foldback)]
    gb.write_tsv(out_dir / "stage0_geom_diagnostics.tsv", diag_rows)
    if top_foldback:
        gb.write_tsv(out_dir / "stage0_foldback_candidates.tsv", top_foldback)
    else:
        gb.write_tsv(
            out_dir / "stage0_foldback_candidates.tsv",
            [],
            ["bb_id", "rfd4_cif", "binder_seq", "binder_len", "glycan_contacts_45"],
        )

    if len(passers) < int(args.min_seeds):
        summary = {
            "status": "BIOLOGICAL_ABORT",
            "reason": f"geom_passers={len(passers)} < min_seeds={int(args.min_seeds)}",
            "n_rfd4_total": len(diag_rows),
            "n_geom_pass": len(passers),
            "n_foldback_candidates": len(top_foldback),
            "n_foldback_pass": 0,
            "n_seeds_selected": 0,
        }
        _write_stage0_abort(out_dir, diag_rows=diag_rows, summary=summary)
        LOG.warning("Stage 0 BIOLOGICAL ABORT (geom_passers=%d < %d)", len(passers), int(args.min_seeds))
        return 0

    LOG.info(
        "stage0_filter: %d/%d raw RFD4 BBs passed geometry -> %d queued for 1-pass holo fold-back",
        len(passers), len(diag_rows), len(top_foldback),
    )
    return 0


def _load_cached_foldback_prediction(
    fb_work: Path,
    bb_id: str,
    expected_binder_seq: str,
    glyco_spec: Mapping[str, Any],
) -> Any | None:
    """Reload an existing Stage-0 fold-back AF3 prediction if all 3 files exist and binder sequence matches."""
    from af3_hall import predictor as hall_pred
    from af3_hall import scoring as hall_scoring
    from af3_hall import structure as hall_struct

    sname = str(glyco_spec["name"])
    job_name = f"{bb_id}_fb_{sname}".lower()
    out_dir = fb_work / bb_id / sname
    try:
        cif_path, summary, conf = hall_pred._read_af3_outputs(out_dir, job_name)
    except FileNotFoundError:
        return None

    chain_specs = glyco_spec.get("chains") or []
    prot_chains = [c["id"] for c in chain_specs if c.get("type", "protein") == "protein"] or ["A"]
    mut_chains = [c["id"] for c in chain_specs if c.get("type", "protein") == "protein" and c.get("mutable")]
    fixed_chains = [c["id"] for c in chain_specs if c.get("type", "protein") == "protein" and not c.get("mutable")]
    binder_cid = mut_chains[0] if mut_chains else prot_chains[-1]
    other_prots = [c for c in prot_chains if c != binder_cid]
    target_cid = fixed_chains[0] if fixed_chains else (other_prots[0] if other_prots else binder_cid)
    glycan_cids = hall_pred.state_glycan_chain_ids(glyco_spec)

    cx = hall_struct.load_structure(
        cif_path,
        target_chain=target_cid,
        binder_chain=binder_cid,
        glycan_chain_ids=glycan_cids,
    )
    obs_seq = "".join(w3.AA3_TO_1.get(rn.upper(), "X") for rn in cx.binder.resnames)
    if obs_seq != expected_binder_seq.strip().upper():
        return None

    pae = np.asarray(conf["pae"], dtype=np.float64)
    token_chains = list(conf.get("token_chain_ids") or [])
    if not token_chains:
        for cid in prot_chains:
            if cid in cx.all_chains:
                token_chains.extend([cid] * cx.all_chains[cid].n_res)
        for cid in glycan_cids:
            if cid in cx.glycan_chains:
                token_chains.extend([cid] * len(cx.glycan_chains[cid].xyz))
    tok_coords = hall_struct.extract_token_coords(cx, token_chains, protein_chains=prot_chains)
    mut_idx = prot_chains.index(binder_cid) if binder_cid in prot_chains else 0
    iptm_val = hall_scoring.extract_binder_iptm(summary, chain_idx=mut_idx)
    return hall_pred.AF3Prediction(
        state_name=sname,
        cif_path=Path(cif_path),
        summary=summary,
        confidences=conf,
        complex_coords=cx,
        pae=pae,
        token_chain_ids=token_chains,
        token_coords=tok_coords,
        iptm_binder=iptm_val,
        wall_s=0.0,
    )


def _score_s4neck_foldback_pose(
    pred: Any,
    rfd4_cif: Path,
    ctld_ref: Any,
    state_spec: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute Stage-0 holo & monomer fold-back metrics without Biotite (pure Python + NumPy)."""
    from af3_hall import scoring, structure

    ctx = scoring.extract_state_context(
        state_spec,
        pred,
        ref_cx=None,
        core_positions=None,
        cfg={
            "target_n_pos": S4NECK_N624_POS,
            "ctld_pred_s4_range": list(S4NECK_S4_RANGE),
            "ctld_hv_cutoff": 2.5,
            "ctld_ca_cutoff": 3.8,
        },
        ctld_ref=ctld_ref,
    )
    rfd4_cx = structure.load_structure(rfd4_cif, target_chain="A", binder_chain="B")
    lo, hi = S4NECK_S4_RANGE
    p_t = pred.complex_coords.target
    r_t = rfd4_cx.target
    p_s4_ca = np.array(
        [
            pt
            for r_i, rid in enumerate(p_t.resids)
            if lo <= rid <= hi and (pt := p_t._atom_coord(r_i, "CA")) is not None
        ],
        dtype=np.float64,
    )
    r_s4_ca = np.array(
        [
            pt
            for r_i, rid in enumerate(r_t.resids)
            if lo <= rid <= hi and (pt := r_t._atom_coord(r_i, "CA")) is not None
        ],
        dtype=np.float64,
    )
    p_b_ca = pred.complex_coords.binder.ca_coords()
    r_b_ca = rfd4_cx.binder.ca_coords()
    foldback_rmsd = float("nan")
    if (
        len(p_s4_ca) == len(r_s4_ca)
        and len(p_s4_ca) >= 3
        and len(p_b_ca) == len(r_b_ca)
        and len(p_b_ca) >= 3
    ):
        rot, mc, tc = structure.kabsch_align(p_s4_ca, r_s4_ca)
        p_b_al = (p_b_ca - mc) @ rot + tc
        foldback_rmsd = float(np.sqrt(np.mean(np.sum((p_b_al - r_b_ca) ** 2, axis=1))))

    foldback_mono_rmsd = float("nan")
    if len(p_b_ca) == len(r_b_ca) and len(p_b_ca) >= 3:
        rot_m, mc_m, tc_m = structure.kabsch_align(p_b_ca, r_b_ca)
        p_b_mono_al = (p_b_ca - mc_m) @ rot_m + tc_m
        foldback_mono_rmsd = float(np.sqrt(np.mean(np.sum((p_b_mono_al - r_b_ca) ** 2, axis=1))))

    pred_atoms = w3.parse_mmcif_heavy_atoms(pred.cif_path)
    st_fb = gb.check_glycan_stereochemistry(
        w4._to_gb_atoms(pred_atoms),
        asn_res_id=S4NECK_N624_POS,
        expected_n_sugars=A3G3F_N_SUGARS,
    )
    foldback_ring_pucker_ok = w4.compute_glyco_ring_pucker_ok(st_fb)

    return {
        "foldback_ca_rmsd": round(foldback_rmsd, 4) if math.isfinite(foldback_rmsd) else 999.0,
        "foldback_mono_rmsd": round(foldback_mono_rmsd, 4) if math.isfinite(foldback_mono_rmsd) else 999.0,
        "foldback_binder_plddt": round(float(ctx["binder_plddt"]), 4),
        "foldback_iptm": round(float(ctx["iptm"]), 4),
        "foldback_ipsae_total": round(float(ctx["ipsae_min"]), 4),
        "foldback_glycan_contacts_45": int(ctx["glycan_contacts_45"]),
        "foldback_nonstem_sugars_hit": int(ctx["nonstem_sugars_hit"]),
        "foldback_glyco_stereo_ok": int(ctx["glyco_stereo_ok"]),
        "foldback_ring_pucker_ok": int(foldback_ring_pucker_ok),
        "foldback_ctld_hv25": int(ctx["ctld_hv25"]),
    }


def run_stage0_foldback(
    *,
    out_dir: Path,
    arm2_cif: Path,
    s4neck_fasta: Path,
    msa_json: Path | None,
    min_seeds: int = 2,
    n_seeds: int = 2,
    max_rmsd: float = 3.5,
    min_plddt: float = 0.65,
    min_glycan_c45: int = 8,
    max_ctld_hv25: int = 2,
    foldback_mode: str = "monomer",
    tmp_root: str = DEFAULT_TMP_ROOT,
    jax_cache_dir: str = DEFAULT_JAX_CACHE,
    runner: Any | None = None,
) -> dict[str, Any]:
    """Run 1-pass AF3 fold-back (`Sushi4+neck + A3G3F`, `384` bucket) and select top `<= n_seeds` seeds.

    `foldback_mode`:
      - `"monomer"` (Option A default): gates on binder monomer self-fold (`foldback_mono_rmsd <= max_rmsd`),
        `foldback_binder_plddt >= min_plddt`, and Cremer-Pople/O1-free/12-sugar `foldback_ring_pucker_ok == 1`
        (tolerating unrelaxed AF3 `ND2-C1` bond length and initial holo docking drift before Stage-1 AF3 hall).
      - `"holo"` (strict backward-compatible mode): additionally requires target-aligned `foldback_ca_rmsd`,
        `foldback_glycan_contacts_45 >= min_glycan_c45`, `foldback_ctld_hv25 <= max_ctld_hv25`, and strict stereo.
    """
    from af3_hall import config as hall_cfg
    from af3_hall import predictor as hall_pred
    from af3_hall import structure as hall_struct

    mode = str(foldback_mode).strip().lower()
    if mode not in ("monomer", "holo"):
        raise ValueError(f"Unsupported foldback_mode={foldback_mode!r}; expected 'monomer' or 'holo'")

    geom_rows = gb.read_tsv(out_dir / "stage0_geom_diagnostics.tsv")
    cand_rows = gb.read_tsv(out_dir / "stage0_foldback_candidates.tsv")
    if len(cand_rows) < min_seeds:
        summary = {
            "status": "BIOLOGICAL_ABORT",
            "foldback_mode": mode,
            "reason": f"foldback_candidates={len(cand_rows)} < min_seeds={min_seeds}",
            "n_rfd4_total": len(geom_rows),
            "n_geom_pass": sum(1 for r in geom_rows if str(r.get("geom_pass")) == "1"),
            "n_foldback_candidates": len(cand_rows),
            "n_foldback_pass": 0,
            "n_seeds_selected": 0,
        }
        if not (out_dir / ".done_stage0_abort").exists():
            _write_stage0_abort(out_dir, diag_rows=geom_rows, summary=summary)
        return summary

    s4neck_seq = "".join(
        ln.strip()
        for ln in s4neck_fasta.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.startswith(">")
    ).upper()
    msa_opt = str(msa_json) if (msa_json is not None and Path(msa_json).exists()) else None
    states = hall_cfg.build_glyco_delta_states(
        target_seq=s4neck_seq,
        anchor_res_1based=S4NECK_N624_POS,
        glycoform="A3G3F",
        target_msa_json=msa_opt,
        include_bare=False,
    )
    glyco_spec = states[0]

    pred_cfg = {
        "exclude_aa": "CP",
        "forbid_sequon": True,
        "allow_init_forbidden": True,
        "target_msa_json": msa_opt,
        "buckets": list(WAVE6_BUCKETS),
        "num_recycles": 3,
        "num_diffusion_samples": 1,
        "tmp_root": tmp_root,
        "jax_cache_dir": jax_cache_dir,
    }
    pred_client: Any | None = (
        hall_pred.AF3Predictor([glyco_spec], pred_cfg, runner=runner) if runner is not None else None
    )
    ctld_ref = hall_struct.load_ctld_clash_ref(arm2_cif, s4_range=[w3.ARM2_S4_LO, w3.ARM2_S4_HI])

    fb_work = out_dir / "stage0_foldback_af3"
    fb_by_bb: dict[str, dict[str, Any]] = {}
    fb_passers: list[dict[str, Any]] = []
    n_reused = 0

    for crow in cand_rows:
        bb_id = str(crow["bb_id"])
        b_seq = str(crow["binder_seq"]).strip().upper()
        rfd4_cif = Path(str(crow["rfd4_cif"]))
        pred = (
            _load_cached_foldback_prediction(fb_work, bb_id, b_seq, glyco_spec)
            if runner is None
            else None
        )
        if pred is not None:
            n_reused += 1
        else:
            if pred_client is None:
                pred_client = hall_pred.AF3Predictor([glyco_spec], pred_cfg, runner=None)
            pred = pred_client.predict_state(
                glyco_spec, {"B": b_seq}, seed=1, work_dir=fb_work / bb_id, tag=f"{bb_id}_fb"
            )
        fb = _score_s4neck_foldback_pose(pred, rfd4_cif, ctld_ref, glyco_spec)
        reasons: list[str] = []
        if mode == "monomer":
            if fb["foldback_mono_rmsd"] > max_rmsd:
                reasons.append(f"mono_rmsd>{max_rmsd:.1f}")
            if fb["foldback_binder_plddt"] < min_plddt:
                reasons.append(f"plddt<{min_plddt:.2f}")
            if fb["foldback_ring_pucker_ok"] != 1:
                reasons.append("fb_ring_pucker!=1")
        else:
            if fb["foldback_ca_rmsd"] > max_rmsd:
                reasons.append(f"rmsd>{max_rmsd:.1f}")
            if fb["foldback_binder_plddt"] < min_plddt:
                reasons.append(f"plddt<{min_plddt:.2f}")
            if fb["foldback_glycan_contacts_45"] < min_glycan_c45:
                reasons.append(f"fb_c45<{min_glycan_c45}")
            if fb["foldback_ctld_hv25"] > max_ctld_hv25:
                reasons.append(f"fb_ctld>{max_ctld_hv25}")
            if fb["foldback_glyco_stereo_ok"] != 1:
                reasons.append("fb_stereo!=1")

        fb_pass = int(len(reasons) == 0)
        rec = {
            **dict(crow),
            **fb,
            "foldback_pass": fb_pass,
            "foldback_holo_cif": str(pred.cif_path),
            "reject_reason": ";".join(reasons) if reasons else "PASS",
        }
        fb_by_bb[bb_id] = rec
        if fb_pass == 1:
            fb_passers.append(rec)

    # Merge fold-back results back into full Stage-0 diagnostic table
    full_diag: list[dict[str, Any]] = []
    for grow in geom_rows:
        bb_id = str(grow["bb_id"])
        if bb_id in fb_by_bb:
            full_diag.append(fb_by_bb[bb_id])
        else:
            full_diag.append({**dict(grow), "foldback_pass": 0, "foldback_holo_cif": ""})
    gb.write_tsv(out_dir / "stage0_diagnostics.tsv", full_diag)

    fb_passers.sort(
        key=lambda r: (
            float(r["foldback_iptm"]) + 0.5 * float(r["foldback_ipsae_total"]),
            -float(r["foldback_ca_rmsd"]),
            -float(r["foldback_mono_rmsd"]),
            float(r["foldback_binder_plddt"]),
        ),
        reverse=True,
    )
    selected: list[dict[str, Any]] = []
    seen_seqs: set[str] = set()
    for rec in fb_passers:
        seq = str(rec["binder_seq"]).strip().upper()
        if seq in seen_seqs:
            continue
        seen_seqs.add(seq)
        selected.append(
            {
                "seed_id": str(rec["bb_id"]),
                "design_id": str(rec["bb_id"]),
                "source_backbone": str(rec["bb_id"]),
                "target_glycoform": "A3G3F",
                "hotspot_mode": "S4NECK_A3G3F_2P8TO1",
                "binder_len": int(rec["binder_len"]),
                "sequence": seq,
                "cys_cnt": int(rec.get("cys_cnt", seq.count("C"))),
                "pro_cnt": int(rec.get("pro_cnt", seq.count("P"))),
                "sequon_cnt": int(rec.get("sequon_cnt", 0)),
                "rfd4_cif": str(rec["rfd4_cif"]),
                "holo_struct": str(rec["foldback_holo_cif"]),
                "foldback_ca_rmsd": rec["foldback_ca_rmsd"],
                "foldback_mono_rmsd": rec["foldback_mono_rmsd"],
                "foldback_binder_plddt": rec["foldback_binder_plddt"],
                "foldback_iptm": rec["foldback_iptm"],
                "foldback_ipsae_total": rec["foldback_ipsae_total"],
                "foldback_glycan_contacts_45": rec["foldback_glycan_contacts_45"],
                "foldback_ring_pucker_ok": rec["foldback_ring_pucker_ok"],
                "foldback_ctld_hv25": rec["foldback_ctld_hv25"],
            }
        )
        if len(selected) >= int(n_seeds):
            break

    n_geom_pass = sum(1 for r in geom_rows if str(r.get("geom_pass")) == "1")
    if len(selected) < int(min_seeds):
        summary = {
            "status": "BIOLOGICAL_ABORT",
            "foldback_mode": mode,
            "reason": f"foldback_pass_distinct={len(selected)} < min_seeds={int(min_seeds)}",
            "n_rfd4_total": len(geom_rows),
            "n_geom_pass": n_geom_pass,
            "n_foldback_candidates": len(cand_rows),
            "n_foldback_reused_cache": n_reused,
            "n_foldback_pass": len(fb_passers),
            "n_seeds_selected": len(selected),
            "selected_seed_ids": [s["seed_id"] for s in selected],
        }
        _write_stage0_abort(out_dir, diag_rows=full_diag, summary=summary)
        LOG.warning(
            "Stage 0 BIOLOGICAL ABORT after fold-back [mode=%s] (%d < %d distinct seeds)",
            mode, len(selected), int(min_seeds),
        )
        return summary

    # Clear any stale abort sentinel from an earlier stricter run before writing PASS outputs
    (out_dir / ".done_stage0_abort").unlink(missing_ok=True)
    gb.write_tsv(out_dir / "stage0_seeds.tsv", selected)
    summary = {
        "status": "OK",
        "foldback_mode": mode,
        "n_rfd4_total": len(geom_rows),
        "n_geom_pass": n_geom_pass,
        "n_foldback_candidates": len(cand_rows),
        "n_foldback_reused_cache": n_reused,
        "n_foldback_pass": len(fb_passers),
        "n_seeds_selected": len(selected),
        "selected_seed_ids": [s["seed_id"] for s in selected],
    }
    _write_json(out_dir / "stage0_summary.json", summary)
    LOG.info(
        "stage0_foldback [mode=%s, reused_cache=%d] PASSED: %d/%d fold-back passers -> selected top %d seeds %s",
        mode, n_reused, len(fb_passers), len(cand_rows), len(selected), summary["selected_seed_ids"],
    )
    return summary


def cmd_stage0_foldback(args: argparse.Namespace) -> int:
    """CLI entrypoint for Stage-0 1-pass AF3 fold-back check (`PY_AF3`)."""
    out_dir = Path(args.out_dir)
    run = Path(args.run)
    arm2_cif = (
        Path(args.arm2_a3g3f_cif)
        if args.arm2_a3g3f_cif
        else (run / "targets" / "af3_out" / "arm2_a3g3f" / "arm2_a3g3f_model.cif")
    )
    s4neck_fa = (
        Path(args.s4neck_fasta)
        if args.s4neck_fasta
        else (out_dir / "inputs" / "sushi4_neck_565_650.fasta")
    )
    msa_p = Path(args.msa_json) if args.msa_json else None
    run_stage0_foldback(
        out_dir=out_dir,
        arm2_cif=arm2_cif,
        s4neck_fasta=s4neck_fa,
        msa_json=msa_p,
        min_seeds=int(args.min_seeds),
        n_seeds=int(args.n_seeds),
        max_rmsd=float(args.max_rmsd),
        min_plddt=float(args.min_plddt),
        min_glycan_c45=int(args.min_glycan_c45),
        max_ctld_hv25=int(args.max_ctld_hv25),
        foldback_mode=str(args.foldback_mode),
        tmp_root=args.tmp_root,
        jax_cache_dir=args.jax_cache_dir,
    )
    return 0


# ---------------- Stage 1: Shared-HotRunner 3-Arm af3_hall Co-Evolution ----------------
def build_wave6_stage1_arm_configs(
    seed_row: Mapping[str, Any],
    *,
    stage1_dir: Path,
    s4neck_fasta: Path,
    arm2_cif: Path,
    msa_json: Path | None,
    steps: int = 45,
    base_seed: int = 0,
    tmp_root: str = DEFAULT_TMP_ROOT,
    jax_cache_dir: str = DEFAULT_JAX_CACHE,
    mpnn_dir: str = DEFAULT_MPNN_DIR,
    mpnn_python: str = DEFAULT_MPNN_PY,
    mpnn_checkpoint: str = DEFAULT_LIG_MPNN_CKPT,
) -> list[dict[str, Any]]:
    """Construct exact `af3_hall` config dicts for `(1A_ctrl, 1B_carb, 1C_lmpnn)` on one seed."""
    from af3_hall.config import load_config

    sid = str(seed_row["seed_id"]).strip()
    b_seq = str(seed_row["sequence"]).strip().upper()
    # Prefer the glycan-docked RFD4 complex as ref_cif so target-aligned RMSD_core
    # guides Stage-1 trajectories toward the designed glycan pocket rather than
    # pinning them to a drifted Stage-0 monomer fold-back pose; fallback to holo_struct.
    rfd4_raw = str(seed_row.get("rfd4_cif") or "").strip()
    holo_raw = str(seed_row.get("holo_struct") or "").strip()
    if rfd4_raw and Path(rfd4_raw).exists():
        ref_cif = rfd4_raw
    elif holo_raw and Path(holo_raw).exists():
        ref_cif = holo_raw
    else:
        ref_cif = None
    msa_opt = str(msa_json) if (msa_json is not None and Path(msa_json).exists()) else None

    cfgs: list[dict[str, Any]] = []
    for arm_idx, spec in enumerate(WAVE6_ARMS):
        arm_name = str(spec["arm"])
        job_id = f"{sid}_{arm_name}"
        traj_dir = stage1_dir / "trajectories" / arm_name / sid
        cfg = load_config(None)
        cfg.update(
            {
                "name": f"wave6_{job_id}",
                "job": job_id,
                "out_dir": str(traj_dir),
                "log_dir": str(traj_dir),
                "tmp_root": tmp_root,
                "jax_cache_dir": jax_cache_dir,
                "arm": arm_name,
                "hotspot_mode": str(seed_row.get("hotspot_mode") or "S4NECK_A3G3F_2P8TO1"),
                "source_backbone": str(seed_row.get("source_backbone") or sid),
                "target_fasta": str(s4neck_fasta),
                "target_chain": "A",
                "target_n_pos": S4NECK_N624_POS,
                "target_n624_1based": S4NECK_N624_POS,
                "glycoform": "A3G3F",
                "include_bare": True,
                "target_msa_json": msa_opt,
                "binder_seq": b_seq,
                "ref_cif": ref_cif,
                "ctld_clash_ref_cif": str(arm2_cif),
                "ctld_clash_weight": 0.05,
                "ctld_s4_ref_range": [w3.ARM2_S4_LO, w3.ARM2_S4_HI],
                "ctld_pred_s4_range": list(S4NECK_S4_RANGE),
                "ctld_hv_cutoff": 2.5,
                "ctld_ca_cutoff": 3.8,
                "backend": "in_memory",
                "num_recycles": 3,
                "num_diffusion_samples": 1,
                "flash_attention": "triton",
                "buckets": list(WAVE6_BUCKETS),
                "seed": int(base_seed) + arm_idx,
                "steps": int(steps),
                "proposals_per_step": 1,
                "T_init": 0.03,
                "half_life": max(10.0, float(steps) / 2.0),
                "temp_schedule": "exp",
                "margin": 0.0,
                "mutation_rate": str(spec["mutation_rate"]),
                "mutation_method": str(spec["mutation_method"]),
                "blosum_temp": 1.0,
                "wf_cap_frac": 0.12,
                "mpnn_dir": mpnn_dir,
                "mpnn_python": mpnn_python,
                "mpnn_checkpoint": mpnn_checkpoint,
                "mpnn_refresh_interval": int(spec["mpnn_refresh_interval"]),
                "mask_mode": "interface",
                "interface_dist": 6.0,
                "p_nonint": float(spec["p_nonint"]),
                "mask_refresh_interval": int(spec["mask_refresh_interval"]),
                "lazy_bare_interval": int(spec["lazy_bare_interval"]),
                "exclude_aa": "CP",
                "forbid_sequon": True,
                "allow_init_forbidden": True,
                "losses": "glyco_delta",
                "loss_weights": "1.0",
                "w1_ipsae_glyco": 1.0,
                "w2_delta_iptm": 1.0,
                "w3_delta_ipsae": 1.0,
                "w4_hbonds_glycan": 0.05,
                "w5_rmsd_core": 0.10,
                "w_glycan_contacts": float(spec["w_glycan_contacts"]),
                "w_nonstem_sugars": float(spec["w_nonstem_sugars"]),
                "w_ch_pi": float(spec["w_ch_pi"]),
                "w_binder_plddt": float(spec["w_binder_plddt"]),
                "w_stereo_penalty": float(spec["w_stereo_penalty"]),
                "w_rg_penalty": float(spec["w_rg_penalty"]),
                "w_excess_sushi4": float(spec["w_excess_sushi4"]),
                "sushi4_max_contacts": 14,
                "w_forbidden_aa": float(spec["w_forbidden_aa"]),
                "export_mc2_tsv": str(traj_dir / "mc2_candidates.tsv"),
            }
        )
        cfgs.append(cfg)
    return cfgs


def _select_clean_checkpoints_per_arm(
    traj_records: Sequence[Mapping[str, Any]],
    *,
    top_per_arm: int = 2,
) -> list[dict[str, Any]]:
    """Collect up to `top_per_arm` strictly clean (`0 C / 0 P / 0 sequon`) checkpoints per arm."""
    from af3_hall.proposals import cp_count, sequon_count

    by_arm: dict[str, list[dict[str, Any]]] = {}
    for trec in traj_records:
        arm = str(trec["arm"])
        sid = str(trec["seed_id"])
        rdir = Path(str(trec["run_dir"]))
        clean_cands: list[dict[str, Any]] = []

        # 1) Primary best_clean_summary.json + best_clean_glyco.cif
        bc_sum = rdir / "best_clean_summary.json"
        bc_cif = rdir / "best_clean_glyco.cif"
        if bc_sum.exists():
            bs = json.loads(bc_sum.read_text(encoding="utf-8"))
            seq = str(bs.get("best_sequence") or "").strip().upper()
            if seq and cp_count(seq) == 0 and sequon_count(seq) == 0:
                m = bs.get("best_metrics") or {}
                cif_p = Path(str((bs.get("best_cifs") or {}).get("glyco") or bc_cif))
                if cif_p.exists():
                    clean_cands.append(
                        {
                            "checkpoint_id": f"{sid}_{arm}",
                            "seed_id": sid,
                            "source_backbone": str(trec["source_backbone"]),
                            "arm": arm,
                            "sequence": seq,
                            "cys_cnt": 0,
                            "pro_cnt": 0,
                            "sequon_cnt": 0,
                            "stage1_J": float(bs.get("best_J", m.get("J", 0.0))),
                            "stage1_ipsae_min_glyco": float(m.get("ipsae_min_glyco", 0.0)),
                            "stage1_iptm_glyco": float(m.get("iptm_glyco", 0.0)),
                            "stage1_delta_iptm": float(m.get("delta_iptm", 0.0)),
                            "stage1_nonstem_sugars_hit": int(m.get("nonstem_sugars_hit", 0)),
                            "stage1_ch_pi_contacts": int(m.get("ch_pi_contacts", 0)),
                            "stage1_glycan_contacts_45": int(m.get("glycan_contacts_45", 0)),
                            "stage1_ctld_hv25": int(m.get("ctld_hv25", 0)),
                            "stage1_cif": str(cif_p),
                            "traj_dir": str(rdir),
                        }
                    )

        # 2) Fallback: clean candidates from mc2_candidates.tsv
        mc2_tsv = rdir / "mc2_candidates.tsv"
        if mc2_tsv.exists() and not clean_cands:
            for crow in gb.read_tsv(mc2_tsv):
                seq = str(crow.get("sequence") or "").strip().upper()
                ds = Path(str(crow.get("design_struct") or bc_cif))
                if seq and cp_count(seq) == 0 and sequon_count(seq) == 0 and ds.exists():
                    clean_cands.append(
                        {
                            "checkpoint_id": str(crow.get("design_id") or f"{sid}_{arm}"),
                            "seed_id": sid,
                            "source_backbone": str(trec["source_backbone"]),
                            "arm": arm,
                            "sequence": seq,
                            "cys_cnt": 0,
                            "pro_cnt": 0,
                            "sequon_cnt": 0,
                            "stage1_J": float(crow.get("best_J") or 0.0),
                            "stage1_ipsae_min_glyco": 0.0,
                            "stage1_iptm_glyco": 0.0,
                            "stage1_delta_iptm": 0.0,
                            "stage1_nonstem_sugars_hit": 0,
                            "stage1_ch_pi_contacts": 0,
                            "stage1_glycan_contacts_45": 0,
                            "stage1_ctld_hv25": int(crow.get("ctld_hv25") or 0),
                            "stage1_cif": str(ds),
                            "traj_dir": str(rdir),
                        }
                    )

        by_arm.setdefault(arm, []).extend(clean_cands)

    selected: list[dict[str, Any]] = []
    for spec in WAVE6_ARMS:
        arm = str(spec["arm"])
        pool = sorted(by_arm.get(arm, []), key=lambda x: float(x["stage1_J"]), reverse=True)
        seen_seq: set[str] = set()
        kept_arm: list[dict[str, Any]] = []
        for item in pool:
            if item["sequence"] in seen_seq:
                continue
            seen_seq.add(item["sequence"])
            kept_arm.append(item)
            if len(kept_arm) >= int(top_per_arm):
                break
        selected.extend(kept_arm)
    return selected


def run_stage1_evolve(
    *,
    out_dir: Path,
    arm2_cif: Path,
    s4neck_fasta: Path,
    msa_json: Path | None,
    steps: int = 45,
    top_per_arm: int = 2,
    base_seed: int = 0,
    tmp_root: str = DEFAULT_TMP_ROOT,
    jax_cache_dir: str = DEFAULT_JAX_CACHE,
    runner: Any | None = None,
) -> dict[str, Any]:
    """Run all Stage-1 trajectories (`2 seeds x 3 arms`) sharing ONE persistent `AF3HotRunner`."""
    from af3_hall import mcmc as hall_mcmc
    from af3_hall import predictor as hall_pred

    seeds_tsv = out_dir / "stage0_seeds.tsv"
    seed_rows = gb.read_tsv(seeds_tsv)
    if not seed_rows:
        raise FileNotFoundError(f"Missing or empty Stage-0 seeds TSV: {seeds_tsv}")

    stage1_dir = out_dir / "stage1"
    markers_dir = stage1_dir / "markers"
    markers_dir.mkdir(parents=True, exist_ok=True)

    all_cfgs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for s_idx, srow in enumerate(seed_rows):
        cfgs = build_wave6_stage1_arm_configs(
            srow,
            stage1_dir=stage1_dir,
            s4neck_fasta=s4neck_fasta,
            arm2_cif=arm2_cif,
            msa_json=msa_json,
            steps=steps,
            base_seed=int(base_seed) + s_idx * 10,
            tmp_root=tmp_root,
            jax_cache_dir=jax_cache_dir,
        )
        for c in cfgs:
            all_cfgs.append((srow, c))

    # Instantiate ONE shared AF3HotRunner only if at least one trajectory is incomplete
    shared_runner = runner
    need_run = any(
        not (
            (markers_dir / f".done_traj_{cfg['arm']}_{srow['seed_id']}").exists()
            and (Path(cfg["out_dir"]) / "best_summary.json").exists()
        )
        for srow, cfg in all_cfgs
    )
    if need_run and shared_runner is None:
        shared_runner = hall_pred.AF3HotRunner(
            jax_cache_dir=jax_cache_dir,
            num_recycles=3,
            num_diffusion_samples=1,
            flash_attention="triton",
            buckets=WAVE6_BUCKETS,
        )

    traj_records: list[dict[str, Any]] = []
    for srow, cfg in all_cfgs:
        sid = str(srow["seed_id"])
        arm = str(cfg["arm"])
        rdir = Path(cfg["out_dir"])
        marker = markers_dir / f".done_traj_{arm}_{sid}"
        t0 = time.time()
        if marker.exists() and (rdir / "best_summary.json").exists():
            LOG.info("Stage 1 SKIP %s_%s (%s exists)", arm, sid, marker.name)
            wall_s = 0.0
        else:
            hall_mcmc.run(cfg, runner=shared_runner)
            wall_s = time.time() - t0
            marker.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n", encoding="utf-8")

        bs = json.loads((rdir / "best_summary.json").read_text(encoding="utf-8"))
        bc_seq = bs.get("best_clean_sequence")
        bm = bs.get("best_clean_metrics") or bs.get("best_metrics") or {}
        traj_records.append(
            {
                "arm": arm,
                "seed_id": sid,
                "source_backbone": str(srow.get("source_backbone") or sid),
                "run_dir": str(rdir),
                "has_clean": int(bool(bc_seq)),
                "best_J": round(float(bs.get("best_clean_J") if bc_seq else bs.get("best_J", 0.0)), 4),
                "ipsae_min_glyco": round(float(bm.get("ipsae_min_glyco", 0.0)), 4),
                "delta_iptm": round(float(bm.get("delta_iptm", 0.0)), 4),
                "nonstem_sugars_hit": int(bm.get("nonstem_sugars_hit", 0)),
                "ch_pi_contacts": int(bm.get("ch_pi_contacts", 0)),
                "wall_s": round(wall_s, 2),
            }
        )

    candidates = _select_clean_checkpoints_per_arm(traj_records, top_per_arm=top_per_arm)
    if candidates:
        gb.write_tsv(stage1_dir / "stage1_candidates.tsv", candidates)
    else:
        gb.write_tsv(
            stage1_dir / "stage1_candidates.tsv",
            [],
            ["checkpoint_id", "seed_id", "source_backbone", "arm", "sequence", "cys_cnt", "pro_cnt", "sequon_cnt", "stage1_J", "stage1_cif"],
        )

    # Per-arm comparison summary
    arm_rows: list[dict[str, Any]] = []
    for spec in WAVE6_ARMS:
        arm = str(spec["arm"])
        sub = [t for t in traj_records if t["arm"] == arm]
        n = max(1, len(sub))
        arm_rows.append(
            {
                "arm": arm,
                "n_trajectories": len(sub),
                "n_clean": sum(int(t["has_clean"]) for t in sub),
                "mean_best_J": round(sum(float(t["best_J"]) for t in sub) / n, 4),
                "mean_ipsae_min_glyco": round(sum(float(t["ipsae_min_glyco"]) for t in sub) / n, 4),
                "mean_delta_iptm": round(sum(float(t["delta_iptm"]) for t in sub) / n, 4),
                "mean_nonstem_sugars_hit": round(sum(int(t["nonstem_sugars_hit"]) for t in sub) / n, 2),
                "mean_ch_pi_contacts": round(sum(int(t["ch_pi_contacts"]) for t in sub) / n, 2),
                "total_wall_s": round(sum(float(t["wall_s"]) for t in sub), 2),
            }
        )
    gb.write_tsv(stage1_dir / "stage1_arm_summary.tsv", arm_rows)
    return {
        "n_trajectories": len(traj_records),
        "n_candidates": len(candidates),
        "arms": arm_rows,
    }


def cmd_stage1_evolve(args: argparse.Namespace) -> int:
    """CLI entrypoint for Stage-1 shared-HotRunner 3-arm `af3_hall` evolution (`PY_AF3`)."""
    out_dir = Path(args.out_dir)
    run = Path(args.run)
    arm2_cif = (
        Path(args.arm2_a3g3f_cif)
        if args.arm2_a3g3f_cif
        else (run / "targets" / "af3_out" / "arm2_a3g3f" / "arm2_a3g3f_model.cif")
    )
    s4neck_fa = (
        Path(args.s4neck_fasta)
        if args.s4neck_fasta
        else (out_dir / "inputs" / "sushi4_neck_565_650.fasta")
    )
    msa_p = Path(args.msa_json) if args.msa_json else None
    res = run_stage1_evolve(
        out_dir=out_dir,
        arm2_cif=arm2_cif,
        s4neck_fasta=s4neck_fa,
        msa_json=msa_p,
        steps=int(args.steps),
        top_per_arm=int(args.top_per_arm),
        base_seed=int(args.seed),
        tmp_root=args.tmp_root,
        jax_cache_dir=args.jax_cache_dir,
    )
    LOG.info("stage1_evolve DONE: %s", res)
    return 0


# ---------------- Stage 2: Non-Interface SolubleMPNN & Full 215-aa arm2 Re-Prediction ----------------
def _write_s4neck_complex_pdb(
    cif_path: Path,
    out_pdb: Path,
    *,
    s4_crop_pdb: Path | None = None,
) -> tuple[str, int]:
    """Convert `Sushi4+neck + binder + A3G3F` mmCIF -> clean PDB (Chain A=target, B=binder, C..=HETATM sugars).

    Explicitly identifies Chain A as target and Chain B as binder (safe even if binder length == 86 aa),
    and optionally writes a 63-aa `Sushi4` (`10..72` slice) PDB for `sushi4_aligned_core_rmsd`.
    """
    atoms = w3.parse_mmcif_heavy_atoms(cif_path)
    by_chain: dict[str, list[dict[str, Any]]] = {}
    for a in atoms:
        by_chain.setdefault(str(a["chain"]).strip(), []).append(a)

    def _group_res(clist: Sequence[Mapping[str, Any]]) -> list[list[Mapping[str, Any]]]:
        rg: dict[int, list[Mapping[str, Any]]] = {}
        for a in clist:
            rg.setdefault(int(a["resnum"]), []).append(a)
        return [rg[k] for k in sorted(rg)]

    if "A" not in by_chain or "B" not in by_chain:
        raise ValueError(f"{cif_path}: expected chains A and B, found {sorted(by_chain)}")

    tgt_res = _group_res([a for a in by_chain["A"] if str(a.get("group", "ATOM")) == "ATOM"])
    bnd_res = _group_res([a for a in by_chain["B"] if str(a.get("group", "ATOM")) == "ATOM"])
    bnd_seq = "".join(w3.AA3_TO_1.get(grp[0]["comp"], "X") for grp in bnd_res)

    sugar_chains: list[list[list[Mapping[str, Any]]]] = []
    for ch in sorted(by_chain):
        if ch in ("A", "B"):
            continue
        grp = _group_res(by_chain[ch])
        if grp and any(str(a["comp"]).upper() in gb.SUGAR_CCDS for a in by_chain[ch]):
            sugar_chains.append(grp)

    def _emit_pdb(
        t_list: Sequence[Sequence[Mapping[str, Any]]],
        b_list: Sequence[Sequence[Mapping[str, Any]]],
    ) -> str:
        lines: list[str] = []
        serial = 0

        def _emit_ch(r_list: Sequence[Sequence[Mapping[str, Any]]], ch_id: str, is_het: bool) -> None:
            nonlocal serial
            rec = "HETATM" if is_het else "ATOM  "
            for r_idx, grp in enumerate(r_list, 1):
                for a in grp:
                    serial += 1
                    an = str(a["atom"]).strip()
                    afmt = f" {an:<3s}" if len(an) < 4 else an[:4]
                    rn = str(a["comp"]).strip()[:3]
                    el = (str(a["elem"]).strip() or an[0])[:2]
                    x, y, z = a["xyz"]
                    lines.append(
                        f"{rec}{serial % 100000:5d} {afmt} {rn:>3s} {ch_id}{r_idx:4d}    "
                        f"{float(x):8.3f}{float(y):8.3f}{float(z):8.3f}  1.00 30.00          {el:>2s}"
                    )

        _emit_ch(t_list, "A", False)
        _emit_ch(b_list, "B", False)
        for s_idx, s_res in enumerate(sugar_chains):
            _emit_ch(s_res, chr(ord("C") + s_idx), True)
        lines.append("END")
        return "\n".join(lines) + "\n"

    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text(_emit_pdb(tgt_res, bnd_res), encoding="utf-8")

    if s4_crop_pdb is not None:
        s4_crop_pdb.parent.mkdir(parents=True, exist_ok=True)
        if len(tgt_res) == S4NECK_LEN:
            t_sub = tgt_res[S4NECK_S4_RANGE[0] - 1 : S4NECK_S4_RANGE[1]]
        elif len(tgt_res) == ARM2_LEN:
            t_sub = tgt_res[w3.ARM2_S4_LO - 1 : w3.ARM2_S4_HI]
        else:
            t_sub = tgt_res
        s4_crop_pdb.write_text(_emit_pdb(t_sub, bnd_res), encoding="utf-8")

    return bnd_seq, len(bnd_res)


def _assert_clean_and_pocket_preserved(
    seq: str,
    direct_seq: str,
    pocket_1based: set[int],
    label: str,
) -> None:
    if seq.count("C") != 0 or seq.count("P") != 0 or gb.SEQUON_LOOKAHEAD_RE.search(seq):
        raise ValueError(f"{label} violates 0 Cys / 0 Pro / 0 sequon: {seq}")
    if len(seq) != len(direct_seq):
        raise ValueError(f"{label} length {len(seq)} != {len(direct_seq)}")
    for pos1 in sorted(pocket_1based):
        if seq[pos1 - 1] != direct_seq[pos1 - 1]:
            raise ValueError(
                f"{label} mutated frozen pocket residue {pos1}: {direct_seq[pos1 - 1]} -> {seq[pos1 - 1]}"
            )


def cmd_stage2_prep(args: argparse.Namespace) -> int:
    """Freeze `<= 6.0 A` evolved interface, run non-interface `SolubleMPNN`, and prep `215-aa arm2` AF3 JSONs."""
    run = Path(args.run)
    out_dir = Path(args.out_dir)
    s2_dir = out_dir / "stage2"
    s2_dir.mkdir(parents=True, exist_ok=True)

    arm2_seq = w4._read_arm2_seq(run)
    msa_json = Path(args.msa_json)
    msa_opt = msa_json if msa_json.exists() else None
    cands = gb.read_tsv(out_dir / "stage1" / "stage1_candidates.tsv")

    pdbs_dir = s2_dir / "pdbs"
    s4_dir = s2_dir / "s4_design_pdbs"
    mpnn_dir = s2_dir / "solmpnn"

    design_rows: list[dict[str, Any]] = []
    for crow in cands:
        cid = str(crow["checkpoint_id"])
        arm = str(crow["arm"])
        sid = str(crow["seed_id"])
        src_bb = str(crow.get("source_backbone") or sid)
        cif_path = Path(str(crow["stage1_cif"]))
        if not cif_path.exists():
            LOG.warning("stage2_prep skipping %s: missing %s", cid, cif_path)
            continue

        direct_seq = str(crow["sequence"]).strip().upper()
        if direct_seq.count("C") != 0 or direct_seq.count("P") != 0 or gb.SEQUON_LOOKAHEAD_RE.search(direct_seq):
            LOG.warning("stage2_prep skipping dirty checkpoint %s", cid)
            continue

        pdb_path = pdbs_dir / f"{cid}.pdb"
        s4_pdb_path = s4_dir / f"{cid}.pdb"
        _, bnd_len = _write_s4neck_complex_pdb(cif_path, pdb_path, s4_crop_pdb=s4_pdb_path)
        pocket = mc2.pocket_res_1based_from_pdb(pdb_path, cutoff=float(args.interface_dist))
        exterior = [i for i in range(1, bnd_len + 1) if i not in pocket]

        base_meta = {
            "campaign_id": "N624-G01",
            "cycle": "wave6_dryrun",
            "arm": arm,
            "seed_id": sid,
            "checkpoint_id": cid,
            "target_glycoform": "A3G3F",
            "source_backbone": src_bb,
            "binder_len": bnd_len,
            "n_pocket_frozen": len(pocket),
            "n_exterior_redesign": len(exterior),
            "design_struct": str(s4_pdb_path),
            "complex_pdb": str(pdb_path),
            "stage1_J": crow.get("stage1_J", ""),
            "stage1_ipsae_min_glyco": crow.get("stage1_ipsae_min_glyco", ""),
            "stage1_iptm_glyco": crow.get("stage1_iptm_glyco", ""),
            "stage1_delta_iptm": crow.get("stage1_delta_iptm", ""),
            "stage1_nonstem_sugars_hit": crow.get("stage1_nonstem_sugars_hit", ""),
            "stage1_ch_pi_contacts": crow.get("stage1_ch_pi_contacts", ""),
            "stage1_glycan_contacts_45": crow.get("stage1_glycan_contacts_45", ""),
            "stage1_ctld_hv25": crow.get("stage1_ctld_hv25", ""),
            "n_predicted_structures": 0,
        }

        # 1) Direct af3_hall variant
        design_rows.append(
            {
                **base_meta,
                "design_id": f"{cid}_direct",
                "sequence_track": "af3_hall",
                "variant_type": "direct",
                "sequence": direct_seq,
                "cys_cnt": 0,
                "pro_cnt": 0,
                "sequon_cnt": 0,
                "mpnn_mode": "direct_af3hall",
            }
        )

        # 2) Post-af3_hall non-interface SolubleMPNN variant (freeze <= 6.0 A interface)
        if exterior:
            pres_pdb = mpnn_dir / f"{cid}_pocket_preserved.pdb"
            mc2.prepare_pocket_preserved_pdb(
                pdb_path, pres_pdb, pocket_res_1based=pocket, new_seq=direct_seq
            )
            seen: set[str] = {direct_seq}
            sol_kept = mc2._run_mpnn_with_sequon_rescue(
                pres_pdb,
                exterior,
                mpnn_dir / cid,
                bnd_len=bnd_len,
                seen=seen,
                target_n=1,
                model_type="soluble_mpnn",
                checkpoint=mc2.SOL_MPNN_WT,
                fixed_res_1based=sorted(pocket),
                n_samples=32,
                temperature=0.15,
            )
            for idx_s, (sol_seq, v, _, mmode) in enumerate(sol_kept, 1):
                _assert_clean_and_pocket_preserved(sol_seq, direct_seq, pocket, f"{cid}_solmpnn{idx_s}")
                sol_did = f"{cid}_solmpnn" if idx_s == 1 else f"{cid}_solmpnn{idx_s}"
                design_rows.append(
                    {
                        **base_meta,
                        "design_id": sol_did,
                        "sequence_track": "hybrid_solmpnn",
                        "variant_type": "solmpnn",
                        "sequence": sol_seq,
                        "cys_cnt": int(v["cys_cnt"]),
                        "pro_cnt": int(v["pro_cnt"]),
                        "sequon_cnt": int(v["sequon_cnt"]),
                        "mpnn_mode": f"solmpnn_ext_{mmode}",
                    }
                )

    s2_cols = [
        "campaign_id", "cycle", "arm", "seed_id", "checkpoint_id", "target_glycoform",
        "source_backbone", "binder_len", "n_pocket_frozen", "n_exterior_redesign",
        "design_struct", "complex_pdb", "stage1_J", "stage1_ipsae_min_glyco",
        "stage1_iptm_glyco", "stage1_delta_iptm", "stage1_nonstem_sugars_hit",
        "stage1_ch_pi_contacts", "stage1_glycan_contacts_45", "stage1_ctld_hv25",
        "n_predicted_structures", "design_id", "sequence_track", "variant_type",
        "sequence", "cys_cnt", "pro_cnt", "sequon_cnt", "mpnn_mode",
    ]
    gb.write_tsv(s2_dir / "stage2_designs.tsv", design_rows, s2_cols if not design_rows else None)

    # Write full 215-aa arm2 AF3 JSONs (A3G3F, bare, A1G0F) + N523 decoy
    a3g3f_in = s2_dir / "af3_a3g3f_in"
    bare_in = s2_dir / "af3_bare_in"
    a1g0f_in = s2_dir / "af3_a1g0f_in"
    n523_in = s2_dir / "af3_n523_in"
    for d in (a3g3f_in, bare_in, a1g0f_in, n523_in):
        d.mkdir(parents=True, exist_ok=True)

    decoy_n523: tuple[str, int] | None = None
    if msa_opt is not None:
        lo, hi, n_uniprot = mc2.DECOY_SITES["N523"]
        dseq = p1._extract_subseq_from_msa(msa_opt, lo, hi)
        d_npos = n_uniprot - lo + 1
        if 1 <= d_npos <= len(dseq) and dseq[d_npos - 1] == "N":
            decoy_n523 = (dseq, d_npos)

    for r in design_rows:
        did_lo = str(r["design_id"]).lower()
        b_seq = str(r["sequence"]).strip().upper()
        (a3g3f_in / f"{did_lo}.json").write_text(
            json.dumps(
                gb.build_af3_glyco_json(
                    name=did_lo,
                    target_seq=arm2_seq,
                    target_n624_1based=ARM2_N624_POS,
                    glycoform="A3G3F",
                    binder_seq=b_seq,
                    target_msa_json=msa_opt,
                    seed=1,
                )
            ),
            encoding="utf-8",
        )
        (bare_in / f"{did_lo}_bare.json").write_text(
            json.dumps(
                gb.build_af3_glyco_json(
                    name=f"{did_lo}_bare",
                    target_seq=arm2_seq,
                    target_n624_1based=ARM2_N624_POS,
                    glycoform=None,
                    binder_seq=b_seq,
                    target_msa_json=msa_opt,
                    seed=1,
                )
            ),
            encoding="utf-8",
        )
        (a1g0f_in / f"{did_lo}_a1g0f.json").write_text(
            json.dumps(
                gb.build_af3_glyco_json(
                    name=f"{did_lo}_a1g0f",
                    target_seq=arm2_seq,
                    target_n624_1based=ARM2_N624_POS,
                    glycoform="A1G0F",
                    binder_seq=b_seq,
                    target_msa_json=msa_opt,
                    seed=1,
                )
            ),
            encoding="utf-8",
        )
        if decoy_n523 is not None:
            (n523_in / f"{did_lo}_decoy_n523.json").write_text(
                json.dumps(
                    gb.build_af3_glyco_json(
                        name=f"{did_lo}_decoy_n523",
                        target_seq=decoy_n523[0],
                        target_n624_1based=decoy_n523[1],
                        glycoform="A3G0F",
                        binder_seq=b_seq,
                        target_msa_json=msa_opt,
                        seed=1,
                    )
                ),
                encoding="utf-8",
            )

    LOG.info(
        "stage2_prep prepared %d variants (%d direct + %d solmpnn) -> %s",
        len(design_rows),
        sum(1 for r in design_rows if r["variant_type"] == "direct"),
        sum(1 for r in design_rows if r["variant_type"] == "solmpnn"),
        s2_dir / "stage2_designs.tsv",
    )
    return 0


def run_stage2_af3(
    s2_dir: Path,
    *,
    jax_cache_dir: str = DEFAULT_JAX_CACHE,
    runner: Any | None = None,
) -> dict[str, int]:
    """Run all Stage-2 AF3 re-predictions (`A3G3F`, `bare`, `A1G0F`, `N523` decoy) with one hot runner."""
    from af3_hall import predictor as hall_pred

    pairs = (
        ("a3g3f", s2_dir / "af3_a3g3f_in", s2_dir / "af3_a3g3f_out"),
        ("bare", s2_dir / "af3_bare_in", s2_dir / "af3_bare_out"),
        ("a1g0f", s2_dir / "af3_a1g0f_in", s2_dir / "af3_a1g0f_out"),
        ("n523", s2_dir / "af3_n523_in", s2_dir / "af3_n523_out"),
    )
    pending: list[tuple[str, Path, Path]] = []
    for tag, in_dir, out_dir in pairs:
        out_dir.mkdir(parents=True, exist_ok=True)
        if not in_dir.exists():
            continue
        for jp in sorted(in_dir.glob("*.json")):
            stem = jp.stem
            if (out_dir / stem / f"{stem}_summary_confidences.json").exists():
                continue
            pending.append((tag, jp, out_dir))

    shared_runner = runner
    if pending and shared_runner is None:
        shared_runner = hall_pred.AF3HotRunner(
            jax_cache_dir=jax_cache_dir,
            num_recycles=3,
            num_diffusion_samples=1,
            flash_attention="triton",
            buckets=WAVE6_BUCKETS,
        )

    counts: dict[str, int] = {"a3g3f": 0, "bare": 0, "a1g0f": 0, "n523": 0}
    for tag, jp, out_dir in pending:
        payload = json.loads(jp.read_text(encoding="utf-8"))
        job_name = str(payload.get("name") or jp.stem).lower()
        shared_runner.predict_json(payload, out_dir / job_name, job_name)
        counts[tag] += 1
    return counts


def cmd_stage2_af3(args: argparse.Namespace) -> int:
    """CLI entrypoint for Stage-2 shared-HotRunner AF3 re-prediction (`PY_AF3`)."""
    counts = run_stage2_af3(Path(args.out_dir) / "stage2", jax_cache_dir=args.jax_cache_dir)
    LOG.info("stage2_af3 DONE: %s", counts)
    return 0


def cmd_stage2_prep_reglyco(args: argparse.Namespace) -> int:
    """Write `+435`-offset `arm2` glycan-stripped PDBs from Stage-2 `A3G3F` AF3 outputs for CPU ReGlyco."""
    s2_dir = Path(args.out_dir) / "stage2"
    designs = gb.read_tsv(s2_dir / "stage2_designs.tsv")
    n_pdbs = w4._write_arm2_reglyco_pdbs_w4(designs, s2_dir / "af3_a3g3f_out", s2_dir / "reglyco_pdbs")
    LOG.info("stage2_prep_reglyco wrote %d arm2 PDBs", n_pdbs)
    return 0


def evaluate_wave6_go_nogo(row: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate quantitative Stage-2 GO/NO-GO gates for one Wave 6 finalist candidate."""
    reasons: list[str] = []
    seq = str(row.get("sequence") or "").strip().upper()
    cys = seq.count("C") if seq else (w4._as_int_opt(row.get("cys_cnt")) or 0)
    pro = seq.count("P") if seq else (w4._as_int_opt(row.get("pro_cnt")) or 0)
    seq_cnt = (
        len(gb.SEQUON_LOOKAHEAD_RE.findall(seq))
        if seq
        else (w4._as_int_opt(row.get("sequon_cnt")) or 0)
    )
    if cys != 0 or pro != 0 or seq_cnt != 0:
        reasons.append("seq_hygiene_fail")

    intact_ok = w4._as_int_opt(row.get("intact_clash_ok"))
    if intact_ok != 1:
        reasons.append("intact_clash_ok!=1")

    stereo_ok = w4._as_int_opt(row.get("glyco_stereo_ok"))
    if stereo_ok != 1:
        reasons.append("glyco_stereo_ok!=1")

    a3_iptm = w4._as_float_opt(row.get("arm2_a3g3f_ipTM"))
    if a3_iptm is None or a3_iptm < 0.45:
        reasons.append("arm2_a3g3f_ipTM<0.45")

    d_bare = w4._as_float_opt(row.get("delta_vs_bare"))
    if d_bare is None or d_bare < 0.12:
        reasons.append("delta_vs_bare<0.12")

    c45 = w4._as_int_opt(row.get("glycan_contacts_45"))
    if c45 is None or c45 < 10:
        reasons.append("glycan_contacts_45<10")

    nsug = w4._as_int_opt(row.get("n_sugars_contacted"))
    if nsug is None or nsug < 2:
        reasons.append("n_sugars_contacted<2")

    n523 = w4._as_float_opt(row.get("decoy_n523_iptm"))
    if n523 is not None and n523 > 0.35:
        reasons.append("decoy_n523_iptm>0.35")

    rg_f17 = w4._as_float_opt(row.get("reglyco_max_frac17"))
    if rg_f17 is not None and rg_f17 > 0.30:
        reasons.append("reglyco_max_frac17>0.30")

    return {"go_nogo_pass": int(len(reasons) == 0), "go_nogo_reasons": reasons}


def _binder_plddt_from_conf(conf_json: Path, binder_chain: str = "B") -> float | None:
    if not conf_json.exists():
        return None
    conf = json.loads(conf_json.read_text(encoding="utf-8"))
    plddts = conf.get("atom_plddts") or []
    cids = conf.get("atom_chain_ids") or []
    if not plddts:
        return None
    if cids and len(cids) == len(plddts):
        vals = [float(p) for p, c in zip(plddts, cids) if str(c) == binder_chain]
    else:
        vals = [float(p) for p in plddts]
    if not vals:
        return None
    mean_v = sum(vals) / len(vals)
    return mean_v * 100.0 if mean_v <= 1.0 else mean_v


def cmd_stage2_report(args: argparse.Namespace) -> int:
    """Aggregate Stage-1 & Stage-2 metrics -> `wave6_dryrun_master.tsv`, `stage_summary.tsv`, JSON summary."""
    out_dir = Path(args.out_dir)
    s2_dir = out_dir / "stage2"
    designs = gb.read_tsv(s2_dir / "stage2_designs.tsv")

    a3_dir = s2_dir / "af3_a3g3f_out"
    bare_dir = s2_dir / "af3_bare_out"
    a1_dir = s2_dir / "af3_a1g0f_out"
    n523_dir = s2_dir / "af3_n523_out"
    rg_map = w5.parse_reglyco_summary(s2_dir / "reglyco_out" / "scores.tsv")
    rel_map = (
        {r["design_id"]: r for r in gb.read_tsv(s2_dir / "tmol_scored.tsv")}
        if (s2_dir / "tmol_scored.tsv").exists()
        else {}
    )

    master: list[dict[str, Any]] = []
    for base in designs:
        did = str(base["design_id"])
        did_lo = did.lower()
        seq = str(base["sequence"]).strip().upper()
        if seq.count("C") != 0 or seq.count("P") != 0 or gb.SEQUON_LOOKAHEAD_RE.search(seq):
            raise ValueError(f"Master report sequence violation on {did}: {seq}")

        row: dict[str, Any] = dict(base)
        ds_p = Path(str(base["design_struct"])) if base.get("design_struct") else None

        # 1) arm2 + A3G3F
        res_a3 = gb.resolve_af3_run_files(a3_dir, did, bare=False)
        a3_ip: float | None = None
        a3_ips: float | None = None
        if res_a3 is not None:
            sc_a3 = w5.score_arm2_a3g3f_complex(
                res_a3[0], res_a3[1], res_a3[2], design_s4_pdb=ds_p, bare=False, glycoform="A3G3F"
            )
            row.update(sc_a3)
            row["holo_struct"] = str(res_a3[2])
            a3_ip = float(sc_a3["arm2_a3g3f_ipTM"])
            a3_ips = float(sc_a3["glyco_ipSAE_total"])
            row["iptm"] = f"{max(0.0, min(1.0, a3_ip)):.4f}"
            row["ipsae"] = f"{max(0.0, min(1.0, a3_ips)):.4f}"
            pl_val = _binder_plddt_from_conf(res_a3[1], binder_chain="B")
            row["plddt"] = f"{max(0.0, min(100.0, pl_val)):.2f}" if pl_val is not None else ""
            a3_atoms = w3.parse_mmcif_heavy_atoms(res_a3[2])
            nonstem_hit, mgf_hit = _count_nonstem_sugar_contacts(
                a3_atoms, asn_res_id=ARM2_N624_POS, cutoff=4.5
            )
            row["nonstem_sugars_hit"] = nonstem_hit
            row["nonstem_man_gal_fuc_hit"] = mgf_hit
        else:
            row["iptm"] = ""
            row["ipsae"] = ""
            row["plddt"] = ""

        # 2) arm2 + bare
        res_b = gb.resolve_af3_run_files(bare_dir, did, bare=True)
        if res_b is not None:
            sc_b = w5.score_arm2_a3g3f_complex(res_b[0], res_b[1], res_b[2], bare=True)
            b_ip = float(sc_b["arm2_bare_ipTM"])
            b_ips = float(sc_b["arm2_bare_ipSAE"])
            row["arm2_bare_ipTM"] = f"{b_ip:.4f}"
            row["arm2_bare_ipSAE"] = f"{b_ips:.4f}"
            row["bare_nc45"] = sc_b["bare_nc45"]
            row["bare_struct"] = str(res_b[2])
            if a3_ip is not None:
                row["delta_vs_bare"] = f"{(a3_ip - b_ip):.4f}"
            if a3_ips is not None:
                row["delta_ipSAE_vs_bare"] = f"{(a3_ips - b_ips):.4f}"
        else:
            for k in ("arm2_bare_ipTM", "arm2_bare_ipSAE", "bare_nc45", "delta_vs_bare", "delta_ipSAE_vs_bare"):
                row.setdefault(k, "")

        # 3) arm2 + A1G0F
        res_a1 = gb.resolve_af3_run_files(a1_dir, f"{did_lo}_a1g0f", bare=False)
        if res_a1 is not None:
            sc_a1 = w5.score_arm2_a3g3f_complex(
                res_a1[0], res_a1[1], res_a1[2], bare=False, glycoform="A1G0F"
            )
            a1_ip = float(sc_a1["arm2_a1g0f_ipTM"])
            row["arm2_a1g0f_ipTM"] = f"{a1_ip:.4f}"
            if a3_ip is not None:
                row["delta_vs_a1g0f"] = f"{(a3_ip - a1_ip):.4f}"
        else:
            row["arm2_a1g0f_ipTM"] = ""
            row["delta_vs_a1g0f"] = ""

        # 4) N523 decoy
        res_dec = gb.resolve_af3_run_files(n523_dir, f"{did_lo}_decoy_n523", bare=False)
        if res_dec is not None:
            ds = json.loads(res_dec[0].read_text(encoding="utf-8"))
            dec_ip = float(gb.extract_af3_chain_iptms(ds, bare=False)["glyco_ipTM"])
            row["decoy_n523_iptm"] = f"{dec_ip:.4f}"
        else:
            row["decoy_n523_iptm"] = ""

        # 5) ReGlyco
        rg = rg_map.get(did)
        if rg:
            g_c45 = w4._as_int_opt(row.get("glycan_contacts_45")) or 0
            row["reglyco_n_glycans"] = rg["reglyco_n_glycans"]
            row["reglyco_max_block"] = f"{rg['reglyco_max_block']:.4f}"
            row["reglyco_min_block"] = f"{rg['reglyco_min_block']:.4f}"
            row["reglyco_max_frac17"] = f"{rg['reglyco_max_frac17']:.4f}"
            row["reglyco_median_mind"] = f"{rg['reglyco_median_mind']:.4f}"
            row["reglyco_pass"] = gb.evaluate_reglyco_glycan_binder(
                rg["reglyco_max_frac17"], g_c45, max_frac17=0.30, min_contacts=8
            )
            row["reglyco_profile"] = rg["reglyco_profile"]
        else:
            for k in (
                "reglyco_n_glycans", "reglyco_max_block", "reglyco_min_block",
                "reglyco_max_frac17", "reglyco_median_mind", "reglyco_pass", "reglyco_profile",
            ):
                row[k] = ""

        # 6) tmol / SC
        rel = rel_map.get(did, {})
        for col in (
            "sc_python", "tmol_E_int_glyco", "tmol_E_int_bare", "delta_e_tmol",
            "biotite_dSASA", "tmol_E_per_dSASA_x100", "post_relax_stereo_ok",
        ):
            row[col] = rel.get(col, "")
        if rel.get("post_relax_stereo_ok") not in ("", None):
            row["glyco_stereo_ok"] = int(float(rel["post_relax_stereo_ok"]))

        gng = evaluate_wave6_go_nogo(row)
        row["go_nogo_pass"] = gng["go_nogo_pass"]
        row["go_nogo_reasons"] = ";".join(gng["go_nogo_reasons"]) if gng["go_nogo_reasons"] else "PASS"
        master.append(row)

    master.sort(
        key=lambda x: (
            int(x.get("go_nogo_pass") or 0),
            w4._as_float_opt(x.get("delta_vs_bare")) if w4._as_float_opt(x.get("delta_vs_bare")) is not None else -9.0,
            w4._as_float_opt(x.get("arm2_a3g3f_ipTM")) or 0.0,
        ),
        reverse=True,
    )

    preferred_cols = [
        "campaign_id", "cycle", "arm", "seed_id", "checkpoint_id", "variant_type",
        "target_glycoform", "source_backbone", "sequence_track", "design_id", "binder_len",
        "n_pocket_frozen", "n_exterior_redesign",
        "iptm", "ipsae", "plddt",
        "arm2_a3g3f_ipTM", "arm2_bare_ipTM", "delta_vs_bare",
        "arm2_a1g0f_ipTM", "delta_vs_a1g0f", "decoy_n523_iptm",
        "glyco_ipSAE_total", "glyco_ipSAE_glycan", "arm2_bare_ipSAE", "delta_ipSAE_vs_bare",
        "sushi4_aligned_core_rmsd",
        "glycan_contacts_45", "n_sugars_contacted", "nonstem_sugars_hit", "nonstem_man_gal_fuc_hit",
        "glycan_hbonds_35", "ch_pi_contacts",
        "gal_contacts_45", "n_gal_contacted", "gal_hbonds_35",
        "outer_branch_contacts_45", "stem_contacts_45", "branch_to_stem_ratio",
        "glycan_delta_rasa", "sushi4_rim_residues", "arm2_neck_contacts", "arm2_ctld_contacts", "intact_clash_ok",
        "reglyco_n_glycans", "reglyco_max_block", "reglyco_min_block", "reglyco_max_frac17",
        "reglyco_median_mind", "reglyco_pass", "reglyco_profile",
        "sc_python", "tmol_E_int_glyco", "tmol_E_int_bare", "delta_e_tmol",
        "biotite_dSASA", "tmol_E_per_dSASA_x100", "glyco_stereo_ok", "post_relax_stereo_ok",
        "stage1_J", "stage1_ipsae_min_glyco", "stage1_iptm_glyco", "stage1_delta_iptm",
        "stage1_nonstem_sugars_hit", "stage1_ch_pi_contacts", "stage1_glycan_contacts_45", "stage1_ctld_hv25",
        "cys_cnt", "pro_cnt", "sequon_cnt", "mpnn_mode",
        "go_nogo_pass", "go_nogo_reasons", "sequence",
    ]
    extra = [k for r in master for k in r if k not in preferred_cols]
    all_cols = list(dict.fromkeys(preferred_cols + extra))
    master_tsv = out_dir / "wave6_dryrun_master.tsv"
    gb.write_tsv(master_tsv, master, all_cols)

    # Aggregate stage_summary.tsv across (arm, variant_type)
    grp_rows: list[dict[str, Any]] = []
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in master:
        groups.setdefault((str(r["arm"]), str(r["variant_type"])), []).append(r)
    for (arm, vtype), rows in sorted(groups.items()):
        a3s = [w4._as_float_opt(r.get("arm2_a3g3f_ipTM")) for r in rows]
        a3_ok = [x for x in a3s if x is not None]
        dbs = [w4._as_float_opt(r.get("delta_vs_bare")) for r in rows]
        db_ok = [x for x in dbs if x is not None]
        grp_rows.append(
            {
                "arm": arm,
                "variant_type": vtype,
                "n_designs": len(rows),
                "n_go_nogo_pass": sum(int(r.get("go_nogo_pass") or 0) for r in rows),
                "mean_arm2_a3g3f_ipTM": round(sum(a3_ok) / len(a3_ok), 4) if a3_ok else "",
                "mean_delta_vs_bare": round(sum(db_ok) / len(db_ok), 4) if db_ok else "",
            }
        )
    gb.write_tsv(out_dir / "stage_summary.tsv", grp_rows)

    s0_sum = (
        json.loads((out_dir / "stage0_summary.json").read_text(encoding="utf-8"))
        if (out_dir / "stage0_summary.json").exists()
        else {}
    )
    s1_arm_rows = (
        gb.read_tsv(out_dir / "stage1" / "stage1_arm_summary.tsv")
        if (out_dir / "stage1" / "stage1_arm_summary.tsv").exists()
        else []
    )
    n_pass = sum(int(r.get("go_nogo_pass") or 0) for r in master)
    summary_payload = {
        "status": "COMPLETE",
        "biological_abort": False,
        "go_nogo_decision": "GO" if n_pass >= 1 else "NO-GO",
        "n_master_designs": len(master),
        "n_go_nogo_pass": n_pass,
        "stage0": s0_sum,
        "stage1_arms": s1_arm_rows,
        "stage2_groups": grp_rows,
        "master_tsv": str(master_tsv),
    }
    _write_json(out_dir / "wave6_dryrun_summary.json", summary_payload)
    LOG.info(
        "stage2_report wrote %d rows to %s (go_nogo_pass=%d, decision=%s)",
        len(master), master_tsv, n_pass, summary_payload["go_nogo_decision"],
    )
    return 0


# ---------------- CLI ----------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_s0p = sub.add_parser("stage0_prep")
    p_s0p.add_argument("--run", required=True)
    p_s0p.add_argument("--out-dir", required=True)
    p_s0p.add_argument("--arm2-a3g3f-cif", default="")
    p_s0p.add_argument("--seg-min", type=int, default=65)
    p_s0p.add_argument("--seg-max", type=int, default=95)
    p_s0p.add_argument("--require-strict-stereo", action="store_true")
    p_s0p.set_defaults(func=cmd_stage0_prep)

    p_s0f = sub.add_parser("stage0_filter")
    p_s0f.add_argument("--run", required=True)
    p_s0f.add_argument("--out-dir", required=True)
    p_s0f.add_argument("--arm2-a3g3f-cif", default="")
    p_s0f.add_argument("--rfd4-samples-dir", default="")
    p_s0f.add_argument("--max-foldback", type=int, default=12)
    p_s0f.add_argument("--min-seeds", type=int, default=2)
    p_s0f.add_argument("--min-glycan-c45", type=int, default=12)
    p_s0f.add_argument("--min-sugars", type=int, default=3)
    p_s0f.add_argument("--min-nonstem-mgf", type=int, default=1)
    p_s0f.add_argument("--min-delta-rasa", type=float, default=150.0)
    p_s0f.add_argument("--min-ss-frac", type=float, default=0.45)
    p_s0f.add_argument("--max-ctld-hv25", type=int, default=2)
    p_s0f.set_defaults(func=cmd_stage0_filter)

    p_s0fb = sub.add_parser("stage0_foldback")
    p_s0fb.add_argument("--run", required=True)
    p_s0fb.add_argument("--out-dir", required=True)
    p_s0fb.add_argument("--arm2-a3g3f-cif", default="")
    p_s0fb.add_argument("--s4neck-fasta", default="")
    p_s0fb.add_argument("--msa-json", default=DEFAULT_MSA_JSON)
    p_s0fb.add_argument("--min-seeds", type=int, default=2)
    p_s0fb.add_argument("--n-seeds", type=int, default=2)
    p_s0fb.add_argument("--max-rmsd", type=float, default=3.5)
    p_s0fb.add_argument("--min-plddt", type=float, default=0.65)
    p_s0fb.add_argument("--min-glycan-c45", type=int, default=8)
    p_s0fb.add_argument("--max-ctld-hv25", type=int, default=2)
    p_s0fb.add_argument(
        "--foldback-mode",
        choices=("monomer", "holo"),
        default="monomer",
    )
    p_s0fb.add_argument("--tmp-root", default=DEFAULT_TMP_ROOT)
    p_s0fb.add_argument("--jax-cache-dir", default=DEFAULT_JAX_CACHE)
    p_s0fb.set_defaults(func=cmd_stage0_foldback)

    p_s1 = sub.add_parser("stage1_evolve")
    p_s1.add_argument("--run", required=True)
    p_s1.add_argument("--out-dir", required=True)
    p_s1.add_argument("--arm2-a3g3f-cif", default="")
    p_s1.add_argument("--s4neck-fasta", default="")
    p_s1.add_argument("--msa-json", default=DEFAULT_MSA_JSON)
    p_s1.add_argument("--steps", type=int, default=45)
    p_s1.add_argument("--top-per-arm", type=int, default=2)
    p_s1.add_argument("--tmp-root", default=DEFAULT_TMP_ROOT)
    p_s1.add_argument("--jax-cache-dir", default=DEFAULT_JAX_CACHE)
    p_s1.set_defaults(func=cmd_stage1_evolve)

    p_s2p = sub.add_parser("stage2_prep")
    p_s2p.add_argument("--run", required=True)
    p_s2p.add_argument("--out-dir", required=True)
    p_s2p.add_argument("--msa-json", default=DEFAULT_MSA_JSON)
    p_s2p.add_argument("--interface-dist", type=float, default=6.0)
    p_s2p.set_defaults(func=cmd_stage2_prep)

    p_s2a = sub.add_parser("stage2_af3")
    p_s2a.add_argument("--out-dir", required=True)
    p_s2a.add_argument("--jax-cache-dir", default=DEFAULT_JAX_CACHE)
    p_s2a.set_defaults(func=cmd_stage2_af3)

    p_s2rg = sub.add_parser("stage2_prep_reglyco")
    p_s2rg.add_argument("--out-dir", required=True)
    p_s2rg.set_defaults(func=cmd_stage2_prep_reglyco)

    p_s2rep = sub.add_parser("stage2_report")
    p_s2rep.add_argument("--out-dir", required=True)
    p_s2rep.set_defaults(func=cmd_stage2_report)

    for sp in (p_s0p, p_s0f, p_s0fb, p_s1, p_s2p, p_s2a, p_s2rg, p_s2rep):
        sp.add_argument("--seed", type=int, default=argparse.SUPPRESS)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ [n624_glyco_wave6] %(message)s")
    logging.Formatter.converter = time.gmtime
    gb.seed_everything(args.seed)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
