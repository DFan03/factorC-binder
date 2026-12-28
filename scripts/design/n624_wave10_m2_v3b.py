#!/usr/bin/env python3
"""Wave 10 Track A-v3B Rigid-Anchor M2 Recovery Pipeline (`Step-0 Gated V3-B -> Auto-Fallback V3-F`).

Implements `glyco_binders/docs/WAVE10_M2_RECOVERY_V3B_SPEC.md`:
  - `stage_v3b_step0_router`: `~30 s` apo AF3 rigidity gate on disulfide-complete `Sushi4+Sushi5`
    (`fb 549..726`, `178 aa`, `4` SS, cut cleanly BEFORE `C727-C860`) and `CTLD+Sushi4+Sushi5`
    (`fb 411..726`, `316 aa`, `7` SS, `0` unpaired Cys). Computes `s4_s5c_ca_rmsd` across `138`
    folded CAs (`549..611 + 612..629 + 670..726`, excluding disordered `630..669`) and non-covalent
    `S4-S5_core` contact recall (`16` native pairs `< 4.5 A`). Routes cleanly to `V3B_S4S5` if both
    `<= 2.50 A` & recall `>= 0.60`, else logs `V3B_HINGE_DETECTED` and auto-switches to `V3F_LCCL`.
  - `stage_v3b_gen_mpnn`: Builds active arm's void-centered `real_seq` all-12-sugar crop
    (`V3B_S4S5`: `356 <= 384` tok; `V3F_LCCL`: `375 <= 384` tok), runs
    `verify_rfd4_annotated_cif_roundtrip`, generates `24` RFD4-Proteina v0.0.3 BBs (`bs=2`,
    distinct `_bs{bs}` OOM fallback, raises on `0` CIFs), evaluates anchor-excluded `full_bare` +
    12-sugar `arm2` pre-MPNN gates (guarding `< 2.2 A` intra-anchor overlap), enforces Step-1
    breaker (`0/24` -> exit `2`), then runs multi-chain `SolubleMPNN` (`<= 8` BBs -> `<= 16` seqs).
  - `stage_v3b_triage`: Single `AF3HotRunner` (`buckets=(256, 384, 512, 768)`) primary rigid-target
    screen (`549..726` or `305..399`) -> CTLD-competition screen (`411..726` or `305..611`) on top
    `<= 8` BBs. Enforces Step-3 breaker (`0` BBs passing `ctld_comp_ipTM >= 0.45, ctld == 0` -> exit `2`).
  - `stage_v3b_full_val`: Top `<= 4` distinct passing BBs (`1` seq/BB) + `2` matched `*_r5_ctl`
    (`0/0/0`, `is_ctl=1`) on `+12-sugar A3G3F` (3-seed on passers, 1-seed on controls + `411..726+A3G3F`
    confirmation for `V3B_S4S5`), `apo` (`256`), `homodimer` (`256`), anchor-mapped `full_bare` clash
    (`== 0`) & `a3g3f_glycan_clash_3A == 0`, BSA, globularity, directed terminus, and `full_bare`-mapped
    (`305..726`) complex PDB export for CPU `ReGlyco`.
  - `stage_v3b_reglyco`: Offline CPU `ReGlyco` (`A:624` & `A:523`, 100 frames) -> `m2_v3b_summary.tsv`
    + `m2_v3b_promoted.tsv`.
  - `stage_report`: Aggregates timings, `step0_router.json`, circuit-breaker decisions, tables, and
    Argon audit JSONs into `m2_v3b_report.json`.
"""
from __future__ import annotations

import argparse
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
import colab_m2_worker as m2_worker  # noqa: E402
import n624_glyco_bench as gb  # noqa: E402
import n624_wave10_dryrun as w10  # noqa: E402
import n624_wave10_m2_v3 as v3  # noqa: E402
import n624_wave10_recovery_dryrun as rec  # noqa: E402
import prep_m2_sushi345_crop as prep_m2  # noqa: E402
from af3_hall import predictor as hall_pred  # noqa: E402
from af3_hall import scoring as hall_score  # noqa: E402

LOG = logging.getLogger("n624_wave10_m2_v3b")

# ---------------- Default Server Paths & Disulfide-Complete Construct Constants ----------------
DEFAULT_RUN_DIR = "<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m2_v3b"
DEFAULT_FULL_BARE_CIF = rec.DEFAULT_FULL_BARE_CIF
DEFAULT_FULL_BARE_JSON = rec.DEFAULT_FULL_BARE_JSON
DEFAULT_ARM2_CIF = rec.DEFAULT_ARM2_CIF
DEFAULT_JAX_CACHE = rec.DEFAULT_JAX_CACHE
DEFAULT_RFD4_DIR = rec.DEFAULT_RFD4_DIR
DEFAULT_RFD4_GEN = rec.DEFAULT_RFD4_GEN
DEFAULT_RFD4_DATA = rec.DEFAULT_RFD4_DATA
DEFAULT_MPNN_PY = rec.DEFAULT_MPNN_PY
DEFAULT_MPNN_DIR = rec.DEFAULT_MPNN_DIR
DEFAULT_SOL_MPNN_CKPT = rec.DEFAULT_SOL_MPNN_CKPT
DEFAULT_VANILLA_MPNN_CKPT = "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/proteinmpnn_v_48_020.pt"
DEFAULT_SC_MPNN_CKPT = rec.DEFAULT_SC_MPNN_CKPT
DEFAULT_REGLYCO_BIN = rec.DEFAULT_REGLYCO_BIN
DEFAULT_REGLYCO_GLYCANS = rec.DEFAULT_REGLYCO_GLYCANS
DEFAULT_REGLYCO_CACHE = rec.DEFAULT_REGLYCO_CACHE

ARM_V3B = "V3B_S4S5"
ARM_V3F = "V3F_LCCL"

# Factor C full_bare (1..994, UniProt - 25) exact disulfide-complete boundaries
FB_LCCL_RANGE: tuple[int, int] = (305, 399)        # 95 aa, 4 Cys (2 SS)
FB_CTLD_RANGE: tuple[int, int] = (411, 548)        # 138 aa, 6 Cys (3 SS)
FB_S4_RANGE: tuple[int, int] = (549, 611)          # 63 aa, 4 Cys (2 SS)
FB_S5_DISORDERED_LOOP_RANGE: tuple[int, int] = (630, 669)  # 40 aa flexible loop (pLDDT 34.6-58.4)
FB_S5_CORE_RANGES: tuple[tuple[int, int], ...] = ((612, 629), (670, 726))  # 75 aa core (excl loop 630..669 & C727!)
FB_S4S5_ANCHOR_RANGES: tuple[tuple[int, int], ...] = ((549, 629), (670, 726))  # 138 aa folded CAs (BSA & rigidity)
FB_S4S5_FULL_BARE_EXCL_RANGES: tuple[tuple[int, int], ...] = ((549, 726),)  # rigid anchor + flexible loop 630..669 (apo full_bare only)
FB_REGLYCO_CONTEXT_RANGE: tuple[int, int] = (305, 726)  # 422 aa contiguous LCCL+CTLD+S4+S5 (N523=498, N624=599)
FB_N523_POS = 498
FB_N624_POS = 599

# Alignment & directed-terminus hard thresholds (Platinum V3B disordered-loop rescue ruling)
MAX_ANCHOR_ALIGN_RMSD = 1.0
V3B_MAX_D_TERM_N624 = 32.5
V3B_TIER1_D_TERM_N624 = 28.0
V3B_MIN_D_TERM_N523 = 34.0
V3B_MIN_N523_N624_MARGIN = 10.0
V3F_MAX_D_TERM_N624 = 28.0
V3F_MIN_D_TERM_N523 = 32.0
V3F_MIN_N523_N624_MARGIN = 4.0
MIN_TERM_RASA = 0.40

# Construct spans (fb_start, fb_end, expected_len, expected_cys)
S4S5_178_SPAN: tuple[int, int, int, int] = (549, 726, 178, 8)     # N624 = 51
CTLDS4S5_316_SPAN: tuple[int, int, int, int] = (411, 726, 316, 14) # N523 = 88, N624 = 189
LCCL_95_SPAN: tuple[int, int, int, int] = (305, 399, 95, 4)
LCCLCTLD_307_SPAN: tuple[int, int, int, int] = (305, 611, 307, 14) # N523 = 194, N624 = 295

S4S5_178_N624_POS = 51
CTLDS4S5_316_N523_POS = 88
CTLDS4S5_316_N624_POS = 189
LCCLCTLD_307_N523_POS = 194
LCCLCTLD_307_N624_POS = 295

V3B_AF3_BUCKETS: tuple[int, ...] = (256, 384, 512, 768)
MAX_CTLD_IFACE_PAE: float = 8.0
STANDARD_MPNN_BIAS_AA: str = "C:-100,P:-100,A:-0.5"
SEQUON_RESCUE_MPNN_BIAS_AA: str = "C:-100,P:-100,A:-0.5,N:-2.5"
_TIEN_MAX_ASA: dict[str, float] = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "E": 223.0, "Q": 225.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}


def filter_all_beta_gate_rows(
    gate_rows: Sequence[Mapping[str, Any]],
    *,
    max_beta_helix_frac: float = 0.15,
    min_ss_segments: int = 6,
) -> list[dict[str, Any]]:
    """Filter pre-MPNN RFD4 backbones strictly to all-beta folds (`max_single_helix_frac <= 0.15`, `n_ss_segments >= 6`)."""
    return [
        dict(r)
        for r in gate_rows
        if _as_float(r.get("max_single_helix_frac"), 1.0) <= float(max_beta_helix_frac)
        and _as_int(r.get("n_ss_segments"), 0) >= int(min_ss_segments)
    ]


def compute_interface_pae(
    cif_path: Path | str | None,
    confidences: Mapping[str, Any],
    *,
    binder_chain: str = "B",
    target_chain: str = "A",
    contact_cutoff: float = 8.0,
) -> float:
    """Compute mean symmetric interface PAE (A) across target-binder contacting residues (`<= contact_cutoff`)."""
    if cif_path is None or not Path(cif_path).is_file():
        return 31.75
    pae = np.asarray(confidences.get("pae") or [], dtype=np.float64)
    if pae.ndim != 2 or pae.shape[0] == 0 or pae.shape[0] != pae.shape[1]:
        return 31.75
    tchains = list(confidences.get("token_chain_ids") or [])
    if len(tchains) != pae.shape[0]:
        return 31.75
    tres_raw = confidences.get("token_res_ids")
    if tres_raw is not None and len(tres_raw) == len(tchains):
        tres = [int(x) for x in tres_raw]
    else:
        # Fallback sequential 1-based residue index per chain
        counts: dict[str, int] = {}
        tres = []
        for c in tchains:
            counts[str(c)] = counts.get(str(c), 0) + 1
            tres.append(counts[str(c)])

    atoms = cc.parse_struct_heavy_atoms(Path(cif_path))
    a_atoms = [a for a in atoms if str(a["chain"]) == target_chain and str(a.get("group", "ATOM")).upper() == "ATOM"]
    b_atoms = [a for a in atoms if str(a["chain"]) == binder_chain and str(a.get("group", "ATOM")).upper() == "ATOM"]
    if not a_atoms or not b_atoms:
        return 31.75

    a_xyz = np.asarray([a["xyz"] for a in a_atoms], dtype=np.float64)
    b_xyz = np.asarray([a["xyz"] for a in b_atoms], dtype=np.float64)
    dm = np.linalg.norm(b_xyz[:, None, :] - a_xyz[None, :, :], axis=-1)
    a_min = dm.min(axis=0)
    b_min = dm.min(axis=1)
    a_res_arr = np.asarray([int(a["resnum"]) for a in a_atoms], dtype=int)
    b_res_arr = np.asarray([int(a["resnum"]) for a in b_atoms], dtype=int)

    a_if = {int(r) for r in a_res_arr[a_min <= float(contact_cutoff)]}
    b_if = {int(r) for r in b_res_arr[b_min <= float(contact_cutoff)]}
    if not a_if or not b_if:
        # Fallback to closest 5 residues per chain so unbound/drifted poses still get a real PAE
        a_best = {}
        for r, d in zip(a_res_arr.tolist(), a_min.tolist()):
            a_best[r] = min(a_best.get(r, 999.0), d)
        b_best = {}
        for r, d in zip(b_res_arr.tolist(), b_min.tolist()):
            b_best[r] = min(b_best.get(r, 999.0), d)
        a_if = {r for r, _ in sorted(a_best.items(), key=lambda kv: kv[1])[:5]}
        b_if = {r for r, _ in sorted(b_best.items(), key=lambda kv: kv[1])[:5]}

    a_idx = [i for i, (c, r) in enumerate(zip(tchains, tres)) if str(c) == target_chain and r in a_if]
    b_idx = [i for i, (c, r) in enumerate(zip(tchains, tres)) if str(c) == binder_chain and r in b_if]
    if not a_idx or not b_idx:
        a_idx = [i for i, c in enumerate(tchains) if str(c) == target_chain]
        b_idx = [i for i, c in enumerate(tchains) if str(c) == binder_chain]
    if not a_idx or not b_idx:
        return 31.75
    sub_ab = pae[np.ix_(a_idx, b_idx)]
    sub_ba = pae[np.ix_(b_idx, a_idx)]
    if sub_ab.size == 0 or sub_ba.size == 0:
        return 31.75
    val = float(0.5 * (sub_ab.mean() + sub_ba.mean()))
    if not np.isfinite(val):
        return 31.75
    return round(val, 4)


def build_folded_interface_control(
    seq: str,
    complex_cif: Path | None,
    *,
    n_muts_min: int = 6,
    n_muts_max: int = 8,
    binder_chain: str = "B",
    target_chain: str = "A",
    core_min_rasa: float = 0.20,
    interface_cutoff: float = 4.5,
    variant_index: int = 0,
) -> tuple[str, list[str]]:
    """Build a folded, core-preserved, `0/0/0`-clean negative control mutating `6–8` interface residues to `A/S/D/E`."""
    wt_u = str(seq).strip().upper()
    if w10.count_seq_hygiene(wt_u)["hygiene_000_ok"] != 1:
        raise ValueError("Parent binder sequence failed 0/0/0 hygiene")

    ranked_pos: list[int] = []  # 1-based binder residue positions (surface interface first, core strictly excluded)
    core_pos: set[int] = set()
    if complex_cif is not None and Path(complex_cif).exists():
        atoms = cc.parse_struct_heavy_atoms(Path(complex_cif))
        a_atoms = [a for a in atoms if str(a["chain"]) == target_chain and str(a.get("group", "ATOM")).upper() == "ATOM"]
        b_atoms = [a for a in atoms if str(a["chain"]) == binder_chain and str(a.get("group", "ATOM")).upper() == "ATOM"]
        if a_atoms and b_atoms:
            a_xyz = np.asarray([a["xyz"] for a in a_atoms], dtype=np.float64)
            b_xyz = np.asarray([a["xyz"] for a in b_atoms], dtype=np.float64)
            b_els = [str(a.get("el") or "C") for a in b_atoms]
            atom_sasa = cc.shrake_rupley_atom_sasa(b_xyz, b_els)
            by_res: dict[int, list[int]] = {}
            for idx, a in enumerate(b_atoms):
                by_res.setdefault(int(a["resnum"]), []).append(idx)

            iface_scored: list[tuple[int, float, int]] = []
            near_scored: list[tuple[int, float, int]] = []
            surf_scored: list[tuple[float, int]] = []
            core_scored: list[tuple[float, float, int]] = []
            for rnum in sorted(by_res):
                if rnum < 1 or rnum > len(wt_u):
                    continue
                idxs = by_res[rnum]
                aa1 = wt_u[rnum - 1]
                rasa = float(atom_sasa[idxs].sum()) / float(_TIEN_MAX_ASA.get(aa1, 180.0))
                pts = b_xyz[idxs]
                dm = np.linalg.norm(pts[:, None, :] - a_xyz[None, :, :], axis=-1)
                d_min = float(dm.min())
                if rasa < float(core_min_rasa):
                    core_pos.add(rnum)
                    core_scored.append((-rasa, d_min, rnum))
                    continue
                n_c45 = int(np.sum(dm.min(axis=1) <= float(interface_cutoff)))
                if n_c45 > 0:
                    iface_scored.append((-n_c45, d_min, rnum))
                elif d_min <= 7.0:
                    near_scored.append((0, d_min, rnum))
                else:
                    surf_scored.append((d_min, rnum))
            iface_scored.sort()
            near_scored.sort()
            surf_scored.sort()
            ranked_pos = (
                [r for _, _, r in iface_scored]
                + [r for _, _, r in near_scored]
                + [r for _, r in surf_scored]
            )
            if len(ranked_pos) < int(n_muts_min):
                # Only if CIF has < n_muts_min total surface residues (e.g., synthetic/backbone-only stub),
                # backfill with the most-exposed remaining residues (descending RASA).
                core_scored.sort()
                for _, _, r in core_scored:
                    if r not in ranked_pos:
                        ranked_pos.append(r)

    if len(ranked_pos) < int(n_muts_min):
        # Deterministic non-core fallback when CIF is absent or sparse
        step = max(2, len(wt_u) // max(1, int(n_muts_max) + 1))
        for pos1 in range(2, len(wt_u), step):
            if pos1 not in core_pos and pos1 not in ranked_pos:
                ranked_pos.append(pos1)
        if len(ranked_pos) < int(n_muts_min):
            for pos1 in range(2, len(wt_u), step):
                if pos1 not in ranked_pos:
                    ranked_pos.append(pos1)

    target_k = min(int(n_muts_max), max(int(n_muts_min), min(len(ranked_pos), 7)))
    chars = list(wt_u)
    mut_tags: list[str] = []
    # Disruptive non-clashing polar/small replacement preference per WT residue class
    for idx_pos, pos1 in enumerate(ranked_pos):
        if len(mut_tags) >= target_k:
            break
        wt_aa = chars[pos1 - 1]
        if wt_aa in ("D", "E"):
            prefs = ("A", "S") if variant_index % 2 == 0 else ("S", "A")
        elif wt_aa in ("K", "R", "H"):
            prefs = ("E", "D", "A", "S") if variant_index % 2 == 0 else ("D", "E", "S", "A")
        elif wt_aa in ("A", "G", "S", "T"):
            prefs = ("D", "E", "S", "A") if variant_index % 2 == 0 else ("E", "D", "A", "S")
        else:
            # Hydrophobic/aromatic/polar interface hotspots -> rotate D/E/S/A
            rot = ("D", "A", "E", "S")
            shift = (idx_pos + int(variant_index)) % 4
            prefs = rot[shift:] + rot[:shift]
        for new_aa in prefs:
            if new_aa == wt_aa:
                continue
            trial = list(chars)
            trial[pos1 - 1] = new_aa
            t_seq = "".join(trial)
            if w10.count_seq_hygiene(t_seq)["hygiene_000_ok"] == 1:
                chars = trial
                mut_tags.append(f"{wt_aa}{pos1}{new_aa}")
                break

    ctl_seq = "".join(chars)
    if len(mut_tags) < int(n_muts_min) or w10.count_seq_hygiene(ctl_seq)["hygiene_000_ok"] != 1:
        raise ValueError(f"Failed to construct folded 0/0/0 interface control (got {len(mut_tags)} muts)")
    return ctl_seq, mut_tags


def _as_float(val: Any, default: float = 0.0) -> float:
    return rec._as_float(val, default)


def _as_int(val: Any, default: int = 0) -> int:
    return rec._as_int(val, default)


def _write_json(path: Path, payload: Any) -> None:
    v3._write_json(path, payload)


# ---------------- Pure MSA Slicing, Rigidity Router & Roundtrip Checks ----------------
def slice_factor_c_msa(
    full_bare_json: Path | Mapping[str, Any],
    *,
    fb_start: int,
    fb_end: int,
    expected_cys: int | None = None,
    n624_pos_1based: int | None = None,
    n523_pos_1based: int | None = None,
) -> tuple[str, tuple[str, str, list[Any]]]:
    """Slice any contiguous Factor C sub-module (`fb_start..fb_end`) sequence + A3M MSAs safely."""
    target_seq, msa_fields = v3.slice_lccl_ctld_sushi4_msa(
        full_bare_json, fb_start=int(fb_start), fb_end=int(fb_end)
    )
    if expected_cys is not None and target_seq.count("C") != int(expected_cys):
        raise ValueError(
            f"Construct {fb_start}..{fb_end} has {target_seq.count('C')} Cys != expected {expected_cys}"
        )
    if n624_pos_1based is not None and target_seq[int(n624_pos_1based) - 1] != "N":
        raise ValueError(
            f"Construct {fb_start}..{fb_end} pos {n624_pos_1based} is {target_seq[int(n624_pos_1based) - 1]!r}, expected 'N'"
        )
    if n523_pos_1based is not None and target_seq[int(n523_pos_1based) - 1] != "N":
        raise ValueError(
            f"Construct {fb_start}..{fb_end} pos {n523_pos_1based} is {target_seq[int(n523_pos_1based) - 1]!r}, expected 'N'"
        )
    return target_seq, msa_fields


def _s4_s5c_noncov_contact_pairs(
    atoms: Sequence[Mapping[str, Any]],
    *,
    fb_offset: int,
    chain_id: str = "A",
    cutoff: float = 4.5,
) -> set[tuple[int, int]]:
    """Return non-covalent `(fb_r_s4, fb_r_s5c)` residue pairs `< cutoff` (excluding peptide bond `611-612`)."""
    s4_map: dict[int, list[np.ndarray]] = {}
    s5c_map: dict[int, list[np.ndarray]] = {}
    s4_lo, s4_hi = FB_S4_RANGE
    for a in atoms:
        if str(a.get("chain")) != str(chain_id) or str(a.get("group", "ATOM")).upper() != "ATOM":
            continue
        fb_r = int(a["resnum"]) + int(fb_offset)
        if s4_lo <= fb_r <= s4_hi:
            s4_map.setdefault(fb_r, []).append(np.asarray(a["xyz"], dtype=np.float64))
        elif any(lo <= fb_r <= hi for lo, hi in FB_S5_CORE_RANGES):
            s5c_map.setdefault(fb_r, []).append(np.asarray(a["xyz"], dtype=np.float64))
    pairs: set[tuple[int, int]] = set()
    c2 = float(cutoff) ** 2
    for r1, p1 in s4_map.items():
        a1 = np.vstack(p1)
        for r2, p2 in s5c_map.items():
            if r1 == 611 and r2 == 612:
                continue  # exclude covalent inter-domain peptide bond
            a2 = np.vstack(p2)
            d2 = ((a1[:, None, :] - a2[None, :, :]) ** 2).sum(axis=-1)
            if float(d2.min()) < c2:
                pairs.add((r1, r2))
    return pairs


def evaluate_s4_s5c_rigidity(
    apo_cif: Path,
    full_bare_atoms: Sequence[Mapping[str, Any]],
    *,
    fb_start: int,
    confidences: Mapping[str, Any] | None = None,
    contact_cutoff: float = 4.5,
) -> dict[str, Any]:
    """Compute `Sushi4 + Sushi5_core` (`138` CAs, excl `630..669`) CA RMSD and non-covalent contact recall."""
    apo_atoms = cc.parse_struct_heavy_atoms(Path(apo_cif))
    fb_offset = int(fb_start) - 1
    apo_ca = {
        int(a["resnum"]) + fb_offset: np.asarray(a["xyz"], dtype=np.float64)
        for a in apo_atoms
        if str(a.get("chain")) == "A" and str(a.get("atom")).strip() == "CA"
    }
    fb_ca = {
        int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64)
        for a in full_bare_atoms
        if str(a.get("chain")) == "A" and str(a.get("atom")).strip() == "CA"
    }

    def _span_rmsd(fb_resnums: Sequence[int]) -> tuple[float, int]:
        common = [r for r in fb_resnums if r in apo_ca and r in fb_ca]
        if len(common) < 3:
            return 99.9, len(common)
        _, _, rmsd = cc.kabsch_align(
            np.asarray([apo_ca[r] for r in common], dtype=np.float64),
            np.asarray([fb_ca[r] for r in common], dtype=np.float64),
        )
        return round(float(rmsd), 4), len(common)

    s4_nums = list(range(FB_S4_RANGE[0], FB_S4_RANGE[1] + 1))
    s5c_nums = [r for lo, hi in FB_S5_CORE_RANGES for r in range(lo, hi + 1)]
    anchor_nums = s4_nums + s5c_nums

    s4_s5c_rmsd, n_anchor_ca = _span_rmsd(anchor_nums)
    s4_rmsd, _ = _span_rmsd(s4_nums)
    s5c_rmsd, _ = _span_rmsd(s5c_nums)

    ref_pairs = _s4_s5c_noncov_contact_pairs(full_bare_atoms, fb_offset=0, cutoff=contact_cutoff)
    pred_pairs = _s4_s5c_noncov_contact_pairs(apo_atoms, fb_offset=fb_offset, cutoff=contact_cutoff)
    if ref_pairs:
        n_recalled = len(ref_pairs & pred_pairs)
        recall = round(float(n_recalled) / float(len(ref_pairs)), 4)
    else:
        n_recalled = 0
        recall = 1.0

    apo_plddt = (
        round(100.0 * float(hall_score.compute_plddt(confidences, chain_id="A")), 2)
        if confidences is not None
        else None
    )
    return {
        "apo_cif": str(apo_cif),
        "fb_start": int(fb_start),
        "n_anchor_ca": int(n_anchor_ca),
        "s4_s5c_ca_rmsd": s4_s5c_rmsd,
        "sushi4_ca_rmsd": s4_rmsd,
        "sushi5_core_ca_rmsd": s5c_rmsd,
        "ref_s4_s5c_noncov_pairs": len(ref_pairs),
        "pred_s4_s5c_noncov_pairs": len(pred_pairs),
        "recalled_s4_s5c_noncov_pairs": int(n_recalled),
        "contact_recall": recall,
        "apo_target_pLDDT": apo_plddt,
    }


def route_step0_active_arm(
    eval_178: Mapping[str, Any],
    eval_316: Mapping[str, Any],
    *,
    max_rmsd: float = 2.50,
    min_contact_recall: float = 0.60,
) -> dict[str, Any]:
    """Deterministic Step-0 routing: `V3B_S4S5` iff both `<= 2.50 A` & recall `>= 0.60`, else `V3F_LCCL`."""
    r178 = _as_float(eval_178.get("s4_s5c_ca_rmsd"), 99.9)
    r316 = _as_float(eval_316.get("s4_s5c_ca_rmsd"), 99.9)
    c178 = _as_float(eval_178.get("contact_recall"), 0.0)
    c316 = _as_float(eval_316.get("contact_recall"), 0.0)

    v3b_rigid = (
        r178 <= float(max_rmsd)
        and r316 <= float(max_rmsd)
        and c178 >= float(min_contact_recall)
        and c316 >= float(min_contact_recall)
    )
    reasons: list[str] = []
    if r178 > float(max_rmsd):
        reasons.append(f"rmsd_549_726={r178:.4f}>{max_rmsd:.2f}")
    if r316 > float(max_rmsd):
        reasons.append(f"rmsd_411_726={r316:.4f}>{max_rmsd:.2f}")
    if c178 < float(min_contact_recall):
        reasons.append(f"recall_549_726={c178:.4f}<{min_contact_recall:.2f}")
    if c316 < float(min_contact_recall):
        reasons.append(f"recall_411_726={c316:.4f}<{min_contact_recall:.2f}")

    return {
        "active_arm": ARM_V3B if v3b_rigid else ARM_V3F,
        "hinge_detected": not v3b_rigid,
        "routing_tag": "V3B_RIGID_PASS" if v3b_rigid else "V3B_HINGE_DETECTED",
        "reason": "" if v3b_rigid else "; ".join(reasons),
        "max_rmsd_gate": float(max_rmsd),
        "min_contact_recall_gate": float(min_contact_recall),
        "eval_549_726": dict(eval_178),
        "eval_411_726": dict(eval_316),
    }


def verify_rfd4_annotated_cif_roundtrip(
    cif_path: Path,
    *,
    expected_hotspots: Sequence[int],
    expected_n_crop_residues: int,
    expected_n_glycan_atoms: int = 146,
    expected_n_bonds: int = 12,
    max_total_tokens: int = 384,
) -> dict[str, int]:
    """Verify annotated M2 crop CIF via `rfproteina` roundtrip when installed, plus strict structural assertions."""
    cif_path = Path(cif_path)
    txt = cif_path.read_text(encoding="utf-8")
    if "MAN MAN 'D-SACCHARIDE, ALPHA LINKING'" not in txt:
        raise AssertionError(f"Missing alpha-MAN chem_comp in {cif_path}")
    n_bonds = sum(1 for ln in txt.splitlines() if ln.startswith("covale covale"))
    if n_bonds != int(expected_n_bonds):
        raise AssertionError(f"Expected {expected_n_bonds} _struct_conn bonds in {cif_path}, got {n_bonds}")
    if n_bonds > 0 and any(" ? ? ? ? ? sing " not in ln for ln in txt.splitlines() if ln.startswith("covale covale")):
        raise AssertionError(f"Expected _struct_conn.pdbx_value_order='sing' on all covalent bonds in {cif_path}")

    exp_hot = sorted(int(r) for r in expected_hotspots)

    # Full RFD4 v0.0.3 roundtrip when running inside the `rfd4` env on `work`
    try:
        from atomworks.io.utils.annotator import ensure_annotations
        from rfproteina.conditions import C_CRDGRP, C_HOT, C_IDXGRP
        from rfproteina.conditions_reporting import run_pipeline_validation
        from rfproteina.inference_utils.condition_spec import load_condition_spec_inputs

        reloaded = load_condition_spec_inputs([cif_path], as_annotated_cif=True)
        ensure_annotations(reloaded, "is_ligand")
        run_pipeline_validation(reloaded)

        gly_mask = reloaded.is_ligand & (reloaded.element != "H")
        if int(gly_mask.sum()) != int(expected_n_glycan_atoms):
            raise AssertionError(
                f"Roundtrip glycan atoms {int(gly_mask.sum())} != {expected_n_glycan_atoms}"
            )
        crd_ann = C_CRDGRP.annotation(reloaded, default="generate")
        b_mask = reloaded.chain_id == "B"
        if not np.all(crd_ann[gly_mask] == 1) or not np.all(crd_ann[b_mask] == -1):
            raise AssertionError(f"Roundtrip C_CRDGRP mismatch on glycan/Chain B in {cif_path}")
        idxgrp_ann = C_IDXGRP.annotation(reloaded, default="generate")
        if not np.all(idxgrp_ann[reloaded.chain_id == "A"] == 0) or not np.all(idxgrp_ann[gly_mask] == 0):
            raise AssertionError(f"Roundtrip C_IDXGRP must be 0 across covalently linked A+glycans in {cif_path}")
        if not np.all(idxgrp_ann[b_mask] == 1):
            raise AssertionError(f"Roundtrip C_IDXGRP must be 1 on Chain B in {cif_path}")
        hot_mask = C_HOT.mask(reloaded, default="generate")
        if int(hot_mask[gly_mask].sum()) != 0 or int(hot_mask[b_mask].sum()) != 0:
            raise AssertionError(f"Roundtrip C_HOT leaked onto glycan or Chain B in {cif_path}")
        hot_res = sorted({int(r) for r in reloaded.res_id[(reloaded.chain_id == "A") & hot_mask]})
        if hot_res != exp_hot:
            raise AssertionError(f"Roundtrip C_HOT residues {hot_res} != expected {exp_hot}")
        return {
            "backend": 1,
            "n_atoms": int(len(reloaded)),
            "n_glycan_atoms": int(gly_mask.sum()),
            "n_hot_atoms": int(hot_mask.sum()),
            "n_bonds": n_bonds,
        }
    except ImportError:
        pass

    # Pure-Python fallback roundtrip check for CPU-only / unit-test environments
    cols: list[str] = []
    rows: list[dict[str, str]] = []
    in_loop = False
    for raw in txt.splitlines():
        s = raw.strip()
        if not s:
            continue
        if s == "loop_":
            in_loop = False
            cols = []
            continue
        if s.startswith("_atom_site."):
            in_loop = True
            cols.append(s.split(".", 1)[1].strip())
            continue
        if in_loop and (s.startswith("ATOM ") or s.startswith("HETATM ")):
            rows.append(dict(zip(cols, cc._split_cif_row(s))))
        elif in_loop and (s.startswith("#") or s.startswith("_")):
            in_loop = False

    a_rows = [r for r in rows if r["label_asym_id"] == "A"]
    b_rows = [r for r in rows if r["label_asym_id"] == "B"]
    g_rows = [r for r in rows if r["label_asym_id"] in set(cc.A3G3F_ALL_SUGAR_CHAINS)]
    res_ids = sorted({int(r["label_seq_id"]) for r in a_rows})
    if len(res_ids) != int(expected_n_crop_residues):
        raise AssertionError(f"Crop residues {len(res_ids)} != {expected_n_crop_residues}")
    if len(g_rows) != int(expected_n_glycan_atoms):
        raise AssertionError(f"Glycan heavy atoms {len(g_rows)} != {expected_n_glycan_atoms}")
    if len(b_rows) != 1:
        raise AssertionError(f"Expected 1 Chain B placeholder row, got {len(b_rows)}")
    seg_max = int(b_rows[0]["annotation_expsegmax_1_residue"])
    if len(res_ids) + len(g_rows) + seg_max > int(max_total_tokens):
        raise AssertionError(f"Token budget {len(res_ids) + len(g_rows) + seg_max} > {max_total_tokens}")
    hot_res = sorted({int(r["label_seq_id"]) for r in a_rows if r["condition_hotspot_1_atom"] == "True"})
    if hot_res != exp_hot:
        raise AssertionError(f"Hotspot residues {hot_res} != expected {exp_hot}")
    if any(r["condition_hotspot_1_atom"] == "True" for r in g_rows + b_rows):
        raise AssertionError("C_HOT leaked onto glycan or Chain B")
    if not all(r["condition_CoordinateGroup_1_atom"] == "1" for r in g_rows):
        raise AssertionError("Glycan atoms must have C_CRDGRP == 1")
    if not all(r["condition_index-group_1_token"] == "0" for r in a_rows + g_rows):
        raise AssertionError("C_IDXGRP must be 0 across covalently linked Chain A + glycans")
    if not all(r["condition_index-group_1_token"] == "1" for r in b_rows):
        raise AssertionError("C_IDXGRP must be 1 on Chain B")
    return {
        "backend": 0,
        "n_atoms": len(rows),
        "n_glycan_atoms": len(g_rows),
        "n_hot_atoms": sum(1 for r in a_rows if r["condition_hotspot_1_atom"] == "True"),
        "n_bonds": n_bonds,
    }


# ---------------- Arm-Aware Geometry, Clashes, BSA & Directed Terminus ----------------
def _anchor_exclude_ranges_for_arm(active_arm: str) -> tuple[tuple[int, int], ...]:
    if active_arm == ARM_V3B:
        return FB_S4S5_ANCHOR_RANGES
    if active_arm == ARM_V3F:
        return (FB_LCCL_RANGE,)
    raise ValueError(f"Unknown active_arm={active_arm!r}")


def _full_bare_clash_exclude_ranges_for_arm(active_arm: str) -> tuple[tuple[int, int], ...]:
    """Ranges excluded from rigid-apo `full_bare_model.cif` external clash check.

    In `V3B_S4S5` ONLY, excludes flexible disordered Sushi5 loop `630..669` (pLDDT 34.6-58.4)
    alongside rigid anchor `549..629 | 670..726` (loop clashes are instead enforced in every holo
    AF3 pose via `holo_loop_clash_25A == 0`). `V3F_LCCL` excludes only `LCCL 305..399`.
    """
    if active_arm == ARM_V3B:
        return FB_S4S5_FULL_BARE_EXCL_RANGES
    if active_arm == ARM_V3F:
        return (FB_LCCL_RANGE,)
    raise ValueError(f"Unknown active_arm={active_arm!r}")


def _directed_terminus_thresholds(active_arm: str) -> tuple[float, float, float]:
    """Return `(max_d_term_n624, min_d_term_n523, min_n523_minus_n624)` for `active_arm`."""
    if active_arm == ARM_V3B:
        return (V3B_MAX_D_TERM_N624, V3B_MIN_D_TERM_N523, V3B_MIN_N523_N624_MARGIN)
    if active_arm == ARM_V3F:
        return (V3F_MAX_D_TERM_N624, V3F_MIN_D_TERM_N523, V3F_MIN_N523_N624_MARGIN)
    raise ValueError(f"Unknown active_arm={active_arm!r}")


def align_binder_to_full_bare_by_anchor(
    holo_atoms: Sequence[Mapping[str, Any]],
    full_bare_atoms: Sequence[Mapping[str, Any]],
    *,
    active_arm: str,
) -> tuple[list[dict[str, Any]], float]:
    """Align Chain `B` into `full_bare_model.cif` frame via the active anchor (`Sushi4 549..611` or `LCCL 305..399`)."""
    a_atoms = [a for a in holo_atoms if str(a["chain"]) == "A" and str(a.get("group", "ATOM")).upper() == "ATOM"]
    b_atoms = [a for a in holo_atoms if str(a["chain"]) == "B" and str(a.get("group", "ATOM")).upper() == "ATOM"]
    if not a_atoms or not b_atoms:
        raise ValueError("Missing Chain A or B atoms in complex")

    ref_range = FB_S4_RANGE if active_arm == ARM_V3B else FB_LCCL_RANGE
    ref_nums = list(range(ref_range[0], ref_range[1] + 1))

    fb_res_comp: dict[int, str] = {}
    for a in full_bare_atoms:
        if str(a["chain"]) == "A":
            fb_res_comp.setdefault(int(a["resnum"]), str(a["comp"]).upper())
    ref_subseq = "".join(cc.AA3_TO_1.get(fb_res_comp[r], "X") for r in ref_nums)

    holo_res_comp: dict[int, str] = {}
    for a in a_atoms:
        holo_res_comp.setdefault(int(a["resnum"]), str(a["comp"]).upper())
    holo_ordered = sorted(holo_res_comp)
    holo_seq = "".join(cc.AA3_TO_1.get(holo_res_comp[r], "X") for r in holo_ordered)

    if set(ref_nums) <= set(holo_res_comp) and "".join(cc.AA3_TO_1.get(holo_res_comp[r], "X") for r in ref_nums) == ref_subseq:
        holo_ref_nums = ref_nums
    else:
        idx = holo_seq.find(ref_subseq)
        if idx < 0:
            raise ValueError(f"Anchor subsequence ({active_arm}, {ref_range}) not found in Chain A")
        holo_ref_nums = holo_ordered[idx : idx + len(ref_subseq)]

    holo_ca = {int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64) for a in a_atoms if str(a["atom"]).strip() == "CA"}
    fb_ca = {
        int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64)
        for a in full_bare_atoms
        if str(a["chain"]) == "A" and str(a["atom"]).strip() == "CA"
    }
    pairs = [(h_r, f_r) for h_r, f_r in zip(holo_ref_nums, ref_nums) if h_r in holo_ca and f_r in fb_ca]
    if len(pairs) < 3:
        raise ValueError(f"Insufficient matched CA pairs ({len(pairs)}) for anchor alignment ({active_arm})")

    rot, trans, rmsd = cc.kabsch_align(
        np.asarray([holo_ca[p[0]] for p in pairs], dtype=np.float64),
        np.asarray([fb_ca[p[1]] for p in pairs], dtype=np.float64),
    )
    b_hv = np.asarray([a["xyz"] for a in b_atoms], dtype=np.float64)
    b_al = b_hv @ rot + trans
    return [dict(a, xyz=b_al[i]) for i, a in enumerate(b_atoms)], round(float(rmsd), 4)


def compute_v3b_full_bare_clashes(
    holo_atoms: Sequence[Mapping[str, Any]],
    b_al_atoms: Sequence[Mapping[str, Any]],
    full_bare_atoms: Sequence[Mapping[str, Any]],
    *,
    active_arm: str,
    hv_cutoff: float = 3.0,
    severe_cutoff: float = 2.5,
    intra_severe_cutoff: float = 2.2,
) -> dict[str, int]:
    """Compute anchor-excluded `full_bare_clash_3A`/`25A` + `< 2.2 A` intra-anchor overlap in holo frame."""
    excl_ranges = _full_bare_clash_exclude_ranges_for_arm(active_arm)
    anc_fb_set = {r for lo, hi in excl_ranges for r in range(lo, hi + 1)}
    non_anc_fb = np.asarray(
        [
            a["xyz"]
            for a in full_bare_atoms
            if not (str(a["chain"]) == "A" and int(a["resnum"]) in anc_fb_set)
        ],
        dtype=np.float64,
    )
    b_al_xyz = np.asarray([a["xyz"] for a in b_al_atoms], dtype=np.float64)
    ext_30 = cc.pair_clash_count(b_al_xyz, non_anc_fb, cutoff=float(hv_cutoff))
    ext_25 = cc.pair_clash_count(b_al_xyz, non_anc_fb, cutoff=float(severe_cutoff))

    a_holo_xyz = np.asarray(
        [a["xyz"] for a in holo_atoms if str(a["chain"]) == "A" and str(a.get("group", "ATOM")).upper() == "ATOM"],
        dtype=np.float64,
    )
    b_holo_xyz = np.asarray(
        [a["xyz"] for a in holo_atoms if str(a["chain"]) == "B" and str(a.get("group", "ATOM")).upper() == "ATOM"],
        dtype=np.float64,
    )
    intra_sev = cc.pair_clash_count(b_holo_xyz, a_holo_xyz, cutoff=float(intra_severe_cutoff))
    return {
        "full_bare_clash_3A": int(ext_30 + intra_sev),
        "full_bare_clash_25A": int(ext_25 + intra_sev),
        "full_bare_ext_clash_3A": int(ext_30),
        "intra_anchor_clash_22A": int(intra_sev),
        "full_bare_0clash_ok": int((ext_30 + intra_sev) == 0),
    }


def evaluate_v3b_geometry_in_full_bare(
    holo_atoms: Sequence[Mapping[str, Any]],
    full_bare_atoms: Sequence[Mapping[str, Any]],
    arm2_a3g3f_atoms: Sequence[Mapping[str, Any]],
    *,
    active_arm: str,
    hv_cutoff: float = 3.0,
    max_d_term_n624: float | None = None,
    min_d_term_n523: float | None = None,
    min_term_rasa: float = MIN_TERM_RASA,
    v3f_n624_margin: float | None = None,
    min_n523_n624_margin: float | None = None,
) -> dict[str, Any]:
    """Arm-aware anchor alignment onto `full_bare` + anchor-excluded clashes + 12-sugar clearance + BSA + directed terminus."""
    def_max_n624, def_min_n523, def_margin = _directed_terminus_thresholds(active_arm)
    eff_max_n624 = float(def_max_n624 if max_d_term_n624 is None else max_d_term_n624)
    eff_min_n523 = float(def_min_n523 if min_d_term_n523 is None else min_d_term_n523)
    if min_n523_n624_margin is not None:
        eff_min_margin = float(min_n523_n624_margin)
    elif v3f_n624_margin is not None and active_arm == ARM_V3F:
        eff_min_margin = float(v3f_n624_margin)
    else:
        eff_min_margin = float(def_margin)
    b_al_atoms, align_rmsd = align_binder_to_full_bare_by_anchor(
        holo_atoms, full_bare_atoms, active_arm=active_arm
    )
    b_al = np.asarray([a["xyz"] for a in b_al_atoms], dtype=np.float64)
    clashes = compute_v3b_full_bare_clashes(
        holo_atoms, b_al_atoms, full_bare_atoms, active_arm=active_arm, hv_cutoff=hv_cutoff
    )

    # Project all 12 A3G3F sugars from arm2_a3g3f_model.cif into full_bare frame via Sushi4 CA alignment
    fb_ca = {
        int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64)
        for a in full_bare_atoms
        if str(a["chain"]) == "A" and str(a["atom"]).strip() == "CA"
    }
    arm2_s4_ca = {
        int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64)
        for a in arm2_a3g3f_atoms
        if str(a["chain"]) == "A" and str(a["atom"]).strip() == "CA" and cc.ARM2_S4_RANGE[0] <= int(a["resnum"]) <= cc.ARM2_S4_RANGE[1]
    }
    rot_g, trans_g, _ = cc.kabsch_align(
        np.asarray([arm2_s4_ca[r] for r in range(cc.ARM2_S4_RANGE[0], cc.ARM2_S4_RANGE[1] + 1)], dtype=np.float64),
        np.asarray([fb_ca[r] for r in range(FB_S4_RANGE[0], FB_S4_RANGE[1] + 1)], dtype=np.float64),
    )
    gly_hv = np.asarray(
        [a["xyz"] for a in arm2_a3g3f_atoms if str(a["chain"]) in set(cc.A3G3F_ALL_SUGAR_CHAINS)],
        dtype=np.float64,
    )
    gly_fb = gly_hv @ rot_g + trans_g
    gly_cent_fb = gly_fb.mean(axis=0)
    gly_clash_3a = cc.pair_clash_count(b_al, gly_fb, cutoff=float(hv_cutoff))

    nd2_pts = [
        a["xyz"]
        for a in full_bare_atoms
        if str(a["chain"]) == "A" and int(a["resnum"]) == FB_N624_POS and str(a["atom"]).strip() == "ND2"
    ]
    n624_nd2 = np.asarray(nd2_pts[0], dtype=np.float64)
    min_dist_n624 = float(np.linalg.norm(b_al - n624_nd2[None, :], axis=1).min())
    n523_ca = fb_ca[FB_N523_POS]

    # Arm-specific BSA on full_bare anchor domains
    if active_arm == ARM_V3B:
        anchor_bsa = v3.compute_anchor_bsa_total(b_al_atoms, full_bare_atoms, anchor_ranges=FB_S4S5_ANCHOR_RANGES)
        sushi4_bsa = cc.compute_m2_sushi4_bsa(b_al_atoms, full_bare_atoms, sushi4_range=FB_S4_RANGE)
        sushi5_core_bsa = v3.compute_anchor_bsa_total(b_al_atoms, full_bare_atoms, anchor_ranges=FB_S5_CORE_RANGES)
        lccl_bsa = 0.0
    else:
        lccl_bsa = v3.compute_anchor_bsa_total(b_al_atoms, full_bare_atoms, anchor_ranges=(FB_LCCL_RANGE,))
        anchor_bsa = lccl_bsa
        sushi4_bsa = 0.0
        sushi5_core_bsa = 0.0

    # Directed terminus RASA & distances (N624 glycan centroid vs N523 CA)
    b_els = [str(a.get("el") or "C") for a in b_al_atoms]
    fb_coords_all = np.asarray([a["xyz"] for a in full_bare_atoms], dtype=np.float64)
    near_mask = np.linalg.norm(fb_coords_all[:, None, :] - b_al[None, :, :], axis=-1).min(axis=1) <= 12.0
    fb_near = fb_coords_all[near_mask]
    fb_near_els = [str(full_bare_atoms[i].get("el") or "C") for i in np.where(near_mask)[0].tolist()]

    sasa_cpx = cc.shrake_rupley_atom_sasa(np.vstack([b_al, fb_near]), b_els + fb_near_els)[: len(b_al)]
    sasa_ref_max = 160.0
    b_resnums = sorted({int(a["resnum"]) for a in b_al_atoms})
    term_stats: dict[str, dict[str, Any]] = {}
    for label, rnum in (("N", b_resnums[0]), ("C", b_resnums[-1])):
        idxs = [i for i, a in enumerate(b_al_atoms) if int(a["resnum"]) == rnum]
        ca_pts = [b_al_atoms[i]["xyz"] for i in idxs if str(b_al_atoms[i]["atom"]).strip() == "CA"]
        term_ca = np.asarray(ca_pts[0] if ca_pts else b_al_atoms[idxs[0]]["xyz"], dtype=np.float64)
        rasa_cpx = min(1.0, float(sasa_cpx[idxs].sum()) / sasa_ref_max)
        d_n624 = float(np.linalg.norm(term_ca - gly_cent_fb))
        d_n523 = float(np.linalg.norm(term_ca - n523_ca))
        margin = d_n523 - d_n624
        margin_ok = margin >= eff_min_margin
        term_ok = int(
            rasa_cpx >= float(min_term_rasa)
            and d_n624 <= eff_max_n624
            and d_n523 >= eff_min_n523
            and margin_ok
        )
        term_tier1 = int(term_ok == 1 and d_n624 <= V3B_TIER1_D_TERM_N624)
        term_stats[label] = {
            "term_rasa_complex": round(rasa_cpx, 4),
            "d_term_n624_glycent": round(d_n624, 4),
            "d_term_n523_ca": round(d_n523, 4),
            "d_term_n523_minus_n624": round(margin, 4),
            "directed_term_ok": term_ok,
            "directed_term_tier1": term_tier1,
        }

    best_term = min(
        ("N", "C"),
        key=lambda t: (
            -term_stats[t]["directed_term_ok"],
            -term_stats[t]["directed_term_tier1"],
            -(1 if term_stats[t]["d_term_n523_ca"] >= eff_min_n523 else 0),
            term_stats[t]["d_term_n624_glycent"],
        ),
    )
    bs = term_stats[best_term]
    return {
        **clashes,
        "anchor_align_rmsd": align_rmsd,
        "a3g3f_glycan_clash_3A": int(gly_clash_3a),
        "min_dist_n624_nd2": round(min_dist_n624, 4),
        "anchor_bsa": round(float(anchor_bsa), 2),
        "sushi4_bsa": round(float(sushi4_bsa), 2),
        "sushi5_core_bsa": round(float(sushi5_core_bsa), 2),
        "lccl_bsa": round(float(lccl_bsa), 2),
        "best_fusion_term": best_term,
        "term_rasa_complex": bs["term_rasa_complex"],
        "d_term_n624_glycent": bs["d_term_n624_glycent"],
        "d_term_glycent": bs["d_term_n624_glycent"],
        "d_term_n523_ca": bs["d_term_n523_ca"],
        "d_term_n523_minus_n624": bs["d_term_n523_minus_n624"],
        "directed_term_ok": bs["directed_term_ok"],
        "directed_term_tier1": bs["directed_term_tier1"],
        "_b_al_atoms": b_al_atoms,
    }


def write_full_bare_mapped_complex_pdb(
    full_bare_atoms: Sequence[Mapping[str, Any]],
    b_al_atoms: Sequence[Mapping[str, Any]],
    out_pdb: Path,
    *,
    context_range: tuple[int, int] = FB_REGLYCO_CONTEXT_RANGE,
) -> Path:
    """Write `full_bare`-mapped complex PDB (`Chain A = 305..726`, `Chain B = anchor-aligned binder`) for CPU ReGlyco.

    Because `Chain A` spans contiguous `fb 305..726` containing the unique `CTTNGT` sequon (`fb 599`),
    `reglyco_score.py --auto-uniprot-624` computes offset `+25` and maps BOTH `A:624` (`fb 599`) AND
    `A:523` (`fb 498`) identically for both `V3B_S4S5` and `V3F_LCCL`.
    """
    lo, hi = int(context_range[0]), int(context_range[1])
    a_ctx = [
        a
        for a in full_bare_atoms
        if str(a["chain"]) == "A"
        and str(a.get("group", "ATOM")).upper() == "ATOM"
        and lo <= int(a["resnum"]) <= hi
    ]
    lines: list[str] = []
    serial = 1
    for ch, ch_atoms in (("A", a_ctx), ("B", b_al_atoms)):
        if not ch_atoms:
            continue
        last_comp, last_res = "UNK", 1
        for a in ch_atoms:
            last_comp = str(a["comp"]).strip()[:3]
            last_res = int(a["resnum"])
            lines.append(
                cc.format_pdb_line(
                    serial=serial,
                    atom_name=a["atom"],
                    res_name=a["comp"],
                    chain_id=ch,
                    res_seq=last_res,
                    xyz=a["xyz"],
                    element=a["el"],
                    record="ATOM",
                )
            )
            serial += 1
        lines.append(f"TER   {serial:5d}      {last_comp:>3s} {ch}{last_res:4d}")
        serial += 1
    lines.append("END")
    out_pdb = Path(out_pdb)
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_pdb


def score_v3b_af3_contacts(
    cif_path: Path,
    *,
    fb_start: int,
    binder_chain: str = "B",
    target_chain: str = "A",
    cutoff: float = 4.5,
    holo_loop_clash_cutoff: float = 2.5,
) -> dict[str, int]:
    """Count binder heavy-atom contacts (`<= cutoff`) against `Sushi4`, `Sushi5_core`, `LCCL`, `CTLD`, sugars + `< 2.5 A` holo `630..669` loop clashes."""
    atoms = cc.parse_struct_heavy_atoms(Path(cif_path))
    b_xyz = np.asarray(
        [a["xyz"] for a in atoms if str(a["chain"]) == binder_chain and str(a.get("group", "ATOM")).upper() == "ATOM"],
        dtype=np.float64,
    )
    a_atoms = [a for a in atoms if str(a["chain"]) == target_chain and str(a.get("group", "ATOM")).upper() == "ATOM"]
    fb_off = int(fb_start) - 1

    def _dom_xyz(ranges: Sequence[tuple[int, int]]) -> np.ndarray:
        pts = [
            a["xyz"]
            for a in a_atoms
            if any(lo <= (int(a["resnum"]) + fb_off) <= hi for lo, hi in ranges)
        ]
        return np.asarray(pts, dtype=np.float64) if pts else np.zeros((0, 3), dtype=np.float64)

    def _hits(p1: np.ndarray, p2: np.ndarray) -> int:
        if len(p1) == 0 or len(p2) == 0:
            return 0
        dm = np.linalg.norm(p1[:, None, :] - p2[None, :, :], axis=-1)
        return int(np.sum(dm.min(axis=1) <= float(cutoff)))

    s4_xyz = _dom_xyz((FB_S4_RANGE,))
    s5c_xyz = _dom_xyz(FB_S5_CORE_RANGES)
    s5_loop_xyz = _dom_xyz((FB_S5_DISORDERED_LOOP_RANGE,))
    lccl_xyz = _dom_xyz((FB_LCCL_RANGE,))
    ctld_xyz = _dom_xyz((FB_CTLD_RANGE,))
    gly_pts = [a["xyz"] for a in atoms if str(a["chain"]) in set(cc.A3G3F_ALL_SUGAR_CHAINS)]
    gly_xyz = np.asarray(gly_pts, dtype=np.float64) if gly_pts else np.zeros((0, 3), dtype=np.float64)

    return {
        "m2_sushi4_c45": _hits(b_xyz, s4_xyz),
        "m2_sushi5c_c45": _hits(b_xyz, s5c_xyz),
        "m2_lccl_c45": _hits(b_xyz, lccl_xyz),
        "fusion_ctld_c45": _hits(b_xyz, ctld_xyz),
        "glycan_c45": _hits(b_xyz, gly_xyz),
        "holo_loop_clash_25A": int(cc.pair_clash_count(b_xyz, s5_loop_xyz, cutoff=float(holo_loop_clash_cutoff))),
    }


# ---------------- Gate Evaluators ----------------
def evaluate_v3b_pre_mpnn_gates(
    ev: Mapping[str, Any],
    glob: Mapping[str, Any],
    *,
    active_arm: str,
) -> dict[str, int]:
    """Evaluate §2 Step-1 pre-MPNN biophysical gates & Step-1 breaker (`align<=1.0, fb3<=2, gly3==0, glob==1, bsa>=1000`)."""
    glob_ok = int(glob.get("globularity_ok", 0))
    align_ok = int(_as_float(ev.get("anchor_align_rmsd"), 99.9) <= MAX_ANCHOR_ALIGN_RMSD)
    fb_ok = int(
        _as_int(ev.get("full_bare_clash_25A"), 999) == 0
        and _as_int(ev.get("full_bare_clash_3A"), 999) <= 2
    )
    gly_ok = int(
        _as_int(ev.get("a3g3f_glycan_clash_3A"), 999) == 0
        and _as_float(ev.get("min_dist_n624_nd2"), 0.0) >= 8.0
    )
    anc_bsa = _as_float(ev.get("anchor_bsa"))
    if active_arm == ARM_V3B:
        bsa_ok = int(
            anc_bsa >= 1200.0
            and _as_float(ev.get("sushi4_bsa")) >= 450.0
            and _as_float(ev.get("sushi5_core_bsa")) >= 300.0
        )
    else:
        bsa_ok = int(_as_float(ev.get("lccl_bsa", anc_bsa)) >= 1100.0)
    term_ok = int(ev.get("directed_term_ok", 0))
    strict_pass = int(
        glob_ok == 1 and align_ok == 1 and fb_ok == 1 and gly_ok == 1 and bsa_ok == 1 and term_ok == 1
    )
    cb_pass = int(
        align_ok == 1
        and _as_int(ev.get("full_bare_clash_3A"), 999) <= 2
        and _as_int(ev.get("a3g3f_glycan_clash_3A"), 999) == 0
        and glob_ok == 1
        and anc_bsa >= 1000.0
    )
    return {
        "anchor_align_ok": align_ok,
        "anchor_bsa_ok": bsa_ok,
        "full_bare_ok": fb_ok,
        "glycan_clear_ok": gly_ok,
        "m2_v3b_gates_pass": strict_pass,
        "step1_cb_pass": cb_pass,
    }


def evaluate_v3b_primary_triage(row: Mapping[str, Any], *, active_arm: str) -> int:
    """Evaluate §2 Step-3 primary rigid-target screen (including `holo_loop_clash_25A == 0`)."""
    ip = _as_float(row.get("primary_ipTM"))
    ipsae = _as_float(row.get("primary_ipSAE"))
    loop_ok = _as_int(row.get("holo_loop_clash_25A"), 0) == 0
    if active_arm == ARM_V3B:
        return int(
            ip >= 0.60
            and ipsae >= 0.25
            and _as_int(row.get("m2_sushi4_c45")) >= 10
            and _as_int(row.get("m2_sushi5c_c45")) >= 6
            and loop_ok
        )
    return int(ip >= 0.65 and ipsae >= 0.30 and _as_int(row.get("m2_lccl_c45")) >= 15 and loop_ok)


def evaluate_v3b_ctld_triage(row: Mapping[str, Any]) -> dict[str, int]:
    """Evaluate §2 Step-3 CTLD-competition screen & Step-3 circuit breaker."""
    c_ip = _as_float(row.get("ctld_comp_ipTM"))
    ctld = _as_int(row.get("fusion_ctld_c45"), 999)
    fb3 = _as_int(row.get("full_bare_clash_3A"), 999)
    loop25 = _as_int(row.get("holo_loop_clash_25A"), 0)
    raw_align = row.get("anchor_align_rmsd")
    align_ok = True if raw_align in (None, "") else (_as_float(raw_align, 99.9) <= MAX_ANCHOR_ALIGN_RMSD)
    raw_pae = row.get("ctld_comp_iface_pae")
    iface_pae_ok = True if raw_pae in (None, "") else (_as_float(raw_pae, 99.9) <= MAX_CTLD_IFACE_PAE)
    return {
        "ctld_triage_pass": int(c_ip >= 0.55 and ctld == 0 and fb3 <= 5 and loop25 == 0 and align_ok and iface_pae_ok),
        "step3_cb_pass": int(c_ip >= 0.45 and ctld == 0 and loop25 == 0 and align_ok),
    }


def evaluate_m2_v3b_pass(row: Mapping[str, Any], *, require_reglyco: bool = True) -> int:
    """Evaluate all §3 Track A-v3B hard per-candidate promotion gates for `V3B_S4S5` or `V3F_LCCL`."""
    if _as_int(row.get("is_ctl")) == 1:
        return 0
    arm = str(row.get("active_arm") or ARM_V3B).strip().upper()
    max_d_n624, min_d_n523, min_margin = _directed_terminus_thresholds(arm)
    d_n624 = _as_float(row.get("d_term_n624_glycent"), 99.0)
    d_n523 = _as_float(row.get("d_term_n523_ca"), 0.0)
    if arm == ARM_V3F:
        contact_ok = _as_int(row.get("m2_lccl_c45")) >= 15
    else:
        contact_ok = _as_int(row.get("m2_sushi4_c45")) >= 10 and _as_int(row.get("m2_sushi5c_c45")) >= 6
    term_ok = (
        d_n624 <= max_d_n624
        and d_n523 >= min_d_n523
        and (d_n523 - d_n624) >= min_margin
    )
    raw_rasa = row.get("term_rasa_complex")
    if raw_rasa not in (None, ""):
        term_ok = term_ok and (_as_float(raw_rasa, 0.0) >= MIN_TERM_RASA)

    raw_align = row.get("anchor_align_rmsd")
    align_ok = True if raw_align in (None, "") else (_as_float(raw_align, 99.9) <= MAX_ANCHOR_ALIGN_RMSD)
    raw_align_3s = row.get("anchor_align_rmsd_3seed_max")
    if raw_align_3s not in (None, ""):
        align_ok = align_ok and (_as_float(raw_align_3s, 99.9) <= MAX_ANCHOR_ALIGN_RMSD)

    raw_ctld_pae = row.get("ctld_comp_iface_pae")
    ctld_pae_ok = True if raw_ctld_pae in (None, "") else (_as_float(raw_ctld_pae, 99.9) <= MAX_CTLD_IFACE_PAE)

    reg_ok = True
    if require_reglyco:
        reg_ok = (
            _as_float(row.get("reglyco_n624_accept"), 0.0) >= 0.80
            and _as_float(row.get("reglyco_n523_accept"), 0.0) >= 0.90
        )

    return int(
        _as_float(row.get("primary_ipTM")) >= 0.70
        and _as_float(row.get("ipSAE")) >= 0.35
        and _as_float(row.get("ctld_comp_ipTM")) >= 0.70
        and ctld_pae_ok
        and _as_float(row.get("glyco_3seed_mean_ipTM")) >= 0.70
        and _as_float(row.get("glyco_3seed_min_ipTM")) >= 0.65
        and contact_ok
        and align_ok
        and _as_int(row.get("fusion_ctld_c45"), 999) == 0
        and _as_int(row.get("fusion_ctld_c45_3seed_max", row.get("fusion_ctld_c45")), 999) == 0
        and _as_int(row.get("full_bare_clash_3A"), 999) == 0
        and _as_int(row.get("full_bare_clash_3A_3seed_max", row.get("full_bare_clash_3A")), 999) == 0
        and _as_int(row.get("a3g3f_glycan_clash_3A"), 999) == 0
        and _as_int(row.get("a3g3f_glycan_clash_3A_3seed_max", row.get("a3g3f_glycan_clash_3A")), 999) == 0
        and _as_int(row.get("holo_loop_clash_25A"), 0) == 0
        and _as_int(row.get("holo_loop_clash_25A_3seed_max", row.get("holo_loop_clash_25A")), 0) == 0
        and _as_float(row.get("anchor_bsa")) >= 1100.0
        and _as_float(row.get("binder_pLDDT")) >= 80.0
        and _as_float(row.get("apo_pLDDT")) >= 75.0
        and _as_float(row.get("apo_ca_rmsd"), 99.0) <= 2.0
        and _as_int(row.get("apo_monomer_ok")) == 1
        and _as_float(row.get("homodimer_ipTM"), 1.0) < 0.25
        and _as_int(row.get("globularity_ok")) == 1
        and _as_float(row.get("rg_norm"), 99.0) <= 2.70
        and _as_int(row.get("n_ss_segments"), 0) >= 2
        and _as_float(row.get("max_single_helix_frac"), 1.0) <= 0.55
        and term_ok
        and _as_int(row.get("cys_cnt"), 1) == 0
        and _as_int(row.get("pro_cnt"), 1) == 0
        and _as_int(row.get("sequon_cnt"), 1) == 0
        and reg_ok
    )


def build_m2_v3b_promoted_table(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Build §3 promoted TSV: passing candidates (Tier-1 <=28 A prioritized, deduped by seq & BB) + all `is_ctl=1`."""
    cands = [dict(r) for r in rows if _as_int(r.get("is_ctl")) != 1]
    ctls = [dict(r) for r in rows if _as_int(r.get("is_ctl")) == 1]
    cands.sort(
        key=lambda r: (
            -_as_int(r.get("m2_v3b_pass")),
            -int(_as_float(r.get("d_term_n624_glycent"), 99.0) <= V3B_TIER1_D_TERM_N624),
            -_as_float(r.get("glyco_3seed_mean_ipTM")),
            -_as_float(r.get("ctld_comp_ipTM")),
            -_as_float(r.get("primary_ipTM")),
            _as_int(r.get("full_bare_clash_3A"), 999),
            str(r.get("design_id") or ""),
        )
    )
    promoted: list[dict[str, Any]] = []
    seen_seqs: set[str] = set()
    seen_bbs: set[str] = set()
    for r in cands:
        if _as_int(r.get("m2_v3b_pass")) != 1:
            continue
        seq = str(r.get("sequence") or "").strip().upper()
        bb = str(r.get("parent_backbone_id") or "").strip()
        if (seq and seq in seen_seqs) or (bb and bb in seen_bbs):
            continue
        if seq:
            seen_seqs.add(seq)
        if bb:
            seen_bbs.add(bb)
        promoted.append(r)
    promoted.extend(ctls)
    return promoted


def _resolve_active_arm(run: Path, force_arm: str | None = None) -> str:
    if force_arm:
        arm = str(force_arm).strip().upper()
        if arm not in (ARM_V3B, ARM_V3F):
            raise ValueError(f"Unsupported --force-arm {force_arm!r}")
        return arm
    router_p = run / "v3b" / "step0_router.json"
    if not router_p.exists():
        raise FileNotFoundError(f"Missing {router_p}; run stage_v3b_step0_router first or pass --force-arm")
    data = json.loads(router_p.read_text(encoding="utf-8"))
    arm = str(data.get("active_arm") or "").strip().upper()
    if arm not in (ARM_V3B, ARM_V3F):
        raise ValueError(f"Invalid active_arm={arm!r} in {router_p}")
    return arm


def _run_rfd4_v3b(
    *,
    spec_yaml: Path,
    out_base: Path,
    arm_tag: str,
    num_replicates: int,
    batch_size: int,
    seed: int,
    rfd4_gen: str,
    rfd4_dir: str,
    rfd4_data: str,
) -> list[Path]:
    """Run RFD4-Proteina v0.0.3 with distinct `_bs{bs}` `run_name_` OOM fallback; raise on `0` CIFs."""
    gen_dir = out_base / f"gen_rfd4_{arm_tag}"
    gen_bs1_dir = out_base / f"gen_rfd4_{arm_tag}_bs1"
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

    if len(existing_cifs) >= int(num_replicates):
        LOG.info(
            "Reusing %d existing RFD4 CIFs for [%s] from %s (skipping rfd4-generate)",
            len(existing_cifs),
            arm_tag,
            chosen_dir,
        )
    else:
        bs_trials = [int(batch_size)] if int(batch_size) == 1 else [int(batch_size), 1]
        for bs in bs_trials:
            out_sub = gen_dir if bs == int(batch_size) else gen_bs1_dir
            out_sub.mkdir(parents=True, exist_ok=True)
            cmd = [
                str(rfd4_gen),
                f"inputs={spec_yaml}",
                f"num_replicates={int(num_replicates)}",
                f"batch_size={min(bs, int(num_replicates))}",
                f"seed={int(seed)}",
                f"run_name_=w10_m2v3b_{arm_tag}_bs{bs}",
                f"out_dir={out_sub}",
                "recycle_strategy=thinking_medium",
                "compile_lengths=null",
                "~metrics",
            ]
            LOG.info("Running RFD4 Track A-v3B [%s, bs=%d]: %s", arm_tag, bs, " ".join(cmd))
            env = os.environ.copy()
            env.update({"DATA_PATH": str(rfd4_data), "WANDB_MODE": "disabled"})
            proc = subprocess.run(cmd, cwd=str(rfd4_dir), env=env, text=True, capture_output=True)
            (out_base / f"rfd4_{arm_tag}_bs{bs}.log").write_text(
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
                    f"RFD4 A-v3B [{arm_tag}] failed (rc={proc.returncode}): {(proc.stderr or '')[-1500:]}"
                )
            LOG.warning("RFD4 A-v3B [%s] OOM at batch_size=%d; retrying bs=1 with distinct run_name_", arm_tag, bs)

    cifs = sorted((chosen_dir / "inference_samples").rglob("*_generated.cif"))
    if not cifs:
        raise RuntimeError(f"RFD4 A-v3B [{arm_tag}] produced 0 *_generated.cif files under {chosen_dir}")
    return cifs


# ---------------- Stage Implementations ----------------
def cmd_dry_check(args: argparse.Namespace) -> int:
    """CPU-only verification of both Track A-v3B arms (`V3B_S4S5` & `V3F_LCCL`) token budgets & constants."""
    print("=== Wave 10 Track A-v3B Dry-Run Check (Step-0 Gated V3-B -> Auto-Fallback V3-F) ===")
    tok_v3b = 120 + 146 + int(args.p4_seg_max)
    tok_v3f = 144 + 146 + int(args.lccl_seg_max)
    if tok_v3b > 384 or tok_v3f > 384:
        raise ValueError(f"Token budget exceeded: V3B={tok_v3b}, V3F={tok_v3f}")
    print(f"  [V3B_S4S5] 120 aa + 146 A3G3F + {args.p4_seg_min}-{args.p4_seg_max} aa = {tok_v3b} <= 384 tok (seed={args.v3b_seed})")
    print(f"  [V3F_LCCL] 144 aa + 146 A3G3F + {args.lccl_seg_min}-{args.lccl_seg_max} aa = {tok_v3f} <= 384 tok (seed={args.v3f_seed})")
    print(f"  [Step-0 Constructs] 549..726 (178 aa, 8 Cys, 4 SS) & 411..726 (316 aa, 14 Cys, 7 SS, cut BEFORE C727)")
    print("DRY CHECK PASSED")
    return 0


def cmd_stage_v3b_step0_router(args: argparse.Namespace, *, runner: Any | None = None) -> int:
    """Step 0 (`~30 s`): Apo AF3 rigidity gate on `549..726` & `411..726` -> routes to `V3B_S4S5` or `V3F_LCCL`."""
    run = Path(args.run)
    v3b_dir = run / "v3b"
    step0_dir = v3b_dir / "step0_apo"
    step0_dir.mkdir(parents=True, exist_ok=True)

    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    s178_seq, s178_msa = slice_factor_c_msa(
        Path(args.full_bare_json),
        fb_start=S4S5_178_SPAN[0],
        fb_end=S4S5_178_SPAN[1],
        expected_cys=S4S5_178_SPAN[3],
        n624_pos_1based=S4S5_178_N624_POS,
    )
    s316_seq, s316_msa = slice_factor_c_msa(
        Path(args.full_bare_json),
        fb_start=CTLDS4S5_316_SPAN[0],
        fb_end=CTLDS4S5_316_SPAN[1],
        expected_cys=CTLDS4S5_316_SPAN[3],
        n523_pos_1based=CTLDS4S5_316_N523_POS,
        n624_pos_1based=CTLDS4S5_316_N624_POS,
    )

    if runner is None:
        runner = hall_pred.AF3HotRunner(
            jax_cache_dir=args.jax_cache_dir,
            num_recycles=3,
            num_diffusion_samples=1,
            flash_attention="triton",
            buckets=(256, 384),
        )

    jn178 = "s4s5_549_726_apo_s1"
    pl178 = v3.build_target_307_apo_af3_json(name=jn178, target_seq=s178_seq, target_msa_fields=s178_msa, seed=1)
    cp178, _, cf178 = rec._run_or_load_af3(runner, step0_dir, jn178, pl178)
    ev178 = evaluate_s4_s5c_rigidity(cp178, full_bare_atoms, fb_start=S4S5_178_SPAN[0], confidences=cf178)

    jn316 = "ctld_s4s5_411_726_apo_s1"
    pl316 = v3.build_target_307_apo_af3_json(name=jn316, target_seq=s316_seq, target_msa_fields=s316_msa, seed=1)
    cp316, _, cf316 = rec._run_or_load_af3(runner, step0_dir, jn316, pl316)
    ev316 = evaluate_s4_s5c_rigidity(cp316, full_bare_atoms, fb_start=CTLDS4S5_316_SPAN[0], confidences=cf316)

    decision = route_step0_active_arm(
        ev178,
        ev316,
        max_rmsd=float(args.step0_max_rmsd),
        min_contact_recall=float(args.step0_min_contact_recall),
    )
    if args.force_arm:
        decision["forced_arm"] = str(args.force_arm).strip().upper()
        decision["active_arm"] = decision["forced_arm"]
    _write_json(v3b_dir / "step0_router.json", decision)
    LOG.info(
        "Step 0 Router [%s]: active_arm=%s (549..726 rmsd=%.4f recall=%.4f; 411..726 rmsd=%.4f recall=%.4f) %s",
        decision["routing_tag"],
        decision["active_arm"],
        ev178["s4_s5c_ca_rmsd"],
        ev178["contact_recall"],
        ev316["s4_s5c_ca_rmsd"],
        ev316["contact_recall"],
        decision["reason"],
    )
    return 0


def _resolve_p4_hotspots(args: argparse.Namespace) -> tuple[int, ...]:
    """Return Pocket #4 hotspots for `wave1` (default) or `wave2` (`715 -> 589 SER614`)."""
    preset = str(getattr(args, "p4_hotspot_preset", "wave1") or "wave1").strip().lower()
    if bool(getattr(args, "p4_wave2_hotspots", False)) or preset == "wave2":
        return prep_m2.POCKET4_WAVE2_HOTSPOTS_FULL_BARE
    return prep_m2.POCKET4_HOTSPOTS_FULL_BARE


def sort_v3b_pre_mpnn_gate_rows(
    gate_rows: Sequence[Mapping[str, Any]],
    *,
    active_arm: str,
) -> list[dict[str, Any]]:
    """Rank pre-MPNN BBs strictly by `step1_cb_pass`, then `directed_term_ok` (Tier-1 <=28 A first), then high-BSA tier (`anchor>=1350 & s4>=550`), then descending `anchor_bsa`."""
    rows = [dict(x) for x in gate_rows]

    def _key(x: Mapping[str, Any]) -> tuple[Any, ...]:
        cb = _as_int(x.get("step1_cb_pass"), 0)
        d_ok = _as_int(x.get("directed_term_ok"), 0)
        d624 = _as_float(x.get("d_term_n624_glycent"), 99.0)
        tier1 = _as_int(x.get("directed_term_tier1"), int(d_ok == 1 and d624 <= V3B_TIER1_D_TERM_N624))
        anc_bsa = _as_float(x.get("anchor_bsa"), 0.0)
        if active_arm == ARM_V3B:
            hi_bsa = int(anc_bsa >= 1350.0 and _as_float(x.get("sushi4_bsa"), 0.0) >= 550.0)
        else:
            hi_bsa = int(anc_bsa >= 1350.0)
        return (
            -cb,
            -d_ok,
            -tier1,
            -hi_bsa,
            -anc_bsa,
            -_as_int(x.get("m2_v3b_gates_pass"), 0),
            _as_int(x.get("full_bare_clash_3A"), 999),
            _as_int(x.get("a3g3f_glycan_clash_3A"), 999),
            d624,
            str(x.get("design_id") or ""),
        )

    rows.sort(key=_key)
    return rows


def _mpnn_batch_plan(n_samples: int) -> tuple[int, int]:
    """Return `(batch_size, number_of_batches)` producing `>= n_samples` (exact for 1..4, 6, 8, 9, 10, 12)."""
    n = max(1, int(n_samples))
    if n <= 4:
        return (n, 1)
    if n % 4 == 0:
        return (4, n // 4)
    if n % 3 == 0:
        return (3, n // 3)
    if n % 2 == 0:
        return (2, n // 2)
    return (4, (n + 3) // 4)


def _run_vanilla_protein_mpnn(
    *,
    mpnn_py: Path,
    mpnn_dir: Path,
    pdb_path: Path,
    out_dir: Path,
    binder_len: int,
    seed: int,
    bias_aa: str = "C:-100,P:-100,A:-0.5",
    n_samples: int = 6,
    temperature: float = 0.1,
    protein_ckpt: Path | str = DEFAULT_VANILLA_MPNN_CKPT,
    sc_ckpt: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Run vanilla ProteinMPNN (`--model_type protein_mpnn`) via LigandMPNN `run.py` with stale-cache refresh."""
    batch_sz, n_batches = _mpnn_batch_plan(n_samples)
    expected_min = batch_sz * n_batches
    fa = out_dir / "seqs" / f"{pdb_path.stem}.fa"
    if fa.exists():
        cached = m2_worker._parse_soluble_mpnn_fasta(fa, out_dir=out_dir, pdb_path=pdb_path, binder_len=binder_len)
        if len(cached) < expected_min:
            LOG.info("Refreshing stale ProteinMPNN cache %s (%d < %d)", fa, len(cached), expected_min)
            fa.unlink()
    if not fa.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        red = " ".join(f"B{i}" for i in range(1, binder_len + 1))
        sc_ckpt_path = Path(sc_ckpt) if sc_ckpt is not None else (mpnn_dir / "model_params" / "ligandmpnn_sc_v_32_002_16.pt")
        cmd = [
            str(mpnn_py), "run.py",
            "--model_type", "protein_mpnn",
            "--checkpoint_protein_mpnn", str(protein_ckpt),
            "--seed", str(seed),
            "--pdb_path", str(pdb_path),
            "--out_folder", str(out_dir),
            "--redesigned_residues", red,
            "--omit_AA", "CP",
            "--bias_AA", bias_aa,
            "--number_of_batches", str(n_batches),
            "--batch_size", str(batch_sz),
            "--temperature", str(temperature),
        ]
        if sc_ckpt_path.exists():
            cmd.extend(["--pack_side_chains", "1", "--checkpoint_path_sc", str(sc_ckpt_path), "--number_of_packs_per_design", "1"])
        m2_worker.run_cmd(cmd, cwd=mpnn_dir, env={"OMP_NUM_THREADS": "4"})
    return m2_worker._parse_soluble_mpnn_fasta(fa, out_dir=out_dir, pdb_path=pdb_path, binder_len=binder_len)


def merge_hybrid_mpnn_candidates(
    *,
    bb_row: Mapping[str, Any],
    active_arm: str,
    arm_tag: str,
    sol_cands: Sequence[Mapping[str, Any]],
    sol_seed: int,
    keep_sol: int,
    van_cands: Sequence[Mapping[str, Any]] = (),
    van_seed: int = 0,
    keep_van: int = 0,
) -> list[dict[str, Any]]:
    """Filter & deduplicate unbiased hybrid SolubleMPNN (`{bb}_sol{k}`) + vanilla ProteinMPNN (`{bb}_van{k}`) `0/0/0` sequences."""
    bb_id = str(bb_row["parent_backbone_id"])
    b_len = int(bb_row["binder_len"])
    out_rows: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _consume(
        cands: Sequence[Mapping[str, Any]],
        *,
        limit: int,
        track_prefix: str,
        id_suffix: str,
        seed_val: int,
    ) -> None:
        if limit <= 0:
            return
        kept = 0
        for c in cands:
            seq = str(c["sequence"]).strip().upper()
            if len(seq) != b_len or seq in seen:
                continue
            hyg = w10.count_seq_hygiene(seq)
            if hyg["hygiene_000_ok"] != 1 or float(hyg["ala_frac"]) > 0.25:
                continue
            seen.add(seq)
            kept += 1
            out_rows.append(
                {
                    **w10.make_lineage_fields(
                        module_role="M2_V3B_MPNN",
                        parent_backbone_id=bb_id,
                        sequence_track=f"{track_prefix}_{arm_tag}",
                        parent_wt_id=bb_id,
                        oracle_seed=seed_val,
                        seq=seq,
                    ),
                    "design_id": f"{bb_id}_{id_suffix}{kept}",
                    "active_arm": active_arm,
                    **hyg,
                    "mpnn_conf": round(float(c["conf"]), 4),
                    "struct_pdb": str(c.get("struct_pdb") or ""),
                    "anchor_bsa_pre_af3": bb_row["anchor_bsa"],
                    "full_bare_clash_3A_pre_af3": bb_row["full_bare_clash_3A"],
                    "a3g3f_glycan_clash_3A_pre_af3": bb_row["a3g3f_glycan_clash_3A"],
                    "complex_pdb": bb_row["complex_pdb"],
                }
            )
            if kept >= limit:
                break

    _consume(sol_cands, limit=int(keep_sol), track_prefix="solublempnn", id_suffix="sol", seed_val=sol_seed)
    _consume(van_cands, limit=int(keep_van), track_prefix="proteinmpnn", id_suffix="van", seed_val=van_seed)
    return out_rows


def select_ctld_triage_inputs(
    primary_rows: Sequence[Mapping[str, Any]],
    *,
    active_arm: str,
    max_bbs: int,
) -> list[dict[str, Any]]:
    """Select up to `max_bbs` distinct BBs for CTLD-competition triage (bridge-filtered for `V3B_S4S5`, ranked by `primary_ipSAE` desc then `primary_ipTM` desc)."""
    eligible: list[dict[str, Any]] = []
    for pr in primary_rows:
        if _as_int(pr.get("holo_loop_clash_25A"), 0) != 0:
            continue
        if active_arm == ARM_V3B:
            is_bridge = _as_int(pr.get("m2_sushi4_c45")) >= 10 and _as_int(pr.get("m2_sushi5c_c45")) >= 6
            if not is_bridge:
                continue
        else:
            if _as_int(pr.get("m2_lccl_c45")) < 15:
                continue
        if _as_int(pr.get("primary_pass")) == 1 or _as_float(pr.get("primary_ipTM")) >= 0.45:
            eligible.append(dict(pr))

    eligible.sort(
        key=lambda x: (
            -_as_float(x.get("primary_ipSAE")),
            -_as_float(x.get("primary_ipTM")),
            str(x.get("design_id") or ""),
        )
    )
    selected: list[dict[str, Any]] = []
    seen_bbs: set[str] = set()
    for pr in eligible:
        bb = str(pr.get("parent_backbone_id") or "")
        if bb in seen_bbs:
            continue
        seen_bbs.add(bb)
        selected.append(pr)
        if len(selected) >= int(max_bbs):
            break
    return selected


def cmd_stage_v3b_gen_mpnn(args: argparse.Namespace) -> int:
    """Step 1 + Step 2 (GPU RFD4 + Hybrid SolubleMPNN/ProteinMPNN): Active arm crop -> roundtrip verify -> RFD4 BBs -> MPNN seqs."""
    run = Path(args.run)
    active_arm = _resolve_active_arm(run, args.force_arm)
    arm_tag = "v3b_s4s5" if active_arm == ARM_V3B else "v3f_lccl"
    v3b_dir = run / "v3b"
    prep_dir = v3b_dir / "prep"
    mpnn_in_dir = v3b_dir / "mpnn_in"
    mpnn_out_dir = v3b_dir / "solmpnn_out"
    van_mpnn_out_dir = v3b_dir / "proteinmpnn_out"
    for d in (prep_dir, mpnn_in_dir, mpnn_out_dir, van_mpnn_out_dir):
        d.mkdir(parents=True, exist_ok=True)

    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    arm2_atoms = cc.parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))

    if active_arm == ARM_V3B:
        arm_seed = int(args.v3b_seed)
        exp_hot = _resolve_p4_hotspots(args)
        crop_map = prep_m2.build_m2_sushi345_crop(
            Path(args.full_bare_cif),
            prep_dir,
            arm2_a3g3f_cif=Path(args.arm2_a3g3f_cif),
            radius_a=prep_m2.POCKET4_VOID_RADIUS_A,
            min_seg_len=5,
            max_residues=150,
            seg_min=int(args.p4_seg_min),
            seg_max=int(args.p4_seg_max),
            hotspot_res=exp_hot,
            include_full_glycan=True,
            inert_shell_aa=None,
            max_total_tokens=384,
            void_center=prep_m2.POCKET4_VOID_CENTER,
            void_radius_a=prep_m2.POCKET4_VOID_RADIUS_A,
            core_union_range=prep_m2.SUSHI4_RANGE,
            stem="m2_s4_s5_fullgly_p4_crop",
        )
    else:
        arm_seed = int(args.v3f_seed)
        exp_hot = prep_m2.LCCL_PATCH2_HOTSPOTS_FULL_BARE
        crop_map = prep_m2.build_m2_sushi345_crop(
            Path(args.full_bare_cif),
            prep_dir,
            arm2_a3g3f_cif=Path(args.arm2_a3g3f_cif),
            radius_a=prep_m2.LCCL_PATCH2_VOID_RADIUS_A,
            min_seg_len=5,
            max_residues=150,
            seg_min=int(args.lccl_seg_min),
            seg_max=int(args.lccl_seg_max),
            hotspot_res=exp_hot,
            include_full_glycan=True,
            inert_shell_aa=None,
            max_total_tokens=384,
            void_center=prep_m2.LCCL_PATCH2_VOID_CENTER,
            void_radius_a=prep_m2.LCCL_PATCH2_VOID_RADIUS_A,
            core_union_range=prep_m2.LCCL_RANGE,
            stem="m2_lccl_fullgly_p2_crop",
        )

    rt_stats = verify_rfd4_annotated_cif_roundtrip(
        Path(crop_map["crop_cif"]),
        expected_hotspots=exp_hot,
        expected_n_crop_residues=int(crop_map["n_crop_residues"]),
        expected_n_glycan_atoms=146,
    )
    LOG.info(
        "Built & verified %s [%s]: %d aa + %d A3G3F atoms, max_tokens=%d, roundtrip=%s",
        crop_map["crop_cif"],
        active_arm,
        crop_map["n_crop_residues"],
        crop_map["n_glycan_heavy_atoms"],
        crop_map["max_total_tokens_with_binder"],
        rt_stats,
    )

    cifs = _run_rfd4_v3b(
        spec_yaml=Path(crop_map["spec_yaml"]),
        out_base=v3b_dir,
        arm_tag=arm_tag,
        num_replicates=int(args.replicates),
        batch_size=int(args.batch_size),
        seed=arm_seed,
        rfd4_gen=args.rfd4_gen,
        rfd4_dir=args.rfd4_dir,
        rfd4_data=args.rfd4_data,
    )

    gate_rows: list[dict[str, Any]] = []
    for idx, cif_p in enumerate(cifs, 1):
        bb_id = f"{arm_tag}_{idx:03d}"
        clean_pdb = mpnn_in_dir / f"{bb_id}.pdb"
        self_seq, b_len = m2_worker._write_clean_m2_pdb(cc, cif_p, clean_pdb)
        holo_atoms = cc.parse_struct_heavy_atoms(cif_p)
        glob = cc.compute_globularity_metrics(holo_atoms, chain_id="B")
        ev = evaluate_v3b_geometry_in_full_bare(
            holo_atoms, full_bare_atoms, arm2_atoms, active_arm=active_arm
        )
        ev_clean = {k: v for k, v in ev.items() if not k.startswith("_")}
        flags = evaluate_v3b_pre_mpnn_gates(ev_clean, glob, active_arm=active_arm)
        gate_rows.append(
            {
                **w10.make_lineage_fields(
                    module_role="M2_V3B_GEN",
                    parent_backbone_id=bb_id,
                    sequence_track=f"rfd4_{arm_tag}",
                    oracle_seed=arm_seed,
                    seq=self_seq,
                ),
                "design_id": bb_id,
                "active_arm": active_arm,
                "binder_len": b_len,
                "raw_cif": str(cif_p),
                "complex_pdb": str(clean_pdb),
                **glob,
                **ev_clean,
                **flags,
            }
        )

    gate_rows = sort_v3b_pre_mpnn_gate_rows(gate_rows, active_arm=active_arm)
    require_all_beta = bool(getattr(args, "require_all_beta", False))
    max_beta_hfrac = float(getattr(args, "max_beta_helix_frac", 0.15))
    if require_all_beta:
        for gr in gate_rows:
            gr["all_beta_ok"] = int(
                _as_float(gr.get("max_single_helix_frac"), 1.0) <= max_beta_hfrac
                and _as_int(gr.get("n_ss_segments"), 0) >= 6
            )
    w10.write_lineage_tsv(v3b_dir / "m2_v3b_gates.tsv", gate_rows)

    n_strict = sum(int(x["m2_v3b_gates_pass"]) for x in gate_rows)
    cb_rows = [x for x in gate_rows if int(x["step1_cb_pass"]) == 1]
    if require_all_beta:
        cb_rows = filter_all_beta_gate_rows(cb_rows, max_beta_helix_frac=max_beta_hfrac, min_ss_segments=6)
    n_cb = len(cb_rows)
    step1_dec = {
        "active_arm": active_arm,
        "n_total": len(gate_rows),
        "n_strict_pass": n_strict,
        "n_cb_pass": n_cb,
        "require_all_beta": require_all_beta,
        "max_beta_helix_frac": max_beta_hfrac,
        "warn_lt_3": bool(0 < n_cb < 3),
        "circuit_breaker_stop": bool(n_cb == 0),
        "max_anchor_bsa": max((float(x["anchor_bsa"]) for x in gate_rows), default=0.0),
    }
    _write_json(v3b_dir / "step1_decision.json", step1_dec)
    LOG.info("Step 1 pre-MPNN decision [%s]: %s", active_arm, json.dumps(step1_dec))

    if n_cb == 0:
        w10.write_lineage_tsv(v3b_dir / "m2_v3b_shortlist.tsv", [])
        w10.write_lineage_tsv(v3b_dir / "m2_v3b_solmpnn.tsv", [])
        LOG.error(
            "STEP 1 CIRCUIT BREAKER HALT [%s]: 0/%d backbones passed (require_all_beta=%s).",
            active_arm, len(gate_rows), require_all_beta,
        )
        return 2

    shortlist = cb_rows[: int(args.max_bbs)]
    w10.write_lineage_tsv(v3b_dir / "m2_v3b_shortlist.tsv", shortlist)

    mpnn_samples = max(4, int(getattr(args, "mpnn_samples", 8)))
    keep_per_bb = max(1, int(getattr(args, "keep_per_bb", 2)))
    van_samples = max(0, int(getattr(args, "vanilla_mpnn_samples", 0)))
    van_keep_per_bb = max(0, int(getattr(args, "vanilla_keep_per_bb", 0)))
    van_ckpt = Path(getattr(args, "vanilla_mpnn_ckpt", DEFAULT_VANILLA_MPNN_CKPT))
    expected_min_mpnn = (mpnn_samples // 4) * 4

    sol_rows: list[dict[str, Any]] = []
    for r in shortlist:
        bb_id = str(r["parent_backbone_id"])
        b_len = int(r["binder_len"])
        s_seed = (arm_seed + zlib.crc32(f"v3b_{bb_id}".encode())) % 100000
        v_seed = (arm_seed + zlib.crc32(f"v3b_van_{bb_id}".encode())) % 100000
        bb_pdb = Path(r["complex_pdb"])
        bb_out_dir = mpnn_out_dir / bb_id
        fa_cache = bb_out_dir / "seqs" / f"{bb_pdb.stem}.fa"
        if fa_cache.exists():
            cached = m2_worker._parse_soluble_mpnn_fasta(
                fa_cache, out_dir=bb_out_dir, pdb_path=bb_pdb, binder_len=b_len
            )
            if len(cached) < expected_min_mpnn:
                LOG.info(
                    "Refreshing stale SolubleMPNN cache %s (%d < %d requested samples)",
                    fa_cache,
                    len(cached),
                    expected_min_mpnn,
                )
                fa_cache.unlink()
        sol_cands = m2_worker._run_soluble_mpnn(
            mpnn_py=Path(args.mpnn_py),
            mpnn_dir=Path(args.mpnn_dir),
            pdb_path=bb_pdb,
            out_dir=bb_out_dir,
            binder_len=b_len,
            seed=s_seed,
            bias_aa=STANDARD_MPNN_BIAS_AA,
            n_samples=mpnn_samples,
            sol_ckpt=Path(args.sol_mpnn_ckpt),
            sc_ckpt=Path(args.sc_mpnn_ckpt),
        )
        van_cands: list[dict[str, Any]] = []
        if van_keep_per_bb > 0:
            eff_van_samples = max(van_samples, van_keep_per_bb)
            van_cands = _run_vanilla_protein_mpnn(
                mpnn_py=Path(args.mpnn_py),
                mpnn_dir=Path(args.mpnn_dir),
                pdb_path=bb_pdb,
                out_dir=van_mpnn_out_dir / bb_id,
                binder_len=b_len,
                seed=v_seed,
                bias_aa=STANDARD_MPNN_BIAS_AA,
                n_samples=eff_van_samples,
                temperature=0.1,
                protein_ckpt=van_ckpt,
                sc_ckpt=Path(args.sc_mpnn_ckpt),
            )
        bb_merged = merge_hybrid_mpnn_candidates(
            bb_row=r,
            active_arm=active_arm,
            arm_tag=arm_tag,
            sol_cands=sol_cands,
            sol_seed=s_seed,
            keep_sol=keep_per_bb,
            van_cands=van_cands,
            van_seed=v_seed,
            keep_van=van_keep_per_bb,
        )
        if len(bb_merged) == 0:
            s_rescue_seed = s_seed + 17
            v_rescue_seed = v_seed + 17
            rescue_sol_dir = mpnn_out_dir / f"{bb_id}_nrescue"
            rescue_fa_cache = rescue_sol_dir / "seqs" / f"{bb_pdb.stem}.fa"
            if rescue_fa_cache.exists():
                cached_r = m2_worker._parse_soluble_mpnn_fasta(
                    rescue_fa_cache, out_dir=rescue_sol_dir, pdb_path=bb_pdb, binder_len=b_len
                )
                if len(cached_r) < expected_min_mpnn:
                    LOG.info(
                        "Refreshing stale SolubleMPNN sequon-rescue cache %s (%d < %d requested samples)",
                        rescue_fa_cache,
                        len(cached_r),
                        expected_min_mpnn,
                    )
                    rescue_fa_cache.unlink()
            LOG.warning(
                "0 clean 0/0/0 MPNN seqs for %s under standard bias; running sequon-rescue fallback (%s, seed=%d)",
                bb_id,
                SEQUON_RESCUE_MPNN_BIAS_AA,
                s_rescue_seed,
            )
            rescue_sol_cands = m2_worker._run_soluble_mpnn(
                mpnn_py=Path(args.mpnn_py),
                mpnn_dir=Path(args.mpnn_dir),
                pdb_path=bb_pdb,
                out_dir=rescue_sol_dir,
                binder_len=b_len,
                seed=s_rescue_seed,
                bias_aa=SEQUON_RESCUE_MPNN_BIAS_AA,
                n_samples=mpnn_samples,
                sol_ckpt=Path(args.sol_mpnn_ckpt),
                sc_ckpt=Path(args.sc_mpnn_ckpt),
            )
            rescue_van_cands: list[dict[str, Any]] = []
            if van_keep_per_bb > 0:
                eff_van_samples = max(van_samples, van_keep_per_bb)
                rescue_van_cands = _run_vanilla_protein_mpnn(
                    mpnn_py=Path(args.mpnn_py),
                    mpnn_dir=Path(args.mpnn_dir),
                    pdb_path=bb_pdb,
                    out_dir=van_mpnn_out_dir / f"{bb_id}_nrescue",
                    binder_len=b_len,
                    seed=v_rescue_seed,
                    bias_aa=SEQUON_RESCUE_MPNN_BIAS_AA,
                    n_samples=eff_van_samples,
                    temperature=0.1,
                    protein_ckpt=van_ckpt,
                    sc_ckpt=Path(args.sc_mpnn_ckpt),
                )
            bb_merged = merge_hybrid_mpnn_candidates(
                bb_row=r,
                active_arm=active_arm,
                arm_tag=arm_tag,
                sol_cands=rescue_sol_cands,
                sol_seed=s_rescue_seed,
                keep_sol=keep_per_bb,
                van_cands=rescue_van_cands,
                van_seed=v_rescue_seed,
                keep_van=van_keep_per_bb,
            )
            LOG.info(
                "Sequon-rescue fallback for %s (%s): rescued %d clean 0/0/0 seqs",
                bb_id,
                SEQUON_RESCUE_MPNN_BIAS_AA,
                len(bb_merged),
            )
        sol_rows.extend(bb_merged)

    w10.write_lineage_tsv(v3b_dir / "m2_v3b_solmpnn.tsv", sol_rows)
    LOG.info(
        "stage_v3b_gen_mpnn DONE [%s]: %d BBs (%d strict, %d cb), %d shortlisted -> %d clean MPNN seqs",
        active_arm, len(gate_rows), n_strict, n_cb, len(shortlist), len(sol_rows),
    )
    if not sol_rows:
        LOG.error("SolubleMPNN produced 0 clean 0/0/0 sequences; halting.")
        return 2
    return 0


def _load_arm_targets(full_bare_json: Path, active_arm: str) -> dict[str, Any]:
    """Slice exact primary and CTLD-competition Factor C targets & MSAs for `active_arm`."""
    if active_arm == ARM_V3B:
        p_seq, p_msa = slice_factor_c_msa(
            full_bare_json,
            fb_start=S4S5_178_SPAN[0],
            fb_end=S4S5_178_SPAN[1],
            expected_cys=S4S5_178_SPAN[3],
            n624_pos_1based=S4S5_178_N624_POS,
        )
        c_seq, c_msa = slice_factor_c_msa(
            full_bare_json,
            fb_start=CTLDS4S5_316_SPAN[0],
            fb_end=CTLDS4S5_316_SPAN[1],
            expected_cys=CTLDS4S5_316_SPAN[3],
            n523_pos_1based=CTLDS4S5_316_N523_POS,
            n624_pos_1based=CTLDS4S5_316_N624_POS,
        )
        return {
            "primary_seq": p_seq,
            "primary_msa": p_msa,
            "primary_fb_start": S4S5_178_SPAN[0],
            "primary_n624_pos": S4S5_178_N624_POS,
            "ctld_seq": c_seq,
            "ctld_msa": c_msa,
            "ctld_fb_start": CTLDS4S5_316_SPAN[0],
            "ctld_n624_pos": CTLDS4S5_316_N624_POS,
        }
    p_seq, p_msa = slice_factor_c_msa(
        full_bare_json,
        fb_start=LCCL_95_SPAN[0],
        fb_end=LCCL_95_SPAN[1],
        expected_cys=LCCL_95_SPAN[3],
    )
    c_seq, c_msa = slice_factor_c_msa(
        full_bare_json,
        fb_start=LCCLCTLD_307_SPAN[0],
        fb_end=LCCLCTLD_307_SPAN[1],
        expected_cys=LCCLCTLD_307_SPAN[3],
        n523_pos_1based=LCCLCTLD_307_N523_POS,
        n624_pos_1based=LCCLCTLD_307_N624_POS,
    )
    return {
        "primary_seq": p_seq,
        "primary_msa": p_msa,
        "primary_fb_start": LCCL_95_SPAN[0],
        "primary_n624_pos": 1,
        "ctld_seq": c_seq,
        "ctld_msa": c_msa,
        "ctld_fb_start": LCCLCTLD_307_SPAN[0],
        "ctld_n624_pos": LCCLCTLD_307_N624_POS,
    }


def cmd_stage_v3b_triage(args: argparse.Namespace, *, runner: Any | None = None) -> int:
    """Step 3 (GPU AF3): Single `AF3HotRunner` primary rigid-target screen -> CTLD-competition screen (`<= 8` BBs)."""
    run = Path(args.run)
    active_arm = _resolve_active_arm(run, args.force_arm)
    v3b_dir = run / "v3b"
    sol_tsv = v3b_dir / "m2_v3b_solmpnn.tsv"
    if not sol_tsv.exists():
        raise FileNotFoundError(f"Missing {sol_tsv}; run stage_v3b_gen_mpnn first")
    sol_rows = gb.read_tsv(sol_tsv)[: int(args.max_triage_seqs)]

    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    arm2_atoms = cc.parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))
    tgts = _load_arm_targets(Path(args.full_bare_json), active_arm)

    if runner is None and sol_rows:
        runner = hall_pred.AF3HotRunner(
            jax_cache_dir=args.jax_cache_dir,
            num_recycles=3,
            num_diffusion_samples=1,
            flash_attention="triton",
            buckets=V3B_AF3_BUCKETS,
        )

    # Phase 1: Primary rigid-target screen on all <= 16 seqs
    primary_rows: list[dict[str, Any]] = []
    for r in sol_rows:
        did = str(r["design_id"])
        seq = str(r["sequence"]).strip().upper()
        hyg = w10.count_seq_hygiene(seq)
        jn_p = f"{did}_primary_s1".lower()
        pl_p = hall_pred.build_af3_glyco_json(
            name=jn_p,
            target_seq=tgts["primary_seq"],
            target_n624_1based=int(tgts["primary_n624_pos"]),
            glycoform=None,
            binder_seq=seq,
            target_msa_fields=tgts["primary_msa"],
            seed=1,
        )
        cp_p, sm_p, cf_p = rec._run_or_load_af3(runner, v3b_dir / "af3_primary", jn_p, pl_p)
        m_p = w10.compute_m2_af3_metrics(cif_path=cp_p, summary=sm_p, confidences=cf_p, ref_design_path=None)
        c_p = score_v3b_af3_contacts(cp_p, fb_start=int(tgts["primary_fb_start"]))
        prow: dict[str, Any] = {
            **w10.make_lineage_fields(
                module_role="M2_V3B_PRIMARY",
                parent_backbone_id=str(r["parent_backbone_id"]),
                sequence_track=str(r.get("sequence_track") or f"solublempnn_{active_arm.lower()}"),
                parent_wt_id=str(r.get("parent_wt_id") or r["parent_backbone_id"]),
                oracle_seed="1",
                seq=seq,
            ),
            "design_id": did,
            "active_arm": active_arm,
            **hyg,
            "primary_ipTM": m_p["ipTM"],
            "primary_ipSAE": m_p["ipSAE"],
            "primary_binder_pLDDT": m_p["binder_pLDDT"],
            **c_p,
            "primary_cif": str(cp_p),
        }
        prow["primary_pass"] = evaluate_v3b_primary_triage(prow, active_arm=active_arm)
        primary_rows.append(prow)

    primary_rows.sort(
        key=lambda x: (-_as_int(x["primary_pass"]), -_as_float(x["primary_ipSAE"]), -_as_float(x["primary_ipTM"]), str(x["design_id"]))
    )
    w10.write_lineage_tsv(v3b_dir / "m2_v3b_primary_triage.tsv", primary_rows)

    # Pick top <= ctld_triage_max_bbs distinct bridge-verified BBs (best 1 seq/BB) for CTLD-competition screen
    ctld_max_bbs = int(getattr(args, "ctld_triage_max_bbs", 8))
    ctld_inputs = select_ctld_triage_inputs(primary_rows, active_arm=active_arm, max_bbs=ctld_max_bbs)

    # Phase 2: CTLD-competition screen (`411..726` for V3B; `305..611` for V3F)
    ctld_rows: list[dict[str, Any]] = []
    for pr in ctld_inputs:
        did = str(pr["design_id"])
        seq = str(pr["sequence"]).strip().upper()
        jn_c = f"{did}_ctld_comp_s1".lower()
        pl_c = hall_pred.build_af3_glyco_json(
            name=jn_c,
            target_seq=tgts["ctld_seq"],
            target_n624_1based=int(tgts["ctld_n624_pos"]),
            glycoform=None,
            binder_seq=seq,
            target_msa_fields=tgts["ctld_msa"],
            seed=1,
        )
        cp_c, sm_c, cf_c = rec._run_or_load_af3(runner, v3b_dir / "af3_ctld_comp", jn_c, pl_c)
        m_c = w10.compute_m2_af3_metrics(cif_path=cp_c, summary=sm_c, confidences=cf_c, ref_design_path=None)
        ctld_iface_pae = compute_interface_pae(cp_c, cf_c)
        c_c = score_v3b_af3_contacts(cp_c, fb_start=int(tgts["ctld_fb_start"]))
        c_atoms = cc.parse_struct_heavy_atoms(cp_c)
        ev_fb = evaluate_v3b_geometry_in_full_bare(
            c_atoms, full_bare_atoms, arm2_atoms, active_arm=active_arm
        )
        ev_clean = {k: v for k, v in ev_fb.items() if not k.startswith("_")}
        glob = cc.compute_globularity_metrics(c_atoms, chain_id="B")

        crow: dict[str, Any] = {
            **{
                k: v
                for k, v in pr.items()
                if k not in ("m2_sushi4_c45", "m2_sushi5c_c45", "m2_lccl_c45", "fusion_ctld_c45", "glycan_c45", "holo_loop_clash_25A")
            },
            "ctld_comp_ipTM": m_c["ipTM"],
            "ctld_comp_ipSAE": m_c["ipSAE"],
            "ctld_comp_iface_pae": ctld_iface_pae,
            "binder_pLDDT": m_c["binder_pLDDT"],
            **c_c,
            "holo_loop_clash_25A": max(int(c_c["holo_loop_clash_25A"]), _as_int(pr.get("holo_loop_clash_25A"), 0)),
            **ev_clean,
            **glob,
            "ctld_comp_cif": str(cp_c),
        }
        crow.update(evaluate_v3b_ctld_triage(crow))
        ctld_rows.append(crow)

    ctld_rows.sort(
        key=lambda x: (
            -_as_int(x["ctld_triage_pass"]),
            -_as_int(x["step3_cb_pass"]),
            -_as_float(x["ctld_comp_ipTM"]),
            -_as_float(x["primary_ipTM"]),
            _as_int(x["full_bare_clash_3A"], 999),
            str(x["design_id"]),
        )
    )
    w10.write_lineage_tsv(v3b_dir / "m2_v3b_ctld_triage.tsv", ctld_rows)

    selected = [r for r in ctld_rows if _as_int(r["step3_cb_pass"]) == 1][: int(args.val_max_bbs)]
    n_cb = len(selected)
    step3_dec = {
        "active_arm": active_arm,
        "n_primary_triaged": len(primary_rows),
        "n_primary_pass": sum(_as_int(r["primary_pass"]) for r in primary_rows),
        "n_ctld_triaged": len(ctld_rows),
        "n_ctld_triage_pass": sum(_as_int(r["ctld_triage_pass"]) for r in ctld_rows),
        "n_cb_pass_distinct_bbs": sum(_as_int(r["step3_cb_pass"]) for r in ctld_rows),
        "selected_ids": [r["design_id"] for r in selected],
        "max_primary_ipTM": max((_as_float(r["primary_ipTM"]) for r in primary_rows), default=0.0),
        "max_ctld_comp_ipTM": max((_as_float(r["ctld_comp_ipTM"]) for r in ctld_rows), default=0.0),
        "circuit_breaker_stop": bool(n_cb == 0),
        "recommendation": (
            f"Run fallback arm {ARM_V3F} next" if (n_cb == 0 and active_arm == ARM_V3B) else ""
        ),
    }
    _write_json(v3b_dir / "step3_decision.json", step3_dec)
    _write_json(v3b_dir / "selected_for_val.json", selected)
    LOG.info("Step 3 triage decision [%s]: %s", active_arm, json.dumps(step3_dec))

    if n_cb == 0:
        LOG.error(
            "STEP 3 CIRCUIT BREAKER HALT [%s] (ROUND_FAILED): 0 distinct BBs passed ctld_comp_ipTM>=0.45 & ctld==0.",
            active_arm,
        )
        return 2
    return 0


def _evaluate_one_v3b_full_val(
    *,
    design_id: str,
    parent_backbone_id: str,
    parent_wt_id: str,
    sequence_track: str,
    seq: str,
    is_ctl: int,
    active_arm: str,
    v3b_dir: Path,
    reglyco_pdb_dir: Path,
    tgts: Mapping[str, Any],
    full_bare_atoms: Sequence[Mapping[str, Any]],
    arm2_atoms: Sequence[Mapping[str, Any]],
    runner: Any,
) -> dict[str, Any]:
    """Run orthogonal AF3 validation (`primary`, `ctld_comp`, `+A3G3F` 3-seed, `apo`, `homodimer`, full_bare PDB)."""
    hyg = w10.count_seq_hygiene(seq)
    val_dir = v3b_dir / "af3_val"

    # 1. Primary bare (reuses cache for candidates; runs fresh for controls)
    jn_p = f"{design_id}_primary_s1".lower()
    pl_p = hall_pred.build_af3_glyco_json(
        name=jn_p,
        target_seq=tgts["primary_seq"],
        target_n624_1based=int(tgts["primary_n624_pos"]),
        glycoform=None,
        binder_seq=seq,
        target_msa_fields=tgts["primary_msa"],
        seed=1,
    )
    cp_p, sm_p, cf_p = rec._run_or_load_af3(runner, v3b_dir / "af3_primary", jn_p, pl_p)
    m_p = w10.compute_m2_af3_metrics(cif_path=cp_p, summary=sm_p, confidences=cf_p, ref_design_path=None)
    c_p = score_v3b_af3_contacts(cp_p, fb_start=int(tgts["primary_fb_start"]))

    # 2. CTLD-competition bare (reuses cache for candidates; runs fresh for controls)
    jn_c = f"{design_id}_ctld_comp_s1".lower()
    pl_c = hall_pred.build_af3_glyco_json(
        name=jn_c,
        target_seq=tgts["ctld_seq"],
        target_n624_1based=int(tgts["ctld_n624_pos"]),
        glycoform=None,
        binder_seq=seq,
        target_msa_fields=tgts["ctld_msa"],
        seed=1,
    )
    cp_c, sm_c, cf_c = rec._run_or_load_af3(runner, v3b_dir / "af3_ctld_comp", jn_c, pl_c)
    m_c = w10.compute_m2_af3_metrics(cif_path=cp_c, summary=sm_c, confidences=cf_c, ref_design_path=None)
    ctld_iface_pae = compute_interface_pae(cp_c, cf_c)
    c_ctld_bare = score_v3b_af3_contacts(cp_c, fb_start=int(tgts["ctld_fb_start"]))

    # 3. Glyco complex (+12-sugar A3G3F at N624)
    # V3B_S4S5: 549..726+A3G3F (3-seed on passers) + 411..726+A3G3F (1-seed confirmation of ctld==0 with glycan)
    # V3F_LCCL: 305..611+A3G3F (3-seed on passers)
    gly_seq = tgts["primary_seq"] if active_arm == ARM_V3B else tgts["ctld_seq"]
    gly_msa = tgts["primary_msa"] if active_arm == ARM_V3B else tgts["ctld_msa"]
    gly_n624 = int(tgts["primary_n624_pos"] if active_arm == ARM_V3B else tgts["ctld_n624_pos"])
    gly_fb_start = int(tgts["primary_fb_start"] if active_arm == ARM_V3B else tgts["ctld_fb_start"])

    jn_g1 = f"{design_id}_glyco_s1".lower()
    pl_g1 = hall_pred.build_af3_glyco_json(
        name=jn_g1,
        target_seq=gly_seq,
        target_n624_1based=gly_n624,
        glycoform="A3G3F",
        binder_seq=seq,
        target_msa_fields=gly_msa,
        seed=1,
    )
    cp_g1, sm_g1, cf_g1 = rec._run_or_load_af3(runner, val_dir / "glyco", jn_g1, pl_g1)
    m_g1 = w10.compute_m2_af3_metrics(cif_path=cp_g1, summary=sm_g1, confidences=cf_g1, ref_design_path=None)
    g_ip1 = round(float(gb.extract_af3_chain_iptms(sm_g1, bare=False)["glyco_binder_vs_target_iptm"]), 4)
    c_g1 = score_v3b_af3_contacts(cp_g1, fb_start=gly_fb_start)
    g1_atoms = cc.parse_struct_heavy_atoms(cp_g1)
    ev_g1 = evaluate_v3b_geometry_in_full_bare(g1_atoms, full_bare_atoms, arm2_atoms, active_arm=active_arm)

    ip_seeds = [g_ip1]
    g_ipsae1 = round(float(m_g1["ipSAE"]), 4)
    ipsae_seeds = [g_ipsae1]
    ctld_seeds = [int(c_g1["fusion_ctld_c45"]), int(c_ctld_bare["fusion_ctld_c45"])]
    fb3_seeds = [int(ev_g1["full_bare_clash_3A"])]
    gly3_seeds = [int(ev_g1["a3g3f_glycan_clash_3A"])]
    loop_clash_seeds = [int(c_g1["holo_loop_clash_25A"]), int(c_ctld_bare["holo_loop_clash_25A"]), int(c_p["holo_loop_clash_25A"])]
    align_rmsd_seeds = [float(ev_g1["anchor_align_rmsd"])]
    g_ip2: Any = ""
    g_ip3: Any = ""
    g_ipsae2: Any = ""
    g_ipsae3: Any = ""

    # 3-seed confirmation on non-control passers (glyco_s1_ipTM >= 0.65, ctld == 0, fb3 == 0, loop25 == 0)
    if (
        int(is_ctl) == 0
        and g_ip1 >= 0.65
        and int(c_g1["fusion_ctld_c45"]) == 0
        and int(ev_g1["full_bare_clash_3A"]) == 0
        and int(c_g1["holo_loop_clash_25A"]) == 0
    ):
        for extra_s in (2, 3):
            jn_gs = f"{design_id}_glyco_s{extra_s}".lower()
            pl_gs = hall_pred.build_af3_glyco_json(
                name=jn_gs,
                target_seq=gly_seq,
                target_n624_1based=gly_n624,
                glycoform="A3G3F",
                binder_seq=seq,
                target_msa_fields=gly_msa,
                seed=extra_s,
            )
            cp_gs, sm_gs, cf_gs = rec._run_or_load_af3(runner, val_dir / "glyco_3seed", jn_gs, pl_gs)
            m_gs = w10.compute_m2_af3_metrics(cif_path=cp_gs, summary=sm_gs, confidences=cf_gs, ref_design_path=None)
            g_ips = round(float(gb.extract_af3_chain_iptms(sm_gs, bare=False)["glyco_binder_vs_target_iptm"]), 4)
            g_ipsae_s = round(float(m_gs["ipSAE"]), 4)
            c_gs = score_v3b_af3_contacts(cp_gs, fb_start=gly_fb_start)
            ev_gs = evaluate_v3b_geometry_in_full_bare(
                cc.parse_struct_heavy_atoms(cp_gs), full_bare_atoms, arm2_atoms, active_arm=active_arm
            )
            if extra_s == 2:
                g_ip2 = g_ips
                g_ipsae2 = g_ipsae_s
            else:
                g_ip3 = g_ips
                g_ipsae3 = g_ipsae_s
            ip_seeds.append(g_ips)
            ipsae_seeds.append(g_ipsae_s)
            ctld_seeds.append(int(c_gs["fusion_ctld_c45"]))
            fb3_seeds.append(int(ev_gs["full_bare_clash_3A"]))
            gly3_seeds.append(int(ev_gs["a3g3f_glycan_clash_3A"]))
            loop_clash_seeds.append(int(c_gs["holo_loop_clash_25A"]))
            align_rmsd_seeds.append(float(ev_gs["anchor_align_rmsd"]))

    # V3B_S4S5 extra confirmation: 411..726 + A3G3F (1-seed confirmation of ctld == 0 & holo loop == 0 with glycan)
    ctld_glyco_iptm: Any = ""
    ctld_glyco_c45 = 0
    if active_arm == ARM_V3B and int(is_ctl) == 0:
        jn_cg = f"{design_id}_ctld_glyco_s1".lower()
        pl_cg = hall_pred.build_af3_glyco_json(
            name=jn_cg,
            target_seq=tgts["ctld_seq"],
            target_n624_1based=int(tgts["ctld_n624_pos"]),
            glycoform="A3G3F",
            binder_seq=seq,
            target_msa_fields=tgts["ctld_msa"],
            seed=1,
        )
        cp_cg, sm_cg, _ = rec._run_or_load_af3(runner, val_dir / "ctld_glyco", jn_cg, pl_cg)
        ctld_glyco_iptm = round(float(gb.extract_af3_chain_iptms(sm_cg, bare=False)["glyco_binder_vs_target_iptm"]), 4)
        c_cg = score_v3b_af3_contacts(cp_cg, fb_start=int(tgts["ctld_fb_start"]))
        ctld_glyco_c45 = int(c_cg["fusion_ctld_c45"])
        ctld_seeds.append(ctld_glyco_c45)
        loop_clash_seeds.append(int(c_cg["holo_loop_clash_25A"]))

    g_mean = round(sum(ip_seeds) / len(ip_seeds), 4)
    g_min = round(min(ip_seeds), 4)
    glyco_mean_ipsae = round(sum(ipsae_seeds) / len(ipsae_seeds), 4)

    # 4. Apo monomer (bucket 256)
    jn_apo = f"{design_id}_apo_s1".lower()
    pl_apo = {
        "name": jn_apo,
        "modelSeeds": [1],
        "dialect": "alphafold3",
        "version": 1,
        "sequences": [
            {"protein": {"id": "B", "sequence": seq, "unpairedMsa": f">B\n{seq}\n", "pairedMsa": "", "templates": []}}
        ],
    }
    cp_apo, _, cf_apo = rec._run_or_load_af3(runner, val_dir / "apo", jn_apo, pl_apo)
    apo_plddt = round(100.0 * float(hall_score.compute_plddt(cf_apo, chain_id="B")), 2)
    apo_rmsd = rec._compute_apo_ca_rmsd(cp_apo, cp_g1, binder_chain="B")
    apo_ok = int(apo_plddt >= 75.0 and apo_rmsd <= 2.0)

    # 5. Homodimer (bucket 256)
    jn_hd = f"{design_id}_homodimer_s1".lower()
    pl_hd = w10.build_homodimer_af3_json(name=jn_hd, binder_seq=seq, seed=1)
    _, sm_hd, _ = rec._run_or_load_af3(runner, val_dir / "homodimer", jn_hd, pl_hd)
    hd_iptm = round(float(sm_hd.get("iptm") or 0.0), 4)

    # 6. Globularity + full_bare-mapped (305..726) complex PDB for CPU ReGlyco (A:624 & A:523)
    glob = cc.compute_globularity_metrics(g1_atoms, chain_id="B")
    cpx_pdb = write_full_bare_mapped_complex_pdb(
        full_bare_atoms, ev_g1["_b_al_atoms"], reglyco_pdb_dir / f"{design_id}_fb_mapped.pdb"
    )
    ev_clean = {k: v for k, v in ev_g1.items() if not k.startswith("_")}
    ipsae_eff = round(min(float(m_p["ipSAE"]), glyco_mean_ipsae), 4) if int(is_ctl) == 0 else glyco_mean_ipsae

    row: dict[str, Any] = {
        **w10.make_lineage_fields(
            module_role="M2_V3B_VAL",
            parent_backbone_id=parent_backbone_id,
            sequence_track=sequence_track,
            parent_wt_id=parent_wt_id,
            oracle_seed="1,2,3" if len(ip_seeds) == 3 else "1",
            seq=seq,
        ),
        "design_id": design_id,
        "active_arm": active_arm,
        "is_ctl": int(is_ctl),
        **hyg,
        "primary_ipTM": m_p["ipTM"],
        "primary_ipSAE": m_p["ipSAE"],
        "ctld_comp_ipTM": m_c["ipTM"],
        "ctld_comp_ipSAE": m_c["ipSAE"],
        "ctld_comp_iface_pae": ctld_iface_pae,
        "ctld_glyco_ipTM": ctld_glyco_iptm,
        "ctld_glyco_c45": ctld_glyco_c45,
        "glyco_s1_ipTM": g_ip1,
        "glyco_s2_ipTM": g_ip2,
        "glyco_s3_ipTM": g_ip3,
        "glyco_3seed_mean_ipTM": g_mean,
        "glyco_3seed_min_ipTM": g_min,
        "n_glyco_seeds": len(ip_seeds),
        "glyco_s1_ipSAE": g_ipsae1,
        "glyco_s2_ipSAE": g_ipsae2,
        "glyco_s3_ipSAE": g_ipsae3,
        "glyco_ipSAE": glyco_mean_ipsae,
        "ipSAE": ipsae_eff,
        "binder_pLDDT": m_g1["binder_pLDDT"],
        "m2_sushi4_c45": c_g1["m2_sushi4_c45"],
        "m2_sushi5c_c45": c_g1["m2_sushi5c_c45"],
        "m2_lccl_c45": c_g1["m2_lccl_c45"],
        "fusion_ctld_c45": max(int(c_g1["fusion_ctld_c45"]), int(c_ctld_bare["fusion_ctld_c45"]), ctld_glyco_c45),
        "fusion_ctld_c45_3seed_max": max(ctld_seeds),
        "glycan_c45": c_g1["glycan_c45"],
        "holo_loop_clash_25A": int(c_g1["holo_loop_clash_25A"]),
        "holo_loop_clash_25A_3seed_max": max(loop_clash_seeds),
        **ev_clean,
        "anchor_align_rmsd_3seed_max": round(max(align_rmsd_seeds), 4),
        "full_bare_clash_3A_3seed_max": max(fb3_seeds),
        "a3g3f_glycan_clash_3A_3seed_max": max(gly3_seeds),
        "apo_pLDDT": apo_plddt,
        "apo_ca_rmsd": apo_rmsd,
        "apo_monomer_ok": apo_ok,
        "homodimer_ipTM": hd_iptm,
        **glob,
        "reglyco_n624_accept": "",
        "reglyco_n523_accept": "",
        "reglyco_both_ok": "",
        "m2_v3b_pass": 0,
        "primary_cif": str(cp_p),
        "ctld_comp_cif": str(cp_c),
        "glyco_s1_cif": str(cp_g1),
        "apo_cif": str(cp_apo),
        "arm2_complex_pdb": str(cpx_pdb),
    }
    row["m2_v3b_pass"] = evaluate_m2_v3b_pass(row, require_reglyco=False)
    return row


def cmd_stage_v3b_full_val(args: argparse.Namespace, *, runner: Any | None = None) -> int:
    """Step 4 (GPU AF3): Top `<= 4` distinct passing BBs + `2` matched folded interface-mutated `*_iface_ctl` controls on `+A3G3F`, `apo`, `homodimer`."""
    run = Path(args.run)
    active_arm = _resolve_active_arm(run, args.force_arm)
    v3b_dir = run / "v3b"
    reglyco_pdb_dir = v3b_dir / "reglyco_pdbs"
    reglyco_pdb_dir.mkdir(parents=True, exist_ok=True)

    sel_json = v3b_dir / "selected_for_val.json"
    if not sel_json.exists():
        raise FileNotFoundError(f"Missing {sel_json}; run stage_v3b_triage first")
    selected = json.loads(sel_json.read_text(encoding="utf-8"))[: int(args.val_max_bbs)]
    if not selected:
        raise RuntimeError("No candidates in selected_for_val.json for stage_v3b_full_val")

    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    arm2_atoms = cc.parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))
    tgts = _load_arm_targets(Path(args.full_bare_json), active_arm)

    if runner is None:
        runner = hall_pred.AF3HotRunner(
            jax_cache_dir=args.jax_cache_dir,
            num_recycles=3,
            num_diffusion_samples=1,
            flash_attention="triton",
            buckets=V3B_AF3_BUCKETS,
        )

    cands_to_val: list[dict[str, Any]] = []
    for r in selected:
        cands_to_val.append(
            {
                "design_id": str(r["design_id"]),
                "parent_backbone_id": str(r["parent_backbone_id"]),
                "parent_wt_id": str(r.get("parent_wt_id") or r["parent_backbone_id"]),
                "sequence_track": str(r.get("sequence_track") or f"solublempnn_{active_arm.lower()}"),
                "sequence": str(r["sequence"]).strip().upper(),
                "is_ctl": 0,
            }
        )

    ctl_sources = [selected[0], selected[1]] if len(selected) >= 2 else [selected[0], selected[0]]
    for idx_c, src in enumerate(ctl_sources, 1):
        base_id = str(src["design_id"])
        ctl_id = f"{base_id}_iface_ctl" if (len(selected) >= 2 or idx_c == 1) else f"{base_id}_b_iface_ctl"
        src_cif_raw = str(src.get("primary_cif") or src.get("ctld_comp_cif") or "").strip()
        src_cif = Path(src_cif_raw) if src_cif_raw else None
        ctl_seq, mut_tags = build_folded_interface_control(
            str(src["sequence"]),
            src_cif,
            variant_index=(0 if (len(selected) >= 2 or idx_c == 1) else 1),
        )
        LOG.info("Folded interface control %s from %s (%d muts: %s)", ctl_id, base_id, len(mut_tags), ",".join(mut_tags))
        cands_to_val.append(
            {
                "design_id": ctl_id,
                "parent_backbone_id": str(src["parent_backbone_id"]),
                "parent_wt_id": base_id,
                "sequence_track": "folded_iface_ctl",
                "sequence": ctl_seq,
                "is_ctl": 1,
            }
        )

    out_rows = [
        _evaluate_one_v3b_full_val(
            design_id=c["design_id"],
            parent_backbone_id=c["parent_backbone_id"],
            parent_wt_id=c["parent_wt_id"],
            sequence_track=c["sequence_track"],
            seq=c["sequence"],
            is_ctl=c["is_ctl"],
            active_arm=active_arm,
            v3b_dir=v3b_dir,
            reglyco_pdb_dir=reglyco_pdb_dir,
            tgts=tgts,
            full_bare_atoms=full_bare_atoms,
            arm2_atoms=arm2_atoms,
            runner=runner,
        )
        for c in cands_to_val
    ]

    w10.write_lineage_tsv(v3b_dir / "m2_v3b_pre_reglyco.tsv", out_rows)
    w10.write_lineage_tsv(run / "m2_v3b_summary.tsv", out_rows)
    LOG.info("stage_v3b_full_val DONE [%s]: %d rows -> %s", active_arm, len(out_rows), v3b_dir / "m2_v3b_pre_reglyco.tsv")
    return 0


def cmd_stage_v3b_reglyco(args: argparse.Namespace) -> int:
    """Offline CPU ReGlyco (`A:624`, `A:523`, 100 frames) + §3 promotion -> `m2_v3b_summary.tsv` & `m2_v3b_promoted.tsv`."""
    run = Path(args.run)
    in_tsv = run / "v3b" / "m2_v3b_pre_reglyco.tsv"
    if not in_tsv.exists():
        raise FileNotFoundError(f"Missing {in_tsv}; run stage_v3b_full_val first")
    rows = gb.read_tsv(in_tsv)
    enriched = rec._run_reglyco_on_m2_rows(
        rows,
        rg_dir=run / "v3b" / "reglyco_out",
        reglyco_bin=args.reglyco_bin,
        reglyco_glycans=args.reglyco_glycans,
        reglyco_cache=args.reglyco_cache,
        jobs=int(args.jobs),
    )
    for r in enriched:
        r["m2_v3b_pass"] = evaluate_m2_v3b_pass(r, require_reglyco=True)
        r["m2_recovery_pass"] = r["m2_v3b_pass"]

    promoted = build_m2_v3b_promoted_table(enriched)
    w10.write_lineage_tsv(run / "m2_v3b_summary.tsv", enriched)
    w10.write_lineage_tsv(run / "m2_v3b_promoted.tsv", promoted)
    n_pass = sum(1 for r in promoted if _as_int(r.get("is_ctl")) != 1 and _as_int(r.get("m2_v3b_pass")) == 1)
    n_bb = len(
        {
            str(r.get("parent_backbone_id") or "")
            for r in promoted
            if _as_int(r.get("is_ctl")) != 1 and _as_int(r.get("m2_v3b_pass")) == 1
        }
    )
    LOG.info(
        "stage_v3b_reglyco DONE: total=%d promoted=%d passing=%d unique_pass_bbs=%d",
        len(enriched), len(promoted), n_pass, n_bb,
    )
    return 0


def cmd_stage_report(args: argparse.Namespace) -> int:
    """Aggregate timings, Step-0 router, circuit-breaker decisions, tables, and Argon audits -> `m2_v3b_report.json`."""
    run = Path(args.run)

    def _load_json(p: Path) -> Any:
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            LOG.warning("Failed to parse JSON %s: %s", p, exc)
            return {"error": f"malformed_json: {exc}", "path": str(p)}

    def _load_tsv(p: Path) -> list[dict[str, str]]:
        return gb.read_tsv(p) if p.exists() else []

    audits: dict[str, Any] = {}
    if (run / "logs").exists():
        for aj in sorted((run / "logs").glob("audit_*.json")):
            audits[aj.stem] = _load_json(aj)

    summ = _load_tsv(run / "m2_v3b_summary.tsv")
    prom = _load_tsv(run / "m2_v3b_promoted.tsv")
    pass_rows = [r for r in prom if _as_int(r.get("is_ctl")) != 1 and _as_int(r.get("m2_v3b_pass")) == 1]
    router = _load_json(run / "v3b" / "step0_router.json")
    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_dir": str(run),
        "active_arm": router.get("active_arm") if isinstance(router, dict) else None,
        "timings": _load_tsv(run / "timings.tsv"),
        "step0_router": router,
        "step1_decision": _load_json(run / "v3b" / "step1_decision.json"),
        "step3_decision": _load_json(run / "v3b" / "step3_decision.json"),
        "counts": {
            "v3b_gates": len(_load_tsv(run / "v3b" / "m2_v3b_gates.tsv")),
            "v3b_solmpnn": len(_load_tsv(run / "v3b" / "m2_v3b_solmpnn.tsv")),
            "v3b_primary_triage": len(_load_tsv(run / "v3b" / "m2_v3b_primary_triage.tsv")),
            "v3b_ctld_triage": len(_load_tsv(run / "v3b" / "m2_v3b_ctld_triage.tsv")),
            "v3b_summary": len(summ),
            "v3b_promoted": len(prom),
            "v3b_passing": len(pass_rows),
            "v3b_unique_passing_bbs": len({str(r.get("parent_backbone_id") or "") for r in pass_rows}),
        },
        "argon_audits": audits,
    }
    out_p = run / "m2_v3b_report.json"
    _write_json(out_p, report)
    LOG.info("stage_report DONE -> %s", out_p)
    return 0


# ---------------- CLI ----------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Wave 10 Track A-v3B M2 Recovery Pipeline (Step-0 Gated V3-B -> Auto-Fallback V3-F)."
    )
    ap.add_argument("--dry-check", action="store_true", help="CPU-only verification of token budgets & constants.")
    ap.add_argument("--run", default=DEFAULT_RUN_DIR)
    ap.add_argument("--force-arm", choices=[ARM_V3B, ARM_V3F], default=None)
    ap.add_argument("--full-bare-cif", default=DEFAULT_FULL_BARE_CIF)
    ap.add_argument("--full-bare-json", default=DEFAULT_FULL_BARE_JSON)
    ap.add_argument("--arm2-a3g3f-cif", default=DEFAULT_ARM2_CIF)
    ap.add_argument("--jax-cache-dir", default=DEFAULT_JAX_CACHE)
    ap.add_argument("--step0-max-rmsd", type=float, default=2.50)
    ap.add_argument("--step0-min-contact-recall", type=float, default=0.60)
    ap.add_argument("--p4-hotspot-preset", choices=["wave1", "wave2"], default="wave1")
    ap.add_argument("--p4-wave2-hotspots", action="store_true")
    ap.add_argument("--p4-seg-min", type=int, default=70)
    ap.add_argument("--p4-seg-max", type=int, default=90)
    ap.add_argument("--lccl-seg-min", type=int, default=68)
    ap.add_argument("--lccl-seg-max", type=int, default=85)
    ap.add_argument("--replicates", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--v3b-seed", type=int, default=3301)
    ap.add_argument("--v3f-seed", type=int, default=3302)
    ap.add_argument("--max-bbs", type=int, default=8)
    ap.add_argument("--mpnn-samples", type=int, default=8)
    ap.add_argument("--keep-per-bb", type=int, default=2)
    ap.add_argument("--vanilla-mpnn-ckpt", default=DEFAULT_VANILLA_MPNN_CKPT)
    ap.add_argument("--vanilla-mpnn-samples", type=int, default=0)
    ap.add_argument("--vanilla-keep-per-bb", type=int, default=0)
    ap.add_argument("--require-all-beta", action="store_true", help="Filter pre-MPNN RFD4 backbones to all-beta (max_single_helix_frac <= --max-beta-helix-frac and n_ss_segments >= 6).")
    ap.add_argument("--max-beta-helix-frac", type=float, default=0.15)
    ap.add_argument("--max-triage-seqs", type=int, default=16)
    ap.add_argument("--ctld-triage-max-bbs", type=int, default=8)
    ap.add_argument("--val-max-bbs", type=int, default=4)
    ap.add_argument("--rfd4-dir", default=DEFAULT_RFD4_DIR)
    ap.add_argument("--rfd4-gen", default=DEFAULT_RFD4_GEN)
    ap.add_argument("--rfd4-data", default=DEFAULT_RFD4_DATA)
    ap.add_argument("--mpnn-py", default=DEFAULT_MPNN_PY)
    ap.add_argument("--mpnn-dir", default=DEFAULT_MPNN_DIR)
    ap.add_argument("--sol-mpnn-ckpt", default=DEFAULT_SOL_MPNN_CKPT)
    ap.add_argument("--sc-mpnn-ckpt", default=DEFAULT_SC_MPNN_CKPT)
    ap.add_argument("--reglyco-bin", default=DEFAULT_REGLYCO_BIN)
    ap.add_argument("--reglyco-glycans", default=DEFAULT_REGLYCO_GLYCANS)
    ap.add_argument("--reglyco-cache", default=DEFAULT_REGLYCO_CACHE)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument(
        "stage",
        nargs="?",
        choices=[
            "stage_v3b_step0_router",
            "stage_v3b_gen_mpnn",
            "stage_v3b_triage",
            "stage_v3b_full_val",
            "stage_v3b_reglyco",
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
        "stage_v3b_step0_router": cmd_stage_v3b_step0_router,
        "stage_v3b_gen_mpnn": cmd_stage_v3b_gen_mpnn,
        "stage_v3b_triage": cmd_stage_v3b_triage,
        "stage_v3b_full_val": cmd_stage_v3b_full_val,
        "stage_v3b_reglyco": cmd_stage_v3b_reglyco,
        "stage_report": cmd_stage_report,
    }
    return dispatch[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())
