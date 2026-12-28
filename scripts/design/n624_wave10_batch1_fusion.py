#!/usr/bin/env python3
"""Wave 10 Batch-1 Heterobivalent Fusion & Attenuation Pipeline (`WT_LECTIN-Gal3C-C173S x V3B_S4S5 / V3F_LCCL`).

Implements `glyco_binders/docs/WAVE10_BATCH1_FUSION_SPEC.md`:
  - `stage_f0_prep` / `stage_f0_tmol` / `stage_f0_select_and_af3`: Load top `<= 2` distinct-BB passing M2
    anchors (`V3B_S4S5` or `V3F_LCCL`), enumerate peripheral rim mutations (`0.15 <= RASA <= 0.50`,
    `<= 2` contacts, `d_gly >= 6.0 A`, `0/0/0`), gate fold stability with `ThermoMPNN-D` (`<= +0.5/+1.0`),
    order by `StaB-ddG + tmol 0.2.0` (`NEVER` by AF3 ipTM!), pick 4-rung ladder (`R0_WT, R1_mild, R2_mid,
    R3_weak` + `R5_ctl`), and run binary AF3 pose-preservation (`CA RMSD <= 1.5 A`).
  - `stage_f1_linker_loop`: Polarity-aware closed-loop `±2 aa` AF3 linker controller (`L4..L8` cap `<= 8` for
    `M2-L-Gal3C`; `L6..L12` cap `<= 12` for `Gal3C-L-M2`, NEVER `>= 15 aa`) with mandatory chimeric `Gal3C`
    A3M MSA padding (`templates=[]`).
  - `stage_f2_full_ladder`: Full evaluation ladder (`apo`, `homodimer`, `bare`, `primary_glyco` 2-seed,
    `ctld_glyco`, `n523_only`, `dual_n523_n624` 3-seed, distal `His6`) + all `3` matched controls
    (`double_null_ctl`, `arm_ablation_m1`, `arm_ablation_m2`) + wet-lab `R186S` mapping.
  - `stage_f3_full994`: Dedicated `buckets=(1280, 1536)` `AF3HotRunner` (after teardown of Stage F2 runner)
    for whole-enzyme `full994_n624_a3g3f` on top `<= 2` distinct-BB champions; emits `batch1_fusion_summary.tsv`,
    `batch1_fusion_promoted.tsv`, and `batch1_wetlab_manifest.tsv`.
  - `stage_report`: Aggregates timings, breaker decisions, ladder/fusion counts, and Argon audits.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import logging
import math
import re
import sys
import time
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
import n624_wave10_m1_a as m1a  # noqa: E402
import n624_wave10_m1_whole_enzyme_check as m1w  # noqa: E402
import n624_wave10_m2_v3 as v3  # noqa: E402
import n624_wave10_recovery_dryrun as rec  # noqa: E402
import prep_m2_sushi345_crop as prep_m2  # noqa: E402
from af3_hall import predictor as hall_pred  # noqa: E402
from af3_hall import scoring as hall_score  # noqa: E402
from af3_hall import structure as hall_struct  # noqa: E402

LOG = logging.getLogger("n624_wave10_batch1_fusion")

# ---------------- Default Server Paths & Constants ----------------
DEFAULT_RUN_DIR = "<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_batch1_fusion"
DEFAULT_M2_SUMMARY_TSV = "<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m2_v3b/m2_v3b_promoted.tsv"
DEFAULT_FULL_BARE_CIF = rec.DEFAULT_FULL_BARE_CIF
DEFAULT_FULL_BARE_JSON = rec.DEFAULT_FULL_BARE_JSON
DEFAULT_ARM2_CIF = rec.DEFAULT_ARM2_CIF
DEFAULT_GAL3C_MSA_JSON = rec.DEFAULT_GAL3C_MSA_JSON
DEFAULT_JAX_CACHE = rec.DEFAULT_JAX_CACHE

ARM_V3B = "V3B_S4S5"
ARM_V3F = "V3F_LCCL"

# Factor C full_bare (1..994, UniProt - 25) exact disulfide-complete boundaries
FB_LCCL_RANGE: tuple[int, int] = (305, 399)
FB_CTLD_RANGE: tuple[int, int] = (411, 548)
FB_S4_RANGE: tuple[int, int] = (549, 611)
FB_S5_CORE_RANGES: tuple[tuple[int, int], ...] = ((612, 629), (670, 726))
FB_S5_FLEX_LOOP_RANGE: tuple[int, int] = (630, 669)
FB_S4S5_ANCHOR_RANGES: tuple[tuple[int, int], ...] = ((549, 629), (670, 726))  # 138 folded CAs
FB_S4S5_FULL_BARE_EXCL_RANGES: tuple[tuple[int, int], ...] = ((549, 726),)     # Anchor + flex 630..669 (holo-checked at 2.5 A)
FB_LCCL_ANCHOR_RANGES: tuple[tuple[int, int], ...] = ((305, 399),)            # 95 folded CAs
FB_N523_POS = 498
FB_N624_POS = 599

# Glycan chain IDs assigned by hall_pred.build_state_af3_json (12-sugar A3G3F each)
SINGLE_GLY_CHAINS: tuple[str, ...] = tuple(chr(ord("C") + i) for i in range(12))  # C..N
DUAL_N523_CHAINS: tuple[str, ...] = tuple(chr(ord("C") + i) for i in range(12))   # C..N
DUAL_N624_CHAINS: tuple[str, ...] = tuple(chr(ord("O") + i) for i in range(12))   # O..Z

# Arm-specific rigid target spans (fb_start, fb_end, expected_cys, n523_local, n624_local)
ARM_TARGET_CONFIG: dict[str, dict[str, Any]] = {
    ARM_V3B: {
        "primary_span": (549, 726, 8, None, 51),     # 178 aa, 4 SS, N624=51
        "ctld_span": (411, 726, 14, 88, 189),        # 316 aa, 7 SS, N523=88, N624=189
        "anchor_ca_ranges": FB_S4S5_ANCHOR_RANGES,
        "primary_state_label": "s4s5",
        "ctld_state_label": "ctlds4s5",
    },
    ARM_V3F: {
        "primary_span": (305, 611, 14, 194, 295),    # 307 aa, 7 SS, N523=194, N624=295
        "ctld_span": (305, 611, 14, 194, 295),       # Same span (already includes CTLD+S4!)
        "anchor_ca_ranges": FB_LCCL_ANCHOR_RANGES,
        "primary_state_label": "lcclctlds4",
        "ctld_state_label": "lcclctlds4",
    },
}

# Strict Batch-1 linker library: NEVER >= 15 aa, strictly 0 Cys / 0 Pro / 0 sequon
BATCH1_LINKERS: dict[int, tuple[str, str]] = {
    4: ("L4_GGSG", "GGSG"),
    6: ("L6_GGGSGS", "GGGSGS"),
    8: ("L8_GGGSGGGS", "GGGSGGGS"),
    10: ("L10_GGGGS2", "GGGGSGGGGS"),
    12: ("L12_GGGGSGGGSGGS", "GGGGSGGGSGGS"),
}
MAX_LINKER_LEN_HARD = 12
MAX_LINKER_LEN_C_TERM_STD = 8   # Standard C-term cap (M2-L-Gal3C, offsetting Gal3C's native ~10-aa N-tail)
MAX_LINKER_LEN_C_TERM = 10      # Gated C-term extension to L10_GGGGS2 ONLY if L8 fails dual_engagement_ok or stretch_frac > 0.85
MAX_LINKER_LEN_N_TERM = 12      # Gal3C-L-M2 (rigid I250 C-strand, strictly < 15 aa)

# Exact 0-based native Gal3C-C173S Proline positions & locked domain core [3, 135)
GAL3C_NATIVE_PRO_IDX0: tuple[int, ...] = tuple(i for i, ch in enumerate(cs.GAL3C_C173S_SEQ) if ch == "P")
GAL3C_CORE_SLICE: tuple[int, int] = (3, 135)  # 132-aa locked core containing ALL 9 native Prolines (3..93)
GAL3C_JUNCTION_POSITIONS_0BASED: frozenset[int] = frozenset({0, 1, 2, 135, 136, 137})

# M1 Glyco AND-Gate threshold & optional AF3-guided Junction Directed Evolution constants
M1_GLYCO_DELTA_MIN = 0.45
JUNCTION_DE_ALPHABET = "GSATEQDN"
JUNCTION_DE_LINKER_MIN = 6
JUNCTION_DE_LINKER_MAX = 12
JUNCTION_DE_DEFAULT_GENS = 5
JUNCTION_DE_DEFAULT_POP = 8
JUNCTION_DE_ELITE_K = 2

# Spec §3 Batch-1 4-rung M2 affinity attenuation bins (StaB-ddG kcal/mol, positive = weaker binding)
BATCH1_ATTEN_BINS: tuple[tuple[str, float, float, tuple[int, ...]], ...] = (
    ("R1_mild", 1.0, 2.0, (1,)),
    ("R2_mid", 2.0, 3.2, (1, 2)),
    ("R3_weak", 3.2, 4.5, (2,)),
)
BATCH1_ATTEN_BIN_MAP: dict[str, tuple[float, float]] = {r: (lo, hi) for r, lo, hi, _ in BATCH1_ATTEN_BINS}

F1_F2_AF3_BUCKETS: tuple[int, ...] = (256, 512, 768, 1024)
F0_AF3_BUCKETS: tuple[int, ...] = (256, 384, 512)
F3_FULL994_BUCKETS: tuple[int, ...] = (1280, 1536)


def _as_float(val: Any, default: float = 0.0) -> float:
    return rec._as_float(val, default)


def _as_int(val: Any, default: int = 0) -> int:
    return rec._as_int(val, default)


def _write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _in_ranges(rnum: int, ranges: Sequence[tuple[int, int]]) -> bool:
    return any(int(lo) <= int(rnum) <= int(hi) for lo, hi in ranges)


# ---------------- 1. Input-Flexible M2 Anchor Loader ----------------
def load_m2_anchors(
    summary_tsv: Path,
    *,
    m2_arm: str = "auto",
    max_parents: int = 2,
) -> tuple[str, list[dict[str, Any]]]:
    """Load top `<= max_parents` distinct-backbone `0/0/0` passing M2 anchors (`V3B_S4S5` or `V3F_LCCL`)."""
    rows = gb.read_tsv(Path(summary_tsv))
    if not rows:
        raise ValueError(f"Empty M2 summary TSV: {summary_tsv}")

    req_arm = str(m2_arm or "auto").strip().upper()
    if req_arm == "AUTO":
        detected = next(
            (str(r.get("active_arm") or "").strip().upper() for r in rows if str(r.get("active_arm") or "").strip()),
            ARM_V3B,
        )
        active_arm = detected if detected in (ARM_V3B, ARM_V3F) else ARM_V3B
    elif req_arm in (ARM_V3B, ARM_V3F):
        active_arm = req_arm
    else:
        raise ValueError(f"Unsupported --m2-arm={m2_arm!r}; expected {ARM_V3B}, {ARM_V3F}, or auto")

    has_v3b_col = any("m2_v3b_pass" in r for r in rows)
    pass_col = "m2_v3b_pass" if has_v3b_col else "m2_recovery_pass"

    eligible: list[dict[str, Any]] = []
    for r in rows:
        if _as_int(r.get("is_ctl")) == 1:
            continue
        if str(r.get("control_type") or "").strip():
            continue
        if _as_int(r.get(pass_col)) != 1:
            continue
        row_arm = str(r.get("active_arm") or active_arm).strip().upper()
        if req_arm != "AUTO" and row_arm and row_arm != active_arm:
            continue
        seq = str(r.get("sequence") or "").strip().upper()
        if not seq:
            continue
        hyg = w10.count_seq_hygiene(seq)
        if hyg["hygiene_000_ok"] != 1:
            continue
        ref_cif = ""
        for col in ("primary_cif", "ctld_comp_cif", "glyco_s1_cif", "arm2_cif", "sushi4_cif"):
            cand = str(r.get(col) or "").strip()
            if cand:
                ref_cif = cand
                break
        best_term = str(r.get("best_fusion_term") or "N").strip().upper()
        if best_term not in ("N", "C"):
            best_term = "N"
        d_n624 = _as_float(r.get("d_term_n624_glycent") or r.get("d_term_glycent"), 20.0)
        did = str(r.get("design_id") or "").strip()
        bb_id = str(r.get("parent_backbone_id") or did).strip()
        eligible.append(
            {
                **dict(r),
                "design_id": did,
                "parent_backbone_id": bb_id,
                "parent_wt_id": str(r.get("parent_wt_id") or did),
                "sequence_track": str(r.get("sequence_track") or "soluble_mpnn"),
                "active_arm": active_arm,
                "sequence": seq,
                "best_fusion_term": best_term,
                "d_term_n624_glycent": round(d_n624, 4),
                "wt_ref_cif": ref_cif,
            }
        )

    eligible.sort(
        key=lambda r: (
            -_as_float(r.get("glyco_3seed_mean_ipTM") or r.get("arm2_binder_vs_target_iptm")),
            -_as_float(r.get("ctld_comp_ipTM") or r.get("primary_ipTM") or r.get("sushi4_ipTM")),
            _as_int(r.get("full_bare_clash_3A"), 999),
            str(r.get("design_id") or ""),
        )
    )

    picked: list[dict[str, Any]] = []
    seen_bbs: set[str] = set()
    seen_seqs: set[str] = set()
    for r in eligible:
        if r["parent_backbone_id"] in seen_bbs or r["sequence"] in seen_seqs:
            continue
        seen_bbs.add(r["parent_backbone_id"])
        seen_seqs.add(r["sequence"])
        picked.append(r)
        if len(picked) >= int(max_parents):
            break

    if not picked:
        raise RuntimeError(
            f"No passing 0/0/0 M2 anchors found in {summary_tsv} (arm={active_arm}, pass_col={pass_col})"
        )
    return active_arm, picked


# ---------------- 2. Mandatory Chimeric Gal3C A3M MSA Padding ----------------
def pad_a3m_for_chimeric_fusion(
    a3m_text: str,
    *,
    full_fusion_seq: str,
    m1_start_1based: int,
    m1_end_1based: int,
) -> str:
    """Pad every homolog row of a Gal3C A3M with `'-'` outside `[m1_start_1based, m1_end_1based]`.

    - Record 0 (query): exact full fusion sequence `full_fusion_seq` (no insertions).
    - Records 1..K (homologs): `'-' * left_pad + homolog_row + '-' * right_pad`, keeping all
      lowercase insertions inside the `Gal3C` span verbatim while leaving linker + M2 as gaps.
    """
    fseq = str(full_fusion_seq).strip().upper()
    s1 = int(m1_start_1based)
    e1 = int(m1_end_1based)
    if s1 < 1 or e1 > len(fseq) or e1 < s1:
        raise ValueError(f"Invalid 1-based M1 span [{s1}, {e1}] for fusion length {len(fseq)}")
    expected_m1 = fseq[s1 - 1 : e1]
    left_pad = "-" * (s1 - 1)
    right_pad = "-" * (len(fseq) - e1)

    if not str(a3m_text or "").strip():
        return f">query\n{fseq}\n"
    recs = hall_pred.parse_a3m(a3m_text)
    if not recs:
        return f">query\n{fseq}\n"

    q_match = "".join(ch for ch in recs[0][1] if not ch.islower()).upper()
    if q_match != expected_m1:
        raise ValueError(
            f"A3M query match columns (len={len(q_match)}) do not match fusion M1 slice "
            f"[{s1}..{e1}] (len={len(expected_m1)})"
        )

    out_chunks: list[str] = [f"{recs[0][0]}\n{fseq}\n"]
    for hdr, row in recs[1:]:
        n_match = sum(1 for ch in row if not ch.islower())
        if n_match != len(expected_m1):
            raise ValueError(
                f"A3M homolog {hdr!r} has {n_match} match columns != M1 span length {len(expected_m1)}"
            )
        out_chunks.append(f"{hdr}\n{left_pad}{row}{right_pad}\n")
    return "".join(out_chunks)


def _mask_a3m_match_positions(
    a3m_text: str,
    *,
    new_query: str,
    mask_positions_0based: set[int],
) -> str:
    """Replace record-0 query with `new_query` and mask `mask_positions_0based` to `'-'` in homolog rows."""
    if not str(a3m_text or "").strip():
        return ""
    recs = hall_pred.parse_a3m(a3m_text)
    if not recs:
        return ""
    out_chunks: list[str] = [f"{recs[0][0]}\n{new_query}\n"]
    for hdr, row in recs[1:]:
        buf: list[str] = []
        m_idx = 0
        for ch in row:
            if ch.islower():
                buf.append(ch)
            else:
                buf.append("-" if m_idx in mask_positions_0based else ch)
                m_idx += 1
        out_chunks.append(f"{hdr}\n{''.join(buf)}\n")
    return "".join(out_chunks)


def build_chimeric_fusion_msa_fields(
    gal3c_msa_json: Path | Mapping[str, Any],
    *,
    full_fusion_seq: str,
    m1_start_1based: int,
    m1_end_1based: int,
    is_gal3c_7a_ctl: bool = False,
    min_homolog_seqs: int = 5,
) -> tuple[str, str, list[Any]]:
    """Build chimeric `(unpairedMsa, "", [])` for a `Gal3C x M2` fusion (`pairedMsa=""` & `templates=[]` ALWAYS)."""
    if is_gal3c_7a_ctl:
        unp_raw, _, _ = m1a.build_gal3c_7a_msa_fields(gal3c_msa_json, wt_seq=cs.GAL3C_C173S_SEQ)
        base_m1 = m1a.GAL3C_C173S_7A_SEQ
    else:
        unp_raw, _, _ = hall_pred.extract_msa_fields(gal3c_msa_json, cs.GAL3C_C173S_SEQ)
        base_m1 = cs.GAL3C_C173S_SEQ
    n_seqs = len(hall_pred.parse_a3m(unp_raw))
    if n_seqs < int(min_homolog_seqs):
        raise ValueError(
            f"Gal3C MSA has only {n_seqs} sequences (< {min_homolog_seqs}); refusing single-seq Gal3C fold!"
        )

    fseq = str(full_fusion_seq).strip().upper()
    s1 = int(m1_start_1based)
    e1 = int(m1_end_1based)
    actual_m1 = fseq[s1 - 1 : e1]
    if len(actual_m1) == len(base_m1) and actual_m1 != base_m1:
        diff_pos0 = {i for i, (a, b) in enumerate(zip(base_m1, actual_m1)) if a != b}
        illegal = sorted(diff_pos0 - GAL3C_JUNCTION_POSITIONS_0BASED)
        if illegal:
            raise ValueError(
                f"Gal3C slice differs from WT/7A core outside ±3 aa junction positions: idx0={illegal}"
            )
        unp_raw = _mask_a3m_match_positions(unp_raw, new_query=actual_m1, mask_positions_0based=diff_pos0)

    unp_pad = pad_a3m_for_chimeric_fusion(
        unp_raw,
        full_fusion_seq=fseq,
        m1_start_1based=s1,
        m1_end_1based=e1,
    )
    # Strip Gal3C pairedMsa unconditionally to prevent spurious cross-species pairing with Factor C.
    return unp_pad, "", []


# ---------------- 3. Polarity-Aware Fusion Assembly, Gated L10 & Junction DE ----------------
def get_polarity_linker_bounds(
    best_fusion_term: str,
    d_term_n624_glycent: float = 20.0,
) -> dict[str, Any]:
    """Return polarity bounds: C-term `{4,6,8}` + gated `L10_GGGGS2` (`max_len=10`); N-term `{4,6,8,10,12}`."""
    term = str(best_fusion_term).strip().upper()
    if term not in ("N", "C"):
        raise ValueError(f"Unsupported best_fusion_term={best_fusion_term!r}; expected 'N' or 'C'")
    dist = float(d_term_n624_glycent)
    if term == "C":
        return {
            "best_fusion_term": "C",
            "topology": "M2-Linker-M1",
            "min_len": 4,
            "standard_max_len": MAX_LINKER_LEN_C_TERM_STD,  # 8 aa standard cap
            "max_len": MAX_LINKER_LEN_C_TERM,               # 10 aa gated L10_GGGGS2 (strictly < 15 aa)
            "gated_lengths": (10,),
            "start_len": 4 if (0.0 < dist <= 22.0) else 6,
            "allowed_lengths": (4, 6, 8, 10),
        }
    return {
        "best_fusion_term": "N",
        "topology": "M1-Linker-M2",
        "min_len": 4,
        "standard_max_len": MAX_LINKER_LEN_N_TERM,
        "max_len": MAX_LINKER_LEN_N_TERM,  # 12 aa (never >= 15 aa!)
        "gated_lengths": (),
        "start_len": 6 if (0.0 < dist <= 22.0) else 8,
        "allowed_lengths": (4, 6, 8, 10, 12),
    }


def _apply_gal3c_mutation_map(base_seq: str, *, to_7a: bool = False, to_r186s: bool = False) -> str:
    """Apply `7A_ctl` or wet-lab `R186S` onto a 138-aa Gal3C sequence preserving its ±3 aa junctions."""
    chars = list(str(base_seq).strip().upper())
    if len(chars) != len(cs.GAL3C_C173S_SEQ):
        raise ValueError(f"Expected 138-aa Gal3C sequence, got len={len(chars)}")
    if to_7a:
        for p0 in m1a.GAL3C_7A_POSITIONS_0BASED:
            chars[p0] = "A"
    elif to_r186s:
        chars[73] = "S"
    return "".join(chars)


def assemble_batch1_fusion(
    *,
    design_id: str,
    m2_seq: str,
    m2_parent_bb: str,
    m2_parent_wt: str,
    ladder_rung: str,
    mutation_set: str,
    linker_len: int,
    best_fusion_term: str,
    is_gal3c_7a_ctl: bool = False,
    is_ctl: int = 0,
    control_type: str = "",
    append_his6: bool = False,
    module_role: str = "FUSION_BATCH1",
    custom_linker_seq: str | None = None,
    custom_linker_id: str | None = None,
    custom_m1_seq: str | None = None,
    is_junction_de: int = 0,
) -> dict[str, Any]:
    """Assemble and hygiene-verify a Batch-1 `WT_LECTIN-Gal3C x M2` fusion with wet-lab `R186S` mapping."""
    bounds = get_polarity_linker_bounds(best_fusion_term)
    if custom_linker_seq is not None:
        lseq = str(custom_linker_seq).strip().upper()
        llen = len(lseq)
        if llen < JUNCTION_DE_LINKER_MIN or llen > JUNCTION_DE_LINKER_MAX or llen >= 15:
            raise ValueError(
                f"Custom Junction-DE linker len {llen} out of bounds [{JUNCTION_DE_LINKER_MIN}, {JUNCTION_DE_LINKER_MAX}]"
            )
        lid = str(custom_linker_id or "").strip() or f"L{llen}_DE_{hashlib.sha1(lseq.encode('utf-8')).hexdigest()[:4]}"
    else:
        llen = int(linker_len)
        if llen not in BATCH1_LINKERS:
            raise ValueError(f"Unsupported linker_len={llen}; allowed keys={sorted(BATCH1_LINKERS)}")
        if llen < int(bounds["min_len"]) or llen > int(bounds["max_len"]) or llen >= 15:
            raise ValueError(
                f"Linker len {llen} out of polarity bounds [{bounds['min_len']}, {bounds['max_len']}] "
                f"for best_fusion_term={best_fusion_term!r}"
            )
        lid, lseq = BATCH1_LINKERS[llen]

    if custom_m1_seq is not None:
        raw_m1 = str(custom_m1_seq).strip().upper()
        if len(raw_m1) != len(cs.GAL3C_C173S_SEQ):
            raise ValueError(f"Custom M1 sequence len {len(raw_m1)} != 138")
        c0, c1 = GAL3C_CORE_SLICE
        ref_core_wt = cs.GAL3C_C173S_SEQ[c0:c1]
        ref_core_7a = m1a.GAL3C_C173S_7A_SEQ[c0:c1]
        if raw_m1[c0:c1] not in (ref_core_wt, ref_core_7a):
            raise ValueError(f"Custom M1 sequence for {design_id} mutated locked Gal3C core [{c0}:{c1}]!")
        m1_seq = _apply_gal3c_mutation_map(raw_m1, to_7a=is_gal3c_7a_ctl) if is_gal3c_7a_ctl else raw_m1
        # Map wetlab sequence preserving evolved junctions while applying R186S iff 7A_ctl
        base_wt_junc = raw_m1[:c0] + ref_core_wt + raw_m1[c1:]
        wetlab_m1_seq = _apply_gal3c_mutation_map(base_wt_junc, to_r186s=is_gal3c_7a_ctl)
    else:
        m1_seq = m1a.GAL3C_C173S_7A_SEQ if is_gal3c_7a_ctl else cs.GAL3C_C173S_SEQ
        wetlab_m1_seq = cs.GAL3C_C173S_R186S_SEQ if is_gal3c_7a_ctl else cs.GAL3C_C173S_SEQ

    wetlab_m1_id = "WT_LECTIN-Gal3C-C173S-R186S" if is_gal3c_7a_ctl else "WT_LECTIN-Gal3C-C173S"
    m1_id = "WT_LECTIN-Gal3C-C173S-7A_ctl" if is_gal3c_7a_ctl else "WT_LECTIN-Gal3C-C173S"

    m2_hyg = w10.count_seq_hygiene(m2_seq)
    lnk_hyg = w10.count_seq_hygiene(lseq)
    if m2_hyg["hygiene_000_ok"] != 1:
        raise ValueError(f"M2 arm of {design_id} violates 0/0/0 hygiene: {m2_hyg}")
    if lnk_hyg["hygiene_000_ok"] != 1:
        raise ValueError(f"Linker {lid} violates 0/0/0 hygiene: {lnk_hyg}")

    fus = cs.assemble_directed_fusion_sequence(
        m2_seq=m2_seq,
        m1_seq=m1_seq,
        linker_seq=lseq,
        best_fusion_term=best_fusion_term,
        is_wt_lectin=True,
        append_his6=append_his6,
    )
    wetlab_fus = cs.assemble_directed_fusion_sequence(
        m2_seq=m2_seq,
        m1_seq=wetlab_m1_seq,
        linker_seq=lseq,
        best_fusion_term=best_fusion_term,
        is_wt_lectin=True,
        append_his6=append_his6,
    )
    if int(fus["cys_cnt"]) != 0 or int(fus["sequon_cnt"]) != 0:
        raise ValueError(f"Fusion {design_id} has Cys={fus['cys_cnt']} or sequon={fus['sequon_cnt']}")
    if int(fus["pro_cnt"]) != 9:
        raise ValueError(f"Expected exact 9 native Gal3C Prolines on {design_id}, got {fus['pro_cnt']}")
    m1_s0 = int(fus["m1_start"]) - 1
    actual_pro = {i for i, ch in enumerate(str(fus["sequence"])) if ch == "P"}
    expected_pro = {m1_s0 + p for p in GAL3C_NATIVE_PRO_IDX0}
    if actual_pro != expected_pro:
        raise ValueError(
            f"Proline positions on {design_id} do not match exact 9 native Gal3C Prolines: "
            f"actual={sorted(actual_pro)} expected={sorted(expected_pro)}"
        )

    return {
        **w10.make_lineage_fields(
            module_role=module_role,
            parent_backbone_id=m2_parent_bb,
            sequence_track="wt_lectin_fusion",
            parent_wt_id=m2_parent_wt,
            ladder_rung=ladder_rung,
            mutation_set=mutation_set,
            linker_id=lid,
            oracle_seed="1",
            seq=str(fus["sequence"]),
        ),
        **fus,
        "design_id": design_id,
        "m1_id": m1_id,
        "m1_seq": m1_seq,
        "m2_id": m2_parent_wt,
        "linker_len": llen,
        "linker_seq": lseq,
        "m2_pro_cnt": int(m2_hyg["pro_cnt"]),
        "linker_pro_cnt": int(lnk_hyg["pro_cnt"]),
        "is_ctl": int(is_ctl),
        "control_type": str(control_type),
        "is_gal3c_7a_ctl": int(is_gal3c_7a_ctl),
        "is_junction_de": int(is_junction_de),
        "wetlab_m1_equivalent": wetlab_m1_id,
        "wetlab_sequence": str(wetlab_fus["sequence"]),
        "his6_term": "C" if append_his6 else "none",
    }


def decide_batch1_next_linker_length(
    cur_len: int,
    eval_metrics: Mapping[str, Any],
    visited_lengths: Sequence[int] | set[int],
    *,
    best_fusion_term: str,
) -> tuple[int | None, str]:
    """Polarity-aware `±2 aa` closed-loop linker controller with Hard-Gated C-term `L10_GGGGS2`.

    Hard Gate on C-term `L10_GGGGS2`:
      ONLY step `8 -> 10` for `best_fusion_term == 'C'` when `fusion_n523_gly_c45 == 0` AND
      `n523_only_gly_c45 == 0` AND (`dual_engagement_ok == 0` OR `stretch_frac > 0.85`).
      Never evaluate `L10` if `L8` already passes `dual_engagement_ok == 1` and `stretch_frac <= 0.85`.
    """
    term = str(best_fusion_term).strip().upper()
    bounds = get_polarity_linker_bounds(term)
    min_len = int(bounds["min_len"])
    max_len = int(bounds["max_len"])
    visited_set = {int(v) for v in visited_lengths}

    n523_hit = (
        _as_int(eval_metrics.get("fusion_n523_gly_c45")) > 0
        or _as_int(eval_metrics.get("n523_only_gly_c45")) > 0
    )
    apo_collapsed = _as_int(eval_metrics.get("apo_intra_domain_contacts")) > 10
    l8_needs_l10 = (
        _as_int(eval_metrics.get("dual_engagement_ok")) == 0
        or _as_float(eval_metrics.get("stretch_frac")) > 0.85
    )

    if n523_hit:
        target, reason = int(cur_len) - 2, "shrink_n523_roam"
    elif apo_collapsed:
        target, reason = int(cur_len) + 2, "grow_apo_collapse"
        if term == "C" and target == 10 and not l8_needs_l10:
            return None, "converged"
    elif l8_needs_l10:
        target = int(cur_len) + 2
        reason = "grow_gated_c_term_l10" if (term == "C" and target == 10) else "grow_strain_or_unengaged"
    else:
        target, reason = int(cur_len) - 2, "probe_tighter_avidity"

    if target < min_len or target > max_len or target not in BATCH1_LINKERS or target in visited_set:
        return None, "converged"
    return target, reason


def compute_junction_de_fitness(metrics: Mapping[str, Any]) -> float:
    """Compute AF3-guided Junction DE fitness: `dual_ok + dual_m1_glyco_ipTM + prot_ipTM - 2*I(n523>0) - 0.5*apo_collapse - 1.0*I(m2_ctld>0) - 0.5*I(clash>0)`."""
    dual_ok = 1.0 if _as_int(metrics.get("dual_engagement_ok")) == 1 else 0.0
    gly_ip = _as_float(
        metrics.get("dual_m1_glyco_ipTM") if metrics.get("dual_m1_glyco_ipTM") not in (None, "") else metrics.get("m1_glyco_ipTM"),
        0.0,
    )
    prot_ip = _as_float(
        metrics.get("dual_prot_ipTM") if metrics.get("dual_prot_ipTM") not in (None, "") else metrics.get("prot_ipTM"),
        0.0,
    )
    n523_pen = 2.0 if (
        _as_int(metrics.get("fusion_n523_gly_c45")) > 0 or _as_int(metrics.get("n523_only_gly_c45")) > 0
    ) else 0.0
    apo_col = 0.5 if (
        _as_int(metrics.get("apo_intra_domain_contacts")) > 10
        or (metrics.get("apo_noncollapse_ok") not in (None, "") and _as_int(metrics.get("apo_noncollapse_ok"), 1) == 0)
    ) else 0.0
    m2_ctld_pen = 1.0 if _as_int(metrics.get("m2_ctld_c45")) > 0 else 0.0
    clash_pen = 0.5 if _as_int(metrics.get("full_bare_clash_3A")) > 0 else 0.0
    return round(dual_ok + gly_ip + prot_ip - n523_pen - apo_col - m2_ctld_pen - clash_pen, 4)


def mutate_fusion_junction_and_linker(
    *,
    m2_seq: str,
    linker_seq: str,
    m1_seq: str,
    best_fusion_term: str,
    rng: np.random.Generator,
    seen_keys: set[tuple[str, str, str]] | None = None,
    max_tries: int = 96,
) -> tuple[str, str, str]:
    """Mutate ONLY linker (`6..12 aa`, `GSATEQDN`, `0/0/0`) + `±3 aa` M2/Gal3C junctions (strictly locking cores + 9 Pros)."""
    term = str(best_fusion_term).strip().upper()
    if term not in ("N", "C"):
        raise ValueError(f"Unsupported best_fusion_term={best_fusion_term!r}")
    m2 = str(m2_seq).strip().upper()
    lnk = str(linker_seq).strip().upper()
    m1 = str(m1_seq).strip().upper()
    if len(m2) < 6 or len(m1) != len(cs.GAL3C_C173S_SEQ):
        raise ValueError(f"Invalid lengths for Junction DE: len(m2)={len(m2)}, len(m1)={len(m1)}")

    if term == "C":
        m2_core, m2_junc = m2[:-3], list(m2[-3:])
        m1_junc, m1_core = list(m1[:3]), m1[3:]
    else:
        m2_junc, m2_core = list(m2[:3]), m2[3:]
        m1_core, m1_junc = m1[:-3], list(m1[-3:])

    alphabet = list(JUNCTION_DE_ALPHABET)
    seen = seen_keys if seen_keys is not None else set()

    for _ in range(int(max_tries)):
        cand_lnk = list(lnk)
        # Ensure linker enters [6, 12] if seeded from L4
        while len(cand_lnk) < JUNCTION_DE_LINKER_MIN:
            cand_lnk.insert(int(rng.integers(0, len(cand_lnk) + 1)), alphabet[int(rng.integers(0, len(alphabet)))])
        while len(cand_lnk) > JUNCTION_DE_LINKER_MAX:
            cand_lnk.pop(int(rng.integers(0, len(cand_lnk))))

        op = int(rng.integers(0, 4))
        if op == 0 and len(cand_lnk) < JUNCTION_DE_LINKER_MAX:
            cand_lnk.insert(int(rng.integers(0, len(cand_lnk) + 1)), alphabet[int(rng.integers(0, len(alphabet)))])
        elif op == 1 and len(cand_lnk) > JUNCTION_DE_LINKER_MIN:
            cand_lnk.pop(int(rng.integers(0, len(cand_lnk))))
        else:
            n_sub = int(rng.integers(1, 3))
            for _ in range(n_sub):
                pos = int(rng.integers(0, len(cand_lnk)))
                cand_lnk[pos] = alphabet[int(rng.integers(0, len(alphabet)))]

        cand_m2_j = list(m2_junc)
        cand_m1_j = list(m1_junc)
        if float(rng.random()) < 0.55:
            pos = int(rng.integers(0, 3))
            cand_m2_j[pos] = alphabet[int(rng.integers(0, len(alphabet)))]
        if float(rng.random()) < 0.55:
            pos = int(rng.integers(0, 3))
            cand_m1_j[pos] = alphabet[int(rng.integers(0, len(alphabet)))]

        new_lnk = "".join(cand_lnk)
        if term == "C":
            new_m2 = m2_core + "".join(cand_m2_j)
            new_m1 = "".join(cand_m1_j) + m1_core
            full_seq = new_m2 + new_lnk + new_m1
            m1_s0 = len(new_m2) + len(new_lnk)
        else:
            new_m2 = "".join(cand_m2_j) + m2_core
            new_m1 = m1_core + "".join(cand_m1_j)
            full_seq = new_m1 + new_lnk + new_m2
            m1_s0 = 0

        key = (new_m2, new_lnk, new_m1)
        if key == (m2, lnk, m1) or key in seen:
            continue
        if not (JUNCTION_DE_LINKER_MIN <= len(new_lnk) <= JUNCTION_DE_LINKER_MAX):
            continue
        # Strict 0/0/0 on M2 + linker AND 0 Cys / 0 sequon on full fusion (catches cross-boundary sequons!)
        if w10.count_seq_hygiene(new_m2)["hygiene_000_ok"] != 1:
            continue
        if w10.count_seq_hygiene(new_lnk)["hygiene_000_ok"] != 1:
            continue
        full_hyg = w10.count_seq_hygiene(full_seq)
        if full_hyg["cys_cnt"] != 0 or full_hyg["sequon_cnt"] != 0 or full_hyg["pro_cnt"] != 9:
            continue
        actual_pro = {i for i, ch in enumerate(full_seq) if ch == "P"}
        expected_pro = {m1_s0 + p for p in GAL3C_NATIVE_PRO_IDX0}
        if actual_pro != expected_pro:
            continue
        return key

    raise RuntimeError("mutate_fusion_junction_and_linker could not generate a valid 0/0/0 mutant within max_tries")


def apply_m2_junction_patch(
    target_m2_seq: str,
    *,
    evolved_m2_seq: str,
    best_fusion_term: str,
) -> str:
    """Transfer evolved `±3 aa` M2 junction onto an attenuated rung (`R2_mid`/`R3_weak`), preserving 0/0/0 hygiene."""
    t_seq = str(target_m2_seq).strip().upper()
    e_seq = str(evolved_m2_seq).strip().upper()
    if len(t_seq) < 6 or len(e_seq) < 6:
        return t_seq
    term = str(best_fusion_term).strip().upper()
    cand = (t_seq[:-3] + e_seq[-3:]) if term == "C" else (e_seq[:3] + t_seq[3:])
    if w10.count_seq_hygiene(cand)["hygiene_000_ok"] == 1:
        return cand
    return t_seq


def run_junction_directed_evolution(
    *,
    runner: Any,
    seed_step: Mapping[str, Any],
    p_row: Mapping[str, Any],
    active_arm: str,
    ctld_seq: str,
    ctld_msa: tuple[str, str, list[Any]],
    c_start: int,
    c_n523: int,
    c_n624: int,
    full_bare_atoms: Sequence[Mapping[str, Any]],
    gal3c_msa_json: Path,
    af3_root: Path,
    n_generations: int = JUNCTION_DE_DEFAULT_GENS,
    pop_size: int = JUNCTION_DE_DEFAULT_POP,
    elite_k: int = JUNCTION_DE_ELITE_K,
    rng_seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Bounded `n_generations x pop_size` (`<= 40` AF3 evals) elitist Junction DE fallback on the live `AF3HotRunner`."""
    wt_id = str(p_row["parent_wt_id"])
    bb_id = str(p_row["parent_backbone_id"])
    term = str(seed_step["best_fusion_term"]).strip().upper()
    seed_m2 = str(seed_step["sequence"])[int(seed_step["m2_start"]) - 1 : int(seed_step["m2_end"])]
    seed_lnk = str(seed_step.get("linker_seq") or BATCH1_LINKERS.get(int(seed_step.get("linker_len", 8)), ("", "GGGSGGGS"))[1])
    seed_m1 = str(seed_step.get("m1_seq") or cs.GAL3C_C173S_SEQ)

    rng = np.random.default_rng(int(rng_seed))
    max_evals = max(1, int(n_generations) * int(pop_size))
    seen_keys: set[tuple[str, str, str]] = {(seed_m2, seed_lnk, seed_m1)}

    seed_fit = compute_junction_de_fitness(seed_step)
    elites: list[tuple[float, tuple[str, str, str], dict[str, Any]]] = [
        (seed_fit, (seed_m2, seed_lnk, seed_m1), dict(seed_step))
    ]
    de_rows: list[dict[str, Any]] = []
    evals_used = 0

    for gen in range(1, int(n_generations) + 1):
        gen_records: list[tuple[float, tuple[str, str, str], dict[str, Any]]] = []
        for idx_v in range(1, int(pop_size) + 1):
            if evals_used >= max_evals:
                break
            _, (par_m2, par_lnk, par_m1), _ = elites[(idx_v - 1) % len(elites)]
            try:
                cand_m2, cand_lnk, cand_m1 = mutate_fusion_junction_and_linker(
                    m2_seq=par_m2,
                    linker_seq=par_lnk,
                    m1_seq=par_m1,
                    best_fusion_term=term,
                    rng=rng,
                    seen_keys=seen_keys,
                )
            except RuntimeError:
                continue
            seen_keys.add((cand_m2, cand_lnk, cand_m1))
            evals_used += 1

            did = f"WT_LECTIN-Gal3C__{wt_id}_{p_row['ladder_rung']}__DEg{gen}v{idx_v}"
            fus = assemble_batch1_fusion(
                design_id=did,
                m2_seq=cand_m2,
                m2_parent_bb=bb_id,
                m2_parent_wt=wt_id,
                ladder_rung=str(p_row["ladder_rung"]),
                mutation_set=str(p_row.get("mutation_set") or ""),
                linker_len=len(cand_lnk),
                best_fusion_term=term,
                module_role="FUSION_BATCH1_F1_DE",
                custom_linker_seq=cand_lnk,
                custom_m1_seq=cand_m1,
                is_junction_de=1,
            )
            fseq = str(fus["sequence"])
            m2_rng = (int(fus["m2_start"]), int(fus["m2_end"]))
            m1_rng = (int(fus["m1_start"]), int(fus["m1_end"]))
            lnk_rng = (int(fus["linker_start"]), int(fus["linker_end"]))
            chim_msa = build_chimeric_fusion_msa_fields(
                gal3c_msa_json,
                full_fusion_seq=fseq,
                m1_start_1based=m1_rng[0],
                m1_end_1based=m1_rng[1],
                is_gal3c_7a_ctl=False,
            )

            # (1) apo_fusion (256)
            jn_apo = f"{did}_apo_s1".lower()
            cp_apo, _, cf_apo = rec._run_or_load_af3(
                runner,
                af3_root / "junction_de" / "apo",
                jn_apo,
                build_batch1_af3_json(name=jn_apo, target_seq=None, target_msa_fields=None, binder_seq=fseq, binder_msa_fields=chim_msa, seed=1),
            )
            apo_m = cs.compute_apo_intra_domain_contacts(cp_apo, m2_range=m2_rng, m1_range=m1_rng)
            apo_m1_plddt = compute_span_plddt(cf_apo, cp_apo, chain_id="B", res_range=m1_rng)
            apo_m2_plddt = compute_span_plddt(cf_apo, cp_apo, chain_id="B", res_range=m2_rng)

            # (2) dual_n523_n624 (1024)
            jn_d = f"{did}_dual_n523_n624_s1".lower()
            cp_d, sm_d, cf_d = rec._run_or_load_af3(
                runner,
                af3_root / "junction_de" / "dual_n523_n624",
                jn_d,
                build_batch1_af3_json(
                    name=jn_d,
                    target_seq=ctld_seq,
                    target_msa_fields=ctld_msa,
                    binder_seq=fseq,
                    binder_msa_fields=chim_msa,
                    glycan_anchors_1based=(int(c_n523), int(c_n624)),
                    seed=1,
                ),
            )
            sc_d = score_batch1_fusion_complex(
                cif_path=cp_d,
                summary=sm_d,
                confidences=cf_d,
                active_arm=active_arm,
                target_fb_start=c_start,
                glycan_mode="dual",
                m2_range=m2_rng,
                m1_range=m1_rng,
                linker_range=lnk_rng,
                full_bare_atoms=full_bare_atoms,
                n624_local_anchor=int(c_n624),
            )

            # (3) For C-term len >= 10 with dual pass, also verify n523_only == 0
            n523_only_c45: int | str = ""
            if term == "C" and len(cand_lnk) >= 10 and int(sc_d["dual_engagement_ok"]) == 1:
                jn_523 = f"{did}_n523_only_s1".lower()
                cp_523, sm_523, cf_523 = rec._run_or_load_af3(
                    runner,
                    af3_root / "junction_de" / "n523_only",
                    jn_523,
                    build_batch1_af3_json(
                        name=jn_523,
                        target_seq=ctld_seq,
                        target_msa_fields=ctld_msa,
                        binder_seq=fseq,
                        binder_msa_fields=chim_msa,
                        glycan_anchors_1based=(int(c_n523),),
                        seed=1,
                    ),
                )
                sc_523 = score_batch1_fusion_complex(
                    cif_path=cp_523,
                    summary=sm_523,
                    confidences=cf_523,
                    active_arm=active_arm,
                    target_fb_start=c_start,
                    glycan_mode="n523_only",
                    m2_range=m2_rng,
                    m1_range=m1_rng,
                    linker_range=lnk_rng,
                    full_bare_atoms=full_bare_atoms,
                )
                n523_only_c45 = int(sc_523["fusion_n523_gly_c45"])
                if n523_only_c45 > 0:
                    sc_d = {**sc_d, "dual_engagement_ok": 0}

            rec_row: dict[str, Any] = {
                **fus,
                "active_arm": active_arm,
                "iter_idx": gen,
                "de_gen": gen,
                "de_variant": idx_v,
                "de_eval_idx": evals_used,
                "dual_checked": 1,
                "n523_only_gly_c45": n523_only_c45,
                "l10_n523_gate_ok": int(sc_d["fusion_n523_gly_c45"] == 0 and (n523_only_c45 in ("", 0))),
                "m2_evolved_seq": cand_m2,
                **apo_m,
                "apo_m1_pLDDT": apo_m1_plddt,
                "apo_m2_pLDDT": apo_m2_plddt,
                **sc_d,
            }
            fit = compute_junction_de_fitness(rec_row)
            rec_row["de_fitness"] = fit
            rec_row["next_linker_len"] = ""
            rec_row["decision_reason"] = f"junction_de_g{gen}v{idx_v}"
            de_rows.append(rec_row)
            gen_records.append((fit, (cand_m2, cand_lnk, cand_m1), rec_row))

        # Elitist update
        pool = elites + gen_records
        pool.sort(
            key=lambda x: (
                int(x[2].get("dual_engagement_ok", 0)),
                int(x[2].get("apo_noncollapse_ok", 0)),
                int(x[2].get("full_bare_0clash_ok", 0)),
                float(x[0]),
            ),
            reverse=True,
        )
        elites = pool[: max(1, int(elite_k))]
        if evals_used >= max_evals:
            break

    if not de_rows:
        return [], None
    best_de = max(
        de_rows,
        key=lambda r: (
            int(r["dual_engagement_ok"]),
            int(r["apo_noncollapse_ok"]),
            int(r["full_bare_0clash_ok"]),
            float(r["de_fitness"]),
            -int(r["linker_len"]),
        ),
    )
    return de_rows, best_de


# ---------------- 4. Stage F0 M2 Affinity Attenuation Ladder (StaB-ddG + ThermoMPNN-D + tmol) ----------------
def identify_m2_attenuation_rim_and_core(
    complex_atoms: Sequence[Mapping[str, Any]],
    *,
    binder_chain: str = "A",
    target_chain: str = "B",
    glycan_xyz: np.ndarray | None = None,
    min_glycan_dist_a: float = 6.0,
    contact_cutoff: float = 4.5,
) -> tuple[list[dict[str, Any]], list[int], list[int]]:
    """Identify peripheral rim (`0.15<=RASA<=0.50`, `<=2` contacts, `d_gly>=6 A`), core (`>=3`), and distal surface."""
    rim_raw, core_raw = w10.identify_m2_rim_and_core_residues(
        complex_atoms,
        binder_chain=binder_chain,
        target_chain=target_chain,
        contact_cutoff=contact_cutoff,
    )
    b_atoms = [a for a in complex_atoms if str(a["chain"]) == binder_chain]
    t_atoms = [a for a in complex_atoms if str(a["chain"]) == target_chain]
    if not b_atoms or not t_atoms:
        return [], [], []

    by_res_xyz: dict[int, np.ndarray] = {}
    for a in b_atoms:
        by_res_xyz.setdefault(int(a["resnum"]), []).append(a["xyz"])
    res_xyz_arr = {r: np.asarray(pts, dtype=np.float64) for r, pts in by_res_xyz.items()}

    # Filter rim residues strictly by d_gly >= min_glycan_dist_a when glycan coordinates are supplied
    rim_filtered: list[dict[str, Any]] = []
    for r in rim_raw:
        rnum = int(r["resnum"])
        d_gly = 999.0
        if glycan_xyz is not None and len(glycan_xyz) > 0 and rnum in res_xyz_arr:
            d_gly = float(np.linalg.norm(res_xyz_arr[rnum][:, None, :] - glycan_xyz[None, :, :], axis=-1).min())
        if d_gly >= float(min_glycan_dist_a):
            rc = dict(r)
            rc["min_dist_a3g3f"] = round(d_gly, 3)
            rim_filtered.append(rc)

    # Identify distal non-contacting surface residues (>= 10 A from target) for StaB-ddG sign calibration
    t_xyz = np.asarray([a["xyz"] for a in t_atoms], dtype=np.float64)
    distal_surf: list[int] = []
    for rnum in sorted(res_xyz_arr):
        if rnum in set(core_raw):
            continue
        d_t = float(np.linalg.norm(res_xyz_arr[rnum][:, None, :] - t_xyz[None, :, :], axis=-1).min())
        if d_t >= 10.0:
            distal_surf.append(rnum)
    if not distal_surf:
        # Fallback: pick residue furthest from target
        distal_surf = [
            max(
                sorted(res_xyz_arr),
                key=lambda r: float(np.linalg.norm(res_xyz_arr[r][:, None, :] - t_xyz[None, :, :], axis=-1).min()),
            )
        ]
    return rim_filtered, core_raw, distal_surf


def build_pan_interface_r5_ctl(
    wt_seq: str,
    core_positions: Sequence[int],
    rim_residues: Sequence[Mapping[str, Any] | int] = (),
    *,
    n_muts_min: int = 10,
    n_muts_max: int = 12,
) -> dict[str, Any]:
    """Build a pan-interface `R5_ctl` knockout mutating 10–12 residues spread across the entire binding face (`0/0/0`)."""
    s = str(wt_seq).strip().upper()
    core_sorted = sorted({int(p) for p in core_positions if 1 <= int(p) <= len(s)})
    rim_sorted = sorted(
        {
            int(r["resnum"]) if isinstance(r, Mapping) else int(r)
            for r in rim_residues
            if 1 <= (int(r["resnum"]) if isinstance(r, Mapping) else int(r)) <= len(s)
        }
        - set(core_sorted)
    )

    def _spread_pick(pool: list[int], k: int) -> list[int]:
        if k <= 0 or not pool:
            return []
        if len(pool) <= k:
            return list(pool)
        if k == 1:
            return [pool[len(pool) // 2]]
        idxs = sorted({int(round(i * (len(pool) - 1) / (k - 1))) for i in range(k)})
        picked = [pool[i] for i in idxs]
        if len(picked) < k:
            seen = set(picked)
            for p in pool:
                if p not in seen:
                    picked.append(p)
                    seen.add(p)
                    if len(picked) >= k:
                        break
        return sorted(picked[:k])

    target_k = int(n_muts_max)
    if len(core_sorted) >= target_k:
        chosen = _spread_pick(core_sorted, target_k)
        backup = [p for p in core_sorted if p not in set(chosen)] + rim_sorted
    else:
        need_rim = max(0, target_k - len(core_sorted))
        rim_pick = _spread_pick(rim_sorted, need_rim)
        chosen = sorted(core_sorted + rim_pick)
        backup = [p for p in rim_sorted if p not in set(rim_pick)]

    # If still fewer than n_muts_min on tiny synthetic test proteins, pad with evenly spaced sequence positions
    if len(chosen) < int(n_muts_min) and len(s) > len(chosen):
        chosen_set = set(chosen)
        rem_all = [p for p in range(1, len(s) + 1) if p not in chosen_set]
        chosen = sorted(chosen + _spread_pick(rem_all, min(int(n_muts_min) - len(chosen), len(rem_all))))

    chars_ctl = list(s)
    ctl_muts: list[str] = []
    mut_tuples: list[tuple[int, str, str]] = []
    base_aas = ("E", "D", "K", "A")

    for idx, pos in enumerate(chosen + backup):
        if len(ctl_muts) >= target_k:
            break
        orig = chars_ctl[pos - 1]
        if orig in ("K", "R", "H"):
            prefs = ("E", "D", "A", "K")
        elif orig in ("D", "E"):
            prefs = ("K", "A", "E", "D")
        else:
            rot = idx % len(base_aas)
            prefs = base_aas[rot:] + base_aas[:rot]
        for cand_aa in prefs:
            if cand_aa == orig:
                continue
            chars_ctl[pos - 1] = cand_aa
            if w10.count_seq_hygiene("".join(chars_ctl))["hygiene_000_ok"] == 1:
                ctl_muts.append(f"{orig}{pos}{cand_aa}")
                mut_tuples.append((pos, orig, cand_aa))
                break
            chars_ctl[pos - 1] = orig

    return {
        "mut_tuple": tuple(mut_tuples),
        "mutation_set": ",".join(ctl_muts) if ctl_muts else "SCRAMBLE",
        "stabddg_mut": "",
        "n_mut": len(ctl_muts),
        "sequence": "".join(chars_ctl),
        "is_r5_ctl": True,
    }


def evaluate_f0_r5_ctl_pose_gate(bare_pose_ipTM: float, anc_c: int, pose_rmsd: float) -> int:
    """Evaluate Stage F0c `R5_ctl` knockout gate: unbound (`ipTM < 0.35`) and displaced (`anc_c == 0` or `RMSD > 5.0 A`)."""
    return int(float(bare_pose_ipTM) < 0.35 and (int(anc_c) == 0 or float(pose_rmsd) > 5.0))


def _spearman_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute Spearman rank correlation in pure NumPy (0.0 if < 3 points or zero variance)."""
    n = min(len(xs), len(ys))
    if n < 3:
        return 0.0

    def _ranks(vals: Sequence[float]) -> np.ndarray:
        arr = np.asarray(vals[:n], dtype=np.float64)
        order = np.argsort(arr, kind="mergesort")
        ranks = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg_r
            i = j + 1
        return ranks

    rx = _ranks(xs)
    ry = _ranks(ys)
    dx = rx - rx.mean()
    dy = ry - ry.mean()
    denom = float(np.sqrt((dx * dx).sum() * (dy * dy).sum()))
    return round(float((dx * dy).sum() / denom), 4) if denom > 1e-12 else 0.0


def select_batch1_four_rung_ladder(
    scored_candidates: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select `R1_mild, R2_mid, R3_weak` under `ThermoMPNN-D` fold gate, ordered by `StaB-ddG + tmol` (NEVER AF3 ipTM!)."""
    fold_pass: list[dict[str, Any]] = []
    for row in scored_candidates:
        if _as_int(row.get("is_r5_ctl")) == 1 or _as_int(row.get("is_calibration")) == 1:
            continue
        n_mut = _as_int(row.get("n_mut"), 1)
        ddg_raw = row.get("thermompnn_ddg_fold")
        if ddg_raw in (None, ""):
            continue
        ddg_f = float(ddg_raw)
        max_const = _as_float(row.get("thermompnn_max_single_ddg"), ddg_f)
        if n_mut == 1:
            if ddg_f > 0.5:
                continue
        else:
            if ddg_f > 1.0 or max_const > 0.5:
                continue
        rc = dict(row)
        s_val = _as_float(row.get("stabddg_mean"))
        t_val = _as_float(row.get("tmol_delta_dE_bind"))
        rc["consensus_ddg_bind"] = round(0.5 * s_val + 0.5 * t_val, 4)
        fold_pass.append(rc)

    spearman = _spearman_corr(
        [_as_float(x.get("stabddg_mean")) for x in fold_pass],
        [_as_float(x.get("tmol_delta_dE_bind")) for x in fold_pass],
    )
    meta = {"n_fold_pass": len(fold_pass), "stab_tmol_spearman": spearman}
    if not fold_pass:
        return [], meta

    fold_pass.sort(key=lambda x: (_as_float(x.get("stabddg_mean")), _as_float(x.get("tmol_delta_dE_bind"))))
    chosen: list[dict[str, Any]] = []
    used_muts: set[str] = set()

    for rung_id, lo, hi, allowed_nmut in BATCH1_ATTEN_BINS:
        mid = 0.5 * (lo + hi)
        pool_scope = [x for x in fold_pass if x["mutation_set"] not in used_muts and _as_int(x.get("n_mut"), 1) in allowed_nmut]
        if not pool_scope:
            pool_scope = [x for x in fold_pass if x["mutation_set"] not in used_muts]
        if not pool_scope:
            break
        in_bin = [x for x in pool_scope if lo <= _as_float(x.get("stabddg_mean")) <= hi]
        concordant_in_bin = [x for x in in_bin if _as_float(x.get("tmol_delta_dE_bind")) > 0.0]
        if concordant_in_bin:
            pick = min(concordant_in_bin, key=lambda x: abs(_as_float(x.get("stabddg_mean")) - mid))
            in_range = 1
        elif in_bin:
            pick = min(in_bin, key=lambda x: abs(_as_float(x.get("stabddg_mean")) - mid))
            in_range = 1
        else:
            pick = min(pool_scope, key=lambda x: abs(_as_float(x.get("stabddg_mean")) - mid))
            in_range = 0
        used_muts.add(str(pick["mutation_set"]))
        p_out = dict(pick)
        p_out["ladder_rung"] = rung_id
        p_out["rung_target_lo"] = lo
        p_out["rung_target_hi"] = hi
        p_out["rung_in_target_bin"] = in_range
        p_out["stab_tmol_concordant"] = int(
            spearman >= 0.40 or (_as_float(pick.get("stabddg_mean")) > 0.0 and _as_float(pick.get("tmol_delta_dE_bind")) > 0.0)
        )
        chosen.append(p_out)

    # Guarantee monotonic StaB-ddG order across R1_mild -> R2_mid -> R3_weak
    chosen.sort(key=lambda x: _as_float(x.get("stabddg_mean")))
    rung_names = [r for r, _, _, _ in BATCH1_ATTEN_BINS]
    for idx, item in enumerate(chosen):
        rid = rung_names[idx]
        lo_f, hi_f = BATCH1_ATTEN_BIN_MAP[rid]
        item["ladder_rung"] = rid
        item["rung_target_lo"] = lo_f
        item["rung_target_hi"] = hi_f
        item["rung_in_target_bin"] = int(lo_f <= _as_float(item.get("stabddg_mean")) <= hi_f)
    return chosen, meta


# ---------------- 5. AF3 Input Builders & Unified Ternary Scoring ----------------
def slice_factor_c_span_msa(
    full_bare_json: Path | Mapping[str, Any],
    *,
    fb_start: int,
    fb_end: int,
    expected_cys: int | None = None,
) -> tuple[str, tuple[str, str, list[Any]]]:
    """Slice Factor C sequence and A3M MSA cleanly from `full_bare_data.json`."""
    seq, msa_fields = v3.slice_lccl_ctld_sushi4_msa(
        full_bare_json, fb_start=int(fb_start), fb_end=int(fb_end)
    )
    if expected_cys is not None and seq.count("C") != int(expected_cys):
        raise ValueError(f"Span {fb_start}..{fb_end} has {seq.count('C')} Cys != expected {expected_cys}")
    return seq, msa_fields


def build_batch1_af3_json(
    *,
    name: str,
    target_seq: str | None,
    target_msa_fields: tuple[str, str, list[Any]] | None,
    binder_seq: str,
    binder_msa_fields: tuple[str, str, list[Any]],
    glycan_anchors_1based: Sequence[int] = (),
    homodimer: bool = False,
    seed: int = 1,
) -> dict[str, Any]:
    """Build AF3 v1 JSON for apo, homodimer, bare, single-glycan, dual-glycan, or full994 fusion states."""
    b_seq = str(binder_seq).strip().upper()
    b_unp, b_par, b_tpl = binder_msa_fields

    if homodimer:
        return {
            "name": str(name).lower(),
            "modelSeeds": [int(seed)],
            "dialect": "alphafold3",
            "version": 1,
            "sequences": [
                {"protein": {"id": "A", "sequence": b_seq, "unpairedMsa": b_unp, "pairedMsa": b_par, "templates": list(b_tpl)}},
                {"protein": {"id": "B", "sequence": b_seq, "unpairedMsa": b_unp, "pairedMsa": b_par, "templates": list(b_tpl)}},
            ],
        }

    if target_seq is None:
        return {
            "name": str(name).lower(),
            "modelSeeds": [int(seed)],
            "dialect": "alphafold3",
            "version": 1,
            "sequences": [
                {"protein": {"id": "B", "sequence": b_seq, "unpairedMsa": b_unp, "pairedMsa": b_par, "templates": list(b_tpl)}}
            ],
        }

    t_seq = str(target_seq).strip().upper()
    chains: list[dict[str, Any]] = [
        {"type": "protein", "id": "A", "mutable": False, "sequence": t_seq},
        {"type": "protein", "id": "B", "mutable": False, "sequence": b_seq},
    ]
    for anchor_pos in glycan_anchors_1based:
        pos = int(anchor_pos)
        if not (1 <= pos <= len(t_seq)) or t_seq[pos - 1] != "N":
            raise ValueError(f"Invalid glycan anchor {pos} in target_seq (len={len(t_seq)})")
        chains.append(
            {
                "type": "glycan",
                "anchor_chain": "A",
                "anchor_res_1based": pos,
                "glycoform": "A3G3F",
            }
        )

    msa_cache: dict[tuple[str, str], tuple[str, str, list[Any]]] = {("", b_seq): (b_unp, b_par, list(b_tpl))}
    if target_msa_fields is not None:
        msa_cache[("", t_seq)] = target_msa_fields
    return hall_pred.build_state_af3_json(
        name=str(name).lower(),
        state_spec={"name": str(name).lower(), "chains": chains},
        protomer_seqs={},
        msa_cache=msa_cache,
        seed=int(seed),
    )


def extract_decomposed_fusion_iptms(
    summary: Mapping[str, Any],
    *,
    glycan_mode: str,
) -> dict[str, float]:
    """Extract `prot_ipTM` (`chain_pair_iptm[B][A]`) and N624 `m1_glyco_ipTM` (immune to `1/13` dilution)."""
    pair = summary.get("chain_pair_iptm") or []
    chain_iptm = summary.get("chain_iptm") or []
    overall = float(summary.get("iptm") or 0.0)

    prot_iptm = overall
    if len(pair) >= 2 and len(pair[1]) >= 1 and pair[1][0] is not None:
        prot_iptm = float(pair[1][0])
    elif len(chain_iptm) >= 2 and chain_iptm[1] is not None:
        prot_iptm = float(chain_iptm[1])

    # In AF3 JSON chain order: 0=A(target), 1=B(fusion), 2..13=first 12-sugar A3G3F, 14..25=second 12-sugar A3G3F
    gly_vals: list[float] = []
    if len(pair) >= 2 and len(pair[1]) > 2:
        if glycan_mode == "dual":
            # N523 = indices 2..13; N624 = indices 14..25
            n624_slice = pair[1][14:26] if len(pair[1]) >= 15 else pair[1][2:]
            gly_vals = [float(x) for x in n624_slice if x is not None]
        elif glycan_mode == "n624":
            gly_vals = [float(x) for x in pair[1][2:14] if x is not None]

    m1_gly_max = max(gly_vals) if gly_vals else 0.0
    top3 = sorted(gly_vals, reverse=True)[:3]
    m1_gly_top3 = (sum(top3) / len(top3)) if top3 else 0.0
    dual_iptm = min(prot_iptm, m1_gly_max) if glycan_mode in ("n624", "dual") else prot_iptm
    return {
        "prot_ipTM": round(prot_iptm, 4),
        "m1_glyco_ipTM": round(m1_gly_max, 4),
        "m1_glyco_ipTM_top3": round(m1_gly_top3, 4),
        "dual_iptm": round(dual_iptm, 4),
        "overall_ipTM": round(overall, 4),
    }


def compute_span_plddt(
    confidences: Mapping[str, Any],
    cif_path: Path,
    *,
    chain_id: str,
    res_range: tuple[int, int],
) -> float:
    """Compute mean residue-span pLDDT (0..100) for 1-based `res_range` on `chain_id`."""
    atoms = cc.parse_struct_heavy_atoms(cif_path)
    atom_plddts = confidences.get("atom_plddts") or []
    atom_chains = confidences.get("atom_chain_ids") or []
    if len(atom_plddts) == len(atoms) and len(atom_chains) == len(atoms):
        vals = [
            float(atom_plddts[i])
            for i, a in enumerate(atoms)
            if str(atom_chains[i]) == str(chain_id)
            and int(res_range[0]) <= int(a["resnum"]) <= int(res_range[1])
        ]
        if vals:
            mean_v = float(np.mean(vals))
            return round(mean_v * 100.0 if mean_v <= 1.0 else mean_v, 2)
    return round(100.0 * float(hall_score.compute_plddt(confidences, chain_id=chain_id)), 2)


def compute_m1_bare_prot_iptm(
    confidences: Mapping[str, Any],
    *,
    m1_range: tuple[int, int],
    target_chain: str = "A",
    binder_chain: str = "B",
) -> float:
    """Compute M1-domain vs Factor C protein ipTM directly from AF3 `confidences['pae']`.

    Isolates the M1 (Gal3C) token submatrix on `binder_chain` (`m1_range`, 1-based inclusive)
    against `target_chain` protein tokens so M2 bare-protein binding never pollutes M1's
    glyco-selectivity metric (`m1_glyco_delta = dual_m1_glyco_ipTM - bare_m1_prot_ipTM`).
    """
    pae_raw = confidences.get("pae")
    tok_chains = confidences.get("token_chain_ids")
    if pae_raw is None or not tok_chains:
        return 0.0
    pae = np.asarray(pae_raw, dtype=np.float64)
    if pae.ndim != 2 or pae.shape[0] != pae.shape[1] or pae.shape[0] != len(tok_chains):
        return 0.0

    a_idx = [i for i, c in enumerate(tok_chains) if str(c) == str(target_chain)]
    tok_res = confidences.get("token_res_ids")
    if tok_res is not None and len(tok_res) == len(tok_chains):
        m1_idx = [
            i
            for i, (c, r) in enumerate(zip(tok_chains, tok_res))
            if str(c) == str(binder_chain) and int(m1_range[0]) <= int(r) <= int(m1_range[1])
        ]
    else:
        b_idx = [i for i, c in enumerate(tok_chains) if str(c) == str(binder_chain)]
        s0 = max(0, int(m1_range[0]) - 1)
        e0 = min(len(b_idx), int(m1_range[1]))
        m1_idx = b_idx[s0:e0]

    if not a_idx or not m1_idx:
        return 0.0

    d0 = hall_score.d0_protein(len(a_idx) + len(m1_idx))
    pae_m1_to_a = pae[np.ix_(m1_idx, a_idx)]
    pae_a_to_m1 = pae[np.ix_(a_idx, m1_idx)]
    ptm_m1_to_a = float(np.max(np.mean(1.0 / (1.0 + (pae_m1_to_a / d0) ** 2), axis=1)))
    ptm_a_to_m1 = float(np.max(np.mean(1.0 / (1.0 + (pae_a_to_m1 / d0) ** 2), axis=1)))
    return round(max(ptm_m1_to_a, ptm_a_to_m1), 4)


def _pair_atom_hits(p1: np.ndarray, p2: np.ndarray, cutoff: float) -> int:
    if len(p1) == 0 or len(p2) == 0:
        return 0
    dm = np.linalg.norm(p1[:, None, :] - p2[None, :, :], axis=-1)
    return int(np.sum(dm.min(axis=1) <= float(cutoff)))


def score_batch1_fusion_complex(
    *,
    cif_path: Path,
    summary: Mapping[str, Any],
    confidences: Mapping[str, Any],
    active_arm: str,
    target_fb_start: int,
    glycan_mode: str,
    m2_range: tuple[int, int],
    m1_range: tuple[int, int],
    linker_range: tuple[int, int],
    full_bare_atoms: Sequence[Mapping[str, Any]],
    n624_local_anchor: int | None = None,
) -> dict[str, Any]:
    """Score any Batch-1 fusion complex (`bare`, `n624`, `n523_only`, `dual`, `full994`) cleanly."""
    atoms = cc.parse_struct_heavy_atoms(cif_path)
    a_atoms = [a for a in atoms if str(a["chain"]) == "A" and str(a.get("group", "ATOM")).upper() == "ATOM"]
    b_atoms = [a for a in atoms if str(a["chain"]) == "B" and str(a.get("group", "ATOM")).upper() == "ATOM"]

    m2_xyz = np.asarray([a["xyz"] for a in b_atoms if m2_range[0] <= int(a["resnum"]) <= m2_range[1]], dtype=np.float64)
    m1_xyz = np.asarray([a["xyz"] for a in b_atoms if m1_range[0] <= int(a["resnum"]) <= m1_range[1]], dtype=np.float64)
    all_b_xyz = np.asarray([a["xyz"] for a in b_atoms], dtype=np.float64)
    a_all_xyz = np.asarray([a["xyz"] for a in a_atoms], dtype=np.float64)

    fb_off = int(target_fb_start) - 1
    s4_xyz = np.asarray([a["xyz"] for a in a_atoms if FB_S4_RANGE[0] <= (int(a["resnum"]) + fb_off) <= FB_S4_RANGE[1]], dtype=np.float64)
    s5c_xyz = np.asarray([a["xyz"] for a in a_atoms if _in_ranges(int(a["resnum"]) + fb_off, FB_S5_CORE_RANGES)], dtype=np.float64)
    lccl_xyz = np.asarray([a["xyz"] for a in a_atoms if FB_LCCL_RANGE[0] <= (int(a["resnum"]) + fb_off) <= FB_LCCL_RANGE[1]], dtype=np.float64)
    ctld_xyz = np.asarray([a["xyz"] for a in a_atoms if FB_CTLD_RANGE[0] <= (int(a["resnum"]) + fb_off) <= FB_CTLD_RANGE[1]], dtype=np.float64)

    if glycan_mode == "dual":
        n523_set, n624_set = set(DUAL_N523_CHAINS), set(DUAL_N624_CHAINS)
    elif glycan_mode == "n523_only":
        n523_set, n624_set = set(SINGLE_GLY_CHAINS), set()
    elif glycan_mode == "n624":
        n523_set, n624_set = set(), set(SINGLE_GLY_CHAINS)
    else:
        n523_set, n624_set = set(), set()

    n523_xyz = np.asarray([a["xyz"] for a in atoms if str(a["chain"]) in n523_set], dtype=np.float64)
    n624_xyz = np.asarray([a["xyz"] for a in atoms if str(a["chain"]) in n624_set], dtype=np.float64)

    m2_s4_c45 = _pair_atom_hits(m2_xyz, s4_xyz, 4.5)
    m2_s5c_c45 = _pair_atom_hits(m2_xyz, s5c_xyz, 4.5)
    m2_lccl_c45 = _pair_atom_hits(m2_xyz, lccl_xyz, 4.5)
    m2_s4s5_c45 = m2_s4_c45 + m2_s5c_c45 if active_arm == ARM_V3B else m2_lccl_c45
    m1_n624_c45 = _pair_atom_hits(m1_xyz, n624_xyz, 4.5)
    m1_prot_c45 = _pair_atom_hits(m1_xyz, a_all_xyz, 4.5)
    fus_n523_c45 = _pair_atom_hits(all_b_xyz, n523_xyz, 4.5)
    m2_ctld_c45 = _pair_atom_hits(m2_xyz, ctld_xyz, 4.5)
    m1_ctld_c45 = _pair_atom_hits(m1_xyz, ctld_xyz, 4.5)
    fus_ctld_c45 = _pair_atom_hits(all_b_xyz, ctld_xyz, 4.5)

    # Anchor-excluded full_bare external clash + severe holo intra-anchor (< 2.2 A) + holo loop (< 2.5 A)
    excl_ranges = FB_S4S5_FULL_BARE_EXCL_RANGES if active_arm == ARM_V3B else FB_LCCL_ANCHOR_RANGES
    intra_clash_22a = cc.pair_clash_count(all_b_xyz, a_all_xyz, cutoff=2.2) if len(all_b_xyz) and len(a_all_xyz) else 0
    if active_arm == ARM_V3B:
        loop_xyz = np.asarray(
            [a["xyz"] for a in a_atoms if FB_S5_FLEX_LOOP_RANGE[0] <= (int(a["resnum"]) + fb_off) <= FB_S5_FLEX_LOOP_RANGE[1]],
            dtype=np.float64,
        )
        holo_loop_25a = cc.pair_clash_count(all_b_xyz, loop_xyz, cutoff=2.5) if len(all_b_xyz) and len(loop_xyz) else 0
    else:
        holo_loop_25a = 0

    if target_fb_start == 1 and len(a_atoms) >= 900:
        # Native holo full994: all domains are physically present; use true < 2.2 A steric clash cutoff
        # so normal 2.5-3.0 A H-bonds are never flagged as steric clashes.
        non_anc_a = np.asarray(
            [a["xyz"] for a in a_atoms if not _in_ranges(int(a["resnum"]), excl_ranges)],
            dtype=np.float64,
        )
        ext_clash_3a = cc.pair_clash_count(all_b_xyz, non_anc_a, cutoff=2.2) if len(all_b_xyz) and len(non_anc_a) else 0
    else:
        anchor_ranges = ARM_TARGET_CONFIG[active_arm]["anchor_ca_ranges"]
        a_ca = {int(a["resnum"]) + fb_off: np.asarray(a["xyz"], dtype=np.float64) for a in a_atoms if str(a["atom"]).strip() == "CA"}
        fb_ca = {
            int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64)
            for a in full_bare_atoms
            if str(a["chain"]) == "A" and str(a["atom"]).strip() == "CA"
        }
        common = [r for r in sorted(a_ca) if _in_ranges(r, anchor_ranges) and r in fb_ca]
        if len(common) >= 3 and len(all_b_xyz):
            rot, trans, _ = cc.kabsch_align(
                np.asarray([a_ca[r] for r in common], dtype=np.float64),
                np.asarray([fb_ca[r] for r in common], dtype=np.float64),
            )
            b_fb = all_b_xyz @ rot + trans
            # On 411..726 crop, CTLD (411..548) is already natively present (checked at 2.2 A in intra_clash_22a)
            # and hinges 13-18 A when truncated -> exclude (411, 726) from static full_bare superposition so missing
            # domains (Nterm 1..304, LCCL 305..399, B-chain 727..994) are checked at 3.0 A without double-counting.
            static_excl = ((411, 726),) if int(target_fb_start) == 411 else excl_ranges
            non_anc_fb = np.asarray(
                [a["xyz"] for a in full_bare_atoms if not (str(a["chain"]) == "A" and _in_ranges(int(a["resnum"]), static_excl))],
                dtype=np.float64,
            )
            ext_clash_3a = cc.pair_clash_count(b_fb, non_anc_fb, cutoff=3.0) if len(non_anc_fb) else 0
        else:
            ext_clash_3a = 999
    fb_clash_3a = int(ext_clash_3a + intra_clash_22a + holo_loop_25a)

    iptms = extract_decomposed_fusion_iptms(summary, glycan_mode=glycan_mode)
    m1_prot_iptm = compute_m1_bare_prot_iptm(
        confidences, m1_range=m1_range, target_chain="A", binder_chain="B"
    )
    stretch_frac = round(
        cs.compute_linker_stretch_frac(cif_path, linker_start=linker_range[0], linker_end=linker_range[1], chain_id="B"),
        4,
    )
    glob = cc.compute_globularity_metrics(b_atoms, chain_id="B")
    m1_plddt = compute_span_plddt(confidences, cif_path, chain_id="B", res_range=m1_range)
    m2_plddt = compute_span_plddt(confidences, cif_path, chain_id="B", res_range=m2_range)
    binder_plddt = round(100.0 * float(hall_score.compute_plddt(confidences, chain_id="B")), 2)

    stereo_ok = 1
    if glycan_mode in ("n624", "dual") and n624_local_anchor is not None:
        cx = hall_struct.load_structure(
            cif_path, target_chain="A", binder_chain="B", glycan_chain_ids=sorted(n624_set)
        )
        stereo_ok = hall_score.compute_glyco_stereo_ok(
            cx, anchor_res_1based=int(n624_local_anchor), expected_n_sugars=12, target_chain="A"
        )

    m2_engaged = (m2_s4_c45 >= 10 and m2_s5c_c45 >= 6) if active_arm == ARM_V3B else (m2_lccl_c45 >= 15)
    dual_ok = int(m2_engaged and m1_n624_c45 >= 15 and fus_n523_c45 == 0 and m2_ctld_c45 == 0)

    return {
        **iptms,
        "m1_prot_ipTM": m1_prot_iptm,
        "m2_sushi4_c45": int(m2_s4_c45 if active_arm == ARM_V3B else m2_lccl_c45),
        "m2_sushi5c_c45": int(m2_s5c_c45),
        "m2_lccl_c45": int(m2_lccl_c45),
        "m2_s4s5_c45": int(m2_s4s5_c45),
        "m1_n624_gly_c45": int(m1_n624_c45),
        "m1_prot_c45": int(m1_prot_c45),
        "fusion_n523_gly_c45": int(fus_n523_c45),
        "m2_ctld_c45": int(m2_ctld_c45),
        "m1_ctld_c45": int(m1_ctld_c45),
        "fusion_ctld_c45": int(fus_ctld_c45),
        "full_bare_clash_3A": int(fb_clash_3a),
        "full_bare_ext_clash_3A": int(ext_clash_3a),
        "intra_anchor_clash_22A": int(intra_clash_22a),
        "holo_loop_clash_25A": int(holo_loop_25a),
        "full_bare_0clash_ok": int(fb_clash_3a == 0),
        "stretch_frac": stretch_frac,
        "glyco_stereo_ok": int(stereo_ok),
        "binder_pLDDT": binder_plddt,
        "m1_pLDDT": m1_plddt,
        "m2_pLDDT": m2_plddt,
        **glob,
        "dual_engagement_ok": dual_ok,
    }


def evaluate_batch1_fusion_pass(row: Mapping[str, Any], *, require_full994: bool = False) -> int:
    """Spec §4.3 + Phase-A hard per-candidate Batch-1 heterobivalent promotion gate (with `m1_glyco_delta >= +0.45`)."""
    if _as_int(row.get("is_ctl")) == 1 or str(row.get("control_type") or "").strip():
        return 0
    arm = str(row.get("active_arm") or ARM_V3B).strip().upper()
    m2_contact_ok = (
        (_as_int(row.get("m2_sushi4_c45")) >= 10 and _as_int(row.get("m2_sushi5c_c45")) >= 6)
        if arm == ARM_V3B
        else (_as_int(row.get("m2_lccl_c45")) >= 15)
    )
    term = str(row.get("best_fusion_term") or "N").strip().upper()
    is_de = _as_int(row.get("is_junction_de")) == 1
    max_lnk = JUNCTION_DE_LINKER_MAX if is_de else (MAX_LINKER_LEN_C_TERM if term == "C" else MAX_LINKER_LEN_N_TERM)
    m2_full_min = 16 if arm == ARM_V3B else 15

    raw_delta = row.get("m1_glyco_delta")
    raw_bare_m1 = row.get("bare_m1_prot_ipTM")
    if raw_delta not in (None, ""):
        m1_delta: float | None = _as_float(raw_delta, -99.0)
    elif raw_bare_m1 not in (None, ""):
        m1_delta = round(_as_float(row.get("dual_m1_glyco_ipTM"), 0.0) - _as_float(raw_bare_m1, 99.0), 4)
    else:
        m1_delta = None
    m1_delta_ok = (
        (m1_delta is not None and m1_delta >= M1_GLYCO_DELTA_MIN)
        if (require_full994 or m1_delta is not None)
        else True
    )

    if require_full994:
        full994_ok = (
            row.get("full994_clash_3A") not in (None, "")
            and _as_int(row.get("full994_clash_3A"), 999) == 0
            and row.get("full994_m1_n624_gly_c45") not in (None, "")
            and _as_int(row.get("full994_m1_n624_gly_c45")) >= 15
            and row.get("full994_m2_s4s5_c45") not in (None, "")
            and _as_int(row.get("full994_m2_s4s5_c45")) >= m2_full_min
        )
        his6_ok = row.get("his6_dual_ok") not in (None, "") and _as_int(row.get("his6_dual_ok")) == 1
    else:
        full994_ok = True
        his6_ok = row.get("his6_dual_ok") in (None, "") or _as_int(row.get("his6_dual_ok")) == 1
    raw_m2_ctld = row.get("m2_ctld_c45")
    ctld_ok = (
        _as_int(raw_m2_ctld, 999) == 0
        if raw_m2_ctld not in (None, "")
        else _as_int(row.get("fusion_ctld_c45"), 999) == 0
    )
    return int(
        _as_int(row.get("dual_engagement_ok")) == 1
        and m2_contact_ok
        and _as_int(row.get("m1_n624_gly_c45")) >= 15
        and _as_int(row.get("fusion_n523_gly_c45"), 999) == 0
        and ctld_ok
        and _as_int(row.get("n523_only_gly_c45"), 999) == 0
        and _as_float(row.get("dual_prot_ipTM")) >= 0.65
        and _as_float(row.get("dual_m1_glyco_ipTM")) >= 0.60
        and m1_delta_ok
        and _as_float(row.get("stretch_frac"), 99.0) <= 0.85
        and _as_int(row.get("bare_m1_prot_c45"), 999) <= 10
        and _as_int(row.get("full_bare_clash_3A"), 999) == 0
        and _as_int(row.get("apo_noncollapse_ok")) == 1
        and _as_int(row.get("apo_intra_domain_contacts"), 999) <= 10
        and _as_float(row.get("apo_m1_pLDDT")) >= 80.0
        and _as_float(row.get("apo_m2_pLDDT")) >= 75.0
        and _as_float(row.get("homodimer_ipTM"), 1.0) < 0.25
        and _as_int(row.get("cys_cnt"), 1) == 0
        and _as_int(row.get("sequon_cnt"), 1) == 0
        and _as_int(row.get("m2_pro_cnt"), 1) == 0
        and _as_int(row.get("linker_pro_cnt"), 1) == 0
        and _as_int(row.get("linker_len"), 99) <= max_lnk
        and _as_int(row.get("linker_len"), 99) < 15
        and his6_ok
        and full994_ok
    )


# ---------------- 6. Pipeline Stages ----------------
def cmd_dry_check(args: argparse.Namespace) -> int:
    """CPU-only verification of chimeric A3M padding, polarity bounds, linkers, and attenuation gates."""
    print("=== Wave 10 Batch-1 Heterobivalent Fusion Dry-Run Check ===")
    for llen, (lid, lseq) in sorted(BATCH1_LINKERS.items()):
        hyg = w10.count_seq_hygiene(lseq)
        assert len(lseq) == llen and llen < 15 and hyg["hygiene_000_ok"] == 1
    assert get_polarity_linker_bounds("C")["standard_max_len"] == 8
    assert get_polarity_linker_bounds("C")["max_len"] == 10
    assert get_polarity_linker_bounds("C")["gated_lengths"] == (10,)
    assert get_polarity_linker_bounds("N")["max_len"] == 12

    dummy_m2 = "SELEELYRKGIELAEKLNDEEAKEKIEELYYKQDKEGLKELIKELEEKL"
    for term, llen in (("N", 6), ("C", 4)):
        fus = assemble_batch1_fusion(
            design_id=f"WT_LECTIN-Gal3C__L{llen}__dummy",
            m2_seq=dummy_m2,
            m2_parent_bb="dummy_bb",
            m2_parent_wt="dummy_wt",
            ladder_rung="R2_mid",
            mutation_set="E5A",
            linker_len=llen,
            best_fusion_term=term,
        )
        syn_a3m = f">q\n{cs.GAL3C_C173S_SEQ}\n>h1\nabc{cs.GAL3C_C173S_SEQ[:40]}xyz{cs.GAL3C_C173S_SEQ[40:]}\n"
        padded = pad_a3m_for_chimeric_fusion(
            syn_a3m,
            full_fusion_seq=fus["sequence"],
            m1_start_1based=fus["m1_start"],
            m1_end_1based=fus["m1_end"],
        )
        recs = hall_pred.parse_a3m(padded)
        assert recs[0][1] == fus["sequence"]
        assert sum(1 for ch in recs[1][1] if not ch.islower()) == len(fus["sequence"])
        assert [ch for ch in recs[1][1] if ch.islower()] == list("abcxyz")
        print(f"  [Polarity {term}] {fus['topology']} len={len(fus['sequence'])} M1={fus['m1_start']}..{fus['m1_end']} chimeric_MSA=OK")
    print("DRY CHECK PASSED")
    return 0


def _infer_target_fb_start(
    target_atoms: Sequence[Mapping[str, Any]],
    full_bare_atoms: Sequence[Mapping[str, Any]],
    *,
    target_chain: str = "B",
    default_fb_start: int = 549,
) -> int:
    """Infer 1-based `full_bare` start residue of a target sub-module by matching its sequence onto `full_bare`."""
    fb_res_comp: dict[int, str] = {}
    for a in full_bare_atoms:
        if str(a["chain"]) == "A":
            fb_res_comp.setdefault(int(a["resnum"]), str(a["comp"]).upper())
    fb_res_sorted = sorted(fb_res_comp)
    fb_seq = "".join(cc.AA3_TO_1.get(fb_res_comp[r], "X") for r in fb_res_sorted)

    t_res_comp: dict[int, str] = {}
    for a in target_atoms:
        if str(a["chain"]) == target_chain:
            t_res_comp.setdefault(int(a["resnum"]), str(a["comp"]).upper())
    t_res_sorted = sorted(t_res_comp)
    t_seq = "".join(cc.AA3_TO_1.get(t_res_comp[r], "X") for r in t_res_sorted)

    if t_seq and len(t_seq) >= 15 and t_seq in fb_seq:
        idx = fb_seq.index(t_seq)
        return int(fb_res_sorted[idx])
    # Fallback by exact length for canonical Factor C modules
    len_to_start = {178: 549, 316: 411, 215: 411, 307: 305, 95: 305, 994: 1}
    return int(len_to_start.get(len(t_res_sorted), int(default_fb_start)))


def cmd_stage_f0_prep(args: argparse.Namespace) -> int:
    """Stage F0a: Load top `<= 2` distinct-BB M2 anchors, enumerate peripheral rim mutants + calibration rows."""
    run = Path(args.run)
    f0_dir = run / "f0_ladder"
    f0_dir.mkdir(parents=True, exist_ok=True)

    active_arm, anchors = load_m2_anchors(
        Path(args.m2_summary_tsv), m2_arm=args.m2_arm, max_parents=int(args.max_parents)
    )
    _write_json(f0_dir / "selected_m2_anchors.json", {"active_arm": active_arm, "anchors": anchors})

    # Pre-compute grafted A3G3F coordinates in full_bare frame for d_gly >= 6.0 A rim filtering
    fb_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    a2_atoms = prep_m2.parse_cif_atoms(Path(args.arm2_a3g3f_cif))
    gly_fb = prep_m2.graft_core_glycan_onto_full_bare(
        prep_m2.parse_cif_atoms(Path(args.full_bare_cif)), a2_atoms, chains=prep_m2.FULL_A3G3F_GLYCAN_CHAINS
    )
    gly_fb_xyz = np.asarray([a["xyz"] for a in gly_fb], dtype=np.float64)
    fb_ca = {
        int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64)
        for a in fb_atoms
        if str(a["chain"]) == "A" and str(a["atom"]).strip() == "CA"
    }
    arm_cfg = ARM_TARGET_CONFIG[active_arm]
    fb_start = int(arm_cfg["primary_span"][0])
    anchor_ranges = arm_cfg["anchor_ca_ranges"]

    cand_rows: list[dict[str, Any]] = []
    for anc in anchors:
        wt_id = str(anc["design_id"])
        bb_id = str(anc["parent_backbone_id"])
        wt_seq = str(anc["sequence"]).strip().upper()
        wt_cif = Path(str(anc["wt_ref_cif"]))
        if not wt_cif.exists():
            raise FileNotFoundError(f"Reference AF3 CIF missing for M2 anchor {wt_id}: {wt_cif}")

        ld_sub = f0_dir / wt_id
        cpx_pdb = ld_sub / "pdbs" / f"{wt_id}_AB.pdb"
        bnd_pdb = ld_sub / f"{wt_id}_binder.pdb"
        w10._write_renumbered_1based_pdb(wt_cif, cpx_pdb, bnd_pdb)

        # Project grafted A3G3F into the renumbered complex frame (Chain B = target) for d_gly >= 6 A
        cpx_atoms = cc.parse_struct_heavy_atoms(cpx_pdb)
        wt_fb_start = _infer_target_fb_start(cpx_atoms, fb_atoms, target_chain="B", default_fb_start=fb_start)
        t_ca = {
            int(a["resnum"]) + wt_fb_start - 1: np.asarray(a["xyz"], dtype=np.float64)
            for a in cpx_atoms
            if str(a["chain"]) == "B" and str(a["atom"]).strip() == "CA"
        }
        common = [r for r in sorted(t_ca) if _in_ranges(r, anchor_ranges) and r in fb_ca]
        if len(common) >= 3:
            rot_inv, trans_inv, _ = cc.kabsch_align(
                np.asarray([fb_ca[r] for r in common], dtype=np.float64),
                np.asarray([t_ca[r] for r in common], dtype=np.float64),
            )
            gly_cpx_xyz = gly_fb_xyz @ rot_inv + trans_inv
        else:
            gly_cpx_xyz = None

        rim, core, distal_surf = identify_m2_attenuation_rim_and_core(
            cpx_atoms, binder_chain="A", target_chain="B", glycan_xyz=gly_cpx_xyz, min_glycan_dist_a=6.0
        )
        cands = w10.build_ladder_candidates(wt_seq, rim, core_positions=core, max_singles=32, max_doubles=32)
        pan_r5 = build_pan_interface_r5_ctl(wt_seq, core_positions=core, rim_residues=rim)
        cands = [c for c in cands if not c.get("is_r5_ctl")] + [pan_r5]

        # Build 2 StaB-ddG sign-calibration mutations (buried core hotspot -> A vs distal surface -> A)
        cal_entries: list[dict[str, Any]] = []
        for cal_tag, pos_list in (("CAL_CORE_HOTSPOT", core), ("CAL_DISTAL_SURF", distal_surf)):
            for pos in pos_list:
                if 1 <= int(pos) <= len(wt_seq) and wt_seq[int(pos) - 1] != "A":
                    wt_aa = wt_seq[int(pos) - 1]
                    cal_entries.append(
                        {
                            "cal_tag": cal_tag,
                            "mutation_set": f"{wt_aa}{pos}A",
                            "stabddg_mut": f"{wt_aa}A{pos}A",
                            "sequence": wt_seq[: int(pos) - 1] + "A" + wt_seq[int(pos) :],
                            "n_mut": 1,
                        }
                    )
                    break

        mut_csv = ld_sub / "stabddg_mutations.csv"
        with mut_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["#Pdb", "mutation"])
            seen_stab: set[str] = set()
            for c in cands:
                smut = str(c.get("stabddg_mut") or "")
                if not c.get("is_r5_ctl") and smut and smut not in seen_stab:
                    seen_stab.add(smut)
                    w.writerow([f"{wt_id}_AB_A_B", smut])
            for cal in cal_entries:
                if cal["stabddg_mut"] not in seen_stab:
                    seen_stab.add(cal["stabddg_mut"])
                    w.writerow([f"{wt_id}_AB_A_B", cal["stabddg_mut"]])

        for c in cands:
            is_ctl = bool(c.get("is_r5_ctl"))
            cand_rows.append(
                {
                    **w10.make_lineage_fields(
                        module_role="M2_LADDER",
                        parent_backbone_id=bb_id,
                        sequence_track=str(anc["sequence_track"]),
                        parent_wt_id=wt_id,
                        ladder_rung="R5_ctl" if is_ctl else "CAND",
                        mutation_set=str(c["mutation_set"]),
                        oracle_seed=0,
                        seq=str(c["sequence"]),
                    ),
                    "active_arm": active_arm,
                    "wt_af3_cif": str(wt_cif),
                    "cpx_1based_pdb": str(cpx_pdb),
                    "binder_1based_pdb": str(bnd_pdb),
                    "stabddg_mut": str(c["stabddg_mut"]),
                    "n_mut": int(c["n_mut"]),
                    "is_r5_ctl": int(is_ctl),
                    "is_calibration": 0,
                    "cal_tag": "",
                    "sequence": str(c["sequence"]),
                }
            )
        for cal in cal_entries:
            cand_rows.append(
                {
                    **w10.make_lineage_fields(
                        module_role="M2_LADDER_CAL",
                        parent_backbone_id=bb_id,
                        sequence_track="stabddg_sign_cal",
                        parent_wt_id=wt_id,
                        ladder_rung=cal["cal_tag"],
                        mutation_set=cal["mutation_set"],
                        oracle_seed=0,
                        seq=cal["sequence"],
                    ),
                    "active_arm": active_arm,
                    "wt_af3_cif": str(wt_cif),
                    "cpx_1based_pdb": str(cpx_pdb),
                    "binder_1based_pdb": str(bnd_pdb),
                    "stabddg_mut": cal["stabddg_mut"],
                    "n_mut": 1,
                    "is_r5_ctl": 0,
                    "is_calibration": 1,
                    "cal_tag": cal["cal_tag"],
                    "sequence": cal["sequence"],
                }
            )

    w10.write_lineage_tsv(f0_dir / "ladder_candidates.tsv", cand_rows)
    LOG.info("stage_f0_prep DONE: arm=%s, %d parents, %d candidates", active_arm, len(anchors), len(cand_rows))
    return 0


def cmd_stage_f0_tmol(args: argparse.Namespace) -> int:
    """Stage F0b (env `rfd4`): Score rim attenuation candidates with `tmol 0.2.0` (`pack_shell`+`relax_shell`)."""
    import biotite.structure as bs
    import biotite.structure.io.pdb as b_pdb
    import torch
    from rfproteina.metrics.physics import tmol_ddg_core as tmol_core

    run = Path(args.run)
    f0_dir = run / "f0_ladder"
    cands = gb.read_tsv(f0_dir / "ladder_candidates.tsv")
    if not cands:
        w10.write_lineage_tsv(f0_dir / "tmol_ladder.tsv", [])
        return 0

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    by_wt: dict[str, list[dict[str, Any]]] = {}
    for c in cands:
        by_wt.setdefault(str(c["parent_wt_id"]), []).append(c)

    out_rows: list[dict[str, Any]] = []
    for wt_id, wt_cands in by_wt.items():
        cpx_pdb = Path(wt_cands[0]["cpx_1based_pdb"])
        arr = b_pdb.PDBFile.read(str(cpx_pdb)).get_structure(model=1)
        arr = arr[~np.isnan(arr.coord).any(axis=1)]
        prep = tmol_core.prepare_tmol_atom_array(arr)
        ctx = tmol_core.build_context_from_atom_array(prep, dev, prepare_ligands=False)
        sfxn = tmol_core.create_score_function(dev, param_db=ctx.parameter_database)
        ps_wt = tmol_core.pose_stack_from_atom_array(prep, dev, context=ctx, no_optH=False)
        with torch.inference_mode(False), torch.enable_grad():
            ps_wt = tmol_core.relax_pose_stack(ps_wt, sfxn, cartesian=True, num_repeats=1)

        mask_a = tmol_core.atom_sel_to_block_mask(ps_wt, arr, arr.chain_id == "A", dev)
        mask_b = tmol_core.atom_sel_to_block_mask(ps_wt, arr, arr.chain_id == "B", dev)
        with torch.no_grad():
            e_wt = float(tmol_core.score_block_pair(ps_wt, mask_a, mask_b, sfxn)["interface_ddg"])

        starts = bs.get_residue_starts(arr, add_exclusive_stop=True)
        res_pos_to_idx: dict[int, int] = {}
        res_coords: list[np.ndarray] = []
        blocks = (ps_wt.block_type_ind[0] >= 0).nonzero().flatten().tolist()
        for bi, (s0, s1) in enumerate(zip(starts[:-1], starts[1:])):
            res_coords.append(np.asarray(arr.coord[s0:s1], dtype=np.float64))
            if str(arr.chain_id[s0]) == "A":
                res_pos_to_idx[int(arr.res_id[s0])] = bi

        for c in wt_cands:
            if _as_int(c.get("is_r5_ctl")) == 1 or _as_int(c.get("is_calibration")) == 1:
                continue
            mut_parts = [m for m in str(c["mutation_set"]).split(",") if m]
            ps_m = ps_wt
            try:
                shell_m = torch.zeros((1, ps_wt.max_n_blocks), dtype=torch.bool, device=dev)
                mut_specs: list[tuple[int, str]] = []
                seed_pts_list: list[np.ndarray] = []
                for mp in mut_parts:
                    m = re.match(r"^([A-Z])(\d+)([A-Z])$", mp)
                    if not m:
                        continue
                    pos_i, mut_aa = int(m.group(2)), m.group(3)
                    ri = res_pos_to_idx[pos_i]
                    blk = int(blocks[ri])
                    shell_m[0, blk] = True
                    mut_specs.append((blk, w10.AA1_TO_3[mut_aa]))
                    seed_pts_list.append(res_coords[ri])
                if seed_pts_list:
                    seed_pts = np.vstack(seed_pts_list)
                    for bi, rc in enumerate(res_coords):
                        if np.linalg.norm(rc[:, None, :] - seed_pts[None, :, :], axis=-1).min() <= 6.0:
                            shell_m[0, int(blocks[bi])] = True
                with torch.inference_mode(False), torch.enable_grad():
                    for blk, aa3 in mut_specs:
                        mm = torch.zeros((1, ps_m.max_n_blocks), dtype=torch.bool, device=dev)
                        mm[0, blk] = True
                        ps_m = tmol_core.pack_shell(ps_m, sfxn, shell_m, mutate_to=aa3, mutation_mask=mm)
                    ps_m = tmol_core.relax_shell(ps_m, sfxn, shell_m, num_repeats=1)
                with torch.no_grad():
                    e_mut = float(tmol_core.score_block_pair(ps_m, mask_a, mask_b, sfxn)["interface_ddg"])
                d_de = round(e_mut - e_wt, 4)
            except Exception as exc:
                LOG.warning("tmol mutation %s/%s failed: %s", wt_id, c["mutation_set"], exc)
                d_de = 0.0
            out_rows.append(
                {
                    **w10.make_lineage_fields(
                        module_role="M2_LADDER",
                        parent_backbone_id=str(c.get("parent_backbone_id") or ""),
                        sequence_track=str(c.get("sequence_track") or "soluble_mpnn"),
                        parent_wt_id=wt_id,
                        ladder_rung=str(c.get("ladder_rung") or "CAND"),
                        mutation_set=str(c["mutation_set"]),
                        oracle_seed=0,
                        seq=str(c.get("sequence") or ""),
                    ),
                    "tmol_e_wt": round(e_wt, 4),
                    "tmol_delta_dE_bind": d_de,
                }
            )
    w10.write_lineage_tsv(f0_dir / "tmol_ladder.tsv", out_rows)
    LOG.info("stage_f0_tmol DONE: scored %d mutants", len(out_rows))
    return 0


def _compute_binder_pose_rmsd_on_target(
    pred_cif: Path,
    ref_cif: Path,
    *,
    target_fb_start: int,
    anchor_ca_ranges: Sequence[tuple[int, int]],
) -> float:
    """Align Chain A anchor CAs of `pred_cif` onto `ref_cif` and return Chain B binder CA RMSD (A)."""
    p_atoms = cc.parse_struct_heavy_atoms(pred_cif)
    r_atoms = cc.parse_struct_heavy_atoms(ref_cif)
    fb_off = int(target_fb_start) - 1
    p_a = {int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64) for a in p_atoms if str(a["chain"]) == "A" and str(a["atom"]).strip() == "CA"}
    r_a = {int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64) for a in r_atoms if str(a["chain"]) == "A" and str(a["atom"]).strip() == "CA"}
    common_a = [rn for rn in sorted(set(p_a) & set(r_a)) if _in_ranges(rn + fb_off, anchor_ca_ranges)]
    if len(common_a) < 3:
        common_a = sorted(set(p_a) & set(r_a))
    p_b = {int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64) for a in p_atoms if str(a["chain"]) == "B" and str(a["atom"]).strip() == "CA"}
    r_b = {int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64) for a in r_atoms if str(a["chain"]) == "B" and str(a["atom"]).strip() == "CA"}
    common_b = sorted(set(p_b) & set(r_b))
    if len(common_a) < 3 or len(common_b) < 3:
        return 99.9
    rot, trans, _ = cc.kabsch_align(
        np.asarray([p_a[rn] for rn in common_a], dtype=np.float64),
        np.asarray([r_a[rn] for rn in common_a], dtype=np.float64),
    )
    pb_al = np.asarray([p_b[rn] for rn in common_b], dtype=np.float64) @ rot + trans
    rb_ref = np.asarray([r_b[rn] for rn in common_b], dtype=np.float64)
    return round(float(np.sqrt(np.mean(np.sum((pb_al - rb_ref) ** 2, axis=1)))), 4)


def cmd_stage_f0_select_and_af3(args: argparse.Namespace) -> int:
    """Stage F0c (GPU `PY_AF3`): Merge StaB-ddG/ThermoMPNN-D/tmol, pick `R0..R3 + R5_ctl`, run AF3 pose gate."""
    run = Path(args.run)
    f0_dir = run / "f0_ladder"
    sel_meta = json.loads((f0_dir / "selected_m2_anchors.json").read_text(encoding="utf-8"))
    active_arm = str(sel_meta["active_arm"])
    anchors: list[dict[str, Any]] = list(sel_meta["anchors"])
    cands = gb.read_tsv(f0_dir / "ladder_candidates.tsv")
    tmol_rows = gb.read_tsv(f0_dir / "tmol_ladder.tsv") if (f0_dir / "tmol_ladder.tsv").exists() else []
    tmol_map = {(r["parent_wt_id"], r["mutation_set"]): float(r["tmol_delta_dE_bind"]) for r in tmol_rows}

    arm_cfg = ARM_TARGET_CONFIG[active_arm]
    p_start, p_end, p_cys, _, _ = arm_cfg["primary_span"]
    prim_seq, prim_msa = slice_factor_c_span_msa(
        Path(args.full_bare_json), fb_start=p_start, fb_end=p_end, expected_cys=p_cys
    )

    runner = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=F0_AF3_BUCKETS,
    )
    ladder_rows: list[dict[str, Any]] = []
    cal_report: dict[str, Any] = {}
    parents_passed_f0 = 0
    try:
        for anc in anchors:
            wt_id = str(anc["design_id"])
            bb_id = str(anc["parent_backbone_id"])
            wt_seq = str(anc["sequence"]).strip().upper()
            ld_sub = f0_dir / wt_id

            tm_csv = ld_sub / f"{wt_id}_thermompnn.csv"
            tm_map = w10.parse_thermompnn_single_csv(tm_csv) if tm_csv.exists() else {}
            sd_csv = ld_sub / "stabddg_out" / "stabddg.csv"
            sd_rows = w10.parse_stabddg_output_csv(sd_csv) if sd_csv.exists() else []
            sd_map = {r["mutation_key"]: r for r in sd_rows}

            scored: list[dict[str, Any]] = []
            r5_ctl: dict[str, Any] | None = None
            cal_vals: dict[str, float] = {}
            for c in [x for x in cands if str(x["parent_wt_id"]) == wt_id]:
                if _as_int(c.get("is_calibration")) == 1:
                    sd_c = sd_map.get(str(c["stabddg_mut"]), {"stabddg_mean": 0.0})
                    cal_vals[str(c["cal_tag"])] = float(sd_c["stabddg_mean"])
                    continue
                if _as_int(c.get("is_r5_ctl")) == 1:
                    r5_ctl = dict(c)
                    continue
                mset = str(c["mutation_set"])
                mut_parts = [m for m in mset.split(",") if m]
                ddg_vals: list[float] = []
                for mp in mut_parts:
                    m = re.match(r"^([A-Z])(\d+)([A-Z])$", mp)
                    if m:
                        v = tm_map.get((int(m.group(2)), m.group(3)))
                        if v is not None:
                            ddg_vals.append(float(v))
                if len(ddg_vals) == len(mut_parts) and ddg_vals:
                    ddg_fold: float | None = round(sum(ddg_vals), 4)
                    max_single: float | None = round(max(ddg_vals), 4)
                else:
                    ddg_fold = None
                    max_single = None
                sd = sd_map.get(str(c["stabddg_mut"]), {"stabddg_mean": 0.0, "stabddg_sd": 0.0})
                scored.append(
                    {
                        **c,
                        "thermompnn_ddg_fold": ddg_fold,
                        "thermompnn_max_single_ddg": max_single,
                        "stabddg_mean": float(sd["stabddg_mean"]),
                        "stabddg_sd": float(sd["stabddg_sd"]),
                        "tmol_delta_dE_bind": tmol_map.get((wt_id, mset), 0.0),
                    }
                )

            sign_ok = cal_vals.get("CAL_CORE_HOTSPOT", 1.0) > cal_vals.get("CAL_DISTAL_SURF", 0.0)
            chosen_r1_r3, rank_meta = select_batch1_four_rung_ladder(scored)
            cal_report[wt_id] = {**cal_vals, "sign_calibration_ok": sign_ok, **rank_meta}

            reps: list[dict[str, Any]] = [
                {
                    **w10.make_lineage_fields(
                        module_role="M2_LADDER",
                        parent_backbone_id=bb_id,
                        sequence_track=str(anc["sequence_track"]),
                        parent_wt_id=wt_id,
                        ladder_rung="R0_WT",
                        mutation_set="WT",
                        oracle_seed=1,
                        seq=wt_seq,
                    ),
                    "design_id": f"{wt_id}_R0_WT",
                    "active_arm": active_arm,
                    "best_fusion_term": anc["best_fusion_term"],
                    "d_term_n624_glycent": anc["d_term_n624_glycent"],
                    "sequence": wt_seq,
                    "is_ctl": 0,
                    "stabddg_mean": 0.0,
                    "stabddg_sd": 0.0,
                    "thermompnn_ddg_fold": 0.0,
                    "tmol_delta_dE_bind": 0.0,
                    "rung_in_target_bin": 1,
                }
            ]
            for sr in chosen_r1_r3:
                rung = str(sr["ladder_rung"])
                reps.append(
                    {
                        **sr,
                        **w10.make_lineage_fields(
                            module_role="M2_LADDER",
                            parent_backbone_id=bb_id,
                            sequence_track=str(anc["sequence_track"]),
                            parent_wt_id=wt_id,
                            ladder_rung=rung,
                            mutation_set=str(sr["mutation_set"]),
                            oracle_seed=1,
                            seq=str(sr["sequence"]),
                        ),
                        "design_id": f"{wt_id}_{rung}",
                        "active_arm": active_arm,
                        "best_fusion_term": anc["best_fusion_term"],
                        "d_term_n624_glycent": anc["d_term_n624_glycent"],
                        "is_ctl": 0,
                    }
                )
            if r5_ctl is not None:
                reps.append(
                    {
                        **r5_ctl,
                        **w10.make_lineage_fields(
                            module_role="M2_LADDER",
                            parent_backbone_id=bb_id,
                            sequence_track="m2_r5_ctl",
                            parent_wt_id=wt_id,
                            ladder_rung="R5_ctl",
                            mutation_set=str(r5_ctl["mutation_set"]),
                            oracle_seed=1,
                            seq=str(r5_ctl["sequence"]),
                        ),
                        "design_id": f"{wt_id}_R5_ctl",
                        "active_arm": active_arm,
                        "best_fusion_term": anc["best_fusion_term"],
                        "d_term_n624_glycent": anc["d_term_n624_glycent"],
                        "is_ctl": 1,
                        "stabddg_mean": "",
                        "stabddg_sd": "",
                        "thermompnn_ddg_fold": "",
                        "tmol_delta_dE_bind": "",
                        "rung_in_target_bin": "",
                    }
                )

            # Binary AF3 pose-preservation check on bare rigid primary target (NEVER used to rank!)
            r0_cif: Path | None = None
            rung_pose_ok: dict[str, int] = {}
            for rep in reps:
                did = str(rep["design_id"])
                bseq = str(rep["sequence"]).strip().upper()
                jn = f"{did}_bare_pose_s1".lower()
                pl = build_batch1_af3_json(
                    name=jn,
                    target_seq=prim_seq,
                    target_msa_fields=prim_msa,
                    binder_seq=bseq,
                    binder_msa_fields=(f">B\n{bseq}\n", "", []),
                    glycan_anchors_1based=(),
                    seed=1,
                )
                cp, sm, _ = rec._run_or_load_af3(runner, f0_dir / "af3_pose", jn, pl)
                if rep["ladder_rung"] == "R0_WT":
                    r0_cif = cp
                    pose_rmsd = 0.0
                else:
                    pose_rmsd = _compute_binder_pose_rmsd_on_target(
                        cp, r0_cif or Path(anc["wt_ref_cif"]), target_fb_start=p_start, anchor_ca_ranges=arm_cfg["anchor_ca_ranges"]
                    )
                ip = round(float(gb.extract_af3_chain_iptms(sm, bare=True)["glyco_binder_vs_target_iptm"]), 4)
                atoms_p = cc.parse_struct_heavy_atoms(cp)
                a_at = [a for a in atoms_p if str(a["chain"]) == "A"]
                b_xyz = np.asarray([a["xyz"] for a in atoms_p if str(a["chain"]) == "B"], dtype=np.float64)
                fb_off = p_start - 1
                s4_c = _pair_atom_hits(b_xyz, np.asarray([a["xyz"] for a in a_at if FB_S4_RANGE[0] <= int(a["resnum"]) + fb_off <= FB_S4_RANGE[1]], dtype=np.float64), 4.5)
                s5c_c = _pair_atom_hits(b_xyz, np.asarray([a["xyz"] for a in a_at if _in_ranges(int(a["resnum"]) + fb_off, FB_S5_CORE_RANGES)], dtype=np.float64), 4.5)
                lccl_c = _pair_atom_hits(b_xyz, np.asarray([a["xyz"] for a in a_at if FB_LCCL_RANGE[0] <= int(a["resnum"]) + fb_off <= FB_LCCL_RANGE[1]], dtype=np.float64), 4.5)
                anc_c = (s4_c + s5c_c) if active_arm == ARM_V3B else lccl_c
                if rep["ladder_rung"] == "R5_ctl":
                    gate_ok = evaluate_f0_r5_ctl_pose_gate(ip, anc_c, pose_rmsd)
                else:
                    c_ok = (s4_c >= 8 and s5c_c >= 5) if active_arm == ARM_V3B else (lccl_c >= 10)
                    gate_ok = int(pose_rmsd <= 1.5 and c_ok)
                rung_pose_ok[str(rep["ladder_rung"])] = gate_ok
                rep.update(
                    {
                        "bare_pose_ipTM": ip,
                        "pose_ca_rmsd_to_r0": pose_rmsd,
                        "m2_sushi4_c45": s4_c,
                        "m2_sushi5c_c45": s5c_c,
                        "m2_lccl_c45": lccl_c,
                        "m2_s4s5_c45": anc_c,
                        "pose_gate_ok": gate_ok,
                        "bare_pose_cif": str(cp),
                    }
                )
                ladder_rows.append(rep)

            if (
                rung_pose_ok.get("R2_mid", 0) == 1
                and rung_pose_ok.get("R3_weak", 0) == 1
                and rung_pose_ok.get("R5_ctl", 0) == 1
            ):
                parents_passed_f0 += 1
    finally:
        m1a._release_af3_runner(runner)
        del runner
        gc.collect()

    w10.write_lineage_tsv(f0_dir / "m2_attenuation_ladder.tsv", ladder_rows)
    breaker = {
        "active_arm": active_arm,
        "n_parents": len(anchors),
        "parents_passed_f0": parents_passed_f0,
        "f0_breaker_pass": parents_passed_f0 >= 1,
        "calibration": cal_report,
    }
    _write_json(f0_dir / "f0_breaker.json", breaker)
    LOG.info("stage_f0_select_and_af3 DONE: %d rows, parents_passed=%d/%d", len(ladder_rows), parents_passed_f0, len(anchors))
    if not breaker["f0_breaker_pass"] and not getattr(args, "no_fail_breaker", False):
        LOG.error("Stage F0 attenuation breaker HALT (exit 2): %s", json.dumps(breaker))
        return 2
    return 0


def cmd_stage_f1_linker_loop(args: argparse.Namespace) -> int:
    """Stage F1 (GPU `PY_AF3`): Polarity-aware closed-loop `±2 aa` linker controller on `Gal3C-WT x M2_R2_mid`."""
    run = Path(args.run)
    f0_dir = run / "f0_ladder"
    f1_dir = run / "f1_linker"
    af3_root = run / "af3_cache"
    f1_dir.mkdir(parents=True, exist_ok=True)

    ladder = gb.read_tsv(f0_dir / "m2_attenuation_ladder.tsv")
    if not ladder:
        raise FileNotFoundError(f"Missing or empty {f0_dir / 'm2_attenuation_ladder.tsv'}")
    active_arm = str(ladder[0].get("active_arm") or ARM_V3B).strip().upper()
    arm_cfg = ARM_TARGET_CONFIG[active_arm]
    p_start, p_end, p_cys, _, p_n624 = arm_cfg["primary_span"]
    c_start, c_end, c_cys, c_n523, c_n624 = arm_cfg["ctld_span"]

    prim_seq, prim_msa = slice_factor_c_span_msa(Path(args.full_bare_json), fb_start=p_start, fb_end=p_end, expected_cys=p_cys)
    ctld_seq, ctld_msa = slice_factor_c_span_msa(Path(args.full_bare_json), fb_start=c_start, fb_end=c_end, expected_cys=c_cys)
    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))

    # Pick R2_mid (fallback R0_WT) per parent
    by_parent: dict[str, dict[str, dict[str, str]]] = {}
    for r in ladder:
        by_parent.setdefault(str(r["parent_wt_id"]), {})[str(r["ladder_rung"])] = r
    f1_parents = [
        rungs.get("R2_mid") or rungs.get("R1_mild") or rungs["R0_WT"]
        for _, rungs in sorted(by_parent.items())
        if ("R2_mid" in rungs or "R1_mild" in rungs or "R0_WT" in rungs)
    ][: int(args.max_parents)]

    runner = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=F1_F2_AF3_BUCKETS,
    )
    trace_rows: list[dict[str, Any]] = []
    de_trace_rows: list[dict[str, Any]] = []
    opt_rows: list[dict[str, Any]] = []
    try:
        for p_idx, p_row in enumerate(f1_parents):
            wt_id = str(p_row["parent_wt_id"])
            bb_id = str(p_row["parent_backbone_id"])
            m2_seq = str(p_row["sequence"]).strip().upper()
            term = str(p_row.get("best_fusion_term") or "N").strip().upper()
            d_n624 = _as_float(p_row.get("d_term_n624_glycent"), 20.0)
            bounds = get_polarity_linker_bounds(term, d_n624)
            cur_len = int(bounds["start_len"])
            visited: set[int] = set()
            parent_steps: list[dict[str, Any]] = []

            for it in range(max(1, int(args.max_loop_iters))):
                visited.add(cur_len)
                did = f"WT_LECTIN-Gal3C__{wt_id}_{p_row['ladder_rung']}__L{cur_len}"
                fus = assemble_batch1_fusion(
                    design_id=did,
                    m2_seq=m2_seq,
                    m2_parent_bb=bb_id,
                    m2_parent_wt=wt_id,
                    ladder_rung=str(p_row["ladder_rung"]),
                    mutation_set=str(p_row.get("mutation_set") or ""),
                    linker_len=cur_len,
                    best_fusion_term=term,
                    module_role="FUSION_BATCH1_F1",
                )
                fseq = str(fus["sequence"])
                m2_rng = (int(fus["m2_start"]), int(fus["m2_end"]))
                m1_rng = (int(fus["m1_start"]), int(fus["m1_end"]))
                lnk_rng = (int(fus["linker_start"]), int(fus["linker_end"]))
                chim_msa = build_chimeric_fusion_msa_fields(
                    Path(args.gal3c_msa_json),
                    full_fusion_seq=fseq,
                    m1_start_1based=m1_rng[0],
                    m1_end_1based=m1_rng[1],
                    is_gal3c_7a_ctl=False,
                )

                # 1) apo_fusion (256)
                jn_apo = f"{did}_apo_s1".lower()
                pl_apo = build_batch1_af3_json(
                    name=jn_apo, target_seq=None, target_msa_fields=None, binder_seq=fseq, binder_msa_fields=chim_msa, seed=1
                )
                cp_apo, _, cf_apo = rec._run_or_load_af3(runner, af3_root / "apo", jn_apo, pl_apo)
                apo_m = cs.compute_apo_intra_domain_contacts(cp_apo, m2_range=m2_rng, m1_range=m1_rng)
                apo_m1_plddt = compute_span_plddt(cf_apo, cp_apo, chain_id="B", res_range=m1_rng)
                apo_m2_plddt = compute_span_plddt(cf_apo, cp_apo, chain_id="B", res_range=m2_rng)

                # 2) primary_glyco (+N624 A3G3F, 768)
                jn_p = f"{did}_prim_n624_s1".lower()
                pl_p = build_batch1_af3_json(
                    name=jn_p,
                    target_seq=prim_seq,
                    target_msa_fields=prim_msa,
                    binder_seq=fseq,
                    binder_msa_fields=chim_msa,
                    glycan_anchors_1based=(int(p_n624),),
                    seed=1,
                )
                cp_p, sm_p, cf_p = rec._run_or_load_af3(runner, af3_root / "prim_n624", jn_p, pl_p)
                sc_p = score_batch1_fusion_complex(
                    cif_path=cp_p,
                    summary=sm_p,
                    confidences=cf_p,
                    active_arm=active_arm,
                    target_fb_start=p_start,
                    glycan_mode="n624",
                    m2_range=m2_rng,
                    m1_range=m1_rng,
                    linker_range=lnk_rng,
                    full_bare_atoms=full_bare_atoms,
                    n624_local_anchor=int(p_n624),
                )

                # 3) Fast-gated dual N523+N624 check (1024) ONLY if primary engages both arms
                prim_arms_ok = (
                    (sc_p["m2_sushi4_c45"] >= 10 and sc_p["m2_sushi5c_c45"] >= 6 and sc_p["m1_n624_gly_c45"] >= 15)
                    if active_arm == ARM_V3B
                    else (sc_p["m2_lccl_c45"] >= 15 and sc_p["m1_n624_gly_c45"] >= 15)
                )
                n523_only_gly_c45: int | str = ""
                l10_n523_gate_ok = 1
                if prim_arms_ok:
                    jn_d = f"{did}_dual_n523_n624_s1".lower()
                    pl_d = build_batch1_af3_json(
                        name=jn_d,
                        target_seq=ctld_seq,
                        target_msa_fields=ctld_msa,
                        binder_seq=fseq,
                        binder_msa_fields=chim_msa,
                        glycan_anchors_1based=(int(c_n523), int(c_n624)),
                        seed=1,
                    )
                    cp_d, sm_d, cf_d = rec._run_or_load_af3(runner, af3_root / "dual_n523_n624", jn_d, pl_d)
                    sc_eval = score_batch1_fusion_complex(
                        cif_path=cp_d,
                        summary=sm_d,
                        confidences=cf_d,
                        active_arm=active_arm,
                        target_fb_start=c_start,
                        glycan_mode="dual",
                        m2_range=m2_rng,
                        m1_range=m1_rng,
                        linker_range=lnk_rng,
                        full_bare_atoms=full_bare_atoms,
                        n624_local_anchor=int(c_n624),
                    )
                    dual_checked = 1

                    # Hard Gate on C-term L10_GGGGS2: strictly require fusion_n523_gly_c45 == 0 on BOTH n523_only AND dual!
                    if term == "C" and cur_len == 10:
                        jn_523 = f"{did}_n523_only_s1".lower()
                        cp_523, sm_523, cf_523 = rec._run_or_load_af3(
                            runner,
                            af3_root / "n523_only",
                            jn_523,
                            build_batch1_af3_json(
                                name=jn_523,
                                target_seq=ctld_seq,
                                target_msa_fields=ctld_msa,
                                binder_seq=fseq,
                                binder_msa_fields=chim_msa,
                                glycan_anchors_1based=(int(c_n523),),
                                seed=1,
                            ),
                        )
                        sc_523 = score_batch1_fusion_complex(
                            cif_path=cp_523,
                            summary=sm_523,
                            confidences=cf_523,
                            active_arm=active_arm,
                            target_fb_start=c_start,
                            glycan_mode="n523_only",
                            m2_range=m2_rng,
                            m1_range=m1_rng,
                            linker_range=lnk_rng,
                            full_bare_atoms=full_bare_atoms,
                        )
                        n523_only_gly_c45 = int(sc_523["fusion_n523_gly_c45"])
                        if n523_only_gly_c45 > 0 or int(sc_eval["fusion_n523_gly_c45"]) > 0:
                            l10_n523_gate_ok = 0
                            sc_eval = {**sc_eval, "dual_engagement_ok": 0}
                else:
                    sc_eval = sc_p
                    dual_checked = 0
                    if term == "C" and cur_len == 10:
                        l10_n523_gate_ok = 0

                step_ev = {
                    **fus,
                    "active_arm": active_arm,
                    "iter_idx": it,
                    "dual_checked": dual_checked,
                    "n523_only_gly_c45": n523_only_gly_c45,
                    "l10_n523_gate_ok": l10_n523_gate_ok,
                    "m2_evolved_seq": m2_seq,
                    **apo_m,
                    "apo_m1_pLDDT": apo_m1_plddt,
                    "apo_m2_pLDDT": apo_m2_plddt,
                    **sc_eval,
                }
                next_len, reason = decide_batch1_next_linker_length(
                    cur_len, step_ev, visited, best_fusion_term=term
                )
                step_ev["next_linker_len"] = "" if next_len is None else int(next_len)
                step_ev["decision_reason"] = reason
                trace_rows.append(step_ev)
                parent_steps.append(step_ev)
                if next_len is None:
                    break
                cur_len = next_len

            if parent_steps:
                passed_closed_loop = any(
                    int(r["dual_engagement_ok"]) == 1
                    and int(r["apo_noncollapse_ok"]) == 1
                    and int(r["full_bare_0clash_ok"]) == 1
                    and int(r.get("l10_n523_gate_ok", 1)) == 1
                    for r in parent_steps
                )
                if (not passed_closed_loop) and bool(getattr(args, "enable_junction_de", True)):
                    seed_step = max(
                        parent_steps,
                        key=lambda r: (
                            int(r["dual_engagement_ok"]),
                            int(r["apo_noncollapse_ok"]),
                            int(r["full_bare_0clash_ok"]),
                            compute_junction_de_fitness(r),
                        ),
                    )
                    LOG.info(
                        "Stage F1 closed-loop L4..L10 yielded 0 passing fusions for %s (%s); launching bounded Junction DE (%dx%d)",
                        wt_id,
                        bb_id,
                        int(getattr(args, "de_gens", JUNCTION_DE_DEFAULT_GENS)),
                        int(getattr(args, "de_pop", JUNCTION_DE_DEFAULT_POP)),
                    )
                    de_rows_p, best_de = run_junction_directed_evolution(
                        runner=runner,
                        seed_step=seed_step,
                        p_row=p_row,
                        active_arm=active_arm,
                        ctld_seq=ctld_seq,
                        ctld_msa=ctld_msa,
                        c_start=c_start,
                        c_n523=int(c_n523),
                        c_n624=int(c_n624),
                        full_bare_atoms=full_bare_atoms,
                        gal3c_msa_json=Path(args.gal3c_msa_json),
                        af3_root=af3_root,
                        n_generations=int(getattr(args, "de_gens", JUNCTION_DE_DEFAULT_GENS)),
                        pop_size=int(getattr(args, "de_pop", JUNCTION_DE_DEFAULT_POP)),
                        rng_seed=int(getattr(args, "de_seed", 42)) + p_idx,
                    )
                    de_trace_rows.extend(de_rows_p)
                    if best_de is not None:
                        parent_steps.append(best_de)

                best = max(
                    parent_steps,
                    key=lambda r: (
                        int(r["dual_engagement_ok"]),
                        int(r["apo_noncollapse_ok"]),
                        int(r["full_bare_0clash_ok"]),
                        int(r.get("l10_n523_gate_ok", 1)),
                        -int(r.get("is_junction_de", 0)),
                        -int(r["linker_len"]),
                        float(r["dual_iptm"]),
                    ),
                )
                opt_rows.append(
                    {
                        **best,
                        "optimal_linker_len": int(best["linker_len"]),
                        "lengths_visited": ",".join(str(x["linker_len"]) for x in parent_steps if int(x.get("is_junction_de", 0)) == 0),
                    }
                )
    finally:
        m1a._release_af3_runner(runner)
        del runner
        gc.collect()

    w10.write_lineage_tsv(f1_dir / "closed_loop_trace.tsv", trace_rows)
    if de_trace_rows:
        w10.write_lineage_tsv(f1_dir / "junction_de_trace.tsv", de_trace_rows)
    w10.write_lineage_tsv(f1_dir / "f1_optimal_linkers.tsv", opt_rows)
    n_f1_ok = sum(
        1
        for r in opt_rows
        if _as_int(r.get("dual_engagement_ok")) == 1
        and _as_int(r.get("apo_noncollapse_ok")) == 1
        and _as_int(r.get("full_bare_clash_3A"), 999) == 0
    )
    f1_breaker = {
        "active_arm": active_arm,
        "n_parents": len(opt_rows),
        "n_f1_pass": n_f1_ok,
        "n_junction_de_evals": len(de_trace_rows),
        "n_junction_de_selected": sum(1 for r in opt_rows if _as_int(r.get("is_junction_de")) == 1),
        "f1_breaker_pass": n_f1_ok >= 1,
    }
    _write_json(f1_dir / "f1_breaker.json", f1_breaker)
    LOG.info("stage_f1_linker_loop DONE: %d trace steps, %d/%d parents passed F1", len(trace_rows), n_f1_ok, len(opt_rows))
    if not f1_breaker["f1_breaker_pass"] and not getattr(args, "no_fail_breaker", False):
        LOG.error("Stage F1 linker loop breaker HALT (exit 2): %s", json.dumps(f1_breaker))
        return 2
    return 0


def cmd_stage_f2_full_ladder(args: argparse.Namespace) -> int:
    """Stage F2 (GPU `PY_AF3`): Full target evaluation ladder + 3 matched controls (`<= 4` cands + `3` ctrls)."""
    run = Path(args.run)
    f0_dir = run / "f0_ladder"
    f1_dir = run / "f1_linker"
    f2_dir = run / "f2_ladder"
    af3_root = run / "af3_cache"
    f2_dir.mkdir(parents=True, exist_ok=True)

    opt_rows = gb.read_tsv(f1_dir / "f1_optimal_linkers.tsv")
    ladder = gb.read_tsv(f0_dir / "m2_attenuation_ladder.tsv")
    if not opt_rows or not ladder:
        raise FileNotFoundError("Missing Stage F0 or Stage F1 TSV inputs for Stage F2")

    active_arm = str(opt_rows[0].get("active_arm") or ARM_V3B).strip().upper()
    arm_cfg = ARM_TARGET_CONFIG[active_arm]
    p_start, p_end, p_cys, _, p_n624 = arm_cfg["primary_span"]
    c_start, c_end, c_cys, c_n523, c_n624 = arm_cfg["ctld_span"]
    same_ctld_span = (p_start == c_start and p_end == c_end)

    prim_seq, prim_msa = slice_factor_c_span_msa(Path(args.full_bare_json), fb_start=p_start, fb_end=p_end, expected_cys=p_cys)
    ctld_seq, ctld_msa = (
        (prim_seq, prim_msa)
        if same_ctld_span
        else slice_factor_c_span_msa(Path(args.full_bare_json), fb_start=c_start, fb_end=c_end, expected_cys=c_cys)
    )
    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))

    ladder_by_parent: dict[str, dict[str, dict[str, str]]] = {}
    for r in ladder:
        ladder_by_parent.setdefault(str(r["parent_wt_id"]), {})[str(r["ladder_rung"])] = r

    # Build primary candidates (R2_mid, R3_weak at optimal L* / DE junction) + 3 matched controls for the top parent
    eval_specs: list[dict[str, Any]] = []
    for opt in opt_rows[: int(args.max_parents)]:
        wt_id = str(opt["parent_wt_id"])
        bb_id = str(opt["parent_backbone_id"])
        term = str(opt["best_fusion_term"])
        l_star = _as_int(opt.get("optimal_linker_len") or opt.get("linker_len"), 6)
        is_de = _as_int(opt.get("is_junction_de")) == 1
        c_lnk_seq = str(opt.get("linker_seq") or "").strip().upper() if is_de else None
        c_lnk_id = str(opt.get("linker_id") or "").strip() if is_de else None
        c_m1_seq = str(opt.get("m1_seq") or "").strip().upper() if (is_de and opt.get("m1_seq")) else None
        de_m2_seq = str(opt.get("m2_evolved_seq") or "").strip().upper() if is_de else ""
        rungs = ladder_by_parent.get(wt_id, {})
        for rname in ("R2_mid", "R3_weak"):
            if rname not in rungs:
                continue
            rr = rungs[rname]
            m2_cand_seq = (
                apply_m2_junction_patch(str(rr["sequence"]), evolved_m2_seq=de_m2_seq, best_fusion_term=term)
                if (is_de and de_m2_seq)
                else str(rr["sequence"])
            )
            tag_l = c_lnk_id if (is_de and c_lnk_id) else f"L{l_star}"
            did = f"WT_LECTIN-Gal3C__{wt_id}_{rname}__{tag_l}"
            eval_specs.append(
                assemble_batch1_fusion(
                    design_id=did,
                    m2_seq=m2_cand_seq,
                    m2_parent_bb=bb_id,
                    m2_parent_wt=wt_id,
                    ladder_rung=rname,
                    mutation_set=str(rr.get("mutation_set") or ""),
                    linker_len=l_star,
                    best_fusion_term=term,
                    is_gal3c_7a_ctl=False,
                    is_ctl=0,
                    control_type="",
                    module_role="FUSION_BATCH1",
                    custom_linker_seq=c_lnk_seq,
                    custom_linker_id=c_lnk_id,
                    custom_m1_seq=c_m1_seq,
                    is_junction_de=int(is_de),
                )
            )

    # 3 matched controls on the top parent (same L* / DE junction & polarity)
    top_opt = opt_rows[0]
    top_wt = str(top_opt["parent_wt_id"])
    top_bb = str(top_opt["parent_backbone_id"])
    top_term = str(top_opt["best_fusion_term"])
    top_l = _as_int(top_opt.get("optimal_linker_len") or top_opt.get("linker_len"), 6)
    top_is_de = _as_int(top_opt.get("is_junction_de")) == 1
    top_lnk_seq = str(top_opt.get("linker_seq") or "").strip().upper() if top_is_de else None
    top_lnk_id = str(top_opt.get("linker_id") or "").strip() if top_is_de else None
    top_m1_seq = str(top_opt.get("m1_seq") or "").strip().upper() if (top_is_de and top_opt.get("m1_seq")) else None
    top_de_m2 = str(top_opt.get("m2_evolved_seq") or "").strip().upper() if top_is_de else ""
    top_rungs = ladder_by_parent[top_wt]
    r2_row = top_rungs.get("R2_mid") or top_rungs["R0_WT"]
    r5_row = top_rungs.get("R5_ctl") or r2_row
    r2_seq = (
        apply_m2_junction_patch(str(r2_row["sequence"]), evolved_m2_seq=top_de_m2, best_fusion_term=top_term)
        if (top_is_de and top_de_m2)
        else str(r2_row["sequence"])
    )
    r5_seq = (
        apply_m2_junction_patch(str(r5_row["sequence"]), evolved_m2_seq=top_de_m2, best_fusion_term=top_term)
        if (top_is_de and top_de_m2)
        else str(r5_row["sequence"])
    )

    eval_specs.extend(
        [
            assemble_batch1_fusion(
                design_id=f"WT_LECTIN-Gal3C-7A__{top_wt}_R5__L{top_l}_ctl_double_null",
                m2_seq=r5_seq,
                m2_parent_bb=top_bb,
                m2_parent_wt=top_wt,
                ladder_rung="R5_ctl",
                mutation_set=f"Gal3C_7A+{r5_row.get('mutation_set', 'R5')}",
                linker_len=top_l,
                best_fusion_term=top_term,
                is_gal3c_7a_ctl=True,
                is_ctl=1,
                control_type="double_null_ctl",
                module_role="FUSION_BATCH1_CTL",
                custom_linker_seq=top_lnk_seq,
                custom_linker_id=top_lnk_id,
                custom_m1_seq=top_m1_seq,
                is_junction_de=int(top_is_de),
            ),
            assemble_batch1_fusion(
                design_id=f"WT_LECTIN-Gal3C-7A__{top_wt}_R2__L{top_l}_ctl_m1_dead",
                m2_seq=r2_seq,
                m2_parent_bb=top_bb,
                m2_parent_wt=top_wt,
                ladder_rung=str(r2_row["ladder_rung"]),
                mutation_set=f"Gal3C_7A+{r2_row.get('mutation_set', '')}",
                linker_len=top_l,
                best_fusion_term=top_term,
                is_gal3c_7a_ctl=True,
                is_ctl=1,
                control_type="arm_ablation_m1",
                module_role="FUSION_BATCH1_CTL",
                custom_linker_seq=top_lnk_seq,
                custom_linker_id=top_lnk_id,
                custom_m1_seq=top_m1_seq,
                is_junction_de=int(top_is_de),
            ),
            assemble_batch1_fusion(
                design_id=f"WT_LECTIN-Gal3C__{top_wt}_R5__L{top_l}_ctl_m2_dead",
                m2_seq=r5_seq,
                m2_parent_bb=top_bb,
                m2_parent_wt=top_wt,
                ladder_rung="R5_ctl",
                mutation_set=str(r5_row.get("mutation_set", "R5")),
                linker_len=top_l,
                best_fusion_term=top_term,
                is_gal3c_7a_ctl=False,
                is_ctl=1,
                control_type="arm_ablation_m2",
                module_role="FUSION_BATCH1_CTL",
                custom_linker_seq=top_lnk_seq,
                custom_linker_id=top_lnk_id,
                custom_m1_seq=top_m1_seq,
                is_junction_de=int(top_is_de),
            ),
        ]
    )

    runner = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=F1_F2_AF3_BUCKETS,
    )
    out_rows: list[dict[str, Any]] = []
    try:
        for spec in eval_specs:
            did = str(spec["design_id"])
            fseq = str(spec["sequence"])
            is_ctl = _as_int(spec["is_ctl"])
            is_7a = bool(spec["is_gal3c_7a_ctl"])
            m2_rng = (int(spec["m2_start"]), int(spec["m2_end"]))
            m1_rng = (int(spec["m1_start"]), int(spec["m1_end"]))
            lnk_rng = (int(spec["linker_start"]), int(spec["linker_end"]))
            chim_msa = build_chimeric_fusion_msa_fields(
                Path(args.gal3c_msa_json),
                full_fusion_seq=fseq,
                m1_start_1based=m1_rng[0],
                m1_end_1based=m1_rng[1],
                is_gal3c_7a_ctl=is_7a,
            )

            # (1) apo_fusion (256)
            jn_apo = f"{did}_apo_s1".lower()
            cp_apo, _, cf_apo = rec._run_or_load_af3(
                runner,
                af3_root / "apo",
                jn_apo,
                build_batch1_af3_json(name=jn_apo, target_seq=None, target_msa_fields=None, binder_seq=fseq, binder_msa_fields=chim_msa, seed=1),
            )
            apo_m = cs.compute_apo_intra_domain_contacts(cp_apo, m2_range=m2_rng, m1_range=m1_rng)
            apo_m1_plddt = compute_span_plddt(cf_apo, cp_apo, chain_id="B", res_range=m1_rng)
            apo_m2_plddt = compute_span_plddt(cf_apo, cp_apo, chain_id="B", res_range=m2_rng)
            apo_plddt = round(100.0 * float(hall_score.compute_plddt(cf_apo, chain_id="B")), 2)

            # (2) homodimer_fusion (512)
            jn_hd = f"{did}_homodimer_s1".lower()
            _, sm_hd, _ = rec._run_or_load_af3(
                runner,
                af3_root / "homodimer",
                jn_hd,
                build_batch1_af3_json(name=jn_hd, target_seq=None, target_msa_fields=None, binder_seq=fseq, binder_msa_fields=chim_msa, homodimer=True, seed=1),
            )
            hd_iptm = round(float(sm_hd.get("iptm") or 0.0), 4)

            # (3a) primary_bare (512) + (3b) ctld_bare (411..726 bare) -> exact bare_m1_prot_ipTM & bare_m1_prot_c45 <= 10
            jn_b = f"{did}_prim_bare_s1".lower()
            cp_b, sm_b, cf_b = rec._run_or_load_af3(
                runner,
                af3_root / "prim_bare",
                jn_b,
                build_batch1_af3_json(name=jn_b, target_seq=prim_seq, target_msa_fields=prim_msa, binder_seq=fseq, binder_msa_fields=chim_msa, seed=1),
            )
            sc_b = score_batch1_fusion_complex(
                cif_path=cp_b, summary=sm_b, confidences=cf_b, active_arm=active_arm, target_fb_start=p_start,
                glycan_mode="bare", m2_range=m2_rng, m1_range=m1_rng, linker_range=lnk_rng, full_bare_atoms=full_bare_atoms,
            )
            if same_ctld_span:
                cp_cb, sc_cb = cp_b, sc_b
            else:
                jn_cb = f"{did}_ctld_bare_s1".lower()
                cp_cb, sm_cb, cf_cb = rec._run_or_load_af3(
                    runner,
                    af3_root / "ctld_bare",
                    jn_cb,
                    build_batch1_af3_json(name=jn_cb, target_seq=ctld_seq, target_msa_fields=ctld_msa, binder_seq=fseq, binder_msa_fields=chim_msa, seed=1),
                )
                sc_cb = score_batch1_fusion_complex(
                    cif_path=cp_cb, summary=sm_cb, confidences=cf_cb, active_arm=active_arm, target_fb_start=c_start,
                    glycan_mode="bare", m2_range=m2_rng, m1_range=m1_rng, linker_range=lnk_rng, full_bare_atoms=full_bare_atoms,
                )

            # (4) primary_glyco (+N624, 2 seeds on candidates / 1 on controls)
            p_seeds = (1,) if is_ctl else (1, 2)
            p_res = []
            for sd in p_seeds:
                jn_p = f"{did}_prim_n624_s{sd}".lower()
                cp_p, sm_p, cf_p = rec._run_or_load_af3(
                    runner,
                    af3_root / "prim_n624",
                    jn_p,
                    build_batch1_af3_json(name=jn_p, target_seq=prim_seq, target_msa_fields=prim_msa, binder_seq=fseq, binder_msa_fields=chim_msa, glycan_anchors_1based=(int(p_n624),), seed=sd),
                )
                p_res.append(
                    score_batch1_fusion_complex(
                        cif_path=cp_p, summary=sm_p, confidences=cf_p, active_arm=active_arm, target_fb_start=p_start,
                        glycan_mode="n624", m2_range=m2_rng, m1_range=m1_rng, linker_range=lnk_rng, full_bare_atoms=full_bare_atoms, n624_local_anchor=int(p_n624),
                    )
                )

            # (5) ctld_glyco (+N624, 768)
            if same_ctld_span:
                sc_ctld = p_res[0]
            else:
                jn_cg = f"{did}_ctld_n624_s1".lower()
                cp_cg, sm_cg, cf_cg = rec._run_or_load_af3(
                    runner,
                    af3_root / "ctld_n624",
                    jn_cg,
                    build_batch1_af3_json(name=jn_cg, target_seq=ctld_seq, target_msa_fields=ctld_msa, binder_seq=fseq, binder_msa_fields=chim_msa, glycan_anchors_1based=(int(c_n624),), seed=1),
                )
                sc_ctld = score_batch1_fusion_complex(
                    cif_path=cp_cg, summary=sm_cg, confidences=cf_cg, active_arm=active_arm, target_fb_start=c_start,
                    glycan_mode="n624", m2_range=m2_rng, m1_range=m1_rng, linker_range=lnk_rng, full_bare_atoms=full_bare_atoms, n624_local_anchor=int(c_n624),
                )

            # (6) n523_only (+N523 only, N624 bare!, 768)
            jn_523 = f"{did}_n523_only_s1".lower()
            cp_523, sm_523, cf_523 = rec._run_or_load_af3(
                runner,
                af3_root / "n523_only",
                jn_523,
                build_batch1_af3_json(name=jn_523, target_seq=ctld_seq, target_msa_fields=ctld_msa, binder_seq=fseq, binder_msa_fields=chim_msa, glycan_anchors_1based=(int(c_n523),), seed=1),
            )
            sc_523 = score_batch1_fusion_complex(
                cif_path=cp_523, summary=sm_523, confidences=cf_523, active_arm=active_arm, target_fb_start=c_start,
                glycan_mode="n523_only", m2_range=m2_rng, m1_range=m1_rng, linker_range=lnk_rng, full_bare_atoms=full_bare_atoms,
            )

            # (7) dual_n523_n624 (1024, 3 seeds on candidates / 1 on controls)
            d_seeds = (1,) if is_ctl else tuple(range(1, int(args.dual_seeds) + 1))
            d_res = []
            d_cifs: list[str] = []
            for sd in d_seeds:
                jn_d = f"{did}_dual_n523_n624_s{sd}".lower()
                cp_d, sm_d, cf_d = rec._run_or_load_af3(
                    runner,
                    af3_root / "dual_n523_n624",
                    jn_d,
                    build_batch1_af3_json(name=jn_d, target_seq=ctld_seq, target_msa_fields=ctld_msa, binder_seq=fseq, binder_msa_fields=chim_msa, glycan_anchors_1based=(int(c_n523), int(c_n624)), seed=sd),
                )
                d_cifs.append(str(cp_d))
                d_res.append(
                    score_batch1_fusion_complex(
                        cif_path=cp_d, summary=sm_d, confidences=cf_d, active_arm=active_arm, target_fb_start=c_start,
                        glycan_mode="dual", m2_range=m2_rng, m1_range=m1_rng, linker_range=lnk_rng, full_bare_atoms=full_bare_atoms, n624_local_anchor=int(c_n624),
                    )
                )

            # Conservative 3-seed aggregation + exact M1 Glyco AND-Gate (`m1_glyco_delta = dual_m1_glyco_ipTM - bare_m1_prot_ipTM`)
            dual_m1_gly_iptm = round(min(r["m1_glyco_ipTM"] for r in d_res), 4)
            bare_m1_prot_iptm = round(max(sc_b["m1_prot_ipTM"], sc_cb["m1_prot_ipTM"]), 4)
            m1_glyco_delta = round(dual_m1_gly_iptm - bare_m1_prot_iptm, 4)
            row: dict[str, Any] = {
                **spec,
                "active_arm": active_arm,
                "oracle_seed": ",".join(str(s) for s in d_seeds),
                **apo_m,
                "apo_pLDDT": apo_plddt,
                "apo_m1_pLDDT": apo_m1_plddt,
                "apo_m2_pLDDT": apo_m2_plddt,
                "homodimer_ipTM": hd_iptm,
                "bare_prot_ipTM": sc_b["prot_ipTM"],
                "bare_m2_s4s5_c45": sc_b["m2_s4s5_c45"],
                "bare_m1_prot_c45": max(sc_b["m1_prot_c45"], sc_cb["m1_prot_c45"]),
                "bare_m1_prot_ipTM": bare_m1_prot_iptm,
                "prim_n624_prot_ipTM": round(min(r["prot_ipTM"] for r in p_res), 4),
                "prim_n624_m1_glyco_ipTM": round(min(r["m1_glyco_ipTM"] for r in p_res), 4),
                "ctld_n624_ctld_c45": sc_ctld["fusion_ctld_c45"],
                "n523_only_gly_c45": sc_523["fusion_n523_gly_c45"],
                "dual_iptm": round(min(r["dual_iptm"] for r in d_res), 4),
                "dual_iptm_mean": round(float(np.mean([r["dual_iptm"] for r in d_res])), 4),
                "dual_prot_ipTM": round(min(r["prot_ipTM"] for r in d_res), 4),
                "dual_m1_glyco_ipTM": dual_m1_gly_iptm,
                "m1_glyco_delta": m1_glyco_delta,
                "m2_sushi4_c45": min(r["m2_sushi4_c45"] for r in d_res),
                "m2_sushi5c_c45": min(r["m2_sushi5c_c45"] for r in d_res),
                "m2_lccl_c45": min(r["m2_lccl_c45"] for r in d_res),
                "m2_s4s5_c45": min(r["m2_s4s5_c45"] for r in d_res),
                "m1_n624_gly_c45": min(r["m1_n624_gly_c45"] for r in d_res),
                "dual_m1_prot_c45": max(r["m1_prot_c45"] for r in d_res),
                "fusion_n523_gly_c45": max(r["fusion_n523_gly_c45"] for r in d_res),
                "m2_ctld_c45": max(r["m2_ctld_c45"] for r in d_res),
                "m1_ctld_c45": max(r["m1_ctld_c45"] for r in d_res),
                "fusion_ctld_c45": max(r["fusion_ctld_c45"] for r in d_res),
                "full_bare_clash_3A": max(max(r["full_bare_clash_3A"] for r in d_res), sc_ctld["full_bare_clash_3A"], max(r["full_bare_clash_3A"] for r in p_res)),
                "stretch_frac": round(max(r["stretch_frac"] for r in d_res), 4),
                "glyco_stereo_ok": min(r["glyco_stereo_ok"] for r in d_res),
                "binder_pLDDT": round(min(r["binder_pLDDT"] for r in d_res), 2),
                "rg_norm": round(max(r["rg_norm"] for r in d_res), 3),
                "max_single_helix_frac": round(max(r["max_single_helix_frac"] for r in d_res), 4),
                "globularity_ok": min(r["globularity_ok"] for r in d_res),
                "dual_engagement_ok": min(r["dual_engagement_ok"] for r in d_res),
                "his6_dual_ok": "",
                "full994_prot_ipTM": "",
                "full994_m1_glyco_ipTM": "",
                "full994_m1_n624_gly_c45": "",
                "full994_m2_s4s5_c45": "",
                "full994_clash_3A": "",
                "dual_cif_s1": d_cifs[0],
                "apo_cif": str(cp_apo),
                "bare_cif": str(cp_b),
                "ctld_bare_cif": str(cp_cb),
            }
            row["batch1_pass"] = evaluate_batch1_fusion_pass(row, require_full994=False)
            out_rows.append(row)

        # (8) Distal His6 verification (768, 1 seed) on top <= 2 distinct-BB passing candidates
        seen_his_bb: set[str] = set()
        for row in out_rows:
            if _as_int(row["batch1_pass"]) != 1:
                continue
            bb = str(row["parent_backbone_id"])
            if bb in seen_his_bb or len(seen_his_bb) >= 2:
                continue
            seen_his_bb.add(bb)
            did_h = f"{row['design_id']}_his6"
            row_is_de = _as_int(row.get("is_junction_de")) == 1
            h_fus = assemble_batch1_fusion(
                design_id=did_h,
                m2_seq=str(row["sequence"])[int(row["m2_start"]) - 1 : int(row["m2_end"])],
                m2_parent_bb=bb,
                m2_parent_wt=str(row["parent_wt_id"]),
                ladder_rung=str(row["ladder_rung"]),
                mutation_set=str(row["mutation_set"]),
                linker_len=int(row["linker_len"]),
                best_fusion_term=str(row["best_fusion_term"]),
                is_gal3c_7a_ctl=False,
                append_his6=True,
                module_role="FUSION_BATCH1_HIS6",
                custom_linker_seq=str(row.get("linker_seq") or "").strip() if row_is_de else None,
                custom_linker_id=str(row.get("linker_id") or "").strip() if row_is_de else None,
                custom_m1_seq=str(row["sequence"])[int(row["m1_start"]) - 1 : int(row["m1_end"])] if row_is_de else None,
                is_junction_de=int(row_is_de),
            )
            h_msa = build_chimeric_fusion_msa_fields(
                Path(args.gal3c_msa_json),
                full_fusion_seq=h_fus["sequence"],
                m1_start_1based=int(h_fus["m1_start"]),
                m1_end_1based=int(h_fus["m1_end"]),
                is_gal3c_7a_ctl=False,
            )
            jn_h = f"{did_h}_prim_n624_s1".lower()
            cp_h, sm_h, cf_h = rec._run_or_load_af3(
                runner,
                af3_root / "his6_check",
                jn_h,
                build_batch1_af3_json(
                    name=jn_h, target_seq=prim_seq, target_msa_fields=prim_msa,
                    binder_seq=h_fus["sequence"], binder_msa_fields=h_msa, glycan_anchors_1based=(int(p_n624),), seed=1,
                ),
            )
            sc_h = score_batch1_fusion_complex(
                cif_path=cp_h, summary=sm_h, confidences=cf_h, active_arm=active_arm, target_fb_start=p_start,
                glycan_mode="n624", m2_range=(int(h_fus["m2_start"]), int(h_fus["m2_end"])),
                m1_range=(int(h_fus["m1_start"]), int(h_fus["m1_end"])),
                linker_range=(int(h_fus["linker_start"]), int(h_fus["linker_end"])),
                full_bare_atoms=full_bare_atoms, n624_local_anchor=int(p_n624),
            )
            row["his6_dual_ok"] = int(sc_h["dual_engagement_ok"] == 1 and sc_h["full_bare_clash_3A"] == 0)
            row["batch1_pass"] = evaluate_batch1_fusion_pass(row, require_full994=False)
    finally:
        m1a._release_af3_runner(runner)
        del runner
        gc.collect()

    w10.write_lineage_tsv(f2_dir / "batch1_fusion_pre_full994.tsv", out_rows)
    LOG.info("stage_f2_full_ladder DONE: %d rows (%d passing pre-full994)", len(out_rows), sum(_as_int(r["batch1_pass"]) for r in out_rows))
    return 0


def cmd_stage_f3_full994(args: argparse.Namespace) -> int:
    """Stage F3 (GPU `PY_AF3`, separate runner `buckets=(1280,1536)`): `full994_n624_a3g3f` on top `<= 2` champions."""
    run = Path(args.run)
    pre_tsv = run / "f2_ladder" / "batch1_fusion_pre_full994.tsv"
    if not pre_tsv.exists():
        raise FileNotFoundError(f"Missing {pre_tsv}; run stage_f2_full_ladder first")
    rows = [dict(r) for r in gb.read_tsv(pre_tsv)]
    if not rows:
        raise RuntimeError(f"Empty {pre_tsv}")

    active_arm = str(rows[0].get("active_arm") or ARM_V3B).strip().upper()
    fb_seq, _, fb_msa, _ = rec._load_factor_c_msas(Path(args.full_bare_json))
    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))

    # Select top <= 2 distinct-BB passing candidates (fallback top <= 1 candidate if none passed)
    cands = [r for r in rows if _as_int(r.get("is_ctl")) != 1]
    cands.sort(key=lambda r: (-_as_int(r.get("batch1_pass")), -_as_float(r.get("dual_iptm")), _as_int(r.get("full_bare_clash_3A"), 999)))
    champions: list[dict[str, Any]] = []
    seen_bb: set[str] = set()
    for r in cands:
        if _as_int(r.get("batch1_pass")) != 1:
            continue
        bb = str(r.get("parent_backbone_id") or "")
        if bb in seen_bb:
            continue
        seen_bb.add(bb)
        champions.append(r)
        if len(champions) >= 2:
            break

    if champions:
        runner_full = hall_pred.AF3HotRunner(
            jax_cache_dir=args.jax_cache_dir,
            num_recycles=3,
            num_diffusion_samples=1,
            flash_attention="triton",
            buckets=F3_FULL994_BUCKETS,
        )
        try:
            for row in champions:
                did = str(row["design_id"])
                fseq = str(row["sequence"]).strip().upper()
                m1_rng = (int(row["m1_start"]), int(row["m1_end"]))
                m2_rng = (int(row["m2_start"]), int(row["m2_end"]))
                lnk_rng = (int(row["linker_start"]), int(row["linker_end"]))
                chim_msa = build_chimeric_fusion_msa_fields(
                    Path(args.gal3c_msa_json),
                    full_fusion_seq=fseq,
                    m1_start_1based=m1_rng[0],
                    m1_end_1based=m1_rng[1],
                    is_gal3c_7a_ctl=False,
                )
                jn_f = f"{did}_full994_n624_s1".lower()
                cp_f, sm_f, cf_f = rec._run_or_load_af3(
                    runner_full,
                    run / "af3_cache" / "full994",
                    jn_f,
                    build_batch1_af3_json(
                        name=jn_f, target_seq=fb_seq, target_msa_fields=fb_msa,
                        binder_seq=fseq, binder_msa_fields=chim_msa,
                        glycan_anchors_1based=(int(m1w.FULL_BARE_N624_RES),), seed=1,
                    ),
                )
                sc_f = score_batch1_fusion_complex(
                    cif_path=cp_f, summary=sm_f, confidences=cf_f, active_arm=active_arm, target_fb_start=1,
                    glycan_mode="n624", m2_range=m2_rng, m1_range=m1_rng, linker_range=lnk_rng,
                    full_bare_atoms=full_bare_atoms, n624_local_anchor=int(m1w.FULL_BARE_N624_RES),
                )
                row["full994_prot_ipTM"] = sc_f["prot_ipTM"]
                row["full994_m1_glyco_ipTM"] = sc_f["m1_glyco_ipTM"]
                row["full994_m1_n624_gly_c45"] = sc_f["m1_n624_gly_c45"]
                row["full994_m2_s4s5_c45"] = sc_f["m2_s4s5_c45"]
                row["full994_clash_3A"] = sc_f["full_bare_clash_3A"]
                row["full994_cif"] = str(cp_f)
                row["batch1_pass"] = evaluate_batch1_fusion_pass(row, require_full994=True)
        finally:
            m1a._release_af3_runner(runner_full)
            del runner_full
            gc.collect()

    # Re-evaluate ALL non-control rows under strict require_full994=True (no unchecked sibling leaks!)
    for row in rows:
        row["batch1_pass"] = evaluate_batch1_fusion_pass(row, require_full994=True)

    passing = [r for r in rows if _as_int(r.get("batch1_pass")) == 1]
    ctrls = [r for r in rows if _as_int(r.get("is_ctl")) == 1]
    promoted = (passing + ctrls) if passing else list(rows)

    w10.write_lineage_tsv(run / "batch1_fusion_summary.tsv", rows)
    w10.write_lineage_tsv(run / "batch1_fusion_promoted.tsv", promoted)

    # Emit wet-lab ordering manifest (mapping Gal3C-7A_ctl -> R186S + His6 tags)
    manifest: list[dict[str, Any]] = []
    for r in promoted:
        manifest.append(
            {
                **w10.make_lineage_fields(
                    module_role=str(r.get("module_role") or "FUSION_BATCH1"),
                    parent_backbone_id=str(r.get("parent_backbone_id") or ""),
                    sequence_track=str(r.get("sequence_track") or "wt_lectin_fusion"),
                    parent_wt_id=str(r.get("parent_wt_id") or ""),
                    ladder_rung=str(r.get("ladder_rung") or ""),
                    mutation_set=str(r.get("mutation_set") or ""),
                    linker_id=str(r.get("linker_id") or ""),
                    oracle_seed=str(r.get("oracle_seed") or "1"),
                    seq=str(r.get("wetlab_sequence") or r.get("sequence") or ""),
                ),
                "design_id": r["design_id"],
                "control_type": r.get("control_type", ""),
                "wetlab_m1_equivalent": r.get("wetlab_m1_equivalent", ""),
                "in_silico_sequence": r["sequence"],
                "wetlab_sequence": r.get("wetlab_sequence", r["sequence"]),
                "wetlab_sequence_his6": str(r.get("wetlab_sequence", r["sequence"])) + cs.HIS6_TAG_SEQ,
            }
        )
    w10.write_lineage_tsv(run / "batch1_wetlab_manifest.tsv", manifest)
    LOG.info("stage_f3_full994 DONE: %d summary rows, %d passing, %d full994 checked", len(rows), len(passing), len(champions))
    return 0


def cmd_stage_report(args: argparse.Namespace) -> int:
    """Aggregate timings, breaker JSONs, ladder/fusion counts, and Argon audit verdicts."""
    run = Path(args.run)

    def _rj(p: Path) -> Any:
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            LOG.warning("Could not parse JSON %s: %s", p, exc)
            return None

    def _rt(p: Path) -> list[dict[str, str]]:
        return gb.read_tsv(p) if p.exists() else []

    audits = {p.stem: _rj(p) for p in sorted((run / "logs").glob("audit_*.json"))} if (run / "logs").exists() else {}
    summ = _rt(run / "batch1_fusion_summary.tsv")
    prom = _rt(run / "batch1_fusion_promoted.tsv")
    lad = _rt(run / "f0_ladder" / "m2_attenuation_ladder.tsv")
    pass_bbs = {r.get("parent_backbone_id", "") for r in prom if _as_int(r.get("batch1_pass")) == 1 and r.get("parent_backbone_id")}

    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_dir": str(run),
        "timings": _rt(run / "timings.tsv"),
        "f0_breaker": _rj(run / "f0_ladder" / "f0_breaker.json"),
        "f1_breaker": _rj(run / "f1_linker" / "f1_breaker.json"),
        "counts": {
            "m2_ladder_rows": len(lad),
            "fusion_summary_rows": len(summ),
            "fusion_promoted_rows": len(prom),
            "fusion_hard_pass": sum(_as_int(r.get("batch1_pass")) for r in prom),
            "distinct_passing_backbones": len(pass_bbs),
        },
        "argon_audits": audits,
    }
    _write_json(run / "batch1_fusion_report.json", report)
    LOG.info("stage_report DONE -> %s", run / "batch1_fusion_report.json")
    return 0


# ---------------- CLI ----------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Wave 10 Batch-1 Heterobivalent Fusion & Attenuation Pipeline.")
    ap.add_argument("--dry-check", action="store_true", help="CPU-only check of chimeric MSA padding, polarity caps, and linkers.")
    ap.add_argument("--run", default=DEFAULT_RUN_DIR)
    ap.add_argument("--m2-summary-tsv", default=DEFAULT_M2_SUMMARY_TSV)
    ap.add_argument("--m2-arm", choices=("auto", ARM_V3B, ARM_V3F), default="auto")
    ap.add_argument("--max-parents", type=int, default=2)
    ap.add_argument("--max-loop-iters", type=int, default=4)
    ap.add_argument("--dual-seeds", type=int, default=3)
    ap.add_argument(
        "--enable-junction-de",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable bounded 5x8 AF3-guided Junction DE fallback when L4..L10 yields 0 passing fusions for an M2 BB.",
    )
    ap.add_argument("--de-gens", type=int, default=JUNCTION_DE_DEFAULT_GENS)
    ap.add_argument("--de-pop", type=int, default=JUNCTION_DE_DEFAULT_POP)
    ap.add_argument("--de-seed", type=int, default=42)
    ap.add_argument("--no-fail-breaker", action="store_true")
    ap.add_argument("--full-bare-cif", default=DEFAULT_FULL_BARE_CIF)
    ap.add_argument("--full-bare-json", default=DEFAULT_FULL_BARE_JSON)
    ap.add_argument("--arm2-a3g3f-cif", default=DEFAULT_ARM2_CIF)
    ap.add_argument("--gal3c-msa-json", default=DEFAULT_GAL3C_MSA_JSON)
    ap.add_argument("--jax-cache-dir", default=DEFAULT_JAX_CACHE)
    ap.add_argument(
        "stage",
        nargs="?",
        choices=[
            "stage_f0_prep",
            "stage_f0_tmol",
            "stage_f0_select_and_af3",
            "stage_f1_linker_loop",
            "stage_f2_full_ladder",
            "stage_f3_full994",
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
        "stage_f0_prep": cmd_stage_f0_prep,
        "stage_f0_tmol": cmd_stage_f0_tmol,
        "stage_f0_select_and_af3": cmd_stage_f0_select_and_af3,
        "stage_f1_linker_loop": cmd_stage_f1_linker_loop,
        "stage_f2_full_ladder": cmd_stage_f2_full_ladder,
        "stage_f3_full994": cmd_stage_f3_full994,
        "stage_report": cmd_stage_report,
    }
    return dispatch[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())
