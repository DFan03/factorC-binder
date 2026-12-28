#!/usr/bin/env python3
"""Wave 10 G01 Freeze-Validation Pipeline: Part B 3-Seed Confirmation + Neutral Short C-Term `His6` Qualification.

Resumable single-live-`AF3HotRunner` evaluation (zero hardcoded candidate sequences):
  - **Part 1 (`3` untagged Part B champions):** `099_R1_DEg4v1_WT`, `099_R1_DEg4v1_c08`, `052_R2_DSASSS_WT`
    loaded dynamically from `wetlab_polish_summary.tsv` (merges existing `s1` with fresh `s2, s3` intact
    `full994_n624` + `full994_bare`).
  - **Part 2 (`14` neutral short C-term `His6` constructs):** `6` champions (`099_R2_DEg4v1_WT`,
    `099_R2_DEg3v6_WT`, `099_R1_DEg4v1_WT`, `099_R1_DEg4v1_c08`, `052_R2_DSASSS_c03`, `052_R2_DSASSS_WT`)
    x `{C_H6: "HHHHHH", C_GSGH6: "GSGHHHHHH"}` + `2` matched `C_H6` double-null controls
    (`ctl_099_double_null_C_H6`, `ctl_052_double_null_C_H6`).

Execution discipline:
  - Sub-phase P1 (`buckets=(256, 512)`): `3-seed` `apo` (`s1, s2, s3`) + `homodimer` (`s1`) on all `14`
    Part 2 tagged constructs -> explicit teardown + `gc.collect()`.
  - Sub-phase P2 (`buckets=(1280, 1536)`):
      * Tier 1: `s2, s3` `full994_n624` + `full994_bare` on the `3` Part 1 champions (`6` pairs).
      * Tier 2: best neutral `His6` tag per champion (`6`) + `2` tagged double-null controls (`8` pairs `s1`).
      * Tier 3: clinical `full994_n523_only` off-site specificity (`s1`) on top `<= 2` `his6_holo_ok == 1`
        champions (guaranteeing best `099` + best `052` if available).
      -> explicit teardown + `gc.collect()`.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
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
import n624_wave10_batch1_fusion as b1  # noqa: E402
import n624_wave10_colab_scorer as cs  # noqa: E402
import n624_wave10_dryrun as w10  # noqa: E402
import n624_wave10_dual_evolved_fusion as defus  # noqa: E402
import n624_wave10_final_full994_panel as fpanel  # noqa: E402
import n624_wave10_fusion_full994_probe as fp  # noqa: E402
import n624_wave10_m1_a as m1a  # noqa: E402
import n624_wave10_recovery_dryrun as rec  # noqa: E402
import n624_wave10_wetlab_polish as wp  # noqa: E402
from af3_hall import predictor as hall_pred  # noqa: E402
from af3_hall import scoring as hall_score  # noqa: E402

LOG = logging.getLogger("n624_wave10_g01_freeze_val")

DEFAULT_RUN_DIR = "<DATA_ROOT>/pd/runs/2026-11-28_n624_wave10_g01_freeze_val"
DEFAULT_FINAL_PANEL_TSV = wp.DEFAULT_FINAL_PANEL_TSV
DEFAULT_WETLAB_POLISH_TSV = str(
    REPO_ROOT / "glyco_binders/results/wave10_wetlab_polish/wetlab_polish_summary.tsv"
)
DEFAULT_FULL_BARE_CIF = b1.DEFAULT_FULL_BARE_CIF
DEFAULT_FULL_BARE_JSON = b1.DEFAULT_FULL_BARE_JSON
DEFAULT_GAL3C_MSA_JSON = b1.DEFAULT_GAL3C_MSA_JSON
DEFAULT_JAX_CACHE = b1.DEFAULT_JAX_CACHE

SUBPHASE_P1_BUCKETS: tuple[int, ...] = (256, 512)
SUBPHASE_P2_BUCKETS: tuple[int, ...] = (1280, 1536)

NEUTRAL_C_TAGS: tuple[tuple[str, str], ...] = (
    ("C_H6", "HHHHHH"),
    ("C_GSGH6", "GSGHHHHHH"),
)

PART1_CHAMPION_IDS: tuple[str, ...] = (
    "WT_LECTIN-Gal3C-WT__099_R1__DEg4v1",
    "WT_LECTIN-Gal3C-DEg08c08__099_R1__DEg4v1",
    "WT_LECTIN-Gal3C-WT__052_R2__DSASSS",
)

PART2_PARENT_SPECS: tuple[tuple[str, str], ...] = (
    # (source_key, design_id)
    ("final_panel", "WT_LECTIN-Gal3C-WT__099_R2__DEg4v1"),
    ("final_panel", "WT_LECTIN-Gal3C-WT__099_R2__DEg3v6"),
    ("wetlab_polish", "WT_LECTIN-Gal3C-WT__099_R1__DEg4v1"),
    ("wetlab_polish", "WT_LECTIN-Gal3C-DEg08c08__099_R1__DEg4v1"),
    ("final_panel", "WT_LECTIN-Gal3C-DEg08c03__052_R2__DSASSS"),
    ("wetlab_polish", "WT_LECTIN-Gal3C-WT__052_R2__DSASSS"),
)

PART2_CTL_SPECS: tuple[tuple[str, str], ...] = (
    ("WT_LECTIN-Gal3C-7A__099_R5__GSASNG_ctl_double_null", "ctl_099_double_null_C_H6"),
    ("WT_LECTIN-Gal3C-7A__052_R5__DSASSS_ctl_double_null", "ctl_052_double_null_C_H6"),
)


def _as_float(val: Any, default: float = 0.0) -> float:
    return rec._as_float(val, default)


def _as_int(val: Any, default: int = 0) -> int:
    return rec._as_int(val, default)


def _write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


# ---------------- Dynamic Loading & Neutral C-Term His6 Assembly ----------------
def build_neutral_his6_construct(
    base_row: Mapping[str, Any],
    *,
    tag_name: str,
    tag_seq: str,
    short_tag_override: str | None = None,
) -> dict[str, Any]:
    """Attach neutral C-term `His6` tag (`HHHHHH` or `GSGHHHHHH`) to a champion or matched `7A` control."""
    is_ctl = _as_int(base_row.get("is_ctl"), 0)
    ctrl_type = str(base_row.get("control_type") or "").strip()
    is_7a = _as_int(base_row.get("is_gal3c_7a_ctl"), 0)
    base_did = str(base_row["design_id"]).strip()
    base_short = str(base_row.get("short_tag") or base_did).strip()
    did = f"{base_did}_{tag_name}"
    short_tag = short_tag_override or f"{base_short}_{tag_name}"

    if not is_ctl and not is_7a:
        item = wp.build_tagged_construct(
            base_row, design_id=did, short_tag=short_tag, tag_pos="C", tag_seq=tag_seq
        )
        item["panel_part"] = "part2_neutral_his6"
        item["tag_name"] = tag_name
        item["tag_len"] = len(tag_seq)
        return item

    # Matched 7A double-null control with C-term HHHHHH
    tseq = str(tag_seq).strip().upper()
    bseq = str(base_row["sequence"]).strip().upper()
    full_seq = bseq + tseq
    m2_s, m2_e = int(base_row["m2_start"]), int(base_row["m2_end"])
    lnk_s, lnk_e = int(base_row["linker_start"]), int(base_row["linker_end"])
    m1_s, m1_e = int(base_row["m1_start"]), int(base_row["m1_end"])
    tag_s, tag_e = len(bseq) + 1, len(full_seq)

    hyg = defus.verify_dual_evolved_hygiene(
        full_seq,
        m2_start=m2_s,
        m2_end=m2_e,
        linker_start=lnk_s,
        linker_end=lnk_e,
        m1_start=m1_s,
        m1_end=m1_e,
        is_gal3c_7a_ctl=bool(is_7a),
        label=did,
    )
    if hyg["pro_cnt"] != 9 or tseq.count("P") != 0:
        raise ValueError(f"{did}: extra Proline detected in tagged control (pro_cnt={hyg['pro_cnt']})")
    tok = fp.compute_full994_token_budget(len(full_seq))
    if int(tok["full994_n624_tokens"]) > fp.FULL994_MAX_TOKENS:
        raise ValueError(f"{did}: full994_n624 token budget exceeded ({tok})")

    return {
        "design_id": did,
        "short_tag": short_tag,
        "panel_part": "part2_neutral_his6",
        "base_design_id": base_did,
        "parent_backbone_id": str(base_row["parent_backbone_id"]),
        "parent_wt_id": str(base_row["parent_wt_id"]),
        "sequence_track": "wt_lectin_fusion_ctl",
        "ladder_rung": str(base_row["ladder_rung"]),
        "m1_variant": str(base_row["m1_variant"]),
        "m2_variant": str(base_row["m2_variant"]),
        "linker_id": str(base_row["linker_id"]),
        "linker_seq": str(base_row["linker_seq"]),
        "linker_len": int(base_row["linker_len"]),
        "topology": str(base_row.get("topology") or "M2-Linker-M1"),
        "best_fusion_term": str(base_row.get("best_fusion_term") or "C"),
        "tag_pos": "C",
        "tag_name": tag_name,
        "tag_seq": tseq,
        "tag_len": len(tseq),
        "tag_start": tag_s,
        "tag_end": tag_e,
        "sequence": full_seq,
        "m2_seq": full_seq[m2_s - 1 : m2_e],
        "m1_seq": full_seq[m1_s - 1 : m1_e],
        "m2_start": m2_s,
        "m2_end": m2_e,
        "linker_start": lnk_s,
        "linker_end": lnk_e,
        "m1_start": m1_s,
        "m1_end": m1_e,
        "binder_len": len(full_seq),
        "is_ctl": is_ctl,
        "control_type": ctrl_type,
        "is_gal3c_7a_ctl": is_7a,
        **hyg,
        **tok,
    }


def load_freeze_val_panels(
    *,
    final_panel_tsv: Path,
    wetlab_polish_tsv: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Dynamically load Part 1 (`3` untagged Part B champions with s1 metrics) & Part 2 (`14` neutral C-His6 constructs)."""
    fp_rows = gb.read_tsv(Path(final_panel_tsv))
    wp_rows = gb.read_tsv(Path(wetlab_polish_tsv))
    fp_by_id = {str(r.get("design_id") or "").strip(): r for r in fp_rows}
    wp_by_id = {str(r.get("design_id") or "").strip(): r for r in wp_rows}
    src_map = {"final_panel": fp_by_id, "wetlab_polish": wp_by_id}

    # ---- Part 1: 3 untagged Part B champions (carry over s1 intact full994 + apo/hd metrics) ----
    part1: list[dict[str, Any]] = []
    for did in PART1_CHAMPION_IDS:
        r = wp_by_id.get(did)
        if r is None:
            raise KeyError(f"Missing Part 1 champion {did!r} in {wetlab_polish_tsv}")
        seq = str(r["sequence"]).strip().upper()
        m2_s, m2_e = int(r["m2_start"]), int(r["m2_end"])
        lnk_s, lnk_e = int(r["linker_start"]), int(r["linker_end"])
        m1_s, m1_e = int(r["m1_start"]), int(r["m1_end"])
        hyg = defus.verify_dual_evolved_hygiene(
            seq,
            m2_start=m2_s,
            m2_end=m2_e,
            linker_start=lnk_s,
            linker_end=lnk_e,
            m1_start=m1_s,
            m1_end=m1_e,
            is_gal3c_7a_ctl=False,
            label=did,
        )
        tok = fp.compute_full994_token_budget(len(seq))
        part1.append(
            {
                "design_id": did,
                "short_tag": str(r.get("short_tag") or did),
                "parent_backbone_id": str(r["parent_backbone_id"]),
                "parent_wt_id": str(r["parent_wt_id"]),
                "sequence_track": "wt_lectin_fusion",
                "ladder_rung": str(r["ladder_rung"]),
                "m1_variant": str(r["m1_variant"]),
                "m2_variant": str(r["m2_variant"]),
                "linker_id": str(r["linker_id"]),
                "linker_seq": str(r["linker_seq"]),
                "linker_len": int(r["linker_len"]),
                "topology": str(r.get("topology") or "M2-Linker-M1"),
                "best_fusion_term": str(r.get("best_fusion_term") or "C"),
                "sequence": seq,
                "binder_len": len(seq),
                "m2_start": m2_s,
                "m2_end": m2_e,
                "linker_start": lnk_s,
                "linker_end": lnk_e,
                "m1_start": m1_s,
                "m1_end": m1_e,
                "is_ctl": 0,
                "control_type": "",
                "is_gal3c_7a_ctl": 0,
                **hyg,
                **tok,
                # Seed-1 metrics loaded dynamically from wetlab_polish_summary.tsv
                "apo_intra_domain_contacts": _as_int(r.get("apo_intra_domain_contacts"), 0),
                "apo_noncollapse_ok": _as_int(r.get("apo_noncollapse_ok"), 0),
                "apo_pLDDT": _as_float(r.get("apo_pLDDT"), 0.0),
                "apo_m1_pLDDT": _as_float(r.get("apo_m1_pLDDT"), 0.0),
                "apo_m2_pLDDT": _as_float(r.get("apo_m2_pLDDT"), 0.0),
                "homodimer_ipTM": _as_float(r.get("homodimer_ipTM"), 0.0),
                "full994_m2_s4": _as_int(r.get("full994_m2_s4"), 0),
                "full994_m2_s5c": _as_int(r.get("full994_m2_s5c"), 0),
                "full994_m2_ctld": _as_int(r.get("full994_m2_ctld"), 0),
                "full994_m1_n624": _as_int(r.get("full994_m1_n624"), 0),
                "full994_clash_22A": _as_int(r.get("full994_clash_22A"), 0),
                "full994_ctld_hinge_rmsd": _as_float(r.get("full994_ctld_hinge_rmsd"), 0.0),
                "full994_n624_prot_ipTM": _as_float(r.get("full994_n624_prot_ipTM"), 0.0),
                "full994_n624_glyco_ipTM": _as_float(r.get("full994_n624_glyco_ipTM"), 0.0),
                "full994_n624_overall_ipTM": _as_float(r.get("full994_n624_overall_ipTM"), 0.0),
                "full994_bare_overall_ipTM": _as_float(r.get("full994_bare_overall_ipTM"), 0.0),
                "full994_bare_prot_ipTM": _as_float(r.get("full994_bare_prot_ipTM"), 0.0),
                "full994_and_gate_delta": _as_float(r.get("full994_and_gate_delta"), 0.0),
                "full994_n624_cif_s1": str(r.get("full994_n624_cif") or ""),
                "full994_bare_cif_s1": str(r.get("full994_bare_cif") or ""),
            }
        )

    # ---- Part 2: 6 champions x {C_H6, C_GSGH6} + 2 matched C_H6 double-null controls ----
    part2: list[dict[str, Any]] = []
    for src_key, base_did in PART2_PARENT_SPECS:
        base_row = src_map[src_key].get(base_did)
        if base_row is None:
            raise KeyError(f"Missing Part 2 parent {base_did!r} in {src_key}")
        for tag_name, tag_seq in NEUTRAL_C_TAGS:
            part2.append(build_neutral_his6_construct(base_row, tag_name=tag_name, tag_seq=tag_seq))

    for ctl_did, ctl_short in PART2_CTL_SPECS:
        ctl_row = fp_by_id.get(ctl_did)
        if ctl_row is None:
            raise KeyError(f"Missing Part 2 control {ctl_did!r} in {final_panel_tsv}")
        part2.append(
            build_neutral_his6_construct(
                ctl_row, tag_name="C_H6", tag_seq="HHHHHH", short_tag_override=ctl_short
            )
        )

    return part1, part2


# ---------------- Scoring & Selection Helpers ----------------
def compute_apo_tag_to_m2_contacts(
    cif_path: Path,
    *,
    tag_range: tuple[int, int],
    m2_range: tuple[int, int],
    chain_id: str = "B",
    cutoff: float = 4.5,
) -> int:
    """Count heavy-atom contacts (`<= 4.5 A`) specifically between the C-term `His6` tag and the M2 domain."""
    if tag_range[0] <= 0 or tag_range[1] < tag_range[0]:
        return 0
    atoms = w10.parse_struct_heavy_atoms(Path(cif_path))
    b_atoms = [a for a in atoms if str(a["chain"]) == chain_id and str(a.get("group") or "ATOM") == "ATOM"]
    tag_xyz = np.asarray(
        [a["xyz"] for a in b_atoms if tag_range[0] <= int(a["resnum"]) <= tag_range[1]], dtype=np.float64
    )
    m2_xyz = np.asarray(
        [a["xyz"] for a in b_atoms if m2_range[0] <= int(a["resnum"]) <= m2_range[1]], dtype=np.float64
    )
    if len(tag_xyz) == 0 or len(m2_xyz) == 0:
        return 0
    dm = np.linalg.norm(tag_xyz[:, None, :] - m2_xyz[None, :, :], axis=-1)
    return int(np.sum(dm <= float(cutoff)))


def evaluate_his6_holo_ok(row: Mapping[str, Any]) -> int:
    """Gate Part 2 tagged construct on holo intact `full994` geometry, AND-gate delta, homodimer, & hygiene."""
    if _as_int(row.get("is_ctl")) == 1 or str(row.get("control_type") or "").strip():
        return 0
    h6_view = {
        "cys_cnt": row.get("cys_cnt"),
        "sequon_cnt": row.get("sequon_cnt"),
        "pro_cnt": row.get("pro_cnt"),
        "m2_pro_cnt": row.get("m2_pro_cnt"),
        "linker_pro_cnt": row.get("linker_pro_cnt"),
        "his6_full994_clash_22A": row.get("full994_clash_22A"),
        "his6_full994_m2_s4": row.get("full994_m2_s4"),
        "his6_full994_m2_s5c": row.get("full994_m2_s5c"),
        "his6_full994_m2_ctld": row.get("full994_m2_ctld"),
        "his6_full994_m1_n624": row.get("full994_m1_n624"),
    }
    if fpanel.evaluate_his6_ok(h6_view, require_apo=False) != 1:
        return 0
    return int(
        _as_float(row.get("full994_n624_glyco_ipTM")) >= 0.30
        and _as_float(row.get("full994_n624_overall_ipTM")) >= 0.35
        and _as_float(row.get("full994_and_gate_delta"), -9.0) >= 0.10
        and _as_float(row.get("homodimer_ipTM"), 1.0) < 0.25
    )


def select_best_tag_per_champion(part2_rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """For each of the `6` parent champions, pick the better tag (`C_H6` vs `C_GSGH6`), plus both tagged controls."""
    by_parent: dict[str, list[Mapping[str, Any]]] = {}
    ctls: list[str] = []
    for r in part2_rows:
        if _as_int(r.get("is_ctl")) == 1:
            ctls.append(str(r["design_id"]))
        else:
            by_parent.setdefault(str(r["base_design_id"]), []).append(r)

    def _tag_rank(r: Mapping[str, Any]) -> tuple[Any, ...]:
        return (
            -_as_int(r.get("apo_3seed_pass_count"), 0),
            _as_float(r.get("apo_intra_median"), 999.0),
            _as_float(r.get("apo_tag_contacts_c45"), 999.0),
            _as_int(r.get("tag_len"), 99),
            str(r.get("design_id") or ""),
        )

    picked: list[str] = []
    for _, base_did in PART2_PARENT_SPECS:
        variants = by_parent.get(base_did, [])
        if variants:
            best = min(variants, key=_tag_rank)
            picked.append(str(best["design_id"]))
    for cid in ctls:
        if cid not in picked:
            picked.append(cid)
    return picked


def select_tier3_n523_his6_champions(
    part2_rows: Sequence[Mapping[str, Any]],
    *,
    max_cands: int = 2,
) -> list[str]:
    """Select top `<= 2` `his6_holo_ok == 1` champions for `full994_n523_only`, guaranteeing best `099` + `052`."""
    ok_rows = [
        r for r in part2_rows
        if _as_int(r.get("is_ctl")) == 0 and _as_int(r.get("his6_holo_ok")) == 1
    ]

    def _rank(r: Mapping[str, Any]) -> tuple[Any, ...]:
        return (
            -_as_int(r.get("his6_full_pass"), 0),
            -_as_int(r.get("apo_3seed_pass_count"), 0),
            -_as_float(r.get("full994_and_gate_delta"), -9.0),
            -_as_float(r.get("full994_n624_overall_ipTM"), 0.0),
            _as_float(r.get("apo_intra_median"), 999.0),
            str(r.get("design_id") or ""),
        )

    ordered = sorted(ok_rows, key=_rank)
    picked: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    for bb_tag in ("v3b_s4s5_099", "v3b_s4s5_052"):
        best_bb = next((r for r in ordered if str(r.get("parent_backbone_id") or "") == bb_tag), None)
        if best_bb is not None and str(best_bb["design_id"]) not in seen and len(picked) < int(max_cands):
            picked.append(best_bb)
            seen.add(str(best_bb["design_id"]))
    for r in ordered:
        if len(picked) >= int(max_cands):
            break
        did = str(r["design_id"])
        if did not in seen:
            picked.append(r)
            seen.add(did)
    picked.sort(key=_rank)
    return [str(r["design_id"]) for r in picked]


# ---------------- CLI Stages ----------------
def cmd_dry_check(args: argparse.Namespace) -> int:
    """CPU-only verification of Part 1 (3 champions) + Part 2 (14 neutral C-His6 constructs), hygiene, & <=1536 budgets."""
    print("=== Wave 10 G01 Freeze-Validation Dry-Run Check ===")
    part1, part2 = load_freeze_val_panels(
        final_panel_tsv=Path(args.final_panel_tsv),
        wetlab_polish_tsv=Path(args.wetlab_polish_tsv),
    )
    p2_cands = [c for c in part2 if int(c["is_ctl"]) == 0]
    p2_ctls = [c for c in part2 if int(c["is_ctl"]) == 1]
    assert len(part1) == 3, f"Expected 3 Part 1 champions, got {len(part1)}"
    assert len(part2) == 14 and len(p2_cands) == 12 and len(p2_ctls) == 2, (
        f"Expected 12 Part 2 cands + 2 ctls = 14, got {len(p2_cands)} + {len(p2_ctls)}"
    )
    max_n624 = max(int(c["full994_n624_tokens"]) for c in part1 + part2)
    max_dual = max(int(c["full994_dual_tokens"]) for c in part1 + part2)
    assert max_n624 <= fp.FULL994_MAX_TOKENS and max_dual <= fp.FULL994_MAX_TOKENS

    print(f"  [Part 1] {len(part1)} Part B champions (merging s1 + fresh s2,s3):")
    for c in part1:
        print(
            f"    - {c['short_tag']:22s} | s1 n624_ov={c['full994_n624_overall_ipTM']:.3f} "
            f"bare_ov={c['full994_bare_overall_ipTM']:.3f} delta={c['full994_and_gate_delta']:+.3f} "
            f"apo={c['apo_intra_domain_contacts']}"
        )
    print(
        f"  [Part 2] {len(part2)} neutral C-term His6 constructs ({len(p2_cands)} cands + {len(p2_ctls)} ctls) | "
        f"max full994_n624={max_n624} <= 1536, max full994_dual={max_dual} <= 1536"
    )
    for c in part2:
        print(
            f"    - {c['short_tag']:28s} | {c['design_id']} | len={c['binder_len']} "
            f"| tag={c['tag_seq']:9s} | n624={c['full994_n624_tokens']} | ctl={c['control_type'] or 'cand'}"
        )
    print("DRY CHECK PASSED")
    return 0


def cmd_stage_freeze_val_gpu(args: argparse.Namespace) -> int:
    """Single-live-runner GPU execution: P1 (256,512) -> teardown -> P2 (1280,1536) Tiers 1/2/3 -> teardown."""
    run = Path(args.run)
    cache_dir = run / "af3_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    part1, part2 = load_freeze_val_panels(
        final_panel_tsv=Path(args.final_panel_tsv),
        wetlab_polish_tsv=Path(args.wetlab_polish_tsv),
    )
    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    fb_seq, fb_msa = fp._load_full_bare_target(Path(args.full_bare_json))
    gal3c_payload = json.loads(Path(args.gal3c_msa_json).read_text(encoding="utf-8"))

    # Precompute & assert chimeric MSAs (`pairedMsa == ""` & `templates == []` ALWAYS!)
    msa_by_id: dict[str, tuple[str, str, list[Any]]] = {}
    for c in part1 + part2:
        did = str(c["design_id"])
        b_msa = defus.build_dual_evolved_chimeric_msa(
            gal3c_payload,
            full_fusion_seq=c["sequence"],
            m1_start_1based=int(c["m1_start"]),
            m1_end_1based=int(c["m1_end"]),
            is_gal3c_7a_ctl=bool(int(c["is_gal3c_7a_ctl"])),
        )
        assert b_msa[1] == "" and b_msa[2] == [], f"pairedMsa/templates leaked for {did}"
        msa_by_id[did] = b_msa

    # ---------------- Sub-phase P1: 3-seed apo + homodimer on all 14 Part 2 constructs (buckets 256, 512) ----------------
    p2_by_id: dict[str, dict[str, Any]] = {}
    runner_p1 = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=SUBPHASE_P1_BUCKETS,
    )
    try:
        for c in part2:
            did = str(c["design_id"])
            seq = str(c["sequence"])
            b_msa = msa_by_id[did]
            m2_rng = (int(c["m2_start"]), int(c["m2_end"]))
            m1_rng = (int(c["m1_start"]), int(c["m1_end"]))
            tag_rng = (int(c["tag_start"]), int(c["tag_end"]))

            apo_intras: list[int] = []
            tag_m2_cs: list[int] = []
            apo_plddts: list[float] = []
            apo_m1_plddts: list[float] = []
            apo_m2_plddts: list[float] = []
            cp_apo_s1: Path | None = None

            for s_idx in (1, 2, 3):
                jn_apo = f"{did}_apo_s{s_idx}".lower()
                pl_apo = b1.build_batch1_af3_json(
                    name=jn_apo,
                    target_seq=None,
                    target_msa_fields=None,
                    binder_seq=seq,
                    binder_msa_fields=b_msa,
                    seed=s_idx,
                )
                cp_apo, _, cf_apo = rec._run_or_load_af3(runner_p1, cache_dir / "apo", jn_apo, pl_apo)
                if s_idx == 1:
                    cp_apo_s1 = cp_apo
                apo_m = cs.compute_apo_intra_domain_contacts(cp_apo, m2_range=m2_rng, m1_range=m1_rng)
                apo_intras.append(int(apo_m["apo_intra_domain_contacts"]))
                tag_m2_cs.append(
                    compute_apo_tag_to_m2_contacts(cp_apo, tag_range=tag_rng, m2_range=m2_rng)
                )
                apo_m1_plddts.append(b1.compute_span_plddt(cf_apo, cp_apo, chain_id="B", res_range=m1_rng))
                apo_m2_plddts.append(b1.compute_span_plddt(cf_apo, cp_apo, chain_id="B", res_range=m2_rng))
                apo_plddts.append(round(100.0 * float(hall_score.compute_plddt(cf_apo, chain_id="B")), 2))

            jn_hd = f"{did}_homodimer_s1".lower()
            pl_hd = b1.build_batch1_af3_json(
                name=jn_hd,
                target_seq=None,
                target_msa_fields=None,
                binder_seq=seq,
                binder_msa_fields=b_msa,
                homodimer=True,
                seed=1,
            )
            _, sm_hd, _ = rec._run_or_load_af3(runner_p1, cache_dir / "homodimer", jn_hd, pl_hd)
            hd_iptm = round(float(sm_hd.get("iptm") or 0.0), 4)

            apo_pass_cnt = int(sum(1 for x in apo_intras if x <= 10))
            apo_med = round(float(np.median(apo_intras)), 2)
            tag_m2_med = round(float(np.median(tag_m2_cs)), 2)

            row: dict[str, Any] = {
                **w10.make_lineage_fields(
                    module_role="FUSION_G01_FREEZE_HIS6",
                    parent_backbone_id=str(c["parent_backbone_id"]),
                    sequence_track=str(c["sequence_track"]),
                    parent_wt_id=str(c["parent_wt_id"]),
                    ladder_rung=str(c["ladder_rung"]),
                    mutation_set=f"{c['m1_variant']}+{c['linker_seq']}+{c['tag_name']}",
                    linker_id=str(c["linker_id"]),
                    oracle_seed="1",
                    seq=seq,
                ),
                **{
                    k: c[k]
                    for k in (
                        "design_id", "short_tag", "panel_part", "base_design_id",
                        "m1_variant", "m2_variant", "linker_seq", "linker_len",
                        "topology", "best_fusion_term", "tag_pos", "tag_name", "tag_seq", "tag_len",
                        "tag_start", "tag_end", "binder_len", "m2_start", "m2_end",
                        "linker_start", "linker_end", "m1_start", "m1_end",
                        "is_ctl", "control_type", "is_gal3c_7a_ctl",
                        "m2_pro_cnt", "linker_pro_cnt", "canonical_7_pocket_ok",
                        "full994_n624_tokens", "full994_dual_tokens",
                    )
                },
                "sequence": seq,
                "active_arm": b1.ARM_V3B,
                "n_apo_seeds": 3,
                "apo_intra_domain_contacts": int(round(apo_med)),
                "apo_noncollapse_ok": int(apo_pass_cnt >= 2),
                "apo_3seed_pass_count": apo_pass_cnt,
                "apo_intra_median": apo_med,
                "apo_intra_min": int(min(apo_intras)),
                "apo_intra_mean": round(float(np.mean(apo_intras)), 2),
                "apo_s1_intra": int(apo_intras[0]),
                "apo_s2_intra": int(apo_intras[1]),
                "apo_s3_intra": int(apo_intras[2]),
                "apo_tag_contacts_c45": tag_m2_med,
                "apo_tag_contacts_min": int(min(tag_m2_cs)),
                "apo_pLDDT": round(float(np.mean(apo_plddts)), 2),
                "apo_m1_pLDDT": round(float(np.mean(apo_m1_plddts)), 2),
                "apo_m2_pLDDT": round(float(np.mean(apo_m2_plddts)), 2),
                "homodimer_ipTM": hd_iptm,
                "apo_cif": str(cp_apo_s1 or ""),
                # Tier 2 / Tier 3 placeholders
                "holo_evaluated": 0,
                "full994_m2_s4": "",
                "full994_m2_s5c": "",
                "full994_m2_ctld": "",
                "full994_m1_n624": "",
                "full994_clash_22A": "",
                "full994_ctld_hinge_rmsd": "",
                "full994_n624_prot_ipTM": "",
                "full994_n624_glyco_ipTM": "",
                "full994_n624_overall_ipTM": "",
                "full994_bare_overall_ipTM": "",
                "full994_bare_prot_ipTM": "",
                "full994_and_gate_delta": "",
                # Argon linked_fusion mirror columns
                "m2_sushi4_c45": "",
                "m2_sushi5c_c45": "",
                "m2_s4s5_c45": "",
                "m2_ctld_c45": "",
                "m1_n624_gly_c45": "",
                "fusion_n523_gly_c45": "",
                "dual_engagement_ok": 0,
                "his6_holo_ok": 0,
                "his6_full_pass": 0,
                "full994_pass": 0,
                # Tier 3 n523_only placeholders
                "n523_only_evaluated": 0,
                "n523_only_m2_s4": "",
                "n523_only_m2_s5c": "",
                "n523_only_m2_ctld": "",
                "n523_only_m1_n523": "",
                "n523_only_overall_ipTM": "",
                "n624_minus_n523_only_delta": "",
                "full994_n624_cif": "",
                "full994_bare_cif": "",
                "full994_n523_only_cif": "",
            }
            p2_by_id[did] = row
            LOG.info(
                "[P1 %s] apo_pass=%d/3 med=%.1f min=%d intra=%s tag_m2_med=%.1f pLDDT=%.1f hd=%.3f",
                c["short_tag"], apo_pass_cnt, apo_med, row["apo_intra_min"], apo_intras,
                tag_m2_med, row["apo_pLDDT"], hd_iptm,
            )
    finally:
        m1a._release_af3_runner(runner_p1)
        del runner_p1
        gc.collect()

    # ---------------- Sub-phase P2: Tiers 1, 2, 3 (buckets 1280, 1536) ----------------
    p2_ordered = [p2_by_id[str(c["design_id"])] for c in part2]
    tier2_ids = select_best_tag_per_champion(p2_ordered)
    LOG.info("Tier 2 selected best neutral His6 per champion + 2 controls (%d): %s", len(tier2_ids), tier2_ids)

    part1_rows: list[dict[str, Any]] = []
    runner_p2 = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=SUBPHASE_P2_BUCKETS,
    )
    try:
        # ---- Tier 1: Part 1 3-Seed Confirmation (s2, s3 merged with s1 from wetlab_polish_summary.tsv) ----
        for c in part1:
            did = str(c["design_id"])
            seq = str(c["sequence"])
            b_msa = msa_by_id[did]
            m2_rng = (int(c["m2_start"]), int(c["m2_end"]))
            m1_rng = (int(c["m1_start"]), int(c["m1_end"]))

            s1_geo = {
                "m2_sushi4_c45": int(c["full994_m2_s4"]),
                "m2_sushi5c_c45": int(c["full994_m2_s5c"]),
                "m2_ctld_c45": int(c["full994_m2_ctld"]),
                "m1_n624_gly_c45": int(c["full994_m1_n624"]),
                "full994_clash_22A": int(c["full994_clash_22A"]),
            }
            n624_ovs = [float(c["full994_n624_overall_ipTM"])]
            bare_ovs = [float(c["full994_bare_overall_ipTM"])]
            seed_pass_flags = [fpanel.evaluate_full994_seed_dual_geom_ok(s1_geo)]
            extra_seed_cols: dict[str, Any] = {}

            for s_idx in (2, 3):
                jn_fn = f"{did}_full994_n624_s{s_idx}".lower()
                pl_fn = b1.build_batch1_af3_json(
                    name=jn_fn,
                    target_seq=fb_seq,
                    target_msa_fields=fb_msa,
                    binder_seq=seq,
                    binder_msa_fields=b_msa,
                    glycan_anchors_1based=(fp.FULL994_N624_POS,),
                    seed=s_idx,
                )
                cp_fn, sm_fn, _ = rec._run_or_load_af3(runner_p2, cache_dir / "part1_full994_n624", jn_fn, pl_fn)
                ip_fn = b1.extract_decomposed_fusion_iptms(sm_fn, glycan_mode="n624")
                geo_fn = fp.score_full994_holo_geometry(
                    cp_fn, full_bare_atoms, m1_range=m1_rng, m2_range=m2_rng, glycan_mode="n624"
                )

                jn_fb = f"{did}_full994_bare_s{s_idx}".lower()
                pl_fb = b1.build_batch1_af3_json(
                    name=jn_fb,
                    target_seq=fb_seq,
                    target_msa_fields=fb_msa,
                    binder_seq=seq,
                    binder_msa_fields=b_msa,
                    glycan_anchors_1based=(),
                    seed=s_idx,
                )
                cp_fb, sm_fb, _ = rec._run_or_load_af3(runner_p2, cache_dir / "part1_full994_bare", jn_fb, pl_fb)
                ip_fb = b1.extract_decomposed_fusion_iptms(sm_fb, glycan_mode="bare")

                n624_ovs.append(float(ip_fn["overall_ipTM"]))
                bare_ovs.append(float(ip_fb["overall_ipTM"]))
                s_ok = fpanel.evaluate_full994_seed_dual_geom_ok(geo_fn)
                seed_pass_flags.append(s_ok)
                extra_seed_cols.update(
                    {
                        f"s{s_idx}_m2_s4": int(geo_fn["m2_sushi4_c45"]),
                        f"s{s_idx}_m2_s5c": int(geo_fn["m2_sushi5c_c45"]),
                        f"s{s_idx}_m2_ctld": int(geo_fn["m2_ctld_c45"]),
                        f"s{s_idx}_m1_n624": int(geo_fn["m1_n624_gly_c45"]),
                        f"s{s_idx}_clash_22A": int(geo_fn["full994_clash_22A"]),
                        f"s{s_idx}_n624_overall_ipTM": float(ip_fn["overall_ipTM"]),
                        f"s{s_idx}_bare_overall_ipTM": float(ip_fb["overall_ipTM"]),
                        f"s{s_idx}_geom_ok": s_ok,
                        f"full994_n624_cif_s{s_idx}": str(cp_fn),
                        f"full994_bare_cif_s{s_idx}": str(cp_fb),
                    }
                )

            p1_row: dict[str, Any] = {
                **w10.make_lineage_fields(
                    module_role="FUSION_G01_FREEZE_3SEED",
                    parent_backbone_id=str(c["parent_backbone_id"]),
                    sequence_track="wt_lectin_fusion",
                    parent_wt_id=str(c["parent_wt_id"]),
                    ladder_rung=str(c["ladder_rung"]),
                    mutation_set=f"{c['m1_variant']}+{c['linker_seq']}",
                    linker_id=str(c["linker_id"]),
                    oracle_seed="1,2,3",
                    seq=seq,
                ),
                **{
                    k: c[k]
                    for k in (
                        "design_id", "short_tag", "m1_variant", "m2_variant",
                        "linker_seq", "linker_len", "topology", "best_fusion_term",
                        "binder_len", "m2_start", "m2_end", "linker_start", "linker_end",
                        "m1_start", "m1_end", "is_ctl", "control_type", "is_gal3c_7a_ctl",
                        "m2_pro_cnt", "linker_pro_cnt", "canonical_7_pocket_ok",
                        "full994_n624_tokens", "full994_dual_tokens",
                        "apo_intra_domain_contacts", "apo_noncollapse_ok",
                        "apo_pLDDT", "apo_m1_pLDDT", "apo_m2_pLDDT", "homodimer_ipTM",
                        "full994_m2_s4", "full994_m2_s5c", "full994_m2_ctld",
                        "full994_m1_n624", "full994_clash_22A", "full994_ctld_hinge_rmsd",
                        "full994_n624_prot_ipTM", "full994_n624_glyco_ipTM",
                        "full994_n624_overall_ipTM", "full994_bare_overall_ipTM",
                        "full994_bare_prot_ipTM", "full994_and_gate_delta",
                        "full994_n624_cif_s1", "full994_bare_cif_s1",
                    )
                },
                "sequence": seq,
                "active_arm": b1.ARM_V3B,
                # Argon linked_fusion mirror cols from seed-1 intact full994
                "m2_sushi4_c45": int(c["full994_m2_s4"]),
                "m2_sushi5c_c45": int(c["full994_m2_s5c"]),
                "m2_s4s5_c45": int(c["full994_m2_s4"]) + int(c["full994_m2_s5c"]),
                "m2_ctld_c45": int(c["full994_m2_ctld"]),
                "m1_n624_gly_c45": int(c["full994_m1_n624"]),
                "fusion_n523_gly_c45": "",
                # 3-seed confirmation stats
                "n_full994_seeds": 3,
                "full994_3seed_pass_count": int(sum(seed_pass_flags)),
                "full994_n624_overall_3seed_mean": round(float(np.mean(n624_ovs)), 4),
                "full994_n624_overall_3seed_min": round(float(min(n624_ovs)), 4),
                "full994_bare_overall_3seed_mean": round(float(np.mean(bare_ovs)), 4),
                "full994_and_gate_delta_3seed_mean": round(
                    float(np.mean([a - b for a, b in zip(n624_ovs, bare_ovs)])), 4
                ),
                **extra_seed_cols,
            }
            p1_pass = fpanel.evaluate_final_full994_pass(p1_row)
            p1_row["full994_pass"] = p1_pass
            p1_row["dual_engagement_ok"] = p1_pass
            part1_rows.append(p1_row)
            LOG.info(
                "[P2-T1 3seed %s] pass=%d 3seed=%d/3 n624_mean=%.3f(min=%.3f) bare_mean=%.3f delta_mean=%.3f",
                p1_row["short_tag"], p1_pass, p1_row["full994_3seed_pass_count"],
                p1_row["full994_n624_overall_3seed_mean"], p1_row["full994_n624_overall_3seed_min"],
                p1_row["full994_bare_overall_3seed_mean"], p1_row["full994_and_gate_delta_3seed_mean"],
            )

        # ---- Tier 2: Best Neutral His6 Tag per Champion (6) + 2 Tagged Double-Null Controls ----
        for did in tier2_ids:
            row = p2_by_id[did]
            seq = str(row["sequence"])
            b_msa = msa_by_id[did]
            m2_rng = (int(row["m2_start"]), int(row["m2_end"]))
            m1_rng = (int(row["m1_start"]), int(row["m1_end"]))

            jn_fn = f"{did}_full994_n624_s1".lower()
            pl_fn = b1.build_batch1_af3_json(
                name=jn_fn,
                target_seq=fb_seq,
                target_msa_fields=fb_msa,
                binder_seq=seq,
                binder_msa_fields=b_msa,
                glycan_anchors_1based=(fp.FULL994_N624_POS,),
                seed=1,
            )
            cp_fn, sm_fn, _ = rec._run_or_load_af3(runner_p2, cache_dir / "his6_full994_n624", jn_fn, pl_fn)
            ip_fn = b1.extract_decomposed_fusion_iptms(sm_fn, glycan_mode="n624")
            geo_fn = fp.score_full994_holo_geometry(
                cp_fn, full_bare_atoms, m1_range=m1_rng, m2_range=m2_rng, glycan_mode="n624"
            )

            jn_fb = f"{did}_full994_bare_s1".lower()
            pl_fb = b1.build_batch1_af3_json(
                name=jn_fb,
                target_seq=fb_seq,
                target_msa_fields=fb_msa,
                binder_seq=seq,
                binder_msa_fields=b_msa,
                glycan_anchors_1based=(),
                seed=1,
            )
            cp_fb, sm_fb, _ = rec._run_or_load_af3(runner_p2, cache_dir / "his6_full994_bare", jn_fb, pl_fb)
            ip_fb = b1.extract_decomposed_fusion_iptms(sm_fb, glycan_mode="bare")

            and_delta = round(float(ip_fn["overall_ipTM"]) - float(ip_fb["overall_ipTM"]), 4)
            s1_geom_ok = fpanel.evaluate_full994_seed_dual_geom_ok(geo_fn)

            row.update(
                {
                    "holo_evaluated": 1,
                    "full994_m2_s4": int(geo_fn["m2_sushi4_c45"]),
                    "full994_m2_s5c": int(geo_fn["m2_sushi5c_c45"]),
                    "full994_m2_ctld": int(geo_fn["m2_ctld_c45"]),
                    "full994_m1_n624": int(geo_fn["m1_n624_gly_c45"]),
                    "full994_clash_22A": int(geo_fn["full994_clash_22A"]),
                    "full994_ctld_hinge_rmsd": float(geo_fn["ctld_hinge_rmsd"]),
                    "full994_n624_prot_ipTM": float(ip_fn["prot_ipTM"]),
                    "full994_n624_glyco_ipTM": float(ip_fn["m1_glyco_ipTM"]),
                    "full994_n624_overall_ipTM": float(ip_fn["overall_ipTM"]),
                    "full994_bare_overall_ipTM": float(ip_fb["overall_ipTM"]),
                    "full994_bare_prot_ipTM": float(ip_fb["prot_ipTM"]),
                    "full994_and_gate_delta": and_delta,
                    "m2_sushi4_c45": int(geo_fn["m2_sushi4_c45"]),
                    "m2_sushi5c_c45": int(geo_fn["m2_sushi5c_c45"]),
                    "m2_s4s5_c45": int(geo_fn["m2_sushi4_c45"]) + int(geo_fn["m2_sushi5c_c45"]),
                    "m2_ctld_c45": int(geo_fn["m2_ctld_c45"]),
                    "m1_n624_gly_c45": int(geo_fn["m1_n624_gly_c45"]),
                    "full994_n624_cif": str(cp_fn),
                    "full994_bare_cif": str(cp_fb),
                }
            )
            holo_ok = evaluate_his6_holo_ok(row)
            full_ok = int(holo_ok == 1 and _as_int(row["apo_3seed_pass_count"]) >= 2)
            row["his6_holo_ok"] = holo_ok
            row["his6_full_pass"] = full_ok
            row["full994_pass"] = full_ok
            row["dual_engagement_ok"] = s1_geom_ok if _as_int(row["is_ctl"]) == 1 else full_ok
            LOG.info(
                "[P2-T2 His6 %s] holo_ok=%d full_ok=%d s4=%d s5c=%d ctld=%d m1=%d cl22=%d gly=%.3f ov=%.3f bare=%.3f d=%.3f",
                row["short_tag"], holo_ok, full_ok, row["full994_m2_s4"], row["full994_m2_s5c"],
                row["full994_m2_ctld"], row["full994_m1_n624"], row["full994_clash_22A"],
                row["full994_n624_glyco_ipTM"], row["full994_n624_overall_ipTM"],
                row["full994_bare_overall_ipTM"], row["full994_and_gate_delta"],
            )

        # ---- Tier 3: Clinical full994_n523_only Specificity on Top <= 2 his6_holo_ok==1 Champions ----
        tier3_ids = select_tier3_n523_his6_champions(p2_ordered, max_cands=int(args.top_n523))
        LOG.info("Tier 3 tagged full994_n523_only subset (%d): %s", len(tier3_ids), tier3_ids)

        for did in tier3_ids:
            row = p2_by_id[did]
            seq = str(row["sequence"])
            b_msa = msa_by_id[did]
            m2_rng = (int(row["m2_start"]), int(row["m2_end"]))
            m1_rng = (int(row["m1_start"]), int(row["m1_end"]))

            jn_523 = f"{did}_full994_n523_only_s1".lower()
            pl_523 = b1.build_batch1_af3_json(
                name=jn_523,
                target_seq=fb_seq,
                target_msa_fields=fb_msa,
                binder_seq=seq,
                binder_msa_fields=b_msa,
                glycan_anchors_1based=(fp.FULL994_N523_POS,),
                seed=1,
            )
            cp_523, sm_523, _ = rec._run_or_load_af3(runner_p2, cache_dir / "his6_full994_n523_only", jn_523, pl_523)
            geo_523 = wp.score_full994_n523_only_geometry(cp_523, full_bare_atoms, m1_range=m1_rng, m2_range=m2_rng)
            ip_523 = b1.extract_decomposed_fusion_iptms(sm_523, glycan_mode="n624")
            n523_ov = float(ip_523["overall_ipTM"])
            n624_ov = _as_float(row.get("full994_n624_overall_ipTM"), 0.0)
            spec_delta = round(n624_ov - n523_ov, 4)

            row.update(
                {
                    "n523_only_evaluated": 1,
                    "n523_only_m2_s4": geo_523["n523_only_m2_s4"],
                    "n523_only_m2_s5c": geo_523["n523_only_m2_s5c"],
                    "n523_only_m2_ctld": geo_523["n523_only_m2_ctld"],
                    "n523_only_m1_n523": geo_523["n523_only_m1_n523"],
                    "n523_only_overall_ipTM": n523_ov,
                    "n624_minus_n523_only_delta": spec_delta,
                    "full994_n523_only_cif": str(cp_523),
                }
            )
            LOG.info(
                "[P2-T3 n523_only %s] n624_ov=%.3f n523_ov=%.3f delta=%.3f s4=%d s5c=%d m1_n523=%d",
                row["short_tag"], n624_ov, n523_ov, spec_delta,
                geo_523["n523_only_m2_s4"], geo_523["n523_only_m2_s5c"], geo_523["n523_only_m1_n523"],
            )
    finally:
        m1a._release_af3_runner(runner_p2)
        del runner_p2
        gc.collect()

    w10.write_lineage_tsv(run / "g01_freeze_part1_3seed.tsv", part1_rows)
    w10.write_lineage_tsv(run / "g01_freeze_his6_summary.tsv", p2_ordered)
    return 0


def cmd_stage_report(args: argparse.Namespace) -> int:
    """Aggregate Part 1 3-seed confirmation, Part 2 neutral His6 table, timings, & Argon audits into JSON."""
    run = Path(args.run)
    p1_p = run / "g01_freeze_part1_3seed.tsv"
    p2_p = run / "g01_freeze_his6_summary.tsv"

    p1_rows = gb.read_tsv(p1_p) if p1_p.exists() else []
    p2_rows = gb.read_tsv(p2_p) if p2_p.exists() else []

    p1_pass = [r for r in p1_rows if _as_int(r.get("full994_pass")) == 1]
    p1_3seed_2plus = [r for r in p1_rows if _as_int(r.get("full994_3seed_pass_count")) >= 2]
    p2_cands = [r for r in p2_rows if _as_int(r.get("is_ctl")) == 0]
    p2_ctls = [r for r in p2_rows if _as_int(r.get("is_ctl")) == 1]
    p2_holo_eval = [r for r in p2_cands if _as_int(r.get("holo_evaluated")) == 1]
    p2_holo_ok = [r for r in p2_cands if _as_int(r.get("his6_holo_ok")) == 1]
    p2_full_pass = [r for r in p2_cands if _as_int(r.get("his6_full_pass")) == 1]
    p2_n523_eval = [r for r in p2_cands if _as_int(r.get("n523_only_evaluated")) == 1]

    audits: dict[str, Any] = {}
    logs_dir = run / "logs"
    if logs_dir.exists():
        for ap in sorted(logs_dir.glob("audit_*.json")):
            try:
                audits[ap.stem] = json.loads(ap.read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                audits[ap.stem] = {"error": str(exc)}
    timings = gb.read_tsv(run / "timings.tsv") if (run / "timings.tsv").exists() else []

    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_dir": str(run),
        "counts": {
            "part1_total": len(p1_rows),
            "part1_full994_pass": len(p1_pass),
            "part1_3seed_2plus": len(p1_3seed_2plus),
            "part2_total": len(p2_rows),
            "part2_candidates": len(p2_cands),
            "part2_controls": len(p2_ctls),
            "part2_holo_evaluated": len(p2_holo_eval),
            "part2_his6_holo_ok": len(p2_holo_ok),
            "part2_his6_full_pass": len(p2_full_pass),
            "part2_n523_evaluated": len(p2_n523_eval),
        },
        "part1_3seed_rows": p1_rows,
        "part2_his6_holo_ok_ids": [r["design_id"] for r in p2_holo_ok],
        "part2_his6_full_pass_ids": [r["design_id"] for r in p2_full_pass],
        "part2_his6_rows": p2_rows,
        "argon_audits": audits,
        "timings": timings,
    }
    _write_json(run / "g01_freeze_val_report.json", report)
    LOG.info(
        "stage_report DONE: part1 3seed>=2=%d/%d, part2 holo_ok=%d/%d full_pass=%d, n523=%d -> %s",
        len(p1_3seed_2plus), len(p1_rows), len(p2_holo_ok), len(p2_holo_eval), len(p2_full_pass),
        len(p2_n523_eval), run / "g01_freeze_val_report.json",
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Wave 10 G01 Freeze-Validation: Part B 3-Seed + Neutral Short C-Term His6 Qualification"
    )
    ap.add_argument("--run", default=DEFAULT_RUN_DIR)
    ap.add_argument("--final-panel-tsv", default=DEFAULT_FINAL_PANEL_TSV)
    ap.add_argument("--wetlab-polish-tsv", default=DEFAULT_WETLAB_POLISH_TSV)
    ap.add_argument("--full-bare-cif", default=DEFAULT_FULL_BARE_CIF)
    ap.add_argument("--full-bare-json", default=DEFAULT_FULL_BARE_JSON)
    ap.add_argument("--gal3c-msa-json", default=DEFAULT_GAL3C_MSA_JSON)
    ap.add_argument("--jax-cache-dir", default=DEFAULT_JAX_CACHE)
    ap.add_argument("--top-n523", type=int, default=2)
    ap.add_argument("--dry-check", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("dry_check")
    sub.add_parser("stage_freeze_val_gpu")
    sub.add_parser("stage_report")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(name)s] %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    if args.dry_check or args.cmd == "dry_check":
        return cmd_dry_check(args)
    if args.cmd == "stage_freeze_val_gpu":
        return cmd_stage_freeze_val_gpu(args)
    if args.cmd == "stage_report":
        return cmd_stage_report(args)
    raise SystemExit("Specify subcommand: dry_check | stage_freeze_val_gpu | stage_report")


if __name__ == "__main__":
    raise SystemExit(main())
