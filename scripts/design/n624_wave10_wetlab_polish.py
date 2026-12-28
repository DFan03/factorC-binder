#!/usr/bin/env python3
"""Wave 10 Wet-Lab Polish: `His6` Tag Architecture + `full994_n523_only` / `full994_dual` Site-Selectivity Panel.

Resumable single-live-`AF3HotRunner` evaluation of `16` dynamically assembled constructs
(zero hardcoded candidate sequences):
  - **Part A (8 `His6`-tagged constructs):** N-term `MHHHHHHGSG` (+10 coordinate shift on `099` ONLY)
    and C-term `EAEAAAKHHHHHH` / `LEHHHHHH` across `099` (`DEg4v1`, `DEg3v6`) and `052` (`R2`, `R0`).
  - **Part B (6 untagged `N523`-resistant / `099_R1` / `g08_c03` candidates + 2 matched controls):**
    `099_R1` x `{WT, g08_c03, g08_c08}`, 5-aa tightened linkers (`GSASG`, `DSASS`), `052_R2` x `WT`,
    plus `ctl_m1_dead` and `ctl_double_null`.

Execution discipline:
  - Sub-phase P1 (`buckets=(256, 512)`): `apo` (`s1` all 16 + `s2, s3` all 8 Part A `His6`) + `homodimer`
    (`s1` all 16) -> explicit teardown + `gc.collect()`.
  - Sub-phase P2 (`buckets=(1280, 1536)`):
      * Tier 1a: `full994_n624` + `full994_bare` (`s1`) on top `<= 5` Part A `His6` (guaranteeing >=2 `099` + >=2 `052`).
      * Tier 1b: `full994_n624` + `full994_bare` (`s1`) on all 8 Part B constructs.
      * Tier 2a: clinical `full994_n523_only` off-site specificity (`s1`) on 3 baseline intact champions +
        top `<= 2` passing Part A `His6` + top `<= 3` passing Part B candidates.
      * Tier 2b: intact `full994_dual` (`N523+N624`, `s1`) on top `<= 3` passing Part B + best passing `099`/`052` `His6`.
      * Tier 2c: 3-seed holo (`s2, s3` `full994_n624` + `full994_bare`) on top `<= 2` passing `His6` champions.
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
from af3_hall import predictor as hall_pred  # noqa: E402
from af3_hall import scoring as hall_score  # noqa: E402

LOG = logging.getLogger("n624_wave10_wetlab_polish")

DEFAULT_RUN_DIR = "<DATA_ROOT>/pd/runs/2026-11-28_n624_wave10_wetlab_polish"
DEFAULT_FINAL_PANEL_TSV = str(
    REPO_ROOT / "glyco_binders/results/wave10_final_full994_panel/final_full994_panel_summary.tsv"
)
DEFAULT_DE_M1A_TSV = defus.DEFAULT_DE_M1A_TSV
DEFAULT_M2_099_LADDER_TSV = defus.DEFAULT_M2_LADDER_TSV
DEFAULT_M2_052_LADDER_TSV = str(
    REPO_ROOT / "glyco_binders/results/wave10_final_full994_panel/f0_052/m2_052_attenuation_ladder.tsv"
)
DEFAULT_FULL_BARE_CIF = b1.DEFAULT_FULL_BARE_CIF
DEFAULT_FULL_BARE_JSON = b1.DEFAULT_FULL_BARE_JSON
DEFAULT_GAL3C_MSA_JSON = b1.DEFAULT_GAL3C_MSA_JSON
DEFAULT_JAX_CACHE = b1.DEFAULT_JAX_CACHE

SUBPHASE_P1_BUCKETS: tuple[int, ...] = (256, 512)
SUBPHASE_P2_BUCKETS: tuple[int, ...] = (1280, 1536)

TAG_N_HIS6 = "MHHHHHHGSG"
TAG_C_RIGID_HIS6 = "EAEAAAKHHHHHH"
TAG_C_LE_HIS6 = "LEHHHHHH"

BASELINE_CHAMPION_IDS: tuple[str, ...] = (
    "WT_LECTIN-Gal3C-WT__099_R2__DEg4v1",
    "WT_LECTIN-Gal3C-WT__099_R2__DEg3v6",
    "WT_LECTIN-Gal3C-DEg08c03__052_R2__DSASSS",
)


def _as_float(val: Any, default: float = 0.0) -> float:
    return rec._as_float(val, default)


def _as_int(val: Any, default: int = 0) -> int:
    return rec._as_int(val, default)


def _write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


# ---------------- Panel Assembly (Part A: 8 His6 + Part B: 8 N523-Resistant Screen) ----------------
def build_tagged_construct(
    base_row: Mapping[str, Any],
    *,
    design_id: str,
    short_tag: str,
    tag_pos: str,
    tag_seq: str,
) -> dict[str, Any]:
    """Attach N-term (`+len(tag)` shift!) or C-term `His6` tag, verifying strict hygiene & `<=1536` tokens."""
    pos = str(tag_pos).strip().upper()
    if pos not in ("N", "C"):
        raise ValueError(f"{design_id}: unsupported tag_pos={tag_pos!r}; expected 'N' or 'C'")
    tseq = str(tag_seq).strip().upper()
    bseq = str(base_row["sequence"]).strip().upper()
    shift = len(tseq) if pos == "N" else 0
    full_seq = (tseq + bseq) if pos == "N" else (bseq + tseq)

    m2_s, m2_e = int(base_row["m2_start"]) + shift, int(base_row["m2_end"]) + shift
    lnk_s, lnk_e = int(base_row["linker_start"]) + shift, int(base_row["linker_end"]) + shift
    m1_s, m1_e = int(base_row["m1_start"]) + shift, int(base_row["m1_end"]) + shift
    tag_s, tag_e = (1, len(tseq)) if pos == "N" else (len(bseq) + 1, len(full_seq))

    hyg = defus.verify_dual_evolved_hygiene(
        full_seq,
        m2_start=m2_s,
        m2_end=m2_e,
        linker_start=lnk_s,
        linker_end=lnk_e,
        m1_start=m1_s,
        m1_end=m1_e,
        is_gal3c_7a_ctl=False,
        label=design_id,
    )
    if hyg["pro_cnt"] != 9 or tseq.count("P") != 0:
        raise ValueError(f"{design_id}: Proline detected outside native 9 Gal3C Pros (pro_cnt={hyg['pro_cnt']})")
    tok = fp.compute_full994_token_budget(len(full_seq))
    if int(tok["full994_n624_tokens"]) > fp.FULL994_MAX_TOKENS or int(tok["full994_dual_tokens"]) > fp.FULL994_MAX_TOKENS:
        raise ValueError(f"{design_id}: full994 token budget exceeded ({tok})")

    return {
        "design_id": design_id,
        "short_tag": short_tag,
        "panel_part": "part_a_his6",
        "base_design_id": str(base_row["design_id"]),
        "parent_backbone_id": str(base_row["parent_backbone_id"]),
        "parent_wt_id": str(base_row["parent_wt_id"]),
        "sequence_track": "wt_lectin_fusion",
        "ladder_rung": str(base_row["ladder_rung"]),
        "m1_variant": str(base_row["m1_variant"]),
        "m2_variant": str(base_row["m2_variant"]),
        "linker_id": str(base_row["linker_id"]),
        "linker_seq": str(base_row["linker_seq"]),
        "linker_len": int(base_row["linker_len"]),
        "topology": str(base_row.get("topology") or "M2-Linker-M1"),
        "best_fusion_term": str(base_row.get("best_fusion_term") or "C"),
        "tag_pos": pos,
        "tag_seq": tseq,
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
        "is_ctl": 0,
        "control_type": "",
        "is_gal3c_7a_ctl": 0,
        **hyg,
        **tok,
    }


def load_baseline_champions(final_panel_tsv: Path) -> list[dict[str, Any]]:
    """Dynamically load the 3 baseline intact champions + their `full994_n624_overall_ipTM` from `final_full994_panel_summary.tsv`."""
    rows = gb.read_tsv(Path(final_panel_tsv))
    by_id = {str(r.get("design_id") or "").strip(): r for r in rows}
    out: list[dict[str, Any]] = []
    for did in BASELINE_CHAMPION_IDS:
        r = by_id.get(did)
        if r is None:
            raise KeyError(f"Missing baseline champion {did!r} in {final_panel_tsv}")
        seq = str(r["sequence"]).strip().upper()
        m2_s, m2_e = int(r["m2_start"]), int(r["m2_end"])
        lnk_s, lnk_e = int(r["linker_start"]), int(r["linker_end"])
        m1_s, m1_e = int(r["m1_start"]), int(r["m1_end"])
        defus.verify_dual_evolved_hygiene(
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
        out.append(
            {
                "design_id": did,
                "short_tag": str(r.get("short_tag") or did),
                "panel_part": "baseline_champion",
                "parent_backbone_id": str(r["parent_backbone_id"]),
                "sequence": seq,
                "m2_start": m2_s,
                "m2_end": m2_e,
                "linker_start": lnk_s,
                "linker_end": lnk_e,
                "m1_start": m1_s,
                "m1_end": m1_e,
                "is_gal3c_7a_ctl": 0,
                "full994_n624_overall_ipTM": _as_float(r.get("full994_n624_overall_ipTM"), 0.0),
                "full994_n624_glyco_ipTM": _as_float(r.get("full994_n624_glyco_ipTM"), 0.0),
                "full994_m1_n624": _as_int(r.get("full994_m1_n624"), 0),
                "full994_bare_overall_ipTM": _as_float(r.get("full994_bare_overall_ipTM"), 0.0),
            }
        )
    return out


def build_wetlab_polish_panel(
    *,
    final_panel_tsv: Path,
    de_m1a_tsv: Path,
    m2_099_ladder_tsv: Path,
    m2_052_ladder_tsv: Path,
) -> list[dict[str, Any]]:
    """Dynamically assemble all 16 constructs (8 Part A `His6` + 6 Part B cands + 2 Part B controls)."""
    fp_rows = gb.read_tsv(Path(final_panel_tsv))
    m1_rows = gb.read_tsv(Path(de_m1a_tsv))
    lad_099 = gb.read_tsv(Path(m2_099_ladder_tsv))
    lad_052 = gb.read_tsv(Path(m2_052_ladder_tsv))

    fp_by_id = {str(r.get("design_id") or "").strip(): r for r in fp_rows}

    def _get_fp(did: str) -> Mapping[str, Any]:
        if did not in fp_by_id:
            raise KeyError(f"Missing {did!r} in {final_panel_tsv}")
        return fp_by_id[did]

    r_deg4v1 = _get_fp("WT_LECTIN-Gal3C-WT__099_R2__DEg4v1")
    r_deg3v6 = _get_fp("WT_LECTIN-Gal3C-WT__099_R2__DEg3v6")
    r_052_r2 = _get_fp("WT_LECTIN-Gal3C-DEg08c03__052_R2__DSASSS")
    r_052_r0 = _get_fp("WT_LECTIN-Gal3C-DEg08c03__052_R0__DSASSS")

    # ---- Part A: 8 His6-tagged constructs (5 on BB #1 099 + 3 C-term ONLY on BB #2 052) ----
    part_a: list[dict[str, Any]] = [
        build_tagged_construct(r_deg4v1, design_id="WT_LECTIN-Gal3C-WT__099_R2__DEg4v1_N_His6", short_tag="099_DEg4v1_N_His6", tag_pos="N", tag_seq=TAG_N_HIS6),
        build_tagged_construct(r_deg4v1, design_id="WT_LECTIN-Gal3C-WT__099_R2__DEg4v1_C_RigidHis6", short_tag="099_DEg4v1_C_RigidHis6", tag_pos="C", tag_seq=TAG_C_RIGID_HIS6),
        build_tagged_construct(r_deg4v1, design_id="WT_LECTIN-Gal3C-WT__099_R2__DEg4v1_C_LEHis6", short_tag="099_DEg4v1_C_LEHis6", tag_pos="C", tag_seq=TAG_C_LE_HIS6),
        build_tagged_construct(r_deg3v6, design_id="WT_LECTIN-Gal3C-WT__099_R2__DEg3v6_N_His6", short_tag="099_DEg3v6_N_His6", tag_pos="N", tag_seq=TAG_N_HIS6),
        build_tagged_construct(r_deg3v6, design_id="WT_LECTIN-Gal3C-WT__099_R2__DEg3v6_C_RigidHis6", short_tag="099_DEg3v6_C_RigidHis6", tag_pos="C", tag_seq=TAG_C_RIGID_HIS6),
        build_tagged_construct(r_052_r2, design_id="WT_LECTIN-Gal3C-DEg08c03__052_R2__DSASSS_C_RigidHis6", short_tag="052_R2_C_RigidHis6", tag_pos="C", tag_seq=TAG_C_RIGID_HIS6),
        build_tagged_construct(r_052_r2, design_id="WT_LECTIN-Gal3C-DEg08c03__052_R2__DSASSS_C_LEHis6", short_tag="052_R2_C_LEHis6", tag_pos="C", tag_seq=TAG_C_LE_HIS6),
        build_tagged_construct(r_052_r0, design_id="WT_LECTIN-Gal3C-DEg08c03__052_R0__DSASSS_C_RigidHis6", short_tag="052_R0_C_RigidHis6", tag_pos="C", tag_seq=TAG_C_RIGID_HIS6),
    ]

    # ---- Part B: 6 N523-resistant / 099_R1 / g08_c03 candidates + 2 matched controls ----
    def _find_m1(sub: str, fallback: str | None = None) -> str:
        hit = next((x for x in m1_rows if sub in str(x.get("design_id") or "")), None)
        if hit is not None and str(hit.get("sequence") or "").strip():
            return str(hit["sequence"]).strip().upper()
        if fallback is not None:
            return fallback
        raise KeyError(f"Missing M1 variant {sub!r} in {de_m1a_tsv}")

    def _find_rung(rows: Sequence[Mapping[str, Any]], rung: str, label: str) -> str:
        hit = next((x for x in rows if str(x.get("ladder_rung") or "").strip() == rung), None)
        if hit is None or not str(hit.get("sequence") or "").strip():
            raise KeyError(f"Missing M2 rung {rung!r} in {label}")
        return str(hit["sequence"]).strip().upper()

    m1_wt = _find_m1("WT_LECTIN-Gal3C-C173S")
    m1_c03 = _find_m1("WT_LECTIN-Gal3C-DE_g08_c03")
    m1_c08 = _find_m1("WT_LECTIN-Gal3C-DE_g08_c08")
    m1_7a = m1a.GAL3C_C173S_7A_SEQ

    m2_099_r1 = _find_rung(lad_099, "R1_mild", str(m2_099_ladder_tsv))
    m2_099_r2 = _find_rung(lad_099, "R2_mid", str(m2_099_ladder_tsv))
    m2_099_r5 = _find_rung(lad_099, "R5_ctl", str(m2_099_ladder_tsv))
    m2_052_r2 = _find_rung(lad_052, "R2_mid", str(m2_052_ladder_tsv))

    # Extract DEg4v1 exact junction (TND / GSASNG / DIV) and 052 DSASSS linker dynamically from final_panel_tsv
    deg4v1_seq = str(r_deg4v1["sequence"]).strip().upper()
    deg4v1_m2_c3 = deg4v1_seq[int(r_deg4v1["m2_end"]) - 3 : int(r_deg4v1["m2_end"])]
    deg4v1_lnk = deg4v1_seq[int(r_deg4v1["linker_start"]) - 1 : int(r_deg4v1["linker_end"])]
    deg4v1_lnk_id = str(r_deg4v1.get("linker_id") or f"L{len(deg4v1_lnk)}_{deg4v1_lnk}")
    deg4v1_m1_n3 = deg4v1_seq[int(r_deg4v1["m1_start"]) - 1 : int(r_deg4v1["m1_start"]) + 2]

    dsasss_lnk = str(r_052_r2["linker_seq"]).strip().upper()
    dsasss_lnk_id = str(r_052_r2.get("linker_id") or f"L{len(dsasss_lnk)}_{dsasss_lnk}")
    gsasg5_lnk = deg4v1_lnk[:4] + deg4v1_lnk[-1:]  # GSASNG -> GSASG (5 aa)
    dsass5_lnk = dsasss_lnk[:5]                    # DSASSS -> DSASS (5 aa)
    assert gsasg5_lnk == "GSASG" and dsass5_lnk == "DSASS"

    def _make_part_b(
        design_id: str,
        short_tag: str,
        m2_bb: str,
        m2_rung: str,
        m2_seq: str,
        m1_tag: str,
        m1_seq: str,
        linker_id: str,
        linker_seq: str,
        *,
        m2_c3_override: str | None = None,
        m1_n3_override: str | None = None,
        is_ctl: int = 0,
        control_type: str = "",
        is_gal3c_7a_ctl: int = 0,
    ) -> dict[str, Any]:
        item = defus._assemble_panel_construct(
            design_id=design_id,
            short_tag=short_tag,
            m2_bb=m2_bb,
            m2_rung=m2_rung,
            m2_seq=m2_seq,
            m1_tag=m1_tag,
            m1_seq=m1_seq,
            linker_id=linker_id,
            linker_seq=linker_seq,
            m2_c3_override=m2_c3_override,
            m1_n3_override=m1_n3_override,
            is_ctl=is_ctl,
            control_type=control_type,
            is_gal3c_7a_ctl=is_gal3c_7a_ctl,
        )
        item["panel_part"] = "part_b_n523_screen"
        item["base_design_id"] = ""
        item["sequence_track"] = "wt_lectin_fusion_ctl" if is_ctl else "wt_lectin_fusion"
        item["tag_pos"] = "none"
        item["tag_seq"] = ""
        item["tag_start"] = 0
        item["tag_end"] = 0
        return item

    part_b: list[dict[str, Any]] = [
        _make_part_b(
            "WT_LECTIN-Gal3C-WT__099_R1__DEg4v1", "099_R1_DEg4v1_WT",
            "v3b_s4s5_099", "R1_mild", m2_099_r1, "WT_Gal3C", m1_wt, deg4v1_lnk_id, deg4v1_lnk,
            m2_c3_override=deg4v1_m2_c3, m1_n3_override=deg4v1_m1_n3,
        ),
        _make_part_b(
            "WT_LECTIN-Gal3C-DEg08c03__099_R1__DEg4v1", "099_R1_DEg4v1_c03",
            "v3b_s4s5_099", "R1_mild", m2_099_r1, "g08_c03", m1_c03, deg4v1_lnk_id, deg4v1_lnk,
            m2_c3_override=deg4v1_m2_c3, m1_n3_override=deg4v1_m1_n3,
        ),
        _make_part_b(
            "WT_LECTIN-Gal3C-DEg08c08__099_R1__DEg4v1", "099_R1_DEg4v1_c08",
            "v3b_s4s5_099", "R1_mild", m2_099_r1, "g08_c08", m1_c08, deg4v1_lnk_id, deg4v1_lnk,
            m2_c3_override=deg4v1_m2_c3, m1_n3_override=deg4v1_m1_n3,
        ),
        _make_part_b(
            "WT_LECTIN-Gal3C-WT__099_R2__GSASG5", "099_R2_GSASG5_WT",
            "v3b_s4s5_099", "R2_mid", m2_099_r2, "WT_Gal3C", m1_wt, "L5_GSASG", gsasg5_lnk,
            m2_c3_override=deg4v1_m2_c3, m1_n3_override=deg4v1_m1_n3,
        ),
        _make_part_b(
            "WT_LECTIN-Gal3C-DEg08c03__052_R2__DSASS5", "052_R2_DSASS5_c03",
            "v3b_s4s5_052", "R2_mid", m2_052_r2, "g08_c03", m1_c03, "L5_DSASS", dsass5_lnk,
            m2_c3_override=None, m1_n3_override=None,
        ),
        _make_part_b(
            "WT_LECTIN-Gal3C-WT__052_R2__DSASSS", "052_R2_DSASSS_WT",
            "v3b_s4s5_052", "R2_mid", m2_052_r2, "WT_Gal3C", m1_wt, dsasss_lnk_id, dsasss_lnk,
            m2_c3_override=None, m1_n3_override=None,
        ),
        _make_part_b(
            "WT_LECTIN-Gal3C-7A__099_R1__DEg4v1_ctl_m1_dead", "ctl_099R1_m1_dead",
            "v3b_s4s5_099", "R1_mild", m2_099_r1, "Gal3C_7A", m1_7a, deg4v1_lnk_id, deg4v1_lnk,
            m2_c3_override=deg4v1_m2_c3, m1_n3_override=deg4v1_m1_n3,
            is_ctl=1, control_type="arm_ablation_m1", is_gal3c_7a_ctl=1,
        ),
        _make_part_b(
            "WT_LECTIN-Gal3C-7A__099_R5__DEg4v1_ctl_double_null", "ctl_099R5_double_null",
            "v3b_s4s5_099", "R5_ctl", m2_099_r5, "Gal3C_7A", m1_7a, deg4v1_lnk_id, deg4v1_lnk,
            m2_c3_override=None, m1_n3_override=deg4v1_m1_n3,
            is_ctl=1, control_type="double_null_ctl", is_gal3c_7a_ctl=1,
        ),
    ]
    return part_a + part_b


# ---------------- Geometry, Scoring & Selection Helpers ----------------
def compute_apo_tag_contacts(
    cif_path: Path,
    *,
    tag_range: tuple[int, int],
    m2_range: tuple[int, int],
    m1_range: tuple[int, int],
    chain_id: str = "B",
    cutoff: float = 4.5,
) -> int:
    """Diagnostic count of heavy-atom contacts (`<= 4.5 A`) from N/C-term `His6` tag onto M2/M1 cores."""
    if tag_range[0] <= 0 or tag_range[1] < tag_range[0]:
        return 0
    atoms = w10.parse_struct_heavy_atoms(Path(cif_path))
    b_atoms = [a for a in atoms if str(a["chain"]) == chain_id and str(a.get("group") or "ATOM") == "ATOM"]
    tag_xyz = np.asarray([a["xyz"] for a in b_atoms if tag_range[0] <= int(a["resnum"]) <= tag_range[1]], dtype=np.float64)
    core_xyz = np.asarray(
        [
            a["xyz"]
            for a in b_atoms
            if (m2_range[0] <= int(a["resnum"]) <= m2_range[1]) or (m1_range[0] <= int(a["resnum"]) <= m1_range[1])
        ],
        dtype=np.float64,
    )
    if len(tag_xyz) == 0 or len(core_xyz) == 0:
        return 0
    dm = np.linalg.norm(tag_xyz[:, None, :] - core_xyz[None, :, :], axis=-1)
    return int(np.sum(dm <= float(cutoff)))


def score_full994_n523_only_geometry(
    cif_path: Path,
    full_bare_atoms: Sequence[Mapping[str, Any]],
    *,
    m1_range: tuple[int, int],
    m2_range: tuple[int, int],
) -> dict[str, Any]:
    """Score intact `full994_n523_only` where the single 12-sugar A3G3F glycan on chains `C..N` is anchored at `N523`."""
    # NOTE: fp.score_full994_holo_geometry(..., glycan_mode="n624") maps single-glycan chains C..N to `m1_n624_gly_c45`.
    # For an N523-only AF3 input (`glycan_anchors_1based=(498,)`), chains C..N ARE the N523 glycan!
    raw = fp.score_full994_holo_geometry(
        cif_path, full_bare_atoms, m1_range=m1_range, m2_range=m2_range, glycan_mode="n624"
    )
    return {
        "n523_only_m2_s4": int(raw["m2_sushi4_c45"]),
        "n523_only_m2_s5c": int(raw["m2_sushi5c_c45"]),
        "n523_only_m2_ctld": int(raw["m2_ctld_c45"]),
        "n523_only_m1_n523": int(raw["m1_n624_gly_c45"]),
        "n523_only_clash_22A": int(raw["full994_clash_22A"]),
        "n523_only_ctld_hinge_rmsd": float(raw["ctld_hinge_rmsd"]),
    }


def evaluate_wetlab_his6_ok(row: Mapping[str, Any]) -> int:
    """Gate Part A `His6` construct on `evaluate_his6_ok` holo + `and_gate_delta>=0.10` + `hd<0.25` + 3-seed apo stability."""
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
    apo_ok = (
        _as_int(row.get("apo_3seed_pass_count"), 0) >= 2
        and _as_int(row.get("apo_intra_min"), 999) <= 10
    )
    return int(
        apo_ok
        and _as_float(row.get("full994_n624_glyco_ipTM")) >= 0.30
        and _as_float(row.get("full994_n624_overall_ipTM")) >= 0.35
        and _as_float(row.get("full994_and_gate_delta"), -9.0) >= 0.10
        and _as_float(row.get("homodimer_ipTM"), 1.0) < 0.25
    )


def select_part_a_holo_subset(
    rows: Sequence[Mapping[str, Any]],
    *,
    max_cands: int = 5,
) -> list[str]:
    """Select top `<= 5` Part A `His6` constructs by `apo_3seed_pass_count` desc, guaranteeing >=2 `099` and >=2 `052`."""
    part_a = [r for r in rows if str(r.get("panel_part") or "") == "part_a_his6" and _as_int(r.get("is_ctl")) == 0]

    def _rank(r: Mapping[str, Any]) -> tuple[Any, ...]:
        return (
            -_as_int(r.get("apo_3seed_pass_count"), 0),
            _as_int(r.get("apo_intra_min"), 999),
            _as_float(r.get("apo_intra_mean"), 999.0),
            _as_float(r.get("homodimer_ipTM"), 1.0),
            -_as_float(r.get("apo_pLDDT"), 0.0),
            str(r.get("design_id") or ""),
        )

    ordered = sorted(part_a, key=_rank)
    picked: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    for bb_tag in ("v3b_s4s5_099", "v3b_s4s5_052"):
        bb_hits = [r for r in ordered if str(r.get("parent_backbone_id") or "") == bb_tag][:2]
        for r in bb_hits:
            did = str(r["design_id"])
            if did not in seen and len(picked) < int(max_cands):
                picked.append(r)
                seen.add(did)
    for r in ordered:
        if len(picked) >= int(max_cands):
            break
        did = str(r["design_id"])
        if did not in seen:
            picked.append(r)
            seen.add(did)
    picked.sort(key=_rank)
    return [str(r["design_id"]) for r in picked]


def select_top_passing_his6(
    rows: Sequence[Mapping[str, Any]],
    *,
    max_champs: int = 2,
) -> list[str]:
    """Select top `<= 2` passing Part A `His6` champions (guaranteeing best `099` + best `052` when available)."""
    passing = [
        r
        for r in rows
        if str(r.get("panel_part") or "") == "part_a_his6"
        and _as_int(r.get("his6_ok")) == 1
    ]

    def _rank(r: Mapping[str, Any]) -> tuple[Any, ...]:
        return (
            -_as_int(r.get("apo_3seed_pass_count"), 0),
            -_as_float(r.get("full994_and_gate_delta"), -9.0),
            -_as_float(r.get("full994_n624_overall_ipTM"), 0.0),
            _as_float(r.get("apo_intra_mean"), 999.0),
            str(r.get("design_id") or ""),
        )

    ordered = sorted(passing, key=_rank)
    picked: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    for bb_tag in ("v3b_s4s5_099", "v3b_s4s5_052"):
        best_bb = next((r for r in ordered if str(r.get("parent_backbone_id") or "") == bb_tag), None)
        if best_bb is not None and str(best_bb["design_id"]) not in seen and len(picked) < int(max_champs):
            picked.append(best_bb)
            seen.add(str(best_bb["design_id"]))
    for r in ordered:
        if len(picked) >= int(max_champs):
            break
        did = str(r["design_id"])
        if did not in seen:
            picked.append(r)
            seen.add(did)
    picked.sort(key=_rank)
    return [str(r["design_id"]) for r in picked]


def select_top_passing_part_b(
    rows: Sequence[Mapping[str, Any]],
    *,
    max_cands: int = 3,
) -> list[str]:
    """Select top `<= 3` passing Part B candidates ranked by `and_gate_delta` then `overall_ipTM`."""
    passing = [
        r
        for r in rows
        if str(r.get("panel_part") or "") == "part_b_n523_screen"
        and _as_int(r.get("is_ctl")) == 0
        and _as_int(r.get("full994_pass")) == 1
    ]
    passing.sort(
        key=lambda r: (
            -_as_float(r.get("full994_and_gate_delta"), -9.0),
            -_as_float(r.get("full994_n624_overall_ipTM"), 0.0),
            -_as_float(r.get("full994_n624_glyco_ipTM"), 0.0),
            str(r.get("design_id") or ""),
        )
    )
    return [str(r["design_id"]) for r in passing[: int(max_cands)]]


# ---------------- CLI Stages ----------------
def cmd_dry_check(args: argparse.Namespace) -> int:
    """CPU-only verification of all 16 constructs, 3 baseline champions, N-term +10 shift, hygiene, & <=1536 budgets."""
    print("=== Wave 10 Wet-Lab Polish (His6 + N523 Specificity) Dry-Run Check ===")
    baselines = load_baseline_champions(Path(args.final_panel_tsv))
    panel = build_wetlab_polish_panel(
        final_panel_tsv=Path(args.final_panel_tsv),
        de_m1a_tsv=Path(args.de_m1a_tsv),
        m2_099_ladder_tsv=Path(args.m2_099_ladder_tsv),
        m2_052_ladder_tsv=Path(args.m2_052_ladder_tsv),
    )
    part_a = [c for c in panel if c["panel_part"] == "part_a_his6"]
    part_b_cands = [c for c in panel if c["panel_part"] == "part_b_n523_screen" and int(c["is_ctl"]) == 0]
    part_b_ctls = [c for c in panel if c["panel_part"] == "part_b_n523_screen" and int(c["is_ctl"]) == 1]
    assert len(panel) == 16 and len(part_a) == 8 and len(part_b_cands) == 6 and len(part_b_ctls) == 2
    assert len(baselines) == 3

    # Verify N-term +10 shift explicitly
    for c in part_a:
        if c["tag_pos"] == "N":
            assert c["m2_start"] == 11 and c["sequence"].startswith(TAG_N_HIS6)
            assert c["parent_backbone_id"] == "v3b_s4s5_099", "N-term His6 only allowed on BB #1 (099)!"
        else:
            assert c["m2_start"] == 1 and c["sequence"].endswith(c["tag_seq"])

    max_n624 = max(int(c["full994_n624_tokens"]) for c in panel)
    max_dual = max(int(c["full994_dual_tokens"]) for c in panel)
    print(f"  [Baselines] {len(baselines)} intact champions loaded from {args.final_panel_tsv}")
    for b in baselines:
        print(f"    - {b['short_tag']:20s} | n624_ov={b['full994_n624_overall_ipTM']:.3f}")
    print(f"  [Panel] total={len(panel)} (Part A={len(part_a)} His6, Part B={len(part_b_cands)} cands + {len(part_b_ctls)} ctls)")
    print(f"  [Token Budgets] max full994_n624={max_n624} <= 1536, max full994_dual={max_dual} <= 1536")
    for c in panel:
        print(
            f"    - {c['short_tag']:24s} | {c['design_id']} | len={c['binder_len']} "
            f"| m2={c['m2_start']}..{c['m2_end']} m1={c['m1_start']}..{c['m1_end']} "
            f"| n624={c['full994_n624_tokens']} dual={c['full994_dual_tokens']}"
        )
    print("DRY CHECK PASSED")
    return 0


def cmd_stage_polish_gpu(args: argparse.Namespace) -> int:
    """Single-live-runner GPU evaluation: Sub-phase P1 (256,512) -> teardown -> Sub-phase P2 (1280,1536) -> teardown."""
    run = Path(args.run)
    cache_dir = run / "af3_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    baselines = load_baseline_champions(Path(args.final_panel_tsv))
    panel = build_wetlab_polish_panel(
        final_panel_tsv=Path(args.final_panel_tsv),
        de_m1a_tsv=Path(args.de_m1a_tsv),
        m2_099_ladder_tsv=Path(args.m2_099_ladder_tsv),
        m2_052_ladder_tsv=Path(args.m2_052_ladder_tsv),
    )

    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    fb_seq, fb_msa = fp._load_full_bare_target(Path(args.full_bare_json))
    gal3c_payload = json.loads(Path(args.gal3c_msa_json).read_text(encoding="utf-8"))

    # Precompute & assert chimeric MSAs for ALL 16 panel constructs + 3 baselines (`pairedMsa == ""` ALWAYS!)
    msa_by_id: dict[str, tuple[str, str, list[Any]]] = {}
    for c in list(panel) + list(baselines):
        did = str(c["design_id"])
        b_msa = defus.build_dual_evolved_chimeric_msa(
            gal3c_payload,
            full_fusion_seq=c["sequence"],
            m1_start_1based=int(c["m1_start"]),
            m1_end_1based=int(c["m1_end"]),
            is_gal3c_7a_ctl=bool(int(c.get("is_gal3c_7a_ctl", 0))),
        )
        assert b_msa[1] == "" and b_msa[2] == [], f"pairedMsa/templates leaked for {did}"
        msa_by_id[did] = b_msa

    rows_by_id: dict[str, dict[str, Any]] = {}

    # ---------------- Sub-phase P1: apo (3-seed on Part A, 1-seed on Part B) + homodimer (buckets 256, 512) ----------------
    runner_p1 = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=SUBPHASE_P1_BUCKETS,
    )
    try:
        for c in panel:
            did = str(c["design_id"])
            seq = str(c["sequence"])
            b_msa = msa_by_id[did]
            m2_rng = (int(c["m2_start"]), int(c["m2_end"]))
            m1_rng = (int(c["m1_start"]), int(c["m1_end"]))
            tag_rng = (int(c["tag_start"]), int(c["tag_end"]))
            is_part_a = c["panel_part"] == "part_a_his6"
            apo_seeds = (1, 2, 3) if is_part_a else (1,)

            apo_intras: list[int] = []
            apo_tag_cs: list[int] = []
            apo_plddts: list[float] = []
            apo_m1_plddts: list[float] = []
            apo_m2_plddts: list[float] = []
            cp_apo_s1: Path | None = None

            for s_idx in apo_seeds:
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
                apo_tag_cs.append(
                    compute_apo_tag_contacts(cp_apo, tag_range=tag_rng, m2_range=m2_rng, m1_range=m1_rng)
                )
                apo_m1_plddts.append(b1.compute_span_plddt(cf_apo, cp_apo, chain_id="B", res_range=m1_rng))
                apo_m2_plddts.append(b1.compute_span_plddt(cf_apo, cp_apo, chain_id="B", res_range=m2_rng))
                apo_plddts.append(round(100.0 * float(hall_score.compute_plddt(cf_apo, chain_id="B")), 2))

            # Homodimer (bucket 512, seed=1)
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

            # For 3-seed Part A, median <= 10 <=> apo_3seed_pass_count >= 2 (cleanly aligned with Argon <= 10 gate!)
            apo_pass_cnt = int(sum(1 for x in apo_intras if x <= 10))
            apo_rep_intra = int(round(float(np.median(apo_intras)))) if is_part_a else int(apo_intras[0])
            apo_rep_ok = int(apo_pass_cnt >= 2) if is_part_a else int(apo_intras[0] <= 10)

            row: dict[str, Any] = {
                **w10.make_lineage_fields(
                    module_role="FUSION_WETLAB_POLISH",
                    parent_backbone_id=str(c["parent_backbone_id"]),
                    sequence_track=str(c["sequence_track"]),
                    parent_wt_id=str(c["parent_wt_id"]),
                    ladder_rung=str(c["ladder_rung"]),
                    mutation_set=f"{c['m1_variant']}+{c['linker_seq']}" + (f"+{c['tag_pos']}_{c['tag_seq']}" if c["tag_seq"] else ""),
                    linker_id=str(c["linker_id"]),
                    oracle_seed="1",
                    seq=seq,
                ),
                **{
                    k: c[k]
                    for k in (
                        "design_id", "short_tag", "panel_part", "base_design_id",
                        "m1_variant", "m2_variant", "linker_seq", "linker_len",
                        "topology", "best_fusion_term", "tag_pos", "tag_seq", "tag_start", "tag_end",
                        "binder_len", "m2_start", "m2_end", "linker_start", "linker_end",
                        "m1_start", "m1_end", "is_ctl", "control_type", "is_gal3c_7a_ctl",
                        "m2_pro_cnt", "linker_pro_cnt", "canonical_7_pocket_ok",
                        "full994_n624_tokens", "full994_dual_tokens",
                    )
                },
                "sequence": seq,
                "active_arm": b1.ARM_V3B,
                "n_apo_seeds": len(apo_intras),
                "apo_intra_domain_contacts": apo_rep_intra,
                "apo_noncollapse_ok": apo_rep_ok,
                "apo_3seed_pass_count": apo_pass_cnt if is_part_a else "",
                "apo_intra_min": int(min(apo_intras)),
                "apo_intra_mean": round(float(np.mean(apo_intras)), 2),
                "apo_s1_intra": int(apo_intras[0]),
                "apo_s2_intra": int(apo_intras[1]) if len(apo_intras) >= 2 else "",
                "apo_s3_intra": int(apo_intras[2]) if len(apo_intras) >= 3 else "",
                "apo_tag_contacts_c45": int(apo_tag_cs[0]) if is_part_a else "",
                "apo_pLDDT": round(float(np.mean(apo_plddts)), 2),
                "apo_m1_pLDDT": round(float(np.mean(apo_m1_plddts)), 2),
                "apo_m2_pLDDT": round(float(np.mean(apo_m2_plddts)), 2),
                "homodimer_ipTM": hd_iptm,
                "apo_cif": str(cp_apo_s1 or ""),
                # Tier 1/2 placeholders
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
                "dual_engagement_ok": "",
                "his6_ok": "" if not is_part_a else 0,
                "full994_pass": 0,
                # Tier 2a n523_only placeholders
                "n523_only_evaluated": 0,
                "n523_only_m2_s4": "",
                "n523_only_m2_s5c": "",
                "n523_only_m2_ctld": "",
                "n523_only_m1_n523": "",
                "n523_only_overall_ipTM": "",
                "n624_minus_n523_only_delta": "",
                # Tier 2b dual placeholders
                "full994_dual_evaluated": 0,
                "full994_dual_m2_s4": "",
                "full994_dual_m2_s5c": "",
                "full994_dual_m2_ctld": "",
                "full994_dual_m1_n624": "",
                "full994_dual_m1_n523": "",
                "full994_dual_clash_22A": "",
                "full994_dual_overall_ipTM": "",
                "full994_dual_prot_ipTM": "",
                "full994_dual_m1_n624_ipTM": "",
                "full994_dual_m1_n523_ipTM": "",
                "full994_dual_n624_selectivity_ok": "",
                # Tier 2c 3-seed holo placeholders
                "n_full994_seeds": 0,
                "full994_n624_overall_3seed_mean": "",
                "full994_n624_overall_3seed_min": "",
                "full994_bare_overall_3seed_mean": "",
                "full994_and_gate_delta_3seed_mean": "",
                "full994_3seed_pass_count": "",
                "full994_n624_cif": "",
                "full994_bare_cif": "",
                "full994_n523_only_cif": "",
                "full994_dual_cif": "",
            }
            rows_by_id[did] = row
            LOG.info(
                "[P1 %s] seeds=%d intra=%s (pass=%s min=%d mean=%.1f) tag_c=%s pLDDT=%.1f hd=%.3f",
                c["short_tag"], len(apo_intras), apo_intras, row["apo_3seed_pass_count"],
                row["apo_intra_min"], row["apo_intra_mean"], row["apo_tag_contacts_c45"],
                row["apo_pLDDT"], hd_iptm,
            )
    finally:
        m1a._release_af3_runner(runner_p1)
        del runner_p1
        gc.collect()

    # ---------------- Sub-phase P2: Tiers 1a, 1b, 2a, 2b, 2c (buckets 1280, 1536) ----------------
    ordered_rows = [rows_by_id[str(c["design_id"])] for c in panel]
    part_a_holo_ids = select_part_a_holo_subset(ordered_rows, max_cands=int(args.top_his6_holo))
    part_b_ids = [str(c["design_id"]) for c in panel if c["panel_part"] == "part_b_n523_screen"]
    n523_spec_rows: list[dict[str, Any]] = []

    LOG.info("Tier 1a Part A His6 holo subset (%d): %s", len(part_a_holo_ids), part_a_holo_ids)

    runner_p2 = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=SUBPHASE_P2_BUCKETS,
    )
    try:
        def _run_full994_pair_s1(did: str) -> None:
            row = rows_by_id[did]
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
            cp_fn, sm_fn, _ = rec._run_or_load_af3(runner_p2, cache_dir / "full994_n624", jn_fn, pl_fn)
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
            cp_fb, sm_fb, _ = rec._run_or_load_af3(runner_p2, cache_dir / "full994_bare", jn_fb, pl_fb)
            ip_fb = b1.extract_decomposed_fusion_iptms(sm_fb, glycan_mode="bare")

            and_delta = round(float(ip_fn["overall_ipTM"]) - float(ip_fb["overall_ipTM"]), 4)
            s1_geom_ok = fpanel.evaluate_full994_seed_dual_geom_ok(geo_fn)

            row.update(
                {
                    "holo_evaluated": 1,
                    "n_full994_seeds": 1,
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
                    "dual_engagement_ok": s1_geom_ok,
                    "full994_n624_cif": str(cp_fn),
                    "full994_bare_cif": str(cp_fb),
                    "_s1_geo": geo_fn,
                    "_s1_ip_fn": ip_fn,
                    "_s1_ip_fb": ip_fb,
                }
            )
            if row["panel_part"] == "part_a_his6":
                h6_ok = evaluate_wetlab_his6_ok(row)
                row["his6_ok"] = h6_ok
                row["full994_pass"] = h6_ok
                row["dual_engagement_ok"] = h6_ok
            else:
                row["full994_pass"] = fpanel.evaluate_final_full994_pass(row)
                if _as_int(row["is_ctl"]) == 0:
                    row["dual_engagement_ok"] = int(row["full994_pass"])

            LOG.info(
                "[P2-T1 %s] part=%s pass=%d s4=%d s5c=%d ctld=%d m1=%d cl22=%d gly=%.3f ov=%.3f bare=%.3f d=%.3f",
                row["short_tag"], row["panel_part"], row["full994_pass"], row["full994_m2_s4"],
                row["full994_m2_s5c"], row["full994_m2_ctld"], row["full994_m1_n624"],
                row["full994_clash_22A"], row["full994_n624_glyco_ipTM"],
                row["full994_n624_overall_ipTM"], row["full994_bare_overall_ipTM"],
                row["full994_and_gate_delta"],
            )

        # ---- Tier 1a: Part A His6 Holo (top <= 5) ----
        for did in part_a_holo_ids:
            _run_full994_pair_s1(did)

        # ---- Tier 1b: Part B N523-Resistant Screen (all 8) ----
        for did in part_b_ids:
            _run_full994_pair_s1(did)

        # ---- Tier 2a: Clinical full994_n523_only Specificity Assay ----
        top_pass_his6 = select_top_passing_his6(ordered_rows, max_champs=int(args.top_his6_pass))
        top_pass_part_b = select_top_passing_part_b(ordered_rows, max_cands=int(args.top_part_b_pass))
        LOG.info("Top passing Part A His6 (%d): %s | Part B (%d): %s", len(top_pass_his6), top_pass_his6, len(top_pass_part_b), top_pass_part_b)

        n523_targets: list[Mapping[str, Any]] = list(baselines)
        for did in top_pass_his6 + top_pass_part_b:
            n523_targets.append(rows_by_id[did])

        for item in n523_targets:
            did = str(item["design_id"])
            seq = str(item["sequence"])
            b_msa = msa_by_id[did]
            m2_rng = (int(item["m2_start"]), int(item["m2_end"]))
            m1_rng = (int(item["m1_start"]), int(item["m1_end"]))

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
            cp_523, sm_523, _ = rec._run_or_load_af3(runner_p2, cache_dir / "full994_n523_only", jn_523, pl_523)
            geo_523 = score_full994_n523_only_geometry(cp_523, full_bare_atoms, m1_range=m1_rng, m2_range=m2_rng)
            ip_523 = b1.extract_decomposed_fusion_iptms(sm_523, glycan_mode="n624")
            n523_ov = float(ip_523["overall_ipTM"])
            n624_ov = _as_float(item.get("full994_n624_overall_ipTM"), 0.0)
            spec_delta = round(n624_ov - n523_ov, 4)

            if did in rows_by_id:
                rows_by_id[did].update(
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
            n523_spec_rows.append(
                {
                    "design_id": did,
                    "short_tag": str(item.get("short_tag") or did),
                    "panel_part": str(item.get("panel_part") or "baseline_champion"),
                    "parent_backbone_id": str(item["parent_backbone_id"]),
                    "full994_n624_overall_ipTM": n624_ov,
                    "n523_only_overall_ipTM": n523_ov,
                    "n523_only_prot_ipTM": float(ip_523["prot_ipTM"]),
                    "n523_only_m1_glyco_ipTM": float(ip_523["m1_glyco_ipTM"]),
                    "n624_minus_n523_only_delta": spec_delta,
                    **geo_523,
                    "full994_n523_only_cif": str(cp_523),
                }
            )
            LOG.info(
                "[P2-T2a n523_only %s] n624_ov=%.3f n523_ov=%.3f delta=%.3f s4=%d s5c=%d ctld=%d m1_n523=%d",
                item.get("short_tag", did), n624_ov, n523_ov, spec_delta,
                geo_523["n523_only_m2_s4"], geo_523["n523_only_m2_s5c"],
                geo_523["n523_only_m2_ctld"], geo_523["n523_only_m1_n523"],
            )

        # ---- Tier 2b: Intact full994_dual (N523+N624) on top <= 3 passing Part B + best passing 099/052 His6 ----
        dual_ids = list(dict.fromkeys(top_pass_part_b + top_pass_his6))
        LOG.info("Tier 2b intact full994_dual subset (%d): %s", len(dual_ids), dual_ids)

        for did in dual_ids:
            row = rows_by_id[did]
            seq = str(row["sequence"])
            b_msa = msa_by_id[did]
            m2_rng = (int(row["m2_start"]), int(row["m2_end"]))
            m1_rng = (int(row["m1_start"]), int(row["m1_end"]))

            jn_fd = f"{did}_full994_dual_s1".lower()
            pl_fd = b1.build_batch1_af3_json(
                name=jn_fd,
                target_seq=fb_seq,
                target_msa_fields=fb_msa,
                binder_seq=seq,
                binder_msa_fields=b_msa,
                glycan_anchors_1based=(fp.FULL994_N523_POS, fp.FULL994_N624_POS),
                seed=1,
            )
            cp_fd, sm_fd, _ = rec._run_or_load_af3(runner_p2, cache_dir / "full994_dual", jn_fd, pl_fd)
            geo_fd = fp.score_full994_holo_geometry(
                cp_fd, full_bare_atoms, m1_range=m1_rng, m2_range=m2_rng, glycan_mode="dual"
            )
            ip_fd = fp.extract_dual_n523_n624_iptms(sm_fd)
            sel_ok = int(int(geo_fd["m1_n624_gly_c45"]) >= 20 and int(geo_fd["m1_n523_gly_c45"]) == 0)

            row.update(
                {
                    "full994_dual_evaluated": 1,
                    "full994_dual_m2_s4": int(geo_fd["m2_sushi4_c45"]),
                    "full994_dual_m2_s5c": int(geo_fd["m2_sushi5c_c45"]),
                    "full994_dual_m2_ctld": int(geo_fd["m2_ctld_c45"]),
                    "full994_dual_m1_n624": int(geo_fd["m1_n624_gly_c45"]),
                    "full994_dual_m1_n523": int(geo_fd["m1_n523_gly_c45"]),
                    "full994_dual_clash_22A": int(geo_fd["full994_clash_22A"]),
                    "full994_dual_overall_ipTM": float(ip_fd["dual_overall_ipTM"]),
                    "full994_dual_prot_ipTM": float(ip_fd["dual_prot_ipTM"]),
                    "full994_dual_m1_n624_ipTM": float(ip_fd["dual_m1_n624_ipTM"]),
                    "full994_dual_m1_n523_ipTM": float(ip_fd["dual_m1_n523_ipTM"]),
                    "full994_dual_n624_selectivity_ok": sel_ok,
                    "fusion_n523_gly_c45": int(geo_fd["m1_n523_gly_c45"]),
                    "full994_dual_cif": str(cp_fd),
                }
            )
            LOG.info(
                "[P2-T2b dual %s] sel_ok=%d s4=%d s5c=%d ctld=%d m1_n624=%d m1_n523=%d cl22=%d ov=%.3f",
                row["short_tag"], sel_ok, row["full994_dual_m2_s4"], row["full994_dual_m2_s5c"],
                row["full994_dual_m2_ctld"], row["full994_dual_m1_n624"], row["full994_dual_m1_n523"],
                row["full994_dual_clash_22A"], row["full994_dual_overall_ipTM"],
            )

        # ---- Tier 2c: 3-Seed Holo Confirmation on top <= 2 passing His6 champions ----
        LOG.info("Tier 2c 3-seed holo His6 subset (%d): %s", len(top_pass_his6), top_pass_his6)
        for did in top_pass_his6:
            row = rows_by_id[did]
            seq = str(row["sequence"])
            b_msa = msa_by_id[did]
            m2_rng = (int(row["m2_start"]), int(row["m2_end"]))
            m1_rng = (int(row["m1_start"]), int(row["m1_end"]))

            n624_ovs = [float(row["_s1_ip_fn"]["overall_ipTM"])]
            bare_ovs = [float(row["_s1_ip_fb"]["overall_ipTM"])]
            seed_pass_flags = [fpanel.evaluate_full994_seed_dual_geom_ok(row["_s1_geo"])]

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
                cp_fn, sm_fn, _ = rec._run_or_load_af3(runner_p2, cache_dir / "full994_n624", jn_fn, pl_fn)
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
                _, sm_fb, _ = rec._run_or_load_af3(runner_p2, cache_dir / "full994_bare", jn_fb, pl_fb)
                ip_fb = b1.extract_decomposed_fusion_iptms(sm_fb, glycan_mode="bare")

                n624_ovs.append(float(ip_fn["overall_ipTM"]))
                bare_ovs.append(float(ip_fb["overall_ipTM"]))
                seed_pass_flags.append(fpanel.evaluate_full994_seed_dual_geom_ok(geo_fn))

            row["oracle_seed"] = "1,2,3"
            row["n_full994_seeds"] = len(n624_ovs)
            row["full994_n624_overall_3seed_mean"] = round(float(np.mean(n624_ovs)), 4)
            row["full994_n624_overall_3seed_min"] = round(float(min(n624_ovs)), 4)
            row["full994_bare_overall_3seed_mean"] = round(float(np.mean(bare_ovs)), 4)
            row["full994_and_gate_delta_3seed_mean"] = round(
                float(np.mean([a - b for a, b in zip(n624_ovs, bare_ovs)])), 4
            )
            row["full994_3seed_pass_count"] = int(sum(seed_pass_flags))
            LOG.info(
                "[P2-T2c His6-3seed %s] pass=%d/3 n624_mean=%.3f(min=%.3f) bare_mean=%.3f delta_mean=%.3f",
                row["short_tag"], row["full994_3seed_pass_count"], row["full994_n624_overall_3seed_mean"],
                row["full994_n624_overall_3seed_min"], row["full994_bare_overall_3seed_mean"],
                row["full994_and_gate_delta_3seed_mean"],
            )
    finally:
        m1a._release_af3_runner(runner_p2)
        del runner_p2
        gc.collect()

    final_rows = [
        {k: v for k, v in rows_by_id[str(c["design_id"])].items() if not k.startswith("_")}
        for c in panel
    ]
    his6_rows = [r for r in final_rows if str(r["panel_part"]) == "part_a_his6"]
    w10.write_lineage_tsv(run / "wetlab_polish_summary.tsv", final_rows)
    w10.write_lineage_tsv(run / "wetlab_polish_his6.tsv", his6_rows)
    w10.write_lineage_tsv(run / "wetlab_polish_n523_specificity.tsv", n523_spec_rows)
    return 0


def cmd_stage_report(args: argparse.Namespace) -> int:
    """Aggregate summary, His6 table, N523 specificity table, timings, and Argon audits into JSON."""
    run = Path(args.run)
    summ_p = run / "wetlab_polish_summary.tsv"
    his6_p = run / "wetlab_polish_his6.tsv"
    spec_p = run / "wetlab_polish_n523_specificity.tsv"

    rows = gb.read_tsv(summ_p) if summ_p.exists() else []
    his6_rows = gb.read_tsv(his6_p) if his6_p.exists() else []
    spec_rows = gb.read_tsv(spec_p) if spec_p.exists() else []

    cands = [r for r in rows if _as_int(r.get("is_ctl")) == 0]
    ctls = [r for r in rows if _as_int(r.get("is_ctl")) == 1]
    part_a_ok = [r for r in his6_rows if _as_int(r.get("his6_ok")) == 1]
    part_b_ok = [r for r in cands if str(r.get("panel_part")) == "part_b_n523_screen" and _as_int(r.get("full994_pass")) == 1]
    dual_eval = [r for r in cands if _as_int(r.get("full994_dual_evaluated")) == 1]
    dual_sel_ok = [r for r in dual_eval if _as_int(r.get("full994_dual_n624_selectivity_ok")) == 1]
    his6_3seed = [r for r in his6_rows if _as_int(r.get("n_full994_seeds"), 0) >= 3]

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
            "total_rows": len(rows),
            "candidates": len(cands),
            "controls": len(ctls),
            "part_a_his6_total": len(his6_rows),
            "part_a_his6_ok": len(part_a_ok),
            "part_b_full994_pass": len(part_b_ok),
            "n523_specificity_evaluated": len(spec_rows),
            "dual_evaluated": len(dual_eval),
            "dual_n624_selectivity_ok": len(dual_sel_ok),
            "his6_3seed_evaluated": len(his6_3seed),
        },
        "passing_his6_ids": [r["design_id"] for r in part_a_ok],
        "passing_part_b_ids": [r["design_id"] for r in part_b_ok],
        "his6_rows": his6_rows,
        "n523_specificity_rows": spec_rows,
        "summary_rows": rows,
        "argon_audits": audits,
        "timings": timings,
    }
    _write_json(run / "wetlab_polish_report.json", report)
    LOG.info(
        "stage_report DONE: his6_ok=%d/%d, part_b_pass=%d, n523_spec=%d, dual_sel=%d/%d -> %s",
        len(part_a_ok), len(his6_rows), len(part_b_ok), len(spec_rows), len(dual_sel_ok), len(dual_eval),
        run / "wetlab_polish_report.json",
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Wave 10 Wet-Lab Polish: His6 Tag Architecture + N523 Specificity Panel"
    )
    ap.add_argument("--run", default=DEFAULT_RUN_DIR)
    ap.add_argument("--final-panel-tsv", default=DEFAULT_FINAL_PANEL_TSV)
    ap.add_argument("--de-m1a-tsv", default=DEFAULT_DE_M1A_TSV)
    ap.add_argument("--m2-099-ladder-tsv", default=DEFAULT_M2_099_LADDER_TSV)
    ap.add_argument("--m2-052-ladder-tsv", default=DEFAULT_M2_052_LADDER_TSV)
    ap.add_argument("--full-bare-cif", default=DEFAULT_FULL_BARE_CIF)
    ap.add_argument("--full-bare-json", default=DEFAULT_FULL_BARE_JSON)
    ap.add_argument("--gal3c-msa-json", default=DEFAULT_GAL3C_MSA_JSON)
    ap.add_argument("--jax-cache-dir", default=DEFAULT_JAX_CACHE)
    ap.add_argument("--top-his6-holo", type=int, default=5)
    ap.add_argument("--top-his6-pass", type=int, default=2)
    ap.add_argument("--top-part-b-pass", type=int, default=3)
    ap.add_argument("--dry-check", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("dry_check")
    sub.add_parser("stage_polish_gpu")
    sub.add_parser("stage_report")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(name)s] %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    if args.dry_check or args.cmd == "dry_check":
        return cmd_dry_check(args)
    if args.cmd == "stage_polish_gpu":
        return cmd_stage_polish_gpu(args)
    if args.cmd == "stage_report":
        return cmd_stage_report(args)
    raise SystemExit("Specify subcommand: dry_check | stage_polish_gpu | stage_report")


if __name__ == "__main__":
    raise SystemExit(main())
