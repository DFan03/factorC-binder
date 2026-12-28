#!/usr/bin/env python3
"""Wave 10 Head-to-Head Dual-Evolved Heterobivalent Fusion Evaluation Pipeline.

Compares evolved multi-antenna `DE-M1A` (`g08_c03`, `g08_c08`, `ma=2`) against `WT_Gal3C`
across `099_E55Q_R27Q` attenuation rungs (`R0_WT`, `R1_mild`, `R2_mid`) and provisional BB #2
(`052_K64A_S35G`) with winning evolved linkers (`DSASSS` from `DEg7v3`, `GSASNG` from `DEg4v1`),
plus 3 matched ablation controls (`ctl_m1_dead`, `ctl_m2_dead`, `ctl_double_null`).

All sequences are loaded dynamically from repo TSVs (zero hardcoded candidate sequences).
Strictly enforces single live `AF3HotRunner` discipline:
  - Phase 1 (`buckets=(256, 512, 768, 1024)`): `apo`, `homodimer`, `prim_bare`, `prim_n624`,
    `n523_only`, `dual_n523_n624` (`s1` on all 13; `s2, s3` on top `<= 4` `dual_ok` candidates)
    -> explicit runner teardown + `gc.collect()`.
  - Phase 2 (`buckets=(1280, 1536)`): intact proenzyme `full994_n624` (`1536`) + `full994_bare`
    (`1280`) on top `<= 4` ranked candidates (ensuring best `099` and best `052` are included) +
    `ctl_m1_dead` + `ctl_m2_dead`.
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
import n624_wave10_de_m1a as dem1a  # noqa: E402
import n624_wave10_dryrun as w10  # noqa: E402
import n624_wave10_fusion_full994_probe as fp  # noqa: E402
import n624_wave10_m1_a as m1a  # noqa: E402
import n624_wave10_m2_v3b as v3b  # noqa: E402
import n624_wave10_recovery_dryrun as rec  # noqa: E402
from af3_hall import predictor as hall_pred  # noqa: E402
from af3_hall import scoring as hall_score  # noqa: E402

LOG = logging.getLogger("n624_wave10_dual_evolved_fusion")

DEFAULT_RUN_DIR = "<DATA_ROOT>/pd/runs/2026-11-28_n624_wave10_dual_evolved_fusion"
DEFAULT_DE_M1A_TSV = str(REPO_ROOT / "glyco_binders/results/wave10_de_m1a_full/de_m1a_promoted.tsv")
DEFAULT_M2_LADDER_TSV = str(
    REPO_ROOT / "glyco_binders/results/wave10_batch1_fusion_v2/f0_ladder/m2_attenuation_ladder.tsv"
)
DEFAULT_M2_BB2_TSV = str(REPO_ROOT / "glyco_binders/results/wave10_m2_v3b_rescue/m2_v3b_summary.tsv")
DEFAULT_F1_OPT_TSV = str(
    REPO_ROOT / "glyco_binders/results/wave10_batch1_fusion_v2/f1_linker/f1_optimal_linkers.tsv"
)
DEFAULT_F1_DE_TSV = str(
    REPO_ROOT / "glyco_binders/results/wave10_batch1_fusion_dry3/f1_linker/junction_de_trace.tsv"
)
DEFAULT_FULL_BARE_CIF = b1.DEFAULT_FULL_BARE_CIF
DEFAULT_FULL_BARE_JSON = b1.DEFAULT_FULL_BARE_JSON
DEFAULT_GAL3C_MSA_JSON = b1.DEFAULT_GAL3C_MSA_JSON
DEFAULT_JAX_CACHE = b1.DEFAULT_JAX_CACHE

PHASE1_BUCKETS: tuple[int, ...] = (256, 512, 768, 1024)
PHASE2_BUCKETS: tuple[int, ...] = (1280, 1536)


def _as_float(val: Any, default: float = 0.0) -> float:
    return rec._as_float(val, default)


def _as_int(val: Any, default: int = 0) -> int:
    return rec._as_int(val, default)


def _write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def verify_dual_evolved_hygiene(
    seq: str,
    *,
    m2_start: int,
    m2_end: int,
    linker_start: int,
    linker_end: int,
    m1_start: int,
    m1_end: int,
    is_gal3c_7a_ctl: bool = False,
    label: str = "construct",
) -> dict[str, int]:
    """Enforce 0 Cys, 0 sequon, 0 Pro in M2+linker, exact 9 native Gal3C Pros, and intact 7 canonical pocket residues."""
    s = str(seq).strip().upper()
    hyg = w10.count_seq_hygiene(s)
    m2_s = s[m2_start - 1 : m2_end]
    lnk_s = s[linker_start - 1 : linker_end]
    m1_s = s[m1_start - 1 : m1_end]

    if hyg["cys_cnt"] != 0:
        raise ValueError(f"{label}: contains {hyg['cys_cnt']} Cys (0 required)")
    if hyg["sequon_cnt"] != 0:
        raise ValueError(f"{label}: contains {hyg['sequon_cnt']} N-X-S/T sequon(s) (0 required)")
    m2_pro = m2_s.count("P")
    lnk_pro = lnk_s.count("P")
    if m2_pro != 0 or lnk_pro != 0:
        raise ValueError(f"{label}: contains Pro in M2 ({m2_pro}) or linker ({lnk_pro}); 0 required")
    if len(m1_s) != len(cs.GAL3C_C173S_SEQ):
        raise ValueError(f"{label}: M1 length {len(m1_s)} != {len(cs.GAL3C_C173S_SEQ)}")
    m1_pro_idx = {i for i, ch in enumerate(m1_s) if ch == "P"}
    if m1_pro_idx != set(b1.GAL3C_NATIVE_PRO_IDX0):
        raise ValueError(
            f"{label}: M1 Pro indices {sorted(m1_pro_idx)} != native {sorted(b1.GAL3C_NATIVE_PRO_IDX0)}"
        )
    if not is_gal3c_7a_ctl:
        bad_p = [
            f"{cs.GAL3C_C173S_SEQ[i]}{i + 1}{m1_s[i]}"
            for i in dem1a.GAL3C_CANONICAL_7_POCKET_IDX0
            if m1_s[i] != cs.GAL3C_C173S_SEQ[i]
        ]
        if bad_p:
            raise ValueError(f"{label}: canonical 7 Gal3C pocket mutated: {','.join(bad_p)}")
    return {
        "cys_cnt": int(hyg["cys_cnt"]),
        "pro_cnt": int(hyg["pro_cnt"]),
        "sequon_cnt": int(hyg["sequon_cnt"]),
        "m2_pro_cnt": int(m2_pro),
        "linker_pro_cnt": int(lnk_pro),
        "canonical_7_pocket_ok": int(not is_gal3c_7a_ctl),
    }


def build_dual_evolved_chimeric_msa(
    gal3c_msa_json: Path | Mapping[str, Any],
    *,
    full_fusion_seq: str,
    m1_start_1based: int,
    m1_end_1based: int,
    is_gal3c_7a_ctl: bool = False,
    min_homolog_seqs: int = 5,
) -> tuple[str, str, list[Any]]:
    """Build chimeric `(unpairedMsa, "", [])` masking ALL Gal3C positions mutated vs WT (DE outer-groove + ±3 aa junctions + optional 7A)."""
    if isinstance(gal3c_msa_json, (str, Path)):
        payload = json.loads(Path(gal3c_msa_json).read_text(encoding="utf-8"))
    else:
        payload = dict(gal3c_msa_json)
    prot = next(
        (e["protein"] for e in (payload.get("sequences") or []) if isinstance(e, Mapping) and "protein" in e),
        None,
    )
    if prot is None:
        raise ValueError("Missing protein entry in Gal3C MSA JSON")
    raw_unp = str(prot.get("unpairedMsa") or "")
    n_seqs = len(hall_pred.parse_a3m(raw_unp))
    if n_seqs < int(min_homolog_seqs):
        raise ValueError(f"Gal3C MSA has only {n_seqs} sequences (< {min_homolog_seqs}); refusing single-seq")

    fseq = str(full_fusion_seq).strip().upper()
    s1, e1 = int(m1_start_1based), int(m1_end_1based)
    actual_m1 = fseq[s1 - 1 : e1]
    wt_gal = cs.GAL3C_C173S_SEQ
    if len(actual_m1) != len(wt_gal):
        raise ValueError(f"M1 slice length {len(actual_m1)} != {len(wt_gal)}")

    mask_cols = {i for i, (a, b) in enumerate(zip(wt_gal, actual_m1)) if a != b}
    if is_gal3c_7a_ctl:
        mask_cols |= set(dem1a.GAL3C_CANONICAL_7_POCKET_IDX0)

    masked_unp = dem1a._mask_gal3c_a3m_for_candidate(raw_unp, actual_m1, sorted(mask_cols))
    unp_pad = b1.pad_a3m_for_chimeric_fusion(
        masked_unp,
        full_fusion_seq=fseq,
        m1_start_1based=s1,
        m1_end_1based=e1,
    )
    # Strip pairedMsa & templates unconditionally to prevent spurious cross-species Gal3C<->Factor C pairing.
    return unp_pad, "", []


def _extract_linker_and_junctions(rows: Sequence[Mapping[str, Any]], *, target_linker: str, target_tag: str) -> dict[str, str]:
    hit = next(
        (
            r
            for r in rows
            if str(r.get("design_id") or "").strip().endswith(f"__{target_tag}")
            or str(r.get("linker_seq") or "").strip().upper() == target_linker.upper()
        ),
        None,
    )
    if hit is None:
        raise KeyError(f"Could not locate linker {target_linker!r} / {target_tag!r} in TSV")
    lnk = str(hit.get("linker_seq") or "").strip().upper()
    m2_ev = str(hit.get("m2_evolved_seq") or "").strip().upper()
    if not m2_ev:
        seq = str(hit["sequence"]).strip().upper()
        m2_ev = seq[int(hit["m2_start"]) - 1 : int(hit["m2_end"])]
    m1_ev = str(hit.get("m1_seq") or "").strip().upper()
    if not m1_ev:
        seq = str(hit["sequence"]).strip().upper()
        m1_ev = seq[int(hit["m1_start"]) - 1 : int(hit["m1_end"])]
    return {
        "linker_id": str(hit.get("linker_id") or f"L{len(lnk)}_{lnk}"),
        "linker_seq": lnk,
        "m2_c3": m2_ev[-3:],
        "m1_n3": m1_ev[:3],
        "source_design_id": str(hit.get("design_id") or target_tag),
    }


def _assemble_panel_construct(
    *,
    design_id: str,
    short_tag: str,
    m2_bb: str,
    m2_rung: str,
    m2_seq: str,
    m1_tag: str,
    m1_seq: str,
    linker_id: str,
    linker_seq: str,
    m2_c3_override: str | None = None,
    m1_n3_override: str | None = None,
    is_ctl: int = 0,
    control_type: str = "",
    is_gal3c_7a_ctl: int = 0,
) -> dict[str, Any]:
    m2_u = str(m2_seq).strip().upper()
    m1_u = str(m1_seq).strip().upper()
    lnk_u = str(linker_seq).strip().upper()
    if m2_c3_override is not None:
        m2_u = m2_u[:-3] + str(m2_c3_override).strip().upper()
    if m1_n3_override is not None:
        m1_u = str(m1_n3_override).strip().upper() + m1_u[3:]

    full_seq = m2_u + lnk_u + m1_u
    m2_s, m2_e = 1, len(m2_u)
    lnk_s, lnk_e = m2_e + 1, m2_e + len(lnk_u)
    m1_s, m1_e = lnk_e + 1, lnk_e + len(m1_u)
    hyg = verify_dual_evolved_hygiene(
        full_seq,
        m2_start=m2_s,
        m2_end=m2_e,
        linker_start=lnk_s,
        linker_end=lnk_e,
        m1_start=m1_s,
        m1_end=m1_e,
        is_gal3c_7a_ctl=bool(is_gal3c_7a_ctl),
        label=design_id,
    )
    tok = fp.compute_full994_token_budget(len(full_seq))
    return {
        "design_id": design_id,
        "short_tag": short_tag,
        "parent_backbone_id": m2_bb,
        "parent_wt_id": f"{m2_bb}_{m2_rung}__{m1_tag}",
        "sequence_track": "dual_evolved_ctl" if is_ctl else "wt_lectin_dual_evolved_fusion",
        "ladder_rung": m2_rung,
        "m1_variant": m1_tag,
        "m2_variant": f"{m2_bb}_{m2_rung}",
        "linker_id": linker_id,
        "linker_seq": lnk_u,
        "linker_len": len(lnk_u),
        "topology": "M2-Linker-M1",
        "best_fusion_term": "C",
        "sequence": full_seq,
        "m2_seq": m2_u,
        "m1_seq": m1_u,
        "m2_start": m2_s,
        "m2_end": m2_e,
        "linker_start": lnk_s,
        "linker_end": lnk_e,
        "m1_start": m1_s,
        "m1_end": m1_e,
        "binder_len": len(full_seq),
        "is_ctl": int(is_ctl),
        "control_type": str(control_type),
        "is_gal3c_7a_ctl": int(is_gal3c_7a_ctl),
        **hyg,
        **tok,
    }


def build_dual_evolved_panel(
    *,
    de_m1a_tsv: Path,
    m2_ladder_tsv: Path,
    m2_bb2_tsv: Path,
    f1_opt_tsv: Path,
    f1_de_tsv: Path,
) -> list[dict[str, Any]]:
    """Dynamically assemble the 10-candidate + 3-control dual-evolved heterobivalent fusion panel."""
    m1_rows = gb.read_tsv(Path(de_m1a_tsv))
    lad_rows = gb.read_tsv(Path(m2_ladder_tsv))
    bb2_rows = gb.read_tsv(Path(m2_bb2_tsv))
    opt_rows = gb.read_tsv(Path(f1_opt_tsv))
    de_rows = gb.read_tsv(Path(f1_de_tsv))

    def _find_m1(sub: str, *, fallback_seq: str | None = None) -> str:
        r = next((x for x in m1_rows if sub in str(x.get("design_id") or "")), None)
        if r is not None and str(r.get("sequence") or "").strip():
            return str(r["sequence"]).strip().upper()
        if fallback_seq is not None:
            return fallback_seq
        raise KeyError(f"Missing M1 variant {sub!r} in {de_m1a_tsv}")

    m1_wt = _find_m1("WT_LECTIN-Gal3C-C173S", fallback_seq=cs.GAL3C_C173S_SEQ)
    m1_c03 = _find_m1("WT_LECTIN-Gal3C-DE_g08_c03")
    m1_c08 = _find_m1("WT_LECTIN-Gal3C-DE_g08_c08")
    m1_7a = m1a.GAL3C_C173S_7A_SEQ

    def _find_rung(rung: str) -> str:
        r = next((x for x in lad_rows if str(x.get("ladder_rung") or "").strip() == rung), None)
        if r is None or not str(r.get("sequence") or "").strip():
            raise KeyError(f"Missing M2 ladder rung {rung!r} in {m2_ladder_tsv}")
        return str(r["sequence"]).strip().upper()

    m2_099_r0 = _find_rung("R0_WT")
    m2_099_r1 = _find_rung("R1_mild")
    m2_099_r2 = _find_rung("R2_mid")
    m2_099_r5 = _find_rung("R5_ctl")

    bb2_hit = next(
        (x for x in bb2_rows if str(x.get("design_id") or "").strip() == "v3b_s4s5_052_sa_s10_1_K64A_S35G"),
        None,
    )
    if bb2_hit is None or not str(bb2_hit.get("sequence") or "").strip():
        raise KeyError(f"Missing v3b_s4s5_052_sa_s10_1_K64A_S35G in {m2_bb2_tsv}")
    m2_052 = str(bb2_hit["sequence"]).strip().upper()

    lnk_dsasss = _extract_linker_and_junctions(opt_rows, target_linker="DSASSS", target_tag="DEg7v3")
    lnk_gsasng = _extract_linker_and_junctions(de_rows, target_linker="GSASNG", target_tag="DEg4v1")

    panel: list[dict[str, Any]] = [
        # 1-3: 099_R2_mid x DSASSS x {WT_Gal3C, g08_c03, g08_c08}
        _assemble_panel_construct(
            design_id="WT_LECTIN-Gal3C-WT__099_R2__DSASSS",
            short_tag="099R2_DSASSS_WT",
            m2_bb="v3b_s4s5_099", m2_rung="R2_mid", m2_seq=m2_099_r2,
            m1_tag="WT_Gal3C", m1_seq=m1_wt,
            linker_id=lnk_dsasss["linker_id"], linker_seq=lnk_dsasss["linker_seq"],
            m2_c3_override=lnk_dsasss["m2_c3"], m1_n3_override=lnk_dsasss["m1_n3"],
        ),
        _assemble_panel_construct(
            design_id="WT_LECTIN-Gal3C-DEg08c03__099_R2__DSASSS",
            short_tag="099R2_DSASSS_c03",
            m2_bb="v3b_s4s5_099", m2_rung="R2_mid", m2_seq=m2_099_r2,
            m1_tag="g08_c03", m1_seq=m1_c03,
            linker_id=lnk_dsasss["linker_id"], linker_seq=lnk_dsasss["linker_seq"],
            m2_c3_override=lnk_dsasss["m2_c3"], m1_n3_override=lnk_dsasss["m1_n3"],
        ),
        _assemble_panel_construct(
            design_id="WT_LECTIN-Gal3C-DEg08c08__099_R2__DSASSS",
            short_tag="099R2_DSASSS_c08",
            m2_bb="v3b_s4s5_099", m2_rung="R2_mid", m2_seq=m2_099_r2,
            m1_tag="g08_c08", m1_seq=m1_c08,
            linker_id=lnk_dsasss["linker_id"], linker_seq=lnk_dsasss["linker_seq"],
            m2_c3_override=lnk_dsasss["m2_c3"], m1_n3_override=lnk_dsasss["m1_n3"],
        ),
        # 4-5: 099_R1_mild x DSASSS x {WT_Gal3C, g08_c03}
        _assemble_panel_construct(
            design_id="WT_LECTIN-Gal3C-WT__099_R1__DSASSS",
            short_tag="099R1_DSASSS_WT",
            m2_bb="v3b_s4s5_099", m2_rung="R1_mild", m2_seq=m2_099_r1,
            m1_tag="WT_Gal3C", m1_seq=m1_wt,
            linker_id=lnk_dsasss["linker_id"], linker_seq=lnk_dsasss["linker_seq"],
            m2_c3_override=lnk_dsasss["m2_c3"], m1_n3_override=lnk_dsasss["m1_n3"],
        ),
        _assemble_panel_construct(
            design_id="WT_LECTIN-Gal3C-DEg08c03__099_R1__DSASSS",
            short_tag="099R1_DSASSS_c03",
            m2_bb="v3b_s4s5_099", m2_rung="R1_mild", m2_seq=m2_099_r1,
            m1_tag="g08_c03", m1_seq=m1_c03,
            linker_id=lnk_dsasss["linker_id"], linker_seq=lnk_dsasss["linker_seq"],
            m2_c3_override=lnk_dsasss["m2_c3"], m1_n3_override=lnk_dsasss["m1_n3"],
        ),
        # 6: 099_R0_WT x DSASSS x {g08_c03}
        _assemble_panel_construct(
            design_id="WT_LECTIN-Gal3C-DEg08c03__099_R0__DSASSS",
            short_tag="099R0_DSASSS_c03",
            m2_bb="v3b_s4s5_099", m2_rung="R0_WT", m2_seq=m2_099_r0,
            m1_tag="g08_c03", m1_seq=m1_c03,
            linker_id=lnk_dsasss["linker_id"], linker_seq=lnk_dsasss["linker_seq"],
            m2_c3_override=lnk_dsasss["m2_c3"], m1_n3_override=lnk_dsasss["m1_n3"],
        ),
        # 7-8: 099_R2_mid x GSASNG x {WT_Gal3C, g08_c03}
        _assemble_panel_construct(
            design_id="WT_LECTIN-Gal3C-WT__099_R2__GSASNG",
            short_tag="099R2_GSASNG_WT",
            m2_bb="v3b_s4s5_099", m2_rung="R2_mid", m2_seq=m2_099_r2,
            m1_tag="WT_Gal3C", m1_seq=m1_wt,
            linker_id=lnk_gsasng["linker_id"], linker_seq=lnk_gsasng["linker_seq"],
            m2_c3_override=lnk_gsasng["m2_c3"], m1_n3_override=lnk_gsasng["m1_n3"],
        ),
        _assemble_panel_construct(
            design_id="WT_LECTIN-Gal3C-DEg08c03__099_R2__GSASNG",
            short_tag="099R2_GSASNG_c03",
            m2_bb="v3b_s4s5_099", m2_rung="R2_mid", m2_seq=m2_099_r2,
            m1_tag="g08_c03", m1_seq=m1_c03,
            linker_id=lnk_gsasng["linker_id"], linker_seq=lnk_gsasng["linker_seq"],
            m2_c3_override=lnk_gsasng["m2_c3"], m1_n3_override=lnk_gsasng["m1_n3"],
        ),
        # 9-10: Provisional BB #2 052_K64A_S35G x {DSASSS, GSASNG} x g08_c03 (plain 052 C-term, zero 099 M2 junction transfer!)
        _assemble_panel_construct(
            design_id="WT_LECTIN-Gal3C-DEg08c03__052_K64A_S35G__DSASSS",
            short_tag="052_DSASSS_c03",
            m2_bb="v3b_s4s5_052", m2_rung="R0_WT", m2_seq=m2_052,
            m1_tag="g08_c03", m1_seq=m1_c03,
            linker_id=lnk_dsasss["linker_id"], linker_seq=lnk_dsasss["linker_seq"],
            m2_c3_override=None, m1_n3_override=None,
        ),
        _assemble_panel_construct(
            design_id="WT_LECTIN-Gal3C-DEg08c03__052_K64A_S35G__GSASNG",
            short_tag="052_GSASNG_c03",
            m2_bb="v3b_s4s5_052", m2_rung="R0_WT", m2_seq=m2_052,
            m1_tag="g08_c03", m1_seq=m1_c03,
            linker_id=lnk_gsasng["linker_id"], linker_seq=lnk_gsasng["linker_seq"],
            m2_c3_override=None, m1_n3_override=None,
        ),
        # 11-13: 3 Matched Controls on 099_R2_mid x DSASSS x g08_c03
        _assemble_panel_construct(
            design_id="WT_LECTIN-Gal3C-7A__099_R2__DSASSS_ctl_m1_dead",
            short_tag="ctl_m1_dead",
            m2_bb="v3b_s4s5_099", m2_rung="R2_mid", m2_seq=m2_099_r2,
            m1_tag="Gal3C_7A", m1_seq=m1_7a,
            linker_id=lnk_dsasss["linker_id"], linker_seq=lnk_dsasss["linker_seq"],
            m2_c3_override=lnk_dsasss["m2_c3"], m1_n3_override=lnk_dsasss["m1_n3"],
            is_ctl=1, control_type="arm_ablation_m1", is_gal3c_7a_ctl=1,
        ),
        _assemble_panel_construct(
            design_id="WT_LECTIN-Gal3C-DEg08c03__099_R5__DSASSS_ctl_m2_dead",
            short_tag="ctl_m2_dead",
            m2_bb="v3b_s4s5_099", m2_rung="R5_ctl", m2_seq=m2_099_r5,
            m1_tag="g08_c03", m1_seq=m1_c03,
            linker_id=lnk_dsasss["linker_id"], linker_seq=lnk_dsasss["linker_seq"],
            m2_c3_override=None, m1_n3_override=lnk_dsasss["m1_n3"],
            is_ctl=1, control_type="arm_ablation_m2", is_gal3c_7a_ctl=0,
        ),
        _assemble_panel_construct(
            design_id="WT_LECTIN-Gal3C-7A__099_R5__DSASSS_ctl_double_null",
            short_tag="ctl_double_null",
            m2_bb="v3b_s4s5_099", m2_rung="R5_ctl", m2_seq=m2_099_r5,
            m1_tag="Gal3C_7A", m1_seq=m1_7a,
            linker_id=lnk_dsasss["linker_id"], linker_seq=lnk_dsasss["linker_seq"],
            m2_c3_override=None, m1_n3_override=lnk_dsasss["m1_n3"],
            is_ctl=1, control_type="double_null_ctl", is_gal3c_7a_ctl=1,
        ),
    ]
    return panel


def select_phase2_full994_subset(rows: Sequence[Mapping[str, Any]], *, max_cands: int = 4) -> list[str]:
    """Select top `<= max_cands` ranked non-control candidates (guaranteeing best 099 and best 052) + `ctl_m1_dead` + `ctl_m2_dead`."""
    cands = [r for r in rows if _as_int(r.get("is_ctl")) == 0]

    def _rank(r: Mapping[str, Any]) -> tuple[Any, ...]:
        return (
            -_as_int(r.get("dual_engagement_ok"), 0),
            -int(_as_int(r.get("full_bare_clash_3A"), 999) == 0),
            -_as_int(r.get("apo_noncollapse_ok"), 0),
            -_as_float(r.get("dual_iptm"), 0.0),
            -_as_float(r.get("prim_n624_m1_glyco_ipTM"), 0.0),
            str(r.get("design_id") or ""),
        )

    cands_sorted = sorted(cands, key=_rank)
    picked_ids: list[str] = []
    # Guarantee best 099 and best 052 are represented
    for bb_tag in ("v3b_s4s5_099", "v3b_s4s5_052"):
        best_bb = next((r for r in cands_sorted if str(r.get("parent_backbone_id") or "") == bb_tag), None)
        if best_bb is not None and best_bb["design_id"] not in picked_ids and len(picked_ids) < int(max_cands):
            picked_ids.append(str(best_bb["design_id"]))
    for r in cands_sorted:
        if len(picked_ids) >= int(max_cands):
            break
        if r["design_id"] not in picked_ids:
            picked_ids.append(str(r["design_id"]))

    # Always include matched M1-ablation and M2-ablation controls
    for ctype in ("arm_ablation_m1", "arm_ablation_m2"):
        ctl = next((r for r in rows if str(r.get("control_type") or "") == ctype), None)
        if ctl is not None and ctl["design_id"] not in picked_ids:
            picked_ids.append(str(ctl["design_id"]))
    return picked_ids


def evaluate_dual_evolved_full994_pass(row: Mapping[str, Any]) -> int:
    """Hard intact-proenzyme pass gate on `full994_n624`."""
    if _as_int(row.get("is_ctl")) == 1 or str(row.get("control_type") or "").strip():
        return 0
    if row.get("full994_n624_glyco_ipTM") in (None, ""):
        return 0
    return int(
        _as_int(row.get("full994_m2_s4")) >= 10
        and _as_int(row.get("full994_m2_s5c")) >= 6
        and _as_int(row.get("full994_m2_ctld"), 999) == 0
        and _as_int(row.get("full994_m1_n624")) >= 15
        and _as_int(row.get("full994_clash_22A"), 999) == 0
        and _as_float(row.get("full994_n624_glyco_ipTM")) >= 0.30
        and _as_int(row.get("cys_cnt"), 1) == 0
        and _as_int(row.get("sequon_cnt"), 1) == 0
        and _as_int(row.get("m2_pro_cnt"), 1) == 0
        and _as_int(row.get("linker_pro_cnt"), 1) == 0
    )


def cmd_dry_check(args: argparse.Namespace) -> int:
    """CPU-only verification of dynamic 13-construct panel, hygiene, and <= 1536 full994 token budgets."""
    print("=== Wave 10 Dual-Evolved Heterobivalent Fusion Dry-Run Check ===")
    panel = build_dual_evolved_panel(
        de_m1a_tsv=Path(args.de_m1a_tsv),
        m2_ladder_tsv=Path(args.m2_ladder_tsv),
        m2_bb2_tsv=Path(args.m2_bb2_tsv),
        f1_opt_tsv=Path(args.f1_opt_tsv),
        f1_de_tsv=Path(args.f1_de_tsv),
    )
    n_cands = sum(1 for c in panel if int(c["is_ctl"]) == 0)
    n_ctls = sum(1 for c in panel if int(c["is_ctl"]) == 1)
    assert n_cands == 10 and n_ctls == 3, f"Expected 10 cands + 3 ctls, got {n_cands} + {n_ctls}"
    max_n624 = max(int(c["full994_n624_tokens"]) for c in panel)
    max_dual = max(int(c["full994_dual_tokens"]) for c in panel)
    print(f"  [Panel] total={len(panel)} ({n_cands} candidates + {n_ctls} controls)")
    print(f"  [Token Budgets] max full994_n624={max_n624} <= 1536, max full994_dual={max_dual} <= 1536")
    for c in panel:
        print(
            f"    - {c['short_tag']:20s} | {c['design_id']} | len={c['binder_len']} "
            f"| n624_tok={c['full994_n624_tokens']} | ctl={c['control_type'] or 'cand'}"
        )
    print("DRY CHECK PASSED")
    return 0


def cmd_stage_eval_gpu(args: argparse.Namespace) -> int:
    """Two-phase single-runner GPU evaluation (`Phase 1` sub-module screen -> teardown -> `Phase 2` full994)."""
    run = Path(args.run)
    cache_dir = run / "af3_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    panel = build_dual_evolved_panel(
        de_m1a_tsv=Path(args.de_m1a_tsv),
        m2_ladder_tsv=Path(args.m2_ladder_tsv),
        m2_bb2_tsv=Path(args.m2_bb2_tsv),
        f1_opt_tsv=Path(args.f1_opt_tsv),
        f1_de_tsv=Path(args.f1_de_tsv),
    )
    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    tgts = v3b._load_arm_targets(Path(args.full_bare_json), b1.ARM_V3B)
    prim_seq = tgts["primary_seq"]
    prim_msa = (tgts["primary_msa"][0], "", [])
    ctld_seq = tgts["ctld_seq"]
    ctld_msa = (tgts["ctld_msa"][0], "", [])
    fb_seq, fb_msa = fp._load_full_bare_target(Path(args.full_bare_json))
    gal3c_payload = json.loads(Path(args.gal3c_msa_json).read_text(encoding="utf-8"))

    # Precompute & verify chimeric MSAs (pairedMsa == "" & templates == [] ALWAYS)
    msa_by_id: dict[str, tuple[str, str, list[Any]]] = {}
    for c in panel:
        b_msa = build_dual_evolved_chimeric_msa(
            gal3c_payload,
            full_fusion_seq=c["sequence"],
            m1_start_1based=int(c["m1_start"]),
            m1_end_1based=int(c["m1_end"]),
            is_gal3c_7a_ctl=bool(int(c["is_gal3c_7a_ctl"])),
        )
        assert b_msa[1] == "" and b_msa[2] == []
        msa_by_id[c["design_id"]] = b_msa

    # ---------------- Phase 1: Sub-module Evaluation (buckets 256, 512, 768, 1024) ----------------
    runner_p1 = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=PHASE1_BUCKETS,
    )
    rows_by_id: dict[str, dict[str, Any]] = {}
    try:
        for c in panel:
            did = str(c["design_id"])
            seq = str(c["sequence"])
            b_msa = msa_by_id[did]
            m2_rng = (int(c["m2_start"]), int(c["m2_end"]))
            lnk_rng = (int(c["linker_start"]), int(c["linker_end"]))
            m1_rng = (int(c["m1_start"]), int(c["m1_end"]))

            # 1) Apo monomer (bucket 256)
            jn_apo = f"{did}_apo_s1".lower()
            pl_apo = b1.build_batch1_af3_json(
                name=jn_apo, target_seq=None, target_msa_fields=None,
                binder_seq=seq, binder_msa_fields=b_msa, seed=1,
            )
            cp_apo, _, cf_apo = rec._run_or_load_af3(runner_p1, cache_dir / "apo", jn_apo, pl_apo)
            apo_m = cs.compute_apo_intra_domain_contacts(cp_apo, m2_range=m2_rng, m1_range=m1_rng)
            apo_m1_plddt = b1.compute_span_plddt(cf_apo, cp_apo, chain_id="B", res_range=m1_rng)
            apo_m2_plddt = b1.compute_span_plddt(cf_apo, cp_apo, chain_id="B", res_range=m2_rng)
            apo_plddt = round(100.0 * float(hall_score.compute_plddt(cf_apo, chain_id="B")), 2)

            # 2) Homodimer (bucket 512)
            jn_hd = f"{did}_homodimer_s1".lower()
            pl_hd = b1.build_batch1_af3_json(
                name=jn_hd, target_seq=None, target_msa_fields=None,
                binder_seq=seq, binder_msa_fields=b_msa, homodimer=True, seed=1,
            )
            _, sm_hd, _ = rec._run_or_load_af3(runner_p1, cache_dir / "homodimer", jn_hd, pl_hd)
            hd_iptm = round(float(sm_hd.get("iptm") or 0.0), 4)

            # 3) Primary bare 549..726 (bucket 512)
            jn_pb = f"{did}_prim_bare_s1".lower()
            pl_pb = b1.build_batch1_af3_json(
                name=jn_pb, target_seq=prim_seq, target_msa_fields=prim_msa,
                binder_seq=seq, binder_msa_fields=b_msa, glycan_anchors_1based=(), seed=1,
            )
            cp_pb, sm_pb, cf_pb = rec._run_or_load_af3(runner_p1, cache_dir / "prim_bare", jn_pb, pl_pb)
            sc_pb = b1.score_batch1_fusion_complex(
                cif_path=cp_pb, summary=sm_pb, confidences=cf_pb, active_arm=b1.ARM_V3B,
                target_fb_start=int(tgts["primary_fb_start"]), glycan_mode="bare",
                m2_range=m2_rng, m1_range=m1_rng, linker_range=lnk_rng, full_bare_atoms=full_bare_atoms,
            )

            # 4) Primary N624 549..726 + A3G3F (bucket 768)
            jn_pn = f"{did}_prim_n624_s1".lower()
            pl_pn = b1.build_batch1_af3_json(
                name=jn_pn, target_seq=prim_seq, target_msa_fields=prim_msa,
                binder_seq=seq, binder_msa_fields=b_msa,
                glycan_anchors_1based=(int(tgts["primary_n624_pos"]),), seed=1,
            )
            cp_pn, sm_pn, cf_pn = rec._run_or_load_af3(runner_p1, cache_dir / "prim_n624", jn_pn, pl_pn)
            sc_pn = b1.score_batch1_fusion_complex(
                cif_path=cp_pn, summary=sm_pn, confidences=cf_pn, active_arm=b1.ARM_V3B,
                target_fb_start=int(tgts["primary_fb_start"]), glycan_mode="n624",
                m2_range=m2_rng, m1_range=m1_rng, linker_range=lnk_rng, full_bare_atoms=full_bare_atoms,
                n624_local_anchor=int(tgts["primary_n624_pos"]),
            )

            # 5) N523-only off-target 411..726 + N523 A3G3F (bucket 768)
            jn_523 = f"{did}_n523_only_s1".lower()
            pl_523 = b1.build_batch1_af3_json(
                name=jn_523, target_seq=ctld_seq, target_msa_fields=ctld_msa,
                binder_seq=seq, binder_msa_fields=b_msa,
                glycan_anchors_1based=(int(v3b.CTLDS4S5_316_N523_POS),), seed=1,
            )
            cp_523, sm_523, cf_523 = rec._run_or_load_af3(runner_p1, cache_dir / "n523_only", jn_523, pl_523)
            sc_523 = b1.score_batch1_fusion_complex(
                cif_path=cp_523, summary=sm_523, confidences=cf_523, active_arm=b1.ARM_V3B,
                target_fb_start=int(tgts["ctld_fb_start"]), glycan_mode="n523_only",
                m2_range=m2_rng, m1_range=m1_rng, linker_range=lnk_rng, full_bare_atoms=full_bare_atoms,
            )

            # 6) Dual N523+N624 411..726 seed=1 (bucket 1024)
            jn_d1 = f"{did}_dual_s1".lower()
            pl_d1 = b1.build_batch1_af3_json(
                name=jn_d1, target_seq=ctld_seq, target_msa_fields=ctld_msa,
                binder_seq=seq, binder_msa_fields=b_msa,
                glycan_anchors_1based=(int(v3b.CTLDS4S5_316_N523_POS), int(v3b.CTLDS4S5_316_N624_POS)), seed=1,
            )
            cp_d1, sm_d1, cf_d1 = rec._run_or_load_af3(runner_p1, cache_dir / "dual", jn_d1, pl_d1)
            sc_d1 = b1.score_batch1_fusion_complex(
                cif_path=cp_d1, summary=sm_d1, confidences=cf_d1, active_arm=b1.ARM_V3B,
                target_fb_start=int(tgts["ctld_fb_start"]), glycan_mode="dual",
                m2_range=m2_rng, m1_range=m1_rng, linker_range=lnk_rng, full_bare_atoms=full_bare_atoms,
                n624_local_anchor=int(v3b.CTLDS4S5_316_N624_POS),
            )

            row = {
                **w10.make_lineage_fields(
                    module_role="FUSION_DUAL_EVOLVED",
                    parent_backbone_id=str(c["parent_backbone_id"]),
                    sequence_track=str(c["sequence_track"]),
                    parent_wt_id=str(c["parent_wt_id"]),
                    ladder_rung=str(c["ladder_rung"]),
                    mutation_set=f"{c['m1_variant']}+{c['linker_seq']}",
                    linker_id=str(c["linker_id"]),
                    oracle_seed="1",
                    seq=seq,
                ),
                **{k: c[k] for k in ("design_id", "short_tag", "m1_variant", "m2_variant", "linker_seq", "linker_len", "topology", "best_fusion_term", "binder_len", "m2_start", "m2_end", "linker_start", "linker_end", "m1_start", "m1_end", "is_ctl", "control_type", "is_gal3c_7a_ctl", "m2_pro_cnt", "linker_pro_cnt", "canonical_7_pocket_ok", "full994_n624_tokens", "full994_dual_tokens")},
                "sequence": seq,
                "active_arm": b1.ARM_V3B,
                **apo_m,
                "apo_pLDDT": apo_plddt,
                "apo_m1_pLDDT": apo_m1_plddt,
                "apo_m2_pLDDT": apo_m2_plddt,
                "homodimer_ipTM": hd_iptm,
                "bare_prot_ipTM": sc_pb["prot_ipTM"],
                "bare_m1_prot_ipTM": sc_pb["m1_prot_ipTM"],
                "bare_m1_prot_c45": sc_pb["m1_prot_c45"],
                "bare_m2_s4s5_c45": sc_pb["m2_s4s5_c45"],
                "prim_n624_prot_ipTM": sc_pn["prot_ipTM"],
                "prim_n624_m1_glyco_ipTM": sc_pn["m1_glyco_ipTM"],
                "prim_n624_m1_c45": sc_pn["m1_n624_gly_c45"],
                "prim_n624_m2_s4s5_c45": sc_pn["m2_s4s5_c45"],
                "prim_n624_clash_3A": sc_pn["full_bare_clash_3A"],
                "n523_only_gly_c45": sc_523["fusion_n523_gly_c45"],
                "n_dual_seeds": 1,
                "dual_iptm": sc_d1["dual_iptm"],
                "dual_iptm_mean": sc_d1["dual_iptm"],
                "dual_prot_ipTM": sc_d1["prot_ipTM"],
                "dual_m1_glyco_ipTM": sc_d1["m1_glyco_ipTM"],
                "m1_glyco_delta": round(float(sc_d1["m1_glyco_ipTM"]) - float(sc_pb["m1_prot_ipTM"]), 4),
                "m2_sushi4_c45": sc_d1["m2_sushi4_c45"],
                "m2_sushi5c_c45": sc_d1["m2_sushi5c_c45"],
                "m2_s4s5_c45": sc_d1["m2_s4s5_c45"],
                "m2_ctld_c45": sc_d1["m2_ctld_c45"],
                "m1_ctld_c45": sc_d1["m1_ctld_c45"],
                "fusion_ctld_c45": sc_d1["fusion_ctld_c45"],
                "m1_n624_gly_c45": sc_d1["m1_n624_gly_c45"],
                "fusion_n523_gly_c45": sc_d1["fusion_n523_gly_c45"],
                "full_bare_clash_3A": max(sc_d1["full_bare_clash_3A"], sc_pn["full_bare_clash_3A"]),
                "stretch_frac": sc_d1["stretch_frac"],
                "binder_pLDDT": sc_d1["binder_pLDDT"],
                "m1_pLDDT": sc_d1["m1_pLDDT"],
                "m2_pLDDT": sc_d1["m2_pLDDT"],
                "dual_engagement_ok": sc_d1["dual_engagement_ok"],
                # Phase 2 full994 columns (filled for selected subset)
                "full994_evaluated": 0,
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
                "full994_pass": 0,
                "dual_cif_s1": str(cp_d1),
                "prim_n624_cif": str(cp_pn),
                "apo_cif": str(cp_apo),
                "full994_n624_cif": "",
                "full994_bare_cif": "",
                "_d_res": [sc_d1],
            }
            rows_by_id[did] = row
            LOG.info(
                "[P1 %s] dual_ok=%d dual_ip=%.3f prim_gly=%.3f m2=%d/%d m2_ctld=%d m1_n624=%d n523=%d clash=%d apo_ok=%d",
                c["short_tag"], row["dual_engagement_ok"], row["dual_iptm"], row["prim_n624_m1_glyco_ipTM"],
                row["m2_sushi4_c45"], row["m2_sushi5c_c45"], row["m2_ctld_c45"], row["m1_n624_gly_c45"],
                row["fusion_n523_gly_c45"], row["full_bare_clash_3A"], row["apo_noncollapse_ok"],
            )

        # 3-seed dual confirmation (s2, s3) on top <= 4 dual_engagement_ok==1 non-controls
        dual_ok_cands = [
            r for r in rows_by_id.values()
            if _as_int(r["is_ctl"]) == 0 and _as_int(r["dual_engagement_ok"]) == 1
        ]
        dual_ok_cands.sort(
            key=lambda r: (
                -int(_as_int(r["full_bare_clash_3A"], 999) == 0),
                -_as_int(r["apo_noncollapse_ok"], 0),
                -_as_float(r["dual_iptm"], 0.0),
                -_as_float(r["prim_n624_m1_glyco_ipTM"], 0.0),
                str(r["design_id"]),
            )
        )
        for row in dual_ok_cands[: int(args.top_3seed)]:
            did = str(row["design_id"])
            seq = str(row["sequence"])
            b_msa = msa_by_id[did]
            m2_rng = (int(row["m2_start"]), int(row["m2_end"]))
            lnk_rng = (int(row["linker_start"]), int(row["linker_end"]))
            m1_rng = (int(row["m1_start"]), int(row["m1_end"]))
            d_res = list(row["_d_res"])
            for s_idx in (2, 3):
                jn_ds = f"{did}_dual_s{s_idx}".lower()
                pl_ds = b1.build_batch1_af3_json(
                    name=jn_ds, target_seq=ctld_seq, target_msa_fields=ctld_msa,
                    binder_seq=seq, binder_msa_fields=b_msa,
                    glycan_anchors_1based=(int(v3b.CTLDS4S5_316_N523_POS), int(v3b.CTLDS4S5_316_N624_POS)),
                    seed=s_idx,
                )
                cp_ds, sm_ds, cf_ds = rec._run_or_load_af3(runner_p1, cache_dir / "dual", jn_ds, pl_ds)
                d_res.append(
                    b1.score_batch1_fusion_complex(
                        cif_path=cp_ds, summary=sm_ds, confidences=cf_ds, active_arm=b1.ARM_V3B,
                        target_fb_start=int(tgts["ctld_fb_start"]), glycan_mode="dual",
                        m2_range=m2_rng, m1_range=m1_rng, linker_range=lnk_rng, full_bare_atoms=full_bare_atoms,
                        n624_local_anchor=int(v3b.CTLDS4S5_316_N624_POS),
                    )
                )
            row["oracle_seed"] = "1,2,3"
            row["n_dual_seeds"] = len(d_res)
            row["dual_iptm"] = round(min(r["dual_iptm"] for r in d_res), 4)
            row["dual_iptm_mean"] = round(float(np.mean([r["dual_iptm"] for r in d_res])), 4)
            row["dual_prot_ipTM"] = round(min(r["prot_ipTM"] for r in d_res), 4)
            row["dual_m1_glyco_ipTM"] = round(min(r["m1_glyco_ipTM"] for r in d_res), 4)
            row["m1_glyco_delta"] = round(float(row["dual_m1_glyco_ipTM"]) - float(row["bare_m1_prot_ipTM"]), 4)
            row["m2_sushi4_c45"] = min(r["m2_sushi4_c45"] for r in d_res)
            row["m2_sushi5c_c45"] = min(r["m2_sushi5c_c45"] for r in d_res)
            row["m2_s4s5_c45"] = min(r["m2_s4s5_c45"] for r in d_res)
            row["m2_ctld_c45"] = max(r["m2_ctld_c45"] for r in d_res)
            row["m1_ctld_c45"] = max(r["m1_ctld_c45"] for r in d_res)
            row["fusion_ctld_c45"] = max(r["fusion_ctld_c45"] for r in d_res)
            row["m1_n624_gly_c45"] = min(r["m1_n624_gly_c45"] for r in d_res)
            row["fusion_n523_gly_c45"] = max(r["fusion_n523_gly_c45"] for r in d_res)
            row["full_bare_clash_3A"] = max(max(r["full_bare_clash_3A"] for r in d_res), int(row["prim_n624_clash_3A"]))
            row["stretch_frac"] = round(max(r["stretch_frac"] for r in d_res), 4)
            row["dual_engagement_ok"] = min(r["dual_engagement_ok"] for r in d_res)
    finally:
        m1a._release_af3_runner(runner_p1)
        del runner_p1
        gc.collect()

    # ---------------- Phase 2: Dedicated Intact full994 Runner (buckets 1280, 1536) ----------------
    ordered_rows = [rows_by_id[c["design_id"]] for c in panel]
    p2_ids = select_phase2_full994_subset(ordered_rows, max_cands=int(args.top_full994))
    LOG.info("Phase 2 full994 subset (%d constructs): %s", len(p2_ids), p2_ids)

    runner_p2 = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=PHASE2_BUCKETS,
    )
    try:
        for did in p2_ids:
            row = rows_by_id[did]
            seq = str(row["sequence"])
            b_msa = msa_by_id[did]
            m2_rng = (int(row["m2_start"]), int(row["m2_end"]))
            m1_rng = (int(row["m1_start"]), int(row["m1_end"]))

            # 1) full994_n624 (bucket 1536)
            jn_fn = f"{did}_full994_n624_s1".lower()
            pl_fn = b1.build_batch1_af3_json(
                name=jn_fn, target_seq=fb_seq, target_msa_fields=fb_msa,
                binder_seq=seq, binder_msa_fields=b_msa,
                glycan_anchors_1based=(fp.FULL994_N624_POS,), seed=1,
            )
            cp_fn, sm_fn, _ = rec._run_or_load_af3(runner_p2, cache_dir / "full994_n624", jn_fn, pl_fn)
            ip_fn = b1.extract_decomposed_fusion_iptms(sm_fn, glycan_mode="n624")
            geo_fn = fp.score_full994_holo_geometry(
                cp_fn, full_bare_atoms, m1_range=m1_rng, m2_range=m2_rng, glycan_mode="n624"
            )

            # 2) full994_bare (bucket 1280)
            jn_fb = f"{did}_full994_bare_s1".lower()
            pl_fb = b1.build_batch1_af3_json(
                name=jn_fb, target_seq=fb_seq, target_msa_fields=fb_msa,
                binder_seq=seq, binder_msa_fields=b_msa,
                glycan_anchors_1based=(), seed=1,
            )
            cp_fb, sm_fb, _ = rec._run_or_load_af3(runner_p2, cache_dir / "full994_bare", jn_fb, pl_fb)
            ip_fb = b1.extract_decomposed_fusion_iptms(sm_fb, glycan_mode="bare")

            row["full994_evaluated"] = 1
            row["full994_m2_s4"] = int(geo_fn["m2_sushi4_c45"])
            row["full994_m2_s5c"] = int(geo_fn["m2_sushi5c_c45"])
            row["full994_m2_ctld"] = int(geo_fn["m2_ctld_c45"])
            row["full994_m1_n624"] = int(geo_fn["m1_n624_gly_c45"])
            row["full994_clash_22A"] = int(geo_fn["full994_clash_22A"])
            row["full994_ctld_hinge_rmsd"] = float(geo_fn["ctld_hinge_rmsd"])
            row["full994_n624_prot_ipTM"] = float(ip_fn["prot_ipTM"])
            row["full994_n624_glyco_ipTM"] = float(ip_fn["m1_glyco_ipTM"])
            row["full994_n624_overall_ipTM"] = float(ip_fn["overall_ipTM"])
            row["full994_bare_overall_ipTM"] = float(ip_fb["overall_ipTM"])
            row["full994_bare_prot_ipTM"] = float(ip_fb["prot_ipTM"])
            row["full994_and_gate_delta"] = round(float(ip_fn["overall_ipTM"]) - float(ip_fb["overall_ipTM"]), 4)
            row["full994_n624_cif"] = str(cp_fn)
            row["full994_bare_cif"] = str(cp_fb)
            row["full994_pass"] = evaluate_dual_evolved_full994_pass(row)
            LOG.info(
                "[P2 full994 %s] pass=%d s4=%d s5c=%d m2_ctld=%d m1_n624=%d clash22=%d n624_gly=%.3f n624_ov=%.3f bare_ov=%.3f delta=%.3f",
                row["short_tag"], row["full994_pass"], row["full994_m2_s4"], row["full994_m2_s5c"],
                row["full994_m2_ctld"], row["full994_m1_n624"], row["full994_clash_22A"],
                row["full994_n624_glyco_ipTM"], row["full994_n624_overall_ipTM"],
                row["full994_bare_overall_ipTM"], row["full994_and_gate_delta"],
            )
    finally:
        m1a._release_af3_runner(runner_p2)
        del runner_p2
        gc.collect()

    final_rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in ordered_rows]
    promoted = [
        r for r in final_rows
        if (_as_int(r["is_ctl"]) == 0 and (_as_int(r["full994_pass"]) == 1 or _as_int(r["dual_engagement_ok"]) == 1))
        or _as_int(r["is_ctl"]) == 1
    ]
    w10.write_lineage_tsv(run / "dual_evolved_fusion_summary.tsv", final_rows)
    w10.write_lineage_tsv(run / "dual_evolved_fusion_promoted.tsv", promoted)
    return 0


def cmd_stage_report(args: argparse.Namespace) -> int:
    """Aggregate summary, promoted table, timings, and Argon audits into `dual_evolved_fusion_report.json`."""
    run = Path(args.run)
    summ_p = run / "dual_evolved_fusion_summary.tsv"
    rows = gb.read_tsv(summ_p) if summ_p.exists() else []
    cands = [r for r in rows if _as_int(r.get("is_ctl")) == 0]
    ctls = [r for r in rows if _as_int(r.get("is_ctl")) == 1]
    dual_ok = [r for r in cands if _as_int(r.get("dual_engagement_ok")) == 1]
    f994_eval = [r for r in cands if _as_int(r.get("full994_evaluated")) == 1]
    f994_pass = [r for r in cands if _as_int(r.get("full994_pass")) == 1]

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
            "dual_engagement_ok": len(dual_ok),
            "full994_evaluated_cands": len(f994_eval),
            "full994_pass": len(f994_pass),
        },
        "full994_passing_ids": [r["design_id"] for r in f994_pass],
        "summary_rows": rows,
        "argon_audits": audits,
        "timings": timings,
    }
    _write_json(run / "dual_evolved_fusion_report.json", report)
    LOG.info(
        "stage_report DONE: %d/%d dual_ok, %d/%d full994_pass (%d controls) -> %s",
        len(dual_ok), len(cands), len(f994_pass), len(f994_eval), len(ctls),
        run / "dual_evolved_fusion_report.json",
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Wave 10 Dual-Evolved Heterobivalent Fusion Head-to-Head Evaluation")
    ap.add_argument("--run", default=DEFAULT_RUN_DIR)
    ap.add_argument("--de-m1a-tsv", default=DEFAULT_DE_M1A_TSV)
    ap.add_argument("--m2-ladder-tsv", default=DEFAULT_M2_LADDER_TSV)
    ap.add_argument("--m2-bb2-tsv", default=DEFAULT_M2_BB2_TSV)
    ap.add_argument("--f1-opt-tsv", default=DEFAULT_F1_OPT_TSV)
    ap.add_argument("--f1-de-tsv", default=DEFAULT_F1_DE_TSV)
    ap.add_argument("--full-bare-cif", default=DEFAULT_FULL_BARE_CIF)
    ap.add_argument("--full-bare-json", default=DEFAULT_FULL_BARE_JSON)
    ap.add_argument("--gal3c-msa-json", default=DEFAULT_GAL3C_MSA_JSON)
    ap.add_argument("--jax-cache-dir", default=DEFAULT_JAX_CACHE)
    ap.add_argument("--top-3seed", type=int, default=4)
    ap.add_argument("--top-full994", type=int, default=4)
    ap.add_argument("--dry-check", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("dry_check")
    sub.add_parser("stage_eval_gpu")
    sub.add_parser("stage_report")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(name)s] %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    if args.dry_check or args.cmd == "dry_check":
        return cmd_dry_check(args)
    if args.cmd == "stage_eval_gpu":
        return cmd_stage_eval_gpu(args)
    if args.cmd == "stage_report":
        return cmd_stage_report(args)
    raise SystemExit("Specify subcommand: dry_check | stage_eval_gpu | stage_report")


if __name__ == "__main__":
    raise SystemExit(main())
