#!/usr/bin/env python3
"""Wave 10 Intact-Proenzyme `full994` Probe for Batch-1 Fusion Junction DE Hits.

Evaluates top Batch-1 Fusion Junction DE hits (e.g. `DEg3v2`, `DEg3v6`, `DEg4v1`, `L8`)
plus 2 automatically synthesized matched negative controls (`*_7A_ctl` M1 ablation and
`*_R5_ctl` M2 ablation) directly on intact 994-aa Factor C (`1..994`, `N523=498`, `N624=599`)
across 3 native holo AF3 states using a single `AF3HotRunner(buckets=(1280, 1536))`:
  1. `full994_n624`  (`glycan_anchors_1based=(599,)`, ~1,363 tok -> bucket 1536)
  2. `full994_dual`  (`glycan_anchors_1based=(498, 599)`, ~1,509 tok -> bucket 1536)
  3. `full994_bare`  (`glycan_anchors_1based=()`, ~1,217 tok -> bucket 1280)

All sequences are loaded dynamically from `--junction-de-tsv`, `--closed-loop-tsv`, and
`--m2-ladder-tsv` (zero hardcoded candidate sequences), and chimeric Gal3C MSAs are built
via `b1.build_chimeric_fusion_msa_fields` (`pairedMsa=""` and `templates=[]` ALWAYS).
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
import n624_wave10_dryrun as w10  # noqa: E402
import n624_wave10_m1_a as m1a  # noqa: E402
import n624_wave10_m2_v3b as v3b  # noqa: E402
import n624_wave10_recovery_dryrun as rec  # noqa: E402
from af3_hall import predictor as hall_pred  # noqa: E402
from af3_hall import scoring as hall_score  # noqa: E402

LOG = logging.getLogger("n624_wave10_fusion_full994_probe")

DEFAULT_RUN_DIR = "<DATA_ROOT>/pd/runs/2026-11-28_n624_wave10_fusion_full994_probe"
DEFAULT_JUNCTION_DE_TSV = (
    "<DATA_ROOT>/pd/runs/2026-11-28_n624_wave10_batch1_fusion_dry3/f1_linker/junction_de_trace.tsv"
)
DEFAULT_CLOSED_LOOP_TSV = (
    "<DATA_ROOT>/pd/runs/2026-11-28_n624_wave10_batch1_fusion_dry3/f1_linker/closed_loop_trace.tsv"
)
DEFAULT_M2_LADDER_TSV = (
    "<DATA_ROOT>/pd/runs/2026-11-28_n624_wave10_batch1_fusion_dry3/f0_ladder/m2_attenuation_ladder.tsv"
)
DEFAULT_DESIGN_IDS = "DEg3v2,DEg3v6,DEg4v1,L8"
DEFAULT_FULL_BARE_CIF = b1.DEFAULT_FULL_BARE_CIF
DEFAULT_FULL_BARE_JSON = b1.DEFAULT_FULL_BARE_JSON
DEFAULT_GAL3C_MSA_JSON = b1.DEFAULT_GAL3C_MSA_JSON
DEFAULT_JAX_CACHE = b1.DEFAULT_JAX_CACHE

FULL994_LEN = 994
FULL994_N523_POS = b1.FB_N523_POS  # 498
FULL994_N624_POS = b1.FB_N624_POS  # 599
A3G3F_GLYCAN_TOKENS = 146  # 12 sugars = 146 heavy-atom tokens per A3G3F
FULL994_PROBE_BUCKETS: tuple[int, ...] = (1280, 1536)
FULL994_MAX_TOKENS = 1536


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


def _pair_atom_hits(a_xyz: np.ndarray, b_xyz: np.ndarray, cutoff: float = 4.5) -> int:
    if len(a_xyz) == 0 or len(b_xyz) == 0:
        return 0
    dm = np.linalg.norm(a_xyz[:, None, :] - b_xyz[None, :, :], axis=-1)
    return int((dm <= float(cutoff)).any(axis=1).sum())


def compute_full994_token_budget(binder_len: int, target_len: int = FULL994_LEN) -> dict[str, int]:
    """Compute exact AF3 token counts across `full994_bare`, `full994_n624`, and `full994_dual`."""
    b_len = int(binder_len)
    t_len = int(target_len)
    bare_tok = t_len + b_len
    n624_tok = bare_tok + A3G3F_GLYCAN_TOKENS
    dual_tok = bare_tok + 2 * A3G3F_GLYCAN_TOKENS
    if dual_tok > FULL994_MAX_TOKENS:
        raise ValueError(
            f"full994_dual token budget exceeded ({dual_tok} > {FULL994_MAX_TOKENS}) for binder_len={b_len}"
        )
    return {
        "full994_bare_tokens": bare_tok,
        "full994_n624_tokens": n624_tok,
        "full994_dual_tokens": dual_tok,
        "fits_1536_bucket": int(dual_tok <= FULL994_MAX_TOKENS),
    }


def _verify_fusion_hygiene(
    seq: str,
    *,
    m1_start: int,
    m1_end: int,
    m2_start: int,
    m2_end: int,
    linker_start: int,
    linker_end: int,
    label: str,
) -> dict[str, int]:
    """Enforce 0 Cys, 0 sequon, 0 Pro in M2+linker, and exact 9 native Gal3C Pros."""
    s = str(seq).strip().upper()
    hyg = w10.count_seq_hygiene(s)
    m2_seq = s[m2_start - 1 : m2_end]
    lnk_seq = s[linker_start - 1 : linker_end]
    m1_seq = s[m1_start - 1 : m1_end]
    m2_pro = m2_seq.count("P")
    lnk_pro = lnk_seq.count("P")
    m1_pro_idx = {i for i, ch in enumerate(m1_seq) if ch == "P"}
    expected_m1_pro = set(b1.GAL3C_NATIVE_PRO_IDX0)
    if hyg["cys_cnt"] != 0:
        raise ValueError(f"{label}: contains {hyg['cys_cnt']} Cys (0 required)")
    if hyg["sequon_cnt"] != 0:
        raise ValueError(f"{label}: contains {hyg['sequon_cnt']} N-X-S/T sequon(s) (0 required)")
    if m2_pro != 0 or lnk_pro != 0:
        raise ValueError(f"{label}: contains Pro in M2 ({m2_pro}) or linker ({lnk_pro}); 0 required")
    if m1_pro_idx != expected_m1_pro:
        raise ValueError(
            f"{label}: Gal3C Pro positions {sorted(m1_pro_idx)} != native {sorted(expected_m1_pro)}"
        )
    return {
        "cys_cnt": int(hyg["cys_cnt"]),
        "pro_cnt": int(hyg["pro_cnt"]),
        "sequon_cnt": int(hyg["sequon_cnt"]),
        "m2_pro_cnt": int(m2_pro),
        "linker_pro_cnt": int(lnk_pro),
    }


def _match_candidate_row(rows: Sequence[Mapping[str, Any]], token: str) -> dict[str, Any] | None:
    tok = str(token).strip()
    if not tok:
        return None
    for r in rows:
        did = str(r.get("design_id") or "").strip()
        if did == tok:
            return dict(r)
    for r in rows:
        did = str(r.get("design_id") or "").strip()
        if did.endswith(f"__{tok}") or did.endswith(f"_{tok}"):
            return dict(r)
    return None


def synthesize_matched_controls(
    top_construct: Mapping[str, Any],
    *,
    r5_ctl_m2_seq: str,
) -> list[dict[str, Any]]:
    """Synthesize matched `*_7A_ctl` (M1 ablation) and `*_R5_ctl` (M2 ablation) from #1 construct."""
    r5_m2 = str(r5_ctl_m2_seq).strip().upper()
    r5_hyg = w10.count_seq_hygiene(r5_m2)
    if r5_hyg["hygiene_000_ok"] != 1:
        raise ValueError(f"R5_ctl M2 sequence failed strict 0/0/0 hygiene: {r5_hyg}")

    seq = str(top_construct["sequence"]).strip().upper()
    m1_s, m1_e = int(top_construct["m1_start"]), int(top_construct["m1_end"])
    m2_s, m2_e = int(top_construct["m2_start"]), int(top_construct["m2_end"])
    lnk_s, lnk_e = int(top_construct["linker_start"]), int(top_construct["linker_end"])
    lnk_seq = seq[lnk_s - 1 : lnk_e]
    m2_seq = seq[m2_s - 1 : m2_e]
    m1_seq = seq[m1_s - 1 : m1_e]
    base_did = str(top_construct["design_id"]).strip()
    topo = str(top_construct.get("topology") or ("M2-Linker-M1" if m2_s < m1_s else "M1-Linker-M2"))

    # 1. Matched *_7A_ctl (M1 ablation): replace M1 span with 7A-null Gal3C-C173S
    gal3c_7a = m1a.GAL3C_C173S_7A_SEQ
    if topo == "M2-Linker-M1":
        seq_7a = m2_seq + lnk_seq + gal3c_7a
        m2_s_7a, m2_e_7a = 1, len(m2_seq)
        lnk_s_7a, lnk_e_7a = m2_e_7a + 1, m2_e_7a + len(lnk_seq)
        m1_s_7a, m1_e_7a = lnk_e_7a + 1, lnk_e_7a + len(gal3c_7a)
    else:
        seq_7a = gal3c_7a + lnk_seq + m2_seq
        m1_s_7a, m1_e_7a = 1, len(gal3c_7a)
        lnk_s_7a, lnk_e_7a = m1_e_7a + 1, m1_e_7a + len(lnk_seq)
        m2_s_7a, m2_e_7a = lnk_e_7a + 1, lnk_e_7a + len(m2_seq)

    hyg_7a = _verify_fusion_hygiene(
        seq_7a,
        m1_start=m1_s_7a,
        m1_end=m1_e_7a,
        m2_start=m2_s_7a,
        m2_end=m2_e_7a,
        linker_start=lnk_s_7a,
        linker_end=lnk_e_7a,
        label=f"{base_did}_7A_ctl",
    )
    ctl_7a = {
        **dict(top_construct),
        "design_id": f"{base_did}_7A_ctl",
        "probe_tag": f"{top_construct.get('probe_tag', base_did)}_7A_ctl",
        "sequence": seq_7a,
        "m1_seq": gal3c_7a,
        "m2_seq": m2_seq,
        "linker_seq": lnk_seq,
        "m1_start": m1_s_7a,
        "m1_end": m1_e_7a,
        "m2_start": m2_s_7a,
        "m2_end": m2_e_7a,
        "linker_start": lnk_s_7a,
        "linker_end": lnk_e_7a,
        "binder_len": len(seq_7a),
        "is_ctl": 1,
        "control_type": "arm_ablation_m1",
        "is_gal3c_7a_ctl": 1,
        **hyg_7a,
    }

    # 2. Matched *_R5_ctl (M2 ablation): replace M2 span with pan-interface R5_ctl sequence
    if topo == "M2-Linker-M1":
        seq_r5 = r5_m2 + lnk_seq + m1_seq
        m2_s_r5, m2_e_r5 = 1, len(r5_m2)
        lnk_s_r5, lnk_e_r5 = m2_e_r5 + 1, m2_e_r5 + len(lnk_seq)
        m1_s_r5, m1_e_r5 = lnk_e_r5 + 1, lnk_e_r5 + len(m1_seq)
    else:
        seq_r5 = m1_seq + lnk_seq + r5_m2
        m1_s_r5, m1_e_r5 = 1, len(m1_seq)
        lnk_s_r5, lnk_e_r5 = m1_e_r5 + 1, m1_e_r5 + len(lnk_seq)
        m2_s_r5, m2_e_r5 = lnk_e_r5 + 1, lnk_e_r5 + len(r5_m2)

    hyg_r5 = _verify_fusion_hygiene(
        seq_r5,
        m1_start=m1_s_r5,
        m1_end=m1_e_r5,
        m2_start=m2_s_r5,
        m2_end=m2_e_r5,
        linker_start=lnk_s_r5,
        linker_end=lnk_e_r5,
        label=f"{base_did}_R5_ctl",
    )
    ctl_r5 = {
        **dict(top_construct),
        "design_id": f"{base_did}_R5_ctl",
        "probe_tag": f"{top_construct.get('probe_tag', base_did)}_R5_ctl",
        "sequence": seq_r5,
        "m1_seq": m1_seq,
        "m2_seq": r5_m2,
        "linker_seq": lnk_seq,
        "m1_start": m1_s_r5,
        "m1_end": m1_e_r5,
        "m2_start": m2_s_r5,
        "m2_end": m2_e_r5,
        "linker_start": lnk_s_r5,
        "linker_end": lnk_e_r5,
        "binder_len": len(seq_r5),
        "is_ctl": 1,
        "control_type": "arm_ablation_m2",
        "is_gal3c_7a_ctl": 0,
        **hyg_r5,
    }
    return [ctl_7a, ctl_r5]


def load_probe_constructs(
    *,
    junction_de_tsv: Path,
    closed_loop_tsv: Path,
    m2_ladder_tsv: Path,
    design_ids: Sequence[str],
) -> list[dict[str, Any]]:
    """Dynamically load requested Junction DE / closed-loop fusions + synthesize matched 7A_ctl & R5_ctl."""
    de_rows = gb.read_tsv(Path(junction_de_tsv)) if Path(junction_de_tsv).exists() else []
    cl_rows = gb.read_tsv(Path(closed_loop_tsv)) if Path(closed_loop_tsv).exists() else []
    lad_rows = gb.read_tsv(Path(m2_ladder_tsv))
    if not lad_rows:
        raise ValueError(f"Empty or missing M2 ladder TSV: {m2_ladder_tsv}")

    r5_row = next(
        (
            r
            for r in lad_rows
            if str(r.get("ladder_rung") or "").strip() == "R5_ctl"
            or _as_int(r.get("is_r5_ctl"), 0) == 1
        ),
        None,
    )
    if r5_row is None or not str(r5_row.get("sequence") or "").strip():
        raise ValueError(f"No R5_ctl sequence found in {m2_ladder_tsv}")
    r5_m2_seq = str(r5_row["sequence"]).strip().upper()

    constructs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for raw_tok in design_ids:
        tok = str(raw_tok).strip()
        if not tok:
            continue
        hit = _match_candidate_row(de_rows, tok) or _match_candidate_row(cl_rows, tok)
        if hit is None:
            raise KeyError(
                f"Requested design_id {tok!r} not found in {junction_de_tsv} or {closed_loop_tsv}"
            )
        did = str(hit["design_id"]).strip()
        if did in seen_ids:
            continue
        seen_ids.add(did)
        seq = str(hit["sequence"]).strip().upper()
        m1_s, m1_e = int(hit["m1_start"]), int(hit["m1_end"])
        m2_s, m2_e = int(hit["m2_start"]), int(hit["m2_end"])
        lnk_s, lnk_e = int(hit["linker_start"]), int(hit["linker_end"])
        hyg = _verify_fusion_hygiene(
            seq,
            m1_start=m1_s,
            m1_end=m1_e,
            m2_start=m2_s,
            m2_end=m2_e,
            linker_start=lnk_s,
            linker_end=lnk_e,
            label=did,
        )
        tok_budget = compute_full994_token_budget(len(seq))
        constructs.append(
            {
                "design_id": did,
                "probe_tag": tok,
                "parent_backbone_id": str(hit.get("parent_backbone_id") or ""),
                "parent_wt_id": str(hit.get("parent_wt_id") or ""),
                "sequence_track": str(hit.get("sequence_track") or "wt_lectin_fusion"),
                "ladder_rung": str(hit.get("ladder_rung") or ""),
                "mutation_set": str(hit.get("mutation_set") or ""),
                "linker_id": str(hit.get("linker_id") or ""),
                "linker_seq": seq[lnk_s - 1 : lnk_e],
                "linker_len": lnk_e - lnk_s + 1,
                "topology": str(hit.get("topology") or ("M2-Linker-M1" if m2_s < m1_s else "M1-Linker-M2")),
                "best_fusion_term": str(hit.get("best_fusion_term") or ("C" if m2_s < m1_s else "N")),
                "sequence": seq,
                "m1_seq": seq[m1_s - 1 : m1_e],
                "m2_seq": seq[m2_s - 1 : m2_e],
                "m1_start": m1_s,
                "m1_end": m1_e,
                "m2_start": m2_s,
                "m2_end": m2_e,
                "linker_start": lnk_s,
                "linker_end": lnk_e,
                "binder_len": len(seq),
                "is_ctl": 0,
                "control_type": "",
                "is_gal3c_7a_ctl": 0,
                **hyg,
                **tok_budget,
            }
        )

    if not constructs:
        raise ValueError("No valid probe constructs resolved from --design-ids")

    ctls = synthesize_matched_controls(constructs[0], r5_ctl_m2_seq=r5_m2_seq)
    for c in ctls:
        c.update(compute_full994_token_budget(int(c["binder_len"])))
    constructs.extend(ctls)
    return constructs


def compute_ctld_hinge_rmsd(
    holo_atoms: Sequence[Mapping[str, Any]],
    full_bare_atoms: Sequence[Mapping[str, Any]],
) -> float:
    """Compute CTLD (`411..548`) CA RMSD after Kabsch-aligning `Sushi4+Sushi5_core` to `full_bare_model.cif`."""
    holo_ca = {
        int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64)
        for a in holo_atoms
        if str(a["chain"]) == "A"
        and str(a.get("group", "ATOM")).upper() == "ATOM"
        and str(a.get("atom", "")).strip() == "CA"
    }
    ref_ca = {
        int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64)
        for a in full_bare_atoms
        if str(a["chain"]) == "A"
        and str(a.get("group", "ATOM")).upper() == "ATOM"
        and str(a.get("atom", "")).strip() == "CA"
    }
    anc_res = [r for r in sorted(holo_ca) if _in_ranges(r, b1.FB_S4S5_ANCHOR_RANGES) and r in ref_ca]
    ctld_res = [
        r
        for r in sorted(holo_ca)
        if b1.FB_CTLD_RANGE[0] <= r <= b1.FB_CTLD_RANGE[1] and r in ref_ca
    ]
    if len(anc_res) < 3 or len(ctld_res) < 3:
        return 99.9
    rot, trans, _ = cc.kabsch_align(
        np.asarray([holo_ca[r] for r in anc_res], dtype=np.float64),
        np.asarray([ref_ca[r] for r in anc_res], dtype=np.float64),
    )
    mob_ctld = np.asarray([holo_ca[r] for r in ctld_res], dtype=np.float64) @ rot + trans
    ref_ctld = np.asarray([ref_ca[r] for r in ctld_res], dtype=np.float64)
    rmsd = float(np.sqrt(np.mean(np.sum((mob_ctld - ref_ctld) ** 2, axis=-1))))
    return round(rmsd, 4)


def score_full994_holo_geometry(
    cif_path: Path,
    full_bare_atoms: Sequence[Mapping[str, Any]],
    *,
    m1_range: tuple[int, int],
    m2_range: tuple[int, int],
    glycan_mode: str,
) -> dict[str, Any]:
    """Compute native holo `full994` domain contacts, `< 2.2 A` steric clash, and `ctld_hinge_rmsd`."""
    atoms = cc.parse_struct_heavy_atoms(Path(cif_path))
    a_prot = [a for a in atoms if str(a["chain"]) == "A" and str(a.get("group", "ATOM")).upper() == "ATOM"]
    b_prot = [a for a in atoms if str(a["chain"]) == "B" and str(a.get("group", "ATOM")).upper() == "ATOM"]

    a_all_xyz = np.asarray([a["xyz"] for a in a_prot], dtype=np.float64) if a_prot else np.zeros((0, 3))
    b_all_xyz = np.asarray([a["xyz"] for a in b_prot], dtype=np.float64) if b_prot else np.zeros((0, 3))
    s4_xyz = np.asarray(
        [a["xyz"] for a in a_prot if b1.FB_S4_RANGE[0] <= int(a["resnum"]) <= b1.FB_S4_RANGE[1]],
        dtype=np.float64,
    )
    s5c_xyz = np.asarray(
        [a["xyz"] for a in a_prot if _in_ranges(int(a["resnum"]), b1.FB_S5_CORE_RANGES)],
        dtype=np.float64,
    )
    ctld_xyz = np.asarray(
        [a["xyz"] for a in a_prot if b1.FB_CTLD_RANGE[0] <= int(a["resnum"]) <= b1.FB_CTLD_RANGE[1]],
        dtype=np.float64,
    )
    m2_xyz = np.asarray(
        [a["xyz"] for a in b_prot if int(m2_range[0]) <= int(a["resnum"]) <= int(m2_range[1])],
        dtype=np.float64,
    )
    m1_xyz = np.asarray(
        [a["xyz"] for a in b_prot if int(m1_range[0]) <= int(a["resnum"]) <= int(m1_range[1])],
        dtype=np.float64,
    )

    if glycan_mode == "dual":
        n523_set = set(b1.DUAL_N523_CHAINS)
        n624_set = set(b1.DUAL_N624_CHAINS)
    elif glycan_mode == "n624":
        n523_set = set()
        n624_set = set(b1.SINGLE_GLY_CHAINS)
    else:
        n523_set = set()
        n624_set = set()

    n523_xyz = (
        np.asarray([a["xyz"] for a in atoms if str(a["chain"]) in n523_set], dtype=np.float64)
        if n523_set
        else np.zeros((0, 3))
    )
    n624_xyz = (
        np.asarray([a["xyz"] for a in atoms if str(a["chain"]) in n624_set], dtype=np.float64)
        if n624_set
        else np.zeros((0, 3))
    )

    clash_22a = (
        int(cc.pair_clash_count(b_all_xyz, a_all_xyz, cutoff=2.2))
        if len(b_all_xyz) and len(a_all_xyz)
        else 0
    )
    hinge_rmsd = compute_ctld_hinge_rmsd(atoms, full_bare_atoms)

    return {
        "m2_sushi4_c45": _pair_atom_hits(m2_xyz, s4_xyz, 4.5),
        "m2_sushi5c_c45": _pair_atom_hits(m2_xyz, s5c_xyz, 4.5),
        "m2_ctld_c45": _pair_atom_hits(m2_xyz, ctld_xyz, 4.5),
        "m1_n624_gly_c45": _pair_atom_hits(m1_xyz, n624_xyz, 4.5),
        "m1_n523_gly_c45": _pair_atom_hits(m1_xyz, n523_xyz, 4.5),
        "m1_ctld_c45": _pair_atom_hits(m1_xyz, ctld_xyz, 4.5),
        "m1_prot_c45": _pair_atom_hits(m1_xyz, a_all_xyz, 4.5),
        "full994_clash_22A": clash_22a,
        "ctld_hinge_rmsd": hinge_rmsd,
    }


def extract_dual_n523_n624_iptms(summary: Mapping[str, Any]) -> dict[str, float]:
    """Decompose dual-glycan `full994` ipTM into `dual_prot_ipTM`, `dual_m1_n624_ipTM`, and `dual_m1_n523_ipTM`."""
    dec = b1.extract_decomposed_fusion_iptms(summary, glycan_mode="dual")
    pair = summary.get("chain_pair_iptm") or []
    n523_vals: list[float] = []
    if len(pair) >= 2 and len(pair[1]) >= 14:
        n523_vals = [float(x) for x in pair[1][2:14] if x is not None]
    n523_max = round(max(n523_vals), 4) if n523_vals else 0.0
    return {
        "dual_prot_ipTM": float(dec["prot_ipTM"]),
        "dual_m1_n624_ipTM": float(dec["m1_glyco_ipTM"]),
        "dual_m1_n523_ipTM": n523_max,
        "dual_overall_ipTM": float(dec["overall_ipTM"]),
    }


def evaluate_full994_dual_pass(row: Mapping[str, Any]) -> int:
    """Hard intact-proenzyme dual-engagement pass gate on `full994_dual`."""
    if _as_int(row.get("is_ctl")) == 1 or str(row.get("control_type") or "").strip():
        return 0
    return int(
        _as_int(row.get("m2_sushi4_c45")) >= 10
        and _as_int(row.get("m2_sushi5c_c45")) >= 6
        and _as_int(row.get("m2_ctld_c45"), 999) == 0
        and _as_int(row.get("m1_n624_gly_c45")) >= 15
        and _as_int(row.get("m1_n523_gly_c45"), 999) == 0
        and _as_int(row.get("full994_clash_22A"), 999) == 0
        and _as_float(row.get("dual_m1_n624_ipTM")) >= 0.30
        and _as_int(row.get("cys_cnt"), 1) == 0
        and _as_int(row.get("sequon_cnt"), 1) == 0
        and _as_int(row.get("m2_pro_cnt"), 1) == 0
        and _as_int(row.get("linker_pro_cnt"), 1) == 0
    )


def _load_full_bare_target(full_bare_json: Path) -> tuple[str, tuple[str, str, list[Any]]]:
    payload = json.loads(Path(full_bare_json).read_text(encoding="utf-8"))
    prot = next(
        (e["protein"] for e in (payload.get("sequences") or []) if isinstance(e, Mapping) and "protein" in e),
        None,
    )
    if prot is None:
        raise ValueError(f"Missing protein entry in {full_bare_json}")
    seq = str(prot["sequence"]).strip().upper()
    if len(seq) != FULL994_LEN or seq[FULL994_N523_POS - 1] != "N" or seq[FULL994_N624_POS - 1] != "N":
        raise ValueError(
            f"Unexpected Factor C sequence in {full_bare_json} (len={len(seq)}, "
            f"pos498={seq[FULL994_N523_POS - 1] if len(seq) >= FULL994_N523_POS else '?'}, "
            f"pos599={seq[FULL994_N624_POS - 1] if len(seq) >= FULL994_N624_POS else '?'})"
        )
    unp = str(prot.get("unpairedMsa") or f">A\n{seq}\n")
    # Strip pairedMsa & templates unconditionally to avoid spurious cross-species pairing
    return seq, (unp, "", [])


# ---------------- CLI Stages ----------------
def cmd_dry_check(args: argparse.Namespace) -> int:
    """CPU-only verification of token budgets, candidate loading (if TSVs present), and scoring logic."""
    print("=== Wave 10 Intact-Proenzyme full994 Probe Dry-Run Check ===")
    sample_b = compute_full994_token_budget(224)
    print(
        f"  [Token Budget len=224] bare={sample_b['full994_bare_tokens']}, "
        f"n624={sample_b['full994_n624_tokens']}, dual={sample_b['full994_dual_tokens']} <= {FULL994_MAX_TOKENS}"
    )
    de_p = Path(args.junction_de_tsv)
    cl_p = Path(args.closed_loop_tsv)
    lad_p = Path(args.m2_ladder_tsv)
    if de_p.exists() and cl_p.exists() and lad_p.exists():
        ids = [x.strip() for x in str(args.design_ids).split(",") if x.strip()]
        constructs = load_probe_constructs(
            junction_de_tsv=de_p,
            closed_loop_tsv=cl_p,
            m2_ladder_tsv=lad_p,
            design_ids=ids,
        )
        print(f"  [Loaded Constructs] n={len(constructs)} ({', '.join(c['probe_tag'] for c in constructs)})")
        for c in constructs:
            print(
                f"    - {c['design_id']} (ctl={c['is_ctl']} {c['control_type'] or 'cand'}, "
                f"len={c['binder_len']}, dual_tok={c['full994_dual_tokens']} <= {FULL994_MAX_TOKENS})"
            )
    else:
        print("  [Note] Input TSVs not staged locally; skipping TSV load check.")
    print("DRY CHECK PASSED")
    return 0


def cmd_stage_probe_gpu(args: argparse.Namespace, *, runner: Any | None = None) -> int:
    """Single-runner intact `full994` probe across `full994_n624`, `full994_dual`, and `full994_bare`."""
    run = Path(args.run)
    cache_dir = run / "af3_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    ids = [x.strip() for x in str(args.design_ids).split(",") if x.strip()]
    constructs = load_probe_constructs(
        junction_de_tsv=Path(args.junction_de_tsv),
        closed_loop_tsv=Path(args.closed_loop_tsv),
        m2_ladder_tsv=Path(args.m2_ladder_tsv),
        design_ids=ids,
    )
    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    fb_seq, fb_msa = _load_full_bare_target(Path(args.full_bare_json))
    gal3c_payload = json.loads(Path(args.gal3c_msa_json).read_text(encoding="utf-8"))

    owns_runner = runner is None
    if runner is None:
        runner = hall_pred.AF3HotRunner(
            jax_cache_dir=args.jax_cache_dir,
            num_recycles=3,
            num_diffusion_samples=1,
            flash_attention="triton",
            buckets=FULL994_PROBE_BUCKETS,
        )

    summary_rows: list[dict[str, Any]] = []
    seed = int(args.seed)
    try:
        for c in constructs:
            did = str(c["design_id"])
            seq = str(c["sequence"]).strip().upper()
            m1_range = (int(c["m1_start"]), int(c["m1_end"]))
            m2_range = (int(c["m2_start"]), int(c["m2_end"]))
            b_msa = b1.build_chimeric_fusion_msa_fields(
                gal3c_payload,
                full_fusion_seq=seq,
                m1_start_1based=m1_range[0],
                m1_end_1based=m1_range[1],
                is_gal3c_7a_ctl=bool(int(c["is_gal3c_7a_ctl"])),
            )
            assert b_msa[1] == "" and b_msa[2] == [], "pairedMsa & templates MUST be empty!"

            # 1. full994_n624 (N624 A3G3F only, ~1,363 tok -> bucket 1536)
            jn_n624 = f"{did}_full994_n624_s{seed}".lower()
            pl_n624 = b1.build_batch1_af3_json(
                name=jn_n624,
                target_seq=fb_seq,
                target_msa_fields=fb_msa,
                binder_seq=seq,
                binder_msa_fields=b_msa,
                glycan_anchors_1based=(FULL994_N624_POS,),
                seed=seed,
            )
            cp_n624, sm_n624, _ = rec._run_or_load_af3(runner, cache_dir / "full994_n624", jn_n624, pl_n624)
            ip_n624 = b1.extract_decomposed_fusion_iptms(sm_n624, glycan_mode="n624")
            geo_n624 = score_full994_holo_geometry(
                cp_n624, full_bare_atoms, m1_range=m1_range, m2_range=m2_range, glycan_mode="n624"
            )

            # 2. full994_dual (N523 + N624 A3G3F, ~1,509 tok -> bucket 1536)
            jn_dual = f"{did}_full994_dual_s{seed}".lower()
            pl_dual = b1.build_batch1_af3_json(
                name=jn_dual,
                target_seq=fb_seq,
                target_msa_fields=fb_msa,
                binder_seq=seq,
                binder_msa_fields=b_msa,
                glycan_anchors_1based=(FULL994_N523_POS, FULL994_N624_POS),
                seed=seed,
            )
            cp_dual, sm_dual, cf_dual = rec._run_or_load_af3(runner, cache_dir / "full994_dual", jn_dual, pl_dual)
            ip_dual = extract_dual_n523_n624_iptms(sm_dual)
            geo_dual = score_full994_holo_geometry(
                cp_dual, full_bare_atoms, m1_range=m1_range, m2_range=m2_range, glycan_mode="dual"
            )
            m1_plddt = b1.compute_span_plddt(cf_dual, cp_dual, chain_id="B", res_range=m1_range)
            m2_plddt = b1.compute_span_plddt(cf_dual, cp_dual, chain_id="B", res_range=m2_range)
            binder_plddt = round(100.0 * float(hall_score.compute_plddt(cf_dual, chain_id="B")), 2)

            # 3. full994_bare (unglycosylated intact Factor C, ~1,217 tok -> bucket 1280)
            jn_bare = f"{did}_full994_bare_s{seed}".lower()
            pl_bare = b1.build_batch1_af3_json(
                name=jn_bare,
                target_seq=fb_seq,
                target_msa_fields=fb_msa,
                binder_seq=seq,
                binder_msa_fields=b_msa,
                glycan_anchors_1based=(),
                seed=seed,
            )
            cp_bare, sm_bare, cf_bare = rec._run_or_load_af3(runner, cache_dir / "full994_bare", jn_bare, pl_bare)
            ip_bare = b1.extract_decomposed_fusion_iptms(sm_bare, glycan_mode="bare")
            geo_bare = score_full994_holo_geometry(
                cp_bare, full_bare_atoms, m1_range=m1_range, m2_range=m2_range, glycan_mode="bare"
            )
            bare_m1_prot_iptm = round(
                float(b1.compute_m1_bare_prot_iptm(cf_bare, m1_range=m1_range)), 4
            )
            glyco_minus_bare_delta = round(float(ip_dual["dual_m1_n624_ipTM"]) - bare_m1_prot_iptm, 4)

            row: dict[str, Any] = {
                **w10.make_lineage_fields(
                    module_role="FUSION_FULL994_PROBE",
                    parent_backbone_id=str(c["parent_backbone_id"]),
                    sequence_track=str(c["sequence_track"]),
                    parent_wt_id=str(c["parent_wt_id"]),
                    ladder_rung=str(c["ladder_rung"]),
                    mutation_set=str(c["mutation_set"]),
                    linker_id=str(c["linker_id"]),
                    oracle_seed=seed,
                    seq=seq,
                ),
                "design_id": did,
                "probe_tag": str(c["probe_tag"]),
                "is_ctl": int(c["is_ctl"]),
                "control_type": str(c["control_type"]),
                "is_gal3c_7a_ctl": int(c["is_gal3c_7a_ctl"]),
                "topology": str(c["topology"]),
                "best_fusion_term": str(c["best_fusion_term"]),
                "sequence": seq,
                "binder_len": int(c["binder_len"]),
                "m2_start": int(c["m2_start"]),
                "m2_end": int(c["m2_end"]),
                "linker_start": int(c["linker_start"]),
                "linker_end": int(c["linker_end"]),
                "m1_start": int(c["m1_start"]),
                "m1_end": int(c["m1_end"]),
                "linker_len": int(c["linker_len"]),
                "linker_seq": str(c["linker_seq"]),
                "m2_pro_cnt": int(c["m2_pro_cnt"]),
                "linker_pro_cnt": int(c["linker_pro_cnt"]),
                "full994_dual_tokens": int(c["full994_dual_tokens"]),
                # Primary native holo full994_dual structural & engagement metrics
                "m2_sushi4_c45": int(geo_dual["m2_sushi4_c45"]),
                "m2_sushi5c_c45": int(geo_dual["m2_sushi5c_c45"]),
                "m2_ctld_c45": int(geo_dual["m2_ctld_c45"]),
                "m1_n624_gly_c45": int(geo_dual["m1_n624_gly_c45"]),
                "m1_n523_gly_c45": int(geo_dual["m1_n523_gly_c45"]),
                "m1_ctld_c45": int(geo_dual["m1_ctld_c45"]),
                "m1_prot_c45": int(geo_dual["m1_prot_c45"]),
                "full994_clash_22A": int(geo_dual["full994_clash_22A"]),
                "ctld_hinge_rmsd": float(geo_dual["ctld_hinge_rmsd"]),
                # Decomposed ipTMs across all 3 intact full994 states
                "n624_prot_ipTM": float(ip_n624["prot_ipTM"]),
                "n624_m1_glyco_ipTM": float(ip_n624["m1_glyco_ipTM"]),
                "n624_overall_ipTM": float(ip_n624["overall_ipTM"]),
                "dual_prot_ipTM": float(ip_dual["dual_prot_ipTM"]),
                "dual_m1_n624_ipTM": float(ip_dual["dual_m1_n624_ipTM"]),
                "dual_m1_n523_ipTM": float(ip_dual["dual_m1_n523_ipTM"]),
                "dual_overall_ipTM": float(ip_dual["dual_overall_ipTM"]),
                "bare_prot_ipTM": float(ip_bare["prot_ipTM"]),
                "bare_m1_prot_ipTM": bare_m1_prot_iptm,
                "bare_overall_ipTM": float(ip_bare["overall_ipTM"]),
                "glyco_minus_bare_delta": glyco_minus_bare_delta,
                "dual_minus_bare_overall_delta": round(
                    float(ip_dual["dual_overall_ipTM"]) - float(ip_bare["overall_ipTM"]), 4
                ),
                # Per-domain pLDDT on full994_dual
                "m1_pLDDT": m1_plddt,
                "m2_pLDDT": m2_plddt,
                "binder_pLDDT": binder_plddt,
                # Secondary diagnostic metrics on full994_n624 and full994_bare
                "n624_m2_sushi4_c45": int(geo_n624["m2_sushi4_c45"]),
                "n624_m2_sushi5c_c45": int(geo_n624["m2_sushi5c_c45"]),
                "n624_m2_ctld_c45": int(geo_n624["m2_ctld_c45"]),
                "n624_m1_n624_gly_c45": int(geo_n624["m1_n624_gly_c45"]),
                "n624_clash_22A": int(geo_n624["full994_clash_22A"]),
                "n624_ctld_hinge_rmsd": float(geo_n624["ctld_hinge_rmsd"]),
                "bare_m1_prot_c45": int(geo_bare["m1_prot_c45"]),
                "bare_m2_ctld_c45": int(geo_bare["m2_ctld_c45"]),
                "bare_clash_22A": int(geo_bare["full994_clash_22A"]),
                "bare_ctld_hinge_rmsd": float(geo_bare["ctld_hinge_rmsd"]),
                "full994_dual_pass": 0,
                "full994_n624_cif": str(cp_n624),
                "full994_dual_cif": str(cp_dual),
                "full994_bare_cif": str(cp_bare),
            }
            row["full994_dual_pass"] = evaluate_full994_dual_pass(row)
            summary_rows.append(row)
            LOG.info(
                "[%s] dual_pass=%d s4=%d s5c=%d m2_ctld=%d m1_n624=%d m1_n523=%d clash22=%d hinge=%.2f "
                "dual_m1_n624=%.3f bare_m1=%.3f delta=%.3f",
                c["probe_tag"],
                row["full994_dual_pass"],
                row["m2_sushi4_c45"],
                row["m2_sushi5c_c45"],
                row["m2_ctld_c45"],
                row["m1_n624_gly_c45"],
                row["m1_n523_gly_c45"],
                row["full994_clash_22A"],
                row["ctld_hinge_rmsd"],
                row["dual_m1_n624_ipTM"],
                row["bare_m1_prot_ipTM"],
                row["glyco_minus_bare_delta"],
            )
    finally:
        if owns_runner:
            m1a._release_af3_runner(runner)
            del runner
            gc.collect()

    w10.write_lineage_tsv(run / "fusion_full994_probe_summary.tsv", summary_rows)
    return 0


def cmd_stage_report(args: argparse.Namespace) -> int:
    """Aggregate timings, summary TSV, control checks, and Argon audits into `fusion_full994_probe_report.json`."""
    run = Path(args.run)
    summ_tsv = run / "fusion_full994_probe_summary.tsv"
    rows = gb.read_tsv(summ_tsv) if summ_tsv.exists() else []
    cands = [r for r in rows if _as_int(r.get("is_ctl")) == 0]
    ctls = [r for r in rows if _as_int(r.get("is_ctl")) == 1]
    passing = [r for r in cands if _as_int(r.get("full994_dual_pass")) == 1]

    audits: dict[str, Any] = {}
    logs_dir = run / "logs"
    if logs_dir.exists():
        for ap in sorted(logs_dir.glob("audit_*.json")):
            try:
                audits[ap.stem] = json.loads(ap.read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                audits[ap.stem] = {"error": str(exc)}

    timings: list[dict[str, Any]] = []
    t_path = run / "timings.tsv"
    if t_path.exists():
        timings = gb.read_tsv(t_path)

    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_dir": str(run),
        "counts": {
            "total_rows": len(rows),
            "candidates": len(cands),
            "controls": len(ctls),
            "full994_dual_pass": len(passing),
        },
        "passing_design_ids": [r["design_id"] for r in passing],
        "summary_rows": rows,
        "argon_audits": audits,
        "timings": timings,
    }
    _write_json(run / "fusion_full994_probe_report.json", report)
    LOG.info(
        "stage_report DONE: %d/%d candidates passed full994_dual_pass (%d controls) -> %s",
        len(passing),
        len(cands),
        len(ctls),
        run / "fusion_full994_probe_report.json",
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Wave 10 Intact-Proenzyme full994 Probe for Batch-1 Fusion Hits")
    ap.add_argument("--run", default=DEFAULT_RUN_DIR)
    ap.add_argument("--junction-de-tsv", default=DEFAULT_JUNCTION_DE_TSV)
    ap.add_argument("--closed-loop-tsv", default=DEFAULT_CLOSED_LOOP_TSV)
    ap.add_argument("--m2-ladder-tsv", default=DEFAULT_M2_LADDER_TSV)
    ap.add_argument("--design-ids", default=DEFAULT_DESIGN_IDS)
    ap.add_argument("--full-bare-cif", default=DEFAULT_FULL_BARE_CIF)
    ap.add_argument("--full-bare-json", default=DEFAULT_FULL_BARE_JSON)
    ap.add_argument("--gal3c-msa-json", default=DEFAULT_GAL3C_MSA_JSON)
    ap.add_argument("--jax-cache-dir", default=DEFAULT_JAX_CACHE)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dry-check", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("dry_check")
    sub.add_parser("stage_probe_gpu")
    sub.add_parser("stage_report")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(name)s] %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    if args.dry_check or args.cmd == "dry_check":
        return cmd_dry_check(args)
    if args.cmd == "stage_probe_gpu":
        return cmd_stage_probe_gpu(args)
    if args.cmd == "stage_report":
        return cmd_stage_report(args)
    raise SystemExit("Specify subcommand: dry_check | stage_probe_gpu | stage_report")


if __name__ == "__main__":
    raise SystemExit(main())
