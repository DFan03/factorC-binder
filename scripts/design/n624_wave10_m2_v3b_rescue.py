#!/usr/bin/env python3
"""Wave 10 Step-1 M2 Rescue Pipeline (`v3b_s4s5_099` R27 Shave + `v3b_s4s5_052` Clash Shave & Conditional Directed Evolution).

Implements `glyco_binders/docs/WAVE10_1DAY_AUTONOMOUS_PLAN.md` §1.2 to lock `>= 2` distinct
all-beta CTLD-proof M2 backbones (`v3b_s4s5_099` + `v3b_s4s5_052`) passing
`argon_audit.py --check-round --profile m2_anchor --min-pass-count 2` BEFORE Batch-1 Fusion:
  - Panel 1 (`v3b_s4s5_099`, `<= 8` seqs, optional `--include-099-r27-panel`):
      Baseline `v3b_s4s5_099_sa_s15_3_E55Q` (or best clean `099` from `beta2`) + `0/0/0`-clean
      `R27{Q, K, H, S, T, A}` mutants (HARD GUARD forbidding `R27N` -> `N27-F28-T29` sequon!),
      plus `E55D_R27Q` when `E55D` is present.
  - Panel 2 (`v3b_s4s5_052_sa_s10_1`, `<= 12` seqs):
      Auto-inspects `052_sa_s10_1_primary_s1_model.cif` via `n624_wave10_m2_v3b.align_binder_to_full_bare_by_anchor`
      + grafted `A3G3F` (`< 3.0 A` -> `R_gly`) + holo Sushi5 loop `630..669` (`< 2.5 A` -> `R_loop`),
      generating WT + single `R_gly->{A,S,G,T,Q}` + single `R_loop->{A,G}` + top double shaves,
      strictly filtered for `0 Cys / 0 Pro / 0 sequon` AND `net_charge <= -2`.
  - Single Hot-JAX AF3 Pipeline (`AF3HotRunner`, single process, 0 dual-runner VRAM leaks):
      - Stage 1 (`triage`): `549..726 + A3G3F` (`glyco_s1`) on all panel seqs -> `411..726`
        (`ctld_comp_s1`) on every variant with `glyco_s1_ipTM >= 0.65` and `a3g3f_glycan_clash_3A == 0`.
      - Stage 2 (`evo`, conditional): ONLY if `052` has `>= 1` `gly_cl3 == 0, glyco_s1 >= 0.65`
        variant that still flips to CTLD (`fusion_ctld_c45 > 0`), runs `15`-step AF3-guided
        evolution/MCMC mutating ONLY non-core solvent-exposed basic residues (`K/R -> E/D/T/S/Q`)
        + `R_gly` (`0/0/0`, `net_charge <= -2`) on `411..726`, aborting cleanly at step `10` if
        `fusion_ctld_c45 > 0`.
      - Stage 3 (`full_val`): Selects up to `2` top clean variants per distinct BB (`099`, `052`) +
        `2` matched `*_r5_ctl` negative controls (`1` per BB, `>= 5` mutations) -> runs full
        `v3b._evaluate_one_v3b_full_val` (reusing cached `glyco_s1` & `ctld_comp_s1`).
  - Stage 4 (CPU `stage_rescue_reglyco`): Offline `ReGlyco` (`A:624` & `A:523`) ->
    `m2_v3b_summary.tsv` and `m2_v3b_promoted.tsv` matching `argon_audit.py --profile m2_anchor`.
  - Stage 5 (CPU `stage_report`): Aggregates timings, inspections, Stage 1/2/3 decisions, counts,
    and Argon audits into `m2_v3b_rescue_report.json`.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import math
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
import n624_wave10_dryrun as w10  # noqa: E402
import n624_wave10_m1_a as m1a  # noqa: E402
import n624_wave10_m2_v3b as v3b  # noqa: E402
import n624_wave10_m2_v3b_polish as pol  # noqa: E402
import n624_wave10_recovery_dryrun as rec  # noqa: E402
from af3_hall import predictor as hall_pred  # noqa: E402

LOG = logging.getLogger("n624_wave10_m2_v3b_rescue")

# ---------------- Defaults & Constants ----------------
DEFAULT_RUN_DIR = "<DATA_ROOT>/pd/runs/2026-11-28_n624_wave10_m2_v3b_rescue"
DEFAULT_BETA2_RUN = "<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m2_v3b_beta2"
DEFAULT_POLISH_RUN = "<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m2_v3b_polish"
DEFAULT_FULL_BARE_CIF = v3b.DEFAULT_FULL_BARE_CIF
DEFAULT_FULL_BARE_JSON = v3b.DEFAULT_FULL_BARE_JSON
DEFAULT_ARM2_CIF = v3b.DEFAULT_ARM2_CIF
DEFAULT_JAX_CACHE = v3b.DEFAULT_JAX_CACHE
DEFAULT_REGLYCO_BIN = v3b.DEFAULT_REGLYCO_BIN
DEFAULT_REGLYCO_GLYCANS = v3b.DEFAULT_REGLYCO_GLYCANS
DEFAULT_REGLYCO_CACHE = v3b.DEFAULT_REGLYCO_CACHE

BB_099 = "v3b_s4s5_099"
BB_052 = "v3b_s4s5_052"
PARENT_099_E55Q = "v3b_s4s5_099_sa_s15_3_E55Q"
PARENT_099_E55D = "v3b_s4s5_099_sa_s15_3_E55D"
PARENT_099_WT = "v3b_s4s5_099_sa_s15_3"
PARENT_052_ID = "v3b_s4s5_052_sa_s10_1"

# Hard-guarded R27 panel (local 25..29 = ELRFT -> R27N creates forbidden NFT sequon!)
R27_POS_1BASED = 27
R27_IDX0 = 26
R27_ALLOWED_AAS: tuple[str, ...] = ("Q", "K", "H", "S", "T", "A")
R27_FORBIDDEN_AAS: frozenset[str] = frozenset({"N", "C", "P"})

# 052 clash-shave alphabet
SHAVE_GLY_AAS: tuple[str, ...] = ("A", "S", "G", "T", "Q")
SHAVE_LOOP_AAS: tuple[str, ...] = ("A", "S", "G")
SHAVE_DOUBLE_GLY_AAS: tuple[str, ...] = ("A", "S", "G")
EVO_BASIC_REPLACEMENTS: tuple[str, ...] = ("E", "D", "T", "S", "Q")
EVO_RGLY_REPLACEMENTS: tuple[str, ...] = ("A", "S", "G", "T", "Q", "E", "D")

# Tien et al. (2013) theoretical max ASA (A^2) for per-residue RASA
TIEN_MAX_ASA: dict[str, float] = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "E": 223.0, "Q": 225.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}

RESCUE_AF3_BUCKETS: tuple[int, ...] = v3b.V3B_AF3_BUCKETS


def _as_float(val: Any, default: float = 0.0) -> float:
    return v3b._as_float(val, default)


def _as_int(val: Any, default: int = 0) -> int:
    return v3b._as_int(val, default)


def _write_json(path: Path, payload: Any) -> None:
    v3b._write_json(path, payload)


# ---------------- Electrostatics, Hygiene & Seed Loaders ----------------
def compute_net_charge(seq: str) -> int:
    """Compute nominal integer net charge `(K + R) - (D + E)` at physiological pH."""
    s = str(seq or "").strip().upper()
    return (s.count("K") + s.count("R")) - (s.count("D") + s.count("E"))


def compute_electrostatic_stats(seq: str) -> dict[str, Any]:
    """Compute Platinum §1.1 electrostatic descriptors for CTLD resistance."""
    s = str(seq or "").strip().upper()
    n = max(1, len(s))
    basic = s.count("K") + s.count("R")
    acidic = s.count("D") + s.count("E")
    return {
        "net_charge": int(basic - acidic),
        "basic_cnt": int(basic),
        "acidic_cnt": int(acidic),
        "basic_frac": round(basic / n, 4),
        "charged_frac": round((basic + acidic) / n, 4),
    }


def load_beta2_seed_rows(
    beta2_run: Path,
    polish_run: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Load `099` & `052` seed rows from `beta2_run` (with optional `polish_run` fallback for `099`)."""
    beta2_run = Path(beta2_run)
    candidate_tsvs: list[Path] = [
        beta2_run / "m2_v3b_promoted.tsv",
        beta2_run / "m2_v3b_summary.tsv",
        beta2_run / "polish" / "step_a" / "step_a_ctld_triage.tsv",
        beta2_run / "polish" / "step_a" / "step_a_primary_triage.tsv",
        beta2_run / "polish" / "step_b" / "step_b_polished.tsv",
        beta2_run / "polish" / "step_a" / "step_a_deep_mpnn.tsv",
    ]
    if polish_run is not None and str(polish_run).strip():
        pr = Path(polish_run)
        candidate_tsvs.extend(
            [
                pr / "m2_v3b_promoted.tsv",
                pr / "m2_v3b_summary.tsv",
                pr / "polish" / "step_a" / "step_a_ctld_triage.tsv",
                pr / "polish" / "step_a" / "step_a_primary_triage.tsv",
                pr / "polish" / "step_b" / "step_b_polished.tsv",
            ]
        )

    rows_by_id: dict[str, dict[str, Any]] = {}
    for p in candidate_tsvs:
        if not p.exists():
            continue
        for r in gb.read_tsv(p):
            did = str(r.get("design_id") or "").strip()
            if not did:
                continue
            if did not in rows_by_id:
                rec_row = dict(r)
                rec_row["_source_tsv"] = str(p)
                rows_by_id[did] = rec_row
            else:
                # Fill missing metadata columns (e.g. primary_cif) without overwriting fresher summary fields
                for k, v in r.items():
                    if rows_by_id[did].get(k) in (None, "") and v not in (None, ""):
                        rows_by_id[did][k] = v
    return rows_by_id


def resolve_052_primary_cif(
    beta2_run: Path,
    rows_by_id: Mapping[str, Mapping[str, Any]],
    *,
    design_id: str = PARENT_052_ID,
) -> Path:
    """Locate `v3b_s4s5_052_sa_s10_1_primary_s1_model.cif` inside `beta2_run` or row metadata."""
    row = rows_by_id.get(design_id) or {}
    for col in ("primary_cif", "ctld_comp_cif", "glyco_s1_cif"):
        raw = str(row.get(col) or "").strip()
        if raw and Path(raw).exists():
            return Path(raw)

    beta2_run = Path(beta2_run)
    direct_candidates = [
        beta2_run / "polish" / "af3_primary" / f"{design_id.lower()}_primary_s1_model.cif",
        beta2_run / "polish" / "af3_primary" / f"{design_id}_primary_s1_model.cif",
        beta2_run / "v3b" / "af3_primary" / f"{design_id.lower()}_primary_s1_model.cif",
    ]
    for p in direct_candidates:
        if p.exists():
            return p

    for pat in (f"*{design_id.lower()}*primary*model.cif", f"*{design_id}*primary*model.cif", "*052_sa_s10_1*model.cif"):
        hits = sorted(beta2_run.rglob(pat)) if beta2_run.exists() else []
        if hits:
            return hits[0]

    raise FileNotFoundError(
        f"Could not locate {design_id}_primary_s1_model.cif under {beta2_run}"
    )


def _select_best_clean_099_from_beta2(beta2_run: Path) -> dict[str, Any] | None:
    """Return best clean `v3b_s4s5_099` row from `beta2_run` Stage C summary if present."""
    summ_p = Path(beta2_run) / "m2_v3b_summary.tsv"
    if not summ_p.exists():
        return None
    cands = [
        dict(r)
        for r in gb.read_tsv(summ_p)
        if str(r.get("parent_backbone_id") or "").strip() == BB_099
        and _as_int(r.get("is_ctl")) != 1
        and str(r.get("sequence") or "").strip()
        and w10.count_seq_hygiene(str(r.get("sequence") or "").strip().upper())["hygiene_000_ok"] == 1
    ]
    if not cands:
        return None
    cands.sort(
        key=lambda r: (
            -_as_int(r.get("m2_v3b_pass")),
            _as_int(r.get("intra_anchor_clash_22A"), 999),
            _as_int(r.get("full_bare_clash_3A"), 999),
            _as_int(r.get("fusion_ctld_c45"), 999),
            -_as_float(r.get("glyco_3seed_mean_ipTM", r.get("glyco_s1_ipTM"))),
            -_as_float(r.get("ctld_comp_ipTM")),
            str(r.get("design_id") or ""),
        )
    )
    return cands[0]


# ---------------- Panel 1: 099 R27 Tight-H-Bond Shave ----------------
def build_099_r27_panel(
    rows_by_id: Mapping[str, Mapping[str, Any]],
    *,
    beta2_run: Path | None = None,
    pos_idx0: int = R27_IDX0,
    expected_wt: str = "R",
    mutant_aas: Sequence[str] = R27_ALLOWED_AAS,
    max_seqs: int = 8,
) -> list[dict[str, Any]]:
    """Build `<= 8` `0/0/0`-verified `099` baseline + `R27{Q, K, H, S, T, A}` panel (HARD-GUARDING `R27N`!)."""
    norm_aas = [str(aa).strip().upper() for aa in mutant_aas if str(aa).strip()]
    for aa in norm_aas:
        if aa in R27_FORBIDDEN_AAS:
            raise ValueError(
                f"Forbidden amino acid {aa!r} at R{pos_idx0 + 1} (R27N creates N27-F28-T29 sequon; C/P forbidden)"
            )

    # Resolve E55Q sequence (direct lookup, or derive from WT at pos 55)
    e55q_seq = str((rows_by_id.get(PARENT_099_E55Q) or {}).get("sequence") or "").strip().upper()
    e55d_seq = str((rows_by_id.get(PARENT_099_E55D) or {}).get("sequence") or "").strip().upper()
    wt_099_seq = str((rows_by_id.get(PARENT_099_WT) or {}).get("sequence") or "").strip().upper()
    if not e55q_seq and wt_099_seq:
        if len(wt_099_seq) <= pol.PANEL_099_E55_IDX0 or wt_099_seq[pol.PANEL_099_E55_IDX0] != "E":
            raise ValueError(f"Cannot derive E55Q from {PARENT_099_WT}: pos 55 is not 'E'")
        e55q_seq = wt_099_seq[: pol.PANEL_099_E55_IDX0] + "Q" + wt_099_seq[pol.PANEL_099_E55_IDX0 + 1 :]
    if not e55d_seq and wt_099_seq and len(wt_099_seq) > pol.PANEL_099_E55_IDX0 and wt_099_seq[pol.PANEL_099_E55_IDX0] == "E":
        e55d_seq = wt_099_seq[: pol.PANEL_099_E55_IDX0] + "D" + wt_099_seq[pol.PANEL_099_E55_IDX0 + 1 :]

    if not e55q_seq:
        raise KeyError(
            f"Missing {PARENT_099_E55Q} (and fallback {PARENT_099_WT}) in beta2/polish seed tables"
        )
    if len(e55q_seq) <= int(pos_idx0) or e55q_seq[int(pos_idx0)] != str(expected_wt).upper():
        got = e55q_seq[int(pos_idx0)] if len(e55q_seq) > int(pos_idx0) else "<OOB>"
        raise ValueError(
            f"Expected {expected_wt!r} at 1-based pos {pos_idx0 + 1} of {PARENT_099_E55Q}, got {got!r}"
        )

    pos_1based = int(pos_idx0) + 1
    panel: list[dict[str, Any]] = []
    seen_seqs: set[str] = set()

    def _append_clean(design_id: str, parent_wt: str, mut_set: str, seq: str, track: str) -> None:
        if len(panel) >= int(max_seqs):
            return
        seq_u = str(seq).strip().upper()
        if seq_u in seen_seqs:
            return
        hyg = w10.count_seq_hygiene(seq_u)
        if hyg["hygiene_000_ok"] != 1:
            raise ValueError(f"099 panel variant {design_id} failed 0/0/0 hygiene: {hyg}")
        seen_seqs.add(seq_u)
        panel.append(
            {
                **w10.make_lineage_fields(
                    module_role="M2_V3B_RESCUE_099",
                    parent_backbone_id=BB_099,
                    sequence_track=track,
                    parent_wt_id=parent_wt,
                    mutation_set=mut_set,
                    oracle_seed="1",
                    seq=seq_u,
                ),
                "design_id": design_id,
                "active_arm": v3b.ARM_V3B,
                "panel_group": "099_r27",
                **hyg,
                **compute_electrostatic_stats(seq_u),
            }
        )

    # 1. Baseline: best clean 099 from beta2 Stage C (if different) and E55Q WT
    best_b2 = _select_best_clean_099_from_beta2(beta2_run) if beta2_run is not None else None
    if best_b2 is not None and str(best_b2.get("design_id") or "").strip() not in ("", PARENT_099_E55Q):
        _append_clean(
            str(best_b2["design_id"]).strip(),
            PARENT_099_WT,
            str(best_b2.get("mutation_set") or "beta2_best"),
            str(best_b2["sequence"]),
            "rescue_099_beta2_best",
        )
    _append_clean(PARENT_099_E55Q, PARENT_099_WT, "E55Q", e55q_seq, "rescue_099_baseline")

    # 2. All 6 clean R27{Q, K, H, S, T, A} mutants on E55Q
    for aa in norm_aas:
        if aa == expected_wt.upper():
            continue
        mut_seq = e55q_seq[: int(pos_idx0)] + aa + e55q_seq[int(pos_idx0) + 1 :]
        # Extra explicit sequon guard around pos 27
        if w10.count_seq_hygiene(mut_seq)["sequon_cnt"] > 0:
            raise ValueError(f"Sequon created by R{pos_1based}{aa} on {PARENT_099_E55Q}!")
        _append_clean(
            f"{PARENT_099_E55Q}_R{pos_1based}{aa}",
            PARENT_099_E55Q,
            f"E55Q,R{pos_1based}{aa}",
            mut_seq,
            "rescue_099_r27_shave",
        )

    # 3. Optional E55D + R27Q (deepens charge & tests E55D arm) up to max_seqs (8)
    if e55d_seq and len(e55d_seq) > int(pos_idx0) and e55d_seq[int(pos_idx0)] == expected_wt.upper():
        for aa in ("Q", "S", "T"):
            if len(panel) >= int(max_seqs):
                break
            if aa not in norm_aas:
                continue
            m_seq = e55d_seq[: int(pos_idx0)] + aa + e55d_seq[int(pos_idx0) + 1 :]
            if w10.count_seq_hygiene(m_seq)["hygiene_000_ok"] == 1:
                _append_clean(
                    f"{PARENT_099_E55D}_R{pos_1based}{aa}",
                    PARENT_099_E55D,
                    f"E55D,R{pos_1based}{aa}",
                    m_seq,
                    "rescue_099_e55d_r27_shave",
                )

    return panel[: int(max_seqs)]


# ---------------- Panel 2: 052 Auto-Inspection & Clash-Shave Panel ----------------
def _project_arm2_a3g3f_to_full_bare(
    full_bare_atoms: Sequence[Mapping[str, Any]],
    arm2_a3g3f_atoms: Sequence[Mapping[str, Any]],
) -> np.ndarray:
    """Project all 12 A3G3F sugar heavy atoms onto `full_bare` via Sushi4 `549..611` Kabsch alignment."""
    fb_ca = {
        int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64)
        for a in full_bare_atoms
        if str(a["chain"]) == "A" and str(a["atom"]).strip() == "CA"
    }
    arm2_s4_ca = {
        int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64)
        for a in arm2_a3g3f_atoms
        if str(a["chain"]) == "A"
        and str(a["atom"]).strip() == "CA"
        and cc.ARM2_S4_RANGE[0] <= int(a["resnum"]) <= cc.ARM2_S4_RANGE[1]
    }
    rot_g, trans_g, _ = cc.kabsch_align(
        np.asarray([arm2_s4_ca[r] for r in range(cc.ARM2_S4_RANGE[0], cc.ARM2_S4_RANGE[1] + 1)], dtype=np.float64),
        np.asarray([fb_ca[r] for r in range(v3b.FB_S4_RANGE[0], v3b.FB_S4_RANGE[1] + 1)], dtype=np.float64),
    )
    gly_hv = np.asarray(
        [a["xyz"] for a in arm2_a3g3f_atoms if str(a["chain"]) in set(cc.A3G3F_ALL_SUGAR_CHAINS)],
        dtype=np.float64,
    )
    return gly_hv @ rot_g + trans_g


def inspect_052_clashes(
    cif_path: Path,
    full_bare_atoms: Sequence[Mapping[str, Any]],
    arm2_a3g3f_atoms: Sequence[Mapping[str, Any]],
    *,
    gly_cutoff: float = 3.0,
    loop_cutoff: float = 2.5,
    target_fb_start: int = 549,
) -> dict[str, Any]:
    """Auto-inspect `052_sa_s10_1` CIF for `R_gly` (`< 3.0 A` to grafted A3G3F) & `R_loop` (`< 2.5 A` to holo loop `630..669`)."""
    holo_atoms = cc.parse_struct_heavy_atoms(Path(cif_path))
    b_al_atoms, align_rmsd = v3b.align_binder_to_full_bare_by_anchor(
        holo_atoms, full_bare_atoms, active_arm=v3b.ARM_V3B
    )
    gly_fb = _project_arm2_a3g3f_to_full_bare(full_bare_atoms, arm2_a3g3f_atoms)

    # 1. R_gly: per-residue heavy-atom clashes (< gly_cutoff) to grafted 12-sugar A3G3F
    b_al_by_res: dict[int, list[Mapping[str, Any]]] = {}
    for a in b_al_atoms:
        b_al_by_res.setdefault(int(a["resnum"]), []).append(a)

    r_gly_hits: list[dict[str, Any]] = []
    total_gly_clash_atoms = 0
    for rnum in sorted(b_al_by_res):
        r_atoms = b_al_by_res[rnum]
        pts = np.asarray([a["xyz"] for a in r_atoms], dtype=np.float64)
        dm = np.linalg.norm(pts[:, None, :] - gly_fb[None, :, :], axis=-1)
        min_d = float(dm.min())
        n_cl = int(np.sum(dm.min(axis=1) < float(gly_cutoff)))
        if n_cl > 0:
            total_gly_clash_atoms += n_cl
            aa1 = cc.AA3_TO_1.get(str(r_atoms[0]["comp"]).upper(), "X")
            r_gly_hits.append(
                {
                    "resnum": int(rnum),
                    "aa1": aa1,
                    "n_clash_atoms": int(n_cl),
                    "min_dist_a": round(min_d, 4),
                }
            )
    r_gly_hits.sort(key=lambda x: (float(x["min_dist_a"]), -int(x["n_clash_atoms"]), int(x["resnum"])))

    # 2. R_loop: per-residue heavy-atom clashes (< loop_cutoff) to holo Sushi5 loop 630..669
    a_holo = [a for a in holo_atoms if str(a["chain"]) == "A" and str(a.get("group", "ATOM")).upper() == "ATOM"]
    b_holo = [a for a in holo_atoms if str(a["chain"]) == "B" and str(a.get("group", "ATOM")).upper() == "ATOM"]
    min_a_res = min((int(a["resnum"]) for a in a_holo), default=1)
    # Handle both 1-based cropped 549..726 (res 1..178) and full_bare-numbered Chain A
    fb_off = 0 if (min_a_res >= 400 or len({int(a["resnum"]) for a in a_holo}) >= 900) else (int(target_fb_start) - 1)
    loop_lo, loop_hi = v3b.FB_S5_DISORDERED_LOOP_RANGE
    loop_pts = np.asarray(
        [a["xyz"] for a in a_holo if loop_lo <= (int(a["resnum"]) + fb_off) <= loop_hi],
        dtype=np.float64,
    )

    b_holo_by_res: dict[int, list[Mapping[str, Any]]] = {}
    for a in b_holo:
        b_holo_by_res.setdefault(int(a["resnum"]), []).append(a)

    r_loop_hits: list[dict[str, Any]] = []
    total_loop_clash_atoms = 0
    if len(loop_pts) > 0:
        for rnum in sorted(b_holo_by_res):
            r_atoms = b_holo_by_res[rnum]
            pts = np.asarray([a["xyz"] for a in r_atoms], dtype=np.float64)
            dm = np.linalg.norm(pts[:, None, :] - loop_pts[None, :, :], axis=-1)
            min_d = float(dm.min())
            n_cl = int(np.sum(dm.min(axis=1) < float(loop_cutoff)))
            if n_cl > 0:
                total_loop_clash_atoms += n_cl
                aa1 = cc.AA3_TO_1.get(str(r_atoms[0]["comp"]).upper(), "X")
                r_loop_hits.append(
                    {
                        "resnum": int(rnum),
                        "aa1": aa1,
                        "n_clash_atoms": int(n_cl),
                        "min_dist_a": round(min_d, 4),
                    }
                )
    r_loop_hits.sort(key=lambda x: (float(x["min_dist_a"]), -int(x["n_clash_atoms"]), int(x["resnum"])))

    b_seq = "".join(
        cc.AA3_TO_1.get(str(b_holo_by_res[r][0]["comp"]).upper(), "X")
        for r in sorted(b_holo_by_res)
    )
    return {
        "cif_path": str(cif_path),
        "align_rmsd": float(align_rmsd),
        "binder_len": len(b_seq),
        "binder_seq_from_cif": b_seq,
        "total_gly_clash_atoms": int(total_gly_clash_atoms),
        "total_loop_clash_atoms": int(total_loop_clash_atoms),
        "r_gly_hits": r_gly_hits,
        "r_loop_hits": r_loop_hits,
        "r_gly_resnums": [int(x["resnum"]) for x in r_gly_hits],
        "r_loop_resnums": [int(x["resnum"]) for x in r_loop_hits],
    }


def _apply_point_muts(seq: str, muts: Sequence[tuple[int, str]]) -> tuple[str, str]:
    """Apply 1-based `(pos, new_aa)` mutations and return `(mut_seq, mutation_label)`."""
    chars = list(str(seq).strip().upper())
    tags: list[str] = []
    for pos1, new_aa in muts:
        idx0 = int(pos1) - 1
        if idx0 < 0 or idx0 >= len(chars):
            raise IndexError(f"Mutation position {pos1} out of bounds for length {len(chars)}")
        wt_aa = chars[idx0]
        na = str(new_aa).strip().upper()
        if na == wt_aa:
            continue
        chars[idx0] = na
        tags.append(f"{wt_aa}{pos1}{na}")
    return "".join(chars), "_".join(tags) if tags else "WT"


def build_052_shave_panel(
    wt_seq: str,
    inspection: Mapping[str, Any],
    *,
    parent_id: str = PARENT_052_ID,
    max_seqs: int = 12,
    max_net_charge: int = -2,
) -> list[dict[str, Any]]:
    """Build `<= 12` `0/0/0` panel for `052`: ALWAYS includes WT + `R_gly` + `R_loop` + top double shaves."""
    wt_u = str(wt_seq).strip().upper()
    if w10.count_seq_hygiene(wt_u)["hygiene_000_ok"] != 1:
        raise ValueError(f"052 WT sequence {parent_id} failed 0/0/0 hygiene")

    wt_net = compute_net_charge(wt_u)
    r_gly_list = [int(r) for r in (inspection.get("r_gly_resnums") or []) if 1 <= int(r) <= len(wt_u)]
    r_loop_list = [int(r) for r in (inspection.get("r_loop_resnums") or []) if 1 <= int(r) <= len(wt_u)]

    panel: list[dict[str, Any]] = []
    seen_seqs: set[str] = set()

    def _try_add(design_id: str, seq: str, mut_set: str, track: str, *, charge_cap: int | None) -> bool:
        if len(panel) >= int(max_seqs):
            return False
        s_u = str(seq).strip().upper()
        if s_u in seen_seqs:
            return False
        hyg = w10.count_seq_hygiene(s_u)
        if hyg["hygiene_000_ok"] != 1:
            return False
        estats = compute_electrostatic_stats(s_u)
        if charge_cap is not None and int(estats["net_charge"]) > int(charge_cap):
            return False
        seen_seqs.add(s_u)
        panel.append(
            {
                **w10.make_lineage_fields(
                    module_role="M2_V3B_RESCUE_052",
                    parent_backbone_id=BB_052,
                    sequence_track=track,
                    parent_wt_id=parent_id,
                    mutation_set=mut_set,
                    oracle_seed="1",
                    seq=s_u,
                ),
                "design_id": design_id,
                "active_arm": v3b.ARM_V3B,
                "panel_group": "052_shave",
                **hyg,
                **estats,
            }
        )
        return True

    # 1. ALWAYS include WT baseline regardless of max_net_charge (live holo AF3 +A3G3F & 411..726!)
    _try_add(parent_id, wt_u, "WT", "rescue_052_wt", charge_cap=None)

    def _populate_shaves(cap: int) -> None:
        # 2. Single shaves on top R_gly (-> A, S, G, T, Q excluding WT AA)
        if r_gly_list:
            rg0 = r_gly_list[0]
            for aa in SHAVE_GLY_AAS:
                if wt_u[rg0 - 1] == aa:
                    continue
                mseq, tag = _apply_point_muts(wt_u, [(rg0, aa)])
                _try_add(f"{parent_id}_{tag}", mseq, tag, "rescue_052_rgly_single", charge_cap=cap)

        # 3. Single shaves on top R_loop (-> A, S, G excluding WT AA)
        if r_loop_list:
            rl0 = r_loop_list[0]
            for aa in SHAVE_LOOP_AAS:
                if wt_u[rl0 - 1] == aa:
                    continue
                mseq, tag = _apply_point_muts(wt_u, [(rl0, aa)])
                _try_add(f"{parent_id}_{tag}", mseq, tag, "rescue_052_rloop_single", charge_cap=cap)

        # 4. Top double shaves: (R_gly[0] -> A/S/G) x (R_loop[0] -> A/S/G)
        if r_gly_list and r_loop_list and r_gly_list[0] != r_loop_list[0]:
            rg0, rl0 = r_gly_list[0], r_loop_list[0]
            for ga in SHAVE_DOUBLE_GLY_AAS:
                if wt_u[rg0 - 1] == ga:
                    continue
                for la in SHAVE_LOOP_AAS:
                    if wt_u[rl0 - 1] == la:
                        continue
                    mseq, tag = _apply_point_muts(wt_u, [(rg0, ga), (rl0, la)])
                    _try_add(f"{parent_id}_{tag}", mseq, tag.replace("_", ","), "rescue_052_double_shave", charge_cap=cap)

        # 5. If room remains and multiple R_gly residues exist, add R_gly[1] singles + R_gly[0]xR_gly[1] doubles
        if len(r_gly_list) >= 2 and len(panel) < int(max_seqs):
            rg0, rg1 = r_gly_list[0], r_gly_list[1]
            for aa in SHAVE_DOUBLE_GLY_AAS:
                if wt_u[rg1 - 1] == aa:
                    continue
                mseq, tag = _apply_point_muts(wt_u, [(rg1, aa)])
                _try_add(f"{parent_id}_{tag}", mseq, tag, "rescue_052_rgly2_single", charge_cap=cap)
            for ga0 in SHAVE_DOUBLE_GLY_AAS:
                if wt_u[rg0 - 1] == ga0:
                    continue
                for ga1 in SHAVE_DOUBLE_GLY_AAS:
                    if wt_u[rg1 - 1] == ga1:
                        continue
                    mseq, tag = _apply_point_muts(wt_u, [(rg0, ga0), (rg1, ga1)])
                    _try_add(f"{parent_id}_{tag}", mseq, tag.replace("_", ","), "rescue_052_rgly_double", charge_cap=cap)

    primary_cap = max(int(max_net_charge), wt_net)
    _populate_shaves(primary_cap)
    # Fallback to wt_net + 1 ONLY if 0 shaves survived (e.g. acidic R_gly shaved on a wt_net == -2 binder)
    if len(panel) <= 1 and wt_net <= int(max_net_charge):
        _populate_shaves(wt_net + 1)

    return panel[: int(max_seqs)]


# ---------------- Stage 1 Triage Scoring ----------------
def _compute_live_holo_glycan_clash(cif_path: Path, *, cutoff: float = 3.0) -> int:
    """Count `< cutoff` heavy-atom clashes between Chain B and AF3's live predicted sugar chains."""
    atoms = cc.parse_struct_heavy_atoms(Path(cif_path))
    b_xyz = np.asarray(
        [a["xyz"] for a in atoms if str(a["chain"]) == "B" and str(a.get("group", "ATOM")).upper() == "ATOM"],
        dtype=np.float64,
    )
    g_xyz = np.asarray(
        [a["xyz"] for a in atoms if str(a["chain"]) in set(cc.A3G3F_ALL_SUGAR_CHAINS)],
        dtype=np.float64,
    )
    if len(b_xyz) == 0 or len(g_xyz) == 0:
        return 0
    return int(cc.pair_clash_count(b_xyz, g_xyz, cutoff=float(cutoff)))


def _eval_triage_glyco_s1(
    *,
    runner: Any,
    rescue_dir: Path,
    cand: Mapping[str, Any],
    tgts: Mapping[str, Any],
    full_bare_atoms: Sequence[Mapping[str, Any]],
    arm2_atoms: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Run/load `549..726 + A3G3F` (`glyco_s1`) and compute full geometry + live holo glycan metrics."""
    did = str(cand["design_id"])
    seq = str(cand["sequence"]).strip().upper()
    jn_g1 = f"{did}_glyco_s1".lower()
    pl_g1 = hall_pred.build_af3_glyco_json(
        name=jn_g1,
        target_seq=tgts["primary_seq"],
        target_n624_1based=int(tgts["primary_n624_pos"]),
        glycoform="A3G3F",
        binder_seq=seq,
        target_msa_fields=tgts["primary_msa"],
        seed=1,
    )
    # Cache directly in rescue_dir/af3_val/glyco so Stage 3 v3b._evaluate_one_v3b_full_val reuses it!
    cp_g1, sm_g1, cf_g1 = rec._run_or_load_af3(runner, rescue_dir / "af3_val" / "glyco", jn_g1, pl_g1)
    m_g1 = w10.compute_m2_af3_metrics(cif_path=cp_g1, summary=sm_g1, confidences=cf_g1, ref_design_path=None)
    g_ip1 = round(float(gb.extract_af3_chain_iptms(sm_g1, bare=False)["glyco_binder_vs_target_iptm"]), 4)
    c_g1 = v3b.score_v3b_af3_contacts(cp_g1, fb_start=int(tgts["primary_fb_start"]))
    g1_atoms = cc.parse_struct_heavy_atoms(cp_g1)
    ev_g1 = v3b.evaluate_v3b_geometry_in_full_bare(g1_atoms, full_bare_atoms, arm2_atoms, active_arm=v3b.ARM_V3B)
    ev_clean = {k: v for k, v in ev_g1.items() if not k.startswith("_")}
    live_gly_cl3 = _compute_live_holo_glycan_clash(cp_g1, cutoff=3.0)

    is_052_wt = str(cand.get("sequence_track") or "").strip() == "rescue_052_wt"
    gly_clear_live_or_graft = (int(ev_clean["a3g3f_glycan_clash_3A"]) == 0) or (int(live_gly_cl3) == 0)
    out = dict(cand)
    out.update(
        {
            "glyco_s1_ipTM": g_ip1,
            "glyco_ipSAE": m_g1["ipSAE"],
            "binder_pLDDT": m_g1["binder_pLDDT"],
            **c_g1,
            **ev_clean,
            "holo_glycan_clash_3A": int(live_gly_cl3),
            "glyco_s1_cif": str(cp_g1),
            "advance_to_ctld": int(is_052_wt or (g_ip1 >= 0.65 and gly_clear_live_or_graft)),
        }
    )
    return out


def _eval_triage_ctld_s1(
    *,
    runner: Any,
    rescue_dir: Path,
    gly_row: Mapping[str, Any],
    tgts: Mapping[str, Any],
    full_bare_atoms: Sequence[Mapping[str, Any]],
    arm2_atoms: Sequence[Mapping[str, Any]],
    out_subdir: Path | None = None,
    job_name_override: str | None = None,
) -> dict[str, Any]:
    """Run/load `411..726` (`ctld_comp_s1`) and score CTLD competition + anchor clashes."""
    did = str(gly_row["design_id"])
    seq = str(gly_row["sequence"]).strip().upper()
    jn_c = (job_name_override or f"{did}_ctld_comp_s1").lower()
    pl_c = hall_pred.build_af3_glyco_json(
        name=jn_c,
        target_seq=tgts["ctld_seq"],
        target_n624_1based=int(tgts["ctld_n624_pos"]),
        glycoform=None,
        binder_seq=seq,
        target_msa_fields=tgts["ctld_msa"],
        seed=1,
    )
    # Cache directly in rescue_dir/af3_ctld_comp so Stage 3 v3b._evaluate_one_v3b_full_val reuses it!
    c_dir = out_subdir if out_subdir is not None else (rescue_dir / "af3_ctld_comp")
    cp_c, sm_c, cf_c = rec._run_or_load_af3(runner, c_dir, jn_c, pl_c)
    m_c = w10.compute_m2_af3_metrics(cif_path=cp_c, summary=sm_c, confidences=cf_c, ref_design_path=None)
    c_c = v3b.score_v3b_af3_contacts(cp_c, fb_start=int(tgts["ctld_fb_start"]))
    c_atoms = cc.parse_struct_heavy_atoms(cp_c)
    ev_c = v3b.evaluate_v3b_geometry_in_full_bare(c_atoms, full_bare_atoms, arm2_atoms, active_arm=v3b.ARM_V3B)
    ev_clean = {k: v for k, v in ev_c.items() if not k.startswith("_")}

    out = dict(gly_row)
    out.update(
        {
            "ctld_comp_ipTM": m_c["ipTM"],
            "ctld_comp_ipSAE": m_c["ipSAE"],
            "fusion_ctld_c45": int(c_c["fusion_ctld_c45"]),
            "ctld_m2_sushi4_c45": int(c_c["m2_sushi4_c45"]),
            "ctld_m2_sushi5c_c45": int(c_c["m2_sushi5c_c45"]),
            "ctld_holo_loop_clash_25A": int(c_c["holo_loop_clash_25A"]),
            "holo_loop_clash_25A": max(_as_int(gly_row.get("holo_loop_clash_25A"), 0), int(c_c["holo_loop_clash_25A"])),
            "ctld_intra_anchor_clash_22A": int(ev_clean["intra_anchor_clash_22A"]),
            "intra_anchor_clash_22A": max(
                _as_int(gly_row.get("intra_anchor_clash_22A"), 0), int(ev_clean["intra_anchor_clash_22A"])
            ),
            "ctld_full_bare_clash_3A": int(ev_clean["full_bare_clash_3A"]),
            "full_bare_clash_3A": max(_as_int(gly_row.get("full_bare_clash_3A"), 0), int(ev_clean["full_bare_clash_3A"])),
            "ctld_a3g3f_glycan_clash_3A": int(ev_clean["a3g3f_glycan_clash_3A"]),
            "a3g3f_glycan_clash_3A": max(
                _as_int(gly_row.get("a3g3f_glycan_clash_3A"), 0), int(ev_clean["a3g3f_glycan_clash_3A"])
            ),
            "ctld_comp_cif": str(cp_c),
        }
    )
    out["ctld_rescue_pass"] = int(
        _as_int(out["fusion_ctld_c45"], 999) == 0
        and _as_float(out["ctld_comp_ipTM"]) >= 0.70
        and _as_int(out["intra_anchor_clash_22A"], 999) == 0
        and _as_int(out["a3g3f_glycan_clash_3A"], 999) == 0
        and _as_int(out["holo_loop_clash_25A"], 999) == 0
    )
    return out


# ---------------- Stage 2: Conditional AF3-Guided Directed Evolution for 052 ----------------
def identify_052_evo_mutable_positions(
    cif_path: Path,
    seq: str,
    r_gly_resnums: Sequence[int] = (),
    *,
    min_rasa: float = 0.20,
    interface_cutoff: float = 4.5,
) -> dict[int, tuple[str, ...]]:
    """Return `{pos_1based: allowed_aa_tuple}` for non-core solvent-exposed `K/R -> E/D/T/S/Q` + `R_gly`."""
    seq_u = str(seq).strip().upper()
    atoms = cc.parse_struct_heavy_atoms(Path(cif_path))
    a_xyz = np.asarray(
        [a["xyz"] for a in atoms if str(a["chain"]) == "A" and str(a.get("group", "ATOM")).upper() == "ATOM"],
        dtype=np.float64,
    )
    b_atoms = [a for a in atoms if str(a["chain"]) == "B" and str(a.get("group", "ATOM")).upper() == "ATOM"]
    if not b_atoms:
        return {}

    b_xyz = np.asarray([a["xyz"] for a in b_atoms], dtype=np.float64)
    b_els = [str(a.get("el") or "C") for a in b_atoms]
    atom_sasa = cc.shrake_rupley_atom_sasa(b_xyz, b_els)

    by_res: dict[int, list[int]] = {}
    for idx, a in enumerate(b_atoms):
        by_res.setdefault(int(a["resnum"]), []).append(idx)

    mutable_non_iface: dict[int, tuple[str, ...]] = {}
    mutable_exposed_basic: dict[int, tuple[str, ...]] = {}
    for rnum in sorted(by_res):
        if rnum < 1 or rnum > len(seq_u):
            continue
        aa1 = seq_u[rnum - 1]
        idxs = by_res[rnum]
        res_sasa = float(atom_sasa[idxs].sum())
        rasa = res_sasa / float(TIEN_MAX_ASA.get(aa1, 180.0))
        if rasa < float(min_rasa):
            continue  # Buried core -> strictly LOCKED!
        if aa1 in ("K", "R"):
            r_pts = b_xyz[idxs]
            min_d = (
                float(np.linalg.norm(r_pts[:, None, :] - a_xyz[None, :, :], axis=-1).min())
                if len(a_xyz) > 0
                else 99.0
            )
            mutable_exposed_basic[rnum] = EVO_BASIC_REPLACEMENTS
            if min_d > float(interface_cutoff):
                mutable_non_iface[rnum] = EVO_BASIC_REPLACEMENTS

    mutable = dict(mutable_non_iface if mutable_non_iface else mutable_exposed_basic)
    for rg in r_gly_resnums:
        r_i = int(rg)
        if 1 <= r_i <= len(seq_u):
            wt_aa = seq_u[r_i - 1]
            choices = tuple(aa for aa in EVO_RGLY_REPLACEMENTS if aa != wt_aa)
            if choices:
                mutable[r_i] = choices
    return mutable


def should_trigger_052_stage2_evo(ctld_rows: Sequence[Mapping[str, Any]]) -> tuple[bool, dict[str, Any] | None]:
    """Trigger Stage 2 ONLY if `052` has 0 CTLD passers AND `>= 1` `gly_cl3==0, glyco_s1>=0.65` variant flipping to CTLD."""
    r052 = [dict(r) for r in ctld_rows if str(r.get("parent_backbone_id") or "").strip() == BB_052]
    if any(_as_int(r.get("fusion_ctld_c45"), 999) == 0 and _as_float(r.get("ctld_comp_ipTM")) >= 0.70 for r in r052):
        return False, None
    flippers = [
        r
        for r in r052
        if _as_float(r.get("glyco_s1_ipTM")) >= 0.65
        and _as_int(r.get("a3g3f_glycan_clash_3A"), 999) == 0
        and _as_int(r.get("fusion_ctld_c45"), 0) > 0
    ]
    if not flippers:
        return False, None
    flippers.sort(
        key=lambda r: (
            _as_int(r.get("fusion_ctld_c45"), 999),
            -_as_float(r.get("glyco_s1_ipTM")),
            -_as_float(r.get("glyco_ipSAE")),
            str(r.get("design_id") or ""),
        )
    )
    return True, flippers[0]


def _evo_fitness(ev: Mapping[str, Any]) -> float:
    ctld = _as_int(ev.get("fusion_ctld_c45"), 999)
    gly3 = _as_int(ev.get("ctld_a3g3f_glycan_clash_3A", ev.get("a3g3f_glycan_clash_3A")), 0)
    fb3 = _as_int(ev.get("ctld_full_bare_clash_3A", ev.get("full_bare_clash_3A")), 0)
    loop25 = _as_int(ev.get("ctld_holo_loop_clash_25A", ev.get("holo_loop_clash_25A")), 0)
    bonus = 1.0 if (ctld == 0 and gly3 == 0 and loop25 == 0) else 0.0
    return round(
        float(
            bonus
            + _as_float(ev.get("ctld_comp_ipTM"))
            + 0.5 * _as_float(ev.get("ctld_comp_ipSAE"))
            - 0.05 * ctld
            - 0.10 * gly3
            - 0.10 * fb3
            - 0.10 * loop25
        ),
        4,
    )


def run_052_directed_evolution(
    *,
    runner: Any,
    rescue_dir: Path,
    seed_row: Mapping[str, Any],
    r_gly_resnums: Sequence[int],
    tgts: Mapping[str, Any],
    full_bare_atoms: Sequence[Mapping[str, Any]],
    arm2_atoms: Sequence[Mapping[str, Any]],
    max_steps: int = 15,
    abort_step: int = 10,
    seed: int = 4201,
    max_net_charge: int = -2,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], dict[str, Any]]:
    """Run conditional `15`-step AF3-guided MCMC/evolution on `052` (`411..726`), aborting at step `10` if `ctld > 0`."""
    seed_seq = str(seed_row["sequence"]).strip().upper()
    seed_cif = Path(str(seed_row.get("glyco_s1_cif") or seed_row.get("ctld_comp_cif") or ""))
    mutable = identify_052_evo_mutable_positions(seed_cif, seed_seq, r_gly_resnums=r_gly_resnums)
    evo_dir = rescue_dir / "stage2_evo"
    evo_dir.mkdir(parents=True, exist_ok=True)

    if not mutable:
        dec = {
            "triggered": True,
            "skipped": False,
            "reason": "no_mutable_exposed_basic_or_rgly_positions",
            "seed_design_id": str(seed_row["design_id"]),
            "steps_run": 0,
            "aborted_at_step10": False,
            "ctld_cleared": False,
        }
        return None, [], dec

    rng = np.random.default_rng(int(seed))
    mut_positions = sorted(mutable.keys())
    cur_seq = seed_seq
    cur_ev = dict(seed_row)
    cur_fit = _evo_fitness(cur_ev)
    best_seq = cur_seq
    best_ev = dict(cur_ev)
    best_fit = cur_fit
    best_step = 0
    seen_seqs: set[str] = {seed_seq}
    trace: list[dict[str, Any]] = []
    aborted_at_step10 = False

    for step in range(1, int(max_steps) + 1):
        # Propose a clean 1- or 2-point mutant strictly inside mutable positions
        # Allow monotonic charge step-down when cur_net > max_net_charge so high-charge seeds never deadlock!
        cur_net = compute_net_charge(cur_seq)
        prop_charge_cap = max(int(max_net_charge), cur_net - 1)
        prop_seq = None
        prop_tag = ""
        for _ in range(64):
            n_mut = 2 if (len(mut_positions) >= 2 and float(rng.random()) < 0.25) else 1
            chosen_pos = rng.choice(mut_positions, size=n_mut, replace=False).tolist()
            muts: list[tuple[int, str]] = []
            for p1 in chosen_pos:
                wt_aa = cur_seq[int(p1) - 1]
                opts = [aa for aa in mutable[int(p1)] if aa != wt_aa]
                if not opts:
                    continue
                muts.append((int(p1), str(opts[int(rng.integers(0, len(opts)))])))
            if not muts:
                continue
            cand_seq, cand_tag = _apply_point_muts(cur_seq, muts)
            if cand_seq in seen_seqs:
                continue
            if w10.count_seq_hygiene(cand_seq)["hygiene_000_ok"] != 1:
                continue
            if compute_net_charge(cand_seq) > prop_charge_cap:
                continue
            prop_seq = cand_seq
            prop_tag = cand_tag
            break

        if prop_seq is None:
            LOG.info("Stage 2 evo exhausted unique clean proposals at step %d", step)
            break

        seen_seqs.add(prop_seq)
        step_did = f"{seed_row['design_id']}_evo_s{step:02d}"
        step_row = {
            **w10.make_lineage_fields(
                module_role="M2_V3B_RESCUE_052_EVO",
                parent_backbone_id=BB_052,
                sequence_track="rescue_052_evo",
                parent_wt_id=str(seed_row["design_id"]),
                mutation_set=prop_tag.replace("_", ","),
                oracle_seed="1",
                seq=prop_seq,
            ),
            "design_id": step_did,
            "active_arm": v3b.ARM_V3B,
            "panel_group": "052_evo",
            **w10.count_seq_hygiene(prop_seq),
            **compute_electrostatic_stats(prop_seq),
            "glyco_s1_ipTM": _as_float(seed_row.get("glyco_s1_ipTM")),
            "glyco_ipSAE": _as_float(seed_row.get("glyco_ipSAE")),
            "holo_loop_clash_25A": 0,
            "intra_anchor_clash_22A": 0,
            "full_bare_clash_3A": 0,
            "a3g3f_glycan_clash_3A": 0,
        }
        ev = _eval_triage_ctld_s1(
            runner=runner,
            rescue_dir=rescue_dir,
            gly_row=step_row,
            tgts=tgts,
            full_bare_atoms=full_bare_atoms,
            arm2_atoms=arm2_atoms,
            out_subdir=evo_dir / "af3_ctld",
            job_name_override=f"{step_did}_ctld_s1".lower(),
        )
        fit = _evo_fitness(ev)
        temp = 0.03 * (0.90 ** step)
        accepted = (fit >= cur_fit) or (temp > 0.0 and float(rng.random()) < math.exp((fit - cur_fit) / temp))
        if accepted:
            cur_seq = prop_seq
            cur_ev = dict(ev)
            cur_fit = fit
        if fit > best_fit:
            best_seq = prop_seq
            best_ev = dict(ev)
            best_fit = fit
            best_step = step

        trace.append(
            {
                "step": step,
                "design_id": step_did,
                "mutation_step": prop_tag,
                "net_charge": compute_net_charge(prop_seq),
                "ctld_comp_ipTM": ev["ctld_comp_ipTM"],
                "ctld_comp_ipSAE": ev["ctld_comp_ipSAE"],
                "fusion_ctld_c45": ev["fusion_ctld_c45"],
                "a3g3f_glycan_clash_3A": ev["ctld_a3g3f_glycan_clash_3A"],
                "full_bare_clash_3A": ev["ctld_full_bare_clash_3A"],
                "holo_loop_clash_25A": ev["ctld_holo_loop_clash_25A"],
                "fitness": fit,
                "accepted": int(accepted),
                "best_fusion_ctld_c45": _as_int(best_ev.get("fusion_ctld_c45"), 999),
                "sequence": prop_seq,
            }
        )
        LOG.info(
            "Stage 2 evo step %02d/%02d [%s]: ctld_ipTM=%.4f ctld_c45=%d fit=%.4f (best_ctld=%d)",
            step, max_steps, prop_tag, ev["ctld_comp_ipTM"], ev["fusion_ctld_c45"], fit,
            _as_int(best_ev.get("fusion_ctld_c45"), 999),
        )

        # Hard Step-10 circuit breaker: abort cleanly if ctld_c45 is still > 0
        if step == int(abort_step) and _as_int(best_ev.get("fusion_ctld_c45"), 999) > 0:
            aborted_at_step10 = True
            LOG.warning("Stage 2 evo ABORTED at step %d: best fusion_ctld_c45=%d > 0", step, _as_int(best_ev.get("fusion_ctld_c45"), 999))
            break

    ctld_cleared = bool(best_step > 0 and _as_int(best_ev.get("fusion_ctld_c45"), 999) == 0)
    best_cand: dict[str, Any] | None = None
    if ctld_cleared:
        # Confirm best evolved sequence on live 549..726 + A3G3F AND cache ctld_comp_s1 under final ID
        evo_final_id = f"{seed_row['design_id']}_evo_best"
        evo_cand = {
            **w10.make_lineage_fields(
                module_role="M2_V3B_RESCUE_052_EVO",
                parent_backbone_id=BB_052,
                sequence_track="rescue_052_evo",
                parent_wt_id=str(seed_row["design_id"]),
                mutation_set=f"evo_step{best_step}",
                oracle_seed="1",
                seq=best_seq,
            ),
            "design_id": evo_final_id,
            "active_arm": v3b.ARM_V3B,
            "panel_group": "052_evo",
            **w10.count_seq_hygiene(best_seq),
            **compute_electrostatic_stats(best_seq),
        }
        g_ev = _eval_triage_glyco_s1(
            runner=runner, rescue_dir=rescue_dir, cand=evo_cand, tgts=tgts,
            full_bare_atoms=full_bare_atoms, arm2_atoms=arm2_atoms,
        )
        best_cand = _eval_triage_ctld_s1(
            runner=runner, rescue_dir=rescue_dir, gly_row=g_ev, tgts=tgts,
            full_bare_atoms=full_bare_atoms, arm2_atoms=arm2_atoms,
        )

    dec = {
        "triggered": True,
        "skipped": False,
        "seed_design_id": str(seed_row["design_id"]),
        "mutable_positions": mut_positions,
        "steps_run": len(trace),
        "aborted_at_step10": aborted_at_step10,
        "ctld_cleared": ctld_cleared,
        "best_step": best_step,
        "best_fusion_ctld_c45": _as_int(best_ev.get("fusion_ctld_c45"), 999),
        "best_ctld_comp_ipTM": _as_float(best_ev.get("ctld_comp_ipTM")),
        "best_design_id": str(best_cand["design_id"]) if best_cand is not None else "",
    }
    return best_cand, trace, dec


# ---------------- Stage 3 Selection & Full Validation ----------------
def select_stage3_val_candidates(
    triage_rows: Sequence[Mapping[str, Any]],
    *,
    per_bb_max: int = 2,
    target_bbs: Sequence[str] = (BB_099, BB_052),
) -> list[dict[str, Any]]:
    """Select up to `per_bb_max` (`2`) top clean variants per distinct BB prioritizing 0-clash CTLD-proof passers."""
    def _rank(r: Mapping[str, Any]) -> tuple[Any, ...]:
        has_ctld = int(r.get("ctld_comp_ipTM") not in (None, ""))
        return (
            -int(_as_int(r.get("intra_anchor_clash_22A"), 999) == 0),
            -int(has_ctld == 1 and _as_int(r.get("fusion_ctld_c45"), 999) == 0),
            -int(_as_int(r.get("a3g3f_glycan_clash_3A"), 999) == 0),
            -int(_as_int(r.get("holo_loop_clash_25A"), 999) == 0),
            -int(_as_int(r.get("full_bare_clash_3A"), 999) == 0),
            -int(has_ctld == 1 and _as_float(r.get("ctld_comp_ipTM")) >= 0.70 and _as_float(r.get("glyco_s1_ipTM")) >= 0.70),
            -_as_float(r.get("ctld_comp_ipTM")),
            -_as_float(r.get("glyco_s1_ipTM")),
            -_as_float(r.get("glyco_ipSAE")),
            str(r.get("design_id") or ""),
        )

    selected: list[dict[str, Any]] = []
    seen_seqs: set[str] = set()
    for bb in target_bbs:
        bb_rows = [
            dict(r)
            for r in triage_rows
            if str(r.get("parent_backbone_id") or "").strip() == bb
            and w10.count_seq_hygiene(str(r.get("sequence") or "").strip().upper())["hygiene_000_ok"] == 1
        ]
        bb_rows.sort(key=_rank)
        picked_for_bb = 0
        for r in bb_rows:
            seq_u = str(r["sequence"]).strip().upper()
            if seq_u in seen_seqs:
                continue
            seen_seqs.add(seq_u)
            selected.append(r)
            picked_for_bb += 1
            if picked_for_bb >= int(per_bb_max):
                break
    return selected


def build_matched_r5_controls(selected: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Build `2` matched `*_r5_ctl` negative controls (`1` per distinct BB, `>= 5` mutations, `0/0/0` clean)."""
    distinct_sources: list[Mapping[str, Any]] = []
    seen_bbs: set[str] = set()
    for r in selected:
        bb = str(r.get("parent_backbone_id") or "").strip()
        if bb and bb not in seen_bbs:
            distinct_sources.append(r)
            seen_bbs.add(bb)
        if len(distinct_sources) >= 2:
            break
    if not distinct_sources:
        return []
    ctl_sources = (
        distinct_sources[:2]
        if len(distinct_sources) >= 2
        else ([selected[0], selected[1]] if len(selected) >= 2 else [selected[0], selected[0]])
    )

    ctrls: list[dict[str, Any]] = []
    for idx_c, src in enumerate(ctl_sources, 1):
        base_id = str(src["design_id"])
        ctl_id = (
            f"{base_id}_r5_ctl"
            if (idx_c == 1 or base_id != str(ctl_sources[0]["design_id"]))
            else f"{base_id}_b_r5_ctl"
        )
        wt_seq = str(src["sequence"]).strip().upper()
        ctl_seq = rec.make_clean_scrambled_control(wt_seq, ctl_id)
        n_diff = sum(1 for a, b in zip(wt_seq, ctl_seq) if a != b)
        if n_diff < 5:
            raise ValueError(f"Control {ctl_id} has only {n_diff} < 5 mutations vs parent {base_id}")
        ctrls.append(
            {
                "design_id": ctl_id,
                "parent_backbone_id": str(src["parent_backbone_id"]),
                "parent_wt_id": base_id,
                "sequence_track": "scrambled_ctl",
                "sequence": ctl_seq,
                "is_ctl": 1,
                "n_muts_vs_parent": int(n_diff),
            }
        )
    return ctrls


# ---------------- Pipeline Stage Commands ----------------
def cmd_dry_check(args: argparse.Namespace) -> int:
    """Fast self-check verifying imports, `R27N` sequon guard, charge stats, and `0/0/0` hygiene."""
    dummy_099 = "A" * 24 + "ELRFT" + "A" * 25 + "E" + "A" * 24  # pos 25..29 = ELRFT, pos 55 = E
    assert len(dummy_099) == 79
    rows = {PARENT_099_WT: {"design_id": PARENT_099_WT, "sequence": dummy_099}}
    p99 = build_099_r27_panel(rows, max_seqs=8)
    assert len(p99) == 8
    assert all(r["hygiene_000_ok"] == 1 for r in p99)
    assert all("R27N" not in str(r["design_id"]) for r in p99)
    try:
        build_099_r27_panel(rows, mutant_aas=("N",))
        raise AssertionError("R27N should have been rejected!")
    except ValueError:
        pass
    print(f"DRY CHECK PASSED: 099_panel={len(p99)}, R27N_blocked=True, buckets={RESCUE_AF3_BUCKETS}")
    return 0


def cmd_stage_rescue_gpu(args: argparse.Namespace, *, runner: Any | None = None) -> int:
    """Single-process Hot-JAX GPU stage: Auto-inspect -> Stage 1 Triage -> Stage 2 Cond. Evo -> Stage 3 Full Val."""
    run = Path(args.run)
    rescue_dir = run / "rescue"
    reglyco_pdb_dir = rescue_dir / "reglyco_pdbs"
    rescue_dir.mkdir(parents=True, exist_ok=True)
    reglyco_pdb_dir.mkdir(parents=True, exist_ok=True)

    beta2_run = Path(args.beta2_run)
    polish_run = Path(args.polish_run) if str(getattr(args, "polish_run", "") or "").strip() else None
    rows_by_id = load_beta2_seed_rows(beta2_run, polish_run=polish_run)
    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    arm2_atoms = cc.parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))
    tgts = v3b._load_arm_targets(Path(args.full_bare_json), v3b.ARM_V3B)

    # 1. Build 099 R27 panel (<= 8 seqs) + 052 auto-inspected clash-shave panel (<= 12 seqs)
    panel: list[dict[str, Any]] = []
    if bool(getattr(args, "include_099_r27_panel", True)):
        p099 = build_099_r27_panel(rows_by_id, beta2_run=beta2_run, max_seqs=int(args.max_099_seqs))
        panel.extend(p099)
        LOG.info("Built 099 R27 panel: %d seqs -> %s", len(p099), [r["design_id"] for r in p099])

    cif_052 = resolve_052_primary_cif(beta2_run, rows_by_id, design_id=PARENT_052_ID)
    insp_052 = inspect_052_clashes(cif_052, full_bare_atoms, arm2_atoms)
    _write_json(rescue_dir / "inspect_052_clashes.json", insp_052)
    LOG.info(
        "Auto-inspected %s: align_rmsd=%.4f R_gly=%s (%d atoms) R_loop=%s (%d atoms)",
        PARENT_052_ID, insp_052["align_rmsd"], insp_052["r_gly_hits"], insp_052["total_gly_clash_atoms"],
        insp_052["r_loop_hits"], insp_052["total_loop_clash_atoms"],
    )

    seq_052 = str((rows_by_id.get(PARENT_052_ID) or {}).get("sequence") or insp_052["binder_seq_from_cif"]).strip().upper()
    p052 = build_052_shave_panel(
        seq_052,
        insp_052,
        parent_id=PARENT_052_ID,
        max_seqs=int(args.max_052_seqs),
        max_net_charge=-2,
    )
    panel.extend(p052)
    LOG.info("Built 052 shave panel: %d seqs -> %s", len(p052), [r["design_id"] for r in p052])
    w10.write_lineage_tsv(rescue_dir / "rescue_panel.tsv", panel)

    owns_runner = runner is None
    if owns_runner:
        runner = hall_pred.AF3HotRunner(
            jax_cache_dir=args.jax_cache_dir,
            num_recycles=3,
            num_diffusion_samples=1,
            flash_attention="triton",
            buckets=RESCUE_AF3_BUCKETS,
        )

    try:
        # ---------- Stage 1: Triage (549..726+A3G3F -> 411..726 CTLD) ----------
        glyco_rows: list[dict[str, Any]] = []
        ctld_rows: list[dict[str, Any]] = []
        for idx, cand in enumerate(panel, 1):
            gr = _eval_triage_glyco_s1(
                runner=runner, rescue_dir=rescue_dir, cand=cand, tgts=tgts,
                full_bare_atoms=full_bare_atoms, arm2_atoms=arm2_atoms,
            )
            glyco_rows.append(gr)
            LOG.info(
                "Stage 1 glyco [%02d/%02d] %s: ipTM=%.4f ipSAE=%.4f gly_cl3=%d live_gly_cl3=%d intra22=%d loop25=%d adv=%d",
                idx, len(panel), gr["design_id"], gr["glyco_s1_ipTM"], gr["glyco_ipSAE"],
                gr["a3g3f_glycan_clash_3A"], gr["holo_glycan_clash_3A"],
                gr["intra_anchor_clash_22A"], gr["holo_loop_clash_25A"], gr["advance_to_ctld"],
            )
            if _as_int(gr["advance_to_ctld"]) == 1:
                cr = _eval_triage_ctld_s1(
                    runner=runner, rescue_dir=rescue_dir, gly_row=gr, tgts=tgts,
                    full_bare_atoms=full_bare_atoms, arm2_atoms=arm2_atoms,
                )
                ctld_rows.append(cr)
                LOG.info(
                    "Stage 1 CTLD [%s]: ctld_ipTM=%.4f ctld_c45=%d intra22=%d loop25=%d pass=%d",
                    cr["design_id"], cr["ctld_comp_ipTM"], cr["fusion_ctld_c45"],
                    cr["intra_anchor_clash_22A"], cr["holo_loop_clash_25A"], cr["ctld_rescue_pass"],
                )

        w10.write_lineage_tsv(rescue_dir / "rescue_triage_glyco.tsv", glyco_rows)
        w10.write_lineage_tsv(rescue_dir / "rescue_triage_ctld.tsv", ctld_rows)

        # ---------- Stage 2: Conditional Directed Evolution for 052 ----------
        trig_evo, evo_seed = should_trigger_052_stage2_evo(ctld_rows)
        if trig_evo and evo_seed is not None:
            LOG.info("Stage 2 TRIGGERED for 052 seed=%s (ctld_c45=%d)", evo_seed["design_id"], _as_int(evo_seed["fusion_ctld_c45"]))
            evo_best, evo_trace, evo_dec = run_052_directed_evolution(
                runner=runner,
                rescue_dir=rescue_dir,
                seed_row=evo_seed,
                r_gly_resnums=insp_052["r_gly_resnums"],
                tgts=tgts,
                full_bare_atoms=full_bare_atoms,
                arm2_atoms=arm2_atoms,
                max_steps=int(args.evo_max_steps),
                abort_step=int(args.evo_abort_step),
                seed=int(args.evo_seed),
            )
            if evo_trace:
                w10.write_lineage_tsv(rescue_dir / "rescue_stage2_evo_trace.tsv", evo_trace)
            if evo_best is not None:
                ctld_rows.append(evo_best)
                w10.write_lineage_tsv(rescue_dir / "rescue_triage_ctld.tsv", ctld_rows)
        else:
            evo_dec = {
                "triggered": False,
                "skipped": True,
                "reason": "052_already_passed_ctld_or_no_gly_clear_ctld_flipper",
                "steps_run": 0,
                "aborted_at_step10": False,
                "ctld_cleared": False,
            }
            LOG.info("Stage 2 AUTO-SKIPPED (%s)", evo_dec["reason"])
        _write_json(rescue_dir / "stage2_evo_decision.json", evo_dec)

        # ---------- Stage 3: Full V3B Validation (<= 2 per BB + 2 matched r5_ctl) ----------
        triage_by_id = {str(r["design_id"]): dict(r) for r in glyco_rows}
        for cr in ctld_rows:
            triage_by_id[str(cr["design_id"])] = dict(cr)
        merged_triage = list(triage_by_id.values())

        selected = select_stage3_val_candidates(merged_triage, per_bb_max=int(args.val_per_bb))
        _write_json(rescue_dir / "selected_for_val.json", selected)
        if not selected:
            LOG.error("Stage 3 HALT: 0 candidates selected for full validation.")
            return 2

        cands_to_val: list[dict[str, Any]] = [
            {
                "design_id": str(r["design_id"]),
                "parent_backbone_id": str(r["parent_backbone_id"]),
                "parent_wt_id": str(r.get("parent_wt_id") or r["parent_backbone_id"]),
                "sequence_track": str(r.get("sequence_track") or "v3b_rescue"),
                "sequence": str(r["sequence"]).strip().upper(),
                "is_ctl": 0,
            }
            for r in selected
        ]
        cands_to_val.extend(build_matched_r5_controls(selected))

        out_rows = [
            v3b._evaluate_one_v3b_full_val(
                design_id=c["design_id"],
                parent_backbone_id=c["parent_backbone_id"],
                parent_wt_id=c["parent_wt_id"],
                sequence_track=c["sequence_track"],
                seq=c["sequence"],
                is_ctl=int(c["is_ctl"]),
                active_arm=v3b.ARM_V3B,
                v3b_dir=rescue_dir,
                reglyco_pdb_dir=reglyco_pdb_dir,
                tgts=tgts,
                full_bare_atoms=full_bare_atoms,
                arm2_atoms=arm2_atoms,
                runner=runner,
            )
            for c in cands_to_val
        ]
    finally:
        if owns_runner and runner is not None:
            m1a._release_af3_runner(runner)
            del runner
            gc.collect()

    w10.write_lineage_tsv(rescue_dir / "m2_v3b_pre_reglyco.tsv", out_rows)
    w10.write_lineage_tsv(run / "m2_v3b_summary.tsv", out_rows)
    LOG.info("stage_rescue_gpu DONE: %d full-val rows -> %s", len(out_rows), rescue_dir / "m2_v3b_pre_reglyco.tsv")
    return 0


def cmd_stage_rescue_reglyco(args: argparse.Namespace) -> int:
    """CPU Stage: Offline ReGlyco (`A:624`, `A:523`, 100 frames) -> `m2_v3b_summary.tsv` & `m2_v3b_promoted.tsv`."""
    run = Path(args.run)
    in_tsv = run / "rescue" / "m2_v3b_pre_reglyco.tsv"
    if not in_tsv.exists():
        raise FileNotFoundError(f"Missing {in_tsv}; run stage_rescue_gpu first")
    rows = gb.read_tsv(in_tsv)
    enriched = rec._run_reglyco_on_m2_rows(
        rows,
        rg_dir=run / "rescue" / "reglyco_out",
        reglyco_bin=args.reglyco_bin,
        reglyco_glycans=args.reglyco_glycans,
        reglyco_cache=args.reglyco_cache,
        jobs=int(args.jobs),
    )
    for r in enriched:
        r["m2_v3b_pass"] = v3b.evaluate_m2_v3b_pass(r, require_reglyco=True)
        r["m2_recovery_pass"] = r["m2_v3b_pass"]

    promoted = v3b.build_m2_v3b_promoted_table(enriched)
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
        "stage_rescue_reglyco DONE: total=%d promoted=%d passing=%d unique_pass_bbs=%d",
        len(enriched), len(promoted), n_pass, n_bb,
    )
    return 0


def cmd_stage_report(args: argparse.Namespace) -> int:
    """CPU Stage: Aggregate timings, `052` inspection, Stage 2 evo, counts, and Argon audits -> `m2_v3b_rescue_report.json`."""
    run = Path(args.run)

    def _rj(p: Path) -> Any:
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            LOG.warning("Malformed JSON %s: %s", p, exc)
            return {"error": f"malformed_json: {exc}", "path": str(p)}

    def _rt(p: Path) -> list[dict[str, str]]:
        return gb.read_tsv(p) if p.exists() else []

    audits = {p.stem: _rj(p) for p in sorted((run / "logs").glob("audit_*.json"))} if (run / "logs").exists() else {}
    summ = _rt(run / "m2_v3b_summary.tsv")
    prom = _rt(run / "m2_v3b_promoted.tsv")
    pass_rows = [r for r in prom if _as_int(r.get("is_ctl")) != 1 and _as_int(r.get("m2_v3b_pass")) == 1]
    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_dir": str(run),
        "beta2_run": str(args.beta2_run),
        "polish_run": str(getattr(args, "polish_run", "")),
        "active_arm": v3b.ARM_V3B,
        "timings": _rt(run / "timings.tsv"),
        "inspect_052_clashes": _rj(run / "rescue" / "inspect_052_clashes.json"),
        "stage2_evo_decision": _rj(run / "rescue" / "stage2_evo_decision.json"),
        "counts": {
            "rescue_panel": len(_rt(run / "rescue" / "rescue_panel.tsv")),
            "triage_glyco": len(_rt(run / "rescue" / "rescue_triage_glyco.tsv")),
            "triage_ctld": len(_rt(run / "rescue" / "rescue_triage_ctld.tsv")),
            "stage2_evo_steps": len(_rt(run / "rescue" / "rescue_stage2_evo_trace.tsv")),
            "summary_rows": len(summ),
            "promoted_rows": len(prom),
            "passing_candidates": len(pass_rows),
            "unique_passing_bbs": len({str(r.get("parent_backbone_id") or "") for r in pass_rows}),
        },
        "argon_audits": audits,
    }
    out_p = run / "m2_v3b_rescue_report.json"
    _write_json(out_p, report)
    LOG.info("stage_report DONE -> %s", out_p)
    return 0


# ---------------- CLI ----------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Wave 10 Step-1 M2 Rescue Pipeline (099 R27 Shave + 052 Clash Shave & Conditional Evo)."
    )
    ap.add_argument("--dry-check", action="store_true")
    ap.add_argument("--run", default=DEFAULT_RUN_DIR)
    ap.add_argument("--beta2-run", default=DEFAULT_BETA2_RUN)
    ap.add_argument("--polish-run", default=DEFAULT_POLISH_RUN)
    ap.add_argument("--full-bare-cif", default=DEFAULT_FULL_BARE_CIF)
    ap.add_argument("--full-bare-json", default=DEFAULT_FULL_BARE_JSON)
    ap.add_argument("--arm2-a3g3f-cif", default=DEFAULT_ARM2_CIF)
    ap.add_argument("--jax-cache-dir", default=DEFAULT_JAX_CACHE)
    ap.add_argument(
        "--include-099-r27-panel",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include 0/0/0-clean 099 R27{Q,K,H,S,T,A} panel (default: True; R27N strictly forbidden).",
    )
    ap.add_argument("--max-099-seqs", type=int, default=8)
    ap.add_argument("--max-052-seqs", type=int, default=12)
    ap.add_argument("--evo-max-steps", type=int, default=15)
    ap.add_argument("--evo-abort-step", type=int, default=10)
    ap.add_argument("--evo-seed", type=int, default=4201)
    ap.add_argument("--val-per-bb", type=int, default=2)
    ap.add_argument("--reglyco-bin", default=DEFAULT_REGLYCO_BIN)
    ap.add_argument("--reglyco-glycans", default=DEFAULT_REGLYCO_GLYCANS)
    ap.add_argument("--reglyco-cache", default=DEFAULT_REGLYCO_CACHE)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument(
        "stage",
        nargs="?",
        choices=[
            "stage_rescue_gpu",
            "stage_rescue_reglyco",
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
        "stage_rescue_gpu": cmd_stage_rescue_gpu,
        "stage_rescue_reglyco": cmd_stage_rescue_reglyco,
        "stage_report": cmd_stage_report,
    }
    return dispatch[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())
