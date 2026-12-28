#!/usr/bin/env python3
"""Reproducible Wave 11 Phase 2 Seed Selection & Manifest Builder (24-Candidate Pool -> Top 4 + 2 Blank Controls).

Strictly filters native `real_seq Sushi4 + 12-sugar N624 A3G3F` context-born RFD4/LigandMPNN scaffolds
(NEVER `inert_ser`), enforcing:
  - Length 110..140 aa (fits AF3 bucket 384 with 84-aa Sushi4 + 146-atom 12-sugar A3G3F: <= 370 tokens)
  - 0 Cys / 0 Pro / 0 N-X-S/T sequon (`proposals.validate_binder_seq`)
  - Top 4 selection: distinct backbones, `apo_pLDDT >= 85`, `apo_pTM >= 0.70`, `apo_vs_holo_CA_RMSD <= 1.5 A`,
    `rigidity_ok == 1` (`ss_frac >= 0.55`, `n_ss_segments >= 3`, `max_single_helix_frac <= 0.55`, `rg_norm <= 2.55`),
    AND `0` intact Factor C steric clashes (`full_bare_clash_tsv == 0` AND `full_bare_clash_pdb == 0`).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
HALL_ROOT = REPO_ROOT / "scripts" / "hallucination"
if str(HALL_ROOT) not in sys.path:
    sys.path.insert(0, str(HALL_ROOT))

from af3_hall import proposals  # noqa: E402

DEFAULT_M1V3_TSV = REPO_ROOT / "glyco_binders/results/wave10_m1v3_pilot/m1v2_af3_screen.tsv"
DEFAULT_M1V2_TSV = REPO_ROOT / "glyco_binders/results/wave10_m1v2_pilot/m1v2_af3_screen.tsv"
DEFAULT_METRICS_JSON = REPO_ROOT / "glyco_binders/results/wave11_phase2_seeds/work_struct_metrics.json"
DEFAULT_OUT_DIR = REPO_ROOT / "glyco_binders/results/wave11_phase2_seeds"

SUB_EPITOPE_MAP: dict[str, str] = {
    "opt1a_v3": "H,K,N",
    "opt1a_ctx": "H,K,N",
    "opt1b_v3": "I,L,J,M",
    "opt1b_ctx": "I,L,J,M",
}


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _safe_int(v: Any, default: int = -1) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return default


def build_seed_manifests(
    *,
    m1v3_tsv: Path = DEFAULT_M1V3_TSV,
    m1v2_tsv: Path = DEFAULT_M1V2_TSV,
    metrics_json: Path = DEFAULT_METRICS_JSON,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    struct_metrics: dict[str, Any] = json.loads(metrics_json.read_text(encoding="utf-8"))

    # 1) Best representative per unique backbone from native real_seq m1v3_pilot (20 unique backbones)
    by_bb_v3: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {}
    with m1v3_tsv.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            opt = str(row.get("target_option") or "")
            if "inert" in opt.lower():
                continue
            seq = str(row.get("sequence") or "").strip().upper()
            if not (110 <= len(seq) <= 140):
                continue
            if not proposals.is_valid_binder_seq(seq, exclude_aa="CP", forbid_sequon=True):
                continue
            did = str(row["design_id"])
            bb = str(row["parent_backbone_id"])
            sm = struct_metrics.get(did) or {}
            ss = sm.get("ss") or {}
            fb_tsv = _safe_int(row.get("full_bare_clash_3A"), 999)
            fb_pdb = sm.get("full_bare_clash_pdb_3A")
            fb_pdb_int = int(fb_pdb) if fb_pdb is not None else -1
            apo_pl = _safe_float(row.get("apo_pLDDT"), 0.0)
            apo_ptm = _safe_float(row.get("apo_pTM"), 0.0)
            apo_rmsd = _safe_float(row.get("apo_vs_holo_CA_RMSD"), 99.0)
            pos_iptm = _safe_float(row.get("pos_ipTM"), 0.0)
            rig_ok = int(ss.get("rigidity_ok", 0))
            strict_pass = int(
                fb_tsv == 0
                and fb_pdb_int == 0
                and apo_pl >= 85.0
                and apo_ptm >= 0.70
                and apo_rmsd <= 1.5
                and rig_ok == 1
            )
            rank_key = (
                strict_pass,
                int(fb_tsv == 0 and fb_pdb_int == 0),
                int(fb_pdb_int == 0),
                int(apo_pl >= 85.0 and rig_ok == 1),
                pos_iptm,
                apo_pl,
            )
            rec = {
                "design_id": did,
                "parent_backbone_id": bb,
                "source_pool": "wave10_m1v3_pilot_real_seq",
                "target_option": opt,
                "sub_epitope_chains": SUB_EPITOPE_MAP.get(opt, "H,K,N"),
                "fold_id": str(row.get("fold_id") or ""),
                "cath_code": str(row.get("cath_code") or ""),
                "binder_len": len(seq),
                "cys_cnt": seq.count("C"),
                "pro_cnt": seq.count("P"),
                "sequon_cnt": proposals.sequon_count(seq),
                "apo_pLDDT": round(apo_pl, 2),
                "apo_pTM": round(apo_ptm, 4),
                "apo_vs_holo_CA_RMSD": round(apo_rmsd, 4),
                "ss_frac": ss.get("ss_frac", 0.0),
                "h_frac": ss.get("h_frac", 0.0),
                "e_frac": ss.get("e_frac", 0.0),
                "n_ss_segments": ss.get("n_ss_segments", 0),
                "max_single_helix_frac": ss.get("max_single_helix_frac", 0.0),
                "rg_norm": ss.get("rg_norm", 0.0),
                "rigidity_ok": rig_ok,
                "full_bare_clash_tsv_3A": fb_tsv,
                "full_bare_clash_pdb_3A": fb_pdb_int,
                "pos_ipTM": round(pos_iptm, 4),
                "f_bur_distal": round(_safe_float(row.get("f_bur_distal"), 0.0), 4),
                "glycan_hbonds": _safe_int(row.get("glycan_hbonds"), 0),
                "ch_pi_count": _safe_int(row.get("ch_pi_count"), 0),
                "strict_seed_pass": strict_pass,
                "sequence": seq,
                "apo_cif_work": str(row.get("apo_cif") or ""),
                "struct_pdb_work": str(row.get("struct_pdb") or ""),
            }
            if bb not in by_bb_v3 or rank_key > by_bb_v3[bb][0]:
                by_bb_v3[bb] = (rank_key, rec)

    pool_20 = [rec for _, rec in sorted(by_bb_v3.values(), key=lambda x: x[0], reverse=True)]

    # 2) Add 4 diverse native real_seq unconstrained / beta-barrel context-born backbones from m1v2_pilot -> exact 24 pool
    by_bb_v2: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {}
    seen_bbs = {r["parent_backbone_id"] for r in pool_20}
    with m1v2_tsv.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            opt = str(row.get("target_option") or "")
            if "inert" in opt.lower():
                continue
            bb = str(row["parent_backbone_id"])
            if bb in seen_bbs:
                continue
            if str(row.get("fold_id") or "") not in ("unconstrained", "cath_2_40_128"):
                continue
            seq = str(row.get("sequence") or "").strip().upper()
            if not (110 <= len(seq) <= 140):
                continue
            if not proposals.is_valid_binder_seq(seq, exclude_aa="CP", forbid_sequon=True):
                continue
            did = str(row["design_id"])
            sm = struct_metrics.get(did) or {}
            ss = sm.get("ss") or {}
            b_pl = _safe_float(row.get("binder_pLDDT"), 0.0)
            pos_iptm = _safe_float(row.get("pos_ipTM"), 0.0)
            rig_ok = int(ss.get("rigidity_ok", 0))
            rank_key = (rig_ok, pos_iptm, b_pl)
            rec = {
                "design_id": did,
                "parent_backbone_id": bb,
                "source_pool": "wave10_m1v2_pilot_real_seq",
                "target_option": opt,
                "sub_epitope_chains": SUB_EPITOPE_MAP.get(opt, "H,K,N"),
                "fold_id": str(row.get("fold_id") or ""),
                "cath_code": str(row.get("cath_code") or ""),
                "binder_len": len(seq),
                "cys_cnt": seq.count("C"),
                "pro_cnt": seq.count("P"),
                "sequon_cnt": proposals.sequon_count(seq),
                "apo_pLDDT": -1.0,
                "apo_pTM": -1.0,
                "apo_vs_holo_CA_RMSD": -1.0,
                "ss_frac": ss.get("ss_frac", 0.0),
                "h_frac": ss.get("h_frac", 0.0),
                "e_frac": ss.get("e_frac", 0.0),
                "n_ss_segments": ss.get("n_ss_segments", 0),
                "max_single_helix_frac": ss.get("max_single_helix_frac", 0.0),
                "rg_norm": ss.get("rg_norm", 0.0),
                "rigidity_ok": rig_ok,
                "full_bare_clash_tsv_3A": _safe_int(row.get("arm2_graft_clash_3A"), 999),
                "full_bare_clash_pdb_3A": -1,
                "pos_ipTM": round(pos_iptm, 4),
                "f_bur_distal": round(_safe_float(row.get("f_bur_distal"), 0.0), 4),
                "glycan_hbonds": _safe_int(row.get("glycan_hbonds"), 0),
                "ch_pi_count": _safe_int(row.get("ch_pi_count"), 0),
                "strict_seed_pass": 0,
                "sequence": seq,
                "apo_cif_work": "",
                "struct_pdb_work": str(row.get("struct_pdb") or ""),
            }
            if bb not in by_bb_v2 or rank_key > by_bb_v2[bb][0]:
                by_bb_v2[bb] = (rank_key, rec)

    extra_4 = [rec for _, rec in sorted(by_bb_v2.values(), key=lambda x: x[0], reverse=True)][:4]
    pool_24 = (pool_20 + extra_4)[:24]
    if len(pool_24) != 24:
        raise RuntimeError(f"Expected 24 candidates in context-born pool, got {len(pool_24)}")

    # Assign ranks and select Top 4 strictly passing folded 0-clash diverse backbones
    top4 = [r for r in pool_24 if int(r["strict_seed_pass"]) == 1][:4]
    if len(top4) < 4:
        raise RuntimeError(f"Only {len(top4)} candidates passed strict seed gate (need >= 4)")

    top4_ids = {r["design_id"]: f"SEED_{i}" for i, r in enumerate(top4, start=1)}
    for idx, rec in enumerate(pool_24, start=1):
        rec["pool_rank"] = idx
        rec["selection_role"] = (
            "PHASE2_PILOT_SEED1"
            if top4_ids.get(rec["design_id"]) == "SEED_1"
            else (f"PHASE3_{top4_ids[rec['design_id']]}" if rec["design_id"] in top4_ids else "POOL_RESERVE")
        )

    # 3) Write 24-candidate pool TSV
    cols = [
        "pool_rank",
        "selection_role",
        "design_id",
        "parent_backbone_id",
        "source_pool",
        "target_option",
        "sub_epitope_chains",
        "fold_id",
        "cath_code",
        "binder_len",
        "cys_cnt",
        "pro_cnt",
        "sequon_cnt",
        "apo_pLDDT",
        "apo_pTM",
        "apo_vs_holo_CA_RMSD",
        "ss_frac",
        "h_frac",
        "e_frac",
        "n_ss_segments",
        "max_single_helix_frac",
        "rg_norm",
        "rigidity_ok",
        "full_bare_clash_tsv_3A",
        "full_bare_clash_pdb_3A",
        "pos_ipTM",
        "f_bur_distal",
        "glycan_hbonds",
        "ch_pi_count",
        "strict_seed_pass",
        "sequence",
        "apo_cif_work",
        "struct_pdb_work",
    ]
    pool_tsv = out_dir / "seed_pool_24.tsv"
    with pool_tsv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
        w.writeheader()
        w.writerows(pool_24)

    # 4) Build selected Top 4 + 2 deterministic 0/0/0 blank negative controls for Phase 2/3
    selected_rows = list(top4)
    for ctl_idx, (ctl_len, ctl_seed) in enumerate(((125, 202611281), (140, 202611282)), start=1):
        ctl_seq = proposals.random_sequence(
            ctl_len, np.random.default_rng(ctl_seed), exclude_aa="CP", forbid_sequon=True
        )
        proposals.validate_binder_seq(ctl_seq, f"blank_ctl_{ctl_idx:02d}", exclude_aa="CP", forbid_sequon=True)
        selected_rows.append(
            {
                "pool_rank": 100 + ctl_idx,
                "selection_role": f"PHASE3_BLANK_CTL_{ctl_idx}",
                "design_id": f"wave11_blank_ctl_{ctl_idx:02d}_{ctl_len}aa",
                "parent_backbone_id": "blank_random_control",
                "source_pool": f"deterministic_random_seed_{ctl_seed}",
                "target_option": "opt1a_v3",
                "sub_epitope_chains": "H,K,N",
                "fold_id": "blank_control",
                "cath_code": "none",
                "binder_len": ctl_len,
                "cys_cnt": 0,
                "pro_cnt": 0,
                "sequon_cnt": 0,
                "apo_pLDDT": 0.0,
                "apo_pTM": 0.0,
                "apo_vs_holo_CA_RMSD": 0.0,
                "ss_frac": 0.0,
                "h_frac": 0.0,
                "e_frac": 0.0,
                "n_ss_segments": 0,
                "max_single_helix_frac": 0.0,
                "rg_norm": 0.0,
                "rigidity_ok": 0,
                "full_bare_clash_tsv_3A": 0,
                "full_bare_clash_pdb_3A": 0,
                "pos_ipTM": 0.0,
                "f_bur_distal": 0.0,
                "glycan_hbonds": 0,
                "ch_pi_count": 0,
                "strict_seed_pass": 0,
                "sequence": ctl_seq,
                "apo_cif_work": "",
                "struct_pdb_work": "",
            }
        )

    sel_tsv = out_dir / "selected_top4_and_controls.tsv"
    with sel_tsv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
        w.writeheader()
        w.writerows(selected_rows)
    return pool_tsv, sel_tsv


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Wave 11 Phase 2 24-seed pool & Top 4 + 2 blank controls.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()
    pool_tsv, sel_tsv = build_seed_manifests(out_dir=args.out_dir)
    print(f"Wrote {pool_tsv}")
    print(f"Wrote {sel_tsv}")
    with sel_tsv.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            print(
                f"  {r['selection_role']:20s} {r['design_id']:40s} len={r['binder_len']} "
                f"fold={r['fold_id']:13s} sub={r['sub_epitope_chains']:5s} "
                f"apo={r['apo_pLDDT']}/{r['apo_pTM']} rmsd={r['apo_vs_holo_CA_RMSD']} "
                f"fb={r['full_bare_clash_tsv_3A']}/{r['full_bare_clash_pdb_3A']} "
                f"ss={r['ss_frac']} n_ss={r['n_ss_segments']} rg={r['rg_norm']} C/P/S={r['cys_cnt']}/{r['pro_cnt']}/{r['sequon_cnt']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
