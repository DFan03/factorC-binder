#!/usr/bin/env python3
"""Wave 9: Rational Single-Site N523 Counter-Design + Combinatorial Synergy + 3-Seed Confirmation.

Reuses `n624_glyco_wave8` (`w8`) helpers cleanly without duplicating logic:
  - Parents (`H1_7A`, `H1_7B`) loaded from `wave7_master.tsv` with strict `0 C / 0 P / 0 sequon`.
  - Stage 1 (`stage1_single_scan`, `seed=1`, ONE shared `AF3HotRunner`):
      * Exact single-mutant scan + `H1_7A_wt` / `H1_7B_wt` controls (zero `W`, zero `92->Y`,
        no `B:84->N`, pos `47 G` fixed, `0/0/0` hygiene, `max_hydropatch <= 5`).
      * Phase 1A: `arm2+A3G3F` & `N523+A3G3F` across ALL Stage-1 variants.
      * Phase 1B: `arm2+bare` in the SAME HotRunner for both WT controls + top `<= 28` passing
        `arm2_a3g3f_ipTM >= 0.60`, `ctld == 0`, and (`N523 < parent` OR `ipSAE > parent` OR `N523 <= 0.35`).
  - Stage 2 (`stage2_combo_scan`, `seed=1`, ONE shared `AF3HotRunner`):
      * Keep single mutants passing `a3g3f >= 0.62`, `ctld == 0`, `bare <= 0.22`, `0/0/0`, `hp <= 5`.
      * Deduplicate by position (top `<= 6` positions/parent), build `<= 12` double & triple combos/parent.
      * Evaluate `arm2+A3G3F`, `N523+A3G3F`, `arm2+bare` (`seed=1`) in ONE HotRunner.
  - Stage 3 (`stage3_finalists_prep` -> `stage3_af3` -> `stage3_prep_reglyco` -> `stage3_prep_tmol` -> `stage3_report`):
      * Top `<= 8` finalists (`ctld == 0`, `a3g3f >= 0.58`, `delta_vs_bare >= 0.30`).
      * 3-seed AF3 (`s1` staged + `s2, s3`) on `arm2+A3G3F`, `arm2+bare`, AND `N523+A3G3F`, plus
        `A1G0F`, `A3G0F`, `A4G2F`, `N767+A3G3F`, `monomer`, `N-His6`, `C-His6` (zero Chai-1).
      * CPU `ReGlyco`, pucker-aware seed selection for `tmol 0.2.0` + `sc_python` fallback,
        dynamic `full_bare_model.cif` steric clash check, and strict Tier-1 / Tier-2 GO/NO-GO gates.
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

DESIGN_DIR = Path(__file__).resolve().parent
HALL_DIR = DESIGN_DIR.parent / "hallucination"
REPO_ROOT = DESIGN_DIR.parent.parent
for _p in (str(DESIGN_DIR), str(HALL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import n624_glyco_bench as gb  # noqa: E402
import n624_glyco_mc2 as mc2  # noqa: E402
import n624_glyco_phase1 as p1  # noqa: E402
import n624_glyco_wave3 as w3  # noqa: E402
import n624_glyco_wave4 as w4  # noqa: E402
import n624_glyco_wave5 as w5  # noqa: E402
import n624_glyco_wave6 as w6  # noqa: E402
import n624_glyco_wave8 as w8  # noqa: E402

LOG = logging.getLogger("n624_glyco_wave9")

# (parent_id, wave7_design_id)
WAVE9_PARENTS: tuple[tuple[str, str], ...] = (
    ("H1_7A", "p2_hybsol1_7A_lmpnn_c1_direct"),
    ("H1_7B", "p2_hybsol1_7B_carb_c1_direct"),
)

WAVE9_MUTATION_TABLES: dict[str, dict[int, tuple[str, ...]]] = {
    "H1_7A": {
        75: ("D", "E", "K", "R", "Q"),
        77: ("D", "E", "K", "R", "Q"),
        92: ("D", "E", "K", "R", "Q"),
        90: ("D", "E", "K", "R"),
        82: ("D", "E", "K", "R"),
        5: ("D", "E", "K", "R"),
        88: ("D", "E", "T", "Q"),
        46: ("R",),
        48: ("D",),
        71: ("D", "E"),
        85: ("S", "D"),
        86: ("D", "E", "Q"),
    },
    "H1_7B": {
        82: ("D", "E", "K", "R", "Q"),
        84: ("D", "E", "Q"),
        9: ("K", "R", "D", "E"),
        75: ("D", "E", "K", "R", "Q"),
        92: ("D", "E", "K", "R", "Q"),
        86: ("D", "E", "Q"),
        81: ("Q", "E", "D"),
        46: ("R",),
        48: ("E",),
        85: ("S", "D"),
    },
}


# ---------------- Parent Loading & Rational Single/Combo Library Builders ----------------
def load_wave9_parents(wave7_master_tsv: Path = Path(w8.DEFAULT_WAVE7_MASTER)) -> dict[str, dict[str, Any]]:
    """Load `H1_7A` and `H1_7B` Wave 7 leads with strict `0 C / 0 P / 0 sequon` validation."""
    tsv_p = Path(wave7_master_tsv)
    if not tsv_p.exists():
        raise FileNotFoundError(f"Missing Wave 7 master TSV: {tsv_p}")
    rows = gb.read_tsv(tsv_p)
    by_id = {str(r.get("design_id") or "").strip(): r for r in rows}

    parents: dict[str, dict[str, Any]] = {}
    for pid, w7_id in WAVE9_PARENTS:
        row = by_id.get(w7_id)
        if row is None:
            raise ValueError(f"Required Wave 7 parent {w7_id!r} missing from {tsv_p}")
        seq = str(row.get("sequence") or "").strip().upper()
        if not seq:
            raise ValueError(f"Empty sequence for {w7_id!r} in {tsv_p}")
        if seq.count("C") != 0 or seq.count("P") != 0 or gb.SEQUON_LOOKAHEAD_RE.search(seq):
            raise ValueError(f"Parent {w7_id} violates 0 C / 0 P / 0 sequon")
        parents[pid] = {
            "parent_id": pid,
            "source_design_id": w7_id,
            "source_backbone": str(row.get("source_backbone") or "w2a_bb02"),
            "sequence": seq,
            "binder_len": len(seq),
            "holo_struct": str(row.get("holo_struct") or "").strip(),
        }
    return parents


def _check_wave9_seq_rules(
    seq: str,
    *,
    mutations: Sequence[tuple[int, str, str]],
    max_hydropatch: int = 5,
) -> tuple[bool, int]:
    """Enforce Wave 9 hard sequence/position rules and `0/0/0` + `max_hydropatch <= 5`."""
    for pos, orig_aa, mut_aa in mutations:
        if mut_aa == orig_aa:
            return False, 99
        if mut_aa == "W":
            return False, 99
        if pos == 47:
            return False, 99
        if pos == 92 and mut_aa == "Y":
            return False, 99
        if pos == 84 and mut_aa == "N":
            return False, 99

    if seq.count("C") != 0 or seq.count("P") != 0 or gb.SEQUON_LOOKAHEAD_RE.search(seq):
        return False, 99
    val = gb.validate_glyco_binder_seq(seq, "ligandmpnn")
    hp = int(val.get("max_hydropatch", 0))
    if not bool(val.get("seq_ok", False)) or hp > int(max_hydropatch):
        return False, hp
    return True, hp


def generate_wave9_single_mutants(
    parents: Mapping[str, Mapping[str, Any]],
    *,
    mutation_tables: Mapping[str, Mapping[int, Sequence[str]]] | None = None,
    max_hydropatch: int = 5,
) -> list[dict[str, Any]]:
    """Generate WT controls + validated single-site mutant library for `H1_7A` and `H1_7B`."""
    tables = mutation_tables or WAVE9_MUTATION_TABLES
    variants: list[dict[str, Any]] = []
    seen_parent_seq: set[tuple[str, str]] = set()

    for pid, _ in WAVE9_PARENTS:
        pinfo = parents[pid]
        p_seq = str(pinfo["sequence"]).strip().upper()
        if len(p_seq) >= 47 and p_seq[46] != "G":
            raise ValueError(f"Parent {pid} pos 47 expected 'G', got {p_seq[46]!r}")
        v_wt = gb.validate_glyco_binder_seq(p_seq, "ligandmpnn")
        seen_parent_seq.add((pid, p_seq))
        variants.append(
            {
                "design_id": f"{pid}_wt",
                "parent_id": pid,
                "source_design_id": str(pinfo.get("source_design_id") or pid),
                "source_backbone": str(pinfo.get("source_backbone") or "w2a_bb02"),
                "stage_origin": "stage1_control",
                "target_glycoform": "A3G3F",
                "is_control": 1,
                "n_mutations": 0,
                "mut_pos": 0,
                "mutations": "WT",
                "sequence": p_seq,
                "binder_len": len(p_seq),
                "cys_cnt": 0,
                "pro_cnt": 0,
                "sequon_cnt": 0,
                "max_hydropatch": int(v_wt.get("max_hydropatch", 0)),
            }
        )

        pos_map = tables.get(pid, {})
        for pos, cand_aas in pos_map.items():
            pos_i = int(pos)
            if not (1 <= pos_i <= len(p_seq)):
                continue
            orig_aa = p_seq[pos_i - 1]
            for raw_aa in cand_aas:
                mut_aa = str(raw_aa).strip().upper()
                chars = list(p_seq)
                chars[pos_i - 1] = mut_aa
                mut_seq = "".join(chars)
                ok, hp = _check_wave9_seq_rules(
                    mut_seq,
                    mutations=((pos_i, orig_aa, mut_aa),),
                    max_hydropatch=max_hydropatch,
                )
                if not ok or (pid, mut_seq) in seen_parent_seq:
                    continue
                seen_parent_seq.add((pid, mut_seq))
                mut_tag = f"{orig_aa}{pos_i}{mut_aa}"
                variants.append(
                    {
                        "design_id": f"{pid}_{mut_tag}",
                        "parent_id": pid,
                        "source_design_id": str(pinfo.get("source_design_id") or pid),
                        "source_backbone": str(pinfo.get("source_backbone") or "w2a_bb02"),
                        "stage_origin": "stage1_single",
                        "target_glycoform": "A3G3F",
                        "is_control": 0,
                        "n_mutations": 1,
                        "mut_pos": pos_i,
                        "mutations": mut_tag,
                        "sequence": mut_seq,
                        "binder_len": len(mut_seq),
                        "cys_cnt": 0,
                        "pro_cnt": 0,
                        "sequon_cnt": 0,
                        "max_hydropatch": hp,
                    }
                )
    return variants


def select_stage1_bare_shortlist(
    phase1a_rows: Sequence[Mapping[str, Any]],
    *,
    max_noncontrol: int = 28,
) -> list[dict[str, Any]]:
    """Select WT controls + up to `max_noncontrol` (`28`) variants for Phase-1B `arm2+bare` AF3."""
    parent_ref: dict[str, tuple[float, float]] = {}
    controls: list[dict[str, Any]] = []
    for r in phase1a_rows:
        if int(r.get("is_control") or 0) == 1:
            pid = str(r["parent_id"])
            p_n523 = w4._as_float_opt(r.get("decoy_n523_iptm"))
            p_ipsae = w4._as_float_opt(r.get("glyco_ipSAE_total"))
            parent_ref[pid] = (
                p_n523 if p_n523 is not None else 1.0,
                p_ipsae if p_ipsae is not None else 0.0,
            )
            controls.append(dict(r))

    candidates: list[dict[str, Any]] = []
    for r in phase1a_rows:
        if int(r.get("is_control") or 0) == 1:
            continue
        pid = str(r["parent_id"])
        a3_ip = w4._as_float_opt(r.get("arm2_a3g3f_ipTM"))
        ctld = w4._as_int_opt(r.get("arm2_ctld_contacts"))
        n523_ip = w4._as_float_opt(r.get("decoy_n523_iptm"))
        ipsae = w4._as_float_opt(r.get("glyco_ipSAE_total")) or 0.0
        if a3_ip is None or a3_ip < 0.60 or ctld != 0 or n523_ip is None:
            continue
        p_n523, p_ipsae = parent_ref.get(pid, (1.0, 0.0))
        if (n523_ip < p_n523) or (ipsae > p_ipsae) or (n523_ip <= 0.35):
            candidates.append(dict(r))

    candidates.sort(
        key=lambda x: (
            w4._as_float_opt(x.get("decoy_n523_iptm")) if w4._as_float_opt(x.get("decoy_n523_iptm")) is not None else 9.0,
            -(
                (w4._as_float_opt(x.get("arm2_a3g3f_ipTM")) or 0.0)
                + (w4._as_float_opt(x.get("glyco_ipSAE_total")) or 0.0)
            ),
        )
    )
    return controls + candidates[: int(max_noncontrol)]


# ---------------- Stage 1 Runner (`stage1_single_scan`) ----------------
def _write_af3_pair_jsons(
    rows: Sequence[Mapping[str, Any]],
    *,
    arm2_seq: str,
    n523_seq: str,
    msa_opt: str | None,
    a3g3f_in: Path | None = None,
    n523_in: Path | None = None,
    bare_in: Path | None = None,
    seed: int = 1,
) -> None:
    for d in (a3g3f_in, n523_in, bare_in):
        if d is not None:
            d.mkdir(parents=True, exist_ok=True)
    for r in rows:
        did_lo = str(r["design_id"]).lower()
        b_seq = str(r["sequence"]).strip().upper()
        if a3g3f_in is not None:
            (a3g3f_in / f"{did_lo}.json").write_text(
                json.dumps(
                    gb.build_af3_glyco_json(
                        name=did_lo,
                        target_seq=arm2_seq,
                        target_n624_1based=w8.ARM2_N624_POS,
                        glycoform="A3G3F",
                        binder_seq=b_seq,
                        target_msa_json=msa_opt,
                        seed=seed,
                    )
                ),
                encoding="utf-8",
            )
        if n523_in is not None:
            j_n523 = f"{did_lo}_decoy_n523"
            (n523_in / f"{j_n523}.json").write_text(
                json.dumps(
                    gb.build_af3_glyco_json(
                        name=j_n523,
                        target_seq=n523_seq,
                        target_n624_1based=w8.N523_POS,
                        glycoform="A3G3F",
                        binder_seq=b_seq,
                        target_msa_json=msa_opt,
                        seed=seed,
                    )
                ),
                encoding="utf-8",
            )
        if bare_in is not None:
            j_b = f"{did_lo}_bare"
            (bare_in / f"{j_b}.json").write_text(
                json.dumps(
                    gb.build_af3_glyco_json(
                        name=j_b,
                        target_seq=arm2_seq,
                        target_n624_1based=w8.ARM2_N624_POS,
                        glycoform=None,
                        binder_seq=b_seq,
                        target_msa_json=msa_opt,
                        seed=seed,
                    )
                ),
                encoding="utf-8",
            )


def _score_a3g3f_n523_bare_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    a3_dir: Path,
    n523_dir: Path,
    bare_dir: Path | None = None,
) -> list[dict[str, Any]]:
    scored: list[dict[str, Any]] = []
    for base in rows:
        did = str(base["design_id"])
        did_lo = did.lower()
        row: dict[str, Any] = dict(base)

        res_a3 = gb.resolve_af3_run_files(a3_dir, did, bare=False) if a3_dir.exists() else None
        a3_ip: float | None = None
        a3_ips: float | None = None
        if res_a3 is not None:
            sc_a3 = w5.score_arm2_a3g3f_complex(
                res_a3[0], res_a3[1], res_a3[2], design_s4_pdb=None, bare=False, glycoform="A3G3F"
            )
            row.update(sc_a3)
            row["holo_struct"] = str(res_a3[2])
            a3_ip = float(sc_a3["arm2_a3g3f_ipTM"])
            a3_ips = float(sc_a3["glyco_ipSAE_total"])
            row["arm2_a3g3f_ipTM_s1"] = f"{a3_ip:.4f}"
            row["glyco_ipSAE_total_s1"] = f"{a3_ips:.4f}"
            row["arm2_ctld_contacts_s1"] = int(sc_a3["arm2_ctld_contacts"])
            row["iptm"] = f"{max(0.0, min(1.0, a3_ip)):.4f}"
            row["ipsae"] = f"{max(0.0, min(1.0, a3_ips)):.4f}"
            pl_val = w6._binder_plddt_from_conf(res_a3[1], binder_chain="B")
            row["plddt"] = f"{max(0.0, min(100.0, pl_val)):.2f}" if pl_val is not None else ""
            a3_atoms = w3.parse_mmcif_heavy_atoms(res_a3[2])
            nonstem_hit, mgf_hit = w6._count_nonstem_sugar_contacts(
                a3_atoms, asn_res_id=w8.ARM2_N624_POS, cutoff=4.5
            )
            row["nonstem_sugars_hit"] = nonstem_hit
            row["nonstem_man_gal_fuc_hit"] = mgf_hit
        else:
            row.setdefault("arm2_a3g3f_ipTM", "")
            row.setdefault("glyco_ipSAE_total", "")
            row.setdefault("arm2_ctld_contacts", "")

        res_n523 = gb.resolve_af3_run_files(n523_dir, f"{did_lo}_decoy_n523", bare=False) if n523_dir.exists() else None
        if res_n523 is not None:
            ds_523 = json.loads(res_n523[0].read_text(encoding="utf-8"))
            dv_523 = float(gb.extract_af3_chain_iptms(ds_523, bare=False)["glyco_ipTM"])
            row["decoy_n523_iptm"] = f"{dv_523:.4f}"
            row["decoy_n523_iptm_s1"] = f"{dv_523:.4f}"
            row["n523_struct"] = str(res_n523[2])
        else:
            row.setdefault("decoy_n523_iptm", "")
            row.setdefault("decoy_n523_iptm_s1", "")

        res_b = gb.resolve_af3_run_files(bare_dir, did, bare=True) if (bare_dir is not None and bare_dir.exists()) else None
        if res_b is not None:
            sc_b = w5.score_arm2_a3g3f_complex(res_b[0], res_b[1], res_b[2], bare=True)
            b_ip = float(sc_b["arm2_bare_ipTM"])
            b_ips = float(sc_b["arm2_bare_ipSAE"])
            row["arm2_bare_ipTM"] = f"{b_ip:.4f}"
            row["arm2_bare_ipTM_s1"] = f"{b_ip:.4f}"
            row["arm2_bare_ipSAE"] = f"{b_ips:.4f}"
            row["bare_nc45"] = sc_b["bare_nc45"]
            row["bare_struct"] = str(res_b[2])
            if a3_ip is not None:
                row["delta_vs_bare"] = f"{(a3_ip - b_ip):.4f}"
            if a3_ips is not None:
                row["delta_ipSAE_vs_bare"] = f"{(a3_ips - b_ips):.4f}"
        else:
            for k in (
                "arm2_bare_ipTM", "arm2_bare_ipTM_s1", "arm2_bare_ipSAE",
                "bare_nc45", "delta_vs_bare", "delta_ipSAE_vs_bare", "bare_struct",
            ):
                row.setdefault(k, "")

        scored.append(row)
    return scored


def run_stage1_single_scan(
    *,
    run: Path,
    out_dir: Path,
    wave7_master_tsv: Path = Path(w8.DEFAULT_WAVE7_MASTER),
    msa_json: Path | None = Path(w8.DEFAULT_MSA_JSON),
    arm2_fasta: str = "",
    n523_fasta: str = "",
    max_bare_noncontrol: int = 28,
    jax_cache_dir: str = w8.DEFAULT_JAX_CACHE,
    runner: Any | None = None,
) -> dict[str, Any]:
    """Run Stage 1 2-phase single-site scan (`arm2+A3G3F` & `N523+A3G3F`, then shortlist `arm2+bare`) in ONE HotRunner."""
    from af3_hall import predictor as hall_pred

    out_dir.mkdir(parents=True, exist_ok=True)
    s1_dir = out_dir / "stage1"
    s1_dir.mkdir(parents=True, exist_ok=True)

    parents = load_wave9_parents(wave7_master_tsv)
    _, arm2_seq = w8._ensure_arm2_fasta(run, out_dir, arm2_fasta)
    n523_seq = w8._resolve_n523_seq(msa_json, n523_fasta=n523_fasta)
    msa_opt = str(msa_json) if (msa_json is not None and Path(msa_json).exists()) else None

    variants = generate_wave9_single_mutants(parents)
    gb.write_tsv(s1_dir / "stage1_library.tsv", variants)

    a3_in, a3_out = s1_dir / "af3_a3g3f_in", s1_dir / "af3_a3g3f_out"
    n523_in, n523_out = s1_dir / "af3_n523_in", s1_dir / "af3_n523_out"
    bare_in, bare_out = s1_dir / "af3_bare_in", s1_dir / "af3_bare_out"
    _write_af3_pair_jsons(
        variants,
        arm2_seq=arm2_seq,
        n523_seq=n523_seq,
        msa_opt=msa_opt,
        a3g3f_in=a3_in,
        n523_in=n523_in,
        seed=1,
    )

    shared_runner = runner
    need_p1a = any(
        not (out_d / jp.stem / f"{jp.stem}_summary_confidences.json").exists()
        for in_d, out_d in ((a3_in, a3_out), (n523_in, n523_out))
        for jp in sorted(in_d.glob("*.json"))
    )
    if need_p1a and shared_runner is None:
        shared_runner = hall_pred.AF3HotRunner(
            jax_cache_dir=jax_cache_dir,
            num_recycles=3,
            num_diffusion_samples=1,
            flash_attention="triton",
            buckets=w8.WAVE8_BUCKETS,
        )

    c1a = w8._run_af3_json_batches(
        (("a3g3f", a3_in, a3_out), ("n523", n523_in, n523_out)),
        jax_cache_dir=jax_cache_dir,
        runner=shared_runner,
    )

    p1a_scored = _score_a3g3f_n523_bare_rows(variants, a3_dir=a3_out, n523_dir=n523_out, bare_dir=None)
    shortlist = select_stage1_bare_shortlist(p1a_scored, max_noncontrol=max_bare_noncontrol)
    gb.write_tsv(s1_dir / "stage1_bare_shortlist.tsv", shortlist)

    _write_af3_pair_jsons(
        shortlist,
        arm2_seq=arm2_seq,
        n523_seq=n523_seq,
        msa_opt=msa_opt,
        bare_in=bare_in,
        seed=1,
    )
    need_p1b = any(
        not (bare_out / jp.stem / f"{jp.stem}_summary_confidences.json").exists()
        for jp in sorted(bare_in.glob("*.json"))
    )
    if need_p1b and shared_runner is None:
        shared_runner = hall_pred.AF3HotRunner(
            jax_cache_dir=jax_cache_dir,
            num_recycles=3,
            num_diffusion_samples=1,
            flash_attention="triton",
            buckets=w8.WAVE8_BUCKETS,
        )
    c1b = w8._run_af3_json_batches(
        (("bare", bare_in, bare_out),),
        jax_cache_dir=jax_cache_dir,
        runner=shared_runner,
    )

    singles = _score_a3g3f_n523_bare_rows(variants, a3_dir=a3_out, n523_dir=n523_out, bare_dir=bare_out)
    short_ids = {str(r["design_id"]) for r in shortlist}
    for r in singles:
        r["bare_shortlisted"] = int(str(r["design_id"]) in short_ids)
    gb.write_tsv(s1_dir / "stage1_singles.tsv", singles)

    return {
        "n_variants": len(variants),
        "n_shortlisted_bare": len(shortlist),
        "af3_phase1a": c1a,
        "af3_phase1b": c1b,
    }


def cmd_stage1_single_scan(args: argparse.Namespace) -> int:
    res = run_stage1_single_scan(
        run=Path(args.run),
        out_dir=Path(args.out_dir),
        wave7_master_tsv=Path(args.wave7_master),
        msa_json=Path(args.msa_json) if args.msa_json else None,
        arm2_fasta=str(args.arm2_fasta or ""),
        n523_fasta=str(args.n523_fasta or ""),
        max_bare_noncontrol=int(args.max_bare_noncontrol),
        jax_cache_dir=args.jax_cache_dir,
    )
    LOG.info("stage1_single_scan DONE: %s", res)
    return 0


# ---------------- Stage 2: Combinatorial Synergy (`stage2_combo_scan`) ----------------
def build_wave9_combo_mutants(
    stage1_rows: Sequence[Mapping[str, Any]],
    *,
    max_positions_per_parent: int = 6,
    max_combos_per_parent: int = 12,
    max_hydropatch: int = 5,
) -> list[dict[str, Any]]:
    """Build up to `12` double & triple combos/parent from Stage-1 singles passing `bare <= 0.22` guard."""
    parent_seqs: dict[str, str] = {}
    parent_meta: dict[str, Mapping[str, Any]] = {}
    for r in stage1_rows:
        if int(r.get("is_control") or 0) == 1:
            pid = str(r["parent_id"])
            parent_seqs[pid] = str(r["sequence"]).strip().upper()
            parent_meta[pid] = r

    combos: list[dict[str, Any]] = []
    seen_seqs: set[str] = set(parent_seqs.values())

    for pid, _ in WAVE9_PARENTS:
        p_seq = parent_seqs.get(pid, "")
        if not p_seq:
            sub_wt = [r for r in stage1_rows if str(r.get("parent_id")) == pid]
            if not sub_wt:
                continue
            # Reconstruct parent seq from first single mutant if WT wasn't passed
            r0 = sub_wt[0]
            mut_str = str(r0.get("mutations") or "")
            s0 = list(str(r0["sequence"]).strip().upper())
            pos_i = int(r0.get("mut_pos") or 0)
            if pos_i >= 1 and mut_str and mut_str != "WT":
                s0[pos_i - 1] = mut_str[0]
            p_seq = "".join(s0)
            parent_meta[pid] = r0
            seen_seqs.add(p_seq)

        # 1) Filter Stage-1 single mutants passing all strict guards (incl. bare <= 0.22)
        by_pos: dict[int, dict[str, Any]] = {}
        for r in stage1_rows:
            if str(r.get("parent_id")) != pid or int(r.get("is_control") or 0) == 1:
                continue
            seq = str(r.get("sequence") or "").strip().upper()
            if not seq or seq.count("C") != 0 or seq.count("P") != 0 or gb.SEQUON_LOOKAHEAD_RE.search(seq):
                continue
            hp = w4._as_int_opt(r.get("max_hydropatch"))
            if hp is None:
                hp = int(gb.validate_glyco_binder_seq(seq, "ligandmpnn").get("max_hydropatch", 0))
            if hp > int(max_hydropatch):
                continue
            a3_ip = w4._as_float_opt(r.get("arm2_a3g3f_ipTM"))
            ctld = w4._as_int_opt(r.get("arm2_ctld_contacts"))
            bare_ip = w4._as_float_opt(r.get("arm2_bare_ipTM"))
            n523_ip = w4._as_float_opt(r.get("decoy_n523_iptm"))
            ipsae = w4._as_float_opt(r.get("glyco_ipSAE_total")) or 0.0
            pos_i = w4._as_int_opt(r.get("mut_pos")) or 0
            if pos_i <= 0 or a3_ip is None or a3_ip < 0.62 or ctld != 0 or bare_ip is None or bare_ip > 0.22:
                continue
            n523_val = n523_ip if n523_ip is not None else 9.0
            rank_key = (n523_val, -(a3_ip + ipsae))
            prev = by_pos.get(pos_i)
            if prev is None or rank_key < prev["_rank_key"]:
                rec = dict(r)
                rec["_pos"] = pos_i
                rec["_orig_aa"] = p_seq[pos_i - 1]
                rec["_mut_aa"] = seq[pos_i - 1]
                rec["_n523"] = n523_val
                rec["_ipsae"] = ipsae
                rec["_sum"] = a3_ip + ipsae
                rec["_rank_key"] = rank_key
                by_pos[pos_i] = rec

        top_pos = sorted(by_pos.values(), key=lambda x: x["_rank_key"])[: int(max_positions_per_parent)]
        if len(top_pos) < 2:
            continue

        def _make_combo(picked: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
            ordered = sorted(picked, key=lambda x: int(x["_pos"]))
            chars = list(p_seq)
            mut_tuples: list[tuple[int, str, str]] = []
            mut_tags: list[str] = []
            for item in ordered:
                pos_i = int(item["_pos"])
                orig_aa = str(item["_orig_aa"])
                mut_aa = str(item["_mut_aa"])
                chars[pos_i - 1] = mut_aa
                mut_tuples.append((pos_i, orig_aa, mut_aa))
                mut_tags.append(f"{orig_aa}{pos_i}{mut_aa}")
            c_seq = "".join(chars)
            if c_seq in seen_seqs:
                return None
            ok, hp_c = _check_wave9_seq_rules(c_seq, mutations=mut_tuples, max_hydropatch=max_hydropatch)
            if not ok:
                return None
            seen_seqs.add(c_seq)
            mut_str = "_".join(mut_tags)
            pmeta = parent_meta[pid]
            return {
                "design_id": f"{pid}_{mut_str}",
                "parent_id": pid,
                "source_design_id": str(pmeta.get("source_design_id") or pid),
                "source_backbone": str(pmeta.get("source_backbone") or "w2a_bb02"),
                "stage_origin": "stage2_combo",
                "target_glycoform": "A3G3F",
                "is_control": 0,
                "n_mutations": len(ordered),
                "mut_pos": ",".join(str(int(x["_pos"])) for x in ordered),
                "mutations": "+".join(mut_tags),
                "sequence": c_seq,
                "binder_len": len(c_seq),
                "cys_cnt": 0,
                "pro_cnt": 0,
                "sequon_cnt": 0,
                "max_hydropatch": hp_c,
            }

        # 2) Build top pairs (from top 5 positions) and top triples (best N523-reducer + best ipSAE-booster)
        pair_cands = list(itertools.combinations(top_pos[:5], 2))
        pair_cands.sort(
            key=lambda ab: (
                ab[0]["_n523"] + ab[1]["_n523"],
                -(ab[0]["_sum"] + ab[1]["_sum"]),
            )
        )

        best_n523_pos = min(top_pos, key=lambda x: (x["_n523"], -x["_sum"]))["_pos"]
        best_ipsae_pos = max(top_pos, key=lambda x: (x["_ipsae"], -x["_n523"]))["_pos"]
        triple_cands = list(itertools.combinations(top_pos, 3)) if len(top_pos) >= 3 else []
        triple_cands.sort(
            key=lambda abc: (
                -(int(any(x["_pos"] == best_n523_pos for x in abc)) + int(any(x["_pos"] == best_ipsae_pos for x in abc))),
                sum(x["_n523"] for x in abc),
                -sum(x["_ipsae"] for x in abc),
            )
        )

        parent_combos: list[dict[str, Any]] = []
        pair_cap = 8 if triple_cands else int(max_combos_per_parent)
        leftover_pairs: list[tuple[Mapping[str, Any], ...]] = []
        for grp in pair_cands:
            if len(parent_combos) < pair_cap:
                c_rec = _make_combo(grp)
                if c_rec is not None:
                    parent_combos.append(c_rec)
            else:
                leftover_pairs.append(grp)

        for grp in triple_cands:
            if len(parent_combos) >= int(max_combos_per_parent):
                break
            c_rec = _make_combo(grp)
            if c_rec is not None:
                parent_combos.append(c_rec)

        for grp in leftover_pairs:
            if len(parent_combos) >= int(max_combos_per_parent):
                break
            c_rec = _make_combo(grp)
            if c_rec is not None:
                parent_combos.append(c_rec)

        combos.extend(parent_combos)

    return combos


def run_stage2_combo_scan(
    *,
    run: Path,
    out_dir: Path,
    msa_json: Path | None = Path(w8.DEFAULT_MSA_JSON),
    arm2_fasta: str = "",
    n523_fasta: str = "",
    jax_cache_dir: str = w8.DEFAULT_JAX_CACHE,
    runner: Any | None = None,
) -> dict[str, Any]:
    """Generate and evaluate up to `24` Wave-9 double/triple combos on `arm2+A3G3F`, `N523+A3G3F`, `arm2+bare`."""
    from af3_hall import predictor as hall_pred

    s1_tsv = out_dir / "stage1" / "stage1_singles.tsv"
    if not s1_tsv.exists():
        raise FileNotFoundError(f"Missing Stage-1 singles TSV: {s1_tsv}")
    s1_rows = gb.read_tsv(s1_tsv)

    s2_dir = out_dir / "stage2"
    s2_dir.mkdir(parents=True, exist_ok=True)
    combos = build_wave9_combo_mutants(s1_rows)
    combo_cols = [
        "design_id", "parent_id", "source_design_id", "source_backbone", "stage_origin",
        "is_control", "n_mutations", "mut_pos", "mutations", "sequence", "binder_len",
        "cys_cnt", "pro_cnt", "sequon_cnt", "max_hydropatch",
        "arm2_a3g3f_ipTM", "arm2_bare_ipTM", "delta_vs_bare", "decoy_n523_iptm",
        "glyco_ipSAE_total", "arm2_ctld_contacts",
    ]
    if not combos:
        gb.write_tsv(s2_dir / "stage2_combos.tsv", [], combo_cols)
        LOG.info("stage2_combo_scan: 0 combos generated; skipping AF3 cleanly")
        return {"n_combos": 0, "af3": {"a3g3f": 0, "n523": 0, "bare": 0}}

    _, arm2_seq = w8._ensure_arm2_fasta(run, out_dir, arm2_fasta)
    n523_seq = w8._resolve_n523_seq(msa_json, n523_fasta=n523_fasta)
    msa_opt = str(msa_json) if (msa_json is not None and Path(msa_json).exists()) else None

    a3_in, a3_out = s2_dir / "af3_a3g3f_in", s2_dir / "af3_a3g3f_out"
    n523_in, n523_out = s2_dir / "af3_n523_in", s2_dir / "af3_n523_out"
    bare_in, bare_out = s2_dir / "af3_bare_in", s2_dir / "af3_bare_out"
    _write_af3_pair_jsons(
        combos,
        arm2_seq=arm2_seq,
        n523_seq=n523_seq,
        msa_opt=msa_opt,
        a3g3f_in=a3_in,
        n523_in=n523_in,
        bare_in=bare_in,
        seed=1,
    )

    need_run = any(
        not (out_d / jp.stem / f"{jp.stem}_summary_confidences.json").exists()
        for in_d, out_d in ((a3_in, a3_out), (n523_in, n523_out), (bare_in, bare_out))
        for jp in sorted(in_d.glob("*.json"))
    )
    shared_runner = runner
    if need_run and shared_runner is None:
        shared_runner = hall_pred.AF3HotRunner(
            jax_cache_dir=jax_cache_dir,
            num_recycles=3,
            num_diffusion_samples=1,
            flash_attention="triton",
            buckets=w8.WAVE8_BUCKETS,
        )

    counts = w8._run_af3_json_batches(
        (("a3g3f", a3_in, a3_out), ("n523", n523_in, n523_out), ("bare", bare_in, bare_out)),
        jax_cache_dir=jax_cache_dir,
        runner=shared_runner,
    )
    scored = _score_a3g3f_n523_bare_rows(combos, a3_dir=a3_out, n523_dir=n523_out, bare_dir=bare_out)
    gb.write_tsv(s2_dir / "stage2_combos.tsv", scored)
    return {"n_combos": len(scored), "af3": counts}


def cmd_stage2_combo_scan(args: argparse.Namespace) -> int:
    res = run_stage2_combo_scan(
        run=Path(args.run),
        out_dir=Path(args.out_dir),
        msa_json=Path(args.msa_json) if args.msa_json else None,
        arm2_fasta=str(args.arm2_fasta or ""),
        n523_fasta=str(args.n523_fasta or ""),
        jax_cache_dir=args.jax_cache_dir,
    )
    LOG.info("stage2_combo_scan DONE: %s", res)
    return 0


# ---------------- Stage 3: Finalist Selection, 3-Seed Confirmation, Pucker-Aware tmol ----------------
def select_wave9_finalists(
    stage1_rows: Sequence[Mapping[str, Any]],
    stage2_rows: Sequence[Mapping[str, Any]],
    *,
    max_finalists: int = 8,
) -> list[dict[str, Any]]:
    """Select Top `<= 8` finalists across deduplicated Stage 1 + Stage 2 passing `ctld==0`, `a3g3f>=0.58`, `delta>=0.30`."""
    by_seq: dict[str, dict[str, Any]] = {}
    for r in list(stage2_rows) + list(stage1_rows):
        seq = str(r.get("sequence") or "").strip().upper()
        if not seq or seq.count("C") != 0 or seq.count("P") != 0 or gb.SEQUON_LOOKAHEAD_RE.search(seq):
            continue
        if seq not in by_seq:
            by_seq[seq] = dict(r)
        else:
            # Prefer row that has bare evaluated / higher stage
            prev = by_seq[seq]
            if (w4._as_float_opt(r.get("delta_vs_bare")) is not None) and (
                w4._as_float_opt(prev.get("delta_vs_bare")) is None
            ):
                by_seq[seq] = dict(r)

    passers: list[dict[str, Any]] = []
    for r in by_seq.values():
        ctld = w4._as_int_opt(r.get("arm2_ctld_contacts"))
        a3_ip = w4._as_float_opt(r.get("arm2_a3g3f_ipTM"))
        d_bare = w4._as_float_opt(r.get("delta_vs_bare"))
        ips = w4._as_float_opt(r.get("glyco_ipSAE_total")) or 0.0
        n523 = w4._as_float_opt(r.get("decoy_n523_iptm"))
        if ctld != 0 or a3_ip is None or a3_ip < 0.58 or d_bare is None or d_bare < 0.30:
            continue
        n523_v = n523 if n523 is not None else 1.0
        rscore = a3_ip + ips + d_bare - 2.0 * max(0.0, n523_v - 0.25)
        rec = dict(r)
        rec["target_glycoform"] = "A3G3F"
        rec["stage3_rank_score"] = f"{rscore:.4f}"
        rec["_prio_n523_ok"] = int(n523 is not None and n523 <= 0.35)
        rec["_rscore"] = rscore
        passers.append(rec)

    passers.sort(
        key=lambda x: (x["_prio_n523_ok"], x["_rscore"], w4._as_float_opt(x.get("arm2_a3g3f_ipTM")) or 0.0),
        reverse=True,
    )
    out: list[dict[str, Any]] = []
    for r in passers[: int(max_finalists)]:
        r.pop("_prio_n523_ok", None)
        r.pop("_rscore", None)
        out.append(r)
    return out


def _copy_af3_run_dir(src_files: tuple[Path, Path, Path], dst_dir: Path, dst_stem: str) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for src_p, suffix in zip(src_files, ("_summary_confidences.json", "_confidences.json", "_model.cif")):
        dst_p = dst_dir / f"{dst_stem}{suffix}"
        if not dst_p.exists():
            shutil.copyfile(src_p, dst_p)


def cmd_stage3_finalists_prep(args: argparse.Namespace) -> int:
    """Select Top `<= 8` finalists, stage `seed=1` AF3 outputs, and prep Stage-3 JSONs."""
    run = Path(args.run)
    out_dir = Path(args.out_dir)
    s1_dir = out_dir / "stage1"
    s2_dir = out_dir / "stage2"
    s3_dir = out_dir / "stage3"
    s3_dir.mkdir(parents=True, exist_ok=True)

    _, arm2_seq = w8._ensure_arm2_fasta(run, out_dir, str(getattr(args, "arm2_fasta", "") or ""))
    msa_json = Path(args.msa_json) if getattr(args, "msa_json", "") else None
    msa_opt = msa_json if (msa_json is not None and msa_json.exists()) else None
    n523_seq = w8._resolve_n523_seq(msa_opt, n523_fasta=str(getattr(args, "n523_fasta", "") or ""))

    s1_rows = gb.read_tsv(s1_dir / "stage1_singles.tsv") if (s1_dir / "stage1_singles.tsv").exists() else []
    s2_rows = gb.read_tsv(s2_dir / "stage2_combos.tsv") if (s2_dir / "stage2_combos.tsv").exists() else []
    finalists = select_wave9_finalists(s1_rows, s2_rows, max_finalists=int(args.max_finalists))
    fin_cols = list(finalists[0].keys()) if finalists else ["design_id", "parent_id", "sequence", "arm2_a3g3f_ipTM"]
    gb.write_tsv(s3_dir / "stage3_finalists.tsv", finalists, fin_cols)

    # Resolve N767 decoy window
    n767_seq_tup: tuple[str, int] | None = None
    n767_fa_arg = str(getattr(args, "n767_fasta", "") or "")
    lo767, hi767, n767_uni = mc2.DECOY_SITES["N767"]
    d_npos767 = n767_uni - lo767 + 1
    if n767_fa_arg and Path(n767_fa_arg).exists():
        dseq = w8._read_fasta_seq(Path(n767_fa_arg))
        if 1 <= d_npos767 <= len(dseq) and dseq[d_npos767 - 1] == "N":
            n767_seq_tup = (dseq, d_npos767)
    elif msa_opt is not None:
        dseq = p1._extract_subseq_from_msa(msa_opt, lo767, hi767)
        if 1 <= d_npos767 <= len(dseq) and dseq[d_npos767 - 1] == "N":
            n767_seq_tup = (dseq, d_npos767)

    # Stage-3 directories
    s1_a3_out = s3_dir / "af3_a3g3f_s1_out"
    s1_b_out = s3_dir / "af3_bare_s1_out"
    s1_n523_out = s3_dir / "af3_n523_s1_out"
    pdbs_dir = s3_dir / "pdbs"
    s4_dir = s3_dir / "s4_design_pdbs"
    for d in (s1_a3_out, s1_b_out, s1_n523_out, pdbs_dir, s4_dir):
        d.mkdir(parents=True, exist_ok=True)

    in_dirs = {
        "a3_s2": s3_dir / "af3_a3g3f_s2_in",
        "a3_s3": s3_dir / "af3_a3g3f_s3_in",
        "b_s2": s3_dir / "af3_bare_s2_in",
        "b_s3": s3_dir / "af3_bare_s3_in",
        "n523_s2": s3_dir / "af3_n523_s2_in",
        "n523_s3": s3_dir / "af3_n523_s3_in",
        "a1g0f": s3_dir / "af3_a1g0f_in",
        "a3g0f": s3_dir / "af3_a3g0f_in",
        "a4g2f": s3_dir / "af3_a4g2f_in",
        "n767": s3_dir / "af3_n767_in",
        "mono": s3_dir / "af3_mono_in",
        "histag": s3_dir / "af3_histag_in",
    }
    for d in in_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    for r in finalists:
        did = str(r["design_id"])
        did_lo = did.lower()
        b_seq = str(r["sequence"]).strip().upper()

        # Copy Stage-1/2 seed=1 AF3 outputs into stage3/af3_*_s1_out
        src_dir_base = s2_dir if str(r.get("stage_origin") or "") == "stage2_combo" else s1_dir
        src_a3 = gb.resolve_af3_run_files(src_dir_base / "af3_a3g3f_out", did, bare=False)
        src_b = gb.resolve_af3_run_files(src_dir_base / "af3_bare_out", did, bare=True)
        src_n523 = gb.resolve_af3_run_files(src_dir_base / "af3_n523_out", f"{did_lo}_decoy_n523", bare=False)
        if src_a3 is not None:
            _copy_af3_run_dir(src_a3, s1_a3_out / did_lo, did_lo)
            w6._write_s4neck_complex_pdb(src_a3[2], pdbs_dir / f"{did}.pdb", s4_crop_pdb=s4_dir / f"{did}.pdb")
        if src_b is not None:
            _copy_af3_run_dir(src_b, s1_b_out / f"{did_lo}_bare", f"{did_lo}_bare")
        if src_n523 is not None:
            _copy_af3_run_dir(src_n523, s1_n523_out / f"{did_lo}_decoy_n523", f"{did_lo}_decoy_n523")

        # Seeds 2 & 3 on arm2+A3G3F, arm2+bare, AND N523+A3G3F
        for s_val, a3_d, b_d, n5_d in (
            (2, in_dirs["a3_s2"], in_dirs["b_s2"], in_dirs["n523_s2"]),
            (3, in_dirs["a3_s3"], in_dirs["b_s3"], in_dirs["n523_s3"]),
        ):
            j_g = f"{did_lo}_s{s_val}"
            (a3_d / f"{j_g}.json").write_text(
                json.dumps(
                    gb.build_af3_glyco_json(
                        name=j_g,
                        target_seq=arm2_seq,
                        target_n624_1based=w8.ARM2_N624_POS,
                        glycoform="A3G3F",
                        binder_seq=b_seq,
                        target_msa_json=msa_opt,
                        seed=s_val,
                    )
                ),
                encoding="utf-8",
            )
            j_b = f"{did_lo}_bare_s{s_val}"
            (b_d / f"{j_b}.json").write_text(
                json.dumps(
                    gb.build_af3_glyco_json(
                        name=j_b,
                        target_seq=arm2_seq,
                        target_n624_1based=w8.ARM2_N624_POS,
                        glycoform=None,
                        binder_seq=b_seq,
                        target_msa_json=msa_opt,
                        seed=s_val,
                    )
                ),
                encoding="utf-8",
            )
            j_n5 = f"{did_lo}_decoy_n523_s{s_val}"
            (n5_d / f"{j_n5}.json").write_text(
                json.dumps(
                    gb.build_af3_glyco_json(
                        name=j_n5,
                        target_seq=n523_seq,
                        target_n624_1based=w8.N523_POS,
                        glycoform="A3G3F",
                        binder_seq=b_seq,
                        target_msa_json=msa_opt,
                        seed=s_val,
                    )
                ),
                encoding="utf-8",
            )

        # Breadth glycoforms: A1G0F, A3G0F, A4G2F
        for gf, gf_key in (("A1G0F", "a1g0f"), ("A3G0F", "a3g0f"), ("A4G2F", "a4g2f")):
            j_gf = f"{did_lo}_{gf_key}"
            (in_dirs[gf_key] / f"{j_gf}.json").write_text(
                json.dumps(
                    gb.build_af3_glyco_json(
                        name=j_gf,
                        target_seq=arm2_seq,
                        target_n624_1based=w8.ARM2_N624_POS,
                        glycoform=gf,
                        binder_seq=b_seq,
                        target_msa_json=msa_opt,
                        seed=1,
                    )
                ),
                encoding="utf-8",
            )

        # N767 + A3G3F decoy
        if n767_seq_tup is not None:
            dseq, d_npos = n767_seq_tup
            jname = f"{did_lo}_decoy_n767"
            (in_dirs["n767"] / f"{jname}.json").write_text(
                json.dumps(
                    gb.build_af3_glyco_json(
                        name=jname,
                        target_seq=dseq,
                        target_n624_1based=d_npos,
                        glycoform="A3G3F",
                        binder_seq=b_seq,
                        target_msa_json=msa_opt,
                        seed=1,
                    )
                ),
                encoding="utf-8",
            )

        # Monomer self-fold
        jm = {
            "name": f"{did_lo}_mono",
            "modelSeeds": [1],
            "dialect": "alphafold3",
            "version": 1,
            "sequences": [
                {
                    "protein": {
                        "id": "A",
                        "sequence": b_seq,
                        "unpairedMsa": f">b\n{b_seq}\n",
                        "pairedMsa": "",
                        "templates": [],
                    }
                }
            ],
        }
        (in_dirs["mono"] / f"{did_lo}_mono.json").write_text(json.dumps(jm), encoding="utf-8")

        # N-His6 & C-His6 on arm2 + A3G3F
        ht_vars = mc2.build_histag_variants(b_seq)
        for tname, info in ht_vars.items():
            if info["seq_ok"]:
                jname = f"{did_lo}_{tname.lower()}"
                (in_dirs["histag"] / f"{jname}.json").write_text(
                    json.dumps(
                        gb.build_af3_glyco_json(
                            name=jname,
                            target_seq=arm2_seq,
                            target_n624_1based=w8.ARM2_N624_POS,
                            glycoform="A3G3F",
                            binder_seq=str(info["sequence"]),
                            target_msa_json=msa_opt,
                            seed=1,
                        )
                    ),
                    encoding="utf-8",
                )

    LOG.info("stage3_finalists_prep: selected %d finalists (max=%d)", len(finalists), int(args.max_finalists))
    return 0


def run_stage3_af3(
    s3_dir: Path,
    *,
    jax_cache_dir: str = w8.DEFAULT_JAX_CACHE,
    runner: Any | None = None,
) -> dict[str, int]:
    """Run Stage-3 AF3 batches (3-seed s2/s3 for A3G3F/bare/N523, A1G0F, A3G0F, A4G2F, N767, mono, His6) in ONE HotRunner."""
    return w8._run_af3_json_batches(
        (
            ("a3g3f_s2", s3_dir / "af3_a3g3f_s2_in", s3_dir / "af3_a3g3f_s2_out"),
            ("a3g3f_s3", s3_dir / "af3_a3g3f_s3_in", s3_dir / "af3_a3g3f_s3_out"),
            ("bare_s2", s3_dir / "af3_bare_s2_in", s3_dir / "af3_bare_s2_out"),
            ("bare_s3", s3_dir / "af3_bare_s3_in", s3_dir / "af3_bare_s3_out"),
            ("n523_s2", s3_dir / "af3_n523_s2_in", s3_dir / "af3_n523_s2_out"),
            ("n523_s3", s3_dir / "af3_n523_s3_in", s3_dir / "af3_n523_s3_out"),
            ("a1g0f", s3_dir / "af3_a1g0f_in", s3_dir / "af3_a1g0f_out"),
            ("a3g0f", s3_dir / "af3_a3g0f_in", s3_dir / "af3_a3g0f_out"),
            ("a4g2f", s3_dir / "af3_a4g2f_in", s3_dir / "af3_a4g2f_out"),
            ("n767", s3_dir / "af3_n767_in", s3_dir / "af3_n767_out"),
            ("mono", s3_dir / "af3_mono_in", s3_dir / "af3_mono_out"),
            ("histag", s3_dir / "af3_histag_in", s3_dir / "af3_histag_out"),
        ),
        jax_cache_dir=jax_cache_dir,
        runner=runner,
    )


def cmd_stage3_af3(args: argparse.Namespace) -> int:
    counts = run_stage3_af3(Path(args.out_dir) / "stage3", jax_cache_dir=args.jax_cache_dir)
    LOG.info("stage3_af3 DONE: %s", counts)
    return 0


def cmd_stage3_prep_reglyco(args: argparse.Namespace) -> int:
    s3_dir = Path(args.out_dir) / "stage3"
    fin_p = s3_dir / "stage3_finalists.tsv"
    if not fin_p.exists():
        return 0
    finalists = gb.read_tsv(fin_p)
    n_pdbs = w4._write_arm2_reglyco_pdbs_w4(finalists, s3_dir / "af3_a3g3f_s1_out", s3_dir / "reglyco_pdbs")
    LOG.info("stage3_prep_reglyco wrote %d arm2 PDBs", n_pdbs)
    return 0


def select_pucker_ok_seed_cifs(
    finalists: Sequence[Mapping[str, Any]],
    stage3_dir: Path,
) -> list[dict[str, Any]]:
    """Inspect seeds 1..3 for each finalist, pick first with `ring_pucker_ok==1` (fallback s1), stage for tmol."""
    tmol_in_a3 = stage3_dir / "tmol_in_a3g3f"
    tmol_in_b = stage3_dir / "tmol_in_bare"
    tmol_in_a3.mkdir(parents=True, exist_ok=True)
    tmol_in_b.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for r in finalists:
        did = str(r["design_id"])
        did_lo = did.lower()

        seed_records: list[tuple[int, tuple[Path, Path, Path], tuple[Path, Path, Path] | None, int]] = []
        for s_idx in (1, 2, 3):
            if s_idx == 1:
                a3_res = gb.resolve_af3_run_files(stage3_dir / "af3_a3g3f_s1_out", did, bare=False)
                b_res = gb.resolve_af3_run_files(stage3_dir / "af3_bare_s1_out", did, bare=True)
            else:
                a3_res = gb.resolve_af3_run_files(stage3_dir / f"af3_a3g3f_s{s_idx}_out", f"{did_lo}_s{s_idx}", bare=False)
                b_res = gb.resolve_af3_run_files(stage3_dir / f"af3_bare_s{s_idx}_out", f"{did_lo}_bare_s{s_idx}", bare=False)
            if a3_res is None:
                continue
            puck = 0
            try:
                atoms = w4._to_gb_atoms(w3.parse_mmcif_heavy_atoms(a3_res[2]))
                st = gb.check_glycan_stereochemistry(
                    atoms, asn_res_id=w8.ARM2_N624_POS, expected_n_sugars=w8.A3G3F_N_SUGARS
                )
                puck = int(w4.compute_glyco_ring_pucker_ok(st))
            except Exception as exc:
                LOG.warning("select_pucker_ok_seed_cifs stereo check failed for %s s%d: %s", did, s_idx, exc)
            seed_records.append((s_idx, a3_res, b_res, puck))

        if not seed_records:
            rows.append(
                {
                    "design_id": did,
                    "tmol_seed_used": "",
                    "best_seed_ring_pucker_ok": 0,
                    "selected_a3g3f_cif": "",
                    "selected_bare_cif": "",
                }
            )
            continue

        chosen = next((rec for rec in seed_records if rec[3] == 1), seed_records[0])
        s_used, a3_res, b_res, chosen_puck = chosen
        best_puck = int(any(rec[3] == 1 for rec in seed_records))

        _copy_af3_run_dir(a3_res, tmol_in_a3 / did_lo, did_lo)
        sel_b_cif = ""
        if b_res is not None:
            _copy_af3_run_dir(b_res, tmol_in_b / f"{did_lo}_bare", f"{did_lo}_bare")
            sel_b_cif = str(tmol_in_b / f"{did_lo}_bare" / f"{did_lo}_bare_model.cif")

        rows.append(
            {
                "design_id": did,
                "tmol_seed_used": int(s_used),
                "best_seed_ring_pucker_ok": best_puck,
                "chosen_seed_ring_pucker_ok": int(chosen_puck),
                "selected_a3g3f_cif": str(tmol_in_a3 / did_lo / f"{did_lo}_model.cif"),
                "selected_bare_cif": sel_b_cif,
            }
        )

    gb.write_tsv(stage3_dir / "tmol_seed_selection.tsv", rows)
    return rows


def cmd_stage3_prep_tmol(args: argparse.Namespace) -> int:
    s3_dir = Path(args.out_dir) / "stage3"
    fin_p = s3_dir / "stage3_finalists.tsv"
    if not fin_p.exists():
        return 0
    finalists = gb.read_tsv(fin_p)
    rows = select_pucker_ok_seed_cifs(finalists, s3_dir)
    LOG.info("stage3_prep_tmol staged %d finalists for tmol", len(rows))
    return 0


# ---------------- Stage 3 Report & GO/NO-GO Gates ----------------
def evaluate_wave9_go_nogo(row: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate Wave 9 strict `go_nogo_pass` AND `wave9_tier2_pass` on 3-seed metrics."""
    reasons: list[str] = []
    t2_reasons: list[str] = []

    seq = str(row.get("sequence") or "").strip().upper()
    if not seq or seq.count("C") != 0 or seq.count("P") != 0 or gb.SEQUON_LOOKAHEAD_RE.search(seq):
        reasons.append("seq_hygiene_fail")
        t2_reasons.append("seq_hygiene_fail")

    a3_mean = w4._as_float_opt(row.get("arm2_a3g3f_ipTM_mean"))
    if a3_mean is None or a3_mean < 0.60:
        reasons.append("arm2_a3g3f_ipTM_mean<0.60")
    if a3_mean is None or a3_mean < 0.55:
        t2_reasons.append("arm2_a3g3f_ipTM_mean<0.55")

    all_ctld0 = w4._as_int_opt(row.get("all_3seeds_ctld_zero"))
    if all_ctld0 != 1:
        reasons.append("all_3seeds_ctld_zero!=1")
        t2_reasons.append("all_3seeds_ctld_zero!=1")

    d_mean = w4._as_float_opt(row.get("delta_vs_bare_3seed_mean"))
    if d_mean is None or d_mean < 0.35:
        reasons.append("delta_vs_bare_3seed_mean<0.35")
    if d_mean is None or d_mean < 0.25:
        t2_reasons.append("delta_vs_bare_3seed_mean<0.25")

    ips_mean = w4._as_float_opt(row.get("glyco_ipSAE_total_3seed_mean"))
    if ips_mean is None or ips_mean < 0.25:
        reasons.append("glyco_ipSAE_total_3seed_mean<0.25")
    if ips_mean is None or ips_mean < 0.15:
        t2_reasons.append("glyco_ipSAE_total_3seed_mean<0.15")

    n523_mean = w4._as_float_opt(row.get("decoy_n523_iptm_mean"))
    if n523_mean is None or n523_mean > 0.30:
        reasons.append("decoy_n523_iptm_mean>0.30")
    if n523_mean is None or n523_mean > 0.35:
        t2_reasons.append("decoy_n523_iptm_mean>0.35")

    n767_val = w4._as_float_opt(row.get("decoy_n767_iptm"))
    if n767_val is None or n767_val > 0.30:
        reasons.append("decoy_n767_iptm>0.30")
    if n767_val is None or n767_val > 0.35:
        t2_reasons.append("decoy_n767_iptm>0.35")

    rg_pass = w4._as_int_opt(row.get("reglyco_pass"))
    if rg_pass != 1:
        reasons.append("reglyco_pass!=1")
        t2_reasons.append("reglyco_pass!=1")

    sc_val = w4._as_float_opt(row.get("sc_python"))
    if sc_val is None or sc_val < 0.65:
        reasons.append("sc_python<0.65")

    ht_pass = w4._as_int_opt(row.get("histag_pass"))
    if ht_pass != 1:
        reasons.append("histag_pass!=1")
        t2_reasons.append("histag_pass!=1")

    fe_ok = w4._as_int_opt(row.get("full_enzyme_clash_ok"))
    if fe_ok != 1:
        reasons.append("full_enzyme_clash_ok!=1")
        t2_reasons.append("full_enzyme_clash_ok!=1")

    best_puck = w4._as_int_opt(row.get("best_seed_ring_pucker_ok"))
    if best_puck != 1:
        reasons.append("best_seed_ring_pucker_ok!=1")

    return {
        "go_nogo_pass": int(len(reasons) == 0),
        "go_nogo_reasons": reasons,
        "wave9_tier2_pass": int(len(t2_reasons) == 0),
        "wave9_tier2_reasons": t2_reasons,
    }


def cmd_stage3_report(args: argparse.Namespace) -> int:
    """Aggregate Stage 1/2/3, 3-seed A3G3F/bare/N523 stats, pucker-aware tmol/SC, full-enzyme clash -> `wave9_master.tsv`."""
    out_dir = Path(args.out_dir)
    s1_dir = out_dir / "stage1"
    s2_dir = out_dir / "stage2"
    s3_dir = out_dir / "stage3"

    s1_rows = gb.read_tsv(s1_dir / "stage1_singles.tsv") if (s1_dir / "stage1_singles.tsv").exists() else []
    s2_rows = gb.read_tsv(s2_dir / "stage2_combos.tsv") if (s2_dir / "stage2_combos.tsv").exists() else []
    fin_rows = gb.read_tsv(s3_dir / "stage3_finalists.tsv") if (s3_dir / "stage3_finalists.tsv").exists() else []
    fin_ids = {str(r["design_id"]) for r in fin_rows if r.get("design_id")}
    fin_rank_map = {str(r["design_id"]): r.get("stage3_rank_score", "") for r in fin_rows if r.get("design_id")}

    arm2_seq: str | None = None
    arm2_fa_arg = str(getattr(args, "arm2_fasta", "") or "")
    run_arg = str(getattr(args, "run", "") or "")
    if arm2_fa_arg and Path(arm2_fa_arg).exists():
        arm2_seq = w8._read_fasta_seq(Path(arm2_fa_arg))
    elif run_arg and (Path(run_arg) / "targets" / "arm2_436_650.fasta").exists():
        arm2_seq = w8._read_fasta_seq(Path(run_arg) / "targets" / "arm2_436_650.fasta")

    fb_cif_raw = str(getattr(args, "full_bare_cif", "") or w8.DEFAULT_FULL_BARE_CIF)
    fb_cif_p = Path(fb_cif_raw) if fb_cif_raw else None
    fb_atoms: list[dict[str, Any]] | None = (
        w3.parse_mmcif_heavy_atoms(fb_cif_p) if (fb_cif_p is not None and fb_cif_p.exists()) else None
    )

    a3_s1_dir = s3_dir / "af3_a3g3f_s1_out"
    a3_s2_dir = s3_dir / "af3_a3g3f_s2_out"
    a3_s3_dir = s3_dir / "af3_a3g3f_s3_out"
    b_s1_dir = s3_dir / "af3_bare_s1_out"
    b_s2_dir = s3_dir / "af3_bare_s2_out"
    b_s3_dir = s3_dir / "af3_bare_s3_out"
    n5_s1_dir = s3_dir / "af3_n523_s1_out"
    n5_s2_dir = s3_dir / "af3_n523_s2_out"
    n5_s3_dir = s3_dir / "af3_n523_s3_out"
    a1g0f_dir = s3_dir / "af3_a1g0f_out"
    a3g0f_dir = s3_dir / "af3_a3g0f_out"
    a4g2f_dir = s3_dir / "af3_a4g2f_out"
    n767_dir = s3_dir / "af3_n767_out"
    mono_dir = s3_dir / "af3_mono_out"
    ht_dir = s3_dir / "af3_histag_out"
    rel_dir = s3_dir / "tmol_relaxed"
    rel_map = (
        {r["design_id"]: r for r in gb.read_tsv(s3_dir / "tmol_scored.tsv")}
        if (s3_dir / "tmol_scored.tsv").exists()
        else {}
    )
    tmol_seed_map = (
        {r["design_id"]: r for r in gb.read_tsv(s3_dir / "tmol_seed_selection.tsv")}
        if (s3_dir / "tmol_seed_selection.tsv").exists()
        else {}
    )
    rg_map = w5.parse_reglyco_summary(s3_dir / "reglyco_out" / "scores.tsv")

    # Merge Stage 1 + Stage 2 rows (dedup by sequence, preserving finalist rows)
    merged_by_seq: dict[str, dict[str, Any]] = {}
    for base in s1_rows + s2_rows:
        seq = str(base.get("sequence") or "").strip().upper()
        if not seq:
            continue
        if seq not in merged_by_seq or str(base.get("design_id")) in fin_ids:
            merged_by_seq[seq] = dict(base)

    master: list[dict[str, Any]] = []
    for row in merged_by_seq.values():
        did = str(row["design_id"])
        did_lo = did.lower()
        seq = str(row["sequence"]).strip().upper()
        if seq.count("C") != 0 or seq.count("P") != 0 or gb.SEQUON_LOOKAHEAD_RE.search(seq):
            raise ValueError(f"wave9_master sequence hygiene violation on {did}: {seq}")

        is_fin = int(did in fin_ids)
        row["is_finalist"] = is_fin
        if did in fin_rank_map:
            row["stage3_rank_score"] = fin_rank_map[did]

        ds_p = (s3_dir / "s4_design_pdbs" / f"{did}.pdb") if (s3_dir / "s4_design_pdbs" / f"{did}.pdb").exists() else None
        if is_fin and a3_s1_dir.exists():
            res_s1 = gb.resolve_af3_run_files(a3_s1_dir, did, bare=False)
            if res_s1 is not None:
                sc_s1 = w5.score_arm2_a3g3f_complex(
                    res_s1[0], res_s1[1], res_s1[2], design_s4_pdb=ds_p, bare=False, glycoform="A3G3F"
                )
                row.update(sc_s1)
                row["holo_struct"] = str(res_s1[2])

        # 1) 3-seed arm2+A3G3F, arm2+bare, and N523+A3G3F stats
        a3_seeds: list[float] = []
        ips_seeds: list[float] = []
        ctld_seeds: list[int] = []
        s1_ip = w4._as_float_opt(row.get("arm2_a3g3f_ipTM_s1") or row.get("arm2_a3g3f_ipTM"))
        s1_ips = w4._as_float_opt(row.get("glyco_ipSAE_total_s1") or row.get("glyco_ipSAE_total"))
        s1_ctld = w4._as_int_opt(row.get("arm2_ctld_contacts_s1") or row.get("arm2_ctld_contacts"))
        if s1_ip is not None:
            row["arm2_a3g3f_ipTM_s1"] = f"{s1_ip:.4f}"
            a3_seeds.append(s1_ip)
        if s1_ips is not None:
            row["glyco_ipSAE_total_s1"] = f"{s1_ips:.4f}"
            ips_seeds.append(s1_ips)
        if s1_ctld is not None:
            row["arm2_ctld_contacts_s1"] = int(s1_ctld)
            ctld_seeds.append(int(s1_ctld))

        for s_tag, s_dir in (("s2", a3_s2_dir), ("s3", a3_s3_dir)):
            res_sx = gb.resolve_af3_run_files(s_dir, f"{did_lo}_{s_tag}", bare=False) if (is_fin and s_dir.exists()) else None
            if res_sx is not None:
                sc_sx = w5.score_arm2_a3g3f_complex(
                    res_sx[0], res_sx[1], res_sx[2], design_s4_pdb=ds_p, bare=False, glycoform="A3G3F"
                )
                ip_sx = float(sc_sx["arm2_a3g3f_ipTM"])
                ips_sx = float(sc_sx["glyco_ipSAE_total"])
                ctld_sx = int(sc_sx["arm2_ctld_contacts"])
                row[f"arm2_a3g3f_ipTM_{s_tag}"] = f"{ip_sx:.4f}"
                row[f"glyco_ipSAE_total_{s_tag}"] = f"{ips_sx:.4f}"
                row[f"arm2_ctld_contacts_{s_tag}"] = ctld_sx
                a3_seeds.append(ip_sx)
                ips_seeds.append(ips_sx)
                ctld_seeds.append(ctld_sx)
            else:
                row[f"arm2_a3g3f_ipTM_{s_tag}"] = ""
                row[f"glyco_ipSAE_total_{s_tag}"] = ""
                row[f"arm2_ctld_contacts_{s_tag}"] = ""

        bare_seeds: list[float] = []
        b1_ip = w4._as_float_opt(row.get("arm2_bare_ipTM_s1") or row.get("arm2_bare_ipTM"))
        if b1_ip is not None:
            row["arm2_bare_ipTM_s1"] = f"{b1_ip:.4f}"
            bare_seeds.append(b1_ip)
        for s_tag, s_dir in (("s2", b_s2_dir), ("s3", b_s3_dir)):
            res_bx = gb.resolve_af3_run_files(s_dir, f"{did_lo}_bare_{s_tag}", bare=False) if (is_fin and s_dir.exists()) else None
            if res_bx is not None:
                sc_bx = w5.score_arm2_a3g3f_complex(res_bx[0], res_bx[1], res_bx[2], bare=True)
                ip_bx = float(sc_bx["arm2_bare_ipTM"])
                row[f"arm2_bare_ipTM_{s_tag}"] = f"{ip_bx:.4f}"
                bare_seeds.append(ip_bx)
            else:
                row[f"arm2_bare_ipTM_{s_tag}"] = ""

        n523_seeds: list[float] = []
        n5_1 = w4._as_float_opt(row.get("decoy_n523_iptm_s1") or row.get("decoy_n523_iptm"))
        if n5_1 is None and is_fin and n5_s1_dir.exists():
            r_n51 = gb.resolve_af3_run_files(n5_s1_dir, f"{did_lo}_decoy_n523", bare=False)
            if r_n51 is not None:
                n5_1 = float(gb.extract_af3_chain_iptms(json.loads(r_n51[0].read_text(encoding="utf-8")), bare=False)["glyco_ipTM"])
        if n5_1 is not None:
            row["decoy_n523_iptm_s1"] = f"{n5_1:.4f}"
            n523_seeds.append(n5_1)
        else:
            row["decoy_n523_iptm_s1"] = ""

        for s_tag, s_dir in (("s2", n5_s2_dir), ("s3", n5_s3_dir)):
            res_n5 = gb.resolve_af3_run_files(s_dir, f"{did_lo}_decoy_n523_{s_tag}", bare=False) if (is_fin and s_dir.exists()) else None
            if res_n5 is not None:
                dv = float(gb.extract_af3_chain_iptms(json.loads(res_n5[0].read_text(encoding="utf-8")), bare=False)["glyco_ipTM"])
                row[f"decoy_n523_iptm_{s_tag}"] = f"{dv:.4f}"
                n523_seeds.append(dv)
            else:
                row[f"decoy_n523_iptm_{s_tag}"] = ""

        if a3_seeds:
            a3_mean = float(np.mean(a3_seeds))
            row["arm2_a3g3f_ipTM_mean"] = f"{a3_mean:.4f}"
            row["arm2_a3g3f_ipTM_std"] = f"{float(np.std(a3_seeds)):.4f}"
        else:
            a3_mean = None
            row["arm2_a3g3f_ipTM_mean"] = ""
            row["arm2_a3g3f_ipTM_std"] = ""

        if bare_seeds:
            b_mean = float(np.mean(bare_seeds))
            row["arm2_bare_ipTM_mean"] = f"{b_mean:.4f}"
        else:
            b_mean = None
            row["arm2_bare_ipTM_mean"] = ""

        row["delta_vs_bare_3seed_mean"] = f"{(a3_mean - b_mean):.4f}" if (a3_mean is not None and b_mean is not None) else ""
        row["glyco_ipSAE_total_3seed_mean"] = f"{float(np.mean(ips_seeds)):.4f}" if ips_seeds else ""
        if ctld_seeds:
            row["arm2_ctld_3seed_max"] = int(max(ctld_seeds))
            row["all_3seeds_ctld_zero"] = int(len(ctld_seeds) == 3 and max(ctld_seeds) == 0)
        else:
            row["arm2_ctld_3seed_max"] = ""
            row["all_3seeds_ctld_zero"] = 0

        if n523_seeds:
            row["decoy_n523_iptm_mean"] = f"{float(np.mean(n523_seeds)):.4f}"
            row["decoy_n523_iptm_std"] = f"{float(np.std(n523_seeds)):.4f}"
            row["decoy_n523_iptm_max"] = f"{float(np.max(n523_seeds)):.4f}"
        else:
            row["decoy_n523_iptm_mean"] = ""
            row["decoy_n523_iptm_std"] = ""
            row["decoy_n523_iptm_max"] = ""

        a3_ip = w4._as_float_opt(row.get("arm2_a3g3f_ipTM"))

        # 2) Breadth glycoforms: A1G0F, A3G0F, A4G2F
        for gf, gf_dir, ip_col, d_col in (
            ("A1G0F", a1g0f_dir, "arm2_a1g0f_ipTM", "delta_vs_a1g0f"),
            ("A3G0F", a3g0f_dir, "arm2_a3g0f_ipTM", "delta_vs_a3g0f"),
            ("A4G2F", a4g2f_dir, "arm2_a4g2f_ipTM", "delta_vs_a4g2f"),
        ):
            res_gf = gb.resolve_af3_run_files(gf_dir, f"{did_lo}_{gf.lower()}", bare=False) if (is_fin and gf_dir.exists()) else None
            if res_gf is not None:
                sc_gf = w5.score_arm2_a3g3f_complex(res_gf[0], res_gf[1], res_gf[2], bare=False, glycoform=gf)
                ip_gf = float(sc_gf.get(ip_col, sc_gf.get("arm2_glyco_ipTM", 0.0)))
                row[ip_col] = f"{ip_gf:.4f}"
                row[d_col] = f"{(a3_ip - ip_gf):.4f}" if a3_ip is not None else ""
            else:
                row[ip_col] = ""
                row[d_col] = ""

        # 3) N767 + A3G3F off-target decoy
        res_n767 = gb.resolve_af3_run_files(n767_dir, f"{did_lo}_decoy_n767", bare=False) if (is_fin and n767_dir.exists()) else None
        if res_n767 is not None:
            ds_767 = json.loads(res_n767[0].read_text(encoding="utf-8"))
            row["decoy_n767_iptm"] = f"{float(gb.extract_af3_chain_iptms(ds_767, bare=False)['glyco_ipTM']):.4f}"
        else:
            row["decoy_n767_iptm"] = ""

        # 4) Monomer AF3
        row["mono_plddt"] = ""
        row["mono_rmsd"] = ""
        m_res = gb.resolve_af3_run_files(mono_dir, f"{did_lo}_mono", bare=False) if (is_fin and mono_dir.exists()) else None
        if m_res is not None:
            mc = json.loads(m_res[1].read_text(encoding="utf-8"))
            pl = [float(x) for x in (mc.get("atom_plddts") or [])]
            if pl:
                mean_pl = sum(pl) / len(pl)
                row["mono_plddt"] = f"{(mean_pl * 100.0 if mean_pl <= 1.0 else mean_pl):.2f}"
            h_res = gb.resolve_af3_run_files(a3_s1_dir, did, bare=False) if a3_s1_dir.exists() else None
            if h_res is not None:
                m_atoms = w3.parse_mmcif_heavy_atoms(m_res[2])
                h_atoms = w3.parse_mmcif_heavy_atoms(h_res[2])
                m_ca = np.array(
                    [a["xyz"] for a in sorted([x for x in m_atoms if x["chain"] == "A" and x["atom"] == "CA"], key=lambda x: x["resnum"])],
                    dtype=np.float64,
                )
                h_ca = np.array(
                    [a["xyz"] for a in sorted([x for x in h_atoms if x["chain"] == "B" and x["atom"] == "CA"], key=lambda x: x["resnum"])],
                    dtype=np.float64,
                )
                if len(m_ca) >= 3 and len(m_ca) == len(h_ca):
                    _, _, m_rmsd = w3.kabsch_align(m_ca, h_ca)
                    row["mono_rmsd"] = f"{m_rmsd:.3f}"

        # 5) His6 (N_his, C_his on arm2 + A3G3F)
        row["histag_n_iptm"] = ""
        row["histag_c_iptm"] = ""
        ht_vars = mc2.build_histag_variants(seq)
        ht_seq_ok = int(any(v["seq_ok"] for v in ht_vars.values()))
        row["histag_seq_ok"] = ht_seq_ok
        row["histag_pass"] = ""
        if is_fin and ht_dir.exists():
            ht_vals: list[float] = []
            for ttag, col_k in (("n_his", "histag_n_iptm"), ("c_his", "histag_c_iptm")):
                h_res = gb.resolve_af3_run_files(ht_dir, f"{did_lo}_{ttag}", bare=False)
                if h_res is not None:
                    hv = float(gb.extract_af3_chain_iptms(json.loads(h_res[0].read_text(encoding="utf-8")), bare=False)["glyco_ipTM"])
                    row[col_k] = f"{hv:.4f}"
                    ht_vals.append(hv)
            if ht_vals:
                row["histag_pass"] = int(max(ht_vals) >= 0.45 and bool(ht_seq_ok))

        # 6) CPU ReGlyco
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
                row.setdefault(k, "")

        # 7) Pucker-aware GPU tmol + Python SC with unrelaxed AF3 fallback
        t_sel = tmol_seed_map.get(did, {})
        row["tmol_seed_used"] = t_sel.get("tmol_seed_used", "")
        if t_sel.get("best_seed_ring_pucker_ok") not in ("", None):
            row["best_seed_ring_pucker_ok"] = int(t_sel["best_seed_ring_pucker_ok"])
        else:
            # Compute across s1..s3 directly if tmol_seed_selection.tsv wasn't staged
            puck_any = 0
            for s_idx in (1, 2, 3):
                if s_idx == 1:
                    r_p = gb.resolve_af3_run_files(a3_s1_dir, did, bare=False) if a3_s1_dir.exists() else None
                    c_p = r_p[2] if r_p is not None else (Path(str(row["holo_struct"])) if row.get("holo_struct") else None)
                else:
                    s_d = s3_dir / f"af3_a3g3f_s{s_idx}_out"
                    r_p = gb.resolve_af3_run_files(s_d, f"{did_lo}_s{s_idx}", bare=False) if (is_fin and s_d.exists()) else None
                    c_p = r_p[2] if r_p is not None else None
                if c_p is not None and c_p.exists():
                    try:
                        st_s = gb.check_glycan_stereochemistry(
                            w4._to_gb_atoms(w3.parse_mmcif_heavy_atoms(c_p)),
                            asn_res_id=w8.ARM2_N624_POS,
                            expected_n_sugars=w8.A3G3F_N_SUGARS,
                        )
                        if w4.compute_glyco_ring_pucker_ok(st_s) == 1:
                            puck_any = 1
                            break
                    except Exception:
                        pass
            row["best_seed_ring_pucker_ok"] = puck_any

        rel = rel_map.get(did, {})
        for col in (
            "sc_python", "tmol_E_int_glyco", "tmol_E_int_bare", "delta_e_tmol",
            "biotite_dSASA", "tmol_E_per_dSASA_x100", "post_relax_stereo_ok",
        ):
            row[col] = rel.get(col, "")
        row["sc_source"] = ""
        row["post_relax_ring_pucker_ok"] = ""
        row["post_relax_stereo_reasons"] = ""

        rel_cif = rel_dir / f"{did}_glyco_relaxed.cif"
        sel_cif_str = str(t_sel.get("selected_a3g3f_cif") or "")
        holo_cif_p = Path(sel_cif_str) if (sel_cif_str and Path(sel_cif_str).exists()) else (
            Path(str(row["holo_struct"])) if row.get("holo_struct") else None
        )
        if rel_cif.exists():
            if w4._as_float_opt(row.get("sc_python")) is not None:
                row["sc_source"] = "tmol_relaxed"
            else:
                sc_rel = w8.compute_structure_sc_python(rel_cif)
                if sc_rel is not None:
                    row["sc_python"] = f"{sc_rel:.4f}"
                    row["sc_source"] = "tmol_relaxed"
            try:
                rel_atoms = w4._to_gb_atoms(w3.parse_mmcif_heavy_atoms(rel_cif))
                st_rel = gb.check_glycan_stereochemistry(
                    rel_atoms, asn_res_id=w8.ARM2_N624_POS, expected_n_sugars=w8.A3G3F_N_SUGARS
                )
                row["post_relax_ring_pucker_ok"] = w4.compute_glyco_ring_pucker_ok(st_rel)
                row["post_relax_stereo_ok"] = int(st_rel["glyco_stereo_ok"])
                row["post_relax_stereo_reasons"] = w8._stereo_failure_reasons(st_rel)
                row["glyco_ring_pucker_ok"] = row["post_relax_ring_pucker_ok"]
                row["glyco_stereo_ok"] = row["post_relax_stereo_ok"]
            except Exception as exc:
                LOG.warning("stage3_report post-relax stereo audit failed for %s: %s", did, exc)
                row["post_relax_stereo_reasons"] = f"audit_error:{exc}"
        elif holo_cif_p is not None and holo_cif_p.exists():
            if is_fin or w4._as_float_opt(row.get("sc_python")) is None:
                sc_unrel = w8.compute_structure_sc_python(holo_cif_p)
                if sc_unrel is not None:
                    row["sc_python"] = f"{sc_unrel:.4f}"
                    row["sc_source"] = "af3_unrelaxed"
                else:
                    row["sc_python"] = ""
            try:
                h_atoms = w4._to_gb_atoms(w3.parse_mmcif_heavy_atoms(holo_cif_p))
                st_unrel = gb.check_glycan_stereochemistry(
                    h_atoms, asn_res_id=w8.ARM2_N624_POS, expected_n_sugars=w8.A3G3F_N_SUGARS
                )
                row["post_relax_stereo_reasons"] = w8._stereo_failure_reasons(st_unrel)
            except Exception:
                pass

        # 8) Dynamic full-enzyme steric clash audit
        row["full_enzyme_hv25"] = ""
        row["full_enzyme_ca38"] = ""
        row["full_enzyme_clash_ok"] = ""
        row["full_enzyme_s4_start_res"] = ""
        if fb_atoms is not None and fb_cif_p is not None and holo_cif_p is not None and holo_cif_p.exists():
            try:
                fe = w8.compute_full_enzyme_clash(
                    holo_cif_p,
                    fb_cif_p,
                    arm2_seq=arm2_seq,
                    full_bare_atoms=fb_atoms,
                )
                row["full_enzyme_hv25"] = fe["full_enzyme_hv25"]
                row["full_enzyme_ca38"] = fe["full_enzyme_ca38"]
                row["full_enzyme_clash_ok"] = fe["full_enzyme_clash_ok"]
                row["full_enzyme_s4_start_res"] = fe["full_enzyme_s4_start_res"]
            except Exception as exc:
                LOG.warning("full_enzyme_clash failed for %s: %s", did, exc)

        # 9) Strict Wave 9 GO/NO-GO & Tier-2 evaluation
        ev = evaluate_wave9_go_nogo(row)
        row["go_nogo_pass"] = ev["go_nogo_pass"]
        row["go_nogo_reasons"] = ";".join(ev["go_nogo_reasons"]) if ev["go_nogo_reasons"] else "PASS"
        row["wave9_tier2_pass"] = ev["wave9_tier2_pass"]
        row["wave9_tier2_reasons"] = ";".join(ev["wave9_tier2_reasons"]) if ev["wave9_tier2_reasons"] else "PASS"
        master.append(row)

    master.sort(
        key=lambda x: (
            int(x.get("go_nogo_pass") or 0),
            int(x.get("wave9_tier2_pass") or 0),
            int(x.get("is_finalist") or 0),
            -(w4._as_float_opt(x.get("decoy_n523_iptm_mean")) if w4._as_float_opt(x.get("decoy_n523_iptm_mean")) is not None else 9.0),
            w4._as_float_opt(x.get("arm2_a3g3f_ipTM_mean")) or 0.0,
        ),
        reverse=True,
    )

    preferred_cols = [
        "design_id", "parent_id", "stage_origin", "is_control", "is_finalist",
        "stage3_rank_score", "n_mutations", "mut_pos", "mutations", "binder_len",
        "iptm", "ipsae", "plddt",
        "arm2_a3g3f_ipTM", "arm2_a3g3f_ipTM_s1", "arm2_a3g3f_ipTM_s2", "arm2_a3g3f_ipTM_s3",
        "arm2_a3g3f_ipTM_mean", "arm2_a3g3f_ipTM_std",
        "arm2_bare_ipTM", "arm2_bare_ipTM_s1", "arm2_bare_ipTM_s2", "arm2_bare_ipTM_s3",
        "arm2_bare_ipTM_mean", "delta_vs_bare", "delta_vs_bare_3seed_mean",
        "glyco_ipSAE_total", "glyco_ipSAE_total_s1", "glyco_ipSAE_total_s2", "glyco_ipSAE_total_s3",
        "glyco_ipSAE_total_3seed_mean",
        "arm2_ctld_contacts", "arm2_ctld_contacts_s1", "arm2_ctld_contacts_s2", "arm2_ctld_contacts_s3",
        "arm2_ctld_3seed_max", "all_3seeds_ctld_zero",
        "decoy_n523_iptm", "decoy_n523_iptm_s1", "decoy_n523_iptm_s2", "decoy_n523_iptm_s3",
        "decoy_n523_iptm_mean", "decoy_n523_iptm_std", "decoy_n523_iptm_max",
        "decoy_n767_iptm",
        "arm2_a1g0f_ipTM", "delta_vs_a1g0f", "arm2_a3g0f_ipTM", "delta_vs_a3g0f",
        "arm2_a4g2f_ipTM", "delta_vs_a4g2f",
        "mono_plddt", "mono_rmsd", "histag_n_iptm", "histag_c_iptm", "histag_seq_ok", "histag_pass",
        "reglyco_n_glycans", "reglyco_max_block", "reglyco_min_block",
        "reglyco_max_frac17", "reglyco_median_mind", "reglyco_pass", "reglyco_profile",
        "tmol_seed_used", "best_seed_ring_pucker_ok",
        "sc_python", "sc_source", "tmol_E_int_glyco", "tmol_E_int_bare", "delta_e_tmol",
        "biotite_dSASA", "tmol_E_per_dSASA_x100",
        "glyco_stereo_ok", "glyco_ring_pucker_ok",
        "post_relax_stereo_ok", "post_relax_ring_pucker_ok", "post_relax_stereo_reasons",
        "full_enzyme_hv25", "full_enzyme_ca38", "full_enzyme_clash_ok", "full_enzyme_s4_start_res",
        "cys_cnt", "pro_cnt", "sequon_cnt", "max_hydropatch",
        "go_nogo_pass", "go_nogo_reasons", "wave9_tier2_pass", "wave9_tier2_reasons", "sequence",
    ]
    extra = [k for r in master for k in r if k not in preferred_cols]
    all_cols = list(dict.fromkeys(preferred_cols + extra))
    master_tsv = out_dir / "wave9_master.tsv"
    gb.write_tsv(master_tsv, master, all_cols)

    grp_rows: list[dict[str, Any]] = []
    for pid, _ in WAVE9_PARENTS:
        for origin in ("stage1_control", "stage1_single", "stage2_combo"):
            sub = [r for r in master if r.get("parent_id") == pid and r.get("stage_origin") == origin]
            if not sub:
                continue
            a3_v = [v for v in (w4._as_float_opt(r.get("arm2_a3g3f_ipTM_mean")) for r in sub) if v is not None]
            n5_v = [v for v in (w4._as_float_opt(r.get("decoy_n523_iptm_mean")) for r in sub) if v is not None]
            db_v = [v for v in (w4._as_float_opt(r.get("delta_vs_bare_3seed_mean")) for r in sub) if v is not None]
            grp_rows.append(
                {
                    "parent_id": pid,
                    "stage_origin": origin,
                    "n_designs": len(sub),
                    "n_finalists": sum(int(r.get("is_finalist") or 0) for r in sub),
                    "n_go_nogo_pass": sum(int(r.get("go_nogo_pass") or 0) for r in sub),
                    "n_tier2_pass": sum(int(r.get("wave9_tier2_pass") or 0) for r in sub),
                    "mean_arm2_a3g3f_ipTM": round(sum(a3_v) / len(a3_v), 4) if a3_v else "",
                    "mean_decoy_n523_iptm": round(sum(n5_v) / len(n5_v), 4) if n5_v else "",
                    "mean_delta_vs_bare": round(sum(db_v) / len(db_v), 4) if db_v else "",
                }
            )
    gb.write_tsv(
        out_dir / "stage_summary.tsv",
        grp_rows,
        [
            "parent_id", "stage_origin", "n_designs", "n_finalists",
            "n_go_nogo_pass", "n_tier2_pass", "mean_arm2_a3g3f_ipTM",
            "mean_decoy_n523_iptm", "mean_delta_vs_bare",
        ]
        if not grp_rows
        else None,
    )

    n_pass = sum(int(r.get("go_nogo_pass") or 0) for r in master)
    n_t2 = sum(int(r.get("wave9_tier2_pass") or 0) for r in master)
    summary_payload = {
        "status": "COMPLETE",
        "go_nogo_decision": "GO" if n_pass >= 1 else "NO-GO",
        "tier2_decision": "TIER2_PASS" if n_t2 >= 1 else "NO-GO",
        "n_master_designs": len(master),
        "n_stage1_rows": len(s1_rows),
        "n_stage2_combos": len(s2_rows),
        "n_finalists": len(fin_ids),
        "n_go_nogo_pass": n_pass,
        "n_tier2_pass": n_t2,
        "groups": grp_rows,
        "master_tsv": str(master_tsv),
    }
    w8._write_json(out_dir / "wave9_summary.json", summary_payload)
    LOG.info(
        "stage3_report wrote %d rows to %s (finalists=%d, go_nogo_pass=%d, tier2_pass=%d, decision=%s)",
        len(master), master_tsv, len(fin_ids), n_pass, n_t2, summary_payload["go_nogo_decision"],
    )
    return 0


# ---------------- CLI ----------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_s1 = sub.add_parser("stage1_single_scan")
    p_s1.add_argument("--run", required=True)
    p_s1.add_argument("--out-dir", required=True)
    p_s1.add_argument("--wave7-master", default=w8.DEFAULT_WAVE7_MASTER)
    p_s1.add_argument("--arm2-fasta", default="")
    p_s1.add_argument("--n523-fasta", default="")
    p_s1.add_argument("--msa-json", default=w8.DEFAULT_MSA_JSON)
    p_s1.add_argument("--max-bare-noncontrol", type=int, default=28)
    p_s1.add_argument("--jax-cache-dir", default=w8.DEFAULT_JAX_CACHE)
    p_s1.set_defaults(func=cmd_stage1_single_scan)

    p_s2 = sub.add_parser("stage2_combo_scan")
    p_s2.add_argument("--run", required=True)
    p_s2.add_argument("--out-dir", required=True)
    p_s2.add_argument("--arm2-fasta", default="")
    p_s2.add_argument("--n523-fasta", default="")
    p_s2.add_argument("--msa-json", default=w8.DEFAULT_MSA_JSON)
    p_s2.add_argument("--jax-cache-dir", default=w8.DEFAULT_JAX_CACHE)
    p_s2.set_defaults(func=cmd_stage2_combo_scan)

    p_s3p = sub.add_parser("stage3_finalists_prep")
    p_s3p.add_argument("--run", required=True)
    p_s3p.add_argument("--out-dir", required=True)
    p_s3p.add_argument("--arm2-fasta", default="")
    p_s3p.add_argument("--n523-fasta", default="")
    p_s3p.add_argument("--n767-fasta", default="")
    p_s3p.add_argument("--msa-json", default=w8.DEFAULT_MSA_JSON)
    p_s3p.add_argument("--max-finalists", type=int, default=8)
    p_s3p.set_defaults(func=cmd_stage3_finalists_prep)

    p_s3a = sub.add_parser("stage3_af3")
    p_s3a.add_argument("--out-dir", required=True)
    p_s3a.add_argument("--jax-cache-dir", default=w8.DEFAULT_JAX_CACHE)
    p_s3a.set_defaults(func=cmd_stage3_af3)

    p_s3rg = sub.add_parser("stage3_prep_reglyco")
    p_s3rg.add_argument("--out-dir", required=True)
    p_s3rg.set_defaults(func=cmd_stage3_prep_reglyco)

    p_s3tm = sub.add_parser("stage3_prep_tmol")
    p_s3tm.add_argument("--out-dir", required=True)
    p_s3tm.set_defaults(func=cmd_stage3_prep_tmol)

    p_s3r = sub.add_parser("stage3_report")
    p_s3r.add_argument("--out-dir", required=True)
    p_s3r.add_argument("--run", default="")
    p_s3r.add_argument("--arm2-fasta", default="")
    p_s3r.add_argument("--full-bare-cif", default=w8.DEFAULT_FULL_BARE_CIF)
    p_s3r.set_defaults(func=cmd_stage3_report)

    for sp in (p_s1, p_s2, p_s3p, p_s3a, p_s3rg, p_s3tm, p_s3r):
        sp.add_argument("--seed", type=int, default=argparse.SUPPRESS)

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)sZ [%(name)s] %(message)s",
    )
    logging.Formatter.converter = time.gmtime
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
