#!/usr/bin/env python3
"""Wave 11 Phase 2 Pilot Driver & Pre-Launch CPU Dry-Check (Seed #1 on native Sushi4 + N624 A3G3F).

Usage:
  # CPU pre-launch dry-check (zero GPU):
  python3 glyco_binders/scripts/run_wave11_phase2_pilot.py --dry-check \\
      [--local-target-fasta glyco_binders/inputs/sushi4_549_632_mature.fasta] \\
      [--local-full-bare colab/inputs/full_bare_model.cif]

  # Full 120-step AF3H pilot on work GPU (only after Argon Gate B ACCEPTED):
  python3 glyco_binders/scripts/run_wave11_phase2_pilot.py --run
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
HALL_ROOT = REPO_ROOT / "scripts" / "hallucination"
if str(HALL_ROOT) not in sys.path:
    sys.path.insert(0, str(HALL_ROOT))

from af3_hall import mcmc, predictor, proposals, structure  # noqa: E402
from af3_hall.config import AA3_TO_1, build_states_from_config, load_config, resolve_target_seq  # noqa: E402

DEFAULT_CONFIG = REPO_ROOT / "glyco_binders/configs/wave11_phase2_pilot.yaml"
DEFAULT_SEED_MANIFEST = REPO_ROOT / "glyco_binders/results/wave11_phase2_seeds/selected_top4_and_controls.tsv"
DEFAULT_LOCAL_FASTA = REPO_ROOT / "glyco_binders/inputs/sushi4_549_632_mature.fasta"
DEFAULT_LOCAL_FULL_BARE = REPO_ROOT / "colab/inputs/full_bare_model.cif"

EXPECTED_A3G3F_CHAINS: dict[str, str] = {
    "C": "NAG", "D": "NAG", "E": "FUC", "F": "BMA",
    "G": "MAN", "H": "MAN", "I": "NAG", "J": "NAG",
    "K": "NAG", "L": "GAL", "M": "GAL", "N": "GAL",
}


def run_dry_check(
    config_path: Path,
    *,
    seed_manifest: Path = DEFAULT_SEED_MANIFEST,
    local_target_fasta: Path | None = None,
    local_full_bare: Path | None = None,
) -> dict[str, Any]:
    """Run strict zero-GPU pre-launch verification of config, sequence hygiene, Sushi4 alignment, and AF3 JSON."""
    cfg = load_config(config_path)

    # 1) Verify winning seed passes 0 Cys / 0 Pro / 0 N-X-S/T sequon & matches manifest or rescued candidates
    binder_seq = str(cfg.get("binder_seq") or "").strip().upper()
    proposals.validate_binder_seq(binder_seq, "pilot seed", exclude_aa="CP", forbid_sequon=True)
    if not (110 <= len(binder_seq) <= 140):
        raise ValueError(f"Seed length {len(binder_seq)} outside 110..140 aa")
    known_seeds: dict[str, str] = {}
    if seed_manifest.exists():
        with seed_manifest.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                known_seeds[str(r["design_id"]).strip()] = str(r["sequence"]).strip().upper()
    rescued_json = REPO_ROOT / "glyco_binders/results/wave11_phase2_pilot_v1_halted/rescued_candidates.json"
    if rescued_json.exists():
        for c in json.loads(rescued_json.read_text(encoding="utf-8")).get("candidates", []):
            known_seeds[str(c["design_id"]).strip()] = str(c["sequence"]).strip().upper()
    sb_id = str(cfg.get("source_backbone") or "").strip()
    if known_seeds and sb_id in known_seeds and known_seeds[sb_id] != binder_seq:
        raise ValueError(f"Config binder_seq does not match manifest/rescued sequence for {sb_id}")

    # 2) Resolve target Sushi4 sequence & verify 100% residue-for-residue match with full_bare_model.cif
    cfg_check = dict(cfg)
    if local_target_fasta is not None:
        cfg_check["target_fasta"] = str(local_target_fasta)
    elif not Path(str(cfg_check["target_fasta"])).exists() and DEFAULT_LOCAL_FASTA.exists():
        cfg_check["target_fasta"] = str(DEFAULT_LOCAL_FASTA)

    fb_cif_path = (
        local_full_bare
        if local_full_bare is not None
        else (
            Path(str(cfg["full_bare_steric_cif"]))
            if Path(str(cfg["full_bare_steric_cif"])).exists()
            else DEFAULT_LOCAL_FULL_BARE
        )
    )
    if not fb_cif_path.exists():
        raise FileNotFoundError(f"full_bare_model.cif not found at {fb_cif_path}")

    s4_seq = resolve_target_seq(cfg_check)
    if not s4_seq:
        raise ValueError("Failed to resolve target_seq / target_fasta")
    s4_lo, s4_hi = [int(x) for x in cfg["full_bare_s4_range"]]
    n_pos = int(cfg["target_n624_1based"])

    fb_cx = structure.load_structure(fb_cif_path, target_chain="A", binder_chain="A")
    fb_seq = "".join(AA3_TO_1[r] for r in fb_cx.target.resnames)
    fb_slice = fb_seq[s4_lo - 1 : s4_hi]
    if s4_seq != fb_slice:
        raise ValueError(
            f"Sushi4 target sequence mismatch vs full_bare[{s4_lo}..{s4_hi}]: "
            f"len {len(s4_seq)} vs {len(fb_slice)}"
        )
    mature_n_pos = s4_lo + n_pos - 1
    if mature_n_pos != 599 or s4_seq[n_pos - 1 : n_pos + 2] != "NGT" or fb_seq[598:601] != "NGT":
        raise ValueError(
            f"N624 mapping error: s4_lo={s4_lo}, n_pos={n_pos} -> mature={mature_n_pos}, "
            f"triplet={s4_seq[n_pos - 1 : n_pos + 2]!r}"
        )

    # 3) Verify FullBareStericMap Kabsch alignment RMSD == 0.0000 A and < 5 ms latency
    smap = structure.load_full_bare_steric_map(
        fb_cif_path,
        s4_range=(s4_lo, s4_hi),
        exclude_ranges=cfg["full_bare_exclude_ranges"],
    )
    if smap.s4_ca.shape != (len(s4_seq), 3):
        raise ValueError(f"smap.s4_ca shape {smap.s4_ca.shape} != ({len(s4_seq)}, 3)")

    # Build exact Sushi4 CA chain + dummy solvent binder and measure Kabsch RMSD + query latency
    rot, mc, tc = structure.kabsch_align(smap.s4_ca.copy(), smap.s4_ca)
    al_s4 = (smap.s4_ca - mc) @ rot + tc
    align_rmsd = float(np.sqrt(np.mean(np.sum((al_s4 - smap.s4_ca) ** 2, axis=1))))
    if align_rmsd > 1e-6:
        raise ValueError(f"Sushi4 self-alignment RMSD {align_rmsd:.6f} A > 1e-6")

    t_ch = structure.ChainAtoms(
        chain_id="A",
        resnames=fb_cx.target.resnames[s4_lo - 1 : s4_hi],
        resids=list(range(1, len(s4_seq) + 1)),
        atom_names=["CA"] * len(s4_seq),
        elements=["C"] * len(s4_seq),
        xyz=smap.s4_ca.copy(),
        atom_res=np.arange(len(s4_seq), dtype=np.int64),
    )
    b_ch = structure.ChainAtoms(
        chain_id="B",
        resnames=["ALA"] * len(binder_seq),
        resids=list(range(1, len(binder_seq) + 1)),
        atom_names=["CA"] * len(binder_seq),
        elements=["C"] * len(binder_seq),
        xyz=np.tile(np.array([[200.0, 200.0, 200.0]]), (len(binder_seq), 1)),
        atom_res=np.arange(len(binder_seq), dtype=np.int64),
    )
    cx_probe = structure.ComplexCoords(target=t_ch, binder=b_ch, glycan_chains={})
    ts_ms: list[float] = []
    for _ in range(20):
        t0 = time.perf_counter()
        fb_res = structure.compute_full_bare_steric_clashes(
            cx_probe, smap, cutoff=float(cfg["full_bare_clash_cutoff"])
        )
        ts_ms.append((time.perf_counter() - t0) * 1000.0)
    median_ms = float(np.median(ts_ms))
    if fb_res["full_bare_clash_atoms"] != 0 or median_ms >= 5.0:
        raise ValueError(f"FullBareStericMap probe failed: {fb_res}, median_ms={median_ms:.3f}")

    # 4) Verify AF3 multistate specs (glyco, bare, apo), 12/12 A3G3F chain IDs, sub-epitope, and bucket budgets
    states = build_states_from_config(cfg_check)
    state_names = [s["name"] for s in states]
    if state_names != ["glyco", "bare", "apo"]:
        raise ValueError(f"Expected states ['glyco', 'bare', 'apo'], got {state_names}")

    msa_cache: dict[tuple[str, str], tuple[str, str, list[Any]]] = {}
    msa_info: dict[str, Any] = {"checked_on_host": False}
    msa_path = Path(str(cfg["target_msa_json"]))
    if msa_path.exists():
        unp, par, tpl = predictor.extract_msa_fields(msa_path, s4_seq)
        msa_cache[(str(msa_path), s4_seq)] = (unp, par, tpl)
        n_msa_rows = sum(1 for ln in unp.splitlines() if ln.startswith(">"))
        if par != "" or tpl != []:
            raise ValueError(f"MSA leakage check failed: pairedMsa len={len(par)}, templates={len(tpl)}")
        msa_info = {"checked_on_host": True, "cropped_unpaired_rows": n_msa_rows, "paired_len": 0}
    else:
        msa_cache[(str(msa_path), s4_seq)] = (f">A\n{s4_seq}\n", "", [])

    g_json = predictor.build_state_af3_json("dry_glyco", states[0], {"B": binder_seq}, msa_cache=msa_cache, seed=11)
    b_json = predictor.build_state_af3_json("dry_bare", states[1], {"B": binder_seq}, msa_cache=msa_cache, seed=11)
    a_json = predictor.build_state_af3_json("dry_apo", states[2], {"B": binder_seq}, msa_cache=msa_cache, seed=11)

    lig_map = {e["ligand"]["id"]: e["ligand"]["ccdCodes"][0] for e in g_json["sequences"] if "ligand" in e}
    if lig_map != EXPECTED_A3G3F_CHAINS:
        raise ValueError(f"A3G3F ligand map mismatch: {lig_map} != {EXPECTED_A3G3F_CHAINS}")
    if g_json["bondedAtomPairs"][0] != [["A", 51, "ND2"], ["C", 1, "C1"]]:
        raise ValueError(f"Root N-glycosidic bond mismatch: {g_json['bondedAtomPairs'][0]}")
    sub_ep = list(cfg["glycan_sub_epitope_chains"])
    sub_ccds = {c: lig_map[c] for c in sub_ep}
    if sub_ep != ["H", "K", "N"] or sub_ccds != {"H": "MAN", "K": "NAG", "N": "GAL"}:
        raise ValueError(f"Sub-epitope mismatch: {sub_ep} -> {sub_ccds}")

    glyco_tokens = len(s4_seq) + len(binder_seq) + 146
    bare_tokens = len(s4_seq) + len(binder_seq)
    apo_tokens = len(binder_seq)
    if glyco_tokens > 384 or bare_tokens > 256 or apo_tokens > 256:
        raise ValueError(f"Bucket overflow: glyco={glyco_tokens}, bare={bare_tokens}, apo={apo_tokens}")
    if "bondedAtomPairs" in b_json or len(b_json["sequences"]) != 2:
        raise ValueError("Bare state JSON invalid")
    if len(a_json["sequences"]) != 1 or a_json["sequences"][0]["protein"]["sequence"] != binder_seq:
        raise ValueError("Apo state JSON invalid")

    # 5) Verify all 6 Phase 2 hardening settings are enabled
    assert cfg["lazy_two_seed"] is True and list(cfg["seed_pool"]) == [11, 22, 33] and cfg["seed_rotate_interval"] == 15
    assert cfg["include_apo"] is True and cfg["lazy_apo_interval"] == 3 and cfg["apo_bucket"] == 256
    assert cfg["lazy_bare_interval"] == 3 and cfg["glycan_iptm_agg"] == "sub_epitope_mean"
    assert float(cfg["w_ipsae_glycan"]) >= 2.5 and int(cfg["hbonds_glycan_cap"]) == 12
    assert float(cfg["f_bur_gly_target"]) == 0.60 and float(cfg["w_f_bur_gly"]) > 0 and float(cfg["w_buried_unsat_oh"]) > 0
    assert float(cfg["ss_frac_min"]) == 0.55 and int(cfg["n_ss_segments_min"]) == 3
    assert float(cfg["max_single_helix_frac_max"]) == 0.55 and float(cfg["rg_norm_max"]) == 2.55
    assert cfg["hard_reject_stereo_hack"] is True and float(cfg["glyco_hard_fail_loss"]) == 1e6
    assert int(cfg["mpnn_project_interval"]) == 15
    assert float(cfg.get("w_full_bare_clash_cap", 0.0)) > 0 or float(cfg.get("w_full_bare_clash", 0.0)) > 0

    return {
        "status": "DRY_CHECK_PASS",
        "config": str(config_path),
        "seed1_id": cfg["source_backbone"],
        "seed1_len": len(binder_seq),
        "hygiene_000": {
            "cys": binder_seq.count("C"),
            "pro": binder_seq.count("P"),
            "sequon": proposals.sequon_count(binder_seq),
        },
        "sushi4_len": len(s4_seq),
        "sushi4_mature_range": [s4_lo, s4_hi],
        "target_n624_1based": n_pos,
        "mature_n624_1based": mature_n_pos,
        "sushi4_exact_match": True,
        "sushi4_align_rmsd_A": round(align_rmsd, 6),
        "full_bare_domain_atoms": int(len(smap.domain_heavy_xyz)),
        "full_bare_query_median_ms": round(median_ms, 3),
        "states": state_names,
        "a3g3f_chains_verified": 12,
        "sub_epitope_chains": sub_ccds,
        "tokens": {"glyco": glyco_tokens, "bare": bare_tokens, "apo": apo_tokens},
        "buckets": list(cfg["buckets"]),
        "steps": int(cfg["steps"]),
        "msa_info": msa_info,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 11 Phase 2 Pilot Driver & CPU Dry-Check.")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--dry-check", action="store_true", help="Run zero-GPU pre-launch verification and exit.")
    ap.add_argument("--run", action="store_true", help="Execute 120-step AF3H pilot (work GPU only).")
    ap.add_argument("--local-target-fasta", type=Path, default=None)
    ap.add_argument("--local-full-bare", type=Path, default=None)
    args = ap.parse_args()

    if not args.dry_check and not args.run:
        ap.error("Specify --dry-check (CPU verification) or --run (GPU pilot execution)")

    report = run_dry_check(
        args.config,
        local_target_fasta=args.local_target_fasta,
        local_full_bare=args.local_full_bare,
    )
    print(json.dumps(report, indent=2))
    if args.dry_check and not args.run:
        return 0

    cfg = load_config(args.config)
    mcmc.run(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
