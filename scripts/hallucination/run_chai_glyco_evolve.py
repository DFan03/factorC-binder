#!/usr/bin/env python3
"""CLI entrypoint for Chai-1 2-state (Glyco - Bare) interface directed evolution and general AFhall multistate runs."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
CHAI_HALL_ROOT = HERE / "chai_hall"
if str(CHAI_HALL_ROOT) not in sys.path:
    sys.path.insert(0, str(CHAI_HALL_ROOT))

from chai_hall.config import load_config, resolve_states, target_sequence  # noqa: E402
from chai_hall.glyco import GLYCOFORM_TREES  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", help="YAML config path (e.g. chai_hall/config_glyco_delta_example.yaml)")
    ap.add_argument("--mode", choices=["multistate_glyco_delta", "multistate", "single"], help="Execution mode")
    ap.add_argument("--glycoform", choices=sorted(GLYCOFORM_TREES), help="N-glycan glycoform tree")
    ap.add_argument("--target-pdb", help="Target PDB/mmCIF path")
    ap.add_argument("--target-seq", help="Explicit target protein sequence")
    ap.add_argument("--site-index", type=int, help="0-based Asn glycosylation index on target")
    ap.add_argument("--n-pos-1based", type=int, help="1-based Asn glycosylation position on target")
    ap.add_argument("--seqs", nargs="+", help="Explicit starting binder sequence(s)")
    ap.add_argument("--seq-file", help="TSV file with starting sequences ('sequence', optional 'design_id')")
    ap.add_argument("--seq-ids", nargs="+", help="Filter design_id values from --seq-file")
    ap.add_argument("--mutable-positions", help="1-based mutable binder positions (e.g. '12-20,35')")
    ap.add_argument("--fixed-positions", help="1-based fixed binder positions")
    ap.add_argument("--freeze-core", dest="freeze_core", action="store_true", default=None, help="Freeze non-interface core")
    ap.add_argument("--no-freeze-core", dest="freeze_core", action="store_false", default=None, help="Allow full-sequence mutations")
    ap.add_argument("--steps", type=int, help="Number of MCMC steps")
    ap.add_argument("--proposals-per-step", type=int, help="Number of proposals per step per chain")
    ap.add_argument("--n-samples", type=int, help="Diffusion samples per state evaluation")
    ap.add_argument("--diffn-schedule", help="Chai-1 num_diffn_timesteps schedule (e.g. '50->200')")
    ap.add_argument("--mutation-method", choices=["ligand_mpnn", "mpnn", "frequency_adjusted", "uniform"])
    ap.add_argument("--tmol-mode", choices=["off", "accepted", "final", "periodic"])
    ap.add_argument("--tmol-every", type=int, help="Periodic tmol delta-E step interval")
    ap.add_argument("--workers", type=int, help="Persistent Chai-1 GPU worker count")
    ap.add_argument("--run-dir", help="Output/checkpoint run directory")
    ap.add_argument("--seed", type=int, help="Deterministic RNG seed")
    ap.add_argument("--dry-run", action="store_true", help="Validate config/states/FASTA/restraints and exit without GPU")
    ap.add_argument("overrides", nargs="*", help="Additional key=value YAML overrides")
    return ap


def config_from_args(args: argparse.Namespace) -> dict:
    default_cfg = None
    if not args.config and args.mode is None:
        # Default to Stage-2C 2-state glyco-delta mode when invoked standalone
        args.mode = "multistate_glyco_delta"
    cfg = load_config(args.config, args.overrides)
    if args.mode is not None:
        cfg["mode"] = args.mode
    if cfg["mode"] == "multistate_glyco_delta":
        cfg["freeze_core"] = True
    flag_map = {
        "glycoform": args.glycoform,
        "target_pdb": args.target_pdb,
        "target_seq": args.target_seq,
        "site_index": args.site_index,
        "target_n_pos_1based": args.n_pos_1based,
        "seqs": args.seqs,
        "seq_file": args.seq_file,
        "seq_ids": args.seq_ids,
        "mutable_positions": args.mutable_positions,
        "fixed_positions": args.fixed_positions,
        "freeze_core": args.freeze_core,
        "steps": args.steps,
        "proposals_per_step": args.proposals_per_step,
        "n_samples": args.n_samples,
        "diffn_timesteps_schedule": args.diffn_schedule,
        "mutation_method": args.mutation_method,
        "tmol_mode": args.tmol_mode,
        "tmol_every": args.tmol_every,
        "workers": args.workers,
        "run_dir": args.run_dir,
        "seed": args.seed,
    }
    for k, v in flag_map.items():
        if v is not None:
            cfg[k] = v
    if cfg["mode"] == "multistate_glyco_delta" and args.freeze_core is None:
        cfg["freeze_core"] = True
    return cfg


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    cfg = config_from_args(args)
    if args.dry_run:
        t_seq = cfg.get("target_seq")
        if not t_seq and cfg.get("target_pdb") and os.path.exists(str(cfg["target_pdb"])):
            t_seq = target_sequence(cfg["target_pdb"], cfg["target_chain"])
        states = resolve_states(cfg, t_seq)
        summary = {
            "mode": cfg["mode"],
            "glycoform": cfg["glycoform"],
            "freeze_core": cfg["freeze_core"],
            "forbid_cp": cfg["forbid_cp"],
            "forbid_sequon": cfg["forbid_sequon"],
            "diffn_timesteps_schedule": cfg["diffn_timesteps_schedule"],
            "states": [s["name"] for s in states],
            "steps": cfg["steps"],
            "run_dir": cfg["run_dir"],
        }
        print(json.dumps(summary, indent=2))
        return 0

    from chai_hall import mcmc

    out = mcmc.run(cfg)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
