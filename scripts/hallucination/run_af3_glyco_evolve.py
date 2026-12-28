#!/usr/bin/env python3
"""CLI entrypoint for af3_hall (general AF3 multistate hallucination & Stage-2C glyco-delta evolution)."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Sequence

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from af3_hall.config import EXAMPLE_CONFIGS, load_config  # noqa: E402
from af3_hall.mcmc import export_candidates_for_mc2, run  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None, help="Path to YAML/JSON config file.")
    ap.add_argument(
        "--print-example",
        choices=sorted(EXAMPLE_CONFIGS),
        default=None,
        help="Print a built-in example config as JSON and exit.",
    )
    ap.add_argument("--oligo", default=None, help="AFhall-style oligo shorthand (e.g. AB+, AB+,AA-).")
    ap.add_argument("--L", dest="binder_length", default=None, help="Protomer length(s), e.g. 50,50 or 80.")
    ap.add_argument("--target-seq", default=None)
    ap.add_argument("--target-fasta", default=None)
    ap.add_argument("--target-pdb", default=None)
    ap.add_argument(
        "--n-pos",
        "--target-n-pos",
        dest="target_n_pos",
        type=int,
        default=None,
        help="1-based Asn anchor residue on chain A (51 for Sushi4, 189 for arm2).",
    )
    ap.add_argument("--glycoform", default=None, help="Glycoform tree (A1G0F, A3G0F, A3G0, A3G3F, A4G2F).")
    ap.add_argument("--msa-json", default=None, help="Pre-cached AF3 MSA JSON for fixed target chain.")
    ap.add_argument("--binder-seq", default=None, help="Starting binder sequence.")
    ap.add_argument("--ref-cif", default=None, help="Optional reference CIF/PDB for RMSD_core.")
    ap.add_argument("--ctld-clash-ref-cif", default=None, help="Reference intact arm2 CIF for CTLD clash penalty.")
    ap.add_argument("--ctld-clash-weight", type=float, default=None, help="Penalty weight per CTLD clash.")
    ap.add_argument("--export-mc2-tsv", default=None, help="Output path for MC2-compatible candidate TSV.")
    ap.add_argument("--export-only", default=None, help="Export MC2 TSV from an existing run_dir and exit.")
    ap.add_argument("--top-k", type=int, default=10, help="Max candidates for --export-only (default: 10).")
    ap.add_argument("--losses", default=None, help="Comma-separated registered loss names.")
    ap.add_argument("--loss-weights", default=None, help="Comma-separated weights for losses.")
    ap.add_argument("--out-dir", default=None, help="Output run directory.")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--backend", choices=("in_memory", "subprocess"), default=None)
    ap.add_argument(
        "--save-trajectory",
        choices=("accepted", "all"),
        default=None,
        help="Trajectory CIFs in <out>/trajectory/ are always written for accepted steps; 'all' also keeps rejected candidates.",
    )
    ap.add_argument(
        "--fastrelax",
        action="store_true",
        default=None,
        help="tmol FastRelax of every AF3-predicted state BEFORE scoring (relaxed CIF used by all metrics).",
    )
    ap.add_argument("--relax-scope", choices=("all", "shell"), default=None, help="all (default) or interface side-chain shell.")
    ap.add_argument("--relax-repeats", type=int, default=None, help="FastRelax repeats (default 1).")
    ap.add_argument("--tmp-root", default=None, help="Temp directory (default: <DATA_ROOT>/tmp).")
    ap.add_argument(
        "overrides",
        nargs="*",
        help="Additional key=value overrides (e.g. mutation_method=blosum num_recycles=3).",
    )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    if args.print_example:
        import json

        print(json.dumps(EXAMPLE_CONFIGS[args.print_example], indent=2))
        return 0

    if args.export_only:
        out_p = export_candidates_for_mc2(
            args.export_only, args.export_mc2_tsv, top_k=args.top_k
        )
        print(str(out_p))
        return 0

    cfg = load_config(args.config, args.overrides)
    flag_map = {
        "oligo": args.oligo,
        "binder_length": args.binder_length,
        "target_seq": args.target_seq,
        "target_fasta": args.target_fasta,
        "target_pdb": args.target_pdb,
        "target_n_pos": args.target_n_pos,
        "target_n624_1based": args.target_n_pos,
        "glycoform": args.glycoform,
        "target_msa_json": args.msa_json,
        "binder_seq": args.binder_seq,
        "ref_cif": args.ref_cif,
        "ctld_clash_ref_cif": args.ctld_clash_ref_cif,
        "ctld_clash_weight": args.ctld_clash_weight,
        "export_mc2_tsv": args.export_mc2_tsv,
        "losses": args.losses,
        "loss_weights": args.loss_weights,
        "out_dir": args.out_dir,
        "steps": args.steps,
        "seed": args.seed,
        "backend": args.backend,
        "save_trajectory": args.save_trajectory,
        "fastrelax": args.fastrelax,
        "relax_scope": args.relax_scope,
        "relax_repeats": args.relax_repeats,
        "tmp_root": args.tmp_root,
    }
    for k, v in flag_map.items():
        if v is not None:
            cfg[k] = v

    os.environ.setdefault("TMPDIR", str(cfg.get("tmp_root", "<DATA_ROOT>/tmp")))
    Path(os.environ["TMPDIR"]).mkdir(parents=True, exist_ok=True)

    run_dir = run(cfg)
    print(str(run_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
