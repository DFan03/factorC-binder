#!/usr/bin/env python3
"""Prepare and combine Stage-2C multi-seed af3_hall directed-evolution batch configs."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(THIS_DIR.parent))

from af3_hall.mcmc import MC2_EXPORT_COLS, export_candidates_for_mc2  # noqa: E402
from af3_hall.proposals import sequon_count, validate_binder_seq  # noqa: E402

DEFAULT_BENCH_RUN = "<DATA_ROOT>/pd/runs/2026-11-24_N624_glyco_bench"
DEFAULT_S4_PDB = "<DATA_ROOT>/pd/runs/2026-11-20_N624_dryrun20_archive/target/target_Sushi4_574-636.pdb"
DEFAULT_S4_FASTA = f"{DEFAULT_BENCH_RUN}/targets/sushi4_574_636.fasta"
DEFAULT_ARM2_FASTA = f"{DEFAULT_BENCH_RUN}/targets/arm2_436_650.fasta"
DEFAULT_ARM2_CIF = f"{DEFAULT_BENCH_RUN}/targets/af3_out/arm2_a3g0f/arm2_a3g0f_model.cif"
DEFAULT_MSA_JSON = "<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3_msa_cache/msa_full/msa_full_data.json"

MANIFEST_COLS: list[str] = [
    "design_id",
    "mode",
    "config_path",
    "run_dir",
    "target_glycoform",
    "hotspot_mode",
    "source_backbone",
    "holo_struct",
    "sequence",
]


def _dump_clean_yaml(data: Mapping[str, Any]) -> str:
    """Serialize flat config dict to clean YAML readable by both PyYAML and _fallback_yaml_load."""
    lines: list[str] = []
    for k, v in data.items():
        if v is None:
            lines.append(f"{k}: null")
        elif isinstance(v, bool):
            lines.append(f"{k}: {'true' if v else 'false'}")
        elif isinstance(v, (int, float)):
            lines.append(f"{k}: {v}")
        elif isinstance(v, list):
            inner = ", ".join(str(x) for x in v)
            lines.append(f"{k}: [{inner}]")
        else:
            s = str(v)
            if k in ("mutation_rate", "exclude_aa", "loss_weights") or any(
                ch in s for ch in (":", "#", "{", "}", "[", "]", " ")
            ):
                lines.append(f"{k}: {json.dumps(s)}")
            else:
                lines.append(f"{k}: {s}")
    return "\n".join(lines) + "\n"


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _write_tsv(path: Path, rows: Sequence[Mapping[str, Any]], cols: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cols), delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({c: row.get(c, "") for c in cols})


def build_seed_config(
    row: Mapping[str, str],
    *,
    mode: str,
    seed_run_dir: Path,
    seed: int = 0,
    target_fasta: str | None = None,
    target_pdb: str | None = None,
    msa_json: str | None = None,
    ctld_clash_ref_cif: str | None = None,
    ctld_clash_weight: float | None = None,
    steps: int | None = None,
    tmp_root: str = "<DATA_ROOT>/tmp",
    jax_cache_dir: str = "<DATA_ROOT>/tmp/jax_cache_af3",
    log_dir: str = "<DATA_ROOT>/logs",
) -> dict[str, Any]:
    """Construct per-seed af3_hall config dict for `sushi4_ctld` or `arm2_direct`."""
    did = str(row["design_id"]).strip()
    b_seq = str(row["sequence"]).strip().upper()
    validate_binder_seq(b_seq, f"seed {did}", exclude_aa="CP", forbid_sequon=True)

    gf = str(row.get("target_glycoform") or "A3G0F").strip()
    if gf.lower() == "bare":
        gf = "A3G0F"
    hmode = str(row.get("hotspot_mode") or "STEM_FUC").strip()
    src_bb = str(row.get("source_backbone") or did).strip()
    holo_raw = str(row.get("holo_struct") or "").strip()
    ref_cif = holo_raw if (holo_raw and Path(holo_raw).exists()) else None

    m = mode.strip().lower()
    if m == "sushi4_ctld":
        n_pos = 51
        n_steps = int(steps if steps is not None else 60)
        clash_cif = ctld_clash_ref_cif or DEFAULT_ARM2_CIF
        clash_w = float(ctld_clash_weight if ctld_clash_weight is not None else 0.05)
        hv_cut = 3.5
        ca_cut = 4.8
        t_fasta = target_fasta
        t_pdb = target_pdb or (None if t_fasta else DEFAULT_S4_PDB)
        t_msa = msa_json or DEFAULT_MSA_JSON
    elif m == "arm2_direct":
        n_pos = 189
        n_steps = int(steps if steps is not None else 40)
        clash_cif = None
        clash_w = 0.0
        hv_cut = 2.5
        ca_cut = 3.8
        t_fasta = target_fasta or DEFAULT_ARM2_FASTA
        t_pdb = target_pdb
        t_msa = msa_json or DEFAULT_MSA_JSON
    else:
        raise ValueError(f"Unknown mode {mode!r}; expected 'sushi4_ctld' or 'arm2_direct'")

    cfg: dict[str, Any] = {
        "name": f"stage2c_{did}",
        "job": did,
        "out_dir": str(seed_run_dir),
        "arm": "glyco",
        "hotspot_mode": hmode,
        "source_backbone": src_bb,
        "target_chain": "A",
        "target_n_pos": n_pos,
        "glycoform": gf,
        "include_bare": True,
        "target_msa_json": t_msa,
        "binder_seq": b_seq,
        "ref_cif": ref_cif,
        "ctld_clash_ref_cif": clash_cif,
        "ctld_clash_weight": clash_w,
        "ctld_s4_ref_range": [139, 201],
        "ctld_hv_cutoff": hv_cut,
        "ctld_ca_cutoff": ca_cut,
        "backend": "in_memory",
        "num_recycles": 3,
        "num_diffusion_samples": 1,
        "flash_attention": "triton",
        "seed": int(seed),
        "steps": n_steps,
        "proposals_per_step": 1,
        "T_init": 0.03,
        "half_life": max(10.0, n_steps / 2.0),
        "temp_schedule": "exp",
        "margin": 0.0,
        "mutation_rate": "3-1",
        "mutation_method": "blosum",
        "blosum_temp": 1.0,
        "mask_mode": "interface",
        "interface_dist": 6.0,
        "p_nonint": 0.0,
        "exclude_aa": "CP",
        "forbid_sequon": True,
        "losses": "glyco_delta",
        "loss_weights": "1.0",
        "w1_ipsae_glyco": 1.0,
        "w2_delta_iptm": 1.0,
        "w3_delta_ipsae": 1.0,
        "w4_hbonds_glycan": 0.05,
        "w5_rmsd_core": 0.10,
        "pae_cutoff": 10.0,
        "dist_cutoff": 10.0,
        "hbond_cutoff": 3.5,
        "tmp_root": tmp_root,
        "jax_cache_dir": jax_cache_dir,
        "log_dir": log_dir,
    }
    if t_fasta:
        cfg["target_fasta"] = t_fasta
    if t_pdb:
        cfg["target_pdb"] = t_pdb
    return cfg


def prep_batch(
    seeds_tsv: Path,
    out_dir: Path,
    *,
    mode: str = "sushi4_ctld",
    seed: int = 0,
    target_fasta: str | None = None,
    target_pdb: str | None = None,
    msa_json: str | None = None,
    ctld_clash_ref_cif: str | None = None,
    ctld_clash_weight: float | None = None,
    steps: int | None = None,
    tmp_root: str = "<DATA_ROOT>/tmp",
    jax_cache_dir: str = "<DATA_ROOT>/tmp/jax_cache_af3",
    log_dir: str = "<DATA_ROOT>/logs",
) -> Path:
    """Generate per-seed YAML configs and `manifest.tsv` from `seeds_tsv`."""
    rows = _read_tsv(seeds_tsv)
    if not rows:
        raise ValueError(f"No rows found in seeds TSV: {seeds_tsv}")

    cfg_dir = out_dir / "configs"
    runs_dir = out_dir / "seed_runs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, str]] = []
    for idx, row in enumerate(rows):
        did = str(row["design_id"]).strip()
        seed_run_dir = runs_dir / did
        cfg = build_seed_config(
            row,
            mode=mode,
            seed_run_dir=seed_run_dir,
            seed=seed + idx,
            target_fasta=target_fasta,
            target_pdb=target_pdb,
            msa_json=msa_json,
            ctld_clash_ref_cif=ctld_clash_ref_cif,
            ctld_clash_weight=ctld_clash_weight,
            steps=steps,
            tmp_root=tmp_root,
            jax_cache_dir=jax_cache_dir,
            log_dir=log_dir,
        )
        cfg_path = cfg_dir / f"{did}.yaml"
        cfg_path.write_text(_dump_clean_yaml(cfg), encoding="utf-8")
        manifest_rows.append(
            {
                "design_id": did,
                "mode": mode,
                "config_path": str(cfg_path),
                "run_dir": str(seed_run_dir),
                "target_glycoform": str(cfg["glycoform"]),
                "hotspot_mode": str(cfg["hotspot_mode"]),
                "source_backbone": str(cfg["source_backbone"]),
                "holo_struct": str(row.get("holo_struct") or ""),
                "sequence": str(cfg["binder_seq"]),
            }
        )

    manifest_path = out_dir / "manifest.tsv"
    _write_tsv(manifest_path, manifest_rows, MANIFEST_COLS)
    return manifest_path


def combine_graduates(
    manifest_tsv: Path,
    out_tsv: Path,
    *,
    top_per_seed: int = 1,
) -> Path:
    """Combine top af3_hall graduates across seeds, asserting 0 Cys / 0 Pro / 0 N-X-S/T sequon."""
    m_rows = _read_tsv(manifest_tsv)
    combined: list[dict[str, Any]] = []

    for mrow in m_rows:
        rdir = Path(mrow["run_dir"])
        mc2_tsv = rdir / "mc2_candidates.tsv"
        if not mc2_tsv.exists() and (rdir / "best_summary.json").exists():
            mc2_tsv = export_candidates_for_mc2(rdir, top_k=max(1, top_per_seed))
        if not mc2_tsv.exists():
            continue
        c_rows = _read_tsv(mc2_tsv)[: max(1, int(top_per_seed))]
        for crow in c_rows:
            seq = str(crow.get("sequence") or "").strip().upper()
            if not seq:
                continue
            validate_binder_seq(
                seq, f"graduate {crow.get('design_id', mrow['design_id'])}", exclude_aa="CP", forbid_sequon=True
            )
            row_out = dict(crow)
            row_out["cys_cnt"] = seq.count("C")
            row_out["pro_cnt"] = seq.count("P")
            row_out["sequon_cnt"] = sequon_count(seq)
            row_out["target_glycoform"] = crow.get("target_glycoform") or mrow.get("target_glycoform", "A3G0F")
            row_out["hotspot_mode"] = crow.get("hotspot_mode") or mrow.get("hotspot_mode", "STEM_FUC")
            row_out["source_backbone"] = crow.get("source_backbone") or mrow.get("source_backbone", mrow["design_id"])
            combined.append(row_out)

    _write_tsv(out_tsv, combined, MC2_EXPORT_COLS)
    return out_tsv


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prep", help="Generate per-seed YAMLs + manifest.tsv")
    p_prep.add_argument("--seeds-tsv", required=True)
    p_prep.add_argument("--out-dir", required=True)
    p_prep.add_argument("--mode", choices=("sushi4_ctld", "arm2_direct"), default="sushi4_ctld")
    p_prep.add_argument("--seed", type=int, default=0)
    p_prep.add_argument("--target-fasta", default=None)
    p_prep.add_argument("--target-pdb", default=None)
    p_prep.add_argument("--msa-json", default=None)
    p_prep.add_argument("--ctld-clash-ref-cif", default=None)
    p_prep.add_argument("--ctld-clash-weight", type=float, default=None)
    p_prep.add_argument("--steps", type=int, default=None)
    p_prep.add_argument("--tmp-root", default="<DATA_ROOT>/tmp")
    p_prep.add_argument("--jax-cache-dir", default="<DATA_ROOT>/tmp/jax_cache_af3")
    p_prep.add_argument("--log-dir", default="<DATA_ROOT>/logs")

    p_comb = sub.add_parser("combine", help="Combine per-seed graduates into af3_hall_graduates.tsv")
    p_comb.add_argument("--manifest-tsv", required=True)
    p_comb.add_argument("--out-tsv", required=True)
    p_comb.add_argument("--top-per-seed", type=int, default=1)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.cmd == "prep":
        out = prep_batch(
            Path(args.seeds_tsv),
            Path(args.out_dir),
            mode=args.mode,
            seed=args.seed,
            target_fasta=args.target_fasta,
            target_pdb=args.target_pdb,
            msa_json=args.msa_json,
            ctld_clash_ref_cif=args.ctld_clash_ref_cif,
            ctld_clash_weight=args.ctld_clash_weight,
            steps=args.steps,
            tmp_root=args.tmp_root,
            jax_cache_dir=args.jax_cache_dir,
            log_dir=args.log_dir,
        )
        print(str(out))
        return 0
    if args.cmd == "combine":
        out = combine_graduates(
            Path(args.manifest_tsv),
            Path(args.out_tsv),
            top_per_seed=args.top_per_seed,
        )
        print(str(out))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
