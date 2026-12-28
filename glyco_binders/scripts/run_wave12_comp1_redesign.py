#!/usr/bin/env python3
"""Wave 12 2-Min `comp1` Gem Redesign Helper (`optc_composite_029` + reserves `025`, `062`).

Runs fast `LigandMPNN` redesign on `work` (CPU or GPU, ~1-2 min total for 3 backbones x 16 seqs = 48 seqs):
  - Enforces `--model_type ligand_mpnn --ligand_mpnn_use_atom_context 1 --ligand_mpnn_use_side_chain_context 1`
    with sidechain packing (`--pack_side_chains 1`, `--checkpoint_path_sc ligandmpnn_sc_v_32_002_16.pt`)
    so every sequence is checked for post-packing ALL-ATOM sugar clashes (< 2.2 A / < 2.5 A).
  - Aromatic CH-pi + strict hygiene bias:
      `--omit_AA CP --bias_AA "C:-100,P:-100,N:-2.5,W:1.5,Y:1.0,A:-0.4"`
  - Strict `0 Cys / 0 Pro / 0 N-X-S/T` sequon hygiene (`proposals.validate_binder_seq`).
  - Optional `tmol 0.2.0 beta2016_cart` FastRelax on top packed designs (`--run-tmol`).
  - Emits `comp1_redesign_ranked.json`, `comp1_redesign_ranked.tsv`, and `af3_candidates.json`
    (directly consumable by `run_wave11_phase3_final_val.py --candidates-json`) + `.done_wave12_comp1_redesign`.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
COLAB_DIR = REPO_ROOT / "scripts" / "colab"
GLYCO_SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
for _p in (str(HALL_DIR), str(COLAB_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_common as cc  # noqa: E402
import colab_optionC_m2_worker as worker  # noqa: E402
import run_wave11_optionC_colab as optc  # noqa: E402
from af3_hall import proposals, structure  # noqa: E402
from af3_hall.relax import TmolRelaxer  # noqa: E402

DEFAULT_COMP1_BB_DIR = (
    REPO_ROOT
    / "glyco_binders"
    / "results"
    / "wave11_optionC_shards"
    / "comp1"
    / "raw_colab_out"
    / "backbones_composite"
)
DEFAULT_BACKBONES: tuple[str, ...] = (
    "optc_composite_029.cif",
    "optc_composite_025.cif",
    "optc_composite_062.cif",
)
DEFAULT_MPNN_PY = Path("<DATA_ROOT>/miniforge3/envs/mpnn/bin/python")
DEFAULT_MPNN_DIR = Path("<DATA_ROOT>/pd/tools/LigandMPNN")
DEFAULT_LIG_MPNN_CKPT = Path("<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_v_32_010_25.pt")
DEFAULT_SC_MPNN_CKPT = Path("<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_sc_v_32_002_16.pt")
DEFAULT_TMOL_PYTHON = "<DATA_ROOT>/miniforge3/envs/rfd4/bin/python"
DEFAULT_FULL_BARE_CIF = Path("<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_model.cif")
DEFAULT_LOCAL_FULL_BARE_CIF = REPO_ROOT / "colab" / "inputs" / "full_bare_model.cif"
DEFAULT_RUN_DIR = Path("<DATA_ROOT>/pd/runs/wave12_comp1_redesign")

REDESIGN_BIAS_AA = "C:-100,P:-100,N:-2.5,W:1.5,Y:1.0,A:-0.4"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_comp1_redesign_mpnn_cmd(
    *,
    mpnn_py: Path | str,
    pdb_path: Path | str,
    out_folder: Path | str,
    binder_len: int,
    seed: int,
    lig_ckpt: Path | str = DEFAULT_LIG_MPNN_CKPT,
    sc_ckpt: Path | str = DEFAULT_SC_MPNN_CKPT,
    n_samples: int = 16,
    temperature: float = 0.15,
    pack_side_chains: bool = True,
) -> list[str]:
    """Build LigandMPNN command with atom + sidechain context, W/Y aromatic bias, 0 C/P + N:-2.5, and SC packing."""
    red = " ".join(f"B{i}" for i in range(1, int(binder_len) + 1))
    n_batches = max(1, (int(n_samples) + 3) // 4)
    cmd = [
        str(mpnn_py), "run.py",
        "--model_type", "ligand_mpnn",
        "--checkpoint_ligand_mpnn", str(lig_ckpt),
        "--ligand_mpnn_use_atom_context", "1",
        "--ligand_mpnn_use_side_chain_context", "1",
        "--seed", str(int(seed)),
        "--pdb_path", str(pdb_path),
        "--out_folder", str(out_folder),
        "--redesigned_residues", red,
        "--omit_AA", "CP",
        "--bias_AA", REDESIGN_BIAS_AA,
        "--number_of_batches", str(n_batches),
        "--batch_size", "4",
        "--temperature", str(float(temperature)),
    ]
    if pack_side_chains:
        cmd.extend(
            [
                "--pack_side_chains", "1",
                "--checkpoint_path_sc", str(sc_ckpt),
                "--number_of_packs_per_design", "1",
                "--pack_with_ligand_context", "1",
            ]
        )
    return cmd


def score_packed_all_atom_sugar_clashes(pdb_path: Path) -> dict[str, Any]:
    """Compute post-LigandMPNN ALL-ATOM binder-vs-glycan clash counts (< 2.2 A, < 2.5 A) and min dist."""
    atoms = cc.parse_struct_heavy_atoms(pdb_path)
    b_xyz = np.asarray([a["xyz"] for a in atoms if a["chain"] == "B"], dtype=np.float64).reshape((-1, 3))
    g_xyz = np.asarray([a["xyz"] for a in atoms if a["chain"] in worker.A3G3F_CHAINS], dtype=np.float64).reshape((-1, 3))
    if len(b_xyz) == 0 or len(g_xyz) == 0:
        return {"packed_clash_22A": 999, "packed_clash_25A": 999, "packed_min_dist_sugar_A": 0.0}
    dmat = np.linalg.norm(b_xyz[:, None, :] - g_xyz[None, :, :], axis=-1)
    return {
        "packed_clash_22A": int(np.sum(dmat < 2.2)),
        "packed_clash_25A": int(np.sum(dmat < 2.5)),
        "packed_min_dist_sugar_A": round(float(np.min(dmat)), 3),
    }


def _resolve_backbones(comp1_dir: Path, backbone_names: list[str]) -> list[Path]:
    paths: list[Path] = []
    for name in backbone_names:
        p = Path(name) if Path(name).is_absolute() else (comp1_dir / name)
        if not p.exists():
            raise FileNotFoundError(f"Missing comp1 survivor backbone CIF: {p}")
        paths.append(p)
    return paths


def run_dry_check(args: argparse.Namespace) -> dict[str, Any]:
    """Zero-GPU preflight verifying W11-33 backbone clash fix on 029, LigandMPNN flags, and 12-sugar PDB context."""
    bb_paths = _resolve_backbones(args.comp1_dir, args.backbones)
    fb_cif = args.full_bare_cif if args.full_bare_cif.exists() else DEFAULT_LOCAL_FULL_BARE_CIF
    smap = (
        structure.load_full_bare_steric_map(fb_cif, s4_range=optc.S4_ALIGN_RANGE, exclude_ranges=((549, 726),))
        if fb_cif.exists()
        else None
    )

    bb_reports: list[dict[str, Any]] = []
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        for idx, cif_p in enumerate(bb_paths, start=1):
            cx = structure.load_structure(cif_p, target_chain="A", binder_chain="B")
            g_chains = {k: v for k, v in cx.glycan_chains.items() if k in worker.A3G3F_CHAINS}
            sc_bb = optc.score_optionc_composite_backbone(
                cx.binder, cx.target, g_chains, full_bare_map=smap, backbone_only_clash=True
            )
            sc_all = optc.score_optionc_composite_backbone(
                cx.binder, cx.target, g_chains, full_bare_map=smap, backbone_only_clash=False
            )
            mpnn_pdb = Path(td) / f"{cif_p.stem}.pdb"
            b_len, _ = worker.write_mpnn_input_pdb(
                cif_p, mpnn_pdb, include_glycan_hetatm=True, include_ca_hetatm=False
            )
            p_atoms = cc.parse_struct_heavy_atoms(mpnn_pdb)
            n_gly_chains = len({a["chain"] for a in p_atoms if a["chain"] in worker.A3G3F_CHAINS})
            assert n_gly_chains == 12, f"{cif_p.name} MPNN PDB lost sugar chains ({n_gly_chains} != 12)"

            cmd = build_comp1_redesign_mpnn_cmd(
                mpnn_py=args.mpnn_py,
                pdb_path=mpnn_pdb,
                out_folder=Path(td) / cif_p.stem,
                binder_len=b_len,
                seed=args.seed + idx,
                lig_ckpt=args.lig_mpnn_ckpt,
                sc_ckpt=args.sc_mpnn_ckpt,
                n_samples=args.n_seqs,
                temperature=args.temperature,
                pack_side_chains=True,
            )
            assert cmd[cmd.index("--ligand_mpnn_use_atom_context") + 1] == "1"
            assert cmd[cmd.index("--ligand_mpnn_use_side_chain_context") + 1] == "1"
            assert cmd[cmd.index("--bias_AA") + 1] == REDESIGN_BIAS_AA
            assert cmd[cmd.index("--omit_AA") + 1] == "CP"
            assert int(cmd[cmd.index("--number_of_batches") + 1]) * int(cmd[cmd.index("--batch_size") + 1]) == args.n_seqs

            bb_reports.append(
                {
                    "bb_id": cif_p.stem,
                    "n_res": b_len,
                    "bsa_A2": sc_bb["bsa_A2"],
                    "nonroot_sugars_hit": sc_bb["nonroot_sugars_hit"],
                    "bb_sugar_clash_25A": sc_bb["sugar_clash_25A"],
                    "all_atom_placeholder_clash_25A": sc_all["sugar_clash_25A"],
                    "bb_min_dist_sugar_A": sc_bb["min_dist_a3g3f_A"],
                    "full_bare_clash_atoms": sc_bb["full_bare_clash_atoms"],
                    "pass_mode_w11_33": sc_bb["pass_mode"],
                    "mpnn_pdb_glycan_chains": n_gly_chains,
                }
            )

    return {
        "status": "WAVE12_COMP1_REDESIGN_DRY_CHECK_PASS",
        "n_backbones": len(bb_reports),
        "n_seqs_per_bb": int(args.n_seqs),
        "total_seqs_planned": int(args.n_seqs) * len(bb_reports),
        "bias_aa": REDESIGN_BIAS_AA,
        "atom_context": True,
        "side_chain_context": True,
        "pack_side_chains": True,
        "backbones": bb_reports,
    }


def run_redesign(args: argparse.Namespace) -> dict[str, Any]:
    """Execute LigandMPNN redesign on comp1 survivors, score packed all-atom clashes (+ optional tmol), emit AF3 manifest."""
    t0_all = time.time()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    bb_paths = _resolve_backbones(args.comp1_dir, args.backbones)
    fb_cif = args.full_bare_cif if args.full_bare_cif.exists() else DEFAULT_LOCAL_FULL_BARE_CIF
    smap = (
        structure.load_full_bare_steric_map(fb_cif, s4_range=optc.S4_ALIGN_RANGE, exclude_ranges=((549, 726),))
        if fb_cif.exists()
        else None
    )

    mpnn_env = {"OMP_NUM_THREADS": "4"}
    if args.cpu:
        mpnn_env["CUDA_VISIBLE_DEVICES"] = ""

    rows: list[dict[str, Any]] = []
    for idx, cif_p in enumerate(bb_paths, start=1):
        bb_id = cif_p.stem
        cx = structure.load_structure(cif_p, target_chain="A", binder_chain="B")
        g_chains = {k: v for k, v in cx.glycan_chains.items() if k in worker.A3G3F_CHAINS}
        sc_bb = optc.score_optionc_composite_backbone(
            cx.binder, cx.target, g_chains, full_bare_map=smap, backbone_only_clash=True
        )
        mpnn_pdb = args.run_dir / "mpnn_in" / f"{bb_id}.pdb"
        b_len, _ = worker.write_mpnn_input_pdb(
            cif_p, mpnn_pdb, include_glycan_hetatm=True, include_ca_hetatm=False
        )
        mpnn_out = args.run_dir / "mpnn_out" / bb_id
        cmd = build_comp1_redesign_mpnn_cmd(
            mpnn_py=args.mpnn_py,
            pdb_path=mpnn_pdb,
            out_folder=mpnn_out,
            binder_len=b_len,
            seed=args.seed + idx,
            lig_ckpt=args.lig_mpnn_ckpt,
            sc_ckpt=args.sc_mpnn_ckpt,
            n_samples=args.n_seqs,
            temperature=args.temperature,
            pack_side_chains=not args.no_pack,
        )
        worker.run_cmd(cmd, cwd=args.mpnn_dir, env=mpnn_env, log_path=args.run_dir / "logs" / f"mpnn_{bb_id}.log")

        fa_path = mpnn_out / "seqs" / f"{bb_id}.fa"
        seqs = worker.parse_mpnn_clean_seqs(fa_path, binder_len=b_len)
        packed_pdbs = sorted((mpnn_out / "packed").glob(f"{bb_id}_packed_*.pdb")) if (mpnn_out / "packed").exists() else []
        packed_by_seq: dict[str, Path] = {}
        for ppdb in packed_pdbs:
            # Match packed PDB chain B sequence
            patoms = cc.parse_struct_heavy_atoms(ppdb)
            res_map: dict[int, str] = {}
            for a in patoms:
                if a["chain"] == "B" and int(a["resnum"]) not in res_map:
                    res_map[int(a["resnum"])] = worker.AA3_TO_1.get(str(a["comp"]).upper(), "X")
            pseq = "".join(res_map[k] for k in sorted(res_map))
            if pseq and pseq not in packed_by_seq:
                packed_by_seq[pseq] = ppdb

        for s_idx, srec in enumerate(seqs, start=1):
            seq = srec["sequence"]
            did = f"{bb_id}_rd{s_idx:02d}"
            proposals.validate_binder_seq(seq, did, exclude_aa="CP", forbid_sequon=True)
            ppdb = packed_by_seq.get(seq)
            clash_info = (
                score_packed_all_atom_sugar_clashes(ppdb)
                if ppdb is not None
                else {"packed_clash_22A": -1, "packed_clash_25A": -1, "packed_min_dist_sugar_A": -1.0}
            )
            rows.append(
                {
                    "cand_id": did,
                    "bb_id": bb_id,
                    "source_slot": bb_id,
                    "source_step": s_idx,
                    "sequence": seq,
                    "binder_len": int(b_len),
                    "hygiene_000": f"{seq.count('C')}/{seq.count('P')}/{proposals.sequon_count(seq)}",
                    "mpnn_conf": float(srec["mpnn_conf"]),
                    "w_count": seq.count("W"),
                    "y_count": seq.count("Y"),
                    "bsa_A2": sc_bb["bsa_A2"],
                    "bb_sugar_clash_25A": sc_bb["sugar_clash_25A"],
                    "full_bare_clash_atoms": sc_bb["full_bare_clash_atoms"],
                    "nonroot_sugars_hit": sc_bb["nonroot_sugars_hit"],
                    "packed_pdb": str(ppdb) if ppdb is not None else None,
                    **clash_info,
                }
            )

    # Sort: 0 packed <2.2A clashes first, 0 packed <2.5A next, then highest mpnn_conf
    rows.sort(
        key=lambda r: (
            0 if r["packed_clash_22A"] == 0 else (1 if r["packed_clash_22A"] < 0 else 2 + r["packed_clash_22A"]),
            r["packed_clash_25A"] if r["packed_clash_25A"] >= 0 else 999,
            -float(r["mpnn_conf"]),
        )
    )

    # Optional tmol relaxation on top_k packed designs
    if args.run_tmol and rows:
        relaxer = TmolRelaxer(
            python=args.tmol_python,
            device="cpu" if args.cpu else "cuda:0",
            repeats=1,
            scope="all",
            cartesian=True,
            on_fail="skip",
            timeout_s=180.0,
        )
        try:
            for r in rows[: args.top_k_af3]:
                if not r.get("packed_pdb"):
                    continue
                in_p = Path(r["packed_pdb"])
                out_p = args.run_dir / "tmol_relaxed" / f"{r['cand_id']}_tmol.cif"
                out_p.parent.mkdir(parents=True, exist_ok=True)
                meta = relaxer.relax(in_p, out_p)
                r["tmol_ok"] = int(bool(meta.get("ok") and out_p.exists()))
                r["tmol_E_after"] = meta.get("E_after")
                r["tmol_ca_rmsd"] = meta.get("ca_rmsd")
        finally:
            relaxer.close()

    completed_utc = _utc_now()
    summary = {
        "completed_utc": completed_utc,
        "elapsed_s": round(time.time() - t0_all, 1),
        "n_clean_designs": len(rows),
        "n_zero_clash22": sum(1 for r in rows if r["packed_clash_22A"] == 0),
        "bias_aa": REDESIGN_BIAS_AA,
        "designs": rows,
    }
    (args.run_dir / "comp1_redesign_ranked.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.run_dir / "af3_candidates.json").write_text(
        json.dumps({"candidates": rows[: args.top_k_af3]}, indent=2) + "\n", encoding="utf-8"
    )

    tsv_cols = [
        "cand_id", "bb_id", "binder_len", "hygiene_000", "mpnn_conf", "w_count", "y_count",
        "bsa_A2", "bb_sugar_clash_25A", "packed_clash_22A", "packed_clash_25A",
        "packed_min_dist_sugar_A", "full_bare_clash_atoms", "sequence",
    ]
    with (args.run_dir / "comp1_redesign_ranked.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=tsv_cols, delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in tsv_cols})

    (args.run_dir / ".done_wave12_comp1_redesign").write_text(completed_utc + "\n", encoding="utf-8")
    print(
        f"WAVE12_COMP1_REDESIGN_DONE elapsed_s={summary['elapsed_s']} "
        f"n_clean={len(rows)} n_zero_clash22={summary['n_zero_clash22']}",
        flush=True,
    )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 12 2-Min comp1 Gem LigandMPNN Redesign Helper.")
    ap.add_argument("--dry-check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--comp1-dir", type=Path, default=DEFAULT_COMP1_BB_DIR)
    ap.add_argument("--backbones", nargs="+", default=list(DEFAULT_BACKBONES))
    ap.add_argument("--n-seqs", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.15)
    ap.add_argument("--top-k-af3", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--no-pack", action="store_true")
    ap.add_argument("--run-tmol", action="store_true")
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--full-bare-cif", type=Path, default=DEFAULT_FULL_BARE_CIF)
    ap.add_argument("--mpnn-py", type=Path, default=DEFAULT_MPNN_PY)
    ap.add_argument("--mpnn-dir", type=Path, default=DEFAULT_MPNN_DIR)
    ap.add_argument("--lig-mpnn-ckpt", type=Path, default=DEFAULT_LIG_MPNN_CKPT)
    ap.add_argument("--sc-mpnn-ckpt", type=Path, default=DEFAULT_SC_MPNN_CKPT)
    ap.add_argument("--tmol-python", type=str, default=DEFAULT_TMOL_PYTHON)
    args = ap.parse_args()

    if not args.dry_check and not args.run:
        ap.error("Specify --dry-check or --run")

    if args.dry_check:
        rep = run_dry_check(args)
        print(json.dumps(rep, indent=2))
        return 0

    run_redesign(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
