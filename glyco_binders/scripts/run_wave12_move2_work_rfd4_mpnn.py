#!/usr/bin/env python3
"""Wave 12 Move 2: Native `work` A100-80GB RFD4-Proteina (bs=8) + MPNN + Backbone Gate + AF2 Bundle.

Generates and designs backbones natively on `work` A100-80GB (~15-20 min total at bs=8) using the
pre-installed `<DATA_ROOT>/miniforge3/envs/rfd4` (RFD4-Proteina v0.0.3 HF cache) and
`<DATA_ROOT>/pd/tools/LigandMPNN` + `<DATA_ROOT>/miniforge3/envs/mpnn`:

  - Track 2 DI (`di`):
      * Target CIF: `optionC_s4s5_549_726_a3g3f_m1.cif` (Sushi4-5 + A3G3F + M1 blocker)
      * 64 backbones (70-95 aa, target d_NC <= 12 A for DI, <= 22 A linear reserve)
      * SolubleMPNN (`solublempnn_v_48_020.pt`), 0 Cys / 0 Pro / 0 N-X-S/T sequon
      * Scored via `score_optionc_m2_backbone` + `FullBareStericMap(s4_range=(549, 632))`
  - Track 3 Single-Ca2+ (`ca2_M` + `ca2_L`):
      * Target CIFs: `optionC_ca2_armM_s4s5_549_726_a3g3f.cif` (32 BBs)
                   + `optionC_ca2_armL_s4s5_549_726_a3g3f.cif` (32 BBs) = 64 BBs (96-130 aa, 1AFB QPD)
      * LigandMPNN (`ligandmpnn_v_32_010_25.pt`) with BOTH
        `--ligand_mpnn_use_atom_context 1` AND `--ligand_mpnn_use_side_chain_context 1`,
        fixing the Ca2+-coordinating Q/D/E/N residues (`--fixed_residues`), retaining
        `HETATM CA` (element `CA` in PDB cols 77-78) + A3G3F/GAL sugar `HETATM` atoms,
        enforcing 0 Cys / 0 Pro / 0 sequon + no `poly-D/E` (`[DE]{4,}`) outside the fixed Ca2+ site.
      * Scored via `score_optionc_ca2_backbone(..., winner_gal=arm)` + `FullBareStericMap(s4_range=(549, 632))`

Always emits a Colab-ready `AF2 apo / 2x homodimer / AF2-Multimer M2` bundle under `<run_dir>/af2_bundle/`
AND optionally executes native `work` ColabDesign AF2 pre-filtering (`--run-local-af2`) using
`<DATA_ROOT>/miniforge3/envs/af2` + `<DATA_ROOT>/pd/weights/af2`.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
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

# Default native `work` tool & weight paths
DEFAULT_RFD4_GEN = Path("<DATA_ROOT>/miniforge3/envs/rfd4/bin/rfd4-generate")
DEFAULT_RFD4_DIR = Path("<DATA_ROOT>/pd/tools/rfd4_proteina")
DEFAULT_RFD4_DATA = Path("<DATA_ROOT>/pd/weights/rfd4_proteina/data_path")
DEFAULT_HF_HOME = Path("<DATA_ROOT>/hf_cache")
DEFAULT_MPNN_PY = Path("<DATA_ROOT>/miniforge3/envs/mpnn/bin/python")
DEFAULT_MPNN_DIR = Path("<DATA_ROOT>/pd/tools/LigandMPNN")
DEFAULT_SOL_MPNN_CKPT = Path("<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/solublempnn_v_48_020.pt")
DEFAULT_LIG_MPNN_CKPT = Path("<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_v_32_010_25.pt")
DEFAULT_AF2_PY = Path("<DATA_ROOT>/miniforge3/envs/af2/bin/python")
DEFAULT_AF2_PARAMS = Path("<DATA_ROOT>/pd/weights/af2")

DEFAULT_STAGE_C0_DIR = REPO_ROOT / "glyco_binders" / "inputs" / "wave11_optionC_stageC0"
DEFAULT_FULL_BARE_CIF = Path("<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_model.cif")
DEFAULT_LOCAL_FULL_BARE_CIF = REPO_ROOT / "colab" / "inputs" / "full_bare_model.cif"
DEFAULT_RUN_DIR = Path("<DATA_ROOT>/pd/runs/wave12_move2_work_rfd4_mpnn")

DEFAULT_DI_CIF_NAME = "optionC_s4s5_549_726_a3g3f_m1.cif"
DEFAULT_CA2_M_CIF_NAME = "optionC_ca2_armM_s4s5_549_726_a3g3f.cif"
DEFAULT_CA2_L_CIF_NAME = "optionC_ca2_armL_s4s5_549_726_a3g3f.cif"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[{_utc_now()}] [w12-move2] {msg}", flush=True)


def build_work_mpnn_cmd(
    track: str,
    *,
    mpnn_py: Path | str,
    pdb_path: Path | str,
    out_folder: Path | str,
    binder_len: int,
    seed: int,
    sol_ckpt: Path | str = DEFAULT_SOL_MPNN_CKPT,
    lig_ckpt: Path | str = DEFAULT_LIG_MPNN_CKPT,
    n_samples: int = 8,
    temperature: float = 0.15,
    fixed_positions_1based: list[int] | tuple[int, ...] = (),
) -> list[str]:
    """Build exact native `work` MPNN command reusing worker semantics with explicit checkpoint paths."""
    tr = str(track).strip().lower()
    cmd = worker.build_mpnn_cmd(
        tr,
        mpnn_py=mpnn_py,
        pdb_path=pdb_path,
        out_folder=out_folder,
        binder_len=binder_len,
        seed=seed,
        n_samples=n_samples,
        temperature=temperature,
        fixed_positions_1based=fixed_positions_1based,
    )
    if tr == "di":
        idx = cmd.index("--checkpoint_soluble_mpnn")
        cmd[idx + 1] = str(sol_ckpt)
        b_idx = cmd.index("--bias_AA")
        cmd[b_idx + 1] = "C:-100,P:-100,N:-2.5,A:-0.5"
    elif tr in ("ca2", "composite"):
        idx = cmd.index("--checkpoint_ligand_mpnn")
        cmd[idx + 1] = str(lig_ckpt)
        # Double-assert BOTH LigandMPNN context flags are explicitly enabled
        assert "--ligand_mpnn_use_atom_context" in cmd and cmd[cmd.index("--ligand_mpnn_use_atom_context") + 1] == "1"
        assert (
            "--ligand_mpnn_use_side_chain_context" in cmd
            and cmd[cmd.index("--ligand_mpnn_use_side_chain_context") + 1] == "1"
        )
    return cmd


def _resolve_stage_c0_cifs(stage_c0_dir: Path) -> dict[str, Path]:
    paths = {
        "di": stage_c0_dir / DEFAULT_DI_CIF_NAME,
        "ca2_M": stage_c0_dir / DEFAULT_CA2_M_CIF_NAME,
        "ca2_L": stage_c0_dir / DEFAULT_CA2_L_CIF_NAME,
    }
    for k, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing Stage C0 CIF for {k}: {p}")
    return paths


def _write_chain_a_pdb(cif_path: Path, out_pdb: Path) -> int:
    """Extract target Chain A from an Option C CIF to PDB for AF2-Multimer M2 screening."""
    atoms = cc.parse_struct_heavy_atoms(cif_path)
    a_atoms = [a for a in atoms if a["chain"] == "A"]
    res_old = sorted({int(a["resnum"]) for a in a_atoms})
    remap = {old: i for i, old in enumerate(res_old, start=1)}
    lines: list[str] = []
    serial = 1
    for old_r in res_old:
        for a in a_atoms:
            if int(a["resnum"]) != old_r:
                continue
            lines.append(
                cc.format_pdb_line(
                    serial=serial,
                    atom_name=a["atom"],
                    res_name=a["comp"],
                    chain_id="A",
                    res_seq=remap[old_r],
                    xyz=a["xyz"],
                    element=a["el"],
                    record="ATOM",
                )
            )
            serial += 1
    lines.append("END")
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(res_old)


def _load_generated_chains(cif_path: Path) -> tuple[structure.ChainAtoms, structure.ChainAtoms, dict[str, structure.ChainAtoms], np.ndarray | None, structure.ChainAtoms | None]:
    """Load target A, designed binder B, A3G3F glycans C..N, Ca2+ O xyz, and optional M1 blocker Z from an RFD4 CIF."""
    cx = structure.load_structure(cif_path, target_chain="A", binder_chain="B")
    t_ch = cx.all_chains["A"]
    b_ch = cx.all_chains["B"]
    gly_chains = {cid: ch for cid, ch in cx.glycan_chains.items() if cid in worker.A3G3F_CHAINS}
    ca_ch = cx.all_chains.get("O")
    ca_xyz = ca_ch.xyz if (ca_ch is not None and len(ca_ch.xyz) > 0) else None
    m1_ch = cx.all_chains.get("Z") or cx.all_chains.get("M")
    if m1_ch is not None and m1_ch.chain_id in worker.A3G3F_CHAINS:
        m1_ch = None
    return t_ch, b_ch, gly_chains, ca_xyz, m1_ch


def _score_generated_backbone(
    track: str,
    cif_path: Path,
    full_bare_map: structure.FullBareStericMap,
    *,
    ca2_arm: str = "M",
) -> dict[str, Any]:
    """Score one RFD4 generated backbone CIF using the audited Option C geometry scorers."""
    t_ch, b_ch, gly_chains, ca_xyz, m1_ch = _load_generated_chains(cif_path)
    if track == "di":
        a3_xyz = (
            np.vstack([g.xyz for g in gly_chains.values() if len(g.xyz) > 0])
            if gly_chains
            else np.zeros((0, 3), dtype=np.float64)
        )
        m1_empty = structure.ChainAtoms("Z", [], [], [], [], np.zeros((0, 3)), np.zeros((0,), dtype=np.int64))
        return optc.score_optionc_m2_backbone(
            b_ch, t_ch, m1_ch if m1_ch is not None else m1_empty, a3_xyz, full_bare_map=full_bare_map
        )
    if track == "ca2":
        return optc.score_optionc_ca2_backbone(
            b_ch, t_ch, gly_chains, ca_xyz, full_bare_map=full_bare_map, winner_gal=ca2_arm
        )
    raise ValueError(f"Unsupported Move 2 track: {track!r}")


def run_single_track(
    *,
    tag: str,
    track: str,
    target_cif: Path,
    n_designs: int,
    n_mpnn: int,
    top_k_seqs_per_bb: int,
    seed: int,
    batch_size: int,
    args: argparse.Namespace,
    full_bare_map: structure.FullBareStericMap,
    ca2_arm: str = "M",
) -> list[dict[str, Any]]:
    """Run one Move 2 track (`di`, `ca2_M`, `ca2_L`) with resumable `.done_<tag>` checkpoints."""
    tdir = args.run_dir / f"track_{tag}"
    tdir.mkdir(parents=True, exist_ok=True)
    done_marker = tdir / f".done_{tag}"
    track_json = tdir / f"track_{tag}_designs.json"
    if done_marker.exists() and track_json.exists() and not args.force:
        log(f"[{tag}] Resuming from completed checkpoint {done_marker}")
        cached_rows = json.loads(track_json.read_text(encoding="utf-8"))
        if track == "di":
            # W11-39: Re-classify cached DI geometries against live STAGE_C1_THRESHOLDS without rerunning RFD4!
            changed = False
            for r in cached_rows:
                g = r.get("geom")
                if isinstance(g, dict):
                    new_mode = optc.classify_di_geom_pass_mode(g)
                    new_pass = new_mode != "reject"
                    if r.get("geom_pass_mode") != new_mode or bool(r.get("geom_pass")) != new_pass:
                        g["pass_mode"] = new_mode
                        r["geom_pass_mode"] = new_mode
                        r["geom_pass"] = new_pass
                        changed = True
            if changed:
                track_json.write_text(json.dumps(cached_rows, indent=2) + "\n", encoding="utf-8")
                n_p = sum(1 for r in cached_rows if r["geom_pass"])
                log(f"[{tag}] W11-39 re-scored cached DI rows: {n_p}/{len(cached_rows)} geom_pass")
        return cached_rows

    # Stage 1: RFD4-Proteina backbone generation (bs=8 on 80GB A100 with automatic OOM backoff)
    gen_dir = tdir / "gen_rfd4"
    gen_dir.mkdir(parents=True, exist_ok=True)
    rfd4_done = tdir / ".done_rfd4"
    spec_yaml = tdir / f"spec_{tag}.yaml"
    spec_yaml.write_text(f"w12_{tag}:\n  input: {target_cif}\n  input_as_annotated_cif: true\n", encoding="utf-8")

    if not rfd4_done.exists() or args.force:
        vram_gb = worker.detect_gpu_vram_gb()
        bs_ladder = tuple(b for b in worker.select_rfd4_batch_ladder(max(vram_gb, 80.0 if batch_size >= 8 else vram_gb)) if b <= batch_size) or (batch_size, 4, 2, 1)
        rfd4_env = {
            "DATA_PATH": str(args.rfd4_data),
            "HF_HOME": str(args.hf_home),
            "HF_HUB_CACHE": str(args.hf_home / "hub"),
            "HF_HUB_OFFLINE": "1",
            "WANDB_MODE": "disabled",
            "ALLOW_BIOTITE_CCD": "True",
        }
        for idx_bs, bs in enumerate(bs_ladder):
            try:
                cmd = worker.build_rfd4_cmd(
                    rfd4_gen=args.rfd4_gen,
                    spec_yaml=spec_yaml,
                    num_replicates=n_designs,
                    batch_size=bs,
                    seed=seed,
                    run_name=f"w12_{tag}",
                    out_dir=gen_dir,
                )
                log(f"[{tag}] RFD4-Proteina: n={n_designs}, bs={bs} (vram={vram_gb:.1f}GB, ladder={bs_ladder}), seed={seed}")
                worker.run_cmd(cmd, cwd=args.rfd4_dir, env=rfd4_env, log_path=tdir / f"rfd4_{tag}_bs{bs}.log")
                break
            except RuntimeError as exc:
                if bs == bs_ladder[-1] or "memory" not in str(exc).lower():
                    raise
                log(f"[{tag}] RFD4 OOM at bs={bs}; backing off to bs={bs_ladder[idx_bs + 1]}")
        rfd4_done.write_text(_utc_now() + "\n", encoding="utf-8")

    cifs = sorted((gen_dir / "inference_samples").rglob("*_generated.cif")) if (gen_dir / "inference_samples").exists() else []
    log(f"[{tag}] Collected {len(cifs)} RFD4 backbones; scoring geometry + running MPNN...")

    bb_out_dir = args.run_dir / "backbones" / tag
    bb_out_dir.mkdir(parents=True, exist_ok=True)
    include_gly = track == "ca2"
    include_ca = track == "ca2"
    rows: list[dict[str, Any]] = []

    for idx, cif_p in enumerate(cifs, start=1):
        bb_id = f"w12_{tag}_{idx:03d}"
        saved_cif = bb_out_dir / f"{bb_id}.cif"
        shutil.copy2(cif_p, saved_cif)

        geom = _score_generated_backbone(track, saved_cif, full_bare_map, ca2_arm=ca2_arm)
        mpnn_pdb = tdir / "mpnn_in" / f"{bb_id}.pdb"
        b_len, fixed_pos = worker.write_mpnn_input_pdb(
            saved_cif, mpnn_pdb, include_glycan_hetatm=include_gly, include_ca_hetatm=include_ca
        )
        # On Track 3 Ca2+, enforce that HETATM CA (cols 77-78) and GAL sugar HETATM atoms survived into MPNN input
        if track == "ca2":
            pdb_lines = mpnn_pdb.read_text(encoding="utf-8").splitlines()
            has_ca_el = any(ln.startswith("HETATM") and len(ln) >= 78 and ln[76:78].strip() == "CA" for ln in pdb_lines)
            has_gal = any(ln.startswith("HETATM") and ln[17:20].strip() == "GAL" for ln in pdb_lines)
            if not has_ca_el or not has_gal:
                log(f"[{tag}] WARNING {bb_id}: mpnn_pdb missing CA={has_ca_el} or GAL={has_gal}; skipping MPNN")
                continue

        mpnn_out = tdir / "mpnn_out" / bb_id
        mpnn_cmd = build_work_mpnn_cmd(
            track,
            mpnn_py=args.mpnn_py,
            pdb_path=mpnn_pdb,
            out_folder=mpnn_out,
            binder_len=b_len,
            seed=seed + idx,
            sol_ckpt=args.sol_mpnn_ckpt,
            lig_ckpt=args.lig_mpnn_ckpt,
            n_samples=n_mpnn,
            fixed_positions_1based=fixed_pos,
        )
        worker.run_cmd(mpnn_cmd, cwd=args.mpnn_dir, env={"OMP_NUM_THREADS": "4"}, log_path=tdir / f"mpnn_{bb_id}.log")
        seqs = worker.parse_mpnn_clean_seqs(mpnn_out / "seqs" / f"{bb_id}.fa", binder_len=b_len)
        if track == "ca2":
            seqs = [s for s in seqs if not worker.has_poly_de_outside_site(s["sequence"], fixed_pos)]

        for s_idx, srec in enumerate(seqs[:top_k_seqs_per_bb], start=1):
            seq = srec["sequence"]
            proposals.validate_binder_seq(seq, f"{bb_id}_m{s_idx:02d}", exclude_aa="CP", forbid_sequon=True)
            rows.append(
                {
                    "design_id": f"{bb_id}_m{s_idx:02d}",
                    "bb_id": bb_id,
                    "track": track,
                    "tag": tag,
                    "ca2_arm": ca2_arm if track == "ca2" else "",
                    "sequence": seq,
                    "binder_len": int(b_len),
                    "hygiene_000": f"{seq.count('C')}/{seq.count('P')}/{proposals.sequon_count(seq)}",
                    "mpnn_conf": float(srec["mpnn_conf"]),
                    "fixed_ca2_positions": list(fixed_pos),
                    "poly_de_outside_site": False,
                    "backbone_cif": str(saved_cif),
                    "geom": geom,
                    "geom_pass_mode": str(geom["pass_mode"]),
                    "geom_pass": str(geom["pass_mode"]) != "reject",
                }
            )

    track_json.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    done_marker.write_text(_utc_now() + "\n", encoding="utf-8")
    n_pass = sum(1 for r in rows if r["geom_pass"])
    log(f"[{tag}] DONE: {len(cifs)} BBs -> {len(rows)} clean 0/0/0 designs ({n_pass} geom_pass)")
    return rows


def build_colab_af2_bundle(
    rows: list[dict[str, Any]],
    *,
    di_target_cif: Path,
    bundle_dir: Path,
    include_all_clean_if_few: bool = True,
) -> dict[str, Any]:
    """Emit a self-contained Colab-ready AF2 apo / 2x homodimer / AF2-Multimer M2 screening bundle."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    bb_dir = bundle_dir / "backbones"
    bb_dir.mkdir(parents=True, exist_ok=True)

    target_pdb = bundle_dir / "target_s4s5_chainA.pdb"
    target_len = _write_chain_a_pdb(di_target_cif, target_pdb)

    selected = [r for r in rows if r["geom_pass"]]
    if include_all_clean_if_few and not selected:
        selected = list(rows)

    af2_jobs: list[dict[str, Any]] = []
    for r in selected:
        src_cif = Path(r["backbone_cif"])
        dst_cif = bb_dir / src_cif.name
        if src_cif.exists() and not dst_cif.exists():
            shutil.copy2(src_cif, dst_cif)
        af2_jobs.append(
            {
                "design_id": r["design_id"],
                "track": r["track"],
                "tag": r["tag"],
                "ca2_arm": r["ca2_arm"],
                "geom_pass_mode": r["geom_pass_mode"],
                "sequence": r["sequence"],
                "binder_len": r["binder_len"],
                "hygiene_000": r["hygiene_000"],
                "mpnn_conf": r["mpnn_conf"],
                "fixed_ca2_positions": r["fixed_ca2_positions"],
                "bb_cif": str(dst_cif),
                "cif_path": str(dst_cif),
                "rel_cif": f"backbones/{dst_cif.name}",
            }
        )

    manifest = {
        "created_utc": _utc_now(),
        "n_total_clean_designs": len(rows),
        "n_geom_pass_designs": sum(1 for r in rows if r["geom_pass"]),
        "n_bundle_jobs": len(af2_jobs),
        "di_target_pdb": str(target_pdb),
        "di_target_len": int(target_len),
        "af2_gates": {
            "apo_plddt_min": 88.0,
            "apo_ca_rmsd_max_A": 1.2,
            "homodimer_iptm_max": 0.25,
            "di_m2_multimer_iptm_min": 0.70,
            "di_m2_multimer_pae_max_A": 6.0,
        },
        "by_tag": {
            tag: sum(1 for j in af2_jobs if j["tag"] == tag)
            for tag in sorted({j["tag"] for j in af2_jobs})
        },
    }
    (bundle_dir / "af2_jobs.json").write_text(json.dumps(af2_jobs, indent=2) + "\n", encoding="utf-8")
    (bundle_dir / "af2_bundle_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def run_dry_check(args: argparse.Namespace) -> dict[str, Any]:
    """Strict zero-GPU preflight check verifying Stage C0 CIFs, RFD4/MPNN commands, Ca2+ PDB context, and FullBare map."""
    cifs = _resolve_stage_c0_cifs(args.stage_c0_dir)
    fb_cif = args.full_bare_cif if args.full_bare_cif.exists() else DEFAULT_LOCAL_FULL_BARE_CIF
    if not fb_cif.exists():
        raise FileNotFoundError(f"full_bare_model.cif not found at {args.full_bare_cif} or {DEFAULT_LOCAL_FULL_BARE_CIF}")

    # 1. Verify FullBareStericMap loads cleanly with s4_range=(549, 632)
    smap = structure.load_full_bare_steric_map(
        fb_cif, s4_range=optc.S4_ALIGN_RANGE, exclude_ranges=((549, 726),)
    )
    assert len(smap.domain_heavy_xyz) > 5000

    # 2. Inspect all 3 Stage C0 CIFs for expected chains & Ca2+/GAL atoms
    cif_info: dict[str, Any] = {}
    for tag, cp in cifs.items():
        atoms = cc.parse_struct_heavy_atoms(cp)
        chains = sorted({a["chain"] for a in atoms})
        assert "A" in chains, f"{tag} CIF missing chain A"
        gly_present = sorted(c for c in chains if c in worker.A3G3F_CHAINS)
        assert len(gly_present) == 12, f"{tag} expected 12 A3G3F chains, got {len(gly_present)}"
        has_ca = any(a["chain"] == "O" and str(a["el"]).upper() == "CA" for a in atoms)
        if tag.startswith("ca2_"):
            assert has_ca, f"{tag} CIF missing Ca2+ ion (Chain O, el=CA)"
        cif_info[tag] = {"path": str(cp), "n_atoms": len(atoms), "n_glycan_chains": len(gly_present), "has_ca2": has_ca}

    # 3. Verify RFD4 commands at bs=8 for Track 2 DI (64 BBs) + Track 3 Ca2+ (32 M + 32 L)
    rfd4_di = worker.build_rfd4_cmd(
        rfd4_gen=args.rfd4_gen, spec_yaml="/tmp/spec_di.yaml",
        num_replicates=args.n_di, batch_size=args.batch_size, seed=args.seed,
        run_name="w12_di", out_dir="/tmp/gen_di",
    )
    rfd4_ca2_m = worker.build_rfd4_cmd(
        rfd4_gen=args.rfd4_gen, spec_yaml="/tmp/spec_ca2_M.yaml",
        num_replicates=args.n_ca2_m, batch_size=args.batch_size, seed=args.seed + 1000,
        run_name="w12_ca2_M", out_dir="/tmp/gen_ca2_M",
    )
    assert f"num_replicates={args.n_di}" in rfd4_di and f"batch_size={min(args.batch_size, args.n_di)}" in rfd4_di
    assert f"num_replicates={args.n_ca2_m}" in rfd4_ca2_m

    # 4. Verify MPNN commands: SolubleMPNN on DI; LigandMPNN with BOTH context flags + fixed_residues on Ca2+
    mpnn_di = build_work_mpnn_cmd(
        "di", mpnn_py=args.mpnn_py, pdb_path="/tmp/di.pdb", out_folder="/tmp/out_di",
        binder_len=85, seed=args.seed, sol_ckpt=args.sol_mpnn_ckpt, lig_ckpt=args.lig_mpnn_ckpt,
    )
    mpnn_ca2 = build_work_mpnn_cmd(
        "ca2", mpnn_py=args.mpnn_py, pdb_path="/tmp/ca2.pdb", out_folder="/tmp/out_ca2",
        binder_len=112, seed=args.seed + 1, sol_ckpt=args.sol_mpnn_ckpt, lig_ckpt=args.lig_mpnn_ckpt,
        fixed_positions_1based=[41, 43, 68, 70, 72],
    )
    assert mpnn_di[mpnn_di.index("--model_type") + 1] == "soluble_mpnn"
    assert mpnn_di[mpnn_di.index("--omit_AA") + 1] == "CP"
    assert mpnn_di[mpnn_di.index("--bias_AA") + 1] == "C:-100,P:-100,N:-2.5,A:-0.5"
    assert mpnn_ca2[mpnn_ca2.index("--model_type") + 1] == "ligand_mpnn"
    assert mpnn_ca2[mpnn_ca2.index("--ligand_mpnn_use_atom_context") + 1] == "1"
    assert mpnn_ca2[mpnn_ca2.index("--ligand_mpnn_use_side_chain_context") + 1] == "1"
    assert "--fixed_residues" in mpnn_ca2 and "B41 B43 B68 B70 B72" in mpnn_ca2

    # 5. Verify Ca2+ PDB formatting retains HETATM CA (cols 77-78 == 'CA') + GAL HETATM
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        tmp_pdb = Path(td) / "test_ca2_m.pdb"
        # Use Arm M CIF directly to verify HETATM CA & GAL survival
        worker.write_mpnn_input_pdb(cifs["ca2_M"], tmp_pdb, include_glycan_hetatm=True, include_ca_hetatm=True)
        plines = tmp_pdb.read_text(encoding="utf-8").splitlines()
        ca_lines = [ln for ln in plines if ln.startswith("HETATM") and len(ln) >= 78 and ln[76:78].strip() == "CA"]
        gal_lines = [ln for ln in plines if ln.startswith("HETATM") and ln[17:20].strip() == "GAL"]
        assert len(ca_lines) >= 1, "write_mpnn_input_pdb dropped HETATM CA element col 77-78!"
        assert len(gal_lines) >= 10, "write_mpnn_input_pdb dropped GAL HETATM atoms!"

    # 6. Verify hygiene + poly-D/E filter
    assert worker.is_hygiene_000("ADEFGHIKLMNQRTVWY")
    assert not worker.is_hygiene_000("CDEFGHIKLMNQRTVWY")
    assert not worker.is_hygiene_000("PDEFGHIKLMNQRTVWY")
    assert not worker.is_hygiene_000("ANSTGHIKLMNQRTVWY")
    assert worker.has_poly_de_outside_site("AAAADEEEAAAA", fixed_positions_1based=[])
    assert not worker.has_poly_de_outside_site("AAAADEEEAAAA", fixed_positions_1based=[5, 6, 7, 8])

    # 7. Check native tool paths presence (informational on <CONTROL_HOST>, required on work --run)
    tools_present = {
        "rfd4_gen": args.rfd4_gen.exists(),
        "rfd4_dir": args.rfd4_dir.exists(),
        "rfd4_data": args.rfd4_data.exists(),
        "mpnn_py": args.mpnn_py.exists(),
        "mpnn_dir": args.mpnn_dir.exists(),
        "sol_mpnn_ckpt": args.sol_mpnn_ckpt.exists(),
        "lig_mpnn_ckpt": args.lig_mpnn_ckpt.exists(),
        "af2_py": args.af2_py.exists(),
        "af2_params_ptm": (args.af2_params / "params" / "params_model_1_ptm.npz").exists()
        or (args.af2_params / "params_model_1_ptm.npz").exists(),
        "af2_params_multimer_v3": (args.af2_params / "params" / "params_model_1_multimer_v3.npz").exists()
        or (args.af2_params / "params_model_1_multimer_v3.npz").exists(),
    }

    return {
        "status": "WAVE12_MOVE2_DRY_CHECK_PASS",
        "tracks": {
            "di": {"n_bbs": args.n_di, "len_range": [70, 95], "d_nc_di_max_A": 12.0, "mpnn": "soluble_mpnn"},
            "ca2_M": {"n_bbs": args.n_ca2_m, "len_range": [96, 130], "arm": "M", "mpnn": "ligand_mpnn+atom+sidechain"},
            "ca2_L": {"n_bbs": args.n_ca2_l, "len_range": [96, 130], "arm": "L", "mpnn": "ligand_mpnn+atom+sidechain"},
        },
        "batch_size": args.batch_size,
        "full_bare_domain_atoms": len(smap.domain_heavy_xyz),
        "full_bare_s4_range": list(optc.S4_ALIGN_RANGE),
        "stage_c0_cifs": cif_info,
        "ca2_pdb_hetatm_ca_cols77_78_ok": True,
        "tools_present_on_host": tools_present,
    }


def run_move2(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Wave 12 Move 2 on work A100-80GB."""
    t0_all = time.time()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    cifs = _resolve_stage_c0_cifs(args.stage_c0_dir)
    fb_cif = args.full_bare_cif if args.full_bare_cif.exists() else DEFAULT_LOCAL_FULL_BARE_CIF
    smap = structure.load_full_bare_steric_map(
        fb_cif, s4_range=optc.S4_ALIGN_RANGE, exclude_ranges=((549, 726),)
    )

    all_rows: list[dict[str, Any]] = []
    if args.track in ("all", "di"):
        all_rows.extend(
            run_single_track(
                tag="di", track="di", target_cif=cifs["di"],
                n_designs=args.n_di, n_mpnn=args.n_mpnn, top_k_seqs_per_bb=args.top_k_per_bb,
                seed=args.seed, batch_size=args.batch_size, args=args, full_bare_map=smap,
            )
        )
    if args.track in ("all", "ca2", "ca2_M"):
        all_rows.extend(
            run_single_track(
                tag="ca2_M", track="ca2", target_cif=cifs["ca2_M"],
                n_designs=args.n_ca2_m, n_mpnn=args.n_mpnn, top_k_seqs_per_bb=args.top_k_per_bb,
                seed=args.seed + 1000, batch_size=args.batch_size, args=args, full_bare_map=smap, ca2_arm="M",
            )
        )
    if args.track in ("all", "ca2", "ca2_L"):
        all_rows.extend(
            run_single_track(
                tag="ca2_L", track="ca2", target_cif=cifs["ca2_L"],
                n_designs=args.n_ca2_l, n_mpnn=args.n_mpnn, top_k_seqs_per_bb=args.top_k_per_bb,
                seed=args.seed + 2000, batch_size=args.batch_size, args=args, full_bare_map=smap, ca2_arm="L",
            )
        )

    bundle_dir = args.run_dir / "af2_bundle"
    bundle_manifest = build_colab_af2_bundle(all_rows, di_target_cif=cifs["di"], bundle_dir=bundle_dir)

    # Optional native `work` AF2 apo / 2x homodimer / AF2-Multimer M2 screening
    af2_summary: dict[str, Any] = {"executed_locally": False}
    if args.run_local_af2 and bundle_manifest["n_bundle_jobs"] > 0:
        log(f"Running native work ColabDesign AF2 screening on {bundle_manifest['n_bundle_jobs']} bundle designs...")
        af2_jobs = json.loads((bundle_dir / "af2_jobs.json").read_text(encoding="utf-8"))
        af2_work = args.run_dir / "local_af2"
        apo_res = worker.run_open_af2_apo_batch(
            args.af2_py, args.af2_params, af2_jobs, af2_work / "apo", af2_work / "af2_apo.log"
        )
        apo_pass_jobs = [
            j for j in af2_jobs
            if float(apo_res.get(j["design_id"], {}).get("apo_plddt", 0.0)) >= 88.0
            and float(apo_res.get(j["design_id"], {}).get("apo_ca_rmsd", 99.0)) <= 1.2
        ]
        hd_res = worker.run_open_af2_homodimer_batch(
            args.af2_py, args.af2_params, apo_pass_jobs, af2_work / "homodimer", af2_work / "af2_hd.log", hd_iptm_max=0.25
        )
        di_hd_pass = [
            j for j in apo_pass_jobs
            if j["track"] == "di" and bool(hd_res.get(j["design_id"], {}).get("hd_pass", False))
        ]
        m2_res = worker.run_open_af2_multimer_m2_batch(
            args.af2_py, args.af2_params,
            Path(bundle_manifest["di_target_pdb"]), int(bundle_manifest["di_target_len"]),
            di_hd_pass, af2_work / "m2_multimer", af2_work / "af2_m2.log",
            m2_iptm_min=0.70, m2_pae_max=6.0,
        )
        for r in all_rows:
            did = r["design_id"]
            if did in apo_res:
                r.update(apo_res[did])
            if did in hd_res:
                r.update(hd_res[did])
            if did in m2_res:
                r.update(m2_res[did])
        af2_summary = {
            "executed_locally": True,
            "n_apo_evaluated": len(apo_res),
            "n_apo_pass": len(apo_pass_jobs),
            "n_hd_pass": sum(1 for v in hd_res.values() if v.get("hd_pass")),
            "n_di_m2_multimer_pass": sum(1 for v in m2_res.values() if v.get("m2_multimer_pass")),
        }

    completed_utc = _utc_now()
    summary = {
        "completed_utc": completed_utc,
        "elapsed_s": round(time.time() - t0_all, 1),
        "n_designs_total": len(all_rows),
        "n_geom_pass_total": sum(1 for r in all_rows if r["geom_pass"]),
        "by_tag_geom_pass": {
            tag: sum(1 for r in all_rows if r["tag"] == tag and r["geom_pass"])
            for tag in sorted({r["tag"] for r in all_rows})
        },
        "af2_bundle_manifest": bundle_manifest,
        "local_af2_summary": af2_summary,
        "designs": all_rows,
    }
    (args.run_dir / "wave12_move2_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    tsv_cols = [
        "design_id", "bb_id", "track", "tag", "ca2_arm", "binder_len", "hygiene_000",
        "mpnn_conf", "geom_pass_mode", "geom_pass", "apo_plddt", "apo_ca_rmsd",
        "hd_iptm", "hd_pass", "m2_iptm", "m2_pae", "m2_multimer_pass", "sequence",
    ]
    with (args.run_dir / "wave12_move2_summary.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=tsv_cols, delimiter="\t")
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r.get(k, "") for k in tsv_cols})

    (args.run_dir / ".done_wave12_move2_work_rfd4_mpnn").write_text(completed_utc + "\n", encoding="utf-8")
    log(f"WAVE12_MOVE2_DONE elapsed_s={summary['elapsed_s']} n_total={len(all_rows)} n_geom_pass={summary['n_geom_pass_total']}")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 12 Move 2: work A100-80GB RFD4 (bs=8) + MPNN + AF2 bundle.")
    ap.add_argument("--dry-check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--track", choices=("all", "di", "ca2", "ca2_M", "ca2_L"), default="all")
    ap.add_argument("--n-di", type=int, default=64)
    ap.add_argument("--n-ca2-m", type=int, default=32)
    ap.add_argument("--n-ca2-l", type=int, default=32)
    ap.add_argument("--n-mpnn", type=int, default=8)
    ap.add_argument("--top-k-per-bb", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--run-local-af2", action="store_true")
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--stage-c0-dir", type=Path, default=DEFAULT_STAGE_C0_DIR)
    ap.add_argument("--full-bare-cif", type=Path, default=DEFAULT_FULL_BARE_CIF)
    ap.add_argument("--rfd4-gen", type=Path, default=DEFAULT_RFD4_GEN)
    ap.add_argument("--rfd4-dir", type=Path, default=DEFAULT_RFD4_DIR)
    ap.add_argument("--rfd4-data", type=Path, default=DEFAULT_RFD4_DATA)
    ap.add_argument("--hf-home", type=Path, default=DEFAULT_HF_HOME)
    ap.add_argument("--mpnn-py", type=Path, default=DEFAULT_MPNN_PY)
    ap.add_argument("--mpnn-dir", type=Path, default=DEFAULT_MPNN_DIR)
    ap.add_argument("--sol-mpnn-ckpt", type=Path, default=DEFAULT_SOL_MPNN_CKPT)
    ap.add_argument("--lig-mpnn-ckpt", type=Path, default=DEFAULT_LIG_MPNN_CKPT)
    ap.add_argument("--af2-py", "--af2-python", dest="af2_py", type=Path, default=DEFAULT_AF2_PY)
    ap.add_argument("--af2-params", type=Path, default=DEFAULT_AF2_PARAMS)
    args = ap.parse_args()

    if not args.dry_check and not args.run:
        ap.error("Specify --dry-check or --run")

    if args.dry_check:
        rep = run_dry_check(args)
        print(json.dumps(rep, indent=2))
        return 0

    run_move2(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
