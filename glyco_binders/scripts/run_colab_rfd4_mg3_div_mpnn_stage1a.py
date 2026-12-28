#!/usr/bin/env python3
"""Run SolubleMPNN (2 seqs/bb, intact S3-S6) + 0-GPU prefilter on completed Colab RFD4 shards
(`rfd4_colab_mg3_*`) and enqueue top <=32 unique passing monomers as 2x16 Stage 1A Apo 1x shards."""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

_THIS_FILE = Path(__file__).resolve()
GLYCO_SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else GLYCO_SCRIPTS_DIR
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(HALL_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import structure  # noqa: E402
import colab_pool_manager as cpm  # noqa: E402
import run_fixed_head_trimer_design as fht  # noqa: E402
import run_mini_gal3_div_75_120 as mg3div  # noqa: E402
import run_mini_gal3_v2 as mg3v2  # noqa: E402
import run_wave15_multivalent_s4lock as w15  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402

DEFAULT_DIV_DIR: Path = mg3div.DEFAULT_OUT_DIR
DEFAULT_STAGE1_SUBDIR: str = "colab_rfd4_stage1"
DEFAULT_QUEUE_DIR: Path = mg3div.DEFAULT_QUEUE_DIR
DEFAULT_REF_CIF: Path = mg3div.DEFAULT_REF_CIF
DEFAULT_1KJL_PDB: Path = mg3div.DEFAULT_1KJL_PDB
DEFAULT_GAL3_MSA_JSON: Path = mg3div.DEFAULT_GAL3_MSA_JSON

STAGE1A_WATERFALL: tuple[str, ...] = ("A100", "L4")
STAGE1A_PRIORITY: str = "high"
STAGE1A_MAX_TOTAL: int = 32
STAGE1A_N_SHARDS: int = 2

SHARD_BIN_MAP: dict[str, str] = {
    "rfd4_colab_mg3_75_90_s01": "colab_75_90",
    "rfd4_colab_mg3_90_105_s01": "colab_90_105",
    "rfd4_colab_mg3_105_120_s01": "colab_105_120",
    "rfd4_colab_mg3_75_120_s02": "colab_75_120",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: Any, *, indent: int = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(payload, indent=indent, default=str) + "\n" if indent else json.dumps(payload, separators=(",", ":"), default=str) + "\n"
    path.write_text(txt, encoding="utf-8")
    return path


def _write_tsv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fieldnames), delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: "" if r.get(k) is None else r.get(k) for k in fieldnames})
    return path


def discover_completed_colab_rfd4_shards(div_dir: Path = DEFAULT_DIV_DIR) -> list[dict[str, Any]]:
    """Return completed `rfd4_colab_mg3_*` shard records with sorted `*_generated.cif` paths."""
    rfd4_out_root = Path(div_dir) / "colab_rfd4_out"
    if not rfd4_out_root.exists():
        return []
    shards: list[dict[str, Any]] = []
    for sd in sorted(rfd4_out_root.glob("rfd4_colab_mg3_*")):
        if not sd.is_dir():
            continue
        cifs = sorted((sd / "inference_samples").glob("*/*_generated.cif"))
        done_marker = sd / f".done_{sd.name}"
        summary_json = sd / "rfd4_job_summary.json"
        if not cifs:
            continue
        if not (done_marker.exists() or summary_json.exists()):
            continue
        shards.append(
            {
                "shard_id": sd.name,
                "bin_id": SHARD_BIN_MAP.get(sd.name, sd.name),
                "shard_dir": str(sd),
                "cifs": cifs,
            }
        )
    return shards


def evaluate_colab_div_candidate(
    *,
    cand_id: str,
    bin_id: str,
    bb_id: str,
    seq_source: str,
    struct_path: Path,
    g88_ca: np.ndarray,
    pdb_1kjl: Path = DEFAULT_1KJL_PDB,
    len_range: tuple[int, int] = (75, 120),
    mpnn_score: float | None = None,
    mpnn_conf: float | None = None,
) -> dict[str, Any]:
    """Run 0-GPU prefilter (0 Cys / 0 de novo Pro / 0 sequon, S3-S6 intact, 75-120 aa, 0 clash, packing)."""
    cx = structure.load_structure(
        struct_path, target_chain="A", binder_chain="B", glycan_chain_ids=w15.A3G3F_CHAIN_IDS
    )
    b_ch = cx.all_chains["B"]
    seq = "".join(w16.AA3_TO_1.get(str(rn).strip().upper(), "X") for rn in b_ch.resnames)
    lo_len, hi_len = int(len_range[0]), int(len_range[1])

    reasons: list[str] = []
    hyg = {"n_cys": seq.count("C"), "n_pro_de_novo": -1, "n_sequons": -1}
    try:
        meta = mg3v2.verify_v2_wt_motif_in_seq(seq, label=cand_id)
        hyg = meta["hygiene"]
    except Exception as exc:
        reasons.append(f"motif_or_hygiene:{exc}")

    if not (lo_len <= len(seq) <= hi_len):
        reasons.append(f"len={len(seq)}!=[{lo_len},{hi_len}]")

    cas = b_ch.ca_coords()
    ca_dists = [float(np.linalg.norm(cas[i + 1] - cas[i])) for i in range(len(cas) - 1)]
    ca_min = min(ca_dists) if ca_dists else 0.0
    ca_max = max(ca_dists) if ca_dists else 99.9
    if ca_min < 3.5 or ca_max > 4.1:
        reasons.append(f"ca_ca={ca_min:.2f}..{ca_max:.2f}")

    c_term_to_g88 = float(np.linalg.norm(cas[-1] - np.asarray(g88_ca, dtype=np.float64))) if len(cas) else 99.9

    s36_idx0 = seq.find(mg3v2.GAL3_V2_WT_C173S_SEQ)
    if s36_idx0 >= 0:
        des_mask = (b_ch.atom_res < s36_idx0) | (b_ch.atom_res >= s36_idx0 + mg3v2.GAL3_V2_LEN)
        b_check_xyz = b_ch.xyz[des_mask]
    else:
        b_check_xyz = b_ch.xyz
    env_parts = [cx.all_chains[c].xyz for c in ("A", "C", "D", "Q", "R", "S") if c in cx.all_chains]
    env_parts.extend(cx.all_chains[g].xyz for g in w15.A3G3F_CHAIN_IDS if g in cx.all_chains)
    clashes_env = 0
    if env_parts and len(b_check_xyz) > 0:
        env_xyz = np.vstack(env_parts)
        clashes_env = int(np.sum(np.linalg.norm(b_check_xyz[:, None, :] - env_xyz[None, :, :], axis=-1) < 2.2))
    if clashes_env > 0:
        reasons.append(f"clash_env={clashes_env}")

    try:
        pack = mg3v2.evaluate_v2_stage1_packing(struct_path, chain_id="B", pdb_1kjl=pdb_1kjl)
    except Exception as exc:
        pack = {"packing_pass": False, "reject_reasons": [f"pack_err:{exc}"]}

    if not pack.get("packing_pass"):
        n_bh = int(pack.get("n_backing_helices") or 0)
        ss_f = float(pack.get("designed_ss_frac") or 0.0)
        if n_bh < 2:
            reasons.append(f"n_backing_helices={n_bh}<2")
        if ss_f < 0.55:
            reasons.append(f"designed_ss_frac={ss_f:.2f}<0.55")

    return {
        "cand_id": cand_id,
        "bin_id": bin_id,
        "bb_id": bb_id,
        "seq_source": seq_source,
        "prefilter_pass": len(reasons) == 0,
        "packing_pass": bool(pack.get("packing_pass")),
        "seq_len": len(seq),
        "n_cys": hyg.get("n_cys", 0),
        "n_denovo_pro": hyg.get("n_pro_de_novo", 0),
        "n_sequons": hyg.get("n_sequons", 0),
        "mpnn_score": round(float(mpnn_score), 4) if mpnn_score is not None else "",
        "mpnn_conf": round(float(mpnn_conf), 4) if mpnn_conf is not None else "",
        "n_backing_helices": pack.get("n_backing_helices", 0),
        "designed_ss_frac": pack.get("designed_ss_frac", 0.0),
        "helix_frac_designed": pack.get("helix_frac_designed", 0.0),
        "rg_norm": pack.get("rg_norm", 0.0),
        "n_buried_hyd_core": pack.get("n_buried_hyd_core", 0),
        "hyd_core_frac": pack.get("hyd_core_frac", 0.0),
        "sheet_to_helix_hyd_contacts": pack.get("sheet_to_helix_hyd_contacts", 0),
        "exposed_hyd_patch_frac": pack.get("exposed_hyd_patch_frac", 0.0),
        "c_term_to_g88_A": round(c_term_to_g88, 2),
        "ca_ca_min_A": round(ca_min, 3),
        "ca_ca_max_A": round(ca_max, 3),
        "clashes_env_22A": clashes_env,
        "sequence": seq,
        "reject_reasons": "; ".join(reasons + list(pack.get("reject_reasons") or [])),
    }


def run_colab_rfd4_mpnn_and_prefilter_on_work(
    *,
    div_dir: Path = DEFAULT_DIV_DIR,
    stage1_subdir: str = DEFAULT_STAGE1_SUBDIR,
    ref_cif: Path = DEFAULT_REF_CIF,
    pdb_1kjl: Path = DEFAULT_1KJL_PDB,
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
    n_mpnn_seqs: int = 2,
    max_total_af3: int = STAGE1A_MAX_TOTAL,
    seed: int = 20261255,
    mpnn_py: Path = fht.DEFAULT_MPNN_PY,
    mpnn_dir: Path = fht.DEFAULT_MPNN_DIR,
    sol_ckpt: Path = fht.DEFAULT_SOL_CKPT,
    sc_ckpt: Path = fht.DEFAULT_SC_CKPT,
    force: bool = False,
) -> dict[str, Any]:
    """Convert completed Colab RFD4 CIFs, run SolubleMPNN + 0-GPU prefilter, stage top <=32 Apo JSONs."""
    div_dir = Path(div_dir)
    stage_dir = div_dir / stage1_subdir
    s2_dir = stage_dir / "solublempnn"
    pdb_dir = s2_dir / "mpnn_pdbs"
    sol_out = s2_dir / "solublempnn_out"
    af3_ready = stage_dir / "af3_ready"
    for d in (stage_dir, s2_dir, pdb_dir, sol_out, af3_ready):
        d.mkdir(parents=True, exist_ok=True)

    shards = discover_completed_colab_rfd4_shards(div_dir)
    if not shards:
        raise FileNotFoundError(f"No completed rfd4_colab_mg3_* shards found under {div_dir / 'colab_rfd4_out'}")

    pdb_multi: dict[str, str] = {}
    fixed_multi: dict[str, str] = {}
    bb_meta: dict[str, dict[str, Any]] = {}
    missing_motif_bbs: list[str] = []

    for sh in shards:
        bin_id = str(sh["bin_id"])
        for bb_cif in sh["cifs"]:
            bb_id = bb_cif.stem.replace("_generated", "")
            bb_pdb = pdb_dir / f"{bb_id}.pdb"
            w15.convert_rfd4_cif_to_mpnn_pdb(bb_cif, bb_pdb, design_chain="B", target_chain="A")
            cx = structure.load_structure(
                bb_cif, target_chain="A", binder_chain="B", glycan_chain_ids=w15.A3G3F_CHAIN_IDS
            )
            b_seq = "".join(w16.AA3_TO_1[str(rn).strip().upper()] for rn in cx.all_chains["B"].resnames)
            s36_idx0 = b_seq.find(mg3v2.GAL3_V2_WT_C173S_SEQ)
            if s36_idx0 < 0:
                missing_motif_bbs.append(bb_id)
                continue
            fixed_idx = range(s36_idx0, s36_idx0 + mg3v2.GAL3_V2_LEN)
            pdb_multi[str(bb_pdb)] = ""
            fixed_multi[str(bb_pdb)] = " ".join(f"B{i + 1}" for i in fixed_idx)
            bb_meta[bb_id] = {
                "bb_id": bb_id,
                "bin_id": bin_id,
                "shard_id": sh["shard_id"],
                "bb_cif": str(bb_cif),
                "bb_pdb": str(bb_pdb),
            }

    done_mpnn = stage_dir / ".done_mpnn"
    if (not done_mpnn.exists() or force) and pdb_multi:
        pm_json = s2_dir / "sol_pdb_multi.json"
        fm_json = s2_dir / "sol_fixed_multi.json"
        _write_json(pm_json, pdb_multi)
        _write_json(fm_json, fixed_multi)
        sol_cmd = [
            "flock",
            "-s",
            str(w16.DEFAULT_GPU_LOCK_PATH),
            str(mpnn_py),
            str(mpnn_dir / "run.py"),
            "--model_type",
            "soluble_mpnn",
            "--checkpoint_soluble_mpnn",
            str(sol_ckpt),
            "--pdb_path_multi",
            str(pm_json),
            "--fixed_residues_multi",
            str(fm_json),
            "--chains_to_design",
            "B",
            "--omit_AA",
            "CP",
            "--out_folder",
            str(sol_out),
            "--batch_size",
            str(int(n_mpnn_seqs)),
            "--number_of_batches",
            "1",
            "--temperature",
            "0.15",
            "--seed",
            str(int(seed)),
            "--pack_side_chains",
            "1",
            "--checkpoint_path_sc",
            str(sc_ckpt),
            "--number_of_packs_per_design",
            "1",
        ]
        res = subprocess.run(sol_cmd, cwd=str(mpnn_dir), text=True, capture_output=True)
        if res.returncode != 0:
            raise RuntimeError(f"SolubleMPNN failed:\n{res.stdout[-2000:]}\n{res.stderr[-2000:]}")
        _write_json(
            done_mpnn,
            {
                "completed_utc": _utc_now(),
                "n_bbs": len(bb_meta),
                "shards": [s["shard_id"] for s in shards],
            },
        )

    ctx = mg3div.extract_w16b_aligned_motif_and_context(ref_cif=ref_cif, pdb_1kjl=pdb_1kjl)
    g88_ca = ctx["g88_ca"]
    packed_dir = sol_out / "packed"
    seqs_dir = sol_out / "seqs"

    rows: list[dict[str, Any]] = []
    for bb_id, bmeta in sorted(bb_meta.items()):
        bin_id = str(bmeta["bin_id"])
        rows.append(
            evaluate_colab_div_candidate(
                cand_id=f"{bb_id}_nat",
                bin_id=bin_id,
                bb_id=bb_id,
                seq_source="rfd4_native",
                struct_path=Path(bmeta["bb_cif"]),
                g88_ca=g88_ca,
                pdb_1kjl=pdb_1kjl,
            )
        )
        fa_entries = fht._parse_mpnn_fasta_scores(seqs_dir / f"{bb_id}.fa")
        score_by_id = {e["id"]: e for e in fa_entries if e["id"] > 0}
        for idx_p, ppdb in enumerate(sorted(packed_dir.glob(f"{bb_id}_packed_*.pdb")), start=1):
            sc_entry = score_by_id.get(idx_p, {})
            rows.append(
                evaluate_colab_div_candidate(
                    cand_id=f"{bb_id}_sol{idx_p:02d}",
                    bin_id=bin_id,
                    bb_id=bb_id,
                    seq_source="soluble_mpnn",
                    struct_path=ppdb,
                    g88_ca=g88_ca,
                    pdb_1kjl=pdb_1kjl,
                    mpnn_score=sc_entry.get("score"),
                    mpnn_conf=sc_entry.get("conf"),
                )
            )

    rows.sort(
        key=lambda r: (
            0 if r.get("prefilter_pass") else 1,
            0 if r.get("packing_pass") else 1,
            0 if r.get("seq_source") == "soluble_mpnn" else 1,
            -int(r.get("sheet_to_helix_hyd_contacts") or 0),
            -float(r.get("hyd_core_frac") or 0.0),
            -float(r.get("mpnn_conf") or 0.0),
            str(r["cand_id"]),
        )
    )
    for rk, r in enumerate(rows, start=1):
        r["rank"] = rk

    summary_tsv = stage_dir / "summary.tsv"
    _write_tsv(summary_tsv, rows, mg3div.SUMMARY_TSV_FIELDS)

    for old in af3_ready.glob("*.json"):
        old.unlink()

    passing = [r for r in rows if r.get("prefilter_pass")]
    chosen: list[dict[str, Any]] = []
    seen_bbs: set[str] = set()
    seen_seqs: set[str] = set()
    for r in passing:
        if r["bb_id"] in seen_bbs or r["sequence"] in seen_seqs:
            continue
        chosen.append(r)
        seen_bbs.add(str(r["bb_id"]))
        seen_seqs.add(str(r["sequence"]))
        if len(chosen) >= int(max_total_af3):
            break

    staged_files: list[str] = []
    for r in chosen:
        payload = mg3v2.build_v2_stage1_apo_monomer_af3_json(
            cand_id=r["cand_id"],
            sequence=r["sequence"],
            gal3_msa_json=gal3_msa_json,
            seed=101,
        )
        jp = _write_json(af3_ready / f"{r['cand_id']}_apo_1x_s101.json", payload, indent=0)
        staged_files.append(str(jp))

    by_shard: dict[str, dict[str, int]] = {}
    for bmeta in bb_meta.values():
        st = by_shard.setdefault(str(bmeta["shard_id"]), {"n_bbs": 0, "n_pass_bbs": 0, "n_staged": 0})
        st["n_bbs"] += 1
    pass_bbs = {str(r["bb_id"]) for r in passing}
    staged_bbs = {str(r["bb_id"]) for r in chosen}
    for bb_id, bmeta in bb_meta.items():
        st = by_shard[str(bmeta["shard_id"])]
        if bb_id in pass_bbs:
            st["n_pass_bbs"] += 1
        if bb_id in staged_bbs:
            st["n_staged"] += 1

    meta = {
        "completed_utc": _utc_now(),
        "completed_rfd4_shards": [s["shard_id"] for s in shards],
        "n_rfd4_bbs": sum(len(s["cifs"]) for s in shards),
        "n_motif_ok_bbs": len(bb_meta),
        "missing_motif_bbs": missing_motif_bbs,
        "total_evaluated": len(rows),
        "n_prefilter_pass_seqs": len(passing),
        "n_unique_pass_bbs": len(pass_bbs),
        "n_packing_pass_seqs": sum(1 for r in rows if r.get("packing_pass")),
        "n_staged_stage1a_apo": len(staged_files),
        "chosen_cand_ids": [r["cand_id"] for r in chosen],
        "by_shard": by_shard,
        "summary_tsv": str(summary_tsv),
        "staged_files": staged_files,
    }
    _write_json(stage_dir / "prefilter_summary.json", meta)
    _write_json(stage_dir / ".done_stage1", meta)
    return meta


def enqueue_colab_rfd4_stage1a_apo_shards(
    *,
    div_dir: Path = DEFAULT_DIV_DIR,
    stage1_subdir: str = DEFAULT_STAGE1_SUBDIR,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    max_total: int = STAGE1A_MAX_TOTAL,
    n_shards: int = STAGE1A_N_SHARDS,
    priority: str = STAGE1A_PRIORITY,
    gpu_waterfall: Sequence[str] = STAGE1A_WATERFALL,
    build_spec_fn: Callable[..., dict[str, Any]] = cpm.build_job_spec,
    enqueue_fn: Callable[..., Path] = cpm.enqueue_job,
) -> dict[str, Any]:
    """Split staged Stage 1A Apo 1x JSONs (<=32) into 2 shards of <=16 and enqueue onto A100/L4."""
    stage_dir = Path(div_dir) / stage1_subdir
    af3_ready = stage_dir / "af3_ready"
    summary_path = stage_dir / "prefilter_summary.json"
    if summary_path.exists():
        meta = json.loads(summary_path.read_text(encoding="utf-8"))
        ordered_names = [f"{cid}_apo_1x_s101.json" for cid in meta.get("chosen_cand_ids", [])]
        jsons = [af3_ready / n for n in ordered_names if (af3_ready / n).exists()]
    else:
        jsons = sorted(af3_ready.glob("*.json"))

    jsons = jsons[: int(max_total)]
    if not jsons:
        raise FileNotFoundError(f"No staged Stage 1A Apo JSONs in {af3_ready}")

    eff_shards = min(int(n_shards), len(jsons)) if len(jsons) > 1 else 1
    per_shard = int(math.ceil(len(jsons) / eff_shards))

    specs_dir = stage_dir / "stage1a_apo_queue_specs"
    shards_root = stage_dir / "stage1a_apo_shards"
    out_root = stage_dir / "stage1a_apo_af3_out_colab"
    specs_dir.mkdir(parents=True, exist_ok=True)
    q_dir = Path(queue_dir)

    enqueued_shards: list[dict[str, Any]] = []
    for s_idx in range(eff_shards):
        chunk = jsons[s_idx * per_shard : (s_idx + 1) * per_shard]
        if not chunk:
            continue
        jid = f"mg3_div_colab_apo1x_s{s_idx + 1:02d}"
        shard_in = shards_root / jid
        shard_out = out_root / jid
        shard_in.mkdir(parents=True, exist_ok=True)
        for old in shard_in.glob("*.json"):
            old.unlink()
        for src in chunk:
            shutil.copy2(src, shard_in / src.name)

        spec = build_spec_fn(
            job_id=jid,
            job_type="af3_validate",
            priority=str(priority),
            gpu_waterfall=list(gpu_waterfall),
            input_dir=shard_in,
            output_dir=shard_out,
            buckets=[256],
        )
        spec["human_label"] = f"Colab RFD4 Mini-Gal3 (75-120 aa) Stage 1A Apo 1x shard {s_idx + 1}/{eff_shards}"
        spec["explicit_gpu_waterfall"] = True
        _write_json(specs_dir / f"{jid}.json", spec)
        pending_p = enqueue_fn(q_dir, spec, overwrite=True)
        enqueued_shards.append(
            {
                "job_id": jid,
                "n_inputs": spec["n_inputs"],
                "priority": spec["priority"],
                "priority_score": spec["priority_score"],
                "gpu_waterfall": spec["gpu_waterfall"],
                "pending_json": str(pending_p),
                "output_dir": str(shard_out),
            }
        )

    out = {
        "enqueued_utc": _utc_now(),
        "total_monomers": len(jsons),
        "n_shards": len(enqueued_shards),
        "shards": enqueued_shards,
    }
    _write_json(stage_dir / "stage1a_apo_enqueue_manifest.json", out)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Colab RFD4 Mini-Gal3 -> SolubleMPNN + prefilter + Stage 1A Apo enqueue.")
    ap.add_argument("--div-dir", type=Path, default=DEFAULT_DIV_DIR)
    ap.add_argument("--stage1-subdir", type=str, default=DEFAULT_STAGE1_SUBDIR)
    ap.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    ap.add_argument("--n-mpnn-seqs", type=int, default=2)
    ap.add_argument("--max-total-af3", type=int, default=STAGE1A_MAX_TOTAL)
    ap.add_argument("--n-shards", type=int, default=STAGE1A_N_SHARDS)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--run-work", action="store_true")
    ap.add_argument("--enqueue-only", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.run_work:
        meta = run_colab_rfd4_mpnn_and_prefilter_on_work(
            div_dir=args.div_dir,
            stage1_subdir=args.stage1_subdir,
            n_mpnn_seqs=args.n_mpnn_seqs,
            max_total_af3=args.max_total_af3,
            force=args.force,
        )
        print(json.dumps({"status": "WORK_STAGE1_DONE", **meta}, indent=2))
        return 0

    if args.enqueue_only:
        res = enqueue_colab_rfd4_stage1a_apo_shards(
            div_dir=args.div_dir,
            stage1_subdir=args.stage1_subdir,
            queue_dir=args.queue_dir,
            max_total=args.max_total_af3,
            n_shards=args.n_shards,
        )
        print(json.dumps({"status": "ENQUEUED_STAGE1A_APO", **res}, indent=2))
        return 0

    ap.error("Specify --run-work or --enqueue-only")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
