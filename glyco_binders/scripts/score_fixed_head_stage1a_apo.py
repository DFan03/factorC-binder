#!/usr/bin/env python3
"""Score Stage 1A Apo 1x monomers for `fixed_head_trimer_rfd4` and promote passers to Stage 1B Holo 3x."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_THIS_FILE = Path(__file__).resolve()
GLYCO_SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else GLYCO_SCRIPTS_DIR
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(HALL_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import structure  # noqa: E402
import run_fixed_head_trimer_design as fht  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402

DEFAULT_OUT_DIR: Path = fht.DEFAULT_OUT_DIR
DEFAULT_REF_CIF: Path = fht.DEFAULT_REF_CIF
DEFAULT_QUEUE_DIR: Path = REPO_ROOT / "glyco_binders" / "runs" / "wave15_multivalent_s4lock" / "pool_queue"

DEFAULT_PLDDT_MIN: float = 80.0
DEFAULT_CORE_RMSD_MAX_A: float = 1.5
AIM_R_RANGE_A: tuple[float, float] = (7.0, 14.0)
AIM_Z_RANGE_A: tuple[float, float] = (12.0, 24.0)

STAGE1A_SUMMARY_FIELDS: tuple[str, ...] = (
    "rank",
    "cand_id",
    "job_name",
    "shard_id",
    "strategy",
    "is_posctl",
    "apo_pass",
    "wt_posctl_pass",
    "seq_len",
    "new_seg_len",
    "ptm",
    "pLDDT_mean",
    "pLDDT_ca_mean",
    "pLDDT_H3_or_CP",
    "core_104_ca_rmsd_A",
    "end_point_r_A",
    "end_point_z_A",
    "end_aim_ok",
    "dist_to_ref_g88_A",
    "fraction_disordered",
    "has_clash",
    "reject_reasons",
    "apo_cif",
    "sequence",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: Any, *, indent: int = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=indent, default=str) + "\n", encoding="utf-8")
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


def _extract_w16b_axis_and_chain_b_ref(ref_cif: Path = DEFAULT_REF_CIF) -> dict[str, Any]:
    """Load `w16b` fixed bound reference: Chain B 104_m01 (1..80), trimer head COM O, and CC-Tri axis u_hat."""
    cx = structure.load_structure(
        ref_cif, target_chain="A", binder_chain="B", glycan_chain_ids=fht.w15.A3G3F_CHAIN_IDS
    )
    for cid in ("B", "C", "D"):
        if cid not in cx.all_chains:
            raise KeyError(f"Missing chain {cid} in reference CIF {ref_cif}")

    heads_ca = np.vstack([cx.all_chains[c].ca_coords()[:80] for c in ("B", "C", "D")])
    o_heads = heads_ca.mean(axis=0)

    cc_ca = [cx.all_chains[c].ca_coords()[87:117] for c in ("B", "C", "D")]
    if any(len(arr) < 14 for arr in cc_ca):
        raise ValueError(f"Reference CIF {ref_cif} CC-Tri [88..117] incomplete")
    ring_cent = np.mean(np.stack(cc_ca, axis=0), axis=0)
    n_end = min(7, len(ring_cent) // 2)
    u_vec = ring_cent[-n_end:].mean(axis=0) - ring_cent[:n_end].mean(axis=0)
    u_norm = float(np.linalg.norm(u_vec))
    if u_norm < 1e-8:
        raise ValueError("Degenerate CC-Tri axis in reference CIF")
    u_hat = u_vec / u_norm

    # Verify u_hat points away from Target A (dot(A_com - O_heads, u_hat) < 0)
    if "A" in cx.all_chains and len(cx.all_chains["A"].ca_coords()) > 0:
        a_com = cx.all_chains["A"].ca_coords().mean(axis=0)
        if float(np.dot(a_com - o_heads, u_hat)) > 0:
            u_hat = -u_hat

    b_ca = cx.all_chains["B"].ca_coords()
    return {
        "ref_cif": str(ref_cif),
        "o_heads": o_heads,
        "u_hat": u_hat,
        "ref_b_head_ca": b_ca[:80],
        "ref_b_g88_ca": b_ca[87],
    }


def _parse_headonly_segments(seq: str, *, is_posctl: bool) -> dict[str, Any]:
    """Identify core 104_m01 indices -> ref Chain B (0-based) and newly designed extension indices."""
    s = str(seq).strip().upper()
    if is_posctl:
        if s != fht.HEAD_104_M01_SEQ:
            raise ValueError(f"WT 104_m01 positive control sequence mismatch (len={len(s)})")
        return {
            "strategy": "wt_104_posctl",
            "apo_core_idx": list(range(80)),
            "ref_core_idx": list(range(80)),
            "new_ext_idx": [],
        }

    if s.startswith(fht.HEAD_104_M01_SEQ):
        return {
            "strategy": "strategy1_104_H3_elbow",
            "apo_core_idx": list(range(80)),
            "ref_core_idx": list(range(80)),
            "new_ext_idx": list(range(80, len(s))),
        }

    if s.startswith(fht.HEAD_D29_A80_SEQ):
        s1_start = s.find(fht.HEAD_S1_G27_SEQ, len(fht.HEAD_D29_A80_SEQ))
        if s1_start >= 0:
            s1_end = s1_start + len(fht.HEAD_S1_G27_SEQ)
            apo_core = list(range(0, 52)) + list(range(s1_start, s1_end))
            # Map D29..A80 -> ref[28..79], S1..G27 -> ref[0..26]
            ref_core = list(range(28, 80)) + list(range(0, 27))
            new_ext = list(range(52, s1_start)) + list(range(s1_end, len(s)))
            return {
                "strategy": "strategy2_CP_104_S3S4",
                "apo_core_idx": apo_core,
                "ref_core_idx": ref_core,
                "new_ext_idx": new_ext,
            }

    raise ValueError(f"Unrecognized head-only sequence layout (len={len(s)}): {s[:25]}...")


def _extract_chain_a_plddts(
    cx: structure.ComplexCoords,
    conf: Mapping[str, Any],
) -> tuple[float, list[float]]:
    """Return `(all_atom_plddt_mean_0_100, per_res_ca_plddt_0_100)` for Chain A."""
    ch = cx.all_chains["A"]
    atom_pl = conf.get("atom_plddts") or []
    if not atom_pl:
        return 0.0, [0.0] * ch.n_res

    arr = np.asarray(atom_pl, dtype=np.float64)
    if float(np.max(arr)) <= 1.0:
        arr = arr * 100.0

    atom_cids = conf.get("atom_chain_ids")
    if atom_cids and len(atom_cids) == len(arr):
        mask = np.array([str(c) == "A" for c in atom_cids], dtype=bool)
        chain_arr = arr[mask] if mask.any() else arr
    else:
        chain_arr = arr[: len(ch.xyz)] if len(arr) >= len(ch.xyz) else arr

    mean_all = float(np.mean(chain_arr)) if len(chain_arr) > 0 else 0.0

    ca_plddts: list[float] = []
    if len(chain_arr) == len(ch.xyz):
        for ri in range(ch.n_res):
            ca_ais = [int(ai) for ai in np.nonzero(ch.atom_res == ri)[0] if str(ch.atom_names[ai]).strip().upper() == "CA"]
            if ca_ais:
                ca_plddts.append(float(chain_arr[ca_ais[0]]))
            else:
                res_ais = np.nonzero(ch.atom_res == ri)[0]
                ca_plddts.append(float(np.mean(chain_arr[res_ais])) if len(res_ais) else mean_all)
    else:
        ca_plddts = [mean_all] * ch.n_res

    return mean_all, ca_plddts


def _cand_id_from_job_name(job_name: str) -> tuple[str, bool]:
    if job_name.startswith("ctl_wt_104_m01"):
        return "ctl_wt_104_m01", True
    cid = re.sub(r"_headonly_apo_1x_s\d+$", "", job_name)
    return cid, False


def score_single_stage1a_sample(
    sample_dir: Path,
    *,
    ref_geom: Mapping[str, Any],
    shard_id: str = "",
) -> dict[str, Any]:
    """Score one completed Stage 1A Apo 1x AF3 output directory against `w16b` fixed bound pose."""
    sample_dir = Path(sample_dir)
    job_name = sample_dir.name
    model_cif = sample_dir / f"{job_name}_model.cif"
    if not model_cif.exists():
        cifs = sorted(sample_dir.glob("*_model.cif"))
        if not cifs:
            raise FileNotFoundError(f"No *_model.cif in {sample_dir}")
        model_cif = cifs[0]
    conf_json = sample_dir / f"{job_name}_confidences.json"
    if not conf_json.exists():
        confs = sorted(sample_dir.glob("*_confidences.json"))
        confs = [p for p in confs if not p.name.endswith("_summary_confidences.json")]
        if not confs:
            raise FileNotFoundError(f"No *_confidences.json in {sample_dir}")
        conf_json = confs[0]
    sum_json = sample_dir / f"{job_name}_summary_confidences.json"
    if not sum_json.exists():
        sums = sorted(sample_dir.glob("*_summary_confidences.json"))
        sum_json = sums[0] if sums else sum_json

    conf = json.loads(conf_json.read_text(encoding="utf-8"))
    summ = json.loads(sum_json.read_text(encoding="utf-8")) if sum_json.exists() else {}

    cx = structure.load_structure(model_cif, target_chain="A", binder_chain="A", glycan_chain_ids=None)
    ch = cx.all_chains["A"]
    seq = "".join(w16.AA3_TO_1.get(str(rn).strip().upper(), "X") for rn in ch.resnames)
    cand_id, is_posctl = _cand_id_from_job_name(job_name)
    seg = _parse_headonly_segments(seq, is_posctl=is_posctl)

    plddt_mean, ca_plddts = _extract_chain_a_plddts(cx, conf)
    plddt_ca_mean = float(np.mean(ca_plddts)) if ca_plddts else 0.0
    ext_idx = seg["new_ext_idx"]
    plddt_ext = float(np.mean([ca_plddts[i] for i in ext_idx])) if ext_idx else None

    all_ca = ch.ca_coords()
    pred_core_ca = all_ca[seg["apo_core_idx"]]
    ref_core_ca = np.asarray(ref_geom["ref_b_head_ca"], dtype=np.float64)[seg["ref_core_idx"]]
    rot, mc, tc = structure.kabsch_align(pred_core_ca, ref_core_ca)
    aligned_core_ca = (pred_core_ca - mc) @ rot + tc
    core_rmsd = float(np.sqrt(np.mean(np.sum((aligned_core_ca - ref_core_ca) ** 2, axis=-1))))

    aligned_all_ca = (all_ca - mc) @ rot + tc
    p_end = aligned_all_ca[-1]
    o_heads = np.asarray(ref_geom["o_heads"], dtype=np.float64)
    u_hat = np.asarray(ref_geom["u_hat"], dtype=np.float64)
    v_end = p_end - o_heads
    end_z = float(np.dot(v_end, u_hat))
    end_r = float(np.linalg.norm(v_end - end_z * u_hat))
    dist_g88 = float(np.linalg.norm(p_end - np.asarray(ref_geom["ref_b_g88_ca"], dtype=np.float64)))
    end_aim_ok = bool(
        AIM_R_RANGE_A[0] <= end_r <= AIM_R_RANGE_A[1] and AIM_Z_RANGE_A[0] <= end_z <= AIM_Z_RANGE_A[1]
    )

    return {
        "cand_id": cand_id,
        "job_name": job_name,
        "shard_id": shard_id,
        "strategy": seg["strategy"],
        "is_posctl": is_posctl,
        "seq_len": len(seq),
        "new_seg_len": len(ext_idx),
        "ptm": round(float(summ.get("ptm") or 0.0), 4),
        "pLDDT_mean": round(plddt_mean, 2),
        "pLDDT_ca_mean": round(plddt_ca_mean, 2),
        "pLDDT_H3_or_CP": round(plddt_ext, 2) if plddt_ext is not None else None,
        "core_104_ca_rmsd_A": round(core_rmsd, 3),
        "end_point_r_A": round(end_r, 2),
        "end_point_z_A": round(end_z, 2),
        "end_aim_ok": end_aim_ok,
        "dist_to_ref_g88_A": round(dist_g88, 2),
        "fraction_disordered": round(float(summ.get("fraction_disordered") or 0.0), 3),
        "has_clash": float(summ.get("has_clash") or 0.0),
        "apo_cif": str(model_cif),
        "sequence": seq,
    }


def score_stage1a_apo_outputs(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    out_colab_dir: Path | None = None,
    ref_cif: Path = DEFAULT_REF_CIF,
    summary_tsv: Path | None = None,
    plddt_min: float = DEFAULT_PLDDT_MIN,
    core_rmsd_max: float = DEFAULT_CORE_RMSD_MAX_A,
) -> dict[str, Any]:
    """Score all completed Stage 1A Apo 1x monomers against `w16b` fixed pose and write summary TSV."""
    out_dir = Path(out_dir)
    colab_root = Path(out_colab_dir) if out_colab_dir is not None else (out_dir / "stage1a_apo_af3_out_colab")
    tsv_path = Path(summary_tsv) if summary_tsv is not None else (out_dir / "stage1a_apo_summary.tsv")
    ref_geom = _extract_w16b_axis_and_chain_b_ref(ref_cif)

    sample_dirs: list[tuple[str, Path]] = []
    for shard_dir in sorted(colab_root.glob("fht_stage1a_apo_*")):
        val_dir = shard_dir / "val_af3"
        if not val_dir.is_dir():
            continue
        for s_dir in sorted(val_dir.iterdir()):
            if s_dir.is_dir() and any(s_dir.glob("*_model.cif")):
                sample_dirs.append((shard_dir.name, s_dir))

    if not sample_dirs:
        raise FileNotFoundError(f"No completed AF3 sample dirs found under {colab_root}")

    by_job: dict[str, dict[str, Any]] = {}
    for shard_id, s_dir in sample_dirs:
        row = score_single_stage1a_sample(s_dir, ref_geom=ref_geom, shard_id=shard_id)
        by_job[row["job_name"]] = row

    rows = list(by_job.values())

    # Evaluate WT 104_m01 positive control first
    ctl_rows = [r for r in rows if r["is_posctl"]]
    wt_posctl_pass = False
    if ctl_rows:
        wt_posctl_pass = all(
            float(r["pLDDT_mean"]) >= float(plddt_min)
            and float(r["core_104_ca_rmsd_A"]) <= float(core_rmsd_max)
            for r in ctl_rows
        )

    for r in rows:
        reasons: list[str] = []
        if not r["is_posctl"] and not wt_posctl_pass:
            reasons.append("wt_104_posctl_failed" if ctl_rows else "wt_104_posctl_missing")
        if float(r["pLDDT_mean"]) < float(plddt_min):
            reasons.append(f"pLDDT_mean={r['pLDDT_mean']}<{plddt_min}")
        if float(r["core_104_ca_rmsd_A"]) > float(core_rmsd_max):
            reasons.append(f"core_rmsd={r['core_104_ca_rmsd_A']}>{core_rmsd_max}")
        r["wt_posctl_pass"] = wt_posctl_pass
        r["apo_pass"] = len(reasons) == 0
        r["reject_reasons"] = "; ".join(reasons)

    # Sort: controls first or designs ranked by apo_pass desc, pLDDT_mean desc, core_rmsd asc
    rows.sort(
        key=lambda r: (
            0 if r["is_posctl"] else 1,
            0 if r["apo_pass"] else 1,
            -float(r["pLDDT_mean"]),
            float(r["core_104_ca_rmsd_A"]),
            r["cand_id"],
        )
    )
    for idx, r in enumerate(rows, start=1):
        r["rank"] = idx

    _write_tsv(tsv_path, rows, STAGE1A_SUMMARY_FIELDS)
    summary_json = tsv_path.with_suffix(".json")
    design_rows = [r for r in rows if not r["is_posctl"]]
    pass_designs = [r for r in design_rows if r["apo_pass"]]
    fail_designs = [r for r in design_rows if not r["apo_pass"]]

    payload = {
        "scored_utc": _utc_now(),
        "ref_cif": str(ref_cif),
        "summary_tsv": str(tsv_path),
        "gates": {"pLDDT_mean_min": plddt_min, "core_104_ca_rmsd_max_A": core_rmsd_max},
        "wt_104_posctl_present": len(ctl_rows) > 0,
        "wt_104_posctl_pass": wt_posctl_pass,
        "n_total_samples": len(rows),
        "n_designs": len(design_rows),
        "n_pass": len(pass_designs),
        "n_fail": len(fail_designs),
        "passing_cand_ids": [r["cand_id"] for r in pass_designs],
        "failing_cand_ids": [r["cand_id"] for r in fail_designs],
        "rows": rows,
    }
    _write_json(summary_json, payload)
    return payload


def promote_stage1a_passers_to_stage1b_holo(
    score_payload: Mapping[str, Any],
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    n_shards: int = 4,
    priority_score: int = 300,
    gpu_waterfall: Sequence[str] = ("A100", "L4"),
) -> dict[str, Any]:
    """Enqueue Stage 1B Holo 3x free-head jobs ONLY for Stage 1A Apo passers (ZERO Stage 2 CC-Tri)."""
    import colab_pool_manager as cpm  # noqa: E402

    out_dir = Path(out_dir)
    q_dir = Path(queue_dir)
    if not bool(score_payload.get("wt_104_posctl_pass", False)):
        raise RuntimeError("ASSAY_INVALID: wt_104_posctl did not pass Stage 1A Apo gate; refusing Stage 1B promotion.")

    passing_cids = [str(x) for x in (score_payload.get("passing_cand_ids") or [])]
    if not passing_cids:
        return {"status": "NO_STAGE1A_PASSERS", "n_enqueued_jsons": 0, "shards": []}

    holo_dir = out_dir / "af3_ready" / "stage1_head_only" / "holo_3x_free_heads"
    if not holo_dir.is_dir():
        raise FileNotFoundError(f"Stage 1B holo_3x_free_heads dir missing: {holo_dir}")

    ledger_path = out_dir / "stage1b_holo_enqueued_ledger.json"
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        already = set(ledger.get("enqueued_names") or [])
        wave_num = int(ledger.get("wave_num") or 0) + 1
    else:
        already = set()
        wave_num = 1

    cand_jsons: list[Path] = []
    missing_cands: list[str] = []
    for cid in passing_cids:
        found = sorted(holo_dir.glob(f"{cid}_headonly_holo_3x_n624_a3g3f_s*.json"))
        if not found:
            missing_cands.append(cid)
            continue
        for jp in found:
            if jp.name not in already:
                cand_jsons.append(jp)

    if not cand_jsons:
        return {
            "status": "NO_NEW_STAGE1B_JSONS",
            "wave_num": wave_num - 1,
            "n_enqueued_jsons": 0,
            "missing_cands": missing_cands,
            "shards": [],
        }

    eff_shards = max(1, min(int(n_shards), len(cand_jsons)))
    buckets_list: list[list[Path]] = [[] for _ in range(eff_shards)]
    for i, jp in enumerate(cand_jsons):
        buckets_list[i % eff_shards].append(jp)

    shards_root = out_dir / "stage1b_holo_shards"
    out_colab_root = out_dir / "stage1b_holo_af3_out_colab"
    specs_dir = out_dir / "stage1b_holo_queue_specs"
    for d in (shards_root, out_colab_root, specs_dir):
        d.mkdir(parents=True, exist_ok=True)

    shards_meta: list[dict[str, Any]] = []
    for idx, chunk in enumerate(buckets_list, start=1):
        if not chunk:
            continue
        job_id = f"fht_stage1b_holo3x_w{wave_num}_s{idx:02d}"
        shard_in = shards_root / job_id
        shard_in.mkdir(parents=True, exist_ok=True)
        for old in shard_in.glob("*.json"):
            old.unlink()
        for src in chunk:
            shutil.copy2(src, shard_in / src.name)

        shard_out = out_colab_root / job_id
        spec = cpm.build_job_spec(
            job_id=job_id,
            job_type="af3_validate",
            priority=int(priority_score),
            gpu_waterfall=list(gpu_waterfall),
            input_dir=shard_in,
            output_dir=shard_out,
        )
        spec["human_label"] = "Fixed-Head Stage 1B Holo 3x Free Heads on Sushi4+A3G3F (Stage 1A Apo Passers)"
        _write_json(specs_dir / f"{job_id}.json", spec)
        pending_path = cpm.enqueue_job(q_dir, spec, overwrite=True)
        shards_meta.append(
            {
                "job_id": job_id,
                "n_inputs": spec["n_inputs"],
                "max_tokens": spec["max_tokens"],
                "buckets": spec["buckets"],
                "priority": spec["priority"],
                "priority_score": spec["priority_score"],
                "gpu_waterfall": spec["gpu_waterfall"],
                "inputs": [p.name for p in chunk],
                "pending_json": str(pending_path),
                "output_dir": str(shard_out),
            }
        )

    already.update(p.name for p in cand_jsons)
    _write_json(ledger_path, {"wave_num": wave_num, "enqueued_names": sorted(already), "updated_utc": _utc_now()})
    manifest = {
        "status": "STAGE1B_HOLO3X_ENQUEUED",
        "enqueued_utc": _utc_now(),
        "wave_num": wave_num,
        "promoted_cand_ids": passing_cids,
        "n_enqueued_jsons": len(cand_jsons),
        "n_total_enqueued": len(already),
        "missing_cands": missing_cands,
        "n_shards": len(shards_meta),
        "shards": shards_meta,
    }
    _write_json(out_dir / "stage1b_holo_enqueue_manifest.json", manifest)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score Stage 1A Apo 1x AF3 outputs and promote passers to Stage 1B Holo 3x.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--out-colab-dir", type=Path, default=None)
    ap.add_argument("--ref-cif", type=Path, default=DEFAULT_REF_CIF)
    ap.add_argument("--summary-tsv", type=Path, default=None)
    ap.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    ap.add_argument("--plddt-min", type=float, default=DEFAULT_PLDDT_MIN)
    ap.add_argument("--core-rmsd-max", type=float, default=DEFAULT_CORE_RMSD_MAX_A)
    ap.add_argument("--n-shards", type=int, default=4)
    ap.add_argument("--promote-stage1b", action="store_true")
    ap.add_argument("--from-summary-json", type=Path, default=None)
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.from_summary_json is not None:
        score_res = json.loads(Path(args.from_summary_json).read_text(encoding="utf-8"))
    else:
        score_res = score_stage1a_apo_outputs(
            out_dir=args.out_dir,
            out_colab_dir=args.out_colab_dir,
            ref_cif=args.ref_cif,
            summary_tsv=args.summary_tsv,
            plddt_min=args.plddt_min,
            core_rmsd_max=args.core_rmsd_max,
        )
    out: dict[str, Any] = {"score": {k: v for k, v in score_res.items() if k != "rows"}}
    if args.promote_stage1b:
        promo = promote_stage1a_passers_to_stage1b_holo(
            score_res,
            out_dir=args.out_dir,
            queue_dir=args.queue_dir,
            n_shards=args.n_shards,
        )
        out["promote_stage1b"] = promo
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
