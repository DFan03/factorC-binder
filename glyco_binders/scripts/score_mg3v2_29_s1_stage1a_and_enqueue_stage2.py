#!/usr/bin/env python3
"""Score `mg3v2_29_s1_elbow_stage1a_apo_s01` on `work` & enqueue Stage 2 for top 4 Apo passers.

Tracks:
  1. Stage 1A Apo scoring (offloaded to `work`):
     - Measures `pLDDT`, `29_l1_1_sol01` (`118 aa`) core Cα RMSD (`<= 1.5 Å`), `H3` elbow helix
       fraction, and `w16b`-aligned C-term `(r, z)` toward `r=7–16 Å, z=+12..+26 Å`.
     - Writes `glyco_binders/runs/mg3v2_29_fixed_head_s1/stage1a_apo_summary.tsv` (and `.json`).
  2. Stage 2 promotion (on `<CONTROL_HOST>` queue):
     - Selects top `4` Apo passers (`pLDDT >= 80`, core RMSD `<= 1.5 Å`, best C-term `(r, z)`).
     - Pairs each with `hbnet_cctri_5h_n18` (`40 aa`) AND `cctri6h_mcmc1` (`47 aa`) (`8` constructs).
     - Verifies `0 Cys / 0 de novo Pro / 0 sequon` (native `FHFNP` Pro preserved).
     - Enqueues `Apo 3×` (`s101`), `Apo 2×` (`s101`), and `Holo Sushi4+A3G3F` (`s101, s202`) onto
       Colab (`priority="high"`, `priority_score=350`, `gpu_waterfall=["A100", "L4"]`).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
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
import enqueue_fixed_head_s1_6h7h as s1_6h7h  # noqa: E402
import enqueue_mg3v2_29_stage2 as e29  # noqa: E402
import run_fixed_head_trimer_design as fht  # noqa: E402
import run_mg3v2_29_fixed_head_s1 as r29  # noqa: E402
import run_mini_gal3_v2 as mg3v2  # noqa: E402
import run_optA_wt_upgraded_stalks as opta  # noqa: E402
import score_fixed_head_stage1a_apo as s1a  # noqa: E402
import upgrade_and_promote_fixed_head_5h as up5h  # noqa: E402

DEFAULT_OUT_DIR: Path = r29.DEFAULT_OUT_DIR
DEFAULT_29_HOLO_CIF: Path = r29.DEFAULT_29_HOLO_CIF
DEFAULT_W16B_REF_CIF: Path = r29.DEFAULT_W16B_REF_CIF
DEFAULT_REF_AF3_JSON: Path = fht.DEFAULT_REF_AF3_JSON
DEFAULT_GAL3_MSA_JSON: Path = r29.DEFAULT_GAL3_MSA_JSON
DEFAULT_MCMC6H_JSON: Path = s1_6h7h.DEFAULT_MCMC6H_STALK_JSON
DEFAULT_QUEUE_DIR: Path = r29.DEFAULT_QUEUE_DIR

HEAD_29_SEQ: str = r29.HEAD_29_SEQ
HEAD_29_LEN: int = len(HEAD_29_SEQ)

PLDDT_MIN: float = 80.0
CORE_RMSD_MAX_A: float = 1.5
AIM_R_RANGE_A: tuple[float, float] = (7.0, 16.0)
AIM_Z_RANGE_A: tuple[float, float] = (12.0, 26.0)

STAGE2_WATERFALL: tuple[str, ...] = ("A100", "L4")
STAGE2_PRIORITY_SCORE: int = 350
APO_SEED: int = 101
HOLO_SEEDS: tuple[int, ...] = (101, 202)
APO_BUCKETS: tuple[int, ...] = (512, 768)
HOLO_BUCKETS: tuple[int, ...] = (768, 1024)

STAGE1A_29_FIELDS: tuple[str, ...] = (
    "rank",
    "cand_id",
    "job_name",
    "shard_id",
    "apo_pass",
    "selected_stage2",
    "seq_len",
    "elbow_len",
    "elbow_seq",
    "ptm",
    "pLDDT_mean",
    "pLDDT_ca_mean",
    "pLDDT_H3",
    "core_29_ca_rmsd_A",
    "h3_helix_frac",
    "end_point_r_A",
    "end_point_z_A",
    "end_aim_ok",
    "aim_box_dist_A",
    "dist_to_ref_g88_A",
    "fraction_disordered",
    "has_clash",
    "n_cys",
    "n_denovo_pro",
    "n_sequons",
    "reject_reasons",
    "apo_cif",
    "sequence",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: Any, *, indent: int = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    txt = (
        json.dumps(payload, indent=indent, default=str) + "\n"
        if indent
        else json.dumps(payload, separators=(",", ":"), default=str) + "\n"
    )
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


def _aim_box_distance(
    r_val: float,
    z_val: float,
    *,
    r_range: tuple[float, float] = AIM_R_RANGE_A,
    z_range: tuple[float, float] = AIM_Z_RANGE_A,
) -> float:
    dr = 0.0
    if r_val < r_range[0]:
        dr = r_range[0] - r_val
    elif r_val > r_range[1]:
        dr = r_val - r_range[1]
    dz = 0.0
    if z_val < z_range[0]:
        dz = z_range[0] - z_val
    elif z_val > z_range[1]:
        dz = z_val - z_range[1]
    return float(math.hypot(dr, dz))


def _cand_id_from_29_apo_job(job_name: str) -> str:
    cid = re.sub(r"_headonly_apo_(?:monomer|1x_s\d+)$", "", str(job_name).strip())
    return cid


def _extract_29_reference_geom(
    *,
    holo_29_cif: Path = DEFAULT_29_HOLO_CIF,
    w16b_ref_cif: Path = DEFAULT_W16B_REF_CIF,
) -> dict[str, Any]:
    axis = s1a._extract_w16b_axis_and_chain_b_ref(w16b_ref_cif)
    ref_29 = r29.extract_29_w16b_fixed_reference(holo_29_cif=holo_29_cif, w16b_ref_cif=w16b_ref_cif)
    ref_29_ca = np.asarray(ref_29["chains_bcd"]["B"]["ca_all"][:HEAD_29_LEN], dtype=np.float64)
    if len(ref_29_ca) != HEAD_29_LEN:
        raise ValueError(f"Expected {HEAD_29_LEN} core CAs for 29_l1_1_sol01, got {len(ref_29_ca)}")
    return {
        "o_heads": np.asarray(axis["o_heads"], dtype=np.float64),
        "u_hat": np.asarray(axis["u_hat"], dtype=np.float64),
        "ref_b_g88_ca": np.asarray(axis["ref_b_g88_ca"], dtype=np.float64),
        "ref_29_core_ca": ref_29_ca,
    }


def score_single_29_stage1a_sample(
    sample_dir: Path,
    *,
    ref_geom: Mapping[str, Any],
    shard_id: str = "",
    plddt_min: float = PLDDT_MIN,
    core_rmsd_max_A: float = CORE_RMSD_MAX_A,
) -> dict[str, Any]:
    """Score one `mg3v2_29_s1_elbow` Stage 1A Apo 1x AF3 output against `w16b`-aligned `29_l1_1_sol01`."""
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
        confs = [p for p in sorted(sample_dir.glob("*_confidences.json")) if not p.name.endswith("_summary_confidences.json")]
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
    seq = "".join(mg3v2.AA3_TO_1.get(str(rn).strip().upper(), "X") for rn in ch.resnames)
    if not seq.startswith(HEAD_29_SEQ):
        raise ValueError(f"{job_name}: predicted Chain A does not start with HEAD_29_SEQ")
    if len(seq) <= HEAD_29_LEN:
        raise ValueError(f"{job_name}: expected H3 elbow after HEAD_29_SEQ (len={len(seq)})")

    hyg = e29.verify_mg3v2_subunit_hygiene(seq, label=job_name)
    plddt_mean, ca_plddts = s1a._extract_chain_a_plddts(cx, conf)
    plddt_ca_mean = float(np.mean(ca_plddts)) if ca_plddts else 0.0
    ext_idx = list(range(HEAD_29_LEN, len(seq)))
    plddt_h3 = float(np.mean([ca_plddts[i] for i in ext_idx]))

    ss = mg3v2._assign_residue_ss(ch)
    h3_helix_frac = float(sum(1 for i in ext_idx if ss[i] == "H")) / float(len(ext_idx))

    all_ca = ch.ca_coords()
    pred_core_ca = all_ca[:HEAD_29_LEN]
    ref_core_ca = np.asarray(ref_geom["ref_29_core_ca"], dtype=np.float64)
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
    aim_dist = _aim_box_distance(end_r, end_z)
    end_aim_ok = bool(
        AIM_R_RANGE_A[0] <= end_r <= AIM_R_RANGE_A[1] and AIM_Z_RANGE_A[0] <= end_z <= AIM_Z_RANGE_A[1]
    )

    reasons: list[str] = []
    if plddt_mean < float(plddt_min):
        reasons.append(f"pLDDT={plddt_mean:.2f}<{plddt_min}")
    if core_rmsd > float(core_rmsd_max_A):
        reasons.append(f"core_29_rmsd={core_rmsd:.3f}>{core_rmsd_max_A}")

    return {
        "cand_id": _cand_id_from_29_apo_job(job_name),
        "job_name": job_name,
        "shard_id": shard_id,
        "apo_pass": len(reasons) == 0,
        "selected_stage2": False,
        "seq_len": len(seq),
        "elbow_len": len(ext_idx),
        "elbow_seq": seq[HEAD_29_LEN:],
        "ptm": round(float(summ.get("ptm") or 0.0), 4),
        "pLDDT_mean": round(plddt_mean, 2),
        "pLDDT_ca_mean": round(plddt_ca_mean, 2),
        "pLDDT_H3": round(plddt_h3, 2),
        "core_29_ca_rmsd_A": round(core_rmsd, 3),
        "h3_helix_frac": round(h3_helix_frac, 3),
        "end_point_r_A": round(end_r, 2),
        "end_point_z_A": round(end_z, 2),
        "end_aim_ok": end_aim_ok,
        "aim_box_dist_A": round(aim_dist, 2),
        "dist_to_ref_g88_A": round(dist_g88, 2),
        "fraction_disordered": round(float(summ.get("fraction_disordered") or 0.0), 3),
        "has_clash": float(summ.get("has_clash") or 0.0),
        "n_cys": int(hyg["n_cys"]),
        "n_denovo_pro": int(hyg["n_pro_de_novo"]),
        "n_sequons": int(hyg["n_sequons"]),
        "reject_reasons": "; ".join(reasons),
        "apo_cif": str(model_cif),
        "sequence": seq,
    }


def score_29_stage1a_outputs(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    out_colab_dir: Path | None = None,
    holo_29_cif: Path = DEFAULT_29_HOLO_CIF,
    w16b_ref_cif: Path = DEFAULT_W16B_REF_CIF,
    plddt_min: float = PLDDT_MIN,
    core_rmsd_max_A: float = CORE_RMSD_MAX_A,
    top_k_stage2: int = 4,
) -> dict[str, Any]:
    """Score all `mg3v2_29_s1_elbow_stage1a_apo_*` outputs & write `stage1a_apo_summary.tsv`."""
    out_dir = Path(out_dir)
    colab_root = Path(out_colab_dir) if out_colab_dir is not None else (out_dir / "stage1a_apo_af3_out_colab")
    ref_geom = _extract_29_reference_geom(holo_29_cif=holo_29_cif, w16b_ref_cif=w16b_ref_cif)

    rows: list[dict[str, Any]] = []
    for shard_dir in sorted(colab_root.glob("mg3v2_29_s1_elbow_stage1a_apo_*")):
        val_dir = shard_dir / "val_af3"
        if not val_dir.is_dir():
            continue
        for sample_dir in sorted(val_dir.iterdir()):
            if not sample_dir.is_dir():
                continue
            if not any(sample_dir.glob("*_model.cif")):
                continue
            rows.append(
                score_single_29_stage1a_sample(
                    sample_dir,
                    ref_geom=ref_geom,
                    shard_id=shard_dir.name,
                    plddt_min=plddt_min,
                    core_rmsd_max_A=core_rmsd_max_A,
                )
            )

    if not rows:
        raise FileNotFoundError(f"No Stage 1A Apo outputs found under {colab_root}")

    rows.sort(
        key=lambda r: (
            0 if r["apo_pass"] else 1,
            0 if r["end_aim_ok"] else 1,
            float(r["aim_box_dist_A"]),
            float(r["dist_to_ref_g88_A"]),
            -float(r["h3_helix_frac"]),
            -float(r["pLDDT_mean"]),
            float(r["core_29_ca_rmsd_A"]),
            str(r["cand_id"]),
        )
    )
    passers = [r for r in rows if r["apo_pass"]]
    selected_ids = [r["cand_id"] for r in passers[: int(top_k_stage2)]]
    selected_set = set(selected_ids)
    for rk, r in enumerate(rows, start=1):
        r["rank"] = rk
        r["selected_stage2"] = r["cand_id"] in selected_set

    tsv_path = out_dir / "stage1a_apo_summary.tsv"
    json_path = out_dir / "stage1a_apo_summary.json"
    _write_tsv(tsv_path, rows, STAGE1A_29_FIELDS)
    payload = {
        "scored_utc": _utc_now(),
        "out_dir": str(out_dir),
        "n_scored": len(rows),
        "n_pass": len(passers),
        "selected_stage2_cand_ids": selected_ids,
        "summary_tsv": str(tsv_path),
        "rows": rows,
    }
    _write_json(json_path, payload)
    return payload


def enqueue_29_s1_stage2_from_apo_summary(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    summary_tsv: Path | None = None,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    ref_af3_json: Path = DEFAULT_REF_AF3_JSON,
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
    mcmc6h_json: Path = DEFAULT_MCMC6H_JSON,
    top_k_stage2: int = 4,
    apo_seed: int = APO_SEED,
    holo_seeds: Sequence[int] = HOLO_SEEDS,
    priority_score: int = STAGE2_PRIORITY_SCORE,
    gpu_waterfall: Sequence[str] = STAGE2_WATERFALL,
    enqueue: bool = True,
    build_spec_fn: Callable[..., dict[str, Any]] = cpm.build_job_spec,
    enqueue_fn: Callable[..., Path] = cpm.enqueue_job,
) -> dict[str, Any]:
    """Pair top `4` Stage 1A Apo passers with `hbnet_cctri_5h_n18` & `cctri6h_mcmc1` and enqueue Stage 2."""
    out_dir = Path(out_dir)
    q_dir = Path(queue_dir)
    apo_tsv = Path(summary_tsv) if summary_tsv is not None else (out_dir / "stage1a_apo_summary.tsv")
    if not apo_tsv.is_file():
        raise FileNotFoundError(f"Missing Stage 1A Apo summary TSV: {apo_tsv}")

    with apo_tsv.open(encoding="utf-8", newline="") as fh:
        apo_rows = list(csv.DictReader(fh, delimiter="\t"))

    passers = [r for r in apo_rows if str(r.get("apo_pass")).lower() == "true"]
    if not passers:
        raise RuntimeError(f"0 Stage 1A Apo passers in {apo_tsv}")
    selected = passers[: int(top_k_stage2)]

    seq_5h = str(opta.HBNET_5H_N18_SEQ).strip().upper()
    seq_6h = s1_6h7h.load_cctri6h_mcmc1_seq(mcmc6h_json)
    stalk_specs = (
        ("hbnet5h", "hbnet_cctri_5h_n18", seq_5h),
        ("mcmc6h", "cctri6h_mcmc1", seq_6h),
    )

    tpl = json.loads(Path(ref_af3_json).read_text(encoding="utf-8"))
    target_entry = dict(tpl["sequences"][0])
    ligand_entries = [dict(x) for x in tpl["sequences"][4:]]
    bonded_pairs = list(tpl["bondedAtomPairs"])

    stage2_root = out_dir / "stage2_s1_elbow"
    apo3x_dir = stage2_root / "af3_apo3x_inputs"
    apo2x_dir = stage2_root / "af3_apo2x_inputs"
    holo_s101_dir = stage2_root / "af3_holo_s101_inputs"
    holo_s202_dir = stage2_root / "af3_holo_s202_inputs"
    shards_root = stage2_root / "stage2_shards"
    out_colab_root = stage2_root / "stage2_af3_out_colab"
    specs_dir = stage2_root / "stage2_queue_specs"
    for d in (apo3x_dir, apo2x_dir, holo_s101_dir, holo_s202_dir, shards_root, out_colab_root, specs_dir):
        d.mkdir(parents=True, exist_ok=True)
        if d in (apo3x_dir, apo2x_dir, holo_s101_dir, holo_s202_dir):
            for old in d.glob("*.json"):
                old.unlink()

    constructs: list[dict[str, Any]] = []
    apo3x_jsons: list[Path] = []
    apo2x_jsons: list[Path] = []
    holo_s101_jsons: list[Path] = []
    holo_s202_jsons: list[Path] = []

    for r in selected:
        base_cid = str(r["cand_id"]).strip()
        head_elbow_seq = str(r["sequence"]).strip().upper()
        for stalk_short, stalk_id, stalk_seq in stalk_specs:
            cid = f"{base_cid}_{stalk_short}"
            full_seq = f"{head_elbow_seq}{stalk_seq}"
            hyg = e29.verify_mg3v2_subunit_hygiene(full_seq, label=cid)
            unp_msa = mg3v2._build_v2_block_diagonal_msa(
                full_seq=full_seq,
                s36_start_idx0=int(hyg["s36_start_idx0"]),
                gal3_msa_json=gal3_msa_json,
                mask_local_idx0=(),
            )

            a3_name = f"{cid}_apo_3x_s{int(apo_seed)}"
            a3_p = _write_json(
                apo3x_dir / f"{a3_name}.json",
                up5h._build_apo_multimer_af3_json(
                    name=a3_name, seq=full_seq, unpaired_msa=unp_msa, seed=int(apo_seed), chain_ids=("A", "B", "C")
                ),
                indent=0,
            )
            apo3x_jsons.append(a3_p)

            a2_name = f"{cid}_apo_2x_s{int(apo_seed)}"
            a2_p = _write_json(
                apo2x_dir / f"{a2_name}.json",
                up5h._build_apo_multimer_af3_json(
                    name=a2_name, seq=full_seq, unpaired_msa=unp_msa, seed=int(apo_seed), chain_ids=("A", "B")
                ),
                indent=0,
            )
            apo2x_jsons.append(a2_p)

            for hs in holo_seeds:
                h_name = f"{cid}_pos_n624_a3g3f_s{int(hs)}"
                target_dir = holo_s101_dir if int(hs) == int(holo_seeds[0]) else holo_s202_dir
                hp = _write_json(
                    target_dir / f"{h_name}.json",
                    up5h._build_holo_af3_json(
                        name=h_name,
                        seq=full_seq,
                        unpaired_msa=unp_msa,
                        seed=int(hs),
                        target_entry=target_entry,
                        ligand_entries=ligand_entries,
                        bonded_pairs=bonded_pairs,
                    ),
                    indent=0,
                )
                if int(hs) == int(holo_seeds[0]):
                    holo_s101_jsons.append(hp)
                else:
                    holo_s202_jsons.append(hp)

            constructs.append(
                {
                    "cand_id": cid,
                    "base_cand_id": base_cid,
                    "stalk_short": stalk_short,
                    "stalk_id": stalk_id,
                    "head_elbow_len": len(head_elbow_seq),
                    "stalk_len": len(stalk_seq),
                    "subunit_len": len(full_seq),
                    "n_cys": int(hyg["n_cys"]),
                    "n_denovo_pro": int(hyg["n_pro_de_novo"]),
                    "n_sequons": int(hyg["n_sequons"]),
                    "sequence": full_seq,
                }
            )

    shards_meta: list[dict[str, Any]] = []

    def _enqueue_chunks(
        jsons: list[Path],
        *,
        prefix: str,
        chunk_size: int,
        buckets: Sequence[int],
        label: str,
    ) -> None:
        chunks = [jsons[i : i + chunk_size] for i in range(0, len(jsons), chunk_size)]
        for idx, chunk in enumerate(chunks, start=1):
            job_id = f"{prefix}_s{idx:02d}"
            shard_in = shards_root / job_id
            shard_in.mkdir(parents=True, exist_ok=True)
            for old in shard_in.glob("*.json"):
                old.unlink()
            for src in chunk:
                shutil.copy2(src, shard_in / src.name)
            shard_out = out_colab_root / job_id
            spec = build_spec_fn(
                job_id=job_id,
                job_type="af3_validate",
                priority=int(priority_score),
                gpu_waterfall=list(gpu_waterfall),
                input_dir=shard_in,
                output_dir=shard_out,
                buckets=[int(b) for b in buckets],
            )
            spec["human_label"] = label
            spec["explicit_gpu_waterfall"] = True
            spec_p = _write_json(specs_dir / f"{job_id}.json", spec)
            pending_p = enqueue_fn(q_dir, spec, overwrite=True) if enqueue else None
            shards_meta.append(
                {
                    "job_id": spec["job_id"],
                    "n_inputs": spec["n_inputs"],
                    "max_tokens": spec["max_tokens"],
                    "buckets": spec["buckets"],
                    "priority": spec["priority"],
                    "priority_score": spec["priority_score"],
                    "gpu_waterfall": spec["gpu_waterfall"],
                    "inputs": [p.name for p in chunk],
                    "pending_json": str(pending_p) if pending_p is not None else None,
                    "output_dir": str(shard_out),
                    "queue_spec_json": str(spec_p),
                    "enqueued": pending_p is not None,
                }
            )

    _enqueue_chunks(
        apo3x_jsons,
        prefix="mg3v2_29_s1_s2_apo3x",
        chunk_size=4,
        buckets=APO_BUCKETS,
        label="29_l1_1_sol01 S1 H3 Elbow Stage 2 Apo 3x (5h/6h)",
    )
    _enqueue_chunks(
        apo2x_jsons,
        prefix="mg3v2_29_s1_s2_apo2x",
        chunk_size=4,
        buckets=APO_BUCKETS,
        label="29_l1_1_sol01 S1 H3 Elbow Stage 2 Apo 2x (5h/6h)",
    )
    _enqueue_chunks(
        holo_s101_jsons,
        prefix="mg3v2_29_s1_s2_holo_s101",
        chunk_size=4,
        buckets=HOLO_BUCKETS,
        label="29_l1_1_sol01 S1 H3 Elbow Stage 2 Holo s101 (5h/6h)",
    )
    _enqueue_chunks(
        holo_s202_jsons,
        prefix="mg3v2_29_s1_s2_holo_s202",
        chunk_size=4,
        buckets=HOLO_BUCKETS,
        label="29_l1_1_sol01 S1 H3 Elbow Stage 2 Holo s202 (5h/6h)",
    )

    manifest = {
        "generated_utc": _utc_now(),
        "stage": "mg3v2_29_s1_elbow_stage2",
        "selected_apo_passers": [r["cand_id"] for r in selected],
        "n_constructs": len(constructs),
        "n_shards": len(shards_meta),
        "priority_score": int(priority_score),
        "gpu_waterfall": list(gpu_waterfall),
        "enqueued_to_pending": bool(enqueue and shards_meta),
        "constructs": constructs,
        "shards": shards_meta,
    }
    _write_json(stage2_root / "stage2_enqueue_manifest.json", manifest)
    return manifest


def run_remote_on_work_and_enqueue(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    top_k_stage2: int = 4,
    priority_score: int = STAGE2_PRIORITY_SCORE,
    enqueue: bool = True,
    work_host: str = "work",
    work_repo: str = "<DATA_ROOT>/protein-design",
) -> dict[str, Any]:
    """Sync Stage 1A Apo outputs to `work`, score on `work`, pull summary back, & enqueue Stage 2."""
    out_dir = Path(out_dir).resolve()
    rel_out = out_dir.relative_to(REPO_ROOT)
    work_out = f"{work_repo}/{rel_out}"

    subprocess.run(
        [
            "rsync",
            "-a",
            str(_THIS_FILE),
            str(GLYCO_SCRIPTS_DIR / "run_mg3v2_29_fixed_head_s1.py"),
            str(GLYCO_SCRIPTS_DIR / "enqueue_mg3v2_29_stage2.py"),
            str(GLYCO_SCRIPTS_DIR / "score_fixed_head_stage1a_apo.py"),
            f"{work_host}:{work_repo}/glyco_binders/scripts/",
        ],
        check=True,
    )
    subprocess.run(
        [
            "rsync",
            "-a",
            "--exclude=*.tar.gz",
            str(out_dir / "stage1a_apo_af3_out_colab"),
            f"{work_host}:{work_out}/",
        ],
        check=True,
    )
    remote_cmd = (
        f"cd {work_repo} && <DATA_ROOT>/miniforge3/envs/afhall/bin/python "
        f"glyco_binders/scripts/{_THIS_FILE.name} --out-dir {work_out} "
        f"--top-k-stage2 {int(top_k_stage2)} --no-enqueue"
    )
    subprocess.run(["ssh", work_host, remote_cmd], text=True, capture_output=True, check=True)
    subprocess.run(
        [
            "rsync",
            "-a",
            f"{work_host}:{work_out}/stage1a_apo_summary.tsv",
            f"{work_host}:{work_out}/stage1a_apo_summary.json",
            f"{out_dir}/",
        ],
        check=True,
    )
    summary_payload = json.loads((out_dir / "stage1a_apo_summary.json").read_text(encoding="utf-8"))
    enq = (
        enqueue_29_s1_stage2_from_apo_summary(
            out_dir=out_dir,
            summary_tsv=out_dir / "stage1a_apo_summary.tsv",
            queue_dir=queue_dir,
            top_k_stage2=top_k_stage2,
            priority_score=priority_score,
            enqueue=True,
        )
        if enqueue
        else {"enqueued_to_pending": False}
    )
    return {"stage1a_summary": summary_payload, "stage2_enqueue": enq}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score 29_l1_1_sol01 S1 Stage 1A Apo & enqueue Stage 2.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--out-colab-dir", type=Path, default=None)
    ap.add_argument("--holo-29-cif", type=Path, default=DEFAULT_29_HOLO_CIF)
    ap.add_argument("--w16b-ref-cif", type=Path, default=DEFAULT_W16B_REF_CIF)
    ap.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    ap.add_argument("--top-k-stage2", type=int, default=4)
    ap.add_argument("--priority-score", type=int, default=STAGE2_PRIORITY_SCORE)
    ap.add_argument("--enqueue", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--remote-work", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.remote_work:
        res = run_remote_on_work_and_enqueue(
            out_dir=args.out_dir,
            queue_dir=args.queue_dir,
            top_k_stage2=args.top_k_stage2,
            priority_score=args.priority_score,
            enqueue=args.enqueue,
        )
        print(json.dumps(res, indent=2))
        return 0

    summary = score_29_stage1a_outputs(
        out_dir=args.out_dir,
        out_colab_dir=args.out_colab_dir,
        holo_29_cif=args.holo_29_cif,
        w16b_ref_cif=args.w16b_ref_cif,
        top_k_stage2=args.top_k_stage2,
    )
    enq = (
        enqueue_29_s1_stage2_from_apo_summary(
            out_dir=args.out_dir,
            summary_tsv=args.out_dir / "stage1a_apo_summary.tsv",
            queue_dir=args.queue_dir,
            top_k_stage2=args.top_k_stage2,
            priority_score=args.priority_score,
            enqueue=True,
        )
        if args.enqueue
        else {"enqueued_to_pending": False}
    )
    print(json.dumps({"stage1a_summary": summary, "stage2_enqueue": enq}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
