#!/usr/bin/env python3
"""Score `mini_gal3_div_75_120` Stage 1A Apo 1x monomers on `work` & promote passers to Stage 1B Holo 3x.

Evaluates all completed shards (`bin1_75_88`, `bin2_89_104`, `bin3_105_120`):
  - `apo_pLDDT >= 80.0`
  - `S3–S6` pocket `motif_ca_rmsd_A <= 1.5`
  - `0 Cys / 0 de novo Pro / 0 sequon` (`75 <= seq_len <= 120`)
  - `w16b`-aligned N/C-term `(r, z)` + target/inter-head clashes

Writes `glyco_binders/runs/mini_gal3_div_75_120/stage1a_apo_summary.tsv` (and `.json`) and
immediately promotes ALL passing monomers into Stage 1B (`Holo 3x free heads` on `Sushi 4 + A3G3F`,
ZERO stalk) on Colab (`priority="high"`, `["L4", "A100"]`), tracked by a deduplication ledger.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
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
import measure_mg3v2_exit_rz_and_stage1b as m_s1b  # noqa: E402
import run_fixed_head_trimer_design as fht  # noqa: E402
import run_mini_gal3_v2 as mg3v2  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402
import run_wave16b_16a_homotrimer_multiseed as w16b  # noqa: E402

DEFAULT_OUT_DIR: Path = REPO_ROOT / "glyco_binders" / "runs" / "mini_gal3_div_75_120"
DEFAULT_QUEUE_DIR: Path = m_s1b.DEFAULT_QUEUE_DIR
DEFAULT_REF_CIF: Path = fht.DEFAULT_REF_CIF
DEFAULT_REF_AF3_JSON: Path = fht.DEFAULT_REF_AF3_JSON
DEFAULT_GAL3_MSA_JSON: Path = mg3v2.DEFAULT_GAL3_MSA_JSON
DEFAULT_1KJL_PDB: Path = mg3v2.DEFAULT_1KJL_PDB

APO_MONOMER_RE = re.compile(r"^(?P<cand_id>.+)_apo_monomer$")
SHARD_BIN_RE = re.compile(r"^mg3_div_(?P<bin_id>bin\d+_\d+_\d+)_apo1x_s\d+$")

STAGE1A_PLDDT_MIN: float = 80.0
STAGE1A_MOTIF_RMSD_MAX_A: float = 1.5
STAGE1B_WATERFALL: tuple[str, ...] = ("L4", "A100")

SUMMARY_TSV_FIELDS: tuple[str, ...] = (
    "rank",
    "cand_id",
    "bb_id",
    "bin_id",
    "shard_id",
    "stage1a_pass",
    "packing_pass",
    "seq_len",
    "n_cys",
    "n_denovo_pro",
    "n_sequons",
    "apo_pLDDT",
    "designed_pLDDT",
    "apo_pTM",
    "motif_ca_rmsd_A",
    "pocket_heavy_rmsd_A",
    "pae_designed_to_motif_A",
    "superpose_s36_rmsd_A",
    "n_term_r_A",
    "n_term_z_A",
    "c_term_r_A",
    "c_term_z_A",
    "dist_c_to_g88_A",
    "stalk_5h_direct_ready",
    "target_heavy_clashes_22A",
    "inter_head_heavy_clashes_22A",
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


def _infer_bb_and_bin(cand_id: str, shard_id: str) -> tuple[str, str]:
    m_bin = SHARD_BIN_RE.match(shard_id)
    bin_id = str(m_bin.group("bin_id")) if m_bin else ""
    if not bin_id:
        for pref in ("bin1_75_88", "bin2_89_104", "bin3_105_120"):
            if cand_id.startswith(pref):
                bin_id = pref
                break
    bb_id = re.sub(r"_(?:nat|sol\d+)$", "", cand_id)
    return bb_id, bin_id


def score_single_div_monomer(
    *,
    cand_id: str,
    shard_id: str,
    pred_dir: Path,
    ref_geom: Mapping[str, Any],
    pdb_1kjl: Path = DEFAULT_1KJL_PDB,
    min_plddt: float = STAGE1A_PLDDT_MIN,
    max_motif_rmsd_A: float = STAGE1A_MOTIF_RMSD_MAX_A,
) -> dict[str, Any]:
    """Score one completed `mini_gal3_div_75_120` Stage 1A Apo 1x monomer."""
    run_name = pred_dir.name
    apo_cif = pred_dir / f"{run_name}_model.cif"
    summ_json = pred_dir / f"{run_name}_summary_confidences.json"
    conf_json = pred_dir / f"{run_name}_confidences.json"
    bb_id, bin_id = _infer_bb_and_bin(cand_id, shard_id)

    cx = structure.load_structure(apo_cif, target_chain="A", binder_chain="A", glycan_chain_ids=None)
    ch = cx.all_chains["A"]
    seq = "".join(w16.AA3_TO_1.get(str(rn).strip().upper(), "X") for rn in ch.resnames)

    reasons: list[str] = []
    hyg = {"n_cys": seq.count("C"), "n_pro_de_novo": -1, "n_sequons": -1}
    try:
        motif_meta = mg3v2.verify_v2_wt_motif_in_seq(seq, label=cand_id)
        hyg = motif_meta["hygiene"]
    except Exception as exc:
        reasons.append(f"motif_hygiene:{exc}")

    if int(hyg.get("n_cys", 1)) != 0:
        reasons.append(f"cys={hyg.get('n_cys')}")
    if int(hyg.get("n_pro_de_novo", 1)) != 0:
        reasons.append(f"denovo_pro={hyg.get('n_pro_de_novo')}")
    if int(hyg.get("n_sequons", 1)) != 0:
        reasons.append(f"sequon={hyg.get('n_sequons')}")
    if not (75 <= len(seq) <= 120):
        reasons.append(f"len={len(seq)}!=[75,120]")

    ev = mg3v2.evaluate_v2_stage1_monomer(
        cand_id=cand_id,
        apo_cif=apo_cif,
        apo_summary_json=summ_json,
        apo_confidences_json=conf_json,
        chain_id="A",
        pdb_1kjl=pdb_1kjl,
    )
    apo_plddt = float(ev["apo_pLDDT"])
    motif_rmsd = float(ev["motif_ca_rmsd_A"])
    if apo_plddt < float(min_plddt):
        reasons.append(f"apo_pLDDT={apo_plddt:.2f}<{min_plddt}")
    if motif_rmsd > float(max_motif_rmsd_A):
        reasons.append(f"motif_ca_rmsd={motif_rmsd:.3f}>{max_motif_rmsd_A}")

    rz = m_s1b.measure_monomer_w16b_exit_coords(apo_cif, ref_geom=ref_geom, chain_id="A")
    stage1a_pass = len(reasons) == 0

    return {
        "cand_id": cand_id,
        "bb_id": bb_id,
        "bin_id": bin_id,
        "shard_id": shard_id,
        "stage1a_pass": stage1a_pass,
        "packing_pass": bool(ev.get("packing_pass")),
        "seq_len": len(seq),
        "n_cys": int(hyg.get("n_cys", 0)),
        "n_denovo_pro": int(hyg.get("n_pro_de_novo", 0)),
        "n_sequons": int(hyg.get("n_sequons", 0)),
        "apo_pLDDT": round(apo_plddt, 2),
        "designed_pLDDT": ev.get("designed_pLDDT"),
        "apo_pTM": ev.get("apo_pTM"),
        "motif_ca_rmsd_A": round(motif_rmsd, 4),
        "pocket_heavy_rmsd_A": ev.get("pocket_heavy_rmsd_A"),
        "pae_designed_to_motif_A": ev.get("pae_designed_to_motif_A"),
        "superpose_s36_rmsd_A": rz.get("superpose_s36_rmsd_A"),
        "n_term_r_A": rz.get("n_term_r_A"),
        "n_term_z_A": rz.get("n_term_z_A"),
        "c_term_r_A": rz.get("c_term_r_A"),
        "c_term_z_A": rz.get("c_term_z_A"),
        "dist_c_to_g88_A": rz.get("dist_c_to_g88_A"),
        "stalk_5h_direct_ready": rz.get("stalk_5h_direct_ready"),
        "target_heavy_clashes_22A": rz.get("target_heavy_clashes_22A"),
        "inter_head_heavy_clashes_22A": rz.get("inter_head_heavy_clashes_22A"),
        "reject_reasons": "; ".join(reasons),
        "apo_cif": str(apo_cif),
        "sequence": seq,
    }


def score_div_stage1a_all(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    ref_cif: Path = DEFAULT_REF_CIF,
    pdb_1kjl: Path = DEFAULT_1KJL_PDB,
    min_plddt: float = STAGE1A_PLDDT_MIN,
    max_motif_rmsd_A: float = STAGE1A_MOTIF_RMSD_MAX_A,
) -> dict[str, Any]:
    """Score all completed `mini_gal3_div_75_120` Stage 1A Apo 1x shards and write `stage1a_apo_summary.tsv`."""
    out_dir = Path(out_dir)
    apo_root = out_dir / "stage1a_apo_af3_out_colab"
    ref_geom = m_s1b.extract_w16b_multihead_reference(ref_cif)

    rows: list[dict[str, Any]] = []
    bins_scored: set[str] = set()
    for shard_dir in sorted(apo_root.glob("mg3_div_*_apo1x_*")):
        val_dir = shard_dir / "val_af3"
        if not val_dir.is_dir():
            continue
        for pdir in sorted(val_dir.iterdir()):
            if not pdir.is_dir():
                continue
            m = APO_MONOMER_RE.match(pdir.name)
            if not m or not w16b._is_af3_job_complete(pdir, num_samples=1):
                continue
            cid = str(m.group("cand_id"))
            row = score_single_div_monomer(
                cand_id=cid,
                shard_id=shard_dir.name,
                pred_dir=pdir,
                ref_geom=ref_geom,
                pdb_1kjl=pdb_1kjl,
                min_plddt=min_plddt,
                max_motif_rmsd_A=max_motif_rmsd_A,
            )
            rows.append(row)
            if row["bin_id"]:
                bins_scored.add(str(row["bin_id"]))

    if not rows:
        raise FileNotFoundError(f"No completed Stage 1A Apo monomers found under {apo_root}")

    rows.sort(
        key=lambda r: (
            0 if r["stage1a_pass"] else 1,
            float(r["motif_ca_rmsd_A"]),
            -float(r["apo_pLDDT"]),
            str(r["cand_id"]),
        )
    )
    for rk, r in enumerate(rows, start=1):
        r["rank"] = rk

    summary_tsv = out_dir / "stage1a_apo_summary.tsv"
    summary_json = out_dir / "stage1a_apo_summary.json"
    _write_tsv(summary_tsv, rows, SUMMARY_TSV_FIELDS)

    passers = [r for r in rows if r["stage1a_pass"]]
    by_bin: dict[str, dict[str, int]] = {}
    for r in rows:
        b = str(r["bin_id"] or "unknown")
        st = by_bin.setdefault(b, {"total": 0, "pass": 0})
        st["total"] += 1
        if r["stage1a_pass"]:
            st["pass"] += 1

    payload = {
        "scored_utc": _utc_now(),
        "out_dir": str(out_dir),
        "bins_scored": sorted(bins_scored),
        "n_scored": len(rows),
        "n_pass": len(passers),
        "pass_cand_ids": [r["cand_id"] for r in passers],
        "by_bin": by_bin,
        "summary_tsv": str(summary_tsv),
        "rows": rows,
    }
    _write_json(summary_json, payload)
    return payload


def promote_passers_to_stage1b(
    summary_rows: Sequence[Mapping[str, Any]],
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    ref_af3_json: Path = DEFAULT_REF_AF3_JSON,
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
    shard_size: int = 6,
    priority: str = "high",
    gpu_waterfall: Sequence[str] = STAGE1B_WATERFALL,
    enqueue: bool = True,
) -> dict[str, Any]:
    """Promote NEW Stage 1A passing monomers (`75–120 aa`) to Stage 1B (`Holo 3x free heads`, ZERO stalk)."""
    out_dir = Path(out_dir)
    q_dir = Path(queue_dir)
    ledger_path = out_dir / "stage1b_holo3x_promoted_ledger.json"
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        promoted_bbs = set(ledger.get("promoted_bb_ids") or [])
        wave_num = int(ledger.get("wave_num") or 0) + 1
    else:
        promoted_bbs = set()
        wave_num = 1

    passing = [dict(r) for r in summary_rows if str(r.get("stage1a_pass")).lower() == "true"]
    new_cands: list[dict[str, Any]] = []
    seen_new_bbs: set[str] = set()
    for r in passing:
        bb_id = str(r.get("bb_id") or r["cand_id"])
        if bb_id in promoted_bbs or bb_id in seen_new_bbs:
            continue
        seen_new_bbs.add(bb_id)
        new_cands.append(r)

    if not new_cands:
        return {
            "promoted_utc": _utc_now(),
            "wave_num": wave_num - 1,
            "n_total_passing": len(passing),
            "n_newly_promoted": 0,
            "n_total_promoted": len(promoted_bbs),
            "shards": [],
        }

    prio_score = cpm.PRIORITY_TIER_SCORES[str(priority).strip().lower()]
    s1b = m_s1b.build_mg3v2_stage1b_holo3x_bundle(
        new_cands,
        out_dir=out_dir,
        queue_dir=q_dir,
        ref_af3_json=ref_af3_json,
        gal3_msa_json=gal3_msa_json,
        shard_size=int(shard_size),
        priority_score=int(prio_score),
        gpu_waterfall=list(gpu_waterfall),
        job_prefix=f"mg3_div_s1b_w{wave_num}",
        human_label=f"Mini-Gal3 Diversity (75-120 aa) Stage 1B Holo 3x Free Heads w{wave_num}",
        enqueue=enqueue,
    )
    if enqueue:
        promoted_bbs.update(seen_new_bbs)
        _write_json(
            ledger_path,
            {
                "updated_utc": _utc_now(),
                "wave_num": wave_num,
                "promoted_bb_ids": sorted(promoted_bbs),
            },
        )
    return {
        "promoted_utc": _utc_now(),
        "wave_num": wave_num,
        "n_total_passing": len(passing),
        "n_newly_promoted": len(new_cands),
        "newly_promoted_ids": [c["cand_id"] for c in new_cands],
        "n_total_promoted": len(promoted_bbs),
        "stage1b": s1b,
    }


def run_remote_on_work_and_promote(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    ref_af3_json: Path = DEFAULT_REF_AF3_JSON,
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
    promote: bool = True,
    priority: str = "high",
    work_host: str = "work",
    work_repo: str = "<DATA_ROOT>/protein-design",
) -> dict[str, Any]:
    """Sync Stage 1A Apo outputs to `work`, score on `work`, pull summary back, and promote on `<CONTROL_HOST>`."""
    out_dir = Path(out_dir).resolve()
    rel_out = out_dir.relative_to(REPO_ROOT)
    work_out = f"{work_repo}/{rel_out}"

    subprocess.run(
        [
            "rsync",
            "-a",
            str(GLYCO_SCRIPTS_DIR / "score_mini_gal3_div_stage1a.py"),
            str(GLYCO_SCRIPTS_DIR / "measure_mg3v2_exit_rz_and_stage1b.py"),
            str(GLYCO_SCRIPTS_DIR / "run_mini_gal3_v2.py"),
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
        f"glyco_binders/scripts/score_mini_gal3_div_stage1a.py --out-dir {work_out} --no-promote"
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
    promo = (
        promote_passers_to_stage1b(
            summary_payload["rows"],
            out_dir=out_dir,
            queue_dir=queue_dir,
            ref_af3_json=ref_af3_json,
            gal3_msa_json=gal3_msa_json,
            priority=priority,
            enqueue=True,
        )
        if promote
        else {"n_newly_promoted": 0}
    )
    return {
        "score_meta": {k: v for k, v in summary_payload.items() if k != "rows"},
        "promotion": promo,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score mini_gal3_div_75_120 Stage 1A Apo & promote to Stage 1B.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    ap.add_argument("--ref-cif", type=Path, default=DEFAULT_REF_CIF)
    ap.add_argument("--ref-af3-json", type=Path, default=DEFAULT_REF_AF3_JSON)
    ap.add_argument("--gal3-msa-json", type=Path, default=DEFAULT_GAL3_MSA_JSON)
    ap.add_argument("--pdb-1kjl", type=Path, default=DEFAULT_1KJL_PDB)
    ap.add_argument("--priority", type=str, default="high")
    ap.add_argument("--promote", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--remote-work", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.remote_work:
        res = run_remote_on_work_and_promote(
            out_dir=args.out_dir,
            queue_dir=args.queue_dir,
            ref_af3_json=args.ref_af3_json,
            gal3_msa_json=args.gal3_msa_json,
            promote=args.promote,
            priority=args.priority,
        )
        print(json.dumps(res, indent=2))
        return 0

    res = score_div_stage1a_all(
        out_dir=args.out_dir,
        ref_cif=args.ref_cif,
        pdb_1kjl=args.pdb_1kjl,
    )
    promo = (
        promote_passers_to_stage1b(
            res["rows"],
            out_dir=args.out_dir,
            queue_dir=args.queue_dir,
            ref_af3_json=args.ref_af3_json,
            gal3_msa_json=args.gal3_msa_json,
            priority=args.priority,
            enqueue=True,
        )
        if args.promote
        else {"n_newly_promoted": 0}
    )
    print(json.dumps({"score_meta": {k: v for k, v in res.items() if k != "rows"}, "promotion": promo}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
