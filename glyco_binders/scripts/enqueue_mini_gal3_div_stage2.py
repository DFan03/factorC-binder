#!/usr/bin/env python3
"""Build & enqueue Stage 2 direct stalk fusions for the 5 Stage 1B passing Mini-Gal3 diversity heads.

Pairs each of the 5 Stage 1B Holo-3x passing backbones (spanning bins 1, 2, 3; 87-108 aa):
  1. `bin2_89_104_bb01_sol02` (97 aa)
  2. `bin2_89_104_bb11_sol02` (104 aa)
  3. `bin2_89_104_bb06_sol02` (100 aa)
  4. `bin1_75_88_bb03_sol01`  (87 aa)
  5. `bin3_105_120_bb08_sol01` (108 aa)

with both `hbnet_cctri_5h_n18` (40 aa) and `cctri6h_mcmc1` (47 aa) via direct flush fusion
(NO floppy GS linker) -> 10 constructs, verifying `n_cys == 0`, `n_denovo_pro == 0`,
`n_sequons == 0`, and enqueuing:
  - `mg3_div_s2_apo3x_s01..02` (`10` Apo 3x JSONs)
  - `mg3_div_s2_apo2x_s01..02` (`10` Apo 2x JSONs)
  - `mg3_div_s2_holo_s01..04`  (`20` Holo Sushi4+A3G3F s101+s202 JSONs)
into `glyco_binders/runs/wave15_multivalent_s4lock/pool_queue/pending/` at
`priority="high"`, `priority_score=340`, `gpu_waterfall=["A100", "L4"]`.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

_THIS_FILE = Path(__file__).resolve()
GLYCO_SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else GLYCO_SCRIPTS_DIR
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(HALL_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_pool_manager as cpm  # noqa: E402
import enqueue_fixed_head_s1_6h7h as s1_6h7h  # noqa: E402
import enqueue_mg3v2_29_stage2 as e29  # noqa: E402
import run_fixed_head_trimer_design as fht  # noqa: E402
import run_mini_gal3_v2 as mg3v2  # noqa: E402
import run_optA_wt_upgraded_stalks as opta  # noqa: E402
import score_fixed_head_stage1a_apo as s1a  # noqa: E402
import upgrade_and_promote_fixed_head_5h as up5h  # noqa: E402

SELECTED_HEAD_IDS: tuple[str, ...] = (
    "bin2_89_104_bb01_sol02",
    "bin2_89_104_bb11_sol02",
    "bin2_89_104_bb06_sol02",
    "bin1_75_88_bb03_sol01",
    "bin3_105_120_bb08_sol01",
)

DEFAULT_STAGE1B_TSV: Path = (
    REPO_ROOT / "glyco_binders" / "runs" / "mini_gal3_div_75_120" / "stage1b_holo3x_summary.tsv"
)
DEFAULT_STAGE2_DIR: Path = (
    REPO_ROOT / "glyco_binders" / "runs" / "mini_gal3_div_75_120" / "stage2_stalk_fusion"
)
DEFAULT_QUEUE_DIR: Path = s1a.DEFAULT_QUEUE_DIR
DEFAULT_REF_AF3_JSON: Path = fht.DEFAULT_REF_AF3_JSON
DEFAULT_GAL3_MSA_JSON: Path = mg3v2.DEFAULT_GAL3_MSA_JSON
DEFAULT_MCMC6H_JSON: Path = s1_6h7h.DEFAULT_MCMC6H_STALK_JSON

APO_SEED: int = 101
HOLO_SEEDS: tuple[int, ...] = (101, 202)
STAGE2_WATERFALL: tuple[str, ...] = ("A100", "L4")
STAGE2_PRIORITY_SCORE: int = 340
APO_BUCKETS: tuple[int, ...] = (512, 768)
HOLO_BUCKETS: tuple[int, ...] = (768, 1024)
SHARD_CHUNK_SIZE: int = 5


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


def load_selected_stage1b_heads(
    stage1b_tsv: Path = DEFAULT_STAGE1B_TSV,
    head_ids: Sequence[str] = SELECTED_HEAD_IDS,
) -> list[dict[str, Any]]:
    """Load and validate Stage 1B passing sequences for the selected diversity heads."""
    tsv_p = Path(stage1b_tsv)
    if not tsv_p.is_file():
        raise FileNotFoundError(f"Missing Stage 1B summary TSV: {tsv_p}")

    by_id: dict[str, list[dict[str, str]]] = {hid: [] for hid in head_ids}
    with tsv_p.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            cid = str(row.get("cand_id", "")).strip()
            if cid in by_id and str(row.get("stage1b_pass", "")).strip().lower() == "true":
                by_id[cid].append(row)

    heads: list[dict[str, Any]] = []
    for hid in head_ids:
        rows = by_id[hid]
        if not rows:
            raise RuntimeError(f"Head {hid!r} has no stage1b_pass=True row in {tsv_p}")
        seqs = {str(r["sequence"]).strip().upper() for r in rows}
        if len(seqs) != 1:
            raise ValueError(f"Head {hid!r} has inconsistent sequences across seeds: {seqs}")
        seq = next(iter(seqs))
        hyg = e29.verify_mg3v2_subunit_hygiene(seq, label=hid)
        best_row = max(rows, key=lambda r: float(r.get("gal_iptm_mean") or 0.0))
        heads.append(
            {
                "cand_id": hid,
                "head_len": len(seq),
                "sequence": seq,
                "n_passing_seeds": len(rows),
                "best_seed": int(best_row["seed"]),
                "gal_iptm_mean": float(best_row["gal_iptm_mean"]),
                "head_aligned_cterm_r_mean_A": float(best_row["head_aligned_cterm_r_mean_A"]),
                "head_aligned_cterm_z_mean_A": float(best_row["head_aligned_cterm_z_mean_A"]),
                "s36_start_idx0": int(hyg["s36_start_idx0"]),
            }
        )
    return heads


def build_mg3_div_stage2_constructs(
    heads: Sequence[Mapping[str, Any]],
    *,
    mcmc6h_json: Path = DEFAULT_MCMC6H_JSON,
) -> list[dict[str, Any]]:
    """Pair each head with `hbnet_cctri_5h_n18` and `cctri6h_mcmc1` via direct flush fusion."""
    seq_5h = str(opta.HBNET_5H_N18_SEQ).strip().upper()
    seq_6h = s1_6h7h.load_cctri6h_mcmc1_seq(mcmc6h_json)
    stalk_specs = (
        ("hbnet5h", "hbnet_cctri_5h_n18", seq_5h),
        ("mcmc6h", "cctri6h_mcmc1", seq_6h),
    )

    constructs: list[dict[str, Any]] = []
    for head in heads:
        base_cid = str(head["cand_id"]).strip()
        head_seq = str(head["sequence"]).strip().upper()
        for stalk_short, stalk_id, stalk_seq in stalk_specs:
            cid = f"{base_cid}_{stalk_short}"
            full_seq = f"{head_seq}{stalk_seq}"
            hyg = e29.verify_mg3v2_subunit_hygiene(full_seq, label=cid)
            constructs.append(
                {
                    "cand_id": cid,
                    "base_cand_id": base_cid,
                    "linker_type": "direct_flush",
                    "linker_seq": "",
                    "stalk_short": stalk_short,
                    "stalk_id": stalk_id,
                    "head_len": len(head_seq),
                    "stalk_len": len(stalk_seq),
                    "subunit_len": len(full_seq),
                    "s36_start_idx0": int(hyg["s36_start_idx0"]),
                    "n_cys": int(hyg["n_cys"]),
                    "n_denovo_pro": int(hyg["n_pro_de_novo"]),
                    "n_sequons": int(hyg["n_sequons"]),
                    "hygiene_ok": bool(hyg["hygiene_ok"]),
                    "sequence": full_seq,
                }
            )
    return constructs


def enqueue_mg3_div_stage2(
    *,
    stage1b_tsv: Path = DEFAULT_STAGE1B_TSV,
    out_dir: Path = DEFAULT_STAGE2_DIR,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    ref_af3_json: Path = DEFAULT_REF_AF3_JSON,
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
    mcmc6h_json: Path = DEFAULT_MCMC6H_JSON,
    head_ids: Sequence[str] = SELECTED_HEAD_IDS,
    apo_seed: int = APO_SEED,
    holo_seeds: Sequence[int] = HOLO_SEEDS,
    priority_score: int = STAGE2_PRIORITY_SCORE,
    gpu_waterfall: Sequence[str] = STAGE2_WATERFALL,
    chunk_size: int = SHARD_CHUNK_SIZE,
    enqueue: bool = True,
    build_spec_fn: Callable[..., dict[str, Any]] = cpm.build_job_spec,
    enqueue_fn: Callable[..., Path] = cpm.enqueue_job,
) -> dict[str, Any]:
    """Materialize 10 Apo3x + 10 Apo2x + 20 Holo AF3 JSONs and enqueue 8 Stage 2 shards."""
    heads = load_selected_stage1b_heads(stage1b_tsv=stage1b_tsv, head_ids=head_ids)
    constructs = build_mg3_div_stage2_constructs(heads, mcmc6h_json=mcmc6h_json)

    tpl = json.loads(Path(ref_af3_json).read_text(encoding="utf-8"))
    target_entry = dict(tpl["sequences"][0])
    ligand_entries = [dict(x) for x in tpl["sequences"][4:]]
    bonded_pairs = list(tpl["bondedAtomPairs"])

    out_dir = Path(out_dir)
    q_dir = Path(queue_dir)
    apo3x_dir = out_dir / "af3_apo3x_inputs"
    apo2x_dir = out_dir / "af3_apo2x_inputs"
    holo_dir = out_dir / "af3_holo_inputs"
    shards_root = out_dir / "stage2_shards"
    out_colab_root = out_dir / "stage2_af3_out_colab"
    specs_dir = out_dir / "stage2_queue_specs"
    for d in (apo3x_dir, apo2x_dir, holo_dir, shards_root, out_colab_root, specs_dir):
        d.mkdir(parents=True, exist_ok=True)
        if d in (apo3x_dir, apo2x_dir, holo_dir):
            for old in d.glob("*.json"):
                old.unlink()

    apo3x_jsons: list[Path] = []
    apo2x_jsons: list[Path] = []
    holo_by_seed: dict[int, list[Path]] = {int(hs): [] for hs in holo_seeds}

    for c in constructs:
        cid = str(c["cand_id"])
        full_seq = str(c["sequence"])
        unp_msa = mg3v2._build_v2_block_diagonal_msa(
            full_seq=full_seq,
            s36_start_idx0=int(c["s36_start_idx0"]),
            gal3_msa_json=gal3_msa_json,
            mask_local_idx0=(),
        )

        a3_name = f"{cid}_apo_3x_s{int(apo_seed)}"
        apo3x_jsons.append(
            _write_json(
                apo3x_dir / f"{a3_name}.json",
                up5h._build_apo_multimer_af3_json(
                    name=a3_name,
                    seq=full_seq,
                    unpaired_msa=unp_msa,
                    seed=int(apo_seed),
                    chain_ids=("A", "B", "C"),
                ),
                indent=0,
            )
        )

        a2_name = f"{cid}_apo_2x_s{int(apo_seed)}"
        apo2x_jsons.append(
            _write_json(
                apo2x_dir / f"{a2_name}.json",
                up5h._build_apo_multimer_af3_json(
                    name=a2_name,
                    seq=full_seq,
                    unpaired_msa=unp_msa,
                    seed=int(apo_seed),
                    chain_ids=("A", "B"),
                ),
                indent=0,
            )
        )

        for hs in holo_seeds:
            h_name = f"{cid}_pos_n624_a3g3f_s{int(hs)}"
            hp = _write_json(
                holo_dir / f"{h_name}.json",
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
            holo_by_seed[int(hs)].append(hp)

    holo_jsons: list[Path] = []
    for hs in holo_seeds:
        holo_jsons.extend(holo_by_seed[int(hs)])

    shards_meta: list[dict[str, Any]] = []

    def _enqueue_chunks(
        jsons: list[Path],
        *,
        prefix: str,
        buckets: Sequence[int],
        label: str,
    ) -> None:
        chunks = [jsons[i : i + int(chunk_size)] for i in range(0, len(jsons), int(chunk_size))]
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
        prefix="mg3_div_s2_apo3x",
        buckets=APO_BUCKETS,
        label="Mini-Gal3 Diversity Stage 2 Apo 3x (direct 5h/6h)",
    )
    _enqueue_chunks(
        apo2x_jsons,
        prefix="mg3_div_s2_apo2x",
        buckets=APO_BUCKETS,
        label="Mini-Gal3 Diversity Stage 2 Apo 2x (direct 5h/6h)",
    )
    _enqueue_chunks(
        holo_jsons,
        prefix="mg3_div_s2_holo",
        buckets=HOLO_BUCKETS,
        label="Mini-Gal3 Diversity Stage 2 Holo Sushi4+A3G3F s101+s202 (direct 5h/6h)",
    )

    manifest = {
        "generated_utc": _utc_now(),
        "stage": "mini_gal3_div_stage2_direct_stalk",
        "selected_heads": [h["cand_id"] for h in heads],
        "n_constructs": len(constructs),
        "n_apo3x_jsons": len(apo3x_jsons),
        "n_apo2x_jsons": len(apo2x_jsons),
        "n_holo_jsons": len(holo_jsons),
        "n_shards": len(shards_meta),
        "priority": "high",
        "priority_score": int(priority_score),
        "gpu_waterfall": list(gpu_waterfall),
        "enqueued_to_pending": bool(enqueue and shards_meta),
        "constructs": constructs,
        "shards": shards_meta,
    }
    _write_json(out_dir / "stage2_enqueue_manifest.json", manifest)
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage1b-tsv", type=Path, default=DEFAULT_STAGE1B_TSV)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_STAGE2_DIR)
    ap.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    ap.add_argument("--priority-score", type=int, default=STAGE2_PRIORITY_SCORE)
    ap.add_argument("--no-enqueue", action="store_true")
    args = ap.parse_args()

    res = enqueue_mg3_div_stage2(
        stage1b_tsv=args.stage1b_tsv,
        out_dir=args.out_dir,
        queue_dir=args.queue_dir,
        priority_score=args.priority_score,
        enqueue=not args.no_enqueue,
    )
    print(json.dumps(
        {
            "n_constructs": res["n_constructs"],
            "n_apo3x_jsons": res["n_apo3x_jsons"],
            "n_apo2x_jsons": res["n_apo2x_jsons"],
            "n_holo_jsons": res["n_holo_jsons"],
            "n_shards": res["n_shards"],
            "shard_ids": [s["job_id"] for s in res["shards"]],
            "enqueued_to_pending": res["enqueued_to_pending"],
        },
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
