#!/usr/bin/env python3
"""Pair passing Stage 1B Mini-Gal3 v2 head (`29_l1_1_sol01`) with `hbnet_cctri_5h_n18` & `cctri6h_mcmc1` and enqueue Stage 2."""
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
import run_fixed_head_trimer_design as fht  # noqa: E402
import run_mini_gal3_v2 as mg3v2  # noqa: E402
import run_optA_wt_upgraded_stalks as opta  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402
import score_fixed_head_stage1a_apo as s1a  # noqa: E402

DEFAULT_STAGE1B_TSV: Path = (
    REPO_ROOT / "glyco_binders" / "runs" / "mini_gal3_v2_pilot" / "stage1b_holo3x" / "stage1b_holo3x_summary.tsv"
)
DEFAULT_STAGE2_DIR: Path = (
    REPO_ROOT / "glyco_binders" / "runs" / "mini_gal3_v2_pilot" / "stage2_from_stage1b"
)
DEFAULT_QUEUE_DIR: Path = s1a.DEFAULT_QUEUE_DIR
DEFAULT_REF_AF3_JSON: Path = fht.DEFAULT_REF_AF3_JSON
DEFAULT_GAL3_MSA_JSON: Path = mg3v2.DEFAULT_GAL3_MSA_JSON
DEFAULT_MCMC6H_JSON: Path = s1_6h7h.DEFAULT_MCMC6H_STALK_JSON

HEAD_29_ID: str = "v2_split_nc_3h_29_l1_1_sol01"
HEAD_29_SEQ: str = (
    "SALIDEVAEFVVREFNERYEEGEKAGRIALDFQRGNDVAFHFNPRFNENNRRVIVSNTKLDNNWGREERQ"
    "DFDEFLEGDQLAIARRIVTSAYERTASVIGEEEARRVFTENLKALKAK"
)

LINKERS: tuple[tuple[str, str, str], ...] = (
    ("aeaak", "AEAAK", "5-aa direct helical continuation"),
    ("gsaeaak", "GSAEAAK", "7-aa C-cap GS turn + AEAAK short H3 bridge"),
    ("gsaaeaak", "GSAAAEAAK", "9-aa C-cap GS turn + AAAEAAK short H3 bridge"),
)

APO_SEED: int = 101
HOLO_SEEDS: tuple[int, ...] = (101, 202)
COLAB_WATERFALL: tuple[str, ...] = ("A100", "L4")
APO_BUCKETS: tuple[int, ...] = (512, 768)
HOLO_BUCKETS: tuple[int, ...] = (768, 1024)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: Any, *, indent: int = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(payload, indent=indent) + "\n" if indent else json.dumps(payload, separators=(",", ":")) + "\n"
    path.write_text(txt, encoding="utf-8")
    return path


def verify_mg3v2_subunit_hygiene(seq: str, *, label: str) -> dict[str, Any]:
    """Verify `0 Cys / 0 de novo Pro / 0 N-X-S/T sequon` with only the single native `FHFNP` Pro."""
    s = str(seq).strip().upper()
    meta = mg3v2.verify_v2_wt_motif_in_seq(s, label=label)
    nat_pro_1based = int(meta["s36_start_idx0"]) + 18  # 0-based idx 17 in GAL3_V2_WT_C173S_SEQ (FHFNP)
    if s[nat_pro_1based - 1] != "P":
        raise ValueError(f"{label}: expected native Pro at 1-based {nat_pro_1based}, found {s[nat_pro_1based - 1]}")
    hyg = w16.check_wave16_sequence_hygiene(
        s,
        label=label,
        native_pro_positions_1based=[nat_pro_1based],
    )
    if (
        int(hyg["n_cys"]) != 0
        or int(hyg["n_pro_de_novo"]) != 0
        or int(hyg["n_sequons"]) != 0
        or not bool(hyg["hygiene_ok"])
    ):
        raise ValueError(f"{label}: sequence hygiene failed: {hyg}")
    return {**hyg, "s36_start_idx0": int(meta["s36_start_idx0"]), "nat_pro_1based": nat_pro_1based}


def inspect_stage1b_passers_for_pairing(
    stage1b_tsv: Path = DEFAULT_STAGE1B_TSV,
) -> dict[str, Any]:
    """Check Stage 1B passing designs and geometric compatibility with short-H3/direct stalk pairing."""
    if not Path(stage1b_tsv).is_file():
        raise FileNotFoundError(f"Missing Stage 1B summary TSV: {stage1b_tsv}")
    with Path(stage1b_tsv).open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))

    passers: dict[str, dict[str, Any]] = {}
    for r in rows:
        if r.get("stage1b_pass") == "True":
            cid = str(r["cand_id"])
            passers[cid] = {
                "cand_id": cid,
                "seed": int(r["seed"]),
                "head_aligned_cterm_r_mean_A": float(r["head_aligned_cterm_r_mean_A"]),
                "head_aligned_cterm_z_mean_A": float(r["head_aligned_cterm_z_mean_A"]),
                "n_intact": int(r["n_intact"]),
                "gal_iptm_mean": float(r["gal_iptm_mean"]),
                "sequence": str(r["sequence"]),
            }

    pairing_decisions: dict[str, dict[str, Any]] = {}
    for cid, info in sorted(passers.items()):
        z_val = float(info["head_aligned_cterm_z_mean_A"])
        r_val = float(info["head_aligned_cterm_r_mean_A"])
        # Only heads whose C-term already exits near z >= +12 A and r <= 23 A (comparable to 104_m01 A80 r=21.6, z=+12.9)
        # can bridge to coiled-coil N-term (r~9.96, z~19.0) with a short H3 / turn+helix.
        eligible = (z_val >= 12.0) and (r_val <= 23.0)
        pairing_decisions[cid] = {
            **info,
            "short_h3_eligible": eligible,
            "reason": (
                f"C-term at (r={r_val:.2f}, z=+{z_val:.2f}) matches w16b A80 landing neighborhood (14.35 A gap to G88)"
                if eligible
                else f"C-term exits low/outward at (r={r_val:.2f}, z=+{z_val:.2f}), ~22 A downward from G88; needs full RFD4 U-turn elbow"
            ),
        }
    return {"passers": passers, "pairing_decisions": pairing_decisions}


def build_29_stage2_constructs(
    *,
    mcmc6h_json: Path = DEFAULT_MCMC6H_JSON,
    head_seq: str = HEAD_29_SEQ,
) -> list[dict[str, Any]]:
    """Build `29_l1_1_sol01` + `{AEAAK, GSAEAAK, GSAAAEAAK}` + `{hbnet_cctri_5h_n18, cctri6h_mcmc1}` constructs."""
    verify_mg3v2_subunit_hygiene(head_seq, label=HEAD_29_ID)
    stalks: tuple[tuple[str, str, str], ...] = (
        ("hbnet5h", "hbnet_cctri_5h_n18", opta.HBNET_5H_N18_SEQ),
        ("cctri6h", "cctri6h_mcmc1", s1_6h7h.load_cctri6h_mcmc1_seq(mcmc6h_json)),
    )
    constructs: list[dict[str, Any]] = []
    for link_short, link_seq, link_desc in LINKERS:
        for stalk_short, stalk_id, stalk_seq in stalks:
            cid = f"mg3v2_29_{link_short}_{stalk_short}"
            full_seq = f"{head_seq}{link_seq}{stalk_seq}"
            hyg = verify_mg3v2_subunit_hygiene(full_seq, label=cid)
            constructs.append(
                {
                    "cand_id": cid,
                    "head_id": HEAD_29_ID,
                    "linker_id": link_short,
                    "linker_seq": link_seq,
                    "linker_desc": link_desc,
                    "stalk_short": stalk_short,
                    "stalk_id": stalk_id,
                    "stalk_len": len(stalk_seq),
                    "subunit_len": len(full_seq),
                    "s36_start_idx0": hyg["s36_start_idx0"],
                    "n_cys": int(hyg["n_cys"]),
                    "n_denovo_pro": int(hyg["n_pro_de_novo"]),
                    "n_sequons": int(hyg["n_sequons"]),
                    "sequence": full_seq,
                }
            )
    return constructs


def materialize_and_enqueue_29_stage2(
    *,
    stage1b_tsv: Path = DEFAULT_STAGE1B_TSV,
    out_dir: Path = DEFAULT_STAGE2_DIR,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    ref_af3_json: Path = DEFAULT_REF_AF3_JSON,
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
    mcmc6h_json: Path = DEFAULT_MCMC6H_JSON,
    apo_seed: int = APO_SEED,
    holo_seeds: Sequence[int] = HOLO_SEEDS,
    priority: str = "high",
    gpu_waterfall: Sequence[str] = COLAB_WATERFALL,
    enqueue: bool = True,
    build_spec_fn: Callable[..., dict[str, Any]] = cpm.build_job_spec,
    enqueue_fn: Callable[..., Path] = cpm.enqueue_job,
) -> dict[str, Any]:
    """Materialize Stage 2 Apo 3x + Holo Sushi4+A3G3F JSONs and enqueue onto Colab."""
    pairing_info = inspect_stage1b_passers_for_pairing(stage1b_tsv)
    if HEAD_29_ID not in pairing_info["passers"]:
        raise RuntimeError(f"{HEAD_29_ID} did not pass Stage 1B in {stage1b_tsv}")

    constructs = build_29_stage2_constructs(mcmc6h_json=mcmc6h_json)
    out_dir = Path(out_dir)
    apo_dir = out_dir / "af3_apo3x_inputs"
    holo_dir = out_dir / "af3_holo_inputs"
    shards_root = out_dir / "stage2_shards"
    out_colab_root = out_dir / "stage2_af3_out_colab"
    specs_dir = out_dir / "stage2_queue_specs"
    for d in (apo_dir, holo_dir, shards_root, out_colab_root, specs_dir):
        d.mkdir(parents=True, exist_ok=True)

    template = json.loads(Path(ref_af3_json).read_text(encoding="utf-8"))
    target_entry = dict(template["sequences"][0])
    ligand_entries = [dict(x) for x in template["sequences"][4:]]
    bonded_pairs = list(template["bondedAtomPairs"])

    apo_jsons: list[Path] = []
    holo_jsons: list[Path] = []
    for c in constructs:
        cid = str(c["cand_id"])
        seq = str(c["sequence"])
        unp_msa = mg3v2._build_v2_block_diagonal_msa(
            full_seq=seq,
            s36_start_idx0=int(c["s36_start_idx0"]),
            gal3_msa_json=gal3_msa_json,
            mask_local_idx0=(),
        )

        apo_name = f"{cid}_apo_3x_s{int(apo_seed)}"
        apo_p = _write_json(
            apo_dir / f"{apo_name}.json",
            {
                "name": apo_name,
                "modelSeeds": [int(apo_seed)],
                "dialect": "alphafold3",
                "version": 1,
                "sequences": [
                    {
                        "protein": {
                            "id": ch_id,
                            "sequence": seq,
                            "unpairedMsa": unp_msa,
                            "pairedMsa": "",
                            "templates": [],
                        }
                    }
                    for ch_id in ("A", "B", "C")
                ],
            },
            indent=0,
        )
        apo_jsons.append(apo_p)

        for hs in holo_seeds:
            holo_name = f"{cid}_pos_n624_a3g3f_s{int(hs)}"
            holo_p = _write_json(
                holo_dir / f"{holo_name}.json",
                {
                    "name": holo_name,
                    "modelSeeds": [int(hs)],
                    "dialect": "alphafold3",
                    "version": 1,
                    "sequences": [
                        target_entry,
                        *[
                            {
                                "protein": {
                                    "id": ch_id,
                                    "sequence": seq,
                                    "unpairedMsa": unp_msa,
                                    "pairedMsa": "",
                                    "templates": [],
                                }
                            }
                            for ch_id in ("B", "C", "D")
                        ],
                        *ligand_entries,
                    ],
                    "bondedAtomPairs": bonded_pairs,
                },
                indent=0,
            )
            holo_jsons.append(holo_p)

    shards_meta: list[dict[str, Any]] = []

    def _enqueue_chunks(jsons: list[Path], *, prefix: str, chunk_size: int, buckets: Sequence[int], label: str) -> None:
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
                priority=priority,
                gpu_waterfall=list(gpu_waterfall),
                input_dir=shard_in,
                output_dir=shard_out,
                buckets=[int(b) for b in buckets],
            )
            spec["human_label"] = label
            spec_p = _write_json(specs_dir / f"{job_id}.json", spec)
            pending_p = enqueue_fn(Path(queue_dir), spec, overwrite=True) if enqueue else None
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
                    "output_dir": str(shard_out),
                    "queue_spec_json": str(spec_p),
                    "pending_json": str(pending_p) if pending_p is not None else None,
                    "enqueued": pending_p is not None,
                }
            )

    _enqueue_chunks(
        apo_jsons,
        prefix="mg3v2_29_s2_apo3x",
        chunk_size=6,
        buckets=APO_BUCKETS,
        label="Mini-Gal3 v2 29_l1_1_sol01 Stage 2 Apo 3x (5h/6h stalks)",
    )
    _enqueue_chunks(
        holo_jsons,
        prefix="mg3v2_29_s2_holo",
        chunk_size=6,
        buckets=HOLO_BUCKETS,
        label="Mini-Gal3 v2 29_l1_1_sol01 Stage 2 Holo Sushi4+A3G3F (5h/6h stalks)",
    )

    manifest = {
        "generated_utc": _utc_now(),
        "stage": "mg3v2_29_stage2_from_stage1b",
        "pairing_decisions": pairing_info["pairing_decisions"],
        "n_constructs": len(constructs),
        "n_apo_jsons": len(apo_jsons),
        "n_holo_jsons": len(holo_jsons),
        "n_shards": len(shards_meta),
        "enqueued_to_pending": bool(enqueue and shards_meta),
        "constructs": constructs,
        "shards": shards_meta,
    }
    _write_json(out_dir / "stage2_enqueue_manifest.json", manifest)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build & enqueue Stage 2 for Stage-1B passing 29_l1_1_sol01.")
    ap.add_argument("--stage1b-tsv", type=Path, default=DEFAULT_STAGE1B_TSV)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_STAGE2_DIR)
    ap.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    ap.add_argument("--ref-af3-json", type=Path, default=DEFAULT_REF_AF3_JSON)
    ap.add_argument("--gal3-msa-json", type=Path, default=DEFAULT_GAL3_MSA_JSON)
    ap.add_argument("--mcmc6h-json", type=Path, default=DEFAULT_MCMC6H_JSON)
    ap.add_argument("--priority", type=str, default="high")
    ap.add_argument("--no-enqueue", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    res = materialize_and_enqueue_29_stage2(
        stage1b_tsv=args.stage1b_tsv,
        out_dir=args.out_dir,
        queue_dir=args.queue_dir,
        ref_af3_json=args.ref_af3_json,
        gal3_msa_json=args.gal3_msa_json,
        mcmc6h_json=args.mcmc6h_json,
        priority=args.priority,
        enqueue=not args.no_enqueue,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
