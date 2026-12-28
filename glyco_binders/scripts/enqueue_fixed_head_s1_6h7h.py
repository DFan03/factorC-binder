#!/usr/bin/env python3
"""Build & enqueue 6-heptad and 7-heptad Strategy-1 (`104_m01 [1..80] + H3 elbow`) trimers.

Stalks tested on the 2 PI-marked Strategy-1 leads (`s1_elbow_10_14_bb06_sol02`, `s1_elbow_10_14_bb08_sol01`):
  1. `cctri6h_mcmc1` (`47 aa`): exact 6-heptad Step-A stalk (`GEIAAIKQEIAAIKKEIAAIKWEIAAIKQEIAAIKKEIAAIKQEIAA`).
  2. `cctri7h_ext` (`54 aa`): canonical 7-heptad `CC-Tri` extension via `extend_coiled_coil_heptads(..., 7)`
     (`GEIAAIKQEIAAIKKEIAAIKWEIAAIKQEIAAIKKEIAAIKQEIAAIKQEIAA`).
     Note: `w16b_wt_16a_104_m01_h7_cctri` was verified directly from its AF3 JSON; its `h7_cctri` suffix
     is `HINGE_H7 (EAAAKGS, 7 aa) + 4-heptad CC-Tri (GEIAAIKQEIAAIKKEIAAIKWEIAAIKQG, 30 aa)` (already
     tested on Strategy-1 `bb06_sol02` & `bb08_sol01` in Stage 2), NOT a 7-heptad coiled-coil stalk.

Keeps `104_m01 [1..80] + H3 elbow` 100% unchanged, enforces `0 Cys / 0 de novo Pro / 0 sequon`, and enqueues:
  - `fht_s1_6h7h_apo3x_s01` (4 JSONs, `s101`)
  - `fht_s1_6h7h_apo2x_s01` (4 JSONs, `s101`)
  - `fht_s1_6h7h_holo_s01`  (4 JSONs, `s101`)
  - `fht_s1_6h7h_holo_s02`  (4 JSONs, `s202`)
at `priority="high"` with `gpu_waterfall=["A100", "L4"]`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

_THIS_FILE = Path(__file__).resolve()
GLYCO_SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else GLYCO_SCRIPTS_DIR
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(HALL_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_pool_manager as cpm  # noqa: E402
import run_fixed_head_trimer_design as fht  # noqa: E402
import run_linker_bisect as lb  # noqa: E402
import run_mini_gal3_v2 as mg3v2  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402
import upgrade_and_promote_fixed_head_5h as up5h  # noqa: E402

DEFAULT_OUT_DIR: Path = fht.DEFAULT_OUT_DIR
DEFAULT_QUEUE_DIR: Path = up5h.DEFAULT_QUEUE_DIR
DEFAULT_REF_AF3_JSON: Path = fht.DEFAULT_REF_AF3_JSON
DEFAULT_MCMC6H_STALK_JSON: Path = lb.DEFAULT_MCMC6H_STALK_JSON

S1_6H7H_BASE_CANDS: tuple[str, ...] = (
    "s1_elbow_10_14_bb06_sol02",
    "s1_elbow_10_14_bb08_sol01",
)
COLAB_WATERFALL: tuple[str, ...] = ("A100", "L4")
HOLO_SEEDS: tuple[int, ...] = (101, 202)
APO_SEED: int = 101


def load_cctri6h_mcmc1_seq(mcmc6h_json: Path = DEFAULT_MCMC6H_STALK_JSON) -> str:
    """Load exact 47-aa `cctri6h_mcmc1` sequence and verify `0 Cys / 0 Pro / 0 sequon`."""
    data = json.loads(Path(mcmc6h_json).read_text(encoding="utf-8"))
    seq = str(data["sequences"][0]["protein"]["sequence"]).strip().upper()
    if len(seq) != 47:
        raise ValueError(f"Expected 47-aa cctri6h_mcmc1 sequence, got len={len(seq)}: {seq}")
    hyg = w16.check_wave16_sequence_hygiene(seq, label="stalk_cctri6h_mcmc1")
    if not hyg["hygiene_ok"]:
        raise ValueError(f"cctri6h_mcmc1 failed 0/0/0 hygiene: {hyg}")
    return seq


def build_cctri7h_seq() -> str:
    """Build canonical 54-aa 7-heptad `CC-Tri` stalk and verify `0 Cys / 0 Pro / 0 sequon`."""
    base = str(mg3v2.COILED_COIL_TEMPLATES["CC-Tri-32"]["sequence"]).strip().upper()
    phase = int(mg3v2.COILED_COIL_TEMPLATES["CC-Tri-32"]["heptad_phase"])
    insert_blocks = ("IAAIKQE", "IAAIKKE")
    insert_idx = phase + 3 * 7
    extension = "".join(insert_blocks[i % len(insert_blocks)] for i in range(3))
    seq7h = base[:insert_idx] + extension + base[insert_idx:]
    if len(seq7h) != 54:
        raise ValueError(f"Expected 54-aa 7-heptad CC-Tri sequence, got len={len(seq7h)}")
    hyg = w16.check_wave16_sequence_hygiene(seq7h, label="stalk_cctri7h_ext")
    if not hyg["hygiene_ok"]:
        raise ValueError(f"cctri7h_ext failed 0/0/0 hygiene: {hyg}")
    return seq7h


def verify_w16b_h7_cctri_reference(ref_af3_json: Path = DEFAULT_REF_AF3_JSON) -> dict[str, Any]:
    """Inspect `w16b_wt_16a_104_m01_h7_cctri` AF3 JSON and report exact tail decomposition."""
    data = json.loads(Path(ref_af3_json).read_text(encoding="utf-8"))
    seq_b = str(data["sequences"][1]["protein"]["sequence"]).strip().upper()
    if not seq_b.startswith(fht.HEAD_104_M01_SEQ):
        raise ValueError("Reference w16b chain B does not start with HEAD_104_M01_SEQ")
    tail = seq_b[len(fht.HEAD_104_M01_SEQ) :]
    hyg_full = up5h.verify_fixed_head_sequence_hygiene(
        seq_b, strategy="strategy1_104_H3_elbow", label="w16b_wt_16a_104_m01_h7_cctri"
    )
    return {
        "full_len": len(seq_b),
        "tail_after_head": tail,
        "tail_len": len(tail),
        "is_h7_hinge_plus_4h_cctri": tail == ("EAAAKGS" + fht.CCTRI_SEQ),
        "hinge_seq": tail[:7],
        "cctri_seq": tail[7:],
        "cctri_len": len(tail[7:]),
        "hygiene": hyg_full,
    }


def replace_4h_cctri_with_stalk(
    seq_4h: str,
    stalk_seq: str,
    *,
    strategy: str,
    label: str,
) -> tuple[str, str]:
    """Replace ONLY the 30-aa 4-heptad `CCTRI_SEQ` tail while preserving `104_m01 + H3 elbow`."""
    base = str(seq_4h).strip().upper()
    stalk = str(stalk_seq).strip().upper()
    if not base.endswith(fht.CCTRI_SEQ):
        raise ValueError(f"{label}: expected 4-heptad CCTRI_SEQ tail ({fht.CCTRI_SEQ}), got ...{base[-32:]}")
    head_connector = base[: -len(fht.CCTRI_SEQ)]
    upgraded = head_connector + stalk
    up5h.verify_fixed_head_sequence_hygiene(upgraded, strategy=strategy, label=label)
    return upgraded, head_connector


def enqueue_s1_6h7h(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    ref_af3_json: Path = DEFAULT_REF_AF3_JSON,
    mcmc6h_json: Path = DEFAULT_MCMC6H_STALK_JSON,
    gal3_msa_json: Path = w16.DEFAULT_GAL3_MSA_JSON,
    base_cand_ids: Sequence[str] = S1_6H7H_BASE_CANDS,
    holo_seeds: Sequence[int] = HOLO_SEEDS,
    apo_seed: int = APO_SEED,
    priority: str | int = "high",
    gpu_waterfall: Sequence[str] = COLAB_WATERFALL,
    enqueue: bool = True,
    build_spec_fn: Callable[..., dict[str, Any]] = cpm.build_job_spec,
    enqueue_fn: Callable[..., Path] = cpm.enqueue_job,
) -> dict[str, Any]:
    """Build and enqueue 6-heptad (`47 aa`) and 7-heptad (`54 aa`) Strategy-1 trimer shards."""
    out_dir = Path(out_dir)
    q_dir = Path(queue_dir)
    by_cid = up5h._load_summary_by_cand(out_dir / "summary.tsv")
    ref_info = verify_w16b_h7_cctri_reference(ref_af3_json)
    seq_6h = load_cctri6h_mcmc1_seq(mcmc6h_json)
    seq_7h = build_cctri7h_seq()

    stalk_specs = (
        ("mcmc6h", "cctri6h_mcmc1", seq_6h),
        ("cctri7h", "cctri7h_ext", seq_7h),
    )

    tpl = json.loads(Path(ref_af3_json).read_text(encoding="utf-8"))
    target_entry = dict(tpl["sequences"][0])
    ligand_entries = [dict(x) for x in tpl["sequences"][4:]]
    bonded_pairs = list(tpl["bondedAtomPairs"])

    stage_root = out_dir / "af3_ready" / "stage2_s1_6h7h"
    holo_dir = stage_root / "holo_n624_a3g3f"
    apo3x_dir = stage_root / "apo_3x"
    apo2x_dir = stage_root / "apo_2x"
    for d in (holo_dir, apo3x_dir, apo2x_dir):
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*.json"):
            old.unlink()

    constructs: list[dict[str, Any]] = []
    holo_s101: list[Path] = []
    holo_s202: list[Path] = []
    apo3x_jsons: list[Path] = []
    apo2x_jsons: list[Path] = []

    for base_cid in base_cand_ids:
        meta = by_cid.get(base_cid)
        if meta is None:
            raise KeyError(f"Base candidate {base_cid!r} not found in {out_dir / 'summary.tsv'}")
        base_seq = str(meta["sequence"]).strip().upper()
        strat = str(meta["strategy"]).strip()
        if strat != "strategy1_104_H3_elbow":
            raise ValueError(f"Expected strategy1_104_H3_elbow for {base_cid}, got {strat!r}")

        for stalk_short, stalk_name, stalk_seq in stalk_specs:
            cid = f"{base_cid}_{stalk_short}"
            up_seq, head_elbow_seq = replace_4h_cctri_with_stalk(
                base_seq, stalk_seq, strategy=strat, label=cid
            )
            hyg = up5h.verify_fixed_head_sequence_hygiene(up_seq, strategy=strat, label=cid)
            unp_msa = fht._build_fixed_head_msa(
                full_seq=up_seq, strategy=strat, gal3_msa_json=gal3_msa_json
            )

            for s in holo_seeds:
                jname = f"{cid}_pos_n624_a3g3f_s{int(s)}"
                jp = holo_dir / f"{jname}.json"
                up5h._write_json(
                    jp,
                    up5h._build_holo_af3_json(
                        name=jname,
                        seq=up_seq,
                        unpaired_msa=unp_msa,
                        seed=int(s),
                        target_entry=target_entry,
                        ligand_entries=ligand_entries,
                        bonded_pairs=bonded_pairs,
                    ),
                )
                if int(s) == int(holo_seeds[0]):
                    holo_s101.append(jp)
                else:
                    holo_s202.append(jp)

            a3_name = f"{cid}_apo_3x_s{int(apo_seed)}"
            a3_p = apo3x_dir / f"{a3_name}.json"
            up5h._write_json(
                a3_p,
                up5h._build_apo_multimer_af3_json(
                    name=a3_name,
                    seq=up_seq,
                    unpaired_msa=unp_msa,
                    seed=int(apo_seed),
                    chain_ids=("A", "B", "C"),
                ),
            )
            apo3x_jsons.append(a3_p)

            a2_name = f"{cid}_apo_2x_s{int(apo_seed)}"
            a2_p = apo2x_dir / f"{a2_name}.json"
            up5h._write_json(
                a2_p,
                up5h._build_apo_multimer_af3_json(
                    name=a2_name,
                    seq=up_seq,
                    unpaired_msa=unp_msa,
                    seed=int(apo_seed),
                    chain_ids=("A", "B"),
                ),
            )
            apo2x_jsons.append(a2_p)

            constructs.append(
                {
                    "cand_id": cid,
                    "base_cand_id": base_cid,
                    "stalk_short": stalk_short,
                    "stalk_id": stalk_name,
                    "head_elbow_len": len(head_elbow_seq),
                    "head_elbow_seq": head_elbow_seq,
                    "stalk_len": len(stalk_seq),
                    "stalk_seq": stalk_seq,
                    "subunit_len": len(up_seq),
                    "sequence": up_seq,
                    **hyg,
                }
            )

    shards: list[dict[str, Any]] = []
    if enqueue:
        shards_root = out_dir / "stage2_s1_6h7h_shards"
        colab_root = out_dir / "stage2_s1_6h7h_af3_out_colab"
        specs_dir = out_dir / "stage2_s1_6h7h_queue_specs"
        shard_plans = [
            (
                "fht_s1_6h7h_apo3x_s01",
                apo3x_jsons,
                "Fixed-Head Strategy 1 6h/7h Apo 3x Trimer Check",
            ),
            (
                "fht_s1_6h7h_apo2x_s01",
                apo2x_jsons,
                "Fixed-Head Strategy 1 6h/7h Apo 2x Dimer Counter-Screen",
            ),
            (
                "fht_s1_6h7h_holo_s01",
                holo_s101,
                "Fixed-Head Strategy 1 6h/7h Holo Sushi4+A3G3F (seed 101)",
            ),
            (
                "fht_s1_6h7h_holo_s02",
                holo_s202,
                "Fixed-Head Strategy 1 6h/7h Holo Sushi4+A3G3F (seed 202)",
            ),
        ]
        for jid, jlist, label in shard_plans:
            shards.append(
                up5h._enqueue_shard_dir(
                    job_id=jid,
                    json_paths=jlist,
                    shard_in_dir=shards_root / jid,
                    shard_out_dir=colab_root / jid,
                    spec_out_path=specs_dir / f"{jid}.json",
                    queue_dir=q_dir,
                    human_label=label,
                    priority=priority,
                    gpu_waterfall=gpu_waterfall,
                    overwrite=True,
                    build_spec_fn=build_spec_fn,
                    enqueue_fn=enqueue_fn,
                )
            )

    manifest = {
        "status": "S1_6H7H_ENQUEUED" if enqueue else "S1_6H7H_STAGED",
        "created_utc": up5h._utc_now(),
        "w16b_h7_cctri_audit": ref_info,
        "n_constructs": len(constructs),
        "n_holo_jsons": len(holo_s101) + len(holo_s202),
        "n_apo3x_jsons": len(apo3x_jsons),
        "n_apo2x_jsons": len(apo2x_jsons),
        "constructs": constructs,
        "shards": shards,
    }
    up5h._write_json(out_dir / "stage2_s1_6h7h_enqueue_manifest.json", manifest)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build & enqueue Strategy 1 6h/7h stalk test shards.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    ap.add_argument("--ref-af3-json", type=Path, default=DEFAULT_REF_AF3_JSON)
    ap.add_argument("--mcmc6h-json", type=Path, default=DEFAULT_MCMC6H_STALK_JSON)
    ap.add_argument("--no-enqueue", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    res = enqueue_s1_6h7h(
        out_dir=args.out_dir,
        queue_dir=args.queue_dir,
        ref_af3_json=args.ref_af3_json,
        mcmc6h_json=args.mcmc6h_json,
        enqueue=not args.no_enqueue,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
