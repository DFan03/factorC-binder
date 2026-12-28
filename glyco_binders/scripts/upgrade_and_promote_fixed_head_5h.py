#!/usr/bin/env python3
"""Upgrade Strategy 1 Stage-2 trimers to 5-heptad stalks & promote Strategy 2 CP Stage-1B winners.

Action 1 (`upgrade-s1-5h`):
  - Keep exact `104_m01 [1..80] + H3 elbow` sequence of `s1_elbow_10_14_bb06_sol02`,
    `s1_elbow_10_14_bb08_sol01`, and `s1_elbow_10_14_bb16_sol02` 100% unchanged.
  - Replace ONLY the 30-aa 4-heptad `CC-Tri` tail with:
      1) `hbnet_cctri_5h_n18` (40 aa)
      2) `cctri5h_mcmc1` (40 aa)
  - Verify `n_cys == 0`, `n_denovo_pro == 0`, `n_sequons == 0` on all 6 sequences.
  - Enqueue into `pool_queue/pending/` (`priority="high"`, `["A100", "L4"]`):
      - `fht_s1_5h_holo_s01..s02` (`Holo Sushi 4 + A3G3F`, `s101` + `s202`, 12 JSONs)
      - `fht_s1_5h_apo3x_s01` (`Apo 3x`, `s101`, 6 JSONs)
      - `fht_s1_5h_apo2x_s01` (`Apo 2x`, `s101`, 6 JSONs)

Action 2 (`promote-s2-stage2`):
  - Read Strategy 2 `CP-104_S3S4` Stage 1B summary TSV (`stage1b_holo3x_s2_summary.tsv`).
  - Select passing Stage-1B winners (`intact=True`, `3/3` Gal, `0` clashes, `0` core-Fuc).
  - Build BOTH `+ 5-heptad hbnet_cctri_5h_n18` AND `+ 4-heptad CC-Tri` Stage-2 variants.
  - Verify `n_cys == 0`, `n_denovo_pro == 0`, `n_sequons == 0`.
  - Enqueue `Holo Sushi 4 + A3G3F` (`s101` + `s202`) + `Apo 3x` (`s101`) into
    `pool_queue/pending/` (`priority="high"`, `["A100", "L4"]`).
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
import run_fixed_head_trimer_design as fht  # noqa: E402
import run_optA_wt_upgraded_stalks as opta  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402
import score_fixed_head_stage1a_apo as s1a  # noqa: E402

DEFAULT_OUT_DIR: Path = fht.DEFAULT_OUT_DIR
DEFAULT_QUEUE_DIR: Path = s1a.DEFAULT_QUEUE_DIR
DEFAULT_REF_AF3_JSON: Path = fht.DEFAULT_REF_AF3_JSON
DEFAULT_MCMC_STALK_JSON: Path = opta.DEFAULT_MCMC_STALK_JSON

HBNET_5H_N18_SEQ: str = opta.HBNET_5H_N18_SEQ
COLAB_WATERFALL: tuple[str, ...] = ("A100", "L4")
HOLO_SEEDS: tuple[int, ...] = (101, 202)
APO_SEED: int = 101

S1_UPGRADE_BASE_CANDS: tuple[str, ...] = (
    "s1_elbow_10_14_bb06_sol02",
    "s1_elbow_10_14_bb08_sol01",
    "s1_elbow_10_14_bb16_sol02",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: Any, *, indent: int = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=indent) + "\n", encoding="utf-8")
    return path


def _load_summary_by_cand(summary_tsv: Path) -> dict[str, dict[str, str]]:
    if not Path(summary_tsv).is_file():
        raise FileNotFoundError(f"Summary TSV not found: {summary_tsv}")
    with Path(summary_tsv).open(encoding="utf-8", newline="") as fh:
        return {
            str(r["cand_id"]).strip(): dict(r)
            for r in csv.DictReader(fh, delimiter="\t")
            if str(r.get("cand_id") or "").strip()
        }


def verify_fixed_head_sequence_hygiene(
    seq: str,
    *,
    strategy: str,
    label: str,
) -> dict[str, Any]:
    """Enforce `n_cys == 0`, `n_denovo_pro == 0`, `n_sequons == 0` with native Pro preserved."""
    s = str(seq).strip().upper()
    if strategy == "strategy1_104_H3_elbow":
        if not s.startswith(fht.HEAD_104_M01_SEQ):
            raise ValueError(f"{label}: Strategy 1 sequence does not start with HEAD_104_M01_SEQ")
        nat_pro = [36]  # 0-based idx 35 in HEAD_104_M01_SEQ (FHFNP)
    elif strategy == "strategy2_CP_104_S3S4":
        if not s.startswith(fht.HEAD_D29_A80_SEQ):
            raise ValueError(f"{label}: Strategy 2 sequence does not start with HEAD_D29_A80_SEQ")
        nat_pro = [8]  # 0-based idx 7 in HEAD_D29_A80_SEQ (FHFNP)
    else:
        raise ValueError(f"{label}: unsupported strategy {strategy!r}")

    hyg = w16.check_wave16_sequence_hygiene(s, label=label, native_pro_positions_1based=nat_pro)
    n_cys = int(hyg["n_cys"])
    n_denovo_pro = int(hyg["n_pro_de_novo"])
    n_sequons = int(hyg["n_sequons"])
    if n_cys != 0 or n_denovo_pro != 0 or n_sequons != 0 or not bool(hyg["hygiene_ok"]):
        raise ValueError(
            f"{label}: sequence hygiene failed (n_cys={n_cys}, n_denovo_pro={n_denovo_pro}, n_sequons={n_sequons}): {hyg}"
        )
    return {
        "n_cys": n_cys,
        "n_denovo_pro": n_denovo_pro,
        "n_sequons": n_sequons,
        "hygiene_ok": True,
        "native_pro_positions_1based": nat_pro,
    }


def replace_4h_cctri_with_5h_stalk(
    seq_4h: str,
    stalk_5h_seq: str,
    *,
    strategy: str,
    label: str,
) -> tuple[str, str]:
    """Replace ONLY the 30-aa 4-heptad `CCTRI_SEQ` tail with a 40-aa 5-heptad stalk."""
    base = str(seq_4h).strip().upper()
    stalk = str(stalk_5h_seq).strip().upper()
    if not base.endswith(fht.CCTRI_SEQ):
        raise ValueError(f"{label}: expected 4-heptad CCTRI_SEQ tail ({fht.CCTRI_SEQ}), got ...{base[-32:]}")
    if len(stalk) != 40:
        raise ValueError(f"{label}: expected 40-aa 5-heptad stalk, got len={len(stalk)}")
    head_connector = base[: -len(fht.CCTRI_SEQ)]
    upgraded = head_connector + stalk
    verify_fixed_head_sequence_hygiene(upgraded, strategy=strategy, label=label)
    return upgraded, head_connector


def _build_holo_af3_json(
    *,
    name: str,
    seq: str,
    unpaired_msa: str,
    seed: int,
    target_entry: Mapping[str, Any],
    ligand_entries: Sequence[Mapping[str, Any]],
    bonded_pairs: Sequence[Any],
) -> dict[str, Any]:
    return {
        "name": str(name),
        "modelSeeds": [int(seed)],
        "dialect": "alphafold3",
        "version": 1,
        "sequences": [
            dict(target_entry),
            *[
                {
                    "protein": {
                        "id": ch_id,
                        "sequence": seq,
                        "unpairedMsa": unpaired_msa,
                        "pairedMsa": "",
                        "templates": [],
                    }
                }
                for ch_id in ("B", "C", "D")
            ],
            *[dict(x) for x in ligand_entries],
        ],
        "bondedAtomPairs": list(bonded_pairs),
    }


def _build_apo_multimer_af3_json(
    *,
    name: str,
    seq: str,
    unpaired_msa: str,
    seed: int,
    chain_ids: Sequence[str],
) -> dict[str, Any]:
    return {
        "name": str(name),
        "modelSeeds": [int(seed)],
        "dialect": "alphafold3",
        "version": 1,
        "sequences": [
            {
                "protein": {
                    "id": ch_id,
                    "sequence": seq,
                    "unpairedMsa": unpaired_msa,
                    "pairedMsa": "",
                    "templates": [],
                }
            }
            for ch_id in chain_ids
        ],
    }


def _enqueue_shard_dir(
    *,
    job_id: str,
    json_paths: Sequence[Path],
    shard_in_dir: Path,
    shard_out_dir: Path,
    spec_out_path: Path,
    queue_dir: Path,
    human_label: str,
    priority: str | int = "high",
    gpu_waterfall: Sequence[str] = COLAB_WATERFALL,
    overwrite: bool = True,
    build_spec_fn: Callable[..., dict[str, Any]] = cpm.build_job_spec,
    enqueue_fn: Callable[..., Path] = cpm.enqueue_job,
) -> dict[str, Any]:
    shard_in_dir.mkdir(parents=True, exist_ok=True)
    for old in shard_in_dir.glob("*.json"):
        old.unlink()
    for src in json_paths:
        shutil.copy2(src, shard_in_dir / src.name)

    spec = build_spec_fn(
        job_id=job_id,
        job_type="af3_validate",
        priority=priority,
        gpu_waterfall=list(gpu_waterfall),
        input_dir=shard_in_dir,
        output_dir=shard_out_dir,
    )
    spec["human_label"] = human_label
    spec["explicit_gpu_waterfall"] = True
    _write_json(spec_out_path, spec)
    pending_path = enqueue_fn(Path(queue_dir), spec, overwrite=overwrite)
    return {
        "job_id": spec["job_id"],
        "n_inputs": spec["n_inputs"],
        "max_tokens": spec["max_tokens"],
        "buckets": spec["buckets"],
        "priority": spec["priority"],
        "priority_score": spec["priority_score"],
        "gpu_waterfall": spec["gpu_waterfall"],
        "explicit_gpu_waterfall": spec["explicit_gpu_waterfall"],
        "inputs": [p.name for p in json_paths],
        "pending_json": str(pending_path),
        "input_dir": str(shard_in_dir),
        "output_dir": str(shard_out_dir),
    }


def upgrade_and_enqueue_s1_5h(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    ref_af3_json: Path = DEFAULT_REF_AF3_JSON,
    mcmc_json: Path = DEFAULT_MCMC_STALK_JSON,
    gal3_msa_json: Path = w16.DEFAULT_GAL3_MSA_JSON,
    base_cand_ids: Sequence[str] = S1_UPGRADE_BASE_CANDS,
    holo_seeds: Sequence[int] = HOLO_SEEDS,
    apo_seed: int = APO_SEED,
    priority: str | int = "high",
    gpu_waterfall: Sequence[str] = COLAB_WATERFALL,
    enqueue: bool = True,
    build_spec_fn: Callable[..., dict[str, Any]] = cpm.build_job_spec,
    enqueue_fn: Callable[..., Path] = cpm.enqueue_job,
) -> dict[str, Any]:
    """Upgrade the 3 Strategy 1 Stage-2 trimers to 5-heptad stalks and enqueue Holo + Apo 3x + Apo 2x."""
    out_dir = Path(out_dir)
    q_dir = Path(queue_dir)
    by_cid = _load_summary_by_cand(out_dir / "summary.tsv")
    mcmc_seq = opta.load_cctri5h_mcmc1_seq(mcmc_json)
    stalk_specs = (
        ("hbnet5h", "hbnet_cctri_5h_n18", HBNET_5H_N18_SEQ),
        ("mcmc5h", "cctri5h_mcmc1", mcmc_seq),
    )

    tpl = json.loads(Path(ref_af3_json).read_text(encoding="utf-8"))
    target_entry = dict(tpl["sequences"][0])
    ligand_entries = [dict(x) for x in tpl["sequences"][4:]]
    bonded_pairs = list(tpl["bondedAtomPairs"])

    stage_root = out_dir / "af3_ready" / "stage2_s1_5h"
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
            up_seq, head_elbow_seq = replace_4h_cctri_with_5h_stalk(
                base_seq, stalk_seq, strategy=strat, label=cid
            )
            hyg = verify_fixed_head_sequence_hygiene(up_seq, strategy=strat, label=cid)
            unp_msa = fht._build_fixed_head_msa(
                full_seq=up_seq, strategy=strat, gal3_msa_json=gal3_msa_json
            )

            for s in holo_seeds:
                jname = f"{cid}_pos_n624_a3g3f_s{int(s)}"
                jp = holo_dir / f"{jname}.json"
                _write_json(
                    jp,
                    _build_holo_af3_json(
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
            _write_json(
                a3_p,
                _build_apo_multimer_af3_json(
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
            _write_json(
                a2_p,
                _build_apo_multimer_af3_json(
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
                    "subunit_len": len(up_seq),
                    "sequence": up_seq,
                    **hyg,
                }
            )

    shards: list[dict[str, Any]] = []
    if enqueue:
        shards_root = out_dir / "stage2_s1_5h_shards"
        colab_root = out_dir / "stage2_s1_5h_af3_out_colab"
        specs_dir = out_dir / "stage2_s1_5h_queue_specs"
        shard_plans = [
            (
                "fht_s1_5h_holo_s01",
                holo_s101,
                "Fixed-Head Strategy 1 5-Heptad Holo Sushi4+A3G3F (seed 101)",
            ),
            (
                "fht_s1_5h_holo_s02",
                holo_s202,
                "Fixed-Head Strategy 1 5-Heptad Holo Sushi4+A3G3F (seed 202)",
            ),
            (
                "fht_s1_5h_apo3x_s01",
                apo3x_jsons,
                "Fixed-Head Strategy 1 5-Heptad Apo 3x Trimer Check",
            ),
            (
                "fht_s1_5h_apo2x_s01",
                apo2x_jsons,
                "Fixed-Head Strategy 1 5-Heptad Apo 2x Dimer Counter-Screen (3x vs 2x specificity)",
            ),
        ]
        for jid, jlist, label in shard_plans:
            shards.append(
                _enqueue_shard_dir(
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
        "status": "S1_5H_ENQUEUED" if enqueue else "S1_5H_STAGED",
        "created_utc": _utc_now(),
        "n_constructs": len(constructs),
        "n_holo_jsons": len(holo_s101) + len(holo_s202),
        "n_apo3x_jsons": len(apo3x_jsons),
        "n_apo2x_jsons": len(apo2x_jsons),
        "constructs": constructs,
        "shards": shards,
    }
    _write_json(out_dir / "stage2_s1_5h_enqueue_manifest.json", manifest)
    return manifest


def _is_row_stage1b_winner(row: Mapping[str, Any], *, require_strict_stage1b_pass: bool = False) -> bool:
    if require_strict_stage1b_pass:
        return str(row.get("stage1b_pass") or "").strip().lower() == "true"
    intact = str(row.get("intact") or "").strip().lower() == "true"
    if not intact:
        return False
    n_gal = int(float(row.get("n_gal_engaged") or 0))
    core_fuc = int(float(row.get("core_fuc_c45") or 99))
    s4_clash = int(float(row.get("sushi4_clash_22A") or 99))
    gly_clash = int(float(row.get("glycan_clash_22A") or 99))
    sev_clash = int(float(row.get("severe_clashes_18A") or 99))
    fb_clash = int(float(row.get("full_bare_clash_3A") or 99))
    return (
        n_gal >= 3
        and core_fuc == 0
        and s4_clash == 0
        and gly_clash == 0
        and sev_clash == 0
        and fb_clash == 0
    )


def select_s2_stage1b_winners(
    stage1b_s2_tsv: Path,
    *,
    require_all_seeds: bool = True,
    require_strict_stage1b_pass: bool = False,
) -> dict[str, Any]:
    """Select Strategy 2 CP-104_S3S4 Stage-1B winners from `stage1b_holo3x_s2_summary.tsv`."""
    if not Path(stage1b_s2_tsv).is_file():
        raise FileNotFoundError(f"Strategy 2 Stage 1B summary TSV not found: {stage1b_s2_tsv}")
    with Path(stage1b_s2_tsv).open(encoding="utf-8", newline="") as fh:
        rows = [dict(r) for r in csv.DictReader(fh, delimiter="\t")]

    by_cid: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        cid = str(r.get("cand_id") or "").strip()
        if cid:
            by_cid.setdefault(cid, []).append(r)

    all_seed_winners: list[str] = []
    any_seed_winners: list[str] = []
    for cid in sorted(by_cid):
        c_rows = by_cid[cid]
        wins = [_is_row_stage1b_winner(r, require_strict_stage1b_pass=require_strict_stage1b_pass) for r in c_rows]
        if all(wins):
            all_seed_winners.append(cid)
        if any(wins):
            any_seed_winners.append(cid)

    selected = all_seed_winners if require_all_seeds else any_seed_winners
    return {
        "n_rows": len(rows),
        "n_candidates": len(by_cid),
        "all_seed_winners": all_seed_winners,
        "any_seed_winners": any_seed_winners,
        "selected_cand_ids": selected,
    }


def promote_s2_cp_stage1b_to_stage2(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    stage1b_s2_tsv: Path | None = None,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    ref_af3_json: Path = DEFAULT_REF_AF3_JSON,
    gal3_msa_json: Path = w16.DEFAULT_GAL3_MSA_JSON,
    holo_seeds: Sequence[int] = HOLO_SEEDS,
    apo_seed: int = APO_SEED,
    require_all_seeds: bool = True,
    require_strict_stage1b_pass: bool = False,
    max_per_shard: int = 6,
    priority: str | int = "high",
    gpu_waterfall: Sequence[str] = COLAB_WATERFALL,
    enqueue: bool = True,
    build_spec_fn: Callable[..., dict[str, Any]] = cpm.build_job_spec,
    enqueue_fn: Callable[..., Path] = cpm.enqueue_job,
) -> dict[str, Any]:
    """Promote passing Strategy 2 CP Stage-1B winners into Stage 2 (`+ 5h hbnet_cctri_5h_n18` AND `+ 4h CC-Tri`)."""
    out_dir = Path(out_dir)
    q_dir = Path(queue_dir)
    s1b_tsv = Path(stage1b_s2_tsv) if stage1b_s2_tsv is not None else (out_dir / "stage1b_holo3x_s2_summary.tsv")
    sel = select_s2_stage1b_winners(
        s1b_tsv,
        require_all_seeds=require_all_seeds,
        require_strict_stage1b_pass=require_strict_stage1b_pass,
    )
    winners = sel["selected_cand_ids"]
    if not winners:
        return {
            "status": "NO_S2_STAGE1B_WINNERS",
            "selection": sel,
            "n_constructs": 0,
            "shards": [],
        }

    by_cid = _load_summary_by_cand(out_dir / "summary.tsv")
    tpl = json.loads(Path(ref_af3_json).read_text(encoding="utf-8"))
    target_entry = dict(tpl["sequences"][0])
    ligand_entries = [dict(x) for x in tpl["sequences"][4:]]
    bonded_pairs = list(tpl["bondedAtomPairs"])

    stage_root = out_dir / "af3_ready" / "stage2_s2_cp_4h_5h"
    holo_dir = stage_root / "holo_n624_a3g3f"
    apo3x_dir = stage_root / "apo_3x"
    for d in (holo_dir, apo3x_dir):
        d.mkdir(parents=True, exist_ok=True)

    ledger_path = out_dir / "stage2_s2_cp_enqueued_ledger.json"
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        already = set(ledger.get("enqueued_names") or [])
        wave_num = int(ledger.get("wave_num") or 0) + 1
    else:
        already = set()
        wave_num = 1

    constructs: list[dict[str, Any]] = []
    holo_jsons: list[Path] = []
    apo3x_jsons: list[Path] = []

    for base_cid in winners:
        meta = by_cid.get(base_cid)
        if meta is None:
            raise KeyError(f"Winner {base_cid!r} missing from {out_dir / 'summary.tsv'}")
        seq_4h = str(meta["sequence"]).strip().upper()
        strat = str(meta["strategy"]).strip()
        if strat != "strategy2_CP_104_S3S4":
            raise ValueError(f"Expected strategy2_CP_104_S3S4 for {base_cid}, got {strat!r}")
        seq_5h, _ = replace_4h_cctri_with_5h_stalk(
            seq_4h, HBNET_5H_N18_SEQ, strategy=strat, label=f"{base_cid}_hbnet5h"
        )

        variants = (
            (f"{base_cid}_cctri4h", "cctri_4h", seq_4h),
            (f"{base_cid}_hbnet5h", "hbnet_cctri_5h_n18", seq_5h),
        )
        for v_cid, stalk_id, v_seq in variants:
            hyg = verify_fixed_head_sequence_hygiene(v_seq, strategy=strat, label=v_cid)
            unp_msa = fht._build_fixed_head_msa(
                full_seq=v_seq, strategy=strat, gal3_msa_json=gal3_msa_json
            )
            for s in holo_seeds:
                jname = f"{v_cid}_pos_n624_a3g3f_s{int(s)}"
                jp = holo_dir / f"{jname}.json"
                _write_json(
                    jp,
                    _build_holo_af3_json(
                        name=jname,
                        seq=v_seq,
                        unpaired_msa=unp_msa,
                        seed=int(s),
                        target_entry=target_entry,
                        ligand_entries=ligand_entries,
                        bonded_pairs=bonded_pairs,
                    ),
                )
                if jp.name not in already:
                    holo_jsons.append(jp)

            a3_name = f"{v_cid}_apo_3x_s{int(apo_seed)}"
            a3_p = apo3x_dir / f"{a3_name}.json"
            _write_json(
                a3_p,
                _build_apo_multimer_af3_json(
                    name=a3_name,
                    seq=v_seq,
                    unpaired_msa=unp_msa,
                    seed=int(apo_seed),
                    chain_ids=("A", "B", "C"),
                ),
            )
            if a3_p.name not in already:
                apo3x_jsons.append(a3_p)

            constructs.append(
                {
                    "cand_id": v_cid,
                    "base_cand_id": base_cid,
                    "stalk_id": stalk_id,
                    "subunit_len": len(v_seq),
                    "sequence": v_seq,
                    **hyg,
                }
            )

    shards: list[dict[str, Any]] = []
    if enqueue and (holo_jsons or apo3x_jsons):
        shards_root = out_dir / "stage2_s2_cp_shards"
        colab_root = out_dir / "stage2_s2_cp_af3_out_colab"
        specs_dir = out_dir / "stage2_s2_cp_queue_specs"

        def _chunk_and_enqueue(items: list[Path], prefix: str, label: str) -> None:
            if not items:
                return
            chunk_sz = max(1, int(max_per_shard))
            n_sh = max(1, (len(items) + chunk_sz - 1) // chunk_sz)
            for idx in range(n_sh):
                chunk = items[idx * chunk_sz : (idx + 1) * chunk_sz]
                jid = f"{prefix}_w{wave_num}_s{idx + 1:02d}"
                shards.append(
                    _enqueue_shard_dir(
                        job_id=jid,
                        json_paths=chunk,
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

        _chunk_and_enqueue(
            holo_jsons,
            "fht_s2_stage2_holo",
            "Fixed-Head Strategy 2 CP Stage 2 (4h CC-Tri + 5h hbnet_cctri_5h_n18) Holo Sushi4+A3G3F",
        )
        _chunk_and_enqueue(
            apo3x_jsons,
            "fht_s2_stage2_apo3x",
            "Fixed-Head Strategy 2 CP Stage 2 (4h CC-Tri + 5h hbnet_cctri_5h_n18) Apo 3x",
        )
        already.update(p.name for p in holo_jsons)
        already.update(p.name for p in apo3x_jsons)
        _write_json(ledger_path, {"wave_num": wave_num, "enqueued_names": sorted(already), "updated_utc": _utc_now()})

    manifest = {
        "status": "S2_STAGE2_ENQUEUED" if shards else "NO_NEW_S2_STAGE2_JSONS",
        "enqueued_utc": _utc_now(),
        "wave_num": wave_num,
        "selection": sel,
        "n_constructs": len(constructs),
        "n_enqueued_holo": len(holo_jsons),
        "n_enqueued_apo3x": len(apo3x_jsons),
        "constructs": constructs,
        "shards": shards,
    }
    _write_json(out_dir / "stage2_s2_cp_enqueue_manifest.json", manifest)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Upgrade S1 trimers to 5h stalks & promote S2 CP Stage-1B winners.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("upgrade-s1-5h", help="Upgrade Strategy 1 bb06_sol02, bb08_sol01, bb16_sol02 to 5h stalks.")
    p1.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p1.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    p1.add_argument("--ref-af3-json", type=Path, default=DEFAULT_REF_AF3_JSON)
    p1.add_argument("--mcmc-json", type=Path, default=DEFAULT_MCMC_STALK_JSON)
    p1.add_argument("--no-enqueue", action="store_true")

    p2 = sub.add_parser("promote-s2-stage2", help="Promote Strategy 2 CP Stage-1B winners into Stage 2 (4h + 5h).")
    p2.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p2.add_argument("--stage1b-s2-tsv", type=Path, default=None)
    p2.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    p2.add_argument("--ref-af3-json", type=Path, default=DEFAULT_REF_AF3_JSON)
    p2.add_argument("--any-seed", action="store_true")
    p2.add_argument("--strict-stage1b-pass", action="store_true")
    p2.add_argument("--max-per-shard", type=int, default=6)
    p2.add_argument("--no-enqueue", action="store_true")

    args = ap.parse_args(list(argv) if argv is not None else None)
    if args.cmd == "upgrade-s1-5h":
        res = upgrade_and_enqueue_s1_5h(
            out_dir=args.out_dir,
            queue_dir=args.queue_dir,
            ref_af3_json=args.ref_af3_json,
            mcmc_json=args.mcmc_json,
            enqueue=not args.no_enqueue,
        )
    else:
        res = promote_s2_cp_stage1b_to_stage2(
            out_dir=args.out_dir,
            stage1b_s2_tsv=args.stage1b_s2_tsv,
            queue_dir=args.queue_dir,
            ref_af3_json=args.ref_af3_json,
            require_all_seeds=not args.any_seed,
            require_strict_stage1b_pass=args.strict_stage1b_pass,
            max_per_shard=args.max_per_shard,
            enqueue=not args.no_enqueue,
        )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
