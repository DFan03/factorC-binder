#!/usr/bin/env python3
"""Verify W11-58 (<= 2.0 A) & MDEarlyStopMonitor stalk ranges and enqueue 50 ns G4 MDs for 3 H3S1 winners."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

_SCRIPTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPTS_DIR.parents[1]
_HALL_DIR = _REPO_ROOT / "scripts" / "hallucination"
for _p in (str(_HALL_DIR), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import structure  # noqa: E402
import colab_md_worker as mdw  # noqa: E402
import colab_pool_manager as cpm  # noqa: E402

LIVE_POOL_QUEUE_DIR: Path = (
    _REPO_ROOT / "glyco_binders" / "runs" / "wave15_multivalent_s4lock" / "pool_queue"
)
DEFAULT_FULL_BARE_CIF: Path = _REPO_ROOT / "colab" / "inputs" / "full_bare_model.cif"


@dataclass(frozen=True)
class H3S1WinnerMDSpec:
    job_id: str
    priority: int
    external_name: str
    cand_id: str
    summary_rel: str
    stalk_short: str
    stalk_len_aa: int
    expected_stalk_prefix: str = "GEIAAIK"


H3S1_WINNER_MD_SPECS: tuple[H3S1WinnerMDSpec, ...] = (
    H3S1WinnerMDSpec(
        job_id="md_h3s1_mg3db_s1a_mcmc6h_n624_a3g3f_50ns",
        priority=280,
        external_name="MG3Db_S1a_SMP2_MCMC6h_CHis_Tri",
        cand_id="s1_bin3_bb08_sol01_bb13_sol02_mcmc6h",
        summary_rel=(
            "glyco_binders/runs/mini_gal3_div_75_120/s1_h3_elbow_colab/streamed/"
            "rfd4_colab_h3_bin3_bb08_sol01/stage2_summary.tsv"
        ),
        stalk_short="mcmc6h",
        stalk_len_aa=47,
    ),
    H3S1WinnerMDSpec(
        job_id="md_h3s1_mg3h3c_s1b_hbnet5h_n624_a3g3f_50ns",
        priority=275,
        external_name="MG3H3c_S1b_SMP2_HBNet5h_CHis_Tri",
        cand_id="s1_v2_19_nat_bb09_sol02_hbnet5h",
        summary_rel=(
            "glyco_binders/runs/mini_gal3_div_75_120/s1_h3_elbow_colab/streamed/"
            "rfd4_colab_h3_v2_19_nat/stage2_summary.tsv"
        ),
        stalk_short="hbnet5h",
        stalk_len_aa=40,
    ),
    H3S1WinnerMDSpec(
        job_id="md_h3s1_mg3h3c_s1c_mcmc6h_n624_a3g3f_50ns",
        priority=270,
        external_name="MG3H3c_S1c_SMP1_MCMC6h_CHis_Tri",
        cand_id="s1_v2_19_nat_bb14_sol01_mcmc6h",
        summary_rel=(
            "glyco_binders/runs/mini_gal3_div_75_120/s1_h3_elbow_colab/streamed/"
            "rfd4_colab_h3_v2_19_nat/stage2_summary.tsv"
        ),
        stalk_short="mcmc6h",
        stalk_len_aa=47,
    ),
)


def resolve_repo_path(raw_path: str | Path, repo_root: Path = _REPO_ROOT) -> Path:
    """Map `<DATA_ROOT>/protein-design/...` or `<CONTROL_ROOT>[/factorC-binder]/...` to `repo_root`."""
    p_str = str(raw_path).strip()
    for prefix in ("<DATA_ROOT>/protein-design", "<CONTROL_ROOT>/factorC-binder", "<CONTROL_ROOT>"):
        if p_str.startswith(prefix):
            rel = p_str[len(prefix) :].lstrip("/")
            return Path(repo_root) / rel
    p = Path(p_str)
    return p if p.is_absolute() else (Path(repo_root) / p)


def _chain_ca_coords(chain_atoms: Any) -> np.ndarray:
    return np.asarray([chain_atoms._atom_coord(i, "CA") for i in range(chain_atoms.n_res)], dtype=np.float64)


def verify_stalk_monitor_alignment(
    cif_path: Path,
    *,
    sequence: str,
    stalk_len_aa: int,
    expected_stalk_prefix: str = "GEIAAIK",
    binder_chains: Sequence[str] = ("B", "C", "D"),
    frame0_com_max_A: float = 16.0,
    stalk_tip_max_A: float = 22.0,
) -> dict[str, Any]:
    """Verify exact C-terminal stalk range and confirm `MDEarlyStopMonitor` auto-detects `cterm` cleanly."""
    seq = str(sequence).strip().upper()
    n_res = len(seq)
    if stalk_len_aa <= 0 or stalk_len_aa >= n_res:
        raise ValueError(f"Invalid stalk_len_aa={stalk_len_aa} for subunit length {n_res}")
    stalk_start_1based = n_res - stalk_len_aa + 1
    stalk_end_1based = n_res
    stalk_seq = seq[-stalk_len_aa:]
    if expected_stalk_prefix and not stalk_seq.startswith(expected_stalk_prefix):
        raise ValueError(
            f"Stalk sequence {stalk_seq!r} does not start with expected prefix {expected_stalk_prefix!r}"
        )

    cx = structure.load_structure(
        Path(cif_path),
        target_chain="A",
        binder_chain=str(binder_chains[0]),
        glycan_chain_ids=tuple("EFGHIJKLMNOP"),
    )
    ca_map: dict[str, np.ndarray] = {}
    for bch in binder_chains:
        ch = cx.all_chains.get(str(bch))
        if ch is None:
            raise ValueError(f"Missing binder chain {bch!r} in {cif_path}")
        if int(ch.n_res) != n_res:
            raise ValueError(f"Chain {bch} n_res={ch.n_res} != expected subunit length {n_res} in {cif_path}")
        ca_map[str(bch)] = _chain_ca_coords(ch)

    n_tip = min(25, n_res)
    monitor_start_1based = n_res - n_tip + 1
    monitor_end_1based = n_res
    if monitor_start_1based < stalk_start_1based:
        raise ValueError(
            f"Auto-detected MDEarlyStopMonitor cterm window ({monitor_start_1based}..{monitor_end_1based}) "
            f"extends past stalk start {stalk_start_1based}"
        )

    def _pairwise_max_com(sl: slice) -> float:
        coms = [ca_map[b][sl].mean(axis=0) for b in binder_chains]
        return max(
            float(np.linalg.norm(coms[i] - coms[j]))
            for i in range(len(coms))
            for j in range(i + 1, len(coms))
        )

    nterm_com_max = _pairwise_max_com(slice(0, n_tip))
    cterm_com_max = _pairwise_max_com(slice(-n_tip, None))
    stalk_full_com_max = _pairwise_max_com(slice(-stalk_len_aa, None))
    cterm_tips = [ca_map[b][-1] for b in binder_chains]
    cterm_tip_max = max(
        float(np.linalg.norm(cterm_tips[i] - cterm_tips[j]))
        for i in range(len(cterm_tips))
        for j in range(i + 1, len(cterm_tips))
    )

    detected_region = "nterm" if nterm_com_max <= cterm_com_max else "cterm"
    if detected_region != "cterm":
        raise ValueError(
            f"MDEarlyStopMonitor would auto-select {detected_region!r} "
            f"(nterm_com={nterm_com_max:.2f}A <= cterm_com={cterm_com_max:.2f}A)"
        )
    if cterm_com_max > float(frame0_com_max_A):
        raise ValueError(
            f"Frame-0 stalk cterm COM {cterm_com_max:.2f}A exceeds gate {frame0_com_max_A:.1f}A"
        )
    if cterm_tip_max > float(stalk_tip_max_A):
        raise ValueError(
            f"Frame-0 stalk cterm tip {cterm_tip_max:.2f}A exceeds gate {stalk_tip_max_A:.1f}A"
        )

    return {
        "subunit_len_aa": n_res,
        "stalk_res_range_1based": f"{stalk_start_1based}-{stalk_end_1based}",
        "monitor_cterm_res_range_1based": f"{monitor_start_1based}-{monitor_end_1based}",
        "monitor_region_autodetect": detected_region,
        "monitor_strictly_inside_stalk": True,
        "nterm_25_com_max_A": round(nterm_com_max, 3),
        "cterm_25_com_max_A": round(cterm_com_max, 3),
        "stalk_full_com_max_A": round(stalk_full_com_max, 3),
        "cterm_tip_max_A": round(cterm_tip_max, 3),
    }


def load_summary_row(summary_tsv: Path, cand_id: str) -> dict[str, str]:
    with Path(summary_tsv).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if str(row.get("cand_id", "")).strip() == cand_id:
                return dict(row)
    raise KeyError(f"Candidate {cand_id!r} not found in {summary_tsv}")


def build_h3s1_winner_md_job(
    target: H3S1WinnerMDSpec,
    *,
    repo_root: Path = _REPO_ROOT,
    full_bare_cif: Path = DEFAULT_FULL_BARE_CIF,
    max_bond_A: float = 2.0,
    precheck_fn: Callable[..., dict[str, Any]] | None = None,
    stalk_check_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Verify `W11-58 (<= 2.0 A)` + stalk alignment and build a `50 ns` `G4` MD job spec."""
    summary_tsv = Path(repo_root) / target.summary_rel
    row = load_summary_row(summary_tsv, target.cand_id)
    if str(row.get("stalk_short", "")).strip().lower() != target.stalk_short:
        raise ValueError(
            f"{target.cand_id}: stalk_short={row.get('stalk_short')!r} != {target.stalk_short!r}"
        )

    input_struct = resolve_repo_path(row["holo_selected_cif"], repo_root=repo_root)
    af3_json = resolve_repo_path(row["holo_af3_json"], repo_root=repo_root)
    if not input_struct.exists():
        raise FileNotFoundError(f"Missing holo_selected_cif: {input_struct}")
    if not af3_json.exists():
        raise FileNotFoundError(f"Missing holo_af3_json: {af3_json}")

    checker = precheck_fn or mdw.verify_pre_md_glycan_integrity
    cov = checker(input_struct, af3_json=af3_json, max_bond_A=float(max_bond_A))
    if int(cov.get("n_broken_glycan_bonds", 0)) != 0 or float(cov.get("max_bond_len_A", 99.0)) > float(max_bond_A):
        raise ValueError(f"W11-58 failed on {target.job_id}: {cov}")

    stalk_fn = stalk_check_fn or verify_stalk_monitor_alignment
    stalk_info = stalk_fn(
        input_struct,
        sequence=row["sequence"],
        stalk_len_aa=target.stalk_len_aa,
        expected_stalk_prefix=target.expected_stalk_prefix,
    )

    out_dir = (
        Path(repo_root)
        / "glyco_binders"
        / "runs"
        / "mini_gal3_div_75_120"
        / "s1_h3_elbow_colab"
        / "md_out"
        / target.job_id
    )
    md_params: dict[str, Any] = {
        "md_mode": "wave15_complex",
        "stages": "",
        "apo_target_glycan_only": False,
        "duration_ns": 50.0,
        "checkpoint_every_ns": 2.5,
        "velocity_seed": 101,
        "binder_chains": "B,C,D",
        "target_chain": "A",
        "stage_prefix": "pos_n624_a3g3f",
        "shard_id": target.job_id,
        "smoke_ps": None,
        "resume_checkpoint": True,
        "early_stop": True,
        "early_stop_check_ns": 5.0,
        "drive_checkpoint_remote": None,
        "seed_alpha16_rotamer": "native",
    }
    fb_path = Path(full_bare_cif) if full_bare_cif and Path(full_bare_cif).exists() else None
    spec = cpm.build_job_spec(
        job_id=target.job_id,
        job_type="md",
        output_dir=out_dir,
        priority=int(target.priority),
        gpu_waterfall=["G4"],
        high_mem=False,
        full_bare_cif=fb_path,
        input_struct=input_struct,
        af3_json=af3_json,
        md_params=md_params,
        skip_precheck=True,
    )
    spec["pre_md_glycan_check"] = cov
    spec["stalk_monitor_check"] = stalk_info
    spec["human_label"] = f"{target.external_name} ({target.cand_id})"
    return spec


def enqueue_h3s1_winners_50ns_md(
    queue_dir: Path = LIVE_POOL_QUEUE_DIR,
    *,
    repo_root: Path = _REPO_ROOT,
    targets: Sequence[H3S1WinnerMDSpec] = H3S1_WINNER_MD_SPECS,
    full_bare_cif: Path = DEFAULT_FULL_BARE_CIF,
    max_bond_A: float = 2.0,
    dry_run: bool = False,
    precheck_fn: Callable[..., dict[str, Any]] | None = None,
    stalk_check_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Verify and enqueue the 3 H3S1 thick-core trimer winners for `50 ns` `G4` MD."""
    dirs = cpm.init_queue_dirs(queue_dir)
    enqueued: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    for tgt in targets:
        if any((dirs[sub] / f"{tgt.job_id}.json").exists() for sub in ("pending", "running", "done")):
            skipped.append({"job_id": tgt.job_id, "reason": "already_exists_in_queue"})
            continue
        spec = build_h3s1_winner_md_job(
            tgt,
            repo_root=repo_root,
            full_bare_cif=full_bare_cif,
            max_bond_A=max_bond_A,
            precheck_fn=precheck_fn,
            stalk_check_fn=stalk_check_fn,
        )
        if not dry_run:
            cpm.enqueue_job(queue_dir, spec)
        enqueued.append(
            {
                "job_id": spec["job_id"],
                "external_name": tgt.external_name,
                "priority_score": spec["priority_score"],
                "gpu_waterfall": spec["gpu_waterfall"],
                "duration_ns": spec["md_params"]["duration_ns"],
                "pre_md_glycan_check": spec["pre_md_glycan_check"],
                "stalk_monitor_check": spec["stalk_monitor_check"],
            }
        )

    pending_md_order: list[dict[str, Any]] = []
    pending_jobs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(dirs["pending"].glob("*.json"))]
    for j in cpm.sort_pending_jobs(pending_jobs):
        if cpm.normalize_job_type(str(j.get("job_type", ""))) == "md":
            pending_md_order.append(
                {
                    "job_id": j["job_id"],
                    "priority_score": j.get("priority_score"),
                    "gpu_waterfall": j.get("gpu_waterfall"),
                    "duration_ns": (j.get("md_params") or {}).get("duration_ns"),
                }
            )
    running_md = [
        {
            "job_id": j["job_id"],
            "assigned_slot": j.get("assigned_slot"),
            "assigned_gpu": j.get("assigned_gpu"),
            "priority_score": j.get("priority_score"),
        }
        for p in sorted(dirs["running"].glob("*.json"))
        for j in [json.loads(p.read_text(encoding="utf-8"))]
        if cpm.normalize_job_type(str(j.get("job_type", ""))) == "md"
    ]

    return {
        "dry_run": dry_run,
        "queue_dir": str(queue_dir),
        "enqueued": enqueued,
        "skipped": skipped,
        "running_md": running_md,
        "pending_md_order": pending_md_order,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--queue-dir", type=Path, default=LIVE_POOL_QUEUE_DIR)
    ap.add_argument("--repo-root", type=Path, default=_REPO_ROOT)
    ap.add_argument("--max-bond-a", type=float, default=2.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)
    res = enqueue_h3s1_winners_50ns_md(
        args.queue_dir,
        repo_root=args.repo_root,
        max_bond_A=float(args.max_bond_a),
        dry_run=bool(args.dry_run),
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
