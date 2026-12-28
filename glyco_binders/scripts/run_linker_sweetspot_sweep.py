#!/usr/bin/env python3
"""Build & Enqueue Bound-Orientation Linker Sweet-Spot Sweep on `Sushi4 + A3G3F` (`W11-66`).

Sweeps flexible GS linker lengths (6–15 aa; ZERO 5-aa rigid linkers) across 15 WT-N174
(`C173S`, `0 Cys / 0 sequon / 0 de novo Pro`) constructs x 2 seeds (`101, 202`) = 30 AF3 JSONs
on `N624 Sushi4+5 + A3G3F`:
  1. Mini-Gal3 `#104` (`104_m01`, bound C-term `r = 20.6 A`, `delta_r = 11.4 A` to `r = 9.2 A` bundle):
     - `104_m01 + {6, 8, 10}aa + hbnet_cctri_5h_n18` (free C-term at top of 5-heptad HBNet)
     - `104_m01 + {6, 8, 10}aa + cctri5h_mcmc1` (free C-term at top of 5-heptad MCMC bundle)
  2. Full-size WT Gal-3C (`gal3c_wt`, bound C-term `r = 35.5 A`, `delta_r = 16.5-26.3 A`):
     - `gal3c_wt + {8, 10, 12}aa + boyken_5izs_5l6hc3_1` (free C-term at top of 5IZS)
     - `boyken_5izs_5l6hc3_1 + {8, 10, 12}aa + gal3c_wt` (direct upgrade of optA #06)
     - `gal3c_wt + {10, 12, 15}aa + hbnet_cctri_5h_n18` (free C-term at top of 5-heptad HBNet)

Enforces `W11-66` 3D reach pre-flight (`3.2 * linker_len_aa >= 1.15 * measured_delta_r_A`) and
enqueues 2 parallel `high`-priority Colab `af3_validate` shards (`priority_score=325`,
`gpu_waterfall=["A100", "L4"]`, `explicit_gpu_waterfall=True`, `buckets=[768, 1024]`).
"""
from __future__ import annotations

import argparse
import json
import sys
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
import run_optA_wt_upgraded_stalks as opta  # noqa: E402
import run_wave14b_5state_counterscreen as cs5  # noqa: E402
import run_wave14b_trivalent_designs as w14b  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402
import run_wave16b_16a_homotrimer_multiseed as w16b  # noqa: E402
import run_wave16b_wt_n174_homotrimer as w16b_wt  # noqa: E402

DEFAULT_RUN_DIR = REPO_ROOT / "glyco_binders" / "runs" / "linker_sweetspot_sweep"
DEFAULT_QUEUE_DIR = REPO_ROOT / "glyco_binders" / "runs" / "wave15_multivalent_s4lock" / "pool_queue"

SEEDS: tuple[int, ...] = (101, 202)
COLAB_WATERFALL: tuple[str, ...] = ("A100", "L4")
BUCKETS: tuple[int, ...] = (768, 1024)
PRIORITY_SCORE: int = 325

LINKER_EXTENDED_STEP_A: float = 3.2
REACH_SAFETY_FACTOR: float = 1.15
MIN_FLEX_LINKER_AA: int = 6

GS_LINKERS: dict[int, str] = {
    6: "GSGGSG",
    8: "GGSGGSGG",
    10: "GGSGGSGGSG",
    12: "GGSGGSGGSGGS",
    15: "GGSGGSGGSGGSGGS",
}

# Bound A3G3F radial geometry (measured on bound N624-A3G3F trimers + Step-A C3 stalks):
#   - 104_m01 bound C-term (ALA80): r = 20.6 A pointing inward -> 5-heptad C3 bundle r = 9.2 A (delta_r = 11.4 A)
#   - gal3c_wt bound termini: r = 35.5 A -> 5IZS outer ring r = 19.0 A (delta_r = 16.5 A)
#   - gal3c_wt bound C-term: r = 35.5 A -> 5-heptad HBNet r = 9.2 A (delta_r = 26.3 A)
BOUND_GEOMETRY_SPECS: dict[tuple[str, str], dict[str, float]] = {
    ("104_m01", "hbnet_cctri_5h_n18"): {"head_r_A": 20.6, "stalk_r_A": 9.2, "measured_delta_r_A": 11.4},
    ("104_m01", "cctri5h_mcmc1"): {"head_r_A": 20.6, "stalk_r_A": 9.2, "measured_delta_r_A": 11.4},
    ("gal3c_wt", "boyken_5izs_5l6hc3_1"): {"head_r_A": 35.5, "stalk_r_A": 19.0, "measured_delta_r_A": 16.5},
    ("gal3c_wt", "hbnet_cctri_5h_n18"): {"head_r_A": 35.5, "stalk_r_A": 9.2, "measured_delta_r_A": 26.3},
}

# (shard_key, head_id, stalk_id, topology, linker_lengths)
SWEEP_GROUPS: tuple[tuple[str, str, str, str, tuple[int, ...]], ...] = (
    ("mini104", "104_m01", "hbnet_cctri_5h_n18", "head_n_stalk_c", (6, 8, 10)),
    ("mini104", "104_m01", "cctri5h_mcmc1", "head_n_stalk_c", (6, 8, 10)),
    ("gal3c", "gal3c_wt", "boyken_5izs_5l6hc3_1", "head_n_stalk_c", (8, 10, 12)),
    ("gal3c", "gal3c_wt", "boyken_5izs_5l6hc3_1", "stalk_n_head_c", (8, 10, 12)),
    ("gal3c", "gal3c_wt", "hbnet_cctri_5h_n18", "head_n_stalk_c", (10, 12, 15)),
)

SHARD_SPECS: dict[str, dict[str, Any]] = {
    "mini104": {
        "job_id": "linker_sweetspot_mini104_s01",
        "human_label": "Linker sweet-spot 6-10aa: #104 + 5-hep stalks on A3G3F",
        "priority_score": PRIORITY_SCORE,
    },
    "gal3c": {
        "job_id": "linker_sweetspot_gal3c_s01",
        "human_label": "Linker sweet-spot 8-15aa: WT Gal-3C + 5IZS/5-hep on A3G3F",
        "priority_score": PRIORITY_SCORE,
    },
}


def preflight_reach_check_w11_66(
    *,
    head_id: str,
    stalk_id: str,
    linker_seq: str,
    measured_delta_r_A: float | None = None,
) -> dict[str, Any]:
    """Enforce `W11-66` 3D reach gate: `3.2 * linker_len_aa >= 1.15 * measured_delta_r_A` and no <=5-aa linkers."""
    lseq = str(linker_seq).strip().upper()
    llen = len(lseq)
    if llen < MIN_FLEX_LINKER_AA:
        raise ValueError(
            f"W11-66 rejected linker {lseq!r} (len={llen} < {MIN_FLEX_LINKER_AA}): rigid/short linkers banned"
        )
    if "AEAAK" in lseq:
        raise ValueError(f"W11-66 rejected rigid AEAAK motif in linker {lseq!r}")
    if not set(lseq).issubset({"G", "S"}):
        raise ValueError(f"Expected flexible GS linker, got {lseq!r}")

    geom = BOUND_GEOMETRY_SPECS[(head_id, stalk_id)]
    delta_r = float(geom["measured_delta_r_A"] if measured_delta_r_A is None else measured_delta_r_A)
    extended_reach_A = round(LINKER_EXTENDED_STEP_A * llen, 3)
    required_reach_A = round(REACH_SAFETY_FACTOR * delta_r, 3)
    margin_A = round(extended_reach_A - required_reach_A, 3)
    if extended_reach_A < required_reach_A:
        raise ValueError(
            f"W11-66 reach check failed for {head_id} + {stalk_id} with {llen}-aa linker: "
            f"{extended_reach_A:.2f} A < 1.15 * {delta_r:.2f} = {required_reach_A:.2f} A"
        )
    return {
        "head_r_A": float(geom["head_r_A"]),
        "stalk_r_A": float(geom["stalk_r_A"]),
        "measured_delta_r_A": delta_r,
        "linker_len_aa": llen,
        "extended_reach_A": extended_reach_A,
        "required_reach_A": required_reach_A,
        "reach_margin_A": margin_A,
        "reach_ok": True,
    }


def _load_head_sequences(prod_dir: Path) -> dict[str, str]:
    """Load WT-N174 `104_m01` and `gal3c_wt` (`C173S`) head sequences."""
    monomers = w16b.load_champion_monomers(prod_dir=prod_dir)
    mono_104_id = "w16_16a_split_nc_n174a_w16_16a_split_nc_n174a_104_generated_m01"
    rev_104 = w16b_wt.revert_n174a_to_wt_in_monomer(str(monomers[mono_104_id]["sequence"]), label="104_m01")
    return {
        "104_m01": str(rev_104["reverted_seq"]),
        "gal3c_wt": w14b.GAL3C_C173S_SEQ,
    }


def build_sweetspot_constructs(
    *,
    prod_dir: Path = w16b.DEFAULT_PROD_DIR,
    gal3_msa_json: Path = w16.DEFAULT_GAL3_MSA_JSON,
    mcmc_json: Path = opta.DEFAULT_MCMC_STALK_JSON,
) -> list[dict[str, Any]]:
    """Build all 15 linker-sweep constructs with `W11-66` reach check, `0/0/0` hygiene, and WT-N174 MSA."""
    head_seqs = _load_head_sequences(prod_dir)
    stalk_map = {sid: sseq for sid, _topo, sseq in opta.get_stalk_specs(mcmc_json)}

    constructs: list[dict[str, Any]] = []
    for shard_key, head_id, stalk_id, topo, linker_lens in SWEEP_GROUPS:
        head_seq = head_seqs[head_id]
        stalk_seq = stalk_map[stalk_id]
        is_full_gal3c = head_id == "gal3c_wt"

        for llen in linker_lens:
            linker_seq = GS_LINKERS[int(llen)]
            reach = preflight_reach_check_w11_66(head_id=head_id, stalk_id=stalk_id, linker_seq=linker_seq)

            if topo == "head_n_stalk_c":
                prefix_seq = ""
                suffix_seq = linker_seq + stalk_seq
                full_seq = head_seq + suffix_seq
                free_end = "stalk_c_term"
                dir_tag = f"{head_id}_gs{llen}_{stalk_id}"
            elif topo == "stalk_n_head_c":
                prefix_seq = stalk_seq + linker_seq
                suffix_seq = ""
                full_seq = prefix_seq + head_seq
                free_end = "head_c_term"
                dir_tag = f"{stalk_id}_gs{llen}_{head_id}"
            else:
                raise ValueError(f"Unsupported topology {topo!r}")

            cid = f"lss_{dir_tag}"
            s36_idx0 = w16._find_s36_start_in_seq(full_seq, gal3_mutant="WT")
            if s36_idx0 is None:
                raise ValueError(f"{cid}: WT S3-S6 motif missing in {full_seq}")
            w16b_wt.verify_wt_s36_pocket_motif(
                full_seq[s36_idx0 : s36_idx0 + w16.GAL3_S3_S6_LEN], label=f"{cid}_s36"
            )

            if is_full_gal3c:
                head_offset = len(prefix_seq)
                nat_pro = [head_offset + i + 1 for i, aa in enumerate(w14b.GAL3C_C173S_SEQ) if aa == "P"]
                msa_seq, unp_msa = opta._build_full_gal3c_wt_msa(
                    prefix_seq=prefix_seq, suffix_seq=suffix_seq, gal3_msa_json=gal3_msa_json
                )
                if msa_seq != full_seq:
                    raise ValueError(f"{cid}: MSA query sequence mismatch")
            else:
                nat_pro = [s36_idx0 + w16.GAL3_S3_S6_NATIVE_PRO_1BASED]
                unp_msa = w16._build_s36_block_diagonal_msa(
                    full_seq=full_seq,
                    s36_start_idx0=s36_idx0,
                    gal3_mutant="WT",
                    gal3_msa_json=gal3_msa_json,
                )

            hyg = w16.check_wave16_sequence_hygiene(full_seq, label=cid, native_pro_positions_1based=nat_pro)
            if not hyg["hygiene_ok"]:
                raise ValueError(f"{cid}: hygiene failed: {hyg}")
            if "HHHH" in full_seq:
                raise ValueError(f"{cid}: His-tag found")

            cand: dict[str, Any] = {
                "cand_id": cid,
                "shard_key": shard_key,
                "head_id": head_id,
                "stalk_id": stalk_id,
                "topology": topo,
                "free_distal_end": free_end,
                "linker_len_aa": int(llen),
                "linker_seq": linker_seq,
                "reach_preflight": reach,
                "subunit_len": len(full_seq),
                "sequence": full_seq,
                "hygiene": hyg,
                "unpairedMsa": unp_msa,
                "binder_chains": [
                    {"chain_id": ch, "sequence": full_seq, "unpairedMsa": unp_msa, "pairedMsa": "", "templates": []}
                    for ch in ("B", "C", "D")
                ],
            }
            w16b_wt._assert_clean_wt_construct(cand)
            constructs.append(cand)
    return constructs


def generate_sweetspot_inputs(
    *,
    run_dir: Path = DEFAULT_RUN_DIR,
    prod_dir: Path = w16b.DEFAULT_PROD_DIR,
    gal3_msa_json: Path = w16.DEFAULT_GAL3_MSA_JSON,
    mcmc_json: Path = opta.DEFAULT_MCMC_STALK_JSON,
    full_bare_cif: Path | None = None,
    seeds: Sequence[int] = SEEDS,
) -> dict[str, Any]:
    """Generate the 30 Holo `N624 Sushi4+5 + A3G3F` AF3 JSONs in `mini104` and `gal3c` shard dirs."""
    run_dir = Path(run_dir)
    shard_dirs = {
        "mini104": run_dir / "inputs" / "mini104",
        "gal3c": run_dir / "inputs" / "gal3c",
    }
    af3_out_root = run_dir / "af3_out_colab"
    af3_out_root.mkdir(parents=True, exist_ok=True)
    for d in shard_dirs.values():
        d.mkdir(parents=True, exist_ok=True)
        for old_j in d.glob("*.json"):
            old_j.unlink()

    constructs = build_sweetspot_constructs(prod_dir=prod_dir, gal3_msa_json=gal3_msa_json, mcmc_json=mcmc_json)
    n624_info = w14b.load_verified_s4s5_8ser_target(full_bare_cif=full_bare_cif)
    if len(str(n624_info["target_seq"])) != 178:
        raise ValueError(f"Unexpected N624 target_seq len={len(str(n624_info['target_seq']))}")

    files_by_shard: dict[str, list[str]] = {"mini104": [], "gal3c": []}
    for cand in constructs:
        cid = str(cand["cand_id"])
        skey = str(cand["shard_key"])
        out_in_dir = shard_dirs[skey]
        for s in seeds:
            jname = f"{cid}_pos_n624_a3g3f_s{int(s)}"
            payload = cs5.build_counterscreen_state_af3_json(
                name=jname,
                target_info=n624_info,
                binder_chains=cand["binder_chains"],
                glycoform_key="A3G3F",
                n_ca2_ions=0,
                seed=int(s),
            )
            jp = out_in_dir / f"{jname}.json"
            jp.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
            files_by_shard[skey].append(jp.name)

    shards_meta: list[dict[str, Any]] = []
    for skey in ("mini104", "gal3c"):
        sm = SHARD_SPECS[skey]
        jid = str(sm["job_id"])
        shards_meta.append(
            {
                "shard_key": skey,
                "job_id": jid,
                "priority": "high",
                "priority_score": int(sm["priority_score"]),
                "human_label": str(sm["human_label"]),
                "input_dir": str(shard_dirs[skey]),
                "output_dir": str(af3_out_root / jid),
                "buckets": list(BUCKETS),
                "gpu_waterfall": list(COLAB_WATERFALL),
                "explicit_gpu_waterfall": True,
                "n_jsons": len(files_by_shard[skey]),
                "json_files": files_by_shard[skey],
            }
        )

    manifest = {
        "run_dir": str(run_dir),
        "target": "N624_sushi4_5_8ser_A3G3F",
        "n_constructs": len(constructs),
        "n_total_jsons": sum(len(v) for v in files_by_shard.values()),
        "seeds": [int(s) for s in seeds],
        "constructs": [
            {
                "cand_id": c["cand_id"],
                "shard_key": c["shard_key"],
                "head_id": c["head_id"],
                "stalk_id": c["stalk_id"],
                "topology": c["topology"],
                "free_distal_end": c["free_distal_end"],
                "linker_len_aa": c["linker_len_aa"],
                "linker_seq": c["linker_seq"],
                "reach_preflight": c["reach_preflight"],
                "subunit_len": c["subunit_len"],
                "sequence": c["sequence"],
                "hygiene": c["hygiene"],
            }
            for c in constructs
        ],
        "shards": shards_meta,
    }
    manifest_path = run_dir / "linker_sweetspot_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {
        "status": "LINKER_SWEETSPOT_INPUTS_BUILT",
        "run_dir": str(run_dir),
        "manifest_json": str(manifest_path),
        "n_constructs": len(constructs),
        "n_total_jsons": manifest["n_total_jsons"],
        "shards": shards_meta,
    }


def enqueue_sweetspot_shards(
    *,
    manifest_json: Path,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    overwrite: bool = False,
    build_spec_fn: Callable[..., dict[str, Any]] = cpm.build_job_spec,
    enqueue_fn: Callable[..., Path] = cpm.enqueue_job,
) -> dict[str, Any]:
    """Enqueue both Linker Sweet-Spot shards into `queue_dir/pending/`."""
    manifest = json.loads(Path(manifest_json).read_text(encoding="utf-8"))
    enqueued: list[dict[str, Any]] = []
    for sh in manifest["shards"]:
        spec = build_spec_fn(
            job_id=str(sh["job_id"]),
            job_type="af3_validate",
            priority=int(sh["priority_score"]),
            gpu_waterfall=list(sh["gpu_waterfall"]),
            input_dir=Path(sh["input_dir"]),
            output_dir=Path(sh["output_dir"]),
            buckets=list(sh["buckets"]),
        )
        spec["human_label"] = str(sh["human_label"])
        spec["explicit_gpu_waterfall"] = True
        qpath = enqueue_fn(Path(queue_dir), spec, overwrite=overwrite)
        enqueued.append(
            {
                "job_id": spec["job_id"],
                "queue_file": str(qpath),
                "priority": spec["priority"],
                "priority_score": spec["priority_score"],
                "human_label": spec["human_label"],
                "n_inputs": spec["n_inputs"],
                "max_tokens": spec["max_tokens"],
                "buckets": spec["buckets"],
                "gpu_waterfall": spec["gpu_waterfall"],
                "explicit_gpu_waterfall": spec["explicit_gpu_waterfall"],
            }
        )
    return {
        "status": "LINKER_SWEETSPOT_COLAB_ENQUEUED",
        "queue_dir": str(queue_dir),
        "jobs": enqueued,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build & Enqueue Bound-Orientation Linker Sweet-Spot Sweep.")
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    ap.add_argument("--enqueue-colab", action="store_true")
    ap.add_argument("--overwrite-queue", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    built = generate_sweetspot_inputs(run_dir=args.run_dir)
    out: dict[str, Any] = {"build": built}
    if args.enqueue_colab:
        out["enqueue"] = enqueue_sweetspot_shards(
            manifest_json=Path(built["manifest_json"]),
            queue_dir=args.queue_dir,
            overwrite=args.overwrite_queue,
        )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
