#!/usr/bin/env python3
"""Build & Enqueue Option A: WT-N174 Gal-3C / #104 / #94 on Step-A Upgraded Stalks.

Heads (intact WT N174, C173S, ZERO pocket weakening):
  1. `gal3c_wt` : Full-size WT Gal-3C (`C173S`, 138 aa)
  2. `104_m01`  : Mini-Gal3 v1 `#104` (`104_m01`, WT-N174 reverted, 80 aa)
  3. `94_m01`   : Mini-Gal3 v1 `#94`  (`94_m01`, WT-N174 reverted, 79 aa)

Step-A verified non-splaying stalks (`0 Cys / 0 Pro / 0 sequon`) via `AEAAK` adapter:
  - `boyken_5izs_5l6hc3_1` (85 aa): `5IZS + AEAAK + head` (wide ~19 A C-term outer ring)
  - `hbnet_cctri_5h_n18`    (40 aa): `head + AEAAK + stalk`
  - `cctri5h_mcmc1`         (40 aa): `head + AEAAK + stalk`

Enqueues 2 `high`-priority Colab `af3_validate` shards (`gpu_waterfall=["A100","L4"]`):
  1. `optA_wt_upgraded_apo3x_s01` (`priority_score=315`, 18 Apo 3x JSONs, `buckets=[512, 768]`)
  2. `optA_wt_upgraded_holo_a3g3f_s01` (`priority_score=310`, 18 Holo N624+A3G3F JSONs, `buckets=[768, 1024]`)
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

from af3_hall import predictor  # noqa: E402
import colab_pool_manager as cpm  # noqa: E402
import run_wave14b_5state_counterscreen as cs5  # noqa: E402
import run_wave14b_trivalent_designs as w14b  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402
import run_wave16b_16a_homotrimer_multiseed as w16b  # noqa: E402
import run_wave16b_wt_n174_homotrimer as w16b_wt  # noqa: E402

DEFAULT_RUN_DIR = REPO_ROOT / "glyco_binders" / "runs" / "optA_wt_upgraded_stalks"
DEFAULT_QUEUE_DIR = REPO_ROOT / "glyco_binders" / "runs" / "wave15_multivalent_s4lock" / "pool_queue"
DEFAULT_MCMC_STALK_JSON = (
    REPO_ROOT
    / "glyco_binders"
    / "runs"
    / "mini_gal3_v2"
    / "step_a_stalk_af3_inputs"
    / "mg3v2_step_a_stalks_5_6h"
    / "cctri5h_mcmc1_step_a_stalk_3x_s101.json"
)

ADAPTER_SEQ = "AEAAK"
SEEDS: tuple[int, ...] = (101, 202)
COLAB_WATERFALL: tuple[str, ...] = ("A100", "L4")

BOYKEN_5IZS_SEQ = (
    "SEELRAVADLQRLNIELARKLLEAVARLQELNIDLVRKTSELTDEKTIREEIRKVKEESKRIVEEAEEEIRRAKEESRYIADESR"
)
HBNET_5H_N18_SEQ = "GEIAAIKQEIAAIKKENAAIKWEIAAIKQEIAAIKQEIAA"

HEAD_SPECS: tuple[tuple[str, str, str | None], ...] = (
    ("gal3c_wt", "full_gal3c_c173s_wt", None),
    ("104_m01", "mini_gal3_v1_104_m01_wt", "w16_16a_split_nc_n174a_w16_16a_split_nc_n174a_104_generated_m01"),
    ("94_m01", "mini_gal3_v1_94_m01_wt", "w16_16a_split_nc_n174a_w16_16a_split_nc_n174a_94_generated_m01"),
)


def load_cctri5h_mcmc1_seq(mcmc_json: Path = DEFAULT_MCMC_STALK_JSON) -> str:
    """Load exact Step-A `cctri5h_mcmc1` stalk sequence from `mg3v2_step_a_stalks_5_6h`."""
    data = json.loads(Path(mcmc_json).read_text(encoding="utf-8"))
    seq = str(data["sequences"][0]["protein"]["sequence"]).strip().upper()
    if len(seq) != 40:
        raise ValueError(f"Expected 40-aa cctri5h_mcmc1 sequence, got len={len(seq)}: {seq}")
    return seq


def get_stalk_specs(mcmc_json: Path = DEFAULT_MCMC_STALK_JSON) -> tuple[tuple[str, str, str], ...]:
    """Return `(stalk_id, topology, stalk_seq)` for the 3 Step-A non-splaying stalks."""
    mcmc_seq = load_cctri5h_mcmc1_seq(mcmc_json)
    specs = (
        ("boyken_5izs_5l6hc3_1", "stalk_n_head_c", BOYKEN_5IZS_SEQ),
        ("hbnet_cctri_5h_n18", "head_n_stalk_c", HBNET_5H_N18_SEQ),
        ("cctri5h_mcmc1", "head_n_stalk_c", mcmc_seq),
    )
    for sid, _topo, sseq in specs:
        hyg = w16.check_wave16_sequence_hygiene(sseq, label=f"stalk_{sid}")
        if not hyg["hygiene_ok"]:
            raise ValueError(f"Stalk {sid} failed 0/0/0 hygiene: {hyg}")
    return specs


def _build_full_gal3c_wt_msa(
    *,
    prefix_seq: str,
    suffix_seq: str,
    gal3_msa_json: Path,
) -> tuple[str, str]:
    """Build chimeric unpairedMsa for `prefix_seq + GAL3C_C173S_SEQ + suffix_seq` matching `w16b_wt_n174`."""
    core_seq = w14b.GAL3C_C173S_SEQ
    raw_unpaired, _ = w14b._load_validated_unpaired_msa(
        gal3_msa_json, core_seq, min_homologs=w14b.MIN_GAL3_MSA_HOMOLOGS, label="gal3_WT"
    )
    if prefix_seq and suffix_seq:
        raise ValueError("Expected either prefix_seq or suffix_seq, not both")
    if prefix_seq:
        full_seq, unp, _paired, _tpl = (
            prefix_seq + core_seq,
            *predictor.build_domain_insertion_msa_fields(raw_unpaired, core_seq, 0, prefix_seq),
        )
        return full_seq, unp
    if suffix_seq:
        full_seq, unp, _paired, _tpl = w14b.build_gal3_chimeric_msa_fields(
            gal3_mut_key="WT", tail_seq=suffix_seq, gal3_msa_json=gal3_msa_json
        )
        return full_seq, unp
    return core_seq, raw_unpaired


def build_optA_constructs(
    *,
    prod_dir: Path = w16b.DEFAULT_PROD_DIR,
    gal3_msa_json: Path = w16.DEFAULT_GAL3_MSA_JSON,
    mcmc_json: Path = DEFAULT_MCMC_STALK_JSON,
) -> list[dict[str, Any]]:
    """Assemble all 9 WT-N174 constructs (3 heads x 3 Step-A stalks) with strict hygiene & MSA checks."""
    monomers = w16b.load_champion_monomers(prod_dir=prod_dir)
    stalks = get_stalk_specs(mcmc_json)
    hyg_ad = w16.check_wave16_sequence_hygiene(ADAPTER_SEQ, label="adapter_aeaak")
    if not hyg_ad["hygiene_ok"]:
        raise ValueError(f"Adapter failed hygiene: {hyg_ad}")

    constructs: list[dict[str, Any]] = []
    for head_short, head_desc, mono_id in HEAD_SPECS:
        if mono_id is None:
            head_seq = w14b.GAL3C_C173S_SEQ
            is_full_gal3c = True
        else:
            rev = w16b_wt.revert_n174a_to_wt_in_monomer(str(monomers[mono_id]["sequence"]), label=head_short)
            head_seq = str(rev["reverted_seq"])
            is_full_gal3c = False

        for stalk_id, topo, stalk_seq in stalks:
            if topo == "stalk_n_head_c":
                prefix_seq = stalk_seq + ADAPTER_SEQ
                suffix_seq = ""
                full_seq = prefix_seq + head_seq
            else:
                prefix_seq = ""
                suffix_seq = ADAPTER_SEQ + stalk_seq
                full_seq = head_seq + suffix_seq

            cid = f"optA_{head_short}_{stalk_id}"
            s36_idx0 = w16._find_s36_start_in_seq(full_seq, gal3_mutant="WT")
            if s36_idx0 is None:
                raise ValueError(f"{cid}: WT S3-S6 motif missing in {full_seq}")
            w16b_wt.verify_wt_s36_pocket_motif(
                full_seq[s36_idx0 : s36_idx0 + w16.GAL3_S3_S6_LEN], label=f"{cid}_s36"
            )

            if is_full_gal3c:
                head_offset = len(prefix_seq)
                nat_pro = [head_offset + i + 1 for i, aa in enumerate(w14b.GAL3C_C173S_SEQ) if aa == "P"]
                msa_seq, unp_msa = _build_full_gal3c_wt_msa(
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
                "head_id": head_short,
                "head_desc": head_desc,
                "stalk_id": stalk_id,
                "topology": topo,
                "adapter": ADAPTER_SEQ,
                "subunit_len": len(full_seq),
                "sequence": full_seq,
                "hygiene": hyg,
                "unpairedMsa": unp_msa,
                "binder_chains": [
                    {"chain_id": ch, "sequence": full_seq, "unpairedMsa": unp_msa, "pairedMsa": "", "templates": []}
                    for ch in ("B", "C", "D")
                ],
            }
            # Reuse w16b_wt strict N174 + MSA column + Cys/hygiene assertion
            w16b_wt._assert_clean_wt_construct(cand)
            constructs.append(cand)
    return constructs


def build_apo3x_af3_json(*, name: str, cand: Mapping[str, Any], seed: int) -> dict[str, Any]:
    """Build Apo 3x homotrimer AF3 v1 JSON (chains A, B, C) using w16b_wt MSA convention."""
    seq = str(cand["sequence"])
    unp = str(cand["unpairedMsa"])
    return {
        "name": str(name).lower(),
        "modelSeeds": [int(seed)],
        "dialect": "alphafold3",
        "version": 1,
        "sequences": [
            {
                "protein": {
                    "id": ch,
                    "sequence": seq,
                    "unpairedMsa": unp,
                    "pairedMsa": "",
                    "templates": [],
                }
            }
            for ch in ("A", "B", "C")
        ],
    }


def generate_optA_inputs(
    *,
    run_dir: Path = DEFAULT_RUN_DIR,
    prod_dir: Path = w16b.DEFAULT_PROD_DIR,
    gal3_msa_json: Path = w16.DEFAULT_GAL3_MSA_JSON,
    mcmc_json: Path = DEFAULT_MCMC_STALK_JSON,
    full_bare_cif: Path | None = None,
    seeds: Sequence[int] = SEEDS,
) -> dict[str, Any]:
    """Generate Apo 3x and Holo N624+A3G3F AF3 JSON shards under `run_dir/inputs/`."""
    run_dir = Path(run_dir)
    apo_dir = run_dir / "inputs" / "apo3x"
    holo_dir = run_dir / "inputs" / "holo_a3g3f"
    af3_out_root = run_dir / "af3_out_colab"
    for d in (apo_dir, holo_dir, af3_out_root):
        d.mkdir(parents=True, exist_ok=True)
    for d in (apo_dir, holo_dir):
        for old_j in d.glob("*.json"):
            old_j.unlink()

    constructs = build_optA_constructs(prod_dir=prod_dir, gal3_msa_json=gal3_msa_json, mcmc_json=mcmc_json)
    n624_info = w14b.load_verified_s4s5_8ser_target(full_bare_cif=full_bare_cif)
    if len(str(n624_info["target_seq"])) != 178:
        raise ValueError(f"Unexpected N624 target_seq len={len(str(n624_info['target_seq']))}")

    apo_files: list[str] = []
    holo_files: list[str] = []
    for cand in constructs:
        cid = str(cand["cand_id"])
        for s in seeds:
            apo_name = f"{cid}_apo3x_s{int(s)}"
            apo_payload = build_apo3x_af3_json(name=apo_name, cand=cand, seed=int(s))
            apo_p = apo_dir / f"{apo_name}.json"
            apo_p.write_text(json.dumps(apo_payload, separators=(",", ":")) + "\n", encoding="utf-8")
            apo_files.append(apo_p.name)

            holo_name = f"{cid}_pos_n624_a3g3f_s{int(s)}"
            holo_payload = cs5.build_counterscreen_state_af3_json(
                name=holo_name,
                target_info=n624_info,
                binder_chains=cand["binder_chains"],
                glycoform_key="A3G3F",
                n_ca2_ions=0,
                seed=int(s),
            )
            holo_p = holo_dir / f"{holo_name}.json"
            holo_p.write_text(json.dumps(holo_payload, separators=(",", ":")) + "\n", encoding="utf-8")
            holo_files.append(holo_p.name)

    manifest = {
        "run_dir": str(run_dir),
        "n_constructs": len(constructs),
        "seeds": [int(s) for s in seeds],
        "constructs": [
            {
                "cand_id": c["cand_id"],
                "head_id": c["head_id"],
                "stalk_id": c["stalk_id"],
                "topology": c["topology"],
                "subunit_len": c["subunit_len"],
                "sequence": c["sequence"],
                "hygiene": c["hygiene"],
            }
            for c in constructs
        ],
        "shards": [
            {
                "job_id": "optA_wt_upgraded_apo3x_s01",
                "priority_score": 315,
                "human_label": "Upgraded stalks on WT Gal3/#104/#94 (3x trimer check)",
                "input_dir": str(apo_dir),
                "output_dir": str(af3_out_root / "optA_wt_upgraded_apo3x_s01"),
                "buckets": [512, 768],
                "n_jsons": len(apo_files),
                "json_files": apo_files,
            },
            {
                "job_id": "optA_wt_upgraded_holo_a3g3f_s01",
                "priority_score": 310,
                "human_label": "Upgraded stalks on WT Gal3/#104/#94 on A3G3F",
                "input_dir": str(holo_dir),
                "output_dir": str(af3_out_root / "optA_wt_upgraded_holo_a3g3f_s01"),
                "buckets": [768, 1024],
                "n_jsons": len(holo_files),
                "json_files": holo_files,
            },
        ],
    }
    manifest_path = run_dir / "optA_wt_upgraded_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {
        "status": "OPTA_INPUTS_BUILT",
        "run_dir": str(run_dir),
        "manifest_json": str(manifest_path),
        "n_constructs": len(constructs),
        "n_apo_jsons": len(apo_files),
        "n_holo_jsons": len(holo_files),
        "shards": manifest["shards"],
    }


def enqueue_optA_shards(
    *,
    manifest_json: Path,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    overwrite: bool = False,
    build_spec_fn: Callable[..., dict[str, Any]] = cpm.build_job_spec,
    enqueue_fn: Callable[..., Path] = cpm.enqueue_job,
) -> dict[str, Any]:
    """Enqueue both Option A shards into `queue_dir/pending/`."""
    manifest = json.loads(Path(manifest_json).read_text(encoding="utf-8"))
    enqueued: list[dict[str, Any]] = []
    for sh in manifest["shards"]:
        spec = build_spec_fn(
            job_id=str(sh["job_id"]),
            job_type="af3_validate",
            priority=int(sh["priority_score"]),
            gpu_waterfall=list(COLAB_WATERFALL),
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
        "status": "OPTA_COLAB_ENQUEUED",
        "queue_dir": str(queue_dir),
        "jobs": enqueued,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build & Enqueue Option A WT-N174 Upgraded Stalks AF3 Shards.")
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    ap.add_argument("--enqueue-colab", action="store_true")
    ap.add_argument("--overwrite-queue", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    built = generate_optA_inputs(run_dir=args.run_dir)
    out: dict[str, Any] = {"build": built}
    if args.enqueue_colab:
        out["enqueue"] = enqueue_optA_shards(
            manifest_json=Path(built["manifest_json"]),
            queue_dir=args.queue_dir,
            overwrite=args.overwrite_queue,
        )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
