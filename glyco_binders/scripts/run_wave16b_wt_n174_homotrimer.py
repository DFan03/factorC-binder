#!/usr/bin/env python3
"""Build & Enqueue WT-N174 Restored (Full-Strength Pocket) Mini-Gal3 Homotrimer AF3 Panel.

Reverts the intentional `N174A` attenuation mutation (`A -> N` at canonical 1KJL pos 174)
back to full-strength WT `Gal-3C C173S` pocket chemistry (`...RVIVSNTKLDNNWGREERQ...`) across:
  - `w16b_wt_16a_104_m01_h7_cctri` (`16a_split_nc` 104_m01 + H7 + CC-Tri)
  - `w16b_wt_16a_104_m01_h9_cctri` (`16a_split_nc` 104_m01 + H9 + CC-Tri)
  - `w16b_wt_16a_94_m01_h9_cctri`  (`16a_split_nc` 94_m01  + H9 + CC-Tri)
  - `w16b_wt_16a_74_m02_h9_cctri`  (`16a_cterm`    74_m02  + H9 + CC-Tri)
  - `w16b_wt_16a_64_m02_h9_cctri`  (`16a_cterm`    64_m02  + H9 + CC-Tri)
  - `w14c_tb_gal3_wt_h9_cctri`     (WT-N174 restored full-size Gal-3C C173S + H9 + CC-Tri)

Per 2026-12-01 PI directives:
  - ZERO intentional pocket weakening (`N174` intact & unmasked in MSA).
  - ZERO `N523` jobs (glycoform-only counter-screen on `N624 s4s5_8ser`:
    `pos_n624_a3g3f` [3 seeds `101,202,303`] + `n624_a3g0f`, `n624_a3g1f`,
    `n624_a4g2f_iso1`, `n624_a4g2f_iso2` [2 seeds `101,202`] = 11 JSONs/construct = 66 total).
  - `n_cys == 0`, `0` His-tag (`HHHH`), `0` de novo Proline, `0` sequons.
  - Enqueues 6 construct shards (`af3_validate`, `priority="high"`, `gpu_waterfall=["G4","A100","L4"]`,
    which `colab_pool_manager` resolves to `["A100","L4"]`, ZERO `H100`/`T4`/`V5E1`).
"""
from __future__ import annotations

import argparse
import inspect
import json
import shutil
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

from af3_hall import structure  # noqa: E402
import colab_pool_manager as cpm  # noqa: E402
import relax_before_score as rbs  # noqa: E402
import run_wave14b_5state_counterscreen as cs5  # noqa: E402
import run_wave14b_trivalent_designs as w14b  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402
import run_wave16b_16a_homotrimer_multiseed as w16b  # noqa: E402
import wave14_gal_triad_geometry as w14  # noqa: E402
import wave16_overnight_runner as w16r  # noqa: E402

DEFAULT_PROD_DIR = w16b.DEFAULT_PROD_DIR
DEFAULT_OUT_DIR = REPO_ROOT / "glyco_binders" / "runs" / "wave16b_wt_n174_homotrimer"
DEFAULT_QUEUE_DIR = REPO_ROOT / "glyco_binders" / "runs" / "wave15_multivalent_s4lock" / "pool_queue"

# Canonical 1KJL S3-S6 (residues 145..187, C173S):
# Index 29 (1KJL 174 = 145 + 29) is 'A' in N174A and 'N' in WT Gal-3C C173S.
S36_N174_LOCAL_IDX0: int = 174 - 145  # 29
EXPECTED_WT_S36_MOTIF_SUBSTR: str = "HFNPRFNENNRRVIVSNTKLDNNWGREERQ"
EXPECTED_N174A_S36_MOTIF_SUBSTR: str = "HFNPRFNENNRRVIVSATKLDNNWGREERQ"
EXPECTED_WT_POCKET_ANCHORS_IN_S36: tuple[tuple[int, str], ...] = (
    (151 - 145, "R"),
    (152 - 145, "G"),
    (153 - 145, "N"),
    (154 - 145, "D"),
    (158 - 145, "H"),
    (160 - 145, "N"),
    (162 - 145, "R"),
    (173 - 145, "S"),  # C173S
    (174 - 145, "N"),  # WT N174 (reverted from A)
    (181 - 145, "W"),
    (184 - 145, "E"),
    (186 - 145, "R"),
)

MINI_WT_N174_SPECS: tuple[tuple[str, str, str, str], ...] = (
    (
        "w16b_wt_16a_104_m01_h7_cctri",
        "w16_16a_split_nc_n174a_w16_16a_split_nc_n174a_104_generated_m01",
        "H7",
        w16b.HINGE_H7,
    ),
    (
        "w16b_wt_16a_104_m01_h9_cctri",
        "w16_16a_split_nc_n174a_w16_16a_split_nc_n174a_104_generated_m01",
        "H9",
        w16b.HINGE_H9,
    ),
    (
        "w16b_wt_16a_94_m01_h9_cctri",
        "w16_16a_split_nc_n174a_w16_16a_split_nc_n174a_94_generated_m01",
        "H9",
        w16b.HINGE_H9,
    ),
    (
        "w16b_wt_16a_74_m02_h9_cctri",
        "w16_16a_cterm_n174a_w16_16a_cterm_n174a_74_generated_m02",
        "H9",
        w16b.HINGE_H9,
    ),
    (
        "w16b_wt_16a_64_m02_h9_cctri",
        "w16_16a_cterm_n174a_w16_16a_cterm_n174a_64_generated_m02",
        "H9",
        w16b.HINGE_H9,
    ),
)

POS_SEEDS: tuple[int, ...] = (101, 202, 303)
DECOY_SEEDS: tuple[int, ...] = (101, 202)
GLYCOFORM_STATES: tuple[tuple[str, str, tuple[int, ...]], ...] = (
    ("pos_n624_a3g3f", "A3G3F", POS_SEEDS),
    ("n624_a3g0f", "A3G0F", DECOY_SEEDS),
    ("n624_a3g1f", "A3G1F", DECOY_SEEDS),
    ("n624_a4g2f_iso1", "A4G2F_ISO1", DECOY_SEEDS),
    ("n624_a4g2f_iso2", "A4G2F_ISO2", DECOY_SEEDS),
)
COLAB_WATERFALL_REQUEST: tuple[str, ...] = ("G4", "A100", "L4")


def verify_wt_s36_pocket_motif(s36_seq: str, *, label: str = "s36") -> None:
    """Assert exact WT Gal-3C C173S S3-S6 motif (`...GND...H...N...R...S[N174]...DNNW...E...R...`)."""
    s36_u = str(s36_seq).strip().upper()
    if s36_u != w16.GAL3_S3_S6_WT_C173S_SEQ:
        raise ValueError(f"{label}: S3-S6 {s36_u!r} != WT {w16.GAL3_S3_S6_WT_C173S_SEQ!r}")
    ref_slice = w14b.GAL3C_C173S_SEQ[w16.GAL3_S3_S6_1KJL_IDX0_SLICE[0] : w16.GAL3_S3_S6_1KJL_IDX0_SLICE[1]]
    if s36_u != ref_slice:
        raise ValueError(f"{label}: S3-S6 does not match canonical w14b.GAL3C_C173S_SEQ[32:75]={ref_slice!r}")
    if EXPECTED_WT_S36_MOTIF_SUBSTR not in s36_u:
        raise ValueError(f"{label}: missing WT pocket motif {EXPECTED_WT_S36_MOTIF_SUBSTR!r}")
    for idx0, expected_aa in EXPECTED_WT_POCKET_ANCHORS_IN_S36:
        if s36_u[idx0] != expected_aa:
            raise ValueError(
                f"{label}: pocket anchor mismatch at S3-S6 idx0={idx0} (1KJL {145 + idx0}): "
                f"expected {expected_aa}, got {s36_u[idx0]}"
            )


def revert_n174a_to_wt_in_monomer(monomer_seq: str, *, label: str = "monomer") -> dict[str, Any]:
    """Revert exact `N174A -> N` in a 16-A Mini-Gal3 monomer sequence with full motif verification."""
    seq_u = str(monomer_seq).strip().upper()
    n_n174a = seq_u.count(w16.GAL3_S3_S6_N174A_SEQ)
    if n_n174a != 1:
        raise ValueError(
            f"{label}: expected exactly 1 occurrence of N174A S3-S6 motif {w16.GAL3_S3_S6_N174A_SEQ!r}, found {n_n174a}"
        )
    if w16.GAL3_S3_S6_WT_C173S_SEQ in seq_u:
        raise ValueError(f"{label}: monomer already contains WT S3-S6 motif")

    s36_idx0 = seq_u.index(w16.GAL3_S3_S6_N174A_SEQ)
    s36_orig = seq_u[s36_idx0 : s36_idx0 + w16.GAL3_S3_S6_LEN]
    if EXPECTED_N174A_S36_MOTIF_SUBSTR not in s36_orig:
        raise ValueError(f"{label}: missing expected N174A motif {EXPECTED_N174A_S36_MOTIF_SUBSTR!r}")

    mut_idx0 = s36_idx0 + S36_N174_LOCAL_IDX0
    if seq_u[mut_idx0] != "A":
        raise ValueError(f"{label}: expected 'A' at N174A pos idx0={mut_idx0}, got {seq_u[mut_idx0]!r}")

    chars = list(seq_u)
    chars[mut_idx0] = "N"
    rev_seq = "".join(chars)

    diffs = [(i, a, b) for i, (a, b) in enumerate(zip(seq_u, rev_seq)) if a != b]
    if diffs != [(mut_idx0, "A", "N")]:
        raise ValueError(f"{label}: unexpected sequence diffs after reversion: {diffs}")

    s36_rev = rev_seq[s36_idx0 : s36_idx0 + w16.GAL3_S3_S6_LEN]
    verify_wt_s36_pocket_motif(s36_rev, label=f"{label}_reverted_s36")

    return {
        "original_seq": seq_u,
        "reverted_seq": rev_seq,
        "s36_start_idx0": s36_idx0,
        "n174_idx0": mut_idx0,
        "n174_pos_1based": mut_idx0 + 1,
        "context_before": seq_u[max(0, mut_idx0 - 6) : min(len(seq_u), mut_idx0 + 7)],
        "context_after": rev_seq[max(0, mut_idx0 - 6) : min(len(rev_seq), mut_idx0 + 7)],
    }


def _assert_clean_wt_construct(cand: Mapping[str, Any]) -> None:
    cid = str(cand["cand_id"])
    b_chains = cand["binder_chains"]
    if len(b_chains) != 3:
        raise ValueError(f"{cid}: expected 3 homotrimer chains, got {len(b_chains)}")
    seqs = [str(bc["sequence"]).strip().upper() for bc in b_chains]
    if len(set(seqs)) != 1:
        raise ValueError(f"{cid}: homotrimer chains B/C/D are not identical")
    full_seq = seqs[0]
    if full_seq.count("C") != 0:
        raise ValueError(f"{cid}: Cys violation (n_cys={full_seq.count('C')})")
    if "HHHH" in full_seq:
        raise ValueError(f"{cid}: His-tag ('HHHH') found in sequence")
    hyg = cand.get("hygiene") or {}
    if not bool(hyg.get("hygiene_ok", False)):
        raise ValueError(f"{cid}: hygiene_ok=False: {hyg}")
    if w16.GAL3_S3_S6_WT_C173S_SEQ not in full_seq:
        raise ValueError(f"{cid}: WT S3-S6 motif missing from full homotrimer sequence")
    if w16.GAL3_S3_S6_N174A_SEQ in full_seq:
        raise ValueError(f"{cid}: residual N174A S3-S6 motif still present")
    # Verify MSA has N174 unmasked in homolog rows
    unp = str(b_chains[0]["unpairedMsa"])
    lines = [ln.strip() for ln in unp.splitlines() if ln.strip() and not ln.startswith(">")]
    if len(lines) < 100:
        raise ValueError(f"{cid}: unpairedMsa has too few rows ({len(lines)})")
    s36_idx0 = full_seq.index(w16.GAL3_S3_S6_WT_C173S_SEQ)
    n174_idx0 = s36_idx0 + S36_N174_LOCAL_IDX0
    n_non_gap_at_174 = sum(1 for row in lines[1:] if len(row) > n174_idx0 and row[n174_idx0] != "-")
    if n_non_gap_at_174 < 50:
        raise ValueError(f"{cid}: N174 column appears masked in MSA (non-gap rows={n_non_gap_at_174})")


def build_wt_n174_homotrimer_constructs(
    *,
    prod_dir: Path = DEFAULT_PROD_DIR,
    gal3_msa_json: Path = w16.DEFAULT_GAL3_MSA_JSON,
    include_full_gal3c_wt: bool = True,
) -> list[dict[str, Any]]:
    """Build the 5 WT-N174 restored Mini-Gal3 homotrimers + optional WT full-size Gal-3C H9 CC-Tri reference."""
    monomers = w16b.load_champion_monomers(prod_dir=prod_dir)
    constructs: list[dict[str, Any]] = []

    for cid, full_monomer_id, h_lbl, h_seq in MINI_WT_N174_SPECS:
        mrow = monomers[full_monomer_id]
        rev = revert_n174a_to_wt_in_monomer(str(mrow["sequence"]), label=cid)
        cand = w16b.assemble_16a_homotrimer_cctri(
            cand_id=cid,
            monomer_id=f"{full_monomer_id}_wt_n174",
            monomer_seq=rev["reverted_seq"],
            recipe_id=str(mrow["recipe_id"]).replace("_n174a", "_wt"),
            gal3_mutant="WT",
            hinge_label=h_lbl,
            hinge_seq=h_seq,
            gal3_msa_json=gal3_msa_json,
        )
        cand["n174_reversion"] = {k: v for k, v in rev.items() if k not in ("original_seq", "reverted_seq")}
        cand["source_n174a_cand_id"] = full_monomer_id
        cand["shard_id"] = cid.replace("w16b_wt_16a_", "w16b_wt_n174_").replace("_cctri", "")
        _assert_clean_wt_construct(cand)
        constructs.append(cand)

    if include_full_gal3c_wt:
        tail = w16b.HINGE_H9 + w14b.CC_TRI_SEQ
        wt_seq, wt_unp, _, _ = w14b.build_gal3_chimeric_msa_fields(
            gal3_mut_key="WT", tail_seq=tail, gal3_msa_json=gal3_msa_json
        )
        # Cross-verify against reverting N174A -> N on w14c_tb_gal3_n174a_h9_cctri
        n174a_seq, _, _, _ = w14b.build_gal3_chimeric_msa_fields(
            gal3_mut_key="N174A", tail_seq=tail, gal3_msa_json=gal3_msa_json
        )
        rev_full = revert_n174a_to_wt_in_monomer(n174a_seq, label="w14c_tb_gal3_wt_h9_cctri")
        if rev_full["reverted_seq"] != wt_seq:
            raise ValueError("WT Gal3C H9 CC-Tri mismatch vs reverted N174A Gal3C H9 CC-Tri")

        nat_pro_1based = [i + 1 for i, aa in enumerate(w14b.GAL3C_C173S_SEQ) if aa == "P"]
        hyg_wt = w16.check_wave16_sequence_hygiene(
            wt_seq, label="w14c_tb_gal3_wt_h9_cctri", native_pro_positions_1based=nat_pro_1based
        )
        ctl_cand: dict[str, Any] = {
            "cand_id": "w14c_tb_gal3_wt_h9_cctri",
            "monomer_id": "gal3c_c173s_wt",
            "recipe_id": "wt_gal3c_c173s_ref",
            "hinge": "H9",
            "hinge_seq": w16b.HINGE_H9,
            "stalk": "CC-Tri",
            "gal3_mutant": "WT",
            "monomer_len": len(w14b.GAL3C_C173S_SEQ),
            "subunit_len": len(wt_seq),
            "is_control": True,
            "control_role": "wt_full_gal3c_ref",
            "requires_sushi4_lock": False,
            "hygiene": hyg_wt,
            "n174_reversion": {k: v for k, v in rev_full.items() if k not in ("original_seq", "reverted_seq")},
            "source_n174a_cand_id": "w14c_tb_gal3_n174a_h9_cctri",
            "shard_id": "w16b_wt_n174_gal3c_c173s_h9",
            "binder_chains": [
                {"chain_id": c, "sequence": wt_seq, "unpairedMsa": wt_unp, "pairedMsa": "", "templates": []}
                for c in ("B", "C", "D")
            ],
        }
        _assert_clean_wt_construct(ctl_cand)
        constructs.append(ctl_cand)

    return constructs


def generate_wt_n174_af3_jsons(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    prod_dir: Path = DEFAULT_PROD_DIR,
    gal3_msa_json: Path = w16.DEFAULT_GAL3_MSA_JSON,
    full_bare_cif: Path | None = None,
    include_full_gal3c_wt: bool = True,
    states: Sequence[tuple[str, str, Sequence[int]]] = GLYCOFORM_STATES,
) -> dict[str, Any]:
    """Generate all WT-N174 glycoform-only AF3 JSONs (`inputs_all/` + construct `shards/`)."""
    out_dir = Path(out_dir)
    inputs_all = out_dir / "inputs_all"
    shards_root = out_dir / "shards"
    inputs_all.mkdir(parents=True, exist_ok=True)
    shards_root.mkdir(parents=True, exist_ok=True)

    constructs = build_wt_n174_homotrimer_constructs(
        prod_dir=prod_dir,
        gal3_msa_json=gal3_msa_json,
        include_full_gal3c_wt=include_full_gal3c_wt,
    )
    n624_info = w14b.load_verified_s4s5_8ser_target(full_bare_cif=full_bare_cif)
    target_seq = str(n624_info["target_seq"])
    if "N523" in str(n624_info.get("target_id", "")).upper() or len(target_seq) != 178:
        raise ValueError(f"Unexpected target for N624 glycoform screen: len={len(target_seq)}")

    shards_meta: list[dict[str, Any]] = []
    all_json_paths: list[str] = []
    for cand in constructs:
        cid = str(cand["cand_id"])
        shard_id = str(cand["shard_id"])
        shard_in = shards_root / shard_id
        shard_in.mkdir(parents=True, exist_ok=True)
        for old_j in shard_in.glob("*.json"):
            old_j.unlink()

        shard_jsons: list[str] = []
        for st_name, gf_key, seeds in states:
            if "n523" in st_name.lower() or "ctld" in st_name.lower():
                raise ValueError(f"N523 state forbidden in standalone glycoform screen: {st_name}")
            for s in seeds:
                jname = f"{cid}_{st_name}_s{int(s)}"
                if "n523" in jname.lower():
                    raise ValueError(f"Forbidden N523 job name: {jname}")
                payload = cs5.build_counterscreen_state_af3_json(
                    name=jname,
                    target_info=n624_info,
                    binder_chains=cand["binder_chains"],
                    glycoform_key=gf_key,
                    n_ca2_ions=0,
                    seed=int(s),
                )
                txt = json.dumps(payload, separators=(",", ":")) + "\n"
                jp_all = inputs_all / f"{jname}.json"
                jp_shard = shard_in / f"{jname}.json"
                jp_all.write_text(txt, encoding="utf-8")
                shutil.copy2(jp_all, jp_shard)
                all_json_paths.append(str(jp_all))
                shard_jsons.append(str(jp_shard))

        shards_meta.append(
            {
                "shard_id": shard_id,
                "cand_id": cid,
                "input_dir": str(shard_in),
                "output_dir": str(out_dir / "af3_out_colab" / shard_id),
                "n_jsons": len(shard_jsons),
                "json_files": [Path(p).name for p in shard_jsons],
            }
        )

    manifest = {
        "out_dir": str(out_dir),
        "n_constructs": len(constructs),
        "n_total_jsons": len(all_json_paths),
        "n_n523_jobs": 0,
        "states": [{"state": st, "glycoform": gf, "seeds": list(sd)} for st, gf, sd in states],
        "constructs": [
            {
                "cand_id": c["cand_id"],
                "shard_id": c["shard_id"],
                "source_n174a_cand_id": c["source_n174a_cand_id"],
                "recipe_id": c["recipe_id"],
                "hinge": c["hinge"],
                "hinge_seq": c["hinge_seq"],
                "is_control": bool(c.get("is_control", False)),
                "subunit_len": c["subunit_len"],
                "n_cys": c["binder_chains"][0]["sequence"].count("C"),
                "has_his_tag": "HHHH" in c["binder_chains"][0]["sequence"],
                "sequence": c["binder_chains"][0]["sequence"],
                "n174_reversion": c["n174_reversion"],
                "hygiene": c["hygiene"],
            }
            for c in constructs
        ],
        "shards": shards_meta,
    }
    manifest_path = out_dir / "wave16b_wt_n174_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {
        "status": "WT_N174_JSONS_BUILT",
        "out_dir": str(out_dir),
        "manifest_json": str(manifest_path),
        "n_constructs": len(constructs),
        "n_total_jsons": len(all_json_paths),
        "n_n523_jobs": 0,
        "shards": shards_meta,
    }


def enqueue_wt_n174_to_colab(
    *,
    manifest_json: Path,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    priority: str = "high",
    gpu_waterfall: Sequence[str] = COLAB_WATERFALL_REQUEST,
    overwrite: bool = False,
    build_spec_fn: Callable[..., dict[str, Any]] = cpm.build_job_spec,
    enqueue_fn: Callable[..., Path] = cpm.enqueue_job,
) -> dict[str, Any]:
    """Enqueue all WT-N174 shards as `af3_validate` (`priority="high"`, `G4->A100->L4`) onto Colab."""
    manifest = json.loads(Path(manifest_json).read_text(encoding="utf-8"))
    requested_wf = [str(g).strip().upper() for g in gpu_waterfall if str(g).strip()]
    for banned in ("H100", "T4", "V5E1"):
        if banned in requested_wf:
            raise ValueError(f"Forbidden GPU tier {banned!r} in gpu_waterfall={requested_wf}")

    enqueued: list[dict[str, Any]] = []
    for sh in manifest["shards"]:
        jid = str(sh["shard_id"])
        spec = build_spec_fn(
            job_id=jid,
            job_type="af3_validate",
            priority=priority,
            gpu_waterfall=requested_wf,
            input_dir=Path(sh["input_dir"]),
            output_dir=Path(sh["output_dir"]),
        )
        # Ensure ZERO H100/T4/V5E1 in resolved waterfall
        for tier in spec.get("gpu_waterfall", []):
            if tier in ("H100", "T4", "V5E1"):
                raise ValueError(f"Job {jid} resolved forbidden tier {tier!r}")
        qpath = enqueue_fn(Path(queue_dir), spec, overwrite=overwrite)
        enqueued.append(
            {
                "job_id": spec["job_id"],
                "queue_file": str(qpath),
                "n_inputs": spec.get("n_inputs"),
                "max_tokens": spec.get("max_tokens"),
                "buckets": spec.get("buckets"),
                "gpu_waterfall": spec.get("gpu_waterfall"),
                "priority": spec.get("priority"),
            }
        )
    return {
        "status": "WT_N174_COLAB_ENQUEUED",
        "queue_dir": str(queue_dir),
        "n_jobs_enqueued": len(enqueued),
        "jobs": enqueued,
    }


WT_N174_TSV_FIELDS: tuple[str, ...] = w16b.TSV_FIELDS + (
    "iso2_pass",
    "iso2_intact",
    "iso2_n_intact_samples",
    "iso2_best_seed",
    "iso2_gal_iptm_mean",
    "iso2_n_gals_engaged_c45",
    "iso2_core_fuc_c45",
    "shard_complete",
)


def score_wt_n174_outputs(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    prod_dir: Path = DEFAULT_PROD_DIR,
    gal3_msa_json: Path = w16.DEFAULT_GAL3_MSA_JSON,
    full_bare_cif: Path | None = None,
    include_full_gal3c_wt: bool = True,
    states: Sequence[tuple[str, str, Sequence[int]]] = GLYCOFORM_STATES,
    score_state_fn: Callable[..., dict[str, Any]] = w16b._score_pooled_state,
    relax: bool = True,
    relaxer: rbs.PreScoreRelaxer | None = None,
) -> dict[str, Any]:
    """Score completed WT-N174 Colab AF3 shard outputs and write summary TSV/JSON."""
    out_dir = Path(out_dir)
    inputs_all = out_dir / "inputs_all"
    af3_colab_root = out_dir / "af3_out_colab"

    constructs = build_wt_n174_homotrimer_constructs(
        prod_dir=prod_dir,
        gal3_msa_json=gal3_msa_json,
        include_full_gal3c_wt=include_full_gal3c_wt,
    )
    fb_cif = w14.resolve_full_bare_cif(full_bare_cif)
    fb_map = structure.load_full_bare_steric_map(fb_cif, exclude_ranges=((549, 726),)) if fb_cif.exists() else None

    state_prefixes = {
        "n624_a3g1f": "a3g1f",
        "n624_a3g0f": "a3g0f",
        "n624_a4g2f_iso1": "iso1",
        "n624_a4g2f_iso2": "iso2",
    }

    rows: list[dict[str, Any]] = []
    all_state_scores: dict[str, dict[str, Any]] = {}
    n_shards_complete = 0

    accepts_relaxer = "relaxer" in inspect.signature(score_state_fn).parameters
    owned_relaxer = rbs.PreScoreRelaxer() if (relax and relaxer is None) else None
    active_relaxer = relaxer if relaxer is not None else owned_relaxer
    try:
        for cand in constructs:
            cid = str(cand["cand_id"])
            shard_id = str(cand["shard_id"])
            val_af3_dir = af3_colab_root / shard_id / "val_af3"
            st_map: dict[str, Any] = {}
            shard_complete = val_af3_dir.is_dir()

            for st_name, _gf_key, seeds in states:
                seed_runs = [
                    (
                        int(s),
                        w16b._find_pred_dir(val_af3_dir, f"{cid}_{st_name}_s{int(s)}"),
                        inputs_all / f"{cid}_{st_name}_s{int(s)}.json",
                    )
                    for s in seeds
                ]
                if not all(w16b._is_af3_job_complete(pdir, num_samples=5) for _s, pdir, _jp in seed_runs):
                    shard_complete = False
                state_kwargs: dict[str, Any] = {
                    "cand": cand,
                    "state_name": st_name,
                    "seed_runs": seed_runs,
                    "full_bare_map": fb_map,
                }
                if accepts_relaxer:
                    state_kwargs["relaxer"] = active_relaxer if relax else None
                st_map[st_name] = score_state_fn(**state_kwargs)

            if shard_complete:
                n_shards_complete += 1

            all_state_scores[cid] = st_map
            panel_ev = w16.evaluate_wave16_complex_panel(st_map, requires_sushi4_lock=False)
            pos_st = st_map.get("pos_n624_a3g3f", {})
            row: dict[str, Any] = {
                "cand_id": cid,
                "recipe_id": cand.get("recipe_id", ""),
                "hinge": cand.get("hinge", ""),
                "is_control": bool(cand.get("is_control", False)),
                "control_role": cand.get("control_role", ""),
                "pos_pass": bool(panel_ev["pos_pass"]),
                "panel_pass": bool(shard_complete and panel_ev["panel_pass"]),
                "all_intact": bool(panel_ev["all_intact"]),
                "n_intact_samples_pos": pos_st.get("n_intact_samples", ""),
                "best_seed_pos": pos_st.get("best_seed", ""),
                "best_sample_pos": pos_st.get("best_sample", ""),
                "pos_gal_iptm_mean": pos_st.get("gal_iptm_mean", ""),
                "pos_n_gals_engaged_c45": pos_st.get("n_gals_engaged_c45", ""),
                "pos_ch_pi_trp_tyr_gal": pos_st.get("ch_pi_trp_tyr_gal", ""),
                "pos_o4_hbond_ok": pos_st.get("o4_hbond_ok", ""),
                "pos_min_gal_o34_dist_A": pos_st.get("min_gal_o34_dist_A", ""),
                "pos_core_fuc_c45": pos_st.get("core_fuc_c45", ""),
                "pos_core_cf_c45": pos_st.get("core_cf_c45", ""),
                "pos_full_bare_clash_3A": pos_st.get("full_bare_clash_3A", ""),
                "pos_gal_o34_steric_close_contact_DIAGNOSTIC": pos_st.get(
                    "gal_o34_steric_close_contact_DIAGNOSTIC", ""
                ),
                "delta_intra_DIAGNOSTIC_DO_NOT_GATE": panel_ev["delta_intra_DIAGNOSTIC_DO_NOT_GATE"],
                "intra_comp_iptms_DIAGNOSTIC_DO_NOT_GATE": json.dumps(
                    panel_ev["intra_comp_iptms_DIAGNOSTIC_DO_NOT_GATE"]
                ),
                "shard_complete": bool(shard_complete),
            }
            for st_name, pfx in state_prefixes.items():
                sd = st_map.get(st_name, {})
                row[f"{pfx}_pass"] = sd.get("state_pass", "")
                row[f"{pfx}_intact"] = sd.get("intact", "")
                row[f"{pfx}_n_intact_samples"] = sd.get("n_intact_samples", "")
                row[f"{pfx}_best_seed"] = sd.get("best_seed", "")
                row[f"{pfx}_gal_iptm_mean"] = sd.get("gal_iptm_mean", "")
                row[f"{pfx}_n_gals_engaged_c45"] = sd.get("n_gals_engaged_c45", "")
                row[f"{pfx}_core_fuc_c45"] = sd.get("core_fuc_c45", "")
            rows.append(row)
    finally:
        relax_stats = dict(active_relaxer.stats) if active_relaxer is not None else {}
        if owned_relaxer is not None:
            owned_relaxer.close()

    summary_tsv = out_dir / "wave16b_wt_n174_summary.tsv"
    w16r._write_tsv(summary_tsv, rows, WT_N174_TSV_FIELDS)
    scores_json = out_dir / "wave16b_wt_n174_scores.json"
    scores_json.write_text(
        json.dumps(
            {
                "updated_utc": w16._utc_now(),
                "relax": bool(relax),
                "relax_stats": relax_stats,
                "n_constructs": len(constructs),
                "n_shards_complete": n_shards_complete,
                "rows": rows,
                "state_scores": all_state_scores,
            },
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "status": "WT_N174_SCORE_COMPLETE",
        "out_dir": str(out_dir),
        "relax": bool(relax),
        "relax_stats": relax_stats,
        "n_constructs": len(constructs),
        "n_shards_complete": n_shards_complete,
        "summary_tsv": str(summary_tsv),
        "scores_json": str(scores_json),
        "n_pos_pass_designs": sum(1 for r in rows if (not r["is_control"]) and r["pos_pass"]),
        "n_panel_pass_designs": sum(1 for r in rows if (not r["is_control"]) and r["panel_pass"]),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build & Enqueue WT-N174 Mini-Gal3 Homotrimer AF3 Panel.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--prod-dir", type=Path, default=DEFAULT_PROD_DIR)
    ap.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    ap.add_argument("--full-bare-cif", type=Path, default=None)
    ap.add_argument("--no-full-gal3c-wt", action="store_true")
    ap.add_argument("--enqueue-colab", action="store_true")
    ap.add_argument("--overwrite-queue", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument(
        "--relax",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run pre-scoring relaxation (tmol/OpenMM GLYCAM06j) before clash/H-bond scoring (default: ON).",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.score_only:
        scored = score_wt_n174_outputs(
            out_dir=args.out_dir,
            prod_dir=args.prod_dir,
            full_bare_cif=args.full_bare_cif,
            include_full_gal3c_wt=(not args.no_full_gal3c_wt),
            relax=args.relax,
        )
        print(json.dumps(scored, indent=2))
        return 0

    built = generate_wt_n174_af3_jsons(
        out_dir=args.out_dir,
        prod_dir=args.prod_dir,
        full_bare_cif=args.full_bare_cif,
        include_full_gal3c_wt=(not args.no_full_gal3c_wt),
    )
    out: dict[str, Any] = {"build": built}
    if args.enqueue_colab:
        out["enqueue"] = enqueue_wt_n174_to_colab(
            manifest_json=Path(built["manifest_json"]),
            queue_dir=args.queue_dir,
            overwrite=args.overwrite_queue,
        )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
