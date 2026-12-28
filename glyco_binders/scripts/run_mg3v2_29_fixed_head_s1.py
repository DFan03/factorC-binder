#!/usr/bin/env python3
"""Strategy 1 Fixed-Head `RFD4-Proteina` `H3` Elbow (`16` BBs, `10–14 aa`) on `29_l1_1_sol01` (`118 aa`).

Exact same fixed-head `RFD4-Proteina v0.0.3` + `SolubleMPNN` recipe as `#104` Strategy 1
(`K118 -> CC-Tri N88`, `10–14 aa` fold-integrated helical elbow, `0 Cys / 0 de novo Pro / 0 sequon`):
  - Stage 0 (`.done_stage0_validate`): Align Stage 1B winner `v2_split_nc_3h_29_l1_1_sol01`
    (`seed-101_sample-0/model_relaxed.cif`) onto `w16b` bound `S3–S6` heads (`1KJL 145..187`)
    inside intact `Sushi 4+5 + A3G3F + CC-Tri`, author AtomWorks CIF, and validate via
    `check_annotated_cif.py` + `inspect_cif.py` + `get_dataset_from_cfg`.
  - Stage 1 (`.done_stage1_rfd4`): Generate `16` backbones (`RFD4-Proteina v0.0.3`, ZERO `RFD3`) on `work`.
  - Stage 2 (`.done_stage2_mpnn`): Run `SolubleMPNN` (`2` seqs/bb, `--omit_AA CP`, `--pack_side_chains 1`),
    fixing `HEAD_29_SEQ` (`1..118`) + `CCTRI_CORE_TAIL_SEQ` (`last 29 aa`).
  - Stage 3 (`.done_stage3_prefilter`): 0-GPU prefilter (`0` clashes `<2.2 Å` of newly designed elbow + G88
    against target, glycans, heads, and C3 symmetry; `0 Cys / 0 de novo Pro / 0 sequon`; `new_helix_frac >= 0.50`)
    -> `summary.tsv`.
  - Stage 4: Stage top `8` unique-BB winners into `af3_ready/stage1a_apo_1x/` (`HEAD_29_SEQ + elbow`
    alone, NO stalk) and enqueue onto Colab (`priority="high"`, `["L4", "A100"]`).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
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
import enqueue_mg3v2_29_stage2 as e29  # noqa: E402
import run_fixed_head_trimer_design as fht  # noqa: E402
import run_mini_gal3_v2 as mg3v2  # noqa: E402
import run_wave12_track3_rfd4_ca2_fixed as rfd4f  # noqa: E402
import run_wave15_multivalent_s4lock as w15  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402

RFD3_BANNED: bool = True
RFD4_VERSION: str = "v0.0.3"
RECIPE_ID: str = "mg3v2_29_s1_elbow_10_14"

HEAD_29_ID: str = e29.HEAD_29_ID
HEAD_29_SEQ: str = e29.HEAD_29_SEQ  # 118 aa
CCTRI_SEQ: str = fht.CCTRI_SEQ  # 30 aa
CCTRI_CORE_TAIL_SEQ: str = fht.CCTRI_CORE_TAIL_SEQ  # 29 aa
HEAD_29_NATIVE_PRO_1BASED: tuple[int, ...] = tuple(
    i + 1 for i, aa in enumerate(HEAD_29_SEQ) if aa == "P"
)  # FHFNP inside S3-S6 (44)

DEFAULT_29_HOLO_CIF: Path = (
    REPO_ROOT
    / "glyco_binders"
    / "runs"
    / "mini_gal3_v2_pilot"
    / "stage1b_holo3x"
    / "stage1b_holo3x_af3_out_colab"
    / "mg3v2_w1_stage1b_holo3x_s01"
    / "val_af3"
    / "v2_split_nc_3h_29_l1_1_sol01_holo_3x_n624_a3g3f_s101"
    / "seed-101_sample-0"
    / "model_relaxed.cif"
)
DEFAULT_W16B_REF_CIF: Path = fht.DEFAULT_REF_CIF
DEFAULT_GAL3_MSA_JSON: Path = mg3v2.DEFAULT_GAL3_MSA_JSON
DEFAULT_OUT_DIR: Path = REPO_ROOT / "glyco_binders" / "runs" / "mg3v2_29_fixed_head_s1"
DEFAULT_QUEUE_DIR: Path = REPO_ROOT / "glyco_binders" / "runs" / "wave15_multivalent_s4lock" / "pool_queue"

ELBOW_MIN_LEN: int = 10
ELBOW_MAX_LEN: int = 14
COLAB_WATERFALL: tuple[str, ...] = ("L4", "A100")

SUMMARY_TSV_FIELDS: tuple[str, ...] = (
    "rank",
    "cand_id",
    "bb_id",
    "seq_source",
    "prefilter_pass",
    "subunit_len",
    "elbow_seq",
    "elbow_len",
    "n_cys",
    "n_denovo_pro",
    "n_sequons",
    "mpnn_score",
    "mpnn_conf",
    "new_helix_frac",
    "new_ss_frac",
    "new_pack_contacts_5A",
    "ca_ca_min_A",
    "ca_ca_max_A",
    "junction_ca_ca_min_A",
    "junction_ca_ca_max_A",
    "clashes_new_env_22A",
    "clashes_c3_new_target_22A",
    "clashes_c3_new_inter_22A",
    "c3_junc_ca_ca_max_A",
    "c3_complex_cif",
    "head_only_seq",
    "sequence",
    "reject_reasons",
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
            w.writerow({k: r.get(k, "") for k in fieldnames})
    return path


def _done_flag(out_dir: Path, stage: str) -> Path:
    return Path(out_dir) / f".done_{stage}"


def _renumber_residues(
    res_list: Sequence[tuple[int, str, list[tuple[str, str, np.ndarray]]]],
    *,
    start: int = 1,
) -> list[tuple[int, str, list[tuple[str, str, np.ndarray]]]]:
    return [(int(start) + i, comp, atoms) for i, (_r, comp, atoms) in enumerate(res_list)]


def extract_29_w16b_fixed_reference(
    *,
    holo_29_cif: Path = DEFAULT_29_HOLO_CIF,
    w16b_ref_cif: Path = DEFAULT_W16B_REF_CIF,
) -> dict[str, Any]:
    """Align `29_l1_1_sol01` (`B, C, D`) onto `w16b` bound `S3–S6` (`1KJL 145..187`) inside `A + E..P + CC-Tri`."""
    cx29 = structure.load_structure(
        holo_29_cif, target_chain="A", binder_chain="B", glycan_chain_ids=w15.A3G3F_CHAIN_IDS
    )
    w_ref = fht.extract_w16b_fixed_reference(w16b_ref_cif)
    cx_w = structure.load_structure(
        w16b_ref_cif, target_chain="A", binder_chain="B", glycan_chain_ids=w15.A3G3F_CHAIN_IDS
    )

    chains_bcd: dict[str, dict[str, Any]] = {}
    k118_to_g88: dict[str, float] = {}
    for cid in ("B", "C", "D"):
        ch29 = cx29.all_chains[cid]
        seq29 = "".join(w16.AA3_TO_1[str(rn).strip().upper()] for rn in ch29.resnames)
        if seq29 != HEAD_29_SEQ:
            raise ValueError(f"Chain {cid} in {holo_29_cif} != HEAD_29_SEQ")
        meta = mg3v2.verify_v2_wt_motif_in_seq(seq29, label=f"{HEAD_29_ID}_{cid}")
        s36_idx0 = int(meta["s36_start_idx0"])
        ca29 = ch29.ca_coords()
        ref_s36_ca = cx_w.all_chains[cid].ca_coords()[19:62]  # 1KJL 145..187
        rot, mc, tc = structure.kabsch_align(ca29[s36_idx0 + 1 : s36_idx0 + mg3v2.GAL3_V2_LEN], ref_s36_ca)

        raw_29_res = fht._collect_chain_res(ch29, lo_1based=1, hi_1based=len(HEAD_29_SEQ), renumber_from=1)
        head_aligned = fht._transform_residue_list(raw_29_res, rot, mc, tc)
        k118_ca = (ca29[-1] - mc) @ rot + tc
        g88_ca = cx_w.all_chains[cid].ca_coords()[87]
        k118_to_g88[cid] = round(float(np.linalg.norm(k118_ca - g88_ca)), 3)

        cctri_res = list(w_ref["chains_bcd"][cid]["cctri_88_117"])
        full_res = _renumber_residues(list(head_aligned) + cctri_res, start=1)
        ca_all = np.asarray(
            [dict((an, xyz) for _, an, xyz in atoms)["CA"] for _, _, atoms in full_res],
            dtype=np.float64,
        )
        chains_bcd[cid] = {
            "head_1_118": head_aligned,
            "cctri_88_117": cctri_res,
            "full": full_res,
            "ca_all": ca_all,
        }

    return {
        "holo_29_cif": str(holo_29_cif),
        "w16b_ref_cif": str(w16b_ref_cif),
        "chain_a": w_ref["chain_a"],
        "glycan_chains": w_ref["glycan_chains"],
        "chains_bcd": chains_bcd,
        "k118_to_g88_A": k118_to_g88,
    }


def prepare_rfd4_inputs(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    holo_29_cif: Path = DEFAULT_29_HOLO_CIF,
    w16b_ref_cif: Path = DEFAULT_W16B_REF_CIF,
    n_designs: int = 16,
    batch_size: int = 4,
    seed: int = 20261251,
    rfd4_gen: Path = w16.DEFAULT_RFD4_GEN,
    gpu_lock_path: Path | None = w16.DEFAULT_GPU_LOCK_PATH,
) -> dict[str, Any]:
    """Prepare raw CIF, AtomWorks authoring script, YAML spec, and RFD4 command for `29_l1_1_sol01` S1."""
    out_dir = Path(out_dir)
    rfd4_in_dir = out_dir / "stage0_rfd4_inputs"
    rfd4_in_dir.mkdir(parents=True, exist_ok=True)
    ref = extract_29_w16b_fixed_reference(holo_29_cif=holo_29_cif, w16b_ref_cif=w16b_ref_cif)

    raw_cif = rfd4_in_dir / f"raw_{RECIPE_ID}.cif"
    ann_cif = rfd4_in_dir / f"ann_{RECIPE_ID}.cif"
    author_py = rfd4_in_dir / f"author_{RECIPE_ID}.py"
    spec_yaml = rfd4_in_dir / f"spec_{RECIPE_ID}.yaml"
    cmd_json = rfd4_in_dir / f"rfd4_cmd_{RECIPE_ID}.json"

    raw_meta = w16._write_raw_wave16_cif(
        raw_cif,
        protein_chains=[
            ("A", ref["chain_a"]),
            ("B", ref["chains_bcd"]["B"]["full"]),
            ("C", ref["chains_bcd"]["C"]["head_1_118"]),
            ("D", ref["chains_bcd"]["D"]["head_1_118"]),
            ("Q", ref["chains_bcd"]["C"]["cctri_88_117"]),
            ("R", ref["chains_bcd"]["D"]["cctri_88_117"]),
        ],
        ligand_chains=ref["glycan_chains"],
        include_a3g3f_struct_conn=True,
        glycan_anchor_chain="A",
        glycan_anchor_resid=599,
    )

    exp_segs = [
        {
            "new_chain": False,
            "anchor_chain": "B",
            "anchor_resid": len(HEAD_29_SEQ),  # K118 -> insert [10..14] -> G88 (resid 119)
            "insert_before": False,
            "seg_min": ELBOW_MIN_LEN,
            "seg_max": ELBOW_MAX_LEN,
            "force_helix": True,
        }
    ]
    author_py.write_text(
        w16.build_wave16_atomworks_author_script(
            raw_cif=raw_cif,
            out_annotated_cif=ann_cif,
            expandable_segments=exp_segs,
            hotspots_chain_a_seq_resids=(),
            cath_by_chain=None,
            forbid_cys_pro_on_expandable=True,
        ),
        encoding="utf-8",
    )
    spec_yaml.write_text(f"{RECIPE_ID}:\n  input: {ann_cif}\n  input_as_annotated_cif: true\n", encoding="utf-8")

    eff_bs = max(1, min(int(batch_size), int(n_designs)))
    rfd4_out = out_dir / "stage1_rfd4_out" / RECIPE_ID
    rfd4_cmd = w16.build_wave16_rfd4_generate_cmd(
        spec_yaml=spec_yaml,
        out_dir=rfd4_out,
        run_name=RECIPE_ID,
        n_designs=int(n_designs),
        batch_size=eff_bs,
        seed=int(seed),
        rfd4_gen=rfd4_gen,
        gpu_lock_path=gpu_lock_path,
    )
    if any("rfd3" in str(tok).lower() for tok in rfd4_cmd):
        raise RuntimeError(f"RFD3 is permanently banned: {rfd4_cmd}")

    _write_json(
        cmd_json,
        {
            "recipe_id": RECIPE_ID,
            "generator": "RFD4-Proteina",
            "rfd4_version": RFD4_VERSION,
            "rfd3_banned": True,
            "n_designs": int(n_designs),
            "batch_size": eff_bs,
            "seed": int(seed),
            "cmd": rfd4_cmd,
            "env": rfd4f.build_rfd4_runtime_env(),
        },
    )
    manifest = {
        "pipeline": "mg3v2_29_fixed_head_s1",
        "generated_utc": _utc_now(),
        "rfd3_banned": RFD3_BANNED,
        "rfd4_version": RFD4_VERSION,
        "holo_29_cif": str(holo_29_cif),
        "w16b_ref_cif": str(w16b_ref_cif),
        "k118_to_g88_A": ref["k118_to_g88_A"],
        "recipes": {
            RECIPE_ID: {
                "recipe_id": RECIPE_ID,
                "n_designs": int(n_designs),
                "batch_size": eff_bs,
                "has_covalent_links": True,
                "design_chain": "B",
                "expandable_segments": exp_segs,
                "raw_cif": str(raw_cif),
                "annotated_cif": str(ann_cif),
                "author_script": str(author_py),
                "spec_yaml": str(spec_yaml),
                "cmd_json": str(cmd_json),
                "rfd4_out_dir": str(rfd4_out),
                "rfd4_cmd": rfd4_cmd,
                "raw_meta": raw_meta,
            }
        },
    }
    _write_json(out_dir / "manifest.json", manifest)
    return manifest


def parse_29_s1_segments(seq: str) -> dict[str, Any]:
    """Parse `HEAD_29_SEQ (118 aa) — [H3 elbow (10..14 aa)] — CC-Tri (30 aa)`."""
    s = str(seq).strip().upper()
    if not s.startswith(HEAD_29_SEQ):
        raise ValueError("Sequence does not start with fixed HEAD_29_SEQ")
    cc_idx = s.find(CCTRI_CORE_TAIL_SEQ, len(HEAD_29_SEQ))
    if cc_idx < 0:
        raise ValueError("Sequence missing fixed CCTRI_CORE_TAIL_SEQ")
    cc_start = cc_idx - 1  # include G88 N-cap
    if cc_start + len(CCTRI_SEQ) != len(s):
        raise ValueError("Unexpected trailing residues after CC-Tri")
    elbow_start = len(HEAD_29_SEQ)
    elbow_end = cc_start
    if elbow_end <= elbow_start:
        raise ValueError("Empty H3 elbow segment")
    return {
        "head_span_0based": (0, elbow_start),
        "elbow_span_0based": (elbow_start, elbow_end),
        "cc_span_0based": (cc_start, len(s)),
        "elbow_seq": s[elbow_start:elbow_end],
        "elbow_len": elbow_end - elbow_start,
        "head_only_seq": s[:elbow_end],  # head + H3 elbow alone, NO CC-Tri stalk
        "fixed_indices_0based": list(range(0, elbow_start)) + list(range(cc_start + 1, len(s))),
        "native_pro_positions_1based": list(HEAD_29_NATIVE_PRO_1BASED),
    }


def _build_c3_complex(
    *,
    design_struct_path: Path,
    ref: Mapping[str, Any],
    seg_info: Mapping[str, Any],
    out_cif: Path,
) -> dict[str, Any]:
    cx = structure.load_structure(
        design_struct_path, target_chain="A", binder_chain="B", glycan_chain_ids=w15.A3G3F_CHAIN_IDS
    )
    b_ch = cx.all_chains["B"]
    b_res = _renumber_residues(w16._collect_clean_chain_residues(b_ch, strip_oxt=True), start=1)
    b_cas = b_ch.ca_coords()

    e0, e1 = seg_info["elbow_span_0based"]
    cc_s, cc_e = seg_info["cc_span_0based"]
    b_anchor_idx = list(range(len(HEAD_29_SEQ) - 10, len(HEAD_29_SEQ))) + list(range(cc_s, min(cc_e, cc_s + 10)))
    ref_anchor_idx = list(range(len(HEAD_29_SEQ) - 10, len(HEAD_29_SEQ))) + list(
        range(len(HEAD_29_SEQ), min(len(HEAD_29_SEQ) + 10, len(HEAD_29_SEQ) + len(CCTRI_SEQ)))
    )
    b_anc_xyz = b_cas[b_anchor_idx]

    sym_chains: dict[str, list[tuple[int, str, list[tuple[str, str, np.ndarray]]]]] = {}
    new_xyz_by_chain: dict[str, np.ndarray] = {}
    junc_dists: list[float] = []

    for cid in ("B", "C", "D"):
        r_data = ref["chains_bcd"][cid]
        if cid == "B":
            b_on_c = b_res
        else:
            rot, mc, tc = structure.kabsch_align(b_anc_xyz, r_data["ca_all"][ref_anchor_idx])
            b_on_c = fht._transform_residue_list(b_res, rot, mc, tc)

        graft = list(b_on_c[e0 : cc_s + 1])  # elbow + G88 N-cap
        new_xyz_by_chain[cid] = np.asarray(
            [xyz for _r, _c, atoms in graft for _el, _an, xyz in atoms],
            dtype=np.float64,
        )
        assembled = _renumber_residues(
            list(r_data["head_1_118"]) + graft + list(r_data["cctri_88_117"][1:]),
            start=1,
        )
        sym_chains[cid] = assembled
        for i1, i2 in ((e0 - 1, e0), (e1, e1 + 1)):
            ca1 = dict((an, xyz) for _, an, xyz in assembled[i1][2]).get("CA")
            ca2 = dict((an, xyz) for _, an, xyz in assembled[i2][2]).get("CA")
            if ca1 is not None and ca2 is not None:
                junc_dists.append(float(np.linalg.norm(ca1 - ca2)))

    w16._write_raw_wave16_cif(
        out_cif,
        protein_chains=[
            ("A", ref["chain_a"]),
            ("B", sym_chains["B"]),
            ("C", sym_chains["C"]),
            ("D", sym_chains["D"]),
        ],
        ligand_chains=ref["glycan_chains"],
        include_a3g3f_struct_conn=True,
        glycan_anchor_chain="A",
        glycan_anchor_resid=599,
    )

    cx_c3 = structure.load_structure(
        out_cif, target_chain="A", binder_chain="B", glycan_chain_ids=w15.A3G3F_CHAIN_IDS
    )
    target_xyz = np.vstack(
        [cx_c3.all_chains["A"].xyz] + [cx_c3.all_chains[g].xyz for g in w15.A3G3F_CHAIN_IDS if g in cx_c3.all_chains]
    )
    env_b_parts = [cx.all_chains[c].xyz for c in ("A", "C", "D", "Q", "R") if c in cx.all_chains]
    env_b_parts.extend(cx.all_chains[g].xyz for g in w15.A3G3F_CHAIN_IDS if g in cx.all_chains)
    env_b_xyz = np.vstack(env_b_parts)
    clashes_new_env = int(
        np.sum(np.linalg.norm(new_xyz_by_chain["B"][:, None, :] - env_b_xyz[None, :, :], axis=-1) < 2.2)
    )
    clashes_c3_new_target = sum(
        int(np.sum(np.linalg.norm(new_xyz_by_chain[c][:, None, :] - target_xyz[None, :, :], axis=-1) < 2.2))
        for c in ("B", "C", "D")
    )
    clashes_c3_new_inter = 0
    for c1, c2 in (("B", "C"), ("C", "D"), ("B", "D")):
        clashes_c3_new_inter += int(
            np.sum(np.linalg.norm(new_xyz_by_chain[c1][:, None, :] - cx_c3.all_chains[c2].xyz[None, :, :], axis=-1) < 2.2)
        )

    return {
        "c3_complex_cif": str(out_cif),
        "clashes_new_env_22A": clashes_new_env,
        "clashes_c3_new_target_22A": clashes_c3_new_target,
        "clashes_c3_new_inter_22A": clashes_c3_new_inter,
        "c3_junc_ca_ca_max_A": round(max(junc_dists), 3) if junc_dists else 0.0,
    }


def evaluate_candidate(
    *,
    cand_id: str,
    bb_id: str,
    seq_source: str,
    struct_path: Path,
    ref: Mapping[str, Any],
    c3_out_dir: Path,
    mpnn_score: float | None = None,
    mpnn_conf: float | None = None,
) -> dict[str, Any]:
    """Run 0-GPU prefilter on a `29_l1_1_sol01` Strategy 1 H3 elbow design."""
    cx = structure.load_structure(
        struct_path, target_chain="A", binder_chain="B", glycan_chain_ids=w15.A3G3F_CHAIN_IDS
    )
    b_ch = cx.all_chains["B"]
    seq = "".join(w16.AA3_TO_1.get(str(rn).strip().upper(), "X") for rn in b_ch.resnames)
    if "X" in seq:
        raise ValueError(f"{cand_id}: non-standard residue in Chain B")

    seg_info = parse_29_s1_segments(seq)
    hyg = fht._check_seq_hygiene(seq, native_pro_positions_1based=seg_info["native_pro_positions_1based"])

    cas = b_ch.ca_coords()
    ca_dists = [float(np.linalg.norm(cas[i + 1] - cas[i])) for i in range(len(cas) - 1)]
    e0, e1 = seg_info["elbow_span_0based"]
    junc_dists = [ca_dists[i] for i in (e0 - 1, e1 - 1) if 0 <= i < len(ca_dists)]

    ss = mg3v2._assign_residue_ss(b_ch)
    new_idx = list(range(e0, e1))
    fixed_idx = [i for i in range(b_ch.n_res) if i not in set(new_idx)]
    new_helix_frac = float(sum(1 for i in new_idx if ss[i] == "H")) / float(max(1, len(new_idx)))
    new_ss_frac = float(sum(1 for i in new_idx if ss[i] in ("H", "E"))) / float(max(1, len(new_idx)))

    new_res_atoms = [b_ch.xyz[b_ch.atom_res == i] for i in new_idx]
    fix_res_atoms = [b_ch.xyz[b_ch.atom_res == i] for i in fixed_idx if all(abs(i - j) > 1 for j in new_idx)]
    n_pack_contacts = 0
    for ra in new_res_atoms:
        for fa in fix_res_atoms:
            if len(ra) > 0 and len(fa) > 0 and float(np.linalg.norm(ra[:, None, :] - fa[None, :, :], axis=-1).min()) <= 5.0:
                n_pack_contacts += 1

    c3_ev = _build_c3_complex(
        design_struct_path=struct_path,
        ref=ref,
        seg_info=seg_info,
        out_cif=c3_out_dir / f"{cand_id}_c3.cif",
    )

    ca_min = min(ca_dists) if ca_dists else 0.0
    ca_max = max(ca_dists) if ca_dists else 99.9
    j_min = min(junc_dists) if junc_dists else 0.0
    j_max = max(junc_dists) if junc_dists else 99.9

    reasons: list[str] = []
    if hyg["n_cys"] > 0:
        reasons.append(f"cys={hyg['n_cys']}")
    if hyg["n_denovo_pro"] > 0:
        reasons.append(f"denovo_pro={hyg['n_denovo_pro']}")
    if hyg["n_sequons"] > 0:
        reasons.append(f"sequon={hyg['n_sequons']}")
    if ca_min < 3.5 or ca_max > 4.1:
        reasons.append(f"ca_ca={ca_min:.2f}..{ca_max:.2f}")
    if j_min < 3.5 or j_max > 4.1:
        reasons.append(f"junc_ca_ca={j_min:.2f}..{j_max:.2f}")
    if c3_ev["clashes_new_env_22A"] > 0:
        reasons.append(f"clash_new_env={c3_ev['clashes_new_env_22A']}")
    if c3_ev["clashes_c3_new_target_22A"] > 0:
        reasons.append(f"clash_c3_target={c3_ev['clashes_c3_new_target_22A']}")
    if c3_ev["clashes_c3_new_inter_22A"] > 0:
        reasons.append(f"clash_c3_inter={c3_ev['clashes_c3_new_inter_22A']}")
    if new_helix_frac < 0.50:
        reasons.append(f"low_h3_helix={new_helix_frac:.2f}")
    if n_pack_contacts < 4:
        reasons.append(f"low_pack_contacts={n_pack_contacts}")

    return {
        "cand_id": cand_id,
        "bb_id": bb_id,
        "seq_source": seq_source,
        "prefilter_pass": len(reasons) == 0,
        "subunit_len": len(seq),
        "elbow_seq": seg_info["elbow_seq"],
        "elbow_len": seg_info["elbow_len"],
        "n_cys": hyg["n_cys"],
        "n_denovo_pro": hyg["n_denovo_pro"],
        "n_sequons": hyg["n_sequons"],
        "mpnn_score": round(float(mpnn_score), 4) if mpnn_score is not None else "",
        "mpnn_conf": round(float(mpnn_conf), 4) if mpnn_conf is not None else "",
        "new_helix_frac": round(new_helix_frac, 3),
        "new_ss_frac": round(new_ss_frac, 3),
        "new_pack_contacts_5A": int(n_pack_contacts),
        "ca_ca_min_A": round(ca_min, 3),
        "ca_ca_max_A": round(ca_max, 3),
        "junction_ca_ca_min_A": round(j_min, 3),
        "junction_ca_ca_max_A": round(j_max, 3),
        "clashes_new_env_22A": c3_ev["clashes_new_env_22A"],
        "clashes_c3_new_target_22A": c3_ev["clashes_c3_new_target_22A"],
        "clashes_c3_new_inter_22A": c3_ev["clashes_c3_new_inter_22A"],
        "c3_junc_ca_ca_max_A": c3_ev["c3_junc_ca_ca_max_A"],
        "c3_complex_cif": c3_ev["c3_complex_cif"],
        "head_only_seq": seg_info["head_only_seq"],
        "sequence": seq,
        "reject_reasons": "; ".join(reasons),
    }


def run_work_pipeline(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    holo_29_cif: Path = DEFAULT_29_HOLO_CIF,
    w16b_ref_cif: Path = DEFAULT_W16B_REF_CIF,
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
    n_designs: int = 16,
    batch_size: int = 4,
    n_mpnn_seqs: int = 2,
    top_k_apo: int = 8,
    mpnn_py: Path = fht.DEFAULT_MPNN_PY,
    mpnn_dir: Path = fht.DEFAULT_MPNN_DIR,
    sol_ckpt: Path = fht.DEFAULT_SOL_CKPT,
    sc_ckpt: Path = fht.DEFAULT_SC_CKPT,
    force: bool = False,
) -> dict[str, Any]:
    """Run Stage 0 -> RFD4 -> SolubleMPNN -> 0-GPU prefilter -> Stage 1A Apo 1x staging on `work`."""
    out_dir = Path(out_dir)
    manifest = prepare_rfd4_inputs(
        out_dir=out_dir,
        holo_29_cif=holo_29_cif,
        w16b_ref_cif=w16b_ref_cif,
        n_designs=n_designs,
        batch_size=batch_size,
    )

    s0_done = _done_flag(out_dir, "stage0_validate")
    if not s0_done.exists() or force:
        rep = w16.author_and_validate_wave16_rfd4_cifs(manifest["recipes"], verify_dataloader=True)
        _write_json(s0_done, {"stage": "stage0_validate", "completed_utc": _utc_now(), "reports": rep})

    rec = manifest["recipes"][RECIPE_ID]
    r_out = Path(rec["rfd4_out_dir"])
    s1_done = _done_flag(out_dir, "stage1_rfd4")
    if not s1_done.exists() or force:
        if r_out.exists() and force:
            shutil.rmtree(r_out)
        r_out.mkdir(parents=True, exist_ok=True)
        full_env = {**os.environ, **dict(rfd4f.build_rfd4_runtime_env()), "HF_ENDPOINT": "https://hf-mirror.com"}
        full_env.pop("CUDA_VISIBLE_DEVICES", None)
        proc = subprocess.run(rec["rfd4_cmd"], env=full_env, text=True, capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(f"RFD4 failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
        cifs = sorted((r_out / "inference_samples").glob("*/*_generated.cif"))
        if not cifs:
            raise RuntimeError(f"RFD4 produced 0 CIFs under {r_out}")
        _write_json(s1_done, {"stage": "stage1_rfd4", "completed_utc": _utc_now(), "n_cifs": len(cifs)})
    else:
        cifs = sorted((r_out / "inference_samples").glob("*/*_generated.cif"))

    s2_dir = out_dir / "stage2_solublempnn"
    pdb_dir = s2_dir / "mpnn_pdbs"
    sol_out = s2_dir / "solublempnn_out"
    pdb_dir.mkdir(parents=True, exist_ok=True)
    sol_out.mkdir(parents=True, exist_ok=True)

    bb_meta: dict[str, dict[str, Any]] = {}
    pdb_multi: dict[str, str] = {}
    fixed_multi: dict[str, str] = {}
    for idx_c, bb_cif in enumerate(cifs, start=1):
        bb_id = f"{RECIPE_ID}_bb{idx_c:02d}"
        bb_pdb = pdb_dir / f"{bb_id}.pdb"
        w15.convert_rfd4_cif_to_mpnn_pdb(bb_cif, bb_pdb, design_chain="B", target_chain="A")
        cx = structure.load_structure(bb_cif, target_chain="A", binder_chain="B", glycan_chain_ids=w15.A3G3F_CHAIN_IDS)
        b_seq = "".join(w16.AA3_TO_1[str(rn).strip().upper()] for rn in cx.all_chains["B"].resnames)
        seg = parse_29_s1_segments(b_seq)
        pdb_multi[str(bb_pdb)] = ""
        fixed_multi[str(bb_pdb)] = " ".join(f"B{i + 1}" for i in seg["fixed_indices_0based"])
        bb_meta[bb_id] = {"bb_id": bb_id, "bb_cif": str(bb_cif), "bb_pdb": str(bb_pdb)}

    s2_done = _done_flag(out_dir, "stage2_mpnn")
    if (not s2_done.exists() or force) and pdb_multi:
        pm_json = s2_dir / "sol_pdb_multi.json"
        fm_json = s2_dir / "sol_fixed_multi.json"
        _write_json(pm_json, pdb_multi)
        _write_json(fm_json, fixed_multi)
        sol_cmd = [
            "flock",
            "-s",
            str(w16.DEFAULT_GPU_LOCK_PATH),
            str(mpnn_py),
            str(mpnn_dir / "run.py"),
            "--model_type",
            "soluble_mpnn",
            "--checkpoint_soluble_mpnn",
            str(sol_ckpt),
            "--pdb_path_multi",
            str(pm_json),
            "--fixed_residues_multi",
            str(fm_json),
            "--chains_to_design",
            "B",
            "--omit_AA",
            "CP",
            "--out_folder",
            str(sol_out),
            "--batch_size",
            str(int(n_mpnn_seqs)),
            "--number_of_batches",
            "1",
            "--temperature",
            "0.15",
            "--seed",
            "20261251",
            "--pack_side_chains",
            "1",
            "--checkpoint_path_sc",
            str(sc_ckpt),
            "--number_of_packs_per_design",
            "1",
        ]
        res = subprocess.run(sol_cmd, cwd=str(mpnn_dir), text=True, capture_output=True)
        if res.returncode != 0:
            raise RuntimeError(f"SolubleMPNN failed:\n{res.stdout[-2000:]}\n{res.stderr[-2000:]}")
        _write_json(s2_done, {"stage": "stage2_mpnn", "completed_utc": _utc_now(), "n_bbs": len(bb_meta)})

    ref = extract_29_w16b_fixed_reference(holo_29_cif=holo_29_cif, w16b_ref_cif=w16b_ref_cif)
    c3_dir = out_dir / "c3_complexes"
    c3_dir.mkdir(parents=True, exist_ok=True)
    packed_dir = sol_out / "packed"
    seqs_dir = sol_out / "seqs"

    rows: list[dict[str, Any]] = []
    for bb_id, bmeta in sorted(bb_meta.items()):
        rows.append(
            evaluate_candidate(
                cand_id=f"{bb_id}_nat",
                bb_id=bb_id,
                seq_source="rfd4_native",
                struct_path=Path(bmeta["bb_cif"]),
                ref=ref,
                c3_out_dir=c3_dir,
            )
        )
        fa_entries = fht._parse_mpnn_fasta_scores(seqs_dir / f"{bb_id}.fa")
        score_by_id = {e["id"]: e for e in fa_entries if e["id"] > 0}
        for idx_p, ppdb in enumerate(sorted(packed_dir.glob(f"{bb_id}_packed_*.pdb")), start=1):
            sc_entry = score_by_id.get(idx_p, {})
            rows.append(
                evaluate_candidate(
                    cand_id=f"{bb_id}_sol{idx_p:02d}",
                    bb_id=bb_id,
                    seq_source="soluble_mpnn",
                    struct_path=ppdb,
                    ref=ref,
                    c3_out_dir=c3_dir,
                    mpnn_score=sc_entry.get("score"),
                    mpnn_conf=sc_entry.get("conf"),
                )
            )

    rows.sort(
        key=lambda r: (
            0 if r.get("prefilter_pass") else 1,
            int(r.get("clashes_new_env_22A") or 999),
            int(r.get("clashes_c3_new_inter_22A") or 999),
            0 if r.get("seq_source") == "soluble_mpnn" else 1,
            -float(r.get("new_helix_frac") or 0.0),
            -int(r.get("new_pack_contacts_5A") or 0),
            -float(r.get("mpnn_conf") or 0.0),
            str(r["cand_id"]),
        )
    )
    for rk, r in enumerate(rows, start=1):
        r["rank"] = rk

    summary_tsv = out_dir / "summary.tsv"
    _write_tsv(summary_tsv, rows, SUMMARY_TSV_FIELDS)

    # Stage top `top_k_apo` unique-backbone winners into Stage 1A Apo 1x (head + H3 elbow alone, NO stalk)
    passing = [r for r in rows if r.get("prefilter_pass")]
    clean_fallback = [
        r
        for r in rows
        if not r.get("prefilter_pass")
        and int(r.get("clashes_new_env_22A") or 0) == 0
        and int(r.get("n_cys") or 0) == 0
        and int(r.get("n_denovo_pro") or 0) == 0
        and int(r.get("n_sequons") or 0) == 0
    ]
    pool = passing if len(passing) >= int(top_k_apo) else (passing + clean_fallback)
    chosen: list[dict[str, Any]] = []
    seen_bbs: set[str] = set()
    seen_seqs: set[str] = set()
    for r in pool:
        if r["bb_id"] in seen_bbs or r["head_only_seq"] in seen_seqs:
            continue
        chosen.append(r)
        seen_bbs.add(str(r["bb_id"]))
        seen_seqs.add(str(r["head_only_seq"]))
        if len(chosen) >= int(top_k_apo):
            break

    s1_apo_dir = out_dir / "af3_ready" / "stage1a_apo_1x"
    s1_apo_dir.mkdir(parents=True, exist_ok=True)
    for old in s1_apo_dir.glob("*.json"):
        old.unlink()

    staged_files: list[str] = []
    for r in chosen:
        hseq = str(r["head_only_seq"])
        payload = mg3v2.build_v2_stage1_apo_monomer_af3_json(
            cand_id=f"{r['cand_id']}_headonly",
            sequence=hseq,
            gal3_msa_json=gal3_msa_json,
            seed=101,
        )
        jp = _write_json(s1_apo_dir / f"{r['cand_id']}_headonly_apo_1x_s101.json", payload, indent=0)
        staged_files.append(str(jp))

    stats = {
        "completed_utc": _utc_now(),
        "n_rfd4_bbs": len(cifs),
        "total_evaluated": len(rows),
        "n_prefilter_pass": len(passing),
        "n_unique_pass_bbs": len({r["bb_id"] for r in passing}),
        "n_staged_stage1a_apo": len(staged_files),
        "staged_cand_ids": [r["cand_id"] for r in chosen],
        "summary_tsv": str(summary_tsv),
    }
    _write_json(_done_flag(out_dir, "stage3_prefilter"), stats)
    return stats


def enqueue_stage1a_apo(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    priority: str = "high",
    gpu_waterfall: Sequence[str] = COLAB_WATERFALL,
    build_spec_fn: Callable[..., dict[str, Any]] = cpm.build_job_spec,
    enqueue_fn: Callable[..., Path] = cpm.enqueue_job,
) -> dict[str, Any]:
    """Enqueue staged top `8` `29_l1_1_sol01` H3 elbow Stage 1A Apo 1x JSONs (`priority="high"`, `L4/A100`)."""
    out_dir = Path(out_dir)
    q_dir = Path(queue_dir)
    s1_apo_dir = out_dir / "af3_ready" / "stage1a_apo_1x"
    jsons = sorted(s1_apo_dir.glob("*.json"))
    if not jsons:
        raise FileNotFoundError(f"No Stage 1A Apo 1x JSONs found in {s1_apo_dir}")

    jid = "mg3v2_29_s1_elbow_stage1a_apo_s01"
    shard_in = out_dir / "stage1a_apo_shards" / jid
    shard_out = out_dir / "stage1a_apo_af3_out_colab" / jid
    specs_dir = out_dir / "stage1a_apo_queue_specs"
    specs_dir.mkdir(parents=True, exist_ok=True)
    shard_in.mkdir(parents=True, exist_ok=True)
    for old in shard_in.glob("*.json"):
        old.unlink()
    for src in jsons:
        shutil.copy2(src, shard_in / src.name)

    prio_score = cpm.PRIORITY_TIER_SCORES[str(priority).strip().lower()]
    spec = build_spec_fn(
        job_id=jid,
        job_type="af3_validate",
        priority=int(prio_score),
        gpu_waterfall=list(gpu_waterfall),
        input_dir=shard_in,
        output_dir=shard_out,
        buckets=[256],
    )
    spec["human_label"] = "29_l1_1_sol01 S1 H3 Elbow (10-14 aa) Stage 1A Apo 1x (NO stalk)"
    spec["explicit_gpu_waterfall"] = True
    _write_json(specs_dir / f"{jid}.json", spec)
    pending_p = enqueue_fn(q_dir, spec, overwrite=True)
    res = {
        "enqueued_utc": _utc_now(),
        "job_id": jid,
        "n_inputs": spec["n_inputs"],
        "priority": spec["priority"],
        "priority_score": spec["priority_score"],
        "gpu_waterfall": spec["gpu_waterfall"],
        "pending_json": str(pending_p),
        "output_dir": str(shard_out),
    }
    _write_json(out_dir / "stage1a_apo_enqueue_manifest.json", res)
    return res


def pull_from_work_and_enqueue(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    priority: str = "high",
    work_host: str = "work",
    work_repo: str = "<DATA_ROOT>/protein-design",
) -> dict[str, Any]:
    """Pull `summary.tsv` and `af3_ready/` from `work` -> `<CONTROL_HOST>` and enqueue Stage 1A Apo 1x."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rel_out = out_dir.relative_to(REPO_ROOT)
    for src_sub, dst_sub in (
        ("summary.tsv", ""),
        (".done_stage3_prefilter", ""),
        ("af3_ready/", "af3_ready/"),
    ):
        subprocess.run(
            ["rsync", "-az", f"{work_host}:{work_repo}/{rel_out}/{src_sub}", f"{out_dir}/{dst_sub}"],
            check=True,
        )
    enq = enqueue_stage1a_apo(out_dir=out_dir, queue_dir=queue_dir, priority=priority)
    stats = json.loads((out_dir / ".done_stage3_prefilter").read_text(encoding="utf-8"))
    return {"stats": stats, "enqueue": enq}


def run_remote_on_work_and_enqueue(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    priority: str = "high",
    work_host: str = "work",
    work_repo: str = "<DATA_ROOT>/protein-design",
) -> dict[str, Any]:
    """Sync script to `work`, run Stage 0..3 + AF3 staging on `work`, pull & enqueue Stage 1A Apo."""
    out_dir = Path(out_dir).resolve()
    rel_out = out_dir.relative_to(REPO_ROOT)
    work_out = f"{work_repo}/{rel_out}"
    subprocess.run(
        [
            "rsync",
            "-a",
            str(_THIS_FILE),
            f"{work_host}:{work_repo}/glyco_binders/scripts/",
        ],
        check=True,
    )
    remote_cmd = (
        f"cd {work_repo} && <DATA_ROOT>/miniforge3/envs/afhall/bin/python "
        f"glyco_binders/scripts/run_mg3v2_29_fixed_head_s1.py --out-dir {work_out}"
    )
    subprocess.run(["ssh", work_host, remote_cmd], text=True, capture_output=True, check=True)
    return pull_from_work_and_enqueue(
        out_dir=out_dir, queue_dir=queue_dir, priority=priority, work_host=work_host, work_repo=work_repo
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="29_l1_1_sol01 Strategy 1 Fixed-Head RFD4 H3 Elbow Pipeline.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--holo-29-cif", type=Path, default=DEFAULT_29_HOLO_CIF)
    ap.add_argument("--w16b-ref-cif", type=Path, default=DEFAULT_W16B_REF_CIF)
    ap.add_argument("--gal3-msa-json", type=Path, default=DEFAULT_GAL3_MSA_JSON)
    ap.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    ap.add_argument("--n-designs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--n-mpnn-seqs", type=int, default=2)
    ap.add_argument("--top-k-apo", type=int, default=8)
    ap.add_argument("--priority", type=str, default="high")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--pull-and-enqueue", action="store_true")
    ap.add_argument("--enqueue-only", action="store_true")
    ap.add_argument("--remote-work", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.remote_work:
        print(
            json.dumps(
                run_remote_on_work_and_enqueue(
                    out_dir=args.out_dir, queue_dir=args.queue_dir, priority=args.priority
                ),
                indent=2,
            )
        )
        return 0

    if args.pull_and_enqueue:
        print(
            json.dumps(
                pull_from_work_and_enqueue(
                    out_dir=args.out_dir, queue_dir=args.queue_dir, priority=args.priority
                ),
                indent=2,
            )
        )
        return 0
    if args.enqueue_only:
        print(
            json.dumps(
                enqueue_stage1a_apo(out_dir=args.out_dir, queue_dir=args.queue_dir, priority=args.priority),
                indent=2,
            )
        )
        return 0
    if args.prepare_only:
        mf = prepare_rfd4_inputs(
            out_dir=args.out_dir,
            holo_29_cif=args.holo_29_cif,
            w16b_ref_cif=args.w16b_ref_cif,
            n_designs=args.n_designs,
            batch_size=args.batch_size,
        )
        print(json.dumps({"status": "PREPARED", "k118_to_g88_A": mf["k118_to_g88_A"]}, indent=2))
        return 0

    stats = run_work_pipeline(
        out_dir=args.out_dir,
        holo_29_cif=args.holo_29_cif,
        w16b_ref_cif=args.w16b_ref_cif,
        gal3_msa_json=args.gal3_msa_json,
        n_designs=args.n_designs,
        batch_size=args.batch_size,
        n_mpnn_seqs=args.n_mpnn_seqs,
        top_k_apo=args.top_k_apo,
        force=args.force,
    )
    print(json.dumps({"status": "MG3V2_29_FIXED_HEAD_S1_WORK_COMPLETE", **stats}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
