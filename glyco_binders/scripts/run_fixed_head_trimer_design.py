#!/usr/bin/env python3
"""Fixed-Head Trimer Connector Design (`104_H3_elbow` & `CP-104_S3S4`) via RFD4-Proteina + SolubleMPNN.

Keeps all 3 `104_m01` heads (`1..80`) and coaxial `CC-Tri` (`88..117`) 100% FIXED in their
exact `w16b_wt_16a_104_m01_h7_cctri` (`seed-101_sample-1`) `Sushi 4 + A3G3F`-bound 3D coordinates,
while inpaints rigid connectors on Chain B inside full steric context (`A`, `E..P`, `C`, `D`):
  - Track 1 (`104_H3_elbow`): Fold-integrated `10–24 aa` helical elbow bridging `A80 -> CC-Tri N88`
    (`s1_elbow_10_14` `N=16` + `s1_elbow_16_24` `N=16`, total `N=32` backbones).
  - Track 2 (`CP-104_S3S4`): Circular permutation `D29..A80 -> [3–5 aa turn] -> S1..G27 ->
    [4–8 aa beta-to-alpha cap] -> CC-Tri [88..117]` (`N=32` backbones).

Runs on `work` (`rfd4` + `mpnn` + `pymol` envs; ZERO `RFD3`):
  Stage 0: Author & validate AtomWorks annotated CIFs (`check_annotated_cif.py` + `get_dataset_from_cfg`).
  Stage 1: Run `RFD4-Proteina` (`rfd4-generate`) on `work` GPU (`N=32 + 32` backbones).
  Stage 2: Run `SolubleMPNN` (`0 Cys`, `0 de novo Pro`, `2` seqs/backbone, sidechain packed).
  Stage 3: 0-GPU Pre-Filter & C3-Symmetrized Complex Reconstruction -> `summary.tsv`.
  Stage 4: Render top 3 S1 + top 3 S2 C3 complexes to PyMOL `.pse` (for copy to `<CONTROL_HOST>`, NO Mac rsync)
           and stage ready-to-fire Colab AF3 JSONs (`Sushi 4 + A3G3F` + `Apo 3x`) in `af3_ready/`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_THIS_FILE = Path(__file__).resolve()
GLYCO_SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else GLYCO_SCRIPTS_DIR
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(HALL_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import predictor, structure  # noqa: E402
import run_mini_gal3_v2 as mg3v2  # noqa: E402
import run_wave12_track3_rfd4_ca2_fixed as rfd4f  # noqa: E402
import run_wave14b_trivalent_designs as w14b  # noqa: E402
import run_wave15_multivalent_s4lock as w15  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402
import score_optA_holo_a3g3f as opta_sc  # noqa: E402

RFD3_BANNED: bool = True
RFD4_VERSION: str = "v0.0.3"

DEFAULT_REF_CIF: Path = opta_sc.DEFAULT_HEAD_POSE_REF_CIF
DEFAULT_REF_AF3_JSON: Path = (
    REPO_ROOT
    / "glyco_binders"
    / "runs"
    / "wave16b_wt_n174_homotrimer"
    / "inputs_all"
    / "w16b_wt_16a_104_m01_h7_cctri_pos_n624_a3g3f_s101.json"
)
DEFAULT_OUT_DIR: Path = REPO_ROOT / "glyco_binders" / "runs" / "fixed_head_trimer_rfd4"
DEFAULT_PSE_DEST_DIR: Path = REPO_ROOT / "glyco_binders" / "results" / "fixed_head_rfd4_backbones_2026-12-01"

DEFAULT_MPNN_PY: Path = Path("<DATA_ROOT>/miniforge3/envs/mpnn/bin/python")
DEFAULT_MPNN_DIR: Path = Path("<DATA_ROOT>/pd/tools/LigandMPNN")
DEFAULT_SOL_CKPT: Path = Path("<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/solublempnn_v_48_020.pt")
DEFAULT_SC_CKPT: Path = Path("<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_sc_v_32_002_16.pt")
DEFAULT_PYMOL_PY: Path = Path("<DATA_ROOT>/miniforge3/envs/pymol/bin/python")

# Exact fixed sequences from `w16b_wt_16a_104_m01_h7_cctri` (`seed-101_sample-1`)
HEAD_104_M01_SEQ: str = "SVEELAEKVWKAAEAAKSNIALDFQRGNDVAFHFNPRFNENNRRVIVSNTKLDNNWGREERQTDFELGKKLFLELLKLLA"
HEAD_D29_A80_SEQ: str = HEAD_104_M01_SEQ[28:80]  # 52 aa; native Pro at 1-based idx 8 (FHFNP)
HEAD_S1_G27_SEQ: str = HEAD_104_M01_SEQ[0:27]  # 27 aa
CCTRI_SEQ: str = "GEIAAIKQEIAAIKKEIAAIKWEIAAIKQG"  # 30 aa (88..117 in w16b)
CCTRI_CORE_TAIL_SEQ: str = CCTRI_SEQ[1:]  # 29 aa EIAAIKQ... (allows G88 N-cap optimization)
SEQUON_RE = re.compile(r"N[^P][ST]")

RECIPES: dict[str, dict[str, Any]] = {
    "s1_elbow_10_14": {
        "recipe_id": "s1_elbow_10_14",
        "strategy": "strategy1_104_H3_elbow",
        "seg_min": 10,
        "seg_max": 14,
        "force_helix": True,
        "n_designs": 16,
        "batch_size": 4,
        "seed": 20261211,
    },
    "s1_elbow_16_24": {
        "recipe_id": "s1_elbow_16_24",
        "strategy": "strategy1_104_H3_elbow",
        "seg_min": 16,
        "seg_max": 24,
        "force_helix": True,
        "n_designs": 16,
        "batch_size": 4,
        "seed": 20261212,
    },
    "s2_cp_turn_cap": {
        "recipe_id": "s2_cp_turn_cap",
        "strategy": "strategy2_CP_104_S3S4",
        "turn_min": 3,
        "turn_max": 5,
        "cap_min": 4,
        "cap_max": 8,
        "force_helix": False,
        "n_designs": 32,
        "batch_size": 4,
        "seed": 20261221,
    },
}

SUMMARY_TSV_FIELDS: tuple[str, ...] = (
    "rank",
    "cand_id",
    "strategy",
    "recipe_id",
    "bb_id",
    "seq_source",
    "prefilter_pass",
    "subunit_len",
    "new_seg_seq",
    "new_seg_len",
    "turn_seq",
    "cap_seq",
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
    "clashes_b_target_22A",
    "clashes_c3_target_22A",
    "clashes_c3_inter_22A",
    "c3_junc_ca_ca_max_A",
    "c3_complex_cif",
    "sequence",
    "reject_reasons",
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
            w.writerow({k: r.get(k, "") for k in fieldnames})
    return path


def _done_flag(out_dir: Path, stage: str) -> Path:
    return Path(out_dir) / f".done_{stage}"


def _collect_chain_res(
    ch: structure.ChainAtoms,
    *,
    lo_1based: int | None = None,
    hi_1based: int | None = None,
    renumber_from: int = 1,
    offset_add: int | None = None,
) -> list[tuple[int, str, list[tuple[str, str, np.ndarray]]]]:
    """Collect clean residues `(resid, comp, atoms)` stripping OXT and altlocs."""
    raw = w16._collect_clean_chain_residues(ch, lo=lo_1based, hi=hi_1based, strip_oxt=True)
    out: list[tuple[int, str, list[tuple[str, str, np.ndarray]]]] = []
    for idx, (rnum, comp, atoms) in enumerate(raw):
        new_r = (rnum + int(offset_add)) if offset_add is not None else (int(renumber_from) + idx)
        out.append((new_r, comp, atoms))
    return out


def extract_w16b_fixed_reference(ref_cif: Path = DEFAULT_REF_CIF) -> dict[str, Any]:
    """Load intact `w16b` reference (`A` Sushi4+5, `E..P` A3G3F, `B/C/D` `104_m01 + CC-Tri`)."""
    cx = structure.load_structure(
        ref_cif, target_chain="A", binder_chain="B", glycan_chain_ids=w15.A3G3F_CHAIN_IDS
    )
    a_res = _collect_chain_res(cx.all_chains["A"], offset_add=548)  # 1..178 -> 549..726 (N599=N624)
    gly_chains = [
        (
            cid,
            str(cx.all_chains[cid].resnames[0]).strip().upper(),
            [
                (str(cx.all_chains[cid].elements[i]).strip().upper(), str(cx.all_chains[cid].atom_names[i]).strip(), np.asarray(cx.all_chains[cid].xyz[i], dtype=np.float64))
                for i in range(len(cx.all_chains[cid].xyz))
            ],
        )
        for cid in w15.A3G3F_CHAIN_IDS
        if cid in cx.all_chains
    ]
    chains_bcd: dict[str, dict[str, Any]] = {}
    for cid in ("B", "C", "D"):
        ch = cx.all_chains[cid]
        seq = "".join(w16.AA3_TO_1[str(rn).strip().upper()] for rn in ch.resnames)
        if seq[:80] != HEAD_104_M01_SEQ or seq[87:117] != CCTRI_SEQ:
            raise ValueError(f"Chain {cid} in {ref_cif} does not match expected 104_m01 + CC-Tri sequence")
        chains_bcd[cid] = {
            "full": _collect_chain_res(ch, lo_1based=1, hi_1based=117, renumber_from=1),
            "head_1_80": _collect_chain_res(ch, lo_1based=1, hi_1based=80, renumber_from=1),
            "head_29_80": _collect_chain_res(ch, lo_1based=29, hi_1based=80, renumber_from=1),
            "head_1_27": _collect_chain_res(ch, lo_1based=1, hi_1based=27, renumber_from=1),
            "cctri_88_117": _collect_chain_res(ch, lo_1based=88, hi_1based=117, renumber_from=1),
            "ca_all": ch.ca_coords(),
        }
    return {
        "ref_cif": str(ref_cif),
        "chain_a": a_res,
        "glycan_chains": gly_chains,
        "chains_bcd": chains_bcd,
    }


def _renumber_residues(
    res_list: Sequence[tuple[int, str, list[tuple[str, str, np.ndarray]]]],
    *,
    start: int = 1,
) -> list[tuple[int, str, list[tuple[str, str, np.ndarray]]]]:
    return [(int(start) + i, comp, atoms) for i, (_r, comp, atoms) in enumerate(res_list)]


def prepare_rfd4_inputs(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    ref_cif: Path = DEFAULT_REF_CIF,
    n_s1: int = 32,
    n_s2: int = 32,
    batch_size: int = 4,
    rfd4_gen: Path = w16.DEFAULT_RFD4_GEN,
    gpu_lock_path: Path | None = w16.DEFAULT_GPU_LOCK_PATH,
) -> dict[str, Any]:
    """Prepare raw mmCIFs, AtomWorks authoring scripts, YAML specs, and RFD4 commands."""
    out_dir = Path(out_dir)
    rfd4_in_dir = out_dir / "stage0_rfd4_inputs"
    rfd4_in_dir.mkdir(parents=True, exist_ok=True)
    ref = extract_w16b_fixed_reference(ref_cif)

    b_s1_res = _renumber_residues(
        list(ref["chains_bcd"]["B"]["head_1_80"]) + list(ref["chains_bcd"]["B"]["cctri_88_117"]),
        start=1,
    )
    b_s2_res = _renumber_residues(
        list(ref["chains_bcd"]["B"]["head_29_80"])
        + list(ref["chains_bcd"]["B"]["head_1_27"])
        + list(ref["chains_bcd"]["B"]["cctri_88_117"]),
        start=1,
    )

    # Split Strategy 1 total N=32 evenly across rotating elbow lengths (10-14 and 16-24)
    n_s1_short = max(1, int(n_s1) // 2)
    n_s1_long = max(1, int(n_s1) - n_s1_short)
    counts_by_rid = {
        "s1_elbow_10_14": n_s1_short,
        "s1_elbow_16_24": n_s1_long,
        "s2_cp_turn_cap": int(n_s2),
    }

    recipes_out: dict[str, dict[str, Any]] = {}
    for rid, rec in RECIPES.items():
        raw_cif = rfd4_in_dir / f"raw_{rid}.cif"
        ann_cif = rfd4_in_dir / f"ann_{rid}.cif"
        author_py = rfd4_in_dir / f"author_{rid}.py"
        spec_yaml = rfd4_in_dir / f"spec_{rid}.yaml"
        cmd_json = rfd4_in_dir / f"rfd4_cmd_{rid}.json"

        if rec["strategy"] == "strategy1_104_H3_elbow":
            b_chain_res = b_s1_res
            exp_segs = [
                {
                    "new_chain": False,
                    "anchor_chain": "B",
                    "anchor_resid": 80,  # A80 -> CC-Tri N88 (resid 81)
                    "insert_before": False,
                    "seg_min": int(rec["seg_min"]),
                    "seg_max": int(rec["seg_max"]),
                    "force_helix": bool(rec["force_helix"]),
                }
            ]
        else:
            b_chain_res = b_s2_res
            # Insert downstream cap (after G27 at resid 79) FIRST so upstream A80 (resid 52) stays unshifted!
            exp_segs = [
                {
                    "new_chain": False,
                    "anchor_chain": "B",
                    "anchor_resid": 79,  # G27 -> CC-Tri N88 (resid 80)
                    "insert_before": False,
                    "seg_min": int(rec["cap_min"]),
                    "seg_max": int(rec["cap_max"]),
                    "force_helix": False,
                },
                {
                    "new_chain": False,
                    "anchor_chain": "B",
                    "anchor_resid": 52,  # A80 -> S1 (resid 53)
                    "insert_before": False,
                    "seg_min": int(rec["turn_min"]),
                    "seg_max": int(rec["turn_max"]),
                    "force_helix": False,
                },
            ]

        raw_meta = w16._write_raw_wave16_cif(
            raw_cif,
            protein_chains=[
                ("A", ref["chain_a"]),
                ("B", b_chain_res),
                ("C", ref["chains_bcd"]["C"]["full"]),
                ("D", ref["chains_bcd"]["D"]["full"]),
            ],
            ligand_chains=ref["glycan_chains"],
            include_a3g3f_struct_conn=True,
            glycan_anchor_chain="A",
            glycan_anchor_resid=599,
        )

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
        spec_yaml.write_text(f"{rid}:\n  input: {ann_cif}\n  input_as_annotated_cif: true\n", encoding="utf-8")

        n_des = counts_by_rid[rid]
        eff_bs = max(1, min(int(batch_size), n_des))
        rfd4_out = out_dir / "stage1_rfd4_out" / rid
        rfd4_cmd = w16.build_wave16_rfd4_generate_cmd(
            spec_yaml=spec_yaml,
            out_dir=rfd4_out,
            run_name=rid,
            n_designs=n_des,
            batch_size=eff_bs,
            seed=int(rec["seed"]),
            rfd4_gen=rfd4_gen,
            gpu_lock_path=gpu_lock_path,
        )
        if any("rfd3" in str(tok).lower() for tok in rfd4_cmd):
            raise RuntimeError(f"RFD3 is permanently banned: {rfd4_cmd}")

        _write_json(
            cmd_json,
            {
                "recipe_id": rid,
                "strategy": rec["strategy"],
                "generator": "RFD4-Proteina",
                "rfd4_version": RFD4_VERSION,
                "rfd3_banned": True,
                "n_designs": n_des,
                "batch_size": eff_bs,
                "seed": int(rec["seed"]),
                "cmd": rfd4_cmd,
                "env": rfd4f.build_rfd4_runtime_env(),
            },
        )
        recipes_out[rid] = {
            **rec,
            "n_designs": n_des,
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

    manifest = {
        "pipeline": "fixed_head_trimer_rfd4",
        "generated_utc": _utc_now(),
        "rfd3_banned": RFD3_BANNED,
        "rfd4_version": RFD4_VERSION,
        "ref_cif": str(ref_cif),
        "recipes": recipes_out,
    }
    _write_json(out_dir / "manifest.json", manifest)
    return manifest


def parse_generated_chain_b_segments(seq: str, *, strategy: str) -> dict[str, Any]:
    """Identify fixed motif & newly inpainted segment 0-based slices in Chain B sequence."""
    s = str(seq).strip().upper()
    if strategy == "strategy1_104_H3_elbow":
        if not s.startswith(HEAD_104_M01_SEQ):
            raise ValueError(f"Strategy 1 sequence does not start with fixed 104_m01[1..80]")
        cc_idx = s.find(CCTRI_CORE_TAIL_SEQ, len(HEAD_104_M01_SEQ))
        if cc_idx < 0:
            raise ValueError("Strategy 1 sequence missing fixed CC-Tri tail")
        cc_start = cc_idx - 1  # include N-cap residue (pos 88)
        if cc_start + len(CCTRI_SEQ) != len(s):
            raise ValueError("Strategy 1 sequence has unexpected trailing residues after CC-Tri")
        elbow_start = len(HEAD_104_M01_SEQ)
        elbow_end = cc_start
        if elbow_end <= elbow_start:
            raise ValueError("Empty Strategy 1 elbow")
        return {
            "strategy": strategy,
            "head_spans_0based": [(0, 80)],
            "cc_span_0based": (cc_start, len(s)),
            "new_spans_0based": [(elbow_start, elbow_end)],
            "fixed_indices_0based": list(range(0, 80)) + list(range(cc_start + 1, len(s))),
            "native_pro_positions_1based": [36],
            "new_seg_seq": s[elbow_start:elbow_end],
            "turn_seq": "",
            "cap_seq": "",
        }

    if strategy == "strategy2_CP_104_S3S4":
        if not s.startswith(HEAD_D29_A80_SEQ):
            raise ValueError("Strategy 2 sequence does not start with fixed D29..A80")
        s1_start = s.find(HEAD_S1_G27_SEQ, len(HEAD_D29_A80_SEQ))
        if s1_start < 0:
            raise ValueError("Strategy 2 sequence missing fixed S1..G27")
        s1_end = s1_start + len(HEAD_S1_G27_SEQ)
        cc_idx = s.find(CCTRI_CORE_TAIL_SEQ, s1_end)
        if cc_idx < 0:
            raise ValueError("Strategy 2 sequence missing fixed CC-Tri tail")
        cc_start = cc_idx - 1
        if cc_start + len(CCTRI_SEQ) != len(s):
            raise ValueError("Strategy 2 sequence has unexpected trailing residues after CC-Tri")
        turn_start, turn_end = len(HEAD_D29_A80_SEQ), s1_start
        cap_start, cap_end = s1_end, cc_start
        if turn_end <= turn_start or cap_end <= cap_start:
            raise ValueError("Empty Strategy 2 turn or cap")
        return {
            "strategy": strategy,
            "head_spans_0based": [(0, 52), (s1_start, s1_end)],
            "cc_span_0based": (cc_start, len(s)),
            "new_spans_0based": [(turn_start, turn_end), (cap_start, cap_end)],
            "fixed_indices_0based": (
                list(range(0, 52))
                + list(range(s1_start, s1_end))
                + list(range(cc_start + 1, len(s)))
            ),
            "native_pro_positions_1based": [8],  # P36 of 104_m01 -> index 7 (1-based 8) in D29..A80
            "new_seg_seq": f"{s[turn_start:turn_end]}+{s[cap_start:cap_end]}",
            "turn_seq": s[turn_start:turn_end],
            "cap_seq": s[cap_start:cap_end],
        }
    raise ValueError(f"Unknown strategy {strategy!r}")


def _check_seq_hygiene(seq: str, *, native_pro_positions_1based: Sequence[int]) -> dict[str, int]:
    s = str(seq).strip().upper()
    n_cys = s.count("C")
    n_seq = len(SEQUON_RE.findall(s))
    nat_set = {int(p) for p in native_pro_positions_1based}
    de_novo_pro = [i + 1 for i, aa in enumerate(s) if aa == "P" and (i + 1) not in nat_set]
    return {
        "n_cys": n_cys,
        "n_denovo_pro": len(de_novo_pro),
        "n_sequons": n_seq,
    }


def _extract_chain_residues_list(ch: structure.ChainAtoms) -> list[tuple[int, str, list[tuple[str, str, np.ndarray]]]]:
    return w16._collect_clean_chain_residues(ch, strip_oxt=True)


def _transform_residue_list(
    res_list: Sequence[tuple[int, str, list[tuple[str, str, np.ndarray]]]],
    rot: np.ndarray,
    mc: np.ndarray,
    tc: np.ndarray,
) -> list[tuple[int, str, list[tuple[str, str, np.ndarray]]]]:
    out: list[tuple[int, str, list[tuple[str, str, np.ndarray]]]] = []
    for rnum, comp, atoms in res_list:
        tr_atoms = [(el, an, (np.asarray(xyz, dtype=np.float64) - mc) @ rot + tc) for el, an, xyz in atoms]
        out.append((rnum, comp, tr_atoms))
    return out


def build_c3_symmetrized_complex(
    *,
    design_struct_path: Path,
    ref: Mapping[str, Any],
    seg_info: Mapping[str, Any],
    out_cif: Path,
) -> dict[str, Any]:
    """Reconstruct full C3 complex (`A`, `E..P`, `B_packed`, `C_sym`, `D_sym`) with fixed `w16b` heads/CC-Tri."""
    cx = structure.load_structure(
        design_struct_path, target_chain="A", binder_chain="B", glycan_chain_ids=w15.A3G3F_CHAIN_IDS
    )
    b_ch = cx.all_chains["B"]
    b_res = _renumber_residues(_extract_chain_residues_list(b_ch), start=1)
    b_cas = b_ch.ca_coords()

    strategy = str(seg_info["strategy"])
    cc_s, cc_e = seg_info["cc_span_0based"]
    # Align flanking junction anchors of B onto C and D exact w16b coordinates
    if strategy == "strategy1_104_H3_elbow":
        b_anchor_idx = list(range(70, 80)) + list(range(cc_s, min(cc_e, cc_s + 10)))
        ref_anchor_idx = list(range(70, 80)) + list(range(87, 97))
    else:
        s1_s, s1_e = seg_info["head_spans_0based"][1]
        b_anchor_idx = (
            list(range(s1_s, s1_s + 10))
            + list(range(s1_e - 10, s1_e))
            + list(range(42, 52))
            + list(range(cc_s, min(cc_e, cc_s + 10)))
        )
        ref_anchor_idx = (
            list(range(0, 10))
            + list(range(17, 27))
            + list(range(70, 80))
            + list(range(87, 97))
        )

    b_anc_xyz = b_cas[b_anchor_idx]

    sym_chains: dict[str, list[tuple[int, str, list[tuple[str, str, np.ndarray]]]]] = {}
    junc_dists: list[float] = []

    for cid in ("B", "C", "D"):
        r_data = ref["chains_bcd"][cid]
        if cid == "B":
            b_on_c = b_res
        else:
            ref_anc_xyz = r_data["ca_all"][ref_anchor_idx]
            rot, mc, tc = structure.kabsch_align(b_anc_xyz, ref_anc_xyz)
            b_on_c = _transform_residue_list(b_res, rot, mc, tc)

        if strategy == "strategy1_104_H3_elbow":
            e0, e1 = seg_info["new_spans_0based"][0]
            # Keep fixed w16b head (1..80) + CC-Tri[89..117] exact coords/rotamers; graft new elbow + N-cap
            assembled = (
                list(r_data["head_1_80"])
                + list(b_on_c[e0 : cc_s + 1])
                + list(r_data["cctri_88_117"][1:])
            )
            j_pairs = [(79, 80), (e1, e1 + 1)]
        else:
            t0, t1 = seg_info["new_spans_0based"][0]
            c0, c1 = seg_info["new_spans_0based"][1]
            assembled = (
                list(r_data["head_29_80"])
                + list(b_on_c[t0:t1])
                + list(r_data["head_1_27"])
                + list(b_on_c[c0 : cc_s + 1])
                + list(r_data["cctri_88_117"][1:])
            )
            j_pairs = [(t0 - 1, t0), (t1 - 1, t1), (c0 - 1, c0), (c1, c1 + 1)]

        assembled = _renumber_residues(assembled, start=1)
        sym_chains[cid] = assembled
        for i1, i2 in j_pairs:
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

    # Clash checks on reconstructed C3 complex (< 2.2 A heavy atoms)
    cx_c3 = structure.load_structure(
        out_cif, target_chain="A", binder_chain="B", glycan_chain_ids=w15.A3G3F_CHAIN_IDS
    )
    target_xyz = np.vstack(
        [cx_c3.all_chains["A"].xyz] + [cx_c3.all_chains[g].xyz for g in w15.A3G3F_CHAIN_IDS if g in cx_c3.all_chains]
    )
    clashes_b_target = int(
        np.sum(np.linalg.norm(cx_c3.all_chains["B"].xyz[:, None, :] - target_xyz[None, :, :], axis=-1) < 2.2)
    )
    clashes_c3_target = 0
    for cid in ("B", "C", "D"):
        d = np.linalg.norm(cx_c3.all_chains[cid].xyz[:, None, :] - target_xyz[None, :, :], axis=-1)
        clashes_c3_target += int(np.sum(d < 2.2))

    clashes_c3_inter = 0
    for c1, c2 in (("B", "C"), ("C", "D"), ("B", "D")):
        d = np.linalg.norm(cx_c3.all_chains[c1].xyz[:, None, :] - cx_c3.all_chains[c2].xyz[None, :, :], axis=-1)
        clashes_c3_inter += int(np.sum(d < 2.2))

    return {
        "c3_complex_cif": str(out_cif),
        "clashes_b_target_22A": clashes_b_target,
        "clashes_c3_target_22A": clashes_c3_target,
        "clashes_c3_inter_22A": clashes_c3_inter,
        "c3_junc_ca_ca_max_A": round(max(junc_dists), 3) if junc_dists else 0.0,
    }


def evaluate_candidate(
    *,
    cand_id: str,
    bb_id: str,
    recipe_id: str,
    strategy: str,
    seq_source: str,
    struct_path: Path,
    ref: Mapping[str, Any],
    c3_out_dir: Path,
    mpnn_score: float | None = None,
    mpnn_conf: float | None = None,
) -> dict[str, Any]:
    """Run full 0-GPU pre-filter and C3-symmetrization on a candidate."""
    cx = structure.load_structure(
        struct_path, target_chain="A", binder_chain="B", glycan_chain_ids=w15.A3G3F_CHAIN_IDS
    )
    b_ch = cx.all_chains["B"]
    seq = "".join(w16.AA3_TO_1.get(str(rn).strip().upper(), "X") for rn in b_ch.resnames)
    if "X" in seq:
        raise ValueError(f"{cand_id}: non-standard residue in Chain B")

    seg_info = parse_generated_chain_b_segments(seq, strategy=strategy)
    hyg = _check_seq_hygiene(seq, native_pro_positions_1based=seg_info["native_pro_positions_1based"])

    # Peptide bond geometry (CA-CA) across Chain B & junctions
    cas = b_ch.ca_coords()
    ca_dists = [float(np.linalg.norm(cas[i + 1] - cas[i])) for i in range(len(cas) - 1)]
    junc_indices: list[int] = []
    for s_lo, s_hi in seg_info["new_spans_0based"]:
        if s_lo - 1 >= 0:
            junc_indices.append(s_lo - 1)
        if s_hi < len(cas):
            junc_indices.append(s_hi - 1)
    junc_dists = [ca_dists[i] for i in junc_indices if 0 <= i < len(ca_dists)]

    # Secondary structure & packing of newly designed segment(s)
    ss = mg3v2._assign_residue_ss(b_ch)
    new_idx = [i for lo, hi in seg_info["new_spans_0based"] for i in range(lo, hi)]
    fixed_idx = [i for i in range(b_ch.n_res) if i not in set(new_idx)]
    new_helix_frac = float(sum(1 for i in new_idx if ss[i] == "H")) / float(max(1, len(new_idx)))
    new_ss_frac = float(sum(1 for i in new_idx if ss[i] in ("H", "E"))) / float(max(1, len(new_idx)))

    new_xyz = b_ch.xyz[np.isin(b_ch.atom_res, new_idx)]
    fix_xyz = b_ch.xyz[np.isin(b_ch.atom_res, fixed_idx)]
    d_pack = np.linalg.norm(new_xyz[:, None, :] - fix_xyz[None, :, :], axis=-1)
    # Count residue-level heavy atom pairs < 5.0 A (excluding immediate covalent neighbors)
    new_res_atoms = [b_ch.xyz[b_ch.atom_res == i] for i in new_idx]
    fix_res_atoms = [b_ch.xyz[b_ch.atom_res == i] for i in fixed_idx if all(abs(i - j) > 1 for j in new_idx)]
    n_pack_contacts = 0
    for ra in new_res_atoms:
        for fa in fix_res_atoms:
            if len(ra) > 0 and len(fa) > 0 and float(np.linalg.norm(ra[:, None, :] - fa[None, :, :], axis=-1).min()) <= 5.0:
                n_pack_contacts += 1

    c3_cif = c3_out_dir / f"{cand_id}_c3.cif"
    c3_ev = build_c3_symmetrized_complex(
        design_struct_path=struct_path, ref=ref, seg_info=seg_info, out_cif=c3_cif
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
    if c3_ev["clashes_b_target_22A"] > 0:
        reasons.append(f"clash_b_target={c3_ev['clashes_b_target_22A']}")
    if c3_ev["clashes_c3_target_22A"] > 0:
        reasons.append(f"clash_c3_target={c3_ev['clashes_c3_target_22A']}")
    if c3_ev["clashes_c3_inter_22A"] > 0:
        reasons.append(f"clash_c3_inter={c3_ev['clashes_c3_inter_22A']}")
    if strategy == "strategy1_104_H3_elbow" and new_helix_frac < 0.50:
        reasons.append(f"low_h3_helix={new_helix_frac:.2f}")
    if n_pack_contacts < 4:
        reasons.append(f"low_pack_contacts={n_pack_contacts}")

    prefilter_pass = len(reasons) == 0
    return {
        "cand_id": cand_id,
        "strategy": strategy,
        "recipe_id": recipe_id,
        "bb_id": bb_id,
        "seq_source": seq_source,
        "prefilter_pass": prefilter_pass,
        "subunit_len": len(seq),
        "new_seg_seq": seg_info["new_seg_seq"],
        "new_seg_len": len(new_idx),
        "turn_seq": seg_info["turn_seq"],
        "cap_seq": seg_info["cap_seq"],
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
        "clashes_b_target_22A": c3_ev["clashes_b_target_22A"],
        "clashes_c3_target_22A": c3_ev["clashes_c3_target_22A"],
        "clashes_c3_inter_22A": c3_ev["clashes_c3_inter_22A"],
        "c3_junc_ca_ca_max_A": c3_ev["c3_junc_ca_ca_max_A"],
        "c3_complex_cif": c3_ev["c3_complex_cif"],
        "sequence": seq,
        "reject_reasons": "; ".join(reasons),
        "new_spans_0based": seg_info["new_spans_0based"],
        "cc_span_0based": seg_info["cc_span_0based"],
        "head_spans_0based": seg_info["head_spans_0based"],
    }


def _parse_mpnn_fasta_scores(fasta_path: Path) -> list[dict[str, Any]]:
    """Parse LigandMPNN/SolubleMPNN output `.fa` for designed sequence scores & overall confidence."""
    if not fasta_path.exists():
        return []
    entries: list[dict[str, Any]] = []
    cur_hdr: str | None = None
    for ln in fasta_path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith(">"):
            cur_hdr = s[1:]
        elif cur_hdr is not None:
            m_id = re.search(r"\bid=(\d+)", cur_hdr)
            m_conf = re.search(r"overall_confidence=([0-9.]+)", cur_hdr)
            m_sc = re.search(r"ligand_confidence=([0-9.]+)", cur_hdr)
            # Extract Designed Chain B (multi-chain FASTA split on [:/])
            parts = re.split(r"[:/]", s)
            entries.append(
                {
                    "id": int(m_id.group(1)) if m_id else len(entries),
                    "seq": parts[-1].strip().upper(),
                    "conf": float(m_conf.group(1)) if m_conf else None,
                    "score": float(m_sc.group(1)) if m_sc else (float(m_conf.group(1)) if m_conf else None),
                }
            )
            cur_hdr = None
    return entries


def run_stage0_and_validate(
    manifest: Mapping[str, Any],
    *,
    out_dir: Path,
    force: bool = False,
) -> dict[str, Any]:
    done = _done_flag(out_dir, "stage0_validate")
    if done.exists() and not force:
        return json.loads(done.read_text(encoding="utf-8"))
    reports = w16.author_and_validate_wave16_rfd4_cifs(manifest["recipes"], verify_dataloader=True)
    payload = {"stage": "stage0_validate", "completed_utc": _utc_now(), "reports": reports}
    _write_json(done, payload)
    return payload


def run_stage1_rfd4(
    manifest: Mapping[str, Any],
    *,
    out_dir: Path,
    force: bool = False,
) -> dict[str, Any]:
    done = _done_flag(out_dir, "stage1_rfd4")
    if done.exists() and not force:
        return json.loads(done.read_text(encoding="utf-8"))
    env = {**dict(rfd4f.build_rfd4_runtime_env()), "HF_ENDPOINT": "https://hf-mirror.com"}
    import os
    full_env = {**os.environ, **env}
    full_env.pop("CUDA_VISIBLE_DEVICES", None)

    counts: dict[str, int] = {}
    for rid, rec in manifest["recipes"].items():
        r_out = Path(rec["rfd4_out_dir"])
        r_done = r_out / ".done_rfd4"
        if not r_done.exists() or force:
            if r_out.exists() and force:
                shutil.rmtree(r_out)
            r_out.mkdir(parents=True, exist_ok=True)
            proc = subprocess.run(rec["rfd4_cmd"], env=full_env, text=True, capture_output=True)
            if proc.returncode != 0:
                raise RuntimeError(f"RFD4 failed for {rid}:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
            _write_json(r_done, {"recipe_id": rid, "completed_utc": _utc_now()})
        cifs = sorted((r_out / "inference_samples").glob("*/*_generated.cif"))
        counts[rid] = len(cifs)
        if len(cifs) == 0:
            raise RuntimeError(f"RFD4 produced 0 CIFs for {rid} under {r_out}")

    payload = {"stage": "stage1_rfd4", "completed_utc": _utc_now(), "counts": counts}
    _write_json(done, payload)
    return payload


def run_stage2_soluble_mpnn(
    manifest: Mapping[str, Any],
    *,
    out_dir: Path,
    n_mpnn_seqs: int = 2,
    mpnn_py: Path = DEFAULT_MPNN_PY,
    mpnn_dir: Path = DEFAULT_MPNN_DIR,
    sol_ckpt: Path = DEFAULT_SOL_CKPT,
    sc_ckpt: Path = DEFAULT_SC_CKPT,
    seed: int = 20261201,
    force: bool = False,
) -> dict[str, Any]:
    s2_dir = out_dir / "stage2_solublempnn"
    done = _done_flag(out_dir, "stage2_mpnn")
    if done.exists() and not force:
        return json.loads(done.read_text(encoding="utf-8"))

    pdb_dir = s2_dir / "mpnn_pdbs"
    sol_out = s2_dir / "solublempnn_out"
    pdb_dir.mkdir(parents=True, exist_ok=True)
    sol_out.mkdir(parents=True, exist_ok=True)

    pdb_multi: dict[str, str] = {}
    fixed_multi: dict[str, str] = {}
    bb_meta: dict[str, dict[str, Any]] = {}

    for rid, rec in manifest["recipes"].items():
        cifs = sorted((Path(rec["rfd4_out_dir"]) / "inference_samples").glob("*/*_generated.cif"))
        for idx_c, bb_cif in enumerate(cifs, start=1):
            bb_id = f"{rid}_bb{idx_c:02d}"
            bb_pdb = pdb_dir / f"{bb_id}.pdb"
            w15.convert_rfd4_cif_to_mpnn_pdb(bb_cif, bb_pdb, design_chain="B", target_chain="A")
            cx = structure.load_structure(bb_cif, target_chain="A", binder_chain="B", glycan_chain_ids=w15.A3G3F_CHAIN_IDS)
            b_seq = "".join(w16.AA3_TO_1[str(rn).strip().upper()] for rn in cx.all_chains["B"].resnames)
            seg_info = parse_generated_chain_b_segments(b_seq, strategy=rec["strategy"])
            fixed_str = " ".join(f"B{i + 1}" for i in seg_info["fixed_indices_0based"])
            pdb_multi[str(bb_pdb)] = ""
            fixed_multi[str(bb_pdb)] = fixed_str
            bb_meta[bb_id] = {
                "bb_id": bb_id,
                "recipe_id": rid,
                "strategy": rec["strategy"],
                "bb_cif": str(bb_cif),
                "bb_pdb": str(bb_pdb),
            }

    pdb_multi_json = s2_dir / "sol_pdb_multi.json"
    fixed_multi_json = s2_dir / "sol_fixed_multi.json"
    _write_json(pdb_multi_json, pdb_multi)
    _write_json(fixed_multi_json, fixed_multi)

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
        str(pdb_multi_json),
        "--fixed_residues_multi",
        str(fixed_multi_json),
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
        str(int(seed)),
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

    payload = {
        "stage": "stage2_mpnn",
        "completed_utc": _utc_now(),
        "n_backbones": len(bb_meta),
        "sol_out_dir": str(sol_out),
        "bb_meta": bb_meta,
    }
    _write_json(done, payload)
    return payload


def run_stage3_prefilter(
    manifest: Mapping[str, Any],
    s2_meta: Mapping[str, Any],
    *,
    out_dir: Path,
    ref_cif: Path = DEFAULT_REF_CIF,
) -> dict[str, Any]:
    ref = extract_w16b_fixed_reference(ref_cif)
    c3_dir = out_dir / "c3_complexes"
    c3_dir.mkdir(parents=True, exist_ok=True)
    sol_out = Path(s2_meta["sol_out_dir"])
    packed_dir = sol_out / "packed"
    seqs_dir = sol_out / "seqs"

    rows: list[dict[str, Any]] = []
    for bb_id, bmeta in sorted(s2_meta["bb_meta"].items()):
        rid = bmeta["recipe_id"]
        strat = bmeta["strategy"]
        # 1. RFD4 native co-design (W11-49)
        try:
            r_nat = evaluate_candidate(
                cand_id=f"{bb_id}_nat",
                bb_id=bb_id,
                recipe_id=rid,
                strategy=strat,
                seq_source="rfd4_native",
                struct_path=Path(bmeta["bb_cif"]),
                ref=ref,
                c3_out_dir=c3_dir,
            )
            rows.append(r_nat)
        except Exception as exc:
            rows.append(
                {
                    "cand_id": f"{bb_id}_nat",
                    "strategy": strat,
                    "recipe_id": rid,
                    "bb_id": bb_id,
                    "seq_source": "rfd4_native",
                    "prefilter_pass": False,
                    "reject_reasons": f"eval_error:{exc}",
                }
            )

        # 2. SolubleMPNN packed designs
        fa_entries = _parse_mpnn_fasta_scores(seqs_dir / f"{bb_id}.fa")
        score_by_id = {e["id"]: e for e in fa_entries if e["id"] > 0}
        packed_pdbs = sorted(packed_dir.glob(f"{bb_id}_packed_*.pdb"))
        for idx_p, ppdb in enumerate(packed_pdbs, start=1):
            sc_entry = score_by_id.get(idx_p, {})
            try:
                r_sol = evaluate_candidate(
                    cand_id=f"{bb_id}_sol{idx_p:02d}",
                    bb_id=bb_id,
                    recipe_id=rid,
                    strategy=strat,
                    seq_source="soluble_mpnn",
                    struct_path=ppdb,
                    ref=ref,
                    c3_out_dir=c3_dir,
                    mpnn_score=sc_entry.get("score"),
                    mpnn_conf=sc_entry.get("conf"),
                )
                rows.append(r_sol)
            except Exception as exc:
                rows.append(
                    {
                        "cand_id": f"{bb_id}_sol{idx_p:02d}",
                        "strategy": strat,
                        "recipe_id": rid,
                        "bb_id": bb_id,
                        "seq_source": "soluble_mpnn",
                        "prefilter_pass": False,
                        "reject_reasons": f"eval_error:{exc}",
                    }
                )

    # Deduplicate by sequence per strategy (keep best-ranked instance), rank cleanly
    rows.sort(
        key=lambda r: (
            0 if r.get("prefilter_pass") else 1,
            0 if r.get("seq_source") == "soluble_mpnn" else 1,
            -float(r.get("mpnn_conf") or 0.0),
            -float(r.get("new_helix_frac") or 0.0),
            -float(r.get("new_ss_frac") or 0.0),
            -int(r.get("new_pack_contacts_5A") or 0),
            str(r["cand_id"]),
        )
    )
    for rk, r in enumerate(rows, start=1):
        r["rank"] = rk

    summary_tsv = out_dir / "summary.tsv"
    _write_tsv(summary_tsv, rows, SUMMARY_TSV_FIELDS)

    s1_rows = [r for r in rows if r["strategy"] == "strategy1_104_H3_elbow"]
    s2_rows = [r for r in rows if r["strategy"] == "strategy2_CP_104_S3S4"]
    s1_pass = [r for r in s1_rows if r.get("prefilter_pass")]
    s2_pass = [r for r in s2_rows if r.get("prefilter_pass")]

    stats = {
        "stage": "stage3_prefilter",
        "completed_utc": _utc_now(),
        "summary_tsv": str(summary_tsv),
        "total_evaluated": len(rows),
        "s1_total": len(s1_rows),
        "s1_pass": len(s1_pass),
        "s1_unique_pass_seqs": len({r["sequence"] for r in s1_pass}),
        "s2_total": len(s2_rows),
        "s2_pass": len(s2_pass),
        "s2_unique_pass_seqs": len({r["sequence"] for r in s2_pass}),
    }
    _write_json(_done_flag(out_dir, "stage3_prefilter"), stats)
    _write_json(out_dir / "prefilter_details.json", {"stats": stats, "rows": rows})
    return {"stats": stats, "rows": rows}


def _select_top_diverse(rows: Sequence[Mapping[str, Any]], *, strategy: str, k: int) -> list[dict[str, Any]]:
    """Select top `k` passing (fallback to best overall) designs, 1 per unique backbone/sequence."""
    cand_pool = [dict(r) for r in rows if r["strategy"] == strategy and r.get("c3_complex_cif")]
    passing = [r for r in cand_pool if r.get("prefilter_pass")]
    ordered = passing if len(passing) >= k else (passing + [r for r in cand_pool if not r.get("prefilter_pass")])

    chosen: list[dict[str, Any]] = []
    seen_seqs: set[str] = set()
    seen_bbs: set[str] = set()
    for r in ordered:
        seq = str(r.get("sequence") or "")
        bb = str(r.get("bb_id") or "")
        if not seq or seq in seen_seqs or bb in seen_bbs:
            continue
        chosen.append(r)
        seen_seqs.add(seq)
        seen_bbs.add(bb)
        if len(chosen) >= k:
            return chosen
    for r in ordered:
        seq = str(r.get("sequence") or "")
        if not seq or seq in seen_seqs:
            continue
        chosen.append(r)
        seen_seqs.add(seq)
        if len(chosen) >= k:
            break
    return chosen


def render_top_pse_sessions(
    rows: Sequence[Mapping[str, Any]],
    *,
    out_dir: Path,
    pse_dest_dir: Path = DEFAULT_PSE_DEST_DIR,
    pymol_py: Path = DEFAULT_PYMOL_PY,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Render top `top_k` Strategy 1 and top `top_k` Strategy 2 C3 complexes to PyMOL `.pse` on `work`."""
    top_s1 = _select_top_diverse(rows, strategy="strategy1_104_H3_elbow", k=top_k)
    top_s2 = _select_top_diverse(rows, strategy="strategy2_CP_104_S3S4", k=top_k)
    pse_work_dir = out_dir / "pse_rendered"
    pse_work_dir.mkdir(parents=True, exist_ok=True)
    pse_dest_dir.mkdir(parents=True, exist_ok=True)

    render_specs: list[dict[str, Any]] = []
    for idx, r in enumerate(top_s1, start=1):
        new_spans = [(a + 1, b) for a, b in r["new_spans_0based"]]
        cc_s, cc_e = r["cc_span_0based"]
        fname = f"S1_{r['cand_id']}.pse"
        render_specs.append(
            {
                "name": f"S1_{r['cand_id']}",
                "strategy": r["strategy"],
                "cand_id": r["cand_id"],
                "cif_path": r["c3_complex_cif"],
                "pse_work": str(pse_work_dir / fname),
                "pse_dest": str(pse_dest_dir / fname),
                "head_ranges_1based": [(a + 1, b) for a, b in r["head_spans_0based"]],
                "new_ranges_1based": new_spans,
                "cc_range_1based": (cc_s + 1, cc_e),
            }
        )
    for idx, r in enumerate(top_s2, start=1):
        new_spans = [(a + 1, b) for a, b in r["new_spans_0based"]]
        cc_s, cc_e = r["cc_span_0based"]
        fname = f"S2_CP_{r['cand_id']}.pse"
        render_specs.append(
            {
                "name": f"S2_CP_{r['cand_id']}",
                "strategy": r["strategy"],
                "cand_id": r["cand_id"],
                "cif_path": r["c3_complex_cif"],
                "pse_work": str(pse_work_dir / fname),
                "pse_dest": str(pse_dest_dir / fname),
                "head_ranges_1based": [(a + 1, b) for a, b in r["head_spans_0based"]],
                "new_ranges_1based": new_spans,
                "cc_range_1based": (cc_s + 1, cc_e),
            }
        )

    spec_path = pse_work_dir / "render_specs.json"
    _write_json(spec_path, render_specs)

    pymol_code = """
import json, pathlib, sys
import pymol
pymol.finish_launching(['pymol', '-cq'])
from pymol import cmd

specs = json.loads(pathlib.Path(sys.argv[1]).read_text())
for sp in specs:
    cmd.reinitialize()
    cmd.bg_color("white")
    cmd.load(sp["cif_path"], "complex")
    cmd.hide("everything", "all")

    # Target Sushi 4+5 (Chain A)
    cmd.show("cartoon", "chain A")
    cmd.color("gray75", "chain A")
    cmd.set("cartoon_transparency", 0.25, "chain A")

    # A3G3F glycan (Chains E..P)
    cmd.show("sticks", "chain E+F+G+H+I+J+K+L+M+N+O+P")
    cmd.color("paleyellow", "chain E+F+G+H+I+J+K+L+M")
    cmd.color("brightorange", "chain N+O+P")
    cmd.color("red", "chain G")

    # Fixed 104_m01 heads
    head_sel_parts = [f"resi {lo}-{hi}" for lo, hi in sp["head_ranges_1based"]]
    head_sel = "chain B+C+D and (" + " or ".join(head_sel_parts) + ")"
    cmd.select("fixed_heads", head_sel)
    cmd.show("cartoon", "fixed_heads")
    cmd.color("marine", "fixed_heads")

    # Fixed CC-Tri stalk
    cc_lo, cc_hi = sp["cc_range_1based"]
    cmd.select("fixed_cctri", f"chain B+C+D and resi {cc_lo}-{cc_hi}")
    cmd.show("cartoon", "fixed_cctri")
    cmd.color("aquamarine", "fixed_cctri")

    # Highlight newly inpainted connector(s) in bright magenta + sticks
    new_sel_parts = [f"resi {lo}-{hi}" for lo, hi in sp["new_ranges_1based"]]
    new_sel = "chain B+C+D and (" + " or ".join(new_sel_parts) + ")"
    cmd.select("new_connectors", new_sel)
    cmd.show("cartoon", "new_connectors")
    cmd.show("sticks", "new_connectors and not name O")
    cmd.color("magenta", "new_connectors")

    cmd.deselect()
    cmd.orient("chain B+C+D+E+F+G+H+I+J+K+L+M+N+O+P")
    cmd.zoom("all", 3.0)
    cmd.save(sp["pse_work"])
    print("RENDERED_PSE", sp["pse_work"], flush=True)
"""
    script_path = pse_work_dir / "_render_pse_batch.py"
    script_path.write_text(pymol_code.lstrip(), encoding="utf-8")
    proc = subprocess.run([str(pymol_py), str(script_path), str(spec_path)], text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"PyMOL rendering failed:\n{proc.stdout}\n{proc.stderr}")

    for sp in render_specs:
        shutil.copy2(sp["pse_work"], sp["pse_dest"])
    return render_specs


def _build_fixed_head_msa(
    *,
    full_seq: str,
    strategy: str,
    gal3_msa_json: Path = mg3v2.DEFAULT_GAL3_MSA_JSON,
    max_homologs: int = 512,
) -> str:
    """Build unpaired MSA (`pairedMsa=''`) placing `1KJL` `S3–S6` homolog columns onto the fixed head segments."""
    base_a3m, _ = w14b._load_validated_unpaired_msa(
        gal3_msa_json, w14b.GAL3C_C173S_SEQ, min_homologs=100, label="1KJL_FIXED_HEAD"
    )
    entries = predictor.parse_a3m(base_a3m)[1:]
    if max_homologs > 0 and len(entries) > int(max_homologs):
        idx_sel = np.linspace(0, len(entries) - 1, int(max_homologs), dtype=int)
        entries = [entries[int(i)] for i in idx_sel]

    # 1KJL S3-S6: wt[32:75] = IALDFQRGNDVAFHFNPRFNENNRRVIVSNTKLDNNWGREERQ (43 aa)
    if strategy == "strategy1_104_H3_elbow":
        # 104_m01[19:62] == wt[32:75] (43 aa)
        s36_s = 19
        lines = [">query", full_seq]
        for i, (_h, raw_row) in enumerate(entries):
            cols = "".join(ch for ch in raw_row if not ch.islower())
            if len(cols) != len(w14b.GAL3C_C173S_SEQ):
                continue
            row = ["-"] * len(full_seq)
            row[s36_s : s36_s + 43] = list(cols[32:75])
            lines.append(f">s36_{i}")
            lines.append("".join(row))
        return "\n".join(lines) + "\n"

    # Strategy 2: D29..A80[0:34] == wt[41:75] (34 aa: DVAFHF...REERQ);
    # S1..G27[19:27] == wt[32:40] (8 aa: IALDFQRG)
    s1_s = full_seq.find(HEAD_S1_G27_SEQ, len(HEAD_D29_A80_SEQ))
    if s1_s < 0:
        raise ValueError("Strategy 2 sequence missing fixed S1..G27 for MSA mapping")
    lines = [">query", full_seq]
    for i, (_h, raw_row) in enumerate(entries):
        cols = "".join(ch for ch in raw_row if not ch.islower())
        if len(cols) != len(w14b.GAL3C_C173S_SEQ):
            continue
        row = ["-"] * len(full_seq)
        row[0:34] = list(cols[41:75])
        row[s1_s + 19 : s1_s + 27] = list(cols[32:40])
        lines.append(f">cp_s36_{i}")
        lines.append("".join(row))
    return "\n".join(lines) + "\n"


def stage_af3_ready_jsons(
    rows: Sequence[Mapping[str, Any]],
    *,
    out_dir: Path,
    ref_af3_json: Path = DEFAULT_REF_AF3_JSON,
    top_k_per_strategy: int = 12,
    top_k_stage2: int = 6,
    holo_seeds: Sequence[int] = (101, 202),
) -> dict[str, Any]:
    """Stage decoupled Colab AF3 JSONs (`stage1_head_only/` FIRST, `stage2_with_cctri/` separate), WITHOUT enqueuing."""
    af3_ready_dir = out_dir / "af3_ready"
    # Stage 1: Re-pointed Head ONLY (ZERO CC-Tri attached!)
    s1_apo_dir = af3_ready_dir / "stage1_head_only" / "apo_1x"
    s1_holo_dir = af3_ready_dir / "stage1_head_only" / "holo_3x_free_heads"
    # Stage 2: Full Trimer (+ CC-Tri) kept separate for AFTER Stage 1 passes
    s2_holo_dir = af3_ready_dir / "stage2_with_cctri" / "holo_n624_a3g3f"
    s2_apo_dir = af3_ready_dir / "stage2_with_cctri" / "apo_3x"
    for d in (s1_apo_dir, s1_holo_dir, s2_holo_dir, s2_apo_dir):
        d.mkdir(parents=True, exist_ok=True)

    template_holo = json.loads(Path(ref_af3_json).read_text(encoding="utf-8"))
    target_entry = dict(template_holo["sequences"][0])  # Chain A Sushi 4+5 with exact 651 KB MSA
    ligand_entries = [dict(x) for x in template_holo["sequences"][4:]]  # Chains E..P A3G3F
    bonded_pairs = list(template_holo["bondedAtomPairs"])

    sel_s1 = _select_top_diverse(rows, strategy="strategy1_104_H3_elbow", k=top_k_per_strategy)
    sel_s2 = _select_top_diverse(rows, strategy="strategy2_CP_104_S3S4", k=top_k_per_strategy)
    selected = sel_s1 + sel_s2
    s2_keep_ids = {r["cand_id"] for r in sel_s1[:top_k_stage2]} | {r["cand_id"] for r in sel_s2[:top_k_stage2]}

    # Also stage 1x WT 104_m01 positive control monomer in stage1_head_only/apo_1x/
    wt_msa = _build_fixed_head_msa(full_seq=HEAD_104_M01_SEQ, strategy="strategy1_104_H3_elbow")
    wt_apo_path = s1_apo_dir / "ctl_wt_104_m01_apo_1x_s101.json"
    _write_json(
        wt_apo_path,
        {
            "name": "ctl_wt_104_m01_apo_1x_s101",
            "modelSeeds": [101],
            "dialect": "alphafold3",
            "version": 1,
            "sequences": [
                {
                    "protein": {
                        "id": "A",
                        "sequence": HEAD_104_M01_SEQ,
                        "unpairedMsa": wt_msa,
                        "pairedMsa": "",
                        "templates": [],
                    }
                }
            ],
        },
        indent=2,
    )

    manifest_entries: list[dict[str, Any]] = []
    for r in selected:
        cid = str(r["cand_id"])
        seq_full = str(r["sequence"])
        strat = str(r["strategy"])
        cc_s, _cc_e = r["cc_span_0based"]
        seq_head_only = seq_full[: int(cc_s)]  # Strip CC-Tri [88..117] completely!

        unp_msa_head = _build_fixed_head_msa(full_seq=seq_head_only, strategy=strat)
        unp_msa_full = _build_fixed_head_msa(full_seq=seq_full, strategy=strat)

        # Stage 1A: Apo 1x monomer (head-only, zero CC-Tri)
        s1_apo_name = f"{cid}_headonly_apo_1x_s101"
        s1_apo_path = s1_apo_dir / f"{s1_apo_name}.json"
        _write_json(
            s1_apo_path,
            {
                "name": s1_apo_name,
                "modelSeeds": [101],
                "dialect": "alphafold3",
                "version": 1,
                "sequences": [
                    {
                        "protein": {
                            "id": "A",
                            "sequence": seq_head_only,
                            "unpairedMsa": unp_msa_head,
                            "pairedMsa": "",
                            "templates": [],
                        }
                    }
                ],
            },
            indent=2,
        )

        # Stage 1B: Holo 3x free heads on Sushi 4 + A3G3F (NO CC-Tri)
        s1_holo_files: list[str] = []
        for s in holo_seeds:
            jname = f"{cid}_headonly_holo_3x_n624_a3g3f_s{int(s)}"
            binder_entries_h = [
                {
                    "protein": {
                        "id": ch_id,
                        "sequence": seq_head_only,
                        "unpairedMsa": unp_msa_head,
                        "pairedMsa": "",
                        "templates": [],
                    }
                }
                for ch_id in ("B", "C", "D")
            ]
            hp = s1_holo_dir / f"{jname}.json"
            _write_json(
                hp,
                {
                    "name": jname,
                    "modelSeeds": [int(s)],
                    "dialect": "alphafold3",
                    "version": 1,
                    "sequences": [target_entry, *binder_entries_h, *ligand_entries],
                    "bondedAtomPairs": bonded_pairs,
                },
                indent=2,
            )
            s1_holo_files.append(str(hp))

        # Stage 2: Full Trimer (+ CC-Tri) in separate subfolder (top_k_stage2 per strategy)
        s2_holo_files: list[str] = []
        s2_apo_path: Path | None = None
        if cid in s2_keep_ids:
            for s in holo_seeds:
                jname = f"{cid}_with_cctri_pos_n624_a3g3f_s{int(s)}"
                binder_entries_f = [
                    {
                        "protein": {
                            "id": ch_id,
                            "sequence": seq_full,
                            "unpairedMsa": unp_msa_full,
                            "pairedMsa": "",
                            "templates": [],
                        }
                    }
                    for ch_id in ("B", "C", "D")
                ]
                hp2 = s2_holo_dir / f"{jname}.json"
                _write_json(
                    hp2,
                    {
                        "name": jname,
                        "modelSeeds": [int(s)],
                        "dialect": "alphafold3",
                        "version": 1,
                        "sequences": [target_entry, *binder_entries_f, *ligand_entries],
                        "bondedAtomPairs": bonded_pairs,
                    },
                    indent=2,
                )
                s2_holo_files.append(str(hp2))

            s2_apo_name = f"{cid}_with_cctri_apo_3x_s101"
            s2_apo_path = s2_apo_dir / f"{s2_apo_name}.json"
            _write_json(
                s2_apo_path,
                {
                    "name": s2_apo_name,
                    "modelSeeds": [101],
                    "dialect": "alphafold3",
                    "version": 1,
                    "sequences": [
                        {
                            "protein": {
                                "id": ch_id,
                                "sequence": seq_full,
                                "unpairedMsa": unp_msa_full,
                                "pairedMsa": "",
                                "templates": [],
                            }
                        }
                        for ch_id in ("A", "B", "C")
                    ],
                },
                indent=2,
            )

        manifest_entries.append(
            {
                "cand_id": cid,
                "strategy": strat,
                "recipe_id": r["recipe_id"],
                "head_only_len": len(seq_head_only),
                "head_only_seq": seq_head_only,
                "full_with_cctri_len": len(seq_full),
                "full_with_cctri_seq": seq_full,
                "stage1_apo_1x_json": str(s1_apo_path),
                "stage1_holo_3x_jsons": s1_holo_files,
                "stage2_holo_3x_jsons": s2_holo_files,
                "stage2_apo_3x_json": str(s2_apo_path) if s2_apo_path is not None else None,
            }
        )

    af3_manifest = {
        "staged_utc": _utc_now(),
        "enqueued": False,
        "decoupled_stage1_dir": str(af3_ready_dir / "stage1_head_only"),
        "decoupled_stage2_dir": str(af3_ready_dir / "stage2_with_cctri"),
        "wt_control_apo_json": str(wt_apo_path),
        "n_candidates": len(manifest_entries),
        "n_stage1_apo_1x": len(manifest_entries) + 1,
        "n_stage1_holo_3x": sum(len(x["stage1_holo_3x_jsons"]) for x in manifest_entries),
        "n_stage2_holo_3x": sum(len(x["stage2_holo_3x_jsons"]) for x in manifest_entries),
        "n_stage2_apo_3x": sum(1 for x in manifest_entries if x["stage2_apo_3x_json"] is not None),
        "candidates": manifest_entries,
    }
    _write_json(af3_ready_dir / "af3_ready_manifest.json", af3_manifest)
    return af3_manifest


def enqueue_stage1a_apo_shards(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    queue_dir: Path | None = None,
    n_shards: int = 3,
    priority_score: int = 295,
    gpu_waterfall: Sequence[str] = ("G4", "A100", "L4"),
) -> dict[str, Any]:
    """Shard Stage 1A (`apo_1x`, top 12 S1 + top 12 S2 + 1x WT 104_m01) into 3 balanced high-priority Colab shards."""
    import colab_pool_manager as cpm  # noqa: E402

    out_dir = Path(out_dir)
    q_dir = Path(queue_dir) if queue_dir is not None else (REPO_ROOT / "glyco_binders" / "runs" / "wave15_multivalent_s4lock" / "pool_queue")
    s1_apo_dir = out_dir / "af3_ready" / "stage1_head_only" / "apo_1x"
    all_jsons = sorted(s1_apo_dir.glob("*.json"))
    if not all_jsons:
        raise FileNotFoundError(f"No Stage 1A apo_1x JSONs found in {s1_apo_dir}")

    ledger_path = out_dir / "stage1a_apo_enqueued_ledger.json"
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        already = set(ledger.get("enqueued_names") or [])
        wave_num = int(ledger.get("wave_num") or 0) + 1
    else:
        already = set()
        wave_num = 1

    new_jsons = [p for p in all_jsons if p.name not in already]
    if not new_jsons:
        return {"enqueued_utc": _utc_now(), "wave_num": wave_num - 1, "n_new_jsons": 0, "shards": []}

    # Partition evenly across n_shards (round-robin so S1, S2, and ctl are balanced)
    buckets_list: list[list[Path]] = [[] for _ in range(max(1, int(n_shards)))]
    for i, jp in enumerate(new_jsons):
        buckets_list[i % len(buckets_list)].append(jp)

    shards_root = out_dir / "stage1a_apo_shards"
    out_colab_root = out_dir / "stage1a_apo_af3_out_colab"
    specs_dir = out_dir / "stage1a_apo_queue_specs"
    for d in (shards_root, out_colab_root, specs_dir):
        d.mkdir(parents=True, exist_ok=True)

    shards_meta: list[dict[str, Any]] = []
    for idx, chunk in enumerate(buckets_list, start=1):
        if not chunk:
            continue
        job_id = f"fht_stage1a_apo_w{wave_num}_s{idx:02d}"
        shard_in = shards_root / job_id
        shard_in.mkdir(parents=True, exist_ok=True)
        for old in shard_in.glob("*.json"):
            old.unlink()
        for src in chunk:
            shutil.copy2(src, shard_in / src.name)
        shard_out = out_colab_root / job_id
        spec = cpm.build_job_spec(
            job_id=job_id,
            job_type="af3_validate",
            priority=int(priority_score),
            gpu_waterfall=list(gpu_waterfall),
            input_dir=shard_in,
            output_dir=shard_out,
            buckets=[256],
        )
        spec["human_label"] = "Fixed-Head Stage 1A Apo 1x Monomers (104_H3_head + CP-104_S3S4_head)"
        _write_json(specs_dir / f"{job_id}.json", spec)
        pending_path = cpm.enqueue_job(q_dir, spec, overwrite=True)
        shards_meta.append(
            {
                "job_id": job_id,
                "n_inputs": spec["n_inputs"],
                "priority": spec["priority"],
                "priority_score": spec["priority_score"],
                "gpu_waterfall": spec["gpu_waterfall"],
                "pending_json": str(pending_path),
                "output_dir": str(shard_out),
            }
        )

    already.update(p.name for p in new_jsons)
    _write_json(ledger_path, {"wave_num": wave_num, "enqueued_names": sorted(already), "updated_utc": _utc_now()})
    manifest = {
        "enqueued_utc": _utc_now(),
        "wave_num": wave_num,
        "n_new_jsons": len(new_jsons),
        "n_total_enqueued": len(already),
        "n_shards": len(shards_meta),
        "shards": shards_meta,
    }
    _write_json(out_dir / "stage1a_apo_enqueue_manifest.json", manifest)
    return manifest


def run_stream_ready_pass(
    manifest: Mapping[str, Any],
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    ref_cif: Path = DEFAULT_REF_CIF,
    ref_af3_json: Path = DEFAULT_REF_AF3_JSON,
    pse_dest_dir: Path = DEFAULT_PSE_DEST_DIR,
    n_mpnn_seqs: int = 2,
    mpnn_py: Path = DEFAULT_MPNN_PY,
    mpnn_dir: Path = DEFAULT_MPNN_DIR,
    sol_ckpt: Path = DEFAULT_SOL_CKPT,
    sc_ckpt: Path = DEFAULT_SC_CKPT,
    pymol_py: Path = DEFAULT_PYMOL_PY,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Incrementally run SolubleMPNN + 0-GPU prefilter + .pse render + Stage-1A Apo staging on all completed RFD4 CIFs."""
    out_dir = Path(out_dir)
    s2_dir = out_dir / "stage2_solublempnn_stream"
    pdb_dir = s2_dir / "mpnn_pdbs"
    sol_out = s2_dir / "solublempnn_out"
    packed_dir = sol_out / "packed"
    seqs_dir = sol_out / "seqs"
    pdb_dir.mkdir(parents=True, exist_ok=True)
    sol_out.mkdir(parents=True, exist_ok=True)

    # 1. Discover all currently completed RFD4 CIFs (skip empty/partial files)
    bb_meta: dict[str, dict[str, Any]] = {}
    new_pdb_multi: dict[str, str] = {}
    new_fixed_multi: dict[str, str] = {}

    for rid, rec in manifest["recipes"].items():
        cifs = sorted((Path(rec["rfd4_out_dir"]) / "inference_samples").glob("*/*_generated.cif"))
        for idx_c, bb_cif in enumerate(cifs, start=1):
            if bb_cif.stat().st_size < 1000:
                continue
            bb_id = f"{rid}_bb{idx_c:02d}"
            bb_pdb = pdb_dir / f"{bb_id}.pdb"
            if not bb_pdb.exists():
                w15.convert_rfd4_cif_to_mpnn_pdb(bb_cif, bb_pdb, design_chain="B", target_chain="A")
            cx = structure.load_structure(bb_cif, target_chain="A", binder_chain="B", glycan_chain_ids=w15.A3G3F_CHAIN_IDS)
            b_seq = "".join(w16.AA3_TO_1[str(rn).strip().upper()] for rn in cx.all_chains["B"].resnames)
            seg_info = parse_generated_chain_b_segments(b_seq, strategy=rec["strategy"])
            fixed_str = " ".join(f"B{i + 1}" for i in seg_info["fixed_indices_0based"])
            bb_meta[bb_id] = {
                "bb_id": bb_id,
                "recipe_id": rid,
                "strategy": rec["strategy"],
                "bb_cif": str(bb_cif),
                "bb_pdb": str(bb_pdb),
            }
            existing_packed = list(packed_dir.glob(f"{bb_id}_packed_*.pdb"))
            if len(existing_packed) < int(n_mpnn_seqs):
                new_pdb_multi[str(bb_pdb)] = ""
                new_fixed_multi[str(bb_pdb)] = fixed_str

    if new_pdb_multi:
        pdb_multi_json = s2_dir / "sol_pdb_multi_pending.json"
        fixed_multi_json = s2_dir / "sol_fixed_multi_pending.json"
        _write_json(pdb_multi_json, new_pdb_multi)
        _write_json(fixed_multi_json, new_fixed_multi)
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
            str(pdb_multi_json),
            "--fixed_residues_multi",
            str(fixed_multi_json),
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
            str(int(seed)),
            "--pack_side_chains",
            "1",
            "--checkpoint_path_sc",
            str(sc_ckpt),
            "--number_of_packs_per_design",
            "1",
        ]
        res = subprocess.run(sol_cmd, cwd=str(mpnn_dir), text=True, capture_output=True)
        if res.returncode != 0:
            raise RuntimeError(f"Streaming SolubleMPNN failed:\n{res.stdout[-2000:]}\n{res.stderr[-2000:]}")

    s3 = run_stage3_prefilter(
        manifest,
        {"sol_out_dir": str(sol_out), "bb_meta": bb_meta},
        out_dir=out_dir,
        ref_cif=ref_cif,
    )
    pse_specs = render_top_pse_sessions(
        s3["rows"], out_dir=out_dir, pse_dest_dir=pse_dest_dir, pymol_py=pymol_py, top_k=3
    )
    af3_mf = stage_af3_ready_jsons(
        s3["rows"], out_dir=out_dir, ref_af3_json=ref_af3_json, top_k_per_strategy=12, top_k_stage2=6
    )
    return {
        "status": "STREAM_READY_COMPLETE",
        "n_backbones_seen": len(bb_meta),
        "n_new_mpnn_run": len(new_pdb_multi),
        "stage3_stats": s3["stats"],
        "pse_rendered": [x["pse_dest"] for x in pse_specs],
        "af3_ready": {
            "n_candidates": af3_mf["n_candidates"],
            "n_stage1_apo_1x": af3_mf["n_stage1_apo_1x"],
            "n_stage1_holo_3x": af3_mf["n_stage1_holo_3x"],
        },
    }


def pull_from_work_and_enqueue(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    pse_dest_dir: Path = DEFAULT_PSE_DEST_DIR,
    work_repo: str = "<DATA_ROOT>/protein-design",
) -> dict[str, Any]:
    """Deterministic script-level sync from `work` -> `<CONTROL_HOST>` (NO Mac) + incremental Stage 1A Apo enqueue."""
    out_dir = Path(out_dir)
    pse_dest_dir = Path(pse_dest_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pse_dest_dir.mkdir(parents=True, exist_ok=True)

    rel_pse = pse_dest_dir.relative_to(REPO_ROOT)
    rel_out = out_dir.relative_to(REPO_ROOT)
    cmds = [
        ["rsync", "-az", f"work:{work_repo}/{rel_pse}/", f"{pse_dest_dir}/"],
        ["rsync", "-az", f"work:{work_repo}/{rel_out}/summary.tsv", f"{out_dir}/"],
        ["rsync", "-az", f"work:{work_repo}/{rel_out}/af3_ready/", f"{out_dir}/af3_ready/"],
    ]
    for c in cmds:
        p = subprocess.run(c, text=True, capture_output=True)
        if p.returncode != 0:
            raise RuntimeError(f"Sync failed ({c}): {p.stderr}")
    enq = enqueue_stage1a_apo_shards(out_dir=out_dir)
    return {
        "status": "PULLED_AND_ENQUEUED",
        "pse_files": sorted(str(x) for x in pse_dest_dir.glob("*.pse")),
        "enqueue": enq,
    }


def promote_apo_passers_to_stage1b(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    ref_cif: Path = DEFAULT_REF_CIF,
    queue_dir: Path | None = None,
    min_plddt: float = 80.0,
    max_head_rmsd_A: float = 1.5,
    shard_size: int = 3,
    priority_score: int = 295,
    gpu_waterfall: Sequence[str] = ("A100", "L4"),
    strategy_filter: str | None = "strategy2_CP_104_S3S4",
) -> dict[str, Any]:
    """Evaluate completed Stage 1A Apo monomers and enqueue NEW passers to Stage 1B (`Holo 3x free heads`, NO CC-Tri)."""
    import colab_pool_manager as cpm  # noqa: E402

    out_dir = Path(out_dir)
    q_dir = Path(queue_dir) if queue_dir is not None else (REPO_ROOT / "glyco_binders" / "runs" / "wave15_multivalent_s4lock" / "pool_queue")
    apo_out_root = out_dir / "stage1a_apo_af3_out_colab"
    holo_dir = out_dir / "af3_ready" / "stage1_head_only" / "holo_3x_free_heads"

    ref_cx = structure.load_structure(ref_cif, target_chain="A", binder_chain="B")
    ref_ca = ref_cx.all_chains["B"].ca_coords()
    ref_s1_ca = ref_ca[:80]
    ref_cp_ca = np.vstack([ref_ca[28:80], ref_ca[0:27]])

    ledger_path = out_dir / "stage1b_holo3x_promoted_ledger.json"
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        promoted_ids = set(ledger.get("promoted_cand_ids") or [])
        wave_num = int(ledger.get("wave_num") or 0) + 1
    else:
        promoted_ids = set()
        wave_num = 1

    # Also scan any existing fht_stage1b_holo3x_* queue specs so we never double-enqueue
    for qsub in ("pending", "running", "done"):
        for jp in (q_dir / qsub).glob("fht_stage1b_holo3x_*.json"):
            try:
                sp = json.loads(jp.read_text(encoding="utf-8"))
                in_dir = Path(str(sp.get("input_dir") or ""))
                for jf in in_dir.glob("*_headonly_holo_3x_n624_a3g3f_s*.json"):
                    cid_existing = jf.name.split("_headonly_holo_3x_")[0]
                    promoted_ids.add(cid_existing)
            except Exception:
                pass

    passers: list[dict[str, Any]] = []
    new_holo_jsons: list[Path] = []
    newly_promoted_cids: list[str] = []

    for pdir in sorted(apo_out_root.glob("*/val_af3/*")):
        dname = pdir.name
        if dname.startswith("ctl_") or "_headonly_apo_1x_" not in dname:
            continue
        cid = dname.split("_headonly_apo_1x_")[0]
        is_s2 = cid.startswith("s2_")
        strat = "strategy2_CP_104_S3S4" if is_s2 else "strategy1_104_H3_elbow"
        if strategy_filter and strat != strategy_filter:
            continue
        cifs = sorted(pdir.glob("*_model.cif"))
        confs = sorted(pdir.glob("*_summary_confidences.json"))
        fconfs = sorted(pdir.glob("*_confidences.json"))
        if not cifs or not fconfs:
            continue
        sc = json.loads(confs[0].read_text(encoding="utf-8")) if confs else {}
        fc = json.loads(fconfs[0].read_text(encoding="utf-8"))
        cx = structure.load_structure(cifs[0], target_chain="A", binder_chain="A")
        ch = cx.all_chains["A"]
        seq = "".join(w16.AA3_TO_1.get(str(r).upper(), "X") for r in ch.resnames)
        ca_all = ch.ca_coords()
        if is_s2:
            s1_s = seq.find(HEAD_S1_G27_SEQ, 52)
            if s1_s < 0:
                continue
            ca_cmp = np.vstack([ca_all[0:52], ca_all[s1_s : s1_s + 27]])
            ref_cmp = ref_cp_ca
        else:
            ca_cmp = ca_all[:80]
            ref_cmp = ref_s1_ca
        rot, mc, tc = structure.kabsch_align(ca_cmp, ref_cmp)
        rmsd = float(np.sqrt(np.mean(np.sum(((ca_cmp - mc) @ rot + tc - ref_cmp) ** 2, axis=-1))))
        plddt = float(np.mean(fc.get("atom_plddts") or [0.0]))
        ptm = float(sc.get("ptm") or 0.0)
        passed = (plddt >= float(min_plddt)) and (rmsd <= float(max_head_rmsd_A))
        if passed:
            passers.append({"cand_id": cid, "strategy": strat, "plddt": round(plddt, 2), "ptm": round(ptm, 3), "head_rmsd_A": round(rmsd, 3)})
            if cid not in promoted_ids:
                matched = sorted(holo_dir.glob(f"{cid}_headonly_holo_3x_n624_a3g3f_s*.json"))
                if matched:
                    new_holo_jsons.extend(matched)
                    newly_promoted_cids.append(cid)

    shards_root = out_dir / "stage1b_holo3x_shards"
    out_colab_root = out_dir / "stage1b_holo3x_af3_out_colab"
    specs_dir = out_dir / "stage1b_holo3x_queue_specs"
    for d in (shards_root, out_colab_root, specs_dir):
        d.mkdir(parents=True, exist_ok=True)

    shards_meta: list[dict[str, Any]] = []
    if new_holo_jsons:
        sz = max(1, int(shard_size))
        chunks = [new_holo_jsons[i : i + sz] for i in range(0, len(new_holo_jsons), sz)]
        for idx, chunk in enumerate(chunks, start=1):
            job_id = f"fht_stage1b_holo3x_s2_w{wave_num}_s{idx:02d}"
            shard_in = shards_root / job_id
            shard_in.mkdir(parents=True, exist_ok=True)
            for old in shard_in.glob("*.json"):
                old.unlink()
            for src in chunk:
                shutil.copy2(src, shard_in / src.name)
            shard_out = out_colab_root / job_id
            spec = cpm.build_job_spec(
                job_id=job_id,
                job_type="af3_validate",
                priority=int(priority_score),
                gpu_waterfall=list(gpu_waterfall),
                input_dir=shard_in,
                output_dir=shard_out,
                buckets=[768, 1024],
            )
            spec["human_label"] = "Fixed-Head Stage 1B Holo 3x Free Heads (CP-104_S3S4 on N624-A3G3F)"
            _write_json(specs_dir / f"{job_id}.json", spec)
            pending_path = cpm.enqueue_job(q_dir, spec, overwrite=True)
            shards_meta.append(
                {
                    "job_id": job_id,
                    "n_inputs": spec["n_inputs"],
                    "priority": spec["priority"],
                    "gpu_waterfall": spec["gpu_waterfall"],
                    "pending_json": str(pending_path),
                    "output_dir": str(shard_out),
                }
            )
        promoted_ids.update(newly_promoted_cids)
        _write_json(
            ledger_path,
            {"wave_num": wave_num, "promoted_cand_ids": sorted(promoted_ids), "updated_utc": _utc_now()},
        )

    return {
        "status": "STAGE1B_PROMOTED",
        "wave_num": wave_num,
        "n_apo_passers_seen": len(passers),
        "newly_promoted_cids": newly_promoted_cids,
        "n_holo_jsons_enqueued": len(new_holo_jsons),
        "shards": shards_meta,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fixed-Head Trimer Connector Design (RFD4-Proteina + SolubleMPNN).")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--ref-cif", type=Path, default=DEFAULT_REF_CIF)
    ap.add_argument("--ref-af3-json", type=Path, default=DEFAULT_REF_AF3_JSON)
    ap.add_argument("--pse-dest-dir", type=Path, default=DEFAULT_PSE_DEST_DIR)
    ap.add_argument("--n-s1", type=int, default=32)
    ap.add_argument("--n-s2", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--n-mpnn-seqs", type=int, default=2)
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--stream-ready", action="store_true")
    ap.add_argument("--enqueue-stage1a-apo", action="store_true")
    ap.add_argument("--pull-and-enqueue", action="store_true")
    ap.add_argument("--promote-stage1b", action="store_true")
    ap.add_argument("--skip-render", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.promote_stage1b:
        res_b = promote_apo_passers_to_stage1b(out_dir=args.out_dir, ref_cif=args.ref_cif)
        print(json.dumps(res_b, indent=2))
        return 0

    if args.pull_and_enqueue:
        res_p = pull_from_work_and_enqueue(out_dir=args.out_dir, pse_dest_dir=args.pse_dest_dir)
        print(json.dumps(res_p, indent=2))
        return 0

    if args.enqueue_stage1a_apo:
        enq = enqueue_stage1a_apo_shards(out_dir=args.out_dir)
        print(json.dumps({"status": "STAGE1A_APO_ENQUEUED", **enq}, indent=2))
        return 0

    if args.stream_ready:
        mf_path = args.out_dir / "manifest.json"
        mf = json.loads(mf_path.read_text(encoding="utf-8")) if mf_path.exists() else prepare_rfd4_inputs(
            out_dir=args.out_dir, ref_cif=args.ref_cif, n_s1=args.n_s1, n_s2=args.n_s2, batch_size=args.batch_size
        )
        res_s = run_stream_ready_pass(
            mf,
            out_dir=args.out_dir,
            ref_cif=args.ref_cif,
            ref_af3_json=args.ref_af3_json,
            pse_dest_dir=args.pse_dest_dir,
            n_mpnn_seqs=args.n_mpnn_seqs,
        )
        print(json.dumps(res_s, indent=2))
        return 0

    manifest = prepare_rfd4_inputs(
        out_dir=args.out_dir,
        ref_cif=args.ref_cif,
        n_s1=args.n_s1,
        n_s2=args.n_s2,
        batch_size=args.batch_size,
    )
    if args.prepare_only:
        print(json.dumps({"status": "PREPARED", "out_dir": str(args.out_dir)}, indent=2))
        return 0

    s0 = run_stage0_and_validate(manifest, out_dir=args.out_dir, force=args.force)
    s1 = run_stage1_rfd4(manifest, out_dir=args.out_dir, force=args.force)
    s2 = run_stage2_soluble_mpnn(
        manifest, out_dir=args.out_dir, n_mpnn_seqs=args.n_mpnn_seqs, force=args.force
    )
    s3 = run_stage3_prefilter(manifest, s2, out_dir=args.out_dir, ref_cif=args.ref_cif)
    pse_specs: list[dict[str, Any]] = []
    if not args.skip_render:
        pse_specs = render_top_pse_sessions(
            s3["rows"], out_dir=args.out_dir, pse_dest_dir=args.pse_dest_dir, top_k=3
        )
    af3_mf = stage_af3_ready_jsons(
        s3["rows"], out_dir=args.out_dir, ref_af3_json=args.ref_af3_json, top_k_per_strategy=12, top_k_stage2=6
    )

    print(
        json.dumps(
            {
                "status": "FIXED_HEAD_TRIMER_DESIGN_COMPLETE",
                "stage0_ok": list(s0["reports"].keys()),
                "stage1_rfd4_counts": s1["counts"],
                "stage3_stats": s3["stats"],
                "pse_rendered": [x["pse_dest"] for x in pse_specs],
                "af3_ready": {
                    "n_candidates": af3_mf["n_candidates"],
                    "n_stage1_apo_1x": af3_mf["n_stage1_apo_1x"],
                    "n_stage1_holo_3x": af3_mf["n_stage1_holo_3x"],
                    "n_stage2_holo_3x": af3_mf["n_stage2_holo_3x"],
                    "n_stage2_apo_3x": af3_mf["n_stage2_apo_3x"],
                    "enqueued": af3_mf["enqueued"],
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
