#!/usr/bin/env python3
"""Arm 2: Trimer Native WT Human Gal-3C (`113..250`, `C173S`) via Strategy 1 `PRO 113` Rigid F-Face Rib -> Coaxial `hbnet_cctri_5h_n18`.

Topology (free N-term at top, `z = +18..+60 Å`):
  `N_free — hbnet_cctri_5h_n18 (40 aa) — [RFD4 28–38 aa rigid F-face rib] — Gal3C(113..250, C173S)`

Stages:
  - Stage 0 (`.done_stage0_validate`): Place coaxial `hbnet_cctri_5h_n18` above intact `w14c_tb_gal3_wt_h9_cctri`
    (`seed-101_sample-2`) `Sushi 4 + A3G3F`-bound WT Gal-3C heads, author AtomWorks CIF, and validate via
    `check_annotated_cif.py` + `inspect_cif.py` + `get_dataset_from_cfg`.
  - Stage 1 (`.done_stage1_rfd4`): Generate `16` backbones (`RFD4-Proteina v0.0.3`, ZERO `RFD3`) on `work`.
  - Stage 2 (`.done_stage2_mpnn`): Run `SolubleMPNN` (`2` seqs/bb, `--omit_AA CP`, `--pack_side_chains 1`),
    freezing `hbnet5h` + `Gal3C(113..250)` so ONLY the `[28–38 aa]` rigid F-face rib is designed.
  - Stage 3 (`.done_stage3_prefilter`): 0-GPU prefilter (`0` clashes `<2.2 Å`, `0 Cys / 0 de novo Pro / 0 sequon`,
    F-face contacts, secondary structure, C3 assembly check) -> `summary.tsv`.
  - Stage 4: Render top 3 `.pse`s on `work` (pulled to `glyco_binders/results/wt_gal3c_s1_trimer_2026-12-01/` on `<CONTROL_HOST>`,
    NO Mac rsync) and stage/enqueue top `6` unique-backbone winners into Stage 1A `Apo 1x` (head + rib alone, NO stalk) +
    Stage 2 (`+ hbnet5h` `Apo 3x` & `Holo`) on Colab `L4`/`A100` (`priority="normal"`, `priority_score=180`).
"""
from __future__ import annotations

import argparse
import csv
import itertools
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

from af3_hall import predictor, structure  # noqa: E402
import colab_pool_manager as cpm  # noqa: E402
import run_fixed_head_trimer_design as fht  # noqa: E402
import run_mini_gal3_v2 as mg3v2  # noqa: E402
import run_optA_wt_upgraded_stalks as opta  # noqa: E402
import run_wave12_track3_rfd4_ca2_fixed as rfd4f  # noqa: E402
import run_wave14b_trivalent_designs as w14b  # noqa: E402
import run_wave15_multivalent_s4lock as w15  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402

RFD3_BANNED: bool = True
RFD4_VERSION: str = "v0.0.3"
RECIPE_ID: str = "wt_gal3c_s1_rib"

DEFAULT_WT_REF_CIF: Path = (
    REPO_ROOT
    / "glyco_binders"
    / "runs"
    / "wave16b_wt_n174_homotrimer"
    / "af3_out_colab"
    / "w16b_wt_n174_gal3c_c173s_h9"
    / "val_af3"
    / "w14c_tb_gal3_wt_h9_cctri_pos_n624_a3g3f_s101"
    / "seed-101_sample-2"
    / "model.cif"
)
DEFAULT_HBNET5H_CIF: Path = (
    REPO_ROOT
    / "glyco_binders"
    / "runs"
    / "mini_gal3_v2"
    / "step_a_stalk_af3_out"
    / "mg3v2_step_a_hbnet_posctl"
    / "val_af3"
    / "hbnet_cctri_5h_n18_step_a_stalk_3x_s101"
    / "seed-101_sample-0"
    / "model.cif"
)
DEFAULT_REF_AF3_JSON: Path = fht.DEFAULT_REF_AF3_JSON
DEFAULT_OUT_DIR: Path = REPO_ROOT / "glyco_binders" / "runs" / "wt_gal3c_trimer_s1"
DEFAULT_PSE_DEST_DIR: Path = REPO_ROOT / "glyco_binders" / "results" / "wt_gal3c_s1_trimer_2026-12-01"
DEFAULT_QUEUE_DIR: Path = REPO_ROOT / "glyco_binders" / "runs" / "wave15_multivalent_s4lock" / "pool_queue"

HBNET_5H_N18_SEQ: str = opta.HBNET_5H_N18_SEQ  # 40 aa
GAL3C_C173S_SEQ: str = w14b.GAL3C_C173S_SEQ  # 138 aa (113..250, C173S)
GAL3C_NATIVE_PRO_LOCAL_1BASED: tuple[int, ...] = tuple(
    i + 1 for i, aa in enumerate(GAL3C_C173S_SEQ) if aa == "P"
)
# F-face beta-strand local 0-based indices inside Gal3C (113..250 -> 0..137):
# F5 (117..122 -> 4..9), F2 (132..139 -> 19..26), F3 (196..206 -> 83..93), F4 (213..222 -> 100..109)
GAL3C_FFACE_LOCAL_IDX0: tuple[int, ...] = tuple(
    list(range(4, 10)) + list(range(19, 27)) + list(range(83, 94)) + list(range(100, 110))
)
RIB_MIN_LEN: int = 28
RIB_MAX_LEN: int = 38
COLAB_WATERFALL: tuple[str, ...] = ("L4", "A100")
COLAB_PRIORITY_SCORE: int = 180
SEQUON_RE = re.compile(r"N[^P][ST]")

SUMMARY_TSV_FIELDS: tuple[str, ...] = (
    "rank",
    "cand_id",
    "bb_id",
    "seq_source",
    "prefilter_pass",
    "subunit_len",
    "rib_seq",
    "rib_len",
    "n_cys",
    "n_denovo_pro",
    "n_sequons",
    "mpnn_score",
    "mpnn_conf",
    "new_helix_frac",
    "new_ss_frac",
    "new_pack_contacts_5A",
    "f_face_contacts_5A",
    "ca_ca_min_A",
    "ca_ca_max_A",
    "junction_ca_ca_min_A",
    "junction_ca_ca_max_A",
    "clashes_b_env_22A",
    "clashes_c3_target_22A",
    "clashes_c3_inter_22A",
    "c3_complex_cif",
    "sequence",
    "reject_reasons",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: Any, *, indent: int = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(payload, indent=indent, default=str) + "\n" if indent else json.dumps(payload, separators=(",", ":"), default=str) + "\n"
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


def _rodrigues_rot(axis: np.ndarray, theta_rad: float) -> np.ndarray:
    k = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + np.sin(theta_rad) * k + (1.0 - np.cos(theta_rad)) * (k @ k)


def _align_vector_rot(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    a = np.asarray(v_from, dtype=np.float64) / max(1e-12, float(np.linalg.norm(v_from)))
    b = np.asarray(v_to, dtype=np.float64) / max(1e-12, float(np.linalg.norm(v_to)))
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 0.999999:
        return np.eye(3, dtype=np.float64)
    if c < -0.999999:
        perp = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        ax = np.cross(a, perp)
        ax /= np.linalg.norm(ax)
        return _rodrigues_rot(ax, np.pi)
    v = np.cross(a, b)
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) * (1.0 / (1.0 + c))


def _transform_res(
    res_list: Sequence[tuple[int, str, list[tuple[str, str, np.ndarray]]]],
    fn: Callable[[np.ndarray], np.ndarray],
) -> list[tuple[int, str, list[tuple[str, str, np.ndarray]]]]:
    out: list[tuple[int, str, list[tuple[str, str, np.ndarray]]]] = []
    for rnum, comp, atoms in res_list:
        out.append((rnum, comp, [(el, an, fn(np.asarray(xyz, dtype=np.float64))) for el, an, xyz in atoms]))
    return out


def extract_wt_gal3c_and_place_hbnet5h(
    *,
    wt_ref_cif: Path = DEFAULT_WT_REF_CIF,
    hbnet5h_cif: Path = DEFAULT_HBNET5H_CIF,
    stalk_c_term_z_A: float = 18.0,
) -> dict[str, Any]:
    """Load intact `w14c_tb_gal3_wt_h9_cctri` (`seed-101_sample-2`) + coaxially place `hbnet_cctri_5h_n18` (`N_free` at top)."""
    cx = structure.load_structure(
        wt_ref_cif, target_chain="A", binder_chain="B", glycan_chain_ids=w15.A3G3F_CHAIN_IDS
    )
    a_res = fht._collect_chain_res(cx.all_chains["A"], offset_add=548)
    gly_chains = [
        (
            cid,
            str(cx.all_chains[cid].resnames[0]).strip().upper(),
            [
                (
                    str(cx.all_chains[cid].elements[i]).strip().upper(),
                    str(cx.all_chains[cid].atom_names[i]).strip(),
                    np.asarray(cx.all_chains[cid].xyz[i], dtype=np.float64),
                )
                for i in range(len(cx.all_chains[cid].xyz))
            ],
        )
        for cid in w15.A3G3F_CHAIN_IDS
        if cid in cx.all_chains
    ]

    heads_res: dict[str, list[tuple[int, str, list[tuple[str, str, np.ndarray]]]]] = {}
    head_cas: dict[str, np.ndarray] = {}
    head_xyz_parts: list[np.ndarray] = []
    for cid in ("B", "C", "D"):
        ch = cx.all_chains[cid]
        seq = "".join(w16.AA3_TO_1[str(rn).strip().upper()] for rn in ch.resnames[:138])
        if seq != GAL3C_C173S_SEQ:
            raise ValueError(f"Chain {cid}[:138] in {wt_ref_cif} != WT GAL3C_C173S_SEQ")
        heads_res[cid] = fht._collect_chain_res(ch, lo_1based=1, hi_1based=138, renumber_from=1)
        head_cas[cid] = ch.ca_coords()[:138]
        head_xyz_parts.append(ch.xyz[ch.atom_res < 138])

    o_heads = np.mean([head_cas[c].mean(axis=0) for c in ("B", "C", "D")], axis=0)
    u_c3 = np.cross(head_cas["C"].mean(axis=0) - head_cas["B"].mean(axis=0), head_cas["D"].mean(axis=0) - head_cas["B"].mean(axis=0))
    u_c3 /= max(1e-12, float(np.linalg.norm(u_c3)))
    gly_xyz = np.vstack([cx.all_chains[cid].xyz for cid in w15.A3G3F_CHAIN_IDS if cid in cx.all_chains])
    if float(np.mean((gly_xyz - o_heads) @ u_c3)) > 0.0:
        u_c3 = -u_c3

    env_xyz = np.vstack([cx.all_chains["A"].xyz, gly_xyz, *head_xyz_parts])

    # Load 3-chain HBNet 5-heptad stalk and align C -> N axis onto +u_c3 (N_free at top)
    hb_cx = structure.load_structure(hbnet5h_cif, target_chain="A", binder_chain="A", glycan_chain_ids=None)
    hb_raw: list[list[tuple[int, str, list[tuple[str, str, np.ndarray]]]]] = []
    hb_cas: list[np.ndarray] = []
    hb_xyzs: list[np.ndarray] = []
    for cid in ("A", "B", "C"):
        ch = hb_cx.all_chains[cid]
        seq = "".join(w16.AA3_TO_1[str(rn).strip().upper()] for rn in ch.resnames)
        if seq != HBNET_5H_N18_SEQ:
            raise ValueError(f"HBNet stalk chain {cid} in {hbnet5h_cif} != HBNET_5H_N18_SEQ")
        hb_raw.append(fht._collect_chain_res(ch, renumber_from=1))
        hb_cas.append(ch.ca_coords())
        hb_xyzs.append(ch.xyz)

    hb_n_cent = np.mean([x[:7].mean(axis=0) for x in hb_cas], axis=0)
    hb_c_cent = np.mean([x[-7:].mean(axis=0) for x in hb_cas], axis=0)
    hb_u = hb_n_cent - hb_c_cent
    hb_u /= max(1e-12, float(np.linalg.norm(hb_u)))
    hb_c_tip = np.mean([x[-1] for x in hb_cas], axis=0)
    r_align = _align_vector_rot(hb_u, u_c3)

    p113_pts = [head_cas["B"][0], head_cas["C"][0], head_cas["D"][0]]
    best: tuple[float, float, float, tuple[int, int, int], float] | None = None
    for zc in (float(stalk_c_term_z_A), float(stalk_c_term_z_A) + 2.0, float(stalk_c_term_z_A) + 4.0):
        origin_c = o_heads + zc * u_c3
        for deg in range(0, 360, 5):
            r_tot = _rodrigues_rot(u_c3, np.deg2rad(float(deg))) @ r_align
            pts_xyz = np.vstack([(x - hb_c_tip) @ r_tot.T + origin_c for x in hb_xyzs])
            min_d = float(np.linalg.norm(pts_xyz[:, None, :] - env_xyz[None, :, :], axis=-1).min())
            if min_d < 2.5:
                continue
            c_tips = [origin_c + (x[-1] - hb_c_tip) @ r_tot.T for x in hb_cas]
            for perm in itertools.permutations((0, 1, 2)):
                d2 = sum(float(np.sum((c_tips[perm[j]] - p113_pts[j]) ** 2)) for j in range(3))
                if best is None or d2 < best[0]:
                    best = (d2, zc, float(deg), perm, min_d)
        if best is not None:
            break
    if best is None:
        raise RuntimeError(f"Could not place HBNet 5h coaxially without steric clash >=2.5 A")

    _d2, chosen_zc, chosen_deg, chosen_perm, min_d_env = best
    origin_c = o_heads + chosen_zc * u_c3
    r_tot = _rodrigues_rot(u_c3, np.deg2rad(chosen_deg)) @ r_align

    def _place_fn(pt: np.ndarray) -> np.ndarray:
        return (pt - hb_c_tip) @ r_tot.T + origin_c

    stalk_by_head: dict[str, list[tuple[int, str, list[tuple[str, str, np.ndarray]]]]] = {}
    stalk_ca_by_head: dict[str, np.ndarray] = {}
    for head_cid, hb_idx in zip(("B", "C", "D"), chosen_perm):
        placed_res = _transform_res(hb_raw[hb_idx], _place_fn)
        stalk_by_head[head_cid] = placed_res
        stalk_ca_by_head[head_cid] = np.asarray(
            [dict((an, xyz) for _, an, xyz in atoms)["CA"] for _, _, atoms in placed_res],
            dtype=np.float64,
        )

    b_c_to_p113 = float(np.linalg.norm(stalk_ca_by_head["B"][-1] - head_cas["B"][0]))
    return {
        "wt_ref_cif": str(wt_ref_cif),
        "hbnet5h_cif": str(hbnet5h_cif),
        "o_heads": o_heads,
        "u_c3": u_c3,
        "chosen_zc_A": chosen_zc,
        "chosen_azim_deg": chosen_deg,
        "min_dist_to_env_A": round(min_d_env, 3),
        "b_cterm_to_p113_A": round(b_c_to_p113, 3),
        "chain_a": a_res,
        "glycan_chains": gly_chains,
        "heads": heads_res,
        "head_cas": head_cas,
        "stalks": stalk_by_head,
        "stalk_cas": stalk_ca_by_head,
    }


def prepare_rfd4_inputs(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    wt_ref_cif: Path = DEFAULT_WT_REF_CIF,
    hbnet5h_cif: Path = DEFAULT_HBNET5H_CIF,
    n_designs: int = 16,
    batch_size: int = 4,
    seed: int = 20261231,
    rfd4_gen: Path = w16.DEFAULT_RFD4_GEN,
    gpu_lock_path: Path | None = w16.DEFAULT_GPU_LOCK_PATH,
) -> dict[str, Any]:
    """Build raw CIF, AtomWorks author script, YAML spec, and RFD4 command for WT Gal-3C Strategy 1."""
    out_dir = Path(out_dir)
    rfd4_in_dir = out_dir / "stage0_rfd4_inputs"
    rfd4_in_dir.mkdir(parents=True, exist_ok=True)
    ref = extract_wt_gal3c_and_place_hbnet5h(wt_ref_cif=wt_ref_cif, hbnet5h_cif=hbnet5h_cif)

    b_chain_res = _renumber_residues(
        list(ref["stalks"]["B"]) + list(ref["heads"]["B"]),
        start=1,
    )
    raw_cif = rfd4_in_dir / f"raw_{RECIPE_ID}.cif"
    ann_cif = rfd4_in_dir / f"ann_{RECIPE_ID}.cif"
    author_py = rfd4_in_dir / f"author_{RECIPE_ID}.py"
    spec_yaml = rfd4_in_dir / f"spec_{RECIPE_ID}.yaml"
    cmd_json = rfd4_in_dir / f"rfd4_cmd_{RECIPE_ID}.json"

    raw_meta = w16._write_raw_wave16_cif(
        raw_cif,
        protein_chains=[
            ("A", ref["chain_a"]),
            ("B", b_chain_res),
            ("C", ref["heads"]["C"]),
            ("D", ref["heads"]["D"]),
            ("Q", ref["stalks"]["C"]),
            ("R", ref["stalks"]["D"]),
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
            "anchor_resid": len(HBNET_5H_N18_SEQ),  # residue 40 (A40) -> insert [28..38] -> P113 (41)
            "insert_before": False,
            "seg_min": RIB_MIN_LEN,
            "seg_max": RIB_MAX_LEN,
            "force_helix": False,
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
        "pipeline": "wt_gal3c_trimer_s1",
        "generated_utc": _utc_now(),
        "rfd3_banned": RFD3_BANNED,
        "rfd4_version": RFD4_VERSION,
        "wt_ref_cif": str(wt_ref_cif),
        "hbnet5h_cif": str(hbnet5h_cif),
        "placement": {
            "chosen_zc_A": ref["chosen_zc_A"],
            "chosen_azim_deg": ref["chosen_azim_deg"],
            "min_dist_to_env_A": ref["min_dist_to_env_A"],
            "b_cterm_to_p113_A": ref["b_cterm_to_p113_A"],
        },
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


def parse_wt_gal3c_s1_segments(seq: str) -> dict[str, Any]:
    """Parse `N_free — hbnet5h (40 aa) — [rib] — Gal3C(113..250, 138 aa)`."""
    s = str(seq).strip().upper()
    if not s.startswith(HBNET_5H_N18_SEQ):
        raise ValueError("Sequence does not start with fixed HBNET_5H_N18_SEQ")
    if not s.endswith(GAL3C_C173S_SEQ):
        raise ValueError("Sequence does not end with fixed GAL3C_C173S_SEQ")
    stalk_len = len(HBNET_5H_N18_SEQ)
    head_start = len(s) - len(GAL3C_C173S_SEQ)
    rib_len = head_start - stalk_len
    if rib_len <= 0:
        raise ValueError(f"Empty rib segment (len={len(s)})")
    native_pro = [head_start + p for p in GAL3C_NATIVE_PRO_LOCAL_1BASED]
    fixed_idx = list(range(0, stalk_len)) + list(range(head_start, len(s)))
    return {
        "stalk_span_0based": (0, stalk_len),
        "rib_span_0based": (stalk_len, head_start),
        "head_span_0based": (head_start, len(s)),
        "rib_seq": s[stalk_len:head_start],
        "rib_len": rib_len,
        "head_only_seq": s[stalk_len:],  # rib + Gal3C (NO stalk!)
        "fixed_indices_0based": fixed_idx,
        "native_pro_positions_1based": native_pro,
    }


def check_wt_gal3c_seq_hygiene(seq: str, *, native_pro_positions_1based: Sequence[int]) -> dict[str, int]:
    s = str(seq).strip().upper()
    nat = {int(p) for p in native_pro_positions_1based}
    de_novo_pro = [i + 1 for i, aa in enumerate(s) if aa == "P" and (i + 1) not in nat]
    return {
        "n_cys": s.count("C"),
        "n_denovo_pro": len(de_novo_pro),
        "n_sequons": len(SEQUON_RE.findall(s)),
    }


def _build_c3_complex_for_candidate(
    *,
    design_struct_path: Path,
    ref: Mapping[str, Any],
    seg_info: Mapping[str, Any],
    out_cif: Path,
) -> dict[str, Any]:
    """Assemble full C3 complex (`A`, `E..P`, `B`, `C_sym`, `D_sym`) keeping exact `B` stalk/rib/head and aligning C/D."""
    cx = structure.load_structure(
        design_struct_path, target_chain="A", binder_chain="B", glycan_chain_ids=w15.A3G3F_CHAIN_IDS
    )
    b_res = _renumber_residues(w16._collect_clean_chain_residues(cx.all_chains["B"], strip_oxt=True), start=1)
    b_cas = cx.all_chains["B"].ca_coords()
    st_lo, st_hi = seg_info["stalk_span_0based"]
    r_lo, r_hi = seg_info["rib_span_0based"]
    hd_lo, hd_hi = seg_info["head_span_0based"]

    # Align Chain B onto C (Q stalk + C head) and D (R stalk + D head) while keeping C/D Gal3C heads fixed on A3G3F
    b_st_ca = b_cas[st_lo:st_hi]
    sym_chains: dict[str, list[tuple[int, str, list[tuple[str, str, np.ndarray]]]]] = {"B": b_res}
    rib_chains: dict[str, np.ndarray] = {
        "B": cx.all_chains["B"].xyz[(cx.all_chains["B"].atom_res >= r_lo) & (cx.all_chains["B"].atom_res < r_hi)]
    }
    for cid in ("C", "D"):
        target_st_ca = ref["stalk_cas"][cid]
        rot, mc, tc = structure.kabsch_align(b_st_ca, target_st_ca)
        b_aligned = fht._transform_residue_list(b_res, rot, mc, tc)
        rib_res = b_aligned[r_lo:r_hi]
        rib_chains[cid] = np.asarray(
            [xyz for _r, _c, atoms in rib_res for _el, _an, xyz in atoms],
            dtype=np.float64,
        )
        sym_chains[cid] = _renumber_residues(
            list(ref["stalks"][cid]) + list(rib_res) + list(ref["heads"][cid]),
            start=1,
        )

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
    # Check newly designed Chain B rib against full design environment (A, E..P, C_head, D_head, Q_stalk, R_stalk)
    b_rib_xyz = rib_chains["B"]
    env_parts = [cx.all_chains[c].xyz for c in ("A", "C", "D", "Q", "R") if c in cx.all_chains]
    env_parts.extend(cx.all_chains[g].xyz for g in w15.A3G3F_CHAIN_IDS if g in cx.all_chains)
    env_xyz = np.vstack(env_parts)
    clashes_b_env = int(np.sum(np.linalg.norm(b_rib_xyz[:, None, :] - env_xyz[None, :, :], axis=-1) < 2.2))

    clashes_c3_target = 0
    for cid in ("B", "C", "D"):
        r_xyz = rib_chains[cid]
        if len(r_xyz) > 0:
            clashes_c3_target += int(
                np.sum(np.linalg.norm(r_xyz[:, None, :] - target_xyz[None, :, :], axis=-1) < 2.2)
            )
    clashes_c3_inter = 0
    for c1, c2 in (("B", "C"), ("C", "D"), ("B", "D")):
        r1 = rib_chains[c1]
        if len(r1) > 0:
            clashes_c3_inter += int(
                np.sum(np.linalg.norm(r1[:, None, :] - cx_c3.all_chains[c2].xyz[None, :, :], axis=-1) < 2.2)
            )

    return {
        "c3_complex_cif": str(out_cif),
        "clashes_b_env_22A": clashes_b_env,
        "clashes_c3_target_22A": clashes_c3_target,
        "clashes_c3_inter_22A": clashes_c3_inter,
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
    """Run 0-GPU prefilter on a WT Gal-3C Strategy 1 design."""
    cx = structure.load_structure(
        struct_path, target_chain="A", binder_chain="B", glycan_chain_ids=w15.A3G3F_CHAIN_IDS
    )
    b_ch = cx.all_chains["B"]
    seq = "".join(w16.AA3_TO_1.get(str(rn).strip().upper(), "X") for rn in b_ch.resnames)
    if "X" in seq:
        raise ValueError(f"{cand_id}: non-standard residue in Chain B")

    seg_info = parse_wt_gal3c_s1_segments(seq)
    hyg = check_wt_gal3c_seq_hygiene(seq, native_pro_positions_1based=seg_info["native_pro_positions_1based"])

    cas = b_ch.ca_coords()
    ca_dists = [float(np.linalg.norm(cas[i + 1] - cas[i])) for i in range(len(cas) - 1)]
    r_lo, r_hi = seg_info["rib_span_0based"]
    hd_lo, _hd_hi = seg_info["head_span_0based"]
    rib_ca_dists = [ca_dists[idx] for idx in range(max(0, r_lo - 1), min(len(ca_dists), r_hi))]
    junc_dists = [ca_dists[idx] for idx in (r_lo - 1, r_hi - 1) if 0 <= idx < len(ca_dists)]

    ss = mg3v2._assign_residue_ss(b_ch)
    rib_idx = list(range(r_lo, r_hi))
    new_helix_frac = float(sum(1 for i in rib_idx if ss[i] == "H")) / float(max(1, len(rib_idx)))
    new_ss_frac = float(sum(1 for i in rib_idx if ss[i] in ("H", "E"))) / float(max(1, len(rib_idx)))

    head_idx = [i for i in range(hd_lo, len(seq)) if i > r_hi]
    fface_idx = [hd_lo + k for k in GAL3C_FFACE_LOCAL_IDX0]
    rib_res_atoms = [b_ch.xyz[b_ch.atom_res == i] for i in rib_idx]
    head_res_atoms = [b_ch.xyz[b_ch.atom_res == i] for i in head_idx]
    fface_res_atoms = [b_ch.xyz[b_ch.atom_res == i] for i in fface_idx if i > r_hi]

    n_pack_contacts = 0
    for ra in rib_res_atoms:
        for ha in head_res_atoms:
            if len(ra) > 0 and len(ha) > 0 and float(np.linalg.norm(ra[:, None, :] - ha[None, :, :], axis=-1).min()) <= 5.0:
                n_pack_contacts += 1

    n_fface_contacts = 0
    for ra in rib_res_atoms:
        for fa in fface_res_atoms:
            if len(ra) > 0 and len(fa) > 0 and float(np.linalg.norm(ra[:, None, :] - fa[None, :, :], axis=-1).min()) <= 5.0:
                n_fface_contacts += 1

    c3_ev = _build_c3_complex_for_candidate(
        design_struct_path=struct_path,
        ref=ref,
        seg_info=seg_info,
        out_cif=c3_out_dir / f"{cand_id}_c3.cif",
    )

    ca_min = min(rib_ca_dists) if rib_ca_dists else 0.0
    ca_max = max(rib_ca_dists) if rib_ca_dists else 99.9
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
    if c3_ev["clashes_b_env_22A"] > 0:
        reasons.append(f"clash_b_env={c3_ev['clashes_b_env_22A']}")
    if c3_ev["clashes_c3_inter_22A"] > 0:
        reasons.append(f"clash_c3_inter={c3_ev['clashes_c3_inter_22A']}")
    if new_ss_frac < 0.35:
        reasons.append(f"low_rib_ss={new_ss_frac:.2f}")
    if n_pack_contacts < 4:
        reasons.append(f"low_pack_contacts={n_pack_contacts}")

    return {
        "cand_id": cand_id,
        "bb_id": bb_id,
        "seq_source": seq_source,
        "prefilter_pass": len(reasons) == 0,
        "subunit_len": len(seq),
        "rib_seq": seg_info["rib_seq"],
        "rib_len": seg_info["rib_len"],
        "head_only_seq": seg_info["head_only_seq"],
        "n_cys": hyg["n_cys"],
        "n_denovo_pro": hyg["n_denovo_pro"],
        "n_sequons": hyg["n_sequons"],
        "mpnn_score": round(float(mpnn_score), 4) if mpnn_score is not None else "",
        "mpnn_conf": round(float(mpnn_conf), 4) if mpnn_conf is not None else "",
        "new_helix_frac": round(new_helix_frac, 3),
        "new_ss_frac": round(new_ss_frac, 3),
        "new_pack_contacts_5A": int(n_pack_contacts),
        "f_face_contacts_5A": int(n_fface_contacts),
        "ca_ca_min_A": round(ca_min, 3),
        "ca_ca_max_A": round(ca_max, 3),
        "junction_ca_ca_min_A": round(j_min, 3),
        "junction_ca_ca_max_A": round(j_max, 3),
        "clashes_b_env_22A": c3_ev["clashes_b_env_22A"],
        "clashes_c3_target_22A": c3_ev["clashes_c3_target_22A"],
        "clashes_c3_inter_22A": c3_ev["clashes_c3_inter_22A"],
        "c3_complex_cif": c3_ev["c3_complex_cif"],
        "sequence": seq,
        "reject_reasons": "; ".join(reasons),
        "stalk_span_0based": seg_info["stalk_span_0based"],
        "rib_span_0based": seg_info["rib_span_0based"],
        "head_span_0based": seg_info["head_span_0based"],
    }


def run_stage0_and_validate(manifest: Mapping[str, Any], *, out_dir: Path, force: bool = False) -> dict[str, Any]:
    done = _done_flag(out_dir, "stage0_validate")
    if done.exists() and not force:
        return json.loads(done.read_text(encoding="utf-8"))
    reports = w16.author_and_validate_wave16_rfd4_cifs(manifest["recipes"], verify_dataloader=True)
    payload = {"stage": "stage0_validate", "completed_utc": _utc_now(), "reports": reports}
    _write_json(done, payload)
    return payload


def run_stage1_rfd4(manifest: Mapping[str, Any], *, out_dir: Path, force: bool = False) -> dict[str, Any]:
    done = _done_flag(out_dir, "stage1_rfd4")
    if done.exists() and not force:
        return json.loads(done.read_text(encoding="utf-8"))
    full_env = {**os.environ, **dict(rfd4f.build_rfd4_runtime_env()), "HF_ENDPOINT": "https://hf-mirror.com"}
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
        if not cifs:
            raise RuntimeError(f"RFD4 produced 0 CIFs for {rid}")
    payload = {"stage": "stage1_rfd4", "completed_utc": _utc_now(), "counts": counts}
    _write_json(done, payload)
    return payload


def run_stage2_soluble_mpnn(
    manifest: Mapping[str, Any],
    *,
    out_dir: Path,
    n_mpnn_seqs: int = 2,
    mpnn_py: Path = fht.DEFAULT_MPNN_PY,
    mpnn_dir: Path = fht.DEFAULT_MPNN_DIR,
    sol_ckpt: Path = fht.DEFAULT_SOL_CKPT,
    sc_ckpt: Path = fht.DEFAULT_SC_CKPT,
    seed: int = 20261231,
    force: bool = False,
) -> dict[str, Any]:
    s2_dir = Path(out_dir) / "stage2_solublempnn"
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
            seg_info = parse_wt_gal3c_s1_segments(b_seq)
            fixed_str = " ".join(f"B{i + 1}" for i in seg_info["fixed_indices_0based"])
            pdb_multi[str(bb_pdb)] = ""
            fixed_multi[str(bb_pdb)] = fixed_str
            bb_meta[bb_id] = {"bb_id": bb_id, "recipe_id": rid, "bb_cif": str(bb_cif), "bb_pdb": str(bb_pdb)}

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
    s2_meta: Mapping[str, Any],
    *,
    out_dir: Path,
    wt_ref_cif: Path = DEFAULT_WT_REF_CIF,
    hbnet5h_cif: Path = DEFAULT_HBNET5H_CIF,
) -> dict[str, Any]:
    ref = extract_wt_gal3c_and_place_hbnet5h(wt_ref_cif=wt_ref_cif, hbnet5h_cif=hbnet5h_cif)
    c3_dir = Path(out_dir) / "c3_complexes"
    c3_dir.mkdir(parents=True, exist_ok=True)
    sol_out = Path(s2_meta["sol_out_dir"])
    packed_dir = sol_out / "packed"
    seqs_dir = sol_out / "seqs"

    rows: list[dict[str, Any]] = []
    for bb_id, bmeta in sorted(s2_meta["bb_meta"].items()):
        try:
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
        except Exception as exc:
            rows.append(
                {
                    "cand_id": f"{bb_id}_nat",
                    "bb_id": bb_id,
                    "seq_source": "rfd4_native",
                    "prefilter_pass": False,
                    "reject_reasons": f"eval_error:{exc}",
                }
            )

        fa_entries = fht._parse_mpnn_fasta_scores(seqs_dir / f"{bb_id}.fa")
        score_by_id = {e["id"]: e for e in fa_entries if e["id"] > 0}
        for idx_p, ppdb in enumerate(sorted(packed_dir.glob(f"{bb_id}_packed_*.pdb")), start=1):
            sc_entry = score_by_id.get(idx_p, {})
            try:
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
            except Exception as exc:
                rows.append(
                    {
                        "cand_id": f"{bb_id}_sol{idx_p:02d}",
                        "bb_id": bb_id,
                        "seq_source": "soluble_mpnn",
                        "prefilter_pass": False,
                        "reject_reasons": f"eval_error:{exc}",
                    }
                )

    rows.sort(
        key=lambda r: (
            0 if r.get("prefilter_pass") else 1,
            int(r.get("clashes_b_env_22A") or 999),
            int(r.get("clashes_c3_inter_22A") or 999),
            0 if r.get("seq_source") == "soluble_mpnn" else 1,
            -int(r.get("f_face_contacts_5A") or 0),
            -int(r.get("new_pack_contacts_5A") or 0),
            -float(r.get("mpnn_conf") or 0.0),
            int(r.get("clashes_c3_target_22A") or 999),
            str(r["cand_id"]),
        )
    )
    for rk, r in enumerate(rows, start=1):
        r["rank"] = rk

    summary_tsv = Path(out_dir) / "summary.tsv"
    _write_tsv(summary_tsv, rows, SUMMARY_TSV_FIELDS)
    n_pass = sum(1 for r in rows if r.get("prefilter_pass"))
    stats = {
        "stage": "stage3_prefilter",
        "completed_utc": _utc_now(),
        "summary_tsv": str(summary_tsv),
        "total_evaluated": len(rows),
        "n_pass": n_pass,
        "n_unique_pass_bbs": len({r["bb_id"] for r in rows if r.get("prefilter_pass")}),
    }
    _write_json(_done_flag(out_dir, "stage3_prefilter"), stats)
    _write_json(Path(out_dir) / "prefilter_details.json", {"stats": stats, "rows": rows})
    return {"stats": stats, "rows": rows}


def select_top_diverse(rows: Sequence[Mapping[str, Any]], *, k: int) -> list[dict[str, Any]]:
    """Select top `k` passing (fallback to best overall) designs, 1 per unique backbone & sequence."""
    pool = [dict(r) for r in rows if r.get("c3_complex_cif") and r.get("sequence")]
    passing = [r for r in pool if r.get("prefilter_pass")]
    ordered = passing if len(passing) >= k else (passing + [r for r in pool if not r.get("prefilter_pass")])
    chosen: list[dict[str, Any]] = []
    seen_bbs: set[str] = set()
    seen_seqs: set[str] = set()
    for r in ordered:
        if r["bb_id"] in seen_bbs or r["sequence"] in seen_seqs:
            continue
        chosen.append(r)
        seen_bbs.add(str(r["bb_id"]))
        seen_seqs.add(str(r["sequence"]))
        if len(chosen) >= k:
            return chosen
    for r in ordered:
        if r["sequence"] in seen_seqs:
            continue
        chosen.append(r)
        seen_seqs.add(str(r["sequence"]))
        if len(chosen) >= k:
            break
    return chosen


def render_top_pse_sessions(
    rows: Sequence[Mapping[str, Any]],
    *,
    out_dir: Path,
    pse_dest_dir: Path = DEFAULT_PSE_DEST_DIR,
    pymol_py: Path = fht.DEFAULT_PYMOL_PY,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Render top `top_k` WT Gal-3C Strategy 1 C3 complexes to PyMOL `.pse`."""
    top = select_top_diverse(rows, k=top_k)
    pse_work_dir = Path(out_dir) / "pse_rendered"
    pse_work_dir.mkdir(parents=True, exist_ok=True)
    Path(pse_dest_dir).mkdir(parents=True, exist_ok=True)

    render_specs: list[dict[str, Any]] = []
    for r in top:
        st_lo, st_hi = r["stalk_span_0based"]
        r_lo, r_hi = r["rib_span_0based"]
        hd_lo, hd_hi = r["head_span_0based"]
        fname = f"WT_Gal3C_S1_{r['cand_id']}.pse"
        render_specs.append(
            {
                "name": f"WT_Gal3C_S1_{r['cand_id']}",
                "cand_id": r["cand_id"],
                "cif_path": r["c3_complex_cif"],
                "pse_work": str(pse_work_dir / fname),
                "pse_dest": str(Path(pse_dest_dir) / fname),
                "stalk_range_1based": (st_lo + 1, st_hi),
                "rib_range_1based": (r_lo + 1, r_hi),
                "head_range_1based": (hd_lo + 1, hd_hi),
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
    cmd.show("cartoon", "chain A")
    cmd.color("gray75", "chain A")
    cmd.set("cartoon_transparency", 0.25, "chain A")
    cmd.show("sticks", "chain E+F+G+H+I+J+K+L+M+N+O+P")
    cmd.color("paleyellow", "chain E+F+G+H+I+J+K+L+M")
    cmd.color("brightorange", "chain N+O+P")
    cmd.color("red", "chain G")
    st_lo, st_hi = sp["stalk_range_1based"]
    cmd.select("hbnet5h_stalk", f"chain B+C+D and resi {st_lo}-{st_hi}")
    cmd.show("cartoon", "hbnet5h_stalk")
    cmd.color("aquamarine", "hbnet5h_stalk")
    hd_lo, hd_hi = sp["head_range_1based"]
    cmd.select("gal3c_heads", f"chain B+C+D and resi {hd_lo}-{hd_hi}")
    cmd.show("cartoon", "gal3c_heads")
    cmd.color("marine", "gal3c_heads")
    rb_lo, rb_hi = sp["rib_range_1based"]
    cmd.select("fface_rib", f"chain B+C+D and resi {rb_lo}-{rb_hi}")
    cmd.show("cartoon", "fface_rib")
    cmd.show("sticks", "fface_rib and not name O")
    cmd.color("magenta", "fface_rib")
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
    for old_pse in Path(pse_dest_dir).glob("*.pse"):
        old_pse.unlink()
    for sp in render_specs:
        shutil.copy2(sp["pse_work"], sp["pse_dest"])
    return render_specs


def stage_af3_jsons(
    rows: Sequence[Mapping[str, Any]],
    *,
    out_dir: Path,
    ref_af3_json: Path = DEFAULT_REF_AF3_JSON,
    gal3_msa_json: Path = w16.DEFAULT_GAL3_MSA_JSON,
    top_k: int = 6,
    holo_seeds: Sequence[int] = (101, 202),
) -> dict[str, Any]:
    """Stage Stage 1A `Apo 1x` (rib+Gal3C, NO stalk) and Stage 2 (`+ hbnet5h` `Apo 3x` & `Holo`) AF3 JSONs."""
    out_dir = Path(out_dir)
    af3_dir = out_dir / "af3_ready"
    s1_apo_dir = af3_dir / "stage1a_apo_1x"
    s2_apo3x_dir = af3_dir / "stage2_apo_3x"
    s2_holo_dir = af3_dir / "stage2_holo_n624_a3g3f"
    for d in (s1_apo_dir, s2_apo3x_dir, s2_holo_dir):
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*.json"):
            old.unlink()

    tpl = json.loads(Path(ref_af3_json).read_text(encoding="utf-8"))
    target_entry = dict(tpl["sequences"][0])
    ligand_entries = [dict(x) for x in tpl["sequences"][4:]]
    bonded_pairs = list(tpl["bondedAtomPairs"])

    raw_unpaired, _ = w14b._load_validated_unpaired_msa(
        gal3_msa_json, GAL3C_C173S_SEQ, min_homologs=w14b.MIN_GAL3_MSA_HOMOLOGS, label="gal3c_WT_S1"
    )

    selected = select_top_diverse(rows, k=top_k)
    entries: list[dict[str, Any]] = []
    for r in selected:
        cid = str(r["cand_id"])
        seq_full = str(r["sequence"])
        rib_seq = str(r["rib_seq"])
        seq_head_only = rib_seq + GAL3C_C173S_SEQ

        unp_head_only, _, _ = predictor.build_domain_insertion_msa_fields(
            raw_unpaired, GAL3C_C173S_SEQ, 0, rib_seq
        )
        unp_full, _, _ = predictor.build_domain_insertion_msa_fields(
            raw_unpaired, GAL3C_C173S_SEQ, 0, HBNET_5H_N18_SEQ + rib_seq
        )

        # Stage 1A: Apo 1x (rib + Gal3C only, NO hbnet5h stalk)
        s1_name = f"wtgal3c_s1_{cid}_headonly_apo_1x_s101"
        s1_p = s1_apo_dir / f"{s1_name}.json"
        _write_json(
            s1_p,
            {
                "name": s1_name,
                "modelSeeds": [101],
                "dialect": "alphafold3",
                "version": 1,
                "sequences": [
                    {
                        "protein": {
                            "id": "A",
                            "sequence": seq_head_only,
                            "unpairedMsa": unp_head_only,
                            "pairedMsa": "",
                            "templates": [],
                        }
                    }
                ],
            },
            indent=0,
        )

        # Stage 2: Apo 3x (+ hbnet5h)
        s2_a3_name = f"wtgal3c_s1_{cid}_hbnet5h_apo_3x_s101"
        s2_a3_p = s2_apo3x_dir / f"{s2_a3_name}.json"
        _write_json(
            s2_a3_p,
            {
                "name": s2_a3_name,
                "modelSeeds": [101],
                "dialect": "alphafold3",
                "version": 1,
                "sequences": [
                    {
                        "protein": {
                            "id": ch_id,
                            "sequence": seq_full,
                            "unpairedMsa": unp_full,
                            "pairedMsa": "",
                            "templates": [],
                        }
                    }
                    for ch_id in ("A", "B", "C")
                ],
            },
            indent=0,
        )

        # Stage 2: Holo (Sushi4+5 + A3G3F + 3x full subunit)
        holo_files: list[str] = []
        for s in holo_seeds:
            hname = f"wtgal3c_s1_{cid}_hbnet5h_pos_n624_a3g3f_s{int(s)}"
            hp = s2_holo_dir / f"{hname}.json"
            _write_json(
                hp,
                {
                    "name": hname,
                    "modelSeeds": [int(s)],
                    "dialect": "alphafold3",
                    "version": 1,
                    "sequences": [
                        target_entry,
                        *[
                            {
                                "protein": {
                                    "id": ch_id,
                                    "sequence": seq_full,
                                    "unpairedMsa": unp_full,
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
            holo_files.append(str(hp))

        entries.append(
            {
                "cand_id": cid,
                "bb_id": r["bb_id"],
                "rib_len": r["rib_len"],
                "head_only_len": len(seq_head_only),
                "full_len": len(seq_full),
                "stage1a_apo_1x_json": str(s1_p),
                "stage2_apo_3x_json": str(s2_a3_p),
                "stage2_holo_jsons": holo_files,
            }
        )

    af3_mf = {
        "staged_utc": _utc_now(),
        "n_selected": len(entries),
        "n_stage1a_apo_1x": len(entries),
        "n_stage2_apo_3x": len(entries),
        "n_stage2_holo": sum(len(x["stage2_holo_jsons"]) for x in entries),
        "candidates": entries,
    }
    _write_json(af3_dir / "af3_ready_manifest.json", af3_mf)
    return af3_mf


def enqueue_colab_jobs(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    priority_score: int = COLAB_PRIORITY_SCORE,
    gpu_waterfall: Sequence[str] = COLAB_WATERFALL,
    build_spec_fn: Callable[..., dict[str, Any]] = cpm.build_job_spec,
    enqueue_fn: Callable[..., Path] = cpm.enqueue_job,
) -> dict[str, Any]:
    """Enqueue Stage 1A Apo 1x + Stage 2 Apo 3x + Stage 2 Holo into Colab `L4`/`A100` queue."""
    out_dir = Path(out_dir)
    q_dir = Path(queue_dir)
    af3_dir = out_dir / "af3_ready"
    shards_root = out_dir / "colab_shards"
    out_colab_root = out_dir / "af3_out_colab"
    specs_dir = out_dir / "colab_queue_specs"
    for d in (shards_root, out_colab_root, specs_dir):
        d.mkdir(parents=True, exist_ok=True)

    s1a_jsons = sorted((af3_dir / "stage1a_apo_1x").glob("*.json"))
    s2a_jsons = sorted((af3_dir / "stage2_apo_3x").glob("*.json"))
    s2h_jsons = sorted((af3_dir / "stage2_holo_n624_a3g3f").glob("*.json"))
    if not s1a_jsons or not s2a_jsons or not s2h_jsons:
        raise FileNotFoundError(f"Missing staged AF3 JSONs under {af3_dir}")

    holo_s101 = [p for p in s2h_jsons if p.stem.endswith("_s101")]
    holo_s202 = [p for p in s2h_jsons if not p.stem.endswith("_s101")]

    shard_defs = [
        ("wt_gal3c_s1_stage1a_apo_s01", s1a_jsons, [256], "Arm2 WT Gal-3C S1 Stage 1A Apo 1x (rib+Gal3C)"),
        ("wt_gal3c_s1_stage2_apo3x_s01", s2a_jsons, [768], "Arm2 WT Gal-3C S1 Stage 2 Apo 3x (+hbnet5h)"),
        ("wt_gal3c_s1_stage2_holo_s01", holo_s101, [1024], "Arm2 WT Gal-3C S1 Stage 2 Holo s101 (Sushi4+A3G3F)"),
        ("wt_gal3c_s1_stage2_holo_s02", holo_s202, [1024], "Arm2 WT Gal-3C S1 Stage 2 Holo s202 (Sushi4+A3G3F)"),
    ]

    enqueued_shards: list[dict[str, Any]] = []
    for jid, jlist, bkts, label in shard_defs:
        if not jlist:
            continue
        sin = shards_root / jid
        sin.mkdir(parents=True, exist_ok=True)
        for old in sin.glob("*.json"):
            old.unlink()
        for src in jlist:
            shutil.copy2(src, sin / src.name)
        sout = out_colab_root / jid
        spec = build_spec_fn(
            job_id=jid,
            job_type="af3_validate",
            priority=int(priority_score),
            gpu_waterfall=list(gpu_waterfall),
            input_dir=sin,
            output_dir=sout,
            buckets=list(bkts),
        )
        spec["human_label"] = label
        spec["explicit_gpu_waterfall"] = True
        _write_json(specs_dir / f"{jid}.json", spec)
        pending_p = enqueue_fn(q_dir, spec, overwrite=True)
        enqueued_shards.append(
            {
                "job_id": jid,
                "n_inputs": spec["n_inputs"],
                "max_tokens": spec["max_tokens"],
                "priority": spec["priority"],
                "priority_score": spec["priority_score"],
                "gpu_waterfall": spec["gpu_waterfall"],
                "pending_json": str(pending_p),
                "output_dir": str(sout),
            }
        )

    res = {
        "enqueued_utc": _utc_now(),
        "n_shards": len(enqueued_shards),
        "total_jobs_enqueued": sum(x["n_inputs"] for x in enqueued_shards),
        "shards": enqueued_shards,
    }
    _write_json(out_dir / "colab_enqueue_manifest.json", res)
    return res


def pull_from_work_and_enqueue(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    pse_dest_dir: Path = DEFAULT_PSE_DEST_DIR,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    work_repo: str = "<DATA_ROOT>/protein-design",
) -> dict[str, Any]:
    """Pull `summary.tsv`, `.pse`s (to <CONTROL_HOST> ONLY, NO Mac rsync), and `af3_ready/` from `work`, then enqueue."""
    out_dir = Path(out_dir)
    pse_dest_dir = Path(pse_dest_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pse_dest_dir.mkdir(parents=True, exist_ok=True)
    rel_pse = pse_dest_dir.relative_to(REPO_ROOT)
    rel_out = out_dir.relative_to(REPO_ROOT)
    for c in (
        ["rsync", "-az", f"work:{work_repo}/{rel_pse}/", f"{pse_dest_dir}/"],
        ["rsync", "-az", f"work:{work_repo}/{rel_out}/summary.tsv", f"{out_dir}/"],
        ["rsync", "-az", f"work:{work_repo}/{rel_out}/af3_ready/", f"{out_dir}/af3_ready/"],
    ):
        p = subprocess.run(c, text=True, capture_output=True)
        if p.returncode != 0:
            raise RuntimeError(f"rsync failed ({c}): {p.stderr}")
    enq = enqueue_colab_jobs(out_dir=out_dir, queue_dir=queue_dir)
    return {
        "status": "PULLED_AND_ENQUEUED",
        "pse_files": sorted(str(x) for x in pse_dest_dir.glob("*.pse")),
        "enqueue": enq,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Arm 2: WT Gal-3C Strategy 1 (PRO 113 F-face rib -> hbnet5h) pipeline.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--wt-ref-cif", type=Path, default=DEFAULT_WT_REF_CIF)
    ap.add_argument("--hbnet5h-cif", type=Path, default=DEFAULT_HBNET5H_CIF)
    ap.add_argument("--ref-af3-json", type=Path, default=DEFAULT_REF_AF3_JSON)
    ap.add_argument("--pse-dest-dir", type=Path, default=DEFAULT_PSE_DEST_DIR)
    ap.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    ap.add_argument("--n-designs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--n-mpnn-seqs", type=int, default=2)
    ap.add_argument("--top-k-af3", type=int, default=6)
    ap.add_argument("--top-k-pse", type=int, default=3)
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--pull-and-enqueue", action="store_true")
    ap.add_argument("--enqueue-only", action="store_true")
    ap.add_argument("--skip-render", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.pull_and_enqueue:
        print(json.dumps(pull_from_work_and_enqueue(out_dir=args.out_dir, pse_dest_dir=args.pse_dest_dir, queue_dir=args.queue_dir), indent=2))
        return 0
    if args.enqueue_only:
        print(json.dumps(enqueue_colab_jobs(out_dir=args.out_dir, queue_dir=args.queue_dir), indent=2))
        return 0

    manifest = prepare_rfd4_inputs(
        out_dir=args.out_dir,
        wt_ref_cif=args.wt_ref_cif,
        hbnet5h_cif=args.hbnet5h_cif,
        n_designs=args.n_designs,
        batch_size=args.batch_size,
    )
    if args.prepare_only:
        print(json.dumps({"status": "PREPARED", "placement": manifest["placement"]}, indent=2))
        return 0

    s0 = run_stage0_and_validate(manifest, out_dir=args.out_dir, force=args.force)
    s1 = run_stage1_rfd4(manifest, out_dir=args.out_dir, force=args.force)
    s2 = run_stage2_soluble_mpnn(manifest, out_dir=args.out_dir, n_mpnn_seqs=args.n_mpnn_seqs, force=args.force)
    s3 = run_stage3_prefilter(s2, out_dir=args.out_dir, wt_ref_cif=args.wt_ref_cif, hbnet5h_cif=args.hbnet5h_cif)
    pse_specs: list[dict[str, Any]] = []
    if not args.skip_render:
        pse_specs = render_top_pse_sessions(s3["rows"], out_dir=args.out_dir, pse_dest_dir=args.pse_dest_dir, top_k=args.top_k_pse)
    af3_mf = stage_af3_jsons(s3["rows"], out_dir=args.out_dir, ref_af3_json=args.ref_af3_json, top_k=args.top_k_af3)
    print(
        json.dumps(
            {
                "status": "WT_GAL3C_TRIMER_S1_WORK_COMPLETE",
                "stage0_ok": list(s0["reports"].keys()),
                "stage1_counts": s1["counts"],
                "stage3_stats": s3["stats"],
                "pse_rendered": [x["pse_dest"] for x in pse_specs],
                "af3_ready": af3_mf,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
