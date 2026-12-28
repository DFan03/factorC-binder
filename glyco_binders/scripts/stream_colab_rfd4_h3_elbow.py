#!/usr/bin/env python3
"""Stream finished Colab `rfd4_colab_h3_*` fixed-head `H3` elbow shards through `SolubleMPNN` + `AF3`.

Supports ALL `HEAD_SHARD_SPECS` thick-core heads (`enqueue_colab_rfd4_mg3_div_s1_h3.py`):
  1. Discovers completed `rfd4_colab_h3_*` jobs in `pool_queue/done/` not yet streamed.
  2. On `work` (`--process-on-work`):
     - Unpacks the 16 RFD4-Proteina fixed-head `H3` elbow backbones (`0` RFD3).
     - Runs `SolubleMPNN` (`2` seqs/bb, `--omit_AA CP`, `--pack_side_chains 1`, `--temperature 0.15`),
       designing ONLY the newly diffused `H3` elbow + `G88` N-cap while keeping the proven head +
       `CCTRI_CORE_TAIL_SEQ` (`29 aa`) fixed.
     - Runs 0-GPU geometry, COM-axis `(O, u_hat)` aiming, `0 Cys / 0 de novo Pro / 0 sequon`,
       `W11-58` (`0` broken glycan bonds), and C3-symmetrized clash (`< 2.2 A`) prefilter -> `summary.tsv`.
  3. On `<CONTROL_HOST>` (`--pull-and-enqueue`):
     - Pulls `summary.tsv` and prefilter results from `work`.
     - Stages & enqueues onto Colab `["A100", "L4"]` at highest priority (`priority=450+`):
       - Stage 1A `Apo 1x` (`head + elbow`, top `8` unique BBs, `buckets=[256]`, `priority=455`).
       - Stage 2 `+ WLT7h (cctri7h_ext) / MCMC6h (cctri6h_mcmc1) / HBNet5h (hbnet_cctri_5h_n18)`
         (`Apo 3x s101`, `Apo 2x s101`, `Holo N624+A3G3F s101/s202`, top `3` unique BBs, `priority=450`),
         verifying `W11-58` glycan precheck (`0` broken bonds) on every Holo AF3 JSON before enqueueing.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shlex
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
import enqueue_colab_rfd4_mg3_div_s1_h3 as enq_h3  # noqa: E402
import enqueue_fixed_head_s1_6h7h as s1_6h7h  # noqa: E402
import enqueue_mg3v2_29_stage2 as e29  # noqa: E402
import relax_before_score as rbs  # noqa: E402
import run_fixed_head_trimer_design as fht  # noqa: E402
import run_mini_gal3_v2 as mg3v2  # noqa: E402
import run_optA_wt_upgraded_stalks as opta  # noqa: E402
import run_wave15_multivalent_s4lock as w15  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402
import score_fixed_head_stage1a_apo as s1a  # noqa: E402
import upgrade_and_promote_fixed_head_5h as up5h  # noqa: E402

RFD3_BANNED: bool = True
DEFAULT_COLAB_H3_ROOT: Path = enq_h3.DEFAULT_OUT_DIR
DEFAULT_STREAM_ROOT: Path = DEFAULT_COLAB_H3_ROOT / "streamed"
DEFAULT_QUEUE_DIR: Path = enq_h3.DEFAULT_QUEUE_DIR
DEFAULT_W16B_REF_CIF: Path = fht.DEFAULT_REF_CIF
DEFAULT_REF_AF3_JSON: Path = fht.DEFAULT_REF_AF3_JSON
DEFAULT_GAL3_MSA_JSON: Path = mg3v2.DEFAULT_GAL3_MSA_JSON
DEFAULT_MCMC6H_JSON: Path = s1_6h7h.DEFAULT_MCMC6H_STALK_JSON

DEFAULT_STAGE1A_PRIORITY: int = 455
DEFAULT_STAGE2_PRIORITY: int = 450
DEFAULT_AF3_WATERFALL: tuple[str, ...] = ("A100", "L4")
DEFAULT_APO1X_BUCKETS: tuple[int, ...] = (256,)
DEFAULT_STAGE2_APO_BUCKETS: tuple[int, ...] = (512, 768)
DEFAULT_STAGE2_HOLO_BUCKETS: tuple[int, ...] = (768, 1024)
AIM_R_RANGE_A: tuple[float, float] = (7.0, 16.0)
AIM_Z_RANGE_A: tuple[float, float] = (12.0, 26.0)

STREAM_SUMMARY_FIELDS: tuple[str, ...] = (
    "rank",
    "cand_id",
    "shard_id",
    "head_id",
    "short_id",
    "bb_id",
    "seq_source",
    "prefilter_pass",
    "subunit_len",
    "head_len",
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
    "elbow_end_r_A",
    "elbow_end_z_A",
    "elbow_to_g88_A",
    "aim_box_dist_A",
    "elbow_aim_ok",
    "clashes_new_env_22A",
    "clashes_c3_new_target_22A",
    "clashes_c3_new_inter_22A",
    "c3_junc_ca_ca_max_A",
    "w11_58_c3_broken",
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
            w.writerow({k: "" if r.get(k) is None else r.get(k) for k in fieldnames})
    return path


def _renumber_residues(
    res_list: Sequence[tuple[int, str, list[tuple[str, str, np.ndarray]]]],
    *,
    start: int = 1,
) -> list[tuple[int, str, list[tuple[str, str, np.ndarray]]]]:
    return [(int(start) + i, comp, atoms) for i, (_r, comp, atoms) in enumerate(res_list)]


def _aim_box_distance(
    r_val: float,
    z_val: float,
    *,
    r_range: tuple[float, float] = AIM_R_RANGE_A,
    z_range: tuple[float, float] = AIM_Z_RANGE_A,
) -> float:
    dr = 0.0
    if r_val < r_range[0]:
        dr = r_range[0] - r_val
    elif r_val > r_range[1]:
        dr = r_val - r_range[1]
    dz = 0.0
    if z_val < z_range[0]:
        dz = z_range[0] - z_val
    elif z_val > z_range[1]:
        dz = z_val - z_range[1]
    return float(math.hypot(dr, dz))


def get_shard_spec(shard_id: str) -> dict[str, Any]:
    """Return `HEAD_SHARD_SPECS` entry for `shard_id`."""
    for sh in enq_h3.HEAD_SHARD_SPECS:
        if str(sh["shard_id"]) == str(shard_id):
            return dict(sh)
    raise KeyError(f"Unknown rfd4_colab_h3 shard_id: {shard_id!r}")


def discover_unstreamed_done_shards(
    *,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    stream_root: Path = DEFAULT_STREAM_ROOT,
    colab_h3_root: Path = DEFAULT_COLAB_H3_ROOT,
) -> list[dict[str, Any]]:
    """Scan `pool_queue/done/` for finished `rfd4_colab_h3_*` shards not yet AF3-enqueued."""
    done_dir = Path(queue_dir) / "done"
    stream_root = Path(stream_root)
    colab_out = Path(colab_h3_root) / "colab_rfd4_out"
    discovered: list[dict[str, Any]] = []
    if not done_dir.is_dir():
        return discovered

    for jf in sorted(done_dir.glob("rfd4_colab_h3_*.json")):
        payload = json.loads(jf.read_text(encoding="utf-8"))
        sid = str(payload.get("job_id") or jf.stem)
        spec = get_shard_spec(sid)
        shard_dir = stream_root / sid
        enq_marker = shard_dir / f".done_af3_enqueued_{sid}"
        rfd4_out_dir = Path(str(payload.get("output_dir") or (colab_out / sid)))
        cifs = sorted((rfd4_out_dir / "inference_samples").glob("*/*_generated.cif"))
        discovered.append(
            {
                "shard_id": sid,
                "short_id": str(spec["short_id"]),
                "head_id": str(spec["head_id"]),
                "done_json": str(jf),
                "rfd4_out_dir": str(rfd4_out_dir),
                "n_cifs": len(cifs),
                "already_enqueued": enq_marker.is_file(),
                "stream_done": (shard_dir / f".done_stream_{sid}").is_file(),
            }
        )
    return discovered


def parse_fixed_head_h3_segments(
    seq: str,
    *,
    head_seq: str,
    label: str = "design",
) -> dict[str, Any]:
    """Parse `<head_seq> — [H3 elbow] — CC-Tri (30 aa)` and return fixed indices + native Pro."""
    s = str(seq).strip().upper()
    h = str(head_seq).strip().upper()
    if not s.startswith(h):
        raise ValueError(f"{label}: sequence does not start with fixed head_seq (len={len(h)})")
    cc_idx = s.find(fht.CCTRI_CORE_TAIL_SEQ, len(h))
    if cc_idx < 0:
        raise ValueError(f"{label}: sequence missing fixed CCTRI_CORE_TAIL_SEQ")
    cc_start = cc_idx - 1  # include G88 N-cap
    if cc_start + len(fht.CCTRI_SEQ) != len(s):
        raise ValueError(f"{label}: unexpected trailing residues after CC-Tri")
    elbow_start = len(h)
    elbow_end = cc_start
    if elbow_end <= elbow_start:
        raise ValueError(f"{label}: empty H3 elbow segment")

    head_hyg = e29.verify_mg3v2_subunit_hygiene(h, label=f"{label}_head")
    nat_pro = [int(head_hyg["nat_pro_1based"])]
    return {
        "head_len": len(h),
        "head_span_0based": (0, elbow_start),
        "elbow_span_0based": (elbow_start, elbow_end),
        "cc_span_0based": (cc_start, len(s)),
        "elbow_seq": s[elbow_start:elbow_end],
        "elbow_len": elbow_end - elbow_start,
        "head_only_seq": s[:elbow_end],
        "fixed_indices_0based": list(range(0, elbow_start)) + list(range(cc_start + 1, len(s))),
        "native_pro_positions_1based": nat_pro,
        "s36_start_idx0": int(head_hyg["s36_start_idx0"]),
    }


def verify_w11_58_structure_glycan_bonds(
    struct_path: Path,
    *,
    af3_json: Path | Mapping[str, Any] | None = None,
    max_bond_len_A: float = 2.2,
) -> dict[str, Any]:
    """Run W11-58 (`0` broken glycan covalent bonds `<= 2.2 A`) on a 3D structure CIF/PDB."""
    cx = structure.load_structure(
        struct_path, target_chain="A", binder_chain="B", glycan_chain_ids=w15.A3G3F_CHAIN_IDS
    )
    pairs = rbs._resolve_bond_pairs(struct_path, af3_json=af3_json)
    if not pairs:
        pairs = rbs._resolve_bond_pairs(struct_path, af3_json=DEFAULT_REF_AF3_JSON)
    return rbs._check_glycan_bonds_cx(cx, pairs, max_bond_len_A=max_bond_len_A)


def verify_af3_json_w11_58(
    json_path: Path,
    *,
    expected_ref_json: Path = DEFAULT_REF_AF3_JSON,
    native_pro_positions_1based: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Verify `W11-58` covalent glycan pairs, MSA hygiene, and `0 Cys / 0 de novo Pro / 0 sequon` on an AF3 JSON."""
    payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
    seqs = list(payload.get("sequences") or [])
    by_id: dict[str, tuple[str, dict[str, Any]]] = {}
    for entry in seqs:
        if "protein" in entry:
            pr = entry["protein"]
            by_id[str(pr["id"])] = ("protein", pr)
        elif "ligand" in entry:
            lg = entry["ligand"]
            by_id[str(lg["id"])] = ("ligand", lg)

    # Check protein hygiene on binder chains B, C, D (or A if apo)
    binder_ids = [cid for cid in ("B", "C", "D") if cid in by_id] or ["A"]
    for cid in binder_ids:
        kind, pr = by_id[cid]
        if kind != "protein":
            continue
        if str(pr.get("pairedMsa", "")) != "":
            raise ValueError(f"{json_path}: chain {cid} must have pairedMsa=''")
        if cid in ("B", "C", "D"):
            seq = str(pr["sequence"]).strip().upper()
            hyg = e29.verify_mg3v2_subunit_hygiene(seq, label=f"{Path(json_path).name}_{cid}")
            if native_pro_positions_1based is not None and hyg["nat_pro_1based"] not in set(native_pro_positions_1based):
                raise ValueError(f"{json_path}: unexpected native Pro pos {hyg['nat_pro_1based']}")

    # If Holo (has bondedAtomPairs / ligand chains), enforce exact W11-58 covalent schema
    is_holo = "E" in by_id or "bondedAtomPairs" in payload
    if is_holo:
        ref = json.loads(Path(expected_ref_json).read_text(encoding="utf-8"))
        ref_pairs = list(ref.get("bondedAtomPairs") or [])
        got_pairs = list(payload.get("bondedAtomPairs") or [])
        if got_pairs != ref_pairs:
            raise ValueError(
                f"{json_path}: W11-58 bondedAtomPairs mismatch (got {len(got_pairs)} vs ref {len(ref_pairs)})"
            )
        for cid in ("A", *w15.A3G3F_CHAIN_IDS):
            if cid not in by_id:
                raise ValueError(f"{json_path}: missing glyco target/ligand chain {cid}")
        for (c1, r1, a1), (c2, r2, a2) in got_pairs:
            k1, d1 = by_id[str(c1)]
            k2, d2 = by_id[str(c2)]
            if k1 == "protein":
                if not (1 <= int(r1) <= len(str(d1["sequence"]))):
                    raise ValueError(f"{json_path}: bondedAtomPair res {c1}:{r1} out of range")
                if int(r1) == 51 and str(d1["sequence"])[50] != "N":
                    raise ValueError(f"{json_path}: N624 anchor residue 51 is not N")
            elif int(r1) != 1:
                raise ValueError(f"{json_path}: ligand {c1} bonded res must be 1, got {r1}")
            if k2 == "ligand" and int(r2) != 1:
                raise ValueError(f"{json_path}: ligand {c2} bonded res must be 1, got {r2}")
            if not str(a1).strip() or not str(a2).strip():
                raise ValueError(f"{json_path}: empty atom name in bondedAtomPairs")

    return {"json": str(json_path), "is_holo": is_holo, "w11_58_json_ok": True}


def _build_c3_complex_for_head(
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

    head_len = int(seg_info["head_len"])
    e0, e1 = seg_info["elbow_span_0based"]
    cc_s, cc_e = seg_info["cc_span_0based"]
    b_anchor_idx = list(range(head_len - 10, head_len)) + list(range(cc_s, min(cc_e, cc_s + 10)))
    ref_anchor_idx = list(range(head_len - 10, head_len)) + list(
        range(head_len, min(head_len + 10, head_len + len(fht.CCTRI_SEQ)))
    )
    b_anc_xyz = b_cas[b_anchor_idx]

    # Build ca_all on ref BCD if not already attached
    sym_chains: dict[str, list[tuple[int, str, list[tuple[str, str, np.ndarray]]]]] = {}
    new_xyz_by_chain: dict[str, np.ndarray] = {}
    junc_dists: list[float] = []

    for cid in ("B", "C", "D"):
        r_data = ref["chains_bcd"][cid]
        ca_ref = np.asarray(
            [dict((an, xyz) for _, an, xyz in atoms)["CA"] for _, _, atoms in r_data["full"]],
            dtype=np.float64,
        )
        rot, mc, tc = structure.kabsch_align(b_anc_xyz, ca_ref[ref_anchor_idx])
        b_on_c = fht._transform_residue_list(b_res, rot, mc, tc)

        graft = list(b_on_c[e0 : cc_s + 1])  # elbow + G88 N-cap
        new_xyz_by_chain[cid] = np.asarray(
            [xyz for _r, _c, atoms in graft for _el, _an, xyz in atoms],
            dtype=np.float64,
        )
        assembled = _renumber_residues(
            list(r_data["head"]) + graft + list(r_data["cctri_88_117"][1:]),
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
    c3_pairs = rbs._resolve_bond_pairs(out_cif)
    cov_c3 = rbs._check_glycan_bonds_cx(cx_c3, c3_pairs, max_bond_len_A=2.2)

    target_xyz = np.vstack(
        [cx_c3.all_chains["A"].xyz] + [cx_c3.all_chains[g].xyz for g in w15.A3G3F_CHAIN_IDS if g in cx_c3.all_chains]
    )
    env_b_parts = [cx_c3.all_chains[c].xyz for c in ("A", "C", "D") if c in cx_c3.all_chains]
    env_b_parts.extend(cx_c3.all_chains[g].xyz for g in w15.A3G3F_CHAIN_IDS if g in cx_c3.all_chains)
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
        "w11_58_c3_broken": int(cov_c3["n_broken_glycan_bonds"]),
    }


def evaluate_stream_candidate(
    *,
    cand_id: str,
    shard_id: str,
    head_id: str,
    short_id: str,
    head_seq: str,
    bb_id: str,
    seq_source: str,
    struct_path: Path,
    ref: Mapping[str, Any],
    axis_ref: Mapping[str, Any],
    c3_out_dir: Path,
    mpnn_score: float | None = None,
    mpnn_conf: float | None = None,
) -> dict[str, Any]:
    """Run 0-GPU geometry, COM-axis `(O, u_hat)` aiming, hygiene, and C3 clash prefilter."""
    cx = structure.load_structure(
        struct_path, target_chain="A", binder_chain="B", glycan_chain_ids=w15.A3G3F_CHAIN_IDS
    )
    b_ch = cx.all_chains["B"]
    seq = "".join(w16.AA3_TO_1.get(str(rn).strip().upper(), "X") for rn in b_ch.resnames)
    if "X" in seq:
        raise ValueError(f"{cand_id}: non-standard residue in Chain B")

    seg_info = parse_fixed_head_h3_segments(seq, head_seq=head_seq, label=cand_id)
    hyg = fht._check_seq_hygiene(seq, native_pro_positions_1based=seg_info["native_pro_positions_1based"])

    cas = b_ch.ca_coords()
    ca_dists = [float(np.linalg.norm(cas[i + 1] - cas[i])) for i in range(len(cas) - 1)]
    e0, e1 = seg_info["elbow_span_0based"]
    junc_dists = [ca_dists[i] for i in (e0 - 1, e1 - 1) if 0 <= i < len(ca_dists)]

    # Align Chain B onto fixed w16b B reference frame before measuring COM-axis (O, u_hat) aiming
    head_len = int(seg_info["head_len"])
    cc_s, cc_e = seg_info["cc_span_0based"]
    b_anchor_idx = list(range(head_len - 10, head_len)) + list(range(cc_s, min(cc_e, cc_s + 10)))
    ref_anchor_idx = list(range(head_len - 10, head_len)) + list(
        range(head_len, min(head_len + 10, head_len + len(fht.CCTRI_SEQ)))
    )
    ca_ref_b = np.asarray(
        [dict((an, xyz) for _, an, xyz in atoms)["CA"] for _, _, atoms in ref["chains_bcd"]["B"]["full"]],
        dtype=np.float64,
    )
    rot_b, mc_b, tc_b = structure.kabsch_align(cas[b_anchor_idx], ca_ref_b[ref_anchor_idx])
    p_elbow_end = (cas[e1 - 1] - mc_b) @ rot_b + tc_b
    o_heads = np.asarray(axis_ref["o_heads"], dtype=np.float64)
    u_hat = np.asarray(axis_ref["u_hat"], dtype=np.float64)
    v_end = p_elbow_end - o_heads
    end_z = float(np.dot(v_end, u_hat))
    end_r = float(np.linalg.norm(v_end - end_z * u_hat))
    dist_g88 = float(np.linalg.norm(p_elbow_end - np.asarray(axis_ref["ref_b_g88_ca"], dtype=np.float64)))
    aim_dist = _aim_box_distance(end_r, end_z)
    aim_ok = bool(AIM_R_RANGE_A[0] <= end_r <= AIM_R_RANGE_A[1] and AIM_Z_RANGE_A[0] <= end_z <= AIM_Z_RANGE_A[1])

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

    c3_ev = _build_c3_complex_for_head(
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
    if c3_ev["w11_58_c3_broken"] > 0:
        reasons.append(f"w11_58_c3_broken={c3_ev['w11_58_c3_broken']}")
    if new_helix_frac < 0.50:
        reasons.append(f"low_h3_helix={new_helix_frac:.2f}")
    if n_pack_contacts < 4:
        reasons.append(f"low_pack_contacts={n_pack_contacts}")

    return {
        "cand_id": cand_id,
        "shard_id": shard_id,
        "head_id": head_id,
        "short_id": short_id,
        "bb_id": bb_id,
        "seq_source": seq_source,
        "prefilter_pass": len(reasons) == 0,
        "subunit_len": len(seq),
        "head_len": seg_info["head_len"],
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
        "elbow_end_r_A": round(end_r, 2),
        "elbow_end_z_A": round(end_z, 2),
        "elbow_to_g88_A": round(dist_g88, 2),
        "aim_box_dist_A": round(aim_dist, 2),
        "elbow_aim_ok": aim_ok,
        "clashes_new_env_22A": c3_ev["clashes_new_env_22A"],
        "clashes_c3_new_target_22A": c3_ev["clashes_c3_new_target_22A"],
        "clashes_c3_new_inter_22A": c3_ev["clashes_c3_new_inter_22A"],
        "c3_junc_ca_ca_max_A": c3_ev["c3_junc_ca_ca_max_A"],
        "w11_58_c3_broken": c3_ev["w11_58_c3_broken"],
        "c3_complex_cif": c3_ev["c3_complex_cif"],
        "head_only_seq": seg_info["head_only_seq"],
        "sequence": seq,
        "reject_reasons": "; ".join(reasons),
    }


def process_shard_on_work(
    shard_id: str,
    *,
    colab_h3_root: Path = DEFAULT_COLAB_H3_ROOT,
    stream_root: Path = DEFAULT_STREAM_ROOT,
    w16b_ref_cif: Path = DEFAULT_W16B_REF_CIF,
    n_mpnn_seqs: int = 2,
    mpnn_py: Path = fht.DEFAULT_MPNN_PY,
    mpnn_dir: Path = fht.DEFAULT_MPNN_DIR,
    sol_ckpt: Path = fht.DEFAULT_SOL_CKPT,
    sc_ckpt: Path = fht.DEFAULT_SC_CKPT,
    force: bool = False,
) -> dict[str, Any]:
    """Run SolubleMPNN + geometry/COM-axis/C3-clash prefilter for one completed `rfd4_colab_h3_*` shard on `work`."""
    spec = get_shard_spec(shard_id)
    short_id = str(spec["short_id"])
    head_id = str(spec["head_id"])
    holo_cif = Path(spec["holo_cif"])
    if not holo_cif.is_absolute():
        holo_cif = REPO_ROOT / holo_cif

    rfd4_out_dir = Path(colab_h3_root) / "colab_rfd4_out" / shard_id
    cifs = sorted((rfd4_out_dir / "inference_samples").glob("*/*_generated.cif"))
    if not cifs:
        raise FileNotFoundError(f"No *_generated.cif found under {rfd4_out_dir / 'inference_samples'}")

    shard_out = Path(stream_root) / shard_id
    done_marker = shard_out / f".done_stream_{shard_id}"
    if done_marker.is_file() and not force:
        return json.loads(done_marker.read_text(encoding="utf-8"))

    # Verify W11-58 on reference CIF before running
    cov_ref = verify_w11_58_structure_glycan_bonds(w16b_ref_cif)
    if int(cov_ref["n_broken_glycan_bonds"]) > 0:
        raise RuntimeError(f"Reference CIF failed W11-58 glycan bond check: {cov_ref}")

    ref = enq_h3.extract_head_w16b_fixed_reference(
        head_id=head_id, holo_cif=holo_cif, w16b_ref_cif=w16b_ref_cif
    )
    head_seq = str(ref["head_seq"])
    axis_ref = s1a._extract_w16b_axis_and_chain_b_ref(w16b_ref_cif)

    s2_dir = shard_out / "stage2_solublempnn"
    pdb_dir = s2_dir / "mpnn_pdbs"
    sol_out = s2_dir / "solublempnn_out"
    pdb_dir.mkdir(parents=True, exist_ok=True)
    sol_out.mkdir(parents=True, exist_ok=True)

    bb_meta: dict[str, dict[str, Any]] = {}
    pdb_multi: dict[str, str] = {}
    fixed_multi: dict[str, str] = {}

    for idx_c, bb_cif in enumerate(cifs, start=1):
        bb_id = f"s1_{short_id}_bb{idx_c:02d}"
        bb_pdb = pdb_dir / f"{bb_id}.pdb"
        w15.convert_rfd4_cif_to_mpnn_pdb(bb_cif, bb_pdb, design_chain="B", target_chain="A")
        cx = structure.load_structure(
            bb_cif, target_chain="A", binder_chain="B", glycan_chain_ids=w15.A3G3F_CHAIN_IDS
        )
        b_seq = "".join(w16.AA3_TO_1[str(rn).strip().upper()] for rn in cx.all_chains["B"].resnames)
        seg = parse_fixed_head_h3_segments(b_seq, head_seq=head_seq, label=bb_id)
        pdb_multi[str(bb_pdb)] = ""
        fixed_multi[str(bb_pdb)] = " ".join(f"B{i + 1}" for i in seg["fixed_indices_0based"])
        bb_meta[bb_id] = {"bb_id": bb_id, "bb_cif": str(bb_cif), "bb_pdb": str(bb_pdb)}

    mpnn_done = shard_out / ".done_mpnn"
    if (not mpnn_done.is_file() or force) and pdb_multi:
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
            str(int(spec["seed"])),
            "--pack_side_chains",
            "1",
            "--checkpoint_path_sc",
            str(sc_ckpt),
            "--number_of_packs_per_design",
            "1",
        ]
        res = subprocess.run(sol_cmd, cwd=str(mpnn_dir), text=True, capture_output=True)
        if res.returncode != 0:
            raise RuntimeError(f"SolubleMPNN failed for {shard_id}:\n{res.stdout[-2000:]}\n{res.stderr[-2000:]}")
        _write_json(mpnn_done, {"shard_id": shard_id, "completed_utc": _utc_now(), "n_bbs": len(bb_meta)})

    c3_dir = shard_out / "c3_complexes"
    c3_dir.mkdir(parents=True, exist_ok=True)
    packed_dir = sol_out / "packed"
    seqs_dir = sol_out / "seqs"

    rows: list[dict[str, Any]] = []
    for bb_id, bmeta in sorted(bb_meta.items()):
        rows.append(
            evaluate_stream_candidate(
                cand_id=f"{bb_id}_nat",
                shard_id=shard_id,
                head_id=head_id,
                short_id=short_id,
                head_seq=head_seq,
                bb_id=bb_id,
                seq_source="rfd4_native",
                struct_path=Path(bmeta["bb_cif"]),
                ref=ref,
                axis_ref=axis_ref,
                c3_out_dir=c3_dir,
            )
        )
        fa_entries = fht._parse_mpnn_fasta_scores(seqs_dir / f"{bb_id}.fa")
        score_by_id = {e["id"]: e for e in fa_entries if e["id"] > 0}
        for idx_p, ppdb in enumerate(sorted(packed_dir.glob(f"{bb_id}_packed_*.pdb")), start=1):
            sc_entry = score_by_id.get(idx_p, {})
            rows.append(
                evaluate_stream_candidate(
                    cand_id=f"{bb_id}_sol{idx_p:02d}",
                    shard_id=shard_id,
                    head_id=head_id,
                    short_id=short_id,
                    head_seq=head_seq,
                    bb_id=bb_id,
                    seq_source="soluble_mpnn",
                    struct_path=ppdb,
                    ref=ref,
                    axis_ref=axis_ref,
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
            0 if r.get("elbow_aim_ok") else 1,
            float(r.get("aim_box_dist_A") or 999.0),
            0 if r.get("seq_source") == "soluble_mpnn" else 1,
            -float(r.get("new_helix_frac") or 0.0),
            -int(r.get("new_pack_contacts_5A") or 0),
            -float(r.get("mpnn_conf") or 0.0),
            str(r["cand_id"]),
        )
    )
    for rk, r in enumerate(rows, start=1):
        r["rank"] = rk

    summary_tsv = shard_out / "summary.tsv"
    _write_tsv(summary_tsv, rows, STREAM_SUMMARY_FIELDS)
    _write_json(shard_out / "prefilter_details.json", {"rows": rows})

    passers = [r for r in rows if r.get("prefilter_pass")]
    stats = {
        "shard_id": shard_id,
        "head_id": head_id,
        "short_id": short_id,
        "completed_utc": _utc_now(),
        "n_rfd4_bbs": len(cifs),
        "total_evaluated": len(rows),
        "n_prefilter_pass": len(passers),
        "n_unique_pass_bbs": len({r["bb_id"] for r in passers}),
        "n_unique_pass_aim_ok_bbs": len({r["bb_id"] for r in passers if r.get("elbow_aim_ok")}),
        "summary_tsv": str(summary_tsv),
    }
    _write_json(done_marker, stats)
    return stats


def _select_unique_bb_top(
    rows: Sequence[Mapping[str, Any]],
    *,
    k: int,
) -> list[dict[str, Any]]:
    passing = [dict(r) for r in rows if str(r.get("prefilter_pass")).lower() == "true"]
    clean_fb = [
        dict(r)
        for r in rows
        if str(r.get("prefilter_pass")).lower() != "true"
        and int(r.get("clashes_new_env_22A") or 0) == 0
        and int(r.get("n_cys") or 0) == 0
        and int(r.get("n_denovo_pro") or 0) == 0
        and int(r.get("n_sequons") or 0) == 0
    ]
    pool = passing if len(passing) >= int(k) else (passing + clean_fb)
    chosen: list[dict[str, Any]] = []
    seen_bbs: set[str] = set()
    seen_seqs: set[str] = set()
    for r in pool:
        bb = str(r["bb_id"])
        hseq = str(r["head_only_seq"])
        if bb in seen_bbs or hseq in seen_seqs:
            continue
        chosen.append(r)
        seen_bbs.add(bb)
        seen_seqs.add(hseq)
        if len(chosen) >= int(k):
            break
    return chosen


def stage_and_enqueue_shard_af3(
    shard_id: str,
    *,
    stream_root: Path = DEFAULT_STREAM_ROOT,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    ref_af3_json: Path = DEFAULT_REF_AF3_JSON,
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
    mcmc6h_json: Path = DEFAULT_MCMC6H_JSON,
    top_k_apo: int = 8,
    top_k_stage2: int = 3,
    stage1a_priority: int = DEFAULT_STAGE1A_PRIORITY,
    stage2_priority: int = DEFAULT_STAGE2_PRIORITY,
    gpu_waterfall: Sequence[str] = DEFAULT_AF3_WATERFALL,
    holo_seeds: Sequence[int] = (101, 202),
    apo_seed: int = 101,
    enqueue: bool = True,
    build_spec_fn: Callable[..., dict[str, Any]] = cpm.build_job_spec,
    enqueue_fn: Callable[..., Path] = cpm.enqueue_job,
) -> dict[str, Any]:
    """Stage & enqueue fast Stage 1A Apo 1x + Stage 2 (`WLT7h/MCMC6h/HBNet5h`) AF3 shards on Colab."""
    spec = get_shard_spec(shard_id)
    short_id = str(spec["short_id"])
    shard_out = Path(stream_root) / shard_id
    summary_tsv = shard_out / "summary.tsv"
    if not summary_tsv.is_file():
        raise FileNotFoundError(f"Missing stream summary.tsv: {summary_tsv}")

    with summary_tsv.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))

    chosen_apo = _select_unique_bb_top(rows, k=int(top_k_apo))
    chosen_s2 = _select_unique_bb_top(rows, k=int(top_k_stage2))
    if not chosen_apo:
        raise RuntimeError(f"0 hygiene-clean candidates found in {summary_tsv}")

    q_dir = Path(queue_dir)
    af3_root = shard_out / "af3_ready"
    s1_apo_dir = af3_root / "stage1a_apo_1x"
    s2_apo3x_dir = af3_root / "stage2_apo3x"
    s2_apo2x_dir = af3_root / "stage2_apo2x"
    s2_holo_s101_dir = af3_root / "stage2_holo_s101"
    s2_holo_s202_dir = af3_root / "stage2_holo_s202"
    for d in (s1_apo_dir, s2_apo3x_dir, s2_apo2x_dir, s2_holo_s101_dir, s2_holo_s202_dir):
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*.json"):
            old.unlink()

    # 1. Stage 1A Apo 1x (top 8 unique BBs, NO stalk)
    s1_apo_jsons: list[Path] = []
    for r in chosen_apo:
        cid = str(r["cand_id"])
        hseq = str(r["head_only_seq"]).strip().upper()
        hyg = e29.verify_mg3v2_subunit_hygiene(hseq, label=f"{cid}_headonly")
        payload = mg3v2.build_v2_stage1_apo_monomer_af3_json(
            cand_id=f"{cid}_headonly",
            sequence=hseq,
            gal3_msa_json=gal3_msa_json,
            seed=int(apo_seed),
        )
        jp = _write_json(s1_apo_dir / f"{cid}_headonly_apo_1x_s{int(apo_seed)}.json", payload, indent=0)
        verify_af3_json_w11_58(jp, expected_ref_json=ref_af3_json, native_pro_positions_1based=[hyg["nat_pro_1based"]])
        s1_apo_jsons.append(jp)

    # 2. Stage 2 (+ WLT7h / MCMC6h / HBNet5h coaxial stalks on top 3 unique BBs)
    seq_7h = s1_6h7h.build_cctri7h_seq()
    seq_6h = s1_6h7h.load_cctri6h_mcmc1_seq(mcmc6h_json)
    seq_5h = str(opta.HBNET_5H_N18_SEQ).strip().upper()
    stalk_specs = (
        ("wlt7h", "cctri7h_ext", seq_7h),
        ("mcmc6h", "cctri6h_mcmc1", seq_6h),
        ("hbnet5h", "hbnet_cctri_5h_n18", seq_5h),
    )

    tpl = json.loads(Path(ref_af3_json).read_text(encoding="utf-8"))
    target_entry = dict(tpl["sequences"][0])
    ligand_entries = [dict(x) for x in tpl["sequences"][4:]]
    bonded_pairs = list(tpl["bondedAtomPairs"])

    s2_apo3x_jsons: list[Path] = []
    s2_apo2x_jsons: list[Path] = []
    s2_holo_s101_jsons: list[Path] = []
    s2_holo_s202_jsons: list[Path] = []
    s2_constructs: list[dict[str, Any]] = []

    for r in chosen_s2:
        base_cid = str(r["cand_id"])
        hseq = str(r["head_only_seq"]).strip().upper()
        for stalk_short, stalk_id, stalk_seq in stalk_specs:
            cid = f"{base_cid}_{stalk_short}"
            full_seq = f"{hseq}{stalk_seq}"
            hyg = e29.verify_mg3v2_subunit_hygiene(full_seq, label=cid)
            unp_msa = mg3v2._build_v2_block_diagonal_msa(
                full_seq=full_seq,
                s36_start_idx0=int(hyg["s36_start_idx0"]),
                gal3_msa_json=gal3_msa_json,
                mask_local_idx0=(),
            )

            a3_name = f"{cid}_apo_3x_s{int(apo_seed)}"
            a3_p = _write_json(
                s2_apo3x_dir / f"{a3_name}.json",
                up5h._build_apo_multimer_af3_json(
                    name=a3_name, seq=full_seq, unpaired_msa=unp_msa, seed=int(apo_seed), chain_ids=("A", "B", "C")
                ),
                indent=0,
            )
            verify_af3_json_w11_58(a3_p, expected_ref_json=ref_af3_json, native_pro_positions_1based=[hyg["nat_pro_1based"]])
            s2_apo3x_jsons.append(a3_p)

            a2_name = f"{cid}_apo_2x_s{int(apo_seed)}"
            a2_p = _write_json(
                s2_apo2x_dir / f"{a2_name}.json",
                up5h._build_apo_multimer_af3_json(
                    name=a2_name, seq=full_seq, unpaired_msa=unp_msa, seed=int(apo_seed), chain_ids=("A", "B")
                ),
                indent=0,
            )
            verify_af3_json_w11_58(a2_p, expected_ref_json=ref_af3_json, native_pro_positions_1based=[hyg["nat_pro_1based"]])
            s2_apo2x_jsons.append(a2_p)

            for hs in holo_seeds:
                h_name = f"{cid}_pos_n624_a3g3f_s{int(hs)}"
                dst_dir = s2_holo_s101_dir if int(hs) == int(holo_seeds[0]) else s2_holo_s202_dir
                hp = _write_json(
                    dst_dir / f"{h_name}.json",
                    up5h._build_holo_af3_json(
                        name=h_name,
                        seq=full_seq,
                        unpaired_msa=unp_msa,
                        seed=int(hs),
                        target_entry=target_entry,
                        ligand_entries=ligand_entries,
                        bonded_pairs=bonded_pairs,
                    ),
                    indent=0,
                )
                verify_af3_json_w11_58(hp, expected_ref_json=ref_af3_json, native_pro_positions_1based=[hyg["nat_pro_1based"]])
                if int(hs) == int(holo_seeds[0]):
                    s2_holo_s101_jsons.append(hp)
                else:
                    s2_holo_s202_jsons.append(hp)

            s2_constructs.append(
                {
                    "cand_id": cid,
                    "base_cand_id": base_cid,
                    "stalk_short": stalk_short,
                    "stalk_id": stalk_id,
                    "subunit_len": len(full_seq),
                    "n_cys": int(hyg["n_cys"]),
                    "n_denovo_pro": int(hyg["n_pro_de_novo"]),
                    "n_sequons": int(hyg["n_sequons"]),
                    "sequence": full_seq,
                }
            )

    shards_root = shard_out / "af3_shards"
    out_colab_root = shard_out / "af3_out_colab"
    specs_dir = shard_out / "af3_queue_specs"
    for d in (shards_root, out_colab_root, specs_dir):
        d.mkdir(parents=True, exist_ok=True)

    enqueued_shards: list[dict[str, Any]] = []

    def _enqueue_group(
        jsons: list[Path],
        *,
        prefix: str,
        chunk_size: int,
        buckets: Sequence[int],
        priority_score: int,
        label: str,
    ) -> None:
        chunks = [jsons[i : i + chunk_size] for i in range(0, len(jsons), chunk_size)]
        for idx, chunk in enumerate(chunks, start=1):
            jid = f"{prefix}_s{idx:02d}"
            shard_in = shards_root / jid
            shard_in.mkdir(parents=True, exist_ok=True)
            for old in shard_in.glob("*.json"):
                old.unlink()
            for src in chunk:
                shutil.copy2(src, shard_in / src.name)
            shard_out_dir = out_colab_root / jid
            sp = build_spec_fn(
                job_id=jid,
                job_type="af3_validate",
                priority=int(priority_score),
                gpu_waterfall=list(gpu_waterfall),
                input_dir=shard_in,
                output_dir=shard_out_dir,
                buckets=[int(b) for b in buckets],
            )
            sp["human_label"] = label
            sp["explicit_gpu_waterfall"] = True
            _write_json(specs_dir / f"{jid}.json", sp)
            pending_p = enqueue_fn(q_dir, sp, overwrite=True) if enqueue else None
            enqueued_shards.append(
                {
                    "job_id": sp["job_id"],
                    "n_inputs": sp["n_inputs"],
                    "max_tokens": sp["max_tokens"],
                    "buckets": sp["buckets"],
                    "priority": sp["priority"],
                    "priority_score": sp["priority_score"],
                    "gpu_waterfall": sp["gpu_waterfall"],
                    "inputs": [p.name for p in chunk],
                    "pending_json": str(pending_p) if pending_p is not None else None,
                    "output_dir": str(shard_out_dir),
                    "enqueued": pending_p is not None,
                }
            )

    _enqueue_group(
        s1_apo_jsons,
        prefix=f"h3s1_{short_id}_s1a_apo1x",
        chunk_size=8,
        buckets=DEFAULT_APO1X_BUCKETS,
        priority_score=int(stage1a_priority),
        label=f"{short_id} H3 Elbow Stage 1A Apo 1x (NO stalk)",
    )
    _enqueue_group(
        s2_apo3x_jsons,
        prefix=f"h3s1_{short_id}_s2_apo3x",
        chunk_size=5,
        buckets=DEFAULT_STAGE2_APO_BUCKETS,
        priority_score=int(stage2_priority),
        label=f"{short_id} H3 Elbow Stage 2 Apo 3x (WLT7h/MCMC6h/HBNet5h)",
    )
    _enqueue_group(
        s2_apo2x_jsons,
        prefix=f"h3s1_{short_id}_s2_apo2x",
        chunk_size=5,
        buckets=DEFAULT_STAGE2_APO_BUCKETS,
        priority_score=int(stage2_priority),
        label=f"{short_id} H3 Elbow Stage 2 Apo 2x (WLT7h/MCMC6h/HBNet5h)",
    )
    _enqueue_group(
        s2_holo_s101_jsons,
        prefix=f"h3s1_{short_id}_s2_holo_s101",
        chunk_size=3,
        buckets=DEFAULT_STAGE2_HOLO_BUCKETS,
        priority_score=int(stage2_priority),
        label=f"{short_id} H3 Elbow Stage 2 Holo N624+A3G3F s101 (WLT7h/MCMC6h/HBNet5h)",
    )
    _enqueue_group(
        s2_holo_s202_jsons,
        prefix=f"h3s1_{short_id}_s2_holo_s202",
        chunk_size=3,
        buckets=DEFAULT_STAGE2_HOLO_BUCKETS,
        priority_score=int(stage2_priority),
        label=f"{short_id} H3 Elbow Stage 2 Holo N624+A3G3F s202 (WLT7h/MCMC6h/HBNet5h)",
    )

    manifest = {
        "enqueued_utc": _utc_now(),
        "shard_id": shard_id,
        "short_id": short_id,
        "head_id": str(spec["head_id"]),
        "w11_58_all_jsons_verified": True,
        "stage1a_apo_cand_ids": [r["cand_id"] for r in chosen_apo],
        "stage2_base_cand_ids": [r["cand_id"] for r in chosen_s2],
        "n_stage2_constructs": len(s2_constructs),
        "n_af3_shards": len(enqueued_shards),
        "stage1a_priority": int(stage1a_priority),
        "stage2_priority": int(stage2_priority),
        "gpu_waterfall": list(gpu_waterfall),
        "enqueued_to_pending": bool(enqueue and enqueued_shards),
        "shards": enqueued_shards,
    }
    _write_json(shard_out / "af3_enqueue_manifest.json", manifest)
    if enqueue:
        _write_json(shard_out / f".done_af3_enqueued_{shard_id}", manifest)
    return manifest


def run_remote_on_work_and_enqueue(
    shard_ids: Sequence[str],
    *,
    colab_h3_root: Path = DEFAULT_COLAB_H3_ROOT,
    stream_root: Path = DEFAULT_STREAM_ROOT,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    top_k_apo: int = 8,
    top_k_stage2: int = 3,
    stage1a_priority: int = DEFAULT_STAGE1A_PRIORITY,
    stage2_priority: int = DEFAULT_STAGE2_PRIORITY,
    force: bool = False,
    work_host: str = "work",
    work_repo: str = "<DATA_ROOT>/protein-design",
) -> dict[str, Any]:
    """Sync shard CIFs + scripts to `work`, run SolubleMPNN + prefilter on `work`, pull & enqueue AF3."""
    colab_h3_root = Path(colab_h3_root).resolve()
    stream_root = Path(stream_root).resolve()
    rel_h3 = colab_h3_root.relative_to(REPO_ROOT)
    rel_stream = stream_root.relative_to(REPO_ROOT)
    work_h3 = f"{work_repo}/{rel_h3}"
    work_stream = f"{work_repo}/{rel_stream}"

    # 1. Sync scripts + ref + shard RFD4 outputs + head holo CIFs to work
    sync_scripts = [
        _THIS_FILE,
        GLYCO_SCRIPTS_DIR / "enqueue_colab_rfd4_mg3_div_s1_h3.py",
        GLYCO_SCRIPTS_DIR / "enqueue_fixed_head_s1_6h7h.py",
        GLYCO_SCRIPTS_DIR / "enqueue_mg3v2_29_stage2.py",
        GLYCO_SCRIPTS_DIR / "run_mg3v2_29_fixed_head_s1.py",
        GLYCO_SCRIPTS_DIR / "score_fixed_head_stage1a_apo.py",
        GLYCO_SCRIPTS_DIR / "upgrade_and_promote_fixed_head_5h.py",
        GLYCO_SCRIPTS_DIR / "run_fixed_head_trimer_design.py",
        GLYCO_SCRIPTS_DIR / "relax_before_score.py",
    ]
    subprocess.run(
        ["rsync", "-az", *[str(p) for p in sync_scripts], f"{work_host}:{work_repo}/glyco_binders/scripts/"],
        check=True,
    )

    for sid in shard_ids:
        spec = get_shard_spec(sid)
        hcif = Path(spec["holo_cif"])
        rel_hcif = hcif.relative_to(REPO_ROOT)
        subprocess.run(
            ["ssh", "-o", "BatchMode=yes", work_host, f"mkdir -p {shlex.quote(f'{work_repo}/{rel_hcif.parent}')} {shlex.quote(f'{work_h3}/colab_rfd4_out/{sid}')}"],
            check=True,
        )
        subprocess.run(
            ["rsync", "-az", str(hcif), f"{work_host}:{work_repo}/{rel_hcif}"],
            check=True,
        )
        subprocess.run(
            [
                "rsync",
                "-az",
                "--exclude=*.tar.gz",
                f"{colab_h3_root}/colab_rfd4_out/{sid}/",
                f"{work_host}:{work_h3}/colab_rfd4_out/{sid}/",
            ],
            check=True,
        )

    # 2. Run SolubleMPNN + 0-GPU prefilter on work
    sids_arg = " ".join(shlex.quote(s) for s in shard_ids)
    force_flag = "--force" if force else ""
    remote_cmd = (
        f"cd {shlex.quote(work_repo)} && <DATA_ROOT>/miniforge3/envs/afhall/bin/python "
        f"glyco_binders/scripts/{_THIS_FILE.name} --process-on-work --shard-ids {sids_arg} {force_flag}"
    )
    proc = subprocess.run(["ssh", "-o", "BatchMode=yes", work_host, remote_cmd], text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"work processing failed:\n{proc.stdout}\n{proc.stderr}")

    # 3. Pull summary.tsv / prefilter_details.json / .done_stream_* back to <CONTROL_HOST> & enqueue AF3
    results: dict[str, Any] = {}
    for sid in shard_ids:
        local_sh = stream_root / sid
        local_sh.mkdir(parents=True, exist_ok=True)
        for fname in ("summary.tsv", "prefilter_details.json", f".done_stream_{sid}"):
            subprocess.run(
                ["rsync", "-az", f"{work_host}:{work_stream}/{sid}/{fname}", f"{local_sh}/"],
                check=True,
            )
        stats = json.loads((local_sh / f".done_stream_{sid}").read_text(encoding="utf-8"))
        enq = stage_and_enqueue_shard_af3(
            sid,
            stream_root=stream_root,
            queue_dir=queue_dir,
            top_k_apo=top_k_apo,
            top_k_stage2=top_k_stage2,
            stage1a_priority=stage1a_priority,
            stage2_priority=stage2_priority,
            enqueue=True,
        )
        results[sid] = {"work_stats": stats, "af3_enqueue": enq}
    return results


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stream finished Colab RFD4 H3 elbow shards through SolubleMPNN + AF3.")
    ap.add_argument("--colab-h3-root", type=Path, default=DEFAULT_COLAB_H3_ROOT)
    ap.add_argument("--stream-root", type=Path, default=DEFAULT_STREAM_ROOT)
    ap.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    ap.add_argument("--shard-ids", nargs="+", default=None)
    ap.add_argument("--discover-only", action="store_true")
    ap.add_argument("--process-on-work", action="store_true")
    ap.add_argument("--pull-and-enqueue", action="store_true")
    ap.add_argument("--enqueue-only", action="store_true")
    ap.add_argument("--top-k-apo", type=int, default=8)
    ap.add_argument("--top-k-stage2", type=int, default=3)
    ap.add_argument("--stage1a-priority", type=int, default=DEFAULT_STAGE1A_PRIORITY)
    ap.add_argument("--stage2-priority", type=int, default=DEFAULT_STAGE2_PRIORITY)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.discover_only:
        disc = discover_unstreamed_done_shards(
            queue_dir=args.queue_dir, stream_root=args.stream_root, colab_h3_root=args.colab_h3_root
        )
        print(json.dumps({"done_shards": disc}, indent=2))
        return 0

    target_sids = list(args.shard_ids) if args.shard_ids else [
        d["shard_id"]
        for d in discover_unstreamed_done_shards(
            queue_dir=args.queue_dir, stream_root=args.stream_root, colab_h3_root=args.colab_h3_root
        )
        if not d["already_enqueued"] or args.force
    ]
    if not target_sids:
        print(json.dumps({"status": "NO_UNSTREAMED_DONE_SHARDS"}))
        return 0

    if args.process_on_work:
        out = {
            sid: process_shard_on_work(
                sid,
                colab_h3_root=args.colab_h3_root,
                stream_root=args.stream_root,
                force=args.force,
            )
            for sid in target_sids
        }
        print(json.dumps({"status": "WORK_STREAM_COMPLETE", "shards": out}, indent=2))
        return 0

    if args.enqueue_only:
        out = {
            sid: stage_and_enqueue_shard_af3(
                sid,
                stream_root=args.stream_root,
                queue_dir=args.queue_dir,
                top_k_apo=args.top_k_apo,
                top_k_stage2=args.top_k_stage2,
                stage1a_priority=args.stage1a_priority,
                stage2_priority=args.stage2_priority,
                enqueue=True,
            )
            for sid in target_sids
        }
        print(json.dumps({"status": "AF3_ENQUEUED", "shards": out}, indent=2))
        return 0

    if args.pull_and_enqueue:
        out = run_remote_on_work_and_enqueue(
            target_sids,
            colab_h3_root=args.colab_h3_root,
            stream_root=args.stream_root,
            queue_dir=args.queue_dir,
            top_k_apo=args.top_k_apo,
            top_k_stage2=args.top_k_stage2,
            stage1a_priority=args.stage1a_priority,
            stage2_priority=args.stage2_priority,
            force=args.force,
        )
        print(json.dumps({"status": "STREAMED_AND_ENQUEUED", "shards": out}, indent=2))
        return 0

    ap.error("Specify one of --discover-only, --process-on-work, --enqueue-only, or --pull-and-enqueue")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
