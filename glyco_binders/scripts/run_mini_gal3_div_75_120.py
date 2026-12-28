#!/usr/bin/env python3
"""3-Size-Bin RFD4-Proteina Diversity Wave for Mini-Gal3 (`75–120 aa`, `N=48`).

Freezes the intact `1KJL 144–187` (`C173S`, `R144/N174/K176/W181`) `S3–S6` beta-sheet motif
aligned onto `w16b` (`104_m01`) in its bound `Sushi 4+5 + A3G3F` pose + coaxial `CC-Tri` target
context (`Q, R, S`), and generates `48` backbones across 3 size bins:
  - `bin1_75_88`  (`75–88 aa`,  `16` backbones — ultra-compact 2-helix cores)
  - `bin2_89_104` (`89–104 aa`, `16` backbones — medium 2–3 helix cores)
  - `bin3_105_120`(`105–120 aa`,`16` backbones — thick 3-helix hydrophobic cores)

Streams each size bin immediately through `SolubleMPNN` (`0 Cys / 0 de novo Pro / 0 sequon`) ->
0-GPU prefilter (`0` clashes, core packing, exit geometry) -> Stage 1A `Apo 1x` AF3 shards
enqueued onto Colab `L4`/`A100` (`priority="normal"`, `priority_score=160`).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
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
import run_fixed_head_trimer_design as fht  # noqa: E402
import run_mini_gal3_v2 as mg3v2  # noqa: E402
import run_wave12_track3_rfd4_ca2_fixed as rfd4f  # noqa: E402
import run_wave15_multivalent_s4lock as w15  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402

RFD3_BANNED: bool = True
RFD4_VERSION: str = "v0.0.3"
DEFAULT_OUT_DIR: Path = REPO_ROOT / "glyco_binders" / "runs" / "mini_gal3_div_75_120"
DEFAULT_REF_CIF: Path = fht.DEFAULT_REF_CIF
DEFAULT_1KJL_PDB: Path = mg3v2.DEFAULT_1KJL_PDB
DEFAULT_GAL3_MSA_JSON: Path = mg3v2.DEFAULT_GAL3_MSA_JSON
DEFAULT_QUEUE_DIR: Path = REPO_ROOT / "glyco_binders" / "runs" / "wave15_multivalent_s4lock" / "pool_queue"

COLAB_WATERFALL: tuple[str, ...] = ("L4", "A100")
COLAB_PRIORITY_SCORE: int = 160

SIZE_BINS: dict[str, dict[str, Any]] = {
    "bin1_75_88": {
        "bin_id": "bin1_75_88",
        "label": "75-88 aa ultra-compact 2-helix cores",
        "n_range": [15, 22],
        "c_range": [16, 22],
        "len_range": [75, 88],
        "n_designs": 16,
        "batch_size": 4,
        "seed": 20261241,
    },
    "bin2_89_104": {
        "bin_id": "bin2_89_104",
        "label": "89-104 aa medium 2-3 helix cores",
        "n_range": [20, 28],
        "c_range": [25, 32],
        "len_range": [89, 104],
        "n_designs": 16,
        "batch_size": 4,
        "seed": 20261242,
    },
    "bin3_105_120": {
        "bin_id": "bin3_105_120",
        "label": "105-120 aa thick 3-helix cores",
        "n_range": [25, 36],
        "c_range": [36, 40],
        "len_range": [105, 120],
        "n_designs": 16,
        "batch_size": 4,
        "seed": 20261243,
    },
}

SUMMARY_TSV_FIELDS: tuple[str, ...] = (
    "rank",
    "cand_id",
    "bin_id",
    "bb_id",
    "seq_source",
    "prefilter_pass",
    "packing_pass",
    "seq_len",
    "n_cys",
    "n_denovo_pro",
    "n_sequons",
    "mpnn_score",
    "mpnn_conf",
    "n_backing_helices",
    "designed_ss_frac",
    "helix_frac_designed",
    "rg_norm",
    "n_buried_hyd_core",
    "hyd_core_frac",
    "sheet_to_helix_hyd_contacts",
    "exposed_hyd_patch_frac",
    "c_term_to_g88_A",
    "ca_ca_min_A",
    "ca_ca_max_A",
    "clashes_env_22A",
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


def extract_w16b_aligned_motif_and_context(
    *,
    ref_cif: Path = DEFAULT_REF_CIF,
    pdb_1kjl: Path = DEFAULT_1KJL_PDB,
) -> dict[str, Any]:
    """Extract `1KJL 144..187` aligned onto `w16b` `B[19:62]` inside `Sushi 4+5 + A3G3F + C/D motifs + CC-Tri`."""
    cx = structure.load_structure(
        ref_cif, target_chain="A", binder_chain="B", glycan_chain_ids=w15.A3G3F_CHAIN_IDS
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

    motif = mg3v2.extract_1kjl_v2_motif_and_gal(pdb_1kjl=pdb_1kjl, include_leaving_o1=False)
    ref_b_43_ca = cx.all_chains["B"].ca_coords()[19:62]
    rot, mc, tc = structure.kabsch_align(motif["ca_xyz"][1:], ref_b_43_ca)
    motif_b_aligned = w16._transform_residues(motif["residues"], rot, mc, tc, renumber_from=1)

    c_motif = fht._collect_chain_res(cx.all_chains["C"], lo_1based=20, hi_1based=62, renumber_from=1)
    d_motif = fht._collect_chain_res(cx.all_chains["D"], lo_1based=20, hi_1based=62, renumber_from=1)
    cc_q = fht._collect_chain_res(cx.all_chains["B"], lo_1based=88, hi_1based=117, renumber_from=1)
    cc_r = fht._collect_chain_res(cx.all_chains["C"], lo_1based=88, hi_1based=117, renumber_from=1)
    cc_s = fht._collect_chain_res(cx.all_chains["D"], lo_1based=88, hi_1based=117, renumber_from=1)

    g88_ca = np.asarray(cx.all_chains["B"].ca_coords()[87], dtype=np.float64)
    return {
        "ref_cif": str(ref_cif),
        "chain_a": a_res,
        "glycan_chains": gly_chains,
        "motif_b": motif_b_aligned,
        "motif_c": c_motif,
        "motif_d": d_motif,
        "cc_q": cc_q,
        "cc_r": cc_r,
        "cc_s": cc_s,
        "g88_ca": g88_ca,
    }


def prepare_bin_rfd4_inputs(
    bin_id: str,
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    ref_cif: Path = DEFAULT_REF_CIF,
    pdb_1kjl: Path = DEFAULT_1KJL_PDB,
    n_designs: int | None = None,
    batch_size: int | None = None,
    rfd4_gen: Path = w16.DEFAULT_RFD4_GEN,
    gpu_lock_path: Path | None = w16.DEFAULT_GPU_LOCK_PATH,
) -> dict[str, Any]:
    """Prepare raw CIF, AtomWorks author script, YAML spec, and RFD4 command for one size bin."""
    if bin_id not in SIZE_BINS:
        raise KeyError(f"Unknown bin_id {bin_id!r}; expected one of {list(SIZE_BINS)}")
    spec = SIZE_BINS[bin_id]
    n_des = int(n_designs if n_designs is not None else spec["n_designs"])
    bs = max(1, min(int(batch_size if batch_size is not None else spec["batch_size"]), n_des))

    out_dir = Path(out_dir)
    rfd4_in_dir = out_dir / "stage0_rfd4_inputs"
    rfd4_in_dir.mkdir(parents=True, exist_ok=True)
    ctx = extract_w16b_aligned_motif_and_context(ref_cif=ref_cif, pdb_1kjl=pdb_1kjl)

    raw_cif = rfd4_in_dir / f"raw_{bin_id}.cif"
    ann_cif = rfd4_in_dir / f"ann_{bin_id}.cif"
    author_py = rfd4_in_dir / f"author_{bin_id}.py"
    spec_yaml = rfd4_in_dir / f"spec_{bin_id}.yaml"
    cmd_json = rfd4_in_dir / f"rfd4_cmd_{bin_id}.json"

    raw_meta = w16._write_raw_wave16_cif(
        raw_cif,
        protein_chains=[
            ("A", ctx["chain_a"]),
            ("B", ctx["motif_b"]),
            ("C", ctx["motif_c"]),
            ("D", ctx["motif_d"]),
            ("Q", ctx["cc_q"]),
            ("R", ctx["cc_r"]),
            ("S", ctx["cc_s"]),
        ],
        ligand_chains=ctx["glycan_chains"],
        include_a3g3f_struct_conn=True,
        glycan_anchor_chain="A",
        glycan_anchor_resid=599,
    )

    # Insert C-term after 44 FIRST, then N-term before 1 so label_seq_ids stay valid
    exp_segs = [
        {
            "new_chain": False,
            "anchor_chain": "B",
            "anchor_resid": mg3v2.GAL3_V2_LEN,
            "insert_before": False,
            "seg_min": int(spec["c_range"][0]),
            "seg_max": int(spec["c_range"][1]),
            "force_helix": True,
        },
        {
            "new_chain": False,
            "anchor_chain": "B",
            "anchor_resid": 1,
            "insert_before": True,
            "seg_min": int(spec["n_range"][0]),
            "seg_max": int(spec["n_range"][1]),
            "force_helix": True,
        },
    ]
    author_py.write_text(
        w16.build_wave16_atomworks_author_script(
            raw_cif=raw_cif,
            out_annotated_cif=ann_cif,
            expandable_segments=exp_segs,
            hotspots_chain_a_seq_resids=(),
            cath_by_chain={"B": "3.30.70"},
            forbid_cys_pro_on_expandable=True,
        ),
        encoding="utf-8",
    )
    spec_yaml.write_text(f"{bin_id}:\n  input: {ann_cif}\n  input_as_annotated_cif: true\n", encoding="utf-8")

    rfd4_out = out_dir / "stage1_rfd4_out" / bin_id
    rfd4_cmd = w16.build_wave16_rfd4_generate_cmd(
        spec_yaml=spec_yaml,
        out_dir=rfd4_out,
        run_name=bin_id,
        n_designs=n_des,
        batch_size=bs,
        seed=int(spec["seed"]),
        rfd4_gen=rfd4_gen,
        gpu_lock_path=gpu_lock_path,
    )
    if any("rfd3" in str(tok).lower() for tok in rfd4_cmd):
        raise RuntimeError(f"RFD3 is permanently banned: {rfd4_cmd}")

    _write_json(
        cmd_json,
        {
            "bin_id": bin_id,
            "generator": "RFD4-Proteina",
            "rfd4_version": RFD4_VERSION,
            "rfd3_banned": True,
            "n_designs": n_des,
            "batch_size": bs,
            "seed": int(spec["seed"]),
            "cmd": rfd4_cmd,
            "env": rfd4f.build_rfd4_runtime_env(),
        },
    )
    rec = {
        **spec,
        "n_designs": n_des,
        "batch_size": bs,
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
    _write_json(out_dir / f"recipe_{bin_id}.json", rec)
    return rec


def prepare_all_bins(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    ref_cif: Path = DEFAULT_REF_CIF,
    pdb_1kjl: Path = DEFAULT_1KJL_PDB,
    n_per_bin: int | None = None,
    batch_size: int | None = None,
) -> dict[str, dict[str, Any]]:
    return {
        bid: prepare_bin_rfd4_inputs(
            bid, out_dir=out_dir, ref_cif=ref_cif, pdb_1kjl=pdb_1kjl, n_designs=n_per_bin, batch_size=batch_size
        )
        for bid in SIZE_BINS
    }


def evaluate_div_candidate(
    *,
    cand_id: str,
    bin_id: str,
    bb_id: str,
    seq_source: str,
    struct_path: Path,
    g88_ca: np.ndarray,
    pdb_1kjl: Path = DEFAULT_1KJL_PDB,
    mpnn_score: float | None = None,
    mpnn_conf: float | None = None,
) -> dict[str, Any]:
    """Run 0-GPU prefilter (hygiene, size bin, CA-CA, clashes vs bound env, packing) on one candidate."""
    cx = structure.load_structure(
        struct_path, target_chain="A", binder_chain="B", glycan_chain_ids=w15.A3G3F_CHAIN_IDS
    )
    b_ch = cx.all_chains["B"]
    seq = "".join(w16.AA3_TO_1.get(str(rn).strip().upper(), "X") for rn in b_ch.resnames)
    lo_len, hi_len = SIZE_BINS[bin_id]["len_range"]

    reasons: list[str] = []
    hyg = {"n_cys": seq.count("C"), "n_pro_de_novo": -1, "n_sequons": -1}
    try:
        meta = mg3v2.verify_v2_wt_motif_in_seq(seq, label=cand_id)
        hyg = meta["hygiene"]
    except Exception as exc:
        reasons.append(f"motif_or_hygiene:{exc}")

    if not (int(lo_len) <= len(seq) <= int(hi_len)):
        reasons.append(f"len={len(seq)}!=[{lo_len},{hi_len}]")

    cas = b_ch.ca_coords()
    ca_dists = [float(np.linalg.norm(cas[i + 1] - cas[i])) for i in range(len(cas) - 1)]
    ca_min = min(ca_dists) if ca_dists else 0.0
    ca_max = max(ca_dists) if ca_dists else 99.9
    if ca_min < 3.5 or ca_max > 4.1:
        reasons.append(f"ca_ca={ca_min:.2f}..{ca_max:.2f}")

    c_term_to_g88 = float(np.linalg.norm(cas[-1] - np.asarray(g88_ca, dtype=np.float64))) if len(cas) else 99.9

    # Clash check of newly designed N/C residues against full bound environment (A, E..P, C, D, Q, R, S)
    s36_idx0 = seq.find(mg3v2.GAL3_V2_WT_C173S_SEQ)
    if s36_idx0 >= 0:
        des_mask = (b_ch.atom_res < s36_idx0) | (b_ch.atom_res >= s36_idx0 + mg3v2.GAL3_V2_LEN)
        b_check_xyz = b_ch.xyz[des_mask]
    else:
        b_check_xyz = b_ch.xyz
    env_parts = [cx.all_chains[c].xyz for c in ("A", "C", "D", "Q", "R", "S") if c in cx.all_chains]
    env_parts.extend(cx.all_chains[g].xyz for g in w15.A3G3F_CHAIN_IDS if g in cx.all_chains)
    clashes_env = 0
    if env_parts and len(b_check_xyz) > 0:
        env_xyz = np.vstack(env_parts)
        clashes_env = int(np.sum(np.linalg.norm(b_check_xyz[:, None, :] - env_xyz[None, :, :], axis=-1) < 2.2))
    if clashes_env > 0:
        reasons.append(f"clash_env={clashes_env}")

    pack: dict[str, Any] = {}
    try:
        pack = mg3v2.evaluate_v2_stage1_packing(struct_path, chain_id="B", pdb_1kjl=pdb_1kjl)
    except Exception as exc:
        pack = {"packing_pass": False, "reject_reasons": [f"pack_err:{exc}"]}

    if not pack.get("packing_pass"):
        # Soft-flag packing reasons; hard prefilter requires hygiene + len + ca_ca + 0 clash + >=2 helices
        n_bh = int(pack.get("n_backing_helices") or 0)
        ss_f = float(pack.get("designed_ss_frac") or 0.0)
        if n_bh < 2:
            reasons.append(f"n_backing_helices={n_bh}<2")
        if ss_f < 0.55:
            reasons.append(f"designed_ss_frac={ss_f:.2f}<0.55")

    return {
        "cand_id": cand_id,
        "bin_id": bin_id,
        "bb_id": bb_id,
        "seq_source": seq_source,
        "prefilter_pass": len(reasons) == 0,
        "packing_pass": bool(pack.get("packing_pass")),
        "seq_len": len(seq),
        "n_cys": hyg.get("n_cys", 0),
        "n_denovo_pro": hyg.get("n_pro_de_novo", 0),
        "n_sequons": hyg.get("n_sequons", 0),
        "mpnn_score": round(float(mpnn_score), 4) if mpnn_score is not None else "",
        "mpnn_conf": round(float(mpnn_conf), 4) if mpnn_conf is not None else "",
        "n_backing_helices": pack.get("n_backing_helices", 0),
        "designed_ss_frac": pack.get("designed_ss_frac", 0.0),
        "helix_frac_designed": pack.get("helix_frac_designed", 0.0),
        "rg_norm": pack.get("rg_norm", 0.0),
        "n_buried_hyd_core": pack.get("n_buried_hyd_core", 0),
        "hyd_core_frac": pack.get("hyd_core_frac", 0.0),
        "sheet_to_helix_hyd_contacts": pack.get("sheet_to_helix_hyd_contacts", 0),
        "exposed_hyd_patch_frac": pack.get("exposed_hyd_patch_frac", 0.0),
        "c_term_to_g88_A": round(c_term_to_g88, 2),
        "ca_ca_min_A": round(ca_min, 3),
        "ca_ca_max_A": round(ca_max, 3),
        "clashes_env_22A": clashes_env,
        "sequence": seq,
        "reject_reasons": "; ".join(reasons + list(pack.get("reject_reasons") or [])),
    }


def run_bin_on_work(
    bin_id: str,
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    ref_cif: Path = DEFAULT_REF_CIF,
    pdb_1kjl: Path = DEFAULT_1KJL_PDB,
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
    n_designs: int | None = None,
    batch_size: int | None = None,
    n_mpnn_seqs: int = 2,
    max_af3_per_bin: int = 16,
    mpnn_py: Path = fht.DEFAULT_MPNN_PY,
    mpnn_dir: Path = fht.DEFAULT_MPNN_DIR,
    sol_ckpt: Path = fht.DEFAULT_SOL_CKPT,
    sc_ckpt: Path = fht.DEFAULT_SC_CKPT,
    force: bool = False,
) -> dict[str, Any]:
    """Run Stage 0 validate -> RFD4 -> SolubleMPNN -> 0-GPU prefilter -> Stage 1A Apo 1x staging for one bin."""
    out_dir = Path(out_dir)
    rec = prepare_bin_rfd4_inputs(
        bin_id, out_dir=out_dir, ref_cif=ref_cif, pdb_1kjl=pdb_1kjl, n_designs=n_designs, batch_size=batch_size
    )
    bin_dir = out_dir / "bins" / bin_id
    bin_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stage 0 validate
    s0_done = bin_dir / ".done_validate"
    if not s0_done.exists() or force:
        rep = w16.author_and_validate_wave16_rfd4_cifs({bin_id: rec}, verify_dataloader=True)
        _write_json(s0_done, {"bin_id": bin_id, "completed_utc": _utc_now(), "reports": rep})

    # 2. RFD4-Proteina
    rfd4_out = Path(rec["rfd4_out_dir"])
    r_done = rfd4_out / ".done_rfd4"
    if not r_done.exists() or force:
        if rfd4_out.exists() and force:
            shutil.rmtree(rfd4_out)
        rfd4_out.mkdir(parents=True, exist_ok=True)
        full_env = {**os.environ, **dict(rfd4f.build_rfd4_runtime_env()), "HF_ENDPOINT": "https://hf-mirror.com"}
        full_env.pop("CUDA_VISIBLE_DEVICES", None)
        proc = subprocess.run(rec["rfd4_cmd"], env=full_env, text=True, capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(f"RFD4 failed for {bin_id}:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
        _write_json(r_done, {"bin_id": bin_id, "completed_utc": _utc_now()})

    cifs = sorted((rfd4_out / "inference_samples").glob("*/*_generated.cif"))
    if not cifs:
        raise RuntimeError(f"RFD4 produced 0 CIFs for {bin_id}")

    # 3. SolubleMPNN
    s2_dir = bin_dir / "solublempnn"
    pdb_dir = s2_dir / "mpnn_pdbs"
    sol_out = s2_dir / "solublempnn_out"
    pdb_dir.mkdir(parents=True, exist_ok=True)
    sol_out.mkdir(parents=True, exist_ok=True)

    pdb_multi: dict[str, str] = {}
    fixed_multi: dict[str, str] = {}
    bb_meta: dict[str, dict[str, Any]] = {}
    for idx_c, bb_cif in enumerate(cifs, start=1):
        bb_id = f"{bin_id}_bb{idx_c:02d}"
        bb_pdb = pdb_dir / f"{bb_id}.pdb"
        w15.convert_rfd4_cif_to_mpnn_pdb(bb_cif, bb_pdb, design_chain="B", target_chain="A")
        cx = structure.load_structure(bb_cif, target_chain="A", binder_chain="B", glycan_chain_ids=w15.A3G3F_CHAIN_IDS)
        b_seq = "".join(w16.AA3_TO_1[str(rn).strip().upper()] for rn in cx.all_chains["B"].resnames)
        s36_idx0 = b_seq.find(mg3v2.GAL3_V2_WT_C173S_SEQ)
        if s36_idx0 < 0:
            continue
        fixed_idx = range(s36_idx0, s36_idx0 + mg3v2.GAL3_V2_LEN)
        pdb_multi[str(bb_pdb)] = ""
        fixed_multi[str(bb_pdb)] = " ".join(f"B{i + 1}" for i in fixed_idx)
        bb_meta[bb_id] = {"bb_id": bb_id, "bb_cif": str(bb_cif), "bb_pdb": str(bb_pdb)}

    s2_done = bin_dir / ".done_mpnn"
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
            str(int(rec["seed"])),
            "--pack_side_chains",
            "1",
            "--checkpoint_path_sc",
            str(sc_ckpt),
            "--number_of_packs_per_design",
            "1",
        ]
        res = subprocess.run(sol_cmd, cwd=str(mpnn_dir), text=True, capture_output=True)
        if res.returncode != 0:
            raise RuntimeError(f"SolubleMPNN failed for {bin_id}:\n{res.stdout[-2000:]}\n{res.stderr[-2000:]}")
        _write_json(s2_done, {"bin_id": bin_id, "completed_utc": _utc_now(), "n_bbs": len(bb_meta)})

    # 4. 0-GPU Prefilter (native + SolubleMPNN)
    ctx = extract_w16b_aligned_motif_and_context(ref_cif=ref_cif, pdb_1kjl=pdb_1kjl)
    g88_ca = ctx["g88_ca"]
    packed_dir = sol_out / "packed"
    seqs_dir = sol_out / "seqs"

    rows: list[dict[str, Any]] = []
    for bb_id, bmeta in sorted(bb_meta.items()):
        rows.append(
            evaluate_div_candidate(
                cand_id=f"{bb_id}_nat",
                bin_id=bin_id,
                bb_id=bb_id,
                seq_source="rfd4_native",
                struct_path=Path(bmeta["bb_cif"]),
                g88_ca=g88_ca,
                pdb_1kjl=pdb_1kjl,
            )
        )
        fa_entries = fht._parse_mpnn_fasta_scores(seqs_dir / f"{bb_id}.fa")
        score_by_id = {e["id"]: e for e in fa_entries if e["id"] > 0}
        for idx_p, ppdb in enumerate(sorted(packed_dir.glob(f"{bb_id}_packed_*.pdb")), start=1):
            sc_entry = score_by_id.get(idx_p, {})
            rows.append(
                evaluate_div_candidate(
                    cand_id=f"{bb_id}_sol{idx_p:02d}",
                    bin_id=bin_id,
                    bb_id=bb_id,
                    seq_source="soluble_mpnn",
                    struct_path=ppdb,
                    g88_ca=g88_ca,
                    pdb_1kjl=pdb_1kjl,
                    mpnn_score=sc_entry.get("score"),
                    mpnn_conf=sc_entry.get("conf"),
                )
            )

    rows.sort(
        key=lambda r: (
            0 if r.get("prefilter_pass") else 1,
            0 if r.get("packing_pass") else 1,
            0 if r.get("seq_source") == "soluble_mpnn" else 1,
            -int(r.get("sheet_to_helix_hyd_contacts") or 0),
            -float(r.get("hyd_core_frac") or 0.0),
            -float(r.get("mpnn_conf") or 0.0),
            str(r["cand_id"]),
        )
    )
    for rk, r in enumerate(rows, start=1):
        r["rank"] = rk

    _write_tsv(bin_dir / "summary.tsv", rows, SUMMARY_TSV_FIELDS)

    # 5. Stage Stage 1A Apo 1x AF3 JSONs (1 best per unique passing backbone, up to max_af3_per_bin)
    af3_in_dir = out_dir / "af3_ready" / bin_id
    af3_in_dir.mkdir(parents=True, exist_ok=True)
    for old in af3_in_dir.glob("*.json"):
        old.unlink()

    passing = [r for r in rows if r.get("prefilter_pass")]
    pool = passing if len(passing) >= 4 else (passing + [r for r in rows if not r.get("prefilter_pass") and r.get("n_cys", 1) == 0 and r.get("n_denovo_pro", 1) == 0 and r.get("n_sequons", 1) == 0])
    chosen: list[dict[str, Any]] = []
    seen_bbs: set[str] = set()
    seen_seqs: set[str] = set()
    for r in pool:
        if r["bb_id"] in seen_bbs or r["sequence"] in seen_seqs:
            continue
        chosen.append(r)
        seen_bbs.add(str(r["bb_id"]))
        seen_seqs.add(str(r["sequence"]))
        if len(chosen) >= int(max_af3_per_bin):
            break

    staged_files: list[str] = []
    for r in chosen:
        payload = mg3v2.build_v2_stage1_apo_monomer_af3_json(
            cand_id=r["cand_id"],
            sequence=r["sequence"],
            gal3_msa_json=gal3_msa_json,
            seed=101,
        )
        jp = _write_json(af3_in_dir / f"{r['cand_id']}_apo_1x_s101.json", payload, indent=0)
        staged_files.append(str(jp))

    summary_meta = {
        "bin_id": bin_id,
        "completed_utc": _utc_now(),
        "n_rfd4_bbs": len(cifs),
        "total_evaluated": len(rows),
        "n_prefilter_pass": len(passing),
        "n_packing_pass": sum(1 for r in rows if r.get("packing_pass")),
        "n_unique_pass_bbs": len({r["bb_id"] for r in passing}),
        "n_staged_stage1a_apo": len(staged_files),
        "staged_files": staged_files,
    }
    _write_json(bin_dir / ".done_bin", summary_meta)
    return summary_meta


def enqueue_bin_stage1a_apo(
    bin_id: str,
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    priority_score: int = COLAB_PRIORITY_SCORE,
    gpu_waterfall: Sequence[str] = COLAB_WATERFALL,
    build_spec_fn: Callable[..., dict[str, Any]] = cpm.build_job_spec,
    enqueue_fn: Callable[..., Path] = cpm.enqueue_job,
) -> dict[str, Any]:
    """Enqueue one size bin's Stage 1A Apo 1x AF3 JSONs to Colab `L4`/`A100` (`priority_score=160`)."""
    out_dir = Path(out_dir)
    q_dir = Path(queue_dir)
    af3_in_dir = out_dir / "af3_ready" / bin_id
    jsons = sorted(af3_in_dir.glob("*.json"))
    if not jsons:
        raise FileNotFoundError(f"No Stage 1A Apo JSONs staged for {bin_id} in {af3_in_dir}")

    jid = f"mg3_div_{bin_id}_apo1x_s01"
    shard_in = out_dir / "stage1a_apo_shards" / jid
    shard_out = out_dir / "stage1a_apo_af3_out_colab" / jid
    specs_dir = out_dir / "stage1a_apo_queue_specs"
    specs_dir.mkdir(parents=True, exist_ok=True)
    shard_in.mkdir(parents=True, exist_ok=True)
    for old in shard_in.glob("*.json"):
        old.unlink()
    for src in jsons:
        shutil.copy2(src, shard_in / src.name)

    spec = build_spec_fn(
        job_id=jid,
        job_type="af3_validate",
        priority=int(priority_score),
        gpu_waterfall=list(gpu_waterfall),
        input_dir=shard_in,
        output_dir=shard_out,
        buckets=[256],
    )
    spec["human_label"] = f"Mini-Gal3 Diversity ({SIZE_BINS[bin_id]['label']}) Stage 1A Apo 1x"
    spec["explicit_gpu_waterfall"] = True
    _write_json(specs_dir / f"{jid}.json", spec)
    pending_p = enqueue_fn(q_dir, spec, overwrite=True)
    return {
        "bin_id": bin_id,
        "job_id": jid,
        "n_inputs": spec["n_inputs"],
        "priority": spec["priority"],
        "priority_score": spec["priority_score"],
        "gpu_waterfall": spec["gpu_waterfall"],
        "pending_json": str(pending_p),
        "output_dir": str(shard_out),
    }


def pull_bin_from_work_and_enqueue(
    bin_id: str,
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    work_repo: str = "<DATA_ROOT>/protein-design",
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    rel_out = out_dir.relative_to(REPO_ROOT)
    (out_dir / "bins" / bin_id).mkdir(parents=True, exist_ok=True)
    (out_dir / "af3_ready" / bin_id).mkdir(parents=True, exist_ok=True)
    for src_sub, dst_sub in (
        (f"bins/{bin_id}/summary.tsv", f"bins/{bin_id}/"),
        (f"bins/{bin_id}/.done_bin", f"bins/{bin_id}/"),
        (f"af3_ready/{bin_id}/", f"af3_ready/{bin_id}/"),
    ):
        c = ["rsync", "-az", f"work:{work_repo}/{rel_out}/{src_sub}", f"{out_dir}/{dst_sub}"]
        p = subprocess.run(c, text=True, capture_output=True)
        if p.returncode != 0:
            raise RuntimeError(f"rsync failed ({c}): {p.stderr}")
    return enqueue_bin_stage1a_apo(bin_id, out_dir=out_dir, queue_dir=queue_dir)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Mini-Gal3 3-Size-Bin (75-120 aa) RFD4 Diversity Wave.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--ref-cif", type=Path, default=DEFAULT_REF_CIF)
    ap.add_argument("--pdb-1kjl", type=Path, default=DEFAULT_1KJL_PDB)
    ap.add_argument("--gal3-msa-json", type=Path, default=DEFAULT_GAL3_MSA_JSON)
    ap.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    ap.add_argument("--bins", nargs="+", default=list(SIZE_BINS.keys()))
    ap.add_argument("--n-per-bin", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--pull-and-enqueue", action="store_true")
    ap.add_argument("--enqueue-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.pull_and_enqueue:
        out = [pull_bin_from_work_and_enqueue(b, out_dir=args.out_dir, queue_dir=args.queue_dir) for b in args.bins]
        print(json.dumps({"status": "PULLED_AND_ENQUEUED", "bins": out}, indent=2))
        return 0
    if args.enqueue_only:
        out = [enqueue_bin_stage1a_apo(b, out_dir=args.out_dir, queue_dir=args.queue_dir) for b in args.bins]
        print(json.dumps({"status": "ENQUEUED", "bins": out}, indent=2))
        return 0
    if args.prepare_only:
        recs = {
            b: prepare_bin_rfd4_inputs(
                b, out_dir=args.out_dir, ref_cif=args.ref_cif, pdb_1kjl=args.pdb_1kjl, n_designs=args.n_per_bin, batch_size=args.batch_size
            )
            for b in args.bins
        }
        print(json.dumps({"status": "PREPARED", "bins": list(recs.keys())}, indent=2))
        return 0

    results = [
        run_bin_on_work(
            b,
            out_dir=args.out_dir,
            ref_cif=args.ref_cif,
            pdb_1kjl=args.pdb_1kjl,
            gal3_msa_json=args.gal3_msa_json,
            n_designs=args.n_per_bin,
            batch_size=args.batch_size,
            force=args.force,
        )
        for b in args.bins
    ]
    print(json.dumps({"status": "MINI_GAL3_DIV_WORK_COMPLETE", "bins": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
