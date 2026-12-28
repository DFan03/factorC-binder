#!/usr/bin/env python3
"""Stage, validate on `work`, and enqueue Strategy 1 Fixed-Head `RFD4-Proteina` `H3` Elbow Colab shards.

Bridges top `hydrophobic_core_audit.tsv` thick-core `Mini-Gal3` Stage-1B winners (`#1..#7, #10`)
from each head's C-terminus onto the coaxial `CC-Tri` base (`G88`) in the exact `w16b`
`Sushi 4 + A3G3F`-bound frame, ordered strictly descending by `priority_score` (thickest core first):
  1. `#1`  `rfd4_colab_h3_v2_46_l2_1_sol01` (`123 aa`, 28 buried / 454 contacts, `16–24 aa`, score 360)
  2. `#2`  `rfd4_colab_h3_v2_29_l1_1_sol01` (`118 aa`, 27 buried / 395 contacts, `12–18 aa`, score 350)
  3. `#3`  `rfd4_colab_h3_v2_19_nat`       (`120 aa`, 28 buried / 393 contacts, `16–24 aa`, score 340)
  4. `#4`  `rfd4_colab_h3_bin3_bb08_sol01` (`108 aa`, 26 buried / 291 contacts, `10–14 aa`, score 330)
  5. `#5`  `rfd4_colab_h3_s02_13_sol02`    (`104 aa`, 21 buried / 222 contacts, `10–14 aa`, score 320)
  6. `#6`  `rfd4_colab_h3_bin2_bb13_sol02` (`101 aa`, 17 buried / 289 contacts, `10–14 aa`, score 315)
  7. `#7`  `rfd4_colab_h3_bin2_bb11_sol02` (`104 aa`, 18 buried / 248 contacts, `10–14 aa`, score 310)
  8. `#10` `rfd4_colab_h3_s01_15_sol01`    (`90 aa`,  13 buried / 205 contacts, `10–14 aa`, score 290)

Enqueues `job_type="rfd4"` shards (`N=16` backbones each, rigid helix elbow, `0 Cys / 0 de novo Pro`)
into `glyco_binders/runs/wave15_multivalent_s4lock/pool_queue/pending/` at `priority="high"`
with `gpu_waterfall=["L4", "A100"]`.
"""
from __future__ import annotations

import argparse
import json
import shlex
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
import run_wave15_multivalent_s4lock as w15  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402

RFD3_BANNED: bool = True
RFD4_VERSION: str = "v0.0.3"
ELBOW_MIN_LEN: int = 10
ELBOW_MAX_LEN: int = 14
DEFAULT_N_DESIGNS: int = 16
DEFAULT_PRIORITY_SCORE: int = 320
DEFAULT_MAX_TOKENS: int = 750
DEFAULT_WATERFALL: tuple[str, ...] = ("L4", "A100")

DEFAULT_OUT_DIR: Path = (
    REPO_ROOT / "glyco_binders" / "runs" / "mini_gal3_div_75_120" / "s1_h3_elbow_colab"
)
DEFAULT_QUEUE_DIR: Path = (
    REPO_ROOT / "glyco_binders" / "runs" / "wave15_multivalent_s4lock" / "pool_queue"
)
DEFAULT_W16B_REF_CIF: Path = fht.DEFAULT_REF_CIF

DIV_RUN_ROOT: Path = REPO_ROOT / "glyco_binders" / "runs" / "mini_gal3_div_75_120"
V2_PILOT_RUN_ROOT: Path = REPO_ROOT / "glyco_binders" / "runs" / "mini_gal3_v2_pilot"

HEAD_SHARD_SPECS: tuple[dict[str, Any], ...] = (
    {
        "rank": 1,
        "shard_id": "rfd4_colab_h3_v2_46_l2_1_sol01",
        "head_id": "v2_split_nc_3h_46_l2_1_sol01",
        "short_id": "v2_46_l2_1_sol01",
        "holo_cif": (
            V2_PILOT_RUN_ROOT
            / "stage1b_holo3x"
            / "stage1b_holo3x_af3_out_colab"
            / "mg3v2_w1_stage1b_holo3x_s01"
            / "val_af3"
            / "v2_split_nc_3h_46_l2_1_sol01_holo_3x_n624_a3g3f_s202"
            / "seed-202_sample-1"
            / "model_relaxed.cif"
        ),
        "elbow_min": 16,
        "elbow_max": 24,
        "priority_score": 360,
        "n_designs": DEFAULT_N_DESIGNS,
        "seed": 20261305,
    },
    {
        "rank": 2,
        "shard_id": "rfd4_colab_h3_v2_29_l1_1_sol01",
        "head_id": "v2_split_nc_3h_29_l1_1_sol01",
        "short_id": "v2_29_l1_1_sol01",
        "holo_cif": (
            V2_PILOT_RUN_ROOT
            / "stage1b_holo3x"
            / "stage1b_holo3x_af3_out_colab"
            / "mg3v2_w1_stage1b_holo3x_s01"
            / "val_af3"
            / "v2_split_nc_3h_29_l1_1_sol01_holo_3x_n624_a3g3f_s101"
            / "seed-101_sample-0"
            / "model_relaxed.cif"
        ),
        "elbow_min": 12,
        "elbow_max": 18,
        "priority_score": 350,
        "n_designs": DEFAULT_N_DESIGNS,
        "seed": 20261306,
    },
    {
        "rank": 3,
        "shard_id": "rfd4_colab_h3_v2_19_nat",
        "head_id": "v2_split_nc_3h_19_nat",
        "short_id": "v2_19_nat",
        "holo_cif": (
            V2_PILOT_RUN_ROOT
            / "stage1b_holo3x"
            / "stage1b_holo3x_af3_out_colab"
            / "mg3v2_w1_stage1b_holo3x_s01"
            / "val_af3"
            / "v2_split_nc_3h_19_nat_holo_3x_n624_a3g3f_s202"
            / "seed-202_sample-4"
            / "model_relaxed.cif"
        ),
        "elbow_min": 16,
        "elbow_max": 24,
        "priority_score": 340,
        "n_designs": DEFAULT_N_DESIGNS,
        "seed": 20261307,
    },
    {
        "rank": 4,
        "shard_id": "rfd4_colab_h3_bin3_bb08_sol01",
        "head_id": "bin3_105_120_bb08_sol01",
        "short_id": "bin3_bb08_sol01",
        "holo_cif": (
            DIV_RUN_ROOT
            / "stage1b_holo3x_af3_out_colab"
            / "mg3_div_s1b_w2_s02"
            / "val_af3"
            / "bin3_105_120_bb08_sol01_holo_3x_n624_a3g3f_s101"
            / "seed-101_sample-0"
            / "model_relaxed.cif"
        ),
        "elbow_min": 10,
        "elbow_max": 14,
        "priority_score": 330,
        "n_designs": DEFAULT_N_DESIGNS,
        "seed": 20261304,
    },
    {
        "rank": 5,
        "shard_id": "rfd4_colab_h3_s02_13_sol02",
        "head_id": "rfd4_colab_mg3_75_120_s02_13_sol02",
        "short_id": "s02_13_sol02",
        "holo_cif": (
            DIV_RUN_ROOT
            / "colab_rfd4_stage1"
            / "stage1b_holo3x_af3_out_colab"
            / "mg3_div_colab_s1b_w1_s01"
            / "val_af3"
            / "rfd4_colab_mg3_75_120_s02_13_sol02_holo_3x_n624_a3g3f_s101"
            / "seed-101_sample-1"
            / "model_relaxed.cif"
        ),
        "elbow_min": 10,
        "elbow_max": 14,
        "priority_score": 320,
        "n_designs": DEFAULT_N_DESIGNS,
        "seed": 20261301,
    },
    {
        "rank": 6,
        "shard_id": "rfd4_colab_h3_bin2_bb13_sol02",
        "head_id": "bin2_89_104_bb13_sol02",
        "short_id": "bin2_bb13_sol02",
        "holo_cif": (
            DIV_RUN_ROOT
            / "stage1b_holo3x_af3_out_colab"
            / "mg3_div_s1b_w1_s01"
            / "val_af3"
            / "bin2_89_104_bb13_sol02_holo_3x_n624_a3g3f_s101"
            / "seed-101_sample-2"
            / "model_relaxed.cif"
        ),
        "elbow_min": 10,
        "elbow_max": 14,
        "priority_score": 315,
        "n_designs": DEFAULT_N_DESIGNS,
        "seed": 20261308,
    },
    {
        "rank": 7,
        "shard_id": "rfd4_colab_h3_bin2_bb11_sol02",
        "head_id": "bin2_89_104_bb11_sol02",
        "short_id": "bin2_bb11_sol02",
        "holo_cif": (
            DIV_RUN_ROOT
            / "stage1b_holo3x_af3_out_colab"
            / "mg3_div_s1b_w1_s01"
            / "val_af3"
            / "bin2_89_104_bb11_sol02_holo_3x_n624_a3g3f_s101"
            / "seed-101_sample-0"
            / "model_relaxed.cif"
        ),
        "elbow_min": 10,
        "elbow_max": 14,
        "priority_score": 310,
        "n_designs": DEFAULT_N_DESIGNS,
        "seed": 20261303,
    },
    {
        "rank": 10,
        "shard_id": "rfd4_colab_h3_s01_15_sol01",
        "head_id": "rfd4_colab_mg3_75_90_s01_15_sol01",
        "short_id": "s01_15_sol01",
        "holo_cif": (
            DIV_RUN_ROOT
            / "colab_rfd4_stage1"
            / "stage1b_holo3x_af3_out_colab"
            / "mg3_div_colab_s1b_w1_s03"
            / "val_af3"
            / "rfd4_colab_mg3_75_90_s01_15_sol01_holo_3x_n624_a3g3f_s101"
            / "seed-101_sample-0"
            / "model_relaxed.cif"
        ),
        "elbow_min": 10,
        "elbow_max": 14,
        "priority_score": 290,
        "n_designs": DEFAULT_N_DESIGNS,
        "seed": 20261302,
    },
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    return path


def _renumber_residues(
    res_list: Sequence[tuple[int, str, list[tuple[str, str, np.ndarray]]]],
    *,
    start: int = 1,
) -> list[tuple[int, str, list[tuple[str, str, np.ndarray]]]]:
    return [(int(start) + i, comp, atoms) for i, (_r, comp, atoms) in enumerate(res_list)]


def extract_head_w16b_fixed_reference(
    *,
    head_id: str,
    holo_cif: Path,
    w16b_ref_cif: Path = DEFAULT_W16B_REF_CIF,
    w_ref: Mapping[str, Any] | None = None,
    cx_w: Any | None = None,
) -> dict[str, Any]:
    """Align Stage-1B head (`B, C, D`) onto `w16b` bound `S3–S6` (`1KJL 145..187`) inside `A + E..P + CC-Tri`."""
    holo_cif = Path(holo_cif)
    if not holo_cif.is_file():
        raise FileNotFoundError(f"Missing Stage-1B holo CIF for {head_id}: {holo_cif}")

    cx_head = structure.load_structure(
        holo_cif, target_chain="A", binder_chain="B", glycan_chain_ids=w15.A3G3F_CHAIN_IDS
    )
    ref_w = dict(w_ref) if w_ref is not None else fht.extract_w16b_fixed_reference(w16b_ref_cif)
    ref_cx = cx_w if cx_w is not None else structure.load_structure(
        w16b_ref_cif, target_chain="A", binder_chain="B", glycan_chain_ids=w15.A3G3F_CHAIN_IDS
    )

    seq_by_chain: dict[str, str] = {}
    chains_bcd: dict[str, dict[str, Any]] = {}
    cterm_to_g88_A: dict[str, float] = {}
    s36_rmsd_A: dict[str, float] = {}

    for cid in ("B", "C", "D"):
        ch = cx_head.all_chains[cid]
        seq = "".join(w16.AA3_TO_1[str(rn).strip().upper()] for rn in ch.resnames)
        seq_by_chain[cid] = seq
        if cid != "B" and seq != seq_by_chain["B"]:
            raise ValueError(f"Head {head_id} chain {cid} sequence mismatch vs chain B")

        hyg = e29.verify_mg3v2_subunit_hygiene(seq, label=f"{head_id}_{cid}")
        if not hyg["hygiene_ok"]:
            raise ValueError(f"Head {head_id} failed 0/0/0 hygiene: {hyg}")
        s36_idx0 = int(hyg["s36_start_idx0"])

        ca_head = ch.ca_coords()
        ref_s36_ca = ref_cx.all_chains[cid].ca_coords()[19:62]  # 1KJL 145..187
        rot, mc, tc = structure.kabsch_align(
            ca_head[s36_idx0 + 1 : s36_idx0 + mg3v2.GAL3_V2_LEN], ref_s36_ca
        )
        aligned_s36 = (ca_head[s36_idx0 + 1 : s36_idx0 + mg3v2.GAL3_V2_LEN] - mc) @ rot + tc
        s36_rmsd_A[cid] = round(
            float(np.sqrt(np.mean(np.sum((aligned_s36 - ref_s36_ca) ** 2, axis=1)))), 3
        )

        raw_res = fht._collect_chain_res(ch, lo_1based=1, hi_1based=len(seq), renumber_from=1)
        head_aligned = fht._transform_residue_list(raw_res, rot, mc, tc)
        cterm_ca = (ca_head[-1] - mc) @ rot + tc
        g88_ca = ref_cx.all_chains[cid].ca_coords()[87]
        cterm_to_g88_A[cid] = round(float(np.linalg.norm(cterm_ca - g88_ca)), 3)

        cctri_res = list(ref_w["chains_bcd"][cid]["cctri_88_117"])
        full_res = _renumber_residues(list(head_aligned) + cctri_res, start=1)
        chains_bcd[cid] = {
            "head": head_aligned,
            "cctri_88_117": cctri_res,
            "full": full_res,
        }

    return {
        "head_id": head_id,
        "head_seq": seq_by_chain["B"],
        "head_len": len(seq_by_chain["B"]),
        "holo_cif": str(holo_cif),
        "w16b_ref_cif": str(w16b_ref_cif),
        "chain_a": ref_w["chain_a"],
        "glycan_chains": ref_w["glycan_chains"],
        "chains_bcd": chains_bcd,
        "cterm_to_g88_A": cterm_to_g88_A,
        "s36_rmsd_A": s36_rmsd_A,
    }


def stage_h3_elbow_shard_sources(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    w16b_ref_cif: Path = DEFAULT_W16B_REF_CIF,
    shard_specs: Sequence[Mapping[str, Any]] = HEAD_SHARD_SPECS,
    work_repo: str = "<DATA_ROOT>/protein-design",
) -> list[dict[str, Any]]:
    """Build raw CIFs, work AtomWorks author scripts, and Colab/work YAML specs for all 4 Strategy-1 shards."""
    out_dir = Path(out_dir)
    build_dir = out_dir / "build"
    inputs_root = out_dir / "colab_rfd4_inputs"
    build_dir.mkdir(parents=True, exist_ok=True)
    inputs_root.mkdir(parents=True, exist_ok=True)

    w_ref = fht.extract_w16b_fixed_reference(w16b_ref_cif)
    cx_w = structure.load_structure(
        w16b_ref_cif, target_chain="A", binder_chain="B", glycan_chain_ids=w15.A3G3F_CHAIN_IDS
    )
    if out_dir.is_relative_to(REPO_ROOT):
        work_out_dir = Path(work_repo) / out_dir.relative_to(REPO_ROOT)
    else:
        work_out_dir = out_dir

    staged: list[dict[str, Any]] = []
    for sh in shard_specs:
        sid = str(sh["shard_id"])
        hid = str(sh["head_id"])
        in_dir = inputs_root / sid
        in_dir.mkdir(parents=True, exist_ok=True)

        ref = extract_head_w16b_fixed_reference(
            head_id=hid,
            holo_cif=Path(sh["holo_cif"]),
            w16b_ref_cif=w16b_ref_cif,
            w_ref=w_ref,
            cx_w=cx_w,
        )

        raw_local = build_dir / f"raw_{sid}.cif"
        author_local = build_dir / f"author_{sid}.py"
        spec_work_local = build_dir / f"spec_work_{sid}.yaml"
        ann_local = in_dir / f"ann_{sid}.cif"
        spec_colab_local = in_dir / f"spec_{sid}.yaml"

        raw_work = work_out_dir / "build" / f"raw_{sid}.cif"
        ann_work = work_out_dir / "colab_rfd4_inputs" / sid / f"ann_{sid}.cif"
        spec_work_remote = work_out_dir / "build" / f"spec_work_{sid}.yaml"

        raw_meta = w16._write_raw_wave16_cif(
            raw_local,
            protein_chains=[
                ("A", ref["chain_a"]),
                ("B", ref["chains_bcd"]["B"]["full"]),
                ("C", ref["chains_bcd"]["C"]["head"]),
                ("D", ref["chains_bcd"]["D"]["head"]),
                ("Q", ref["chains_bcd"]["C"]["cctri_88_117"]),
                ("R", ref["chains_bcd"]["D"]["cctri_88_117"]),
            ],
            ligand_chains=ref["glycan_chains"],
            include_a3g3f_struct_conn=True,
            glycan_anchor_chain="A",
            glycan_anchor_resid=599,
        )

        elbow_min = int(sh.get("elbow_min", ELBOW_MIN_LEN))
        elbow_max = int(sh.get("elbow_max", ELBOW_MAX_LEN))
        exp_segs = [
            {
                "new_chain": False,
                "anchor_chain": "B",
                "anchor_resid": int(ref["head_len"]),
                "insert_before": False,
                "seg_min": elbow_min,
                "seg_max": elbow_max,
                "force_helix": True,
            }
        ]
        author_local.write_text(
            w16.build_wave16_atomworks_author_script(
                raw_cif=raw_work,
                out_annotated_cif=ann_work,
                expandable_segments=exp_segs,
                hotspots_chain_a_seq_resids=(),
                cath_by_chain=None,
                forbid_cys_pro_on_expandable=True,
            ),
            encoding="utf-8",
        )
        spec_colab_local.write_text(
            f"{sid}:\n  input: /content/rfd4/inputs/ann_{sid}.cif\n  input_as_annotated_cif: true\n",
            encoding="utf-8",
        )
        spec_work_local.write_text(
            f"{sid}:\n  input: {ann_work}\n  input_as_annotated_cif: true\n",
            encoding="utf-8",
        )

        staged.append(
            {
                "shard_id": sid,
                "head_id": hid,
                "short_id": str(sh["short_id"]),
                "head_len": int(ref["head_len"]),
                "head_seq": str(ref["head_seq"]),
                "n_designs": int(sh.get("n_designs", DEFAULT_N_DESIGNS)),
                "seed": int(sh["seed"]),
                "cterm_to_g88_A": ref["cterm_to_g88_A"],
                "s36_rmsd_A": ref["s36_rmsd_A"],
                "expandable_segments": exp_segs,
                "has_covalent_links": True,
                "raw_meta": raw_meta,
                "input_dir": str(in_dir),
                "ann_local": str(ann_local),
                "spec_colab_local": str(spec_colab_local),
                "raw_local": str(raw_local),
                "author_local": str(author_local),
                "spec_work_local": str(spec_work_local),
                "author_work": str(work_out_dir / "build" / f"author_{sid}.py"),
                "ann_work": str(ann_work),
                "spec_work_remote": str(spec_work_remote),
            }
        )
    return staged


def validate_annotated_cifs_on_work(
    staged: Sequence[Mapping[str, Any]],
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    work_host: str = "work",
    work_repo: str = "<DATA_ROOT>/protein-design",
    verify_dataloader: bool = True,
    runner: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Rsync raw/author sources to `work`, run AtomWorks + `check_annotated_cif.py`, and pull `ann_*.cif` back."""
    out_dir = Path(out_dir).resolve()
    rel_out = out_dir.relative_to(REPO_ROOT)
    work_out = f"{work_repo}/{rel_out}"

    runner(["ssh", "-o", "BatchMode=yes", work_host, f"mkdir -p {shlex.quote(work_out)}"], check=True)
    runner(
        ["rsync", "-az", f"{out_dir}/build/", f"{work_host}:{work_out}/build/"],
        check=True,
    )
    runner(
        ["rsync", "-az", str(GLYCO_SCRIPTS_DIR / "run_wave16_denovo_gal3_mini_and_dual.py"), f"{work_host}:{work_repo}/glyco_binders/scripts/"],
        check=True,
    )

    recipes_remote = {
        str(s["shard_id"]): {
            "author_script": str(s["author_work"]),
            "annotated_cif": str(s["ann_work"]),
            "spec_yaml": str(s["spec_work_remote"]),
            "has_covalent_links": True,
        }
        for s in staged
    }
    remote_py = (
        "import json, sys; "
        f"sys.path.insert(0, {str(Path(work_repo) / 'glyco_binders' / 'scripts')!r}); "
        "import run_wave16_denovo_gal3_mini_and_dual as w16; "
        f"rep = w16.author_and_validate_wave16_rfd4_cifs({recipes_remote!r}, verify_dataloader={bool(verify_dataloader)!r}); "
        "print('VALIDATE_OK_JSON=' + json.dumps(rep))"
    )
    remote_cmd = f"cd {shlex.quote(work_repo)} && <DATA_ROOT>/miniforge3/envs/afhall/bin/python -c {shlex.quote(remote_py)}"
    proc = runner(
        ["ssh", "-o", "BatchMode=yes", work_host, remote_cmd],
        text=True,
        capture_output=True,
        check=True,
    )

    report: dict[str, Any] = {}
    for ln in str(getattr(proc, "stdout", "")).splitlines():
        if ln.startswith("VALIDATE_OK_JSON="):
            report = json.loads(ln.split("=", 1)[1])
            break
    if not report or len(report) != len(staged):
        raise RuntimeError(f"Missing validation output from work:\n{proc.stdout}\n{proc.stderr}")
    for s in staged:
        sid = str(s["shard_id"])
        chk = report[sid]["checker"]
        if not chk.get("clean_pass"):
            raise RuntimeError(f"check_annotated_cif.py failed for {sid}: {chk}")

    runner(
        ["rsync", "-az", f"{work_host}:{work_out}/colab_rfd4_inputs/", f"{out_dir}/colab_rfd4_inputs/"],
        check=True,
    )
    for s in staged:
        ann = Path(str(s["ann_local"]))
        if not ann.is_file() or ann.stat().st_size == 0:
            raise FileNotFoundError(f"Validated annotated CIF missing locally after rsync: {ann}")

    report_path = out_dir / "work_validation_report.json"
    merged_report: dict[str, Any] = {}
    if report_path.is_file():
        try:
            merged_report = json.loads(report_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            merged_report = {}
    merged_report.update(report)
    _write_json(report_path, merged_report)
    return report


def enqueue_all_h3_rfd4_shards(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    shard_specs: Sequence[Mapping[str, Any]] = HEAD_SHARD_SPECS,
    priority_score: int | None = None,
    gpu_waterfall: Sequence[str] = DEFAULT_WATERFALL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    overwrite: bool = True,
    build_spec_fn: Callable[..., dict[str, Any]] = cpm.build_job_spec,
    enqueue_fn: Callable[..., Path] = cpm.enqueue_job,
) -> dict[str, Any]:
    """Validate local annotated CIFs and enqueue `job_type='rfd4'` Colab shards at per-shard `priority_score`."""
    out_dir = Path(out_dir)
    queue_dir = Path(queue_dir)
    specs_dir = out_dir / "rfd4_queue_specs"
    specs_dir.mkdir(parents=True, exist_ok=True)

    enqueued: list[dict[str, Any]] = []
    for sh in shard_specs:
        sid = str(sh["shard_id"])
        in_dir = out_dir / "colab_rfd4_inputs" / sid
        ann_cif = in_dir / f"ann_{sid}.cif"
        spec_yaml = in_dir / f"spec_{sid}.yaml"
        if not ann_cif.is_file() or ann_cif.stat().st_size == 0:
            raise FileNotFoundError(f"Missing validated annotated CIF: {ann_cif}")
        if not spec_yaml.is_file() or spec_yaml.stat().st_size == 0:
            raise FileNotFoundError(f"Missing Colab YAML spec: {spec_yaml}")

        rfd4_out = out_dir / "colab_rfd4_out" / sid
        rfd4_params = {
            "shard_id": sid,
            "config_name": None,
            "overrides": [
                f"inputs=/content/rfd4/inputs/spec_{sid}.yaml",
                f"run_name_={sid}",
                "recycle_strategy=thinking_medium",
                "compile_lengths=null",
                "~metrics",
            ],
            "num_replicates": int(sh.get("n_designs", DEFAULT_N_DESIGNS)),
            "batch_size": None,
            "seed": int(sh["seed"]),
        }
        if any("rfd3" in str(x).lower() for x in rfd4_params["overrides"]):
            raise RuntimeError(f"Permanent RFD3 ban triggered for {sid}")

        eff_score = int(priority_score) if priority_score is not None else int(sh.get("priority_score", DEFAULT_PRIORITY_SCORE))
        elbow_min = int(sh.get("elbow_min", ELBOW_MIN_LEN))
        elbow_max = int(sh.get("elbow_max", ELBOW_MAX_LEN))
        spec = build_spec_fn(
            job_id=sid,
            job_type="rfd4",
            priority=eff_score,
            gpu_waterfall=list(gpu_waterfall),
            output_dir=rfd4_out,
            input_dir=in_dir,
            max_tokens=int(max_tokens),
            rfd4_params=rfd4_params,
        )
        spec["human_label"] = f"S1 Fixed-Head H3 Elbow ({elbow_min}-{elbow_max}aa): {sh['short_id']}"
        spec["explicit_gpu_waterfall"] = True
        _write_json(specs_dir / f"{sid}.json", spec)
        pending_p = enqueue_fn(queue_dir, spec, overwrite=overwrite)
        enqueued.append(
            {
                "rank": int(sh.get("rank", 0)),
                "shard_id": sid,
                "head_id": str(sh["head_id"]),
                "short_id": str(sh["short_id"]),
                "elbow_range_aa": [elbow_min, elbow_max],
                "n_designs": int(sh.get("n_designs", DEFAULT_N_DESIGNS)),
                "seed": int(sh["seed"]),
                "priority": spec["priority"],
                "priority_score": spec["priority_score"],
                "gpu_waterfall": spec["gpu_waterfall"],
                "max_tokens": spec["max_tokens"],
                "pending_json": str(pending_p),
                "output_dir": str(rfd4_out),
            }
        )

    manifest = {
        "pipeline": "mini_gal3_div_s1_h3_elbow_colab_rfd4",
        "enqueued_utc": _utc_now(),
        "rfd3_banned": RFD3_BANNED,
        "rfd4_version": RFD4_VERSION,
        "count": len(enqueued),
        "jobs": enqueued,
    }
    _write_json(out_dir / "rfd4_enqueue_manifest.json", manifest)
    return manifest


def select_shard_specs(shard_ids: Sequence[str] | None = None) -> tuple[dict[str, Any], ...]:
    if not shard_ids:
        return HEAD_SHARD_SPECS
    want = set(shard_ids)
    selected = tuple(s for s in HEAD_SHARD_SPECS if str(s["shard_id"]) in want)
    missing = sorted(want - {str(s["shard_id"]) for s in selected})
    if missing:
        raise ValueError(f"Unknown shard_id(s): {missing}")
    return selected


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Stage, validate on work, and enqueue Strategy-1 Fixed-Head RFD4 H3 Elbow Colab shards."
    )
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    ap.add_argument("--w16b-ref-cif", type=Path, default=DEFAULT_W16B_REF_CIF)
    ap.add_argument("--shard-ids", nargs="+", default=None)
    ap.add_argument("--priority-score", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    ap.add_argument("--stage-only", action="store_true")
    ap.add_argument("--enqueue-only", action="store_true")
    ap.add_argument("--skip-work-validate", action="store_true")
    ap.add_argument("--no-dataloader-check", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    shard_specs = select_shard_specs(args.shard_ids)

    if not args.enqueue_only:
        staged = stage_h3_elbow_shard_sources(
            out_dir=args.out_dir, w16b_ref_cif=args.w16b_ref_cif, shard_specs=shard_specs
        )
        val_rep: dict[str, Any] = {}
        if not args.skip_work_validate:
            val_rep = validate_annotated_cifs_on_work(
                staged,
                out_dir=args.out_dir,
                verify_dataloader=not args.no_dataloader_check,
            )
        print(
            json.dumps(
                {
                    "status": "STAGED_AND_VALIDATED" if val_rep else "STAGED_ONLY",
                    "n_shards": len(staged),
                    "cterm_to_g88_A": {s["short_id"]: s["cterm_to_g88_A"] for s in staged},
                    "s36_rmsd_A": {s["short_id"]: s["s36_rmsd_A"] for s in staged},
                    "checker_clean": {
                        sid: rep["checker"]["clean_pass"] for sid, rep in val_rep.items()
                    },
                },
                indent=2,
            )
        )
        if args.stage_only:
            return 0

    mf = enqueue_all_h3_rfd4_shards(
        out_dir=args.out_dir,
        queue_dir=args.queue_dir,
        shard_specs=shard_specs,
        priority_score=args.priority_score,
        max_tokens=args.max_tokens,
    )
    print(json.dumps(mf, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
