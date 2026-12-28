#!/usr/bin/env python3
"""Measure Mini-Gal3 v2 monomer exit (r, z) in `w16b` fixed-head frame & build Stage 1B Holo 3x shards."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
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

from af3_hall import structure  # noqa: E402
import colab_pool_manager as cpm  # noqa: E402
import run_fixed_head_trimer_design as fht  # noqa: E402
import run_mini_gal3_v2 as mg3v2  # noqa: E402
import run_wave15_multivalent_s4lock as w15  # noqa: E402
import score_fixed_head_stage1a_apo as s1a  # noqa: E402

DEFAULT_REF_CIF: Path = fht.DEFAULT_REF_CIF
DEFAULT_REF_AF3_JSON: Path = fht.DEFAULT_REF_AF3_JSON
DEFAULT_GAL3_MSA_JSON: Path = mg3v2.DEFAULT_GAL3_MSA_JSON
DEFAULT_QUEUE_DIR: Path = REPO_ROOT / "glyco_binders" / "runs" / "wave15_multivalent_s4lock" / "pool_queue"

STAGE1B_SEEDS: tuple[int, ...] = (101, 202)
STAGE1B_BUCKETS: tuple[int, ...] = (768, 1024)
STAGE1B_GPU_WATERFALL: tuple[str, ...] = ("L4", "A100")
STAGE1B_PRIORITY_SCORE: int = 150  # "normal"

STALK_5H_DIRECT_R_MAX_A: float = 18.0
STALK_5H_DIRECT_Z_MIN_A: float = 10.0

EXIT_RZ_TSV_FIELDS: tuple[str, ...] = (
    "wave",
    "cand_id",
    "bb_id",
    "stage1_pass",
    "seq_len",
    "apo_plddt",
    "apo_ptm",
    "motif_ca_rmsd",
    "pocket_heavy_rmsd",
    "pae_d2f",
    "superpose_s36_rmsd_A",
    "n_term_r_A",
    "n_term_z_A",
    "c_term_r_A",
    "c_term_z_A",
    "dist_n_to_g88_A",
    "dist_c_to_g88_A",
    "stalk_5h_direct_ready",
    "target_heavy_clashes_22A",
    "inter_head_heavy_clashes_22A",
    "apo_cif",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: Any, *, indent: int = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(payload, indent=indent) + "\n" if indent else json.dumps(payload, separators=(",", ":")) + "\n"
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


def _heavy_xyz(ch: structure.ChainAtoms) -> np.ndarray:
    mask = np.array([str(el).strip().upper() != "H" for el in ch.elements], dtype=bool)
    return np.asarray(ch.xyz[mask], dtype=np.float64)


def extract_w16b_multihead_reference(ref_cif: Path = DEFAULT_REF_CIF) -> dict[str, Any]:
    """Load `w16b` fixed-head reference: `o_heads`, `u_hat`, target heavy xyz, and `B/C/D` `1KJL 145..187` CAs."""
    base = s1a._extract_w16b_axis_and_chain_b_ref(ref_cif)
    cx = structure.load_structure(
        ref_cif, target_chain="A", binder_chain="B", glycan_chain_ids=w15.A3G3F_CHAIN_IDS
    )
    target_parts: list[np.ndarray] = []
    if "A" in cx.all_chains:
        target_parts.append(_heavy_xyz(cx.all_chains["A"]))
    for gc in w15.A3G3F_CHAIN_IDS:
        if gc in cx.all_chains:
            target_parts.append(_heavy_xyz(cx.all_chains[gc]))
    target_heavy = np.vstack(target_parts) if target_parts else np.zeros((0, 3), dtype=np.float64)

    ref_s36_by_chain: dict[str, np.ndarray] = {}
    for cid in ("B", "C", "D"):
        ch = cx.all_chains[cid]
        # 104_m01[19:62] == IALDFQRGNDVAFHFNPRFNENNRRVIVSNTKLDNNWGREERQ (1KJL 145..187, 43 aa)
        ref_s36_by_chain[cid] = np.asarray(ch.ca_coords()[19:62], dtype=np.float64)

    return {
        **base,
        "target_heavy_xyz": target_heavy,
        "ref_s36_by_chain": ref_s36_by_chain,
    }


def _count_clashes(pts_a: np.ndarray, pts_b: np.ndarray, cutoff_A: float = 2.2) -> int:
    if len(pts_a) == 0 or len(pts_b) == 0:
        return 0
    d2 = np.sum((pts_a[:, None, :] - pts_b[None, :, :]) ** 2, axis=-1)
    return int(np.sum(d2 < (float(cutoff_A) ** 2)))


def measure_monomer_w16b_exit_coords(
    apo_cif: Path,
    *,
    ref_geom: Mapping[str, Any],
    chain_id: str = "A",
) -> dict[str, Any]:
    """Superpose `1KJL 145..187` onto `w16b` bound heads and measure N/C `(r, z)` + target/head clashes."""
    cx = structure.load_structure(apo_cif, target_chain=chain_id, binder_chain=chain_id, glycan_chain_ids=None)
    ch = cx.all_chains[chain_id]
    seq = "".join(mg3v2.AA3_TO_1.get(str(rn).strip().upper(), "X") for rn in ch.resnames)
    meta = mg3v2.verify_v2_wt_motif_in_seq(seq, label=Path(apo_cif).stem)
    s36_idx0 = int(meta["s36_start_idx0"])

    ca_pts = np.asarray(ch.ca_coords(), dtype=np.float64)
    pred_s36 = ca_pts[s36_idx0 + 1 : s36_idx0 + mg3v2.GAL3_V2_LEN]  # 43 aa: 145..187
    heavy_pts = _heavy_xyz(ch)

    o_heads = np.asarray(ref_geom["o_heads"], dtype=np.float64)
    u_hat = np.asarray(ref_geom["u_hat"], dtype=np.float64)
    g88 = np.asarray(ref_geom["ref_b_g88_ca"], dtype=np.float64)
    target_heavy = np.asarray(ref_geom["target_heavy_xyz"], dtype=np.float64)
    ref_s36_by_chain: Mapping[str, np.ndarray] = ref_geom["ref_s36_by_chain"]

    # Primary Chain B alignment for (r, z) exit coordinates
    ref_b = np.asarray(ref_s36_by_chain["B"], dtype=np.float64)
    rot_b, mc_b, tc_b = structure.kabsch_align(pred_s36, ref_b)
    s36_rmsd = float(np.sqrt(np.mean(np.sum(((pred_s36 - mc_b) @ rot_b + tc_b - ref_b) ** 2, axis=-1))))

    aligned_ca_b = (ca_pts - mc_b) @ rot_b + tc_b
    vn = aligned_ca_b[0] - o_heads
    nz = float(np.dot(vn, u_hat))
    nr = float(np.linalg.norm(vn - nz * u_hat))

    vc = aligned_ca_b[-1] - o_heads
    cz = float(np.dot(vc, u_hat))
    cr = float(np.linalg.norm(vc - cz * u_hat))

    dist_n_g88 = float(np.linalg.norm(aligned_ca_b[0] - g88))
    dist_c_g88 = float(np.linalg.norm(aligned_ca_b[-1] - g88))
    stalk_5h_direct_ready = bool(cr <= STALK_5H_DIRECT_R_MAX_A and cz >= STALK_5H_DIRECT_Z_MIN_A)

    # Check target & inter-head clashes across all 3 bound positions (B, C, D)
    placed_heavy: dict[str, np.ndarray] = {}
    target_clashes = 0
    for cid in ("B", "C", "D"):
        ref_c = np.asarray(ref_s36_by_chain[cid], dtype=np.float64)
        rot_c, mc_c, tc_c = structure.kabsch_align(pred_s36, ref_c)
        pts_c = (heavy_pts - mc_c) @ rot_c + tc_c
        placed_heavy[cid] = pts_c
        target_clashes += _count_clashes(pts_c, target_heavy, cutoff_A=2.2)

    inter_head_clashes = (
        _count_clashes(placed_heavy["B"], placed_heavy["C"], cutoff_A=2.2)
        + _count_clashes(placed_heavy["C"], placed_heavy["D"], cutoff_A=2.2)
        + _count_clashes(placed_heavy["B"], placed_heavy["D"], cutoff_A=2.2)
    )

    return {
        "superpose_s36_rmsd_A": round(s36_rmsd, 4),
        "n_term_r_A": round(nr, 2),
        "n_term_z_A": round(nz, 2),
        "c_term_r_A": round(cr, 2),
        "c_term_z_A": round(cz, 2),
        "dist_n_to_g88_A": round(dist_n_g88, 2),
        "dist_c_to_g88_A": round(dist_c_g88, 2),
        "stalk_5h_direct_ready": stalk_5h_direct_ready,
        "target_heavy_clashes_22A": int(target_clashes),
        "inter_head_heavy_clashes_22A": int(inter_head_clashes),
    }


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as fh:
        return [dict(r) for r in csv.DictReader(fh, delimiter="\t")]


def _chunk_list(items: Sequence[Any], chunk_size: int) -> list[list[Any]]:
    sz = max(1, int(chunk_size))
    return [list(items[i : i + sz]) for i in range(0, len(items), sz)]


def build_mg3v2_stage1b_holo3x_bundle(
    candidates: Sequence[Mapping[str, Any]],
    *,
    out_dir: Path,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    ref_af3_json: Path = DEFAULT_REF_AF3_JSON,
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
    seeds: Sequence[int] = STAGE1B_SEEDS,
    shard_size: int = 8,
    priority_score: int = STAGE1B_PRIORITY_SCORE,
    gpu_waterfall: Sequence[str] = STAGE1B_GPU_WATERFALL,
    buckets: Sequence[int] = STAGE1B_BUCKETS,
    job_prefix: str = "mg3v2_stage1b_holo3x",
    human_label: str = "Mini-Gal3 v2 Stage 1B Holo 3x Free Heads (Sushi 4 + A3G3F, zero stalk)",
    enqueue: bool = False,
) -> dict[str, Any]:
    """Build Stage 1B Holo 3x free-head AF3 JSONs (`Sushi 4 + A3G3F`, ZERO stalk) and optional queue specs."""
    out_dir = Path(out_dir)
    inputs_dir = out_dir / "stage1b_holo3x_inputs"
    shards_root = out_dir / "stage1b_holo3x_shards"
    specs_dir = out_dir / "stage1b_holo3x_queue_specs"
    out_colab_root = out_dir / "stage1b_holo3x_af3_out_colab"
    for d in (inputs_dir, shards_root, specs_dir, out_colab_root):
        d.mkdir(parents=True, exist_ok=True)

    template = json.loads(Path(ref_af3_json).read_text(encoding="utf-8"))
    target_entry = dict(template["sequences"][0])  # Chain A Sushi 4+5
    ligand_entries = [dict(x) for x in template["sequences"][4:]]  # Chains E..P A3G3F
    bonded_pairs = list(template["bondedAtomPairs"])

    json_entries: list[dict[str, Any]] = []
    seen_bbs: set[str] = set()
    selected_records: list[dict[str, Any]] = []

    for c in candidates:
        cid = str(c["cand_id"])
        bb_id = str(c.get("bb_id") or cid)
        if bb_id in seen_bbs:
            continue
        seen_bbs.add(bb_id)
        seq = str(c["sequence"]).strip().upper()
        meta = mg3v2.verify_v2_wt_motif_in_seq(seq, label=cid)
        unp = mg3v2._build_v2_block_diagonal_msa(
            full_seq=seq,
            s36_start_idx0=int(meta["s36_start_idx0"]),
            gal3_msa_json=gal3_msa_json,
            mask_local_idx0=(),
        )
        selected_records.append({"cand_id": cid, "bb_id": bb_id, "seq_len": len(seq)})

        binder_entries = [
            {
                "protein": {
                    "id": ch_id,
                    "sequence": seq,
                    "unpairedMsa": unp,
                    "pairedMsa": "",
                    "templates": [],
                }
            }
            for ch_id in ("B", "C", "D")
        ]
        for s in seeds:
            jname = f"{cid}_holo_3x_n624_a3g3f_s{int(s)}"
            payload = {
                "name": jname,
                "modelSeeds": [int(s)],
                "dialect": "alphafold3",
                "version": 1,
                "sequences": [target_entry, *binder_entries, *ligand_entries],
                "bondedAtomPairs": bonded_pairs,
            }
            jp = _write_json(inputs_dir / f"{jname}.json", payload, indent=0)
            json_entries.append({"json_path": jp, "name": jname})

    shards_meta: list[dict[str, Any]] = []
    for idx, chunk in enumerate(_chunk_list(json_entries, shard_size), start=1):
        job_id = f"{job_prefix}_s{idx:02d}"
        shard_in = shards_root / job_id
        shard_in.mkdir(parents=True, exist_ok=True)
        for old in shard_in.glob("*.json"):
            old.unlink()
        for item in chunk:
            src = Path(item["json_path"])
            shutil.copy2(src, shard_in / src.name)

        shard_out = out_colab_root / job_id
        spec = cpm.build_job_spec(
            job_id=job_id,
            job_type="af3_validate",
            priority=int(priority_score),
            gpu_waterfall=list(gpu_waterfall),
            input_dir=shard_in,
            output_dir=shard_out,
            buckets=[int(b) for b in buckets],
        )
        spec["human_label"] = str(human_label)
        spec_p = _write_json(specs_dir / f"{job_id}.json", spec)

        pending_p: Path | None = None
        if enqueue:
            pending_p = cpm.enqueue_job(Path(queue_dir), spec, overwrite=True)

        shards_meta.append(
            {
                "job_id": job_id,
                "n_inputs": spec["n_inputs"],
                "max_tokens": spec["max_tokens"],
                "buckets": spec["buckets"],
                "priority": spec["priority"],
                "priority_score": spec["priority_score"],
                "gpu_waterfall": spec["gpu_waterfall"],
                "input_dir": str(shard_in),
                "output_dir": str(shard_out),
                "queue_spec_json": str(spec_p),
                "pending_json": str(pending_p) if pending_p is not None else None,
                "enqueued": pending_p is not None,
            }
        )

    manifest = {
        "generated_utc": _utc_now(),
        "stage": "stage1b_holo_3x_free_heads",
        "n_candidates": len(selected_records),
        "n_total_jsons": len(json_entries),
        "n_shards": len(shards_meta),
        "enqueued_to_pending": bool(enqueue and shards_meta),
        "candidates": selected_records,
        "shards": shards_meta,
    }
    manifest_p = _write_json(out_dir / "stage1b_holo3x_manifest.json", manifest)
    manifest["manifest_json"] = str(manifest_p)
    return manifest


def run_exit_rz_analysis(
    *,
    w1_tsv: Path | None,
    w2_tsv: Path,
    out_tsv: Path,
    ref_cif: Path = DEFAULT_REF_CIF,
    w2_top_k: int = 12,
    w1_cif_override_root: Path | None = None,
    w2_cif_override_root: Path | None = None,
) -> dict[str, Any]:
    """Measure `(r, z)` in `w16b` frame for Wave-1 passers and Wave-2 passers (plus top near-passers)."""
    ref_geom = extract_w16b_multihead_reference(ref_cif)
    rows_out: list[dict[str, Any]] = []

    def _resolve_cif(raw_cif: str, override_root: Path | None) -> Path:
        p = Path(raw_cif)
        if p.is_file():
            return p
        if override_root is not None:
            # Find `<shard>/val_af3/<cand>/<file>` relative suffix
            parts = p.parts
            if "af3_out_colab" in parts:
                idx = parts.index("af3_out_colab")
                cand = Path(override_root).joinpath(*parts[idx + 1 :])
                if cand.is_file():
                    return cand
        raise FileNotFoundError(f"Missing apo_cif: {raw_cif}")

    # Wave 1 passing split-NC monomers (optional)
    w1_rows = (
        [
            r
            for r in _read_tsv(w1_tsv)
            if r.get("is_control") == "False"
            and r.get("stage1_pass") == "True"
            and r.get("recipe_id") == "v2_split_nc_3h"
        ]
        if w1_tsv is not None and Path(w1_tsv).is_file()
        else []
    )
    for r in w1_rows:
        cif = _resolve_cif(r["apo_cif"], w1_cif_override_root)
        geom = measure_monomer_w16b_exit_coords(cif, ref_geom=ref_geom, chain_id="A")
        rows_out.append({"wave": "wave1_pass", **r, **geom, "apo_cif": str(cif)})

    # Wave 2: all passers first, else top_k nearest passers by motif_ca_rmsd / apo_plddt
    w2_all = [r for r in _read_tsv(w2_tsv) if r.get("is_control") == "False"]
    w2_pass = [r for r in w2_all if r.get("stage1_pass") == "True"]
    if w2_pass:
        w2_sel = w2_pass
        w2_tag = "wave2_pass"
    else:
        w2_sorted = sorted(
            w2_all,
            key=lambda r: (
                float(r.get("motif_ca_rmsd") or 99.0) + 0.5 * float(r.get("pocket_heavy_rmsd") or 99.0),
                -float(r.get("apo_plddt") or 0.0),
            ),
        )
        w2_sel = w2_sorted[: int(w2_top_k)]
        w2_tag = "wave2_near_fail"

    for r in w2_sel:
        cif = _resolve_cif(r["apo_cif"], w2_cif_override_root)
        geom = measure_monomer_w16b_exit_coords(cif, ref_geom=ref_geom, chain_id="A")
        rows_out.append({"wave": w2_tag, **r, **geom, "apo_cif": str(cif)})

    _write_tsv(out_tsv, rows_out, EXIT_RZ_TSV_FIELDS)
    return {
        "measured_utc": _utc_now(),
        "out_tsv": str(out_tsv),
        "n_wave1_pass": len(w1_rows),
        "n_wave2_pass": len(w2_pass),
        "n_measured": len(rows_out),
        "rows": rows_out,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Measure Mini-Gal3 v2 (r, z) in w16b frame & stage Stage 1B Holo 3x.")
    ap.add_argument("--w1-tsv", type=Path, default=None)
    ap.add_argument("--w2-tsv", type=Path, required=True)
    ap.add_argument("--out-tsv", type=Path, required=True)
    ap.add_argument("--stage1b-out-dir", type=Path, required=True)
    ap.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    ap.add_argument("--ref-cif", type=Path, default=DEFAULT_REF_CIF)
    ap.add_argument("--ref-af3-json", type=Path, default=DEFAULT_REF_AF3_JSON)
    ap.add_argument("--gal3-msa-json", type=Path, default=DEFAULT_GAL3_MSA_JSON)
    ap.add_argument("--w1-cif-root", type=Path, default=None)
    ap.add_argument("--w2-cif-root", type=Path, default=None)
    ap.add_argument("--w2-top-k", type=int, default=12)
    ap.add_argument("--max-backbones", type=int, default=12)
    ap.add_argument("--enqueue-passers", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    res = run_exit_rz_analysis(
        w1_tsv=args.w1_tsv,
        w2_tsv=args.w2_tsv,
        out_tsv=args.out_tsv,
        ref_cif=args.ref_cif,
        w2_top_k=args.w2_top_k,
        w1_cif_override_root=args.w1_cif_root,
        w2_cif_override_root=args.w2_cif_root,
    )
    passing = [r for r in res["rows"] if r.get("stage1_pass") == "True"][: int(args.max_backbones)]
    s1b = build_mg3v2_stage1b_holo3x_bundle(
        passing,
        out_dir=args.stage1b_out_dir,
        queue_dir=args.queue_dir,
        ref_af3_json=args.ref_af3_json,
        gal3_msa_json=args.gal3_msa_json,
        enqueue=bool(args.enqueue_passers and len(passing) > 0),
    )
    print(json.dumps({"exit_rz": {k: v for k, v in res.items() if k != "rows"}, "stage1b": s1b}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
