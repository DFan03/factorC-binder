#!/usr/bin/env python3
"""Score Mini-Gal3 v2 Stage 2 full-binder 3x Apo Homotrimers and 2x Bare-Monomer Homodimers.

Reads `stage2_colab_shards_manifest.json` and scores all completed AF3 prediction directories
under `<stage2_dir>/af3_out_colab/*/val_af3/*`:
  - `3x` constructs (`*_apo3x_s<seed>`): stalk-scoped `cc_ipsae_min`, `cc_mean_pae_max_A`,
    `cc_base_pae_max_A`, `cc_plddt_min`, `tip_splay_A`, `inter_head_clashes_22A`,
    `W181` triangle distances (`pocket_pair_dists_A`, `w181_ca_mean_A`, `w181_triangle_asym_A`),
    `motif_ca_rmsd_max_A`, `cc_helix_frac_min`, `cc_register_shift_max_A`, `stage2_pass`,
    plus hairpin-aware stalk orientation diagnostics (`orientation_class`, `h1/h2_parallel_dot_min`).
  - `2x` bare monomers (`*_hd2x_s<seed>`): `hd2x_ipsae_min`, `hd2x_ipsae_pae_only_min`,
    `hd2x_chain_pair_iptm`, `hd2x_iptm`, `hd2x_ptm`, `hd2x_plddt_min`, and `apo 2x` gate
    (`hd2x_ipsae_min < 0.30 and hd2x_iptm < 0.25`).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_THIS_FILE = Path(__file__).resolve()
GLYCO_SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2]
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(HALL_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import scoring as af3_scoring, structure  # noqa: E402
import relax_before_score as rbs  # noqa: E402
import run_mini_gal3_v2 as mg3v2  # noqa: E402

DEFAULT_STAGE2_DIR = REPO_ROOT / "glyco_binders" / "runs" / "mini_gal3_v2_pilot" / "stage2_homotrimer"

_TRIMER_RE = re.compile(r"^(?P<cand_id>.+)_apo3x_s(?P<seed>\d+)$")
_HD2X_RE = re.compile(r"^(?P<monomer_id>.+)_hd2x_s(?P<seed>\d+)$")

STAGE2_TSV_FIELDS: tuple[str, ...] = (
    "cand_id",
    "monomer_id",
    "bb_id",
    "stalk_id",
    "stalk_orientation",
    "seed",
    "shard_id",
    "stage2_pass",
    "cc_ipsae_min",
    "cc_mean_pae_max_A",
    "cc_base_pae_max_A",
    "cc_plddt_min",
    "cc_parallel_dot_min",
    "cc_register_shift_max_A",
    "cc_helix_frac_min",
    "cc_mean_radius_A",
    "cc_min_radius_A",
    "cc_max_radius_A",
    "tip_splay_A",
    "motif_ca_rmsd_max_A",
    "inter_head_clashes_22A",
    "min_pocket_axis_dot",
    "w181_ca_dists_A",
    "w181_ca_mean_A",
    "w181_triangle_asym_A",
    "stalk_orientation_obs",
    "stalk_h1_parallel_dot_min",
    "stalk_h2_parallel_dot_min",
    "stalk_intra_h1_h2_dot_mean",
    "cc_pair_iptm_min",
    "iptm",
    "ptm",
    "ranking_score",
    "hd2x_ipsae_max",
    "hd2x_iptm_max",
    "hd2x_safe",
    "reject_reasons",
)

HD2X_TSV_FIELDS: tuple[str, ...] = (
    "monomer_id",
    "seed",
    "shard_id",
    "hd2x_safe",
    "hd2x_ipsae_min",
    "hd2x_ipsae_pae_only_min",
    "hd2x_chain_pair_iptm",
    "hd2x_iptm",
    "hd2x_ptm",
    "hd2x_ranking_score",
    "hd2x_mean_pae_max",
    "hd2x_plddt_min",
)


def _unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.zeros(3, dtype=np.float64)


def _compute_stalk_orientation_diag(
    cif_path: Path,
    *,
    cc_start_idx0: int,
    cc_len: int,
    chain_ids: Sequence[str] = ("A", "B", "C"),
) -> dict[str, Any]:
    """Compute hairpin-aware C3 stalk orientation diagnostics on `[cc_start_idx0 : cc_start_idx0 + cc_len]`."""
    cx = structure.load_structure(cif_path, target_chain=chain_ids[0], binder_chain=chain_ids[1], glycan_chain_ids=None)
    cas = [cx.all_chains[cid].ca_coords()[cc_start_idx0 : cc_start_idx0 + cc_len] for cid in chain_ids]
    n_res = min(len(c) for c in cas)
    if n_res < 12:
        return {
            "stalk_orientation_obs": "NA",
            "stalk_h1_parallel_dot_min": "NA",
            "stalk_h2_parallel_dot_min": "NA",
            "stalk_intra_h1_h2_dot_mean": "NA",
        }
    pairs = ((0, 1), (1, 2), (0, 2))
    n_end = min(7, max(1, n_res // 2))
    u_nc = [_unit_vec(c[-1] - c[0]) for c in cas]
    pair_nc_min = min(float(np.dot(u_nc[i], u_nc[j])) for i, j in pairs)
    u_7 = [_unit_vec(c[-n_end:].mean(axis=0) - c[:n_end].mean(axis=0)) for c in cas]
    c3_axis = _unit_vec(np.mean(u_7, axis=0))
    par_c3_min = min(float(np.dot(u, c3_axis)) for u in u_7)

    mid = n_res // 2
    trim_end = 2 if n_res >= 20 else 0
    h1_end = max(trim_end + 4, mid - 2)
    h2_start = min(n_res - trim_end - 4, mid + 2)
    u_h1 = [_unit_vec(c[h1_end] - c[trim_end]) for c in cas]
    u_h2 = [_unit_vec(c[n_res - 1 - trim_end] - c[h2_start]) for c in cas]
    h1_par_min = min(float(np.dot(u_h1[i], u_h1[j])) for i, j in pairs)
    h2_par_min = min(float(np.dot(u_h2[i], u_h2[j])) for i, j in pairs)
    intra_mean = float(np.mean([float(np.dot(u_h1[i], u_h2[i])) for i in range(3)]))

    if par_c3_min >= 0.85 and pair_nc_min >= 0.80 and intra_mean >= 0.70:
        oclass = "PARALLEL_C3"
    elif h1_par_min >= 0.80 and h2_par_min >= 0.80 and intra_mean <= -0.70:
        oclass = "HAIRPIN_C3_PARALLEL"
    else:
        oclass = "NON_PARALLEL"

    return {
        "stalk_orientation_obs": oclass,
        "stalk_h1_parallel_dot_min": round(h1_par_min, 4),
        "stalk_h2_parallel_dot_min": round(h2_par_min, 4),
        "stalk_intra_h1_h2_dot_mean": round(intra_mean, 4),
    }


def score_hd2x_prediction(
    pred_dir: Path,
    *,
    monomer_id: str,
    seed: int,
    shard_id: str,
    relax: bool = True,
    relaxer: rbs.PreScoreRelaxer | None = None,
) -> dict[str, Any]:
    """Score one 2x bare-monomer homodimer AF3 prediction directory."""
    run_name = pred_dir.name
    raw_cif_path = pred_dir / f"{run_name}_model.cif"
    cif_path = (
        Path(rbs.relax_cif_before_score(raw_cif_path, relaxer=relaxer)["relaxed_cif"])
        if relax
        else raw_cif_path
    )
    summ_path = pred_dir / f"{run_name}_summary_confidences.json"
    conf_path = pred_dir / f"{run_name}_confidences.json"
    summ = json.loads(summ_path.read_text(encoding="utf-8"))
    conf = json.loads(conf_path.read_text(encoding="utf-8"))
    cx = structure.load_structure(cif_path, target_chain="A", binder_chain="B", glycan_chain_ids=None)
    cids = sorted(cx.all_chains.keys())
    if len(cids) != 2:
        raise ValueError(f"{run_name}: expected 2 chains for hd2x, got {cids}")

    pae = np.asarray(conf["pae"], dtype=np.float64)
    tok_cids = list(conf["token_chain_ids"])
    coords = structure.extract_token_coords(cx, tok_cids, protein_chains=cids)
    if coords is None:
        raise ValueError(f"{run_name}: failed to extract token coords")
    dist_mat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    t1 = [k for k, c in enumerate(tok_cids) if c == cids[0]]
    t2 = [k for k, c in enumerate(tok_cids) if c == cids[1]]

    p12 = af3_scoring.compute_ipsae_directed(
        pae[np.ix_(t1, t2)], dist_mat[np.ix_(t1, t2)], pae_cutoff=10.0, dist_cutoff=10.0
    )
    p21 = af3_scoring.compute_ipsae_directed(
        pae[np.ix_(t2, t1)], dist_mat[np.ix_(t2, t1)], pae_cutoff=10.0, dist_cutoff=10.0
    )
    q12 = af3_scoring.compute_ipsae_directed(pae[np.ix_(t1, t2)], None, pae_cutoff=10.0)
    q21 = af3_scoring.compute_ipsae_directed(pae[np.ix_(t2, t1)], None, pae_cutoff=10.0)

    ipsae_min = min(p12, p21)
    ipsae_pae_min = min(q12, q21)
    cp_iptm = summ.get("chain_pair_iptm") or [[0.0, 0.0], [0.0, 0.0]]
    pair_iptm = float(cp_iptm[0][1])
    iptm = float(summ.get("iptm") or 0.0)
    ptm = float(summ.get("ptm") or 0.0)
    ranking_score = float(summ.get("ranking_score") or 0.0)
    mean_pae_max = max(float(np.mean(pae[np.ix_(t1, t2)])), float(np.mean(pae[np.ix_(t2, t1)])))
    plddt_min = min(structure.compute_plddt(conf, chain_id=c) * 100.0 for c in cids)
    hd2x_safe = bool(ipsae_min < 0.30 and iptm < 0.25)

    return {
        "monomer_id": monomer_id,
        "seed": int(seed),
        "shard_id": shard_id,
        "hd2x_safe": hd2x_safe,
        "hd2x_ipsae_min": round(ipsae_min, 4),
        "hd2x_ipsae_pae_only_min": round(ipsae_pae_min, 4),
        "hd2x_chain_pair_iptm": round(pair_iptm, 4),
        "hd2x_iptm": round(iptm, 4),
        "hd2x_ptm": round(ptm, 4),
        "hd2x_ranking_score": round(ranking_score, 4),
        "hd2x_mean_pae_max": round(mean_pae_max, 3),
        "hd2x_plddt_min": round(plddt_min, 2),
    }


def score_stage2_directory(
    *,
    stage2_dir: Path = DEFAULT_STAGE2_DIR,
    manifest_path: Path | None = None,
    pdb_1kjl: Path = mg3v2.DEFAULT_1KJL_PDB,
    relax: bool = True,
    relaxer: rbs.PreScoreRelaxer | None = None,
) -> dict[str, Any]:
    """Score all completed Stage 2 3x homotrimer and 2x homodimer AF3 outputs under `stage2_dir`."""
    stage2_dir = Path(stage2_dir)
    mpath = Path(manifest_path) if manifest_path is not None else stage2_dir / "stage2_colab_shards_manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    constructs_by_id = {str(c["cand_id"]): c for c in manifest.get("constructs", [])}

    af3_root = stage2_dir / "af3_out_colab"
    trimer_rows: list[dict[str, Any]] = []
    hd2x_rows: list[dict[str, Any]] = []

    owned_relaxer = rbs.PreScoreRelaxer() if (relax and relaxer is None) else None
    active_relaxer = relaxer if relaxer is not None else owned_relaxer
    try:
        if af3_root.is_dir():
            for shard_dir in sorted(p for p in af3_root.iterdir() if p.is_dir()):
                val_dir = shard_dir / "val_af3"
                if not val_dir.is_dir():
                    continue
                shard_id = shard_dir.name
                for pred_dir in sorted(p for p in val_dir.iterdir() if p.is_dir()):
                    run_name = pred_dir.name
                    raw_cif_path = pred_dir / f"{run_name}_model.cif"
                    summ_path = pred_dir / f"{run_name}_summary_confidences.json"
                    conf_path = pred_dir / f"{run_name}_confidences.json"
                    if not (raw_cif_path.is_file() and summ_path.is_file() and conf_path.is_file()):
                        continue

                    m_hd = _HD2X_RE.match(run_name)
                    if m_hd:
                        hd2x_rows.append(
                            score_hd2x_prediction(
                                pred_dir,
                                monomer_id=m_hd.group("monomer_id"),
                                seed=int(m_hd.group("seed")),
                                shard_id=shard_id,
                                relax=relax,
                                relaxer=active_relaxer,
                            )
                        )
                        continue

                    m_3x = _TRIMER_RE.match(run_name)
                    if not m_3x:
                        continue
                    cand_id = m_3x.group("cand_id")
                    seed = int(m_3x.group("seed"))
                    cmeta = constructs_by_id.get(cand_id)
                    if cmeta is None:
                        raise KeyError(f"Construct {cand_id!r} from {run_name} missing in {mpath}")

                    cif_path = (
                        Path(active_relaxer.relax(raw_cif_path)["relaxed_cif"])
                        if (relax and active_relaxer is not None)
                        else raw_cif_path
                    )
                    cc_start = int(cmeta["cc_start_idx0"])
                    cc_len = int(cmeta["cc_len"])
                    summ = json.loads(summ_path.read_text(encoding="utf-8"))
                    s2_eval = mg3v2.evaluate_v2_stage2_homotrimer_apo(
                        cand_id=cand_id,
                        trimer_cif=cif_path,
                        trimer_summary_json=summ_path,
                        trimer_confidences_json=conf_path,
                        cc_start_idx0=cc_start,
                        cc_len=cc_len,
                        pdb_1kjl=pdb_1kjl,
                    )
                    diag_orient = _compute_stalk_orientation_diag(
                        cif_path, cc_start_idx0=cc_start, cc_len=cc_len
                    )
                    dists = list(s2_eval.get("pocket_pair_dists_A") or [])
                    w181_mean = round(float(np.mean(dists)), 2) if dists else "NA"
                    w181_str = "/".join(f"{float(d):.2f}" for d in dists) if dists else "NA"

                    trimer_rows.append(
                        {
                            "cand_id": cand_id,
                            "monomer_id": str(cmeta["monomer_id"]),
                            "bb_id": str(cmeta.get("bb_id") or ""),
                            "stalk_id": str(cmeta["stalk_id"]),
                            "stalk_orientation": str(cmeta.get("stalk_orientation") or ""),
                            "seed": seed,
                            "shard_id": shard_id,
                            "stage2_pass": bool(s2_eval["stage2_pass"]),
                            "cc_ipsae_min": s2_eval["cc_ipsae_min"],
                            "cc_mean_pae_max_A": s2_eval["cc_mean_pae_max_A"],
                            "cc_base_pae_max_A": s2_eval["cc_base_pae_max_A"],
                            "cc_plddt_min": s2_eval["cc_plddt_min"],
                            "cc_parallel_dot_min": s2_eval["cc_parallel_dot_min"],
                            "cc_register_shift_max_A": s2_eval["cc_register_shift_max_A"],
                            "cc_helix_frac_min": s2_eval["cc_helix_frac_min"],
                            "cc_mean_radius_A": s2_eval["cc_mean_radius_A"],
                            "cc_min_radius_A": s2_eval["cc_min_radius_A"],
                            "cc_max_radius_A": s2_eval["cc_max_radius_A"],
                            "tip_splay_A": s2_eval["tip_splay_A"],
                            "motif_ca_rmsd_max_A": s2_eval["motif_ca_rmsd_max_A"],
                            "inter_head_clashes_22A": s2_eval["inter_head_clashes_22A"],
                            "min_pocket_axis_dot": s2_eval["min_pocket_axis_dot"],
                            "w181_ca_dists_A": w181_str,
                            "w181_ca_mean_A": w181_mean,
                            "w181_triangle_asym_A": s2_eval["w181_triangle_asym_A"],
                            **diag_orient,
                            "cc_pair_iptm_min": s2_eval["cc_pair_iptm_min"],
                            "iptm": round(float(summ.get("iptm") or 0.0), 4),
                            "ptm": round(float(summ.get("ptm") or 0.0), 4),
                            "ranking_score": round(float(summ.get("ranking_score") or 0.0), 4),
                            "hd2x_ipsae_max": "NA",
                            "hd2x_iptm_max": "NA",
                            "hd2x_safe": "NA",
                            "reject_reasons": "; ".join(s2_eval.get("reject_reasons") or []),
                        }
                    )
    finally:
        relax_stats = dict(active_relaxer.stats) if active_relaxer is not None else {}
        if owned_relaxer is not None:
            owned_relaxer.close()

    hd_by_monomer: dict[str, list[dict[str, Any]]] = {}
    for hr in hd2x_rows:
        hd_by_monomer.setdefault(str(hr["monomer_id"]), []).append(hr)

    for tr in trimer_rows:
        hlist = hd_by_monomer.get(str(tr["monomer_id"]))
        if hlist:
            tr["hd2x_ipsae_max"] = round(max(float(h["hd2x_ipsae_min"]) for h in hlist), 4)
            tr["hd2x_iptm_max"] = round(max(float(h["hd2x_iptm"]) for h in hlist), 4)
            tr["hd2x_safe"] = all(bool(h["hd2x_safe"]) for h in hlist)

    trimer_rows.sort(key=lambda r: (str(r["monomer_id"]), str(r["stalk_id"]), int(r["seed"])))
    hd2x_rows.sort(key=lambda r: (str(r["monomer_id"]), int(r["seed"])))

    out_tsv = stage2_dir / "stage2_homotrimer_summary.tsv"
    mg3v2._write_tsv(out_tsv, trimer_rows, STAGE2_TSV_FIELDS)

    hd2x_tsv: Path | None = None
    if hd2x_rows:
        hd2x_tsv = stage2_dir / "stage2_hd2x_summary.tsv"
        mg3v2._write_tsv(hd2x_tsv, hd2x_rows, HD2X_TSV_FIELDS)

    # Construct-level rollup across seeds
    by_cand: dict[str, list[dict[str, Any]]] = {}
    for r in trimer_rows:
        by_cand.setdefault(str(r["cand_id"]), []).append(r)

    construct_rollup: list[dict[str, Any]] = []
    for cid, rs in sorted(by_cand.items()):
        n_seeds = len(rs)
        n_pass = sum(1 for r in rs if r["stage2_pass"])
        construct_rollup.append(
            {
                "cand_id": cid,
                "monomer_id": rs[0]["monomer_id"],
                "stalk_id": rs[0]["stalk_id"],
                "n_seeds_scored": n_seeds,
                "n_seeds_pass": n_pass,
                "all_seeds_pass": bool(n_seeds > 0 and n_pass == n_seeds),
                "min_cc_ipsae": min(float(r["cc_ipsae_min"]) for r in rs),
                "max_cc_mean_pae": max(float(r["cc_mean_pae_max_A"]) for r in rs),
                "max_cc_base_pae": max(float(r["cc_base_pae_max_A"]) for r in rs),
                "min_cc_plddt": min(float(r["cc_plddt_min"]) for r in rs),
                "max_tip_splay": max(float(r["tip_splay_A"]) for r in rs),
                "max_inter_head_clashes": max(int(r["inter_head_clashes_22A"]) for r in rs),
                "max_w181_asym": max(float(r["w181_triangle_asym_A"]) for r in rs),
                "hd2x_safe": rs[0]["hd2x_safe"],
            }
        )

    out_json = stage2_dir / "stage2_homotrimer_scores.json"
    payload = {
        "updated_utc": mg3v2._utc_now(),
        "stage2_dir": str(stage2_dir),
        "relax": bool(relax),
        "relax_stats": relax_stats,
        "n_trimer_models_scored": len(trimer_rows),
        "n_trimer_models_pass": sum(1 for r in trimer_rows if r["stage2_pass"]),
        "n_hd2x_models_scored": len(hd2x_rows),
        "n_hd2x_models_safe": sum(1 for r in hd2x_rows if r["hd2x_safe"]),
        "out_tsv": str(out_tsv),
        "hd2x_tsv": str(hd2x_tsv) if hd2x_tsv else None,
        "construct_rollup": construct_rollup,
        "trimer_rows": trimer_rows,
        "hd2x_rows": hd2x_rows,
    }
    mg3v2._write_json(out_json, payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score Mini-Gal3 v2 Stage 2 3x homotrimer & 2x homodimer AF3 outputs.")
    ap.add_argument("--stage2-dir", type=Path, default=DEFAULT_STAGE2_DIR)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--pdb-1kjl", type=Path, default=mg3v2.DEFAULT_1KJL_PDB)
    ap.add_argument(
        "--relax",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run pre-scoring relaxation (tmol/OpenMM) before geometry/clash scoring (default: ON).",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    res = score_stage2_directory(
        stage2_dir=args.stage2_dir,
        manifest_path=args.manifest,
        pdb_1kjl=args.pdb_1kjl,
        relax=args.relax,
    )
    print(
        json.dumps(
            {
                "n_trimer_models_scored": res["n_trimer_models_scored"],
                "n_trimer_models_pass": res["n_trimer_models_pass"],
                "n_hd2x_models_scored": res["n_hd2x_models_scored"],
                "out_tsv": res["out_tsv"],
                "hd2x_tsv": res["hd2x_tsv"],
                "construct_rollup": res["construct_rollup"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
