#!/usr/bin/env python3
"""Score Step-A AF3 stalk 3x vs 2x predictions (and Boyken 2016 HBNet positive controls).

Lightweight scoring over small AF3 output directories (`*_model.cif`, `*_confidences.json`,
`*_summary_confidences.json`):
  - Chain-pair `ipSAE` (`min` across pairs; both `dist_cutoff=10 A` and `pae_only`)
  - `chain_pair_iptm_min`, `iptm`, `ptm`, `ranking_score`, `mean_pae_max`
  - `plddt_min` (min per-chain mean atom pLDDT), `plddt_mean`, `ca_plddt_min`, `ca_plddt_mean`
  - Matched `(cand_id, seed)` `3x - 2x` oligomer preference (`delta_ipsae_3x_minus_2x`, `delta_iptm_3x_minus_2x`)
  - For `3x` models: N-term & C-term inter-chain CA-CA triangle distances, parallel orientation check,
    and sequence-aligned Kabsch trimer CA RMSD vs Boyken 2016 `.pdb1` biological assemblies (`5IZS.pdb1`, `5J0H.pdb1`).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.hallucination.af3_hall import scoring, structure  # noqa: E402
from scripts.hallucination.af3_hall.config import AA3_TO_1  # noqa: E402

_DIR_RE = re.compile(r"^(?P<cand_id>.+)_step_a_stalk_(?P<oligomer>2x|3x)_s(?P<seed>\d+)$")

BOYKEN_REF_MAP: dict[str, str] = {
    "boyken_5izs_5l6hc3_1": "5IZS.pdb1",
    "boyken_5j0h_2l6hc3_13": "5J0H.pdb1",
}


def load_pdb1_ca_chains(pdb1_path: Path) -> dict[tuple[str, str], dict[int, tuple[str, np.ndarray]]]:
    """Parse CA coordinates grouped by `(model_id, chain_id)` from a `.pdb1` biological assembly."""
    cur_model = "0"
    by_mc: dict[tuple[str, str], dict[int, tuple[str, np.ndarray]]] = {}
    for line in Path(pdb1_path).read_text(encoding="utf-8").splitlines():
        if line.startswith("MODEL"):
            parts = line.split()
            cur_model = parts[1] if len(parts) > 1 else "0"
        elif line.startswith("ATOM"):
            alt = line[16:17].strip()
            if alt not in ("", "A"):
                continue
            if line[12:16].strip() != "CA":
                continue
            cid = line[21:22].strip() or "A"
            rid = int(line[22:26])
            aa = AA3_TO_1.get(line[17:20].strip().upper(), "X")
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
            by_mc.setdefault((cur_model, cid), {})[rid] = (aa, xyz)
    return by_mc


def compute_trimer_ca_rmsd_vs_pdb1(
    cx: structure.ComplexCoords,
    pdb1_path: Path,
    chain_ids: Sequence[str] = ("A", "B", "C"),
) -> tuple[float, int]:
    """Compute best sequence-aligned trimer CA RMSD across all 3! chain permutations."""
    ref_chains = load_pdb1_ca_chains(pdb1_path)
    ref_keys = sorted(ref_chains.keys())
    if len(ref_keys) != 3:
        raise ValueError(f"Expected 3 chains in {pdb1_path}, found {len(ref_keys)}: {ref_keys}")

    af_seqs: dict[str, str] = {}
    af_cas: dict[str, np.ndarray] = {}
    for cid in chain_ids:
        ch = cx.all_chains.get(cid)
        if ch is None or ch.n_res == 0:
            raise ValueError(f"Missing chain {cid} in AF3 model")
        af_seqs[cid] = "".join(AA3_TO_1.get(str(rn).strip().upper(), "X") for rn in ch.resnames)
        af_cas[cid] = ch.ca_coords()

    best_rmsd = float("inf")
    best_n = 0
    for perm in itertools.permutations(range(3)):
        mob_pts: list[np.ndarray] = []
        tgt_pts: list[np.ndarray] = []
        for af_i, rk_i in enumerate(perm):
            cid = chain_ids[af_i]
            rk = ref_keys[rk_i]
            r_sorted = sorted(ref_chains[rk].keys())
            ref_seq = "".join(ref_chains[rk][r][0] for r in r_sorted)
            offset = af_seqs[cid].find(ref_seq)
            if offset < 0:
                raise ValueError(
                    f"Reference chain {rk} seq not found as exact substring in AF3 chain {cid}"
                )
            ca_arr = af_cas[cid]
            for k, r in enumerate(r_sorted):
                mob_pts.append(ca_arr[offset + k])
                tgt_pts.append(ref_chains[rk][r][1])
        mob = np.asarray(mob_pts, dtype=np.float64)
        tgt = np.asarray(tgt_pts, dtype=np.float64)
        rot, mc, tc = structure.kabsch_align(mob, tgt)
        aligned = (mob - mc) @ rot + tc
        rmsd = float(np.sqrt(np.mean(np.sum((aligned - tgt) ** 2, axis=-1))))
        if rmsd < best_rmsd:
            best_rmsd = rmsd
            best_n = len(mob)
    return best_rmsd, best_n


def _extract_ca_plddts(cx: structure.ComplexCoords, conf: Mapping[str, Any]) -> list[float]:
    atom_pl = conf.get("atom_plddts") or []
    total_atoms = sum(len(c.xyz) for c in cx.all_chains.values())
    if not atom_pl or len(atom_pl) != total_atoms:
        return []
    ca_vals: list[float] = []
    offset = 0
    for ch in cx.all_chains.values():
        for ri in range(ch.n_res):
            for ai in np.nonzero(ch.atom_res == ri)[0]:
                if str(ch.atom_names[ai]).strip().upper() == "CA":
                    v = float(atom_pl[offset + int(ai)])
                    ca_vals.append(v * 100.0 if 0.0 < v <= 1.0 else v)
                    break
        offset += len(ch.xyz)
    return ca_vals


def _unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.zeros(3, dtype=np.float64)


def compute_3x_geometry(cx: structure.ComplexCoords, chain_ids: Sequence[str] = ("A", "B", "C")) -> dict[str, Any]:
    """Compute N/C-term CA triangle distances and parallel orientation diagnostics for a 3x structure."""
    cas = [cx.all_chains[cid].ca_coords() for cid in chain_ids]
    n_res = min(len(c) for c in cas)
    if n_res < 6:
        raise ValueError(f"Expected >= 6 CA residues per chain, got {n_res}")

    pairs = ((0, 1), (1, 2), (0, 2))
    n_dists = [float(np.linalg.norm(cas[i][0] - cas[j][0])) for i, j in pairs]
    c_dists = [float(np.linalg.norm(cas[i][-1] - cas[j][-1])) for i, j in pairs]

    # Whole-chain N->C vectors & C3 bundle axis (7-residue cap averages, matching run_mini_gal3_v2.py)
    n_end = min(7, max(1, n_res // 2))
    v_nc_raw = [c[-1] - c[0] for c in cas]
    u_nc = [_unit_vec(v) for v in v_nc_raw]
    pair_nc_dots = [float(np.dot(u_nc[i], u_nc[j])) for i, j in pairs]

    v_7 = [c[-n_end:].mean(axis=0) - c[:n_end].mean(axis=0) for c in cas]
    u_7 = [_unit_vec(v) for v in v_7]
    c3_axis = _unit_vec(np.mean(u_7, axis=0))
    c3_axis_dots = [float(np.dot(u, c3_axis)) for u in u_7]
    parallel_c3_axis_dot_min = min(c3_axis_dots)
    parallel_pair_nc_dot_min = min(pair_nc_dots)

    # Half-chain helix vectors to distinguish single-helix parallel C3 vs 2-helix hairpin C3
    mid = n_res // 2
    trim_end = 2 if n_res >= 20 else 0
    h1_end = max(trim_end + 4, mid - 2)
    h2_start = min(n_res - trim_end - 4, mid + 2)
    u_h1 = [_unit_vec(c[h1_end] - c[trim_end]) for c in cas]
    u_h2 = [_unit_vec(c[n_res - 1 - trim_end] - c[h2_start]) for c in cas]
    h1_pair_dots = [float(np.dot(u_h1[i], u_h1[j])) for i, j in pairs]
    h2_pair_dots = [float(np.dot(u_h2[i], u_h2[j])) for i, j in pairs]
    intra_h1_h2_dots = [float(np.dot(u_h1[i], u_h2[i])) for i in range(3)]
    h1_par_min = min(h1_pair_dots)
    h2_par_min = min(h2_pair_dots)
    intra_h1_h2_mean = float(np.mean(intra_h1_h2_dots))

    if parallel_c3_axis_dot_min >= 0.85 and parallel_pair_nc_dot_min >= 0.80 and intra_h1_h2_mean >= 0.70:
        orientation_class = "PARALLEL_C3"
        parallel_ok = True
        single_helix_parallel_ok = True
    elif h1_par_min >= 0.80 and h2_par_min >= 0.80 and intra_h1_h2_mean <= -0.70:
        orientation_class = "HAIRPIN_C3_PARALLEL"
        parallel_ok = True
        single_helix_parallel_ok = False
    else:
        orientation_class = "NON_PARALLEL"
        parallel_ok = False
        single_helix_parallel_ok = False

    return {
        "n_term_ca_dists_A": "/".join(f"{d:.2f}" for d in n_dists),
        "n_term_ca_mean_A": round(float(np.mean(n_dists)), 2),
        "n_term_ca_asym_A": round(max(n_dists) - min(n_dists), 2),
        "c_term_ca_dists_A": "/".join(f"{d:.2f}" for d in c_dists),
        "c_term_ca_mean_A": round(float(np.mean(c_dists)), 2),
        "c_term_ca_asym_A": round(max(c_dists) - min(c_dists), 2),
        "parallel_c3_axis_dot_min": round(parallel_c3_axis_dot_min, 4),
        "parallel_pair_nc_dot_min": round(parallel_pair_nc_dot_min, 4),
        "h1_parallel_dot_min": round(h1_par_min, 4),
        "h2_parallel_dot_min": round(h2_par_min, 4),
        "intra_h1_h2_dot_mean": round(intra_h1_h2_mean, 4),
        "orientation_class": orientation_class,
        "parallel_ok": parallel_ok,
        "single_helix_parallel_ok": single_helix_parallel_ok,
    }


def score_single_af3_output(
    out_dir: Path,
    ref_pdb_dir: Path | None = None,
) -> dict[str, Any]:
    """Score one AF3 Step-A output directory."""
    run_name = out_dir.name
    m = _DIR_RE.match(run_name)
    if not m:
        raise ValueError(f"Unexpected directory name (expected *_step_a_stalk_{{2x,3x}}_s<seed>): {run_name}")
    cand_id = m.group("cand_id")
    oligomer = m.group("oligomer")
    seed = int(m.group("seed"))

    summ_path = out_dir / f"{run_name}_summary_confidences.json"
    conf_path = out_dir / f"{run_name}_confidences.json"
    cif_path = out_dir / f"{run_name}_model.cif"
    summ = json.loads(summ_path.read_text(encoding="utf-8"))
    conf = json.loads(conf_path.read_text(encoding="utf-8"))
    cx = structure.load_structure(cif_path)

    cids = sorted(cx.all_chains.keys())
    n_chains = len(cids)
    n_res = cx.all_chains[cids[0]].n_res

    pae = np.asarray(conf["pae"], dtype=np.float64)
    tok_cids = list(conf["token_chain_ids"])
    coords = structure.extract_token_coords(cx, tok_cids, protein_chains=cids)
    if coords is None:
        raise ValueError(f"{run_name}: failed to extract token coords")
    dist_mat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)

    cp_iptm = summ.get("chain_pair_iptm") or []
    pair_iptms: list[float] = []
    pair_ipsaes_dist: list[float] = []
    pair_ipsaes_pae: list[float] = []
    dir_mean_paes: list[float] = []

    for i in range(n_chains):
        for j in range(i + 1, n_chains):
            pair_iptms.append(float(cp_iptm[i][j]))
            t1 = [k for k, c in enumerate(tok_cids) if c == cids[i]]
            t2 = [k for k, c in enumerate(tok_cids) if c == cids[j]]
            p12 = scoring.compute_ipsae_directed(
                pae[np.ix_(t1, t2)], dist_mat[np.ix_(t1, t2)], pae_cutoff=10.0, dist_cutoff=10.0
            )
            p21 = scoring.compute_ipsae_directed(
                pae[np.ix_(t2, t1)], dist_mat[np.ix_(t2, t1)], pae_cutoff=10.0, dist_cutoff=10.0
            )
            pair_ipsaes_dist.append(min(p12, p21))

            q12 = scoring.compute_ipsae_directed(pae[np.ix_(t1, t2)], None, pae_cutoff=10.0)
            q21 = scoring.compute_ipsae_directed(pae[np.ix_(t2, t1)], None, pae_cutoff=10.0)
            pair_ipsaes_pae.append(min(q12, q21))

            dir_mean_paes.append(float(np.mean(pae[np.ix_(t1, t2)])))
            dir_mean_paes.append(float(np.mean(pae[np.ix_(t2, t1)])))

    plddt_chain_vals = [structure.compute_plddt(conf, chain_id=cid) * 100.0 for cid in cids]
    plddt_mean = structure.compute_plddt(conf) * 100.0
    ca_plddts = _extract_ca_plddts(cx, conf)

    row: dict[str, Any] = {
        "cand_id": cand_id,
        "oligomer": oligomer,
        "seed": seed,
        "run_name": run_name,
        "n_chains": n_chains,
        "n_res_per_chain": n_res,
        "ipsae_min": round(min(pair_ipsaes_dist), 4),
        "ipsae_pae_only_min": round(min(pair_ipsaes_pae), 4),
        "chain_pair_iptm_min": round(min(pair_iptms), 4),
        "iptm": round(float(summ["iptm"]), 4),
        "ptm": round(float(summ["ptm"]), 4),
        "ranking_score": round(float(summ["ranking_score"]), 4),
        "mean_pae_max": round(max(dir_mean_paes), 3),
        "plddt_min": round(min(plddt_chain_vals), 2),
        "plddt_mean": round(plddt_mean, 2),
        "ca_plddt_min": round(min(ca_plddts), 2) if ca_plddts else "NA",
        "ca_plddt_mean": round(float(np.mean(ca_plddts)), 2) if ca_plddts else "NA",
        "delta_ipsae_3x_minus_2x": "NA",
        "delta_ipsae_pae_only_3x_minus_2x": "NA",
        "delta_iptm_3x_minus_2x": "NA",
        "delta_global_iptm_3x_minus_2x": "NA",
        "n_term_ca_dists_A": "NA",
        "n_term_ca_mean_A": "NA",
        "n_term_ca_asym_A": "NA",
        "c_term_ca_dists_A": "NA",
        "c_term_ca_mean_A": "NA",
        "c_term_ca_asym_A": "NA",
        "parallel_c3_axis_dot_min": "NA",
        "parallel_pair_nc_dot_min": "NA",
        "h1_parallel_dot_min": "NA",
        "h2_parallel_dot_min": "NA",
        "intra_h1_h2_dot_mean": "NA",
        "orientation_class": "NA",
        "parallel_ok": "NA",
        "single_helix_parallel_ok": "NA",
        "ref_pdb1": "NA",
        "ref_ca_rmsd_A": "NA",
        "ref_ca_n_atoms": "NA",
    }

    if oligomer == "3x":
        geom = compute_3x_geometry(cx, chain_ids=cids)
        row.update(geom)
        ref_fname = BOYKEN_REF_MAP.get(cand_id)
        if ref_fname and ref_pdb_dir is not None:
            ref_path = ref_pdb_dir / ref_fname
            if ref_path.exists():
                rmsd, n_ca = compute_trimer_ca_rmsd_vs_pdb1(cx, ref_path, chain_ids=cids)
                row["ref_pdb1"] = ref_fname
                row["ref_ca_rmsd_A"] = round(rmsd, 3)
                row["ref_ca_n_atoms"] = n_ca

    return row


TSV_COLUMNS: tuple[str, ...] = (
    "cand_id",
    "oligomer",
    "seed",
    "run_name",
    "n_chains",
    "n_res_per_chain",
    "ipsae_min",
    "ipsae_pae_only_min",
    "chain_pair_iptm_min",
    "iptm",
    "ptm",
    "ranking_score",
    "mean_pae_max",
    "plddt_min",
    "plddt_mean",
    "ca_plddt_min",
    "ca_plddt_mean",
    "delta_ipsae_3x_minus_2x",
    "delta_ipsae_pae_only_3x_minus_2x",
    "delta_iptm_3x_minus_2x",
    "delta_global_iptm_3x_minus_2x",
    "n_term_ca_dists_A",
    "n_term_ca_mean_A",
    "n_term_ca_asym_A",
    "c_term_ca_dists_A",
    "c_term_ca_mean_A",
    "c_term_ca_asym_A",
    "parallel_c3_axis_dot_min",
    "parallel_pair_nc_dot_min",
    "h1_parallel_dot_min",
    "h2_parallel_dot_min",
    "intra_h1_h2_dot_mean",
    "orientation_class",
    "parallel_ok",
    "single_helix_parallel_ok",
    "ref_pdb1",
    "ref_ca_rmsd_A",
    "ref_ca_n_atoms",
)


def score_step_a_directory(
    val_dir: Path,
    out_tsv: Path,
    ref_pdb_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Score all Step-A AF3 outputs in `val_dir`, annotate matched `3x - 2x` deltas, and write `out_tsv`."""
    subdirs = sorted(p for p in Path(val_dir).iterdir() if p.is_dir() and _DIR_RE.match(p.name))
    rows = [score_single_af3_output(d, ref_pdb_dir=ref_pdb_dir) for d in subdirs]

    by_key = {(r["cand_id"], r["oligomer"], r["seed"]): r for r in rows}
    for r in rows:
        if r["oligomer"] != "3x":
            continue
        r2 = by_key.get((r["cand_id"], "2x", r["seed"]))
        if r2 is not None:
            r["delta_ipsae_3x_minus_2x"] = round(float(r["ipsae_min"]) - float(r2["ipsae_min"]), 4)
            r["delta_ipsae_pae_only_3x_minus_2x"] = round(
                float(r["ipsae_pae_only_min"]) - float(r2["ipsae_pae_only_min"]), 4
            )
            r["delta_iptm_3x_minus_2x"] = round(
                float(r["chain_pair_iptm_min"]) - float(r2["chain_pair_iptm_min"]), 4
            )
            r["delta_global_iptm_3x_minus_2x"] = round(float(r["iptm"]) - float(r2["iptm"]), 4)

    rows.sort(key=lambda r: (str(r["cand_id"]), 0 if r["oligomer"] == "3x" else 1, int(r["seed"])))
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with out_tsv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(TSV_COLUMNS), delimiter="\t")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score Step-A AF3 3x vs 2x stalk & Boyken 2016 controls.")
    parser.add_argument(
        "--val-dir",
        type=Path,
        default=REPO_ROOT
        / "glyco_binders/runs/mini_gal3_v2/step_a_stalk_af3_out/mg3v2_step_a_hbnet_posctl/val_af3",
    )
    parser.add_argument(
        "--out-tsv",
        type=Path,
        default=REPO_ROOT
        / "glyco_binders/runs/mini_gal3_v2/step_a_stalk_af3_out/mg3v2_step_a_hbnet_posctl_summary.tsv",
    )
    parser.add_argument(
        "--ref-pdb-dir",
        type=Path,
        default=REPO_ROOT / "reference/literature/pdfs/boyken2016_pdbs",
    )
    args = parser.parse_args(argv)
    rows = score_step_a_directory(args.val_dir, args.out_tsv, ref_pdb_dir=args.ref_pdb_dir)
    print(f"Scored {len(rows)} AF3 outputs -> {args.out_tsv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
