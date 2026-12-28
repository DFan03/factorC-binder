#!/usr/bin/env python3
"""Compute Overath et al. (2025) metrics on all 16 delivered N624-B02 binders on `work`.

Computes per delivered His6 Sushi4 AF3 model:
- Dunbrack/Overath ipSAE_A2B, ipSAE_B2A, ipSAE_min, ipSAE_max (PAE cutoff 10.0 A)
- Rosetta 3.13 InterfaceAnalyzer (dG_separated, dSASA_int, dG_separated/dSASAx100,
  sc_value, hbonds_int, delta_unsatHbonds, packstat)
- tmol 0.2.0 beta2016 E_interface_total (on tmol-relaxed complex) + Biotite ProtOr dSASA
  and E_interface_total / dSASA * 100.

Outputs clean TSV to stdout; diagnostics to stderr.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import biotite.structure as bs
import biotite.structure.io.pdb as pdbio
import biotite.structure.io.pdbx as pdbx
import numpy as np
import torch

from rfproteina.metrics.physics import tmol_ddg_core as tm

BASE = Path("<DATA_ROOT>/pd/runs/2026-11-24_N624_histag_full")
ROSETTA_BIN = Path(
    "/opt/soft/rosetta/rosetta_bin_linux_2021.16.61629_bundle/main/source/bin/InterfaceAnalyzer.mpi.linuxgccrelease"
)
ROSETTA_DB = Path(
    "/opt/soft/rosetta/rosetta_bin_linux_2021.16.61629_bundle/main/database"
)
WORKDIR = Path("<DATA_ROOT>/tmp/b02_overath")

# (name, internal_id, winner_cid, af3_s4_subdir, delivered_plddt, delivered_iptm, delivered_ipsae)
DELIVERED: list[tuple[str, str, str, str, float, float, float]] = [
    ("BB01-A", "s14_binder_20_s14", "bb01-a_n_hlx12_sol", "helix_af3_s4_out", 91.59, 0.8100, 0.5636),
    ("BB02-A", "s15_binder_22_s7", "bb02-a_c_his", "af3_s4_out", 90.99, 0.7900, 0.5451),
    ("BB23-A", "arm2_shard5_binder_10_s9", "bb23-a_n_his", "af3_s4_out", 89.46, 0.7700, 0.5490),
    ("BB23-B", "arm2_shard5_binder_10_sol3", "bb23-b_n_his", "af3_s4_out", 88.32, 0.7700, 0.5182),
    ("BB23-C", "arm2_shard5_binder_10_sol8", "bb23-c_n_his", "af3_s4_out", 83.13, 0.6800, 0.4119),
    ("BB24-A", "arm2_shard4_binder_6_sol8", "bb24-a_n_his", "af3_s4_out", 84.90, 0.4700, 0.0213),
    ("BB25-A", "arm2_shard8_binder_14_sol5", "bb25-a_c_his", "af3_s4_out", 91.79, 0.8500, 0.6532),
    ("BB25-B", "arm2_shard8_binder_14_sol4", "bb25-b_c_his", "af3_s4_out", 86.89, 0.6200, 0.1686),
    ("BB25-C", "arm2_shard8_binder_14_sol2", "bb25-c_c_short_gs", "rescue_af3_s4_out", 86.57, 0.4800, 0.0503),
    ("BB25-D", "arm2_shard8_binder_14_sol8", "bb25-d_n_his", "af3_s4_out", 85.30, 0.5000, 0.0260),
    ("BB25-E", "arm2_shard8_binder_14_sol6", "bb25-e_c_his_junc1", "rescue_af3_s4_out", 84.83, 0.4900, 0.0612),
    ("BB26-A", "arm2_shard6_binder_9_sol1", "bb26-a_c_his", "af3_s4_out", 89.89, 0.7700, 0.5296),
    ("BB26-B", "arm2_shard6_binder_9_sol6", "bb26-b_c_his", "af3_s4_out", 91.35, 0.7500, 0.4078),
    ("BB27-A", "arm2_shard15_binder_13_sol2", "bb27-a_n_his", "af3_s4_out", 88.76, 0.7100, 0.2432),
    ("BB28-A", "arm2_shard13_binder_47_sol1", "bb28-a_c_his", "af3_s4_out", 88.96, 0.6400, 0.3013),
    ("RFD4-25A", "rfd4raw_0cp_arm2_shard8_binder_14", "rfd4-25a_c_his_junc2", "rescue_af3_s4_out", 93.44, 0.8500, 0.6425),
]


def ipsae_directed(pae: np.ndarray, nA: int, cutoff: float = 10.0) -> tuple[float, float, float, float]:
    """Return (ipSAE_A2B, ipSAE_B2A, ipSAE_min, ipSAE_max) using Dunbrack/Overath formula."""
    def _d0(L: int) -> float:
        return 1.24 * (max(L, 27) - 15) ** (1.0 / 3.0) - 1.8

    def _dir(blk: np.ndarray) -> float:
        best = 0.0
        for i in range(blk.shape[0]):
            v = blk[i] < cutoff
            if v.any():
                d0 = _d0(int(v.sum()))
                val = float((1.0 / (1.0 + (blk[i][v] / d0) ** 2)).mean())
                if val > best:
                    best = val
        return best

    a2b = _dir(pae[:nA, nA:])
    b2a = _dir(pae[nA:, :nA])
    return a2b, b2a, min(a2b, b2a), max(a2b, b2a)


def biotite_dsasa(arr: bs.AtomArray) -> float:
    """Compute buried interface SASA (A^2) = SASA(A) + SASA(B) - SASA(AB) using ProtOr radii."""
    heavy = arr[~arr.hetero & (arr.element != "H")]
    a = heavy[heavy.chain_id == "A"]
    b = heavy[heavy.chain_id == "B"]
    ab = bs.concatenate([a, b])
    sa = float(np.nansum(bs.sasa(a, vdw_radii="ProtOr")))
    sb = float(np.nansum(bs.sasa(b, vdw_radii="ProtOr")))
    sab = float(np.nansum(bs.sasa(ab, vdw_radii="ProtOr")))
    return sa + sb - sab


def find_relaxed_pdb(cid: str) -> Path | None:
    for sub in ("tmol_relaxed", "rescue_tmol_relaxed", "helix_tmol_relaxed", "relaxed", "rescue_relaxed", "helix_relaxed"):
        p = BASE / sub / f"{cid}.pdb"
        if p.exists():
            return p
    for p in BASE.rglob(f"{cid}.pdb"):
        if "relax" in p.parent.name.lower():
            return p
    return None


def compute_tmol_e_interface(struct_path: Path, sfxn, dev: torch.device, do_relax: bool) -> float:
    if struct_path.suffix == ".cif":
        arr = pdbx.get_structure(pdbx.CIFFile.read(str(struct_path)), model=1)
    else:
        arr = pdbio.get_structure(pdbio.PDBFile.read(str(struct_path)), model=1)
    arr = arr[~arr.hetero & np.isin(arr.chain_id, ["A", "B"])]
    prep = tm.prepare_tmol_atom_array(arr)
    ps = tm.pose_stack_from_atom_array(prep, dev)
    if do_relax:
        with torch.inference_mode(False), torch.enable_grad():
            ps = tm.relax_pose_stack(ps, sfxn, cartesian=True, num_repeats=2)
    with torch.no_grad():
        bp = sfxn.render_block_pair_scoring_module(ps)(ps.coords, sum_terms=False)[:, 0]
    bp = (bp + bp.transpose(-1, -2)).detach().cpu().numpy()
    # Map chain A vs chain B block indices
    starts = bs.get_residue_starts(arr, add_exclusive_stop=False)
    nA_res = int(np.sum(arr.chain_id[starts] == "A"))
    n_tot = int(ps.block_type_ind.shape[1])
    assert n_tot == len(starts), f"tmol block mismatch: {n_tot} vs {len(starts)}"
    ta = np.arange(0, nA_res)
    tb = np.arange(nA_res, n_tot)
    E = bp.sum(0)[np.ix_(ta, tb)]
    return float(E.sum())


def run_rosetta_ia(pdb_paths: list[Path], out_sc: Path) -> dict[str, dict[str, float]]:
    if out_sc.exists():
        out_sc.unlink()
    cmd = [
        str(ROSETTA_BIN),
        "-database", str(ROSETTA_DB),
        "-s", *[str(p) for p in pdb_paths],
        "-interface", "A_B",
        "-pack_input", "false",
        "-pack_separated", "true",
        "-compute_packstat", "true",
        "-add_regular_scores_to_scorefile", "false",
        "-out:file:score_only", str(out_sc),
        "-mute", "all",
    ]
    env = dict(os.environ, OMPI_MCA_btl="^openib")
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0 or not out_sc.exists():
        sys.stderr.write(f"ROSETTA_ERR rc={res.returncode}\nSTDOUT:{res.stdout[-500:]}\nSTDERR:{res.stderr[-500:]}\n")
        raise RuntimeError(f"Rosetta InterfaceAnalyzer failed (rc={res.returncode})")

    parsed: dict[str, dict[str, float]] = {}
    headers: list[str] = []
    for ln in out_sc.read_text(encoding="utf-8").splitlines():
        if not ln.startswith("SCORE:"):
            continue
        toks = ln.split()
        if "description" in toks:
            headers = toks[1:]
            continue
        if not headers or len(toks) - 1 != len(headers):
            continue
        row = dict(zip(headers, toks[1:]))
        desc = row["description"]
        if desc.endswith("_0001"):
            desc = desc[:-5]
        parsed[desc] = {k: float(v) for k, v in row.items() if k != "description"}
    return parsed


def main() -> int:
    WORKDIR.mkdir(parents=True, exist_ok=True)
    pdb_dir = WORKDIR / "pdbs"
    pdb_dir.mkdir(parents=True, exist_ok=True)

    # 1. Convert all 16 AF3 CIFs to clean PDBs + compute ipSAE & Biotite dSASA
    meta: list[dict[str, object]] = []
    pdb_list: list[Path] = []
    for name, internal_id, cid, sub, deliv_plddt, deliv_iptm, deliv_ipsae in DELIVERED:
        af3_dir = BASE / sub / cid
        cif_p = af3_dir / f"{cid}_model.cif"
        cj_p = af3_dir / f"{cid}_confidences.json"
        sj_p = af3_dir / f"{cid}_summary_confidences.json"
        if not (cif_p.exists() and cj_p.exists() and sj_p.exists()):
            raise FileNotFoundError(f"Missing AF3 files for {name} ({cid}) in {af3_dir}")

        arr = pdbx.get_structure(pdbx.CIFFile.read(str(cif_p)), model=1)
        arr_ab = arr[~arr.hetero & np.isin(arr.chain_id, ["A", "B"])]
        pdb_out = pdb_dir / f"{cid}.pdb"
        pf = pdbio.PDBFile()
        pdbio.set_structure(pf, arr_ab)
        pf.write(str(pdb_out))
        pdb_list.append(pdb_out)

        starts = bs.get_residue_starts(arr_ab, add_exclusive_stop=False)
        nA = int(np.sum(arr_ab.chain_id[starts] == "A"))
        cj = json.loads(cj_p.read_text(encoding="utf-8"))
        sj = json.loads(sj_p.read_text(encoding="utf-8"))
        pae = np.asarray(cj["pae"], dtype=np.float64)
        a2b, b2a, ip_min, ip_max = ipsae_directed(pae, nA, cutoff=10.0)
        dsasa = biotite_dsasa(arr_ab)

        diff_min = abs(ip_min - deliv_ipsae)
        if diff_min > 0.001:
            sys.stderr.write(f"WARN {name}: ipSAE_min={ip_min:.4f} vs delivered={deliv_ipsae:.4f} (diff={diff_min:.4f})\n")

        meta.append({
            "name": name,
            "internal_id": internal_id,
            "cid": cid,
            "cif_p": cif_p,
            "plddt": deliv_plddt,
            "iptm": float(sj["iptm"]),
            "delivered_ipsae": deliv_ipsae,
            "ipSAE_max": ip_max,
            "ipSAE_min": ip_min,
            "ipSAE_A2B": a2b,
            "ipSAE_B2A": b2a,
            "biotite_dSASA": dsasa,
        })

    # 2. Run Rosetta 3.13 InterfaceAnalyzer on all 16 PDBs in one batch
    sys.stderr.write(f"Running Rosetta InterfaceAnalyzer on {len(pdb_list)} PDBs...\n")
    ia_map = run_rosetta_ia(pdb_list, WORKDIR / "b02_ia.sc")
    sample_keys = sorted(next(iter(ia_map.values())).keys()) if ia_map else []
    sys.stderr.write(f"Rosetta InterfaceAnalyzer done: {len(ia_map)}/16 parsed; keys={sample_keys}\n")

    # 3. Compute tmol E_interface_total on relaxed complexes
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sfxn = tm.beta2016_score_function(dev)
    cols = [
        "name", "internal_id", "plddt", "iptm", "delivered_ipsae",
        "ipSAE_max", "ipSAE_min", "ipSAE_A2B", "ipSAE_B2A",
        "rosetta_dG_separated", "rosetta_dSASA_int", "rosetta_dG_dSASA_x100",
        "rosetta_sc_value", "rosetta_hbonds_int", "rosetta_delta_unsat", "rosetta_packstat",
        "tmol_E_interface_total", "biotite_dSASA", "tmol_E_per_dSASA_x100",
    ]
    out_tsv = WORKDIR / "n624_b02_overath_metrics.tsv"
    with out_tsv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for m in meta:
            cid = str(m["cid"])
            rel_p = find_relaxed_pdb(cid)
            if rel_p is not None:
                e_tot = compute_tmol_e_interface(rel_p, sfxn, dev, do_relax=False)
                src_tag = f"existing_relaxed({rel_p.parent.name})"
            else:
                e_tot = compute_tmol_e_interface(Path(str(m["cif_p"])), sfxn, dev, do_relax=True)
                src_tag = "fresh_relax"
            sys.stderr.write(f"  {m['name']:10s} {cid:22s} tmol={src_tag} E_int={e_tot:.2f}\n")

            ia = ia_map[cid]
            dsasa = float(m["biotite_dSASA"])
            e_per = 100.0 * e_tot / dsasa if dsasa > 1e-6 else float("nan")
            w.writerow({
                "name": m["name"],
                "internal_id": m["internal_id"],
                "plddt": f"{float(m['plddt']):.2f}",
                "iptm": f"{float(m['iptm']):.4f}",
                "delivered_ipsae": f"{float(m['delivered_ipsae']):.4f}",
                "ipSAE_max": f"{float(m['ipSAE_max']):.4f}",
                "ipSAE_min": f"{float(m['ipSAE_min']):.4f}",
                "ipSAE_A2B": f"{float(m['ipSAE_A2B']):.4f}",
                "ipSAE_B2A": f"{float(m['ipSAE_B2A']):.4f}",
                "rosetta_dG_separated": f"{ia.get('dG_separated', float('nan')):.3f}",
                "rosetta_dSASA_int": f"{ia.get('dSASA_int', float('nan')):.2f}",
                "rosetta_dG_dSASA_x100": f"{ia.get('dG_separated/dSASAx100', float('nan')):.3f}",
                "rosetta_sc_value": f"{ia.get('sc_value', float('nan')):.4f}",
                "rosetta_hbonds_int": f"{int(round(ia.get('hbonds_int', 0.0)))}",
                "rosetta_delta_unsat": f"{int(round(ia.get('delta_unsatHbonds', 0.0)))}",
                "rosetta_packstat": f"{ia.get('packstat', float('nan')):.4f}",
                "tmol_E_interface_total": f"{e_tot:.3f}",
                "biotite_dSASA": f"{dsasa:.2f}",
                "tmol_E_per_dSASA_x100": f"{e_per:.3f}",
            })
    print("===TSV_BEGIN===")
    print(out_tsv.read_text(encoding="utf-8"), end="")
    print("===TSV_END===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
