#!/usr/bin/env python3
"""Collect AF3 / Chai-1 / Boltz-2 Factor C predictions into one table (numpy + stdlib only; run on the server).

Per (tool, construct, seed, sample): ptm/iptm/ranking score, pLDDT at the annotated Asn sites (+ mean +-5 aa),
per-domain mean pLDDT, CA RMSD and TM-score of each domain vs AlphaFold DB AF-P28175-F1 (domain-wise superposition),
whole-chain TM/RMSD, mean PAE between domains, and SASA of each Asn (protein only and with glycans present).
Residue numbering comes from <inputs>/manifest.json (construct chains -> UniProt numbering).
"""
import argparse
import csv
import glob
import itertools
import json
import os
import re
import shlex
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

INPUTS = Path("<DATA_ROOT>/pd/inputs/factorC")
ASN_MAX_ASA = 195.0  # Tien et al. 2013 theoretical max ASA of Asn (A^2), whole residue
RADII = {"C": 1.7, "N": 1.55, "O": 1.52, "S": 1.8, "H": 1.1}
SIDE = {"CB", "CG", "OD1", "ND2"}


# ---------------------------------------------------------------- mmCIF (atom_site only)
def read_atoms(path):
    cols, rows, in_loop = [], [], False
    with open(path) as fh:
        for ln in fh:
            if ln.startswith("_atom_site."):
                cols.append(ln.strip().split(".", 1)[1]); in_loop = True
            elif in_loop and cols and (ln.startswith("_") or ln.startswith("#") or ln.startswith("loop_")):
                break
            elif in_loop and cols:
                t = shlex.split(ln)
                if len(t) == len(cols):
                    rows.append(t)
    ix = {c: i for i, c in enumerate(cols)}
    asym = "label_asym_id"
    out = []
    for t in rows:
        if t[ix.get("group_PDB", 0)] not in ("ATOM", "HETATM"):
            continue
        out.append((t[ix[asym]], t[ix["label_comp_id"]], t[ix["label_atom_id"]], t[ix["type_symbol"]],
                    t[ix["label_seq_id"]], float(t[ix["B_iso_or_equiv"]]),
                    (float(t[ix["Cartn_x"]]), float(t[ix["Cartn_y"]]), float(t[ix["Cartn_z"]]))))
    return out


def residues_by_chain(atoms, chain):
    """-> list of residues (ordered): dict(res=comp, atoms={name: (xyz, b)}) for one chain; order of appearance."""
    res, key_prev = [], None
    for ch, comp, an, el, sid, b, xyz in atoms:
        if ch != chain:
            continue
        key = (sid, comp) if sid != "." else (len(res), comp)
        if key != key_prev:
            res.append({"comp": comp, "atoms": {}}); key_prev = key
        res[-1]["atoms"].setdefault(an, (np.array(xyz), b))
    return res


# ---------------------------------------------------------------- geometry
def kabsch(P, Q):
    """Rotation/translation superposing P onto Q. Returns (R, t)."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, qc - R @ pc


def rmsd(P, Q):
    R, t = kabsch(P, Q)
    return float(np.sqrt(((P @ R.T + t - Q) ** 2).sum(1).mean()))


def tm_score(P, Q):
    """TM-score (fixed residue correspondence, normalised by len(Q)) with fragment-seeded iterative superposition."""
    L = len(Q)
    if L < 5:
        return float("nan")
    d0 = 0.5 if L <= 21 else 1.24 * (L - 15) ** (1 / 3) - 1.8
    best = 0.0
    for flen in sorted({L, max(4, L // 2), max(4, L // 4)}, reverse=True):
        for st in range(0, L - flen + 1, max(1, flen // 2)):
            idx = np.arange(st, st + flen)
            for _ in range(20):
                if len(idx) < 3:
                    break
                R, t = kabsch(P[idx], Q[idx])
                d = np.linalg.norm(P @ R.T + t - Q, axis=1)
                best = max(best, float((1 / (1 + (d / d0) ** 2)).sum() / L))
                cut = d0 + 1.5
                new = np.where(d < cut)[0]
                if len(new) == len(idx) and (new == idx).all():
                    break
                idx = new
    return best


def sasa_atoms(coords, radii, targets, n_pts=400, probe=1.4):
    """Shrake-Rupley SASA for atoms `targets` (indices) in the environment of all atoms."""
    i = np.arange(n_pts) + 0.5
    phi = np.arccos(1 - 2 * i / n_pts)
    th = np.pi * (1 + 5 ** 0.5) * i
    sph = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
    out = {}
    for a in targets:
        r = radii[a] + probe
        pts = coords[a] + r * sph
        near = np.where(np.linalg.norm(coords - coords[a], axis=1) < r + radii.max() + probe)[0]
        near = near[near != a]
        buried = np.zeros(n_pts, bool)
        for j in near:
            buried |= np.linalg.norm(pts - coords[j], axis=1) < radii[j] + probe
        out[a] = 4 * np.pi * r * r * (~buried).mean()
    return out


# ---------------------------------------------------------------- per-prediction record
def analyse_one(job):
    tool, name, seed, sample, cif, pae_path, summ, entry, man, ref = job
    atoms = read_atoms(cif)
    chains = entry["chains"]
    m0 = {c["id"]: c["start"] for c in chains}
    prot = {}  # full-precursor number -> residue dict
    for c in chains:
        for k, r in enumerate(residues_by_chain(atoms, c["id"])):
            prot[c["start"] + k] = r
    row = {"tool": tool, "construct": entry["construct"], "name": name, "glycan": entry["glycan"],
           "glycan_sites": "-".join(map(str, entry["glycan_sites"])), "seed": seed, "sample": sample,
           "msa": int(bool(entry.get("msa")))}
    row.update(summ)
    ca = {n: r["atoms"]["CA"] for n, r in prot.items() if "CA" in r["atoms"]}
    pl = {n: b for n, (_, b) in ca.items()}
    scale = 100.0 if pl and max(pl.values()) <= 1.0 else 1.0  # Boltz may store 0-1
    pl = {n: v * scale for n, v in pl.items()}
    row["mean_plddt"] = round(float(np.mean(list(pl.values()))), 2) if pl else ""

    # SASA environments
    flat, owner = [], []
    for n, r in prot.items():
        for an, (xyz, _) in r["atoms"].items():
            flat.append((xyz, an[0])); owner.append((n, an))
    n_prot_atoms = len(flat)
    gly = [(np.array(xyz), el) for ch, comp, an, el, sid, b, xyz in atoms if ch not in m0 and el != "H"]
    X = np.array([f[0] for f in flat] + [g[0] for g in gly])
    Rd = np.array([RADII.get(f[1], 1.8) for f in flat] + [RADII.get(g[1], 1.8) for g in gly])
    for n in man["sites_annotated"]:
        tag = f"N{n}"
        if n not in prot or prot[n]["comp"] != "ASN":
            continue
        row[f"plddt_{tag}"] = round(pl.get(n, float("nan")), 1)
        win = [pl[k] for k in range(n - 5, n + 6) if k in pl]
        row[f"plddt_{tag}_pm5"] = round(float(np.mean(win)), 1)
        tg = [i for i, (k, an) in enumerate(owner) if k == n]
        for lab, nat in (("prot", n_prot_atoms), ("withglycan", len(X))):
            if lab == "withglycan" and not gly:
                continue
            s = sasa_atoms(X[:nat], Rd[:nat], tg)
            row[f"sasa_{tag}_{lab}"] = round(sum(s.values()), 1)
            row[f"rsasa_{tag}_{lab}"] = round(sum(s.values()) / ASN_MAX_ASA, 3)
            row[f"sasa_sc_{tag}_{lab}"] = round(sum(v for i, v in s.items() if owner[i][1] in SIDE), 1)

    # domains
    dom_res = {}
    for d, (a, b) in man["domains"].items():
        rng = [k for k in range(a, b + 1)]
        if all(k in ca for k in rng):
            dom_res[d] = rng
            row[f"plddt_dom_{d}"] = round(float(np.mean([pl[k] for k in rng])), 1)
            if ref:
                keys = [k for k in rng if k in ref]
                P = np.array([ca[k][0] for k in keys]); Q = np.array([ref[k] for k in keys])
                row[f"rmsd_dom_{d}"] = round(rmsd(P, Q), 2)
                row[f"tm_dom_{d}"] = round(tm_score(P, Q), 3)
    if ref:
        keys = [k for k in ca if k in ref]
        P = np.array([ca[k][0] for k in keys]); Q = np.array([ref[k] for k in keys])
        row["rmsd_all"] = round(rmsd(P, Q), 2); row["tm_all"] = round(tm_score(P, Q), 3)

    # PAE between domains (protein tokens come first, chain order, one token per residue)
    if pae_path and dom_res:
        pae = np.load(pae_path)["pae"] if str(pae_path).endswith(".npz") else (
            np.load(pae_path) if str(pae_path).endswith(".npy") else np.array(json.load(open(pae_path))["pae"]))
        order = {n: i for i, n in enumerate(sorted(prot))}
        for d1, d2 in itertools.combinations(dom_res, 2):
            i1 = [order[k] for k in dom_res[d1]]; i2 = [order[k] for k in dom_res[d2]]
            row[f"pae_{d1}__{d2}"] = round(float((pae[np.ix_(i1, i2)].mean() + pae[np.ix_(i2, i1)].mean()) / 2), 2)
    return row


# ---------------------------------------------------------------- discovery of outputs
def jload(p):
    try:
        return json.load(open(p))
    except OSError:
        return {}


def discover(run, man):
    ent = {e["name"]: e for e in man["entries"]}
    jobs = []
    for d in glob.glob(f"{run}/af3/*/seed-*_sample-*"):
        name = Path(d).parent.name
        m = re.search(r"seed-(\d+)_sample-(\d+)$", d)
        s = jload(f"{d}/{name}_seed-{m[1]}_sample-{m[2]}_summary_confidences.json")
        jobs.append(("af3", name, m[1], m[2], f"{d}/{name}_seed-{m[1]}_sample-{m[2]}_model.cif",
                     f"{d}/{name}_seed-{m[1]}_sample-{m[2]}_confidences.json",
                     {k: s.get(k, "") for k in ("ptm", "iptm", "ranking_score")}))
    for cif in glob.glob(f"{run}/chai1/*/seed-*/pred.model_idx_*.cif"):
        d = Path(cif).parent; name = d.parent.name
        k = re.search(r"model_idx_(\d+)", cif)[1]
        z = np.load(d / f"scores.model_idx_{k}.npz") if (d / f"scores.model_idx_{k}.npz").exists() else {}
        jobs.append(("chai1", name, d.name[5:], k, cif, str(d / f"pae.model_idx_{k}.npy"),
                     {"ptm": float(z["ptm"].ravel()[0]) if "ptm" in z else "",
                      "iptm": float(z["iptm"].ravel()[0]) if "iptm" in z else "",
                      "ranking_score": float(z["aggregate_score"].ravel()[0]) if "aggregate_score" in z else ""}))
    for cif in glob.glob(f"{run}/boltz2/*/seed-*/predictions/*/*_model_*.cif"):
        p = Path(cif); name = p.parent.name; k = re.search(r"_model_(\d+)\.cif$", cif)[1]
        s = jload(p.parent / f"confidence_{name}_model_{k}.json")
        jobs.append(("boltz2", name, p.parents[2].name[5:], k, cif, str(p.parent / f"pae_{name}_model_{k}.npz"),
                     {"ptm": s.get("ptm", ""), "iptm": s.get("iptm", ""), "ranking_score": s.get("confidence_score", "")}))
    return [j[:6] + (j[6], ent[j[1]], man) for j in jobs if j[1] in ent]


_REF = None


def _init(ref_path):
    global _REF
    os.environ["OMP_NUM_THREADS"] = "1"
    _REF = None
    if ref_path and Path(ref_path).exists():
        _REF = {}
        res = residues_by_chain(read_atoms(ref_path), "A")
        for k, r in enumerate(res):
            if "CA" in r["atoms"]:
                _REF[k + 1] = r["atoms"]["CA"][0]


def _work(j):
    try:
        return analyse_one(j + (_REF,))
    except Exception as e:  # keep going, record the failure
        return {"tool": j[0], "name": j[1], "seed": j[2], "sample": j[3], "error": f"{type(e).__name__}: {e}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--inputs", default=str(INPUTS))
    ap.add_argument("--ref", default=str(INPUTS / "reference" / "AF-P28175-F1.cif"))
    ap.add_argument("--out")
    ap.add_argument("--procs", type=int, default=32)
    a = ap.parse_args()
    run = Path(a.run_dir)
    out = Path(a.out) if a.out else run / "analysis" / "factorC_site_confidence.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    log = open(f"<DATA_ROOT>/logs/analyse_factorC.log", "a")
    man = json.loads((Path(a.inputs) / "manifest.json").read_text())
    jobs = discover(run, man)
    if not Path(a.ref).exists():
        print(f"WARNING: reference {a.ref} missing (run fetch_afdb.sh): RMSD/TM columns will be empty", file=log)
    print(f"{time.strftime('%FT%TZ', time.gmtime())} {len(jobs)} predictions found", file=log, flush=True)
    rows = []
    with Pool(min(a.procs, 32), initializer=_init, initargs=(a.ref,)) as pool:
        for i, r in enumerate(pool.imap(_work, jobs, chunksize=2), 1):
            rows.append(r)
            if i % 25 == 0 or i == len(jobs):
                print(f"{time.strftime('%FT%TZ', time.gmtime())} analysed {i}/{len(jobs)}", file=log, flush=True)
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    rows.sort(key=lambda r: (r["tool"], r.get("name", ""), str(r["seed"]).zfill(6), str(r["sample"]).zfill(3)))
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, restval="")
        w.writeheader(); w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows, {sum('error' in r for r in rows)} errors)")


if __name__ == "__main__":
    main()
