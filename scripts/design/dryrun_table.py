"""Post-refold table for the MPNN -> refold -> filter dry run (filter 1 criteria applied to refolded complexes).
Stages:  convert : AF3 model.cif -> complex PDB (chains A,B) per design            (env mpnn/chai1: biopython)
         table   : join designs + score_af3 + tmol + backbone checks, add SASA/fold proxies/RMSDs, pass/fail   (env rfd4: biotite)
All filter metrics (tmol energies, contacts, SASA, Rg/SSE/clash) are computed on the tmol-FastRelaxed refolded complexes (relaxed before any filter);
pTM/pLDDT/ipSAE are the predictor's. Gates: ptm >= t AND binder pLDDT >= 100*t counted at t=0.8 and t=0.7; fold = gate-independent proxies (tmol binder-intra fa/res < 0, Rg ratio <= 1.5,
bond/chirality/clash/SSE checks); bind = N624 side chain within 4.5 A of >=1 binder residue, tmol 10 A N624-vs-binder total < 0, N624 sc buried fraction >= 0.75.
RMSDs (refold vs original RFD4 design): superpose on all 63 target CA, then binder CA RMSD, target-interface CA RMSD (target residues with any heavy atom
within 5 A of the binder in the design) and all-target CA RMSD."""
import argparse
import csv
import logging
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
log = logging.getLogger("dryrun_table")
IFACE_CUT = 5.0


def has_cp(seq: str) -> int:
    """Number of Cys + Pro residues in a one-letter sequence."""
    return sum(seq.count(c) for c in "CP")


def check_cp(seqs: list[str]) -> list[int]:
    """C/P count per sequence; raises ValueError (fail loudly) if any is non-zero or the list is empty."""
    if not seqs:
        raise ValueError("no sequences to check")
    counts = [has_cp(s) for s in seqs]
    if any(counts):
        raise ValueError(f"C/P found in designed sequences, counts {counts}")
    return counts


def gate(ptm: float, plddt100: float, t: float) -> int:
    """1 if ptm >= t and binder pLDDT (0-100 scale) >= 100*t, else 0 (NaN fails)."""
    return int(ptm >= t and plddt100 >= 100 * t)


def kabsch_rt(mob: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotation R and centroids (cm, cr) so that (x - cm) @ R + cr maps mobile onto reference; inputs [N,3] A."""
    cm, cr = mob.mean(0), ref.mean(0)
    u, _, vt = np.linalg.svd((mob - cm).T @ (ref - cr))
    d = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    return u @ d @ vt, cm, cr


def rmsd(a: np.ndarray, b: np.ndarray) -> float:
    """RMSD in A between two [N,3] arrays without fitting; NaN if shapes differ or empty."""
    return float(np.sqrt(((a - b) ** 2).sum(1).mean())) if a.shape == b.shape and len(a) else float("nan")


def interface_mask(tgt_xyz: np.ndarray, tgt_res: np.ndarray, bnd_xyz: np.ndarray, cut: float = IFACE_CUT) -> np.ndarray:
    """Per-residue bool mask (residues in order of first appearance): any heavy atom within cut A of a binder atom. tgt_xyz [N,3], tgt_res [N] ids."""
    d = np.sqrt(((tgt_xyz[:, None] - bnd_xyz[None]) ** 2).sum(-1)).min(1)
    order = list(dict.fromkeys(tgt_res.tolist()))
    near = set(tgt_res[d <= cut].tolist())
    return np.array([r in near for r in order])


def design_vs_refold(design, refold) -> dict:
    """RMSDs of refold vs design for (target, binder) AtomArrays pairs: binder CA, interface target CA, all target CA after fitting target CA."""
    (dt, db), (rt, rb) = design, refold
    ca = lambda x: x.coord[x.atom_name == "CA"]
    dtc, rtc, dbc, rbc = ca(dt), ca(rt), ca(db), ca(rb)
    if dtc.shape != rtc.shape or dbc.shape != rbc.shape:
        return {"rmsd_binder_ca": float("nan"), "rmsd_target_iface_ca": float("nan"), "rmsd_target_ca": float("nan"), "n_iface_target_res": 0}
    r, cm, cr = kabsch_rt(rtc, dtc)
    fit = lambda x: (x - cm) @ r + cr
    mask = interface_mask(dt.coord, dt.res_id, db.coord)
    return {"rmsd_binder_ca": rmsd(fit(rbc), dbc), "rmsd_target_iface_ca": rmsd(fit(rtc)[mask], dtc[mask]),
            "rmsd_target_ca": rmsd(fit(rtc), dtc), "n_iface_target_res": int(mask.sum())}


def relax_rmsd(refold, relaxed) -> dict:
    """CA RMSD (A, no fitting) of the relaxed complex vs the refold, for target and binder; NaN if CA counts differ."""
    ca = lambda x: x.coord[x.atom_name == "CA"]
    return {"relax_ca_rmsd_target": rmsd(ca(relaxed[0]), ca(refold[0])), "relax_ca_rmsd_binder": rmsd(ca(relaxed[1]), ca(refold[1]))}


def pass_flags(row: dict, min_n624: float = 0.75) -> dict:
    """Per-criterion pass/fail (0/1) plus gate counts at 0.8 and 0.7 from a merged metrics row (floats/ints)."""
    f = {"cp_ok": int(row["cp_count"] == 0), "energy_ok": int(row["binder_intra_fa_per_res"] < 0), "rg_ok": int(row["rg_ratio"] <= 1.5),
         "bond_ok": int(row["bond_ok"]), "chiral_ok": int(row["chiral_ok"]), "clash_ok": int(row["clash_ok"]), "sse_ok": int(row["sse_ok"]),
         "contact_ok": int(row["n_binder_res_4.5A_N624sc"] >= 1), "E_n624_ok": int(row["E_n624_10A"] < 0),
         "n624_buried_ok": int(row["n624_buried_frac"] >= min_n624)}
    f["fold_proxies_ok"] = int(all(f[k] for k in ("cp_ok", "energy_ok", "rg_ok", "bond_ok", "chiral_ok", "clash_ok", "sse_ok")))
    f["bind_pass"] = int(f["contact_ok"] and f["E_n624_ok"] and f["n624_buried_ok"])
    for t in (0.8, 0.7):
        f[f"gate_{t}"] = gate(row["ptm"], row["plddt_binder"], t)
        f[f"fold_pass_{t}"] = f["fold_proxies_ok"] * f[f"gate_{t}"]
        f[f"both_pass_{t}"] = f[f"fold_pass_{t}"] * f["bind_pass"]
    return f


def convert(af3_dir: Path, designs: list[dict], out: Path) -> None:
    """Write <out>/<design>.pdb (chains A,B) from each AF3 <design>_model.cif."""
    from Bio.PDB import MMCIFParser, PDBIO
    out.mkdir(parents=True, exist_ok=True)
    for r in designs:
        i = r["design_id"]
        s = MMCIFParser(QUIET=True).get_structure(i, str(af3_dir / i / f"{i}_model.cif"))
        io = PDBIO(); io.set_structure(s); io.save(str(out / f"{i}.pdb"))
        log.info("converted %s", i)


def read_tsv(p: Path) -> list[dict]:
    """Read a tsv into a list of string dicts."""
    return list(csv.DictReader(open(p), delimiter="\t"))


def num(x):
    """Convert a tsv string to int/float when possible, else keep it."""
    for t in (int, float):
        try:
            return t(x)
        except (TypeError, ValueError):
            pass
    return x


def table(a) -> list[dict]:
    """Join all per-design sources, compute SASA/fold proxies/RMSDs on the refolded complexes, return rows with pass flags."""
    import filter1b as f1b
    key = lambda p: {r["design"]: r for r in read_tsv(Path(p))}
    sc = {r["design_id"]: r for r in read_tsv(Path(a.af3_scores))}
    tm, bc = key(a.tmol), key(a.checks)
    rows = []
    for d in read_tsv(Path(a.designs)):
        i = d["design_id"]
        if "error" in sc[i] and sc[i]["error"]:
            raise RuntimeError(f"AF3 scoring failed for {i}: {sc[i]['error']}")
        rt, rb = f1b.load_complex(Path(a.refold_dir) / f"{i}.pdb")
        xt, xb = f1b.load_complex(Path(a.relaxed_dir) / f"{i}.pdb")
        dt, db = f1b.load_complex(Path(d["design_struct"]))
        row = {"design_id": i, "source_design": Path(d["design_struct"]).stem, "length": int(d["length"]), "sequence": d["sequence"],
               "cp_count": has_cp(d["sequence"])}
        row.update({k: num(sc[i][k]) for k in ("ptm", "iptm", "plddt_binder", "plddt_target", "ipsae", "ipae")})
        row.update(design_vs_refold((dt, db), (rt, rb)))
        row.update({f"relaxed_{k}": v for k, v in design_vs_refold((dt, db), (xt, xb)).items() if k.startswith("rmsd_b")})
        row.update(relax_rmsd((rt, rb), (xt, xb)))
        row.update({k: num(bc[i][k]) for k in ("bond_dev_max", "n_D_residues", "n_clash_pairs", "bond_ok", "chiral_ok", "clash_ok", "sse_ok")})
        row.update({"binder_intra_fa_per_res": num(tm[i]["binder_intra_fa_per_res"]), "E_n624_10A": num(tm[i]["total"]),
                    "n_binder_res_4.5A_N624sc": num(tm[i]["n_binder_res_4.5A_N624sc"]),
                    "min_dist_N624sc_binder": num(tm[i]["min_dist_binder_to_N624_sidechain"])})
        site, prox = f1b.site_metrics(xt, xb), f1b.fold_proxies(xb)
        row.update({"n624_buried_frac": site["n624_buried_frac"], "bsa_interface": site["bsa_interface"], "rg_ratio": prox["rg_ratio"],
                    "sse_frac": prox["sse_frac"]})
        row.update(pass_flags(row))
        rows.append(row)
    check_cp([r["sequence"] for r in rows])
    return rows


def write_rows(rows: list[dict], path: Path) -> None:
    """Write rows as tsv (floats rounded to 4 decimals)."""
    keys = list(rows[0])
    fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
    path.write_text("\t".join(keys) + "\n" + "".join("\t".join(fmt(r[k]) for k in keys) + "\n" for r in rows))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["convert", "table"])
    ap.add_argument("--designs", required=True, help="designs tsv from collect_mpnn.py")
    ap.add_argument("--af3-dir")
    ap.add_argument("--af3-scores")
    ap.add_argument("--tmol")
    ap.add_argument("--checks")
    ap.add_argument("--refold-dir", required=True, help="dir of refolded complex PDBs (written by convert)")
    ap.add_argument("--relaxed-dir", help="dir of tmol-relaxed complex PDBs (table stage)")
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    random.seed(a.seed); np.random.seed(a.seed)
    log.info("stage %s seed %d args %s numpy %s", a.stage, a.seed, vars(a), np.__version__)
    if a.stage == "convert":
        convert(Path(a.af3_dir), read_tsv(Path(a.designs)), Path(a.refold_dir))
    else:
        rows = table(a)
        write_rows(rows, Path(a.out))
        log.info("wrote %d rows to %s", len(rows), a.out)


if __name__ == "__main__":
    main()
