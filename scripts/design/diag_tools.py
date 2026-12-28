"""Helpers for the MPNN-tune diagnosis (backbone sanity, binder-alone AF3 refold, 2-round loop). Env mpnn (numpy, biopython).
Subcommands:
  mono_inputs  <combined designs tsv> <out json dir> [seed]   AF3 json per row with ONLY chain B (single-seq, no target)
  mono_score   <combined designs tsv> <af3 dir> <out tsv>     monomer pLDDT/pTM + binder CA RMSD (no fit target: Kabsch on binder CA) vs design chain B
  pick_best    <designs tsv> <scores tsv> <out tsv> <metric>  one-row designs tsv of the row with max metric (default iptm)
  merge        <out tsv> <in1 tsv> [<in2 tsv> ...]           concatenate tsv files with identical header
Combined designs tsv columns: design_id, sequence, design_struct (RFD4 complex whose chain B is the reference), group."""
import csv
import json
import logging
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
log = logging.getLogger("diag_tools")


def read_tsv(p: str) -> list[dict]:
    """Read a tsv into a list of string dicts."""
    return list(csv.DictReader(open(p), delimiter="\t"))


def write_tsv(p: str, rows: list[dict]) -> None:
    """Write rows (same keys) as tsv, floats rounded to 3 decimals."""
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, keys, delimiter="\t"); w.writeheader()
        w.writerows({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)


def mono_inputs(designs: str, out: str, seed: int = 1) -> int:
    """Write one AF3 json per design with the binder chain only (single-sequence MSA, no templates). Hard-fails on C/P."""
    os.makedirs(out, exist_ok=True)
    rows = read_tsv(designs)
    for r in rows:
        b = r["sequence"]
        if set("CP") & set(b):
            raise ValueError(f"C/P in {r['design_id']}")
        d = {"name": r["design_id"], "modelSeeds": [seed], "dialect": "alphafold3", "version": 2, "sequences": [
            {"protein": {"id": "B", "sequence": b, "unpairedMsa": f">query\n{b}\n", "pairedMsa": "", "templates": []}}]}
        json.dump(d, open(f"{out}/{r['design_id']}.json", "w"))
    return len(rows)


def ca_rmsd_fit(pred: np.ndarray, ref: np.ndarray) -> float:
    """CA RMSD after optimal superposition of pred on ref ([N,3] each); NaN if shapes differ."""
    from score_af3 import kabsch
    if pred.shape != ref.shape or not len(ref):
        return float("nan")
    R, pc, qc = kabsch(pred, ref)
    return float(np.sqrt((((pred - pc) @ R + qc - ref) ** 2).sum(1).mean()))


def mono_score(designs: str, af3: str, out: str) -> list[dict]:
    """Monomer metrics per design: ptm, mean pLDDT (atoms), fraction residues pLDDT>70, CA RMSD (fitted) vs design chain B, Ala fraction."""
    from score_af3 import load
    res = []
    for r in read_tsv(designs):
        i = r["design_id"]; o = {"group": r["group"], "design_id": i, "source_design": os.path.basename(r["design_struct"])[:-4],
                                 "sequence": r["sequence"], "ala_frac": r["sequence"].count("A") / len(r["sequence"])}
        try:
            s = json.load(open(f"{af3}/{i}/{i}_summary_confidences.json")); c = json.load(open(f"{af3}/{i}/{i}_confidences.json"))
            pl = np.array(c["atom_plddts"])
            m = load(f"{af3}/{i}/{i}_model.cif")["B"]
            ca = np.array([x["CA"].coord for x in m if x.id[0] == " "])
            ref = np.array([x["CA"].coord for x in load(r["design_struct"])["B"] if x.id[0] == " "])
            o.update(mono_ptm=s["ptm"], mono_plddt=float(pl.mean()), mono_rmsd_to_design=ca_rmsd_fit(ca, ref))
        except Exception as e:  # keep the row, flag the error
            o["error"] = repr(e)
        res.append(o)
    write_tsv(out, res)
    return res


def pick_best(designs: str, scores: str, out: str, metric: str = "iptm") -> dict:
    """Write the single designs row whose score row has the highest metric; returns the chosen score row."""
    sc = {r["design_id"]: r for r in read_tsv(scores) if not r.get("error")}
    best = max(sc.values(), key=lambda r: float(r[metric]))
    rows = [r for r in read_tsv(designs) if r["design_id"] == best["design_id"]]
    write_tsv(out, rows)
    return best


def merge(out: str, ins: list[str]) -> None:
    """Concatenate tsv files (union of columns)."""
    write_tsv(out, [r for p in ins for r in read_tsv(p)])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "mono_inputs":
        log.info("wrote %d jsons", mono_inputs(a[0], a[1], int(a[2]) if len(a) > 2 else 1))
    elif cmd == "mono_score":
        res = mono_score(*a); log.info("scored %d, errors %d", len(res), sum("error" in r for r in res))
    elif cmd == "pick_best":
        b = pick_best(a[0], a[1], a[2], a[3] if len(a) > 3 else "iptm"); log.info("best %s", {k: b[k] for k in ("design_id", "iptm", "rmsd_binder")})
    elif cmd == "merge":
        merge(a[0], a[1:])
    else:
        sys.exit(__doc__)
