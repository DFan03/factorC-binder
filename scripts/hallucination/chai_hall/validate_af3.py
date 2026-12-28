#!/usr/bin/env python
"""Held-out check: re-predict the final candidates with AF3 (single-sequence binder, cached target MSA; same inputs as scripts/design) and report the
SAME terms as chai_hall (binder pLDDT, ptm, iptm, ipSAE, interface PAE, i_con, gates, loss) next to the Chai-1 final scores.
usage: validate_af3.py RUN_DIR [--workers 2] [--samples 1]      (env chai1; AF3 runs via scripts/design/run_af3_parallel.sh, each worker flock -s)"""
import argparse
import csv
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chai_hall import metrics, scoring  # noqa: E402
from chai_hall.config import load_config  # noqa: E402
from chai_hall.structure import load_complex  # noqa: E402

DESIGN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "design")
MSA = "<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3_msa_cache/msa_full/msa_full_data.json"


def score_af3_dir(out_dir, name, cfg, spec):
    s = json.load(open(f"{out_dir}/{name}/{name}_summary_confidences.json"))
    c = json.load(open(f"{out_dir}/{name}/{name}_confidences.json"))
    cx = load_complex(f"{out_dir}/{name}/{name}_model.cif")
    pae = np.array(c["pae"])
    nt = cx.target.n_res
    assert pae.shape[0] == nt + cx.binder.n_res, "token count != residue count"
    pl = np.array(c["atom_plddts"]) / 100.0 if max(c["atom_plddts"]) > 1.5 else np.array(c["atom_plddts"])
    ch = np.array(c["atom_chain_ids"])
    t = {"plddt": float(pl[ch == "B"].mean()), "ptm": s["ptm"], "iptm": s["iptm"], "pae": float(pae.mean()), "ipae": metrics.interface_pae(pae, nt),
         "i_con": metrics.i_con(cx, cfg["i_con_cutoff"], cfg["i_con_k"])}
    t.update(metrics.ipsae(pae, nt, cfg["ipsae_pae_cutoff"]))
    t["rg_ratio"], t["clash_per_res"] = metrics.intra_proxy(cx)
    t.update(metrics.n624_gate(cx, cfg["site_index"], cfg["site_resname"], cfg["n624_contact_dist"], cfg["interface_cb_dist"], cfg["n624_min_binder_res"]))
    t["loss"] = scoring.loss_value(t, spec)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--samples", type=int, default=1)
    a = ap.parse_args()
    cfg = load_config(None, [])
    cfg.update({k: v for k, v in json.load(open(f"{a.run_dir}/config.json")).items() if k in cfg and k not in ("force_proposals",)})
    spec = scoring.parse_loss(cfg["loss"], cfg["loss_weights"])
    cands = list(csv.DictReader(open(f"{a.run_dir}/candidates.tsv"), delimiter="\t"))
    af3 = f"{a.run_dir}/af3"
    os.makedirs(af3, exist_ok=True)
    with open(f"{af3}/designs.tsv", "w") as fh:
        fh.write("arm\tdesign_id\tlength\tsequence\n")
        for r in cands:
            fh.write(f"chai_hall\tcand{int(r['rank']):02d}\t{len(r['sequence'])}\t{r['sequence']}\n")
    subprocess.run([sys.executable, f"{DESIGN}/make_af3_inputs.py", f"{af3}/designs.tsv", MSA, f"{af3}/in", "1"], check=True)
    env = dict(os.environ, S=str(a.samples))
    subprocess.run(["bash", f"{DESIGN}/run_af3_parallel.sh", f"{af3}/in", f"{af3}/out", str(a.workers)], check=True, env=env)
    rows = []
    for r in cands:
        name = f"cand{int(r['rank']):02d}"
        t = score_af3_dir(f"{af3}/out", name, cfg, spec)
        rows.append(dict(rank=r["rank"], sequence=r["sequence"], **{f"chai_{k}": r[k] for k in ("final_loss", "plddt", "ptm", "iptm", "ipsae", "ipae", "n624_dmin", "gate_frac")},
                         **{f"af3_{k}": f"{t[k]:.4f}" if isinstance(t[k], float) else t[k] for k in ("loss", "plddt", "ptm", "iptm", "ipsae", "ipae", "n624_dmin", "gate_pass")}))
    with open(f"{a.run_dir}/af3_vs_chai.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(open(f"{a.run_dir}/af3_vs_chai.tsv").read())


if __name__ == "__main__":
    main()
