#!/usr/bin/env python
"""Check chai_hall's ipSAE against Dunbrack's reference ipsae.py (<DATA_ROOT>/pd/tools/ipsae_ref/ipsae.py).
A) AF3 complexes: same json PAE + cif through both implementations.  B) one Chai-1 complex: PAE written in Boltz npz format.
usage: validate_ipsae.py --config cfg.yaml --out DIR [--af3 json cif]... (env chai1, needs GPU only for part B)"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chai_hall import mcmc, metrics  # noqa: E402
from chai_hall.config import load_config, target_sequence  # noqa: E402

REF = "<DATA_ROOT>/pd/tools/ipsae_ref/ipsae.py"


def ref_ipsae(pae_file, struct, cutoff=10, dist=10):
    subprocess.run([sys.executable, REF, pae_file, struct, str(cutoff), str(dist)], check=True, capture_output=True, text=True)
    stem = struct.rsplit(".", 1)[0]
    txt = f"{stem}_{cutoff:02d}_{dist:02d}.txt"
    rows = [l.split() for l in open(txt) if l.strip() and not l.startswith("#") and not l.startswith("Chn1")]
    out = {}
    for r in rows:  # Chn1 Chn2 PAE Dist Type ipSAE ipSAE_d0chn ipSAE_d0dom ipTM_af pDockQ ...
        out[(r[0], r[1], r[4])] = float(r[5])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_af3", type=int, default=4)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = load_config(a.config, a.overrides)
    res = {"af3": [], "chai": None}
    # ---- A) AF3
    base = "<DATA_ROOT>/pd/runs/2026-11-20_N624_dryrun20_archive/refold_withCP"
    jsons = sorted(glob.glob(f"{base}/**/*_confidences.json", recursive=True))
    jsons = [j for j in jsons if "summary" not in j and "seed-" not in j][: a.n_af3]
    for j in jsons:
        cif = j.replace("_confidences.json", "_model.cif")
        d = json.load(open(j))
        pae = np.array(d["pae"])
        chains = d["token_chain_ids"]
        nt = sum(c == "A" for c in chains)
        assert chains[:nt] == ["A"] * nt, "target must be first"
        mine = metrics.ipsae(pae, nt, 10.0)
        # copy to scratch so ipsae.py outputs do not pollute the source run
        import shutil

        dst = f"{a.out}/{os.path.basename(cif)}"
        shutil.copy(cif, dst)
        shutil.copy(j, dst.replace("_model.cif", "_confidences.json"))
        ref = ref_ipsae(dst.replace("_model.cif", "_confidences.json"), dst)
        res["af3"].append(dict(file=j, n_target=nt, mine=mine, ref={f"{k[0]}-{k[1]}-{k[2]}": v for k, v in ref.items()}))
        print("AF3", os.path.basename(j), mine, ref, flush=True)
    # ---- B) Chai-1
    import fcntl

    from chai_hall import scoring
    from chai_hall.pool import GPU_LOCK
    from chai_hall.predictor import ChaiPredictor

    lock = open(GPU_LOCK, "a")
    fcntl.flock(lock, fcntl.LOCK_SH)
    target = target_sequence(cfg["target_pdb"], cfg["target_chain"])
    seq = mcmc.start_sequences(cfg, np.random.default_rng(cfg["seed"]))[0][0]
    pred = ChaiPredictor(target, cfg)
    cands = pred.fold(seq, 3, 7, f"{a.out}/chai")
    nt = len(target)
    chai = []
    for i, cif in enumerate(cands.cif_paths):
        pae = cands.pae[i].float().numpy()
        pl = cands.plddt[i].float().numpy()
        name = f"chai_s{i}"
        np.savez(f"{a.out}/pae_{name}.npz", pae=pae)
        np.savez(f"{a.out}/plddt_{name}.npz", plddt=pl)
        json.dump({"pair_chains_iptm": {"0": {"1": float(cands.ranking_data[i].ptm_scores.interface_ptm.item())}, "1": {"0": float(cands.ranking_data[i].ptm_scores.interface_ptm.item())}}},
                  open(f"{a.out}/confidence_{name}.json", "w"))
        import gemmi

        st = gemmi.read_structure(str(cif))
        st.remove_hydrogens()
        st.make_mmcif_document().write_file(f"{a.out}/{name}.cif")  # keep atom order
        ref = ref_ipsae(f"{a.out}/pae_{name}.npz", f"{a.out}/{name}.cif")
        mine = metrics.ipsae(pae, nt, 10.0)
        chai.append(dict(sample=i, mine=mine, ref={f"{k[0]}-{k[1]}-{k[2]}": v for k, v in ref.items()}))
        print("CHAI", i, mine, ref, flush=True)
    res["chai"] = chai
    json.dump(res, open(f"{a.out}/validate_ipsae.json", "w"), indent=1)


if __name__ == "__main__":
    main()
