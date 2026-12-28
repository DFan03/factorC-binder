#!/usr/bin/env python
"""Noise + timing + concurrency measurement for chai_hall.
usage: measure.py --config cfg.yaml --out DIR [--workers 1,2,3] [--jobs 6]
1) noise: one start sequence scored with 5 independent seeds (n_samples=1 each) and with one 5-sample call; mean/SD per term and the SD of an
   N-sample mean, with a recommended acceptance margin.  2) timing: seconds per prediction for n_samples 1/3/5, peak GPU memory, GPU utilisation
   sampled with nvidia-smi.  3) concurrency: throughput of 1..k worker processes (each flock -s) on identical job lists."""
import argparse
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chai_hall import mcmc, scoring  # noqa: E402
from chai_hall.config import load_config, target_sequence  # noqa: E402
from chai_hall.pool import GPU_LOCK, WorkerPool  # noqa: E402

TERMS = ["plddt", "ptm", "iptm", "ipsae", "ipae", "i_con", "n624_dmin"]


class GpuSampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.v, self.stop = [], False

    def run(self):
        while not self.stop:
            try:
                o = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"], text=True).split(",")
                self.v.append((float(o[0]), float(o[1])))
            except Exception:
                pass
            time.sleep(0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", default="1,2,3")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = load_config(a.config, a.overrides)
    target = target_sequence(cfg["target_pdb"], cfg["target_chain"])
    seq = mcmc.start_sequences(cfg, np.random.default_rng(cfg["seed"]))[0][0]
    spec = scoring.parse_loss(cfg["loss"], cfg["loss_weights"])
    import fcntl

    lock = open(GPU_LOCK, "a")
    fcntl.flock(lock, fcntl.LOCK_SH)
    import torch

    from chai_hall.predictor import ChaiPredictor

    torch.set_num_threads(cfg["threads_per_worker"])
    pred = ChaiPredictor(target, cfg)
    res = {"seq": seq, "len": len(seq), "target_len": len(target)}
    t0 = time.time()
    pred.score(seq, 1, 0, f"{a.out}/warm", spec)
    res["warmup_s"] = time.time() - t0
    # timing + GPU utilisation (single process)
    gs = GpuSampler()
    gs.start()
    timing = {}
    for n in (1, 3, 5):
        ts = []
        for rep in range(2):
            r = pred.score(seq, n, 100 + rep, f"{a.out}/t{n}_{rep}", spec)
            ts.append((r["t_fold"], r["t_score"]))
        timing[n] = dict(fold_s=float(np.mean([t[0] for t in ts])), score_s=float(np.mean([t[1] for t in ts])))
    gs.stop = True
    res["timing"] = timing
    res["peak_gpu_alloc_mb"] = torch.cuda.max_memory_allocated() / 2**20
    res["gpu_util_pct_mean_single_proc"] = float(np.mean([v[0] for v in gs.v])) if gs.v else None
    res["gpu_mem_used_mb_max_total"] = float(max(v[1] for v in gs.v)) if gs.v else None
    # noise
    one = [pred.score(seq, 1, 1000 + s, f"{a.out}/n1_{s}", spec) for s in range(5)]
    five = pred.score(seq, 5, 2000, f"{a.out}/n5", spec)
    keys = TERMS + ["loss"]
    one_vals = {k: [(r["agg"][k]) for r in one] for k in keys}
    res["noise_5_independent_seeds"] = {k: dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1))) for k, v in one_vals.items()}
    res["noise_one_5sample_call"] = {k: dict(mean=float(np.mean([s[k] if k != "loss" else scoring.loss_value(s, spec) for s in five["samples"]])),
                                              sd=float(np.std([s[k] if k != "loss" else scoring.loss_value(s, spec) for s in five["samples"]], ddof=1)))
                                     for k in keys}
    sd1 = res["noise_5_independent_seeds"]["loss"]["sd"]
    sd5 = res["noise_one_5sample_call"]["loss"]["sd"]
    sd = max(sd1, sd5)
    res["loss_sd_per_sample"] = sd
    res["rec"] = {f"N={n}": dict(sd_of_mean=sd / np.sqrt(n), margin_1sd_of_difference=float(np.sqrt(2) * sd / np.sqrt(n))) for n in (1, 2, 3, 5)}
    res["gate_frac_5_seeds"] = [r["agg"]["gate_frac"] for r in one]
    res["n624_dmin_5_seeds"] = [r["agg"]["n624_dmin"] for r in one]
    json.dump(res, open(f"{a.out}/measure_single.json", "w"), indent=1)
    print(json.dumps(res, indent=1), flush=True)
    del pred
    # concurrency: free our lock holder? keep (shared) and spawn pools
    conc = {}
    for w in [int(x) for x in a.workers.split(",") if x]:
        pool = WorkerPool(w, target, cfg, spec)
        gs = GpuSampler()
        gs.start()
        jobs = [dict(seq=seq, n_samples=3, seed=5000 + i, out_dir=f"{a.out}/c{w}_{i}") for i in range(a.jobs)]
        pool.run(jobs[:w])  # warm each worker
        t0 = time.time()
        out = pool.run(jobs)
        wall = time.time() - t0
        gs.stop = True
        conc[w] = dict(wall_s=wall, s_per_pred=wall / len(jobs), gpu_util_mean=float(np.mean([v[0] for v in gs.v])) if gs.v else None,
                       peak_gpu_mb_worker=max(o.get("peak_gpu_mb", 0) for o in out), errors=sum("error" in o for o in out))
        pool.close()
        print("concurrency", w, conc[w], flush=True)
    res["concurrency_n_samples_3"] = conc
    json.dump(res, open(f"{a.out}/measure.json", "w"), indent=1)


if __name__ == "__main__":
    main()
