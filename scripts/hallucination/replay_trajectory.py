#!/usr/bin/env python3
"""Rebuild the per-step structure trajectory of a finished af3_hall run that was produced before trajectories were always saved.

Re-predicts the ACCEPTED sequences listed in <run>/steps.jsonl (step 0 = initial sequence) with the run's own config and the
ORIGINAL per-step seeds (mcmc._step_seed(seed, 0, 1) for step 0; _step_seed(seed, step, 100) for candidate k=0 of later steps),
and writes <run>/trajectory/step_NNNN_acc_<state>.cif plus <run>/trajectory/replay_check.tsv (logged vs replayed ipTM/pLDDT, to
show how closely AF3 reproduced the original prediction). Resumable (skips steps whose CIFs exist). Run on `work`, in the af3 env:
  CUDA_VISIBLE_DEVICES=0 taskset -c 0-47,96-143 /opt/soft/anaconda3/envs/af3/bin/python replay_trajectory.py --run-dir <run>
Only valid for runs with proposals_per_step == 1 (candidate index k = 0 is then the accepted one).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from af3_hall.config import build_states_from_config  # noqa: E402
from af3_hall.mcmc import _step_seed  # noqa: E402
from af3_hall.predictor import AF3Predictor  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--tmp-root", default="<DATA_ROOT>/tmp")
    a = ap.parse_args()
    run = Path(a.run_dir)
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    if int(cfg.get("proposals_per_step", 1)) != 1:
        raise SystemExit("replay supports proposals_per_step == 1 only")
    seed = int(cfg.get("seed", 0))
    rows = [json.loads(ln) for ln in (run / "steps.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    acc = [r for r in rows if r["step"] == 0 or r["accepted"]]
    tdir = run / "trajectory"
    tdir.mkdir(exist_ok=True)
    states = build_states_from_config(cfg)
    pred = AF3Predictor(states, cfg)
    chk = tdir / "replay_check.tsv"
    new = not chk.exists()
    with chk.open("a", encoding="utf-8") as fh:
        if new:
            fh.write("step\tstate\tlogged_iptm\treplay_iptm\tlogged_plddt\treplay_plddt\n")
        for r in acc:
            step = int(r["step"])
            if all((tdir / f"step_{step:04d}_acc_{s['name']}.cif").exists() for s in states):
                continue
            sd = _step_seed(seed, 0, 1) if step == 0 else _step_seed(seed, step, 100)
            work = Path(a.tmp_root) / f"replay_{run.name}_{step:04d}"
            preds = pred.predict_all(r["protomers"], seed=sd, work_dir=work, tag=f"replay{step}")
            for sname, p in preds.items():
                shutil.copyfile(p.cif_path, tdir / f"step_{step:04d}_acc_{sname}.cif")
                lg = (r.get("states") or {}).get(sname, {})
                pl = np.nan
                try:
                    pl = float(np.mean(p.confidences["atom_plddts"])) / 100.0
                except Exception:
                    pass
                fh.write(f"{step}\t{sname}\t{lg.get('iptm', '')}\t{p.iptm_binder:.4f}\t{lg.get('plddt', '')}\t{pl:.4f}\n")
            fh.flush()
            shutil.rmtree(work, ignore_errors=True)
            print(f"replayed step {step} ({len(preds)} states)", flush=True)
    print(f"DONE {len(acc)} accepted steps -> {tdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
