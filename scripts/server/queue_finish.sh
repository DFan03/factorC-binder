#!/bin/bash
# Self-finishing bare-run queue (server side). Waits for the worker scripts, retries unfinished tasks once (all runners are
# resumable), checks completeness, rebuilds figures + RMSD heatmaps, and writes <DATA_ROOT>/logs/QUEUE_STATUS
# ("DONE ..." or "FAILED: <missing>"). Usage: setsid nohup bash queue_finish.sh <pid-to-wait-for>... < /dev/null &
export TZ=UTC
R=<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict; I=<DATA_ROOT>/pd/inputs/factorC
P=<DATA_ROOT>/protein-design/scripts/predict; S=<DATA_ROOT>/logs/QUEUE_STATUS
rm -f $S
for p in "$@"; do while kill -0 "$p" 2>/dev/null; do sleep 60; done; done
missing() {
  for n in $(cut -f1 $I/list_af3.tsv); do [ -s $R/af3/$n/${n}_ranking_scores.csv ] || echo "af3:$n"; done
  for n in $(cut -f1 $I/list_chai1.tsv); do [ -f $R/chai1/$n/DONE ] || echo "chai1:$n"; done
  for n in $(cut -f1 $I/list_boltz2.tsv); do for s in 1 2 3; do [ -f $R/boltz2/$n/seed-$s/DONE ] || echo "boltz2:$n:s$s"; done; done
}
M=$(missing)
if [ -n "$M" ]; then   # one retry pass, 3 tools in parallel
  export RUN_DIR=$R MODE=FULL SKIP_REGEN=1
  bash $P/run_af3.sh > <DATA_ROOT>/logs/retry_af3.out 2>&1 &
  bash $P/run_chai1.sh > <DATA_ROOT>/logs/retry_chai1.out 2>&1 &
  bash $P/run_boltz2.sh > <DATA_ROOT>/logs/retry_boltz2.out 2>&1 &
  wait; M=$(missing)
fi
if [ -n "$M" ]; then echo "FAILED $(date -u +%FT%TZ): $(echo $M | tr '\n' ' ')" > $S; exit 1; fi
source <DATA_ROOT>/miniforge3/etc/profile.d/conda.sh && conda activate pymol
export QT_QPA_PLATFORM=offscreen
{ python $P/collect_align.py && python $P/make_figures.py && python $P/compare_models.py; } > <DATA_ROOT>/logs/final_figures.log 2>&1 \
  && echo "DONE $(date -u +%FT%TZ): all bare models complete, figures in pd/runs/factorC_all/figures + compare" > $S \
  || echo "FAILED $(date -u +%FT%TZ): models complete but figure step failed (logs/final_figures.log)" > $S
