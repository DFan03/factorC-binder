#!/bin/bash
# Driver. Usage: run_all.sh DRY|FULL [tools...]   (default tools: af3 chai1 boltz2). Does everything in sequence under
# separate GPU-lock acquisitions. Start detached: setsid nohup bash run_all.sh DRY > <DATA_ROOT>/logs/predict_all.log 2>&1 < /dev/null &
# Env: RUN_DIR, WITH_MSA=1 (Chai-1/Boltz-2 '__msa' variants, FULL only, needs make_inputs --msa-variants), SEEDS, SAMPLES.
set -uo pipefail
export MODE=${1:?usage: run_all.sh DRY|FULL [tools]}; shift
case "$MODE" in DRY|FULL) ;; *) echo "MODE must be DRY or FULL"; exit 2;; esac
HERE=$(cd "$(dirname "$0")" && pwd)
TOOLS=${*:-af3 chai1 boltz2}
export TZ=UTC; export RUN_DIR=${RUN_DIR:-<DATA_ROOT>/pd/runs/$(date -u +%F)_factorC_predict$([ "$MODE" = DRY ] && echo _dry)}
PYI=<DATA_ROOT>/miniforge3/envs/torch/bin/python
echo "[$(date -u +%FT%TZ)] run_all MODE=$MODE tools=$TOOLS RUN_DIR=$RUN_DIR"
[ -s <DATA_ROOT>/pd/inputs/factorC/manifest.json ] || $PYI "$HERE/make_inputs.py" || exit 1
for t in $TOOLS; do bash "$HERE/run_$t.sh" || echo "[$t] exited non-zero"; done
echo "[$(date -u +%FT%TZ)] run_all done. Analysis: python $HERE/analyse.py --run-dir $RUN_DIR"
