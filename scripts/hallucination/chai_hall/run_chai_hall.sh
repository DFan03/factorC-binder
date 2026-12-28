#!/usr/bin/env bash
# Launch on the work server (GPU shared: every worker process takes `flock -s` on the GPU lock itself, see chai_hall/pool.py).
# usage: run_chai_hall.sh config.yaml [key=value ...]   -> background job, log <DATA_ROOT>/logs/chai_hall_<name>.log
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CFG="$1"; shift
NAME="$(basename "$CFG" .yaml)"
export CHAI_DOWNLOADS_DIR=<DATA_ROOT>/pd/weights/chai1
export TZ=UTC
mkdir -p <DATA_ROOT>/logs
nohup taskset -c 0-47,96-143 <DATA_ROOT>/miniforge3/envs/chai1/bin/python "$HERE/run_chai_hall.py" --config "$CFG" job="$NAME" "$@" \
  > "<DATA_ROOT>/logs/chai_hall_${NAME}.stdout" 2>&1 &
echo "started pid $!; tail -f <DATA_ROOT>/logs/chai_hall_${NAME}.log"
