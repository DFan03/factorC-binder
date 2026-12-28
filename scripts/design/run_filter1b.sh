#!/bin/bash
# filter 1b launcher (server). Usage: bash run_filter1b.sh <out dir> "<shards>" <nparts> [limit]
# optional 5th arg = resume round (only not-done designs are rescored). stage sasa (CPU) then nparts concurrent GPU processes (flock -s, NUMA0), then merge. Log: <DATA_ROOT>/logs/filter1b.log
set -euo pipefail
export TZ=UTC CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
OUT=$1; SH=$2; NP=$3; LIM=${4:-0}; RND=${5:-0}
H=$(cd "$(dirname "$0")/../.." && pwd); PY=<DATA_ROOT>/miniforge3/envs/rfd4/bin/python; mkdir -p "$OUT"; cd "$H"
run() { taskset -c 0-47,96-143 $PY scripts/design/filter1b.py "$@" --out "$OUT" --shards $SH --limit $LIM; }
[ -f "$OUT/sasa.tsv" ] || run sasa --nproc 64   # CPU-only stage, own processes over free cores
for i in $(seq 0 $((NP-1))); do
  ( exec 9><DATA_ROOT>/tmp/gpu.lock; flock -s 9; run binder --part $i --nparts $NP --round $RND ) &
done
wait
run merge
