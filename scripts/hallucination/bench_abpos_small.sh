#!/usr/bin/env bash
# Small fast benchmark (user request 2026-11-26): AB+ only, 30+30 aa, 500 steps, seed 0, AF2 MCMC (AFhall) vs af3_hall.
# Both arms run sequentially (AF2 then AF3). Detached: setsid nohup bash <this> > <DATA_ROOT>/logs/bench_abpos_small.log 2>&1 < /dev/null &
set -euo pipefail
export TZ=UTC
STEPS="${STEPS:-500}"; S=0
ROOT="${ROOT:-<DATA_ROOT>/pd/runs/$(date -u +%F)_bench_abpos_small}"
ARMS="${ARMS:-af2,af3}"  # e.g. ARMS=af3 to rerun only the AF3 arm
HERE=<DATA_ROOT>/protein-design/scripts/hallucination
mkdir -p "$ROOT"
log(){ printf "[%s] %s\n" "$(date -u +%FT%TZ)" "$*"; }
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$free" -ge 20000 ] || { log "STOP low GPU mem $free"; exit 4; }
[ -f "$ROOT/timings_bench.tsv" ] || printf "arm\tsteps\tstart_utc\tend_utc\twall_sec\n" > "$ROOT/timings_bench.tsv"
E=<DATA_ROOT>/miniforge3/envs/afhall; T=<DATA_ROOT>/pd/tools/afhall
export XLA_PYTHON_CLIENT_PREALLOCATE=false TF_CPP_MIN_LOG_LEVEL=2 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
export AF2_CODE_DIR=<DATA_ROOT>/pd/tools/alphafold_dm AF2_DATA_DIR=<DATA_ROOT>/pd/weights/af2
if [[ ",$ARMS," == *,af2,* ]]; then
D="$ROOT/af2"; mkdir -p "$D"; t0=$(date +%s); a=$(date -u +%FT%TZ); log "AF2 start"
(cd "$D" && CUDA_VISIBLE_DEVICES=0 flock -s <DATA_ROOT>/tmp/gpu.lock taskset -c 0-47,96-143 $E/bin/python -c "
import sys, runpy, numpy as np, random
np.random.seed(int(sys.argv[1])); random.seed(int(sys.argv[1]))
sys.argv = ['AF2_multistate_hallucination.py'] + sys.argv[2:]
sys.path.insert(0, '$T'); sys.path.insert(0, '$T/modules')
runpy.run_path('$T/AF2_multistate_hallucination.py', run_name='__main__')
" "$S" --oligo AB+ --L 30,30 --loss dual --T_init 0.01 --half_life 1000 --mutation_rate 3-1 \
  --mutation_method frequency_adjusted --exclude_AA CP --model 4 --recycles 1 --msa_clusters 1 --amber_relax 0 \
  --steps "$STEPS" --out "$D/af2h") > "$D/log.txt" 2>&1 || log "AF2 FAILED"
printf "af2\t%s\t%s\t%s\t%d\n" "$STEPS" "$a" "$(date -u +%FT%TZ)" "$(( $(date +%s) - t0 ))" >> "$ROOT/timings_bench.tsv"
fi
if [[ ",$ARMS," == *,af3,* ]]; then
t0=$(date +%s); a=$(date -u +%FT%TZ); log "AF3 start"
MODE=parity CAMPAIGN=bench_abpos_af3 SEED=$S STEPS="$STEPS" RUN="$ROOT/af3" CFG="$HERE/af3_hall/config_abpos_small.yaml" \
  ALLOW_FOREIGN_MAX_MIB=8000 bash "$HERE/run_af3_glyco_evolve.sh" > "$ROOT/af3.log" 2>&1 || log "AF3 FAILED"
printf "af3\t%s\t%s\t%s\t%d\n" "$STEPS" "$a" "$(date -u +%FT%TZ)" "$(( $(date +%s) - t0 ))" >> "$ROOT/timings_bench.tsv"
fi
log "ALL DONE $ROOT"; cat "$ROOT/timings_bench.tsv"
