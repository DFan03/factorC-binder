#!/usr/bin/env bash
# Benchmark: AF2 MCMC multistate hallucination (AFhall, env afhall) vs af3_hall (AF3 v3.0.1) on the SAME task.
# Task = AFhall README flagship example: --oligo AB+,AA-,BB-  --L 50,50, loss `dual`, T_init 0.01, half_life 1000,
# mutation_rate 3-1, frequency_adjusted mutations, exclude CP (project rule), oligo weights 1,0.5,0.5, 1 recycle.
# User decision 2026-11-26: "go" (300 steps x 5 seeds); AFhall has NO licence, internal benchmark only (no redistribution).
# Usage on work (detached):  MODE=dry|full bash bench_af2_vs_af3_hall.sh
#   dry  = seed 0, 5 steps each side.  full = seeds 0..4, 300 steps each side.
# Sequential on purpose (AF2 stream first, then AF3) so per-step timing is not contaminated by our own concurrency;
# other users share the GPU, so timings are indicative only. Coexist approved by user 2026-11-26.
set -euo pipefail
export TZ=UTC
MODE="${MODE:-dry}"
DATE_UTC="$(date -u +%F)"
ROOT="${ROOT:-<DATA_ROOT>/pd/runs/${DATE_UTC}_bench_af2_vs_af3_hall_${MODE}}"
HERE=<DATA_ROOT>/protein-design/scripts/hallucination
if [[ "$MODE" == "dry" ]]; then STEPS=5; SEEDS="0"; else STEPS=300; SEEDS="0 1 2 3 4"; fi
mkdir -p "$ROOT" <DATA_ROOT>/logs <DATA_ROOT>/tmp
log(){ printf "[%s] %s\n" "$(date -u +%FT%TZ)" "$*"; }
free_check(){ # stop if <20 GB GPU memory free; foreign usage is allowed (user approved coexist)
  local free; free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  [ "$free" -ge 20000 ] || { log "STOP: only ${free} MiB GPU memory free"; exit 4; }
}
printf "arm\tseed\tsteps\tstart_utc\tend_utc\twall_sec\n" > "$ROOT/timings_bench.tsv"

# ---- AF2 arm (AFhall) -------------------------------------------------------------------------------------------
E=<DATA_ROOT>/miniforge3/envs/afhall; T=<DATA_ROOT>/pd/tools/afhall
export XLA_PYTHON_CLIENT_PREALLOCATE=false TF_CPP_MIN_LOG_LEVEL=2 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
export AF2_CODE_DIR=<DATA_ROOT>/pd/tools/alphafold_dm AF2_DATA_DIR=<DATA_ROOT>/pd/weights/af2
for S in $SEEDS; do
  free_check
  D="$ROOT/af2/seed${S}"; mkdir -p "$D"; t0=$(date +%s); a=$(date -u +%FT%TZ)
  log "AF2 seed=$S steps=$STEPS"
  # AFhall has no --seed flag (it uses np.random): seed numpy before running its main script.
  (cd "$D" && CUDA_VISIBLE_DEVICES=0 flock -s <DATA_ROOT>/tmp/gpu.lock taskset -c 0-47,96-143 \
    $E/bin/python -c "
import sys, runpy, numpy as np, random
np.random.seed(int(sys.argv[1])); random.seed(int(sys.argv[1]))
sys.argv = ['AF2_multistate_hallucination.py'] + sys.argv[2:]
sys.path.insert(0, '$T'); sys.path.insert(0, '$T/modules')
runpy.run_path('$T/AF2_multistate_hallucination.py', run_name='__main__')
" "$S" --oligo AB+,AA-,BB- --L 50,50 --oligo_weights 1,0.5,0.5 --loss dual --T_init 0.01 --half_life 1000 \
      --mutation_rate 3-1 --mutation_method frequency_adjusted --exclude_AA CP --model 4 --recycles 1 \
      --msa_clusters 1 --amber_relax 0 --steps "$STEPS" --out "$D/af2h") > "$D/log.txt" 2>&1 || log "AF2 seed=$S FAILED (see $D/log.txt)"
  printf "af2\t%s\t%s\t%s\t%s\t%d\n" "$S" "$STEPS" "$a" "$(date -u +%FT%TZ)" "$(( $(date +%s) - t0 ))" >> "$ROOT/timings_bench.tsv"
done

# ---- AF3 arm (af3_hall, parity config = same example) -----------------------------------------------------------
for S in $SEEDS; do
  free_check
  t0=$(date +%s); a=$(date -u +%FT%TZ)
  log "AF3 seed=$S steps=$STEPS"
  MODE=parity CAMPAIGN="bench_af3_seed${S}" SEED="$S" STEPS="$STEPS" RUN="$ROOT/af3/seed${S}" \
    ALLOW_FOREIGN_MAX_MIB=8000 GPU_LOCK_OK=1 bash "$HERE/run_af3_glyco_evolve.sh" > "$ROOT/af3_seed${S}.log" 2>&1 \
    || log "AF3 seed=$S FAILED (see $ROOT/af3_seed${S}.log)"
  printf "af3\t%s\t%s\t%s\t%s\t%d\n" "$S" "$STEPS" "$a" "$(date -u +%FT%TZ)" "$(( $(date +%s) - t0 ))" >> "$ROOT/timings_bench.tsv"
done
log "ALL DONE $ROOT"
cat "$ROOT/timings_bench.tsv"
