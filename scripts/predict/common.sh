#!/bin/bash
# Shared helpers for run_{af3,chai1,boltz2}.sh (source me). UTC only. No sequence is ever echoed.
export TZ=UTC
export OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 NUMEXPR_NUM_THREADS=32
export HF_HUB_OFFLINE=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
INPUTS=${INPUTS:-<DATA_ROOT>/pd/inputs/factorC}
MODE=${MODE:-DRY}                       # DRY | FULL
SEEDS=${SEEDS:-"1 2 3"}                 # Chai-1 / Boltz-2 seeds (AF3 seeds are inside its json)
SAMPLES=${SAMPLES:-5}
if [ "$MODE" = DRY ]; then SEEDS=${SEEDS%% *}; SAMPLES=1; fi
RUN_DIR=${RUN_DIR:-<DATA_ROOT>/pd/runs/$(date -u +%F)_factorC_predict$([ "$MODE" = DRY ] && echo _dry)}
DRY_NAME=${DRY_NAME:-Sushi4_bare}

pd_init() {  # $1 = tool
  TOOL=$1; LOG=<DATA_ROOT>/logs/predict_$TOOL.log
  mkdir -p <DATA_ROOT>/logs <DATA_ROOT>/tmp "$RUN_DIR/$TOOL"
  exec > >(tee -a "$LOG") 2>&1
}
log() { echo "[$(date -u +%FT%TZ)] [$TOOL] $*"; }

gpu_lock_and_check() {
  # Shared lock (flock -s): our own jobs run side by side on the A100 (paid by time, not usage). An exclusive
  # `flock gpu.lock cmd` (smoke tests) still waits for / blocks them. Start only if enough GPU memory is free.
  exec 9><DATA_ROOT>/tmp/gpu.lock
  flock -s 9
  local need=${GPU_NEED_MB:-25000} free
  while :; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "${free:-0}" -ge "$need" ] && break
    log "waiting for GPU memory: free ${free} MiB < need ${need} MiB"; sleep 60
  done
  log "GPU shared lock taken (free ${free} MiB, need ${need} MiB)"
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
  local me pid owner
  me=$(id -un)
  for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
    owner=$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')
    if [ "$owner" != "$me" ]; then log "ABORT: GPU process $pid owned by '${owner:-unknown}', not $me"; exit 3; fi
  done
}

# select rows of a list file: DRY -> only $DRY_NAME, FULL -> all; prints tab rows
# NAMES="a b c" (space separated) restricts FULL to those rows (parallel workers / waves).
select_rows() {
  if [ "$MODE" = DRY ]; then awk -F'\t' -v n="$DRY_NAME" '$1==n' "$1"
  elif [ -n "${NAMES:-}" ]; then awk -F'\t' -v n=" $NAMES " 'index(n," "$1" ")' "$1"
  else cat "$1"; fi
}

# progress: done total start_epoch
progress() {
  local d=$1 t=$2 t0=$3 el eta
  el=$(( $(date +%s) - t0 ))
  if [ "$d" -gt 0 ]; then eta=$(( el * (t - d) / d )); else eta=NA; fi
  log "progress done=$d/$t elapsed=${el}s ETA=${eta}s"
}

# safe removal of a partial output dir (only inside the run dir)
rm_partial() { case "$1" in <DATA_ROOT>/pd/runs/*) rm -rf "$1";; *) log "refuse rm $1"; exit 4;; esac; }
