#!/usr/bin/env bash
# Stage-resumable Chai-1 Multistate & 2-State (Glyco - Bare) Directed-Evolution Runner (`envs/chai1`).
# Enforces UTC logging, <DATA_ROOT>/tmp isolation (zero bare /tmp writes), nvidia-smi foreign-PID guard,
# NUMA taskset + flock -s GPU lock, .done_<stage> checkpoints, and pd_watch timings.tsv.
#
# Usage on `work`:
#   1) AFhall parity dry-run (recommended first GPU benchmark):
#        BENCH_MODE=afhall_parity MODE=dryrun setsid nohup bash <DATA_ROOT>/protein-design/scripts/hallucination/run_chai_glyco_evolve.sh \
#          > <DATA_ROOT>/logs/chai_afhall_parity_dryrun.log 2>&1 < /dev/null &
#   2) Stage-2C Glyco-Bare dry-run:
#        BENCH_MODE=glyco_delta MODE=dryrun setsid nohup bash <DATA_ROOT>/protein-design/scripts/hallucination/run_chai_glyco_evolve.sh \
#          > <DATA_ROOT>/logs/chai_glyco_evolve_dryrun.log 2>&1 < /dev/null &
#   3) Big production run (ONLY after explicit user approval of passed dry run):
#        BENCH_MODE=glyco_delta MODE=big USER_APPROVED=1 setsid nohup bash <DATA_ROOT>/protein-design/scripts/hallucination/run_chai_glyco_evolve.sh \
#          > <DATA_ROOT>/logs/chai_glyco_evolve_big.log 2>&1 < /dev/null &

set -euo pipefail
export TZ=UTC
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TMPDIR="<DATA_ROOT>/tmp"
export TEMP="<DATA_ROOT>/tmp"
export TMP="<DATA_ROOT>/tmp"
export CHAI_DOWNLOADS_DIR="${CHAI_DOWNLOADS_DIR:-<DATA_ROOT>/pd/weights/chai1}"
export CHAI_GPU_LOCK="<DATA_ROOT>/tmp/gpu.lock"

BENCH_MODE="${BENCH_MODE:-glyco_delta}"
MODE="${MODE:-dryrun}"
SEED="${SEED:-1}"
GLYCOFORM="${GLYCOFORM:-A3G0F}"
DATE_UTC="${DATE_UTC:-$(date -u +%F)}"
REPO_DIR="<DATA_ROOT>/protein-design"
HERE="$(cd "$(dirname "$0")" && pwd)"
PY_CHAI1="${PY_CHAI1:-<DATA_ROOT>/miniforge3/envs/chai1/bin/python}"
STATE_DIR="<DATA_ROOT>/tmp/pd_watch"
GPU_LOCK="<DATA_ROOT>/tmp/gpu.lock"
TS="${TS:-taskset -c 0-47,96-143}"
ALLOW_FOREIGN_MAX_MIB="${ALLOW_FOREIGN_MAX_MIB:-0}"

if [[ "$BENCH_MODE" == "afhall_parity" ]]; then
  CFG_DEFAULT="${HERE}/chai_hall/config_afhall_parity_example.yaml"
  CAMPAIGN="chai_afhall_parity"
elif [[ "$BENCH_MODE" == "glyco_delta" ]]; then
  CFG_DEFAULT="${HERE}/chai_hall/config_glyco_delta_example.yaml"
  CAMPAIGN="chai_glyco_evolve_${GLYCOFORM}"
else
  echo "[$(date -u +%FT%TZ)] ABORT: unsupported BENCH_MODE='${BENCH_MODE}' (expected afhall_parity or glyco_delta)." >&2
  exit 2
fi

CFG="${CFG:-$CFG_DEFAULT}"
RUN="${RUN:-<DATA_ROOT>/pd/runs/${DATE_UTC}_${CAMPAIGN}_${MODE}}"

if [[ "$MODE" == "dryrun" ]]; then
  STEPS="${STEPS:-5}"
  N_CHAINS="${N_CHAINS:-1}"
  PROPOSALS="${PROPOSALS:-2}"
  N_SAMPLES="${N_SAMPLES:-1}"
  WORKERS="${WORKERS:-1}"
elif [[ "$MODE" == "big" ]]; then
  if [[ "${USER_APPROVED:-0}" != "1" ]]; then
    echo "[$(date -u +%FT%TZ)] ABORT: MODE=big requires USER_APPROVED=1 after dry-run review." >&2
    exit 2
  fi
  STEPS="${STEPS:-100}"
  N_CHAINS="${N_CHAINS:-4}"
  PROPOSALS="${PROPOSALS:-4}"
  N_SAMPLES="${N_SAMPLES:-3}"
  WORKERS="${WORKERS:-2}"
else
  echo "[$(date -u +%FT%TZ)] ABORT: unsupported MODE='${MODE}' (expected dryrun or big)." >&2
  exit 2
fi

mkdir -p "$RUN" <DATA_ROOT>/logs <DATA_ROOT>/tmp "$STATE_DIR"

TIMINGS="$RUN/timings.tsv"
if [[ ! -f "$TIMINGS" ]]; then
  printf "stage\tstart_utc\tend_utc\twall_sec\n" > "$TIMINGS"
fi

log() {
  printf "[%s] [%s:%s] %s\n" "$(date -u +%FT%TZ)" "$CAMPAIGN" "$MODE" "$*"
}

write_watch_state() {
  local stg="$1" msg="$2"
  local tmp_file="${STATE_DIR}/${CAMPAIGN}_${MODE}.status.$$"
  printf "%s\t%s\t%s\n" "$(date -u +%FT%TZ)" "$stg" "$msg" > "$tmp_file"
  mv -f "$tmp_file" "${STATE_DIR}/${CAMPAIGN}_${MODE}.status"
}

check_gpu_clean() {
  local me foreign_mib=0 foreign_list="" pid mib owner
  me="$(id -un)"
  while IFS=',' read -r pid mib; do
    pid="${pid// /}"
    mib="${mib// /}"
    [[ "$pid" =~ ^[0-9]+$ ]] || continue
    owner="$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ' || true)"
    [[ -n "$owner" && "$owner" != "$me" ]] || continue
    [[ "$mib" =~ ^[0-9]+$ ]] || mib=0
    foreign_mib=$((foreign_mib + mib))
    foreign_list="${foreign_list:+${foreign_list},}${pid}(${owner}:${mib}MiB)"
  done < <(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null || true)

  if [[ -n "$foreign_list" ]]; then
    if [[ "$ALLOW_FOREIGN_MAX_MIB" -gt 0 && "$foreign_mib" -le "$ALLOW_FOREIGN_MAX_MIB" ]]; then
      log "COEXIST: foreign GPU usage ${foreign_mib} MiB <= ${ALLOW_FOREIGN_MAX_MIB} MiB (${foreign_list})"
    else
      log "ABORT: foreign GPU process detected (${foreign_list}); stop and notify user."
      exit 3
    fi
  fi
}

run_stage() {
  local stage_name="$1"
  local needs_gpu="$2"
  shift 2
  local done_flag="${RUN}/.done_${stage_name}"

  if [[ -f "$done_flag" ]]; then
    log "SKIP ${stage_name} (checkpoint exists: ${done_flag})"
    return 0
  fi

  if [[ "$needs_gpu" == "gpu" ]]; then
    check_gpu_clean
  fi

  local t_start_iso t0 t_end_iso t1 wall
  t_start_iso="$(date -u +%FT%TZ)"
  t0="$(date +%s)"
  log "START ${stage_name} (bench=${BENCH_MODE}, steps=${STEPS}, chains=${N_CHAINS}, workers=${WORKERS}, seed=${SEED})"
  write_watch_state "$stage_name" "RUNNING"

  if [[ "$needs_gpu" == "gpu" ]]; then
    flock -s "$GPU_LOCK" $TS "$@"
  else
    $TS "$@"
  fi

  t_end_iso="$(date -u +%FT%TZ)"
  t1="$(date +%s)"
  wall=$((t1 - t0))
  printf "%s\t%s\t%s\t%d\n" "$stage_name" "$t_start_iso" "$t_end_iso" "$wall" >> "$TIMINGS"
  touch "$done_flag"
  write_watch_state "$stage_name" "DONE (${wall}s)"
  log "DONE ${stage_name} in ${wall}s"
}

EXTRA_ARGS=(
  --config "$CFG"
  --run-dir "$RUN"
  --steps "$STEPS"
  --proposals-per-step "$PROPOSALS"
  --n-samples "$N_SAMPLES"
  --workers "$WORKERS"
  --seed "$SEED"
  "n_chains=${N_CHAINS}"
  "job=${CAMPAIGN}_${MODE}"
)

if [[ "$BENCH_MODE" == "glyco_delta" ]]; then
  EXTRA_ARGS+=(--glycoform "$GLYCOFORM")
fi

run_stage "stage1_chai_evolve" "gpu" "$PY_CHAI1" "${HERE}/run_chai_glyco_evolve.py" "${EXTRA_ARGS[@]}" "$@"

touch "${RUN}/.done_all"
log "PIPELINE COMPLETE: ${RUN} (bench=${BENCH_MODE}, mode=${MODE})"
