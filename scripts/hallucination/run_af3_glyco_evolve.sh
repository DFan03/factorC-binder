#!/usr/bin/env bash
# Resumable runner for af3_hall (AFhall parity benchmark & Stage 2C glyco-delta MCMC evolution).
# Enforces UTC timestamps, envs/af3, <DATA_ROOT>/tmp isolation, nvidia-smi guard,
# NUMA Node 0 taskset + flock -s GPU lock, .done_<stage> markers, and pd_watch timings.tsv.
#
# Usage on `work`:
#   1) AFhall parity benchmark (first live GPU validation):
#      MODE=parity bash <DATA_ROOT>/protein-design/scripts/hallucination/run_af3_glyco_evolve.sh
#   2) Stage 2C glyco-delta dry run:
#      MODE=dryrun CFG=/path/to/glyco.yaml bash .../run_af3_glyco_evolve.sh
#   3) Full production evolution (ONLY after explicit user approval of dry run):
#      MODE=big USER_APPROVED=1 CFG=/path/to/glyco.yaml bash .../run_af3_glyco_evolve.sh

set -euo pipefail
export TZ=UTC
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TMPDIR="<DATA_ROOT>/tmp"
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "$0")" && pwd)"
CAMPAIGN="${CAMPAIGN:-af3_glyco_evolve}"
MODE="${MODE:-dryrun}"
SEED="${SEED:-0}"
DATE_UTC="${DATE_UTC:-$(date -u +%F)}"
RUN="${RUN:-<DATA_ROOT>/pd/runs/${DATE_UTC}_${CAMPAIGN}_${MODE}}"

AF3_ENV="${AF3_ENV:-/opt/soft/anaconda3/envs/af3}"
export PATH="${AF3_ENV}/bin:${PATH}"
PY="${AF3_ENV}/bin/python"
JAX_CACHE_DIR="<DATA_ROOT>/tmp/jax_cache_af3"
STATE_DIR="<DATA_ROOT>/tmp/pd_watch"
GPU_LOCK="<DATA_ROOT>/tmp/${CAMPAIGN}_gpu.lock"
TS="${TS:-taskset -c 0-47,96-143}"
ALLOW_FOREIGN_MAX_MIB="${ALLOW_FOREIGN_MAX_MIB:-0}"
PARITY_CFG="${HERE}/af3_hall/config_afhall_parity_example.yaml"
CFG="${CFG:-}"

if [[ "$MODE" == "parity" ]]; then
  CFG="${CFG:-$PARITY_CFG}"
  STEPS="${STEPS:-100}"
elif [[ "$MODE" == "dryrun" ]]; then
  STEPS="${STEPS:-5}"
elif [[ "$MODE" == "big" ]]; then
  if [[ "${USER_APPROVED:-0}" != "1" ]]; then
    echo "[$(date -u +%FT%TZ)] ABORT: MODE=big requires USER_APPROVED=1 after dry-run review." >&2
    exit 2
  fi
  STEPS="${STEPS:-100}"
else
  echo "[$(date -u +%FT%TZ)] ABORT: unsupported MODE='${MODE}' (expected parity, dryrun, or big)." >&2
  exit 2
fi

mkdir -p "$RUN" <DATA_ROOT>/logs <DATA_ROOT>/tmp "$JAX_CACHE_DIR" "$STATE_DIR"

TIMINGS="$RUN/timings.tsv"
if [[ ! -f "$TIMINGS" ]]; then
  printf "stage\tstart_utc\tend_utc\twall_sec\n" > "$TIMINGS"
fi

log() {
  printf "[%s] [%s:%s] %s\n" "$(date -u +%FT%TZ)" "$CAMPAIGN" "$MODE" "$*"
}

write_watch_state() {
  local stg="$1" msg="$2"
  local tmp="${STATE_DIR}/${CAMPAIGN}_${MODE}.status.$$"
  printf "%s\t%s\t%s\n" "$(date -u +%FT%TZ)" "$stg" "$msg" > "$tmp"
  mv -f "$tmp" "${STATE_DIR}/${CAMPAIGN}_${MODE}.status"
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
  shift
  local done_flag="${RUN}/.done_${stage_name}"
  if [[ -f "$done_flag" ]]; then
    log "SKIP ${stage_name} (checkpoint exists: ${done_flag})"
    return 0
  fi

  check_gpu_clean
  local t_start_iso t0 t_end_iso t1 wall
  t_start_iso="$(date -u +%FT%TZ)"
  t0="$(date +%s)"
  log "START ${stage_name} (seed=${SEED}, steps=${STEPS})"
  write_watch_state "$stage_name" "RUNNING"

  flock -s "$GPU_LOCK" $TS "$@"

  t_end_iso="$(date -u +%FT%TZ)"
  t1="$(date +%s)"
  wall=$((t1 - t0))
  printf "%s\t%s\t%s\t%d\n" "$stage_name" "$t_start_iso" "$t_end_iso" "$wall" >> "$TIMINGS"
  touch "$done_flag"
  write_watch_state "$stage_name" "DONE (${wall}s)"
  log "DONE ${stage_name} in ${wall}s"
}

ARGS=(
  "$PY" "${HERE}/run_af3_glyco_evolve.py"
  --out-dir "$RUN"
  --steps "$STEPS"
  --seed "$SEED"
  --tmp-root "<DATA_ROOT>/tmp"
)
if [[ -n "$CFG" ]]; then
  ARGS+=(--config "$CFG")
fi
ARGS+=("jax_cache_dir=${JAX_CACHE_DIR}")
if [[ $# -gt 0 ]]; then
  ARGS+=("$@")
fi

run_stage "af3_hall_${MODE}" "${ARGS[@]}"
touch "${RUN}/.done_all"
log "PIPELINE COMPLETE: ${RUN} (mode=${MODE})"
