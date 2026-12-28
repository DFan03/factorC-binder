#!/usr/bin/env bash
# Wave 10 G01 Freeze-Validation Runner (Part 1: Part B 3-Seed + Part 2: Neutral Short C-Term His6)
# Stages:
#   0. dry_check (CPU preflight)
#   1. stage_freeze_val_gpu (Single live AF3HotRunner: P1 256,512 -> teardown -> P2 1280,1536 -> teardown)
#   2. Argon audits (g01_freeze_part1_3seed.tsv + g01_freeze_his6_summary.tsv) + stage_report
# Resumable (.done_*), pd_watch + timings.tsv, ALLOW_COEXIST_MD=1, NUMA taskset -c 0-47,96-143,
# flock -s <DATA_ROOT>/tmp/gpu.lock, TZ=UTC, TMPDIR=<DATA_ROOT>/tmp, bash<4.4 safe arrays.
set -euo pipefail
export TZ=UTC
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TMPDIR="<DATA_ROOT>/tmp"
export HF_HOME="<DATA_ROOT>/hf_cache"
export HF_ENDPOINT="https://hf-mirror.com"
export WANDB_MODE="disabled"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS=8
export ALLOW_BIOTITE_CCD=True
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONDONTWRITEBYTECODE=1

RUN="${RUN:-<DATA_ROOT>/pd/runs/2026-11-28_n624_wave10_g01_freeze_val}"
H="<DATA_ROOT>/protein-design"
FINAL_PANEL_TSV="${FINAL_PANEL_TSV:-${H}/glyco_binders/results/wave10_final_full994_panel/final_full994_panel_summary.tsv}"
WETLAB_POLISH_TSV="${WETLAB_POLISH_TSV:-${H}/glyco_binders/results/wave10_wetlab_polish/wetlab_polish_summary.tsv}"
TOP_N523="${TOP_N523:-2}"
TS="${TS:-taskset -c 0-47,96-143}"

ALLOW_COEXIST_MD="${ALLOW_COEXIST_MD:-1}"
ALLOW_FOREIGN_MAX_MIB="${ALLOW_FOREIGN_MAX_MIB:-2500}"
ALLOW_FOREIGN_MAX_UTIL="${ALLOW_FOREIGN_MAX_UTIL:-15}"
ALLOW_FOREIGN_MAX_POWER_W="${ALLOW_FOREIGN_MAX_POWER_W:-100}"

FREEZE_PY="${H}/scripts/design/n624_wave10_g01_freeze_val.py"
ARGON_PY="${H}/agents/argon-reviewer/tools/argon_audit.py"
M="<DATA_ROOT>/miniforge3/envs"
PY_RFD4="${M}/rfd4/bin/python"
PY_AF3="/opt/soft/anaconda3/envs/af3/bin/python"

FULL_BARE_CIF="<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_model.cif"
FULL_BARE_JSON="<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_data.json"
GAL3C_MSA_JSON="<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m1_whole_enzyme/wt_gal3c_c173s_data.json"

JAX_CACHE_DIR="<DATA_ROOT>/tmp/jax_cache_af3"
STATE_DIR="<DATA_ROOT>/tmp/pd_watch"
STATUS_FILE="${STATE_DIR}/n624_wave10_g01_freeze_val.status"
GPU_LOCK="<DATA_ROOT>/tmp/gpu.lock"

mkdir -p "$RUN" "$RUN/af3_cache" "$RUN/logs" "$STATE_DIR" "$JAX_CACHE_DIR" <DATA_ROOT>/logs <DATA_ROOT>/tmp
TIMINGS="$RUN/timings.tsv"
if [ ! -f "$TIMINGS" ]; then
  printf "stage\tstart_utc\tend_utc\twall_sec\n" > "$TIMINGS"
fi

log() { echo "[$(date -u +%FT%TZ)] [g01_freeze_val] $*"; }
write_watch_state() {
  local stg="$1" msg="$2"
  local tmp="${STATUS_FILE}.$$"
  printf "%s\t%s\t%s\n" "$(date -u +%FT%TZ)" "$stg" "$msg" > "$tmp"
  mv -f "$tmp" "$STATUS_FILE"
}
record_timing() {
  local stg="$1" t0_utc="$2" t0_ep="$3"
  local t1_utc t1_ep dt
  t1_utc=$(date -u +%FT%TZ)
  t1_ep=$(date -u +%s)
  dt=$((t1_ep - t0_ep))
  printf "%s\t%s\t%s\t%d\n" "$stg" "$t0_utc" "$t1_utc" "$dt" >> "$TIMINGS"
}

check_gpu() {
  local foreign_mib foreign_md gpu_util gpu_power_w
  read -r foreign_mib foreign_md < <(
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits 2>/dev/null | \
      awk -v me="$(id -u)" -F',' '{
        gsub(/^[ \t]+|[ \t]+$/, "", $1); gsub(/^[ \t]+|[ \t]+$/, "", $2); gsub(/^[ \t]+|[ \t]+$/, "", $3);
        pid=$1; pname=tolower($2); mem=$3+0;
        if (pid == "") next;
        cmd="stat -c %u /proc/"pid" 2>/dev/null"; cmd | getline uid; close(cmd);
        if (uid != "" && uid != me) {
          s += mem;
          if (pname ~ /(^|\/)(gmx|mdrun|pmemd|namd|openmm|lmp)/) md += 1;
        }
      } END {printf "%d %d\n", s+0, md+0}'
  )
  read -r gpu_util gpu_power_w < <(
    nvidia-smi --query-gpu=utilization.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null | \
      awk -F',' 'NR==1 {printf "%d %d\n", $1+0, int($2+0.5)}'
  )
  if [ "${foreign_mib:-0}" -gt "$ALLOW_FOREIGN_MAX_MIB" ]; then
    log "Shared GPU busy by foreign VRAM (${foreign_mib} MiB > ${ALLOW_FOREIGN_MAX_MIB} MiB); aborting politely."
    write_watch_state "paused_gpu_busy" "foreign=${foreign_mib}MiB"
    exit 75
  fi
  if [ "$ALLOW_COEXIST_MD" != "1" ]; then
    if [ "${foreign_md:-0}" -gt 0 ]; then
      log "Shared GPU busy by foreign active MD/gmx process; aborting politely."
      exit 75
    fi
    if [ "${gpu_util:-0}" -gt "$ALLOW_FOREIGN_MAX_UTIL" ] || [ "${gpu_power_w:-0}" -gt "$ALLOW_FOREIGN_MAX_POWER_W" ]; then
      log "Shared GPU busy (util=${gpu_util}%, power=${gpu_power_w}W); aborting politely."
      exit 75
    fi
  fi
}

run_argon_audit() {
  local tag="$1"
  shift
  local out_json="$RUN/logs/audit_${tag}.json"
  local out_log="$RUN/logs/audit_${tag}.log"
  local rc=0
  set +e
  "$PY_RFD4" "$ARGON_PY" "$@" --json > "$out_json" 2> "$out_log"
  rc=$?
  set -e
  log "Argon audit [${tag}] exit_code=${rc} (0=ACCEPTED, 1=NEEDS_FIX, 2=ROUND_FAILED, 3=ASSAY_INVALID) -> ${out_json}"
}

COMMON_ARGS=(
  --run "$RUN"
  --final-panel-tsv "$FINAL_PANEL_TSV"
  --wetlab-polish-tsv "$WETLAB_POLISH_TSV"
  --full-bare-cif "$FULL_BARE_CIF"
  --full-bare-json "$FULL_BARE_JSON"
  --gal3c-msa-json "$GAL3C_MSA_JSON"
  --jax-cache-dir "$JAX_CACHE_DIR"
  --top-n523 "$TOP_N523"
)

# ==============================================================================
# Stage 0 (CPU): Preflight dry_check
# ==============================================================================
if [ ! -f "$RUN/.done_dry_check" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "dry_check" "CPU Preflight: Part 1 (3 cands) + Part 2 (14 neutral C-His6)"
  log "Preflight dry_check START"
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$FREEZE_PY" "${COMMON_ARGS[@]+"${COMMON_ARGS[@]}"}" \
    dry_check > "$RUN/logs/dry_check.log" 2>&1
  date -u +%FT%TZ > "$RUN/.done_dry_check"
  record_timing "dry_check" "$t0_u" "$t0_e"
  log "Preflight dry_check DONE"
fi

# ==============================================================================
# Stage 1 (GPU): Single-Runner P1 (256,512) -> Teardown -> P2 (1280,1536)
# ==============================================================================
if [ ! -f "$RUN/.done_stage_freeze_val_gpu" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_freeze_val_gpu" "GPU Freeze-Val: P1 14x3-seed apo/hd -> P2 3-seed Part1 + 8 His6 holo + 2 n523_only"
  log "GPU stage_freeze_val_gpu START (top_n523=${TOP_N523})"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$FREEZE_PY" "${COMMON_ARGS[@]+"${COMMON_ARGS[@]}"}" \
      stage_freeze_val_gpu > "$RUN/logs/stage_freeze_val_gpu.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_freeze_val_gpu"
  record_timing "stage_freeze_val_gpu" "$t0_u" "$t0_e"
  log "GPU stage_freeze_val_gpu DONE"
fi

# ==============================================================================
# Stage 2 (CPU): Argon Audits & Final Report Aggregation
# ==============================================================================
if [ ! -f "$RUN/.done_report" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_report" "CPU Final: Argon audits + g01_freeze_val_report.json"
  if [ -f "$RUN/g01_freeze_part1_3seed.tsv" ]; then
    run_argon_audit "g01_freeze_part1_3seed" \
      --check-sequences "$RUN/g01_freeze_part1_3seed.tsv" \
      --name-col design_id --forbid-sequon --allow-wt-lectin-pro \
      --check-metrics "$RUN/g01_freeze_part1_3seed.tsv" \
      --check-round "$RUN/g01_freeze_part1_3seed.tsv" --profile linked_fusion --min-pass-count 1
  fi
  if [ -f "$RUN/g01_freeze_his6_summary.tsv" ]; then
    run_argon_audit "g01_freeze_his6_summary" \
      --check-sequences "$RUN/g01_freeze_his6_summary.tsv" \
      --name-col design_id --forbid-sequon --allow-wt-lectin-pro \
      --check-metrics "$RUN/g01_freeze_his6_summary.tsv" \
      --check-round "$RUN/g01_freeze_his6_summary.tsv" --profile linked_fusion --min-pass-count 0
  fi
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$FREEZE_PY" "${COMMON_ARGS[@]+"${COMMON_ARGS[@]}"}" \
    stage_report > "$RUN/logs/stage_report.log" 2>&1
  date -u +%FT%TZ > "$RUN/.done_report"
  record_timing "stage_report" "$t0_u" "$t0_e"
  write_watch_state "done" "Completed G01 Freeze-Val -> $RUN/g01_freeze_val_report.json"
  log "ALL STAGES COMPLETE -> $RUN/g01_freeze_val_report.json"
fi
