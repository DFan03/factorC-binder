#!/usr/bin/env bash
# Wave 10 Step-1 M2 Rescue Pipeline Runner (099 R27 Shave + 052 Clash Shave & Conditional Evo)
# Stages:
#   1. stage_rescue_gpu (Single Hot-JAX AF3 process: Auto-inspect 052 -> Stage 1 Triage ->
#      Stage 2 Conditional 052 Evo -> Stage 3 Full V3B Validation + 2 matched *_r5_ctl)
#   2. stage_rescue_reglyco (CPU offline ReGlyco A:624 & A:523 -> m2_v3b_summary.tsv & m2_v3b_promoted.tsv)
#   3. Argon biophysical & sequence audit (--check-round --profile m2_anchor --min-pass-count 2)
#   4. stage_report (CPU -> m2_v3b_rescue_report.json)
# Resumable (.done_*), pd_watch + timings.tsv, ALLOW_COEXIST_MD=1, NUMA taskset -c 0-47,96-143,
# flock -s <DATA_ROOT>/tmp/gpu.lock, TZ=UTC, bash<4.4 safe array expansion, circuit-breaker exit 2.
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

RUN="${RUN:-<DATA_ROOT>/pd/runs/2026-11-28_n624_wave10_m2_v3b_rescue}"
BETA2_RUN="${BETA2_RUN:-<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m2_v3b_beta2}"
POLISH_RUN="${POLISH_RUN:-<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m2_v3b_polish}"
TS="${TS:-taskset -c 0-47,96-143}"

INCLUDE_099_R27_PANEL="${INCLUDE_099_R27_PANEL:-1}"
MAX_099_SEQS="${MAX_099_SEQS:-8}"
MAX_052_SEQS="${MAX_052_SEQS:-12}"
EVO_MAX_STEPS="${EVO_MAX_STEPS:-15}"
EVO_ABORT_STEP="${EVO_ABORT_STEP:-10}"
EVO_SEED="${EVO_SEED:-4201}"
VAL_PER_BB="${VAL_PER_BB:-2}"
REGLYCO_JOBS="${REGLYCO_JOBS:-8}"

ALLOW_COEXIST_MD="${ALLOW_COEXIST_MD:-1}"
ALLOW_FOREIGN_MAX_MIB="${ALLOW_FOREIGN_MAX_MIB:-2500}"
ALLOW_FOREIGN_MAX_UTIL="${ALLOW_FOREIGN_MAX_UTIL:-15}"
ALLOW_FOREIGN_MAX_POWER_W="${ALLOW_FOREIGN_MAX_POWER_W:-100}"

H="<DATA_ROOT>/protein-design"
RESCUE_PY="${H}/scripts/design/n624_wave10_m2_v3b_rescue.py"
ARGON_PY="${H}/agents/argon-reviewer/tools/argon_audit.py"
M="<DATA_ROOT>/miniforge3/envs"
PY_RFD4="${M}/rfd4/bin/python"
PY_AF3="/opt/soft/anaconda3/envs/af3/bin/python"

ARM2_CIF="<DATA_ROOT>/pd/runs/2026-11-24_N624_glyco_bench/targets/af3_out/arm2_a3g3f/arm2_a3g3f_model.cif"
FULL_BARE_CIF="<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_model.cif"
FULL_BARE_JSON="<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_data.json"
REGLYCO_BIN="<DATA_ROOT>/pd/tools/reglyco/bin/reglyco"
REGLYCO_GLYCANS="<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/glycans.tsv"
REGLYCO_CACHE="<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/cache"

JAX_CACHE_DIR="<DATA_ROOT>/tmp/jax_cache_af3"
STATE_DIR="<DATA_ROOT>/tmp/pd_watch"
STATUS_FILE="${STATE_DIR}/n624_wave10_m2_v3b_rescue.status"
GPU_LOCK="<DATA_ROOT>/tmp/gpu.lock"

mkdir -p "$RUN" "$RUN/rescue" "$RUN/logs" "$STATE_DIR" "$JAX_CACHE_DIR" <DATA_ROOT>/logs <DATA_ROOT>/tmp
TIMINGS="$RUN/timings.tsv"
if [ ! -f "$TIMINGS" ]; then
  printf "stage\tstart_utc\tend_utc\twall_sec\n" > "$TIMINGS"
fi

log() { echo "[$(date -u +%FT%TZ)] [wave10_m2_v3b_rescue] $*"; }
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

LAST_AUDIT_RC=0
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
  LAST_AUDIT_RC=$rc
  log "Argon audit [${tag}] exit_code=${rc} (0=ACCEPTED, 1=NEEDS_FIX, 2=ROUND_FAILED, 3=ASSAY_INVALID) -> ${out_json}"
}

emit_report_and_halt_breaker() {
  local stg="$1"
  log "Circuit breaker triggered at ${stg}; writing m2_v3b_rescue_report.json and halting cleanly (exit 2)."
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$RESCUE_PY" "${COMMON_ARGS[@]+"${COMMON_ARGS[@]}"}" \
    stage_report > "$RUN/logs/stage_report.log" 2>&1 || true
  write_watch_state "circuit_breaker_stop" "Halted cleanly at ${stg} -> $RUN/m2_v3b_rescue_report.json"
  exit 2
}

EXTRA_ARGS=()
if [ "$INCLUDE_099_R27_PANEL" = "1" ]; then
  EXTRA_ARGS+=(--include-099-r27-panel)
else
  EXTRA_ARGS+=(--no-include-099-r27-panel)
fi

COMMON_ARGS=(
  --run "$RUN"
  --beta2-run "$BETA2_RUN"
  --polish-run "$POLISH_RUN"
  --full-bare-cif "$FULL_BARE_CIF"
  --full-bare-json "$FULL_BARE_JSON"
  --arm2-a3g3f-cif "$ARM2_CIF"
  --jax-cache-dir "$JAX_CACHE_DIR"
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
)

# ==============================================================================
# Stage 1-3 (Single Hot-JAX GPU Process): Auto-inspect -> Triage -> Cond Evo -> Full Val
# ==============================================================================
if [ ! -f "$RUN/.done_stage_rescue_gpu" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_rescue_gpu" "Single Hot-JAX GPU: 099 R27 + 052 auto-shave/evo + full orthogonal val"
  log "GPU stage_rescue_gpu START (beta2=${BETA2_RUN}, 099_max=${MAX_099_SEQS}, 052_max=${MAX_052_SEQS})"
  check_gpu
  rc=0
  set +e
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$RESCUE_PY" "${COMMON_ARGS[@]+"${COMMON_ARGS[@]}"}" \
      --max-099-seqs "$MAX_099_SEQS" \
      --max-052-seqs "$MAX_052_SEQS" \
      --evo-max-steps "$EVO_MAX_STEPS" \
      --evo-abort-step "$EVO_ABORT_STEP" \
      --evo-seed "$EVO_SEED" \
      --val-per-bb "$VAL_PER_BB" \
      stage_rescue_gpu \
      > "$RUN/logs/stage_rescue_gpu.log" 2>&1 )
  rc=$?
  set -e
  record_timing "stage_rescue_gpu" "$t0_u" "$t0_e"
  if [ "$rc" -eq 2 ]; then
    emit_report_and_halt_breaker "stage_rescue_gpu"
  elif [ "$rc" -ne 0 ]; then
    log "stage_rescue_gpu failed with rc=${rc}"
    exit "$rc"
  fi
  date -u +%FT%TZ > "$RUN/.done_stage_rescue_gpu"
  log "GPU stage_rescue_gpu DONE"
fi

# ==============================================================================
# Stage 4 (CPU): Offline ReGlyco (A:624 & A:523, 100 frames) -> m2_v3b_promoted.tsv
# ==============================================================================
if [ ! -f "$RUN/.done_stage_rescue_reglyco" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_rescue_reglyco" "CPU Stage 4: Offline ReGlyco (A:624 & A:523) + promotion"
  log "CPU stage_rescue_reglyco START (ReGlyco A:624 & A:523, 100 frames)"
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$RESCUE_PY" "${COMMON_ARGS[@]+"${COMMON_ARGS[@]}"}" \
    --reglyco-bin "$REGLYCO_BIN" \
    --reglyco-glycans "$REGLYCO_GLYCANS" \
    --reglyco-cache "$REGLYCO_CACHE" \
    --jobs "$REGLYCO_JOBS" \
    stage_rescue_reglyco \
    > "$RUN/logs/stage_rescue_reglyco.log" 2>&1
  date -u +%FT%TZ > "$RUN/.done_stage_rescue_reglyco"
  record_timing "stage_rescue_reglyco" "$t0_u" "$t0_e"
  log "CPU stage_rescue_reglyco DONE"
fi

# ==============================================================================
# Final Argon Biophysical Audit & Report Aggregation (CPU)
# ==============================================================================
if [ ! -f "$RUN/.done_report" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_report" "CPU Final: Argon m2_anchor audit (--min-pass-count 2) + m2_v3b_rescue_report.json"
  PROM_AUDIT_RC=0
  if [ -f "$RUN/m2_v3b_promoted.tsv" ]; then
    run_argon_audit "m2_v3b_rescue_promoted" \
      --check-round "$RUN/m2_v3b_promoted.tsv" --profile m2_anchor --min-pass-count 2 \
      --check-sequences "$RUN/m2_v3b_promoted.tsv" --name-col design_id --forbid-sequon
    PROM_AUDIT_RC=$LAST_AUDIT_RC
  fi
  if [ -f "$RUN/m2_v3b_summary.tsv" ]; then
    run_argon_audit "m2_v3b_rescue_summary" \
      --check-round "$RUN/m2_v3b_summary.tsv" --profile m2_anchor --min-pass-count 2 \
      --check-sequences "$RUN/m2_v3b_summary.tsv" --name-col design_id --forbid-sequon
  fi
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$RESCUE_PY" "${COMMON_ARGS[@]+"${COMMON_ARGS[@]}"}" \
    stage_report > "$RUN/logs/stage_report.log" 2>&1
  date -u +%FT%TZ > "$RUN/.done_report"
  record_timing "stage_report" "$t0_u" "$t0_e"
  write_watch_state "done" "Completed Step-1 M2 Rescue (promoted_audit_rc=${PROM_AUDIT_RC}) -> $RUN/m2_v3b_rescue_report.json"
  log "ALL STAGES COMPLETE (promoted_audit_rc=${PROM_AUDIT_RC}) -> $RUN/m2_v3b_rescue_report.json"
fi
