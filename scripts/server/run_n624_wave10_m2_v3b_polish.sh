#!/usr/bin/env bash
# Wave 10 Track A-v3B Step A -> Gated Step B Polish & Orthogonal Validation Runner
# Stages:
#   stage_step_a_deep_mpnn_triage (GPU)
#   -> stage_step_b_af3_hall_polish (GPU, auto-skipped if Step A achieves >= 2 direct CTLD BBs)
#   -> stage_step_c_full_val (GPU)
#   -> stage_step_c_reglyco (CPU)
#   -> Argon audit (--profile m2_anchor --min-pass-count 2 --check-sequences --forbid-sequon)
#   -> stage_report (CPU)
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

WAVE2_RUN="${WAVE2_RUN:-<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m2_v3b_wave2}"
RUN="${RUN:-<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m2_v3b_polish}"
TS="${TS:-taskset -c 0-47,96-143}"

MAX_BBS="${MAX_BBS:-12}"
PRIORITY_BB_IDS="${PRIORITY_BB_IDS:-}"
INCLUDE_099_PANEL_RUN="${INCLUDE_099_PANEL_RUN:-}"
SOL_MPNN_SAMPLES="${SOL_MPNN_SAMPLES:-32}"
VAN_MPNN_SAMPLES="${VAN_MPNN_SAMPLES:-16}"
KEEP_PER_BB="${KEEP_PER_BB:-12}"
MAX_PRIMARY_SEQS="${MAX_PRIMARY_SEQS:-128}"
CTLD_MAX_BBS="${CTLD_MAX_BBS:-12}"
MIN_DIRECT_PASS_BBS="${MIN_DIRECT_PASS_BBS:-2}"
MPNN_SEED="${MPNN_SEED:-3501}"
STEP_B_MAX_SEEDS="${STEP_B_MAX_SEEDS:-2}"
STEP_B_STEPS="${STEP_B_STEPS:-25}"
STEP_B_BREAKER_STEP="${STEP_B_BREAKER_STEP:-15}"
STEP_B_FIXED_EVAL_SEED="${STEP_B_FIXED_EVAL_SEED:-17}"
STEP_B_MCMC_SEED="${STEP_B_MCMC_SEED:-4100}"
VAL_MAX_BBS="${VAL_MAX_BBS:-4}"
REGLYCO_JOBS="${REGLYCO_JOBS:-8}"

ALLOW_COEXIST_MD="${ALLOW_COEXIST_MD:-1}"
ALLOW_FOREIGN_MAX_MIB="${ALLOW_FOREIGN_MAX_MIB:-2500}"
ALLOW_FOREIGN_MAX_UTIL="${ALLOW_FOREIGN_MAX_UTIL:-15}"
ALLOW_FOREIGN_MAX_POWER_W="${ALLOW_FOREIGN_MAX_POWER_W:-100}"

H="<DATA_ROOT>/protein-design"
POLISH_PY="${H}/scripts/design/n624_wave10_m2_v3b_polish.py"
ARGON_PY="${H}/agents/argon-reviewer/tools/argon_audit.py"
M="<DATA_ROOT>/miniforge3/envs"
PY_RFD4="${M}/rfd4/bin/python"
PY_MPNN="${M}/mpnn/bin/python"
MPNN_DIR="<DATA_ROOT>/pd/tools/LigandMPNN"
SOL_MPNN_CKPT="<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/solublempnn_v_48_020.pt"
VANILLA_MPNN_CKPT="<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/proteinmpnn_v_48_020.pt"
SC_MPNN_CKPT="<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_sc_v_32_002_16.pt"
PY_AF3="/opt/soft/anaconda3/envs/af3/bin/python"

ARM2_CIF="<DATA_ROOT>/pd/runs/2026-11-24_N624_glyco_bench/targets/af3_out/arm2_a3g3f/arm2_a3g3f_model.cif"
FULL_BARE_CIF="<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_model.cif"
FULL_BARE_JSON="<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_data.json"
REGLYCO_BIN="<DATA_ROOT>/pd/tools/reglyco/bin/reglyco"
REGLYCO_GLYCANS="<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/glycans.tsv"
REGLYCO_CACHE="<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/cache"

JAX_CACHE_DIR="<DATA_ROOT>/tmp/jax_cache_af3"
STATE_DIR="<DATA_ROOT>/tmp/pd_watch"
STATUS_FILE="${STATE_DIR}/n624_wave10_m2_v3b_polish.status"
GPU_LOCK="<DATA_ROOT>/tmp/gpu.lock"

mkdir -p "$RUN" "$RUN/polish" "$RUN/logs" "$STATE_DIR" "$JAX_CACHE_DIR" <DATA_ROOT>/logs <DATA_ROOT>/tmp
TIMINGS="$RUN/timings.tsv"
if [ ! -f "$TIMINGS" ]; then
  printf "stage\tstart_utc\tend_utc\twall_sec\n" > "$TIMINGS"
fi

log() { echo "[$(date -u +%FT%TZ)] [wave10_m2_v3b_polish] $*"; }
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

emit_report_and_halt_breaker() {
  local stg="$1"
  log "Circuit breaker triggered at ${stg}; writing m2_v3b_polish_report.json and halting cleanly (exit 2)."
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$POLISH_PY" "${COMMON_ARGS[@]}" \
    stage_report > "$RUN/logs/stage_report.log" 2>&1 || true
  write_watch_state "circuit_breaker_stop" "Halted cleanly at ${stg} -> $RUN/m2_v3b_polish_report.json"
  exit 2
}

EXTRA_ARGS=()
if [ -n "$PRIORITY_BB_IDS" ]; then
  EXTRA_ARGS+=(--priority-bb-ids "$PRIORITY_BB_IDS")
fi
if [ -n "$INCLUDE_099_PANEL_RUN" ]; then
  EXTRA_ARGS+=(--include-099-panel "$INCLUDE_099_PANEL_RUN")
fi
COMMON_ARGS=(
  --run "$RUN"
  --wave2-run "$WAVE2_RUN"
  --full-bare-cif "$FULL_BARE_CIF"
  --full-bare-json "$FULL_BARE_JSON"
  --arm2-a3g3f-cif "$ARM2_CIF"
  --jax-cache-dir "$JAX_CACHE_DIR"
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
)

# ==============================================================================
# Stage A (GPU ~20 min): 12 Priority Wave-2 BBs -> Deep Hybrid MPNN -> Primary + Glycan Guard -> CTLD
# ==============================================================================
if [ ! -f "$RUN/.done_stage_step_a_deep_mpnn_triage" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_step_a_deep_mpnn_triage" "GPU Stage A: 12 BBs Deep Hybrid MPNN + AF3 primary (<=128) + CTLD (<=12)"
  log "GPU Stage A START (12 priority BBs, Deep Hybrid MPNN sol=${SOL_MPNN_SAMPLES} van=${VAN_MPNN_SAMPLES}, <=${MAX_PRIMARY_SEQS} seqs)"
  check_gpu
  rc=0
  set +e
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$POLISH_PY" "${COMMON_ARGS[@]}" \
      --max-bbs "$MAX_BBS" \
      --sol-mpnn-samples "$SOL_MPNN_SAMPLES" \
      --van-mpnn-samples "$VAN_MPNN_SAMPLES" \
      --keep-per-bb "$KEEP_PER_BB" \
      --max-primary-seqs "$MAX_PRIMARY_SEQS" \
      --ctld-max-bbs "$CTLD_MAX_BBS" \
      --min-direct-pass-bbs "$MIN_DIRECT_PASS_BBS" \
      --mpnn-seed "$MPNN_SEED" \
      --step-b-max-seeds "$STEP_B_MAX_SEEDS" \
      --val-max-bbs "$VAL_MAX_BBS" \
      --mpnn-py "$PY_MPNN" \
      --mpnn-dir "$MPNN_DIR" \
      --sol-mpnn-ckpt "$SOL_MPNN_CKPT" \
      --vanilla-mpnn-ckpt "$VANILLA_MPNN_CKPT" \
      --sc-mpnn-ckpt "$SC_MPNN_CKPT" \
      stage_step_a_deep_mpnn_triage \
      > "$RUN/logs/stage_step_a_deep_mpnn_triage.log" 2>&1 )
  rc=$?
  set -e
  record_timing "stage_step_a_deep_mpnn_triage" "$t0_u" "$t0_e"
  if [ "$rc" -eq 2 ]; then
    emit_report_and_halt_breaker "stage_step_a_deep_mpnn_triage"
  elif [ "$rc" -ne 0 ]; then
    log "Stage A failed with rc=${rc}"
    exit "$rc"
  fi
  date -u +%FT%TZ > "$RUN/.done_stage_step_a_deep_mpnn_triage"
  log "GPU Stage A DONE"
fi

# ==============================================================================
# Stage B (GPU ~18 min): Gated 3-State af3_hall Polish (Auto-Skipped if Step A >= 2 Direct CTLD BBs)
# ==============================================================================
if [ ! -f "$RUN/.done_stage_step_b_af3_hall_polish" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_step_b_af3_hall_polish" "GPU Stage B: Gated 3-state af3_hall polish (2 seeds, Step-15 breaker)"
  log "GPU Stage B START (auto-skips if step_a_decision.json skip_step_b==true)"
  check_gpu
  rc=0
  set +e
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$POLISH_PY" "${COMMON_ARGS[@]}" \
      --step-b-max-seeds "$STEP_B_MAX_SEEDS" \
      --step-b-steps "$STEP_B_STEPS" \
      --step-b-breaker-step "$STEP_B_BREAKER_STEP" \
      --step-b-fixed-eval-seed "$STEP_B_FIXED_EVAL_SEED" \
      --step-b-mcmc-seed "$STEP_B_MCMC_SEED" \
      --val-max-bbs "$VAL_MAX_BBS" \
      stage_step_b_af3_hall_polish \
      > "$RUN/logs/stage_step_b_af3_hall_polish.log" 2>&1 )
  rc=$?
  set -e
  record_timing "stage_step_b_af3_hall_polish" "$t0_u" "$t0_e"
  if [ "$rc" -eq 2 ]; then
    emit_report_and_halt_breaker "stage_step_b_af3_hall_polish"
  elif [ "$rc" -ne 0 ]; then
    log "Stage B failed with rc=${rc}"
    exit "$rc"
  fi
  date -u +%FT%TZ > "$RUN/.done_stage_step_b_af3_hall_polish"
  log "GPU Stage B DONE"
fi

# ==============================================================================
# Stage C1 (GPU): Orthogonal 3-Seed +A3G3F, 411..726+A3G3F, Apo, Homodimer & 2 Controls
# ==============================================================================
if [ ! -f "$RUN/.done_stage_step_c_full_val" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_step_c_full_val" "GPU Stage C1: Orthogonal 3-seed +A3G3F + 411..726+A3G3F + apo + homodimer + 2 controls"
  log "GPU Stage C1 START (full orthogonal validation + 2 matched *_r5_ctl)"
  check_gpu
  rc=0
  set +e
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$POLISH_PY" "${COMMON_ARGS[@]}" \
      --val-max-bbs "$VAL_MAX_BBS" \
      stage_step_c_full_val \
      > "$RUN/logs/stage_step_c_full_val.log" 2>&1 )
  rc=$?
  set -e
  record_timing "stage_step_c_full_val" "$t0_u" "$t0_e"
  if [ "$rc" -eq 2 ]; then
    emit_report_and_halt_breaker "stage_step_c_full_val"
  elif [ "$rc" -ne 0 ]; then
    log "Stage C1 failed with rc=${rc}"
    exit "$rc"
  fi
  date -u +%FT%TZ > "$RUN/.done_stage_step_c_full_val"
  log "GPU Stage C1 DONE"
fi

# ==============================================================================
# Stage C2 (CPU): Offline ReGlyco (A:624 & A:523, 100 frames) -> m2_v3b_promoted.tsv
# ==============================================================================
if [ ! -f "$RUN/.done_stage_step_c_reglyco" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_step_c_reglyco" "CPU Stage C2: Offline ReGlyco (A:624 & A:523) + promotion"
  log "CPU Stage C2 START (offline ReGlyco A:624 & A:523, 100 frames)"
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$POLISH_PY" "${COMMON_ARGS[@]}" \
    --reglyco-bin "$REGLYCO_BIN" \
    --reglyco-glycans "$REGLYCO_GLYCANS" \
    --reglyco-cache "$REGLYCO_CACHE" \
    --jobs "$REGLYCO_JOBS" \
    stage_step_c_reglyco \
    > "$RUN/logs/stage_step_c_reglyco.log" 2>&1
  date -u +%FT%TZ > "$RUN/.done_stage_step_c_reglyco"
  record_timing "stage_step_c_reglyco" "$t0_u" "$t0_e"
  log "CPU Stage C2 DONE"
fi

# ==============================================================================
# Final Argon Biophysical Audit & Report Aggregation (CPU)
# ==============================================================================
if [ ! -f "$RUN/.done_report" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_report" "CPU Final: Argon m2_anchor audit + m2_v3b_polish_report.json"
  log "Running Argon biophysical & sequence audit on $RUN/m2_v3b_promoted.tsv"
  if [ -f "$RUN/m2_v3b_promoted.tsv" ]; then
    run_argon_audit "m2_v3b_polish_promoted" \
      --check-round "$RUN/m2_v3b_promoted.tsv" --profile m2_anchor --min-pass-count 2 \
      --check-sequences "$RUN/m2_v3b_promoted.tsv" --name-col design_id --forbid-sequon
  fi
  if [ -f "$RUN/m2_v3b_summary.tsv" ]; then
    run_argon_audit "m2_v3b_polish_summary" \
      --check-round "$RUN/m2_v3b_summary.tsv" --profile m2_anchor --min-pass-count 2 \
      --check-sequences "$RUN/m2_v3b_summary.tsv" --name-col design_id --forbid-sequon
  fi
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$POLISH_PY" "${COMMON_ARGS[@]}" \
    stage_report > "$RUN/logs/stage_report.log" 2>&1
  date -u +%FT%TZ > "$RUN/.done_report"
  record_timing "stage_report" "$t0_u" "$t0_e"
  write_watch_state "done" "Completed Track A-v3B Step A/B/C Polish -> $RUN/m2_v3b_polish_report.json"
  log "ALL STAGES COMPLETE -> $RUN/m2_v3b_polish_report.json"
fi
