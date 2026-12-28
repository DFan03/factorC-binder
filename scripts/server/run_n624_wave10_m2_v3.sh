#!/usr/bin/env bash
# Wave 10 Track A-v3 M2 Recovery Runner (Option V3-A: Concave Sushi4+LCCL Pocket #1)
# Stages: stage_v3_step0_apo -> stage_v3_gen_mpnn -> stage_v3_bare_triage -> stage_v3_full_val -> stage_v3_reglyco -> Argon audit -> stage_report
# Resumable (.done_*), pd_watch + timings.tsv, ALLOW_COEXIST_MD=1, NUMA taskset -c 0-47,96-143,
# flock -s <DATA_ROOT>/tmp/gpu.lock, TZ=UTC, and clean circuit-breaker halt on exit 2.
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

RUN="${RUN:-<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m2_v3}"
TS="${TS:-taskset -c 0-47,96-143}"
V3_REPLICATES="${V3_REPLICATES:-24}"
V3_BATCH_SIZE="${V3_BATCH_SIZE:-2}"
V3_SEED="${V3_SEED:-3201}"
V3_MAX_BBS="${V3_MAX_BBS:-8}"
V3_MAX_TRIAGE_SEQS="${V3_MAX_TRIAGE_SEQS:-16}"
V3_VAL_MAX_BBS="${V3_VAL_MAX_BBS:-4}"
ENABLE_POLISH="${ENABLE_POLISH:-0}"
POLISH_STEPS="${POLISH_STEPS:-15}"
REGLYCO_JOBS="${REGLYCO_JOBS:-8}"

ALLOW_COEXIST_MD="${ALLOW_COEXIST_MD:-1}"
ALLOW_FOREIGN_MAX_MIB="${ALLOW_FOREIGN_MAX_MIB:-2500}"
ALLOW_FOREIGN_MAX_UTIL="${ALLOW_FOREIGN_MAX_UTIL:-15}"
ALLOW_FOREIGN_MAX_POWER_W="${ALLOW_FOREIGN_MAX_POWER_W:-100}"

H="<DATA_ROOT>/protein-design"
V3_PY="${H}/scripts/design/n624_wave10_m2_v3.py"
ARGON_PY="${H}/agents/argon-reviewer/tools/argon_audit.py"
M="<DATA_ROOT>/miniforge3/envs"
PY_RFD4="${M}/rfd4/bin/python"
RFD4_GEN="${M}/rfd4/bin/rfd4-generate"
RFD4_DIR="<DATA_ROOT>/pd/tools/rfd4_proteina"
RFD4_DATA="<DATA_ROOT>/pd/weights/rfd4_proteina/data_path"
PY_MPNN="${M}/mpnn/bin/python"
MPNN_DIR="<DATA_ROOT>/pd/tools/LigandMPNN"
SOL_MPNN_CKPT="<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/solublempnn_v_48_020.pt"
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
STATUS_FILE="${STATE_DIR}/n624_wave10_m2_v3.status"
GPU_LOCK="<DATA_ROOT>/tmp/gpu.lock"

mkdir -p "$RUN" "$RUN/v3" "$RUN/logs" "$STATE_DIR" "$JAX_CACHE_DIR" <DATA_ROOT>/logs <DATA_ROOT>/tmp
TIMINGS="$RUN/timings.tsv"
if [ ! -f "$TIMINGS" ]; then
  printf "stage\tstart_utc\tend_utc\twall_sec\n" > "$TIMINGS"
fi

log() { echo "[$(date -u +%FT%TZ)] [wave10_m2_v3] $*"; }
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
  log "Circuit breaker triggered at ${stg}; writing m2_v3_report.json and halting cleanly (exit 2)."
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$V3_PY" "${COMMON_ARGS[@]}" \
    stage_report > "$RUN/logs/stage_report.log" 2>&1 || true
  write_watch_state "circuit_breaker_stop" "Halted cleanly at ${stg} -> $RUN/m2_v3_report.json"
  exit 2
}

COMMON_ARGS=(
  --run "$RUN"
  --full-bare-cif "$FULL_BARE_CIF"
  --full-bare-json "$FULL_BARE_JSON"
  --arm2-a3g3f-cif "$ARM2_CIF"
  --jax-cache-dir "$JAX_CACHE_DIR"
)

# ==============================================================================
# Step 0 (GPU ~15 s): Target Fold-Fidelity Sanity Gate (LCCL+CTLD+Sushi4 305..611 apo)
# ==============================================================================
if [ ! -f "$RUN/.done_stage_v3_step0_apo" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_v3_step0_apo" "GPU Step 0: 305..611 apo AF3 fold-fidelity gate (<=2.0 A CA RMSD)"
  log "GPU Step 0 START (LCCL+CTLD+Sushi4 apo fold fidelity)"
  check_gpu
  rc=0
  set +e
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$V3_PY" "${COMMON_ARGS[@]}" \
      stage_v3_step0_apo \
      > "$RUN/logs/stage_v3_step0_apo.log" 2>&1 )
  rc=$?
  set -e
  record_timing "stage_v3_step0_apo" "$t0_u" "$t0_e"
  if [ "$rc" -eq 2 ]; then
    emit_report_and_halt_breaker "stage_v3_step0_apo"
  elif [ "$rc" -ne 0 ]; then
    log "Step 0 failed with rc=${rc}"
    exit "$rc"
  fi
  date -u +%FT%TZ > "$RUN/.done_stage_v3_step0_apo"
  log "GPU Step 0 DONE (fold fidelity PASSED)"
fi

# ==============================================================================
# Step 1 + Step 2 (GPU): Void-Centered Pocket #1 RFD4 (24 BBs) + SolubleMPNN (<=16 seqs)
# ==============================================================================
if [ ! -f "$RUN/.done_stage_v3_gen_mpnn" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_v3_gen_mpnn" "GPU Step 1-2: Pocket #1 R=28A real_seq RFD4 (${V3_REPLICATES} BBs) + SolubleMPNN"
  log "GPU Step 1-2 START (Pocket #1 RFD4 + pre-MPNN gates + multi-chain SolubleMPNN)"
  check_gpu
  rc=0
  set +e
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_RFD4" "$V3_PY" "${COMMON_ARGS[@]}" \
      --p1-seg-min 70 --p1-seg-max 95 \
      --v3-replicates "$V3_REPLICATES" \
      --v3-batch-size "$V3_BATCH_SIZE" \
      --v3-seed "$V3_SEED" \
      --v3-max-bbs "$V3_MAX_BBS" \
      --rfd4-dir "$RFD4_DIR" \
      --rfd4-gen "$RFD4_GEN" \
      --rfd4-data "$RFD4_DATA" \
      --mpnn-py "$PY_MPNN" \
      --mpnn-dir "$MPNN_DIR" \
      --sol-mpnn-ckpt "$SOL_MPNN_CKPT" \
      --sc-mpnn-ckpt "$SC_MPNN_CKPT" \
      stage_v3_gen_mpnn \
      > "$RUN/logs/stage_v3_gen_mpnn.log" 2>&1 )
  rc=$?
  set -e
  record_timing "stage_v3_gen_mpnn" "$t0_u" "$t0_e"
  if [ "$rc" -eq 2 ]; then
    emit_report_and_halt_breaker "stage_v3_gen_mpnn"
  elif [ "$rc" -ne 0 ]; then
    log "Step 1-2 failed with rc=${rc}"
    exit "$rc"
  fi
  date -u +%FT%TZ > "$RUN/.done_stage_v3_gen_mpnn"
  log "GPU Step 1-2 DONE"
fi

# ==============================================================================
# Step 3 (GPU): Fast Contiguous LCCL+CTLD+Sushi4 Bare AF3 Triage (<=16 seqs)
# ==============================================================================
if [ ! -f "$RUN/.done_stage_v3_bare_triage" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_v3_bare_triage" "GPU Step 3: 305..611 bare AF3 triage (<=${V3_MAX_TRIAGE_SEQS} seqs)"
  log "GPU Step 3 START (bare AF3 triage)"
  check_gpu
  rc=0
  set +e
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$V3_PY" "${COMMON_ARGS[@]}" \
      --v3-max-triage-seqs "$V3_MAX_TRIAGE_SEQS" \
      --v3-val-max-bbs "$V3_VAL_MAX_BBS" \
      stage_v3_bare_triage \
      > "$RUN/logs/stage_v3_bare_triage.log" 2>&1 )
  rc=$?
  set -e
  record_timing "stage_v3_bare_triage" "$t0_u" "$t0_e"
  if [ "$rc" -eq 2 ]; then
    emit_report_and_halt_breaker "stage_v3_bare_triage"
  elif [ "$rc" -ne 0 ]; then
    log "Step 3 failed with rc=${rc}"
    exit "$rc"
  fi
  date -u +%FT%TZ > "$RUN/.done_stage_v3_bare_triage"
  log "GPU Step 3 DONE"
fi

# ==============================================================================
# Step 4 (GPU): Orthogonal +A3G3F (12 sugars, 3-seed on passers), apo, homodimer + 2 controls
# ==============================================================================
if [ ! -f "$RUN/.done_stage_v3_full_val" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_v3_full_val" "GPU Step 4: +A3G3F 3-seed AF3 + apo + homodimer + 2 controls"
  log "GPU Step 4 START (orthogonal +A3G3F validation + 2 controls)"
  check_gpu
  POLISH_FLAGS=()
  if [ "$ENABLE_POLISH" = "1" ]; then
    POLISH_FLAGS=(--enable-polish --polish-steps "$POLISH_STEPS")
  fi
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$V3_PY" "${COMMON_ARGS[@]}" \
      --v3-val-max-bbs "$V3_VAL_MAX_BBS" \
      ${POLISH_FLAGS[@]+"${POLISH_FLAGS[@]}"} \
      stage_v3_full_val \
      > "$RUN/logs/stage_v3_full_val.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_v3_full_val"
  record_timing "stage_v3_full_val" "$t0_u" "$t0_e"
  log "GPU Step 4 DONE"
fi

# ==============================================================================
# Step 5 (CPU): Offline ReGlyco (A:624 & A:523, 100 frames) + Promotion + Argon Audits
# ==============================================================================
if [ ! -f "$RUN/.done_stage_v3_reglyco" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_v3_reglyco" "CPU ReGlyco (A:624 & A:523) + m2_v3_promoted.tsv"
  log "CPU ReGlyco & Finalize START"
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$V3_PY" "${COMMON_ARGS[@]}" \
    --reglyco-bin "$REGLYCO_BIN" \
    --reglyco-glycans "$REGLYCO_GLYCANS" \
    --reglyco-cache "$REGLYCO_CACHE" \
    --jobs "$REGLYCO_JOBS" \
    stage_v3_reglyco \
    > "$RUN/logs/stage_v3_reglyco.log" 2>&1
  date -u +%FT%TZ > "$RUN/.done_stage_v3_reglyco"
  record_timing "stage_v3_reglyco" "$t0_u" "$t0_e"
  log "CPU ReGlyco & Finalize DONE"
fi

run_argon_audit "m2_v3_summary" \
  --check-round "$RUN/m2_v3_summary.tsv" --profile m2_anchor --min-pass-count 2 \
  --check-sequences "$RUN/m2_v3_summary.tsv" --name-col design_id --forbid-sequon
run_argon_audit "m2_v3_promoted" \
  --check-round "$RUN/m2_v3_promoted.tsv" --profile m2_anchor --min-pass-count 2 \
  --check-sequences "$RUN/m2_v3_promoted.tsv" --name-col design_id --forbid-sequon

# ==============================================================================
# Stage Report (CPU)
# ==============================================================================
if [ ! -f "$RUN/.done_report" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_report" "Aggregating m2_v3_report.json"
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$V3_PY" "${COMMON_ARGS[@]}" \
    stage_report \
    > "$RUN/logs/stage_report.log" 2>&1
  date -u +%FT%TZ > "$RUN/.done_report"
  record_timing "stage_report" "$t0_u" "$t0_e"
fi

write_watch_state "complete" "Wave 10 Track A-v3 M2 recovery dry run complete -> $RUN"
log "Wave 10 Track A-v3 M2 recovery dry run finished cleanly -> $RUN"
