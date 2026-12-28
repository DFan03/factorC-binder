#!/usr/bin/env bash
# Wave 10 M1 & M2 Recovery Dry-Run Runner (Order 1: A1 -> A2 -> B)
# Resumable (.done_stage_a1, .done_stage_a1_reglyco_cpu, .done_stage_a2, .done_stage_b, .done_report),
# decoupled CPU ReGlyco (A1) overlapping GPU A2, pd_watch + timings.tsv, ALLOW_COEXIST_MD=1,
# NUMA taskset -c 0-47,96-143, flock -s <DATA_ROOT>/tmp/gpu.lock, TZ=UTC, and automated argon_audit.py checks.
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

RUN="${RUN:-<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_recovery_dryrun}"
SEED="${SEED:-0}"
TS="${TS:-taskset -c 0-47,96-143}"
A1_STEPS="${A1_STEPS:-50}"
A2_NUM_REPLICATES="${A2_NUM_REPLICATES:-24}"
A2_BATCH_SIZE="${A2_BATCH_SIZE:-2}"
A2_SEED="${A2_SEED:-3001}"
B_STEPS="${B_STEPS:-25}"
B_RESUME_STEPS="${B_RESUME_STEPS:-60}"
REGLYCO_JOBS="${REGLYCO_JOBS:-8}"

ALLOW_COEXIST_MD="${ALLOW_COEXIST_MD:-1}"
ALLOW_FOREIGN_MAX_MIB="${ALLOW_FOREIGN_MAX_MIB:-2500}"
ALLOW_FOREIGN_MAX_UTIL="${ALLOW_FOREIGN_MAX_UTIL:-15}"
ALLOW_FOREIGN_MAX_POWER_W="${ALLOW_FOREIGN_MAX_POWER_W:-100}"

H="<DATA_ROOT>/protein-design"
REC_PY="${H}/scripts/design/n624_wave10_recovery_dryrun.py"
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
ARM2_MSA_JSON="<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3_msa_cache/msa_full/msa_full_data.json"
GAL3C_MSA_JSON="<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m1_whole_enzyme/wt_gal3c_c173s_data.json"
PILOT_DIR="<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m1v3_pilot"
REGLYCO_BIN="<DATA_ROOT>/pd/tools/reglyco/bin/reglyco"
REGLYCO_GLYCANS="<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/glycans.tsv"
REGLYCO_CACHE="<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/cache"

JAX_CACHE_DIR="<DATA_ROOT>/tmp/jax_cache_af3"
STATE_DIR="<DATA_ROOT>/tmp/pd_watch"
STATUS_FILE="${STATE_DIR}/n624_wave10_recovery_dryrun.status"
GPU_LOCK="<DATA_ROOT>/tmp/gpu.lock"

mkdir -p "$RUN" "$RUN/a1" "$RUN/a2" "$RUN/b" "$RUN/logs" "$STATE_DIR" "$JAX_CACHE_DIR" <DATA_ROOT>/logs <DATA_ROOT>/tmp
TIMINGS="$RUN/timings.tsv"
if [ ! -f "$TIMINGS" ]; then
  printf "stage\tstart_utc\tend_utc\twall_sec\n" > "$TIMINGS"
fi

log() { echo "[$(date -u +%FT%TZ)] [wave10_recovery] $*"; }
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
  --seed "$SEED"
  --run "$RUN"
  --full-bare-cif "$FULL_BARE_CIF"
  --full-bare-json "$FULL_BARE_JSON"
  --arm2-a3g3f-cif "$ARM2_CIF"
  --arm2-msa-json "$ARM2_MSA_JSON"
  --gal3c-msa-json "$GAL3C_MSA_JSON"
  --pilot-dir "$PILOT_DIR"
  --jax-cache-dir "$JAX_CACHE_DIR"
)

# ==============================================================================
# Stage A1 (GPU): Track A1 M2 af3_hall (2 x 50 steps) + Orthogonal AF3 + -ctl
# ==============================================================================
if [ ! -f "$RUN/.done_stage_a1" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_a1" "GPU A1: 2x${A1_STEPS} af3_hall on Sushi4+A3G3F + orthogonal AF3"
  log "GPU Stage A1 START"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$REC_PY" "${COMMON_ARGS[@]}" stage_a1 \
      --a1-steps "$A1_STEPS" \
      > "$RUN/logs/stage_a1.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_a1"
  record_timing "stage_a1" "$t0_u" "$t0_e"
  log "GPU Stage A1 DONE"
fi

# ==============================================================================
# Stage A1 CPU ReGlyco (Background — overlaps GPU Stage A2!)
# ==============================================================================
CPU_A1_PID=""
if [ ! -f "$RUN/.done_stage_a1_reglyco_cpu" ]; then
  log "CPU Stage A1 ReGlyco START (background, overlapping GPU A2)"
  (
    t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
    CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$REC_PY" "${COMMON_ARGS[@]}" stage_a1_reglyco_cpu \
      --reglyco-bin "$REGLYCO_BIN" \
      --reglyco-glycans "$REGLYCO_GLYCANS" \
      --reglyco-cache "$REGLYCO_CACHE" \
      --jobs "$REGLYCO_JOBS" \
      > "$RUN/logs/stage_a1_reglyco_cpu.log" 2>&1
    date -u +%FT%TZ > "$RUN/.done_stage_a1_reglyco_cpu"
    record_timing "stage_a1_reglyco_cpu" "$t0_u" "$t0_e"
  ) &
  CPU_A1_PID=$!
fi

# ==============================================================================
# Stage A2 (GPU): 65-95 aa RFD4 + Multi-Chain SolubleMPNN + AF3 + ReGlyco on Hits
# ==============================================================================
if [ ! -f "$RUN/.done_stage_a2" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  if [ ! -f "$RUN/.done_stage_a2_gen_mpnn" ]; then
    write_watch_state "stage_a2_gen_mpnn" "GPU A2: 65-95aa crop + ${A2_NUM_REPLICATES}-BB RFD4 + multi-chain SolubleMPNN"
    log "GPU Stage A2a START (RFD4 + multi-chain SolubleMPNN)"
    check_gpu
    ( exec 9>"$GPU_LOCK" && flock -s 9 && \
      $TS "$PY_RFD4" "$REC_PY" "${COMMON_ARGS[@]}" stage_a2_gen_mpnn \
        --open-seg-min 65 --open-seg-max 95 \
        --a2-num-replicates "$A2_NUM_REPLICATES" \
        --a2-batch-size "$A2_BATCH_SIZE" \
        --a2-seed "$A2_SEED" \
        --a2-max-bbs 6 \
        --min-sushi4-bsa 1100.0 \
        --rfd4-dir "$RFD4_DIR" \
        --rfd4-gen "$RFD4_GEN" \
        --rfd4-data "$RFD4_DATA" \
        --mpnn-py "$PY_MPNN" \
        --mpnn-dir "$MPNN_DIR" \
        --sol-mpnn-ckpt "$SOL_MPNN_CKPT" \
        --sc-mpnn-ckpt "$SC_MPNN_CKPT" \
        > "$RUN/logs/stage_a2_gen_mpnn.log" 2>&1 )
    date -u +%FT%TZ > "$RUN/.done_stage_a2_gen_mpnn"
  fi
  if [ ! -f "$RUN/.done_stage_a2_af3" ]; then
    write_watch_state "stage_a2_af3" "GPU A2: Hot-JAX AF3 + ReGlyco on hits (<=12 seqs + m2_a2_r5_ctl)"
    log "GPU Stage A2b START (AF3 + ReGlyco)"
    check_gpu
    ( exec 9>"$GPU_LOCK" && flock -s 9 && \
      $TS "$PY_AF3" "$REC_PY" "${COMMON_ARGS[@]}" stage_a2_af3 \
        --reglyco-bin "$REGLYCO_BIN" \
        --reglyco-glycans "$REGLYCO_GLYCANS" \
        --reglyco-cache "$REGLYCO_CACHE" \
        --jobs "$REGLYCO_JOBS" \
        > "$RUN/logs/stage_a2_af3.log" 2>&1 )
    date -u +%FT%TZ > "$RUN/.done_stage_a2_af3"
  fi
  date -u +%FT%TZ > "$RUN/.done_stage_a2"
  record_timing "stage_a2" "$t0_u" "$t0_e"
  log "GPU Stage A2 DONE"
fi

# Join background A1 CPU ReGlyco, combine A1+A2, and run Argon M2 audit
if [ -n "$CPU_A1_PID" ]; then
  log "Waiting for background CPU Stage A1 ReGlyco (pid=${CPU_A1_PID})..."
  wait "$CPU_A1_PID"
  CPU_A1_PID=""
fi
CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$REC_PY" "${COMMON_ARGS[@]}" stage_a_combine \
  > "$RUN/logs/stage_a_combine.log" 2>&1

run_argon_audit "m2_combined" \
  --check-round "$RUN/m2_recovery_combined.tsv" --profile m2_anchor --min-pass-count 2 \
  --check-sequences "$RUN/m2_recovery_combined.tsv" --name-col design_id --forbid-sequon
run_argon_audit "m2_promoted" \
  --check-round "$RUN/m2_recovery_promoted.tsv" --profile m2_anchor --min-pass-count 2 \
  --check-sequences "$RUN/m2_recovery_promoted.tsv" --name-col design_id --forbid-sequon

# ==============================================================================
# Stage B (GPU): Track B M1 Whole-Enzyme Glycan Retention (4x25 + Controls)
# ==============================================================================
if [ ! -f "$RUN/.done_stage_b" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_b" "GPU B: 2-state M1 af3_hall (4x${B_STEPS} + Step-25 rule) + 3 controls"
  log "GPU Stage B START"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$REC_PY" "${COMMON_ARGS[@]}" stage_b \
      --b-steps "$B_STEPS" \
      --b-resume-steps "$B_RESUME_STEPS" \
      > "$RUN/logs/stage_b.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_b"
  record_timing "stage_b" "$t0_u" "$t0_e"
  log "GPU Stage B DONE"
fi

run_argon_audit "m1_b" \
  --check-round "$RUN/b/m1_b_summary.tsv" --profile whole_enzyme_check --min-pass-count 1 \
  --check-sequences "$RUN/b/m1_b_denovo_only.tsv" --name-col design_id --forbid-sequon

# ==============================================================================
# Stage Report (CPU)
# ==============================================================================
if [ ! -f "$RUN/.done_report" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_report" "Aggregating recovery_summary.json"
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$REC_PY" "${COMMON_ARGS[@]}" stage_report \
    > "$RUN/logs/stage_report.log" 2>&1
  date -u +%FT%TZ > "$RUN/.done_report"
  record_timing "stage_report" "$t0_u" "$t0_e"
fi

write_watch_state "complete" "Wave 10 M1 & M2 recovery dry run complete -> $RUN"
log "Wave 10 M1 & M2 recovery dry run finished cleanly -> $RUN"
