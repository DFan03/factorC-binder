#!/usr/bin/env bash
# Wave 10 Track A-v2 M2 Recovery Runner (Step A-v2b [12 real_seq + 12 inert_ser] -> Step A-v2a -> ReGlyco -> Audit)
# Resumable (.done_stage_v2b_gen_mpnn, .done_stage_v2b_triage, .done_stage_v2a_hall_val,
# .done_stage_v2_reglyco, .done_report), pd_watch + timings.tsv, ALLOW_COEXIST_MD=1,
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

RUN="${RUN:-<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m2_v2}"
PREV_RUN="${PREV_RUN:-<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_recovery_dryrun}"
TS="${TS:-taskset -c 0-47,96-143}"
V2B_REPLICATES_PER_ARM="${V2B_REPLICATES_PER_ARM:-12}"
V2B_BATCH_SIZE="${V2B_BATCH_SIZE:-2}"
V2B_SEED="${V2B_SEED:-3101}"
V2A_STEPS="${V2A_STEPS:-25}"
V2A_RESUME_STEPS="${V2A_RESUME_STEPS:-45}"
REGLYCO_JOBS="${REGLYCO_JOBS:-8}"

ALLOW_COEXIST_MD="${ALLOW_COEXIST_MD:-1}"
ALLOW_FOREIGN_MAX_MIB="${ALLOW_FOREIGN_MAX_MIB:-2500}"
ALLOW_FOREIGN_MAX_UTIL="${ALLOW_FOREIGN_MAX_UTIL:-15}"
ALLOW_FOREIGN_MAX_POWER_W="${ALLOW_FOREIGN_MAX_POWER_W:-100}"

H="<DATA_ROOT>/protein-design"
V2_PY="${H}/scripts/design/n624_wave10_m2_v2.py"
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
REGLYCO_BIN="<DATA_ROOT>/pd/tools/reglyco/bin/reglyco"
REGLYCO_GLYCANS="<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/glycans.tsv"
REGLYCO_CACHE="<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/cache"

JAX_CACHE_DIR="<DATA_ROOT>/tmp/jax_cache_af3"
STATE_DIR="<DATA_ROOT>/tmp/pd_watch"
STATUS_FILE="${STATE_DIR}/n624_wave10_m2_v2.status"
GPU_LOCK="<DATA_ROOT>/tmp/gpu.lock"

mkdir -p "$RUN" "$RUN/v2b" "$RUN/v2a" "$RUN/logs" "$STATE_DIR" "$JAX_CACHE_DIR" <DATA_ROOT>/logs <DATA_ROOT>/tmp
TIMINGS="$RUN/timings.tsv"
if [ ! -f "$TIMINGS" ]; then
  printf "stage\tstart_utc\tend_utc\twall_sec\n" > "$TIMINGS"
fi

log() { echo "[$(date -u +%FT%TZ)] [wave10_m2_v2] $*"; }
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
  --prev-run "$PREV_RUN"
  --full-bare-cif "$FULL_BARE_CIF"
  --full-bare-json "$FULL_BARE_JSON"
  --arm2-a3g3f-cif "$ARM2_CIF"
  --arm2-msa-json "$ARM2_MSA_JSON"
  --jax-cache-dir "$JAX_CACHE_DIR"
)

# ==============================================================================
# Step A-v2b Part 1 (GPU): Cavity-1 + All-12-Sugar RFD4 A/B (12 real + 12 inert) + SolubleMPNN
# ==============================================================================
if [ ! -f "$RUN/.done_stage_v2b_gen_mpnn" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_v2b_gen_mpnn" "GPU v2b: Cavity-1 12-sugar RFD4 A/B (${V2B_REPLICATES_PER_ARM}+${V2B_REPLICATES_PER_ARM}) + SolubleMPNN"
  log "GPU Step A-v2b Part 1 START (RFD4 A/B + multi-chain SolubleMPNN)"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_RFD4" "$V2_PY" "${COMMON_ARGS[@]}" \
      --cav1-seg-min 62 --cav1-seg-max 82 \
      --v2b-replicates-per-arm "$V2B_REPLICATES_PER_ARM" \
      --v2b-batch-size "$V2B_BATCH_SIZE" \
      --v2b-seed "$V2B_SEED" \
      --v2b-max-bbs 6 \
      --min-sushi4-bsa 1100.0 \
      --rfd4-dir "$RFD4_DIR" \
      --rfd4-gen "$RFD4_GEN" \
      --rfd4-data "$RFD4_DATA" \
      --mpnn-py "$PY_MPNN" \
      --mpnn-dir "$MPNN_DIR" \
      --sol-mpnn-ckpt "$SOL_MPNN_CKPT" \
      --sc-mpnn-ckpt "$SC_MPNN_CKPT" \
      stage_v2b_gen_mpnn \
      > "$RUN/logs/stage_v2b_gen_mpnn.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_v2b_gen_mpnn"
  record_timing "stage_v2b_gen_mpnn" "$t0_u" "$t0_e"
  log "GPU Step A-v2b Part 1 DONE"
fi

# ==============================================================================
# Step A-v2b Part 2 (GPU): Quick arm2_n624_a3g3f Triage on <=6 Seqs -> Seed #2
# ==============================================================================
if [ ! -f "$RUN/.done_stage_v2b_triage" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_v2b_triage" "GPU v2b: quick arm2_n624_a3g3f AF3 triage (<=6 seqs -> Seed #2)"
  log "GPU Step A-v2b Part 2 START (AF3 triage)"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$V2_PY" "${COMMON_ARGS[@]}" \
      --v2b-max-bbs 6 \
      stage_v2b_triage \
      > "$RUN/logs/stage_v2b_triage.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_v2b_triage"
  record_timing "stage_v2b_triage" "$t0_u" "$t0_e"
  log "GPU Step A-v2b Part 2 DONE"
fi

# ==============================================================================
# Step A-v2a (GPU): Direct arm2_n624_a3g3f + Lazy Homodimer af3_hall (2x25->45) + Val + 2 Controls
# ==============================================================================
if [ ! -f "$RUN/.done_stage_v2a_hall_val" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_v2a_hall_val" "GPU v2a: 2x${V2A_STEPS}->${V2A_RESUME_STEPS} direct arm2+homodimer af3_hall + orthogonal AF3"
  log "GPU Step A-v2a START (af3_hall + orthogonal AF3 + 2 controls)"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$V2_PY" "${COMMON_ARGS[@]}" \
      --v2a-steps "$V2A_STEPS" \
      --v2a-resume-steps "$V2A_RESUME_STEPS" \
      stage_v2a_hall_val \
      > "$RUN/logs/stage_v2a_hall_val.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_v2a_hall_val"
  record_timing "stage_v2a_hall_val" "$t0_u" "$t0_e"
  log "GPU Step A-v2a DONE"
fi

# ==============================================================================
# CPU ReGlyco (N624 + N523) + Spec §5 Promotion + Argon Audit
# ==============================================================================
if [ ! -f "$RUN/.done_stage_v2_reglyco" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_v2_reglyco" "CPU ReGlyco (N624 + N523) + m2_v2_promoted.tsv"
  log "CPU ReGlyco & Finalize START"
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$V2_PY" "${COMMON_ARGS[@]}" \
    --reglyco-bin "$REGLYCO_BIN" \
    --reglyco-glycans "$REGLYCO_GLYCANS" \
    --reglyco-cache "$REGLYCO_CACHE" \
    --jobs "$REGLYCO_JOBS" \
    stage_v2_reglyco_and_finalize \
    > "$RUN/logs/stage_v2_reglyco.log" 2>&1
  date -u +%FT%TZ > "$RUN/.done_stage_v2_reglyco"
  record_timing "stage_v2_reglyco" "$t0_u" "$t0_e"
  log "CPU ReGlyco & Finalize DONE"
fi

run_argon_audit "m2_v2_summary" \
  --check-round "$RUN/m2_v2_summary.tsv" --profile m2_anchor --min-pass-count 2 \
  --check-sequences "$RUN/m2_v2_summary.tsv" --name-col design_id --forbid-sequon
run_argon_audit "m2_v2_promoted" \
  --check-round "$RUN/m2_v2_promoted.tsv" --profile m2_anchor --min-pass-count 2 \
  --check-sequences "$RUN/m2_v2_promoted.tsv" --name-col design_id --forbid-sequon

# ==============================================================================
# Stage Report (CPU)
# ==============================================================================
if [ ! -f "$RUN/.done_report" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_report" "Aggregating m2_v2_report.json"
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$V2_PY" "${COMMON_ARGS[@]}" \
    stage_report \
    > "$RUN/logs/stage_report.log" 2>&1
  date -u +%FT%TZ > "$RUN/.done_report"
  record_timing "stage_report" "$t0_u" "$t0_e"
fi

write_watch_state "complete" "Wave 10 Track A-v2 M2 recovery dry run complete -> $RUN"
log "Wave 10 Track A-v2 M2 recovery dry run finished cleanly -> $RUN"
