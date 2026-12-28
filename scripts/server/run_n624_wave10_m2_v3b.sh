#!/usr/bin/env bash
# Wave 10 Track A-v3B Rigid-Anchor M2 Recovery Runner (Step-0 Gated V3-B [S4+S5] -> Auto-Fallback V3-F [LCCL])
# Stages: stage_v3b_step0_router -> stage_v3b_gen_mpnn -> stage_v3b_triage -> stage_v3b_full_val -> stage_v3b_reglyco -> Argon audit -> stage_report
# Resumable (.done_*), pd_watch + timings.tsv, ALLOW_COEXIST_MD=1, NUMA taskset -c 0-47,96-143,
# flock -s <DATA_ROOT>/tmp/gpu.lock, TZ=UTC, bash<4.4 safe array expansion, and clean circuit-breaker halt on exit 2.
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

RUN="${RUN:-<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m2_v3b}"
TS="${TS:-taskset -c 0-47,96-143}"
FORCE_ARM="${FORCE_ARM:-}"
SKIP_STEP0_IF_FORCED="${SKIP_STEP0_IF_FORCED:-1}"
P4_HOTSPOT_PRESET="${P4_HOTSPOT_PRESET:-wave1}"
P4_SEG_MIN="${P4_SEG_MIN:-70}"
P4_SEG_MAX="${P4_SEG_MAX:-90}"
REPLICATES="${REPLICATES:-24}"
BATCH_SIZE="${BATCH_SIZE:-2}"
V3B_SEED="${V3B_SEED:-3301}"
V3F_SEED="${V3F_SEED:-3302}"
MAX_BBS="${MAX_BBS:-8}"
MPNN_SAMPLES="${MPNN_SAMPLES:-8}"
KEEP_PER_BB="${KEEP_PER_BB:-2}"
VANILLA_MPNN_SAMPLES="${VANILLA_MPNN_SAMPLES:-0}"
VANILLA_KEEP_PER_BB="${VANILLA_KEEP_PER_BB:-0}"
REQUIRE_ALL_BETA="${REQUIRE_ALL_BETA:-0}"
MAX_BETA_HELIX_FRAC="${MAX_BETA_HELIX_FRAC:-0.15}"
MAX_TRIAGE_SEQS="${MAX_TRIAGE_SEQS:-16}"
CTLD_TRIAGE_MAX_BBS="${CTLD_TRIAGE_MAX_BBS:-8}"
VAL_MAX_BBS="${VAL_MAX_BBS:-4}"
REGLYCO_JOBS="${REGLYCO_JOBS:-8}"

ALLOW_COEXIST_MD="${ALLOW_COEXIST_MD:-1}"
ALLOW_FOREIGN_MAX_MIB="${ALLOW_FOREIGN_MAX_MIB:-2500}"
ALLOW_FOREIGN_MAX_UTIL="${ALLOW_FOREIGN_MAX_UTIL:-15}"
ALLOW_FOREIGN_MAX_POWER_W="${ALLOW_FOREIGN_MAX_POWER_W:-100}"

H="<DATA_ROOT>/protein-design"
V3B_PY="${H}/scripts/design/n624_wave10_m2_v3b.py"
ARGON_PY="${H}/agents/argon-reviewer/tools/argon_audit.py"
M="<DATA_ROOT>/miniforge3/envs"
PY_RFD4="${M}/rfd4/bin/python"
RFD4_GEN="${M}/rfd4/bin/rfd4-generate"
RFD4_DIR="<DATA_ROOT>/pd/tools/rfd4_proteina"
RFD4_DATA="<DATA_ROOT>/pd/weights/rfd4_proteina/data_path"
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
STATUS_FILE="${STATE_DIR}/n624_wave10_m2_v3b.status"
GPU_LOCK="<DATA_ROOT>/tmp/gpu.lock"

mkdir -p "$RUN" "$RUN/v3b" "$RUN/logs" "$STATE_DIR" "$JAX_CACHE_DIR" <DATA_ROOT>/logs <DATA_ROOT>/tmp
TIMINGS="$RUN/timings.tsv"
if [ ! -f "$TIMINGS" ]; then
  printf "stage\tstart_utc\tend_utc\twall_sec\n" > "$TIMINGS"
fi

log() { echo "[$(date -u +%FT%TZ)] [wave10_m2_v3b] $*"; }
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
  log "Circuit breaker triggered at ${stg}; writing m2_v3b_report.json and halting cleanly (exit 2)."
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$V3B_PY" "${COMMON_ARGS[@]}" \
    stage_report > "$RUN/logs/stage_report.log" 2>&1 || true
  write_watch_state "circuit_breaker_stop" "Halted cleanly at ${stg} -> $RUN/m2_v3b_report.json"
  exit 2
}

FORCE_ARM_FLAGS=()
if [ -n "$FORCE_ARM" ]; then
  FORCE_ARM_FLAGS=(--force-arm "$FORCE_ARM")
fi
WAVE3_FLAGS=()
if [ "$REQUIRE_ALL_BETA" = "1" ]; then
  WAVE3_FLAGS+=(--require-all-beta --max-beta-helix-frac "$MAX_BETA_HELIX_FRAC")
fi

COMMON_ARGS=(
  --run "$RUN"
  --full-bare-cif "$FULL_BARE_CIF"
  --full-bare-json "$FULL_BARE_JSON"
  --arm2-a3g3f-cif "$ARM2_CIF"
  --jax-cache-dir "$JAX_CACHE_DIR"
  ${FORCE_ARM_FLAGS[@]+"${FORCE_ARM_FLAGS[@]}"}
)

# ==============================================================================
# Step 0 (GPU ~30 s): Apo AF3 Rigidity Router (549..726 & 411..726 -> V3B_S4S5 or V3F_LCCL)
# ==============================================================================
if [ ! -f "$RUN/.done_stage_v3b_step0_router" ]; then
  if [ -n "$FORCE_ARM" ] && [ "$SKIP_STEP0_IF_FORCED" = "1" ]; then
    log "GPU Step 0 SKIPPED cleanly (FORCE_ARM=${FORCE_ARM}, SKIP_STEP0_IF_FORCED=1)"
    printf '{"active_arm": "%s", "forced_arm": "%s", "hinge_detected": false, "routing_tag": "FORCED_SKIP_STEP0", "reason": ""}\n' \
      "$FORCE_ARM" "$FORCE_ARM" > "$RUN/v3b/step0_router.json"
    date -u +%FT%TZ > "$RUN/.done_stage_v3b_step0_router"
  else
    t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
    write_watch_state "stage_v3b_step0_router" "GPU Step 0: 549..726 & 411..726 apo AF3 rigidity router"
    log "GPU Step 0 START (Sushi4+Sushi5 rigidity router -> V3B_S4S5 or auto-fallback V3F_LCCL)"
    check_gpu
    ( exec 9>"$GPU_LOCK" && flock -s 9 && \
      $TS "$PY_AF3" "$V3B_PY" "${COMMON_ARGS[@]}" \
        stage_v3b_step0_router \
        > "$RUN/logs/stage_v3b_step0_router.log" 2>&1 )
    date -u +%FT%TZ > "$RUN/.done_stage_v3b_step0_router"
    record_timing "stage_v3b_step0_router" "$t0_u" "$t0_e"
    log "GPU Step 0 DONE ($(cat "$RUN/v3b/step0_router.json" | tr '\n' ' ' | sed 's/  */ /g' | cut -c1-200))"
  fi
fi

# ==============================================================================
# Step 1 + Step 2 (GPU): Active-Arm Void-Centered RFD4 + Hybrid SolubleMPNN/ProteinMPNN
# ==============================================================================
if [ ! -f "$RUN/.done_stage_v3b_gen_mpnn" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_v3b_gen_mpnn" "GPU Step 1-2: Active-arm real_seq RFD4 (${REPLICATES} BBs, p4=${P4_HOTSPOT_PRESET}) + MPNN"
  log "GPU Step 1-2 START (crop + roundtrip + RFD4[${REPLICATES}] + gates + hybrid MPNN sol=${MPNN_SAMPLES}/${KEEP_PER_BB} van=${VANILLA_MPNN_SAMPLES}/${VANILLA_KEEP_PER_BB})"
  check_gpu
  rc=0
  set +e
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_RFD4" "$V3B_PY" "${COMMON_ARGS[@]}" \
      --p4-hotspot-preset "$P4_HOTSPOT_PRESET" \
      --p4-seg-min "$P4_SEG_MIN" \
      --p4-seg-max "$P4_SEG_MAX" \
      --replicates "$REPLICATES" \
      --batch-size "$BATCH_SIZE" \
      --v3b-seed "$V3B_SEED" \
      --v3f-seed "$V3F_SEED" \
      --max-bbs "$MAX_BBS" \
      --mpnn-samples "$MPNN_SAMPLES" \
      --keep-per-bb "$KEEP_PER_BB" \
      --vanilla-mpnn-ckpt "$VANILLA_MPNN_CKPT" \
      --vanilla-mpnn-samples "$VANILLA_MPNN_SAMPLES" \
      --vanilla-keep-per-bb "$VANILLA_KEEP_PER_BB" \
      ${WAVE3_FLAGS[@]+"${WAVE3_FLAGS[@]}"} \
      --rfd4-dir "$RFD4_DIR" \
      --rfd4-gen "$RFD4_GEN" \
      --rfd4-data "$RFD4_DATA" \
      --mpnn-py "$PY_MPNN" \
      --mpnn-dir "$MPNN_DIR" \
      --sol-mpnn-ckpt "$SOL_MPNN_CKPT" \
      --sc-mpnn-ckpt "$SC_MPNN_CKPT" \
      stage_v3b_gen_mpnn \
      > "$RUN/logs/stage_v3b_gen_mpnn.log" 2>&1 )
  rc=$?
  set -e
  record_timing "stage_v3b_gen_mpnn" "$t0_u" "$t0_e"
  if [ "$rc" -eq 2 ]; then
    emit_report_and_halt_breaker "stage_v3b_gen_mpnn"
  elif [ "$rc" -ne 0 ]; then
    log "Step 1-2 failed with rc=${rc}"
    exit "$rc"
  fi
  date -u +%FT%TZ > "$RUN/.done_stage_v3b_gen_mpnn"
  log "GPU Step 1-2 DONE"
fi

# ==============================================================================
# Step 3 (GPU): Primary Rigid-Target + Bridge-Filtered CTLD-Competition AF3 Triage
# ==============================================================================
if [ ! -f "$RUN/.done_stage_v3b_triage" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_v3b_triage" "GPU Step 3: Primary + CTLD-competition AF3 triage"
  log "GPU Step 3 START (primary <=${MAX_TRIAGE_SEQS} + bridge-filtered CTLD <=${CTLD_TRIAGE_MAX_BBS} BBs)"
  check_gpu
  rc=0
  set +e
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$V3B_PY" "${COMMON_ARGS[@]}" \
      --max-bbs "$MAX_BBS" \
      --max-triage-seqs "$MAX_TRIAGE_SEQS" \
      --ctld-triage-max-bbs "$CTLD_TRIAGE_MAX_BBS" \
      --val-max-bbs "$VAL_MAX_BBS" \
      stage_v3b_triage \
      > "$RUN/logs/stage_v3b_triage.log" 2>&1 )
  rc=$?
  set -e
  record_timing "stage_v3b_triage" "$t0_u" "$t0_e"
  if [ "$rc" -eq 2 ]; then
    emit_report_and_halt_breaker "stage_v3b_triage"
  elif [ "$rc" -ne 0 ]; then
    log "Step 3 failed with rc=${rc}"
    exit "$rc"
  fi
  date -u +%FT%TZ > "$RUN/.done_stage_v3b_triage"
  log "GPU Step 3 DONE"
fi

# ==============================================================================
# Step 4 (GPU): Orthogonal 3-Seed +A3G3F Validation, Apo, Homodimer & 2 Controls
# ==============================================================================
if [ ! -f "$RUN/.done_stage_v3b_full_val" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_v3b_full_val" "GPU Step 4: 3-seed +A3G3F + apo + homodimer + 2 controls"
  log "GPU Step 4 START (orthogonal +A3G3F validation + 2 controls)"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$V3B_PY" "${COMMON_ARGS[@]}" \
      --val-max-bbs "$VAL_MAX_BBS" \
      stage_v3b_full_val \
      > "$RUN/logs/stage_v3b_full_val.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_v3b_full_val"
  record_timing "stage_v3b_full_val" "$t0_u" "$t0_e"
  log "GPU Step 4 DONE"
fi

# ==============================================================================
# Step 5 (CPU): Offline ReGlyco (A:624 & A:523, 100 frames) + Promotion + Argon Audits
# ==============================================================================
if [ ! -f "$RUN/.done_stage_v3b_reglyco" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_v3b_reglyco" "CPU ReGlyco (A:624 & A:523 on full_bare-mapped PDB) + m2_v3b_promoted.tsv"
  log "CPU ReGlyco & Finalize START"
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$V3B_PY" "${COMMON_ARGS[@]}" \
    --reglyco-bin "$REGLYCO_BIN" \
    --reglyco-glycans "$REGLYCO_GLYCANS" \
    --reglyco-cache "$REGLYCO_CACHE" \
    --jobs "$REGLYCO_JOBS" \
    stage_v3b_reglyco \
    > "$RUN/logs/stage_v3b_reglyco.log" 2>&1
  date -u +%FT%TZ > "$RUN/.done_stage_v3b_reglyco"
  record_timing "stage_v3b_reglyco" "$t0_u" "$t0_e"
  log "CPU ReGlyco & Finalize DONE"
fi

run_argon_audit "m2_v3b_summary" \
  --check-round "$RUN/m2_v3b_summary.tsv" --profile m2_anchor --min-pass-count 2 \
  --check-sequences "$RUN/m2_v3b_summary.tsv" --name-col design_id --forbid-sequon
run_argon_audit "m2_v3b_promoted" \
  --check-round "$RUN/m2_v3b_promoted.tsv" --profile m2_anchor --min-pass-count 2 \
  --check-sequences "$RUN/m2_v3b_promoted.tsv" --name-col design_id --forbid-sequon

# ==============================================================================
# Stage Report (CPU)
# ==============================================================================
if [ ! -f "$RUN/.done_report" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_report" "Aggregating m2_v3b_report.json"
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$V3B_PY" "${COMMON_ARGS[@]}" \
    stage_report \
    > "$RUN/logs/stage_report.log" 2>&1
  date -u +%FT%TZ > "$RUN/.done_report"
  record_timing "stage_report" "$t0_u" "$t0_e"
fi

write_watch_state "complete" "Wave 10 Track A-v3B M2 recovery dry run complete -> $RUN"
log "Wave 10 Track A-v3B M2 recovery dry run finished cleanly -> $RUN"
