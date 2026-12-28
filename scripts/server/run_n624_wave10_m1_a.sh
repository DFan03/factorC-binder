#!/usr/bin/env bash
# Wave 10 Option M1-A Dry-Run Runner (7A Ctrl Smoke -> Inert-SER-Wall Sushi4+A3G3F RFD4 24 BBs -> LigandMPNN -> 2-Seed AF3)
# Resumable (.done_stage_m1a_ctrl_smoke, .done_stage_m1a_gen_mpnn, .done_stage_m1a_af3, .done_report),
# pd_watch + timings.tsv, ALLOW_COEXIST_MD=1, NUMA taskset -c 0-47,96-143, flock -s <DATA_ROOT>/tmp/gpu.lock,
# TZ=UTC, and automated non-fatal argon_audit.py checks.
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

RUN="${RUN:-<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m1_a}"
TS="${TS:-taskset -c 0-47,96-143}"
M1A_BRANCH_MODE="${M1A_BRANCH_MODE:-split_kn_il}"
M1A_NUM_REPLICATES="${M1A_NUM_REPLICATES:-24}"
M1A_BATCH_SIZE="${M1A_BATCH_SIZE:-2}"
M1A_SEED="${M1A_SEED:-4101}"
M1A_MAX_BBS="${M1A_MAX_BBS:-6}"

ALLOW_COEXIST_MD="${ALLOW_COEXIST_MD:-1}"
ALLOW_FOREIGN_MAX_MIB="${ALLOW_FOREIGN_MAX_MIB:-2500}"
ALLOW_FOREIGN_MAX_UTIL="${ALLOW_FOREIGN_MAX_UTIL:-15}"
ALLOW_FOREIGN_MAX_POWER_W="${ALLOW_FOREIGN_MAX_POWER_W:-100}"

H="<DATA_ROOT>/protein-design"
M1A_PY="${H}/scripts/design/n624_wave10_m1_a.py"
ARGON_PY="${H}/agents/argon-reviewer/tools/argon_audit.py"
M="<DATA_ROOT>/miniforge3/envs"
PY_RFD4="${M}/rfd4/bin/python"
RFD4_GEN="${M}/rfd4/bin/rfd4-generate"
RFD4_DIR="<DATA_ROOT>/pd/tools/rfd4_proteina"
RFD4_DATA="<DATA_ROOT>/pd/weights/rfd4_proteina/data_path"
PY_MPNN="${M}/mpnn/bin/python"
MPNN_DIR="<DATA_ROOT>/pd/tools/LigandMPNN"
LIG_MPNN_CKPT="<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_v_32_010_25.pt"
SC_MPNN_CKPT="<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_sc_v_32_002_16.pt"
PY_AF3="/opt/soft/anaconda3/envs/af3/bin/python"

ARM2_CIF="<DATA_ROOT>/pd/runs/2026-11-24_N624_glyco_bench/targets/af3_out/arm2_a3g3f/arm2_a3g3f_model.cif"
FULL_BARE_CIF="<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_model.cif"
FULL_BARE_JSON="<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_data.json"
GAL3C_MSA_JSON="<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m1_whole_enzyme/wt_gal3c_c173s_data.json"
PILOT_DIR="<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m1v3_pilot"

JAX_CACHE_DIR="<DATA_ROOT>/tmp/jax_cache_af3"
STATE_DIR="<DATA_ROOT>/tmp/pd_watch"
STATUS_FILE="${STATE_DIR}/n624_wave10_m1_a.status"
GPU_LOCK="<DATA_ROOT>/tmp/gpu.lock"

mkdir -p "$RUN" "$RUN/ctrl_smoke" "$RUN/gen" "$RUN/af3_val" "$RUN/logs" "$STATE_DIR" "$JAX_CACHE_DIR" <DATA_ROOT>/logs <DATA_ROOT>/tmp
TIMINGS="$RUN/timings.tsv"
if [ ! -f "$TIMINGS" ]; then
  printf "stage\tstart_utc\tend_utc\twall_sec\n" > "$TIMINGS"
fi

log() { echo "[$(date -u +%FT%TZ)] [wave10_m1_a] $*"; }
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
  --full-bare-cif "$FULL_BARE_CIF"
  --full-bare-json "$FULL_BARE_JSON"
  --arm2-a3g3f-cif "$ARM2_CIF"
  --gal3c-msa-json "$GAL3C_MSA_JSON"
  --pilot-dir "$PILOT_DIR"
  --jax-cache-dir "$JAX_CACHE_DIR"
)

# ==============================================================================
# Stage 0 (GPU, ~30s): Pre-Run Control Calibration Smoke Check (Gal3C-7A_ctl)
# ==============================================================================
if [ ! -f "$RUN/.done_stage_m1a_ctrl_smoke" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_m1a_ctrl_smoke" "GPU M1-A: pre-run Gal3C-7A_ctl AF3 calibration smoke check"
  log "GPU Stage M1-A Control Smoke Check START"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$M1A_PY" "${COMMON_ARGS[@]}" \
      stage_m1a_ctrl_smoke \
      > "$RUN/logs/stage_m1a_ctrl_smoke.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_m1a_ctrl_smoke"
  record_timing "stage_m1a_ctrl_smoke" "$t0_u" "$t0_e"
  log "GPU Stage M1-A Control Smoke Check DONE"
fi

# ==============================================================================
# Stage 1 (GPU): Inert-SER-Wall Sushi4+A3G3F RFD4 (24 BBs) + Pre-MPNN + LigandMPNN
# ==============================================================================
if [ ! -f "$RUN/.done_stage_m1a_gen_mpnn" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_m1a_gen_mpnn" "GPU M1-A: Inert-SER-wall RFD4 (${M1A_NUM_REPLICATES} BBs, ${M1A_BRANCH_MODE}) + LigandMPNN"
  log "GPU Stage M1-A Gen+MPNN START"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_RFD4" "$M1A_PY" "${COMMON_ARGS[@]}" \
      --seg-min 115 --seg-max 135 \
      --branch-mode "$M1A_BRANCH_MODE" \
      --num-replicates "$M1A_NUM_REPLICATES" \
      --batch-size "$M1A_BATCH_SIZE" \
      --rfd4-seed "$M1A_SEED" \
      --max-bbs "$M1A_MAX_BBS" \
      --rfd4-dir "$RFD4_DIR" \
      --rfd4-gen "$RFD4_GEN" \
      --rfd4-data "$RFD4_DATA" \
      --mpnn-py "$PY_MPNN" \
      --mpnn-dir "$MPNN_DIR" \
      --lig-mpnn-ckpt "$LIG_MPNN_CKPT" \
      --sc-mpnn-ckpt "$SC_MPNN_CKPT" \
      stage_m1a_gen_mpnn \
      > "$RUN/logs/stage_m1a_gen_mpnn.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_m1a_gen_mpnn"
  record_timing "stage_m1a_gen_mpnn" "$t0_u" "$t0_e"
  log "GPU Stage M1-A Gen+MPNN DONE"
fi

# ==============================================================================
# Stage 2 (GPU): 2-Seed Orthogonal AF3 + 3 Calibrated Controls (+ full994 on passers)
# ==============================================================================
if [ ! -f "$RUN/.done_stage_m1a_af3" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_m1a_af3" "GPU M1-A: 2-seed orthogonal AF3 (<= ${M1A_MAX_BBS} seqs + 3 controls)"
  log "GPU Stage M1-A 2-Seed AF3 START"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$M1A_PY" "${COMMON_ARGS[@]}" \
      --max-bbs "$M1A_MAX_BBS" \
      stage_m1a_af3 \
      > "$RUN/logs/stage_m1a_af3.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_m1a_af3"
  record_timing "stage_m1a_af3" "$t0_u" "$t0_e"
  log "GPU Stage M1-A 2-Seed AF3 DONE"
fi

run_argon_audit "m1_a_summary" \
  --check-round "$RUN/m1_a_summary.tsv" --profile whole_enzyme_check --min-pass-count 1 \
  --check-sequences "$RUN/m1_a_denovo_only.tsv" --name-col design_id --forbid-sequon
run_argon_audit "m1_a_promoted" \
  --check-round "$RUN/m1_a_promoted.tsv" --profile whole_enzyme_check --min-pass-count 1 \
  --check-sequences "$RUN/m1_a_denovo_only.tsv" --name-col design_id --forbid-sequon

# ==============================================================================
# Stage Report (CPU)
# ==============================================================================
if [ ! -f "$RUN/.done_report" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_report" "Aggregating m1_a_report.json"
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$M1A_PY" "${COMMON_ARGS[@]}" \
    stage_report \
    > "$RUN/logs/stage_report.log" 2>&1
  date -u +%FT%TZ > "$RUN/.done_report"
  record_timing "stage_report" "$t0_u" "$t0_e"
fi

write_watch_state "complete" "Wave 10 Option M1-A dry run complete -> $RUN"
log "Wave 10 Option M1-A dry run finished cleanly -> $RUN"
