#!/usr/bin/env bash
# Wave 10 M1 v3 Steric-Envelope Pilot Runner (Stages P0, P1, P2, P3, P4)
# Full Sushi4 (63 aa) + 12-sugar A3G3F (146 heavy atoms) steric envelope inside RFD4 (NO C_RAS=BURIED),
# arm2==0-first Stage P2 selection (+ 3 skipped v2 arm2==0 backbones), and monotonic Stage P4 polish.
# Resumable (.done_stage_p0..p4), TZ=UTC, ALLOW_COEXIST_MD=1, flock -s <DATA_ROOT>/tmp/gpu.lock,
# NUMA taskset -c 0-47,96-143, pd_watch <DATA_ROOT>/tmp/pd_watch/n624_wave10_m1v3_pilot.status.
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

M1_MODE="${M1_MODE:-v3_steric}"
RUN="${RUN:-<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m1v3_pilot}"
SEED="${SEED:-0}"
TS="${TS:-taskset -c 0-47,96-143}"
SMOKE_ONLY="${SMOKE_ONLY:-0}"

ALLOW_COEXIST_MD="${ALLOW_COEXIST_MD:-1}"
ALLOW_FOREIGN_MAX_MIB="${ALLOW_FOREIGN_MAX_MIB:-2500}"
ALLOW_FOREIGN_MAX_UTIL="${ALLOW_FOREIGN_MAX_UTIL:-15}"
ALLOW_FOREIGN_MAX_POWER_W="${ALLOW_FOREIGN_MAX_POWER_W:-100}"

H="<DATA_ROOT>/protein-design"
M1V2_PY="${H}/scripts/design/n624_wave10_m1v2_pocket.py"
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
WT_LECTIN_CIF="<DATA_ROOT>/pd/runs/2026-11-26_n624_wave10_prod/s0/wt_lectin_af3/wt_lectin-gal3c-c173s_lacnac_s1/wt_lectin-gal3c-c173s_lacnac_s1_model.cif"
S01_038_CIF="<DATA_ROOT>/pd/runs/2026-11-26_n624_wave10_prod/s1/af3_screen/s01_m1_arm1a_opt1a_038_lmpnn2_pos/s01_m1_arm1a_opt1a_038_lmpnn2_pos_model.cif"
PROD_S1_TSV="<DATA_ROOT>/pd/runs/2026-11-26_n624_wave10_prod/s1/m1_colab_af3_screen.tsv"
V2_EXTRA_DIR="${V2_EXTRA_DIR:-<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m1v2_pilot/p1/gen}"
V2_EXTRA_IDS="${V2_EXTRA_IDS:-m1v2_opt1a_ctx_cath_2_60_40_06,m1v2_opt1a_ctx_cath_3_10_450_06,m1v2_opt1a_ctx_cath_3_10_450_07}"

JAX_CACHE_DIR="<DATA_ROOT>/tmp/jax_cache_af3"
STATE_DIR="<DATA_ROOT>/tmp/pd_watch"
STATUS_FILE="${STATE_DIR}/n624_wave10_m1v3_pilot.status"
GPU_LOCK="<DATA_ROOT>/tmp/gpu.lock"

mkdir -p "$RUN" "$RUN/prep" "$RUN/p1" "$RUN/p2" "$RUN/p3" "$RUN/p4" "$RUN/logs" "$STATE_DIR" "$JAX_CACHE_DIR" <DATA_ROOT>/logs <DATA_ROOT>/tmp
TIMINGS="$RUN/timings.tsv"
if [ ! -f "$TIMINGS" ]; then
  printf "stage\tstart_utc\tend_utc\twall_sec\n" > "$TIMINGS"
fi

log() { echo "[$(date -u +%FT%TZ)] [wave10_m1v3] $*"; }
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

# ==============================================================================
# Stage P0 (CPU): RFD4 Annotated CIF Prep (Sushi4 + 12-sugar A3G3F) + Calibration
# ==============================================================================
if [ ! -f "$RUN/.done_stage_p0" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_p0" "RFD4 v3_steric CIF prep (6 specs, Sushi4+A3G3F, NO C_RAS=BURIED) + P0 calib"
  log "Stage P0 START: stage_p0_calibrate (--mode ${M1_MODE})"
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$M1V2_PY" --seed "$SEED" --mode "$M1_MODE" stage_p0_calibrate \
    --run "$RUN" \
    --arm2-a3g3f-cif "$ARM2_CIF" \
    --wt-lectin-cif "$WT_LECTIN_CIF" \
    --s01-038-cif "$S01_038_CIF" \
    > "$RUN/logs/stage_p0.log" 2>&1
  date -u +%FT%TZ > "$RUN/.done_stage_p0"
  record_timing "stage_p0" "$t0_u" "$t0_e"
  log "Stage P0 DONE"
fi

# ==============================================================================
# Stage P1 (GPU): 3-BB Smoke Check + 90-BB Stratified RFD4 Generation
# ==============================================================================
if [ ! -f "$RUN/.done_stage_p1" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  SMOKE_FLAG=""
  if [ "$SMOKE_ONLY" = "1" ]; then
    SMOKE_FLAG="--smoke-only"
  fi
  write_watch_state "stage_p1" "GPU P1: 3-BB smoke check + 90-BB stratified RFD4 generation (v3_steric)"
  log "GPU Stage P1 START (SMOKE_ONLY=${SMOKE_ONLY}, MODE=${M1_MODE})"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_RFD4" "$M1V2_PY" --seed "$SEED" --mode "$M1_MODE" stage_p1_gen \
      --run "$RUN" \
      --arm2-a3g3f-cif "$ARM2_CIF" \
      --rfd4-dir "$RFD4_DIR" \
      --rfd4-gen "$RFD4_GEN" \
      --rfd4-data "$RFD4_DATA" \
      $SMOKE_FLAG \
      > "$RUN/logs/stage_p1.log" 2>&1 )
  if [ "$SMOKE_ONLY" = "1" ]; then
    write_watch_state "stage_p1_smoke_done" "Stage P1 3-BB smoke check complete (SMOKE_ONLY=1)"
    log "SMOKE_ONLY=1 complete; stopping before full 90-BB generation."
    exit 0
  fi
  date -u +%FT%TZ > "$RUN/.done_stage_p1"
  record_timing "stage_p1" "$t0_u" "$t0_e"
  log "GPU Stage P1 DONE"
fi

# ==============================================================================
# Stage P2 (CPU Gate + GPU LigandMPNN): arm2==0-first Gate + 3 Skipped v2 BBs
# ==============================================================================
if [ ! -f "$RUN/.done_stage_p2" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_p2" "GPU P2: arm2==0-first gate + Chain A steric LigandMPNN (+3 v2 BBs)"
  log "GPU Stage P2 START: stage_p2_mpnn (--mode ${M1_MODE})"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_RFD4" "$M1V2_PY" --seed "$SEED" --mode "$M1_MODE" stage_p2_mpnn \
      --run "$RUN" \
      --arm2-a3g3f-cif "$ARM2_CIF" \
      --full-bare-cif "$FULL_BARE_CIF" \
      --mpnn-py "$PY_MPNN" \
      --mpnn-dir "$MPNN_DIR" \
      --lig-mpnn-ckpt "$LIG_MPNN_CKPT" \
      --sc-mpnn-ckpt "$SC_MPNN_CKPT" \
      --extra-backbones-dir "$V2_EXTRA_DIR" \
      --extra-backbone-ids "$V2_EXTRA_IDS" \
      > "$RUN/logs/stage_p2.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_p2"
  record_timing "stage_p2" "$t0_u" "$t0_e"
  log "GPU Stage P2 DONE"
fi

# ==============================================================================
# Stage P3 (GPU): Hot-JAX AF3 Stem-Context Screening + Embedding Gate
# ==============================================================================
if [ ! -f "$RUN/.done_stage_p3" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_p3" "GPU P3: Hot-JAX AF3 stem-context screening (<=150 seqs)"
  log "GPU Stage P3 START: stage_p3_af3 (--mode ${M1_MODE})"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$M1V2_PY" --seed "$SEED" --mode "$M1_MODE" stage_p3_af3 \
      --run "$RUN" \
      --arm2-a3g3f-cif "$ARM2_CIF" \
      --full-bare-cif "$FULL_BARE_CIF" \
      --jax-cache-dir "$JAX_CACHE_DIR" \
      --max-shortlist 150 \
      > "$RUN/logs/stage_p3.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_p3"
  record_timing "stage_p3" "$t0_u" "$t0_e"
  log "GPU Stage P3 DONE"
fi

# ==============================================================================
# Stage P4 (GPU): Monotonic Pocket-Locked af3_hall v2 + 3-Seed Validation
# ==============================================================================
if [ ! -f "$RUN/.done_stage_p4" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_p4" "GPU P4: Monotonic pocket-locked af3_hall v2 (25 steps) + 3-seed validation"
  log "GPU Stage P4 START: stage_p4_polish (--mode ${M1_MODE})"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$M1V2_PY" --seed "$SEED" --mode "$M1_MODE" stage_p4_polish \
      --run "$RUN" \
      --arm2-a3g3f-cif "$ARM2_CIF" \
      --full-bare-cif "$FULL_BARE_CIF" \
      --jax-cache-dir "$JAX_CACHE_DIR" \
      --prod-s1-tsv "$PROD_S1_TSV" \
      --polish-steps 25 \
      --seeds "1,2,3" \
      > "$RUN/logs/stage_p4.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_p4"
  record_timing "stage_p4" "$t0_u" "$t0_e"
  log "GPU Stage P4 DONE"
fi

write_watch_state "complete" "Wave 10 M1 v3 steric pilot complete"
log "Wave 10 M1 v3 steric pilot finished cleanly -> $RUN"
