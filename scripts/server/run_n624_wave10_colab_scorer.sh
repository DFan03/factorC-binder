#!/usr/bin/env bash
# Wave 10 Overnight Production & Colab Scorer Runner (Stages S0, S1, S2, S3)
# Starts Stage S0 IMMEDIATELY while Colab L4 shards generate, then streams S1 & S2 as
# m1_colab_merged.tsv / m2_colab_merged.tsv land on work (CPU ReGlyco overlapped with GPU).
# Resumable (.done_<stage>), pd_watch, ALLOW_COEXIST_MD=1, taskset -c 0-47,96-143, flock -s, TZ=UTC.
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

RUN="${RUN:-<DATA_ROOT>/pd/runs/2026-11-26_n624_wave10_prod}"
DRYRUN_DIR="${DRYRUN_DIR:-<DATA_ROOT>/pd/runs/2026-11-26_n624_wave10_dryrun}"
COLAB_M1_DIR="${COLAB_M1_DIR:-<DATA_ROOT>/pd/runs/2026-11-26_n624_wave10_colab_m1}"
COLAB_M2_DIR="${COLAB_M2_DIR:-<DATA_ROOT>/pd/runs/2026-11-26_n624_wave10_colab_m2}"
SEED="${SEED:-0}"
TS="${TS:-taskset -c 0-47,96-143}"
WAIT_TIMEOUT_SEC="${WAIT_TIMEOUT_SEC:-43200}"
POLL_INTERVAL_SEC="${POLL_INTERVAL_SEC:-30}"
ALLOW_DRYRUN_FALLBACK="${ALLOW_DRYRUN_FALLBACK:-0}"
S0_ONLY="${S0_ONLY:-0}"

ALLOW_COEXIST_MD="${ALLOW_COEXIST_MD:-1}"
ALLOW_FOREIGN_MAX_MIB="${ALLOW_FOREIGN_MAX_MIB:-2500}"
ALLOW_FOREIGN_MAX_UTIL="${ALLOW_FOREIGN_MAX_UTIL:-15}"
ALLOW_FOREIGN_MAX_POWER_W="${ALLOW_FOREIGN_MAX_POWER_W:-100}"

H="<DATA_ROOT>/protein-design"
SCORER_PY="${H}/scripts/design/n624_wave10_colab_scorer.py"
M="<DATA_ROOT>/miniforge3/envs"
PY_RFD4="${M}/rfd4/bin/python"
PY_AF3="/opt/soft/anaconda3/envs/af3/bin/python"
PY_STAB="${M}/stabddg/bin/python"
STAB_DIR="<DATA_ROOT>/pd/tools/StaB-ddG"
PY_TM="${M}/thermompnn/bin/python"
TM_DIR="<DATA_ROOT>/pd/tools/ThermoMPNN-D"

ARM2_CIF="<DATA_ROOT>/pd/runs/2026-11-24_N624_glyco_bench/targets/af3_out/arm2_a3g3f/arm2_a3g3f_model.cif"
FULL_BARE_CIF="<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_model.cif"
MSA_JSON="<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3_msa_cache/msa_full/msa_full_data.json"
REGLYCO_BIN="<DATA_ROOT>/pd/tools/reglyco/bin/reglyco"
REGLYCO_GLYCANS="<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/glycans.tsv"
REGLYCO_CACHE="<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/cache"

JAX_CACHE_DIR="<DATA_ROOT>/tmp/jax_cache_af3"
STATE_DIR="<DATA_ROOT>/tmp/pd_watch"
GPU_LOCK="<DATA_ROOT>/tmp/gpu.lock"

mkdir -p "$RUN" "$RUN/s0" "$RUN/s1" "$RUN/s2" "$RUN/s3" "$RUN/logs" "$STATE_DIR" "$JAX_CACHE_DIR" <DATA_ROOT>/logs <DATA_ROOT>/tmp
TIMINGS="$RUN/timings.tsv"
if [ ! -f "$TIMINGS" ]; then
  printf "stage\tstart_utc\tend_utc\twall_sec\n" > "$TIMINGS"
fi

log() { echo "[$(date -u +%FT%TZ)] [wave10_prod] $*"; }
write_watch_state() {
  local stg="$1" msg="$2"
  local tmp="${STATE_DIR}/n624_wave10_prod.status.$$"
  printf "%s\t%s\t%s\n" "$(date -u +%FT%TZ)" "$stg" "$msg" > "$tmp"
  mv -f "$tmp" "${STATE_DIR}/n624_wave10_prod.status"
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
# Stage S0: IMMEDIATE GPU Start While Colab Swarm Generates
# ==============================================================================
if [ ! -f "$RUN/.done_stage_s0" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_s0" "3-seed AF3 + 25-step af3_hall polish on dry-run M1 leads + WT_LECTIN-Gal3C"
  log "GPU Stage S0 START: dry-run M1 3-seed + 25-step polish + WT_LECTIN-Gal3C calibration"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$SCORER_PY" --seed "$SEED" stage_s0 \
      --run "$RUN" \
      --dryrun-dir "$DRYRUN_DIR" \
      --arm2-a3g3f-cif "$ARM2_CIF" \
      --full-bare-cif "$FULL_BARE_CIF" \
      --msa-json "$MSA_JSON" \
      --jax-cache-dir "$JAX_CACHE_DIR" \
      --polish-steps 25 --seeds "1,2,3" --wt-seeds "1,2,3" \
      > "$RUN/logs/stage_s0.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_s0"
  record_timing "stage_s0" "$t0_u" "$t0_e"
  log "GPU Stage S0 DONE"
fi

if [ "$S0_ONLY" = "1" ]; then
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$SCORER_PY" --seed "$SEED" stage_report --run "$RUN" > "$RUN/logs/stage_report.log" 2>&1
  write_watch_state "s0_complete" "Stage S0 complete (S0_ONLY=1)"
  log "S0_ONLY=1 complete; exiting cleanly."
  exit 0
fi

# ==============================================================================
# Streaming Wait & CPU/GPU Decoupled Dispatch for Colab M1 (S1) & Colab M2 (S2)
# ==============================================================================
m1_ready() {
  [ -f "$COLAB_M1_DIR/.done_colab_merged" ] && \
    [ -s "$COLAB_M1_DIR/m1_colab_merged.tsv" ] && \
    [ "$(wc -l < "$COLAB_M1_DIR/m1_colab_merged.tsv")" -ge 2 ]
}
m2_ready() {
  [ -f "$COLAB_M2_DIR/.done_colab_merged" ] && \
    [ -s "$COLAB_M2_DIR/m2_colab_merged.tsv" ] && \
    [ "$(wc -l < "$COLAB_M2_DIR/m2_colab_merged.tsv")" -ge 2 ]
}

CPU_S2_PID=""
spawn_s2_reglyco_if_ready() {
  if [ -z "$CPU_S2_PID" ] && [ ! -f "$RUN/.done_stage_s2_reglyco_cpu" ] && m2_ready; then
    log "CPU Worker START (background): stage_s2_reglyco_cpu (ReGlyco N624 & N523)"
    write_watch_state "stage_s2_reglyco_cpu" "CPU ReGlyco v0.2.3 on Colab M2"
    (
      t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
      CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$SCORER_PY" --seed "$SEED" stage_s2_reglyco_cpu \
        --run "$RUN" \
        --colab-m2-dir "$COLAB_M2_DIR" \
        --arm2-a3g3f-cif "$ARM2_CIF" \
        --reglyco-bin "$REGLYCO_BIN" \
        --reglyco-glycans "$REGLYCO_GLYCANS" \
        --reglyco-cache "$REGLYCO_CACHE" \
        --jobs 8 > "$RUN/logs/stage_s2_reglyco_cpu.log" 2>&1
      date -u +%FT%TZ > "$RUN/.done_stage_s2_reglyco_cpu"
      record_timing "stage_s2_reglyco_cpu" "$t0_u" "$t0_e"
    ) &
    CPU_S2_PID=$!
  fi
}

run_s1_gpu() {
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_s1" "GPU S1: Colab M1 AF3 screen + 3-seed/25-step champion polish"
  log "GPU Stage S1 START (Colab M1)"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$SCORER_PY" --seed "$SEED" stage_s1 \
      --run "$RUN" \
      --colab-m1-dir "$COLAB_M1_DIR" \
      --arm2-a3g3f-cif "$ARM2_CIF" \
      --jax-cache-dir "$JAX_CACHE_DIR" \
      --max-shortlist 120 --max-champions 8 --polish-steps 25 --seeds "1,2,3" \
      > "$RUN/logs/stage_s1.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_s1"
  record_timing "stage_s1" "$t0_u" "$t0_e"
  log "GPU Stage S1 DONE"
}

run_s1b_complexa_gpu() {
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_s1b_complexa" "GPU S1B: Complexa 60 screen + 3-seed selective validation (4 Complexa + 4 RFD4)"
  log "GPU Stage S1B START (Arm 1B Complexa + Selective 3-seed)"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$SCORER_PY" --seed "$SEED" stage_s1b_complexa \
      --run "$RUN" \
      --colab-m1-dir "$COLAB_M1_DIR" \
      --arm2-a3g3f-cif "$ARM2_CIF" \
      --jax-cache-dir "$JAX_CACHE_DIR" \
      --max-shortlist 60 --max-complexa 4 --max-rfd4 4 --seeds "1,2,3" \
      > "$RUN/logs/stage_s1b_complexa.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_s1b_complexa"
  record_timing "stage_s1b_complexa" "$t0_u" "$t0_e"
  log "GPU Stage S1B DONE"
}

run_s2_gpu() {
  if [ -n "$CPU_S2_PID" ]; then
    log "Waiting for CPU Worker stage_s2_reglyco_cpu (pid=$CPU_S2_PID)..."
    wait "$CPU_S2_PID"
    CPU_S2_PID=""
  fi
  if [ ! -f "$RUN/.done_stage_s2_af3" ]; then
    t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
    write_watch_state "stage_s2_af3" "GPU S2a: Hot-JAX AF3 Sushi4/arm2/homodimer (<=40 M2)"
    log "GPU Stage S2a START: stage_s2_af3"
    check_gpu
    ( exec 9>"$GPU_LOCK" && flock -s 9 && \
      $TS "$PY_AF3" "$SCORER_PY" --seed "$SEED" stage_s2_af3 \
        --run "$RUN" --arm2-a3g3f-cif "$ARM2_CIF" --msa-json "$MSA_JSON" \
        --jax-cache-dir "$JAX_CACHE_DIR" --max-wt-leads 4 \
        > "$RUN/logs/stage_s2_af3.log" 2>&1 )
    date -u +%FT%TZ > "$RUN/.done_stage_s2_af3"
    record_timing "stage_s2_af3" "$t0_u" "$t0_e"
  fi
  if [ ! -f "$RUN/.done_stage_s2_ladder_prep" ]; then
    t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
    CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$SCORER_PY" --seed "$SEED" stage_s2_ladder_prep \
      --run "$RUN" > "$RUN/logs/stage_s2_ladder_prep.log" 2>&1
    date -u +%FT%TZ > "$RUN/.done_stage_s2_ladder_prep"
    record_timing "stage_s2_ladder_prep" "$t0_u" "$t0_e"
  fi
  if [ ! -f "$RUN/.done_stage_s2_ladder_scores" ]; then
    t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
    write_watch_state "stage_s2_ladder_scores" "GPU S2b: ThermoMPNN-D + StaB-ddG + tmol 0.2.0 (<=4 WT M2)"
    check_gpu
    for ld_dir in "$RUN/s2/ladder/"*/; do
      [ -d "$ld_dir" ] || continue
      wt_id="$(basename "$ld_dir")"
      [ -f "$ld_dir/${wt_id}_binder.pdb" ] || continue
      if [ ! -f "$ld_dir/${wt_id}_thermompnn.csv" ]; then
        ( cd "$TM_DIR" && exec 9>"$GPU_LOCK" && flock -s 9 && \
          $TS "$PY_TM" v2_ssm.py --mode single --pdb "$ld_dir/${wt_id}_binder.pdb" \
            --chains A --threshold 100 --batch_size 256 \
            --out "$ld_dir/${wt_id}_thermompnn" >> "$RUN/logs/s2_thermompnn.log" 2>&1 )
      fi
      if [ ! -f "$ld_dir/stabddg_out/stabddg.csv" ] && [ -s "$ld_dir/stabddg_mutations.csv" ] && [ "$(wc -l < "$ld_dir/stabddg_mutations.csv")" -gt 1 ]; then
        rm -rf "$ld_dir/stabddg_out"
        ( cd "$STAB_DIR" && exec 9>"$GPU_LOCK" && flock -s 9 && \
          $TS "$PY_STAB" run_stabddg.py \
            --checkpoint model_ckpts/stabddg.pt \
            --pdb_dir "$ld_dir/pdbs" \
            --csv_path "$ld_dir/stabddg_mutations.csv" \
            --output_dir "$ld_dir/stabddg_out" \
            --run_name stabddg \
            --pdb_dict_cache_name "" \
            --mc_samples 20 --trials 3 --seed 0 >> "$RUN/logs/s2_stabddg.log" 2>&1 )
      fi
    done
    ( exec 9>"$GPU_LOCK" && flock -s 9 && \
      $TS "$PY_RFD4" "$SCORER_PY" --seed "$SEED" stage_s2_ladder_tmol --run "$RUN" > "$RUN/logs/s2_tmol.log" 2>&1 )
    date -u +%FT%TZ > "$RUN/.done_stage_s2_ladder_scores"
    record_timing "stage_s2_ladder_scores" "$t0_u" "$t0_e"
  fi
  if [ ! -f "$RUN/.done_stage_s2_ladder_af3" ]; then
    t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
    write_watch_state "stage_s2_ladder_af3" "GPU S2c: AF3 pose-preservation on R0..R4 + R5_ctl"
    check_gpu
    ( exec 9>"$GPU_LOCK" && flock -s 9 && \
      $TS "$PY_AF3" "$SCORER_PY" --seed "$SEED" stage_s2_ladder_select_and_af3 \
        --run "$RUN" --arm2-a3g3f-cif "$ARM2_CIF" --msa-json "$MSA_JSON" \
        --jax-cache-dir "$JAX_CACHE_DIR" > "$RUN/logs/stage_s2_ladder_af3.log" 2>&1 )
    date -u +%FT%TZ > "$RUN/.done_stage_s2_ladder_af3"
    record_timing "stage_s2_ladder_af3" "$t0_u" "$t0_e"
  fi
  date -u +%FT%TZ > "$RUN/.done_stage_s2"
}

# Run stage_s1b_complexa immediately when .done_stage_s1 is present and .done_stage_s1b_complexa is absent (BEFORE blocking on M2 wait loop)
spawn_s2_reglyco_if_ready
if [ -f "$RUN/.done_stage_s1" ] && [ ! -f "$RUN/.done_stage_s1b_complexa" ] && [ -s "$COLAB_M1_DIR/m1_colab_merged.tsv" ]; then
  run_s1b_complexa_gpu
  spawn_s2_reglyco_if_ready
fi

wait_start=$(date -u +%s)
while true; do
  spawn_s2_reglyco_if_ready
  if [ ! -f "$RUN/.done_stage_s1" ] && m1_ready; then
    run_s1_gpu
    spawn_s2_reglyco_if_ready
  fi
  if [ -f "$RUN/.done_stage_s1" ] && [ ! -f "$RUN/.done_stage_s1b_complexa" ] && [ -s "$COLAB_M1_DIR/m1_colab_merged.tsv" ]; then
    run_s1b_complexa_gpu
    spawn_s2_reglyco_if_ready
  fi
  if [ ! -f "$RUN/.done_stage_s2" ]; then
    if [ -f "$RUN/.done_stage_s2_reglyco_cpu" ] || \
       { [ -n "$CPU_S2_PID" ] && { ! kill -0 "$CPU_S2_PID" 2>/dev/null || { [ -f "$RUN/.done_stage_s1" ] && [ -f "$RUN/.done_stage_s1b_complexa" ]; }; }; }; then
      run_s2_gpu
    fi
  fi
  if [ -f "$RUN/.done_stage_s1" ] && [ -f "$RUN/.done_stage_s1b_complexa" ] && [ -f "$RUN/.done_stage_s2" ]; then
    break
  fi
  now_ep=$(date -u +%s)
  if [ $((now_ep - wait_start)) -ge "$WAIT_TIMEOUT_SEC" ]; then
    log "Wait timeout (${WAIT_TIMEOUT_SEC}s) reached for Colab merged TSVs."
    break
  fi
  write_watch_state "waiting_colab" "Waiting for m1_colab_merged.tsv / m2_colab_merged.tsv"
  sleep "$POLL_INTERVAL_SEC"
done

# ==============================================================================
# Stage S3: Ternary Single-Chain Heterobivalent Fusion Verification
# ==============================================================================
if [ ! -f "$RUN/.done_stage_s3" ] && { [ -f "$RUN/.done_stage_s2" ] || [ "$ALLOW_DRYRUN_FALLBACK" = "1" ]; }; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_s3" "GPU S3: Apo + 3-seed arm2_dual + full_bare + His6 + bare_arm2"
  log "GPU Stage S3 START: Ternary Single-Chain Fusions"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$SCORER_PY" --seed "$SEED" stage_s3 \
      --run "$RUN" \
      --dryrun-dir "$DRYRUN_DIR" \
      --allow-dryrun-fallback "$ALLOW_DRYRUN_FALLBACK" \
      --arm2-a3g3f-cif "$ARM2_CIF" \
      --full-bare-cif "$FULL_BARE_CIF" \
      --msa-json "$MSA_JSON" \
      --jax-cache-dir "$JAX_CACHE_DIR" \
      --seeds "1,2,3" > "$RUN/logs/stage_s3.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_s3"
  record_timing "stage_s3" "$t0_u" "$t0_e"
  log "GPU Stage S3 DONE"
fi

if [ ! -f "$RUN/.done_stage_report" ]; then
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$SCORER_PY" --seed "$SEED" stage_report --run "$RUN" \
    > "$RUN/logs/stage_report.log" 2>&1
  date -u +%FT%TZ > "$RUN/.done_stage_report"
fi

date -u +%FT%TZ > "$RUN/.done_all"
write_watch_state "done" "Wave 10 Prod/Colab Scorer COMPLETE"
log "WAVE 10 COLAB SCORER COMPLETE -> $RUN"
