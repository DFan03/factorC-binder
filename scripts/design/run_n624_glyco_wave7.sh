#!/usr/bin/env bash
# Wave 7 Runner: Direct 215-aa `arm2 + A3G3F` AF3-Hallucination Co-Evolution from Proven `w2a_bb02` Seeds.
# Resumable (.done_<stage>), pd_watch instrumentation, polite shared-GPU guard (ALLOW_COEXIST_MD=1), TZ=UTC.
set -euo pipefail
export TZ=UTC
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TMPDIR="<DATA_ROOT>/tmp"
export HF_HOME="<DATA_ROOT>/hf_cache"
export HF_ENDPOINT="https://hf-mirror.com"
export ALLOW_BIOTITE_CCD=True
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONDONTWRITEBYTECODE=1

RUN="${RUN:-<DATA_ROOT>/pd/runs/2026-11-24_N624_glyco_bench}"
W7="${W7:-$RUN/wave7_arm2_a3g3f_af3hall}"
N_SEEDS="${N_SEEDS:-2}"
STEPS="${STEPS:-${STEP_N:-90}}"
MAX_PER_TRAJ="${MAX_PER_TRAJ:-2}"
MIN_HAMMING="${MIN_HAMMING:-4}"
MAX_FINALISTS="${MAX_FINALISTS:-6}"
SEED="${SEED:-0}"

TS="${TS:-taskset -c 0-47,96-143}"
export TS
ALLOW_FOREIGN_MAX_MIB="${ALLOW_FOREIGN_MAX_MIB:-2000}"
ALLOW_COEXIST_MD="${ALLOW_COEXIST_MD:-1}"
ALLOW_FOREIGN_MAX_UTIL="${ALLOW_FOREIGN_MAX_UTIL:-15}"
ALLOW_FOREIGN_MAX_POWER_W="${ALLOW_FOREIGN_MAX_POWER_W:-100}"

H="<DATA_ROOT>/protein-design"
M="<DATA_ROOT>/miniforge3/envs"
PYR="${M}/rfd4/bin/python"
PYT="${M}/torch/bin/python"
PY_AF3="${PY_AF3:-/opt/soft/anaconda3/envs/af3/bin/python}"
WAVE4_MASTER="${WAVE4_MASTER:-$H/glyco_binders/results/wave4_arm2_rfd4/wave4_master.tsv}"
MSA_JSON="${MSA_JSON:-<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3_msa_cache/msa_full/msa_full_data.json}"
GLYCANS_TSV="<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/glycans.tsv"
REGLYCO_CACHE="<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/cache"
JAX_CACHE_DIR="<DATA_ROOT>/tmp/jax_cache_af3"
STATE_DIR="<DATA_ROOT>/tmp/pd_watch"
GPU_LOCK="<DATA_ROOT>/tmp/gpu.lock"

mkdir -p "$W7" "$STATE_DIR" "$JAX_CACHE_DIR" <DATA_ROOT>/logs <DATA_ROOT>/tmp
TIMINGS="$W7/timings.tsv"
if [ ! -f "$TIMINGS" ]; then
  printf "stage\tstart_utc\tend_utc\telapsed_sec\n" > "$TIMINGS"
fi

log() { echo "[$(date -u +%FT%TZ)] [wave7] $*"; }
write_watch_state() {
  local stg="$1" msg="$2"
  local tmp="${STATE_DIR}/n624_wave7.status.$$"
  printf "%s\t%s\t%s\n" "$(date -u +%FT%TZ)" "$stg" "$msg" > "$tmp"
  mv -f "$tmp" "${STATE_DIR}/n624_wave7.status"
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
      log "Shared GPU busy by foreign active MD/gmx process (foreign_md=${foreign_md}); aborting politely."
      write_watch_state "paused_gpu_busy" "foreign_md=${foreign_md}"
      exit 75
    fi
    if [ "${gpu_util:-0}" -gt "$ALLOW_FOREIGN_MAX_UTIL" ] || [ "${gpu_power_w:-0}" -gt "$ALLOW_FOREIGN_MAX_POWER_W" ]; then
      log "Shared GPU busy (util=${gpu_util}%, power=${gpu_power_w}W); aborting politely."
      write_watch_state "paused_gpu_busy" "util=${gpu_util}%,power=${gpu_power_w}W"
      exit 75
    fi
  fi
}

handle_stage0_abort_if_triggered() {
  if [ -f "$W7/.done_stage0_abort" ]; then
    log "Stage 0 BIOLOGICAL ABORT triggered (.done_stage0_abort); skipping Stage 1 & Stage 2 cleanly."
    write_watch_state "done_stage0_abort" "Biological abort at Stage 0 (all 4 w2a_bb02 seeds failed baseline)"
    date -u +%FT%TZ > "$W7/.done_all"
    exit 0
  fi
}

# ==============================================================================
# Stage 0: Proven `w2a_bb02` Baseline Directly in 215-aa `arm2 + A3G3F` vs `bare`
# ==============================================================================
if [ ! -f "$W7/.done_stage0_baseline" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage0_baseline" "4 w2a_bb02 seeds in 215-aa arm2 + A3G3F vs bare"
  log "Stage 0: Scoring 4 proven w2a_bb02 seeds directly in 215-aa arm2 + A3G3F vs bare"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$H/scripts/design/n624_glyco_wave7.py" stage0_arm2_baseline \
      --run "$RUN" --out-dir "$W7" --wave4-master "$WAVE4_MASTER" \
      --msa-json "$MSA_JSON" --n-seeds "$N_SEEDS" \
      --tmp-root "<DATA_ROOT>/tmp" --jax-cache-dir "$JAX_CACHE_DIR" )
  date -u +%FT%TZ > "$W7/.done_stage0_baseline"
  record_timing "stage0_baseline" "$t0_u" "$t0_e"
fi
handle_stage0_abort_if_triggered

# ==============================================================================
# Stage 1: Direct 215-aa `arm2 + A3G3F` 2-Arm `af3_hall` (7A_lmpnn, 7B_carb x STEPS)
# ==============================================================================
if [ ! -f "$W7/.done_stage1_af3hall" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage1_af3hall" "2-arm arm2 af3_hall (7A_lmpnn, 7B_carb x ${STEPS} steps)"
  log "Stage 1: Shared-HotRunner 2-arm arm2 af3_hall (steps=${STEPS}, seeds=${N_SEEDS})"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$H/scripts/design/n624_glyco_wave7.py" stage1_arm2_af3hall \
      --run "$RUN" --out-dir "$W7" --msa-json "$MSA_JSON" \
      --steps "$STEPS" --max-per-traj "$MAX_PER_TRAJ" --min-hamming "$MIN_HAMMING" \
      --seed "$SEED" --tmp-root "<DATA_ROOT>/tmp" --jax-cache-dir "$JAX_CACHE_DIR" )
  date -u +%FT%TZ > "$W7/.done_stage1_af3hall"
  record_timing "stage1_af3hall" "$t0_u" "$t0_e"
fi

# ==============================================================================
# Stage 2A: Exterior SolubleMPNN + `arm2` (A3G3F, bare, A1G0F) + CPU ReGlyco
# ==============================================================================
if [ ! -f "$W7/.done_stage2a_prep" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage2a_prep" "Freeze <=6A pocket + SolubleMPNN exterior + prep Stage-2A AF3"
  log "Stage 2A-prep: Freezing <=6A evolved pocket + SolubleMPNN exterior + Stage-2A AF3 JSONs"
  check_gpu
  OMP_NUM_THREADS=2 $TS "$PYR" "$H/scripts/design/n624_glyco_wave7.py" stage2a_prep \
    --run "$RUN" --out-dir "$W7" --msa-json "$MSA_JSON" --interface-dist 6.0
  date -u +%FT%TZ > "$W7/.done_stage2a_prep"
  record_timing "stage2a_prep" "$t0_u" "$t0_e"
fi

if [ ! -f "$W7/.done_stage2a_af3" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage2a_af3" "Stage-2A AF3 (arm2 A3G3F, bare, A1G0F)"
  log "Stage 2A-AF3: Shared-HotRunner arm2 (A3G3F, bare, A1G0F) re-prediction"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$H/scripts/design/n624_glyco_wave7.py" stage2a_af3 \
      --out-dir "$W7" --jax-cache-dir "$JAX_CACHE_DIR" )
  date -u +%FT%TZ > "$W7/.done_stage2a_af3"
  record_timing "stage2a_af3" "$t0_u" "$t0_e"
fi

if [ ! -f "$W7/.done_stage2a_reglyco" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage2a_reglyco" "CPU-only ReGlyco (6 cached glycans)"
  log "Stage 2A-ReGlyco (CPU-ONLY): Offline ReGlyco across 6 cached glycans"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave7.py" stage2a_prep_reglyco \
    --out-dir "$W7"
  mkdir -p "$W7/stage2/reglyco_out/work"
  CARGS=()
  for p in "$W7/stage2/reglyco_pdbs/"*.pdb; do
    [ -f "$p" ] || continue
    CARGS+=(--complex "$(basename "$p" .pdb)=$p")
  done
  if [ "${#CARGS[@]}" -gt 0 ]; then
    CUDA_VISIBLE_DEVICES="" $TS "$PYT" "$H/scripts/design/reglyco_score.py" \
      "${CARGS[@]}" --glycans "$GLYCANS_TSV" --auto-uniprot-624 --site A:624 \
      --frames 100 --seeds 1 --cache "$REGLYCO_CACHE" \
      --workdir "$W7/stage2/reglyco_out/work" --out "$W7/stage2/reglyco_out/scores.tsv" --jobs 6
  fi
  date -u +%FT%TZ > "$W7/.done_stage2a_reglyco"
  record_timing "stage2a_reglyco" "$t0_u" "$t0_e"
fi

# ==============================================================================
# Stage 2B: Top <= 6 Finalists (N523+A3G3F, N767+A3G3F, A3G0F, mono, His6, tmol/SC)
# ==============================================================================
if [ ! -f "$W7/.done_stage2a_select" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage2a_select" "Score Stage-2A + select Top <=${MAX_FINALISTS} finalists + prep 2B"
  log "Stage 2A-select: Scoring Stage-2A + selecting Top <=${MAX_FINALISTS} Stage-2B finalists"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave7.py" stage2a_select_and_prep_2b \
    --run "$RUN" --out-dir "$W7" --msa-json "$MSA_JSON" --max-finalists "$MAX_FINALISTS"
  date -u +%FT%TZ > "$W7/.done_stage2a_select"
  record_timing "stage2a_select" "$t0_u" "$t0_e"
fi

if [ ! -f "$W7/.done_stage2b_af3" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage2b_af3" "Stage-2B AF3 (N523+A3G3F, N767+A3G3F, A3G0F, mono, His6)"
  log "Stage 2B-AF3: Finalist off-target decoys (A3G3F), A3G0F, monomer, and His6"
  if [ -s "$W7/stage2/stage2b_finalists.tsv" ] && [ "$(wc -l < "$W7/stage2/stage2b_finalists.tsv")" -gt 1 ]; then
    check_gpu
    ( exec 9>"$GPU_LOCK" && flock -s 9 && \
      $TS "$PY_AF3" "$H/scripts/design/n624_glyco_wave7.py" stage2b_af3 \
        --out-dir "$W7" --jax-cache-dir "$JAX_CACHE_DIR" )
  else
    log "Stage 2B-AF3: 0 finalists passed Stage-2A gates; skipping Stage-2B AF3 cleanly."
  fi
  date -u +%FT%TZ > "$W7/.done_stage2b_af3"
  record_timing "stage2b_af3" "$t0_u" "$t0_e"
fi

if [ ! -f "$W7/.done_stage2b_tmol" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage2b_tmol" "GPU tmol 0.2.0 relax + Python SC (n_pos=189)"
  log "Stage 2B-tmol: GPU tmol 0.2.0 relax + Python SC on finalists (--n-pos 189)"
  if [ -s "$W7/stage2/stage2b_finalists.tsv" ] && [ "$(wc -l < "$W7/stage2/stage2b_finalists.tsv")" -gt 1 ]; then
    check_gpu
    ( exec 9>"$GPU_LOCK" && flock -s 9 && \
      $TS "$PYR" "$H/scripts/design/n624_glyco_mc2.py" mc2_tmol_relax_score \
        --designs-tsv "$W7/stage2/stage2b_finalists.tsv" \
        --o1-dir "$W7/stage2/af3_a3g3f_out" \
        --o2-dir "$W7/stage2/af3_bare_out" \
        --rel-dir "$W7/stage2/tmol_relaxed" \
        --n-pos 189 \
        --out-tsv "$W7/stage2/tmol_scored.tsv" )
  else
    log "Stage 2B-tmol: 0 finalists passed Stage-2A gates; skipping tmol cleanly."
  fi
  date -u +%FT%TZ > "$W7/.done_stage2b_tmol"
  record_timing "stage2b_tmol" "$t0_u" "$t0_e"
fi

if [ ! -f "$W7/.done_stage2_report" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage2_report" "Aggregating wave7_master.tsv"
  log "Stage 2-report: Aggregating Wave 7 master report -> $W7/wave7_master.tsv"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave7.py" stage2_report \
    --out-dir "$W7"
  date -u +%FT%TZ > "$W7/.done_stage2_report"
  record_timing "stage2_report" "$t0_u" "$t0_e"
fi

date -u +%FT%TZ > "$W7/.done_all"
write_watch_state "done" "wave7_master.tsv complete"
log "Wave 7 complete -> $W7/wave7_master.tsv."
