#!/usr/bin/env bash
# Streamlined 3-Stage Wave 6 Runner (N624 + A3G3F, af3_hall Co-Evolution + Post-af3_hall SolubleMPNN).
# Resumable (.done_<stage>), pd_watch instrumentation, polite shared-GPU guard (ALLOW_COEXIST_MD=1), TZ=UTC.
set -euo pipefail
export TZ=UTC
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TMPDIR="<DATA_ROOT>/tmp"
export HF_HOME="<DATA_ROOT>/hf_cache"
export HF_ENDPOINT="https://hf-mirror.com"
export DATA_PATH="<DATA_ROOT>/pd/weights/rfd4_proteina/data_path"
export ALLOW_BIOTITE_CCD=True
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONDONTWRITEBYTECODE=1

RUN="${RUN:-<DATA_ROOT>/pd/runs/2026-11-24_N624_glyco_bench}"
DRY_RUN="${DRY_RUN:-1}"
if [ "$DRY_RUN" = "1" ]; then
  W6="${W6:-$RUN/wave6_a3g3f_af3hall_dryrun}"
  N_RFD4_BBS="${N_RFD4_BBS:-60}"
  MAX_FOLDBACK="${MAX_FOLDBACK:-12}"
  N_SEEDS="${N_SEEDS:-2}"
  HALL_STEPS="${HALL_STEPS:-45}"
  TOP_PER_ARM="${TOP_PER_ARM:-2}"
elif [ "$DRY_RUN" = "0" ]; then
  if [ "${USER_APPROVED:-0}" != "1" ]; then
    echo "[$(date -u +%FT%TZ)] [wave6] ABORT: DRY_RUN=0 requires USER_APPROVED=1 after dry-run review." >&2
    exit 2
  fi
  W6="${W6:-$RUN/wave6_a3g3f_af3hall_full}"
  N_RFD4_BBS="${N_RFD4_BBS:-180}"
  MAX_FOLDBACK="${MAX_FOLDBACK:-24}"
  N_SEEDS="${N_SEEDS:-4}"
  HALL_STEPS="${HALL_STEPS:-80}"
  TOP_PER_ARM="${TOP_PER_ARM:-3}"
else
  echo "[$(date -u +%FT%TZ)] [wave6] ABORT: unsupported DRY_RUN='${DRY_RUN}' (expected 1 or 0)." >&2
  exit 2
fi

RFD4_BS="${RFD4_BS:-6}"
RFD4_SEED="${RFD4_SEED:-961}"
SEED="${SEED:-0}"
FOLDBACK_MODE="${FOLDBACK_MODE:-monomer}"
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
RFD4_DIR="<DATA_ROOT>/pd/tools/rfd4_proteina"
MSA_JSON="${MSA_JSON:-<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3_msa_cache/msa_full/msa_full_data.json}"
GLYCANS_TSV="<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/glycans.tsv"
REGLYCO_CACHE="<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/cache"
JAX_CACHE_DIR="<DATA_ROOT>/tmp/jax_cache_af3"
STATE_DIR="<DATA_ROOT>/tmp/pd_watch"
GPU_LOCK="<DATA_ROOT>/tmp/gpu.lock"

ARM2_A3G3F_CIF="${ARM2_A3G3F_CIF:-$RUN/targets/af3_out/arm2_a3g3f/arm2_a3g3f_model.cif}"

mkdir -p "$W6" "$STATE_DIR" "$JAX_CACHE_DIR" <DATA_ROOT>/logs <DATA_ROOT>/tmp
TIMINGS="$W6/timings.tsv"
if [ ! -f "$TIMINGS" ]; then
  printf "stage\tstart_utc\tend_utc\telapsed_sec\n" > "$TIMINGS"
fi

log() { echo "[$(date -u +%FT%TZ)] [wave6] $*"; }
write_watch_state() {
  local stg="$1" msg="$2"
  local tmp="${STATE_DIR}/n624_wave6.status.$$"
  printf "%s\t%s\t%s\n" "$(date -u +%FT%TZ)" "$stg" "$msg" > "$tmp"
  mv -f "$tmp" "${STATE_DIR}/n624_wave6.status"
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
  if [ -f "$W6/.done_stage0_abort" ]; then
    log "Stage 0 BIOLOGICAL ABORT triggered (.done_stage0_abort); skipping Stage 1 & Stage 2 cleanly."
    write_watch_state "done_stage0_abort" "Biological abort at Stage 0 (<${N_SEEDS} seeds passed)"
    date -u +%FT%TZ > "$W6/.done_all"
    exit 0
  fi
}

# ==============================================================================
# Stage 0: Sushi4+neck Target Prep, HT RFD4 (60 BBs, NO pre-MPNN), Geometry & 1-Pass Fold-Back
# ==============================================================================
if [ ! -f "$W6/.done_stage0_prep" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage0_prep" "t0_audit + Sushi4+neck slice + RFD4 CIF"
  log "Stage 0a: Auditing arm2+A3G3F, slicing Sushi4+neck (86 aa), building RFD4 CIF"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave6.py" stage0_prep \
    --run "$RUN" --out-dir "$W6" --arm2-a3g3f-cif "$ARM2_A3G3F_CIF" \
    --seg-min 65 --seg-max 95
  date -u +%FT%TZ > "$W6/.done_stage0_prep"
  record_timing "stage0_prep" "$t0_u" "$t0_e"
fi

if [ ! -f "$W6/.done_stage0_rfd4" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage0_rfd4" "RFD4 sm_binder_hbond_search (${N_RFD4_BBS} BBs, 65-95 aa)"
  log "Stage 0b: RFD4 HT generation (N=${N_RFD4_BBS}, BS=${RFD4_BS}, Sushi4+neck + A3G3F)"
  mkdir -p "$W6/rfd4"
  bs="$RFD4_BS"
  if [ "$N_RFD4_BBS" -lt "$bs" ]; then
    bs="$N_RFD4_BBS"
  fi
  check_gpu
  ( cd "$RFD4_DIR" && exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$M/rfd4/bin/rfd4-generate" \
      inference_experiment=sm_binder_hbond_search \
      inputs="$W6/inputs/sushi4_neck_a3g3f_rfd4.cif" \
      num_replicates="$N_RFD4_BBS" batch_size="$bs" seed="$RFD4_SEED" \
      run_name_="w6_s4neck_a3g3f" \
      out_dir="$W6/rfd4/out" \
      recycle_strategy=high/midpeak \
      compile_lengths=null > "$W6/rfd4/gen.log" 2>&1 )
  date -u +%FT%TZ > "$W6/.done_stage0_rfd4"
  record_timing "stage0_rfd4" "$t0_u" "$t0_e"
fi

if [ ! -f "$W6/.done_stage0_filter" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage0_filter" "Pure-geometry pocket filter + Kabsch arm2 clash"
  log "Stage 0c: Pure-geometry pocket filter + Kabsch arm2 clash check"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave6.py" stage0_filter \
    --run "$RUN" --out-dir "$W6" --arm2-a3g3f-cif "$ARM2_A3G3F_CIF" \
    --max-foldback "$MAX_FOLDBACK" --min-seeds "$N_SEEDS"
  date -u +%FT%TZ > "$W6/.done_stage0_filter"
  record_timing "stage0_filter" "$t0_u" "$t0_e"
fi
handle_stage0_abort_if_triggered

if [ ! -f "$W6/.done_stage0_foldback" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage0_foldback" "1-pass AF3 fold-back [mode=${FOLDBACK_MODE}] (384 bucket, <=${MAX_FOLDBACK})"
  log "Stage 0d: 1-pass AF3 fold-back check [mode=${FOLDBACK_MODE}] (Sushi4+neck + A3G3F, 384 bucket)"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$H/scripts/design/n624_glyco_wave6.py" stage0_foldback \
      --run "$RUN" --out-dir "$W6" --arm2-a3g3f-cif "$ARM2_A3G3F_CIF" \
      --msa-json "$MSA_JSON" --min-seeds "$N_SEEDS" --n-seeds "$N_SEEDS" \
      --foldback-mode "$FOLDBACK_MODE" \
      --tmp-root "<DATA_ROOT>/tmp" --jax-cache-dir "$JAX_CACHE_DIR" )
  date -u +%FT%TZ > "$W6/.done_stage0_foldback"
  record_timing "stage0_foldback" "$t0_u" "$t0_e"
fi
handle_stage0_abort_if_triggered

# ==============================================================================
# Stage 1: af3_hall 3-Arm Co-Evolution (Single Shared AF3HotRunner, 2 x 45 steps/arm)
# ==============================================================================
if [ ! -f "$W6/.done_stage1_af3hall" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage1_af3hall" "3-arm af3_hall (1A_ctrl, 1B_carb, 1C_lmpnn x ${HALL_STEPS} steps)"
  log "Stage 1: Shared-HotRunner 3-arm af3_hall co-evolution (steps=${HALL_STEPS}, seeds=${N_SEEDS})"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$H/scripts/design/n624_glyco_wave6.py" stage1_evolve \
      --run "$RUN" --out-dir "$W6" --arm2-a3g3f-cif "$ARM2_A3G3F_CIF" \
      --msa-json "$MSA_JSON" --steps "$HALL_STEPS" --top-per-arm "$TOP_PER_ARM" \
      --seed "$SEED" --tmp-root "<DATA_ROOT>/tmp" --jax-cache-dir "$JAX_CACHE_DIR" )
  date -u +%FT%TZ > "$W6/.done_stage1_af3hall"
  record_timing "stage1_af3hall" "$t0_u" "$t0_e"
fi

# ==============================================================================
# Stage 2: Post-af3_hall Non-Interface SolubleMPNN + Full 215-aa arm2 Re-Prediction
# ==============================================================================
if [ ! -f "$W6/.done_stage2_prep" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage2_prep" "Freeze <=6A pocket + SolubleMPNN exterior + prep arm2 AF3"
  log "Stage 2a: Post-af3_hall non-interface SolubleMPNN + full 215-aa arm2 AF3 prep"
  check_gpu
  OMP_NUM_THREADS=2 $TS "$PYR" "$H/scripts/design/n624_glyco_wave6.py" stage2_prep \
    --run "$RUN" --out-dir "$W6" --msa-json "$MSA_JSON" --interface-dist 6.0
  date -u +%FT%TZ > "$W6/.done_stage2_prep"
  record_timing "stage2_prep" "$t0_u" "$t0_e"
fi

if [ ! -f "$W6/.done_stage2_af3" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage2_af3" "Full arm2 AF3 (A3G3F, bare, A1G0F, N523 decoy)"
  log "Stage 2b: Running full 215-aa arm2 AF3 re-prediction (A3G3F, bare, A1G0F, N523)"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$H/scripts/design/n624_glyco_wave6.py" stage2_af3 \
      --out-dir "$W6" --jax-cache-dir "$JAX_CACHE_DIR" )
  date -u +%FT%TZ > "$W6/.done_stage2_af3"
  record_timing "stage2_af3" "$t0_u" "$t0_e"
fi

if [ ! -f "$W6/.done_stage2_reglyco" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage2_reglyco" "CPU-only ReGlyco (6 cached glycans)"
  log "Stage 2c (CPU-ONLY): Offline ReGlyco across 6 cached glycans"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave6.py" stage2_prep_reglyco \
    --out-dir "$W6"
  mkdir -p "$W6/stage2/reglyco_out/work"
  CARGS=()
  for p in "$W6/stage2/reglyco_pdbs/"*.pdb; do
    [ -f "$p" ] || continue
    CARGS+=(--complex "$(basename "$p" .pdb)=$p")
  done
  if [ "${#CARGS[@]}" -gt 0 ]; then
    CUDA_VISIBLE_DEVICES="" $TS "$PYT" "$H/scripts/design/reglyco_score.py" \
      "${CARGS[@]}" --glycans "$GLYCANS_TSV" --auto-uniprot-624 --site A:624 \
      --frames 100 --seeds 1 --cache "$REGLYCO_CACHE" \
      --workdir "$W6/stage2/reglyco_out/work" --out "$W6/stage2/reglyco_out/scores.tsv" --jobs 6
  fi
  date -u +%FT%TZ > "$W6/.done_stage2_reglyco"
  record_timing "stage2_reglyco" "$t0_u" "$t0_e"
fi

if [ ! -f "$W6/.done_stage2_tmol" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage2_tmol" "GPU tmol 0.2.0 relax + Python SC (n_pos=189)"
  log "Stage 2d: GPU tmol 0.2.0 relax + Python SC (--n-pos 189)"
  if [ -s "$W6/stage2/stage2_designs.tsv" ] && [ "$(wc -l < "$W6/stage2/stage2_designs.tsv")" -gt 1 ]; then
    check_gpu
    ( exec 9>"$GPU_LOCK" && flock -s 9 && \
      $TS "$PYR" "$H/scripts/design/n624_glyco_mc2.py" mc2_tmol_relax_score \
        --designs-tsv "$W6/stage2/stage2_designs.tsv" \
        --o1-dir "$W6/stage2/af3_a3g3f_out" \
        --o2-dir "$W6/stage2/af3_bare_out" \
        --rel-dir "$W6/stage2/tmol_relaxed" \
        --n-pos 189 \
        --out-tsv "$W6/stage2/tmol_scored.tsv" )
  fi
  date -u +%FT%TZ > "$W6/.done_stage2_tmol"
  record_timing "stage2_tmol" "$t0_u" "$t0_e"
fi

if [ ! -f "$W6/.done_stage2_report" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage2_report" "Aggregating wave6_dryrun_master.tsv"
  log "Stage 2e: Aggregating Wave 6 master report -> $W6/wave6_dryrun_master.tsv"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave6.py" stage2_report \
    --out-dir "$W6"
  date -u +%FT%TZ > "$W6/.done_stage2_report"
  record_timing "stage2_report" "$t0_u" "$t0_e"
fi

date -u +%FT%TZ > "$W6/.done_all"
write_watch_state "done" "wave6_dryrun_master.tsv complete"
if [ "$DRY_RUN" = "1" ]; then
  log "DRY_RUN=1 Wave 6 complete -> $W6/wave6_dryrun_master.tsv (NEEDS_APPROVAL before DRY_RUN=0)."
else
  log "Wave 6 full run complete -> $W6/wave6_dryrun_master.tsv."
fi
