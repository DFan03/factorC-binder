#!/usr/bin/env bash
# Wave 8 Runner: 3-State (`arm2+A3G3F`, `arm2+bare`, `N523+A3G3F`) AF3-Hallucination from Wave 7 Leads.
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
W8="${W8:-$RUN/wave8_arm2_a3g3f_3state}"
STEPS="${STEPS:-${STEP_N:-90}}"
MAX_PER_TRAJ="${MAX_PER_TRAJ:-3}"
MIN_HAMMING="${MIN_HAMMING:-4}"
MAX_FINALISTS="${MAX_FINALISTS:-6}"
MAX_CHAI1="${MAX_CHAI1:-4}"
SKIP_CHAI1="${SKIP_CHAI1:-0}"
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
PY_CHAI1="${PY_CHAI1:-${M}/chai1/bin/python}"
PY_AF3="${PY_AF3:-/opt/soft/anaconda3/envs/af3/bin/python}"
WAVE7_MASTER="${WAVE7_MASTER:-$H/glyco_binders/results/wave7_arm2_a3g3f_hall/wave7_master.tsv}"
MSA_JSON="${MSA_JSON:-<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3_msa_cache/msa_full/msa_full_data.json}"
FULL_BARE_CIF="${FULL_BARE_CIF:-<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_model.cif}"
GLYCANS_TSV="<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/glycans.tsv"
REGLYCO_CACHE="<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/cache"
CHAI_DOWNLOADS_DIR="${CHAI_DOWNLOADS_DIR:-<DATA_ROOT>/pd/weights/chai1}"
export CHAI_DOWNLOADS_DIR
JAX_CACHE_DIR="<DATA_ROOT>/tmp/jax_cache_af3"
STATE_DIR="<DATA_ROOT>/tmp/pd_watch"
GPU_LOCK="<DATA_ROOT>/tmp/gpu.lock"

mkdir -p "$W8" "$STATE_DIR" "$JAX_CACHE_DIR" <DATA_ROOT>/logs <DATA_ROOT>/tmp
TIMINGS="$W8/timings.tsv"
if [ ! -f "$TIMINGS" ]; then
  printf "stage\tstart_utc\tend_utc\telapsed_sec\n" > "$TIMINGS"
fi

log() { echo "[$(date -u +%FT%TZ)] [wave8] $*"; }
write_watch_state() {
  local stg="$1" msg="$2"
  local tmp="${STATE_DIR}/n624_wave8.status.$$"
  printf "%s\t%s\t%s\n" "$(date -u +%FT%TZ)" "$stg" "$msg" > "$tmp"
  mv -f "$tmp" "${STATE_DIR}/n624_wave8.status"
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

# ==============================================================================
# Stage 1: 3-State AF3-Hallucination (`arm2+A3G3F`, `arm2+bare`, `N523+A3G3F`)
# ==============================================================================
if [ ! -f "$W8/.done_stage1_af3hall" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage1_af3hall" "4 Wave-7 leads x ${STEPS} steps 3-state af3_hall (N523 decoy)"
  log "Stage 1: Shared-HotRunner 3-state af3_hall (4 leads x ${STEPS} steps)"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$H/scripts/design/n624_glyco_wave8.py" stage1_3state_af3hall \
      --run "$RUN" --out-dir "$W8" --wave7-master "$WAVE7_MASTER" \
      --msa-json "$MSA_JSON" --steps "$STEPS" \
      --max-per-traj "$MAX_PER_TRAJ" --min-hamming "$MIN_HAMMING" \
      --seed "$SEED" --tmp-root "<DATA_ROOT>/tmp" --jax-cache-dir "$JAX_CACHE_DIR" )
  date -u +%FT%TZ > "$W8/.done_stage1_af3hall"
  record_timing "stage1_af3hall" "$t0_u" "$t0_e"
fi

# ==============================================================================
# Stage 2A: Direct Variants -> `arm2+A3G3F`, `arm2+bare`, `N523+A3G3F` + ReGlyco
# ==============================================================================
if [ ! -f "$W8/.done_stage2a_prep" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage2a_prep" "Prepping direct checkpoints + Stage-2A AF3 JSONs"
  log "Stage 2A-prep: Preparing <=12 direct checkpoints (arm2 A3G3F, bare, N523+A3G3F)"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave8.py" stage2a_prep \
    --run "$RUN" --out-dir "$W8" --msa-json "$MSA_JSON"
  date -u +%FT%TZ > "$W8/.done_stage2a_prep"
  record_timing "stage2a_prep" "$t0_u" "$t0_e"
fi

if [ ! -f "$W8/.done_stage2a_af3" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage2a_af3" "Stage-2A AF3 (arm2 A3G3F, bare, N523+A3G3F)"
  log "Stage 2A-AF3: Shared-HotRunner arm2 (A3G3F, bare) + N523+A3G3F"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$H/scripts/design/n624_glyco_wave8.py" stage2a_af3 \
      --out-dir "$W8" --jax-cache-dir "$JAX_CACHE_DIR" )
  date -u +%FT%TZ > "$W8/.done_stage2a_af3"
  record_timing "stage2a_af3" "$t0_u" "$t0_e"
fi

if [ ! -f "$W8/.done_stage2a_reglyco" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage2a_reglyco" "CPU-only ReGlyco (6 cached glycans)"
  log "Stage 2A-ReGlyco (CPU-ONLY): Offline ReGlyco across 6 cached glycans"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave8.py" stage2a_prep_reglyco \
    --out-dir "$W8"
  mkdir -p "$W8/stage2/reglyco_out/work"
  CARGS=()
  for p in "$W8/stage2/reglyco_pdbs/"*.pdb; do
    [ -f "$p" ] || continue
    CARGS+=(--complex "$(basename "$p" .pdb)=$p")
  done
  if [ "${#CARGS[@]}" -gt 0 ]; then
    CUDA_VISIBLE_DEVICES="" $TS "$PYT" "$H/scripts/design/reglyco_score.py" \
      "${CARGS[@]}" --glycans "$GLYCANS_TSV" --auto-uniprot-624 --site A:624 \
      --frames 100 --seeds 1 --cache "$REGLYCO_CACHE" \
      --workdir "$W8/stage2/reglyco_out/work" --out "$W8/stage2/reglyco_out/scores.tsv" --jobs 6
  fi
  date -u +%FT%TZ > "$W8/.done_stage2a_reglyco"
  record_timing "stage2a_reglyco" "$t0_u" "$t0_e"
fi

# ==============================================================================
# Stage 2B: Top <= 6 Finalists (3-seed s2/s3, A1G0F, A3G0F, N767, mono, His6, tmol, Chai-1)
# ==============================================================================
if [ ! -f "$W8/.done_stage2a_select" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage2a_select" "Score Stage-2A + select Top <=${MAX_FINALISTS} finalists + prep 2B"
  log "Stage 2A-select: Scoring Stage-2A + selecting Top <=${MAX_FINALISTS} Stage-2B finalists"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave8.py" stage2a_select_and_prep_2b \
    --run "$RUN" --out-dir "$W8" --msa-json "$MSA_JSON" --max-finalists "$MAX_FINALISTS"
  date -u +%FT%TZ > "$W8/.done_stage2a_select"
  record_timing "stage2a_select" "$t0_u" "$t0_e"
fi

if [ ! -f "$W8/.done_stage2b_af3" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage2b_af3" "Stage-2B AF3 (3-seed s2/s3, A1G0F, A3G0F, N767, mono, His6)"
  log "Stage 2B-AF3: 3-seed replicates, breadth, N767+A3G3F, monomer, and His6"
  if [ -s "$W8/stage2/stage2b_finalists.tsv" ] && [ "$(wc -l < "$W8/stage2/stage2b_finalists.tsv")" -gt 1 ]; then
    check_gpu
    ( exec 9>"$GPU_LOCK" && flock -s 9 && \
      $TS "$PY_AF3" "$H/scripts/design/n624_glyco_wave8.py" stage2b_af3 \
        --out-dir "$W8" --jax-cache-dir "$JAX_CACHE_DIR" )
  else
    log "Stage 2B-AF3: 0 finalists passed Stage-2A; skipping Stage-2B AF3 cleanly."
  fi
  date -u +%FT%TZ > "$W8/.done_stage2b_af3"
  record_timing "stage2b_af3" "$t0_u" "$t0_e"
fi

if [ ! -f "$W8/.done_stage2b_tmol" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage2b_tmol" "GPU tmol 0.2.0 relax + Python SC (n_pos=189)"
  log "Stage 2B-tmol: GPU tmol 0.2.0 relax + Python SC on finalists (--n-pos 189)"
  if [ -s "$W8/stage2/stage2b_finalists.tsv" ] && [ "$(wc -l < "$W8/stage2/stage2b_finalists.tsv")" -gt 1 ]; then
    check_gpu
    ( exec 9>"$GPU_LOCK" && flock -s 9 && \
      $TS "$PYR" "$H/scripts/design/n624_glyco_mc2.py" mc2_tmol_relax_score \
        --designs-tsv "$W8/stage2/stage2b_finalists.tsv" \
        --o1-dir "$W8/stage2/af3_a3g3f_out" \
        --o2-dir "$W8/stage2/af3_bare_out" \
        --rel-dir "$W8/stage2/tmol_relaxed" \
        --n-pos 189 \
        --out-tsv "$W8/stage2/tmol_scored.tsv" )
  else
    log "Stage 2B-tmol: 0 finalists passed Stage-2A; skipping tmol cleanly."
  fi
  date -u +%FT%TZ > "$W8/.done_stage2b_tmol"
  record_timing "stage2b_tmol" "$t0_u" "$t0_e"
fi

if [ ! -f "$W8/.done_stage2b_chai1" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  if [ "$SKIP_CHAI1" = "1" ]; then
    log "Stage 2B-Chai1: SKIP_CHAI1=1; skipping Chai-1 orthogonality check."
  elif [ -s "$W8/stage2/stage2b_finalists.tsv" ] && [ "$(wc -l < "$W8/stage2/stage2b_finalists.tsv")" -gt 1 ]; then
    write_watch_state "stage2b_chai1" "Orthogonal Chai-1 (Top <=${MAX_CHAI1} finalists)"
    log "Stage 2B-Chai1: Orthogonal Chai-1 on Top <=${MAX_CHAI1} finalists (arm2+A3G3F vs bare)"
    check_gpu
    ( exec 9>"$GPU_LOCK" && flock -s 9 && \
      $TS "$PY_CHAI1" "$H/scripts/design/n624_glyco_wave8.py" stage2b_chai1 \
        --run "$RUN" --out-dir "$W8" --max-chai1 "$MAX_CHAI1" )
  else
    log "Stage 2B-Chai1: 0 finalists passed Stage-2A; skipping Chai-1 cleanly."
  fi
  date -u +%FT%TZ > "$W8/.done_stage2b_chai1"
  record_timing "stage2b_chai1" "$t0_u" "$t0_e"
fi

if [ ! -f "$W8/.done_stage2_report" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage2_report" "Aggregating wave8_master.tsv"
  log "Stage 2-report: Aggregating Wave 8 master report -> $W8/wave8_master.tsv"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave8.py" stage2_report \
    --run "$RUN" --out-dir "$W8" --full-bare-cif "$FULL_BARE_CIF"
  date -u +%FT%TZ > "$W8/.done_stage2_report"
  record_timing "stage2_report" "$t0_u" "$t0_e"
fi

date -u +%FT%TZ > "$W8/.done_all"
write_watch_state "done" "wave8_master.tsv complete"
log "Wave 8 complete -> $W8/wave8_master.tsv."
