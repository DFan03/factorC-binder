#!/usr/bin/env bash
# Wave 9 Runner: Rational Single-Site N523 Counter-Design + Combinatorial Synergy + 3-Seed Confirmation.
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
W9="${W9:-$RUN/wave9_rational_n523_counter}"
MAX_BARE_NONCONTROL="${MAX_BARE_NONCONTROL:-28}"
MAX_FINALISTS="${MAX_FINALISTS:-8}"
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
WAVE7_MASTER="${WAVE7_MASTER:-$H/glyco_binders/results/wave7_arm2_a3g3f_hall/wave7_master.tsv}"
MSA_JSON="${MSA_JSON:-<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3_msa_cache/msa_full/msa_full_data.json}"
FULL_BARE_CIF="${FULL_BARE_CIF:-<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_model.cif}"
GLYCANS_TSV="<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/glycans.tsv"
REGLYCO_CACHE="<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/cache"
JAX_CACHE_DIR="<DATA_ROOT>/tmp/jax_cache_af3"
STATE_DIR="<DATA_ROOT>/tmp/pd_watch"
GPU_LOCK="<DATA_ROOT>/tmp/gpu.lock"

mkdir -p "$W9" "$STATE_DIR" "$JAX_CACHE_DIR" <DATA_ROOT>/logs <DATA_ROOT>/tmp
TIMINGS="$W9/timings.tsv"
if [ ! -f "$TIMINGS" ]; then
  printf "stage\tstart_utc\tend_utc\telapsed_sec\n" > "$TIMINGS"
fi

log() { echo "[$(date -u +%FT%TZ)] [wave9] $*"; }
write_watch_state() {
  local stg="$1" msg="$2"
  local tmp="${STATE_DIR}/n624_wave9.status.$$"
  printf "%s\t%s\t%s\n" "$(date -u +%FT%TZ)" "$stg" "$msg" > "$tmp"
  mv -f "$tmp" "${STATE_DIR}/n624_wave9.status"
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
# Stage 1: Single-Site Rational Scan (2-phase: A3G3F+N523 -> shortlist bare)
# ==============================================================================
if [ ! -f "$W9/.done_stage1_single_scan" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage1_single_scan" "H1_7A+H1_7B single-site scan (A3G3F+N523 -> shortlist bare)"
  log "Stage 1: Shared-HotRunner 2-phase single-site scan (max_bare_noncontrol=${MAX_BARE_NONCONTROL})"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$H/scripts/design/n624_glyco_wave9.py" stage1_single_scan \
      --run "$RUN" --out-dir "$W9" --wave7-master "$WAVE7_MASTER" \
      --msa-json "$MSA_JSON" --max-bare-noncontrol "$MAX_BARE_NONCONTROL" \
      --seed "$SEED" --jax-cache-dir "$JAX_CACHE_DIR" )
  date -u +%FT%TZ > "$W9/.done_stage1_single_scan"
  record_timing "stage1_single_scan" "$t0_u" "$t0_e"
fi

# ==============================================================================
# Stage 2: Combinatorial Synergy Scan (<=24 doubles & triples, bare<=0.22 guard)
# ==============================================================================
if [ ! -f "$W9/.done_stage2_combo_scan" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage2_combo_scan" "Combinatorial double/triple synergy scan (A3G3F, N523, bare)"
  log "Stage 2: Shared-HotRunner combinatorial double/triple scan"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$H/scripts/design/n624_glyco_wave9.py" stage2_combo_scan \
      --run "$RUN" --out-dir "$W9" --msa-json "$MSA_JSON" \
      --seed "$SEED" --jax-cache-dir "$JAX_CACHE_DIR" )
  date -u +%FT%TZ > "$W9/.done_stage2_combo_scan"
  record_timing "stage2_combo_scan" "$t0_u" "$t0_e"
fi

# ==============================================================================
# Stage 3: Top <= 8 Finalists (3-seed A3G3F/bare/N523, breadth, N767, mono, His6, ReGlyco, tmol)
# ==============================================================================
if [ ! -f "$W9/.done_stage3_finalists_prep" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage3_finalists_prep" "Selecting Top <=${MAX_FINALISTS} finalists + staging s1 + prep s2/s3/breadth"
  log "Stage 3-prep: Selecting Top <=${MAX_FINALISTS} finalists + prepping 3-seed & breadth AF3 JSONs"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave9.py" stage3_finalists_prep \
    --run "$RUN" --out-dir "$W9" --msa-json "$MSA_JSON" --max-finalists "$MAX_FINALISTS"
  date -u +%FT%TZ > "$W9/.done_stage3_finalists_prep"
  record_timing "stage3_finalists_prep" "$t0_u" "$t0_e"
fi

if [ ! -f "$W9/.done_stage3_af3" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage3_af3" "Stage-3 AF3 (3-seed A3G3F/bare/N523, A1G0F, A3G0F, A4G2F, N767, mono, His6)"
  log "Stage 3-AF3: Shared-HotRunner 3-seed confirmation + breadth + N767 + monomer + His6"
  if [ -s "$W9/stage3/stage3_finalists.tsv" ] && [ "$(wc -l < "$W9/stage3/stage3_finalists.tsv")" -gt 1 ]; then
    check_gpu
    ( exec 9>"$GPU_LOCK" && flock -s 9 && \
      $TS "$PY_AF3" "$H/scripts/design/n624_glyco_wave9.py" stage3_af3 \
        --out-dir "$W9" --jax-cache-dir "$JAX_CACHE_DIR" )
  else
    log "Stage 3-AF3: 0 finalists selected; skipping Stage-3 AF3 cleanly."
  fi
  date -u +%FT%TZ > "$W9/.done_stage3_af3"
  record_timing "stage3_af3" "$t0_u" "$t0_e"
fi

if [ ! -f "$W9/.done_stage3_reglyco" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage3_reglyco" "CPU-only ReGlyco (6 cached glycans)"
  log "Stage 3-ReGlyco (CPU-ONLY): Offline ReGlyco across 6 cached glycans"
  if [ -s "$W9/stage3/stage3_finalists.tsv" ] && [ "$(wc -l < "$W9/stage3/stage3_finalists.tsv")" -gt 1 ]; then
    CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave9.py" stage3_prep_reglyco \
      --out-dir "$W9"
    mkdir -p "$W9/stage3/reglyco_out/work"
    CARGS=()
    for p in "$W9/stage3/reglyco_pdbs/"*.pdb; do
      [ -f "$p" ] || continue
      CARGS+=(--complex "$(basename "$p" .pdb)=$p")
    done
    if [ "${#CARGS[@]}" -gt 0 ]; then
      CUDA_VISIBLE_DEVICES="" $TS "$PYT" "$H/scripts/design/reglyco_score.py" \
        "${CARGS[@]}" --glycans "$GLYCANS_TSV" --auto-uniprot-624 --site A:624 \
        --frames 100 --seeds 1 --cache "$REGLYCO_CACHE" \
        --workdir "$W9/stage3/reglyco_out/work" --out "$W9/stage3/reglyco_out/scores.tsv" --jobs 6
    fi
  else
    log "Stage 3-ReGlyco: 0 finalists selected; skipping ReGlyco cleanly."
  fi
  date -u +%FT%TZ > "$W9/.done_stage3_reglyco"
  record_timing "stage3_reglyco" "$t0_u" "$t0_e"
fi

if [ ! -f "$W9/.done_stage3_tmol" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage3_tmol" "Pucker-aware GPU tmol 0.2.0 relax + Python SC (n_pos=189)"
  log "Stage 3-tmol: Pucker-aware seed selection + GPU tmol 0.2.0 relax + Python SC (--n-pos 189)"
  if [ -s "$W9/stage3/stage3_finalists.tsv" ] && [ "$(wc -l < "$W9/stage3/stage3_finalists.tsv")" -gt 1 ]; then
    CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave9.py" stage3_prep_tmol \
      --out-dir "$W9"
    check_gpu
    ( exec 9>"$GPU_LOCK" && flock -s 9 && \
      $TS "$PYR" "$H/scripts/design/n624_glyco_mc2.py" mc2_tmol_relax_score \
        --designs-tsv "$W9/stage3/stage3_finalists.tsv" \
        --o1-dir "$W9/stage3/tmol_in_a3g3f" \
        --o2-dir "$W9/stage3/tmol_in_bare" \
        --rel-dir "$W9/stage3/tmol_relaxed" \
        --n-pos 189 \
        --out-tsv "$W9/stage3/tmol_scored.tsv" )
  else
    log "Stage 3-tmol: 0 finalists selected; skipping tmol cleanly."
  fi
  date -u +%FT%TZ > "$W9/.done_stage3_tmol"
  record_timing "stage3_tmol" "$t0_u" "$t0_e"
fi

if [ ! -f "$W9/.done_stage3_report" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage3_report" "Aggregating wave9_master.tsv"
  log "Stage 3-report: Aggregating Wave 9 master report -> $W9/wave9_master.tsv"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave9.py" stage3_report \
    --run "$RUN" --out-dir "$W9" --full-bare-cif "$FULL_BARE_CIF"
  date -u +%FT%TZ > "$W9/.done_stage3_report"
  record_timing "stage3_report" "$t0_u" "$t0_e"
fi

date -u +%FT%TZ > "$W9/.done_all"
write_watch_state "done" "wave9_master.tsv complete"
log "Wave 9 complete -> $W9/wave9_master.tsv."
