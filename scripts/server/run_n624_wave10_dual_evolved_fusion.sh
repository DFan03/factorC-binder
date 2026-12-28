#!/usr/bin/env bash
# Wave 10 Dual-Evolved Heterobivalent Fusion Head-to-Head Evaluation Runner
# Stages:
#   1. stage_eval_gpu (Two-phase single live AF3HotRunner: Phase 1 sub-module + 3-seed dual
#      -> explicit teardown -> Phase 2 intact full994_n624 & full994_bare on top 4 + 2 controls)
#   2. Argon audit + stage_report (CPU -> dual_evolved_fusion_report.json)
# Resumable (.done_stage_eval_gpu, .done_report), pd_watch + timings.tsv, ALLOW_COEXIST_MD=1,
# NUMA taskset -c 0-47,96-143, flock -s <DATA_ROOT>/tmp/gpu.lock, TZ=UTC, bash<4.4 safe arrays.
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

RUN="${RUN:-<DATA_ROOT>/pd/runs/2026-11-28_n624_wave10_dual_evolved_fusion}"
H="<DATA_ROOT>/protein-design"
DE_M1A_TSV="${DE_M1A_TSV:-${H}/glyco_binders/results/wave10_de_m1a_full/de_m1a_promoted.tsv}"
M2_LADDER_TSV="${M2_LADDER_TSV:-${H}/glyco_binders/results/wave10_batch1_fusion_v2/f0_ladder/m2_attenuation_ladder.tsv}"
M2_BB2_TSV="${M2_BB2_TSV:-${H}/glyco_binders/results/wave10_m2_v3b_rescue/m2_v3b_summary.tsv}"
F1_OPT_TSV="${F1_OPT_TSV:-${H}/glyco_binders/results/wave10_batch1_fusion_v2/f1_linker/f1_optimal_linkers.tsv}"
F1_DE_TSV="${F1_DE_TSV:-${H}/glyco_binders/results/wave10_batch1_fusion_dry3/f1_linker/junction_de_trace.tsv}"
TOP_3SEED="${TOP_3SEED:-4}"
TOP_FULL994="${TOP_FULL994:-4}"
TS="${TS:-taskset -c 0-47,96-143}"

ALLOW_COEXIST_MD="${ALLOW_COEXIST_MD:-1}"
ALLOW_FOREIGN_MAX_MIB="${ALLOW_FOREIGN_MAX_MIB:-2500}"
ALLOW_FOREIGN_MAX_UTIL="${ALLOW_FOREIGN_MAX_UTIL:-15}"
ALLOW_FOREIGN_MAX_POWER_W="${ALLOW_FOREIGN_MAX_POWER_W:-100}"

EVAL_PY="${H}/scripts/design/n624_wave10_dual_evolved_fusion.py"
ARGON_PY="${H}/agents/argon-reviewer/tools/argon_audit.py"
M="<DATA_ROOT>/miniforge3/envs"
PY_RFD4="${M}/rfd4/bin/python"
PY_AF3="/opt/soft/anaconda3/envs/af3/bin/python"

FULL_BARE_CIF="<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_model.cif"
FULL_BARE_JSON="<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_data.json"
GAL3C_MSA_JSON="<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m1_whole_enzyme/wt_gal3c_c173s_data.json"

JAX_CACHE_DIR="<DATA_ROOT>/tmp/jax_cache_af3"
STATE_DIR="<DATA_ROOT>/tmp/pd_watch"
STATUS_FILE="${STATE_DIR}/n624_wave10_dual_evolved_fusion.status"
GPU_LOCK="<DATA_ROOT>/tmp/gpu.lock"

mkdir -p "$RUN" "$RUN/logs" "$RUN/af3_cache" "$STATE_DIR" "$JAX_CACHE_DIR" <DATA_ROOT>/logs <DATA_ROOT>/tmp
TIMINGS="$RUN/timings.tsv"
if [ ! -f "$TIMINGS" ]; then
  printf "stage\tstart_utc\tend_utc\twall_sec\n" > "$TIMINGS"
fi

log() { echo "[$(date -u +%FT%TZ)] [dual_evolved_fusion] $*"; }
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
  --de-m1a-tsv "$DE_M1A_TSV"
  --m2-ladder-tsv "$M2_LADDER_TSV"
  --m2-bb2-tsv "$M2_BB2_TSV"
  --f1-opt-tsv "$F1_OPT_TSV"
  --f1-de-tsv "$F1_DE_TSV"
  --full-bare-cif "$FULL_BARE_CIF"
  --full-bare-json "$FULL_BARE_JSON"
  --gal3c-msa-json "$GAL3C_MSA_JSON"
  --jax-cache-dir "$JAX_CACHE_DIR"
  --top-3seed "$TOP_3SEED"
  --top-full994 "$TOP_FULL994"
)

# ==============================================================================
# Stage 1 (GPU): Phase 1 Sub-module + 3-seed Dual -> Teardown -> Phase 2 full994
# ==============================================================================
if [ ! -f "$RUN/.done_stage_eval_gpu" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_eval_gpu" "GPU Dual-Evolved Fusion: 10 cands + 3 ctls (Phase 1 -> Phase 2 full994)"
  log "GPU stage_eval_gpu START (top_3seed=${TOP_3SEED}, top_full994=${TOP_FULL994})"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$EVAL_PY" "${COMMON_ARGS[@]+"${COMMON_ARGS[@]}"}" \
      stage_eval_gpu \
      > "$RUN/logs/stage_eval_gpu.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_eval_gpu"
  record_timing "stage_eval_gpu" "$t0_u" "$t0_e"
  log "GPU stage_eval_gpu DONE"
fi

# ==============================================================================
# Stage 2 (CPU): Argon Audit & Final Report Aggregation
# ==============================================================================
if [ ! -f "$RUN/.done_report" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_report" "CPU Final: Argon audit + dual_evolved_fusion_report.json"
  if [ -f "$RUN/dual_evolved_fusion_summary.tsv" ]; then
    run_argon_audit "dual_evolved_fusion_summary" \
      --check-sequences "$RUN/dual_evolved_fusion_summary.tsv" \
      --name-col design_id --forbid-sequon --allow-wt-lectin-pro \
      --check-metrics "$RUN/dual_evolved_fusion_summary.tsv"
  fi
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$EVAL_PY" "${COMMON_ARGS[@]+"${COMMON_ARGS[@]}"}" \
    stage_report > "$RUN/logs/stage_report.log" 2>&1
  date -u +%FT%TZ > "$RUN/.done_report"
  record_timing "stage_report" "$t0_u" "$t0_e"
  write_watch_state "done" "Completed Dual-Evolved Fusion Eval -> $RUN/dual_evolved_fusion_report.json"
  log "ALL STAGES COMPLETE -> $RUN/dual_evolved_fusion_report.json"
fi
