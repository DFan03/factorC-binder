#!/usr/bin/env bash
# Wave 10 Final Multi-Backbone Intact full994 + full994_dual + His6 Confirmation Panel Runner
# Stages:
#   0. dry_check (CPU preflight)
#   1. stage_f0_052 (052 attenuation ladder: prep -> ThermoMPNN-D + StaB-ddG + tmol -> select & AF3 pose gate)
#   2. Argon audit on f0_052/m2_052_attenuation_ladder.tsv (strict 0/0/0)
#   3. stage_full994_gpu (single live AF3HotRunner discipline: B1 256,512 -> B2 1280,1536 -> B3 256)
#   4. Argon linked_fusion audit + stage_report (CPU -> final_full994_panel_report.json)
# Resumable (.done_*), pd_watch + timings.tsv, ALLOW_COEXIST_MD=1, NUMA taskset -c 0-47,96-143,
# flock -s <DATA_ROOT>/tmp/gpu.lock, TZ=UTC, TMPDIR=<DATA_ROOT>/tmp, bash<4.4 safe arrays.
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

RUN="${RUN:-<DATA_ROOT>/pd/runs/2026-11-28_n624_wave10_final_full994_panel}"
H="<DATA_ROOT>/protein-design"
DE_M1A_TSV="${DE_M1A_TSV:-${H}/glyco_binders/results/wave10_de_m1a_full/de_m1a_promoted.tsv}"
M2_BB2_TSV="${M2_BB2_TSV:-${H}/glyco_binders/results/wave10_m2_v3b_rescue/m2_v3b_summary.tsv}"
M2_099_LADDER_TSV="${M2_099_LADDER_TSV:-${H}/glyco_binders/results/wave10_batch1_fusion_v2/f0_ladder/m2_attenuation_ladder.tsv}"
F1_OPT_TSV="${F1_OPT_TSV:-${H}/glyco_binders/results/wave10_batch1_fusion_v2/f1_linker/f1_optimal_linkers.tsv}"
F1_DE_TSV="${F1_DE_TSV:-${H}/glyco_binders/results/wave10_batch1_fusion_dry3/f1_linker/junction_de_trace.tsv}"
PROBE_TSV="${PROBE_TSV:-${H}/glyco_binders/results/wave10_fusion_full994_probe/fusion_full994_probe_summary.tsv}"
DUAL_EVOLVED_TSV="${DUAL_EVOLVED_TSV:-${H}/glyco_binders/results/wave10_dual_evolved_fusion/dual_evolved_fusion_summary.tsv}"
TOP_TIER2="${TOP_TIER2:-4}"
TOP_HIS6="${TOP_HIS6:-2}"
TS="${TS:-taskset -c 0-47,96-143}"

ALLOW_COEXIST_MD="${ALLOW_COEXIST_MD:-1}"
ALLOW_FOREIGN_MAX_MIB="${ALLOW_FOREIGN_MAX_MIB:-2500}"
ALLOW_FOREIGN_MAX_UTIL="${ALLOW_FOREIGN_MAX_UTIL:-15}"
ALLOW_FOREIGN_MAX_POWER_W="${ALLOW_FOREIGN_MAX_POWER_W:-100}"

PANEL_PY="${H}/scripts/design/n624_wave10_final_full994_panel.py"
ARGON_PY="${H}/agents/argon-reviewer/tools/argon_audit.py"
M="<DATA_ROOT>/miniforge3/envs"
PY_RFD4="${M}/rfd4/bin/python"
PY_TM="${M}/thermompnn/bin/python"
TM_DIR="<DATA_ROOT>/pd/tools/ThermoMPNN-D"
PY_STAB="${M}/stabddg/bin/python"
STAB_DIR="<DATA_ROOT>/pd/tools/StaB-ddG"
PY_AF3="/opt/soft/anaconda3/envs/af3/bin/python"

ARM2_CIF="<DATA_ROOT>/pd/runs/2026-11-24_N624_glyco_bench/targets/af3_out/arm2_a3g3f/arm2_a3g3f_model.cif"
FULL_BARE_CIF="<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_model.cif"
FULL_BARE_JSON="<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_data.json"
GAL3C_MSA_JSON="<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m1_whole_enzyme/wt_gal3c_c173s_data.json"

JAX_CACHE_DIR="<DATA_ROOT>/tmp/jax_cache_af3"
STATE_DIR="<DATA_ROOT>/tmp/pd_watch"
STATUS_FILE="${STATE_DIR}/n624_wave10_final_full994_panel.status"
GPU_LOCK="<DATA_ROOT>/tmp/gpu.lock"

mkdir -p "$RUN" "$RUN/f0_052" "$RUN/af3_cache" "$RUN/logs" "$STATE_DIR" "$JAX_CACHE_DIR" <DATA_ROOT>/logs <DATA_ROOT>/tmp
TIMINGS="$RUN/timings.tsv"
if [ ! -f "$TIMINGS" ]; then
  printf "stage\tstart_utc\tend_utc\twall_sec\n" > "$TIMINGS"
fi

log() { echo "[$(date -u +%FT%TZ)] [final_full994_panel] $*"; }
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

emit_report_and_halt() {
  local stg="$1"
  write_watch_state "breaker_stopped" "Circuit breaker halted at ${stg}; emitting stage_report"
  log "Circuit breaker halted at ${stg} (exit 2); emitting stage_report before stopping."
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$PANEL_PY" "${COMMON_ARGS[@]+"${COMMON_ARGS[@]}"}" \
    stage_report > "$RUN/logs/stage_report.log" 2>&1 || true
  exit 2
}

COMMON_ARGS=(
  --run "$RUN"
  --de-m1a-tsv "$DE_M1A_TSV"
  --m2-bb2-tsv "$M2_BB2_TSV"
  --m2-099-ladder-tsv "$M2_099_LADDER_TSV"
  --f1-opt-tsv "$F1_OPT_TSV"
  --f1-de-tsv "$F1_DE_TSV"
  --probe-tsv "$PROBE_TSV"
  --dual-evolved-tsv "$DUAL_EVOLVED_TSV"
  --arm2-a3g3f-cif "$ARM2_CIF"
  --full-bare-cif "$FULL_BARE_CIF"
  --full-bare-json "$FULL_BARE_JSON"
  --gal3c-msa-json "$GAL3C_MSA_JSON"
  --jax-cache-dir "$JAX_CACHE_DIR"
  --top-tier2 "$TOP_TIER2"
  --top-his6 "$TOP_HIS6"
)

# ==============================================================================
# Stage 0 (CPU): Preflight dry_check
# ==============================================================================
if [ ! -f "$RUN/.done_dry_check" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "dry_check" "CPU Preflight: 052 anchor, 14-construct panel, hygiene & <=1536 budgets"
  log "Preflight dry_check START"
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$PANEL_PY" "${COMMON_ARGS[@]+"${COMMON_ARGS[@]}"}" \
    dry_check > "$RUN/logs/dry_check.log" 2>&1
  date -u +%FT%TZ > "$RUN/.done_dry_check"
  record_timing "dry_check" "$t0_u" "$t0_e"
  log "Preflight dry_check DONE"
fi

# ==============================================================================
# Stage A (CPU+GPU): 052 Calibrated M2 Attenuation Ladder (f0_052)
# ==============================================================================
if [ ! -f "$RUN/.done_stage_f0_052_prep" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_f0_052_prep" "CPU A1: 052 rim/core enumeration + pan-interface R5_ctl"
  log "Stage A1 stage_f0_052_prep START"
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$PANEL_PY" "${COMMON_ARGS[@]+"${COMMON_ARGS[@]}"}" \
    stage_f0_052_prep > "$RUN/logs/stage_f0_052_prep.log" 2>&1
  date -u +%FT%TZ > "$RUN/.done_stage_f0_052_prep"
  record_timing "stage_f0_052_prep" "$t0_u" "$t0_e"
  log "Stage A1 stage_f0_052_prep DONE"
fi

if [ ! -f "$RUN/.done_stage_f0_052_scores" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_f0_052_scores" "GPU A2: 052 ThermoMPNN-D + StaB-ddG + tmol 0.2.0"
  log "Stage A2 stage_f0_052_scores START"
  check_gpu
  for ld_dir in "$RUN/f0_052/"*/; do
    [ -d "$ld_dir" ] || continue
    wt_id="$(basename "$ld_dir")"
    [ -f "$ld_dir/${wt_id}_binder.pdb" ] || continue
    if [ ! -f "$ld_dir/${wt_id}_thermompnn.csv" ]; then
      ( cd "$TM_DIR" && exec 9>"$GPU_LOCK" && flock -s 9 && \
        $TS "$PY_TM" v2_ssm.py --mode single --pdb "$ld_dir/${wt_id}_binder.pdb" \
          --chains A --threshold 100 --batch_size 256 \
          --out "$ld_dir/${wt_id}_thermompnn" >> "$RUN/logs/f0_052_thermompnn.log" 2>&1 )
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
          --mc_samples 20 --trials 5 --noise_level 0.1 --seed 0 >> "$RUN/logs/f0_052_stabddg.log" 2>&1 )
    fi
  done
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_RFD4" "$PANEL_PY" "${COMMON_ARGS[@]+"${COMMON_ARGS[@]}"}" \
      stage_f0_052_tmol > "$RUN/logs/f0_052_tmol.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_f0_052_scores"
  record_timing "stage_f0_052_scores" "$t0_u" "$t0_e"
  log "Stage A2 stage_f0_052_scores DONE"
fi

if [ ! -f "$RUN/.done_stage_f0_052" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_f0_052" "GPU A3: 052 5-rung selection + AF3 pose gate"
  log "Stage A3 stage_f0_052_select_and_af3 START"
  check_gpu
  f0_rc=0
  set +e
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$PANEL_PY" "${COMMON_ARGS[@]+"${COMMON_ARGS[@]}"}" \
      stage_f0_052_select_and_af3 > "$RUN/logs/stage_f0_052_select_and_af3.log" 2>&1 )
  f0_rc=$?
  set -e
  record_timing "stage_f0_052_select_and_af3" "$t0_u" "$t0_e"
  if [ "$f0_rc" -eq 2 ]; then
    run_argon_audit "f0_052" \
      --check-sequences "$RUN/f0_052/m2_052_attenuation_ladder.tsv" --name-col design_id --forbid-sequon
    emit_report_and_halt "stage_f0_052_select_and_af3"
  elif [ "$f0_rc" -ne 0 ]; then
    exit "$f0_rc"
  fi
  date -u +%FT%TZ > "$RUN/.done_stage_f0_052"
  log "Stage A3 stage_f0_052_select_and_af3 DONE"
fi

# Strict 0/0/0 Argon sequence audit on all de novo 052 attenuation rungs (zero waivers!)
run_argon_audit "f0_052" \
  --check-sequences "$RUN/f0_052/m2_052_attenuation_ladder.tsv" --name-col design_id --forbid-sequon

# ==============================================================================
# Stage B (GPU): Multi-Backbone Intact full994 + full994_dual + His6 Panel
# ==============================================================================
if [ ! -f "$RUN/.done_stage_full994_gpu" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_full994_gpu" "GPU Stage B: 14 constructs (B1 apo/hd -> B2 full994/3seed/dual/His6 -> B3 His6 apo)"
  log "Stage B stage_full994_gpu START (top_tier2=${TOP_TIER2}, top_his6=${TOP_HIS6})"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$PANEL_PY" "${COMMON_ARGS[@]+"${COMMON_ARGS[@]}"}" \
      stage_full994_gpu > "$RUN/logs/stage_full994_gpu.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_full994_gpu"
  record_timing "stage_full994_gpu" "$t0_u" "$t0_e"
  log "Stage B stage_full994_gpu DONE"
fi

# ==============================================================================
# Stage C (CPU): Argon linked_fusion Audit & Final Report Aggregation
# ==============================================================================
if [ ! -f "$RUN/.done_report" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_report" "CPU Final: Argon linked_fusion audit + final_full994_panel_report.json"
  if [ -f "$RUN/final_full994_panel_summary.tsv" ]; then
    run_argon_audit "final_full994_panel_summary" \
      --check-sequences "$RUN/final_full994_panel_summary.tsv" \
      --name-col design_id --forbid-sequon --allow-wt-lectin-pro \
      --check-metrics "$RUN/final_full994_panel_summary.tsv" \
      --check-round "$RUN/final_full994_panel_summary.tsv" --profile linked_fusion
  fi
  if [ -f "$RUN/final_full994_panel_his6.tsv" ] && [ "$(wc -l < "$RUN/final_full994_panel_his6.tsv")" -gt 1 ]; then
    run_argon_audit "final_full994_panel_his6" \
      --check-sequences "$RUN/final_full994_panel_his6.tsv" \
      --name-col design_id --forbid-sequon --allow-wt-lectin-pro
  fi
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$PANEL_PY" "${COMMON_ARGS[@]+"${COMMON_ARGS[@]}"}" \
    stage_report > "$RUN/logs/stage_report.log" 2>&1
  date -u +%FT%TZ > "$RUN/.done_report"
  record_timing "stage_report" "$t0_u" "$t0_e"
  write_watch_state "done" "Completed Final full994 Panel -> $RUN/final_full994_panel_report.json"
  log "ALL STAGES COMPLETE -> $RUN/final_full994_panel_report.json"
fi
