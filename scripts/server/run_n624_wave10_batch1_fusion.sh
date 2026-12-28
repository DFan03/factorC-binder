#!/usr/bin/env bash
# Wave 10 Batch-1 Heterobivalent Fusion & Attenuation Runner (WT_LECTIN-Gal3C-C173S x V3B_S4S5 / V3F_LCCL)
# Resumable (.done_stage_f0_prep, .done_stage_f0_scores, .done_stage_f0_select_and_af3,
# .done_stage_f1_linker_loop, .done_stage_f2_full_ladder, .done_stage_f3_full994, .done_report),
# pd_watch + timings.tsv, ALLOW_COEXIST_MD=1, NUMA taskset -c 0-47,96-143, flock -s <DATA_ROOT>/tmp/gpu.lock,
# TZ=UTC, TMPDIR=<DATA_ROOT>/tmp, and automated non-fatal argon_audit.py (--profile linked_fusion) checks.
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

RUN="${RUN:-<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_batch1_fusion}"
M2_SUMMARY_TSV="${M2_SUMMARY_TSV:-<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m2_v3b/m2_v3b_promoted.tsv}"
M2_ARM="${M2_ARM:-auto}"
MAX_PARENTS="${MAX_PARENTS:-2}"
MAX_LOOP_ITERS="${MAX_LOOP_ITERS:-4}"
DUAL_SEEDS="${DUAL_SEEDS:-3}"
ENABLE_JUNCTION_DE="${ENABLE_JUNCTION_DE:-1}"
DE_GENS="${DE_GENS:-5}"
DE_POP="${DE_POP:-8}"
DE_SEED="${DE_SEED:-42}"
TS="${TS:-taskset -c 0-47,96-143}"

ALLOW_COEXIST_MD="${ALLOW_COEXIST_MD:-1}"
ALLOW_FOREIGN_MAX_MIB="${ALLOW_FOREIGN_MAX_MIB:-2500}"
ALLOW_FOREIGN_MAX_UTIL="${ALLOW_FOREIGN_MAX_UTIL:-15}"
ALLOW_FOREIGN_MAX_POWER_W="${ALLOW_FOREIGN_MAX_POWER_W:-100}"

H="<DATA_ROOT>/protein-design"
FUS_PY="${H}/scripts/design/n624_wave10_batch1_fusion.py"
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
STATUS_FILE="${STATE_DIR}/n624_wave10_batch1_fusion.status"
GPU_LOCK="<DATA_ROOT>/tmp/gpu.lock"

mkdir -p "$RUN" "$RUN/f0_ladder" "$RUN/f1_linker" "$RUN/f2_ladder" "$RUN/af3_cache" "$RUN/logs" \
  "$STATE_DIR" "$JAX_CACHE_DIR" <DATA_ROOT>/logs <DATA_ROOT>/tmp
TIMINGS="$RUN/timings.tsv"
if [ ! -f "$TIMINGS" ]; then
  printf "stage\tstart_utc\tend_utc\twall_sec\n" > "$TIMINGS"
fi

log() { echo "[$(date -u +%FT%TZ)] [wave10_batch1_fusion] $*"; }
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
  --m2-summary-tsv "$M2_SUMMARY_TSV"
  --m2-arm "$M2_ARM"
  --max-parents "$MAX_PARENTS"
  --max-loop-iters "$MAX_LOOP_ITERS"
  --dual-seeds "$DUAL_SEEDS"
  --de-gens "$DE_GENS"
  --de-pop "$DE_POP"
  --de-seed "$DE_SEED"
  --full-bare-cif "$FULL_BARE_CIF"
  --full-bare-json "$FULL_BARE_JSON"
  --arm2-a3g3f-cif "$ARM2_CIF"
  --gal3c-msa-json "$GAL3C_MSA_JSON"
  --jax-cache-dir "$JAX_CACHE_DIR"
)
if [ "$ENABLE_JUNCTION_DE" = "1" ]; then
  COMMON_ARGS+=(--enable-junction-de)
else
  COMMON_ARGS+=(--no-enable-junction-de)
fi

# ==============================================================================
# Stage F0a (CPU): M2 Anchor Selection & Peripheral Rim Attenuation Enumeration
# ==============================================================================
if [ ! -f "$RUN/.done_stage_f0_prep" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_f0_prep" "CPU F0a: M2 rim enumeration + StaB-ddG/ThermoMPNN prep"
  log "Stage F0a Prep START (m2_summary=$M2_SUMMARY_TSV, arm=$M2_ARM)"
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$FUS_PY" "${COMMON_ARGS[@]+"${COMMON_ARGS[@]}"}" \
    stage_f0_prep > "$RUN/logs/stage_f0_prep.log" 2>&1
  date -u +%FT%TZ > "$RUN/.done_stage_f0_prep"
  record_timing "stage_f0_prep" "$t0_u" "$t0_e"
  log "Stage F0a Prep DONE"
fi

# ==============================================================================
# Stage F0b (GPU): Orthogonal Energy Voters (ThermoMPNN-D + StaB-ddG + tmol 0.2.0)
# ==============================================================================
if [ ! -f "$RUN/.done_stage_f0_scores" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_f0_scores" "GPU F0b: ThermoMPNN-D + StaB-ddG + tmol 0.2.0"
  log "GPU Stage F0b Energy Voters START"
  check_gpu
  for ld_dir in "$RUN/f0_ladder/"*/; do
    [ -d "$ld_dir" ] || continue
    wt_id="$(basename "$ld_dir")"
    [ -f "$ld_dir/${wt_id}_binder.pdb" ] || continue
    if [ ! -f "$ld_dir/${wt_id}_thermompnn.csv" ]; then
      ( cd "$TM_DIR" && exec 9>"$GPU_LOCK" && flock -s 9 && \
        $TS "$PY_TM" v2_ssm.py --mode single --pdb "$ld_dir/${wt_id}_binder.pdb" \
          --chains A --threshold 100 --batch_size 256 \
          --out "$ld_dir/${wt_id}_thermompnn" >> "$RUN/logs/f0_thermompnn.log" 2>&1 )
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
          --mc_samples 20 --trials 5 --noise_level 0.1 --seed 0 >> "$RUN/logs/f0_stabddg.log" 2>&1 )
    fi
  done
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_RFD4" "$FUS_PY" "${COMMON_ARGS[@]+"${COMMON_ARGS[@]}"}" \
      stage_f0_tmol > "$RUN/logs/f0_tmol.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_f0_scores"
  record_timing "stage_f0_scores" "$t0_u" "$t0_e"
  log "GPU Stage F0b Energy Voters DONE"
fi

emit_report_and_halt() {
  local stg="$1"
  write_watch_state "breaker_stopped" "Circuit breaker halted at ${stg}; emitting stage_report"
  log "Circuit breaker halted at ${stg} (exit 2); emitting stage_report before stopping."
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$FUS_PY" "${COMMON_ARGS[@]+"${COMMON_ARGS[@]}"}" \
    stage_report > "$RUN/logs/stage_report.log" 2>&1 || true
  exit 2
}

# ==============================================================================
# Stage F0c (GPU): Select R0..R3 + R5_ctl & Binary AF3 Pose-Preservation Gate
# ==============================================================================
if [ ! -f "$RUN/.done_stage_f0_select_and_af3" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_f0_select_and_af3" "GPU F0c: 4-rung selection + binary AF3 pose gate"
  log "GPU Stage F0c Select + AF3 Pose Gate START"
  check_gpu
  f0_rc=0
  set +e
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$FUS_PY" "${COMMON_ARGS[@]+"${COMMON_ARGS[@]}"}" \
      stage_f0_select_and_af3 > "$RUN/logs/stage_f0_select_and_af3.log" 2>&1 )
  f0_rc=$?
  set -e
  record_timing "stage_f0_select_and_af3" "$t0_u" "$t0_e"
  if [ "$f0_rc" -eq 2 ]; then
    run_argon_audit "f0_m2_ladder" \
      --check-sequences "$RUN/f0_ladder/m2_attenuation_ladder.tsv" --name-col design_id --forbid-sequon
    emit_report_and_halt "stage_f0_select_and_af3"
  elif [ "$f0_rc" -ne 0 ]; then
    exit "$f0_rc"
  fi
  date -u +%FT%TZ > "$RUN/.done_stage_f0_select_and_af3"
  log "GPU Stage F0c Select + AF3 Pose Gate DONE"
fi

# Strict 0/0/0 sequence audit on ALL de novo M2 attenuation rungs (zero waivers!)
run_argon_audit "f0_m2_ladder" \
  --check-sequences "$RUN/f0_ladder/m2_attenuation_ladder.tsv" --name-col design_id --forbid-sequon

# ==============================================================================
# Stage F1 (GPU): Polarity-Aware Closed-Loop +-2 aa Linker Controller
# ==============================================================================
if [ ! -f "$RUN/.done_stage_f1_linker_loop" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_f1_linker_loop" "GPU F1: Closed-loop +-2 aa linker controller (chimeric Gal3C MSA)"
  log "GPU Stage F1 Linker Controller START"
  check_gpu
  f1_rc=0
  set +e
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$FUS_PY" "${COMMON_ARGS[@]+"${COMMON_ARGS[@]}"}" \
      stage_f1_linker_loop > "$RUN/logs/stage_f1_linker_loop.log" 2>&1 )
  f1_rc=$?
  set -e
  record_timing "stage_f1_linker_loop" "$t0_u" "$t0_e"
  if [ "$f1_rc" -eq 2 ]; then
    emit_report_and_halt "stage_f1_linker_loop"
  elif [ "$f1_rc" -ne 0 ]; then
    exit "$f1_rc"
  fi
  date -u +%FT%TZ > "$RUN/.done_stage_f1_linker_loop"
  log "GPU Stage F1 Linker Controller DONE"
fi

# ==============================================================================
# Stage F2 (GPU): Full Evaluation Ladder + 3 Matched Controls (buckets 256..1024)
# ==============================================================================
if [ ! -f "$RUN/.done_stage_f2_full_ladder" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_f2_full_ladder" "GPU F2: Full target ladder (dual N523+N624 3-seed) + 3 controls"
  log "GPU Stage F2 Full Ladder START"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$FUS_PY" "${COMMON_ARGS[@]+"${COMMON_ARGS[@]}"}" \
      stage_f2_full_ladder > "$RUN/logs/stage_f2_full_ladder.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_f2_full_ladder"
  record_timing "stage_f2_full_ladder" "$t0_u" "$t0_e"
  log "GPU Stage F2 Full Ladder DONE"
fi

# ==============================================================================
# Stage F3 (GPU): Dedicated full994_n624_a3g3f Runner (buckets 1280,1536)
# ==============================================================================
if [ ! -f "$RUN/.done_stage_f3_full994" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_f3_full994" "GPU F3: Whole-enzyme full994_n624_a3g3f on top <=2 champions"
  log "GPU Stage F3 Full994 START"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$FUS_PY" "${COMMON_ARGS[@]+"${COMMON_ARGS[@]}"}" \
      stage_f3_full994 > "$RUN/logs/stage_f3_full994.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_f3_full994"
  record_timing "stage_f3_full994" "$t0_u" "$t0_e"
  log "GPU Stage F3 Full994 DONE"
fi

WT_PRO_FLAG=()
if "$PY_RFD4" "$ARGON_PY" --help 2>&1 | grep -q -- "--allow-wt-lectin-pro"; then
  WT_PRO_FLAG=(--allow-wt-lectin-pro)
fi
run_argon_audit "batch1_fusion_summary" \
  --check-round "$RUN/batch1_fusion_summary.tsv" --profile linked_fusion --min-pass-count 2 \
  --check-sequences "$RUN/batch1_fusion_summary.tsv" --name-col design_id --forbid-sequon \
  "${WT_PRO_FLAG[@]+"${WT_PRO_FLAG[@]}"}"
run_argon_audit "batch1_fusion_promoted" \
  --check-round "$RUN/batch1_fusion_promoted.tsv" --profile linked_fusion --min-pass-count 2 \
  --check-sequences "$RUN/batch1_fusion_promoted.tsv" --name-col design_id --forbid-sequon \
  "${WT_PRO_FLAG[@]+"${WT_PRO_FLAG[@]}"}"

# ==============================================================================
# Stage Report (CPU)
# ==============================================================================
if [ ! -f "$RUN/.done_report" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_report" "Aggregating batch1_fusion_report.json"
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$FUS_PY" "${COMMON_ARGS[@]+"${COMMON_ARGS[@]}"}" \
    stage_report > "$RUN/logs/stage_report.log" 2>&1
  date -u +%FT%TZ > "$RUN/.done_report"
  record_timing "stage_report" "$t0_u" "$t0_e"
fi

write_watch_state "complete" "Wave 10 Batch-1 heterobivalent fusion pipeline complete -> $RUN"
log "Wave 10 Batch-1 heterobivalent fusion pipeline finished cleanly -> $RUN"
