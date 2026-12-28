#!/bin/bash
# Stage-2 Wave 5 Dry-Run (N624-G01): Full A3G3F (12-Sugar) Glycan-First Campaign + CPU ReGlyco Negative Screen
# FULL_A3G3F_GLYCAN hotspots (ZERO stem exclusion!), single arm2+A3G3F AF3 O1 pass, CPU-only ReGlyco Top-16,
# light Top-<=6 finalist confirmation (arm2_bare + arm2_A1G0F + GPU tmol 0.2.0 / SC).
# Resumable (.done_<stage>), pd_watch instrumentation, polite shared-GPU guard (ALLOW_FOREIGN_MAX_MIB=2000), TZ=UTC.
set -euo pipefail
export TZ=UTC CUDA_VISIBLE_DEVICES=0 TMPDIR=<DATA_ROOT>/tmp
export HF_HOME=<DATA_ROOT>/hf_cache HF_ENDPOINT=https://hf-mirror.com
export DATA_PATH=<DATA_ROOT>/pd/weights/rfd4_proteina/data_path
export ALLOW_BIOTITE_CCD=True

RUN=${RUN:-<DATA_ROOT>/pd/runs/2026-11-24_N624_glyco_bench}
DRY_RUN=${DRY_RUN:-1}
if [ "$DRY_RUN" = "1" ]; then
  W5=${W5:-$RUN/wave5_a3g3f_dryrun}
  N_5A=${N_5A:-6}
  N_5B=${N_5B:-6}
  REGLYCO_TOP_K=${REGLYCO_TOP_K:-16}
  FINAL_TOP_K=${FINAL_TOP_K:-6}
else
  if [ "${USER_APPROVED:-0}" != "1" ]; then
    echo "[$(date -u +%FT%TZ)] [wave5] ABORT: DRY_RUN=0 requires USER_APPROVED=1 after dry-run review." >&2
    exit 2
  fi
  W5=${W5:-$RUN/wave5_a3g3f_full}
  N_5A=${N_5A:-18}
  N_5B=${N_5B:-18}
  REGLYCO_TOP_K=${REGLYCO_TOP_K:-32}
  FINAL_TOP_K=${FINAL_TOP_K:-12}
fi

AF3_W=${AF3_W:-2}
RFD4_BS=${RFD4_BS:-6}
TS=${TS:-taskset -c 16-47,112-143}
export TS
ALLOW_FOREIGN_MAX_MIB=${ALLOW_FOREIGN_MAX_MIB:-2000}
ALLOW_COEXIST_MD=${ALLOW_COEXIST_MD:-0}
ALLOW_FOREIGN_MAX_UTIL=${ALLOW_FOREIGN_MAX_UTIL:-15}
ALLOW_FOREIGN_MAX_POWER_W=${ALLOW_FOREIGN_MAX_POWER_W:-100}

H=<DATA_ROOT>/protein-design
M=<DATA_ROOT>/miniforge3/envs
PYR=$M/rfd4/bin/python
PYT=$M/torch/bin/python
RFD4_DIR=<DATA_ROOT>/pd/tools/rfd4_proteina
GLYCANS_TSV=<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/glycans.tsv
REGLYCO_CACHE=<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/cache
STATE_DIR=<DATA_ROOT>/tmp/pd_watch

ARM2_A3G3F_CIF="$RUN/targets/af3_out/arm2_a3g3f/arm2_a3g3f_model.cif"

mkdir -p "$W5" "$STATE_DIR" <DATA_ROOT>/logs <DATA_ROOT>/tmp
TIMINGS="$W5/timings.tsv"
if [ ! -f "$TIMINGS" ]; then
  printf "stage\tstart_utc\tend_utc\telapsed_sec\n" > "$TIMINGS"
fi

log() { echo "[$(date -u +%FT%TZ)] [wave5] $*"; }
write_watch_state() {
  local stg="$1" msg="$2"
  local tmp="${STATE_DIR}/n624_wave5.status.$$"
  printf "%s\t%s\t%s\n" "$(date -u +%FT%TZ)" "$stg" "$msg" > "$tmp"
  mv -f "$tmp" "${STATE_DIR}/n624_wave5.status"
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
      log "Shared GPU busy by foreign active MD/gmx process (foreign_md=${foreign_md}, util=${gpu_util}%, power=${gpu_power_w}W); aborting politely."
      write_watch_state "paused_gpu_busy" "foreign_md=${foreign_md},util=${gpu_util}%,power=${gpu_power_w}W"
      exit 75
    fi
    if [ "${gpu_util:-0}" -gt "$ALLOW_FOREIGN_MAX_UTIL" ] || [ "${gpu_power_w:-0}" -gt "$ALLOW_FOREIGN_MAX_POWER_W" ]; then
      log "Shared GPU busy (util=${gpu_util}% > ${ALLOW_FOREIGN_MAX_UTIL}% or power=${gpu_power_w}W > ${ALLOW_FOREIGN_MAX_POWER_W}W); aborting politely."
      write_watch_state "paused_gpu_busy" "util=${gpu_util}%,power=${gpu_power_w}W"
      exit 75
    fi
  fi
}

run_af3_if_nonempty() {
  local in_dir="$1" out_dir="$2" workers="${3:-$AF3_W}"
  if [ -d "$in_dir" ] && [ -n "$(find "$in_dir" -maxdepth 1 -name '*.json' -print -quit)" ]; then
    check_gpu
    bash "$H/scripts/design/run_af3_parallel.sh" "$in_dir" "$out_dir" "$workers"
  else
    log "  AF3 skipped (no JSONs in $in_dir)"
  fi
}

# ==============================================================================
# Stage 0: Target AF3 (arm2 + A3G3F, 12 sugars) + FULL_A3G3F_GLYCAN RFD4 Prep
# ==============================================================================
if [ ! -f "$W5/.done_stage0_target" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage0_target" "arm2+A3G3F target AF3 + FULL_A3G3F_GLYCAN RFD4 prep"
  log "Stage 0: Preparing arm2_a3g3f_model.cif (12 covalent sugars) & FULL_A3G3F_GLYCAN RFD4 CIFs"
  if [ ! -f "$ARM2_A3G3F_CIF" ]; then
    CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave5.py" wave5_prep_target_json \
      --run "$RUN" --out-json "$W5/target_a3g3f_in/arm2_a3g3f.json"
    run_af3_if_nonempty "$W5/target_a3g3f_in" "$RUN/targets/af3_out" 1
  fi
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave5.py" wave5_prep_rfd4 \
    --run "$RUN" --out-dir "$W5" --arm2-a3g3f-cif "$ARM2_A3G3F_CIF" \
    --n-5a "$N_5A" --n-5b "$N_5B"
  date -u +%FT%TZ > "$W5/.done_stage0_target"
  record_timing "stage0_prep_target" "$t0_u" "$t0_e"
fi

# ==============================================================================
# Stage 1: RFD4 Beam on FULL A3G3F + Sushi4 Rim (5a_a3g3f_3to1 + 5b_a3g3f_2to1, ZERO 0-rim)
# ==============================================================================
if [ ! -f "$W5/.done_stage1_rfd4" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage1_rfd4" "RFD4 sm_binder_hbond_search (${N_5A} 3:1 + ${N_5B} 2:1 BBs)"
  log "Stage 1: RFD4 FULL_A3G3F_GLYCAN + Sushi4 Rim beam (5a_3to1=${N_5A}, 5b_2to1=${N_5B}, RFD4_BS=${RFD4_BS})"
  for spec in \
    "rfd4_5a_3to1:arm2_a3g3f_5a_3to1.cif:${N_5A}:951:w5a_a3g3f_3to1" \
    "rfd4_5b_2to1:arm2_a3g3f_5b_2to1.cif:${N_5B}:952:w5b_a3g3f_2to1"; do
    IFS=':' read -r sub_dir cif_name nrep rseed rname <<< "$spec"
    if [ "$nrep" -le 0 ]; then
      continue
    fi
    s_root="$W5/$sub_dir"
    mkdir -p "$s_root"
    if [ ! -f "$s_root/.done_rfd4" ]; then
      bs="$RFD4_BS"
      if [ "$nrep" -lt "$bs" ]; then
        bs="$nrep"
      fi
      log "  RFD4 beam $rname: num_replicates=$nrep batch_size=$bs seed=$rseed"
      check_gpu
      ( cd "$RFD4_DIR" && exec 9><DATA_ROOT>/tmp/gpu.lock && flock -s 9 && \
        $TS "$M/rfd4/bin/rfd4-generate" \
          inference_experiment=sm_binder_hbond_search \
          inputs="$W5/inputs/$cif_name" \
          num_replicates="$nrep" batch_size="$bs" seed="$rseed" \
          run_name_="$rname" \
          out_dir="$s_root/out" \
          recycle_strategy=high/midpeak \
          compile_lengths=null > "$s_root/gen.log" 2>&1 )
      date -u +%FT%TZ > "$s_root/.done_rfd4"
    fi
  done
  date -u +%FT%TZ > "$W5/.done_stage1_rfd4"
  record_timing "stage1_rfd4_beam" "$t0_u" "$t0_e"
fi

# ==============================================================================
# Stage 2: Sequence Design (4 seqs/BB) + Single arm2+A3G3F AF3 O1 Screen
# ==============================================================================
if [ ! -f "$W5/.done_stage2_mpnn_o1" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage2_mpnn_o1" "MPNN (2 Ligand + 2 pocket-preserved Sol) + single arm2+A3G3F O1 AF3"
  log "Stage 2: Sequence design (4 seqs/BB) + single arm2+A3G3F AF3 screening pass"
  if [ ! -f "$W5/.done_seq" ]; then
    check_gpu
    OMP_NUM_THREADS=2 $TS "$PYR" "$H/scripts/design/n624_glyco_wave5.py" wave5_seq_design \
      --run "$RUN" --out-dir "$W5" --n-5a "$N_5A" --n-5b "$N_5B" \
      --n-full-mpnn 2 --n-sol-mpnn 2
    date -u +%FT%TZ > "$W5/.done_seq"
  fi
  run_af3_if_nonempty "$W5/af3_o1_in" "$W5/af3_o1_out" "$AF3_W"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave5.py" wave5_score_arm2 \
    --designs-tsv "$W5/designs_wave5.tsv" --af3-dir "$W5/af3_o1_out" \
    --glycoform A3G3F --out-tsv "$W5/o1_a3g3f_scored.tsv"
  date -u +%FT%TZ > "$W5/.done_stage2_mpnn_o1"
  record_timing "stage2_mpnn_o1" "$t0_u" "$t0_e"
fi

# ==============================================================================
# Stage 3: CPU-Only ReGlyco Negative Profiling (Top 16 x 6 Cached Glycans, ZERO GPU)
# ==============================================================================
if [ ! -f "$W5/.done_stage3_reglyco_cpu" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage3_reglyco_cpu" "CPU-only ReGlyco negative profiling on Top $REGLYCO_TOP_K"
  log "Stage 3 (CPU-ONLY): Selecting Top $REGLYCO_TOP_K for offline ReGlyco across 6 cached glycans"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave5.py" wave5_prep_reglyco \
    --o1-tsv "$W5/o1_a3g3f_scored.tsv" --o1-dir "$W5/af3_o1_out" \
    --out-tsv "$W5/reglyco_selected.tsv" --reglyco-pdbs-dir "$W5/reglyco_pdbs" \
    --top-k "$REGLYCO_TOP_K" --max-per-bb 3

  mkdir -p "$W5/reglyco_out/work"
  cargs=()
  for p in "$W5/reglyco_pdbs/"*.pdb; do
    [ -f "$p" ] || continue
    cargs+=(--complex "$(basename "$p" .pdb)=$p")
  done
  if [ "${#cargs[@]}" -gt 0 ]; then
    CUDA_VISIBLE_DEVICES="" $TS "$PYT" "$H/scripts/design/reglyco_score.py" \
      ${cargs[@]+"${cargs[@]}"} --glycans "$GLYCANS_TSV" --auto-uniprot-624 --site A:624 \
      --frames 100 --seeds 1 --cache "$REGLYCO_CACHE" \
      --workdir "$W5/reglyco_out/work" --out "$W5/reglyco_out/scores.tsv" --jobs 6
  fi
  date -u +%FT%TZ > "$W5/.done_stage3_reglyco_cpu"
  record_timing "stage3_reglyco_cpu" "$t0_u" "$t0_e"
fi

# ==============================================================================
# Stage 4: Light Top-<=6 Finalist Confirmation (arm2_bare + arm2_A1G0F + tmol/SC)
# ==============================================================================
if [ ! -f "$W5/.done_stage4_finalist_light" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage4_finalist_light" "Top <=$FINAL_TOP_K arm2_bare + arm2_A1G0F + GPU tmol 0.2.0"
  log "Stage 4: Light Top <=$FINAL_TOP_K finalist confirmation (arm2_bare + arm2_A1G0F + tmol 0.2.0 / SC)"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave5.py" wave5_prep_finalists \
    --run "$RUN" --out-dir "$W5" --o1-tsv "$W5/o1_a3g3f_scored.tsv" \
    --reglyco-selected-tsv "$W5/reglyco_selected.tsv" \
    --reglyco-scores-tsv "$W5/reglyco_out/scores.tsv" \
    --top-k "$FINAL_TOP_K" --max-per-bb 2

  if [ -s "$W5/final_candidates.tsv" ] && [ "$(wc -l < "$W5/final_candidates.tsv")" -gt 1 ]; then
    if [ ! -f "$W5/.done_light_af3" ]; then
      run_af3_if_nonempty "$W5/af3_bare_in" "$W5/af3_bare_out" "$AF3_W"
      run_af3_if_nonempty "$W5/af3_a1g0f_in" "$W5/af3_a1g0f_out" "$AF3_W"
      CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave5.py" wave5_score_arm2 \
        --designs-tsv "$W5/final_candidates.tsv" --af3-dir "$W5/af3_bare_out" \
        --bare --out-tsv "$W5/final_bare_scored.tsv"
      CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave5.py" wave5_score_arm2 \
        --designs-tsv "$W5/final_candidates.tsv" --af3-dir "$W5/af3_a1g0f_out" \
        --id-suffix "_a1g0f" --glycoform A1G0F --out-tsv "$W5/final_a1g0f_scored.tsv"
      date -u +%FT%TZ > "$W5/.done_light_af3"
    fi

    if [ ! -f "$W5/.done_tmol" ]; then
      check_gpu
      ( exec 9><DATA_ROOT>/tmp/gpu.lock && flock -s 9 && \
        $TS "$PYR" "$H/scripts/design/n624_glyco_mc2.py" mc2_tmol_relax_score \
          --designs-tsv "$W5/final_candidates.tsv" \
          --o1-dir "$W5/af3_o1_out" --o2-dir "$W5/af3_bare_out" \
          --rel-dir "$W5/tmol_relaxed" --n-pos 189 --out-tsv "$W5/tmol_scored.tsv" )
      date -u +%FT%TZ > "$W5/.done_tmol"
    fi
  fi
  date -u +%FT%TZ > "$W5/.done_stage4_finalist_light"
  record_timing "stage4_finalist_light" "$t0_u" "$t0_e"
fi

# ==============================================================================
# Stage 5: Master Dry-Run Report -> wave5_dryrun_master.tsv
# ==============================================================================
if [ ! -f "$W5/.done_stage5_report" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage5_report" "Aggregating wave5_dryrun_master.tsv"
  log "Stage 5: Aggregating Wave 5 report -> $W5/wave5_dryrun_master.tsv"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave5.py" wave5_report \
    --out-dir "$W5" --o1-tsv "$W5/o1_a3g3f_scored.tsv" \
    --bare-tsv "$W5/final_bare_scored.tsv" --a1g0f-tsv "$W5/final_a1g0f_scored.tsv" \
    --relax-tsv "$W5/tmol_scored.tsv" --out-tsv "$W5/wave5_dryrun_master.tsv"
  date -u +%FT%TZ > "$W5/.done_stage5_report"
  record_timing "stage5_report" "$t0_u" "$t0_e"
fi

write_watch_state "done" "wave5_dryrun_master.tsv complete"
if [ "$DRY_RUN" = "1" ]; then
  log "DRY_RUN=1 Wave 5 complete -> $W5/wave5_dryrun_master.tsv (NEEDS_APPROVAL before scale-up)."
else
  log "Wave 5 full run complete -> $W5/wave5_dryrun_master.tsv."
fi
