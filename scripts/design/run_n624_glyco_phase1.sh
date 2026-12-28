#!/bin/bash
# Overnight Stage-2 Phase 1: Target Prep (T0) + End-to-End Dry Run (D0) on A3G0F.
# Resumable via .done_* markers; polite GPU sharing (ALLOW_FOREIGN_MAX_MIB=2000, AF3_W=2, taskset).
set -euo pipefail
export TZ=UTC CUDA_VISIBLE_DEVICES=0 TMPDIR=<DATA_ROOT>/tmp
export HF_HOME=<DATA_ROOT>/hf_cache HF_ENDPOINT=https://hf-mirror.com
export DATA_PATH=<DATA_ROOT>/pd/weights/rfd4_proteina/data_path
export ALLOW_BIOTITE_CCD=True

RUN=${RUN:-<DATA_ROOT>/pd/runs/2026-11-24_N624_glyco_bench}
AF3_W=${AF3_W:-2}
TS=${TS:-taskset -c 16-47,112-143}
export TS
ALLOW_FOREIGN_MAX_MIB=${ALLOW_FOREIGN_MAX_MIB:-2000}

H=<DATA_ROOT>/protein-design
M=<DATA_ROOT>/miniforge3/envs
PYR=$M/rfd4/bin/python
PYM=$M/mpnn/bin/python
BG=$M/boltzgen/bin/boltzgen
B2=$M/boltz2/bin/boltz
RFD4_DIR=<DATA_ROOT>/pd/tools/rfd4_proteina
BG_WEIGHTS=<DATA_ROOT>/pd/weights/boltzgen
B2_WEIGHTS=<DATA_ROOT>/pd/weights/boltz2

mkdir -p "$RUN/targets" "$RUN/dryrun" <DATA_ROOT>/logs <DATA_ROOT>/tmp
TIMINGS="$RUN/timings.tsv"
if [ ! -f "$TIMINGS" ]; then
  printf "stage\tstart_utc\tend_utc\twall_sec\n" > "$TIMINGS"
fi

log() { echo "[$(date -u +%FT%TZ)] [glyco_p1] $*"; }
rec_time() {
  local stg="$1" s_iso="$2" t0="$3"
  printf "%s\t%s\t%s\t%d\n" "$stg" "$s_iso" "$(date -u +%FT%TZ)" "$(( $(date +%s) - t0 ))" >> "$TIMINGS"
}

check_gpu() {
  local for_mib=0 for_pids="" p mib u me
  me=$(id -un)
  while IFS=',' read -r p mib; do
    p=$(echo "$p" | tr -d ' '); mib=$(echo "${mib:-0}" | tr -d ' ')
    [[ "$p" =~ ^[0-9]+$ ]] || continue
    u=$(ps -o user= -p "$p" 2>/dev/null | tr -d ' ' || true)
    [ -z "$u" ] && continue
    if [ "$u" != "$me" ]; then
      [[ "$mib" =~ ^[0-9]+$ ]] || mib=0
      for_mib=$((for_mib + mib))
      for_pids="${for_pids:+$for_pids,}$p($u:${mib}M)"
    fi
  done < <(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null || true)
  if [ -n "$for_pids" ]; then
    if [ "$for_mib" -le "$ALLOW_FOREIGN_MAX_MIB" ]; then
      log "COEXIST MODE: foreign GPU VRAM=${for_mib} MiB <= ${ALLOW_FOREIGN_MAX_MIB} MiB ($for_pids)"
    else
      log "ABORT: foreign GPU VRAM=${for_mib} MiB > ${ALLOW_FOREIGN_MAX_MIB} MiB ($for_pids)"
      exit 3
    fi
  fi
}
check_gpu

# ---------------- Stage T0a: Build & Audit 6 Covalent Target Structures ----------------
if [ ! -f "$RUN/.done_t0_targets" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage T0a: prep 6 covalent target AF3 JSONs (arm2 + Sushi4 x A1G0F,A3G0F,A4G2F) + AF3 + stereo audit"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_phase1.py" t0_prep --run "$RUN"
  check_gpu
  bash "$H/scripts/design/run_af3_parallel.sh" "$RUN/targets/af3_in" "$RUN/targets/af3_out" "$AF3_W"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_phase1.py" t0_audit --run "$RUN" --warn-only
  rec_time "stageT0a_targets" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_t0_targets"
fi

# ---------------- Stage T0b: Validate Arm A (RFD4 Annotated CIF) & Arm C (BoltzGen check) ----------------
if [ ! -f "$RUN/.done_t0_arm_prep" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage T0b: build & validate Arm A RFD4 annotated CIF + Arm C BoltzGen check on arm2+A3G0F"
  mkdir -p "$RUN/dryrun/armA_rfd4" "$RUN/dryrun/armC_boltzgen"
  A3_CIF="$RUN/targets/af3_out/arm2_a3g0f/arm2_a3g0f_model.cif"
  RFD4_CIF="$RUN/dryrun/armA_rfd4/arm2_a3g0f_annotated.cif"

  # Try split_crdgrp_crd first; if check_annotated_cif flags covalent group mismatch, fall back to unified_crdgrp
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_phase1.py" t0_build_rfd4_cif \
    --in-cif "$A3_CIF" --out-cif "$RFD4_CIF" --coord-mode split_crdgrp_crd
  if ! CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$RFD4_DIR/skills/rfd4-proteina-annotated-cif/scripts/check_annotated_cif.py" "$RFD4_CIF" \
      > "$RUN/dryrun/armA_rfd4/check_split.log" 2>&1; then
    log "RFD4 split_crdgrp_crd flagged check_annotated_cif (see check_split.log); switching to unified_crdgrp"
    CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_phase1.py" t0_build_rfd4_cif \
      --in-cif "$A3_CIF" --out-cif "$RFD4_CIF" --coord-mode unified_crdgrp
    CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$RFD4_DIR/skills/rfd4-proteina-annotated-cif/scripts/check_annotated_cif.py" "$RFD4_CIF" \
      > "$RUN/dryrun/armA_rfd4/check_unified.log" 2>&1
  fi
  log "Arm A RFD4 check_annotated_cif PASSED"

  # Arm C BoltzGen YAML & boltzgen check (test CIF first, fallback to explicit CCD)
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_phase1.py" t0_build_boltzgen_yaml \
    --run "$RUN" --glycoform A3G0F --out-dir "$RUN/dryrun/armC_boltzgen"
  BG_SPEC=""
  if CUDA_VISIBLE_DEVICES="" $TS "$BG" check "$RUN/dryrun/armC_boltzgen/boltzgen_a3g0f_short_60_72_cif.yaml" \
      --cache "$BG_WEIGHTS" --output "$RUN/dryrun/armC_boltzgen/check_cif_out" \
      > "$RUN/dryrun/armC_boltzgen/check_cif.log" 2>&1; then
    BG_SPEC="$RUN/dryrun/armC_boltzgen/boltzgen_a3g0f_short_60_72_cif.yaml"
    log "Arm C BoltzGen CIF check PASSED -> using $BG_SPEC"
  elif CUDA_VISIBLE_DEVICES="" $TS "$BG" check "$RUN/dryrun/armC_boltzgen/boltzgen_a3g0f_short_60_72_ccd.yaml" \
      --cache "$BG_WEIGHTS" --output "$RUN/dryrun/armC_boltzgen/check_ccd_out" \
      > "$RUN/dryrun/armC_boltzgen/check_ccd.log" 2>&1; then
    BG_SPEC="$RUN/dryrun/armC_boltzgen/boltzgen_a3g0f_short_60_72_ccd.yaml"
    log "Arm C BoltzGen CCD check PASSED -> using $BG_SPEC"
  else
    log "WARNING: both BoltzGen check modes failed (inspect check_cif.log / check_ccd.log)"
  fi
  echo "$BG_SPEC" > "$RUN/dryrun/armC_boltzgen/selected_spec.txt"
  rec_time "stageT0b_arm_prep" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_t0_arm_prep"
fi

# ---------------- Stage D0a: Generate 5 Dry-Run Backbones per Ready Arm on A3G0F ----------------
if [ ! -f "$RUN/.done_d0_gen" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage D0a: generate 5 BBs/arm on arm2+A3G0F (Arm A RFD4 + Arm C BoltzGen)"

  # Arm A: RFD4 (5 BBs, batch_size=5, medium/front_loaded, ~metrics)
  if [ ! -f "$RUN/dryrun/armA_rfd4/.done_gen" ]; then
    check_gpu
    RFD4_CIF="$RUN/dryrun/armA_rfd4/arm2_a3g0f_annotated.cif"
    ( cd "$RFD4_DIR" && exec 9><DATA_ROOT>/tmp/gpu.lock && flock -s 9 && \
      $TS "$M/rfd4/bin/rfd4-generate" \
        inputs="$RFD4_CIF" \
        num_replicates=5 \
        batch_size=5 \
        seed=101 \
        run_name_=dryrun_a3g0f \
        out_dir="$RUN/dryrun/armA_rfd4/out" \
        recycle_strategy=medium/front_loaded \
        compile_lengths=null \
        '~metrics' > "$RUN/dryrun/armA_rfd4/rfd4_gen.log" 2>&1 )
    date -u +%FT%TZ > "$RUN/dryrun/armA_rfd4/.done_gen"
    log "Arm A RFD4 generated $(find "$RUN/dryrun/armA_rfd4/out/inference_samples" -name '*_generated.cif' 2>/dev/null | wc -l) BBs"
  fi

  # Arm C: BoltzGen (5 BBs, --use_kernels false, --inverse_fold_avoid CP)
  BG_SPEC=$(cat "$RUN/dryrun/armC_boltzgen/selected_spec.txt" 2>/dev/null || true)
  if [ -n "$BG_SPEC" ] && [ ! -f "$RUN/dryrun/armC_boltzgen/.done_gen" ]; then
    check_gpu
    ( exec 9><DATA_ROOT>/tmp/gpu.lock && flock -s 9 && \
      $TS "$BG" run "$BG_SPEC" \
        --output "$RUN/dryrun/armC_boltzgen/out" \
        --protocol protein-anything \
        --num_designs 5 \
        --budget 5 \
        --diffusion_batch_size 1 \
        --inverse_fold_num_sequences 1 \
        --inverse_fold_avoid CP \
        --steps design inverse_folding \
        --cache "$BG_WEIGHTS" \
        --use_kernels false \
        --devices 1 \
        --reuse > "$RUN/dryrun/armC_boltzgen/boltzgen_gen.log" 2>&1 ) || \
      log "WARNING: Arm C BoltzGen generation returned nonzero (see boltzgen_gen.log)"
    date -u +%FT%TZ > "$RUN/dryrun/armC_boltzgen/.done_gen"
    log "Arm C BoltzGen generated $(find "$RUN/dryrun/armC_boltzgen/out" -name '*.cif' 2>/dev/null | wc -l) CIFs"
  fi

  rec_time "stageD0a_gen" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_d0_gen"
fi

# ---------------- Stage D0b: LigandMPNN (2 clean seqs/BB) + RFD4/BoltzIF Extraction + AF3/Boltz2 Prep ----------------
if [ ! -f "$RUN/.done_d0_mpnn" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage D0b: extract complex PDBs + LigandMPNN (explicit sugar HETATM) + prep AF3 & Boltz-2 inputs"
  check_gpu
  OMP_NUM_THREADS=2 $TS "$PYR" "$H/scripts/design/n624_glyco_phase1.py" d0_mpnn_and_prep \
    --run "$RUN" --glycoform A3G0F --max-bb-per-arm 5 --seqs-per-bb 2
  rec_time "stageD0b_mpnn" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_d0_mpnn"
fi

# ---------------- Stage D0c: Oracle-1 Glyco AF3 + Oracle-2 Bare AF3 + 1 Boltz-2 Smoke Test ----------------
if [ ! -f "$RUN/.done_d0_af3" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  n_d=$(ls "$RUN/dryrun/af3_glyco_in/"*.json 2>/dev/null | wc -l || true)
  log "Stage D0c: Oracle-1 glyco AF3 ($n_d) + Oracle-2 bare AF3 ($n_d) + 1 Boltz-2 covalent smoke"
  check_gpu
  bash "$H/scripts/design/run_af3_parallel.sh" "$RUN/dryrun/af3_glyco_in" "$RUN/dryrun/af3_glyco_out" "$AF3_W"
  check_gpu
  bash "$H/scripts/design/run_af3_parallel.sh" "$RUN/dryrun/af3_bare_in" "$RUN/dryrun/af3_bare_out" "$AF3_W"
  check_gpu
  ( exec 9><DATA_ROOT>/tmp/gpu.lock && flock -s 9 && \
    $TS "$B2" predict "$RUN/dryrun/boltz2_smoke_in" \
      --out_dir "$RUN/dryrun/boltz2_smoke_out" \
      --cache "$B2_WEIGHTS" \
      --devices 1 --accelerator gpu --diffusion_samples 1 --recycling_steps 3 \
      > "$RUN/dryrun/boltz2_smoke.log" 2>&1 ) || \
    log "WARNING: Boltz-2 smoke returned nonzero (see boltz2_smoke.log)"
  rec_time "stageD0c_oracles" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_d0_af3"
fi

# ---------------- Stage D0d: Score Oracle-1 + Oracle-2 + Merge Dry-Run Summary ----------------
if [ ! -f "$RUN/.done_d0_score" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage D0d: score_af3_dir (positive + bare) and merge dryrun_summary.tsv"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_bench.py" score_af3_dir \
    --designs-tsv "$RUN/dryrun/designs.tsv" \
    --af3-dir "$RUN/dryrun/af3_glyco_out" \
    --design-dir "$RUN/dryrun/s4_design_pdbs" \
    --n-pos 51 --glycoform A3G0F --cycle dryrun \
    --out-tsv "$RUN/dryrun/oracle1_glyco_scored.tsv"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_bench.py" score_af3_dir \
    --designs-tsv "$RUN/dryrun/designs.tsv" \
    --af3-dir "$RUN/dryrun/af3_bare_out" \
    --n-pos 51 --glycoform A3G0F --bare --cycle dryrun \
    --out-tsv "$RUN/dryrun/oracle2_bare_scored.tsv"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_phase1.py" d0_merge_scores --run "$RUN"
  rec_time "stageD0d_score" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_d0_score"
fi

date -u +%FT%TZ > "$RUN/.done_dryrun"
log "PHASE 1 DRY RUN COMPLETE -> $RUN/dryrun/dryrun_summary.tsv"
