#!/bin/bash
# Mini-Cycle 1: Strictly EQUAL-WEIGHT RFD3 (40 BBs) vs RFD4 (40 BBs) + Light BoltzGen (10 BBs)
# + Track S1 (LigandMPNN) vs Track S2 (Hybrid SolMPNN) + Oracle 1/2/3/4 + ReGlyco MD clash check.
set -euo pipefail
export TZ=UTC CUDA_VISIBLE_DEVICES=0 TMPDIR=<DATA_ROOT>/tmp
export HF_HOME=<DATA_ROOT>/hf_cache HF_ENDPOINT=https://hf-mirror.com
export DATA_PATH=<DATA_ROOT>/pd/weights/rfd4_proteina/data_path
export FOUNDRY_CHECKPOINT_DIRS=<DATA_ROOT>/pd/weights/rfd3
export ALLOW_BIOTITE_CCD=True

RUN=${RUN:-<DATA_ROOT>/pd/runs/2026-11-24_N624_glyco_bench}
MC1="$RUN/mc1"
TS=${TS:-taskset -c 16-47,112-143}
export TS
ALLOW_FOREIGN_MAX_MIB=${ALLOW_FOREIGN_MAX_MIB:-2000}

H=<DATA_ROOT>/protein-design
M=<DATA_ROOT>/miniforge3/envs
PYR=$M/rfd4/bin/python
PY3=$M/rfd3/bin/python
PYT=$M/torch/bin/python
RFD3=$M/rfd3/bin/rfd3
BG=$M/boltzgen/bin/boltzgen
B2=$M/boltz2/bin/boltz
RFD4_DIR=<DATA_ROOT>/pd/tools/rfd4_proteina
BG_WEIGHTS=<DATA_ROOT>/pd/weights/boltzgen
B2_WEIGHTS=<DATA_ROOT>/pd/weights/boltz2
RFD3_CKPT=<DATA_ROOT>/pd/weights/rfd3/rfd3_latest.ckpt
GLYCANS_TSV=<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/glycans.tsv
REGLYCO_CACHE=<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/cache

mkdir -p "$MC1" <DATA_ROOT>/logs <DATA_ROOT>/tmp
TIMINGS="$RUN/timings.tsv"
log() { echo "[$(date -u +%FT%TZ)] [mc1] $*"; }
rec_time() {
  local stg="$1" s_iso="$2" t0="$3"
  printf "%s\t%s\t%s\t%d\n" "$stg" "$s_iso" "$(date -u +%FT%TZ)" "$(( $(date +%s) - t0 ))" >> "$TIMINGS"
}

AF3_W=4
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
      AF3_W=2
      log "COEXIST MODE: foreign GPU VRAM=${for_mib} MiB <= ${ALLOW_FOREIGN_MAX_MIB} MiB ($for_pids) -> AF3_W=$AF3_W"
    else
      log "ABORT: foreign GPU VRAM=${for_mib} MiB > ${ALLOW_FOREIGN_MAX_MIB} MiB ($for_pids)"
      exit 3
    fi
  else
    AF3_W=4
    log "GPU FREE: AF3_W=$AF3_W"
  fi
}
check_gpu

# ---------------- Stage M1: Prep 4 RFD4 CIFs + RFD3 JSON + 2 BoltzGen YAMLs ----------------
if [ ! -f "$MC1/.done_prep" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage M1: prep Arm A (4 RFD4 CIFs), Arm B (RFD3 JSON), Arm C (2 BoltzGen YAMLs)"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_mc1.py" mc1_prep --run "$RUN"
  rec_time "mc1_prep" "$s_iso" "$t0"
  date -u +%FT%TZ > "$MC1/.done_prep"
fi

# ---------------- Stage M2a: Arm A RFD4 (40 BBs: 10 x 4 conditions) ----------------
if [ ! -f "$MC1/.done_armA_rfd4" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage M2a: Arm A RFD4 generation (40 BBs = 20 A3G0F + 20 A4G2F; 50/50 STEM_NOFUC vs STEM_FUC)"
  seed=201
  for key in a3g0f_stem_nofuc a3g0f_stem_fuc a4g2f_stem_nofuc a4g2f_stem_fuc; do
    outd="$MC1/armA_rfd4/out_${key}"
    if [ ! -f "$MC1/armA_rfd4/.done_${key}" ]; then
      check_gpu
      ( cd "$RFD4_DIR" && exec 9><DATA_ROOT>/tmp/gpu.lock && flock -s 9 && \
        $TS "$M/rfd4/bin/rfd4-generate" \
          inputs="$MC1/armA_rfd4/arm2_${key}_annotated.cif" \
          num_replicates=10 \
          batch_size=5 \
          seed=$seed \
          run_name_="mc1_${key}" \
          out_dir="$outd" \
          recycle_strategy=medium/front_loaded \
          compile_lengths=null \
          '~metrics' > "$MC1/armA_rfd4/gen_${key}.log" 2>&1 )
      date -u +%FT%TZ > "$MC1/armA_rfd4/.done_${key}"
      log "  RFD4 $key done ($(find "$outd/inference_samples" -name '*_generated.cif' 2>/dev/null | wc -l) BBs)"
    fi
    seed=$((seed + 10))
  done
  rec_time "mc1_armA_rfd4" "$s_iso" "$t0"
  date -u +%FT%TZ > "$MC1/.done_armA_rfd4"
fi

# ---------------- Stage M2c: Arm C BoltzGen Light Probe (10 BBs: 5 short + 5 long on A3G0F) ----------------
if [ ! -f "$MC1/.done_armC_boltzgen" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage M2c: Arm C BoltzGen light probe (10 BBs on A3G0F: 5x 60..72 + 5x 77..100)"
  for tag in short_60_72 long_77_100; do
    if [ ! -f "$MC1/armC_boltzgen/.done_${tag}" ]; then
      check_gpu
      ( exec 9><DATA_ROOT>/tmp/gpu.lock && flock -s 9 && \
        $TS "$BG" run "$MC1/armC_boltzgen/bg_a3g0f_${tag}.yaml" \
          --output "$MC1/armC_boltzgen/out_${tag}" \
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
          --reuse > "$MC1/armC_boltzgen/gen_${tag}.log" 2>&1 ) || \
        log "WARNING: BoltzGen $tag returned nonzero (see gen_${tag}.log)"
      date -u +%FT%TZ > "$MC1/armC_boltzgen/.done_${tag}"
    fi
  done
  rec_time "mc1_armC_boltzgen" "$s_iso" "$t0"
  date -u +%FT%TZ > "$MC1/.done_armC_boltzgen"
fi

# ---------------- Stage M2d: Overlap Arm A+C MPNN & Oracle-1 AF3 While RFD3 Checkpoint Downloads ----------------
if [ ! -f "$MC1/.done_armAC_o1" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage M2d: overlapping Arm A (40 BBs) + Arm C (10 BBs) Track S1/S2 MPNN + Oracle-1 AF3 while RFD3 ckpt downloads"
  check_gpu
  OMP_NUM_THREADS=2 $TS "$PYR" "$H/scripts/design/n624_glyco_mc1.py" mc1_seq_design --run "$RUN"
  n_ac=$(ls "$MC1/af3_o1_in/"*.json 2>/dev/null | wc -l || true)
  check_gpu
  log "Stage M2d: running Oracle-1 glyco Sushi4 AF3 on Arm A+C ($n_ac designs, AF3_W=$AF3_W)"
  bash "$H/scripts/design/run_af3_parallel.sh" "$MC1/af3_o1_in" "$MC1/af3_o1_out" "$AF3_W"
  rec_time "mc1_armAC_overlap_o1" "$s_iso" "$t0"
  date -u +%FT%TZ > "$MC1/.done_armAC_o1"
fi

# ---------------- Stage M2b: Arm B RFD3 (EXACT EQUAL 40 BBs: 10 x 4 conditions) ----------------
if [ ! -f "$MC1/.done_armB_rfd3" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage M2b: waiting for RFD3 checkpoint ($RFD3_CKPT) if still downloading..."
  waited=0
  while [ ! -s "$RFD3_CKPT" ] || [ "$(stat -c%s "$RFD3_CKPT" 2>/dev/null || echo 0)" -lt 2690316669 ]; do
    if [ "$waited" -ge 2400 ]; then
      log "WARNING: RFD3 checkpoint not ready after 40 min wait; proceeding without Arm B"
      break
    fi
    sleep 15
    waited=$((waited + 15))
  done
  if [ -s "$RFD3_CKPT" ] && [ "$(stat -c%s "$RFD3_CKPT")" -ge 2690316669 ]; then
    log "RFD3 checkpoint verified (2.69 GB)! Launching Arm B RFD3 (40 BBs = 4 conditions x 10 BBs, CFG=2.0)"
    check_gpu
    ( exec 9><DATA_ROOT>/tmp/gpu.lock && flock -s 9 && \
      $TS "$RFD3" design \
        inputs="$MC1/armB_rfd3/mc1_rfd3_specs.json" \
        out_dir="$MC1/armB_rfd3/out" \
        ckpt_path="$RFD3_CKPT" \
        diffusion_batch_size=5 \
        n_batches=2 \
        inference_sampler.use_classifier_free_guidance=True \
        inference_sampler.cfg_scale=2.0 \
        inference_sampler.num_timesteps=200 \
        inference_sampler.step_scale=1.5 \
        inference_sampler.gamma_0=0.6 \
        > "$MC1/armB_rfd3/rfd3_gen.log" 2>&1 ) || \
      log "WARNING: Arm B RFD3 returned nonzero (inspect rfd3_gen.log)"
    log "Arm B RFD3 generated $(find "$MC1/armB_rfd3/out" -name '*.cif*' 2>/dev/null | wc -l) files"
  fi
  rec_time "mc1_armB_rfd3" "$s_iso" "$t0"
  date -u +%FT%TZ > "$MC1/.done_armB_rfd3"
fi

# ---------------- Stage M3: Sequence Design A/B (Track S1 LigandMPNN vs Track S2 Hybrid SolMPNN + Native) ----------------
if [ ! -f "$MC1/.done_seq" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage M3: Track S1 (LigandMPNN) + Track S2 (Hybrid SolMPNN) + native RFD4/BoltzIF + Oracle-1 JSON prep"
  check_gpu
  OMP_NUM_THREADS=2 $TS "$PYR" "$H/scripts/design/n624_glyco_mc1.py" mc1_seq_design --run "$RUN"
  rec_time "mc1_seq_design" "$s_iso" "$t0"
  date -u +%FT%TZ > "$MC1/.done_seq"
fi

# ---------------- Stage M4: Oracle 1 (Glycosylated Sushi4 AF3 + Scoring) ----------------
if [ ! -f "$MC1/.done_o1" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  n_o1=$(ls "$MC1/af3_o1_in/"*.json 2>/dev/null | wc -l || true)
  check_gpu
  log "Stage M4: Oracle-1 glyco Sushi4 AF3 ($n_o1 designs, AF3_W=$AF3_W)"
  bash "$H/scripts/design/run_af3_parallel.sh" "$MC1/af3_o1_in" "$MC1/af3_o1_out" "$AF3_W"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_bench.py" score_af3_dir \
    --designs-tsv "$MC1/designs.tsv" \
    --af3-dir "$MC1/af3_o1_out" \
    --design-dir "$MC1/s4_design_pdbs" \
    --n-pos 51 --glycoform A3G0F --cycle mc1 \
    --out-tsv "$MC1/o1_scored.tsv"
  rec_time "mc1_oracle1" "$s_iso" "$t0"
  date -u +%FT%TZ > "$MC1/.done_o1"
fi

# ---------------- Stage M5: Oracle 2 (Bare Unglycosylated Sushi4 Counter-Screen) ----------------
if [ ! -f "$MC1/.done_o2" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_mc1.py" mc1_prep_oracle2 --run "$RUN" --top-per-arm 40
  n_o2=$(ls "$MC1/af3_o2_bare_in/"*.json 2>/dev/null | wc -l || true)
  check_gpu
  log "Stage M5: Oracle-2 bare Sushi4 AF3 ($n_o2 designs, AF3_W=$AF3_W)"
  bash "$H/scripts/design/run_af3_parallel.sh" "$MC1/af3_o2_bare_in" "$MC1/af3_o2_bare_out" "$AF3_W"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_bench.py" score_af3_dir \
    --designs-tsv "$MC1/o2_selected.tsv" \
    --af3-dir "$MC1/af3_o2_bare_out" \
    --n-pos 51 --glycoform A3G0F --bare --cycle mc1 \
    --out-tsv "$MC1/o2_bare_scored.tsv"
  rec_time "mc1_oracle2" "$s_iso" "$t0"
  date -u +%FT%TZ > "$MC1/.done_o2"
fi

# ---------------- Stage M6: Oracle 4 Breadth + Boltz-2 Cross-Oracle + ReGlyco Outer-Arm Clash ----------------
if [ ! -f "$MC1/.done_o34_reglyco" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage M6: prep top 16 -> Oracle 4 ({A1G0F,A3G0F,A4G2F,A3G0}) + Boltz-2 (top 12) + ReGlyco clash check"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_mc1.py" mc1_prep_o34_reglyco --run "$RUN" --top-k 16
  check_gpu
  bash "$H/scripts/design/run_af3_parallel.sh" "$MC1/af3_o4_breadth_in" "$MC1/af3_o4_breadth_out" "$AF3_W"
  check_gpu
  ( exec 9><DATA_ROOT>/tmp/gpu.lock && flock -s 9 && \
    $TS "$B2" predict "$MC1/boltz2_in" \
      --out_dir "$MC1/boltz2_out" \
      --cache "$B2_WEIGHTS" \
      --no_kernels \
      --devices 1 --accelerator gpu --diffusion_samples 1 --recycling_steps 3 \
      > "$MC1/boltz2.log" 2>&1 ) || \
    log "WARNING: Boltz-2 cross-oracle returned nonzero (see boltz2.log)"

  mkdir -p "$MC1/reglyco_out/work"
  COMPLEX_ARGS=()
  for p in "$MC1/reglyco_pdbs/"*.pdb; do
    [ -f "$p" ] || continue
    nm=$(basename "$p" .pdb)
    COMPLEX_ARGS+=(--complex "${nm}=${p}")
  done
  if [ "${#COMPLEX_ARGS[@]}" -gt 0 ]; then
    CUDA_VISIBLE_DEVICES="" $TS "$PYT" "$H/scripts/design/reglyco_score.py" \
      "${COMPLEX_ARGS[@]}" \
      --glycans "$GLYCANS_TSV" \
      --site A:624 \
      --frames 100 \
      --seeds 1 \
      --cache "$REGLYCO_CACHE" \
      --workdir "$MC1/reglyco_out/work" \
      --out "$MC1/reglyco_out/scores.tsv" \
      --jobs 6 \
      --threads 4 \
      --log "<DATA_ROOT>/logs/reglyco_mc1.log" || \
      log "WARNING: ReGlyco returned nonzero (see <DATA_ROOT>/logs/reglyco_mc1.log)"
  fi
  rec_time "mc1_o34_reglyco" "$s_iso" "$t0"
  date -u +%FT%TZ > "$MC1/.done_o34_reglyco"
fi

# ---------------- Stage M7: Final Mini-Cycle 1 Comparison Tables ----------------
if [ ! -f "$MC1/.done_report" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_mc1.py" mc1_report --run "$RUN"
  rec_time "mc1_report" "$s_iso" "$t0"
  date -u +%FT%TZ > "$MC1/.done_report"
fi

date -u +%FT%TZ > "$MC1/.done_mc1"
log "MINI-CYCLE 1 COMPLETE -> $MC1/mc1_arm_summary.tsv & $MC1/mc1_master.tsv"
