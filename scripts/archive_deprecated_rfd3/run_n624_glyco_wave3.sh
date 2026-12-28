#!/bin/bash
# Stage-2 Wave 3 (N624-G01): arm2-Native Balanced 1:1 Rim+Stem (Arm 3A) + bb05 Motif Scaffolding (Arm 3B)
# Evaluated directly in 215-aa arm2 AF3 (n_pos=189) + GPU tmol 0.2.0 (n_pos=189) + SC + ipSAE_min + decoys.
# Defaults to DRY_RUN=1 (6 Arm 3A + 6 Arm 3B = 12 BBs -> ~15-20 min on 1x A100).
# Resumable (.done_<stage>), polite single-GPU guard (ALLOW_FOREIGN_MAX_MIB=2000), TZ=UTC.
set -euo pipefail
export TZ=UTC CUDA_VISIBLE_DEVICES=0 TMPDIR=<DATA_ROOT>/tmp
export HF_HOME=<DATA_ROOT>/hf_cache HF_ENDPOINT=https://hf-mirror.com
export DATA_PATH=<DATA_ROOT>/pd/weights/rfd4_proteina/data_path
export FOUNDRY_CHECKPOINT_DIRS=<DATA_ROOT>/pd/weights/rfd3
export ALLOW_BIOTITE_CCD=True

RUN=${RUN:-<DATA_ROOT>/pd/runs/2026-11-24_N624_glyco_bench}
DRY_RUN=${DRY_RUN:-1}
if [ "$DRY_RUN" = "1" ]; then
  W3=${W3:-$RUN/wave3_dryrun}
  N_ARM3A=${N_ARM3A:-6}
  N_ARM3B_C25=${N_ARM3B_C25:-2}
  N_ARM3B_H26=${N_ARM3B_H26:-2}
  N_ARM3B_RFD4=${N_ARM3B_RFD4:-2}
  O2_TOTAL_K=${O2_TOTAL_K:-16}
  O2_MIN_PER_ARM=${O2_MIN_PER_ARM:-6}
  TOP_EVAL_K=${TOP_EVAL_K:-8}
else
  W3=${W3:-$RUN/wave3}
  N_ARM3A=${N_ARM3A:-24}
  N_ARM3B_C25=${N_ARM3B_C25:-12}
  N_ARM3B_H26=${N_ARM3B_H26:-12}
  N_ARM3B_RFD4=${N_ARM3B_RFD4:-0}
  O2_TOTAL_K=${O2_TOTAL_K:-40}
  O2_MIN_PER_ARM=${O2_MIN_PER_ARM:-15}
  TOP_EVAL_K=${TOP_EVAL_K:-12}
fi

AF3_W=${AF3_W:-2}
TS=${TS:-taskset -c 16-47,112-143}
export TS
ALLOW_FOREIGN_MAX_MIB=${ALLOW_FOREIGN_MAX_MIB:-2000}
RUN_REGLYCO=${RUN_REGLYCO:-1}

H=<DATA_ROOT>/protein-design
M=<DATA_ROOT>/miniforge3/envs
PYR=$M/rfd4/bin/python
PYT=$M/torch/bin/python
RFD3=$M/rfd3/bin/rfd3
RFD4_DIR=<DATA_ROOT>/pd/tools/rfd4_proteina
RFD3_CKPT=<DATA_ROOT>/pd/weights/rfd3/rfd3_latest.ckpt
GLYCANS_TSV=<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/glycans.tsv
REGLYCO_CACHE=<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/cache

BB05_CIF=${BB05_CIF:-$RUN/mc2/track2a/p2/af3_glyco_out/b_a3g0f_stem_fuc_bb05_s2_2_p1_lmpnn2_p2_lmpnn2/b_a3g0f_stem_fuc_bb05_s2_2_p1_lmpnn2_p2_lmpnn2_model.cif}
ARM2_CIF=${ARM2_CIF:-$RUN/targets/af3_out/arm2_a3g0f/arm2_a3g0f_model.cif}

mkdir -p "$W3" <DATA_ROOT>/logs <DATA_ROOT>/tmp
TIMINGS="$W3/timings.tsv"
if [ ! -f "$TIMINGS" ]; then
  printf "stage\tstart_utc\tend_utc\telapsed_sec\n" > "$TIMINGS"
fi

log() { echo "[$(date -u +%FT%TZ)] [wave3] $*"; }
record_timing() {
  local stg="$1" t0_utc="$2" t0_ep="$3"
  local t1_utc t1_ep dt
  t1_utc=$(date -u +%FT%TZ)
  t1_ep=$(date -u +%s)
  dt=$((t1_ep - t0_ep))
  printf "%s\t%s\t%s\t%d\n" "$stg" "$t0_utc" "$t1_utc" "$dt" >> "$TIMINGS"
}

check_gpu() {
  local foreign
  foreign=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | \
    awk -v me="$(id -u)" '{gsub(/ /,""); split($0,a,","); pid=a[1]; mem=a[2];
      cmd="stat -c %u /proc/"pid" 2>/dev/null"; cmd | getline uid; close(cmd);
      if (uid != "" && uid != me) s += mem} END {print s+0}')
  if [ "$foreign" -gt "$ALLOW_FOREIGN_MAX_MIB" ]; then
    log "GPU busy by foreign user (${foreign} MiB > ${ALLOW_FOREIGN_MAX_MIB} MiB); aborting politely."
    exit 75
  fi
}

# ---------------- Stage 0: Prep Arm 3A balanced CIF + Arm 3B grafted bb05 CIFs & specs ----------------
if [ ! -f "$W3/.done_prep" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  log "Stage 0: Preparing Arm 3A balanced ~1:1 RFD4 CIF & Arm 3B bb05 holo-grafted motif CIFs"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave3.py" wave3_prep \
    --run "$RUN" --out-dir "$W3" --arm2-cif "$ARM2_CIF" --bb05-cif "$BB05_CIF"
  date -u +%FT%TZ > "$W3/.done_prep"
  record_timing "prep" "$t0_u" "$t0_e"
fi

# ---------------- Stage 1: Arm 3A RFD4 Balanced Beam (6 unique BBs in DRY_RUN) ----------------
if [ ! -f "$W3/.done_arm3a_rfd4" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  log "Stage 1: Arm 3A RFD4 balanced 1:1 sm_binder_hbond_search ($N_ARM3A replicates, high/midpeak)"
  check_gpu
  ( cd "$RFD4_DIR" && exec 9><DATA_ROOT>/tmp/gpu.lock && flock -s 9 && \
    $TS "$M/rfd4/bin/rfd4-generate" \
      inference_experiment=sm_binder_hbond_search \
      inputs="$W3/arm3a_rfd4_beam/arm2_a3g0f_balanced.cif" \
      num_replicates="$N_ARM3A" batch_size="$N_ARM3A" seed=801 \
      run_name_="w3a_bal_beam" \
      out_dir="$W3/arm3a_rfd4_beam/out" \
      recycle_strategy=high/midpeak \
      compile_lengths=null > "$W3/arm3a_rfd4_beam/gen.log" 2>&1 )
  date -u +%FT%TZ > "$W3/.done_arm3a_rfd4"
  record_timing "arm3a_rfd4_beam" "$t0_u" "$t0_e"
fi

# ---------------- Stage 2: Arm 3B Experimental RFD4 Motif (2 BBs -> clean fallback to RFD3) ----------------
RFD4_M_STATUS_FILE="$W3/arm3b_motif/.arm3b_rfd4_status"
if [ ! -f "$W3/.done_arm3b_rfd4_try" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  prep_st=$(cat "$W3/arm3b_motif/.rfd4_motif_prep_status" 2>/dev/null || echo "FALLBACK_RFD3")
  if [ "$N_ARM3B_RFD4" -gt 0 ] && [ "$prep_st" = "OK" ] && [ -f "$W3/arm3b_motif/arm2_bb05_c25_66_rfd4.cif" ]; then
    log "Stage 2: Arm 3B RFD4 motif scaffolding test ($N_ARM3B_RFD4 BBs on B25-66)"
    check_gpu
    rm -rf "$W3/arm3b_motif/rfd4_out"
    if ( cd "$RFD4_DIR" && exec 9><DATA_ROOT>/tmp/gpu.lock && flock -s 9 && \
         $TS "$M/rfd4/bin/rfd4-generate" \
           inputs="$W3/arm3b_motif/arm2_bb05_c25_66_rfd4.cif" \
           num_replicates="$N_ARM3B_RFD4" batch_size="$N_ARM3B_RFD4" seed=851 \
           run_name_="w3b_rfd4_motif" \
           out_dir="$W3/arm3b_motif/rfd4_out" \
           recycle_strategy=high/midpeak compile_lengths=null '~metrics' \
           > "$W3/arm3b_motif/rfd4_gen.log" 2>&1 ) && \
       [ "$(find "$W3/arm3b_motif/rfd4_out/inference_samples" -name '*_generated.cif' 2>/dev/null | wc -l)" -ge "$N_ARM3B_RFD4" ]; then
      echo "RFD4_MOTIF_OK" > "$RFD4_M_STATUS_FILE"
      log "  Arm 3B RFD4 motif scaffolding SUCCEEDED ($N_ARM3B_RFD4 BBs)."
    else
      echo "FALLBACK_RFD3" > "$RFD4_M_STATUS_FILE"
      log "  Arm 3B RFD4 motif scaffolding failed (see rfd4_gen.log) -> auto-routing +$N_ARM3B_RFD4 BBs to RFD3."
    fi
  else
    echo "FALLBACK_RFD3" > "$RFD4_M_STATUS_FILE"
    log "Stage 2: Arm 3B RFD4 motif skipped/prep fallback ($prep_st) -> auto-routing +$N_ARM3B_RFD4 BBs to RFD3."
  fi
  date -u +%FT%TZ > "$W3/.done_arm3b_rfd4_try"
  record_timing "arm3b_rfd4_try" "$t0_u" "$t0_e"
fi

# ---------------- Stage 3: Arm 3B RFD3 Motif Scaffolding (bb05_c25_66 & bb05_h26_43) ----------------
if [ ! -f "$W3/.done_arm3b_rfd3" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  r4_st=$(cat "$RFD4_M_STATUS_FILE" 2>/dev/null || echo "FALLBACK_RFD3")
  r3_batch="$N_ARM3B_C25"
  if [ "$N_ARM3B_H26" -gt "$r3_batch" ]; then
    r3_batch="$N_ARM3B_H26"
  fi
  if [ "$r4_st" != "RFD4_MOTIF_OK" ] && [ "$N_ARM3B_RFD4" -gt 0 ]; then
    r3_batch=$((r3_batch + (N_ARM3B_RFD4 + 1) / 2))
  fi
  log "Stage 3: Arm 3B RFD3 motif scaffolding (diffusion_batch_size=$r3_batch per spec [bb05_c25_66, bb05_h26_43], rfd4_status=$r4_st)"
  check_gpu
  ( exec 9><DATA_ROOT>/tmp/gpu.lock && flock -s 9 && \
    $TS "$RFD3" design \
      inputs="$W3/arm3b_motif/arm3b_rfd3_specs.json" \
      out_dir="$W3/arm3b_motif/rfd3_out" \
      ckpt_path="$RFD3_CKPT" \
      diffusion_batch_size="$r3_batch" n_batches=1 \
      inference_sampler.use_classifier_free_guidance=True \
      inference_sampler.cfg_scale=2.0 \
      inference_sampler.num_timesteps=200 \
      inference_sampler.step_scale=1.5 \
      inference_sampler.gamma_0=0.6 \
      > "$W3/arm3b_motif/rfd3_gen.log" 2>&1 )
  date -u +%FT%TZ > "$W3/.done_arm3b_rfd3"
  record_timing "arm3b_rfd3" "$t0_u" "$t0_e"
fi

# ---------------- Stage 4: Seq Design (motif_fixed + full + SolMPNN + N:-2.5) + Direct 215-aa arm2 O1 AF3 ----------------
if [ ! -f "$W3/.done_seq_o1" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  log "Stage 4: Wave 3 Sequence Design + Direct 215-aa arm2 + A3G0F O1 AF3 (n_pos=189)"
  check_gpu
  OMP_NUM_THREADS=2 $TS "$PYR" "$H/scripts/design/n624_glyco_wave3.py" wave3_seq_design \
    --run "$RUN" --out-dir "$W3" \
    --n-arm3a "$N_ARM3A" --n-arm3b-c25 "$N_ARM3B_C25" --n-arm3b-h26 "$N_ARM3B_H26" --n-arm3b-rfd4 "$N_ARM3B_RFD4"
  check_gpu
  bash "$H/scripts/design/run_af3_parallel.sh" "$W3/af3_o1_in" "$W3/af3_o1_out" "$AF3_W"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave3.py" wave3_score_arm2 \
    --designs-tsv "$W3/designs_wave3.tsv" --af3-dir "$W3/af3_o1_out" --out-tsv "$W3/o1_arm2_scored.tsv"
  date -u +%FT%TZ > "$W3/.done_seq_o1"
  record_timing "seq_o1_arm2" "$t0_u" "$t0_e"
fi

# ---------------- Stage 5: Top 16 (>=6/arm) Direct 215-aa arm2 Bare O2 AF3 ----------------
if [ ! -f "$W3/.done_o2" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  log "Stage 5: Top $O2_TOTAL_K (>=$O2_MIN_PER_ARM/arm) 215-aa arm2 bare O2 AF3"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave3.py" wave3_prep_o2 \
    --run "$RUN" --o1-tsv "$W3/o1_arm2_scored.tsv" --o2-in-dir "$W3/af3_o2_bare_in" \
    --out-tsv "$W3/o2_selected.tsv" --total-k "$O2_TOTAL_K" --min-per-arm "$O2_MIN_PER_ARM"
  check_gpu
  bash "$H/scripts/design/run_af3_parallel.sh" "$W3/af3_o2_bare_in" "$W3/af3_o2_bare_out" "$AF3_W"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave3.py" wave3_score_arm2 \
    --designs-tsv "$W3/o2_selected.tsv" --af3-dir "$W3/af3_o2_bare_out" --bare --out-tsv "$W3/o2_arm2_bare_scored.tsv"
  date -u +%FT%TZ > "$W3/.done_o2"
  record_timing "o2_arm2_bare" "$t0_u" "$t0_e"
fi

# ---------------- Stage 6: Top 8 GPU tmol 0.2.0 (n_pos=189) + SC + Monomer + N523/N767 Decoys + ReGlyco ----------------
if [ ! -f "$W3/.done_top_eval" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  log "Stage 6: Top $TOP_EVAL_K tmol 0.2.0 (n_pos=189) + SC + Monomer + N523/N767 decoys + ReGlyco"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave3.py" wave3_prep_top_eval \
    --out-dir "$W3" --o1-tsv "$W3/o1_arm2_scored.tsv" --o2-tsv "$W3/o2_arm2_bare_scored.tsv" \
    --o1-dir "$W3/af3_o1_out" --top-k "$TOP_EVAL_K"

  if [ -s "$W3/top_eval.tsv" ] && [ "$(wc -l < "$W3/top_eval.tsv")" -gt 1 ]; then
    if [ ! -f "$W3/.done_tmol" ]; then
      check_gpu
      ( exec 9><DATA_ROOT>/tmp/gpu.lock && flock -s 9 && \
        $TS "$PYR" "$H/scripts/design/n624_glyco_mc2.py" mc2_tmol_relax_score \
          --designs-tsv "$W3/top_eval.tsv" --o1-dir "$W3/af3_o1_out" --o2-dir "$W3/af3_o2_bare_out" \
          --rel-dir "$W3/tmol_relaxed" --n-pos 189 --out-tsv "$W3/tmol_scored.tsv" )
      date -u +%FT%TZ > "$W3/.done_tmol"
    fi
    if [ ! -f "$W3/.done_mono_decoy" ]; then
      check_gpu
      bash "$H/scripts/design/run_af3_parallel.sh" "$W3/af3_mono_in" "$W3/af3_mono_out" "$AF3_W"
      bash "$H/scripts/design/run_af3_parallel.sh" "$W3/af3_decoy_in" "$W3/af3_decoy_out" "$AF3_W"
      date -u +%FT%TZ > "$W3/.done_mono_decoy"
    fi
    if [ "$RUN_REGLYCO" = "1" ] && [ ! -f "$W3/.done_reglyco" ]; then
      mkdir -p "$W3/reglyco_out/work"
      cargs=()
      for p in "$W3/reglyco_pdbs/"*.pdb; do
        [ -f "$p" ] || continue
        cargs+=(--complex "$(basename "$p" .pdb)=$p")
      done
      if [ "${#cargs[@]}" -gt 0 ]; then
        CUDA_VISIBLE_DEVICES="" $TS "$PYT" "$H/scripts/design/reglyco_score.py" \
          "${cargs[@]}" --glycans "$GLYCANS_TSV" --site A:624 \
          --frames 100 --seeds 1 --cache "$REGLYCO_CACHE" \
          --workdir "$W3/reglyco_out/work" --out "$W3/reglyco_out/scores.tsv" --jobs 6
      fi
      date -u +%FT%TZ > "$W3/.done_reglyco"
    fi
  fi

  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave3.py" wave3_report \
    --out-dir "$W3" --o1-tsv "$W3/o1_arm2_scored.tsv" --o2-tsv "$W3/o2_arm2_bare_scored.tsv" \
    --relax-tsv "$W3/tmol_scored.tsv" --o1-dir "$W3/af3_o1_out" --out-tsv "$W3/wave3_master.tsv"
  date -u +%FT%TZ > "$W3/.done_top_eval"
  record_timing "top_eval_report" "$t0_u" "$t0_e"
fi

if [ "$DRY_RUN" = "1" ]; then
  log "DRY_RUN=1 Wave 3 complete -> $W3/wave3_master.tsv (NEEDS_APPROVAL before scale-up)."
else
  log "Wave 3 full run complete -> $W3/wave3_master.tsv."
fi
