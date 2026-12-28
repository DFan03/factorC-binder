#!/bin/bash
# Run-2 (N624-G01 MC2): Track 2A (4 MC1 leads baseline + 2-cycle AF3<->LigandMPNN polish + tmol/SC/O4/O5/ReGlyco)
# + Track 2B (50 RFD4 [25 high/midpeak plain + 25 high/midpeak step-30 beam] + 10 RFD3 = 60 BBs -> O1/O2 ->
# ΔipTM>=+0.15 funnel -> 2-cycle polish -> tmol/SC/O4/O5/ReGlyco).
# Scope (2026-11-24 user decision): BoltzGen & Boltz-2 discarded from Run 2; Chai-1 optional finalist only.
# Resumable (.done_<stage>), polite single-GPU guard (ALLOW_FOREIGN_MAX_MIB=2000), TZ=UTC.
set -euo pipefail
export TZ=UTC CUDA_VISIBLE_DEVICES=0 TMPDIR=<DATA_ROOT>/tmp
export HF_HOME=<DATA_ROOT>/hf_cache HF_ENDPOINT=https://hf-mirror.com
export DATA_PATH=<DATA_ROOT>/pd/weights/rfd4_proteina/data_path
export FOUNDRY_CHECKPOINT_DIRS=<DATA_ROOT>/pd/weights/rfd3
export ALLOW_BIOTITE_CCD=True

RUN=${RUN:-<DATA_ROOT>/pd/runs/2026-11-24_N624_glyco_bench}
MC2="$RUN/mc2"
TRACK=${TRACK:-all}          # 2a | 2b | 2b_rescue | all
DRY_RUN=${DRY_RUN:-0}        # 1 = smoke-test only (composite prep + RFD4 beam-search 1-BB check)
AF3_W=${AF3_W:-2}
TS=${TS:-taskset -c 16-47,112-143}
export TS
ALLOW_FOREIGN_MAX_MIB=${ALLOW_FOREIGN_MAX_MIB:-2000}

H=<DATA_ROOT>/protein-design
M=<DATA_ROOT>/miniforge3/envs
PYR=$M/rfd4/bin/python
PYT=$M/torch/bin/python
RFD3=$M/rfd3/bin/rfd3
RFD4_DIR=<DATA_ROOT>/pd/tools/rfd4_proteina
RFD3_CKPT=<DATA_ROOT>/pd/weights/rfd3/rfd3_latest.ckpt
GLYCANS_TSV=<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/glycans.tsv
REGLYCO_CACHE=<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/cache

mkdir -p "$MC2" <DATA_ROOT>/logs <DATA_ROOT>/tmp
log() { echo "[$(date -u +%FT%TZ)] [mc2] $*"; }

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

run_o45_reglyco_and_relax() {
  local work_dir="$1"
  local designs_tsv="$2"
  local o1_dir="$3"
  local o2_dir="$4"
  local o1_tsv="$5"
  local o2_tsv="$6"
  local track_tag="$7"
  local out_master="$8"

  mkdir -p "$work_dir"
  if [ ! -s "$designs_tsv" ] || [ "$(wc -l < "$designs_tsv")" -le 1 ]; then
    log "  No candidates in $designs_tsv -> writing empty $out_master"
    return 0
  fi

  # 1) GPU tmol 0.2.0 relax (param_db=ctx.parameter_database) + Python SC + ΔE_tmol + post-relax stereo
  if [ ! -f "$work_dir/.done_tmol" ]; then
    check_gpu
    log "  tmol 0.2.0 glycan+bare relax & Python SC -> $work_dir/tmol_scored.tsv"
    ( exec 9><DATA_ROOT>/tmp/gpu.lock && flock -s 9 && \
      $TS "$PYR" "$H/scripts/design/n624_glyco_mc2.py" mc2_tmol_relax_score \
        --designs-tsv "$designs_tsv" --o1-dir "$o1_dir" --o2-dir "$o2_dir" \
        --rel-dir "$work_dir/tmol_relaxed" --out-tsv "$work_dir/tmol_scored.tsv" )
    date -u +%FT%TZ > "$work_dir/.done_tmol"
  fi

  # 2) Prep O4 breadth + O5 (mono, arm2, N523/N767 decoys, His6) + ReGlyco PDBs
  if [ ! -f "$work_dir/.done_prep_o45" ]; then
    CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_mc2.py" mc2_prep_o345 \
      --run "$RUN" --designs-tsv "$designs_tsv" --out-dir "$work_dir" --o1-dir "$o1_dir"
    date -u +%FT%TZ > "$work_dir/.done_prep_o45"
  fi

  # 3) Run AF3 for Oracle 4 breadth + Oracle 5 (mono, arm2, N523/N767 decoys, His6)
  if [ ! -f "$work_dir/.done_af3_o45" ]; then
    check_gpu
    bash "$H/scripts/design/run_af3_parallel.sh" "$work_dir/af3_o4_breadth_in" "$work_dir/af3_o4_breadth_out" "$AF3_W"
    bash "$H/scripts/design/run_af3_parallel.sh" "$work_dir/oracle5/af3_mono_in" "$work_dir/oracle5/af3_mono_out" "$AF3_W"
    bash "$H/scripts/design/run_af3_parallel.sh" "$work_dir/oracle5/af3_arm2_in" "$work_dir/oracle5/af3_arm2_out" "$AF3_W"
    bash "$H/scripts/design/run_af3_parallel.sh" "$work_dir/oracle5/af3_decoy_in" "$work_dir/oracle5/af3_decoy_out" "$AF3_W"
    bash "$H/scripts/design/run_af3_parallel.sh" "$work_dir/oracle5/af3_histag_in" "$work_dir/oracle5/af3_histag_out" "$AF3_W"
    date -u +%FT%TZ > "$work_dir/.done_af3_o45"
  fi

  # 4) Run ReGlyco MD outer-arm clash check (un-inverted rule evaluated in mc2_report)
  if [ ! -f "$work_dir/.done_reglyco" ]; then
    mkdir -p "$work_dir/reglyco_out/work"
    local cargs=()
    for p in "$work_dir/reglyco_pdbs/"*.pdb; do
      [ -f "$p" ] || continue
      cargs+=(--complex "$(basename "$p" .pdb)=$p")
    done
    if [ "${#cargs[@]}" -gt 0 ]; then
      CUDA_VISIBLE_DEVICES="" $TS "$PYT" "$H/scripts/design/reglyco_score.py" \
        "${cargs[@]}" --glycans "$GLYCANS_TSV" --site A:624 \
        --frames 100 --seeds 1 --cache "$REGLYCO_CACHE" \
        --workdir "$work_dir/reglyco_out/work" --out "$work_dir/reglyco_out/scores.tsv" --jobs 6
    fi
    date -u +%FT%TZ > "$work_dir/.done_reglyco"
  fi

  # 5) Aggregate full master report with Tier-1 / Tier-2 gates
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_mc2.py" mc2_report \
    --work-dir "$work_dir" --o1-tsv "$o1_tsv" --o2-tsv "$o2_tsv" \
    --relax-tsv "$work_dir/tmol_scored.tsv" --designs-tsv "$designs_tsv" \
    --o1-dir "$o1_dir" --track "$track_tag" --out-tsv "$out_master"
}

run_polish_cycle() {
  local seeds_tsv="$1"
  local out_dir="$2"
  local tag="$3"
  local track_tag="$4"
  local funnel_tsv="$5"
  local require_clash="${6:-0}"
  local delta_min="${7:-0.15}"
  local max_af3_hv="${8:-0}"
  local max_boltz_hv="${9:-0}"
  local min_gly_c45="${10:-0}"

  mkdir -p "$out_dir"
  if [ ! -s "$seeds_tsv" ] || [ "$(wc -l < "$seeds_tsv")" -le 1 ]; then
    log "  run_polish_cycle ($tag): no seeds in $seeds_tsv; skipping."
    return 0
  fi
  if [ ! -f "$out_dir/.done_polish" ]; then
    check_gpu
    OMP_NUM_THREADS=2 $TS "$PYR" "$H/scripts/design/n624_glyco_mc2.py" run2_polish \
      --run "$RUN" --seeds-tsv "$seeds_tsv" --out-dir "$out_dir" --tag "$tag" --track "$track_tag" --seqs-per-mode 2
    check_gpu
    bash "$H/scripts/design/run_af3_parallel.sh" "$out_dir/af3_glyco_in" "$out_dir/af3_glyco_out" "$AF3_W"
    bash "$H/scripts/design/run_af3_parallel.sh" "$out_dir/af3_bare_in" "$out_dir/af3_bare_out" "$AF3_W"
    CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_bench.py" score_af3_dir \
      --designs-tsv "$out_dir/polished_designs.tsv" --af3-dir "$out_dir/af3_glyco_out" \
      --design-dir "$out_dir/seed_pdbs" --n-pos 51 --glycoform A3G0F --cycle "mc2_${tag}" --out-tsv "$out_dir/o1_scored.tsv"
    CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_bench.py" score_af3_dir \
      --designs-tsv "$out_dir/polished_designs.tsv" --af3-dir "$out_dir/af3_bare_out" \
      --n-pos 51 --glycoform A3G0F --bare --cycle "mc2_${tag}" --out-tsv "$out_dir/o2_bare_scored.tsv"
    local clash_flag=()
    if [ "$require_clash" = "1" ]; then
      clash_flag=(--require-intact-clash-ok --max-af3-hv25 "$max_af3_hv" --max-boltz-hv25 "$max_boltz_hv")
    fi
    CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_mc2.py" mc2_select_funnel \
      --o1-tsv "$out_dir/o1_scored.tsv" --o2-tsv "$out_dir/o2_bare_scored.tsv" \
      --designs-tsv "$out_dir/polished_designs.tsv" --o1-dir "$out_dir/af3_glyco_out" \
      --delta-min "$delta_min" --min-glycan-c45 "$min_gly_c45" --top-k 8 \
      ${clash_flag[@]+"${clash_flag[@]}"} --out-tsv "$funnel_tsv"
    date -u +%FT%TZ > "$out_dir/.done_polish"
  fi
}

# ---------------- Stage 0: Prep Track 2B Composite Inputs (50 RFD4 + 10 RFD3; zero BoltzGen) ----------------
if [ ! -f "$MC2/.done_prep_2b" ]; then
  log "Stage 0: Building Track 2B composite-epitope inputs (50 RFD4 + 10 RFD3; zero BoltzGen)"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_mc2.py" mc2_prep_2b --run "$RUN"
  date -u +%FT%TZ > "$MC2/.done_prep_2b"
fi

# ---------------- Stage 0b: RFD4 Beam-Search Smoke Test (Shipped sm_binder_hbond_search Preset) ----------------
BEAM_OK_FILE="$MC2/.rfd4_beam_ok"
if [ ! -f "$BEAM_OK_FILE" ]; then
  log "Stage 0b: RFD4 sm_binder_hbond_search 2-BB smoke test on covalent A3G0F (recycle_strategy=high/midpeak)"
  check_gpu
  rm -rf "$MC2/armA_rfd4_beam/smoke_test"
  if ( cd "$RFD4_DIR" && exec 9><DATA_ROOT>/tmp/gpu.lock && flock -s 9 && \
       $TS "$M/rfd4/bin/rfd4-generate" \
         inference_experiment=sm_binder_hbond_search \
         inputs="$MC2/armA_rfd4_beam/arm2_a3g0f_stem_fuc_composite.cif" \
         num_replicates=2 batch_size=2 seed=701 \
         run_name_="mc2_beam_smoke" \
         out_dir="$MC2/armA_rfd4_beam/smoke_test" \
         recycle_strategy=high/midpeak \
         compile_lengths=null > "$MC2/armA_rfd4_beam/smoke.log" 2>&1 ) && \
     [ "$(find "$MC2/armA_rfd4_beam/smoke_test/inference_samples" -name '*_generated.cif' 2>/dev/null | wc -l)" -ge 2 ]; then
    echo "BEAM_OK" > "$BEAM_OK_FILE"
    log "  Beam-search 2-BB smoke test PASSED (covalent glycan OK)."
  else
    echo "FALLBACK_PLAIN" > "$BEAM_OK_FILE"
    log "  WARNING: RFD4 v0.0.3 sm_binder_hbond_search hit error/NaN on covalent glycan (see smoke.log) -> clean fallback to high/midpeak plain."
  fi
fi

if [ "$DRY_RUN" = "1" ]; then
  log "DRY_RUN=1 complete (composite prep + beam-search smoke=$(cat "$BEAM_OK_FILE")). Stopping for NEEDS_APPROVAL."
  exit 0
fi

# ---------------- Track 2A: Baseline + 2-Cycle Polish (p1 -> p2) + tmol/SC/O4/O5/ReGlyco ----------------
if [ "$TRACK" = "2a" ] || [ "$TRACK" = "all" ]; then
  T2A="$MC2/track2a"
  mkdir -p "$T2A"
  if [ ! -f "$T2A/.done_seeds" ]; then
    CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_mc2.py" mc2_prep_2a_seeds --run "$RUN" --out-tsv "$T2A/seeds_base.tsv"
    date -u +%FT%TZ > "$T2A/.done_seeds"
  fi
  if [ ! -f "$T2A/.done_baseline" ]; then
    log "Track 2A Baseline: tmol/SC + O4 + O5 + ReGlyco on 4 MC1 leads"
    run_o45_reglyco_and_relax \
      "$T2A/baseline" "$T2A/seeds_base.tsv" \
      "$RUN/mc1/af3_o1_out" "$RUN/mc1/af3_o2_bare_out" \
      "$RUN/mc1/o1_scored.tsv" "$RUN/mc1/o2_bare_scored.tsv" \
      "track2a_base" "$T2A/track2a_baseline_master.tsv"
    date -u +%FT%TZ > "$T2A/.done_baseline"
  fi

  log "Track 2A Cycle 2a (p1) & Cycle 2b (p2) AF3 <-> LigandMPNN polish"
  run_polish_cycle "$T2A/seeds_base.tsv" "$T2A/p1" "p1" "track2a" "$T2A/p1/funnel_p1.tsv"
  run_polish_cycle "$T2A/p1/funnel_p1.tsv" "$T2A/p2" "p2" "track2a" "$T2A/p2/funnel_p2.tsv"

  if [ ! -f "$T2A/.done_final" ]; then
    log "Track 2A Finalist Validation: tmol/SC + O4 + O5 + ReGlyco -> track2a_master.tsv"
    if [ -s "$T2A/p2/funnel_p2.tsv" ] && [ "$(wc -l < "$T2A/p2/funnel_p2.tsv")" -gt 1 ]; then
      run_o45_reglyco_and_relax \
        "$T2A/final" "$T2A/p2/funnel_p2.tsv" \
        "$T2A/p2/af3_glyco_out" "$T2A/p2/af3_bare_out" \
        "$T2A/p2/o1_scored.tsv" "$T2A/p2/o2_bare_scored.tsv" \
        "track2a" "$T2A/track2a_master.tsv"
    elif [ -s "$T2A/p1/funnel_p1.tsv" ] && [ "$(wc -l < "$T2A/p1/funnel_p1.tsv")" -gt 1 ]; then
      run_o45_reglyco_and_relax \
        "$T2A/final" "$T2A/p1/funnel_p1.tsv" \
        "$T2A/p1/af3_glyco_out" "$T2A/p1/af3_bare_out" \
        "$T2A/p1/o1_scored.tsv" "$T2A/p1/o2_bare_scored.tsv" \
        "track2a" "$T2A/track2a_master.tsv"
    fi
    date -u +%FT%TZ > "$T2A/.done_final"
  fi
fi

# ---------------- Track 2B: Fresh Composite Campaign (50 RFD4 + 10 RFD3 -> O1/O2 -> Funnel -> Polish -> O4/O5) ----------------
if [ "$TRACK" = "2b" ] || [ "$TRACK" = "all" ]; then
  if [ ! -f "$MC2/.done_rfd4_plain" ]; then
    log "Track 2B: RFD4 plain high/midpeak (25 BBs = 7 + 6 + 6 + 6 across 4 conditions)"
    seed=401
    for spec in a3g0f_stem_fuc:7 a3g0f_stem_nofuc:6 a4g2f_stem_fuc:6 a4g2f_stem_nofuc:6; do
      key="${spec%%:*}"; nrep="${spec##*:}"
      outd="$MC2/armA_rfd4_plain/out_${key}"
      if [ ! -f "$MC2/armA_rfd4_plain/.done_${key}" ]; then
        check_gpu
        ( cd "$RFD4_DIR" && exec 9><DATA_ROOT>/tmp/gpu.lock && flock -s 9 && \
          $TS "$M/rfd4/bin/rfd4-generate" \
            inputs="$MC2/armA_rfd4_plain/arm2_${key}_composite.cif" \
            num_replicates=$nrep batch_size=$nrep seed=$seed \
            run_name_="mc2_plain_${key}" out_dir="$outd" \
            recycle_strategy=high/midpeak compile_lengths=null '~metrics' \
            > "$MC2/armA_rfd4_plain/gen_${key}.log" 2>&1 )
        date -u +%FT%TZ > "$MC2/armA_rfd4_plain/.done_${key}"
      fi
      seed=$((seed + 10))
    done
    date -u +%FT%TZ > "$MC2/.done_rfd4_plain"
  fi

  if [ ! -f "$MC2/.done_rfd4_beam" ]; then
    mode=$(cat "$BEAM_OK_FILE")
    log "Track 2B: RFD4 beam arm (25 BBs = 7 + 6 + 6 + 6, mode=$mode)"
    seed=501
    for spec in a3g0f_stem_fuc:7 a3g0f_stem_nofuc:6 a4g2f_stem_fuc:6 a4g2f_stem_nofuc:6; do
      key="${spec%%:*}"; nrep="${spec##*:}"
      outd="$MC2/armA_rfd4_beam/out_${key}"
      if [ ! -f "$MC2/armA_rfd4_beam/.done_${key}" ]; then
        check_gpu
        if [ "$mode" = "BEAM_OK" ]; then
          ( cd "$RFD4_DIR" && exec 9><DATA_ROOT>/tmp/gpu.lock && flock -s 9 && \
            $TS "$M/rfd4/bin/rfd4-generate" \
              inference_experiment=sm_binder_hbond_search \
              inputs="$MC2/armA_rfd4_beam/arm2_${key}_composite.cif" \
              num_replicates=$nrep batch_size=$nrep seed=$seed \
              run_name_="mc2_beam_${key}" out_dir="$outd" \
              recycle_strategy=high/midpeak \
              compile_lengths=null > "$MC2/armA_rfd4_beam/gen_${key}.log" 2>&1 )
        else
          ( cd "$RFD4_DIR" && exec 9><DATA_ROOT>/tmp/gpu.lock && flock -s 9 && \
            $TS "$M/rfd4/bin/rfd4-generate" \
              inputs="$MC2/armA_rfd4_beam/arm2_${key}_composite.cif" \
              num_replicates=$nrep batch_size=$nrep seed=$seed \
              run_name_="mc2_beamfb_${key}" out_dir="$outd" \
              recycle_strategy=high/midpeak compile_lengths=null '~metrics' \
              > "$MC2/armA_rfd4_beam/gen_${key}.log" 2>&1 )
        fi
        date -u +%FT%TZ > "$MC2/armA_rfd4_beam/.done_${key}"
      fi
      seed=$((seed + 10))
    done
    date -u +%FT%TZ > "$MC2/.done_rfd4_beam"
  fi

  if [ ! -f "$MC2/.done_rfd3" ]; then
    log "Track 2B: RFD3 composite arm (10 BBs selected from 4 conditions x 3 BBs, CFG=2.0, .cif.gz native)"
    check_gpu
    ( exec 9><DATA_ROOT>/tmp/gpu.lock && flock -s 9 && \
      $TS "$RFD3" design \
        inputs="$MC2/armB_rfd3/mc2_rfd3_specs.json" \
        out_dir="$MC2/armB_rfd3/out" \
        ckpt_path="$RFD3_CKPT" \
        diffusion_batch_size=3 n_batches=1 \
        inference_sampler.use_classifier_free_guidance=True \
        inference_sampler.cfg_scale=2.0 \
        inference_sampler.num_timesteps=200 \
        inference_sampler.step_scale=1.5 \
        inference_sampler.gamma_0=0.6 \
        > "$MC2/armB_rfd3/rfd3_gen.log" 2>&1 )
    date -u +%FT%TZ > "$MC2/.done_rfd3"
  fi

  if [ ! -f "$MC2/.done_seq_o1_o2_2b" ]; then
    log "Track 2B: Cycle-1 seq (strict 0-Cys/0-Pro + packed/pocket-preserved S2) + O1 glyco + O2 bare AF3 + Δ>=0.15 funnel"
    check_gpu
    OMP_NUM_THREADS=2 $TS "$PYR" "$H/scripts/design/n624_glyco_mc2.py" mc2_seq_design_2b --run "$RUN"
    check_gpu
    bash "$H/scripts/design/run_af3_parallel.sh" "$MC2/af3_o1_in" "$MC2/af3_o1_out" "$AF3_W"
    CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_bench.py" score_af3_dir \
      --designs-tsv "$MC2/designs_2b.tsv" --af3-dir "$MC2/af3_o1_out" \
      --design-dir "$MC2/s4_design_pdbs" --n-pos 51 --glycoform A3G0F --cycle mc2 --out-tsv "$MC2/o1_scored.tsv"
    CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_mc2.py" mc2_prep_oracle2 \
      --run "$RUN" --o1-tsv "$MC2/o1_scored.tsv" --designs-tsv "$MC2/designs_2b.tsv" \
      --o2-in-dir "$MC2/af3_o2_bare_in" --out-tsv "$MC2/o2_selected.tsv" --top-per-arm 20
    check_gpu
    bash "$H/scripts/design/run_af3_parallel.sh" "$MC2/af3_o2_bare_in" "$MC2/af3_o2_bare_out" "$AF3_W"
    CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_bench.py" score_af3_dir \
      --designs-tsv "$MC2/o2_selected.tsv" --af3-dir "$MC2/af3_o2_bare_out" \
      --n-pos 51 --glycoform A3G0F --bare --cycle mc2 --out-tsv "$MC2/o2_bare_scored.tsv"
    CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_mc2.py" mc2_select_funnel \
      --o1-tsv "$MC2/o1_scored.tsv" --o2-tsv "$MC2/o2_bare_scored.tsv" \
      --designs-tsv "$MC2/designs_2b.tsv" --o1-dir "$MC2/af3_o1_out" \
      --delta-min 0.15 --top-k 12 --require-intact-clash-ok --out-tsv "$MC2/funnel_2b.tsv"
    date -u +%FT%TZ > "$MC2/.done_seq_o1_o2_2b"
  fi

  if [ ! -s "$MC2/funnel_2b.tsv" ] || [ "$(wc -l < "$MC2/funnel_2b.tsv")" -le 1 ]; then
    log "STOP_CHECK: 0 Track-2B Cycle-1 designs passed ΔipTM>=+0.15 AND intact_clash_ok==1 -> halting cleanly before polish!"
    exit 42
  fi

  log "Track 2B Cycle-2 Polish (p1 -> p2) on CTLD-clash-free ΔipTM>=+0.15 funnel winners"
  run_polish_cycle "$MC2/funnel_2b.tsv" "$MC2/p1" "2b_p1" "track2b" "$MC2/p1/funnel_p1.tsv" 1
  run_polish_cycle "$MC2/p1/funnel_p1.tsv" "$MC2/p2" "2b_p2" "track2b" "$MC2/p2/funnel_p2.tsv" 1

  if [ ! -f "$MC2/.done_final_2b" ]; then
    log "Track 2B Finalist Validation: tmol/SC + O4 + O5 + ReGlyco -> track2b_master.tsv"
    if [ -s "$MC2/p2/funnel_p2.tsv" ] && [ "$(wc -l < "$MC2/p2/funnel_p2.tsv")" -gt 1 ]; then
      run_o45_reglyco_and_relax \
        "$MC2/final_2b" "$MC2/p2/funnel_p2.tsv" \
        "$MC2/p2/af3_glyco_out" "$MC2/p2/af3_bare_out" \
        "$MC2/p2/o1_scored.tsv" "$MC2/p2/o2_bare_scored.tsv" \
        "track2b" "$MC2/track2b_master.tsv"
    elif [ -s "$MC2/p1/funnel_p1.tsv" ] && [ "$(wc -l < "$MC2/p1/funnel_p1.tsv")" -gt 1 ]; then
      run_o45_reglyco_and_relax \
        "$MC2/final_2b" "$MC2/p1/funnel_p1.tsv" \
        "$MC2/p1/af3_glyco_out" "$MC2/p1/af3_bare_out" \
        "$MC2/p1/o1_scored.tsv" "$MC2/p1/o2_bare_scored.tsv" \
        "track2b" "$MC2/track2b_master.tsv"
    else
      run_o45_reglyco_and_relax \
        "$MC2/final_2b" "$MC2/funnel_2b.tsv" \
        "$MC2/af3_o1_out" "$MC2/af3_o2_bare_out" \
        "$MC2/o1_scored.tsv" "$MC2/o2_bare_scored.tsv" \
        "track2b" "$MC2/track2b_master.tsv"
    fi
    date -u +%FT%TZ > "$MC2/.done_final_2b"
  fi
fi

# ---------------- Track 2B Rescue: Beta-Lectin Seq Rescue (ZERO Re-Diffusion!) -> Polish -> Strict O4/O5 ----------------
if [ "$TRACK" = "2b_rescue" ]; then
  R2B="$MC2/track2b_rescued"
  mkdir -p "$R2B"
  if [ ! -f "$R2B/.done_seq_o1_o2" ]; then
    log "Track 2B Rescue: Re-designing existing 60 BBs (unique beam seeds + HydroPatch<=5 + N:-2.5 sequon rescue) -> $R2B"
    check_gpu
    OMP_NUM_THREADS=2 $TS "$PYR" "$H/scripts/design/n624_glyco_mc2.py" mc2_seq_design_2b --run "$RUN" --out-sub track2b_rescued
    check_gpu
    bash "$H/scripts/design/run_af3_parallel.sh" "$R2B/af3_o1_in" "$R2B/af3_o1_out" "$AF3_W"
    CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_bench.py" score_af3_dir \
      --designs-tsv "$R2B/designs_2b.tsv" --af3-dir "$R2B/af3_o1_out" \
      --design-dir "$R2B/s4_design_pdbs" --n-pos 51 --glycoform A3G0F --cycle mc2_rescue --out-tsv "$R2B/o1_scored.tsv"
    CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_mc2.py" mc2_prep_oracle2 \
      --run "$RUN" --o1-tsv "$R2B/o1_scored.tsv" --designs-tsv "$R2B/designs_2b.tsv" \
      --o2-in-dir "$R2B/af3_o2_bare_in" --out-tsv "$R2B/o2_selected.tsv" --top-per-arm 30
    check_gpu
    bash "$H/scripts/design/run_af3_parallel.sh" "$R2B/af3_o2_bare_in" "$R2B/af3_o2_bare_out" "$AF3_W"
    CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_bench.py" score_af3_dir \
      --designs-tsv "$R2B/o2_selected.tsv" --af3-dir "$R2B/af3_o2_bare_out" \
      --n-pos 51 --glycoform A3G0F --bare --cycle mc2_rescue --out-tsv "$R2B/o2_bare_scored.tsv"
    CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_mc2.py" mc2_select_funnel \
      --o1-tsv "$R2B/o1_scored.tsv" --o2-tsv "$R2B/o2_bare_scored.tsv" \
      --designs-tsv "$R2B/designs_2b.tsv" --o1-dir "$R2B/af3_o1_out" \
      --delta-min 0.12 --min-glycan-c45 4 --max-af3-hv25 2 --max-boltz-hv25 5 \
      --require-intact-clash-ok --top-k 10 --out-tsv "$R2B/funnel_2b.tsv"
    date -u +%FT%TZ > "$R2B/.done_seq_o1_o2"
  fi

  if [ ! -s "$R2B/funnel_2b.tsv" ] || [ "$(wc -l < "$R2B/funnel_2b.tsv")" -le 1 ]; then
    log "STOP_CHECK: 0 Track-2B-Rescue Cycle-1 designs passed ΔipTM>=+0.12, glycan_c45>=4, ca38==0, af3_hv<=2, boltz_hv<=5 -> halting cleanly!"
    exit 42
  fi

  log "Track 2B Rescue Cycle-2 Polish (p1 -> p2) with Δ>=+0.15, glycan_c45>=4, ca38==0, af3_hv<=2, boltz_hv<=5"
  run_polish_cycle "$R2B/funnel_2b.tsv" "$R2B/p1" "2br_p1" "track2b_rescue" "$R2B/p1/funnel_p1.tsv" 1 0.15 2 5 4
  run_polish_cycle "$R2B/p1/funnel_p1.tsv" "$R2B/p2" "2br_p2" "track2b_rescue" "$R2B/p2/funnel_p2.tsv" 1 0.15 2 5 4

  if [ ! -f "$R2B/.done_final" ]; then
    log "Track 2B Rescue Finalist Validation (STRICT 0/0 Oracle 5 + tmol/SC + O4 + ReGlyco -> track2b_rescued_master.tsv)"
    if [ -s "$R2B/p2/funnel_p2.tsv" ] && [ "$(wc -l < "$R2B/p2/funnel_p2.tsv")" -gt 1 ]; then
      run_o45_reglyco_and_relax \
        "$R2B/final" "$R2B/p2/funnel_p2.tsv" \
        "$R2B/p2/af3_glyco_out" "$R2B/p2/af3_bare_out" \
        "$R2B/p2/o1_scored.tsv" "$R2B/p2/o2_bare_scored.tsv" \
        "track2b_rescue" "$R2B/track2b_rescued_master.tsv"
    elif [ -s "$R2B/p1/funnel_p1.tsv" ] && [ "$(wc -l < "$R2B/p1/funnel_p1.tsv")" -gt 1 ]; then
      run_o45_reglyco_and_relax \
        "$R2B/final" "$R2B/p1/funnel_p1.tsv" \
        "$R2B/p1/af3_glyco_out" "$R2B/p1/af3_bare_out" \
        "$R2B/p1/o1_scored.tsv" "$R2B/p1/o2_bare_scored.tsv" \
        "track2b_rescue" "$R2B/track2b_rescued_master.tsv"
    else
      run_o45_reglyco_and_relax \
        "$R2B/final" "$R2B/funnel_2b.tsv" \
        "$R2B/af3_o1_out" "$R2B/af3_o2_bare_out" \
        "$R2B/o1_scored.tsv" "$R2B/o2_bare_scored.tsv" \
        "track2b_rescue" "$R2B/track2b_rescued_master.tsv"
    fi
    date -u +%FT%TZ > "$R2B/.done_final"
  fi
fi

log "Run-2 script completed requested TRACK=$TRACK cleanly (50 RFD4 + 10 RFD3; zero BoltzGen/Boltz-2)."
