#!/bin/bash
# Stage-2 Wave 4 (N624-G01): Direct 215-aa arm2 Polish (Track 4A) + Balanced 1:1 RFD4 Beam (Track 4B)
# ZERO RFD3, ZERO BoltzGen, ZERO Boltz-2.
# Resumable (.done_<stage>), polite shared-GPU guard (ALLOW_FOREIGN_MAX_MIB=2000), flock -s, taskset, TZ=UTC.
set -euo pipefail
export TZ=UTC CUDA_VISIBLE_DEVICES=0 TMPDIR=<DATA_ROOT>/tmp
export HF_HOME=<DATA_ROOT>/hf_cache HF_ENDPOINT=https://hf-mirror.com
export DATA_PATH=<DATA_ROOT>/pd/weights/rfd4_proteina/data_path
export ALLOW_BIOTITE_CCD=True

RUN=${RUN:-<DATA_ROOT>/pd/runs/2026-11-24_N624_glyco_bench}
W4=${W4:-$RUN/wave4_arm2_rfd4}

AF3_W=${AF3_W:-2}
RFD4_BS=${RFD4_BS:-6}
TS=${TS:-taskset -c 16-47,112-143}
export TS
ALLOW_FOREIGN_MAX_MIB=${ALLOW_FOREIGN_MAX_MIB:-2000}
RUN_REGLYCO=${RUN_REGLYCO:-1}

POLISH_SEQS_PER_MODE=${POLISH_SEQS_PER_MODE:-4}
N_4A_P2_SEEDS=${N_4A_P2_SEEDS:-6}
N_4B_COMPACT=${N_4B_COMPACT:-9}
N_4B_MED=${N_4B_MED:-9}
N_4B_A4G2F=${N_4B_A4G2F:-12}
O2_4B_TOTAL_K=${O2_4B_TOTAL_K:-24}
O2_4B_MIN_SUBARM=${O2_4B_MIN_SUBARM:-6}
N_4B_P1_SEEDS=${N_4B_P1_SEEDS:-6}
FINAL_TOP_K=${FINAL_TOP_K:-12}
FINAL_MAX_PER_BB=${FINAL_MAX_PER_BB:-2}

H=<DATA_ROOT>/protein-design
M=<DATA_ROOT>/miniforge3/envs
PYR=$M/rfd4/bin/python
PYT=$M/torch/bin/python
RFD4_DIR=<DATA_ROOT>/pd/tools/rfd4_proteina
GLYCANS_TSV=<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/glycans.tsv
REGLYCO_CACHE=<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/cache

T4A="$W4/track4a"
T4B="$W4/track4b"
FIN="$W4/final"

mkdir -p "$W4" "$T4A" "$T4B" "$FIN" <DATA_ROOT>/logs <DATA_ROOT>/tmp
TIMINGS="$W4/timings.tsv"
if [ ! -f "$TIMINGS" ]; then
  printf "stage\tstart_utc\tend_utc\telapsed_sec\n" > "$TIMINGS"
fi

log() { echo "[$(date -u +%FT%TZ)] [wave4] $*"; }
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

run_af3_if_nonempty() {
  local in_dir="$1" out_dir="$2"
  if [ -d "$in_dir" ] && [ -n "$(find "$in_dir" -maxdepth 1 -name '*.json' -print -quit)" ]; then
    check_gpu
    bash "$H/scripts/design/run_af3_parallel.sh" "$in_dir" "$out_dir" "$AF3_W"
  else
    log "  AF3 skipped (no JSONs in $in_dir)"
  fi
}

run_arm2_polish_stage() {
  local seeds_tsv="$1" out_dir="$2" tag="$3" track_tag="$4"
  mkdir -p "$out_dir"
  if [ ! -s "$seeds_tsv" ] || [ "$(wc -l < "$seeds_tsv")" -le 1 ]; then
    log "  polish ($tag): no seeds in $seeds_tsv; skipping."
    return 0
  fi
  if [ ! -f "$out_dir/.done_mpnn" ]; then
    check_gpu
    OMP_NUM_THREADS=2 $TS "$PYR" "$H/scripts/design/n624_glyco_wave4.py" wave4_arm2_polish \
      --run "$RUN" --seeds-tsv "$seeds_tsv" --out-dir "$out_dir" \
      --tag "$tag" --track "$track_tag" --seqs-per-mode "$POLISH_SEQS_PER_MODE"
    date -u +%FT%TZ > "$out_dir/.done_mpnn"
  fi
  if [ ! -f "$out_dir/.done_af3_o1" ]; then
    run_af3_if_nonempty "$out_dir/af3_glyco_in" "$out_dir/af3_glyco_out"
    CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave4.py" wave4_score_arm2 \
      --designs-tsv "$out_dir/polished_designs.tsv" --af3-dir "$out_dir/af3_glyco_out" \
      --out-tsv "$out_dir/o1_arm2_scored.tsv"
    date -u +%FT%TZ > "$out_dir/.done_af3_o1"
  fi
  if [ ! -f "$out_dir/.done_af3_o2" ]; then
    run_af3_if_nonempty "$out_dir/af3_bare_in" "$out_dir/af3_bare_out"
    CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave4.py" wave4_score_arm2 \
      --designs-tsv "$out_dir/polished_designs.tsv" --af3-dir "$out_dir/af3_bare_out" \
      --bare --out-tsv "$out_dir/o2_arm2_bare_scored.tsv"
    date -u +%FT%TZ > "$out_dir/.done_af3_o2"
  fi
}

# ==============================================================================
# PART 1: TRACK 4A — 4 Clean 215-aa arm2 Seeds -> 4a_p1 -> 4a_p2
# ==============================================================================
if [ ! -f "$W4/.done_4a_p1" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  log "Stage 1 (Track 4A p1): Prep 4 clean arm2 seeds + direct AF3(arm2)<->MPNN polish (p1)"
  if [ ! -f "$T4A/.done_seeds" ]; then
    CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave4.py" wave4_prep_4a_seeds \
      --run "$RUN" --out-tsv "$T4A/seeds_4a.tsv"
    date -u +%FT%TZ > "$T4A/.done_seeds"
  fi
  run_arm2_polish_stage "$T4A/seeds_4a.tsv" "$T4A/p1" "p1" "track4a_p1"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave4.py" wave4_select_polish_seeds \
    --o1-tsv "$T4A/p1/o1_arm2_scored.tsv" --o2-tsv "$T4A/p1/o2_arm2_bare_scored.tsv" \
    --o1-dir "$T4A/p1/af3_glyco_out" --out-tsv "$T4A/p1/selected_for_p2.tsv" \
    --top-k "$N_4A_P2_SEEDS" --max-per-bb 2
  date -u +%FT%TZ > "$W4/.done_4a_p1"
  record_timing "track4a_p1" "$t0_u" "$t0_e"
fi

if [ ! -f "$W4/.done_4a_p2" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  log "Stage 2 (Track 4A p2): Direct AF3(arm2)<->MPNN cycle 2 polish (top <=$N_4A_P2_SEEDS seeds)"
  run_arm2_polish_stage "$T4A/p1/selected_for_p2.tsv" "$T4A/p2" "p2" "track4a_p2"
  date -u +%FT%TZ > "$W4/.done_4a_p2"
  record_timing "track4a_p2" "$t0_u" "$t0_e"
fi

# ==============================================================================
# PART 2: TRACK 4B — 30 Balanced 1:1 RFD4 Beam BBs (ZERO RFD3) -> O1 -> O2 -> p1
# ==============================================================================
if [ ! -f "$W4/.done_4b_prep" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  log "Stage 3 (Track 4B prep): Building 3 balanced 1:1 RFD4 CIFs (compact=$N_4B_COMPACT, med=$N_4B_MED, a4g2f=$N_4B_A4G2F)"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave4.py" wave4_prep_4b \
    --run "$RUN" --out-dir "$T4B" \
    --n-compact "$N_4B_COMPACT" --n-med "$N_4B_MED" --n-a4g2f "$N_4B_A4G2F"
  date -u +%FT%TZ > "$W4/.done_4b_prep"
  record_timing "track4b_prep" "$t0_u" "$t0_e"
fi

if [ ! -f "$W4/.done_4b_rfd4" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  log "Stage 4 (Track 4B RFD4 beam): Generating 30 unique RFD4 step-30 H-bond beam backbones (RFD4_BS=$RFD4_BS)"
  for spec in \
    "rfd4_compact:arm2_a3g0f_compact.cif:${N_4B_COMPACT}:901:w4b_a3g0f_compact" \
    "rfd4_med:arm2_a3g0f_med.cif:${N_4B_MED}:902:w4b_a3g0f_med" \
    "rfd4_a4g2f:arm2_a4g2f_balanced.cif:${N_4B_A4G2F}:903:w4b_a4g2f_bal"; do
    IFS=':' read -r sub_dir cif_name nrep rseed rname <<< "$spec"
    if [ "$nrep" -le 0 ]; then
      continue
    fi
    s_root="$T4B/$sub_dir"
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
          inputs="$T4B/inputs/$cif_name" \
          num_replicates="$nrep" batch_size="$bs" seed="$rseed" \
          run_name_="$rname" \
          out_dir="$s_root/out" \
          recycle_strategy=high/midpeak \
          compile_lengths=null > "$s_root/gen.log" 2>&1 )
      date -u +%FT%TZ > "$s_root/.done_rfd4"
    fi
  done
  date -u +%FT%TZ > "$W4/.done_4b_rfd4"
  record_timing "track4b_rfd4_beam" "$t0_u" "$t0_e"
fi

if [ ! -f "$W4/.done_4b_seq_o1" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  log "Stage 5 (Track 4B seq + O1): 3 seqs/BB (1 LigandMPNN + 2 pocket-preserved SolMPNN) -> direct arm2 O1 AF3"
  if [ ! -f "$T4B/.done_seq" ]; then
    check_gpu
    OMP_NUM_THREADS=2 $TS "$PYR" "$H/scripts/design/n624_glyco_wave4.py" wave4_seq_design_4b \
      --run "$RUN" --out-dir "$T4B" \
      --n-compact "$N_4B_COMPACT" --n-med "$N_4B_MED" --n-a4g2f "$N_4B_A4G2F" \
      --n-full-mpnn 1 --n-sol-mpnn 2
    date -u +%FT%TZ > "$T4B/.done_seq"
  fi
  run_af3_if_nonempty "$T4B/af3_o1_in" "$T4B/af3_o1_out"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave4.py" wave4_score_arm2 \
    --designs-tsv "$T4B/designs_4b.tsv" --af3-dir "$T4B/af3_o1_out" \
    --out-tsv "$T4B/o1_arm2_scored.tsv"
  date -u +%FT%TZ > "$W4/.done_4b_seq_o1"
  record_timing "track4b_seq_o1" "$t0_u" "$t0_e"
fi

if [ ! -f "$W4/.done_4b_o2" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  log "Stage 6 (Track 4B O2 bare): Top $O2_4B_TOTAL_K (>=$O2_4B_MIN_SUBARM/subarm) 215-aa arm2 bare O2 AF3"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave4.py" wave4_prep_4b_o2 \
    --run "$RUN" --o1-tsv "$T4B/o1_arm2_scored.tsv" --o2-in-dir "$T4B/af3_o2_bare_in" \
    --out-tsv "$T4B/o2_selected.tsv" --total-k "$O2_4B_TOTAL_K" --min-per-subarm "$O2_4B_MIN_SUBARM"
  run_af3_if_nonempty "$T4B/af3_o2_bare_in" "$T4B/af3_o2_bare_out"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave4.py" wave4_score_arm2 \
    --designs-tsv "$T4B/o2_selected.tsv" --af3-dir "$T4B/af3_o2_bare_out" \
    --bare --out-tsv "$T4B/o2_arm2_bare_scored.tsv"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave4.py" wave4_select_polish_seeds \
    --o1-tsv "$T4B/o1_arm2_scored.tsv" --o2-tsv "$T4B/o2_arm2_bare_scored.tsv" \
    --o1-dir "$T4B/af3_o1_out" --out-tsv "$T4B/selected_for_p1.tsv" \
    --top-k "$N_4B_P1_SEEDS" --max-per-bb 2
  date -u +%FT%TZ > "$W4/.done_4b_o2"
  record_timing "track4b_o2_bare" "$t0_u" "$t0_e"
fi

if [ ! -f "$W4/.done_4b_p1" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  log "Stage 7 (Track 4B p1): Direct AF3(arm2)<->MPNN polish on top <=$N_4B_P1_SEEDS Track 4B seeds"
  run_arm2_polish_stage "$T4B/selected_for_p1.tsv" "$T4B/p1" "p1" "track4b_p1"
  date -u +%FT%TZ > "$W4/.done_4b_p1"
  record_timing "track4b_p1" "$t0_u" "$t0_e"
fi

# ==============================================================================
# PART 3: COMBINED FINALIST VALIDATION & OVERATH REPORTING -> wave4_master.tsv
# ==============================================================================
if [ ! -f "$W4/.done_final" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  log "Stage 8 (Finalists): Merging Track 4A (p1/p2) + Track 4B (c1/p1) -> top $FINAL_TOP_K validation"
  if [ ! -f "$FIN/.done_prep_final" ]; then
    CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave4.py" wave4_prep_final \
      --run "$RUN" --out-dir "$FIN" \
      --source "4a_p1:$T4A/p1/o1_arm2_scored.tsv:$T4A/p1/o2_arm2_bare_scored.tsv:$T4A/p1/af3_glyco_out:$T4A/p1/af3_bare_out" \
      --source "4a_p2:$T4A/p2/o1_arm2_scored.tsv:$T4A/p2/o2_arm2_bare_scored.tsv:$T4A/p2/af3_glyco_out:$T4A/p2/af3_bare_out" \
      --source "4b_c1:$T4B/o1_arm2_scored.tsv:$T4B/o2_arm2_bare_scored.tsv:$T4B/af3_o1_out:$T4B/af3_o2_bare_out" \
      --source "4b_p1:$T4B/p1/o1_arm2_scored.tsv:$T4B/p1/o2_arm2_bare_scored.tsv:$T4B/p1/af3_glyco_out:$T4B/p1/af3_bare_out" \
      --top-k "$FINAL_TOP_K" --max-per-bb "$FINAL_MAX_PER_BB"
    date -u +%FT%TZ > "$FIN/.done_prep_final"
  fi

  if [ -s "$FIN/final_candidates.tsv" ] && [ "$(wc -l < "$FIN/final_candidates.tsv")" -gt 1 ]; then
    if [ ! -f "$FIN/.done_tmol" ]; then
      log "  8a: GPU tmol 0.2.0 (n_pos=189) + Python SC + E/dSASA*100"
      check_gpu
      ( exec 9><DATA_ROOT>/tmp/gpu.lock && flock -s 9 && \
        $TS "$PYR" "$H/scripts/design/n624_glyco_mc2.py" mc2_tmol_relax_score \
          --designs-tsv "$FIN/final_candidates.tsv" \
          --o1-dir "$FIN/final_o1_af3" --o2-dir "$FIN/final_o2_af3" \
          --rel-dir "$FIN/tmol_relaxed" --n-pos 189 --out-tsv "$FIN/tmol_scored.tsv" )
      date -u +%FT%TZ > "$FIN/.done_tmol"
    fi

    if [ ! -f "$FIN/.done_mono_decoy" ]; then
      log "  8b: Monomer AF3 + N523/N767 A3G0F decoys"
      run_af3_if_nonempty "$FIN/af3_mono_in" "$FIN/af3_mono_out"
      run_af3_if_nonempty "$FIN/af3_decoy_in" "$FIN/af3_decoy_out"
      date -u +%FT%TZ > "$FIN/.done_mono_decoy"
    fi

    if [ ! -f "$FIN/.done_o4_histag" ]; then
      log "  8c: O4 4-glycoform breadth (arm2) + His6 (N_his/C_his in arm2)"
      run_af3_if_nonempty "$FIN/af3_o4_breadth_in" "$FIN/af3_o4_breadth_out"
      run_af3_if_nonempty "$FIN/af3_histag_in" "$FIN/af3_histag_out"
      date -u +%FT%TZ > "$FIN/.done_o4_histag"
    fi

    if [ "$RUN_REGLYCO" = "1" ] && [ ! -f "$FIN/.done_reglyco" ]; then
      log "  8d: ReGlyco outer-arm clash check (+435 offset, --site A:624)"
      mkdir -p "$FIN/reglyco_out/work"
      cargs=()
      for p in "$FIN/reglyco_pdbs/"*.pdb; do
        [ -f "$p" ] || continue
        cargs+=(--complex "$(basename "$p" .pdb)=$p")
      done
      if [ "${#cargs[@]}" -gt 0 ]; then
        CUDA_VISIBLE_DEVICES="" $TS "$PYT" "$H/scripts/design/reglyco_score.py" \
          ${cargs[@]+"${cargs[@]}"} --glycans "$GLYCANS_TSV" --site A:624 \
          --frames 100 --seeds 1 --cache "$REGLYCO_CACHE" \
          --workdir "$FIN/reglyco_out/work" --out "$FIN/reglyco_out/scores.tsv" --jobs 6
      fi
      date -u +%FT%TZ > "$FIN/.done_reglyco"
    fi
  fi

  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_glyco_wave4.py" wave4_report \
    --final-dir "$FIN" --out-tsv "$W4/wave4_master.tsv"
  date -u +%FT%TZ > "$W4/.done_final"
  record_timing "finalist_validation_report" "$t0_u" "$t0_e"
fi

log "Wave 4 complete -> $W4/wave4_master.tsv"
