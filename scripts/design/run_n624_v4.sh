#!/bin/bash
# End-to-end N624 v4 production runner (MODE=dryrun or MODE=big).
# Resumable at every stage via .done_<stage> and per-shard GEN_DONE markers; tracks timings.tsv for pd_watch.sh.
#
# Usage on `work` (ONLY after user approval):
#   Dry run (~10-12 min, 20 BBs):
#     MODE=dryrun setsid nohup bash <DATA_ROOT>/protein-design/scripts/design/run_n624_v4.sh \
#       > <DATA_ROOT>/logs/n624_v4_dryrun.log 2>&1 < /dev/null &
#   Big run (~9.0 h, 1,200 BBs):
#     MODE=big setsid nohup bash <DATA_ROOT>/protein-design/scripts/design/run_n624_v4.sh \
#       > <DATA_ROOT>/logs/n624_v4_big.log 2>&1 < /dev/null &
set -euo pipefail
export TZ=UTC CUDA_VISIBLE_DEVICES=0
export HF_HOME=<DATA_ROOT>/hf_cache HF_ENDPOINT=https://hf-mirror.com DATA_PATH=<DATA_ROOT>/pd/weights/rfd4_proteina/data_path

MODE=${MODE:-dryrun}
DATE_UTC=${DATE_UTC:-$(date -u +%F)}
RUN=${RUN:-<DATA_ROOT>/pd/runs/${DATE_UTC}_N624_v4_${MODE}}

if [ "$MODE" = "dryrun" ]; then
  NSHARDS=${NSHARDS:-2}       # 2 shards x 10 = 20 arm2 BBs
  PER_SHARD=${PER_SHARD:-10}
  GEN_W=${GEN_W:-2}
  MAX_SURV=${MAX_SURV:-8}
  N_SEQS=${N_SEQS:-12}
  KEEP_BB=${KEEP_BB:-8}
  MAX_AF3=${MAX_AF3:-48}
  MAX_RELAX=${MAX_RELAX:-15}
  AF3_W=${AF3_W:-4}
elif [ "$MODE" = "big" ]; then
  NSHARDS=${NSHARDS:-24}      # 24 shards x 50 = 1,200 arm2 BBs
  PER_SHARD=${PER_SHARD:-50}
  GEN_W=${GEN_W:-6}
  MAX_SURV=${MAX_SURV:-250}
  N_SEQS=${N_SEQS:-12}
  KEEP_BB=${KEEP_BB:-8}
  MAX_AF3=${MAX_AF3:-1600}
  MAX_RELAX=${MAX_RELAX:-80}
  AF3_W=${AF3_W:-4}
else
  echo "ABORT: unknown MODE=$MODE (expected dryrun or big)" >&2
  exit 2
fi

H=<DATA_ROOT>/protein-design
M=<DATA_ROOT>/miniforge3/envs
RFD4=$M/rfd4/bin/rfd4-generate
TOOL=<DATA_ROOT>/pd/tools/rfd4_proteina
PYM=$M/mpnn/bin/python
PYR=$M/rfd4/bin/python
PYT=$M/torch/bin/python
PYMOL=$M/pymol/bin/python
TS=${TS:-taskset -c 0-47,96-143}
export TS
ALLOW_FOREIGN_MAX_MIB=${ALLOW_FOREIGN_MAX_MIB:-0}
STAGE2_CUTOFF_EPOCH=${STAGE2_CUTOFF_EPOCH:-0}

REGLYCO_CACHE=<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/cache
GLYCANS_TSV=<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/glycans.tsv

mkdir -p "$RUN" <DATA_ROOT>/logs <DATA_ROOT>/tmp
TIMINGS="$RUN/timings.tsv"
if [ ! -f "$TIMINGS" ]; then
  printf "stage\tstart_utc\tend_utc\twall_sec\n" > "$TIMINGS"
fi

log(){ echo "[$(date -u +%FT%TZ)] [v4:$MODE] $*"; }
rec_time(){
  local stg="$1" t_start_iso="$2" t0="$3"
  local t_end_iso t1
  t_end_iso=$(date -u +%FT%TZ)
  t1=$(date +%s)
  printf "%s\t%s\t%s\t%d\n" "$stg" "$t_start_iso" "$t_end_iso" "$((t1 - t0))" >> "$TIMINGS"
}

check_gpu() {
  local for_mib=0 for_pids="" line p mib u me
  me=$(id -un)
  while IFS=',' read -r p mib; do
    p=$(echo "$p" | tr -d ' ')
    mib=$(echo "${mib:-0}" | tr -d ' ')
    [[ "$p" =~ ^[0-9]+$ ]] || continue
    u=$(ps -o user= -p "$p" 2>/dev/null | tr -d ' ' || true)
    [ -z "$u" ] && continue
    if [ "$u" != "$me" ] && [ "$p" != "${ALLOW_FOREIGN_PID:-}" ]; then
      if [ "${ALLOW_FOREIGN_MAX_MIB:-0}" -gt 0 ]; then
        [[ "$mib" =~ ^[0-9]+$ ]] || mib=0
        for_mib=$((for_mib + mib))
        for_pids="${for_pids:+$for_pids,}$p($u:${mib}M)"
      else
        log "ABORT: foreign GPU process PID=$p user=$u (set ALLOW_FOREIGN_PID=$p only with user permission)"
        exit 3
      fi
    fi
  done < <(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null || true)
  if [ -n "$for_pids" ]; then
    if [ "$for_mib" -le "$ALLOW_FOREIGN_MAX_MIB" ]; then
      log "COEXIST MODE: foreign GPU VRAM=${for_mib} MiB <= ${ALLOW_FOREIGN_MAX_MIB} MiB allowed ($for_pids)"
    else
      log "ABORT: foreign GPU VRAM=${for_mib} MiB > ${ALLOW_FOREIGN_MAX_MIB} MiB allowed ($for_pids)"
      exit 3
    fi
  fi
}
check_gpu

# ---------------- Stage 1: Prep ----------------
if [ ! -f "$RUN/.done_prep" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage 1/7: prep intact-SASA hotspots & arm2 (436-650) spec (contig 60-100 aa)"
  $PYM "$H/scripts/design/n624_v4.py" prep --run "$RUN"
  rec_time "stage1_prep" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_prep"
fi

# ---------------- Stage 2: RFD4 Generation (seeds 7001..7000+NSHARDS) ----------------
if [ ! -f "$RUN/.done_gen" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  jobs_list=()
  for s in $(seq 1 "$NSHARDS"); do
    seed=$((7000 + s))
    sd="$RUN/arm2/shard$s"
    [ -f "$sd/GEN_DONE" ] && continue
    jobs_list+=("arm2:$s:$seed")
  done
  tot_jobs=${#jobs_list[@]}
  log "Stage 2/7: RFD4 generation: $tot_jobs shards x $PER_SHARD replicates (GEN_W=$GEN_W, seeds 7001..$((7000 + NSHARDS)))"
  run_shard() {
    IFS=':' read -r arm s seed <<< "$1"
    if [ "${STAGE2_CUTOFF_EPOCH:-0}" -gt 0 ] && [ "$s" -gt "$GEN_W" ] && [ "$(date +%s)" -ge "$STAGE2_CUTOFF_EPOCH" ]; then
      echo "[$(date -u +%FT%TZ)] [v4:${MODE:-run}] shard $arm/shard$s skipped: STAGE2_CUTOFF_EPOCH reached so downstream Stages 3-7 finish on time"
      return 0
    fi
    sd="$RUN/$arm/shard$s"
    rm -rf "$sd/out"; mkdir -p "$sd"
    ( exec 9><DATA_ROOT>/tmp/gpu.lock; flock -s 9
      cd "$TOOL"
      OMP_NUM_THREADS=4 $TS "$RFD4" "inputs=$RUN/$arm/spec.yaml" "num_replicates=$PER_SHARD" \
        batch_size=5 "seed=$seed" "out_dir=$sd/out" compile_lengths=null '~metrics' > "$sd/rfd4.log" 2>&1 )
    $PYM -I "$H/scripts/design/rfd4_to_mpnn_input.py" "$sd/out/inference_samples" "$sd/complexes" > "$sd/conv.log" 2>&1
    n=$(ls "$sd/complexes/"*.pdb 2>/dev/null | wc -l || true)
    [ "$n" -gt 0 ] && date -u +%FT%TZ > "$sd/GEN_DONE"
    echo "[$(date -u +%FT%TZ)] shard $arm/shard$s done ($n/$PER_SHARD complexes)"
  }
  export RUN MODE PER_SHARD TOOL TS RFD4 PYM H GEN_W STAGE2_CUTOFF_EPOCH
  export -f run_shard
  if [ "$tot_jobs" -gt 0 ]; then
    printf "%s\n" "${jobs_list[@]}" | xargs -P "$GEN_W" -I{} bash -c 'run_shard "{}"'
  fi
  rec_time "stage2_gen" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_gen"
  log "Stage 2/7 done in $(( $(date +%s) - t0 )) s"
fi

# ---------------- Stage 3: Filter Raw Backbones ----------------
if [ ! -f "$RUN/.done_filter" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage 3/7: filter raw arm2 backbones (geom + n_c45>=1 + buried>=0.75 + 4-model intact_clash_ok)"
  $PYR "$H/scripts/design/n624_v4.py" filter --run "$RUN" --min-buried 0.75 --workers 16
  rec_time "stage3_filter" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_filter"
fi

# ---------------- Stage 4a: SolubleMPNN-Only + AF3 Sushi4 Inputs ----------------
if [ ! -f "$RUN/.done_mpnn" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage 4a/7: SolubleMPNN-only (0 C/P, Ala<=25%, 0 N-X-S/T, keep<=$KEEP_BB/BB, cap=$MAX_AF3) + Sushi4 AF3 inputs"
  $PYM "$H/scripts/design/n624_v4.py" mpnn --run "$RUN" \
    --max-survivors "$MAX_SURV" --n-seqs "$N_SEQS" \
    --keep-per-bb "$KEEP_BB" --max-af3 "$MAX_AF3" --temperature 0.15
  $PYM "$H/scripts/design/n624_v4.py" af3in --run "$RUN"
  rec_time "stage4a_mpnn" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_mpnn"
fi

# ---------------- Stage 4b: AF3 Complex Refold on Clean Sushi4 (574-636) ----------------
n_af3=$(ls "$RUN/af3_in/"*.json 2>/dev/null | wc -l || true)
if [ "$n_af3" -gt 0 ] && [ ! -f "$RUN/.done_af3" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage 4b/7: AF3 complex refold on clean Sushi4 (574-636) ($n_af3 designs, W=$AF3_W)"
  bash "$H/scripts/design/run_af3_parallel.sh" "$RUN/af3_in" "$RUN/af3_out" "$AF3_W"
  rec_time "stage4b_af3_s4" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_af3"
fi

# ---------------- Stage 5: Pre-score + tmol FastRelax + Strict Buried Gate ----------------
if [ "$n_af3" -gt 0 ] && [ ! -f "$RUN/.done_score" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage 5/7: score Sushi4 + tmol FastRelax (<= $MAX_RELAX; intact & bur>=0.60) + strict v4_buried_intact_pass"
  OMP_NUM_THREADS=2 $TS $PYR "$H/scripts/design/n624_v4.py" score --run "$RUN" \
    --min-pre-buried 0.60 --min-buried 0.75 --max-relax "$MAX_RELAX" --workers 8 --cpu-workers 16
  rec_time "stage5_score_tmol" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_score"
fi

# ---------------- Stage 6: AF3 Monomer (ONLY v4_buried_intact_pass == 1) ----------------
if [ "$n_af3" -gt 0 ] && [ ! -f "$RUN/.done_mono" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage 6/7: AF3 unbound monomer fold self-consistency (strictly v4_buried_intact_pass == 1)"
  $PYM "$H/scripts/design/n624_v4.py" mono_in --run "$RUN"
  n_mono=$(ls "$RUN/af3_mono_in/"*.json 2>/dev/null | wc -l || true)
  if [ "$n_mono" -gt 0 ]; then
    bash "$H/scripts/design/run_af3_parallel.sh" "$RUN/af3_mono_in" "$RUN/af3_mono_out" "$AF3_W"
  fi
  $PYR "$H/scripts/design/n624_v4.py" mono_score --run "$RUN"
  rec_time "stage6_mono" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_mono"
fi

# ---------------- Stage 7a: AF3 arm2 (436-650) CTLD Competition (ONLY passers) ----------------
if [ "$n_af3" -gt 0 ] && [ ! -f "$RUN/.done_ctld" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage 7a/7: AF3 arm2 (436-650 CTLD+Sushi4) competition test (strictly v4_buried_intact_pass == 1)"
  $PYM "$H/scripts/design/n624_v4.py" ctld_in --run "$RUN"
  n_ctld=$(ls "$RUN/af3_arm2_in/"*.json 2>/dev/null | wc -l || true)
  if [ "$n_ctld" -gt 0 ]; then
    bash "$H/scripts/design/run_af3_parallel.sh" "$RUN/af3_arm2_in" "$RUN/af3_arm2_out" "$AF3_W"
  fi
  $PYR "$H/scripts/design/n624_v4.py" ctld_score --run "$RUN" --min-buried 0.75
  rec_time "stage7a_ctld_comp" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_ctld"
fi

# ---------------- Stage 7b: ReGlyco Scoring (ONLY v4_buried_intact_pass == 1) ----------------
if [ "$n_af3" -gt 0 ] && [ ! -f "$RUN/.done_reglyco" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage 7b/7: ReGlyco v2 glycan-blocking score (--auto-uniprot-624, cached offline) on passers only"
  REG_DIR="$RUN/reglyco"
  mkdir -p "$REG_DIR/work"
  COMPLEX_ARGS=()
  if [ -s "$RUN/reglyco_targets.txt" ]; then
    while IFS= read -r pdb; do
      [ -f "$pdb" ] || continue
      did=$(basename "$pdb" .pdb)
      COMPLEX_ARGS+=(--complex "${did}=${pdb}")
    done < "$RUN/reglyco_targets.txt"
  fi
  if [ "${#COMPLEX_ARGS[@]}" -gt 0 ] && [ -f "$GLYCANS_TSV" ]; then
    "$PYT" "$H/scripts/design/reglyco_score.py" \
      "${COMPLEX_ARGS[@]}" \
      --glycans "$GLYCANS_TSV" \
      --site A:624 \
      --auto-uniprot-624 \
      --frames 200 \
      --seeds 1 \
      --cache "$REGLYCO_CACHE" \
      --workdir "$REG_DIR/work" \
      --out "$REG_DIR/scores.tsv" \
      --jobs 8 \
      --threads 4 \
      --log "<DATA_ROOT>/logs/reglyco_v4_${MODE}.log"
  else
    log "Stage 7b/7: skipped ReGlyco (passers=${#COMPLEX_ARGS[@]}, glycans_tsv=$GLYCANS_TSV)"
  fi
  $PYM "$H/scripts/design/n624_v4.py" reglyco_merge --run "$RUN"
  rec_time "stage7b_reglyco" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_reglyco"
fi

# ---------------- Stage 7c: PyMOL .pse Rendering (ONLY v4_buried_intact_pass == 1 & mono_fold_ok == 1) ----------------
if [ "$n_af3" -gt 0 ] && [ ! -f "$RUN/.done_pse" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage 7c/7: PyMOL .pse rendering into $RUN/passers_pse/ (strictly passers only)"
  mkdir -p "$RUN/passers_pse"
  if [ -s "$RUN/pse_targets.txt" ]; then
    export PYMOL H RUN
    xargs -P 16 -I{} bash -c 'QT_QPA_PLATFORM=offscreen "$PYMOL" "$H/scripts/design/render_complexes.py" --no-png "$RUN/passers_pse" "{}"' < "$RUN/pse_targets.txt"
    if [ -f "$H/scripts/pymol/render_whole_enzyme_graft.py" ]; then
      mkdir -p "$RUN/whole_enzyme_pse"
      mapfile -t PSE_LIST < "$RUN/pse_targets.txt"
      if [ "${#PSE_LIST[@]}" -gt 0 ]; then
        QT_QPA_PLATFORM=offscreen "$PYMOL" "$H/scripts/pymol/render_whole_enzyme_graft.py" \
          --out "$RUN/whole_enzyme_pse" "${PSE_LIST[@]}"
      fi
    fi
  else
    log "Stage 7c/7: 0 passers in pse_targets.txt; skipping .pse rendering"
  fi
  rec_time "stage7c_pse" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_pse"
fi

# ---------------- Stage 7d: Report + .done_all ----------------
if [ ! -f "$RUN/.done_all" ]; then
  log "Stage 7d/7: generating V4_REPORT.md"
  $PYM "$H/scripts/design/n624_v4.py" report --run "$RUN"
  date -u +%FT%TZ > "$RUN/.done_all"
fi

log "ALL N624 v4 STAGES FINISHED ($RUN)"
