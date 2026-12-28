#!/bin/bash
# End-to-end N624 v2 runner (dryrun or sprint). Resumable via .done_<stage> markers.
# Usage:
#   Dry run (2x25=50 backbones): MODE=dryrun ALLOW_FOREIGN_PID=<pid_if_user_approved> setsid nohup bash scripts/design/run_n624_v2.sh > <DATA_ROOT>/logs/n624_v2_dryrun.log 2>&1 < /dev/null &
#   Sprint:                      MODE=sprint ARMS=arm1 NSHARDS=16 PER_SHARD=25 ...
set -euo pipefail
export TZ=UTC CUDA_VISIBLE_DEVICES=0
export HF_HOME=<DATA_ROOT>/hf_cache HF_ENDPOINT=https://hf-mirror.com DATA_PATH=<DATA_ROOT>/pd/weights/rfd4_proteina/data_path

MODE=${MODE:-dryrun}
RUN=${RUN:-<DATA_ROOT>/pd/runs/2026-11-23_N624_v2_${MODE}}
if [ "$MODE" = "dryrun" ]; then
  ARMS=${ARMS:-arm1,arm2}
  AF3_TARGET_ARM=${AF3_TARGET_ARM:-}
  NSHARDS=${NSHARDS:-2}      # 2 shards x 13 = 26 per arm -> 52 backbones total
  PER_SHARD=${PER_SHARD:-13}
  GEN_W=${GEN_W:-4}
  MAX_SURV=${MAX_SURV:-10}   # cap dryrun MPNN/AF3 to <=10 survivors (~60-80 seqs) for fast ~18-min turnaround
  N_SEQS=${N_SEQS:-8}
  KEEP_BB=${KEEP_BB:-6}
  AF3_W=${AF3_W:-4}
  SCORE_EXTRA=""
else
  ARMS=${ARMS:-arm2}
  AF3_TARGET_ARM=${AF3_TARGET_ARM:-arm1}
  NSHARDS=${NSHARDS:-8}      # 8 shards x 25 = 200 arm2 backbones (Option A)
  PER_SHARD=${PER_SHARD:-25}
  GEN_W=${GEN_W:-6}
  MAX_SURV=${MAX_SURV:-80}
  N_SEQS=${N_SEQS:-12}
  KEEP_BB=${KEEP_BB:-8}
  AF3_W=${AF3_W:-4}
  SCORE_EXTRA="--relax-only-prepass"
fi

H=<DATA_ROOT>/protein-design
M=<DATA_ROOT>/miniforge3/envs
RFD4=$M/rfd4/bin/rfd4-generate
TOOL=<DATA_ROOT>/pd/tools/rfd4_proteina
PYM=$M/mpnn/bin/python
PYR=$M/rfd4/bin/python
TS="taskset -c 0-47,96-143"
mkdir -p "$RUN" <DATA_ROOT>/logs

log(){ echo "[$(date -u +%FT%TZ)] [v2:$MODE] $*"; }

# Check GPU ownership (strict unless user explicitly whitelisted a foreign idle PID via ALLOW_FOREIGN_PID)
check_gpu() {
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
    u=$(ps -o user= -p "$p" 2>/dev/null | tr -d ' ' || true)
    [ -z "$u" ] && continue
    if [ "$u" != "$(id -un)" ] && [ "$p" != "${ALLOW_FOREIGN_PID:-}" ]; then
      log "ABORT: foreign GPU process PID=$p user=$u (set ALLOW_FOREIGN_PID=$p only with user permission)"
      exit 3
    fi
  done
}
check_gpu

# 1. Prep targets & specs
if [ ! -f "$RUN/.done_prep" ]; then
  log "Stage 1/6: prep intact-SASA hotspots and target CIFs ($ARMS)"
  $PYM "$H/scripts/design/n624_v2.py" prep --run "$RUN" --arms "$ARMS"
  date -u +%FT%TZ > "$RUN/.done_prep"
fi

# 2. RFD4 generation in parallel shards
if [ ! -f "$RUN/.done_gen" ]; then
  t0=$(date +%s)
  jobs_list=()
  IFS=',' read -ra ARM_ARR <<< "$ARMS"
  seed_base=5000
  for arm in "${ARM_ARR[@]}"; do
    for s in $(seq 1 "$NSHARDS"); do
      seed_base=$((seed_base + 1))
      sd="$RUN/$arm/shard$s"
      [ -f "$sd/GEN_DONE" ] && continue
      jobs_list+=("$arm:$s:$seed_base")
    done
  done
  tot_jobs=${#jobs_list[@]}
  log "Stage 2/6: RFD4 generation: $tot_jobs shards x $PER_SHARD replicates (GEN_W=$GEN_W)"
  run_shard() {
    IFS=':' read -r arm s seed <<< "$1"
    sd="$RUN/$arm/shard$s"
    rm -rf "$sd/out"; mkdir -p "$sd"
    ( exec 9><DATA_ROOT>/tmp/gpu.lock; flock -s 9
      cd "$TOOL"
      OMP_NUM_THREADS=4 $TS "$RFD4" "inputs=$RUN/$arm/spec.yaml" "num_replicates=$PER_SHARD" \
        batch_size=5 "seed=$seed" "out_dir=$sd/out" compile_lengths=null '~metrics' > "$sd/rfd4.log" 2>&1 )
    $PYM -I "$H/scripts/design/rfd4_to_mpnn_input.py" "$sd/out/inference_samples" "$sd/complexes" > "$sd/conv.log" 2>&1
    n=$(ls "$sd/complexes/"*.pdb 2>/dev/null | wc -l)
    [ "$n" -gt 0 ] && date -u +%FT%TZ > "$sd/GEN_DONE"
    echo "[$(date -u +%FT%TZ)] shard $arm/shard$s done ($n/$PER_SHARD complexes)"
  }
  export RUN PER_SHARD TOOL TS RFD4 PYM H
  export -f run_shard
  if [ "$tot_jobs" -gt 0 ]; then
    printf "%s\n" "${jobs_list[@]}" | xargs -P "$GEN_W" -I{} bash -c 'run_shard "{}"'
  fi
  date -u +%FT%TZ > "$RUN/.done_gen"
  log "Stage 2/6 done in $(( $(date +%s) - t0 )) s"
fi

# 3. Filter raw backbones (geometry + N624 burial + intact multi-domain clash screen)
if [ ! -f "$RUN/.done_filter" ]; then
  log "Stage 3/6: filter raw backbones + multi-domain clash screen"
  $PYR "$H/scripts/design/n624_v2.py" filter --run "$RUN" --arms "$ARMS" --workers 16
  date -u +%FT%TZ > "$RUN/.done_filter"
fi

# 4. MPNN + AF3 complex refold
if [ ! -f "$RUN/.done_mpnn" ]; then
  log "Stage 4a/6: ProteinMPNN (Ala<=25%, 0 C/P, 0 N-X-S/T)"
  $PYM "$H/scripts/design/n624_v2.py" mpnn --run "$RUN" --arms "$ARMS" \
    --max-survivors "$MAX_SURV" --n-seqs "$N_SEQS" --keep-per-bb "$KEEP_BB"
  $PYM "$H/scripts/design/n624_v2.py" af3in --run "$RUN" --arms "$ARMS" --af3-target-arm "$AF3_TARGET_ARM"
  date -u +%FT%TZ > "$RUN/.done_mpnn"
fi

n_af3=$(ls "$RUN/af3_in/"*.json 2>/dev/null | wc -l || true)
if [ "$n_af3" -gt 0 ] && [ ! -f "$RUN/.done_af3" ]; then
  log "Stage 4b/6: AF3 complex refold ($n_af3 designs, W=$AF3_W, af3_target_arm=${AF3_TARGET_ARM:-per-design})"
  bash "$H/scripts/design/run_af3_parallel.sh" "$RUN/af3_in" "$RUN/af3_out" "$AF3_W"
  date -u +%FT%TZ > "$RUN/.done_af3"
fi

# 5. tmol FastRelax + complex scoring
if [ "$n_af3" -gt 0 ] && [ ! -f "$RUN/.done_score" ]; then
  log "Stage 5/6: tmol FastRelax + complex scoring (ipSAE_min, rfd4_pass, intact clash)"
  OMP_NUM_THREADS=2 $TS $PYR "$H/scripts/design/n624_v2.py" score --run "$RUN" --arms "$ARMS" \
    --af3-target-arm "$AF3_TARGET_ARM" $SCORE_EXTRA --workers 8
  date -u +%FT%TZ > "$RUN/.done_score"
fi

# 6. AF3 monomer fold self-consistency gate on passers
if [ "$n_af3" -gt 0 ] && [ ! -f "$RUN/.done_mono" ]; then
  log "Stage 6/6: AF3 monomer fold self-consistency check"
  $PYM "$H/scripts/design/n624_v2.py" mono_in --run "$RUN" --arms "$ARMS"
  n_mono=$(ls "$RUN/af3_mono_in/"*.json 2>/dev/null | wc -l || true)
  if [ "$n_mono" -gt 0 ]; then
    bash "$H/scripts/design/run_af3_parallel.sh" "$RUN/af3_mono_in" "$RUN/af3_mono_out" "$AF3_W"
  fi
  $PYR "$H/scripts/design/n624_v2.py" mono_score --run "$RUN" --arms "$ARMS"
  date -u +%FT%TZ > "$RUN/.done_mono"
fi

log "ALL STAGES FINISHED ($RUN)"
