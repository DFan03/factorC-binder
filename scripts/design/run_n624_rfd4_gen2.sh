#!/bin/bash
# N624 RFD4 generation, extra batch (same command/config as stage_gen in run_n624_pipeline.sh, RFD4 only, shard ids offset, seed=shard id).
# Usage: bash run_n624_rfd4_gen2.sh ; env: S0 (first shard, default 4), NSH (default 4), PER (default 25), B (arm dir), LOGF.
# Resumable (GEN_DONE per shard). Writes $B/GEN2_DONE at the end (only when all shards have complexes). UTC only.
set -uo pipefail
export TZ=UTC HF_HOME=<DATA_ROOT>/hf_cache HF_ENDPOINT=https://hf-mirror.com DATA_PATH=<DATA_ROOT>/pd/weights/rfd4_proteina/data_path CUDA_VISIBLE_DEVICES=0
R=<DATA_ROOT>/pd/runs/2026-11-20_N624_pipeline; B=${B:-$R/armB_rfd4}; S0=${S0:-4}; NSH=${NSH:-4}; PER=${PER:-25}
H=$(cd "$(dirname "$0")/../.." && pwd); S=$H/scripts/design; M=<DATA_ROOT>/miniforge3/envs; TS="taskset -c 0-47,96-143"; T=<DATA_ROOT>/pd/tools/rfd4_proteina
log(){ echo "[$(date -u +%FT%TZ)] $*"; }
mkdir -p $B <DATA_ROOT>/logs
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
  [ "$(ps -o user= -p $p | tr -d ' ')" = "$(id -un)" ] || { log "ABORT foreign GPU process $p"; exit 3; }; done
[ -f $B/spec.yaml ] || sed "s#__TARGET_CIF__#$R/target/target_rfd4.cif#" $H/configs/design/rfd4_N624.yaml > $B/spec.yaml
t0=$(date +%s); log "gen2: shards $S0..$((S0+NSH-1)) x $PER designs, seeds = shard ids"
for k in $(seq $S0 $((S0+NSH-1))); do
  [ -f $B/shard$k/GEN_DONE ] || ( mkdir -p $B/shard$k; exec 9><DATA_ROOT>/tmp/gpu.lock; flock -s 9; cd $T
    OMP_NUM_THREADS=8 $TS $M/rfd4/bin/rfd4-generate inputs=$B/spec.yaml num_replicates=$PER batch_size=${BS:-5} seed=$k out_dir=$B/shard$k/out compile_lengths=null '~metrics' > $B/shard$k/rfd4.log 2>&1 \
      && date +%s > $B/shard$k/GEN_DONE ) &
done
( while true; do
    r=$(ls $B/shard[$S0-9]/out/inference_samples/*/*_generated.cif 2>/dev/null | wc -l); el=$(( $(date +%s)-t0 ))
    log "gen2 progress: $r/$((NSH*PER)) backbones | elapsed $el s | ETA $(( r>0 ? el*(NSH*PER-r)/r : -1 )) s | gpu $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
    sleep 30; done ) &
mon=$!; wait $(jobs -p | grep -vx $mon); kill $mon 2>/dev/null
log "gen2 generation finished in $(( $(date +%s)-t0 )) s"
source <DATA_ROOT>/miniforge3/etc/profile.d/conda.sh; conda activate mpnn; ok=1
for k in $(seq $S0 $((S0+NSH-1))); do
  [ -f $B/shard$k/GEN_DONE ] || { log "shard$k FAILED (no GEN_DONE), see $B/shard$k/rfd4.log"; ok=0; continue; }
  python -I $S/rfd4_to_mpnn_input.py $B/shard$k/out/inference_samples $B/shard$k/complexes > /dev/null
  log "shard$k complexes: $(ls $B/shard$k/complexes/*.pdb | wc -l)"; done
[ $ok = 1 ] && { date +%s > $B/GEN2_DONE; log "GEN2_DONE written"; }
