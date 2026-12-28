#!/bin/bash
# Identical filter for both arms, step 1: refold target+binder with Boltz-2 (one batch call) and Chai-1 (loop), 1 seed, 1 sample, no MSA/templates.
# Usage: RUN=<run dir> bash run_refold.sh <arm>   (reads $RUN/refold/<arm>/inputs, writes $RUN/refold/<arm>/{boltz2,chai1}_out). Resumable.
set -uo pipefail
export TZ=UTC OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
R=${RUN:-<DATA_ROOT>/pd/runs/2026-11-20_N624_dryrun}; ARM=$1; D=$R/refold/$ARM
H=$(cd "$(dirname "$0")/../.." && pwd); M=<DATA_ROOT>/miniforge3/envs; TS="taskset -c 0-47,96-143"
log(){ echo "[$(date -u +%FT%TZ)] [$ARM] $*"; }
exec 9><DATA_ROOT>/tmp/gpu.lock; flock -s 9
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
  [ "$(ps -o user= -p $p | tr -d ' ')" = "$(id -un)" ] || { log "ABORT: foreign GPU process $p"; exit 3; }; done
tot=$(ls $D/inputs/chai1/*.fasta | wc -l)
if [ ! -f $D/BOLTZ_DONE ]; then
  log "boltz2 start n=$tot"; t0=$(date +%s)
  ( source <DATA_ROOT>/miniforge3/etc/profile.d/conda.sh && conda activate boltz2 && export BOLTZ_CACHE=<DATA_ROOT>/pd/weights/boltz2 HF_HUB_OFFLINE=1
    $TS boltz predict $D/inputs/boltz2 --no_kernels --out_dir $D/boltz2_out --accelerator gpu --devices 1 --diffusion_samples 1 \
      --recycling_steps 3 --sampling_steps 200 --seed 1 --write_full_pae --num_workers 4 --preprocessing-threads 32 > $D/boltz2.log 2>&1 ) \
    && echo $(( $(date +%s)-t0 )) > $D/BOLTZ_DONE; log "boltz2 finished (marker: $(cat $D/BOLTZ_DONE 2>/dev/null || echo FAILED))"
fi
export CHAI_DOWNLOADS_DIR=<DATA_ROOT>/pd/weights/chai1; n=0; t0=$(date +%s)
for f in $D/inputs/chai1/*.fasta; do
  i=$(basename $f .fasta); o=$D/chai1_out/$i
  if [ ! -f $o/DONE ]; then
    rm -rf $o; mkdir -p $o
    $TS $M/chai1/bin/python $H/scripts/predict/chai_fold.py --fasta $f --out $o --seeds 1 --samples 1 > $o/run.log 2>&1 && touch $o/DONE || log "chai FAILED $i"
  fi
  n=$((n+1)); log "chai1 done=$n/$tot elapsed=$(( $(date +%s)-t0 ))s"
done
echo $(( $(date +%s)-t0 )) > $D/CHAI_DONE; log "refold finished"
