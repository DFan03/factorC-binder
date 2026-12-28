#!/bin/bash
# AF3 refold, W concurrent workers on the single A100 (each holds flock -s). Resumable: shards skip designs with a done output.
# Usage: run_af3_parallel.sh <jsons dir> <out dir> [workers=4]. Logs: <out>.progress.log
set -uo pipefail
IN=$1; OUT=$2; W=${3:-4}
export PATH=/opt/soft/anaconda3/envs/af3/bin:$PATH
export TZ=UTC XLA_FLAGS="--xla_gpu_enable_triton_gemm=false" XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
AF3=/opt/soft/alphafold3; PY=/opt/soft/anaconda3/envs/af3/bin/python
mkdir -p $OUT $OUT.shards; rm -rf $OUT.shards/*
i=0; for j in $(ls $IN/*.json); do n=$(basename $j .json); [ -f $OUT/$n/${n}_summary_confidences.json ] && continue
  s=$((i%W)); mkdir -p $OUT.shards/s$s; ln -s $j $OUT.shards/s$s/; i=$((i+1)); done
tot=$i; t0=$(date +%s); echo "[$(date -u +%FT%TZ)] $tot designs, $W workers" > $OUT.progress.log
for s in $(seq 0 $((W-1))); do [ -d $OUT.shards/s$s ] || continue
  ( exec 9><DATA_ROOT>/tmp/gpu.lock; flock -s 9
    ${TS:-taskset -c 0-47,96-143} $PY $AF3/run_alphafold.py --input_dir=$OUT.shards/s$s --output_dir=$OUT --num_diffusion_samples=${S:-1} --num_recycles=${REC:-3} \
      --resolve_msa_overlaps=false --jackhmmer_n_cpu=4 --nhmmer_n_cpu=4 --model_dir=$AF3/models --db_dir=$AF3/public_databases \
      --jax_compilation_cache_dir=<DATA_ROOT>/tmp/jax_cache_af3 --run_data_pipeline=false > $OUT.shard$s.log 2>&1 ) &
done
( while pgrep -f "[r]un_alphafold.py.*$(basename $OUT)" >/dev/null; do d=$(ls $OUT/*/*_summary_confidences.json 2>/dev/null | wc -l)
  echo "[$(date -u +%FT%TZ)] done $d/$tot  elapsed $(( $(date +%s)-t0 )) s  gpu: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)" >> $OUT.progress.log; sleep 20; done ) &
wait
echo "[$(date -u +%FT%TZ)] ALL DONE wall $(( $(date +%s)-t0 )) s" >> $OUT.progress.log
