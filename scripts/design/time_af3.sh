#!/bin/bash
# Time AF3 on the designs in $R/refold/af3test_in (one process, model loaded once). Usage: bash time_af3.sh <out dir>
set -uo pipefail
export PATH=/opt/soft/anaconda3/envs/af3/bin:$PATH
export TZ=UTC XLA_FLAGS="--xla_gpu_enable_triton_gemm=false" XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
AF3=/opt/soft/alphafold3; PY=/opt/soft/anaconda3/envs/af3/bin/python; R=<DATA_ROOT>/pd/runs/2026-11-20_N624_dryrun/refold
exec 9><DATA_ROOT>/tmp/gpu.lock; flock -s 9
t0=$(date +%s)
taskset -c 0-47,96-143 $PY $AF3/run_alphafold.py --input_dir=${IN:-$R/af3test_in} --output_dir=$1 --num_diffusion_samples=${S:-1} --num_recycles=${REC:-3} \
  --resolve_msa_overlaps=false --jackhmmer_n_cpu=8 --nhmmer_n_cpu=8 --model_dir=$AF3/models --db_dir=$AF3/public_databases \
  --jax_compilation_cache_dir=<DATA_ROOT>/tmp/jax_cache_af3 --run_data_pipeline=false > $1.log 2>&1
echo "exit $? wall $(( $(date +%s)-t0 )) s"
