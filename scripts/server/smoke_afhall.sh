#!/bin/bash
# GPU smoke test for env afhall: AFhall README-style tiny hallucination (hetero-dimer AB+, 10+10 aa, 10 MCMC steps, no relax, 1 recycle).
# Run under shared flock by the caller: flock -s <DATA_ROOT>/tmp/gpu.lock bash smoke_afhall.sh  Log: <DATA_ROOT>/logs/smoke_afhall.log
set -eo pipefail
export TZ=UTC OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=0
R=<DATA_ROOT>/pd/runs/install_tests/afhall; mkdir -p $R
E=<DATA_ROOT>/miniforge3/envs/afhall; T=<DATA_ROOT>/pd/tools/afhall
export XLA_PYTHON_CLIENT_PREALLOCATE=false TF_CPP_MIN_LOG_LEVEL=2 AF2_CODE_DIR=<DATA_ROOT>/pd/tools/alphafold_dm AF2_DATA_DIR=<DATA_ROOT>/pd/weights/af2
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
[ "$FREE" -ge 20000 ] || { echo "STOP: only $FREE MiB GPU memory free"; exit 4; }
# any GPU process owned by another user -> stop
for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
  U=$(ps -o user= -p $pid 2>/dev/null | tr -d ' ')
  [ -z "$U" ] || [ "$U" = "$(id -un)" ] || { echo "STOP: GPU process $pid owned by another user"; exit 3; }
done
cd $R
taskset -c 0-47,96-143 $E/bin/python $T/AF2_multistate_hallucination.py --oligo AB+ --L 10,10 --amber_relax 0 --steps 10 --recycles 1 --out $R/smoke
ls -la $R/smoke_models | head -30
