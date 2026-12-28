#!/bin/bash
# GPU smoke test for env af2. Aborts if another user's process is on the GPU. Log: <DATA_ROOT>/logs/smoke_af2.log
set -eo pipefail
export TZ=UTC OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 CUDA_VISIBLE_DEVICES=0
W=<DATA_ROOT>/pd/weights/af2; R=<DATA_ROOT>/pd/runs/install_tests/af2
[ -e $W/params ] || ln -s . $W/params
OTHER=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
[ "$OTHER" -eq 0 ] || { echo "STOP: $OTHER process(es) on GPU"; nvidia-smi; exit 3; }
S=<DATA_ROOT>/protein-design/scripts/server/smoke_af2.py; PY=<DATA_ROOT>/miniforge3/envs/af2/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false TF_CPP_MIN_LOG_LEVEL=2
$PY -c "import jax; print(jax.devices())"   # GPU lock held by caller
for spec in "1BRS A D" "1PPE E I"; do set -- $spec
  echo "== $1 target $2 binder $3"; taskset -c 0-47,96-143 $PY $S $R/$1.pdb $2 $3 $R/$1_pred
done
