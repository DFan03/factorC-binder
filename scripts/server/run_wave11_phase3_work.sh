#!/usr/bin/env bash
# Wave 11 Phase 3 v2 Sequential 4-Trajectory Depth-Over-Breadth Launcher on `work` A100-80GB (T1..T4, 300 steps max, ~2.8-3.0 hr)
# DO NOT RUN until Argon Pre-Launch Gate B returns ACCEPTED!
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-<DATA_ROOT>/protein-design}"
RUN_ROOT="${RUN_ROOT:-<DATA_ROOT>/pd/runs/wave11_phase3_work_v2}"
AF3_ENV="${AF3_ENV:-/opt/soft/anaconda3/envs/af3}"
AF3_PY="${AF3_PY:-${AF3_ENV}/bin/python}"
GPU_LOCK="${GPU_LOCK:-<DATA_ROOT>/tmp/gpu.lock}"

export PATH="${AF3_ENV}/bin:${PATH}"
export TZ=UTC
export ALLOW_COEXIST_MD="${ALLOW_COEXIST_MD:-1}"
export TMPDIR="${TMPDIR:-<DATA_ROOT>/tmp}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.80
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false"
export JAX_PLATFORMS=cuda
export PYTHONDONTWRITEBYTECODE=1

mkdir -p "${RUN_ROOT}" <DATA_ROOT>/logs <DATA_ROOT>/tmp <DATA_ROOT>/tmp/jax_cache_af3

echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) [wave11_phase3_work] preflight CPU dry-check"
CUDA_VISIBLE_DEVICES="" "${AF3_PY}" "${REPO_ROOT}/glyco_binders/scripts/run_wave11_phase3_work.py" \
  --run-root "${RUN_ROOT}" --dry-check

echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) [wave11_phase3_work] acquiring shared GPU lock ${GPU_LOCK}"
exec flock -s "${GPU_LOCK}" \
  taskset -c 0-47,96-143 \
  "${AF3_PY}" "${REPO_ROOT}/glyco_binders/scripts/run_wave11_phase3_work.py" \
  --run-root "${RUN_ROOT}" --run
