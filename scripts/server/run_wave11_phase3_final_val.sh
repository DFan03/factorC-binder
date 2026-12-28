#!/usr/bin/env bash
# Wave 11 Phase 3 Final Validation Suite on `work` A100-80GB (<= 4 candidates, ~45-50 min)
# Runs 5-seed Sushi4/bare/apo + 2-seed apo 2x homodimer + tmol 0.2.0 FastRelax + intact full994 (n624 x3, bare x2, n523_only x1, dual x1).
# DO NOT RUN until Phase 3 v2 finishes and Argon Gate B returns ACCEPTED!
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-<DATA_ROOT>/protein-design}"
PHASE3_ROOT="${PHASE3_ROOT:-<DATA_ROOT>/pd/runs/wave11_phase3_work_v2}"
RUN_DIR="${RUN_DIR:-<DATA_ROOT>/pd/runs/wave11_phase3_final_val}"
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

mkdir -p "${RUN_DIR}" <DATA_ROOT>/logs <DATA_ROOT>/tmp <DATA_ROOT>/tmp/jax_cache_af3

echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) [wave11_phase3_final_val] preflight CPU dry-check"
CUDA_VISIBLE_DEVICES="" "${AF3_PY}" "${REPO_ROOT}/glyco_binders/scripts/run_wave11_phase3_final_val.py" \
  --phase3-root "${PHASE3_ROOT}" --run-dir "${RUN_DIR}" --dry-check

echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) [wave11_phase3_final_val] acquiring shared GPU lock ${GPU_LOCK}"
exec flock -s "${GPU_LOCK}" \
  taskset -c 0-47,96-143 \
  "${AF3_PY}" "${REPO_ROOT}/glyco_binders/scripts/run_wave11_phase3_final_val.py" \
  --phase3-root "${PHASE3_ROOT}" --run-dir "${RUN_DIR}" --run
