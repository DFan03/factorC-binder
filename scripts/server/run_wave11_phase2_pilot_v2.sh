#!/usr/bin/env bash
# Wave 11 Phase 2.1 Pilot Launcher on `work` A100-80GB (Winning Pre-Screen Seed v1_step16, 120 steps, native Sushi4 + N624 A3G3F)
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-<DATA_ROOT>/protein-design}"
RUN_DIR="${RUN:-<DATA_ROOT>/pd/runs/wave11_phase2_pilot_v2}"
CONFIG="${CONFIG:-${REPO_ROOT}/glyco_binders/configs/wave11_phase2_pilot_v2.yaml}"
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

echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) [wave11_phase2_pilot_v2] preflight CPU dry-check"
CUDA_VISIBLE_DEVICES="" "${AF3_PY}" "${REPO_ROOT}/glyco_binders/scripts/run_wave11_phase2_pilot.py" \
  --config "${CONFIG}" --dry-check

echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) [wave11_phase2_pilot_v2] acquiring shared GPU lock ${GPU_LOCK}"
exec flock -s "${GPU_LOCK}" \
  taskset -c 0-47,96-143 \
  "${AF3_PY}" "${REPO_ROOT}/glyco_binders/scripts/run_wave11_phase2_pilot.py" \
  --config "${CONFIG}" --run
