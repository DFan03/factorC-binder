#!/bin/bash
# Install boltzgen==0.3.2 (env boltzgen, Py 3.12) with torch 2.7.1+cu126 (0.3.2 pins numpy 2.0.2; newer boltzgen needs CUDA 13).
# Resumable. Log: <DATA_ROOT>/logs/install_boltzgen.log (stdout of the launcher). No sequence leaves the server.
set -eo pipefail
export TZ=UTC OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 MAX_JOBS=32
P=<DATA_ROOT>/miniforge3
ENV=$P/envs/boltzgen
step(){ echo "[$(date -u +%H:%M:%S) UTC] STEP $1"; }
mkdir -p <DATA_ROOT>/tmp <DATA_ROOT>/logs

step "1/4 create env boltzgen (python 3.12)"
[ -x $ENV/bin/python ] || $P/bin/conda create -y -n boltzgen python=3.12 pip
mkdir -p $ENV/etc/conda/activate.d
cat > $ENV/etc/conda/activate.d/hf.sh <<'H'
export HF_HOME=<DATA_ROOT>/hf_cache HF_ENDPOINT=https://hf-mirror.com
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
H

step "2/4 torch 2.7.1 (cu126)"
if ! $ENV/bin/python -c "import torch,sys; sys.exit(torch.__version__!='2.7.1+cu126')" 2>/dev/null; then
  $ENV/bin/pip install --progress-bar off torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
else echo "torch ok"; fi

step "3/4 boltzgen==0.3.2 (torch pinned so the resolver cannot pull cu13 builds)"
if ! $ENV/bin/pip show boltzgen >/dev/null 2>&1; then
  printf "torch==2.7.1\n" > <DATA_ROOT>/tmp/boltzgen_constraints.txt
  $ENV/bin/pip install --progress-bar off -c <DATA_ROOT>/tmp/boltzgen_constraints.txt boltzgen==0.3.2
else echo "boltzgen present"; fi
$ENV/bin/pip check || echo "PIP CHECK REPORTED PROBLEMS"
$ENV/bin/pip freeze | grep -i -E "^(boltzgen|torch|numpy|numba|cuequi|nvidia-ml|rdkit|biotite)" 
step "4/4 done (weights are fetched by a separate step, see install_boltzgen_weights.sh)"
