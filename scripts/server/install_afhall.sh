#!/bin/bash
# Install AFhall (dmitropher/af2_multistate_hallucination) in env `afhall`: DeepMind AF2 v2.3.2 code + JAX 0.4.34 cuda12 + TF-cpu
# + OpenMM/pdbfixer (import-time deps of alphafold.relax). NO PyRosetta (not obtainable). Params are REUSED from pd/weights/af2.
# Resumable. Log: <DATA_ROOT>/logs/install_afhall.log (stdout redirect by the launcher). UTC.
set -eo pipefail
export TZ=UTC OMP_NUM_THREADS=32 MKL_NUM_THREADS=32
P=<DATA_ROOT>/miniforge3; E=$P/envs/afhall; T=<DATA_ROOT>/pd/tools
AFH_COMMIT=a4e07011062978368629dfd34ccfc8ea32d6801b   # dmitropher/af2_multistate_hallucination HEAD (2022-12-19)
AF_TAG=v2.3.2                                          # google-deepmind/alphafold (Apache-2.0)
N=6; step(){ echo "[$(date -u +%H:%M:%S) UTC] STEP $1/$N $2"; }
mkdir -p $T <DATA_ROOT>/logs <DATA_ROOT>/tmp <DATA_ROOT>/pd/runs/install_tests/afhall

step 1 "clone AFhall at pinned commit"
if [ "$(git -C $T/afhall rev-parse -q --verify HEAD 2>/dev/null)" != "$AFH_COMMIT" ]; then
  rm -rf $T/afhall
  for i in 1 2 3; do git clone -q https://github.com/dmitropher/af2_multistate_hallucination $T/afhall && break || sleep 10; done
  git -C $T/afhall checkout -q $AFH_COMMIT
fi
python3 <DATA_ROOT>/protein-design/scripts/server/afhall_patch.py $T/afhall
echo "AFhall HEAD $(git -C $T/afhall rev-parse HEAD)"

step 2 "DeepMind alphafold $AF_TAG (codeload tarball)"
if [ ! -f $T/alphafold_dm/setup.py ]; then
  rm -rf $T/alphafold_dm $T/alphafold_dm.tgz; mkdir -p $T/alphafold_dm
  for i in 1 2 3; do wget -q -c -O $T/alphafold_dm.tgz https://codeload.github.com/google-deepmind/alphafold/tar.gz/refs/tags/$AF_TAG && break || sleep 10; done
  tar -xzf $T/alphafold_dm.tgz -C $T/alphafold_dm --strip-components=1; rm -f $T/alphafold_dm.tgz
fi

# alphafold v2.3.2 uses the removed simtk.openmm namespace; same fix as DeepMind's docker/openmm.patch (openmm >= 7.6 renamed)
grep -rlE "simtk" $T/alphafold_dm/alphafold | xargs -r sed -i -E 's/from simtk\.openmm/from openmm/; s/from simtk import/from openmm import/; s/import simtk\.openmm/import openmm/; s/simtk\.openmm/openmm/g; s/simtk\.unit/openmm.unit/g' || true

step 3 "create env afhall (python 3.10) + openmm/pdbfixer (conda-forge) + activate hook"
[ -d $E ] || $P/bin/conda create -y -n afhall python=3.10 pip
# openmm from PyPI wheel (conda build drags in a 680 MB cudatoolkit 11.8 that is useless here); pdbfixer noarch from conda-forge, no deps
$E/bin/pip install --progress-bar off "openmm==8.1.1" "numpy<2"
$E/bin/python -c "import pdbfixer" 2>/dev/null || $P/bin/conda install -y -n afhall -c conda-forge --no-deps pdbfixer
mkdir -p $E/etc/conda/activate.d
cat > $E/etc/conda/activate.d/afhall.sh <<'H'
# shared GPU: no JAX preallocation; AFhall patched paths -> DeepMind AF2 code + shared AF2 params (reused from env af2 download)
export XLA_PYTHON_CLIENT_PREALLOCATE=false TF_CPP_MIN_LOG_LEVEL=2
export AF2_CODE_DIR=<DATA_ROOT>/pd/tools/alphafold_dm
export AF2_DATA_DIR=<DATA_ROOT>/pd/weights/af2   # needs params/ subfolder (symlink params -> .)
H

step 4 "pip: jax 0.4.34 cuda12 (nvidia libs <12.9 for driver 570), tensorflow-cpu, alphafold deps"
cat > <DATA_ROOT>/tmp/afhall_constraints.txt <<'C'
nvidia-cuda-nvcc-cu12<12.9
nvidia-cuda-runtime-cu12<12.9
nvidia-cuda-cupti-cu12<12.9
nvidia-nvjitlink-cu12<12.9
nvidia-cublas-cu12<12.9
C
PIP="$E/bin/pip install --progress-bar off -c <DATA_ROOT>/tmp/afhall_constraints.txt"
$E/bin/python -c "import jax; assert jax.__version__=='0.4.34'" 2>/dev/null || $PIP "jax[cuda12]==0.4.34"
$PIP "numpy<2" "tensorflow-cpu==2.15.1" "dm-haiku==0.0.13" dm-tree absl-py "biopython==1.81" chex immutabledict ml-collections \
  pandas scipy mock "protobuf<5" joblib matplotlib
$PIP --no-deps -e $T/alphafold_dm
$E/bin/pip check || true
$E/bin/pip freeze | grep -iE '^(jax|jaxlib|jax-cuda12|nvidia-(cuda|cublas|cudnn|nvjitlink)|dm-haiku|numpy|tensorflow|alphafold|openmm|biopython|chex)'

step 5 "params link (params -> .) in shared af2 weights dir (weights downloaded by install_af2 / dl_af2_params_parallel)"
W=<DATA_ROOT>/pd/weights/af2
[ -e $W/params ] || ln -s . $W/params
ls $W | head -20

step 6 "verify (CPU only): import packages used by AFhall + param file presence"
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu AF2_CODE_DIR=$T/alphafold_dm AF2_DATA_DIR=$W $E/bin/python - <<'PY'
import sys, os
sys.path[:0] = ["<DATA_ROOT>/pd/tools/afhall/modules", "<DATA_ROOT>/pd/tools/afhall"]
import jax, haiku, tensorflow as tf, openmm, alphafold
from alphafold.model import data, config, model
from alphafold.relax import relax
import af2_net, losses, protein, mutations, af2_multistate_util
print("jax", jax.__version__, "haiku", haiku.__version__, "tf", tf.__version__, "openmm", openmm.__version__)
f = "<DATA_ROOT>/pd/weights/af2/params/params_model_4_ptm.npz"
print("params model_4_ptm:", os.path.exists(f))
PY
echo "[$(date -u +%H:%M:%S) UTC] DONE install"
