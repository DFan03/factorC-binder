#!/bin/bash
# Install the AF2 stack (ColabDesign binder protocol, JAX CUDA12) in env `af2` + AF2 params. NO BindCraft, NO PyRosetta.
# Resumable: every step is skipped when done. Log: <DATA_ROOT>/logs/install_af2.log (stdout redirect by the launcher). UTC.
set -eo pipefail
export TZ=UTC OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 MAX_JOBS=32
P=<DATA_ROOT>/miniforge3
E=$P/envs/af2
T=<DATA_ROOT>/pd/tools
W=<DATA_ROOT>/pd/weights/af2
CD_COMMIT=8fd167defd1b0f98e29f00584ff4f3987e6935dc   # sokrypton/ColabDesign main HEAD 2026-10-14 ("fix for newer JAX")
PARAMS_URL=https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar
PARAMS_BYTES=5587968000
N=6
step(){ echo "[$(date -u +%H:%M:%S) UTC] STEP $1/$N $2"; }
mkdir -p $T $W <DATA_ROOT>/logs <DATA_ROOT>/tmp <DATA_ROOT>/pd/runs/install_tests/af2

step 1 "clone ColabDesign at pinned commit"
if [ "$(git -C $T/ColabDesign rev-parse -q --verify HEAD 2>/dev/null)" != "$CD_COMMIT" ]; then
  rm -rf $T/ColabDesign   # a failed earlier attempt can leave an empty .git
  git init -q $T/ColabDesign
  git -C $T/ColabDesign remote add origin https://github.com/sokrypton/ColabDesign.git
  # repo is 260 MB (notebooks): blobless fetch + sparse checkout of the python package only
  git -C $T/ColabDesign config extensions.partialClone origin
  git -C $T/ColabDesign sparse-checkout set --no-cone /colabdesign /setup.py /LICENSE.txt /README.md
  for i in 1 2 3; do git -C $T/ColabDesign fetch --depth 1 --filter=blob:none origin $CD_COMMIT && break || sleep 10; done
  git -C $T/ColabDesign checkout -q FETCH_HEAD
fi
echo "ColabDesign HEAD $(git -C $T/ColabDesign rev-parse HEAD) (expected $CD_COMMIT)"

step 2 "create env af2 (python 3.10) + activate hook"
[ -d $E ] || $P/bin/conda create -y -n af2 python=3.10 pip
mkdir -p $E/etc/conda/activate.d
cat > $E/etc/conda/activate.d/af2.sh <<'H'
# shared GPU: do not let JAX grab 75% of the 80 GB
export XLA_PYTHON_CLIENT_PREALLOCATE=false TF_CPP_MIN_LOG_LEVEL=2
H

step 3 "pip install jax 0.6.0 cuda12 (nvidia libs capped at 12.8 for driver 570)"
cat > <DATA_ROOT>/tmp/af2_constraints.txt <<'C'
nvidia-cuda-nvcc-cu12<12.9
nvidia-cuda-runtime-cu12<12.9
nvidia-cuda-cupti-cu12<12.9
nvidia-nvjitlink-cu12<12.9
nvidia-cublas-cu12<12.9
C
if ! $E/bin/python -c "import jax; assert jax.__version__=='0.6.0'" 2>/dev/null; then
  $E/bin/pip install --progress-bar off -c <DATA_ROOT>/tmp/af2_constraints.txt "jax[cuda12]==0.6.0"
else echo "jax already installed"; fi

step 4 "pip install ColabDesign deps + ColabDesign (no-deps, editable) + pip check"
$E/bin/pip install --progress-bar off -c <DATA_ROOT>/tmp/af2_constraints.txt "numpy<2" dm-haiku dm-tree absl-py biopython chex \
  immutabledict ml-collections pandas scipy optax joblib matplotlib py3Dmol
$E/bin/pip install --progress-bar off --no-deps -e $T/ColabDesign
$E/bin/pip check
$E/bin/pip freeze | grep -iE '^(jax|jaxlib|jax-cuda12|nvidia-(cuda|cublas|cudnn|nvjitlink)|dm-haiku|numpy|colabdesign|optax|chex)'

step 5 "AF2 params (CC-BY-4.0, ~5.59 GB tar from storage.googleapis.com)"
if [ ! -f $W/params_model_5_ptm.npz ] || [ ! -f $W/params_model_5_multimer_v3.npz ]; then
  wget -c --progress=dot:giga -O $W/alphafold_params_2022-12-06.tar $PARAMS_URL
  SZ=$(stat -c %s $W/alphafold_params_2022-12-06.tar)
  [ "$SZ" -eq "$PARAMS_BYTES" ] || { echo "ERROR tar size $SZ != $PARAMS_BYTES"; exit 1; }
  tar -xf $W/alphafold_params_2022-12-06.tar -C $W
  rm -f $W/alphafold_params_2022-12-06.tar
else echo "params already extracted"; fi
ls -l $W

step 6 "verify (CPU only, no GPU use): imports + params load + sha256"
CUDA_VISIBLE_DEVICES="" $E/bin/python - <<'PY'
import glob, hashlib, os, numpy as np
import jax, haiku, colabdesign
from colabdesign import mk_afdesign_model
fs = sorted(glob.glob("<DATA_ROOT>/pd/weights/af2/*.npz"))
assert len(fs) == 15, f"expected 15 npz (5 model + 5 ptm + 5 multimer_v3), got {len(fs)}"
tot = 0
for f in fs:
    sz = os.path.getsize(f); tot += sz
    with np.load(f) as z: n = len(z.files)
    print(f"OK {sz:>10} {n:>4} arrays {hashlib.sha256(open(f,'rb').read()).hexdigest()} {os.path.basename(f)}")
print("jax", jax.__version__, "haiku", haiku.__version__, "files", len(fs), "total MB %.1f" % (tot/1e6))
PY
echo "[$(date -u +%H:%M:%S) UTC] DONE install"
