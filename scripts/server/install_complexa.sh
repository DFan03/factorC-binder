#!/bin/bash
# Install Proteina-Complexa (ligand-target generator only) in a manual Python 3.12 conda env `complexa`.
# NO uv, NO Docker. glibc 2.31 (Ubuntu 20.04). 1-day timebox (user decision 2026-11-26); drop Arm 1B if blocked.
# Code: cloned on the Mac at 618a5a0b34a5b038e8c124315f395273d71537ff, rsynced to <DATA_ROOT>/pd/tools/Proteina-Complexa.
# Dossier: docs/tool_dossiers/proteina_complexa.md section 3. Skipped on purpose: ProDy (cp312 wheel needs glibc 2.35,
# unused in src/), JAX/colabdesign, tmol, rc-foundry, modin. Weights: scripts/server/dl_complexa_weights.sh.
# Run detached: setsid nohup bash <this> > <DATA_ROOT>/logs/install_complexa.log 2>&1 < /dev/null &
set -eo pipefail
export TZ=UTC OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 WANDB_MODE=disabled
P=<DATA_ROOT>/miniforge3
T=<DATA_ROOT>/pd/tools/Proteina-Complexa
E=$P/envs/complexa/bin
TUNA=https://pypi.tuna.tsinghua.edu.cn/simple
export TMPDIR=<DATA_ROOT>/tmp PIP_CACHE_DIR=<DATA_ROOT>/tmp/pip_cache_complexa
mkdir -p $TMPDIR $PIP_CACHE_DIR
N=6
step(){ echo "[$(date -u +%H:%M:%S) UTC] STEP $1/$N $2"; }

step 1 "conda env complexa (python 3.12 exactly)"
[ -x $E/python ] || $P/bin/conda create -y -n complexa python=3.12 pip
$E/python --version

step 2 "torch 2.7.0+cu126 (official wheel index, fast from server)"
if ! $E/python -c "import torch;assert torch.__version__.startswith('2.7.0')" 2>/dev/null; then
  $E/pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu126
fi
$E/python -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda)"

step 3 "dependencies from pyproject.toml, WITHOUT ProDy (glibc>=2.35 wheel only; not imported)"
cd $T
if ! $E/python -c "import editables, atomworks, lightning, hydra, biotite, rdkit, hatchling" 2>/dev/null; then
  $E/pip install -i $TUNA -c env/constraints.txt \
    "python-dotenv>=1.2.2,<2" "einops>=0.7,<1" dm-tree==0.1.8 loguru==0.7.2 "numpy>=1.23.5,<2" tqdm==4.66.4 \
    joblib==1.4.2 rich==14.0.0 omegaconf pydantic rich-click multipledispatch wget==3.2 \
    "lightning>=2.5.0,<2.6" hydra-core==1.3.1 ml-collections==0.1.1 jaxtyping loralib "transformers>=5.3.0" \
    "pandas>=2.3.0" "scipy>=1.13.1,<2" h5py xarray "deepdiff>=8.6.1" plotly seaborn scikit-learn \
    "atomworks[ml,openbabel]==3.0.4" biopandas==0.5.1 biopython biotite==1.6.0 cpdb-protein==0.2.0 \
    mdtraj==1.10.2 wandb==0.23.1 hatchling editables
fi

step 4 "project (editable, --no-deps) + graphein 1.7.7 (--no-deps)"
if ! $E/python -c "import proteinfoundation" 2>/dev/null; then
  $E/pip install -i $TUNA --no-deps --no-build-isolation -e .
fi
if ! $E/python -c "import graphein.protein.resi_atoms, graphein.utils.dependencies" 2>/dev/null; then
  $E/pip install -i $TUNA --no-deps graphein==1.7.7
fi

step 5 "torch_scatter prebuilt wheel (fallback to CUDA source build if glibc 2.31 load fails)"
if ! $E/python -c "import torch_scatter" 2>/dev/null; then
  if ! $E/pip install torch_scatter --only-binary=:all: -f https://data.pyg.org/whl/torch-2.7.0+cu126.html \
    || ! $E/python -c "import torch_scatter" 2>/dev/null; then
    echo "Prebuilt torch_scatter wheel unreachable or failed glibc load; building torch_scatter==2.1.2 from source for sm_80..."
    $E/pip uninstall -y torch_scatter >/dev/null 2>&1 || true
    CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH TORCH_CUDA_ARCH_LIST="8.0" FORCE_CUDA=1 \
      $E/pip install -i $TUNA --no-binary=torch_scatter --no-build-isolation torch_scatter==2.1.2 \
      || { echo "BLOCKER: torch_scatter prebuilt wheel and source build both failed"; exit 3; }
  fi
fi
$E/python -c "import torch_scatter;print('torch_scatter',torch_scatter.__version__)"

step 6 "weights SHA-256 + smoke test (env/smoke_test.py --minimal --cuda) + pip check + freeze"
sha256sum -c - <<'EOF'
8175213eac5ec6433fed1756d055ce3f867129bfdb033040e1a0560ca558bfe5  <DATA_ROOT>/pd/weights/proteina_complexa/complexa_ligand.ckpt
898da17022cdeaaaea7caace41c8b6fe7bfcb78be4876b0113127eb9bb1527e6  <DATA_ROOT>/pd/weights/proteina_complexa/complexa_ligand_ae.ckpt
EOF
CUDA_VISIBLE_DEVICES=0 taskset -c 0-47,96-143 $E/python env/smoke_test.py --minimal --cuda
$E/python -c "import proteinfoundation, proteinfoundation.generate; print('import generate OK')"
$E/pip check || true
$E/pip freeze > $T/env_freeze_$(date -u +%Y%m%d).txt
$E/complexa --help | head -15
echo "[$(date -u +%H:%M:%S) UTC] ALL DONE"
