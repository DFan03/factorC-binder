#!/bin/bash
# Install StaB-ddG (MIT, env `stabddg`) and ThermoMPNN-D (MIT, env `thermompnn`). Resumable: skips finished steps.
# Code is cloned on the Mac at pinned SHAs and rsynced to <DATA_ROOT>/pd/tools/ (server has no GitHub access):
#   StaB-ddG    b19a5d72637a6b581b16f38af39383658e5ae1a5
#   ThermoMPNN  370f76ec62bd929f7425e311d8df04a0d094990f
#   ThermoMPNN-D df9a75aaddb674a7c4c193005031fc0536d325fb
# Dossiers: docs/tool_dossiers/stab_ddg.md, docs/tool_dossiers/thermompnnd.md
# Run detached: setsid nohup bash <this> > <DATA_ROOT>/logs/install_stabddg_thermompnnd.log 2>&1 < /dev/null &
set -eo pipefail
export TZ=UTC OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 WANDB_MODE=disabled
P=<DATA_ROOT>/miniforge3
T=<DATA_ROOT>/pd/tools
TUNA=https://pypi.tuna.tsinghua.edu.cn/simple
export TMPDIR=<DATA_ROOT>/tmp PIP_CACHE_DIR=<DATA_ROOT>/tmp/pip_cache_ddg
mkdir -p $TMPDIR $PIP_CACHE_DIR
N=6
step(){ echo "[$(date -u +%H:%M:%S) UTC] STEP $1/$N $2"; }

step 1 "verify StaB-ddG weights (sha256 from dossier)"
cd $T/StaB-ddG
cat > $TMPDIR/stab.sha <<EOF
7af52d090172c230c7f0e9d21e02203f6b3a38b16db58d3c7a3960e0a9a6e31a  model_ckpts/proteinmpnn.pt
51a0feb6f9e4f296dbd31db2470c2b8d917d10f64f1302ae63650f43095e348f  model_ckpts/stabddg.pt
dc645acee165a7d6072699e9ff6278f695fa5f88a0f85cfb42c28cd2380a32eb  model_ckpts/stability_finetuned.pt
EOF
sha256sum -c $TMPDIR/stab.sha

step 2 "env stabddg (py3.10, torch 2.6.0 cu126, biopython added: README omits it)"
if [ ! -x $P/envs/stabddg/bin/python ]; then
  $P/bin/conda create -y -n stabddg python=3.10 pip
fi
E1=$P/envs/stabddg/bin
if ! $E1/python -c "import torch,Bio,pandas,tqdm" 2>/dev/null; then
  $E1/pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
  $E1/pip install -i $TUNA numpy pandas==2.3.0 tqdm==4.67.1 biopython==1.85 scipy==1.15.3
fi
$E1/python -c "import torch,Bio;print('stabddg env: torch',torch.__version__,'cuda',torch.version.cuda,'biopython',Bio.__version__)"

step 3 "env thermompnn (py3.10, torch 2.5.1 cu124: avoids torch>=2.6 weights_only default, dossier P6)"
if [ ! -x $P/envs/thermompnn/bin/python ]; then
  $P/bin/conda create -y -n thermompnn python=3.10 pip
fi
E2=$P/envs/thermompnn/bin
if ! $E2/python -c "import torch,pytorch_lightning,omegaconf,Bio,scipy,wandb" 2>/dev/null; then
  $E2/pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
  $E2/pip install -i $TUNA "numpy<2.3" pandas scipy tqdm joblib biopython omegaconf wandb "pytorch-lightning>=2.4,<2.7" torchmetrics
fi
$E2/python -c "import torch,pytorch_lightning as pl;print('thermompnn env: torch',torch.__version__,'lightning',pl.__version__)"

step 4 "ThermoMPNN-D local.yaml thermompnn_dir (dossier P5: hard-coded /proj path)"
Y=$T/ThermoMPNN-D/examples/configs/local.yaml
[ -f $Y.orig ] || cp $Y $Y.orig
sed -i "s#^\( *thermompnn_dir:\).*#\1 $T/ThermoMPNN-D#" $Y
grep -n thermompnn_dir $Y

step 5 "smoke StaB-ddG: 1AO7 example from README (CPU/GPU auto)"
cd $T/StaB-ddG
rm -rf $TMPDIR/stab_smoke && mkdir -p $TMPDIR/stab_smoke && cp -r examples/one_mutation/1AO7.pdb $TMPDIR/stab_smoke/
CUDA_VISIBLE_DEVICES=0 taskset -c 0-47,96-143 $E1/python run_stabddg.py --pdb_path $TMPDIR/stab_smoke/1AO7.pdb \
  --mutation EA63Q,QD30V,KA66A --chains ABC_DE --seed 0
ls $TMPDIR/stab_smoke/1AO7_output 2>/dev/null || ls
cat $TMPDIR/stab_smoke/1AO7_output/output.csv 2>/dev/null || cat 1AO7_output/output.csv

step 6 "smoke ThermoMPNN-D: 1VII single-mode, --threshold 100 (dossier pitfall 1)"
cd $T/ThermoMPNN-D
mkdir -p $TMPDIR/tm_smoke
CUDA_VISIBLE_DEVICES=0 taskset -c 0-47,96-143 $E2/python v2_ssm.py --mode single --pdb examples/pdbs/1VII.pdb --threshold 100 --out $TMPDIR/tm_smoke/1VII
ls -la $TMPDIR/tm_smoke | head
echo "[$(date -u +%H:%M:%S) UTC] ALL DONE"
