#!/bin/bash
# Install Miniforge + PyTorch (CUDA) into <DATA_ROOT>. Resumable: skips finished steps.
set -eo pipefail
export TZ=UTC
P=<DATA_ROOT>/miniforge3
step(){ echo "[$(date -u +%H:%M:%S) UTC] STEP $1"; }
cd <DATA_ROOT>
step "1/5 download Miniforge"
if [ ! -x $P/bin/conda ]; then
  wget -q --show-progress --progress=dot:giga -O Miniforge3.sh https://mirrors.tuna.tsinghua.edu.cn/github-release/conda-forge/miniforge/LatestRelease/Miniforge3-Linux-x86_64.sh
  step "2/5 install Miniforge"
  bash Miniforge3.sh -b -p $P && rm -f Miniforge3.sh
else echo "already installed"; fi
step "3/5 configure mirrors + shell"
$P/bin/conda config --set show_channel_urls yes
$P/bin/conda config --remove-key channels 2>/dev/null || true
$P/bin/conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/
$P/bin/conda config --set auto_activate_base false
grep -q "conda initialize" ~/.bashrc || $P/bin/conda init bash
mkdir -p ~/.config/pip
printf "[global]\nindex-url = https://pypi.tuna.tsinghua.edu.cn/simple\n" > ~/.config/pip/pip.conf
step "4/5 create env 'torch' (python 3.12)"
[ -d $P/envs/torch ] || $P/bin/conda create -y -n torch python=3.12 pip
# HF overrides only inside this env
mkdir -p $P/envs/torch/etc/conda/activate.d
cat > $P/envs/torch/etc/conda/activate.d/hf.sh <<'H'
export HF_HOME=<DATA_ROOT>/hf_cache HF_ENDPOINT=https://hf-mirror.com
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
H
step "5/5 pip install torch (CUDA 12.6 wheels)"
$P/envs/torch/bin/pip install --progress-bar off torch torchvision --index-url https://download.pytorch.org/whl/cu126
step "test"
$P/envs/torch/bin/python - <<'T'
import torch, time
print("torch", torch.__version__, "cuda build", torch.version.cuda, "available", torch.cuda.is_available())
d=torch.device("cuda"); print("gpu", torch.cuda.get_device_name(0))
a=torch.randn(8192,8192,device=d); torch.cuda.synchronize(); t=time.time()
for _ in range(10): b=a@a
torch.cuda.synchronize(); dt=time.time()-t
print("matmul ok, %.1f TFLOPS fp32" % (10*2*8192**3/dt/1e12))
T
step "DONE"
