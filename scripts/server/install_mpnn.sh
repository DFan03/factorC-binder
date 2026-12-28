#!/bin/bash
# Install ProteinMPNN + LigandMPNN (env `mpnn`). Resumable: each step is skipped when done.
# Log: <DATA_ROOT>/logs/install_mpnn.log (stdout redirect by the launcher). All times UTC.
set -eo pipefail
export TZ=UTC OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 MAX_JOBS=32
P=<DATA_ROOT>/miniforge3
E=$P/envs/mpnn
T=<DATA_ROOT>/pd/tools
W=<DATA_ROOT>/pd/weights/mpnn
N=6
retry(){ for i in 1 2 3 4 5; do "$@" && return 0; echo "retry $i: $*"; rm -rf "${@: -1}"; sleep 15; done; return 1; }
step(){ echo "[$(date -u +%H:%M:%S) UTC] STEP $1/$N $2"; }
mkdir -p $T $W <DATA_ROOT>/logs <DATA_ROOT>/tmp <DATA_ROOT>/pd/runs/install_tests/mpnn

step 1 "clone repos"
[ -d $T/LigandMPNN/.git ] || retry git clone --depth 1 https://github.com/dauparas/LigandMPNN.git $T/LigandMPNN
[ -d $T/ProteinMPNN/.git ] || retry git clone --depth 1 --branch v1.0.1 https://github.com/dauparas/ProteinMPNN.git $T/ProteinMPNN
echo "LigandMPNN HEAD $(git -C $T/LigandMPNN rev-parse HEAD) (expected 26ec57ac976ade5379920dbd43c7f97a91cf82de)"
echo "ProteinMPNN HEAD $(git -C $T/ProteinMPNN rev-parse HEAD) (expected 905b0081f3aa3404d7ac22174bc25710f9995ff8)"

step 2 "create env mpnn (python 3.11) + activate hook"
[ -d $E ] || $P/bin/conda create -y -n mpnn python=3.11 pip
mkdir -p $E/etc/conda/activate.d
cat > $E/etc/conda/activate.d/hf.sh <<'H'
export HF_HOME=<DATA_ROOT>/hf_cache HF_ENDPOINT=https://hf-mirror.com
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
H

step 3 "pip install torch 2.7.1 cu126"
if ! $E/bin/python -c "import torch; assert torch.__version__.startswith('2.7.1')" 2>/dev/null; then
  $E/bin/pip install --progress-bar off torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
else echo "torch already installed"; fi

step 4 "pip install deps (loosened pins; ProDy unpinned: 2.4.1 requires numpy<1.24) + pip check"
$E/bin/pip install --progress-bar off numpy==1.26.4 biopython ProDy scipy ml-collections dm-tree==0.1.8
$E/bin/pip check
$E/bin/pip freeze | grep -iE '^(torch|numpy|prody|biopython|scipy|ml.collections|dm.tree)' 

step 5 "LigandMPNN weights (URLs from get_model_params.sh, 12 parallel resumable curl: single connection is ~10 KB/s)"
D=$W/ligandmpnn_model_params; mkdir -p $D
grep -E '^wget' $T/LigandMPNN/get_model_params.sh | awk '{print $3}' > $W/urls.txt
wc -l < $W/urls.txt
dl(){ f=$D/$(basename "$1"); for i in 1 2 3 4 5 6 7 8; do curl -fsS -C - --retry 3 -o "$f" "$1" && return 0; sleep 5; done; echo "FAILED $1"; return 1; }
export -f dl; export D
xargs -a $W/urls.txt -P 12 -I{} bash -c 'dl {}'
stat -c "%s %n" $D/*.pt
ln -sfn $T/ProteinMPNN $W/proteinmpnn_repo

step 6 "verify weights load + sha256"
$E/bin/python - <<'PY'
import glob, hashlib, os, torch
fs = sorted(glob.glob("<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/*.pt")
            + glob.glob("<DATA_ROOT>/pd/tools/ProteinMPNN/*_model_weights/*.pt"))
assert fs, "no weights found"
tot = 0
for f in fs:
    sz = os.path.getsize(f); assert sz > 0, f"empty {f}"
    torch.load(f, map_location="cpu", weights_only=False)
    h = hashlib.sha256(open(f, "rb").read()).hexdigest()
    tot += sz
    print(f"OK {sz:>10} {h} {f}")
print("n files", len(fs), "total MB %.1f" % (tot / 1e6))
PY
echo "[$(date -u +%H:%M:%S) UTC] DONE install"
