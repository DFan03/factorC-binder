#!/bin/bash
# Install RFD4-Proteina v0.0.3 (+ tmol via extra) in env `rfd4`, CUDA-12 profile. Resumable: skips finished steps.
# Run detached: setsid nohup bash <this> > <DATA_ROOT>/logs/install_rfd4.log 2>&1 < /dev/null &
set -eo pipefail
export TZ=UTC OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 MAX_JOBS=32 CMAKE_BUILD_PARALLEL_LEVEL=32
export HF_HOME=<DATA_ROOT>/hf_cache HF_ENDPOINT=https://hf-mirror.com
P=<DATA_ROOT>/miniforge3
E=$P/envs/rfd4
T=<DATA_ROOT>/pd/tools/rfd4_proteina
W=<DATA_ROOT>/pd/weights/rfd4_proteina
N=7
step(){ echo "[$(date -u +%H:%M:%S) UTC] STEP $1/$N $2"; }
mkdir -p <DATA_ROOT>/pd/tools <DATA_ROOT>/logs <DATA_ROOT>/tmp $W/data_path
export TMPDIR=<DATA_ROOT>/tmp PIP_CACHE_DIR=<DATA_ROOT>/tmp/pip_cache_rfd4

step 1 "clone v0.0.3"
if [ ! -d $T/.git ]; then
  for i in 1 2 3 4 5; do
    rm -rf $T
    git clone --depth 1 --branch v0.0.3 https://github.com/RosettaCommons/RFD4-Proteina.git $T && break || sleep 10
  done
fi
echo "commit $(git -C $T rev-parse HEAD) (brief expected 6306a210dd17dcae8e4e0f381b5b74a719d9b30e)"
grep -m1 -i "^BSD 3" $T/LICENSE

step 2 "create env rfd4 (python 3.12) + activate.d"
[ -d $E ] || $P/bin/conda create -y -n rfd4 python=3.12 pip
mkdir -p $E/etc/conda/activate.d
cat > $E/etc/conda/activate.d/rfd4.sh <<'H'
export HF_HOME=<DATA_ROOT>/hf_cache HF_ENDPOINT=https://hf-mirror.com
export DATA_PATH=<DATA_ROOT>/pd/weights/rfd4_proteina/data_path
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
H
$E/bin/pip --version
$E/bin/python - <<'PY'
import importlib.metadata as m
v = tuple(int(x) for x in m.version("pip").split(".")[:3])
assert v >= (26, 2, 2), f"pip {v} < 26.2.2 (CA advisory)"
PY

step 3 "install uv, then package with CUDA-12 extra"
if ! $E/bin/python -c "import rfproteina, tmol" 2>/dev/null; then
  $E/bin/pip install --progress-bar off "uv>=0.13.4"
  cd $T
  ok=0
  for try in 1 2 3 4; do
    echo "uv attempt $try"
    if UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple UV_HTTP_TIMEOUT=120 UV_HTTP_RETRIES=5 UV_CACHE_DIR=<DATA_ROOT>/tmp/uv_cache_rfd4 \
       $E/bin/uv pip install --python $E/bin/python --no-sources --torch-backend cu126 \
       --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match -e '.[all-cuda12]'; then ok=1; break; fi
    sleep 5
  done
  if [ $ok = 1 ]; then
    echo "uv install ok"
  else
    echo "uv FAILED -> fallback to plain pip"
    $E/bin/pip install --progress-bar off torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
    $E/bin/pip install --progress-bar off -e '.[all-cuda12]'
  fi
else echo "already installed"; fi

step 4 "pip check + versions"
cd $T
$E/bin/pip check
$E/bin/pip freeze | grep -i -E "^(torch|tmol|cuequivariance|peft|hydra-core|atomworks|rfd4|numpy|biotite|huggingface)" || true

step 5 "weights from mirror at the revision pinned in configs/inference.yaml"
REPO=$(sed -n 's/^hf_ckpt_path: *\([^ #]*\).*/\1/p' $T/configs/inference.yaml)
REV=$(sed -n 's/^hf_ckpt_revision: *\([^ #]*\).*/\1/p' $T/configs/inference.yaml)
echo "repo=$REPO revision=$REV"
[ -n "$REPO" ] && [ -n "$REV" ]
code=$(curl -s -m 60 -o /dev/null -w '%{http_code}' https://hf-mirror.com/api/models/$REPO/revision/$REV)
[ "$code" = 200 ] || { echo "MIRROR LACKS REVISION $REV (http $code): STOP, do not use newer"; exit 3; }
HF=$E/bin/hf; [ -x $HF ] || $E/bin/pip install --progress-bar off "huggingface-hub[cli]"
[ -x $HF ] || HF="$E/bin/python -m huggingface_hub.cli.hf"
echo "download start $(date -u +%H:%M:%S) UTC"
$HF download $REPO config.json model.safetensors --revision $REV
SNAP=$(ls -d $HF_HOME/hub/models--${REPO//\//--}/snapshots/$REV)
ls -laL $SNAP
sha256sum $SNAP/model.safetensors $SNAP/config.json | tee $W/sha256.txt

step 6 "import checks (CPU only)"
cd $T
$E/bin/python - <<'PY'
import torch, tmol, importlib.metadata as m
print("torch", torch.__version__, "cuda build", torch.version.cuda)
print("tmol", m.version("tmol"))
for p in ("tmol-ops-cu12", "cuequivariance-ops-cu12", "cuequivariance-ops-torch-cu12", "rfd4-proteina"):
    print(p, m.version(p))
import rfproteina; print("rfproteina import ok")
PY
$E/bin/rfd4-generate --help > /dev/null && echo "rfd4-generate entrypoint ok"

step 7 "DONE (GPU smoke test is separate: smoke_rfd4_proteina.sh under flock)"
