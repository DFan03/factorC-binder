#!/bin/bash
# Install Chai-1 (chai-lab v0.6.1) into env `chai1`. Resumable: every step is skipped if already done.
# Log: <DATA_ROOT>/logs/install_chai1.log (start with setsid nohup, see docs/install_briefs/chai1.md).
set -eo pipefail
export TZ=UTC OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 MAX_JOBS=32
C=<DATA_ROOT>/miniforge3
ENV=$C/envs/chai1
T=<DATA_ROOT>/pd/tools/chai1
W=<DATA_ROOT>/pd/weights/chai1
TAG=v0.6.1
COMMIT=8d5ac0f93e9b6ea4c3a6545c253a6381c0f3694b
B=https://chaiassets.com/chai1-inference-depencencies
N=5
step(){ echo "[$(date -u +%H:%M:%S) UTC] STEP $1"; }
mkdir -p <DATA_ROOT>/logs <DATA_ROOT>/tmp "$W/models_v2" "$W/esm" <DATA_ROOT>/pd/tools

step "1/$N source $TAG"
if [ ! -f "$T/pyproject.toml" ]; then
  # github.com:443 timed out from the server on 2026-11-20; codeload tarball of the same tag works.
  if ! timeout 120 git clone --depth 1 --branch $TAG https://github.com/chaidiscovery/chai-lab.git "$T"; then
    rm -rf "$T"
    wget -q -T 60 -t 3 -O <DATA_ROOT>/tmp/chai-lab-$TAG.tar.gz https://codeload.github.com/chaidiscovery/chai-lab/tar.gz/refs/tags/$TAG
    got=$(gzip -dc <DATA_ROOT>/tmp/chai-lab-$TAG.tar.gz | git get-tar-commit-id)
    [ "$got" = "$COMMIT" ] || { echo "commit mismatch: $got"; exit 1; }
    mkdir -p "$T"; tar xzf <DATA_ROOT>/tmp/chai-lab-$TAG.tar.gz -C "$T" --strip-components=1
    echo "$got" > "$T/COMMIT_ID"
  fi
fi
echo "commit: $(git -C "$T" rev-parse HEAD 2>/dev/null || cat "$T/COMMIT_ID")"

step "2/$N conda env chai1 (python 3.11)"
[ -d $ENV ] || $C/bin/conda create -y -n chai1 python=3.11 pip
mkdir -p $ENV/etc/conda/activate.d
cat > $ENV/etc/conda/activate.d/hf.sh <<'H'
export HF_HOME=<DATA_ROOT>/hf_cache HF_ENDPOINT=https://hf-mirror.com
export CHAI_DOWNLOADS_DIR=<DATA_ROOT>/pd/weights/chai1
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
H

step "3/$N torch 2.6.0 cu126 (repo requirements.in pins torch<2.7, so not 2.7.1)"
if ! $ENV/bin/python -c "import torch,sys; sys.exit(torch.__version__!='2.6.0+cu126')" 2>/dev/null; then
  $ENV/bin/pip install --progress-bar off torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
fi

step "4/$N pip install -e chai_lab + pip check"
$ENV/bin/pip install --progress-bar off -e "$T"
$ENV/bin/pip check
$ENV/bin/pip freeze | grep -i -E "^(torch|chai|rdkit|numpy|gemmi)" || true

step "5/$N weights into $W (wget -c, expected sizes checked)"
fetch(){ # url dest expected_bytes
  local have; have=$(stat -c %s "$2" 2>/dev/null || echo 0)
  if [ "$have" != "$3" ]; then
    wget -c -q --show-progress --progress=dot:giga -T 60 -t 10 -O "$2" "$1"
  fi
  [ "$(stat -c %s "$2")" = "$3" ] || { echo "SIZE MISMATCH $2: $(stat -c %s "$2") != $3"; exit 1; }
  echo "ok $2 $3"
}
sz(){ curl -sI -m 60 "$1" | tr -d '\r' | awk 'tolower($1)=="content-length:"{print $2}' | tail -1; }
for f in conformers_v1.apkl models_v2/trunk.pt models_v2/feature_embedding.pt models_v2/bond_loss_input_proj.pt \
         models_v2/token_embedder.pt models_v2/diffusion_module.pt models_v2/confidence_head.pt; do
  fetch $B/$f "$W/$f" "$(sz $B/$f)"
done
fetch $B/esm2/traced_sdpa_esm2_t36_3B_UR50D_fp16.pt "$W/esm/traced_sdpa_esm2_t36_3B_UR50D_fp16.pt" "$(sz $B/esm2/traced_sdpa_esm2_t36_3B_UR50D_fp16.pt)"
(cd "$W" && sha256sum conformers_v1.apkl models_v2/*.pt esm/*.pt | tee sha256.txt)
ls -l "$W" "$W/models_v2" "$W/esm"
step "DONE"
