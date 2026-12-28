#!/bin/bash
# Install Boltz v2.2.1 (env boltz2) + Boltz-2 weights via hf-mirror. Resumable: skips finished steps.
# Log: <DATA_ROOT>/logs/install_boltz2.log (stdout of the launcher). No MSA server, no sequence leaves the server.
set -eo pipefail
export TZ=UTC OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 MAX_JOBS=32
P=<DATA_ROOT>/miniforge3
T=<DATA_ROOT>/pd/tools/boltz2
W=<DATA_ROOT>/pd/weights/boltz2
ENV=$P/envs/boltz2
TAG=v2.2.1
step(){ echo "[$(date -u +%H:%M:%S) UTC] STEP $1"; }
mkdir -p <DATA_ROOT>/pd/tools <DATA_ROOT>/tmp "$W" <DATA_ROOT>/logs

step "1/6 get source $TAG"
if [ ! -f "$T/pyproject.toml" ]; then
  rm -rf "$T"
  if ! timeout 120 git clone --depth 1 --branch $TAG https://github.com/jwohlwend/boltz.git "$T"; then
    echo "git clone failed (github.com:443 times out from this server); fallback: codeload tarball"
    rm -rf "$T"; mkdir -p "$T"
    curl -fsSL --retry 3 -o <DATA_ROOT>/tmp/boltz-$TAG.tar.gz https://codeload.github.com/jwohlwend/boltz/tar.gz/refs/tags/$TAG
    gzip -dc <DATA_ROOT>/tmp/boltz-$TAG.tar.gz | git get-tar-commit-id > "$T/COMMIT_ID"
    tar xzf <DATA_ROOT>/tmp/boltz-$TAG.tar.gz -C "$T" --strip-components=1
  fi
else echo "source present"; fi
echo "commit: $( (cd "$T" && git rev-parse HEAD 2>/dev/null) || cat "$T/COMMIT_ID")"

step "2/6 create env boltz2 (python 3.11)"
[ -x $ENV/bin/python ] || $P/bin/conda create -y -n boltz2 python=3.11 pip
mkdir -p $ENV/etc/conda/activate.d
cat > $ENV/etc/conda/activate.d/hf.sh <<'H'
export HF_HOME=<DATA_ROOT>/hf_cache HF_ENDPOINT=https://hf-mirror.com
export BOLTZ_CACHE=<DATA_ROOT>/pd/weights/boltz2
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
H

step "3/6 pip install torch 2.7.1 (cu126)"
if ! $ENV/bin/python -c "import torch,sys; sys.exit(torch.__version__!='2.7.1+cu126')" 2>/dev/null; then
  $ENV/bin/pip install --progress-bar off torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
else echo "torch ok"; fi

step "4/6 pip install boltz[cuda] (editable)"
if ! $ENV/bin/pip show boltz >/dev/null 2>&1; then
  # constraint: keep torch 2.7.1+cu126 (unconstrained resolver pulls torch 2.15 + cu13 libs, unusable on driver 570)
  printf "torch==2.7.1\n" > <DATA_ROOT>/tmp/boltz2_constraints.txt
  $ENV/bin/pip install --progress-bar off -c <DATA_ROOT>/tmp/boltz2_constraints.txt -e "$T[cuda]"
else echo "boltz present"; fi
$ENV/bin/pip check || echo "PIP CHECK REPORTED PROBLEMS"
$ENV/bin/pip freeze | head -60

step "5/6 weights from hf-mirror into $W"
dl(){ # url file expected_size
  local sz=0; [ -f "$W/$2" ] && sz=$(stat -c %s "$W/$2")
  if [ "$sz" != "$3" ]; then wget -c -nv --show-progress --progress=dot:giga -O "$W/$2" "$1" || wget -c -nv --progress=dot:giga -O "$W/$2" "$1"; fi
  [ "$(stat -c %s "$W/$2")" = "$3" ] || { echo "SIZE MISMATCH $2"; exit 1; }
}
M=https://hf-mirror.com/boltz-community
dl $M/boltz-2/resolve/main/boltz2_conf.ckpt boltz2_conf.ckpt 2286561469
dl $M/boltz-2/resolve/main/boltz2_aff.ckpt boltz2_aff.ckpt 2062139170
dl $M/boltz-2/resolve/main/mols.tar mols.tar 1855662080
# ccd.pkl: size not given in brief; just require non-trivial
[ -s "$W/ccd.pkl.done" ] || { wget -c -nv --progress=dot:giga -O "$W/ccd.pkl" $M/boltz-1/resolve/main/ccd.pkl && touch "$W/ccd.pkl.done"; }
[ -d "$W/mols" ] || tar xf "$W/mols.tar" -C "$W"
ls -l "$W"
echo "mols entries: $(ls "$W/mols" | wc -l)"
step "6/6 sha256"
( cd "$W" && sha256sum boltz2_conf.ckpt boltz2_aff.ckpt mols.tar ccd.pkl | tee SHA256SUMS )
step "DONE"
