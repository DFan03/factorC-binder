#!/bin/bash
# BoltzGen weights via hf-mirror into <DATA_ROOT>/pd/weights/boltzgen (cache dir passed explicitly so nothing lands in ~/.cache). Resumable.
# Affinity checkpoint is skipped (not used by the binder dry run). Log: <DATA_ROOT>/logs/install_boltzgen_weights.log
set -eo pipefail
export TZ=UTC HF_HOME=<DATA_ROOT>/hf_cache HF_ENDPOINT=https://hf-mirror.com
W=<DATA_ROOT>/pd/weights/boltzgen; mkdir -p $W
source <DATA_ROOT>/miniforge3/etc/profile.d/conda.sh && conda activate boltzgen
boltzgen download design-diverse design-adherence inverse-fold folding moldir --cache $W
find $W -type f -printf '%s %p\n' | sort -k2
echo "total: $(du -sh $W | cut -f1)"
( cd $W && find . -type f \( -name '*.ckpt' -o -name '*.zip' \) -print0 | xargs -0 sha256sum ) | tee $W/SHA256SUMS
echo DONE
