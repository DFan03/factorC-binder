#!/bin/bash
# GPU smoke test for env rfd4 (public shipped monomer benchmark only, no metrics, no network except the HF mirror cache).
#   flock <DATA_ROOT>/tmp/gpu.lock bash smoke_rfd4_proteina.sh
set -eo pipefail
export TZ=UTC OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 CUDA_VISIBLE_DEVICES=0
export HF_HOME=<DATA_ROOT>/hf_cache HF_ENDPOINT=https://hf-mirror.com
export DATA_PATH=<DATA_ROOT>/pd/weights/rfd4_proteina/data_path
E=<DATA_ROOT>/miniforge3/envs/rfd4/bin
T=<DATA_ROOT>/pd/tools/rfd4_proteina
O=<DATA_ROOT>/pd/runs/install_tests/rfd4
mkdir -p $O
echo "[$(date -u +%H:%M:%S) UTC] nvidia-smi before"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv; nvidia-smi --query-gpu=memory.used --format=csv
if [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" != 0 ]; then echo "GPU NOT IDLE: STOP"; exit 4; fi
cd $T
/usr/bin/time -v taskset -c 0-47,96-143 $E/rfd4-generate inputs=$T/data/benchmarks/monomer subset_to_examples=monomer-short \
  num_replicates=1 seed=0 out_dir=$O compile_lengths=null '~metrics' 2>&1 | tee $O/generate.log | tail -n 80
echo "== binder smoke (public PD-L1 spec shipped in repo, 5o45 cropped)"
cat > <DATA_ROOT>/tmp/rfd4_binder.yaml <<Y
binder:
  input: $T/docs/examples/inputs/5o45_cropped.cif.zst
  contig: "50-120, /0, A17-131"
  conditions:
    C_CRDGRP: {1: [{select: "sel('A/*/*/[N,CA,C,O]')"}]}
    C_SEQ: {true: [{select: "sel('A')"}]}
Y
/usr/bin/time -v taskset -c 0-47,96-143 $E/rfd4-generate inputs=<DATA_ROOT>/tmp/rfd4_binder.yaml num_replicates=1 seed=0 out_dir=$O/binder compile_lengths=null '~metrics' 2>&1 | tee $O/binder.log | tail -n 40
echo "== outputs"; find $O -type f | head -30
echo "== tmol cuda check"
$E/python - <<'PY'
import torch, tmol
print("tmol", tmol.__file__, "cuda", torch.cuda.is_available(), "max_mem_GB", torch.cuda.max_memory_allocated()/1e9)
PY
echo "[$(date -u +%H:%M:%S) UTC] nvidia-smi after"; nvidia-smi --query-compute-apps=pid --format=csv
echo SMOKE_DONE
