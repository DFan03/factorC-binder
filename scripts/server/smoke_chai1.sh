#!/bin/bash
# Chai-1 GPU smoke test: public ubiquitin, single-sequence (NO MSA server). Run under: flock <DATA_ROOT>/tmp/gpu.lock bash smoke_chai1.sh
set -eo pipefail
export TZ=UTC OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 DISABLE_PANDERA_IMPORT_WARNING=True
source <DATA_ROOT>/miniforge3/bin/activate chai1
D=<DATA_ROOT>/pd/runs/install_tests/chai1
cd $D
echo "[$(date -u +%H:%M:%S) UTC] nvidia-smi before"; nvidia-smi
# stop if any compute process of another user is on the GPU
for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
  u=$(ps -o user= -p "$pid" | tr -d ' ')
  [ "$u" = "$(id -un)" ] || { echo "GPU BUSY with another user's process (pid $pid, user $u): STOP"; exit 3; }
done
printf '>protein|name=ubq\nMQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG\n' > ubq.fasta
rm -rf out
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> gpumem.log; sleep 2; done ) & MON=$!
trap 'kill $MON 2>/dev/null || true' EXIT
t0=$(date +%s)
CUDA_VISIBLE_DEVICES=0 taskset -c 0-47,96-143 chai-lab fold ubq.fasta out --num-trunk-recycles 1 --num-diffn-timesteps 50 --num-diffn-samples 1 --no-use-msa-server
echo "runtime_s=$(( $(date +%s) - t0 ))"
echo "peak_gpu_mem_MiB=$(sort -n gpumem.log | tail -1)"
ls -l out
for f in out/*.npz; do python -I -c "import numpy as n,sys; d=n.load(sys.argv[1]); print({k:d[k] for k in d.files if k in ('aggregate_score','ptm','iptm','has_inter_chain_clashes')})" $f; done
python <DATA_ROOT>/protein-design/scripts/server/ubq_rmsd.py out/pred.model_idx_0.cif 1UBQ.pdb
grep -ci colabfold <(cat <DATA_ROOT>/logs/smoke_chai1.log) || true
echo "[$(date -u +%H:%M:%S) UTC] nvidia-smi after"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv
