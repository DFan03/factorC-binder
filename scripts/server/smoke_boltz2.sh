#!/bin/bash
# GPU smoke test for env boltz2: ubiquitin (public), msa: empty, NO MSA server, offline. Run via:
#   flock <DATA_ROOT>/tmp/gpu.lock bash smoke_boltz2.sh
set -eo pipefail
export TZ=UTC OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1 BOLTZ_CACHE=<DATA_ROOT>/pd/weights/boltz2
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY HF_ENDPOINT
E=<DATA_ROOT>/miniforge3/envs/boltz2/bin
O=<DATA_ROOT>/pd/runs/install_tests/boltz2
mkdir -p $O; cd $O
echo "[$(date -u +%H:%M:%S) UTC] nvidia-smi before"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do   # abort only on processes of other users
  [ "$(stat -c %U /proc/$p 2>/dev/null)" = "$(id -un)" ] || { echo "GPU BUSY: other user's process $p, STOP"; exit 3; }
done
cat > in.yaml <<'Y'
version: 1
sequences:
  - protein:
      id: A
      sequence: MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG
      msa: empty
Y
$E/python -c "import torch;print('torch',torch.__version__,torch.cuda.is_available())"
( while sleep 2; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done > gpumem.log ) & MON=$!
S=$(date +%s)
taskset -c 0-47,96-143 $E/boltz predict in.yaml --no_kernels --out_dir out --accelerator gpu --devices 1 \
  --recycling_steps 1 --sampling_steps 50 --diffusion_samples 1 --num_workers 4 --seed 42
echo "runtime_s $(( $(date +%s) - S ))"
kill $MON 2>/dev/null || true
echo "peak_gpu_mem_MiB (all procs) $(sort -n gpumem.log | tail -1)"
find out -name '*.cif' -o -name 'confidence*.json'
for j in $(find out -name 'confidence*.json'); do cat $j; echo; done
$E/python <DATA_ROOT>/protein-design/scripts/server/boltz2_rmsd.py $(find out -name '*_model_0.cif') <DATA_ROOT>/pd/inputs/public/1UBQ.pdb
echo "[$(date -u +%H:%M:%S) UTC] nvidia-smi after"; nvidia-smi --query-compute-apps=pid --format=csv
echo SMOKE_DONE
