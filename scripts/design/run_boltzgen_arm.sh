#!/bin/bash
# ARM A dry run: BoltzGen 0.3.2, N designs (default 20), 1 diffusion sample per trunk run, 1 inverse-fold sequence per backbone,
# budget = N (final selection keeps up to N after its own filters). BoltzGen's own folding step is Boltz-2 (0.3.2 has no ESMFold2 step).
# Usage: setsid nohup bash run_boltzgen_arm.sh > <DATA_ROOT>/logs/n624_boltzgen_arm.log 2>&1 < /dev/null &
set -eo pipefail
export TZ=UTC OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 CUDA_VISIBLE_DEVICES=0 HF_HOME=<DATA_ROOT>/hf_cache HF_ENDPOINT=https://hf-mirror.com
R=${RUN:-<DATA_ROOT>/pd/runs/2026-11-20_N624_dryrun}; A=$R/armA_boltzgen; N=${N:-20}
H=$(cd "$(dirname "$0")/../.." && pwd); W=<DATA_ROOT>/pd/weights/boltzgen
log(){ echo "[$(date -u +%FT%TZ)] $*"; }
mkdir -p $A
source <DATA_ROOT>/miniforge3/etc/profile.d/conda.sh && conda activate boltzgen
exec 9><DATA_ROOT>/tmp/gpu.lock; flock -s 9
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
  [ "$(ps -o user= -p $p | tr -d ' ')" = "$(id -un)" ] || { log "ABORT: foreign GPU process $p"; exit 3; }; done
sed "s#__TARGET_PDB__#$R/target/target_Sushi4_574-636.pdb#" $H/configs/design/boltzgen_N624.yaml > $A/spec.yaml
boltzgen check $A/spec.yaml > $A/check.log 2>&1 || { log "spec check failed"; tail -20 $A/check.log; exit 2; }
t0=$(date +%s); log "boltzgen run N=$N"
taskset -c 0-47,96-143 boltzgen run $A/spec.yaml --output $A/out --protocol protein-anything --num_designs $N --budget $N \
  --diffusion_batch_size 1 --inverse_fold_num_sequences 1 --inverse_fold_avoid CP --cache $W --use_kernels ${KERNELS:-auto} --devices 1 --reuse > $A/boltzgen.log 2>&1
echo $(( $(date +%s)-t0 )) > $A/RUN_DONE; log "boltzgen done in $(cat $A/RUN_DONE) s"
