#!/bin/bash
# ARM B dry run: RFD4-Proteina backbones (N=${N:-20}) -> ProteinMPNN (2 seq/backbone, target fixed). Resumable by stage markers.
# Usage: setsid nohup bash run_rfd4_arm.sh > <DATA_ROOT>/logs/n624_rfd4_arm.log 2>&1 < /dev/null &
set -eo pipefail
export TZ=UTC OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 CUDA_VISIBLE_DEVICES=0
export HF_HOME=<DATA_ROOT>/hf_cache HF_ENDPOINT=https://hf-mirror.com DATA_PATH=<DATA_ROOT>/pd/weights/rfd4_proteina/data_path
R=${RUN:-<DATA_ROOT>/pd/runs/2026-11-20_N624_dryrun}; A=$R/armB_rfd4; N=${N:-20}
H=$(cd "$(dirname "$0")/../.." && pwd)
T=<DATA_ROOT>/pd/tools/rfd4_proteina; M=<DATA_ROOT>/miniforge3/envs
TS="taskset -c 0-47,96-143"
log(){ echo "[$(date -u +%FT%TZ)] $*"; }
mkdir -p $A
exec 9><DATA_ROOT>/tmp/gpu.lock; flock -s 9
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
  [ "$(ps -o user= -p $p | tr -d ' ')" = "$(id -un)" ] || { log "ABORT: foreign GPU process $p"; exit 3; }; done
[ -f $R/target/target_rfd4.cif ] || $M/rfd4/bin/python $H/scripts/design/pdb_to_cif.py $R/target/target_Sushi4_574-636.pdb $R/target/target_rfd4 2>&1 | tail -1
sed "s#__TARGET_CIF__#$R/target/target_rfd4.cif#" $H/configs/design/rfd4_N624.yaml > $A/spec.yaml
if [ ! -f $A/GEN_DONE ]; then
  log "RFD4 generate $N backbones (progress: files in $A/out/inference_samples)"; t0=$(date +%s)
  cd $T; $TS $M/rfd4/bin/rfd4-generate inputs=$A/spec.yaml num_replicates=$N batch_size=${BS:-5} seed=0 out_dir=$A/out compile_lengths=null '~metrics' > $A/rfd4.log 2>&1
  echo $(( $(date +%s)-t0 )) > $A/GEN_DONE; log "RFD4 done in $(cat $A/GEN_DONE) s"
fi
if [ ! -f $A/MPNN_DONE ]; then
  $M/mpnn/bin/python -I $H/scripts/design/rfd4_to_mpnn_input.py $A/out/inference_samples $A/complexes
  t0=$(date +%s); n=0; tot=$(ls $A/complexes/*.pdb | wc -l)
  # USER RULE 2026-11-20: no Cys/Pro in designed binders -> bias_AA C,P = -100 (this LigandMPNN run.py has no --omit_AAs). Parallel over backbones (CPU), resumable.
  export A M TS; cd <DATA_ROOT>/pd/tools/LigandMPNN
  mpnn_one() { pdb=$1; d=$(basename $pdb .pdb); [ -f $A/mpnn/$d/seqs/$d.fa ] && return 0
    L=$(awk -F'\t' -v d=$d '$1==d{print $2}' $A/complexes/rfd4_manifest.tsv); red=$(seq -s' ' 1 $L | sed 's/\([0-9]\+\)/B\1/g')
    $M/mpnn/bin/python run.py --model_type protein_mpnn --seed 111 --pdb_path $pdb --out_folder $A/mpnn/$d \
      --checkpoint_protein_mpnn <DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/proteinmpnn_v_48_020.pt \
      --redesigned_residues "$red" --bias_AA "C:-100,P:-100" --number_of_batches 2 --batch_size 1 --temperature 0.1 > $A/mpnn_$d.log 2>&1
    echo "$(date -u +%FT%TZ) mpnn done $d"; }
  export -f mpnn_one
  ls $A/complexes/*.pdb | OMP_NUM_THREADS=2 taskset -c 0-47,96-143 xargs -P ${MPNN_PAR:-16} -I{} bash -c 'mpnn_one {}' | tee -a $A/mpnn_progress.log
  echo $(( $(date +%s)-t0 )) > $A/MPNN_DONE
fi
log "ARM B design stage finished"
