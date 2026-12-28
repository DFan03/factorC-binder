#!/bin/bash
# N624 binder pipeline (user workflow 2026-11-20): filter FIRST on raw generator output, MPNN/refold only for survivors.
# Stages: gen -> filter1 -> mpnn -> refold -> filter2 -> relax.  Usage: bash run_n624_pipeline.sh <stage> ; env: NSH (shards, default 4), PER (designs/shard, default 25)
# Both generators and all GPU tools hold `flock -s` on the shared lock; no Cys/Pro anywhere (MPNN bias_AA C,P=-100; BoltzGen --inverse_fold_avoid CP).
# Resumable: every stage skips finished pieces (DONE markers / existing outputs). Logs: <DATA_ROOT>/logs/n624_pipe_<stage>.log
set -uo pipefail
export TZ=UTC HF_HOME=<DATA_ROOT>/hf_cache HF_ENDPOINT=https://hf-mirror.com DATA_PATH=<DATA_ROOT>/pd/weights/rfd4_proteina/data_path CUDA_VISIBLE_DEVICES=0
R=${RUN:-<DATA_ROOT>/pd/runs/2026-11-20_N624_pipeline}; NSH=${NSH:-4}; PER=${PER:-25}
H=$(cd "$(dirname "$0")/../.." && pwd); S=$H/scripts/design; M=<DATA_ROOT>/miniforge3/envs; TS="taskset -c 0-47,96-143"
A=$R/armA_boltzgen; B=$R/armB_rfd4; T=<DATA_ROOT>/pd/tools/rfd4_proteina; W=<DATA_ROOT>/pd/weights/boltzgen
MSA=<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3_msa_cache/msa_full/msa_full_data.json
log(){ echo "[$(date -u +%FT%TZ)] $*"; }
mkdir -p $R $A $B <DATA_ROOT>/logs

tmol_parallel() {  # <complex dir> <out dir> [mode raw|shell|fast] : NSH-way parallel tmol over the pdb/cif files, merged tsv
  local d=$1 o=$2 mode=${3:-raw}; mkdir -p $o/parts; rm -f $o/parts/*
  ls $d/*.pdb $d/*.cif 2>/dev/null | awk -v n=${TMOL_PAR:-6} '{print > "'$o'/parts/list_" (NR%n)}'
  for l in $o/parts/list_*; do k=${l##*_}
    ( exec 9><DATA_ROOT>/tmp/gpu.lock; flock -s 9; cd <DATA_ROOT>/tmp
      $TS $M/rfd4/bin/python $S/tmol_n624_energy.py --mode $mode --out $o/parts/tmol_$k.tsv ${WRITE:+--write-dir $o/relaxed} $(cat $l) > $o/parts/tmol_$k.log 2>&1 ) &
  done; wait
  head -1 $(ls $o/parts/tmol_*.tsv | head -1) > $o/tmol_$mode.tsv; for f in $o/parts/tmol_*.tsv; do tail -n +2 $f; done >> $o/tmol_$mode.tsv
  log "tmol $mode: $(tail -n +2 $o/tmol_$mode.tsv | wc -l) designs"
}

stage_gen() {
  [ -d $R/target ] || cp -r <DATA_ROOT>/pd/runs/2026-11-20_N624_dryrun20_archive/target $R/target
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
    [ "$(ps -o user= -p $p | tr -d ' ')" = "$(id -un)" ] || { log "ABORT foreign GPU process $p"; exit 3; }; done
  sed "s#__TARGET_CIF__#$R/target/target_rfd4.cif#" $H/configs/design/rfd4_N624.yaml > $B/spec.yaml
  sed "s#__TARGET_PDB__#$R/target/target_Sushi4_574-636.pdb#" $H/configs/design/boltzgen_N624.yaml > $A/spec.yaml
  t0=$(date +%s); log "gen: $NSH shards x $PER designs per generator, both generators concurrently"
  for k in $(seq 0 $((NSH-1))); do
    [ -f $B/shard$k/GEN_DONE ] || ( mkdir -p $B/shard$k; exec 9><DATA_ROOT>/tmp/gpu.lock; flock -s 9; cd $T
      OMP_NUM_THREADS=8 $TS $M/rfd4/bin/rfd4-generate inputs=$B/spec.yaml num_replicates=$PER batch_size=${BS:-5} seed=$k out_dir=$B/shard$k/out compile_lengths=null '~metrics' > $B/shard$k/rfd4.log 2>&1 \
        && date +%s > $B/shard$k/GEN_DONE ) &
    [ -f $A/shard$k/RUN_DONE ] || ( mkdir -p $A/shard$k; exec 9><DATA_ROOT>/tmp/gpu.lock; flock -s 9
      source <DATA_ROOT>/miniforge3/etc/profile.d/conda.sh; conda activate boltzgen; OMP_NUM_THREADS=8
      $TS boltzgen run $A/spec.yaml --output $A/shard$k/out --protocol protein-anything --num_designs $PER --budget $PER --diffusion_batch_size 1 \
        --inverse_fold_num_sequences 1 --inverse_fold_avoid CP --cache $W --use_kernels false --devices 1 --reuse > $A/shard$k/boltzgen.log 2>&1 \
        && date +%s > $A/shard$k/RUN_DONE ) &
  done
  ( while [ $(ls $B/shard*/GEN_DONE $A/shard*/RUN_DONE 2>/dev/null | wc -l) -lt $((2*NSH)) ]; do
      r=$(ls $B/shard*/out/inference_samples/*/*_generated.cif 2>/dev/null | wc -l); b=$(ls $A/shard*/out/intermediate_designs/spec_*.cif 2>/dev/null | wc -l)
      bf=$(ls $A/shard*/out/final_ranked_designs/all_designs_metrics.csv 2>/dev/null | wc -l)
      log "gen progress: RFD4 backbones $r/$((NSH*PER)) | BoltzGen design-step $b/$((NSH*PER)) (shards finished $bf/$NSH) | elapsed $(( $(date +%s)-t0 )) s | gpu $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader) | load $(cut -d' ' -f1 /proc/loadavg)"
      sleep 30; done ) &
  wait; log "gen done in $(( $(date +%s)-t0 )) s"
}

prep_rfd4() { source <DATA_ROOT>/miniforge3/etc/profile.d/conda.sh; conda activate mpnn; mkdir -p $B/complexes
  for k in $(seq 0 $((NSH-1))); do
    python -I $S/rfd4_to_mpnn_input.py $B/shard$k/out/inference_samples $B/shard$k/complexes > /dev/null
    for f in $B/shard$k/complexes/*.pdb; do cp $f $B/complexes/s${k}_$(basename $f); done; done
  log "filter1 inputs: RFD4 $(ls $B/complexes/*.pdb | wc -l)"
  tmol_parallel $B/complexes $B/tmol raw; $TS $M/rfd4/bin/python $S/backbone_checks.py $B/tmol/backbone_checks.tsv 32 $B/complexes/*.pdb; }
prep_bg() { source <DATA_ROOT>/miniforge3/etc/profile.d/conda.sh; conda activate mpnn; mkdir -p $A/complexes_bb $A/complexes_if
  for k in $(seq 0 $((NSH-1))); do
    python $S/boltzgen_collect.py $A/shard$k/out $A/shard$k bg${k}_ designs_gen.tsv
    cp $A/shard$k/complexes_bb/*.pdb $A/complexes_bb/; cp $A/shard$k/complexes_if/*.pdb $A/complexes_if/; done
  head -1 $A/shard0/designs_gen.tsv > $A/designs_gen.tsv; for k in $(seq 0 $((NSH-1))); do tail -n +2 $A/shard$k/designs_gen.tsv; done >> $A/designs_gen.tsv
  log "filter1 inputs: BoltzGen $(ls $A/complexes_bb/*.pdb | wc -l)"
  tmol_parallel $A/complexes_bb $A/tmol raw; $TS $M/rfd4/bin/python $S/backbone_checks.py $A/tmol/backbone_checks.tsv 32 $A/complexes_bb/*.pdb; }
stage_filter1() { source <DATA_ROOT>/miniforge3/etc/profile.d/conda.sh; conda activate mpnn
  case ${ARM:-both} in rfd4) prep_rfd4;; bg) prep_bg;; both) prep_rfd4; prep_bg;; esac
  python $S/filter1.py $R $R/filter1_N624.tsv | tee $R/filter1_funnel.txt; }

# survivors of filter1 for an arm (both_pass=1); BoltzGen capped to the top CAPBG by tmol N624 energy
survivors() { python3 $S/survivors.py $R/filter1_N624.tsv $1 ${CAPBG:-20}; }
mpnn_one() { pdb=$1; d=$(basename $pdb .pdb); [ -f $OUTD/mpnn/$d/seqs/$d.fa ] && return 0; cd <DATA_ROOT>/pd/tools/LigandMPNN
  L=$(awk '$1=="ATOM"&&$3=="CA"&&substr($0,22,1)=="B"' $pdb | wc -l); red=$(seq -s' ' 1 $L | sed 's/\([0-9]\+\)/B\1/g')
  $M/mpnn/bin/python run.py --model_type protein_mpnn --seed 111 --pdb_path $pdb --out_folder $OUTD/mpnn/$d \
    --checkpoint_protein_mpnn <DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/proteinmpnn_v_48_020.pt \
    --redesigned_residues "$red" --bias_AA "C:-100,P:-100" --number_of_batches 2 --batch_size 1 --temperature 0.1 > $OUTD/mpnn_$d.log 2>&1
  echo "$(date -u +%FT%TZ) mpnn done $d"; }
export -f mpnn_one; export M

stage_mpnn() { source <DATA_ROOT>/miniforge3/etc/profile.d/conda.sh; conda activate mpnn
  for arm in RFD4 BoltzGen; do
    if [ $arm = RFD4 ]; then OUTD=$B; CX=$B/complexes; else OUTD=$A; CX=$A/complexes_if; fi; export OUTD
    ds=$(survivors $arm); [ -z "$ds" ] && { log "$arm: no survivors"; continue; }; log "$arm MPNN on $(echo $ds | wc -w) survivors"
    for d in $ds; do echo $CX/$d.pdb; done | taskset -c 0-47,96-143 env OMP_NUM_THREADS=2 xargs -P ${MPNN_PAR:-16} -I{} bash -c 'mpnn_one {}'
    python $S/collect_mpnn.py $arm $OUTD $CX $OUTD/designs_mpnn.tsv $ds
  done
  [ -f $A/designs_mpnn.tsv ] && python $S/survivors.py $R/filter1_N624.tsv BoltzGen ${CAPBG:-20} own $A/designs_gen.tsv $A/designs_mpnn.tsv   # BoltzGen's own IF sequence kept as extra entry
  (cat $B/designs_mpnn.tsv; [ -f $A/designs_mpnn.tsv ] && tail -n +2 $A/designs_mpnn.tsv) > $R/designs_stage2.tsv; log "stage2 designs: $(tail -n +2 $R/designs_stage2.tsv | wc -l)"; }

stage_refold() { mkdir -p $R/refold; python3 $S/make_af3_inputs.py $R/designs_stage2.tsv $MSA $R/refold/af3_in 1
  bash $S/run_af3_parallel.sh $R/refold/af3_in $R/refold/af3_out ${AF3_W:-8}; }

case ${1:-} in gen) stage_gen;; filter1) stage_filter1;; mpnn) stage_mpnn;; refold) stage_refold;; *) echo "stages: gen filter1 (mpnn refold filter2 relax: next wave)"; exit 1;; esac
