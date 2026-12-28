#!/bin/bash
# MPNN composition-bias slice: ProteinMPNN T=0.2 (chain B only, A fixed, bias C/P -100 always) with extra bias_AA settings
# -> AF3 refold -> tmol FastRelax (BEFORE any filter, NPAR parallel) -> filter table + per-setting summary.
# Settings (name:extra bias): ctl: none | a05: A:-0.5 | a10: A:-1.0 | mix: A:-1.0,E:0.3,K:0.3,L:0.2
# Usage: bash run_mpnn_tune_comp_bias.sh   env: NSEQ=16 SEED=111 NPAR=8 OUT=<dir> SUBSET=1 (dry run: 1 design, 4 settings, 2 seqs, own OUT)
# Resumable (finished mpnn/refold/relax chunks skipped). Launch detached: setsid nohup bash <this> > <DATA_ROOT>/logs/mpnn_tune_comp_bias.log 2>&1 < /dev/null &
set -euo pipefail
export TZ=UTC
H=$(cd "$(dirname "$0")/../.." && pwd); S=$H/scripts/design; M=<DATA_ROOT>/miniforge3/envs; TS="taskset -c 0-47,96-143"
R=<DATA_ROOT>/pd/runs/2026-11-20_N624_pipeline; MPNN_DIR=<DATA_ROOT>/pd/tools/LigandMPNN
NSEQ=${NSEQ:-16}; SEED=${SEED:-111}; NPAR=${NPAR:-8}; T=0.2
SETTINGS="ctl: a05:,A:-0.5 a10:,A:-1.0 mix:,A:-1.0,E:0.3,K:0.3,L:0.2"   # name:<extra bias with leading comma>
DESIGNS="s0_binder_15:$R/armB_rfd4/shard0/complexes/binder_15.pdb s2_binder_1:$R/armB_rfd4/shard2/complexes/binder_1.pdb s7_binder_13:$R/armB_rfd4/shard7/complexes/binder_13.pdb"
OUT=${OUT:-$R/mpnn_tune/comp_bias}
if [ -n "${SUBSET:-}" ]; then DESIGNS=${DESIGNS%% *}; NSEQ=2; OUT=${OUT}_subset; fi
MSA=<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3_msa_cache/msa_full/msa_full_data.json
mkdir -p $OUT/cx $OUT/logs
log(){ echo "[$(date -u +%FT%TZ)] $*"; }
gpu_check(){ for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
  [ "$(ps -o user= -p $p | tr -d ' ')" = "$(id -un)" ] || { log "ABORT foreign GPU process $p"; exit 3; }; done; }

mpnn() { cd $MPNN_DIR
  for sp in $SETTINGS; do N=${sp%%:*}; BIAS="C:-100,P:-100${sp#*:}"
    for dp in $DESIGNS; do D=${dp%%:*}; cp ${dp#*:} $OUT/cx/$D.pdb
      L=$(awk '$1=="ATOM"&&$3=="CA"&&substr($0,22,1)=="B"' $OUT/cx/$D.pdb | wc -l); red=$(seq -s' ' 1 $L | sed 's/\([0-9]\+\)/B\1/g')
      [ -s $OUT/$N/mpnn/$D/seqs/$D.fa ] && [ "$(grep -c '>' $OUT/$N/mpnn/$D/seqs/$D.fa)" -eq $((NSEQ+1)) ] && { log "mpnn $N $D cached"; continue; }
      ( exec 9><DATA_ROOT>/tmp/gpu.lock; flock -s 9
        $TS $M/mpnn/bin/python run.py --model_type protein_mpnn --seed $SEED --pdb_path $OUT/cx/$D.pdb --out_folder $OUT/$N/mpnn/$D \
        --checkpoint_protein_mpnn <DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/proteinmpnn_v_48_020.pt \
        --redesigned_residues "$red" --bias_AA "$BIAS" --number_of_batches $NSEQ --batch_size 1 --temperature $T ) > $OUT/logs/mpnn_${N}_$D.log 2>&1
      log "mpnn $N $D done (bias $BIAS)"
    done; done
  cd $H; args=""
  for sp in $SETTINGS; do N=${sp%%:*}
    $M/mpnn/bin/python -I $S/collect_mpnn.py RFD4 $OUT/$N $OUT/cx $OUT/designs_$N.tsv $(for dp in $DESIGNS; do echo -n "${dp%%:*} "; done)
    args="$args $N=$OUT/designs_$N.tsv"; done
  $M/rfd4/bin/python -I $S/comp_bias_tables.py merge $OUT/designs.tsv $args   # hard C/P + collision check
  n=$(tail -n +2 $OUT/designs.tsv | wc -l); exp=$(( $(echo $DESIGNS | wc -w) * $(echo $SETTINGS | wc -w) * NSEQ ))
  [ "$n" -eq $exp ] || log "WARNING: $n sequences kept, expected $exp (shortfall = C/P-containing sequences excluded by collect_mpnn)"; }
refold() { mkdir -p $OUT/af3_in; $M/mpnn/bin/python $S/make_af3_inputs.py $OUT/designs.tsv $MSA $OUT/af3_in 1
  gpu_check; bash $S/run_af3_parallel.sh $OUT/af3_in $OUT/af3_out ${AF3_W:-2}; }
score() { $M/mpnn/bin/python $S/score_af3.py $OUT/designs.tsv $OUT/af3_out $OUT/af3_scores.tsv 8
  $M/mpnn/bin/python $S/dryrun_table.py convert --designs $OUT/designs.tsv --af3-dir $OUT/af3_out --refold-dir $OUT/refold_pdb; }
# tmol FastRelax on the refolds BEFORE any filter: chunks of 4 files, NPAR parallel processes; finished chunks (tsv present) are skipped
relax_chunk() { c=$1; shift; [ -s $OUT/relax_tsv/chunk$c.tsv ] && return 0
  ( exec 9><DATA_ROOT>/tmp/gpu.lock; flock -s 9; cd <DATA_ROOT>/tmp
    $TS $M/rfd4/bin/python $S/tmol_n624_energy_safe.py --mode fast --out $OUT/relax_tsv/chunk$c.tmp --write-dir $OUT/relaxed "$@" ) > $OUT/logs/relax_chunk$c.log 2>&1 \
  && mv $OUT/relax_tsv/chunk$c.tmp $OUT/relax_tsv/chunk$c.tsv; }
relax() { mkdir -p $OUT/relax_tsv $OUT/relaxed; export -f relax_chunk log; export OUT S M TS
  tot=$(ls $OUT/refold_pdb/*.pdb | wc -l)
  ls $OUT/refold_pdb/*.pdb | xargs -n 4 | nl -nln -w1 | while read c files; do echo "$c $files"; done \
    | xargs -P $NPAR -L 1 bash -c 'relax_chunk "$@"; echo "[$(date -u +%FT%TZ)] relax chunk $1 finished; done $(ls $OUT/relax_tsv/chunk*.tsv | wc -l) chunks of '$(( (tot+3)/4 ))'"' _
  for f in $OUT/relaxed/*_fast.pdb; do mv $f ${f%_fast.pdb}.pdb; done
  { head -1 $OUT/relax_tsv/chunk1.tsv; for f in $OUT/relax_tsv/chunk*.tsv; do tail -n +2 $f; done; } > $OUT/tmol_relaxed.tsv
  [ "$(tail -n +2 $OUT/tmol_relaxed.tsv | wc -l)" -eq "$tot" ] || { log "FAIL: relax rows != $tot"; exit 5; }; }
filt() { $TS $M/rfd4/bin/python $S/backbone_checks.py $OUT/backbone_checks.tsv 8 $OUT/relaxed/*.pdb
  $TS $M/rfd4/bin/python $S/dryrun_table.py table --designs $OUT/designs.tsv --af3-scores $OUT/af3_scores.tsv --tmol $OUT/tmol_relaxed.tsv \
    --checks $OUT/backbone_checks.tsv --refold-dir $OUT/refold_pdb --relaxed-dir $OUT/relaxed --out $OUT/table.tsv --seed 0
  $M/rfd4/bin/python -I $S/comp_bias_tables.py summary $OUT/table.tsv $OUT/summary.tsv; }

for st in mpnn refold score relax filt; do log "STEP $st start"; $st; log "STEP $st done"; done
log "comp_bias complete"
