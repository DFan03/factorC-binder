#!/bin/bash
# DRY RUN, one design: ProteinMPNN (binder B only, target A fixed, 4 seqs, bias C/P -100) -> AF3 refold -> filter-1 criteria on refolded complexes.
# Usage: bash run_dryrun_mpnn_refold.sh   (env: DESIGN=<complex pdb>, OUT=<out dir>). Timings per step in $OUT/timings.tsv; log <DATA_ROOT>/logs/dryrun_mpnn_refold.log
set -euo pipefail
export TZ=UTC
H=$(cd "$(dirname "$0")/../.." && pwd); S=$H/scripts/design; M=<DATA_ROOT>/miniforge3/envs; TS="taskset -c 0-47,96-143"
R=<DATA_ROOT>/pd/runs/2026-11-20_N624_pipeline
DESIGN=${DESIGN:-$R/armB_rfd4/shard0/complexes/binder_15.pdb}; OUT=${OUT:-$R/dryrun_mpnn_refold}; NSEQ=${NSEQ:-4}; SEED=111
MSA=<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3_msa_cache/msa_full/msa_full_data.json
D=$(basename $DESIGN .pdb); mkdir -p $OUT/cx; cp $DESIGN $OUT/cx/$D.pdb; [ -n "${SKIP:-}" ] || : > $OUT/timings.tsv  # SKIP="mpnn refold_af3": reuse finished steps (timings kept)
log(){ echo "[$(date -u +%FT%TZ)] $*"; }
step(){ local sn=$1; shift; case " ${SKIP:-} " in *" $sn "*) log "STEP $sn skipped"; return;; esac
  local t0=$(date +%s.%N); log "STEP $sn start"; "$@"; local dt=$(echo "$(date +%s.%N) - $t0" | bc); printf "%s\t%.1f\n" $sn $dt >> $OUT/timings.tsv; log "STEP $sn done ${dt}s"; }
gpu_check(){ for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
  [ "$(ps -o user= -p $p | tr -d ' ')" = "$(id -un)" ] || { log "ABORT foreign GPU process $p"; exit 3; }; done; }

mpnn() { cd <DATA_ROOT>/pd/tools/LigandMPNN
  L=$(awk '$1=="ATOM"&&$3=="CA"&&substr($0,22,1)=="B"' $OUT/cx/$D.pdb | wc -l); red=$(seq -s' ' 1 $L | sed 's/\([0-9]\+\)/B\1/g')
  ( exec 9><DATA_ROOT>/tmp/gpu.lock; flock -s 9
    $TS $M/mpnn/bin/python run.py --model_type protein_mpnn --seed $SEED --pdb_path $OUT/cx/$D.pdb --out_folder $OUT/mpnn/$D \
    --checkpoint_protein_mpnn <DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/proteinmpnn_v_48_020.pt \
    --redesigned_residues "$red" --bias_AA "C:-100,P:-100" --number_of_batches $NSEQ --batch_size 1 --temperature 0.1 )
  cd $H
  $M/mpnn/bin/python -I $S/collect_mpnn.py RFD4 $OUT $OUT/cx $OUT/designs.tsv $D
  n=$(tail -n +2 $OUT/designs.tsv | wc -l); [ "$n" -eq $NSEQ ] || { log "FAIL: $n sequences kept, expected $NSEQ (C/P exclusion?)"; exit 4; }
  $M/mpnn/bin/python -I - <<PY
import csv, sys
sys.path.insert(0, "$S"); import dryrun_table as t
rows = list(csv.DictReader(open("$OUT/designs.tsv"), delimiter="\t"))
print("C/P counts per sequence:", t.check_cp([r["sequence"] for r in rows]))
PY
}
refold() { mkdir -p $OUT/af3_in; $M/mpnn/bin/python $S/make_af3_inputs.py $OUT/designs.tsv $MSA $OUT/af3_in 1
  gpu_check; bash $S/run_af3_parallel.sh $OUT/af3_in $OUT/af3_out ${AF3_W:-1}; }
score() { $M/mpnn/bin/python $S/score_af3.py $OUT/designs.tsv $OUT/af3_out $OUT/af3_scores.tsv 4
  $M/mpnn/bin/python $S/dryrun_table.py convert --designs $OUT/designs.tsv --af3-dir $OUT/af3_out --refold-dir $OUT/refold_pdb; }
# tmol FastRelax (cartesian, 2 repeats, whole complex) on the refolded complexes BEFORE any filter; energies are computed on the relaxed pose
relax() { rm -rf $OUT/relaxed; ( exec 9><DATA_ROOT>/tmp/gpu.lock; flock -s 9; cd <DATA_ROOT>/tmp
    $TS $M/rfd4/bin/python $S/tmol_n624_energy_safe.py --mode fast --out $OUT/tmol_relaxed.tsv --write-dir $OUT/relaxed $OUT/refold_pdb/*.pdb )
  for f in $OUT/relaxed/*_fast.pdb; do mv $f ${f%_fast.pdb}.pdb; done; }
filt() { $TS $M/rfd4/bin/python $S/backbone_checks.py $OUT/backbone_checks.tsv 4 $OUT/relaxed/*.pdb
  $TS $M/rfd4/bin/python $S/dryrun_table.py table --designs $OUT/designs.tsv --af3-scores $OUT/af3_scores.tsv --tmol $OUT/tmol_relaxed.tsv \
    --checks $OUT/backbone_checks.tsv --refold-dir $OUT/refold_pdb --relaxed-dir $OUT/relaxed --out $OUT/dryrun_table.tsv --seed 0; }

step mpnn mpnn; step refold_af3 refold; step score_convert score; step relax_tmol relax; step filter filt
log "dry run complete"; cat $OUT/timings.tsv
