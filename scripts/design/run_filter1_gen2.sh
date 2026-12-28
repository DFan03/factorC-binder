#!/bin/bash
# Batch 2 (shards 4-7): filter-1 numbers (tmol raw N624 energy + backbone checks + filter1.py) then filter 1b without relax, merged with batch 1.
# Usage (server): bash run_filter1_gen2.sh [nproc=28]. Needs armB_rfd4/GEN2_DONE. Log: <DATA_ROOT>/logs/filter1b.log
set -euo pipefail
export TZ=UTC CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2
NP=${1:-28}
H=$(cd "$(dirname "$0")/../.." && pwd); PY=<DATA_ROOT>/miniforge3/envs/rfd4/bin/python; cd "$H"
RUN=<DATA_ROOT>/pd/runs/2026-11-20_N624_pipeline; ARM=$RUN/armB_rfd4; G=$RUN/gen2_f1; F=$RUN/filter1b; F2=$RUN/filter1b_gen2
[ -f $ARM/GEN2_DONE ] || { echo "GEN2_DONE missing"; exit 1; }
mkdir -p $G/complexes $G/parts $G/armB_rfd4 $F2
for s in 4 5 6 7; do for f in $ARM/shard$s/complexes/binder_*.pdb; do cp -n $f $G/complexes/s${s}_$(basename $f); done; done
ls $G/complexes/*.pdb | wc -l
# filter 1 numbers: tmol raw (GPU, NP processes under flock -s), backbone checks (CPU)
ls $G/complexes/*.pdb | split -n r/$NP - $G/parts/list_
for l in $G/parts/list_*; do
  ( exec 9><DATA_ROOT>/tmp/gpu.lock; flock -s 9
    taskset -c 0-47,96-143 $PY scripts/design/tmol_n624_energy.py --mode raw --out $l.tsv $(cat $l) > $l.log 2>&1 ) &
done
wait
head -1 $(ls $G/parts/list_*.tsv | head -1) > $G/armB_rfd4_tmol_raw.tsv
for t in $G/parts/list_*.tsv; do tail -n +2 $t; done >> $G/armB_rfd4_tmol_raw.tsv
mkdir -p $G/armB_rfd4/tmol; mv $G/armB_rfd4_tmol_raw.tsv $G/armB_rfd4/tmol/tmol_raw.tsv
$PY scripts/design/backbone_checks.py $G/armB_rfd4/tmol/backbone_checks.tsv 64 $G/complexes/*.pdb
$PY scripts/design/filter1.py $G $G/filter1_N624_gen2.tsv | tee $G/filter1_gen2_summary.txt
# filter 1b: sasa (CPU, 64 procs) + binder-alone raw tmol (no relax)
run() { taskset -c 0-47,96-143 $PY scripts/design/filter1b.py "$@" --out $F2 --shards 4 5 6 7; }
run sasa --nproc 64
for i in $(seq 0 $((NP-1))); do ( exec 9><DATA_ROOT>/tmp/gpu.lock; flock -s 9; run binder --part $i --nparts $NP --no-relax ) & done
wait
# merge into the batch-1 directory (batch-1 rows untouched)
cp -n $F/sasa.tsv $F/sasa_batch1.tsv
[ "$(head -1 $F/sasa_batch1.tsv)" = "$(head -1 $F2/sasa.tsv)" ] && { cp $F/sasa_batch1.tsv $F/sasa.tsv; tail -n +2 $F2/sasa.tsv >> $F/sasa.tsv; }
for p in $F2/binder_alone_part*.tsv; do cp $p $F/g2_$(basename $p); done
$PY scripts/design/filter1b.py merge --out $F --filter1 results/N624_pipeline/filter1_N624.tsv $G/filter1_N624_gen2.tsv
