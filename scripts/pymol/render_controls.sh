#!/bin/bash
# Render the 43 '-ctl' control sessions (status ok / ok_relaxed_omit) in parallel (16 pymol procs, 1 thread each). Usage: render_controls.sh [N_SUBSET]
RUN=<DATA_ROOT>/pd/runs/2026-11-20_N624_big
FULL=<DATA_ROOT>/pd/runs/2026-11-23_N624_controls/full
OUT=$FULL/pse; LOG=<DATA_ROOT>/logs/render_controls.log; mkdir -p <DATA_ROOT>/logs
[ -n "$1" ] && OUT=<DATA_ROOT>/tmp/render_controls_dry
PY=<DATA_ROOT>/miniforge3/envs/pymol/bin/python
R=<DATA_ROOT>/protein-design/scripts/pymol/render_controls.py
PICKS=$FULL/picks.tsv   # copied from repo results/N624_big/picks/ by the caller
rm -rf "$OUT"; mkdir -p "$OUT"
tr -d '\r' < $FULL/controls.tsv | awk -F'\t' 'NR==1{for(i=1;i<=NF;i++)h[$i]=i;next} $h["name"]~/-ctl$/&&($h["status"]=="ok"||$h["status"]=="ok_relaxed_omit"){print $h["name"]}' > $OUT/list.txt
[ -n "$1" ] && head -n $1 $OUT/list.txt > $OUT/l && mv $OUT/l $OUT/list.txt
echo "n=$(wc -l < $OUT/list.txt)" > $LOG
split -n l/16 -d $OUT/list.txt $OUT/chunk_
export OMP_NUM_THREADS=1 QT_QPA_PLATFORM=offscreen
ls $OUT/chunk_* | xargs -P 16 -I{} bash -c "$PY $R $OUT/part_\$(basename {}) $FULL/controls.tsv $PICKS $RUN \$(tr '\n' ' ' < {})" >> $LOG 2>&1
for d in $OUT/part_*; do cp $d/*.pse $OUT/ 2>/dev/null; done
head -1 $(ls $OUT/part_*/summary.tsv | head -1) > $OUT/summary.tsv; for f in $OUT/part_*/summary.tsv; do tail -n +2 $f; done >> $OUT/summary.tsv
echo "pse=$(ls $OUT/*.pse | wc -l)" >> $LOG; touch $OUT/DONE
