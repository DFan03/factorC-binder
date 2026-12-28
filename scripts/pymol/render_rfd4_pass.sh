#!/bin/bash
# Render relaxed complexes of all rfd4_pass=1 (main arm, status ok) designs to .pse in parallel (16 pymol procs). Usage: render_rfd4_pass.sh [outdir]
RUN=<DATA_ROOT>/pd/runs/2026-11-20_N624_big
OUT=${1:-$RUN/rfd4_pass_pse}; mkdir -p "$OUT" <DATA_ROOT>/logs
rm -rf "$OUT"; mkdir -p "$OUT"
PY=<DATA_ROOT>/miniforge3/envs/pymol/bin/python
R=<DATA_ROOT>/protein-design/scripts/design/render_complexes.py
tr -d '\r' < $RUN/rfd4_pass.tsv | awk -F'\t' 'NR==1{for(i=1;i<=NF;i++)h[$i]=i;next} $h["arm"]=="main"&&$h["status"]=="ok"&&$h["rfd4_pass"]==1{print "'$RUN'/down/"$h["batch"]"/relaxed/"$h["design_id"]".pdb"}' > $OUT/list.txt
echo "n=$(wc -l < $OUT/list.txt) missing=$(while read f; do [ -f $f ] || echo $f; done < $OUT/list.txt | wc -l)"
split -n l/16 -d $OUT/list.txt $OUT/chunk_
ls $OUT/chunk_* | xargs -P 16 -I{} bash -c "QT_QPA_PLATFORM=offscreen $PY $R $OUT/part_\$(basename {}) \$(cat {} | tr '\n' ' ')" > <DATA_ROOT>/logs/render_rfd4_pass.log 2>&1
for d in $OUT/part_*; do cp $d/*.pse $OUT/ 2>/dev/null; done
head -1 $(ls $OUT/part_*/summary.tsv | head -1) > $OUT/summary.tsv; for f in $OUT/part_*/summary.tsv; do tail -n +2 $f; done >> $OUT/summary.tsv
echo "pse=$(ls $OUT/*.pse | wc -l)" >> <DATA_ROOT>/logs/render_rfd4_pass.log; touch $OUT/DONE
