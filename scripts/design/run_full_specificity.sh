#!/bin/bash
# Whole-enzyme specificity run: AF3 (2 workers) on all designs in $RUN/designs66.tsv, render each finished design to .pse while the rest run, final table.
# Usage: run_full_specificity.sh   (resumable; log <DATA_ROOT>/logs/full_spec.log; pse in $RUN/pse; table $RUN/full_specificity.tsv)
RUN=<DATA_ROOT>/pd/runs/2026-11-23_N624_full_specificity; S=<DATA_ROOT>/protein-design/scripts
MSA=<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3_msa_cache/msa_full/msa_full_data.json
PYM=<DATA_ROOT>/miniforge3/envs/pymol/bin/python; PYB=<DATA_ROOT>/miniforge3/envs/mpnn/bin/python; LOG=<DATA_ROOT>/logs/full_spec.log
cd $RUN; mkdir -p pse af3_out; N=$(($(wc -l < designs66.tsv)-1))
$PYB $S/design/make_af3_full_inputs.py designs66.tsv $MSA af3_in 1 >> $LOG 2>&1
for d in dry_out/*/; do n=$(basename $d); [ -d af3_out/$n ] || cp -r $d af3_out/$n; done   # dry-run outputs: same settings (seed 1, 1 sample, 3 recycles)
nohup bash $S/design/run_af3_parallel.sh $RUN/af3_in $RUN/af3_out 2 > af3.launch 2>&1 &
echo "[$(date -u +%FT%TZ)] started, $N designs" >> $LOG
while true; do
  new=(); for f in af3_out/*/*_model.cif; do [ -f "$f" ] || continue; n=$(basename $(dirname $f)); [ -f af3_out/$n/${n}_summary_confidences.json ] && [ ! -f pse/$n.pse ] && new+=($f); done
  [ ${#new[@]} -gt 0 ] && QT_QPA_PLATFORM=offscreen $PYM $S/pymol/render_full_complex.py pse "${new[@]}" >> $LOG 2>&1
  d=$(ls af3_out/*/*_summary_confidences.json 2>/dev/null | wc -l); p=$(ls pse/*.pse 2>/dev/null | wc -l)
  echo "[$(date -u +%FT%TZ)] af3 $d/$N  pse $p/$N" >> $LOG
  [ $p -ge $N ] && break; sleep 20
done
pkill -u <USER> -f "[r]un_alphafold.py.*$RUN/af3_out"
$PYB $S/design/full_specificity.py af3_out designs66.tsv full_specificity.tsv >> $LOG 2>&1
touch $RUN/DONE; echo "[$(date -u +%FT%TZ)] ALL DONE" >> $LOG
