#!/bin/bash
# Illustrative whole-enzyme AF3 run (proenzyme 994 aa + binder), one design per origin backbone. Usage: run_illustrative_full.sh sanity|all   (resumable)
# Stage sanity = first 2 designs only. Log <DATA_ROOT>/logs/illustrative_full.log (done/total/ETA), pse in $RUN/pse, table $RUN/illustrative_full.tsv.
# Run-time estimate: per design ~15 s featurise + ~40-65 s inference (A100, 1100 tokens, 1 sample, 3 recycles; from the 2026-11-23 dry run: 15+64 s cold, 15+38 s warm)
# => ~1 min/design, 22 designs ~20 min on 1 worker, ~12-15 min with 2 workers (GPU-bound, shared).
RUN=<DATA_ROOT>/pd/runs/2026-11-23_N624_illustrative_full; S=<DATA_ROOT>/protein-design/scripts; STAGE=${1:-all}
MSA=<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3_msa_cache/msa_full/msa_full_data.json
PYM=<DATA_ROOT>/miniforge3/envs/pymol/bin/python; PYB=<DATA_ROOT>/miniforge3/envs/mpnn/bin/python; LOG=<DATA_ROOT>/logs/illustrative_full.log
export OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 TZ=UTC
cd $RUN; mkdir -p pse af3_out models
[ $STAGE = sanity ] && head -3 designs.tsv > run_designs.tsv || cp designs.tsv run_designs.tsv
N=$(($(wc -l < run_designs.tsv)-1)); rm -rf af3_in
$PYB $S/design/make_af3_full_inputs.py run_designs.tsv $MSA af3_in 1 >> $LOG 2>&1
nohup bash $S/design/run_af3_parallel.sh $RUN/af3_in $RUN/af3_out 2 > af3.launch 2>&1 &
t0=$(date +%s); d0=$(ls af3_out/*/*_summary_confidences.json 2>/dev/null | wc -l)
echo "[$(date -u +%FT%TZ)] stage $STAGE started, $N designs (already done: $d0), estimate ~1 min/design" >> $LOG
while true; do
  for n in $(tail -n +2 run_designs.tsv | cut -f1); do
    d=$(ls -d af3_out/${n,,} af3_out/$n 2>/dev/null | head -1); [ -n "$d" ] && [ -f $d/*_summary_confidences.json ] || continue
    [ -f pse/$n.pse ] && continue; mkdir -p models/$n; ln -sf $RUN/$d/*_model.cif models/$n/${n}_model.cif
    QT_QPA_PLATFORM=offscreen $PYM $S/pymol/render_full_complex.py pse models/$n/${n}_model.cif >> $LOG 2>&1
  done
  p=$(ls pse/*.pse 2>/dev/null | wc -l); el=$(( $(date +%s)-t0 )); nd=$((p-d0)); [ $nd -lt 1 ] && nd=1
  echo "[$(date -u +%FT%TZ)] done $p/$N elapsed ${el}s ETA ~$(( el*(N-p)/nd ))s" >> $LOG
  [ $p -ge $N ] && break
  pgrep -f "[r]un_alphafold.py.*$RUN/af3_out" > /dev/null || { echo "[$(date -u +%FT%TZ)] AF3 exited with $p/$N rendered" >> $LOG; break; }
  sleep 20
done
pkill -u <USER> -f "[r]un_alphafold.py.*$RUN/af3_out"
$PYB $S/design/illustrative_full_analyze.py run_designs.tsv af3_out <DATA_ROOT>/pd/runs/2026-11-20_N624_big/down illustrative_full.tsv >> $LOG 2>&1
touch $RUN/DONE_$STAGE; echo "[$(date -u +%FT%TZ)] stage $STAGE finished" >> $LOG
