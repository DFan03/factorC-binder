#!/bin/bash
# MPNN model-variant sweep: for each variant x design -> 16 MPNN seqs (T=0.2, chain B only, target A fixed, bias C/P -100) -> AF3 refold -> tmol FastRelax
# (before any filter) -> dryrun_table filters -> mpnn_tune_summary. Resumable (finished steps/designs are skipped). Env: VARIANTS, NSEQ, TEMP, SEED, OUT, W_AF3, NRELAX.
# Usage (server): setsid nohup bash scripts/design/run_mpnn_tune_variants.sh > <DATA_ROOT>/logs/mpnn_tune_model_variants.log 2>&1 < /dev/null &
set -euo pipefail
export TZ=UTC
H=$(cd "$(dirname "$0")/../.." && pwd); S=$H/scripts/design; M=<DATA_ROOT>/miniforge3/envs; TS="taskset -c 0-47,96-143"
R=<DATA_ROOT>/pd/runs/2026-11-20_N624_pipeline; OUT=${OUT:-$R/mpnn_tune/model_variants}
NSEQ=${NSEQ:-16}; TEMP=${TEMP:-0.2}; SEED=${SEED:-111}; W_AF3=${W_AF3:-2}; NRELAX=${NRELAX:-8}
VARIANTS=${VARIANTS:-"v48_020 v48_002 sol_v48_020 lig_v32_010 lig_v32_010_sc"}
DESIGNS="s0_binder_15:shard0/complexes/binder_15 s2_binder_1:shard2/complexes/binder_1 s7_binder_13:shard7/complexes/binder_13"
MSA=<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3_msa_cache/msa_full/msa_full_data.json
W=<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params
# variant -> "model_type|checkpoint flag|checkpoint file|extra run.py args"
vdef() { case $1 in
  v48_020) echo "protein_mpnn|--checkpoint_protein_mpnn|proteinmpnn_v_48_020.pt|";;
  v48_002) echo "protein_mpnn|--checkpoint_protein_mpnn|proteinmpnn_v_48_002.pt|";;
  sol_v48_020) echo "soluble_mpnn|--checkpoint_soluble_mpnn|solublempnn_v_48_020.pt|";;
  lig_v32_010) echo "ligand_mpnn|--checkpoint_ligand_mpnn|ligandmpnn_v_32_010_25.pt|";;
  lig_v32_010_sc) echo "ligand_mpnn|--checkpoint_ligand_mpnn|ligandmpnn_v_32_010_25.pt|--ligand_mpnn_use_side_chain_context 1";;
  *) echo "unknown variant $1" >&2; return 1;; esac; }
log(){ echo "[$(date -u +%FT%TZ)] $*"; }
mkdir -p $OUT/cx $OUT/af3_in; cd $OUT
gpu_check(){ for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
  [ "$(ps -o user= -p $p | tr -d ' ')" = "$(id -un)" ] || { log "ABORT foreign GPU process $p"; exit 3; }; done; }

mpnn_all() { local names=""
  for v in $VARIANTS; do IFS='|' read -r mt ckf ck extra <<< "$(vdef $v)"
    for d in $DESIGNS; do sd=${d%%:*}; src=$R/armB_rfd4/${d#*:}.pdb; n=${v}__$sd; names="$names $n"
      cp -n $src cx/$n.pdb
      [ -f mpnn/$n/seqs/$n.fa ] && [ "$(grep -c '>' mpnn/$n/seqs/$n.fa)" -eq $((NSEQ+1)) ] && continue
      fixed=$(awk '$1=="ATOM"&&$3=="CA"&&substr($0,22,1)=="A"{printf "A%d ", substr($0,23,4)+0}' cx/$n.pdb)
      ( cd <DATA_ROOT>/pd/tools/LigandMPNN; exec 9><DATA_ROOT>/tmp/gpu.lock; flock -s 9
        $TS $M/mpnn/bin/python run.py --model_type $mt --seed $SEED --pdb_path $OUT/cx/$n.pdb --out_folder $OUT/mpnn/$n $ckf $W/$ck \
          --fixed_residues "$fixed" --bias_AA "C:-100,P:-100" --number_of_batches $NSEQ --batch_size 1 --temperature $TEMP $extra > $OUT/mpnn_$n.log 2>&1 )
      log "mpnn $n done"; done; done
  $M/mpnn/bin/python -I $S/collect_mpnn.py RFD4 $OUT $OUT/cx $OUT/designs.tsv $names
  local n; n=$(tail -n +2 designs.tsv | wc -l); local want=$((NSEQ * $(echo $names | wc -w)))
  [ "$n" -eq $want ] || { log "FAIL: $n sequences kept, expected $want (C/P exclusion?)"; exit 4; }
  $M/mpnn/bin/python -I - <<PY
import csv, sys
sys.path.insert(0, "$S"); import dryrun_table as t
rows = list(csv.DictReader(open("$OUT/designs.tsv"), delimiter="\t"))
print("C/P total over", len(rows), "sequences:", sum(t.check_cp([r["sequence"] for r in rows])))
PY
}
refold() { $M/mpnn/bin/python $S/make_af3_inputs.py designs.tsv $MSA af3_in 1; gpu_check; bash $S/run_af3_parallel.sh $OUT/af3_in $OUT/af3_out $W_AF3
  $M/mpnn/bin/python $S/score_af3.py designs.tsv af3_out af3_scores.tsv 4
  $M/mpnn/bin/python $S/dryrun_table.py convert --designs designs.tsv --af3-dir af3_out --refold-dir refold_pdb; }
relax() { mkdir -p relaxed tmol_chunks; local todo=() f tot; tot=$(ls refold_pdb/*.pdb | wc -l)
  for f in refold_pdb/*.pdb; do [ -f relaxed/$(basename $f) ] || todo+=($f); done
  log "relax: ${#todo[@]} of $tot to do on $NRELAX procs"; [ ${#todo[@]} -gt 0 ] || return 0
  local t0=$(date +%s) tag=$(date +%s) pids=()
  ( while sleep 60; do d=$(ls relaxed/*.pdb 2>/dev/null | grep -v _fast | wc -l); el=$(( $(date +%s)-t0 ))
      log "relax done $d/$tot elapsed ${el}s ETA $(( d>0 ? el*(tot-d)/d : -1 ))s"; done ) & local mon=$!
  for k in $(seq 0 $((NRELAX-1))); do chunk=(); for i in $(seq $k $NRELAX $((${#todo[@]}-1))); do chunk+=(${todo[$i]}); done
    [ ${#chunk[@]} -gt 0 ] || continue
    ( exec 9><DATA_ROOT>/tmp/gpu.lock; flock -s 9; cd <DATA_ROOT>/tmp
      $TS $M/rfd4/bin/python $S/tmol_n624_energy_safe.py --mode fast --out $OUT/tmol_chunks/c${tag}_$k.tsv --write-dir $OUT/relaxed_raw$k \
        $(for f in "${chunk[@]}"; do echo $OUT/$f; done) > $OUT/tmol_chunks/c${tag}_$k.log 2>&1
      for g in $OUT/relaxed_raw$k/*_fast.pdb; do mv $g $OUT/relaxed/$(basename ${g%_fast.pdb}).pdb; done ) &
    pids+=($!)
  done; wait "${pids[@]}" || true; kill $mon 2>/dev/null || true
  [ "$(ls relaxed/*.pdb | wc -l)" -eq "$tot" ] || { log "FAIL: relaxed $(ls relaxed/*.pdb | wc -l)/$tot"; exit 5; }; }
filt() { awk 'FNR==1&&NR>1{next} !seen[$1]++' tmol_chunks/c*.tsv > tmol_relaxed.tsv
  $TS $M/rfd4/bin/python $S/backbone_checks.py backbone_checks.tsv 8 relaxed/*.pdb
  $TS $M/rfd4/bin/python $S/dryrun_table.py table --designs designs.tsv --af3-scores af3_scores.tsv --tmol tmol_relaxed.tsv --checks backbone_checks.tsv \
    --refold-dir refold_pdb --relaxed-dir relaxed --out dryrun_table.tsv --seed 0
  $M/rfd4/bin/python -I $S/mpnn_tune_summary.py --table dryrun_table.tsv --variants "${VARIANTS// /,}" --out-dir $OUT --seed 0; }

log "start variants: $VARIANTS NSEQ=$NSEQ TEMP=$TEMP SEED=$SEED"
mpnn_all; log "STEP mpnn done"; refold; log "STEP refold done"; relax; log "STEP relax done"; filt; log "STEP filter done"
