#!/bin/bash
# MPNN-tune diagnosis: (1) backbone sanity on 6 survivors, (2) binder-alone AF3 refold, (3) 2-round MPNN loop on s0_binder_15.
# Usage: bash run_mpnn_diag.sh   (env: W=<out dir>, DRY=1 -> 1 design / 2 seqs subset into $W.dry, SKIP="p1 p3 mono final"). Log: <DATA_ROOT>/logs/mpnn_tune_diag.log
# All steps: ProteinMPNN (chain B only, A fixed, bias C/P -100, hard C/P check), AF3 seed 1, 1 sample, 3 recycles; relax ONLY in `final`.
set -euo pipefail
export TZ=UTC
H=$(cd "$(dirname "$0")/../.." && pwd); S=$H/scripts/design; M=<DATA_ROOT>/miniforge3/envs; TS="taskset -c 0-47,96-143"
R=<DATA_ROOT>/pd/runs/2026-11-20_N624_pipeline; RFD=$R/armB_rfd4
MSA=<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3_msa_cache/msa_full/msa_full_data.json
W=${W:-$R/mpnn_tune/diagnosis}; T=0.2; AF3_W=${AF3_W:-2}
SURV="0:11 0:23 3:6 4:23 7:3 7:20"; N1=8; N3=16
if [ -n "${DRY:-}" ]; then W=$W.dry; SURV="0:11"; N1=2; N3=2; fi
mkdir -p $W; T0=$(date +%s); NST=4; ST=0
log(){ echo "[$(date -u +%FT%TZ)] $*"; }
prog(){ ST=$((ST+1)); local el=$(( $(date +%s)-T0 )); log "PROGRESS stage $ST/$NST done, elapsed ${el}s, ETA $(( el*(NST-ST)/ST ))s"; }
skip(){ case " ${SKIP:-} " in *" $1 "*) log "STAGE $1 skipped"; ST=$((ST+1)); return 0;; esac; return 1; }
gpu_check(){ for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
  [ "$(ps -o user= -p $p | tr -d ' ')" = "$(id -un)" ] || { log "ABORT foreign GPU process $p"; exit 3; }; done; }

# mpnn <src complex pdb> <out root> <name> <nseq> <seed>: appends nothing; run then collect_mpnn separately
mpnn() { local pdb=$1 o=$2 n=$3 ns=$4 seed=$5; mkdir -p $o/cx; [ $pdb -ef $o/cx/$n.pdb ] || cp $pdb $o/cx/$n.pdb
  local L=$(awk '$1=="ATOM"&&$3=="CA"&&substr($0,22,1)=="B"' $o/cx/$n.pdb | wc -l); local red=$(seq -s' ' 1 $L | sed 's/\([0-9]\+\)/B\1/g')
  ( cd <DATA_ROOT>/pd/tools/LigandMPNN; exec 9><DATA_ROOT>/tmp/gpu.lock; flock -s 9
    $TS $M/mpnn/bin/python run.py --model_type protein_mpnn --seed $seed --pdb_path $o/cx/$n.pdb --out_folder $o/mpnn/$n \
      --checkpoint_protein_mpnn <DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/proteinmpnn_v_48_020.pt \
      --redesigned_residues "$red" --bias_AA "C:-100,P:-100" --number_of_batches $ns --batch_size 1 --temperature $T ) > $o/mpnn_$n.log 2>&1; }
# collect <out root> <names...>: designs.tsv with hard C/P check (collect_mpnn drops C/P rows; here count must equal expected)
collect() { local o=$1; shift; $M/mpnn/bin/python -I $S/collect_mpnn.py RFD4 $o $o/cx $o/designs.tsv "$@"; }
# refold <out root>: AF3 complex refold + score + convert (NO relax)
refold() { local o=$1 a; a=$(ao $1); rm -rf $o/af3_in; mkdir -p $o/af3_in; $M/mpnn/bin/python $S/make_af3_inputs.py $o/designs.tsv $MSA $o/af3_in 1
  gpu_check; bash $S/run_af3_parallel.sh $o/af3_in $a $AF3_W
  $M/mpnn/bin/python $S/score_af3.py $o/designs.tsv $a $o/af3_scores.tsv 8
  $M/mpnn/bin/python $S/dryrun_table.py convert --designs $o/designs.tsv --af3-dir $a --refold-dir $o/refold_pdb; }
ao(){ echo $1/af3dg_$(basename $(dirname $1))_$(basename $1); }  # unique basename: run_af3_parallel.sh watches pgrep on it
D() { $M/mpnn/bin/python -I $S/diag_tools.py "$@"; }

p1() { local o=$W/p1; log "PART 1: ${SURV} T=$T x$N1"; local names=""
  for sk in $SURV; do s=${sk%:*}; k=${sk#*:}; n=s${s}_binder_$k; names="$names $n"; mpnn $RFD/shard$s/complexes/binder_$k.pdb $o $n $N1 111; done
  collect $o $names; [ $(tail -n +2 $o/designs.tsv | wc -l) -eq $(( N1*$(echo $SURV | wc -w) )) ] || { log "FAIL seq count"; exit 4; }
  refold $o; }

p3() { local d=s0_binder_15 o=$W/p3 orig=$RFD/shard0/complexes/binder_15.pdb; log "PART 3 round 1"
  mpnn $orig $o/r1 $d $N3 222; collect $o/r1 $d; refold $o/r1
  D pick_best $o/r1/designs.tsv $o/r1/af3_scores.tsv $o/r1/best.tsv iptm; local b1=$(tail -n1 $o/r1/best.tsv | cut -f2)
  log "round 1 best $b1; round 2 input = its AF3 complex"
  mkdir -p $o/r2/cx; cp $o/r1/refold_pdb/$b1.pdb $o/r2/cx/${d}_r2.pdb
  mpnn $o/r2/cx/${d}_r2.pdb $o/r2 ${d}_r2 $N3 333; collect $o/r2 ${d}_r2
  sed -i "s#$o/r2/cx/${d}_r2.pdb#$orig#" $o/r2/designs.tsv   # RMSD / contacts reference = the ORIGINAL RFD4 design
  refold $o/r2; D pick_best $o/r2/designs.tsv $o/r2/af3_scores.tsv $o/r2/best.tsv iptm; }

mono() { local o=$W/mono a; a=$(ao $W/mono); mkdir -p $o; log "PART 2 binder alone"
  $M/mpnn/bin/python -I - <<PY
import csv, sys
sys.path.insert(0, "$S"); import diag_tools as dg
out = []
for g, p in [("dryrun1", "$R/dryrun_mpnn_refold/designs.tsv"), ("p1", "$W/p1/designs.tsv"), ("p3r1", "$W/p3/r1/best.tsv"), ("p3r2", "$W/p3/r2/best.tsv")]:
    try: rows = dg.read_tsv(p)
    except FileNotFoundError: continue
    out += [dict(design_id=f"{g}__{r['design_id']}", sequence=r["sequence"], design_struct=r["design_struct"], group=g) for r in rows]
dg.write_tsv("$o/designs.tsv", out); print("mono designs", len(out))
PY
  rm -rf $o/af3_in; D mono_inputs $o/designs.tsv $o/af3_in 1; gpu_check; bash $S/run_af3_parallel.sh $o/af3_in $a $AF3_W
  D mono_score $o/designs.tsv $a $o/mono_scores.tsv; }

final() { local o=$W/p3/final; rm -rf $o; mkdir -p $o/refold_pdb; log "PART 3 final: relax best of round 1 and round 2 (tmol FastRelax) then filter"
  D merge $o/designs.tsv $W/p3/r1/best.tsv $W/p3/r2/best.tsv; D merge $o/af3_scores.tsv $W/p3/r1/af3_scores.tsv $W/p3/r2/af3_scores.tsv
  for f in $(cut -f2 $o/designs.tsv | tail -n +1); do cp $W/p3/r?/refold_pdb/$f.pdb $o/refold_pdb/ 2>/dev/null || true; done
  # keep only the two chosen rows of the scores table
  $M/mpnn/bin/python -I - <<PY
import sys; sys.path.insert(0, "$S"); import diag_tools as dg
ids = {r["design_id"] for r in dg.read_tsv("$o/designs.tsv")}
dg.write_tsv("$o/af3_scores.tsv", [r for r in dg.read_tsv("$o/af3_scores.tsv") if r["design_id"] in ids])
PY
  ( exec 9><DATA_ROOT>/tmp/gpu.lock; flock -s 9; cd <DATA_ROOT>/tmp
    $TS $M/rfd4/bin/python $S/tmol_n624_energy_safe.py --mode fast --out $o/tmol_relaxed.tsv --write-dir $o/relaxed $o/refold_pdb/*.pdb )
  for f in $o/relaxed/*_fast.pdb; do mv $f ${f%_fast.pdb}.pdb; done
  $TS $M/rfd4/bin/python $S/backbone_checks.py $o/backbone_checks.tsv 2 $o/relaxed/*.pdb
  $TS $M/rfd4/bin/python $S/dryrun_table.py table --designs $o/designs.tsv --af3-scores $o/af3_scores.tsv --tmol $o/tmol_relaxed.tsv \
    --checks $o/backbone_checks.tsv --refold-dir $o/refold_pdb --relaxed-dir $o/relaxed --out $o/final_table.tsv --seed 0; }

skip p1 || { p1; prog; }
skip p3 || { p3; prog; }
skip mono || { mono; prog; }
skip final || { final; prog; }
log "ALL DONE wall $(( $(date +%s)-T0 )) s"
