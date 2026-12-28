#!/bin/bash
# Full ReGlyco glycan-block scoring of all picks (1 seed x glycans in GLYCANS_TSV, server-only). Resumable (re-run = skip finished rows).
# Usage: run_reglyco_full.sh RUNDIR   (needs RUNDIR/glycans.tsv with a label 'main', RUNDIR/picks.tsv = results/N624_big/picks/picks.tsv, RUNDIR/cache/)
# Log: <DATA_ROOT>/logs/reglyco_full.log (done/total/ETA). 8 jobs x 4 threads = 32 threads. UTC.
set -euo pipefail
export TZ=UTC
R=${1:?rundir}
D=<DATA_ROOT>/pd/runs/2026-11-20_N624_big/down
C=<DATA_ROOT>/protein-design/scripts/design
PY=<DATA_ROOT>/miniforge3/envs/torch/bin/python
ARGS=$(awk -F'\t' -v D=$D 'NR>1{printf "--complex %s=%s/%s/relaxed/%s.pdb ", $1,D,$5,$2}' $R/picks.tsv)
COMMON="--glycans $R/glycans.tsv --site A:624 --target-offset 573 --frames 200 --cache $R/cache --workdir $R/work --log <DATA_ROOT>/logs/reglyco_full.log --jobs 8 --threads 4"
cd $R
$PY $C/reglyco_score.py $ARGS $COMMON --out $R/prefetch.unused --prefetch-only   # ONLINE, glycoshape.org Level 1, skips nothing (a few s)
$PY $C/reglyco_score.py $ARGS $COMMON --seeds 1 --out $R/scores.tsv
$PY $C/reglyco_table.py --scores $R/scores.tsv --headline main --out $R/glycan_block_table.tsv
echo "ALL DONE"
