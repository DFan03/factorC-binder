#!/bin/bash
# Dry run of the glycan-block score: 3 complexes x glycans (file GLYCANS, server-only) + control tests. Log: <DATA_ROOT>/logs/reglyco_dry.log
# Usage: run_reglyco_dry.sh RUNDIR GLYCANS_TSV   (UTC; threads capped 8 jobs x 4 = 32)
set -euo pipefail
export TZ=UTC
R=${1:?rundir}; G=${2:?glycans tsv}
D=<DATA_ROOT>/pd/runs/2026-11-20_N624_big/down
S=<DATA_ROOT>/protein-design/scripts/design/reglyco_score.py
PY=python3
C="--complex BB01-A=$D/batch000/relaxed/s14_binder_20_s14.pdb --complex BB04-A=$D/batch003/relaxed/s67_binder_7_s7.pdb --complex BB10-A=$D/batch007/relaxed/s158_binder_9_s2.pdb"
COMMON="--glycans $G --site A:624 --target-offset 573 --frames 200 --cache $R/cache --workdir $R/work --log <DATA_ROOT>/logs/reglyco_dry.log --jobs 8 --threads 4"
cd $R
$PY $S $C $COMMON --seeds 1 2 3 --out $R/scores.tsv
$PY $S --complex BB01-A=$D/batch000/relaxed/s14_binder_20_s14.pdb $COMMON --seeds 1 --control far --out $R/control_far.tsv
$PY $S --complex BB01-A=$D/batch000/relaxed/s14_binder_20_s14.pdb $COMMON --seeds 1 --control centroid --out $R/control_centroid.tsv
echo "ALL DONE"
