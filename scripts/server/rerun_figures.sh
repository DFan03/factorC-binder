#!/bin/bash
# Rebuild collected models, figures, heatmaps and per-site confidence (all tools incl. Boltz-2). Detached: setsid nohup bash rerun_figures.sh &
export TZ=UTC QT_QPA_PLATFORM=offscreen
P=<DATA_ROOT>/protein-design/scripts/predict; O=<DATA_ROOT>/pd/runs/factorC_all
source <DATA_ROOT>/miniforge3/etc/profile.d/conda.sh && conda activate pymol
cd $P && python collect_align.py || exit 1
mkdir -p $O/figures_old && mv $O/figures/*activated* $O/figures_old/ 2>/dev/null
python make_figures.py & python compare_models.py & python site_confidence.py --out $O & wait
echo "rc=$? $(date -u +%FT%TZ)"
