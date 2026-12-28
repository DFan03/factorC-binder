#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
rsync -av \
  scripts/design/make_controls.py \
  scripts/design/run_n624_b02_post.sh \
  work:<DATA_ROOT>/protein-design/scripts/design/
rsync -av \
  scripts/pymol/render_controls.py \
  work:<DATA_ROOT>/protein-design/scripts/pymol/
ssh -o BatchMode=yes -o ConnectTimeout=8 work 'mkdir -p <DATA_ROOT>/protein-design/docs/handover/N624-B02_2026-11-24'
rsync -av \
  docs/handover/N624-B02_2026-11-24/b02_new_picks.tsv \
  work:<DATA_ROOT>/protein-design/docs/handover/N624-B02_2026-11-24/
ssh -o BatchMode=yes -o ConnectTimeout=8 work 'setsid nohup bash <DATA_ROOT>/protein-design/scripts/design/run_n624_b02_post.sh > <DATA_ROOT>/logs/n624_b02_post.log 2>&1 < /dev/null & sleep 2; pgrep -af run_n624_b02_post.sh'
