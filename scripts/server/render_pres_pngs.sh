#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
rsync -av scripts/pymol/build_pres_assets.py work:<DATA_ROOT>/protein-design/scripts/pymol/
ssh -o BatchMode=yes -o ConnectTimeout=8 work 'export OMP_NUM_THREADS=16 QT_QPA_PLATFORM=offscreen && rm -rf <DATA_ROOT>/tmp/pres_assets && mkdir -p <DATA_ROOT>/tmp/pres_assets && <DATA_ROOT>/miniforge3/envs/pymol/bin/python <DATA_ROOT>/protein-design/scripts/pymol/build_pres_assets.py --pse-root <DATA_ROOT>/pd/ready_to_test/N624-B02_2026-11-24 --png-dir <DATA_ROOT>/tmp/pres_assets && tar czf <DATA_ROOT>/tmp/pres_assets.tgz -C <DATA_ROOT>/tmp/pres_assets .'
mkdir -p docs/presentation_assets
ssh -o BatchMode=yes -o ConnectTimeout=8 work 'cat <DATA_ROOT>/tmp/pres_assets.tgz && rm -rf <DATA_ROOT>/tmp/pres_assets <DATA_ROOT>/tmp/pres_assets.tgz' | tar -xzf - -C docs/presentation_assets
ls -lh docs/presentation_assets/
