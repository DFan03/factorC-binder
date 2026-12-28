#!/bin/bash
# resume filter 1b binder stage with more processes: stop own old run, relaunch only not-done designs. Usage: bash restart_filter1b.sh <nparts> <round>
pkill -u <USER> -f "scripts/design/[r]un_filter1b.sh"; pkill -u <USER> -f "scripts/design/[f]ilter1b.py binder"; sleep 3
cd <DATA_ROOT>/protein-design
exec setsid nohup bash scripts/design/run_filter1b.sh <DATA_ROOT>/pd/runs/2026-11-20_N624_pipeline/filter1b "0 1 2 3" $1 0 $2 >> <DATA_ROOT>/logs/filter1b.log 2>&1 < /dev/null
