#!/bin/bash
# Pre-MPNN gate energies for one arm: tmol N624-vs-binder energy on raw backbone-stage complexes, and after shell side-chain repack/min.
# Usage: bash run_tmol_pre.sh <dir with complex pdb/cif> <out dir>
set -uo pipefail
export TZ=UTC CUDA_VISIBLE_DEVICES=0
H=$(cd "$(dirname "$0")/../.." && pwd); mkdir -p $2; cd <DATA_ROOT>/tmp
exec 9><DATA_ROOT>/tmp/gpu.lock; flock -s 9
for m in raw shell; do
  taskset -c 0-47,96-143 <DATA_ROOT>/miniforge3/envs/rfd4/bin/python $H/scripts/design/tmol_n624_energy.py --mode $m --out $2/tmol_$m.tsv --write-dir $2/$m $1/*.pdb > $2/tmol_$m.log 2>&1
  echo "$m exit $?"
done
