#!/bin/bash
# Boltz-2 over list_boltz2.tsv (bare constructs only: no native glycan entity). 'msa: empty' unless '__msa' rows. Resumable.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); source "$HERE/common.sh"; pd_init boltz2
source <DATA_ROOT>/miniforge3/etc/profile.d/conda.sh && conda activate boltz2
export BOLTZ_CACHE=${BOLTZ_CACHE:-<DATA_ROOT>/pd/weights/boltz2} CUDA_VISIBLE_DEVICES=0
gpu_lock_and_check
mapfile -t ROWS < <(select_rows "$INPUTS/list_boltz2.tsv")
[ "${WITH_MSA:-0}" = 1 ] || mapfile -t ROWS < <(printf '%s\n' "${ROWS[@]}" | grep -v '__msa')
TOTAL=$(( ${#ROWS[@]} * $(wc -w <<<"$SEEDS") )); DONE=0; T0=$(date +%s)
log "mode=$MODE seeds='$SEEDS' samples=$SAMPLES total=$TOTAL run=$RUN_DIR (glycans skipped: Boltz-2 has no glycan entity)"
for row in "${ROWS[@]}"; do
  IFS=$'\t' read -r name yaml <<<"$row"
  for seed in $SEEDS; do
    out="$RUN_DIR/boltz2/$name/seed-$seed"
    if [ -f "$out/DONE" ]; then DONE=$((DONE+1)); continue; fi
    log "start $name seed=$seed"; rm_partial "$out"; mkdir -p "$out"
    if taskset -c 0-47,96-143 boltz predict "$yaml" --no_kernels --out_dir "$out" --accelerator gpu --devices 1 \
         --diffusion_samples "$SAMPLES" --recycling_steps 3 --sampling_steps 200 --seed "$seed" \
         --write_full_pae --num_workers 4 --preprocessing-threads 32 >"$out/run.log" 2>&1; then
      touch "$out/DONE"; DONE=$((DONE+1)); log "ok $name seed=$seed"
    else
      log "FAILED $name seed=$seed (see $out/run.log)"; tail -n 5 "$out/run.log"
    fi
    progress "$DONE" "$TOTAL" "$T0"
  done
done
log "finished done=$DONE/$TOTAL"
