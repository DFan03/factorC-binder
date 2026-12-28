#!/bin/bash
# Chai-1 over list_chai1.tsv (single-sequence by default; '__msa' rows use local aligned.pqt only). Resumable.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); source "$HERE/common.sh"; pd_init chai1
source <DATA_ROOT>/miniforge3/etc/profile.d/conda.sh && conda activate chai1
export CHAI_DOWNLOADS_DIR=${CHAI_DOWNLOADS_DIR:-<DATA_ROOT>/pd/weights/chai1}
export CUDA_VISIBLE_DEVICES=0
gpu_lock_and_check
mapfile -t ROWS < <(select_rows "$INPUTS/list_chai1.tsv")
[ "${WITH_MSA:-0}" = 1 ] || mapfile -t ROWS < <(printf '%s\n' "${ROWS[@]}" | grep -v '__msa')
TOTAL=${#ROWS[@]}; DONE=0; T0=$(date +%s); log "mode=$MODE seeds='$SEEDS' samples=$SAMPLES total=$TOTAL run=$RUN_DIR"
for row in "${ROWS[@]}"; do
  IFS=$'\t' read -r name fasta restr msa <<<"$row"
  out="$RUN_DIR/chai1/$name"
  if [ -f "$out/DONE" ]; then DONE=$((DONE+1)); continue; fi
  log "start $name"
  rm_partial "$out"; mkdir -p "$out"
  args=(--fasta "$fasta" --out "$out" --seeds $SEEDS --samples "$SAMPLES")
  [ "$restr" != "-" ] && args+=(--restraints "$restr")
  [ "$msa" != "-" ] && args+=(--msa-dir "$msa")
  # hardlink of the env python named <USER>-chai1-<construct>: nvidia-smi then shows who/what uses the GPU
  PYN="$CONDA_PREFIX/bin/<USER>-chai1-$name"; ln -f "$(readlink -f "$CONDA_PREFIX/bin/python")" "$PYN"
  if taskset -c 0-47,96-143 "$PYN" "$HERE/chai_fold.py" "${args[@]}" >"$out/run.log" 2>&1; then
    touch "$out/DONE"; DONE=$((DONE+1)); log "ok $name"
  else
    log "FAILED $name (see $out/run.log)"; tail -n 5 "$out/run.log"
  fi
  rm -f "$PYN"
  progress "$DONE" "$TOTAL" "$T0"
done
log "finished done=$DONE/$TOTAL"
