#!/bin/bash
# AlphaFold 3 (read-only install in /opt/soft/alphafold3; outputs/config copies in <DATA_ROOT>). Resumable.
# DRY : Sushi4_bare only, 1 seed, 1 sample, per-construct data pipeline (no cache).
# FULL: stage 0 data pipeline once on the full-length chain (CPU, outside the GPU lock) -> cached MSA json ->
#       make_inputs.py --af3-msa-json re-writes all jsons with the cropped MSA -> inference loop (5 seeds x 5 samples).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); source "$HERE/common.sh"; pd_init af3
AF3=/opt/soft/alphafold3; ENV=/opt/soft/anaconda3/envs/af3
PY=$ENV/bin/python; export PATH=$ENV/bin:$PATH PYTHONDONTWRITEBYTECODE=1
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false" XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=0
COMMON=(--model_dir=$AF3/models --db_dir=$AF3/public_databases --jax_compilation_cache_dir=<DATA_ROOT>/tmp/jax_cache_af3)
mkdir -p <DATA_ROOT>/tmp/jax_cache_af3
OUT=$RUN_DIR/af3; AF3_SAMPLES=${AF3_SAMPLES:-5}; [ "$MODE" = DRY ] && AF3_SAMPLES=1
RESOLVE=true

if [ "$MODE" = FULL ]; then
  CACHE=$RUN_DIR/af3_msa_cache/msa_full/msa_full_data.json
  if [ ! -s "$CACHE" ]; then
    # jackhmmer runs 4 databases in parallel threads: n_cpu 8 -> 32 threads; 16 -> 64 only if the box is idle
    LOAD=$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1); NCPU=8; [ "$LOAD" -lt 8 ] && NCPU=16
    log "stage 0: data pipeline on full-length chain, jackhmmer_n_cpu=$NCPU (load1=$LOAD)"
    mkdir -p "$RUN_DIR/af3_msa_cache"
    taskset -c 0-47,96-143 $PY $AF3/run_alphafold.py --json_path="$INPUTS/af3_seed/msa_full.json" \
      --output_dir="$RUN_DIR/af3_msa_cache" --norun_inference --jackhmmer_n_cpu=$NCPU --nhmmer_n_cpu=8 \
      --force_output_dir=true "${COMMON[@]}" || { log "FAILED stage 0"; exit 1; }
  fi
  [ -s "$CACHE" ] || { log "no cached MSA json at $CACHE"; exit 1; }
  log "stage 0b: embedding cropped MSA into all AF3 jsons"
  [ -n "${SKIP_REGEN:-}" ] || $PY "$HERE/make_inputs.py" --out "$INPUTS" --af3-msa-json "$CACHE" || exit 1   # stdlib only
  RESOLVE=false   # custom MSA: do not dedup against (empty) paired MSA
  LIST=$INPUTS/list_af3.tsv
else
  LIST=$RUN_DIR/list_dry.tsv; printf '%s\t%s\n' "$DRY_NAME" "$INPUTS/af3_dry/$DRY_NAME.json" >"$LIST"
fi

gpu_lock_and_check
mapfile -t ROWS < <(select_rows "$LIST"); TOTAL=${#ROWS[@]}; DONE=0; T0=$(date +%s)
log "mode=$MODE total=$TOTAL samples=$AF3_SAMPLES resolve_msa_overlaps=$RESOLVE run=$RUN_DIR"
for row in "${ROWS[@]}"; do
  IFS=$'\t' read -r name json <<<"$row"
  if [ -s "$OUT/$name/${name}_ranking_scores.csv" ]; then DONE=$((DONE+1)); continue; fi
  log "start $name"; rm_partial "$OUT/$name"; mkdir -p "$OUT"
  if taskset -c 0-47,96-143 $PY $AF3/run_alphafold.py --json_path="$json" --output_dir="$OUT" \
       --num_diffusion_samples=$AF3_SAMPLES --num_recycles=10 --resolve_msa_overlaps=$RESOLVE \
       --jackhmmer_n_cpu=8 --nhmmer_n_cpu=8 "${COMMON[@]}" >"$OUT/$name.run.log" 2>&1; then
    DONE=$((DONE+1)); log "ok $name"
  else
    log "FAILED $name (see $OUT/$name.run.log)"; tail -n 5 "$OUT/$name.run.log"
  fi
  progress "$DONE" "$TOTAL" "$T0"
done
log "finished done=$DONE/$TOTAL"
