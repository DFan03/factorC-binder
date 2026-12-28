#!/bin/bash
# Controlled head-to-head SolubleMPNN run on the 45 v2_sprint arm2 survivor backbones.
# Launch detached on `work`:
#   setsid nohup bash <DATA_ROOT>/protein-design/scripts/design/run_n624_v2_soluble.sh \
#     > <DATA_ROOT>/logs/n624_v2_soluble.log 2>&1 < /dev/null &
set -euo pipefail
export TZ=UTC CUDA_VISIBLE_DEVICES=0

RUN=${RUN:-<DATA_ROOT>/pd/runs/2026-11-23_N624_v2_soluble}
MAX_SURV=${MAX_SURV:-0}
MAX_RELAX=${MAX_RELAX:-20}
AF3_W=${AF3_W:-4}

H=<DATA_ROOT>/protein-design
M=<DATA_ROOT>/miniforge3/envs
PYM=$M/mpnn/bin/python
PYR=$M/rfd4/bin/python
PYMOL=$M/pymol/bin/python
TS="taskset -c 0-47,96-143"

mkdir -p "$RUN" <DATA_ROOT>/logs <DATA_ROOT>/tmp

log(){ echo "[$(date -u +%FT%TZ)] [v2:soluble] $*"; }

check_gpu() {
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
    u=$(ps -o user= -p "$p" 2>/dev/null | tr -d ' ' || true)
    [ -z "$u" ] && continue
    if [ "$u" != "$(id -un)" ]; then
      log "ABORT: foreign GPU process PID=$p user=$u"
      exit 3
    fi
  done
}
check_gpu

# ---------------- Stage 1: SolubleMPNN + AF3 Sushi4 inputs ----------------
if [ ! -f "$RUN/.done_mpnn" ]; then
  t0=$(date +%s)
  log "Stage 1/4: SolubleMPNN (45 survivors, T=0.15, 12 batches, keep<=8/BB, 0 C/P, Ala<=25%, 0 N-X-S/T)"
  $PYM "$H/scripts/design/n624_v2_soluble.py" mpnn --run "$RUN" --max-survivors "$MAX_SURV"
  $PYM "$H/scripts/design/n624_v2_soluble.py" af3in --run "$RUN"
  date -u +%FT%TZ > "$RUN/.done_mpnn"
  log "Stage 1/4 done in $(( $(date +%s) - t0 )) s"
fi

# ---------------- Stage 2: AF3 Complex Refold on Clean Sushi4 (574-636) ----------------
n_af3=$(ls "$RUN/af3_in/"*.json 2>/dev/null | wc -l || true)
if [ "$n_af3" -gt 0 ] && [ ! -f "$RUN/.done_af3" ]; then
  t0=$(date +%s)
  log "Stage 2/4: AF3 complex refold on clean Sushi4 (574-636) ($n_af3 designs, W=$AF3_W)"
  bash "$H/scripts/design/run_af3_parallel.sh" "$RUN/af3_in" "$RUN/af3_out" "$AF3_W"
  date -u +%FT%TZ > "$RUN/.done_af3"
  log "Stage 2/4 done in $(( $(date +%s) - t0 )) s"
fi

# ---------------- Stage 3: Score + Pre-pass tmol FastRelax ----------------
if [ "$n_af3" -gt 0 ] && [ ! -f "$RUN/.done_score" ]; then
  t0=$(date +%s)
  log "Stage 3/4: score Sushi4 + 4-model intact_clash_ok + tmol FastRelax (<= $MAX_RELAX pre-passers)"
  OMP_NUM_THREADS=2 $TS $PYR "$H/scripts/design/n624_v2_soluble.py" score --run "$RUN" --max-relax "$MAX_RELAX"
  date -u +%FT%TZ > "$RUN/.done_score"
  log "Stage 3/4 done in $(( $(date +%s) - t0 )) s"
fi

# ---------------- Stage 4: Monomer + arm2 CTLD-Competition Follow-up + PSE ----------------
if [ "$n_af3" -gt 0 ] && [ ! -f "$RUN/.done_followup" ]; then
  t0=$(date +%s)
  log "Stage 4/4: follow-up AF3 monomer + arm2 (436-650) CTLD competition + PSE"
  $PYM "$H/scripts/design/n624_v2_soluble.py" followup_in --run "$RUN"
  n_mono=$(ls "$RUN/af3_mono_in/"*.json 2>/dev/null | wc -l || true)
  if [ "$n_mono" -gt 0 ]; then
    bash "$H/scripts/design/run_af3_parallel.sh" "$RUN/af3_mono_in" "$RUN/af3_mono_out" "$AF3_W"
  fi
  n_ctld=$(ls "$RUN/ctld_comp_in/"*.json 2>/dev/null | wc -l || true)
  if [ "$n_ctld" -gt 0 ]; then
    bash "$H/scripts/design/run_af3_parallel.sh" "$RUN/ctld_comp_in" "$RUN/ctld_comp_out" "$AF3_W"
  fi
  $PYR "$H/scripts/design/n624_v2_soluble.py" followup_score --run "$RUN"

  mkdir -p "$RUN/passers_pse"
  if [ -s "$RUN/pse_targets.txt" ]; then
    export PYMOL H RUN
    xargs -P 8 -I{} bash -c 'QT_QPA_PLATFORM=offscreen "$PYMOL" "$H/scripts/design/render_complexes.py" --no-png "$RUN/passers_pse" "{}"' < "$RUN/pse_targets.txt"
  fi
  date -u +%FT%TZ > "$RUN/.done_followup"
  log "Stage 4/4 done in $(( $(date +%s) - t0 )) s"
fi

date -u +%FT%TZ > "$RUN/.done_all"
log "ALL SOLUBLE EXPERIMENT STAGES FINISHED ($RUN)"
