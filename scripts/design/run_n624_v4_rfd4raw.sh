#!/bin/bash
# End-to-end queued runner for Cys-free (0 Cys) pre-MPNN RFD4 structures from N624 v4_big.
# Resumable at every stage via .done_<stage>; optionally waits on --wait-for <done_all_path>
# plus 2 consecutive 20s idle GPU checks before launching.
#
# Usage on `work`:
#   setsid nohup bash <DATA_ROOT>/protein-design/scripts/design/run_n624_v4_rfd4raw.sh \
#     --wait-for <DATA_ROOT>/pd/runs/2026-11-23_N624_v4_big/.done_all \
#     > <DATA_ROOT>/logs/n624_v4_rfd4raw.log 2>&1 < /dev/null &
set -euo pipefail
export TZ=UTC CUDA_VISIBLE_DEVICES=0

WAIT_FOR=${WAIT_FOR:-}
while [ $# -gt 0 ]; do
  case "$1" in
    --wait-for)
      [ $# -ge 2 ] || { echo "ABORT: --wait-for requires a path" >&2; exit 2; }
      WAIT_FOR="$2"
      shift 2
      ;;
    --wait-for=*)
      WAIT_FOR="${1#--wait-for=}"
      shift
      ;;
    *)
      echo "ABORT: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

RUN=${RUN:-<DATA_ROOT>/pd/runs/2026-11-24_N624_v4_rfd4raw}
SURVIVORS_TSV=${SURVIVORS_TSV:-<DATA_ROOT>/pd/runs/2026-11-23_N624_v4_big/survivors_v4.tsv}
AF3_W=${AF3_W:-6}
MAX_RELAX=${MAX_RELAX:-0}
MAX_DESIGNS=${MAX_DESIGNS:-0}
POLL_SEC=${POLL_SEC:-20}
REQ_IDLE=${REQ_IDLE:-2}

H=<DATA_ROOT>/protein-design
M=<DATA_ROOT>/miniforge3/envs
PYM=$M/mpnn/bin/python
PYR=$M/rfd4/bin/python
PYT=$M/torch/bin/python
PYMOL=$M/pymol/bin/python
TS=${TS:-taskset -c 0-47,96-143}
export TS
ALLOW_FOREIGN_MAX_MIB=${ALLOW_FOREIGN_MAX_MIB:-0}

STATE_DIR=<DATA_ROOT>/tmp/pd_watch
STATUS_FILE="$STATE_DIR/autolaunch.status"
REGLYCO_CACHE=<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/cache
GLYCANS_TSV=<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/glycans.tsv

mkdir -p "$STATE_DIR" <DATA_ROOT>/logs <DATA_ROOT>/tmp

log(){ echo "[$(date -u +%FT%TZ)] [v4_rfd4raw] $*"; }

write_status() {
  local tmp="${STATUS_FILE}.tmp.$$"
  printf "%s\n" "$1" > "$tmp"
  mv -f "$tmp" "$STATUS_FILE"
}

cleanup_status() {
  rm -f "$STATUS_FILE"
}
trap 'cleanup_status; log "interrupted"; exit 143' INT TERM

if [ -n "$WAIT_FOR" ]; then
  log "QUEUED: waiting for $WAIT_FOR and ${REQ_IDLE}x${POLL_SEC}s idle GPU checks"
  idle_streak=0
  poll_idx=0
  prev_state=""
  while true; do
    write_status "QUEUED: 2026-11-24_N624_v4_rfd4raw (193 0-Cys pre-MPNN RFD4 seqs) waiting for v4_big + idle GPU"
    done_ready=0
    [ -f "$WAIT_FOR" ] && done_ready=1

    gpu_pids=""
    smi_ok=1
    if ! smi_out=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); then
      smi_ok=0
    else
      gpu_pids=$(echo "$smi_out" | tr -d '[:space:]')
    fi

    if [ "$done_ready" -eq 1 ] && [ "$smi_ok" -eq 1 ] && [ -z "$gpu_pids" ]; then
      idle_streak=$((idle_streak + 1))
      state="done=1,gpu=idle(${idle_streak}/${REQ_IDLE})"
    else
      idle_streak=0
      state="done=${done_ready},smi=${smi_ok},gpu_pids=${gpu_pids:-none}"
    fi

    if [ "$state" != "$prev_state" ] || [ $((poll_idx % 15)) -eq 0 ]; then
      log "Wait poll #$poll_idx: $state"
      prev_state="$state"
    fi

    if [ "$done_ready" -eq 1 ] && [ "$idle_streak" -ge "$REQ_IDLE" ]; then
      log "Gate cleared ($WAIT_FOR present, GPU empty for ${idle_streak}x${POLL_SEC}s); starting run"
      break
    fi

    poll_idx=$((poll_idx + 1))
    sleep "$POLL_SEC"
  done
fi

write_status "RUNNING: 2026-11-24_N624_v4_rfd4raw (193 0-Cys pre-MPNN RFD4 seqs)"

check_gpu() {
  local for_mib=0 for_pids="" p mib u me
  me=$(id -un)
  while IFS=',' read -r p mib; do
    p=$(echo "$p" | tr -d ' ')
    mib=$(echo "${mib:-0}" | tr -d ' ')
    [[ "$p" =~ ^[0-9]+$ ]] || continue
    u=$(ps -o user= -p "$p" 2>/dev/null | tr -d ' ' || true)
    [ -z "$u" ] && continue
    if [ "$u" != "$me" ] && [ "$p" != "${ALLOW_FOREIGN_PID:-}" ]; then
      if [ "${ALLOW_FOREIGN_MAX_MIB:-0}" -gt 0 ]; then
        [[ "$mib" =~ ^[0-9]+$ ]] || mib=0
        for_mib=$((for_mib + mib))
        for_pids="${for_pids:+$for_pids,}$p($u:${mib}M)"
      else
        log "ABORT: foreign GPU process PID=$p user=$u"
        exit 3
      fi
    fi
  done < <(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null || true)
  if [ -n "$for_pids" ]; then
    if [ "$for_mib" -le "$ALLOW_FOREIGN_MAX_MIB" ]; then
      log "COEXIST MODE: foreign GPU VRAM=${for_mib} MiB <= ${ALLOW_FOREIGN_MAX_MIB} MiB ($for_pids)"
    else
      log "ABORT: foreign GPU VRAM=${for_mib} MiB > ${ALLOW_FOREIGN_MAX_MIB} MiB ($for_pids)"
      exit 3
    fi
  fi
}
check_gpu

mkdir -p "$RUN"
TIMINGS="$RUN/timings.tsv"
if [ ! -f "$TIMINGS" ]; then
  printf "stage\tstart_utc\tend_utc\twall_sec\n" > "$TIMINGS"
fi

rec_time(){
  local stg="$1" t_start_iso="$2" t0="$3"
  local t_end_iso t1
  t_end_iso=$(date -u +%FT%TZ)
  t1=$(date +%s)
  printf "%s\t%s\t%s\t%d\n" "$stg" "$t_start_iso" "$t_end_iso" "$((t1 - t0))" >> "$TIMINGS"
}

# ---------------- Stage 1: Extract 0-Cys pre-MPNN RFD4 sequences + AF3 Sushi4 inputs ----------------
if [ ! -f "$RUN/.done_extract" ]; then
  write_status "RUNNING: 2026-11-24_N624_v4_rfd4raw (193 0-Cys pre-MPNN RFD4 seqs)"
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage 1/7: extract 0-Cys pre-MPNN RFD4 sequences from $SURVIVORS_TSV"
  $PYM "$H/scripts/design/n624_v4_rfd4raw.py" extract --run "$RUN" \
    --survivors-tsv "$SURVIVORS_TSV" --max-designs "$MAX_DESIGNS"
  $PYM "$H/scripts/design/n624_v4_rfd4raw.py" af3in --run "$RUN"
  rec_time "stage1_extract_af3in" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_extract"
fi

# ---------------- Stage 2: AF3 Complex Refold on Clean Sushi4 (574-636) ----------------
n_af3=$(ls "$RUN/af3_in/"*.json 2>/dev/null | wc -l || true)
if [ "$n_af3" -gt 0 ] && [ ! -f "$RUN/.done_af3" ]; then
  write_status "RUNNING: 2026-11-24_N624_v4_rfd4raw (193 0-Cys pre-MPNN RFD4 seqs)"
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage 2/7: AF3 complex refold on clean Sushi4 (574-636) ($n_af3 designs, W=$AF3_W)"
  bash "$H/scripts/design/run_af3_parallel.sh" "$RUN/af3_in" "$RUN/af3_out" "$AF3_W"
  rec_time "stage2_af3_s4" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_af3"
fi

# ---------------- Stage 3: Pre-score + tmol FastRelax + Strict Buried Gate ----------------
if [ "$n_af3" -gt 0 ] && [ ! -f "$RUN/.done_score" ]; then
  write_status "RUNNING: 2026-11-24_N624_v4_rfd4raw (193 0-Cys pre-MPNN RFD4 seqs)"
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage 3/7: score Sushi4 + tmol FastRelax (cap=$MAX_RELAX; intact & bur>=0.60) + strict v4_buried_intact_pass"
  OMP_NUM_THREADS=2 $TS $PYR "$H/scripts/design/n624_v4_rfd4raw.py" score --run "$RUN" \
    --min-pre-buried 0.60 --min-buried 0.75 --max-relax "$MAX_RELAX" --workers 8 --cpu-workers 16
  rec_time "stage3_score_tmol" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_score"
fi

# ---------------- Stage 4: AF3 Monomer (ONLY v4_buried_intact_pass == 1) ----------------
if [ "$n_af3" -gt 0 ] && [ ! -f "$RUN/.done_mono" ]; then
  write_status "RUNNING: 2026-11-24_N624_v4_rfd4raw (193 0-Cys pre-MPNN RFD4 seqs)"
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage 4/7: AF3 unbound monomer fold self-consistency (strictly v4_buried_intact_pass == 1)"
  $PYM "$H/scripts/design/n624_v4_rfd4raw.py" mono_in --run "$RUN"
  n_mono=$(ls "$RUN/af3_mono_in/"*.json 2>/dev/null | wc -l || true)
  if [ "$n_mono" -gt 0 ]; then
    bash "$H/scripts/design/run_af3_parallel.sh" "$RUN/af3_mono_in" "$RUN/af3_mono_out" "$AF3_W"
  fi
  $PYR "$H/scripts/design/n624_v4_rfd4raw.py" mono_score --run "$RUN"
  rec_time "stage4_mono" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_mono"
fi

# ---------------- Stage 5: AF3 arm2 (436-650) CTLD Competition (ONLY passers) ----------------
if [ "$n_af3" -gt 0 ] && [ ! -f "$RUN/.done_ctld" ]; then
  write_status "RUNNING: 2026-11-24_N624_v4_rfd4raw (193 0-Cys pre-MPNN RFD4 seqs)"
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage 5/7: AF3 arm2 (436-650 CTLD+Sushi4) competition test (strictly v4_buried_intact_pass == 1)"
  $PYM "$H/scripts/design/n624_v4_rfd4raw.py" ctld_in --run "$RUN"
  n_ctld=$(ls "$RUN/af3_arm2_in/"*.json 2>/dev/null | wc -l || true)
  if [ "$n_ctld" -gt 0 ]; then
    bash "$H/scripts/design/run_af3_parallel.sh" "$RUN/af3_arm2_in" "$RUN/af3_arm2_out" "$AF3_W"
  fi
  $PYR "$H/scripts/design/n624_v4_rfd4raw.py" ctld_score --run "$RUN" --min-buried 0.75
  rec_time "stage5_ctld_comp" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_ctld"
fi

# ---------------- Stage 6a: ReGlyco Scoring (ONLY v4_buried_intact_pass == 1) ----------------
if [ "$n_af3" -gt 0 ] && [ ! -f "$RUN/.done_reglyco" ]; then
  write_status "RUNNING: 2026-11-24_N624_v4_rfd4raw (193 0-Cys pre-MPNN RFD4 seqs)"
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage 6/7: ReGlyco v2 glycan-blocking score (--auto-uniprot-624, cached offline) on passers only"
  REG_DIR="$RUN/reglyco"
  mkdir -p "$REG_DIR/work"
  COMPLEX_ARGS=()
  if [ -s "$RUN/reglyco_targets.txt" ]; then
    while IFS= read -r pdb; do
      [ -f "$pdb" ] || continue
      did=$(basename "$pdb" .pdb)
      COMPLEX_ARGS+=(--complex "${did}=${pdb}")
    done < "$RUN/reglyco_targets.txt"
  fi
  if [ "${#COMPLEX_ARGS[@]}" -gt 0 ] && [ -f "$GLYCANS_TSV" ]; then
    "$PYT" "$H/scripts/design/reglyco_score.py" \
      "${COMPLEX_ARGS[@]}" \
      --glycans "$GLYCANS_TSV" \
      --site A:624 \
      --auto-uniprot-624 \
      --frames 200 \
      --seeds 1 \
      --cache "$REGLYCO_CACHE" \
      --workdir "$REG_DIR/work" \
      --out "$REG_DIR/scores.tsv" \
      --jobs 8 \
      --threads 4 \
      --log "<DATA_ROOT>/logs/reglyco_v4_rfd4raw.log"
  else
    log "Stage 6/7: skipped ReGlyco (passers=${#COMPLEX_ARGS[@]}, glycans_tsv=$GLYCANS_TSV)"
  fi
  $PYM "$H/scripts/design/n624_v4_rfd4raw.py" reglyco_merge --run "$RUN"
  rec_time "stage6_reglyco" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_reglyco"
fi

# ---------------- Stage 6b: PyMOL .pse Rendering (ONLY v4_buried_intact_pass == 1 & mono_fold_ok == 1) ----------------
if [ "$n_af3" -gt 0 ] && [ ! -f "$RUN/.done_pse" ]; then
  write_status "RUNNING: 2026-11-24_N624_v4_rfd4raw (193 0-Cys pre-MPNN RFD4 seqs)"
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage 6b/7: PyMOL .pse rendering into $RUN/passers_pse/ and $RUN/whole_enzyme_pse/"
  mkdir -p "$RUN/passers_pse"
  if [ -s "$RUN/pse_targets.txt" ]; then
    export PYMOL H RUN
    xargs -P 16 -I{} bash -c 'QT_QPA_PLATFORM=offscreen "$PYMOL" "$H/scripts/design/render_complexes.py" --no-png "$RUN/passers_pse" "{}"' < "$RUN/pse_targets.txt"
    if [ -f "$H/scripts/pymol/render_whole_enzyme_graft.py" ]; then
      mkdir -p "$RUN/whole_enzyme_pse"
      mapfile -t PSE_LIST < "$RUN/pse_targets.txt"
      if [ "${#PSE_LIST[@]}" -gt 0 ]; then
        QT_QPA_PLATFORM=offscreen "$PYMOL" "$H/scripts/pymol/render_whole_enzyme_graft.py" \
          --out "$RUN/whole_enzyme_pse" "${PSE_LIST[@]}"
      fi
    fi
  else
    log "Stage 6b/7: 0 passers in pse_targets.txt; skipping .pse rendering"
  fi
  rec_time "stage6b_pse" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_pse"
fi

# ---------------- Stage 7: Report + .done_all ----------------
if [ ! -f "$RUN/.done_all" ]; then
  log "Stage 7/7: generating V4_REPORT.md and RFD4RAW_SUMMARY.md"
  $PYM "$H/scripts/design/n624_v4_rfd4raw.py" report --run "$RUN"
  date -u +%FT%TZ > "$RUN/.done_all"
fi

trap - INT TERM
cleanup_status
log "ALL N624 v4_rfd4raw STAGES FINISHED ($RUN)"
