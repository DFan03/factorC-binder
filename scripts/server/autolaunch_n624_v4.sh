#!/usr/bin/env bash
# Detached server-side adaptive auto-launcher for N624 v4 on `work`.
# Polls GPU every 60s; requires 3 consecutive idle checks (~2-3 min) with 0 foreign
# compute PIDs before sizing the batch to fit before DEADLINE_ISO (00:15Z, 15 min
# ahead of 00:30Z). If the GPU never clears by FALLBACK_ISO (21:50Z) and foreign
# VRAM <= 8000 MiB, launches a gentle coexist sprint on cores 24-47,120-143.
set -euo pipefail
export TZ=UTC

H=<DATA_ROOT>/protein-design
RUNNER="$H/scripts/design/run_n624_v4.sh"
RUN=${RUN:-<DATA_ROOT>/pd/runs/2026-11-23_N624_v4_big}
RUN_LOG=${RUN_LOG:-<DATA_ROOT>/logs/n624_v4_big.log}
STATE_DIR=<DATA_ROOT>/tmp/pd_watch
STATUS_FILE="$STATE_DIR/autolaunch.status"

DEADLINE_ISO=${DEADLINE_ISO:-2026-11-24T00:15:00Z}
FALLBACK_ISO=${FALLBACK_ISO:-2026-11-23T21:50:00Z}
DEADLINE_EPOCH=$(date -u -d "$DEADLINE_ISO" +%s)
FALLBACK_EPOCH=$(date -u -d "$FALLBACK_ISO" +%s)

POLL_SEC=${POLL_SEC:-60}
REQ_IDLE=${REQ_IDLE:-3}
COEXIST_MAX_MIB=${COEXIST_MAX_MIB:-8000}

mkdir -p "$STATE_DIR" <DATA_ROOT>/logs <DATA_ROOT>/pd/runs <DATA_ROOT>/tmp

log() { echo "[$(date -u +%FT%TZ)] [autolaunch] $*"; }

write_status() {
  local tmp="${STATUS_FILE}.tmp.$$"
  printf "%s\n" "$1" > "$tmp"
  mv -f "$tmp" "$STATUS_FILE"
}

trap 'write_status "STOPPED: autolaunch interrupted"; log "interrupted"; exit 143' INT TERM

if [ -f "$RUN/.done_all" ]; then
  write_status "DONE: $(basename "$RUN") already finished"
  log "ABORT: $RUN/.done_all already exists; nothing to do."
  exit 0
fi

if ps -u "$(id -un)" -o pid=,args= | awk '$2 ~ /(^|\/)(bash|sh)$/ && $3 ~ /\/run_n624_v4\.sh$/ {found=1} END {exit !found}'; then
  write_status "LAUNCHED: $(basename "$RUN") (runner already active)"
  log "ABORT: run_n624_v4.sh is already running; exiting."
  exit 0
fi

query_foreign_gpu() {
  FOREIGN_COUNT=0
  FOREIGN_MIB=0
  FOREIGN_DESC=""
  local smi_out me p mib u
  if ! smi_out=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null); then
    FOREIGN_COUNT=-1
    return 0
  fi
  me=$(id -un)
  while IFS=',' read -r p mib; do
    p=$(echo "$p" | tr -d ' ')
    mib=$(echo "${mib:-0}" | tr -d ' ')
    [[ "$p" =~ ^[0-9]+$ ]] || continue
    u=$(ps -o user= -p "$p" 2>/dev/null | tr -d ' ' || true)
    [ -z "$u" ] && continue
    if [ "$u" != "$me" ]; then
      [[ "$mib" =~ ^[0-9]+$ ]] || mib=0
      FOREIGN_COUNT=$((FOREIGN_COUNT + 1))
      FOREIGN_MIB=$((FOREIGN_MIB + mib))
      FOREIGN_DESC="${FOREIGN_DESC:+$FOREIGN_DESC,}$p($u:${mib}M)"
    fi
  done <<< "$smi_out"
}

launch_runner() {
  local tag="$1" nbb="$2"
  export MODE=big RUN NSHARDS PER_SHARD GEN_W AF3_W MAX_SURV MAX_AF3 MAX_RELAX STAGE2_CUTOFF_EPOCH
  local cutoff_iso
  cutoff_iso=$(date -u -d "@$STAGE2_CUTOFF_EPOCH" +%FT%TZ)
  write_status "LAUNCHED: $(basename "$RUN") (${nbb} BBs)"
  log "LAUNCH ($tag): RUN=$RUN NSHARDS=$NSHARDS PER_SHARD=$PER_SHARD (${nbb} BBs) GEN_W=$GEN_W AF3_W=$AF3_W MAX_SURV=$MAX_SURV MAX_AF3=$MAX_AF3 MAX_RELAX=$MAX_RELAX STAGE2_CUTOFF_EPOCH=$STAGE2_CUTOFF_EPOCH ($cutoff_iso) ALLOW_FOREIGN_MAX_MIB=${ALLOW_FOREIGN_MAX_MIB:-0} TS=${TS:-default} -> $RUN_LOG"
  trap - INT TERM
  exec bash "$RUNNER" > "$RUN_LOG" 2>&1
}

launch_idle() {
  local now="$1"
  local rem_sec=$((DEADLINE_EPOCH - now))
  local reserve
  if [ "$rem_sec" -ge 33600 ]; then
    NSHARDS=24; PER_SHARD=50; GEN_W=6; AF3_W=4; MAX_SURV=250; MAX_AF3=1500; MAX_RELAX=70; reserve=9000
  elif [ "$rem_sec" -ge 25800 ]; then
    NSHARDS=18; PER_SHARD=50; GEN_W=6; AF3_W=4; MAX_SURV=200; MAX_AF3=1200; MAX_RELAX=60; reserve=7500
  elif [ "$rem_sec" -ge 18600 ]; then
    NSHARDS=12; PER_SHARD=50; GEN_W=6; AF3_W=4; MAX_SURV=150; MAX_AF3=900; MAX_RELAX=45; reserve=6000
  elif [ "$rem_sec" -ge 11400 ]; then
    NSHARDS=6; PER_SHARD=50; GEN_W=6; AF3_W=4; MAX_SURV=80; MAX_AF3=480; MAX_RELAX=30; reserve=3900
  elif [ "$rem_sec" -ge 6600 ]; then
    NSHARDS=6; PER_SHARD=25; GEN_W=6; AF3_W=4; MAX_SURV=45; MAX_AF3=270; MAX_RELAX=20; reserve=2700
  else
    NSHARDS=4; PER_SHARD=15; GEN_W=4; AF3_W=4; MAX_SURV=20; MAX_AF3=120; MAX_RELAX=12; reserve=1800
  fi
  STAGE2_CUTOFF_EPOCH=$((DEADLINE_EPOCH - reserve))
  launch_runner "idle rem=${rem_sec}s" "$((NSHARDS * PER_SHARD))"
}

launch_coexist() {
  export ALLOW_FOREIGN_MAX_MIB=8000
  export TS="taskset -c 24-47,120-143"
  NSHARDS=4; PER_SHARD=25; GEN_W=2; AF3_W=2; MAX_SURV=35; MAX_AF3=200; MAX_RELAX=15
  STAGE2_CUTOFF_EPOCH=$((DEADLINE_EPOCH - 3000))
  launch_runner "coexist foreign=${FOREIGN_MIB}MiB" "$((NSHARDS * PER_SHARD))"
}

log "Armed: RUN=$RUN DEADLINE=$DEADLINE_ISO ($DEADLINE_EPOCH) FALLBACK=$FALLBACK_ISO ($FALLBACK_EPOCH) POLL=${POLL_SEC}s REQ_IDLE=$REQ_IDLE"

idle_streak=0
poll_idx=0
prev_desc="__init__"

while true; do
  now=$(date +%s)
  rem_sec=$((DEADLINE_EPOCH - now))
  hrs_left=$(awk -v r="$rem_sec" 'BEGIN{printf "%.1f", r/3600.0}')

  query_foreign_gpu

  if [ "$FOREIGN_COUNT" -lt 0 ]; then
    idle_streak=0
    write_status "ARMED: nvidia-smi query error; retrying (idle 0/${REQ_IDLE}, ${hrs_left}h to 00:15Z deadline)"
    log "WARNING: nvidia-smi query failed; resetting idle streak"
  elif [ "$FOREIGN_COUNT" -eq 0 ]; then
    idle_streak=$((idle_streak + 1))
    write_status "ARMED: GPU clear! confirming idle ${idle_streak}/${REQ_IDLE} (${hrs_left}h to 00:15Z deadline)"
    log "GPU idle check ${idle_streak}/${REQ_IDLE} passed (${hrs_left}h to deadline)"
    if [ "$idle_streak" -ge "$REQ_IDLE" ]; then
      launch_idle "$now"
    fi
  else
    idle_streak=0
    if [ "$now" -ge "$FALLBACK_EPOCH" ]; then
      if [ "$FOREIGN_MIB" -le "$COEXIST_MAX_MIB" ]; then
        log "Fallback deadline $FALLBACK_ISO reached with foreign GPU VRAM=${FOREIGN_MIB} MiB <= ${COEXIST_MAX_MIB} MiB ($FOREIGN_DESC); launching gentle coexist sprint"
        launch_coexist
      else
        write_status "BLOCKED: foreign GPU using ${FOREIGN_MIB} MiB at fallback deadline"
        log "BLOCKED: foreign GPU using ${FOREIGN_MIB} MiB > ${COEXIST_MAX_MIB} MiB at fallback deadline ($FOREIGN_DESC); exiting"
        exit 2
      fi
    fi
    write_status "ARMED: waiting for foreign GPU job(s) to clear (idle 0/${REQ_IDLE}, ${hrs_left}h to 00:15Z deadline)"
    if [ "$FOREIGN_DESC" != "$prev_desc" ] || [ $((poll_idx % 10)) -eq 0 ]; then
      log "Waiting: ${FOREIGN_COUNT} foreign GPU job(s), ${FOREIGN_MIB} MiB [$FOREIGN_DESC], ${hrs_left}h to deadline"
      prev_desc="$FOREIGN_DESC"
    fi
  fi

  poll_idx=$((poll_idx + 1))
  sleep "$POLL_SEC"
done
