#!/bin/bash
# Master runner for the big N624 run. Launch: setsid nohup bash run_big_n624.sh > /dev/null 2>&1 < /dev/null &
# Supervises one python loop per stage (gen, filter, down, report); restarts a dead loop unless state/<stage>.finished exists
# (so stage scripts added later are picked up without restart). Stop: touch state/STOP (graceful) ; resume: rerun this script (markers skip done units).
R=<DATA_ROOT>/pd/runs/2026-11-20_N624_big; S=$R/state; BIG=<DATA_ROOT>/protein-design/scripts/design/big
PY=<DATA_ROOT>/miniforge3/envs/rfd4/bin/python
mkdir -p $S $R/logs <DATA_ROOT>/logs
echo $$ > $S/master.pid
while true; do
  for st in gen filter down report; do
    [ -f $S/$st.finished ] && continue
    [ -f $BIG/big_$st.py ] || continue
    pid=$(cat $S/$st.pid 2>/dev/null)
    if [ -z "$pid" ] || ! kill -0 $pid 2>/dev/null; then
      setsid nohup $PY $BIG/big_$st.py >> $R/logs/$st.out 2>&1 < /dev/null &
      echo $! > $S/$st.pid; echo "[$(date -u +%FT%TZ)] [master] started $st pid $!" >> <DATA_ROOT>/logs/n624_big.log
    fi
  done
  [ -f $S/STOP ] && [ -f $S/gen.finished ] && [ -f $S/filter.finished ] && [ -f $S/down.finished ] && break
  sleep 60
done
