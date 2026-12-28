#!/usr/bin/env bash
# runstat: what is running on the A100, for how long, and is it still making progress? (own processes only for detail)
# Usage: bash runstat.sh        (run on the work server; or: mac "ssh work 'bash <DATA_ROOT>/protein-design/scripts/server/runstat.sh'")
LOGS=<DATA_ROOT>/logs
RUNS=<DATA_ROOT>/pd/runs
now=$(date +%s)
echo "== GPU (UTC $(date -u +%H:%M:%S)) =="
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
echo
echo "== GPU processes: user, runtime, command =="
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
  u=$(stat -c %U /proc/$p 2>/dev/null) || continue
  if [ "$u" = "$(id -un)" ]; then
    et=$(ps -o etimes= -p $p | tr -d ' '); cpu=$(ps -o time= -p $p | tr -d ' ')
    printf "%s  up %dh%02dm  cpu-time %s  %s\n" "$p" $((et/3600)) $((et%3600/60)) "$cpu" "$(ps -o args= -p $p | cut -c1-110)"
  else
    et=$(ps -o etimes= -p $p 2>/dev/null | tr -d ' '); printf "%s  (other user, up %dh%02dm)\n" "$p" $((${et:-0}/3600)) $((${et:-0}%3600/60))
  fi
done
echo
echo "== Our predict jobs: log age = time since the log last changed (hang signal: age >> one step) =="
for f in $LOGS/predict_*.log; do
  [ -f "$f" ] || continue
  age=$((now-$(stat -c %Y "$f")))
  run=$(ps -u "$(id -un)" -o args= | grep -c "[$(basename "$f" .log | sed 's/predict_//;s/_.*//' | cut -c1)]${f##*predict_}" ) 
  printf "%-28s last change %4dm ago | %s\n" "$(basename "$f")" $((age/60)) "$(tail -n 1 "$f" | tr -d '\r' | cut -c1-90)"
done
echo
echo "== Newest output file per active run dir (should keep moving) =="
for d in $(ls -dt $RUNS/*/ 2>/dev/null | head -4); do
  nf=$(find "$d" -type f -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1)
  [ -n "$nf" ] && printf "%s  newest file %dm ago: %s\n" "$(basename "$d")" $(( (now-${nf%%.*})/60 )) "$(basename "${nf#* }")"
done
echo
echo "Verdict rule: process alive + GPU util >0 + log/output changed within ~2x the usual step time (Chai-1 ~40 min/full model, AF3 ~1-2 h) = working. GPU 0% and no change for >2x = stuck."
