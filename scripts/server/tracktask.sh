#!/bin/bash
# tracktask: live view (refresh 1 s, Ctrl-C to quit) of the bare prediction queue on the A100:
# RUNNING (task, tool, runtime, GPU memory), WAITING, FAILED, and the queue status. Read-only, own processes only.
R=${RUN_DIR:-<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict}; I=<DATA_ROOT>/pd/inputs/factorC; L=<DATA_ROOT>/logs
export TZ=UTC
fmt() { printf "%dh%02dm%02ds" $(($1/3600)) $(($1%3600/60)) $(($1%60)); }
trap 'printf "\033[?25h\n"; exit 0' INT TERM
printf '\033[?25l'
while :; do
  out=""; run=" "; me=$(id -un)
  # ---- running: GPU compute processes owned by us
  rows=""
  while IFS=, read -r pid mem; do
    pid=${pid// /}; [ -n "$pid" ] || continue
    [ "$(stat -c %U /proc/$pid 2>/dev/null)" = "$me" ] || { rows+="  (other user)  pid $pid  ${mem// /}\n"; continue; }
    args=$(ps -o args= -p $pid 2>/dev/null); et=$(ps -o etimes= -p $pid 2>/dev/null | tr -d ' ')
    case "$args" in
      *run_alphafold*) tool=af3; n=$(sed -E 's/.*--json_path=[^ ]*\/([^\/ ]+)\.json.*/\1/' <<<"$args"); key="af3:$n";;
      *<USER>-chai1-*) tool=chai1; n=$(sed -E 's/.*<USER>-chai1-([^ ]+) .*/\1/' <<<"$args"); key="chai1:$n";;
      *boltz*predict*) tool=boltz2; n=$(sed -E 's/.*predict [^ ]*\/([^\/ ]+)\.yaml.*/\1/' <<<"$args"); s=$(sed -E 's/.*--seed ([0-9]+).*/\1/' <<<"$args"); n="$n seed=$s"; key="boltz2:${n// seed=/:s}";;
      *) tool=other; n=$(cut -c1-40 <<<"$args"); key="";;
    esac
    run+="$key "
    rows+=$(printf "  %-34s %-7s %-10s %s" "$n" "$tool" "$(fmt ${et:-0})" "${mem// /}")"\n"
  done < <(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | sed 's/$/ MiB/;s/, \([0-9]*\) MiB/,\1 MiB/')
  # ---- waiting / failed
  wait=""; nw=0; nd=0; tot=0
  chk() { # key done?
    tot=$((tot+1)); if [ "$2" = 1 ]; then nd=$((nd+1)); elif [[ "$run" != *" $1 "* ]]; then wait+="  $1\n"; nw=$((nw+1)); fi; }
  for n in $(cut -f1 $I/list_af3.tsv 2>/dev/null); do [ -s $R/af3/$n/${n}_ranking_scores.csv ] && d=1 || d=0; chk "af3:$n" $d; done
  for n in $(cut -f1 $I/list_chai1.tsv 2>/dev/null); do [ -f $R/chai1/$n/DONE ] && d=1 || d=0; chk "chai1:$n" $d; done
  for n in $(cut -f1 $I/list_boltz2.tsv 2>/dev/null); do for s in 1 2 3; do [ -f $R/boltz2/$n/seed-$s/DONE ] && d=1 || d=0; chk "boltz2:$n:s$s" $d; done; done
  fail=$(grep -h "FAILED" $L/predict_af3.log $L/predict_chai1*.log $L/predict_boltz2.log 2>/dev/null | grep -v "^\[.*stage" | sed -E 's/^\[([^]]*)\] \[([a-z0-9]+)\] FAILED ([^ ]+)( seed=([0-9]+))?.*/\2:\3\5/' | sort -u)
  fl=""; nf=0
  for f in $fail; do
    t=${f%%:*}; rest=${f#*:}; name=$rest; seed=""
    [[ "$t" = boltz2 && "$rest" =~ ^(.*_bare)([0-9]+)$ ]] && { name=${BASH_REMATCH[1]}; seed=${BASH_REMATCH[2]}; }
    case $t in af3) [ -s $R/af3/$name/${name}_ranking_scores.csv ] && continue;; chai1) [ -f $R/chai1/$name/DONE ] && continue;; boltz2) [ -f $R/boltz2/$name/seed-$seed/DONE ] && continue;; esac
    fl+="  $f\n"; nf=$((nf+1))
  done
  g=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null)
  st=$(cat $L/QUEUE_STATUS 2>/dev/null | cut -c1-110)
  printf '\033[H\033[J'
  printf "tracktask  %s UTC   GPU: %s\n" "$(date -u +%H:%M:%S)" "$g"
  printf "done %d/%d   waiting %d   failed %d   queue: %s\n\n" $nd $tot $nw $nf "${st:-running}"
  printf "RUNNING\n  %-34s %-7s %-10s %s\n" task tool runtime GPU-MiB; printf "$rows"; [ -z "$rows" ] && echo "  (none)"
  printf "\nWAITING (%d)\n" $nw; printf "$wait" | head -25; [ $nw -gt 25 ] && echo "  ... +$((nw-25)) more"; [ $nw -eq 0 ] && echo "  (none)"
  printf "\nFAILED (%d)\n" $nf; printf "$fl"; [ $nf -eq 0 ] && echo "  (none)"
  sleep 1
done
