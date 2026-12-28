#!/bin/bash
# Launcher for make_controls.py on the work server (binder-alone controls, AF3 monomer only).
# Usage: run_make_controls.sh <stage|af3|pass|full> <run dir> [--picks A,B] [--n N] [--omit_hot X] [--pass_name first|second]
#   pass = prep mpnn af3in af3 score;  full = pass on RUN, then second pass (omit_hot "") on picks without fold-ok candidate in RUN/p2, then select.
# Detach it yourself (setsid nohup ... &). AF3: run_af3_parallel.sh (2 workers, flock -s GPU lock), resumable, retried up to 2x if outputs are missing.
# Progress (done/total, ETA, failed-output count) -> <DATA_ROOT>/logs/controls_full.log (UTC).
set -uo pipefail
ST=$1; RUN=$2; shift 2
H=<DATA_ROOT>/protein-design; PY=<DATA_ROOT>/miniforge3/envs/mpnn/bin/python; PL=<DATA_ROOT>/logs/controls_full.log; mkdir -p $RUN $H/logs <DATA_ROOT>/logs
say() { echo "[$(date -u +%FT%TZ)] $*" >> $PL; }
mc() { $PY -I $H/scripts/design/make_controls.py "$1" --run $RUN "${@:2}"; }
af3() {   # monomer jsons -> predictions; progress line every 60 s
  local IN=$RUN/af3_mono_in OUT=$RUN/af3_mono_out try
  for try in 1 2 3; do
    local tot=$(ls $IN/*.json | wc -l) t0=$(date +%s)
    bash $H/scripts/design/run_af3_parallel.sh $IN $OUT 2 & local pid=$!
    while kill -0 $pid 2>/dev/null; do sleep 60
      local d=$(ls $OUT/*/*_summary_confidences.json 2>/dev/null | wc -l) e=$(( $(date +%s)-t0 ))
      local empty=$(for x in $OUT/*/; do [ -s ${x}$(basename $x)_summary_confidences.json ] || echo $x; done 2>/dev/null | wc -l)
      say "$(basename $RUN) af3 try$try done $d/$tot ($((100*d/tot)) %) elapsed ${e}s ETA $(( d>0 ? e*(tot-d)/d : -1 ))s dirs_without_summary=$empty"
    done; wait $pid
    local miss=$(( tot - $(ls $OUT/*/*_summary_confidences.json 2>/dev/null | wc -l) )); say "$(basename $RUN) af3 try$try finished, missing=$miss"
    [ $miss -le 0 ] && return 0
  done; return 1
}
pass() { for s in prep mpnn af3in; do mc $s "$@" || return 1; done; af3 || return 1; mc score "$@"; }
case $ST in
  af3) af3;;
  pass) pass "$@";;
  full)
    say "full start run=$RUN"; pass "$@" || { say "FAILED pass 1"; exit 1; }
    W=$(mc weak "$@" | tail -1); say "picks without fold-ok candidate after pass 1: ${W:-none}"
    SEC=""
    if [ -n "$W" ]; then SEC=$RUN/p2
      ( RUN=$SEC; pass "$@" --picks "$W" --omit_hot "" --pass_name second ) || { say "FAILED pass 2"; exit 1; }; fi
    mc select ${SEC:+--second $SEC} "$@" || { say "FAILED select"; exit 1; }; say "full DONE 100 %";;
  *) mc $ST "$@";;
esac
