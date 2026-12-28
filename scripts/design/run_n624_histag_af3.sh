#!/bin/bash
# End-to-end N624 GGGSGGGS+HHHHHH direct AF3 + tmol + Stage-2 Rescue + ReGlyco + Tagged PSE runner.
# Resumable at every stage via .done_<stage>; writes $RUN/timings.tsv for pd_watch.sh.
#
# Usage on `work`:
#   Polite side-by-side full run (all 17 picks + ReGlyco + 51 tagged PSEs + handover sync tarball):
#     MODE=full AF3_W=2 TS="taskset -c 16-47,112-143" ALLOW_FOREIGN_PID=3099761 ALLOW_FOREIGN_MAX_MIB=800 \
#       setsid nohup bash <DATA_ROOT>/protein-design/scripts/design/run_n624_histag_af3.sh \
#       > <DATA_ROOT>/logs/n624_histag_full.log 2>&1 < /dev/null &
set -euo pipefail
export TZ=UTC CUDA_VISIBLE_DEVICES=0 TMPDIR=<DATA_ROOT>/tmp
export HF_HOME=<DATA_ROOT>/hf_cache HF_ENDPOINT=https://hf-mirror.com

MODE=${MODE:-dryrun}
DATE_UTC=${DATE_UTC:-$(date -u +%F)}
RUN=${RUN:-<DATA_ROOT>/pd/runs/${DATE_UTC}_N624_histag_${MODE}}
DRYRUN_SEED_DIR=${DRYRUN_SEED_DIR:-<DATA_ROOT>/pd/runs/${DATE_UTC}_N624_histag_dryrun}

if [ "$MODE" = "dryrun" ]; then
  PICKS_SUBSET=${PICKS_SUBSET:-BB25-A,BB26-A}
  AF3_W=${AF3_W:-2}
  RELAX_W=${RELAX_W:-2}
  SEED_ARG=()
elif [ "$MODE" = "full" ]; then
  PICKS_SUBSET=${PICKS_SUBSET:-}
  AF3_W=${AF3_W:-6}
  RELAX_W=${RELAX_W:-6}
  if [ -d "$DRYRUN_SEED_DIR" ]; then
    SEED_ARG=(--seed-run "$DRYRUN_SEED_DIR")
  else
    SEED_ARG=()
  fi
else
  echo "ABORT: unknown MODE=$MODE (expected dryrun or full)" >&2
  exit 2
fi

H=<DATA_ROOT>/protein-design
M=<DATA_ROOT>/miniforge3/envs
PYM=$M/mpnn/bin/python
PYR=$M/rfd4/bin/python
PYT=$M/torch/bin/python
PYP=$M/pymol/bin/python
FULL_CIF=<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_model.cif
GLYCANS_TSV=<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/glycans.tsv
REGLYCO_CACHE=<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/cache
TS=${TS:-taskset -c 16-47,112-143}
export TS
ALLOW_FOREIGN_MAX_MIB=${ALLOW_FOREIGN_MAX_MIB:-0}

mkdir -p "$RUN" <DATA_ROOT>/logs <DATA_ROOT>/tmp
TIMINGS="$RUN/timings.tsv"
if [ ! -f "$TIMINGS" ]; then
  printf "stage\tstart_utc\tend_utc\twall_sec\n" > "$TIMINGS"
fi

log() { echo "[$(date -u +%FT%TZ)] [histag:$MODE] $*"; }
rec_time() {
  local stg="$1" t_start_iso="$2" t0="$3"
  local t_end_iso t1
  t_end_iso=$(date -u +%FT%TZ)
  t1=$(date +%s)
  printf "%s\t%s\t%s\t%d\n" "$stg" "$t_start_iso" "$t_end_iso" "$((t1 - t0))" >> "$TIMINGS"
}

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
        log "ABORT: foreign GPU process PID=$p user=$u (set ALLOW_FOREIGN_PID=$p only with user permission)"
        exit 3
      fi
    elif [ "$u" != "$me" ] && [ "$p" = "${ALLOW_FOREIGN_PID:-}" ]; then
      [[ "$mib" =~ ^[0-9]+$ ]] || mib=0
      if [ "${ALLOW_FOREIGN_MAX_MIB:-0}" -gt 0 ] && [ "$mib" -gt "$ALLOW_FOREIGN_MAX_MIB" ]; then
        log "ABORT: approved foreign PID=$p VRAM=${mib} MiB > ${ALLOW_FOREIGN_MAX_MIB} MiB cap"
        exit 3
      fi
      log "COEXIST MODE: approved foreign PID=$p ($u:${mib} MiB), pinned to '$TS', AF3_W=$AF3_W"
    fi
  done < <(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null || true)
  if [ -n "$for_pids" ]; then
    if [ "$for_mib" -le "$ALLOW_FOREIGN_MAX_MIB" ]; then
      log "COEXIST MODE: foreign GPU VRAM=${for_mib} MiB <= ${ALLOW_FOREIGN_MAX_MIB} MiB allowed ($for_pids)"
    else
      log "ABORT: foreign GPU VRAM=${for_mib} MiB > ${ALLOW_FOREIGN_MAX_MIB} MiB allowed ($for_pids)"
      exit 3
    fi
  fi
}
check_gpu

# ---------------- Stage 1: Prep Primary N_his & C_his Constructs (+ Dry-Run Seed) ----------------
if [ ! -f "$RUN/.done_prep" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage 1/6: prep GGGSGGGS+HHHHHH N_his + C_his AF3 JSONs (s4, mono, arm2) for picks='${PICKS_SUBSET:-ALL_17}'"
  CUDA_VISIBLE_DEVICES="" $TS "$PYM" "$H/scripts/design/n624_histag_af3.py" prep \
    --run "$RUN" ${PICKS_SUBSET:+--picks "$PICKS_SUBSET"} "${SEED_ARG[@]}"
  rec_time "stage1_prep" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_prep"
fi

# ---------------- Stage 2: AF3 Oracles 1-3 (Sushi4, Monomer, arm2) ----------------
if [ ! -f "$RUN/.done_af3" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  n_c=$(ls "$RUN/af3_s4_in/"*.json 2>/dev/null | wc -l || true)
  log "Stage 2/6: AF3 s4 + mono + arm2 ($n_c constructs x 3 oracles, AF3_W=$AF3_W, TS='$TS')"
  if [ "$n_c" -gt 0 ]; then
    check_gpu
    bash "$H/scripts/design/run_af3_parallel.sh" "$RUN/af3_s4_in" "$RUN/af3_s4_out" "$AF3_W"
    check_gpu
    bash "$H/scripts/design/run_af3_parallel.sh" "$RUN/af3_mono_in" "$RUN/af3_mono_out" "$AF3_W"
    check_gpu
    bash "$H/scripts/design/run_af3_parallel.sh" "$RUN/af3_arm2_in" "$RUN/af3_arm2_out" "$AF3_W"
  fi
  rec_time "stage2_af3_oracles" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_af3"
fi

# ---------------- Stage 3: tmol FastRelax + Full-Chain Intact Clash + Gate Decision ----------------
if [ ! -f "$RUN/.done_score" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage 3/6: tmol FastRelax + core slicing + 4-model intact clash + composite winner selection"
  check_gpu
  OMP_NUM_THREADS=2 $TS "$PYR" "$H/scripts/design/n624_histag_af3.py" score \
    --run "$RUN" --workers "$RELAX_W"
  rec_time "stage3_score_tmol" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_score"
fi

# ---------------- Stage 4: Rescue Branch (ONLY if N_pass==0 and C_pass==0) ----------------
if [ ! -f "$RUN/.done_rescue" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  if [ -s "$RUN/failed_for_rescue.txt" ]; then
    log "Stage 4/6: double-fail picks detected ($(tr '\n' ',' < "$RUN/failed_for_rescue.txt")) -> running short GS + (GGGGS)3 + SolubleMPNN junction rescue"
    check_gpu
    OMP_NUM_THREADS=2 $TS "$PYM" "$H/scripts/design/n624_histag_af3.py" rescue_prep --run "$RUN"
    n_r=$(ls "$RUN/rescue_af3_s4_in/"*.json 2>/dev/null | wc -l || true)
    if [ "$n_r" -gt 0 ]; then
      check_gpu
      bash "$H/scripts/design/run_af3_parallel.sh" "$RUN/rescue_af3_s4_in" "$RUN/rescue_af3_s4_out" "$AF3_W"
      check_gpu
      bash "$H/scripts/design/run_af3_parallel.sh" "$RUN/rescue_af3_mono_in" "$RUN/rescue_af3_mono_out" "$AF3_W"
      check_gpu
      bash "$H/scripts/design/run_af3_parallel.sh" "$RUN/rescue_af3_arm2_in" "$RUN/rescue_af3_arm2_out" "$AF3_W"
      check_gpu
      OMP_NUM_THREADS=2 $TS "$PYR" "$H/scripts/design/n624_histag_af3.py" rescue_score \
        --run "$RUN" --workers "$RELAX_W"
    fi
  else
    log "Stage 4/6: 0 double-fail picks (every pick has N_pass=1 or C_pass=1); skipping rescue branch"
  fi
  rec_time "stage4_rescue" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_rescue"
fi

# ---------------- Stage 5: Matched `-ctl` Winning-Tag Monomer Verification ----------------
if [ ! -f "$RUN/.done_ctl_mono" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage 5/6: matched -ctl monomer AF3 fold verification with winning His6 tag"
  CUDA_VISIBLE_DEVICES="" $TS "$PYM" "$H/scripts/design/n624_histag_af3.py" ctl_prep \
    --run "$RUN" "${SEED_ARG[@]}"
  n_ctl=$(ls "$RUN/ctl_af3_mono_in/"*.json 2>/dev/null | wc -l || true)
  if [ "$n_ctl" -gt 0 ]; then
    check_gpu
    bash "$H/scripts/design/run_af3_parallel.sh" "$RUN/ctl_af3_mono_in" "$RUN/ctl_af3_mono_out" "$AF3_W"
    CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_histag_af3.py" ctl_score --run "$RUN"
  fi
  rec_time "stage5_ctl_mono" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_ctl_mono"
fi

# ---------------- Stage 6a: Normalize Winners + ReGlyco v2 on Winning Tagged PDBs ----------------
if [ ! -f "$RUN/.done_reglyco" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage 6a/6: stage normalized winner_relaxed PDBs (1..L_tagged) + ReGlyco v2 (--headline main)"
  CUDA_VISIBLE_DEVICES="" $TS "$PYM" "$H/scripts/design/n624_histag_af3.py" prep_winners --run "$RUN"
  mkdir -p "$RUN/reglyco/work"
  COMPLEX_ARGS=()
  while IFS= read -r nm; do
    [ -n "$nm" ] || continue
    COMPLEX_ARGS+=(--complex "${nm}=$RUN/winner_relaxed/${nm}.pdb")
  done < <("$PYT" -c 'import csv, sys; [print(r["name"]) for r in csv.DictReader(open(sys.argv[1]), delimiter="\t")]' "$RUN/winner_manifest.tsv")
  CUDA_VISIBLE_DEVICES="" $TS "$PYT" "$H/scripts/design/reglyco_score.py" \
    "${COMPLEX_ARGS[@]}" \
    --glycans "$GLYCANS_TSV" \
    --site A:624 \
    --auto-uniprot-624 \
    --frames 200 \
    --seeds 1 \
    --cache "$REGLYCO_CACHE" \
    --workdir "$RUN/reglyco/work" \
    --out "$RUN/reglyco/scores.tsv" \
    --jobs 6 \
    --threads 4 \
    --log "<DATA_ROOT>/logs/reglyco_histag_${MODE}.log"
  CUDA_VISIBLE_DEVICES="" $TS "$PYT" "$H/scripts/design/reglyco_table.py" \
    --scores "$RUN/reglyco/scores.tsv" \
    --headline main \
    --out "$RUN/reglyco/glycan_block_table.tsv"
  CUDA_VISIBLE_DEVICES="" $TS "$PYT" -c '
import csv, sys
with open(sys.argv[1], newline="") as fin, open(sys.argv[2], "w", newline="") as fout:
    r = csv.DictReader(fin, delimiter="\t")
    w = csv.DictWriter(fout, fieldnames=["name", "glycan_block_score_v2"], delimiter="\t", lineterminator="\n")
    w.writeheader()
    for row in r:
        w.writerow({"name": row["name"], "glycan_block_score_v2": row["glycan_block_score_v2"]})
' "$RUN/reglyco/glycan_block_table.tsv" "$RUN/tagged_glycan_block_score_v2.tsv"
  rec_time "stage6a_reglyco" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_reglyco"
fi

# ---------------- Stage 6b: PyMOL Tagged PSE Sessions (design + control + whole_enzyme) ----------------
if [ ! -f "$RUN/.done_pse" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage 6b/6: render His6-tagged design_pse + control_pse + whole_enzyme_pse (tv_orange tag + HIS sticks)"
  rm -rf "$RUN/design_pse" "$RUN/control_pse" "$RUN/whole_enzyme_pse"
  OMP_NUM_THREADS=2 QT_QPA_PLATFORM=offscreen CUDA_VISIBLE_DEVICES="" $TS \
    "$PYP" "$H/scripts/pymol/render_histag_pse.py" --run "$RUN" --enzyme "$FULL_CIF"
  rec_time "stage6b_pse" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_pse"
fi

# ---------------- Stage 6c: Export Handover TSVs & Pack Sync Tarball ----------------
if [ ! -f "$RUN/.done_export" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage 6c/6: export tagged handover TSVs + pack <DATA_ROOT>/tmp/histag_${MODE}_sync.tgz"
  CUDA_VISIBLE_DEVICES="" $TS "$PYM" "$H/scripts/design/n624_histag_af3.py" export_handover --run "$RUN"
  tar -czf "<DATA_ROOT>/tmp/histag_${MODE}_sync.tgz" -C "$RUN" \
    tagged_b02_picks.tsv \
    tagged_b02_controls.tsv \
    tagged_b02_master_cols.tsv \
    tagged_glycan_block_score_v2.tsv \
    histag_decision_report.tsv \
    histag_summary.tsv \
    constructs_scored.tsv \
    design_pse \
    control_pse \
    whole_enzyme_pse
  rec_time "stage6c_export" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_export"
fi

date -u +%FT%TZ > "$RUN/.done_all"
log "ALL STAGES COMPLETE -> <DATA_ROOT>/tmp/histag_${MODE}_sync.tgz"
