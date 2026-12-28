#!/bin/bash
# Platinum-Gated Stage-5 Hydrophilic Helix Rescue for BB01-A (x6) & BB24-B (x3) = 9 constructs (27 AF3 jobs).
# Resumable at every stage via .done_helix_*; polite side-by-side GPU sharing (ALLOW_FOREIGN_MAX_MIB=2000, AF3_W=2).
set -euo pipefail
export TZ=UTC CUDA_VISIBLE_DEVICES=0 TMPDIR=<DATA_ROOT>/tmp
export HF_HOME=<DATA_ROOT>/hf_cache HF_ENDPOINT=https://hf-mirror.com

RUN=${RUN:-<DATA_ROOT>/pd/runs/2026-11-24_N624_histag_full}
AF3_W=${AF3_W:-2}
RELAX_W=${RELAX_W:-4}
TS=${TS:-taskset -c 16-47,112-143}
export TS
ALLOW_FOREIGN_MAX_MIB=${ALLOW_FOREIGN_MAX_MIB:-2000}

H=<DATA_ROOT>/protein-design
M=<DATA_ROOT>/miniforge3/envs
PYM=$M/mpnn/bin/python
PYR=$M/rfd4/bin/python
PYT=$M/torch/bin/python
PYP=$M/pymol/bin/python
FULL_CIF=<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_model.cif
GLYCANS_TSV=<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/glycans.tsv
REGLYCO_CACHE=<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/cache

mkdir -p "$RUN" <DATA_ROOT>/logs <DATA_ROOT>/tmp
TIMINGS="$RUN/timings.tsv"
if [ ! -f "$TIMINGS" ]; then
  printf "stage\tstart_utc\tend_utc\twall_sec\n" > "$TIMINGS"
fi

log() { echo "[$(date -u +%FT%TZ)] [helix_rescue] $*"; }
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
    if [ "$u" != "$me" ]; then
      [[ "$mib" =~ ^[0-9]+$ ]] || mib=0
      for_mib=$((for_mib + mib))
      for_pids="${for_pids:+$for_pids,}$p($u:${mib}M)"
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

# ---------------- Stage H1: 3D Ideal Poly-Ala Stubs + SolubleMPNN (n=32) + 27 AF3 JSONs ----------------
if [ ! -f "$RUN/.done_helix_prep" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage H1/4: helix_prep (6 3D poly-Ala stubs + SolMPNN n=32 + 3 SAH controls -> 27 AF3 JSONs)"
  check_gpu
  OMP_NUM_THREADS=2 $TS "$PYM" "$H/scripts/design/n624_histag_af3.py" helix_prep --run "$RUN"
  rec_time "stageH1_helix_prep" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_helix_prep"
fi

# ---------------- Stage H2: 27 AF3 Jobs (Sushi4, Monomer, arm2) ----------------
if [ ! -f "$RUN/.done_helix_af3" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  n_c=$(ls "$RUN/helix_af3_s4_in/"*.json 2>/dev/null | wc -l || true)
  log "Stage H2/4: AF3 s4 + mono + arm2 ($n_c constructs x 3 oracles = $((3 * n_c)) jobs, AF3_W=$AF3_W, TS='$TS')"
  if [ "$n_c" -gt 0 ]; then
    check_gpu
    bash "$H/scripts/design/run_af3_parallel.sh" "$RUN/helix_af3_s4_in" "$RUN/helix_af3_s4_out" "$AF3_W"
    check_gpu
    bash "$H/scripts/design/run_af3_parallel.sh" "$RUN/helix_af3_mono_in" "$RUN/helix_af3_mono_out" "$AF3_W"
    check_gpu
    bash "$H/scripts/design/run_af3_parallel.sh" "$RUN/helix_af3_arm2_in" "$RUN/helix_af3_arm2_out" "$AF3_W"
  fi
  rec_time "stageH2_helix_af3" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_helix_af3"
fi

# ---------------- Stage H3: 9 tmol FastRelax + Strict Platinum Gate Scoring ----------------
if [ ! -f "$RUN/.done_helix_score" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  log "Stage H3/4: helix_score (9 tmol FastRelax + strict Platinum gates + conditional promotion)"
  check_gpu
  OMP_NUM_THREADS=2 $TS "$PYR" "$H/scripts/design/n624_histag_af3.py" helix_score \
    --run "$RUN" --workers "$RELAX_W"
  rec_time "stageH3_helix_score" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_helix_score"
fi

# ---------------- Stage H4: Conditional Downstream Promotion (-ctl, ReGlyco, PSE, Export) + Tarball ----------------
if [ ! -f "$RUN/.done_helix_promote" ]; then
  s_iso=$(date -u +%FT%TZ); t0=$(date +%s)
  if [ -s "$RUN/helix_promoted_picks.txt" ]; then
    promoted=$(tr '\n' ',' < "$RUN/helix_promoted_picks.txt")
    log "Stage H4/4: PROMOTED picks ($promoted) -> updating -ctl mono AF3, ReGlyco, PyMOL PSE, export_handover"
    CUDA_VISIBLE_DEVICES="" $TS "$PYM" "$H/scripts/design/n624_histag_af3.py" ctl_prep --run "$RUN"
    check_gpu
    bash "$H/scripts/design/run_af3_parallel.sh" "$RUN/ctl_af3_mono_in" "$RUN/ctl_af3_mono_out" "$AF3_W"
    CUDA_VISIBLE_DEVICES="" $TS "$PYR" "$H/scripts/design/n624_histag_af3.py" ctl_score --run "$RUN"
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
      --log "<DATA_ROOT>/logs/reglyco_histag_helix.log"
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

    rm -rf "$RUN/design_pse" "$RUN/control_pse" "$RUN/whole_enzyme_pse"
    OMP_NUM_THREADS=2 QT_QPA_PLATFORM=offscreen CUDA_VISIBLE_DEVICES="" $TS \
      "$PYP" "$H/scripts/pymol/render_histag_pse.py" --run "$RUN" --enzyme "$FULL_CIF"
    CUDA_VISIBLE_DEVICES="" $TS "$PYM" "$H/scripts/design/n624_histag_af3.py" export_handover --run "$RUN"
  else
    log "Stage H4/4: 0 picks promoted (strict DROP for BB01-A & BB24-B) -> repacking sync tarball with hydrophilic_helix_scored.tsv"
  fi

  tar -czf "<DATA_ROOT>/tmp/histag_full_sync.tgz" -C "$RUN" \
    tagged_b02_picks.tsv \
    tagged_b02_controls.tsv \
    tagged_b02_master_cols.tsv \
    tagged_glycan_block_score_v2.tsv \
    histag_decision_report.tsv \
    histag_summary.tsv \
    constructs_scored.tsv \
    hydrophilic_helix_scored.tsv \
    design_pse \
    control_pse \
    whole_enzyme_pse
  rec_time "stageH4_promote_pack" "$s_iso" "$t0"
  date -u +%FT%TZ > "$RUN/.done_helix_promote"
fi

log "HYDROPHILIC HELIX RESCUE COMPLETE -> <DATA_ROOT>/tmp/histag_full_sync.tgz"
