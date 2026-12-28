#!/usr/bin/env bash
# Stage-2C af3_hall Multi-Lead Overnight Batch Runner + Unbiased Oracle 1-5 Validation.
# Resumable (.done_prep, per-seed .done_<seed>, .done_combine, .done_o12, .done_tmol, .done_o45, .done_reglyco, .done_report).
# Polite single-GPU coexistence guard (ALLOW_FOREIGN_MAX_MIB=2000), TZ=UTC, <DATA_ROOT>/tmp only.
#
# Usage:
#   SEEDS_TSV=/path/to/seeds.tsv MODE=sushi4_ctld bash scripts/hallucination/run_stage2c_overnight.sh
#   SEEDS_TSV=/path/to/seeds.tsv MODE=arm2_direct bash scripts/hallucination/run_stage2c_overnight.sh
#   DRY_RUN=1 SEEDS_TSV=/path/to/seeds.tsv bash scripts/hallucination/run_stage2c_overnight.sh

set -euo pipefail
export TZ=UTC
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TMPDIR="<DATA_ROOT>/tmp"
export HF_HOME="<DATA_ROOT>/hf_cache"
export HF_ENDPOINT="https://hf-mirror.com"
export ALLOW_BIOTITE_CCD=True
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="<DATA_ROOT>/protein-design"
AF3_ENV="${AF3_ENV:-/opt/soft/anaconda3/envs/af3}"
export PATH="${AF3_ENV}/bin:${PATH}"
PY_AF3="${AF3_ENV}/bin/python"
M_ENV="<DATA_ROOT>/miniforge3/envs"
PYR="${M_ENV}/rfd4/bin/python"
PYT="${M_ENV}/torch/bin/python"

MODE="${MODE:-sushi4_ctld}"   # sushi4_ctld | arm2_direct
DRY_RUN="${DRY_RUN:-0}"
RUN_CHAI1_FINALIST="${RUN_CHAI1_FINALIST:-0}"
CHAI1_MAX_FINALISTS="${CHAI1_MAX_FINALISTS:-6}"
PY_CHAI="${M_ENV}/chai1/bin/python"
SEED="${SEED:-0}"
TOP_PER_SEED="${TOP_PER_SEED:-1}"
AF3_W="${AF3_W:-2}"
ALLOW_FOREIGN_MAX_MIB="${ALLOW_FOREIGN_MAX_MIB:-2000}"
DATE_UTC="${DATE_UTC:-$(date -u +%F)}"
RUN="${RUN:-<DATA_ROOT>/pd/runs/${DATE_UTC}_stage2c_af3hall_${MODE}}"
BENCH_RUN="${BENCH_RUN:-<DATA_ROOT>/pd/runs/2026-11-24_N624_glyco_bench}"
SEEDS_TSV="${SEEDS_TSV:-${RUN}/seeds.tsv}"
S4_FASTA="${S4_FASTA:-${BENCH_RUN}/targets/sushi4_574_636.fasta}"
MSA_JSON="${MSA_JSON:-<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3_msa_cache/msa_full/msa_full_data.json}"
GLYCANS_TSV="${GLYCANS_TSV:-<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/glycans.tsv}"
REGLYCO_CACHE="${REGLYCO_CACHE:-<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/cache}"

TS="${TS:-taskset -c 0-47,96-143}"
GPU_LOCK="<DATA_ROOT>/tmp/gpu.lock"
JAX_CACHE_DIR="<DATA_ROOT>/tmp/jax_cache_af3"
STATE_DIR="<DATA_ROOT>/tmp/pd_watch"

mkdir -p "$RUN" <DATA_ROOT>/logs <DATA_ROOT>/tmp "$JAX_CACHE_DIR" "$STATE_DIR"

TIMINGS="$RUN/timings.tsv"
if [[ ! -f "$TIMINGS" ]]; then
  printf "stage\tstart_utc\tend_utc\twall_sec\n" > "$TIMINGS"
fi

log() {
  printf "[%s] [stage2c:%s] %s\n" "$(date -u +%FT%TZ)" "$MODE" "$*"
}

check_gpu() {
  local foreign
  foreign=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | \
    awk -v me="$(id -u)" '{gsub(/ /,""); split($0,a,","); pid=a[1]; mem=a[2];
      cmd="stat -c %u /proc/"pid" 2>/dev/null"; cmd | getline uid; close(cmd);
      if (uid != "" && uid != me) s += mem} END {print s+0}')
  if [[ "$foreign" -gt "$ALLOW_FOREIGN_MAX_MIB" ]]; then
    log "GPU busy by foreign user (${foreign} MiB > ${ALLOW_FOREIGN_MAX_MIB} MiB); aborting politely."
    exit 75
  fi
}

record_timing() {
  local stg="$1" t_start="$2" t0="$3"
  local t_end t1 wall
  t_end="$(date -u +%FT%TZ)"
  t1="$(date +%s)"
  wall=$((t1 - t0))
  printf "%s\t%s\t%s\t%d\n" "$stg" "$t_start" "$t_end" "$wall" >> "$TIMINGS"
}

# ---------------- Stage 0: Prep per-seed YAML configs & manifest.tsv ----------------
if [[ ! -f "$RUN/.done_prep" ]]; then
  [[ -s "$SEEDS_TSV" ]] || { log "ERROR: missing SEEDS_TSV=$SEEDS_TSV"; exit 2; }
  t_s="$(date -u +%FT%TZ)"; t0="$(date +%s)"
  log "Stage 0: Preparing per-seed configs (mode=$MODE) from $SEEDS_TSV"
  CUDA_VISIBLE_DEVICES="" $TS "$PY_AF3" "${HERE}/af3_hall/prep_stage2c_batch.py" prep \
    --seeds-tsv "$SEEDS_TSV" --out-dir "$RUN" --mode "$MODE" --seed "$SEED" \
    --msa-json "$MSA_JSON" --tmp-root "<DATA_ROOT>/tmp" --jax-cache-dir "$JAX_CACHE_DIR"
  record_timing "prep" "$t_s" "$t0"
  date -u +%FT%TZ > "$RUN/.done_prep"
fi

if [[ "$DRY_RUN" == "1" ]]; then
  log "DRY_RUN=1 complete (configs prepared in $RUN/configs). Stopping before GPU execution."
  exit 0
fi

# ---------------- Stage 1: Sequential persistent hot-JAX af3_hall per seed ----------------
mkdir -p "$RUN/seed_markers"
while IFS=$'\t' read -r did _mode cfg_path seed_rdir _rest; do
  [[ "$did" == "design_id" ]] && continue
  marker="$RUN/seed_markers/.done_${did}"
  if [[ -f "$marker" ]]; then
    log "SKIP seed=$did ($marker exists)"
    continue
  fi
  check_gpu
  t_s="$(date -u +%FT%TZ)"; t0="$(date +%s)"
  log "START seed=$did (mode=$MODE, cfg=$cfg_path)"
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "${HERE}/run_af3_glyco_evolve.py" --config "$cfg_path" --out-dir "$seed_rdir" --tmp-root "<DATA_ROOT>/tmp" )
  record_timing "evolve_${did}" "$t_s" "$t0"
  date -u +%FT%TZ > "$marker"
done < "$RUN/manifest.tsv"

# ---------------- Stage 2: Combine af3_hall graduates (0 Cys / 0 Pro / 0 sequon) ----------------
GRADS_TSV="$RUN/af3_hall_graduates.tsv"
if [[ ! -f "$RUN/.done_combine" ]]; then
  t_s="$(date -u +%FT%TZ)"; t0="$(date +%s)"
  CUDA_VISIBLE_DEVICES="" $TS "$PY_AF3" "${HERE}/af3_hall/prep_stage2c_batch.py" combine \
    --manifest-tsv "$RUN/manifest.tsv" --out-tsv "$GRADS_TSV" --top-per-seed "$TOP_PER_SEED"
  record_timing "combine" "$t_s" "$t0"
  date -u +%FT%TZ > "$RUN/.done_combine"
fi

VAL_DIR="$RUN/validation"
mkdir -p "$VAL_DIR"
if [[ ! -s "$GRADS_TSV" ]] || [[ "$(wc -l < "$GRADS_TSV")" -le 1 ]]; then
  log "No graduates in $GRADS_TSV; stopping cleanly."
  exit 0
fi

# ---------------- Stage 3: Unbiased Oracle 1/2 (Sushi4 A3G0F & Bare AF3) ----------------
if [[ ! -f "$RUN/.done_o12" ]]; then
  t_s="$(date -u +%FT%TZ)"; t0="$(date +%s)"
  log "Stage 3: Unbiased Oracle 1/2 (Sushi4 A3G0F + Bare AF3)"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "${REPO_DIR}/scripts/design/n624_glyco_bench.py" prep_af3_refold \
    --designs-tsv "$GRADS_TSV" --target-fasta "$S4_FASTA" --n-pos 51 --glycoform A3G0F \
    --msa-json "$MSA_JSON" --campaign-id N624-G01 --cycle stage2c_af3hall --out-dir "$VAL_DIR/af3_o1_in"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "${REPO_DIR}/scripts/design/n624_glyco_bench.py" prep_bare_neg \
    --designs-tsv "$GRADS_TSV" --target-fasta "$S4_FASTA" --n-pos 51 --glycoform A3G0F \
    --msa-json "$MSA_JSON" --campaign-id N624-G01 --cycle stage2c_af3hall --out-dir "$VAL_DIR/af3_o2_bare_in"
  check_gpu
  bash "${REPO_DIR}/scripts/design/run_af3_parallel.sh" "$VAL_DIR/af3_o1_in" "$VAL_DIR/af3_o1_out" "$AF3_W"
  check_gpu
  bash "${REPO_DIR}/scripts/design/run_af3_parallel.sh" "$VAL_DIR/af3_o2_bare_in" "$VAL_DIR/af3_o2_bare_out" "$AF3_W"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "${REPO_DIR}/scripts/design/n624_glyco_bench.py" score_af3_dir \
    --designs-tsv "$GRADS_TSV" --af3-dir "$VAL_DIR/af3_o1_out" --n-pos 51 --glycoform A3G0F \
    --cycle stage2c_af3hall --out-tsv "$VAL_DIR/o1_scored.tsv"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "${REPO_DIR}/scripts/design/n624_glyco_bench.py" score_af3_dir \
    --designs-tsv "$GRADS_TSV" --af3-dir "$VAL_DIR/af3_o2_bare_out" --n-pos 51 --glycoform A3G0F --bare \
    --cycle stage2c_af3hall --out-tsv "$VAL_DIR/o2_bare_scored.tsv"
  record_timing "oracle12" "$t_s" "$t0"
  date -u +%FT%TZ > "$RUN/.done_o12"
fi

# ---------------- Stage 4: tmol 0.2.0 Relax + Python SC ----------------
if [[ ! -f "$RUN/.done_tmol" ]]; then
  check_gpu
  t_s="$(date -u +%FT%TZ)"; t0="$(date +%s)"
  log "Stage 4: tmol 0.2.0 relax + Python SC -> $VAL_DIR/tmol_scored.tsv"
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PYR" "${REPO_DIR}/scripts/design/n624_glyco_mc2.py" mc2_tmol_relax_score \
      --designs-tsv "$GRADS_TSV" --o1-dir "$VAL_DIR/af3_o1_out" --o2-dir "$VAL_DIR/af3_o2_bare_out" \
      --rel-dir "$VAL_DIR/tmol_relaxed" --out-tsv "$VAL_DIR/tmol_scored.tsv" )
  record_timing "tmol_sc" "$t_s" "$t0"
  date -u +%FT%TZ > "$RUN/.done_tmol"
fi

# ---------------- Stage 5: Oracle 4 Breadth + Oracle 5 (arm2, N523/N767, mono, His6) + ReGlyco + Master Report ----------------
if [[ ! -f "$RUN/.done_o45" ]]; then
  t_s="$(date -u +%FT%TZ)"; t0="$(date +%s)"
  log "Stage 5a: Prep & Run Oracle 4 + Oracle 5"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "${REPO_DIR}/scripts/design/n624_glyco_mc2.py" mc2_prep_o345 \
    --run "$BENCH_RUN" --designs-tsv "$GRADS_TSV" --out-dir "$VAL_DIR" --o1-dir "$VAL_DIR/af3_o1_out"
  check_gpu
  bash "${REPO_DIR}/scripts/design/run_af3_parallel.sh" "$VAL_DIR/af3_o4_breadth_in" "$VAL_DIR/af3_o4_breadth_out" "$AF3_W"
  bash "${REPO_DIR}/scripts/design/run_af3_parallel.sh" "$VAL_DIR/oracle5/af3_mono_in" "$VAL_DIR/oracle5/af3_mono_out" "$AF3_W"
  bash "${REPO_DIR}/scripts/design/run_af3_parallel.sh" "$VAL_DIR/oracle5/af3_arm2_in" "$VAL_DIR/oracle5/af3_arm2_out" "$AF3_W"
  bash "${REPO_DIR}/scripts/design/run_af3_parallel.sh" "$VAL_DIR/oracle5/af3_decoy_in" "$VAL_DIR/oracle5/af3_decoy_out" "$AF3_W"
  bash "${REPO_DIR}/scripts/design/run_af3_parallel.sh" "$VAL_DIR/oracle5/af3_histag_in" "$VAL_DIR/oracle5/af3_histag_out" "$AF3_W"
  record_timing "oracle45" "$t_s" "$t0"
  date -u +%FT%TZ > "$RUN/.done_o45"
fi

if [[ ! -f "$RUN/.done_reglyco" ]]; then
  t_s="$(date -u +%FT%TZ)"; t0="$(date +%s)"
  log "Stage 5b: ReGlyco outer-arm clash check"
  mkdir -p "$VAL_DIR/reglyco_out/work"
  CARGS=()
  for p in "$VAL_DIR/reglyco_pdbs/"*.pdb; do
    [[ -f "$p" ]] || continue
    CARGS+=(--complex "$(basename "$p" .pdb)=$p")
  done
  if [[ "${#CARGS[@]}" -gt 0 ]]; then
    CUDA_VISIBLE_DEVICES="" $TS "$PYT" "${REPO_DIR}/scripts/design/reglyco_score.py" \
      "${CARGS[@]}" --glycans "$GLYCANS_TSV" --site A:624 \
      --frames 100 --seeds 1 --cache "$REGLYCO_CACHE" \
      --workdir "$VAL_DIR/reglyco_out/work" --out "$VAL_DIR/reglyco_out/scores.tsv" --jobs 6
  fi
  record_timing "reglyco" "$t_s" "$t0"
  date -u +%FT%TZ > "$RUN/.done_reglyco"
fi

if [[ "$RUN_CHAI1_FINALIST" == "1" ]] && [[ ! -f "$RUN/.done_chai1_finalist" ]]; then
  if [[ -d "$VAL_DIR/chai1_in" ]]; then
    check_gpu
    t_s="$(date -u +%FT%TZ)"; t0="$(date +%s)"
    log "Stage 5b+: Chai-1 (Apache-2.0) finalist cross-oracle check (<= ${CHAI1_MAX_FINALISTS} finalists)"
    ( export CHAI_DOWNLOADS_DIR=<DATA_ROOT>/pd/weights/chai1
      exec 9>"$GPU_LOCK" && flock -s 9 && \
      $TS "$PY_CHAI" - "$VAL_DIR/chai1_in" "$VAL_DIR/chai1_out" "$CHAI1_MAX_FINALISTS" << 'CHAI_EOF'
import pathlib, sys
from chai_lab.chai1 import run_inference
in_dir, out_dir, max_fin = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), int(sys.argv[3])
out_dir.mkdir(parents=True, exist_ok=True)
fastas = sorted(in_dir.glob("*_glyco.fasta"))[:max_fin]
pairs = []
for gf in fastas:
    stem = gf.stem[:-6]
    pairs.append(gf)
    bf = in_dir / f"{stem}_bare.fasta"
    if bf.exists():
        pairs.append(bf)
for fa in pairs:
    od = out_dir / fa.stem
    if (od / "scores.model_idx_0.npz").exists():
        continue
    od.mkdir(parents=True, exist_ok=True)
    rst = in_dir / f"{fa.stem}_restraints.csv"
    run_inference(
        fasta_file=fa,
        output_dir=od,
        constraint_path=rst if rst.exists() else None,
        num_trunk_recycles=3,
        num_diffn_timesteps=200,
        num_diffn_samples=1,
        seed=0,
        device="cuda:0",
    )
CHAI_EOF
    )
    record_timing "chai1_finalist" "$t_s" "$t0"
  fi
  date -u +%FT%TZ > "$RUN/.done_chai1_finalist"
fi

MASTER_TSV="$RUN/stage2c_af3hall_master.tsv"
if [[ ! -f "$RUN/.done_report" ]]; then
  t_s="$(date -u +%FT%TZ)"; t0="$(date +%s)"
  log "Stage 5c: Aggregating Stage-2C Master Report -> $MASTER_TSV"
  CUDA_VISIBLE_DEVICES="" $TS "$PYR" "${REPO_DIR}/scripts/design/n624_glyco_mc2.py" mc2_report \
    --work-dir "$VAL_DIR" --o1-tsv "$VAL_DIR/o1_scored.tsv" --o2-tsv "$VAL_DIR/o2_bare_scored.tsv" \
    --relax-tsv "$VAL_DIR/tmol_scored.tsv" --designs-tsv "$GRADS_TSV" \
    --o1-dir "$VAL_DIR/af3_o1_out" --track stage2c_af3hall --out-tsv "$MASTER_TSV"
  record_timing "report" "$t_s" "$t0"
  date -u +%FT%TZ > "$RUN/.done_report"
fi

date -u +%FT%TZ > "$RUN/.done_all"
log "STAGE-2C OVERNIGHT PIPELINE COMPLETE -> $MASTER_TSV"
