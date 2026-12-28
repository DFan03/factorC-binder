#!/usr/bin/env bash
# Wave 10 Phase 1 Dry Run Runner (`~2.5-4.0 GPU-h` cap) with GPU/CPU Decoupled Parallelism.
# Resumable (.done_<stage>), pd_watch instrumentation, polite shared-GPU guard (ALLOW_COEXIST_MD=1),
# NUMA taskset -c 0-47,96-143, thread caps (OMP_NUM_THREADS=8, MKL_NUM_THREADS=8), flock -s, TZ=UTC.
set -euo pipefail
export TZ=UTC
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TMPDIR="<DATA_ROOT>/tmp"
export HF_HOME="<DATA_ROOT>/hf_cache"
export HF_ENDPOINT="https://hf-mirror.com"
export WANDB_MODE="disabled"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS=8
export ALLOW_BIOTITE_CCD=True
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONDONTWRITEBYTECODE=1

RUN="${RUN:-<DATA_ROOT>/pd/runs/2026-11-26_n624_wave10_dryrun}"
SEED="${SEED:-0}"
TS="${TS:-taskset -c 0-47,96-143}"
export TS

ALLOW_COEXIST_MD="${ALLOW_COEXIST_MD:-1}"
ALLOW_FOREIGN_MAX_MIB="${ALLOW_FOREIGN_MAX_MIB:-2500}"
ALLOW_FOREIGN_MAX_UTIL="${ALLOW_FOREIGN_MAX_UTIL:-15}"
ALLOW_FOREIGN_MAX_POWER_W="${ALLOW_FOREIGN_MAX_POWER_W:-100}"

H="<DATA_ROOT>/protein-design"
W10_PY="${H}/scripts/design/n624_wave10_dryrun.py"
M="<DATA_ROOT>/miniforge3/envs"
PY_RFD4="${M}/rfd4/bin/python"
RFD4_GEN="${M}/rfd4/bin/rfd4-generate"
RFD4_DIR="<DATA_ROOT>/pd/tools/rfd4_proteina"
RFD4_DATA="<DATA_ROOT>/pd/weights/rfd4_proteina/data_path"

PY_CPX="${M}/complexa/bin/python"
CPX_DIR="<DATA_ROOT>/pd/tools/Proteina-Complexa"
CPX_CKPT="<DATA_ROOT>/pd/weights/proteina_complexa"
CPX_AE="<DATA_ROOT>/pd/weights/proteina_complexa/complexa_ligand_ae.ckpt"

PY_MPNN="${M}/mpnn/bin/python"
PY_AF3="/opt/soft/anaconda3/envs/af3/bin/python"
PY_STAB="${M}/stabddg/bin/python"
STAB_DIR="<DATA_ROOT>/pd/tools/StaB-ddG"
PY_TM="${M}/thermompnn/bin/python"
TM_DIR="<DATA_ROOT>/pd/tools/ThermoMPNN-D"

ARM2_CIF="<DATA_ROOT>/pd/runs/2026-11-24_N624_glyco_bench/targets/af3_out/arm2_a3g3f/arm2_a3g3f_model.cif"
FULL_BARE_CIF="<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_model.cif"
MSA_JSON="<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3_msa_cache/msa_full/msa_full_data.json"
REGLYCO_BIN="<DATA_ROOT>/pd/tools/reglyco/bin/reglyco"
REGLYCO_GLYCANS="<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/glycans.tsv"
REGLYCO_CACHE="<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/cache"

JAX_CACHE_DIR="<DATA_ROOT>/tmp/jax_cache_af3"
STATE_DIR="<DATA_ROOT>/tmp/pd_watch"
GPU_LOCK="<DATA_ROOT>/tmp/gpu.lock"

mkdir -p "$RUN" "$RUN/m1" "$RUN/m2" "$RUN/logs" "$STATE_DIR" "$JAX_CACHE_DIR" <DATA_ROOT>/logs <DATA_ROOT>/tmp
TIMINGS="$RUN/timings.tsv"
if [ ! -f "$TIMINGS" ]; then
  printf "stage\tstart_utc\tend_utc\twall_sec\n" > "$TIMINGS"
fi

log() { echo "[$(date -u +%FT%TZ)] [wave10_dryrun] $*"; }
write_watch_state() {
  local stg="$1" msg="$2"
  local tmp="${STATE_DIR}/n624_wave10_dryrun.status.$$"
  printf "%s\t%s\t%s\n" "$(date -u +%FT%TZ)" "$stg" "$msg" > "$tmp"
  mv -f "$tmp" "${STATE_DIR}/n624_wave10_dryrun.status"
}
record_timing() {
  local stg="$1" t0_utc="$2" t0_ep="$3"
  local t1_utc t1_ep dt
  t1_utc=$(date -u +%FT%TZ)
  t1_ep=$(date -u +%s)
  dt=$((t1_ep - t0_ep))
  printf "%s\t%s\t%s\t%d\n" "$stg" "$t0_utc" "$t1_utc" "$dt" >> "$TIMINGS"
}

check_gpu() {
  local foreign_mib foreign_md gpu_util gpu_power_w
  read -r foreign_mib foreign_md < <(
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits 2>/dev/null | \
      awk -v me="$(id -u)" -F',' '{
        gsub(/^[ \t]+|[ \t]+$/, "", $1); gsub(/^[ \t]+|[ \t]+$/, "", $2); gsub(/^[ \t]+|[ \t]+$/, "", $3);
        pid=$1; pname=tolower($2); mem=$3+0;
        if (pid == "") next;
        cmd="stat -c %u /proc/"pid" 2>/dev/null"; cmd | getline uid; close(cmd);
        if (uid != "" && uid != me) {
          s += mem;
          if (pname ~ /(^|\/)(gmx|mdrun|pmemd|namd|openmm|lmp)/) md += 1;
        }
      } END {printf "%d %d\n", s+0, md+0}'
  )
  read -r gpu_util gpu_power_w < <(
    nvidia-smi --query-gpu=utilization.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null | \
      awk -F',' 'NR==1 {printf "%d %d\n", $1+0, int($2+0.5)}'
  )
  if [ "${foreign_mib:-0}" -gt "$ALLOW_FOREIGN_MAX_MIB" ]; then
    log "Shared GPU busy by foreign VRAM (${foreign_mib} MiB > ${ALLOW_FOREIGN_MAX_MIB} MiB); aborting politely."
    write_watch_state "paused_gpu_busy" "foreign=${foreign_mib}MiB"
    exit 75
  fi
  if [ "$ALLOW_COEXIST_MD" != "1" ]; then
    if [ "${foreign_md:-0}" -gt 0 ]; then
      log "Shared GPU busy by foreign active MD/gmx process; aborting politely."
      exit 75
    fi
    if [ "${gpu_util:-0}" -gt "$ALLOW_FOREIGN_MAX_UTIL" ] || [ "${gpu_power_w:-0}" -gt "$ALLOW_FOREIGN_MAX_POWER_W" ]; then
      log "Shared GPU busy (util=${gpu_util}%, power=${gpu_power_w}W); aborting politely."
      exit 75
    fi
  fi
}

# ==============================================================================
# CPU Prep (~15s): stage_m1_prep (RFD4 + Complexa load verify) + stage_m2_prep
# ==============================================================================
if [ ! -f "$RUN/.done_stage_m1_prep" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_m1_prep" "Extract Opt1A/1B + RFD4 CIFs + Complexa LigandFeatures check"
  log "CPU Prep: stage_m1_prep (RFD4 + Complexa bond-graph verification)"
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$W10_PY" --seed "$SEED" stage_m1_prep \
    --run "$RUN" --arm2-a3g3f-cif "$ARM2_CIF" --mode rfd4
  CUDA_VISIBLE_DEVICES="" $TS "$PY_CPX" "$W10_PY" --seed "$SEED" stage_m1_prep \
    --run "$RUN" --arm2-a3g3f-cif "$ARM2_CIF" --mode complexa
  date -u +%FT%TZ > "$RUN/.done_stage_m1_prep"
  record_timing "stage_m1_prep" "$t0_u" "$t0_e"
fi

if [ ! -f "$RUN/.done_stage_m2_prep" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_m2_prep" "Prepare M2 arm2 annotated CIF (SER614-GLU617 + PRO630-ARG633)"
  log "CPU Prep: stage_m2_prep"
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$W10_PY" --seed "$SEED" stage_m2_prep \
    --run "$RUN" --arm2-a3g3f-cif "$ARM2_CIF"
  date -u +%FT%TZ > "$RUN/.done_stage_m2_prep"
  record_timing "stage_m2_prep" "$t0_u" "$t0_e"
fi

# ==============================================================================
# GPU 1: stage_m1_gen (Arm 1A RFD4 13+13 + Arm 1B Complexa 12+12)
# ==============================================================================
if [ ! -f "$RUN/.done_stage_m1_gen" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_m1_gen" "GPU 1: RFD4 13+13 & Proteina-Complexa 12+12"
  log "GPU 1 START: stage_m1_gen"
  check_gpu

  # Arm 1A: RFD4 Opt 1A (13) & Opt 1B (13)
  for pair in "opt1a:1001" "opt1b:1002"; do
    IFS=':' read -r opt rseed <<< "$pair"
    out_d="$RUN/m1/gen_arm1a_${opt}"
    if [ ! -f "$out_d/.done_gen" ]; then
      mkdir -p "$out_d"
      log "  GPU 1 Arm 1A (RFD4) ${opt}: num_replicates=13 seed=${rseed}"
      ( cd "$RFD4_DIR" && export DATA_PATH="$RFD4_DATA" && exec 9>"$GPU_LOCK" && flock -s 9 && \
        $TS "$RFD4_GEN" \
          inputs="$RUN/m1/prep/${opt}_rfd4_spec.yaml" \
          num_replicates=13 batch_size=5 seed="$rseed" \
          run_name_="w10_m1_${opt}" \
          out_dir="$out_d" \
          recycle_strategy=thinking_medium \
          compile_lengths=null '~metrics' > "$RUN/logs/m1_rfd4_${opt}.log" 2>&1 )
      date -u +%FT%TZ > "$out_d/.done_gen"
    fi
  done

  # Arm 1B: Proteina-Complexa Opt 1A (12) & Opt 1B (12)
  for pair in "opt1a:1101" "opt1b:1102"; do
    IFS=':' read -r opt cseed <<< "$pair"
    out_d="$RUN/m1/gen_arm1b_${opt}"
    if [ ! -f "$out_d/.done_gen" ]; then
      mkdir -p "$out_d" "$RUN/logs/hydra_${opt}"
      log "  GPU 1 Arm 1B (Complexa) ${opt}: nsamples=12 nsteps=400 seed=${cseed}"
      ( cd "$CPX_DIR" && unset USE_V2_COMPLEXA_ARCH && \
        export DATA_PATH="$CPX_DIR/assets" RF3_CKPT_PATH=/dev/null RF3_EXEC_PATH=/dev/null && \
        exec 9>"$GPU_LOCK" && flock -s 9 && \
        $TS "$PY_CPX" -m proteinfoundation.generate \
          --config-path "$CPX_DIR/configs" \
          --config-name search_ligand_binder_local_pipeline \
          hydra.job.chdir=false \
          hydra.run.dir="$RUN/logs/hydra_${opt}" \
          ++root_path="$out_d" \
          ++run_name="w10_cpx_${opt}" \
          ++ckpt_path="$CPX_CKPT" \
          ++autoencoder_ckpt_path="$CPX_AE" \
          ++seed="$cseed" \
          ++gen_njobs=1 \
          ++generation.search.algorithm=single-pass \
          ++generation.reward_model=null \
          ++generation.args.nsteps=400 \
          ++generation.filter.delete_non_top_n_samples=false \
          ++generation.dataloader.batch_size=4 \
          ++generation.dataloader.dataset.nres.low=45 \
          ++generation.dataloader.dataset.nres.high=85 \
          ++generation.dataloader.dataset.nres.nsamples=12 \
          ++generation.dataloader.dataset.nrepeat_per_sample=1 \
          ++generation.dataloader.dataset.conditional_features.0.pdb_path="$RUN/m1/prep/${opt}_complexa.pdb" \
          ++generation.dataloader.dataset.conditional_features.0.ligand=UNK \
          ++generation.dataloader.dataset.conditional_features.0.ligand_only=true \
          ++generation.dataloader.dataset.conditional_features.0.SMILES=null \
          ++generation.dataloader.dataset.conditional_features.0.use_bonds_from_file=true \
          > "$RUN/logs/m1_cpx_${opt}.log" 2>&1 )
      date -u +%FT%TZ > "$out_d/.done_gen"
    fi
  done

  date -u +%FT%TZ > "$RUN/.done_stage_m1_gen"
  record_timing "stage_m1_gen" "$t0_u" "$t0_e"
fi

# ==============================================================================
# Decoupled Wave A: Spawn CPU Worker A (M1 collect + pre-graft) WHILE GPU 2 (M2 gen) runs!
# ==============================================================================
CPU_A_PID=""
if [ ! -f "$RUN/.done_stage_m1_collect" ]; then
  log "CPU Worker A START (background): stage_m1_collect_gen + M1 backbone pre-graft"
  (
    t0_au=$(date -u +%FT%TZ); t0_ae=$(date -u +%s)
    CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$W10_PY" --seed "$SEED" stage_m1_collect_gen --run "$RUN" \
      > "$RUN/logs/cpu_worker_a.log" 2>&1
    CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$W10_PY" --seed "$SEED" stage_m1_graft --run "$RUN" \
      --arm2-a3g3f-cif "$ARM2_CIF" \
      --input-tsv "$RUN/m1/m1_backbones.tsv" \
      --out-tsv "$RUN/m1/m1_pregraft.tsv" \
      --skip-shortlist >> "$RUN/logs/cpu_worker_a.log" 2>&1
    date -u +%FT%TZ > "$RUN/.done_stage_m1_collect"
    record_timing "stage_m1_collect_pregraft_cpu" "$t0_au" "$t0_ae"
  ) &
  CPU_A_PID=$!
fi

if [ ! -f "$RUN/.done_stage_m2_gen" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_m2_gen" "GPU 2: RFD4 30 arm2 backbones (concurrent w/ CPU Worker A)"
  log "GPU 2 START: stage_m2_gen (30 RFD4 arm2 backbones)"
  check_gpu
  mkdir -p "$RUN/m2/gen_rfd4"
  ( cd "$RFD4_DIR" && export DATA_PATH="$RFD4_DATA" && exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$RFD4_GEN" \
      inputs="$RUN/m2/prep/m2_arm2_rfd4_spec.yaml" \
      num_replicates=30 batch_size=5 seed=2001 \
      run_name_="w10_m2_arm2" \
      out_dir="$RUN/m2/gen_rfd4" \
      recycle_strategy=thinking_medium \
      compile_lengths=null '~metrics' > "$RUN/logs/m2_rfd4.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_m2_gen"
  record_timing "stage_m2_gen" "$t0_u" "$t0_e"
fi

# ==============================================================================
# Decoupled Wave B: Spawn CPU Worker B (M2 full_bare + ReGlyco + geodesic gates)
# IMMEDIATELY after GPU 2 finishes, while GPU 3 (M1 MPNN) + GPU 4 (M1 AF3) run!
# ==============================================================================
CPU_B_PID=""
if [ ! -f "$RUN/.done_stage_m2_gates" ]; then
  log "CPU Worker B START (background): stage_m2_gates (full_bare 0/0 + offline ReGlyco + geodesic)"
  (
    t0_bu=$(date -u +%FT%TZ); t0_be=$(date -u +%s)
    CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$W10_PY" --seed "$SEED" stage_m2_gates \
      --run "$RUN" --arm2-a3g3f-cif "$ARM2_CIF" --full-bare-cif "$FULL_BARE_CIF" \
      --reglyco-bin "$REGLYCO_BIN" --reglyco-glycans "$REGLYCO_GLYCANS" \
      --reglyco-cache "$REGLYCO_CACHE" > "$RUN/logs/cpu_worker_b_m2gates.log" 2>&1
    date -u +%FT%TZ > "$RUN/.done_stage_m2_gates"
    record_timing "stage_m2_gates_cpu" "$t0_bu" "$t0_be"
  ) &
  CPU_B_PID=$!
fi

# Wait ONLY for CPU Worker A before GPU 3 (M1 MPNN)
if [ -n "$CPU_A_PID" ]; then
  log "Waiting for CPU Worker A (pid=${CPU_A_PID}) before GPU 3..."
  wait "$CPU_A_PID"
fi

# ==============================================================================
# GPU 3: stage_m1_mpnn + post-MPNN packed stage_m1_graft
# ==============================================================================
if [ ! -f "$RUN/.done_stage_m1_mpnn" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_m1_mpnn" "GPU 3: LigandMPNN on M1 backbones (concurrent w/ CPU Worker B)"
  log "GPU 3 START: stage_m1_mpnn"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_MPNN" "$W10_PY" --seed "$SEED" stage_m1_mpnn --run "$RUN" > "$RUN/logs/m1_mpnn.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_m1_mpnn"
  record_timing "stage_m1_mpnn" "$t0_u" "$t0_e"
fi

if [ ! -f "$RUN/.done_stage_m1_graft" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_m1_graft" "CPU: M1 exit-vector RASA + arm2 A3G3F graft clash screen"
  log "CPU: stage_m1_graft (post-MPNN shortlist <= 24)"
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$W10_PY" --seed "$SEED" stage_m1_graft \
    --run "$RUN" --arm2-a3g3f-cif "$ARM2_CIF" > "$RUN/logs/m1_graft.log" 2>&1
  date -u +%FT%TZ > "$RUN/.done_stage_m1_graft"
  record_timing "stage_m1_graft" "$t0_u" "$t0_e"
fi

# ==============================================================================
# GPU 4: stage_m1_af3 (Hot-JAX AF3 multi-state counter-scoring on <= 24 M1)
# ==============================================================================
if [ ! -f "$RUN/.done_stage_m1_af3" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_m1_af3" "GPU 4: Hot-JAX AF3 M1 counter-scoring (concurrent w/ CPU Worker B)"
  log "GPU 4 START: stage_m1_af3"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$W10_PY" --seed "$SEED" stage_m1_af3 \
      --run "$RUN" --jax-cache-dir "$JAX_CACHE_DIR" > "$RUN/logs/m1_af3.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_m1_af3"
  date -u +%FT%TZ > "$RUN/.done_m1_complete"
  record_timing "stage_m1_af3" "$t0_u" "$t0_e"
fi

# Wait ONLY for CPU Worker B before GPU 5 (M2 downstream)
if [ -n "$CPU_B_PID" ]; then
  log "Waiting for CPU Worker B (pid=${CPU_B_PID}) before GPU 5..."
  wait "$CPU_B_PID"
fi

# ==============================================================================
# GPU 5: M2 Downstream (SolubleMPNN -> AF3 Sushi4/arm2/homodimer -> 5-Rung Ladder)
# ==============================================================================
if [ ! -f "$RUN/.done_stage_m2_solmpnn" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_m2_solmpnn" "GPU 5a: SolubleMPNN on top <= 10 M2 survivors"
  log "GPU 5a START: stage_m2_solmpnn"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_MPNN" "$W10_PY" --seed "$SEED" stage_m2_solmpnn --run "$RUN" > "$RUN/logs/m2_solmpnn.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_m2_solmpnn"
  record_timing "stage_m2_solmpnn" "$t0_u" "$t0_e"
fi

if [ ! -f "$RUN/.done_stage_m2_af3" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_m2_af3" "GPU 5b: Hot-JAX AF3 M2 refold (Sushi4, arm2, homodimer)"
  log "GPU 5b START: stage_m2_af3"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$W10_PY" --seed "$SEED" stage_m2_af3 \
      --run "$RUN" --arm2-a3g3f-cif "$ARM2_CIF" --msa-json "$MSA_JSON" \
      --jax-cache-dir "$JAX_CACHE_DIR" > "$RUN/logs/m2_af3.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_m2_af3"
  record_timing "stage_m2_af3" "$t0_u" "$t0_e"
fi

if [ ! -f "$RUN/.done_stage_m2_ladder_prep" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_m2_ladder_prep" "CPU: M2 peripheral rim enumeration + 1-based PDBs"
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$W10_PY" --seed "$SEED" stage_m2_ladder_prep \
    --run "$RUN" > "$RUN/logs/m2_ladder_prep.log" 2>&1
  date -u +%FT%TZ > "$RUN/.done_stage_m2_ladder_prep"
  record_timing "stage_m2_ladder_prep" "$t0_u" "$t0_e"
fi

if [ ! -f "$RUN/.done_stage_m2_ladder_scores" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_m2_ladder_scores" "GPU 5c: ThermoMPNN-D + StaB-ddG + tmol 0.2.0"
  log "GPU 5c START: ThermoMPNN-D + StaB-ddG + tmol 0.2.0"
  check_gpu
  for ld_dir in "$RUN/m2/ladder/"*/; do
    [ -d "$ld_dir" ] || continue
    wt_id="$(basename "$ld_dir")"
    [ -f "$ld_dir/${wt_id}_binder.pdb" ] || continue
    if [ ! -f "$ld_dir/${wt_id}_thermompnn.csv" ]; then
      ( cd "$TM_DIR" && exec 9>"$GPU_LOCK" && flock -s 9 && \
        $TS "$PY_TM" v2_ssm.py --mode single --pdb "$ld_dir/${wt_id}_binder.pdb" \
          --chains A --threshold 100 --batch_size 256 \
          --out "$ld_dir/${wt_id}_thermompnn" >> "$RUN/logs/m2_thermompnn.log" 2>&1 )
    fi
    if [ ! -f "$ld_dir/stabddg_out/stabddg.csv" ] && [ -s "$ld_dir/stabddg_mutations.csv" ] && [ "$(wc -l < "$ld_dir/stabddg_mutations.csv")" -gt 1 ]; then
      rm -rf "$ld_dir/stabddg_out"
      ( cd "$STAB_DIR" && exec 9>"$GPU_LOCK" && flock -s 9 && \
        $TS "$PY_STAB" run_stabddg.py \
          --checkpoint model_ckpts/stabddg.pt \
          --pdb_dir "$ld_dir/pdbs" \
          --csv_path "$ld_dir/stabddg_mutations.csv" \
          --output_dir "$ld_dir/stabddg_out" \
          --run_name stabddg \
          --pdb_dict_cache_name "" \
          --mc_samples 20 --trials 3 --seed 0 >> "$RUN/logs/m2_stabddg.log" 2>&1 )
    fi
  done
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_RFD4" "$W10_PY" --seed "$SEED" stage_m2_ladder_tmol --run "$RUN" > "$RUN/logs/m2_tmol.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_m2_ladder_scores"
  record_timing "stage_m2_ladder_scores" "$t0_u" "$t0_e"
fi

if [ ! -f "$RUN/.done_stage_m2_ladder_af3" ]; then
  t0_u=$(date -u +%FT%TZ); t0_e=$(date -u +%s)
  write_watch_state "stage_m2_ladder_af3" "GPU 5d: AF3 pose-preservation on R0..R4 + R5_ctl"
  log "GPU 5d START: stage_m2_ladder_select_and_af3"
  check_gpu
  ( exec 9>"$GPU_LOCK" && flock -s 9 && \
    $TS "$PY_AF3" "$W10_PY" --seed "$SEED" stage_m2_ladder_select_and_af3 \
      --run "$RUN" --arm2-a3g3f-cif "$ARM2_CIF" --msa-json "$MSA_JSON" \
      --jax-cache-dir "$JAX_CACHE_DIR" > "$RUN/logs/m2_ladder_af3.log" 2>&1 )
  date -u +%FT%TZ > "$RUN/.done_stage_m2_ladder_af3"
  record_timing "stage_m2_ladder_af3" "$t0_u" "$t0_e"
fi

if [ ! -f "$RUN/.done_stage_report" ]; then
  write_watch_state "stage_report" "Aggregating stage_summary.tsv & wave10_dryrun_summary.json"
  CUDA_VISIBLE_DEVICES="" $TS "$PY_RFD4" "$W10_PY" --seed "$SEED" stage_report --run "$RUN" --record-timing \
    > "$RUN/logs/stage_report.log" 2>&1
  date -u +%FT%TZ > "$RUN/.done_stage_report"
fi

date -u +%FT%TZ > "$RUN/.done_all"
write_watch_state "done" "Wave 10 Phase 1 Dry Run COMPLETE"
log "WAVE 10 PHASE 1 DRY RUN COMPLETE -> $RUN"
