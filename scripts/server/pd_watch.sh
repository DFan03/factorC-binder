#!/usr/bin/env bash
# Fast (<200ms) read-only live dashboard for N624 protein-design pipelines.
# Compatible with `watch -n 1 -c -t` (standard 16-color ANSI SGR codes only).
# Usage: pd_watch.sh [RUN_DIR]
set -u
shopt -s nullglob

COLS="${COLUMNS:-}"
if ! [[ "$COLS" =~ ^[0-9]+$ ]] || [ "$COLS" -lt 40 ]; then
    if [ -t 1 ]; then
        COLS="$(tput cols 2>/dev/null || echo 100)"
    else
        COLS=100
    fi
    [[ "$COLS" =~ ^[0-9]+$ ]] || COLS=100
fi
LOG_MAX=100
[ "$((COLS - 2))" -lt "$LOG_MAX" ] && LOG_MAX=$((COLS - 2))

# Standard 16-color SGR codes (safe under `watch -c`)
RST=$'\033[0m'
B=$'\033[1m'
GRAY=$'\033[90m'
RED=$'\033[31m'
BRED=$'\033[1;31m'
GRN=$'\033[32m'
BGRN=$'\033[1;32m'
YLW=$'\033[33m'
BYLW=$'\033[1;33m'
CYN=$'\033[36m'
BCYN=$'\033[1;36m'
BWHT=$'\033[1;37m'

NOW="${EPOCHSECONDS:-$(date +%s)}"
TZ=UTC printf -v UTC_NOW '%(%H:%M:%S UTC)T' "$NOW"

STATE_DIR="<DATA_ROOT>/tmp/pd_watch"
[ -d "$STATE_DIR" ] || mkdir -p "$STATE_DIR"
TMP_GPU="$STATE_DIR/.gpu.$$"
TMP_APPS="$STATE_DIR/.apps.$$"
trap 'rm -f "$TMP_GPU" "$TMP_APPS"' EXIT

# Query GPU telemetry & compute PIDs in parallel with ps/proc reads (<50ms wall)
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits > "$TMP_GPU" 2>/dev/null &
PID_GPU=$!
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits > "$TMP_APPS" 2>/dev/null &
PID_APPS=$!

RUN="${1:-}"
if [ -z "$RUN" ]; then
    for d in <DATA_ROOT>/pd/runs/*N624*; do
        [ -d "$d" ] || continue
        if [ -z "$RUN" ] || [ "$d" -nt "$RUN" ]; then RUN="$d"; fi
    done
    if [ -z "$RUN" ]; then
        for d in <DATA_ROOT>/pd/runs/*; do
            [ -d "$d" ] || continue
            if [ -z "$RUN" ] || [ "$d" -nt "$RUN" ]; then RUN="$d"; fi
        done
    fi
fi
RUN_NAME="${RUN:+$(basename "$RUN")}"
SAFE_RUN="${RUN_NAME//[^A-Za-z0-9_.-]/_}"
[ -z "$SAFE_RUN" ] && SAFE_RUN="no_run"

read -r L1 _ < /proc/loadavg
NCPU="?"
if [ -r /sys/devices/system/cpu/online ]; then
    read -r CPU_ONLINE < /sys/devices/system/cpu/online
    if [[ "$CPU_ONLINE" =~ ^0-([0-9]+)$ ]]; then
        NCPU=$((BASH_REMATCH[1] + 1))
    fi
fi
[ "$NCPU" = "?" ] && NCPU="$(nproc 2>/dev/null || echo '?')"

PS_DONGLI="$(ps -u <USER> -o pid=,ppid=,etime=,%cpu=,args= 2>/dev/null || true)"

wait "$PID_GPU" "$PID_APPS" 2>/dev/null || true
GPU_RAW="$(<"$TMP_GPU")"
APPS_RAW="$(<"$TMP_APPS")"

# Resolve active log file matching RUN_NAME (fallback to newest non-empty log)
LOG_FILE=""
if [ -n "$RUN_NAME" ]; then
    slug="${RUN_NAME#[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]_}"
    slug_lc="${slug,,}"
    for cand in \
        "<DATA_ROOT>/logs/${slug_lc}.log" \
        "<DATA_ROOT>/logs/${slug_lc#n624_}.log" \
        "<DATA_ROOT>/logs/${RUN_NAME}.log"; do
        if [ -s "$cand" ]; then
            LOG_FILE="$cand"
            break
        fi
    done
fi
if [ -z "$LOG_FILE" ]; then
    for cand in <DATA_ROOT>/logs/*.log; do
        [ -s "$cand" ] || continue
        case "$cand" in
            */live_cif2*.log) continue ;;
        esac
        if [ -z "$LOG_FILE" ] || [ "$cand" -nt "$LOG_FILE" ]; then
            LOG_FILE="$cand"
        fi
    done
fi

# Check foreign GPU PIDs (ps only, never inspect other users' directories)
FOREIGN_PIDS="$(awk -v apps="$APPS_RAW" '
BEGIN {
    n = split(apps, a, /\n/)
    for (i=1; i<=n; i++) {
        gsub(/ /, "", a[i])
        if (split(a[i], f, /,/) >= 1 && f[1] ~ /^[0-9]+$/) gpu[f[1]] = 1
    }
}
{ own[$1] = 1 }
END {
    out = ""
    for (p in gpu) if (!(p in own)) out = (out == "" ? p : out "," p)
    print out
}' <<< "$PS_DONGLI")"

PS_FOREIGN=""
N_FOREIGN=0
if [ -n "$FOREIGN_PIDS" ]; then
    PS_FOREIGN="$(ps -o pid=,user=,etime=,%cpu=,comm= -p "$FOREIGN_PIDS" 2>/dev/null || true)"
    N_FOREIGN="$(awk 'NF>=5{c++} END{print c+0}' <<< "$PS_FOREIGN")"
fi

PIPE_RE="autolaunch_n624|run_n624|rfd4-generate|run_af3|run_alphafold|n624_v2|n624_v3|n624_v4|live_cif2pse|reglyco|make_controls|render_complexes|tmol|mpnn|filter_v2|score_v2|score_v3"

JOBS_AWK="$(awk -v re="$PIPE_RE" -v apps="$APPS_RAW" -v psf="$PS_FOREIGN" '
function fmt_vram(mb) {
    if (mb == "" || mb == "-" || mb+0 <= 0) return "-"
    if (mb+0 >= 1024) return sprintf("%.1fG", mb/1024)
    return sprintf("%dM", mb+0)
}
function short_job(cmd,   m, s) {
    if (cmd ~ /autolaunch_n624/) return "autolaunch_v4"
    if (cmd ~ /run_n624_v4\.sh/) return "run_n624_v4"
    if (cmd ~ /rfd4-generate/) {
        if (match(cmd, /shard[0-9]+/)) return "rfd4(s" substr(cmd, RSTART+5, RLENGTH-5) ")"
        return "rfd4"
    }
    if (cmd ~ /run_n624_v2_soluble\.sh/) return "run_n624_v2_soluble"
    if (cmd ~ /run_n624_v2_overnight\.sh/) return "run_n624_v2_overnight"
    if (cmd ~ /run_n624_v2\.sh/) return "run_n624_v2"
    if (cmd ~ /run_af3_parallel/) return "af3_par"
    if (cmd ~ /run_alphafold/) {
        s = (cmd ~ /af3_mono/) ? "af3_mono" : ((cmd ~ /ctld_comp|af3_arm2/) ? "af3_ctld" : "af3")
        if (match(cmd, /\/s[0-9]+(\/|[[:space:]]|$)/)) {
            m = substr(cmd, RSTART+2, RLENGTH-2); sub(/[^0-9].*/,"",m)
            return s "(s" m ")"
        }
        return s
    }
    if (cmd ~ /live_cif2pse/) return "live_pse"
    if (cmd ~ /ligand_mpnn|mpnn_run|protein_mpnn/) return "mpnn"
    if (cmd ~ /tmol/) return "tmol_relax"
    if (cmd ~ /reglyco_score/) return "reglyco"
    if (match(cmd, /n624_v[0-9]+_[a-zA-Z0-9_]+\.py/)) {
        m = substr(cmd, RSTART+8, RLENGTH-11)
        return "v2:" m
    }
    if (match(cmd, /[a-zA-Z0-9_-]+\.(py|sh)/)) {
        m = substr(cmd, RSTART, RLENGTH)
        sub(/\.(py|sh)$/, "", m)
        return substr(m, 1, 24)
    }
    split(cmd, a, /[ \t]+/)
    sub(/^.*\//, "", a[1])
    return substr(a[1], 1, 24)
}
BEGIN {
    n_ap = split(apps, alines, /\n/)
    for (i=1; i<=n_ap; i++) {
        gsub(/ /, "", alines[i])
        if (split(alines[i], f, /,/) >= 2 && f[1] ~ /^[0-9]+$/) {
            gpu_mb[f[1]] = f[2]
            is_gpu[f[1]] = 1
        }
    }
}
{
    pid=$1; ppid=$2; et=$3; cpu=$4
    $1=$2=$3=$4=""
    sub(/^[ \t]+/, "")
    cmd=$0
    if ((cmd ~ re || (pid in is_gpu)) && cmd !~ /pd_watch\.sh/ && cmd !~ /awk -v re=/) {
        pids[++n]=pid; ppids[n]=ppid; ets[n]=et; cpus[n]=cpu; cmds[n]=cmd
        cmd_by_pid[pid]=cmd
    }
}
END {
    for (i=1; i<=n; i++) {
        p=pids[i]; pp=ppids[i]; c=cmds[i]
        if (!(p in is_gpu) && (pp in cmd_by_pid) && cmd_by_pid[pp] == c) {
            kids[pp]++
            skip[i]=1
        }
    }
    n_own=0
    for (i=1; i<=n; i++) {
        if (skip[i]) continue
        n_own++
        p=pids[i]
        lbl = short_job(cmds[i])
        if (kids[p] > 0) lbl = lbl "(+" kids[p] "w)"
        tag = (p in is_gpu) ? "G" : "C"
        printf "%s|%7s %8s %4.0f%% %6s  %s\n", tag, p, ets[i], cpus[i]+0, fmt_vram(gpu_mb[p]), lbl
    }
    if (psf != "") {
        nf = split(psf, flines, /\n/)
        for (i=1; i<=nf; i++) {
            if (split(flines[i], f, /[ \t]+/) >= 5) {
                p=f[1]; usr=f[2]; et=f[3]; cpu=f[4]; cm=f[5]
                printf "F|%7s %8s %4.0f%% %6s  %s(%s)\n", p, et, cpu+0, fmt_vram(gpu_mb[p]), cm, usr
            }
        }
    }
    printf "COUNT|%d\n", n_own
}
' <<< "$PS_DONGLI")"

N_DONGLI=0
JOBS_LINES=""
while IFS= read -r jl; do
    case "$jl" in
        COUNT\|*) N_DONGLI="${jl#COUNT|}" ;;
        G\|*|C\|*|F\|*) JOBS_LINES+="${jl}"$'\n' ;;
    esac
done <<< "$JOBS_AWK"

# Determine overall run status: RUNNING / FINISHED / IDLE
RUNNER_ACTIVE=0
[[ "$PS_DONGLI" =~ (run_n624|n624_v2|n624_v3|n624_v4|rfd4-generate|run_af3|run_alphafold|reglyco_score) ]] && RUNNER_ACTIVE=1

RUN_STATUS="IDLE"
STATUS_COL="$BYLW"
if [ -n "$RUN" ] && [ -d "$RUN" ]; then
    if [ -f "$RUN/.done_all" ]; then
        RUN_STATUS="FINISHED"
        STATUS_COL="$BCYN"
    elif [ "$RUNNER_ACTIVE" -eq 1 ]; then
        RUN_STATUS="RUNNING"
        STATUS_COL="$BGRN"
    elif [ -f "$RUN/.done_mono" ] && [ ! -d "$RUN/ctld_comp_in" ] && [ ! -d "$RUN/af3_arm2_in" ] && [ ! -d "$RUN/reglyco" ]; then
        RUN_STATUS="FINISHED"
        STATUS_COL="$BCYN"
    fi
elif [ "$RUNNER_ACTIVE" -eq 1 ]; then
    RUN_STATUS="RUNNING"
    STATUS_COL="$BGRN"
fi

# 1. Header
printf "%sPD-WATCH%s  %s%s%s | %s%s%s [%s%s%s]\n" \
    "$BCYN" "$RST" "$BWHT" "$UTC_NOW" "$RST" \
    "$CYN" "${RUN_NAME:-no-run}" "$RST" \
    "$STATUS_COL" "$RUN_STATUS" "$RST"

# 2. GPU & CPU summary with mini-bars
WORKERS_STR="${GRN}${N_DONGLI} <USER>${RST}"
[ "$N_DONGLI" -eq 0 ] && WORKERS_STR="${GRAY}0 <USER>${RST}"
[ "$N_FOREIGN" -gt 0 ] && WORKERS_STR+=" ${BRED}+${N_FOREIGN} FOREIGN!${RST}"

if [ -n "$GPU_RAW" ]; then
    GPU_LINE="$(awk -F, -v g="$GRN" -v bg="$BGRN" -v y="$YLW" -v c="$CYN" -v r="$RED" -v gy="$GRAY" -v b="$B" -v rst="$RST" '
    function minibar(pct, col,   f, i, s) {
        f = int((pct / 10.0) + 0.5)
        if (f < 0) f = 0
        if (f > 10) f = 10
        s = "[" col
        for (i=1; i<=f; i++) s = s "█"
        if (f < 10) s = s rst gy
        for (i=f+1; i<=10; i++) s = s "░"
        return s rst "]"
    }
    NR == 1 {
        gsub(/ /,"")
        u = $1 + 0
        mu = int($2 + 0.5)
        mt = int($3 + 0.5)
        t = int($4 + 0.5)
        p = int($5 + 0.5)
        vpct = (mt > 0) ? (mu * 100.0 / mt) : 0
        ucol = (u == 0) ? gy : ((u >= 70) ? bg : y)
        vcol = (vpct >= 90) ? r : c
        printf "%sGPU%s %s %s%3d%%%s | %sVRAM%s %s %5d/%d MiB | %dC %dW", \
            b, rst, minibar(u, ucol), ucol, u, rst, \
            b, rst, minibar(vpct, vcol), mu, mt, t, p
    }' <<< "$GPU_RAW")"
    printf "%s | load %s/%sc | %s\n" "$GPU_LINE" "$L1" "$NCPU" "$WORKERS_STR"
else
    printf "%sGPU%s %sunavailable%s | load %s/%sc | %s\n" "$B" "$RST" "$RED" "$RST" "$L1" "$NCPU" "$WORKERS_STR"
fi

# 2b. Autolaunch banner (live if <300s old or starts with ARMED:)
AL_STATUS="$STATE_DIR/autolaunch.status"
if [ -s "$AL_STATUS" ]; then
    al_line="$(<"$AL_STATUS")"
    al_age=999999
    if al_mt="$(stat -c '%Y' "$AL_STATUS" 2>/dev/null)" && [[ "$al_mt" =~ ^[0-9]+$ ]]; then
        al_age=$((NOW - al_mt))
    fi
    if [ "$al_age" -lt 300 ] || [[ "$al_line" == ARMED:* ]]; then
        case "$al_line" in
            BLOCKED:*) al_col="$BRED" ;;
            LAUNCHED:*) al_col="$BCYN" ;;
            *) al_col="$BYLW" ;;
        esac
        printf "%sAUTOLAUNCH%s %s%s%s\n" "$BCYN" "$RST" "$al_col" "$al_line" "$RST"
    fi
fi

# 3. Active jobs table
if [ -n "$JOBS_LINES" ]; then
    printf "%s%7s %8s %5s %6s  %s%s\n" "$GRAY" "PID" "TIME" "%CPU" "VRAM" "JOB" "$RST"
    while IFS='|' read -r tag body; do
        [ -z "$body" ] && continue
        case "$tag" in
            F) printf "%s%.*s%s\n" "$BRED" "$COLS" "$body" "$RST" ;;
            G) printf "%s%.*s%s\n" "$BWHT" "$COLS" "$body" "$RST" ;;
            *) printf "%.*s\n" "$COLS" "$body" ;;
        esac
    done <<< "$JOBS_LINES"
else
    printf "%s(no active jobs)%s\n" "$GRAY" "$RST"
fi

# Record .hist sample and queue stage bar specification for batched rendering
STAGE_SPECS=""
queue_stage_bar() {
    local label="$1" done="$2" total="$3" is_active="$4" t_start="${5:-0}" t_end="${6:-0}"
    [ "$total" -gt 0 ] || return 0

    local hfile="$STATE_DIR/${SAFE_RUN}__${label}.hist"
    local last_t=0 last_d=-1 n_lines=0
    if [ -f "$hfile" ]; then
        while read -r ht hd; do
            [[ "$ht" =~ ^[0-9]+$ ]] && [[ "$hd" =~ ^[0-9]+$ ]] || continue
            last_t="$ht"
            last_d="$hd"
            n_lines=$((n_lines + 1))
        done < "$hfile"
    fi

    if [ "$last_d" -ge 0 ] && [ "$done" -lt "$last_d" ]; then
        : > "$hfile"
        last_t=0
        last_d=-1
        n_lines=0
    fi

    if [ "$done" -lt "$total" ] || [ "$last_d" -ne "$done" ]; then
        if [ ! -f "$hfile" ] || [ "$done" -ne "$last_d" ] || [ "$((NOW - last_t))" -ge 5 ]; then
            printf "%d %d\n" "$NOW" "$done" >> "$hfile"
            n_lines=$((n_lines + 1))
        fi
    fi

    if [ "$n_lines" -gt 75 ]; then
        tail -n 60 "$hfile" > "${hfile}.tmp" && mv -f "${hfile}.tmp" "$hfile"
    fi

    STAGE_SPECS+="${label}|${done}|${total}|${is_active}|${t_start}|${t_end}|${hfile}"$'\n'
}

# 4. Pipeline stages, shards, progress bars, and compact counters
if [ -n "$RUN" ] && [ -d "$RUN" ]; then
    # Batch mtime lookup for all candidate marker/shard paths in a single stat call
    declare -A MTIMES=()
    stat_cands=(
        "$RUN/.done_prep" "$RUN/.done_gen" "$RUN/.done_filter" "$RUN/.done_mpnn"
        "$RUN/.done_af3" "$RUN/.done_score" "$RUN/.done_mono" "$RUN/.done_ctld"
        "$RUN/.done_reglyco" "$RUN/.done_pse" "$RUN/.done_followup" "$RUN/.done_all"
        "$RUN/arm1/spec.yaml" "$RUN/arm2/spec.yaml" "$RUN/mpnn" "$RUN/relaxed"
        "$RUN/af3_out.shards" "$RUN/af3_mono_out.shards" "$RUN/ctld_comp_out.shards"
        "$RUN/af3_arm2_out.shards" "$RUN/af3_ctld_out.shards" "$RUN/reglyco/work"
        "$RUN/passers_pse"
    )
    existing_cands=()
    for p in "${stat_cands[@]}"; do
        [ -e "$p" ] && existing_cands+=("$p")
    done
    if [ "${#existing_cands[@]}" -gt 0 ]; then
        while read -r mt mp; do
            [ -n "$mp" ] && MTIMES["$mp"]="$mt"
        done < <(stat -c '%Y %n' "${existing_cands[@]}" 2>/dev/null || true)
    fi

    # Detect per-stage activity without spawning grep
    ACT_PREP=0; ACT_GEN=0; ACT_FILTER=0; ACT_MPNN=0; ACT_AF3=0; ACT_SCORE=0; ACT_MONO=0; ACT_CTLD=0; ACT_REGLYCO=0; ACT_PSE=0
    [[ "$PS_DONGLI" =~ (prep_target|prep_v2|prep_and_mpnn) ]] && ACT_PREP=1
    [[ "$PS_DONGLI" == *"rfd4-generate"* ]] && ACT_GEN=1
    [[ "$PS_DONGLI" =~ (filter_v2|filter_backbones) ]] && ACT_FILTER=1
    [[ "$PS_DONGLI" =~ (mpnn|design_seqs) ]] && ACT_MPNN=1
    if [[ "$PS_DONGLI" =~ (run_af3|run_alphafold) ]] && [[ ! "$PS_DONGLI" =~ (af3_mono|ctld_comp|af3_arm2|af3_ctld) ]]; then
        ACT_AF3=1
    fi
    [[ "$PS_DONGLI" =~ (score_v2|score_v3|tmol|relax| score ) ]] && ACT_SCORE=1
    [[ "$PS_DONGLI" == *"af3_mono"* ]] && ACT_MONO=1
    [[ "$PS_DONGLI" =~ (ctld_comp|af3_arm2|af3_ctld) ]] && ACT_CTLD=1
    [[ "$PS_DONGLI" == *"reglyco_score"* ]] && ACT_REGLYCO=1
    [[ "$PS_DONGLI" == *"render_complexes"* ]] && ACT_PSE=1

    # Gather counts upfront so stage badges reflect completion accurately
    # 4a. RFD4 shards
    RFD_DONE_CIFS=0; RFD_TOT_CIFS=0; RFD_PER_SHARD=0; RFD_TOTAL_SHARDS=0
    ARM_LINES=""
    for arm in arm1 arm2; do
        arm_dir="$RUN/$arm"
        [ -d "$arm_dir" ] || continue
        shards=("$arm_dir"/shard*)
        [ ${#shards[@]} -eq 0 ] && continue
        mapfile -t sorted_shards < <(printf "%s\n" "${shards[@]}" | sort -V)

        n_done=0; n_run=0; n_queue=0; tot_cifs=0
        recs=""
        for sd in "${sorted_shards[@]}"; do
            [ -d "$sd" ] || continue
            sname="$(basename "$sd")"; snum="${sname#shard}"
            cifs=("$sd"/out/inference_samples/*/*_generated.cif)
            nc=${#cifs[@]}
            tot_cifs=$((tot_cifs + nc))
            RFD_TOTAL_SHARDS=$((RFD_TOTAL_SHARDS + 1))
            if [ -f "$sd/GEN_DONE" ]; then
                n_done=$((n_done + 1)); st="D"
                [ "$RFD_PER_SHARD" -eq 0 ] && [ "$nc" -gt 0 ] && RFD_PER_SHARD=$nc
            elif [[ "$PS_DONGLI" == *"${sd}/out"* ]]; then
                n_run=$((n_run + 1)); st="R"
            else
                n_queue=$((n_queue + 1)); st="Q"
            fi
            if [ "$RFD_PER_SHARD" -eq 0 ] && [ -f "$sd/rfd4.log" ]; then
                rep_line="$(grep -m 1 -oE 'num_replicates=[0-9]+' "$sd/rfd4.log" 2>/dev/null || true)"
                [ -n "$rep_line" ] && RFD_PER_SHARD="${rep_line#num_replicates=}"
            fi
            recs+="${snum} ${nc} ${st}"$'\n'
        done
        RFD_DONE_CIFS=$((RFD_DONE_CIFS + tot_cifs))

        DETAIL="$(awk -v g="$GRN" -v y="$BYLW" -v d="$GRAY" -v r="$RST" '
        function flush() {
            if (rs == "") return
            rng = (rs == re) ? ("s" rs) : ("s" rs "-" re)
            printf "%s%s:%s✓%s ", g, rng, rc, r
            rs = ""; re = ""; rc = ""
        }
        NF == 3 {
            num=$1; nc=$2; st=$3
            if (st == "D") {
                if (rs != "" && nc == rc && num+0 == re+1) {
                    re = num
                } else {
                    flush(); rs = num; re = num; rc = nc
                }
            } else {
                flush()
                if (st == "R") printf "%ss%s:%s▶%s ", y, num, nc, r
                else           printf "%ss%s:%s·%s ", d, num, nc, r
            }
        }
        END { flush() }
        ' <<< "$recs")"

        qpart=""
        [ "$n_queue" -gt 0 ] && qpart=" ${GRAY}${n_queue}·${RST}"
        rpart=""
        [ "$n_run" -gt 0 ] && rpart=" ${BYLW}${n_run}▶${RST}"
        ARM_LINES+="${arm}: ${GRN}${n_done}✓${RST}${rpart}${qpart} (${tot_cifs}) | ${DETAIL}"$'\n'
    done

    if [ "$RFD_TOTAL_SHARDS" -gt 0 ]; then
        if [ -f "$RUN/.done_gen" ]; then
            RFD_TOT_CIFS=$RFD_DONE_CIFS
        else
            if [ -n "$LOG_FILE" ] && [ -f "$LOG_FILE" ]; then
                log_gen="$(grep -E 'RFD4 generation: [0-9]+ shards x [0-9]+' "$LOG_FILE" 2>/dev/null | tail -n 1 || true)"
                if [[ "$log_gen" =~ ([0-9]+)[[:space:]]+shards[[:space:]]+x[[:space:]]+([0-9]+) ]]; then
                    RFD_TOTAL_SHARDS="${BASH_REMATCH[1]}"
                    RFD_PER_SHARD="${BASH_REMATCH[2]}"
                fi
            fi
            [ "$RFD_PER_SHARD" -eq 0 ] && RFD_PER_SHARD=25
            RFD_TOT_CIFS=$((RFD_TOTAL_SHARDS * RFD_PER_SHARD))
            [ "$RFD_DONE_CIFS" -gt "$RFD_TOT_CIFS" ] && RFD_TOT_CIFS=$RFD_DONE_CIFS
        fi
    fi

    # 4b. Other stage counts
    N_SURV=0
    if [ -d "$RUN/survivors" ]; then
        a=("$RUN"/survivors/*.pdb)
        N_SURV=${#a[@]}
    fi

    N_MPNN_DONE=0; N_MPNN_TOT=0
    if [ -d "$RUN/mpnn" ]; then
        mpnn_done_arr=("$RUN"/mpnn/*/seqs)
        mpnn_dir_arr=("$RUN"/mpnn/*/)
        N_MPNN_DONE=${#mpnn_done_arr[@]}
        N_MPNN_TOT=$N_SURV
        if [ "$N_MPNN_TOT" -eq 0 ] && [ -f "$RUN/.done_mpnn" ]; then
            N_MPNN_TOT=${#mpnn_dir_arr[@]}
            [ "$N_MPNN_DONE" -gt "$N_MPNN_TOT" ] && N_MPNN_TOT=$N_MPNN_DONE
        elif [ "$N_MPNN_TOT" -eq 0 ] && [ "${#mpnn_dir_arr[@]}" -gt 0 ]; then
            N_MPNN_TOT=${#mpnn_dir_arr[@]}
        fi
    fi

    N_AI=0; N_AO=0
    if [ -d "$RUN/af3_in" ] || [ -d "$RUN/af3_out" ]; then
        ai=("$RUN"/af3_in/*.json); ao=("$RUN"/af3_out/*/*_model.cif)
        N_AI=${#ai[@]}; N_AO=${#ao[@]}
    fi

    N_REL=0; N_REL_TOT=0
    if [ -d "$RUN/relaxed" ] || [ "$ACT_SCORE" -eq 1 ]; then
        rel_arr=("$RUN"/relaxed/*.pdb)
        N_REL=${#rel_arr[@]}
        if [ -f "$RUN/.done_score" ]; then
            N_REL_TOT=$N_REL
        elif [ -n "$LOG_FILE" ] && [ -f "$LOG_FILE" ]; then
            rel_log="$(grep -oE 'selected_for_relax=[0-9]+|relaxing [0-9]+ complexes' "$LOG_FILE" 2>/dev/null | tail -n 1 || true)"
            if [[ "$rel_log" =~ ([0-9]+) ]]; then
                N_REL_TOT="${BASH_REMATCH[1]}"
            fi
        fi
        [ "$N_REL_TOT" -gt 0 ] && [ "$N_REL" -gt "$N_REL_TOT" ] && N_REL_TOT=$N_REL
    fi

    N_MI=0; N_MO=0
    if [ -d "$RUN/af3_mono_in" ] || [ -d "$RUN/af3_mono_out" ]; then
        mi=("$RUN"/af3_mono_in/*.json); mo=("$RUN"/af3_mono_out/*/*_model.cif)
        N_MI=${#mi[@]}; N_MO=${#mo[@]}
    fi

    ctld_in_dir=""; ctld_out_dir=""; N_CI=0; N_CO=0
    if [ -d "$RUN/ctld_comp_in" ] || [ -d "$RUN/ctld_comp_out" ]; then
        ctld_in_dir="$RUN/ctld_comp_in"; ctld_out_dir="$RUN/ctld_comp_out"
    elif [ -d "$RUN/af3_arm2_in" ] || [ -d "$RUN/af3_arm2_out" ]; then
        ctld_in_dir="$RUN/af3_arm2_in"; ctld_out_dir="$RUN/af3_arm2_out"
    elif [ -d "$RUN/af3_ctld_in" ] || [ -d "$RUN/af3_ctld_out" ]; then
        ctld_in_dir="$RUN/af3_ctld_in"; ctld_out_dir="$RUN/af3_ctld_out"
    fi
    if [ -n "$ctld_in_dir" ]; then
        ci=("$ctld_in_dir"/*.json); co=("$ctld_out_dir"/*/*_model.cif)
        N_CI=${#ci[@]}; N_CO=${#co[@]}
    fi

    N_RG_DONE=0; N_RG_TOT=0
    if [ -d "$RUN/reglyco/work" ]; then
        rg_done=("$RUN"/reglyco/work/*/scores.tsv)
        [ "${#rg_done[@]}" -eq 0 ] && rg_done=("$RUN"/reglyco/work/*/)
        N_RG_DONE=${#rg_done[@]}
        N_RG_TOT=$N_REL
        [ -f "$RUN/.done_reglyco" ] && N_RG_TOT=$N_RG_DONE
    fi

    N_PSE=0; N_PSE_TOT=0
    if [ -d "$RUN/passers_pse" ] || [ -s "$RUN/pse_targets.txt" ]; then
        pa=("$RUN"/passers_pse/*.pse)
        N_PSE=${#pa[@]}
        if [ -s "$RUN/pse_targets.txt" ]; then
            N_PSE_TOT="$(wc -l < "$RUN/pse_targets.txt" 2>/dev/null || echo 0)"
            N_PSE_TOT=$((N_PSE_TOT + 0))
        elif [ -f "$RUN/.done_pse" ] || [ -f "$RUN/.done_followup" ] || { [ "$N_PSE" -gt 0 ] && [ "$ACT_PSE" -eq 0 ] && [ "$RUN_STATUS" = "FINISHED" ]; }; then
            N_PSE_TOT=$N_PSE
        fi
        [ "$N_PSE_TOT" -gt 0 ] && [ "$N_PSE" -gt "$N_PSE_TOT" ] && N_PSE_TOT=$N_PSE
    fi

    # Stage strip
    STAGES=()
    if [ -f "$RUN/.done_prep" ] || [ -d "$RUN/target" ] || [ -d "$RUN/arm1" ] || [ -d "$RUN/arm2" ] || [ "$ACT_GEN" -eq 1 ]; then
        STAGES+=(prep gen filter)
    fi
    STAGES+=(mpnn af3 score mono)
    if [ -n "$ctld_in_dir" ] || [ -f "$RUN/.done_ctld" ] || [[ "${RUN_NAME:-}" == *overnight* ]] || [[ "${RUN_NAME:-}" == *soluble* ]]; then
        STAGES+=(ctld)
    fi
    if [ -d "$RUN/reglyco" ] || [ -f "$RUN/.done_reglyco" ] || [[ "${RUN_NAME:-}" == *overnight* ]]; then
        STAGES+=(reglyco)
    fi
    if [ -d "$RUN/passers_pse" ] || [ -f "$RUN/pse_targets.txt" ] || [ -f "$RUN/.done_pse" ] || [[ "${RUN_NAME:-}" == *overnight* ]] || [[ "${RUN_NAME:-}" == *soluble* ]]; then
        STAGES+=(pse)
    fi

    STAGE_BAR="STAGES: "
    FIRST_PENDING=""
    for st in "${STAGES[@]}"; do
        is_done=0
        case "$st" in
            mono)
                if [ -f "$RUN/.done_mono" ] || [ -f "$RUN/.done_followup" ] || { [ "$N_MI" -gt 0 ] && [ "$N_MO" -ge "$N_MI" ]; }; then
                    is_done=1
                fi
                ;;
            ctld)
                if [ -f "$RUN/.done_ctld" ] || [ -f "$RUN/.done_followup" ] || { [ "$N_CI" -gt 0 ] && [ "$N_CO" -ge "$N_CI" ]; }; then
                    is_done=1
                fi
                ;;
            pse)
                if [ -f "$RUN/.done_pse" ] || [ -f "$RUN/.done_followup" ] || { [ "$N_PSE_TOT" -gt 0 ] && [ "$N_PSE" -ge "$N_PSE_TOT" ]; }; then
                    is_done=1
                fi
                ;;
            *)
                [ -f "$RUN/.done_$st" ] && is_done=1
                ;;
        esac
        if [ "$is_done" -eq 1 ]; then
            STAGE_BAR+="${GRN}${st}✓${RST} "
        else
            is_run=0
            case "$st" in
                prep)    is_run=$ACT_PREP ;;
                gen)     is_run=$ACT_GEN ;;
                filter)  is_run=$ACT_FILTER ;;
                mpnn)    is_run=$ACT_MPNN ;;
                af3)     is_run=$ACT_AF3 ;;
                score)   is_run=$ACT_SCORE ;;
                mono)    is_run=$ACT_MONO ;;
                ctld)    is_run=$ACT_CTLD ;;
                reglyco) is_run=$ACT_REGLYCO ;;
                pse)     is_run=$ACT_PSE ;;
            esac
            if [ "$is_run" -eq 0 ] && [ "$RUNNER_ACTIVE" -eq 1 ] && [ -z "$FIRST_PENDING" ] && [ "$ACT_AF3$ACT_MONO$ACT_CTLD$ACT_SCORE$ACT_GEN$ACT_MPNN$ACT_REGLYCO$ACT_PSE" = "00000000" ]; then
                is_run=1
            fi
            [ -z "$FIRST_PENDING" ] && FIRST_PENDING="$st"
            if [ "$is_run" -eq 1 ]; then
                STAGE_BAR+="${BYLW}${st}▶${RST} "
            else
                STAGE_BAR+="${GRAY}${st}·${RST} "
            fi
        fi
    done
    printf "%s\n" "$STAGE_BAR"
    [ -n "$ARM_LINES" ] && printf "%s" "$ARM_LINES"

    # Queue progress bars & build compact counters line
    DS=""
    if [ "$RFD_TOT_CIFS" -gt 0 ]; then
        ts_rfd="${MTIMES["$RUN/.done_prep"]:-0}"
        [ "$ts_rfd" -eq 0 ] && ts_rfd="${MTIMES["$RUN/arm2/spec.yaml"]:-0}"
        [ "$ts_rfd" -eq 0 ] && ts_rfd="${MTIMES["$RUN/arm1/spec.yaml"]:-0}"
        te_rfd="${MTIMES["$RUN/.done_gen"]:-0}"
        queue_stage_bar "rfd4" "$RFD_DONE_CIFS" "$RFD_TOT_CIFS" "$ACT_GEN" "$ts_rfd" "$te_rfd"
        DS+="rfd4=${RFD_DONE_CIFS}/${RFD_TOT_CIFS} "
    fi
    [ "$N_SURV" -gt 0 ] && DS+="surv=${N_SURV} "

    if [ "$N_MPNN_TOT" -gt 0 ]; then
        ts_mpnn="${MTIMES["$RUN/.done_filter"]:-0}"
        [ "$ts_mpnn" -eq 0 ] && ts_mpnn="${MTIMES["$RUN/mpnn"]:-0}"
        te_mpnn="${MTIMES["$RUN/.done_mpnn"]:-0}"
        queue_stage_bar "mpnn" "$N_MPNN_DONE" "$N_MPNN_TOT" "$ACT_MPNN" "$ts_mpnn" "$te_mpnn"
        DS+="mpnn=${N_MPNN_DONE}/${N_MPNN_TOT} "
    fi

    if [ -d "$RUN/live_pse" ]; then
        a=("$RUN"/live_pse/*.pse)
        DS+="pse=${#a[@]} "
    fi

    if [ -d "$RUN/af3_in" ] || [ -d "$RUN/af3_out" ]; then
        if [ "$N_AI" -gt 0 ]; then
            ts_af3="${MTIMES["$RUN/af3_out.shards"]:-0}"
            [ "$ts_af3" -eq 0 ] && ts_af3="${MTIMES["$RUN/.done_mpnn"]:-0}"
            te_af3="${MTIMES["$RUN/.done_af3"]:-0}"
            queue_stage_bar "af3" "$N_AO" "$N_AI" "$ACT_AF3" "$ts_af3" "$te_af3"
        fi
        DS+="af3=${N_AO}/${N_AI} "
    fi

    if [ -d "$RUN/relaxed" ] || [ "$ACT_SCORE" -eq 1 ]; then
        if [ "$N_REL_TOT" -gt 0 ]; then
            ts_rel="${MTIMES["$RUN/.done_af3"]:-0}"
            [ "$ts_rel" -eq 0 ] && ts_rel="${MTIMES["$RUN/relaxed"]:-0}"
            te_rel="${MTIMES["$RUN/.done_score"]:-0}"
            queue_stage_bar "relax" "$N_REL" "$N_REL_TOT" "$ACT_SCORE" "$ts_rel" "$te_rel"
            DS+="rel=${N_REL}/${N_REL_TOT} "
        else
            DS+="rel=${N_REL} "
        fi
    fi

    if [ -d "$RUN/af3_mono_in" ] || [ -d "$RUN/af3_mono_out" ]; then
        if [ "$N_MI" -gt 0 ]; then
            ts_mono="${MTIMES["$RUN/af3_mono_out.shards"]:-0}"
            [ "$ts_mono" -eq 0 ] && ts_mono="${MTIMES["$RUN/.done_score"]:-0}"
            te_mono="${MTIMES["$RUN/.done_mono"]:-0}"
            [ "$te_mono" -eq 0 ] && te_mono="${MTIMES["$RUN/.done_followup"]:-0}"
            queue_stage_bar "mono" "$N_MO" "$N_MI" "$ACT_MONO" "$ts_mono" "$te_mono"
        fi
        DS+="mono=${N_MO}/${N_MI} "
    fi

    if [ -n "$ctld_in_dir" ]; then
        if [ "$N_CI" -gt 0 ]; then
            ts_ctld="${MTIMES["${ctld_out_dir}.shards"]:-0}"
            [ "$ts_ctld" -eq 0 ] && ts_ctld="${MTIMES["$RUN/.done_mono"]:-0}"
            [ "$ts_ctld" -eq 0 ] && ts_ctld="${MTIMES["$RUN/.done_score"]:-0}"
            te_ctld="${MTIMES["$RUN/.done_ctld"]:-0}"
            [ "$te_ctld" -eq 0 ] && te_ctld="${MTIMES["$RUN/.done_followup"]:-0}"
            queue_stage_bar "ctld" "$N_CO" "$N_CI" "$ACT_CTLD" "$ts_ctld" "$te_ctld"
        fi
        DS+="ctld=${N_CO}/${N_CI} "
    fi

    if [ -d "$RUN/reglyco/work" ]; then
        if [ "$N_RG_TOT" -gt 0 ]; then
            ts_rg="${MTIMES["$RUN/reglyco/work"]:-0}"
            te_rg="${MTIMES["$RUN/.done_reglyco"]:-0}"
            queue_stage_bar "reglyco" "$N_RG_DONE" "$N_RG_TOT" "$ACT_REGLYCO" "$ts_rg" "$te_rg"
        fi
        DS+="reglyco=${N_RG_DONE}/${N_RG_TOT} "
    fi

    if [ -d "$RUN/passers_pse" ] || [ -s "$RUN/pse_targets.txt" ]; then
        if [ "$N_PSE_TOT" -gt 0 ]; then
            ts_pse="${MTIMES["$RUN/passers_pse"]:-0}"
            te_pse="${MTIMES["$RUN/.done_pse"]:-0}"
            [ "$te_pse" -eq 0 ] && te_pse="${MTIMES["$RUN/.done_followup"]:-0}"
            queue_stage_bar "pse" "$N_PSE" "$N_PSE_TOT" "$ACT_PSE" "$ts_pse" "$te_pse"
            DS+="pass_pse=${N_PSE}/${N_PSE_TOT} "
        else
            DS+="pass_pse=${N_PSE} "
        fi
    fi

    # Render all queued stage bars in a single awk invocation
    if [ -n "$STAGE_SPECS" ]; then
        awk -F'|' -v now="$NOW" \
            -v g="$GRN" -v bg="$BGRN" -v bc="$BCYN" -v by="$BYLW" -v c="$CYN" \
            -v bw="$BWHT" -v gy="$GRAY" -v rst="$RST" '
        NF >= 7 {
            lbl = $1; done = $2+0; total = $3+0; act = $4+0; ts = $5+0; te = $6+0; hf = $7
            n = 0; prev_d = -1; last_chg = 0
            while ((getline line < hf) > 0) {
                if (split(line, f, /[ \t]+/) >= 2) {
                    t[++n] = f[1] + 0
                    d[n] = f[2] + 0
                    if (d[n] != prev_d) { last_chg = t[n]; prev_d = d[n] }
                }
            }
            close(hf)

            rate = 0.0
            if (done >= total) {
                if (ts > 0 && te > ts) {
                    rate = done / (te - ts)
                } else {
                    for (i=1; i<=n; i++) {
                        if (d[i] < done && (now - t[i]) >= 5) {
                            rate = (done - d[i]) / (now - t[i])
                            break
                        }
                    }
                    if (rate <= 0 && ts > 0 && now > ts && (now - ts) <= 86400) {
                        rate = done / (now - ts)
                    }
                }
            } else if (done > 0) {
                best = 0
                for (i=1; i<=n; i++) {
                    dt = now - t[i]
                    if (dt <= 180 && dt >= 30 && d[i] < done) { best = i; break }
                }
                if (best == 0) {
                    for (i=1; i<=n; i++) {
                        dt = now - t[i]
                        if (dt <= 180 && dt >= 10 && d[i] < done) { best = i; break }
                    }
                }
                if (best == 0) {
                    for (i=1; i<=n; i++) {
                        dt = now - t[i]
                        if (dt <= 180 && dt >= 3 && d[i] < done) { best = i; break }
                    }
                }
                if (best > 0) {
                    rate = (done - d[best]) / (now - t[best])
                } else {
                    if (act == 1 && last_chg > 0 && (now - last_chg) <= 600) {
                        for (i=1; i<=n; i++) {
                            dt = now - t[i]
                            if (dt <= 900 && dt >= 10 && d[i] < done) { best = i; break }
                        }
                    }
                    if (best > 0) {
                        rate = (done - d[best]) / (now - t[best])
                    } else if (ts > 0 && (now - ts) >= 3 && (now - ts) <= 86400) {
                        if (last_chg == 0 || (now - last_chg) <= 600 || act == 1) {
                            rate = done / (now - ts)
                        }
                    }
                }
            }

            pct = (done * 100.0) / total
            if (pct > 100.0) pct = 100.0
            filled = int((done * 20.0 / total) + 0.5)
            if (filled < 0) filled = 0
            if (done > 0 && filled == 0) filled = 1
            if (done < total && filled >= 20) filled = 19
            if (done >= total) filled = 20

            bcol = (done >= total) ? g : ((act == 1) ? bc : c)
            bar = "[" bcol
            for (i=1; i<=filled; i++) bar = bar "█"
            if (filled < 20) bar = bar rst gy
            for (i=filled+1; i<=20; i++) bar = bar "░"
            bar = bar rst "]"

            if (rate > 0) {
                rpm = rate * 60.0
                if (rpm >= 100) spd = sprintf("%5.0f/min", rpm)
                else if (rpm >= 1) spd = sprintf("%5.1f/min", rpm)
                else spd = sprintf("%5.2f/min", rpm)
            } else {
                spd = "   --/min"
            }

            if (done >= total) {
                eta_s = bg "DONE" rst
            } else if (rate > 0) {
                rem = int(((total - done) / rate) + 0.5)
                if (rem < 0) rem = 0
                if (rem < 3600) {
                    eta_s = by sprintf("ETA %02dm %02ds", int(rem / 60), rem % 60) rst
                } else if (rem < 86400) {
                    eta_s = by sprintf("ETA %02dh %02dm", int(rem / 3600), int((rem % 3600) / 60)) rst
                } else {
                    eta_s = by sprintf("ETA %dd %02dh", int(rem / 86400), int((rem % 86400) / 3600)) rst
                }
            } else {
                eta_s = gy "ETA --" rst
            }

            cnt = sprintf("%4d/%-4d", done, total)
            lbl_col = (done >= total) ? g : ((act == 1) ? by : bw)
            printf "  %s%-7s%s %s %s%5.1f%%%s  %s  %s%s%s  %s\n", \
                lbl_col, lbl, rst, bar, bw, pct, rst, cnt, c, spd, rst, eta_s
            delete t; delete d
        }' <<< "$STAGE_SPECS"
    fi

    [ -n "$DS" ] && printf "%s%s%s\n" "$GRAY" "$DS" "$RST"
fi

# 5. Active log tail (last 5 lines, truncated cleanly to terminal width)
if [ -n "$LOG_FILE" ] && [ -f "$LOG_FILE" ]; then
    printf "%s--- %s ---%s\n" "$GRAY" "$(basename "$LOG_FILE")" "$RST"
    tail -n 5 "$LOG_FILE" | awk -v max="$LOG_MAX" '{
        gsub(/\/data\/<USER>\/pd\/runs\//, "")
        gsub(/\/data\/<USER>\//, "~/")
        if (length($0) > max) print substr($0, 1, max - 3) "..."
        else print $0
    }'
fi
