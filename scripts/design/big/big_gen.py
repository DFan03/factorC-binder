"""Stage A supervisor: RFD4-Proteina generation in shards of 25 (seed = shard id, shards 8..), W concurrent workers (state/gen_workers),
watchdog (stall -> kill+restart, max 3 retries -> FAILED), 4-vs-8 worker throughput test, hard stop at T+26 h, resumable (GEN_DONE markers)."""
import glob, os, signal, subprocess, sys, time, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from big_common import *
B = RUN + "/gen"; PER = 25; S0 = 8
SPEC_SRC = "<DATA_ROOT>/pd/runs/2026-11-20_N624_pipeline/armB_rfd4/spec.yaml"
RFD4 = "<DATA_ROOT>/miniforge3/envs/rfd4/bin/rfd4-generate"; TOOL = "<DATA_ROOT>/pd/tools/rfd4_proteina"
PYM = "<DATA_ROOT>/miniforge3/envs/mpnn/bin/python"; CONV = "<DATA_ROOT>/protein-design/scripts/design/rfd4_to_mpnn_input.py"
STALL_S = 15 * 60
ENV = dict(os.environ, HF_HOME="<DATA_ROOT>/hf_cache", HF_ENDPOINT="https://hf-mirror.com",
           DATA_PATH="<DATA_ROOT>/pd/weights/rfd4_proteina/data_path", CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="8")

def ncif(k): return len(glob.glob(f"{B}/shard{k}/out/inference_samples/*/*_generated.cif"))
def total_cifs(): return sum(ncif(k) for k in range(S0, S0 + 400) if os.path.isdir(f"{B}/shard{k}"))
def gpu():
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"], capture_output=True, text=True)
    return r.stdout.strip().replace("\n", " | ")
def launch(k):
    d = f"{B}/shard{k}"; shutil.rmtree(d + "/out", ignore_errors=True); os.makedirs(d, exist_ok=True)
    cmd = ["flock", "-s", "<DATA_ROOT>/tmp/gpu.lock", "taskset", "-c", "0-47,96-143", RFD4, f"inputs={B}/spec.yaml", f"num_replicates={PER}",
           "batch_size=5", f"seed={k}", f"out_dir={d}/out", "compile_lengths=null", "~metrics"]
    return subprocess.Popen(cmd, cwd=TOOL, env=ENV, stdout=open(d + "/rfd4.log", "a"), stderr=subprocess.STDOUT, start_new_session=True)
def finish(k):
    d = f"{B}/shard{k}"
    subprocess.run([PYM, "-I", CONV, d + "/out/inference_samples", d + "/complexes"], stdout=subprocess.DEVNULL, stderr=open(d + "/conv.log", "w"))
    n = len(glob.glob(d + "/complexes/*.pdb"))
    if n > 0:
        open(d + "/GEN_DONE", "w").write(str(int(time.time()))); log("gen", f"shard{k} done: {ncif(k)} cif, {n} complexes (invalid/empty {PER-n})")
    return n > 0

def main():
    os.makedirs(B, exist_ok=True); t0()
    if not os.path.exists(B + "/spec.yaml"): shutil.copy(SPEC_SRC, B + "/spec.yaml")
    for n, v in (("gen_workers", 4), ("gen_nshards", 168)):
        if not os.path.exists(f"{STATE}/{n}"): open(f"{STATE}/{n}", "w").write(str(v))
    run = {}; tries = {}; last = {}; lastrep = 0; lastcap = 0
    exp = {"phase": 1, "start": time.time()}   # phase 1: 4 workers, phase 2: 8 workers, phase 3: decided
    log("gen", f"supervisor start, free disk {free_gb():.0f} GB, workers {read_int('gen_workers',4)}")
    while True:
        h = elapsed_h(); W = read_int("gen_workers", 4); NS = read_int("gen_nshards", 168)
        for k in list(run):   # watchdog / completion
            p = run[k]; c = ncif(k); now = time.time()
            if c != last[k][0]: last[k] = (c, now)
            rc = p.poll()
            if rc is None:
                if now - last[k][1] > STALL_S + (600 if c == 0 else 0):
                    log("gen", f"shard{k} STALLED ({c} cifs, no progress {int(now-last[k][1])} s), kill+retry {tries.get(k,0)+1}")
                    os.killpg(p.pid, signal.SIGKILL); p.wait(); del run[k]; tries[k] = tries.get(k, 0) + 1
                    if tries[k] > 3: open(f"{B}/shard{k}/FAILED", "w").write("stalled"); log("gen", f"shard{k} FAILED")
                continue
            del run[k]
            if rc == 0 and finish(k): continue
            tries[k] = tries.get(k, 0) + 1; log("gen", f"shard{k} exit {rc}, retry {tries[k]}")
            if tries[k] > 3: open(f"{B}/shard{k}/FAILED", "w").write(f"rc{rc}")
        stop = stop_requested() or h >= HOURS_GEN or not disk_ok()
        if not stop:
            while len(run) < W:
                k = next((j for j in range(S0, NS) if j not in run and not os.path.exists(f"{B}/shard{j}/GEN_DONE")
                          and not os.path.exists(f"{B}/shard{j}/FAILED") and tries.get(j, 0) <= 3), None)
                if k is None: break
                run[k] = launch(k); last[k] = (0, time.time()); log("gen", f"shard{k} launched (try {tries.get(k,0)+1}, running {len(run)})")
            if not run: log("gen", "all planned shards done"); break
        elif not run: log("gen", "generation stopped (deadline/STOP/disk), all workers finished"); break
        now = time.time(); tc = total_cifs()
        # 4-vs-8 experiment: rate measured min 5-20 at 4 workers, then min 10-25 after switching to 8
        if exp["phase"] == 1:
            if "m4" not in exp and now - exp["start"] > 300: exp["m4"] = (tc, now)
            if now - exp["start"] > 1200:
                exp["r4"] = (tc - exp["m4"][0]) / ((now - exp["m4"][1]) / 3600)
                open(STATE + "/gen_workers", "w").write("8"); exp.update(phase=2, start=now)
                log("gen", f"EXPERIMENT 4 workers: {exp['r4']:.0f} backbones/h (min 5-20); gpu {gpu()} -> trying 8 workers")
        elif exp["phase"] == 2:
            if "m8" not in exp and now - exp["start"] > 600: exp["m8"] = (tc, now)
            if now - exp["start"] > 1500:
                r8 = (tc - exp["m8"][0]) / ((now - exp["m8"][1]) / 3600); keep = 8 if r8 > exp["r4"] * 1.1 else 4
                open(STATE + "/gen_workers", "w").write(str(keep)); exp["phase"] = 3
                log("gen", f"EXPERIMENT RESULT: 4 workers {exp['r4']:.0f}/h vs 8 workers {r8:.0f}/h (min 10-25 after switch); gpu {gpu()} -> keep {keep}")
        if now - lastcap > 1800 and h > 1.5:   # raise planned count if faster than planned (max 8000 = 320 shards)
            lastcap = now; proj = total_cifs() / h * HOURS_GEN
            ns = min(328, max(NS, S0 + int(proj / PER))) if proj > (NS - S0) * PER * 1.05 else NS
            if ns != NS: open(STATE + "/gen_nshards", "w").write(str(ns)); log("gen", f"projected {proj:.0f} by T+26h; raising nshards {NS} -> {ns}")
        if now - lastrep > 120:
            lastrep = now; done = sum(os.path.exists(f"{B}/shard{j}/GEN_DONE") for j in range(S0, NS))
            rate = tc / max(h, 1e-6); eta = ((NS - S0) * PER - tc) / max(rate, 1)
            log("gen", f"progress shards {done}/{NS-S0} done, {len(run)} running (W={W}); backbones {tc}/{(NS-S0)*PER}; {rate:.0f}/h; ETA {max(0,eta):.1f} h (cap T+26h, now T+{h:.2f}h); gpu {gpu()}; free {free_gb():.0f} GB")
        time.sleep(20)
if __name__ == "__main__":
    main(); open(STATE + "/gen.finished", "w").write(utc())
