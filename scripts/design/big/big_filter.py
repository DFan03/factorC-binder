"""Stage B: filter-first on RAW backbones (no relax), streaming over completed generation shards. Per shard unit:
tmol raw N624 energy + backbone checks -> filter1.py -> filter1b sasa + binder-alone --no-relax -> filter1b merge -> filter_table.tsv (append-only) +
survivors/ (complexes) + survivors.tsv. Done marker per shard; watchdog per stage (timeout, 3 retries -> FAILED).
Env overrides for smoke tests: BIG_GEN, BIG_FILTER, BIG_SHARDS (comma list), BIG_ONESHOT=1."""
import csv, glob, os, shutil, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from big_common import *
GEN = os.environ.get("BIG_GEN", RUN + "/gen"); FIL = os.environ.get("BIG_FILTER", RUN + "/filter")
OUTD = os.environ.get("BIG_OUT", RUN)
NP = int(os.environ.get("BIG_NP", 14)); STAGE_TIMEOUT = 40 * 60
H = "<DATA_ROOT>/protein-design"; S = H + "/scripts/design"; PY = "<DATA_ROOT>/miniforge3/envs/rfd4/bin/python"
TS = ["taskset", "-c", "0-47,96-143"]; GL = ["flock", "-s", "<DATA_ROOT>/tmp/gpu.lock"]
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="2")

def par(cmds, tag):
    """Run commands concurrently; kill all after STAGE_TIMEOUT. Returns True if all rc==0."""
    ps = [subprocess.Popen(c, cwd=H, env=ENV, stdout=open(f"{FIL}/_{tag}.log", "a"), stderr=subprocess.STDOUT, start_new_session=True) for c in cmds]
    t = time.time()
    while any(p.poll() is None for p in ps):
        if time.time() - t > STAGE_TIMEOUT:
            for p in ps:
                if p.poll() is None: os.killpg(p.pid, 9)
            log("filter", f"{tag} TIMEOUT, killed"); return False
        time.sleep(3)
    return all(p.returncode == 0 for p in ps)

def rd(p): return list(csv.DictReader(open(p), delimiter="\t"))
def chunks(l, n): return [l[i::n] for i in range(min(n, len(l)))]

def unit(k, U):
    cx = f"{U}/cx"; os.makedirs(cx, exist_ok=True)
    fs = sorted(glob.glob(f"{GEN}/shard{k}/complexes/binder_*.pdb"))
    for f in fs: shutil.copy(f, f"{cx}/s{k}_{os.path.basename(f)}")
    fl = sorted(glob.glob(cx + "/*.pdb")); parts = chunks(fl, NP); T = f"{U}/armB_rfd4/tmol"; os.makedirs(T, exist_ok=True); os.makedirs(f"{U}/parts", exist_ok=True)
    cmds = [GL + TS + [PY, f"{S}/tmol_n624_energy.py", "--mode", "raw", "--out", f"{U}/parts/raw{i}.tsv"] + p for i, p in enumerate(parts)]
    if not par(cmds, "raw"): return "raw"
    rows = [r for i in range(len(parts)) for r in rd(f"{U}/parts/raw{i}.tsv")]
    with open(T + "/tmol_raw.tsv", "w") as f:
        w = csv.DictWriter(f, list(rows[0]), delimiter="\t"); w.writeheader(); w.writerows(rows)
    if not par([TS + [PY, f"{S}/backbone_checks.py", T + "/backbone_checks.tsv", str(NP)] + fl], "bbchk"): return "bbchk"
    if not par([[PY, f"{S}/filter1.py", U, U + "/filter1.tsv"]], "f1"): return "f1"
    F = U + "/f1b"; os.makedirs(F, exist_ok=True); base = [PY, f"{S}/filter1b.py"]; opt = ["--run-dir", GEN, "--shards", str(k), "--out", F]
    if not par([TS + base + ["sasa", "--nproc", str(NP)] + opt], "sasa"): return "sasa"
    if not par([GL + TS + base + ["binder", "--part", str(i), "--nparts", str(NP), "--no-relax"] + opt for i in range(NP)], "binder"): return "binder"
    if not par([base + ["merge", "--filter1", U + "/filter1.tsv"] + opt], "merge"): return "merge"
    tab = rd(F + "/filter1b_N624.tsv"); fin = OUTD + "/filter_table.tsv"
    for r in tab: r["shard"] = k
    if tab:
        new = not os.path.exists(fin) or os.path.getsize(fin) == 0
        with open(fin, "a") as f:
            w = csv.DictWriter(f, list(tab[0]), delimiter="\t")
            if new: w.writeheader()
            w.writerows(tab)
    sv = OUTD + "/survivors"; os.makedirs(sv, exist_ok=True); npass = 0
    with open(OUTD + "/survivors.tsv", "a") as f:
        for r in tab:
            if int(r["both_pass_1b"]):
                shutil.copy(f"{cx}/{r['design']}.pdb", f"{sv}/{r['design']}.pdb"); f.write(f"{r['design']}\t{k}\t{utc()}\n"); npass += 1
    nen = len(rows); bad = sum(1 for r in rows if r.get("error")); nan = sum(1 for r in tab if r["E_raw_per_res"] in ("nan", ""))
    log("filter", f"shard{k} done: {len(fs)} backbones, tmol rows {nen} (error {bad}), binder-alone NaN {nan}, passed {npass}")
    shutil.rmtree(U + "/parts", ignore_errors=True); shutil.rmtree(cx, ignore_errors=True)
    return None

def main():
    os.makedirs(FIL, exist_ok=True); t0(); tries = {}; lastrep = 0
    log("filter", f"start, NP={NP}, gen={GEN}")
    while True:
        if os.environ.get("BIG_SHARDS"): cand = [int(x) for x in os.environ["BIG_SHARDS"].split(",")]
        else: cand = sorted(int(p.split("shard")[-1].split("/")[0]) for p in glob.glob(GEN + "/shard*/GEN_DONE"))
        todo = [k for k in cand if not os.path.exists(f"{FIL}/shard{k}/DONE") and not os.path.exists(f"{FIL}/shard{k}/FAILED")]
        gen_fin = os.path.exists(STATE + "/gen.finished")
        if todo and disk_ok():
            k = todo[0]; U = f"{FIL}/shard{k}"; os.makedirs(U, exist_ok=True); t = time.time()
            shutil.rmtree(U + "/f1b", ignore_errors=True)
            err = unit(k, U)
            if err is None: open(U + "/DONE", "w").write(utc()); log("filter", f"shard{k} unit time {time.time()-t:.0f} s")
            else:
                tries[k] = tries.get(k, 0) + 1; log("filter", f"shard{k} failed at {err}, try {tries[k]}")
                if tries[k] >= 3: open(U + "/FAILED", "w").write(err)
        elif not todo and (gen_fin or os.environ.get("BIG_ONESHOT")): break
        else: time.sleep(20)
        if time.time() - lastrep > 120:
            lastrep = time.time(); nd = len(glob.glob(FIL + "/shard*/DONE")); ng = len(glob.glob(GEN + "/shard*/GEN_DONE"))
            ns = sum(1 for _ in open(OUTD + "/survivors.tsv")) if os.path.exists(OUTD + "/survivors.tsv") else 0
            log("filter", f"progress {nd}/{ng} generated shards filtered (queue {len(todo)}), survivors {ns} ({100*ns/max(1,25*nd):.1f} %)")
    log("filter", "finished"); 
    if not os.environ.get("BIG_ONESHOT"): open(STATE + "/filter.finished", "w").write(utc())
if __name__ == "__main__": main()
