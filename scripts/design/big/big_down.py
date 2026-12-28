"""Stages C-F on filter survivors, in batches (>=20 survivors, or the remainder once generation+filter are finished).
Per batch: C ProteinMPNN (settings re-read from mpnn_best.json at batch start, C/P bias enforced + hard-checked) -> D AF3 refold (one predictor)
-> E tmol FastRelax (cartesian, 2 repeats) immediately -> F backbone checks + dryrun_table.py table (gates 0.8/0.7, N624 contact/energy/buried,
fold proxies, binder RMSD to design, ipSAE) -> rows appended to master_table.tsv (one row per sequence, incl. failed ones with status).
Per-step done markers in down/batchNNN/, watchdog per step (3 retries), scratch cleaned after the batch.
Env for smoke: BIG_OUT, BIG_BATCH_MIN, BIG_MAXDES (limit designs per batch), BIG_NSEQ (override), BIG_ONESHOT."""
import csv, glob, json, os, shutil, subprocess, sys, time, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from big_common import *
OUTD = os.environ.get("BIG_OUT", RUN); D = OUTD + "/down"
H = "<DATA_ROOT>/protein-design"; S = H + "/scripts/design"; M = "<DATA_ROOT>/miniforge3/envs"
PYM = M + "/mpnn/bin/python"; PYR = M + "/rfd4/bin/python"
TS = ["taskset", "-c", "0-47,96-143"]; GL = ["flock", "-s", "<DATA_ROOT>/tmp/gpu.lock"]
MSA = "<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3_msa_cache/msa_full/msa_full_data.json"
WTS = "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/"
BATCH_MIN = int(os.environ.get("BIG_BATCH_MIN", 20)); MAXDES = int(os.environ.get("BIG_MAXDES", 0))
DEFAULT = dict(model="vanilla", temperature=0.2, num_seqs=16, bias_AA="C:-100,P:-100,A:-0.5", notes="defaults (mpnn_best.json not present)")
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="2")

def run(cmds, tag, bd, timeout, stall_file=None, workers=0):
    """Run commands (pool of `workers` or all at once); kill on timeout. True if all rc==0."""
    pend = list(cmds); live = []; ok = True; t = time.time()
    while pend or live:
        while pend and (not workers or len(live) < workers):
            live.append(subprocess.Popen(pend.pop(0), cwd=H, env=ENV, stdout=open(f"{bd}/_{tag}.log", "a"), stderr=subprocess.STDOUT, start_new_session=True))
        for p in list(live):
            if p.poll() is not None: ok &= p.returncode == 0; live.remove(p)
        if time.time() - t > timeout:
            for p in live: os.killpg(p.pid, 9)
            log("down", f"{os.path.basename(bd)} {tag} TIMEOUT {timeout} s"); return False
        time.sleep(3)
    return ok
def rd(p): return list(csv.DictReader(open(p), delimiter="\t"))
def wr(p, rows, keys=None):
    keys = keys or list(rows[0])
    with open(p, "w") as f:
        w = csv.DictWriter(f, keys, delimiter="\t", extrasaction="ignore"); w.writeheader(); w.writerows(rows)

def settings():
    s = dict(DEFAULT)
    try: s.update(json.load(open(MPNN_BEST)))
    except (OSError, ValueError) as exc: log("down", f"ignoring unreadable MPNN_BEST {MPNN_BEST}: {exc}")
    if os.environ.get("BIG_NSEQ"): s["num_seqs"] = int(os.environ["BIG_NSEQ"])
    bias = {kv.split(":")[0]: kv.split(":")[1] for kv in str(s["bias_AA"]).split(",") if ":" in kv}
    bias["C"] = "-100"; bias["P"] = "-100"      # mandatory
    s["bias_AA"] = ",".join(f"{k}:{v}" for k, v in bias.items()); return s
def model_args(m):
    m = str(m).lower()
    if m in ("vanilla", "protein_mpnn", "proteinmpnn"): return ["--model_type", "protein_mpnn", "--checkpoint_protein_mpnn", WTS + "proteinmpnn_v_48_020.pt"]
    if m.startswith("soluble"): return ["--model_type", "soluble_mpnn", "--checkpoint_soluble_mpnn", WTS + "solublempnn_v_48_020.pt"]
    if m.startswith("ligand"): return ["--model_type", "ligand_mpnn", "--checkpoint_ligand_mpnn", WTS + "ligandmpnn_v_32_010_25.pt"]
    if m.endswith(".pt"):
        key = "soluble" if "soluble" in m else "ligand" if "ligand" in m else "protein"
        return ["--model_type", key + "_mpnn", f"--checkpoint_{key}_mpnn", m if m.startswith("/") else WTS + m]
    return ["--model_type", "protein_mpnn", "--checkpoint_protein_mpnn", WTS + "proteinmpnn_v_48_020.pt"]

def step_mpnn(b, bd, des, st):
    cmds = []
    for d in des:
        L = sum(1 for l in open(f"{bd}/cx/{d}.pdb") if l.startswith("ATOM") and l[12:16].strip() == "CA" and l[21] == "B")
        red = " ".join(f"B{i}" for i in range(1, L + 1))
        cmds.append(["bash", "-c", 'cd <DATA_ROOT>/pd/tools/LigandMPNN && exec "$@"', "_"] + GL + TS + [PYM, "run.py"] + model_args(st["model"]) + [
            "--seed", str(zlib.crc32(d.encode()) % 100000), "--pdb_path", f"{bd}/cx/{d}.pdb", "--out_folder", f"{bd}/mpnn/{d}", "--redesigned_residues", red,
            "--bias_AA", st["bias_AA"], "--number_of_batches", str(st["num_seqs"]), "--batch_size", "1", "--temperature", str(st["temperature"])])
    if not run(cmds, "mpnn", bd, 30 * 60, workers=6): return False
    r = subprocess.run([PYM, "-I", f"{S}/collect_mpnn.py", "RFD4", bd, f"{bd}/cx", f"{bd}/designs_raw.tsv"] + des, capture_output=True, text=True)
    return os.path.exists(f"{bd}/designs_raw.tsv")

def step_af3(b, bd):
    os.makedirs(bd + "/af3_in", exist_ok=True)
    if not glob.glob(bd + "/af3_in/*.json"):
        subprocess.run([PYM, f"{S}/make_af3_inputs.py", bd + "/designs.tsv", MSA, bd + "/af3_in", "1"], check=True)
    n = len(glob.glob(bd + "/af3_in/*.json"))
    for attempt in range(3):   # resumable script: finished designs skipped; stall watchdog = no new summary for 15 min
        p = subprocess.Popen(["bash", f"{S}/run_af3_parallel.sh", bd + "/af3_in", bd + "/af3_out", os.environ.get("BIG_AF3_W", "2")], cwd=H, env=ENV,
                             stdout=open(bd + "/_af3.log", "a"), stderr=subprocess.STDOUT, start_new_session=True)
        last = (-1, time.time())
        while p.poll() is None:
            c = len(glob.glob(bd + "/af3_out/*/*_summary_confidences.json"))
            if c != last[0]: last = (c, time.time())
            if c >= n:   # the script's monitor loop can outlive the workers (its pgrep also matches other runs' af3_out): stop it ourselves
                time.sleep(5); os.killpg(p.pid, 9); break
            if time.time() - last[1] > 20 * 60 + (600 if c == 0 else 0):
                log("down", f"{os.path.basename(bd)} AF3 stalled at {c}/{n}, kill+retry {attempt+1}"); os.killpg(p.pid, 9)
                subprocess.run(["pkill", "-u", os.environ.get("USER", "<USER>"), "-f", f"[r]un_alphafold.py.*{bd}/af3_out"]); break
            time.sleep(15)
        if len(glob.glob(bd + "/af3_out/*/*_summary_confidences.json")) >= n: return True
    return False

def step_relax(b, bd):
    fs = sorted(glob.glob(bd + "/refold_pdb/*.pdb")); os.makedirs(bd + "/relaxed", exist_ok=True); os.makedirs(bd + "/relax_tsv", exist_ok=True)
    for attempt in range(3):
        todo = [f for f in fs if not os.path.exists(f"{bd}/relaxed/{os.path.basename(f)}")]
        for f in glob.glob(bd + "/relaxed/*_fast.pdb"):
            os.replace(f, f.replace("_fast.pdb", ".pdb"))
        todo = [f for f in fs if not os.path.exists(f"{bd}/relaxed/{os.path.basename(f)}")]
        if not todo: break
        ch = [todo[i:i + 4] for i in range(0, len(todo), 4)]
        cmds = [["bash", "-c", 'cd <DATA_ROOT>/tmp && exec "$@"', "_"] + GL + TS + [PYR, f"{S}/tmol_n624_energy_safe.py", "--mode", "fast", "--out",
                f"{bd}/relax_tsv/c{attempt}_{i}.tsv", "--write-dir", bd + "/relaxed"] + c for i, c in enumerate(ch)]
        run(cmds, "relax", bd, 25 * 60 + 400 * len(ch) // 14, workers=int(os.environ.get("BIG_RELAX_W", 14)))
    for f in glob.glob(bd + "/relaxed/*_fast.pdb"): os.replace(f, f.replace("_fast.pdb", ".pdb"))
    rows = {}
    for t in sorted(glob.glob(bd + "/relax_tsv/*.tsv")):
        for r in rd(t): rows[r["design"]] = r
    if rows: wr(bd + "/tmol_relaxed.tsv", list(rows.values()))
    return bool(rows)

def batch(bnum, des, src):
    b = f"batch{bnum:03d}"; bd = f"{D}/{b}"; os.makedirs(bd + "/cx", exist_ok=True); t = time.time()
    if not os.path.exists(bd + "/settings.json"):
        json.dump(settings(), open(bd + "/settings.json", "w")); open(bd + "/designs.list", "w").write("\n".join(des) + "\n")
    st = json.load(open(bd + "/settings.json")); des = open(bd + "/designs.list").read().split()
    log("down", f"{b} start: {len(des)} backbones; MPNN settings model={st['model']} T={st['temperature']} n={st['num_seqs']} bias={st['bias_AA']} notes={st.get('notes','')}")
    for d in des: shutil.copy(f"{src}/{d}.pdb", f"{bd}/cx/{d}.pdb")
    def mark(n): return f"{bd}/.done_{n}"
    if not os.path.exists(mark("mpnn")):
        if not step_mpnn(b, bd, des, st): return "mpnn"
        raw = rd(bd + "/designs_raw.tsv"); bad = [r for r in raw if set(r["sequence"]) & set("CP")]
        if bad: log("down", f"{b} HARD CHECK: {len(bad)} sequences with C/P dropped")
        good = [r for r in raw if r not in bad]; wr(bd + "/designs.tsv", good); wr(bd + "/designs_cp_violation.tsv", bad) if bad else None
        log("down", f"{b} MPNN done: {len(good)} sequences kept (C/P = 0 verified), {time.time()-t:.0f} s"); open(mark("mpnn"), "w").write(utc())
    designs = rd(bd + "/designs.tsv"); n = len(designs)
    if not os.path.exists(mark("af3")):
        if not step_af3(b, bd): log("down", f"{b} AF3 incomplete, continuing with finished designs")
        log("down", f"{b} AF3 done: {len(glob.glob(bd+'/af3_out/*/*_summary_confidences.json'))}/{n}, {time.time()-t:.0f} s"); open(mark("af3"), "w").write(utc())
    if not os.path.exists(mark("convert")):
        have = [r for r in designs if os.path.exists(f"{bd}/af3_out/{r['design_id']}/{r['design_id']}_model.cif")]
        wr(bd + "/designs_af3ok.tsv", have or designs[:0], list(designs[0]))
        subprocess.run([PYM, f"{S}/score_af3.py", bd + "/designs_af3ok.tsv", bd + "/af3_out", bd + "/af3_scores.tsv", "8"], stdout=open(bd + "/_score.log", "w"), stderr=subprocess.STDOUT, cwd=H)
        subprocess.run([PYM, f"{S}/dryrun_table.py", "convert", "--designs", bd + "/designs_af3ok.tsv", "--af3-dir", bd + "/af3_out", "--refold-dir", bd + "/refold_pdb"],
                       stdout=open(bd + "/_convert.log", "w"), stderr=subprocess.STDOUT, cwd=H)
        open(mark("convert"), "w").write(utc())
    if not os.path.exists(mark("relax")):   # E: relax IMMEDIATELY after refold, before any filter
        if not step_relax(b, bd): return "relax"
        log("down", f"{b} relax done: {len(glob.glob(bd+'/relaxed/*.pdb'))} relaxed, {time.time()-t:.0f} s"); open(mark("relax"), "w").write(utc())
    # F: filter on relaxed
    sc = {r["design_id"]: r for r in rd(bd + "/af3_scores.tsv")} if os.path.exists(bd + "/af3_scores.tsv") else {}
    tm = {r["design"] for r in rd(bd + "/tmol_relaxed.tsv")} if os.path.exists(bd + "/tmol_relaxed.tsv") else set()
    ok, stub = [], []
    for r in designs:
        i = r["design_id"]
        status = ("ok" if i in sc and not sc[i].get("error") and os.path.exists(f"{bd}/relaxed/{i}.pdb") and i in tm else
                  "af3_missing" if not os.path.exists(f"{bd}/af3_out/{i}/{i}_model.cif") else "af3_score_error" if i in sc and sc[i].get("error") else "relax_failed")
        (ok if status == "ok" else stub).append((r, status))
    if ok:
        wr(bd + "/designs_ok.tsv", [r for r, _ in ok], list(designs[0]))
        subprocess.run([PYR, f"{S}/backbone_checks.py", bd + "/backbone_checks.tsv", "8"] + [f"{bd}/relaxed/{r['design_id']}.pdb" for r, _ in ok], stdout=open(bd + "/_bb.log", "w"), stderr=subprocess.STDOUT, cwd=H)
        subprocess.run(TS + [PYR, f"{S}/dryrun_table.py", "table", "--designs", bd + "/designs_ok.tsv", "--af3-scores", bd + "/af3_scores.tsv", "--tmol", bd + "/tmol_relaxed.tsv",
                       "--checks", bd + "/backbone_checks.tsv", "--refold-dir", bd + "/refold_pdb", "--relaxed-dir", bd + "/relaxed", "--out", bd + "/table.tsv", "--seed", "0"],
                       stdout=open(bd + "/_table.log", "w"), stderr=subprocess.STDOUT, cwd=H)
    rows = rd(bd + "/table.tsv") if os.path.exists(bd + "/table.tsv") else []
    extra = dict(batch=b, mpnn_model=st["model"], mpnn_T=st["temperature"], mpnn_bias=st["bias_AA"])
    for r in rows: r.update(extra, status="ok")
    for r, s_ in stub: rows.append(dict(extra, design_id=r["design_id"], source_design=os.path.basename(r["design_struct"])[:-4], length=r["length"], sequence=r["sequence"], status=s_))
    mt = OUTD + "/master_table.tsv"; keys = None
    if os.path.exists(mt) and os.path.getsize(mt): keys = open(mt).readline().rstrip("\n").split("\t")
    else: keys = list(rows[0]) + [k for k in extra if k not in rows[0]] + ["status"] if rows and "ptm" in rows[0] else None
    if keys is None: keys = ["design_id", "source_design", "length", "sequence", "batch", "mpnn_model", "mpnn_T", "mpnn_bias", "status"]
    new = not os.path.exists(mt) or os.path.getsize(mt) == 0
    with open(mt, "a") as f:
        w = csv.DictWriter(f, keys, delimiter="\t", extrasaction="ignore", restval=""); 
        if new: w.writeheader()
        w.writerows(rows)
    npass = sum(1 for r in rows if r.get("both_pass_0.7") == "1"); np8 = sum(1 for r in rows if r.get("both_pass_0.8") == "1")
    log("down", f"{b} DONE: {n} sequences, {len(ok)} complete, {len(stub)} failed ({sorted({s_ for _, s_ in stub})}); both_pass@0.7 {npass}, @0.8 {np8}; wall {time.time()-t:.0f} s")
    for sub in ("af3_in", "af3_in.shards", "mpnn", "relax_tsv"): shutil.rmtree(f"{bd}/{sub}", ignore_errors=True)
    shutil.rmtree(bd + "/af3_out.shards", ignore_errors=True)
    for f in glob.glob(bd + "/af3_out/*/*"):   # keep summary/confidence jsons, drop bulk
        if not f.endswith("summary_confidences.json"):
            os.remove(f) if os.path.isfile(f) else shutil.rmtree(f, ignore_errors=True)
    open(bd + "/DONE", "w").write(utc()); return None

def main():
    os.makedirs(D, exist_ok=True); t0(); tries = {}; lastrep = 0
    sv = OUTD + "/survivors"; log("down", f"start, batch min {BATCH_MIN}, out {OUTD}")
    while True:
        # resume an unfinished batch first, else form a new one
        started = sorted(glob.glob(D + "/batch[0-9]*")); unfinished = [p for p in started if not os.path.exists(p + "/DONE") and not os.path.exists(p + "/FAILED")]
        used = set(x for p in started for x in open(p + "/designs.list").read().split()) if started else set()
        allv = [l.split("\t")[0] for l in open(OUTD + "/survivors.tsv")] if os.path.exists(OUTD + "/survivors.tsv") else []
        avail = [d for d in allv if d not in used]
        fin = os.path.exists(STATE + "/filter.finished") or os.environ.get("BIG_ONESHOT")
        h = elapsed_h(); late = h > HOURS_ALL - 1.0
        job = None
        if unfinished: job = (int(unfinished[0][-3:]), None)
        elif avail and (len(avail) >= BATCH_MIN or fin) and not late and disk_ok() and not stop_requested():
            sel = avail[:MAXDES] if MAXDES else avail[:max(BATCH_MIN, min(len(avail), 60))]
            job = (len(started), sel)
        if job:
            bnum, sel = job; bd = f"{D}/batch{bnum:03d}"
            if sel: os.makedirs(bd, exist_ok=True); open(bd + "/designs.list", "w").write("\n".join(sel) + "\n")
            err = batch(bnum, sel or open(bd + "/designs.list").read().split(), sv)
            if err: tries[bnum] = tries.get(bnum, 0) + 1; log("down", f"batch{bnum:03d} failed at {err}, try {tries[bnum]}"); (tries[bnum] >= 3 and open(bd + "/FAILED", "w").write(err))
            continue
        if (fin and not avail) or (late and not unfinished) or (stop_requested() and not unfinished):
            break
        time.sleep(30)
        if time.time() - lastrep > 300:
            lastrep = time.time(); log("down", f"waiting: {len(avail)} unbatched survivors (batch min {BATCH_MIN}), {len(started)} batches so far, T+{h:.1f} h")
    log("down", "finished")
    if not os.environ.get("BIG_ONESHOT"): open(STATE + "/down.finished", "w").write(utc())
if __name__ == "__main__": main()
