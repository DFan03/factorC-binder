"""Negative-control binders: keep the fold + non-interface sequence of each pick, redesign the interface with ProteinMPNN (binder alone).
[SUGGESTION] every method choice below is a suggestion for human review (see docs/tool_dossiers/ligandmpnn_options_used.md).
Only the fold is judged (AF3 monomer, single-sequence); binding is assumed absent, so there is NO target-complex prediction and no binding criterion.
Stages (python make_controls.py <stage> --run DIR [--picks A,B] [--n 16] [--omit_hot WFYM] [--pass_name first|second]); all in env mpnn, on the work server:
  prep     interface (relaxed complex, heavy atom <= 5.0 A), binder-only PDB, omit json   -> DIR/prep/
  mpnn     LigandMPNN run.py (protein_mpnn, T=0.1, seed=crc32(name)), parallel over picks -> DIR/mpnn/, DIR/candidates.tsv (hard checks)
  af3in    AF3 monomer jsons (single chain B, single-sequence MSA), candidates + parents  -> DIR/af3_mono_in
  score    monomer pLDDT, pTM, CA RMSD to parent relaxed binder and to parent AF3 monomer -> DIR/candidates_scored.tsv, parents_ref.tsv
  weak     print comma-separated picks without any fold-ok candidate in DIR (input of the second pass)
  select   [--second DIR2] per pick choose ctl / ctl2 -> DIR/controls.tsv, controls_all_candidates.tsv, controls.fasta
AF3 itself runs via run_af3_parallel.sh (see run_make_controls.sh)."""
import argparse, csv, json, os, re, subprocess, sys, time, zlib
from concurrent.futures import ThreadPoolExecutor

H = "<DATA_ROOT>/protein-design"; S = H + "/scripts/design"
PYM = "<DATA_ROOT>/miniforge3/envs/mpnn/bin/python"
MPNN = "<DATA_ROOT>/pd/tools/LigandMPNN"
WT = "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/proteinmpnn_v_48_020.pt"
RELAXED = "<DATA_ROOT>/pd/runs/2026-11-20_N624_big/down/{batch}/relaxed/{design_id}.pdb"
PICKS = H + "/results/N624_big/picks/picks.tsv"
CUT = 5.0                       # [SUGGESTION] interface = binder heavy atom <= 5.0 A from target (= PyMOL 'bif')
TEMP = 0.1                      # [SUGGESTION]
FOLD_PLDDT, FOLD_RMSD = 80.0, 2.0     # [SUGGESTION] fold OK: pLDDT >= 80 AND CA RMSD to the parent RELAXED binder <= 2.0 A (status uses relaxed ref)
AA = set("ACDEFGHIKLMNPQRSTVWY")
PASS_TAG = dict(first="", second="p2")


def log(run, msg):
    os.makedirs(H + "/logs", exist_ok=True)
    with open(f"{H}/logs/make_controls_{os.path.basename(run.rstrip('/'))}.log", "a") as f:
        f.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}\n")


def rd(p): return list(csv.DictReader(open(p), delimiter="\t"))


def wr(p, rows, keys=None):
    keys = keys or list(dict.fromkeys(k for r in rows for k in r))
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, keys, delimiter="\t", extrasaction="ignore", restval=""); w.writeheader(); w.writerows(rows)


# ---------------- pure functions (unit-tested) ----------------
def parse_atoms(lines):
    """PDB lines -> {chain: [(resseq, resname, [(x,y,z) heavy atoms])]} in file order."""
    out = {}
    for l in lines:
        if not l.startswith("ATOM") or l[76:78].strip() == "H" or l[12:16].strip().startswith("H"): continue
        res = out.setdefault(l[21], [])
        key = (int(l[22:26]), l[17:20].strip())
        if not res or res[-1][:2] != key: res.append((*key, []))
        res[-1][2].append((float(l[30:38]), float(l[38:46]), float(l[46:54])))
    return out


def interface_positions(chains, cut=CUT, target="A", binder="B"):
    """1-based binder positions with any heavy atom <= cut from any target heavy atom."""
    tgt = [a for r in chains[target] for a in r[2]]; c2 = cut * cut
    return [i for i, r in enumerate(chains[binder], 1)
            if any((a[0] - t[0]) ** 2 + (a[1] - t[1]) ** 2 + (a[2] - t[2]) ** 2 <= c2 for a in r[2] for t in tgt)]


def three2one(n):
    t = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L", LYS="K", MET="M", PHE="F", PRO="P",
             SER="S", THR="T", TRP="W", TYR="Y", VAL="V")
    return t[n]


def check_candidate(parent, cand, iface, forbid_sequon=False, allow_parent_pro=False):
    """Hard checks 1-3 (plus N-X-S/T sequon check when forbid_sequon=True); returns list of violations ([] = pass)."""
    bad = []
    if len(cand) != len(parent): return ["length"]
    if "C" in cand: bad.append("C/P")
    elif "P" in cand and (not allow_parent_pro or any(cand[i - 1] == "P" for i in iface)):
        bad.append("C/P")
    if not set(cand) <= AA: bad.append("non-standard")
    if forbid_sequon:
        c_seq = {m.span() for m in re.finditer(r"N[^P][ST]", cand)}
        p_seq = {m.span() for m in re.finditer(r"N[^P][ST]", parent)} if allow_parent_pro else set()
        if c_seq - p_seq:
            bad.append("N-X-S/T")
    ii = set(iface)
    assert all(cand[i] == parent[i] for i in range(len(parent)) if i + 1 not in ii), "non-interface position changed"
    if any(cand[i - 1] == parent[i - 1] for i in iface): bad.append("interface position unchanged")
    return bad


def fold_ok(c): return c["monomer_pLDDT"] >= FOLD_PLDDT and c["rmsd_to_parent_relaxed"] <= FOLD_RMSD


def status_of(c): return "fold_weak" if not fold_ok(c) else "ok" if c["pass"] == "first" else "ok_relaxed_omit"


def rank_key(c):
    """[SUGGESTION] fold-ok first (first-pass before second-pass), then highest pLDDT, then lowest RMSD to the parent relaxed binder."""
    ok = fold_ok(c)
    return (not ok, ok and c["pass"] != "first", -c["monomer_pLDDT"], c["rmsd_to_parent_relaxed"])


def choose(cands):
    """Sorted candidates (best first); chosen = [0], backup = [1] (distinct sequence)."""
    seen, out = set(), []
    for c in sorted(cands, key=rank_key):
        if c["sequence"] not in seen: seen.add(c["sequence"]); out.append(c)
    return out[:2]


def weak_picks(cands, names):
    """Names (in order) with no fold-ok candidate among cands."""
    return [n for n in names if not any(c["parent_name"] == n and fold_ok(c) for c in cands)]


def identity(s, ps, pos=None):
    """Fraction of identical residues over pos (1-based; None = all)."""
    idx = range(len(ps)) if pos is None else [i - 1 for i in pos]
    return sum(s[i] == ps[i] for i in idx) / len(idx)


# ---------------- stages ----------------
def picks_rows(a):
    rows = rd(getattr(a, "picks_tsv", PICKS))
    if a.picks: rows = [r for r in rows if r["name"] in a.picks.split(",")]
    assert rows, "no picks selected"
    return rows


def sequon_omit(seq, iface):
    """Deterministic per-position AAs to omit when forbid_sequon=True (given P is omitted at iface)."""
    ii = set(iface); out = {}
    for i in iface:
        ex = ""
        if i + 2 <= len(seq) and (i + 2) not in ii and seq[i + 1] in "ST" and ((i + 1) in ii or seq[i] != "P"):
            ex += "N"
        if i - 2 >= 1 and (i - 2) not in ii and seq[i - 3] == "N" and ((i - 1) in ii or seq[i - 2] != "P"):
            ex += "ST"
        out[i] = ex
    return out


def stage_prep(a):
    os.makedirs(a.run + "/prep", exist_ok=True); info = []
    tpl = getattr(a, "relaxed_template", RELAXED)
    for r in picks_rows(a):
        lines = open(tpl.format(**r)).read().splitlines()
        ch = parse_atoms(lines)
        seq = "".join(three2one(x[1]) for x in ch["B"])
        tseq = "".join(three2one(x[1]) for x in ch["A"])
        assert seq == r["sequence"] and len(ch["A"]) >= 63 and "CTTNGT" in tseq, \
            f"{r['name']}: relaxed model != pick sequence / target invalid (len={len(ch['A'])})"
        assert [x[0] for x in ch["B"]] == list(range(1, len(seq) + 1)), "binder numbering not 1..L"
        iface = interface_positions(ch)
        open(f"{a.run}/prep/{r['name']}_B.pdb", "w").write("\n".join(l for l in lines if l.startswith("ATOM") and l[21] == "B") + "\nEND\n")
        sq = sequon_omit(seq, iface) if getattr(a, "forbid_sequon", False) else {}
        om = {f"B{i}": "".join(dict.fromkeys(seq[i - 1] + a.omit_hot + sq.get(i, ""))) for i in iface}
        json.dump(om, open(f"{a.run}/prep/{r['name']}_omit.json", "w"))
        info.append(dict(name=r["name"], n_interface=len(iface), interface_positions=" ".join(map(str, iface))))
        log(a.run, f"prep {r['name']}: L={len(seq)} interface n={len(iface)}")
    wr(a.run + "/prep/interface.tsv", info)


def mpnn_cmd(a, r):
    n = r["name"]; p = f"{a.run}/prep"
    red = " ".join(f"B{i}" for i in next(x for x in rd(p + "/interface.tsv") if x["name"] == n)["interface_positions"].split())
    return ["bash", "-c", f'cd {MPNN} && exec "$@"', "_", "flock", "-s", "<DATA_ROOT>/tmp/gpu.lock", "taskset", "-c", "0-47,96-143", PYM, "run.py",
            "--model_type", "protein_mpnn", "--checkpoint_protein_mpnn", WT, "--seed", str(zlib.crc32(n.encode()) % 100000),
            "--pdb_path", f"{p}/{n}_B.pdb", "--out_folder", f"{a.run}/mpnn/{n}", "--redesigned_residues", red, "--omit_AA", "CP",
            "--omit_AA_per_residue", f"{p}/{n}_omit.json", "--number_of_batches", str(a.n), "--batch_size", "1", "--temperature", str(TEMP)]


def stage_mpnn(a):
    rows = picks_rows(a); env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="2")

    def one(r):
        t = time.time(); p = subprocess.run(mpnn_cmd(a, r), env=env, capture_output=True, text=True)
        dt = time.time() - t; log(a.run, f"mpnn {r['name']} rc={p.returncode} {dt:.1f} s (N={a.n})")
        if p.returncode: log(a.run, p.stderr[-600:])
        return r["name"], dt
    with ThreadPoolExecutor(a.workers) as ex: times = dict(ex.map(one, rows))
    info = {x["name"]: x for x in rd(a.run + "/prep/interface.tsv")}; cands = []
    for r in rows:
        fa = f"{a.run}/mpnn/{r['name']}/seqs/{r['name']}_B.fa"
        seqs = [l.strip() for l in open(fa) if not l.startswith(">")][1:]   # first record = input sequence
        iface = [int(x) for x in info[r["name"]]["interface_positions"].split()]
        for k, s in enumerate(seqs, 1):
            bad = check_candidate(r["sequence"], s, iface, forbid_sequon=getattr(a, "forbid_sequon", False),
                                  allow_parent_pro=getattr(a, "allow_parent_pro", False) and r["name"].startswith("RFD4-"))
            if bad: log(a.run, f"HARD CHECK dropped {r['name']} #{k}: {bad}"); continue
            cands.append(dict(parent_name=r["name"], cand_id=f"{r['name'].lower()}-{PASS_TAG[a.pass_name]}c{k}", **{"pass": a.pass_name}, sequence=s, n_interface=len(iface), interface_positions=info[r["name"]]["interface_positions"],
                              n_changed=sum(x != y for x, y in zip(s, r["sequence"])), mpnn_seconds=round(times[r["name"]], 1)))
    wr(a.run + "/candidates.tsv", cands)
    log(a.run, f"mpnn done: {len(cands)} candidates pass hard checks 1-3; mean {sum(times.values()) / len(times):.1f} s/call")


def stage_af3in(a):
    cands = rd(a.run + "/candidates.tsv"); par = {r["name"]: r for r in picks_rows(a)}
    mono = [(c["cand_id"], c["sequence"]) for c in cands] + [(n.lower() + "-parent", r["sequence"]) for n, r in par.items()]
    os.makedirs(a.run + "/af3_mono_in", exist_ok=True)
    for i, seq in mono:   # single chain B, single-sequence MSA
        json.dump({"name": i, "modelSeeds": [1], "dialect": "alphafold3", "version": 2, "sequences": [
            {"protein": {"id": "B", "sequence": seq, "unpairedMsa": f">query\n{seq}\n", "pairedMsa": "", "templates": []}}]},
            open(f"{a.run}/af3_mono_in/{i}.json", "w"))
    log(a.run, f"af3in: {len(mono)} monomer jsons")


def stage_score(a):
    sys.path.insert(0, S); import numpy as np; import score_af3 as sa

    def rmsd(P, Q):
        R, pc, qc = sa.kabsch(P, Q); return float(np.sqrt((((P - pc) @ R + qc - Q) ** 2).sum(1).mean()))

    def mono(i):
        d = f"{a.run}/af3_mono_out/{i}"
        if not os.path.exists(f"{d}/{i}_summary_confidences.json"): return None
        s = json.load(open(f"{d}/{i}_summary_confidences.json")); c = json.load(open(f"{d}/{i}_confidences.json"))
        ca = np.array([x["CA"].coord for x in sa.load(f"{d}/{i}_model.cif")["B"] if x.id[0] == " "])
        return dict(monomer_pLDDT=float(np.mean(c["atom_plddts"])), monomer_pTM=s["ptm"], ca=ca)
    out, prows, cands = [], [], rd(a.run + "/candidates.tsv")
    tpl = getattr(a, "relaxed_template", RELAXED)
    for r in picks_rows(a):
        n = r["name"]; ref = np.array([x["CA"].coord for x in sa.load(tpl.format(**r))["B"] if x.id[0] == " "])
        pm = mono(n.lower() + "-parent"); pmca = pm["ca"] if pm else None
        prows.append(dict(parent_name=n, parent_iptm=r["iptm"], parent_ipsae=r["ipsae"], parent_monomer_pLDDT=round(pm["monomer_pLDDT"], 2) if pm else "",
                          parent_monomer_pTM=pm["monomer_pTM"] if pm else "", parent_af3mono_rmsd_to_relaxed=round(rmsd(pmca, ref), 3) if pm else ""))
        for c in (c for c in cands if c["parent_name"] == n):
            m = mono(c["cand_id"])
            if not m: log(a.run, f"score: missing/failed {c['cand_id']}"); continue
            out.append(dict(c, monomer_pLDDT=round(m["monomer_pLDDT"], 2), monomer_pTM=m["monomer_pTM"], rmsd_to_parent_relaxed=round(rmsd(m["ca"], ref), 3),
                            rmsd_to_parent_af3mono=round(rmsd(m["ca"], pmca), 3) if pm else ""))
    wr(a.run + "/candidates_scored.tsv", out); wr(a.run + "/parents_ref.tsv", prows)
    log(a.run, f"score: {len(out)}/{len(cands)} candidates scored")


FLOATS = ("monomer_pLDDT", "monomer_pTM", "rmsd_to_parent_relaxed")


def load_scored(run):
    return [{**c, **{k: float(c[k]) for k in FLOATS}} for c in rd(run + "/candidates_scored.tsv")]


def stage_weak(a):
    print(",".join(weak_picks(load_scored(a.run), [r["name"] for r in picks_rows(a)])))


def stage_select(a):
    par = {r["name"]: r for r in picks_rows(a)}; pref = {r["parent_name"]: r for r in rd(a.run + "/parents_ref.tsv")}
    cands = load_scored(a.run) + (load_scored(a.second) if a.second else [])
    rows, allc = [], []
    for n, p in par.items():
        pool = [c for c in cands if c["parent_name"] == n]; best = choose(pool); assert best, f"{n}: no scored candidate"
        for k, c in enumerate(best):
            c["selected"] = ("ctl", "ctl2")[k]
            s, ps = c["sequence"], p["sequence"]; ii = [int(x) for x in c["interface_positions"].split()]
            assert not check_candidate(ps, s, ii, forbid_sequon=getattr(a, "forbid_sequon", False),
                                       allow_parent_pro=getattr(a, "allow_parent_pro", False) and n.startswith("RFD4-")), f"{c['cand_id']}: hard check failed"
            rows.append(dict(name=f"{n}-{c['selected']}", parent_name=n, candidate_id=c["cand_id"], sequence=s, n_interface=len(ii), interface_positions=c["interface_positions"],
                             n_changed=sum(x != y for x, y in zip(s, ps)), identity_interface=round(identity(s, ps, ii), 3), identity_overall=round(identity(s, ps), 3),
                             monomer_pLDDT=c["monomer_pLDDT"], monomer_pTM=c["monomer_pTM"], rmsd_to_parent_relaxed=c["rmsd_to_parent_relaxed"],
                             rmsd_to_parent_af3mono=c["rmsd_to_parent_af3mono"], status=status_of(c), **{"pass": c["pass"]},
                             parent_monomer_pLDDT=pref[n]["parent_monomer_pLDDT"], parent_af3mono_rmsd_to_relaxed=pref[n]["parent_af3mono_rmsd_to_relaxed"],
                             parent_iptm=p["iptm"], parent_ipsae=p["ipsae"]))   # parent iptm/ipsae: informational only
        allc += [dict(c, fold_ok=fold_ok(c), status=status_of(c)) for c in pool]
    wr(a.run + "/controls.tsv", rows)
    wr(a.run + "/controls_all_candidates.tsv", allc, "parent_name cand_id pass sequence n_interface interface_positions n_changed monomer_pLDDT monomer_pTM "
       "rmsd_to_parent_relaxed rmsd_to_parent_af3mono fold_ok status selected".split())
    with open(a.run + "/controls.fasta", "w") as f:
        for r in rows:
            if r["name"].endswith("-ctl") and r["status"] != "fold_weak": f.write(f">{r['name']}\n{r['sequence']}\n")
    cnt = {k: sum(r["status"] == k for r in rows if r["name"].endswith("-ctl")) for k in ("ok", "ok_relaxed_omit", "fold_weak")}
    log(a.run, f"select: {len(rows)} rows; chosen status {cnt}")
    print(cnt)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["prep", "mpnn", "af3in", "score", "weak", "select"]); ap.add_argument("--run", required=True)
    ap.add_argument("--picks", default=""); ap.add_argument("--n", type=int, default=16); ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--omit_hot", default="WFYM", help="extra AAs omitted at interface positions [SUGGESTION]; second pass: ''")
    ap.add_argument("--pass_name", choices=list(PASS_TAG), default="first"); ap.add_argument("--second", default="", help="select: run dir of the second pass")
    ap.add_argument("--picks-tsv", default=PICKS, help="path to picks TSV")
    ap.add_argument("--relaxed-template", default=RELAXED, help="relaxed complex PDB path template formatted with row fields")
    ap.add_argument("--forbid-sequon", action="store_true", help="reject candidates containing N-X-S/T (X!=P) sequons")
    ap.add_argument("--allow-parent-pro", action="store_true", help="for RFD4-* pre-MPNN picks only, allow unmodified non-interface parent Pro/sequon")
    a = ap.parse_args(); globals()["stage_" + a.stage](a)


if __name__ == "__main__":
    main()
