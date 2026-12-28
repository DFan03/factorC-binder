"""Annealed Metropolis hallucination & multistate directed-evolution loop (no gradients).
Supports:
  1. Legacy single-state bare mode (`mode='single'`)
  2. General AFhall 1..N multistate hallucination (`mode='multistate'`, arbitrary entities/weights/seq_vars)
  3. Stage-2C 2-state (Glyco - Bare) interface directed evolution (`mode='multistate_glyco_delta'`)
Resumable via chains/*.json and progress.json; writes steps.jsonl, steps.tsv, proposals.tsv, and best_<state>.cif."""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import shutil
import time

import numpy as np

from . import proposals, scoring, seqtools
from .config import parse_positions_1based, resolve_states, target_sequence
from .glyco import GLYCOFORM_TREES
from .seqtools import assert_hygiene, assert_no_cp, cp_count, sequon_count
from .structure import cif_to_pdb, load_state_structure

STEP_COLS = ["step", "chain", "accepted", "reason", "temperature", "n_mut", "mutations", "sequence", "loss", "loss_cur", "delta", "p_accept", "u",
             "plddt", "ptm", "iptm", "ipsae", "ipae", "i_con", "n624_dmin", "gate_frac", "sd_plddt", "sd_iptm", "sd_ipsae", "sd_loss", "n_proposals",
             "n_blocked", "n_gate_reject", "t_step_s"]
PROP_COLS = ["step", "chain", "k", "status", "mutations", "sequence", "loss", "loss_sd", "gate_frac", "gate_contact_frac", "gate_interface_frac",
             "n624_dmin", "plddt", "iptm", "ipsae", "ipae"]


def _fmt(v):
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return ""
        return f"{v:.4f}"
    return str(v)


class Logger:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(path, "a", buffering=1, encoding="utf-8")

    def __call__(self, msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}Z {msg}"  # UTC
        print(line, flush=True)
        self.fh.write(line + "\n")


def _append(path, cols, rows):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        if new:
            w.writerow(cols)
        for r in rows:
            w.writerow([_fmt(r.get(c, "")) for c in cols])


def _append_jsonl(path, records):
    with open(path, "a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, default=str) + "\n")


def _write_json(path, obj):
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, default=str)
    os.replace(tmp, path)


class Chain:
    def __init__(self, idx, name):
        self.idx, self.name = idx, name
        self.seq = self.struct = None
        self.seq_vars = {}
        self.structs = {}
        self.loss_sum = 0.0
        self.n_eval = 0
        self.terms = {}
        self.state_aggs = {}
        self.interface_idx, self.plddt_res = [], []
        self.history = []  # accepted states: dict(step, seq, loss, struct, ...)
        self.best_loss = float("inf")
        self.best_seq = None
        self.best_cifs = {}
        self.core_ref_paths = {}

    @property
    def loss(self):
        return self.loss_sum / self.n_eval

    def to_json(self):
        return {k: v for k, v in self.__dict__.items()}

    @classmethod
    def from_json(cls, d):
        c = cls(d["idx"], d["name"])
        c.__dict__.update(d)
        return c


def _seed(cfg, *key):
    return int(np.random.SeedSequence([cfg["seed"], *key]).generate_state(1)[0] % (2**31 - 1))


def _row_from(res, mut, extra):
    a = res["agg"]
    r = dict(
        mutations=mut, sequence=res["sequence"], loss=a["loss"], loss_sd=a.get("loss_sd", 0.0),
        gate_frac=a.get("gate_frac", 1.0), gate_contact_frac=a.get("gate_contact_frac", 1.0),
        gate_interface_frac=a.get("gate_interface_frac", 1.0), n624_dmin=a.get("n624_dmin", 0.0),
        plddt=a.get("plddt", 0.0), iptm=a.get("iptm", 0.0), ipsae=a.get("ipsae", 0.0), ipae=a.get("ipae", 0.0),
    )
    r.update(extra)
    return r


def start_sequences(cfg, rng):
    forbid_cp = bool(cfg.get("forbid_cp", True))
    forbid_seq = bool(cfg.get("forbid_sequon", True))
    if cfg["seqs"]:
        seqs, ids = list(cfg["seqs"]), None
    elif cfg["seq_file"]:
        rows = list(csv.DictReader(open(cfg["seq_file"], encoding="utf-8"), delimiter="\t"))
        if cfg["seq_ids"]:
            rows = [r for r in rows if r["design_id"] in set(cfg["seq_ids"])]
        seqs, ids = [r["sequence"] for r in rows], [r.get("design_id") for r in rows]
    else:
        seqs = [seqtools.random_sequence(cfg["binder_length"], rng, forbid_sequon=forbid_seq) for _ in range(cfg["n_chains"])]
        ids = None
    for s in seqs:
        assert_hygiene(s, "start sequence", forbid_cp=forbid_cp, forbid_sequon=forbid_seq)
    n = cfg["n_chains"]
    seqs = [seqs[i % len(seqs)] for i in range(n)]
    ids = [ids[i % len(ids)] if ids else f"start{i % len(seqs)}" for i in range(n)]
    return seqs, ids


def start_seq_vars(cfg, rng):
    """Return list of (seq_vars_dict, design_id) per MCMC chain for general AFhall multi-variable runs."""
    forbid_cp = bool(cfg.get("forbid_cp", True))
    forbid_seq = bool(cfg.get("forbid_sequon", True))
    n = cfg["n_chains"]
    if cfg.get("seq_vars"):
        sv = {k: str(v).strip().upper() for k, v in cfg["seq_vars"].items()}
        for k, s in sv.items():
            assert_hygiene(s, f"start seq_vars[{k}]", forbid_cp=forbid_cp, forbid_sequon=forbid_seq)
        return [(dict(sv), f"start{i}") for i in range(n)]
    if cfg.get("seq_lengths"):
        out = []
        for i in range(n):
            sv = {
                k: seqtools.random_sequence(int(length), rng, forbid_sequon=forbid_seq)
                for k, length in cfg["seq_lengths"].items()
            }
            out.append((sv, f"start{i}"))
        return out
    seqs, ids = start_sequences(cfg, rng)
    return [({"binder": s}, did) for s, did in zip(seqs, ids)]


def run(cfg, pool=None, log=None, mpnn=None, tmol_fn=None):
    """Run (or resume) a hallucination / directed-evolution job. Dispatches single vs multistate automatically."""
    if cfg.get("mode", "single") != "single" or cfg.get("states") or cfg.get("seq_vars") or cfg.get("seq_lengths"):
        return run_multistate(cfg, pool=pool, log=log, mpnn=mpnn, tmol_fn=tmol_fn)

    job = cfg["job"] or cfg["name"]
    run_dir = Path(cfg["run_dir"] or Path(cfg["out_root"]) / f"{time.strftime('%Y-%m-%d', time.gmtime())}_chai_hall_{cfg['name']}")
    for sub in ("accepted", "work", "final", "chains"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    log = log or Logger(Path(cfg["log_dir"]) / f"chai_hall_{job}.log")
    json.dump({k: v for k, v in cfg.items()}, open(run_dir / "config.json", "w", encoding="utf-8"), indent=1, default=str)
    target = cfg.get("target_seq") or target_sequence(cfg["target_pdb"], cfg["target_chain"])
    assert target[cfg["site_index"]] == "N", f"site_index {cfg['site_index']} is {target[cfg['site_index']]}, not N"
    spec = scoring.parse_loss(cfg["loss"], cfg["loss_weights"])
    if pool is None:
        from .pool import WorkerPool

        pool = WorkerPool(cfg["workers"], target, cfg, spec)
    if mpnn is None and cfg["mutation_method"] == "mpnn":
        mpnn = proposals.MPNNSampler(cfg["mpnn_dir"], cfg["mpnn_weights"], cfg["mpnn_temp"])
    steps_tsv, props_tsv = run_dir / "steps.tsv", run_dir / "proposals.tsv"
    total = cfg["steps"]
    log(f"START job={job} run_dir={run_dir} target_len={len(target)} chains={cfg['n_chains']} steps={total} B={cfg['proposals_per_step']} "
        f"n_samples={cfg['n_samples']} T0={cfg['T_init']} margin={cfg['margin']} loss={cfg['loss']} w={cfg['loss_weights']}")

    # ---- init or resume
    chains, step0 = [], 0
    state_files = sorted((run_dir / "chains").glob("chain*.json"))
    if state_files:
        chains = [Chain.from_json(json.load(open(f, encoding="utf-8"))) for f in state_files]
        step0 = json.load(open(run_dir / "progress.json", encoding="utf-8"))["step_done"] + 1
        log(f"RESUME at step {step0}")
    else:
        seqs, ids = start_sequences(cfg, np.random.default_rng(cfg["seed"]))
        jobs = [dict(seq=s, n_samples=cfg["n_samples"], seed=_seed(cfg, i, 0, 0), out_dir=str(run_dir / "work" / f"init{i}")) for i, s in enumerate(seqs)]
        for i, (s, res) in enumerate(zip(seqs, pool.run(jobs))):
            if "error" in res:
                raise RuntimeError(f"start sequence scoring failed:\n{res['error']}")
            c = Chain(i, ids[i])
            pen = cfg["gate_penalty"] * (res["agg"]["gate_frac"] < cfg["gate_min_frac"])
            _accept_state(c, res, run_dir, 0, pen, cfg)
            chains.append(c)
            a = res["agg"]
            log(f"INIT chain={i} {ids[i]} len={len(s)} loss={c.loss:.4f} (penalty {pen}) plddt={a['plddt']:.3f} iptm={a['iptm']:.3f} ipsae={a['ipsae']:.3f} "
                f"gate_frac={a['gate_frac']:.2f} n624_dmin={a['n624_dmin']:.2f}" + ("  START FAILS GATE" if pen else ""))
            shutil.rmtree(run_dir / "work" / f"init{i}", ignore_errors=True)
        _save_all(run_dir, chains, -1)

    t_start, n_done0 = time.time(), step0
    for step in range(step0, total):
        t0 = time.time()
        T = seqtools.temperature(step, cfg["T_init"], cfg["half_life"], cfg["temp_schedule"], total, cfg["T_final"])
        n_mut = seqtools.mutation_count(step, total, cfg["mutation_rate"])
        pcfg = dict(cfg, _n_mut=n_mut)
        plan, jobs = {c.idx: [] for c in chains}, []
        for c in chains:
            rng = np.random.default_rng(np.random.SeedSequence([cfg["seed"], c.idx, step, 1]))
            cand = []
            for k in range(cfg["proposals_per_step"]):
                p = proposals.make_proposal(rng, pcfg, c, len(c.seq), mpnn, seed=_seed(cfg, c.idx, step, 10 + k))
                cand.append(p)
            for s in (cfg["force_proposals"] or {}).get(step, []) if c.idx == 0 else []:
                cand.append(dict(seq=s, muts=seqtools.mutation_string(c.seq, s) if len(s) == len(c.seq) else "forced", method="forced", positions=[]))
            seen = {c.seq}
            for k, p in enumerate(cand):
                p["k"] = k
                if cp_count(p["seq"]) or (cfg.get("forbid_sequon", True) and sequon_count(p["seq"])):
                    p["status"] = "BLOCKED"
                    log(f"BLOCKED chain={c.idx} step={step} k={k} {p['muts']} failed Cys/Pro/sequon check; not scored")
                elif p["seq"] in seen:
                    p["status"] = "DUPLICATE"
                else:
                    seen.add(p["seq"])
                    p["status"] = "SCORE"
                    jobs.append(dict(seq=p["seq"], n_samples=cfg["n_samples"], seed=_seed(cfg, c.idx, step, 100 + k),
                                     out_dir=str(run_dir / "work" / f"c{c.idx}_s{step}_p{k}"), chain=c.idx, kind="prop", p=p))
            plan[c.idx] = cand
            if cfg["refresh_every"] and step > 0 and step % cfg["refresh_every"] == 0:
                jobs.append(dict(seq=c.seq, n_samples=cfg["n_samples"], seed=_seed(cfg, c.idx, step, 900), out_dir=str(run_dir / "work" / f"c{c.idx}_s{step}_ref"),
                                 chain=c.idx, kind="refresh", p=None))
        results = pool.run([{k: j[k] for k in ("seq", "n_samples", "seed", "out_dir")} for j in jobs]) if jobs else []
        by_chain = {c.idx: dict(prop=[], refresh=None) for c in chains}
        for j, r in zip(jobs, results):
            if "error" in r:
                log(f"ERROR chain={j['chain']} step={step} {j['kind']}: {r['error'].strip().splitlines()[-1]}")
                continue
            if j["kind"] == "refresh":
                by_chain[j["chain"]]["refresh"] = r
            else:
                by_chain[j["chain"]]["prop"].append((j["p"], r))
        step_rows, prop_rows = [], []
        for c in chains:
            rng = np.random.default_rng(np.random.SeedSequence([cfg["seed"], c.idx, step, 2]))
            ref = by_chain[c.idx]["refresh"]
            if ref is not None:
                pen = cfg["gate_penalty"] * (ref["agg"]["gate_frac"] < cfg["gate_min_frac"])
                old = c.loss
                c.loss_sum += ref["agg"]["loss"] + pen
                c.n_eval += 1
                log(f"REFRESH chain={c.idx} step={step} current loss {old:.4f} -> {c.loss:.4f} (fresh eval {ref['agg']['loss']:.4f}, n_eval={c.n_eval})")
            nb = ng = 0
            gated = []
            for p in plan[c.idx]:
                if p["status"] in ("BLOCKED", "DUPLICATE"):
                    nb += p["status"] == "BLOCKED"
                    prop_rows.append(dict(step=step, chain=c.idx, k=p["k"], status=p["status"], mutations=p["muts"], sequence=p["seq"]))
            for p, r in by_chain[c.idx]["prop"]:
                assert_no_cp(r["sequence"], "scored proposal")
                a = r["agg"]
                ok = a["gate_frac"] >= cfg["gate_min_frac"]
                prop_rows.append(_row_from(r, p["muts"], dict(step=step, chain=c.idx, k=p["k"], status="gate_pass" if ok else "GATE_REJECT")))
                if ok:
                    gated.append((a["loss"], p, r))
                else:
                    ng += 1
                    why = "no N624 side-chain contact" if a["gate_contact_frac"] < cfg["gate_min_frac"] else "Asn not in interface"
                    log(f"GATE-REJECT chain={c.idx} step={step} k={p['k']} {p['muts']} {why} (contact {a['gate_contact_frac']:.2f}, interface "
                        f"{a['gate_interface_frac']:.2f}, n624_dmin {a['n624_dmin']:.2f}) loss={a['loss']:.4f}")
            row = dict(step=step, chain=c.idx, temperature=T, n_mut=n_mut, loss_cur=c.loss, n_proposals=len(plan[c.idx]), n_blocked=nb, n_gate_reject=ng,
                       sequence=c.seq, mutations="none")
            if not gated:
                row.update(accepted=0, reason="no_gate_passing_proposal")
                log(f"REJECTED chain={c.idx} step={step} T={T:.4f} no gate-passing proposal (blocked {nb}, gate-rejected {ng}); loss stays {c.loss:.4f}")
            else:
                gated.sort(key=lambda x: x[0])
                loss_new, p, r = gated[0]
                delta = loss_new - c.loss
                acc, reason, pr, u = seqtools.metropolis_accept(delta, T, cfg["margin"], rng)
                a = r["agg"]
                row.update(accepted=int(acc), reason=reason, delta=delta, p_accept=pr, u=u, loss=loss_new, mutations=p["muts"], plddt=a["plddt"], ptm=a["ptm"],
                           iptm=a["iptm"], ipsae=a["ipsae"], ipae=a["ipae"], i_con=a["i_con"], n624_dmin=a["n624_dmin"], gate_frac=a["gate_frac"],
                           sd_plddt=a["sd_plddt"], sd_iptm=a["sd_iptm"], sd_ipsae=a["sd_ipsae"], sd_loss=a["loss_sd"])
                tag = "ACCEPTED" if acc else "REJECTED"
                log(f"{tag} chain={c.idx} step={step} T={T:.4f} {p['muts']} loss {c.loss:.4f} -> {loss_new:.4f} (delta {delta:+.4f}, margin {cfg['margin']}, "
                    f"p={pr:.3f}, u={u:.3f}, {reason}) plddt={a['plddt']:.3f} iptm={a['iptm']:.3f} ipsae={a['ipsae']:.3f} seed-sd(loss)={a['loss_sd']:.4f}")
                if acc:
                    row["sequence"] = r["sequence"]
                    _accept_state(c, r, run_dir, step, 0.0, cfg)
            row["t_step_s"] = time.time() - t0
            step_rows.append(row)
        for c in chains:
            for d in (run_dir / "work").glob(f"c{c.idx}_s{step}_*"):
                shutil.rmtree(d, ignore_errors=True)
        _append(steps_tsv, STEP_COLS, step_rows)
        _append(props_tsv, PROP_COLS, prop_rows)
        if cfg["tmol_mode"] == "accepted":
            _tmol_accepted(chains, step_rows, step, cfg, log)
        _save_all(run_dir, chains, step)
        done, el = step - n_done0 + 1, time.time() - t_start
        eta = el / done * (total - step - 1)
        log(f"PROGRESS done={step + 1}/{total} best_loss={min(c.loss for c in chains):.4f} step_time={time.time() - t0:.1f}s ETA={eta / 60:.1f}min")

    final_stage(cfg, pool, run_dir, chains, spec, target, log)
    return run_dir


def _run_jobs(pool, jobs, states_cfg):
    """Dispatch multistate jobs to either a WorkerPool (.run) or a ChaiPredictor (.score_multistate)."""
    if not jobs:
        return []
    if hasattr(pool, "run"):
        return pool.run(jobs)
    if hasattr(pool, "score_multistate"):
        out = []
        for j in jobs:
            out.append(
                pool.score_multistate(
                    states_cfg,
                    j.get("seq_vars") or j["seq"],
                    j["n_samples"],
                    j["seed"],
                    j["out_dir"],
                    step=j.get("step", 0),
                    total_steps=j.get("total_steps", 1),
                    core_ref_map=j.get("core_ref_map"),
                    core_positions_0based=j.get("core_positions_0based"),
                )
            )
        return out
    raise TypeError(f"Unsupported pool/predictor object: {type(pool)}")


def _copy_best_cifs(run_dir: Path, rep_cifs: dict[str, str]):
    saved = {}
    for sname, src in rep_cifs.items():
        if src and os.path.exists(src):
            dst_root = run_dir / f"best_{sname}.cif"
            dst_fin = run_dir / "final" / f"best_{sname}.cif"
            shutil.copy2(src, dst_root)
            shutil.copy2(src, dst_fin)
            saved[sname] = str(dst_root)
    return saved


def _accept_multistate(c: Chain, res: dict, run_dir: Path, step: int, penalty: float, cfg: dict):
    forbid_cp = bool(cfg.get("forbid_cp", True))
    forbid_seq = bool(cfg.get("forbid_sequon", True))
    assert_hygiene(res["sequence"], "accepted sequence", forbid_cp=forbid_cp, forbid_sequon=forbid_seq)
    rep_cifs = res.get("rep_cifs") or {}
    saved_cifs = {}
    for sname, src in rep_cifs.items():
        if src and os.path.exists(src):
            dst_cif = run_dir / "accepted" / f"chain{c.idx}_step{step:04d}_{sname}.cif"
            shutil.copy2(src, dst_cif)
            saved_cifs[sname] = str(dst_cif)
    primary_cif = (res.get("cif_paths") or [""])[res.get("rep", 0)]
    pdb = run_dir / "accepted" / f"chain{c.idx}_step{step:04d}.pdb"
    if primary_cif and os.path.exists(primary_cif):
        cif_to_pdb(primary_cif, pdb, keep_glycans=True)
        c.struct = str(pdb)
    elif saved_cifs:
        first_cif = next(iter(saved_cifs.values()))
        cif_to_pdb(first_cif, pdb, keep_glycans=True)
        c.struct = str(pdb)

    c.seq = res["sequence"]
    c.seq_vars = dict(res.get("seq_vars") or {"binder": c.seq})
    c.structs = saved_cifs
    c.terms = res["agg"]
    c.state_aggs = res.get("state_aggs", {})
    c.loss_sum = float(res["agg"]["loss"]) + penalty
    c.n_eval = 1
    c.interface_idx = list(res.get("interface_idx", []))
    c.plddt_res = list(res.get("plddt_res", []))
    if not c.core_ref_paths:
        if cfg.get("core_ref_pdb") and os.path.exists(str(cfg["core_ref_pdb"])):
            c.core_ref_paths = {"default": str(cfg["core_ref_pdb"])}
        else:
            ref_dir = run_dir / "chains" / f"core_ref_c{c.idx}"
            ref_dir.mkdir(parents=True, exist_ok=True)
            for sname, src in saved_cifs.items():
                dst_ref = ref_dir / f"{sname}.cif"
                shutil.copy2(src, dst_ref)
                c.core_ref_paths[sname] = str(dst_ref)

    if c.loss < c.best_loss:
        c.best_loss = c.loss
        c.best_seq = c.seq
        c.best_cifs = _copy_best_cifs(run_dir, saved_cifs)

    c.history.append(dict(
        step=step, seq=c.seq, seq_vars=c.seq_vars, loss=c.loss, J=res["agg"].get("J", -c.loss),
        struct=c.struct, structs=saved_cifs, state_aggs=c.state_aggs,
    ))


def _load_core_ref_map(chain: Chain) -> dict:
    out = {}
    for k, p in (chain.core_ref_paths or {}).items():
        if p and os.path.exists(p):
            out[k] = load_state_structure(p, keep_glycans=False)
    return out


def _propose_for_chain(rng, cfg, chain: Chain, mpnn, seed_val: int):
    """Propose a mutation across single binder or multi-variable AFhall sequence dict."""
    sv = dict(chain.seq_vars or {"binder": chain.seq})
    if len(sv) == 1:
        vname, vseq = next(iter(sv.items()))
        p = proposals.make_proposal(rng, cfg, chain, len(vseq), mpnn, seed=seed_val)
        new_sv = dict(sv)
        new_sv[vname] = p["seq"]
        p["seq_vars"] = new_sv
        p["var_name"] = vname
        return p

    # Multi-variable AFhall mode: pick a mutable sequence variable uniformly and mutate it
    vnames = sorted(sv.keys())
    vname = str(rng.choice(vnames))
    tmp_chain = Chain(chain.idx, chain.name)
    tmp_chain.seq = sv[vname]
    tmp_chain.struct = chain.struct
    vlen = len(tmp_chain.seq)
    if len(chain.plddt_res or []) == vlen and vname in ("binder", "B"):
        tmp_chain.interface_idx = [int(i) for i in (chain.interface_idx or []) if 0 <= int(i) < vlen]
        tmp_chain.plddt_res = list(chain.plddt_res)
    else:
        tmp_chain.interface_idx = []
        tmp_chain.plddt_res = []
    p = proposals.make_proposal(rng, cfg, tmp_chain, vlen, mpnn, seed=seed_val)
    new_sv = dict(sv)
    new_sv[vname] = p["seq"]
    p["seq_vars"] = new_sv
    p["var_name"] = vname
    p["muts"] = f"{vname}:{p['muts']}"
    return p


def run_multistate(cfg, pool=None, log=None, mpnn=None, tmol_fn=None):
    """General AFhall multistate + Stage-2C 2-state (Glyco - Bare) directed evolution MCMC loop."""
    job = cfg["job"] or cfg["name"]
    run_dir = Path(cfg["run_dir"] or Path(cfg["out_root"]) / f"{time.strftime('%Y-%m-%d', time.gmtime())}_chai_hall_{cfg['name']}")
    for sub in ("accepted", "work", "final", "chains"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    log = log or Logger(Path(cfg["log_dir"]) / f"chai_hall_{job}.log")
    json.dump({k: v for k, v in cfg.items()}, open(run_dir / "config.json", "w", encoding="utf-8"), indent=1, default=str)

    target = None
    if cfg.get("target_seq"):
        target = str(cfg["target_seq"]).strip().upper()
    elif cfg.get("mode") == "multistate_glyco_delta" or (cfg.get("target_pdb") and os.path.exists(str(cfg["target_pdb"])) and not cfg.get("states")):
        target = target_sequence(cfg["target_pdb"], cfg["target_chain"])
        if cfg.get("site_index") is not None and 0 <= int(cfg["site_index"]) < len(target):
            assert target[int(cfg["site_index"])] == cfg.get("site_resname", "ASN"), (
                f"site_index {cfg['site_index']} is {target[int(cfg['site_index'])]}, not {cfg.get('site_resname', 'ASN')}"
            )

    states_cfg = resolve_states(cfg, target)
    spec = scoring.parse_loss(cfg["loss"], cfg["loss_weights"])
    if pool is None:
        from .pool import WorkerPool

        pool = WorkerPool(cfg["workers"], target or "", cfg, spec)
    if mpnn is None:
        if cfg["mutation_method"] == "mpnn":
            mpnn = proposals.MPNNSampler(cfg["mpnn_dir"], cfg["mpnn_weights"], cfg["mpnn_temp"])
        elif cfg["mutation_method"] == "ligand_mpnn":
            mpnn = proposals.LigandMPNNSampler(cfg["ligand_mpnn_dir"], cfg["ligand_mpnn_weights"], cfg["mpnn_temp"])

    if tmol_fn is None and cfg.get("tmol_mode", "off") != "off":
        from .tmolhook import delta_e_glyco_bare
        tmol_fn = delta_e_glyco_bare

    steps_tsv, props_tsv = run_dir / "steps.tsv", run_dir / "proposals.tsv"
    steps_jsonl = run_dir / "steps.jsonl"
    total = int(cfg["steps"])
    forbid_cp = bool(cfg.get("forbid_cp", True))
    forbid_seq = bool(cfg.get("forbid_sequon", True))
    mut_pos_0based = parse_positions_1based(cfg.get("mutable_positions"))
    fixed_pos_0based = parse_positions_1based(cfg.get("fixed_positions"))

    log(f"START multistate mode={cfg['mode']} states={[s['name'] for s in states_cfg]} job={job} run_dir={run_dir} "
        f"chains={cfg['n_chains']} steps={total} B={cfg['proposals_per_step']} n_samples={cfg['n_samples']}")

    chains, step0 = [], 0
    state_files = sorted((run_dir / "chains").glob("chain*.json"))
    if state_files:
        chains = [Chain.from_json(json.load(open(f, encoding="utf-8"))) for f in state_files]
        step0 = json.load(open(run_dir / "progress.json", encoding="utf-8"))["step_done"] + 1
        log(f"RESUME multistate at step {step0}")
    else:
        starts = start_seq_vars(cfg, np.random.default_rng(cfg["seed"]))
        jobs = []
        for i, (sv, _) in enumerate(starts):
            bseq = sv.get("binder") or next(iter(sv.values()))
            core_pos = None
            if mut_pos_0based is not None or fixed_pos_0based is not None:
                m_mask = set(proposals.resolve_mutable_mask(len(bseq), mutable_positions=mut_pos_0based, fixed_positions=fixed_pos_0based))
                core_pos = [p for p in range(len(bseq)) if p not in m_mask]
            core_ref_map = {}
            if cfg.get("core_ref_pdb") and os.path.exists(str(cfg["core_ref_pdb"])):
                core_ref_map["default"] = load_state_structure(cfg["core_ref_pdb"], keep_glycans=False)
            jobs.append(dict(
                seq=bseq, seq_vars=sv, states_cfg=states_cfg, n_samples=cfg["n_samples"],
                seed=_seed(cfg, i, 0, 0), out_dir=str(run_dir / "work" / f"init{i}"),
                step=0, total_steps=total, core_ref_map=core_ref_map, core_positions_0based=core_pos,
            ))
        for i, ((sv, did), res) in enumerate(zip(starts, _run_jobs(pool, jobs, states_cfg))):
            if "error" in res:
                raise RuntimeError(f"start sequence scoring failed:\n{res['error']}")
            c = Chain(i, did)
            pen = cfg["gate_penalty"] * (res["agg"].get("gate_frac", 1.0) < cfg["gate_min_frac"])
            _accept_multistate(c, res, run_dir, 0, pen, cfg)
            chains.append(c)
            a = res["agg"]
            log(f"INIT chain={i} {did} len={len(c.seq)} J={a.get('J', -c.loss):.4f} loss={c.loss:.4f} "
                f"delta_iptm={a.get('delta_iptm', 0.0):+.3f} delta_ipsae={a.get('delta_ipsae_min', 0.0):+.3f}")
            shutil.rmtree(run_dir / "work" / f"init{i}", ignore_errors=True)
        _save_all(run_dir, chains, -1)

    t_start, n_done0 = time.time(), step0
    for step in range(step0, total):
        t0 = time.time()
        T = seqtools.temperature(step, cfg["T_init"], cfg["half_life"], cfg["temp_schedule"], total, cfg["T_final"])
        n_mut = seqtools.mutation_count(step, total, cfg["mutation_rate"])
        diffn_steps = seqtools.diffusion_timesteps_for_step(
            step, total, cfg.get("diffn_timesteps_schedule"), default=int(cfg.get("diffusion_steps", 200))
        )
        pcfg = dict(cfg, _n_mut=n_mut)
        plan, jobs = {c.idx: [] for c in chains}, []
        for c in chains:
            rng = np.random.default_rng(np.random.SeedSequence([cfg["seed"], c.idx, step, 1]))
            cand = []
            for k in range(cfg["proposals_per_step"]):
                p = _propose_for_chain(rng, pcfg, c, mpnn, _seed(cfg, c.idx, step, 10 + k))
                cand.append(p)
            for s in (cfg["force_proposals"] or {}).get(step, []) if c.idx == 0 else []:
                new_sv = dict(c.seq_vars or {"binder": c.seq})
                first_k = next(iter(new_sv.keys()))
                new_sv[first_k] = s
                cand.append(dict(
                    seq=s, seq_vars=new_sv,
                    muts=seqtools.mutation_string(c.seq, s) if len(s) == len(c.seq) else "forced",
                    method="forced", positions=[],
                ))
            cur_key = tuple(sorted((c.seq_vars or {"binder": c.seq}).items()))
            seen = {cur_key}
            core_ref_map = _load_core_ref_map(c)
            m_mask = set(proposals.resolve_mutable_mask(
                len(c.seq), interface_idx=c.interface_idx, mutable_positions=mut_pos_0based,
                fixed_positions=fixed_pos_0based, freeze_core=bool(cfg.get("freeze_core", False)),
            ))
            core_pos = [pos for pos in range(len(c.seq)) if pos not in m_mask]

            for k, p in enumerate(cand):
                p["k"] = k
                sv_cand = p.get("seq_vars") or {"binder": p["seq"]}
                bad_cp = any(cp_count(s) > 0 for s in sv_cand.values()) if forbid_cp else False
                bad_seq = any(sequon_count(s) > 0 for s in sv_cand.values()) if forbid_seq else False
                sv_key = tuple(sorted(sv_cand.items()))
                if bad_cp or bad_seq:
                    p["status"] = "BLOCKED"
                    log(f"BLOCKED chain={c.idx} step={step} k={k} {p['muts']} failed hygiene (C/P/sequon); not scored")
                elif sv_key in seen:
                    p["status"] = "DUPLICATE"
                else:
                    seen.add(sv_key)
                    p["status"] = "SCORE"
                    jobs.append(dict(
                        seq=p["seq"], seq_vars=sv_cand, states_cfg=states_cfg,
                        n_samples=cfg["n_samples"], seed=_seed(cfg, c.idx, step, 100 + k),
                        out_dir=str(run_dir / "work" / f"c{c.idx}_s{step}_p{k}"),
                        step=step, total_steps=total, core_ref_map=core_ref_map, core_positions_0based=core_pos,
                        chain=c.idx, kind="prop", p=p,
                    ))
            plan[c.idx] = cand
            if cfg["refresh_every"] and step > 0 and step % cfg["refresh_every"] == 0:
                jobs.append(dict(
                    seq=c.seq, seq_vars=c.seq_vars or {"binder": c.seq}, states_cfg=states_cfg,
                    n_samples=cfg["n_samples"], seed=_seed(cfg, c.idx, step, 900),
                    out_dir=str(run_dir / "work" / f"c{c.idx}_s{step}_ref"),
                    step=step, total_steps=total, core_ref_map=core_ref_map, core_positions_0based=core_pos,
                    chain=c.idx, kind="refresh", p=None,
                ))

        results = _run_jobs(pool, jobs, states_cfg)
        by_chain = {c.idx: dict(prop=[], refresh=None) for c in chains}
        for j, r in zip(jobs, results):
            if "error" in r:
                log(f"ERROR chain={j['chain']} step={step} {j['kind']}: {r['error'].strip().splitlines()[-1]}")
                continue
            if j["kind"] == "refresh":
                by_chain[j["chain"]]["refresh"] = r
            else:
                by_chain[j["chain"]]["prop"].append((j["p"], r))

        step_rows, prop_rows, jsonl_rows = [], [], []
        for c in chains:
            rng = np.random.default_rng(np.random.SeedSequence([cfg["seed"], c.idx, step, 2]))
            ref = by_chain[c.idx]["refresh"]
            if ref is not None:
                pen = cfg["gate_penalty"] * (ref["agg"].get("gate_frac", 1.0) < cfg["gate_min_frac"])
                old = c.loss
                c.loss_sum += ref["agg"]["loss"] + pen
                c.n_eval += 1
                log(f"REFRESH chain={c.idx} step={step} current loss {old:.4f} -> {c.loss:.4f} (n_eval={c.n_eval})")

            nb = ng = 0
            gated = []
            for p in plan[c.idx]:
                if p["status"] in ("BLOCKED", "DUPLICATE"):
                    nb += p["status"] == "BLOCKED"
                    prop_rows.append(dict(step=step, chain=c.idx, k=p["k"], status=p["status"], mutations=p["muts"], sequence=p["seq"]))
            for p, r in by_chain[c.idx]["prop"]:
                assert_hygiene(r["sequence"], "scored proposal", forbid_cp=forbid_cp, forbid_sequon=forbid_seq)
                a = r["agg"]
                ok = a.get("gate_frac", 1.0) >= cfg["gate_min_frac"]
                prop_rows.append(_row_from(r, p["muts"], dict(step=step, chain=c.idx, k=p["k"], status="gate_pass" if ok else "GATE_REJECT")))
                if ok:
                    gated.append((a["loss"], p, r))
                else:
                    ng += 1
                    log(f"GATE-REJECT chain={c.idx} step={step} k={p['k']} {p['muts']} gate_frac={a.get('gate_frac', 0.0):.2f} loss={a['loss']:.4f}")

            row = dict(
                step=step, chain=c.idx, temperature=T, n_mut=n_mut, loss_cur=c.loss,
                n_proposals=len(plan[c.idx]), n_blocked=nb, n_gate_reject=ng,
                sequence=c.seq, mutations="none",
            )
            jrec_sv = c.seq_vars or {"binder": c.seq}
            jrec = dict(
                step=step, chain=c.idx, temperature=T, diffn_timesteps=diffn_steps, n_mut=n_mut,
                accepted=0, reason="", mutations="none", sequence=c.seq, seq_vars=c.seq_vars,
                loss_cur=c.loss, loss=c.loss, J=-c.loss, delta=0.0,
                n_proposals=len(plan[c.idx]), n_blocked=nb, n_gate_reject=ng,
                cys_cnt=sum(s.count("C") for s in jrec_sv.values()),
                pro_cnt=sum(s.count("P") for s in jrec_sv.values()),
                sequon_cnt=sum(sequon_count(s) for s in jrec_sv.values()),
                states=c.state_aggs,
            )
            if not gated:
                row.update(accepted=0, reason="no_gate_passing_proposal")
                jrec.update(accepted=0, reason="no_gate_passing_proposal")
                log(f"REJECTED chain={c.idx} step={step} T={T:.4f} no gate-passing proposal (blocked {nb}, gate-rejected {ng})")
            else:
                gated.sort(key=lambda x: x[0])
                loss_new, p, r = gated[0]
                delta = loss_new - c.loss
                acc, reason, pr, u = seqtools.metropolis_accept(delta, T, cfg["margin"], rng)
                a = r["agg"]
                row.update(
                    accepted=int(acc), reason=reason, delta=delta, p_accept=pr, u=u, loss=loss_new, mutations=p["muts"],
                    plddt=a.get("plddt", 0.0), ptm=a.get("ptm", 0.0), iptm=a.get("iptm", 0.0), ipsae=a.get("ipsae", 0.0),
                    ipae=a.get("ipae", 0.0), i_con=a.get("i_con", 0.0), n624_dmin=a.get("n624_dmin", 0.0),
                    gate_frac=a.get("gate_frac", 1.0), sd_plddt=a.get("sd_plddt", 0.0), sd_iptm=a.get("sd_iptm", 0.0),
                    sd_ipsae=a.get("sd_ipsae", 0.0), sd_loss=a.get("loss_sd", 0.0),
                )
                jrec.update(
                    accepted=int(acc), reason=reason, delta=delta, p_accept=pr, u=None if math.isnan(u) else u,
                    loss=loss_new, J=a.get("J", -loss_new), mutations=p["muts"],
                    ipsae_min_glyco=a.get("ipsae_min_glyco"), ipsae_min_bare=a.get("ipsae_min_bare"),
                    iptm_glyco=a.get("iptm_glyco"), iptm_bare=a.get("iptm_bare"),
                    delta_iptm=a.get("delta_iptm"), delta_ipsae_min=a.get("delta_ipsae_min"),
                    rmsd_core=a.get("rmsd_core"), glycan_clash=a.get("glycan_clash"),
                    glycan_hbonds_35=a.get("glycan_hbonds_35"), glyco_ipSAE_glycan=a.get("glyco_ipSAE_glycan"),
                    states=r.get("state_aggs", {}),
                )
                tag = "ACCEPTED" if acc else "REJECTED"
                log(f"{tag} chain={c.idx} step={step} T={T:.4f} steps={diffn_steps} {p['muts']} "
                    f"J={-c.loss:.4f}->{a.get('J', -loss_new):.4f} (delta_loss={delta:+.4f}, {reason}) "
                    f"d_iptm={a.get('delta_iptm', 0.0):+.3f} d_ipsae={a.get('delta_ipsae_min', 0.0):+.3f}")
                if acc:
                    row["sequence"] = r["sequence"]
                    jrec["sequence"] = r["sequence"]
                    jrec["seq_vars"] = r.get("seq_vars", {"binder": r["sequence"]})
                    jrec["cys_cnt"] = sum(s.count("C") for s in jrec["seq_vars"].values())
                    jrec["pro_cnt"] = sum(s.count("P") for s in jrec["seq_vars"].values())
                    jrec["sequon_cnt"] = sum(sequon_count(s) for s in jrec["seq_vars"].values())
                    _accept_multistate(c, r, run_dir, step, 0.0, cfg)

            # Optional periodic / accepted tmol ΔE hook
            tmol_every = int(cfg.get("tmol_every") or 0)
            do_tmol = tmol_fn is not None and (
                (cfg.get("tmol_mode") == "accepted" and jrec["accepted"])
                or (tmol_every > 0 and (step + 1) % tmol_every == 0)
            )
            if do_tmol and "glyco" in c.structs and "bare" in c.structs:
                n_pos = int(cfg.get("target_n_pos_1based") or (int(cfg.get("site_index", 50)) + 1))
                gf = cfg.get("glycoform")
                expected_sugars = len(GLYCOFORM_TREES[gf]) if gf in GLYCOFORM_TREES else 9
                tres = tmol_fn(c.structs["glyco"], c.structs["bare"], n_pos_1based=n_pos, expected_sugars=expected_sugars)
                jrec["tmol_delta_e"] = tres.get("delta_e_tmol")
                log(f"TMOL step={step} chain={c.idx} delta_e_tmol={jrec['tmol_delta_e']}")

            dt = time.time() - t0
            row["t_step_s"] = dt
            jrec["t_step_s"] = dt
            step_rows.append(row)
            jsonl_rows.append(jrec)

        for c in chains:
            for d in (run_dir / "work").glob(f"c{c.idx}_s{step}_*"):
                shutil.rmtree(d, ignore_errors=True)
        _append(steps_tsv, STEP_COLS, step_rows)
        _append(props_tsv, PROP_COLS, prop_rows)
        if cfg.get("write_jsonl", True):
            _append_jsonl(steps_jsonl, jsonl_rows)
        _save_all(run_dir, chains, step)
        done, el = step - n_done0 + 1, time.time() - t_start
        eta = el / done * (total - step - 1)
        log(f"PROGRESS done={step + 1}/{total} best_J={max(-c.best_loss for c in chains):.4f} step_time={time.time() - t0:.1f}s ETA={eta / 60:.1f}min")

    _final_multistate(cfg, pool, run_dir, chains, states_cfg, log, tmol_fn=tmol_fn)
    return run_dir


def _accept_state(c, res, run_dir, step, penalty, cfg):
    assert_no_cp(res["sequence"], "accepted sequence")
    rep = res["cif_paths"][res["rep"]]
    pdb = run_dir / "accepted" / f"chain{c.idx}_step{step:04d}.pdb"
    cif_to_pdb(rep, pdb)
    c.seq, c.struct, c.terms = res["sequence"], str(pdb), res["agg"]
    c.loss_sum, c.n_eval = res["agg"]["loss"] + penalty, 1
    c.interface_idx, c.plddt_res = res["interface_idx"], res["plddt_res"]
    c.history.append(dict(step=step, seq=c.seq, loss=c.loss, struct=c.struct))


def _save_all(run_dir, chains, step):
    for c in chains:
        _write_json(run_dir / "chains" / f"chain{c.idx:03d}.json", c.to_json())
    _write_json(run_dir / "progress.json", {"step_done": step})


def _tmol_accepted(chains, rows, step, cfg, log):
    from .tmolhook import n624_energy

    acc = [c for c, r in zip(chains, rows) if r.get("accepted")]
    for pth, e in n624_energy([c.struct for c in acc]).items():
        log(f"TMOL step={step} {os.path.basename(pth)} N624-vs-binder E={e:.2f} REU")


def _final_multistate(cfg, pool, run_dir, chains, states_cfg, log, tmol_fn=None):
    """Re-score best distinct accepted states with fresh seeds and ensure best_<state>.cif are saved."""
    pool_hist = {}
    for c in chains:
        for h in c.history:
            key = tuple(sorted((h.get("seq_vars") or {"binder": h["seq"]}).items()))
            if key not in pool_hist or h["loss"] < pool_hist[key]["loss"]:
                pool_hist[key] = dict(h, chain=c.idx, core_ref_map=_load_core_ref_map(c))
    top = sorted(pool_hist.values(), key=lambda h: h["loss"])[: cfg["final_top_k"]]
    log(f"FINAL multistate re-scoring {len(top)} candidates with {cfg['final_samples']} samples")
    jobs = [
        dict(
            seq=h["seq"], seq_vars=h.get("seq_vars") or {"binder": h["seq"]}, states_cfg=states_cfg,
            n_samples=cfg["final_samples"], seed=cfg["final_seed_base"] + i,
            out_dir=str(run_dir / "work" / f"final{i}"), step=cfg["steps"], total_steps=cfg["steps"],
            core_ref_map=h.get("core_ref_map") or {},
        )
        for i, h in enumerate(top)
    ]
    rows = []
    forbid_cp = bool(cfg.get("forbid_cp", True))
    forbid_seq = bool(cfg.get("forbid_sequon", True))
    results = _run_jobs(pool, jobs, states_cfg)
    for i, (h, r) in enumerate(zip(top, results)):
        if "error" in r:
            log(f"ERROR final {i}: {r['error'].strip().splitlines()[-1]}")
            continue
        assert_hygiene(r["sequence"], "final candidate", forbid_cp=forbid_cp, forbid_sequon=forbid_seq)
        a = r["agg"]
        rep_cifs = r.get("rep_cifs") or {}
        if i == 0:
            _copy_best_cifs(run_dir, rep_cifs)
        primary_cif = (r.get("cif_paths") or [""])[r.get("rep", 0)]
        pdb = run_dir / "final" / f"cand{i:02d}_chain{h['chain']}_step{h['step']:04d}.pdb"
        if primary_cif and os.path.exists(primary_cif):
            cif_to_pdb(primary_cif, pdb, keep_glycans=True)
        row = dict(
            rank=i, chain=h["chain"], step=h["step"], sequence=r["sequence"],
            cp_count=cp_count(r["sequence"]), sequon_count=sequon_count(r["sequence"]),
            search_loss=h["loss"], final_loss=a["loss"], final_J=a.get("J", -a["loss"]),
            gate_frac=a.get("gate_frac", 1.0), pdb=str(pdb),
            plddt=a.get("plddt", 0.0), ptm=a.get("ptm", 0.0), iptm=a.get("iptm", 0.0),
            ipsae_min_glyco=a.get("ipsae_min_glyco", a.get("ipsae_min", 0.0)),
            ipsae_min_bare=a.get("ipsae_min_bare", 0.0),
            delta_iptm=a.get("delta_iptm", 0.0),
            delta_ipsae_min=a.get("delta_ipsae_min", 0.0),
            rmsd_core=a.get("rmsd_core", 0.0),
            glycan_clash=a.get("glycan_clash", 0.0),
        )
        if tmol_fn is not None and "glyco" in rep_cifs and "bare" in rep_cifs:
            n_pos = int(cfg.get("target_n_pos_1based") or (int(cfg.get("site_index", 50)) + 1))
            gf = cfg.get("glycoform")
            expected_sugars = len(GLYCOFORM_TREES[gf]) if gf in GLYCOFORM_TREES else 9
            tres = tmol_fn(rep_cifs["glyco"], rep_cifs["bare"], n_pos_1based=n_pos, expected_sugars=expected_sugars)
            row["tmol_delta_e"] = tres.get("delta_e_tmol")
        rows.append(row)
        shutil.rmtree(run_dir / "work" / f"final{i}", ignore_errors=True)
    for r in rows:
        r["gate_ok"] = int(r["gate_frac"] >= cfg["gate_min_frac"])
    rows.sort(key=lambda r: (not r["gate_ok"], r["final_loss"]))
    cols = list(rows[0].keys()) if rows else ["rank"]
    with open(run_dir / "candidates.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(cols)
        for r in rows:
            w.writerow([_fmt(r.get(c, "")) for c in cols])
    log(f"DONE multistate candidates -> {run_dir / 'candidates.tsv'}")
    if hasattr(pool, "close"):
        pool.close()


def final_stage(cfg, pool, run_dir, chains, spec, target, log):
    """Re-score the best distinct accepted sequences with fresh seeds (independent of the search noise) and write candidates.tsv."""
    pool_hist = {}
    for c in chains:
        for h in c.history:
            if h["seq"] not in pool_hist or h["loss"] < pool_hist[h["seq"]]["loss"]:
                pool_hist[h["seq"]] = dict(h, chain=c.idx)
    top = sorted(pool_hist.values(), key=lambda h: h["loss"])[: cfg["final_top_k"]]
    log(f"FINAL re-scoring {len(top)} sequences with {cfg['final_samples']} fresh samples each")
    jobs = [dict(seq=h["seq"], n_samples=cfg["final_samples"], seed=cfg["final_seed_base"] + i, out_dir=str(run_dir / "work" / f"final{i}")) for i, h in enumerate(top)]
    rows = []
    for i, (h, r) in enumerate(zip(top, pool.run(jobs) if jobs else [])):
        if "error" in r:
            log(f"ERROR final {i}: {r['error'].strip().splitlines()[-1]}")
            continue
        assert_no_cp(r["sequence"], "final candidate")
        a = r["agg"]
        pdb = run_dir / "final" / f"cand{i:02d}_chain{h['chain']}_step{h['step']:04d}.pdb"
        cif_to_pdb(r["cif_paths"][r["rep"]], pdb)
        rows.append(dict(rank=i, chain=h["chain"], step=h["step"], sequence=r["sequence"], cp_count=cp_count(r["sequence"]), search_loss=h["loss"], final_loss=a["loss"],
                         final_loss_sd=a["loss_sd"], gate_frac=a["gate_frac"], pdb=str(pdb), **{k: a[k] for k in ("plddt", "ptm", "iptm", "ipsae", "ipae", "i_con", "n624_dmin")},
                         **{k: a[k] for k in ("sd_plddt", "sd_iptm", "sd_ipsae")}))
        shutil.rmtree(run_dir / "work" / f"final{i}", ignore_errors=True)
    if cfg["tmol_mode"] in ("final", "accepted") and rows:
        from .tmolhook import n624_energy

        e = n624_energy([r["pdb"] for r in rows])
        for r in rows:
            r["tmol_n624_E"] = e[r["pdb"]]
            r["tmol_ok"] = int(cfg["tmol_max_energy"] is None or r["tmol_n624_E"] <= cfg["tmol_max_energy"])
    for r in rows:
        r["gate_ok"] = int(r["gate_frac"] >= cfg["gate_min_frac"])
    rows.sort(key=lambda r: (not r["gate_ok"], r["final_loss"]))
    cols = list(rows[0].keys()) if rows else ["rank"]
    with open(run_dir / "candidates.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(cols)
        for r in rows:
            w.writerow([_fmt(r[c]) for c in cols])
    for r in rows:
        log(f"FINAL cand rank={r['rank']} chain={r['chain']} step={r['step']} search_loss={r['search_loss']:.4f} final_loss={r['final_loss']:.4f}+-{r['final_loss_sd']:.4f} "
            f"gate_frac={r['gate_frac']:.2f} plddt={r['plddt']:.3f} iptm={r['iptm']:.3f} ipsae={r['ipsae']:.3f} C/P={r['cp_count']}")
    log(f"DONE candidates -> {run_dir / 'candidates.tsv'}")
    if hasattr(pool, "close"):
        pool.close()
