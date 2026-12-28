"""Controlled head-to-head SolubleMPNN experiment on the 45 N624 v2 survivor backbones.

Restarts from the MPNN step on `<DATA_ROOT>/pd/runs/2026-11-23_N624_v2_sprint/survivors_v2.tsv`
using SolubleMPNN (`solublempnn_v_48_020.pt`), holding every other setting identical to
`v2_sprint` + `s4_rescue`:
  - Stage 1 (`mpnn`): SolubleMPNN (T=0.15, 12 batches, omit CP, bias C:-100,P:-100,A:-0.5,
    crc32(sid)%100000 seed), filter Ala<=0.25 & 0 N-X-S/T & 0 C/P, dedup, keep<=8/BB
  - Stage 2 (`af3in`): AF3 complex JSONs on clean Sushi4 (574-636, 63 aa), byte-for-byte
    identical chain A sequence & unpairedMsa to `s4_rescue/af3_in/`
  - Stage 3 (`score`): Sushi4 AF3 scoring + 4-model intact_clash_ok + s4_rescue pre-pass
    gate -> tmol FastRelax (lo=574, hi=636) -> post-relax scoring
  - Stage 4 (`followup_in` / `followup_score`): AF3 unbound monomer + AF3 arm2 (436-650)
    CTLD competition check + PSE target list
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import n624_v2 as v2

S4_LO, S4_HI = 574, 636
ARM2_LO, ARM2_HI = 436, 650
SITE = v2.SITE
H = v2.H
MPNN_DIR = v2.MPNN_DIR
PY_MPNN = v2.PY_MPNN
SOL_MPNN_WT = "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/solublempnn_v_48_020.pt"
DEFAULT_SURVIVORS = "<DATA_ROOT>/pd/runs/2026-11-23_N624_v2_sprint/survivors_v2.tsv"
DEFAULT_REF_JSON = "<DATA_ROOT>/pd/runs/2026-11-23_N624_v2_sprint/s4_rescue/af3_in/arm2_shard5_binder_10_s9.json"

_WORKER_REFS = None


def _init_refs():
    global _WORKER_REFS
    _WORKER_REFS = v2.load_intact_refs()


def _crop_target_from_msa(msa_json: str, lo: int, hi: int) -> tuple[str, str]:
    import json

    sys.path.insert(0, f"{H}/scripts/predict")
    from make_inputs import crop_a3m

    prot = next(s["protein"] for s in json.loads(Path(msa_json).read_text())["sequences"] if "protein" in s)
    tseq = prot["sequence"][lo - 26 : hi - 26 + 1]
    tmsa = crop_a3m(prot["unpairedMsa"], lo - 26, hi - 26 + 1)
    assert len(tseq) == hi - lo + 1, f"bad cropped len {len(tseq)} != {hi - lo + 1}"
    assert tmsa.splitlines()[1] == tseq, "cropped MSA query != target sequence"
    assert tseq[SITE - lo] == "N", f"site {SITE} is not N in cropped target"
    return tseq, tmsa


def _load_ab_uniprot(p: Path, lo: int):
    import biotite.structure as bs
    import biotite.structure.io as bsio
    import biotite.structure.io.pdb as pdbio

    arr = bsio.load_structure(str(p)) if p.suffix == ".cif" else pdbio.PDBFile.read(str(p)).get_structure(model=1)
    if isinstance(arr, bs.AtomArrayStack):
        arr = arr[0]
    arr = arr[arr.element != "H"]
    t, b = arr[arr.chain_id == "A"].copy(), arr[arr.chain_id == "B"].copy()
    st_i = bs.get_residue_starts(t, add_exclusive_stop=True)
    for idx_r, (s0, s1) in enumerate(zip(st_i[:-1], st_i[1:])):
        t.res_id[s0:s1] = lo + idx_r
    return t, b


def _count_n624_contacts(tgt, bnd) -> int:
    import biotite.structure as bs
    import filter1b as f1b

    sc_mask = f1b.sidechain_mask(tgt) & (tgt.res_id == SITE)
    sc_xyz = tgt.coord[sc_mask]
    b_st = bs.get_residue_starts(bnd, add_exclusive_stop=True)
    return sum(
        float(np.sqrt(((bnd.coord[b0:b1][:, None, :] - sc_xyz[None, :, :]) ** 2).sum(-1)).min()) <= 4.5
        for b0, b1 in zip(b_st[:-1], b_st[1:])
    )


def _relax_chunk_s4(args) -> list[dict]:
    items, out_dir = args
    import torch
    from atomworks.io.utils.io_utils import load_any
    from biotite.structure import get_residue_starts
    from rfproteina.metrics.physics.tmol_ddg_core import (
        build_context_from_atom_array, create_score_function, pose_stack_from_atom_array,
        prepare_tmol_atom_array, relax_pose_stack,
    )
    from tmol.io import file_from_pose_stack

    dev = torch.device("cuda", 0)
    groups = {
        "lj": lambda n: n.startswith("fa_lj"),
        "lk": lambda n: n.startswith("fa_lk") or n.startswith("lk_"),
        "hbond": lambda n: "hbond" in n,
        "elec": lambda n: "elec" in n,
    }
    n_tgt = S4_HI - S4_LO + 1
    site_idx = SITE - S4_LO
    ctx_pair = None
    rows = []
    os.makedirs(out_dir, exist_ok=True)
    for did, cif_path in items:
        out_pdb = f"{out_dir}/{did}.pdb"
        try:
            aa = load_any(cif_path, model=1)
            aa = aa[~np.isnan(aa.coord).any(1)]
            if ctx_pair is None:
                c = build_context_from_atom_array(prepare_tmol_atom_array(aa), dev, prepare_ligands=True, strict_ligands=True)
                ctx_pair = (c, create_score_function(dev, param_db=c.parameter_database))
            ctx, sfxn = ctx_pair
            pose = pose_stack_from_atom_array(prepare_tmol_atom_array(aa), dev, context=ctx, no_optH=False)
            with torch.inference_mode(False), torch.enable_grad():
                pose = relax_pose_stack(pose, sfxn, cartesian=True, num_repeats=2)
            file_from_pose_stack(pose, out_pdb)

            starts = list(get_residue_starts(aa, add_exclusive_stop=True))
            blocks = (pose.block_type_ind[0] >= 0).nonzero().flatten().tolist()
            res_ch = [aa.chain_id[s0] for s0 in starts[:-1]]
            res_nm = [aa.res_name[s0] for s0 in starts[:-1]]
            res_xyz = [aa.coord[s0:s1] for s0, s1 in zip(starts[:-1], starts[1:])]
            assert len(blocks) == len(res_ch), f"{did}: {len(blocks)} blocks vs {len(res_ch)} residues"
            ia = [k for k, c in enumerate(res_ch) if c == "A"]
            ib = [k for k, c in enumerate(res_ch) if c == "B"]
            assert len(ia) == n_tgt and res_nm[ia[site_idx]] == "ASN", f"{did}: target/ASN mismatch"
            site_k = ia[site_idx]
            s_xyz = res_xyz[site_k]
            shellB = [k for k in ib if float(np.sqrt(((res_xyz[k][:, None, :] - s_xyz[None, :, :]) ** 2).sum(-1)).min()) <= 10.0]
            with torch.no_grad():
                bp = sfxn.render_block_pair_scoring_module(pose)(pose.coords, sum_terms=False)[:, 0]
            names = [st.name for st in sfxn.all_score_types()]
            bp = (bp + bp.transpose(-1, -2)).cpu().numpy()
            if shellB:
                bi = [blocks[k] for k in shellB]
                e_n624 = float(bp[:, blocks[site_k], :][:, bi].sum())
            else:
                e_n624 = 0.0
            fa_idx = [i for i, n in enumerate(names) if any(fn(n) for fn in groups.values())]
            tb = np.array([blocks[k] for k in ib])
            nb = len(tb)
            off = ~np.eye(nb, dtype=bool)
            intra = float(bp[fa_idx].sum(0)[np.ix_(tb, tb)][off].sum() / 2.0 / nb)
            rows.append({"design_id": did, "E_n624_10A": e_n624, "binder_intra_fa_per_res": intra, "relax_error": ""})
        except Exception as e:
            rows.append({"design_id": did, "E_n624_10A": float("nan"), "binder_intra_fa_per_res": float("nan"), "relax_error": repr(e)[:200]})
    return rows

SUMMARY_COLS = [
    "arm", "design_id", "source_backbone", "length", "sequence", "ala_frac", "design_struct",
    "status", "ptm", "iptm", "binder_ptm", "min_ipae", "plddt_binder", "ipsae_min", "ipsae_max",
    "rmsd_binder_ca", "n_c45", "n624_buried_frac", "bsa_interface", "min_dist_n624", "rfd4_pass",
    "af3_full_hv25", "af3_full_ca38", "af3_ctld_hv25", "af3_ctld_ca38",
    "boltz_ctld_hv25", "boltz_ctld_ca38", "af3_s4s5_hv25", "af3_s4s5_ca38",
    "chai_ctld_hv25", "chai_ctld_ca38", "intact_clash_ok", "all3_ca_ok", "selected_relax",
    "E_n624_10A", "binder_intra_fa_per_res", "fold_proxies_ok", "bind_pass",
    "v2_soft_pass", "v2_complex_pass", "mono_plddt", "mono_rmsd_to_bound",
    "mono_fold_ok", "v2_final_pass", "both_pass_0.7",
]

CTLD_COMP_COLS = [
    "name", "group", "length", "status", "arm2_ptm", "arm2_iptm", "arm2_min_ipae",
    "arm2_ipsae_min", "arm2_n_c45", "arm2_n624_buried", "arm2_min_dist_n624",
    "arm2_stays_on_n624", "docked_region",
]


def _min_dist_n624(tgt, bnd) -> float:
    import filter1b as f1b

    sc_mask = f1b.sidechain_mask(tgt) & (tgt.res_id == SITE)
    sc_xyz = tgt.coord[sc_mask]
    d2 = ((bnd.coord[:, None, :] - sc_xyz[None, :, :]) ** 2).sum(-1)
    return float(np.sqrt(d2.min()))


def _sasa_and_contacts(tgt, bnd) -> tuple[int, float, float, float]:
    import biotite.structure as bs
    import filter1b as f1b

    n_c45 = _count_n624_contacts(tgt, bnd)
    s_alone = f1b.sasa_atoms(tgt)
    s_b_alone = f1b.sasa_atoms(bnd)
    s_cx = f1b.sasa_atoms(bs.concatenate([tgt, bnd]))
    sc_mask = f1b.sidechain_mask(tgt) & (tgt.res_id == SITE)
    buried = f1b.buried_fraction(float(s_alone[sc_mask].sum()), float(s_cx[: len(tgt)][sc_mask].sum()))
    bsa = float(s_alone.sum() + s_b_alone.sum() - s_cx.sum())
    min_d = _min_dist_n624(tgt, bnd)
    return n_c45, buried, bsa, min_d


# ---------------- Stage 1: SolubleMPNN ----------------
def stage_mpnn(a) -> None:
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    surv = v2.read_tsv(Path(a.survivors_tsv))
    if a.max_survivors > 0:
        surv = surv[: a.max_survivors]

    des_cols = ["arm", "design_id", "source_backbone", "length", "sequence", "ala_frac", "design_struct"]
    drp_cols = des_cols + ["violations"]
    if not surv:
        v2.write_tsv(run / "designs_soluble.tsv", [], des_cols)
        v2.write_tsv(run / "designs_soluble_dropped.tsv", [], drp_cols)
        print("[soluble:mpnn] 0 survivors; exiting.")
        return

    assert os.path.exists(SOL_MPNN_WT), f"Missing SolubleMPNN weights: {SOL_MPNN_WT}"
    mpnn_root = run / "mpnn"
    mpnn_root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="2")

    def run_one(r: dict) -> str:
        sid = r["survivor_id"]
        pdb = r["survivor_pdb"]
        out_dir = mpnn_root / sid
        fa = out_dir / "seqs" / f"{sid}.fa"
        if fa.exists():
            return sid
        L = int(r["binder_len"])
        red = " ".join(f"B{i}" for i in range(1, L + 1))
        seed = zlib.crc32(sid.encode()) % 100000
        cmd = [
            "bash", "-c", f'cd {MPNN_DIR} && exec "$@"', "_",
            "flock", "-s", "<DATA_ROOT>/tmp/gpu.lock", "taskset", "-c", "0-47,96-143",
            PY_MPNN, "run.py",
            "--model_type", "soluble_mpnn",
            "--checkpoint_soluble_mpnn", SOL_MPNN_WT,
            "--seed", str(seed),
            "--pdb_path", pdb,
            "--out_folder", str(out_dir),
            "--redesigned_residues", red,
            "--omit_AA", "CP",
            "--bias_AA", "C:-100,P:-100,A:-0.5",
            "--number_of_batches", str(a.n_seqs),
            "--batch_size", "1",
            "--temperature", str(a.temperature),
        ]
        subprocess.run(cmd, env=env, check=True, capture_output=True, text=True)
        return sid

    with ThreadPoolExecutor(max_workers=min(8, len(surv))) as ex:
        list(ex.map(run_one, surv))

    kept, dropped = [], []
    reason_counts: Counter[str] = Counter()
    total_gen = 0
    for r in surv:
        sid = r["survivor_id"]
        fa = mpnn_root / sid / "seqs" / f"{sid}.fa"
        recs = [ln.strip() for ln in fa.read_text().splitlines() if not ln.startswith(">")][1:]
        seen: set[str] = set()
        kept_for_bb = 0
        for k, rec in enumerate(recs, 1):
            total_gen += 1
            seq = rec.split(":")[-1]
            row = {
                "arm": r["arm"],
                "design_id": f"{sid}_sol{k}",
                "source_backbone": sid,
                "length": len(seq),
                "sequence": seq,
                "ala_frac": round(seq.count("A") / len(seq), 4),
                "design_struct": r["survivor_pdb"],
            }
            if seq in seen:
                reason_counts["duplicate"] += 1
                dropped.append({**row, "violations": "duplicate"})
                continue
            seen.add(seq)
            viol = v2.check_binder_sequence(seq, max_ala=a.max_ala, forbid_sequon=True)
            if viol:
                vstr = ",".join(viol)
                reason_counts[vstr] += 1
                dropped.append({**row, "violations": vstr})
            elif a.keep_per_bb > 0 and kept_for_bb >= a.keep_per_bb:
                reason_counts["over_cap8"] += 1
                dropped.append({**row, "violations": "over_cap8"})
            else:
                assert "C" not in seq and "P" not in seq, f"C/P violation in kept sequence {row['design_id']}"
                kept.append(row)
                kept_for_bb += 1

    # Hard check 0 Cys and 0 Pro across 100% of kept sequences
    n_cys = sum(r["sequence"].count("C") for r in kept)
    n_pro = sum(r["sequence"].count("P") for r in kept)
    assert n_cys == 0 and n_pro == 0, f"Hard C/P check failed: C={n_cys}, P={n_pro}"

    v2.write_tsv(run / "designs_soluble.tsv", kept, des_cols)
    v2.write_tsv(run / "designs_soluble_dropped.tsv", dropped, drp_cols)
    print(
        f"[soluble:mpnn] survivors={len(surv)} generated={total_gen} -> kept={len(kept)} "
        f"(0 C, 0 P verified; BBs={len({r['source_backbone'] for r in kept})}) | "
        f"dropped={len(dropped)} breakdown={dict(sorted(reason_counts.items()))}"
    )


# ---------------- Stage 2: AF3 Sushi4 (574-636) Inputs ----------------
def stage_af3in(a) -> None:
    import json

    run = Path(a.run)
    designs = v2.read_tsv(run / "designs_soluble.tsv")
    out = run / "af3_in"
    out.mkdir(parents=True, exist_ok=True)
    tseq, tmsa = _crop_target_from_msa(a.msa_json, S4_LO, S4_HI)
    assert len(tseq) == 63 and tseq[47:53] == "CTTNGT", f"unexpected Sushi4 sequence: {tseq}"

    if a.ref_af3_json and Path(a.ref_af3_json).exists():
        ref_prot = json.loads(Path(a.ref_af3_json).read_text())["sequences"][0]["protein"]
        assert tseq == ref_prot["sequence"], "Chain A sequence does not match s4_rescue reference byte-for-byte"
        assert tmsa == ref_prot["unpairedMsa"], "Chain A unpairedMsa does not match s4_rescue reference byte-for-byte"
        print(f"[soluble:af3in] verified byte-for-byte match to {a.ref_af3_json}")

    seq_sha = hashlib.sha256(tseq.encode()).hexdigest()[:16]
    msa_sha = hashlib.sha256(tmsa.encode()).hexdigest()[:16]
    for r in designs:
        did = r["design_id"]
        obj = {
            "name": did,
            "modelSeeds": [1],
            "dialect": "alphafold3",
            "version": 2,
            "sequences": [
                {"protein": {"id": "A", "sequence": tseq, "unpairedMsa": tmsa, "pairedMsa": "", "templates": []}},
                {"protein": {"id": "B", "sequence": r["sequence"], "unpairedMsa": f">query\n{r['sequence']}\n", "pairedMsa": "", "templates": []}},
            ],
        }
        (out / f"{did}.json").write_text(json.dumps(obj))
    print(f"[soluble:af3in] wrote {len(designs)} AF3 complex inputs to {out} (seq_sha={seq_sha}, msa_sha={msa_sha})")


# ---------------- Stage 3: Score + Pre-pass Relax + Post-relax Score ----------------
def _score_unrelaxed_one(args) -> tuple[str, dict | None]:
    import json

    d, af3_out_str, dt_s4, db_ca = args
    sys.path.insert(0, f"{H}/scripts/design")

    did = d["design_id"]
    af3_out = Path(af3_out_str)
    sj_path = af3_out / did / f"{did}_summary_confidences.json"
    cj_path = af3_out / did / f"{did}_confidences.json"
    cif_path = af3_out / did / f"{did}_model.cif"
    if not (sj_path.exists() and cj_path.exists() and cif_path.exists()):
        return did, None

    sj = json.loads(sj_path.read_text())
    cj = json.loads(cj_path.read_text())
    pae = np.asarray(cj["pae"], dtype=np.float64)
    n_tgt = S4_HI - S4_LO + 1
    ipsae_min, ipsae_max = v2.ipsae_pair(pae, n_tgt)
    pl = np.asarray(cj["atom_plddts"], dtype=np.float64)
    ch_ids = np.asarray(cj["atom_chain_ids"])
    m_pae = sj["chain_pair_pae_min"]
    min_ipae = float(min(m_pae[0][1], m_pae[1][0]))
    binder_ptm = float(sj["chain_ptm"][1])

    rt, rb = _load_ab_uniprot(cif_path, S4_LO)
    rt_s4 = rt.coord[(rt.res_id >= S4_LO) & (rt.res_id <= S4_HI) & (rt.atom_name == "CA")]
    R_r, pc_r, qc_r = v2.kabsch(rt_s4, dt_s4)
    rmsd_bnd = v2.rmsd_no_fit((rb.coord[rb.atom_name == "CA"] - pc_r) @ R_r + qc_r, db_ca)
    n_c45, buried, bsa, min_d = _sasa_and_contacts(rt, rb)
    cl = v2.eval_intact_clashes(rt_s4, rb.coord, rb.coord[rb.atom_name == "CA"], _WORKER_REFS)
    rfd4_pass = int(binder_ptm >= 0.80 and min_ipae <= 1.5 and rmsd_bnd <= 2.5)

    return did, {
        "ptm": float(sj["ptm"]),
        "iptm": float(sj["iptm"]),
        "binder_ptm": binder_ptm,
        "min_ipae": min_ipae,
        "plddt_binder": float(pl[ch_ids == "B"].mean()),
        "ipsae_min": ipsae_min,
        "ipsae_max": ipsae_max,
        "rmsd_binder_ca": rmsd_bnd,
        "n_c45": n_c45,
        "n624_buried_frac": buried,
        "bsa_interface": bsa,
        "min_dist_n624": min_d,
        "rfd4_pass": rfd4_pass,
        **cl,
    }


def stage_score(a) -> None:
    sys.path.insert(0, f"{H}/scripts/design")
    import backbone_checks as bc
    import filter1b as f1b

    run = Path(a.run)
    designs = v2.read_tsv(run / "designs_soluble.tsv")
    af3_out = run / "af3_out"
    rel_dir = run / "relaxed"
    rel_dir.mkdir(parents=True, exist_ok=True)

    design_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for d in designs:
        sp = d["design_struct"]
        if sp not in design_cache:
            dt, db = _load_ab_uniprot(Path(sp), ARM2_LO)
            design_cache[sp] = (
                dt.coord[(dt.res_id >= S4_LO) & (dt.res_id <= S4_HI) & (dt.atom_name == "CA")],
                db.coord[db.atom_name == "CA"],
            )

    work_items = [
        (d, str(af3_out), design_cache[d["design_struct"]][0], design_cache[d["design_struct"]][1])
        for d in designs
    ]
    pre_metrics: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=min(a.cpu_workers, max(1, len(work_items))), initializer=_init_refs) as ex:
        for did, pm in ex.map(_score_unrelaxed_one, work_items):
            if pm is not None:
                pre_metrics[did] = pm

    # Strict buried-binding pre-passer gate (no unburied gate2 bypass; capped at <= max_relax)
    def is_gate1(m: dict) -> bool:
        return m["intact_clash_ok"] == 1 and m["n_c45"] >= 1 and m["n624_buried_frac"] >= 0.50

    pool = [did for did, m in pre_metrics.items() if is_gate1(m)]
    pool.sort(key=lambda k: (-pre_metrics[k]["ipsae_min"], -pre_metrics[k]["iptm"], pre_metrics[k]["min_ipae"]))
    selected_list = pool[: a.max_relax]
    selected_ids = set(selected_list)
    print(
        f"[soluble:score] scored={len(pre_metrics)}/{len(designs)} | "
        f"gate1(intact+c45+bur>=0.5)={len(pool)} | "
        f"selected_for_relax={len(selected_ids)} (cap={a.max_relax})"
    )

    tmol_tsv = run / "tmol_relaxed_soluble.tsv"
    tmol_map = {r["design_id"]: r for r in v2.read_tsv(tmol_tsv)}
    todo = []
    for did in selected_list:
        cif = af3_out / did / f"{did}_model.cif"
        if cif.exists() and (not (rel_dir / f"{did}.pdb").exists() or did not in tmol_map or tmol_map[did].get("relax_error")):
            todo.append((did, str(cif)))
    if todo:
        chunks = [todo[i : i + 6] for i in range(0, len(todo), 6)]
        print(f"[soluble:score] relaxing {len(todo)} complexes across {len(chunks)} chunks...")
        with ProcessPoolExecutor(max_workers=min(a.workers, len(chunks))) as ex:
            for part in ex.map(_relax_chunk_s4, [(ch, str(rel_dir)) for ch in chunks]):
                for r in part:
                    tmol_map[r["design_id"]] = r
        v2.write_tsv(tmol_tsv, list(tmol_map.values()))

    refs = v2.load_intact_refs()
    rows = []
    for d in designs:
        did = d["design_id"]
        if did not in pre_metrics:
            rows.append({**d, "status": "missing", "selected_relax": 0})
            continue
        pm = pre_metrics[did]
        if did not in selected_ids:
            rows.append({**d, **pm, "status": "unrelaxed", "selected_relax": 0, "v2_soft_pass": 0, "v2_complex_pass": 0, "v2_final_pass": 0, "both_pass_0.7": 0})
            continue

        rel_pdb = rel_dir / f"{did}.pdb"
        tm = tmol_map.get(did, {})
        if not rel_pdb.exists() or tm.get("relax_error"):
            rows.append({**d, **pm, "status": tm.get("relax_error") or "relax_missing", "selected_relax": 1})
            continue

        xt, xb = _load_ab_uniprot(rel_pdb, S4_LO)
        xt_s4 = xt.coord[(xt.res_id >= S4_LO) & (xt.res_id <= S4_HI) & (xt.atom_name == "CA")]
        chk = bc.one(str(rel_pdb))
        n_c45, bur_624, bsa, min_d = _sasa_and_contacts(xt, xb)
        prox = f1b.fold_proxies(xb)
        cl = v2.eval_intact_clashes(xt_s4, xb.coord, xb.coord[xb.atom_name == "CA"], refs)

        e_n624 = float(tm["E_n624_10A"])
        intra = float(tm["binder_intra_fa_per_res"])
        binder_ptm, min_ipae, rmsd_bnd, ipsae_min = pm["binder_ptm"], pm["min_ipae"], pm["rmsd_binder_ca"], pm["ipsae_min"]
        fold_ok = int(chk["bond_ok"] and chk["chiral_ok"] and chk["clash_ok"] and chk["sse_ok"] and prox["rg_ratio"] <= 1.5 and intra < 0)
        bind_ok = int(n_c45 >= 1 and e_n624 < 0 and bur_624 >= a.min_buried)
        rfd4_pass = int(binder_ptm >= 0.80 and min_ipae <= 1.5 and rmsd_bnd <= 2.5)
        both_07 = int(fold_ok and bind_ok and pm["ptm"] >= 0.70 and pm["plddt_binder"] >= 70.0)
        v2_complex_pass = int(rfd4_pass and fold_ok and bind_ok and cl["intact_clash_ok"] and ipsae_min >= a.min_ipsae)
        v2_soft_pass = int(binder_ptm >= 0.80 and min_ipae <= 2.0 and rmsd_bnd <= 2.5 and fold_ok and bind_ok and cl["intact_clash_ok"] and ipsae_min >= 0.60)

        rows.append({
            **d,
            **pm,
            **cl,
            "status": "relaxed_ok",
            "n_c45": n_c45,
            "n624_buried_frac": bur_624,
            "bsa_interface": bsa,
            "min_dist_n624": min_d,
            "rfd4_pass": rfd4_pass,
            "selected_relax": 1,
            "E_n624_10A": e_n624,
            "binder_intra_fa_per_res": intra,
            "fold_proxies_ok": fold_ok,
            "bind_pass": bind_ok,
            "both_pass_0.7": both_07,
            "v2_soft_pass": v2_soft_pass,
            "v2_complex_pass": v2_complex_pass,
            "v2_final_pass": 0,
        })

    rows.sort(key=lambda r: (-int(r.get("selected_relax") == 1), -float(r.get("ipsae_min") or 0), -float(r.get("iptm") or 0)))
    v2.write_tsv(run / "master_soluble.tsv", rows, SUMMARY_COLS)
    rel_ok = [r for r in rows if r.get("status") == "relaxed_ok"]
    print(f"[soluble:score] wrote master_soluble.tsv ({len(rows)} rows, relaxed_ok={len(rel_ok)})")


def _is_strict_buried_intact_passer(r: dict) -> bool:
    return (
        r.get("status") == "relaxed_ok"
        and str(r.get("bind_pass")) == "1"
        and str(r.get("fold_proxies_ok")) == "1"
        and str(r.get("intact_clash_ok")) == "1"
    )


# ---------------- Stage 4: Monomer + arm2 CTLD-Competition Follow-up ----------------
def stage_followup_in(a) -> None:
    import json

    run = Path(a.run)
    rows = v2.read_tsv(run / "master_soluble.tsv")
    cands = [r for r in rows if _is_strict_buried_intact_passer(r)]
    mono_dir = run / "af3_mono_in"
    ctld_dir = run / "ctld_comp_in"
    mono_dir.mkdir(parents=True, exist_ok=True)
    ctld_dir.mkdir(parents=True, exist_ok=True)

    if not cands:
        print("[soluble:followup_in] 0 relaxed candidates; skipping AF3 monomer & CTLD inputs.")
        return

    tseq, tmsa = _crop_target_from_msa(a.msa_json, ARM2_LO, ARM2_HI)
    assert len(tseq) == 215, f"expected 215 aa arm2, got {len(tseq)}"
    for r in cands:
        did, seq = r["design_id"], r["sequence"]
        (mono_dir / f"{did}.json").write_text(json.dumps({
            "name": did, "modelSeeds": [1], "dialect": "alphafold3", "version": 2,
            "sequences": [{"protein": {"id": "B", "sequence": seq, "unpairedMsa": f">query\n{seq}\n", "pairedMsa": "", "templates": []}}],
        }))
        (ctld_dir / f"{did}.json").write_text(json.dumps({
            "name": did, "modelSeeds": [1], "dialect": "alphafold3", "version": 2,
            "sequences": [
                {"protein": {"id": "A", "sequence": tseq, "unpairedMsa": tmsa, "pairedMsa": "", "templates": []}},
                {"protein": {"id": "B", "sequence": seq, "unpairedMsa": f">query\n{seq}\n", "pairedMsa": "", "templates": []}},
            ],
        }))
    print(f"[soluble:followup_in] wrote {len(cands)} monomer + {len(cands)} arm2 CTLD-comp AF3 JSONs")


def _docked_region(tgt, bnd) -> str:
    import biotite.structure as bs

    t_st = bs.get_residue_starts(tgt, add_exclusive_stop=True)
    b_xyz = bnd.coord
    counts = {"CTLD": 0, "Neck": 0, "S4": 0, "Cf": 0}
    for s0, s1 in zip(t_st[:-1], t_st[1:]):
        u = int(tgt.res_id[s0])
        d2 = ((tgt.coord[s0:s1][:, None, :] - b_xyz[None, :, :]) ** 2).sum(-1)
        if float(np.sqrt(d2.min())) <= 4.5:
            if u <= 568:
                counts["CTLD"] += 1
            elif u <= 573:
                counts["Neck"] += 1
            elif u <= 636:
                counts["S4"] += 1
            else:
                counts["Cf"] += 1
    dom = "Sushi4" if counts["S4"] >= counts["CTLD"] else "CTLD"
    return f"{dom}(CTLD={counts['CTLD']},Neck={counts['Neck']},S4={counts['S4']},Cf={counts['Cf']})"


def stage_followup_score(a) -> None:
    import json
    import biotite.structure.io as bsio
    import biotite.structure.io.pdb as pdbio

    run = Path(a.run)
    rows = v2.read_tsv(run / "master_soluble.tsv")
    mono_out = run / "af3_mono_out"
    ctld_out = run / "ctld_comp_out"
    rel_dir = run / "relaxed"

    for r in rows:
        did = r["design_id"]
        sj_p = mono_out / did / f"{did}_summary_confidences.json"
        cj_p = mono_out / did / f"{did}_confidences.json"
        cif_p = mono_out / did / f"{did}_model.cif"
        rel_p = rel_dir / f"{did}.pdb"
        if not (sj_p.exists() and cj_p.exists() and cif_p.exists() and rel_p.exists()):
            r["mono_plddt"] = r.get("mono_plddt", "")
            r["mono_rmsd_to_bound"] = r.get("mono_rmsd_to_bound", "")
            r["mono_fold_ok"] = r.get("mono_fold_ok", "")
            r["v2_final_pass"] = int(r.get("v2_final_pass") or 0)
            continue
        cj = json.loads(cj_p.read_text())
        mpl = float(np.mean(cj["atom_plddts"]))
        mc = bsio.load_structure(str(cif_p))
        mc = mc[(mc.element != "H") & (mc.chain_id == "B") & (mc.atom_name == "CA")]
        xb = pdbio.PDBFile.read(str(rel_p)).get_structure(model=1)
        xb = xb[(xb.element != "H") & (xb.chain_id == "B") & (xb.atom_name == "CA")]
        R, pc, qc = v2.kabsch(mc.coord, xb.coord)
        mrmsd = v2.rmsd_no_fit((mc.coord - pc) @ R + qc, xb.coord)
        mok = int(mpl >= 80.0 and mrmsd <= 2.0)
        r["mono_plddt"] = round(mpl, 2)
        r["mono_rmsd_to_bound"] = round(mrmsd, 3)
        r["mono_fold_ok"] = mok
        r["v2_final_pass"] = int(str(r.get("v2_complex_pass")) == "1" and mok)

    v2.write_tsv(run / "master_soluble.tsv", rows, SUMMARY_COLS)

    # Score CTLD competition (arm2 436-650) strictly for buried intact-clean passers
    cands = [r for r in rows if _is_strict_buried_intact_passer(r)]
    comp_rows = []
    n_tgt = ARM2_HI - ARM2_LO + 1
    for r in cands:
        did = r["design_id"]
        sj_p = ctld_out / did / f"{did}_summary_confidences.json"
        cj_p = ctld_out / did / f"{did}_confidences.json"
        cif_p = ctld_out / did / f"{did}_model.cif"
        if not (sj_p.exists() and cj_p.exists() and cif_p.exists()):
            comp_rows.append({"name": did, "group": "v2_soluble", "length": r["length"], "status": "missing"})
            continue
        sj = json.loads(sj_p.read_text())
        cj = json.loads(cj_p.read_text())
        pae = np.asarray(cj["pae"], dtype=np.float64)
        ipsae_min, _ = v2.ipsae_pair(pae, n_tgt)
        m_pae = sj["chain_pair_pae_min"]
        min_ipae = float(min(m_pae[0][1], m_pae[1][0]))

        rt, rb = _load_ab_uniprot(cif_p, ARM2_LO)
        n_c45, bur, _, min_d = _sasa_and_contacts(rt, rb)
        stays = int(n_c45 >= 1 and bur >= 0.50)
        comp_rows.append({
            "name": did,
            "group": "v2_soluble",
            "length": r["length"],
            "status": "ok",
            "arm2_ptm": float(sj["ptm"]),
            "arm2_iptm": float(sj["iptm"]),
            "arm2_min_ipae": min_ipae,
            "arm2_ipsae_min": ipsae_min,
            "arm2_n_c45": n_c45,
            "arm2_n624_buried": bur,
            "arm2_min_dist_n624": min_d,
            "arm2_stays_on_n624": stays,
            "docked_region": _docked_region(rt, rb),
        })

    comp_rows.sort(key=lambda r: (-int(r.get("arm2_stays_on_n624") or 0), -float(r.get("arm2_ipsae_min") or 0), -float(r.get("arm2_iptm") or 0)))
    v2.write_tsv(run / "ctld_comp_soluble.tsv", comp_rows, CTLD_COMP_COLS)

    pse_paths = [str(rel_dir / f"{r['design_id']}.pdb") for r in cands if (rel_dir / f"{r['design_id']}.pdb").exists()]
    (run / "pse_targets.txt").write_text("\n".join(pse_paths) + ("\n" if pse_paths else ""))
    print(f"[soluble:followup_score] monomer+ctld_comp done: {len(comp_rows)} comp rows, {len(pse_paths)} PSE targets")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["mpnn", "af3in", "score", "followup_in", "followup_score"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--survivors-tsv", default=DEFAULT_SURVIVORS)
    ap.add_argument("--msa-json", default=v2.MSA_JSON)
    ap.add_argument("--ref-af3-json", default=DEFAULT_REF_JSON)
    ap.add_argument("--max-survivors", type=int, default=0)
    ap.add_argument("--n-seqs", type=int, default=12)
    ap.add_argument("--keep-per-bb", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.15)
    ap.add_argument("--max-ala", type=float, default=0.25)
    ap.add_argument("--max-relax", type=int, default=20)
    ap.add_argument("--min-buried", type=float, default=0.75)
    ap.add_argument("--min-ipsae", type=float, default=0.65)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cpu-workers", type=int, default=16)
    a = ap.parse_args(argv)
    {
        "mpnn": stage_mpnn,
        "af3in": stage_af3in,
        "score": stage_score,
        "followup_in": stage_followup_in,
        "followup_score": stage_followup_score,
    }[a.stage](a)


if __name__ == "__main__":
    main()
