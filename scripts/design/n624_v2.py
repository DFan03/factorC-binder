"""N624 v2 intact-compatible binder pipeline: multi-domain SASA hotspot prep, neck/CTLD-guarded RFD4 filtering,
Ala/sequon-safe MPNN, AF3 complex + monomer self-consistency, and generalized tmol N624 relaxation/scoring.

Arms:
  arm1 : UniProt 565-650 (86 aa: 565-573 N-neck + Sushi4 574-636 + 637-650 C-flank)
  arm2 : UniProt 436-650 (215 aa: intact CTLD 436-568 + linker 569-573 + Sushi4 574-636 + 637-650 C-flank)
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

SITE = 624
S4_LO, S4_HI = 574, 636
HOT_SAFE_LO, HOT_SAFE_HI = 578, 633   # >=4 residues inside Sushi4 boundaries: never target truncation/domain junctions
ARMS = {
    "arm1": (565, 650),
    "arm2": (436, 650),
}
SEQUON_RE = re.compile(r"N[^P][ST]")
BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT"}
AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

H = "<DATA_ROOT>/protein-design"
PRED_DIR = "<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict"
FULL_CIF = PRED_DIR + "/af3/full_bare/full_bare_model.cif"
MSA_JSON = PRED_DIR + "/af3_msa_cache/msa_full/msa_full_data.json"
MPNN_DIR = "<DATA_ROOT>/pd/tools/LigandMPNN"
MPNN_WT = "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/proteinmpnn_v_48_020.pt"
PY_MPNN = "<DATA_ROOT>/miniforge3/envs/mpnn/bin/python"
PY_RFD4 = "<DATA_ROOT>/miniforge3/envs/rfd4/bin/python"


# ---------------- pure / unit-tested helpers ----------------
def kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotation R and centroids (pc, qc) mapping mobile P onto reference Q: (P - pc) @ R + qc."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(U @ Vt)))])
    return U @ D @ Vt, pc, qc


def rmsd_no_fit(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.sqrt(((A - B) ** 2).sum(1).mean())) if A.shape == B.shape and len(A) else float("nan")


def ipsae_pair(pae: np.ndarray, nA: int, cutoff: float = 10.0) -> tuple[float, float]:
    """Return (ipsae_min, ipsae_max) across A->B and B->A directions (Dunbrack 2025; Overath 2025 recommends min)."""
    d0 = lambda L: 1.24 * (max(L, 27) - 15) ** (1.0 / 3.0) - 1.8
    dirs = []
    for blk in (pae[:nA, nA:], pae[nA:, :nA]):
        best = 0.0
        for i in range(blk.shape[0]):
            v = blk[i] < cutoff
            if v.any():
                best = max(best, float((1.0 / (1.0 + (blk[i][v] / d0(int(v.sum()))) ** 2)).mean()))
        dirs.append(best)
    return min(dirs), max(dirs)


def check_binder_sequence(seq: str, max_ala: float = 0.25, forbid_sequon: bool = True) -> list[str]:
    """Return list of sequence rule violations ([] = clean)."""
    bad = []
    if not seq:
        return ["empty"]
    if set(seq) & set("CP"):
        bad.append("C/P")
    if seq.count("A") / len(seq) > max_ala:
        bad.append(f"ala>{max_ala:.2f}")
    if forbid_sequon and SEQUON_RE.search(seq):
        bad.append("N-X-S/T")
    return bad


def select_intact_hotspots(res_uniprot: list[int], ca_xyz: np.ndarray, sasa_by_res: dict[int, float],
                           site: int = SITE, radius: float = 10.0, sasa_min: float = 20.0,
                           safe_lo: int = HOT_SAFE_LO, safe_hi: int = HOT_SAFE_HI) -> list[int]:
    """Choose epitope hotspots from SASA computed on the INTACT protein, restricted to [safe_lo, safe_hi]."""
    idx_map = {u: i for i, u in enumerate(res_uniprot)}
    ca0 = ca_xyz[idx_map[site]]
    hot = []
    for u, i in idx_map.items():
        if not (safe_lo <= u <= safe_hi):
            continue
        d = float(np.linalg.norm(ca_xyz[i] - ca0))
        if u == site or (d <= radius and sasa_by_res.get(u, 0.0) >= sasa_min):
            hot.append(u)
    return sorted(set(hot))


def shard_design_name(pdb_path: str | Path) -> str:
    """Include parent shard folder in design name so shard2/binder_10 never overwrites shard1/binder_10."""
    p = Path(pdb_path)
    return f"{p.parent.parent.name}_{p.stem}"


def write_tsv(path: Path, rows: list[dict], keys: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and not keys:
        path.write_text("")
        return
    keys = keys or list(dict.fromkeys(k for r in rows for k in r))
    fmt = lambda v: ("" if v != v else f"{v:.4f}") if isinstance(v, float) else str(v)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys, delimiter="\t", extrasaction="ignore", restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k, "")) for k in keys})


def read_tsv(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


# ---------------- intact clash checker ----------------
def load_intact_refs(pred_dir: str = PRED_DIR) -> dict[str, tuple]:
    """Load intact/multi-domain Factor C models via biotite; return {tag: (s4_ca[63,3], flank_hv[M,3], flank_ca[K,3], tree_hv, tree_ca)}."""
    import biotite.structure as bs
    import biotite.structure.io as bsio
    try:
        from scipy.spatial import cKDTree as KDTree
    except ImportError:
        KDTree = None

    ref_files = {
        "af3_full": f"{pred_dir}/af3/full_bare/full_bare_model.cif",
        "af3_ctld": f"{pred_dir}/af3/CTLD-Sushi4_bare/CTLD-Sushi4_bare_model.cif",
        "boltz_ctld": f"{pred_dir}/boltz2/CTLD-Sushi4_bare/seed-1/boltz_results_CTLD-Sushi4_bare/predictions/CTLD-Sushi4_bare/CTLD-Sushi4_bare_model_0.cif",
        "af3_s4s5": f"{pred_dir}/af3/Sushi4-Sushi5_bare/Sushi4-Sushi5_bare_model.cif",
        "chai_ctld": f"{pred_dir}/chai1/CTLD-Sushi4_bare/seed-1/pred.model_idx_0.cif",
    }

    def _load_chain(cif_path: str):
        arr = bsio.load_structure(cif_path)
        if isinstance(arr, bs.AtomArrayStack):
            arr = arr[0]
        arr = arr[(arr.element != "H") & ~arr.hetero]
        arr = arr[arr.chain_id == arr.chain_id[0]]
        starts = bs.get_residue_starts(arr, add_exclusive_stop=True)
        res_slices = [(s0, s1) for s0, s1 in zip(starts[:-1], starts[1:]) if arr.res_name[s0] in AA3_TO_1]
        seq = "".join(AA3_TO_1[arr.res_name[s0]] for s0, _ in res_slices)
        return arr, res_slices, seq

    # Get canonical Sushi4 63-aa sequence from full_bare (mature starts at 26 -> 574 is index 548)
    _, _, sq0 = _load_chain(ref_files["af3_full"])
    s4_seq = sq0[S4_LO - 26: S4_HI - 26 + 1]
    assert len(s4_seq) == 63 and s4_seq[SITE - S4_LO] == "N", f"bad Sushi4 seq: {s4_seq}"

    out = {}
    for tag, p in ref_files.items():
        if not os.path.exists(p):
            continue
        arr, res_slices, sq = _load_chain(p)
        idx = sq.find(s4_seq)
        assert idx >= 0, f"Sushi4 not found in {p}"
        q_ca = np.asarray(
            [arr.coord[s0:s1][arr.atom_name[s0:s1] == "CA"][0] for s0, s1 in res_slices[idx: idx + 63]],
            dtype=np.float64,
        )
        fh, fc = [], []
        for m, (s0, s1) in enumerate(res_slices):
            u = S4_LO + (m - idx)
            if (S4_LO - 1) <= u <= (S4_HI + 1):   # exclude Sushi4 + immediate peptide-bond neighbours 573 & 637
                continue
            seg_c = arr.coord[s0:s1]
            ca_mask = arr.atom_name[s0:s1] == "CA"
            if ca_mask.any():
                fc.append(seg_c[ca_mask][0])
            fh.extend(seg_c)
        fh_arr = np.asarray(fh, dtype=np.float64)
        fc_arr = np.asarray(fc, dtype=np.float64)
        out[tag] = (q_ca, fh_arr, fc_arr, KDTree(fh_arr) if KDTree else None, KDTree(fc_arr) if KDTree else None)
    return out


def eval_intact_clashes(s4_ca_mob: np.ndarray, bnd_hv: np.ndarray, bnd_ca: np.ndarray, refs: dict) -> dict:
    """Superpose complex via its 63 Sushi4 CAs onto each intact reference and count flank clashes."""
    def cnt(pts, ref_pts, tree, cut):
        if tree is not None:
            d, _ = tree.query(pts, k=1, distance_upper_bound=cut)
            return int(np.isfinite(d).sum())
        d2 = ((pts[:, None, :] - ref_pts[None, :, :]) ** 2).sum(-1).min(1)
        return int((d2 < cut * cut).sum())

    res = {}
    for tag, (q_ca, fh, fc, th, tc) in refs.items():
        R, pc, qc = kabsch(s4_ca_mob, q_ca)
        bh = (bnd_hv - pc) @ R + qc
        bc = (bnd_ca - pc) @ R + qc
        res[f"{tag}_hv25"] = cnt(bh, fh, th, 2.5)
        res[f"{tag}_ca38"] = cnt(bc, fc, tc, 3.8)
    core_tags = [t for t in ("af3_full", "af3_ctld", "boltz_ctld", "af3_s4s5") if f"{t}_ca38" in res]
    res["intact_clash_ok"] = int(all(res[f"{t}_ca38"] == 0 and res[f"{t}_hv25"] < 5 for t in core_tags))
    res["all3_ca_ok"] = int(res["intact_clash_ok"] and res.get("chai_ctld_ca38", 0) == 0)
    return res


# ---------------- Stage 1: prep ----------------
def stage_prep(a) -> None:
    from Bio.PDB import MMCIFParser, PDBIO, Select
    from Bio.PDB.SASA import ShrakeRupley

    run = Path(a.run)
    tdir = run / "target"
    tdir.mkdir(parents=True, exist_ok=True)
    st = MMCIFParser(QUIET=True).get_structure("full", a.full_cif)[0]
    chain = next(st.get_chains())
    # Renumber mature chain (1..994 -> UniProt 26..1019) BEFORE SASA
    for r in list(chain):
        r.id = (" ", r.id[1] + 2000 + 25, " ")
    for r in list(chain):
        r.id = (" ", r.id[1] - 2000, " ")
    chain.id = "A"
    res_map = {r.id[1]: r for r in chain if r.id[0] == " "}
    assert res_map[SITE].get_resname() == "ASN" and res_map[SITE + 2].get_resname() in ("SER", "THR"), "UniProt 624 sequon mismatch"

    ShrakeRupley().compute(chain, level="R")
    u_list = sorted(res_map)
    ca_xyz = np.array([res_map[u]["CA"].coord for u in u_list], dtype=np.float64)
    sasa_map = {u: float(res_map[u].sasa) for u in u_list}
    hotspots = select_intact_hotspots(u_list, ca_xyz, sasa_map, SITE, radius=10.0, sasa_min=20.0)
    hot_str = ",".join(map(str, hotspots))
    (tdir / "hotspots_v2.txt").write_text(hot_str + "\n")
    write_tsv(tdir / "epitope_N624_v2.tsv", [
        {"resnum": u, "resname": res_map[u].get_resname(),
         "ca_dist_N624": round(float(np.linalg.norm(res_map[u]["CA"].coord - res_map[SITE]["CA"].coord)), 2),
         "intact_sasa": round(sasa_map[u], 1), "is_hotspot": int(u in hotspots)}
        for u in range(S4_LO, S4_HI + 1)
    ])

    tpl = (Path(H) / "configs/design/rfd4_N624_v2.yaml").read_text() if os.path.exists(H) else Path("configs/design/rfd4_N624_v2.yaml").read_text()
    for arm, (lo, hi) in ARMS.items():
        class ArmSelect(Select):
            def accept_residue(self, res):
                return lo <= res.id[1] <= hi and res.id[0] == " "

        pdb_path = tdir / f"target_{arm}_{lo}-{hi}.pdb"
        cif_stem = tdir / f"target_{arm}_{lo}-{hi}"
        io = PDBIO()
        io.set_structure(chain)
        io.save(str(pdb_path), ArmSelect())
        subprocess.run([PY_RFD4, f"{H}/scripts/design/pdb_to_cif.py", str(pdb_path), str(cif_stem)], check=True)
        # Note: atomworks to_cif_file sets label_seq_id = 1..N_arm! Let's inspect the generated CIF to map UniProt -> label_seq_id!
        cif_file = Path(str(cif_stem) + ".cif")
        label_for_u = _map_auth_to_label_seq_id(cif_file)
        assert label_for_u[lo] and label_for_u[hi] and label_for_u[SITE], f"missing label_seq_id mapping in {cif_file}"
        contig_a = f"A{label_for_u[lo]}-{label_for_u[hi]}"
        hot_labels = ",".join(str(label_for_u[u]) for u in hotspots)
        spec_dir = run / arm
        spec_dir.mkdir(parents=True, exist_ok=True)
        spec = (tpl.replace("__TARGET_CIF__", str(cif_file))
                   .replace("__CONTIG__", contig_a)
                   .replace("__HOTSPOTS__", hot_labels))
        (spec_dir / "spec.yaml").write_text(spec)
        print(f"[prep] {arm} ({lo}-{hi}, {hi-lo+1} aa): contig={contig_a} hotspots(UniProt)={hot_str} -> label_seq_id={hot_labels}")


def _map_auth_to_label_seq_id(cif_path: Path) -> dict[int, int]:
    """Parse _atom_site of an atomworks CIF to map auth_seq_id (UniProt) -> label_seq_id (what RFD4 contig/C_HOT reads)."""
    cols, out = [], {}
    for ln in cif_path.read_text().splitlines():
        if ln.startswith("_atom_site."):
            cols.append(ln.strip().split(".")[1])
        elif ln.startswith("ATOM") and cols:
            d = dict(zip(cols, ln.split()))
            if d.get("auth_asym_id", d.get("label_asym_id")) == "A":
                out[int(d["auth_seq_id"])] = int(d["label_seq_id"])
    return out


# ---------------- Stage 2: filter raw RFD4 backbones ----------------
def _filter_one_pdb(args) -> dict:
    pdb_path, arm, lo, hi = args
    import biotite.structure as bs
    import biotite.structure.io.pdb as pdbio
    import backbone_checks as bc
    import filter1b as f1b

    name = shard_design_name(pdb_path)
    n_tgt = hi - lo + 1
    chk = bc.one(str(pdb_path))
    a = pdbio.PDBFile.read(str(pdb_path)).get_structure(model=1)
    a = a[a.element != "H"]
    tgt, bnd = a[a.chain_id == "A"].copy(), a[a.chain_id == "B"].copy()
    if bs.get_residue_count(tgt) != n_tgt:
        return {"design": name, "arm": arm, "error": f"target_len={bs.get_residue_count(tgt)}!={n_tgt}"}
    # Renumber target to UniProt lo..hi
    starts = bs.get_residue_starts(tgt, add_exclusive_stop=True)
    for idx_r, (s0, s1) in enumerate(zip(starts[:-1], starts[1:])):
        tgt.res_id[s0:s1] = lo + idx_r
    m624 = (tgt.res_id == SITE) & (tgt.atom_name == "CA")
    assert m624.sum() == 1 and tgt.res_name[m624][0] == "ASN", f"{pdb_path}: 624 is not ASN"

    # SASA on arm target
    s_alone = f1b.sasa_atoms(tgt)
    s_b_alone = f1b.sasa_atoms(bnd)
    s_cx = f1b.sasa_atoms(bs.concatenate([tgt, bnd]))
    sc = f1b.sidechain_mask(tgt)
    n624_sc = sc & (tgt.res_id == SITE)
    bur_624 = f1b.buried_fraction(float(s_alone[n624_sc].sum()), float(s_cx[:len(tgt)][n624_sc].sum()))
    bsa = float(s_alone.sum() + s_b_alone.sum() - s_cx.sum())

    # N624 4.5 A contact
    sc_xyz = tgt.coord[n624_sc]
    b_starts = bs.get_residue_starts(bnd, add_exclusive_stop=True)
    n_c45 = sum(
        float(np.sqrt(((bnd.coord[b0:b1][:, None, :] - sc_xyz[None, :, :]) ** 2).sum(-1)).min()) <= 4.5
        for b0, b1 in zip(b_starts[:-1], b_starts[1:])
    )
    prox = f1b.fold_proxies(bnd)
    s4_ca = tgt.coord[(tgt.res_id >= S4_LO) & (tgt.res_id <= S4_HI) & (tgt.atom_name == "CA")]
    bnd_ca = bnd.coord[bnd.atom_name == "CA"]
    return {
        "design": name, "arm": arm, "binder_len": prox["n_res"],
        "bond_ok": chk["bond_ok"], "chiral_ok": chk["chiral_ok"], "clash_ok": chk["clash_ok"], "sse_ok": chk["sse_ok"],
        "sse_frac": prox["sse_frac"], "rg_ratio": prox["rg_ratio"], "rg_ok": int(prox["rg_ratio"] <= 1.5),
        "n_binder_res_4.5A_N624sc": n_c45, "n624_buried_frac": bur_624, "bsa_interface": bsa,
        "_s4_ca": s4_ca, "_bnd_hv": bnd.coord, "_bnd_ca": bnd_ca, "pdb_path": str(pdb_path),
    }


def stage_filter(a) -> None:
    sys.path.insert(0, f"{H}/scripts/design")
    run = Path(a.run)
    refs = load_intact_refs()
    arms = a.arms.split(",")
    all_rows, surv = [], []
    for arm in arms:
        lo, hi = ARMS[arm]
        pdbs = sorted(glob.glob(str(run / arm / "shard*/complexes/*.pdb")))
        if not pdbs:
            print(f"[filter] {arm}: no complexes found")
            continue
        with ProcessPoolExecutor(max_workers=min(a.workers, len(pdbs))) as ex:
            raw = list(ex.map(_filter_one_pdb, [(p, arm, lo, hi) for p in pdbs]))
        for r in raw:
            if "error" in r:
                all_rows.append(r)
                continue
            s4_ca, bh, bc_xyz = r.pop("_s4_ca"), r.pop("_bnd_hv"), r.pop("_bnd_ca")
            r.update(eval_intact_clashes(s4_ca, bh, bc_xyz, refs))
            geom_ok = int(r["bond_ok"] and r["chiral_ok"] and r["clash_ok"] and r["sse_ok"] and r["rg_ok"])
            site_ok = int(r["n_binder_res_4.5A_N624sc"] >= 1 and r["n624_buried_frac"] >= a.min_buried)
            r["geom_ok"] = geom_ok
            r["site_ok"] = site_ok
            r["survivor"] = int(geom_ok and site_ok and r["intact_clash_ok"])
            all_rows.append(r)
            if r["survivor"]:
                surv.append(r)
        n_arm = [x for x in all_rows if x["arm"] == arm and "error" not in x]
        print(f"[filter] {arm}: total={len(n_arm)} geom_ok={sum(x['geom_ok'] for x in n_arm)} "
              f"site_ok={sum(x['site_ok'] for x in n_arm)} intact_clash_ok={sum(x['intact_clash_ok'] for x in n_arm)} "
              f"all3_ca_ok={sum(x['all3_ca_ok'] for x in n_arm)} -> SURVIVORS={sum(x['survivor'] for x in n_arm)}")
    write_tsv(run / "filter_v2.tsv", all_rows)
    sv_dir = run / "survivors"
    sv_dir.mkdir(parents=True, exist_ok=True)
    for r in surv:
        dst = sv_dir / f"{r['arm']}_{r['design']}.pdb"
        if not dst.exists():
            Path(dst).write_bytes(Path(r["pdb_path"]).read_bytes())
        r["survivor_id"] = f"{r['arm']}_{r['design']}"
        r["survivor_pdb"] = str(dst)
    write_tsv(run / "survivors_v2.tsv", surv)
    print(f"[filter] TOTAL survivors={len(surv)} written to {run/'survivors_v2.tsv'}")


# ---------------- Stage 3: MPNN with Ala cap & N-X-S/T sequon filter ----------------
def stage_mpnn(a) -> None:
    run = Path(a.run)
    surv = read_tsv(run / "survivors_v2.tsv")
    if a.max_survivors > 0:
        # Balanced cap across arms, sorted by intact clash cleanliness (all3_ca_ok first) then n624_buried_frac
        picked = []
        for arm in a.arms.split(","):
            sub = [r for r in surv if r["arm"] == arm]
            sub.sort(key=lambda r: (-int(r["all3_ca_ok"]), -float(r["n624_buried_frac"]), -float(r["bsa_interface"])))
            picked.extend(sub[: max(1, a.max_survivors // len(a.arms.split(",")))])
        surv = picked
    if not surv:
        print("[mpnn] 0 survivors to design; exiting.")
        write_tsv(run / "designs_v2.tsv", [], ["arm", "design_id", "source_backbone", "length", "sequence", "ala_frac", "design_struct"])
        return

    mpnn_root = run / "mpnn"
    mpnn_root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="2")

    def run_one(r):
        sid = r["survivor_id"]
        pdb = r["survivor_pdb"]
        fa = mpnn_root / sid / "seqs" / f"{sid}.fa"
        if fa.exists():
            return sid
        L = int(r["binder_len"])
        red = " ".join(f"B{i}" for i in range(1, L + 1))
        cmd = [
            "bash", "-c", f'cd {MPNN_DIR} && exec "$@"', "_",
            "flock", "-s", "<DATA_ROOT>/tmp/gpu.lock", "taskset", "-c", "0-47,96-143",
            PY_MPNN, "run.py", "--model_type", "protein_mpnn", "--checkpoint_protein_mpnn", MPNN_WT,
            "--seed", str(zlib.crc32(sid.encode()) % 100000),
            "--pdb_path", pdb, "--out_folder", str(mpnn_root / sid),
            "--redesigned_residues", red, "--omit_AA", "CP",
            "--bias_AA", "C:-100,P:-100,A:-0.5",
            "--number_of_batches", str(a.n_seqs), "--batch_size", "1", "--temperature", str(a.temperature),
        ]
        subprocess.run(cmd, env=env, check=True, capture_output=True, text=True)
        return sid

    with ThreadPoolExecutor(max_workers=min(8, len(surv))) as ex:
        list(ex.map(run_one, surv))

    kept, dropped = [], []
    for r in surv:
        sid = r["survivor_id"]
        fa = mpnn_root / sid / "seqs" / f"{sid}.fa"
        recs = [ln.strip() for ln in fa.read_text().splitlines() if not ln.startswith(">")][1:]
        seen = set()
        kept_for_bb = 0
        for k, rec in enumerate(recs, 1):
            seq = rec.split(":")[-1]
            if seq in seen:
                continue
            seen.add(seq)
            viol = check_binder_sequence(seq, max_ala=a.max_ala, forbid_sequon=True)
            row = {
                "arm": r["arm"], "design_id": f"{sid}_s{k}", "source_backbone": sid,
                "length": len(seq), "sequence": seq, "ala_frac": round(seq.count("A") / len(seq), 4),
                "design_struct": r["survivor_pdb"],
            }
            if viol:
                dropped.append({**row, "violations": ",".join(viol)})
            else:
                kept.append(row)
                kept_for_bb += 1
                if a.keep_per_bb > 0 and kept_for_bb >= a.keep_per_bb:
                    break
    write_tsv(run / "designs_v2.tsv", kept)
    write_tsv(run / "designs_v2_dropped.tsv", dropped)
    print(f"[mpnn] survivors={len(surv)} -> kept={len(kept)} clean sequences (dropped={len(dropped)} for C/P, Ala>{a.max_ala}, or N-X-S/T)")


# ---------------- Stage 4: AF3 complex inputs ----------------
def stage_af3in(a) -> None:
    sys.path.insert(0, f"{H}/scripts/predict")
    from make_inputs import crop_a3m

    run = Path(a.run)
    designs = read_tsv(run / "designs_v2.tsv")
    out = run / "af3_in"
    out.mkdir(parents=True, exist_ok=True)
    prot = next(s["protein"] for s in json.loads(Path(a.msa_json).read_text())["sequences"] if "protein" in s)
    cropped = {}
    for arm, (lo, hi) in ARMS.items():
        tseq = prot["sequence"][lo - 26: hi - 26 + 1]
        tmsa = crop_a3m(prot["unpairedMsa"], lo - 26, hi - 26 + 1)
        assert tmsa.splitlines()[1] == tseq and tseq[SITE - lo] == "N", f"{arm}: cropped MSA mismatch"
        cropped[arm] = (tseq, tmsa)
    for r in designs:
        did = r["design_id"]
        af3_arm = a.af3_target_arm or r["arm"]
        tseq, tmsa = cropped[af3_arm]
        obj = {
            "name": did, "modelSeeds": [1], "dialect": "alphafold3", "version": 2,
            "sequences": [
                {"protein": {"id": "A", "sequence": tseq, "unpairedMsa": tmsa, "pairedMsa": "", "templates": []}},
                {"protein": {"id": "B", "sequence": r["sequence"], "unpairedMsa": f">query\n{r['sequence']}\n", "pairedMsa": "", "templates": []}},
            ],
        }
        (out / f"{did}.json").write_text(json.dumps(obj))
    print(f"[af3in] wrote {len(designs)} AF3 complex inputs to {out} (af3_target_arm={a.af3_target_arm or 'per-design'})")


# ---------------- Stage 5: Relax + generalized score ----------------
def _relax_chunk(args) -> list[dict]:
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
    groups = {"lj": lambda n: n.startswith("fa_lj"), "lk": lambda n: n.startswith("fa_lk") or n.startswith("lk_"),
              "hbond": lambda n: "hbond" in n, "elec": lambda n: "elec" in n}
    ctx_by_arm = {}
    rows = []
    os.makedirs(out_dir, exist_ok=True)
    for did, cif_path, arm in items:
        lo, hi = ARMS[arm]
        n_tgt = hi - lo + 1
        site_idx = SITE - lo
        out_pdb = f"{out_dir}/{did}.pdb"
        try:
            aa = load_any(cif_path, model=1)
            aa = aa[~np.isnan(aa.coord).any(1)]
            if arm not in ctx_by_arm:
                c = build_context_from_atom_array(prepare_tmol_atom_array(aa), dev, prepare_ligands=True, strict_ligands=True)
                ctx_by_arm[arm] = (c, create_score_function(dev, param_db=c.parameter_database))
            ctx, sfxn = ctx_by_arm[arm]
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


def stage_score(a) -> None:
    sys.path.insert(0, f"{H}/scripts/design")
    import biotite.structure as bs
    import biotite.structure.io as bsio
    import biotite.structure.io.pdb as pdbio
    import backbone_checks as bc
    import filter1b as f1b

    run = Path(a.run)
    designs = read_tsv(run / "designs_v2.tsv")
    af3_out = run / "af3_out"
    rel_dir = run / "relaxed"
    rel_dir.mkdir(parents=True, exist_ok=True)

    def load_ab_uniprot(p: Path, lo: int):
        arr = bsio.load_structure(str(p)) if p.suffix == ".cif" else pdbio.PDBFile.read(str(p)).get_structure(model=1)
        arr = arr[arr.element != "H"]
        t, b = arr[arr.chain_id == "A"].copy(), arr[arr.chain_id == "B"].copy()
        st_i = bs.get_residue_starts(t, add_exclusive_stop=True)
        for idx_r, (s0, s1) in enumerate(zip(st_i[:-1], st_i[1:])):
            t.res_id[s0:s1] = lo + idx_r
        return t, b

    def count_n624_contacts(tgt, bnd) -> int:
        sc_mask = f1b.sidechain_mask(tgt) & (tgt.res_id == SITE)
        sc_xyz = tgt.coord[sc_mask]
        b_st = bs.get_residue_starts(bnd, add_exclusive_stop=True)
        return sum(
            float(np.sqrt(((bnd.coord[b0:b1][:, None, :] - sc_xyz[None, :, :]) ** 2).sum(-1)).min()) <= 4.5
            for b0, b1 in zip(b_st[:-1], b_st[1:])
        )

    # 0. Compute unrelaxed AF3 metrics once (fast CPU pass; cached design_struct per backbone)
    design_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    pre_metrics: dict[str, dict] = {}
    for d in designs:
        did = d["design_id"]
        d_lo, _ = ARMS[d["arm"]]
        af3_arm = a.af3_target_arm or d.get("af3_arm") or d["arm"]
        a_lo, a_hi = ARMS[af3_arm]
        sj_path = af3_out / did / f"{did}_summary_confidences.json"
        cj_path = af3_out / did / f"{did}_confidences.json"
        cif_path = af3_out / did / f"{did}_model.cif"
        if not (sj_path.exists() and cj_path.exists() and cif_path.exists()):
            continue
        sj = json.loads(sj_path.read_text())
        cj = json.loads(cj_path.read_text())
        pae = np.asarray(cj["pae"], dtype=np.float64)
        n_tgt = a_hi - a_lo + 1
        ipsae_min, ipsae_max = ipsae_pair(pae, n_tgt)
        pl = np.asarray(cj["atom_plddts"], dtype=np.float64)
        ch_ids = np.asarray(cj["atom_chain_ids"])
        m_pae = sj["chain_pair_pae_min"]
        min_ipae = float(min(m_pae[0][1], m_pae[1][0]))
        binder_ptm = float(sj["chain_ptm"][1])

        d_key = (d["design_struct"], d_lo)
        if d_key not in design_cache:
            dt, db = load_ab_uniprot(Path(d["design_struct"]), d_lo)
            design_cache[d_key] = (
                dt.coord[(dt.res_id >= S4_LO) & (dt.res_id <= S4_HI) & (dt.atom_name == "CA")],
                db.coord[db.atom_name == "CA"],
            )
        dt_s4, db_ca = design_cache[d_key]
        rt, rb = load_ab_uniprot(cif_path, a_lo)
        rt_s4 = rt.coord[(rt.res_id >= S4_LO) & (rt.res_id <= S4_HI) & (rt.atom_name == "CA")]
        R_r, pc_r, qc_r = kabsch(rt_s4, dt_s4)
        rmsd_bnd = rmsd_no_fit((rb.coord[rb.atom_name == "CA"] - pc_r) @ R_r + qc_r, db_ca)
        n_c45_unrel = count_n624_contacts(rt, rb)
        pre_metrics[did] = {
            "af3_arm": af3_arm,
            "ptm": float(sj["ptm"]), "iptm": float(sj["iptm"]), "binder_ptm": binder_ptm, "min_ipae": min_ipae,
            "plddt_binder": float(pl[ch_ids == "B"].mean()), "ipsae_min": ipsae_min, "ipsae_max": ipsae_max,
            "rmsd_binder_ca": rmsd_bnd, "n_c45_unrelaxed": n_c45_unrel,
        }

    # Optional prepass filter before tmol FastRelax
    if a.relax_only_prepass:
        prepass_ids = {
            did for did, m in pre_metrics.items()
            if m["binder_ptm"] >= 0.75 and m["rmsd_binder_ca"] <= 3.5 and m["n_c45_unrelaxed"] >= 1
        }
        selected_ids = set(prepass_ids)
        if len(selected_ids) < 10:
            ranked = sorted(pre_metrics.keys(), key=lambda k: -pre_metrics[k]["ipsae_min"])
            for k in ranked:
                selected_ids.add(k)
                if len(selected_ids) >= 10:
                    break
        print(f"[score] prepass filter: {len(prepass_ids)} passed (binder_ptm>=0.75, rmsd<=3.5, n_c45>=1); "
              f"relaxing {len(selected_ids)}/{len(pre_metrics)} AF3 complexes")
    else:
        selected_ids = set(pre_metrics.keys())

    # 1. Relax unfinished or previously-errored selected AF3 models in chunks under GPU lock
    tmol_tsv = run / "tmol_relaxed_v2.tsv"
    tmol_map = {r["design_id"]: r for r in read_tsv(tmol_tsv)}
    todo = []
    for d in designs:
        did = d["design_id"]
        if did not in selected_ids:
            continue
        af3_arm = pre_metrics[did]["af3_arm"]
        cif = af3_out / did / f"{did}_model.cif"
        if cif.exists() and (not (rel_dir / f"{did}.pdb").exists() or did not in tmol_map or tmol_map[did].get("relax_error")):
            todo.append((did, str(cif), af3_arm))
    if todo:
        chunks = [todo[i:i + 6] for i in range(0, len(todo), 6)]
        print(f"[score] relaxing {len(todo)} AF3 complexes across {len(chunks)} chunks...")
        with ProcessPoolExecutor(max_workers=min(a.workers, len(chunks))) as ex:
            for part in ex.map(_relax_chunk, [(ch, str(rel_dir)) for ch in chunks]):
                for r in part:
                    tmol_map[r["design_id"]] = r
        write_tsv(tmol_tsv, list(tmol_map.values()))

    refs = load_intact_refs()
    rows = []
    for d in designs:
        did = d["design_id"]
        if did not in pre_metrics:
            rows.append({**d, "status": "af3_missing"})
            continue
        pm = pre_metrics[did]
        if did not in selected_ids:
            rows.append({**d, **pm, "status": "prepass_filtered", "v2_soft_pass": 0, "v2_complex_pass": 0})
            continue
        rel_pdb = rel_dir / f"{did}.pdb"
        tm = tmol_map.get(did, {})
        if not rel_pdb.exists() or tm.get("relax_error"):
            rows.append({**d, **pm, "status": tm.get("relax_error") or "relax_missing"})
            continue

        a_lo, _ = ARMS[pm["af3_arm"]]
        xt, xb = load_ab_uniprot(rel_pdb, a_lo)
        xt_s4 = xt.coord[(xt.res_id >= S4_LO) & (xt.res_id <= S4_HI) & (xt.atom_name == "CA")]

        # Post-relax geometry, N624 SASA burial, N624 contact, and intact multi-domain clash check
        chk = bc.one(str(rel_pdb))
        s_alone = f1b.sasa_atoms(xt)
        s_b_alone = f1b.sasa_atoms(xb)
        s_cx = f1b.sasa_atoms(bs.concatenate([xt, xb]))
        sc = f1b.sidechain_mask(xt) & (xt.res_id == SITE)
        bur_624 = f1b.buried_fraction(float(s_alone[sc].sum()), float(s_cx[:len(xt)][sc].sum()))
        bsa = float(s_alone.sum() + s_b_alone.sum() - s_cx.sum())
        n_c45 = count_n624_contacts(xt, xb)
        prox = f1b.fold_proxies(xb)
        cl = eval_intact_clashes(xt_s4, xb.coord, xb.coord[xb.atom_name == "CA"], refs)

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
            **d, "status": "ok", **pm,
            "n_binder_res_4.5A_N624sc": n_c45, "n624_buried_frac": bur_624,
            "E_n624_10A": e_n624, "bsa_interface": bsa, "binder_intra_fa_per_res": intra,
            "fold_proxies_ok": fold_ok, "bind_pass": bind_ok, "both_pass_0.7": both_07, "rfd4_pass": rfd4_pass,
            **cl, "v2_soft_pass": v2_soft_pass, "v2_complex_pass": v2_complex_pass,
        })
    write_tsv(run / "master_v2.tsv", rows)
    for arm in a.arms.split(","):
        ok = [r for r in rows if r["arm"] == arm and r.get("status") == "ok"]
        pf = [r for r in rows if r["arm"] == arm and r.get("status") == "prepass_filtered"]
        if not ok:
            print(f"[score] {arm}: 0 ok rows (prepass_filtered={len(pf)})")
            continue
        print(f"[score] {arm}: ok={len(ok)} (prepass_filtered={len(pf)}) | rfd4_pass={sum(r['rfd4_pass'] for r in ok)} | "
              f"both_pass@0.7={sum(r['both_pass_0.7'] for r in ok)} | intact_clash_ok={sum(r['intact_clash_ok'] for r in ok)} | "
              f"v2_soft_pass={sum(r['v2_soft_pass'] for r in ok)} | v2_complex_pass={sum(r['v2_complex_pass'] for r in ok)}")


# ---------------- Stage 6: AF3 monomer fold gate on complex passers ----------------
def stage_mono_in(a) -> None:
    run = Path(a.run)
    rows = [r for r in read_tsv(run / "master_v2.tsv") if r.get("status") == "ok"]
    cands = [r for r in rows if r.get("v2_soft_pass") == "1" or r.get("v2_complex_pass") == "1"]
    if not cands and rows:   # dry-run fallback: check top 6 by ipsae_min so monomer stage is smoke-tested end-to-end
        rows.sort(key=lambda r: -float(r["ipsae_min"]))
        cands = rows[:6]
    out = run / "af3_mono_in"
    out.mkdir(parents=True, exist_ok=True)
    for r in cands:
        did, seq = r["design_id"], r["sequence"]
        obj = {
            "name": did, "modelSeeds": [1], "dialect": "alphafold3", "version": 2,
            "sequences": [{"protein": {"id": "B", "sequence": seq, "unpairedMsa": f">query\n{seq}\n", "pairedMsa": "", "templates": []}}],
        }
        (out / f"{did}.json").write_text(json.dumps(obj))
    print(f"[mono_in] wrote {len(cands)} monomer AF3 inputs to {out}")


def stage_mono_score(a) -> None:
    import biotite.structure.io as bsio
    import biotite.structure.io.pdb as pdbio

    run = Path(a.run)
    rows = read_tsv(run / "master_v2.tsv")
    mono_out = run / "af3_mono_out"
    rel_dir = run / "relaxed"
    for r in rows:
        did = r["design_id"]
        sj_p = mono_out / did / f"{did}_summary_confidences.json"
        cj_p = mono_out / did / f"{did}_confidences.json"
        cif_p = mono_out / did / f"{did}_model.cif"
        rel_p = rel_dir / f"{did}.pdb"
        if not (sj_p.exists() and cj_p.exists() and cif_p.exists() and rel_p.exists()):
            r["mono_plddt"] = r["mono_rmsd_to_bound"] = ""
            r["mono_fold_ok"] = ""
            r["v2_final_pass"] = 0
            continue
        cj = json.loads(cj_p.read_text())
        mpl = float(np.mean(cj["atom_plddts"]))
        mc = bsio.load_structure(str(cif_p))
        mc = mc[(mc.element != "H") & (mc.chain_id == "B") & (mc.atom_name == "CA")]
        xb = pdbio.PDBFile.read(str(rel_p)).get_structure(model=1)
        xb = xb[(xb.element != "H") & (xb.chain_id == "B") & (xb.atom_name == "CA")]
        R, pc, qc = kabsch(mc.coord, xb.coord)
        mrmsd = rmsd_no_fit((mc.coord - pc) @ R + qc, xb.coord)
        mok = int(mpl >= 80.0 and mrmsd <= 2.0)
        r["mono_plddt"] = round(mpl, 2)
        r["mono_rmsd_to_bound"] = round(mrmsd, 3)
        r["mono_fold_ok"] = mok
        r["v2_final_pass"] = int(r.get("v2_complex_pass") == "1" and mok)
    write_tsv(run / "master_v2.tsv", rows)
    fin = [r for r in rows if str(r.get("v2_final_pass")) == "1"]
    soft_fin = [r for r in rows if str(r.get("v2_soft_pass")) == "1" and str(r.get("mono_fold_ok")) == "1"]
    print(f"[mono_score] FINAL strict passers={len(fin)} ({len({r['source_backbone'] for r in fin})} BBs) | "
          f"soft+mono passers={len(soft_fin)} ({len({r['source_backbone'] for r in soft_fin})} BBs)")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["prep", "filter", "mpnn", "af3in", "score", "mono_in", "mono_score"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--arms", default="arm1,arm2")
    ap.add_argument("--af3-target-arm", default="", choices=["", *ARMS.keys()])
    ap.add_argument("--relax-only-prepass", action="store_true")
    ap.add_argument("--full-cif", default=FULL_CIF)
    ap.add_argument("--msa-json", default=MSA_JSON)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--min-buried", type=float, default=0.75)
    ap.add_argument("--min-ipsae", type=float, default=0.65)
    ap.add_argument("--n-seqs", type=int, default=12)
    ap.add_argument("--keep-per-bb", type=int, default=8)
    ap.add_argument("--max-survivors", type=int, default=0)
    ap.add_argument("--max-ala", type=float, default=0.25)
    ap.add_argument("--temperature", type=float, default=0.15)
    a = ap.parse_args(argv)
    t0 = time.time()
    globals()[f"stage_{a.stage}"](a)
    print(f"[{a.stage}] wall={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
