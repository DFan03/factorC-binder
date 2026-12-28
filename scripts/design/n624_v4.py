"""N624 v4 intact-context SolubleMPNN production pipeline.

Builds on v1-v3 and the head-to-head SolubleMPNN benchmark (`n624_v2_soluble.py`),
importing core geometry, intact-clash, and sequence-check utilities from `n624_v2.py`.

Key v4 design choices:
- Stage 1-2 (`prep` + RFD4 `gen`): `arm2` (436-650, 215 aa CTLD+Neck+Sushi4+C-flank),
  intact-SASA hotspots (`598,599,622,623,624,626,627,628`), binder contig `60-100 aa`.
- Stage 3 (`filter`): raw geometry + `n_c45 >= 1` + `n624_buried_frac >= 0.75` +
  4-model intact clash screen (`intact_clash_ok == 1` across `af3_full`, `af3_ctld`,
  `boltz_ctld`, `af3_s4s5`).
- Stage 4 (`mpnn` + `af3in` + `af3`): SolubleMPNN-only (`solublempnn_v_48_020.pt`,
  T=0.15, 12 batches, `--omit_AA CP`, `--bias_AA "C:-100,P:-100,A:-0.5"`, hard 0 C/P,
  Ala <= 0.25, 0 N-X-S/T sequons, keep<=8/BB, round-robin cap) + clean `Sushi4` (574-636) AF3.
- Stage 5 (`score`): strict pre-relax gate (`intact_clash_ok == 1 & n_c45 >= 1 &
  buried >= 0.60`, NO unburied `gate2` bypass) -> `tmol FastRelax` (lo=574, hi=636) ->
  hard post-relax `v4_buried_intact_pass` gate (`fold_proxies_ok == 1 & bind_pass == 1 &
  intact_clash_ok == 1`, enforcing `n624_buried_frac >= 0.75`).
- Stage 6-7 (`mono`, `ctld`, `reglyco`, `pse`, `report`): ONLY `v4_buried_intact_pass == 1`
  designs advance to monomer AF3, `arm2` CTLD competition (`arm2_n_c45 >= 2` and
  `arm2_n624_buried >= 0.75`), ReGlyco v2, and `.pse` rendering (`mono_fold_ok == 1` too).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import subprocess
import sys
import time
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import n624_v2 as v2

S4_LO, S4_HI = 574, 636
ARM2_LO, ARM2_HI = 436, 650
SITE = v2.SITE
H = v2.H
MPNN_DIR = v2.MPNN_DIR
SOL_MPNN_WT = "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/solublempnn_v_48_020.pt"
PY_MPNN = v2.PY_MPNN
PY_RFD4 = v2.PY_RFD4

MASTER_COLS = [
    "arm", "design_id", "source_backbone", "mpnn_model", "length", "sequence", "ala_frac", "design_struct",
    "status", "af3_arm", "ptm", "iptm", "binder_ptm", "min_ipae", "plddt_binder", "ipsae_min", "ipsae_max",
    "rmsd_binder_ca", "n_c45_unrelaxed", "n624_buried_unrelaxed",
    "n_binder_res_4.5A_N624sc", "n624_buried_frac", "E_n624_10A", "bsa_interface", "binder_intra_fa_per_res",
    "af3_full_hv25", "af3_full_ca38", "af3_ctld_hv25", "af3_ctld_ca38",
    "boltz_ctld_hv25", "boltz_ctld_ca38", "af3_s4s5_hv25", "af3_s4s5_ca38",
    "chai_ctld_hv25", "chai_ctld_ca38", "intact_clash_ok", "all3_ca_ok",
    "fold_proxies_ok", "bind_pass", "v4_buried_intact_pass", "both_pass_0.7", "rfd4_pass",
    "v4_soft_pass", "v4_complex_pass",
    "mono_plddt", "mono_rmsd_to_bound", "mono_fold_ok", "v4_final_pass",
    "arm2_iptm", "arm2_ipsae_min", "arm2_min_ipae", "arm2_n_c45", "arm2_n624_buried",
    "arm2_stays_on_n624", "arm2_docked_region",
    "reglyco_v2_frac17", "reglyco_v2_frac17_mean", "reglyco_n_glycans_blocked", "reglyco_n_glycans_total",
]

_WORKER_REFS = None


def _init_refs():
    global _WORKER_REFS
    _WORKER_REFS = v2.load_intact_refs()


def _is_buried_intact_passer(r: dict) -> bool:
    return (
        r.get("status") == "ok"
        and str(r.get("v4_buried_intact_pass")) == "1"
        and str(r.get("bind_pass")) == "1"
        and str(r.get("fold_proxies_ok")) == "1"
        and str(r.get("intact_clash_ok")) == "1"
    )


def _crop_target_from_msa(msa_json: str, lo: int, hi: int) -> tuple[str, str]:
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


# ---------------- Stage 1: prep (arm2 with 60-100 aa contig) ----------------
def stage_prep(a) -> None:
    from Bio.PDB import MMCIFParser, PDBIO, Select
    from Bio.PDB.SASA import ShrakeRupley

    run = Path(a.run)
    tdir = run / "target"
    tdir.mkdir(parents=True, exist_ok=True)
    st = MMCIFParser(QUIET=True).get_structure("full", a.full_cif)[0]
    chain = next(st.get_chains())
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
    hotspots = v2.select_intact_hotspots(u_list, ca_xyz, sasa_map, SITE, radius=10.0, sasa_min=20.0)
    hot_str = ",".join(map(str, hotspots))
    (tdir / "hotspots_v4.txt").write_text(hot_str + "\n")
    v2.write_tsv(tdir / "epitope_N624_v4.tsv", [
        {"resnum": u, "resname": res_map[u].get_resname(),
         "ca_dist_N624": round(float(np.linalg.norm(res_map[u]["CA"].coord - res_map[SITE]["CA"].coord)), 2),
         "intact_sasa": round(sasa_map[u], 1), "is_hotspot": int(u in hotspots)}
        for u in range(S4_LO, S4_HI + 1)
    ])

    tpl_path = REPO_ROOT / "configs" / "design" / "rfd4_N624_v4.yaml"
    tpl = tpl_path.read_text()
    assert 'contig: "60-100, /0,' in tpl, f"expected 60-100 aa contig in {tpl_path}"

    lo, hi = ARM2_LO, ARM2_HI

    class ArmSelect(Select):
        def accept_residue(self, res):
            return lo <= res.id[1] <= hi and res.id[0] == " "

    pdb_path = tdir / f"target_arm2_{lo}-{hi}.pdb"
    cif_stem = tdir / f"target_arm2_{lo}-{hi}"
    io = PDBIO()
    io.set_structure(chain)
    io.save(str(pdb_path), ArmSelect())
    subprocess.run([PY_RFD4, f"{H}/scripts/design/pdb_to_cif.py", str(pdb_path), str(cif_stem)], check=True)
    cif_file = Path(str(cif_stem) + ".cif")
    label_for_u = v2._map_auth_to_label_seq_id(cif_file)
    assert label_for_u[lo] and label_for_u[hi] and label_for_u[SITE], f"missing label_seq_id mapping in {cif_file}"
    contig_a = f"A{label_for_u[lo]}-{label_for_u[hi]}"
    hot_labels = ",".join(str(label_for_u[u]) for u in hotspots)
    spec_dir = run / "arm2"
    spec_dir.mkdir(parents=True, exist_ok=True)
    spec = (tpl.replace("__TARGET_CIF__", str(cif_file))
               .replace("__CONTIG__", contig_a)
               .replace("__HOTSPOTS__", hot_labels))
    (spec_dir / "spec.yaml").write_text(spec)
    print(f"[v4:prep] arm2 ({lo}-{hi}, {hi - lo + 1} aa, contig 60-100 aa): contig={contig_a} "
          f"hotspots(UniProt)={hot_str} -> label_seq_id={hot_labels}")


def _backbone_fold_proxies(bnd) -> dict:
    """Sequence-agnostic 3D backbone proxies (never asserts hyd.sum()>0 on RFD4 placeholder sequences)."""
    import biotite.structure as bs

    n = int(bs.get_residue_count(bnd))
    rg = float(np.sqrt(((bnd.coord - bnd.coord.mean(0)) ** 2).sum(1).mean()))
    sse = bs.annotate_sse(bnd)
    return {
        "n_res": n,
        "rg_ratio": rg / (2.2 * (n ** 0.38)),
        "sse_frac": float(np.isin(sse, ["a", "b"]).mean()),
    }


def _filter_one_pdb_v4(args) -> dict:
    """Fault-isolated raw RFD4 backbone filter (geometry + N624 contact/burial; no sequence AA assertions)."""
    pdb_path, arm, lo, hi = args
    name = v2.shard_design_name(pdb_path)
    try:
        import biotite.structure as bs
        import biotite.structure.io.pdb as pdbio
        import backbone_checks as bc
        import filter1b as f1b

        n_tgt = hi - lo + 1
        chk = bc.one(str(pdb_path))
        a = pdbio.PDBFile.read(str(pdb_path)).get_structure(model=1)
        a = a[a.element != "H"]
        tgt, bnd = a[a.chain_id == "A"].copy(), a[a.chain_id == "B"].copy()
        if bs.get_residue_count(tgt) != n_tgt:
            return {"design": name, "arm": arm, "error": f"target_len={bs.get_residue_count(tgt)}!={n_tgt}"}
        starts = bs.get_residue_starts(tgt, add_exclusive_stop=True)
        for idx_r, (s0, s1) in enumerate(zip(starts[:-1], starts[1:])):
            tgt.res_id[s0:s1] = lo + idx_r
        m624 = (tgt.res_id == SITE) & (tgt.atom_name == "CA")
        if m624.sum() != 1 or tgt.res_name[m624][0] != "ASN":
            return {"design": name, "arm": arm, "error": "site_624_not_ASN"}

        s_alone = f1b.sasa_atoms(tgt)
        s_b_alone = f1b.sasa_atoms(bnd)
        s_cx = f1b.sasa_atoms(bs.concatenate([tgt, bnd]))
        sc = f1b.sidechain_mask(tgt)
        n624_sc = sc & (tgt.res_id == SITE)
        bur_624 = f1b.buried_fraction(float(s_alone[n624_sc].sum()), float(s_cx[: len(tgt)][n624_sc].sum()))
        bsa = float(s_alone.sum() + s_b_alone.sum() - s_cx.sum())

        sc_xyz = tgt.coord[n624_sc]
        b_starts = bs.get_residue_starts(bnd, add_exclusive_stop=True)
        n_c45 = sum(
            float(np.sqrt(((bnd.coord[b0:b1][:, None, :] - sc_xyz[None, :, :]) ** 2).sum(-1)).min()) <= 4.5
            for b0, b1 in zip(b_starts[:-1], b_starts[1:])
        )
        prox = _backbone_fold_proxies(bnd)
        s4_ca = tgt.coord[(tgt.res_id >= S4_LO) & (tgt.res_id <= S4_HI) & (tgt.atom_name == "CA")]
        bnd_ca = bnd.coord[bnd.atom_name == "CA"]
        return {
            "design": name, "arm": arm, "binder_len": prox["n_res"],
            "bond_ok": chk["bond_ok"], "chiral_ok": chk["chiral_ok"], "clash_ok": chk["clash_ok"], "sse_ok": chk["sse_ok"],
            "sse_frac": prox["sse_frac"], "rg_ratio": prox["rg_ratio"], "rg_ok": int(prox["rg_ratio"] <= 1.5),
            "n_binder_res_4.5A_N624sc": n_c45, "n624_buried_frac": bur_624, "bsa_interface": bsa,
            "_s4_ca": s4_ca, "_bnd_hv": bnd.coord, "_bnd_ca": bnd_ca, "pdb_path": str(pdb_path),
        }
    except Exception as exc:
        return {"design": name, "arm": arm, "error": repr(exc)[:200]}


# ---------------- Stage 3: filter raw RFD4 arm2 backbones ----------------
def stage_filter(a) -> None:
    sys.path.insert(0, f"{H}/scripts/design")
    run = Path(a.run)
    refs = v2.load_intact_refs()
    pdbs = sorted(glob.glob(str(run / "arm2" / "shard*/complexes/*.pdb")))
    all_rows, surv = [], []
    if pdbs:
        with ProcessPoolExecutor(max_workers=min(a.workers, len(pdbs))) as ex:
            raw = list(ex.map(_filter_one_pdb_v4, [(p, "arm2", ARM2_LO, ARM2_HI) for p in pdbs]))
        for r in raw:
            if "error" in r:
                all_rows.append(r)
                continue
            s4_ca, bh, bc_xyz = r.pop("_s4_ca"), r.pop("_bnd_hv"), r.pop("_bnd_ca")
            r.update(v2.eval_intact_clashes(s4_ca, bh, bc_xyz, refs))
            geom_ok = int(r["bond_ok"] and r["chiral_ok"] and r["clash_ok"] and r["sse_ok"] and r["rg_ok"])
            site_ok = int(r["n_binder_res_4.5A_N624sc"] >= 1 and r["n624_buried_frac"] >= a.min_buried)
            r["geom_ok"] = geom_ok
            r["site_ok"] = site_ok
            r["survivor"] = int(geom_ok and site_ok and r["intact_clash_ok"])
            all_rows.append(r)
            if r["survivor"]:
                surv.append(r)

    ok_rows = [x for x in all_rows if "error" not in x]
    v2.write_tsv(run / "filter_v4.tsv", all_rows)
    sv_dir = run / "survivors"
    sv_dir.mkdir(parents=True, exist_ok=True)
    for r in surv:
        dst = sv_dir / f"{r['arm']}_{r['design']}.pdb"
        if not dst.exists():
            dst.write_bytes(Path(r["pdb_path"]).read_bytes())
        r["survivor_id"] = f"{r['arm']}_{r['design']}"
        r["survivor_pdb"] = str(dst)
    v2.write_tsv(run / "survivors_v4.tsv", surv)
    print(
        f"[v4:filter] arm2 total={len(ok_rows)} geom_ok={sum(x['geom_ok'] for x in ok_rows)} "
        f"site_ok={sum(x['site_ok'] for x in ok_rows)} intact_clash_ok={sum(x['intact_clash_ok'] for x in ok_rows)} "
        f"all3_ca_ok={sum(x['all3_ca_ok'] for x in ok_rows)} -> SURVIVORS={len(surv)}"
    )


# ---------------- Stage 4a: SolubleMPNN-only + round-robin cap ----------------
def stage_mpnn(a) -> None:
    run = Path(a.run)
    surv = v2.read_tsv(run / "survivors_v4.tsv")
    surv = [r for r in surv if r.get("arm") == "arm2"]
    surv.sort(key=lambda r: (
        -int(r["all3_ca_ok"]),
        -float(r["n624_buried_frac"]),
        -int(r["n_binder_res_4.5A_N624sc"]),
        -float(r["bsa_interface"]),
    ))
    if a.max_survivors > 0:
        surv = surv[: a.max_survivors]

    cols = ["arm", "design_id", "source_backbone", "mpnn_model", "length", "sequence", "ala_frac", "design_struct"]
    drp_cols = cols + ["violations"]
    if not surv:
        print("[v4:mpnn] 0 survivors to design; exiting.")
        v2.write_tsv(run / "designs_v4.tsv", [], cols)
        v2.write_tsv(run / "designs_v4_dropped.tsv", [], drp_cols)
        return

    assert os.path.exists(SOL_MPNN_WT), f"Missing SolubleMPNN weights: {SOL_MPNN_WT}"
    mpnn_root = run / "mpnn"
    mpnn_root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="2")

    print(
        f"[v4:mpnn] SolubleMPNN-only: {a.n_seqs} seqs/BB across {len(surv)} survivors "
        f"(T={a.temperature}, keep<={a.keep_per_bb}/BB, cap<={a.max_af3} total)"
    )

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

    per_bb_clean: list[list[dict]] = []
    dropped: list[dict] = []
    reason_counts: Counter[str] = Counter()
    total_gen = 0
    for r in surv:
        sid = r["survivor_id"]
        fa = mpnn_root / sid / "seqs" / f"{sid}.fa"
        recs = [ln.strip() for ln in fa.read_text().splitlines() if not ln.startswith(">")][1:]
        seen_seq: set[str] = set()
        clean_bb: list[dict] = []
        for k, rec in enumerate(recs, 1):
            total_gen += 1
            seq = rec.split(":")[-1]
            row = {
                "arm": r["arm"],
                "design_id": f"{sid}_sol{k}",
                "source_backbone": sid,
                "mpnn_model": "soluble",
                "length": len(seq),
                "sequence": seq,
                "ala_frac": round(seq.count("A") / len(seq), 4),
                "design_struct": r["survivor_pdb"],
            }
            if seq in seen_seq:
                reason_counts["duplicate"] += 1
                dropped.append({**row, "violations": "duplicate"})
                continue
            seen_seq.add(seq)
            viol = v2.check_binder_sequence(seq, max_ala=a.max_ala, forbid_sequon=True)
            if viol:
                vstr = ",".join(viol)
                reason_counts[vstr] += 1
                dropped.append({**row, "violations": vstr})
            elif a.keep_per_bb > 0 and len(clean_bb) >= a.keep_per_bb:
                reason_counts["over_cap"] += 1
                dropped.append({**row, "violations": f"over_cap{a.keep_per_bb}"})
            else:
                assert "C" not in seq and "P" not in seq, f"C/P violation in {row['design_id']}"
                clean_bb.append(row)
        if clean_bb:
            per_bb_clean.append(clean_bb)

    # Round-robin across ranked survivors to cap total AF3 inputs at a.max_af3
    kept: list[dict] = []
    max_depth = max((len(lst) for lst in per_bb_clean), default=0)
    for idx in range(max_depth):
        for lst in per_bb_clean:
            if idx < len(lst):
                kept.append(lst[idx])
                if a.max_af3 > 0 and len(kept) >= a.max_af3:
                    break
        if a.max_af3 > 0 and len(kept) >= a.max_af3:
            break

    n_cys = sum(r["sequence"].count("C") for r in kept)
    n_pro = sum(r["sequence"].count("P") for r in kept)
    assert n_cys == 0 and n_pro == 0, f"Hard 0 Cys / 0 Pro check failed: C={n_cys}, P={n_pro}"

    n_bbs = len({r["source_backbone"] for r in kept})
    v2.write_tsv(run / "designs_v4.tsv", kept, cols)
    v2.write_tsv(run / "designs_v4_dropped.tsv", dropped, drp_cols)
    print(
        f"[v4:mpnn] survivors={len(surv)} generated={total_gen} -> kept={len(kept)} "
        f"({n_bbs} BBs; 0 C, 0 P verified) | dropped={len(dropped)} breakdown={dict(sorted(reason_counts.items()))}"
    )


# ---------------- Stage 4a-2: AF3 Sushi4 (574-636) complex inputs ----------------
def stage_af3in(a) -> None:
    run = Path(a.run)
    designs = v2.read_tsv(run / "designs_v4.tsv")
    out = run / "af3_in"
    out.mkdir(parents=True, exist_ok=True)
    tseq, tmsa = _crop_target_from_msa(a.msa_json, S4_LO, S4_HI)
    assert len(tseq) == 63 and tseq[47:53] == "CTTNGT", f"unexpected Sushi4 sequence: {tseq}"
    for r in designs:
        did = r["design_id"]
        obj = {
            "name": did, "modelSeeds": [1], "dialect": "alphafold3", "version": 2,
            "sequences": [
                {"protein": {"id": "A", "sequence": tseq, "unpairedMsa": tmsa, "pairedMsa": "", "templates": []}},
                {"protein": {"id": "B", "sequence": r["sequence"], "unpairedMsa": f">query\n{r['sequence']}\n", "pairedMsa": "", "templates": []}},
            ],
        }
        (out / f"{did}.json").write_text(json.dumps(obj))
    print(f"[v4:af3in] wrote {len(designs)} clean Sushi4 (574-636, 63 aa) AF3 inputs to {out}")


# ---------------- Stage 5: Pre-score + tmol FastRelax + Strict Buried Gate ----------------
def _prescore_one(args) -> tuple[str, dict | None]:
    d, af3_out_str, dt_s4, db_ca = args
    sys.path.insert(0, f"{H}/scripts/design")
    import biotite.structure as bs
    import filter1b as f1b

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
    n_c45_unrel = _count_n624_contacts(rt, rb)

    s_alone = f1b.sasa_atoms(rt)
    s_cx = f1b.sasa_atoms(bs.concatenate([rt, rb]))
    sc_mask = f1b.sidechain_mask(rt) & (rt.res_id == SITE)
    bur_unrel = f1b.buried_fraction(float(s_alone[sc_mask].sum()), float(s_cx[: len(rt)][sc_mask].sum()))

    cl = v2.eval_intact_clashes(rt_s4, rb.coord, rb.coord[rb.atom_name == "CA"], _WORKER_REFS)
    return did, {
        "af3_arm": "s4",
        "ptm": float(sj["ptm"]),
        "iptm": float(sj["iptm"]),
        "binder_ptm": binder_ptm,
        "min_ipae": min_ipae,
        "plddt_binder": float(pl[ch_ids == "B"].mean()),
        "ipsae_min": ipsae_min,
        "ipsae_max": ipsae_max,
        "rmsd_binder_ca": rmsd_bnd,
        "n_c45_unrelaxed": n_c45_unrel,
        "n624_buried_unrelaxed": bur_unrel,
        **cl,
    }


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


def is_prerelax_candidate(m: dict, min_pre_buried: float = 0.60) -> bool:
    """Strict pre-relax filter: intact-clean, on-site N624 contact, and buried >= 0.60 (NO unburied gate2 bypass)."""
    return (
        int(m.get("intact_clash_ok", 0)) == 1
        and int(m.get("n_c45_unrelaxed", 0)) >= 1
        and float(m.get("n624_buried_unrelaxed", 0.0)) >= min_pre_buried
    )


def compute_v4_postrelax_gates(
    *,
    fold_ok: int,
    n_c45: int,
    e_n624: float,
    bur_624: float,
    intact_clash_ok: int,
    ptm: float,
    plddt_binder: float,
    binder_ptm: float,
    min_ipae: float,
    rmsd_bnd: float,
    ipsae_min: float,
    min_buried: float = 0.75,
    min_ipsae: float = 0.65,
) -> dict[str, int]:
    """Compute post-relax v4 gates, enforcing buried-binding (`bur_624 >= min_buried`) & intact clash rules."""
    bind_pass = int(n_c45 >= 1 and e_n624 < 0.0 and bur_624 >= min_buried)
    v4_buried_intact_pass = int(fold_ok == 1 and bind_pass == 1 and intact_clash_ok == 1)
    rfd4_pass = int(binder_ptm >= 0.80 and min_ipae <= 1.5 and rmsd_bnd <= 2.5)
    both_07 = int(fold_ok == 1 and bind_pass == 1 and ptm >= 0.70 and plddt_binder >= 70.0)
    v4_soft_pass = int(
        v4_buried_intact_pass == 1 and binder_ptm >= 0.80 and min_ipae <= 2.0 and rmsd_bnd <= 2.5 and ipsae_min >= 0.60
    )
    v4_complex_pass = int(
        v4_buried_intact_pass == 1 and rfd4_pass == 1 and ipsae_min >= min_ipsae
    )
    return {
        "bind_pass": bind_pass,
        "v4_buried_intact_pass": v4_buried_intact_pass,
        "rfd4_pass": rfd4_pass,
        "both_pass_0.7": both_07,
        "v4_soft_pass": v4_soft_pass,
        "v4_complex_pass": v4_complex_pass,
    }


def stage_score(a) -> None:
    sys.path.insert(0, f"{H}/scripts/design")
    import biotite.structure as bs
    import backbone_checks as bc
    import filter1b as f1b

    run = Path(a.run)
    designs = v2.read_tsv(run / "designs_v4.tsv")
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

    work_items = [(d, str(af3_out), design_cache[d["design_struct"]][0], design_cache[d["design_struct"]][1]) for d in designs]
    pre_metrics: dict[str, dict] = {}
    if work_items:
        with ProcessPoolExecutor(max_workers=min(a.cpu_workers, len(work_items)), initializer=_init_refs) as ex:
            for did, pm in ex.map(_prescore_one, work_items):
                if pm is not None:
                    pre_metrics[did] = pm

    # Strict pre-relax selection: intact_clash_ok==1 & n_c45>=1 & buried_unrelaxed>=0.60 (no gate2 bypass)
    eligible = [did for did, m in pre_metrics.items() if is_prerelax_candidate(m, a.min_pre_buried)]
    eligible.sort(key=lambda k: (-pre_metrics[k]["ipsae_min"], -pre_metrics[k]["iptm"], pre_metrics[k]["min_ipae"]))
    selected_list = eligible[: a.max_relax] if a.max_relax > 0 else eligible
    selected_ids = set(selected_list)
    print(
        f"[v4:score] prescored={len(pre_metrics)}/{len(designs)} | "
        f"prerelax_eligible(intact+c45+bur>={a.min_pre_buried:.2f})={len(eligible)} | "
        f"selected_for_relax={len(selected_ids)} (cap={a.max_relax})"
    )

    tmol_tsv = run / "tmol_relaxed_v4.tsv"
    tmol_map = {r["design_id"]: r for r in v2.read_tsv(tmol_tsv)}
    todo = []
    for did in selected_list:
        cif = af3_out / did / f"{did}_model.cif"
        if cif.exists() and (not (rel_dir / f"{did}.pdb").exists() or did not in tmol_map or tmol_map[did].get("relax_error")):
            todo.append((did, str(cif)))
    if todo:
        chunks = [todo[i : i + 6] for i in range(0, len(todo), 6)]
        print(f"[v4:score] relaxing {len(todo)} complexes across {len(chunks)} chunks...")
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
            rows.append({**d, "status": "af3_missing", "v4_buried_intact_pass": 0, "v4_soft_pass": 0, "v4_complex_pass": 0, "v4_final_pass": 0})
            continue
        pm = pre_metrics[did]
        if did not in selected_ids:
            rows.append({**d, **pm, "status": "prepass_filtered", "v4_buried_intact_pass": 0, "v4_soft_pass": 0, "v4_complex_pass": 0, "v4_final_pass": 0})
            continue
        rel_pdb = rel_dir / f"{did}.pdb"
        tm = tmol_map.get(did, {})
        if not rel_pdb.exists() or tm.get("relax_error"):
            rows.append({**d, **pm, "status": tm.get("relax_error") or "relax_missing", "v4_buried_intact_pass": 0, "v4_soft_pass": 0, "v4_complex_pass": 0, "v4_final_pass": 0})
            continue

        xt, xb = _load_ab_uniprot(rel_pdb, S4_LO)
        xt_s4 = xt.coord[(xt.res_id >= S4_LO) & (xt.res_id <= S4_HI) & (xt.atom_name == "CA")]
        chk = bc.one(str(rel_pdb))
        s_alone = f1b.sasa_atoms(xt)
        s_b_alone = f1b.sasa_atoms(xb)
        s_cx = f1b.sasa_atoms(bs.concatenate([xt, xb]))
        sc = f1b.sidechain_mask(xt) & (xt.res_id == SITE)
        bur_624 = f1b.buried_fraction(float(s_alone[sc].sum()), float(s_cx[: len(xt)][sc].sum()))
        bsa = float(s_alone.sum() + s_b_alone.sum() - s_cx.sum())
        n_c45 = _count_n624_contacts(xt, xb)
        prox = _backbone_fold_proxies(xb)
        cl = v2.eval_intact_clashes(xt_s4, xb.coord, xb.coord[xb.atom_name == "CA"], refs)

        e_n624 = float(tm["E_n624_10A"])
        intra = float(tm["binder_intra_fa_per_res"])
        fold_ok = int(chk["bond_ok"] and chk["chiral_ok"] and chk["clash_ok"] and chk["sse_ok"] and prox["rg_ratio"] <= 1.5 and intra < 0)
        gates = compute_v4_postrelax_gates(
            fold_ok=fold_ok, n_c45=n_c45, e_n624=e_n624, bur_624=bur_624,
            intact_clash_ok=cl["intact_clash_ok"], ptm=pm["ptm"], plddt_binder=pm["plddt_binder"],
            binder_ptm=pm["binder_ptm"], min_ipae=pm["min_ipae"], rmsd_bnd=pm["rmsd_binder_ca"],
            ipsae_min=pm["ipsae_min"], min_buried=a.min_buried, min_ipsae=a.min_ipsae,
        )

        rows.append({
            **d, "status": "ok", **pm, **cl,
            "n_binder_res_4.5A_N624sc": n_c45, "n624_buried_frac": bur_624,
            "E_n624_10A": e_n624, "bsa_interface": bsa, "binder_intra_fa_per_res": intra,
            "fold_proxies_ok": fold_ok,
            **gates,
            "v4_final_pass": 0,
        })

    v2.write_tsv(run / "master_v4.tsv", rows, MASTER_COLS)
    passers = [r for r in rows if _is_buried_intact_passer(r)]
    reg_paths = [str(rel_dir / f"{r['design_id']}.pdb") for r in passers if (rel_dir / f"{r['design_id']}.pdb").exists()]
    (run / "reglyco_targets.txt").write_text("\n".join(reg_paths) + ("\n" if reg_paths else ""))
    ok = [r for r in rows if r.get("status") == "ok"]
    print(
        f"[v4:score] relaxed_ok={len(ok)} | v4_buried_intact_pass={len(passers)} | "
        f"both_pass@0.7={sum(r['both_pass_0.7'] for r in ok)} | v4_soft_pass={sum(r['v4_soft_pass'] for r in ok)} | "
        f"v4_complex_pass={sum(r['v4_complex_pass'] for r in ok)} | reglyco_targets={len(reg_paths)}"
    )


# ---------------- Stage 6: AF3 monomer ONLY for v4_buried_intact_pass == 1 ----------------
def stage_mono_in(a) -> None:
    run = Path(a.run)
    rows = v2.read_tsv(run / "master_v4.tsv")
    passers = [r for r in rows if _is_buried_intact_passer(r)]
    out = run / "af3_mono_in"
    out.mkdir(parents=True, exist_ok=True)
    for r in passers:
        did, seq = r["design_id"], r["sequence"]
        obj = {
            "name": did, "modelSeeds": [1], "dialect": "alphafold3", "version": 2,
            "sequences": [{"protein": {"id": "B", "sequence": seq, "unpairedMsa": f">query\n{seq}\n", "pairedMsa": "", "templates": []}}],
        }
        (out / f"{did}.json").write_text(json.dumps(obj))
    print(f"[v4:mono_in] wrote {len(passers)} monomer AF3 inputs (strictly v4_buried_intact_pass==1) to {out}")


def _write_pse_targets(run: Path, rows: list[dict]) -> int:
    rel_dir = run / "relaxed"
    passers = [
        r for r in rows
        if _is_buried_intact_passer(r)
        and str(r.get("mono_fold_ok")) == "1"
        and str(r.get("arm2_stays_on_n624")) == "1"
    ]
    passers.sort(key=lambda r: (
        -int(str(r.get("arm2_stays_on_n624")) == "1"),
        -float(r.get("arm2_ipsae_min") or 0.0),
        -float(r.get("ipsae_min") or 0.0),
        -float(r.get("iptm") or 0.0),
    ))
    pse_paths = [str(rel_dir / f"{r['design_id']}.pdb") for r in passers if (rel_dir / f"{r['design_id']}.pdb").exists()]
    (run / "pse_targets.txt").write_text("\n".join(pse_paths) + ("\n" if pse_paths else ""))
    return len(pse_paths)


def stage_mono_score(a) -> None:
    import biotite.structure.io as bsio
    import biotite.structure.io.pdb as pdbio

    run = Path(a.run)
    rows = v2.read_tsv(run / "master_v4.tsv")
    mono_out = run / "af3_mono_out"
    rel_dir = run / "relaxed"

    for r in rows:
        did = r["design_id"]
        if not _is_buried_intact_passer(r):
            r["mono_plddt"] = r.get("mono_plddt", "")
            r["mono_rmsd_to_bound"] = r.get("mono_rmsd_to_bound", "")
            r["mono_fold_ok"] = r.get("mono_fold_ok", "")
            r["v4_final_pass"] = 0
            continue
        sj_p = mono_out / did / f"{did}_summary_confidences.json"
        cj_p = mono_out / did / f"{did}_confidences.json"
        cif_p = mono_out / did / f"{did}_model.cif"
        rel_p = rel_dir / f"{did}.pdb"
        if not (sj_p.exists() and cj_p.exists() and cif_p.exists() and rel_p.exists()):
            r["mono_plddt"] = r["mono_rmsd_to_bound"] = ""
            r["mono_fold_ok"] = ""
            r["v4_final_pass"] = 0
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
        r["v4_final_pass"] = int(str(r.get("v4_complex_pass")) == "1" and mok)

    v2.write_tsv(run / "master_v4.tsv", rows, MASTER_COLS)
    n_pse = _write_pse_targets(run, rows)
    n_mok = sum(1 for r in rows if _is_buried_intact_passer(r) and str(r.get("mono_fold_ok")) == "1")
    n_fin = sum(1 for r in rows if str(r.get("v4_final_pass")) == "1")
    print(f"[v4:mono_score] mono_fold_ok={n_mok} | v4_final_pass={n_fin} | pse_targets={n_pse}")


# ---------------- Stage 7a: AF3 arm2 (436-650) CTLD competition ONLY for passers ----------------
def stage_ctld_in(a) -> None:
    run = Path(a.run)
    passers = [r for r in v2.read_tsv(run / "master_v4.tsv") if _is_buried_intact_passer(r)]
    out = run / "af3_arm2_in"
    out.mkdir(parents=True, exist_ok=True)
    if not passers:
        print("[v4:ctld_in] 0 v4_buried_intact_pass==1 candidates; skipping arm2 CTLD-comp inputs.")
        return
    tseq, tmsa = _crop_target_from_msa(a.msa_json, ARM2_LO, ARM2_HI)
    assert len(tseq) == 215, f"expected 215 aa arm2, got {len(tseq)}"
    for r in passers:
        did, seq = r["design_id"], r["sequence"]
        obj = {
            "name": did, "modelSeeds": [1], "dialect": "alphafold3", "version": 2,
            "sequences": [
                {"protein": {"id": "A", "sequence": tseq, "unpairedMsa": tmsa, "pairedMsa": "", "templates": []}},
                {"protein": {"id": "B", "sequence": seq, "unpairedMsa": f">query\n{seq}\n", "pairedMsa": "", "templates": []}},
            ],
        }
        (out / f"{did}.json").write_text(json.dumps(obj))
    print(f"[v4:ctld_in] wrote {len(passers)} arm2 (CTLD+Sushi4, 215 aa) competition AF3 inputs to {out}")


def stage_ctld_score(a) -> None:
    sys.path.insert(0, f"{H}/scripts/design")
    import biotite.structure as bs
    import filter1b as f1b

    run = Path(a.run)
    rows = v2.read_tsv(run / "master_v4.tsv")
    out_dir = run / "af3_arm2_out"
    n_tgt = ARM2_HI - ARM2_LO + 1
    n_stay = 0
    n_eval = 0
    for r in rows:
        did = r["design_id"]
        if not _is_buried_intact_passer(r):
            continue
        sj_p = out_dir / did / f"{did}_summary_confidences.json"
        cj_p = out_dir / did / f"{did}_confidences.json"
        cif_p = out_dir / did / f"{did}_model.cif"
        if not (sj_p.exists() and cj_p.exists() and cif_p.exists()):
            continue
        sj = json.loads(sj_p.read_text())
        cj = json.loads(cj_p.read_text())
        pae = np.asarray(cj["pae"], dtype=np.float64)
        ipsae_min, _ = v2.ipsae_pair(pae, n_tgt)
        m_pae = sj["chain_pair_pae_min"]
        min_ipae = float(min(m_pae[0][1], m_pae[1][0]))

        rt, rb = _load_ab_uniprot(cif_p, ARM2_LO)
        n_c45 = _count_n624_contacts(rt, rb)
        s_alone = f1b.sasa_atoms(rt)
        s_cx = f1b.sasa_atoms(bs.concatenate([rt, rb]))
        sc = f1b.sidechain_mask(rt) & (rt.res_id == SITE)
        bur = f1b.buried_fraction(float(s_alone[sc].sum()), float(s_cx[: len(rt)][sc].sum()))
        # Tightened v4 CTLD-competition bar: >=2 N624 contacts AND >=0.75 N624 burial
        stays = int(n_c45 >= 2 and bur >= a.min_buried)

        r["arm2_iptm"] = round(float(sj["iptm"]), 4)
        r["arm2_ipsae_min"] = round(float(ipsae_min), 4)
        r["arm2_min_ipae"] = round(min_ipae, 4)
        r["arm2_n_c45"] = n_c45
        r["arm2_n624_buried"] = round(bur, 4)
        r["arm2_stays_on_n624"] = stays
        r["arm2_docked_region"] = _docked_region(rt, rb)
        n_eval += 1
        n_stay += stays

    v2.write_tsv(run / "master_v4.tsv", rows, MASTER_COLS)
    _write_pse_targets(run, rows)
    print(f"[v4:ctld_score] evaluated={n_eval} | arm2_stays_on_n624(c45>=2 & bur>={a.min_buried:.2f})={n_stay}")


# ---------------- Stage 7b/c: ReGlyco merge + strict PSE target list ----------------
def stage_reglyco_merge(a) -> None:
    run = Path(a.run)
    rows = v2.read_tsv(run / "master_v4.tsv")
    reg_tsv = run / "reglyco" / "scores.tsv"
    by_id: dict[str, list[dict]] = defaultdict(list)
    if reg_tsv.exists() and reg_tsv.stat().st_size > 0:
        for rr in v2.read_tsv(reg_tsv):
            by_id[rr["complex"]].append(rr)

    for r in rows:
        did = r["design_id"]
        sub = by_id.get(did, [])
        if not sub:
            continue
        main_vals = [float(x["v2_frac17"]) for x in sub if x.get("glycan") == "main"]
        all_vals = [float(x["v2_frac17"]) for x in sub]
        glycans = sorted({x["glycan"] for x in sub})
        n_blk = 0
        for g in glycans:
            g_rows = [x for x in sub if x["glycan"] == g]
            if any(x.get("blocked") == "True" or float(x.get("score", 0)) >= 0.99 for x in g_rows):
                n_blk += 1
        r["reglyco_v2_frac17"] = round(statistics.mean(main_vals if main_vals else all_vals), 4)
        r["reglyco_v2_frac17_mean"] = round(statistics.mean(all_vals), 4)
        r["reglyco_n_glycans_blocked"] = n_blk
        r["reglyco_n_glycans_total"] = len(glycans)

    v2.write_tsv(run / "master_v4.tsv", rows, MASTER_COLS)
    n_pse = _write_pse_targets(run, rows)
    print(f"[v4:reglyco_merge] merged ReGlyco for {len(by_id)} passers; wrote {n_pse} strict PSE targets")


# ---------------- Stage 7d: V4_REPORT.md ----------------
def stage_report(a) -> None:
    run = Path(a.run)
    flt = v2.read_tsv(run / "filter_v4.tsv")
    surv = v2.read_tsv(run / "survivors_v4.tsv")
    des = v2.read_tsv(run / "designs_v4.tsv")
    drp = v2.read_tsv(run / "designs_v4_dropped.tsv")
    mst = v2.read_tsv(run / "master_v4.tsv")
    timings = v2.read_tsv(run / "timings.tsv")

    flt_ok = [r for r in flt if not r.get("error")]
    n_gen = len(flt_ok)
    n_geom = sum(1 for r in flt_ok if r.get("geom_ok") == "1")
    n_site = sum(1 for r in flt_ok if r.get("site_ok") == "1")
    n_intact = sum(1 for r in flt_ok if r.get("intact_clash_ok") == "1")
    n_all3 = sum(1 for r in flt_ok if r.get("all3_ca_ok") == "1")

    scored = [r for r in mst if r.get("status") in ("ok", "prepass_filtered")]
    ok = [r for r in mst if r.get("status") == "ok"]
    passers = [r for r in mst if _is_buried_intact_passer(r)]
    n_onsite_s4 = sum(1 for r in scored if int(float(r.get("n_c45_unrelaxed") or 0)) >= 1)
    n_intact_s4 = sum(1 for r in scored if r.get("intact_clash_ok") == "1")
    n_mono_ok = sum(1 for r in passers if str(r.get("mono_fold_ok")) == "1")
    n_v4_soft = sum(1 for r in passers if str(r.get("v4_soft_pass")) == "1")
    n_v4_strict = sum(1 for r in passers if str(r.get("v4_complex_pass")) == "1")
    n_v4_final = sum(1 for r in passers if str(r.get("v4_final_pass")) == "1")
    n_both07 = sum(1 for r in passers if str(r.get("both_pass_0.7")) == "1")
    n_ctld_stay = sum(1 for r in passers if str(r.get("arm2_stays_on_n624")) == "1")
    n_reg_all = sum(
        1 for r in passers
        if r.get("reglyco_n_glycans_total") and r.get("reglyco_n_glycans_blocked") == r.get("reglyco_n_glycans_total")
    )

    lines = [
        f"# N624 v4 Production Run Report (`{run.name}`)",
        "",
        "## 1. Pipeline Funnel",
        "",
        "| Stage | Metric | Count | Rate |",
        "|---|---|---:|---:|",
        f"| Stage 2 (RFD4 `arm2`, 60–100 aa) | Generated valid backbones | {n_gen} | 100.0% |",
        f"| Stage 3 (Filter) | `geom_ok` | {n_geom} | {100.0 * n_geom / max(1, n_gen):.1f}% |",
        f"| Stage 3 (Filter) | `site_ok` (`n_c45>=1 & buried>=0.75`) | {n_site} | {100.0 * n_site / max(1, n_gen):.1f}% |",
        f"| Stage 3 (Filter) | 4-model `intact_clash_ok` | {n_intact} | {100.0 * n_intact / max(1, n_gen):.1f}% |",
        f"| Stage 3 (Filter) | `all3_ca_ok` (incl. Chai-1) | {n_all3} | {100.0 * n_all3 / max(1, n_gen):.1f}% |",
        f"| Stage 3 (Filter) | **Survivors** (`geom & site & intact`) | **{len(surv)}** | **{100.0 * len(surv) / max(1, n_gen):.1f}%** |",
        f"| Stage 4a (SolubleMPNN) | Clean sequences sent to AF3 (`0 C/P, Ala<=25%, 0 N-X-S/T`; dropped={len(drp)}) | {len(des)} | — |",
        f"| Stage 4b (AF3 Sushi4 574–636) | Complexes scored | {len(scored)} | {100.0 * len(scored) / max(1, len(des)):.1f}% |",
        f"| Stage 5 (Pre-score) | On-site (`n_c45 >= 1`) | {n_onsite_s4} | {100.0 * n_onsite_s4 / max(1, len(scored)):.1f}% |",
        f"| Stage 5 (Pre-score) | 4-model `intact_clash_ok` | {n_intact_s4} | {100.0 * n_intact_s4 / max(1, len(scored)):.1f}% |",
        f"| Stage 5 (`tmol FastRelax`) | Pre-passers relaxed (`intact & c45>=1 & bur>=0.60`) | {len(ok)} | {100.0 * len(ok) / max(1, len(scored)):.1f}% |",
        f"| Stage 5 (**Hard Gate**) | **`v4_buried_intact_pass`** (`fold & bind@0.75 & intact`) | **{len(passers)}** | **{100.0 * len(passers) / max(1, len(scored)):.1f}%** |",
        f"| Stage 5 (Quality tiers) | `both_pass_0.7` / `v4_soft_pass` / `v4_complex_pass` | {n_both07} / {n_v4_soft} / {n_v4_strict} | — |",
        f"| Stage 6 (AF3 Monomer) | `mono_fold_ok` (`pLDDT>=80, RMSD<=2.0 A`) among passers | {n_mono_ok} / {len(passers)} | {100.0 * n_mono_ok / max(1, len(passers)):.1f}% |",
        f"| Stage 6 (Final strict) | `v4_final_pass` (`v4_complex_pass & mono_fold_ok`) | {n_v4_final} | — |",
        f"| Stage 7a (CTLD Competition `arm2`) | **`arm2_stays_on_n624 == 1`** (`c45>=2 & bur>=0.75`) | **{n_ctld_stay} / {len(passers)}** | **{100.0 * n_ctld_stay / max(1, len(passers)):.1f}%** |",
        f"| Stage 7b (ReGlyco) | All glycans blocked (`n_blocked == n_total`) | {n_reg_all} / {len(passers)} | {100.0 * n_reg_all / max(1, len(passers)):.1f}% |",
        "",
    ]

    if timings:
        tot_s = sum(int(float(t.get("wall_sec") or 0)) for t in timings)
        lines += [
            "## 2. Stage Wall Times",
            "",
            "| Stage | Start (UTC) | End (UTC) | Wall Time |",
            "|---|---|---|---:|",
        ]
        for t in timings:
            ws = int(float(t.get("wall_sec") or 0))
            lines.append(f"| {t['stage']} | {t['start_utc']} | {t['end_utc']} | {ws // 60}m {ws % 60:02d}s ({ws}s) |")
        lines.append(f"| **TOTAL** | — | — | **{tot_s // 3600}h {(tot_s % 3600) // 60:02d}m {tot_s % 60:02d}s ({tot_s}s)** |")
        lines.append("")

    if des:
        mean_ala = 100.0 * statistics.mean(float(r["ala_frac"]) for r in des)
        lines += [
            "## 3. SolubleMPNN Cohort Summary",
            "",
            f"- Kept sequences: `{len(des)}` across `{len({r['source_backbone'] for r in des})}` backbones (`0` Cys, `0` Pro verified; mean Ala = `{mean_ala:.1f}%`; dropped = `{len(drp)}`).",
            "",
        ]

    ranked = list(passers)
    ranked.sort(key=lambda r: (
        -int(str(r.get("arm2_stays_on_n624")) == "1"),
        -int(str(r.get("mono_fold_ok")) == "1"),
        -float(r.get("arm2_ipsae_min") or 0.0),
        -float(r.get("ipsae_min") or 0.0),
        -float(r.get("iptm") or 0.0),
    ))

    lines += [
        f"## 4. Ranked Buried Intact-Clean Passers (`v4_buried_intact_pass == 1`, N={len(ranked)})",
        "",
        "| Rank | Design ID | Len | S4 ipTM | S4 ipSAE | S4 iPAE | RMSD | N624 Bur | E_N624 | Mono pLDDT/RMSD | arm2 ipTM | arm2 ipSAE | arm2 Bur | arm2 Stay | ReGlyco v2 | Glycans Blk |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for i, r in enumerate(ranked, 1):
        def f2(k):
            v = r.get(k, "")
            return f"{float(v):.2f}" if v != "" else "—"

        def f3(k):
            v = r.get(k, "")
            return f"{float(v):.3f}" if v != "" else "—"

        mono_s = f"{f2('mono_plddt')}/{f2('mono_rmsd_to_bound')}" if r.get("mono_plddt") != "" else "—"
        reg_blk = f"{r.get('reglyco_n_glycans_blocked', '—')}/{r.get('reglyco_n_glycans_total', '—')}"
        lines.append(
            f"| {i} | `{r['design_id']}` | {r.get('length', '')} | "
            f"{f2('iptm')} | {f2('ipsae_min')} | {f2('min_ipae')} | {f2('rmsd_binder_ca')} | "
            f"{f2('n624_buried_frac')} | {f2('E_n624_10A')} | {mono_s} | "
            f"{f2('arm2_iptm')} | {f2('arm2_ipsae_min')} | {f2('arm2_n624_buried')} | "
            f"**{r.get('arm2_stays_on_n624', '0')}** | {f3('reglyco_v2_frac17')} | {reg_blk} |"
        )
    lines.append("")

    out_md = run / "V4_REPORT.md"
    out_md.write_text("\n".join(lines))
    print(f"[v4:report] wrote {out_md} ({len(ranked)} v4_buried_intact_pass passers, {n_ctld_stay} CTLD-resistant)")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=[
        "prep", "filter", "mpnn", "af3in", "score",
        "mono_in", "mono_score", "ctld_in", "ctld_score", "reglyco_merge", "report",
    ])
    ap.add_argument("--run", required=True)
    ap.add_argument("--full-cif", default=v2.FULL_CIF)
    ap.add_argument("--msa-json", default=v2.MSA_JSON)
    ap.add_argument("--max-survivors", type=int, default=250)
    ap.add_argument("--n-seqs", type=int, default=12)
    ap.add_argument("--keep-per-bb", type=int, default=8)
    ap.add_argument("--max-af3", type=int, default=1600)
    ap.add_argument("--temperature", type=float, default=0.15)
    ap.add_argument("--max-ala", type=float, default=0.25)
    ap.add_argument("--min-pre-buried", type=float, default=0.60)
    ap.add_argument("--max-relax", type=int, default=80)
    ap.add_argument("--min-buried", type=float, default=0.75)
    ap.add_argument("--min-ipsae", type=float, default=0.65)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cpu-workers", type=int, default=16)
    a = ap.parse_args(argv)
    t0 = time.time()
    globals()[f"stage_{a.stage}"](a)
    print(f"[v4:{a.stage}] wall={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
