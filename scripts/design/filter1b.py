"""Filter 1b for N624 RFD4 backbones: (1) binder ALONE (chain A deleted) scored with the full tmol beta2016 score function, raw and after
tmol FastRelax (same settings as the shipped TMolBlockPairMetric relax="fast_relax": cartesian=True, num_repeats=2, via relax_pose_stack);
(2) SASA of the N624 site / epitope buried by the binder. Env rfd4 (tmol, biotite, numpy; GPU only for stage `binder`).
Stages:  sasa   : CPU, multiprocess -> <out>/sasa.tsv
         binder : GPU, one shard of the design list -> <out>/binder_alone_part<i>.tsv (+ relaxed pdbs)
         merge  : CPU, joins filter1 tsv + sasa + binder_alone, applies cutoffs -> filter1b tsv + funnel txt
SASA: biotite Shrake-Rupley, probe 1.4 A, 1000 points, ProtOr radii, heavy atoms only; identical for every design.
Side chain = all heavy atoms except N, C, O, OXT, and CA (CA kept only for Gly, which has no side chain).
Numbering: target is 1..63 in the complexes -> +573 (UniProt 574-636); residue 624 must be Asn (hard assert)."""
import argparse
import logging
import random
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

log = logging.getLogger("filter1b")
SITE = 624
EPITOPE = [574, 575, 598, 599, 622, 623, 624, 625, 626, 627, 628]
N_TARGET = 63
BACKBONE = {"N", "C", "O", "OXT"}
HYDROPHOBIC = {"ALA", "VAL", "ILE", "LEU", "MET", "PHE", "TRP"}
MAX_ASA = {"ALA": 129, "ARG": 274, "ASN": 195, "ASP": 193, "CYS": 167, "GLU": 223, "GLN": 225, "GLY": 104, "HIS": 224, "ILE": 197,
           "LEU": 201, "LYS": 236, "MET": 224, "PHE": 240, "PRO": 159, "SER": 155, "THR": 172, "TRP": 285, "TYR": 263, "VAL": 174}  # Tien 2013
CUTS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9)


def find_designs(run_dir: Path, shards: list[int]) -> dict[str, Path]:
    """Map design id (s<k>_binder_<n>) -> complex pdb under <run_dir>/shard<k>/complexes/binder_<n>.pdb."""
    out = {}
    for s in shards:
        for p in sorted((run_dir / f"shard{s}" / "complexes").glob("binder_*.pdb")):
            out[f"s{s}_{p.stem}"] = p
    return out


def load_complex(path: Path):
    """Load a complex pdb -> (target AtomArray renumbered 574-636, binder AtomArray), heavy atoms; asserts Asn624 and 63 target residues."""
    import biotite.structure.io.pdb as pdbio
    from biotite.structure import get_residue_count
    a = pdbio.PDBFile.read(str(path)).get_structure(model=1)
    a = a[a.element != "H"]
    a = a[~np.isnan(a.coord).any(1)]
    tgt, bnd = a[a.chain_id == "A"].copy(), a[a.chain_id == "B"].copy()
    assert get_residue_count(tgt) == N_TARGET, f"{path}: target has {get_residue_count(tgt)} residues"
    if tgt.res_id.min() == 1:
        tgt.res_id = tgt.res_id + 573
    assert tgt.res_id.min() == 574 and tgt.res_id.max() == 636, f"{path}: target numbering"
    m = (tgt.res_id == SITE) & (tgt.atom_name == "CA")
    assert m.sum() == 1 and tgt.res_name[m][0] == "ASN", f"{path}: residue 624 is not Asn"
    assert len(bnd) > 0, f"{path}: binder empty"  # RFD4's own sequence (may contain C/P) is replaced by MPNN later, so no C/P assert here
    return tgt, bnd


def sidechain_mask(atoms) -> np.ndarray:
    """Boolean mask of side-chain heavy atoms (CA counted only for Gly)."""
    return ~np.isin(atoms.atom_name, list(BACKBONE)) & ((atoms.atom_name != "CA") | (atoms.res_name == "GLY"))


def sasa_atoms(atoms) -> np.ndarray:
    """Per-atom SASA in A^2 (probe 1.4, 1000 points, ProtOr)."""
    import biotite.structure as bs
    return np.nan_to_num(bs.sasa(atoms, probe_radius=1.4, point_number=1000, vdw_radii="ProtOr"))


def buried_fraction(alone: float, cplx: float) -> float:
    """1 - complex/alone; 0.0 when the group has no exposure alone (nothing to bury)."""
    return float(1.0 - cplx / alone) if alone > 1e-6 else 0.0


def site_metrics(tgt, bnd) -> dict:
    """N624 side-chain, epitope (side-chain and all-atom, total + per residue) buried fractions and interface BSA (A^2) of target by binder."""
    from biotite.structure import concatenate
    s_alone = sasa_atoms(tgt)
    s_b_alone = sasa_atoms(bnd)
    both = concatenate([tgt, bnd])
    s_cx = sasa_atoms(both)
    s_cx_t, s_cx_b = s_cx[: len(tgt)], s_cx[len(tgt):]
    sc = sidechain_mask(tgt)
    n624 = sc & (tgt.res_id == SITE)
    ep = np.isin(tgt.res_id, EPITOPE)
    assert n624.sum() >= 4 and ep.sum() > 0, "N624 side chain atoms missing"
    out = {"n624_sc_sasa_alone": float(s_alone[n624].sum()), "n624_sc_sasa_complex": float(s_cx_t[n624].sum()),
           "n624_buried_frac": buried_fraction(s_alone[n624].sum(), s_cx_t[n624].sum()),
           "epi_buried_frac": buried_fraction(s_alone[ep & sc].sum(), s_cx_t[ep & sc].sum()),
           "epi_allatom_buried_frac": buried_fraction(s_alone[ep].sum(), s_cx_t[ep].sum()),
           "bsa_interface": float(s_alone.sum() + s_b_alone.sum() - s_cx.sum())}
    for r in EPITOPE:
        m = sc & (tgt.res_id == r)
        out[f"epi{r}_buried_frac"] = buried_fraction(s_alone[m].sum(), s_cx_t[m].sum())
    return out


def fold_proxies(bnd) -> dict:
    """Isolated-binder proxies: Rg/(2.2 N^0.38) (all heavy atoms), SSE fraction (P-SEA), hydrophobic burial and nonpolar SASA share."""
    import biotite.structure as bs
    n = bs.get_residue_count(bnd)
    rg = float(np.sqrt(((bnd.coord - bnd.coord.mean(0)) ** 2).sum(1).mean()))
    sse = bs.annotate_sse(bnd)
    s = sasa_atoms(bnd)
    starts = bs.get_residue_starts(bnd)
    res_sasa = np.add.reduceat(s, starts)
    names = bnd.res_name[starts]
    rel = np.array([x / MAX_ASA[nm] for x, nm in zip(res_sasa, names)])
    hyd = np.isin(names, list(HYDROPHOBIC))
    nonpolar_atoms = sidechain_mask(bnd) & np.isin(bnd.element, ["C", "S"]) & np.isin(bnd.res_name, list(HYDROPHOBIC) + ["TYR"])
    assert hyd.sum() > 0, "no hydrophobic residues"
    return {"n_res": int(n), "rg_ratio": rg / (2.2 * n ** 0.38), "sse_frac": float(np.isin(sse, ["a", "b"]).mean()),
            "hphob_mean_relsasa": float(rel[hyd].mean()), "hphob_buried_frac": float((rel[hyd] < 0.2).mean()),
            "nonpolar_sasa_share": float(s[nonpolar_atoms].sum() / s.sum())}


def sasa_one(item: tuple[str, str]) -> dict:
    """Worker: design id, path -> site metrics + isolated-binder proxies."""
    name, path = item
    tgt, bnd = load_complex(Path(path))
    return {"design": name, **site_metrics(tgt, bnd), **fold_proxies(bnd)}


def write_tsv(rows: list[dict], path: Path) -> None:
    """Write list of dicts as tsv (floats rounded to 4 decimals)."""
    keys = list(dict.fromkeys(k for r in rows for k in r))
    fmt = lambda v: ("" if v != v else f"{v:.4f}") if isinstance(v, float) else str(v)
    path.write_text("\t".join(keys) + "\n" + "".join("\t".join(fmt(r.get(k, "")) for k in keys) + "\n" for r in rows))


def read_tsv(path: Path) -> list[dict]:
    """Read tsv -> list of dicts (strings)."""
    lines = path.read_text().splitlines()
    keys = lines[0].split("\t")
    return [dict(zip(keys, ln.split("\t"))) for ln in lines[1:]]


def run_sasa(designs: dict[str, Path], out: Path, nproc: int) -> None:
    """Stage sasa."""
    t0, rows = time.time(), []
    with Pool(nproc) as p:
        for i, r in enumerate(p.imap(sasa_one, [(k, str(v)) for k, v in designs.items()]), 1):
            rows.append(r)
            if i % 10 == 0 or i == len(designs):
                log.info("sasa %d/%d (%.0f%%) elapsed %.0fs", i, len(designs), 100 * i / len(designs), time.time() - t0)
    write_tsv(rows, out / "sasa.tsv")


def binder_alone_tmol(bnd, ctx, sfxn, dev, relaxed_pdb: Path | None) -> dict:
    """Score chain B alone (given AtomArray holds ONLY the binder) with full tmol: raw E/res, FastRelax E/res, relaxed-vs-raw CA RMSD, Rg. relaxed_pdb=None -> no relax, relax columns NaN."""
    import torch
    import biotite.structure as bs
    from biotite.structure.io import load_structure
    from rfproteina.metrics.physics.tmol_ddg_core import pose_stack_from_atom_array, prepare_tmol_atom_array, relax_pose_stack
    from tmol.io import file_from_pose_stack
    assert set(bnd.chain_id) == {"B"}, "chain A must be removed before scoring the binder alone"
    n = bs.get_residue_count(bnd)
    pose = pose_stack_from_atom_array(prepare_tmol_atom_array(bnd), dev, context=ctx, no_optH=False)
    assert int((pose.block_type_ind[0] >= 0).sum()) == n, "tmol dropped residues"

    def energy(p) -> float:
        with torch.no_grad():
            return float(sfxn.render_whole_pose_scoring_module(p)(p.coords)[0])

    e_raw = energy(pose)
    if relaxed_pdb is None:
        nan = float("nan")
        return {"n_res": n, "E_raw": e_raw, "E_raw_per_res": e_raw / n, "E_relaxed": nan, "E_relaxed_per_res": nan, "relax_ca_rmsd": nan,
                "rg_ratio_relaxed": nan}
    with torch.inference_mode(False), torch.enable_grad():
        rel = relax_pose_stack(pose, sfxn, cartesian=True, num_repeats=2)  # shipped metric settings
    e_rel = energy(rel)
    file_from_pose_stack(rel, str(relaxed_pdb))
    r = load_structure(str(relaxed_pdb))
    r = r[r.element != "H"]
    ca0, ca1 = bnd[bnd.atom_name == "CA"], r[r.atom_name == "CA"]
    assert len(ca0) == len(ca1) == n, "CA count mismatch raw vs relaxed"
    fit, _ = bs.superimpose(ca0, ca1)
    rg_rel = float(np.sqrt(((r.coord - r.coord.mean(0)) ** 2).sum(1).mean()))
    return {"n_res": n, "E_raw": e_raw, "E_raw_per_res": e_raw / n, "E_relaxed": e_rel, "E_relaxed_per_res": e_rel / n,
            "relax_ca_rmsd": float(bs.rmsd(ca0, fit)), "rg_ratio_relaxed": rg_rel / (2.2 * n ** 0.38)}


def done_designs(out: Path) -> set[str]:
    """Designs already scored without error in any binder_alone*part*.tsv (resume support)."""
    return {r["design"] for p in out.glob("*binder_alone_part*.tsv") for r in read_tsv(p) if not r.get("error")}


def run_binder(designs: dict[str, Path], out: Path, part: int, nparts: int, rnd: int, relax: bool) -> None:
    """Stage binder: GPU, not-yet-done designs[part::nparts]; output binder_alone_part<part>_r<rnd>.tsv."""
    import torch
    from rfproteina.metrics.physics.tmol_ddg_core import (build_context_from_atom_array, create_score_function, prepare_tmol_atom_array)
    done = done_designs(out)
    items = [kv for kv in designs.items() if kv[0] not in done][part::nparts]
    log.info("resume: %d done, %d to do, this part %d", len(done), len(designs) - len(done), len(items))
    dev = torch.device("cuda", 0)
    (out / "relaxed").mkdir(exist_ok=True)
    ctx = sfxn = None
    rows, t0 = [], time.time()
    for i, (name, path) in enumerate(items, 1):
        tgt, bnd = load_complex(path)
        del tgt  # chain A is deleted here: only the binder (chain B) goes to tmol
        if ctx is None:
            ctx = build_context_from_atom_array(prepare_tmol_atom_array(bnd), dev, prepare_ligands=True, strict_ligands=True)
            sfxn = create_score_function(dev, param_db=ctx.parameter_database)
        try:
            rows.append({"design": name, **binder_alone_tmol(bnd, ctx, sfxn, dev, out / "relaxed" / f"{name}_relaxed.pdb" if relax else None), "error": ""})
        except Exception as e:  # report, do not hide: merge stage lists failed designs
            rows.append({"design": name, "error": repr(e)[:200]})
            log.error("%s failed: %r", name, e)
        el = time.time() - t0
        log.info("part %d: %d/%d (%.0f%%) elapsed %.0fs ETA %.0fs", part, i, len(items), 100 * i / len(items), el, el / i * (len(items) - i))
        write_tsv(rows, out / f"binder_alone_part{part}_r{rnd}.tsv")


def decile_table(vals: list[float]) -> str:
    """min / deciles / max as one line."""
    if not len(vals):
        return "n/a (no values)"
    q = np.percentile(vals, [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    return " ".join(f"{x:.3g}" for x in q)


def run_merge(args) -> None:
    """Stage merge: filter1 tsv + sasa + binder-alone -> filter1b tsv, funnel txt, passer list."""
    out = Path(args.out)
    f1 = {r["design"]: r for fp in args.filter1 for r in read_tsv(Path(fp)) if r["arm"] == "RFD4"}
    sa = {r["design"]: r for r in read_tsv(out / "sasa.tsv")}
    ba = {}
    for p in sorted(out.glob("*binder_alone_part*.tsv")):
        ba.update({r["design"]: r for r in read_tsv(p)})
    sel = {r["name"]: r["design"] for r in read_tsv(Path(args.selection))}
    rows, failed = [], []
    for d in sa:
        assert d in f1, f"{d} missing in filter1 table (run filter 1 on the new shards first)"
        b = ba.get(d, {})
        if not b or b.get("error"):
            failed.append(d)
        r = {"design": d, **{k: f1[d][k] for k in ("fold_pass", "bind_pass", "both_pass", "sse_ok", "bond_ok", "chiral_ok", "clash_ok")}}
        r.update({k: float(v) for k, v in sa[d].items() if k != "design"})
        r.update({k: (float(b[k]) if b.get(k) not in (None, "") else float("nan")) for k in
                  ("E_raw_per_res", "E_relaxed_per_res", "relax_ca_rmsd", "rg_ratio_relaxed")})
        rows.append(r)
    nan_designs = sorted({r["design"] for r in rows if np.isnan(r["E_raw_per_res"])})
    assert set(nan_designs) == set(failed), "NaN rows differ from failed designs"
    for r in rows:
        has_relax = not np.isnan(r["E_relaxed_per_res"])  # rows scored with --no-relax: relax criteria not applied
        relax_ok = (r["E_relaxed_per_res"] < args.max_e_relaxed and r["relax_ca_rmsd"] <= args.max_rmsd) if has_relax else True
        r["alone_fold_pass1b"] = int(not np.isnan(r["E_raw_per_res"]) and r["E_raw_per_res"] < 0 and relax_ok
                                     and r["rg_ratio"] <= args.max_rg and r["sse_frac"] >= args.min_sse)
        r["sasa_pass1b"] = int(r["n624_buried_frac"] >= args.min_n624 and r["epi_buried_frac"] >= args.min_epi)
        r["pass1b"] = r["alone_fold_pass1b"] * r["sasa_pass1b"]
        r["both_pass_1b"] = int(r["both_pass"]) * r["pass1b"]
    write_tsv(rows, out / "filter1b_N624.tsv")
    (out / "provisional_passers.txt").write_text("\n".join(r["design"] for r in rows if r["both_pass_1b"]) + "\n")
    funnel(rows, failed, sel, args, out)


def funnel(rows, failed, sel, args, out: Path) -> None:
    """Write funnel text: counts, distributions, alternative cutoffs, 20 inspected designs."""
    n = len(rows)
    f1 = [r for r in rows if int(r["both_pass"])]
    fo = [r for r in f1 if r["alone_fold_pass1b"]]
    so = [r for r in fo if r["sasa_pass1b"]]
    L = [f"FILTER 1b funnel (RFD4, {n} designs; PROVISIONAL cutoffs, user decides)",
         f"cutoffs: alone fold = E_raw/res < 0 AND Rg ratio <= {args.max_rg} AND SSE >= {args.min_sse}, plus (only for designs that have relax numbers) "
         f"E_relaxed/res < {args.max_e_relaxed} AND relax CA RMSD <= {args.max_rmsd} A; "
         f"SASA = N624 sc buried >= {args.min_n624} AND epitope sc buried >= {args.min_epi}",
         f"RELAX: first 100 designs (s0-s3) were relaxed (FastRelax cartesian, 2 repeats); later designs were scored raw only (--no-relax, user decision), relax columns empty",
         f"{n} generated -> filter1 both_pass {len(f1)} -> + binder-alone fold {len(fo)} -> + SASA {len(so)}",
         f"independent: alone-fold pass {sum(r['alone_fold_pass1b'] for r in rows)} | SASA pass {sum(r['sasa_pass1b'] for r in rows)} | pass1b {sum(r['pass1b'] for r in rows)}",
         f"failed to score (binder alone): {failed or 'none'}", "", "Distributions (min, deciles 10..90, max):"]
    for k in ("E_raw_per_res", "E_relaxed_per_res", "relax_ca_rmsd", "rg_ratio", "rg_ratio_relaxed", "sse_frac", "hphob_mean_relsasa", "hphob_buried_frac",
              "nonpolar_sasa_share", "n624_buried_frac", "epi_buried_frac", "epi_allatom_buried_frac", "bsa_interface"):
        v = [r[k] for r in rows if not np.isnan(r[k])]
        L.append(f"  {k:24s} {decile_table(v)}")
    L += ["", "Counts at alternative buried-fraction cutoffs (N624 sc >= c AND epitope sc >= c | N624 only | epitope only | + filter1 both_pass):"]
    for c in CUTS:
        a = [r["n624_buried_frac"] >= c for r in rows]; b = [r["epi_buried_frac"] >= c for r in rows]
        L.append(f"  {c:.2f}: both {sum(x and y for x, y in zip(a, b))} | N624 {sum(a)} | epi {sum(b)} | with filter1 "
                 f"{sum(x and y and int(r['both_pass']) for x, y, r in zip(a, b, rows))}")
    L += ["", "20 hand-inspected designs (E = tmol per residue, binder alone):",
          "name\tdesign\tE_raw\tE_relaxed\trelax_rmsd\tnonpolar_exposed(hphob_mean_relsasa)\tN624_buried\tepi_buried\tpass1b"]
    by = {r["design"]: r for r in rows}
    for nm, d in sel.items():
        r = by.get(d)
        if r is None:
            L.append(f"{nm}\t{d}\tnot in this table")
            continue
        L.append(f"{nm}\t{d}\t{r['E_raw_per_res']:.2f}\t{r['E_relaxed_per_res']:.2f}\t{r['relax_ca_rmsd']:.2f}\t{r['hphob_mean_relsasa']:.2f}\t"
                 f"{r['n624_buried_frac']:.2f}\t{r['epi_buried_frac']:.2f}\t{r['pass1b']}")
    (out / "filter1b_funnel.txt").write_text("\n".join(L) + "\n")
    log.info("\n" + "\n".join(L[:4]))


def pick_ladder(rows: list[dict], n: int = 10) -> list[dict]:
    """Among designs with bond_ok and chiral_ok, sort by N624 buried fraction (desc) and take n evenly spaced ranks (100th .. 0th percentile)."""
    ok = sorted((r for r in rows if r["bond_ok"] == "1" and r["chiral_ok"] == "1"), key=lambda r: -float(r["n624_buried_frac"]))
    assert len(ok) >= n, "fewer eligible designs than ladder steps"
    idx = np.round(np.linspace(0, len(ok) - 1, n)).astype(int)
    return [ok[i] for i in idx]


def designs_all(run_dir: Path) -> dict[str, Path]:
    """All shards present under run_dir."""
    return find_designs(run_dir, sorted(int(p.name[5:]) for p in run_dir.glob("shard[0-9]*")))


def run_ladder(designs: dict[str, Path], out: Path, ladder_dir: Path) -> None:
    """Stage ladder: write ladder.tsv and copy the 10 chosen complexes as SASA_01..10.pdb into <ladder_dir>/inputs (render separately)."""
    import shutil
    rows = read_tsv(out / "filter1b_N624.tsv")
    (ladder_dir / "inputs").mkdir(parents=True, exist_ok=True)
    lad = []
    for i, r in enumerate(pick_ladder(rows), 1):
        nm = f"SASA_{i:02d}"
        shutil.copy(designs[r["design"]], ladder_dir / "inputs" / f"{nm}.pdb")
        lad.append({"name": nm, "design": r["design"], "n624_buried_frac": float(r["n624_buried_frac"]), "epi_buried_frac": float(r["epi_buried_frac"]),
                    "E_relaxed_per_res": float(r["E_relaxed_per_res"]), "relax_ca_rmsd": float(r["relax_ca_rmsd"]), "pass1b": r["pass1b"]})
    write_tsv(lad, ladder_dir / "ladder.tsv")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["sasa", "binder", "merge", "ladder"])
    ap.add_argument("--run-dir", default="<DATA_ROOT>/pd/runs/2026-11-20_N624_pipeline/armB_rfd4")
    ap.add_argument("--shards", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--limit", type=int, default=0, help="dry run: first N designs only")
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--round", type=int, default=0, help="resume round tag for binder output files")
    ap.add_argument("--no-relax", action="store_true", help="binder stage: raw tmol energy only (relax columns left empty)")
    ap.add_argument("--nproc", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--filter1", nargs="+", default=["results/N624_pipeline/filter1_N624.tsv"])
    ap.add_argument("--selection", default="figures/design_N624/rfd4_filter1_10v10/selection.tsv")
    ap.add_argument("--ladder-dir", default="<DATA_ROOT>/pd/runs/SASA_ladder")
    ap.add_argument("--min-n624", "--min-n624-buried", dest="min_n624", type=float, default=0.75)  # user decision 2026-11-20 from SASA ladder: SASA_04 (0.754) still ok
    ap.add_argument("--min-epi", type=float, default=0.0)  # epitope criterion dropped (user, 2026-11-20); column kept
    ap.add_argument("--max-e-relaxed", type=float, default=0.0)
    ap.add_argument("--max-rmsd", type=float, default=2.0)
    ap.add_argument("--max-rg", type=float, default=1.5)
    ap.add_argument("--min-sse", type=float, default=0.40)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    random.seed(a.seed); np.random.seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    designs = find_designs(Path(a.run_dir), a.shards)
    if a.limit:
        designs = dict(list(designs.items())[: a.limit])
    log.info("stage %s: %d designs, seed %d, args %s", a.stage, len(designs), a.seed, vars(a))
    if a.stage == "sasa":
        run_sasa(designs, out, a.nproc)
    elif a.stage == "binder":
        import torch
        torch.manual_seed(a.seed)
        run_binder(designs, out, a.part, a.nparts, a.round, not a.no_relax)
    elif a.stage == "merge":
        run_merge(a)
    else:
        run_ladder(designs_all(Path(a.run_dir)), out, Path(a.ladder_dir))


if __name__ == "__main__":
    main()
