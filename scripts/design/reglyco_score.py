"""Glycan-block score with the ReGlyco CLI (`reglyco ensemble`, protein FIXED, offline).

Per complex PDB (target chain + binder chain), glycan and seed two runs with identical settings:
  with    = target + binder        without = target chain only
acceptance = diagnostics.acceptance_rate of ensemble.json (MH accepts / proposals);  score = 1 - acc_with / acc_without.
When the with-binder run returns 0 frames the CLI exits with an error and writes no report: acc_with is recorded as 0
(blocked = True, so the score is 1.0 and it is only a lower bound on the blocking).
Nothing glycoform-specific is hard-coded: glycans come from --glycans (TSV `label<TAB>glycan_id`) or repeated --glycan label=id.
Controls (binder moved, same score formula): --control far (binder shifted 500 A) | centroid (binder centroid moved onto
the centroid of the glycan heavy atoms of the target-only ensemble).
Target residues can be renumbered (--target-offset 573: complex numbering 1..63 -> UniProt 574..636) so --site is the UniProt number.
Needs numpy. Ranking measure that works when every conformer clashes (score saturates at 1): per conformer of the
target-only ensemble the minimum glycan-heavy-atom to binder-atom distance; columns frac_lt1.7, frac_lt3, median_mind, n_conf.
Re-running skips (complex, glycan, seed) rows already in --out. Log lines go to stderr (UTC) and to --log. Output: TSV (--out) + one JSON line per run under --workdir.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("reglyco_score")
FAR_SHIFT = 500.0
COLS = ["complex", "glycan", "control", "seed", "acc_with", "acc_without", "score",
        "frac_lt1.7", "frac_lt3", "median_mind", "n_conf", "v2_frac17", "v2_n3", "v2_median_mind", "frames_with", "frames_without",
        "attempts_with", "attempts_without", "blocked", "fallback_with", "fallback_without", "sec_with", "sec_without"]


def read_pdb_lines(path: Path) -> list[str]:
    return [ln.rstrip("\n") for ln in Path(path).read_text().splitlines() if ln.startswith(("ATOM", "HETATM"))]


def chain_of(line: str) -> str:
    return line[21]


def split_chains(lines: list[str], target: str, binder: str) -> tuple[list[str], list[str]]:
    """Atom lines of the target chain and of the binder chain; raises if either is missing or other chains exist."""
    chains = {chain_of(ln) for ln in lines}
    if not {target, binder} <= chains or chains - {target, binder}:
        raise ValueError(f"expected chains {target},{binder}; found {sorted(chains)}")
    return [ln for ln in lines if chain_of(ln) == target], [ln for ln in lines if chain_of(ln) == binder]


AA3_TO_1 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
            "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
            "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}


def auto_uniprot_624_offset(tgt: list[str], site: int = 624, sequon: str = "CTTNGT", n_idx: int = 3) -> int:
    """Compute residue offset so the N of `sequon` (at `n_idx`) in `tgt` PDB lines becomes `site` (624)."""
    residues: list[tuple[int, str]] = []
    seen: set[int] = set()
    for ln in tgt:
        if not ln.startswith("ATOM"):
            continue
        rnum = int(ln[22:26])
        if rnum not in seen:
            seen.add(rnum)
            residues.append((rnum, AA3_TO_1.get(ln[17:20].strip(), "X")))
    residues.sort(key=lambda x: x[0])
    seq = "".join(aa for _, aa in residues)
    pos = seq.find(sequon)
    if pos == -1:
        raise ValueError(f"sequon {sequon!r} not found in target chain")
    if seq.find(sequon, pos + 1) != -1:
        raise ValueError(f"sequon {sequon!r} occurs multiple times in target chain")
    return site - residues[pos + n_idx][0]


def renumber(lines: list[str], offset: int) -> list[str]:
    """Add `offset` to the residue number (cols 23-26); raises if a number leaves 1..9999."""
    out = []
    for ln in lines:
        n = int(ln[22:26]) + offset
        if not 0 < n < 10000:
            raise ValueError(f"residue number {n} out of PDB range")
        out.append(f"{ln[:22]}{n:4d}{ln[26:]}")
    return out


def coords(line: str) -> tuple[float, float, float]:
    return float(line[30:38]), float(line[38:46]), float(line[46:54])


def centroid(lines: list[str]) -> tuple[float, float, float]:
    xyz = [coords(ln) for ln in lines]
    if not xyz:
        raise ValueError("centroid of zero atoms")
    return tuple(sum(c[i] for c in xyz) / len(xyz) for i in range(3))


def translate(lines: list[str], d: tuple[float, float, float]) -> list[str]:
    out = []
    for ln in lines:
        x, y, z = coords(ln)
        out.append(f"{ln[:30]}{x + d[0]:8.3f}{y + d[1]:8.3f}{z + d[2]:8.3f}{ln[54:]}")
    return out


def glycan_heavy_atoms(ensemble_pdb: Path) -> list[str]:
    """HETATM heavy atoms (no hydrogens) of all MODELs of an ensemble.pdb."""
    return [ln for ln in read_pdb_lines(ensemble_pdb)
            if ln.startswith("HETATM") and ln[76:78].strip() != "H" and not ln[12:16].strip().startswith("H")]


def models_heavy_xyz(ensemble_pdb: Path, skip_first_sugar: bool = False) -> list[np.ndarray]:
    """Glycan heavy-atom coordinates (n,3) per MODEL of an ensemble.pdb (HETATM, no hydrogens).
    skip_first_sugar drops the first glycan residue of each MODEL (the sugar bonded to Asn)."""
    frames, cur, first = [], None, None
    for ln in Path(ensemble_pdb).read_text().splitlines():
        if ln.startswith("MODEL"):
            cur, first = [], None
        elif ln.startswith("ENDMDL"):
            frames.append(np.array(cur, dtype=float).reshape(-1, 3))
            cur = None
        elif cur is not None and ln.startswith("HETATM") and ln[76:78].strip() != "H" and not ln[12:16].strip().startswith("H"):
            first = first or ln[17:27]  # residue name + chain + number of the first glycan residue in this MODEL
            if not (skip_first_sugar and ln[17:27] == first):
                cur.append(coords(ln))
    if not frames:
        raise ValueError(f"no MODEL blocks with glycan atoms in {ensemble_pdb}")
    return frames


def min_distances(frames: list[np.ndarray], binder: list[str]) -> np.ndarray:
    """Per conformer: minimum distance (A) between any glycan heavy atom and any binder atom (hydrogens skipped)."""
    b = np.array([coords(ln) for ln in binder if ln[76:78].strip() != "H"], dtype=float)
    if not len(b):
        raise ValueError("binder has no heavy atoms")
    return np.array([np.sqrt(((f[:, None, :] - b[None, :, :]) ** 2).sum(-1)).min() for f in frames])


def continuous_metrics(frames: list[np.ndarray], binder: list[str]) -> dict:
    """Continuous clash measures per complex over target-only conformers; `frames` must EXCLUDE the first sugar.
    v2_frac17 = mean fraction of glycan heavy atoms within 1.7 A of a binder heavy atom, v2_n3 = mean number within 3 A,
    v2_median_mind = median over conformers of the minimum glycan-binder distance."""
    b = np.array([coords(ln) for ln in binder if ln[76:78].strip() != "H"], dtype=float)
    dmin = [np.sqrt(((f[:, None, :] - b[None, :, :]) ** 2).sum(-1)).min(1) for f in frames]  # per atom, per conformer
    return {"v2_frac17": float(np.mean([(d < 1.7).mean() for d in dmin])), "v2_n3": float(np.mean([(d < 3.0).sum() for d in dmin])),
            "v2_median_mind": float(np.median([d.min() for d in dmin]))}


def distance_summary(md: np.ndarray) -> dict:
    """Fractions of target-only conformers with min glycan-binder distance < 1.7 / < 3 A, and the median."""
    return {"frac_lt1.7": float((md < 1.7).mean()), "frac_lt3": float((md < 3.0).mean()),
            "median_mind": float(np.median(md)), "n_conf": int(len(md))}


def write_pdb(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\nEND\n")


def score(acc_with: float, acc_without: float) -> float:
    """1 - acc_with/acc_without; raises if the baseline acceptance is 0 (target alone blocks the glycan)."""
    if acc_without <= 0:
        raise ValueError("target-only acceptance is 0: score undefined")
    return 1.0 - acc_with / acc_without


def parse_report(report: Path) -> dict:
    d = json.loads(Path(report).read_text())["diagnostics"]
    return {k: d[k] for k in ("acceptance_rate", "attempts", "returned_frames", "requested_frames", "fallback_used")}


def run_reglyco(binary: str, pdb: Path, site: str, glycan: str, frames: int, seed: int, threads: int,
                cache: Path, out: Path, offline: bool = True) -> dict:
    """Run `reglyco ensemble`; returns diagnostics + sec. Zero returned frames -> acceptance 0 (blocked)."""
    out.mkdir(parents=True, exist_ok=True)
    cmd = [binary, "ensemble", "--protein", str(pdb), "--attach", f"{site}={glycan}", "--frames", str(frames),
           "--seed", str(seed), "--threads", str(threads), "--cache", str(cache), "--output", str(out), "--quiet"]
    if offline:
        cmd.append("--offline")
    t0 = time.monotonic()
    p = subprocess.run(cmd, capture_output=True, text=True)
    sec = time.monotonic() - t0
    (out / "stdout.txt").write_text(p.stdout + "\n--- stderr\n" + p.stderr)
    if p.returncode != 0:
        if "returned 0" in p.stderr:
            return {"acceptance_rate": 0.0, "attempts": None, "returned_frames": 0, "requested_frames": frames,
                    "fallback_used": None, "sec": sec}
        raise RuntimeError(f"reglyco failed (rc={p.returncode}): {p.stderr.strip()[-400:]}")
    return {**parse_report(out / "ensemble.json"), "sec": sec}


def run_unit(a, cid: str, tgt: list[str], bnd: list[str], label: str, glycan: str, seed: int) -> dict:
    """One (complex, glycan, seed): without-binder run first (also gives the centroid for the control), then with-binder."""
    wd = Path(a.workdir) / cid / f"{label}_s{seed}_{a.control}"
    wd.mkdir(parents=True, exist_ok=True)
    pdb_wo = wd / "target_only.pdb"
    write_pdb(pdb_wo, tgt)
    kw = dict(binary=a.reglyco, site=a.site, glycan=glycan, frames=a.frames, seed=seed, threads=a.threads, cache=Path(a.cache))
    wo = run_reglyco(pdb=pdb_wo, out=wd / "without", **kw)
    if a.control == "far":
        bnd = translate(bnd, (FAR_SHIFT, 0.0, 0.0))
    elif a.control == "centroid":
        gc, bc = centroid(glycan_heavy_atoms(wd / "without" / "ensemble.pdb")), centroid(bnd)
        bnd = translate(bnd, tuple(g - b for g, b in zip(gc, bc)))
    ds = distance_summary(min_distances(models_heavy_xyz(wd / "without" / "ensemble.pdb"), bnd))
    ds.update(continuous_metrics(models_heavy_xyz(wd / "without" / "ensemble.pdb", skip_first_sugar=True), bnd))
    pdb_w = wd / "with_binder.pdb"
    write_pdb(pdb_w, tgt + bnd)
    w = run_reglyco(pdb=pdb_w, out=wd / "with", **kw)
    row = {"complex": cid, "glycan": label, "control": a.control, "seed": seed, "acc_with": w["acceptance_rate"],
           "acc_without": wo["acceptance_rate"], "score": score(w["acceptance_rate"], wo["acceptance_rate"]), **{k: round(v, 4) for k, v in ds.items()},
           "frames_with": w["returned_frames"], "frames_without": wo["returned_frames"],
           "attempts_with": w["attempts"], "attempts_without": wo["attempts"], "blocked": w["returned_frames"] == 0,
           "fallback_with": w["fallback_used"], "fallback_without": wo["fallback_used"],
           "sec_with": round(w["sec"], 2), "sec_without": round(wo["sec"], 2)}
    log.info("done %s", json.dumps(row))
    return row


def finished_keys(out: Path, control: str) -> set:
    """(complex, glycan, seed) already present in the result TSV for this control."""
    if not Path(out).exists():
        return set()
    with open(out, newline="") as fh:
        return {(r["complex"], r["glycan"], r["seed"]) for r in csv.DictReader(fh, delimiter="\t") if r["control"] == control}


def load_glycans(a) -> dict[str, str]:
    g = {}
    if a.glycans:
        for ln in Path(a.glycans).read_text().splitlines():
            if ln.strip() and not ln.startswith("#"):
                k, v = ln.split("\t")[:2]
                g[k.strip()] = v.strip()
    for s in a.glycan or []:
        k, v = s.split("=", 1)
        g[k] = v
    if not g:
        raise SystemExit("no glycans: use --glycans FILE or --glycan label=id")
    return g


def prefetch(a, glycans: dict[str, str]) -> None:
    """Online step: let the CLI download each glycan bundle (Level 1) into --cache using the first complex's target chain."""
    cid, path = a.complex[0]
    tgt, _ = split_chains(read_pdb_lines(path), a.target_chain, a.binder_chain)
    wd = Path(a.workdir) / "prefetch"
    wd.mkdir(parents=True, exist_ok=True)
    offset = auto_uniprot_624_offset(tgt) if a.auto_uniprot_624 else a.target_offset
    write_pdb(wd / "target_only.pdb", renumber(tgt, offset))
    for label, gid in glycans.items():
        r = run_reglyco(a.reglyco, wd / "target_only.pdb", a.site, gid, 5, 0, a.threads, Path(a.cache), wd / label, offline=False)
        log.info("prefetched %s (%s): %s frames", label, gid, r["returned_frames"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--complex", action="append", required=True, metavar="ID=PDB", help="complex id and relaxed complex PDB (repeatable)")
    ap.add_argument("--glycans", help="TSV label<TAB>glycan_id (GlyTouCan id or bundle path)")
    ap.add_argument("--glycan", action="append", metavar="LABEL=ID")
    ap.add_argument("--site", required=True, help="CHAIN:RESNUM in the numbering after --target-offset, e.g. A:624")
    ap.add_argument("--target-chain", default="A")
    ap.add_argument("--binder-chain", default="B")
    ap.add_argument("--target-offset", type=int, default=0)
    ap.add_argument("--auto-uniprot-624", action="store_true",
                    help="auto-compute per-complex target offset from CTTNGT sequon so N becomes 624 (overrides --target-offset)")
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--control", choices=["none", "far", "centroid"], default="none")
    ap.add_argument("--reglyco", default="<DATA_ROOT>/pd/tools/reglyco/bin/reglyco")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--out", required=True, help="result TSV (appended per run, header if new)")
    ap.add_argument("--threads", type=int, default=4, help="threads per reglyco process")
    ap.add_argument("--jobs", type=int, default=8, help="parallel reglyco units; threads*jobs is the CPU cap (<=32)")
    ap.add_argument("--prefetch-only", action="store_true", help="download the glycan bundles (ONLINE), then exit")
    ap.add_argument("--log", help="log file (UTC)")
    a = ap.parse_args(argv)
    if a.threads * a.jobs > 32:
        ap.error("threads*jobs must be <= 32")
    a.complex = [tuple(c.split("=", 1)) for c in a.complex]
    logging.Formatter.converter = time.gmtime
    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), *([logging.FileHandler(a.log)] if a.log else [])])
    glycans = load_glycans(a)
    Path(a.workdir).mkdir(parents=True, exist_ok=True)
    if a.prefetch_only:
        prefetch(a, glycans)
        return 0
    units = []
    for cid, path in a.complex:
        t, b = split_chains(read_pdb_lines(path), a.target_chain, a.binder_chain)
        offset = auto_uniprot_624_offset(t) if a.auto_uniprot_624 else a.target_offset
        t, b = renumber(t, offset), b
        units += [(cid, t, b, lab, gid, s) for lab, gid in glycans.items() for s in a.seeds]
    out = Path(a.out)
    done = finished_keys(out, a.control)
    todo = [u for u in units if (u[0], u[3], str(u[5])) not in done]
    log.info("%d units total, %d already done (resume), control=%s, frames=%d", len(units), len(done), a.control, a.frames)
    new = not out.exists()
    t0, n = time.monotonic(), 0
    with cf.ThreadPoolExecutor(a.jobs) as ex, out.open("a", newline="") as fh:
        w = csv.DictWriter(fh, COLS, delimiter="\t")
        if new:
            w.writeheader()
        for row in ex.map(lambda u: run_unit(a, *u), todo):
            w.writerow(row)
            fh.flush()
            n += 1
            el = time.monotonic() - t0
            log.info("progress done %d/%d eta %.0fs", len(units) - len(todo) + n, len(units), el / n * (len(todo) - n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
