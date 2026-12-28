#!/usr/bin/env python3
"""List the solvent-exposed (surface) residues of a protein structure, optionally excluding functional residues you want to keep.

Use it to decide which positions `af3_hall` may mutate when the goal is solubility (mutate the surface, keep the core and the functional
residues). Same definition as af3_hall's `mask_mode: surface`: relative SASA >= cutoff (default 0.25), SASA of each chain computed ALONE
(the expressed monomer) unless --context complex; relative SASA = residue SASA / Tien-2013 maximum for that residue type.

Input: .pdb or .cif / .mmcif (model 1, heavy atoms, first altloc). Indices are 1-based positions in the chain sequence (what af3_hall
uses), NOT the PDB residue numbers; --show-resnum also prints the PDB numbering.

Examples
  python surface_residues.py design.cif
  python surface_residues.py design.cif --chains A,B --exclude A:12,A:30-33,B:5     # keep functional residues fixed
  python surface_residues.py design.cif --exclude 12,30-33                          # no chain prefix = every chain
  python surface_residues.py design.cif --json                                       # machine-readable
Paste into an af3_hall YAML (per protomer):
  mask_mode: surface
  mask_exclude: {A: [12, 30-33], B: [5]}
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from af3_hall.config import AA3_TO_1  # noqa: E402
from af3_hall.solubility import surface_indices  # noqa: E402


class _Chain:
    """Minimal duck-typed chain (what surface_indices needs)."""

    def __init__(self, cid: str) -> None:
        self.cid, self.resnames, self.resnums, self.elements, self._xyz, self._ares = cid, [], [], [], [], []

    def add(self, resnum: str, resname: str, element: str, xyz: tuple[float, float, float]) -> None:
        if not self.resnums or self.resnums[-1] != resnum:
            self.resnums.append(resnum)
            self.resnames.append(resname)
        self.elements.append(element)
        self._xyz.append(xyz)
        self._ares.append(len(self.resnames) - 1)

    @property
    def xyz(self) -> np.ndarray:
        return np.asarray(self._xyz, dtype=np.float64).reshape((-1, 3))

    @property
    def atom_res(self) -> np.ndarray:
        return np.asarray(self._ares, dtype=np.int64)


def _element(name: str, given: str = "") -> str:
    e = (given or re.sub(r"[^A-Za-z]", "", name)[:1]).upper()
    return e or "C"


def read_chains(path: str | Path) -> dict[str, _Chain]:
    """Protein chains of model 1 (standard amino acids only) from a PDB or mmCIF file, stdlib only."""
    path = Path(path)
    chains: dict[str, _Chain] = {}

    def _put(cid: str, resnum: str, resname: str, aname: str, el: str, x: float, y: float, z: float) -> None:
        if resname not in AA3_TO_1 or el == "H":
            return
        chains.setdefault(cid, _Chain(cid)).add(resnum, resname, el, (x, y, z))

    text = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if path.suffix.lower() in (".cif", ".mmcif"):
        cols: list[str] = []
        in_loop = False
        seen_alt: dict[tuple, str] = {}
        for ln in text:
            if ln.startswith("loop_"):
                cols, in_loop = [], True
                continue
            if in_loop and ln.startswith("_atom_site."):
                cols.append(ln.strip().split(".", 1)[1])
                continue
            if in_loop and cols and ln.strip() and not ln.startswith(("_", "#", "loop_")):
                f = ln.split()
                if len(f) < len(cols):
                    continue
                d = dict(zip(cols, f))
                if d.get("group_PDB", "ATOM") != "ATOM" or d.get("pdbx_PDB_model_num", "1") != "1":
                    continue
                alt = d.get("label_alt_id", ".")
                cid = d.get("auth_asym_id") or d.get("label_asym_id", "A")
                resnum = d.get("auth_seq_id") or d.get("label_seq_id", "0")
                aname = d.get("label_atom_id", d.get("auth_atom_id", "C")).strip('"')
                key = (cid, resnum, aname)
                if alt not in (".", "?", "A"):
                    continue
                if key in seen_alt:
                    continue
                seen_alt[key] = alt
                _put(cid, resnum, d.get("label_comp_id", d.get("auth_comp_id", "UNK")), aname,
                     _element(aname, d.get("type_symbol", "")), float(d["Cartn_x"]), float(d["Cartn_y"]), float(d["Cartn_z"]))
            elif in_loop and cols and (ln.startswith("#") or ln.startswith("_")):
                in_loop = False
    else:
        for ln in text:
            if ln.startswith("ENDMDL"):
                break
            if not ln.startswith("ATOM") or ln[16] not in " A":
                continue
            _put(ln[21], ln[22:27].strip(), ln[17:20].strip(), ln[12:16].strip(), _element(ln[12:16].strip(), ln[76:78].strip()),
                 float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
    if not chains:
        raise ValueError(f"no protein atoms found in {path}")
    return chains


def parse_exclude(raw: str | None, chain_ids: list[str]) -> dict[str, set[int]]:
    """'A:12,A:30-33,B:5' or '12,30-33' (no prefix = every chain) -> {chain: set of 1-based positions}."""
    out: dict[str, set[int]] = {c: set() for c in chain_ids}
    for tok in (raw or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        cid, _, rng = tok.rpartition(":") if ":" in tok else ("", "", tok)
        a, _, b = rng.partition("-")
        nums = set(range(int(a), int(b or a) + 1))
        for c in ([cid] if cid else chain_ids):
            if c not in out:
                raise SystemExit(f"--exclude: chain {c!r} not in structure (chains: {chain_ids})")
            out[c] |= nums
    return out


def surface_residues(
    path: str | Path,
    chains: list[str] | None = None,
    cutoff: float = 0.25,
    context: str = "monomer",
    exclude: str | dict[str, set[int]] | None = None,
) -> dict[str, dict]:
    """{chain: {"surface": [1-based indices after exclusion], "excluded": [...], "n_residues": N, "sequence": str, "resnums": [...]}}."""
    allc = read_chains(path)
    ids = chains or list(allc)
    missing = [c for c in ids if c not in allc]
    if missing:
        raise SystemExit(f"chain(s) {missing} not found; chains in file: {list(allc)}")
    excl = exclude if isinstance(exclude, dict) else parse_exclude(exclude, ids)
    out: dict[str, dict] = {}
    for cid in ids:
        ch = allc[cid]
        nums = [int(re.sub(r"[^0-9-]", "", n) or 0) for n in ch.resnums]
        gaps = [(a, b) for a, b in zip(nums, nums[1:]) if b - a > 1]
        if gaps:
            print(f"WARNING chain {cid}: residue numbering has {len(gaps)} gap(s) (e.g. {gaps[0][0]}->{gaps[0][1]}); indices count RESOLVED residues "
                  f"only, so they differ from sequence positions after a gap. Use --show-resnum to map to PDB numbers.", file=sys.stderr)
        ctx = [allc[o] for o in allc if o != cid] if context == "complex" else []
        idx = [i + 1 for i in surface_indices(ch, AA3_TO_1, cutoff, context_chains=ctx)]
        kept = [i for i in idx if i not in excl.get(cid, set())]
        out[cid] = {
            "surface": kept,
            "excluded": sorted(set(idx) & excl.get(cid, set())),
            "n_residues": len(ch.resnames),
            "sequence": "".join(AA3_TO_1[r] for r in ch.resnames),
            "resnums": ch.resnums,
        }
    return out


def _fmt_ranges(idx: list[int]) -> str:
    if not idx:
        return ""
    out, a, b = [], idx[0], idx[0]
    for i in idx[1:]:
        if i == b + 1:
            b = i
            continue
        out.append(f"{a}-{b}" if b > a else str(a))
        a = b = i
    out.append(f"{a}-{b}" if b > a else str(a))
    return ",".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("structure", help=".pdb / .cif / .mmcif")
    ap.add_argument("--chains", default=None, help="comma-separated chain ids (default: all protein chains)")
    ap.add_argument("--cutoff", type=float, default=0.25, help="relative SASA threshold for 'surface' (default 0.25)")
    ap.add_argument("--context", choices=("monomer", "complex"), default="monomer", help="SASA of the chain alone (default) or inside the complex")
    ap.add_argument("--exclude", default=None, help="functional residues to keep out, 1-based: A:12,A:30-33,B:5 (no prefix = all chains)")
    ap.add_argument("--zero-based", action="store_true", help="print 0-based indices instead of 1-based")
    ap.add_argument("--show-resnum", action="store_true", help="also print PDB residue numbers of the surface residues")
    ap.add_argument("--json", action="store_true", help="print JSON")
    a = ap.parse_args(argv)
    res = surface_residues(a.structure, a.chains.split(",") if a.chains else None, a.cutoff, a.context, a.exclude)
    sh = -1 if a.zero_based else 0
    if a.json:
        print(json.dumps({c: {**v, "surface": [i + sh for i in v["surface"]]} for c, v in res.items()}, indent=1))
        return 0
    for cid, v in res.items():
        s = v["surface"]
        print(f"chain {cid}: {len(s)} surface / {v['n_residues']} residues (cutoff {a.cutoff}, {a.context})"
              + (f", excluded functional: {_fmt_ranges(v['excluded'])}" if v["excluded"] else ""))
        print("  " + ",".join(str(i + sh) for i in s))
        if a.show_resnum:
            print("  PDB resnum: " + ",".join(v["resnums"][i - 1] for i in s))
    print("\n# af3_hall YAML:\nmask_mode: surface" + ("" if a.cutoff == 0.25 else f"\nsurface_cutoff: {a.cutoff}"))
    ex = {c: v["excluded"] for c, v in res.items() if v["excluded"]}
    if ex:
        print("mask_exclude: {" + ", ".join(f"{c}: [{_fmt_ranges(v)}]" for c, v in ex.items()) + "}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
