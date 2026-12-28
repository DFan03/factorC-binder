#!/usr/bin/env python3
"""Foldability check of a hallucination trajectory (AF2 PDBs and/or af3_hall CIFs): per chain secondary structure (biotite P-SEA:
a=helix, b=strand, c=coil), mean pLDDT (B-factor; scaled to 0-1), interface heavy-atom contacts (<5 A) and sequence identity to
the start, for the first and last frame (+ every Nth frame). Usage: analyze_foldable.py <label>:<dir-or-glob> ... [--every N]
Frames = *.pdb / *.cif in the folder, natural-sorted (AF2: af2h_models/*.pdb; AF3: af3/trajectory/*.cif)."""
import argparse, glob, os, re, sys
import numpy as np
import biotite.structure as bs
import biotite.structure.io as bsio
import biotite.structure.io.pdb as pdb
import biotite.structure.io.pdbx as pdbx
from biotite.sequence import ProteinSequence

def nat(p): return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", os.path.basename(p))]

def load(f):
    if f.endswith(".cif"):
        a = pdbx.get_structure(pdbx.CIFFile.read(f), model=1, extra_fields=["b_factor"])
    else:
        a = pdb.PDBFile.read(f).get_structure(model=1, extra_fields=["b_factor"])
    return a[(~a.hetero) & (a.element != "H")]

def seq_of(ch):
    ca = ch[ch.atom_name == "CA"]
    return "".join(ProteinSequence.convert_letter_3to1(r) if r in ProteinSequence._dict_3to1 else "X" for r in ca.res_name)

def frame_stats(a):
    out = {}
    chains = sorted(set(a.chain_id))
    for c in chains:
        ch = a[a.chain_id == c]
        sse = bs.annotate_sse(ch)
        n = max(len(sse), 1)
        pl = float(np.mean(ch.b_factor)); pl = pl / 100.0 if pl > 1.5 else pl
        out[c] = dict(n=len(sse), a=(sse == "a").sum() / n, b=(sse == "b").sum() / n, c=(sse == "c").sum() / n, plddt=pl, seq=seq_of(ch))
    if len(chains) >= 2:
        A, B = a[a.chain_id == chains[0]], a[a.chain_id == chains[1]]
        cell = bs.CellList(B, 5.0)
        out["contacts"] = int(sum(len(np.unique(cell.get_atoms(x, 5.0))) > 0 for x in A.coord))
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("targets", nargs="+"); ap.add_argument("--every", type=int, default=0)
    a = ap.parse_args()
    for t in a.targets:
        label, path = t.split(":", 1)
        files = sorted(glob.glob(os.path.join(path, "*.pdb")) + glob.glob(os.path.join(path, "*.cif")), key=nat)
        files = [f for f in files if "replay_check" not in f]
        if not files: print(label, "no frames in", path); continue
        pick = [0, len(files) - 1] if not a.every else sorted(set(list(range(0, len(files), a.every)) + [len(files) - 1]))
        s0 = frame_stats(load(files[0]))
        print(f"== {label}: {len(files)} frames")
        print("frame\tchain\tlen\thelix\tstrand\tcoil\tplddt\tseq_id_vs_start\tinterface_contact_atoms")
        for i in pick:
            s = frame_stats(load(files[i])); nm = os.path.basename(files[i])[:34]
            for c in [k for k in s if k != "contacts"]:
                ident = sum(x == y for x, y in zip(s[c]["seq"], s0[c]["seq"])) / max(len(s0[c]["seq"]), 1)
                print(f"{nm}\t{c}\t{s[c]['n']}\t{s[c]['a']:.2f}\t{s[c]['b']:.2f}\t{s[c]['c']:.2f}\t{s[c]['plddt']:.2f}\t{ident:.2f}\t{s.get('contacts','')}")
if __name__ == "__main__":
    main()
