"""ARM B: collect ProteinMPNN sequences (binder part after ':') into designs.tsv. Usage: collect_rfd4.py <armB dir> <out designs.tsv>"""
import glob
import os
import sys

arm, out = sys.argv[1:3]
rows = []
for fa in sorted(glob.glob(f"{arm}/mpnn/*/seqs/*.fa")):
    d = os.path.basename(fa)[:-3]
    recs = [l.strip() for l in open(fa) if not l.startswith(">")][1:]  # first record = input (native) sequence
    for k, s in enumerate(recs, 1):
        b = s.split(":")[-1]
        rows.append(("RFD4+MPNN", f"rfd4_{d}_s{k}", len(b), b, f"{arm}/complexes/{d}.pdb"))
with open(out, "w") as f:
    f.write("arm\tdesign_id\tlength\tsequence\tdesign_struct\n")
    f.writelines("\t".join(map(str, r)) + "\n" for r in rows)
print("designs", len(rows))
