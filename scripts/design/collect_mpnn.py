"""Collect MPNN sequences for stage-1 survivors into a designs tsv (C/P hard-checked). Usage: collect_mpnn.py <arm label> <armdir> <complexes dir> <out tsv> design1 design2 ...
Sequence = binder part (after ':') of each designed record in <armdir>/mpnn/<design>/seqs/<design>.fa (first record = input, skipped)."""
import csv, sys, os
arm, ad, cx, out, ds = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
rows = []
for d in ds:
    fa = f"{ad}/mpnn/{d}/seqs/{d}.fa"
    if not os.path.exists(fa): print("missing", d); continue
    recs = [l.strip() for l in open(fa) if not l.startswith(">")][1:]
    for k, s in enumerate(recs, 1):
        b = s.split(":")[-1]
        rows.append(dict(arm=arm, design_id=f"{d}_s{k}", length=len(b), sequence=b, design_struct=f"{cx}/{d}.pdb"))
bad = [r["design_id"] for r in rows if set("CP") & set(r["sequence"])]
w = csv.DictWriter(open(out, "w"), ["arm", "design_id", "length", "sequence", "design_struct"], delimiter="\t"); w.writeheader()
w.writerows([r for r in rows if r["design_id"] not in bad])
print(arm, "sequences", len(rows), "excluded for C/P", len(bad))
