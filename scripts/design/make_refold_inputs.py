"""Build Boltz-2 yamls and Chai-1 fastas (target A = Sushi4 574-636, binder B, single sequence, no templates) from designs.tsv.
designs.tsv columns: arm design_id length sequence design_struct. Usage: make_refold_inputs.py designs.tsv target.fasta out_dir"""
import csv
import os
import sys

designs, tfa, out = sys.argv[1:4]
target = "".join(l.strip() for l in open(tfa) if not l.startswith(">"))
os.makedirs(f"{out}/boltz2", exist_ok=True); os.makedirs(f"{out}/chai1", exist_ok=True)
n = 0
for r in csv.DictReader(open(designs), delimiter="\t"):
    i, seq = r["design_id"], r["sequence"]
    with open(f"{out}/boltz2/{i}.yaml", "w") as f:
        f.write("version: 1\nsequences:\n")
        for c, s in (("A", target), ("B", seq)):
            f.write(f"  - protein:\n      id: {c}\n      sequence: {s}\n      msa: empty\n")
    with open(f"{out}/chai1/{i}.fasta", "w") as f:
        f.write(f">protein|name=A\n{target}\n>protein|name=B\n{seq}\n")
    n += 1
print("inputs for", n, "designs")
