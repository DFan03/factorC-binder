"""AF3 json per design (target A = Sushi4 574-636 with the cached AF3 full-length target MSA cropped to it; binder B single-sequence).
Usage: make_af3_inputs.py designs.tsv cached_msa_data.json out_dir [seed]. stdlib only. Run AF3 with --resolve_msa_overlaps=false."""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "predict"))
from make_inputs import crop_a3m  # noqa: E402

designs, msa_json, out = sys.argv[1:4]
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
MATURE_START, LO, HI = 26, 574, 636
prot = next(s["protein"] for s in json.load(open(msa_json))["sequences"] if "protein" in s)
tseq = prot["sequence"][LO - MATURE_START:HI - MATURE_START + 1]
tmsa = crop_a3m(prot["unpairedMsa"], LO - MATURE_START, HI - MATURE_START + 1)
assert tmsa.split("\n")[1] == tseq, "cropped query != target"
os.makedirs(out, exist_ok=True)
n = 0
for r in csv.DictReader(open(designs), delimiter="\t"):
    i, b = r["design_id"], r["sequence"]
    d = {"name": i, "modelSeeds": [seed], "dialect": "alphafold3", "version": 2, "sequences": [
        {"protein": {"id": "A", "sequence": tseq, "unpairedMsa": tmsa, "pairedMsa": "", "templates": []}},
        {"protein": {"id": "B", "sequence": b, "unpairedMsa": f">query\n{b}\n", "pairedMsa": "", "templates": []}}]}
    json.dump(d, open(f"{out}/{i}.json", "w"))
    n += 1
print("af3 inputs", n, "target msa rows", tmsa.count(">"))
