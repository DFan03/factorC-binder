"""AF3 json per design against the WHOLE proenzyme (chain A = 994 aa mature Factor C, cached full-length MSA; chain B = binder, single-sequence).
Usage: make_af3_full_inputs.py designs.tsv cached_msa_data.json out_dir [seed]. stdlib only. Run AF3 with --resolve_msa_overlaps=false.
Target numbering: chain A residue i (1-based) = UniProt i+25 (MATURE_START 26); UniProt 624 must be Asn (asserted)."""
import csv, json, os, sys
designs, msa_json, out = sys.argv[1:4]
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
prot = next(s["protein"] for s in json.load(open(msa_json))["sequences"] if "protein" in s)
tseq, tmsa = prot["sequence"], prot["unpairedMsa"]
assert tseq[624 - 26] == "N" and tmsa.split("\n")[1] == tseq, "numbering/MSA mismatch"
os.makedirs(out, exist_ok=True); n = 0
for r in csv.DictReader(open(designs), delimiter="\t"):
    i, b = r["design_id"], r["sequence"]
    d = {"name": i, "modelSeeds": [seed], "dialect": "alphafold3", "version": 2, "sequences": [
        {"protein": {"id": "A", "sequence": tseq, "unpairedMsa": tmsa, "pairedMsa": "", "templates": []}},
        {"protein": {"id": "B", "sequence": b, "unpairedMsa": f">query\n{b}\n", "pairedMsa": "", "templates": []}}]}
    json.dump(d, open(f"{out}/{i}.json", "w")); n += 1
print("af3 full inputs", n, "target len", len(tseq))
