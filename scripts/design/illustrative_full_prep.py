"""Build the run input for the illustrative whole-enzyme run: join selection (name) with picks.tsv. Usage: illustrative_full_prep.py picks.tsv selection.tsv out.tsv [limit]
out columns: design_id (= name, used as AF3 job name), name, source_design_id, batch, sequence."""
import csv, sys
picks = {r["name"]: r for r in csv.DictReader(open(sys.argv[1]), delimiter="\t")}
sel = [r["name"] for r in csv.DictReader(open(sys.argv[2]), delimiter="\t")]
with open(sys.argv[3], "w") as f:
    w = csv.writer(f, delimiter="\t", lineterminator="\n"); w.writerow(["design_id", "name", "source_design_id", "batch", "sequence"])
    for n in sel: w.writerow([n, n, picks[n]["design_id"], picks[n]["batch"], picks[n]["sequence"]])
print("designs", len(sel))
