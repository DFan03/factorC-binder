"""survivors.py <filter1 tsv> <arm> <cap> [own <designs_gen.tsv> <designs_mpnn.tsv>]: print stage-1 survivors (both_pass=1), sorted by tmol N624 energy, capped.
With 'own': append BoltzGen's own inverse-folded sequence of those survivors to designs_mpnn.tsv as <id>_own."""
import csv, sys
f, arm, cap = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = sorted([r for r in csv.DictReader(open(f), delimiter="\t") if r["arm"] == arm and r["both_pass"] == "1"], key=lambda r: float(r["total"]))
ds = [r["design"] for r in rows[:cap if arm == "BoltzGen" else None]]
if len(sys.argv) > 4 and sys.argv[4] == "own":
    gen = {r["design_id"]: r for r in csv.DictReader(open(sys.argv[5]), delimiter="\t")}
    w = csv.DictWriter(open(sys.argv[6], "a"), ["arm", "design_id", "length", "sequence", "design_struct"], delimiter="\t", extrasaction="ignore")
    for d in ds:
        r = dict(gen[d]); r["design_id"] += "_own"
        if not set("CP") & set(r["sequence"]): w.writerow(r)
else:
    print(" ".join(ds))
