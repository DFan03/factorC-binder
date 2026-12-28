"""Collect the best model of every Factor C prediction in ONE folder and build ONE aligned PyMOL session.
Env `pymol`:  python collect_align.py [--out <DATA_ROOT>/pd/runs/factorC_all]
Output folder (visible on the Mac in ~/work_runs/factorC_all):
  models/<tool>__<construct>.cif   copy of the best-ranked model (original numbering)
  factorC_enzyme.pse               full enzyme (zymogen + activated) models; factorC_<domain>.pse one file per subunit
                                   (CTLD, Sushi4, CTLD-Sushi4, Sushi4-Sushi5, S1, Sushi5-S1). Models renumbered to UniProt
                                   P28175, aligned on the AlphaFold DB model (control, grey), one colour per model,
                                   glycosylation Asn shown as sticks and labelled ONCE (on the control), glycans as sticks
  index.tsv                        tool, construct, ranking score, CA RMSD to the control, file
Best model = highest ranking score (Chai-1 aggregate_score over all seeds/samples; AF3 ranking_score).
Re-run after each wave; it rebuilds everything. FULL runs win over DRY runs for the same tool+construct.
"""
import argparse, csv, glob, json, os, shutil
import numpy as np
from pymol import cmd

RUNS = "<DATA_ROOT>/pd/runs"
REF = "<DATA_ROOT>/pd/inputs/factorC/reference/AF-P28175-F1-model_v6.cif"
MANIFEST = "<DATA_ROOT>/pd/inputs/factorC/manifest.json"
SITES = [523, 534, 624, 740, 767, 912]          # UniProt N-glycosylation annotation
KEY = {523, 624, 767}
EXCLUDE = set(os.environ.get("EXCLUDE_CONSTRUCTS", "activated").split(","))   # proenzyme-only project: activated-form runs stay on disk but are not collected/plotted
COLOURS = ["marine", "orange", "forest", "firebrick", "purpleblue", "salmon", "teal", "olive", "violetpurple", "deepsalmon",
           "limon", "slate", "hotpink", "brown", "lightteal", "yelloworange", "skyblue", "palegreen", "deepolive", "lightmagenta"]


def candidates():
    """yield (tool, construct, score, cif, dry) for every finished prediction"""
    for tool, name, score, cif, dry in _candidates():
        if name.split("_")[0] not in EXCLUDE and name not in EXCLUDE:
            yield tool, name, score, cif, dry


def _candidates():
    for rd in sorted(glob.glob(f"{RUNS}/*_factorC_predict*")):
        dry = rd.endswith("_dry")
        for d in glob.glob(f"{rd}/chai1/*/"):
            name = d.rstrip("/").split("/")[-1]
            for sc in glob.glob(f"{d}seed-*/scores.model_idx_*.npz"):
                cif = sc.replace("scores.", "pred.").replace(".npz", ".cif")
                if os.path.exists(cif):
                    yield "chai1", name, float(np.load(sc)["aggregate_score"].ravel()[0]), cif, dry
        for d in glob.glob(f"{rd}/boltz2/*/"):          # Boltz-2: best of 3 seeds x 5 samples by confidence_score
            name = d.rstrip("/").split("/")[-1]
            for cj in glob.glob(f"{d}seed-*/boltz_results_{name}/predictions/{name}/confidence_{name}_model_*.json"):
                cif = cj.replace("confidence_", "").replace(".json", ".cif")
                if os.path.exists(cif):
                    yield "boltz2", name, float(json.load(open(cj))["confidence_score"]), cif, dry
        for d in glob.glob(f"{rd}/af3/*/"):
            name = d.rstrip("/").split("/")[-1]
            rk = f"{d}{name}_ranking_scores.csv"
            if not os.path.exists(rk):
                continue
            b = max(csv.DictReader(open(rk)), key=lambda r: float(r["ranking_score"]))
            c = glob.glob(f"{d}seed-{b['seed']}_sample-{b['sample']}/model.cif") or glob.glob(f"{d}{name}_model.cif")
            if c:
                yield "af3", name, float(b["ranking_score"]), c[0], dry


def group_of(name):
    g = name.split("_")[0]
    return "enzyme" if g in ("full", "activated") else g


def build(out, group, items, man):
    """one session per group: control (grey, labelled once) + one colour per model, no labels on the models"""
    cmd.reinitialize(); cmd.bg_color("white")
    cmd.load(REF, "UniProt_AFDB_control"); cmd.hide("everything", "UniProt_AFDB_control")
    cmd.show("cartoon", "UniProt_AFDB_control"); cmd.color("grey70", "UniProt_AFDB_control")
    rows = []; glo, ghi = 10**6, 0
    for i, ((tool, name), (score, cif, _, dry)) in enumerate(sorted(items, key=lambda kv: (kv[0][1], kv[0][0]))):
        dst = f"{out}/models/{tool}__{name}.cif"; shutil.copy(cif, dst)
        obj, col = f"{tool}__{name}", COLOURS[i % len(COLOURS)]
        cmd.load(dst, obj)
        e = man.get(name)
        if e:   # cif numbering is 1..n per chain -> UniProt numbering
            for ch in e["chains"]:
                cmd.alter(f"{obj} and polymer and chain {ch['id']}", f"resi=str(int(resi)+{ch['start']-1})")
            cmd.sort()
        lo = min(c["start"] for c in e["chains"]) if e else 1; hi = max(c["end"] for c in e["chains"]) if e else 1019
        r = cmd.align(f"{obj} and polymer and name CA", f"UniProt_AFDB_control and name CA and resi {lo}-{hi}", cycles=5)
        rmsd = round(r[0], 2) if r and r[1] > 0 else "NA"
        cmd.hide("everything", obj); cmd.show("cartoon", f"{obj} and polymer"); cmd.color(col, obj)
        cmd.show("sticks", f"{obj} and polymer and resn ASN and resi " + "+".join(map(str, SITES)))
        cmd.show("sticks", f"{obj} and not polymer and not resn HOH")
        cmd.util.cnc(obj)
        glo, ghi = min(glo, lo), max(ghi, hi)
        rows.append((group, tool, name, col, round(score, 3), rmsd, "DRY" if dry else "FULL", dst))
    if group != "enzyme":   # subunit/domain sessions: crop the control to the modelled residue range
        cmd.remove(f"UniProt_AFDB_control and not resi {glo}-{ghi}")
    ref_sel = "UniProt_AFDB_control and polymer and resn ASN and resi " + "+".join(map(str, SITES))
    cmd.show("sticks", ref_sel); cmd.color("grey30", ref_sel); cmd.label(f"{ref_sel} and name CA", '"N"+resi')   # labels ONCE, control only
    cmd.set("label_size", 20); cmd.set("label_color", "black")
    cmd.zoom("all"); cmd.save(f"{out}/factorC_{group}.pse")
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{RUNS}/factorC_all"); a = ap.parse_args()
    man = {e["name"]: e for e in json.load(open(MANIFEST))["entries"]}
    best = {}
    for tool, name, score, cif, dry in candidates():
        k, cur = (tool, name), best.get((tool, name))
        if cur is None or (cur[3] and not dry) or (cur[3] == dry and score > cur[0]):
            best[k] = (score, cif, name, dry)
    os.makedirs(f"{a.out}/models", exist_ok=True); os.makedirs(f"{a.out}/models_excluded", exist_ok=True)
    for ex in EXCLUDE:   # move stale models of excluded constructs out of models/ so every downstream script ignores them
        for f in glob.glob(f"{a.out}/models/*__{ex}_*.cif"): shutil.move(f, f"{a.out}/models_excluded/")
    groups = {}
    for k, v in best.items(): groups.setdefault(group_of(k[1]), []).append((k, v))
    for old in glob.glob(f"{a.out}/factorC_*.pse"): os.remove(old)
    allrows = []
    for g in sorted(groups): allrows += build(a.out, g, groups[g], man)
    with open(f"{a.out}/index.tsv", "w") as f:
        f.write("session\ttool\tconstruct\tcolour_in_session\tranking_score\tCA_RMSD_to_AFDB_A\trun\tfile\n")
        for r in allrows: f.write("\t".join(map(str, r)) + "\n")
    print(f"{len(allrows)} models in {len(groups)} sessions -> {a.out}: " + ", ".join(f"factorC_{g}.pse" for g in sorted(groups)))


if __name__ == "__main__":
    main()
