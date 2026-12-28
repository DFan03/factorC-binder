"""ARM A: convert BoltzGen intermediate designs to chain A=target(1..63) / chain B=binder(1..n) PDBs + designs.tsv.
Usage: boltzgen_collect.py <boltzgen out dir> <arm dir> [id prefix, default bg_] [designs tsv name]. Env mpnn (biopython). BoltzGen writes binder as chain A and target as chain B (swapped here).
backbone complexes (design step)  -> <arm>/complexes_bb/<id>.pdb  (for the tmol pre-gate)
inverse-folded complexes          -> <arm>/complexes_if/<id>.pdb  (sequence-bearing; design_struct in designs.tsv)
Also records whether the design survived BoltzGen's own filter (final_ranked_designs, if the step finished)."""
import csv, glob, os, sys
from Bio.PDB import MMCIFParser, PDBIO, Select
from Bio.SeqUtils import seq1

out, arm = sys.argv[1:3]; PRE = sys.argv[3] if len(sys.argv) > 3 else "bg_"; TSV = sys.argv[4] if len(sys.argv) > 4 else "designs_all.tsv"
NT = 63


class Keep(Select):
    def __init__(s, ch): s.ch = ch
    def accept_chain(s, c): return c.id == s.ch
    def accept_residue(s, r): return r.id[0] == " "


def convert(src, dst):
    st = MMCIFParser(QUIET=True).get_structure("s", src); m = st[0]
    ch = {c.id: [r for r in c if r.id[0] == " "] for c in m}
    tid = next(k for k, v in ch.items() if len(v) == NT); bid = next(k for k in ch if k != tid)
    for k, new in ((tid, "A"), (bid, "B")):
        for n, r in enumerate(ch[k], 1): r.id = (" ", 10000 + n, " ")
    for n, r in enumerate(ch[tid], 1): r.id = (" ", n, " ")
    for n, r in enumerate(ch[bid], 1): r.id = (" ", n, " ")
    m[tid].id = "tmpA"; m[bid].id = "B"; m["tmpA"].id = "A"
    io = PDBIO(); io.set_structure(st); io.save(dst)
    return "".join(seq1(r.resname) for r in ch[bid])


os.makedirs(f"{arm}/complexes_bb", exist_ok=True); os.makedirs(f"{arm}/complexes_if", exist_ok=True)
fin = set()
for f in glob.glob(f"{out}/final_ranked_designs/**/*.cif", recursive=True):
    fin.add(os.path.basename(f))
met = {}
mf = f"{out}/final_ranked_designs/all_designs_metrics.csv"
if os.path.exists(mf):
    met = {r["id"]: r for r in csv.DictReader(open(mf))}
rows = []
for f in sorted(glob.glob(f"{out}/intermediate_designs_inverse_folded/spec_*.cif")):
    n = os.path.basename(f)[:-4]; i = PRE + n.split("_")[1]
    convert(f"{out}/intermediate_designs/{n}.cif", f"{arm}/complexes_bb/{i}.pdb")
    seq = convert(f, f"{arm}/complexes_if/{i}.pdb")
    rows.append(dict(arm="BoltzGen", design_id=i, length=len(seq), sequence=seq, design_struct=f"{arm}/complexes_if/{i}.pdb",
                     in_boltzgen_final=int(any(n in x for x in fin)),
                     design_ptm=met.get(n, {}).get("design_ptm", ""), design_to_target_iptm=met.get(n, {}).get("design_to_target_iptm", ""),
                     min_design_to_target_pae=met.get(n, {}).get("min_design_to_target_pae", "")))
with open(f"{arm}/{TSV}", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0]), delimiter="\t"); w.writeheader(); w.writerows(rows)
print("collected", len(rows), "in final", sum(r["in_boltzgen_final"] for r in rows))
