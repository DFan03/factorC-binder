"""Cut the Sushi4 domain (UniProt 574-636) out of a predicted model and define the N624 epitope.

Input model numbering is local (construct = 564-646, residue i -> UniProt i+offset). Output: target PDB in
UniProt numbering (chain A) and epitope.tsv (surface residues, CA within RADIUS A of N624 CA, residue SASA > SASA_MIN).
Run in env mpnn (biopython). No randomness.
"""
import argparse
import sys

from Bio.PDB import MMCIFParser, PDBIO, Select
from Bio.PDB.Polypeptide import three_to_index, index_to_one
from Bio.PDB.SASA import ShrakeRupley

SITE, LO, HI = 624, 574, 636


class DomainSelect(Select):
    def accept_residue(self, res):
        return LO <= res.id[1] <= HI and res.id[0] == " "


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--offset", type=int, default=563, help="UniProt = local + offset (construct starts at 564)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--radius", type=float, default=10.0)
    ap.add_argument("--sasa-min", type=float, default=20.0)
    a = ap.parse_args()

    chain = next(MMCIFParser(QUIET=True).get_structure("m", a.model)[0].get_chains())
    for r in list(chain):  # renumber to UniProt, drop flanks (two passes avoid id clashes)
        r.id = (" ", r.id[1] + 1000 + a.offset, " ")
    for r in list(chain):
        r.id = (" ", r.id[1] - 1000, " ")
        if not (LO <= r.id[1] <= HI):
            chain.detach_child(r.id)
    chain.id = "A"
    res = {r.id[1]: r for r in chain}
    if res[SITE].get_resname() != "ASN" or res[SITE + 2].get_resname() not in ("SER", "THR"):
        sys.exit(f"numbering check failed: {SITE} is {res[SITE].get_resname()}, +2 is {res[SITE + 2].get_resname()}")
    seq = "".join(index_to_one(three_to_index(r.get_resname())) for r in chain)
    assert len(seq) == HI - LO + 1, len(seq)

    ShrakeRupley().compute(chain, level="R")
    ca0 = res[SITE]["CA"].coord
    rows = []
    for n, r in res.items():
        d = float(((r["CA"].coord - ca0) ** 2).sum() ** 0.5)
        if d <= a.radius and r.sasa > a.sasa_min:
            rows.append((n, r.get_resname(), round(d, 2), round(r.sasa, 1)))

    import os
    os.makedirs(a.out_dir, exist_ok=True)
    io = PDBIO(); io.set_structure(chain); io.save(f"{a.out_dir}/target_Sushi4_574-636.pdb", DomainSelect())
    with open(f"{a.out_dir}/target_Sushi4_574-636.fasta", "w") as f:
        f.write(f">Sushi4_574-636\n{seq}\n")
    with open(f"{a.out_dir}/epitope_N624.tsv", "w") as f:
        f.write("resnum\tresname\tCA_dist_to_N624\tSASA\n")
        f.writelines("\t".join(map(str, r)) + "\n" for r in rows)
    print(f"model={a.model} target_len={len(seq)} epitope_n={len(rows)}")
    print("epitope:", ",".join(str(r[0]) for r in rows))


if __name__ == "__main__":
    main()
