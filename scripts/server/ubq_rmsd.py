"""CA RMSD (Kabsch, residue-by-residue) between a predicted mmCIF and 1UBQ. Usage: ubq_rmsd.py pred.cif ref.pdb"""
import sys
import gemmi
import numpy as np


def ca(path):
    st = gemmi.read_structure(path)
    st.setup_entities()
    return np.array([r["CA"][0].pos.tolist() for r in st[0][0] if r.find_atom("CA", "*")])


def kabsch_rmsd(p, q):
    p, q = p - p.mean(0), q - q.mean(0)
    u, _, vt = np.linalg.svd(p.T @ q)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1, 1, d]) @ vt
    return float(np.sqrt(((p @ r - q) ** 2).sum(1).mean()))


pred, ref = ca(sys.argv[1]), ca(sys.argv[2])
assert len(pred) == len(ref), (len(pred), len(ref))
print(f"n_CA={len(pred)} CA_RMSD_A={kabsch_rmsd(pred, ref):.3f}")
