"""CA RMSD (Kabsch) between a predicted cif and a reference pdb, chain A, plus mean B-factor (pLDDT*100 in Boltz cif)."""
import sys
import gemmi
import numpy as np


def cas(path):
    st = gemmi.read_structure(path)
    ch = st[0]["A"]
    return np.array([r["CA"][0].pos.tolist() for r in ch if r.find_atom("CA", "*")]), \
        np.array([r["CA"][0].b_iso for r in ch if r.find_atom("CA", "*")])


def main(pred, ref):
    p, b = cas(pred)
    q, _ = cas(ref)
    assert len(p) == len(q), (len(p), len(q))
    p0, q0 = p - p.mean(0), q - q.mean(0)
    u, _, vt = np.linalg.svd(p0.T @ q0)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1, 1, d]) @ vt
    rmsd = float(np.sqrt(((p0 @ r - q0) ** 2).sum(1).mean()))
    print(f"CA RMSD vs 1UBQ: {rmsd:.2f} A over {len(p)} CA; mean pLDDT (cif B-factor) {b.mean():.1f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
