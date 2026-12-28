"""Graft each picked binder (designed against the cropped Sushi4 subunit) onto the WHOLE Factor C proenzyme and measure
steric interference by the rest of the enzyme. Geometry only, numpy only (no scipy/biopython/freesasa in env `torch`).

Per pick: Kabsch-superpose the design-time subunit (CA, residues matched by SEQUENCE against the enzyme) onto the same
residues in the whole-enzyme model, apply the transform to the binder, keep the enzyme fixed.
Run (server, env torch):  python graft_whole_enzyme.py --picks picks.tsv --runs RUNS_DIR --enzyme full_bare_model.cif --out OUT [--n 3]
Deterministic (no randomness; Shrake-Rupley uses a fixed Fibonacci sphere)."""
import argparse, csv, logging, shlex, sys
from pathlib import Path
import numpy as np

AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
       "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}
# UniProt P28175 domains (pd/inputs/factorC/manifest.json)
DOMAINS = {"EGF": (102, 137), "Sushi1-3": (140, 323), "LCCL": (325, 421), "CTLD": (436, 568), "Sushi4": (574, 636),
           "Sushi5": (689, 750), "S1": (763, 1019)}
RADII = {"C": 1.7, "N": 1.55, "O": 1.52, "S": 1.8}
FLANK = 10
PROBE, CLASH_HARD, CLASH_SOFT, CONTACT = 1.4, 2.0, 3.0, 4.5
log = logging.getLogger("graft")


class Atoms:
    """Heavy atoms as parallel arrays."""
    def __init__(self, rows):  # rows: (chain, resseq, resname, name, elem, xyz)
        self.chain = np.array([r[0] for r in rows]); self.res = np.array([r[1] for r in rows], dtype=int)
        self.resn = np.array([r[2] for r in rows]); self.name = np.array([r[3] for r in rows])
        self.elem = np.array([r[4] for r in rows]); self.xyz = np.array([r[5] for r in rows], dtype=float).reshape(-1, 3)

    def sel(self, m):
        a = object.__new__(Atoms)
        for k in ("chain", "res", "resn", "name", "elem", "xyz"):
            setattr(a, k, getattr(self, k)[m])
        return a

    def moved(self, R, t):
        a = self.sel(np.ones(len(self.res), bool)); a.xyz = self.xyz @ R.T + t
        return a

    def ca(self, chain):
        m = (self.chain == chain) & (self.name == "CA")
        return self.res[m], self.resn[m], self.xyz[m]


def read_pdb(path):
    rows = []
    for l in Path(path).read_text().splitlines():
        if l.startswith("ATOM") and l[76:78].strip() != "H" and not l[12:16].strip().startswith("H"):
            rows.append((l[21], int(l[22:26]), l[17:20], l[12:16].strip(), (l[76:78].strip() or l[12:16].strip()[0]),
                         (float(l[30:38]), float(l[38:46]), float(l[46:54]))))
    return Atoms(rows)


def read_cif(path):
    cols, rows = [], []
    for l in Path(path).read_text().splitlines():
        if l.startswith("_atom_site."):
            cols.append(l.strip().split(".")[1])
        elif l.startswith("ATOM") and cols:
            t = shlex.split(l); d = dict(zip(cols, t))
            if d["type_symbol"] != "H":
                rows.append((d["label_asym_id"], int(d["label_seq_id"]), d["label_comp_id"], d["label_atom_id"], d["type_symbol"],
                             (float(d["Cartn_x"]), float(d["Cartn_y"]), float(d["Cartn_z"])), float(d["B_iso_or_equiv"])))
    a = Atoms([r[:6] for r in rows]); a.bfac = np.array([r[6] for r in rows]); return a


def kabsch(P, Q):
    """R, t minimising |R P + t - Q| (rows are points); returns R, t, rmsd."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    t = qc - R @ pc
    return R, t, float(np.sqrt(((P @ R.T + t - Q) ** 2).sum(1).mean()))


def match_offset(sub_seq, enz_seq):
    """0-based start of sub_seq inside enz_seq; must be unique, else raise."""
    i = enz_seq.find(sub_seq)
    if i < 0 or enz_seq.find(sub_seq, i + 1) >= 0:
        raise ValueError("subunit sequence not found exactly once in enzyme")
    return i


def sasa(xyz, elem, nbr_xyz, nbr_elem, n_pts=200):
    """Shrake-Rupley SASA per atom of (xyz) in presence of neighbours (nbr_*, may include the atoms' own molecule only once:
    caller passes everything else). Fixed Fibonacci sphere => deterministic."""
    k = np.arange(n_pts) + 0.5; phi = np.arccos(1 - 2 * k / n_pts); th = np.pi * (1 + 5 ** 0.5) * k
    sph = np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]
    r = np.array([RADII.get(e, 1.7) for e in elem]) + PROBE; rn = np.array([RADII.get(e, 1.7) for e in nbr_elem]) + PROBE
    out = np.zeros(len(xyz))
    for i in range(len(xyz)):
        d = np.linalg.norm(nbr_xyz - xyz[i], axis=1)
        m = (d > 1e-6) & (d < r[i] + rn)
        pts = xyz[i] + r[i] * sph
        free = np.ones(n_pts, bool)
        for c, rc in zip(nbr_xyz[m], rn[m]):
            free &= ((pts - c) ** 2).sum(1) > rc ** 2
        out[i] = 4 * np.pi * r[i] ** 2 * free.mean()
    return out


def mindist(A, B):
    """For each row of A the nearest distance to B."""
    return np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)).min(1)


def domain_of(r):
    return next((n for n, (a, b) in DOMAINS.items() if a <= r <= b), "linker")


def classify(n2, n3):
    if n2 == 0 and n3 <= 5:
        return "compatible"
    return "minor_clash" if n2 <= 3 and n3 <= 15 else "blocked"


def graft_one(cx, enz, enz_off, chain_sub="A", chain_bnd="B"):
    """cx: design-time complex (Atoms), enz: whole enzyme (Atoms, chain A, seq index = UniProt-25).
    Returns metrics dict + grafted subunit/binder Atoms + per-atom clash mask. enz_off: UniProt = enz index + enz_off."""
    sres, sresn, sca = cx.ca(chain_sub)
    eres, eresn, eca = enz.ca("A")
    enz_seq = "".join(AA3.get(x, "X") for x in eresn); sub_seq = "".join(AA3[x] for x in sresn)
    i0 = match_offset(sub_seq, enz_seq)
    ecas = eca[i0:i0 + len(sres)]
    R, t, rmsd = kabsch(sca, ecas)
    uni0 = int(eres[i0]) + enz_off
    sub = cx.sel(cx.chain == chain_sub).moved(R, t); bnd = cx.sel(cx.chain == chain_bnd).moved(R, t)
    sub_uni = uni0 + (sub.res - sres[0])                        # UniProt number of each design-subunit atom
    in_win = (enz.res + enz_off >= uni0) & (enz.res + enz_off < uni0 + len(sres))
    rest, esub = enz.sel(~in_win), enz.sel(in_win)
    D_rest = np.sqrt(((bnd.xyz[:, None] - rest.xyz[None]) ** 2).sum(-1))   # binder x rest-of-enzyme
    D_sub = np.sqrt(((bnd.xyz[:, None] - sub.xyz[None]) ** 2).sum(-1))     # binder x design subunit (baseline)
    n = lambda D, c: int((D.min(1, initial=np.inf) < c).sum())
    hit = D_rest.min(1) < CLASH_SOFT
    # sensitivity: ignore the FLANK residues on each side of the crop (chain-adjacent, cut off at design time)
    ru = rest.res + enz_off; far = ~(((ru >= uni0 - FLANK) & (ru < uni0)) | ((ru >= uni0 + len(sres)) & (ru < uni0 + len(sres) + FLANK)))
    D_far = D_rest[:, far]
    bres = np.unique(bnd.res)
    frac = lambda m: float(np.mean([m[bnd.res == r].any() for r in bres]))
    # clashing enzyme residues (any atom < 3.0 A of a binder atom); '*' = also < 2.0 A
    cl = {}
    for j in np.where((D_rest < CLASH_SOFT).any(0))[0]:
        k = int(rest.res[j]) + enz_off; cl[k] = (rest.resn[j], cl.get(k, (0, 0))[1] or bool((D_rest[:, j] < CLASH_HARD).any()))
    clash_res = ";".join(f"{v[0]}{k}{'*' if v[1] else ''}" for k, v in sorted(cl.items()))
    doms = ";".join(sorted({domain_of(k) for k in cl}))
    # buried interface contacts: binder-res/subunit-res pairs (<4.5 A) at design time vs same pairs vs enzyme's own subunit residues
    def pairs(S, S_uni):
        D = np.sqrt(((bnd.xyz[:, None] - S.xyz[None]) ** 2).sum(-1)); b, s = np.where(D < CONTACT)
        return {(int(bnd.res[x]), int(S_uni[y])) for x, y in zip(b, s)}
    p_design = pairs(sub, sub_uni); p_enz = pairs(esub, esub.res + enz_off)
    # SASA of the binder alone / with design subunit / with whole enzyme
    s_free = sasa(bnd.xyz, bnd.elem, bnd.xyz, bnd.elem).sum()
    s_sub = sasa(bnd.xyz, bnd.elem, np.r_[sub.xyz, bnd.xyz], np.r_[sub.elem, bnd.elem]).sum()
    near = enz.sel((np.sqrt(((enz.xyz[:, None] - bnd.xyz[None]) ** 2).sum(-1)) < 12).any(1))
    s_whole = sasa(bnd.xyz, bnd.elem, np.r_[near.xyz, bnd.xyz], np.r_[near.elem, bnd.elem]).sum()
    m = dict(superposition_rmsd=round(rmsd, 2), n_sub_res=len(sres), enzyme_start_uniprot=uni0,
             rest_lt2=n(D_rest, 2.0), rest_lt3=n(D_rest, 3.0), sub_lt2=n(D_sub, 2.0), sub_lt3=n(D_sub, 3.0),
             enzsub_lt2=int((np.sqrt(((bnd.xyz[:, None] - esub.xyz[None]) ** 2).sum(-1)).min(1) < 2.0).sum()),
             frac_res_clash_lt3=round(frac(hit), 3), frac_res_clash_lt2=round(frac(D_rest.min(1) < CLASH_HARD), 3),
             contacts_design=len(p_design), contacts_retained=len(p_design & p_enz),
             sasa_binder_free=round(s_free, 1), sasa_with_sub=round(s_sub, 1), sasa_with_whole=round(s_whole, 1),
             extra_burial_frac=round((s_sub - s_whole) / s_free, 3), **{"class": classify(n(D_rest, 2.0), n(D_rest, 3.0))},
             rest_lt2_noflank=n(D_far, 2.0), rest_lt3_noflank=n(D_far, 3.0),
             class_noflank=classify(n(D_far, 2.0), n(D_far, 3.0)), clash_res=clash_res, clash_domains=doms)
    return m, sub, bnd, hit


def write_pdb(path, sub, bnd, hit):
    """Graft PDB for PSE: chain S = design subunit, chain B = binder; B-factor 1 on binder atoms within 3 A of rest-of-enzyme."""
    L, i = [], 1
    for a, flag in ((sub, None), (bnd, hit)):
        for k in range(len(a.res)):
            b = float(flag[k]) if flag is not None else 0.0
            ch = "S" if flag is None else "B"
            L.append(f"ATOM  {i % 100000:5d} {a.name[k]:<4s} {a.resn[k]:>3s} {ch}{a.res[k]:4d}    {a.xyz[k][0]:8.3f}{a.xyz[k][1]:8.3f}"
                     f"{a.xyz[k][2]:8.3f}  1.00{b:6.2f}          {a.elem[k]:>2s}")
            i += 1
    Path(path).write_text("\n".join(L) + "\nEND\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--picks", required=True); ap.add_argument("--runs", required=True, help="N624_big run dir")
    ap.add_argument("--enzyme", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0, help="only first n picks (dry run)"); ap.add_argument("--enz-offset", type=int, default=25)
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler()] + ([logging.FileHandler(a.log)] if a.log else []))
    out = Path(a.out); (out / "pdb").mkdir(parents=True, exist_ok=True)
    enz = read_cif(a.enzyme); enz = enz.sel(enz.chain == "A")
    picks = list(csv.DictReader(open(a.picks), delimiter="\t"))
    picks = picks[:a.n] if a.n else picks
    rows = []
    for k, p in enumerate(picks, 1):
        f = Path(a.runs) / "down" / p["batch"] / "relaxed" / f"{p['design_id']}.pdb"
        m, sub, bnd, hit = graft_one(read_pdb(f), enz, a.enz_offset)
        write_pdb(out / "pdb" / f"{p['name']}.pdb", sub, bnd, hit)
        rows.append({"name": p["name"], "design_id": p["design_id"], **m})
        log.info("%d/%d %s rmsd=%.2f rest<2=%d rest<3=%d sub<2=%d class=%s", k, len(picks), p["name"], m["superposition_rmsd"],
                 m["rest_lt2"], m["rest_lt3"], m["sub_lt2"], m["class"])
    with open(out / "graft_table.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t"); w.writeheader()
        w.writerows(rows)
    log.info("wrote %d rows", len(rows))


if __name__ == "__main__":
    sys.exit(main())
