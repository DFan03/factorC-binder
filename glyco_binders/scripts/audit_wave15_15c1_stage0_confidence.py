"""Independent corroboration of the 15c1 designed-foot misplacement, using no superposition at all.

The Kabsch result (`rmsd_designed_on_frozen_A` 13-32 A) says the designed foot is not where RFD4 put
it. If that is real, AF3's own confidence must agree in two ways that never touch a coordinate fit:

  1. CA pLDDT over the designed residues should be far below the frozen MSA scaffold.
  2. PAE between the designed tokens and the frozen tokens (mean of the off-diagonal block) should be
     large, i.e. AF3 cannot place the foot RELATIVE to the scaffold. PAE within the frozen block is the
     built-in reference: if frozen-frozen PAE is small and designed-frozen PAE is large, the model is
     confident about the scaffold and not about where the foot sits on it.

Both quantities come straight from AF3 outputs, so they are independent of my parser and my Kabsch.
"""
from __future__ import annotations
import json, statistics as st, sys, collections
from pathlib import Path
import numpy as np


def ca_bfactors(path: Path) -> list[float]:
    """Per-residue CA pLDDT from the mmCIF B-factor column, in file order."""
    out, hdr = [], []
    with path.open() as fh:
        for ln in fh:
            if ln.startswith("loop_"):
                hdr = []
                continue
            if ln.startswith("_atom_site."):
                hdr.append(ln.strip().split(".", 1)[1])
                continue
            if hdr and ln.startswith("ATOM"):
                d = dict(zip(hdr, ln.split()))
                if d.get("label_atom_id") == "CA":
                    out.append(float(d["B_iso_or_equiv"]))
    return out


man = json.loads(Path(sys.argv[1]).read_text())
cands = [e for e in man["candidates"] if str(e.get("rfd4_recipe", "")).startswith("15c1")]
agg: dict[str, dict] = {}
skipped = collections.Counter()

for e in cands:
    apo = Path(str(e["stage0_apo_cif"]))
    conf = apo.with_name(apo.name.replace("_model.cif", "_confidences.json"))
    if not apo.exists() or not conf.exists():
        skipped["missing_file"] += 1
        continue
    pl = ca_bfactors(apo)
    npre, nsuf, nfoot = int(e["frozen_n_prefix"]), int(e["frozen_c_suffix"]), int(e["foot_len_aa"])
    n = len(pl)
    if n != npre + nfoot + nsuf:
        skipped["len_mismatch"] += 1
        continue
    des = list(range(npre, npre + nfoot))
    fro = list(range(0, npre)) + list(range(n - nsuf, n)) if nsuf else list(range(0, npre))

    d = json.loads(conf.read_text())
    pae = np.asarray(d["pae"], dtype=float)
    if pae.shape != (n, n):
        skipped[f"pae_shape_{pae.shape}"] += 1
        continue

    a = agg.setdefault(str(e["rfd4_recipe"]), {
        "n": 0, "pl_des": [], "pl_fro": [], "pae_df": [], "pae_ff": [], "pae_dd": []})
    a["n"] += 1
    a["pl_des"].append(st.mean(pl[i] for i in des))
    a["pl_fro"].append(st.mean(pl[i] for i in fro))
    a["pae_df"].append(float(pae[np.ix_(des, fro)].mean()))
    a["pae_ff"].append(float(pae[np.ix_(fro, fro)].mean()))
    a["pae_dd"].append(float(pae[np.ix_(des, des)].mean()))


def q(x):
    x = sorted(x)
    return f"min {x[0]:6.2f}  med {x[len(x)//2]:6.2f}  max {x[-1]:6.2f}"


print("=== 15c1: AF3's own confidence over the DESIGNED foot vs the FROZEN scaffold ===")
print("    (no superposition used anywhere below)")
for rec, a in sorted(agg.items()):
    print(f"\n{rec}  (n={a['n']})")
    print(f"  CA pLDDT  frozen scaffold : {q(a['pl_fro'])}")
    print(f"  CA pLDDT  designed foot   : {q(a['pl_des'])}")
    drop = [f - dd for f, dd in zip(a["pl_fro"], a["pl_des"])]
    print(f"    paired drop (frozen-designed): med {sorted(drop)[len(drop)//2]:+.1f}  "
          f"designed lower in {sum(1 for x in drop if x > 0)}/{len(drop)}")
    print(f"  PAE  frozen<->frozen      : {q(a['pae_ff'])}")
    print(f"  PAE  designed<->designed  : {q(a['pae_dd'])}")
    print(f"  PAE  designed<->frozen    : {q(a['pae_df'])}   <-- can AF3 place the foot on the scaffold?")
    r = [df / ff for df, ff in zip(a["pae_df"], a["pae_ff"])]
    print(f"    ratio designed-frozen / frozen-frozen: med {sorted(r)[len(r)//2]:.1f}x  "
          f"ratio>2 in {sum(1 for x in r if x > 2)}/{len(r)}")
if skipped:
    print("\nskipped:", dict(skipped))
