"""Built-in `solubility` loss for af3_hall: cheap, pure-numpy solubility terms that REWARD being more soluble than natural proteins.

The natural distribution (613 public PDB monomers, 50-150 aa) is only a RULER, not the target. Drivers keep pushing past the typical natural value
up to a stretch target (default = the natural 10th/90th percentile, i.e. better than 90% of natural proteins); guards stop degenerate solutions.
Per mutable chain (SASA on the chain ALONE by default = the expressed monomer; interface residues therefore count as surface):
  DRIVERS  hyd  exposed hydrophobic SASA fraction (V/I/L/M/F/W/Y): lower is better, target = natural p10
           chg  exposed charged SASA fraction (D/E/K/R): higher is better, target = natural p90
           pi   pI window deficit max(0, 1.5 - |pI - 7.4|): target 0 (pI at least 1.5 away from the cytoplasmic pH)
  GUARDS   comp max single-residue fraction (hinge at natural p90), lc low complexity (entropy below natural p10 / long homopolymer runs),
           zd   net-charge density |Z|/N (hinge at natural p99): no buying solubility with absurd charge
Each term: t = clip(distance beyond its target / sigma, 0, 4); loss = sum_k w_k t_k^2 / sum_driver_w / 16 (guards add on top): about 0 for a design that beats
natural on all drivers, ~0.05 for a median natural protein, ~0.6 for a poor one, up to ~2 when guards fire too. It is NOT a validated predictor of E. coli soluble expression
(no source validates any metric at 37 C on designed 50-150 aa proteins): it moves designs toward known good solubility features.
Cost: ~0.1-0.15 s per 150-residue chain (numpy Shrake-Rupley).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

HYDROPHOBIC = frozenset("VILMFWY")
# Tien et al. 2013 theoretical maximum ASA (A^2), used for relative SASA
MAX_ASA = {"A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0, "Q": 225.0, "E": 223.0, "G": 104.0, "H": 224.0, "I": 197.0,
           "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0, "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0}
VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "SE": 1.90}
PROBE = 1.4
# pKa values (EMBOSS-like) for the net-charge / pI calculation
PKA_POS = {"K": 10.5, "R": 12.5, "H": 6.0}
PKA_NEG = {"D": 3.65, "E": 4.25, "C": 8.3, "Y": 10.07}
PKA_NTERM, PKA_CTERM = 8.6, 3.6
PH_CYTO = 7.4

CAP = 4.0
CHARGED = frozenset("DEKR")
_REF_CACHE: dict[tuple, dict[str, dict[str, float]]] = {}


def thresholds_from_percentiles(pc: Mapping[str, Mapping[str, float]], target_pct: int = 10) -> dict[str, dict[str, float]]:
    """Targets/limits from the natural percentiles (ruler). target_pct in {5, 10, 25}: stretch target = natural p<target_pct> (p<100-target_pct> for 'higher is better')."""
    if target_pct not in (5, 10, 25):
        raise ValueError("solubility_target_pct must be 5, 10 or 25")
    lo, hi = f"p{target_pct}", f"p{100 - target_pct}"
    spread = lambda k: max((pc[k]["p90"] - pc[k]["p10"]) / 2.563, 1e-3)  # ~ one natural sigma
    return {
        "hyd": {"target": pc["hyd"][lo], "sigma": spread("hyd")},
        "chg": {"target": pc["chg"][hi], "sigma": spread("chg")},
        "pi": {"target": 0.0, "sigma": max(pc["pi_deficit"]["p90"] / 2.0, 0.3)},
        "comp": {"target": pc["max_frac"]["p90"], "sigma": max(pc["max_frac"]["p99"] - pc["max_frac"]["p90"], 0.02)},
        "lc_entropy": {"target": pc["entropy"]["p10"], "sigma": max(pc["entropy"]["p10"] - pc["entropy"]["p1"], 0.05)},
        "lc_run": {"target": max(pc["max_run"]["p95"], 3.0), "sigma": max(pc["max_run"]["p99"] - pc["max_run"]["p95"], 1.0)},
        "zd": {"target": pc["zdens"]["p99"], "sigma": max(pc["zdens"]["p99"] - pc["zdens"]["p90"], 0.01)},
    }


def load_reference(path: str | Path | None = None, target_pct: int = 10) -> dict[str, dict[str, float]]:
    """Targets/limits derived from solubility_reference.json (next to this file, or `path`)."""
    p = Path(path) if path else Path(__file__).with_name("solubility_reference.json")
    key = (str(p), int(target_pct))
    if key not in _REF_CACHE:
        if not p.exists():
            raise FileNotFoundError(f"{p} missing: run scripts/hallucination/build_solubility_reference.py")
        _REF_CACHE[key] = thresholds_from_percentiles(json.loads(p.read_text(encoding="utf-8"))["percentiles"], int(target_pct))
    return _REF_CACHE[key]


# ------------------------------------------------------------------ SASA
def _sphere_points(n: int = 96) -> np.ndarray:
    i = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = math.pi * (1.0 + 5.0 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)


_POINTS = _sphere_points()


def atom_sasa(xyz: np.ndarray, radii: np.ndarray, probe: float = PROBE, points: np.ndarray | None = None) -> np.ndarray:
    """Shrake-Rupley solvent-accessible surface area per atom (A^2). Pure numpy, O(N * neighbours * points)."""
    pts = _POINTS if points is None else points
    xyz = np.asarray(xyz, dtype=np.float64).reshape((-1, 3))
    n = len(xyz)
    out = np.zeros(n)
    if n == 0:
        return out
    r = np.asarray(radii, dtype=np.float64) + probe
    d2 = ((xyz[:, None, :] - xyz[None, :, :]) ** 2).sum(-1)
    for i in range(n):
        nb = np.where((d2[i] < (r[i] + r) ** 2) & (np.arange(n) != i))[0]
        surf = xyz[i] + r[i] * pts
        if len(nb):
            dist2 = ((surf[:, None, :] - xyz[nb][None, :, :]) ** 2).sum(-1)
            free = (dist2 >= (r[nb] ** 2)[None, :]).all(axis=1)
        else:
            free = np.ones(len(pts), dtype=bool)
        out[i] = 4.0 * math.pi * r[i] ** 2 * free.mean()
    return out


# ------------------------------------------------------------------ sequence features
def net_charge(seq: str, ph: float = PH_CYTO) -> float:
    q = 1.0 / (1.0 + 10 ** (ph - PKA_NTERM)) - 1.0 / (1.0 + 10 ** (PKA_CTERM - ph))
    for aa in seq:
        if aa in PKA_POS:
            q += 1.0 / (1.0 + 10 ** (ph - PKA_POS[aa]))
        elif aa in PKA_NEG:
            q -= 1.0 / (1.0 + 10 ** (PKA_NEG[aa] - ph))
    return q


def isoelectric_point(seq: str) -> float:
    lo, hi = 0.0, 14.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if net_charge(seq, mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def composition_features(seq: str) -> dict[str, float]:
    n = max(len(seq), 1)
    counts = {a: seq.count(a) for a in set(seq)}
    fr = np.array([c / n for c in counts.values()])
    ent = float(-(fr * np.log2(fr)).sum()) if len(fr) else 0.0
    run = best = 1 if seq else 0
    for a, b in zip(seq, seq[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    return {"max_frac": float(fr.max()) if len(fr) else 0.0, "entropy": ent, "max_run": float(best)}


# ------------------------------------------------------------------ chain features
def chain_features(
    resnames: Sequence[str],
    atom_res: np.ndarray,
    elements: Sequence[str],
    xyz: np.ndarray,
    aa3_to_1: Mapping[str, str],
    *,
    context_xyz: np.ndarray | None = None,
    context_elements: Sequence[str] | None = None,
) -> dict[str, float]:
    """Raw (un-hinged) solubility features of one protein chain. `context_*` = extra atoms that bury this chain (complex SASA mode)."""
    seq = "".join(aa3_to_1.get(rn, "X") for rn in resnames)
    xyz = np.asarray(xyz, dtype=np.float64).reshape((-1, 3))
    atom_res = np.asarray(atom_res, dtype=np.int64)
    rad = np.array([VDW.get(str(e).upper(), 1.7) for e in elements])
    if context_xyz is not None and len(context_xyz):
        allxyz = np.vstack([xyz, np.asarray(context_xyz, dtype=np.float64).reshape((-1, 3))])
        allrad = np.concatenate([rad, np.array([VDW.get(str(e).upper(), 1.7) for e in (context_elements or [])])])
        sasa = atom_sasa(allxyz, allrad)[: len(xyz)]
    else:
        sasa = atom_sasa(xyz, rad)
    total = float(sasa.sum())
    res_sasa = np.array([sasa[atom_res == i].sum() for i in range(len(seq))])
    hyd_sasa = float(sum(res_sasa[i] for i in range(len(seq)) if seq[i] in HYDROPHOBIC))
    chg_sasa = float(sum(res_sasa[i] for i in range(len(seq)) if seq[i] in CHARGED))
    rel = np.array([res_sasa[i] / MAX_ASA.get(seq[i], 200.0) for i in range(len(seq))])
    surf = rel >= 0.25
    pi = isoelectric_point(seq)
    q = net_charge(seq)
    comp = composition_features(seq)
    return {
        "hyd": hyd_sasa / total if total > 1e-6 else 0.0,
        "chg": chg_sasa / total if total > 1e-6 else 0.0,
        "hyd_resfrac": float(np.mean([seq[i] in HYDROPHOBIC for i in range(len(seq)) if surf[i]])) if surf.any() else 0.0,
        "n_surface": int(surf.sum()),
        "pi": pi,
        "net_charge": q,
        "zdens": abs(q) / max(len(seq), 1),
        "pi_deficit": max(0.0, 1.5 - abs(pi - PH_CYTO)),
        "max_frac": comp["max_frac"],
        "entropy": comp["entropy"],
        "max_run": comp["max_run"],
        "length": len(seq),
    }


def _hinge(x: float, tau: float, sigma: float, *, below: bool = False) -> float:
    """Distance beyond `tau` in sigma units, clipped to [0, CAP]; below=True: penalise x BELOW tau."""
    z = (tau - x) / sigma if below else (x - tau) / sigma
    return float(min(max(z, 0.0), CAP))


TERMS = ("hyd", "chg", "pi", "comp", "lc", "zd")
DRIVERS = ("hyd", "chg", "pi")


def solubility_terms(feat: Mapping[str, float], ref: Mapping[str, Mapping[str, float]] | None = None) -> dict[str, float]:
    ref = ref or load_reference()
    return {
        "hyd": _hinge(feat["hyd"], ref["hyd"]["target"], ref["hyd"]["sigma"]),                          # driver: lower exposed hydrophobic is better
        "chg": _hinge(feat["chg"], ref["chg"]["target"], ref["chg"]["sigma"], below=True),              # driver: more exposed charge is better
        "pi": _hinge(feat["pi_deficit"], ref["pi"]["target"], ref["pi"]["sigma"]),                      # driver: pI away from 7.4
        "comp": _hinge(feat["max_frac"], ref["comp"]["target"], ref["comp"]["sigma"]),                  # guard
        "lc": max(_hinge(feat["entropy"], ref["lc_entropy"]["target"], ref["lc_entropy"]["sigma"], below=True),
                  _hinge(feat["max_run"], ref["lc_run"]["target"], ref["lc_run"]["sigma"])),            # guard
        "zd": _hinge(feat["zdens"], ref["zd"]["target"], ref["zd"]["sigma"]),                           # guard: absurd charge density
    }


def solubility_loss_from_terms(terms: Mapping[str, float], weights: Mapping[str, float] | None = None) -> float:
    w = {k: 1.0 for k in TERMS}
    if weights:
        w.update({k: float(v) for k, v in weights.items() if k in w})
    drivers = sum(w[k] for k in DRIVERS) or 1.0  # guards add ON TOP (not diluted into the average): 0 when quiet, large when degenerate
    return float(sum(w[k] * terms[k] ** 2 for k in TERMS) / drivers / (CAP * CAP))


def solubility_metrics(
    chains: Sequence[tuple[str, Any]],
    aa3_to_1: Mapping[str, str],
    cfg: Mapping[str, Any],
    all_chains: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """State-level metrics for the mutable chains: flat `sol_*` keys (loss, per-term values, raw features, per-chain loss)."""
    ref = load_reference(cfg.get("solubility_reference"), int(cfg.get("solubility_target_pct", 10)))
    weights = {k: cfg.get(f"solubility_w_{k}", 1.0) for k in TERMS}
    mode = str(cfg.get("solubility_sasa_context", "monomer")).lower()
    agg = str(cfg.get("solubility_chain_agg", "mean")).lower()
    losses, per_chain = [], {}
    sums = {k: [] for k in TERMS}
    raw = {k: [] for k in ("hyd", "chg", "hyd_resfrac", "pi", "net_charge", "zdens", "max_frac", "entropy", "max_run")}
    for cid, ch in chains:
        ctx_xyz = ctx_el = None
        if mode == "complex" and all_chains:
            others = [o for oc, o in all_chains.items() if oc != cid and all(rn in aa3_to_1 for rn in o.resnames)]
            if others:  # other PROTEIN chains bury this one (glycans/ligands ignored)
                ctx_xyz = np.vstack([np.asarray(o.xyz).reshape((-1, 3)) for o in others])
                ctx_el = [e for o in others for e in o.elements]
        feat = chain_features(ch.resnames, ch.atom_res, ch.elements, ch.xyz, aa3_to_1, context_xyz=ctx_xyz, context_elements=ctx_el)
        terms = solubility_terms(feat, ref)
        loss = solubility_loss_from_terms(terms, weights)
        losses.append(loss)
        per_chain[cid] = loss
        for k in sums:
            sums[k].append(terms[k])
        for k in raw:
            raw[k].append(feat[k])
    if not losses:
        return {"sol_loss": 0.0}
    f = max if agg == "max" else (lambda v: float(np.mean(v)))
    out = {"sol_loss": float(f(losses))}
    out.update({f"sol_t_{k}": float(f(v)) for k, v in sums.items()})
    out.update({f"sol_{k}": float(f(v)) for k, v in raw.items()})
    out.update({f"sol_loss_{cid}": float(v) for cid, v in per_chain.items()})
    return out


def residue_rel_sasa(
    chain: Any,
    aa3_to_1: Mapping[str, str],
    *,
    context_chains: Sequence[Any] = (),
) -> tuple[str, np.ndarray]:
    """(one-letter sequence, relative SASA per residue) of `chain`; SASA on the chain alone unless `context_chains` bury it."""
    xyz = np.asarray(chain.xyz, dtype=np.float64).reshape((-1, 3))
    rad = np.array([VDW.get(str(e).upper(), 1.7) for e in chain.elements])
    if context_chains:
        cx = np.vstack([np.asarray(c.xyz, dtype=np.float64).reshape((-1, 3)) for c in context_chains])
        cr = np.array([VDW.get(str(e).upper(), 1.7) for c in context_chains for e in c.elements])
        sasa = atom_sasa(np.vstack([xyz, cx]), np.concatenate([rad, cr]))[: len(xyz)]
    else:
        sasa = atom_sasa(xyz, rad)
    atom_res = np.asarray(chain.atom_res, dtype=np.int64)
    seq = "".join(aa3_to_1.get(rn, "X") for rn in chain.resnames)
    rel = np.array([sasa[atom_res == i].sum() / MAX_ASA.get(seq[i], 200.0) for i in range(len(seq))])
    return seq, rel


def surface_indices(
    chain: Any,
    aa3_to_1: Mapping[str, str],
    cutoff: float = 0.25,
    *,
    context_chains: Sequence[Any] = (),
) -> list[int]:
    """0-based residue indices of `chain` with relative SASA >= `cutoff` (default 0.25 = the usual 'exposed' definition).

    SASA is computed on the chain alone (expressed monomer) unless `context_chains` (other protein chains that bury it) are given.
    Relative SASA = residue SASA / Tien-2013 theoretical maximum of that residue type.
    """
    _, rel = residue_rel_sasa(chain, aa3_to_1, context_chains=context_chains)
    return [int(i) for i in np.where(rel >= cutoff)[0]]
