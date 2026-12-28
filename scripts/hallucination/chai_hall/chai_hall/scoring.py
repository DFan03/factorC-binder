"""Modular loss & multi-state objective scoring (AFhall standard losses + Stage-2 glyco/delta plugins).
AFhall names: plddt, ptm, pae, dual, rmsd, contact, rg.
ColabDesign/BindCraft/Overath additions: iptm, ipsae, ipsae_min, i_pae, i_con, intra, glyco_delta."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

PAE_MAX = 32.0  # Chai-1 PAE bins span 0-32 A

LOSS_REGISTRY: dict[str, Callable[[dict], float]] = {}
MULTISTATE_LOSS_REGISTRY: dict[str, Callable[..., dict]] = {}


def register_loss(name: str):
    """Decorator registering a scalar per-state loss term (lower = better)."""
    def _wrap(fn: Callable[[dict], float]):
        LOSS_REGISTRY[name] = fn
        LOSS_TERMS[name] = fn
        return fn
    return _wrap


def register_multistate_loss(name: str):
    """Decorator registering a cross-state multi-state objective plugin returning dict(loss=..., J=..., ...)."""
    def _wrap(fn: Callable[..., dict]):
        MULTISTATE_LOSS_REGISTRY[name] = fn
        return fn
    return _wrap


def _intra(t):
    rg = float(np.clip((t["rg_ratio"] - 1.1) / 0.5, 0, 1))
    clash = float(np.clip(t["clash_per_res"] * 5.0, 0, 1))
    return 0.5 * (rg + clash)


LOSS_TERMS = {
    "plddt": lambda t: 1.0 - t["plddt"],  # binder mean pLDDT
    "ptm": lambda t: 1.0 - t["ptm"],  # complex pTM
    "iptm": lambda t: 1.0 - t["iptm"],
    "ipsae": lambda t: 1.0 - t["ipsae"],  # Dunbrack ipSAE (max of both directions)
    "ipsae_min": lambda t: 1.0 - t.get("ipsae_min", t.get("ipsae", 0.0)),  # Overath ipSAE_min
    "ipsae_bt": lambda t: 1.0 - t["ipsae_bt"],
    "ipsae_tb": lambda t: 1.0 - t["ipsae_tb"],
    "pae": lambda t: t["pae"] / PAE_MAX,  # mean PAE of the whole complex
    "i_pae": lambda t: t["ipae"] / PAE_MAX,  # mean inter-chain PAE
    "ipae": lambda t: t["ipae"] / PAE_MAX,
    "i_con": lambda t: t["i_con"],
    "contact": lambda t: 1.0 - min(1.0, float(t.get("contact_count", 0)) / 20.0),
    "rg": lambda t: max(0.0, float(t.get("rg_ratio", 1.0)) - 1.1),
    "rmsd": lambda t: float(t.get("rmsd_core", 0.0)),
    "rmsd_core": lambda t: float(t.get("rmsd_core", 0.0)),
    "dual": lambda t: 0.5 * ((1.0 - t["plddt"]) + (1.0 - t["ptm"])),  # AFhall 'dual': plddt + ptm
    "intra": _intra,  # crude intra-binder proxy (Rg excess + clashes), NOT an energy
    # Stage-2 glyco plugins
    "glyco_ipsae_total": lambda t: 1.0 - float(t.get("glyco_ipSAE_total", 0.0)),
    "glyco_ipsae_glycan": lambda t: 1.0 - float(t.get("glyco_ipSAE_glycan", 0.0)),
    "glycan_hbonds": lambda t: -min(float(t.get("glycan_hbonds_35", 0.0)), 10.0) / 10.0,
    "glycan_clash": lambda t: float(t.get("glycan_clash", 0.0)),
}
LOSS_REGISTRY.update(LOSS_TERMS)


def parse_loss(loss, weights=None):
    """loss: 'plddt,iptm,ipsae' (comma separated); weights: '1,1,2' (default equal). Returns [(name, weight)]."""
    names = [x.strip() for x in loss.split(",") if x.strip()]
    for n in names:
        if n not in LOSS_REGISTRY:
            raise ValueError(f"unknown loss term {n}; choose from {sorted(LOSS_REGISTRY)}")
    w = [float(x) for x in str(weights).split(",")] if weights not in (None, "") else [1.0] * len(names)
    if len(w) != len(names):
        raise ValueError("loss_weights must have one entry per loss term")
    return list(zip(names, w))


def loss_value(terms, spec):
    """Weighted mean of the selected loss terms (weights normalised to sum 1, as in AFhall compute_loss)."""
    tot = sum(w for _, w in spec)
    if tot == 0:
        return 0.0
    return float(sum(w * LOSS_REGISTRY[n](terms) for n, w in spec) / tot)


def aggregate(samples, spec, how="mean"):
    """samples: list of per-sample term dicts. Returns mean/median terms, loss, loss SD, and gate fractions."""
    centre = {"mean": np.mean, "median": np.median}[how]
    keys = [k for k, v in samples[0].items() if isinstance(v, (int, float, bool, np.floating, np.integer))]
    arr = {k: np.array([float(s[k]) for s in samples]) for k in keys}
    losses = np.array([loss_value(s, spec) for s in samples])
    sd = (lambda x: float(x.std(ddof=1)) if len(x) > 1 else 0.0)
    out = {k: float(centre(v)) for k, v in arr.items()}
    out.update({f"sd_{k}": sd(v) for k, v in arr.items() if k in ("plddt", "ptm", "iptm", "ipsae", "ipsae_min", "ipae", "i_con")})
    out["loss"] = float(centre(losses))
    out["loss_sd"] = sd(losses)
    out["gate_frac"] = float(arr["gate_pass"].mean()) if "gate_pass" in arr else 1.0
    out["gate_contact_frac"] = float(arr["gate_contact"].mean()) if "gate_contact" in arr else 1.0
    out["gate_interface_frac"] = float(arr["gate_interface"].mean()) if "gate_interface" in arr else 1.0
    return out


@register_multistate_loss("weighted_sum")
def eval_weighted_sum(state_aggs, states_cfg, cfg, extra=None):
    """General AFhall multi-state objective: weighted combination across 1..N states (positive/negative design)."""
    del extra
    norm = sum(abs(float(st.get("weight", 1.0))) for st in states_cfg) or 1.0
    total_loss = 0.0
    for st in states_cfg:
        sname = st["name"]
        w = float(st.get("weight", 1.0))
        total_loss += w * float(state_aggs[sname]["loss"])
    total_loss /= norm
    return {
        "loss": float(total_loss),
        "J": float(-total_loss),
        "objective_type": "weighted_sum",
    }


@register_multistate_loss("glyco_delta")
def eval_glyco_delta(state_aggs, states_cfg, cfg, extra=None):
    """Stage-2C 2-state (Glyco - Bare) objective maximizing:
    J = w1 * ipSAE_min^glyco + w2 * (ipTM^glyco - ipTM^bare) + w3 * delta_ipSAE_min
        - w4 * RMSD_core - w5 * clash_glyco - w6 * delta_E_tmol.
    """
    del states_cfg
    extra = extra or {}
    g = state_aggs.get("glyco") or next(iter(state_aggs.values()))
    b = state_aggs.get("bare") or {}
    w = cfg.get("glyco_objective_weights") or {}
    w1 = float(w.get("w1_ipsae_glyco", 2.0))
    w2 = float(w.get("w2_delta_iptm", 1.5))
    w3 = float(w.get("w3_delta_ipsae", 1.5))
    w4 = float(w.get("w4_rmsd_core", 0.5))
    w5 = float(w.get("w5_clash_glyco", 1.0))
    w6 = float(w.get("w6_tmol_de", 0.0))

    ipsae_min_glyco = float(g.get("glyco_ipSAE_total", g.get("ipsae_min", 0.0)))
    ipsae_min_bare = float(b.get("ipsae_min", 0.0))
    iptm_glyco = float(g.get("iptm", 0.0))
    iptm_bare = float(b.get("iptm", 0.0))
    delta_iptm = iptm_glyco - iptm_bare
    delta_ipsae_min = ipsae_min_glyco - ipsae_min_bare
    rmsd_core = float(g.get("rmsd_core", 0.0))
    clash_glyco = float(g.get("glycan_clash", 0.0))
    tmol_de_raw = extra.get("tmol_delta_e", 0.0)
    tmol_de = 0.0 if (tmol_de_raw is None or (isinstance(tmol_de_raw, float) and math.isnan(tmol_de_raw))) else float(tmol_de_raw)

    J = (
        w1 * ipsae_min_glyco
        + w2 * delta_iptm
        + w3 * delta_ipsae_min
        - w4 * rmsd_core
        - w5 * clash_glyco
        - w6 * tmol_de
    )
    return {
        "J": float(J),
        "loss": float(-J),
        "objective_type": "glyco_delta",
        "ipsae_min_glyco": ipsae_min_glyco,
        "ipsae_min_bare": ipsae_min_bare,
        "iptm_glyco": iptm_glyco,
        "iptm_bare": iptm_bare,
        "delta_iptm": float(delta_iptm),
        "delta_ipsae_min": float(delta_ipsae_min),
        "rmsd_core": float(rmsd_core),
        "glycan_clash": float(clash_glyco),
        "glycan_hbonds_35": float(g.get("glycan_hbonds_35", 0.0)),
        "glyco_ipSAE_glycan": float(g.get("glyco_ipSAE_glycan", 0.0)),
        "tmol_delta_e": float(tmol_de),
    }


def evaluate_multistate_objective(state_aggs, states_cfg, cfg, extra=None):
    """Evaluate configured multistate objective plugin ('glyco_delta', 'weighted_sum', or custom registered)."""
    obj_name = cfg.get("multistate_objective")
    if not obj_name:
        obj_name = "glyco_delta" if cfg.get("mode") == "multistate_glyco_delta" else "weighted_sum"
    if obj_name not in MULTISTATE_LOSS_REGISTRY:
        raise ValueError(f"Unknown multistate_objective {obj_name!r}; expected one of {sorted(MULTISTATE_LOSS_REGISTRY)}")
    return MULTISTATE_LOSS_REGISTRY[obj_name](state_aggs, states_cfg, cfg, extra=extra)
