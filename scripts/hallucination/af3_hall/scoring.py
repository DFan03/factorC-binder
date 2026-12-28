"""Composable @register_loss registry (AFhall standard losses + Stage-2 glyco/delta plugins) & Dunbrack/Overath ipSAE_min."""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .config import AA3_TO_1
from .proposals import cp_count, sequon_count
from .structure import (
    PYRANOSE_RING_ATOMS,
    ComplexCoords,
    CTLDClashRef,
    FullBareStericMap,
    compute_apo_vs_holo_ca_rmsd,
    compute_apo_vs_holo_pocket_sc_rmsd,
    compute_contact_score,
    compute_core_ca_rmsd,
    compute_ctld_clashes,
    compute_full_bare_steric_clashes,
    compute_glycan_burial_and_unsat_oh,
    compute_glycan_rg,
    compute_glyco_stereo_ok,
    compute_plddt,
    compute_rg_ratio,
    compute_ss_rigidity_metrics,
    count_arm2_ctld_contacts,
    count_ch_pi_contacts,
    count_glycan_contacts,
    count_glycan_hbonds,
    count_nonstem_sugars_hit,
    count_sushi4_contacts,
    evaluate_glyco_stereo,
    extract_token_coords,
)

_GLYCOFORM_SUGAR_COUNTS: dict[str, int] = {
    "A1G0F": 7,
    "A3G0": 9,
    "A3G0F": 9,
    "A3G3F": 12,
    "A4G2F": 11,
}

PAE_MAX = 31.75  # AF3 PAE scale (0..31.75 Å)

LossFn = Callable[[dict[str, Any]], float]
MultistateLossFn = Callable[[dict[str, dict[str, Any]], Mapping[str, Any]], tuple[float, dict[str, Any]]]

LOSS_REGISTRY: dict[str, LossFn] = {}
MULTISTATE_LOSS_REGISTRY: dict[str, MultistateLossFn] = {}


def register_loss(name: str) -> Callable[[LossFn], LossFn]:
    """Decorator registering a per-state loss function (lower = better) by name."""

    def _decorator(fn: LossFn) -> LossFn:
        LOSS_REGISTRY[name] = fn
        return fn

    return _decorator


def register_multistate_loss(name: str) -> Callable[[MultistateLossFn], MultistateLossFn]:
    """Decorator registering a cross-state loss plugin returning (loss, extras_dict)."""

    def _decorator(fn: MultistateLossFn) -> MultistateLossFn:
        MULTISTATE_LOSS_REGISTRY[name] = fn
        return fn

    return _decorator


# ---------------- Exact Dunbrack/Overath ipSAE_min (PAE<10, dist<10, d0>=1.0) ----------------
def d0_protein(n_valid: int) -> float:
    """Dunbrack/Overath d0 formula floored at 1.0 Å: max(1.0, 1.24*(max(n,27)-15)^(1/3) - 1.8)."""
    eff = max(int(n_valid), 27)
    return max(1.0, 1.24 * (eff - 15.0) ** (1.0 / 3.0) - 1.8)


def compute_ipsae_directed(
    pae_block: np.ndarray,
    dist_block: np.ndarray | None = None,
    pae_cutoff: float = 10.0,
    dist_cutoff: float = 10.0,
    d0_override: float | None = None,
) -> float:
    """Directed ipSAE = max_i mean_{j in valid_i} 1 / (1 + (pae[i,j] / d0)^2).

    Uses Dunbrack/Overath `d0_protein(n_valid)` when `d0_override is None`, or fixed ligand/glycan scale `d0_override`.
    """
    if pae_block.size == 0 or pae_block.shape[0] == 0 or pae_block.shape[1] == 0:
        return 0.0

    valid_mask = pae_block < float(pae_cutoff)
    if dist_block is not None:
        if dist_block.shape != pae_block.shape:
            raise ValueError(
                f"dist_block shape {dist_block.shape} != pae_block shape {pae_block.shape}"
            )
        valid_mask = valid_mask & (dist_block < float(dist_cutoff))

    fixed_d0 = float(d0_override) if (d0_override is not None and float(d0_override) > 0.0) else None
    best = 0.0
    for i in range(pae_block.shape[0]):
        row_valid = valid_mask[i]
        n_valid = int(row_valid.sum())
        if n_valid == 0:
            continue
        d0 = fixed_d0 if fixed_d0 is not None else d0_protein(n_valid)
        vals = pae_block[i, row_valid]
        score = float(np.mean(1.0 / (1.0 + (vals / d0) ** 2)))
        if score > best:
            best = score
    return float(best)


def compute_ipsae_min(
    pae: np.ndarray,
    token_chain_ids: Sequence[str],
    token_coords: np.ndarray | None = None,
    pae_cutoff: float = 10.0,
    dist_cutoff: float = 10.0,
    target_chain: str = "A",
    binder_chain: str = "B",
    target_chains: Sequence[str] | None = None,
    glycan_chains: Sequence[str] | None = None,
    d0_glycan: float | None = 4.0,
) -> dict[str, float]:
    """Compute Dunbrack/Overath ipSAE_min (protein-receptor uses `d0_protein`, glycan block uses `d0_glycan`)."""
    pae_arr = np.asarray(pae, dtype=np.float64)
    n_tok = pae_arr.shape[0]
    if pae_arr.ndim != 2 or pae_arr.shape[0] != pae_arr.shape[1]:
        raise ValueError(f"PAE must be square 2D matrix, got {pae_arr.shape}")
    if len(token_chain_ids) != n_tok:
        raise ValueError(
            f"token_chain_ids length {len(token_chain_ids)} != PAE size {n_tok}"
        )

    dist_mat: np.ndarray | None = None
    if token_coords is not None:
        coords = np.asarray(token_coords, dtype=np.float64)
        if coords.shape != (n_tok, 3):
            raise ValueError(f"token_coords shape {coords.shape} != ({n_tok}, 3)")
        dist_mat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)

    b_idx = [i for i, c in enumerate(token_chain_ids) if c == binder_chain]
    t_set = set(target_chains) if target_chains is not None else {target_chain}
    t_idx = [i for i, c in enumerate(token_chain_ids) if c in t_set and c != binder_chain]
    if glycan_chains is not None:
        g_set = set(glycan_chains)
        g_idx = [i for i, c in enumerate(token_chain_ids) if c in g_set and c != binder_chain]
    else:
        g_idx = [
            i
            for i, c in enumerate(token_chain_ids)
            if c not in t_set and c != binder_chain
        ]
    rec_idx = t_idx + g_idx

    if not b_idx or not rec_idx:
        return {
            "ipsae_min": 0.0,
            "ipsae_max": 0.0,
            "ipsae_b2r": 0.0,
            "ipsae_r2b": 0.0,
            "ipsae_glycan_min": 0.0,
        }

    d_b2r = dist_mat[np.ix_(b_idx, rec_idx)] if dist_mat is not None else None
    d_r2b = dist_mat[np.ix_(rec_idx, b_idx)] if dist_mat is not None else None
    b2r = compute_ipsae_directed(
        pae_arr[np.ix_(b_idx, rec_idx)], d_b2r, pae_cutoff=pae_cutoff, dist_cutoff=dist_cutoff, d0_override=None
    )
    r2b = compute_ipsae_directed(
        pae_arr[np.ix_(rec_idx, b_idx)], d_r2b, pae_cutoff=pae_cutoff, dist_cutoff=dist_cutoff, d0_override=None
    )

    if g_idx:
        d_b2g = dist_mat[np.ix_(b_idx, g_idx)] if dist_mat is not None else None
        d_g2b = dist_mat[np.ix_(g_idx, b_idx)] if dist_mat is not None else None
        b2g = compute_ipsae_directed(
            pae_arr[np.ix_(b_idx, g_idx)],
            d_b2g,
            pae_cutoff=pae_cutoff,
            dist_cutoff=dist_cutoff,
            d0_override=d0_glycan,
        )
        g2b = compute_ipsae_directed(
            pae_arr[np.ix_(g_idx, b_idx)],
            d_g2b,
            pae_cutoff=pae_cutoff,
            dist_cutoff=dist_cutoff,
            d0_override=d0_glycan,
        )
        gly_min = min(b2g, g2b)
    else:
        gly_min = 0.0

    return {
        "ipsae_min": float(min(b2r, r2b)),
        "ipsae_max": float(max(b2r, r2b)),
        "ipsae_b2r": float(b2r),
        "ipsae_r2b": float(r2b),
        "ipsae_glycan_min": float(gly_min),
    }


def extract_binder_iptm(summary: Mapping[str, Any], chain_idx: int = 1) -> float:
    """Extract chain ipTM from AF3 summary_confidences (`chain_iptm[chain_idx]`, fallback `iptm`)."""
    chain_iptm = summary.get("chain_iptm")
    if (
        isinstance(chain_iptm, Sequence)
        and len(chain_iptm) > chain_idx
        and chain_iptm[chain_idx] is not None
    ):
        return float(chain_iptm[chain_idx])
    return float(summary.get("iptm") or 0.0)


def _mean_inter_chain_pae(pae: np.ndarray, token_chain_ids: Sequence[str]) -> float:
    if pae.size == 0 or len(token_chain_ids) != pae.shape[0]:
        return float(np.mean(pae)) if pae.size else PAE_MAX
    chains = np.asarray(token_chain_ids)
    inter = chains[:, None] != chains[None, :]
    if not inter.any():
        return float(np.mean(pae))
    return float(np.mean(pae[inter]))


# ---------------- Registered AFhall Standard Losses ----------------
@register_loss("plddt")
def _loss_plddt(ctx: dict[str, Any]) -> float:
    return float(1.0 - ctx["plddt"])


@register_loss("ptm")
def _loss_ptm(ctx: dict[str, Any]) -> float:
    return float(1.0 - ctx["ptm"])


@register_loss("iptm")
def _loss_iptm(ctx: dict[str, Any]) -> float:
    return float(1.0 - ctx["iptm"])


@register_loss("pae")
def _loss_pae(ctx: dict[str, Any]) -> float:
    return float(ctx["pae_mean"] / PAE_MAX)


@register_loss("ipae")
def _loss_ipae(ctx: dict[str, Any]) -> float:
    return float(ctx["ipae_mean"] / PAE_MAX)


@register_loss("solubility")
def _loss_solubility(ctx: dict[str, Any]) -> float:
    """Natural-range hinge penalty on exposed hydrophobic SASA, pI window, composition cap and low complexity (see solubility.py)."""
    if "sol_loss" not in ctx:
        raise KeyError("solubility loss requested but sol_* metrics were not computed (put 'solubility' in cfg['losses'] or set solubility_log=true)")
    return float(ctx["sol_loss"])


@register_loss("dual")
def _loss_dual(ctx: dict[str, Any]) -> float:
    return float(0.5 * ((1.0 - ctx["plddt"]) + (1.0 - ctx["ptm"])))


@register_loss("rmsd")
def _loss_rmsd(ctx: dict[str, Any]) -> float:
    return float(ctx["rmsd_core"])


@register_loss("contact")
def _loss_contact(ctx: dict[str, Any]) -> float:
    return float(ctx["contact_score"])


@register_loss("rg")
def _loss_rg(ctx: dict[str, Any]) -> float:
    return float(max(0.0, ctx["rg_ratio"] - 1.0))


# ---------------- Registered Stage-2 Glyco / Delta Plugins ----------------
@register_loss("ipsae_min")
def _loss_ipsae_min(ctx: dict[str, Any]) -> float:
    return float(1.0 - ctx["ipsae_min"])


@register_loss("protein_iptm")
def _loss_protein_iptm(ctx: dict[str, Any]) -> float:
    return float(1.0 - ctx["protein_iptm"])


@register_loss("glycan_iptm")
def _loss_glycan_iptm(ctx: dict[str, Any]) -> float:
    return float(1.0 - ctx["glycan_iptm"])


@register_loss("ipsae_glycan_min")
def _loss_ipsae_glycan_min(ctx: dict[str, Any]) -> float:
    return float(1.0 - ctx["ipsae_glycan_min"])


@register_loss("glycan_hbonds")
def _loss_glycan_hbonds(ctx: dict[str, Any]) -> float:
    return float(-ctx["hbonds_glycan"])


@register_loss("ctld_clash")
def _loss_ctld_clash(ctx: dict[str, Any]) -> float:
    hv = float(ctx.get("ctld_hv_buf", ctx.get("ctld_hv25", 0)))
    ca = float(ctx.get("ctld_ca_buf", ctx.get("ctld_ca38", 0)))
    return float(min((hv + 0.5 * ca) / 40.0, 2.5))


@register_loss("arm2_ctld_pen")
def _loss_arm2_ctld_pen(ctx: dict[str, Any]) -> float:
    n_ctld = float(ctx.get("arm2_ctld_contacts", 0))
    return float((0.35 if n_ctld > 0.0 else 0.0) + 0.015 * min(n_ctld, 150.0))


@register_loss("sushi4_contact_loss")
def _loss_sushi4_contact_loss(ctx: dict[str, Any]) -> float:
    return float(max(0.0, 1.0 - float(ctx.get("sushi4_contacts", 0)) / 14.0))


@register_loss("glycan_avoid")
def _loss_glycan_avoid(ctx: dict[str, Any]) -> float:
    return float(min(float(ctx.get("glycan_contacts_45", 0)) / 15.0, 1.5) + float(ctx.get("glycan_iptm", 0.0)))


@register_loss("f_bur_gly")
def _loss_f_bur_gly(ctx: dict[str, Any]) -> float:
    return float(max(0.0, 1.0 - float(ctx.get("f_bur_gly", 0.0)) / 0.60))


@register_loss("buried_unsat_oh")
def _loss_buried_unsat_oh(ctx: dict[str, Any]) -> float:
    return float(ctx.get("buried_unsat_oh", 0))


@register_loss("ss_rigidity")
def _loss_ss_rigidity(ctx: dict[str, Any]) -> float:
    if int(ctx.get("ss_n_res", 0)) < 10:
        return 0.0
    return float(
        max(0.0, 0.55 - float(ctx.get("ss_frac", 0.0)))
        + 0.25 * max(0.0, 3.0 - float(ctx.get("n_ss_segments", 0)))
        + max(0.0, float(ctx.get("max_single_helix_frac", 0.0)) - 0.55)
        + max(0.0, float(ctx.get("rg_norm", 0.0)) - 2.55)
    )


@register_loss("full_bare_clash")
def _loss_full_bare_clash(ctx: dict[str, Any]) -> float:
    return float(ctx.get("full_bare_clash_atoms", 0))


def compute_w11_59_per_gal_metrics(
    cx: ComplexCoords,
    *,
    mutable_chain: str = "B",
    binder_chains: Sequence[str] | None = None,
    target_chain: str = "A",
    target_gal_chains: Sequence[str] | None = None,
    stem_chains: Sequence[str] = ("C", "D", "E", "F", "G", "H"),
    ch_pi_max_dist: float = 4.8,
    o4_hbond_max_dist: float = 3.2,
    buns_details: Sequence[Mapping[str, Any]] | None = None,
    target_gal_pair_dist_A: float | None = None,
    pair_dist_tol_A: float = 3.5,
) -> dict[str, Any]:
    """Compute W11-59/W11-60 per-Gal (`>=1 Trp/Tyr CH-pi <=4.8A`, `>=2 Gal-O4 H-bonds <=3.2A`, `0 buried OH`) & stem/Fuc/pair-dist metrics."""
    b_chain_ids = tuple(binder_chains) if binder_chains is not None else (mutable_chain,)
    b_chs = [
        ch
        for cid in b_chain_ids
        if (ch := cx.all_chains.get(cid, cx.binder if cid == mutable_chain else None)) is not None and len(ch.xyz) > 0
    ]
    all_gal = [
        cid
        for cid, gch in sorted(cx.glycan_chains.items())
        if len(gch.xyz) > 0 and any(str(rn).strip().upper() == "GAL" for rn in gch.resnames)
    ]
    if target_gal_chains is not None:
        all_set = set(all_gal)
        seen_g: set[str] = set()
        gal_cids = []
        for raw_c in target_gal_chains:
            c_s = str(raw_c).strip()
            if c_s and c_s in all_set and c_s not in seen_g:
                seen_g.add(c_s)
                gal_cids.append(c_s)
    else:
        gal_cids = all_gal

    if buns_details is None and gal_cids:
        from .polar_energy import count_buns_gly_oh

        buns_res = count_buns_gly_oh(
            cx,
            binder_chain=mutable_chain,
            binder_chains=b_chain_ids,
            target_chain=target_chain,
            glycan_chains=gal_cids,
        )
        buns_details = buns_res.get("buns_details", [])
    buns_by_chain: dict[str, int] = {}
    for item in buns_details or ():
        ch_id = str(item.get("chain") or "")
        buns_by_chain[ch_id] = buns_by_chain.get(ch_id, 0) + 1

    # Polar protein atoms across binder chain(s) (N / O) for Gal-O4 directional contact check
    b_polar_parts = [
        ch.xyz[np.asarray([e.upper() in ("N", "O") for e in ch.elements], dtype=bool)]
        for ch in b_chs
        if any(e.upper() in ("N", "O") for e in ch.elements)
    ]
    b_polar_xyz = np.vstack(b_polar_parts) if b_polar_parts else np.zeros((0, 3), dtype=np.float64)
    b_all_xyz = np.vstack([ch.xyz for ch in b_chs]) if b_chs else np.zeros((0, 3), dtype=np.float64)

    per_gal: dict[str, dict[str, Any]] = {}
    n_pass = 0
    n_chpi = 0
    n_o4_ge2 = 0
    o4_total = 0
    buried_gal_total = 0
    for cid in gal_cids:
        g_ch = cx.glycan_chains[cid]
        ch_pi_cnt = int(
            count_ch_pi_contacts(
                cx,
                dist_cutoff=float(ch_pi_max_dist),
                tilt_deg=45.0,
                mutable_chain=mutable_chain,
                mutable_chains=b_chain_ids,
                min_dist=2.8,
                trp_tyr_only=True,
                target_glycan_chains=[cid],
            )
        )
        o4_pt = g_ch._atom_coord(0, "O4") if g_ch.n_res > 0 else None
        if o4_pt is not None and len(b_polar_xyz) > 0:
            d_o4 = np.linalg.norm(b_polar_xyz - o4_pt[None, :], axis=1)
            o4_hb = int(np.sum(d_o4 <= float(o4_hbond_max_dist)))
            o4_min_d = float(np.min(d_o4))
        else:
            o4_hb = 0
            o4_min_d = 99.9
        gal_buns = int(buns_by_chain.get(cid, 0))
        gal_ok = bool(ch_pi_cnt >= 1 and o4_hb >= 2 and gal_buns == 0)
        per_gal[cid] = {
            "ch_pi_trp_tyr_42A": ch_pi_cnt,
            "o4_hbonds_32A": o4_hb,
            "o4_min_dist_A": round(o4_min_d, 2),
            "buried_unsat_oh": gal_buns,
            "w11_59_pass": gal_ok,
        }
        if ch_pi_cnt >= 1:
            n_chpi += 1
        if o4_hb >= 2:
            n_o4_ge2 += 1
        if gal_ok:
            n_pass += 1
        o4_total += o4_hb
        buried_gal_total += gal_buns

    stem_set = {str(c).strip() for c in stem_chains}
    core_fuc_c45 = 0
    stem_c45 = 0
    if len(b_all_xyz) > 0:
        for cid, g_ch in cx.glycan_chains.items():
            if len(g_ch.xyz) == 0:
                continue
            is_fuc = any(str(rn).strip().upper() == "FUC" for rn in g_ch.resnames)
            if cid not in stem_set and not is_fuc:
                continue
            c45 = int(np.sum(np.linalg.norm(b_all_xyz[:, None, :] - g_ch.xyz[None, :, :], axis=-1) <= 4.5))
            if is_fuc:
                core_fuc_c45 += c45
            if cid in stem_set:
                stem_c45 += c45

    lm_pair_pass = bool(
        len(gal_cids) >= 2
        and all(bool(per_gal.get(c, {}).get("w11_59_pass", False)) for c in gal_cids[:2])
    )

    def _ring_cen(g_ch: Any) -> np.ndarray:
        r_idx = [i for i, an in enumerate(g_ch.atom_names) if str(an).strip().upper() in PYRANOSE_RING_ATOMS]
        return np.mean(g_ch.xyz[r_idx] if r_idx else g_ch.xyz, axis=0)

    gal_pair_dist_A: float | None = None
    pair_dist_err_A = 0.0
    if len(gal_cids) >= 2:
        c0 = cx.glycan_chains.get(gal_cids[0])
        c1 = cx.glycan_chains.get(gal_cids[1])
        if c0 is not None and c1 is not None and len(c0.xyz) > 0 and len(c1.xyz) > 0:
            gal_pair_dist_A = float(np.linalg.norm(_ring_cen(c0) - _ring_cen(c1)))
            if target_gal_pair_dist_A is not None:
                pair_dist_err_A = max(0.0, abs(gal_pair_dist_A - float(target_gal_pair_dist_A)) - float(pair_dist_tol_A))

    return {
        "w11_59_gal_chains": gal_cids,
        "w11_59_per_gal": per_gal,
        "w11_59_n_gals_pass": n_pass,
        "w11_59_n_gals_chpi_42A": n_chpi,
        "w11_59_n_gals_o4_ge2_32A": n_o4_ge2,
        "w11_59_o4_hbonds_total": o4_total,
        "w11_59_buried_oh_gal_total": buried_gal_total,
        "w11_59_core_fuc_c45": core_fuc_c45,
        "w11_59_stem_c45": stem_c45,
        "w11_59_twin_lm_pass": lm_pair_pass,
        "w11_59_gal_pair_dist_A": round(gal_pair_dist_A, 3) if gal_pair_dist_A is not None else None,
        "w11_59_pair_dist_err_A": round(pair_dist_err_A, 3),
    }


def compute_sugar_clash_penalty(
    n_clash_220: int | float,
    n_clash_185: int | float,
    cfg: Mapping[str, Any],
) -> float:
    """Soft binder-sugar clash penalty for minor unrelaxed AF3 contacts below the hard-reject tier."""
    raw_w = cfg.get("w_sugar_clash")
    if raw_w is None:
        w_sc = 0.40 if bool(cfg.get("hard_reject_stereo_hack", False)) else 0.0
    else:
        w_sc = float(raw_w)
    return float(w_sc * (0.25 * max(0.0, float(n_clash_220)) + 0.75 * max(0.0, float(n_clash_185))))


def compute_full_bare_clash_penalty(
    full_bare_clash_atoms: int | float,
    cfg: Mapping[str, Any],
) -> float:
    """Bounded logarithmic steric barrier for intact Factor C `FullBareStericMap` clashes.

    Default bounded barrier (`w_full_bare_clash_trigger=0.40`, `w_full_bare_clash_cap=1.60`,
    `full_bare_clash_scale=80.0`) yields hard ceiling `2.00` (`fb=0 -> 0.00`, `fb=1 -> ~0.65`,
    `fb=32 -> ~1.67`, `fb=68 -> ~1.94`, `fb>=80 -> 2.00`). If a legacy caller explicitly sets
    `w_full_bare_clash_cap=0.0` with `w_full_bare_clash > 0`, falls back to linear mode.
    """
    fb_n = max(0.0, float(full_bare_clash_atoms))
    if fb_n <= 0.0:
        return 0.0
    w_trig = float(cfg.get("w_full_bare_clash_trigger", 0.40))
    w_cap = float(cfg.get("w_full_bare_clash_cap", 1.60))
    scale = max(1e-6, float(cfg.get("full_bare_clash_scale", 80.0)))
    if w_cap > 0.0:
        return float(w_trig + w_cap * min(1.0, math.log1p(fb_n) / math.log1p(scale)))
    return float(w_trig + float(cfg.get("w_full_bare_clash", 0.0)) * fb_n)


def compute_objective_J(
    ipsae_min_glyco: float,
    iptm_glyco: float,
    iptm_bare: float,
    ipsae_min_bare: float,
    hbonds_glycan: int | float,
    rmsd_core: float,
    cfg: Mapping[str, Any],
    *,
    ctld_hv25: int = 0,
    ctld_ca38: int = 0,
    glycan_contacts_45: int | float = 0,
    nonstem_sugars_hit: int | float = 0,
    ch_pi_contacts: int | float = 0,
    binder_plddt: float = 0.0,
    glyco_stereo_ok: int = 1,
    rg_ratio: float = 1.0,
    sushi4_contacts: int | float = 0,
    n_forbidden_aa: int = 0,
    arm2_ctld_contacts: int | float = 0,
    iptm_decoy_n523: float = 0.0,
    glycan_iptm: float = 0.0,
    ipsae_glycan_min: float = 0.0,
    protein_iptm: float = 0.0,
    f_bur_gly: float = 0.0,
    buried_unsat_oh: int | float = 0,
    ss_frac: float = 1.0,
    n_ss_segments: int = 3,
    max_single_helix_frac: float = 0.0,
    rg_norm: float = 0.0,
    ss_n_res: int = 0,
    apo_evaluated: bool = False,
    apo_plddt: float = 1.0,
    apo_ptm: float = 1.0,
    apo_vs_holo_ca_rmsd: float = 0.0,
    apo_holo_pocket_sc_rmsd_A: float = 0.0,
    apo_sol_loss: float = 0.0,
    full_bare_clash_atoms: int | float = 0,
    binder_sugar_clash_22a: int | float = 0,
    binder_sugar_clash_185a: int | float = 0,
    stereo_hard_fail: bool = False,
    delta_e_polar_gly: float = 0.0,
    fa_rep_if_gly: float = 0.0,
    n_buns_gly_oh: int | float = 0,
    n_buns_prot_pocket: int | float = 0,
    bsa_prot_A2: float = 0.0,
    w11_59_n_gals_pass: int | float = 0,
    w11_59_n_gals_chpi_42A: int | float = 0,
    w11_59_o4_hbonds_total: int | float = 0,
    w11_59_buried_oh_gal_total: int | float = 0,
    w11_59_core_fuc_c45: int | float = 0,
    w11_59_stem_c45: int | float = 0,
    w11_59_twin_lm_pass: bool = False,
    w11_59_pair_dist_err_A: float = 0.0,
) -> float:
    """Compute J = legacy glyco-delta terms + Phase 2 anti-overfitting & physical-pocket terms."""
    if bool(cfg.get("hard_reject_stereo_hack", False)) and bool(stereo_hard_fail):
        return float(-float(cfg.get("glyco_hard_fail_loss", 1e6)))

    w1 = float(cfg.get("w1_ipsae_glyco", 1.0))
    w2 = float(cfg.get("w2_delta_iptm", 1.0))
    w3 = float(cfg.get("w3_delta_ipsae", 1.0))
    w4 = float(cfg.get("w4_hbonds_glycan", 0.05))
    hb_cap = cfg.get("hbonds_glycan_cap", 12)
    hb_eff = min(float(hbonds_glycan), float(hb_cap)) if hb_cap is not None else float(hbonds_glycan)
    w5 = float(cfg.get("w5_rmsd_core", 0.10))
    ctld_w = float(cfg.get("ctld_clash_weight", 0.0))

    w_gc = float(cfg.get("w_glycan_contacts", 0.0))
    w_ns = float(cfg.get("w_nonstem_sugars", 0.0))
    w_cp = float(cfg.get("w_ch_pi", 0.0))
    w_pl = float(cfg.get("w_binder_plddt", 0.0))
    w_st = float(cfg.get("w_stereo_penalty", 0.0))
    w_rg = float(cfg.get("w_rg_penalty", 0.0))
    w_s4 = float(cfg.get("w_excess_sushi4", 0.0))
    s4_max = int(cfg.get("sushi4_max_contacts", 14))
    w_fa = float(cfg.get("w_forbidden_aa", 0.0))
    w_arm2_ctld = float(cfg.get("w_arm2_ctld", 0.0))
    w_arm2_trig = float(cfg.get("w_arm2_ctld_trigger", 0.0))
    w_dec_n523 = float(cfg.get("w_decoy_n523", 0.0))
    dec_n523_floor = float(cfg.get("decoy_n523_floor", 0.20))
    w_gly_iptm = float(cfg.get("w_glycan_iptm", 0.0))
    w_ipsae_gly = float(cfg.get("w_ipsae_glycan", 0.0))
    w_prot_pen = float(cfg.get("w_protein_iptm_pen", 0.0))
    prot_floor = float(cfg.get("protein_iptm_floor", 0.15))

    # Phase 2 Fix 3: pocket burial & buried unsatisfied sugar -OH
    w_fbur = float(cfg.get("w_f_bur_gly", 0.0))
    fbur_tgt = max(1e-6, float(cfg.get("f_bur_gly_target", 0.60)))
    w_unsat_oh = float(cfg.get("w_buried_unsat_oh", 0.0))

    # Phase 2 Fix 4: rigidity / secondary structure guard (active when ss_n_res >= 10)
    w_ss_frac = float(cfg.get("w_ss_frac", 0.0))
    w_ss_seg = float(cfg.get("w_ss_segments", 0.0))
    w_sing_hel = float(cfg.get("w_single_helix", 0.0))
    w_rg_norm = float(cfg.get("w_rg_norm", 0.0))
    rigidity_pen = 0.0
    if int(ss_n_res) >= 10:
        rigidity_pen = (
            w_ss_frac * max(0.0, float(cfg.get("ss_frac_min", 0.55)) - float(ss_frac))
            + w_ss_seg * max(0.0, float(cfg.get("n_ss_segments_min", 3)) - float(n_ss_segments))
            + w_sing_hel
            * max(0.0, float(max_single_helix_frac) - float(cfg.get("max_single_helix_frac_max", 0.55)))
            + w_rg_norm * max(0.0, float(rg_norm) - float(cfg.get("rg_norm_max", 2.55)))
        )

    # Phase 2 Fix 2: apo monomer state penalties
    apo_pen = 0.0
    if apo_evaluated:
        apo_pl_tgt = float(cfg.get("apo_plddt_target", 0.85))
        if apo_pl_tgt > 1.0:
            apo_pl_tgt = apo_pl_tgt / 100.0
        apo_pl_val = float(apo_plddt)
        if apo_pl_val > 1.0:
            apo_pl_val = apo_pl_val / 100.0
        safe_apo_rmsd = (
            0.0
            if (apo_vs_holo_ca_rmsd is None or math.isnan(float(apo_vs_holo_ca_rmsd)))
            else float(apo_vs_holo_ca_rmsd)
        )
        safe_apo_sc_rmsd = (
            0.0
            if (apo_holo_pocket_sc_rmsd_A is None or math.isnan(float(apo_holo_pocket_sc_rmsd_A)))
            else float(apo_holo_pocket_sc_rmsd_A)
        )
        apo_pen = (
            float(cfg.get("w_apo_plddt", 0.0)) * max(0.0, apo_pl_tgt - apo_pl_val)
            + float(cfg.get("w_apo_ptm", 0.0))
            * max(0.0, float(cfg.get("apo_ptm_target", 0.70)) - float(apo_ptm))
            + float(cfg.get("w_apo_holo_rmsd", 0.0))
            * max(0.0, safe_apo_rmsd - float(cfg.get("apo_holo_rmsd_max", 1.5)))
            + float(cfg.get("w_apo_holo_pocket_sc_rmsd", 0.0))
            * max(0.0, safe_apo_sc_rmsd - float(cfg.get("apo_holo_pocket_sc_rmsd_max", 1.0)))
            + float(cfg.get("w_apo_solubility", 0.0)) * float(apo_sol_loss)
        )

    # Phase 2.1: two-tier soft binder-sugar clash penalty + bounded logarithmic full_bare steric barrier
    sugar_clash_pen = compute_sugar_clash_penalty(binder_sugar_clash_22a, binder_sugar_clash_185a, cfg)
    full_bare_pen = compute_full_bare_clash_penalty(full_bare_clash_atoms, cfg)

    # Wave 12 Track 4: Deep-Polar-DE physics polar glycan interface energy + directional BUNS_gly_OH + pocket protein BUNS + capped Sushi4 anchor BSA
    deep_polar_term = 0.0
    if bool(cfg.get("deep_polar_de_enabled", False)):
        from .polar_energy import compute_protein_bsa_anchor_reward

        w_pol_e = float(cfg.get("w_polar_gly_energy", 0.80))
        if w_pol_e > 0.0:
            e_scale = max(1e-6, float(cfg.get("polar_gly_energy_scale", 12.0)))
            e_norm = max(-0.5, min(2.0, -float(delta_e_polar_gly) / e_scale))
            fa_rep_free = float(cfg.get("fa_rep_if_gly_free", 40.0))
            fa_rep_scale = max(1e-6, float(cfg.get("fa_rep_if_gly_scale", 50.0)))
            fa_rep_cap = float(cfg.get("fa_rep_if_gly_cap", 0.60))
            rep_pen = min(
                fa_rep_cap,
                float(cfg.get("w_fa_rep_if_gly", 0.15))
                * max(0.0, (float(fa_rep_if_gly) - fa_rep_free) / fa_rep_scale),
            )
        else:
            e_norm = 0.0
            rep_pen = 0.0
        w_buns_prot = float(cfg.get("w_buns_prot_pocket", 0.0))
        buns_prot_pen = w_buns_prot * float(n_buns_prot_pocket) if w_buns_prot > 0.0 else 0.0
        # W11-51: Strictly gate Sushi4 BSA anchor reward on genuine glycan engagement (c45 >= 8) and 0 full_bare clashes
        bsa_anchor_min_c45 = int(cfg.get("bsa_prot_anchor_min_c45", 8))
        bsa_anchor_ok = (int(glycan_contacts_45) >= bsa_anchor_min_c45) and (int(full_bare_clash_atoms) == 0)
        bsa_anchor_reward = (
            compute_protein_bsa_anchor_reward(
                bsa_prot_A2,
                bsa_min=float(cfg.get("bsa_prot_anchor_min", 450.0)),
                bsa_max=float(cfg.get("bsa_prot_anchor_max", 850.0)),
                w_bsa_anchor=float(cfg.get("w_bsa_prot_anchor", 0.40)),
            )
            if bsa_anchor_ok
            else 0.0
        )
        deep_polar_term = (
            w_pol_e * e_norm
            - float(cfg.get("w_buns_gly_oh", 0.25)) * float(n_buns_gly_oh)
            - buns_prot_pen
            - rep_pen
            + bsa_anchor_reward
        )

    delta_iptm = float(iptm_glyco) - float(iptm_bare)
    delta_ipsae = float(ipsae_min_glyco) - float(ipsae_min_bare)
    safe_rmsd = 0.0 if (rmsd_core is None or math.isnan(float(rmsd_core))) else float(rmsd_core)
    ctld_pen = ctld_w * (float(ctld_hv25) + 0.5 * float(ctld_ca38))
    arm2_ctld_n = float(arm2_ctld_contacts)
    arm2_ctld_pen = (w_arm2_trig * float(arm2_ctld_n > 0.0)) + (w_arm2_ctld * arm2_ctld_n)
    decoy_n523_pen = w_dec_n523 * max(0.0, float(iptm_decoy_n523) - dec_n523_floor)
    prot_iptm_pen = w_prot_pen * max(0.0, float(protein_iptm) - prot_floor)

    w11_59_term = 0.0
    if bool(cfg.get("w11_59_enabled", False)):
        w11_59_term = (
            float(cfg.get("w_w11_59_per_gal_pass", 1.25)) * float(w11_59_n_gals_pass)
            + float(cfg.get("w_w11_59_chpi_gal", 0.45)) * float(w11_59_n_gals_chpi_42A)
            + float(cfg.get("w_w11_59_o4_hbonds", 0.35)) * (min(float(w11_59_o4_hbonds_total), 6.0) / 2.0)
            + (float(cfg.get("w_w11_59_twin_lm_bonus", 0.75)) if bool(w11_59_twin_lm_pass) else 0.0)
            - float(cfg.get("w_w11_59_gal_buried_oh", 0.40)) * float(w11_59_buried_oh_gal_total)
            - float(cfg.get("w_w11_59_core_fuc_pen", 0.75)) * float(w11_59_core_fuc_c45)
            - float(cfg.get("w_w11_59_stem_pen", 0.25)) * float(w11_59_stem_c45)
            - float(cfg.get("w_w11_59_pair_dist_pen", 0.0)) * float(w11_59_pair_dist_err_A)
        )

    j_val = (
        w1 * float(ipsae_min_glyco)
        + w2 * delta_iptm
        + w3 * delta_ipsae
        + w4 * hb_eff
        - w5 * safe_rmsd
        - ctld_pen
        - arm2_ctld_pen
        - decoy_n523_pen
        + w_gly_iptm * float(glycan_iptm)
        + w_ipsae_gly * float(ipsae_glycan_min)
        - prot_iptm_pen
        + w_gc * min(float(glycan_contacts_45) / 20.0, 1.5)
        + w_ns * min(float(nonstem_sugars_hit) / 3.0, 2.0)
        + w_cp * min(float(ch_pi_contacts), float(cfg.get("ch_pi_cap", 4.0)))
        + w_pl * float(binder_plddt)
        - w_st * float(1 - int(glyco_stereo_ok))
        - w_rg * max(0.0, float(rg_ratio) - 1.0)
        - w_s4 * float(max(0.0, float(sushi4_contacts) - float(s4_max)))
        - w_fa * float(n_forbidden_aa)
        + w_fbur * min(1.0, max(0.0, float(f_bur_gly)) / fbur_tgt)
        - w_unsat_oh * float(buried_unsat_oh)
        - rigidity_pen
        - apo_pen
        - sugar_clash_pen
        - full_bare_pen
        + deep_polar_term
        + w11_59_term
    )
    return float(j_val)


@register_multistate_loss("glyco_delta")
def _multistate_glyco_delta(
    state_ctx: dict[str, dict[str, Any]],
    cfg: Mapping[str, Any],
) -> tuple[float, dict[str, Any]]:
    """Multistate (glyco - bare [- decoy_n523] [+ apo]) objective plugin maximizing J (returns loss = -J)."""
    glyco = state_ctx.get("glyco")
    if glyco is None:
        glyco = next(iter(state_ctx.values()))
    bare = state_ctx.get("bare")
    dec_n523 = state_ctx.get("decoy_n523")
    apo = state_ctx.get("apo")
    ipsae_g = float(glyco["ipsae_min"])
    iptm_g = float(glyco["iptm"])
    hbonds_g = int(glyco["hbonds_glycan"])
    rmsd_core = float(glyco["rmsd_core"])
    hv25 = int(glyco.get("ctld_hv25", 0))
    ca38 = int(glyco.get("ctld_ca38", 0))
    hv_buf = int(glyco.get("ctld_hv_buf", hv25))
    ca_buf = int(glyco.get("ctld_ca_buf", ca38))
    clash_ok = int(glyco.get("intact_clash_ok", int(hv25 == 0 and ca38 == 0)))

    gc_45 = int(glyco["glycan_contacts_45"])
    nonstem_hit = int(glyco.get("nonstem_sugars_hit", 0))
    ch_pi = int(glyco.get("ch_pi_contacts", 0))
    b_plddt = float(glyco.get("binder_plddt", glyco.get("plddt", 0.0)))
    stereo_ok = int(glyco.get("glyco_stereo_ok", 1))
    stereo_hard_fail = bool(glyco.get("stereo_hard_fail", False))
    rg_ratio = float(glyco.get("rg_ratio", 1.0))
    s4_contacts = int(glyco.get("sushi4_contacts", 0))
    n_forb = int(glyco.get("n_forbidden_aa", 0))
    arm2_ctld = int(glyco.get("arm2_ctld_contacts", 0))
    f_bur_gly = float(glyco.get("f_bur_gly", 0.0))
    f_bur_subepitope = float(glyco.get("f_bur_subepitope", f_bur_gly))
    top2_f_bur_gly = float(glyco.get("top2_contacted_f_bur_gly", f_bur_gly))
    buried_unsat_oh = int(glyco.get("buried_unsat_oh", 0))
    ss_frac = float(glyco.get("ss_frac", 0.0))
    n_ss_segments = int(glyco.get("n_ss_segments", 0))
    max_single_helix_frac = float(glyco.get("max_single_helix_frac", 0.0))
    rg_norm = float(glyco.get("rg_norm", 0.0))
    ss_n_res = int(glyco.get("ss_n_res", 0))
    fb_clash_atoms = int(glyco.get("full_bare_clash_atoms", 0))
    fb_clash_ok = int(glyco.get("full_bare_clash_ok", int(fb_clash_atoms == 0)))
    clash_22a = int(glyco.get("binder_sugar_clash_22a", 0))
    clash_185a = int(glyco.get("binder_sugar_clash_185a", 0))
    min_bs_dist = float(glyco.get("min_binder_sugar_dist", 99.9))
    periph_flips = int(glyco.get("peripheral_anomer_flips", 0))
    sugar_clash_pen = compute_sugar_clash_penalty(clash_22a, clash_185a, cfg)
    full_bare_pen = compute_full_bare_clash_penalty(fb_clash_atoms, cfg)

    ipsae_b = float(bare["ipsae_min"]) if bare is not None else 0.0
    iptm_b = float(bare["iptm"]) if bare is not None else 0.0
    iptm_decoy_n523 = float(dec_n523["iptm"]) if dec_n523 is not None else 0.0
    ipsae_decoy_n523 = float(dec_n523["ipsae_min"]) if dec_n523 is not None else 0.0
    glycan_iptm = float(glyco.get("glycan_iptm", 0.0))
    glycan_iptm_mean = float(glyco.get("glycan_iptm_mean", 0.0))
    glycan_iptm_sub_mean = float(glyco.get("glycan_iptm_sub_mean", glycan_iptm_mean))
    protein_iptm = float(glyco.get("protein_iptm", iptm_g))
    ipsae_glycan_min = float(glyco["ipsae_glycan_min"])

    apo_eval = apo is not None
    apo_plddt = float(apo.get("plddt", 1.0)) if apo is not None else 1.0
    apo_ptm = float(apo.get("ptm", 1.0)) if apo is not None else 1.0
    apo_rmsd = float(apo.get("apo_vs_holo_ca_rmsd", 0.0)) if apo is not None else 0.0
    apo_sc_rmsd = float(apo.get("apo_holo_pocket_sc_rmsd_A", 0.0)) if apo is not None else 0.0
    n_apo_sc_res = int(apo.get("n_apo_holo_pocket_res", 0)) if apo is not None else 0
    apo_sol = float(apo.get("sol_loss", 0.0)) if apo is not None else 0.0

    j_val = compute_objective_J(
        ipsae_min_glyco=ipsae_g,
        iptm_glyco=iptm_g,
        iptm_bare=iptm_b,
        ipsae_min_bare=ipsae_b,
        hbonds_glycan=hbonds_g,
        rmsd_core=rmsd_core,
        cfg=cfg,
        ctld_hv25=hv_buf,
        ctld_ca38=ca_buf,
        glycan_contacts_45=gc_45,
        nonstem_sugars_hit=nonstem_hit,
        ch_pi_contacts=ch_pi,
        binder_plddt=b_plddt,
        glyco_stereo_ok=stereo_ok,
        rg_ratio=rg_ratio,
        sushi4_contacts=s4_contacts,
        n_forbidden_aa=n_forb,
        arm2_ctld_contacts=arm2_ctld,
        iptm_decoy_n523=iptm_decoy_n523,
        glycan_iptm=glycan_iptm,
        ipsae_glycan_min=ipsae_glycan_min,
        protein_iptm=protein_iptm,
        f_bur_gly=f_bur_gly,
        buried_unsat_oh=buried_unsat_oh,
        ss_frac=ss_frac,
        n_ss_segments=n_ss_segments,
        max_single_helix_frac=max_single_helix_frac,
        rg_norm=rg_norm,
        ss_n_res=ss_n_res,
        apo_evaluated=apo_eval,
        apo_plddt=apo_plddt,
        apo_ptm=apo_ptm,
        apo_vs_holo_ca_rmsd=apo_rmsd,
        apo_holo_pocket_sc_rmsd_A=apo_sc_rmsd,
        apo_sol_loss=apo_sol,
        full_bare_clash_atoms=fb_clash_atoms,
        binder_sugar_clash_22a=clash_22a,
        binder_sugar_clash_185a=clash_185a,
        stereo_hard_fail=stereo_hard_fail,
        delta_e_polar_gly=float(glyco.get("delta_e_polar_gly", 0.0)),
        fa_rep_if_gly=float(glyco.get("fa_rep_if_gly", 0.0)),
        n_buns_gly_oh=int(glyco.get("n_buns_gly_oh", 0)),
        n_buns_prot_pocket=int(glyco.get("n_buns_prot_pocket", 0)),
        bsa_prot_A2=float(glyco.get("bsa_prot_A2", 0.0)),
        w11_59_n_gals_pass=int(glyco.get("w11_59_n_gals_pass", 0)),
        w11_59_n_gals_chpi_42A=int(glyco.get("w11_59_n_gals_chpi_42A", 0)),
        w11_59_o4_hbonds_total=int(glyco.get("w11_59_o4_hbonds_total", 0)),
        w11_59_buried_oh_gal_total=int(glyco.get("w11_59_buried_oh_gal_total", 0)),
        w11_59_core_fuc_c45=int(glyco.get("w11_59_core_fuc_c45", 0)),
        w11_59_stem_c45=int(glyco.get("w11_59_stem_c45", 0)),
        w11_59_twin_lm_pass=bool(glyco.get("w11_59_twin_lm_pass", False)),
        w11_59_pair_dist_err_A=float(glyco.get("w11_59_pair_dist_err_A", 0.0)),
    )
    extras = {
        "J": float(j_val),
        "ipsae_min_glyco": ipsae_g,
        "ipsae_glycan_min": ipsae_glycan_min,
        "glycan_iptm": glycan_iptm,
        "glycan_iptm_mean": glycan_iptm_mean,
        "glycan_iptm_sub_mean": glycan_iptm_sub_mean,
        "protein_iptm": protein_iptm,
        "ipsae_min_bare": ipsae_b,
        "delta_ipsae_min": float(ipsae_g - ipsae_b),
        "iptm_glyco": iptm_g,
        "iptm_bare": iptm_b,
        "delta_iptm": float(iptm_g - iptm_b),
        "iptm_decoy_n523": iptm_decoy_n523,
        "ipsae_min_decoy_n523": ipsae_decoy_n523,
        "hbonds_glycan": hbonds_g,
        "glycan_contacts_45": gc_45,
        "nonstem_sugars_hit": nonstem_hit,
        "ch_pi_contacts": ch_pi,
        "binder_plddt": b_plddt,
        "glyco_stereo_ok": stereo_ok,
        "stereo_hard_fail": stereo_hard_fail,
        "binder_sugar_clash_22a": clash_22a,
        "binder_sugar_clash_185a": clash_185a,
        "min_binder_sugar_dist": min_bs_dist,
        "sugar_clash_pen": round(float(sugar_clash_pen), 4),
        "peripheral_anomer_flips": periph_flips,
        "max_inter_sugar_bond": float(glyco.get("max_inter_sugar_bond", 0.0)),
        "glycan_rg_ratio": float(glyco.get("glycan_rg_ratio", 1.0)),
        "f_bur_gly": f_bur_gly,
        "f_bur_subepitope": f_bur_subepitope,
        "top2_contacted_f_bur_gly": top2_f_bur_gly,
        "buried_unsat_oh": buried_unsat_oh,
        "delta_e_polar_gly": float(glyco.get("delta_e_polar_gly", 0.0)),
        "fa_rep_if_gly": float(glyco.get("fa_rep_if_gly", 0.0)),
        "n_buns_gly_oh": int(glyco.get("n_buns_gly_oh", 0)),
        "n_buns_prot_pocket": int(glyco.get("n_buns_prot_pocket", 0)),
        "n_buried_polar_prot_pocket": int(glyco.get("n_buried_polar_prot_pocket", 0)),
        "bsa_prot_A2": float(glyco.get("bsa_prot_A2", 0.0)),
        "ss_frac": ss_frac,
        "n_ss_segments": n_ss_segments,
        "max_single_helix_frac": max_single_helix_frac,
        "rg_norm": rg_norm,
        "rigidity_ok": int(glyco.get("rigidity_ok", 1)),
        "apo_evaluated": apo_eval,
        "apo_plddt": apo_plddt if apo_eval else None,
        "apo_ptm": apo_ptm if apo_eval else None,
        "apo_vs_holo_ca_rmsd": apo_rmsd if apo_eval else None,
        "apo_holo_pocket_sc_rmsd_A": apo_sc_rmsd if apo_eval else None,
        "n_apo_holo_pocket_res": n_apo_sc_res if apo_eval else None,
        "apo_sol_loss": apo_sol if apo_eval else None,
        "full_bare_clash_atoms": fb_clash_atoms,
        "full_bare_pen": round(float(full_bare_pen), 4),
        "full_bare_clash_ok": fb_clash_ok,
        "rg_ratio": rg_ratio,
        "sushi4_contacts": s4_contacts,
        "n_forbidden_aa": n_forb,
        "arm2_ctld_contacts": arm2_ctld,
        "bare_evaluated": bool(bare is not None),
        "decoy_n523_evaluated": bool(dec_n523 is not None),
        "rmsd_core": rmsd_core,
        "ctld_hv25": hv25,
        "ctld_ca38": ca38,
        "ctld_hv_buf": hv_buf,
        "ctld_ca_buf": ca_buf,
        "intact_clash_ok": clash_ok,
    }
    return float(-j_val), extras


def parse_loss_spec(
    losses: str | Sequence[str] | None,
    weights: str | Sequence[float] | None = None,
) -> list[tuple[str, float]]:
    """Parse comma-separated or list loss specification into [(loss_name, weight), ...]."""
    if losses is None or losses == "":
        names = ["dual"]
    elif isinstance(losses, str):
        names = [x.strip() for x in losses.split(",") if x.strip()]
    else:
        names = [str(x).strip() for x in losses if str(x).strip()]

    for name in names:
        if name not in LOSS_REGISTRY and name not in MULTISTATE_LOSS_REGISTRY:
            known = sorted(set(LOSS_REGISTRY) | set(MULTISTATE_LOSS_REGISTRY))
            raise ValueError(f"Unknown loss {name!r}; registered: {known}")

    if weights is None or weights == "":
        w_vals = [1.0] * len(names)
    elif isinstance(weights, str):
        w_vals = [float(x) for x in weights.split(",") if x.strip()]
    else:
        w_vals = [float(x) for x in weights]

    if len(w_vals) != len(names):
        raise ValueError(f"loss_weights count ({len(w_vals)}) != losses count ({len(names)})")
    return list(zip(names, w_vals))


def _parse_chain_list(raw: Any) -> list[str] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        items = [x.strip() for x in raw.split(",") if x.strip()]
        return items or None
    if isinstance(raw, Sequence):
        items = [str(x).strip() for x in raw if str(x).strip()]
        return items or None
    return None


def extract_state_context(
    state_spec: Mapping[str, Any],
    pred: Any,
    ref_cx: ComplexCoords | None,
    core_positions: Sequence[int] | None,
    cfg: Mapping[str, Any],
    *,
    ctld_ref: CTLDClashRef | None = None,
    full_bare_steric_map: FullBareStericMap | None = None,
) -> dict[str, Any]:
    """Compute all reusable per-state structural and confidence metrics from an AF3Prediction."""
    pae_cut = float(cfg.get("pae_cutoff", 10.0))
    dist_cut = float(cfg.get("dist_cutoff", 10.0))
    hb_cut = float(cfg.get("hbond_cutoff", 3.5))

    chain_specs = state_spec.get("chains") or []
    prot_chains = [
        c["id"] for c in chain_specs if c.get("type", "protein") == "protein"
    ] or ["A"]
    mut_chains = [
        c["id"] for c in chain_specs if c.get("type", "protein") == "protein" and c.get("mutable")
    ]
    fixed_chains = [
        c["id"] for c in chain_specs if c.get("type", "protein") == "protein" and not c.get("mutable")
    ]
    mutable_chain = mut_chains[0] if mut_chains else prot_chains[-1]
    other_prots = [c for c in prot_chains if c != mutable_chain]
    partner_chain = (
        fixed_chains[0]
        if fixed_chains
        else (other_prots[0] if other_prots else mutable_chain)
    )
    glycan_cids = list(pred.complex_coords.glycan_chains.keys())
    sname = str(state_spec.get("name") or "")
    is_decoy_n523 = sname == "decoy_n523"
    is_apo = bool(state_spec.get("is_apo", False)) or sname == "apo"

    # Sub-epitope glycan chain selection (explicit config list or auto-selected contacted sugars <= 5.0 A)
    explicit_sub = _parse_chain_list(cfg.get("glycan_sub_epitope_chains"))
    if explicit_sub is not None:
        sub_glycan_cids = [cid for cid in explicit_sub if cid in pred.complex_coords.glycan_chains]
    else:
        sub_glycan_cids = []
        m_ch_tmp = pred.complex_coords.all_chains.get(mutable_chain, pred.complex_coords.binder)
        if len(m_ch_tmp.xyz) > 0 and glycan_cids:
            for gcid in glycan_cids:
                gch = pred.complex_coords.glycan_chains[gcid]
                if len(gch.xyz) > 0:
                    d_min = float(np.min(np.linalg.norm(m_ch_tmp.xyz[:, None, :] - gch.xyz[None, :, :], axis=-1)))
                    if d_min <= 5.0:
                        sub_glycan_cids.append(gcid)
        if not sub_glycan_cids:
            sub_glycan_cids = list(glycan_cids)

    tok_coords = pred.token_coords
    if tok_coords is None:
        tok_coords = extract_token_coords(
            pred.complex_coords, pred.token_chain_ids, protein_chains=prot_chains
        )

    if other_prots or glycan_cids:
        raw_d0_gly = cfg.get("d0_glycan", 4.0)
        d0_gly_val = None if raw_d0_gly is None else float(raw_d0_gly)
        ipsae_res = compute_ipsae_min(
            pred.pae,
            pred.token_chain_ids,
            token_coords=tok_coords,
            pae_cutoff=pae_cut,
            dist_cutoff=dist_cut,
            target_chain=partner_chain,
            binder_chain=mutable_chain,
            target_chains=other_prots,
            glycan_chains=sub_glycan_cids if explicit_sub is not None else glycan_cids,
            d0_glycan=d0_gly_val,
        )
    else:
        ipsae_res = {
            "ipsae_min": 0.0,
            "ipsae_max": 0.0,
            "ipsae_b2r": 0.0,
            "ipsae_r2b": 0.0,
            "ipsae_glycan_min": 0.0,
        }

    mut_idx = prot_chains.index(mutable_chain) if mutable_chain in prot_chains else 0
    iptm_val = extract_binder_iptm(pred.summary, chain_idx=mut_idx)
    if len(prot_chains) == 1 and not glycan_cids:
        iptm_val = float(pred.summary.get("iptm") or 0.0)

    ordered_chains = list(dict.fromkeys(pred.token_chain_ids))
    if not ordered_chains:
        ordered_chains = list(dict.fromkeys(list(prot_chains) + list(glycan_cids)))
    chain_to_idx = {c: i for i, c in enumerate(ordered_chains)}
    mut_pair_idx = chain_to_idx.get(mutable_chain, mut_idx)
    partner_pair_idx = chain_to_idx.get(partner_chain) if partner_chain != mutable_chain else None
    glycan_pair_idxs = [chain_to_idx[g] for g in glycan_cids if g in chain_to_idx and g != mutable_chain]
    sub_pair_idxs = [chain_to_idx[g] for g in sub_glycan_cids if g in chain_to_idx and g != mutable_chain]

    protein_iptm = float(iptm_val)
    glycan_iptm_max = 0.0
    glycan_iptm_mean = 0.0
    glycan_iptm_sub_mean = 0.0
    pair_mat = pred.summary.get("chain_pair_iptm")
    if (
        isinstance(pair_mat, Sequence)
        and not isinstance(pair_mat, (str, bytes))
        and 0 <= mut_pair_idx < len(pair_mat)
        and isinstance(pair_mat[mut_pair_idx], Sequence)
        and not isinstance(pair_mat[mut_pair_idx], (str, bytes))
    ):
        pair_row = pair_mat[mut_pair_idx]
        if (
            partner_pair_idx is not None
            and 0 <= partner_pair_idx < len(pair_row)
            and pair_row[partner_pair_idx] is not None
        ):
            protein_iptm = float(pair_row[partner_pair_idx])
        gly_vals = [
            float(pair_row[j])
            for j in glycan_pair_idxs
            if 0 <= j < len(pair_row) and pair_row[j] is not None
        ]
        sub_vals = [
            float(pair_row[j])
            for j in sub_pair_idxs
            if 0 <= j < len(pair_row) and pair_row[j] is not None
        ]
        if gly_vals:
            glycan_iptm_max = max(gly_vals)
            glycan_iptm_mean = sum(gly_vals) / len(gly_vals)
            glycan_iptm_sub_mean = (sum(sub_vals) / len(sub_vals)) if sub_vals else glycan_iptm_mean

    gly_agg = str(cfg.get("glycan_iptm_agg", "max")).strip().lower()
    if gly_agg == "sub_epitope_mean":
        glycan_iptm = glycan_iptm_sub_mean
    elif gly_agg == "mean":
        glycan_iptm = glycan_iptm_mean
    else:
        glycan_iptm = glycan_iptm_max

    plddt_chains = [c for c in (mut_chains or prot_chains) if c in pred.complex_coords.all_chains]
    plddt_val = compute_plddt(
        pred.confidences,
        chain_id=plddt_chains if plddt_chains else None,
    )
    ptm_val = float(pred.summary.get("ptm") or 0.0)
    pae_arr = np.asarray(pred.pae, dtype=np.float64)
    pae_mean = float(np.mean(pae_arr)) if pae_arr.size else PAE_MAX
    ipae_mean = _mean_inter_chain_pae(pae_arr, pred.token_chain_ids)

    hbonds_glycan = count_glycan_hbonds(
        pred.complex_coords, cutoff=hb_cut, mutable_chain=mutable_chain
    )
    contacts_glycan = count_glycan_contacts(
        pred.complex_coords, cutoff=4.5, mutable_chain=mutable_chain
    )
    glycan_ents = [c for c in chain_specs if c.get("type") == "glycan"]
    anchor_res_1based: int | None = None
    expected_n_sugars: int | None = None
    if glycan_ents:
        g_ent = glycan_ents[0]
        if g_ent.get("anchor_res_1based") is not None:
            anchor_res_1based = int(g_ent["anchor_res_1based"])
        if g_ent.get("sugar_nodes"):
            expected_n_sugars = len(g_ent["sugar_nodes"])
        elif g_ent.get("glycoform"):
            expected_n_sugars = _GLYCOFORM_SUGAR_COUNTS.get(str(g_ent["glycoform"]))
    elif cfg.get("target_n_pos") is not None:
        anchor_res_1based = int(cfg["target_n_pos"])
    elif cfg.get("target_n624_1based") is not None:
        anchor_res_1based = int(cfg["target_n624_1based"])

    nonstem_sugars_hit = count_nonstem_sugars_hit(
        pred.complex_coords,
        cutoff=4.5,
        mutable_chain=mutable_chain,
        target_chain=partner_chain,
        anchor_res_1based=anchor_res_1based,
    )
    ch_pi_target_chains = _parse_chain_list(cfg.get("ch_pi_target_chains"))
    ch_pi_contacts = count_ch_pi_contacts(
        pred.complex_coords,
        dist_cutoff=float(cfg.get("ch_pi_max_dist", 5.0)),
        tilt_deg=35.0,
        mutable_chain=mutable_chain,
        min_dist=float(cfg.get("ch_pi_min_dist", 0.0)),
        trp_tyr_only=bool(cfg.get("ch_pi_trp_tyr_only", False)),
        target_glycan_chains=ch_pi_target_chains,
    )
    partner_chain_obj = pred.complex_coords.all_chains.get(partner_chain)
    partner_len = len(partner_chain_obj.resnames) if partner_chain_obj is not None else 0

    def _range_fits(rr: Sequence[int] | None) -> bool:
        if rr is None or len(rr) < 2:
            return False
        return partner_len >= max(int(rr[0]), int(rr[1]))

    s4_range = cfg.get("sushi4_res_range")
    sushi4_contacts = (
        count_sushi4_contacts(
            pred.complex_coords,
            cutoff=4.5,
            target_chain=partner_chain,
            mutable_chain=mutable_chain,
            res_range=s4_range,
        )
        if (
            not is_decoy_n523
            and not is_apo
            and partner_chain != mutable_chain
            and (s4_range is None or _range_fits(s4_range))
        )
        else 0
    )
    ctld_res_range = cfg.get("ctld_res_range")
    arm2_ctld_contacts = (
        count_arm2_ctld_contacts(
            pred.complex_coords,
            ctld_res_range=ctld_res_range,
            target_chain=partner_chain,
            binder_chain=mutable_chain,
            cutoff=4.5,
        )
        if (
            not is_decoy_n523
            and not is_apo
            and ctld_res_range is not None
            and partner_chain != mutable_chain
            and _range_fits(ctld_res_range)
        )
        else 0
    )

    ref_gly_rg = compute_glycan_rg(ref_cx) if (ref_cx is not None and ref_cx.glycan_chains) else None
    stereo_info = evaluate_glyco_stereo(
        pred.complex_coords,
        anchor_res_1based=anchor_res_1based,
        expected_n_sugars=expected_n_sugars,
        target_chain=partner_chain,
        mutable_chain=mutable_chain,
        raw_af3_mode=bool(cfg.get("glyco_stereo_raw_af3", True)),
        ref_glycan_rg=ref_gly_rg if (ref_gly_rg and ref_gly_rg > 0.0) else None,
        clash_cutoff=float(cfg.get("glyco_clash_cutoff", 2.20)),
        severe_clash_cutoff=float(cfg.get("glyco_severe_clash_cutoff", 1.85)),
        min_clash_hard_cutoff=float(cfg.get("glyco_min_clash_hard_cutoff", 1.50)),
        hard_clash_185_min_count=int(cfg.get("glyco_hard_clash_185_min_count", 2)),
        hard_clash_220_min_count=int(cfg.get("glyco_hard_clash_220_min_count", 6)),
        max_inter_sugar_bond=float(cfg.get("glyco_max_inter_sugar_bond", 2.20)),
        min_rg_ratio=float(cfg.get("glyco_min_rg_ratio", 0.60)),
        contact_anomer_cutoff=float(cfg.get("glyco_contact_anomer_cutoff", 4.5)),
    )
    glyco_stereo_ok = int(stereo_info["glyco_stereo_ok"])

    # Phase 2 Fix 3 & Phase 3 Fix 5: Glycan pocket burial (top2_nonroot vs sub_epitope) & buried unsatisfied sugar -OH
    if glycan_cids and not is_apo:
        burial_info = compute_glycan_burial_and_unsat_oh(
            pred.complex_coords,
            mutable_chain=mutable_chain,
            target_chain=partner_chain,
            target_glycan_chains=explicit_sub,
            anchor_res_1based=anchor_res_1based,
            hbond_cutoff=hb_cut,
        )
    else:
        burial_info = {
            "f_bur_gly": 0.0,
            "f_bur_subepitope": 0.0,
            "top2_contacted_f_bur_gly": 0.0,
            "top2_buried_sugars": [],
            "buried_unsat_oh": 0,
            "glycan_sasa_apo": 0.0,
            "glycan_sasa_holo": 0.0,
            "glycan_sasa_buried": 0.0,
        }
    burial_mode = str(cfg.get("burial_mode", "sub_epitope")).strip().lower()
    active_f_bur_gly = (
        float(burial_info["top2_contacted_f_bur_gly"])
        if burial_mode == "top2_nonroot"
        else float(burial_info["f_bur_subepitope"])
    )

    # Phase 2 Fix 4: Secondary structure & rigidity guard
    m_chain_obj = pred.complex_coords.all_chains.get(mutable_chain, pred.complex_coords.binder)
    ss_info = compute_ss_rigidity_metrics(m_chain_obj)

    align_res_range = cfg.get("align_res_range")
    if is_decoy_n523 or is_apo or ref_cx is None:
        rmsd_core = 0.0
    else:
        eff_align_range = (
            align_res_range
            if (align_res_range is not None and _range_fits(align_res_range))
            else None
        )
        rmsd_core = compute_core_ca_rmsd(
            pred.complex_coords,
            ref_cx,
            core_positions=core_positions,
            mutable_chain=mutable_chain,
            align_chain=partner_chain,
            align_res_range=eff_align_range,
        )
    if math.isnan(rmsd_core):
        rmsd_core = 0.0

    rg_ratio = compute_rg_ratio(m_chain_obj)
    b_seq_obs = "".join(AA3_TO_1.get(rn, "X") for rn in m_chain_obj.resnames)
    n_forbidden_obs = (cp_count(b_seq_obs) + sequon_count(b_seq_obs)) if b_seq_obs else 0
    contact_score = compute_contact_score(pred.complex_coords, mutable_chain=mutable_chain)
    if ctld_ref is not None and not is_decoy_n523 and not is_apo:
        clashes = compute_ctld_clashes(
            pred.complex_coords,
            ctld_ref,
            target_chain=partner_chain,
            binder_chain=mutable_chain,
            hv_cutoff=float(cfg.get("ctld_hv_cutoff", 2.5)),
            ca_cutoff=float(cfg.get("ctld_ca_cutoff", 3.8)),
            pred_s4_range=cfg.get("ctld_pred_s4_range"),
        )
    else:
        clashes = {
            "ctld_hv25": 0,
            "ctld_ca38": 0,
            "ctld_hv_buf": 0,
            "ctld_ca_buf": 0,
            "intact_clash_ok": 1,
        }

    # Phase 2 Fix 6: CPU < 5 ms whole-enzyme full_bare steric exclusion map
    if full_bare_steric_map is not None and not is_decoy_n523 and not is_apo:
        fb_clashes = compute_full_bare_steric_clashes(
            pred.complex_coords,
            full_bare_steric_map,
            pred_s4_range=cfg.get("full_bare_pred_s4_range"),
            cutoff=float(cfg.get("full_bare_clash_cutoff", 3.0)),
            target_chain=partner_chain,
            binder_chain=mutable_chain,
        )
    else:
        fb_clashes = {
            "full_bare_clash_atoms": 0,
            "full_bare_min_dist": 99.9,
            "full_bare_clash_ok": 1,
        }

    sol_metrics: dict[str, float] = {}
    need_sol = (
        bool(cfg.get("solubility_log"))
        or "solubility" in str(cfg.get("losses") or "")
        or "solubility" in str(state_spec.get("losses") or "")
        or (is_apo and (bool(cfg.get("include_apo")) or float(cfg.get("w_apo_solubility", 0.0)) > 0.0))
    )
    if need_sol:
        from .solubility import solubility_metrics

        sol_chains = [
            (c, pred.complex_coords.all_chains[c]) for c in (mut_chains or [mutable_chain]) if c in pred.complex_coords.all_chains
        ]
        sol_metrics = solubility_metrics(sol_chains, AA3_TO_1, cfg, pred.complex_coords.all_chains)

    polar_metrics: dict[str, Any] = {
        "delta_e_polar_gly": 0.0,
        "fa_rep_if_gly": 0.0,
        "d_hbond_sc": 0.0,
        "d_hbond_bb_sc": 0.0,
        "d_fa_elec": 0.0,
        "n_buns_gly_oh": 0,
        "n_buried_polar_gly": 0,
        "n_buns_prot_pocket": 0,
        "n_buried_polar_prot_pocket": 0,
        "bsa_prot_A2": 0.0,
    }
    if (
        bool(cfg.get("deep_polar_de_enabled", False))
        and not is_apo
        and not is_decoy_n523
        and len(pred.complex_coords.glycan_chains) > 0
        and not bool(stereo_info["stereo_hard_fail"])
    ):
        from .polar_energy import (
            compute_binder_target_bsa,
            compute_glycan_polar_interface_energy,
            count_buns_gly_oh,
            count_buns_prot_pocket,
        )

        buns_res = count_buns_gly_oh(
            pred.complex_coords,
            binder_chain=mutable_chain,
            target_chain=partner_chain,
        )
        buns_prot_res = count_buns_prot_pocket(
            pred.complex_coords,
            binder_chain=mutable_chain,
            target_chain=partner_chain,
            pocket_cutoff_A=float(cfg.get("buns_prot_pocket_cutoff_A", 5.0)),
        )
        bsa_prot = compute_binder_target_bsa(
            pred.complex_coords,
            target_chain=partner_chain,
            binder_chain=mutable_chain,
        )
        polar_metrics["n_buns_gly_oh"] = int(buns_res["n_buns_gly_oh"])
        polar_metrics["n_buried_polar_gly"] = int(buns_res["n_buried_polar_gly"])
        polar_metrics["n_buns_prot_pocket"] = int(buns_prot_res["n_buns_prot_pocket"])
        polar_metrics["n_buried_polar_prot_pocket"] = int(buns_prot_res["n_buried_polar_prot_pocket"])
        polar_metrics["bsa_prot_A2"] = float(bsa_prot)
        buns_details_cache = buns_res.get("buns_details", [])
    else:
        buns_details_cache = None

    w11_59_metrics: dict[str, Any] = {
        "w11_59_gal_chains": [],
        "w11_59_per_gal": {},
        "w11_59_n_gals_pass": 0,
        "w11_59_n_gals_chpi_42A": 0,
        "w11_59_n_gals_o4_ge2_32A": 0,
        "w11_59_o4_hbonds_total": 0,
        "w11_59_buried_oh_gal_total": 0,
        "w11_59_core_fuc_c45": 0,
        "w11_59_stem_c45": 0,
        "w11_59_twin_lm_pass": False,
        "w11_59_gal_pair_dist_A": None,
        "w11_59_pair_dist_err_A": 0.0,
    }
    if (
        bool(cfg.get("w11_59_enabled", False))
        and not is_apo
        and not is_decoy_n523
        and len(pred.complex_coords.glycan_chains) > 0
    ):
        w11_59_metrics = compute_w11_59_per_gal_metrics(
            pred.complex_coords,
            mutable_chain=mutable_chain,
            target_chain=partner_chain,
            target_gal_chains=cfg.get("w11_59_gal_chains"),
            stem_chains=cfg.get("w11_59_stem_chains") or ("C", "D", "E", "F", "G", "H"),
            ch_pi_max_dist=float(cfg.get("w11_59_ch_pi_max_dist", 4.8)),
            o4_hbond_max_dist=float(cfg.get("w11_59_o4_hbond_max_dist", 3.2)),
            buns_details=buns_details_cache,
            target_gal_pair_dist_A=cfg.get("w11_59_target_gal_pair_dist_A"),
            pair_dist_tol_A=float(cfg.get("w11_59_pair_dist_tol_A", 3.5)),
        )

        # Skip Rosetta score_jd2 when w_polar_gly_energy <= 0.0 (e.g. Colab AF3H without Rosetta binary)
        if float(cfg.get("w_polar_gly_energy", 0.80)) > 0.0:
            pol_res = compute_glycan_polar_interface_energy(
                pred.complex_coords,
                binder_chain=mutable_chain,
                rosetta_bin=str(cfg.get("polar_energy_rosetta_bin") or ""),
                fail_loud_on_zero_glycan=bool(cfg.get("polar_energy_fail_loud", True)),
            )
            polar_metrics["delta_e_polar_gly"] = float(pol_res["delta_e_polar_gly"])
            polar_metrics["fa_rep_if_gly"] = float(pol_res["fa_rep_if_gly"])
            polar_metrics["d_hbond_sc"] = float(pol_res["d_hbond_sc"])
            polar_metrics["d_hbond_bb_sc"] = float(pol_res["d_hbond_bb_sc"])
            polar_metrics["d_fa_elec"] = float(pol_res["d_fa_elec"])

    return {
        **sol_metrics,
        **polar_metrics,
        **w11_59_metrics,
        "plddt": float(plddt_val),
        "binder_plddt": float(plddt_val),
        "ptm": float(ptm_val),
        "iptm": float(iptm_val),
        "protein_iptm": float(protein_iptm),
        "glycan_iptm": float(glycan_iptm),
        "glycan_iptm_max": float(glycan_iptm_max),
        "glycan_iptm_mean": float(glycan_iptm_mean),
        "glycan_iptm_sub_mean": float(glycan_iptm_sub_mean),
        "pae_mean": float(pae_mean),
        "ipae_mean": float(ipae_mean),
        "ipsae_min": float(ipsae_res["ipsae_min"]),
        "ipsae_max": float(ipsae_res["ipsae_max"]),
        "ipsae_glycan_min": float(ipsae_res["ipsae_glycan_min"]),
        "hbonds_glycan": int(hbonds_glycan),
        "glycan_contacts_45": int(contacts_glycan),
        "nonstem_sugars_hit": int(nonstem_sugars_hit),
        "ch_pi_contacts": int(ch_pi_contacts),
        "glyco_stereo_ok": int(glyco_stereo_ok),
        "core_contacted_stereo_ok": int(stereo_info["core_contacted_stereo_ok"]),
        "all_sugars_anomer_ok": int(stereo_info["all_sugars_anomer_ok"]),
        "stereo_hard_fail": bool(stereo_info["stereo_hard_fail"]),
        "stereo_hard_fail_reasons": list(stereo_info["stereo_hard_fail_reasons"]),
        "binder_sugar_clash_22a": int(stereo_info["binder_sugar_clash_22a"]),
        "binder_sugar_clash_185a": int(stereo_info["binder_sugar_clash_185a"]),
        "min_binder_sugar_dist": float(stereo_info["min_binder_sugar_dist"]),
        "peripheral_anomer_flips": int(stereo_info["peripheral_anomer_flips"]),
        "peripheral_anomer_flip_chains": list(stereo_info["peripheral_anomer_flip_chains"]),
        "max_inter_sugar_bond": float(stereo_info["max_inter_sugar_bond"]),
        "glycan_rg": float(stereo_info["glycan_rg"]),
        "glycan_rg_ratio": float(stereo_info["glycan_rg_ratio"]),
        "f_bur_gly": float(active_f_bur_gly),
        "f_bur_subepitope": float(burial_info["f_bur_subepitope"]),
        "top2_contacted_f_bur_gly": float(burial_info["top2_contacted_f_bur_gly"]),
        "top2_buried_sugars": list(burial_info.get("top2_buried_sugars", [])),
        "buried_unsat_oh": int(burial_info["buried_unsat_oh"]),
        "glycan_sasa_apo": float(burial_info["glycan_sasa_apo"]),
        "glycan_sasa_holo": float(burial_info["glycan_sasa_holo"]),
        "ss_n_res": int(ss_info["n_res"]),
        "ss_frac": float(ss_info["ss_frac"]),
        "n_ss_segments": int(ss_info["n_ss_segments"]),
        "max_single_helix_frac": float(ss_info["max_single_helix_frac"]),
        "rg_norm": float(ss_info["rg_norm"]),
        "rigidity_ok": int(ss_info["rigidity_ok"]),
        "sushi4_contacts": int(sushi4_contacts),
        "arm2_ctld_contacts": int(arm2_ctld_contacts),
        "n_forbidden_aa": int(n_forbidden_obs),
        "rmsd_core": float(rmsd_core),
        "rg_ratio": float(rg_ratio),
        "contact_score": float(contact_score),
        "ranking_score": float(pred.summary.get("ranking_score") or 0.0),
        "ctld_hv25": int(clashes["ctld_hv25"]),
        "ctld_ca38": int(clashes["ctld_ca38"]),
        "ctld_hv_buf": int(clashes["ctld_hv_buf"]),
        "ctld_ca_buf": int(clashes["ctld_ca_buf"]),
        "intact_clash_ok": int(clashes["intact_clash_ok"]),
        "full_bare_clash_atoms": int(fb_clashes["full_bare_clash_atoms"]),
        "full_bare_min_dist": float(fb_clashes["full_bare_min_dist"]),
        "full_bare_clash_ok": int(fb_clashes["full_bare_clash_ok"]),
    }


def evaluate_multistate(
    state_specs: Sequence[Mapping[str, Any]],
    preds_by_state: Mapping[str, Any],
    ref_cxs: Mapping[str, ComplexCoords] | None,
    core_positions: Sequence[int] | None,
    cfg: Mapping[str, Any],
    *,
    ctld_ref: CTLDClashRef | None = None,
    full_bare_steric_map: FullBareStericMap | None = None,
    protomer_seqs: Mapping[str, str] | None = None,
    precomputed_state_ctx: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate all states and registered losses (per-state + multistate plugins), returning global loss & J."""
    n_forb_override: int | None = None
    if protomer_seqs is not None:
        n_forb_override = sum(cp_count(s) + sequon_count(s) for s in protomer_seqs.values())

    state_ctx: dict[str, dict[str, Any]] = {}
    for spec in state_specs:
        sname = str(spec["name"])
        if precomputed_state_ctx is not None and sname in precomputed_state_ctx:
            ctx = dict(precomputed_state_ctx[sname])
        else:
            ref_cx = ref_cxs.get(sname) if ref_cxs else None
            ctx = extract_state_context(
                spec,
                preds_by_state[sname],
                ref_cx,
                core_positions,
                cfg,
                ctld_ref=ctld_ref,
                full_bare_steric_map=full_bare_steric_map,
            )
        if n_forb_override is not None:
            ctx["n_forbidden_aa"] = int(n_forb_override)
        state_ctx[sname] = ctx

    # Cross-state apo vs holo CA RMSD whenever apo & glyco predictions are both available
    if "apo" in state_ctx and "apo" in preds_by_state:
        holo_pred = preds_by_state.get("glyco") or preds_by_state.get(str(state_specs[0]["name"]))
        if holo_pred is not None and holo_pred is not preds_by_state["apo"]:
            apo_spec = next((s for s in state_specs if str(s["name"]) == "apo"), None)
            holo_spec = next(
                (s for s in state_specs if str(s["name"]) in ("glyco", str(state_specs[0]["name"]))),
                state_specs[0],
            )
            apo_mut = [
                c["id"] for c in (apo_spec.get("chains") or []) if c.get("type", "protein") == "protein" and c.get("mutable")
            ] if apo_spec else ["A"]
            holo_mut = [
                c["id"] for c in (holo_spec.get("chains") or []) if c.get("type", "protein") == "protein" and c.get("mutable")
            ]
            a_rmsd = compute_apo_vs_holo_ca_rmsd(
                preds_by_state["apo"].complex_coords,
                holo_pred.complex_coords,
                apo_chain=apo_mut[0] if apo_mut else "A",
                holo_chain=holo_mut[0] if holo_mut else "B",
            )
            if not math.isnan(a_rmsd):
                state_ctx["apo"]["apo_vs_holo_ca_rmsd"] = float(a_rmsd)
            else:
                state_ctx["apo"].setdefault("apo_vs_holo_ca_rmsd", 0.0)
            sc_rmsd_A, n_pocket_res = compute_apo_vs_holo_pocket_sc_rmsd(
                preds_by_state["apo"].complex_coords,
                holo_pred.complex_coords,
                apo_chain=apo_mut[0] if apo_mut else "A",
                holo_chain=holo_mut[0] if holo_mut else "B",
                pocket_cutoff_A=float(cfg.get("apo_holo_pocket_cutoff_A", 5.0)),
            )
            state_ctx["apo"]["apo_holo_pocket_sc_rmsd_A"] = float(sc_rmsd_A)
            state_ctx["apo"]["n_apo_holo_pocket_res"] = int(n_pocket_res)
    elif "apo" in state_ctx:
        state_ctx["apo"].setdefault("apo_vs_holo_ca_rmsd", 0.0)
        state_ctx["apo"].setdefault("apo_holo_pocket_sc_rmsd_A", 0.0)
        state_ctx["apo"].setdefault("n_apo_holo_pocket_res", 0)

    loss_spec = parse_loss_spec(cfg.get("losses"), cfg.get("loss_weights"))
    ms_terms = [(n, w) for n, w in loss_spec if n in MULTISTATE_LOSS_REGISTRY]
    ps_terms = [(n, w) for n, w in loss_spec if n in LOSS_REGISTRY]

    total_loss = 0.0
    extras: dict[str, Any] = {}

    if ms_terms:
        w_sum = sum(abs(w) for _, w in ms_terms) or 1.0
        for name, w in ms_terms:
            val, term_extras = MULTISTATE_LOSS_REGISTRY[name](state_ctx, cfg)
            total_loss += (w / w_sum) * float(val) if len(ms_terms) > 1 else w * float(val)
            extras.update(term_extras)

    if ps_terms:
        if ms_terms:
            pos_specs = [s for s in state_specs if float(s.get("weight", 1.0)) > 0.0]
            if not pos_specs:
                pos_specs = [state_specs[0]]
            pos_w_sum = sum(float(s.get("weight", 1.0)) for s in pos_specs) or 1.0
            ps_total = 0.0
            for spec in pos_specs:
                sname = str(spec["name"])
                sw = float(spec.get("weight", 1.0))
                ctx = state_ctx[sname]
                st_terms = parse_loss_spec(spec["losses"], spec.get("loss_weights")) if spec.get("losses") else ps_terms
                raw_state_loss = sum(w * LOSS_REGISTRY[n](ctx) for n, w in st_terms)
                ctx["loss"] = float(raw_state_loss)
                ps_total += (sw / pos_w_sum) * raw_state_loss
            total_loss += ps_total
        else:
            st_w_sum = sum(abs(float(s.get("weight", 1.0))) for s in state_specs) or 1.0
            ps_total = 0.0
            used_ps_names: set[str] = {n for n, _ in ps_terms}
            for spec in state_specs:
                sname = str(spec["name"])
                sw = float(spec.get("weight", 1.0))
                if sw == 0.0:
                    continue
                ctx = state_ctx[sname]
                st_terms = parse_loss_spec(spec["losses"], spec.get("loss_weights")) if spec.get("losses") else ps_terms
                used_ps_names.update(n for n, _ in st_terms)
                st_w_norm = sum(w for _, w in st_terms) or 1.0
                raw_state_loss = sum(w * LOSS_REGISTRY[n](ctx) for n, w in st_terms) / st_w_norm
                ctx["loss"] = float(raw_state_loss)
                ps_total += (sw / st_w_sum) * raw_state_loss
            total_loss = ps_total
            ctld_w = float(cfg.get("ctld_clash_weight", 0.0))
            if ctld_w > 0.0 and "ctld_clash" not in used_ps_names:
                primary_ctx = state_ctx.get("glyco") or state_ctx[str(state_specs[0]["name"])]
                total_loss += ctld_w * (
                    float(primary_ctx.get("ctld_hv_buf", primary_ctx["ctld_hv25"]))
                    + 0.5 * float(primary_ctx.get("ctld_ca_buf", primary_ctx["ctld_ca38"]))
                )

    primary_ctx = state_ctx.get("glyco") or state_ctx[str(state_specs[0]["name"])]
    if bool(cfg.get("hard_reject_stereo_hack", False)) and bool(primary_ctx.get("stereo_hard_fail", False)):
        hard_loss = float(cfg.get("glyco_hard_fail_loss", 1e6))
        total_loss = hard_loss
        extras["J"] = -hard_loss

    if "ctld_hv25" not in extras:
        extras["ctld_hv25"] = int(primary_ctx["ctld_hv25"])
        extras["ctld_ca38"] = int(primary_ctx["ctld_ca38"])
        extras["ctld_hv_buf"] = int(primary_ctx.get("ctld_hv_buf", primary_ctx["ctld_hv25"]))
        extras["ctld_ca_buf"] = int(primary_ctx.get("ctld_ca_buf", primary_ctx["ctld_ca38"]))
        extras["intact_clash_ok"] = int(primary_ctx["intact_clash_ok"])
    for m_k in (
        "protein_iptm",
        "glycan_iptm",
        "glycan_iptm_mean",
        "glycan_iptm_sub_mean",
        "ipsae_glycan_min",
        "nonstem_sugars_hit",
        "ch_pi_contacts",
        "binder_plddt",
        "glyco_stereo_ok",
        "stereo_hard_fail",
        "binder_sugar_clash_22a",
        "max_inter_sugar_bond",
        "glycan_rg_ratio",
        "f_bur_gly",
        "buried_unsat_oh",
        "n_buns_gly_oh",
        "n_buns_prot_pocket",
        "n_buried_polar_prot_pocket",
        "ss_frac",
        "n_ss_segments",
        "max_single_helix_frac",
        "rg_norm",
        "rigidity_ok",
        "full_bare_clash_atoms",
        "full_bare_clash_ok",
        "rg_ratio",
        "sushi4_contacts",
        "arm2_ctld_contacts",
        "n_forbidden_aa",
        "w11_59_n_gals_pass",
        "w11_59_n_gals_chpi_42A",
        "w11_59_n_gals_o4_ge2_32A",
        "w11_59_o4_hbonds_total",
        "w11_59_buried_oh_gal_total",
        "w11_59_core_fuc_c45",
        "w11_59_stem_c45",
        "w11_59_twin_lm_pass",
        "w11_59_gal_pair_dist_A",
        "w11_59_pair_dist_err_A",
    ):
        extras.setdefault(m_k, primary_ctx.get(m_k))

    j_val = float(extras["J"]) if "J" in extras else float(-total_loss)
    return {
        "loss": float(total_loss),
        "J": float(j_val),
        "states": state_ctx,
        **extras,
    }


def score_two_state(
    glyco_pred: Any,
    bare_pred: Any,
    ref_cx: ComplexCoords | None,
    core_positions: Sequence[int] | None,
    cfg: Mapping[str, Any],
    *,
    ctld_ref: CTLDClashRef | None = None,
) -> dict[str, Any]:
    """Convenience wrapper for paired (glyco, bare) evaluation via the registered `glyco_delta` plugin."""
    specs = [
        {
            "name": "glyco",
            "weight": 1.0,
            "chains": [
                {"type": "protein", "id": "A", "mutable": False},
                {"type": "protein", "id": "B", "mutable": True},
            ],
        },
        {
            "name": "bare",
            "weight": -1.0,
            "chains": [
                {"type": "protein", "id": "A", "mutable": False},
                {"type": "protein", "id": "B", "mutable": True},
            ],
        },
    ]
    local_cfg = dict(cfg)
    local_cfg["losses"] = "glyco_delta"
    local_cfg["loss_weights"] = "1.0"
    return evaluate_multistate(
        specs,
        {"glyco": glyco_pred, "bare": bare_pred},
        {"glyco": ref_cx} if ref_cx is not None else {},
        core_positions,
        local_cfg,
        ctld_ref=ctld_ref,
    )
