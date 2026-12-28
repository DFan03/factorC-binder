"""Interface metrics, Dunbrack/Overath ipSAE_min, glycan interface metrics, and hard gates (numpy only).
ipSAE follows Dunbrack's ipsae.py (d0res variant, PAE cutoff, max over residues, per direction)."""
from __future__ import annotations

import numpy as np

from .structure import BACKBONE, SUGAR_RESNAMES, Complex, StateStructure


def d0_array(L):
    """Dunbrack ipsae.py calc_d0_array (protein): d0 = max(1.0, 1.24*(max(L,26)-15)^(1/3) - 1.8)."""
    L = np.maximum(26.0, np.asarray(L, dtype=float))
    return np.maximum(1.0, 1.24 * (L - 15.0) ** (1.0 / 3.0) - 1.8)


def d0_protein(n_valid: int) -> float:
    """Exact Dunbrack/Overath protein d0 matching n624_glyco_bench._d0_protein (max(L, 27))."""
    return max(1.0, 1.24 * (max(int(n_valid), 27) - 15) ** (1.0 / 3.0) - 1.8)


def d0_glycan(n_valid: int) -> float:
    """Fixed ligand-style d0 (2.0 A) so per-heavy-atom glycan tokens never inflate d0."""
    return 2.0


def ipsae_direction(pae_block, cutoff=10.0):
    """pae_block[i, j]: error of scored residue j (other chain) when aligned on residue i. Returns max over i of
    mean_j(valid) 1/(1+(pae_ij/d0_i)^2), valid = pae < cutoff, d0_i from the number of valid j (ipsae.py 'd0res')."""
    valid = pae_block < cutoff
    n0 = valid.sum(1)
    d0 = d0_array(n0)
    ptm = 1.0 / (1.0 + (pae_block / d0[:, None]) ** 2)
    per_res = np.where(valid.any(1), (ptm * valid).sum(1) / np.maximum(n0, 1), 0.0)
    return float(per_res.max()) if len(per_res) else 0.0


def ipsae(pae, n_target, cutoff=10.0):
    """pae: [N, N] with target tokens first. Returns dict(ipsae = max of both directions, ipsae_bt = binder rows aligned,
    ipsae_tb = target rows aligned, ipsae_min = min of both directions)."""
    tb = ipsae_direction(pae[:n_target, n_target:], cutoff)
    bt = ipsae_direction(pae[n_target:, :n_target], cutoff)
    return {"ipsae": max(tb, bt), "ipsae_min": min(tb, bt), "ipsae_bt": bt, "ipsae_tb": tb}


def directed_ipsae_idx(pae, src_idx, dst_idx, cutoff=10.0, ligand_d0=False):
    """Exact Overath/Dunbrack directed ipSAE between arbitrary token index lists."""
    src = list(src_idx)
    dst = list(dst_idx)
    if not src or not dst:
        return 0.0
    sub = np.asarray(pae, dtype=float)[np.ix_(src, dst)]
    valid = sub < cutoff
    n0 = valid.sum(1)
    if ligand_d0:
        d0 = np.full(len(src), 2.0, dtype=float)
    else:
        L = np.maximum(27.0, n0.astype(float))
        d0 = np.maximum(1.0, 1.24 * (L - 15.0) ** (1.0 / 3.0) - 1.8)
    ptm = 1.0 / (1.0 + (sub / d0[:, None]) ** 2)
    per_res = np.where(valid.any(1), (ptm * valid).sum(1) / np.maximum(n0, 1), 0.0)
    return float(per_res.max()) if len(per_res) else 0.0


def compute_glyco_ipsae(pae, binder_idx, target_idx, glycan_idx=(), cutoff=10.0):
    """Compute exact Overath ipSAE_min for glyco (binder vs target+glycan) and glycan-only (d0=2.0)."""
    b_idx = [int(i) for i in binder_idx]
    t_idx = [int(i) for i in target_idx]
    g_idx = [int(i) for i in glycan_idx]
    tg_idx = t_idx + g_idx

    tot_bg = directed_ipsae_idx(pae, b_idx, tg_idx, cutoff=cutoff, ligand_d0=False)
    tot_gb = directed_ipsae_idx(pae, tg_idx, b_idx, cutoff=cutoff, ligand_d0=False)
    gly_bg = directed_ipsae_idx(pae, b_idx, g_idx, cutoff=cutoff, ligand_d0=True)
    gly_gb = directed_ipsae_idx(pae, g_idx, b_idx, cutoff=cutoff, ligand_d0=True)

    tot_min = min(tot_bg, tot_gb) if (b_idx and tg_idx) else 0.0
    tot_max = max(tot_bg, tot_gb) if (b_idx and tg_idx) else 0.0
    gly_min = min(gly_bg, gly_gb) if (b_idx and g_idx) else 0.0
    gly_max = max(gly_bg, gly_gb) if (b_idx and g_idx) else 0.0
    return {
        "glyco_ipSAE_total": float(tot_min),
        "glyco_ipSAE_total_max": float(tot_max),
        "glyco_ipSAE_glycan": float(gly_min),
        "glyco_ipSAE_glycan_max": float(gly_max),
        "ipsae_min": float(tot_min),
        "ipsae_max": float(tot_max),
        "ipsae_bt": float(tot_bg),
        "ipsae_tb": float(tot_gb),
    }


def interface_pae(pae, n_target):
    """Mean of the two inter-chain PAE blocks (Angstrom), as in score_af3.py."""
    return float(0.5 * (pae[:n_target, n_target:].mean() + pae[n_target:, :n_target].mean()))


def interface_pae_idx(pae, idx_a, idx_b):
    """Mean inter-chain PAE between arbitrary token index sets."""
    if not len(idx_a) or not len(idx_b):
        return 0.0
    p = np.asarray(pae, dtype=float)
    ab = p[np.ix_(idx_a, idx_b)].mean()
    ba = p[np.ix_(idx_b, idx_a)].mean()
    return float(0.5 * (ab + ba))


def _res_min_dist(a_xyz, a_res, n_a, b_xyz, b_res, n_b):
    """[n_a, n_b] minimum heavy-atom distance between residues."""
    if n_a == 0 or n_b == 0 or len(a_xyz) == 0 or len(b_xyz) == 0:
        return np.full((n_a, n_b), np.inf)
    d = np.sqrt(((a_xyz[:, None, :] - b_xyz[None, :, :]) ** 2).sum(-1))
    m = np.full((n_a, d.shape[1]), np.inf)
    np.minimum.at(m, a_res, d)
    out = np.full((n_a, n_b), np.inf)
    np.minimum.at(out.T, b_res, m.T)
    return out


def residue_distance_matrix(cx):
    return _res_min_dist(cx.target.xyz, cx.target.atom_res, cx.target.n_res, cx.binder.xyz, cx.binder.atom_res, cx.binder.n_res)


def interface_positions(cx, dist=6.0):
    """0-based binder residue indices with any heavy atom within `dist` of any target heavy atom."""
    return np.where(residue_distance_matrix(cx).min(0) <= dist)[0]


def interface_positions_multi(st: StateStructure, binder_chain="B", partner_chains=None, dist=6.0):
    """0-based binder residue indices with any heavy atom within `dist` A of any partner chain (target OR glycan)."""
    if binder_chain not in st.chains:
        return np.array([], dtype=int)
    b = st.chains[binder_chain]
    partners = [c for c in (partner_chains or st.chain_order) if c != binder_chain and c in st.chains]
    if not partners or b.n_res == 0 or len(b.xyz) == 0:
        return np.array([], dtype=int)
    p_xyz = np.concatenate([st.chains[c].xyz for c in partners if len(st.chains[c].xyz)], axis=0)
    if len(p_xyz) == 0:
        return np.array([], dtype=int)
    d = np.sqrt(((p_xyz[:, None, :] - b.xyz[None, :, :]) ** 2).sum(-1)).min(0)
    res_min = np.full(b.n_res, np.inf)
    np.minimum.at(res_min, b.atom_res, d)
    return np.where(res_min <= dist)[0]


def n624_gate(cx, site_index, site_resname="ASN", contact_dist=4.5, cb_dist=8.0, min_binder_res=2):
    """Hard gate evaluated on every prediction.
    (a) contact: minimum heavy-atom distance between the N624 side chain (all non-backbone heavy atoms) and any binder heavy atom
        must be <= contact_dist.
    (b) interface membership: N624 must belong to the interface, defined as >= min_binder_res binder residues with CB (CA for Gly)
        within cb_dist of the N624 CB (as in scripts/design/pre_mpnn_gate.py).
    Returns dict with the numbers and booleans."""
    t = cx.target
    assert t.resnames[site_index] == site_resname, f"target residue {site_index} is {t.resnames[site_index]}, expected {site_resname}"
    sc = t.sidechain_xyz(site_index)
    if len(sc) == 0:
        sc = t.xyz[t._idx[site_index]]
    d = np.sqrt(((sc[:, None, :] - cx.binder.xyz[None, :, :]) ** 2).sum(-1))
    dmin = float(d.min())
    cb_site = t.cb()[site_index]
    d_cb = np.sqrt(((cx.binder.cb() - cb_site) ** 2).sum(-1))
    n_cb = int((d_cb <= cb_dist).sum())
    gate_a, gate_b = dmin <= contact_dist, n_cb >= min_binder_res
    return {"n624_dmin": dmin, "n624_n_cb": n_cb, "gate_contact": bool(gate_a), "gate_interface": bool(gate_b),
            "gate_pass": bool(gate_a and gate_b)}


def i_con(cx, cutoff=14.0, k=10):
    """Hard-coordinate analogue of ColabDesign's interface-contact loss: for each binder residue the CB-CB distance to the nearest
    target residue; mean of the k smallest, clipped at cutoff, divided by cutoff (0 = best, 1 = no contacts)."""
    d = np.sqrt(((cx.binder.cb()[:, None, :] - cx.target.cb()[None, :, :]) ** 2).sum(-1)).min(1)
    return float(np.minimum(np.sort(d)[:k], cutoff).mean() / cutoff)


def intra_proxy(cx_or_chain):
    """Crude intra-binder sanity proxy (NOT an energy): radius-of-gyration excess over a compact globule (2.2*N^0.38) and
    heavy-atom clashes (< 2.2 A, sequence separation >= 2). Returns (rg_ratio, clashes_per_residue)."""
    b = cx_or_chain.binder if hasattr(cx_or_chain, "binder") else cx_or_chain
    if b.n_res == 0 or len(b.xyz) == 0:
        return 1.0, 0.0
    ca = b.ca()
    rg = float(np.sqrt(((ca - ca.mean(0)) ** 2).sum(1).mean()))
    ratio = rg / (2.2 * max(1, b.n_res) ** 0.38)
    d = np.sqrt(((b.xyz[:, None, :] - b.xyz[None, :, :]) ** 2).sum(-1))
    sep = np.abs(b.atom_res[:, None] - b.atom_res[None, :])
    clashes = int(((d < 2.2) & (sep >= 2)).sum() // 2)
    return ratio, clashes / max(1, b.n_res)


def kabsch_rmsd(coords_pred, coords_ref, eval_pred=None, eval_ref=None):
    """Superpose `coords_pred` onto `coords_ref` via Kabsch SVD and return RMSD on eval coords (or aligned coords)."""
    P = np.asarray(coords_pred, dtype=float)
    Q = np.asarray(coords_ref, dtype=float)
    if len(P) < 3 or len(P) != len(Q):
        return 0.0
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(U @ Vt)))])
    R = U @ D @ Vt
    EP = P if eval_pred is None else np.asarray(eval_pred, dtype=float)
    EQ = Q if eval_ref is None else np.asarray(eval_ref, dtype=float)
    if len(EP) == 0 or len(EP) != len(EQ):
        return 0.0
    aligned = (EP - pc) @ R + qc
    return float(np.sqrt(np.mean(np.sum((aligned - EQ) ** 2, axis=1))))


def compute_core_ca_rmsd(pred_struct: StateStructure, ref_struct: StateStructure | None,
                         core_positions_0based=None, target_chain="A", binder_chain="B"):
    """Compute CA RMSD of the frozen binder core (or full binder) against `ref_struct`."""
    if ref_struct is None or binder_chain not in pred_struct.chains or binder_chain not in ref_struct.chains:
        return 0.0
    pb = pred_struct.chains[binder_chain].ca()
    qb = ref_struct.chains[binder_chain].ca()
    if len(pb) == 0 or len(pb) != len(qb):
        return 0.0
    if core_positions_0based is not None and len(core_positions_0based) >= 3:
        idx = np.asarray(sorted(set(int(i) for i in core_positions_0based if 0 <= int(i) < len(pb))), dtype=int)
        if len(idx) >= 3:
            pb_eval, qb_eval = pb[idx], qb[idx]
        else:
            pb_eval, qb_eval = pb, qb
    else:
        pb_eval, qb_eval = pb, qb

    if target_chain and target_chain in pred_struct.chains and target_chain in ref_struct.chains and target_chain != binder_chain:
        pt = pred_struct.chains[target_chain].ca()
        qt = ref_struct.chains[target_chain].ca()
        if len(pt) >= 3 and len(pt) == len(qt):
            return kabsch_rmsd(pt, qt, pb_eval, qb_eval)
    return kabsch_rmsd(pb_eval, qb_eval)


def glycan_interface_metrics(binder_chain, glycan_chain, target_chain=None,
                             contact_dist=4.5, hbond_dist=3.5, clash_dist=2.2):
    """Compute glycan contacts, H-bonds, clash penalty, and Sushi4 rim contacts."""
    if glycan_chain is None or len(glycan_chain.xyz) == 0 or len(binder_chain.xyz) == 0:
        rim_res = 0
        rim_atoms = 0
        if target_chain is not None and len(target_chain.xyz) and len(binder_chain.xyz):
            dt = np.sqrt(((target_chain.xyz[:, None, :] - binder_chain.xyz[None, :, :]) ** 2).sum(-1)).min(1)
            rim_atoms = int((dt <= contact_dist).sum())
            rim_res = len({int(target_chain.atom_res[i]) for i in np.where(dt <= contact_dist)[0]})
        return {
            "glycan_contacts_45": 0,
            "n_sugars_contacted": 0,
            "glycan_hbonds_35": 0,
            "glycan_clash_count": 0,
            "glycan_clash": 0.0,
            "sushi4_rim_residues": rim_res,
            "sushi4_rim_atoms": rim_atoms,
        }

    d_bg = np.sqrt(((binder_chain.xyz[:, None, :] - glycan_chain.xyz[None, :, :]) ** 2).sum(-1))
    glycan_contacts_45 = int((d_bg.min(1) <= contact_dist).sum())
    sugar_min = np.full(glycan_chain.n_res, np.inf)
    np.minimum.at(sugar_min, glycan_chain.atom_res, d_bg.min(0))
    n_sugars_contacted = int((sugar_min <= contact_dist).sum())

    b_pol = np.array([el in ("N", "O") for el in binder_chain.elements], dtype=bool)
    g_pol = np.array([el in ("N", "O") for el in glycan_chain.elements], dtype=bool)
    if b_pol.any() and g_pol.any():
        glycan_hbonds_35 = int((d_bg[np.ix_(b_pol, g_pol)] <= hbond_dist).sum())
    else:
        glycan_hbonds_35 = 0

    clash_pairs = int((d_bg < clash_dist).sum())
    clash_atoms = int((d_bg.min(1) < clash_dist).sum())
    # Smooth penalty normalized per-clash atom (0 when clash-free)
    glycan_clash = float(clash_atoms)

    rim_res = 0
    rim_atoms = 0
    if target_chain is not None and len(target_chain.xyz):
        dt = np.sqrt(((target_chain.xyz[:, None, :] - binder_chain.xyz[None, :, :]) ** 2).sum(-1)).min(1)
        rim_atoms = int((dt <= contact_dist).sum())
        rim_res = len({int(target_chain.atom_res[i]) for i in np.where(dt <= contact_dist)[0]})

    return {
        "glycan_contacts_45": glycan_contacts_45,
        "n_sugars_contacted": n_sugars_contacted,
        "glycan_hbonds_35": glycan_hbonds_35,
        "glycan_clash_count": clash_pairs,
        "glycan_clash": glycan_clash,
        "sushi4_rim_residues": rim_res,
        "sushi4_rim_atoms": rim_atoms,
    }


def extract_chai_iptm(ptm_scores, default_iptm, binder_chain_idx=1, target_chain_idx=0, has_glycan=False):
    """Extract binder-vs-target/glycan ipTM from Chai-1 ptm_scores (mirrors n624_glyco_bench.parse_chai1_scores)."""
    pair = getattr(ptm_scores, "per_chain_pair_iptm", None)
    if pair is None:
        return {"iptm": float(default_iptm), "vs_target_iptm": float(default_iptm), "vs_glycan_iptm": 0.0}
    if hasattr(pair, "detach"):
        pair = pair.detach().cpu().numpy()
    arr = np.asarray(pair, dtype=float)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] <= max(binder_chain_idx, target_chain_idx):
        return {"iptm": float(default_iptm), "vs_target_iptm": float(default_iptm), "vs_glycan_iptm": 0.0}
    vs_target = float(0.5 * (arr[binder_chain_idx, target_chain_idx] + arr[target_chain_idx, binder_chain_idx]))
    vs_gly = []
    if has_glycan:
        for ci in range(arr.shape[0]):
            if ci not in (binder_chain_idx, target_chain_idx):
                vs_gly.append(float(0.5 * (arr[binder_chain_idx, ci] + arr[ci, binder_chain_idx])))
    vs_gly_max = max(vs_gly) if vs_gly else 0.0
    binder_iptm = max([vs_target] + vs_gly) if has_glycan else vs_target
    return {"iptm": float(binder_iptm), "vs_target_iptm": float(vs_target), "vs_glycan_iptm": float(vs_gly_max)}


def sample_terms(cx, pae, plddt_tok, ptm, iptm, cfg):
    """All score terms of one diffusion sample. pae [N,N] (tokens: target then binder), plddt_tok [N] in 0-1."""
    nt = cx.target.n_res
    t = {"plddt": float(np.mean(plddt_tok[nt:])), "plddt_target": float(np.mean(plddt_tok[:nt])), "ptm": float(ptm), "iptm": float(iptm),
         "pae": float(pae.mean()), "ipae": interface_pae(pae, nt), "i_con": i_con(cx, cfg["i_con_cutoff"], cfg["i_con_k"])}
    t.update(ipsae(pae, nt, cfg["ipsae_pae_cutoff"]))
    t["rg_ratio"], t["clash_per_res"] = intra_proxy(cx)
    t.update(n624_gate(cx, cfg["site_index"], cfg["site_resname"], cfg["n624_contact_dist"], cfg["interface_cb_dist"], cfg["n624_min_binder_res"]))
    return t


def state_sample_terms(
    st: StateStructure,
    pae: np.ndarray,
    plddt_tok: np.ndarray,
    ptm: float,
    iptm: float,
    cfg: dict,
    *,
    binder_chain: str = "B",
    target_chain: str | None = "A",
    has_glycan: bool = False,
    core_ref: StateStructure | None = None,
    core_positions_0based=None,
    ptm_scores=None,
):
    """Compute unified score terms for ANY general state (monomer, oligomer, bare complex, glyco complex)."""
    pae_arr = np.asarray(pae, dtype=float)
    plddt_arr = np.asarray(plddt_tok, dtype=float)
    n_tot = len(plddt_arr)

    # Map token ranges per protein chain in chain_order
    # Chai-1 puts 1 token per residue for protein chains, followed by atom tokens for glycan/ligand chains.
    protein_chains = [
        cid for cid in st.chain_order
        if not all(r in SUGAR_RESNAMES for r in st.chains[cid].resnames)
    ]
    if not protein_chains:
        protein_chains = list(st.chain_order)

    if len(protein_chains) == 1:
        b_cid = protein_chains[0]
        t_cid = None
    else:
        b_cid = binder_chain if binder_chain in st.chains else protein_chains[-1]
        t_cid = target_chain if (target_chain and target_chain in st.chains and target_chain != b_cid) else protein_chains[0]

    token_ranges: dict[str, range] = {}
    cursor = 0
    for cid in protein_chains:
        n_res = st.chains[cid].n_res
        hi = min(n_tot, cursor + n_res)
        token_ranges[cid] = range(cursor, hi)
        cursor = hi

    b_idx = list(token_ranges.get(b_cid, range(0, 0)))
    t_idx = list(token_ranges.get(t_cid, range(0, 0))) if t_cid else []
    g_idx = list(range(cursor, n_tot)) if cursor < n_tot else []

    b_chain = st.chains[b_cid]
    t_chain = st.chains[t_cid] if t_cid else None
    g_chain = st.glycan if has_glycan else None

    b_plddt = float(plddt_arr[b_idx].mean()) if b_idx else float(plddt_arr.mean())
    t_plddt = float(plddt_arr[t_idx].mean()) if t_idx else 0.0

    cutoff = float(cfg.get("ipsae_pae_cutoff", 10.0))
    if t_idx:
        b_ci = protein_chains.index(b_cid) if b_cid in protein_chains else 1
        t_ci = protein_chains.index(t_cid) if t_cid in protein_chains else 0
        iptm_info = extract_chai_iptm(ptm_scores, iptm, binder_chain_idx=b_ci, target_chain_idx=t_ci, has_glycan=has_glycan)
        ip_info = compute_glyco_ipsae(pae_arr, b_idx, t_idx, g_idx if has_glycan else (), cutoff=cutoff)
        ipae_val = interface_pae_idx(pae_arr, t_idx + (g_idx if has_glycan else []), b_idx)
        cx = Complex(target=t_chain, binder=b_chain, glycan=g_chain, chains=st.chains)
        icon_val = i_con(cx, cfg.get("i_con_cutoff", 14.0), cfg.get("i_con_k", 10))
        d_mat = residue_distance_matrix(cx)
        contact_cnt = int((d_mat <= 4.5).sum())
    else:
        iptm_info = {"iptm": float(iptm), "vs_target_iptm": float(iptm), "vs_glycan_iptm": 0.0}
        ip_info = {
            "glyco_ipSAE_total": 0.0,
            "glyco_ipSAE_total_max": 0.0,
            "glyco_ipSAE_glycan": 0.0,
            "glyco_ipSAE_glycan_max": 0.0,
            "ipsae_min": 0.0,
            "ipsae_max": 0.0,
            "ipsae_bt": 0.0,
            "ipsae_tb": 0.0,
        }
        ipae_val = 0.0
        icon_val = 0.0
        contact_cnt = 0

    rg_ratio, clash_per_res = intra_proxy(b_chain)
    rmsd_core = compute_core_ca_rmsd(
        st,
        core_ref,
        core_positions_0based=core_positions_0based,
        target_chain=t_cid or "",
        binder_chain=b_cid,
    )
    gly_info = glycan_interface_metrics(
        b_chain,
        g_chain,
        target_chain=t_chain,
        contact_dist=float(cfg.get("n624_contact_dist", 4.5)),
        hbond_dist=3.5,
        clash_dist=float(cfg.get("glycan_clash_dist", 2.2)),
    )

    out = {
        "plddt": b_plddt,
        "plddt_target": t_plddt,
        "ptm": float(ptm),
        "iptm": iptm_info["iptm"],
        "vs_target_iptm": iptm_info["vs_target_iptm"],
        "vs_glycan_iptm": iptm_info["vs_glycan_iptm"],
        "pae": float(pae_arr.mean()),
        "ipae": ipae_val,
        "i_con": icon_val,
        "ipsae": ip_info["ipsae_max"],
        "rg_ratio": rg_ratio,
        "clash_per_res": clash_per_res,
        "rmsd_core": rmsd_core,
        "contact_count": contact_cnt,
        **ip_info,
        **gly_info,
    }

    # Optional N624/site gate if site_index is specified and target chain matches
    site_idx = cfg.get("site_index")
    site_resname = cfg.get("site_resname", "ASN")
    if (
        t_chain is not None
        and site_idx is not None
        and 0 <= int(site_idx) < t_chain.n_res
        and t_chain.resnames[int(site_idx)] == site_resname
    ):
        cx = Complex(target=t_chain, binder=b_chain, glycan=g_chain, chains=st.chains)
        out.update(
            n624_gate(
                cx,
                int(site_idx),
                site_resname,
                float(cfg.get("n624_contact_dist", 4.5)),
                float(cfg.get("interface_cb_dist", 8.0)),
                int(cfg.get("n624_min_binder_res", 2)),
            )
        )
    else:
        out.update({"n624_dmin": 0.0, "n624_n_cb": 0, "gate_contact": True, "gate_interface": True, "gate_pass": True})
    return out
