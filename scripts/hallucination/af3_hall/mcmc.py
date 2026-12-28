"""General multistate simulated-annealing MCMC hallucination & interface evolution engine."""
from __future__ import annotations

import csv
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .config import AA3_TO_1, build_states_from_config
from .solubility import surface_indices
from .predictor import AF3Prediction, AF3Predictor, AF3RunnerProtocol, state_glycan_chain_ids
from .proposals import (
    LigandMPNNBiasedSampler,
    MPNNSampler,
    NonInterfaceMPNNProjector,
    cp_count,
    is_valid_binder_seq,
    mutation_count,
    mutation_string,
    propose_mutant,
    random_sequence,
    sequon_count,
    validate_binder_seq,
)
from .scoring import evaluate_multistate, extract_state_context
from .structure import (
    ComplexCoords,
    CTLDClashRef,
    FullBareStericMap,
    assert_target_cut_scar_clean,
    compute_core_positions,
    compute_interface_mask,
    load_ctld_clash_ref,
    load_full_bare_steric_map,
    load_structure,
)


class Logger:
    """UTC ISO-8601 logger writing to stdout and a persistent log file."""

    def __init__(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.fh = p.open("a", encoding="utf-8", buffering=1)

    def __call__(self, msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
        print(line, flush=True)
        self.fh.write(line + "\n")

    def close(self) -> None:
        self.fh.close()


def _write_json_atomic(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, default=str) + "\n")
        fh.flush()


def temperature(
    step: int,
    t_init: float = 0.05,
    half_life: float = 50.0,
    schedule: str = "exp",
    total_steps: int | None = None,
    t_final: float | None = None,
) -> float:
    """Compute annealing temperature at 1-based `step`."""
    sched = str(schedule).lower()
    if sched == "exp":
        t = float(t_init) * (0.5 ** (max(0, step - 1) / max(1e-9, float(half_life))))
        if t_final is not None:
            t = max(float(t_final), t)
        return float(t)
    if sched == "linear":
        n = max(1, int(total_steps or 1))
        tf = 0.0 if t_final is None else float(t_final)
        frac = min(1.0, max(0.0, (step - 1) / max(1, n - 1)))
        return float(t_init + (tf - float(t_init)) * frac)
    if sched == "const":
        return float(t_init)
    raise ValueError(f"Unknown temp_schedule {schedule!r}")


def metropolis_accept(
    loss_new: float,
    loss_cur: float,
    temp: float,
    margin: float,
    rng: np.random.Generator,
) -> tuple[bool, str, float, float]:
    """Metropolis acceptance rule minimizing `loss` with noise margin hurdle."""
    delta = float(loss_new) - float(loss_cur)
    d_eff = delta + float(margin)
    if d_eff < 0.0:
        return True, "improved", 1.0, float("nan")
    p = math.exp(-d_eff / temp) if temp > 0.0 else 0.0
    u = float(rng.random())
    acc = u < p
    return acc, ("metropolis" if acc else "worse"), p, u


def _step_seed(base_seed: int, *parts: int) -> int:
    return int(np.random.SeedSequence([int(base_seed), *parts]).generate_state(1)[0] % (2**31 - 1))


def resolve_eval_seeds(
    cfg: Mapping[str, Any],
    base_seed: int,
    step: int,
    cand_idx: int = 0,
) -> tuple[int, int]:
    """Resolve primary seed `s1` (supporting rotating `seed_pool` every `seed_rotate_interval` steps) and orthogonal `s2`."""
    raw_pool = cfg.get("seed_pool")
    fixed_ev = cfg.get("fixed_eval_seed")
    if raw_pool:
        pool = [int(x) for x in raw_pool]
        rot = max(1, int(cfg.get("seed_rotate_interval", 15)))
        idx = 0 if step <= 0 else ((step - 1) // rot) % len(pool)
        s1 = int(pool[idx])
    elif fixed_ev is not None:
        s1 = int(fixed_ev)
    else:
        s1 = _step_seed(base_seed, step, 1 if step == 0 else (100 + cand_idx))

    explicit_s2 = cfg.get("eval_second_seed")
    if explicit_s2 is not None:
        s2 = int(explicit_s2)
    else:
        offset = max(1, int(cfg.get("second_seed_offset", 100)))
        s2 = int((s1 + offset) % (2**31 - 1))
        if s2 == s1:
            s2 = int((s1 + 1) % (2**31 - 1))
    return s1, s2


def _combine_two_seed_eval(
    ev1: dict[str, Any],
    preds1: dict[str, AF3Prediction],
    ev2: dict[str, Any],
    preds2: dict[str, AF3Prediction],
    s1: int,
    s2: int,
) -> tuple[dict[str, Any], dict[str, AF3Prediction]]:
    """Combine two orthogonal-seed evaluations conservatively using `min(s1, s2)` on J/glycan confidence."""
    l1, l2 = float(ev1["loss"]), float(ev2["loss"])
    j1, j2 = float(ev1["J"]), float(ev2["J"])
    # Pick worse (higher loss / lower J) seed as base so acceptance sees worst-case conservative behavior
    if l2 > l1:
        comb = dict(ev2)
        chosen_preds = preds2
    else:
        comb = dict(ev1)
        chosen_preds = preds1

    comb["loss"] = max(l1, l2)
    comb["J"] = min(j1, j2)
    comb["two_seed_evaluated"] = True
    comb["eval_seed_s1"] = int(s1)
    comb["eval_seed_s2"] = int(s2)
    comb["J_s1"] = j1
    comb["J_s2"] = j2
    comb["loss_s1"] = l1
    comb["loss_s2"] = l2

    g1 = float(ev1.get("glycan_iptm", 0.0) or 0.0)
    g2 = float(ev2.get("glycan_iptm", 0.0) or 0.0)
    comb["glycan_iptm_s1"] = g1
    comb["glycan_iptm_s2"] = g2
    comb["glycan_iptm_min2"] = min(g1, g2)
    comb["stereo_hard_fail"] = bool(ev1.get("stereo_hard_fail", False)) or bool(ev2.get("stereo_hard_fail", False))
    for k in ("glycan_iptm", "glycan_iptm_sub_mean", "ipsae_glycan_min", "ipsae_min_glyco", "iptm_glyco"):
        if k in ev1 and k in ev2 and ev1[k] is not None and ev2[k] is not None:
            comb[k] = float(min(float(ev1[k]), float(ev2[k])))
    return comb, chosen_preds


def _discover_protomers(state_specs: Sequence[Mapping[str, Any]]) -> tuple[list[str], bool]:
    protomers: list[str] = []
    has_fixed_partner = False
    for spec in state_specs:
        for ent in spec.get("chains") or []:
            etype = ent.get("type", "protein")
            if etype == "protein" and ent.get("mutable"):
                pkey = str(ent.get("protomer") or ent["id"])
                if pkey not in protomers:
                    protomers.append(pkey)
            else:
                has_fixed_partner = True
    if not protomers:
        raise ValueError("State specifications must contain at least one mutable protein chain")
    return protomers, has_fixed_partner


def _parse_lengths(raw_len: Any, n_protomers: int) -> list[int]:
    if isinstance(raw_len, (list, tuple)):
        vals = [int(x) for x in raw_len]
    elif isinstance(raw_len, str):
        vals = [int(x.strip()) for x in raw_len.split(",") if x.strip()]
    else:
        vals = [int(raw_len)]
    if len(vals) == 1 and n_protomers > 1:
        vals = vals * n_protomers
    if len(vals) != n_protomers:
        raise ValueError(f"binder_length count ({len(vals)}) != protomers ({n_protomers})")
    return vals


def _is_clean_protomers(
    seqs: Mapping[str, str],
    exclude_aa: str = "CP",
    forbid_sequon: bool = True,
) -> bool:
    """Return True iff every protomer has 0 Cys, 0 Pro, 0 sequon and satisfies exclusion rules."""
    return all(
        cp_count(s) == 0
        and sequon_count(s) == 0
        and is_valid_binder_seq(s, exclude_aa=exclude_aa, forbid_sequon=forbid_sequon)
        for s in seqs.values()
    )


def _resolve_start_protomers(
    cfg: Mapping[str, Any],
    protomers: Sequence[str],
    rng: np.random.Generator,
) -> dict[str, str]:
    exclude_aa = str(cfg.get("exclude_aa", "CP"))
    forbid_sequon = bool(cfg.get("forbid_sequon", True))
    allow_init_forbidden = bool(cfg.get("allow_init_forbidden", False))
    out: dict[str, str] = {}

    if cfg.get("binder_seq"):
        seq = str(cfg["binder_seq"]).strip().upper()
        if len(protomers) == 1:
            out[protomers[0]] = seq
        else:
            parts = [s.strip() for s in seq.split(",")]
            if len(parts) != len(protomers):
                raise ValueError("binder_seq must match protomer count")
            out = dict(zip(protomers, parts))
    elif cfg.get("seqs"):
        seq_list = [str(s).strip().upper() for s in cfg["seqs"]]
        if len(seq_list) == 1 and len(protomers) == 1:
            out[protomers[0]] = seq_list[0]
        elif len(seq_list) >= len(protomers):
            out = {p: seq_list[i] for i, p in enumerate(protomers)}
        else:
            raise ValueError("seqs length < mutable protomer count")
    elif cfg.get("seq_file"):
        with Path(cfg["seq_file"]).open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        if cfg.get("seq_ids"):
            wanted = set(cfg["seq_ids"])
            rows = [r for r in rows if r.get("design_id") in wanted]
        if not rows:
            raise ValueError("No starting sequences found in seq_file")
        out[protomers[0]] = str(rows[0]["sequence"]).strip().upper()
        for p in protomers[1:]:
            out[p] = out[protomers[0]]
    else:
        lengths = _parse_lengths(cfg.get("binder_length", 80), len(protomers))
        for p, L in zip(protomers, lengths):
            out[p] = random_sequence(L, rng, exclude_aa=exclude_aa, forbid_sequon=forbid_sequon)

    val_ex = "" if allow_init_forbidden else exclude_aa
    val_seq = False if allow_init_forbidden else forbid_sequon
    for p, seq in out.items():
        validate_binder_seq(
            seq, f"start protomer {p}", exclude_aa=val_ex, forbid_sequon=val_seq
        )
    return out


def _parse_mask_exclude(raw: Any, protomer_seqs: Mapping[str, str]) -> dict[str, set[int]]:
    """cfg mask_exclude -> {protomer: set of 0-based indices}. Accepts a list of 1-based positions (all protomers) or {protomer: [positions]}.
    Positions may be ints or 'a-b' ranges; use it to keep functional residues unmutated."""
    out: dict[str, set[int]] = {k: set() for k in protomer_seqs}
    if not raw:
        return out

    def _expand(items: Any) -> set[int]:
        res: set[int] = set()
        for it in (items if isinstance(items, (list, tuple, set)) else str(items).split(",")):
            t = str(it).strip()
            if not t:
                continue
            if "-" in t:
                a, b = t.split("-", 1)
                res.update(range(int(a) - 1, int(b)))
            else:
                res.add(int(t) - 1)
        return res

    if isinstance(raw, Mapping):
        for k, v in raw.items():
            if str(k) not in out:
                raise ValueError(f"mask_exclude protomer {k!r} not in {sorted(out)}")
            out[str(k)] = _expand(v)
    else:
        allp = _expand(raw)
        out = {k: set(allp) for k in protomer_seqs}
    return out


def _compute_mutable_masks_from_coords(
    cfg: Mapping[str, Any],
    state_specs: Sequence[Mapping[str, Any]],
    coords_by_state: Mapping[str, ComplexCoords],
    protomer_seqs: Mapping[str, str],
    has_fixed_partner: bool,
) -> dict[str, list[int]]:
    """Mutable-position masks per protomer (mask_mode all|interface|explicit|surface) minus cfg mask_exclude (1-based functional residues)."""
    masks = _masks_core(cfg, state_specs, coords_by_state, protomer_seqs, has_fixed_partner)
    excl = _parse_mask_exclude(cfg.get("mask_exclude"), protomer_seqs)
    out: dict[str, list[int]] = {}
    for pkey, idx in masks.items():
        keep = [i for i in idx if i not in excl.get(pkey, set())]
        if not keep:
            raise ValueError(f"mask_exclude removed every mutable position of protomer {pkey}")
        out[pkey] = keep
    return out


def _masks_core(
    cfg: Mapping[str, Any],
    state_specs: Sequence[Mapping[str, Any]],
    coords_by_state: Mapping[str, ComplexCoords],
    protomer_seqs: Mapping[str, str],
    has_fixed_partner: bool,
) -> dict[str, list[int]]:
    mode = str(cfg.get("mask_mode", "auto")).lower()
    explicit = cfg.get("explicit_positions")
    if explicit is not None and mode in ("auto", "explicit", "interface"):
        pos = sorted({int(x) - 1 for x in explicit})
        masks: dict[str, list[int]] = {}
        for pkey, seq in protomer_seqs.items():
            bad = [x + 1 for x in pos if not (0 <= x < len(seq))]
            if bad:
                raise ValueError(f"explicit_positions out of range for protomer {pkey}: {bad}")
            masks[pkey] = list(pos)
        return masks

    if mode == "auto":
        mode = "interface" if has_fixed_partner else "all"

    if mode == "all":
        return {pkey: list(range(len(seq))) for pkey, seq in protomer_seqs.items()}

    if mode == "surface":
        # mutate only solvent-exposed residues (rel. SASA >= surface_cutoff, chain alone), union over states; fall back to all if none
        cutoff = float(cfg.get("surface_cutoff", 0.25))
        smask: dict[str, set[int]] = {pkey: set() for pkey in protomer_seqs}
        for spec in state_specs:
            cx = coords_by_state.get(str(spec["name"]))
            if cx is None:
                continue
            for ent in spec.get("chains") or []:
                if ent.get("type", "protein") == "protein" and ent.get("mutable"):
                    pkey = str(ent.get("protomer") or ent["id"])
                    ch = cx.all_chains.get(str(ent["id"]))
                    if ch is not None and pkey in smask:
                        smask[pkey] |= set(surface_indices(ch, AA3_TO_1, cutoff))
        return {pkey: (sorted(v) if v else list(range(len(protomer_seqs[pkey])))) for pkey, v in smask.items()}

    if mode == "interface":
        dist_cut = float(cfg.get("interface_dist", 6.0))
        mask_states_cfg = cfg.get("mask_states")
        if isinstance(mask_states_cfg, str):
            mask_states_set: set[str] | None = {
                x.strip() for x in mask_states_cfg.split(",") if x.strip()
            } or None
        elif mask_states_cfg:
            mask_states_set = {str(x).strip() for x in mask_states_cfg if str(x).strip()} or None
        else:
            mask_states_set = None
        masks = {pkey: [] for pkey in protomer_seqs}
        for spec in state_specs:
            sname = str(spec["name"])
            if mask_states_set is not None and sname not in mask_states_set:
                continue
            cx = coords_by_state.get(sname)
            if cx is None:
                continue
            for ent in spec.get("chains") or []:
                if ent.get("type", "protein") == "protein" and ent.get("mutable"):
                    pkey = str(ent.get("protomer") or ent["id"])
                    if len(cx.all_chains) > 1:
                        m_idx = compute_interface_mask(
                            cx,
                            interface_dist=dist_cut,
                            mutable_chain=str(ent["id"]),
                        )
                        masks[pkey] = sorted(set(masks[pkey]) | set(m_idx))
        for pkey, seq in protomer_seqs.items():
            if not masks[pkey]:
                masks[pkey] = list(range(len(seq)))
        return masks

    raise ValueError(f"Unknown mask_mode {mode!r}")


def _compute_mutable_masks(
    cfg: Mapping[str, Any],
    state_specs: Sequence[Mapping[str, Any]],
    preds_by_state: Mapping[str, AF3Prediction],
    protomer_seqs: Mapping[str, str],
    has_fixed_partner: bool,
) -> dict[str, list[int]]:
    return _compute_mutable_masks_from_coords(
        cfg,
        state_specs,
        {k: v.complex_coords for k, v in preds_by_state.items()},
        protomer_seqs,
        has_fixed_partner,
    )


def _load_coords_by_state(
    state_specs: Sequence[Mapping[str, Any]],
    cif_paths: Mapping[str, str],
) -> dict[str, ComplexCoords]:
    out: dict[str, ComplexCoords] = {}
    for spec in state_specs:
        sname = str(spec["name"])
        raw_p = cif_paths.get(sname)
        if not raw_p or not Path(raw_p).exists():
            continue
        chain_specs = spec.get("chains") or []
        prot_chains = [c["id"] for c in chain_specs if c.get("type", "protein") == "protein"] or ["A"]
        mut_chains = [c["id"] for c in chain_specs if c.get("type", "protein") == "protein" and c.get("mutable")]
        fixed_chains = [c["id"] for c in chain_specs if c.get("type", "protein") == "protein" and not c.get("mutable")]
        binder_cid = mut_chains[0] if mut_chains else prot_chains[-1]
        other_prots = [c for c in prot_chains if c != binder_cid]
        target_cid = fixed_chains[0] if fixed_chains else (other_prots[0] if other_prots else binder_cid)
        glycan_cids = state_glycan_chain_ids(spec)
        out[sname] = load_structure(
            raw_p,
            target_chain=target_cid,
            binder_chain=binder_cid,
            glycan_chain_ids=glycan_cids,
        )
    return out


def _copy_state_cifs(
    preds_by_state: Mapping[str, AF3Prediction],
    run_dir: Path,
    prefix: str,
) -> dict[str, str]:
    saved: dict[str, str] = {}
    for sname, pred in preds_by_state.items():
        dst = run_dir / f"{prefix}_{sname}.cif"
        if pred.cif_path.exists():
            shutil.copyfile(pred.cif_path, dst)
        saved[sname] = str(dst)
    return saved


def _seq_signature(protomer_seqs: Mapping[str, str]) -> str:
    if len(protomer_seqs) == 1:
        return next(iter(protomer_seqs.values()))
    return ":".join(f"{k}={protomer_seqs[k]}" for k in sorted(protomer_seqs))


def _save_trajectory_step(
    cfg: Mapping[str, Any],
    run_dir: Path,
    step: int,
    accepted: bool,
    preds_by_state: Mapping[str, AF3Prediction],
) -> dict[str, str] | None:
    """Per-step structure trajectory. ALWAYS ON (parity with AFhall AF2 MCMC, which writes one PDB per accepted step).

    Writes <run_dir>/trajectory/step_NNNN_<acc|rej>_<state>.cif for every state (the relaxed CIF when --fastrelax is on):
    always every accepted step (step 0 = initial structure); cfg save_trajectory=all additionally keeps rejected candidates.
    There is no way to switch the accepted-step trajectory off.
    """
    mode = str(cfg.get("save_trajectory", "accepted")).lower()
    if mode not in ("accepted", "all"):
        raise ValueError(f"save_trajectory must be accepted|all (trajectory cannot be disabled), got {mode!r}")
    if mode == "accepted" and not accepted:
        return None
    tdir = run_dir / "trajectory"
    tdir.mkdir(parents=True, exist_ok=True)
    tag = "acc" if accepted else "rej"
    saved: dict[str, str] = {}
    for sname, pred in preds_by_state.items():
        if Path(pred.cif_path).exists():
            dst = tdir / f"step_{step:04d}_{tag}_{sname}.cif"
            shutil.copyfile(pred.cif_path, dst)
            saved[sname] = str(dst)
    return saved or None


_EXTRA_LOG_KEYS: tuple[str, ...] = (
    "ipsae_min_glyco",
    "ipsae_glycan_min",
    "glycan_iptm",
    "glycan_iptm_sub_mean",
    "glycan_iptm_min2",
    "protein_iptm",
    "ipsae_min_bare",
    "delta_ipsae_min",
    "iptm_glyco",
    "iptm_bare",
    "delta_iptm",
    "iptm_decoy_n523",
    "ipsae_min_decoy_n523",
    "decoy_n523_evaluated",
    "hbonds_glycan",
    "glycan_contacts_45",
    "nonstem_sugars_hit",
    "ch_pi_contacts",
    "binder_plddt",
    "glyco_stereo_ok",
    "stereo_hard_fail",
    "binder_sugar_clash_22a",
    "binder_sugar_clash_185a",
    "min_binder_sugar_dist",
    "sugar_clash_pen",
    "peripheral_anomer_flips",
    "max_inter_sugar_bond",
    "glycan_rg_ratio",
    "f_bur_gly",
    "f_bur_subepitope",
    "top2_contacted_f_bur_gly",
    "buried_unsat_oh",
    "delta_e_polar_gly",
    "fa_rep_if_gly",
    "n_buns_gly_oh",
    "n_buns_prot_pocket",
    "bsa_prot_A2",
    "ss_frac",
    "n_ss_segments",
    "max_single_helix_frac",
    "rg_norm",
    "rigidity_ok",
    "apo_evaluated",
    "apo_plddt",
    "apo_ptm",
    "apo_vs_holo_ca_rmsd",
    "apo_holo_pocket_sc_rmsd_A",
    "n_apo_holo_pocket_res",
    "apo_sol_loss",
    "full_bare_clash_atoms",
    "full_bare_pen",
    "full_bare_clash_ok",
    "two_seed_evaluated",
    "eval_seed_s1",
    "eval_seed_s2",
    "J_s1",
    "J_s2",
    "rg_ratio",
    "sushi4_contacts",
    "arm2_ctld_contacts",
    "n_forbidden_aa",
    "rmsd_core",
    "ctld_hv25",
    "ctld_ca38",
    "intact_clash_ok",
)


def resolve_step_budget(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve total step budget & marginal-gain plateau stopping parameters."""
    plateau_enabled = bool(cfg.get("plateau_enabled", True))
    min_steps = max(0, int(cfg.get("min_steps", 60)))
    plateau_patience = max(1, int(cfg.get("plateau_patience", 45)))
    plateau_min_delta = max(0.0, float(cfg.get("plateau_min_delta", 0.05)))
    max_zero_improve_steps = max(1, int(cfg.get("max_zero_improve_steps", 8)))
    min_improvements_for_plateau = max(1, int(cfg.get("min_improvements_for_plateau", 5)))
    plateau_improve_window = max(1, int(cfg.get("plateau_improve_window", 5)))
    plateau_marginal_gain = float(cfg.get("plateau_marginal_gain", 0.035))
    plateau_min_distinct_seeds = max(1, int(cfg.get("plateau_min_distinct_seeds", 2)))
    plateau_tail_patience = max(1, int(cfg.get("plateau_tail_patience", 6)))
    max_no_improve_steps = max(1, int(cfg.get("max_no_improve_steps", 18)))
    max_steps = max(1, int(cfg.get("max_steps", 300)))
    raw_steps = cfg.get("steps")
    total_steps = int(raw_steps) if raw_steps is not None else (max_steps if plateau_enabled else 100)
    raw_kill_step = cfg.get("early_kill_step")
    early_kill_step = None if raw_kill_step is None else int(raw_kill_step)
    return {
        "total_steps": total_steps,
        "plateau_enabled": plateau_enabled,
        "min_steps": min_steps,
        "plateau_patience": plateau_patience,
        "plateau_min_delta": plateau_min_delta,
        "max_zero_improve_steps": max_zero_improve_steps,
        "min_improvements_for_plateau": min_improvements_for_plateau,
        "plateau_improve_window": plateau_improve_window,
        "plateau_marginal_gain": plateau_marginal_gain,
        "plateau_min_distinct_seeds": plateau_min_distinct_seeds,
        "plateau_tail_patience": plateau_tail_patience,
        "max_no_improve_steps": max_no_improve_steps,
        "max_steps": max_steps,
        "early_kill_step": early_kill_step,
        "early_kill_metric": str(cfg.get("early_kill_metric", "glycan_iptm")),
        "early_kill_min_value": float(cfg.get("early_kill_min_value", 0.20)),
    }


def evaluate_marginal_gain_plateau(
    *,
    step: int,
    baseline_score: float,
    improvement_history: Sequence[tuple[int, float, int] | tuple[int, float, int, float]],
    last_improve_step: int,
    max_zero_improve_steps: int = 8,
    min_steps: int = 0,
    min_improvements_for_plateau: int = 5,
    plateau_improve_window: int = 5,
    plateau_marginal_gain: float = 0.035,
    plateau_min_distinct_seeds: int = 2,
    plateau_tail_patience: int = 6,
    max_no_improve_steps: int = 18,
) -> dict[str, Any]:
    """Evaluate marginal-gain stopping rules on `improvement_history` of `(step, score, seed[, step_gain])` tuples.

    When per-improvement `step_gain` (relative to the active seed's prior watermark) is recorded,
    `marginal_gain = sum(step_gain for item in recent[-w:]) / len(recent[-w:])`, avoiding spurious drops
    or ratchets when rotating across seeds with distinct baselines. Falls back cleanly to score diffs on
    3-tuples. Enforces `step >= min_steps` before `PLATEAU_CONVERGED` / `STALLED_AFTER_PROGRESS` while
    allowing immediate `STALLED_NO_IMPROVEMENT` bailout after `max_zero_improve_steps` flat steps.
    """
    n_imp = len(improvement_history)
    distinct_seeds = len({int(item[2]) for item in improvement_history})
    steps_since = max(0, int(step) - int(last_improve_step))
    w = max(1, int(plateau_improve_window))

    if n_imp == 0:
        marginal_gain = 0.0
    elif len(improvement_history[-1]) >= 4:
        recent = improvement_history[-w:]
        marginal_gain = sum(float(item[3]) for item in recent) / float(len(recent))
    elif n_imp > w:
        marginal_gain = (float(improvement_history[-1][1]) - float(improvement_history[-1 - w][1])) / float(w)
    elif n_imp == w:
        marginal_gain = (float(improvement_history[-1][1]) - float(baseline_score)) / float(w)
    else:
        marginal_gain = (float(improvement_history[-1][1]) - float(baseline_score)) / float(n_imp)

    should_stop = False
    stop_reason: str | None = None
    if n_imp == 0 and int(step) >= int(max_zero_improve_steps):
        should_stop = True
        stop_reason = "STALLED_NO_IMPROVEMENT"
    elif int(step) >= int(min_steps):
        if (
            n_imp >= int(min_improvements_for_plateau)
            and n_imp >= w
            and distinct_seeds >= int(plateau_min_distinct_seeds)
            and marginal_gain < float(plateau_marginal_gain)
            and steps_since >= int(plateau_tail_patience)
        ):
            should_stop = True
            stop_reason = "PLATEAU_CONVERGED"
        elif n_imp > 0 and steps_since >= int(max_no_improve_steps):
            should_stop = True
            stop_reason = "STALLED_AFTER_PROGRESS"

    return {
        "n_improvements": int(n_imp),
        "distinct_improve_seeds": int(distinct_seeds),
        "marginal_gain_per_accepted_step": float(marginal_gain),
        "steps_since_last_improve": int(steps_since),
        "should_stop": bool(should_stop),
        "stop_reason": stop_reason,
    }


def _is_hard_fail_eval(cfg: Mapping[str, Any], ev: Mapping[str, Any]) -> bool:
    """Return True if an evaluation triggered stereo_hard_fail or a sentinel floor (J <= -1e5)."""
    try:
        score = float(ev.get("J", 0.0))
    except (TypeError, ValueError):
        score = 0.0
    if score <= -1e5:
        return True
    return bool(cfg.get("hard_reject_stereo_hack", False)) and bool(ev.get("stereo_hard_fail", False))


def _resolve_t_final(cfg: Mapping[str, Any]) -> float | None:
    """Resolve temperature floor: explicit T_final takes precedence, else min(t_min, T_init)."""
    if cfg.get("T_final") is not None:
        return float(cfg["T_final"])
    if cfg.get("t_min") is not None:
        return min(float(cfg["t_min"]), float(cfg.get("T_init", 0.05)))
    return None


def _extract_kill_metric(ev: Mapping[str, Any], metric_name: str) -> float:
    """Extract numeric early-kill metric from an evaluation dict (with glycan_iptm_min2 -> glycan_iptm fallback)."""
    val = ev.get(metric_name)
    if val is None and metric_name == "glycan_iptm_min2":
        val = ev.get("glycan_iptm")
    if val is None:
        return 0.0
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0


def run(
    cfg: Mapping[str, Any],
    predictor: AF3Predictor | None = None,
    mpnn: Any | None = None,
    runner: AF3RunnerProtocol | None = None,
    mpnn_projector: Any | None = None,
) -> Path:
    """Run or cleanly resume a multistate AF3 annealing MCMC trajectory. Returns `run_dir`."""
    seed = int(cfg.get("seed", 0))
    random.seed(seed)
    np.random.seed(seed)

    job = str(cfg.get("job") or cfg.get("name") or "af3_hall_run")
    run_dir = Path(
        cfg.get("out_dir")
        or Path(cfg.get("out_root", "<DATA_ROOT>/pd/runs"))
        / f"{time.strftime('%Y-%m-%d', time.gmtime())}_af3_hall_{job}"
    )
    work_root = run_dir / "work"
    run_dir.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)
    log_path = Path(cfg.get("log_dir") or run_dir) / f"af3_hall_{job}.log"
    if not cfg.get("log_dir"):
        log_path = run_dir / "run.log"
    log = Logger(log_path)

    try:
        state_specs = build_states_from_config(cfg)
        protomers, has_fixed_partner = _discover_protomers(state_specs)
        exclude_aa = str(cfg.get("exclude_aa", "CP"))
        forbid_sequon = bool(cfg.get("forbid_sequon", True))
        allow_init_forbidden = bool(cfg.get("allow_init_forbidden", False))
        lazy_bare_interval = int(cfg.get("lazy_bare_interval", 1))
        lazy_apo_interval = int(cfg.get("lazy_apo_interval", 3))
        lazy_two_seed = bool(cfg.get("lazy_two_seed", False))
        two_seed_gate_iptm = float(cfg.get("two_seed_gate_iptm", 0.25))
        mpnn_project_interval = int(cfg.get("mpnn_project_interval", 0))
        mask_refresh_interval = int(cfg.get("mask_refresh_interval", 0))
        wf_cap_frac = float(cfg.get("wf_cap_frac", 0.12))
        raw_w_max = cfg.get("w_max_count")
        w_max_count = None if raw_w_max is None else int(raw_w_max)

        _write_json_atomic(run_dir / "config.json", dict(cfg))
        if predictor is None:
            predictor = AF3Predictor(state_specs, cfg, runner=runner)
        mut_method_cfg = str(cfg.get("mutation_method", "")).lower()
        if mpnn is None and mut_method_cfg == "mpnn":
            mpnn = MPNNSampler(
                cfg["mpnn_dir"],
                weights=str(cfg.get("mpnn_weights", "proteinmpnn_v_48_020")),
                temperature=float(cfg.get("mpnn_temp", 0.3)),
                exclude_aa=exclude_aa,
            )
        elif mpnn is None and mut_method_cfg == "ligand_mpnn_biased":
            mpnn = LigandMPNNBiasedSampler(
                mpnn_dir=cfg.get("mpnn_dir", "<DATA_ROOT>/pd/tools/LigandMPNN"),
                checkpoint=cfg.get(
                    "mpnn_checkpoint",
                    "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_v_32_010_25.pt",
                ),
                mpnn_python=cfg.get("mpnn_python", "<DATA_ROOT>/miniforge3/envs/mpnn/bin/python"),
                temperature=float(cfg.get("mpnn_temp", 0.3)),
                exclude_aa=exclude_aa,
                refresh_interval=int(cfg.get("mpnn_refresh_interval", 5)),
                wf_cap_frac=wf_cap_frac,
                w_max_count=w_max_count,
                tmp_dir=str(cfg.get("tmp_root", "<DATA_ROOT>/tmp")),
            )

        if mpnn_projector is None and mpnn_project_interval > 0:
            proj_model = str(cfg.get("mpnn_project_model", "soluble_mpnn")).lower()
            proj_ckpt = (
                cfg.get("mpnn_checkpoint")
                if proj_model == "ligand_mpnn"
                else cfg.get(
                    "soluble_mpnn_checkpoint",
                    "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/solublempnn_v_48_020.pt",
                )
            )
            mpnn_projector = NonInterfaceMPNNProjector(
                model_type=proj_model,
                mpnn_dir=cfg.get("mpnn_dir", "<DATA_ROOT>/pd/tools/LigandMPNN"),
                checkpoint=proj_ckpt,
                mpnn_python=cfg.get("mpnn_python", "<DATA_ROOT>/miniforge3/envs/mpnn/bin/python"),
                temperature=float(cfg.get("mpnn_project_temp", 0.1)),
                exclude_aa=exclude_aa,
                tmp_dir=str(cfg.get("tmp_root", "<DATA_ROOT>/tmp")),
                max_mutations=int(cfg.get("mpnn_max_mutations", 4)),
                surface_min_rasa=float(cfg.get("mpnn_surface_min_rasa", 0.35)),
                distal_cutoff=float(cfg.get("mpnn_distal_cutoff", 8.0)),
            )

        steps_jsonl = run_dir / "steps.jsonl"
        state_json = run_dir / "state.json"
        budget = resolve_step_budget(cfg)
        total_steps = int(budget["total_steps"])
        plateau_enabled = bool(budget["plateau_enabled"])
        min_steps = int(budget["min_steps"])
        plateau_patience = int(budget["plateau_patience"])
        plateau_min_delta = float(budget["plateau_min_delta"])
        max_zero_improve_steps = int(budget["max_zero_improve_steps"])
        min_improvements_for_plateau = int(budget["min_improvements_for_plateau"])
        plateau_improve_window = int(budget["plateau_improve_window"])
        plateau_marginal_gain = float(budget["plateau_marginal_gain"])
        plateau_min_distinct_seeds = int(budget["plateau_min_distinct_seeds"])
        plateau_tail_patience = int(budget["plateau_tail_patience"])
        max_no_improve_steps = int(budget["max_no_improve_steps"])
        early_kill_step = budget["early_kill_step"]
        early_kill_metric = str(budget["early_kill_metric"])
        early_kill_min_value = float(budget["early_kill_min_value"])
        t_final_eff = _resolve_t_final(cfg)

        ctld_ref: CTLDClashRef | None = None
        if cfg.get("ctld_clash_ref_cif"):
            ctld_ref = load_ctld_clash_ref(
                str(cfg["ctld_clash_ref_cif"]),
                s4_range=cfg.get("ctld_s4_ref_range") or [139, 201],
                exclude_ranges=cfg.get("ctld_exclude_ranges") or (),
            )

        full_bare_steric_map: FullBareStericMap | None = None
        if cfg.get("full_bare_steric_cif"):
            fb_path = Path(str(cfg["full_bare_steric_cif"]))
            if not fb_path.exists():
                raise FileNotFoundError(f"full_bare_steric_cif not found: {fb_path}")
            full_bare_steric_map = load_full_bare_steric_map(
                fb_path,
                s4_range=cfg.get("full_bare_s4_range") or (549, 632),
                exclude_ranges=cfg.get("full_bare_exclude_ranges") or ((549, 632), (630, 669)),
            )

        assert_target_cut_scar_clean(cfg)

        ref_cxs: dict[str, ComplexCoords] = {}
        best_clean_seqs: dict[str, str] | None = None
        best_clean_eval: dict[str, Any] | None = None
        cur_cifs: dict[str, str] = {}
        cur_eval_seed_pair: tuple[int, int] | None = None
        has_seed_pool = bool(cfg.get("seed_pool"))
        if state_json.exists():
            saved = json.loads(state_json.read_text(encoding="utf-8"))
            step0 = int(saved["step_done"]) + 1
            cur_seqs: dict[str, str] = dict(saved["cur_seqs"])
            cur_eval: dict[str, Any] = dict(saved["cur_eval"])
            best_seqs: dict[str, str] = dict(saved["best_seqs"])
            best_eval: dict[str, Any] = dict(saved["best_eval"])
            baseline_score = float(saved.get("baseline_score", best_eval["J"]))
            improvement_history: list[tuple[int, float, int, float]] = []
            prev_sc_tmp = float(baseline_score)
            for item in (saved.get("improvement_history") or []):
                st_i, sc_i, sd_i = int(item[0]), float(item[1]), int(item[2])
                gn_i = float(item[3]) if len(item) >= 4 else max(0.0, sc_i - prev_sc_tmp)
                improvement_history.append((st_i, sc_i, sd_i, gn_i))
                prev_sc_tmp = max(prev_sc_tmp, sc_i)
            seed_best_scores: dict[int, float] = {
                int(k): float(v)
                for k, v in (saved.get("seed_best_scores") or {}).items()
                if float(v) > -1e5
            }
            baseline_initialized = bool(
                saved.get("baseline_initialized", float(baseline_score) > -1e5)
            )
            best_score_plateau = (
                max([float(baseline_score)] + [float(it[1]) for it in improvement_history])
                if baseline_initialized
                else -1e9
            )
            best_j_meaningful = float(saved.get("best_j_meaningful", best_eval["J"]))
            last_meaningful_improve_step = int(
                saved.get("last_meaningful_improve_step", improvement_history[-1][0] if improvement_history else 0)
            )
            best_kill_metric_val = float(
                saved.get("best_kill_metric_val", _extract_kill_metric(best_eval, early_kill_metric))
            )
            if saved.get("best_clean_seqs") is not None:
                best_clean_seqs = dict(saved["best_clean_seqs"])
            if saved.get("best_clean_eval") is not None:
                best_clean_eval = dict(saved["best_clean_eval"])
            mutable_masks: dict[str, list[int]] = {
                k: [int(x) for x in v] for k, v in saved["mutable_masks"].items()
            }
            core_positions: list[int] = [int(x) for x in saved["core_positions"]]
            ref_paths: dict[str, str] = dict(saved["ref_cifs"])
            cur_cifs = dict(saved.get("cur_cifs") or {})
            raw_sp = saved.get("cur_eval_seed_pair")
            if isinstance(raw_sp, (list, tuple)) and len(raw_sp) == 2:
                cur_eval_seed_pair = (int(raw_sp[0]), int(raw_sp[1]))
            elif has_seed_pool:
                cur_eval_seed_pair = resolve_eval_seeds(cfg, seed, max(0, step0 - 1), 0)
            if (
                cur_eval_seed_pair is not None
                and int(cur_eval_seed_pair[0]) not in seed_best_scores
                and not _is_hard_fail_eval(cfg, cur_eval)
            ):
                seed_best_scores[int(cur_eval_seed_pair[0])] = float(cur_eval["J"])
            for sname, rpath in ref_paths.items():
                if Path(rpath).exists():
                    ref_cxs[sname] = load_structure(rpath)
            log(f"RESUME job={job} at step {step0}/{total_steps} best_J={best_eval['J']:.4f} last_improve={last_meaningful_improve_step}")
        else:
            init_rng = np.random.default_rng(_step_seed(seed, 0))
            cur_seqs = _resolve_start_protomers(cfg, protomers, init_rng)
            init_work = work_root / "step_0000"
            init_s1, init_s2 = resolve_eval_seeds(cfg, seed, 0, 0)
            cur_eval_seed_pair = (int(init_s1), int(init_s2))
            init_preds = predictor.predict_all(cur_seqs, seed=init_s1, work_dir=init_work, tag="step0")

            if cfg.get("ref_cif") and Path(str(cfg["ref_cif"])).exists():
                ref_src = Path(str(cfg["ref_cif"]))
                ref_paths = {}
                for spec in state_specs:
                    sn = str(spec["name"])
                    dst = run_dir / f"ref_{sn}.cif"
                    shutil.copyfile(ref_src, dst)
                    ref_paths[sn] = str(dst)
                    ref_cxs[sn] = load_structure(dst)
            else:
                ref_paths = _copy_state_cifs(init_preds, run_dir, "ref")
                for sn, pth in ref_paths.items():
                    if Path(pth).exists():
                        ref_cxs[sn] = load_structure(pth)

            cur_cifs = _copy_state_cifs(init_preds, run_dir, "cur")
            mutable_masks = _compute_mutable_masks(
                cfg, state_specs, init_preds, cur_seqs, has_fixed_partner
            )
            primary_p = protomers[0]
            core_positions = compute_core_positions(len(cur_seqs[primary_p]), mutable_masks[primary_p])
            cur_eval = evaluate_multistate(
                state_specs,
                init_preds,
                ref_cxs,
                core_positions,
                cfg,
                ctld_ref=ctld_ref,
                full_bare_steric_map=full_bare_steric_map,
                protomer_seqs=cur_seqs,
            )
            cur_eval["eval_seed_s1"] = int(init_s1)
            cur_eval["two_seed_evaluated"] = False
            if (
                lazy_two_seed
                and not (bool(cfg.get("hard_reject_stereo_hack", False)) and bool(cur_eval.get("stereo_hard_fail", False)))
                and float(cur_eval.get("glycan_iptm", 0.0) or 0.0) >= two_seed_gate_iptm
            ):
                init_preds_s2 = predictor.predict_all(
                    cur_seqs, seed=init_s2, work_dir=init_work / "s2", tag="step0_s2"
                )
                cur_eval_s2 = evaluate_multistate(
                    state_specs,
                    init_preds_s2,
                    ref_cxs,
                    core_positions,
                    cfg,
                    ctld_ref=ctld_ref,
                    full_bare_steric_map=full_bare_steric_map,
                    protomer_seqs=cur_seqs,
                )
                cur_eval, init_preds = _combine_two_seed_eval(
                    cur_eval, init_preds, cur_eval_s2, init_preds_s2, init_s1, init_s2
                )
                cur_cifs = _copy_state_cifs(init_preds, run_dir, "cur")
            cur_eval["bare_evaluated"] = True
            cur_eval["decoy_n523_evaluated"] = any(
                str(sp["name"]) == "decoy_n523" for sp in state_specs
            )
            cur_eval["apo_evaluated"] = any(
                str(sp["name"]) == "apo" or bool(sp.get("is_apo", False)) for sp in state_specs
            )
            best_seqs = dict(cur_seqs)
            best_eval = dict(cur_eval)
            s0_hard_fail = _is_hard_fail_eval(cfg, cur_eval)
            baseline_initialized = not s0_hard_fail
            baseline_score = 0.0 if s0_hard_fail else float(cur_eval["J"])
            best_score_plateau = float(baseline_score) if baseline_initialized else -1e9
            seed_best_scores = {} if s0_hard_fail else {int(init_s1): float(cur_eval["J"])}
            improvement_history = []
            best_j_meaningful = float(cur_eval["J"])
            last_meaningful_improve_step = 0
            best_kill_metric_val = _extract_kill_metric(cur_eval, early_kill_metric)
            _copy_state_cifs(init_preds, run_dir, "best")
            step0_ckpt_cif: str | None = None
            if (
                _is_clean_protomers(cur_seqs, exclude_aa=exclude_aa, forbid_sequon=forbid_sequon)
                and not (bool(cfg.get("hard_reject_stereo_hack", False)) and bool(cur_eval.get("stereo_hard_fail", False)))
            ):
                best_clean_seqs = dict(cur_seqs)
                best_clean_eval = dict(cur_eval)
                _copy_state_cifs(init_preds, run_dir, "best_clean")
                if bool(cfg.get("save_accepted_cifs", False)) and "glyco" in init_preds:
                    ckpt_dir = run_dir / "checkpoints"
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    dst0 = ckpt_dir / "step_0000_glyco.cif"
                    shutil.copyfile(init_preds["glyco"].cif_path, dst0)
                    step0_ckpt_cif = str(dst0)
            traj0 = _save_trajectory_step(cfg, run_dir, 0, True, init_preds)
            shutil.rmtree(init_work, ignore_errors=True)

            seq_sig = _seq_signature(cur_seqs)
            step0_rec = {
                "step": 0,
                "accepted": True,
                "reason": "init",
                "temperature": float(cfg.get("T_init", 0.05)),
                "n_mut": 0,
                "mutations": "none",
                "sequence": seq_sig,
                "protomers": dict(cur_seqs),
                "cys_cnt": sum(s.count("C") for s in cur_seqs.values()),
                "pro_cnt": sum(s.count("P") for s in cur_seqs.values()),
                "sequon_cnt": sum(sequon_count(s) for s in cur_seqs.values()),
                "loss": float(cur_eval["loss"]),
                "loss_cur": float(cur_eval["loss"]),
                "best_loss": float(best_eval["loss"]),
                "J": float(cur_eval["J"]),
                "J_cur": float(cur_eval["J"]),
                "best_J": float(best_eval["J"]),
                "delta_J": 0.0,
                "p_accept": 1.0,
                "bare_evaluated": True,
                "n_improvements": 0,
                "distinct_improve_seeds": 0,
                "marginal_gain_per_accepted_step": 0.0,
                "stop_reason": None,
                "states": cur_eval["states"],
                "t_step_s": sum(p.wall_s for p in init_preds.values()),
            }
            if step0_ckpt_cif is not None:
                step0_rec["glyco_cif"] = step0_ckpt_cif
            for extra_k in _EXTRA_LOG_KEYS:
                if extra_k in cur_eval:
                    step0_rec[extra_k] = cur_eval[extra_k]
            if traj0:
                step0_rec["traj_cifs"] = traj0
            _append_jsonl(steps_jsonl, step0_rec)
            _write_json_atomic(
                state_json,
                {
                    "step_done": 0,
                    "cur_seqs": cur_seqs,
                    "cur_eval": cur_eval,
                    "best_seqs": best_seqs,
                    "best_eval": best_eval,
                    "best_clean_seqs": best_clean_seqs,
                    "best_clean_eval": best_clean_eval,
                    "mutable_masks": mutable_masks,
                    "core_positions": core_positions,
                    "ref_cifs": ref_paths,
                    "cur_cifs": cur_cifs,
                    "cur_eval_seed_pair": list(cur_eval_seed_pair) if cur_eval_seed_pair is not None else None,
                    "baseline_score": float(baseline_score),
                    "baseline_initialized": bool(baseline_initialized),
                    "seed_best_scores": {str(k): float(v) for k, v in seed_best_scores.items()},
                    "improvement_history": [list(item) for item in improvement_history],
                    "best_j_meaningful": float(best_j_meaningful),
                    "last_meaningful_improve_step": int(last_meaningful_improve_step),
                    "best_kill_metric_val": float(best_kill_metric_val),
                },
            )
            log(
                f"INIT job={job} states={[s['name'] for s in state_specs]} "
                f"mutable_lens={ {k: len(v) for k, v in mutable_masks.items()} } "
                f"core_len={len(core_positions)} J={cur_eval['J']:.4f} loss={cur_eval['loss']:.4f}"
            )
            step0 = 1

        steps_completed = max(0, step0 - 1)
        stop_status = f"COMPLETED_STEP_{total_steps}"

        # W11-51: Hard Step-0 AF3 preflight gate (abort cleanly before wasting 60-250 MCMC steps on unbound/clashing seeds)
        preflight_step0_failed = False
        preflight_reasons: list[str] = []
        if steps_completed == 0:
            pf_min_c45 = int(cfg.get("preflight_step0_min_c45", 0) or 0)
            pf_max_fb_raw = cfg.get("preflight_step0_max_full_bare")
            pf_max_fb = None if pf_max_fb_raw is None else int(pf_max_fb_raw)
            s0_c45 = int(cur_eval.get("glycan_contacts_45", 0) or 0)
            s0_fb = int(cur_eval.get("full_bare_clash_atoms", 0) or 0)
            if pf_min_c45 > 0 and s0_c45 < pf_min_c45:
                preflight_reasons.append(f"glycan_contacts_45={s0_c45} < {pf_min_c45}")
            if pf_max_fb is not None and s0_fb > pf_max_fb:
                preflight_reasons.append(f"full_bare_clash_atoms={s0_fb} > {pf_max_fb}")
            if preflight_reasons:
                preflight_step0_failed = True
                stop_status = "PREFLIGHT_STEP0_FAIL"
                log(
                    f"PREFLIGHT_STEP0_FAIL job={job} {'; '.join(preflight_reasons)}; "
                    f"exiting cleanly after step 0 without running {total_steps} MCMC steps"
                )

        primary_p = protomers[0]
        t_run0 = time.time()
        n_prop_cfg = int(cfg.get("proposals_per_step", 1))
        force_map = cfg.get("force_proposals") or {}
        lazy_apo_specs = [
            sp
            for sp in state_specs
            if str(sp["name"]) == "apo" or bool(sp.get("is_apo", False))
        ]
        lazy_neg_specs = [
            sp
            for sp in state_specs
            if sp not in lazy_apo_specs
            and (str(sp["name"]) in ("bare", "decoy_n523") or bool(sp.get("lazy", False)))
        ]
        eager_specs = [
            sp for sp in state_specs if sp not in lazy_neg_specs and sp not in lazy_apo_specs
        ]
        lazy_neg_names = [str(sp["name"]) for sp in lazy_neg_specs]
        lazy_apo_names = [str(sp["name"]) for sp in lazy_apo_specs]
        has_bare = any(str(sp["name"]) == "bare" for sp in state_specs)
        has_decoy_n523 = any(str(sp["name"]) == "decoy_n523" for sp in state_specs)
        has_apo = len(lazy_apo_specs) > 0
        can_lazy_neg = lazy_bare_interval > 1 and len(lazy_neg_specs) >= 1 and len(eager_specs) >= 1
        can_lazy_apo = lazy_apo_interval > 1 and len(lazy_apo_specs) >= 1 and len(eager_specs) >= 1
        can_any_lazy = can_lazy_neg or can_lazy_apo

        for step in ([] if preflight_step0_failed else range(step0, total_steps + 1)):
            t_s0 = time.time()
            # Cure rotating-seed high-watermark ratchet: whenever rotating seed_pool switches epoch,
            # re-evaluate `cur_seqs` on the new (s1, s2) pair for apples-to-apples Metropolis delta_J.
            if has_seed_pool:
                epoch_s1, epoch_s2 = resolve_eval_seeds(cfg, seed, step, 0)
                if cur_eval_seed_pair != (int(epoch_s1), int(epoch_s2)):
                    t_re0 = time.time()
                    old_j_re = float(cur_eval["J"])
                    re_work = work_root / f"step_{step:04d}_seed_reeval"

                    def _eval_epoch_seqs(
                        seq_map: Mapping[str, str], wdir: Path, tag_pfx: str
                    ) -> tuple[dict[str, Any], dict[str, AF3Prediction]]:
                        preds_e = predictor.predict_all(
                            seq_map, seed=epoch_s1, work_dir=wdir, tag=f"{tag_pfx}_s1"
                        )
                        ev_e = evaluate_multistate(
                            state_specs,
                            preds_e,
                            ref_cxs,
                            core_positions,
                            cfg,
                            ctld_ref=ctld_ref,
                            full_bare_steric_map=full_bare_steric_map,
                            protomer_seqs=seq_map,
                        )
                        ev_e["eval_seed_s1"] = int(epoch_s1)
                        ev_e["two_seed_evaluated"] = False
                        if lazy_two_seed and not _is_hard_fail_eval(cfg, ev_e):
                            preds_e2 = predictor.predict_all(
                                seq_map, seed=epoch_s2, work_dir=wdir / "s2", tag=f"{tag_pfx}_s2"
                            )
                            ev_e2 = evaluate_multistate(
                                state_specs,
                                preds_e2,
                                ref_cxs,
                                core_positions,
                                cfg,
                                ctld_ref=ctld_ref,
                                full_bare_steric_map=full_bare_steric_map,
                                protomer_seqs=seq_map,
                            )
                            ev_e, preds_e = _combine_two_seed_eval(
                                ev_e, preds_e, ev_e2, preds_e2, epoch_s1, epoch_s2
                            )
                        ev_e["bare_evaluated"] = True
                        ev_e["decoy_n523_evaluated"] = bool(has_decoy_n523)
                        ev_e["apo_evaluated"] = bool(has_apo)
                        return ev_e, preds_e

                    re_eval, re_preds = _eval_epoch_seqs(cur_seqs, re_work, f"s{step}_reeval")
                    re_hard_fail = _is_hard_fail_eval(cfg, re_eval)
                    if re_hard_fail:
                        anchor_seqs = dict(best_clean_seqs) if best_clean_seqs is not None else dict(best_seqs)
                        if _seq_signature(anchor_seqs) != _seq_signature(cur_seqs):
                            anc_eval, anc_preds = _eval_epoch_seqs(
                                anchor_seqs, re_work / "best", f"s{step}_reeval_best"
                            )
                            if not _is_hard_fail_eval(cfg, anc_eval):
                                cur_seqs = anchor_seqs
                                re_eval, re_preds = anc_eval, anc_preds
                                re_hard_fail = False
                                log(
                                    f"SEED_ROTATE_REEVAL_REVERT_BEST step={step} seeds=({epoch_s1},{epoch_s2}) "
                                    f"J={re_eval['J']:.4f}"
                                )

                    cur_eval_seed_pair = (int(epoch_s1), int(epoch_s2))
                    ep_s1_key = int(epoch_s1)
                    if not re_hard_fail:
                        cur_eval = dict(re_eval)
                        re_score = float(re_eval["J"])
                        if ep_s1_key not in seed_best_scores:
                            seed_best_scores[ep_s1_key] = re_score
                        else:
                            seed_best_scores[ep_s1_key] = max(float(seed_best_scores[ep_s1_key]), re_score)
                        cur_cifs.update(_copy_state_cifs(re_preds, run_dir, "cur"))
                    else:
                        if ep_s1_key in seed_best_scores and float(seed_best_scores[ep_s1_key]) <= -1e5:
                            seed_best_scores.pop(ep_s1_key, None)
                        if not _is_hard_fail_eval(cfg, cur_eval):
                            log(
                                f"SEED_ROTATE_REEVAL_HARD_FAIL step={step} seeds=({epoch_s1},{epoch_s2}) "
                                f"re_J={re_eval['J']:.4f} kept_valid_cur_J={cur_eval['J']:.4f}"
                            )
                    shutil.rmtree(re_work, ignore_errors=True)

                    T_re = temperature(
                        step,
                        t_init=float(cfg.get("T_init", 0.05)),
                        half_life=float(cfg.get("half_life", 50.0)),
                        schedule=str(cfg.get("temp_schedule", "exp")),
                        total_steps=total_steps,
                        t_final=t_final_eff,
                    )
                    reeval_rec = {
                        "step": step,
                        "is_reeval": True,
                        "accepted": False,
                        "reason": "seed_rotate_reeval",
                        "temperature": float(T_re),
                        "n_mut": 0,
                        "mutations": "none",
                        "sequence": _seq_signature(cur_seqs),
                        "proposed_sequence": _seq_signature(cur_seqs),
                        "protomers": dict(cur_seqs),
                        "cys_cnt": sum(s.count("C") for s in cur_seqs.values()),
                        "pro_cnt": sum(s.count("P") for s in cur_seqs.values()),
                        "sequon_cnt": sum(sequon_count(s) for s in cur_seqs.values()),
                        "loss": float(re_eval["loss"]),
                        "loss_cur": float(cur_eval["loss"]),
                        "best_loss": float(best_eval["loss"]),
                        "J": float(re_eval["J"]),
                        "J_cur": float(cur_eval["J"]),
                        "best_J": float(best_eval["J"]),
                        "delta_J": float(re_eval["J"]) - old_j_re,
                        "p_accept": 0.0,
                        "bare_evaluated": True,
                        "states": re_eval["states"],
                        "t_step_s": time.time() - t_re0,
                    }
                    for extra_k in _EXTRA_LOG_KEYS:
                        if extra_k in re_eval:
                            reeval_rec[extra_k] = re_eval[extra_k]
                    _append_jsonl(steps_jsonl, reeval_rec)
                    log(
                        f"SEED_ROTATE_REEVAL step={step} seeds=({epoch_s1},{epoch_s2}) "
                        f"J={old_j_re:.4f}->{re_eval['J']:.4f} (best={best_eval['J']:.4f}) "
                        f"t={time.time() - t_re0:.1f}s"
                    )
                    t_s0 = time.time()
            if mask_refresh_interval > 0 and step % mask_refresh_interval == 0:
                refreshed_cxs = _load_coords_by_state(state_specs, cur_cifs)
                if refreshed_cxs:
                    mutable_masks = _compute_mutable_masks_from_coords(
                        cfg, state_specs, refreshed_cxs, cur_seqs, has_fixed_partner
                    )
                    core_positions = compute_core_positions(
                        len(cur_seqs[primary_p]), mutable_masks[primary_p]
                    )
                    log(
                        f"MASK_REFRESH step={step} mutable_lens="
                        f"{ {k: len(v) for k, v in mutable_masks.items()} }"
                    )

            step_rng = np.random.default_rng(_step_seed(seed, step, 1))
            acc_rng = np.random.default_rng(_step_seed(seed, step, 2))
            T = temperature(
                step,
                t_init=float(cfg.get("T_init", 0.05)),
                half_life=float(cfg.get("half_life", 50.0)),
                schedule=str(cfg.get("temp_schedule", "exp")),
                total_steps=total_steps,
                t_final=t_final_eff,
            )
            n_mut = mutation_count(step, total_steps, str(cfg.get("mutation_rate", "3-1")), rng=step_rng)

            # Build proposals (forced -> periodic MPNN non-interface projection -> standard proposals)
            candidates: list[tuple[dict[str, str], str, str, str | None]] = []
            forced = force_map.get(step) or force_map.get(str(step))
            if forced:
                val_ex = "" if allow_init_forbidden else exclude_aa
                val_seq = False if allow_init_forbidden else forbid_sequon
                for f_item in forced:
                    cand_seqs = dict(cur_seqs)
                    if isinstance(f_item, Mapping):
                        cand_seqs.update({k: str(v).strip().upper() for k, v in f_item.items()})
                    else:
                        cand_seqs[primary_p] = str(f_item).strip().upper()
                    for pk, sv in cand_seqs.items():
                        validate_binder_seq(
                            sv, f"forced proposal {pk}", exclude_aa=val_ex, forbid_sequon=val_seq
                        )
                    mut_str = ";".join(
                        f"{pk}:{mutation_string(cur_seqs[pk], cand_seqs[pk])}"
                        if len(protomers) > 1
                        else mutation_string(cur_seqs[pk], cand_seqs[pk])
                        for pk in protomers
                    )
                    candidates.append((cand_seqs, mut_str, "forced", None))
            elif (
                mpnn_project_interval > 0
                and mpnn_projector is not None
                and (step % mpnn_project_interval == 0)
            ):
                s0_name = str(state_specs[0]["name"])
                cur_struct = run_dir / f"cur_{s0_name}.cif"
                best_struct = run_dir / f"best_{s0_name}.cif"
                ref_struct = cur_struct if cur_struct.exists() else best_struct
                s0_prots = [
                    c for c in (state_specs[0].get("chains") or [])
                    if c.get("type", "protein") == "protein"
                ]
                matching_cids = [
                    str(c["id"]) for c in s0_prots
                    if str(c.get("protomer") or c["id"]) == primary_p
                ]
                design_cid = matching_cids[0] if matching_cids else (str(s0_prots[-1]["id"]) if s0_prots else "B")
                # Interface residues stay locked; only non-interface scaffold/surface residues are projected
                fixed_iface = list(mutable_masks[primary_p])
                if ref_struct.exists():
                    try:
                        ref_cx_proj = load_structure(
                            ref_struct,
                            glycan_chain_ids=state_glycan_chain_ids(state_specs[0]),
                        )
                        iface_now = compute_interface_mask(
                            ref_cx_proj,
                            interface_dist=float(cfg.get("mpnn_project_interface_dist", 6.0)),
                            mutable_chain=design_cid,
                        )
                        if iface_now:
                            fixed_iface = sorted(set(fixed_iface) | set(iface_now))
                    except OSError:
                        pass
                proj_res = mpnn_projector.project(
                    ref_struct if ref_struct.exists() else None,
                    cur_seqs[primary_p],
                    fixed_iface,
                    seed=_step_seed(seed, step, 77),
                    design_chain=design_cid,
                    exclude_aa=exclude_aa,
                    forbid_sequon=forbid_sequon,
                    tmp_dir=str(cfg.get("tmp_root", "<DATA_ROOT>/tmp")),
                )
                if proj_res is not None:
                    cand_seqs = dict(cur_seqs)
                    cand_seqs[primary_p] = proj_res["seq"]
                    mut_str = (
                        f"{primary_p}:{proj_res['muts']}" if len(protomers) > 1 else proj_res["muts"]
                    )
                    candidates.append((cand_seqs, mut_str, "mpnn_project", proj_res.get("source")))
                else:
                    avail = (
                        mpnn_projector.is_available()
                        if hasattr(mpnn_projector, "is_available")
                        else True
                    )
                    log(
                        f"WARN MPNN_PROJECT step={step} returned None "
                        f"(available={avail}, struct={ref_struct}); falling back to standard proposal"
                    )

            if not candidates:
                for k in range(n_prop_cfg):
                    cand_seqs = dict(cur_seqs)
                    target_p = protomers[int(step_rng.integers(0, len(protomers)))]
                    s0_name = str(state_specs[0]["name"])
                    cur_struct = run_dir / f"cur_{s0_name}.cif"
                    best_struct = run_dir / f"best_{s0_name}.cif"
                    ref_struct = cur_struct if cur_struct.exists() else best_struct
                    s0_prots = [
                        c for c in (state_specs[0].get("chains") or [])
                        if c.get("type", "protein") == "protein"
                    ]
                    matching_cids = [
                        str(c["id"]) for c in s0_prots
                        if str(c.get("protomer") or c["id"]) == target_p
                    ]
                    design_cid = matching_cids[0] if matching_cids else (str(s0_prots[-1]["id"]) if s0_prots else "B")
                    fixed_cids = [str(c["id"]) for c in s0_prots if str(c["id"]) != design_cid]
                    prop = propose_mutant(
                        step_rng,
                        cur_seqs[target_p],
                        mutable_masks[target_p],
                        n_mut=n_mut,
                        method=str(cfg.get("mutation_method", "blosum")),
                        blosum_temp=float(cfg.get("blosum_temp", 1.0)),
                        p_nonint=float(cfg.get("p_nonint", 0.0)),
                        exclude_aa=exclude_aa,
                        forbid_sequon=forbid_sequon,
                        mpnn=mpnn,
                        struct_path=ref_struct if ref_struct.exists() else None,
                        tmp_dir=str(cfg.get("tmp_root", "<DATA_ROOT>/tmp")),
                        seed=_step_seed(seed, step, 10 + k),
                        design_chain=design_cid,
                        fixed_chains=fixed_cids,
                        allow_cur_forbidden=allow_init_forbidden,
                        wf_cap_frac=wf_cap_frac,
                        w_max_count=w_max_count,
                        step=step,
                    )
                    cand_seqs[target_p] = prop["seq"]
                    mut_str = (
                        f"{target_p}:{prop['muts']}" if len(protomers) > 1 else prop["muts"]
                    )
                    candidates.append((cand_seqs, mut_str, prop["method"], prop.get("source")))

            # Score all proposals via persistent AF3 predictor (with independent lazy bare/apo + lazy 2-seed min(s1,s2))
            scored_cands: list[
                tuple[
                    float,
                    dict[str, str],
                    dict[str, Any],
                    dict[str, AF3Prediction],
                    str,
                    bool,
                    bool,
                    bool,
                    bool,
                    int,
                    Path,
                    str,
                    str,
                    str | None,
                ]
            ] = []
            step_work = work_root / f"step_{step:04d}"
            for k, (cand_seqs, mut_str, meth, prop_source) in enumerate(candidates):
                cand_seed, cand_seed_s2 = resolve_eval_seeds(cfg, seed, step, k)
                cand_wdir = step_work / f"p{k}"
                cand_tag = f"s{step}_p{k}"
                neg_evaluated = True
                apo_evaluated = has_apo
                cur_states = cur_eval.get("states", {})

                can_use_lazy_now = (
                    can_any_lazy
                    and (not can_lazy_neg or all(sn in cur_states for sn in lazy_neg_names))
                    and (not can_lazy_apo or all(sn in cur_states for sn in lazy_apo_names))
                )

                if can_use_lazy_now:
                    preds: dict[str, AF3Prediction] = {}
                    eager_ctx: dict[str, dict[str, Any]] = {}
                    for sp in eager_specs:
                        sn = str(sp["name"])
                        p_st = predictor.predict_state(
                            sp, cand_seqs, seed=cand_seed, work_dir=cand_wdir, tag=cand_tag
                        )
                        preds[sn] = p_st
                        eager_ctx[sn] = extract_state_context(
                            sp,
                            p_st,
                            ref_cxs.get(sn) if ref_cxs else None,
                            core_positions,
                            cfg,
                            ctld_ref=ctld_ref,
                            full_bare_steric_map=full_bare_steric_map,
                        )
                    # Evaluate non-lazy negative / apo states eagerly if their own interval is <= 1
                    if not can_lazy_neg:
                        for sp in lazy_neg_specs:
                            sn = str(sp["name"])
                            p_st = predictor.predict_state(
                                sp, cand_seqs, seed=cand_seed, work_dir=cand_wdir, tag=cand_tag
                            )
                            preds[sn] = p_st
                            eager_ctx[sn] = extract_state_context(
                                sp,
                                p_st,
                                ref_cxs.get(sn) if ref_cxs else None,
                                core_positions,
                                cfg,
                                ctld_ref=ctld_ref,
                                full_bare_steric_map=full_bare_steric_map,
                            )
                    if not can_lazy_apo:
                        for sp in lazy_apo_specs:
                            sn = str(sp["name"])
                            p_st = predictor.predict_state(
                                sp, cand_seqs, seed=cand_seed, work_dir=cand_wdir, tag=cand_tag
                            )
                            preds[sn] = p_st
                            eager_ctx[sn] = extract_state_context(
                                sp,
                                p_st,
                                ref_cxs.get(sn) if ref_cxs else None,
                                core_positions,
                                cfg,
                                ctld_ref=ctld_ref,
                                full_bare_steric_map=full_bare_steric_map,
                            )

                    prov_ctx = dict(eager_ctx)
                    if can_lazy_neg:
                        for sn in lazy_neg_names:
                            prov_ctx[sn] = dict(cur_states[sn])
                    if can_lazy_apo:
                        for sn in lazy_apo_names:
                            prov_ctx[sn] = dict(cur_states[sn])

                    ev_prov = evaluate_multistate(
                        state_specs,
                        preds,
                        ref_cxs,
                        core_positions,
                        cfg,
                        ctld_ref=ctld_ref,
                        full_bare_steric_map=full_bare_steric_map,
                        protomer_seqs=cand_seqs,
                        precomputed_state_ctx=prov_ctx,
                    )
                    glyco_improved = (
                        float(ev_prov["J"]) > float(cur_eval["J"])
                        or float(ev_prov["J"]) > float(best_eval["J"])
                    )
                    if not glyco_improved and "glyco" in eager_ctx and "glyco" in cur_states:
                        g_new = eager_ctx["glyco"]
                        g_cur = cur_states["glyco"]
                        glyco_improved = (
                            float(g_new["ipsae_min"]) > float(g_cur["ipsae_min"])
                            or float(g_new["iptm"]) > float(g_cur["iptm"])
                            or float(g_new.get("glycan_iptm", 0.0)) > float(g_cur.get("glycan_iptm", 0.0))
                            or float(g_new.get("ipsae_glycan_min", 0.0)) > float(g_cur.get("ipsae_glycan_min", 0.0))
                        )

                    need_neg = (not can_lazy_neg) or (step % lazy_bare_interval == 0) or glyco_improved
                    need_apo = (not can_lazy_apo) or (step % lazy_apo_interval == 0) or glyco_improved
                    ran_extra = False
                    precomp_final: dict[str, dict[str, Any]] = dict(eager_ctx)
                    if can_lazy_neg:
                        if need_neg:
                            for sp in lazy_neg_specs:
                                sn = str(sp["name"])
                                preds[sn] = predictor.predict_state(
                                    sp, cand_seqs, seed=cand_seed, work_dir=cand_wdir, tag=cand_tag
                                )
                            ran_extra = True
                            neg_evaluated = True
                        else:
                            for sn in lazy_neg_names:
                                precomp_final[sn] = dict(cur_states[sn])
                            neg_evaluated = False
                    if can_lazy_apo:
                        if need_apo:
                            for sp in lazy_apo_specs:
                                sn = str(sp["name"])
                                preds[sn] = predictor.predict_state(
                                    sp, cand_seqs, seed=cand_seed, work_dir=cand_wdir, tag=cand_tag
                                )
                            ran_extra = True
                            apo_evaluated = True
                        else:
                            for sn in lazy_apo_names:
                                precomp_final[sn] = dict(cur_states[sn])
                            apo_evaluated = False

                    if ran_extra:
                        ev = evaluate_multistate(
                            state_specs,
                            preds,
                            ref_cxs,
                            core_positions,
                            cfg,
                            ctld_ref=ctld_ref,
                            full_bare_steric_map=full_bare_steric_map,
                            protomer_seqs=cand_seqs,
                            precomputed_state_ctx=precomp_final,
                        )
                    else:
                        ev = ev_prov
                else:
                    preds = predictor.predict_all(
                        cand_seqs,
                        seed=cand_seed,
                        work_dir=cand_wdir,
                        tag=cand_tag,
                    )
                    ev = evaluate_multistate(
                        state_specs,
                        preds,
                        ref_cxs,
                        core_positions,
                        cfg,
                        ctld_ref=ctld_ref,
                        full_bare_steric_map=full_bare_steric_map,
                        protomer_seqs=cand_seqs,
                    )
                    neg_evaluated = True
                    apo_evaluated = has_apo

                ev["eval_seed_s1"] = int(cand_seed)
                ev["two_seed_evaluated"] = False

                # Phase 2 Fix 1: Lazy 2-seed min(s1, s2) gating on improvement or glycan_iptm >= two_seed_gate_iptm
                if lazy_two_seed and not (
                    bool(cfg.get("hard_reject_stereo_hack", False)) and bool(ev.get("stereo_hard_fail", False))
                ):
                    s1_improved = (
                        float(ev["loss"]) < float(cur_eval["loss"])
                        or float(ev["loss"]) < float(best_eval["loss"])
                    )
                    s1_gly_iptm = float(ev.get("glycan_iptm", 0.0) or 0.0)
                    if s1_improved or s1_gly_iptm >= two_seed_gate_iptm:
                        # Ensure bare/apo are also evaluated on s1 if they were skipped before comparing s1 vs s2
                        if not neg_evaluated and lazy_neg_specs:
                            for sp in lazy_neg_specs:
                                sn = str(sp["name"])
                                preds[sn] = predictor.predict_state(
                                    sp, cand_seqs, seed=cand_seed, work_dir=cand_wdir, tag=cand_tag
                                )
                            neg_evaluated = True
                        if has_apo and not apo_evaluated and lazy_apo_specs:
                            for sp in lazy_apo_specs:
                                sn = str(sp["name"])
                                preds[sn] = predictor.predict_state(
                                    sp, cand_seqs, seed=cand_seed, work_dir=cand_wdir, tag=cand_tag
                                )
                            apo_evaluated = True
                        if len(preds) == len(state_specs):
                            ev = evaluate_multistate(
                                state_specs,
                                preds,
                                ref_cxs,
                                core_positions,
                                cfg,
                                ctld_ref=ctld_ref,
                                full_bare_steric_map=full_bare_steric_map,
                                protomer_seqs=cand_seqs,
                            )
                        preds_s2 = predictor.predict_all(
                            cand_seqs,
                            seed=cand_seed_s2,
                            work_dir=cand_wdir / "s2",
                            tag=f"{cand_tag}_s2",
                        )
                        ev_s2 = evaluate_multistate(
                            state_specs,
                            preds_s2,
                            ref_cxs,
                            core_positions,
                            cfg,
                            ctld_ref=ctld_ref,
                            full_bare_steric_map=full_bare_steric_map,
                            protomer_seqs=cand_seqs,
                        )
                        ev, preds = _combine_two_seed_eval(
                            ev, preds, ev_s2, preds_s2, cand_seed, cand_seed_s2
                        )
                        neg_evaluated = True
                        apo_evaluated = has_apo

                bare_evaluated = neg_evaluated if has_bare else True
                decoy_n523_evaluated = bool(neg_evaluated and has_decoy_n523)
                scored_cands.append(
                    (
                        float(ev["loss"]),
                        cand_seqs,
                        ev,
                        preds,
                        mut_str,
                        neg_evaluated,
                        bare_evaluated,
                        decoy_n523_evaluated,
                        apo_evaluated,
                        cand_seed,
                        cand_wdir,
                        cand_tag,
                        meth,
                        prop_source,
                    )
                )

            scored_cands.sort(key=lambda item: item[0])
            (
                loss_new,
                cand_seqs,
                new_eval,
                new_preds,
                mut_str,
                neg_evaluated,
                bare_evaluated,
                decoy_n523_evaluated,
                apo_evaluated,
                best_cand_seed,
                best_cand_wdir,
                best_cand_tag,
                meth,
                prop_source,
            ) = scored_cands[0]

            if _is_hard_fail_eval(cfg, new_eval):
                acc, reason, p_acc = False, "stereo_hard_reject", 0.0
            else:
                acc, reason, p_acc, _ = metropolis_accept(
                    loss_new, float(cur_eval["loss"]), T, float(cfg.get("margin", 0.0)), acc_rng
                )
            delta_j = float(new_eval["J"]) - float(cur_eval["J"])
            loss_cur_before = float(cur_eval["loss"])
            j_cur_before = float(cur_eval["J"])

            if acc:
                val_ex = "" if allow_init_forbidden else exclude_aa
                val_seq = False if allow_init_forbidden else forbid_sequon
                for pk, sv in cand_seqs.items():
                    validate_binder_seq(
                        sv, f"accepted {pk}", exclude_aa=val_ex, forbid_sequon=val_seq
                    )
                is_clean_cand = _is_clean_protomers(
                    cand_seqs, exclude_aa=exclude_aa, forbid_sequon=forbid_sequon
                )
                need_clean_neg = not neg_evaluated and bool(lazy_neg_specs)
                need_clean_apo = has_apo and not apo_evaluated and bool(lazy_apo_specs)
                if (
                    (need_clean_neg or need_clean_apo)
                    and is_clean_cand
                    and (
                        best_clean_eval is None
                        or float(new_eval["loss"]) < float(best_clean_eval["loss"])
                    )
                ):
                    if need_clean_neg:
                        for sp in lazy_neg_specs:
                            sn = str(sp["name"])
                            new_preds[sn] = predictor.predict_state(
                                sp,
                                cand_seqs,
                                seed=best_cand_seed,
                                work_dir=best_cand_wdir,
                                tag=best_cand_tag,
                            )
                        neg_evaluated = True
                        bare_evaluated = True
                        decoy_n523_evaluated = bool(has_decoy_n523)
                    if need_clean_apo:
                        for sp in lazy_apo_specs:
                            sn = str(sp["name"])
                            new_preds[sn] = predictor.predict_state(
                                sp,
                                cand_seqs,
                                seed=best_cand_seed,
                                work_dir=best_cand_wdir,
                                tag=best_cand_tag,
                            )
                        apo_evaluated = True
                    new_eval = evaluate_multistate(
                        state_specs,
                        new_preds,
                        ref_cxs,
                        core_positions,
                        cfg,
                        ctld_ref=ctld_ref,
                        full_bare_steric_map=full_bare_steric_map,
                        protomer_seqs=cand_seqs,
                    )
                    delta_j = float(new_eval["J"]) - j_cur_before

                new_eval["bare_evaluated"] = bool(bare_evaluated)
                new_eval["decoy_n523_evaluated"] = bool(decoy_n523_evaluated)
                new_eval["apo_evaluated"] = bool(apo_evaluated)
                cur_seqs = dict(cand_seqs)
                cur_eval = dict(new_eval)
                cur_cifs.update(_copy_state_cifs(new_preds, run_dir, "cur"))
                is_stereo_hard_fail = bool(cfg.get("hard_reject_stereo_hack", False)) and bool(
                    new_eval.get("stereo_hard_fail", False)
                )
                if not is_stereo_hard_fail and float(new_eval["loss"]) < float(best_eval["loss"]):
                    best_seqs = dict(cand_seqs)
                    best_eval = dict(new_eval)
                    _copy_state_cifs(new_preds, run_dir, "best")
                if is_clean_cand and not is_stereo_hard_fail:
                    if best_clean_eval is None or float(new_eval["loss"]) < float(best_clean_eval["loss"]):
                        best_clean_seqs = dict(cand_seqs)
                        best_clean_eval = dict(new_eval)
                        _copy_state_cifs(new_preds, run_dir, "best_clean")
                step_ckpt_cif: str | None = None
                if (
                    bool(cfg.get("save_accepted_cifs", False))
                    and neg_evaluated
                    and is_clean_cand
                    and "glyco" in new_preds
                    and Path(new_preds["glyco"].cif_path).exists()
                ):
                    ckpt_dir = run_dir / "checkpoints"
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    dst_c = ckpt_dir / f"step_{step:04d}_glyco.cif"
                    shutil.copyfile(new_preds["glyco"].cif_path, dst_c)
                    step_ckpt_cif = str(dst_c)
            else:
                new_eval["bare_evaluated"] = bool(bare_evaluated)
                new_eval["decoy_n523_evaluated"] = bool(decoy_n523_evaluated)
                new_eval["apo_evaluated"] = bool(apo_evaluated)
                step_ckpt_cif = None

            traj_cifs = _save_trajectory_step(cfg, run_dir, step, bool(acc), new_preds)
            shutil.rmtree(step_work, ignore_errors=True)

            # Workstream 1B + Blocker 3 + Argon-1 sentinel fix:
            # Never compare against sentinel (-1e5/-1e6) floors or pollute improvement_history with +1e6 recovery jumps.
            if acc and not _is_hard_fail_eval(cfg, new_eval):
                cand_score = float(new_eval["J"])
                active_seed = int(best_cand_seed)
                if not baseline_initialized or float(best_score_plateau) <= -1e5:
                    baseline_score = cand_score
                    best_score_plateau = cand_score
                    seed_best_scores[active_seed] = cand_score
                    baseline_initialized = True
                elif has_seed_pool:
                    seed_wm = seed_best_scores.get(active_seed)
                    if seed_wm is None or float(seed_wm) <= -1e5:
                        seed_best_scores[active_seed] = cand_score
                        best_score_plateau = max(float(best_score_plateau), cand_score)
                    elif cand_score > float(seed_wm) + 1e-6:
                        step_gain = cand_score - float(seed_wm)
                        seed_best_scores[active_seed] = cand_score
                        best_score_plateau = max(float(best_score_plateau), cand_score)
                        improvement_history.append((int(step), float(cand_score), active_seed, float(step_gain)))
                        last_meaningful_improve_step = int(step)
                elif cand_score > float(best_score_plateau) + 1e-6:
                    step_gain = cand_score - float(best_score_plateau)
                    best_score_plateau = cand_score
                    seed_best_scores[active_seed] = cand_score
                    improvement_history.append((int(step), float(cand_score), active_seed, float(step_gain)))
                    last_meaningful_improve_step = int(step)
                if cand_score >= float(best_j_meaningful) + plateau_min_delta:
                    best_j_meaningful = cand_score
            plat_stats = evaluate_marginal_gain_plateau(
                step=step,
                baseline_score=baseline_score,
                improvement_history=improvement_history,
                last_improve_step=last_meaningful_improve_step,
                max_zero_improve_steps=max_zero_improve_steps,
                min_steps=min_steps,
                min_improvements_for_plateau=min_improvements_for_plateau,
                plateau_improve_window=plateau_improve_window,
                plateau_marginal_gain=plateau_marginal_gain,
                plateau_min_distinct_seeds=plateau_min_distinct_seeds,
                plateau_tail_patience=plateau_tail_patience,
                max_no_improve_steps=max_no_improve_steps,
            )
            best_kill_metric_val = max(
                float(best_kill_metric_val),
                _extract_kill_metric(new_eval, early_kill_metric),
            )
            steps_completed = int(step)
            step_stop_reason = str(plat_stats["stop_reason"]) if (plateau_enabled and plat_stats["should_stop"]) else None

            rec: dict[str, Any] = {
                "step": step,
                "accepted": bool(acc),
                "reason": reason,
                "temperature": float(T),
                "n_mut": int(n_mut),
                "mutations": mut_str,
                "sequence": _seq_signature(cur_seqs),
                "proposed_sequence": _seq_signature(cand_seqs),
                "protomers": dict(cur_seqs),
                "cys_cnt": sum(s.count("C") for s in cur_seqs.values()),
                "pro_cnt": sum(s.count("P") for s in cur_seqs.values()),
                "sequon_cnt": sum(sequon_count(s) for s in cur_seqs.values()),
                "loss": float(new_eval["loss"]),
                "loss_cur": float(cur_eval["loss"]),
                "best_loss": float(best_eval["loss"]),
                "J": float(new_eval["J"]),
                "J_cur": float(cur_eval["J"]),
                "best_J": float(best_eval["J"]),
                "best_J_meaningful": float(best_j_meaningful),
                "last_meaningful_improve_step": int(last_meaningful_improve_step),
                "steps_since_meaningful_improve": int(step - last_meaningful_improve_step),
                "n_improvements": int(plat_stats["n_improvements"]),
                "distinct_improve_seeds": int(plat_stats["distinct_improve_seeds"]),
                "marginal_gain_per_accepted_step": float(plat_stats["marginal_gain_per_accepted_step"]),
                "stop_reason": step_stop_reason,
                "delta_J": float(delta_j),
                "p_accept": float(p_acc),
                "bare_evaluated": bool(bare_evaluated),
                "mpnn_projected": bool(meth == "mpnn_project"),
                "states": new_eval["states"],
                "t_step_s": time.time() - t_s0,
            }
            if step_ckpt_cif is not None:
                rec["glyco_cif"] = step_ckpt_cif
            if traj_cifs:
                rec["traj_cifs"] = traj_cifs
            if mut_method_cfg == "ligand_mpnn_biased" or meth == "mpnn_project":
                mpnn_src = (
                    prop_source
                    or getattr(mpnn, "last_source", None)
                    or ("ligand_mpnn_biased" if meth == "ligand_mpnn_biased" else "carb_blosum_fallback")
                )
                rec["mutation_method"] = meth
                rec["mpnn_source"] = mpnn_src
            for extra_k in _EXTRA_LOG_KEYS:
                if extra_k in new_eval:
                    rec[extra_k] = new_eval[extra_k]

            _append_jsonl(steps_jsonl, rec)
            _write_json_atomic(
                state_json,
                {
                    "step_done": step,
                    "cur_seqs": cur_seqs,
                    "cur_eval": cur_eval,
                    "best_seqs": best_seqs,
                    "best_eval": best_eval,
                    "best_clean_seqs": best_clean_seqs,
                    "best_clean_eval": best_clean_eval,
                    "mutable_masks": mutable_masks,
                    "core_positions": core_positions,
                    "ref_cifs": ref_paths,
                    "cur_cifs": cur_cifs,
                    "cur_eval_seed_pair": list(cur_eval_seed_pair) if cur_eval_seed_pair is not None else None,
                    "baseline_score": float(baseline_score),
                    "baseline_initialized": bool(baseline_initialized),
                    "seed_best_scores": {str(k): float(v) for k, v in seed_best_scores.items()},
                    "improvement_history": [list(item) for item in improvement_history],
                    "best_j_meaningful": float(best_j_meaningful),
                    "last_meaningful_improve_step": int(last_meaningful_improve_step),
                    "best_kill_metric_val": float(best_kill_metric_val),
                },
            )
            tag = "ACCEPTED" if acc else "REJECTED"
            el = time.time() - t_run0
            pct = 100.0 * step / max(1, total_steps)
            src_info = f" src={rec['mpnn_source']}" if "mpnn_source" in rec else ""
            log(
                f"{tag} step={step}/{total_steps} ({pct:.1f}%) T={T:.4f} mut={mut_str}{src_info} "
                f"J={j_cur_before:.4f}->{new_eval['J']:.4f} (best={best_eval['J']:.4f}) "
                f"loss={loss_cur_before:.4f}->{new_eval['loss']:.4f} p={p_acc:.3f} elapsed={el:.1f}s"
            )

            # 1) Optional dead-seed early kill gate (preserved alongside plateau stopping)
            if (
                early_kill_step is not None
                and step == early_kill_step
                and float(best_kill_metric_val) < float(early_kill_min_value)
            ):
                stop_status = f"EARLY_KILLED_STEP_{step}"
                log(
                    f"{stop_status} metric={early_kill_metric} best={best_kill_metric_val:.4f} "
                    f"< {early_kill_min_value:.4f}"
                )
                break

            # 2) True marginal-gain plateau & stall stopping
            if plateau_enabled and plat_stats["should_stop"]:
                stop_status = str(plat_stats["stop_reason"])
                log(
                    f"{stop_status} step={step} n_improvements={plat_stats['n_improvements']} "
                    f"distinct_seeds={plat_stats['distinct_improve_seeds']} "
                    f"marginal_gain={plat_stats['marginal_gain_per_accepted_step']:.4f} "
                    f"steps_since_last={plat_stats['steps_since_last_improve']}"
                )
                break

        if not stop_status.startswith(
            (
                "PREFLIGHT_STEP0_FAIL",
                "EARLY_KILLED_STEP_",
                "STALLED_NO_IMPROVEMENT",
                "STALLED_AFTER_PROGRESS",
                "PLATEAU_CONVERGED",
            )
        ):
            stop_status = f"COMPLETED_STEP_{steps_completed}"

        final_plat_stats = evaluate_marginal_gain_plateau(
            step=steps_completed,
            baseline_score=baseline_score,
            improvement_history=improvement_history,
            last_improve_step=last_meaningful_improve_step,
            max_zero_improve_steps=max_zero_improve_steps,
            min_steps=min_steps,
            min_improvements_for_plateau=min_improvements_for_plateau,
            plateau_improve_window=plateau_improve_window,
            plateau_marginal_gain=plateau_marginal_gain,
            plateau_min_distinct_seeds=plateau_min_distinct_seeds,
            plateau_tail_patience=plateau_tail_patience,
            max_no_improve_steps=max_no_improve_steps,
        )

        best_cifs = {
            str(s["name"]): str(run_dir / f"best_{s['name']}.cif") for s in state_specs
        }
        best_clean_cifs = (
            {
                str(s["name"]): str(run_dir / f"best_clean_{s['name']}.cif")
                for s in state_specs
                if (run_dir / f"best_clean_{s['name']}.cif").exists()
            }
            if best_clean_seqs is not None
            else {}
        )
        best_summary: dict[str, Any] = {
            "job": job,
            "steps_completed": int(steps_completed),
            "stop_status": stop_status,
            "stop_reason": stop_status,
            "n_improvements": int(final_plat_stats["n_improvements"]),
            "distinct_improve_seeds": int(final_plat_stats["distinct_improve_seeds"]),
            "marginal_gain_per_accepted_step": float(final_plat_stats["marginal_gain_per_accepted_step"]),
            "best_j_meaningful": float(best_j_meaningful),
            "last_meaningful_improve_step": int(last_meaningful_improve_step),
            "best_sequence": _seq_signature(best_seqs),
            "best_protomers": best_seqs,
            "cys_cnt": sum(s.count("C") for s in best_seqs.values()),
            "pro_cnt": sum(s.count("P") for s in best_seqs.values()),
            "sequon_cnt": sum(sequon_count(s) for s in best_seqs.values()),
            "best_J": float(best_eval["J"]),
            "best_loss": float(best_eval["loss"]),
            "best_metrics": best_eval,
            "best_cifs": best_cifs,
            "best_clean_sequence": _seq_signature(best_clean_seqs) if best_clean_seqs is not None else None,
            "best_clean_protomers": best_clean_seqs,
            "best_clean_J": float(best_clean_eval["J"]) if best_clean_eval is not None else None,
            "best_clean_loss": float(best_clean_eval["loss"]) if best_clean_eval is not None else None,
            "best_clean_metrics": best_clean_eval,
            "best_clean_cifs": best_clean_cifs,
        }
        _write_json_atomic(run_dir / "best_summary.json", best_summary)
        _write_json_atomic(run_dir / "summary.json", best_summary)
        if best_clean_seqs is not None and best_clean_eval is not None:
            _write_json_atomic(
                run_dir / "best_clean_summary.json",
                {
                    "job": job,
                    "steps_completed": int(steps_completed),
                    "stop_status": stop_status,
                    "stop_reason": stop_status,
                    "n_improvements": int(final_plat_stats["n_improvements"]),
                    "distinct_improve_seeds": int(final_plat_stats["distinct_improve_seeds"]),
                    "marginal_gain_per_accepted_step": float(final_plat_stats["marginal_gain_per_accepted_step"]),
                    "best_j_meaningful": float(best_j_meaningful),
                    "last_meaningful_improve_step": int(last_meaningful_improve_step),
                    "best_sequence": _seq_signature(best_clean_seqs),
                    "best_protomers": best_clean_seqs,
                    "cys_cnt": 0,
                    "pro_cnt": 0,
                    "sequon_cnt": 0,
                    "bare_evaluated": bool(best_clean_eval.get("bare_evaluated", True)),
                    "decoy_n523_evaluated": bool(best_clean_eval.get("decoy_n523_evaluated", False)),
                    "iptm_decoy_n523": float(best_clean_eval.get("iptm_decoy_n523", 0.0)),
                    "arm2_ctld_contacts": int(best_clean_eval.get("arm2_ctld_contacts", 0)),
                    "best_J": float(best_clean_eval["J"]),
                    "best_loss": float(best_clean_eval["loss"]),
                    "best_metrics": best_clean_eval,
                    "best_cifs": best_clean_cifs,
                },
            )

        with (run_dir / "candidates.tsv").open("w", encoding="utf-8", newline="") as fh:
            cols = [
                "design_id",
                "sequence",
                "cys_cnt",
                "pro_cnt",
                "sequon_cnt",
                "ctld_hv25",
                "ctld_ca38",
                "intact_clash_ok",
                "best_J",
                "best_loss",
            ]
            w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
            w.writeheader()
            cand_row_seqs = best_clean_seqs if best_clean_seqs is not None else best_seqs
            cand_row_eval = best_clean_eval if best_clean_eval is not None else best_eval
            w.writerow(
                {
                    "design_id": job,
                    "sequence": _seq_signature(cand_row_seqs),
                    "cys_cnt": sum(s.count("C") for s in cand_row_seqs.values()),
                    "pro_cnt": sum(s.count("P") for s in cand_row_seqs.values()),
                    "sequon_cnt": sum(sequon_count(s) for s in cand_row_seqs.values()),
                    "ctld_hv25": int(cand_row_eval.get("ctld_hv25", 0)),
                    "ctld_ca38": int(cand_row_eval.get("ctld_ca38", 0)),
                    "intact_clash_ok": int(cand_row_eval.get("intact_clash_ok", 1)),
                    "best_J": f"{cand_row_eval['J']:.4f}",
                    "best_loss": f"{cand_row_eval['loss']:.4f}",
                }
            )
        export_candidates_for_mc2(run_dir, cfg.get("export_mc2_tsv"), cfg=cfg)
        (run_dir / ".done_af3_hall").write_text(f"{stop_status}\n", encoding="utf-8")
        log(f"DONE status={stop_status} best_J={best_eval['J']:.4f} best_loss={best_eval['loss']:.4f} out={run_dir}")
        return run_dir
    finally:
        _rx = getattr(predictor, "relaxer", None)
        if _rx is not None:
            if hasattr(_rx, "summary"):
                log(_rx.summary())
            if hasattr(_rx, "close"):
                _rx.close()
        log.close()


MC2_EXPORT_COLS: list[str] = [
    "design_id",
    "arm",
    "target_glycoform",
    "hotspot_mode",
    "source_backbone",
    "sequence",
    "track",
    "design_struct",
    "cys_cnt",
    "pro_cnt",
    "sequon_cnt",
    "ctld_hv25",
    "ctld_ca38",
    "intact_clash_ok",
    "best_J",
    "best_loss",
]


def export_candidates_for_mc2(
    run_dir: str | Path,
    out_tsv: str | Path | None = None,
    *,
    top_k: int = 10,
    cfg: Mapping[str, Any] | None = None,
) -> Path:
    """Export top distinct af3_hall candidates in n624_glyco_mc2.py-compatible TSV schema."""
    rdir = Path(run_dir)
    if cfg is None and (rdir / "config.json").exists():
        cfg = json.loads((rdir / "config.json").read_text(encoding="utf-8"))
    cfg = cfg or {}

    job = str(cfg.get("job") or cfg.get("name") or rdir.name)
    arm = str(cfg.get("arm") or "glyco")
    glycoform = str(cfg.get("glycoform") or "bare")
    hotspot_mode = str(cfg.get("hotspot_mode") or "STEM_FUC")
    source_backbone = str(cfg.get("source_backbone") or job)
    state_tag = "glyco" if glycoform != "bare" else "bare"
    best_clean_cif = rdir / f"best_clean_{state_tag}.cif"
    best_cif = rdir / f"best_{state_tag}.cif"
    if not best_clean_cif.exists():
        clean_cifs = sorted(rdir.glob("best_clean_*.cif"))
        if clean_cifs:
            best_clean_cif = clean_cifs[0]
    if not best_cif.exists():
        cifs = sorted(c for c in rdir.glob("best_*.cif") if not c.name.startswith("best_clean_"))
        best_cif = cifs[0] if cifs else best_cif
    primary_cif = best_clean_cif if best_clean_cif.exists() else best_cif

    seen: dict[str, dict[str, Any]] = {}

    def _add_clean_cand(seq_str: str, j_val: float, loss_val: float, metrics: Mapping[str, Any]) -> None:
        s = seq_str.strip()
        if not s or cp_count(s) or sequon_count(s):
            return
        if s not in seen or j_val > float(seen[s]["J"]):
            seen[s] = {
                "step": "best",
                "sequence": s,
                "cys_cnt": 0,
                "pro_cnt": 0,
                "sequon_cnt": 0,
                "ctld_hv25": int(metrics.get("ctld_hv25", 0)),
                "ctld_ca38": int(metrics.get("ctld_ca38", 0)),
                "intact_clash_ok": int(metrics.get("intact_clash_ok", 1)),
                "J": float(j_val),
                "loss": float(loss_val),
            }

    if (rdir / "best_summary.json").exists():
        bs = json.loads((rdir / "best_summary.json").read_text(encoding="utf-8"))
        bc_seq = str(bs.get("best_clean_sequence") or "").strip()
        if bc_seq:
            _add_clean_cand(
                bc_seq,
                float(bs.get("best_clean_J", 0.0)),
                float(bs.get("best_clean_loss", 0.0)),
                bs.get("best_clean_metrics") or {},
            )
        b_seq = str(bs.get("best_sequence") or "").strip()
        if b_seq:
            _add_clean_cand(
                b_seq,
                float(bs.get("best_J", 0.0)),
                float(bs.get("best_loss", 0.0)),
                bs.get("best_metrics") or {},
            )

    steps_path = rdir / "steps.jsonl"
    if steps_path.exists():
        for ln in steps_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            seq = str(row.get("proposed_sequence") or row.get("sequence") or "").strip()
            if not seq or cp_count(seq) or sequon_count(seq):
                continue
            j_val = float(row.get("J", 0.0))
            if seq not in seen or j_val > float(seen[seq]["J"]):
                seen[seq] = {
                    "step": row.get("step", 0),
                    "sequence": seq,
                    "cys_cnt": 0,
                    "pro_cnt": 0,
                    "sequon_cnt": 0,
                    "ctld_hv25": int(row.get("ctld_hv25", 0)),
                    "ctld_ca38": int(row.get("ctld_ca38", 0)),
                    "intact_clash_ok": int(row.get("intact_clash_ok", 1)),
                    "J": j_val,
                    "loss": float(row.get("loss", -j_val)),
                }

    ranked = sorted(seen.values(), key=lambda r: float(r["J"]), reverse=True)[: max(1, int(top_k))]
    target_path = Path(out_tsv) if out_tsv is not None else (rdir / "mc2_candidates.tsv")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    ref_cif = rdir / f"ref_{state_tag}.cif"
    fallback_cif = ref_cif if ref_cif.exists() else primary_cif
    with target_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MC2_EXPORT_COLS, delimiter="\t")
        w.writeheader()
        for idx, rec in enumerate(ranked):
            did = job if idx == 0 else f"{job}_cand{idx:02d}"
            d_struct = primary_cif if (idx == 0 and primary_cif.exists()) else (fallback_cif if fallback_cif.exists() else None)
            w.writerow(
                {
                    "design_id": did,
                    "arm": arm,
                    "target_glycoform": glycoform,
                    "hotspot_mode": hotspot_mode,
                    "source_backbone": source_backbone,
                    "sequence": rec["sequence"],
                    "track": "af3_hall",
                    "design_struct": str(d_struct) if d_struct is not None else "",
                    "cys_cnt": rec["cys_cnt"],
                    "pro_cnt": rec["pro_cnt"],
                    "sequon_cnt": rec["sequon_cnt"],
                    "ctld_hv25": rec["ctld_hv25"],
                    "ctld_ca38": rec["ctld_ca38"],
                    "intact_clash_ok": rec["intact_clash_ok"],
                    "best_J": f"{float(rec['J']):.4f}",
                    "best_loss": f"{float(rec['loss']):.4f}",
                }
            )
    return target_path
