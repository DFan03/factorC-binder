#!/usr/bin/env python3
"""Wave 12 Workstream 1C (Part B): Explicit-Solvent OpenMM MD Finalist Filter.

Supports BOTH Wave 12 finalist tracks cleanly on `work` (A100-80GB, OpenMM 8.1.1) and Colab (L4/A100):
  - `track3_ca2` (Single-Ca2+ Bridge): AMBER ff14SB + GLYCAM06j-1 + OPC/TIP3P (or CHARMM36m) preserving
    structural & bridging `Ca2+` ions, explicitly tracking `Ca2+`-`QDEND` coordination count, `Ca2+`-`GAL(L) O3/O4`
    bridge distances/occupancy, and `cis-Pro186` omega retention.
  - `track4_polar` (Metal-Free Deep-Polar-DE): AMBER ff14SB + GLYCAM06j-1 + OPC/TIP3P (or CHARMM36m) with
    covalently N-linked `N624/N599` `A3G3F` (`NLN` + `UYB`/`4YB`/`0fA`/`VMB`/`YMA`/`2MA`/`0LB`) topology,
    tracking persistent direct binder-glycan H-bonds, explicit water-bridged H-bonds, and sugar BSA retention.

Biophysical & HPC hardening (Argon-1 verified):
  - Explicit `SG-SG` disulfide detection (`< 2.5 A` target Sushi 4-5 C551-C596/C582-C609/C615-C710/C695-C723,
    `< 2.3 A` binder) added BEFORE `addHydrogens()` so all native disulfides stay `CYX` (`0` spurious `-SH`).
  - Safe HMR (`3.0 amu` hydrogen mass, `3.0 fs` timestep, `HBonds` constraints -> CH3 carbons `> 6.0 amu`).
  - Staged heavy-atom positional restraints (`500 -> 100 -> 0 kJ/mol/nm^2`) during NVT/NPT equilibration, with
    minimized pre-equilibration structure recorded as Reference Frame 0 (zero hidden equil drift; `equil_discard_frac=0.0`).
  - PBC minimum-image intact-complex recentering + `6.5 A` interface water shell reporter (plus optional binary DCD),
    and `scipy.spatial.cKDTree` `O(N log N)` H-bond / water-bridge / clash analysis (zero PBC jump artifacts, zero OOM).
  - Eliminates redundant duplicate `neighbor_glycan` MD when topology matches `holo` (computes neighbor-glycan &
    optional intact `FullBareStericMap` clearance directly across the `holo` trajectory; runs separate MD only if
    a distinct `--neighbor-glycan-struct` is supplied).
"""
from __future__ import annotations

import argparse
import dataclasses
import fcntl
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.spatial import cKDTree

_THIS_FILE = Path(__file__).resolve()
SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else SCRIPTS_DIR
BUNDLED_HALL_DIR = SCRIPTS_DIR / "hallucination"
HALL_DIR = BUNDLED_HALL_DIR if (BUNDLED_HALL_DIR / "af3_hall").is_dir() else (REPO_ROOT / "scripts" / "hallucination")
GLYCO_SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
for _p in (str(BUNDLED_HALL_DIR), str(HALL_DIR), str(SCRIPTS_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_wave11_optionC_colab as optc  # noqa: E402
from af3_hall import structure  # noqa: E402

# ---------------------------------------------------------------------------
# Constants, A3G3F GLYCAM-06j-1 exact mapping, and MD pass/fail thresholds
# ---------------------------------------------------------------------------
FINALIST_MD_STAGES: tuple[str, ...] = ("apo", "holo", "neighbor_glycan", "bare")
MD_STAGES: tuple[str, ...] = FINALIST_MD_STAGES + ("apo_glycan",)
DEFAULT_SIMULATED_STAGES: tuple[str, ...] = ("apo", "holo", "bare")
TERMINAL_GAL_ARMS: tuple[str, ...] = ("L", "M", "N")
VALID_ALPHA16_ROTAMERS: tuple[str, ...] = ("native", "gg", "gt", "tg")
ALPHA16_ROTAMER_TARGET_DEG: dict[str, float] = {"gg": -60.0, "gt": 60.0, "tg": 180.0}
VALID_TRACKS: tuple[str, ...] = ("track3_ca2", "track4_polar")
DEFAULT_GPU_LOCK_PATH = Path("<DATA_ROOT>/tmp/wave12_gpu.lock")
DEFAULT_RUN_DIR = Path("<DATA_ROOT>/pd/runs/wave12_explicit_md_filter")
SINGLE_GLYCAN_CHAINS: tuple[str, ...] = ("C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N")
CA2_LIGAND_RESNAMES: frozenset[str] = frozenset({"GLN", "ASP", "GLU", "ASN"})
POLAR_AROMATIC_RESNAMES: frozenset[str] = frozenset(
    {"ASP", "GLU", "ASN", "GLN", "SER", "THR", "TYR", "TRP", "HIS", "ARG", "LYS"}
)
DISULFIDE_TARGET_CUTOFF_A: float = 2.5
DISULFIDE_BINDER_CUTOFF_A: float = 2.3
WATER_SHELL_CUTOFF_A: float = 6.5

# Verified live against OpenMM 8.1.1 `amber14/GLYCAM_06j-1.xml`:
A3G3F_CHAIN_TO_GLYCAM: dict[str, dict[str, str]] = {
    "C": {"node_id": "R1", "ccd": "NAG", "glycam": "UYB", "parent_chain": "A", "parent_atom": "ND2"},
    "D": {"node_id": "R2", "ccd": "NAG", "glycam": "4YB", "parent_chain": "C", "parent_atom": "O4"},
    "E": {"node_id": "R_FUC", "ccd": "FUC", "glycam": "0fA", "parent_chain": "C", "parent_atom": "O6"},
    "F": {"node_id": "R3", "ccd": "BMA", "glycam": "VMB", "parent_chain": "D", "parent_atom": "O4"},
    "G": {"node_id": "R4", "ccd": "MAN", "glycam": "YMA", "parent_chain": "F", "parent_atom": "O3"},
    "H": {"node_id": "R5", "ccd": "MAN", "glycam": "2MA", "parent_chain": "F", "parent_atom": "O6"},
    "I": {"node_id": "R6", "ccd": "NAG", "glycam": "4YB", "parent_chain": "G", "parent_atom": "O2"},
    "J": {"node_id": "R7", "ccd": "NAG", "glycam": "4YB", "parent_chain": "G", "parent_atom": "O4"},
    "K": {"node_id": "R8", "ccd": "NAG", "glycam": "4YB", "parent_chain": "H", "parent_atom": "O2"},
    "L": {"node_id": "R10", "ccd": "GAL", "glycam": "0LB", "parent_chain": "I", "parent_atom": "O4"},
    "M": {"node_id": "R11", "ccd": "GAL", "glycam": "0LB", "parent_chain": "J", "parent_atom": "O4"},
    "N": {"node_id": "R12", "ccd": "GAL", "glycam": "0LB", "parent_chain": "K", "parent_atom": "O4"},
}

GLYCAM_NAG_ATOM_RENAME: dict[str, str] = {
    "C7": "C2N",
    "O7": "O2N",
    "C8": "CME",
}

FORCEFIELD_PROFILES: dict[str, dict[str, Any]] = {
    "amber_glycam_opc": {
        "xmls": ("amber14/protein.ff14SB.xml", "amber14/GLYCAM_06j-1.xml", "amber14/opc.xml"),
        "water_model": "tip4pew",  # OpenMM Modeller 4-site box geometry for amber14/opc.xml
        "water_label": "opc",
        "ion_model": "AMBER_OPC_Ca2_NaCl",
        "glycan_renaming": "glycam",
    },
    "amber_glycam_tip3p": {
        "xmls": ("amber14/protein.ff14SB.xml", "amber14/GLYCAM_06j-1.xml", "amber14/tip3p.xml"),
        "water_model": "tip3p",
        "water_label": "tip3p",
        "ion_model": "AMBER_TIP3P_LiMerz_Ca2_NaCl",
        "glycan_renaming": "glycam",
    },
    "charmm36": {
        "xmls": ("charmm36.xml", "charmm36/water.xml"),
        "water_model": "tip3p",
        "water_label": "tip3p",
        "ion_model": "CHARMM36m_Ca2_NaCl",
        "glycan_renaming": "charmm",
    },
}

MD_GATE_THRESHOLDS: dict[str, Any] = {
    "apo_bb_rmsd_max_A": 2.5,
    "apo_pocket_heavy_rmsd_max_A": 1.5,
    "holo_interface_rmsd_max_A": 2.5,
    "holo_sugar_bsa_retention_min": 0.70,
    "track4_direct_hbond_persistent_min": 2,
    "track3_direct_hbond_persistent_min": 1,
    "track3_ca2_qdend_coord_mean_min": 4.5,
    "track3_ca2_gal_bridge_occ_min": 0.85,
    "track3_cis_pro_omega_occ_min": 0.90,
    "neighbor_clash_atoms_mean_max": 1.0,
    "neighbor_ejection_drift_max_A": 4.0,
    "bare_escape_drift_min_A": 3.0,
    "bare_contact_retention_max": 0.60,
    "hbond_cutoff_A": 3.5,
    "hbond_persist_occ_min": 0.50,
    "ca2_coord_min_A": 2.1,
    "ca2_coord_max_A": 2.9,
}


EARLY_STOP_EXIT_CODE: int = 42
GAL_MONITOR_RESNAMES: frozenset[str] = frozenset(
    {"0LB", "GAL", "GLA", "0LA", "2LB", "3LB", "4LB", "6LB", "0GA", "4GA"}
)


@dataclasses.dataclass(frozen=True)
class MDEarlyStopConfig:
    """Automatic early-fail circuit breaker thresholds for OpenMM MD runs."""

    enabled: bool = True
    check_every_ns: float = 5.0
    gal_drift_A: float = 12.0
    gal_extreme_drift_A: float = 15.0
    contact_cutoff_A: float = 5.0
    consecutive_fail_limit: int = 2
    min_check_ns_for_single_strike: float = 5.0
    stalk_splay_delta_A: float = 10.0
    stalk_abs_com_max_A: float = 20.0
    stalk_abs_tip_max_A: float = 22.0
    frame0_stalk_com_max_A: float = 16.0
    max_abs_energy_kj_mol: float = 1e12


def _mic_diff_A(a: np.ndarray, b: np.ndarray, box_A: np.ndarray | None) -> np.ndarray:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if box_A is not None and len(box_A) == 3 and np.all(np.isfinite(box_A)) and np.all(box_A > 1e-6):
        bl = np.asarray(box_A, dtype=np.float64)
        diff = diff - np.round(diff / bl) * bl
    return diff


def _mic_dist_mat_A(pts_a: np.ndarray, pts_b: np.ndarray, box_A: np.ndarray | None) -> np.ndarray:
    diff = np.asarray(pts_a, dtype=np.float64)[:, None, :] - np.asarray(pts_b, dtype=np.float64)[None, :, :]
    if box_A is not None and len(box_A) == 3 and np.all(np.isfinite(box_A)) and np.all(box_A > 1e-6):
        bl = np.asarray(box_A, dtype=np.float64)[None, None, :]
        diff = diff - np.round(diff / bl) * bl
    return np.linalg.norm(diff, axis=-1)


def _mic_com_A(pts: np.ndarray, box_A: np.ndarray | None) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    if len(arr) == 0:
        return np.zeros(3, dtype=np.float64)
    if box_A is not None and len(box_A) == 3 and np.all(np.isfinite(box_A)) and np.all(box_A > 1e-6):
        anchor = arr[0]
        unwrapped = anchor + _mic_diff_A(arr, anchor, box_A)
        return np.mean(unwrapped, axis=0)
    return np.mean(arr, axis=0)


class MDEarlyStopMonitor:
    """Periodic biophysical early-stop monitor for Gal retention, trimer stalk integrity, and MD stability."""

    def __init__(
        self,
        *,
        topology: Any,
        target_chain: str = "A",
        binder_chains: Sequence[str] = ("B",),
        glycan_cids: Sequence[str] = (),
        config: MDEarlyStopConfig | None = None,
    ) -> None:
        self.config = config or MDEarlyStopConfig()
        self.target_chain = str(target_chain)
        self.binder_chains = [str(c) for c in binder_chains if str(c).strip()]
        self.glycan_cids = set(str(c) for c in glycan_cids)
        self.solute_indices: list[int] = []
        self._binder_heavy: dict[str, list[tuple[int, int, str, str]]] = {}
        self._binder_ca_by_res: dict[str, list[tuple[int, int]]] = {}
        self._glycan_residues: dict[tuple[str, int, str], list[int]] = {}
        self._gal_targets: list[dict[str, Any]] = []
        self._stalk_groups: dict[str, dict[str, list[int]]] = {}
        self._stalk_tips: dict[str, dict[str, list[int]]] = {}
        self._stalk_region: str = "cterm"
        self._ref_stalk_dists: dict[str, dict[tuple[str, str], float]] = {}
        self._consec_gal_fail: dict[str, int] = {}
        self._initialized: bool = False
        self.history: list[dict[str, Any]] = []

        bset = set(self.binder_chains)
        for atom in topology.atoms():
            res = atom.residue
            rn = str(res.name).strip().upper()
            cid = str(res.chain.id)
            an = str(atom.name).strip().upper()
            el = atom.element.symbol.upper() if getattr(atom, "element", None) is not None else (an[:1] if an else "C")
            if rn in ("HOH", "WAT", "TIP3", "OPC", "NA", "CL", "K") or el == "H" or an.startswith("H"):
                continue
            rid_str = str(res.id).strip()
            rid_i = int(rid_str) if rid_str.lstrip("-").isdigit() else 1
            idx = int(atom.index)
            self.solute_indices.append(idx)
            if cid in bset:
                self._binder_heavy.setdefault(cid, []).append((idx, rid_i, rn, an))
                if an == "CA":
                    self._binder_ca_by_res.setdefault(cid, []).append((rid_i, idx))
            elif cid != self.target_chain and (cid in self.glycan_cids or not self.glycan_cids):
                self._glycan_residues.setdefault((cid, rid_i, rn), []).append(idx)

    def initialize_reference(self, pos_A: np.ndarray, box_A: np.ndarray | None = None) -> None:
        pts = np.asarray(pos_A, dtype=np.float64)
        bx = np.asarray(box_A, dtype=np.float64) if box_A is not None else None
        self._gal_targets = []
        self._consec_gal_fail = {}
        self._stalk_groups = {}
        self._ref_stalk_dists = {}

        if len(pts) > 0 and self._binder_heavy:
            named_gals = [
                (k, idxs) for k, idxs in sorted(self._glycan_residues.items()) if k[2] in GAL_MONITOR_RESNAMES
            ]
            cand_gals = named_gals
            if not cand_gals:
                cand_gals = sorted(self._glycan_residues.items())
            for (g_cid, g_rid, g_rn), g_idxs in cand_gals:
                g_pts = pts[g_idxs]
                best: tuple[float, str] | None = None
                for bch in self.binder_chains:
                    recs = self._binder_heavy.get(bch) or []
                    if not recs:
                        continue
                    b_idxs = [r[0] for r in recs]
                    d_min = float(_mic_dist_mat_A(g_pts, pts[b_idxs], bx).min())
                    if best is None or d_min < best[0]:
                        best = (d_min, bch)
                if best is None or best[0] > 8.0:
                    continue
                bch = best[1]
                recs = self._binder_heavy[bch]
                res_to_atoms: dict[tuple[int, str], list[int]] = {}
                for a_idx, rid_i, rn, _an in recs:
                    res_to_atoms.setdefault((rid_i, rn), []).append(a_idx)
                pocket_idxs: list[int] = []
                trp_idxs: list[int] = []
                for (_rid_i, rn), a_idxs in sorted(res_to_atoms.items()):
                    d_res = float(_mic_dist_mat_A(g_pts, pts[a_idxs], bx).min())
                    if d_res <= 6.0:
                        pocket_idxs.extend(a_idxs)
                    if rn == "TRP" and d_res <= 8.0:
                        trp_idxs.extend(a_idxs)
                if not pocket_idxs:
                    pocket_idxs = list(trp_idxs) if trp_idxs else [r[0] for r in recs]
                label = f"{g_cid}:{g_rn}{g_rid}->{bch}"
                self._gal_targets.append(
                    {
                        "label": label,
                        "gal_indices": list(g_idxs),
                        "binder_chain": bch,
                        "binder_indices": [r[0] for r in recs],
                        "pocket_indices": sorted(set(pocket_idxs)),
                        "trp_indices": sorted(set(trp_idxs)),
                    }
                )
                self._consec_gal_fail[label] = 0

        if len(self.binder_chains) >= 2 and len(pts) > 0:
            self._stalk_tips = {}
            all_short = True
            for bch in self.binder_chains:
                ca_pairs = sorted(self._binder_ca_by_res.get(bch) or [])
                if ca_pairs:
                    full_idx = [p[1] for p in ca_pairs]
                else:
                    full_idx = [r[0] for r in (self._binder_heavy.get(bch) or [])]
                if not full_idx:
                    continue
                if len(full_idx) > 25:
                    all_short = False
                n_tip = min(25, len(full_idx))
                self._stalk_groups[bch] = {
                    "full": full_idx,
                    "nterm": full_idx[:n_tip],
                    "cterm": full_idx[-n_tip:],
                }
                self._stalk_tips[bch] = {
                    "nterm": [full_idx[0]],
                    "cterm": [full_idx[-1]],
                    "full": [full_idx[0], full_idx[-1]] if len(full_idx) > 1 else [full_idx[0]],
                }
            active_b = sorted(self._stalk_groups.keys())
            if len(active_b) >= 2:
                for key in ("full", "nterm", "cterm"):
                    dmap: dict[tuple[str, str], float] = {}
                    coms = {b: _mic_com_A(pts[self._stalk_groups[b][key]], bx) for b in active_b}
                    for i in range(len(active_b)):
                        for j in range(i + 1, len(active_b)):
                            c1, c2 = active_b[i], active_b[j]
                            dmap[(c1, c2)] = float(np.linalg.norm(_mic_diff_A(coms[c1], coms[c2], bx)))
                    self._ref_stalk_dists[key] = dmap
                if all_short:
                    self._stalk_region = "cterm"
                else:
                    nt_max = max(self._ref_stalk_dists["nterm"].values())
                    ct_max = max(self._ref_stalk_dists["cterm"].values())
                    self._stalk_region = "nterm" if nt_max <= ct_max else "cterm"
        self._initialized = True

    def _compute_stalk_abs_metrics(
        self, pts: np.ndarray, bx: np.ndarray | None
    ) -> tuple[float, str, dict[str, float], float, str, dict[str, float]]:
        """Compute absolute inter-chain stalk CA COM and tip-to-tip distances for `self._stalk_region`."""
        active_b = sorted(self._stalk_groups.keys())
        region = self._stalk_region if self._stalk_region in self._ref_stalk_dists else "cterm"
        coms = {b: _mic_com_A(pts[self._stalk_groups[b][region]], bx) for b in active_b}
        abs_com_dists: dict[str, float] = {}
        abs_com_max = 0.0
        worst_com_pair = ""
        abs_tip_dists: dict[str, float] = {}
        abs_tip_max = 0.0
        worst_tip_pair = ""
        for i in range(len(active_b)):
            for j in range(i + 1, len(active_b)):
                c1, c2 = active_b[i], active_b[j]
                d_com = float(np.linalg.norm(_mic_diff_A(coms[c1], coms[c2], bx)))
                abs_com_dists[f"{c1}-{c2}"] = round(d_com, 3)
                if d_com > abs_com_max:
                    abs_com_max = d_com
                    worst_com_pair = f"{region}:{c1}-{c2}"
                t1 = self._stalk_tips.get(c1, {}).get(region) or []
                t2 = self._stalk_tips.get(c2, {}).get(region) or []
                d_tip = 0.0
                if t1 and t2:
                    if len(t1) == len(t2):
                        d_tip = max(
                            float(np.linalg.norm(_mic_diff_A(pts[a], pts[b], bx)))
                            for a, b in zip(t1, t2)
                        )
                    else:
                        d_tip = float(_mic_dist_mat_A(pts[t1], pts[t2], bx).max())
                abs_tip_dists[f"{c1}-{c2}"] = round(d_tip, 3)
                if d_tip > abs_tip_max:
                    abs_tip_max = d_tip
                    worst_tip_pair = f"{region}:{c1}-{c2}"
        return abs_com_max, worst_com_pair, abs_com_dists, abs_tip_max, worst_tip_pair, abs_tip_dists

    def evaluate_frame0(
        self,
        *,
        pos_A: np.ndarray,
        box_A: np.ndarray | None = None,
        step: int = 0,
    ) -> dict[str, Any]:
        """Pre-MD Frame-0 hard gate: abort at t=0 ns if trimer stalk is not a formed coiled-coil bundle."""
        pts = np.asarray(pos_A, dtype=np.float64)
        bx = np.asarray(box_A, dtype=np.float64) if box_A is not None else None
        if not self._initialized:
            self.initialize_reference(pts, bx)
        cfg = self.config
        sol_pts = pts[self.solute_indices] if self.solute_indices else pts
        positions_finite = bool(len(sol_pts) == 0 or np.all(np.isfinite(sol_pts)))
        if not positions_finite:
            reason = "simulation_instability_nan_positions"
            snap = {
                "ns": 0.0,
                "step": int(step),
                "positions_finite": False,
                "energy_ok": True,
                "triggered": True,
                "reason": reason,
            }
            self.history.append(snap)
            return {
                "triggered": True,
                "reason": reason,
                "ns_elapsed": 0.0,
                "step": int(step),
                "positions_finite": False,
                "metrics": snap,
                "history": list(self.history),
            }

        reasons: list[str] = []
        stalk_metrics: dict[str, Any] = {}
        if self._ref_stalk_dists:
            abs_com_max, worst_com_pair, abs_com_dists, abs_tip_max, worst_tip_pair, abs_tip_dists = (
                self._compute_stalk_abs_metrics(pts, bx)
            )
            stalk_metrics = {
                "stalk_region": self._stalk_region,
                "abs_stalk_com_max_A": round(abs_com_max, 3),
                "worst_abs_com_pair": worst_com_pair,
                "abs_stalk_com_dists_A": abs_com_dists,
                "abs_stalk_tip_max_A": round(abs_tip_max, 3),
                "worst_abs_tip_pair": worst_tip_pair,
                "abs_stalk_tip_dists_A": abs_tip_dists,
            }
            if float(cfg.frame0_stalk_com_max_A) > 0.0 and abs_com_max > float(cfg.frame0_stalk_com_max_A):
                reasons.append(
                    f"FRAME0_NO_BUNDLE:{worst_com_pair}:com={abs_com_max:.2f}A>{cfg.frame0_stalk_com_max_A:.1f}A"
                )
        triggered = bool(reasons)
        reason_str = "; ".join(reasons) if reasons else None
        metrics = {
            "ns": 0.0,
            "step": int(step),
            "positions_finite": True,
            "energy_ok": True,
            "stalk": stalk_metrics,
            "triggered": triggered,
            "reason": reason_str,
        }
        if triggered:
            self.history.append(metrics)
        return {
            "triggered": triggered,
            "reason": reason_str,
            "ns_elapsed": 0.0,
            "step": int(step),
            "positions_finite": True,
            "metrics": metrics,
            "history": list(self.history),
        }

    def evaluate(
        self,
        *,
        sim_ns: float,
        step: int,
        pos_A: np.ndarray,
        box_A: np.ndarray | None = None,
        potential_energy_kj_mol: float | None = None,
    ) -> dict[str, Any]:
        pts = np.asarray(pos_A, dtype=np.float64)
        bx = np.asarray(box_A, dtype=np.float64) if box_A is not None else None
        if not self._initialized:
            self.initialize_reference(pts, bx)

        cfg = self.config
        sol_pts = pts[self.solute_indices] if self.solute_indices else pts
        positions_finite = bool(len(sol_pts) == 0 or np.all(np.isfinite(sol_pts)))
        energy_ok = True
        if potential_energy_kj_mol is not None:
            pe = float(potential_energy_kj_mol)
            energy_ok = bool(math.isfinite(pe) and abs(pe) <= float(cfg.max_abs_energy_kj_mol))

        if not positions_finite or not energy_ok:
            reason = (
                "simulation_instability_nan_positions"
                if not positions_finite
                else f"simulation_instability_energy_blowup ({potential_energy_kj_mol})"
            )
            snap = {
                "ns": round(float(sim_ns), 4),
                "step": int(step),
                "positions_finite": positions_finite,
                "energy_ok": energy_ok,
                "potential_energy_kj_mol": potential_energy_kj_mol,
                "triggered": True,
                "reason": reason,
            }
            self.history.append(snap)
            return {
                "triggered": True,
                "reason": reason,
                "ns_elapsed": round(float(sim_ns), 4),
                "step": int(step),
                "positions_finite": positions_finite,
                "metrics": snap,
                "history": list(self.history),
            }

        gal_metrics: dict[str, dict[str, Any]] = {}
        reasons: list[str] = []
        for gt in self._gal_targets:
            lbl = gt["label"]
            g_pts = pts[gt["gal_indices"]]
            p_pts = pts[gt["pocket_indices"]]
            b_pts = pts[gt["binder_indices"]]
            d_pocket_min = float(_mic_dist_mat_A(g_pts, p_pts, bx).min())
            g_com = _mic_com_A(g_pts, bx)
            p_com = _mic_com_A(p_pts, bx)
            d_pocket_com = float(np.linalg.norm(_mic_diff_A(g_com, p_com, bx)))
            d_trp_min = (
                float(_mic_dist_mat_A(g_pts, pts[gt["trp_indices"]], bx).min())
                if gt["trp_indices"]
                else None
            )
            d_binder = _mic_dist_mat_A(g_pts, b_pts, bx)
            n_contacts_5A = int((d_binder < float(cfg.contact_cutoff_A)).any(axis=0).sum())
            lost_now = bool(d_pocket_min > float(cfg.gal_drift_A) or n_contacts_5A == 0)
            self._consec_gal_fail[lbl] = (self._consec_gal_fail[lbl] + 1) if lost_now else 0

            gal_metrics[lbl] = {
                "d_pocket_min_A": round(d_pocket_min, 3),
                "d_pocket_com_A": round(d_pocket_com, 3),
                "d_trp_min_A": round(d_trp_min, 3) if d_trp_min is not None else None,
                "n_contacts_5A": n_contacts_5A,
                "consec_fail": int(self._consec_gal_fail[lbl]),
            }
            if float(sim_ns) >= float(cfg.min_check_ns_for_single_strike) and d_pocket_min > float(cfg.gal_extreme_drift_A):
                reasons.append(
                    f"gal_extreme_dissociation:{lbl}:d_pocket_min={d_pocket_min:.2f}A>{cfg.gal_extreme_drift_A:.1f}A"
                )
            elif self._consec_gal_fail[lbl] >= int(cfg.consecutive_fail_limit):
                reasons.append(
                    f"gal_persistent_loss:{lbl}:consec={self._consec_gal_fail[lbl]}:"
                    f"d_pocket_min={d_pocket_min:.2f}A,contacts_5A={n_contacts_5A}"
                )

        stalk_metrics: dict[str, Any] = {}
        if self._ref_stalk_dists:
            active_b = sorted(self._stalk_groups.keys())
            stalk_reg = self._stalk_region if self._stalk_region in ("nterm", "cterm") else "cterm"
            max_delta = 0.0
            worst_pair = ""
            diag_max_delta = 0.0
            diag_worst_pair = ""
            deltas_by_region: dict[str, dict[str, float]] = {}
            for key, ref_map in self._ref_stalk_dists.items():
                coms = {b: _mic_com_A(pts[self._stalk_groups[b][key]], bx) for b in active_b}
                reg_d: dict[str, float] = {}
                for (c1, c2), d0 in ref_map.items():
                    d_now = float(np.linalg.norm(_mic_diff_A(coms[c1], coms[c2], bx)))
                    delta = d_now - float(d0)
                    reg_d[f"{c1}-{c2}"] = round(delta, 3)
                    if delta > diag_max_delta:
                        diag_max_delta = delta
                        diag_worst_pair = f"{key}:{c1}-{c2}"
                    # Trigger stalk dissociation ONLY on the stalk-only region (cterm/nterm), NEVER on whole-chain `full:` COM.
                    if key == stalk_reg and delta > max_delta:
                        max_delta = delta
                        worst_pair = f"{key}:{c1}-{c2}"
                deltas_by_region[key] = reg_d
            abs_com_max, worst_com_pair, abs_com_dists, abs_tip_max, worst_tip_pair, abs_tip_dists = (
                self._compute_stalk_abs_metrics(pts, bx)
            )
            stalk_metrics = {
                "stalk_region": stalk_reg,
                "max_splay_delta_A": round(max_delta, 3),
                "worst_pair": worst_pair,
                "diag_max_splay_delta_A": round(diag_max_delta, 3),
                "diag_worst_pair": diag_worst_pair,
                "deltas_by_region_A": deltas_by_region,
                "abs_stalk_com_max_A": round(abs_com_max, 3),
                "worst_abs_com_pair": worst_com_pair,
                "abs_stalk_com_dists_A": abs_com_dists,
                "abs_stalk_tip_max_A": round(abs_tip_max, 3),
                "worst_abs_tip_pair": worst_tip_pair,
                "abs_stalk_tip_dists_A": abs_tip_dists,
            }
            if float(sim_ns) <= 0.0 and float(cfg.frame0_stalk_com_max_A) > 0.0 and abs_com_max > float(cfg.frame0_stalk_com_max_A):
                reasons.append(
                    f"FRAME0_NO_BUNDLE:{worst_com_pair}:com={abs_com_max:.2f}A>{cfg.frame0_stalk_com_max_A:.1f}A"
                )
            else:
                if float(cfg.stalk_abs_com_max_A) > 0.0 and abs_com_max > float(cfg.stalk_abs_com_max_A):
                    reasons.append(
                        f"STALK_ABS_SPLAY:{worst_com_pair}:com={abs_com_max:.2f}A>{cfg.stalk_abs_com_max_A:.1f}A"
                    )
                if float(cfg.stalk_abs_tip_max_A) > 0.0 and abs_tip_max > float(cfg.stalk_abs_tip_max_A):
                    reasons.append(
                        f"STALK_ABS_TIP_SPLAY:{worst_tip_pair}:tip={abs_tip_max:.2f}A>{cfg.stalk_abs_tip_max_A:.1f}A"
                    )
                if max_delta > float(cfg.stalk_splay_delta_A):
                    reasons.append(
                        f"trimer_stalk_dissociation:{worst_pair}:delta=+{max_delta:.2f}A>{cfg.stalk_splay_delta_A:.1f}A"
                    )

        triggered = bool(reasons)
        reason_str = "; ".join(reasons) if reasons else None
        metrics = {
            "ns": round(float(sim_ns), 4),
            "step": int(step),
            "positions_finite": True,
            "energy_ok": True,
            "potential_energy_kj_mol": round(float(potential_energy_kj_mol), 2)
            if potential_energy_kj_mol is not None
            else None,
            "gal_arms": gal_metrics,
            "stalk": stalk_metrics,
            "triggered": triggered,
            "reason": reason_str,
        }
        self.history.append(metrics)
        return {
            "triggered": triggered,
            "reason": reason_str,
            "ns_elapsed": round(float(sim_ns), 4),
            "step": int(step),
            "positions_finite": True,
            "metrics": metrics,
            "history": list(self.history),
        }


@dataclasses.dataclass(frozen=True)
class MDConfig:
    """Explicit-solvent MD protocol configuration."""

    track: str = "track4_polar"
    forcefield: str = "amber_glycam_opc"
    duration_ns: float = 100.0
    smoke_ps: float | None = None
    equil_ps: float = 200.0
    equil_restraint_stages_kj: tuple[float, ...] = (500.0, 100.0)
    equil_discard_frac: float = 0.0
    temperature_K: float = 300.0
    pressure_atm: float = 1.0
    ionic_strength_mM: float = 150.0
    timestep_fs: float = 3.0
    hmr_hydrogen_mass_amu: float = 3.0
    nonbonded_cutoff_nm: float = 1.0
    padding_nm: float = 1.0
    save_interval_ps: float = 100.0
    water_shell_A: float = WATER_SHELL_CUTOFF_A
    write_dcd: bool = True
    seed: int = 20261201
    velocity_seed: int = 101
    seed_alpha16_rotamer: str = "native"
    checkpoint_every_ns: float = 10.0
    resume_checkpoint: bool = False
    early_stop: bool = True
    early_stop_check_ns: float = 5.0
    winner_gal: str = "L"
    target_chain: str = "A"
    binder_chain: str = "B"
    ca2_chain: str = "O"
    n_glyc_resid: int | None = None
    neighbor_glycan_struct: str | None = None
    n_clusters: int = 5
    apo_glycan_metrics_json: str | None = None
    backend: str = "openmm"
    platform: str = "auto"

    @property
    def effective_duration_ps(self) -> float:
        return float(self.smoke_ps) if self.smoke_ps is not None else float(self.duration_ns) * 1000.0

    @property
    def effective_equil_ps(self) -> float:
        if self.smoke_ps is not None:
            return min(float(self.equil_ps), max(0.06, 0.2 * float(self.smoke_ps)))
        return float(self.equil_ps)

    @property
    def effective_save_interval_ps(self) -> float:
        if self.smoke_ps is not None:
            return max(0.01, float(self.smoke_ps) / 10.0)
        return float(self.save_interval_ps)

    @property
    def effective_checkpoint_ps(self) -> float:
        req_ps = max(0.01, float(self.checkpoint_every_ns) * 1000.0)
        if self.smoke_ps is not None:
            return min(req_ps, max(0.02, 0.5 * float(self.smoke_ps)))
        return req_ps


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def select_openmm_platform_name(requested: str, available: Sequence[str]) -> str:
    """Resolve OpenMM platform with strict GPU priority `CUDA -> OpenCL -> CPU -> Reference` when `requested == 'auto'`."""
    if requested != "auto":
        return str(requested)
    avail_set = set(available)
    for pref in ("CUDA", "OpenCL", "CPU", "Reference"):
        if pref in avail_set:
            return pref
    return str(available[0]) if available else "CPU"


def detect_md_environment() -> dict[str, Any]:
    """Probe available OpenMM / trajectory packages & platforms cleanly (safe when OpenMM is absent)."""
    info: dict[str, Any] = {"packages": {}, "openmm_platforms": [], "ready_for_openmm": False}
    for mod_name in ("openmm", "openmmforcefields", "pdbfixer", "parmed", "mdtraj", "MDAnalysis"):
        try:
            mod = __import__(mod_name)
            info["packages"][mod_name] = str(getattr(mod, "__version__", "installed"))
        except Exception:
            info["packages"][mod_name] = None

    if info["packages"].get("openmm"):
        import openmm  # type: ignore[import-not-found]
        import openmm.app as app  # type: ignore[import-not-found]

        info["openmm_platforms"] = [
            openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())
        ]
        data_dir = Path(app.__file__).parent / "data"
        info["bundled_xmls_ok"] = {
            prof: all((data_dir / x).exists() for x in spec["xmls"])
            for prof, spec in FORCEFIELD_PROFILES.items()
        }
        info["ready_for_openmm"] = True
    else:
        info["bundled_xmls_ok"] = {prof: False for prof in FORCEFIELD_PROFILES}
    return info


# ---------------------------------------------------------------------------
# PBC Minimum-Image Complex Recentering & Interface Hydration Shell Selection
# ---------------------------------------------------------------------------
def _unwrap_molecule_pbc(xyz: np.ndarray, box_A: np.ndarray) -> np.ndarray:
    """Sequentially unwrap a single covalently connected chain across orthogonal PBC `box_A` (safe for > L/2 elongated chains)."""
    if len(xyz) <= 1:
        return xyz.copy()
    steps = np.diff(xyz, axis=0)
    steps = steps - box_A * np.round(steps / box_A)
    return np.vstack([xyz[:1], xyz[:1] + np.cumsum(steps, axis=0)])


def recenter_complex_pbc(
    *,
    target_xyz: np.ndarray | None,
    glycan_xyz_map: dict[str, np.ndarray],
    binder_xyz: np.ndarray | None,
    ca2_xyz: np.ndarray | None,
    water_o_xyz: np.ndarray | None,
    box_A: Sequence[float] | np.ndarray,
    water_shell_A: float = WATER_SHELL_CUTOFF_A,
) -> dict[str, Any]:
    """Recenter intact complex (target+glycan + binder + Ca2+) via minimum-image convention and filter interface waters via cKDTree.

    Eliminates periodic boundary jump artifacts (e.g. binder wrapped 40 A across box wall) and bounds memory via O(N log N) cKDTree.
    """
    box = np.asarray(box_A, dtype=np.float64)
    if box.shape != (3,) or np.any(box <= 0.0):
        raise ValueError(f"Expected positive orthogonal 3D box_A, got {box_A!r}")
    center = 0.5 * box

    # 1) Unwrap target + covalently attached glycans as one intact anchor assembly
    t_out: np.ndarray | None = None
    g_out: dict[str, np.ndarray] = {}
    anchor_parts: list[np.ndarray] = []
    global_shift = np.zeros(3, dtype=np.float64)

    if target_xyz is not None and len(target_xyz) > 0:
        t_unw = _unwrap_molecule_pbc(target_xyz, box)
        t_ref = t_unw.mean(axis=0)
        for cid, gxyz in glycan_xyz_map.items():
            if len(gxyz) == 0:
                g_out[cid] = gxyz.copy()
                continue
            g_unw = _unwrap_molecule_pbc(gxyz, box)
            g_com = g_unw.mean(axis=0)
            shift = (g_com - t_ref) - box * np.round((g_com - t_ref) / box) - (g_com - t_ref)
            g_out[cid] = g_unw + shift
        anchor_com = np.vstack([t_unw] + [g for g in g_out.values() if len(g) > 0]).mean(axis=0)
        global_shift = center - anchor_com
        t_out = t_unw + global_shift
        for cid in list(g_out):
            if len(g_out[cid]) > 0:
                g_out[cid] = g_out[cid] + global_shift
        anchor_parts.append(t_out)
        anchor_parts.extend([g for g in g_out.values() if len(g) > 0])
    elif binder_xyz is not None and len(binder_xyz) > 0:
        # Apo stage: binder alone is the anchor
        b_unw = _unwrap_molecule_pbc(binder_xyz, box)
        b_out = b_unw + (center - b_unw.mean(axis=0))
        solute_all = b_out
        w_keep_idx = np.zeros(0, dtype=np.int64)
        w_out = np.zeros((0, 3), dtype=np.float64)
        if water_o_xyz is not None and len(water_o_xyz) > 0:
            w_mic = center + (water_o_xyz - center) - box * np.round((water_o_xyz - center) / box)
            tree = cKDTree(solute_all)
            dists, _ = tree.query(w_mic, distance_upper_bound=float(water_shell_A))
            w_keep_idx = np.where(dists <= float(water_shell_A))[0].astype(np.int64)
            w_out = w_mic[w_keep_idx]
        return {
            "target_xyz": None,
            "glycan_xyz_map": {},
            "binder_xyz": b_out,
            "ca2_xyz": np.zeros((0, 3), dtype=np.float64),
            "water_o_xyz": w_out,
            "water_keep_indices": w_keep_idx,
        }

    # 2) Place intact binder at its minimum-image position relative to anchor_ref (applying exact same global_shift first!)
    anchor_ref = (
        np.vstack([g for g in g_out.values() if len(g) > 0]).mean(axis=0)
        if any(len(g) > 0 for g in g_out.values())
        else (t_out.mean(axis=0) if t_out is not None else center)
    )
    b_out: np.ndarray | None = None
    if binder_xyz is not None and len(binder_xyz) > 0:
        b_unw = _unwrap_molecule_pbc(binder_xyz, box) + global_shift
        b_com = b_unw.mean(axis=0)
        raw_vec = b_com - anchor_ref
        mic_vec = raw_vec - box * np.round(raw_vec / box)
        b_out = b_unw + (mic_vec - raw_vec)
        anchor_parts.append(b_out)

    # 3) Place bridging Ca2+ ions via minimum-image relative to anchor_ref (applying exact same global_shift first!)
    ca_out = np.zeros((0, 3), dtype=np.float64)
    if ca2_xyz is not None and len(ca2_xyz) > 0:
        dv = (ca2_xyz + global_shift) - anchor_ref
        ca_out = anchor_ref + dv - box * np.round(dv / box)
        anchor_parts.append(ca_out)

    # 4) Wrap solvent water O atoms around solute COM & keep ONLY 1st-shell hydration waters (<= water_shell_A) via cKDTree
    solute_all = np.vstack(anchor_parts) if anchor_parts else np.zeros((0, 3), dtype=np.float64)
    w_keep_idx = np.zeros(0, dtype=np.int64)
    w_out = np.zeros((0, 3), dtype=np.float64)
    if water_o_xyz is not None and len(water_o_xyz) > 0 and len(solute_all) > 0:
        sol_com = solute_all.mean(axis=0)
        dw = (water_o_xyz + global_shift) - sol_com
        w_mic = sol_com + dw - box * np.round(dw / box)
        tree = cKDTree(solute_all)
        dists, _ = tree.query(w_mic, distance_upper_bound=float(water_shell_A))
        w_keep_idx = np.where(dists <= float(water_shell_A))[0].astype(np.int64)
        w_out = w_mic[w_keep_idx]

    return {
        "target_xyz": t_out,
        "glycan_xyz_map": g_out,
        "binder_xyz": b_out,
        "ca2_xyz": ca_out,
        "water_o_xyz": w_out,
        "water_keep_indices": w_keep_idx,
    }


# ---------------------------------------------------------------------------
# Topology Preparation (PDB/mmCIF -> GLYCAM-06j-1 + Disulfides + Stage PDBs)
# ---------------------------------------------------------------------------
def _format_pdb_atom(
    record: str,
    serial: int,
    atom_name: str,
    resname: str,
    chain_id: str,
    resseq: int,
    x: float,
    y: float,
    z: float,
    element: str,
) -> str:
    an = atom_name.strip()
    if len(an) < 4 and len(element.strip()) == 1:
        an_col = f" {an:<3s}"
    else:
        an_col = f"{an:<4s}"[:4]
    return (
        f"{record:<6s}{serial:5d} {an_col} {resname.strip():>3s} {chain_id[0]:1s}{resseq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element.strip():>2s}\n"
    )


def detect_disulfide_pairs(
    ch: structure.ChainAtoms,
    *,
    cutoff_A: float = DISULFIDE_TARGET_CUTOFF_A,
) -> list[tuple[int, int, float]]:
    """Detect paired CYS/CYX residues whose SG-SG distance < `cutoff_A` (greedy closest-pair matching)."""
    cys_sg: list[tuple[int, np.ndarray]] = []
    for r_idx, (rn, rid) in enumerate(zip(ch.resnames, ch.resids)):
        if rn.upper() in ("CYS", "CYX"):
            pt = ch._atom_coord(r_idx, "SG")
            if pt is not None:
                cys_sg.append((int(rid), pt))
    cand_pairs: list[tuple[float, int, int]] = []
    for i in range(len(cys_sg)):
        for j in range(i + 1, len(cys_sg)):
            d = float(np.linalg.norm(cys_sg[i][1] - cys_sg[j][1]))
            if d < float(cutoff_A):
                cand_pairs.append((d, cys_sg[i][0], cys_sg[j][0]))
    cand_pairs.sort(key=lambda x: x[0])
    used: set[int] = set()
    pairs: list[tuple[int, int, float]] = []
    for d, r1, r2 in cand_pairs:
        if r1 in used or r2 in used:
            continue
        used.add(r1)
        used.add(r2)
        pairs.append((r1, r2, round(d, 3)))
    return pairs


def _detect_nglyc_asn_resid(
    target_chain: structure.ChainAtoms,
    glycan_c: structure.ChainAtoms | None,
    override_resid: int | None = None,
) -> int | None:
    """Detect the Chain A N-glycosylated ASN residue bonded to root NAG (Chain C C1)."""
    if override_resid is not None:
        return int(override_resid)
    if glycan_c is None or len(glycan_c.xyz) == 0:
        return None
    c1_pt = glycan_c._atom_coord(0, "C1")
    if c1_pt is None:
        return None
    best_rid: int | None = None
    best_d = 999.0
    for r_idx, (rn, rid) in enumerate(zip(target_chain.resnames, target_chain.resids)):
        if rn.upper() not in ("ASN", "NLN"):
            continue
        nd2 = target_chain._atom_coord(r_idx, "ND2")
        if nd2 is None:
            continue
        d = float(np.linalg.norm(nd2 - c1_pt))
        if d < best_d:
            best_d = d
            best_rid = int(rid)
    if best_rid is not None and best_d <= 3.0:
        return best_rid
    return None


def get_alpha16_downstream_chains(
    glycan_tree: dict[str, dict[str, str]] = A3G3F_CHAIN_TO_GLYCAM,
    *,
    root_bma_chain: str = "F",
    branch_atom: str = "O6",
) -> list[str]:
    """Return exact connected downstream sugar chains attached past `F:C6` (`F:O6` -> `H -> K -> N`, excluding `3`-arm `G/I/J/L/M`)."""
    downstream: list[str] = []
    frontier = [
        cid for cid, spec in glycan_tree.items()
        if spec["parent_chain"] == root_bma_chain and spec["parent_atom"] == branch_atom
    ]
    seen: set[str] = set()
    while frontier:
        cur = frontier.pop(0)
        if cur in seen:
            continue
        seen.add(cur)
        downstream.append(cur)
        for cid, spec in glycan_tree.items():
            if spec["parent_chain"] == cur and cid not in seen:
                frontier.append(cid)
    return downstream


def _rodrigues_rotate_points(pts: np.ndarray, origin: np.ndarray, axis_unit: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rigidly rotate 3D points `pts` around unit axis `axis_unit` passing through `origin` by `angle_rad`."""
    v = pts - origin
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    dot = np.sum(v * axis_unit[None, :], axis=1, keepdims=True)
    cross = np.cross(axis_unit[None, :], v)
    return origin + v * c + cross * s + axis_unit[None, :] * dot * (1.0 - c)


def seed_alpha16_rotamer_in_complex(
    glycan_chains: dict[str, structure.ChainAtoms],
    target_rotamer: str,
) -> tuple[dict[str, structure.ChainAtoms], dict[str, Any]]:
    """Rigidly rotate `F:O6` and all connected downstream `6`-arm atoms around `F:C5 -> F:C6` to hit `gg/-60, gt/+60, tg/180`."""
    rot_key = str(target_rotamer or "native").strip().lower()
    if rot_key not in VALID_ALPHA16_ROTAMERS:
        raise ValueError(f"Unsupported alpha1-6 rotamer {target_rotamer!r}; expected one of {VALID_ALPHA16_ROTAMERS}")
    if rot_key == "native":
        return glycan_chains, {"requested": "native", "applied": False}

    f_ch = glycan_chains.get("F")
    if f_ch is None or f_ch.n_res == 0:
        raise ValueError("Cannot seed alpha1-6 rotamer: core BMA chain 'F' missing")
    p_o5 = f_ch._atom_coord(0, "O5")
    p_c5 = f_ch._atom_coord(0, "C5")
    p_c6 = f_ch._atom_coord(0, "C6")
    p_o6 = f_ch._atom_coord(0, "O6")
    if any(p is None for p in (p_o5, p_c5, p_c6, p_o6)):
        raise ValueError("Cannot seed alpha1-6 rotamer: chain 'F' missing one of O5, C5, C6, O6")
    omega_init = _compute_dihedral_deg(p_o5, p_c5, p_c6, p_o6)  # type: ignore[arg-type]
    if omega_init is None:
        raise ValueError("Degenerate F:O5-C5-C6-O6 geometry; cannot compute initial omega")

    target_deg = ALPHA16_ROTAMER_TARGET_DEG[rot_key]
    delta_deg = ((target_deg - omega_init + 180.0) % 360.0) - 180.0
    axis = p_c6 - p_c5  # type: ignore[operator]
    axis_n = float(np.linalg.norm(axis))
    if axis_n < 1e-8:
        raise ValueError("Degenerate F:C5-C6 bond vector")
    axis_u = axis / axis_n
    angle_rad = math.radians(delta_deg)

    # Rotate F:O6 (inside chain F) + all connected downstream 6-arm sugar chains (H, K, N) rigidly!
    out_chains = dict(glycan_chains)
    f_xyz = f_ch.xyz.copy()
    o6_indices = [i for i, an in enumerate(f_ch.atom_names) if an.strip().upper() == "O6"]
    f_xyz[o6_indices] = _rodrigues_rotate_points(f_xyz[o6_indices], p_c6, axis_u, angle_rad)  # type: ignore[arg-type]
    out_chains["F"] = dataclasses.replace(f_ch, xyz=f_xyz)

    downstream = [cid for cid in get_alpha16_downstream_chains() if cid in out_chains]
    for cid in downstream:
        ch = out_chains[cid]
        if len(ch.xyz) > 0:
            rot_xyz = _rodrigues_rotate_points(ch.xyz, p_c6, axis_u, angle_rad)  # type: ignore[arg-type]
            out_chains[cid] = dataclasses.replace(ch, xyz=rot_xyz)

    p_o6_post = out_chains["F"]._atom_coord(0, "O6")
    omega_post = _compute_dihedral_deg(p_o5, p_c5, p_c6, p_o6_post)  # type: ignore[arg-type]
    assert omega_post is not None
    err_deg = abs(((omega_post - target_deg + 180.0) % 360.0) - 180.0)
    if err_deg > 1.0:
        raise RuntimeError(
            f"alpha1-6 rotamer seeding failed to hit {rot_key} ({target_deg} deg): post={omega_post:.2f} deg"
        )
    return out_chains, {
        "requested": rot_key,
        "applied": True,
        "target_omega_deg": target_deg,
        "initial_omega_deg": round(float(omega_init), 2),
        "post_omega_deg": round(float(omega_post), 2),
        "delta_deg": round(float(delta_deg), 2),
        "rotated_chains": downstream,
    }


def prepare_stage_pdb(
    input_struct: Path,
    out_pdb: Path,
    *,
    stage: str,
    track: str = "track4_polar",
    forcefield: str = "amber_glycam_opc",
    target_chain: str = "A",
    binder_chain: str = "B",
    ca2_chain: str = "O",
    n_glyc_resid: int | None = None,
    seed_alpha16_rotamer: str = "native",
) -> dict[str, Any]:
    """Emit stage-specific OpenMM-ready PDB with exact GLYCAM-06j-1 `NLN`/`A3G3F` naming, `SG-SG` disulfides & covalent linkages."""
    if stage not in MD_STAGES:
        raise ValueError(f"Unknown MD stage {stage!r}; expected one of {MD_STAGES}")
    if track not in VALID_TRACKS:
        raise ValueError(f"Unknown track {track!r}; expected one of {VALID_TRACKS}")
    if forcefield not in FORCEFIELD_PROFILES:
        raise ValueError(f"Unknown forcefield {forcefield!r}; expected one of {tuple(FORCEFIELD_PROFILES)}")

    cx = structure.load_structure(
        input_struct,
        target_chain=target_chain,
        binder_chain=binder_chain,
        glycan_chain_ids=SINGLE_GLYCAN_CHAINS,
    )
    t_ch = cx.all_chains.get(target_chain)
    b_ch = cx.all_chains.get(binder_chain)

    include_target = stage in ("holo", "neighbor_glycan", "bare", "apo_glycan")
    include_binder = stage != "apo_glycan"
    include_glycan = stage in ("holo", "neighbor_glycan", "apo_glycan")
    include_ca2 = (track == "track3_ca2") and (stage in ("holo", "neighbor_glycan"))
    use_glycam = FORCEFIELD_PROFILES[forcefield]["glycan_renaming"] == "glycam"

    if include_binder and (b_ch is None or b_ch.n_res == 0):
        raise ValueError(f"Binder chain {binder_chain!r} missing in {input_struct}")

    nglyc_rid = (
        _detect_nglyc_asn_resid(t_ch, cx.glycan_chains.get("C"), override_resid=n_glyc_resid)
        if (include_target and include_glycan and t_ch is not None)
        else None
    )

    # Detect native SG-SG disulfide pairs on target (< 2.5 A: Sushi4-5 C551-C596, C582-C609, C615-C710, C695-C723) & binder (< 2.3 A)
    disulfide_specs: list[dict[str, Any]] = []
    if include_target and t_ch is not None:
        for r1, r2, dist_A in detect_disulfide_pairs(t_ch, cutoff_A=DISULFIDE_TARGET_CUTOFF_A):
            disulfide_specs.append({"chain": target_chain, "resid1": r1, "resid2": r2, "sg_dist_A": dist_A})
    if include_binder and b_ch is not None:
        for r1, r2, dist_A in detect_disulfide_pairs(b_ch, cutoff_A=DISULFIDE_BINDER_CUTOFF_A):
            disulfide_specs.append({"chain": binder_chain, "resid1": r1, "resid2": r2, "sg_dist_A": dist_A})

    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for ss_idx, ds in enumerate(disulfide_specs, start=1):
        lines.append(
            f"SSBOND {ss_idx:3d} CYS {ds['chain']:1s} {ds['resid1']:4d}    "
            f"CYS {ds['chain']:1s} {ds['resid2']:4d}                          1555   1555 {ds['sg_dist_A']:5.2f}\n"
        )

    serial = 0
    atom_serial_map: dict[tuple[str, int, str], int] = {}
    bond_specs: list[dict[str, Any]] = []
    glycam_chains_written: dict[str, str] = {}
    ca2_written = 0

    def _emit_protein_chain(ch: structure.ChainAtoms, *, rename_nln_rid: int | None = None) -> None:
        nonlocal serial
        for r_idx, (rn, rid) in enumerate(zip(ch.resnames, ch.resids)):
            out_rn = "NLN" if (use_glycam and rename_nln_rid is not None and int(rid) == int(rename_nln_rid)) else rn.upper()
            for ai in ch._res_atom_indices[r_idx]:
                an = ch.atom_names[ai].strip().upper()
                el = (ch.elements[ai].strip().upper() or an[0])
                if el == "H" or an.startswith("H"):
                    continue  # Let OpenMM Modeller add exact FF hydrogens cleanly!
                serial += 1
                xyz = ch.xyz[ai]
                lines.append(_format_pdb_atom("ATOM", serial, an, out_rn, ch.chain_id, int(rid), xyz[0], xyz[1], xyz[2], el))
                atom_serial_map[(ch.chain_id, int(rid), an)] = serial
        lines.append("TER\n")

    if include_target:
        if t_ch is None or t_ch.n_res == 0:
            raise ValueError(f"Target chain {target_chain!r} missing in {input_struct}")
        _emit_protein_chain(t_ch, rename_nln_rid=nglyc_rid)

    if include_binder and b_ch is not None:
        _emit_protein_chain(b_ch, rename_nln_rid=None)

    glycan_chains_use = dict(cx.glycan_chains)
    rotamer_meta: dict[str, Any] = {"requested": str(seed_alpha16_rotamer), "applied": False}
    if include_glycan and str(seed_alpha16_rotamer).strip().lower() != "native":
        glycan_chains_use, rotamer_meta = seed_alpha16_rotamer_in_complex(glycan_chains_use, seed_alpha16_rotamer)

    if include_glycan:
        for cid in SINGLE_GLYCAN_CHAINS:
            gch = glycan_chains_use.get(cid)
            if gch is None or gch.n_res == 0:
                continue
            spec = A3G3F_CHAIN_TO_GLYCAM[cid]
            out_rn = spec["glycam"] if use_glycam else spec["ccd"]
            glycam_chains_written[cid] = out_rn
            rid = int(gch.resids[0])
            for ai in gch._res_atom_indices[0]:
                raw_an = gch.atom_names[ai].strip().upper()
                el = (gch.elements[ai].strip().upper() or raw_an[0])
                if el == "H" or raw_an.startswith("H") or raw_an == "O1":
                    continue
                an = GLYCAM_NAG_ATOM_RENAME.get(raw_an, raw_an) if (use_glycam and spec["ccd"] == "NAG") else raw_an
                serial += 1
                xyz = gch.xyz[ai]
                lines.append(_format_pdb_atom("HETATM", serial, an, out_rn, cid, rid, xyz[0], xyz[1], xyz[2], el))
                atom_serial_map[(cid, rid, an)] = serial
            lines.append("TER\n")

        for cid, spec in A3G3F_CHAIN_TO_GLYCAM.items():
            if cid not in glycam_chains_written:
                continue
            gch = glycan_chains_use[cid]
            child_rid = int(gch.resids[0])
            child_key = (cid, child_rid, "C1")
            p_cid = spec["parent_chain"]
            p_atom = spec["parent_atom"]
            if p_cid == "A":
                if nglyc_rid is None:
                    continue
                parent_key = (target_chain, int(nglyc_rid), p_atom)
            else:
                if p_cid not in glycam_chains_written:
                    continue
                parent_key = (p_cid, int(glycan_chains_use[p_cid].resids[0]), p_atom)
            if parent_key in atom_serial_map and child_key in atom_serial_map:
                s1, s2 = atom_serial_map[parent_key], atom_serial_map[child_key]
                bond_specs.append(
                    {
                        "parent": {"chain": parent_key[0], "resid": parent_key[1], "atom": parent_key[2], "serial": s1},
                        "child": {"chain": child_key[0], "resid": child_key[1], "atom": child_key[2], "serial": s2},
                    }
                )
                lines.append(f"CONECT{s1:5d}{s2:5d}\n")

    # Emit CONECT records for all detected SG-SG disulfides
    for ds in disulfide_specs:
        k1 = (ds["chain"], int(ds["resid1"]), "SG")
        k2 = (ds["chain"], int(ds["resid2"]), "SG")
        if k1 in atom_serial_map and k2 in atom_serial_map:
            lines.append(f"CONECT{atom_serial_map[k1]:5d}{atom_serial_map[k2]:5d}\n")

    if include_ca2:
        ca_pts: list[tuple[str, int, np.ndarray]] = []
        o_ch = cx.all_chains.get(ca2_chain)
        if o_ch is not None and len(o_ch.xyz) > 0:
            for r_idx, (rn, rid) in enumerate(zip(o_ch.resnames, o_ch.resids)):
                if rn.upper() == "CA":
                    ca_pts.append((ca2_chain, int(rid), o_ch.xyz[o_ch._res_atom_indices[r_idx][0]]))
        else:
            for cid, ch in cx.all_chains.items():
                for r_idx, (rn, rid) in enumerate(zip(ch.resnames, ch.resids)):
                    if rn.upper() == "CA":
                        ca_pts.append((cid, int(rid), ch.xyz[ch._res_atom_indices[r_idx][0]]))
        for cid, rid, xyz in ca_pts:
            serial += 1
            ca2_written += 1
            lines.append(_format_pdb_atom("HETATM", serial, "CA", "CA", cid, rid, xyz[0], xyz[1], xyz[2], "CA"))
            lines.append("TER\n")

    lines.append("END\n")
    out_pdb.write_text("".join(lines), encoding="utf-8")

    return {
        "stage": stage,
        "track": track,
        "forcefield": forcefield,
        "pdb_path": str(out_pdb),
        "n_heavy_atoms": serial,
        "include_target": include_target,
        "include_binder": include_binder,
        "include_glycan": include_glycan,
        "include_ca2": include_ca2,
        "n_glyc_asn_resid": nglyc_rid,
        "n_glycan_residues": len(glycam_chains_written),
        "glycan_residue_codes": glycam_chains_written,
        "n_glycosidic_bonds": len(bond_specs),
        "glycosidic_bonds": bond_specs,
        "n_disulfide_bonds": len(disulfide_specs),
        "disulfide_bonds": disulfide_specs,
        "alpha16_rotamer_seeding": rotamer_meta,
        "n_ca2_ions": ca2_written,
    }


# ---------------------------------------------------------------------------
# Streaming Multi-Model PDB Reader (Bounded Memory, PBC-Aware) & Scorers
# ---------------------------------------------------------------------------
def _parse_frame_atom_lines(
    atom_lines: Sequence[str],
    *,
    frame_idx: int,
    box_A: np.ndarray | None,
    target_chain: str,
    binder_chain: str,
    apply_pbc_recenter: bool = True,
    water_shell_A: float = WATER_SHELL_CUTOFF_A,
) -> dict[str, Any]:
    chains: dict[str, list[tuple[int, str, str, str, tuple[float, float, float]]]] = {}
    water_o: list[tuple[float, float, float]] = []
    ca2_pts: list[tuple[float, float, float]] = []
    for ln in atom_lines:
        if len(ln) < 54:
            continue
        an = ln[12:16].strip().upper()
        rn = ln[17:20].strip().upper()
        cid = ln[21:22].strip() or "X"
        try:
            rid = int(ln[22:26].strip())
            x = float(ln[30:38])
            y = float(ln[38:46])
            z = float(ln[46:54])
        except ValueError:
            continue
        el = (ln[76:78].strip().upper() if len(ln) >= 78 else "") or an[0]
        if rn in ("HOH", "WAT", "TIP3", "OPC"):
            if el == "O" or an.startswith("O"):
                water_o.append((x, y, z))
            continue
        if rn in ("NA", "CL", "K"):
            continue
        if rn == "CA" and (el == "CA" or an == "CA"):
            ca2_pts.append((x, y, z))
            continue
        if el == "H" or an.startswith("H"):
            continue
        chains.setdefault(cid, []).append((rid, rn, an, el, (x, y, z)))

    chain_objs: dict[str, structure.ChainAtoms] = {}
    for cid, entries in chains.items():
        res_order: list[tuple[int, str]] = []
        res_map: dict[int, int] = {}
        anames, els, xyzs, ares = [], [], [], []
        for rid, rn, an, el, pt in entries:
            if rid not in res_map:
                res_map[rid] = len(res_order)
                res_order.append((rid, rn))
            anames.append(an)
            els.append(el)
            xyzs.append(pt)
            ares.append(res_map[rid])
        chain_objs[cid] = structure.ChainAtoms(
            chain_id=cid,
            resnames=[r for _, r in res_order],
            resids=[rid for rid, _ in res_order],
            atom_names=anames,
            elements=els,
            xyz=np.asarray(xyzs, dtype=np.float64),
            atom_res=np.asarray(ares, dtype=np.int64),
        )
    gly_chains = {cid: ch for cid, ch in chain_objs.items() if cid in SINGLE_GLYCAN_CHAINS}
    t_ch = chain_objs.get(target_chain)
    b_ch = chain_objs.get(binder_chain)
    w_arr = np.asarray(water_o, dtype=np.float64) if water_o else np.zeros((0, 3), dtype=np.float64)
    ca_arr = np.asarray(ca2_pts, dtype=np.float64) if ca2_pts else np.zeros((0, 3), dtype=np.float64)

    if apply_pbc_recenter and box_A is not None:
        rec = recenter_complex_pbc(
            target_xyz=t_ch.xyz if t_ch is not None else None,
            glycan_xyz_map={cid: ch.xyz for cid, ch in gly_chains.items()},
            binder_xyz=b_ch.xyz if b_ch is not None else None,
            ca2_xyz=ca_arr,
            water_o_xyz=w_arr,
            box_A=box_A,
            water_shell_A=water_shell_A,
        )
        if t_ch is not None and rec["target_xyz"] is not None:
            t_ch = dataclasses.replace(t_ch, xyz=rec["target_xyz"])
        if b_ch is not None and rec["binder_xyz"] is not None:
            b_ch = dataclasses.replace(b_ch, xyz=rec["binder_xyz"])
        for cid in list(gly_chains):
            if cid in rec["glycan_xyz_map"]:
                gly_chains[cid] = dataclasses.replace(gly_chains[cid], xyz=rec["glycan_xyz_map"][cid])
        ca_arr = rec["ca2_xyz"]
        w_arr = rec["water_o_xyz"]

    return {
        "frame_idx": frame_idx,
        "box_A": box_A,
        "target": t_ch,
        "binder": b_ch,
        "glycan_chains": gly_chains,
        "water_o_xyz": w_arr,
        "ca2_xyz": ca_arr,
    }


def load_multimodel_pdb_frames(
    pdb_path: Path,
    *,
    target_chain: str = "A",
    binder_chain: str = "B",
    ca2_chain: str = "O",
    apply_pbc_recenter: bool = True,
) -> list[dict[str, Any]]:
    """Stream multi-model PDB line-by-line (never `read_text()` entire file), honoring `CRYST1` PBC recentering."""
    frames: list[dict[str, Any]] = []
    cur_atoms: list[str] = []
    cur_box: np.ndarray | None = None
    in_model = False

    def _flush() -> None:
        nonlocal cur_atoms
        if cur_atoms:
            frames.append(
                _parse_frame_atom_lines(
                    cur_atoms,
                    frame_idx=len(frames),
                    box_A=cur_box,
                    target_chain=target_chain,
                    binder_chain=binder_chain,
                    apply_pbc_recenter=apply_pbc_recenter,
                )
            )
            cur_atoms = []

    with pdb_path.open("r", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if ln.startswith("CRYST1") and len(ln) >= 33:
                try:
                    lx = float(ln[6:15])
                    ly = float(ln[15:24])
                    lz = float(ln[24:33])
                    if lx > 0 and ly > 0 and lz > 0:
                        cur_box = np.asarray([lx, ly, lz], dtype=np.float64)
                except ValueError:
                    pass
            elif ln.startswith("MODEL"):
                if cur_atoms:
                    _flush()
                in_model = True
            elif ln.startswith("ENDMDL"):
                _flush()
                in_model = False
            elif ln.startswith(("ATOM  ", "HETATM")):
                cur_atoms.append(ln)
    if cur_atoms and not in_model:
        _flush()
    elif cur_atoms:
        _flush()
    return frames


def _kabsch_rmsd(p: np.ndarray, q: np.ndarray) -> float:
    if len(p) == 0 or len(p) != len(q):
        return 0.0
    if len(p) < 3:
        return float(np.sqrt(np.mean(np.sum((p - q) ** 2, axis=1))))
    rot, mc, tc = structure.kabsch_align(p, q)
    aligned = (p - mc) @ rot + tc
    return float(np.sqrt(np.mean(np.sum((aligned - q) ** 2, axis=1))))


def _compute_dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float | None:
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    n1 = float(np.linalg.norm(b1))
    if n1 < 1e-8:
        return None
    b1 = b1 / n1
    v = b0 - float(np.dot(b0, b1)) * b1
    w = b2 - float(np.dot(b2, b1)) * b1
    return float(math.degrees(math.atan2(float(np.dot(np.cross(b1, v), w)), float(np.dot(v, w)))))


def classify_man_a16_omega_rotamer(omega_deg: float) -> str:
    """Classify Man(a1-6) exocyclic C5-C6 omega torsion (O5-C5-C6-O6): gg (-60), gt (+60), tg (180)."""
    w = ((float(omega_deg) + 180.0) % 360.0) - 180.0
    if -120.0 <= w < 0.0:
        return "gg"
    if 0.0 <= w < 120.0:
        return "gt"
    return "tg"


def _measure_cis_pro_omega_deg(b_ch: structure.ChainAtoms, cis_pro_resid: int | None) -> float | None:
    if cis_pro_resid is None:
        return None
    rid_to_idx = {int(r): i for i, r in enumerate(b_ch.resids)}
    idx = rid_to_idx.get(int(cis_pro_resid))
    if idx is None or idx == 0:
        return None
    p0 = b_ch._atom_coord(idx - 1, "CA")
    p1 = b_ch._atom_coord(idx - 1, "C")
    p2 = b_ch._atom_coord(idx, "N")
    p3 = b_ch._atom_coord(idx, "CA")
    if any(x is None for x in (p0, p1, p2, p3)):
        return None
    return _compute_dihedral_deg(p0, p1, p2, p3)  # type: ignore[arg-type]


def _align_glycan_frames_to_target(
    frames: Sequence[dict[str, Any]],
    ref_frame: dict[str, Any],
) -> tuple[list[dict[str, np.ndarray]], list[np.ndarray]]:
    """Superpose each frame onto `ref_frame` target CA atoms; return per-frame aligned glycan dicts & target heavy xyz."""
    t0 = ref_frame.get("target")
    t0_ca = t0.ca_coords() if (t0 is not None and t0.n_res > 0) else np.zeros((0, 3), dtype=np.float64)
    aligned_glys: list[dict[str, np.ndarray]] = []
    aligned_tgts: list[np.ndarray] = []
    for fr in frames:
        tf = fr.get("target")
        tf_ca = tf.ca_coords() if (tf is not None and tf.n_res > 0) else np.zeros((0, 3), dtype=np.float64)
        use_align = len(t0_ca) >= 3 and len(tf_ca) == len(t0_ca)
        if use_align:
            rot, mc, tc = structure.kabsch_align(tf_ca, t0_ca)
            aligned_tgts.append((tf.xyz - mc) @ rot + tc)
            aligned_glys.append({cid: (ch.xyz - mc) @ rot + tc for cid, ch in fr["glycan_chains"].items() if len(ch.xyz) > 0})
        else:
            aligned_tgts.append(tf.xyz.copy() if (tf is not None and len(tf.xyz) > 0) else np.zeros((0, 3), dtype=np.float64))
            aligned_glys.append({cid: ch.xyz.copy() for cid, ch in fr["glycan_chains"].items() if len(ch.xyz) > 0})
    return aligned_glys, aligned_tgts


def _compute_glycan_stabilization_metrics(
    eval_frames: Sequence[dict[str, Any]],
    ref_frame: dict[str, Any],
    *,
    prefix: str = "holo",
) -> dict[str, Any]:
    """Compute W11-54 glycan heavy-atom RMSD vs Ref Frame 0, per-arm Gal(L/M/N) RMSD, and aligned heavy-atom RMSF."""
    aligned_glys, _ = _align_glycan_frames_to_target(eval_frames, ref_frame)
    ref_glys = {cid: ch.xyz for cid, ch in ref_frame["glycan_chains"].items() if len(ch.xyz) > 0}
    common_cids = [cid for cid in SINGLE_GLYCAN_CHAINS if cid in ref_glys and all(cid in g and len(g[cid]) == len(ref_glys[cid]) for g in aligned_glys)]
    if not common_cids or not aligned_glys:
        return {
            "glycan_heavy_rmsd_vs_ref_A": 0.0,
            **{f"terminal_gal_{arm}_rmsd_A": None for arm in TERMINAL_GAL_ARMS},
            f"{prefix}_glycan_rmsf_A": 0.0,
            f"{prefix}_terminal_gal_rmsf_A": {arm: None for arm in TERMINAL_GAL_ARMS},
        }

    ref_all = np.vstack([ref_glys[c] for c in common_cids])
    traj_all = np.stack([np.vstack([g[c] for c in common_cids]) for g in aligned_glys], axis=0)  # (T, N, 3)
    rmsd_all = np.sqrt(np.mean(np.sum((traj_all - ref_all[None, :, :]) ** 2, axis=2), axis=1))
    mean_all = traj_all.mean(axis=0)
    rmsf_all = float(np.mean(np.sqrt(np.mean(np.sum((traj_all - mean_all[None, :, :]) ** 2, axis=2), axis=0))))

    arm_rmsds: dict[str, float | None] = {}
    arm_rmsfs: dict[str, float | None] = {}
    for arm in TERMINAL_GAL_ARMS:
        if arm in common_cids:
            ref_a = ref_glys[arm]
            tr_a = np.stack([g[arm] for g in aligned_glys], axis=0)
            arm_rmsds[f"terminal_gal_{arm}_rmsd_A"] = round(
                float(np.mean(np.sqrt(np.mean(np.sum((tr_a - ref_a[None, :, :]) ** 2, axis=2), axis=1)))), 3
            )
            mu_a = tr_a.mean(axis=0)
            arm_rmsfs[arm] = round(
                float(np.mean(np.sqrt(np.mean(np.sum((tr_a - mu_a[None, :, :]) ** 2, axis=2), axis=0)))), 3
            )
        else:
            arm_rmsds[f"terminal_gal_{arm}_rmsd_A"] = None
            arm_rmsfs[arm] = None

    return {
        "glycan_heavy_rmsd_vs_ref_A": round(float(np.mean(rmsd_all)), 3),
        **arm_rmsds,
        f"{prefix}_glycan_rmsf_A": round(rmsf_all, 3),
        f"{prefix}_terminal_gal_rmsf_A": arm_rmsfs,
    }


def _cluster_kmedoids_deterministic(dist_mat: np.ndarray, k: int) -> tuple[list[int], np.ndarray]:
    """Deterministic farthest-first + PAM k-medoids clustering on a (T, T) RMSD matrix (zero external deps)."""
    n = int(dist_mat.shape[0])
    k = max(1, min(int(k), n))
    medoids: list[int] = [int(np.argmin(dist_mat.sum(axis=1)))]
    while len(medoids) < k:
        min_to_med = dist_mat[:, medoids].min(axis=1)
        nxt = int(np.argmax(min_to_med))
        if nxt in medoids:
            break
        medoids.append(nxt)
    labels = np.argmin(dist_mat[:, medoids], axis=1)
    for _ in range(20):
        new_medoids = list(medoids)
        for ci in range(len(medoids)):
            members = np.where(labels == ci)[0]
            if len(members) > 0:
                sub = dist_mat[np.ix_(members, members)]
                new_medoids[ci] = int(members[int(np.argmin(sub.sum(axis=1)))])
        new_labels = np.argmin(dist_mat[:, new_medoids], axis=1)
        if new_medoids == medoids and np.array_equal(new_labels, labels):
            break
        medoids, labels = new_medoids, new_labels
    return medoids, labels


def _write_frame_to_pdb(fr: dict[str, Any], out_pdb: Path) -> None:
    """Write a single parsed trajectory frame (target + glycan chains) to a clean PDB file."""
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    ser = 0
    tf = fr.get("target")
    if tf is not None:
        for r_idx, (rn, rid) in enumerate(zip(tf.resnames, tf.resids)):
            for ai in tf._res_atom_indices[r_idx]:
                ser += 1
                xyz = tf.xyz[ai]
                lines.append(_format_pdb_atom("ATOM", ser, tf.atom_names[ai], rn, tf.chain_id, int(rid), xyz[0], xyz[1], xyz[2], tf.elements[ai]))
        lines.append("TER\n")
    for cid in SINGLE_GLYCAN_CHAINS:
        gch = fr["glycan_chains"].get(cid)
        if gch is None or gch.n_res == 0:
            continue
        rid = int(gch.resids[0])
        rn = gch.resnames[0]
        for ai in gch._res_atom_indices[0]:
            ser += 1
            xyz = gch.xyz[ai]
            lines.append(_format_pdb_atom("HETATM", ser, gch.atom_names[ai], rn, cid, rid, xyz[0], xyz[1], xyz[2], gch.elements[ai]))
        lines.append("TER\n")
    lines.append("END\n")
    out_pdb.write_text("".join(lines), encoding="utf-8")


def analyze_apo_glycan_trajectory(
    frames: Sequence[dict[str, Any]],
    *,
    out_dir: Path | None = None,
    full_bare_map: structure.FullBareStericMap | None = None,
    n_clusters: int = 5,
    equil_discard_frac: float = 0.0,
) -> dict[str, Any]:
    """W11-54 apo target glycan conformer sampler: Man(a1-6) omega rotamers, L/M/N exposure & FullBare clearance, and medoid clusters."""
    if not frames:
        raise ValueError("apo_glycan trajectory has 0 frames")
    f0 = frames[0]
    t0 = f0.get("target")
    if t0 is None or t0.n_res == 0:
        raise ValueError("apo_glycan Frame 0 missing target Sushi 4-5 chain")

    prod_frames = frames[1:] if len(frames) > 1 else frames
    discard_n = int(len(prod_frames) * float(equil_discard_frac))
    eval_frames = prod_frames[min(discard_n, len(prod_frames) - 1) :]
    n_ev = len(eval_frames)

    aligned_glys, aligned_tgts = _align_glycan_frames_to_target(eval_frames, f0)
    stab = _compute_glycan_stabilization_metrics(eval_frames, f0, prefix="apo")

    # 1) Man(a1-6) omega torsion (BMA F: O5-C5-C6-O6) rotamer populations (gg -60, gt +60, tg 180)
    omega_vals: list[float] = []
    rotamer_per_frame: list[str] = []
    for fr in eval_frames:
        f_ch = fr["glycan_chains"].get("F")
        om: float | None = None
        if f_ch is not None and f_ch.n_res > 0:
            p0 = f_ch._atom_coord(0, "O5")
            p1 = f_ch._atom_coord(0, "C5")
            p2 = f_ch._atom_coord(0, "C6")
            p3 = f_ch._atom_coord(0, "O6")
            if all(p is not None for p in (p0, p1, p2, p3)):
                om = _compute_dihedral_deg(p0, p1, p2, p3)  # type: ignore[arg-type]
        if om is not None:
            omega_vals.append(om)
            rotamer_per_frame.append(classify_man_a16_omega_rotamer(om))
        else:
            rotamer_per_frame.append("unknown")
    n_om = max(1, len(omega_vals))
    omega_rotamers = {
        k: round(sum(1 for r in rotamer_per_frame if r == k) / n_om, 3) if omega_vals else None
        for k in ("gg", "gt", "tg")
    }

    # 2) Per-arm (L, M, N) Sushi4 distance, stem-arm angle, Sushi4-5 folded-back vs solvent-exposed, & FullBare clearance
    rmin = min(int(r) for r in t0.resids)
    s4_lo, s4_hi = (rmin, rmin + 83) if rmin < 100 else optc.S4_ALIGN_RANGE
    s4_res_mask = [i for i, rid in enumerate(t0.resids) if s4_lo <= int(rid) <= s4_hi]
    nglyc_rid = _detect_nglyc_asn_resid(t0, f0["glycan_chains"].get("C"))

    arm_stats: dict[str, dict[str, Any]] = {}
    arm_exposed_flags: dict[str, list[bool]] = {arm: [] for arm in TERMINAL_GAL_ARMS}
    for arm in TERMINAL_GAL_ARMS:
        s4_dists: list[float] = []
        angles_deg: list[float] = []
        min_d_s45: list[float] = []
        fb_min_dists: list[float] = []
        folded_cnt = 0
        fb_clear_cnt = 0
        exp_clear_cnt = 0
        for fi, fr in enumerate(eval_frames):
            g_arm = fr["glycan_chains"].get(arm)
            tf = fr["target"]
            if g_arm is None or len(g_arm.xyz) == 0 or tf is None or len(tf.xyz) == 0:
                arm_exposed_flags[arm].append(False)
                continue
            gal_com = g_arm.xyz.mean(axis=0)
            s4_pts = [pt for idx in s4_res_mask if idx < tf.n_res and (pt := tf._atom_coord(idx, "CA")) is not None]
            s4_com = np.asarray(s4_pts, dtype=np.float64).mean(axis=0) if s4_pts else tf.xyz.mean(axis=0)
            s4_dists.append(float(np.linalg.norm(gal_com - s4_com)))

            # Stem-to-arm angle at N624 CA (N624:CA->R1:C1 vs N624:CA->GAL_COM)
            g_c = fr["glycan_chains"].get("C")
            if nglyc_rid is not None and g_c is not None and g_c.n_res > 0:
                n_idx = next((i for i, r in enumerate(tf.resids) if int(r) == int(nglyc_rid)), None)
                c1_pt = g_c._atom_coord(0, "C1")
                n_ca = tf._atom_coord(n_idx, "CA") if n_idx is not None else None
                if n_ca is not None and c1_pt is not None:
                    v1 = c1_pt - n_ca
                    v2 = gal_com - n_ca
                    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
                    if denom > 1e-8:
                        cos_t = max(-1.0, min(1.0, float(np.dot(v1, v2)) / denom))
                        angles_deg.append(float(math.degrees(math.acos(cos_t))))

            d_s45 = float(cKDTree(tf.xyz).query(g_arm.xyz)[0].min())
            min_d_s45.append(d_s45)
            is_folded = d_s45 < 4.5
            if is_folded:
                folded_cnt += 1

            is_fb_clear = True
            if full_bare_map is not None:
                pred_s4 = (rmin, rmin + int(full_bare_map.s4_range[1] - full_bare_map.s4_range[0])) if rmin < 100 else full_bare_map.s4_range
                cx_arm = structure.ComplexCoords(target=tf, binder=g_arm, all_chains={"A": tf, "B": g_arm}, glycan_chains={})
                fb_res = structure.compute_full_bare_steric_clashes(
                    cx_arm, full_bare_map, pred_s4_range=pred_s4, cutoff=3.0, target_chain="A", binder_chain="B"
                )
                fb_min_dists.append(float(fb_res["full_bare_min_dist"]))
                is_fb_clear = int(fb_res["full_bare_clash_atoms"]) == 0
            if is_fb_clear:
                fb_clear_cnt += 1
            exp_ok = (not is_folded) and is_fb_clear
            if exp_ok:
                exp_clear_cnt += 1
            arm_exposed_flags[arm].append(exp_ok)

        nf = max(1, len(s4_dists))
        arm_stats[arm] = {
            "sushi4_dist_mean_A": round(float(np.mean(s4_dists)), 2) if s4_dists else None,
            "sushi4_dist_std_A": round(float(np.std(s4_dists)), 2) if s4_dists else None,
            "stem_arm_angle_mean_deg": round(float(np.mean(angles_deg)), 1) if angles_deg else None,
            "min_dist_to_sushi45_mean_A": round(float(np.mean(min_d_s45)), 2) if min_d_s45 else None,
            "folded_back_frac": round(folded_cnt / nf, 3),
            "full_bare_min_dist_mean_A": round(float(np.mean(fb_min_dists)), 2) if fb_min_dists else None,
            "full_bare_non_clashing_frac": round(fb_clear_cnt / nf, 3),
            "solvent_exposed_and_clear_frac": round(exp_clear_cnt / nf, 3),
        }

    # 3) Deterministic k-medoids conformer clustering on aligned A3G3F heavy-atom pairwise RMSD matrix
    common_cids = [cid for cid in SINGLE_GLYCAN_CHAINS if all(cid in g for g in aligned_glys)]
    clusters_out: list[dict[str, Any]] = []
    if common_cids and n_ev > 0:
        mat = np.stack([np.vstack([g[c] for c in common_cids]) for g in aligned_glys], axis=0)  # (T, N, 3)
        diff = mat[:, None, :, :] - mat[None, :, :, :]
        dist_mat = np.sqrt(np.mean(np.sum(diff * diff, axis=3), axis=2))
        medoids, labels = _cluster_kmedoids_deterministic(dist_mat, k=min(max(1, int(n_clusters)), n_ev))
        ranked = sorted(
            [(int(np.sum(labels == ci)), ci, medoids[ci]) for ci in range(len(medoids))],
            key=lambda x: (-x[0], x[2]),
        )
        for rank, (cnt, _ci, med_local_idx) in enumerate(ranked, start=1):
            med_fr = eval_frames[med_local_idx]
            pdb_path_str: str | None = None
            if out_dir is not None:
                c_pdb = out_dir / f"apo_glycan_cluster_{rank:02d}.pdb"
                _write_frame_to_pdb(med_fr, c_pdb)
                pdb_path_str = str(c_pdb)
            clusters_out.append(
                {
                    "cluster_id": rank,
                    "pdb_path": pdb_path_str,
                    "frame_idx": int(med_fr["frame_idx"]),
                    "n_frames": int(cnt),
                    "population_weight": round(cnt / n_ev, 4),
                    "man_a16_rotamer": rotamer_per_frame[med_local_idx],
                    "arm_exposed_and_clear": {arm: bool(arm_exposed_flags[arm][med_local_idx]) for arm in TERMINAL_GAL_ARMS},
                }
            )

    return {
        "stage": "apo_glycan",
        "reference_frame_idx": 0,
        "n_frames_total": len(frames),
        "n_frames_eval": n_ev,
        "equil_discard_frac": float(equil_discard_frac),
        "man_a16_omega_mean_deg": round(float(np.mean(omega_vals)), 1) if omega_vals else None,
        "man_a16_omega_std_deg": round(float(np.std(omega_vals)), 1) if omega_vals else None,
        "man_a16_omega_rotamers": omega_rotamers,
        "arm_conformer_stats": arm_stats,
        "n_clusters": len(clusters_out),
        "clusters": clusters_out,
        **stab,
    }


def _detect_cis_pro_resid(b_ch: structure.ChainAtoms) -> int | None:
    for rn, rid in zip(b_ch.resnames, b_ch.resids):
        if rn.upper() == "PRO":
            om = _measure_cis_pro_omega_deg(b_ch, int(rid))
            if om is not None and abs(om) < 30.0:
                return int(rid)
    return None


def _stack_glycan_xyz(glycan_chains: dict[str, structure.ChainAtoms], *, exclude: set[str] | None = None) -> np.ndarray:
    pts = [ch.xyz for cid, ch in sorted(glycan_chains.items()) if len(ch.xyz) > 0 and (exclude is None or cid not in exclude)]
    return np.vstack(pts) if pts else np.zeros((0, 3), dtype=np.float64)


def _select_pocket_heavy_indices(
    binder: structure.ChainAtoms,
    ref_glycan_xyz: np.ndarray | None = None,
    pocket_resids: Sequence[int] | None = None,
) -> np.ndarray:
    """Select 1st-shell polar/aromatic heavy-atom indices on `binder` via cKDTree (within 6.0 A of glycan, or all polar/aromatic)."""
    if pocket_resids is not None:
        p_set = {int(r) for r in pocket_resids}
    elif ref_glycan_xyz is not None and len(ref_glycan_xyz) > 0 and len(binder.xyz) > 0:
        tree = cKDTree(ref_glycan_xyz)
        min_d, _ = tree.query(binder.xyz, distance_upper_bound=6.0)
        p_set = {
            int(binder.resids[int(binder.atom_res[i])])
            for i in range(len(binder.xyz))
            if min_d[i] <= 6.0 and binder.resnames[int(binder.atom_res[i])].upper() in POLAR_AROMATIC_RESNAMES
        }
    else:
        p_set = {
            int(rid) for rn, rid in zip(binder.resnames, binder.resids) if rn.upper() in POLAR_AROMATIC_RESNAMES
        }
    idxs = [i for i in range(len(binder.xyz)) if int(binder.resids[int(binder.atom_res[i])]) in p_set]
    if not idxs:
        idxs = list(range(len(binder.xyz)))
    return np.asarray(idxs, dtype=np.int64)


def analyze_stage_trajectory(
    frames: Sequence[dict[str, Any]],
    *,
    stage: str,
    track: str = "track4_polar",
    winner_gal: str = "L",
    pocket_resids: Sequence[int] | None = None,
    full_bare_map: structure.FullBareStericMap | None = None,
    equil_discard_frac: float = 0.0,
) -> dict[str, Any]:
    """Compute quantitative MD metrics relative to Minimized Reference Frame 0 using O(N log N) cKDTree queries.

    Frame 0 is ALWAYS the minimized pre-equilibration reference structure so equilibration drift/Ca2+ loss is never hidden;
    by default `equil_discard_frac=0.0` evaluates all production frames `frames[1:]` (or `[frames[0]]` if single-frame).
    """
    if not frames:
        raise ValueError(f"Trajectory for stage {stage!r} has 0 frames")
    f0 = frames[0]
    b0: structure.ChainAtoms | None = f0["binder"]
    t0: structure.ChainAtoms | None = f0["target"]
    if b0 is None or b0.n_res == 0:
        raise ValueError(f"Frame 0 missing binder chain in stage {stage!r}")

    prod_frames = frames[1:] if len(frames) > 1 else frames
    discard_n = int(len(prod_frames) * float(equil_discard_frac))
    eval_frames = prod_frames[min(discard_n, len(prod_frames) - 1) :]
    out: dict[str, Any] = {
        "stage": stage,
        "track": track,
        "reference_frame_idx": 0,
        "n_frames_total": len(frames),
        "n_frames_eval": len(eval_frames),
        "equil_discard_frac": float(equil_discard_frac),
    }

    if stage == "apo":
        ca0 = b0.ca_coords()
        pkt_idx = _select_pocket_heavy_indices(b0, pocket_resids=pocket_resids)
        pkt0 = b0.xyz[pkt_idx]
        bb_rmsds: list[float] = []
        pkt_rmsds: list[float] = []
        for fr in eval_frames:
            bf = fr["binder"]
            ca_f = bf.ca_coords()
            bb_rmsds.append(_kabsch_rmsd(ca_f, ca0))
            if len(ca0) >= 3 and len(ca_f) == len(ca0):
                rot, mc, tc = structure.kabsch_align(ca_f, ca0)
                pkt_al = (bf.xyz[pkt_idx] - mc) @ rot + tc
                pkt_rmsds.append(float(np.sqrt(np.mean(np.sum((pkt_al - pkt0) ** 2, axis=1)))))
            else:
                pkt_rmsds.append(_kabsch_rmsd(bf.xyz[pkt_idx], pkt0))
        out.update(
            {
                "n_pocket_atoms": int(len(pkt_idx)),
                "apo_bb_rmsd_mean_A": round(float(np.mean(bb_rmsds)), 3),
                "apo_bb_rmsd_max_A": round(float(np.max(bb_rmsds)), 3),
                "apo_pocket_heavy_rmsd_mean_A": round(float(np.mean(pkt_rmsds)), 3),
                "apo_pocket_heavy_rmsd_p90_A": round(float(np.percentile(pkt_rmsds, 90)), 3),
            }
        )
        return out

    if stage == "holo":
        g0_all = _stack_glycan_xyz(f0["glycan_chains"])
        ref_if_xyz = np.vstack([b0.ca_coords(), g0_all]) if len(g0_all) > 0 else b0.ca_coords()

        def _glycan_bsa(fr: dict[str, Any]) -> float:
            g_pts = _stack_glycan_xyz(fr["glycan_chains"])
            if len(g_pts) == 0 or len(fr["binder"].xyz) == 0:
                return 0.0
            g_els = [el for cid, ch in sorted(fr["glycan_chains"].items()) for el in ch.elements]
            g_fake = structure.ChainAtoms(
                chain_id="G", resnames=["GLY"], resids=[1],
                atom_names=[f"A{i}" for i in range(len(g_pts))],
                elements=g_els, xyz=g_pts, atom_res=np.zeros(len(g_pts), dtype=np.int64),
            )
            return float(optc._compute_bsa(fr["binder"], g_fake))

        bsa0 = _glycan_bsa(f0)
        cis_pro_rid = _detect_cis_pro_resid(b0) if track == "track3_ca2" else None
        hcut = float(MD_GATE_THRESHOLDS["hbond_cutoff_A"])

        if_rmsds: list[float] = []
        bsa_vals: list[float] = []
        hbond_counts: list[int] = []
        pair_hits: dict[tuple[int, str, str, str], int] = {}
        water_bridge_counts: list[int] = []
        ca2_qdend_counts: list[int] = []
        ca2_gal_o3_dists: list[float] = []
        ca2_gal_o4_dists: list[float] = []
        ca2_bridge_ok_frames = 0
        cis_pro_ok_frames = 0

        for fr in eval_frames:
            bf = fr["binder"]
            gf_all = _stack_glycan_xyz(fr["glycan_chains"])
            cur_if = np.vstack([bf.ca_coords(), gf_all]) if len(gf_all) > 0 else bf.ca_coords()
            if_rmsds.append(_kabsch_rmsd(cur_if, ref_if_xyz))
            bsa_vals.append(_glycan_bsa(fr))

            # O(N log N) cKDTree direct binder-glycan polar H-bonds (O/N pairs <= 3.5 A)
            b_pol_idx = [i for i, el in enumerate(bf.elements) if el.upper() in ("O", "N")]
            b_pol_xyz = bf.xyz[b_pol_idx] if b_pol_idx else np.zeros((0, 3), dtype=np.float64)
            g_pol_meta: list[tuple[str, str, np.ndarray]] = []
            for cid, gch in sorted(fr["glycan_chains"].items()):
                for gi, el in enumerate(gch.elements):
                    if el.upper() in ("O", "N"):
                        g_pol_meta.append((cid, gch.atom_names[gi], gch.xyz[gi]))
            g_pol_xyz = np.asarray([m[2] for m in g_pol_meta], dtype=np.float64) if g_pol_meta else np.zeros((0, 3), dtype=np.float64)

            n_hb = 0
            b_tree = cKDTree(b_pol_xyz) if len(b_pol_xyz) > 0 else None
            g_tree = cKDTree(g_pol_xyz) if len(g_pol_xyz) > 0 else None
            if b_tree is not None and g_tree is not None:
                hits = b_tree.query_ball_tree(g_tree, r=hcut)
                for bi_i, g_list in enumerate(hits):
                    n_hb += len(g_list)
                    orig_b = b_pol_idx[bi_i]
                    for gi_i in g_list:
                        key = (
                            int(bf.resids[int(bf.atom_res[orig_b])]),
                            bf.atom_names[orig_b],
                            g_pol_meta[gi_i][0],
                            g_pol_meta[gi_i][1],
                        )
                        pair_hits[key] = pair_hits.get(key, 0) + 1
            hbond_counts.append(n_hb)

            # O(N log N) cKDTree explicit water-bridged H-bonds (HOH O simultaneously <= 3.5 A of binder O/N AND glycan O/N)
            w_xyz = fr["water_o_xyz"]
            n_wb = 0
            if len(w_xyz) > 0 and b_tree is not None and g_tree is not None:
                d_wb, _ = b_tree.query(w_xyz, distance_upper_bound=hcut)
                d_wg, _ = g_tree.query(w_xyz, distance_upper_bound=hcut)
                n_wb = int(np.sum((d_wb <= hcut) & (d_wg <= hcut)))
            water_bridge_counts.append(n_wb)

            if track == "track3_ca2":
                ca_pts = fr["ca2_xyz"]
                gal_ch = fr["glycan_chains"].get(winner_gal)
                if len(ca_pts) > 0:
                    ca_pt = ca_pts[0]
                    q_cnt = 0
                    for ai in range(len(bf.xyz)):
                        r_idx = int(bf.atom_res[ai])
                        if bf.resnames[r_idx].upper() in CA2_LIGAND_RESNAMES and (
                            bf.elements[ai].upper() == "O" or bf.atom_names[ai].upper().startswith("O")
                        ):
                            d_ca = float(np.linalg.norm(bf.xyz[ai] - ca_pt))
                            if MD_GATE_THRESHOLDS["ca2_coord_min_A"] <= d_ca <= MD_GATE_THRESHOLDS["ca2_coord_max_A"]:
                                q_cnt += 1
                    ca2_qdend_counts.append(q_cnt)
                    d_o3 = d_o4 = 99.9
                    if gal_ch is not None and gal_ch.n_res > 0:
                        o3 = gal_ch._atom_coord(0, "O3")
                        o4 = gal_ch._atom_coord(0, "O4")
                        if o3 is not None:
                            d_o3 = float(np.linalg.norm(o3 - ca_pt))
                        if o4 is not None:
                            d_o4 = float(np.linalg.norm(o4 - ca_pt))
                    ca2_gal_o3_dists.append(d_o3)
                    ca2_gal_o4_dists.append(d_o4)
                    if (
                        q_cnt >= 4
                        and MD_GATE_THRESHOLDS["ca2_coord_min_A"] <= d_o3 <= MD_GATE_THRESHOLDS["ca2_coord_max_A"]
                        and MD_GATE_THRESHOLDS["ca2_coord_min_A"] <= d_o4 <= MD_GATE_THRESHOLDS["ca2_coord_max_A"]
                    ):
                        ca2_bridge_ok_frames += 1
                else:
                    ca2_qdend_counts.append(0)
                    ca2_gal_o3_dists.append(99.9)
                    ca2_gal_o4_dists.append(99.9)

                om = _measure_cis_pro_omega_deg(bf, cis_pro_rid)
                if om is not None and abs(om) < 30.0:
                    cis_pro_ok_frames += 1

        n_ev = max(1, len(eval_frames))
        min_occ = float(MD_GATE_THRESHOLDS["hbond_persist_occ_min"])
        persistent_hb = sum(1 for c in pair_hits.values() if (c / n_ev) >= min_occ)
        bsa_mean = float(np.mean(bsa_vals)) if bsa_vals else 0.0
        bsa_ret = (bsa_mean / bsa0) if bsa0 > 1e-3 else (1.0 if bsa_mean == 0.0 else 0.0)
        holo_stab = _compute_glycan_stabilization_metrics(eval_frames, f0, prefix="holo")
        out.update(
            {
                "holo_interface_rmsd_mean_A": round(float(np.mean(if_rmsds)), 3),
                "holo_interface_rmsd_max_A": round(float(np.max(if_rmsds)), 3),
                "direct_hbond_mean_count": round(float(np.mean(hbond_counts)), 2),
                "direct_hbond_persistent_count": int(persistent_hb),
                "water_bridge_hbond_mean_count": round(float(np.mean(water_bridge_counts)), 2),
                "water_bridge_occupancy_frac": round(float(np.mean([c > 0 for c in water_bridge_counts])), 3),
                "sugar_bsa_init_A2": round(bsa0, 1),
                "sugar_bsa_mean_A2": round(bsa_mean, 1),
                "sugar_bsa_retention_frac": round(bsa_ret, 3),
                **holo_stab,
            }
        )
        if track == "track3_ca2":
            out.update(
                {
                    "ca2_qdend_coord_mean": round(float(np.mean(ca2_qdend_counts)), 2),
                    "ca2_qdend_coord_min": int(min(ca2_qdend_counts)) if ca2_qdend_counts else 0,
                    "ca2_gal_o3_mean_A": round(float(np.mean(ca2_gal_o3_dists)), 3),
                    "ca2_gal_o4_mean_A": round(float(np.mean(ca2_gal_o4_dists)), 3),
                    "ca2_gal_bridge_occupancy": round(ca2_bridge_ok_frames / n_ev, 3),
                    "cis_pro_resid": cis_pro_rid,
                    "cis_pro_omega_retention": round(cis_pro_ok_frames / n_ev, 3) if cis_pro_rid is not None else 0.0,
                }
            )
        return out

    if stage == "neighbor_glycan":
        if t0 is None or t0.n_res == 0:
            raise ValueError("neighbor_glycan stage requires target chain")
        t0_ca = t0.ca_coords()
        b0_com = b0.xyz.mean(axis=0)
        clashes_per_frame: list[int] = []
        drifts: list[float] = []
        fb_clashes: list[int] = []
        for fr in eval_frames:
            tf, bf = fr["target"], fr["binder"]
            tf_ca = tf.ca_coords()
            if len(t0_ca) >= 3 and len(tf_ca) == len(t0_ca):
                rot, mc, tc = structure.kabsch_align(tf_ca, t0_ca)
                b_al = (bf.xyz - mc) @ rot + tc
                drifts.append(float(np.linalg.norm(b_al.mean(axis=0) - b0_com)))
            else:
                drifts.append(float(np.linalg.norm(bf.xyz.mean(axis=0) - b0_com)))

            neigh_xyz = _stack_glycan_xyz(fr["glycan_chains"], exclude={winner_gal} if track == "track3_ca2" else set())
            n_cl = 0
            if len(neigh_xyz) > 0 and len(bf.xyz) > 0:
                d_nb, _ = cKDTree(neigh_xyz).query(bf.xyz, distance_upper_bound=2.2)
                n_cl = int(np.sum(d_nb < 2.2))
            clashes_per_frame.append(n_cl)

            if full_bare_map is not None:
                rmin = min(int(r) for r in tf.resids)
                span = int(full_bare_map.s4_range[1] - full_bare_map.s4_range[0])
                pred_s4 = (rmin, rmin + span) if rmin < 100 else full_bare_map.s4_range
                cx_fb = structure.ComplexCoords(target=tf, binder=bf, all_chains={"A": tf, "B": bf}, glycan_chains={})
                fb_clashes.append(
                    int(
                        structure.compute_full_bare_steric_clashes(
                            cx_fb, full_bare_map, pred_s4_range=pred_s4, cutoff=3.0, target_chain="A", binder_chain="B"
                        )["full_bare_clash_atoms"]
                    )
                )

        out.update(
            {
                "neighbor_clash_atoms_mean": round(float(np.mean(clashes_per_frame)), 3),
                "neighbor_clash_max": int(max(clashes_per_frame)),
                "neighbor_ejection_drift_A": round(float(np.mean(drifts)), 3),
                "neighbor_ejection_drift_max_A": round(float(np.max(drifts)), 3),
                "full_bare_clash_mean": round(float(np.mean(fb_clashes)), 3) if fb_clashes else None,
            }
        )
        return out

    if stage == "bare":
        if t0 is None or t0.n_res == 0:
            raise ValueError("bare stage requires target chain")
        t0_ca = t0.ca_coords()
        b0_com = b0.xyz.mean(axis=0)
        d0_bt, _ = cKDTree(t0.xyz).query(b0.xyz, distance_upper_bound=4.5)
        init_contacts = int(np.sum(d0_bt <= 4.5))
        drifts = []
        contact_rets = []
        for fr in eval_frames:
            tf, bf = fr["target"], fr["binder"]
            tf_ca = tf.ca_coords()
            if len(t0_ca) >= 3 and len(tf_ca) == len(t0_ca):
                rot, mc, tc = structure.kabsch_align(tf_ca, t0_ca)
                b_al = (bf.xyz - mc) @ rot + tc
                drifts.append(float(np.linalg.norm(b_al.mean(axis=0) - b0_com)))
            else:
                drifts.append(float(np.linalg.norm(bf.xyz.mean(axis=0) - b0_com)))
            d_bt, _ = cKDTree(tf.xyz).query(bf.xyz, distance_upper_bound=4.5)
            cur_c = int(np.sum(d_bt <= 4.5))
            contact_rets.append((cur_c / init_contacts) if init_contacts > 0 else 0.0)
        drift_mean = float(np.mean(drifts))
        ret_mean = float(np.mean(contact_rets))
        out.update(
            {
                "bare_init_protein_contacts_45A": init_contacts,
                "bare_com_drift_A": round(drift_mean, 3),
                "bare_contact_retention_frac": round(ret_mean, 3),
                "bare_escaped_ok": bool(
                    drift_mean >= float(MD_GATE_THRESHOLDS["bare_escape_drift_min_A"])
                    or ret_mean <= float(MD_GATE_THRESHOLDS["bare_contact_retention_max"])
                ),
            }
        )
        return out

    raise ValueError(f"Unsupported stage {stage!r}")


def evaluate_finalist_md_gates(
    stage_metrics: dict[str, dict[str, Any]],
    *,
    track: str = "track4_polar",
) -> dict[str, Any]:
    """Evaluate all 4 explicit-solvent MD stage verdicts and return composite `md_finalist_pass` + explicit fail reasons."""
    fails: list[str] = []
    stage_pass: dict[str, bool] = {}

    apo = stage_metrics.get("apo")
    if apo is None:
        fails.append("missing_stage:apo")
        stage_pass["apo"] = False
    else:
        ok_apo = True
        if apo["apo_bb_rmsd_mean_A"] > MD_GATE_THRESHOLDS["apo_bb_rmsd_max_A"]:
            fails.append(f"apo_bb_rmsd={apo['apo_bb_rmsd_mean_A']}>{MD_GATE_THRESHOLDS['apo_bb_rmsd_max_A']}")
            ok_apo = False
        if apo["apo_pocket_heavy_rmsd_mean_A"] > MD_GATE_THRESHOLDS["apo_pocket_heavy_rmsd_max_A"]:
            fails.append(
                f"apo_pocket_rmsd={apo['apo_pocket_heavy_rmsd_mean_A']}>{MD_GATE_THRESHOLDS['apo_pocket_heavy_rmsd_max_A']}"
            )
            ok_apo = False
        stage_pass["apo"] = ok_apo

    holo = stage_metrics.get("holo")
    if holo is None:
        fails.append("missing_stage:holo")
        stage_pass["holo"] = False
    else:
        ok_holo = True
        if holo["holo_interface_rmsd_mean_A"] > MD_GATE_THRESHOLDS["holo_interface_rmsd_max_A"]:
            fails.append(f"holo_if_rmsd={holo['holo_interface_rmsd_mean_A']}>{MD_GATE_THRESHOLDS['holo_interface_rmsd_max_A']}")
            ok_holo = False
        if holo["sugar_bsa_retention_frac"] < MD_GATE_THRESHOLDS["holo_sugar_bsa_retention_min"]:
            fails.append(f"holo_bsa_ret={holo['sugar_bsa_retention_frac']}<{MD_GATE_THRESHOLDS['holo_sugar_bsa_retention_min']}")
            ok_holo = False
        hb_min = (
            MD_GATE_THRESHOLDS["track3_direct_hbond_persistent_min"]
            if track == "track3_ca2"
            else MD_GATE_THRESHOLDS["track4_direct_hbond_persistent_min"]
        )
        if holo["direct_hbond_persistent_count"] < hb_min:
            fails.append(f"holo_persistent_hb={holo['direct_hbond_persistent_count']}<{hb_min}")
            ok_holo = False
        if track == "track3_ca2":
            if holo.get("ca2_qdend_coord_mean", 0.0) < MD_GATE_THRESHOLDS["track3_ca2_qdend_coord_mean_min"]:
                fails.append(
                    f"track3_ca2_qdend={holo.get('ca2_qdend_coord_mean', 0.0)}<{MD_GATE_THRESHOLDS['track3_ca2_qdend_coord_mean_min']}"
                )
                ok_holo = False
            if holo.get("ca2_gal_bridge_occupancy", 0.0) < MD_GATE_THRESHOLDS["track3_ca2_gal_bridge_occ_min"]:
                fails.append(
                    f"track3_ca2_gal_occ={holo.get('ca2_gal_bridge_occupancy', 0.0)}<{MD_GATE_THRESHOLDS['track3_ca2_gal_bridge_occ_min']}"
                )
                ok_holo = False
            if holo.get("cis_pro_omega_retention", 0.0) < MD_GATE_THRESHOLDS["track3_cis_pro_omega_occ_min"]:
                fails.append(
                    f"track3_cis_pro_occ={holo.get('cis_pro_omega_retention', 0.0)}<{MD_GATE_THRESHOLDS['track3_cis_pro_omega_occ_min']}"
                )
                ok_holo = False
        stage_pass["holo"] = ok_holo

    nb = stage_metrics.get("neighbor_glycan")
    if nb is None:
        fails.append("missing_stage:neighbor_glycan")
        stage_pass["neighbor_glycan"] = False
    else:
        ok_nb = True
        if nb["neighbor_clash_atoms_mean"] > MD_GATE_THRESHOLDS["neighbor_clash_atoms_mean_max"]:
            fails.append(f"neighbor_clash={nb['neighbor_clash_atoms_mean']}>{MD_GATE_THRESHOLDS['neighbor_clash_atoms_mean_max']}")
            ok_nb = False
        if nb["neighbor_ejection_drift_A"] > MD_GATE_THRESHOLDS["neighbor_ejection_drift_max_A"]:
            fails.append(f"neighbor_drift={nb['neighbor_ejection_drift_A']}>{MD_GATE_THRESHOLDS['neighbor_ejection_drift_max_A']}")
            ok_nb = False
        if nb.get("full_bare_clash_mean") is not None and nb["full_bare_clash_mean"] > 0.0:
            fails.append(f"neighbor_full_bare_clash={nb['full_bare_clash_mean']}>0")
            ok_nb = False
        stage_pass["neighbor_glycan"] = ok_nb

    bare = stage_metrics.get("bare")
    if bare is None:
        fails.append("missing_stage:bare")
        stage_pass["bare"] = False
    else:
        ok_bare = bool(bare.get("bare_escaped_ok", False))
        if not ok_bare:
            fails.append(
                f"bare_nonspecific_lock:drift={bare['bare_com_drift_A']}A,ret={bare['bare_contact_retention_frac']}"
            )
        stage_pass["bare"] = ok_bare

    return {
        "track": track,
        "md_finalist_pass": len(fails) == 0,
        "stage_pass": stage_pass,
        "fail_reasons": fails,
    }


# ---------------------------------------------------------------------------
# Backends: Real OpenMM Explicit-Solvent MD & Deterministic Offline Mock
# ---------------------------------------------------------------------------
def build_openmm_solvated_modeller(
    stage_pdb: Path,
    prep_meta: dict[str, Any],
    cfg: MDConfig,
) -> tuple[Any, Any, dict[str, Any]]:
    """Build OpenMM Modeller + ForceField with intact `SG-SG` disulfides (`CYX`), `NLN`/GLYCAM bonds, and 150 mM NaCl solvent."""
    import xml.etree.ElementTree as ET

    import openmm.app as app  # type: ignore[import-not-found]
    import openmm.unit as unit  # type: ignore[import-not-found]

    ff_spec = FORCEFIELD_PROFILES[cfg.forcefield]
    xml_dir = Path(app.__file__).parent / "data"
    gly_bonds: dict[str, list[tuple[str, str]]] = {}
    if ff_spec["glycan_renaming"] == "glycam":
        gly_h_xml = xml_dir / "glycam-hydrogens.xml"
        if gly_h_xml.exists():
            app.Modeller.loadHydrogenDefinitions(str(gly_h_xml))
        gly_xml = xml_dir / "amber14/GLYCAM_06j-1.xml"
        if gly_xml.exists():
            gly_tree = ET.parse(gly_xml)
            gly_bonds = {
                r_el.attrib["name"]: [(b.attrib["atomName1"], b.attrib["atomName2"]) for b in r_el.findall("Bond")]
                for r_el in gly_tree.findall(".//Residue")
            }

    try:
        from pdbfixer import PDBFixer  # type: ignore[import-not-found]

        fixer = PDBFixer(filename=str(stage_pdb))
        fixer.missingResidues = {}
        fixer.findMissingAtoms()
        fixer.missingAtoms = {r: a for r, a in fixer.missingAtoms.items() if r.name not in gly_bonds}
        fixer.missingTerminals = {r: a for r, a in fixer.missingTerminals.items() if r.name not in gly_bonds}
        fixer.addMissingAtoms()
        modeller = app.Modeller(fixer.topology, fixer.positions)
    except ImportError:
        pdb = app.PDBFile(str(stage_pdb))
        modeller = app.Modeller(pdb.topology, pdb.positions)

    ff = app.ForceField(*ff_spec["xmls"])

    existing_bonds = {(b[0].index, b[1].index) for b in modeller.topology.bonds()}
    existing_bonds |= {(j, i) for i, j in existing_bonds}
    added_bonds = 0
    added_disulfides = 0

    def _add_bond(a1: Any, a2: Any) -> bool:
        nonlocal added_bonds
        if a1 is not None and a2 is not None and (a1.index, a2.index) not in existing_bonds:
            modeller.topology.addBond(a1, a2)
            existing_bonds.add((a1.index, a2.index))
            existing_bonds.add((a2.index, a1.index))
            added_bonds += 1
            return True
        return False

    atom_lookup: dict[tuple[str, str, str], Any] = {}
    for ch in modeller.topology.chains():
        res_list = list(ch.residues())
        for idx, res in enumerate(res_list):
            amap = {a.name.strip().upper(): a for a in res.atoms()}
            for an, a in amap.items():
                atom_lookup[(ch.id, str(res.id).strip(), an)] = a
            if res.name in gly_bonds:
                for n1, n2 in gly_bonds[res.name]:
                    _add_bond(amap.get(n1.upper()), amap.get(n2.upper()))
            if res.name == "NLN":
                if idx > 0:
                    prev_amap = {a.name.strip().upper(): a for a in res_list[idx - 1].atoms()}
                    _add_bond(prev_amap.get("C"), amap.get("N"))
                if idx + 1 < len(res_list):
                    next_amap = {a.name.strip().upper(): a for a in res_list[idx + 1].atoms()}
                    _add_bond(amap.get("C"), next_amap.get("N"))

    # Add explicit SG-SG disulfide bonds STRICTLY BEFORE addHydrogens() so all paired CYS stay CYX (0 spurious -SH)!
    paired_cys_keys: set[tuple[str, str]] = set()
    for ds in prep_meta.get("disulfide_bonds", []):
        c1 = (ds["chain"], str(ds["resid1"]))
        c2 = (ds["chain"], str(ds["resid2"]))
        a1 = atom_lookup.get((c1[0], c1[1], "SG"))
        a2 = atom_lookup.get((c2[0], c2[1], "SG"))
        if _add_bond(a1, a2):
            added_disulfides += 1
        if a1 is not None and a2 is not None:
            paired_cys_keys.add(c1)
            paired_cys_keys.add(c2)

    for bspec in prep_meta.get("glycosidic_bonds", []):
        p_a = atom_lookup.get((bspec["parent"]["chain"], str(bspec["parent"]["resid"]), bspec["parent"]["atom"]))
        c_a = atom_lookup.get((bspec["child"]["chain"], str(bspec["child"]["resid"]), bspec["child"]["atom"]))
        _add_bond(p_a, c_a)

    modeller.addHydrogens(ff, pH=7.4)

    # Assert ZERO spurious thiol HG hydrogens were added to any disulfide-paired CYS residue!
    spurious_hg = 0
    for ch in modeller.topology.chains():
        for res in ch.residues():
            if (ch.id, str(res.id).strip()) in paired_cys_keys:
                if any(a.name.strip().upper() == "HG" for a in res.atoms()):
                    spurious_hg += 1
    if spurious_hg > 0:
        raise RuntimeError(f"Disulfide bond failed: {spurious_hg} paired CYS residues received spurious -SH HG hydrogen!")

    modeller.addSolvent(
        ff,
        model=ff_spec["water_model"],
        padding=cfg.padding_nm * unit.nanometer,
        ionicStrength=(cfg.ionic_strength_mM / 1000.0) * unit.molar,
        positiveIon="Na+",
        negativeIon="Cl-",
    )
    return modeller, ff, {
        "added_bonds": added_bonds,
        "added_disulfides": added_disulfides,
        "paired_cys_count": len(paired_cys_keys),
        "spurious_disulfide_hg": spurious_hg,
        "total_solvated_atoms": int(modeller.topology.getNumAtoms()),
    }


def compute_system_physical_dof(system: Any) -> int:
    """Compute exact physical degrees of freedom matching OpenMM StateDataReporter (excludes massless OPC/4-site virtual sites!)."""
    def _mass_val(m: Any) -> float:
        if hasattr(m, "value_in_unit"):
            import openmm.unit as unit  # type: ignore[import-not-found]
            return float(m.value_in_unit(unit.dalton))
        return float(m)

    dof = 0
    for i in range(int(system.getNumParticles())):
        if _mass_val(system.getParticleMass(i)) > 0.0:
            dof += 3
    for i in range(int(system.getNumConstraints())):
        p1, p2, _dist = system.getConstraintParameters(i)
        if _mass_val(system.getParticleMass(p1)) > 0.0 or _mass_val(system.getParticleMass(p2)) > 0.0:
            dof -= 1
    for i in range(int(system.getNumForces())):
        if type(system.getForce(i)).__name__ == "CMMotionRemover":
            dof -= 3
            break
    return max(1, int(dof))


def truncate_pdb_trajectory_models(path: Path, max_models: int) -> int:
    """Keep only the first `max_models` complete `MODEL ... ENDMDL` records (stripping trailing `END` & post-checkpoint duplicates)."""
    if not path.exists():
        return 0
    if max_models <= 0:
        path.write_text("", encoding="utf-8")
        return 0
    kept_blocks: list[list[str]] = []
    cur_block: list[str] | None = None
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines(True):
        if ln.startswith("MODEL"):
            cur_block = [ln]
        elif cur_block is not None:
            cur_block.append(ln)
            if ln.startswith("ENDMDL"):
                kept_blocks.append(cur_block)
                cur_block = None
                if len(kept_blocks) >= max_models:
                    break
    out_lines: list[str] = []
    for idx, blk in enumerate(kept_blocks, start=1):
        out_lines.append(f"MODEL     {idx:4d}\n")
        out_lines.extend(blk[1:])
    path.write_text("".join(out_lines), encoding="utf-8")
    return len(kept_blocks)


def resolve_checkpoint_resume_modes(
    resumed_from_chk: bool,
    *,
    traj_pdb: Path,
    dcd_path: Path,
    state_csv: Path,
    start_step_offset: int,
    report_steps: int,
) -> dict[str, Any]:
    """Compute safe append/truncation flags for `.chk` resume (safe on fresh Colab VMs missing `.dcd`/`.csv`/`.pdb`)."""
    pdb_append = bool(resumed_from_chk and traj_pdb.exists())
    dcd_append = bool(resumed_from_chk and dcd_path.exists())
    csv_append = bool(resumed_from_chk and state_csv.exists())
    expected_pdb_models = (1 + (int(start_step_offset) // max(1, int(report_steps)))) if pdb_append else 0
    return {
        "pdb_append": pdb_append,
        "dcd_append": dcd_append,
        "csv_append": csv_append,
        "expected_pdb_models": expected_pdb_models,
    }


def run_openmm_explicit_stage(
    stage_pdb: Path,
    prep_meta: dict[str, Any],
    stage_dir: Path,
    cfg: MDConfig,
) -> dict[str, Any]:
    """Run OpenMM explicit-solvent MD: minimization -> Reference Frame 0 -> staged restrained equil -> unrestrained NPT prod."""
    import openmm  # type: ignore[import-not-found]
    import openmm.app as app  # type: ignore[import-not-found]
    import openmm.unit as unit  # type: ignore[import-not-found]

    modeller, ff, topo_meta = build_openmm_solvated_modeller(stage_pdb, prep_meta, cfg)
    hmr_mass = (cfg.hmr_hydrogen_mass_amu * unit.amu) if cfg.timestep_fs >= 2.5 else None
    system = ff.createSystem(
        modeller.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=cfg.nonbonded_cutoff_nm * unit.nanometer,
        constraints=app.HBonds,
        rigidWater=True,
        hydrogenMass=hmr_mass,
    )

    # Identify solute heavy atoms & chain groupings for positional restraints and PBC-recentered interface reporting
    solute_heavy_indices: list[int] = []
    target_meta: list[tuple[int, str, str, str, int, str]] = []
    binder_meta: list[tuple[int, str, str, str, int, str]] = []
    glycan_meta: dict[str, list[tuple[int, str, str, str, int, str]]] = {}
    ca2_meta: list[tuple[int, str, str, str, int, str]] = []
    water_o_indices: list[int] = []
    water_o_meta: list[tuple[int, str, int]] = []

    for atom in modeller.topology.atoms():
        res = atom.residue
        rn = res.name.strip().upper()
        cid = res.chain.id
        an = atom.name.strip().upper()
        el = atom.element.symbol.upper() if atom.element is not None else an[0]
        if rn in ("HOH", "WAT", "TIP3", "OPC"):
            if el == "O" or an == "O":
                water_o_indices.append(atom.index)
                water_o_meta.append((atom.index, cid, int(res.id) if str(res.id).strip().lstrip("-").isdigit() else 1))
            continue
        if rn in ("NA", "CL", "K"):
            continue
        if el == "H" or an.startswith("H"):
            continue
        solute_heavy_indices.append(atom.index)
        rid_int = int(res.id) if str(res.id).strip().lstrip("-").isdigit() else 1
        rec = (atom.index, an, rn, cid, rid_int, el)
        if rn == "CA" and el == "CA":
            ca2_meta.append(rec)
        elif cid == cfg.target_chain:
            target_meta.append(rec)
        elif cid == cfg.binder_chain:
            binder_meta.append(rec)
        elif cid in SINGLE_GLYCAN_CHAINS:
            glycan_meta.setdefault(cid, []).append(rec)

    # Staged heavy-atom positional restraint force during equilibration (released to 0.0 for production)
    restraint = openmm.CustomExternalForce("0.5*k_restraint*periodicdistance(x, y, z, x0, y0, z0)^2")
    restraint.addGlobalParameter("k_restraint", float(cfg.equil_restraint_stages_kj[0]) if cfg.equil_restraint_stages_kj else 0.0)
    restraint.addPerParticleParameter("x0")
    restraint.addPerParticleParameter("y0")
    restraint.addPerParticleParameter("z0")
    init_pos_nm = modeller.positions.value_in_unit(unit.nanometer)
    for idx in solute_heavy_indices:
        p = init_pos_nm[idx]
        restraint.addParticle(idx, [float(p[0]), float(p[1]), float(p[2])])
    system.addForce(restraint)

    vel_seed = int(cfg.velocity_seed)
    barostat = openmm.MonteCarloBarostat(
        cfg.pressure_atm * unit.atmosphere, cfg.temperature_K * unit.kelvin, 25
    )
    barostat.setRandomNumberSeed(vel_seed)
    system.addForce(barostat)

    integrator = openmm.LangevinMiddleIntegrator(
        cfg.temperature_K * unit.kelvin,
        1.0 / unit.picosecond,
        cfg.timestep_fs * unit.femtosecond,
    )
    integrator.setRandomNumberSeed(vel_seed)

    avail = [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())]
    plat_name = select_openmm_platform_name(cfg.platform, avail)
    platform = openmm.Platform.getPlatformByName(plat_name)
    props = {"Precision": "mixed"} if plat_name in ("CUDA", "OpenCL") else {}
    sim = app.Simulation(modeller.topology, system, integrator, platform, props) if props else app.Simulation(
        modeller.topology, system, integrator, platform
    )
    sim.context.setPositions(modeller.positions)

    # Lightweight PBC-recentered solute + 6.5 A interface-water PDB reporter (zero 100k-water text OOM, zero PBC jumps!)
    traj_pdb = stage_dir / f"{prep_meta['stage']}_traj.pdb"
    dcd_path = stage_dir / f"{prep_meta['stage']}_traj.dcd"
    state_csv = stage_dir / f"{prep_meta['stage']}_state.csv"
    chk_path = stage_dir / f"{prep_meta['stage']}_state.chk"
    live_metrics_path = stage_dir / f"{prep_meta['stage']}_metrics_live.json"
    resumed_from_chk = bool(cfg.resume_checkpoint and chk_path.exists())

    class _RecenteredInterfacePDBReporter:
        def __init__(
            self,
            path: Path,
            interval: int,
            *,
            append: bool = False,
            max_keep_models: int | None = None,
        ) -> None:
            self._interval = int(interval)
            self._model = 0
            if append and path.exists():
                if max_keep_models is not None:
                    self._model = truncate_pdb_trajectory_models(path, max_keep_models)
                else:
                    # Strip trailing END and keep all complete models cleanly
                    raw_models = sum(
                        1 for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.startswith("MODEL")
                    )
                    self._model = truncate_pdb_trajectory_models(path, raw_models)
                self._fh = path.open("a", encoding="utf-8")
            else:
                self._fh = path.open("w", encoding="utf-8")

        def describeNextReport(self, simulation: Any) -> tuple[int, bool, bool, bool, bool, bool]:
            steps = self._interval - (simulation.currentStep % self._interval)
            return (steps, True, False, False, False, False)

        def write_state(self, state: Any) -> None:
            pos_A = np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.angstrom), dtype=np.float64)
            bv = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom)
            box_A = np.asarray([float(bv[0][0]), float(bv[1][1]), float(bv[2][2])], dtype=np.float64)
            t_xyz = pos_A[[r[0] for r in target_meta]] if target_meta else None
            b_xyz = pos_A[[r[0] for r in binder_meta]] if binder_meta else None
            g_map = {cid: pos_A[[r[0] for r in recs]] for cid, recs in glycan_meta.items()}
            ca_xyz = pos_A[[r[0] for r in ca2_meta]] if ca2_meta else np.zeros((0, 3), dtype=np.float64)
            w_xyz = pos_A[water_o_indices] if water_o_indices else np.zeros((0, 3), dtype=np.float64)

            rec = recenter_complex_pbc(
                target_xyz=t_xyz,
                glycan_xyz_map=g_map,
                binder_xyz=b_xyz,
                ca2_xyz=ca_xyz,
                water_o_xyz=w_xyz,
                box_A=box_A,
                water_shell_A=cfg.water_shell_A,
            )
            self._model += 1
            self._fh.write(f"MODEL     {self._model:4d}\n")
            self._fh.write(
                f"CRYST1{box_A[0]:9.3f}{box_A[1]:9.3f}{box_A[2]:9.3f}  90.00  90.00  90.00 P 1           1\n"
            )
            ser = 0
            if target_meta and rec["target_xyz"] is not None:
                for (_, an, rn, cid, rid, el), pt in zip(target_meta, rec["target_xyz"]):
                    ser += 1
                    self._fh.write(_format_pdb_atom("ATOM", ser, an, rn, cid, rid, pt[0], pt[1], pt[2], el))
            if binder_meta and rec["binder_xyz"] is not None:
                for (_, an, rn, cid, rid, el), pt in zip(binder_meta, rec["binder_xyz"]):
                    ser += 1
                    self._fh.write(_format_pdb_atom("ATOM", ser, an, rn, cid, rid, pt[0], pt[1], pt[2], el))
            for cid, recs in sorted(glycan_meta.items()):
                for (_, an, rn, r_cid, rid, el), pt in zip(recs, rec["glycan_xyz_map"][cid]):
                    ser += 1
                    self._fh.write(_format_pdb_atom("HETATM", ser, an, rn, r_cid, rid, pt[0], pt[1], pt[2], el))
            for (_, an, rn, cid, rid, el), pt in zip(ca2_meta, rec["ca2_xyz"]):
                ser += 1
                self._fh.write(_format_pdb_atom("HETATM", ser, an, rn, cid, rid, pt[0], pt[1], pt[2], el))
            for w_idx, pt in zip(rec["water_keep_indices"], rec["water_o_xyz"]):
                ser += 1
                _, w_cid, w_rid = water_o_meta[int(w_idx)]
                self._fh.write(_format_pdb_atom("HETATM", ser, "O", "HOH", w_cid, w_rid % 9999, pt[0], pt[1], pt[2], "O"))
            self._fh.write("ENDMDL\n")
            self._fh.flush()

        def report(self, simulation: Any, state: Any) -> None:
            self.write_state(state)

        def close(self) -> None:
            self._fh.write("END\n")
            self._fh.close()

    prod_steps = max(1, int(round((cfg.effective_duration_ps * 1000.0) / cfg.timestep_fs)))
    report_steps = min(prod_steps, max(1, int(round((cfg.effective_save_interval_ps * 1000.0) / cfg.timestep_fs))))
    chk_steps = min(prod_steps, max(1, int(round((cfg.effective_checkpoint_ps * 1000.0) / cfg.timestep_fs))))
    t_prod_start = time.time()
    total_mass_g = sum(
        float(system.getParticleMass(i).value_in_unit(unit.dalton)) for i in range(system.getNumParticles())
    ) / 6.02214076e23
    physical_dof = compute_system_physical_dof(system)
    start_step_offset = 0

    class _LiveMetricsReporter:
        def __init__(self, out_path: Path, interval: int) -> None:
            self._out_path = out_path
            self._interval = int(interval)

        def describeNextReport(self, simulation: Any) -> tuple[int, bool, bool, bool, bool, bool]:
            steps = self._interval - (simulation.currentStep % self._interval)
            return (steps, False, False, False, True, False)

        def report(self, simulation: Any, state: Any) -> None:
            cur_step = int(simulation.currentStep)
            sim_ns = (cur_step * float(cfg.timestep_fs)) / 1e6
            elapsed_s = max(1e-3, time.time() - t_prod_start)
            done_ns = max(0.0, ((cur_step - start_step_offset) * float(cfg.timestep_fs)) / 1e6)
            ns_per_day = (done_ns / elapsed_s) * 86400.0
            vol_ml = float(state.getPeriodicBoxVolume().value_in_unit(unit.nanometer**3)) * 1e-21
            dens = (total_mass_g / vol_ml) if vol_ml > 0 else None
            ke_kj = float(state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole))
            temp_k = (2.0 * ke_kj) / (physical_dof * 0.008314462618)
            payload = {
                "stage": prep_meta["stage"],
                "velocity_seed": vel_seed,
                "alpha16_rotamer": prep_meta.get("alpha16_rotamer_seeding"),
                "platform": plat_name,
                "step": cur_step,
                "target_steps": prod_steps,
                "sim_time_ns": round(sim_ns, 4),
                "target_ns": round(cfg.effective_duration_ps / 1000.0, 4),
                "progress_frac": round(min(1.0, cur_step / max(1, prod_steps)), 4),
                "temperature_K": round(temp_k, 1),
                "physical_dof": int(physical_dof),
                "density_g_ml": round(dens, 4) if dens is not None else None,
                "ns_per_day": round(ns_per_day, 2),
                "updated_utc": _utc_now(),
            }
            tmp_p = self._out_path.with_name(f".{self._out_path.name}.tmp.{os.getpid()}")
            tmp_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_p, self._out_path)

    equil_steps_run = 0
    pdb_rep: Any = None
    early_stop_payload: dict[str, Any] | None = None
    early_stop_path = stage_dir / "early_stop.json"
    es_cfg = MDEarlyStopConfig(
        enabled=bool(cfg.early_stop),
        check_every_ns=float(cfg.early_stop_check_ns),
    )
    monitor = MDEarlyStopMonitor(
        topology=modeller.topology,
        target_chain=cfg.target_chain,
        binder_chains=(cfg.binder_chain,),
        glycan_cids=sorted(glycan_meta.keys()),
        config=es_cfg,
    )
    try:
        if resumed_from_chk:
            sim.loadCheckpoint(str(chk_path))
            sim.context.setParameter("k_restraint", 0.0)
            start_step_offset = int(sim.currentStep)
            rem_steps = max(0, prod_steps - start_step_offset)
            _r_st = sim.context.getState()
            if hasattr(_r_st, "getPeriodicBoxVectors"):
                _r_bv = _r_st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom)
                init_box_A = np.asarray([float(_r_bv[0][0]), float(_r_bv[1][1]), float(_r_bv[2][2])], dtype=np.float64)
            else:
                init_box_A = None
            monitor.initialize_reference(np.asarray(init_pos_nm, dtype=np.float64) * 10.0, init_box_A)
            resume_modes = resolve_checkpoint_resume_modes(
                True,
                traj_pdb=traj_pdb,
                dcd_path=dcd_path,
                state_csv=state_csv,
                start_step_offset=start_step_offset,
                report_steps=report_steps,
            )
            pdb_rep = _RecenteredInterfacePDBReporter(
                traj_pdb,
                report_steps,
                append=resume_modes["pdb_append"],
                max_keep_models=resume_modes["expected_pdb_models"] if resume_modes["pdb_append"] else None,
            )
            if not resume_modes["pdb_append"]:
                # Fresh Colab VM resuming from synced .chk without prior traj_pdb: record resumed state as MODEL 1
                pdb_rep.write_state(sim.context.getState(getPositions=True, enforcePeriodicBox=False))
        else:
            resume_modes = resolve_checkpoint_resume_modes(
                False,
                traj_pdb=traj_pdb,
                dcd_path=dcd_path,
                state_csv=state_csv,
                start_step_offset=0,
                report_steps=report_steps,
            )
            pdb_rep = _RecenteredInterfacePDBReporter(traj_pdb, report_steps, append=False)
            # 1) Energy minimization -> IMMEDIATELY record Minimized Pre-Equilibration Reference Frame 0!
            sim.minimizeEnergy(maxIterations=1000)
            min_state = sim.context.getState(getPositions=True, enforcePeriodicBox=False)
            pdb_rep.write_state(min_state)  # MODEL 1 = Minimized Pre-Equilibration Reference Frame 0!
            min_pos_A = np.asarray(min_state.getPositions(asNumpy=True).value_in_unit(unit.angstrom), dtype=np.float64)
            min_bv = min_state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom)
            min_box_A = np.asarray([float(min_bv[0][0]), float(min_bv[1][1]), float(min_bv[2][2])], dtype=np.float64)
            monitor.initialize_reference(min_pos_A, min_box_A)
            if es_cfg.enabled:
                f0_ev = monitor.evaluate_frame0(pos_A=min_pos_A, box_A=min_box_A, step=0)
                if f0_ev["triggered"]:
                    early_stop_payload = {
                        "early_stopped": True,
                        "status": "early_stop",
                        "stage": prep_meta["stage"],
                        "reason": f0_ev["reason"],
                        "ns_elapsed": 0.0,
                        "step": 0,
                        "metrics": f0_ev["metrics"],
                        "history": f0_ev["history"],
                        "triggered_utc": _utc_now(),
                    }
                    early_stop_path.write_text(json.dumps(early_stop_payload, indent=2) + "\n", encoding="utf-8")
                    print(
                        f"[{_utc_now()}] [{prep_meta['stage']}] MD EARLY_STOP at 0.00 ns: {f0_ev['reason']}",
                        flush=True,
                    )

            if early_stop_payload is None:
                # 2) Staged heavy-atom restrained NVT/NPT equilibration (e.g. 500 -> 100 kJ/mol/nm^2)
                sim.context.setVelocitiesToTemperature(cfg.temperature_K * unit.kelvin, vel_seed)
                total_equil_steps = max(1, int(round((cfg.effective_equil_ps * 1000.0) / cfg.timestep_fs)))
                stages_k = cfg.equil_restraint_stages_kj or (0.0,)
                per_stage_steps = max(1, total_equil_steps // len(stages_k))
                for k_val in stages_k:
                    sim.context.setParameter("k_restraint", float(k_val))
                    sim.step(per_stage_steps)
                equil_steps_run = per_stage_steps * len(stages_k)
                sim.context.setParameter("k_restraint", 0.0)
            sim.currentStep = 0
            rem_steps = 0 if early_stop_payload is not None else prod_steps

        # 3) Unrestrained NPT production with periodic CheckpointReporter & live metrics telemetry!
        t_prod_start = time.time()
        sim.reporters.append(pdb_rep)
        sim.reporters.append(app.CheckpointReporter(str(chk_path), chk_steps))
        sim.reporters.append(_LiveMetricsReporter(live_metrics_path, min(report_steps, chk_steps)))
        sim.reporters.append(
            app.StateDataReporter(
                str(state_csv), report_steps, step=True, potentialEnergy=True, temperature=True, density=True, speed=True,
                append=resume_modes["csv_append"],
            )
        )
        if cfg.write_dcd:
            sim.reporters.append(
                app.DCDReporter(str(dcd_path), report_steps, enforcePeriodicBox=False, append=resume_modes["dcd_append"])
            )
        check_steps = (
            max(1, int(round((float(es_cfg.check_every_ns) * 1e6) / float(cfg.timestep_fs))))
            if (es_cfg.enabled and float(es_cfg.check_every_ns) > 0.0)
            else 0
        )
        if rem_steps > 0:
            if check_steps > 0:
                steps_left = rem_steps
                while steps_left > 0:
                    cur_s = int(sim.currentStep)
                    next_chk_s = ((cur_s // check_steps) + 1) * check_steps
                    chunk = min(steps_left, max(1, next_chk_s - cur_s))
                    sim.step(chunk)
                    steps_left -= chunk
                    after_s = int(sim.currentStep)
                    if after_s >= next_chk_s:
                        cur_state = sim.context.getState(getPositions=True, getEnergy=True, enforcePeriodicBox=False)
                        pos_A = np.asarray(
                            cur_state.getPositions(asNumpy=True).value_in_unit(unit.angstrom), dtype=np.float64
                        )
                        bv = cur_state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom)
                        box_A = np.asarray([float(bv[0][0]), float(bv[1][1]), float(bv[2][2])], dtype=np.float64)
                        pe_kj = (
                            float(cur_state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
                            if hasattr(cur_state, "getPotentialEnergy")
                            else None
                        )
                        sim_ns_now = (after_s * float(cfg.timestep_fs)) / 1e6
                        ev = monitor.evaluate(
                            sim_ns=sim_ns_now,
                            step=after_s,
                            pos_A=pos_A,
                            box_A=box_A,
                            potential_energy_kj_mol=pe_kj,
                        )
                        if ev["triggered"]:
                            if ev.get("positions_finite", True):
                                pdb_rep.write_state(cur_state)
                            early_stop_payload = {
                                "early_stopped": True,
                                "status": "early_stop",
                                "stage": prep_meta["stage"],
                                "reason": ev["reason"],
                                "ns_elapsed": ev["ns_elapsed"],
                                "step": ev["step"],
                                "metrics": ev["metrics"],
                                "history": ev["history"],
                                "triggered_utc": _utc_now(),
                            }
                            early_stop_path.write_text(
                                json.dumps(early_stop_payload, indent=2) + "\n", encoding="utf-8"
                            )
                            print(
                                f"[{_utc_now()}] [{prep_meta['stage']}] MD EARLY_STOP at {ev['ns_elapsed']:.2f} ns: {ev['reason']}",
                                flush=True,
                            )
                            break
            else:
                sim.step(rem_steps)
        sim.saveCheckpoint(str(chk_path))
    finally:
        if pdb_rep is not None:
            pdb_rep.close()

    final_pdb = stage_dir / f"{prep_meta['stage']}_final.pdb"
    st = sim.context.getState(getPositions=True)
    if early_stop_payload is None or early_stop_payload.get("metrics", {}).get("positions_finite", True):
        with final_pdb.open("w", encoding="utf-8") as fh:
            app.PDBFile.writeFile(sim.topology, st.getPositions(), fh, keepIds=True)

    return {
        "backend": "openmm",
        "platform": plat_name,
        **topo_meta,
        "velocity_seed": vel_seed,
        "alpha16_rotamer_seeding": prep_meta.get("alpha16_rotamer_seeding"),
        "hmr_hydrogen_mass_amu": cfg.hmr_hydrogen_mass_amu,
        "timestep_fs": cfg.timestep_fs,
        "equil_restraint_stages_kj": list(cfg.equil_restraint_stages_kj),
        "reference_frame_0_minimized": True,
        "resumed_from_checkpoint": resumed_from_chk,
        "checkpoint_path": str(chk_path),
        "live_metrics_path": str(live_metrics_path),
        "checkpoint_interval_steps": chk_steps,
        "equil_steps": equil_steps_run,
        "prod_steps": prod_steps,
        "early_stopped": early_stop_payload is not None,
        "early_stop": early_stop_payload,
        "early_stop_json": str(early_stop_path) if early_stop_payload is not None else None,
        "traj_pdb": str(traj_pdb),
        "traj_dcd": str(dcd_path) if cfg.write_dcd else None,
        "final_pdb": str(final_pdb),
        "state_csv": str(state_csv),
    }


def run_mock_explicit_stage(
    stage_pdb: Path,
    prep_meta: dict[str, Any],
    stage_dir: Path,
    cfg: MDConfig,
    *,
    n_frames: int = 8,
    bare_escape_shift_A: float = 5.0,
) -> dict[str, Any]:
    """Deterministic offline trajectory generator (Frame 0 = minimized reference, Frames 1..N = production)."""
    vel_seed = int(cfg.velocity_seed)
    rng = np.random.default_rng(int(cfg.seed) ^ (vel_seed * 1009) ^ (MD_STAGES.index(prep_meta["stage"]) * 97))
    base_lines = [ln for ln in stage_pdb.read_text(encoding="utf-8").splitlines() if ln.startswith(("ATOM  ", "HETATM"))]
    traj_pdb = stage_dir / f"{prep_meta['stage']}_traj.pdb"
    chk_path = stage_dir / f"{prep_meta['stage']}_state.chk"
    live_metrics_path = stage_dir / f"{prep_meta['stage']}_metrics_live.json"
    resumed_from_chk = bool(cfg.resume_checkpoint and chk_path.exists())
    out_lines: list[str] = []
    for f_idx in range(n_frames):
        out_lines.append(f"MODEL     {f_idx + 1:4d}\n")
        for ln in base_lines:
            cid = ln[21:22].strip()
            x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
            jitter = rng.normal(0.0, 0.08, size=3) if f_idx > 0 else np.zeros(3)
            if prep_meta["stage"] == "bare" and cid == cfg.binder_chain and f_idx > 0:
                jitter[0] += float(bare_escape_shift_A) * (f_idx / max(1, n_frames - 1))
            out_lines.append(f"{ln[:30]}{x + jitter[0]:8.3f}{y + jitter[1]:8.3f}{z + jitter[2]:8.3f}{ln[54:]}\n")
        out_lines.append("ENDMDL\n")
    out_lines.append("END\n")
    traj_pdb.write_text("".join(out_lines), encoding="utf-8")
    chk_path.write_bytes(f"MOCK_CHK seed={vel_seed} stage={prep_meta['stage']}\n".encode("utf-8"))
    live_metrics_path.write_text(
        json.dumps(
            {
                "stage": prep_meta["stage"],
                "velocity_seed": vel_seed,
                "alpha16_rotamer": prep_meta.get("alpha16_rotamer_seeding"),
                "sim_time_ns": round(cfg.effective_duration_ps / 1000.0, 4),
                "target_ns": round(cfg.effective_duration_ps / 1000.0, 4),
                "progress_frac": 1.0,
                "temperature_K": cfg.temperature_K,
                "density_g_ml": 1.0,
                "ns_per_day": 100.0,
                "updated_utc": _utc_now(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "backend": "mock",
        "platform": "mock",
        "velocity_seed": vel_seed,
        "alpha16_rotamer_seeding": prep_meta.get("alpha16_rotamer_seeding"),
        "resumed_from_checkpoint": resumed_from_chk,
        "checkpoint_path": str(chk_path),
        "live_metrics_path": str(live_metrics_path),
        "reference_frame_0_minimized": True,
        "n_frames": n_frames,
        "traj_pdb": str(traj_pdb),
        "final_pdb": str(traj_pdb),
    }


# ---------------------------------------------------------------------------
# End-to-End Resumable Finalist MD Pipeline + Dry-Run
# ---------------------------------------------------------------------------
def run_explicit_md_pipeline(
    input_struct: Path,
    run_dir: Path,
    cfg: MDConfig,
    *,
    stages: Sequence[str] = FINALIST_MD_STAGES,
    full_bare_map: structure.FullBareStericMap | None = None,
    gpu_lock_path: Path = DEFAULT_GPU_LOCK_PATH,
    force: bool = False,
) -> dict[str, Any]:
    """Run resumable explicit-solvent MD filter or upfront `apo_glycan` conformer sampler."""
    t0 = time.time()
    run_dir.mkdir(parents=True, exist_ok=True)
    need_gpu_lock = (cfg.backend == "openmm") and (cfg.platform in ("auto", "CUDA", "OpenCL"))
    lock_fh = None
    if need_gpu_lock:
        gpu_lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_fh = gpu_lock_path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            lock_fh.close()
            raise RuntimeError(f"Another Wave 12 GPU job holds {gpu_lock_path}; aborting MD --run cleanly.") from exc

    try:
        stage_metrics: dict[str, dict[str, Any]] = {}
        stage_runs: dict[str, dict[str, Any]] = {}
        pocket_resids: list[int] | None = None
        holo_traj_pdb: Path | None = None

        cx_init = structure.load_structure(
            input_struct, target_chain=cfg.target_chain, binder_chain=cfg.binder_chain, glycan_chain_ids=SINGLE_GLYCAN_CHAINS
        )
        g_init_xyz = _stack_glycan_xyz(cx_init.glycan_chains)
        if cx_init.binder.n_res > 0 and len(g_init_xyz) > 0:
            p_idx = _select_pocket_heavy_indices(cx_init.binder, ref_glycan_xyz=g_init_xyz)
            pocket_resids = sorted({int(cx_init.binder.resids[int(cx_init.binder.atom_res[i])]) for i in p_idx})

        has_distinct_nb_struct = bool(cfg.neighbor_glycan_struct and Path(cfg.neighbor_glycan_struct).resolve() != input_struct.resolve())

        for st in stages:
            st_dir = run_dir / st
            st_dir.mkdir(parents=True, exist_ok=True)
            done_marker = st_dir / f".done_md_{st}"
            metrics_json = st_dir / f"{st}_metrics.json"
            if done_marker.exists() and metrics_json.exists() and not force:
                stage_metrics[st] = json.loads(metrics_json.read_text(encoding="utf-8"))
                stage_runs[st] = {"resumed": True}
                if st == "holo" and (st_dir / "holo_traj.pdb").exists():
                    holo_traj_pdb = st_dir / "holo_traj.pdb"
                continue

            # Blocker 5: Reuse `holo` trajectory directly for `neighbor_glycan` when topology equals `holo` (zero redundant 100 ns MD!)
            if st == "neighbor_glycan" and not has_distinct_nb_struct and holo_traj_pdb is not None and holo_traj_pdb.exists():
                frames = load_multimodel_pdb_frames(
                    holo_traj_pdb,
                    target_chain=cfg.target_chain,
                    binder_chain=cfg.binder_chain,
                    ca2_chain=cfg.ca2_chain,
                )
                m = analyze_stage_trajectory(
                    frames,
                    stage="neighbor_glycan",
                    track=cfg.track,
                    winner_gal=cfg.winner_gal,
                    pocket_resids=pocket_resids,
                    full_bare_map=full_bare_map,
                    equil_discard_frac=cfg.equil_discard_frac,
                )
                m["derived_from_holo_traj"] = True
                metrics_json.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
                done_marker.write_text(_utc_now() + "\n", encoding="utf-8")
                stage_metrics[st] = m
                stage_runs[st] = {"derived_from_stage": "holo", "traj_pdb": str(holo_traj_pdb)}
                continue

            st_input = Path(cfg.neighbor_glycan_struct) if (st == "neighbor_glycan" and has_distinct_nb_struct and cfg.neighbor_glycan_struct) else input_struct
            st_pdb = st_dir / f"{st}_input.pdb"
            prep_meta = prepare_stage_pdb(
                st_input,
                st_pdb,
                stage=st,
                track=cfg.track,
                forcefield=cfg.forcefield,
                target_chain=cfg.target_chain,
                binder_chain=cfg.binder_chain,
                ca2_chain=cfg.ca2_chain,
                n_glyc_resid=cfg.n_glyc_resid,
                seed_alpha16_rotamer=cfg.seed_alpha16_rotamer if st == "apo_glycan" else "native",
            )
            if cfg.backend == "openmm":
                rmeta = run_openmm_explicit_stage(st_pdb, prep_meta, st_dir, cfg)
            elif cfg.backend == "mock":
                rmeta = run_mock_explicit_stage(st_pdb, prep_meta, st_dir, cfg)
            else:
                raise ValueError(f"Unsupported backend: {cfg.backend!r}")

            if st == "holo":
                holo_traj_pdb = Path(rmeta["traj_pdb"])

            frames = load_multimodel_pdb_frames(
                Path(rmeta["traj_pdb"]),
                target_chain=cfg.target_chain,
                binder_chain=cfg.binder_chain,
                ca2_chain=cfg.ca2_chain,
            )
            if st == "apo_glycan":
                m = analyze_apo_glycan_trajectory(
                    frames,
                    out_dir=st_dir,
                    full_bare_map=full_bare_map,
                    n_clusters=cfg.n_clusters,
                    equil_discard_frac=cfg.equil_discard_frac,
                )
            else:
                m = analyze_stage_trajectory(
                    frames,
                    stage=st,
                    track=cfg.track,
                    winner_gal=cfg.winner_gal,
                    pocket_resids=pocket_resids,
                    full_bare_map=full_bare_map if st == "neighbor_glycan" else None,
                    equil_discard_frac=cfg.equil_discard_frac,
                )
            m["prep_meta"] = {k: v for k, v in prep_meta.items() if k not in ("glycosidic_bonds", "disulfide_bonds")}
            m["n_disulfide_bonds"] = prep_meta["n_disulfide_bonds"]
            metrics_json.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
            done_marker.write_text(_utc_now() + "\n", encoding="utf-8")
            stage_metrics[st] = m
            stage_runs[st] = rmeta
            if rmeta.get("early_stopped"):
                es_payload = dict(rmeta.get("early_stop") or {"early_stopped": True, "stage": st})
                (run_dir / "early_stop.json").write_text(json.dumps(es_payload, indent=2) + "\n", encoding="utf-8")
                break

        # W11-54 apo vs holo glycan stabilization summary (when both apo_glycan & holo metrics exist)
        w11_54_stab: dict[str, Any] | None = None
        apo_g_m = stage_metrics.get("apo_glycan")
        if apo_g_m is None and cfg.apo_glycan_metrics_json and Path(cfg.apo_glycan_metrics_json).exists():
            apo_g_m = json.loads(Path(cfg.apo_glycan_metrics_json).read_text(encoding="utf-8"))
        holo_m = stage_metrics.get("holo")
        if apo_g_m is not None or holo_m is not None:
            apo_rmsf = apo_g_m.get("apo_glycan_rmsf_A") if apo_g_m else None
            holo_rmsf = holo_m.get("holo_glycan_rmsf_A") if holo_m else None
            red_frac = (
                round((float(apo_rmsf) - float(holo_rmsf)) / float(apo_rmsf), 3)
                if (apo_rmsf is not None and holo_rmsf is not None and float(apo_rmsf) > 1e-6)
                else None
            )
            w11_54_stab = {
                "apo_glycan_rmsf_A": apo_rmsf,
                "holo_glycan_rmsf_A": holo_rmsf,
                "glycan_rmsf_reduction_frac": red_frac,
                "glycan_heavy_rmsd_vs_ref_A": holo_m.get("glycan_heavy_rmsd_vs_ref_A") if holo_m else None,
                "terminal_gal_L_rmsd_A": holo_m.get("terminal_gal_L_rmsd_A") if holo_m else None,
                "terminal_gal_M_rmsd_A": holo_m.get("terminal_gal_M_rmsd_A") if holo_m else None,
                "terminal_gal_N_rmsd_A": holo_m.get("terminal_gal_N_rmsd_A") if holo_m else None,
            }

        if tuple(stages) == ("apo_glycan",):
            ag = stage_metrics["apo_glycan"]
            verdict = {
                "mode": "apo_glycan_sampling",
                "apo_glycan_completed": True,
                "n_clusters": ag["n_clusters"],
                "apo_glycan_rmsf_A": ag["apo_glycan_rmsf_A"],
                "man_a16_omega_rotamers": ag["man_a16_omega_rotamers"],
            }
        else:
            verdict = evaluate_finalist_md_gates(stage_metrics, track=cfg.track)
        any_early_stop = any(bool(r.get("early_stopped")) for r in stage_runs.values())
        first_early_stop = next((r.get("early_stop") for r in stage_runs.values() if r.get("early_stopped")), None)
        summary = {
            "completed_utc": _utc_now(),
            "elapsed_s": round(time.time() - t0, 1),
            "input_struct": str(input_struct),
            "config": dataclasses.asdict(cfg),
            "effective_duration_ps": cfg.effective_duration_ps,
            "effective_equil_ps": cfg.effective_equil_ps,
            "environment": detect_md_environment(),
            "early_stopped": any_early_stop,
            "early_stop": first_early_stop,
            "stage_runs": stage_runs,
            "stage_metrics": stage_metrics,
            "w11_54_stabilization": w11_54_stab,
            "verdict": verdict,
        }
        (run_dir / "wave12_explicit_md_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (run_dir / ".done_wave12_explicit_md").write_text(summary["completed_utc"] + "\n", encoding="utf-8")
        return summary
    finally:
        if lock_fh is not None:
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            finally:
                lock_fh.close()


def run_dry_run(
    input_struct: Path | None,
    run_dir: Path,
    cfg: MDConfig,
    *,
    stages: Sequence[str] = FINALIST_MD_STAGES,
) -> dict[str, Any]:
    """Zero-GPU manifest & topology-readiness preflight (prepares unique simulated stages if input_struct is provided)."""
    env_info = detect_md_environment()
    stage_preps: dict[str, Any] = {}
    has_distinct_nb = bool(cfg.neighbor_glycan_struct)
    simulated = [s for s in stages if (s != "neighbor_glycan" or has_distinct_nb)]
    if input_struct is not None:
        if not input_struct.exists():
            raise FileNotFoundError(f"Input structure not found: {input_struct}")
        prep_root = run_dir / "dry_run_prep"
        prep_root.mkdir(parents=True, exist_ok=True)
        for st in simulated:
            st_in = Path(cfg.neighbor_glycan_struct) if (st == "neighbor_glycan" and cfg.neighbor_glycan_struct) else input_struct
            pm = prepare_stage_pdb(
                st_in,
                prep_root / f"{st}_input.pdb",
                stage=st,
                track=cfg.track,
                forcefield=cfg.forcefield,
                target_chain=cfg.target_chain,
                binder_chain=cfg.binder_chain,
                ca2_chain=cfg.ca2_chain,
                n_glyc_resid=cfg.n_glyc_resid,
                seed_alpha16_rotamer=cfg.seed_alpha16_rotamer if st == "apo_glycan" else "native",
            )
            stage_preps[st] = {k: v for k, v in pm.items() if k != "glycosidic_bonds"}

    return {
        "status": "WAVE12_EXPLICIT_MD_DRY_RUN_PASS",
        "timestamp_utc": _utc_now(),
        "track": cfg.track,
        "forcefield": cfg.forcefield,
        "forcefield_xmls": list(FORCEFIELD_PROFILES[cfg.forcefield]["xmls"]),
        "ion_model": FORCEFIELD_PROFILES[cfg.forcefield]["ion_model"],
        "stages_evaluated": list(stages),
        "stages_simulated": simulated,
        "neighbor_glycan_derived_from_holo": ("neighbor_glycan" in stages) and (not has_distinct_nb),
        "protocol": {
            "duration_ns": cfg.duration_ns,
            "smoke_ps": cfg.smoke_ps,
            "effective_duration_ps": cfg.effective_duration_ps,
            "effective_equil_ps": cfg.effective_equil_ps,
            "effective_checkpoint_ps": cfg.effective_checkpoint_ps,
            "checkpoint_every_ns": cfg.checkpoint_every_ns,
            "resume_checkpoint": cfg.resume_checkpoint,
            "velocity_seed": cfg.velocity_seed,
            "seed_alpha16_rotamer": cfg.seed_alpha16_rotamer,
            "equil_restraint_stages_kj": list(cfg.equil_restraint_stages_kj),
            "equil_discard_frac": cfg.equil_discard_frac,
            "reference_frame_0_minimized": True,
            "temperature_K": cfg.temperature_K,
            "pressure_atm": cfg.pressure_atm,
            "ionic_strength_mM": cfg.ionic_strength_mM,
            "timestep_fs": cfg.timestep_fs,
            "hmr_hydrogen_mass_amu": cfg.hmr_hydrogen_mass_amu,
            "water_shell_A": cfg.water_shell_A,
            "write_dcd": cfg.write_dcd,
            "nonbonded_method": "PME",
        },
        "a3g3f_glycam_codes": {cid: spec["glycam"] for cid, spec in A3G3F_CHAIN_TO_GLYCAM.items()},
        "gate_thresholds": MD_GATE_THRESHOLDS,
        "environment": env_info,
        "stage_preps": stage_preps,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 12 Workstream 1C (Part B): Explicit-Solvent OpenMM MD Finalist Filter.")
    ap.add_argument("--dry-run", action="store_true", help="Zero-GPU manifest & GLYCAM/disulfide topology preflight.")
    ap.add_argument("--run", action="store_true", help="Execute explicit-solvent MD stages.")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--input-struct", type=Path, default=None, help="Holo complex mmCIF/PDB (A=Sushi4-5, B=binder, C..N=A3G3F, O=CA).")
    ap.add_argument("--neighbor-glycan-struct", type=Path, default=None, help="Optional distinct multi-site glycan struct (else derived from holo).")
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--track", choices=VALID_TRACKS, default="track4_polar")
    ap.add_argument("--forcefield", choices=tuple(FORCEFIELD_PROFILES), default="amber_glycam_opc")
    ap.add_argument("--backend", choices=("openmm", "mock"), default="openmm")
    ap.add_argument("--platform", choices=("auto", "CUDA", "OpenCL", "CPU", "Reference"), default="auto")
    ap.add_argument("--stages", type=str, default=",".join(FINALIST_MD_STAGES))
    ap.add_argument("--apo-target-glycan-only", action="store_true", help="W11-54: run upfront apo Sushi4-5 + N599-A3G3F conformer sampling only (no Chain B).")
    ap.add_argument("--seed-alpha16-rotamer", choices=VALID_ALPHA16_ROTAMERS, default="native", help="Pre-seed Man(a1-6) C5-C6 omega rotamer (native|gg|gt|tg) for apo_glycan.")
    ap.add_argument("--n-clusters", type=int, default=5, help="Number of medoid conformer clusters for apo_glycan mode.")
    ap.add_argument("--apo-glycan-metrics-json", type=Path, default=None, help="Optional apo_glycan_metrics.json for W11-54 apo vs holo RMSF comparison.")
    ap.add_argument("--duration-ns", type=float, default=100.0)
    ap.add_argument("--smoke-ps", type=float, default=None, help="Optional short smoke duration in ps (e.g. 10.0).")
    ap.add_argument("--checkpoint-every-ns", type=float, default=10.0, help="Periodic OpenMM CheckpointReporter & live metrics cadence (ns).")
    ap.add_argument("--resume-checkpoint", action="store_true", help="Resume production from existing <stage>_state.chk if present.")
    ap.add_argument("--early-stop", dest="early_stop", action="store_true", default=True, help="Enable automatic MD early-fail circuit breaker (default ON).")
    ap.add_argument("--no-early-stop", dest="early_stop", action="store_false", help="Disable automatic MD early-fail circuit breaker.")
    ap.add_argument("--early-stop-check-ns", type=float, default=5.0, help="Early-stop biophysical health check cadence (ns, default 5.0).")
    ap.add_argument("--equil-ps", type=float, default=200.0)
    ap.add_argument("--equil-discard-frac", type=float, default=0.0)
    ap.add_argument("--temperature-k", type=float, default=300.0)
    ap.add_argument("--ionic-strength-mm", type=float, default=150.0)
    ap.add_argument("--timestep-fs", type=float, default=3.0)
    ap.add_argument("--hmr-mass", type=float, default=3.0)
    ap.add_argument("--winner-gal", type=str, default="L")
    ap.add_argument("--n-glyc-resid", type=int, default=None)
    ap.add_argument("--full-bare-cif", type=Path, default=None)
    ap.add_argument("--gpu-lock-path", type=Path, default=DEFAULT_GPU_LOCK_PATH)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--velocity-seed", type=int, default=101, help="Distinct OpenMM integrator/barostat/velocity RNG seed per replica.")
    args = ap.parse_args()

    stages = ("apo_glycan",) if args.apo_target_glycan_only else tuple(s.strip() for s in args.stages.split(",") if s.strip())
    for s in stages:
        if s not in MD_STAGES:
            ap.error(f"Invalid stage {s!r}; valid stages: {MD_STAGES}")

    cfg = MDConfig(
        track=args.track,
        forcefield=args.forcefield,
        duration_ns=args.duration_ns,
        smoke_ps=args.smoke_ps,
        equil_ps=args.equil_ps,
        equil_discard_frac=args.equil_discard_frac,
        temperature_K=args.temperature_k,
        ionic_strength_mM=args.ionic_strength_mm,
        timestep_fs=args.timestep_fs,
        hmr_hydrogen_mass_amu=args.hmr_mass,
        seed=args.seed,
        velocity_seed=args.velocity_seed,
        seed_alpha16_rotamer=args.seed_alpha16_rotamer,
        checkpoint_every_ns=args.checkpoint_every_ns,
        resume_checkpoint=args.resume_checkpoint,
        early_stop=bool(args.early_stop),
        early_stop_check_ns=float(args.early_stop_check_ns),
        winner_gal=args.winner_gal,
        n_glyc_resid=args.n_glyc_resid,
        neighbor_glycan_struct=str(args.neighbor_glycan_struct) if args.neighbor_glycan_struct else None,
        n_clusters=args.n_clusters,
        apo_glycan_metrics_json=str(args.apo_glycan_metrics_json) if args.apo_glycan_metrics_json else None,
        backend=args.backend,
        platform=args.platform,
    )

    if args.dry_run:
        rep = run_dry_run(args.input_struct, args.run_dir, cfg, stages=stages)
        print(json.dumps(rep, indent=2))
        return 0
    if args.run:
        if args.input_struct is None:
            ap.error("--run requires --input-struct")
        smap = (
            structure.load_full_bare_steric_map(
                args.full_bare_cif, s4_range=optc.S4_ALIGN_RANGE, exclude_ranges=((549, 726),)
            )
            if args.full_bare_cif is not None and args.full_bare_cif.exists()
            else None
        )
        rep = run_explicit_md_pipeline(
            args.input_struct,
            args.run_dir,
            cfg,
            stages=stages,
            full_bare_map=smap,
            gpu_lock_path=args.gpu_lock_path,
            force=args.force,
        )
        print(json.dumps(rep, indent=2))
        return EARLY_STOP_EXIT_CODE if rep.get("early_stopped") else 0
    ap.error("Specify --dry-run or --run")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
