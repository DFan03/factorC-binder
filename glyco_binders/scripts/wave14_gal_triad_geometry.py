#!/usr/bin/env python3
"""Wave 14 Phase 1: A3G3F 3-Gal Triad Geometry, SASA, Approach-Cone & Rigid-Body Lectin Clash Gate.

Analyzes explicit-solvent `apo_glycan` MD ensembles (`gg` and `gt` rotamer basins separately, either
from multi-model `*_traj.pdb` trajectories or pre-clustered `apo_glycan_cluster_*.pdb` + metrics JSON):
  1. Joint `P(d_LM, d_LN, d_MN)` on Gal `C4` and `O4` atoms + PAM K-medoid clustering on `(L, M, N, BMA)`
     heavy atoms (retaining medoids with Boltzmann weight >= 0.15).
  2. `C1 -> C4` vectors and pyranose B-face ring normals for `L`, `M`, `N` (pairwise angles and
     inward/outward bouquet scores).
  3. Superposition of `Sushi 4` `[549..614]` onto intact `full994` (`full_bare_model.cif`), computing
     per-Gal `min_dist_full994` and deterministic Fibonacci-sphere clash-free approach solid-angle fraction.
  4. Exact Shrake-Rupley SASA for Gal (`O3, O4, O6`, B-face `C1/C3/C5`, ring), `Sushi 4` `< 4.5 A`
     contact frequency, and free `a1,6-Man` `H:O6` SASA/exposure.
  5. Mandatory rigid-body 3-Gal superposition clash gate (`--run-clash-gate`) for `3x Gal-3 CRD`
     (`1KJL`/`3ZSJ`, `C173S`), `3x ASGPR H1 CRD` (`5JPV` / `1DV8`), `EW29Ch` (`2ZQN`/`2ZQO` 2-site & 2+1),
     and `Mitsuba-1` (`5XG5` 3-site), measuring `CRD-CRD` clashes (`< 2.5 A`), `CRD-full994` clashes
     (`< 2.5 A` outside `Sushi 4` `[549..620]`), inter-CRD N/C-terminal & tripod hub distances
     (`<= 12-18 A`), and the `Sushi 4 [549..620]` polar proximity map (`6-14 A`).
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

_THIS_FILE = Path(__file__).resolve()
SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else SCRIPTS_DIR
BUNDLED_HALL_DIR = SCRIPTS_DIR / "hallucination"
HALL_DIR = BUNDLED_HALL_DIR if (BUNDLED_HALL_DIR / "af3_hall").is_dir() else (REPO_ROOT / "scripts" / "hallucination")
for _p in (str(BUNDLED_HALL_DIR), str(HALL_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import solubility, structure  # noqa: E402
import run_wave12_explicit_md_filter as md  # noqa: E402

TERMINAL_GAL_ARMS: tuple[str, ...] = ("L", "M", "N")
GAL_PAIRS: tuple[tuple[str, str], ...] = (("L", "M"), ("L", "N"), ("M", "N"))
CLUSTER_CHAINS_LMN_BMA: tuple[str, ...] = ("F", "L", "M", "N")
RING_ALIGN_ATOMS: tuple[str, ...] = ("C1", "C2", "C3", "C4", "C5", "O5", "O4", "O3")
PYRANOSE_RING_ALL: tuple[str, ...] = ("C1", "C2", "C3", "C4", "C5", "O5")
PYRANOSE_BFACE_CARBONS: tuple[str, ...] = ("C1", "C3", "C5")
CORE_STEM_CHAINS_CH: tuple[str, ...] = ("C", "D", "E", "F", "G", "H")
LINK_GLCNAC_CHAINS_IJK: tuple[str, ...] = ("I", "J", "K")
INNER_GLYCAN_STEM_CHAINS: tuple[str, ...] = CORE_STEM_CHAINS_CH + LINK_GLCNAC_CHAINS_IJK
MAX_RING_FIT_RMSD_A: float = 1.5

SUSHI4_ALIGN_MATURE_RANGE: tuple[int, int] = (549, 614)
SUSHI4_PATCH_MATURE_RANGE: tuple[int, int] = (549, 620)
SUSHI4_5_CROP_MATURE_RANGE: tuple[int, int] = (549, 726)
MATURE_TO_UNIPROT_OFFSET: int = 25
POLAR_SUSHI4_RESNAMES: frozenset[str] = frozenset(
    {"LYS", "ARG", "ASP", "GLU", "ASN", "GLN", "SER", "THR", "HIS"}
)
GAL3_FREEZE_S_FACE_RESIDS: tuple[int, ...] = (144, 158, 160, 162, 165, 174, 181, 184, 186)

DEFAULT_FULL_BARE_CANDIDATES: tuple[Path, ...] = (
    REPO_ROOT / "colab" / "inputs" / "full_bare_model.cif",
    REPO_ROOT / "glyco_binders" / "results" / "wave12_milestone2_staging" / "full_bare_model.cif",
    Path("<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_model.cif"),
)
DEFAULT_LECTIN_DIR: Path = REPO_ROOT / "glyco_binders" / "inputs" / "wave14_lectins"


@dataclasses.dataclass(frozen=True)
class LectinSugarSite:
    """Single sugar binding site within a crystal lectin template."""

    site_id: str
    sugar_chain: str
    sugar_resname: str
    sugar_resid: int
    ring_xyz: np.ndarray  # [8, 3] ordered as RING_ALIGN_ATOMS


@dataclasses.dataclass(frozen=True)
class LectinTemplate:
    """Rigid-body crystal lectin domain + bound sugar ring site(s)."""

    name: str
    pdb_id: str
    protein_xyz: np.ndarray  # [N_prot, 3] heavy atoms (protein only, optional CA ions)
    protein_resids: np.ndarray  # [N_prot] int residue ID per atom
    protein_resnames: tuple[str, ...]  # [N_prot] 3-letter resname per atom
    protein_atom_names: tuple[str, ...]  # [N_prot] atom name per atom
    protein_elements: tuple[str, ...]  # [N_prot] element per atom
    n_term_ca: np.ndarray  # [3] N-terminal CA
    c_term_ca: np.ndarray  # [3] C-terminal CA
    n_term_resid: int
    c_term_resid: int
    n_res: int
    n_cys: int
    n_pro: int
    sites: tuple[LectinSugarSite, ...]
    c173s_applied: bool = False
    ca_ions_xyz: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros((0, 3), dtype=np.float64))


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_unit(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-9:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return vec / norm


def _angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    uu = _safe_unit(u)
    vv = _safe_unit(v)
    c = max(-1.0, min(1.0, float(np.dot(uu, vv))))
    return float(math.degrees(math.acos(c)))


def _triangle_area(d1: float, d2: float, d3: float) -> float:
    s = 0.5 * (d1 + d2 + d3)
    val = max(0.0, s * (s - d1) * (s - d2) * (s - d3))
    return float(math.sqrt(val))


def fibonacci_sphere(n_points: int = 256) -> np.ndarray:
    """Deterministic unit-sphere directions via golden-angle Fibonacci lattice."""
    n = max(8, int(n_points))
    idx = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / float(n))
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    return np.stack([x, y, z], axis=1)


def resolve_full_bare_cif(explicit_path: Path | None = None) -> Path:
    """Resolve `full_bare_model.cif` across explicit CLI path or repo/server defaults."""
    if explicit_path is not None:
        if not explicit_path.exists():
            raise FileNotFoundError(f"full_bare_model.cif not found: {explicit_path}")
        return explicit_path
    for cand in DEFAULT_FULL_BARE_CANDIDATES:
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"Could not find full_bare_model.cif in {[str(c) for c in DEFAULT_FULL_BARE_CANDIDATES]}"
    )


def _mature_range_to_target_offset(target: structure.ChainAtoms) -> int:
    """Map Sushi 4-5 crop numbering (1..178) or mature numbering (549..726) to mature offset."""
    if target.n_res == 0:
        return 0
    rmin = min(int(r) for r in target.resids)
    return 548 if rmin < 100 else 0


def _select_ca_by_mature_range(
    chain: structure.ChainAtoms,
    mature_range: tuple[int, int],
    *,
    offset_to_mature: int = 0,
) -> tuple[np.ndarray, list[int]]:
    lo, hi = int(mature_range[0]), int(mature_range[1])
    pts: list[np.ndarray] = []
    rids_mature: list[int] = []
    for r_idx, rid in enumerate(chain.resids):
        m_rid = int(rid) + int(offset_to_mature)
        if lo <= m_rid <= hi:
            ca = chain._atom_coord(r_idx, "CA")
            if ca is not None:
                pts.append(ca)
                rids_mature.append(m_rid)
    if not pts:
        return np.zeros((0, 3), dtype=np.float64), []
    return np.asarray(pts, dtype=np.float64), rids_mature


def _extract_chain_protein_only(
    chain: structure.ChainAtoms,
    *,
    resid_range: tuple[int, int] | None = None,
    apply_c173s: bool = False,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], tuple[str, ...], tuple[str, ...], np.ndarray, np.ndarray, int, int, int, int, int]:
    """Filter a ChainAtoms down to `STANDARD_AA3` heavy atoms, optional C173S mutation & termini."""
    xyz_list: list[np.ndarray] = []
    rid_list: list[int] = []
    rname_list: list[str] = []
    aname_list: list[str] = []
    el_list: list[str] = []
    ca_pts: list[tuple[int, np.ndarray]] = []
    cys_set: set[int] = set()
    pro_set: set[int] = set()
    res_seen: set[int] = set()

    for r_idx, (rid, rn) in enumerate(zip(chain.resids, chain.resnames)):
        rn_u = rn.strip().upper()
        rid_i = int(rid)
        if rn_u not in structure.STANDARD_AA3:
            continue
        if resid_range is not None and not (resid_range[0] <= rid_i <= resid_range[1]):
            continue
        res_seen.add(rid_i)
        is_c173s = bool(apply_c173s and rid_i == 173 and rn_u == "CYS")
        out_rn = "SER" if is_c173s else rn_u
        if out_rn == "CYS":
            cys_set.add(rid_i)
        if out_rn == "PRO":
            pro_set.add(rid_i)

        cb_xyz = chain._atom_coord(r_idx, "CB") if is_c173s else None
        for ai in chain._res_atom_indices[r_idx]:
            an = chain.atom_names[ai].strip().upper()
            el = chain.elements[ai].strip().upper()
            pt = chain.xyz[ai].copy()
            if is_c173s and an == "SG":
                an = "OG"
                el = "O"
                if cb_xyz is not None:
                    pt = cb_xyz + 1.43 * _safe_unit(pt - cb_xyz)
            if an == "CA":
                ca_pts.append((rid_i, pt))
            xyz_list.append(pt)
            rid_list.append(rid_i)
            rname_list.append(out_rn)
            aname_list.append(an)
            el_list.append(el)

    if not xyz_list or not ca_pts:
        raise ValueError(f"No standard protein atoms extracted from chain {chain.chain_id!r}")
    return (
        np.asarray(xyz_list, dtype=np.float64),
        np.asarray(rid_list, dtype=np.int64),
        tuple(rname_list),
        tuple(aname_list),
        tuple(el_list),
        ca_pts[0][1],
        ca_pts[-1][1],
        int(ca_pts[0][0]),
        int(ca_pts[-1][0]),
        len(res_seen),
        len(cys_set),
        len(pro_set),
    )


def _extract_sugar_ring_xyz(chain: structure.ChainAtoms, target_resid: int, target_resname: str | None = None) -> np.ndarray:
    """Extract 8 ring atoms `C1, C2, C3, C4, C5, O5, O4, O3` for a sugar residue."""
    r_idx: int | None = None
    for i, (rid, rn) in enumerate(zip(chain.resids, chain.resnames)):
        if int(rid) == int(target_resid) and (target_resname is None or rn.strip().upper() == target_resname.upper()):
            r_idx = i
            break
    if r_idx is None:
        raise KeyError(f"Sugar resid {target_resid} ({target_resname}) not found in chain {chain.chain_id!r}")
    pts: list[np.ndarray] = []
    for an in RING_ALIGN_ATOMS:
        pt = chain._atom_coord(r_idx, an)
        if pt is None:
            raise KeyError(f"Atom {an!r} missing in sugar {chain.chain_id}:{target_resid}")
        pts.append(pt)
    return np.asarray(pts, dtype=np.float64)


def load_lectin_template(
    name: str,
    pdb_path: Path,
    *,
    protein_chain: str = "A",
    resid_range: tuple[int, int] | None = None,
    site_specs: Sequence[tuple[str, str, int]],
    apply_c173s: bool = False,
    include_ca_ions: bool = False,
) -> LectinTemplate:
    """Load a crystal lectin template from PDB/CIF with verified protein heavy atoms and sugar sites."""
    cx = structure.load_structure(pdb_path, target_chain=protein_chain, binder_chain=protein_chain)
    p_ch = cx.all_chains.get(protein_chain)
    if p_ch is None or p_ch.n_res == 0:
        raise ValueError(f"Protein chain {protein_chain!r} missing in {pdb_path}")

    (
        prot_xyz,
        prot_rids,
        prot_rnames,
        prot_anames,
        prot_els,
        n_ca,
        c_ca,
        n_rid,
        c_rid,
        n_res,
        n_cys,
        n_pro,
    ) = _extract_chain_protein_only(p_ch, resid_range=resid_range, apply_c173s=apply_c173s)

    ca_ions: list[np.ndarray] = []
    if include_ca_ions:
        for r_idx, rn in enumerate(p_ch.resnames):
            if rn.strip().upper() == "CA":
                for ai in p_ch._res_atom_indices[r_idx]:
                    ca_ions.append(p_ch.xyz[ai].copy())
    ca_arr = np.asarray(ca_ions, dtype=np.float64) if ca_ions else np.zeros((0, 3), dtype=np.float64)

    sites: list[LectinSugarSite] = []
    for idx, (s_cid, s_rn, s_rid) in enumerate(site_specs, start=1):
        s_ch = cx.all_chains.get(s_cid)
        if s_ch is None:
            raise KeyError(f"Sugar chain {s_cid!r} missing in {pdb_path}")
        ring_xyz = _extract_sugar_ring_xyz(s_ch, int(s_rid), s_rn)
        sites.append(
            LectinSugarSite(
                site_id=f"site_{idx}_{s_cid}_{s_rn}_{s_rid}",
                sugar_chain=s_cid,
                sugar_resname=s_rn,
                sugar_resid=int(s_rid),
                ring_xyz=ring_xyz,
            )
        )

    return LectinTemplate(
        name=name,
        pdb_id=pdb_path.stem.upper(),
        protein_xyz=prot_xyz,
        protein_resids=prot_rids,
        protein_resnames=prot_rnames,
        protein_atom_names=prot_anames,
        protein_elements=prot_els,
        n_term_ca=n_ca,
        c_term_ca=c_ca,
        n_term_resid=n_rid,
        c_term_resid=c_rid,
        n_res=n_res,
        n_cys=n_cys,
        n_pro=n_pro,
        sites=tuple(sites),
        c173s_applied=apply_c173s,
        ca_ions_xyz=ca_arr,
    )


def load_default_lectin_templates(lectin_dir: Path = DEFAULT_LECTIN_DIR) -> dict[str, LectinTemplate]:
    """Load the verified Wave 14 crystal lectin template panel from `lectin_dir`."""
    templates: dict[str, LectinTemplate] = {}
    specs: list[tuple[str, str, dict[str, Any]]] = [
        (
            "gal3_1kjl_c173s",
            "1KJL.pdb",
            {
                "protein_chain": "A",
                "resid_range": (113, 250),
                "site_specs": (("B", "GAL", 2),),
                "apply_c173s": True,
            },
        ),
        (
            "gal3_3zsj_c173s",
            "3ZSJ.pdb",
            {
                "protein_chain": "A",
                "resid_range": (113, 250),
                "site_specs": (("B", "GAL", 2),),
                "apply_c173s": True,
            },
        ),
        (
            "asgpr_5jpv",
            "5JPV.pdb",
            {
                "protein_chain": "A",
                "resid_range": (153, 280),  # Clean 3-disulfide CRD, excludes disordered C152
                "site_specs": (("C", "GAL", 2),),
                "apply_c173s": False,
                "include_ca_ions": True,
            },
        ),
        (
            "ew29ch_2zqn",
            "2ZQN.pdb",
            {
                "protein_chain": "A",
                "resid_range": (130, 260),
                "site_specs": (("C", "GAL", 2), ("D", "GAL", 2)),
                "apply_c173s": False,
            },
        ),
        (
            "ew29ch_2zqo",
            "2ZQO.pdb",
            {
                "protein_chain": "A",
                "resid_range": (131, 260),
                "site_specs": (("A", "NGA", 270), ("A", "NGA", 271)),
                "apply_c173s": False,
            },
        ),
        (
            "mitsuba1_5xg5",
            "5XG5.pdb",
            {
                "protein_chain": "A",
                "resid_range": (1, 143),
                "site_specs": (("A", "A2G", 201), ("A", "A2G", 202), ("A", "A2G", 203)),
                "apply_c173s": False,
            },
        ),
    ]
    for name, fname, kwargs in specs:
        p = lectin_dir / fname
        if p.exists():
            templates[name] = load_lectin_template(name, p, **kwargs)

    # Also build `asgpr_1dv8` by CA-aligning apo 1DV8 CRD (153..280) onto holo 5JPV Chain A (153..280)
    p_1dv8 = lectin_dir / "1DV8.pdb"
    if p_1dv8.exists() and "asgpr_5jpv" in templates:
        t_5jpv = templates["asgpr_5jpv"]
        cx_1dv8 = structure.load_structure(p_1dv8, target_chain="A", binder_chain="A")
        ch_1dv8 = cx_1dv8.all_chains.get("A")
        cx_5jpv = structure.load_structure(lectin_dir / "5JPV.pdb", target_chain="A", binder_chain="A")
        ch_5jpv = cx_5jpv.all_chains.get("A")
        if ch_1dv8 is not None and ch_5jpv is not None:
            (
                p_xyz,
                p_rids,
                p_rnames,
                p_anames,
                p_els,
                n_ca,
                c_ca,
                n_rid,
                c_rid,
                n_res,
                n_cys,
                n_pro,
            ) = _extract_chain_protein_only(ch_1dv8, resid_range=(153, 280), apply_c173s=False)
            ca_1dv8 = np.array(
                [p_xyz[i] for i, an in enumerate(p_anames) if an == "CA"], dtype=np.float64
            )
            ca_5jpv = np.array(
                [t_5jpv.protein_xyz[i] for i, an in enumerate(t_5jpv.protein_atom_names) if an == "CA"],
                dtype=np.float64,
            )
            if len(ca_1dv8) >= 3 and len(ca_1dv8) == len(ca_5jpv):
                ca_ions_1dv8 = [
                    ch_1dv8.xyz[ai].copy()
                    for r_idx, rn in enumerate(ch_1dv8.resnames)
                    if rn.strip().upper() == "CA"
                    for ai in ch_1dv8._res_atom_indices[r_idx]
                ]
                ca_arr_1dv8 = (
                    np.asarray(ca_ions_1dv8, dtype=np.float64)
                    if ca_ions_1dv8
                    else np.zeros((0, 3), dtype=np.float64)
                )
                _, [p_al, n_al, c_al, ca_al] = _kabsch_transform_points(
                    ca_1dv8,
                    ca_5jpv,
                    p_xyz,
                    n_ca.reshape((1, 3)),
                    c_ca.reshape((1, 3)),
                    ca_arr_1dv8,
                )
                templates["asgpr_1dv8"] = LectinTemplate(
                    name="asgpr_1dv8",
                    pdb_id="1DV8",
                    protein_xyz=p_al,
                    protein_resids=p_rids,
                    protein_resnames=p_rnames,
                    protein_atom_names=p_anames,
                    protein_elements=p_els,
                    n_term_ca=n_al[0],
                    c_term_ca=c_al[0],
                    n_term_resid=n_rid,
                    c_term_resid=c_rid,
                    n_res=n_res,
                    n_cys=n_cys,
                    n_pro=n_pro,
                    sites=t_5jpv.sites,
                    c173s_applied=False,
                    ca_ions_xyz=ca_al,
                )
    return templates


# ---------------------------------------------------------------------------
# Frame Loading (Multi-Model Trajectories OR Pre-Clustered Medoid Ensembles)
# ---------------------------------------------------------------------------
def load_md_ensemble(
    source_path: Path,
    *,
    target_chain: str = "A",
    include_ref_frame: bool = False,
) -> dict[str, Any]:
    """Load MD frames and optional cluster weights from a `*_traj.pdb` or `apo_glycan/` directory."""
    if source_path.is_dir():
        traj_p = source_path / "apo_glycan_traj.pdb"
        metrics_p = source_path / "apo_glycan_metrics.json"
        if traj_p.exists() and traj_p.stat().st_size > 0:
            raw = md.load_multimodel_pdb_frames(traj_p, target_chain=target_chain)
            eval_frames = raw if (include_ref_frame or len(raw) <= 1) else raw[1:]
            weights = [1.0 / len(eval_frames)] * len(eval_frames) if eval_frames else []
            return {
                "source_mode": "traj_pdb",
                "source_path": str(traj_p),
                "frames": eval_frames,
                "weights": weights,
                "preclustered_medoids": None,
            }
        if metrics_p.exists():
            m = json.loads(metrics_p.read_text(encoding="utf-8"))
            clusters = m.get("clusters", [])
            frames: list[dict[str, Any]] = []
            weights = []
            medoids_meta: list[dict[str, Any]] = []
            for c in clusters:
                orig_p = Path(str(c.get("pdb_path", "")))
                local_p = source_path / orig_p.name
                c_path = local_p if local_p.exists() else orig_p
                if not c_path.exists():
                    continue
                fr_list = md.load_multimodel_pdb_frames(c_path, target_chain=target_chain)
                if not fr_list:
                    continue
                fr = dict(fr_list[0])
                fr["frame_idx"] = int(c.get("frame_idx", len(frames)))
                w = float(c.get("population_weight", 0.0))
                frames.append(fr)
                weights.append(w)
                medoids_meta.append(
                    {
                        "cluster_id": int(c.get("cluster_id", len(medoids_meta) + 1)),
                        "frame_idx": fr["frame_idx"],
                        "n_frames": int(c.get("n_frames", 1)),
                        "population_weight": w,
                        "pdb_path": str(c_path),
                    }
                )
            tot_w = sum(weights)
            if tot_w > 0:
                weights = [w / tot_w for w in weights]
            return {
                "source_mode": "preclustered_medoids",
                "source_path": str(source_path),
                "frames": frames,
                "weights": weights,
                "preclustered_medoids": medoids_meta,
            }
        raise FileNotFoundError(f"Neither apo_glycan_traj.pdb nor apo_glycan_metrics.json found in {source_path}")

    raw = md.load_multimodel_pdb_frames(source_path, target_chain=target_chain)
    eval_frames = raw if (include_ref_frame or len(raw) <= 1) else raw[1:]
    weights = [1.0 / len(eval_frames)] * len(eval_frames) if eval_frames else []
    return {
        "source_mode": "traj_pdb",
        "source_path": str(source_path),
        "frames": eval_frames,
        "weights": weights,
        "preclustered_medoids": None,
    }


# ---------------------------------------------------------------------------
# 1. Geometry, Vectors, B-Face Ring Normals, Joint P(d_LM, d_LN, d_MN), SASA
# ---------------------------------------------------------------------------
def compute_gal_vectors_and_normals(gal_chain: structure.ChainAtoms) -> dict[str, Any]:
    """Compute C1->C4 unit vector, verified B-face ring normal, C4/O4 coords, and centroid for a Gal ring."""
    if gal_chain.n_res == 0:
        raise ValueError(f"Empty Gal chain {gal_chain.chain_id!r}")
    c1 = gal_chain._atom_coord(0, "C1")
    c3 = gal_chain._atom_coord(0, "C3")
    c4 = gal_chain._atom_coord(0, "C4")
    c5 = gal_chain._atom_coord(0, "C5")
    o4 = gal_chain._atom_coord(0, "O4")
    if any(x is None for x in (c1, c3, c4, c5, o4)):
        raise ValueError(f"Missing core pyranose atoms in Gal chain {gal_chain.chain_id!r}")
    assert c1 is not None and c3 is not None and c4 is not None and c5 is not None and o4 is not None

    v_14 = _safe_unit(c4 - c1)
    n_b = _safe_unit(np.cross(c3 - c1, c5 - c1))
    # Enforce 4C1 D-galactose chirality: axial O4 points toward alpha-face (-n_B), away from B-face (+n_B).
    if float(np.dot(o4 - c4, n_b)) > 0.0:
        n_b = -n_b

    ring_pts = [p for an in PYRANOSE_RING_ALL if (p := gal_chain._atom_coord(0, an)) is not None]
    ring_center = np.mean(ring_pts, axis=0) if ring_pts else gal_chain.xyz.mean(axis=0)
    return {
        "c1": c1,
        "c4": c4,
        "o4": o4,
        "centroid": gal_chain.xyz.mean(axis=0),
        "ring_center": ring_center,
        "v_14": v_14,
        "n_b": n_b,
    }


def _weighted_quantiles(vals: Sequence[float], weights: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if len(arr) == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "p10": 0.0, "median": 0.0, "p90": 0.0, "max": 0.0}
    w = w / max(1e-12, float(np.sum(w)))
    mean = float(np.sum(w * arr))
    var = float(np.sum(w * (arr - mean) ** 2))
    order = np.argsort(arr)
    s_arr = arr[order]
    s_w = np.cumsum(w[order])
    def _q(q: float) -> float:
        idx = int(np.searchsorted(s_w, q, side="left"))
        return float(s_arr[min(max(idx, 0), len(s_arr) - 1)])
    return {
        "mean": round(mean, 3),
        "std": round(math.sqrt(max(0.0, var)), 3),
        "min": round(float(np.min(arr)), 3),
        "p10": round(_q(0.10), 3),
        "median": round(_q(0.50), 3),
        "p90": round(_q(0.90), 3),
        "max": round(float(np.max(arr)), 3),
    }


def compute_joint_distance_distribution(
    triples: Sequence[tuple[float, float, float]],
    weights: Sequence[float],
    *,
    bin_width_A: float = 5.0,
) -> dict[str, Any]:
    """Compute marginal quantiles and joint 3D histogram `P(d_LM, d_LN, d_MN)` (Boltzmann-weighted)."""
    if not triples:
        return {"marginals": {}, "joint_bins": [], "triangle_area_A2": {}, "edge_span_A": {}}
    arr = np.asarray(triples, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w = w / max(1e-12, float(np.sum(w)))

    marginals = {
        "d_LM": _weighted_quantiles(arr[:, 0], w),
        "d_LN": _weighted_quantiles(arr[:, 1], w),
        "d_MN": _weighted_quantiles(arr[:, 2], w),
    }
    areas = [_triangle_area(float(r[0]), float(r[1]), float(r[2])) for r in arr]
    spans = [float(max(r) - min(r)) for r in arr]

    bw = max(1.0, float(bin_width_A))
    bins: dict[tuple[int, int, int], float] = {}
    for (d1, d2, d3), wi in zip(arr, w):
        key = (int(math.floor(d1 / bw)), int(math.floor(d2 / bw)), int(math.floor(d3 / bw)))
        bins[key] = bins.get(key, 0.0) + float(wi)

    sorted_bins = sorted(bins.items(), key=lambda kv: (-kv[1], kv[0]))
    joint_bins = [
        {
            "d_LM_bin_A": [round(k[0] * bw, 1), round((k[0] + 1) * bw, 1)],
            "d_LN_bin_A": [round(k[1] * bw, 1), round((k[1] + 1) * bw, 1)],
            "d_MN_bin_A": [round(k[2] * bw, 1), round((k[2] + 1) * bw, 1)],
            "probability": round(prob, 4),
        }
        for k, prob in sorted_bins
    ]
    return {
        "bin_width_A": bw,
        "marginals": marginals,
        "triangle_area_A2": _weighted_quantiles(areas, w),
        "edge_span_A": _weighted_quantiles(spans, w),
        "joint_bins": joint_bins,
    }


def _align_frame_to_full994(
    frame: dict[str, Any],
    full_bare_target: structure.ChainAtoms,
) -> dict[str, Any]:
    """Superpose frame `Sushi 4` [549..614] CA onto `full_bare_model.cif` and return transformed coords."""
    t_ch: structure.ChainAtoms = frame["target"]
    offset = _mature_range_to_target_offset(t_ch)
    s4_md_ca, _ = _select_ca_by_mature_range(t_ch, SUSHI4_ALIGN_MATURE_RANGE, offset_to_mature=offset)
    s4_fb_ca, _ = _select_ca_by_mature_range(full_bare_target, SUSHI4_ALIGN_MATURE_RANGE, offset_to_mature=0)
    if len(s4_md_ca) < 3 or len(s4_md_ca) != len(s4_fb_ca):
        raise ValueError(
            f"Sushi 4 alignment CA count mismatch: MD={len(s4_md_ca)} vs full994={len(s4_fb_ca)}"
        )
    rot, mc, tc = structure.kabsch_align(s4_md_ca, s4_fb_ca)
    s4_al = (s4_md_ca - mc) @ rot + tc
    s4_rmsd = float(np.sqrt(np.mean(np.sum((s4_al - s4_fb_ca) ** 2, axis=1))))

    t_al = dataclasses.replace(t_ch, xyz=(t_ch.xyz - mc) @ rot + tc)
    g_al = {
        cid: dataclasses.replace(ch, xyz=(ch.xyz - mc) @ rot + tc)
        for cid, ch in frame["glycan_chains"].items()
    }
    return {
        "sushi4_align_rmsd_A": round(s4_rmsd, 3),
        "offset_to_mature": offset,
        "target": t_al,
        "glycan_chains": g_al,
    }


def _split_full_bare_domains(full_bare_target: structure.ChainAtoms) -> dict[str, Any]:
    """Partition `full_bare_model.cif` outside Sushi 4-5 (`1..548` + `727..994`) for fast queries."""
    ext_xyz: list[np.ndarray] = []
    ext_rids: list[int] = []
    ext_rnames: list[str] = []
    ext_els: list[str] = []
    for r_idx, (rid, rn) in enumerate(zip(full_bare_target.resids, full_bare_target.resnames)):
        rid_i = int(rid)
        if SUSHI4_5_CROP_MATURE_RANGE[0] <= rid_i <= SUSHI4_5_CROP_MATURE_RANGE[1]:
            continue
        for ai in full_bare_target._res_atom_indices[r_idx]:
            ext_xyz.append(full_bare_target.xyz[ai])
            ext_rids.append(rid_i)
            ext_rnames.append(rn)
            ext_els.append(full_bare_target.elements[ai])
    xyz_arr = np.asarray(ext_xyz, dtype=np.float64) if ext_xyz else np.zeros((0, 3), dtype=np.float64)
    return {
        "ext_xyz": xyz_arr,
        "ext_rids": ext_rids,
        "ext_rnames": ext_rnames,
        "ext_els": ext_els,
        "ext_tree": cKDTree(xyz_arr) if len(xyz_arr) > 0 else None,
    }


def _compute_approach_solid_angle(
    gal_centroid: np.ndarray,
    obstacle_tree: cKDTree | None,
    rays: np.ndarray,
    *,
    ray_dists_A: Sequence[float] = (6.0, 8.0, 10.0, 12.0, 15.0, 18.0, 22.0),
    clear_radius_A: float = 5.0,
) -> float:
    """Compute fraction of unit-sphere approach rays around `gal_centroid` clear of obstacles."""
    if obstacle_tree is None or len(rays) == 0:
        return 1.0
    t_arr = np.asarray(ray_dists_A, dtype=np.float64)
    # Shape: [N_rays, N_steps, 3] -> [N_rays * N_steps, 3]
    pts = gal_centroid[None, None, :] + rays[:, None, :] * t_arr[None, :, None]
    flat_pts = pts.reshape((-1, 3))
    d_min, _ = obstacle_tree.query(flat_pts, distance_upper_bound=float(clear_radius_A))
    clear_mask = (d_min >= float(clear_radius_A)).reshape((len(rays), len(t_arr)))
    return float(np.mean(np.all(clear_mask, axis=1)))


def compute_frame_geometry_and_sasa(
    frame: dict[str, Any],
    full_bare_target: structure.ChainAtoms,
    full_bare_split: dict[str, Any],
    rays: np.ndarray,
    *,
    approach_clear_radius_A: float = 5.0,
) -> dict[str, Any]:
    """Compute all geometric, full994 clearance, approach-cone, contact, and SASA metrics for one frame."""
    al = _align_frame_to_full994(frame, full_bare_target)
    t_al: structure.ChainAtoms = al["target"]
    g_al: dict[str, structure.ChainAtoms] = al["glycan_chains"]
    offset: int = int(al["offset_to_mature"])

    # Man(a1-6) omega torsion
    omega_deg: float | None = None
    f_ch = g_al.get("F")
    if f_ch is not None and f_ch.n_res > 0:
        pts_om = [f_ch._atom_coord(0, an) for an in ("O5", "C5", "C6", "O6")]
        if all(p is not None for p in pts_om):
            omega_deg = md._compute_dihedral_deg(*pts_om)  # type: ignore[arg-type]
    rotamer = md.classify_man_a16_omega_rotamer(omega_deg) if omega_deg is not None else "unknown"

    gal_geom = {arm: compute_gal_vectors_and_normals(g_al[arm]) for arm in TERMINAL_GAL_ARMS}
    d_c4 = tuple(float(np.linalg.norm(gal_geom[a]["c4"] - gal_geom[b]["c4"])) for a, b in GAL_PAIRS)
    d_o4 = tuple(float(np.linalg.norm(gal_geom[a]["o4"] - gal_geom[b]["o4"])) for a, b in GAL_PAIRS)
    d_cen = tuple(float(np.linalg.norm(gal_geom[a]["centroid"] - gal_geom[b]["centroid"])) for a, b in GAL_PAIRS)

    v14_angles = {
        f"{a}{b}": round(_angle_deg(gal_geom[a]["v_14"], gal_geom[b]["v_14"]), 2) for a, b in GAL_PAIRS
    }
    nb_angles = {
        f"{a}{b}": round(_angle_deg(gal_geom[a]["n_b"], gal_geom[b]["n_b"]), 2) for a, b in GAL_PAIRS
    }

    # Bouquet metrics relative to triad centroid and N624/N599 CA
    triad_cen = np.mean([gal_geom[a]["c4"] for a in TERMINAL_GAL_ARMS], axis=0)
    n599_ca: np.ndarray | None = None
    for r_idx, rid in enumerate(t_al.resids):
        if int(rid) + offset == 599:
            n599_ca = t_al._atom_coord(r_idx, "CA")
            break
    u_anchor = _safe_unit(triad_cen - n599_ca) if n599_ca is not None else np.array([0.0, 0.0, 1.0])

    v14_parallel = float(
        np.mean([np.dot(gal_geom[a]["v_14"], gal_geom[b]["v_14"]) for a, b in GAL_PAIRS])
    )
    v14_rad_out: list[float] = []
    nb_inward: list[float] = []
    nb_away_anchor: list[float] = []
    for arm in TERMINAL_GAL_ARMS:
        u_out = _safe_unit(gal_geom[arm]["centroid"] - triad_cen)
        v14_rad_out.append(float(np.dot(gal_geom[arm]["v_14"], u_out)))
        nb_inward.append(float(np.dot(gal_geom[arm]["n_b"], -u_out)))
        nb_away_anchor.append(float(np.dot(gal_geom[arm]["n_b"], u_anchor)))

    # Sushi4 [549..614] and intact full994 protein context trees
    s4_xyz_list = [
        t_al.xyz[ai]
        for r_idx, rid in enumerate(t_al.resids)
        if SUSHI4_ALIGN_MATURE_RANGE[0] <= int(rid) + offset <= SUSHI4_ALIGN_MATURE_RANGE[1]
        for ai in t_al._res_atom_indices[r_idx]
    ]
    s4_xyz = np.asarray(s4_xyz_list, dtype=np.float64) if s4_xyz_list else np.zeros((0, 3), dtype=np.float64)
    s4_tree = cKDTree(s4_xyz) if len(s4_xyz) > 0 else None

    s45_tree = cKDTree(t_al.xyz) if len(t_al.xyz) > 0 else None
    prot_all_xyz = np.vstack([full_bare_split["ext_xyz"], t_al.xyz]) if len(full_bare_split["ext_xyz"]) > 0 else t_al.xyz
    prot_all_tree = cKDTree(prot_all_xyz) if len(prot_all_xyz) > 0 else None

    stem_xyz_parts = [g_al[c].xyz for c in INNER_GLYCAN_STEM_CHAINS if c in g_al and len(g_al[c].xyz) > 0]
    prot_and_stem_xyz = np.vstack([prot_all_xyz] + stem_xyz_parts) if stem_xyz_parts else prot_all_xyz
    prot_and_stem_tree = cKDTree(prot_and_stem_xyz) if len(prot_and_stem_xyz) > 0 else None

    # Exact Shrake-Rupley SASA in full994_ext + MD Sushi4-5 + all glycan chains C..N
    sasa_xyz_parts: list[np.ndarray] = [full_bare_split["ext_xyz"], t_al.xyz]
    sasa_rad_parts: list[np.ndarray] = [
        np.array([solubility.VDW.get(e, 1.70) for e in full_bare_split["ext_els"]], dtype=np.float64),
        np.array([solubility.VDW.get(e, 1.70) for e in t_al.elements], dtype=np.float64),
    ]
    cursor = sum(len(p) for p in sasa_xyz_parts)
    query_slices: dict[str, tuple[int, int, structure.ChainAtoms]] = {}
    for cid in md.SINGLE_GLYCAN_CHAINS:
        ch = g_al.get(cid)
        if ch is None or len(ch.xyz) == 0:
            continue
        sasa_xyz_parts.append(ch.xyz)
        sasa_rad_parts.append(np.array([solubility.VDW.get(e, 1.70) for e in ch.elements], dtype=np.float64))
        if cid in ("L", "M", "N", "H"):
            query_slices[cid] = (cursor, cursor + len(ch.xyz), ch)
        cursor += len(ch.xyz)

    all_sasa_xyz = np.vstack(sasa_xyz_parts)
    all_sasa_rad = np.concatenate(sasa_rad_parts)
    q_indices = [idx for cid in ("L", "M", "N", "H") if cid in query_slices for idx in range(query_slices[cid][0], query_slices[cid][1])]
    q_sasa = structure._subset_atom_sasa_exact(all_sasa_xyz, all_sasa_rad, q_indices)
    sasa_by_global_idx = {gi: float(val) for gi, val in zip(q_indices, q_sasa)}

    per_gal: dict[str, dict[str, Any]] = {}
    for arm in TERMINAL_GAL_ARMS:
        ch = g_al[arm]
        d_ext, idx_ext = full_bare_split["ext_tree"].query(ch.xyz) if full_bare_split["ext_tree"] is not None else (np.full(len(ch.xyz), 99.9), np.zeros(len(ch.xyz), dtype=np.int64))
        min_ext_i = int(np.argmin(d_ext))
        min_dist_ext = float(d_ext[min_ext_i])
        nearest_ext_atom_idx = int(idx_ext[min_ext_i])
        nearest_ext_res = (
            f"{full_bare_split['ext_rnames'][nearest_ext_atom_idx]}{full_bare_split['ext_rids'][nearest_ext_atom_idx]}"
            if full_bare_split["ext_rids"]
            else "NONE"
        )
        min_dist_s45 = float(s45_tree.query(ch.xyz)[0].min()) if s45_tree is not None else 99.9
        min_dist_s4 = float(s4_tree.query(ch.xyz)[0].min()) if s4_tree is not None else 99.9
        min_dist_full994 = min(min_dist_ext, min_dist_s45)

        solid_prot_5A = _compute_approach_solid_angle(
            gal_geom[arm]["centroid"], prot_all_tree, rays, clear_radius_A=approach_clear_radius_A
        )
        solid_prot_8A = _compute_approach_solid_angle(
            gal_geom[arm]["centroid"], prot_all_tree, rays, clear_radius_A=8.0
        )
        solid_prot_stem_5A = _compute_approach_solid_angle(
            gal_geom[arm]["centroid"], prot_and_stem_tree, rays, clear_radius_A=approach_clear_radius_A
        )

        start_i, _, qch = query_slices[arm]
        atom_sasa_map = {qch.atom_names[k]: sasa_by_global_idx[start_i + k] for k in range(len(qch.xyz))}
        tot_sasa = float(sum(atom_sasa_map.values()))
        o3_s = float(atom_sasa_map.get("O3", 0.0))
        o4_s = float(atom_sasa_map.get("O4", 0.0))
        o6_s = float(atom_sasa_map.get("O6", 0.0))
        bface_s = float(sum(atom_sasa_map.get(an, 0.0) for an in PYRANOSE_BFACE_CARBONS))
        ring_s = float(sum(atom_sasa_map.get(an, 0.0) for an in PYRANOSE_RING_ALL))

        per_gal[arm] = {
            "min_dist_full994_A": round(min_dist_full994, 3),
            "min_dist_full994_ext_A": round(min_dist_ext, 3),
            "nearest_full994_ext_res": nearest_ext_res,
            "min_dist_sushi45_A": round(min_dist_s45, 3),
            "min_dist_sushi4_A": round(min_dist_s4, 3),
            "sushi4_contact_45A": bool(min_dist_s4 < 4.5),
            "sushi45_contact_45A": bool(min_dist_s45 < 4.5),
            "full994_contact_45A": bool(min_dist_full994 < 4.5),
            "approach_solid_angle_frac": round(solid_prot_5A, 4),
            "approach_solid_angle_8A_frac": round(solid_prot_8A, 4),
            "approach_solid_angle_prot_stem_frac": round(solid_prot_stem_5A, 4),
            "total_sasa_A2": round(tot_sasa, 2),
            "O3_sasa_A2": round(o3_s, 2),
            "O4_sasa_A2": round(o4_s, 2),
            "O6_sasa_A2": round(o6_s, 2),
            "O3_O4_O6_sasa_A2": round(o3_s + o4_s + o6_s, 2),
            "b_face_C1C3C5_sasa_A2": round(bface_s, 2),
            "ring_sasa_A2": round(ring_s, 2),
        }

    h_sasa_map: dict[str, float] = {}
    if "H" in query_slices:
        h_start, _, h_ch = query_slices["H"]
        h_sasa_map = {h_ch.atom_names[k]: sasa_by_global_idx[h_start + k] for k in range(len(h_ch.xyz))}

    return {
        "frame_idx": int(frame["frame_idx"]),
        "sushi4_align_rmsd_A": al["sushi4_align_rmsd_A"],
        "man_a16_omega_deg": round(float(omega_deg), 2) if omega_deg is not None else None,
        "man_a16_rotamer": rotamer,
        "d_C4_LM_LN_MN_A": tuple(round(x, 3) for x in d_c4),
        "d_O4_LM_LN_MN_A": tuple(round(x, 3) for x in d_o4),
        "d_centroid_LM_LN_MN_A": tuple(round(x, 3) for x in d_cen),
        "v14_pairwise_angle_deg": v14_angles,
        "nB_pairwise_angle_deg": nb_angles,
        "bouquet_v14_parallel_mean": round(v14_parallel, 4),
        "bouquet_v14_radial_outward_mean": round(float(np.mean(v14_rad_out)), 4),
        "bouquet_nB_inward_mean": round(float(np.mean(nb_inward)), 4),
        "bouquet_nB_away_from_n624_mean": round(float(np.mean(nb_away_anchor)), 4),
        "per_gal": per_gal,
        "man_H_O6_sasa_A2": round(float(h_sasa_map.get("O6", 0.0)), 2),
        "man_H_O3_sasa_A2": round(float(h_sasa_map.get("O3", 0.0)), 2),
        "man_H_O4_sasa_A2": round(float(h_sasa_map.get("O4", 0.0)), 2),
        "aligned_state": al,
    }


def cluster_basin_kmedoids(
    frames: Sequence[dict[str, Any]],
    full_bare_target: structure.ChainAtoms,
    *,
    n_clusters: int = 5,
    min_weight: float = 0.15,
    cluster_chains: Sequence[str] = CLUSTER_CHAINS_LMN_BMA,
) -> list[dict[str, Any]]:
    """Align frames on `Sushi 4`, PAM K-medoid cluster on `(L, M, N, BMA)` heavy atoms, filter `w >= min_weight`."""
    if not frames:
        return []
    aligned = [_align_frame_to_full994(fr, full_bare_target) for fr in frames]
    common = [cid for cid in cluster_chains if all(cid in al["glycan_chains"] and len(al["glycan_chains"][cid].xyz) > 0 for al in aligned)]
    if not common:
        raise ValueError(f"No common heavy-atom glycan chains across frames for {cluster_chains!r}")
    mat = np.stack([np.vstack([al["glycan_chains"][c].xyz for c in common]) for al in aligned], axis=0)
    diff = mat[:, None, :, :] - mat[None, :, :, :]
    dist_mat = np.sqrt(np.mean(np.sum(diff * diff, axis=3), axis=2))
    medoids, labels = md._cluster_kmedoids_deterministic(dist_mat, k=min(max(1, int(n_clusters)), len(aligned)))
    n_ev = len(aligned)
    ranked = sorted(
        [(int(np.sum(labels == ci)), ci, medoids[ci]) for ci in range(len(medoids))],
        key=lambda x: (-x[0], x[2]),
    )
    out: list[dict[str, Any]] = []
    for rank, (cnt, _ci, med_local_idx) in enumerate(ranked, start=1):
        w = float(cnt) / float(n_ev)
        out.append(
            {
                "cluster_id": rank,
                "local_idx": int(med_local_idx),
                "frame_idx": int(frames[med_local_idx]["frame_idx"]),
                "n_frames": int(cnt),
                "population_weight": round(w, 4),
                "selected_ge_min_weight": bool(w >= float(min_weight)),
            }
        )
    return out


# ---------------------------------------------------------------------------
# 2. Rigid-Body 3-Gal Superposition Clash Gate & Sushi 4 Proximity Map
# ---------------------------------------------------------------------------
def _kabsch_transform_points(
    mobile_anchors: np.ndarray,
    target_anchors: np.ndarray,
    *extra_arrays: np.ndarray,
) -> tuple[float, list[np.ndarray]]:
    rot, mc, tc = structure.kabsch_align(mobile_anchors, target_anchors)
    al_anchors = (mobile_anchors - mc) @ rot + tc
    rmsd = float(np.sqrt(np.mean(np.sum((al_anchors - target_anchors) ** 2, axis=1))))
    transformed = [
        ((arr - mc) @ rot + tc) if len(arr) > 0 else arr.copy()
        for arr in extra_arrays
    ]
    return rmsd, transformed


def _count_clashes(a_xyz: np.ndarray, b_xyz: np.ndarray, cutoff: float = 2.5) -> tuple[int, int, float]:
    """Return `(n_atoms_in_a_clashing, n_atom_pairs_clashing, min_dist_A)`."""
    if len(a_xyz) == 0 or len(b_xyz) == 0:
        return 0, 0, 99.9
    tree_b = cKDTree(b_xyz)
    d_min, _ = tree_b.query(a_xyz)
    min_d = float(np.min(d_min))
    n_atoms_a = int(np.sum(d_min < float(cutoff)))
    tree_a = cKDTree(a_xyz)
    n_pairs = sum(len(nb) for nb in tree_a.query_ball_tree(tree_b, r=float(cutoff) - 1e-9))
    return n_atoms_a, int(n_pairs), round(min_d, 3)


def _compute_sushi4_proximity_map(
    positioned_crds: Mapping[str, np.ndarray],
    hub_n_xyz: np.ndarray | None,
    hub_c_xyz: np.ndarray | None,
    target_al: structure.ChainAtoms,
    offset_to_mature: int,
    *,
    patch_range: tuple[int, int] = SUSHI4_PATCH_MATURE_RANGE,
    min_window_A: float = 6.0,
    max_window_A: float = 14.0,
) -> dict[str, Any]:
    """Map polar Sushi 4 [549..620] residues within 6-14 A (and < 6 A) of CRDs & hub centers."""
    s4_res_entries: list[tuple[int, str, np.ndarray]] = []
    for r_idx, (rid, rn) in enumerate(zip(target_al.resids, target_al.resnames)):
        m_rid = int(rid) + int(offset_to_mature)
        rn_norm = "ASN" if rn.strip().upper() == "NLN" else rn.strip().upper()
        if patch_range[0] <= m_rid <= patch_range[1]:
            r_xyz = target_al.xyz[target_al._res_atom_indices[r_idx]]
            if len(r_xyz) > 0:
                s4_res_entries.append((m_rid, rn_norm, r_xyz))

    all_s4_xyz = np.vstack([r[2] for r in s4_res_entries]) if s4_res_entries else np.zeros((0, 3), dtype=np.float64)
    per_crd_min_dist: dict[str, float] = {}
    for arm, crd_xyz in positioned_crds.items():
        if len(crd_xyz) > 0 and len(all_s4_xyz) > 0:
            per_crd_min_dist[arm] = round(float(cKDTree(all_s4_xyz).query(crd_xyz)[0].min()), 3)
        else:
            per_crd_min_dist[arm] = 99.9

    hub_dists: dict[str, float] = {}
    if hub_n_xyz is not None and len(all_s4_xyz) > 0:
        hub_dists["hub_N"] = round(float(np.min(np.linalg.norm(all_s4_xyz - hub_n_xyz[None, :], axis=1))), 3)
    if hub_c_xyz is not None and len(all_s4_xyz) > 0:
        hub_dists["hub_C"] = round(float(np.min(np.linalg.norm(all_s4_xyz - hub_c_xyz[None, :], axis=1))), 3)

    polar_nearby: list[dict[str, Any]] = []
    for m_rid, rn_norm, r_xyz in s4_res_entries:
        if rn_norm not in POLAR_SUSHI4_RESNAMES:
            continue
        best_d = 99.9
        best_src = "none"
        d_by_src: dict[str, float] = {}
        for arm, crd_xyz in positioned_crds.items():
            if len(crd_xyz) == 0:
                continue
            d_val = float(cKDTree(crd_xyz).query(r_xyz)[0].min())
            d_by_src[arm] = round(d_val, 2)
            if d_val < best_d:
                best_d = d_val
                best_src = arm
        for hname, hpt in (("hub_N", hub_n_xyz), ("hub_C", hub_c_xyz)):
            if hpt is None:
                continue
            d_val = float(np.min(np.linalg.norm(r_xyz - hpt[None, :], axis=1)))
            d_by_src[hname] = round(d_val, 2)
            if d_val < best_d:
                best_d = d_val
                best_src = hname
        if best_d <= float(max_window_A):
            polar_nearby.append(
                {
                    "mature_resid": int(m_rid),
                    "uniprot_resid": int(m_rid + MATURE_TO_UNIPROT_OFFSET),
                    "resname": rn_norm,
                    "min_dist_A": round(best_d, 2),
                    "nearest_module": best_src,
                    "in_6_to_14A_window": bool(float(min_window_A) <= best_d <= float(max_window_A)),
                    "within_6A": bool(best_d < float(min_window_A)),
                    "dist_by_module_A": d_by_src,
                }
            )
    polar_nearby.sort(key=lambda x: (x["min_dist_A"], x["mature_resid"]))
    in_window = [p for p in polar_nearby if p["in_6_to_14A_window"]]
    within_6 = [p for p in polar_nearby if p["within_6A"]]
    return {
        "min_dist_to_sushi4_by_crd_A": per_crd_min_dist,
        "min_dist_to_sushi4_by_hub_A": hub_dists,
        "n_polar_res_6_14A": len(in_window),
        "n_polar_res_lt6A": len(within_6),
        "polar_residues_within_14A": polar_nearby,
    }


def _compute_termini_and_hub_metrics(
    positioned_terms: Mapping[str, tuple[np.ndarray, np.ndarray]],
    full994_obstacle_tree: cKDTree | None,
) -> dict[str, Any]:
    """Compute pairwise N/C distances, linear chain paths, and C3/tripod hub attachment feasibility."""
    arms = list(positioned_terms.keys())
    if not arms:
        return {}
    if len(arms) == 1:
        only = arms[0]
        n_pt, c_pt = positioned_terms[only]
        n_dist_fb = round(float(full994_obstacle_tree.query(n_pt)[0]), 2) if full994_obstacle_tree is not None else 99.9
        c_dist_fb = round(float(full994_obstacle_tree.query(c_pt)[0]), 2) if full994_obstacle_tree is not None else 99.9
        return {
            "n_modules": 1,
            "single_chain_intrinsic": True,
            "nn_distances_A": {},
            "cc_distances_A": {},
            "nc_distances_A": {f"{only}_intrinsic_NC": round(float(np.linalg.norm(c_pt - n_pt)), 2)},
            "best_linear_order": [only],
            "best_linear_max_cn_gap_A": 0.0,
            "best_linear_sum_cn_gap_A": 0.0,
            "hub_N_center_A": [round(float(x), 3) for x in n_pt],
            "hub_C_center_A": [round(float(x), 3) for x in c_pt],
            "hub_N_max_reach_A": 0.0,
            "hub_C_max_reach_A": 0.0,
            "hub_mixed_max_reach_A": 0.0,
            "best_uniform_hub_terminus": "single_chain",
            "best_uniform_hub_reach_A": 0.0,
            "hub_feasible_12A": True,
            "hub_feasible_18A": True,
            "c3_hub_feasible_12A": True,
            "c3_hub_feasible_18A": True,
            "linear_feasible_18A": True,
            "chosen_hub_min_dist_full994_A": min(n_dist_fb, c_dist_fb),
        }
    n_pts = np.asarray([positioned_terms[a][0] for a in arms], dtype=np.float64)
    c_pts = np.asarray([positioned_terms[a][1] for a in arms], dtype=np.float64)
    hub_n = n_pts.mean(axis=0)
    hub_c = c_pts.mean(axis=0)

    n_reaches = [float(np.linalg.norm(p - hub_n)) for p in n_pts]
    c_reaches = [float(np.linalg.norm(p - hub_c)) for p in c_pts]
    # Also allow mixed N/C orientation per unit (optimal attachment point per CRD)
    best_hub_pt = 0.5 * (hub_n + hub_c)
    mixed_reaches = [
        min(float(np.linalg.norm(positioned_terms[a][0] - best_hub_pt)), float(np.linalg.norm(positioned_terms[a][1] - best_hub_pt)))
        for a in arms
    ]

    nn_pairs = {
        f"{a}{b}": round(float(np.linalg.norm(positioned_terms[a][0] - positioned_terms[b][0])), 2)
        for i, a in enumerate(arms)
        for b in arms[i + 1 :]
    }
    cc_pairs = {
        f"{a}{b}": round(float(np.linalg.norm(positioned_terms[a][1] - positioned_terms[b][1])), 2)
        for i, a in enumerate(arms)
        for b in arms[i + 1 :]
    }
    nc_pairs = {
        f"{a}->{b}": round(float(np.linalg.norm(positioned_terms[a][1] - positioned_terms[b][0])), 2)
        for a in arms
        for b in arms
        if a != b
    }

    best_linear_order: list[str] = []
    best_linear_max_gap = 999.9
    best_linear_sum_gap = 999.9
    if len(arms) >= 2:
        for perm in itertools.permutations(arms):
            gaps = [
                float(np.linalg.norm(positioned_terms[perm[k]][1] - positioned_terms[perm[k + 1]][0]))
                for k in range(len(perm) - 1)
            ]
            mx = max(gaps)
            sm = sum(gaps)
            if (mx, sm) < (best_linear_max_gap, best_linear_sum_gap):
                best_linear_max_gap = mx
                best_linear_sum_gap = sm
                best_linear_order = list(perm)

    hub_n_max = max(n_reaches)
    hub_c_max = max(c_reaches)
    hub_mixed_max = max(mixed_reaches)
    best_hub_mode = "N" if hub_n_max <= hub_c_max else "C"
    best_hub_reach = min(hub_n_max, hub_c_max)
    chosen_hub = hub_n if best_hub_mode == "N" else hub_c
    hub_min_dist_full994 = (
        round(float(full994_obstacle_tree.query(chosen_hub)[0]), 2)
        if full994_obstacle_tree is not None
        else 99.9
    )

    return {
        "n_modules": len(arms),
        "single_chain_intrinsic": False,
        "nn_distances_A": nn_pairs,
        "cc_distances_A": cc_pairs,
        "nc_distances_A": nc_pairs,
        "best_linear_order": best_linear_order,
        "best_linear_max_cn_gap_A": round(best_linear_max_gap, 2),
        "best_linear_sum_cn_gap_A": round(best_linear_sum_gap, 2),
        "hub_N_center_A": [round(float(x), 3) for x in hub_n],
        "hub_C_center_A": [round(float(x), 3) for x in hub_c],
        "hub_N_max_reach_A": round(hub_n_max, 2),
        "hub_C_max_reach_A": round(hub_c_max, 2),
        "hub_mixed_max_reach_A": round(hub_mixed_max, 2),
        "best_uniform_hub_terminus": best_hub_mode,
        "best_uniform_hub_reach_A": round(best_hub_reach, 2),
        "hub_feasible_12A": bool(best_uniform_or_min(best_hub_reach, best_linear_max_gap) <= 12.0),
        "hub_feasible_18A": bool(best_uniform_or_min(best_hub_reach, best_linear_max_gap) <= 18.0),
        "c3_hub_feasible_12A": bool(best_hub_reach <= 12.0),
        "c3_hub_feasible_18A": bool(best_hub_reach <= 18.0),
        "linear_feasible_18A": bool(best_linear_max_gap <= 18.0),
        "chosen_hub_min_dist_full994_A": hub_min_dist_full994,
    }


def best_uniform_or_min(a: float, b: float) -> float:
    return min(float(a), float(b))


def _eval_placed_modules_against_target(
    scaffold_name: str,
    placed_modules: Mapping[str, dict[str, Any]],
    ring_fit_rmsds: Mapping[str, float],
    aligned_state: Mapping[str, Any],
    full_bare_split: Mapping[str, Any],
    *,
    clash_cutoff_A: float = 2.5,
) -> dict[str, Any]:
    """Score CRD-CRD, CRD-full994 (outside Sushi4 patch), CRD-stem clashes, termini & Sushi4 proximity."""
    t_al: structure.ChainAtoms = aligned_state["target"]
    g_al: dict[str, structure.ChainAtoms] = aligned_state["glycan_chains"]
    offset = int(aligned_state["offset_to_mature"])

    # Outside Sushi 4 patch window [549..620]: full994_ext (1..548, 727..994) + MD Sushi 5 [621..726]
    s5_xyz_list = [
        t_al.xyz[ai]
        for r_idx, rid in enumerate(t_al.resids)
        if int(rid) + offset > SUSHI4_PATCH_MATURE_RANGE[1]
        for ai in t_al._res_atom_indices[r_idx]
    ]
    s4_patch_xyz_list = [
        t_al.xyz[ai]
        for r_idx, rid in enumerate(t_al.resids)
        if SUSHI4_PATCH_MATURE_RANGE[0] <= int(rid) + offset <= SUSHI4_PATCH_MATURE_RANGE[1]
        for ai in t_al._res_atom_indices[r_idx]
    ]
    s5_xyz = np.asarray(s5_xyz_list, dtype=np.float64) if s5_xyz_list else np.zeros((0, 3), dtype=np.float64)
    s4_patch_xyz = np.asarray(s4_patch_xyz_list, dtype=np.float64) if s4_patch_xyz_list else np.zeros((0, 3), dtype=np.float64)
    full994_outside_patch_xyz = (
        np.vstack([full_bare_split["ext_xyz"], s5_xyz]) if len(s5_xyz) > 0 else full_bare_split["ext_xyz"]
    )
    full994_out_tree = cKDTree(full994_outside_patch_xyz) if len(full994_outside_patch_xyz) > 0 else None

    core_ch_parts = [g_al[c].xyz for c in CORE_STEM_CHAINS_CH if c in g_al and len(g_al[c].xyz) > 0]
    core_ch_xyz = np.vstack(core_ch_parts) if core_ch_parts else np.zeros((0, 3), dtype=np.float64)
    link_ijk_parts = [g_al[c].xyz for c in LINK_GLCNAC_CHAINS_IJK if c in g_al and len(g_al[c].xyz) > 0]
    link_ijk_xyz = np.vstack(link_ijk_parts) if link_ijk_parts else np.zeros((0, 3), dtype=np.float64)

    mod_names = list(placed_modules.keys())
    crd_crd_pair_clashes: dict[str, dict[str, Any]] = {}
    total_crd_crd_atoms = 0
    min_crd_crd_dist = 99.9
    for i, m1 in enumerate(mod_names):
        for m2 in mod_names[i + 1 :]:
            na, npairs, md_val = _count_clashes(
                placed_modules[m1]["xyz"], placed_modules[m2]["xyz"], cutoff=clash_cutoff_A
            )
            crd_crd_pair_clashes[f"{m1}__{m2}"] = {
                "clash_atoms": na,
                "clash_pairs": npairs,
                "min_dist_A": md_val,
            }
            total_crd_crd_atoms += na
            min_crd_crd_dist = min(min_crd_crd_dist, md_val)

    per_mod_target: dict[str, dict[str, Any]] = {}
    tot_full994_cl = 0
    tot_s4_cl = 0
    tot_ch_cl = 0
    tot_ijk_cl = 0
    min_full994_dist = 99.9
    for mname, mod in placed_modules.items():
        na_fb, _, md_fb = _count_clashes(mod["xyz"], full994_outside_patch_xyz, cutoff=clash_cutoff_A)
        na_s4, _, md_s4 = _count_clashes(mod["xyz"], s4_patch_xyz, cutoff=clash_cutoff_A)
        na_ch, _, md_ch = _count_clashes(mod["xyz"], core_ch_xyz, cutoff=clash_cutoff_A)
        na_ijk, _, md_ijk = _count_clashes(mod["xyz"], link_ijk_xyz, cutoff=clash_cutoff_A)
        tot_full994_cl += na_fb
        tot_s4_cl += na_s4
        tot_ch_cl += na_ch
        tot_ijk_cl += na_ijk
        min_full994_dist = min(min_full994_dist, md_fb)
        per_mod_target[mname] = {
            "full994_outside_s4_clashes_25A": na_fb,
            "full994_outside_s4_min_dist_A": md_fb,
            "sushi4_patch_clashes_25A": na_s4,
            "sushi4_patch_min_dist_A": md_s4,
            "core_stem_CH_clashes_25A": na_ch,
            "core_stem_CH_min_dist_A": md_ch,
            "link_glcnac_IJK_clashes_25A": na_ijk,
            "link_glcnac_IJK_min_dist_A": md_ijk,
            "glycan_stem_CK_clashes_25A": na_ch + na_ijk,
            "glycan_stem_CK_min_dist_A": min(md_ch, md_ijk),
        }

    terms = {mname: (mod["n_ca"], mod["c_ca"]) for mname, mod in placed_modules.items()}
    term_metrics = _compute_termini_and_hub_metrics(terms, full994_out_tree)
    hub_n = np.asarray(term_metrics["hub_N_center_A"], dtype=np.float64) if "hub_N_center_A" in term_metrics else None
    hub_c = np.asarray(term_metrics["hub_C_center_A"], dtype=np.float64) if "hub_C_center_A" in term_metrics else None

    s4_prox = _compute_sushi4_proximity_map(
        {mname: mod["xyz"] for mname, mod in placed_modules.items()},
        hub_n,
        hub_c,
        t_al,
        offset,
    )

    max_ring_fit = round(max(ring_fit_rmsds.values()), 3) if ring_fit_rmsds else 0.0
    clash_gate_pass = bool(
        (max_ring_fit <= MAX_RING_FIT_RMSD_A)
        and (total_crd_crd_atoms == 0)
        and (tot_full994_cl == 0)
        and (tot_s4_cl == 0)
        and (tot_ch_cl == 0)
    )
    return {
        "scaffold": scaffold_name,
        "ring_fit_rmsd_A": {k: round(float(v), 3) for k, v in ring_fit_rmsds.items()},
        "max_ring_fit_rmsd_A": max_ring_fit,
        "crd_crd_clashes_25A": total_crd_crd_atoms,
        "crd_crd_min_dist_A": round(min_crd_crd_dist, 3),
        "crd_crd_pairs": crd_crd_pair_clashes,
        "crd_full994_clashes_25A": tot_full994_cl,
        "crd_full994_min_dist_A": round(min_full994_dist, 3),
        "crd_sushi4_patch_clashes_25A": tot_s4_cl,
        "crd_core_stem_CH_clashes_25A": tot_ch_cl,
        "crd_link_glcnac_IJK_clashes_25A": tot_ijk_cl,
        "crd_glycan_stem_clashes_25A": tot_ch_cl + tot_ijk_cl,
        "per_module_clashes": per_mod_target,
        "clash_gate_pass": clash_gate_pass,
        "clash_gate_strict_pass": bool(clash_gate_pass and tot_ijk_cl == 0),
        "termini_and_hub": term_metrics,
        "sushi4_proximity_map": s4_prox,
    }


def _place_single_site_lectin(
    tpl: LectinTemplate,
    target_ring_xyz: np.ndarray,
    *,
    site_idx: int = 0,
) -> tuple[float, dict[str, Any]]:
    site = tpl.sites[site_idx]
    all_pts = np.vstack([tpl.protein_xyz, tpl.ca_ions_xyz]) if len(tpl.ca_ions_xyz) > 0 else tpl.protein_xyz
    rmsd, [al_all, n_ca, c_ca] = _kabsch_transform_points(
        site.ring_xyz,
        target_ring_xyz,
        all_pts,
        tpl.n_term_ca.reshape((1, 3)),
        tpl.c_term_ca.reshape((1, 3)),
    )
    return rmsd, {
        "xyz": al_all,
        "n_ca": n_ca[0],
        "c_ca": c_ca[0],
        "template": tpl,
    }


def _place_multisite_lectin(
    tpl: LectinTemplate,
    target_rings: Mapping[str, np.ndarray],
    site_to_arm: Sequence[tuple[int, str]],
) -> tuple[float, dict[str, Any]]:
    mob = np.vstack([tpl.sites[si].ring_xyz for si, _ in site_to_arm])
    tgt = np.vstack([target_rings[arm] for _, arm in site_to_arm])
    all_pts = np.vstack([tpl.protein_xyz, tpl.ca_ions_xyz]) if len(tpl.ca_ions_xyz) > 0 else tpl.protein_xyz
    rmsd, [al_all, n_ca, c_ca] = _kabsch_transform_points(
        mob,
        tgt,
        all_pts,
        tpl.n_term_ca.reshape((1, 3)),
        tpl.c_term_ca.reshape((1, 3)),
    )
    return rmsd, {
        "xyz": al_all,
        "n_ca": n_ca[0],
        "c_ca": c_ca[0],
        "template": tpl,
        "mapping": {tpl.sites[si].site_id: arm for si, arm in site_to_arm},
    }


def _scaffold_sort_key(ev: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        not bool(ev.get("clash_gate_pass", False)),
        int(ev.get("crd_crd_clashes_25A", 0))
        + int(ev.get("crd_full994_clashes_25A", 0))
        + int(ev.get("crd_sushi4_patch_clashes_25A", 0))
        + int(ev.get("crd_core_stem_CH_clashes_25A", 0)),
        int(ev.get("crd_link_glcnac_IJK_clashes_25A", 0)),
        float(ev.get("max_ring_fit_rmsd_A", 99.9)),
    )


def run_clash_gate_on_medoid(
    medoid_frame: dict[str, Any],
    medoid_info: Mapping[str, Any],
    templates: Mapping[str, LectinTemplate],
    full_bare_target: structure.ChainAtoms,
    full_bare_split: Mapping[str, Any],
    *,
    clash_cutoff_A: float = 2.5,
) -> dict[str, Any]:
    """Run all rigid-body 3-Gal lectin clash gates on one MD medoid."""
    aligned = _align_frame_to_full994(medoid_frame, full_bare_target)
    g_al: dict[str, structure.ChainAtoms] = aligned["glycan_chains"]
    target_rings = {arm: _extract_sugar_ring_xyz(g_al[arm], int(g_al[arm].resids[0])) for arm in TERMINAL_GAL_ARMS}

    results: dict[str, Any] = {}

    # 1) 3x monomer CRD rigid-body placements (Gal-3 1KJL/3ZSJ, ASGPR 5JPV/1DV8)
    for key in ("gal3_1kjl_c173s", "gal3_3zsj_c173s", "asgpr_5jpv", "asgpr_1dv8"):
        tpl = templates.get(key)
        if tpl is None:
            continue
        placed: dict[str, dict[str, Any]] = {}
        rmsds: dict[str, float] = {}
        for arm in TERMINAL_GAL_ARMS:
            r_fit, mod = _place_single_site_lectin(tpl, target_rings[arm], site_idx=0)
            placed[f"{key}_{arm}"] = mod
            rmsds[arm] = r_fit
        results[f"3x_{key}"] = _eval_placed_modules_against_target(
            f"3x_{key}", placed, rmsds, aligned, full_bare_split, clash_cutoff_A=clash_cutoff_A
        )

    # 2) EW29Ch (2ZQN / 2ZQO) 2-site simultaneous alignment across all 6 ordered pairs (a, b) + 2+1 combo
    for ew_key in ("ew29ch_2zqn", "ew29ch_2zqo"):
        ew_tpl = templates.get(ew_key)
        if ew_tpl is None or len(ew_tpl.sites) < 2:
            continue
        best_2site_eval: dict[str, Any] | None = None
        best_2site_pair: tuple[str, str] | None = None
        best_2site_mod: dict[str, Any] | None = None
        for arm_a, arm_b in itertools.permutations(TERMINAL_GAL_ARMS, 2):
            r_fit, mod = _place_multisite_lectin(ew_tpl, target_rings, ((0, arm_a), (1, arm_b)))
            ev = _eval_placed_modules_against_target(
                f"{ew_key}_2site",
                {f"{ew_key}_{arm_a}{arm_b}": mod},
                {f"{arm_a}+{arm_b}": r_fit},
                aligned,
                full_bare_split,
                clash_cutoff_A=clash_cutoff_A,
            )
            ev["paired_arms"] = [arm_a, arm_b]
            if best_2site_eval is None or _scaffold_sort_key(ev) < _scaffold_sort_key(best_2site_eval):
                best_2site_eval = ev
                best_2site_pair = (arm_a, arm_b)
                best_2site_mod = mod
        if best_2site_eval is not None:
            results[f"{ew_key}_2site_best"] = best_2site_eval

        # Also evaluate 2+1: best EW29Ch 2-site + Gal3C (or ASGPR) on remaining 3rd arm across all 6 pairs
        gal3_tpl = templates.get("gal3_3zsj_c173s") or templates.get("gal3_1kjl_c173s")
        if gal3_tpl is not None:
            best_2p1: dict[str, Any] | None = None
            for arm_a, arm_b in itertools.permutations(TERMINAL_GAL_ARMS, 2):
                arm_c = next(a for a in TERMINAL_GAL_ARMS if a not in (arm_a, arm_b))
                r_ew, mod_ew = _place_multisite_lectin(ew_tpl, target_rings, ((0, arm_a), (1, arm_b)))
                r_g3, mod_g3 = _place_single_site_lectin(gal3_tpl, target_rings[arm_c], site_idx=0)
                ev21 = _eval_placed_modules_against_target(
                    f"{ew_key}_2plus1_gal3",
                    {f"{ew_key}_{arm_a}{arm_b}": mod_ew, f"gal3_{arm_c}": mod_g3},
                    {f"{arm_a}+{arm_b}": r_ew, arm_c: r_g3},
                    aligned,
                    full_bare_split,
                    clash_cutoff_A=clash_cutoff_A,
                )
                ev21["paired_arms"] = [arm_a, arm_b]
                ev21["third_arm"] = arm_c
                if best_2p1 is None or _scaffold_sort_key(ev21) < _scaffold_sort_key(best_2p1):
                    best_2p1 = ev21
            if best_2p1 is not None:
                results[f"{ew_key}_2plus1_gal3_best"] = best_2p1

    # 3) Mitsuba-1 (5XG5) 3-site simultaneous alignment across all 6 permutations of (0,1,2) -> (L,M,N)
    mit_tpl = templates.get("mitsuba1_5xg5")
    if mit_tpl is not None and len(mit_tpl.sites) == 3:
        best_mit: dict[str, Any] | None = None
        for perm in itertools.permutations(TERMINAL_GAL_ARMS):
            r_fit, mod = _place_multisite_lectin(mit_tpl, target_rings, ((0, perm[0]), (1, perm[1]), (2, perm[2])))
            ev_mit = _eval_placed_modules_against_target(
                "mitsuba1_5xg5_3site",
                {"mitsuba1_3site": mod},
                {"LMN": r_fit},
                aligned,
                full_bare_split,
                clash_cutoff_A=clash_cutoff_A,
            )
            ev_mit["site_arm_order"] = list(perm)
            if best_mit is None or _scaffold_sort_key(ev_mit) < _scaffold_sort_key(best_mit):
                best_mit = ev_mit
        if best_mit is not None:
            results["mitsuba1_5xg5_3site_best"] = best_mit

    # 4) Mixed 3x CRD combinations ({gal3_3zsj_c173s, asgpr_5jpv}^3) to check hetero-module clash avoidance
    g3_tpl = templates.get("gal3_3zsj_c173s") or templates.get("gal3_1kjl_c173s")
    as_tpl = templates.get("asgpr_5jpv")
    if g3_tpl is not None and as_tpl is not None:
        g3_placed = {arm: _place_single_site_lectin(g3_tpl, target_rings[arm], site_idx=0) for arm in TERMINAL_GAL_ARMS}
        as_placed = {arm: _place_single_site_lectin(as_tpl, target_rings[arm], site_idx=0) for arm in TERMINAL_GAL_ARMS}
        best_mix: dict[str, Any] | None = None
        for choices in itertools.product(("gal3", "asgpr"), repeat=3):
            placed_m: dict[str, dict[str, Any]] = {}
            rmsds_m: dict[str, float] = {}
            for arm, ch_name in zip(TERMINAL_GAL_ARMS, choices):
                r_m, mod_m = g3_placed[arm] if ch_name == "gal3" else as_placed[arm]
                placed_m[f"{ch_name}_{arm}"] = mod_m
                rmsds_m[arm] = r_m
            ev_mix = _eval_placed_modules_against_target(
                "mixed_gal3_asgpr",
                placed_m,
                rmsds_m,
                aligned,
                full_bare_split,
                clash_cutoff_A=clash_cutoff_A,
            )
            ev_mix["arm_assignment"] = dict(zip(TERMINAL_GAL_ARMS, choices))
            if best_mix is None or _scaffold_sort_key(ev_mix) < _scaffold_sort_key(best_mix):
                best_mix = ev_mix
        if best_mix is not None:
            results["mixed_gal3_asgpr_best"] = best_mix

    return {
        "medoid": dict(medoid_info),
        "sushi4_align_rmsd_A": aligned["sushi4_align_rmsd_A"],
        "scaffolds": results,
    }


def analyze_basin_ensemble(
    label: str,
    ensemble: Mapping[str, Any],
    full_bare_target: structure.ChainAtoms,
    full_bare_split: Mapping[str, Any],
    *,
    templates: Mapping[str, LectinTemplate] | None = None,
    n_clusters: int = 5,
    min_medoid_weight: float = 0.15,
    n_rays: int = 256,
    bin_width_A: float = 5.0,
    run_clash_gate: bool = False,
    clash_cutoff_A: float = 2.5,
) -> dict[str, Any]:
    """Analyze a single MD rotamer basin (`gg` or `gt`) and run clash gate on medoids `w >= min_medoid_weight`."""
    frames: Sequence[dict[str, Any]] = ensemble["frames"]
    weights: Sequence[float] = ensemble["weights"]
    if not frames:
        raise ValueError(f"Ensemble {label!r} has 0 frames")

    rays = fibonacci_sphere(n_rays)
    frame_records = [
        compute_frame_geometry_and_sasa(fr, full_bare_target, full_bare_split, rays)
        for fr in frames
    ]

    # Summarize rotamers
    rot_counts: dict[str, float] = {"gg": 0.0, "gt": 0.0, "tg": 0.0}
    for rec, w in zip(frame_records, weights):
        r = rec["man_a16_rotamer"]
        if r in rot_counts:
            rot_counts[r] += float(w)
    rot_sum = sum(rot_counts.values())
    rot_fracs = {k: round(v / max(1e-12, rot_sum), 4) for k, v in rot_counts.items()}

    # Joint P(d_LM, d_LN, d_MN) on C4 and O4
    joint_c4 = compute_joint_distance_distribution(
        [rec["d_C4_LM_LN_MN_A"] for rec in frame_records], weights, bin_width_A=bin_width_A
    )
    joint_o4 = compute_joint_distance_distribution(
        [rec["d_O4_LM_LN_MN_A"] for rec in frame_records], weights, bin_width_A=bin_width_A
    )

    # Vector angles & bouquet stats
    v14_angle_stats = {
        pair: _weighted_quantiles([rec["v14_pairwise_angle_deg"][pair] for rec in frame_records], weights)
        for pair in ("LM", "LN", "MN")
    }
    nb_angle_stats = {
        pair: _weighted_quantiles([rec["nB_pairwise_angle_deg"][pair] for rec in frame_records], weights)
        for pair in ("LM", "LN", "MN")
    }
    bouquet_stats = {
        key: _weighted_quantiles([rec[key] for rec in frame_records], weights)
        for key in (
            "bouquet_v14_parallel_mean",
            "bouquet_v14_radial_outward_mean",
            "bouquet_nB_inward_mean",
            "bouquet_nB_away_from_n624_mean",
        )
    }

    # Per-Gal exposure, SASA, and Sushi4 contact frequency
    per_gal_summary: dict[str, dict[str, Any]] = {}
    for arm in TERMINAL_GAL_ARMS:
        s4_freq = sum(float(w) for rec, w in zip(frame_records, weights) if rec["per_gal"][arm]["sushi4_contact_45A"])
        s45_freq = sum(float(w) for rec, w in zip(frame_records, weights) if rec["per_gal"][arm]["sushi45_contact_45A"])
        f994_freq = sum(float(w) for rec, w in zip(frame_records, weights) if rec["per_gal"][arm]["full994_contact_45A"])
        per_gal_summary[arm] = {
            "sushi4_contact_freq_45A": round(s4_freq, 4),
            "sushi45_contact_freq_45A": round(s45_freq, 4),
            "full994_contact_freq_45A": round(f994_freq, 4),
            **{
                metric: _weighted_quantiles([rec["per_gal"][arm][metric] for rec in frame_records], weights)
                for metric in (
                    "min_dist_full994_A",
                    "min_dist_full994_ext_A",
                    "min_dist_sushi4_A",
                    "approach_solid_angle_frac",
                    "approach_solid_angle_8A_frac",
                    "approach_solid_angle_prot_stem_frac",
                    "total_sasa_A2",
                    "O3_sasa_A2",
                    "O4_sasa_A2",
                    "O6_sasa_A2",
                    "O3_O4_O6_sasa_A2",
                    "b_face_C1C3C5_sasa_A2",
                    "ring_sasa_A2",
                )
            },
        }

    man_h_summary = {
        "H_O6_sasa_A2": _weighted_quantiles([rec["man_H_O6_sasa_A2"] for rec in frame_records], weights),
        "H_O3_sasa_A2": _weighted_quantiles([rec["man_H_O3_sasa_A2"] for rec in frame_records], weights),
        "H_O4_sasa_A2": _weighted_quantiles([rec["man_H_O4_sasa_A2"] for rec in frame_records], weights),
        "H_O6_exposed_frac_gt_5A2": round(
            sum(float(w) for rec, w in zip(frame_records, weights) if rec["man_H_O6_sasa_A2"] > 5.0), 4
        ),
    }

    # Medoids: use preclustered metadata if loaded from cluster PDBs, else PAM K-medoids on (L, M, N, BMA)
    if ensemble["preclustered_medoids"] is not None:
        medoid_list = []
        for idx, mmeta in enumerate(ensemble["preclustered_medoids"]):
            w = float(mmeta["population_weight"])
            medoid_list.append(
                {
                    **mmeta,
                    "local_idx": idx,
                    "selected_ge_min_weight": bool(w >= float(min_medoid_weight)),
                }
            )
    else:
        medoid_list = cluster_basin_kmedoids(
            frames,
            full_bare_target,
            n_clusters=n_clusters,
            min_weight=min_medoid_weight,
        )

    for m in medoid_list:
        li = int(m["local_idx"])
        rec = frame_records[li]
        m["man_a16_rotamer"] = rec["man_a16_rotamer"]
        m["man_a16_omega_deg"] = rec["man_a16_omega_deg"]
        m["d_C4_LM_LN_MN_A"] = rec["d_C4_LM_LN_MN_A"]
        m["d_O4_LM_LN_MN_A"] = rec["d_O4_LM_LN_MN_A"]
        m["v14_pairwise_angle_deg"] = rec["v14_pairwise_angle_deg"]
        m["nB_pairwise_angle_deg"] = rec["nB_pairwise_angle_deg"]
        m["bouquet_v14_parallel_mean"] = rec["bouquet_v14_parallel_mean"]
        m["bouquet_nB_inward_mean"] = rec["bouquet_nB_inward_mean"]
        m["per_gal_min_dist_full994_A"] = {a: rec["per_gal"][a]["min_dist_full994_A"] for a in TERMINAL_GAL_ARMS}
        m["per_gal_approach_solid_angle_frac"] = {
            a: rec["per_gal"][a]["approach_solid_angle_frac"] for a in TERMINAL_GAL_ARMS
        }

    selected_medoids = [m for m in medoid_list if m["selected_ge_min_weight"]]
    if not selected_medoids and medoid_list:
        selected_medoids = [medoid_list[0]]

    clash_gate_results: list[dict[str, Any]] = []
    if run_clash_gate and templates:
        for m in selected_medoids:
            li = int(m["local_idx"])
            clash_gate_results.append(
                run_clash_gate_on_medoid(
                    frames[li],
                    m,
                    templates,
                    full_bare_target,
                    full_bare_split,
                    clash_cutoff_A=clash_cutoff_A,
                )
            )

    # Compact per-frame trace (without heavy numpy arrays)
    clean_frames = [{k: v for k, v in rec.items() if k != "aligned_state"} for rec in frame_records]
    return {
        "label": label,
        "source_mode": ensemble["source_mode"],
        "source_path": ensemble["source_path"],
        "n_frames_eval": len(frames),
        "man_a16_rotamer_fractions": rot_fracs,
        "joint_P_C4": joint_c4,
        "joint_P_O4": joint_o4,
        "v14_pairwise_angle_stats_deg": v14_angle_stats,
        "nB_pairwise_angle_stats_deg": nb_angle_stats,
        "bouquet_stats": bouquet_stats,
        "per_gal_summary": per_gal_summary,
        "man_H_exposure": man_h_summary,
        "clustering": {
            "cluster_atoms": list(CLUSTER_CHAINS_LMN_BMA),
            "n_clusters": len(medoid_list),
            "min_medoid_weight": float(min_medoid_weight),
            "n_selected_medoids": len(selected_medoids),
            "medoids": medoid_list,
        },
        "clash_gate": clash_gate_results,
        "per_frame_trace": clean_frames,
    }


def _parse_ensemble_arg(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        p = Path(spec)
        return p.stem, p
    label, raw_p = spec.split("=", 1)
    return label.strip(), Path(raw_p.strip())


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Wave 14 Phase 1: A3G3F 3-Gal Triad Geometry, SASA & Rigid-Body Lectin Clash Gate."
    )
    ap.add_argument(
        "--ensemble",
        action="append",
        default=[],
        help="Input MD basin `<label>=<traj.pdb or apo_glycan_dir>` (repeatable for gg and gt separately).",
    )
    ap.add_argument("--full-bare-cif", type=Path, default=None, help="Path to intact 994-aa full_bare_model.cif.")
    ap.add_argument("--lectin-dir", type=Path, default=DEFAULT_LECTIN_DIR, help="Directory with crystal lectin PDBs.")
    ap.add_argument("--out-json", type=Path, required=True, help="Output summary JSON path.")
    ap.add_argument("--n-clusters", type=int, default=5, help="PAM K-medoids cluster count per basin.")
    ap.add_argument("--min-medoid-weight", type=float, default=0.15, help="Boltzmann weight cutoff for medoid selection.")
    ap.add_argument("--n-rays", type=int, default=256, help="Fibonacci sphere directions for approach solid-angle.")
    ap.add_argument("--bin-width-A", type=float, default=5.0, help="Histogram bin width (A) for joint P(d_LM, d_LN, d_MN).")
    ap.add_argument("--run-clash-gate", action="store_true", help="Run rigid-body 3-Gal lectin superposition clash gate.")
    ap.add_argument("--clash-cutoff-A", type=float, default=2.5, help="Heavy-atom steric clash cutoff (A).")
    ap.add_argument("--include-ref-frame", action="store_true", help="Include Frame 0 when reading *_traj.pdb.")
    ap.add_argument("--seed", type=int, default=0, help="Deterministic seed.")
    args = ap.parse_args()

    if not args.ensemble:
        ap.error("Specify at least one --ensemble <label>=<path>")

    random.seed(int(args.seed))
    np.random.seed(int(args.seed))

    fb_path = resolve_full_bare_cif(args.full_bare_cif)
    fb_cx = structure.load_structure(fb_path, target_chain="A", binder_chain="A")
    fb_target = fb_cx.all_chains.get("A", fb_cx.target)
    fb_split = _split_full_bare_domains(fb_target)

    templates = load_default_lectin_templates(args.lectin_dir) if args.run_clash_gate else {}

    basins_out: dict[str, Any] = {}
    for spec in args.ensemble:
        label, path = _parse_ensemble_arg(spec)
        ens = load_md_ensemble(path, include_ref_frame=args.include_ref_frame)
        basins_out[label] = analyze_basin_ensemble(
            label,
            ens,
            fb_target,
            fb_split,
            templates=templates,
            n_clusters=args.n_clusters,
            min_medoid_weight=args.min_medoid_weight,
            n_rays=args.n_rays,
            bin_width_A=args.bin_width_A,
            run_clash_gate=args.run_clash_gate,
            clash_cutoff_A=args.clash_cutoff_A,
        )

    payload = {
        "generated_utc": _utc_now(),
        "seed": int(args.seed),
        "full_bare_cif": str(fb_path),
        "lectin_dir": str(args.lectin_dir),
        "lectin_templates_loaded": {
            k: {
                "pdb_id": t.pdb_id,
                "n_res": t.n_res,
                "n_cys": t.n_cys,
                "n_pro": t.n_pro,
                "c173s_applied": t.c173s_applied,
                "n_sites": len(t.sites),
                "n_ca_ions": int(len(t.ca_ions_xyz)),
            }
            for k, t in templates.items()
        },
        "params": {
            "n_clusters": int(args.n_clusters),
            "min_medoid_weight": float(args.min_medoid_weight),
            "n_rays": int(args.n_rays),
            "bin_width_A": float(args.bin_width_A),
            "run_clash_gate": bool(args.run_clash_gate),
            "clash_cutoff_A": float(args.clash_cutoff_A),
        },
        "basins": basins_out,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[{_utc_now()}] Wrote {args.out_json} ({len(basins_out)} basin(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
