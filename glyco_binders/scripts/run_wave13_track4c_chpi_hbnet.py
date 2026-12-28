#!/usr/bin/env python3
"""Wave 13 Track 4C: Trp/Tyr CH-pi-Seeded Deep Polar Binders Across apo_glycan Solution Clusters.

Solves Track 4B's `0/93` CH-pi gap (`W11-54` flexible-glycan sampling + `W11-53` apo folding gate):
  1. Loads aqueous `apo_glycan_cluster_01..05.pdb` MD conformers alongside bound scaffolds
     (`t4b_a2_step26_unanchored_bb001_nat`, `a2_step26`, `t4d_step3`).
  2. Identifies `3.4–4.6 A` sugar-facing pocket positions on Chain `B` orthogonal to polar
     H-bond donors/acceptors (nonpolar axial pyranose face of `GAL L/M/N`, `FUC E`, or
     `MAN/NAG`), explicitly seeding `Trp/Tyr` (`W/Y`) via `--bias_AA W:2.5,Y:2.0,...`
     in `LigandMPNN` + curated `W/Y` swaps while preserving orthogonal H-bond anchors & core.
  3. Runs parallel CPU Rosetta 2021.16 `-include_sugars HBNet + FastDesign` locking seeded
     `W/Y` CH-pi residues while optimizing polar network saturation (`n_buns_gly_oh <= 1`,
     `ch_pi_trp_tyr >= 1`, `FullBare == 0`, `HYD_core >= 25%`, `STGE <= 30%`, `0/0/0`).
  4. Emits a Two-Stage Colab AF3 validation bundle:
       - Stage 1 (`W11-53` hard gate, `<= 256` tokens): `apo` + `2x homodimer`
       - Stage 2 (`W11-52` cut-scar-clean `Sushi 4-5 8x SER`): `glyco` + `bare` (`<= 512` tokens),
         validated by `structure.assert_target_cut_scar_clean`.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
DESIGN_DIR = REPO_ROOT / "scripts" / "design"
GLYCO_SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
for _p in (str(HALL_DIR), str(DESIGN_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import n624_wave10_batch1_fusion as b1  # noqa: E402
import run_wave12_track4_partial_diff_hbnet as t4b  # noqa: E402
from af3_hall import polar_energy, proposals, solubility, structure  # noqa: E402
from af3_hall.scoring import AA3_TO_1  # noqa: E402

DEFAULT_RUN_DIR = Path("<DATA_ROOT>/pd/runs/wave13_track4c_chpi_hbnet")
DEFAULT_GPU_LOCK_PATH = Path("<DATA_ROOT>/tmp/wave12_gpu.lock")
DEFAULT_APO_GLYCAN_DIR = REPO_ROOT / "glyco_binders/results/wave12_milestone2_staging/apo_glycan"
DEFAULT_S4S5_8SER_FASTA = REPO_ROOT / "glyco_binders/inputs/sushi4_5_549_726_8ser_mature.fasta"
DEFAULT_S4S5_8SER_MSA_JSON = REPO_ROOT / "glyco_binders/inputs/sushi4_5_549_726_8ser_unpaired_msa.json"
DEFAULT_LOCAL_FULL_BARE_CIF = t4b.DEFAULT_LOCAL_FULL_BARE_CIF
DEFAULT_WORK_FULL_BARE_CIF = t4b.DEFAULT_FULL_BARE_CIF

A3G3F_CHAINS: tuple[str, ...] = t4b.A3G3F_CHAINS
TARGET_CHPI_GLYCAN_CHAINS: tuple[str, ...] = ("L", "M", "N", "E", "G", "H", "I", "J", "K")
GLYCAM_TO_CANONICAL_RESNAME: dict[str, str] = {
    "UYB": "NAG",
    "4YB": "NAG",
    "0FA": "FUC",
    "VMB": "BMA",
    "YMA": "MAN",
    "2MA": "MAN",
    "0LB": "GAL",
}
GLYCAM_TO_CANONICAL_ATOM: dict[str, str] = {
    "C2N": "C7",
    "CME": "C8",
    "O2N": "O7",
}

TRACK4C_SCAFFOLDS: dict[str, dict[str, Any]] = {
    "t4b_a2_step26_unanchored_bb001_nat": {
        "scaffold_id": "t4b_a2_step26_unanchored_bb001_nat",
        "cif_path": REPO_ROOT / "glyco_binders/results/wave12_milestone2_staging/t4b_a2_step26_unanchored_bb001_nat_glyco_model.cif",
        "fold_class": "alpha_beta",
        "note": "Track 4B deep-polar bb001 natural (0/93 CH-pi gap exemplar, A=178, B=126)",
    },
    "a2_step26": {
        "scaffold_id": "a2_step26",
        "cif_path": REPO_ROOT / "glyco_binders/results/wave11_optionA_final_val/part1_sushi4/A2_step26/s101/glyco/a2_step26_s101_glyco_model.cif",
        "fold_class": "alpha_beta",
        "note": "Option A promoted lead A2_step26 (5/5 strict stereo, 126 aa)",
    },
    "t4d_step3": {
        "scaffold_id": "t4d_step3",
        "cif_path": REPO_ROOT / "glyco_binders/results/wave12_milestone2_staging/step_0003_acc_glyco.cif",
        "fold_class": "alpha_beta",
        "note": "Track 4 Deep-Polar-DE step-3 intermediate (178 aa S4-S5, 126 aa binder)",
    },
}

TRACK4C_MPNN_CHPI_BIAS = "W:2.5,Y:2.0,D:0.6,E:0.4,N:0.6,Q:0.5,S:0.4,T:0.4"
STAGE1_MAX_TOKENS = 256
STAGE2_MAX_TOKENS = 512
SUSHI45_START_1BASED = 549
SUSHI45_END_1BASED = 726
SUSHI45_LOCAL_N624_1BASED = 51

HARD_GATES: dict[str, Any] = {
    "full_bare_cutoff_A": 3.0,
    "full_bare_clash_max": 0,
    "hyd_core_min_pct": 25.0,
    "stge_max_pct": 30.0,
    "n_buns_gly_oh_max": 1,
    "min_ch_pi_trp_tyr": 1,
    "ch_pi_min_dist_A": 3.4,
    "ch_pi_max_dist_A": 4.6,
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _resolve_existing(primary: Path, *fallbacks: Path) -> Path:
    for p in (primary, *fallbacks):
        if p.exists():
            return p
    return primary


def compute_w11_53_metrics(seq: str) -> dict[str, Any]:
    """Enforce W11-53 folding/hygiene gates: 0/0/0, HYD_core >= 25%, STGE <= 30%."""
    s = seq.strip().upper()
    n = max(1, len(s))
    n_cys = s.count("C")
    n_pro = s.count("P")
    n_seq = int(proposals.sequon_count(s))
    hygiene_ok = bool(s) and n_cys == 0 and n_pro == 0 and n_seq == 0 and "X" not in s
    hyd_core_pct = 100.0 * sum(1 for aa in s if aa in solubility.HYDROPHOBIC) / float(n)
    stge_pct = 100.0 * sum(1 for aa in s if aa in "STGE") / float(n)
    hyd_ok = hyd_core_pct >= HARD_GATES["hyd_core_min_pct"]
    stge_ok = stge_pct <= HARD_GATES["stge_max_pct"]
    return {
        "sequence": s,
        "binder_len": len(s),
        "hygiene_000": f"{n_cys}/{n_pro}/{n_seq}",
        "hygiene_ok": hygiene_ok,
        "hyd_core_pct": round(hyd_core_pct, 2),
        "stge_pct": round(stge_pct, 2),
        "hyd_core_ok": hyd_ok,
        "stge_ok": stge_ok,
        "w11_53_seq_pass": bool(hygiene_ok and hyd_ok and stge_ok),
    }


def load_apo_glycan_clusters(apo_glycan_dir: Path = DEFAULT_APO_GLYCAN_DIR) -> list[dict[str, Any]]:
    """Load aqueous apo_glycan_cluster_01..05.pdb + MD population weights cleanly."""
    if not apo_glycan_dir.exists():
        raise FileNotFoundError(f"apo_glycan directory not found: {apo_glycan_dir}")
    metrics_p = apo_glycan_dir / "apo_glycan_metrics.json"
    weights_by_id: dict[int, float] = {}
    rotamers_by_id: dict[int, str] = {}
    if metrics_p.exists():
        mdata = json.loads(metrics_p.read_text(encoding="utf-8"))
        for cl in mdata.get("clusters", []):
            cid = int(cl["cluster_id"])
            weights_by_id[cid] = float(cl.get("population_weight", 0.2))
            rotamers_by_id[cid] = str(cl.get("man_a16_rotamer", "gg"))

    clusters: list[dict[str, Any]] = []
    for cl_pdb in sorted(apo_glycan_dir.glob("apo_glycan_cluster_*.pdb")):
        stem_num = int(cl_pdb.stem.split("_")[-1])
        clusters.append(
            {
                "cluster_id": f"cluster_{stem_num:02d}",
                "cluster_num": stem_num,
                "pdb_path": cl_pdb,
                "population_weight": weights_by_id.get(stem_num, 0.2),
                "man_a16_rotamer": rotamers_by_id.get(stem_num, "gg"),
            }
        )
    if not clusters:
        raise FileNotFoundError(f"No apo_glycan_cluster_*.pdb files found in {apo_glycan_dir}")
    return clusters


def _canonicalize_glycan_chain(ch: structure.ChainAtoms, xyz_override: np.ndarray | None = None) -> structure.ChainAtoms:
    resnames = [GLYCAM_TO_CANONICAL_RESNAME.get(rn.upper(), rn.upper()) for rn in ch.resnames]
    atom_names = [
        GLYCAM_TO_CANONICAL_ATOM.get(str(an).strip().upper(), str(an).strip())
        for an in ch.atom_names
    ]
    return structure.ChainAtoms(
        chain_id=ch.chain_id,
        resnames=resnames,
        resids=list(ch.resids),
        atom_names=atom_names,
        elements=list(ch.elements),
        xyz=np.asarray(ch.xyz if xyz_override is None else xyz_override, dtype=np.float64),
        atom_res=np.asarray(ch.atom_res, dtype=np.int64),
    )


def _canonicalize_rosetta_sugar_input_pdb(src_pdb: Path, out_pdb: Path) -> Path:
    """Remap GLYCAM resnames + NAG atom names (`C2N/CME/O2N -> C7/C8/O7`) and `BMA -> MAN` for Rosetta `-include_sugars`."""
    gly_set = set(A3G3F_CHAINS)
    lines: list[str] = []
    for ln in src_pdb.read_text(encoding="utf-8").splitlines():
        if (ln.startswith("ATOM") or ln.startswith("HETATM")) and len(ln) >= 22:
            cid = ln[21]
            rn = ln[17:20].strip().upper()
            an = ln[12:16].strip().upper()
            if cid in gly_set:
                rn = GLYCAM_TO_CANONICAL_RESNAME.get(rn, rn)
                if rn == "BMA":
                    rn = "MAN"
                an = GLYCAM_TO_CANONICAL_ATOM.get(an, an)
                an_f = f" {an:<3s}" if len(an) < 4 else an[:4]
                ln = ln[:12] + an_f + ln[16] + f"{rn:>3s}" + ln[20:]
            elif rn == "BMA":
                ln = ln[:17] + "MAN" + ln[20:]
        lines.append(ln)
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_pdb


def _evaluate_graft_qc(
    cx: structure.ComplexCoords,
    *,
    full_bare_map: structure.FullBareStericMap | None = None,
) -> dict[str, Any]:
    """Evaluate Chain A/B clash, Chain A (non-N51)/glycan clash, N51:ND2-C:C1 bond, BB clearance, and FullBare."""
    ab_min_d = (
        float(np.min(np.linalg.norm(cx.target.xyz[:, None, :] - cx.binder.xyz[None, :, :], axis=-1)))
        if len(cx.target.xyz) > 0 and len(cx.binder.xyz) > 0
        else 99.9
    )
    ab_clash_free = ab_min_d >= 2.2

    g_xyz_all = (
        np.vstack([ch.xyz for ch in cx.glycan_chains.values()])
        if cx.glycan_chains
        else np.zeros((0, 3), dtype=np.float64)
    )
    bb_idx = [i for i, an in enumerate(cx.binder.atom_names) if an.strip() in ("N", "CA", "C", "O")]
    bb_xyz = cx.binder.xyz[bb_idx] if bb_idx else cx.binder.xyz
    min_bb_d = (
        float(np.min(np.linalg.norm(bb_xyz[:, None, :] - g_xyz_all[None, :, :], axis=-1)))
        if len(bb_xyz) > 0 and len(g_xyz_all) > 0
        else 99.9
    )

    a_non51_idx = [i for i, r in enumerate(cx.target.atom_res) if int(cx.target.resids[r]) != SUSHI45_LOCAL_N624_1BASED]
    a_non51_xyz = cx.target.xyz[a_non51_idx] if a_non51_idx else cx.target.xyz
    a_non51_gly_d = (
        float(np.min(np.linalg.norm(a_non51_xyz[:, None, :] - g_xyz_all[None, :, :], axis=-1)))
        if len(a_non51_xyz) > 0 and len(g_xyz_all) > 0
        else 99.9
    )
    a_gly_clash_free = a_non51_gly_d >= 2.2

    nd2_c1_d = 99.9
    n51_nd2 = cx.target._atom_coord(SUSHI45_LOCAL_N624_1BASED - 1, "ND2") if cx.target.n_res >= SUSHI45_LOCAL_N624_1BASED else None
    c_ch = cx.glycan_chains.get("C")
    if n51_nd2 is not None and c_ch is not None:
        c1_hits = [i for i, a in enumerate(c_ch.atom_names) if a.strip() == "C1"]
        if c1_hits:
            nd2_c1_d = float(np.linalg.norm(n51_nd2 - c_ch.xyz[c1_hits[0]]))
    glycosidic_bond_ok = nd2_c1_d < 2.0

    fb_clashes = 0
    if full_bare_map is not None:
        pred_rng: tuple[int, int] | None = (1, 66) if cx.target.n_res >= 66 else None
        fb_res = structure.compute_full_bare_steric_clashes(
            cx,
            full_bare_map,
            pred_s4_range=pred_rng,
            cutoff=HARD_GATES["full_bare_cutoff_A"],
            target_chain="A",
            binder_chain="B",
        )
        fb_clashes = int(fb_res["full_bare_clash_atoms"])
    full_bare_ok = fb_clashes == 0

    return {
        "min_bb_glycan_dist_A": round(min_bb_d, 3),
        "ab_min_dist_A": round(ab_min_d, 3),
        "a_non51_gly_min_dist_A": round(a_non51_gly_d, 3),
        "n51_nd2_c1_dist_A": round(nd2_c1_d, 3),
        "ab_clash_free": ab_clash_free,
        "a_gly_clash_free": a_gly_clash_free,
        "glycosidic_bond_ok": glycosidic_bond_ok,
        "full_bare_clash_3A": fb_clashes,
        "full_bare_ok": full_bare_ok,
        "graft_qc_pass": bool(ab_clash_free and a_gly_clash_free and glycosidic_bond_ok and full_bare_ok),
    }


def build_cluster_grafted_complex(
    scaffold_cif: Path,
    *,
    cluster_pdb: Path | None = None,
    full_bare_map: structure.FullBareStericMap | None = None,
    sushi4_align_res: int = 66,
) -> tuple[structure.ComplexCoords, dict[str, Any]]:
    """Load scaffold complex, optionally grafting solution-MD apo_glycan conformer via stem or Sushi 4 alignment."""
    cx = structure.load_structure(
        scaffold_cif, target_chain="A", binder_chain="B", glycan_chain_ids=A3G3F_CHAINS
    )
    if cluster_pdb is None:
        qc = _evaluate_graft_qc(cx, full_bare_map=full_bare_map)
        return cx, {
            "cluster_id": "native_bound",
            "align_mode": "native",
            "s4_align_rmsd_A": 0.0,
            **qc,
        }

    cl = structure.load_structure(cluster_pdb, target_chain="A", binder_chain="A")
    s4_ref = np.asarray(
        [cx.target._atom_coord(r, "CA") for r in range(min(int(sushi4_align_res), cx.target.n_res))],
        dtype=np.float64,
    )
    s4_mob = np.asarray(
        [cl.target._atom_coord(r, "CA") for r in range(min(len(s4_ref), cl.target.n_res))],
        dtype=np.float64,
    )
    if len(s4_ref) < 10 or len(s4_mob) != len(s4_ref):
        raise ValueError(f"Sushi 4 CA mismatch aligning {cluster_pdb} onto {scaffold_cif}")

    candidates_align: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    # Mode 1: Sushi 4 (1..66) CA alignment
    rot_s4, mc_s4, tc_s4 = structure.kabsch_align(s4_mob, s4_ref)
    candidates_align.append(("sushi4_ca", rot_s4, mc_s4, tc_s4))

    # Mode 2: Local N51 glycan-stem alignment (resids 48..54 CA + C:NAG, D:NAG, F:BMA matched on canonical atoms)
    if all(c in cx.glycan_chains and c in cl.all_chains for c in ("C", "D", "F")) and cx.target.n_res >= 54:
        stem_ref_pts = [cx.target._atom_coord(r, "CA") for r in range(47, 54)]
        stem_mob_pts = [cl.target._atom_coord(r, "CA") for r in range(47, 54)]
        for c in ("C", "D", "F"):
            ref_g = _canonicalize_glycan_chain(cx.glycan_chains[c])
            mob_g = _canonicalize_glycan_chain(cl.all_chains[c])
            ref_idx = {an.strip(): i for i, an in enumerate(ref_g.atom_names)}
            mob_idx = {an.strip(): i for i, an in enumerate(mob_g.atom_names)}
            for an in sorted(set(ref_idx) & set(mob_idx)):
                stem_ref_pts.append(ref_g.xyz[ref_idx[an]])
                stem_mob_pts.append(mob_g.xyz[mob_idx[an]])
        stem_ref = np.asarray(stem_ref_pts, dtype=np.float64)
        stem_mob = np.asarray(stem_mob_pts, dtype=np.float64)
        if len(stem_ref) == len(stem_mob) and len(stem_ref) >= 10:
            rot_st, mc_st, tc_st = structure.kabsch_align(stem_mob, stem_ref)
            candidates_align.append(("glycan_stem", rot_st, mc_st, tc_st))

    best_choice: tuple[tuple[Any, ...], str, float, structure.ComplexCoords, dict[str, Any]] | None = None
    for amode, rot, mc, tc in candidates_align:
        align_rmsd = float(np.sqrt(np.mean(np.sum(((s4_mob - mc) @ rot + tc - s4_ref) ** 2, axis=-1))))
        new_gly: dict[str, structure.ChainAtoms] = {}
        new_all: dict[str, structure.ChainAtoms] = {"A": cx.target, "B": cx.binder}
        for cid in A3G3F_CHAINS:
            if cid not in cl.all_chains:
                continue
            g_ch = cl.all_chains[cid]
            g_xyz = (g_ch.xyz - mc) @ rot + tc
            canon_g = _canonicalize_glycan_chain(g_ch, xyz_override=g_xyz)
            new_gly[cid] = canon_g
            new_all[cid] = canon_g
        grafted = structure.ComplexCoords(
            target=cx.target,
            binder=cx.binder,
            glycan_chains=new_gly,
            all_chains=new_all,
        )
        qc = _evaluate_graft_qc(grafted, full_bare_map=full_bare_map)
        rank = (
            int(qc["graft_qc_pass"]),
            int(qc["full_bare_ok"]),
            int(qc["ab_clash_free"]),
            int(qc["a_gly_clash_free"]),
            int(qc["glycosidic_bond_ok"]),
            float(qc["min_bb_glycan_dist_A"]),
        )
        if best_choice is None or rank > best_choice[0]:
            best_choice = (rank, amode, align_rmsd, grafted, qc)

    assert best_choice is not None
    _, amode, align_rmsd, grafted, qc = best_choice
    return grafted, {
        "cluster_id": cluster_pdb.stem,
        "align_mode": amode,
        "s4_align_rmsd_A": round(align_rmsd, 3),
        **qc,
    }


def identify_ch_pi_sugar_face_candidates(
    cx: structure.ComplexCoords,
    *,
    min_dist_A: float = 3.4,
    max_dist_A: float = 4.6,
    reach_min_A: float = 2.4,
    reach_max_A: float = 6.2,
    core_rasa_cutoff: float = 0.25,
    sushi4_anchor_cutoff_A: float = 4.5,
    hbond_protect_cutoff_A: float = 3.5,
) -> dict[str, Any]:
    """Identify sugar-facing Chain B positions (3.4-4.6 A nonpolar pyranose face) orthogonal to polar H-bonds."""
    b_ch = cx.binder
    t_ch = cx.target
    if b_ch.n_res == 0 or not cx.glycan_chains:
        return {"candidates": [], "polar_hbond_anchors": [], "sushi4_anchors": [], "core_protected": []}

    # Compute monomer rASA to protect buried hydrophobic core
    rads = np.asarray([solubility.VDW.get(str(e).upper(), 1.70) for e in b_ch.elements], dtype=np.float64)
    atom_areas = solubility.atom_sasa(b_ch.xyz, rads)
    core_protected: set[int] = set()
    for r_idx in range(b_ch.n_res):
        rid = int(b_ch.resids[r_idx])
        aa = AA3_TO_1.get(str(b_ch.resnames[r_idx]).upper(), "A")
        a_idx = b_ch._res_atom_indices[r_idx]
        rs = float(atom_areas[a_idx].sum()) / float(solubility.MAX_ASA.get(aa, 180.0)) if len(a_idx) else 0.0
        if rs < float(core_rasa_cutoff):
            core_protected.add(rid)

    # Protect Sushi 4 anchoring residues (<= 4.5 A to Sushi 4 target residues 1..66)
    s4_idx = [
        ai for r in range(min(66, t_ch.n_res)) for ai in t_ch._res_atom_indices[r]
    ]
    s4_xyz = t_ch.xyz[s4_idx] if s4_idx else t_ch.xyz
    sushi4_anchors: set[int] = set()
    if len(s4_xyz) > 0:
        d_bt = np.linalg.norm(b_ch.xyz[:, None, :] - s4_xyz[None, :, :], axis=-1)
        for r_idx in range(b_ch.n_res):
            if float(np.min(d_bt[b_ch._res_atom_indices[r_idx]])) <= float(sushi4_anchor_cutoff_A):
                sushi4_anchors.add(int(b_ch.resids[r_idx]))

    # Protect orthogonal polar H-bond donors/acceptors (sidechain N/O <= 3.5 A to sugar O/N)
    gly_polar_pts = [
        g_ch.xyz[i]
        for g_ch in cx.glycan_chains.values()
        for i, el in enumerate(g_ch.elements)
        if str(el).upper() in ("N", "O")
    ]
    gly_polar_xyz = np.asarray(gly_polar_pts, dtype=np.float64) if gly_polar_pts else np.zeros((0, 3))
    polar_hbond_anchors: set[int] = set()
    if len(gly_polar_xyz) > 0:
        for r_idx in range(b_ch.n_res):
            rid = int(b_ch.resids[r_idx])
            sc_polar = [
                b_ch.xyz[ai]
                for ai in b_ch._res_atom_indices[r_idx]
                if str(b_ch.elements[ai]).upper() in ("N", "O")
                and str(b_ch.atom_names[ai]).strip() not in ("N", "O")
            ]
            if sc_polar:
                d_hb = float(np.min(np.linalg.norm(np.asarray(sc_polar)[:, None, :] - gly_polar_xyz[None, :, :], axis=-1)))
                if d_hb <= float(hbond_protect_cutoff_A):
                    polar_hbond_anchors.add(rid)

    # Pyranose ring geometries for target non-root sugars (GAL L/M/N, FUC E, MAN G/H, NAG I/J/K)
    ring_geoms: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray]] = []
    for cid in TARGET_CHPI_GLYCAN_CHAINS:
        if cid not in cx.glycan_chains:
            continue
        g_ch = cx.glycan_chains[cid]
        r_idx = [i for i, an in enumerate(g_ch.atom_names) if an.strip() in structure.PYRANOSE_RING_ATOMS]
        r_pts = g_ch.xyz[r_idx] if len(r_idx) >= 4 else g_ch.xyz
        if len(r_pts) < 3:
            continue
        cent, norm = structure._ring_centroid_and_normal(r_pts)
        sugar_name = GLYCAM_TO_CANONICAL_RESNAME.get(g_ch.resnames[0].upper(), g_ch.resnames[0].upper())
        ring_geoms.append((cid, sugar_name, r_pts, cent, norm))

    candidates: list[dict[str, Any]] = []
    for r_idx in range(b_ch.n_res):
        rid = int(b_ch.resids[r_idx])
        aa = AA3_TO_1.get(str(b_ch.resnames[r_idx]).upper(), "X")
        if rid in core_protected or rid in polar_hbond_anchors:
            continue
        anchor_pt = b_ch._atom_coord(r_idx, "CB")
        if anchor_pt is None:
            anchor_pt = b_ch._atom_coord(r_idx, "CA")
        if anchor_pt is None:
            continue
        # Use sidechain heavy centroid if available for distance measurement, else CB/CA
        sc_idx = [
            ai for ai in b_ch._res_atom_indices[r_idx]
            if str(b_ch.atom_names[ai]).strip() not in ("N", "CA", "C", "O")
        ]
        res_xyz = b_ch.xyz[sc_idx] if sc_idx else b_ch.xyz[b_ch._res_atom_indices[r_idx]]
        probe_cent = np.mean(res_xyz, axis=0)

        best_hit: dict[str, Any] | None = None
        for cid, sname, r_pts, cent, norm in ring_geoms:
            min_d = float(np.min(np.linalg.norm(res_xyz[:, None, :] - r_pts[None, :, :], axis=-1)))
            cb_d = float(np.linalg.norm(anchor_pt - cent))
            # Check direct 3.4-4.6 A contact OR CB/sidechain projection reach into 3.4-4.6 A face
            in_band = (float(min_dist_A) <= min_d <= float(max_dist_A)) or (float(reach_min_A) <= cb_d <= float(reach_max_A))
            if not in_band:
                continue
            vec = probe_cent - cent
            vn = float(np.linalg.norm(vec))
            face_align = abs(float(np.dot(vec / vn, norm))) if vn > 1e-6 else 0.0
            # Priority score: high pyranose-face axial alignment + closeness to 4.0 A + terminal GAL/FUC bonus
            term_bonus = 0.25 if cid in ("L", "M", "N", "E") else 0.0
            dist_score = max(0.0, 1.0 - abs(cb_d - 4.8) / 3.0)
            score = face_align + 0.5 * dist_score + term_bonus
            if best_hit is None or score > best_hit["face_score"]:
                best_hit = {
                    "resid": rid,
                    "cur_aa": aa,
                    "is_existing_wy": aa in ("W", "Y"),
                    "is_sushi4_anchor": rid in sushi4_anchors,
                    "target_sugar_chain": cid,
                    "target_sugar_name": sname,
                    "min_ring_dist_A": round(min_d, 2),
                    "cb_ring_dist_A": round(cb_d, 2),
                    "face_alignment": round(face_align, 3),
                    "face_score": round(score, 3),
                }
        if best_hit is not None and best_hit["face_alignment"] >= 0.35:
            candidates.append(best_hit)

    candidates.sort(key=lambda r: (-int(r["is_existing_wy"]), int(r["is_sushi4_anchor"]), -r["face_score"]))
    return {
        "candidates": candidates,
        "polar_hbond_anchors": sorted(polar_hbond_anchors),
        "sushi4_anchors": sorted(sushi4_anchors),
        "core_protected": sorted(core_protected),
    }


def _thread_sequence_on_complex_pdb(cx: structure.ComplexCoords, binder_seq: str, out_pdb: Path) -> Path:
    """Write canonical complex PDB threading `binder_seq` backbone onto Chain B for Rosetta/scoring."""
    b_ch = cx.binder
    if len(binder_seq) != b_ch.n_res:
        raise ValueError(f"Binder seq len {len(binder_seq)} != struct residues {b_ch.n_res}")
    lines: list[str] = []
    aid = 1
    # Target Chain A
    t_ch = cx.target
    for ai in range(len(t_ch.xyz)):
        r_idx = int(t_ch.atom_res[ai])
        rn = str(t_ch.resnames[r_idx]).upper()[:3]
        rid = int(t_ch.resids[r_idx])
        an = str(t_ch.atom_names[ai]).strip()
        an_f = f" {an:<3s}" if len(an) < 4 else an[:4]
        el = str(t_ch.elements[ai]).upper()[:2]
        x, y, z = t_ch.xyz[ai]
        lines.append(f"ATOM  {aid:5d} {an_f} {rn:>3s} A{rid:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 50.00          {el:>2s}")
        aid += 1
    lines.append("TER")
    # Binder Chain B (keep sidechains if AA unchanged, else backbone N/CA/C/O/CB for Rosetta FastDesign repacking)
    for r_idx in range(b_ch.n_res):
        rid = int(b_ch.resids[r_idx])
        old_rn = str(b_ch.resnames[r_idx]).upper()
        new_aa = binder_seq[r_idx]
        new_rn = t4b.AA1_TO_3[new_aa]
        keep_all = new_rn == old_rn
        for ai in b_ch._res_atom_indices[r_idx]:
            an = str(b_ch.atom_names[ai]).strip()
            if not keep_all and an not in ("N", "CA", "C", "O", "CB"):
                continue
            an_f = f" {an:<3s}" if len(an) < 4 else an[:4]
            el = str(b_ch.elements[ai]).upper()[:2]
            x, y, z = b_ch.xyz[ai]
            lines.append(f"ATOM  {aid:5d} {an_f} {new_rn:>3s} B{rid:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 50.00          {el:>2s}")
            aid += 1
    lines.append("TER")
    # Canonicalized glycans C..N
    for cid in A3G3F_CHAINS:
        if cid not in cx.glycan_chains:
            continue
        g_ch = _canonicalize_glycan_chain(cx.glycan_chains[cid])
        for ai in range(len(g_ch.xyz)):
            r_idx = int(g_ch.atom_res[ai])
            rn = str(g_ch.resnames[r_idx]).upper()[:3]
            rid = int(g_ch.resids[r_idx])
            an = str(g_ch.atom_names[ai]).strip()
            an_f = f" {an:<3s}" if len(an) < 4 else an[:4]
            el = str(g_ch.elements[ai]).upper()[:2]
            x, y, z = g_ch.xyz[ai]
            lines.append(f"HETATM{aid:5d} {an_f} {rn:>3s} {cid}{rid:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 50.00          {el:>2s}")
            aid += 1
        lines.append("TER")
    lines.append("END")
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_pdb


def seed_ch_pi_wy_variants(
    cx: structure.ComplexCoords,
    face_info: Mapping[str, Any],
    *,
    scaffold_id: str,
    cluster_id: str,
    max_variants: int = 4,
) -> list[dict[str, Any]]:
    """Generate clean CH-pi Trp/Tyr seeded variants on top nonpolar sugar-face slots preserving W11-53."""
    wt_seq = "".join(AA3_TO_1.get(str(r).upper(), "X") for r in cx.binder.resnames)
    cands = [c for c in face_info.get("candidates", []) if not c.get("is_sushi4_anchor")]
    if not cands:
        cands = list(face_info.get("candidates", []))
    if not cands:
        return []

    non_wy = [c for c in cands if not c["is_existing_wy"]]
    wy_slots = [c for c in cands if c["is_existing_wy"]]
    top_slots = (non_wy + wy_slots)[:3]

    variants: list[dict[str, Any]] = []
    seen_seqs: set[str] = set()

    # Variant proposals: 1-site Trp, 1-site Tyr, 2-site Trp+Tyr across distinct sugar faces
    recipes: list[tuple[str, dict[int, str]]] = []
    if top_slots:
        p0 = int(top_slots[0]["resid"])
        recipes.append((f"{scaffold_id}_{cluster_id}_trp_{p0}", {p0: "W"}))
        recipes.append((f"{scaffold_id}_{cluster_id}_tyr_{p0}", {p0: "Y"}))
    if len(top_slots) >= 2:
        p0, p1 = int(top_slots[0]["resid"]), int(top_slots[1]["resid"])
        recipes.append((f"{scaffold_id}_{cluster_id}_wy_{p0}_{p1}", {p0: "W", p1: "Y"}))
        recipes.append((f"{scaffold_id}_{cluster_id}_yw_{p0}_{p1}", {p0: "Y", p1: "W"}))
    if wy_slots and non_wy:
        p0, p1 = int(wy_slots[0]["resid"]), int(non_wy[0]["resid"])
        recipes.append((f"{scaffold_id}_{cluster_id}_keep_{p0}_seed_{p1}w", {p1: "W"}))

    for did, mut_map in recipes:
        chars = list(wt_seq)
        muts: list[str] = []
        for pos1, new_aa in sorted(mut_map.items()):
            old_aa = chars[pos1 - 1]
            chars[pos1 - 1] = new_aa
            if old_aa != new_aa:
                muts.append(f"{old_aa}{pos1}{new_aa}")
        seq = "".join(chars)
        if seq in seen_seqs:
            continue
        w11_53 = compute_w11_53_metrics(seq)
        if not w11_53["w11_53_seq_pass"]:
            continue
        seen_seqs.add(seq)
        seeded_pos = sorted({int(p) for p in mut_map} | {int(c["resid"]) for c in wy_slots[:2]})
        variants.append(
            {
                "design_id": did,
                "scaffold_id": scaffold_id,
                "cluster_id": cluster_id,
                "mutations": muts,
                "ch_pi_seeded_resids": seeded_pos,
                **w11_53,
            }
        )
        if len(variants) >= int(max_variants):
            break
    return variants


def filter_mpnn_chpi_candidates(
    mpnn_recs: Sequence[Mapping[str, Any]],
    *,
    pocket_resids: Sequence[int],
) -> list[dict[str, Any]]:
    """Keep only W11-53-clean LigandMPNN sequences containing >= 1 W/Y at seeded sugar-face pocket positions."""
    pocket_set = sorted({int(r) for r in pocket_resids})
    kept: list[dict[str, Any]] = []
    for rec in mpnn_recs:
        seq = str(rec["sequence"]).strip().upper()
        if not compute_w11_53_metrics(seq)["w11_53_seq_pass"]:
            continue
        pocket_wy = [p for p in pocket_set if 1 <= p <= len(seq) and seq[p - 1] in ("W", "Y")]
        if not pocket_wy:
            continue
        kept.append({**dict(rec), "sequence": seq, "pocket_wy_resids": pocket_wy})
    return kept


def build_track4c_ligandmpnn_cmd(
    *,
    mpnn_py: Path | str = t4b.DEFAULT_MPNN_PY,
    mpnn_dir: Path | str = t4b.DEFAULT_MPNN_DIR,
    pdb_path: Path | str,
    out_folder: Path | str,
    fixed_positions_1based: Sequence[int],
    bias_aa: str = TRACK4C_MPNN_CHPI_BIAS,
    lig_ckpt: Path | str = t4b.DEFAULT_LIG_MPNN_CKPT,
    sc_ckpt: Path | str = t4b.DEFAULT_SC_MPNN_CKPT,
    seed: int = 20261401,
    n_samples: int = 8,
    temperature: float = 0.18,
) -> list[str]:
    """Build LigandMPNN command explicitly biasing Trp/Tyr (`--bias_AA W:2.5,Y:2.0,...`) with 0 Cys/Pro."""
    fixed_str = " ".join(f"B{int(p)}" for p in sorted(set(int(x) for x in fixed_positions_1based)))
    n_batches = max(1, (int(n_samples) + 3) // 4)
    bs = min(4, int(n_samples))
    cmd = [
        str(mpnn_py),
        str(Path(mpnn_dir) / "run.py"),
        "--model_type", "ligand_mpnn",
        "--checkpoint_ligand_mpnn", str(lig_ckpt),
        "--ligand_mpnn_use_atom_context", "1",
        "--ligand_mpnn_use_side_chain_context", "1",
        "--pack_side_chains", "1",
        "--checkpoint_path_sc", str(sc_ckpt),
        "--number_of_packs_per_design", "1",
        "--pack_with_ligand_context", "1",
        "--pdb_path", str(pdb_path),
        "--out_folder", str(out_folder),
        "--chains_to_design", "B",
        "--omit_AA", "CP",
        "--bias_AA", str(bias_aa),
        "--number_of_batches", str(n_batches),
        "--batch_size", str(bs),
        "--temperature", str(float(temperature)),
        "--seed", str(int(seed)),
    ]
    if fixed_str:
        cmd.extend(["--fixed_residues", fixed_str])
    return cmd


def build_track4c_hbnet_fastdesign_xml(
    *,
    glycan_chains: Sequence[str] = A3G3F_CHAINS,
    ch_pi_seeded_resids: Sequence[int] = (),
    shell_dist_A: float = 8.0,
    min_network_size: int = 3,
    max_network_size: int = 8,
    total_mc_runs: int = 500,
) -> str:
    """Build Rosetta 2021.16 `-include_sugars` HBNet + FastDesign XML locking W/Y CH-pi seeds during polar design."""
    gly_str = ",".join(glycan_chains)
    chpi_pdb_ids = ",".join(f"{int(r)}B" for r in sorted(set(int(x) for x in ch_pi_seeded_resids)))
    if chpi_pdb_ids:
        chpi_selector = f'    <Index name="chpi_wy_lock" resnums="{chpi_pdb_ids}"/>\n'
        chpi_task = (
            '    <OperateOnResidueSubset name="repack_chpi_wy" selector="chpi_wy_lock">\n'
            '      <RestrictToRepackingRLT/>\n'
            '    </OperateOnResidueSubset>\n'
        )
        hb_tasks = "lock_rest,repack_glycans,repack_chpi_wy,no_cys_pro"
    else:
        chpi_selector = ""
        chpi_task = ""
        hb_tasks = "lock_rest,repack_glycans,no_cys_pro"

    return f"""<ROSETTASCRIPTS>
  <SCOREFXNS>
    <ScoreFunction name="sf_gly" weights="ref2015">
      <Reweight scoretype="hbond_sc" weight="1.5"/>
      <Reweight scoretype="hbond_bb_sc" weight="1.5"/>
      <Reweight scoretype="fa_elec" weight="1.2"/>
    </ScoreFunction>
  </SCOREFXNS>
  <RESIDUE_SELECTORS>
    <Chain name="chain_b" chains="B"/>
    <Chain name="glycans" chains="{gly_str}"/>
    <Neighborhood name="gly_shell_8A" selector="glycans" distance="{float(shell_dist_A):.1f}"/>
    <And name="pocket_b" selectors="chain_b,gly_shell_8A"/>
{chpi_selector}    <Not name="not_pocket_not_gly">
      <Or selectors="pocket_b,glycans"/>
    </Not>
  </RESIDUE_SELECTORS>
  <TASKOPERATIONS>
    <OperateOnResidueSubset name="lock_rest" selector="not_pocket_not_gly">
      <PreventRepackingRLT/>
    </OperateOnResidueSubset>
    <OperateOnResidueSubset name="repack_glycans" selector="glycans">
      <RestrictToRepackingRLT/>
    </OperateOnResidueSubset>
{chpi_task}    <RestrictAbsentCanonicalAAS name="no_cys_pro" keep_aas="ADEFGHIKLMNQRSTVWY"/>
  </TASKOPERATIONS>
  <MOVE_MAP_FACTORIES>
    <MoveMapFactory name="mm_pocket" bb="false" chi="false" jumps="false">
      <Backbone residue_selector="pocket_b" enable="true"/>
      <Chi residue_selector="pocket_b" enable="true"/>
      <Chi residue_selector="glycans" enable="true"/>
    </MoveMapFactory>
  </MOVE_MAP_FACTORIES>
  <MOVERS>
    <HBNet name="hbnet" scorefxn="sf_gly" start_selector="pocket_b" hb_threshold="-0.4" min_network_size="{int(min_network_size)}" max_network_size="{int(max_network_size)}" max_unsat_Hpol="1" no_heavy_unsats_allowed="false" monte_carlo="true" total_num_mc_runs="{int(total_mc_runs)}" max_mc_nets="5" allow_no_hbnets="true" write_network_pdbs="false" write_cst_files="false" task_operations="{hb_tasks}"/>
    <FastDesign name="fdesign" scorefxn="sf_gly" disable_design="false" task_operations="{hb_tasks}" movemap_factory="mm_pocket" repeats="1"/>
  </MOVERS>
  <FILTERS>
    <BuriedUnsatHbonds name="buns_gly" scorefxn="sf_gly" residue_selector="glycans" cutoff="20" report_bb_heavy_atom_unsats="false" report_sc_heavy_atom_unsats="true" use_reporter_behavior="true" confidence="0"/>
  </FILTERS>
  <PROTOCOLS>
    <Add mover="hbnet"/>
    <Add mover="fdesign"/>
    <Add filter="buns_gly"/>
  </PROTOCOLS>
</ROSETTASCRIPTS>
"""


def score_track4c_candidate(
    struct_path: Path,
    *,
    full_bare_map: structure.FullBareStericMap | None = None,
    rosetta_score_bin: Path | None = None,
    scorer_fn: Any = None,
    rosetta_ok: bool = True,
) -> dict[str, Any]:
    """Score Track 4C candidate against FullBare==0, HYD_core>=25%, STGE<=30%, n_buns_gly_oh<=1, ch_pi>=1."""
    cx = structure.load_structure(
        struct_path, target_chain="A", binder_chain="B", glycan_chain_ids=A3G3F_CHAINS
    )
    b_seq = "".join(AA3_TO_1.get(str(r).upper(), "X") for r in cx.binder.resnames)
    w11_53 = compute_w11_53_metrics(b_seq)
    buns = polar_energy.count_buns_gly_oh(cx, glycan_chains=A3G3F_CHAINS)
    ch_pi_strict = int(
        structure.count_ch_pi_contacts(
            cx,
            dist_cutoff=HARD_GATES["ch_pi_max_dist_A"],
            min_dist=HARD_GATES["ch_pi_min_dist_A"],
            trp_tyr_only=True,
        )
    )
    ch_pi_5a = int(
        structure.count_ch_pi_contacts(
            cx,
            dist_cutoff=5.0,
            min_dist=0.0,
            trp_tyr_only=True,
        )
    )
    bsa_prot = polar_energy.compute_binder_target_bsa(cx)

    fb_clashes = 0
    fb_min_dist = 99.9
    if full_bare_map is not None:
        t_rids = sorted({int(r) for r in cx.target.resids})
        pred_rng: tuple[int, int] | None = (1, 66) if len(t_rids) >= 66 else None
        fb_res = structure.compute_full_bare_steric_clashes(
            cx,
            full_bare_map,
            pred_s4_range=pred_rng,
            cutoff=HARD_GATES["full_bare_cutoff_A"],
            target_chain="A",
            binder_chain="B",
        )
        fb_clashes = int(fb_res["full_bare_clash_atoms"])
        fb_min_dist = round(float(fb_res["full_bare_min_dist"]), 2)

    polar_res: dict[str, Any] = {}
    if scorer_fn is not None or (rosetta_score_bin is not None and rosetta_score_bin.exists()):
        polar_res = polar_energy.compute_glycan_polar_interface_energy(
            cx,
            glycan_chains=A3G3F_CHAINS,
            rosetta_bin=rosetta_score_bin or t4b.DEFAULT_ROSETTA_SCORE_BIN,
            scorer_fn=scorer_fn,
        )

    buns_ok = int(buns["n_buns_gly_oh"]) <= HARD_GATES["n_buns_gly_oh_max"]
    ch_pi_ok = ch_pi_strict >= HARD_GATES["min_ch_pi_trp_tyr"]
    full_bare_ok = fb_clashes <= HARD_GATES["full_bare_clash_max"]
    hard_pass = bool(
        bool(rosetta_ok)
        and w11_53["w11_53_seq_pass"]
        and buns_ok
        and ch_pi_ok
        and full_bare_ok
    )

    return {
        **w11_53,
        "rosetta_ok": bool(rosetta_ok),
        "n_buns_gly_oh": int(buns["n_buns_gly_oh"]),
        "buns_ok": buns_ok,
        "ch_pi_trp_tyr": ch_pi_strict,
        "ch_pi_trp_tyr_5A": ch_pi_5a,
        "ch_pi_ok": ch_pi_ok,
        "full_bare_clash_3A": fb_clashes,
        "full_bare_min_dist_A": fb_min_dist,
        "full_bare_ok": full_bare_ok,
        "bsa_prot_A2": float(bsa_prot),
        "delta_e_polar_gly": polar_res.get("delta_e_polar_gly"),
        "fa_rep_if_gly": polar_res.get("fa_rep_if_gly"),
        "hard_pass": hard_pass,
    }


def _load_s4s5_8ser_target_and_assert(
    *,
    s4s5_fasta: Path = DEFAULT_S4S5_8SER_FASTA,
    s4s5_msa_json: Path = DEFAULT_S4S5_8SER_MSA_JSON,
    full_bare_cif: Path | None = None,
) -> tuple[str, tuple[str, str, list[Any]], dict[str, Any]]:
    fb = full_bare_cif if full_bare_cif is not None else _resolve_existing(
        DEFAULT_LOCAL_FULL_BARE_CIF, DEFAULT_WORK_FULL_BARE_CIF
    )
    preflight = structure.assert_target_cut_scar_clean(
        target_fasta=s4s5_fasta,
        full_bare_cif=fb,
        crop_range=(SUSHI45_START_1BASED, SUSHI45_END_1BASED),
        target_msa_json=s4s5_msa_json,
        glycan_site_residue=SUSHI45_LOCAL_N624_1BASED,
        glycoform="A3G3F",
    )
    seq_lines = [
        ln.strip() for ln in s4s5_fasta.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith(">")
    ]
    s4s5_seq = "".join(seq_lines).upper()
    msa_payload = json.loads(s4s5_msa_json.read_text(encoding="utf-8"))
    prot = msa_payload["sequences"][0]["protein"] if "sequences" in msa_payload else msa_payload
    unpaired = str(prot.get("unpairedMsa") or "")
    return s4s5_seq, (unpaired, "", []), preflight


def emit_two_stage_colab_l4_bundle(
    candidates: Sequence[Mapping[str, Any]],
    *,
    out_dir: Path,
    s4s5_fasta: Path = DEFAULT_S4S5_8SER_FASTA,
    s4s5_msa_json: Path = DEFAULT_S4S5_8SER_MSA_JSON,
    full_bare_cif: Path | None = None,
    seed: int = 101,
) -> dict[str, Any]:
    """Emit Two-Stage Colab AF3 bundle: Stage 1 (apo + 2x homodimer <= 256 tok) & Stage 2 (S4-S5 8x SER <= 512 tok)."""
    s4s5_seq, s4s5_msa, cut_scar_rep = _load_s4s5_8ser_target_and_assert(
        s4s5_fasta=s4s5_fasta, s4s5_msa_json=s4s5_msa_json, full_bare_cif=full_bare_cif
    )

    stage1_dir = out_dir / "colab_l4_stage1_apo_hd"
    stage2_dir = out_dir / "colab_l4_stage2_s4s5"
    for d in (stage1_dir, stage2_dir):
        d.mkdir(parents=True, exist_ok=True)
        for stale in d.glob("*.json"):
            stale.unlink()

    stage1_jobs: list[dict[str, Any]] = []
    stage2_jobs: list[dict[str, Any]] = []
    for cand in candidates:
        did = str(cand["design_id"]).lower()
        b_seq = str(cand["sequence"]).strip().upper()
        w11_53 = compute_w11_53_metrics(b_seq)
        if not w11_53["w11_53_seq_pass"]:
            raise ValueError(f"Track 4C candidate {did} failed W11-53 sequence pre-gate: {w11_53}")

        b_msa = (f">B\n{b_seq}\n", "", [])
        # Stage 1 (W11-53): apo + 2x homodimer (<= 256 tokens)
        for is_hd, arm_tag in ((False, "apo"), (True, "2xhd")):
            pl1 = b1.build_batch1_af3_json(
                name=f"{did}_{arm_tag}_s{int(seed)}",
                target_seq=None,
                target_msa_fields=None,
                binder_seq=b_seq,
                binder_msa_fields=b_msa,
                homodimer=is_hd,
                seed=int(seed),
            )
            tok1 = sum(len(e["protein"]["sequence"]) for e in pl1["sequences"] if "protein" in e)
            if tok1 > STAGE1_MAX_TOKENS:
                raise ValueError(f"Stage 1 {pl1['name']} exceeds {STAGE1_MAX_TOKENS} tokens: {tok1}")
            jp1 = stage1_dir / f"{pl1['name']}.json"
            jp1.write_text(json.dumps(pl1, indent=2) + "\n", encoding="utf-8")
            stage1_jobs.append({"design_id": did, "mode": arm_tag, "tokens": tok1, "json": str(jp1)})

        # Stage 2 (W11-52): Sushi 4-5 (8x SER) glyco vs bare (<= 512 tokens)
        for inc_gly, arm_tag in ((True, "s4s5_8ser_glyco"), (False, "s4s5_8ser_bare")):
            pl2 = b1.build_batch1_af3_json(
                name=f"{did}_{arm_tag}_s{int(seed)}",
                target_seq=s4s5_seq,
                target_msa_fields=s4s5_msa,
                binder_seq=b_seq,
                binder_msa_fields=b_msa,
                glycan_anchors_1based=(SUSHI45_LOCAL_N624_1BASED,) if inc_gly else (),
                seed=int(seed),
            )
            tok2 = len(s4s5_seq) + len(b_seq) + (t4b.A3G3F_TOKEN_COUNT if inc_gly else 0)
            if tok2 > STAGE2_MAX_TOKENS:
                raise ValueError(f"Stage 2 {pl2['name']} exceeds {STAGE2_MAX_TOKENS} tokens: {tok2}")
            jp2 = stage2_dir / f"{pl2['name']}.json"
            jp2.write_text(json.dumps(pl2, indent=2) + "\n", encoding="utf-8")
            stage2_jobs.append({"design_id": did, "mode": arm_tag, "tokens": tok2, "json": str(jp2)})

    manifest = {
        "stage1_dir": str(stage1_dir),
        "stage2_dir": str(stage2_dir),
        "n_candidates": len(candidates),
        "n_stage1_jsons": len(stage1_jobs),
        "n_stage2_jsons": len(stage2_jobs),
        "cut_scar_preflight": cut_scar_rep,
        "stage1_jobs": stage1_jobs,
        "stage2_jobs": stage2_jobs,
    }
    (out_dir / "track4c_colab_jobs.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def run_dry_check(args: argparse.Namespace) -> dict[str, Any]:
    """Zero-GPU preflight auditing apo_glycan clusters, W/Y CH-pi pockets, Rosetta XML, W11-53, and W11-52."""
    clusters = load_apo_glycan_clusters(args.apo_glycan_dir)
    fb_cif = args.full_bare_cif if args.full_bare_cif.exists() else _resolve_existing(
        DEFAULT_LOCAL_FULL_BARE_CIF, DEFAULT_WORK_FULL_BARE_CIF
    )
    _, _, cut_scar_rep = _load_s4s5_8ser_target_and_assert(
        s4s5_fasta=args.s4s5_fasta, s4s5_msa_json=args.s4s5_msa_json, full_bare_cif=fb_cif
    )
    smap = structure.load_full_bare_steric_map(fb_cif, s4_range=(549, 614), exclude_ranges=((549, 726),))

    scaffold_reports: list[dict[str, Any]] = []
    sample_variants: list[dict[str, Any]] = []
    xml_sample = build_track4c_hbnet_fastdesign_xml(ch_pi_seeded_resids=[38, 63])
    assert "<HBNet" in xml_sample and "<FastDesign" in xml_sample and 'name="chpi_wy_lock"' in xml_sample

    for sid, smeta in TRACK4C_SCAFFOLDS.items():
        scif = Path(smeta["cif_path"])
        cx_nat, _ = build_cluster_grafted_complex(scif, cluster_pdb=None, full_bare_map=smap)
        b_seq_nat = "".join(AA3_TO_1.get(str(r).upper(), "X") for r in cx_nat.binder.resnames)
        w11_53_nat = compute_w11_53_metrics(b_seq_nat)
        face_nat = identify_ch_pi_sugar_face_candidates(cx_nat)
        vars_nat = seed_ch_pi_wy_variants(cx_nat, face_nat, scaffold_id=sid, cluster_id="native", max_variants=2)
        sample_variants.extend(vars_nat)

        cl_hits: list[dict[str, Any]] = []
        for cl in clusters:
            cx_cl, cl_meta = build_cluster_grafted_complex(
                scif, cluster_pdb=Path(cl["pdb_path"]), full_bare_map=smap
            )
            face_cl = identify_ch_pi_sugar_face_candidates(cx_cl)
            cl_hits.append(
                {
                    "cluster_id": cl["cluster_id"],
                    "population_weight": cl["population_weight"],
                    "align_mode": cl_meta["align_mode"],
                    "s4_align_rmsd_A": cl_meta["s4_align_rmsd_A"],
                    "min_bb_glycan_dist_A": cl_meta["min_bb_glycan_dist_A"],
                    "n51_nd2_c1_dist_A": cl_meta["n51_nd2_c1_dist_A"],
                    "ab_clash_free": cl_meta["ab_clash_free"],
                    "a_gly_clash_free": cl_meta["a_gly_clash_free"],
                    "graft_qc_pass": cl_meta["graft_qc_pass"],
                    "n_ch_pi_face_slots": len(face_cl["candidates"]),
                    "top_slots": [
                        f"{c['cur_aa']}{c['resid']}->{c['target_sugar_chain']}({c['target_sugar_name']})"
                        for c in face_cl["candidates"][:3]
                    ],
                }
            )
            if len(sample_variants) < 8 and cl_meta["graft_qc_pass"] and cl_meta["min_bb_glycan_dist_A"] >= 1.5:
                vars_cl = seed_ch_pi_wy_variants(
                    cx_cl, face_cl, scaffold_id=sid, cluster_id=cl["cluster_id"], max_variants=1
                )
                sample_variants.extend(vars_cl)

        scaffold_reports.append(
            {
                "scaffold_id": sid,
                "fold_class": smeta["fold_class"],
                "w11_53_native": w11_53_nat,
                "native_ch_pi_face_slots": len(face_nat["candidates"]),
                "polar_hbond_anchors": face_nat["polar_hbond_anchors"],
                "sushi4_anchors": face_nat["sushi4_anchors"],
                "clusters": cl_hits,
            }
        )

    assert all(v["w11_53_seq_pass"] for v in sample_variants)
    mpnn_preview = build_track4c_ligandmpnn_cmd(
        mpnn_py=args.mpnn_py,
        mpnn_dir=args.mpnn_dir,
        pdb_path=Path("/tmp/track4c_seed.pdb"),
        out_folder=Path("/tmp/track4c_mpnn"),
        fixed_positions_1based=[1, 2, 3],
    )
    return {
        "status": "WAVE13_TRACK4C_CHPI_HBNET_DRY_CHECK_PASS",
        "n_clusters": len(clusters),
        "n_scaffolds": len(scaffold_reports),
        "n_seeded_wy_variants_preview": len(sample_variants),
        "rosetta_xml_chpi_lock_verified": True,
        "rosetta_scripts_bin_present": args.rosetta_scripts_bin.exists(),
        "cut_scar_preflight": cut_scar_rep,
        "hard_gates": HARD_GATES,
        "ligandmpnn_bias_aa": TRACK4C_MPNN_CHPI_BIAS,
        "ligandmpnn_cmd_preview": " ".join(mpnn_preview),
        "scaffolds": scaffold_reports,
    }


def _rosetta_worker_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Single-thread CPU-only environment preventing OpenMP oversubscription across 160 Rosetta workers."""
    env = dict(os.environ if base_env is None else base_env)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    return env


def _run_rosetta_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Execute one CPU-only Rosetta -include_sugars HBNet + FastDesign job and score output."""
    env = _rosetta_worker_env()
    out_dir = Path(task["ros_out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    in_ros = out_dir / "input_ros.pdb"
    _canonicalize_rosetta_sugar_input_pdb(Path(task["seed_pdb"]), in_ros)
    xml_p = out_dir / "track4c_hbnet_fd.xml"
    xml_p.write_text(
        build_track4c_hbnet_fastdesign_xml(ch_pi_seeded_resids=task["ch_pi_seeded_resids"]),
        encoding="utf-8",
    )
    cmd = t4b.build_rosetta_hbnet_fastdesign_cmd(
        rosetta_scripts_bin=task["rosetta_scripts_bin"],
        rosetta_db=task["rosetta_db"],
        in_pdb=in_ros,
        xml_path=xml_p,
        out_dir=out_dir,
    )
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    raw_pdbs = sorted(out_dir.glob("input_ros_*.pdb"))
    rosetta_ok = proc.returncode == 0 and len(raw_pdbs) > 0
    eval_pdb = Path(task["seed_pdb"])
    if raw_pdbs:
        eval_pdb = out_dir / f"{task['design_id']}_relaxed.pdb"
        t4b.clean_rosetta_sugar_output_pdb(raw_pdbs[0], eval_pdb)

    scored = score_track4c_candidate(
        eval_pdb,
        full_bare_map=task["full_bare_map"],
        rosetta_score_bin=task["rosetta_score_bin"],
        rosetta_ok=rosetta_ok,
    )
    return {
        "design_id": task["design_id"],
        "scaffold_id": task["scaffold_id"],
        "cluster_id": task["cluster_id"],
        "ch_pi_seeded_resids": task["ch_pi_seeded_resids"],
        "eval_pdb": str(eval_pdb),
        **scored,
    }


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Track 4C CH-pi seeding + optional LigandMPNN + parallel CPU Rosetta HBNet/FastDesign + Colab bundles."""
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done_f = out_dir / ".done_wave13_track4c"
    if done_f.exists() and not args.force:
        return json.loads((out_dir / "track4c_summary.json").read_text(encoding="utf-8"))

    clusters = load_apo_glycan_clusters(args.apo_glycan_dir)
    fb_cif = args.full_bare_cif if args.full_bare_cif.exists() else _resolve_existing(
        DEFAULT_LOCAL_FULL_BARE_CIF, DEFAULT_WORK_FULL_BARE_CIF
    )
    smap = structure.load_full_bare_steric_map(fb_cif, s4_range=(549, 614), exclude_ranges=((549, 726),))

    seed_tasks: list[dict[str, Any]] = []
    mpnn_tasks: list[tuple[dict[str, Any], list[str], Path]] = []

    for sid, smeta in TRACK4C_SCAFFOLDS.items():
        scif = Path(smeta["cif_path"])
        conformers: list[tuple[str, Path | None]] = [("native", None)]
        conformers.extend((cl["cluster_id"], Path(cl["pdb_path"])) for cl in clusters)

        for cl_tag, cl_pdb in conformers:
            cx, cl_meta = build_cluster_grafted_complex(
                scif, cluster_pdb=cl_pdb, full_bare_map=smap
            )
            if not cl_meta["graft_qc_pass"] or cl_meta["min_bb_glycan_dist_A"] < 1.5:
                continue
            face_info = identify_ch_pi_sugar_face_candidates(cx)
            if not face_info["candidates"]:
                continue

            wt_seq = "".join(AA3_TO_1.get(str(r).upper(), "X") for r in cx.binder.resnames)
            seed_vars = seed_ch_pi_wy_variants(cx, face_info, scaffold_id=sid, cluster_id=cl_tag, max_variants=2)
            for sv in seed_vars:
                spdb = out_dir / "seeds" / f"{sv['design_id']}.pdb"
                _thread_sequence_on_complex_pdb(cx, sv["sequence"], spdb)
                seed_tasks.append(
                    {
                        "design_id": sv["design_id"],
                        "scaffold_id": sid,
                        "cluster_id": cl_tag,
                        "seed_pdb": spdb,
                        "ros_out_dir": out_dir / "rosetta" / sv["design_id"],
                        "ch_pi_seeded_resids": sv["ch_pi_seeded_resids"],
                        "full_bare_map": smap,
                        "rosetta_scripts_bin": args.rosetta_scripts_bin,
                        "rosetta_score_bin": args.rosetta_score_bin,
                        "rosetta_db": args.rosetta_db,
                    }
                )

            if args.run_ligandmpnn:
                base_pdb = out_dir / "seeds" / f"{sid}_{cl_tag}_mpnn_in.pdb"
                _thread_sequence_on_complex_pdb(cx, wt_seq, base_pdb)
                fixed_pos = sorted(
                    set(face_info["core_protected"])
                    | set(face_info["sushi4_anchors"])
                    | set(face_info["polar_hbond_anchors"])
                )
                mpnn_out = out_dir / "mpnn" / f"{sid}_{cl_tag}"
                cmd = build_track4c_ligandmpnn_cmd(
                    mpnn_py=args.mpnn_py,
                    mpnn_dir=args.mpnn_dir,
                    pdb_path=base_pdb,
                    out_folder=mpnn_out,
                    fixed_positions_1based=fixed_pos,
                    lig_ckpt=args.lig_ckpt,
                    sc_ckpt=args.sc_ckpt,
                    n_samples=int(args.mpnn_samples),
                    seed=int(args.seed),
                )
                mpnn_tasks.append(
                    ({"scaffold_id": sid, "cluster_id": cl_tag, "cx": cx, "face_info": face_info}, cmd, mpnn_out)
                )

    # Run LigandMPNN cleanly under exclusive GPU lock, then release BEFORE CPU Rosetta pool
    if args.run_ligandmpnn and mpnn_tasks:
        if not args.mpnn_py.exists() or not args.lig_ckpt.exists():
            raise FileNotFoundError(f"LigandMPNN missing: py={args.mpnn_py}, ckpt={args.lig_ckpt}")
        lock_p = Path(args.gpu_lock)
        lock_p.parent.mkdir(parents=True, exist_ok=True)
        with lock_p.open("a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                for meta, cmd, mpnn_out in mpnn_tasks:
                    mpnn_out.mkdir(parents=True, exist_ok=True)
                    subprocess.run(cmd, check=True)
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)

        for meta, _cmd, mpnn_out in mpnn_tasks:
            fa_files = sorted((mpnn_out / "seqs").glob("*.fa"))
            if not fa_files:
                continue
            cx = meta["cx"]
            b_len = cx.binder.n_res
            pocket_resids = [int(c["resid"]) for c in meta["face_info"].get("candidates", [])]
            clean_recs = filter_mpnn_chpi_candidates(
                t4b._parse_clean_mpnn_seqs(fa_files[0], binder_len=b_len),
                pocket_resids=pocket_resids,
            )
            for rec in clean_recs[:4]:
                did = f"{meta['scaffold_id']}_{meta['cluster_id']}_mpnn{rec['mpnn_id']}"
                ppdb = t4b._resolve_packed_pdb_for_mpnn_id(mpnn_out, rec["mpnn_id"])
                wy_pos = list(rec["pocket_wy_resids"])
                seed_tasks.append(
                    {
                        "design_id": did,
                        "scaffold_id": meta["scaffold_id"],
                        "cluster_id": meta["cluster_id"],
                        "seed_pdb": ppdb,
                        "ros_out_dir": out_dir / "rosetta" / did,
                        "ch_pi_seeded_resids": wy_pos,
                        "full_bare_map": smap,
                        "rosetta_scripts_bin": args.rosetta_scripts_bin,
                        "rosetta_score_bin": args.rosetta_score_bin,
                        "rosetta_db": args.rosetta_db,
                    }
                )

    results: list[dict[str, Any]] = []
    if args.rosetta_scripts_bin.exists() and not args.skip_rosetta:
        with ThreadPoolExecutor(max_workers=max(1, int(args.rosetta_workers))) as ex:
            results = list(ex.map(_run_rosetta_worker, seed_tasks))
    else:
        for task in seed_tasks:
            sc = score_track4c_candidate(
                Path(task["seed_pdb"]),
                full_bare_map=task["full_bare_map"],
                rosetta_score_bin=None,
                rosetta_ok=False,
            )
            results.append(
                {
                    "design_id": task["design_id"],
                    "scaffold_id": task["scaffold_id"],
                    "cluster_id": task["cluster_id"],
                    "ch_pi_seeded_resids": task["ch_pi_seeded_resids"],
                    "eval_pdb": str(task["seed_pdb"]),
                    **sc,
                }
            )

    passing = [r for r in results if r.get("hard_pass")]
    if not passing:
        passing = sorted(
            [r for r in results if r.get("w11_53_seq_pass") and r.get("full_bare_ok")],
            key=lambda x: (-int(x.get("ch_pi_trp_tyr", 0)), int(x.get("n_buns_gly_oh", 99))),
        )[:8]

    bundle_meta = emit_two_stage_colab_l4_bundle(
        passing,
        out_dir=out_dir,
        s4s5_fasta=args.s4s5_fasta,
        s4s5_msa_json=args.s4s5_msa_json,
        full_bare_cif=fb_cif,
        seed=int(args.seed),
    )

    completed_utc = _utc_now()
    summary = {
        "status": "WAVE13_TRACK4C_CHPI_HBNET_DONE",
        "completed_utc": completed_utc,
        "elapsed_s": round(time.time() - t0, 2),
        "n_designs_evaluated": len(results),
        "n_hard_pass": sum(1 for r in results if r.get("hard_pass")),
        "bundle": bundle_meta,
        "results": results,
    }
    (out_dir / "track4c_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    done_f.write_text(completed_utc + "\n", encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 13 Track 4C: CH-pi-Seeded Deep Polar Binders.")
    ap.add_argument("--dry-check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--apo-glycan-dir", type=Path, default=DEFAULT_APO_GLYCAN_DIR)
    ap.add_argument("--s4s5-fasta", type=Path, default=DEFAULT_S4S5_8SER_FASTA)
    ap.add_argument("--s4s5-msa-json", type=Path, default=DEFAULT_S4S5_8SER_MSA_JSON)
    ap.add_argument("--full-bare-cif", type=Path, default=DEFAULT_WORK_FULL_BARE_CIF)
    ap.add_argument("--run-ligandmpnn", action="store_true")
    ap.add_argument("--skip-rosetta", action="store_true")
    ap.add_argument("--mpnn-samples", type=int, default=8)
    ap.add_argument("--rosetta-workers", type=int, default=32)
    ap.add_argument("--mpnn-py", type=Path, default=t4b.DEFAULT_MPNN_PY)
    ap.add_argument("--mpnn-dir", type=Path, default=t4b.DEFAULT_MPNN_DIR)
    ap.add_argument("--lig-ckpt", type=Path, default=t4b.DEFAULT_LIG_MPNN_CKPT)
    ap.add_argument("--sc-ckpt", type=Path, default=t4b.DEFAULT_SC_MPNN_CKPT)
    ap.add_argument("--rosetta-scripts-bin", type=Path, default=t4b.DEFAULT_ROSETTA_SCRIPTS_BIN)
    ap.add_argument("--rosetta-score-bin", type=Path, default=t4b.DEFAULT_ROSETTA_SCORE_BIN)
    ap.add_argument("--rosetta-db", type=Path, default=t4b.DEFAULT_ROSETTA_DB)
    ap.add_argument("--gpu-lock", type=Path, default=DEFAULT_GPU_LOCK_PATH)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if not args.dry_check and not args.run:
        ap.error("Specify --dry-check or --run")
    if args.dry_check:
        print(json.dumps(run_dry_check(args), indent=2))
        return 0
    print(json.dumps(run_pipeline(args), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
