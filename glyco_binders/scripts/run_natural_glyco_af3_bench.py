#!/usr/bin/env python3
"""Natural Glycoprotein-Binder AF3 Benchmark (3U4E, 4FQC, 3SGK, 3SGJ x 2 seeds on work A100-80GB).

Validates AF3 v3.0.1 accuracy and scoring calibration (`ipTM`, `ipsae_g(d4)`, `CH-pi`, X-ray ligand &
interface RMSD) on 4 crystal-verified natural glycan/glycoprotein complexes using Argon's exact
verified canonical sequences, CCD trees, and `bondedAtomPairs`:
  - 3U4E: PG9 Fab (H:248, L:216) + HIV V1V2 (G:124, N29->D 6-sugar, N33->C 7-sugar)
  - 4FQC: PGT121 Fab (H:244, L:211) + FREE non-covalent 10-sugar complex sialylated glycan A
          (ZERO bond to H:N105; X-ray RMSD evaluated against crystal symmetry mate (-x-1, y+1/2, -z-1/2))
  - 3SGK: Afucosylated IgG1 Fc (A,B:225, N75->D/E 8-sugar bisecting-G0) + CD16a (C:204, N162->F Man6GlcNAc2, N45->G NAG2)
  - 3SGJ: Core-fucosylated IgG1 Fc (A,B:225, N75->D/E 8-sugar G0F) + CD16a (C:204, N162->F Man3GlcNAc2, N45->G NAG2)
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
if str(HALL_DIR) not in sys.path:
    sys.path.insert(0, str(HALL_DIR))

from af3_hall import predictor, scoring, structure  # noqa: E402

DEFAULT_MODEL_DIR = "/opt/soft/alphafold3/models"
DEFAULT_JAX_CACHE = "<DATA_ROOT>/tmp/jax_cache_af3"
DEFAULT_XRAY_DIR = REPO_ROOT / "glyco_binders/results/natural_glyco_references/pdbs"
DEFAULT_RUN_DIR = Path("<DATA_ROOT>/pd/runs/wave11_natural_glyco_af3_bench")
DEFAULT_SEEDS: tuple[int, ...] = (101, 102)

# Orthorhombic P 21 21 21 unit cell of 4FQC (a=67.787, b=67.787, c=94.115, alpha=beta=gamma=90 deg)
# Crystal symmetry mate (-x-1, y+1/2, -z-1/2) places glycan A directly into the PGT121 H/L binding pocket!
FQC_CELL_ABC: tuple[float, float, float] = (67.787, 67.787, 94.115)


BENCHMARK_SPECS: dict[str, dict[str, Any]] = {
    "3U4E": {
        "title": "PG9 Fab in complex with HIV-1 CAP45 V1V2 (N156/N160 glycans)",
        "xray_cif": "3U4E.cif",
        "binder_chains": ["H", "L"],
        "target_protein_chains": ["G"],
        "glycan_chains": ["C", "D"],
        "align_chains": ["H", "L"],
        "modifications_note": [("H", 1, "PCA"), ("H", 110, "TYS"), ("H", 111, "TYS")],
        "proteins": {
            "G": "MTTFKLAACVTLRCTNATINGSLTEEVKNCSFNITTELRDKKQKAYALFYRPDVVPLNKNSPSGNSSEYILINCQTTTTEAVDAATAAKVFKQYANDNGIDGEWTYDDATKTFTVTEGLEVLFQ",
            "H": "QRLVESGGGVVQPGSSLRLSCAASGFDFSRQGMHWVRQAPGQGLEWVAFIKYDGSEKYHADSVWGRLSISRDNSKDTLYLQMNSLRVEDTATYFCVREAGGPDYRNGYNYYDFYDGYYNYHYMDVWGKGTTVTVSSASTKGPSVFPLAPSSKSTSGGTAALGCLVKDYFPEPVTVSWNSGALTSGVHTFPAVLQSSGLYSLSSVVTVPSSSLGTQTYICNVNHKPSNTKVDKKVEPKSCDKGLEVLFQ",
            "L": "QSALTQPASVSGSPGQSITISCQGTSNDVGGYESVSWYQQHPGKAPKVVIYDVSKRPSGVSNRFSGSKSGNTASLTISGLQAEDEGDYYCKSLTSTRRRVFGTGTKLTVLGQPKAAPSVTLFPPSSEELQANKATLVCLISDFYPGAVTVAWKADSSPVKAGVETTTPSKQSNNKYAASSYLSLTPEQWKSHKSYSCQVTHEGSTVEKTVAPTECS",
        },
        "ligands": {
            "C": ["NAG", "NAG", "BMA", "MAN", "MAN", "MAN", "MAN"],
            "D": ["NAG", "NAG", "BMA", "MAN", "MAN", "MAN"],
        },
        "bondedAtomPairs": [
            [["G", 29, "ND2"], ["D", 1, "C1"]],
            [["G", 33, "ND2"], ["C", 1, "C1"]],
            [["C", 1, "O4"], ["C", 2, "C1"]],
            [["C", 2, "O4"], ["C", 3, "C1"]],
            [["C", 3, "O6"], ["C", 4, "C1"]],
            [["C", 3, "O3"], ["C", 7, "C1"]],
            [["C", 4, "O3"], ["C", 5, "C1"]],
            [["C", 4, "O6"], ["C", 6, "C1"]],
            [["D", 1, "O4"], ["D", 2, "C1"]],
            [["D", 2, "O4"], ["D", 3, "C1"]],
            [["D", 3, "O6"], ["D", 4, "C1"]],
            [["D", 3, "O3"], ["D", 6, "C1"]],
            [["D", 4, "O3"], ["D", 5, "C1"]],
        ],
    },
    "4FQC": {
        "title": "PGT121 Fab bound to FREE non-covalent 10-sugar complex sialylated N-glycan",
        "xray_cif": "4FQC.cif",
        "binder_chains": ["H", "L"],
        "target_protein_chains": [],
        "glycan_chains": ["A"],
        "align_chains": ["H", "L"],
        "use_4fqc_sym_mate": True,
        "proteins": {
            "H": "QMQLQESGPGLVKPSETLSLTCSVSGASISDSYWSWIRRSPGKGLEWIGYVHKSGDTNYSPSLKSRVNLSLDTSKNQVSLSLVAATAADSGKYYCARTLHGRRIYGIVAFNEWFTYFYMDVWGNGTQVTVSSASTKGPSVFPLAPSSKSTSGGTAALGCLVKDYFPEPVTVSWNSGALTSGVHTFPAVLQSSGLYSLSSVVTVPSSSLGTQTYICNVNHKPSNTKVDKRVEPKSCDKTHHHHHH",
            "L": "SDISVAPGETARISCGEKSLGSRAVQWYQHRAGQAPSLIIYNNQDRPSGIPERFSGSPDSPFGTTATLTITSVEAGDEADYYCHIWDSRVPTKWVFGGGTTLTVLGQPKAAPSVTLFPPSSEELQANKATLVCLISDFYPGAVTVAWKADSSPVKAGVETTTPSKQSNNKYAASSYLSLTPEQWKSHRSYSCQVTHEGSTVEKTVAPTECS",
        },
        "ligands": {
            "A": ["NAG", "NAG", "BMA", "MAN", "NAG", "GAL", "SIA", "MAN", "NAG", "FUC"],
        },
        # CRITICAL: FREE non-covalent glycan A — ZERO covalent bond to H:N105 / H:124!
        "bondedAtomPairs": [
            [["A", 1, "O4"], ["A", 2, "C1"]],
            [["A", 1, "O6"], ["A", 10, "C1"]],
            [["A", 2, "O4"], ["A", 3, "C1"]],
            [["A", 3, "O3"], ["A", 4, "C1"]],
            [["A", 3, "O6"], ["A", 8, "C1"]],
            [["A", 4, "O2"], ["A", 5, "C1"]],
            [["A", 5, "O4"], ["A", 6, "C1"]],
            [["A", 6, "O6"], ["A", 7, "C2"]],
            [["A", 8, "O2"], ["A", 9, "C1"]],
        ],
    },
    "3SGK": {
        "title": "Afucosylated IgG1 Fc (bisecting-G0) + CD16a (Man6GlcNAc2 at N162, NAG2 at N45)",
        "xray_cif": "3SGK.cif",
        "binder_chains": ["C"],
        "target_protein_chains": ["A", "B"],
        "glycan_chains": ["D", "E", "F", "G"],
        "target_glycan_chains_for_ipsae": ["D", "E"],
        "align_chains": ["A", "B"],
        "proteins": {
            "A": "THTCPPCPAPELLGGPSVFLFPPKPKDTLMISRTPEVTCVVVDVSHEDPEVKFNWYVDGVEVHNAKTKPREEQYNSTYRVVSVLTVLHQDWLNGKEYKCKVSNKALPAPIEKTISKAKGQPREPQVYTLPPSRDELTKNQVSLTCLVKGFYPSDIAVEWESNGQPENNYKTTPPVLDSDGSFFLYSKLTVDKSRWQQGNVFSCSVMHEALHNHYTQKSLSLSPGK",
            "B": "THTCPPCPAPELLGGPSVFLFPPKPKDTLMISRTPEVTCVVVDVSHEDPEVKFNWYVDGVEVHNAKTKPREEQYNSTYRVVSVLTVLHQDWLNGKEYKCKVSNKALPAPIEKTISKAKGQPREPQVYTLPPSRDELTKNQVSLTCLVKGFYPSDIAVEWESNGQPENNYKTTPPVLDSDGSFFLYSKLTVDKSRWQQGNVFSCSVMHEALHNHYTQKSLSLSPGK",
            "C": "RTEDLPKAVVFLEPQWYRVLEKDSVTLKCQGAYSPEDQSTQWFHNESLISSQASSYFIDAATVDDSGEYRCQTQLSTLSDPVQLEVHIGWLLLQAPRWVFKEEDPIHLRCHSWKNTALHKVTYLQNGKGRKYFHHNSDFYIPKATLKDSGSYFCRGLVGSKNVSSETVQITITQGLAVSTISSFFPPGYQGKKKKKKGHHHHHH",
        },
        "ligands": {
            "D": ["NAG", "NAG", "BMA", "MAN", "NAG", "MAN", "NAG", "NAG"],
            "E": ["NAG", "NAG", "BMA", "MAN", "NAG", "MAN", "NAG", "NAG"],
            "F": ["NAG", "NAG", "BMA", "MAN", "MAN", "MAN", "MAN", "MAN"],
            "G": ["NAG", "NAG"],
        },
        "bondedAtomPairs": [
            [["A", 75, "ND2"], ["D", 1, "C1"]],
            [["B", 75, "ND2"], ["E", 1, "C1"]],
            [["C", 45, "ND2"], ["G", 1, "C1"]],
            [["C", 162, "ND2"], ["F", 1, "C1"]],
            [["D", 1, "O4"], ["D", 2, "C1"]],
            [["D", 2, "O4"], ["D", 3, "C1"]],
            [["D", 3, "O3"], ["D", 4, "C1"]],
            [["D", 3, "O6"], ["D", 6, "C1"]],
            [["D", 3, "O4"], ["D", 8, "C1"]],
            [["D", 4, "O2"], ["D", 5, "C1"]],
            [["D", 6, "O2"], ["D", 7, "C1"]],
            [["E", 1, "O4"], ["E", 2, "C1"]],
            [["E", 2, "O4"], ["E", 3, "C1"]],
            [["E", 3, "O3"], ["E", 4, "C1"]],
            [["E", 3, "O6"], ["E", 6, "C1"]],
            [["E", 3, "O4"], ["E", 8, "C1"]],
            [["E", 4, "O2"], ["E", 5, "C1"]],
            [["E", 6, "O2"], ["E", 7, "C1"]],
            [["F", 1, "O4"], ["F", 2, "C1"]],
            [["F", 2, "O4"], ["F", 3, "C1"]],
            [["F", 3, "O3"], ["F", 4, "C1"]],
            [["F", 3, "O6"], ["F", 6, "C1"]],
            [["F", 4, "O2"], ["F", 5, "C1"]],
            [["F", 6, "O3"], ["F", 7, "C1"]],
            [["F", 6, "O6"], ["F", 8, "C1"]],
            [["G", 1, "O4"], ["G", 2, "C1"]],
        ],
    },
    "3SGJ": {
        "title": "Core-fucosylated IgG1 Fc (G0F) + CD16a (Man3GlcNAc2 at N162, NAG2 at N45)",
        "xray_cif": "3SGJ.cif",
        "binder_chains": ["C"],
        "target_protein_chains": ["A", "B"],
        "glycan_chains": ["D", "E", "F", "G"],
        "target_glycan_chains_for_ipsae": ["D", "E"],
        "align_chains": ["A", "B"],
        "proteins": {
            "A": "THTCPPCPAPELLGGPSVFLFPPKPKDTLMISRTPEVTCVVVDVSHEDPEVKFNWYVDGVEVHNAKTKPREEQYNSTYRVVSVLTVLHQDWLNGKEYKCKVSNKALPAPIEKTISKAKGQPREPQVYTLPPSRDELTKNQVSLTCLVKGFYPSDIAVEWESNGQPENNYKTTPPVLDSDGSFFLYSKLTVDKSRWQQGNVFSCSVMHEALHNHYTQKSLSLSPGK",
            "B": "THTCPPCPAPELLGGPSVFLFPPKPKDTLMISRTPEVTCVVVDVSHEDPEVKFNWYVDGVEVHNAKTKPREEQYNSTYRVVSVLTVLHQDWLNGKEYKCKVSNKALPAPIEKTISKAKGQPREPQVYTLPPSRDELTKNQVSLTCLVKGFYPSDIAVEWESNGQPENNYKTTPPVLDSDGSFFLYSKLTVDKSRWQQGNVFSCSVMHEALHNHYTQKSLSLSPGK",
            "C": "RTEDLPKAVVFLEPQWYRVLEKDSVTLKCQGAYSPEDQSTQWFHNESLISSQASSYFIDAATVDDSGEYRCQTQLSTLSDPVQLEVHIGWLLLQAPRWVFKEEDPIHLRCHSWKNTALHKVTYLQNGKGRKYFHHNSDFYIPKATLKDSGSYFCRGLVGSKNVSSETVQITITQGLAVSTISSFFPPGYQGKKKKKKGHHHHHH",
        },
        "ligands": {
            "D": ["NAG", "NAG", "BMA", "MAN", "NAG", "MAN", "NAG", "FUC"],
            "E": ["NAG", "NAG", "BMA", "MAN", "NAG", "MAN", "NAG", "FUC"],
            "F": ["NAG", "NAG", "BMA", "MAN", "MAN"],
            "G": ["NAG", "NAG"],
        },
        "bondedAtomPairs": [
            [["A", 75, "ND2"], ["D", 1, "C1"]],
            [["B", 75, "ND2"], ["E", 1, "C1"]],
            [["C", 45, "ND2"], ["G", 1, "C1"]],
            [["C", 162, "ND2"], ["F", 1, "C1"]],
            [["D", 1, "O4"], ["D", 2, "C1"]],
            [["D", 1, "O6"], ["D", 8, "C1"]],
            [["D", 2, "O4"], ["D", 3, "C1"]],
            [["D", 3, "O3"], ["D", 4, "C1"]],
            [["D", 3, "O6"], ["D", 6, "C1"]],
            [["D", 4, "O2"], ["D", 5, "C1"]],
            [["D", 6, "O2"], ["D", 7, "C1"]],
            [["E", 1, "O4"], ["E", 2, "C1"]],
            [["E", 1, "O6"], ["E", 8, "C1"]],
            [["E", 2, "O4"], ["E", 3, "C1"]],
            [["E", 3, "O3"], ["E", 4, "C1"]],
            [["E", 3, "O6"], ["E", 6, "C1"]],
            [["E", 4, "O2"], ["E", 5, "C1"]],
            [["E", 6, "O2"], ["E", 7, "C1"]],
            [["F", 1, "O4"], ["F", 2, "C1"]],
            [["F", 2, "O4"], ["F", 3, "C1"]],
            [["F", 3, "O3"], ["F", 4, "C1"]],
            [["F", 3, "O6"], ["F", 5, "C1"]],
            [["G", 1, "O4"], ["G", 2, "C1"]],
        ],
    },
}


def build_benchmark_af3_json(
    pdb_id: str,
    seed: int,
    *,
    msa_dir: Path | None = None,
) -> dict[str, Any]:
    """Build verified AF3 v2 JSON payload for `3U4E`, `4FQC`, `3SGK`, or `3SGJ` (`pairedMsa=''`, `templates=[]`)."""
    spec = BENCHMARK_SPECS[pdb_id]
    sequences: list[dict[str, Any]] = []
    for cid, seq in spec["proteins"].items():
        unp = f">{cid}\n{seq}\n"
        if msa_dir is not None:
            cand = msa_dir / f"{pdb_id}_{cid}_data.json"
            if cand.exists():
                unp, _, _ = predictor.extract_msa_fields(cand, seq, strip_paired=True, strip_templates=True)
        sequences.append(
            {
                "protein": {
                    "id": cid,
                    "sequence": seq,
                    "unpairedMsa": unp,
                    "pairedMsa": "",
                    "templates": [],
                }
            }
        )
    for lid, ccds in spec["ligands"].items():
        sequences.append({"ligand": {"id": lid, "ccdCodes": list(ccds)}})

    # Validate every bondedAtomPairs reference strictly!
    for p1, p2 in spec["bondedAtomPairs"]:
        for ch, ridx, _atom in (p1, p2):
            if ch in spec["proteins"]:
                assert 1 <= int(ridx) <= len(spec["proteins"][ch]), f"{pdb_id}: bad protein resid {ch}:{ridx}"
                if _atom == "ND2":
                    assert spec["proteins"][ch][int(ridx) - 1] == "N", f"{pdb_id}: {ch}:{ridx} is not ASN!"
            elif ch in spec["ligands"]:
                assert 1 <= int(ridx) <= len(spec["ligands"][ch]), f"{pdb_id}: bad ligand resid {ch}:{ridx}"
            else:
                raise ValueError(f"{pdb_id}: unknown chain {ch!r} in bondedAtomPairs")

    return {
        "name": f"nat_bench_{pdb_id.lower()}_s{int(seed)}",
        "modelSeeds": [int(seed)],
        "dialect": "alphafold3",
        "version": 2,
        "sequences": sequences,
        "bondedAtomPairs": spec["bondedAtomPairs"],
    }


def apply_4fqc_sym_mate(xyz: np.ndarray) -> np.ndarray:
    """Apply 4FQC P 21 21 21 crystal symmetry mate (-x-1, y+1/2, -z-1/2) in Cartesian coordinates."""
    a, b, c = FQC_CELL_ABC
    arr = np.asarray(xyz, dtype=np.float64)
    return np.column_stack([-arr[:, 0] - a, arr[:, 1] + 0.5 * b, -arr[:, 2] - 0.5 * c])


def count_multires_glycan_ch_pi(
    cx: structure.ComplexCoords,
    binder_chains: list[str],
    glycan_chains: list[str],
    *,
    min_dist: float = 3.2,
    max_dist: float = 4.6,
    tilt_deg: float = 35.0,
    trp_tyr_only: bool = True,
) -> int:
    """Count TRP/TYR CH-pi stacking contacts across multi-residue glycan chains (C/D/A/E/F/G)."""
    sugar_rings: list[tuple[np.ndarray, np.ndarray]] = []
    for gcid in glycan_chains:
        gch = cx.all_chains.get(gcid)
        if gch is None or gch.n_res == 0:
            continue
        for r_idx in range(gch.n_res):
            amask = np.nonzero(gch.atom_res == r_idx)[0]
            ring_pts = [gch.xyz[i] for i in amask if gch.atom_names[i] in structure.PYRANOSE_RING_ATOMS]
            if len(ring_pts) >= 4:
                sugar_rings.append(structure._ring_centroid_and_normal(np.asarray(ring_pts, dtype=np.float64)))
    if not sugar_rings:
        return 0

    cos_cut = math.cos(math.radians(float(tilt_deg)))
    allowed = ("TYR", "TRP") if trp_tyr_only else ("PHE", "TYR", "TRP")
    hits = 0
    for bcid in binder_chains:
        bch = cx.all_chains.get(bcid)
        if bch is None:
            continue
        for r_idx, rname in enumerate(bch.resnames):
            if rname not in allowed:
                continue
            r_atoms = structure.AROMATIC_RING_ATOMS.get(rname)
            if not r_atoms:
                continue
            pts = [bch._atom_coord(r_idx, an) for an in r_atoms]
            pts_ok = [p for p in pts if p is not None]
            if len(pts_ok) < 4:
                continue
            ac, anorm = structure._ring_centroid_and_normal(np.asarray(pts_ok, dtype=np.float64))
            for sc, snorm in sugar_rings:
                d = float(np.linalg.norm(ac - sc))
                if min_dist <= d <= max_dist and abs(float(np.dot(anorm, snorm))) >= cos_cut:
                    hits += 1
                    break
    return hits


def _extract_ca_by_seq_align(ref_ch: structure.ChainAtoms, pred_ch: structure.ChainAtoms) -> tuple[np.ndarray, np.ndarray]:
    """Match resolved CA atoms between X-ray chain and AF3 predicted chain by 1-based residue index / shared resids."""
    ref_map: dict[int, np.ndarray] = {}
    for i, rid in enumerate(ref_ch.resids):
        ca = ref_ch._atom_coord(i, "CA")
        if ca is not None:
            ref_map[int(rid)] = ca
    pred_map: dict[int, np.ndarray] = {}
    for i, rid in enumerate(pred_ch.resids):
        ca = pred_ch._atom_coord(i, "CA")
        if ca is not None:
            pred_map[int(rid)] = ca
    shared = sorted(set(ref_map) & set(pred_map))
    if len(shared) >= 20:
        return np.asarray([ref_map[r] for r in shared]), np.asarray([pred_map[r] for r in shared])
    # Fallback: match by sequence identity offset when X-ray uses Kabat/PDB numbering
    r_seq = "".join(scoring.AA3_TO_1.get(r, "X") for r in ref_ch.resnames)
    p_seq = "".join(scoring.AA3_TO_1.get(r, "X") for r in pred_ch.resnames)
    best_off = 0
    best_hits = -1
    for off in range(-len(r_seq), len(p_seq)):
        hits = sum(
            1 for i in range(len(r_seq)) if 0 <= i + off < len(p_seq) and r_seq[i] == p_seq[i + off]
        )
        if hits > best_hits:
            best_hits = hits
            best_off = off
    r_pts: list[np.ndarray] = []
    p_pts: list[np.ndarray] = []
    for i in range(len(r_seq)):
        j = i + best_off
        if 0 <= j < len(p_seq) and r_seq[i] == p_seq[j]:
            rca = ref_ch._atom_coord(i, "CA")
            pca = pred_ch._atom_coord(j, "CA")
            if rca is not None and pca is not None:
                r_pts.append(rca)
                p_pts.append(pca)
    return np.asarray(r_pts, dtype=np.float64), np.asarray(p_pts, dtype=np.float64)


def compare_pred_to_xray(
    pdb_id: str,
    pred_cif: Path,
    xray_cif: Path,
) -> dict[str, Any]:
    """Compare AF3 prediction against X-ray reference (align_ca_rmsd, ligand_glycan_rmsd, interface_ca_rmsd)."""
    spec = BENCHMARK_SPECS[pdb_id]
    p_cx = structure.load_structure(pred_cif, target_chain=spec["align_chains"][0], binder_chain=spec["binder_chains"][0])
    x_cx = structure.load_structure(xray_cif, target_chain=spec["align_chains"][0], binder_chain=spec["binder_chains"][0])

    ref_aln_list: list[np.ndarray] = []
    pred_aln_list: list[np.ndarray] = []
    for cid in spec["align_chains"]:
        if cid in x_cx.all_chains and cid in p_cx.all_chains:
            rp, pp = _extract_ca_by_seq_align(x_cx.all_chains[cid], p_cx.all_chains[cid])
            if len(rp) > 0:
                ref_aln_list.append(rp)
                pred_aln_list.append(pp)
    if not ref_aln_list:
        return {"align_ca_rmsd_A": None, "glycan_heavy_rmsd_A": None, "partner_ca_rmsd_A": None}

    ref_aln = np.vstack(ref_aln_list)
    pred_aln = np.vstack(pred_aln_list)
    rot, mc, tc = structure.kabsch_align(pred_aln, ref_aln)
    pred_aln_t = (pred_aln - mc) @ rot + tc
    aln_rmsd = float(np.sqrt(np.mean(np.sum((pred_aln_t - ref_aln) ** 2, axis=1))))

    # Glycan heavy-atom RMSD after aligning receptor/Fab chains
    g_ref_pts: list[np.ndarray] = []
    g_pred_pts: list[np.ndarray] = []
    eval_gly_chains = spec.get("target_glycan_chains_for_ipsae", spec["glycan_chains"])
    for gcid in eval_gly_chains:
        if gcid not in x_cx.all_chains or gcid not in p_cx.all_chains:
            continue
        x_g = x_cx.all_chains[gcid]
        p_g = p_cx.all_chains[gcid]
        x_xyz_all = apply_4fqc_sym_mate(x_g.xyz) if spec.get("use_4fqc_sym_mate") else x_g.xyz
        x_amap: dict[tuple[int, str], np.ndarray] = {}
        for idx in range(len(x_g.xyz)):
            x_amap[(int(x_g.resids[x_g.atom_res[idx]]), x_g.atom_names[idx])] = x_xyz_all[idx]
        p_xyz_t = (p_g.xyz - mc) @ rot + tc
        for idx in range(len(p_g.xyz)):
            key = (int(p_g.resids[p_g.atom_res[idx]]), p_g.atom_names[idx])
            if key in x_amap:
                g_ref_pts.append(x_amap[key])
                g_pred_pts.append(p_xyz_t[idx])

    gly_rmsd = (
        float(np.sqrt(np.mean(np.sum((np.asarray(g_pred_pts) - np.asarray(g_ref_pts)) ** 2, axis=1))))
        if g_ref_pts
        else None
    )

    # Partner protein CA RMSD (e.g. V1V2 G in 3U4E, CD16a C in 3SGK/3SGJ) after aligning receptor/Fab
    partner_chains = [c for c in (spec["binder_chains"] + spec["target_protein_chains"]) if c not in spec["align_chains"]]
    part_ref: list[np.ndarray] = []
    part_pred: list[np.ndarray] = []
    for cid in partner_chains:
        if cid in x_cx.all_chains and cid in p_cx.all_chains:
            rp, pp = _extract_ca_by_seq_align(x_cx.all_chains[cid], p_cx.all_chains[cid])
            if len(rp) > 0:
                part_ref.append(rp)
                part_pred.append((pp - mc) @ rot + tc)
    partner_rmsd = (
        float(np.sqrt(np.mean(np.sum((np.vstack(part_pred) - np.vstack(part_ref)) ** 2, axis=1))))
        if part_ref
        else None
    )

    return {
        "align_ca_rmsd_A": round(aln_rmsd, 3),
        "glycan_heavy_rmsd_A": round(gly_rmsd, 3) if gly_rmsd is not None else None,
        "glycan_matched_atoms": len(g_ref_pts),
        "partner_ca_rmsd_A": round(partner_rmsd, 3) if partner_rmsd is not None else None,
    }


def score_natural_prediction(
    pdb_id: str,
    cif_path: Path,
    summary: dict[str, Any],
    conf: dict[str, Any],
    xray_dir: Path,
) -> dict[str, Any]:
    """Compute ipTM, ipsae_g(d4), CH-pi contacts, and X-ray RMSD for one natural benchmark prediction."""
    spec = BENCHMARK_SPECS[pdb_id]
    prot_chains = list(spec["proteins"].keys())
    cx = structure.load_structure(cif_path, target_chain=prot_chains[0], binder_chain=spec["binder_chains"][0])
    pae = np.asarray(conf["pae"], dtype=np.float64)
    tok_chains = list(conf["token_chain_ids"])
    tok_coords = scoring.extract_token_coords(cx, tok_chains, protein_chains=prot_chains)

    eval_gly = list(spec.get("target_glycan_chains_for_ipsae", spec["glycan_chains"]))
    # Compute calibrated d0_glycan=4.0 ipsae_g across each binder chain vs target glycans (taking best binder chain)
    ipsae_g_vals: list[float] = []
    for bc in spec["binder_chains"]:
        res = scoring.compute_ipsae_min(
            pae,
            tok_chains,
            token_coords=tok_coords,
            pae_cutoff=10.0,
            dist_cutoff=10.0,
            target_chain=spec["target_protein_chains"][0] if spec["target_protein_chains"] else eval_gly[0],
            binder_chain=bc,
            target_chains=spec["target_protein_chains"],
            glycan_chains=eval_gly,
            d0_glycan=4.0,
        )
        ipsae_g_vals.append(float(res["ipsae_glycan_min"]))

    # Extract chain_pair_iptm between binder chains and target glycan chains
    ordered = list(dict.fromkeys(tok_chains))
    c2i = {c: i for i, c in enumerate(ordered)}
    cp = summary.get("chain_pair_iptm") or []
    g_pair_vals: list[float] = []
    for bc in spec["binder_chains"]:
        for gc in eval_gly:
            if bc in c2i and gc in c2i:
                bi, gi = c2i[bc], c2i[gc]
                if bi < len(cp) and gi < len(cp[bi]) and cp[bi][gi] is not None:
                    g_pair_vals.append(float(cp[bi][gi]))

    ch_pi = count_multires_glycan_ch_pi(
        cx, spec["binder_chains"], eval_gly, min_dist=3.2, max_dist=4.6, trp_tyr_only=True
    )
    xray_p = xray_dir / spec["xray_cif"]
    rmsd_info = compare_pred_to_xray(pdb_id, cif_path, xray_p) if xray_p.exists() else {}

    return {
        "overall_iptm": round(float(summary.get("iptm") or 0.0), 4),
        "glycan_pair_iptm_max": round(max(g_pair_vals), 4) if g_pair_vals else 0.0,
        "glycan_pair_iptm_mean": round(float(np.mean(g_pair_vals)), 4) if g_pair_vals else 0.0,
        "ipsae_gly_d4_max": round(max(ipsae_g_vals), 4) if ipsae_g_vals else 0.0,
        "ch_pi_contacts": int(ch_pi),
        **rmsd_info,
    }


def run_dry_check(xray_dir: Path, msa_dir: Path | None = None) -> dict[str, Any]:
    """Zero-GPU preflight check verifying all 4 AF3 JSON payloads, covalent bond trees, 4FQC non-covalent rule, & X-ray CIFs."""
    reports: list[dict[str, Any]] = []
    for pdb_id, spec in BENCHMARK_SPECS.items():
        pl = build_benchmark_af3_json(pdb_id, seed=101, msa_dir=msa_dir)
        # Verify ZERO pairedMsa / ZERO templates
        for ent in pl["sequences"]:
            if "protein" in ent:
                assert ent["protein"]["pairedMsa"] == ""
                assert ent["protein"]["templates"] == []
        # CRITICAL 4FQC check: ZERO bond between protein H/L and free glycan A!
        if pdb_id == "4FQC":
            for p1, p2 in pl["bondedAtomPairs"]:
                assert p1[0] == "A" and p2[0] == "A", f"4FQC MUST NOT covalently bond free glycan A to Fab: {p1}-{p2}"
            assert len(pl["bondedAtomPairs"]) == 9
            assert [["A", 6, "O6"], ["A", 7, "C2"]] in pl["bondedAtomPairs"]
        if pdb_id == "3SGJ":
            assert [["D", 1, "O6"], ["D", 8, "C1"]] in pl["bondedAtomPairs"]
            assert [["E", 1, "O6"], ["E", 8, "C1"]] in pl["bondedAtomPairs"]
            assert len(spec["ligands"]["F"]) == 5

        xray_p = xray_dir / spec["xray_cif"]
        xray_ok = xray_p.exists()
        self_rmsd = None
        if xray_ok:
            # Verify symmetry mate check for 4FQC and load_structure for all 4
            cx = structure.load_structure(xray_p, target_chain=spec["align_chains"][0], binder_chain=spec["binder_chains"][0])
            if pdb_id == "4FQC":
                g_sym = apply_4fqc_sym_mate(cx.all_chains["A"].xyz)
                hl = np.vstack([cx.all_chains["H"].xyz, cx.all_chains["L"].xyz])
                sym_min_d = float(np.min(np.linalg.norm(hl[:, None, :] - g_sym[None, :, :], axis=-1)))
                assert 2.0 <= sym_min_d <= 3.5, f"4FQC sym mate unexpected min_d={sym_min_d:.2f}A"
            self_rmsd = compare_pred_to_xray(pdb_id, xray_p, xray_p)["align_ca_rmsd_A"]

        prot_aa = sum(len(s) for s in spec["proteins"].values())
        n_sugars = sum(len(v) for v in spec["ligands"].values())
        reports.append(
            {
                "pdb_id": pdb_id,
                "protein_chains": {k: len(v) for k, v in spec["proteins"].items()},
                "ligands": {k: len(v) for k, v in spec["ligands"].items()},
                "n_bonds": len(pl["bondedAtomPairs"]),
                "est_tokens": prot_aa + 13 * n_sugars,
                "xray_cif_found": xray_ok,
                "xray_self_align_rmsd_A": self_rmsd,
            }
        )

    return {
        "status": "NATURAL_GLYCO_AF3_BENCH_DRY_CHECK_PASS",
        "n_targets": len(reports),
        "seeds": list(DEFAULT_SEEDS),
        "buckets": [768, 1024],
        "targets": reports,
    }


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Execute 4 targets x 2 seeds on a single persistent AF3HotRunner (buckets=(768, 1024))."""
    t0_all = time.time()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    runner = predictor.AF3HotRunner(
        model_dir=args.model_dir,
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        buckets=(768, 1024),
        flash_attention="triton",
    )
    rows: list[dict[str, Any]] = []
    try:
        for pdb_id in ("3U4E", "4FQC", "3SGK", "3SGJ"):
            for sd in args.seeds:
                t0 = time.time()
                pl = build_benchmark_af3_json(pdb_id, seed=sd, msa_dir=args.msa_dir)
                jn = pl["name"]
                od = args.run_dir / pdb_id / jn
                if (od / f"{jn}_summary_confidences.json").exists():
                    cp, sm, conf = predictor._read_af3_outputs(od, jn)
                else:
                    cp, sm, conf = runner.predict_json(pl, od, jn)
                sc = score_natural_prediction(pdb_id, cp, sm, conf, args.xray_dir)
                row = {
                    "pdb_id": pdb_id,
                    "seed": int(sd),
                    **sc,
                    "cif": str(cp),
                    "wall_s": round(time.time() - t0, 1),
                }
                rows.append(row)
                print(
                    f"[NAT {pdb_id} s={sd}] ({row['wall_s']}s) ov_ipTM={row['overall_iptm']:.3f} "
                    f"gly_ipTM={row['glycan_pair_iptm_max']:.3f} ipsae_g(d4)={row['ipsae_gly_d4_max']:.3f} "
                    f"ch_pi={row['ch_pi_contacts']} gly_rmsd={row.get('glycan_heavy_rmsd_A')}A "
                    f"partner_rmsd={row.get('partner_ca_rmsd_A')}A",
                    flush=True,
                )
    finally:
        del runner
        gc.collect()

    completed_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    summary = {
        "completed_utc": completed_utc,
        "elapsed_s": round(time.time() - t0_all, 1),
        "seeds": list(args.seeds),
        "rows": rows,
    }
    (args.run_dir / "natural_glyco_af3_bench.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    cols = [
        "pdb_id", "seed", "overall_iptm", "glycan_pair_iptm_max", "glycan_pair_iptm_mean",
        "ipsae_gly_d4_max", "ch_pi_contacts", "align_ca_rmsd_A", "glycan_heavy_rmsd_A",
        "glycan_matched_atoms", "partner_ca_rmsd_A", "wall_s", "cif",
    ]
    with (args.run_dir / "natural_glyco_af3_bench.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    (args.run_dir / ".done_natural_glyco_af3_bench").write_text(completed_utc + "\n", encoding="utf-8")
    print("NATURAL_GLYCO_AF3_BENCH_DONE", json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Natural Glycoprotein AF3 Benchmark (3U4E, 4FQC, 3SGK, 3SGJ).")
    ap.add_argument("--dry-check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--xray-dir", type=Path, default=DEFAULT_XRAY_DIR)
    ap.add_argument("--msa-dir", type=Path, default=None)
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--jax-cache-dir", type=str, default=DEFAULT_JAX_CACHE)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    args = ap.parse_args()

    if not args.dry_check and not args.run:
        ap.error("Specify --dry-check or --run")
    if args.dry_check:
        rep = run_dry_check(xray_dir=args.xray_dir, msa_dir=args.msa_dir)
        print(json.dumps(rep, indent=2))
        return 0
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
