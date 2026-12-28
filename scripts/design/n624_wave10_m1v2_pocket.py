#!/usr/bin/env python3
"""Wave 10 M1 v2 Pilot: Stem-Context Pocket-Forming Carbohydrate Binders.

Implements the 5-stage Wave 10 M1 v2 structural geometry pilot:
  - `stage_p0_calibrate`: Build RFD4 annotated CIFs (`opt1a_ctx` `D-F-H-K-N` and
    `opt1b_ctx` `F-G-I-L-J-M`) with `C_CATH`, `C_HB=BOTH`, `C_PISTACK`, `C_RAS=BURIED`,
    `C_HOT` strictly on distal recognition sugar atoms (`K,N` / `I,L,J,M`) and ZERO
    hotspots/burial on stem (`D,F` / `F`); calibrate `evaluate_pocket_embedding` on
    `wt_lectin-gal3c-c173s_lacnac_s1_model.cif` and `s01_m1_arm1a_opt1a_038_lmpnn2_pos_model.cif`.
  - `stage_p1_gen`: 5-backbone smoke check (`1` per fold on `opt1a_ctx`, length `[115, 165]`
    + SS breakdown -> `stage_p1_smoke.tsv`) followed by `100`-backbone stratified RFD4
    generation (`60` `opt1a_ctx` = `12 x 5` folds; `40` `opt1b_ctx` = `8 x 5` folds).
  - `stage_p2_mpnn`: Evaluate all 100 backbones (`m1v2_backbone_metrics.tsv`), apply
    pre-MPNN pocket geometry gate (<= 30, <= 6/fold, flagged fallback to top 20 `stem_clash_3A==0`),
    run lectin-biased `LigandMPNN` (`--bias_AA_per_residue` on <= 5.0 A pocket residues,
    `--omit_AA CP`, `--bias_AA C:-100,P:-100`, 12 seqs/BB at T=0.1/0.2), and filter
    pre-AF3 (`m1v2_mpnn_screen.tsv`, <= 150 seqs, <= 5/BB, mandatory 0 C/P/sequon).
  - `stage_p3_af3`: Hot-JAX AF3 stem-context `(pos, neg1, neg2)` screening (`buckets=(192,256,320)`,
    `num_recycles=3`), full embedding + RMSD + overlap scoring (`m1v2_af3_screen.tsv`), and
    strict `pocket_embed_pass` gate.
  - `stage_p4_polish`: Pocket-locked `af3_hall v2` (25 steps) on top 3 Stage P3 survivors +
    `s01_m1_arm1a_opt1a_038_lmpnn2` (on `opt1a_ctx`), 3-seed validation (`m1v2_polished_3seed.tsv`),
    `m1v2_topology_ablation.tsv`, and `m1v2_pilot_summary.json`.
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import math
import os
import re
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

DESIGN_DIR = Path(__file__).resolve().parent
COLAB_DIR = DESIGN_DIR.parent / "colab"
HALL_DIR = DESIGN_DIR.parent / "hallucination"
REPO_ROOT = DESIGN_DIR.parent.parent
for _p in (str(DESIGN_DIR), str(COLAB_DIR), str(HALL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_common as cc  # noqa: E402
import n624_wave10_colab_scorer as cs  # noqa: E402
import n624_wave10_dryrun as w10  # noqa: E402
from af3_hall import config as hall_cfg  # noqa: E402
from af3_hall import predictor as hall_pred  # noqa: E402
from af3_hall import proposals as hall_prop  # noqa: E402
from af3_hall import scoring as hall_score  # noqa: E402
from af3_hall import structure as hall_struct  # noqa: E402

LOG = logging.getLogger("n624_wave10_m1v2_pocket")

# ---------------- Server & Calibration Defaults ----------------
DEFAULT_RUN_DIR = "<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m1v2_pilot"
DEFAULT_V3_RUN_DIR = "<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m1v3_pilot"
DEFAULT_FULL_BARE_CIF = Path("<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_model.cif")
DEFAULT_V2_EXTRA_BB_DIR = "<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m1v2_pilot/p1/gen"
DEFAULT_V2_EXTRA_BB_IDS = (
    "m1v2_opt1a_ctx_cath_2_60_40_06,"
    "m1v2_opt1a_ctx_cath_3_10_450_06,"
    "m1v2_opt1a_ctx_cath_3_10_450_07"
)
DEFAULT_WT_LECTIN_CIF = (
    "<DATA_ROOT>/pd/runs/2026-11-26_n624_wave10_prod/s0/wt_lectin_af3/"
    "wt_lectin-gal3c-c173s_lacnac_s1/wt_lectin-gal3c-c173s_lacnac_s1_model.cif"
)
DEFAULT_S01_038_CIF = (
    "<DATA_ROOT>/pd/runs/2026-11-26_n624_wave10_prod/s1/af3_screen/"
    "s01_m1_arm1a_opt1a_038_lmpnn2_pos/s01_m1_arm1a_opt1a_038_lmpnn2_pos_model.cif"
)
DEFAULT_S01_038_SEQ = "EARVAEIVTAEGKEAGLSDANIAIYLELVRAHATLAAAVAWIDANVDAAYRAQWKALLARIYARLAA"
DEFAULT_S01_038_ID = "s01_m1_arm1a_opt1a_038_lmpnn2"

M1V2_AF3_BUCKETS: tuple[int, ...] = (192, 256, 320)
V3_SUSHI4_RES_RANGE: tuple[int, int] = (139, 201)
V3_SUSHI4_EXPECTED_ATOMS = 471
V3_A3G3F_EXPECTED_ATOMS = 146
V3_COMPLEX_EXPECTED_BONDS = 641
V3_MAX_TOKENS = 384
V3_HBOND_SUGAR_ATOMS: tuple[str, ...] = ("O3", "O4", "O6", "N2", "O7")
SUGAR_COMPS: frozenset[str] = frozenset({"NAG", "BMA", "MAN", "GAL", "FUC"})

# ---------------- Stem-Context Target Definitions ----------------
STEM_CONTEXT_SPECS: dict[str, dict[str, Any]] = {
    "opt1a_ctx": {
        "chains": ("D", "F", "H", "K", "N"),
        "stem_chains": ("D", "F"),
        "distal_chains": ("H", "K", "N"),
        "distal_hotspot_chains": ("K", "N"),
        "gal_chains": ("N",),
        "expected_atoms": 61,
        "expected_bonds": 65,
        "n_rfd4_replicates": 12,
        "rfd4_seed_base": 5101,
        "af3_states": {
            "pos": (
                "D-F-H-K-N",
                (
                    ("D", "NAG", "ROOT", ""),
                    ("F", "BMA", "D", "O4"),
                    ("H", "MAN", "F", "O6"),
                    ("K", "NAG", "H", "O2"),
                    ("N", "GAL", "K", "O4"),
                ),
            ),
            "neg1": (
                "D-F-H-K",
                (
                    ("D", "NAG", "ROOT", ""),
                    ("F", "BMA", "D", "O4"),
                    ("H", "MAN", "F", "O6"),
                    ("K", "NAG", "H", "O2"),
                ),
            ),
            "neg2": (
                "D-F-G-H",
                (
                    ("D", "NAG", "ROOT", ""),
                    ("F", "BMA", "D", "O4"),
                    ("G", "MAN", "F", "O3"),
                    ("H", "MAN", "F", "O6"),
                ),
            ),
        },
    },
    "opt1b_ctx": {
        "chains": ("F", "G", "I", "L", "J", "M"),
        "stem_chains": ("F",),
        "distal_chains": ("G", "I", "L", "J", "M"),
        "distal_hotspot_chains": ("I", "L", "J", "M"),
        "gal_chains": ("L", "M"),
        "expected_atoms": 72,
        "expected_bonds": 77,
        "n_rfd4_replicates": 8,
        "rfd4_seed_base": 5201,
        "af3_states": {
            "pos": (
                "F-G-I-L-J-M",
                (
                    ("F", "BMA", "ROOT", ""),
                    ("G", "MAN", "F", "O3"),
                    ("I", "NAG", "G", "O2"),
                    ("L", "GAL", "I", "O4"),
                    ("J", "NAG", "G", "O4"),
                    ("M", "GAL", "J", "O4"),
                ),
            ),
            "neg1": (
                "F-G-I-L",
                (
                    ("F", "BMA", "ROOT", ""),
                    ("G", "MAN", "F", "O3"),
                    ("I", "NAG", "G", "O2"),
                    ("L", "GAL", "I", "O4"),
                ),
            ),
            "neg2": (
                "F-G-H",
                (
                    ("F", "BMA", "ROOT", ""),
                    ("G", "MAN", "F", "O3"),
                    ("H", "MAN", "F", "O6"),
                ),
            ),
        },
    },
    "opt1a_v3": {
        "chains": cc.A3G3F_ALL_SUGAR_CHAINS,
        "stem_chains": cc.A3G3F_CORE_CHAINS,
        "distal_chains": ("H", "K", "N"),
        "distal_hotspot_chains": ("K", "N"),
        "gal_chains": ("N",),
        "branch_chains": ("D", "F", "H", "K", "N"),
        "expected_atoms": V3_A3G3F_EXPECTED_ATOMS,
        "expected_bonds": V3_COMPLEX_EXPECTED_BONDS,
        "n_rfd4_replicates": 15,
        "rfd4_seed_base": 6101,
        "af3_states": {
            "pos": (
                "D-F-H-K-N",
                (
                    ("D", "NAG", "ROOT", ""),
                    ("F", "BMA", "D", "O4"),
                    ("H", "MAN", "F", "O6"),
                    ("K", "NAG", "H", "O2"),
                    ("N", "GAL", "K", "O4"),
                ),
            ),
            "neg1": (
                "D-F-H-K",
                (
                    ("D", "NAG", "ROOT", ""),
                    ("F", "BMA", "D", "O4"),
                    ("H", "MAN", "F", "O6"),
                    ("K", "NAG", "H", "O2"),
                ),
            ),
            "neg2": (
                "D-F-G-H",
                (
                    ("D", "NAG", "ROOT", ""),
                    ("F", "BMA", "D", "O4"),
                    ("G", "MAN", "F", "O3"),
                    ("H", "MAN", "F", "O6"),
                ),
            ),
        },
    },
    "opt1b_v3": {
        "chains": cc.A3G3F_ALL_SUGAR_CHAINS,
        "stem_chains": cc.A3G3F_CORE_CHAINS,
        "distal_chains": ("G", "I", "L", "J", "M"),
        "distal_hotspot_chains": ("I", "L", "J", "M"),
        "gal_chains": ("L", "M"),
        "branch_chains": ("F", "G", "I", "L", "J", "M"),
        "expected_atoms": V3_A3G3F_EXPECTED_ATOMS,
        "expected_bonds": V3_COMPLEX_EXPECTED_BONDS,
        "n_rfd4_replicates": 15,
        "rfd4_seed_base": 6201,
        "af3_states": {
            "pos": (
                "F-G-I-L-J-M",
                (
                    ("F", "BMA", "ROOT", ""),
                    ("G", "MAN", "F", "O3"),
                    ("I", "NAG", "G", "O2"),
                    ("L", "GAL", "I", "O4"),
                    ("J", "NAG", "G", "O4"),
                    ("M", "GAL", "J", "O4"),
                ),
            ),
            "neg1": (
                "F-G-I-L",
                (
                    ("F", "BMA", "ROOT", ""),
                    ("G", "MAN", "F", "O3"),
                    ("I", "NAG", "G", "O2"),
                    ("L", "GAL", "I", "O4"),
                ),
            ),
            "neg2": (
                "F-G-H",
                (
                    ("F", "BMA", "ROOT", ""),
                    ("G", "MAN", "F", "O3"),
                    ("H", "MAN", "F", "O6"),
                ),
            ),
        },
    },
}

FOLD_SETTINGS: tuple[dict[str, Any], ...] = (
    {"fold_id": "cath_2_60_40", "cath_code": "2.60.40.x", "seg_min": 125, "seg_max": 155, "smoke_seed": 5001},
    {"fold_id": "cath_2_40_128", "cath_code": "2.40.128.x", "seg_min": 115, "seg_max": 145, "smoke_seed": 5002},
    {"fold_id": "cath_3_10_450", "cath_code": "3.10.450.x", "seg_min": 115, "seg_max": 145, "smoke_seed": 5003},
    {"fold_id": "cath_3_40_50", "cath_code": "3.40.50.x", "seg_min": 125, "seg_max": 165, "smoke_seed": 5004},
    {"fold_id": "unconstrained", "cath_code": "x.x.x.x", "seg_min": 125, "seg_max": 160, "smoke_seed": 5005},
)
FOLD_BY_ID: dict[str, dict[str, Any]] = {f["fold_id"]: f for f in FOLD_SETTINGS}

V3_FOLD_SETTINGS: tuple[dict[str, Any], ...] = (
    {"fold_id": "cath_3_10_450", "cath_code": "3.10.450.x", "seg_min": 115, "seg_max": 140, "smoke_seed": 6001},
    {"fold_id": "cath_2_60_40", "cath_code": "2.60.40.x", "seg_min": 120, "seg_max": 145, "smoke_seed": 6002},
    {"fold_id": "cath_2_40_128", "cath_code": "2.40.128.x", "seg_min": 115, "seg_max": 140, "smoke_seed": 6003},
)
V3_FOLD_BY_ID: dict[str, dict[str, Any]] = {f["fold_id"]: f for f in V3_FOLD_SETTINGS}

LECTIN_POCKET_BIAS: dict[str, float] = {
    "W": 1.5,
    "Y": 1.5,
    "N": 1.5,
    "Q": 1.5,
    "D": 1.2,
    "E": 1.2,
    "R": 1.0,
    "H": 1.0,
    "S": 0.8,
    "T": 0.8,
    "I": -3.0,
    "L": -3.0,
    "V": -2.5,
    "M": -2.0,
    "A": -1.5,
    "F": -0.5,
}

POCKET_POLAR_AAS: frozenset[str] = frozenset("DENQRKHST")
POCKET_ALIPHATIC_AAS: frozenset[str] = frozenset("ILVMA")
POCKET_DILUTION_FORBIDDEN_AAS: frozenset[str] = frozenset("ILVMAGCP")

AROMATIC_RING_ATOMS_WITH_HIS: dict[str, tuple[str, ...]] = {
    **hall_struct.AROMATIC_RING_ATOMS,
    "HIS": ("CG", "ND1", "CD2", "CE1", "NE2"),
}

_ENC_SPHERE_96: np.ndarray = cc._fibonacci_sphere(96)


# ---------------- Target Spec & AF3 JSON Builders ----------------
def get_stem_context_target_spec(target_option: str) -> dict[str, Any]:
    """Return stem/distal/AF3 specification for `opt1a_ctx` or `opt1b_ctx`."""
    key = str(target_option).strip()
    if key not in STEM_CONTEXT_SPECS:
        raise ValueError(f"Unsupported stem-context target_option={target_option!r}")
    return STEM_CONTEXT_SPECS[key]


def build_m1v2_state_glycan_spec(target_option: str, state_key: str) -> tuple[str, dict[str, Any]]:
    """Return `(label, {'nodes': ...})` for `pos`, `neg1`, or `neg2` stem-context AF3 counter-state."""
    spec = get_stem_context_target_spec(target_option)
    states = spec["af3_states"]
    if state_key not in states:
        raise ValueError(f"Unknown state_key={state_key!r} for target_option={target_option!r}")
    label, nodes = states[state_key]
    return label, {"nodes": nodes}


def build_m1v2_af3_json(
    *,
    name: str,
    binder_seq: str,
    target_option: str,
    state_key: str,
    seed: int = 1,
) -> dict[str, Any]:
    """Build AF3 v1 JSON for binder (`B`) + stem-context oligosaccharide (`C, D, ...`) with CCD + bondedAtomPairs."""
    b_seq = str(binder_seq).strip().upper()
    _, spec = build_m1v2_state_glycan_spec(target_option, state_key)
    nodes = spec["nodes"]

    sequences: list[dict[str, Any]] = [
        {
            "protein": {
                "id": "B",
                "sequence": b_seq,
                "unpairedMsa": f">B\n{b_seq}\n",
                "pairedMsa": "",
                "templates": [],
            }
        }
    ]
    chain_map: dict[str, str] = {}
    bonded_pairs: list[list[list[Any]]] = []
    for idx, (nid, ccd, parent_id, parent_atom) in enumerate(nodes):
        cid = chr(ord("C") + idx)
        chain_map[nid] = cid
        sequences.append({"ligand": {"id": cid, "ccdCodes": [ccd]}})
        if parent_id != "ROOT":
            bonded_pairs.append([[chain_map[parent_id], 1, parent_atom], [cid, 1, "C1"]])

    payload: dict[str, Any] = {
        "name": str(name).lower(),
        "modelSeeds": [int(seed)],
        "dialect": "alphafold3",
        "version": 1,
        "sequences": sequences,
    }
    if bonded_pairs:
        payload["bondedAtomPairs"] = bonded_pairs
    return payload


def build_m1v2_apo_af3_json(name: str, binder_seq: str, seed: int = 1) -> dict[str, Any]:
    """Build AF3 v1 JSON for apo monomer self-folding (`Chain B`, zero ligands, zero bondedAtomPairs)."""
    b_seq = str(binder_seq).strip().upper()
    return {
        "name": str(name).lower(),
        "modelSeeds": [int(seed)],
        "dialect": "alphafold3",
        "version": 1,
        "sequences": [
            {
                "protein": {
                    "id": "B",
                    "sequence": b_seq,
                    "unpairedMsa": f">B\n{b_seq}\n",
                    "pairedMsa": "",
                    "templates": [],
                }
            }
        ],
    }


# ---------------- RFD4 Annotated CIF Builder ----------------
def _build_m1v2_rfd4_annotated_cifs(
    arm2_a3g3f_cif: Path,
    prep_dir: Path,
) -> dict[str, Any]:
    """Build 10 RFD4 annotated CIFs (`2` stem-context targets x `5` CATH/length folds) and verify roundtrip."""
    import rfproteina.conditions  # noqa: F401
    from atomworks.enums import ChainType
    from atomworks.io import parse
    from atomworks.io.utils.annotator import ensure_annotations
    from atomworks.io.utils.atom_array_plus import as_atom_array_plus
    from atomworks.io.utils.io_utils import to_cif_file
    from atomworks.ml.conditions import C_CRD, C_IDX, C_SEQ
    from atomworks.ml.utils.expandable_segment import insert_expandable_segment
    from rfproteina.conditions import C_CATH, C_HB, C_HOT, C_PISTACK, C_RAS, HBondEnum, RasaEnum
    from rfproteina.conditions_reporting import sync_index_groups
    from rfproteina.inference_utils.condition_spec import load_condition_spec_inputs
    from rfproteina.utils.parse_presets import DISTILLATION

    prep_dir.mkdir(parents=True, exist_ok=True)
    parsed = parse(str(arm2_a3g3f_cif), config=DISTILLATION)
    aa_full = as_atom_array_plus(parsed["assemblies"]["1"][0])

    specs_out: dict[str, Any] = {}
    for opt in ("opt1a_ctx", "opt1b_ctx"):
        t_spec = get_stem_context_target_spec(opt)
        chains = t_spec["chains"]
        stem_chains = t_spec["stem_chains"]
        distal_hot = t_spec["distal_hotspot_chains"]
        exp_atoms = int(t_spec["expected_atoms"])
        exp_bonds = int(t_spec["expected_bonds"])

        base_sub = aa_full[np.isin(aa_full.chain_id, list(chains)) & (aa_full.element != "H")].copy()
        n_atoms = int(len(base_sub))
        n_bonds = int(len(base_sub.bonds.as_array())) if base_sub.bonds is not None else 0
        if n_atoms != exp_atoms or n_bonds != exp_bonds:
            raise ValueError(f"RFD4 {opt} sugar mismatch: atoms={n_atoms}/{exp_atoms}, bonds={n_bonds}/{exp_bonds}")

        specs_out[opt] = {}
        for fold in FOLD_SETTINGS:
            fold_id = str(fold["fold_id"])
            cath_code = str(fold["cath_code"])
            seg_min = int(fold["seg_min"])
            seg_max = int(fold["seg_max"])

            sub = base_sub.copy()
            sub = insert_expandable_segment(
                sub,
                seg_min=seg_min,
                seg_max=seg_max,
                new_chain=True,
                new_chain_id="B",
                new_chain_type=ChainType.POLYPEPTIDE_L,
            )
            ensure_annotations(sub, "is_protein", "is_ligand")
            sugar_heavy = sub.is_ligand & (sub.element != "H") & np.isfinite(sub.coord).all(axis=1)
            C_SEQ.set_annotation_from_ground_truth(sub, sugar_heavy)
            C_CRD.set_annotation_from_ground_truth(sub, sugar_heavy)

            distal_mask = sugar_heavy & np.isin(sub.chain_id, list(distal_hot))
            stem_mask = sugar_heavy & np.isin(sub.chain_id, list(stem_chains))
            if int((distal_mask & stem_mask).sum()) != 0 or int(distal_mask.sum()) == 0:
                raise AssertionError(f"Invalid distal/stem mask on {opt}/{fold_id}")

            C_HOT.set_annotation(sub, distal_mask)
            C_PISTACK.set_annotation(sub, distal_mask)

            hb_arr = np.full(sub.array_length(), int(HBondEnum.NONE), dtype=int)
            hb_arr[distal_mask] = int(HBondEnum.BOTH)
            C_HB.set_annotation(sub, hb_arr)

            ras_arr = np.full(sub.array_length(), int(RasaEnum.UNSPECIFIED), dtype=int)
            ras_arr[distal_mask] = int(RasaEnum.BURIED)
            C_RAS.set_annotation(sub, ras_arr)

            cath_arr = C_CATH.default_annotation(sub)
            cath_arr[sub.chain_id == "B"] = cath_code
            C_CATH.set_annotation(sub, cath_arr)

            C_IDX.set_annotation(sub, np.ones(sub.array_length(), dtype=bool))
            sync_index_groups(sub, preserve_manual_edits=True)

            cif_out = prep_dir / f"{opt}_{fold_id}_rfd4.cif"
            to_cif_file(sub, str(cif_out), save_standard_annotations=True, chain_disambiguation="chain_iid")

            # Verify exact roundtrip deserialization via RFD4 condition_spec loader
            reloaded = load_condition_spec_inputs([cif_out], as_annotated_cif=True)
            for cond in (C_CATH, C_HB, C_PISTACK, C_RAS, C_HOT):
                _ = cond.annotation(reloaded, default="generate")
                _ = cond.mask(reloaded, default="generate")
            stem_reloaded = np.isin(reloaded.chain_id, list(stem_chains))
            if int(C_HOT.mask(reloaded, default="generate")[stem_reloaded].sum()) != 0:
                raise AssertionError(f"Non-zero C_HOT on stem chains in {cif_out}")
            if int(C_RAS.mask(reloaded, default="generate")[stem_reloaded].sum()) != 0:
                raise AssertionError(f"Non-zero C_RAS on stem chains in {cif_out}")

            spec_out = prep_dir / f"{opt}_{fold_id}_rfd4_spec.yaml"
            spec_text = (
                f"m1v2_{opt}_{fold_id}:\n"
                f"  input: {cif_out}\n"
                f"  input_as_annotated_cif: true\n"
            )
            spec_out.write_text(spec_text, encoding="utf-8")
            specs_out[opt][fold_id] = {
                "cif": str(cif_out),
                "spec_yaml": str(spec_out),
                "cath_code": cath_code,
                "seg_min": seg_min,
                "seg_max": seg_max,
                "n_atoms": n_atoms,
                "n_bonds": n_bonds,
                "n_distal_hot": int(distal_mask.sum()),
                "n_stem_hot": 0,
            }
    return specs_out


def _build_m1v3_rfd4_annotated_cifs(
    arm2_a3g3f_cif: Path,
    prep_dir: Path,
) -> dict[str, Any]:
    """Build 6 `v3_steric` RFD4 annotated CIFs (`Sushi4 63 aa` + `12-sugar A3G3F` `146` atoms, NO `C_RAS=BURIED`)."""
    import rfproteina.conditions  # noqa: F401
    from atomworks.enums import ChainType
    from atomworks.io import parse
    from atomworks.io.utils.annotator import ensure_annotations
    from atomworks.io.utils.atom_array_plus import as_atom_array_plus
    from atomworks.io.utils.io_utils import to_cif_file
    from atomworks.ml.conditions import C_IDX, C_SEQ
    from atomworks.ml.utils.expandable_segment import insert_expandable_segment
    from rfproteina.conditions import C_CATH, C_CRDGRP, C_HB, C_HOT, C_PISTACK, C_RAS, HBondEnum, RasaEnum
    from rfproteina.conditions_reporting import sync_index_groups
    from rfproteina.inference_utils.condition_spec import load_condition_spec_inputs
    from rfproteina.utils.parse_presets import DISTILLATION

    prep_dir.mkdir(parents=True, exist_ok=True)
    parsed = parse(str(arm2_a3g3f_cif), config=DISTILLATION)
    aa_full = as_atom_array_plus(parsed["assemblies"]["1"][0])

    s4_lo, s4_hi = V3_SUSHI4_RES_RANGE
    s4_mask = (
        (aa_full.chain_id == "A")
        & (aa_full.res_id >= s4_lo)
        & (aa_full.res_id <= s4_hi)
        & (aa_full.element != "H")
    )
    sug_mask = np.isin(aa_full.chain_id, list(cc.A3G3F_ALL_SUGAR_CHAINS)) & (aa_full.element != "H")
    n_s4_atoms = int(s4_mask.sum())
    n_sug_atoms = int(sug_mask.sum())
    if n_s4_atoms != V3_SUSHI4_EXPECTED_ATOMS or n_sug_atoms != V3_A3G3F_EXPECTED_ATOMS:
        raise ValueError(
            f"v3_steric Sushi4/A3G3F atom mismatch: s4={n_s4_atoms}/{V3_SUSHI4_EXPECTED_ATOMS}, "
            f"sug={n_sug_atoms}/{V3_A3G3F_EXPECTED_ATOMS}"
        )
    base_sub = aa_full[s4_mask | sug_mask].copy()
    n_s4_res = len({int(r) for r in base_sub.res_id[base_sub.chain_id == "A"].tolist()})
    n_bonds = int(len(base_sub.bonds.as_array())) if base_sub.bonds is not None else 0
    if n_s4_res != 63 or n_bonds != V3_COMPLEX_EXPECTED_BONDS:
        raise ValueError(
            f"v3_steric Sushi4+A3G3F mismatch: s4_res={n_s4_res}/63, bonds={n_bonds}/{V3_COMPLEX_EXPECTED_BONDS}"
        )

    specs_out: dict[str, Any] = {}
    for opt in ("opt1a_v3", "opt1b_v3"):
        t_spec = get_stem_context_target_spec(opt)
        distal_hot_chains = t_spec["distal_hotspot_chains"]
        specs_out[opt] = {}

        for fold in V3_FOLD_SETTINGS:
            fold_id = str(fold["fold_id"])
            cath_code = str(fold["cath_code"])
            seg_min = int(fold["seg_min"])
            seg_max = int(fold["seg_max"])
            max_tokens = n_s4_res + n_sug_atoms + seg_max
            if max_tokens > V3_MAX_TOKENS:
                raise ValueError(f"v3_steric {opt}/{fold_id} exceeds token cap {max_tokens}>{V3_MAX_TOKENS}")

            sub = insert_expandable_segment(
                base_sub.copy(),
                seg_min=seg_min,
                seg_max=seg_max,
                new_chain=True,
                new_chain_id="B",
                new_chain_type=ChainType.POLYPEPTIDE_L,
            )
            ensure_annotations(sub, "is_protein", "is_ligand")

            target_prot = (sub.chain_id == "A") & sub.is_protein
            target_bb = target_prot & np.isin(sub.atom_name, ["N", "CA", "C", "O"]) & np.isfinite(sub.coord).all(axis=1)
            sugar_heavy = sub.is_ligand & (sub.element != "H") & np.isfinite(sub.coord).all(axis=1)

            C_SEQ.set_annotation_from_ground_truth(sub, target_prot | sugar_heavy)
            crd_groups = np.full(sub.array_length(), -1, dtype=np.int64)
            crd_groups[target_bb | sugar_heavy] = 1
            C_CRDGRP.set_annotation(sub, crd_groups)

            distal_hot = sugar_heavy & np.isin(sub.chain_id, list(distal_hot_chains))
            hb_mask = distal_hot & np.isin(sub.atom_name, list(V3_HBOND_SUGAR_ATOMS))
            pi_mask = distal_hot & np.isin(sub.atom_name, list(hall_struct.PYRANOSE_RING_ATOMS))
            if int(distal_hot.sum()) == 0 or int(hb_mask.sum()) == 0 or int(pi_mask.sum()) == 0:
                raise AssertionError(f"Empty v3_steric interaction masks on {opt}/{fold_id}")

            C_HOT.set_annotation(sub, distal_hot)
            hb_arr = np.full(sub.array_length(), int(HBondEnum.NONE), dtype=int)
            hb_arr[hb_mask] = int(HBondEnum.BOTH)
            C_HB.set_annotation(sub, hb_arr)
            C_PISTACK.set_annotation(sub, pi_mask)

            # Remove C_RAS=BURIED (keep UNSPECIFIED everywhere) to prevent over-sealed spheres
            ras_arr = np.full(sub.array_length(), int(RasaEnum.UNSPECIFIED), dtype=int)
            C_RAS.set_annotation(sub, ras_arr)

            cath_arr = C_CATH.default_annotation(sub)
            cath_arr[sub.chain_id == "B"] = cath_code
            C_CATH.set_annotation(sub, cath_arr)

            C_IDX.set_annotation(sub, np.ones(sub.array_length(), dtype=bool))
            sync_index_groups(sub, preserve_manual_edits=True)

            cif_out = prep_dir / f"{opt}_{fold_id}_rfd4.cif"
            to_cif_file(sub, str(cif_out), save_standard_annotations=True, chain_disambiguation="chain_iid")

            reloaded = load_condition_spec_inputs([cif_out], as_annotated_cif=True)
            ensure_annotations(reloaded, "is_ligand")
            non_target = (reloaded.chain_id == "A") | (
                reloaded.is_ligand & (~np.isin(reloaded.chain_id, list(distal_hot_chains)))
            )
            for cond in (C_HOT, C_HB, C_PISTACK):
                if int(cond.mask(reloaded, default="generate")[non_target].sum()) != 0:
                    raise AssertionError(f"Non-zero {cond.name} on Sushi4/stem/off-target in {cif_out}")
            if int(C_RAS.mask(reloaded, default="generate").sum()) != 0:
                raise AssertionError(f"Non-zero C_RAS in v3_steric CIF {cif_out}")

            spec_out = prep_dir / f"{opt}_{fold_id}_rfd4_spec.yaml"
            spec_text = (
                f"m1v3_{opt}_{fold_id}:\n"
                f"  input: {cif_out}\n"
                f"  input_as_annotated_cif: true\n"
            )
            spec_out.write_text(spec_text, encoding="utf-8")
            specs_out[opt][fold_id] = {
                "cif": str(cif_out),
                "spec_yaml": str(spec_out),
                "cath_code": cath_code,
                "seg_min": seg_min,
                "seg_max": seg_max,
                "max_tokens": max_tokens,
                "n_s4_atoms": n_s4_atoms,
                "n_sug_atoms": n_sug_atoms,
                "n_bonds": n_bonds,
                "n_crdgrp1": int((crd_groups == 1).sum()),
                "n_distal_hot": int(distal_hot.sum()),
                "n_hb": int(hb_mask.sum()),
                "n_pistack": int(pi_mask.sum()),
                "n_rasa_buried": 0,
            }
    return specs_out


# ---------------- Geometry, Secondary Structure & Pocket Embedding ----------------
def _split_complex_atoms(
    atoms: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split heavy atoms into `(target_prot_chainA, binder_chainB, sugar_atoms)`, keeping Chain A isolated."""
    target_prot: list[dict[str, Any]] = []
    binder: list[dict[str, Any]] = []
    sugars: list[dict[str, Any]] = []
    for a in atoms:
        ch = str(a["chain"])
        comp = str(a.get("comp") or "").upper()
        if ch == "B":
            binder.append(dict(a))
        elif ch == "A" and comp in cc.AA3_TO_1 and comp not in SUGAR_COMPS:
            target_prot.append(dict(a))
        else:
            sugars.append(dict(a))
    return target_prot, binder, sugars


def _resolve_sugar_roles(
    sugar_atoms: Sequence[Mapping[str, Any]],
    target_option: str,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Return `(stem_chains, distal_chains, gal_chains)` for v3 12-sugar, v2 stem-ctx, AF3, or 3-sugar CIFs."""
    s_chains = list(dict.fromkeys(str(a["chain"]) for a in sugar_atoms))
    opt = str(target_option).strip()
    if opt in ("opt1a_v3", "opt1a_ctx", "opt1a"):
        if "C" in s_chains and "N" in s_chains and len(s_chains) >= 10:
            return cc.A3G3F_CORE_CHAINS, ("H", "K", "N"), ("N",)
        if "D" in s_chains and "N" in s_chains:
            return ("D", "F"), ("H", "K", "N"), ("N",)
        if len(s_chains) == 5 and "C" in s_chains:
            return ("C", "D"), ("E", "F", "G"), ("G",)
        if len(s_chains) == 3:
            # 3-sugar LacNAc-Man calibration (C=MAN, D=NAG, E=GAL or H-K-N)
            return (), tuple(s_chains), (s_chains[-1],)
    elif opt in ("opt1b_v3", "opt1b_ctx", "opt1b"):
        if "C" in s_chains and "N" in s_chains and len(s_chains) >= 10:
            return cc.A3G3F_CORE_CHAINS, ("G", "I", "L", "J", "M"), ("L", "M")
        if "F" in s_chains and "M" in s_chains:
            return ("F",), ("G", "I", "L", "J", "M"), ("L", "M")
        if len(s_chains) == 6 and "C" in s_chains:
            return ("C",), ("D", "E", "F", "G", "H"), ("F", "H")
    # Generic fallback by residue comp == GAL
    gal_by_comp = tuple(dict.fromkeys(str(a["chain"]) for a in sugar_atoms if str(a["comp"]).upper() == "GAL"))
    if len(s_chains) >= 4:
        return (s_chains[0],), tuple(s_chains[1:]), gal_by_comp or (s_chains[-1],)
    return (), tuple(s_chains), gal_by_comp or (s_chains[-1:] if s_chains else ())


def _match_ctx_sugar_for_arm2_graft(
    cand_sugar: Sequence[Mapping[str, Any]],
    ref_arm2_atoms: Sequence[Mapping[str, Any]],
    target_option: str,
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    """Match candidate sugar heavy atoms onto `arm2_a3g3f_model.cif` for Kabsch grafting."""
    opt = str(target_option).strip()
    s_chains = list(dict.fromkeys(str(a["chain"]) for a in cand_sugar))
    if len(s_chains) >= 10 and "C" in s_chains and "N" in s_chains:
        align_order: tuple[str, ...] = cc.A3G3F_ALL_SUGAR_CHAINS
        branch_order: tuple[str, ...] = (
            ("D", "F", "H", "K", "N") if opt in ("opt1a_v3", "opt1a_ctx", "opt1a") else ("F", "G", "I", "L", "J", "M")
        )
    elif opt in ("opt1a_v3", "opt1a_ctx", "opt1a"):
        align_order = ("D", "F", "H", "K", "N") if len(s_chains) == 5 else ("H", "K", "N")
        branch_order = align_order
    elif opt in ("opt1b_v3", "opt1b_ctx", "opt1b"):
        align_order = ("F", "G", "I", "L", "J", "M") if len(s_chains) == 6 else ("G", "I", "L", "J", "M")
        branch_order = align_order
    else:
        raise ValueError(f"Unsupported target_option={target_option!r} for arm2 graft")

    mob, tgt = cc._match_sugar_atoms_for_kabsch(cand_sugar, ref_arm2_atoms, align_order)
    return branch_order, mob, tgt


def compute_arm2_ctx_graft_clash(
    binder_atoms: Sequence[Mapping[str, Any]],
    sugar_atoms: Sequence[Mapping[str, Any]],
    ref_arm2_atoms: Sequence[Mapping[str, Any]],
    *,
    target_option: str,
    clash_cutoff: float = 3.0,
) -> dict[str, Any]:
    """Superimpose stem-context candidate onto `arm2_a3g3f_model.cif` and count `< 3.0 A` heavy-atom clashes."""
    if not binder_atoms or not sugar_atoms or not ref_arm2_atoms:
        return {"arm2_graft_clash_3A": 0, "arm2_graft_rmsd": 0.0}

    s_chains = list(dict.fromkeys(str(a["chain"]) for a in sugar_atoms))
    if str(target_option).strip() in ("opt1a_ctx", "opt1a") and len(s_chains) == 3:
        gr = cc.graft_m1_onto_arm2_a3g3f(
            binder_atoms, sugar_atoms, ref_arm2_atoms, target_option="opt1a", clash_cutoff=clash_cutoff
        )
        return {
            "arm2_graft_clash_3A": int(gr["graft_total_clash_3A"]),
            "arm2_graft_rmsd": float(gr["graft_rmsd"]),
        }

    ref_order, mob, tgt = _match_ctx_sugar_for_arm2_graft(sugar_atoms, ref_arm2_atoms, target_option)
    rot, trans, graft_rmsd = cc.kabsch_align(mob, tgt)
    b_xyz = np.asarray([a["xyz"] for a in binder_atoms], dtype=np.float64)
    b_al = b_xyz @ rot + trans

    ref_set = set(ref_order)
    prot_xyz = np.asarray([a["xyz"] for a in ref_arm2_atoms if str(a["chain"]) == "A"], dtype=np.float64)
    other_sug_xyz = np.asarray(
        [
            a["xyz"]
            for a in ref_arm2_atoms
            if str(a["chain"]) in set(cc.A3G3F_ALL_SUGAR_CHAINS) and str(a["chain"]) not in ref_set
        ],
        dtype=np.float64,
    )
    c_prot = cc.pair_clash_count(b_al, prot_xyz, cutoff=float(clash_cutoff)) if len(prot_xyz) else 0
    c_sug = cc.pair_clash_count(b_al, other_sug_xyz, cutoff=float(clash_cutoff)) if len(other_sug_xyz) else 0
    return {
        "arm2_graft_clash_3A": int(c_prot + c_sug),
        "arm2_graft_rmsd": round(float(graft_rmsd), 4),
    }


def _infer_target_option_from_sugars(sugar_atoms: Sequence[Mapping[str, Any]]) -> str:
    s_chains = list(dict.fromkeys(str(a["chain"]) for a in sugar_atoms))
    if len(s_chains) >= 10:
        return "opt1a_v3"
    if len(s_chains) == 6:
        return "opt1b_ctx"
    if len(s_chains) == 5:
        return "opt1a_ctx"
    return "opt1a"


def compute_full_bare_graft_clash(
    binder_atoms: Sequence[Mapping[str, Any]],
    sug_atoms: Sequence[Mapping[str, Any]],
    arm2_atoms: Sequence[Mapping[str, Any]],
    full_bare_atoms: Sequence[Mapping[str, Any]],
    *,
    target_option: str | None = None,
    hv_cutoff: float = 3.0,
) -> int:
    """Project binder onto `994-aa` `full_bare_model.cif` via `arm2` sugar + `Sushi4` (`139..201`->`549..611`) and count clashes."""
    if not binder_atoms or not sug_atoms or not arm2_atoms or not full_bare_atoms:
        return 0

    b_xyz = np.asarray([a["xyz"] for a in binder_atoms], dtype=np.float64)
    opt = str(target_option).strip() if target_option else _infer_target_option_from_sugars(sug_atoms)
    s_chains = list(dict.fromkeys(str(a["chain"]) for a in sug_atoms))

    # Step 1: align candidate binder+sugars into arm2_a3g3f frame
    if opt in ("opt1a_ctx", "opt1a") and len(s_chains) == 3:
        prot_all = np.asarray([a["xyz"] for a in arm2_atoms if str(a["chain"]) == "A"], dtype=np.float64)
        best_arm2: tuple[int, float, np.ndarray] | None = None
        for _, ref_chains in cc.OPT1A_GRAFTS:
            mob, tgt = cc._match_sugar_atoms_for_kabsch(sug_atoms, arm2_atoms, ref_chains)
            rot_s, trans_s, rmsd_s = cc.kabsch_align(mob, tgt)
            b_al = b_xyz @ rot_s + trans_s
            c_p = cc.pair_clash_count(b_al, prot_all, cutoff=float(hv_cutoff)) if len(prot_all) else 0
            key = (c_p, float(rmsd_s))
            if best_arm2 is None or key < (best_arm2[0], best_arm2[1]):
                best_arm2 = (c_p, float(rmsd_s), b_al)
        b_arm2 = best_arm2[2] if best_arm2 is not None else b_xyz
    else:
        _, mob, tgt = _match_ctx_sugar_for_arm2_graft(sug_atoms, arm2_atoms, opt)
        rot_s, trans_s, _ = cc.kabsch_align(mob, tgt)
        b_arm2 = b_xyz @ rot_s + trans_s

    # Step 2: align arm2 Sushi4 (139..201) CA -> full_bare Sushi4 (549..611) CA
    a2_lo, a2_hi = cc.ARM2_S4_RANGE
    fb_lo, fb_hi = cc.FULL_BARE_S4_RANGE
    arm2_s4_ca = {
        int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64)
        for a in arm2_atoms
        if str(a["chain"]) == "A" and str(a["atom"]).strip() == "CA" and a2_lo <= int(a["resnum"]) <= a2_hi
    }
    fb_s4_ca = {
        int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64)
        for a in full_bare_atoms
        if str(a["chain"]) == "A" and str(a["atom"]).strip() == "CA" and fb_lo <= int(a["resnum"]) <= fb_hi
    }
    common_k = [k for k in range(a2_hi - a2_lo + 1) if (a2_lo + k) in arm2_s4_ca and (fb_lo + k) in fb_s4_ca]
    if len(common_k) < 3:
        raise ValueError(f"Insufficient Sushi4 CA pairs ({len(common_k)}) for arm2->full_bare alignment")
    rot_fb, trans_fb, _ = cc.kabsch_align(
        np.asarray([arm2_s4_ca[a2_lo + k] for k in common_k], dtype=np.float64),
        np.asarray([fb_s4_ca[fb_lo + k] for k in common_k], dtype=np.float64),
    )
    b_fb = b_arm2 @ rot_fb + trans_fb

    # Step 3: count < hv_cutoff heavy-atom clashes against ALL 994-aa full_bare Chain A (bbox pre-filter)
    fb_prot = np.asarray([a["xyz"] for a in full_bare_atoms if str(a["chain"]) == "A"], dtype=np.float64)
    if len(fb_prot) == 0:
        return 0
    pad = float(hv_cutoff) + 0.5
    b_lo = b_fb.min(axis=0) - pad
    b_hi = b_fb.max(axis=0) + pad
    in_box = np.all((fb_prot >= b_lo[None, :]) & (fb_prot <= b_hi[None, :]), axis=1)
    fb_near = fb_prot[in_box]
    if len(fb_near) == 0:
        return 0
    return cc.pair_clash_count(b_fb, fb_near, cutoff=float(hv_cutoff))


_dihedral_deg = cc._dihedral_deg


def compute_ss_fractions(binder_atoms: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Compute `(helix_frac, sheet_frac, loop_frac)` on Chain B from backbone geometry."""
    by_res: dict[int, dict[str, np.ndarray]] = {}
    for a in binder_atoms:
        an = str(a["atom"]).strip()
        if an in ("N", "CA", "C", "O"):
            by_res.setdefault(int(a["resnum"]), {})[an] = np.asarray(a["xyz"], dtype=np.float64)
    resids = sorted(by_res)
    n_res = len(resids)
    if n_res == 0:
        return {"helix_frac": 0.0, "sheet_frac": 0.0, "loop_frac": 0.0}

    helix_count = 0
    sheet_count = 0
    for idx, r in enumerate(resids):
        cur = by_res[r]
        if not all(k in cur for k in ("N", "CA", "C")):
            continue
        phi = (
            _dihedral_deg(by_res[resids[idx - 1]]["C"], cur["N"], cur["CA"], cur["C"])
            if idx > 0 and "C" in by_res[resids[idx - 1]]
            else -65.0
        )
        psi = (
            _dihedral_deg(cur["N"], cur["CA"], cur["C"], by_res[resids[idx + 1]]["N"])
            if idx + 1 < n_res and "N" in by_res[resids[idx + 1]]
            else -40.0
        )
        if -120.0 <= phi <= -25.0 and -80.0 <= psi <= 15.0:
            helix_count += 1
        elif -175.0 <= phi <= -60.0 and (65.0 <= psi <= 180.0 or -180.0 <= psi <= -140.0):
            sheet_count += 1

    h_frac = helix_count / n_res
    s_frac = sheet_count / n_res
    l_frac = max(0.0, 1.0 - h_frac - s_frac)
    return {
        "helix_frac": round(float(h_frac), 4),
        "sheet_frac": round(float(s_frac), 4),
        "loop_frac": round(float(l_frac), 4),
    }


def get_pocket_residues(
    binder_atoms: Sequence[Mapping[str, Any]],
    sugar_atoms: Sequence[Mapping[str, Any]],
    *,
    target_option: str,
    cutoff: float = 5.0,
) -> list[int]:
    """Return sorted binder residue numbers with >=1 heavy atom within `cutoff` A of distal sugar atoms."""
    if not binder_atoms or not sugar_atoms:
        return []
    _, distal_chains, _ = _resolve_sugar_roles(sugar_atoms, target_option)
    d_set = set(distal_chains)
    d_xyz = np.asarray([a["xyz"] for a in sugar_atoms if str(a["chain"]) in d_set], dtype=np.float64)
    if len(d_xyz) == 0:
        return []
    b_xyz = np.asarray([a["xyz"] for a in binder_atoms], dtype=np.float64)
    min_d = np.linalg.norm(b_xyz[:, None, :] - d_xyz[None, :, :], axis=-1).min(axis=1)
    res_set = {int(binder_atoms[i]["resnum"]) for i in np.where(min_d <= float(cutoff))[0].tolist()}
    return sorted(res_set)


def evaluate_pocket_embedding(
    binder_atoms: Sequence[Mapping[str, Any]],
    sugar_atoms: Sequence[Mapping[str, Any]],
    *,
    target_option: str,
    ref_arm2_atoms: Sequence[Mapping[str, Any]] | None = None,
    ref_full_bare_atoms: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute pocket embedding, SASA burial, octants, enclosure, CH-pi, H-bonds, BUNS, and clashes."""
    # Ensure Chain A target protein is never conflated with Chain B binder
    if any(str(a.get("chain")) == "B" for a in binder_atoms):
        binder_atoms = [a for a in binder_atoms if str(a.get("chain")) == "B"]
    sugar_atoms = [
        a
        for a in sugar_atoms
        if not (str(a.get("chain")) == "A" and str(a.get("comp") or "").upper() in cc.AA3_TO_1)
    ]

    if not binder_atoms or not sugar_atoms:
        return {
            "f_bur_distal": 0.0,
            "f_bur_gal": 0.0,
            "dSASA_distal": 0.0,
            "dSASA_prot": 0.0,
            "octants": 0,
            "enclosure": 0.0,
            "n_pocket_res_5A": 0,
            "n_sugar_contacts": 0,
            "ch_pi_count": 0,
            "glycan_hbonds": 0,
            "lig_buns": 0,
            "stem_clash_3A": 0,
            "arm2_graft_clash_3A": 0,
            "arm2_graft_rmsd": 0.0,
            "full_bare_clash_3A": 0 if ref_full_bare_atoms is not None else "",
        }

    stem_chains, distal_chains, gal_chains = _resolve_sugar_roles(sugar_atoms, target_option)
    stem_set = set(stem_chains)
    distal_set = set(distal_chains)
    gal_set = set(gal_chains)

    s_coords = np.asarray([a["xyz"] for a in sugar_atoms], dtype=np.float64)
    s_els = [str(a.get("el") or "C").upper() for a in sugar_atoms]
    b_coords = np.asarray([a["xyz"] for a in binder_atoms], dtype=np.float64)
    b_els = [str(a.get("el") or "C").upper() for a in binder_atoms]

    # Exact sugar SASA free vs bound (probe 1.4 A, 96 Fibonacci sphere pts)
    sasa_sug_free = cc.shrake_rupley_atom_sasa(s_coords, s_els, probe_radius=1.4, n_points=96)
    # Only binder atoms within 12 A of sugar can occlude sugar SASA (exact equivalence)
    d_bs = np.linalg.norm(b_coords[:, None, :] - s_coords[None, :, :], axis=-1)
    near_b_mask = d_bs.min(axis=1) <= 12.0
    near_b_idx = np.where(near_b_mask)[0].tolist()
    if near_b_idx:
        nb_coords = b_coords[near_b_idx]
        nb_els = [b_els[i] for i in near_b_idx]
        sasa_sug_bnd = cc.shrake_rupley_atom_sasa(
            np.vstack([s_coords, nb_coords]),
            s_els + nb_els,
            probe_radius=1.4,
            n_points=96,
        )[: len(sugar_atoms)]
    else:
        sasa_sug_bnd = sasa_sug_free.copy()

    distal_idx = [i for i, a in enumerate(sugar_atoms) if str(a["chain"]) in distal_set]
    gal_idx = [
        i
        for i, a in enumerate(sugar_atoms)
        if (str(a["chain"]) in distal_set and str(a.get("comp") or "").upper() == "GAL")
    ]
    if not gal_idx:
        gal_idx = [i for i, a in enumerate(sugar_atoms) if str(a["chain"]) in gal_set]

    if distal_idx:
        free_d = float(sasa_sug_free[distal_idx].sum())
        bnd_d = float(sasa_sug_bnd[distal_idx].sum())
        dsasa_distal = max(0.0, free_d - bnd_d)
        f_bur_distal = (dsasa_distal / free_d) if free_d > 1e-6 else 0.0
    else:
        dsasa_distal = 0.0
        f_bur_distal = 0.0

    if gal_idx:
        free_g = float(sasa_sug_free[gal_idx].sum())
        bnd_g = float(sasa_sug_bnd[gal_idx].sum())
        f_bur_gal = max(0.0, 1.0 - (bnd_g / free_g)) if free_g > 1e-6 else 0.0
    else:
        f_bur_gal = 0.0

    # Protein dSASA: evaluate binder atoms within 10 A of sugar + their 8 A protein neighbors (<= 18 A)
    prot_eval_mask = d_bs.min(axis=1) <= 10.0
    if prot_eval_mask.any():
        eval_idx = np.where(prot_eval_mask)[0].tolist()
        eval_coords = b_coords[eval_idx]
        d_bb = np.linalg.norm(b_coords[:, None, :] - eval_coords[None, :, :], axis=-1).min(axis=1)
        shell_idx = np.where(d_bb <= 8.0)[0].tolist()
        pos_in_shell = {orig: pos for pos, orig in enumerate(shell_idx)}
        eval_sub_pos = [pos_in_shell[orig] for orig in eval_idx]
        sh_coords = b_coords[shell_idx]
        sh_els = [b_els[i] for i in shell_idx]
        sasa_p_free = cc.shrake_rupley_atom_sasa(sh_coords, sh_els, probe_radius=1.4, n_points=96)
        sasa_p_bnd = cc.shrake_rupley_atom_sasa(
            np.vstack([sh_coords, s_coords]), sh_els + s_els, probe_radius=1.4, n_points=96
        )[: len(sh_coords)]
        dsasa_prot = max(0.0, float(sasa_p_free[eval_sub_pos].sum() - sasa_p_bnd[eval_sub_pos].sum()))
    else:
        dsasa_prot = 0.0

    # Octants (<= 6.0 A of distal centroid) & Enclosure (<= 11.0 A, cos >= 0.70 on 96 rays)
    distal_coords = s_coords[distal_idx] if distal_idx else s_coords
    distal_cent = distal_coords.mean(axis=0)
    rel = b_coords - distal_cent[None, :]
    norms = np.linalg.norm(rel, axis=1)

    near6 = rel[norms <= 6.0]
    octants = len({(int(v[0] >= 0.0), int(v[1] >= 0.0), int(v[2] >= 0.0)) for v in near6})

    ray_mask = (norms > 1e-6) & (norms <= 11.0)
    if ray_mask.any():
        u_b = rel[ray_mask] / norms[ray_mask, None]
        dots = u_b @ _ENC_SPHERE_96.T
        enclosure = float((dots.max(axis=0) >= 0.70).mean())
    else:
        enclosure = 0.0

    # Pocket residues within 5.0 A & sugar contacts within 4.5 A of distal sugar atoms
    d_b_dist = d_bs[:, distal_idx] if distal_idx else d_bs
    n_pocket_res_5a = len({int(binder_atoms[i]["resnum"]) for i in np.where(d_b_dist.min(axis=1) <= 5.0)[0].tolist()})
    n_sugar_contacts = int((d_b_dist.min(axis=1) <= 4.5).sum())

    # CH-pi count: Trp/Tyr/Phe/His ring centroid <= 5.0 A of distal pyranose ring (C1-C5, O5)
    sugar_rings: list[np.ndarray] = []
    for ch in distal_chains:
        r_pts = np.asarray(
            [
                a["xyz"]
                for a in sugar_atoms
                if str(a["chain"]) == ch and str(a["atom"]).strip() in hall_struct.PYRANOSE_RING_ATOMS
            ],
            dtype=np.float64,
        )
        if len(r_pts) >= 4:
            sugar_rings.append(r_pts.mean(axis=0))
    by_res_arom: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    for a in binder_atoms:
        comp = str(a["comp"]).upper()
        if comp in AROMATIC_RING_ATOMS_WITH_HIS:
            by_res_arom.setdefault((int(a["resnum"]), comp), {})[str(a["atom"]).strip()] = np.asarray(
                a["xyz"], dtype=np.float64
            )
    ch_pi_count = 0
    if sugar_rings:
        for (_, comp), amap in by_res_arom.items():
            pts = [amap[an] for an in AROMATIC_RING_ATOMS_WITH_HIS[comp] if an in amap]
            if len(pts) >= 4:
                acent = np.mean(pts, axis=0)
                if any(float(np.linalg.norm(acent - scent)) <= 5.0 for scent in sugar_rings):
                    ch_pi_count += 1

    # Glycan H-bonds (protein N/O to sugar N/O <= 3.5 A) & ligand BUNS
    b_no = np.asarray([a["xyz"] for i, a in enumerate(binder_atoms) if b_els[i] in ("N", "O")], dtype=np.float64)
    s_no_idx = [i for i in range(len(sugar_atoms)) if s_els[i] in ("N", "O")]
    if len(b_no) > 0 and s_no_idx:
        s_no = s_coords[s_no_idx]
        d_hb = np.linalg.norm(b_no[:, None, :] - s_no[None, :, :], axis=-1)
        glycan_hbonds = int((d_hb <= 3.5).sum())
    else:
        glycan_hbonds = 0

    lig_buns = 0
    for i in distal_idx:
        if s_els[i] not in ("N", "O"):
            continue
        if float(sasa_sug_free[i]) >= 5.0 and float(sasa_sug_bnd[i]) < 2.0:
            if len(b_no) == 0 or float(np.linalg.norm(b_no - s_coords[i][None, :], axis=1).min()) > 3.5:
                lig_buns += 1

    # Stem clashes (< 3.0 A) & arm2 graft clashes
    if stem_set:
        stem_coords = np.asarray([a["xyz"] for a in sugar_atoms if str(a["chain"]) in stem_set], dtype=np.float64)
        stem_clash_3a = cc.pair_clash_count(b_coords, stem_coords, cutoff=3.0) if len(stem_coords) else 0
    else:
        stem_clash_3a = 0

    if ref_arm2_atoms is not None:
        gr = compute_arm2_ctx_graft_clash(
            binder_atoms, sugar_atoms, ref_arm2_atoms, target_option=target_option, clash_cutoff=3.0
        )
        arm2_clash = int(gr["arm2_graft_clash_3A"])
        arm2_rmsd = float(gr["arm2_graft_rmsd"])
    else:
        arm2_clash = 0
        arm2_rmsd = 0.0

    if ref_arm2_atoms is not None and ref_full_bare_atoms is not None:
        fb_clash: int | str = compute_full_bare_graft_clash(
            binder_atoms,
            sugar_atoms,
            ref_arm2_atoms,
            ref_full_bare_atoms,
            target_option=target_option,
            hv_cutoff=3.0,
        )
    else:
        fb_clash = ""

    return {
        "f_bur_distal": round(float(f_bur_distal), 4),
        "f_bur_gal": round(float(f_bur_gal), 4),
        "dSASA_distal": round(float(dsasa_distal), 2),
        "dSASA_prot": round(float(dsasa_prot), 2),
        "octants": int(octants),
        "enclosure": round(float(enclosure), 4),
        "n_pocket_res_5A": int(n_pocket_res_5a),
        "n_sugar_contacts": int(n_sugar_contacts),
        "ch_pi_count": int(ch_pi_count),
        "glycan_hbonds": int(glycan_hbonds),
        "lig_buns": int(lig_buns),
        "stem_clash_3A": int(stem_clash_3a),
        "arm2_graft_clash_3A": int(arm2_clash),
        "arm2_graft_rmsd": round(float(arm2_rmsd), 4),
        "full_bare_clash_3A": fb_clash,
    }


def _load_and_eval_struct(
    struct_path: Path,
    *,
    target_option: str,
    ref_arm2_atoms: Sequence[Mapping[str, Any]] | None,
    ref_full_bare_atoms: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    atoms = cc.parse_struct_heavy_atoms(struct_path)
    _, b_atoms, s_atoms = _split_complex_atoms(atoms)
    seq = cc.extract_chain_seq(b_atoms, "B")
    hyg = cc.count_seq_hygiene(seq)
    ss = compute_ss_fractions(b_atoms)
    glob = cc.compute_globularity_metrics(b_atoms, chain_id="B")
    emb = evaluate_pocket_embedding(
        b_atoms,
        s_atoms,
        target_option=target_option,
        ref_arm2_atoms=ref_arm2_atoms,
        ref_full_bare_atoms=ref_full_bare_atoms,
    )
    return {**hyg, **ss, **glob, **emb, "sequence": seq}


# ---------------- Stage P0: Calibration + Annotated CIF Prep ----------------
def cmd_stage_p0_calibrate(args: argparse.Namespace) -> int:
    """Build RFD4 annotated CIFs (`v2` or `v3_steric`) and run `evaluate_pocket_embedding` calibration."""
    run = Path(args.run)
    prep_dir = run / "prep"
    arm2_cif = Path(args.arm2_a3g3f_cif)
    ref_arm2_atoms = cc.parse_struct_heavy_atoms(arm2_cif)
    mode = str(getattr(args, "mode", "v2") or "v2")

    if not args.skip_rfd4_prep:
        if mode == "v3_steric":
            specs = _build_m1v3_rfd4_annotated_cifs(arm2_cif, prep_dir)
        else:
            specs = _build_m1v2_rfd4_annotated_cifs(arm2_cif, prep_dir)
        cc.write_manifest_json(prep_dir / "rfd4_prep_manifest.json", specs)

    calib_rows: list[dict[str, Any]] = []
    calib_targets = (
        ("wt_lectin_gal3c_c173s_lacnac", "WT_CALIB", "wt_lectin", Path(args.wt_lectin_cif)),
        (DEFAULT_S01_038_ID, "M1", "s01_038_3sug", Path(args.s01_038_cif)),
    )
    for cid, role, track, cpath in calib_targets:
        if not cpath.exists():
            LOG.warning("Calibration CIF missing: %s", cpath)
            continue
        metrics = _load_and_eval_struct(cpath, target_option="opt1a_ctx", ref_arm2_atoms=ref_arm2_atoms)
        calib_rows.append(
            {
                **cc.make_lineage_fields(
                    module_role=role,
                    parent_backbone_id=cid,
                    sequence_track=track,
                    parent_wt_id=cid,
                    oracle_seed=1,
                    seq=metrics["sequence"],
                ),
                "calibration_id": cid,
                "target_option": "opt1a_3sug",
                "struct_cif": str(cpath),
                **metrics,
            }
        )

    cc.write_lineage_tsv(run / "p0_calibration.tsv", calib_rows)
    LOG.info("Stage P0 complete: wrote %d calibration rows -> %s", len(calib_rows), run / "p0_calibration.tsv")
    return 0


# ---------------- Stage P1: 5-BB Smoke Check + 100-BB Stratified Generation ----------------
def _run_rfd4_generate_slot(
    *,
    rfd4_gen: str,
    rfd4_dir: Path,
    rfd4_data: str,
    spec_yaml: Path,
    out_dir: Path,
    num_replicates: int,
    batch_size: int,
    seed: int,
    run_name: str,
    log_path: Path,
) -> list[Path]:
    done_flag = out_dir / ".done_gen"
    if not done_flag.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            rfd4_gen,
            f"inputs={spec_yaml}",
            f"num_replicates={int(num_replicates)}",
            f"batch_size={int(batch_size)}",
            f"seed={int(seed)}",
            f"run_name_={run_name}",
            f"out_dir={out_dir}",
            "recycle_strategy=thinking_medium",
            "compile_lengths=null",
            "~metrics",
        ]
        env = dict(os.environ, DATA_PATH=rfd4_data)
        with log_path.open("w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, cwd=str(rfd4_dir), env=env, stdout=lf, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            raise RuntimeError(f"rfd4-generate failed (rc={proc.returncode}) for {run_name}; see {log_path}")
        done_flag.write_text("done\n", encoding="utf-8")
    return w10._collect_rfd4_cifs(out_dir)


def cmd_stage_p1_gen(args: argparse.Namespace) -> int:
    """Run smoke check + stratified RFD4 generation (`v2`: 5+100 BB; `v3_steric`: 3+90 BB)."""
    run = Path(args.run)
    prep_dir = run / "prep"
    p1_dir = run / "p1"
    smoke_root = p1_dir / "smoke"
    gen_root = p1_dir / "gen"
    rfd4_dir = Path(args.rfd4_dir)
    mode = str(getattr(args, "mode", "v2") or "v2")
    ref_arm2_cif = Path(getattr(args, "arm2_a3g3f_cif", w10.DEFAULT_ARM2_A3G3F_CIF))
    ref_arm2_atoms = cc.parse_struct_heavy_atoms(ref_arm2_cif) if ref_arm2_cif.exists() else None

    if mode == "v3_steric":
        folds = V3_FOLD_SETTINGS
        smoke_opt = "opt1a_v3"
        gen_opts = ("opt1a_v3", "opt1b_v3")
        batch_size = 3
        len_lo, len_hi = 115, 145
        tag_prefix = "m1v3"
        role_smoke = "M1_V3_SMOKE"
    else:
        folds = FOLD_SETTINGS
        smoke_opt = "opt1a_ctx"
        gen_opts = ("opt1a_ctx", "opt1b_ctx")
        batch_size = 4
        len_lo, len_hi = 115, 165
        tag_prefix = "m1v2"
        role_smoke = "M1_V2_SMOKE"

    # 1) Smoke check (1 per fold on opt1a_ctx or opt1a_v3)
    smoke_rows: list[dict[str, Any]] = []
    smoke_failed: list[str] = []
    for fold in folds:
        fid = str(fold["fold_id"])
        spec_yaml = prep_dir / f"{smoke_opt}_{fid}_rfd4_spec.yaml"
        out_d = smoke_root / f"{smoke_opt}_{fid}"
        cifs = _run_rfd4_generate_slot(
            rfd4_gen=args.rfd4_gen,
            rfd4_dir=rfd4_dir,
            rfd4_data=args.rfd4_data,
            spec_yaml=spec_yaml,
            out_dir=out_d,
            num_replicates=1,
            batch_size=1,
            seed=int(fold["smoke_seed"]),
            run_name=f"{tag_prefix}_smoke_{fid}",
            log_path=run / "logs" / f"p1_smoke_{fid}.log",
        )
        if not cifs:
            smoke_failed.append(f"{fid}:no_cif")
            continue
        atoms = cc.parse_struct_heavy_atoms(cifs[0])
        _, b_atoms, s_atoms = _split_complex_atoms(atoms)
        seq = cc.extract_chain_seq(b_atoms, "B")
        b_len = len(seq)
        ss = compute_ss_fractions(b_atoms)
        emb = evaluate_pocket_embedding(
            b_atoms, s_atoms, target_option=smoke_opt, ref_arm2_atoms=ref_arm2_atoms
        )
        len_ok = int(len_lo <= b_len <= len_hi and int(fold["seg_min"]) <= b_len <= int(fold["seg_max"]))
        if len_ok != 1:
            smoke_failed.append(f"{fid}:len={b_len}")
        smoke_rows.append(
            {
                **cc.make_lineage_fields(
                    module_role=role_smoke,
                    parent_backbone_id=f"smoke_{smoke_opt}_{fid}",
                    sequence_track="rfd4_raw",
                    oracle_seed=int(fold["smoke_seed"]),
                    seq=seq,
                ),
                "target_option": smoke_opt,
                "fold_id": fid,
                "cath_code": fold["cath_code"],
                "seg_min": fold["seg_min"],
                "seg_max": fold["seg_max"],
                "binder_len": b_len,
                "len_ok": len_ok,
                **ss,
                "f_bur_distal": emb["f_bur_distal"],
                "n_sugar_contacts": emb["n_sugar_contacts"],
                "arm2_graft_clash_3A": emb["arm2_graft_clash_3A"],
                "stem_clash_3A": emb["stem_clash_3A"],
                "lig_buns": emb["lig_buns"],
                "raw_struct": str(cifs[0]),
            }
        )

    cc.write_lineage_tsv(run / "stage_p1_smoke.tsv", smoke_rows)
    if smoke_failed or len(smoke_rows) < len(folds):
        raise RuntimeError(f"Stage P1 smoke check failed: {smoke_failed}")
    LOG.info("Stage P1 smoke check passed (%d/%d folds in [%d, %d])", len(smoke_rows), len(folds), len_lo, len_hi)
    if args.smoke_only:
        return 0

    # 2) Stratified generation: v2 = 60+40 (100 BB); v3_steric = 45+45 (90 BB)
    manifest_rows: list[dict[str, Any]] = []
    for opt in gen_opts:
        t_spec = get_stem_context_target_spec(opt)
        n_rep = int(t_spec["n_rfd4_replicates"])
        seed_base = int(t_spec["rfd4_seed_base"])
        for f_idx, fold in enumerate(folds):
            fid = str(fold["fold_id"])
            seed = seed_base + f_idx
            spec_yaml = prep_dir / f"{opt}_{fid}_rfd4_spec.yaml"
            out_d = gen_root / f"{opt}_{fid}"
            cifs = _run_rfd4_generate_slot(
                rfd4_gen=args.rfd4_gen,
                rfd4_dir=rfd4_dir,
                rfd4_data=args.rfd4_data,
                spec_yaml=spec_yaml,
                out_dir=out_d,
                num_replicates=n_rep,
                batch_size=batch_size,
                seed=seed,
                run_name=f"{tag_prefix}_{opt}_{fid}",
                log_path=run / "logs" / f"p1_gen_{opt}_{fid}.log",
            )
            for idx, cp in enumerate(cifs[:n_rep], 1):
                bb_id = f"{tag_prefix}_{opt}_{fid}_{idx:02d}"
                manifest_rows.append(
                    {
                        "parent_backbone_id": bb_id,
                        "target_option": opt,
                        "fold_id": fid,
                        "cath_code": fold["cath_code"],
                        "seed": seed,
                        "raw_struct": str(cp),
                    }
                )
    cc.write_manifest_json(p1_dir / "gen_manifest.json", manifest_rows)
    LOG.info("Stage P1 complete: indexed %d backbones -> %s", len(manifest_rows), p1_dir / "gen_manifest.json")
    return 0


# ---------------- Stage P2: Geometry Gate + Lectin-Biased LigandMPNN ----------------
def check_pre_mpnn_geometry_gate(metrics: Mapping[str, Any]) -> tuple[int, list[str]]:
    """Return `(pass_01, reasons)` for the strict pre-MPNN pocket geometry gate."""
    reasons: list[str] = []
    if float(metrics.get("f_bur_distal", 0.0)) < 0.50:
        reasons.append("f_bur_distal<0.50")
    if float(metrics.get("f_bur_gal", 0.0)) < 0.60:
        reasons.append("f_bur_gal<0.60")
    if int(metrics.get("octants", 0)) < 6:
        reasons.append("octants<6")
    if float(metrics.get("enclosure", 0.0)) < 0.78:
        reasons.append("enclosure<0.78")
    if int(metrics.get("stem_clash_3A", 0)) != 0:
        reasons.append("stem_clash_3A>0")
    if int(metrics.get("arm2_graft_clash_3A", 0)) != 0:
        reasons.append("arm2_graft_clash_3A>0")
    if int(metrics.get("n_pocket_res_5A", 0)) < 12:
        reasons.append("n_pocket_res_5A<12")
    glob_val = metrics.get("globularity_ok")
    if glob_val not in (None, "") and int(float(glob_val)) == 0:
        reasons.append("globularity_ok==0")
    return (1 if not reasons else 0), reasons


def _is_globular_bb_row(r: Mapping[str, Any]) -> bool:
    glob_raw = r.get("globularity_ok")
    return glob_raw in (None, "") or int(float(glob_raw)) == 1


def _v3_backbone_rank_key(r: Mapping[str, Any]) -> tuple[int, int, int, int, int, int, float]:
    """Rank `v3_steric` backbones prioritizing `globularity_ok==1`, `(arm2==0 & full_bare==0)`, `arm2==0`, `stem<=1`."""
    glob_ok = 1 if _is_globular_bb_row(r) else 0
    arm2_c = int(r.get("arm2_graft_clash_3A", 999))
    fb_raw = r.get("full_bare_clash_3A")
    fb_c = int(float(fb_raw)) if fb_raw not in (None, "") else arm2_c
    stem_c = int(r.get("stem_clash_3A", 999))
    f_bur = float(r.get("f_bur_distal", 0.0))
    f_gal = float(r.get("f_bur_gal", 0.0))
    buns = int(r.get("lig_buns", 99))
    octs = int(r.get("octants", 0))
    if arm2_c == 0 and fb_c == 0:
        clash_tier = 3
    elif arm2_c == 0:
        clash_tier = 2
    elif arm2_c <= 5 and fb_c <= 5:
        clash_tier = 1
    else:
        clash_tier = 0
    stem_ok = 1 if stem_c <= 1 else 0
    bur_window = 1 if 0.50 <= f_bur <= 0.85 else 0
    buns_ok = 1 if buns <= 2 else 0
    oct_ok = 1 if octs >= 5 else 0
    over_encap_pen = max(0.0, f_bur - 0.90) * 5.0
    score = (
        min(f_bur, 0.85)
        + f_gal
        + 0.05 * octs
        - 0.20 * buns
        - over_encap_pen
        - 0.02 * arm2_c
        - 0.01 * fb_c
        - 0.05 * stem_c
    )
    return (glob_ok, clash_tier, stem_ok, bur_window, buns_ok, oct_ok, round(score, 6))


def select_pre_mpnn_backbones(
    rows: Sequence[Mapping[str, Any]],
    *,
    max_strict: int = 30,
    max_per_fold: int = 6,
    min_strict_before_fallback: int = 20,
    fallback_top_k: int = 20,
    mode: str = "v2",
) -> tuple[list[dict[str, Any]], bool]:
    """Select <=30 balanced backbones (`v2` strict+fallback; `v3_steric` `(arm2==0 & full_bare==0)`-first)."""
    annotated = [dict(r) for r in rows]
    if str(mode) == "v3_steric":
        v3_pool = sorted(annotated, key=_v3_backbone_rank_key, reverse=True)
        picked_ids: set[str] = set()
        fold_counts: dict[str, int] = {}
        selected: list[dict[str, Any]] = []
        # Pass 1a: NEVER skip any globular (arm2==0 and full_bare==0) backbone
        for r in v3_pool:
            if len(selected) >= max_strict:
                break
            if not _is_globular_bb_row(r):
                continue
            arm2_c = int(r.get("arm2_graft_clash_3A", 999))
            fb_raw = r.get("full_bare_clash_3A")
            fb_c = int(float(fb_raw)) if fb_raw not in (None, "") else 0
            if arm2_c == 0 and fb_c == 0:
                r["selection_tier"] = "v3_arm2_fb_zero"
                r["selected_for_mpnn"] = 1
                selected.append(r)
                picked_ids.add(str(r["parent_backbone_id"]))
                fid = str(r.get("fold_id") or "")
                fold_counts[fid] = fold_counts.get(fid, 0) + 1
        # Pass 1b: NEVER skip any remaining globular arm2==0 backbone
        for r in v3_pool:
            if len(selected) >= max_strict:
                break
            if not _is_globular_bb_row(r):
                continue
            bid = str(r["parent_backbone_id"])
            if bid in picked_ids:
                continue
            if int(r.get("arm2_graft_clash_3A", 999)) == 0:
                r["selection_tier"] = "v3_arm2_zero"
                r["selected_for_mpnn"] = 1
                selected.append(r)
                picked_ids.add(bid)
                fid = str(r.get("fold_id") or "")
                fold_counts[fid] = fold_counts.get(fid, 0) + 1
        # Pass 2: fill remaining up to max_strict balanced across folds (<= max_per_fold_v3)
        v3_fold_cap = max(max_per_fold, 10)
        for r in v3_pool:
            if len(selected) >= max_strict:
                break
            bid = str(r["parent_backbone_id"])
            if bid in picked_ids:
                continue
            fid = str(r.get("fold_id") or "")
            if fold_counts.get(fid, 0) >= v3_fold_cap:
                continue
            arm2_c = int(r.get("arm2_graft_clash_3A", 999))
            r["selection_tier"] = "v3_arm2_le5" if arm2_c <= 5 else "v3_ranked"
            r["selected_for_mpnn"] = 1
            selected.append(r)
            picked_ids.add(bid)
            fold_counts[fid] = fold_counts.get(fid, 0) + 1
        # Pass 3: relax fold cap if still below min_strict_before_fallback
        if len(selected) < min(min_strict_before_fallback, len(v3_pool)):
            for r in v3_pool:
                if len(selected) >= min(max_strict, len(v3_pool)):
                    break
                bid = str(r["parent_backbone_id"])
                if bid in picked_ids:
                    continue
                r["selection_tier"] = "v3_ranked"
                r["selected_for_mpnn"] = 1
                selected.append(r)
                picked_ids.add(bid)
        return selected, False

    strict_pool = [r for r in annotated if int(r.get("pre_mpnn_strict_pass", 0)) == 1]

    def _score_strict(r: Mapping[str, Any]) -> tuple[float, int, float, float]:
        return (
            float(r.get("f_bur_distal", 0.0)) + float(r.get("f_bur_gal", 0.0)) + float(r.get("enclosure", 0.0)),
            int(r.get("octants", 0)),
            float(r.get("dSASA_distal", 0.0)),
            float(r.get("f_bur_distal", 0.0)),
        )

    strict_pool.sort(key=_score_strict, reverse=True)
    picked_ids = set()
    fold_counts = {}
    selected = []

    for r in strict_pool:
        fid = str(r.get("fold_id") or "")
        if fold_counts.get(fid, 0) >= max_per_fold:
            continue
        r["selection_tier"] = "strict"
        r["selected_for_mpnn"] = 1
        selected.append(r)
        picked_ids.add(str(r["parent_backbone_id"]))
        fold_counts[fid] = fold_counts.get(fid, 0) + 1
        if len(selected) >= max_strict:
            break

    used_fallback = False
    if len(selected) < min_strict_before_fallback:
        used_fallback = True
        fb_pool = [
            r
            for r in annotated
            if str(r["parent_backbone_id"]) not in picked_ids and int(r.get("stem_clash_3A", 999)) == 0
        ]
        fb_pool.sort(
            key=lambda r: (
                float(r.get("f_bur_distal", 0.0)),
                float(r.get("f_bur_gal", 0.0)),
                -int(r.get("arm2_graft_clash_3A", 0)),
                float(r.get("enclosure", 0.0)),
            ),
            reverse=True,
        )
        # Pass 1: respect fold balance <= max_per_fold
        for r in fb_pool:
            if len(selected) >= fallback_top_k:
                break
            fid = str(r.get("fold_id") or "")
            if fold_counts.get(fid, 0) >= max_per_fold:
                continue
            r["selection_tier"] = "fallback_top20_stem0"
            r["selected_for_mpnn"] = 1
            selected.append(r)
            picked_ids.add(str(r["parent_backbone_id"]))
            fold_counts[fid] = fold_counts.get(fid, 0) + 1
        # Pass 2: relax fold cap only if still below fallback_top_k
        if len(selected) < fallback_top_k:
            for r in fb_pool:
                if len(selected) >= fallback_top_k:
                    break
                if str(r["parent_backbone_id"]) in picked_ids:
                    continue
                r["selection_tier"] = "fallback_top20_stem0"
                r["selected_for_mpnn"] = 1
                selected.append(r)
                picked_ids.add(str(r["parent_backbone_id"]))

    return selected, used_fallback


def build_lectin_per_residue_bias_json(
    pocket_residues_1based: Sequence[int],
    out_path: Path | None = None,
    *,
    chain_id: str = "B",
    bias_map: Mapping[str, float] = LECTIN_POCKET_BIAS,
) -> dict[str, dict[str, float]]:
    """Build LigandMPNN `--bias_AA_per_residue` JSON dict `{B<res>: {AA: weight, ...}}`."""
    payload = {
        f"{chain_id}{int(r)}": {str(aa): float(w) for aa, w in bias_map.items()}
        for r in sorted({int(x) for x in pocket_residues_1based})
    }
    if out_path is not None:
        cc.write_manifest_json(out_path, payload)
    return payload


def _resolve_lig_mpnn_ckpt(mpnn_dir: Path, explicit_ckpt: str) -> str:
    rel = mpnn_dir / "model_params" / "ligandmpnn_v_32_010_25.pt"
    if rel.exists():
        return str(rel)
    if explicit_ckpt and Path(explicit_ckpt).exists():
        return str(explicit_ckpt)
    return w10.DEFAULT_LIG_MPNN_CKPT


def _write_clean_mpnn_input_pdb_for_mode(src_path: Path, out_pdb: Path) -> tuple[str, int]:
    """Write LigandMPNN PDB preserving Chain A (`Sushi4`, if present), Chain B (`1..L`), and sugar `HETATM`s."""
    atoms = cc.parse_struct_heavy_atoms(src_path)
    target_prot, b_atoms, s_atoms = _split_complex_atoms(atoms)
    if not b_atoms or not s_atoms:
        raise ValueError(f"Missing binder or sugar atoms in {src_path}")

    b_res_old = sorted({int(a["resnum"]) for a in b_atoms})
    b_remap = {old: idx for idx, old in enumerate(b_res_old, 1)}
    self_seq = cc.extract_chain_seq(b_atoms, "B")

    lines: list[str] = []
    serial = 1
    # Always write Chain A (Sushi4) BEFORE Chain B so FASTA parts[1] is Chain B
    for a in target_prot:
        lines.append(
            cc.format_pdb_line(
                serial=serial,
                atom_name=a["atom"],
                res_name=a["comp"],
                chain_id="A",
                res_seq=int(a["resnum"]),
                xyz=a["xyz"],
                element=a["el"],
                record="ATOM",
            )
        )
        serial += 1
    for a in b_atoms:
        lines.append(
            cc.format_pdb_line(
                serial=serial,
                atom_name=a["atom"],
                res_name=a["comp"],
                chain_id="B",
                res_seq=b_remap[int(a["resnum"])],
                xyz=a["xyz"],
                element=a["el"],
                record="ATOM",
            )
        )
        serial += 1
    for a in s_atoms:
        lines.append(
            cc.format_pdb_line(
                serial=serial,
                atom_name=a["atom"],
                res_name=a["comp"],
                chain_id=str(a["chain"]),
                res_seq=int(a["resnum"]),
                xyz=a["xyz"],
                element=a["el"],
                record="HETATM",
            )
        )
        serial += 1
    lines.append("END")
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return self_seq, len(b_res_old)


def _parse_mpnn_fasta_records(
    fa_path: Path,
    pdb_path: Path,
    out_dir: Path,
    *,
    binder_len: int | None = None,
) -> list[dict[str, Any]]:
    recs: list[tuple[str, str]] = []
    hdr: str | None = None
    buf: list[str] = []
    for raw in fa_path.read_text(encoding="utf-8").splitlines():
        ln = raw.strip()
        if not ln:
            continue
        if ln.startswith(">"):
            if hdr is not None:
                recs.append((hdr, "".join(buf)))
            hdr, buf = ln[1:], []
        else:
            buf.append(ln)
    if hdr is not None:
        recs.append((hdr, "".join(buf)))

    out: list[dict[str, Any]] = []
    for idx, (h, seq_all) in enumerate(recs[1:], 1):
        m = re.search(r"overall_confidence=([-+]?\d*\.?\d+)", h)
        conf = float(m.group(1)) if m else 0.0
        parts = [p.strip() for p in seq_all.split(":") if p.strip()]
        if len(parts) >= 2:
            if binder_len is not None and len(parts[1]) == binder_len:
                b_seq = parts[1]
            elif binder_len is not None and len(parts[0]) == binder_len:
                b_seq = parts[0]
            else:
                b_seq = parts[1]
        else:
            b_seq = parts[-1] if parts else ""
        m_id = re.search(r"id=(\d+)", h)
        sid = int(m_id.group(1)) if m_id else idx
        cand_packed = out_dir / "packed" / f"{pdb_path.stem}_packed_{sid}_1.pdb"
        cand_bb = out_dir / "backbones" / f"{pdb_path.stem}_{sid}.pdb"
        packed_p = cand_packed if cand_packed.exists() else (cand_bb if cand_bb.exists() else pdb_path)
        out.append({"conf": conf, "sequence": b_seq, "struct_pdb": str(packed_p)})
    return out


def _run_lectin_mpnn_single_bb(
    *,
    pdb_path: Path,
    out_dir: Path,
    binder_len: int,
    bias_json: Path,
    mpnn_py: str,
    mpnn_dir: Path,
    checkpoint: str,
    sc_checkpoint: str,
    seed: int,
) -> list[dict[str, Any]]:
    """Run LigandMPNN (`12` seqs/BB: `6` at `T=0.1` + `6` at `T=0.2`) with lectin pocket bias."""
    red = " ".join(f"B{i}" for i in range(1, binder_len + 1))
    all_cands: list[dict[str, Any]] = []
    for temp, t_seed in ((0.1, seed), (0.2, seed + 1000)):
        t_tag = f"T{str(temp).replace('.', '')}"
        sub_out = out_dir / t_tag
        fa = sub_out / "seqs" / f"{pdb_path.stem}.fa"
        if not fa.exists():
            sub_out.mkdir(parents=True, exist_ok=True)
            cmd = [
                mpnn_py,
                "run.py",
                "--model_type",
                "ligand_mpnn",
                "--checkpoint_ligand_mpnn",
                checkpoint,
                "--seed",
                str(t_seed),
                "--pdb_path",
                str(pdb_path),
                "--out_folder",
                str(sub_out),
                "--redesigned_residues",
                red,
                "--omit_AA",
                "CP",
                "--bias_AA",
                "C:-100,P:-100",
                "--ligand_mpnn_use_atom_context",
                "1",
                "--ligand_mpnn_cutoff_for_score",
                "6.0",
                "--number_of_batches",
                "1",
                "--batch_size",
                "6",
                "--temperature",
                str(temp),
            ]
            if bias_json.exists() and json.loads(bias_json.read_text(encoding="utf-8")):
                cmd.extend(["--bias_AA_per_residue", str(bias_json)])
            if sc_checkpoint and Path(sc_checkpoint).exists():
                cmd.extend(
                    [
                        "--pack_side_chains",
                        "1",
                        "--checkpoint_path_sc",
                        sc_checkpoint,
                        "--number_of_packs_per_design",
                        "1",
                    ]
                )
            env = dict(os.environ, OMP_NUM_THREADS="4")
            subprocess.run(cmd, cwd=str(mpnn_dir), env=env, check=True, capture_output=True, text=True)
        for rec in _parse_mpnn_fasta_records(fa, pdb_path, sub_out, binder_len=binder_len):
            rec["temperature"] = temp
            rec["oracle_seed"] = t_seed
            all_cands.append(rec)
    all_cands.sort(key=lambda x: -float(x["conf"]))
    return all_cands


def evaluate_pocket_sequence_composition(
    seq: str,
    pocket_residues_1based: Sequence[int],
) -> dict[str, Any]:
    """Compute `(W+Y)`, `polar(DENQRKHST)`, and `aliphatic(ILVMA)` fraction inside `5.0 A` pocket."""
    s = str(seq).strip().upper()
    hyg = cc.count_seq_hygiene(s)
    valid_pos = [int(r) - 1 for r in pocket_residues_1based if 1 <= int(r) <= len(s)]
    n_pok = len(valid_pos)
    if n_pok == 0:
        return {
            **hyg,
            "pocket_n_res": 0,
            "pocket_wy_cnt": 0,
            "pocket_polar_cnt": 0,
            "pocket_aliph_frac": 1.0,
            "pocket_comp_pass": 0,
        }
    pok_aas = [s[i] for i in valid_pos]
    wy_cnt = sum(1 for a in pok_aas if a in ("W", "Y"))
    polar_cnt = sum(1 for a in pok_aas if a in POCKET_POLAR_AAS)
    aliph_cnt = sum(1 for a in pok_aas if a in POCKET_ALIPHATIC_AAS)
    aliph_frac = aliph_cnt / n_pok
    comp_ok = int(
        hyg["hygiene_000_ok"] == 1
        and wy_cnt >= 2
        and polar_cnt >= 6
        and aliph_frac <= 0.25
    )
    return {
        **hyg,
        "pocket_n_res": n_pok,
        "pocket_wy_cnt": int(wy_cnt),
        "pocket_polar_cnt": int(polar_cnt),
        "pocket_aliph_frac": round(float(aliph_frac), 4),
        "pocket_comp_pass": comp_ok,
    }


def filter_mpnn_pocket_sequences(
    rows: Sequence[Mapping[str, Any]],
    *,
    max_total: int = 150,
    max_per_bb: int = 5,
) -> tuple[list[dict[str, Any]], bool]:
    """Select <=150 unique 0/0/0 sequences (<=5/BB) passing pocket composition, with logged fallback."""
    clean = [dict(r) for r in rows if int(r.get("hygiene_000_ok", 0)) == 1]

    def _rank_key(r: Mapping[str, Any]) -> tuple[int, float, float]:
        return (
            int(r.get("pocket_comp_pass", 0)),
            float(r.get("pocket_wy_cnt", 0)) + 0.5 * float(r.get("pocket_polar_cnt", 0)) - 4.0 * float(r.get("pocket_aliph_frac", 1.0)),
            float(r.get("mpnn_conf") or 0.0),
        )

    clean.sort(key=_rank_key, reverse=True)
    strict = [r for r in clean if int(r.get("pocket_comp_pass", 0)) == 1]

    picked: list[dict[str, Any]] = []
    bb_counts: dict[str, int] = {}
    seen_seqs: set[str] = set()

    for r in strict:
        seq = str(r["sequence"]).strip().upper()
        bb_id = str(r["parent_backbone_id"])
        if seq in seen_seqs or bb_counts.get(bb_id, 0) >= max_per_bb:
            continue
        r["selected_for_af3"] = 1
        r["mpnn_filter_tier"] = "strict_pocket_comp"
        picked.append(r)
        seen_seqs.add(seq)
        bb_counts[bb_id] = bb_counts.get(bb_id, 0) + 1
        if len(picked) >= max_total:
            break

    used_fallback = False
    if len(picked) < min(max_total, len(clean)):
        # Fill remaining per-BB slots (<= max_per_bb, <= max_total) with 0/0/0 fallback if strict was sparse
        if len(picked) == 0 or len(bb_counts) < len({str(r["parent_backbone_id"]) for r in clean}):
            used_fallback = True
            for r in clean:
                if len(picked) >= max_total:
                    break
                seq = str(r["sequence"]).strip().upper()
                bb_id = str(r["parent_backbone_id"])
                if seq in seen_seqs or bb_counts.get(bb_id, 0) >= max_per_bb:
                    continue
                r["selected_for_af3"] = 1
                r["mpnn_filter_tier"] = "fallback_hygiene_only"
                picked.append(r)
                seen_seqs.add(seq)
                bb_counts[bb_id] = bb_counts.get(bb_id, 0) + 1

    return picked, used_fallback


def _collect_p1_backbones(run: Path, *, mode: str = "v2") -> list[dict[str, Any]]:
    manifest_p = run / "p1" / "gen_manifest.json"
    if manifest_p.exists():
        return list(json.loads(manifest_p.read_text(encoding="utf-8")))
    rows: list[dict[str, Any]] = []
    if mode == "v3_steric":
        opts = ("opt1a_v3", "opt1b_v3")
        folds = V3_FOLD_SETTINGS
        prefix = "m1v3"
    else:
        opts = ("opt1a_ctx", "opt1b_ctx")
        folds = FOLD_SETTINGS
        prefix = "m1v2"
    for opt in opts:
        t_spec = get_stem_context_target_spec(opt)
        for f_idx, fold in enumerate(folds):
            fid = str(fold["fold_id"])
            out_d = run / "p1" / "gen" / f"{opt}_{fid}"
            for idx, cp in enumerate(w10._collect_rfd4_cifs(out_d)[: int(t_spec["n_rfd4_replicates"])], 1):
                rows.append(
                    {
                        "parent_backbone_id": f"{prefix}_{opt}_{fid}_{idx:02d}",
                        "target_option": opt,
                        "fold_id": fid,
                        "cath_code": fold["cath_code"],
                        "seed": int(t_spec["rfd4_seed_base"]) + f_idx,
                        "raw_struct": str(cp),
                    }
                )
    return rows


def _collect_extra_backbones(extra_dir: Path | None, extra_ids_csv: str) -> list[dict[str, Any]]:
    """Resolve optional extra backbone IDs (e.g. skipped v2 `arm2==0` backbones) from `extra_dir`."""
    wanted = [x.strip() for x in str(extra_ids_csv or "").split(",") if x.strip()]
    if not wanted or extra_dir is None or not extra_dir.exists():
        return []
    by_id: dict[str, dict[str, Any]] = {}
    for man_cand in (extra_dir / "gen_manifest.json", extra_dir.parent / "gen_manifest.json"):
        if man_cand.exists():
            for r in json.loads(man_cand.read_text(encoding="utf-8")):
                by_id[str(r["parent_backbone_id"])] = dict(r)
            break
    if not by_id:
        for opt in ("opt1a_ctx", "opt1b_ctx", "opt1a_v3", "opt1b_v3"):
            t_spec = get_stem_context_target_spec(opt)
            folds = V3_FOLD_SETTINGS if opt.endswith("_v3") else FOLD_SETTINGS
            prefix = "m1v3" if opt.endswith("_v3") else "m1v2"
            for f_idx, fold in enumerate(folds):
                fid = str(fold["fold_id"])
                out_d = extra_dir / f"{opt}_{fid}"
                for idx, cp in enumerate(w10._collect_rfd4_cifs(out_d), 1):
                    bid = f"{prefix}_{opt}_{fid}_{idx:02d}"
                    by_id[bid] = {
                        "parent_backbone_id": bid,
                        "target_option": opt,
                        "fold_id": fid,
                        "cath_code": fold["cath_code"],
                        "seed": int(t_spec["rfd4_seed_base"]) + f_idx,
                        "raw_struct": str(cp),
                    }
    out: list[dict[str, Any]] = []
    for bid in wanted:
        if bid in by_id and Path(by_id[bid]["raw_struct"]).exists():
            row = dict(by_id[bid])
            row["is_extra_backbone"] = 1
            out.append(row)
        else:
            LOG.warning("Requested extra backbone %s not found under %s", bid, extra_dir)
    return out


def cmd_stage_p2_mpnn(args: argparse.Namespace) -> int:
    """Evaluate RFD4 backbones (+ optional extra BBs), gate top <=30, run lectin-biased LigandMPNN, filter <=150."""
    run = Path(args.run)
    p2_dir = run / "p2"
    p2_dir.mkdir(parents=True, exist_ok=True)
    ref_arm2_atoms = cc.parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))
    fb_cif = Path(getattr(args, "full_bare_cif", "") or "")
    ref_full_bare_atoms = cc.parse_struct_heavy_atoms(fb_cif) if fb_cif.exists() else None
    fb_cif = Path(getattr(args, "full_bare_cif", "") or "")
    ref_full_bare_atoms = cc.parse_struct_heavy_atoms(fb_cif) if fb_cif.exists() else None
    mode = str(getattr(args, "mode", "v2") or "v2")
    role_prefix = "M1_V3" if mode == "v3_steric" else "M1_V2"

    bb_manifest = _collect_p1_backbones(run, mode=mode)
    extra_dir = Path(args.extra_backbones_dir) if getattr(args, "extra_backbones_dir", "") else None
    extra_bbs = _collect_extra_backbones(extra_dir, getattr(args, "extra_backbone_ids", ""))
    seen_bb = {str(x["parent_backbone_id"]) for x in bb_manifest}
    for ex in extra_bbs:
        if str(ex["parent_backbone_id"]) not in seen_bb:
            bb_manifest.append(ex)
            seen_bb.add(str(ex["parent_backbone_id"]))

    bb_rows: list[dict[str, Any]] = []
    for item in bb_manifest:
        bb_id = str(item["parent_backbone_id"])
        opt = str(item["target_option"])
        fid = str(item["fold_id"])
        cp = Path(item["raw_struct"])
        metrics = _load_and_eval_struct(
            cp,
            target_option=opt,
            ref_arm2_atoms=ref_arm2_atoms,
            ref_full_bare_atoms=ref_full_bare_atoms,
        )
        strict_ok, reasons = check_pre_mpnn_geometry_gate(metrics)
        bb_rows.append(
            {
                **cc.make_lineage_fields(
                    module_role=role_prefix,
                    parent_backbone_id=bb_id,
                    sequence_track="rfd4_raw",
                    oracle_seed=int(item.get("seed") or 1),
                    seq=metrics["sequence"],
                ),
                "target_option": opt,
                "fold_id": fid,
                "cath_code": item["cath_code"],
                "is_extra_backbone": int(item.get("is_extra_backbone") or 0),
                "raw_struct": str(cp),
                **metrics,
                "pre_mpnn_strict_pass": strict_ok,
                "pre_mpnn_fail_reasons": ";".join(reasons),
                "selected_for_mpnn": 0,
                "selection_tier": "rejected",
            }
        )

    selected_bbs, bb_fallback = select_pre_mpnn_backbones(bb_rows, mode=mode)
    if bb_fallback:
        LOG.warning("Pre-MPNN strict gate yielded <20 BBs; triggered fallback to top 20 stem_clash_3A==0 by f_bur_distal")
    sel_ids = {r["parent_backbone_id"]: r["selection_tier"] for r in selected_bbs}
    # Force-include any explicitly requested extra backbones (e.g. skipped v2 arm2==0) if not already picked
    for r in bb_rows:
        if r["parent_backbone_id"] in sel_ids:
            r["selected_for_mpnn"] = 1
            r["selection_tier"] = sel_ids[r["parent_backbone_id"]]
        elif int(r.get("is_extra_backbone") or 0) == 1:
            r["selected_for_mpnn"] = 1
            r["selection_tier"] = "extra_arm2_zero"
            selected_bbs.append(r)
    cc.write_lineage_tsv(run / "m1v2_backbone_metrics.tsv", bb_rows)

    mpnn_dir = Path(args.mpnn_dir)
    lig_ckpt = _resolve_lig_mpnn_ckpt(mpnn_dir, args.lig_mpnn_ckpt)
    all_mpnn_rows: list[dict[str, Any]] = []

    for r in selected_bbs:
        bb_id = str(r["parent_backbone_id"])
        opt = str(r["target_option"])
        fid = str(r["fold_id"])
        raw_p = Path(r["raw_struct"])
        mpnn_pdb = p2_dir / "mpnn_in" / f"{bb_id}.pdb"
        _, b_len = _write_clean_mpnn_input_pdb_for_mode(raw_p, mpnn_pdb)
        atoms_clean = cc.parse_struct_heavy_atoms(mpnn_pdb)
        _, b_clean, s_clean = _split_complex_atoms(atoms_clean)
        pok_res = get_pocket_residues(
            b_clean,
            s_clean,
            target_option=opt,
            cutoff=5.0,
        )
        bias_json = p2_dir / "mpnn_in" / f"{bb_id}_bias.json"
        build_lectin_per_residue_bias_json(pok_res, bias_json)

        seed = zlib.crc32(bb_id.encode()) % 100000
        cands = _run_lectin_mpnn_single_bb(
            pdb_path=mpnn_pdb,
            out_dir=p2_dir / "mpnn_out" / bb_id,
            binder_len=b_len,
            bias_json=bias_json,
            mpnn_py=args.mpnn_py,
            mpnn_dir=mpnn_dir,
            checkpoint=lig_ckpt,
            sc_checkpoint=args.sc_mpnn_ckpt,
            seed=seed,
        )
        for idx, c in enumerate(cands, 1):
            seq = str(c["sequence"]).strip().upper()
            if len(seq) != b_len:
                continue
            comp_m = evaluate_pocket_sequence_composition(seq, pok_res)
            all_mpnn_rows.append(
                {
                    **cc.make_lineage_fields(
                        module_role=role_prefix,
                        parent_backbone_id=bb_id,
                        sequence_track="ligand_mpnn_lectin",
                        oracle_seed=int(c["oracle_seed"]),
                        seq=seq,
                    ),
                    "design_id": f"{bb_id}_lmpnn{idx:02d}",
                    "target_option": opt,
                    "fold_id": fid,
                    "cath_code": r["cath_code"],
                    "temperature": c["temperature"],
                    "mpnn_conf": round(float(c["conf"]), 4),
                    "pocket_residues_5A": ",".join(str(x) for x in pok_res),
                    "bias_json": str(bias_json),
                    "struct_pdb": str(c["struct_pdb"]),
                    "selected_for_af3": 0,
                    "mpnn_filter_tier": "filtered_out",
                    **comp_m,
                }
            )

    shortlist, mpnn_fallback = filter_mpnn_pocket_sequences(all_mpnn_rows, max_total=150, max_per_bb=5)
    if mpnn_fallback:
        LOG.warning("Pre-AF3 MPNN pocket composition filter triggered 0/0/0 fallback for sparse backbones")
    sl_ids = {r["design_id"]: r["mpnn_filter_tier"] for r in shortlist}
    for r in all_mpnn_rows:
        if r["design_id"] in sl_ids:
            r["selected_for_af3"] = 1
            r["mpnn_filter_tier"] = sl_ids[r["design_id"]]

    cc.write_lineage_tsv(run / "m1v2_mpnn_screen.tsv", all_mpnn_rows)
    cc.write_lineage_tsv(p2_dir / "m1v2_af3_shortlist.tsv", shortlist)
    LOG.info(
        "Stage P2 complete: %d MPNN seqs, %d shortlisted for AF3 -> %s",
        len(all_mpnn_rows),
        len(shortlist),
        run / "m1v2_mpnn_screen.tsv",
    )
    return 0


# ---------------- Stage P3: Hot-JAX AF3 Stem-Context Screening ----------------
def compute_distal_ligand_rmsd_and_overlap(
    *,
    pred_cif: Path,
    ref_struct: Path,
    target_option: str,
    pocket_cutoff: float = 5.0,
) -> dict[str, Any]:
    """Compute `binder_CA_RMSD`, `ligand_distal_RMSD` (CA-aligned), and `pocket_overlap` (Jaccard)."""
    pred_atoms = cc.parse_struct_heavy_atoms(pred_cif)
    ref_atoms = cc.parse_struct_heavy_atoms(ref_struct)

    pred_ca = {int(a["resnum"]): a["xyz"] for a in pred_atoms if str(a["chain"]) == "B" and str(a["atom"]).strip() == "CA"}
    ref_ca = {int(a["resnum"]): a["xyz"] for a in ref_atoms if str(a["chain"]) == "B" and str(a["atom"]).strip() == "CA"}
    common_r = sorted(set(pred_ca) & set(ref_ca))
    binder_ca_rmsd = float("nan")
    lig_distal_rmsd = float("nan")

    if len(common_r) >= 3:
        p_ca = np.asarray([pred_ca[r] for r in common_r], dtype=np.float64)
        r_ca = np.asarray([ref_ca[r] for r in common_r], dtype=np.float64)
        rot, trans, binder_ca_rmsd = cc.kabsch_align(p_ca, r_ca)

        _, _, pred_sug = _split_complex_atoms(pred_atoms)
        _, _, ref_sug = _split_complex_atoms(ref_atoms)
        _, pred_distal_ch, _ = _resolve_sugar_roles(pred_sug, target_option)
        _, ref_distal_ch, _ = _resolve_sugar_roles(ref_sug, target_option)

        p_map: dict[tuple[int, str], np.ndarray] = {}
        r_map: dict[tuple[int, str], np.ndarray] = {}
        for idx, ch in enumerate(pred_distal_ch, 1):
            for a in pred_sug:
                if str(a["chain"]) == ch:
                    p_map[(idx, str(a["atom"]).strip())] = np.asarray(a["xyz"], dtype=np.float64)
        for idx, ch in enumerate(ref_distal_ch, 1):
            for a in ref_sug:
                if str(a["chain"]) == ch:
                    r_map[(idx, str(a["atom"]).strip())] = np.asarray(a["xyz"], dtype=np.float64)
        common_s = sorted(set(p_map) & set(r_map))
        if common_s:
            p_xyz = np.asarray([p_map[k] for k in common_s], dtype=np.float64) @ rot + trans
            r_xyz = np.asarray([r_map[k] for k in common_s], dtype=np.float64)
            lig_distal_rmsd = float(np.sqrt(((p_xyz - r_xyz) ** 2).sum(axis=1).mean()))

    _, pred_b, pred_s = _split_complex_atoms(pred_atoms)
    _, ref_b, ref_s = _split_complex_atoms(ref_atoms)
    pred_pok = set(get_pocket_residues(pred_b, pred_s, target_option=target_option, cutoff=pocket_cutoff))
    ref_pok = set(get_pocket_residues(ref_b, ref_s, target_option=target_option, cutoff=pocket_cutoff))
    union = pred_pok | ref_pok
    overlap = (len(pred_pok & ref_pok) / len(union)) if union else 0.0
    return {
        "binder_CA_RMSD": round(float(binder_ca_rmsd), 4) if not math.isnan(binder_ca_rmsd) else 99.9,
        "ligand_distal_RMSD": round(float(lig_distal_rmsd), 4) if not math.isnan(lig_distal_rmsd) else 99.9,
        "pocket_overlap": round(float(overlap), 4),
    }


def compute_apo_monomer_metrics(
    apo_cif: Path,
    apo_summary: Mapping[str, Any],
    apo_confidences: Mapping[str, Any],
    holo_cif: Path,
    pocket_resnums: Sequence[int],
) -> dict[str, Any]:
    """Compute apo self-folding `apo_pLDDT`, `apo_pTM`, `apo_vs_holo_CA_RMSD`, `apo_pocket_CA_RMSD`, and pass flag."""
    apo_plddt = 100.0 * float(hall_score.compute_plddt(apo_confidences, chain_id="B"))
    c_ptm = apo_summary.get("chain_ptm")
    if isinstance(c_ptm, Sequence) and len(c_ptm) >= 1 and c_ptm[0] is not None:
        apo_ptm = float(c_ptm[0])
    else:
        apo_ptm = float(apo_summary.get("ptm") or 0.0)

    apo_atoms = cc.parse_struct_heavy_atoms(apo_cif)
    holo_atoms = cc.parse_struct_heavy_atoms(holo_cif)

    apo_ca = {int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64) for a in apo_atoms if str(a["chain"]) == "B" and str(a["atom"]).strip() == "CA"}
    if not apo_ca:
        apo_ca = {int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64) for a in apo_atoms if str(a["atom"]).strip() == "CA"}
    holo_ca = {int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64) for a in holo_atoms if str(a["chain"]) == "B" and str(a["atom"]).strip() == "CA"}

    common_r = sorted(set(apo_ca) & set(holo_ca))
    if len(common_r) >= 3:
        a_pts = np.asarray([apo_ca[r] for r in common_r], dtype=np.float64)
        h_pts = np.asarray([holo_ca[r] for r in common_r], dtype=np.float64)
        rot, trans, apo_vs_holo_rmsd = cc.kabsch_align(a_pts, h_pts)
        pok_common = sorted(set(int(r) for r in pocket_resnums) & set(common_r))
        if pok_common:
            a_pok = np.asarray([apo_ca[r] for r in pok_common], dtype=np.float64) @ rot + trans
            h_pok = np.asarray([holo_ca[r] for r in pok_common], dtype=np.float64)
            apo_pocket_rmsd = float(np.sqrt(((a_pok - h_pok) ** 2).sum(axis=1).mean()))
        else:
            apo_pocket_rmsd = 99.9
    else:
        apo_vs_holo_rmsd = 99.9
        apo_pocket_rmsd = 99.9

    apo_ok = int(
        apo_plddt >= 85.0
        and apo_ptm >= 0.80
        and apo_vs_holo_rmsd <= 1.5
        and apo_pocket_rmsd <= 1.5
    )
    return {
        "apo_pLDDT": round(float(apo_plddt), 2),
        "apo_pTM": round(float(apo_ptm), 4),
        "apo_vs_holo_CA_RMSD": round(float(apo_vs_holo_rmsd), 4),
        "apo_pocket_CA_RMSD": round(float(apo_pocket_rmsd), 4),
        "apo_monomer_ok": apo_ok,
    }


def check_pocket_embed_pass(metrics: Mapping[str, Any], target_option: str) -> tuple[int, list[str]]:
    """Evaluate strict Stage P3 `pocket_embed_pass` gate (+ optional `full_bare_clash_3A` & `apo` self-fold)."""
    reasons: list[str] = []
    if int(metrics.get("hygiene_000_ok", 1)) != 1:
        reasons.append("hygiene_000_ok!=1")
    if float(metrics.get("binder_pLDDT", 0.0)) < 85.0:
        reasons.append("binder_pLDDT<85")
    if float(metrics.get("binder_CA_RMSD", 99.9)) > 1.5:
        reasons.append("binder_CA_RMSD>1.5")
    if float(metrics.get("ligand_distal_RMSD", 99.9)) > 2.5:
        reasons.append("ligand_distal_RMSD>2.5")
    if float(metrics.get("pocket_overlap", 0.0)) < 0.60:
        reasons.append("pocket_overlap<0.60")
    if float(metrics.get("f_bur_distal", 0.0)) < 0.55:
        reasons.append("f_bur_distal<0.55")
    if float(metrics.get("f_bur_gal", 0.0)) < 0.65:
        reasons.append("f_bur_gal<0.65")
    min_dsasa = 400.0 if str(target_option).strip() in ("opt1b_ctx", "opt1b_v3", "opt1b") else 340.0
    if float(metrics.get("dSASA_distal", 0.0)) < min_dsasa:
        reasons.append(f"dSASA_distal<{int(min_dsasa)}")
    if float(metrics.get("octants", 0)) < 6.0:
        reasons.append("octants<6")
    if float(metrics.get("lig_buns", 99)) > 1.0:
        reasons.append("lig_buns>1")
    if float(metrics.get("ch_pi_count", 0)) < 1.0:
        reasons.append("ch_pi_count<1")
    if float(metrics.get("glycan_hbonds", 0)) < 6.0:
        reasons.append("glycan_hbonds<6")
    if int(metrics.get("stem_clash_3A", 0)) != 0:
        reasons.append("stem_clash_3A>0")
    if int(metrics.get("arm2_graft_clash_3A", 0)) != 0:
        reasons.append("arm2_graft_clash_3A>0")
    fb_raw = metrics.get("full_bare_clash_3A")
    if fb_raw not in (None, ""):
        if int(float(fb_raw)) != 0:
            reasons.append("full_bare_clash_3A>0")
    apo_plddt = metrics.get("apo_pLDDT")
    if apo_plddt not in (None, ""):
        if float(apo_plddt) < 85.0:
            reasons.append("apo_pLDDT<85")
        if float(metrics.get("apo_pTM", 0.0)) < 0.80:
            reasons.append("apo_pTM<0.80")
        if float(metrics.get("apo_vs_holo_CA_RMSD", 99.9)) > 1.5:
            reasons.append("apo_vs_holo_CA_RMSD>1.5")
        if float(metrics.get("apo_pocket_CA_RMSD", 99.9)) > 1.5:
            reasons.append("apo_pocket_CA_RMSD>1.5")
    return (1 if not reasons else 0), reasons


def evaluate_af3_stem_state_pose(
    *,
    cif_path: Path,
    summary: Mapping[str, Any],
    confidences: Mapping[str, Any],
    target_option: str,
    ref_struct: Path | None,
    ref_arm2_atoms: Sequence[Mapping[str, Any]] | None,
    ref_full_bare_atoms: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate AF3 confidence + pocket embedding + RMSD/overlap on a stem-context `pos` CIF."""
    base = w10.compute_m1_af3_metrics(
        cif_path=cif_path, summary=summary, confidences=confidences, ref_design_pdb=None
    )
    atoms = cc.parse_struct_heavy_atoms(cif_path)
    _, b_atoms, s_atoms = _split_complex_atoms(atoms)
    emb = evaluate_pocket_embedding(
        b_atoms,
        s_atoms,
        target_option=target_option,
        ref_arm2_atoms=ref_arm2_atoms,
        ref_full_bare_atoms=ref_full_bare_atoms,
    )
    if ref_struct is not None and ref_struct.exists():
        rm = compute_distal_ligand_rmsd_and_overlap(
            pred_cif=cif_path, ref_struct=ref_struct, target_option=target_option
        )
    else:
        rm = {"binder_CA_RMSD": 0.0, "ligand_distal_RMSD": 0.0, "pocket_overlap": 1.0}
    pok_res = get_pocket_residues(b_atoms, s_atoms, target_option=target_option, cutoff=5.0)
    return {
        "ipTM": base["ipTM"],
        "ipSAE": base["ipSAE"],
        "binder_pLDDT": base["binder_pLDDT"],
        "holo_pocket_resnums": pok_res,
        **rm,
        **emb,
    }


def _run_or_load_m1v2_state(
    *,
    runner: Any,
    job_name: str,
    out_dir: Path,
    binder_seq: str,
    target_option: str,
    state_key: str,
    seed: int,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    sum_p = out_dir / f"{job_name}_summary_confidences.json"
    if sum_p.exists():
        return hall_pred._read_af3_outputs(out_dir, job_name)
    payload = build_m1v2_af3_json(
        name=job_name,
        binder_seq=binder_seq,
        target_option=target_option,
        state_key=state_key,
        seed=seed,
    )
    return runner.predict_json(payload, out_dir, job_name)


def _run_or_load_m1v2_apo(
    *,
    runner: Any,
    job_name: str,
    out_dir: Path,
    binder_seq: str,
    seed: int,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    sum_p = out_dir / f"{job_name}_summary_confidences.json"
    if sum_p.exists():
        return hall_pred._read_af3_outputs(out_dir, job_name)
    payload = build_m1v2_apo_af3_json(name=job_name, binder_seq=binder_seq, seed=seed)
    return runner.predict_json(payload, out_dir, job_name)


def cmd_stage_p3_af3(args: argparse.Namespace) -> int:
    """Fold <=150 MPNN sequences on stem-context `(pos, neg1, neg2)` + apo monomer and apply `pocket_embed_pass`."""
    run = Path(args.run)
    p2_sl = run / "p2" / "m1v2_af3_shortlist.tsv"
    shortlist = cc.read_tsv(p2_sl) if p2_sl.exists() else []
    if not shortlist:
        cc.write_lineage_tsv(run / "m1v2_af3_screen.tsv", [])
        return 0

    ref_arm2_atoms = cc.parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))
    fb_cif = Path(getattr(args, "full_bare_cif", "") or "")
    ref_full_bare_atoms = cc.parse_struct_heavy_atoms(fb_cif) if fb_cif.exists() else None
    fb_cif = Path(getattr(args, "full_bare_cif", "") or "")
    ref_full_bare_atoms = cc.parse_struct_heavy_atoms(fb_cif) if fb_cif.exists() else None
    af3_root = run / "p3" / "af3_out"
    apo_root = run / "p3" / "af3_apo"
    af3_root.mkdir(parents=True, exist_ok=True)
    apo_root.mkdir(parents=True, exist_ok=True)
    runner = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=M1V2_AF3_BUCKETS,
    )

    out_rows: list[dict[str, Any]] = []
    for r in shortlist[: int(args.max_shortlist)]:
        did = str(r["design_id"])
        opt = str(r["target_option"])
        seq = str(r["sequence"]).strip().upper()
        hyg = cc.count_seq_hygiene(seq)
        if hyg["hygiene_000_ok"] != 1:
            continue
        ref_pdb = Path(r.get("struct_pdb") or "")

        st_res: dict[str, dict[str, Any]] = {}
        pos_cif: Path | None = None
        for skey in ("pos", "neg1", "neg2"):
            jn = f"{did}_{skey}".lower()
            od = af3_root / jn
            cif_p, summ, conf = _run_or_load_m1v2_state(
                runner=runner,
                job_name=jn,
                out_dir=od,
                binder_seq=seq,
                target_option=opt,
                state_key=skey,
                seed=1,
            )
            if skey == "pos":
                pos_cif = cif_p
                st_res[skey] = evaluate_af3_stem_state_pose(
                    cif_path=cif_p,
                    summary=summ,
                    confidences=conf,
                    target_option=opt,
                    ref_struct=ref_pdb,
                    ref_arm2_atoms=ref_arm2_atoms,
                    ref_full_bare_atoms=ref_full_bare_atoms,
                )
            else:
                st_res[skey] = w10.compute_m1_af3_metrics(
                    cif_path=cif_p, summary=summ, confidences=conf, ref_design_pdb=None
                )

        apo_jn = f"{did}_apo".lower()
        apo_cif, apo_summ, apo_conf = _run_or_load_m1v2_apo(
            runner=runner,
            job_name=apo_jn,
            out_dir=apo_root / apo_jn,
            binder_seq=seq,
            seed=1,
        )
        pos = st_res["pos"]
        apo_m = compute_apo_monomer_metrics(
            apo_cif=apo_cif,
            apo_summary=apo_summ,
            apo_confidences=apo_conf,
            holo_cif=pos_cif,
            pocket_resnums=pos["holo_pocket_resnums"],
        )

        neg1 = st_res["neg1"]
        neg2 = st_res["neg2"]
        row = {
            **r,
            **hyg,
            "oracle_seed": 1,
            "pos_ipTM": pos["ipTM"],
            "pos_ipSAE": pos["ipSAE"],
            "neg1_ipTM": neg1["ipTM"],
            "neg2_ipTM": neg2["ipTM"],
            "delta_vs_neg1": round(float(pos["ipTM"]) - float(neg1["ipTM"]), 4),
            "delta_vs_neg2": round(float(pos["ipTM"]) - float(neg2["ipTM"]), 4),
            "binder_pLDDT": pos["binder_pLDDT"],
            "binder_CA_RMSD": pos["binder_CA_RMSD"],
            "ligand_distal_RMSD": pos["ligand_distal_RMSD"],
            "pocket_overlap": pos["pocket_overlap"],
            "f_bur_distal": pos["f_bur_distal"],
            "f_bur_gal": pos["f_bur_gal"],
            "dSASA_distal": pos["dSASA_distal"],
            "dSASA_prot": pos["dSASA_prot"],
            "octants": pos["octants"],
            "enclosure": pos["enclosure"],
            "n_pocket_res_5A": pos["n_pocket_res_5A"],
            "n_sugar_contacts": pos["n_sugar_contacts"],
            "ch_pi_count": pos["ch_pi_count"],
            "glycan_hbonds": pos["glycan_hbonds"],
            "lig_buns": pos["lig_buns"],
            "stem_clash_3A": pos["stem_clash_3A"],
            "arm2_graft_clash_3A": pos["arm2_graft_clash_3A"],
            "full_bare_clash_3A": pos["full_bare_clash_3A"],
            **apo_m,
            "pos_cif": str(pos_cif or ""),
            "apo_cif": str(apo_cif),
        }
        pass_01, reasons = check_pocket_embed_pass(row, opt)
        row["pocket_embed_pass"] = pass_01
        row["pocket_embed_fail_reasons"] = ";".join(reasons)
        out_rows.append(row)

    cc.write_lineage_tsv(run / "m1v2_af3_screen.tsv", out_rows)
    n_pass = sum(int(x["pocket_embed_pass"]) for x in out_rows)
    LOG.info("Stage P3 complete: %d screened, %d pocket_embed_pass -> %s", len(out_rows), n_pass, run / "m1v2_af3_screen.tsv")
    return 0


# ---------------- Stage P4: Pocket-Locked af3_hall v2 + 3-Seed + Summary ----------------
def compute_m1v2_polish_objective(
    *,
    pos_ipTM: float,
    pos_ipSAE: float,
    neg1_ipTM: float,
    neg2_ipTM: float,
    f_bur_distal: float,
    ligand_distal_RMSD: float,
    lig_buns: int,
    ch_pi_count: int,
    stem_clash_3A: int = 0,
    arm2_graft_clash_3A: int = 0,
) -> float:
    """Exact Stage P4 `af3_hall v2` objective `J` with active stem/arm2 clash penalties."""
    return float(
        1.0 * float(pos_ipTM)
        + 0.5 * float(pos_ipSAE)
        - 1.5 * max(float(neg1_ipTM), float(neg2_ipTM))
        + 0.8 * min(1.0, float(f_bur_distal) / 0.60)
        - 0.5 * max(0.0, (float(ligand_distal_RMSD) - 2.0) / 2.0)
        - 0.35 * int(lig_buns)
        + 0.25 * min(int(ch_pi_count), 2)
        - 0.25 * int(stem_clash_3A)
        - 0.02 * min(int(arm2_graft_clash_3A), 100)
    )


def check_m1v2_mcmc_accept(
    cand_eval: Mapping[str, Any],
    *,
    init_rmsd: float,
    is_v2_hit: bool,
    cur_eval: Mapping[str, Any] | None = None,
) -> tuple[bool, str]:
    """Enforce hard Stage P4 MCMC acceptance guards with monotonic violation tolerance."""
    if int(cand_eval.get("hygiene_000_ok", 0)) != 1:
        return False, "hygiene_000_ok!=1"
    if float(cand_eval.get("f_bur_distal", 0.0)) < 0.50:
        return False, "f_bur_distal<0.50"

    cur_stem = int(cur_eval.get("stem_clash_3A", 0)) if cur_eval is not None else 0
    cur_arm2 = int(cur_eval.get("arm2_graft_clash_3A", 0)) if cur_eval is not None else 0
    cur_rmsd = float(cur_eval.get("ligand_distal_RMSD", init_rmsd)) if cur_eval is not None else float(init_rmsd)

    stem_limit = max(0, cur_stem)
    if int(cand_eval.get("stem_clash_3A", 0)) > stem_limit:
        return False, f"stem_clash_3A>{stem_limit}"

    arm2_limit = max(0, cur_arm2)
    if int(cand_eval.get("arm2_graft_clash_3A", 0)) > arm2_limit:
        return False, f"arm2_graft_clash_3A>{arm2_limit}"

    rmsd_limit = 2.5 if (is_v2_hit and cur_rmsd <= 2.5) else max(2.5, cur_rmsd + 0.3)
    if float(cand_eval.get("ligand_distal_RMSD", 99.9)) > rmsd_limit + 1e-9:
        return False, f"ligand_distal_RMSD>{rmsd_limit:.2f}"
    return True, "ok"


def is_pocket_proposal_allowed(
    cur_seq: str,
    cand_seq: str,
    pocket_6a_indices_0based: Sequence[int],
) -> bool:
    """Protect `<= 6.0 A` pocket residues from hydrophobic dilution (`I, L, V, M, A, G`)."""
    p_set = set(int(i) for i in pocket_6a_indices_0based)
    for i in p_set:
        if 0 <= i < len(cand_seq) and cand_seq[i] != cur_seq[i]:
            if cand_seq[i] in POCKET_DILUTION_FORBIDDEN_AAS:
                return False
    return True


def _select_p4_candidates(
    af3_rows: Sequence[Mapping[str, Any]],
    *,
    max_candidates: int = 3,
    force_design_ids: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Select Top Stage P4 survivors (diverse `parent_backbone_id`, apo-gated, CH-pi/H-bond/clash ranked)."""
    req_ids = [str(x).strip() for x in force_design_ids if str(x).strip()]
    if req_ids:
        by_did = {
            str(r.get("design_id") or "").strip(): dict(r)
            for r in af3_rows
            if str(r.get("design_id") or "").strip()
        }
        forced: list[dict[str, Any]] = []
        for did in req_ids:
            if did not in by_did:
                LOG.warning("Requested force_design_id not found in af3_rows: %s", did)
                continue
            r = by_did[did]
            r["is_v2_hit"] = int(int(r.get("pocket_embed_pass") or 0) == 1)
            forced.append(r)
        if not forced:
            raise ValueError(f"None of force_design_ids matched af3_rows: {req_ids}")
        return forced

    has_apo_pass = any(
        r.get("apo_monomer_ok") not in (None, "") and int(float(r.get("apo_monomer_ok") or 0)) == 1
        for r in af3_rows
    )
    pool = (
        [
            dict(r)
            for r in af3_rows
            if r.get("apo_monomer_ok") not in (None, "") and int(float(r.get("apo_monomer_ok") or 0)) == 1
        ]
        if has_apo_pass
        else [dict(r) for r in af3_rows]
    )

    passers = [r for r in pool if int(r.get("pocket_embed_pass") or 0) == 1]
    near: list[dict[str, Any]] = []
    for r in pool:
        if int(r.get("pocket_embed_pass") or 0) == 1:
            continue
        rmsd = cs._as_float(r.get("ligand_distal_RMSD"), 99.9)
        ovlp = cs._as_float(r.get("pocket_overlap"), 0.0)
        if rmsd <= 4.0 or (rmsd <= 4.5 and ovlp >= 0.65):
            near.append(r)

    def _rank(r: Mapping[str, Any]) -> tuple[int, int, int, int, float, float, float, float]:
        dmin = min(cs._as_float(r.get("delta_vs_neg1"), -1.0), cs._as_float(r.get("delta_vs_neg2"), -1.0))
        arm2_c = cs._as_float(r.get("arm2_graft_clash_3A"), 0.0)
        fb_raw = r.get("full_bare_clash_3A")
        fb_c = cs._as_float(fb_raw, 0.0) if fb_raw not in (None, "") else 0.0
        clash_pen = min(arm2_c, 200.0) * 0.01 + min(fb_c, 200.0) * 0.005
        rmsd = cs._as_float(r.get("ligand_distal_RMSD"), 99.9)
        return (
            int(int(r.get("pocket_embed_pass") or 0) == 1),
            int(cs._as_float(r.get("ch_pi_count"), 0.0) >= 1.0),
            int(cs._as_float(r.get("glycan_hbonds"), 0.0) >= 6.0),
            int(cs._as_float(r.get("lig_buns"), 99.0) <= 1.0),
            round(-clash_pen, 4),
            round(cs._as_float(r.get("f_bur_distal"), 0.0), 4),
            round(dmin + 0.5 * cs._as_float(r.get("pos_ipTM"), 0.0), 4),
            -rmsd,
        )

    passers.sort(key=_rank, reverse=True)
    near.sort(key=_rank, reverse=True)
    picked: list[dict[str, Any]] = []
    seen_bb: set[str] = set()
    for r in passers + near:
        bb_id = str(r.get("parent_backbone_id") or r.get("design_id") or "").strip()
        if bb_id and bb_id in seen_bb:
            continue
        if bb_id:
            seen_bb.add(bb_id)
        r["is_v2_hit"] = int(int(r.get("pocket_embed_pass") or 0) == 1)
        picked.append(r)
        if len(picked) >= int(max_candidates):
            break
    return picked


def polish_m1v2_pocket_locked(
    *,
    design_id: str,
    init_seq: str,
    target_option: str,
    ref_struct_pdb: Path | None,
    ref_arm2_atoms: Sequence[Mapping[str, Any]],
    out_dir: Path,
    runner: Any,
    steps: int = 25,
    seed: int = 1,
    is_v2_hit: bool = True,
    ref_full_bare_atoms: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run 25-step pocket-locked `af3_hall v2` simulated-annealing polish on stem-context `(pos, neg1, neg2)`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    state_json = out_dir / "polish_v2_best.json"
    if state_json.exists():
        saved = json.loads(state_json.read_text(encoding="utf-8"))
        if cc.count_seq_hygiene(saved.get("best_seq", ""))["hygiene_000_ok"] == 1:
            return saved

    seq0 = init_seq.strip().upper()
    hyg0 = cc.count_seq_hygiene(seq0)
    if hyg0["hygiene_000_ok"] != 1:
        raise ValueError(f"Polish input {design_id} violates 0/0/0 hygiene: {hyg0}")

    rng = np.random.default_rng(int(seed) + (zlib.crc32(design_id.encode()) % 10000))
    ref_for_rmsd = ref_struct_pdb if (ref_struct_pdb is not None and ref_struct_pdb.exists()) else None

    def _eval_seq(seq_cand: str, tag: str, *, ref_pose: Path | None) -> dict[str, Any]:
        hyg = cc.count_seq_hygiene(seq_cand)
        res: dict[str, Any] = {}
        pos_cif: Path | None = None
        for skey in ("pos", "neg1", "neg2"):
            jn = f"{design_id}_{tag}_{skey}".lower()
            od = out_dir / "steps" / tag / skey
            cp, sm, cf = _run_or_load_m1v2_state(
                runner=runner,
                job_name=jn,
                out_dir=od,
                binder_seq=seq_cand,
                target_option=target_option,
                state_key=skey,
                seed=1,
            )
            if skey == "pos":
                pos_cif = cp
                res[skey] = evaluate_af3_stem_state_pose(
                    cif_path=cp,
                    summary=sm,
                    confidences=cf,
                    target_option=target_option,
                    ref_struct=ref_pose,
                    ref_arm2_atoms=ref_arm2_atoms,
                    ref_full_bare_atoms=ref_full_bare_atoms,
                )
            else:
                res[skey] = w10.compute_m1_af3_metrics(cif_path=cp, summary=sm, confidences=cf, ref_design_pdb=None)

        pos = res["pos"]
        j_val = compute_m1v2_polish_objective(
            pos_ipTM=float(pos["ipTM"]),
            pos_ipSAE=float(pos["ipSAE"]),
            neg1_ipTM=float(res["neg1"]["ipTM"]),
            neg2_ipTM=float(res["neg2"]["ipTM"]),
            f_bur_distal=float(pos["f_bur_distal"]),
            ligand_distal_RMSD=float(pos["ligand_distal_RMSD"]),
            lig_buns=int(pos["lig_buns"]),
            ch_pi_count=int(pos["ch_pi_count"]),
            stem_clash_3A=int(pos["stem_clash_3A"]),
            arm2_graft_clash_3A=int(pos["arm2_graft_clash_3A"]),
        )
        return {
            "seq": seq_cand,
            **hyg,
            "pos": pos,
            "neg1": res["neg1"],
            "neg2": res["neg2"],
            "f_bur_distal": float(pos["f_bur_distal"]),
            "ligand_distal_RMSD": float(pos["ligand_distal_RMSD"]),
            "stem_clash_3A": int(pos["stem_clash_3A"]),
            "arm2_graft_clash_3A": int(pos["arm2_graft_clash_3A"]),
            "J": j_val,
            "pos_cif": str(pos_cif or ""),
        }

    cur = _eval_seq(seq0, "s00", ref_pose=ref_for_rmsd)
    pose_ref_for_steps = ref_for_rmsd if ref_for_rmsd is not None else Path(cur["pos_cif"])
    init_rmsd = float(cur["ligand_distal_RMSD"])

    # Determine <= 6.0 A pocket positions and mutable positions from init/step0 structure
    init_atoms = cc.parse_struct_heavy_atoms(pose_ref_for_steps)
    _, init_b, init_s = _split_complex_atoms(init_atoms)
    pocket_6a_1based = get_pocket_residues(
        init_b,
        init_s,
        target_option=target_option,
        cutoff=6.0,
    )
    pocket_6a_0based = [r - 1 for r in pocket_6a_1based if 1 <= r <= len(seq0)]
    mut_positions = cs._select_m1_mutable_positions(pose_ref_for_steps, seq0) if pose_ref_for_steps.exists() else list(range(len(seq0)))

    best = dict(cur)
    seen_seqs: set[str] = {seq0}
    n_accepted = 0

    for st in range(1, int(steps) + 1):
        n_mut = 2 if st <= max(1, int(steps) // 3) else 1
        cand_seq = ""
        for _attempt in range(12):
            prop = hall_prop.propose_mutant(
                rng,
                cur["seq"],
                mut_positions,
                n_mut=n_mut,
                method="carb_blosum",
                blosum_temp=1.0,
                exclude_aa="CP",
                forbid_sequon=True,
                wf_cap_frac=0.12,
                step=st,
            )
            trial = str(prop["seq"]).strip().upper()
            if (
                trial not in seen_seqs
                and cc.count_seq_hygiene(trial)["hygiene_000_ok"] == 1
                and is_pocket_proposal_allowed(cur["seq"], trial, pocket_6a_0based)
            ):
                cand_seq = trial
                break
        if not cand_seq:
            continue
        seen_seqs.add(cand_seq)

        ev = _eval_seq(cand_seq, f"s{st:02d}", ref_pose=pose_ref_for_steps)
        guard_ok, _ = check_m1v2_mcmc_accept(ev, init_rmsd=init_rmsd, is_v2_hit=is_v2_hit, cur_eval=cur)
        if not guard_ok:
            continue

        temp = max(0.005, 0.04 * (0.5 ** ((st - 1) / max(1.0, steps / 2.5))))
        dj = float(ev["J"]) - float(cur["J"])
        if dj >= 0.0 or float(rng.random()) < math.exp(dj / temp):
            cur = ev
            n_accepted += 1
        if float(ev["J"]) > float(best["J"]):
            best = dict(ev)

    summary = {
        "design_id": design_id,
        "target_option": target_option,
        "init_seq": seq0,
        "best_seq": best["seq"],
        "init_J": round(float(_eval_seq(seq0, "s00", ref_pose=ref_for_rmsd)["J"]), 4),
        "best_J": round(float(best["J"]), 4),
        "mutations_from_init": hall_prop.mutation_string(seq0, best["seq"]),
        "pocket_6a_protected_count": len(pocket_6a_0based),
        "steps_run": int(steps),
        "steps_accepted": int(n_accepted),
        "pose_ref": str(pose_ref_for_steps),
    }
    state_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_m1v2_3seed_validation(
    *,
    design_id: str,
    lineage_meta: Mapping[str, Any],
    binder_seq: str,
    target_option: str,
    ref_struct: Path | None,
    ref_arm2_atoms: Sequence[Mapping[str, Any]],
    out_root: Path,
    runner: Any,
    seeds: Sequence[int] = (1, 2, 3),
    ref_full_bare_atoms: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run 3-seed `(1,2,3)` AF3 validation on `(pos, neg1, neg2, apo)` and return averaged metrics."""
    hyg = cc.count_seq_hygiene(binder_seq)
    if hyg["hygiene_000_ok"] != 1:
        raise ValueError(f"3-seed validation candidate {design_id} violates 0/0/0 hygiene")

    per_seed: list[dict[str, Any]] = []
    pos_cifs: list[Path] = []
    apo_cifs: list[Path] = []
    for s_val in seeds:
        st_res: dict[str, dict[str, Any]] = {}
        for skey in ("pos", "neg1", "neg2"):
            jn = f"{design_id}_{skey}_s{s_val}".lower()
            od = out_root / jn
            cp, sm, cf = _run_or_load_m1v2_state(
                runner=runner,
                job_name=jn,
                out_dir=od,
                binder_seq=binder_seq,
                target_option=target_option,
                state_key=skey,
                seed=int(s_val),
            )
            if skey == "pos":
                pos_cifs.append(cp)
                st_res[skey] = evaluate_af3_stem_state_pose(
                    cif_path=cp,
                    summary=sm,
                    confidences=cf,
                    target_option=target_option,
                    ref_struct=ref_struct,
                    ref_arm2_atoms=ref_arm2_atoms,
                    ref_full_bare_atoms=ref_full_bare_atoms,
                )
            else:
                st_res[skey] = w10.compute_m1_af3_metrics(cif_path=cp, summary=sm, confidences=cf, ref_design_pdb=None)

        pos = st_res["pos"]
        apo_jn = f"{design_id}_apo_s{s_val}".lower()
        apo_cif, apo_summ, apo_conf = _run_or_load_m1v2_apo(
            runner=runner,
            job_name=apo_jn,
            out_dir=out_root / apo_jn,
            binder_seq=binder_seq,
            seed=int(s_val),
        )
        apo_cifs.append(apo_cif)
        apo_m = compute_apo_monomer_metrics(
            apo_cif=apo_cif,
            apo_summary=apo_summ,
            apo_confidences=apo_conf,
            holo_cif=pos_cifs[-1],
            pocket_resnums=pos.get("holo_pocket_resnums") or (),
        )
        per_seed.append(
            {
                "pos_ipTM": float(pos["ipTM"]),
                "pos_ipSAE": float(pos["ipSAE"]),
                "neg1_ipTM": float(st_res["neg1"]["ipTM"]),
                "neg2_ipTM": float(st_res["neg2"]["ipTM"]),
                "delta_vs_neg1": float(pos["ipTM"]) - float(st_res["neg1"]["ipTM"]),
                "delta_vs_neg2": float(pos["ipTM"]) - float(st_res["neg2"]["ipTM"]),
                "binder_pLDDT": float(pos["binder_pLDDT"]),
                "binder_CA_RMSD": float(pos["binder_CA_RMSD"]),
                "ligand_distal_RMSD": float(pos["ligand_distal_RMSD"]),
                "pocket_overlap": float(pos["pocket_overlap"]),
                "f_bur_distal": float(pos["f_bur_distal"]),
                "f_bur_gal": float(pos["f_bur_gal"]),
                "dSASA_distal": float(pos["dSASA_distal"]),
                "dSASA_prot": float(pos["dSASA_prot"]),
                "octants": float(pos["octants"]),
                "enclosure": float(pos["enclosure"]),
                "n_pocket_res_5A": float(pos["n_pocket_res_5A"]),
                "ch_pi_count": float(pos["ch_pi_count"]),
                "glycan_hbonds": float(pos["glycan_hbonds"]),
                "lig_buns": float(pos["lig_buns"]),
                "stem_clash_3A": float(pos["stem_clash_3A"]),
                "arm2_graft_clash_3A": float(pos["arm2_graft_clash_3A"]),
                "full_bare_clash_3A": pos["full_bare_clash_3A"],
                "apo_pLDDT": float(apo_m["apo_pLDDT"]),
                "apo_pTM": float(apo_m["apo_pTM"]),
                "apo_vs_holo_CA_RMSD": float(apo_m["apo_vs_holo_CA_RMSD"]),
                "apo_pocket_CA_RMSD": float(apo_m["apo_pocket_CA_RMSD"]),
            }
        )

    def _mean(k: str) -> float:
        return float(np.mean([x[k] for x in per_seed]))

    def _std(k: str) -> float:
        return float(np.std([x[k] for x in per_seed]))

    fb_vals = [float(x["full_bare_clash_3A"]) for x in per_seed if x.get("full_bare_clash_3A", "") != ""]
    apo_plddt = round(_mean("apo_pLDDT"), 2)
    apo_ptm = round(_mean("apo_pTM"), 4)
    apo_holo_rmsd = round(_mean("apo_vs_holo_CA_RMSD"), 4)
    apo_pok_rmsd = round(_mean("apo_pocket_CA_RMSD"), 4)
    row = {
        **cc.make_lineage_fields(
            module_role=str(lineage_meta.get("module_role") or "M1_V2_POLISHED"),
            parent_backbone_id=str(lineage_meta.get("parent_backbone_id") or design_id),
            sequence_track=str(lineage_meta.get("sequence_track") or "af3_hall_v2"),
            parent_wt_id=str(lineage_meta.get("parent_wt_id") or design_id),
            mutation_set=str(lineage_meta.get("mutation_set") or ""),
            oracle_seed=",".join(str(s) for s in seeds),
            seq=binder_seq,
        ),
        "design_id": design_id,
        "target_option": target_option,
        "fold_id": str(lineage_meta.get("fold_id") or ""),
        "cath_code": str(lineage_meta.get("cath_code") or ""),
        **hyg,
        "pos_ipTM": round(_mean("pos_ipTM"), 4),
        "pos_ipTM_std": round(_std("pos_ipTM"), 4),
        "pos_ipSAE": round(_mean("pos_ipSAE"), 4),
        "neg1_ipTM": round(_mean("neg1_ipTM"), 4),
        "neg2_ipTM": round(_mean("neg2_ipTM"), 4),
        "delta_vs_neg1": round(_mean("delta_vs_neg1"), 4),
        "delta_vs_neg2": round(_mean("delta_vs_neg2"), 4),
        "binder_pLDDT": round(_mean("binder_pLDDT"), 2),
        "binder_CA_RMSD": round(_mean("binder_CA_RMSD"), 4),
        "ligand_distal_RMSD": round(_mean("ligand_distal_RMSD"), 4),
        "pocket_overlap": round(_mean("pocket_overlap"), 4),
        "f_bur_distal": round(_mean("f_bur_distal"), 4),
        "f_bur_gal": round(_mean("f_bur_gal"), 4),
        "dSASA_distal": round(_mean("dSASA_distal"), 2),
        "dSASA_prot": round(_mean("dSASA_prot"), 2),
        "octants": round(_mean("octants"), 2),
        "enclosure": round(_mean("enclosure"), 4),
        "n_pocket_res_5A": round(_mean("n_pocket_res_5A"), 2),
        "ch_pi_count": round(_mean("ch_pi_count"), 2),
        "glycan_hbonds": round(_mean("glycan_hbonds"), 2),
        "lig_buns": round(_mean("lig_buns"), 2),
        "stem_clash_3A": int(round(max(x["stem_clash_3A"] for x in per_seed))),
        "arm2_graft_clash_3A": int(round(max(x["arm2_graft_clash_3A"] for x in per_seed))),
        "full_bare_clash_3A": int(round(max(fb_vals))) if fb_vals else "",
        "apo_pLDDT": apo_plddt,
        "apo_pTM": apo_ptm,
        "apo_vs_holo_CA_RMSD": apo_holo_rmsd,
        "apo_pocket_CA_RMSD": apo_pok_rmsd,
        "apo_monomer_ok": int(
            apo_plddt >= 85.0 and apo_ptm >= 0.80 and apo_holo_rmsd <= 1.5 and apo_pok_rmsd <= 1.5
        ),
        "best_pos_cif": str(pos_cifs[0]) if pos_cifs else "",
        "best_apo_cif": str(apo_cifs[0]) if apo_cifs else "",
    }
    pass_01, reasons = check_pocket_embed_pass(row, target_option)
    row["pocket_embed_pass"] = pass_01
    row["pocket_embed_fail_reasons"] = ";".join(reasons)
    return row


def build_topology_ablation_rows(
    bb_rows: Sequence[Mapping[str, Any]],
    mpnn_rows: Sequence[Mapping[str, Any]],
    af3_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate Stage P1/P2/P3 metrics by `(target_option, fold_id, cath_code)` with 11 lineage cols."""
    out: list[dict[str, Any]] = []
    for opt in ("opt1a_ctx", "opt1b_ctx", "opt1a_v3", "opt1b_v3"):
        for fold in FOLD_SETTINGS:
            fid = str(fold["fold_id"])
            cath = str(fold["cath_code"])
            b_sub = [r for r in bb_rows if r.get("target_option") == opt and r.get("fold_id") == fid]
            m_sub = [r for r in mpnn_rows if r.get("target_option") == opt and r.get("fold_id") == fid]
            a_sub = [r for r in af3_rows if r.get("target_option") == opt and r.get("fold_id") == fid]
            if not b_sub and not m_sub and not a_sub:
                continue

            def _avg(sub: Sequence[Mapping[str, Any]], k: str) -> float:
                vals = [cs._as_float(x.get(k), float("nan")) for x in sub]
                vals = [v for v in vals if not math.isnan(v)]
                return round(float(np.mean(vals)), 4) if vals else 0.0

            def _max(sub: Sequence[Mapping[str, Any]], k: str) -> float:
                vals = [cs._as_float(x.get(k), float("nan")) for x in sub]
                vals = [v for v in vals if not math.isnan(v)]
                return round(float(np.max(vals)), 4) if vals else 0.0

            out.append(
                {
                    **cc.make_lineage_fields(
                        module_role="M1_V2_ABLATION",
                        parent_backbone_id=f"{opt}_{fid}",
                        sequence_track="topology_ablation",
                        oracle_seed=0,
                    ),
                    "target_option": opt,
                    "fold_id": fid,
                    "cath_code": cath,
                    "n_rfd4_bb": len(b_sub),
                    "n_pre_mpnn_strict": sum(int(x.get("pre_mpnn_strict_pass") or 0) for x in b_sub),
                    "n_selected_mpnn": sum(int(x.get("selected_for_mpnn") or 0) for x in b_sub),
                    "bb_mean_f_bur_distal": _avg(b_sub, "f_bur_distal"),
                    "bb_max_f_bur_distal": _max(b_sub, "f_bur_distal"),
                    "bb_mean_f_bur_gal": _avg(b_sub, "f_bur_gal"),
                    "bb_mean_octants": _avg(b_sub, "octants"),
                    "bb_mean_enclosure": _avg(b_sub, "enclosure"),
                    "n_mpnn_seqs": len(m_sub),
                    "n_mpnn_hygiene_ok": sum(int(x.get("hygiene_000_ok") or 0) for x in m_sub),
                    "n_mpnn_pocket_comp_ok": sum(int(x.get("pocket_comp_pass") or 0) for x in m_sub),
                    "n_af3_screened": len(a_sub),
                    "n_pocket_embed_pass": sum(int(x.get("pocket_embed_pass") or 0) for x in a_sub),
                    "af3_mean_pos_ipTM": _avg(a_sub, "pos_ipTM"),
                    "af3_max_pos_ipTM": _max(a_sub, "pos_ipTM"),
                    "af3_mean_delta_neg1": _avg(a_sub, "delta_vs_neg1"),
                    "af3_mean_delta_neg2": _avg(a_sub, "delta_vs_neg2"),
                    "af3_mean_f_bur_distal": _avg(a_sub, "f_bur_distal"),
                    "af3_mean_lig_buns": _avg(a_sub, "lig_buns"),
                }
            )
    return out


def cmd_stage_p4_polish(args: argparse.Namespace) -> int:
    """Run pocket-locked `af3_hall v2` (25 steps) + 3-seed validation + topology ablation + summary JSON."""
    run = Path(args.run)
    tag = str(getattr(args, "out_tag", "") or "").strip()
    suffix = f"_{tag}" if tag else ""
    p4_dir = run / (f"p4_{tag}" if tag else "p4")
    p4_dir.mkdir(parents=True, exist_ok=True)
    ref_arm2_atoms = cc.parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))
    fb_cif = Path(getattr(args, "full_bare_cif", "") or "")
    ref_full_bare_atoms = cc.parse_struct_heavy_atoms(fb_cif) if fb_cif.exists() else None

    af3_tsv = run / "m1v2_af3_screen.tsv"
    af3_rows = cc.read_tsv(af3_tsv) if af3_tsv.exists() else []
    force_ids = [x.strip() for x in str(getattr(args, "force_design_ids", "") or "").split(",") if x.strip()]
    top3 = _select_p4_candidates(af3_rows, force_design_ids=force_ids)

    polish_jobs: list[dict[str, Any]] = []
    for r in top3:
        polish_jobs.append(
            {
                "design_id": str(r["design_id"]),
                "parent_backbone_id": str(r["parent_backbone_id"]),
                "fold_id": str(r.get("fold_id") or ""),
                "cath_code": str(r.get("cath_code") or ""),
                "target_option": str(r["target_option"]),
                "init_seq": str(r["sequence"]).strip().upper(),
                "ref_struct": Path(r["struct_pdb"]) if r.get("struct_pdb") else None,
                "is_v2_hit": bool(int(r.get("is_v2_hit") or 0) == 1),
            }
        )

    if not bool(getattr(args, "skip_s01_ref", False)):
        # Always include s01_m1_arm1a_opt1a_038_lmpnn2 on opt1a_ctx 5-sugar stem unless --skip-s01-ref
        s01_seq = DEFAULT_S01_038_SEQ
        if args.prod_s1_tsv and Path(args.prod_s1_tsv).exists():
            for r in cc.read_tsv(Path(args.prod_s1_tsv)):
                if str(r.get("design_id")) == DEFAULT_S01_038_ID and str(r.get("sequence") or "").strip():
                    s01_seq = str(r["sequence"]).strip().upper()
                    break
        polish_jobs.append(
            {
                "design_id": f"{DEFAULT_S01_038_ID}_ctx",
                "parent_backbone_id": "s01_m1_arm1a_opt1a_038",
                "fold_id": "wave10_s1_ref",
                "cath_code": "unconstrained",
                "target_option": "opt1a_ctx",
                "init_seq": s01_seq,
                "ref_struct": None,
                "is_v2_hit": False,
            }
        )

    runner = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=M1V2_AF3_BUCKETS,
    )
    seeds = [int(x) for x in str(args.seeds).split(",") if x.strip()]

    polished_3seed_rows: list[dict[str, Any]] = []
    polish_summaries: list[dict[str, Any]] = []
    for job in polish_jobs:
        did = job["design_id"]
        pol = polish_m1v2_pocket_locked(
            design_id=did,
            init_seq=job["init_seq"],
            target_option=job["target_option"],
            ref_struct_pdb=job["ref_struct"],
            ref_arm2_atoms=ref_arm2_atoms,
            out_dir=p4_dir / "polish" / did,
            runner=runner,
            steps=int(args.polish_steps),
            seed=1,
            is_v2_hit=bool(job["is_v2_hit"]),
            ref_full_bare_atoms=ref_full_bare_atoms,
        )
        polish_summaries.append(pol)
        pose_ref = job["ref_struct"] if (job["ref_struct"] is not None and job["ref_struct"].exists()) else Path(pol["pose_ref"])
        row_3s = run_m1v2_3seed_validation(
            design_id=f"{did}_v2pol",
            lineage_meta={
                "module_role": "M1_V2_POLISHED",
                "parent_backbone_id": job["parent_backbone_id"],
                "sequence_track": "af3_hall_v2",
                "parent_wt_id": did,
                "mutation_set": pol["mutations_from_init"],
                "fold_id": job["fold_id"],
                "cath_code": job["cath_code"],
            },
            binder_seq=pol["best_seq"],
            target_option=job["target_option"],
            ref_struct=pose_ref,
            ref_arm2_atoms=ref_arm2_atoms,
            out_root=p4_dir / "af3_3seed",
            runner=runner,
            seeds=seeds,
            ref_full_bare_atoms=ref_full_bare_atoms,
        )
        row_3s["init_J"] = pol["init_J"]
        row_3s["best_J"] = pol["best_J"]
        row_3s["steps_accepted"] = pol["steps_accepted"]
        polished_3seed_rows.append(row_3s)

    cc.write_lineage_tsv(run / f"m1v2_polished_3seed{suffix}.tsv", polished_3seed_rows)

    bb_rows = cc.read_tsv(run / "m1v2_backbone_metrics.tsv") if (run / "m1v2_backbone_metrics.tsv").exists() else []
    mpnn_rows = cc.read_tsv(run / "m1v2_mpnn_screen.tsv") if (run / "m1v2_mpnn_screen.tsv").exists() else []
    ablation_rows = build_topology_ablation_rows(bb_rows, mpnn_rows, af3_rows)
    cc.write_lineage_tsv(run / f"m1v2_topology_ablation{suffix}.tsv", ablation_rows)

    p0_rows = cc.read_tsv(run / "p0_calibration.tsv") if (run / "p0_calibration.tsv").exists() else []
    smoke_rows = cc.read_tsv(run / "stage_p1_smoke.tsv") if (run / "stage_p1_smoke.tsv").exists() else []
    pilot_summary = {
        "pipeline": "wave10_m1v2_pocket",
        "run_dir": str(run),
        "p0_calibration_count": len(p0_rows),
        "p1_smoke_count": len(smoke_rows),
        "p1_backbone_count": len(bb_rows),
        "p1_pre_mpnn_strict_pass_count": sum(int(x.get("pre_mpnn_strict_pass") or 0) for x in bb_rows),
        "p2_mpnn_total_count": len(mpnn_rows),
        "p2_mpnn_shortlist_count": sum(int(x.get("selected_for_af3") or 0) for x in mpnn_rows),
        "p3_af3_screened_count": len(af3_rows),
        "p3_pocket_embed_pass_count": sum(int(x.get("pocket_embed_pass") or 0) for x in af3_rows),
        "p4_polished_3seed_count": len(polished_3seed_rows),
        "p4_polished_pocket_embed_pass_count": sum(int(x.get("pocket_embed_pass") or 0) for x in polished_3seed_rows),
        "hygiene_000_all_ok": int(
            all(
                int(x.get("cys_cnt", 0)) == 0
                and int(x.get("pro_cnt", 0)) == 0
                and int(x.get("sequon_cnt", 0)) == 0
                for x in polished_3seed_rows
            )
        ),
        "polished_winners": polished_3seed_rows,
        "polish_runs": polish_summaries,
    }
    summary_path = run / f"m1v2_pilot_summary{suffix}.json"
    cc.write_manifest_json(summary_path, pilot_summary)
    LOG.info("Stage P4 complete -> %s", summary_path)
    return 0


# ---------------- CLI Entrypoint ----------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Wave 10 M1 v2/v3 Stem-Context Pocket-Forming Binder Pilot")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mode", choices=("v2", "v3_steric"), default="v2")
    sub = p.add_subparsers(dest="cmd", required=True)

    p0 = sub.add_parser("stage_p0_calibrate", help="Build RFD4 annotated CIFs and run P0 embedding calibration")
    p0.add_argument("--run", default=DEFAULT_RUN_DIR)
    p0.add_argument("--arm2-a3g3f-cif", default=w10.DEFAULT_ARM2_A3G3F_CIF)
    p0.add_argument("--wt-lectin-cif", default=DEFAULT_WT_LECTIN_CIF)
    p0.add_argument("--s01-038-cif", default=DEFAULT_S01_038_CIF)
    p0.add_argument("--skip-rfd4-prep", action="store_true")

    p1 = sub.add_parser("stage_p1_gen", help="Run smoke check and stratified RFD4 generation")
    p1.add_argument("--run", default=DEFAULT_RUN_DIR)
    p1.add_argument("--arm2-a3g3f-cif", default=w10.DEFAULT_ARM2_A3G3F_CIF)
    p1.add_argument("--rfd4-dir", default=w10.DEFAULT_RFD4_DIR)
    p1.add_argument("--rfd4-gen", default=w10.DEFAULT_RFD4_GEN)
    p1.add_argument("--rfd4-data", default=w10.DEFAULT_RFD4_DATA)
    p1.add_argument("--smoke-only", action="store_true")

    p2 = sub.add_parser("stage_p2_mpnn", help="Evaluate BBs, geometry gate, and run lectin-biased LigandMPNN")
    p2.add_argument("--run", default=DEFAULT_RUN_DIR)
    p2.add_argument("--arm2-a3g3f-cif", default=w10.DEFAULT_ARM2_A3G3F_CIF)
    p2.add_argument("--full-bare-cif", default=str(DEFAULT_FULL_BARE_CIF))
    p2.add_argument("--mpnn-py", default=w10.DEFAULT_MPNN_PY)
    p2.add_argument("--mpnn-dir", default=w10.DEFAULT_MPNN_DIR)
    p2.add_argument("--lig-mpnn-ckpt", default=w10.DEFAULT_LIG_MPNN_CKPT)
    p2.add_argument("--sc-mpnn-ckpt", default=w10.DEFAULT_SC_MPNN_CKPT)
    p2.add_argument("--extra-backbones-dir", default="")
    p2.add_argument("--extra-backbone-ids", default="")

    p3 = sub.add_parser("stage_p3_af3", help="Hot-JAX AF3 stem-context screening and embedding gate")
    p3.add_argument("--run", default=DEFAULT_RUN_DIR)
    p3.add_argument("--arm2-a3g3f-cif", default=w10.DEFAULT_ARM2_A3G3F_CIF)
    p3.add_argument("--full-bare-cif", default=str(DEFAULT_FULL_BARE_CIF))
    p3.add_argument("--jax-cache-dir", default=w10.DEFAULT_JAX_CACHE)
    p3.add_argument("--max-shortlist", type=int, default=150)

    p4 = sub.add_parser("stage_p4_polish", help="Pocket-locked af3_hall v2 + 3-seed validation + summary")
    p4.add_argument("--run", default=DEFAULT_RUN_DIR)
    p4.add_argument("--arm2-a3g3f-cif", default=w10.DEFAULT_ARM2_A3G3F_CIF)
    p4.add_argument("--full-bare-cif", default=str(DEFAULT_FULL_BARE_CIF))
    p4.add_argument("--jax-cache-dir", default=w10.DEFAULT_JAX_CACHE)
    p4.add_argument("--prod-s1-tsv", default="<DATA_ROOT>/pd/runs/2026-11-26_n624_wave10_prod/s1/m1_colab_af3_screen.tsv")
    p4.add_argument("--polish-steps", type=int, default=25)
    p4.add_argument("--seeds", default="1,2,3")
    p4.add_argument("--force-design-ids", default="")
    p4.add_argument("--skip-s01-ref", action="store_true")
    p4.add_argument("--out-tag", default="")

    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    w10.seed_all(args.seed)
    dispatch = {
        "stage_p0_calibrate": cmd_stage_p0_calibrate,
        "stage_p1_gen": cmd_stage_p1_gen,
        "stage_p2_mpnn": cmd_stage_p2_mpnn,
        "stage_p3_af3": cmd_stage_p3_af3,
        "stage_p4_polish": cmd_stage_p4_polish,
    }
    return int(dispatch[args.cmd](args))


if __name__ == "__main__":
    raise SystemExit(main())
