#!/usr/bin/env python3
"""Wave 14B/14C Trivalent 3-Gal + Weak Polar Sushi 4 Design Utilities & Track B Panel.

Provides deterministic, cut-scar-verified target loading, verified multi-row MSA builders,
dynamic CIF/JSON glycan chain-role resolution & 3D complex scoring, W11-53 hygiene & Stage 0
apo gating, and the upgraded Track B panel (`12` real hinged C3 coiled-coil trimers):

  - 6x canonical `1KJL` `Gal-3 C173S` (`PLIVPY...FNENNR`, 138 aa, 0 Cys, 10 native Pro,
    0 sequons) spanning `R144S`, `N174A`, `K176A`, and `WT` benchmark with short (`4-6 aa`)
    and medium (`8-10 aa`) semi-rigid hinges + `CC-Tri` / `GCN4-pII` stalks (real canonical
    `1KJL` MSA with W10-05 chimeric padding & mutant masking).
  - 6x `ASGPR H1` (`5JPV` `153..280`, 128 aa, 3 intact disulfides, 9x Ca2+ per trimer)
    with short (`4-6 aa`) and medium (`8-10 aa`) semi-rigid hinges + `CC-Tri` / `GCN4-pII`
    stalks (real `asgpr_h1_153_280_unpaired_msa.json`).

All toy/recycled Track A and Track C sequence strings have been removed; real Track A & Track C
generative design is driven by `run_wave14c_rfd3_real_designs.py` (`RFD3` + `LigandMPNN` + AF3).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

_THIS_FILE = Path(__file__).resolve()
SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else SCRIPTS_DIR
BUNDLED_HALL_DIR = SCRIPTS_DIR / "hallucination"
HALL_DIR = (
    BUNDLED_HALL_DIR
    if (BUNDLED_HALL_DIR / "af3_hall").is_dir()
    else (REPO_ROOT / "scripts" / "hallucination")
)
DESIGN_DIR = REPO_ROOT / "scripts" / "design"
for _p in (str(BUNDLED_HALL_DIR), str(HALL_DIR), str(SCRIPTS_DIR), str(DESIGN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import predictor, proposals, solubility, structure  # noqa: E402
from af3_hall.scoring import AA3_TO_1  # noqa: E402
import wave14_gal_triad_geometry as w14  # noqa: E402

# ---------------------------------------------------------------------------
# Canonical Sequences, MSAs, and Physical Constants
# ---------------------------------------------------------------------------
SUSHI45_CROP_RANGE: tuple[int, int] = (549, 726)
SUSHI45_N624_LOCAL_POS: int = 51  # mature 599 = 549 + 51 - 1; UniProt N624
SUSHI4_POLAR_PATCH_MATURE_RANGE: tuple[int, int] = (555, 615)

DEFAULT_S4S5_8SER_FASTA = REPO_ROOT / "glyco_binders" / "inputs" / "sushi4_5_549_726_8ser_mature.fasta"
DEFAULT_S4S5_8SER_MSA_JSON = (
    REPO_ROOT / "glyco_binders" / "inputs" / "sushi4_5_549_726_8ser_unpaired_msa.json"
)
DEFAULT_LECTIN_DIR = w14.DEFAULT_LECTIN_DIR
DEFAULT_GAL3C_MSA_JSON = DEFAULT_LECTIN_DIR / "gal3c_1kjl_c173s_unpaired_msa.json"
DEFAULT_ASGPR_MSA_JSON = DEFAULT_LECTIN_DIR / "asgpr_h1_153_280_unpaired_msa.json"

DEFAULT_R1_GG_TRAJ = (
    REPO_ROOT / "glyco_binders" / "runs" / "wave13_colab_md_apogly_r1_gg" / "live_sync" / "apo_glycan_traj.pdb"
)
DEFAULT_GT_5NS_DIR = (
    REPO_ROOT / "glyco_binders" / "runs" / "wave14_apogly_5ns_gt" / "apo_glycan"
)
DEFAULT_R2_GT_TRAJ = (
    REPO_ROOT / "glyco_binders" / "runs" / "wave14_colab_md_apogly_r2_gt" / "live_sync" / "apo_glycan_traj.pdb"
)
DEFAULT_GG05_DIR = REPO_ROOT / "glyco_binders" / "results" / "wave12_milestone2_staging" / "apo_glycan"
DEFAULT_OUT_DIR = REPO_ROOT / "glyco_binders" / "runs" / "wave14c_track_b_prep"

MIN_TARGET_MSA_HOMOLOGS: int = 100
MIN_GAL3_MSA_HOMOLOGS: int = 100
MIN_ASGPR_MSA_HOMOLOGS: int = 50

# Canonical `1KJL` human Gal-3 CRD (`P17931` aa 113..250, exact 138 aa, ZERO +E163b bulge, C173S at pos 61)
GAL3C_C173S_SEQ = (
    "PLIVPYNLPLPGGVVPRMLITILGTVKPNANRIALDFQRGNDVAFHFNPRFNENNRRVIVSNTKLDNNWGREERQ"
    "SVFPFESGKPFKIQVLVEPDHFKVAVNDAHLLQYNHRVKKLNEISKLGISGDIDLTSASYTMI"
)
GAL3C_RESID_START: int = 113
GAL3C_NATIVE_CYS_COUNT: int = 0
GAL3C_NATIVE_PRO_COUNT: int = 10
# Exact 0-based indices (`P17931_resid - 113`) inside canonical `GAL3C_C173S_SEQ`
GAL3C_ATTEN_MUTS_0BASED: dict[str, tuple[int, str, str]] = {
    "WT": (-1, "", ""),
    "R144S": (31, "R", "S"),  # 144 - 113 = 31
    "N174A": (61, "N", "A"),  # 174 - 113 = 61 (immediately after C173S at idx 60)
    "K176A": (63, "K", "A"),  # 176 - 113 = 63
}
# Track B2 Sushi 4 electrostatic/polar site-lock variants on `w14c_tb_gal3_r144s_h8_gcn4`
# Canonical 1KJL (P17931 113..250): N141=28, N143=30, R144S=31, N164=51, N167=54, C173S=60, S194=81
TRACK_B2_S4LOCK_SPECS: tuple[tuple[str, tuple[tuple[int, str, str], ...]], ...] = (
    ("w14c_tb2_varA", ((144, "R", "S"), (141, "N", "K"), (143, "N", "Q"), (164, "N", "D"), (167, "N", "E"))),
    ("w14c_tb2_varB", ((144, "R", "S"), (141, "N", "E"), (143, "N", "E"), (164, "N", "D"), (167, "N", "E"))),
    (
        "w14c_tb2_varB2",
        ((144, "R", "S"), (141, "N", "E"), (143, "N", "E"), (164, "N", "D"), (167, "N", "E"), (194, "S", "E")),
    ),
    (
        "w14c_tb2_varC",
        ((144, "R", "S"), (141, "N", "K"), (143, "N", "E"), (164, "N", "D"), (167, "N", "E"), (194, "S", "K")),
    ),
)
# Conserved S-face Gal-M pocket residues (`P17931`: 144,158,160,162,165,174,181,184,186 -> 0-based)
GAL3C_FREEZE_S_FACE_0BASED: tuple[int, ...] = tuple(
    r - GAL3C_RESID_START for r in w14.GAL3_FREEZE_S_FACE_RESIDS
)

# Clean 3-disulfide ASGPR H1 CRD (5JPV / 1DV8 residues 153..280, 128 aa, 6 Cys = 3 disulfides; excludes C152)
ASGPR_H1_153_280_SEQ = (
    "CPVNWVEHERSCYWFSRSGKAWADADNYCRLEDAHLVVVTSWEEQKFVQHHIGPVNTWMGLHDQNGPWKWVDGTDY"
    "ETGFKNWRPEQPDDWYGHGLGGGEDCAHFTDDGRWNDDVCQRPYRWVCETEL"
)
ASGPR_H1_DISULFIDES_1BASED: tuple[tuple[int, int], ...] = ((1, 12), (29, 124), (102, 116))
ASGPR_NATIVE_CYS_COUNT: int = 6
ASGPR_NATIVE_PRO_COUNT: int = 6

# De novo coiled-coil trimer stalks (strictly 0 Cys / 0 Pro / 0 sequon)
CC_TRI_SEQ = "GEIAAIKQEIAAIKKEIAAIKWEIAAIKQG"  # 30 aa Woolfson trimeric coiled coil
GCN4_PII_SEQ = "RMKQIEDKIEEILSKIYHIENEIARIKKLIG"  # 31 aa Harbury trimeric GCN4-pII

# Semi-rigid short (4-6 aa) and medium (8-10 aa) hinges (strictly 0 Cys / 0 Pro / 0 sequon)
HINGE_SEQS: dict[int, str] = {
    4: "GSGS",
    5: "EAAAK",
    6: "GSGGSG",
    8: "AEAAAKEA",
    9: "EAAAKGSGS",
    10: "EAAAKEAAAK",
}

SUGAR_RESNAMES: frozenset[str] = frozenset(
    {
        "NAG", "BMA", "MAN", "FUC", "GAL",
        "0LB", "2MA", "VMB", "0MB", "4YB", "6YB", "UYB", "ZMA", "YMA", "XMA", "6MA", "0MA", "0YB", "0FA",
    }
)
FUC_RESNAMES: frozenset[str] = frozenset({"FUC", "0FA"})
GAL_RESNAMES: frozenset[str] = frozenset({"GAL", "0LB"})
NAG_RESNAMES: frozenset[str] = frozenset({"NAG", "4YB", "6YB", "UYB", "0YB"})
BMA_RESNAMES: frozenset[str] = frozenset({"BMA", "VMB", "0MB"})
MAN_RESNAMES: frozenset[str] = frozenset({"MAN", "2MA", "YMA", "XMA", "6MA", "0MA"})

# Work HPC tool paths (used in generated run manifests / commands; never executed locally on GPU)
WORK_RFD3_BIN = Path("<DATA_ROOT>/miniforge3/envs/rfd3/bin/rfd3")
WORK_RFD3_CKPT = Path("<DATA_ROOT>/pd/weights/rfd3/rfd3_latest.ckpt")
WORK_MPNN_PY = Path("<DATA_ROOT>/miniforge3/envs/mpnn/bin/python")
WORK_MPNN_DIR = Path("<DATA_ROOT>/pd/tools/LigandMPNN")
WORK_LIG_MPNN_CKPT = Path(
    "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_v_32_010_25.pt"
)
WORK_SC_MPNN_CKPT = Path(
    "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_sc_v_32_002_16.pt"
)
WORK_ROSETTA_BIN = Path(
    "/opt/soft/rosetta/rosetta_bin_linux_2021.16.61629_bundle/main/source/bin/rosetta_scripts.mpi.linuxgccrelease"
)
WORK_ROSETTA_DB = Path("/opt/soft/rosetta/rosetta_bin_linux_2021.16.61629_bundle/main/database")

WAVE14B_GATES: dict[str, Any] = {
    "track_c_apo_ptm_min": 0.80,
    "track_c_apo_plddt_min": 82.0,
    "track_c_len_min": 120,
    "track_c_len_max": 160,
    "track_c_thickness_N_max_A": 12.0,
    "sushi4_polar_bsa_min_A2": 150.0,
    "sushi4_polar_bsa_max_A2": 350.0,
    "core_fuc_c45_max": 0,
    "full_bare_clash_max": 0,
    "hyd_core_min_pct": 25.0,
    "stge_max_pct": 35.0,
    "min_wy_near_gal": 2,
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def check_de_novo_hygiene(seq: str, label: str = "design") -> dict[str, Any]:
    """Enforce strict `0 Cys / 0 Pro / 0 N-X-S/T sequon` and W11-53 HYD_core / STGE composition."""
    s = seq.strip().upper()
    n = max(1, len(s))
    n_cys = s.count("C")
    n_pro = s.count("P")
    n_seq = int(proposals.sequon_count(s))
    hyd_pct = 100.0 * sum(1 for aa in s if aa in solubility.HYDROPHOBIC) / float(n)
    stge_pct = 100.0 * sum(1 for aa in s if aa in "STGE") / float(n)
    ok_000 = bool(s) and (n_cys == 0) and (n_pro == 0) and (n_seq == 0) and ("X" not in s)
    ok_w11_53 = (
        ok_000
        and (hyd_pct >= WAVE14B_GATES["hyd_core_min_pct"])
        and (stge_pct < WAVE14B_GATES["stge_max_pct"])
    )
    return {
        "label": label,
        "length": len(s),
        "n_cys": n_cys,
        "n_pro": n_pro,
        "n_sequons": n_seq,
        "hygiene_000": f"{n_cys}/{n_pro}/{n_seq}",
        "hygiene_000_ok": ok_000,
        "hyd_core_pct": round(hyd_pct, 2),
        "stge_pct": round(stge_pct, 2),
        "w11_53_seq_pass": ok_w11_53,
    }


def _check_native_scaffold_hygiene(
    full_seq: str,
    *,
    native_core_len: int,
    expected_native_cys: int,
    expected_native_pro: int,
    label: str,
) -> dict[str, Any]:
    """Enforce native waiver strictly inside `[0:native_core_len]` and 0/0/0 everywhere de novo."""
    s = full_seq.strip().upper()
    core = s[:native_core_len]
    ext = s[native_core_len:]
    core_cys = core.count("C")
    core_pro = core.count("P")
    core_seq = int(proposals.sequon_count(core))
    if core_cys != expected_native_cys or core_pro != expected_native_pro or core_seq != 0:
        raise ValueError(
            f"{label}: native core Cys/Pro/sequon mismatch ({core_cys}/{core_pro}/{core_seq} "
            f"!= {expected_native_cys}/{expected_native_pro}/0)"
        )
    ext_hyg = (
        check_de_novo_hygiene(ext, label=f"{label}_extension")
        if ext
        else {"hygiene_000_ok": True, "n_cys": 0, "n_pro": 0, "n_sequons": 0}
    )
    if not ext_hyg["hygiene_000_ok"]:
        raise ValueError(f"{label}: de novo extension violates 0/0/0 hygiene: {ext_hyg}")
    if proposals.sequon_count(s) != 0:
        raise ValueError(f"{label}: junction created an N-X-S/T sequon in {s!r}")
    return {
        "length": len(s),
        "native_core_len": native_core_len,
        "ext_len": len(ext),
        "total_cys": s.count("C"),
        "total_pro": s.count("P"),
        "total_sequons": int(proposals.sequon_count(s)),
        "de_novo_ext_000": f"{ext_hyg['n_cys']}/{ext_hyg['n_pro']}/{ext_hyg['n_sequons']}",
        "hygiene_ok": True,
    }


# ---------------------------------------------------------------------------
# Target & Chimeric MSA Loading / Validation (W10-05 + W11-19 + W11-52)
# ---------------------------------------------------------------------------
def _count_a3m_homologs(a3m_text: str) -> int:
    recs = predictor.parse_a3m(a3m_text)
    return max(0, len(recs) - 1)


def load_verified_s4s5_8ser_target(
    *,
    fasta_path: Path = DEFAULT_S4S5_8SER_FASTA,
    msa_json_path: Path = DEFAULT_S4S5_8SER_MSA_JSON,
    full_bare_cif: Path | None = None,
    min_homologs: int = MIN_TARGET_MSA_HOMOLOGS,
) -> dict[str, Any]:
    """Load `Sushi 4-5 8x SER (549..726)` and enforce `assert_target_cut_scar_clean` + real MSA."""
    if not msa_json_path.exists():
        raise FileNotFoundError(f"Sushi 4-5 8x SER MSA JSON missing: {msa_json_path}")
    fb_cif = w14.resolve_full_bare_cif(full_bare_cif)
    lines = [
        ln.strip()
        for ln in fasta_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.startswith(">")
    ]
    t_seq = "".join(lines).upper()
    audit = structure.assert_target_cut_scar_clean(
        target_seq=t_seq,
        full_bare_cif=fb_cif,
        crop_range=SUSHI45_CROP_RANGE,
        target_msa_json=msa_json_path,
        glycan_site_residue=SUSHI45_N624_LOCAL_POS,
        glycoform="A3G3F",
    )
    if not audit.get("msa_checked"):
        raise ValueError(f"Sushi 4-5 8x SER target failed msa_checked: {audit}")
    unpaired, _, _ = predictor.extract_msa_fields(msa_json_path, t_seq)
    n_hom = _count_a3m_homologs(unpaired)
    if n_hom < int(min_homologs):
        raise ValueError(
            f"Sushi 4-5 8x SER MSA has only {n_hom} homolog rows (< {min_homologs}) in {msa_json_path}"
        )
    return {
        "target_seq": t_seq,
        "crop_range": list(SUSHI45_CROP_RANGE),
        "n624_local_1based": SUSHI45_N624_LOCAL_POS,
        "msa_fields": (unpaired, "", []),
        "n_homolog_rows": n_hom,
        "cut_scar_audit": audit,
        "full_bare_cif": str(fb_cif),
    }


def _mask_a3m_positions(a3m_text: str, query_seq: str, mask_idx0: Sequence[int]) -> str:
    """Update query row and mask homolog columns to '-' at mutated 0-based indices (`W10-05`)."""
    recs = predictor.parse_a3m(a3m_text)
    if not recs:
        raise ValueError("Cannot mask empty A3M text")
    mask_set = {int(i) for i in mask_idx0 if int(i) >= 0}
    out_lines: list[str] = [f"{recs[0][0]}\n{query_seq}"]
    for hdr, row in recs[1:]:
        if not mask_set:
            out_lines.append(f"{hdr}\n{row}")
            continue
        buf: list[str] = []
        col = 0
        for ch in row:
            if ch.islower():
                buf.append(ch)
            else:
                buf.append("-" if col in mask_set else ch)
                col += 1
        if col != len(query_seq):
            raise ValueError(f"Homolog {hdr} has {col} columns != query len {len(query_seq)}")
        out_lines.append(f"{hdr}\n{''.join(buf)}")
    return "\n".join(out_lines) + "\n"


def _load_validated_unpaired_msa(
    msa_json: Path,
    expected_seq: str,
    *,
    min_homologs: int,
    label: str,
) -> tuple[str, int]:
    """Load unpairedMsa from JSON, aborting if missing, mismatched, or below `min_homologs`."""
    if not msa_json.exists():
        raise FileNotFoundError(f"{label}: required real MSA JSON not found: {msa_json}")
    unpaired, _, _ = predictor.extract_msa_fields(msa_json, expected_seq)
    recs = predictor.parse_a3m(unpaired)
    if not recs:
        raise ValueError(f"{label}: empty A3M in {msa_json}")
    q_match = "".join(ch for ch in recs[0][1] if not ch.islower()).upper()
    if q_match != expected_seq:
        raise ValueError(
            f"{label}: MSA query mismatch in {msa_json}: len={len(q_match)} vs expected {len(expected_seq)}"
        )
    n_hom = len(recs) - 1
    if n_hom < int(min_homologs):
        raise ValueError(
            f"{label}: MSA in {msa_json} has only {n_hom} homolog rows (< {min_homologs}; 1-row dummy MSAs forbidden)"
        )
    return unpaired, n_hom


def build_gal3_chimeric_msa_fields(
    *,
    gal3_mut_key: str = "WT",
    explicit_muts_1kjl: Sequence[tuple[int, str, str]] | None = None,
    tail_seq: str = "",
    gal3_msa_json: Path = DEFAULT_GAL3C_MSA_JSON,
    min_homologs: int = MIN_GAL3_MSA_HOMOLOGS,
) -> tuple[str, str, str, list[Any]]:
    """Build canonical `1KJL` Gal-3 C173S sequence + padded chimeric unpairedMsa (`pairedMsa=''`, `templates=[]`)."""
    core_chars = list(GAL3C_C173S_SEQ)
    mask_idx0: list[int] = []
    if explicit_muts_1kjl is not None:
        for res1, exp_wt, new_aa in explicit_muts_1kjl:
            idx0 = int(res1) - GAL3C_RESID_START
            if not (0 <= idx0 < len(core_chars)):
                raise ValueError(f"1KJL resid {res1} out of range 113..250")
            if core_chars[idx0] != exp_wt:
                raise ValueError(f"Expected {exp_wt} at 1KJL resid {res1} (idx0={idx0}), got {core_chars[idx0]}")
            core_chars[idx0] = new_aa
            mask_idx0.append(idx0)
        label_key = "custom_" + "_".join(f"{wt}{r}{nw}" for r, wt, nw in explicit_muts_1kjl)
    else:
        if gal3_mut_key not in GAL3C_ATTEN_MUTS_0BASED:
            raise ValueError(f"Unknown Gal-3 mutant {gal3_mut_key!r}")
        idx0, exp_wt, new_aa = GAL3C_ATTEN_MUTS_0BASED[gal3_mut_key]
        if idx0 >= 0:
            if core_chars[idx0] != exp_wt:
                raise ValueError(f"Expected {exp_wt} at 0-idx {idx0} in Gal3C, got {core_chars[idx0]}")
            core_chars[idx0] = new_aa
            mask_idx0.append(idx0)
        label_key = gal3_mut_key
    core_seq = "".join(core_chars)
    tail = tail_seq.strip().upper()
    full_seq = core_seq + tail

    raw_unpaired, _ = _load_validated_unpaired_msa(
        gal3_msa_json, GAL3C_C173S_SEQ, min_homologs=min_homologs, label=f"gal3_{label_key}"
    )
    masked_core = _mask_a3m_positions(raw_unpaired, core_seq, mask_idx0)

    if tail:
        unpaired, paired, templates = predictor.build_domain_insertion_msa_fields(
            masked_core, core_seq, len(core_seq), tail
        )
    else:
        unpaired, paired, templates = masked_core, "", []
    return full_seq, unpaired, paired, templates


def build_asgpr_msa_fields(
    *,
    tail_seq: str = "",
    asgpr_msa_json: Path = DEFAULT_ASGPR_MSA_JSON,
    min_homologs: int = MIN_ASGPR_MSA_HOMOLOGS,
) -> tuple[str, str, str, list[Any]]:
    """Build clean 128-aa ASGPR H1 CRD sequence + padded real MSA (`pairedMsa=''`, `templates=[]`)."""
    tail = tail_seq.strip().upper()
    full_seq = ASGPR_H1_153_280_SEQ + tail
    raw_unpaired, _ = _load_validated_unpaired_msa(
        asgpr_msa_json, ASGPR_H1_153_280_SEQ, min_homologs=min_homologs, label="asgpr_h1"
    )
    if tail:
        unpaired, paired, templates = predictor.build_domain_insertion_msa_fields(
            raw_unpaired, ASGPR_H1_153_280_SEQ, len(ASGPR_H1_153_280_SEQ), tail
        )
        return full_seq, unpaired, paired, templates
    return full_seq, raw_unpaired, "", []


# ---------------------------------------------------------------------------
# AF3 Multichain Payload Builder (Monomer / Trimer + Optional Ca2+)
# ---------------------------------------------------------------------------
def build_wave14b_af3_json(
    *,
    name: str,
    target_info: Mapping[str, Any] | None,
    binder_chains: Sequence[Mapping[str, Any]],
    glycoform: str | None = "A3G3F",
    n_ca2_ions: int = 0,
    seed: int = 101,
) -> dict[str, Any]:
    """Build AF3 v1 JSON for monomer/multimer target+glycan+binder complexes cleanly."""
    sequences: list[dict[str, Any]] = []
    bonded_pairs: list[list[list[Any]]] = []
    used_chains: set[str] = set()

    if target_info is not None:
        t_seq = str(target_info["target_seq"])
        t_unp, t_par, t_tpl = target_info["msa_fields"]
        used_chains.add("A")
        sequences.append(
            {
                "protein": {
                    "id": "A",
                    "sequence": t_seq,
                    "unpairedMsa": t_unp,
                    "pairedMsa": t_par,
                    "templates": list(t_tpl),
                }
            }
        )

    for bspec in binder_chains:
        cid = str(bspec["chain_id"])
        used_chains.add(cid)
        b_seq = str(bspec["sequence"]).strip().upper()
        b_unp = str(bspec.get("unpairedMsa") or f">{cid}\n{b_seq}\n")
        sequences.append(
            {
                "protein": {
                    "id": cid,
                    "sequence": b_seq,
                    "unpairedMsa": b_unp,
                    "pairedMsa": "",
                    "templates": [],
                }
            }
        )

    if target_info is not None and glycoform is not None:
        nodes = predictor.GLYCOFORM_TREES[glycoform]
        g_cids = predictor._next_available_chain_ids(used_chains, len(nodes))
        node_map = {node.node_id: g_cids[i] for i, node in enumerate(nodes)}
        anchor_res = int(target_info["n624_local_1based"])
        for node in nodes:
            sequences.append({"ligand": {"id": node_map[node.node_id], "ccdCodes": [node.ccd]}})
        for node in nodes:
            child_cid = node_map[node.node_id]
            p_ref: list[Any] = (
                ["A", anchor_res, node.parent_atom]
                if node.parent_id == "ASN"
                else [node_map[node.parent_id], 1, node.parent_atom]
            )
            bonded_pairs.append([p_ref, [child_cid, 1, node.child_atom]])

    if int(n_ca2_ions) > 0:
        ca_cids = predictor._next_available_chain_ids(used_chains, int(n_ca2_ions))
        for ca_cid in ca_cids:
            sequences.append({"ligand": {"id": ca_cid, "ccdCodes": ["CA"]}})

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


# ---------------------------------------------------------------------------
# Track B: 12 Hinged C3 Coiled-Coil Trimers (6x Canonical Gal-3 + 6x ASGPR H1)
# ---------------------------------------------------------------------------
def build_track_b_candidates(
    *,
    gal3_msa_json: Path = DEFAULT_GAL3C_MSA_JSON,
    asgpr_msa_json: Path = DEFAULT_ASGPR_MSA_JSON,
) -> list[dict[str, Any]]:
    """Build 12 Track B hinged C3 coiled-coil trimers (6x canonical 1KJL Gal-3 + 6x ASGPR H1)."""
    cands: list[dict[str, Any]] = []

    # 6x canonical 1KJL Gal-3 C173S hinged C3 trimers (short 4-6 aa + medium 8-10 aa hinges)
    gal3_trimer_specs = [
        ("w14c_tb_gal3_r144s_h4_cctri", "R144S", 4, "short", "CC-Tri", CC_TRI_SEQ),
        ("w14c_tb_gal3_n174a_h5_gcn4", "N174A", 5, "short", "GCN4-pII", GCN4_PII_SEQ),
        ("w14c_tb_gal3_wt_h6_cctri", "WT", 6, "short", "CC-Tri", CC_TRI_SEQ),
        ("w14c_tb_gal3_r144s_h8_gcn4", "R144S", 8, "medium", "GCN4-pII", GCN4_PII_SEQ),
        ("w14c_tb_gal3_n174a_h9_cctri", "N174A", 9, "medium", "CC-Tri", CC_TRI_SEQ),
        ("w14c_tb_gal3_k176a_h10_gcn4", "K176A", 10, "medium", "GCN4-pII", GCN4_PII_SEQ),
    ]
    for cid, mut_k, hlen, hclass, stalk_name, stalk_seq in gal3_trimer_specs:
        hinge = HINGE_SEQS[hlen]
        tail = hinge + stalk_seq
        seq, unp, _, _ = build_gal3_chimeric_msa_fields(
            gal3_mut_key=mut_k, tail_seq=tail, gal3_msa_json=gal3_msa_json
        )
        hyg = _check_native_scaffold_hygiene(
            seq,
            native_core_len=len(GAL3C_C173S_SEQ),
            expected_native_cys=GAL3C_NATIVE_CYS_COUNT,
            expected_native_pro=GAL3C_NATIVE_PRO_COUNT,
            label=cid,
        )
        chains = [{"chain_id": c, "sequence": seq, "unpairedMsa": unp} for c in ("B", "C", "D")]
        cands.append(
            {
                "cand_id": cid,
                "track": "track_b",
                "architecture": "c3_homotrimer_gal3",
                "gal3_mutant": mut_k,
                "hinge_len": hlen,
                "hinge_class": hclass,
                "hinge_seq": hinge,
                "stalk": stalk_name,
                "n_ca2_ions": 0,
                "msa_homolog_rows": _count_a3m_homologs(unp),
                "binder_chains": chains,
                "hygiene": hyg,
            }
        )

    # 6x ASGPR H1 (5JPV 153..280, 3 disulfides, 9x Ca2+/trimer) hinged C3 trimers (short + medium)
    asgpr_trimer_specs = [
        ("w14c_tb_asgpr_h4_cctri", 4, "short", "CC-Tri", CC_TRI_SEQ),
        ("w14c_tb_asgpr_h5_gcn4", 5, "short", "GCN4-pII", GCN4_PII_SEQ),
        ("w14c_tb_asgpr_h6_cctri", 6, "short", "CC-Tri", CC_TRI_SEQ),
        ("w14c_tb_asgpr_h8_gcn4", 8, "medium", "GCN4-pII", GCN4_PII_SEQ),
        ("w14c_tb_asgpr_h9_cctri", 9, "medium", "CC-Tri", CC_TRI_SEQ),
        ("w14c_tb_asgpr_h10_gcn4", 10, "medium", "GCN4-pII", GCN4_PII_SEQ),
    ]
    for cid, hlen, hclass, stalk_name, stalk_seq in asgpr_trimer_specs:
        hinge = HINGE_SEQS[hlen]
        tail = hinge + stalk_seq
        seq, unp, _, _ = build_asgpr_msa_fields(tail_seq=tail, asgpr_msa_json=asgpr_msa_json)
        hyg = _check_native_scaffold_hygiene(
            seq,
            native_core_len=len(ASGPR_H1_153_280_SEQ),
            expected_native_cys=ASGPR_NATIVE_CYS_COUNT,
            expected_native_pro=ASGPR_NATIVE_PRO_COUNT,
            label=cid,
        )
        chains = [{"chain_id": c, "sequence": seq, "unpairedMsa": unp} for c in ("B", "C", "D")]
        cands.append(
            {
                "cand_id": cid,
                "track": "track_b",
                "architecture": "c3_homotrimer_asgpr",
                "hinge_len": hlen,
                "hinge_class": hclass,
                "hinge_seq": hinge,
                "stalk": stalk_name,
                "n_ca2_ions": 9,
                "msa_homolog_rows": _count_a3m_homologs(unp),
                "binder_chains": chains,
                "hygiene": hyg,
            }
        )
    return cands


def build_track_b2_s4lock_candidates(
    *,
    gal3_msa_json: Path = DEFAULT_GAL3C_MSA_JSON,
) -> list[dict[str, Any]]:
    """Build the 4 Track B2 Sushi 4 electrostatic/polar site-lock variants on `w14c_tb_gal3_r144s_h8_gcn4`."""
    hinge = HINGE_SEQS[8]
    tail = hinge + GCN4_PII_SEQ
    cands: list[dict[str, Any]] = []
    for cid, muts in TRACK_B2_S4LOCK_SPECS:
        seq, unp, _, _ = build_gal3_chimeric_msa_fields(
            explicit_muts_1kjl=muts, tail_seq=tail, gal3_msa_json=gal3_msa_json
        )
        hyg = _check_native_scaffold_hygiene(
            seq,
            native_core_len=len(GAL3C_C173S_SEQ),
            expected_native_cys=GAL3C_NATIVE_CYS_COUNT,
            expected_native_pro=GAL3C_NATIVE_PRO_COUNT,
            label=cid,
        )
        # Preserve C173S (idx0=60) and R144S (idx0=31)
        if seq[60] != "S" or seq[31] != "S":
            raise ValueError(f"{cid}: expected C173S & R144S preserved, got {seq[60]} / {seq[31]}")
        chains = [{"chain_id": c, "sequence": seq, "unpairedMsa": unp} for c in ("B", "C", "D")]
        cands.append(
            {
                "cand_id": cid,
                "track": "track_b2",
                "base_scaffold": "w14c_tb_gal3_r144s_h8_gcn4",
                "architecture": "c3_homotrimer_gal3_s4lock",
                "gal3_mutant": "R144S",
                "s4lock_mutations": [f"{wt}{r}{nw}" for r, wt, nw in muts],
                "masked_cols_0based": sorted(r - GAL3C_RESID_START for r, _, _ in muts),
                "hinge_len": 8,
                "hinge_class": "medium",
                "hinge_seq": hinge,
                "stalk": "GCN4-pII",
                "n_ca2_ions": 0,
                "msa_homolog_rows": _count_a3m_homologs(unp),
                "binder_chains": chains,
                "hygiene": hyg,
            }
        )
    return cands


# ---------------------------------------------------------------------------
# Open MD Seed Selection & 3D Anchor Geometry Analysis (Used by Wave 14C)
# ---------------------------------------------------------------------------
def select_most_open_medoids(
    *,
    r1_gg_path: Path | None = None,
    gt_5ns_dir: Path | None = None,
    r2_gt_path: Path | None = None,
    gg05_dir: Path | None = None,
    full_bare_cif: Path | None = None,
    min_medoid_weight: float = 0.15,
) -> dict[str, dict[str, Any]]:
    """Select the highest solid_5A/solid_8A open cluster medoids (`w >= 0.15`, clear `Gal-M`) from `gg` & `5ns gt`."""
    r1_gg_p = DEFAULT_R1_GG_TRAJ if r1_gg_path is None else r1_gg_path
    gt_5ns_p = DEFAULT_GT_5NS_DIR if gt_5ns_dir is None else gt_5ns_dir
    r2_gt_p = DEFAULT_R2_GT_TRAJ if r2_gt_path is None else r2_gt_path
    gg05_p = DEFAULT_GG05_DIR if gg05_dir is None else gg05_dir

    fb_path = w14.resolve_full_bare_cif(full_bare_cif)
    fb_cx = structure.load_structure(fb_path, target_chain="A", binder_chain="A")
    fb_t = fb_cx.all_chains.get("A", fb_cx.target)
    fb_split = w14._split_full_bare_domains(fb_t)
    rays = w14.fibonacci_sphere(128)

    sources: list[tuple[str, Path]] = []
    if r1_gg_p.exists():
        sources.append(("gg_open", r1_gg_p))
    elif gg05_p.exists():
        sources.append(("gg_open", gg05_p))
    if gt_5ns_p.exists():
        sources.append(("gt_open", gt_5ns_p))
    elif r2_gt_p.exists():
        sources.append(("gt_open", r2_gt_p))

    picked: dict[str, dict[str, Any]] = {}
    for label, spath in sources:
        ens = w14.load_md_ensemble(spath)
        frames = list(ens["frames"])
        if not frames:
            continue
        kmeds = w14.cluster_basin_kmedoids(
            frames, fb_t, n_clusters=min(5, len(frames)), min_weight=min_medoid_weight
        )
        sel_meds = [m for m in kmeds if m["selected_ge_min_weight"]] or kmeds
        fr_by_idx = {int(fr["frame_idx"]): fr for fr in frames}

        best_rec: dict[str, Any] | None = None
        best_fr: dict[str, Any] | None = None
        best_meta: dict[str, Any] | None = None
        best_score = -1.0
        for m in sel_meds:
            fr = fr_by_idx[int(m["frame_idx"])]
            rec = w14.compute_frame_geometry_and_sasa(fr, fb_t, fb_split, rays)
            pg = rec["per_gal"]
            if float(pg["M"]["min_dist_full994_A"]) < 10.0:
                continue
            sa5_sum = sum(float(pg[g]["approach_solid_angle_frac"]) for g in ("L", "M", "N"))
            sa8_sum = sum(float(pg[g]["approach_solid_angle_8A_frac"]) for g in ("L", "M", "N"))
            sc = sa5_sum + sa8_sum + 0.05 * min(float(pg[g]["min_dist_full994_A"]) for g in ("L", "M", "N"))
            if sc > best_score:
                best_score = sc
                best_rec = rec
                best_fr = fr
                best_meta = m
        if best_rec is not None and best_fr is not None and best_meta is not None:
            pg = best_rec["per_gal"]
            picked[label] = {
                "label": label,
                "source_path": str(spath),
                "cluster_id": int(best_meta["cluster_id"]),
                "frame_idx": int(best_meta["frame_idx"]),
                "population_weight": float(best_meta["population_weight"]),
                "solid_angle_5A": {g: round(float(pg[g]["approach_solid_angle_frac"]), 4) for g in ("L", "M", "N")},
                "solid_angle_8A": {g: round(float(pg[g]["approach_solid_angle_8A_frac"]), 4) for g in ("L", "M", "N")},
                "min_dist_full994_A": {g: round(float(pg[g]["min_dist_full994_A"]), 3) for g in ("L", "M", "N")},
                "frame": best_fr,
                "geom": best_rec,
                "full_bare_target": fb_t,
                "full_bare_split": fb_split,
            }
    return picked


def analyze_track_a_galm_anchor(
    open_medoid: Mapping[str, Any],
    crd_template: w14.LectinTemplate,
) -> dict[str, Any]:
    """Place `crd_template` onto `Gal-M` and compute `Gal-L` gap, `Gal-N` distance, and `Sushi 4` patch targets."""
    al = open_medoid["geom"]["aligned_state"]
    g_al: dict[str, structure.ChainAtoms] = al["glycan_chains"]
    t_al: structure.ChainAtoms = al["target"]
    offset = int(al["offset_to_mature"])

    ring_m = w14._extract_sugar_ring_xyz(g_al["M"], int(g_al["M"].resids[0]))
    rmsd_m, mod_m = w14._place_single_site_lectin(crd_template, ring_m, site_idx=0)
    crd_xyz = mod_m["xyz"]

    gal_l_xyz = g_al["L"].xyz
    gal_n_xyz = g_al["N"].xyz
    d_l, _ = cKDTree(crd_xyz).query(gal_l_xyz)
    min_gap_l = float(np.min(d_l))
    l_facing_resids = sorted(
        {
            int(crd_template.protein_resids[i])
            for i in range(len(crd_template.protein_xyz))
            if float(np.min(np.linalg.norm(gal_l_xyz - crd_xyz[i][None, :], axis=1))) <= 12.0
        }
    )

    gal_n_cen = gal_n_xyz.mean(axis=0)
    d_n_to_n_term = float(np.linalg.norm(mod_m["n_ca"] - gal_n_cen))
    d_n_to_c_term = float(np.linalg.norm(mod_m["c_ca"] - gal_n_cen))

    s4_prox = w14._compute_sushi4_proximity_map(
        {"CRD_M": crd_xyz},
        mod_m["n_ca"],
        mod_m["c_ca"],
        t_al,
        offset,
        patch_range=SUSHI4_POLAR_PATCH_MATURE_RANGE,
    )

    fb_split = open_medoid["full_bare_split"]
    crd_ext_clashes, _, crd_ext_min = w14._count_clashes(crd_xyz, fb_split["ext_xyz"], cutoff=2.5)
    crd_s4_clashes, _, crd_s4_min = w14._count_clashes(crd_xyz, t_al.xyz, cutoff=2.5)
    e_fuc_xyz = g_al["E"].xyz if "E" in g_al else np.zeros((0, 3), dtype=np.float64)
    _, _, min_dist_fuc = w14._count_clashes(crd_xyz, e_fuc_xyz, cutoff=2.5)

    return {
        "template": crd_template.name,
        "ring_m_fit_rmsd_A": round(rmsd_m, 3),
        "gal_l_flank_min_dist_A": round(min_gap_l, 2),
        "gal_l_gap_in_2_12A_window": bool(2.0 <= min_gap_l <= 12.0),
        "l_facing_crd_resids": l_facing_resids[:12],
        "dist_crd_n_term_to_galN_A": round(d_n_to_n_term, 2),
        "dist_crd_c_term_to_galN_A": round(d_n_to_c_term, 2),
        "crd_m_full994_ext_clashes_25A": crd_ext_clashes,
        "crd_m_full994_ext_min_dist_A": crd_ext_min,
        "crd_m_sushi45_clashes_25A": crd_s4_clashes,
        "crd_m_sushi45_min_dist_A": crd_s4_min,
        "crd_m_core_fuc_min_dist_A": min_dist_fuc,
        "sushi4_polar_targets_6_14A": s4_prox["polar_residues_within_14A"][:8],
    }


def filter_stage0_apo_gate(
    candidates: Sequence[Mapping[str, Any]],
    apo_metrics_by_id: Mapping[str, Mapping[str, Any]],
    *,
    ptm_min: float = WAVE14B_GATES["track_c_apo_ptm_min"],
    plddt_min: float = WAVE14B_GATES["track_c_apo_plddt_min"],
    require_de_novo_000: bool = True,
) -> list[dict[str, Any]]:
    """Enforce Stage 0 `W11-53` `apo` monomer AF3 gate (`pTM >= 0.80`, `pLDDT >= 82`)."""
    passed: list[dict[str, Any]] = []
    for cand in candidates:
        cid = str(cand["cand_id"])
        seq = str(cand["binder_chains"][0]["sequence"])
        if require_de_novo_000:
            hyg = check_de_novo_hygiene(seq, label=cid)
            seq_ok = bool(hyg["w11_53_seq_pass"])
        else:
            seq_ok = (seq.count("C") == 0) and (proposals.sequon_count(seq) == 0)
        m = apo_metrics_by_id.get(cid, {})
        ptm = float(m.get("apo_ptm", 0.0))
        plddt = float(m.get("apo_plddt", 0.0))
        if seq_ok and ptm >= float(ptm_min) and plddt >= float(plddt_min):
            passed.append({**dict(cand), "apo_ptm": ptm, "apo_plddt": plddt, "stage0_apo_pass": True})
    return passed


filter_track_c_stage0_apo = filter_stage0_apo_gate


# ---------------------------------------------------------------------------
# Dynamic Glycan Chain-Role Resolution & 3D Complex Scorer
# ---------------------------------------------------------------------------
def _parse_cif_struct_conn_bonds(cif_text: str) -> list[tuple[str, str, str, str]]:
    """Extract covalent `(chain1, atom1, chain2, atom2)` edges from mmCIF `_struct_conn`."""
    lines = cif_text.splitlines()
    n = len(lines)
    i = 0
    bonds: list[tuple[str, str, str, str]] = []
    while i < n:
        if lines[i].strip() == "loop_":
            i += 1
            headers: list[str] = []
            while i < n and lines[i].strip().startswith("_"):
                headers.append(lines[i].strip())
                i += 1
            if headers and all(h.startswith("_struct_conn.") for h in headers):
                col = {h.split(".", 1)[1]: idx for idx, h in enumerate(headers)}
                i_type = col.get("conn_type_id")
                i_c1 = col.get("ptnr1_auth_asym_id", col.get("ptnr1_label_asym_id"))
                i_a1 = col.get("ptnr1_label_atom_id", col.get("ptnr1_auth_atom_id"))
                i_c2 = col.get("ptnr2_auth_asym_id", col.get("ptnr2_label_asym_id"))
                i_a2 = col.get("ptnr2_label_atom_id", col.get("ptnr2_auth_atom_id"))
                while i < n:
                    raw = lines[i].strip()
                    if not raw or raw.startswith("#"):
                        i += 1
                        continue
                    if raw == "loop_" or raw.startswith("_") or raw.startswith("data_"):
                        break
                    toks = structure._split_cif_line(raw)
                    i += 1
                    if len(toks) < len(headers):
                        continue
                    if i_type is not None and toks[i_type].lower() not in ("covale", "covale_glycosylation"):
                        continue
                    if i_c1 is None or i_a1 is None or i_c2 is None or i_a2 is None:
                        continue
                    bonds.append(
                        (
                            toks[i_c1].strip(),
                            toks[i_a1].strip().upper(),
                            toks[i_c2].strip(),
                            toks[i_a2].strip().upper(),
                        )
                    )
                continue
        i += 1
    return bonds


def _infer_3d_glycan_bonds(
    sugar_chains: Mapping[str, structure.ChainAtoms],
    target_ch: structure.ChainAtoms,
) -> list[tuple[str, str, str, str]]:
    """Reconstruct `(parent_cid, parent_atom, child_cid, 'C1')` from 3D coordinates when metadata lacks bonds."""
    bonds: list[tuple[str, str, str, str]] = []
    # 1) Find root R1 attached to ASN ND2
    nd2_pts = [
        pt
        for r_idx, rn in enumerate(target_ch.resnames)
        if rn.strip().upper() == "ASN" and (pt := target_ch._atom_coord(r_idx, "ND2")) is not None
    ]
    r1_cid: str | None = None
    best_nd2 = 3.2
    for cid, ch in sugar_chains.items():
        if ch.n_res == 0 or ch.resnames[0].strip().upper() not in NAG_RESNAMES:
            continue
        c1 = ch._atom_coord(0, "C1")
        if c1 is None:
            continue
        for nd2 in nd2_pts:
            d = float(np.linalg.norm(c1 - nd2))
            if d < best_nd2:
                best_nd2 = d
                r1_cid = cid
    if r1_cid is not None:
        bonds.append((target_ch.chain_id, "ND2", r1_cid, "C1"))

    # 2) Link every child sugar C1 to closest parent sugar acceptor atom (O2, O3, O4, O6) <= 2.2 A
    for c_cid, c_ch in sugar_chains.items():
        if c_cid == r1_cid or c_ch.n_res == 0:
            continue
        c1 = c_ch._atom_coord(0, "C1")
        if c1 is None:
            continue
        best_d = 2.2
        best_parent: tuple[str, str] | None = None
        for p_cid, p_ch in sugar_chains.items():
            if p_cid == c_cid or p_ch.n_res == 0:
                continue
            for oname in ("O2", "O3", "O4", "O6"):
                o_pt = p_ch._atom_coord(0, oname)
                if o_pt is None:
                    continue
                d = float(np.linalg.norm(c1 - o_pt))
                if d < best_d:
                    best_d = d
                    best_parent = (p_cid, oname)
        if best_parent is not None:
            bonds.append((best_parent[0], best_parent[1], c_cid, "C1"))
    return bonds


def resolve_glycan_role_chains(
    struct_path: Path | None,
    cx: structure.ComplexCoords,
    *,
    af3_json: Mapping[str, Any] | Path | None = None,
    target_chain: str = "A",
) -> dict[str, Any]:
    """Dynamically resolve `FUC`, `stem`, and `Gal-L`/`Gal-M`/`Gal-N` chain IDs from JSON/CIF/3D.

    Priority:
      1. `af3_json["bondedAtomPairs"]` + `resname` (explicit `I:O4`->`Gal-L`, `J:O4`->`Gal-M`, `K:O4`->`Gal-N`).
      2. CIF `_struct_conn` covalent edges (`covale`) + `resname`.
      3. 3D glycosidic bond reconstruction (`C1`-`O2/O3/O4/O6 <= 2.2 A`) + `resname`.
    """
    sugar_chains: dict[str, structure.ChainAtoms] = {
        cid: ch
        for cid, ch in cx.all_chains.items()
        if ch.n_res > 0 and all(rn.strip().upper() in SUGAR_RESNAMES for rn in ch.resnames)
    }
    resname_of = {cid: ch.resnames[0].strip().upper() for cid, ch in sugar_chains.items()}
    fuc_chains = sorted(cid for cid, rn in resname_of.items() if rn in FUC_RESNAMES)
    gal_chains = sorted(cid for cid, rn in resname_of.items() if rn in GAL_RESNAMES)

    raw_edges: list[tuple[str, str, str, str]] = []
    source = "none"
    if af3_json is not None:
        payload = (
            json.loads(Path(af3_json).read_text(encoding="utf-8"))
            if isinstance(af3_json, (str, Path))
            else dict(af3_json)
        )
        for pair in payload.get("bondedAtomPairs") or []:
            if len(pair) != 2:
                continue
            c1, _, a1 = str(pair[0][0]), pair[0][1], str(pair[0][2]).strip().upper()
            c2, _, a2 = str(pair[1][0]), pair[1][1], str(pair[1][2]).strip().upper()
            raw_edges.append((c1, a1, c2, a2))
        if raw_edges:
            source = "af3_json_bondedAtomPairs"

    if not raw_edges and struct_path is not None and struct_path.exists():
        txt = struct_path.read_text(encoding="utf-8")
        if "_struct_conn." in txt:
            raw_edges = _parse_cif_struct_conn_bonds(txt)
            if raw_edges:
                source = "cif_struct_conn"

    if not raw_edges and sugar_chains:
        t_ch = cx.all_chains.get(target_chain, cx.target)
        raw_edges = _infer_3d_glycan_bonds(sugar_chains, t_ch)
        if raw_edges:
            source = "3d_proximity"

    # Build oriented parent -> child map: (parent_cid, parent_atom) -> [child_cid, ...]
    children_map: dict[tuple[str, str], list[str]] = {}
    prot_anchored_nags: list[str] = []
    for c1, a1, c2, a2 in raw_edges:
        if c1 == target_chain and c2 in sugar_chains and a2 == "C1":
            prot_anchored_nags.append(c2)
        elif c2 == target_chain and c1 in sugar_chains and a1 == "C1":
            prot_anchored_nags.append(c1)
        elif c1 in sugar_chains and c2 in sugar_chains:
            if a2 == "C1" and a1 != "C1":
                children_map.setdefault((c1, a1), []).append(c2)
            elif a1 == "C1" and a2 != "C1":
                children_map.setdefault((c2, a2), []).append(c1)

    def _pick_child(parent_cid: str | None, atom_name: str, allowed_rns: frozenset[str] | None = None) -> str | None:
        if parent_cid is None:
            return None
        for ch_cid in children_map.get((parent_cid, atom_name), ()):
            if allowed_rns is None or resname_of.get(ch_cid) in allowed_rns:
                return ch_cid
        return None

    r1 = prot_anchored_nags[0] if prot_anchored_nags else None
    if r1 is None:
        # Infer R1 as a NAG chain having an O4 child and/or O6 FUC child
        for cid, rn in sorted(resname_of.items()):
            if rn in NAG_RESNAMES and ((cid, "O4") in children_map or (cid, "O6") in children_map):
                if _pick_child(cid, "O4", NAG_RESNAMES) is not None:
                    r1 = cid
                    break

    r2 = _pick_child(r1, "O4", NAG_RESNAMES)
    r3 = _pick_child(r2, "O4", BMA_RESNAMES)
    r4 = _pick_child(r3, "O3", MAN_RESNAMES)
    r5 = _pick_child(r3, "O6", MAN_RESNAMES)
    r6 = _pick_child(r4, "O2", NAG_RESNAMES)  # I (3-arm b1,2-GlcNAc -> Gal-L)
    r7 = _pick_child(r4, "O4", NAG_RESNAMES)  # J (3-arm b1,4-GlcNAc -> Gal-M)
    r8 = _pick_child(r5, "O2", NAG_RESNAMES)  # K (6-arm b1,2-GlcNAc -> Gal-N)

    gal_arm_chains: dict[str, str | None] = {
        "L": _pick_child(r6, "O4", GAL_RESNAMES),
        "M": _pick_child(r7, "O4", GAL_RESNAMES),
        "N": _pick_child(r8, "O4", GAL_RESNAMES),
    }

    # Synthetic pure-GAL fallback when no NAG/BMA/MAN core exists (e.g., minimal unit-test fixture)
    has_stem = any(rn in (NAG_RESNAMES | BMA_RESNAMES | MAN_RESNAMES) for rn in resname_of.values())
    if not has_stem and gal_chains:
        source = "synthetic_gal_fallback"
        rem = [c for c in gal_chains if c not in ("L", "M", "N")]
        for arm in ("L", "M", "N"):
            if arm in gal_chains:
                gal_arm_chains[arm] = arm
            elif rem:
                gal_arm_chains[arm] = rem.pop(0)

    assigned_gals = {v for v in gal_arm_chains.values() if v is not None}
    stem_chains = sorted(
        cid for cid in sugar_chains if cid not in assigned_gals and cid not in fuc_chains
    )
    core_cf_chains = sorted(
        {c for c in (r1, r2, *fuc_chains, r3) if c is not None and c in sugar_chains}
    )
    return {
        "resolution_source": source,
        "all_glycan_chains": sorted(sugar_chains),
        "fuc_chains": fuc_chains,
        "gal_arm_chains": gal_arm_chains,
        "stem_chains": stem_chains,
        "core_cf_chains": core_cf_chains,
        "glcnac_ijk_chains": {"I": r6, "J": r7, "K": r8},
    }


def build_wave14b_rosetta_hbnet_xml(
    *,
    binder_chains: Sequence[str] = ("B",),
    glycan_chains: Sequence[str] = w14.md.SINGLE_GLYCAN_CHAINS,
    freeze_binder_resids: Sequence[int] = (),
    shell_dist_A: float = 8.0,
) -> str:
    """Build Rosetta 2021.16 `-include_sugars` HBNet + FastDesign XML locking 0 Cys/Pro & fixed CRD core."""
    b_str = ",".join(binder_chains)
    g_str = ",".join(glycan_chains)
    freeze_str = ",".join(f"{int(r)}B" for r in sorted(set(int(x) for x in freeze_binder_resids)))
    freeze_sel = f'    <Index name="freeze_crd_core" resnums="{freeze_str}"/>\n' if freeze_str else ""
    freeze_task = (
        '    <OperateOnResidueSubset name="lock_crd_core" selector="freeze_crd_core">\n'
        '      <PreventRepackingRLT/>\n'
        '    </OperateOnResidueSubset>\n'
        if freeze_str
        else ""
    )
    tasks = "lock_rest,repack_glycans,no_cys_pro" + (",lock_crd_core" if freeze_str else "")
    return f"""<ROSETTASCRIPTS>
  <SCOREFXNS>
    <ScoreFunction name="sf_gly" weights="ref2015">
      <Reweight scoretype="hbond_sc" weight="1.5"/>
      <Reweight scoretype="hbond_bb_sc" weight="1.5"/>
      <Reweight scoretype="fa_elec" weight="1.2"/>
    </ScoreFunction>
  </SCOREFXNS>
  <RESIDUE_SELECTORS>
    <Chain name="binder" chains="{b_str}"/>
    <Chain name="glycans" chains="{g_str}"/>
    <Neighborhood name="gly_shell" selector="glycans" distance="{float(shell_dist_A):.1f}"/>
    <And name="pocket" selectors="binder,gly_shell"/>
{freeze_sel}    <Not name="not_pocket_not_gly">
      <Or selectors="pocket,glycans"/>
    </Not>
  </RESIDUE_SELECTORS>
  <TASKOPERATIONS>
    <OperateOnResidueSubset name="lock_rest" selector="not_pocket_not_gly">
      <PreventRepackingRLT/>
    </OperateOnResidueSubset>
    <OperateOnResidueSubset name="repack_glycans" selector="glycans">
      <RestrictToRepackingRLT/>
    </OperateOnResidueSubset>
{freeze_task}    <RestrictAbsentCanonicalAAS name="no_cys_pro" keep_aas="ADEFGHIKLMNQRSTVWY"/>
  </TASKOPERATIONS>
  <MOVERS>
    <HBNet name="hbnet" scorefxn="sf_gly" start_selector="pocket" hb_threshold="-0.4" min_network_size="3" max_network_size="8" max_unsat_Hpol="1" monte_carlo="true" total_num_mc_runs="400" allow_no_hbnets="true" write_network_pdbs="false" task_operations="{tasks}"/>
    <FastDesign name="fdesign" scorefxn="sf_gly" disable_design="false" task_operations="{tasks}" repeats="1"/>
  </MOVERS>
  <PROTOCOLS>
    <Add mover="hbnet"/>
    <Add mover="fdesign"/>
  </PROTOCOLS>
</ROSETTASCRIPTS>
"""


def build_wave14b_ligandmpnn_cmd(
    *,
    pdb_path: Path,
    out_folder: Path,
    chains_to_design: Sequence[str] = ("B",),
    fixed_residues: Sequence[str] = (),
    seed: int = 20261401,
    n_samples: int = 8,
    batch_size: int = 4,
    temperature: float = 0.18,
    bias_aa: str = "W:2.5,Y:2.0,D:0.6,E:0.6,N:0.6,Q:0.5,S:0.4,T:0.4",
) -> list[str]:
    """Build LigandMPNN command with `W/Y` CH-pi + polar bias and strict `--omit_AA CP`."""
    bs = max(1, min(int(batch_size), int(n_samples)))
    n_batches = max(1, (int(n_samples) + bs - 1) // bs)
    cmd = [
        str(WORK_MPNN_PY),
        str(WORK_MPNN_DIR / "run.py"),
        "--model_type", "ligand_mpnn",
        "--checkpoint_ligand_mpnn", str(WORK_LIG_MPNN_CKPT),
        "--ligand_mpnn_use_atom_context", "1",
        "--ligand_mpnn_use_side_chain_context", "1",
        "--pack_side_chains", "1",
        "--checkpoint_path_sc", str(WORK_SC_MPNN_CKPT),
        "--number_of_packs_per_design", "1",
        "--pack_with_ligand_context", "1",
        "--pdb_path", str(pdb_path),
        "--out_folder", str(out_folder),
        "--chains_to_design", ",".join(chains_to_design),
        "--omit_AA", "CP",
        "--bias_AA", bias_aa,
        "--number_of_batches", str(n_batches),
        "--batch_size", str(bs),
        "--temperature", str(float(temperature)),
        "--seed", str(int(seed)),
    ]
    if fixed_residues:
        cmd.extend(["--fixed_residues", " ".join(fixed_residues)])
    return cmd


def check_covalent_glycan_bonds(
    cx: structure.ComplexCoords,
    *,
    af3_json: Mapping[str, Any] | Path | None = None,
    struct_path: Path | None = None,
    glycosidic_bonds: Sequence[Mapping[str, Any]] | None = None,
    max_bond_A: float = 2.2,
) -> dict[str, Any]:
    """Verify every covalent glycan/N-linkage bond (`bondedAtomPairs` or `glycosidic_bonds`) is `<= max_bond_A`."""
    pairs: list[tuple[tuple[str, int, str], tuple[str, int, str]]] = []
    source = "none"
    if glycosidic_bonds:
        source = "prep_glycosidic_bonds"
        for b in glycosidic_bonds:
            p, c = b.get("parent", {}), b.get("child", {})
            if p and c:
                pairs.append(
                    (
                        (str(p["chain"]), int(p["resid"]), str(p["atom"]).strip().upper()),
                        (str(c["chain"]), int(c["resid"]), str(c["atom"]).strip().upper()),
                    )
                )
    elif af3_json is not None:
        source = "af3_json_bondedAtomPairs"
        payload = (
            json.loads(Path(af3_json).read_text(encoding="utf-8"))
            if isinstance(af3_json, (str, Path))
            else dict(af3_json)
        )
        for pair in payload.get("bondedAtomPairs") or []:
            if len(pair) != 2:
                continue
            p_c, p_r, p_a = str(pair[0][0]), int(pair[0][1]), str(pair[0][2]).strip().upper()
            c_c, c_r, c_a = str(pair[1][0]), int(pair[1][1]), str(pair[1][2]).strip().upper()
            pairs.append(((p_c, p_r, p_a), (c_c, c_r, c_a)))
    elif struct_path is not None and struct_path.exists():
        txt = struct_path.read_text(encoding="utf-8")
        if "_struct_conn." in txt:
            cols: list[str] = []
            lines = txt.splitlines()
            i = 0
            while i < len(lines):
                if lines[i].strip() == "loop_":
                    j = i + 1
                    cur_cols: list[str] = []
                    while j < len(lines) and lines[j].strip().startswith("_"):
                        cur_cols.append(lines[j].strip())
                        j += 1
                    if any(c.startswith("_struct_conn.") for c in cur_cols):
                        cols = cur_cols
                        col_idx = {c: k for k, c in enumerate(cols)}
                        while j < len(lines):
                            s = lines[j].strip()
                            if not s or s.startswith(("#", "loop_", "_")) or s == "data_":
                                break
                            parts = s.split()
                            if len(parts) >= len(cols):
                                ctype = parts[col_idx.get("_struct_conn.conn_type_id", 1)].lower()
                                if ctype == "covale":
                                    c1 = parts[col_idx.get("_struct_conn.ptnr1_label_asym_id", -1)]
                                    r1 = parts[col_idx.get("_struct_conn.ptnr1_label_seq_id", -1)]
                                    a1 = parts[col_idx.get("_struct_conn.ptnr1_label_atom_id", -1)]
                                    c2 = parts[col_idx.get("_struct_conn.ptnr2_label_asym_id", -1)]
                                    r2 = parts[col_idx.get("_struct_conn.ptnr2_label_seq_id", -1)]
                                    a2 = parts[col_idx.get("_struct_conn.ptnr2_label_atom_id", -1)]
                                    if r1.isdigit() and r2.isdigit():
                                        pairs.append(((c1, int(r1), a1.upper()), (c2, int(r2), a2.upper())))
                                        source = "cif_struct_conn"
                            j += 1
                        break
                i += 1

    def _find_xyz(cid: str, rid: int, aname: str) -> np.ndarray | None:
        ch = cx.all_chains.get(cid)
        if ch is None or len(ch.xyz) == 0:
            return None
        for idx, (r_idx, an) in enumerate(zip(ch.atom_res, ch.atom_names)):
            if int(ch.resids[int(r_idx)]) == rid and an.strip().upper() == aname:
                return ch.xyz[idx]
        if ch.n_res == 1:
            for idx, an in enumerate(ch.atom_names):
                if an.strip().upper() == aname:
                    return ch.xyz[idx]
        return None

    checked = 0
    max_len = 0.0
    broken: list[dict[str, Any]] = []
    for (c1, r1, a1), (c2, r2, a2) in pairs:
        p1 = _find_xyz(c1, r1, a1)
        p2 = _find_xyz(c2, r2, a2)
        if p1 is None or p2 is None:
            continue
        checked += 1
        d = float(np.linalg.norm(p1 - p2))
        if d > max_len:
            max_len = d
        if d > float(max_bond_A):
            broken.append(
                {
                    "parent": f"{c1}:{r1}.{a1}",
                    "child": f"{c2}:{r2}.{a2}",
                    "dist_A": round(d, 2),
                }
            )
    return {
        "source": source,
        "n_bonds_checked": checked,
        "n_broken_glycan_bonds": len(broken),
        "max_bond_len_A": round(max_len, 2),
        "covalent_ok": len(broken) == 0,
        "broken_bonds": broken,
    }


def score_wave14b_complex_structure(
    struct_path: Path,
    *,
    binder_chains: Sequence[str] = ("B",),
    target_chain: str = "A",
    af3_json: Mapping[str, Any] | Path | None = None,
    full_bare_map: structure.FullBareStericMap | None = None,
) -> dict[str, Any]:
    """Score 3D Wave 14B/14C complex with dynamic glycan-chain resolution (`FUC`, `Gal-L`, `Gal-M`, `Gal-N`)."""
    cx = structure.load_structure(
        struct_path, target_chain=target_chain, binder_chain=binder_chains[0], glycan_chain_ids=None
    )
    cov_check = check_covalent_glycan_bonds(cx, af3_json=af3_json, struct_path=struct_path)
    role_info = resolve_glycan_role_chains(
        struct_path, cx, af3_json=af3_json, target_chain=target_chain
    )
    gal_arm_chains: dict[str, str | None] = role_info["gal_arm_chains"]
    fuc_chains: list[str] = role_info["fuc_chains"]

    b_xyz_parts: list[np.ndarray] = []
    b_polar_parts: list[np.ndarray] = []
    b_res_info: list[tuple[str, int, str, np.ndarray, np.ndarray]] = []
    for bcid in binder_chains:
        bch = cx.all_chains.get(bcid)
        if bch is None or len(bch.xyz) == 0:
            continue
        b_xyz_parts.append(bch.xyz)
        pol_mask = np.asarray([e.strip().upper() in ("N", "O") for e in bch.elements], dtype=bool)
        if np.any(pol_mask):
            b_polar_parts.append(bch.xyz[pol_mask])
        for r_idx, (rid, rn) in enumerate(zip(bch.resids, bch.resnames)):
            r_u = rn.strip().upper()
            a_idx = bch._res_atom_indices[r_idx]
            rxyz = bch.xyz[a_idx]
            ring_names = structure.AROMATIC_RING_ATOMS.get(r_u)
            if ring_names:
                ring_idx = [int(i) for i in a_idx if bch.atom_names[i].strip().upper() in ring_names]
                ring_xyz = bch.xyz[ring_idx] if ring_idx else rxyz
            else:
                ring_xyz = rxyz
            b_res_info.append((bcid, int(rid), r_u, rxyz, ring_xyz))
    b_xyz = np.vstack(b_xyz_parts) if b_xyz_parts else np.zeros((0, 3), dtype=np.float64)
    if len(b_xyz) == 0:
        raise ValueError(f"No binder atoms found for chains {binder_chains} in {struct_path}")
    b_polar_xyz = np.vstack(b_polar_parts) if b_polar_parts else np.zeros((0, 3), dtype=np.float64)
    b_polar_tree = cKDTree(b_polar_xyz) if len(b_polar_xyz) > 0 else None

    b_tree = cKDTree(b_xyz)
    gal_c45: dict[str, int] = {}
    gal_o34_min_dist: dict[str, float] = {}
    gal_o34_contacts_33: dict[str, int] = {}
    gal_xyz_parts: list[np.ndarray] = []
    gal_ring_by_arm: dict[str, np.ndarray] = {}
    for arm in w14.TERMINAL_GAL_ARMS:
        g_cid = gal_arm_chains.get(arm)
        gch = cx.all_chains.get(g_cid) if g_cid is not None else None
        if gch is not None and len(gch.xyz) > 0:
            d, _ = b_tree.query(gch.xyz, distance_upper_bound=4.5)
            gal_c45[arm] = int(np.sum(d <= 4.5))
            gal_xyz_parts.append(gch.xyz)
            ring_idx = [i for i, an in enumerate(gch.atom_names) if an.strip().upper() in structure.PYRANOSE_RING_ATOMS]
            gal_ring_by_arm[arm] = gch.xyz[ring_idx] if ring_idx else gch.xyz
            o34_idx = [i for i, an in enumerate(gch.atom_names) if an.strip().upper() in ("O3", "O4")]
            if b_polar_tree is not None and o34_idx:
                do, _ = b_polar_tree.query(gch.xyz[o34_idx])
                gal_o34_min_dist[arm] = round(float(np.min(do)), 3)
                gal_o34_contacts_33[arm] = int(np.sum(do <= 3.3))
            else:
                gal_o34_min_dist[arm] = 99.9
                gal_o34_contacts_33[arm] = 0
        else:
            gal_c45[arm] = 0
            gal_o34_min_dist[arm] = 99.9
            gal_o34_contacts_33[arm] = 0
    n_gals_engaged = sum(1 for v in gal_c45.values() if v >= 2)
    n_gals_o34_33 = sum(1 for v in gal_o34_contacts_33.values() if v >= 1)

    core_fuc_c45 = 0
    for f_cid in fuc_chains:
        fch = cx.all_chains.get(f_cid)
        if fch is not None and len(fch.xyz) > 0:
            df, _ = b_tree.query(fch.xyz, distance_upper_bound=4.5)
            core_fuc_c45 += int(np.sum(df <= 4.5))

    # Trp/Tyr CH-pi checks against resolved L/M/N Gal pyranose rings (<=4.8 A broad & <=4.3 A strict)
    gal_ring_xyz = np.vstack(gal_xyz_parts) if gal_xyz_parts else np.zeros((0, 3), dtype=np.float64)
    ch_pi_trp_tyr = 0
    ch_pi_trp_tyr_43 = 0
    arms_chpi_43: set[str] = set()
    if len(gal_ring_xyz) > 0:
        gal_ring_tree = cKDTree(gal_ring_xyz)
        arm_trees = {arm: cKDTree(pts) for arm, pts in gal_ring_by_arm.items() if len(pts) > 0}
        for _, _, rn, rxyz, ring_xyz in b_res_info:
            if rn not in ("TRP", "TYR"):
                continue
            d_min = float(gal_ring_tree.query(rxyz)[0].min())
            if 3.0 <= d_min <= 4.8:
                ch_pi_trp_tyr += 1
            d_ring_min = float(
                min((float(t.query(ring_xyz)[0].min()) for t in arm_trees.values()), default=99.9)
            )
            if 3.0 <= d_ring_min <= 4.3:
                ch_pi_trp_tyr_43 += 1
                for arm, t_arm in arm_trees.items():
                    if 3.0 <= float(t_arm.query(ring_xyz)[0].min()) <= 4.3:
                        arms_chpi_43.add(arm)

    # Sushi 4 [549..620] BSA split into polar vs hydrophobic, plus full target_chain polar/hyd BSA
    t_ch = cx.all_chains.get(target_chain, cx.target)
    seq_a = "".join(
        AA3_TO_1.get("ASN" if rn.upper() == "NLN" else rn.upper(), "X")
        for rn in t_ch.resnames
    )
    is_ctld_n523 = (130 <= t_ch.n_res <= 145) and ("NLT" in seq_a[80:98])
    offset = w14._mature_range_to_target_offset(t_ch) if t_ch.n_res > 0 else 0
    s4_polar_idx: list[int] = []
    s4_hyd_idx: list[int] = []
    t_polar_idx: list[int] = []
    t_hyd_idx: list[int] = []
    for r_idx, (rid, rn) in enumerate(zip(t_ch.resids, t_ch.resnames)):
        rn_u = "ASN" if rn.upper() == "NLN" else rn.upper()
        aa1 = AA3_TO_1.get(rn_u, "X")
        a_idx = [int(x) for x in t_ch._res_atom_indices[r_idx]]
        if aa1 in solubility.HYDROPHOBIC:
            t_hyd_idx.extend(a_idx)
        else:
            t_polar_idx.extend(a_idx)
        m_rid = int(rid) + offset
        if (not is_ctld_n523) and (549 <= m_rid <= 620):
            if aa1 in solubility.HYDROPHOBIC:
                s4_hyd_idx.extend(a_idx)
            else:
                s4_polar_idx.extend(a_idx)

    t_rad = np.asarray([solubility.VDW.get(e.upper(), 1.70) for e in t_ch.elements], dtype=np.float64)
    b_rad = np.asarray(
        [
            solubility.VDW.get(e.upper(), 1.70)
            for bcid in binder_chains
            if bcid in cx.all_chains
            for e in cx.all_chains[bcid].elements
        ],
        dtype=np.float64,
    )
    q_s4 = s4_polar_idx + s4_hyd_idx
    s4_polar_bsa = 0.0
    s4_hyd_bsa = 0.0
    if q_s4:
        sasa_apo = structure._subset_atom_sasa_exact(t_ch.xyz, t_rad, q_s4)
        sasa_holo = structure._subset_atom_sasa_exact(
            np.vstack([t_ch.xyz, b_xyz]), np.concatenate([t_rad, b_rad]), q_s4
        )
        n_pol = len(s4_polar_idx)
        s4_polar_bsa = max(0.0, float(np.sum(sasa_apo[:n_pol] - sasa_holo[:n_pol])))
        s4_hyd_bsa = max(0.0, float(np.sum(sasa_apo[n_pol:] - sasa_holo[n_pol:])))

    q_t = t_polar_idx + t_hyd_idx
    target_polar_bsa = s4_polar_bsa
    target_hyd_bsa = s4_hyd_bsa
    if q_t and (len(q_t) != len(q_s4) or q_t != q_s4):
        sasa_t_apo = structure._subset_atom_sasa_exact(t_ch.xyz, t_rad, q_t)
        sasa_t_holo = structure._subset_atom_sasa_exact(
            np.vstack([t_ch.xyz, b_xyz]), np.concatenate([t_rad, b_rad]), q_t
        )
        n_tpol = len(t_polar_idx)
        target_polar_bsa = max(0.0, float(np.sum(sasa_t_apo[:n_tpol] - sasa_t_holo[:n_tpol])))
        target_hyd_bsa = max(0.0, float(np.sum(sasa_t_apo[n_tpol:] - sasa_t_holo[n_tpol:])))

    # Core-Fuc / stem (C..F) vs total glycan BSA induced by binder
    all_gly_cids = list(role_info["all_glycan_chains"])
    core_cf_set = set(role_info.get("core_cf_chains") or ())
    stem_all_set = set(fuc_chains) | set(role_info.get("stem_chains") or ())
    total_gly_bsa = 0.0
    core_cf_bsa = 0.0
    stem_all_bsa = 0.0
    if all_gly_cids:
        g_xyz_parts: list[np.ndarray] = []
        g_rad_parts: list[np.ndarray] = []
        g_chain_slices: list[tuple[str, int, int]] = []
        cur_off = 0
        for gcid in all_gly_cids:
            gch = cx.all_chains.get(gcid)
            if gch is None or len(gch.xyz) == 0:
                continue
            n_at = len(gch.xyz)
            g_xyz_parts.append(gch.xyz)
            g_rad_parts.append(np.asarray([solubility.VDW.get(e.upper(), 1.70) for e in gch.elements], dtype=np.float64))
            g_chain_slices.append((gcid, cur_off, cur_off + n_at))
            cur_off += n_at
        if g_xyz_parts:
            g_all_xyz = np.vstack(g_xyz_parts)
            g_all_rad = np.concatenate(g_rad_parts)
            t_offset = len(t_ch.xyz)
            base_xyz = np.vstack([t_ch.xyz, g_all_xyz]) if t_offset > 0 else g_all_xyz
            base_rad = np.concatenate([t_rad, g_all_rad]) if t_offset > 0 else g_all_rad
            holo_xyz = np.vstack([base_xyz, b_xyz])
            holo_rad = np.concatenate([base_rad, b_rad])
            q_gly = list(range(t_offset, len(base_xyz)))
            sasa_no_b = structure._subset_atom_sasa_exact(base_xyz, base_rad, q_gly)
            sasa_with_b = structure._subset_atom_sasa_exact(holo_xyz, holo_rad, q_gly)
            atom_bsa = np.maximum(0.0, sasa_no_b - sasa_with_b)
            total_gly_bsa = float(np.sum(atom_bsa))
            for gcid, s0, s1 in g_chain_slices:
                c_bsa = float(np.sum(atom_bsa[s0:s1]))
                if gcid in core_cf_set:
                    core_cf_bsa += c_bsa
                if gcid in stem_all_set:
                    stem_all_bsa += c_bsa
    core_cf_bsa_pct = (100.0 * core_cf_bsa / total_gly_bsa) if total_gly_bsa > 1e-6 else 0.0
    stem_all_bsa_pct = (100.0 * stem_all_bsa / total_gly_bsa) if total_gly_bsa > 1e-6 else 0.0

    # Cross-sectional diameter (thickness) of binder atoms within 12 A of the resolved
    # terminal-Gal arm "N" centroid.
    #
    # NOTE (W11-63, 2026-11-30): this is anchored to Gal ARM "N", NOT to the glycosylation-site
    # Asn. Glycoforms that do not present arm "N" (`gal_arm_chains["N"] is None`, e.g. `A3G0F`,
    # `A3G1F` and `A4G2F-Iso1`, whose arms remap to {"L":"M","M":"N","N":None}) have NO anchor and
    # therefore NO measurement. Such states must report `None`, never `0.0`: a 0.0 sentinel is
    # indistinguishable from a genuinely flat binder and previously produced a spurious
    # "target 25.6 A vs decoy 0.0 A, p=2.5e-7" separation that was pure missing-arm artefact.
    # See docs/WAVE15_ASSAY_VALIDITY_AUDIT_2026-11-30.md section 4.
    thickness_near_n: float | None = None
    n_cid = gal_arm_chains.get("N")
    if n_cid is not None and n_cid in cx.all_chains and len(cx.all_chains[n_cid].xyz) > 0:
        # Anchor exists -> the quantity IS measurable. If no binder atoms are near the arm, the
        # measured cross-section is a genuine 0.0 (binder absent from that arm), which is a
        # different statement from the `None` above (no arm to measure against at all).
        thickness_near_n = 0.0
        n_cen = cx.all_chains[n_cid].xyz.mean(axis=0)
        near_mask = np.linalg.norm(b_xyz - n_cen[None, :], axis=1) <= 12.0
        pts_n = b_xyz[near_mask]
        if len(pts_n) >= 3:
            centered = pts_n - pts_n.mean(axis=0)
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            proj = centered @ vt[1:].T
            thickness_near_n = float(2.0 * np.max(np.linalg.norm(proj, axis=1)))

    fb_clashes = 0
    if full_bare_map is not None and t_ch.n_res > 0:
        rmin = min(int(r) for r in t_ch.resids)
        expected_ca = len(full_bare_map.s4_ca)
        pred_s4 = (rmin, rmin + expected_ca - 1) if rmin < 100 else full_bare_map.s4_range
        for bcid in binder_chains:
            bch = cx.all_chains.get(bcid)
            if bch is None or len(bch.xyz) == 0:
                continue
            cx_sub = structure.ComplexCoords(
                target=t_ch, binder=bch, all_chains={"A": t_ch, "B": bch}, glycan_chains={}
            )
            fb_clashes += int(
                structure.compute_full_bare_steric_clashes(
                    cx_sub,
                    full_bare_map,
                    pred_s4_range=pred_s4,
                    cutoff=3.0,
                    target_chain="A",
                    binder_chain="B",
                )["full_bare_clash_atoms"]
            )

    return {
        "glycan_role_resolution": role_info,
        "gal_c45": gal_c45,
        "n_gals_engaged_c45": n_gals_engaged,
        "gal_o34_min_dist_A": gal_o34_min_dist,
        "gal_o34_polar_contacts_33A": gal_o34_contacts_33,
        "n_gals_o34_33A": n_gals_o34_33,
        "core_fuc_c45": core_fuc_c45,
        "ch_pi_trp_tyr_gal": ch_pi_trp_tyr,
        "ch_pi_trp_tyr_43A": ch_pi_trp_tyr_43,
        "n_gals_chpi_43A": len(arms_chpi_43),
        "total_glycan_bsa_A2": round(total_gly_bsa, 2),
        "core_fuc_stem_bsa_A2": round(core_cf_bsa, 2),
        "core_fuc_stem_bsa_pct": round(core_cf_bsa_pct, 2),
        "stem_all_bsa_A2": round(stem_all_bsa, 2),
        "stem_all_bsa_pct": round(stem_all_bsa_pct, 2),
        "sushi4_polar_bsa_A2": round(s4_polar_bsa, 2),
        "sushi4_hyd_bsa_A2": round(s4_hyd_bsa, 2),
        "target_polar_bsa_A2": round(target_polar_bsa, 2),
        "target_hyd_bsa_A2": round(target_hyd_bsa, 2),
        "thickness_near_N_A": (round(thickness_near_n, 2) if thickness_near_n is not None else None),
        "thickness_anchor_arm": ("N" if n_cid is not None else None),
        "full_bare_clash_3A": fb_clashes,
        "n_broken_glycan_bonds": int(cov_check["n_broken_glycan_bonds"]),
        "max_glycan_bond_len_A": float(cov_check["max_bond_len_A"]),
        "glycan_covalent_ok": bool(cov_check["covalent_ok"]),
        "broken_glycan_bonds": list(cov_check["broken_bonds"]),
    }


# ---------------------------------------------------------------------------
# Track B Prep Bundle (12 Hinged C3 Trimers)
# ---------------------------------------------------------------------------
def build_wave14b_prep_bundle(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    seed: int = 101,
    full_bare_cif: Path | None = None,
    gal3_msa_json: Path = DEFAULT_GAL3C_MSA_JSON,
    asgpr_msa_json: Path = DEFAULT_ASGPR_MSA_JSON,
) -> dict[str, Any]:
    """Generate verified Track B (12 hinged C3 trimer) manifest & AF3 stage-1 JSONs."""
    random.seed(int(seed))
    np.random.seed(int(seed))

    target_info = load_verified_s4s5_8ser_target(full_bare_cif=full_bare_cif)
    all_cands = build_track_b_candidates(
        gal3_msa_json=gal3_msa_json, asgpr_msa_json=asgpr_msa_json
    )

    af3_dir = out_dir / "af3_stage1_inputs"
    af3_dir.mkdir(parents=True, exist_ok=True)
    rosetta_dir = out_dir / "rosetta_xmls"
    rosetta_dir.mkdir(parents=True, exist_ok=True)
    (rosetta_dir / "wave14c_hbnet_fastdesign.xml").write_text(
        build_wave14b_rosetta_hbnet_xml(), encoding="utf-8"
    )

    emitted_jobs: list[dict[str, Any]] = []
    for cand in all_cands:
        cid = cand["cand_id"]
        b_chains = cand["binder_chains"]
        n_ca = int(cand.get("n_ca2_ions", 0))
        track = cand["track"]

        apo_payload = build_wave14b_af3_json(
            name=f"{cid}_apo", target_info=None, binder_chains=b_chains, glycoform=None, n_ca2_ions=n_ca, seed=seed
        )
        apo_p = af3_dir / track / f"{cid}_apo.json"
        apo_p.parent.mkdir(parents=True, exist_ok=True)
        apo_p.write_text(json.dumps(apo_payload, indent=2) + "\n", encoding="utf-8")

        holo_payload = build_wave14b_af3_json(
            name=f"{cid}_pos_n624_a3g3f",
            target_info=target_info,
            binder_chains=b_chains,
            glycoform="A3G3F",
            n_ca2_ions=n_ca,
            seed=seed,
        )
        holo_p = af3_dir / track / f"{cid}_pos_n624_a3g3f.json"
        holo_p.write_text(json.dumps(holo_payload, indent=2) + "\n", encoding="utf-8")

        bare_payload = build_wave14b_af3_json(
            name=f"{cid}_bare_s4s5",
            target_info=target_info,
            binder_chains=b_chains,
            glycoform=None,
            n_ca2_ions=n_ca,
            seed=seed,
        )
        bare_p = af3_dir / track / f"{cid}_bare_s4s5.json"
        bare_p.write_text(json.dumps(bare_payload, indent=2) + "\n", encoding="utf-8")

        emitted_jobs.append(
            {
                "cand_id": cid,
                "track": track,
                "apo_json": str(apo_p),
                "holo_json": str(holo_p),
                "bare_json": str(bare_p),
            }
        )

    manifest = {
        "generated_utc": _utc_now(),
        "seed": int(seed),
        "target_cut_scar_audit": target_info["cut_scar_audit"],
        "target_msa_homolog_rows": target_info["n_homolog_rows"],
        "counts_by_track": {"track_b": len(all_cands)},
        "total_candidates": len(all_cands),
        "candidates": all_cands,
        "af3_jobs": emitted_jobs,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = out_dir / "wave14b_design_manifest.json"
    manifest_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def find_af3_sample_files(sample_dir: Path) -> dict[str, Path] | None:
    """Resolve AF3 model CIF, *_summary_confidences.json, and *_confidences.json.

    Strictly excludes `*_summary_confidences.json` when globbing `*_confidences.json` so
    `atom_plddts` / `binder_plddt` never silently collapse to `0.0`.
    """
    if not sample_dir.is_dir():
        return None
    dname = sample_dir.name
    cif_p = sample_dir / f"{dname}_model.cif"
    if not cif_p.exists():
        cifs = sorted(sample_dir.glob("*_model.cif"))
        if not cifs:
            return None
        cif_p = cifs[0]
    sum_p = sample_dir / f"{dname}_summary_confidences.json"
    if not sum_p.exists():
        sums = sorted(sample_dir.glob("*_summary_confidences.json"))
        if not sums:
            return None
        sum_p = sums[0]
    if not cif_p.exists() or not sum_p.exists():
        return None

    exact_conf = sample_dir / f"{dname}_confidences.json"
    if exact_conf.exists() and not exact_conf.name.endswith("_summary_confidences.json"):
        conf_p: Path | None = exact_conf
    else:
        confs = [
            p
            for p in sorted(sample_dir.glob("*_confidences.json"))
            if not p.name.endswith("_summary_confidences.json")
        ]
        conf_p = confs[0] if confs else None

    out: dict[str, Path] = {"cif": cif_p, "summary": sum_p}
    if conf_p is not None and conf_p.exists():
        out["confidences"] = conf_p
    return out


def evaluate_stage1_pass_flags(sc: Mapping[str, Any]) -> dict[str, bool]:
    """Evaluate Stage 1 pass flags: strict `pass_3` requires `o34 == 3` AND `chpi43 == 3` AND `0` broken glycan bonds."""
    n_gal = int(sc.get("n_gals_engaged_c45", 0))
    o34 = int(sc.get("n_gals_o34_33A", 0))
    chpi43 = int(sc.get("n_gals_chpi_43A", 0))
    fb_clash = int(sc.get("full_bare_clash_3A", 999))
    fuc_c45 = int(sc.get("core_fuc_c45", 999))
    fuc_stem_pct = float(sc.get("core_fuc_stem_bsa_pct", 100.0))
    n_broken = int(sc.get("n_broken_glycan_bonds", 0))
    clean_base = (n_broken == 0) and (fb_clash == 0) and (fuc_c45 == 0) and (fuc_stem_pct < 20.0)
    pass_ge2 = bool(clean_base and n_gal >= 2)
    pass_3 = bool(clean_base and n_gal == 3 and o34 == 3 and chpi43 == 3)
    return {"pass_ge2": pass_ge2, "pass_3": pass_3}


def _infer_chain_order_for_summary(
    summary: Mapping[str, Any],
    conf: Mapping[str, Any],
    *,
    binder_chains: Sequence[str],
    target_chain: str,
) -> list[str]:
    t_cids = conf.get("token_chain_ids")
    if isinstance(t_cids, list) and t_cids:
        seen: list[str] = []
        seen_set: set[str] = set()
        for c in t_cids:
            cs = str(c)
            if cs not in seen_set:
                seen.append(cs)
                seen_set.add(cs)
        return seen
    atom_cids = conf.get("atom_chain_ids")
    if isinstance(atom_cids, list) and atom_cids:
        seen = []
        seen_set = set()
        for c in atom_cids:
            cs = str(c)
            if cs not in seen_set:
                seen.append(cs)
                seen_set.add(cs)
        return seen
    mat = summary.get("chain_pair_iptm")
    if isinstance(mat, list) and mat:
        n_mat = len(mat)
        if n_mat == len(binder_chains):
            return list(binder_chains)
        if n_mat >= 1 + len(binder_chains):
            order = [target_chain, *binder_chains]
            while len(order) < n_mat:
                order.append(f"_G{len(order)}")
            return order
    return []


def extract_af3_confidence_metrics(
    summary_json: Path | Mapping[str, Any],
    confidences_json: Path | Mapping[str, Any] | None = None,
    *,
    binder_chains: Sequence[str] = ("B",),
    target_chain: str = "A",
) -> dict[str, Any]:
    """Extract AF3 pTM, global/inter-trimer ipTM, `target_chain_pair_iptm_max`, `complex_plddt`, and `binder_plddt`."""
    summary = (
        json.loads(Path(summary_json).read_text(encoding="utf-8"))
        if isinstance(summary_json, (str, Path))
        else dict(summary_json)
    )
    if isinstance(confidences_json, (str, Path)):
        cp = Path(confidences_json)
        if cp.name.endswith("_summary_confidences.json"):
            raise ValueError(
                f"Refusing summary_confidences file as confidences_json (causes b_plddt=0.0 bug): {cp}"
            )
        conf = json.loads(cp.read_text(encoding="utf-8"))
    elif confidences_json is not None:
        conf = dict(confidences_json)
    else:
        conf = {}

    atom_plddts = conf.get("atom_plddts") or []
    atom_cids = conf.get("atom_chain_ids") or []
    b_set = {str(c) for c in binder_chains}
    complex_plddt = float(np.mean(atom_plddts)) if atom_plddts else 0.0
    if atom_plddts and len(atom_cids) == len(atom_plddts):
        b_vals = [float(p) for p, c in zip(atom_plddts, atom_cids) if str(c) in b_set]
        binder_plddt = float(np.mean(b_vals)) if b_vals else complex_plddt
    else:
        binder_plddt = complex_plddt

    mat = summary.get("chain_pair_iptm")
    target_pair_max = 0.0
    inter_trimer_max = 0.0
    if isinstance(mat, list) and mat:
        order = _infer_chain_order_for_summary(
            summary, conf, binder_chains=binder_chains, target_chain=target_chain
        )
        idx_map = {c: i for i, c in enumerate(order)}
        b_indices = [idx_map[c] for c in binder_chains if c in idx_map]
        t_idx = idx_map.get(target_chain)
        if t_idx is not None and t_idx < len(mat):
            t_vals: list[float] = []
            for bi in b_indices:
                if bi < len(mat[t_idx]) and mat[t_idx][bi] is not None:
                    t_vals.append(float(mat[t_idx][bi]))
                if bi < len(mat) and t_idx < len(mat[bi]) and mat[bi][t_idx] is not None:
                    t_vals.append(float(mat[bi][t_idx]))
            target_pair_max = max(t_vals) if t_vals else 0.0
        if len(b_indices) >= 2:
            bb_vals = [
                float(mat[bi][bj])
                for bi in b_indices
                for bj in b_indices
                if bi != bj and bi < len(mat) and bj < len(mat[bi]) and mat[bi][bj] is not None
            ]
            inter_trimer_max = max(bb_vals) if bb_vals else 0.0

    return {
        "ptm": round(float(summary.get("ptm", 0.0)), 4),
        "iptm": round(float(summary.get("iptm", 0.0)), 4),
        "target_chain_pair_iptm_max": round(float(target_pair_max), 4),
        "inter_trimer_iptm_max": round(float(inter_trimer_max), 4),
        "ranking_score": round(float(summary.get("ranking_score", 0.0)), 4),
        "has_clash": float(summary.get("has_clash", 0.0)),
        "complex_plddt": round(complex_plddt, 2),
        "binder_plddt": round(binder_plddt, 2),
    }


def score_af3_seed_samples(
    job_out_dir: Path,
    *,
    af3_json: Path | Mapping[str, Any] | None = None,
    binder_chains: Sequence[str] = ("B", "C", "D"),
    target_chain: str = "A",
    full_bare_map: structure.FullBareStericMap | None = None,
) -> dict[str, Any]:
    """Score all `seed-*_sample-*` subdirectories (or top-level output) with fixed confidences globbing & strict `pass_3`."""
    import run_wave14b_5state_counterscreen as cs5

    sample_dirs = sorted(
        d for d in job_out_dir.iterdir()
        if d.is_dir() and d.name.startswith("seed-")
    ) if job_out_dir.exists() else []
    if not sample_dirs and job_out_dir.exists():
        sample_dirs = [job_out_dir]

    rows: list[dict[str, Any]] = []
    for sdir in sample_dirs:
        files = find_af3_sample_files(sdir)
        if files is None:
            continue
        conf_p = files.get("confidences")
        sc = cs5.score_5state_af3_result(
            files["cif"],
            files["summary"],
            confidences_json=conf_p,
            af3_json=af3_json,
            binder_chains=binder_chains,
            target_chain=target_chain,
            full_bare_map=full_bare_map,
        )
        af3_conf = extract_af3_confidence_metrics(
            files["summary"], conf_p, binder_chains=binder_chains, target_chain=target_chain
        )
        flags = evaluate_stage1_pass_flags(sc)
        rows.append(
            {
                "seed_sample": sdir.name if sdir != job_out_dir else "top_ranked",
                "model_cif": str(files["cif"]),
                "pass_ge2": flags["pass_ge2"],
                "pass_3": flags["pass_3"],
                "n_gal": int(sc["n_gals_engaged_c45"]),
                "gal_c45": sc["gal_c45"],
                "per_gal_iptm": sc["per_gal_iptm"],
                "gal_iptm_mean": sc["gal_iptm_mean"],
                "o34": int(sc["n_gals_o34_33A"]),
                "chpi43": int(sc["n_gals_chpi_43A"]),
                "fuc_c45": int(sc["core_fuc_c45"]),
                "core_fuc_stem_bsa_pct": float(sc["core_fuc_stem_bsa_pct"]),
                "stem_all_bsa_pct": float(sc["stem_all_bsa_pct"]),
                "s4_pol_bsa": float(sc["sushi4_polar_bsa_A2"]),
                "target_pol_bsa": float(sc["target_polar_bsa_A2"]),
                "fb_clash": int(sc["full_bare_clash_3A"]),
                "n_broken_glycan_bonds": int(sc.get("n_broken_glycan_bonds", 0)),
                "max_glycan_bond_len_A": float(sc.get("max_glycan_bond_len_A", 0.0)),
                "broken_glycan_bonds": list(sc.get("broken_glycan_bonds", ())),
                "b_plddt": float(af3_conf["binder_plddt"]),
                "ptm": float(af3_conf["ptm"]),
                "iptm": float(af3_conf["iptm"]),
                "target_chain_pair_iptm_max": float(af3_conf["target_chain_pair_iptm_max"]),
                "inter_trimer_iptm_max": float(af3_conf["inter_trimer_iptm_max"]),
            }
        )
    return {
        "n_samples": len(rows),
        "n_pass_ge2gal": sum(1 for r in rows if r["pass_ge2"]),
        "n_pass_3gal": sum(1 for r in rows if r["pass_3"]),
        "samples": rows,
    }


def score_track_b_stage1_dir(
    *,
    prep_dir: Path,
    af3_out_dir: Path,
    out_json: Path,
    full_bare_cif: Path | None = None,
) -> dict[str, Any]:
    """Score all 12 Track B Stage 1 `pos_n624_a3g3f` AF3 outputs (`>= 2/3` Gal, `0` clash, `core_fuc_c45 == 0`, strict `pass_3` requires `o34==3 & chpi43==3`)."""
    import run_wave14b_5state_counterscreen as cs5  # lazy import avoids circular dependency

    manifest_p = prep_dir / "wave14b_design_manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    fb_cif = w14.resolve_full_bare_cif(full_bare_cif)
    fb_map = structure.load_full_bare_steric_map(fb_cif, exclude_ranges=((549, 726),))

    cand_meta = {str(c["cand_id"]): c for c in manifest.get("candidates", [])}
    rows: list[dict[str, Any]] = []
    for job in manifest.get("af3_jobs", []):
        cid = str(job["cand_id"])
        meta = cand_meta.get(cid, {})
        b_chains = tuple(str(b["chain_id"]) for b in (meta.get("binder_chains") or [{"chain_id": "B"}, {"chain_id": "C"}, {"chain_id": "D"}]))
        pos_json_p = Path(job["holo_json"])
        job_dir_name = f"{cid}_pos_n624_a3g3f".lower()
        cand_out = af3_out_dir / job_dir_name
        files = find_af3_sample_files(cand_out)
        if files is None:
            rows.append(
                {
                    "cand_id": cid,
                    "architecture": meta.get("architecture"),
                    "gal3_mutant": meta.get("gal3_mutant"),
                    "hinge_len": meta.get("hinge_len"),
                    "stalk": meta.get("stalk"),
                    "status": "missing_af3_output",
                    "stage1_triage_pass": False,
                }
            )
            continue

        cif_p = files["cif"]
        sum_p = files["summary"]
        conf_p = files.get("confidences")
        sc = cs5.score_5state_af3_result(
            cif_p,
            sum_p,
            confidences_json=conf_p,
            af3_json=pos_json_p if pos_json_p.exists() else None,
            binder_chains=b_chains,
            full_bare_map=fb_map,
        )
        af3_conf = extract_af3_confidence_metrics(
            sum_p, conf_p, binder_chains=b_chains
        )
        flags = evaluate_stage1_pass_flags(sc)
        triage_pass = flags["pass_ge2"]
        target_3gal_pass = flags["pass_3"]
        rows.append(
            {
                "cand_id": cid,
                "architecture": meta.get("architecture"),
                "gal3_mutant": meta.get("gal3_mutant"),
                "hinge_len": meta.get("hinge_len"),
                "stalk": meta.get("stalk"),
                "model_cif": str(cif_p),
                **af3_conf,
                **sc,
                "stage1_triage_pass_ge2gal": triage_pass,
                "stage1_target_3gal_pass": target_3gal_pass,
                "status": "PASS_3GAL" if target_3gal_pass else ("PASS_2GAL_FALLBACK" if triage_pass else "FAIL"),
            }
        )

    rows.sort(
        key=lambda r: (
            -int(bool(r.get("stage1_triage_pass_ge2gal"))),
            -int(r.get("n_gals_engaged_c45", 0)),
            -float(r.get("gal_iptm_mean", 0.0)),
            int(r.get("full_bare_clash_3A", 999)),
        )
    )
    winners = [r["cand_id"] for r in rows if r.get("stage1_triage_pass_ge2gal")]
    out_payload = {
        "scored_utc": _utc_now(),
        "prep_dir": str(prep_dir),
        "af3_out_dir": str(af3_out_dir),
        "n_candidates": len(rows),
        "n_pass_ge2gal": len(winners),
        "n_pass_3gal": sum(1 for r in rows if r.get("stage1_target_3gal_pass")),
        "winner_ids": winners,
        "results": rows,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    return out_payload


def _run_af3_dir(
    *,
    input_dir: Path,
    output_dir: Path,
    log_path: Path,
    gpu_lock_path: Path = Path("<DATA_ROOT>/tmp/wave12_gpu.lock"),
    num_recycles: int = 5,
    num_diffusion_samples: int = 2,
    num_seeds: int | None = None,
    buckets: str = "768,1024,1280",
) -> float:
    """Execute AF3 batch with `/opt/soft/anaconda3/envs/af3/bin` PATH, `TZ=UTC`, and `wave12_gpu.lock`."""
    af3_py = Path("/opt/soft/anaconda3/envs/af3/bin/python")
    af3_dir = Path("/opt/soft/alphafold3")
    cmd = [
        str(af3_py),
        str(af3_dir / "run_alphafold.py"),
        f"--input_dir={input_dir}",
        f"--output_dir={output_dir}",
        f"--model_dir={af3_dir / 'models'}",
        f"--db_dir={af3_dir / 'public_databases'}",
        "--jax_compilation_cache_dir=<DATA_ROOT>/tmp/jax_cache_af3",
        f"--buckets={buckets}",
        "--run_data_pipeline=false",
        "--resolve_msa_overlaps=false",
        "--force_output_dir=true",
        f"--num_recycles={int(num_recycles)}",
        f"--num_diffusion_samples={int(num_diffusion_samples)}",
    ]
    if num_seeds is not None:
        cmd.append(f"--num_seeds={int(num_seeds)}")
    env = dict(os.environ)
    env["TZ"] = "UTC"
    env["PATH"] = f"{af3_py.parent}:{env.get('PATH', '')}"
    env["XLA_FLAGS"] = "--xla_gpu_enable_triton_gemm=false"
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env["TMPDIR"] = "<DATA_ROOT>/tmp"
    output_dir.mkdir(parents=True, exist_ok=True)
    gpu_lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_mode = fcntl.LOCK_SH if os.environ.get("ALLOW_COEXIST_MD") == "1" else fcntl.LOCK_EX
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with gpu_lock_path.open("a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), lock_mode | fcntl.LOCK_NB)
        try:
            t0 = time.time()
            with log_path.open("w", encoding="utf-8") as log_f:
                proc = subprocess.run(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, check=False)
            if proc.returncode != 0:
                tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
                raise RuntimeError(f"AF3 batch failed (rc={proc.returncode}):\n{tail}")
            return time.time() - t0
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def run_track_b_stage1_af3(
    *,
    prep_dir: Path,
    work_dir: Path,
    out_json: Path,
    full_bare_cif: Path | None = None,
    gpu_lock_path: Path = Path("<DATA_ROOT>/tmp/wave12_gpu.lock"),
    num_recycles: int = 5,
    num_diffusion_samples: int = 2,
    force: bool = False,
) -> dict[str, Any]:
    """Run AF3 Stage 1 triage (`pos_n624_a3g3f`, 2 diffusion samples) on staged Track B trimers and score."""
    manifest = json.loads((prep_dir / "wave14b_design_manifest.json").read_text(encoding="utf-8"))
    pos_in_dir = work_dir / "af3_pos_inputs"
    pos_out_dir = work_dir / "af3_pos_out"
    pos_in_dir.mkdir(parents=True, exist_ok=True)
    pos_out_dir.mkdir(parents=True, exist_ok=True)

    for job in manifest.get("af3_jobs", []):
        src = Path(job["holo_json"])
        dst = pos_in_dir / src.name
        if not dst.exists() or force:
            shutil.copy2(src, dst)

    done_flag = work_dir / ".done_track_b_stage1"
    if force or not done_flag.exists():
        wall_s = _run_af3_dir(
            input_dir=pos_in_dir,
            output_dir=pos_out_dir,
            log_path=work_dir / "logs" / "track_b_stage1_af3.log",
            gpu_lock_path=gpu_lock_path,
            num_recycles=num_recycles,
            num_diffusion_samples=num_diffusion_samples,
            buckets="768,1024,1280",
        )
        done_flag.write_text(f"{_utc_now()}\twall_s={wall_s:.2f}\n", encoding="utf-8")

    return score_track_b_stage1_dir(
        prep_dir=prep_dir, af3_out_dir=pos_out_dir, out_json=out_json, full_bare_cif=full_bare_cif
    )


TRACK_B2_TRIAGE_STATES: tuple[str, ...] = (
    "pos_n624_a3g3f",
    "n523_ctld_a3g3f",
    "n624_a3g0f",
    "n624_a4g2f_iso1",
)
TRACK_B2_EXPAND_STATES: tuple[str, ...] = (
    "n624_a3g1f",
    "n624_a4g2f_iso2",
)


def build_track_b2_triage_bundle(
    *,
    work_dir: Path,
    seed: int = 101,
    full_bare_cif: Path | None = None,
    gal3_msa_json: Path = DEFAULT_GAL3C_MSA_JSON,
    n523_msa_json: Path | None = None,
    full_bare_json: Path | None = None,
) -> dict[str, Any]:
    """Emit verified 4-state triage AF3 JSONs (`16` jobs) + staged expansion JSONs for the 4 Track B2 variants."""
    import run_wave14b_5state_counterscreen as cs5

    random.seed(int(seed))
    np.random.seed(int(seed))

    n624_info = load_verified_s4s5_8ser_target(full_bare_cif=full_bare_cif)
    n523_kw: dict[str, Any] = {"full_bare_cif": full_bare_cif}
    if n523_msa_json is not None:
        n523_kw["n523_msa_json"] = n523_msa_json
    if full_bare_json is not None:
        n523_kw["full_bare_json"] = full_bare_json
    n523_info = cs5.load_verified_n523_ctld_3ser_target(**n523_kw)

    cands = build_track_b2_s4lock_candidates(gal3_msa_json=gal3_msa_json)
    triage_in = work_dir / "triage_inputs"
    all_in = work_dir / "all_state_inputs"
    triage_in.mkdir(parents=True, exist_ok=True)
    all_in.mkdir(parents=True, exist_ok=True)

    jobs: list[dict[str, Any]] = []
    for cand in cands:
        cid = str(cand["cand_id"])
        panel = cs5.build_5state_counterscreen_panel_for_candidate(
            cand, n624_target_info=n624_info, n523_target_info=n523_info, seed=seed
        )
        bare_pl = build_wave14b_af3_json(
            name=f"{cid}_bare_s4s5",
            target_info=n624_info,
            binder_chains=cand["binder_chains"],
            glycoform=None,
            n_ca2_ions=0,
            seed=seed,
        )
        panel_all = {**panel, "bare_s4s5": bare_pl}
        state_paths: dict[str, str] = {}
        for st_name, pl in panel_all.items():
            txt = json.dumps(pl, indent=2) + "\n"
            ap_p = all_in / cid / f"{cid}_{st_name}.json"
            ap_p.parent.mkdir(parents=True, exist_ok=True)
            ap_p.write_text(txt, encoding="utf-8")
            state_paths[st_name] = str(ap_p)
            if st_name in TRACK_B2_TRIAGE_STATES:
                (triage_in / f"{cid}_{st_name}.json").write_text(txt, encoding="utf-8")
        jobs.append({"cand_id": cid, "s4lock_mutations": cand["s4lock_mutations"], "states": state_paths})

    manifest = {
        "generated_utc": _utc_now(),
        "seed": int(seed),
        "n624_msa_homolog_rows": n624_info["n_homolog_rows"],
        "n523_msa_homolog_rows": n523_info["n_homolog_rows"],
        "triage_states": list(TRACK_B2_TRIAGE_STATES),
        "expand_states": ["pos_n624_a3g3f_5seed", *TRACK_B2_EXPAND_STATES, "bare_s4s5"],
        "n_candidates": len(cands),
        "candidates": cands,
        "jobs": jobs,
    }
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "track_b2_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def score_track_b2_results(
    *,
    work_dir: Path,
    out_json: Path,
    full_bare_cif: Path | None = None,
    s4_polar_min_A2: float = 120.0,
) -> dict[str, Any]:
    """Score Track B2 4-state triage (and optional winner 5-seed expansion) with strict gates."""
    import run_wave14b_5state_counterscreen as cs5

    manifest = json.loads((work_dir / "track_b2_manifest.json").read_text(encoding="utf-8"))
    fb_map = structure.load_full_bare_steric_map(w14.resolve_full_bare_cif(full_bare_cif), exclude_ranges=((549, 726),))
    triage_out = work_dir / "triage_out"
    exp_out = work_dir / "expand_out"
    search_dirs = [d for d in (exp_out, triage_out) if d.exists()]

    cand_by_id = {str(c["cand_id"]): c for c in manifest.get("candidates", [])}
    job_by_id = {str(j["cand_id"]): j for j in manifest.get("jobs", [])}

    rows: list[dict[str, Any]] = []
    for cid, cand in cand_by_id.items():
        b_chains = tuple(str(b["chain_id"]) for b in cand["binder_chains"])
        st_inputs = {k: Path(v) for k, v in job_by_id[cid]["states"].items()}
        state_scores: dict[str, dict[str, Any]] = {}
        state_samples: dict[str, Any] = {}
        for st_name in (*TRACK_B2_TRIAGE_STATES, *TRACK_B2_EXPAND_STATES, "bare_s4s5"):
            jn = f"{cid}_{st_name}".lower()
            # Prefer triage_out for triage states unless expanded (5-seed pos_n624_a3g3f in exp_out)
            dirs_use = [exp_out, triage_out] if st_name not in TRACK_B2_TRIAGE_STATES else [triage_out, exp_out]
            if st_name == "pos_n624_a3g3f" and (exp_out / jn).exists():
                dirs_use = [exp_out, triage_out]
            found = cs5._find_af3_job_outputs(dirs_use, jn)
            if found is None:
                continue
            in_p = st_inputs.get(st_name)
            fb_use = None if st_name == "n523_ctld_a3g3f" else fb_map
            sc = cs5.score_5state_af3_result(
                found["cif"],
                found["summary"],
                confidences_json=found.get("confidences"),
                af3_json=in_p if (in_p and in_p.exists()) else None,
                binder_chains=b_chains,
                full_bare_map=fb_use,
            )
            ac = extract_af3_confidence_metrics(
                found["summary"], found.get("confidences"), binder_chains=b_chains
            )
            state_scores[st_name] = {"model_cif": str(found["cif"]), **ac, **sc}
            # Also capture all diffusion samples / seeds cleanly
            job_dir = found["cif"].parent
            if st_name == "pos_n624_a3g3f":
                state_samples[st_name] = score_af3_seed_samples(
                    job_dir, af3_json=in_p, binder_chains=b_chains, full_bare_map=fb_map
                )

        pos = state_scores.get("pos_n624_a3g3f", {})
        n523 = state_scores.get("n523_ctld_a3g3f", {})
        g0 = state_scores.get("n624_a3g0f", {})
        iso1 = state_scores.get("n624_a4g2f_iso1", {})

        pos_flags = evaluate_stage1_pass_flags(pos) if pos else {"pass_ge2": False, "pass_3": False}
        s4_pol = float(pos.get("sushi4_polar_bsa_A2", 0.0))
        pos_gal_mean = float(pos.get("gal_iptm_mean", 0.0))
        n523_gal_mean = float(n523.get("gal_iptm_mean", 0.0))
        pos_ngal = int(pos.get("n_gals_engaged_c45", 0))
        n523_ngal = int(n523.get("n_gals_engaged_c45", 0))
        n523_pol = float(n523.get("target_polar_bsa_A2", n523.get("sushi4_polar_bsa_A2", 0.0)))
        delta_n523_mean = round(pos_gal_mean - n523_gal_mean, 4)

        beats_n523 = bool(
            pos
            and n523
            and (pos_gal_mean > n523_gal_mean)
            and (pos_ngal > n523_ngal)
            and (s4_pol > n523_pol)
            and int(n523.get("core_fuc_c45", 0)) == 0
        )
        expand_gate_pass = bool(
            pos_flags["pass_3"]
            and s4_pol >= float(s4_polar_min_A2)
            and beats_n523
            and (not g0 or int(g0.get("n_gals_engaged_c45", 0)) == 0)
            and (not iso1 or int(iso1.get("gal_c45", {}).get("N", 0)) == 0)
        )
        eval_5s = cs5.evaluate_5state_counterscreen(state_scores) if all(
            st in state_scores for st in cs5.COUNTERSCREEN_STATES
        ) else None

        rows.append(
            {
                "cand_id": cid,
                "base_scaffold": cand["base_scaffold"],
                "s4lock_mutations": cand["s4lock_mutations"],
                "hygiene": cand["hygiene"],
                "msa_homolog_rows": cand["msa_homolog_rows"],
                "pos_pass_3_strict": pos_flags["pass_3"],
                "pos_pass_ge2": pos_flags["pass_ge2"],
                "pos_n_gals": pos_ngal,
                "pos_o34": pos.get("n_gals_o34_33A"),
                "pos_chpi43": pos.get("n_gals_chpi_43A"),
                "pos_fb_clash_3A": pos.get("full_bare_clash_3A"),
                "pos_core_fuc_c45": pos.get("core_fuc_c45"),
                "pos_core_fuc_stem_bsa_pct": pos.get("core_fuc_stem_bsa_pct"),
                "pos_stem_all_bsa_pct": pos.get("stem_all_bsa_pct"),
                "pos_s4_polar_bsa_A2": s4_pol,
                "pos_s4_hyd_bsa_A2": pos.get("sushi4_hyd_bsa_A2"),
                "pos_binder_plddt": pos.get("binder_plddt"),
                "pos_iptm": pos.get("iptm"),
                "pos_target_chain_pair_iptm_max": pos.get("target_chain_pair_iptm_max"),
                "pos_inter_trimer_iptm_max": pos.get("inter_trimer_iptm_max"),
                "pos_gal_iptm_mean": pos_gal_mean,
                "pos_per_gal_iptm": pos.get("per_gal_iptm"),
                "n523_gal_iptm_mean": n523_gal_mean,
                "n523_per_gal_iptm": n523.get("per_gal_iptm"),
                "n523_n_gals": n523_ngal,
                "n523_target_polar_bsa_A2": n523_pol,
                "delta_n624_over_n523_mean": delta_n523_mean,
                "delta_n624_over_n523_ngal": pos_ngal - n523_ngal,
                "delta_n624_over_n523_pol_bsa": round(s4_pol - n523_pol, 2),
                "beats_n523": beats_n523,
                "a3g0f_n_gals": g0.get("n_gals_engaged_c45"),
                "a4g2f_iso1_n_gals": iso1.get("n_gals_engaged_c45"),
                "a4g2f_iso1_galN_c45": (iso1.get("gal_c45") or {}).get("N"),
                "bare_target_chain_pair_iptm_max": state_scores.get("bare_s4s5", {}).get("target_chain_pair_iptm_max"),
                "bare_inter_trimer_iptm_max": state_scores.get("bare_s4s5", {}).get("inter_trimer_iptm_max"),
                "expand_gate_pass": expand_gate_pass,
                "evaluation_5state": eval_5s,
                "pos_samples": state_samples.get("pos_n624_a3g3f"),
                "states": state_scores,
            }
        )

    rows.sort(
        key=lambda r: (
            -int(bool(r["expand_gate_pass"])),
            -int(bool(r["pos_pass_3_strict"])),
            -int(bool(r["beats_n523"])),
            -float(r["pos_s4_polar_bsa_A2"]),
            -float(r["delta_n624_over_n523_mean"]),
        )
    )
    winners = [r["cand_id"] for r in rows if r["expand_gate_pass"]]
    selected_finalist = winners[0] if winners else "w14c_tb_gal3_r144s_h8_gcn4"
    payload = {
        "scored_utc": _utc_now(),
        "work_dir": str(work_dir),
        "n_candidates": len(rows),
        "n_expand_gate_pass": len(winners),
        "expand_winner_ids": winners,
        "selected_overall_finalist": selected_finalist,
        "fallback_to_baseline_r144s_h8_gcn4": not bool(winners),
        "results": rows,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def run_track_b2_s4lock_pipeline(
    *,
    work_dir: Path,
    out_json: Path,
    seed: int = 101,
    full_bare_cif: Path | None = None,
    gal3_msa_json: Path = DEFAULT_GAL3C_MSA_JSON,
    n523_msa_json: Path | None = None,
    full_bare_json: Path | None = None,
    gpu_lock_path: Path = Path("<DATA_ROOT>/tmp/wave12_gpu.lock"),
    force: bool = False,
) -> dict[str, Any]:
    """Run Track B2 4-variant 4-state triage (`2` samples) -> expand top `1` strict winner to 5 seeds + 3 states."""
    manifest = build_track_b2_triage_bundle(
        work_dir=work_dir,
        seed=seed,
        full_bare_cif=full_bare_cif,
        gal3_msa_json=gal3_msa_json,
        n523_msa_json=n523_msa_json,
        full_bare_json=full_bare_json,
    )
    triage_in = work_dir / "triage_inputs"
    triage_out = work_dir / "triage_out"
    done_triage = work_dir / ".done_tb2_triage"
    if force or not done_triage.exists():
        wall_t = _run_af3_dir(
            input_dir=triage_in,
            output_dir=triage_out,
            log_path=work_dir / "logs" / "tb2_triage_af3.log",
            gpu_lock_path=gpu_lock_path,
            num_recycles=5,
            num_diffusion_samples=2,
            buckets="768,1024,1280",
        )
        done_triage.write_text(f"{_utc_now()}\twall_s={wall_t:.2f}\n", encoding="utf-8")

    triage_rep = score_track_b2_results(work_dir=work_dir, out_json=out_json, full_bare_cif=full_bare_cif)
    winners = list(triage_rep.get("expand_winner_ids") or [])
    if winners:
        top_id = winners[0]
        exp_in_5seed = work_dir / "expand_5seed_inputs"
        exp_in_other = work_dir / "expand_other_inputs"
        exp_out = work_dir / "expand_out"
        exp_in_5seed.mkdir(parents=True, exist_ok=True)
        exp_in_other.mkdir(parents=True, exist_ok=True)
        job_map = {str(j["cand_id"]): j for j in manifest["jobs"]}
        shutil.copy2(job_map[top_id]["states"]["pos_n624_a3g3f"], exp_in_5seed / f"{top_id}_pos_n624_a3g3f.json")
        for st in (*TRACK_B2_EXPAND_STATES, "bare_s4s5"):
            shutil.copy2(job_map[top_id]["states"][st], exp_in_other / f"{top_id}_{st}.json")

        done_exp = work_dir / ".done_tb2_expand"
        if force or not done_exp.exists():
            w1 = _run_af3_dir(
                input_dir=exp_in_5seed,
                output_dir=exp_out,
                log_path=work_dir / "logs" / "tb2_expand_5seed_af3.log",
                gpu_lock_path=gpu_lock_path,
                num_recycles=5,
                num_diffusion_samples=1,
                num_seeds=5,
                buckets="768,1024,1280",
            )
            w2 = _run_af3_dir(
                input_dir=exp_in_other,
                output_dir=exp_out,
                log_path=work_dir / "logs" / "tb2_expand_other_af3.log",
                gpu_lock_path=gpu_lock_path,
                num_recycles=5,
                num_diffusion_samples=5,
                buckets="768,1024,1280",
            )
            done_exp.write_text(f"{_utc_now()}\twall_s={w1 + w2:.2f}\n", encoding="utf-8")

        return score_track_b2_results(work_dir=work_dir, out_json=out_json, full_bare_cif=full_bare_cif)

    return triage_rep


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Wave 14C/14D Track B & Track B2 Hinged C3 Coiled-Coil Trimer Prep, Run & Scoring."
    )
    ap.add_argument(
        "--dry-run", action="store_true", help="CPU-only prep, cut-scar verification, and Track B AF3 JSONs."
    )
    ap.add_argument("--dry-run-b2", action="store_true", help="CPU-only prep for Track B2 4 Sushi 4 site-lock variants.")
    ap.add_argument("--run-stage1", action="store_true", help="Run Track B pos_n624_a3g3f AF3 triage and score.")
    ap.add_argument("--score-stage1", action="store_true", help="Score existing Track B AF3 Stage 1 outputs.")
    ap.add_argument("--run-track-b2", action="store_true", help="Run Track B2 4-variant 4-state triage & conditional winner expansion.")
    ap.add_argument("--score-track-b2", action="store_true", help="Score existing Track B2 outputs.")
    ap.add_argument("--score-verify-dir", type=Path, default=None, help="Re-score a 5-seed verify directory cleanly.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--work-dir", type=Path, default=Path("<DATA_ROOT>/pd/runs/wave14c_track_b_stage1"))
    ap.add_argument("--af3-out-dir", type=Path, default=None)
    ap.add_argument("--scores-json", type=Path, default=None)
    ap.add_argument("--full-bare-cif", type=Path, default=None)
    ap.add_argument("--full-bare-json", type=Path, default=None)
    ap.add_argument("--n523-msa-json", type=Path, default=None)
    ap.add_argument("--gal3-msa-json", type=Path, default=DEFAULT_GAL3C_MSA_JSON)
    ap.add_argument("--asgpr-msa-json", type=Path, default=DEFAULT_ASGPR_MSA_JSON)
    ap.add_argument("--gpu-lock-path", type=Path, default=Path("<DATA_ROOT>/tmp/wave12_gpu.lock"))
    ap.add_argument("--num-recycles", type=int, default=5)
    ap.add_argument("--num-diffusion-samples", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()

    scores_out = args.scores_json or (args.work_dir / "wave14c_track_b_stage1_scores.json")
    if args.dry_run_b2:
        rep = build_track_b2_triage_bundle(
            work_dir=args.work_dir,
            seed=args.seed,
            full_bare_cif=args.full_bare_cif,
            gal3_msa_json=args.gal3_msa_json,
            n523_msa_json=args.n523_msa_json,
            full_bare_json=args.full_bare_json,
        )
        print(
            f"[{_utc_now()}] Track B2 dry-run prep complete: {rep['n_candidates']} variants "
            f"(N624_MSA={rep['n624_msa_homolog_rows']}, N523_MSA={rep['n523_msa_homolog_rows']}) -> {args.work_dir}"
        )
        return 0
    if args.run_track_b2:
        rep = run_track_b2_s4lock_pipeline(
            work_dir=args.work_dir,
            out_json=scores_out,
            seed=args.seed,
            full_bare_cif=args.full_bare_cif,
            gal3_msa_json=args.gal3_msa_json,
            n523_msa_json=args.n523_msa_json,
            full_bare_json=args.full_bare_json,
            gpu_lock_path=args.gpu_lock_path,
            force=args.force,
        )
        print(
            f"[{_utc_now()}] Track B2 complete: expand_pass={rep['n_expand_gate_pass']}/{rep['n_candidates']} "
            f"selected_finalist={rep['selected_overall_finalist']} -> {scores_out}"
        )
        return 0
    if args.score_track_b2:
        rep = score_track_b2_results(
            work_dir=args.work_dir, out_json=scores_out, full_bare_cif=args.full_bare_cif
        )
        print(
            f"[{_utc_now()}] Track B2 scored: expand_pass={rep['n_expand_gate_pass']}/{rep['n_candidates']} "
            f"selected_finalist={rep['selected_overall_finalist']} -> {scores_out}"
        )
        return 0
    if args.score_verify_dir is not None:
        fb_map = structure.load_full_bare_steric_map(w14.resolve_full_bare_cif(args.full_bare_cif), exclude_ranges=((549, 726),))
        v_res: dict[str, Any] = {}
        pos_out = args.score_verify_dir / "pos_out"
        pos_in = args.score_verify_dir / "pos_inputs"
        ctl_out = args.score_verify_dir / "ctl_out"
        for job_d in sorted(pos_out.iterdir()):
            if not job_d.is_dir():
                continue
            cid = job_d.name.replace("_pos_n624_a3g3f", "")
            in_j = pos_in / f"{job_d.name}.json"
            s_rep = score_af3_seed_samples(
                job_d,
                af3_json=in_j if in_j.exists() else None,
                binder_chains=("B", "C", "D"),
                full_bare_map=fb_map,
            )
            bare_f = find_af3_sample_files(ctl_out / f"{cid}_bare_s4s5")
            apo_f = find_af3_sample_files(ctl_out / f"{cid}_apo")
            bare_c = extract_af3_confidence_metrics(bare_f["summary"], bare_f.get("confidences"), binder_chains=("B", "C", "D")) if bare_f else {}
            apo_c = extract_af3_confidence_metrics(apo_f["summary"], apo_f.get("confidences"), binder_chains=("B", "C", "D")) if apo_f else {}
            v_res[cid] = {
                **s_rep,
                "bare_iptm": bare_c.get("iptm"),
                "bare_target_chain_pair_iptm_max": bare_c.get("target_chain_pair_iptm_max"),
                "bare_inter_trimer_iptm_max": bare_c.get("inter_trimer_iptm_max"),
                "bare_b_plddt": bare_c.get("binder_plddt"),
                "apo_ptm": apo_c.get("ptm"),
                "apo_inter_trimer_iptm_max": apo_c.get("inter_trimer_iptm_max"),
                "apo_b_plddt": apo_c.get("binder_plddt"),
            }
        scores_out.parent.mkdir(parents=True, exist_ok=True)
        scores_out.write_text(json.dumps(v_res, indent=2) + "\n", encoding="utf-8")
        print(f"[{_utc_now()}] Re-scored verify dir -> {scores_out}")
        return 0
    if args.run_stage1:
        rep = run_track_b_stage1_af3(
            prep_dir=args.out_dir,
            work_dir=args.work_dir,
            out_json=scores_out,
            full_bare_cif=args.full_bare_cif,
            gpu_lock_path=args.gpu_lock_path,
            num_recycles=args.num_recycles,
            num_diffusion_samples=args.num_diffusion_samples,
            force=args.force,
        )
        print(
            f"[{_utc_now()}] Track B Stage 1 complete: pass_ge2gal={rep['n_pass_ge2gal']}/{rep['n_candidates']} "
            f"pass_3gal={rep['n_pass_3gal']} winners={rep['winner_ids']} -> {scores_out}"
        )
        return 0
    if args.score_stage1:
        af3_out = args.af3_out_dir or (args.work_dir / "af3_pos_out")
        rep = score_track_b_stage1_dir(
            prep_dir=args.out_dir, af3_out_dir=af3_out, out_json=scores_out, full_bare_cif=args.full_bare_cif
        )
        print(
            f"[{_utc_now()}] Track B Stage 1 scored: pass_ge2gal={rep['n_pass_ge2gal']}/{rep['n_candidates']} "
            f"pass_3gal={rep['n_pass_3gal']} -> {scores_out}"
        )
        return 0
    if not args.dry_run:
        ap.error("Specify --dry-run, --dry-run-b2, --run-stage1, --score-stage1, --run-track-b2, --score-track-b2, or --score-verify-dir.")

    rep = build_wave14b_prep_bundle(
        out_dir=args.out_dir,
        seed=args.seed,
        full_bare_cif=args.full_bare_cif,
        gal3_msa_json=args.gal3_msa_json,
        asgpr_msa_json=args.asgpr_msa_json,
    )
    print(
        f"[{_utc_now()}] Wave 14C Track B dry-run prep complete: total={rep['total_candidates']} "
        f"counts={rep['counts_by_track']} -> {args.out_dir / 'wave14b_design_manifest.json'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
