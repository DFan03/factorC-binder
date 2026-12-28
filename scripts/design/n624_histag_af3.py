#!/usr/bin/env python3
"""N624 Direct AF3 + tmol + Intact-Factor-C Bare His6-Tag Placement & Rescue Pipeline.

Evaluates retained N-terminal vs C-terminal bare His6 constructs across selected N624 winners
using three AF3 structure-prediction oracles (Sushi4 574-636, unbound monomer, arm2 436-650
CTLD competition), tmol FastRelax, 4-model intact Factor C clash screening on the full tagged
chain, Stage-2 (GGGGS)2 / SolubleMPNN terminal-junction rescue for any double-fail design,
and matched `-ctl` negative-control monomer fold verification with the winning tag.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import re
import shutil
import subprocess
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

LOG = logging.getLogger("n624_histag_af3")

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]

S4_LO, S4_HI = 574, 636
ARM2_LO, ARM2_HI = 436, 650
SITE = 624

H_SERVER = "<DATA_ROOT>/protein-design"
PRED_DIR = "<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict"
DEFAULT_FULL_CIF = f"{PRED_DIR}/af3/full_bare/full_bare_model.cif"
DEFAULT_MSA_JSON = f"{PRED_DIR}/af3_msa_cache/msa_full/msa_full_data.json"
MPNN_DIR = "<DATA_ROOT>/pd/tools/LigandMPNN"
SOL_MPNN_WT = "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/solublempnn_v_48_020.pt"
PY_MPNN = "<DATA_ROOT>/miniforge3/envs/mpnn/bin/python"

SEQUON_RE = re.compile(r"N[^P][ST]")
CANONICAL_AAS = frozenset("ACDEFGHIKLMNPQRSTVWY")
HYDROPHOBIC_OMIT_AAS = frozenset("CPVILMFWY")
SAH_CONTROL_SEQ = "EEEKKKKEEEEK"

# Platinum Stage-5 hydrophilic-helix rescue matrix: exact 3 attachment blueprints x 3 helices = 9 constructs.
# NO N-term on BB24-B (beta-strand N-term clashes with intact Factor C).
HYDROPHILIC_HELIX_BLUEPRINTS: tuple[tuple[str, str, str, str], ...] = (
    ("BB01-A", "C-term", "direct", ""),
    ("BB01-A", "N-term", "native_k1s2", ""),
    ("BB24-B", "C-term", "gs_hinge", "GS"),
)

HELIX_CONSTRUCT_EXTRA_COLS: list[str] = [
    "helix_source",
    "hinge_seq",
    "helix_seq",
    "helix_len",
    "helix_start_0",
    "helix_end_0",
    "mpnn_confidence",
    "stub_ala_frac",
    "stub_net_charge",
    "stub_salt_bridges",
]

HELIX_SCORED_EXTRA_COLS: list[str] = HELIX_CONSTRUCT_EXTRA_COLS + [
    "s4_helix_plddt",
    "mono_helix_plddt",
    "helix_plddt",
    "helix_plddt_ok",
    "arm2_ctld_contacts",
]

RELAXED_ROOTS: dict[str, str] = {
    "batch000": "<DATA_ROOT>/pd/runs/2026-11-20_N624_big/down/batch000/relaxed",
    "v2_s4_rescue": "<DATA_ROOT>/pd/runs/2026-11-23_N624_v2_sprint/s4_rescue/relaxed",
    "v2_soluble": "<DATA_ROOT>/pd/runs/2026-11-23_N624_v2_soluble/relaxed",
    "v4_big": "<DATA_ROOT>/pd/runs/2026-11-23_N624_v4_big/relaxed",
    "v4_rfd4raw": "<DATA_ROOT>/pd/runs/2026-11-24_N624_v4_rfd4raw/relaxed",
}

CONSTRUCT_COLS: list[str] = [
    "construct_id",
    "pick_name",
    "design_id",
    "source_backbone",
    "backbone_code",
    "batch",
    "stage_tier",
    "term_type",
    "variant_label",
    "is_rfd4",
    "core_len",
    "tagged_len",
    "core_start_0",
    "core_end_0",
    "parent_sequence",
    "tagged_sequence",
    "untagged_relaxed_pdb",
    "untagged_s4_iptm",
    "untagged_s4_ipsae",
    "untagged_arm2_buried",
    "untagged_arm2_nc45",
]

SCORED_COLS: list[str] = CONSTRUCT_COLS + [
    "status",
    "s4_ptm",
    "s4_iptm",
    "s4_binder_ptm",
    "s4_min_ipae",
    "s4_plddt_full",
    "s4_plddt_core",
    "s4_ipsae_min",
    "delta_s4_iptm",
    "delta_s4_ipsae",
    "core_rmsd_unrelaxed",
    "core_rmsd_to_untagged",
    "core_n_c45",
    "tag_n_c45",
    "tag_steals_n624",
    "n624_buried_frac",
    "E_n624_10A",
    "binder_intra_fa_per_res",
    "fold_proxies_ok",
    "intact_clash_ok",
    "tag_intact_hv25",
    "tag_intact_ca38",
    "tag_min_dist_intact_A",
    "full_mono_plddt",
    "core_mono_plddt",
    "core_mono_rmsd",
    "mono_ok",
    "arm2_iptm",
    "arm2_ipsae_min",
    "arm2_core_n_c45",
    "arm2_tag_n_c45",
    "arm2_n624_buried",
    "delta_arm2_buried",
    "arm2_docked_region",
    "arm2_ok",
    "s4_iptm_ok",
    "core_rmsd_ok",
    "construct_pass",
    "composite_score",
]

SUMMARY_COLS: list[str] = [
    "name",
    "design_id",
    "source_backbone",
    "backbone_code",
    "core_len",
    "starts_with_M",
    "untagged_s4_iptm",
    "untagged_s4_ipsae",
    "untagged_arm2_buried",
    "N_construct_id",
    "N_s4_iptm",
    "N_s4_ipsae",
    "N_core_rmsd",
    "N_n624_buried",
    "N_E_n624",
    "N_tag_nc45",
    "N_tag_hv25",
    "N_tag_ca38",
    "N_tag_min_dist_intact_A",
    "N_core_mono_plddt",
    "N_core_mono_rmsd",
    "N_arm2_iptm",
    "N_arm2_core_nc45",
    "N_arm2_buried",
    "N_pass",
    "N_score",
    "C_construct_id",
    "C_s4_iptm",
    "C_s4_ipsae",
    "C_core_rmsd",
    "C_n624_buried",
    "C_E_n624",
    "C_tag_nc45",
    "C_tag_hv25",
    "C_tag_ca38",
    "C_tag_min_dist_intact_A",
    "C_core_mono_plddt",
    "C_core_mono_rmsd",
    "C_arm2_iptm",
    "C_arm2_core_nc45",
    "C_arm2_buried",
    "C_pass",
    "C_score",
    "rescue_triggered",
    "winner_term",
    "winner_variant",
    "winner_construct_id",
    "winner_pass",
    "winner_score",
    "winner_sequence",
    "ctl_name",
    "ctl_winner_sequence",
    "ctl_core_mono_plddt",
    "ctl_core_mono_rmsd",
    "ctl_fold_ok",
]


# ==============================================================================
# Pure, unit-tested biological & scoring logic (zero heavy imports required)
# ==============================================================================
def build_construct_specs_by_mode(seq: str, linker_mode: str = "standard_gggs2") -> dict[str, tuple[str, int, int]]:
    """Build N-His and C-His sequences and exact 0-based [core_start, core_end) slices.

    Modes:
    - 'standard_gggs2' (Stage-1 lab standard): `MHHHHHHGGGSGGGS` + core (`[15, 15+L)`)
      and `("M" if needed) + core + GGGSGGGSHHHHHH` (`[0, L)` or `[1, 1+L)`).
    - 'short_gs' (Stage-2 anti-entanglement rescue): `MGSHHHHHHGS` + core (`[11, 11+L)`)
      and `("M" if needed) + core + GSHHHHHH`.
    - 'extended_ggggs3' (Stage-2 long-reach rescue): `MHHHHHHGGGGSGGGGSGGGGS` + core (`[22, 22+L)`)
      and `("M" if needed) + core + GGGGSGGGGSGGGGSHHHHHH`.
    """
    clean = seq.strip()
    if not clean:
        raise ValueError("Parent binder sequence cannot be empty.")
    L = len(clean)
    if linker_mode == "standard_gggs2":
        n_prefix = "MHHHHHHGGGSGGGS"
        c_suffix = "GGGSGGGSHHHHHH"
        n_key, c_key = "N_his", "C_his"
    elif linker_mode == "short_gs":
        n_prefix = "MGSHHHHHHGS"
        c_suffix = "GSHHHHHH"
        n_key, c_key = "N_short_gs", "C_short_gs"
    elif linker_mode == "extended_ggggs3":
        n_prefix = "MHHHHHHGGGGSGGGGSGGGGS"
        c_suffix = "GGGGSGGGGSGGGGSHHHHHH"
        n_key, c_key = "N_ggggs3", "C_ggggs3"
    else:
        raise ValueError(f"Unknown linker_mode={linker_mode!r}")

    n_seq = n_prefix + clean
    n_c0, n_c1 = len(n_prefix), len(n_prefix) + L

    c_lead = "" if clean.startswith("M") else "M"
    c_seq = c_lead + clean + c_suffix
    c_c0, c_c1 = len(c_lead), len(c_lead) + L

    assert n_seq[n_c0:n_c1] == clean, "N-His core slice mismatch"
    assert c_seq[c_c0:c_c1] == clean, "C-His core slice mismatch"
    return {
        n_key: (n_seq, n_c0, n_c1),
        c_key: (c_seq, c_c0, c_c1),
    }


def build_primary_construct_specs(seq: str) -> dict[str, tuple[str, int, int]]:
    """Build Stage-1 lab-standard GGGSGGGS+HHHHHH N_his and C_his constructs."""
    return build_construct_specs_by_mode(seq, linker_mode="standard_gggs2")


def validate_tagged_sequence(
    parent_seq: str,
    tagged_seq: str,
    core_start_0: int,
    core_end_0: int,
    is_rfd4: bool = False,
    allow_core_cap_mutations: bool = False,
) -> list[str]:
    """Check 0 Cys, 0 Pro (with RFD4 core exemption), canonical AAs, and 0 new N-X-S/T sequons."""
    violations: list[str] = []
    if not tagged_seq:
        return ["empty"]
    if not set(tagged_seq) <= CANONICAL_AAS:
        violations.append("non_canonical_aa")
    if core_start_0 < 0 or core_end_0 > len(tagged_seq) or (core_end_0 - core_start_0) != len(parent_seq):
        return ["invalid_core_slice"]
    if not allow_core_cap_mutations and tagged_seq[core_start_0:core_end_0] != parent_seq:
        violations.append("core_mutated")
    if "C" in tagged_seq:
        violations.append("has_Cys")
    if "HHHHHH" not in tagged_seq:
        violations.append("missing_His6")

    prefix = tagged_seq[:core_start_0]
    core = tagged_seq[core_start_0:core_end_0]
    suffix = tagged_seq[core_end_0:]
    if "P" in prefix or "P" in suffix:
        violations.append("tag_has_Pro")
    if not is_rfd4 and "P" in core:
        violations.append("core_has_Pro")
    elif is_rfd4:
        # On RFD4 pre-MPNN designs, Pro is allowed ONLY at original parent Pro indices
        for idx, aa in enumerate(core):
            if aa == "P" and parent_seq[idx] != "P":
                violations.append("new_core_Pro")
                break

    parent_sequon_starts = {core_start_0 + m.start() for m in SEQUON_RE.finditer(parent_seq)}
    tagged_sequon_starts = {m.start() for m in SEQUON_RE.finditer(tagged_seq)}
    if tagged_sequon_starts - parent_sequon_starts:
        violations.append("new_sequon")
    return violations


def evaluate_arm2_gate(
    pick_name: str,
    arm2_core_n_c45: int,
    arm2_tag_n_c45: int,
    arm2_n624_buried: float,
    min_buried: float = 0.75,
) -> int:
    """Evaluate Platinum Rule 2 paired arm2 CTLD-competition pass (with legacy BB01-A baseline rule)."""
    if arm2_tag_n_c45 > 0:
        return 0
    if pick_name == "BB01-A":
        return int(arm2_core_n_c45 >= 1 and arm2_n624_buried >= 0.35)
    return int(arm2_core_n_c45 >= 2 and arm2_n624_buried >= min_buried)


def evaluate_s4_iptm_retention(tagged_iptm: float, untagged_iptm: float) -> int:
    """Platinum Rule 2 S4 ipTM retention: delta_ipTM >= -0.08 or absolute tagged_ipTM >= 0.65."""
    return int((tagged_iptm - untagged_iptm) >= -0.08 - 1e-9 or tagged_iptm >= 0.65)


def compute_composite_score(
    *,
    arm2_bur_tag: float,
    arm2_bur_untag: float,
    s4_ipsae_tag: float,
    s4_ipsae_untag: float,
    core_ca_rmsd: float,
    tag_min_dist_intact_a: float,
) -> float:
    """Platinum Rule 3 composite score ranking N-His vs C-His when both pass all hard gates."""
    capped_dist = min(max(float(tag_min_dist_intact_a), 0.0), 20.0)
    return (
        2.0 * (float(arm2_bur_tag) - float(arm2_bur_untag))
        + 2.0 * (float(s4_ipsae_tag) - float(s4_ipsae_untag))
        - 0.5 * float(core_ca_rmsd)
        + 0.05 * capped_dist
    )


def evaluate_construct_gates(
    *,
    pick_name: str,
    fold_proxies_ok: int,
    core_n_c45: int,
    tag_n_c45: int,
    n624_buried_frac: float,
    e_n624_10a: float,
    intact_clash_ok: int,
    tag_intact_hv25: int,
    tag_intact_ca38: int,
    core_rmsd_to_untagged: float,
    s4_iptm: float,
    untagged_s4_iptm: float,
    core_mono_plddt: float,
    core_mono_rmsd: float,
    arm2_core_n_c45: int,
    arm2_tag_n_c45: int,
    arm2_n624_buried: float,
    min_buried: float = 0.75,
) -> dict[str, int]:
    """Evaluate all hard pass/fail gates for a single tagged construct."""
    tag_steals = int(tag_n_c45 > 0)
    s4_iptm_ok = evaluate_s4_iptm_retention(s4_iptm, untagged_s4_iptm)
    core_rmsd_ok = int(core_rmsd_to_untagged <= 2.5)
    mono_ok = int(core_mono_plddt >= 80.0 and core_mono_rmsd <= 2.0)
    arm2_ok = evaluate_arm2_gate(
        pick_name=pick_name,
        arm2_core_n_c45=arm2_core_n_c45,
        arm2_tag_n_c45=arm2_tag_n_c45,
        arm2_n624_buried=arm2_n624_buried,
        min_buried=min_buried,
    )
    construct_pass = int(
        fold_proxies_ok == 1
        and core_n_c45 >= 1
        and n624_buried_frac >= min_buried
        and e_n624_10a < 0.0
        and tag_steals == 0
        and intact_clash_ok == 1
        and tag_intact_hv25 == 0
        and tag_intact_ca38 == 0
        and core_rmsd_ok == 1
        and s4_iptm_ok == 1
        and mono_ok == 1
        and arm2_ok == 1
    )
    return {
        "tag_steals_n624": tag_steals,
        "s4_iptm_ok": s4_iptm_ok,
        "core_rmsd_ok": core_rmsd_ok,
        "mono_ok": mono_ok,
        "arm2_ok": arm2_ok,
        "construct_pass": construct_pass,
    }


def choose_winning_construct(candidates: Sequence[dict[str, object]]) -> dict[str, object]:
    """Choose winner among candidate constructs: passing first, then highest composite_score, N-term tie-break."""
    if not candidates:
        raise ValueError("Cannot select winner from empty candidate list.")
    ranked = sorted(
        candidates,
        key=lambda r: (
            -int(r.get("construct_pass") or 0),
            -float(r.get("composite_score") if r.get("composite_score", "") != "" else -999.0),
            0 if str(r.get("term_type")) == "N-term" else 1,
        ),
    )
    return ranked[0]


AA3_STD: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def pymol_tag_resi_range(core_start_0: int, core_end_0: int, tagged_len: int) -> str:
    """Return 1-based PyMOL `resi` selection string for all non-core tag/linker residues on `1..tagged_len`."""
    parts: list[str] = []
    if core_start_0 > 0:
        parts.append("1" if core_start_0 == 1 else f"1-{core_start_0}")
    if core_end_0 < tagged_len:
        lo = core_end_0 + 1
        parts.append(f"{lo}" if lo == tagged_len else f"{lo}-{tagged_len}")
    return "+".join(parts)


def shift_interface_positions(iface_positions_str: str, core_start_0: int) -> str:
    """Shift space-separated 1-based untagged interface positions by +core_start_0 onto `1..L_tagged`."""
    tokens = [int(tok) + core_start_0 for tok in iface_positions_str.split() if tok.strip()]
    return " ".join(str(x) for x in tokens)


def normalize_winner_complex_pdb_lines(
    pdb_lines: Sequence[str],
    expected_b_seq: str,
    target_lo: int = S4_LO,
) -> list[str]:
    """Renumber chain A to `target_lo..target_lo+62` and chain B to `1..L_tagged`, verifying exact sequence."""
    out_lines: list[str] = []
    seen_res: dict[str, list[tuple[str, str]]] = {"A": [], "B": []}
    res_map: dict[tuple[str, str], int] = {}
    serial = 0

    for line in pdb_lines:
        if not line.startswith("ATOM"):
            continue
        ch = line[21]
        if ch not in ("A", "B"):
            continue
        old_key = line[22:27]  # resseq + icode
        resname = line[17:20].strip()
        if (ch, old_key) not in res_map:
            idx = len(seen_res[ch])
            new_num = (target_lo + idx) if ch == "A" else (1 + idx)
            res_map[(ch, old_key)] = new_num
            seen_res[ch].append((old_key, resname))
        new_resnum = res_map[(ch, old_key)]
        serial += 1
        rebuilt = f"ATOM  {serial % 100000:5d}{line[11:21]}{ch}{new_resnum:4d} {line[27:]}"
        out_lines.append(rebuilt)

    a_seq = "".join(AA3_STD.get(rn, "X") for _, rn in seen_res["A"])
    b_seq = "".join(AA3_STD.get(rn, "X") for _, rn in seen_res["B"])
    if len(a_seq) != 63 or a_seq[SITE - target_lo] != "N":
        raise ValueError(f"Chain A Sushi4 check failed: len={len(a_seq)}, N624={a_seq[SITE - target_lo : SITE - target_lo + 1]}")
    if b_seq != expected_b_seq:
        raise ValueError(f"Chain B sequence mismatch: PDB len={len(b_seq)} vs expected len={len(expected_b_seq)}")
    out_lines.append("END")
    return out_lines


# ==============================================================================
# Stage-5 Hydrophilic Helix Rescue: pure template, stub-filter, NeRF 3D builder,
# and strict Platinum pass gates (zero gate lowering)
# ==============================================================================
def build_hydrophilic_helix_construct(
    pick_name: str,
    parent_seq: str,
    term_type: str,
    helix_seq: str,
) -> dict[str, object]:
    """Assemble exact Platinum hydrophilic-helix construct & 0-based core/helix slices.

    - BB01-A C-term (direct helix fusion, NO Gly hinge): M<core91>-<helix>-GSHHHHHH
    - BB01-A N-term (native K1-S2 as 2-aa hinge):       MHHHHHHGS-<helix>-<core91>
    - BB24-B C-term ONLY (2-aa GS hinge + helix):       M<core84>-GS-<helix>-GSHHHHHH
    """
    clean = parent_seq.strip()
    hseq = helix_seq.strip()
    if not clean or not hseq:
        raise ValueError("parent_seq and helix_seq must be non-empty.")

    if pick_name == "BB24-B" and term_type == "N-term":
        raise ValueError("BB24-B N-term is forbidden by Platinum hydrophilic-helix spec (C-term ONLY).")

    blueprint = next(
        (bp for bp in HYDROPHILIC_HELIX_BLUEPRINTS if bp[0] == pick_name and bp[1] == term_type),
        None,
    )
    if blueprint is None:
        raise ValueError(f"Unsupported hydrophilic-helix blueprint: pick={pick_name!r}, term_type={term_type!r}")
    _, _, attachment_mode, hinge_seq = blueprint

    if term_type == "C-term":
        lead = "" if clean.startswith("M") else "M"
        suffix_tag = "GSHHHHHH"
        tagged = f"{lead}{clean}{hinge_seq}{hseq}{suffix_tag}"
        c0 = len(lead)
        c1 = c0 + len(clean)
        h0 = c1 + len(hinge_seq)
        h1 = h0 + len(hseq)
    elif term_type == "N-term":
        prefix_tag = "MHHHHHHGS"
        tagged = f"{prefix_tag}{hseq}{hinge_seq}{clean}"
        h0 = len(prefix_tag)
        h1 = h0 + len(hseq)
        c0 = h1 + len(hinge_seq)
        c1 = c0 + len(clean)
    else:
        raise ValueError(f"Unknown term_type={term_type!r}")

    assert tagged[c0:c1] == clean, "Core slice mismatch in hydrophilic-helix construct"
    assert tagged[h0:h1] == hseq, "Helix slice mismatch in hydrophilic-helix construct"
    return {
        "attachment_mode": attachment_mode,
        "hinge_seq": hinge_seq,
        "helix_seq": hseq,
        "helix_len": len(hseq),
        "tagged_sequence": tagged,
        "core_start_0": c0,
        "core_end_0": c1,
        "helix_start_0": h0,
        "helix_end_0": h1,
    }


def compute_net_charge(seq: str) -> int:
    """Compute formal integer net charge at pH 7.4: (K + R) - (D + E)."""
    return (seq.count("K") + seq.count("R")) - (seq.count("D") + seq.count("E"))


def count_helix_salt_bridges(seq: str) -> int:
    """Count oppositely charged (E/D)-(K/R) pairs at helical spacing i,i+3 or i,i+4."""
    n = len(seq)
    pairs = 0
    for i in range(n):
        ai = seq[i]
        if ai not in ("D", "E", "K", "R"):
            continue
        for step in (3, 4):
            j = i + step
            if j >= n:
                continue
            aj = seq[j]
            if (ai in ("D", "E") and aj in ("K", "R")) or (ai in ("K", "R") and aj in ("D", "E")):
                pairs += 1
    return pairs


def evaluate_hydrophilic_stub_filters(
    *,
    stub_seq: str,
    parent_seq: str,
    tagged_seq: str,
    core_start_0: int,
    core_end_0: int,
    is_rfd4: bool = False,
) -> dict[str, object]:
    """Evaluate Platinum hard stub filters for SolMPNN hydrophilic-helix candidates.

    Hard filters:
    - 0 residues in CPVILMFWY
    - Ala <= 15%
    - 0 new N-X-S/T across junctions (and 0 Cys / 0 Pro / His6 intact)
    - net charge in [-1, +1]
    - >= 2 (E/D)-(K/R) i,i+3 or i,i+4 salt-bridge pairs
    """
    if not stub_seq:
        return {
            "has_forbidden_aa": 1,
            "ala_frac": 1.0,
            "net_charge": 0,
            "salt_bridge_pairs": 0,
            "violations": ["empty_stub"],
            "stub_pass": 0,
        }
    forbidden = sorted(set(stub_seq) & HYDROPHOBIC_OMIT_AAS)
    ala_frac = stub_seq.count("A") / float(len(stub_seq))
    net_q = compute_net_charge(stub_seq)
    sb_pairs = count_helix_salt_bridges(stub_seq)
    seq_viol = validate_tagged_sequence(
        parent_seq, tagged_seq, core_start_0, core_end_0, is_rfd4=is_rfd4
    )
    violations: list[str] = list(seq_viol)
    if forbidden:
        violations.append(f"forbidden_aa:{''.join(forbidden)}")
    if ala_frac > 0.15 + 1e-9:
        violations.append(f"ala_gt_15pct:{ala_frac:.3f}")
    if not (-1 <= net_q <= 1):
        violations.append(f"net_charge_oob:{net_q}")
    if sb_pairs < 2:
        violations.append(f"salt_bridges_lt_2:{sb_pairs}")
    return {
        "has_forbidden_aa": int(bool(forbidden)),
        "ala_frac": ala_frac,
        "net_charge": net_q,
        "salt_bridge_pairs": sb_pairs,
        "violations": violations,
        "stub_pass": int(len(violations) == 0),
    }


def parse_mpnn_fasta_with_scores(fa_text: str) -> list[tuple[float, str]]:
    """Parse LigandMPNN FASTA output into `(overall_confidence, chain_b_seq)` sorted descending."""
    records: list[tuple[str, str]] = []
    hdr: str | None = None
    seq_parts: list[str] = []
    for raw in fa_text.splitlines():
        ln = raw.strip()
        if not ln:
            continue
        if ln.startswith(">"):
            if hdr is not None:
                records.append((hdr, "".join(seq_parts)))
            hdr = ln[1:]
            seq_parts = []
        else:
            seq_parts.append(ln)
    if hdr is not None:
        records.append((hdr, "".join(seq_parts)))

    scored: list[tuple[float, str]] = []
    # Skip record 0 (native/input template sequence)
    for rec_hdr, full_seq in records[1:]:
        m = re.search(r"overall_confidence=([-+]?\d*\.?\d+)", rec_hdr)
        conf = float(m.group(1)) if m else 0.0
        chain_b = full_seq.split(":")[-1]
        scored.append((conf, chain_b))
    scored.sort(key=lambda x: -x[0])
    return scored


def parse_arm2_ctld_contacts(arm2_docked_region: str) -> int:
    """Extract integer CTLD contact count from `arm2_docked_region` (e.g. `Sushi4(CTLD=0,...)`)."""
    m = re.search(r"CTLD=(\d+)", str(arm2_docked_region or ""))
    return int(m.group(1)) if m else 999


def evaluate_hydrophilic_helix_gates(
    *,
    pick_name: str,
    fold_proxies_ok: int,
    core_n_c45: int,
    tag_n_c45: int,
    n624_buried_frac: float,
    e_n624_10a: float,
    intact_clash_ok: int,
    tag_intact_hv25: int,
    tag_intact_ca38: int,
    core_rmsd_to_untagged: float,
    s4_iptm: float,
    untagged_s4_iptm: float,
    core_mono_plddt: float,
    core_mono_rmsd: float,
    helix_plddt: float,
    arm2_core_n_c45: int,
    arm2_tag_n_c45: int,
    arm2_n624_buried: float,
    arm2_ctld_contacts: int,
    min_buried: float = 0.75,
) -> dict[str, int]:
    """Evaluate Platinum strict Stage-5 hydrophilic-helix pass gates (zero gate lowering)."""
    tag_steals = int(tag_n_c45 > 0)
    s4_iptm_ok = evaluate_s4_iptm_retention(s4_iptm, untagged_s4_iptm)
    core_rmsd_ok = int(core_rmsd_to_untagged <= 2.5)
    mono_ok = int(core_mono_plddt >= 80.0 and core_mono_rmsd <= 2.0)
    helix_plddt_ok = int(helix_plddt >= 70.0)
    if arm2_tag_n_c45 > 0:
        arm2_ok = 0
    elif pick_name == "BB01-A":
        arm2_ok = int(
            arm2_core_n_c45 >= 1
            and arm2_n624_buried >= 0.35
            and arm2_ctld_contacts == 0
        )
    else:
        arm2_ok = int(arm2_core_n_c45 >= 2 and arm2_n624_buried >= min_buried)

    construct_pass = int(
        fold_proxies_ok == 1
        and core_n_c45 >= 2
        and n624_buried_frac >= min_buried
        and e_n624_10a < 0.0
        and tag_steals == 0
        and intact_clash_ok == 1
        and tag_intact_hv25 == 0
        and tag_intact_ca38 == 0
        and core_rmsd_ok == 1
        and s4_iptm_ok == 1
        and mono_ok == 1
        and helix_plddt_ok == 1
        and arm2_ok == 1
    )
    return {
        "tag_steals_n624": tag_steals,
        "s4_iptm_ok": s4_iptm_ok,
        "core_rmsd_ok": core_rmsd_ok,
        "mono_ok": mono_ok,
        "helix_plddt_ok": helix_plddt_ok,
        "arm2_ok": arm2_ok,
        "construct_pass": construct_pass,
    }


def _nerf_place(
    a: "np.ndarray",
    b: "np.ndarray",
    c: "np.ndarray",
    bond_len: float,
    bond_angle_deg: float,
    dihedral_deg: float,
) -> "np.ndarray":
    """Place atom D given A, B, C using Natural Extension Reference Frame (NeRF)."""
    import math
    import numpy as np

    bc = c - b
    bc_u = bc / np.linalg.norm(bc)
    ab = b - a
    n = np.cross(ab, bc_u)
    n_norm = float(np.linalg.norm(n))
    if n_norm < 1e-8:
        ref = np.array([1.0, 0.0, 0.0]) if abs(bc_u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        n = np.cross(ref, bc_u)
        n_norm = float(np.linalg.norm(n))
    n_u = n / n_norm
    m_u = np.cross(n_u, bc_u)

    th = math.radians(180.0 - bond_angle_deg)
    di = math.radians(dihedral_deg)
    d_local = bond_len * np.array([
        math.cos(th),
        math.sin(th) * math.cos(di),
        math.sin(th) * math.sin(di),
    ], dtype=np.float64)
    return c + d_local[0] * bc_u + d_local[1] * m_u + d_local[2] * n_u


def _place_l_cb(n_xyz: "np.ndarray", ca_xyz: "np.ndarray", c_xyz: "np.ndarray") -> "np.ndarray":
    """Place ideal L-amino acid CB atom from backbone (N, CA, C)."""
    # Dihedral(C, N, CA, CB) = -122.5 deg (standard L-amino acid), angle N-CA-CB = 110.5 deg, d = 1.521 A
    return _nerf_place(c_xyz, n_xyz, ca_xyz, 1.521, 110.5, -122.5)


def _format_pdb_atom(serial: int, atom_name: str, res_name: str, chain_id: str, res_num: int, xyz: "np.ndarray") -> str:
    """Format a standard PDB ATOM record."""
    elem = atom_name.strip()[0]
    aname = f" {atom_name:<3s}" if len(atom_name) < 4 else atom_name[:4]
    return (
        f"ATOM  {serial % 100000:5d} {aname} {res_name:>3s} {chain_id}{res_num:4d}    "
        f"{float(xyz[0]):8.3f}{float(xyz[1]):8.3f}{float(xyz[2]):8.3f}  1.00 30.00          {elem:>2s}"
    )


def append_ideal_helix_stub_pdb_lines(
    pdb_lines: Sequence[str],
    *,
    term_type: str,
    n_stub: int,
    hinge_seq: str = "",
    phi_deg: float = -57.0,
    psi_deg: float = -47.0,
) -> tuple[list[str], list[int], dict[str, object]]:
    """Append an ideal (phi=-57, psi=-47) poly-Ala helix stub along the outward solvent exit vector.

    Returns `(out_pdb_lines, redesigned_b_resnums_1based, geom_info)`.
    Chain A + all original Chain B core residues + any GS hinge residues are preserved untouched;
    ONLY the `n_stub` poly-Ala helix residues are listed in `redesigned_b_resnums_1based`.
    """
    import numpy as np

    a_lines: list[str] = []
    b_res_order: list[str] = []
    b_res_lines: dict[str, list[str]] = {}
    b_res_bb: dict[str, dict[str, np.ndarray]] = {}
    a_coords: list[np.ndarray] = []
    b_coords: list[np.ndarray] = []

    for ln in pdb_lines:
        if not ln.startswith("ATOM"):
            continue
        aname = ln[12:16].strip()
        if aname.startswith("H") or (len(ln) >= 78 and ln[76:78].strip() == "H"):
            continue
        ch = ln[21]
        xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=np.float64)
        if ch == "A":
            a_lines.append(ln)
            a_coords.append(xyz)
        elif ch == "B":
            rkey = ln[22:27]
            if rkey not in b_res_lines:
                b_res_order.append(rkey)
                b_res_lines[rkey] = []
                b_res_bb[rkey] = {}
            b_res_lines[rkey].append(ln)
            if aname in ("N", "CA", "C", "O"):
                b_res_bb[rkey][aname] = xyz
            b_coords.append(xyz)

    if not a_coords or not b_res_order:
        raise ValueError("Input complex PDB must contain chains A and B.")

    a_arr = np.vstack(a_coords)
    b_arr = np.vstack(b_coords)
    existing_all = np.vstack([a_arr, b_arr])
    a_cent = a_arr.mean(axis=0)
    b_cent = b_arr.mean(axis=0)

    res1_to_3 = {"A": "ALA", "G": "GLY", "S": "SER"}

    if term_type == "C-term":
        term_bb = b_res_bb[b_res_order[-1]]
        anchor_ca = term_bb["CA"]
        v_a = anchor_ca - a_cent
        v_b = anchor_ca - b_cent
        u_out = v_a / np.linalg.norm(v_a) + v_b / np.linalg.norm(v_b)
        u_out = u_out / np.linalg.norm(u_out)

        hinge_specs: list[tuple[str, float, float]] = []
        for aa in hinge_seq:
            if aa == "G":
                hinge_specs.append(("GLY", -90.0, 120.0))
            elif aa == "S":
                hinge_specs.append(("SER", -70.0, -40.0))
            else:
                hinge_specs.append((res1_to_3.get(aa, "ALA"), phi_deg, psi_deg))
        stub_specs = hinge_specs + [("ALA", phi_deg, psi_deg)] * n_stub

        best_score = -1e9
        best_res_atoms: list[tuple[str, dict[str, np.ndarray]]] = []
        best_meta: dict[str, object] = {}

        for init_psi in range(-180, 180, 15):
            prev_n, prev_ca, prev_c = term_bb["N"], term_bb["CA"], term_bb["C"]
            prev_psi = float(init_psi)
            built: list[tuple[str, dict[str, np.ndarray]]] = []
            for rname, r_phi, r_psi in stub_specs:
                n_pos = _nerf_place(prev_n, prev_ca, prev_c, 1.329, 116.2, prev_psi)
                ca_pos = _nerf_place(prev_ca, prev_c, n_pos, 1.458, 121.7, 180.0)
                c_pos = _nerf_place(prev_c, n_pos, ca_pos, 1.525, 111.2, r_phi)
                o_pos = _nerf_place(n_pos, ca_pos, c_pos, 1.231, 120.8, r_psi + 180.0)
                atoms: dict[str, np.ndarray] = {"N": n_pos, "CA": ca_pos, "C": c_pos, "O": o_pos}
                if rname != "GLY":
                    atoms["CB"] = _place_l_cb(n_pos, ca_pos, c_pos)
                built.append((rname, atoms))
                prev_n, prev_ca, prev_c, prev_psi = n_pos, ca_pos, c_pos, r_psi

            helix_cas = np.array([at["CA"] for _, at in built[len(hinge_specs):]], dtype=np.float64)
            h_vec = helix_cas[-1] - helix_cas[0]
            h_unit = h_vec / np.linalg.norm(h_vec)
            align = float(np.dot(h_unit, u_out))
            # Check clashes against existing atoms for residues >= 2 bonds away from anchor
            check_pts = np.vstack([
                np.array(list(at.values())) for _, at in built[1:]
            ]) if len(built) > 1 else helix_cas
            min_d = float(np.sqrt(((check_pts[:, None, :] - existing_all[None, :, :]) ** 2).sum(-1)).min())
            min_d_a = float(np.sqrt(((check_pts[:, None, :] - a_arr[None, :, :]) ** 2).sum(-1)).min())
            clash_pen = 0.0 if min_d >= 4.0 else -10.0 * (4.0 - min_d)
            sc = align + 0.05 * min(min_d_a, 30.0) + clash_pen
            if sc > best_score:
                best_score = sc
                best_res_atoms = built
                best_meta = {
                    "init_angle_deg": init_psi,
                    "outward_cos": round(align, 4),
                    "min_dist_existing_A": round(min_d, 2),
                    "min_dist_target_A": round(min_d_a, 2),
                }

        # Re-emit Chain A + Chain B core (1..L_core) + hinge + stub (L_core+1..L_total)
        out_lines: list[str] = []
        serial = 0
        for ln in a_lines:
            serial += 1
            out_lines.append(f"ATOM  {serial % 100000:5d}{ln[11:]}")
        for idx, rkey in enumerate(b_res_order, 1):
            for ln in b_res_lines[rkey]:
                serial += 1
                out_lines.append(f"ATOM  {serial % 100000:5d}{ln[11:21]}B{idx:4d} {ln[27:]}")
        l_core = len(b_res_order)
        for offset, (rname, atoms) in enumerate(best_res_atoms, 1):
            rnum = l_core + offset
            for aname in ("N", "CA", "C", "O", "CB"):
                if aname in atoms:
                    serial += 1
                    out_lines.append(_format_pdb_atom(serial, aname, rname, "B", rnum, atoms[aname]))
        out_lines.append("END")
        stub_start = l_core + len(hinge_specs) + 1
        red_resnums = list(range(stub_start, stub_start + n_stub))
        return out_lines, red_resnums, best_meta

    if term_type == "N-term":
        if hinge_seq:
            raise ValueError("N-term hydrophilic-helix stub expects hinge_seq='' (native K1-S2 acts as hinge).")
        term_bb = b_res_bb[b_res_order[0]]
        anchor_ca = term_bb["CA"]
        v_a = anchor_ca - a_cent
        v_b = anchor_ca - b_cent
        u_out = v_a / np.linalg.norm(v_a) + v_b / np.linalg.norm(v_b)
        u_out = u_out / np.linalg.norm(u_out)

        best_score = -1e9
        best_res_atoms = []
        best_meta = {}

        for init_phi in range(-180, 180, 15):
            # Grow backward from residue 1 using dihedral symmetry: dihedral(A,B,C,D) == dihedral(D,C,B,A)
            next_c, next_ca, next_n = term_bb["C"], term_bb["CA"], term_bb["N"]
            next_phi = float(init_phi)
            rev_built: list[tuple[str, dict[str, np.ndarray]]] = []
            for _ in range(n_stub):
                c_pos = _nerf_place(next_c, next_ca, next_n, 1.329, 121.7, next_phi)
                ca_pos = _nerf_place(next_ca, next_n, c_pos, 1.525, 116.2, 180.0)
                o_pos = _nerf_place(next_ca, next_n, c_pos, 1.231, 123.0, 0.0)
                n_pos = _nerf_place(next_n, c_pos, ca_pos, 1.458, 111.2, psi_deg)
                cb_pos = _place_l_cb(n_pos, ca_pos, c_pos)
                rev_built.append(("ALA", {"N": n_pos, "CA": ca_pos, "C": c_pos, "O": o_pos, "CB": cb_pos}))
                next_c, next_ca, next_n, next_phi = c_pos, ca_pos, n_pos, phi_deg

            built = list(reversed(rev_built))
            helix_cas = np.array([at["CA"] for _, at in built], dtype=np.float64)
            # Vector from junction (last stub residue) outward to N-tip (first stub residue)
            h_vec = helix_cas[0] - helix_cas[-1]
            h_unit = h_vec / np.linalg.norm(h_vec)
            align = float(np.dot(h_unit, u_out))
            check_pts = np.vstack([
                np.array(list(at.values())) for _, at in built[:-1]
            ]) if len(built) > 1 else helix_cas
            min_d = float(np.sqrt(((check_pts[:, None, :] - existing_all[None, :, :]) ** 2).sum(-1)).min())
            min_d_a = float(np.sqrt(((check_pts[:, None, :] - a_arr[None, :, :]) ** 2).sum(-1)).min())
            clash_pen = 0.0 if min_d >= 4.0 else -10.0 * (4.0 - min_d)
            sc = align + 0.05 * min(min_d_a, 30.0) + clash_pen
            if sc > best_score:
                best_score = sc
                best_res_atoms = built
                best_meta = {
                    "init_angle_deg": init_phi,
                    "outward_cos": round(align, 4),
                    "min_dist_existing_A": round(min_d, 2),
                    "min_dist_target_A": round(min_d_a, 2),
                }

        # Re-emit Chain A + stub (B:1..n_stub) + Chain B core (B:n_stub+1..n_stub+L_core)
        out_lines = []
        serial = 0
        for ln in a_lines:
            serial += 1
            out_lines.append(f"ATOM  {serial % 100000:5d}{ln[11:]}")
        for rnum, (rname, atoms) in enumerate(best_res_atoms, 1):
            for aname in ("N", "CA", "C", "O", "CB"):
                if aname in atoms:
                    serial += 1
                    out_lines.append(_format_pdb_atom(serial, aname, rname, "B", rnum, atoms[aname]))
        for idx, rkey in enumerate(b_res_order, n_stub + 1):
            for ln in b_res_lines[rkey]:
                serial += 1
                out_lines.append(f"ATOM  {serial % 100000:5d}{ln[11:21]}B{idx:4d} {ln[27:]}")
        out_lines.append("END")
        red_resnums = list(range(1, n_stub + 1))
        return out_lines, red_resnums, best_meta

    raise ValueError(f"Unknown term_type={term_type!r}")


# ==============================================================================
# TSV / File I/O helpers
# ==============================================================================
def read_tsv(path: Path) -> list[dict[str, str]]:
    """Read tab-separated file into list of dicts (returns [] if missing or empty)."""
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def write_tsv(path: Path, rows: Sequence[dict[str, object]], cols: Sequence[str]) -> None:
    """Write typed dictionaries deterministically to TSV with 4-decimal float formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)

    def _fmt(val: object) -> str:
        if val is None or val == "":
            return ""
        if isinstance(val, float):
            return "" if val != val else f"{val:.4f}"
        return str(val)

    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=list(cols), delimiter="\t", extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _fmt(row.get(k, "")) for k in cols})


_FALLBACK_UNTAGGED_ARM2: dict[str, tuple[float, int]] = {
    "BB01-A": (0.4051, 1),
    "s14_binder_20_s14": (0.4051, 1),
    "BB02-A": (0.8947, 5),
    "s15_binder_22_s7": (0.8947, 5),
    "BB23-A": (0.9625, 5),
    "arm2_shard5_binder_10_s9": (0.9625, 5),
    "BB23-B": (0.9058, 5),
    "arm2_shard5_binder_10_sol3": (0.9058, 5),
    "BB23-C": (0.8673, 4),
    "arm2_shard5_binder_10_sol8": (0.8673, 4),
    "BB24-A": (0.9439, 5),
    "arm2_shard4_binder_6_sol8": (0.9439, 5),
    "BB24-B": (0.9248, 5),
    "arm2_shard4_binder_6_sol4": (0.9248, 5),
}


def _load_untagged_baselines(repo_root: Path) -> dict[str, tuple[float, int]]:
    """Load untagged (arm2_n624_buried, arm2_n_c45) keyed by both pick name and design_id."""
    out: dict[str, tuple[float, int]] = dict(_FALLBACK_UNTAGGED_ARM2)
    sources = [
        repo_root / "results" / "N624_v2_sprint" / "ctld_competition.tsv",
        repo_root / "results" / "N624_v2_soluble" / "ctld_comp_soluble.tsv",
        repo_root / "results" / "N624_v4_big" / "master_v4.tsv",
        repo_root / "results" / "N624_v4_rfd4raw" / "master_v4.tsv",
    ]
    for src in sources:
        for r in read_tsv(src):
            key = r.get("design_id") or r.get("name") or ""
            bur_s = r.get("arm2_n624_buried", "")
            nc_s = r.get("arm2_n_c45", "")
            if key and bur_s != "" and nc_s != "":
                out[key] = (float(bur_s), int(float(nc_s)))
    return out


def _resolve_untagged_relaxed_pdb(pick_row: dict[str, str]) -> Path:
    """Locate untagged tmol-relaxed Sushi4 complex PDB on server for a pick row."""
    batch = pick_row["batch"]
    did = pick_row["design_id"]
    root = RELAXED_ROOTS.get(batch)
    if not root:
        raise KeyError(f"Unknown batch {batch!r} for pick {pick_row['name']}")
    p = Path(root) / f"{did}.pdb"
    if not p.exists():
        raise FileNotFoundError(f"Missing untagged relaxed PDB: {p}")
    return p


def _write_af3_jsons_for_constructs(
    run: Path,
    constructs: Sequence[dict[str, object]],
    msa_json: Path,
    prefix: str = "",
) -> tuple[Path, Path, Path]:
    """Write Sushi4 (63 aa), monomer, and arm2 (215 aa) AF3 JSONs for a batch of constructs."""
    if str(THIS_DIR) not in sys.path:
        sys.path.insert(0, str(THIS_DIR))
    import n624_v4 as v4

    s4_in = run / f"{prefix}af3_s4_in"
    mono_in = run / f"{prefix}af3_mono_in"
    arm2_in = run / f"{prefix}af3_arm2_in"
    for d in (s4_in, mono_in, arm2_in):
        d.mkdir(parents=True, exist_ok=True)

    s4_seq, s4_msa = v4._crop_target_from_msa(str(msa_json), S4_LO, S4_HI)
    arm2_seq, arm2_msa = v4._crop_target_from_msa(str(msa_json), ARM2_LO, ARM2_HI)
    assert len(s4_seq) == 63 and s4_seq[47:53] == "CTTNGT", "Invalid Sushi4 sequence crop"
    assert len(arm2_seq) == 215, "Invalid arm2 sequence crop"

    for c in constructs:
        cid = str(c["construct_id"])
        bseq = str(c["tagged_sequence"])
        b_prot = {
            "protein": {
                "id": "B",
                "sequence": bseq,
                "unpairedMsa": f">query\n{bseq}\n",
                "pairedMsa": "",
                "templates": [],
            }
        }
        s4_obj = {
            "name": cid,
            "modelSeeds": [1],
            "dialect": "alphafold3",
            "version": 2,
            "sequences": [
                {"protein": {"id": "A", "sequence": s4_seq, "unpairedMsa": s4_msa, "pairedMsa": "", "templates": []}},
                b_prot,
            ],
        }
        mono_obj = {
            "name": cid,
            "modelSeeds": [1],
            "dialect": "alphafold3",
            "version": 2,
            "sequences": [b_prot],
        }
        arm2_obj = {
            "name": cid,
            "modelSeeds": [1],
            "dialect": "alphafold3",
            "version": 2,
            "sequences": [
                {
                    "protein": {
                        "id": "A",
                        "sequence": arm2_seq,
                        "unpairedMsa": arm2_msa,
                        "pairedMsa": "",
                        "templates": [],
                    }
                },
                b_prot,
            ],
        }
        (s4_in / f"{cid}.json").write_text(json.dumps(s4_obj))
        (mono_in / f"{cid}.json").write_text(json.dumps(mono_obj))
        (arm2_in / f"{cid}.json").write_text(json.dumps(arm2_obj))
    return s4_in, mono_in, arm2_in


# ==============================================================================
# Stage 1: prep (stage1 primary N_his and C_his constructs + AF3 JSONs)
# ==============================================================================
def stage_prep(args: argparse.Namespace) -> None:
    """Prepare primary N_his and C_his constructs and AF3 inputs for Sushi4, monomer, and arm2."""
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    picks_all = {r["name"]: r for r in read_tsv(Path(args.picks_tsv))}
    if args.picks:
        names = [x.strip() for x in args.picks.split(",") if x.strip()]
    elif args.keep_list and Path(args.keep_list).exists():
        names = [
            ln.strip()
            for ln in Path(args.keep_list).read_text().splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
    else:
        names = sorted(picks_all)

    baselines = _load_untagged_baselines(REPO_ROOT)
    constructs: list[dict[str, object]] = []
    for nm in names:
        if nm not in picks_all:
            raise KeyError(f"Pick {nm!r} not found in {args.picks_tsv}")
        p = picks_all[nm]
        did = p["design_id"]
        seq = p["sequence"].strip()
        is_rfd4 = int(nm.startswith("RFD4-") or did.startswith("rfd4raw_"))
        rel_pdb = _resolve_untagged_relaxed_pdb(p)
        arm2_bur, arm2_nc45 = baselines.get(did) or baselines.get(nm) or (0.0, 0)

        specs = build_primary_construct_specs(seq)
        for label, (t_seq, c0, c1) in specs.items():
            viol = validate_tagged_sequence(seq, t_seq, c0, c1, is_rfd4=bool(is_rfd4))
            if viol:
                raise ValueError(f"Construct {nm}_{label} failed sequence check: {viol}")
            term_type = "N-term" if label.startswith("N_") else "C-term"
            cid = f"{nm.lower()}_{label.lower()}"
            constructs.append({
                "construct_id": cid,
                "pick_name": nm,
                "design_id": did,
                "source_backbone": p["source_backbone"],
                "backbone_code": p["backbone_code"],
                "batch": p["batch"],
                "stage_tier": "primary",
                "term_type": term_type,
                "variant_label": label,
                "is_rfd4": is_rfd4,
                "core_len": len(seq),
                "tagged_len": len(t_seq),
                "core_start_0": c0,
                "core_end_0": c1,
                "parent_sequence": seq,
                "tagged_sequence": t_seq,
                "untagged_relaxed_pdb": str(rel_pdb),
                "untagged_s4_iptm": float(p["iptm"]),
                "untagged_s4_ipsae": float(p["ipsae"]),
                "untagged_arm2_buried": arm2_bur,
                "untagged_arm2_nc45": arm2_nc45,
            })

    write_tsv(run / "constructs.tsv", constructs, CONSTRUCT_COLS)
    _write_af3_jsons_for_constructs(run, constructs, Path(args.msa_json), prefix="")
    if getattr(args, "seed_run", ""):
        _seed_cached_outputs(run, Path(args.seed_run), [str(c["construct_id"]) for c in constructs])
    LOG.info(
        "prep complete: %d picks -> %d primary tagged constructs (%d AF3 jobs across s4/mono/arm2)",
        len(names), len(constructs), 3 * len(constructs),
    )


def _seed_cached_outputs(run: Path, seed_run: Path, cids: Sequence[str]) -> None:
    """Copy sequence-verified AF3 and tmol outputs from an earlier dryrun into `run` to avoid GPU recompute."""
    if not seed_run.exists() or seed_run.resolve() == run.resolve():
        return
    seeded_af3 = 0
    for in_d, out_d in (
        ("af3_s4_in", "af3_s4_out"),
        ("af3_mono_in", "af3_mono_out"),
        ("af3_arm2_in", "af3_arm2_out"),
    ):
        for cid in cids:
            j_new = run / in_d / f"{cid}.json"
            j_old = seed_run / in_d / f"{cid}.json"
            src_out = seed_run / out_d / cid
            dst_out = run / out_d / cid
            if not (j_new.exists() and j_old.exists() and (src_out / f"{cid}_summary_confidences.json").exists()):
                continue
            if dst_out.exists():
                continue
            if json.loads(j_new.read_text()).get("sequences") == json.loads(j_old.read_text()).get("sequences"):
                dst_out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src_out, dst_out)
                seeded_af3 += 1

    # Also seed tmol FastRelax PDB + energy row if Sushi4 input matched
    seed_tmol = {r["design_id"]: r for r in read_tsv(seed_run / "tmol_relaxed.tsv")}
    cur_tmol = {r["design_id"]: r for r in read_tsv(run / "tmol_relaxed.tsv")}
    seeded_rel = 0
    for cid in cids:
        j_new = run / "af3_s4_in" / f"{cid}.json"
        j_old = seed_run / "af3_s4_in" / f"{cid}.json"
        src_pdb = seed_run / "relaxed" / f"{cid}.pdb"
        dst_pdb = run / "relaxed" / f"{cid}.pdb"
        if (
            j_new.exists()
            and j_old.exists()
            and src_pdb.exists()
            and not dst_pdb.exists()
            and cid in seed_tmol
            and not seed_tmol[cid].get("relax_error")
            and json.loads(j_new.read_text()).get("sequences") == json.loads(j_old.read_text()).get("sequences")
        ):
            dst_pdb.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_pdb, dst_pdb)
            cur_tmol[cid] = seed_tmol[cid]
            seeded_rel += 1
    if seeded_rel > 0:
        write_tsv(
            run / "tmol_relaxed.tsv",
            list(cur_tmol.values()),
            ["design_id", "E_n624_10A", "binder_intra_fa_per_res", "relax_error"],
        )
    if seeded_af3 or seeded_rel:
        LOG.info("seeded %d AF3 dirs and %d relaxed PDBs from %s", seeded_af3, seeded_rel, seed_run)


# ==============================================================================
# Stage 3: score (tmol FastRelax + core slicing + 4-model intact clash + arm2 + mono)
# ==============================================================================
def _split_core_and_tag_atoms(bnd, c0: int, c1: int):
    """Split a biotite binder AtomArray into (core_atoms, tag_atoms) using 0-based residue slice [c0, c1)."""
    import biotite.structure as bs
    import numpy as np

    starts = bs.get_residue_starts(bnd, add_exclusive_stop=True)
    n_res = len(starts) - 1
    if c1 > n_res:
        raise ValueError(f"core_end_0={c1} > binder residue count {n_res}")
    core_mask = np.zeros(len(bnd), dtype=bool)
    for r_idx in range(c0, c1):
        core_mask[starts[r_idx] : starts[r_idx + 1]] = True
    return bnd[core_mask].copy(), bnd[~core_mask].copy()


def _load_full_intact_enzyme_coords(full_cif: Path):
    """Load all heavy-atom coordinates of intact 994-aa Factor C + its 63 Sushi4 C-alpha coordinates."""
    import biotite.structure as bs
    import biotite.structure.io as bsio
    import numpy as np

    if str(THIS_DIR) not in sys.path:
        sys.path.insert(0, str(THIS_DIR))
    import n624_v2 as v2

    arr = bsio.load_structure(str(full_cif))
    if isinstance(arr, bs.AtomArrayStack):
        arr = arr[0]
    arr = arr[(arr.element != "H") & ~arr.hetero]
    arr = arr[arr.chain_id == arr.chain_id[0]]
    starts = bs.get_residue_starts(arr, add_exclusive_stop=True)
    res_slices = [(s0, s1) for s0, s1 in zip(starts[:-1], starts[1:]) if arr.res_name[s0] in v2.AA3_TO_1]
    assert len(res_slices) == 994, f"Expected 994 mature Factor C residues, got {len(res_slices)}"
    s4_idx0 = S4_LO - 26
    s4_ca = np.asarray(
        [arr.coord[s0:s1][arr.atom_name[s0:s1] == "CA"][0] for s0, s1 in res_slices[s4_idx0 : s4_idx0 + 63]],
        dtype=np.float64,
    )
    all_hv = np.asarray(arr.coord, dtype=np.float64)
    return s4_ca, all_hv


def _score_construct_batch(
    run: Path,
    constructs: Sequence[dict[str, str]],
    full_cif: Path,
    min_buried: float,
    workers: int,
    prefix: str = "",
) -> list[dict[str, object]]:
    """Run tmol FastRelax on Sushi4 complexes and evaluate all 3 AF3 oracles + intact Factor C gates."""
    import biotite.structure as bs
    import biotite.structure.io as bsio
    import numpy as np

    if str(THIS_DIR) not in sys.path:
        sys.path.insert(0, str(THIS_DIR))
    import backbone_checks as bc
    import filter1b as f1b
    import n624_v2 as v2
    import n624_v4 as v4

    s4_out = run / f"{prefix}af3_s4_out"
    mono_out = run / f"{prefix}af3_mono_out"
    arm2_out = run / f"{prefix}af3_arm2_out"
    rel_dir = run / f"{prefix}relaxed"
    rel_dir.mkdir(parents=True, exist_ok=True)

    tmol_tsv = run / f"{prefix}tmol_relaxed.tsv"
    tmol_map = {r["design_id"]: r for r in read_tsv(tmol_tsv)}
    todo: list[tuple[str, str]] = []
    for c in constructs:
        cid = c["construct_id"]
        cif = s4_out / cid / f"{cid}_model.cif"
        if cif.exists() and (
            not (rel_dir / f"{cid}.pdb").exists()
            or cid not in tmol_map
            or tmol_map[cid].get("relax_error")
        ):
            todo.append((cid, str(cif)))

    if todo:
        chunks = [todo[i : i + 4] for i in range(0, len(todo), 4)]
        LOG.info("[%sscore] relaxing %d Sushi4 complexes across %d worker chunks", prefix, len(todo), len(chunks))
        with ProcessPoolExecutor(max_workers=min(workers, len(chunks))) as ex:
            for part in ex.map(v4._relax_chunk_s4, [(ch, str(rel_dir)) for ch in chunks]):
                for r in part:
                    tmol_map[r["design_id"]] = r
        write_tsv(tmol_tsv, list(tmol_map.values()), ["design_id", "E_n624_10A", "binder_intra_fa_per_res", "relax_error"])

    refs = v2.load_intact_refs()
    full_s4_ca, full_all_hv = _load_full_intact_enzyme_coords(full_cif)
    untag_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for c in constructs:
        up = c["untagged_relaxed_pdb"]
        if up not in untag_cache:
            ut, ub = v4._load_ab_uniprot(Path(up), S4_LO)
            untag_cache[up] = (
                ut.coord[(ut.res_id >= S4_LO) & (ut.res_id <= S4_HI) & (ut.atom_name == "CA")],
                ub.coord[ub.atom_name == "CA"],
            )

    scored_rows: list[dict[str, object]] = []
    n_s4_tgt = S4_HI - S4_LO + 1
    n_arm2_tgt = ARM2_HI - ARM2_LO + 1

    for idx, c in enumerate(constructs, 1):
        cid = c["construct_id"]
        c0, c1 = int(c["core_start_0"]), int(c["core_end_0"])
        u_s4_iptm = float(c["untagged_s4_iptm"])
        u_s4_ipsae = float(c["untagged_s4_ipsae"])
        u_arm2_bur = float(c["untagged_arm2_buried"])
        ut_s4_ca, ub_core_ca = untag_cache[c["untagged_relaxed_pdb"]]

        sj_s4_p = s4_out / cid / f"{cid}_summary_confidences.json"
        cj_s4_p = s4_out / cid / f"{cid}_confidences.json"
        cif_s4_p = s4_out / cid / f"{cid}_model.cif"
        rel_pdb = rel_dir / f"{cid}.pdb"
        tm = tmol_map.get(cid, {})

        if not (sj_s4_p.exists() and cj_s4_p.exists() and cif_s4_p.exists() and rel_pdb.exists()) or tm.get("relax_error"):
            scored_rows.append({
                **c,
                "status": tm.get("relax_error") or "s4_or_relax_missing",
                "construct_pass": 0,
                "composite_score": -999.0,
            })
            continue

        sj_s4 = json.loads(sj_s4_p.read_text())
        cj_s4 = json.loads(cj_s4_p.read_text())
        pae_s4 = np.asarray(cj_s4["pae"], dtype=np.float64)
        s4_ipsae_min, _ = v2.ipsae_pair(pae_s4, n_s4_tgt)
        s4_iptm = float(sj_s4["iptm"])
        s4_ptm = float(sj_s4["ptm"])
        s4_bptm = float(sj_s4["chain_ptm"][1])
        m_pae = sj_s4["chain_pair_pae_min"]
        s4_min_ipae = float(min(m_pae[0][1], m_pae[1][0]))

        # Unrelaxed & relaxed core C-alpha RMSD to untagged relaxed binder
        rt_un, rb_un = v4._load_ab_uniprot(cif_s4_p, S4_LO)
        rb_un_core, _ = _split_core_and_tag_atoms(rb_un, c0, c1)
        R_u, pc_u, qc_u = v2.kabsch(rt_un.coord[rt_un.atom_name == "CA"], ut_s4_ca)
        core_rmsd_unrel = v2.rmsd_no_fit((rb_un_core.coord[rb_un_core.atom_name == "CA"] - pc_u) @ R_u + qc_u, ub_core_ca)

        # Core atom pLDDT on S4 complex
        atom_pl_s4 = np.asarray(cj_s4["atom_plddts"], dtype=np.float64)
        atom_ch_s4 = np.asarray(cj_s4["atom_chain_ids"])
        b_pl_s4 = atom_pl_s4[atom_ch_s4 == "B"]
        b_un_starts = bs.get_residue_starts(rb_un, add_exclusive_stop=True)
        s4_plddt_full = float(b_pl_s4.mean())
        s4_plddt_core = float(b_pl_s4[b_un_starts[c0] : b_un_starts[c1]].mean()) if len(b_pl_s4) == len(rb_un) else s4_plddt_full

        # Relaxed Sushi4 structure metrics
        xt, xb = v4._load_ab_uniprot(rel_pdb, S4_LO)
        xb_core, xb_tag = _split_core_and_tag_atoms(xb, c0, c1)
        xt_s4_ca = xt.coord[xt.atom_name == "CA"]
        R_x, pc_x, qc_x = v2.kabsch(xt_s4_ca, ut_s4_ca)
        core_rmsd_rel = v2.rmsd_no_fit((xb_core.coord[xb_core.atom_name == "CA"] - pc_x) @ R_x + qc_x, ub_core_ca)

        chk = bc.one(str(rel_pdb))
        s_alone = f1b.sasa_atoms(xt)
        s_cx = f1b.sasa_atoms(bs.concatenate([xt, xb]))
        sc_mask = f1b.sidechain_mask(xt) & (xt.res_id == SITE)
        bur_624 = f1b.buried_fraction(float(s_alone[sc_mask].sum()), float(s_cx[: len(xt)][sc_mask].sum()))
        core_n_c45 = v4._count_n624_contacts(xt, xb_core)
        tag_n_c45 = v4._count_n624_contacts(xt, xb_tag) if len(xb_tag) > 0 else 0

        # Core fold proxies (using core binder so flexible His6 tail does not inflate radius of gyration)
        core_prox = v4._backbone_fold_proxies(xb_core)
        e_n624 = float(tm["E_n624_10A"])
        intra = float(tm["binder_intra_fa_per_res"])
        fold_ok = int(
            chk["bond_ok"] and chk["chiral_ok"] and chk["clash_ok"] and chk["sse_ok"]
            and core_prox["rg_ratio"] <= 1.5 and intra < 0.0
        )

        # Full-chain AND tag-only 4-model intact Factor C clashes
        cl_full = v2.eval_intact_clashes(xt_s4_ca, xb.coord, xb.coord[xb.atom_name == "CA"], refs)
        core_ref_tags = [t for t in ("af3_full", "af3_ctld", "boltz_ctld", "af3_s4s5") if f"{t}_ca38" in cl_full]
        if len(xb_tag) > 0:
            cl_tag = v2.eval_intact_clashes(xt_s4_ca, xb_tag.coord, xb_tag.coord[xb_tag.atom_name == "CA"], refs)
            tag_hv25 = max(int(cl_tag[f"{t}_hv25"]) for t in core_ref_tags)
            tag_ca38 = max(int(cl_tag[f"{t}_ca38"]) for t in core_ref_tags)
            R_f, pc_f, qc_f = v2.kabsch(xt_s4_ca, full_s4_ca)
            tag_on_full = (xb_tag.coord - pc_f) @ R_f + qc_f
            tag_min_dist_intact = float(
                np.sqrt(((tag_on_full[:, None, :] - full_all_hv[None, :, :]) ** 2).sum(-1)).min()
            )
        else:
            tag_hv25, tag_ca38, tag_min_dist_intact = 0, 0, 20.0

        # Oracle 2: Monomer AF3 (core-sliced pLDDT & core-sliced RMSD to untagged relaxed core)
        cj_m_p = mono_out / cid / f"{cid}_confidences.json"
        cif_m_p = mono_out / cid / f"{cid}_model.cif"
        if cj_m_p.exists() and cif_m_p.exists():
            cj_m = json.loads(cj_m_p.read_text())
            pl_m = np.asarray(cj_m["atom_plddts"], dtype=np.float64)
            mc = bsio.load_structure(str(cif_m_p))
            if isinstance(mc, bs.AtomArrayStack):
                mc = mc[0]
            mc = mc[(mc.element != "H") & (mc.chain_id == "B")]
            m_starts = bs.get_residue_starts(mc, add_exclusive_stop=True)
            full_mono_pl = float(pl_m.mean())
            core_mono_pl = float(pl_m[m_starts[c0] : m_starts[c1]].mean()) if len(pl_m) == len(mc) else full_mono_pl
            mc_core, _ = _split_core_and_tag_atoms(mc, c0, c1)
            mc_core_ca = mc_core.coord[mc_core.atom_name == "CA"]
            R_m, pc_m, qc_m = v2.kabsch(mc_core_ca, ub_core_ca)
            core_mono_rmsd = v2.rmsd_no_fit((mc_core_ca - pc_m) @ R_m + qc_m, ub_core_ca)
        else:
            full_mono_pl, core_mono_pl, core_mono_rmsd = 0.0, 0.0, 99.9

        # Oracle 3: arm2 (436-650 CTLD + Sushi4) competition AF3
        sj_a_p = arm2_out / cid / f"{cid}_summary_confidences.json"
        cj_a_p = arm2_out / cid / f"{cid}_confidences.json"
        cif_a_p = arm2_out / cid / f"{cid}_model.cif"
        if sj_a_p.exists() and cj_a_p.exists() and cif_a_p.exists():
            sj_a = json.loads(sj_a_p.read_text())
            cj_a = json.loads(cj_a_p.read_text())
            pae_a = np.asarray(cj_a["pae"], dtype=np.float64)
            arm2_ipsae_min, _ = v2.ipsae_pair(pae_a, n_arm2_tgt)
            arm2_iptm = float(sj_a["iptm"])
            at, ab = v4._load_ab_uniprot(cif_a_p, ARM2_LO)
            ab_core, ab_tag = _split_core_and_tag_atoms(ab, c0, c1)
            arm2_core_nc45 = v4._count_n624_contacts(at, ab_core)
            arm2_tag_nc45 = v4._count_n624_contacts(at, ab_tag) if len(ab_tag) > 0 else 0
            sa_alone = f1b.sasa_atoms(at)
            sa_cx = f1b.sasa_atoms(bs.concatenate([at, ab]))
            sa_sc = f1b.sidechain_mask(at) & (at.res_id == SITE)
            arm2_bur = f1b.buried_fraction(float(sa_alone[sa_sc].sum()), float(sa_cx[: len(at)][sa_sc].sum()))
            arm2_reg = v4._docked_region(at, ab)
        else:
            arm2_iptm, arm2_ipsae_min, arm2_core_nc45, arm2_tag_nc45, arm2_bur, arm2_reg = 0.0, 0.0, 0, 0, 0.0, "missing"

        gates = evaluate_construct_gates(
            pick_name=c["pick_name"],
            fold_proxies_ok=fold_ok,
            core_n_c45=core_n_c45,
            tag_n_c45=tag_n_c45,
            n624_buried_frac=bur_624,
            e_n624_10a=e_n624,
            intact_clash_ok=int(cl_full["intact_clash_ok"]),
            tag_intact_hv25=tag_hv25,
            tag_intact_ca38=tag_ca38,
            core_rmsd_to_untagged=core_rmsd_rel,
            s4_iptm=s4_iptm,
            untagged_s4_iptm=u_s4_iptm,
            core_mono_plddt=core_mono_pl,
            core_mono_rmsd=core_mono_rmsd,
            arm2_core_n_c45=arm2_core_nc45,
            arm2_tag_n_c45=arm2_tag_nc45,
            arm2_n624_buried=arm2_bur,
            min_buried=min_buried,
        )
        comp_score = compute_composite_score(
            arm2_bur_tag=arm2_bur,
            arm2_bur_untag=u_arm2_bur,
            s4_ipsae_tag=s4_ipsae_min,
            s4_ipsae_untag=u_s4_ipsae,
            core_ca_rmsd=core_rmsd_rel,
            tag_min_dist_intact_a=tag_min_dist_intact,
        )

        row: dict[str, object] = {
            **c,
            "status": "ok",
            "s4_ptm": s4_ptm,
            "s4_iptm": s4_iptm,
            "s4_binder_ptm": s4_bptm,
            "s4_min_ipae": s4_min_ipae,
            "s4_plddt_full": s4_plddt_full,
            "s4_plddt_core": s4_plddt_core,
            "s4_ipsae_min": s4_ipsae_min,
            "delta_s4_iptm": s4_iptm - u_s4_iptm,
            "delta_s4_ipsae": s4_ipsae_min - u_s4_ipsae,
            "core_rmsd_unrelaxed": core_rmsd_unrel,
            "core_rmsd_to_untagged": core_rmsd_rel,
            "core_n_c45": core_n_c45,
            "tag_n_c45": tag_n_c45,
            "n624_buried_frac": bur_624,
            "E_n624_10A": e_n624,
            "binder_intra_fa_per_res": intra,
            "fold_proxies_ok": fold_ok,
            "intact_clash_ok": int(cl_full["intact_clash_ok"]),
            "tag_intact_hv25": tag_hv25,
            "tag_intact_ca38": tag_ca38,
            "tag_min_dist_intact_A": tag_min_dist_intact,
            "full_mono_plddt": full_mono_pl,
            "core_mono_plddt": core_mono_pl,
            "core_mono_rmsd": core_mono_rmsd,
            "arm2_iptm": arm2_iptm,
            "arm2_ipsae_min": arm2_ipsae_min,
            "arm2_core_n_c45": arm2_core_nc45,
            "arm2_tag_n_c45": arm2_tag_nc45,
            "arm2_n624_buried": arm2_bur,
            "delta_arm2_buried": arm2_bur - u_arm2_bur,
            "arm2_docked_region": arm2_reg,
            **gates,
            "composite_score": comp_score,
        }
        scored_rows.append(row)
        LOG.info(
            "[%sscore] %d/%d %s pass=%d score=%.3f s4_iptm=%.3f core_rmsd=%.2fA arm2_bur=%.3f tag_d=%.1fA",
            prefix, idx, len(constructs), cid, gates["construct_pass"], comp_score,
            s4_iptm, core_rmsd_rel, arm2_bur, tag_min_dist_intact,
        )
    return scored_rows


def _build_pick_summary_rows(
    scored_primary: Sequence[dict[str, object]],
    scored_rescue: Sequence[dict[str, object]],
    ctl_scored: dict[str, dict[str, object]],
    controls_map: dict[str, dict[str, str]],
) -> list[dict[str, object]]:
    """Aggregate primary + optional rescue + matched `-ctl` results into one decision row per pick."""
    by_pick: dict[str, list[dict[str, object]]] = {}
    for r in scored_primary:
        by_pick.setdefault(str(r["pick_name"]), []).append(r)
    rescue_by_pick: dict[str, list[dict[str, object]]] = {}
    for r in scored_rescue:
        rescue_by_pick.setdefault(str(r["pick_name"]), []).append(r)

    summary: list[dict[str, object]] = []
    for nm, prim in by_pick.items():
        n_row = next(r for r in prim if str(r["variant_label"]) == "N_his")
        c_row = next(r for r in prim if str(r["variant_label"]) == "C_his")
        n_pass = int(n_row.get("construct_pass") or 0)
        c_pass = int(c_row.get("construct_pass") or 0)
        resc_list = rescue_by_pick.get(nm, [])
        rescue_triggered = int(n_pass == 0 and c_pass == 0)

        pool = list(prim) + resc_list if rescue_triggered and resc_list else list(prim)
        win = choose_winning_construct(pool)
        win_seq = str(win["tagged_sequence"])
        win_c0, win_c1 = int(win["core_start_0"]), int(win["core_end_0"])
        prefix_str = win_seq[:win_c0]
        suffix_str = win_seq[win_c1:]

        ctl_name = f"{nm}-ctl"
        ctl_base = controls_map.get(ctl_name, {}).get("sequence", "")
        if ctl_base:
            if str(win["term_type"]) == "N-term":
                ctl_win_seq = prefix_str + ctl_base + suffix_str
            else:
                ctl_lead = "" if ctl_base.startswith("M") else "M"
                ctl_win_seq = ctl_lead + ctl_base + suffix_str
        else:
            ctl_win_seq = ""
        ctl_m = ctl_scored.get(nm, {})

        summary.append({
            "name": nm,
            "design_id": n_row["design_id"],
            "source_backbone": n_row["source_backbone"],
            "backbone_code": n_row["backbone_code"],
            "core_len": n_row["core_len"],
            "starts_with_M": int(str(n_row["parent_sequence"]).startswith("M")),
            "untagged_s4_iptm": n_row["untagged_s4_iptm"],
            "untagged_s4_ipsae": n_row["untagged_s4_ipsae"],
            "untagged_arm2_buried": n_row["untagged_arm2_buried"],
            "N_construct_id": n_row["construct_id"],
            "N_s4_iptm": n_row.get("s4_iptm", ""),
            "N_s4_ipsae": n_row.get("s4_ipsae_min", ""),
            "N_core_rmsd": n_row.get("core_rmsd_to_untagged", ""),
            "N_n624_buried": n_row.get("n624_buried_frac", ""),
            "N_E_n624": n_row.get("E_n624_10A", ""),
            "N_tag_nc45": n_row.get("tag_n_c45", ""),
            "N_tag_hv25": n_row.get("tag_intact_hv25", ""),
            "N_tag_ca38": n_row.get("tag_intact_ca38", ""),
            "N_tag_min_dist_intact_A": n_row.get("tag_min_dist_intact_A", ""),
            "N_core_mono_plddt": n_row.get("core_mono_plddt", ""),
            "N_core_mono_rmsd": n_row.get("core_mono_rmsd", ""),
            "N_arm2_iptm": n_row.get("arm2_iptm", ""),
            "N_arm2_core_nc45": n_row.get("arm2_core_n_c45", ""),
            "N_arm2_buried": n_row.get("arm2_n624_buried", ""),
            "N_pass": n_pass,
            "N_score": n_row.get("composite_score", ""),
            "C_construct_id": c_row["construct_id"],
            "C_s4_iptm": c_row.get("s4_iptm", ""),
            "C_s4_ipsae": c_row.get("s4_ipsae_min", ""),
            "C_core_rmsd": c_row.get("core_rmsd_to_untagged", ""),
            "C_n624_buried": c_row.get("n624_buried_frac", ""),
            "C_E_n624": c_row.get("E_n624_10A", ""),
            "C_tag_nc45": c_row.get("tag_n_c45", ""),
            "C_tag_hv25": c_row.get("tag_intact_hv25", ""),
            "C_tag_ca38": c_row.get("tag_intact_ca38", ""),
            "C_tag_min_dist_intact_A": c_row.get("tag_min_dist_intact_A", ""),
            "C_core_mono_plddt": c_row.get("core_mono_plddt", ""),
            "C_core_mono_rmsd": c_row.get("core_mono_rmsd", ""),
            "C_arm2_iptm": c_row.get("arm2_iptm", ""),
            "C_arm2_core_nc45": c_row.get("arm2_core_n_c45", ""),
            "C_arm2_buried": c_row.get("arm2_n624_buried", ""),
            "C_pass": c_pass,
            "C_score": c_row.get("composite_score", ""),
            "rescue_triggered": rescue_triggered,
            "winner_term": win["term_type"],
            "winner_variant": win["variant_label"],
            "winner_construct_id": win["construct_id"],
            "winner_pass": int(win.get("construct_pass") or 0),
            "winner_score": win.get("composite_score", ""),
            "winner_sequence": win_seq,
            "ctl_name": ctl_name,
            "ctl_winner_sequence": ctl_win_seq,
            "ctl_core_mono_plddt": ctl_m.get("ctl_core_mono_plddt", ""),
            "ctl_core_mono_rmsd": ctl_m.get("ctl_core_mono_rmsd", ""),
            "ctl_fold_ok": ctl_m.get("ctl_fold_ok", ""),
        })
    return summary


def _load_untagged_controls_map(run: Path, default_controls_tsv: Path) -> dict[str, dict[str, str]]:
    """Load untagged `-ctl` rows, preferring `run/untagged_controls.tsv` to prevent double-tagging."""
    cand = run / "untagged_controls.tsv"
    src = cand if cand.exists() else default_controls_tsv
    rows = {r["name"]: r for r in read_tsv(src)}
    for nm, r in rows.items():
        if nm.endswith("-ctl") and "HHHHHH" in r.get("sequence", ""):
            raise ValueError(
                f"Controls file {src} already contains His6-tagged sequence for {nm}; "
                f"provide untagged controls at {cand} or via --controls-tsv."
            )
    return rows


def _load_rescue_and_passing_helix(run: Path) -> list[dict[str, str]]:
    """Return Stage-4 rescue rows plus strictly-passing (`construct_pass==1`) Stage-5 hydrophilic-helix rows."""
    resc = read_tsv(run / "rescue_constructs_scored.tsv")
    helix = [
        r for r in read_tsv(run / "hydrophilic_helix_scored.tsv")
        if int(float(r.get("construct_pass") or 0)) == 1
    ]
    return resc + helix


def stage_score(args: argparse.Namespace) -> None:
    """Score all primary N_his and C_his constructs, emit failed_for_rescue.txt and histag_summary.tsv."""
    run = Path(args.run)
    constructs = read_tsv(run / "constructs.tsv")
    scored = _score_construct_batch(
        run=run,
        constructs=constructs,
        full_cif=Path(args.full_cif),
        min_buried=args.min_buried,
        workers=args.workers,
        prefix="",
    )
    write_tsv(run / "constructs_scored.tsv", scored, SCORED_COLS)

    controls_map = _load_untagged_controls_map(run, Path(args.controls_tsv))
    summary = _build_pick_summary_rows(scored, [], {}, controls_map)
    write_tsv(run / "histag_summary.tsv", summary, SUMMARY_COLS)

    failed = [str(r["name"]) for r in summary if int(r["N_pass"]) == 0 and int(r["C_pass"]) == 0]
    (run / "failed_for_rescue.txt").write_text("\n".join(failed) + ("\n" if failed else ""))
    LOG.info(
        "primary score done: %d picks | N_pass=%d | C_pass=%d | both_fail(rescue)=%d (%s)",
        len(summary),
        sum(int(r["N_pass"]) for r in summary),
        sum(int(r["C_pass"]) for r in summary),
        len(failed),
        ",".join(failed) or "none",
    )


# ==============================================================================
# Stage 4: rescue_prep & rescue_score (auto-triggered ONLY when N_pass==0 & C_pass==0)
# ==============================================================================
def stage_rescue_prep(args: argparse.Namespace) -> None:
    """Build (GGGGS)2 linker + 4 SolubleMPNN terminal-junction redesigns for double-fail picks."""
    if str(THIS_DIR) not in sys.path:
        sys.path.insert(0, str(THIS_DIR))
    import make_controls as mc_mod

    run = Path(args.run)
    failed_file = run / "failed_for_rescue.txt"
    failed_names = [
        ln.strip() for ln in failed_file.read_text().splitlines() if ln.strip()
    ] if failed_file.exists() else []
    if not failed_names:
        LOG.info("rescue_prep: 0 double-fail designs; skipping Stage 4 rescue.")
        write_tsv(run / "rescue_constructs.tsv", [], CONSTRUCT_COLS)
        return

    prim_by_pick: dict[str, list[dict[str, str]]] = {}
    for r in read_tsv(run / "constructs.tsv"):
        prim_by_pick.setdefault(r["pick_name"], []).append(r)

    rescue_rows: list[dict[str, object]] = []
    mpnn_root = run / "rescue_mpnn"
    mpnn_root.mkdir(parents=True, exist_ok=True)
    ts_cmd = os.environ.get("TS", "taskset -c 16-47,112-143").split()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="2")

    for nm in failed_names:
        base = prim_by_pick[nm][0]
        seq = base["parent_sequence"]
        is_rfd4 = int(base["is_rfd4"])
        # 1. Bidirectional linker rescue: minimal short GS (anti-entanglement) + extended (GGGGS)3 (extra reach)
        for lmode, stier in (("short_gs", "rescue_short_gs"), ("extended_ggggs3", "rescue_ggggs3")):
            for label, (t_seq, c0, c1) in build_construct_specs_by_mode(seq, linker_mode=lmode).items():
                viol = validate_tagged_sequence(seq, t_seq, c0, c1, is_rfd4=bool(is_rfd4))
                if viol:
                    continue
                rescue_rows.append({
                    **base,
                    "construct_id": f"{nm.lower()}_{label.lower()}",
                    "stage_tier": stier,
                    "term_type": "N-term" if label.startswith("N_") else "C-term",
                    "variant_label": label,
                    "tagged_len": len(t_seq),
                    "core_start_0": c0,
                    "core_end_0": c1,
                    "tagged_sequence": t_seq,
                })

        # 2. SolubleMPNN terminal-junction redesigns (2 N-term + 2 C-term = 4 total, core 4..L-3 & interface fixed)
        for prim_row in prim_by_pick[nm]:
            cid0 = prim_row["construct_id"]
            rel_pdb = run / "relaxed" / f"{cid0}.pdb"
            if not rel_pdb.exists():
                continue
            ch = mc_mod.parse_atoms(rel_pdb.read_text().splitlines())
            iface_1based = set(mc_mod.interface_positions(ch))
            c0, c1 = int(prim_row["core_start_0"]), int(prim_row["core_end_0"])
            L_tag = int(prim_row["tagged_len"])
            if prim_row["term_type"] == "N-term":
                # MHHHHHHGGGSGGGS (1..15) + core (16..15+L): keep M1 + HHHHHH (2..7) fixed; redesign GGGSGGGS (8..15) + cap 1..3
                cand_pos = list(range(8, c0 + 1)) + [c0 + 1, c0 + 2, c0 + 3]
            else:
                # [M] + core + GGGSGGGSHHHHHH: redesign non-iface cap L-2..L + GGGSGGGS (c1+1..L_tag-6), keep HHHHHH fixed
                cand_pos = [c1 - 2, c1 - 1, c1] + list(range(c1 + 1, L_tag - 5))
            red_pos = [p for p in cand_pos if 1 <= p <= L_tag and p not in iface_1based]
            if not red_pos:
                continue
            out_dir = mpnn_root / cid0
            fa = out_dir / "seqs" / f"{cid0}.fa"
            if not fa.exists():
                seed = zlib.crc32(cid0.encode()) % 100000
                cmd = [
                    "bash", "-c", f'cd {MPNN_DIR} && exec "$@"', "_",
                    "flock", "-s", "<DATA_ROOT>/tmp/gpu.lock", *ts_cmd,
                    PY_MPNN, "run.py",
                    "--model_type", "soluble_mpnn",
                    "--checkpoint_soluble_mpnn", SOL_MPNN_WT,
                    "--seed", str(seed),
                    "--pdb_path", str(rel_pdb),
                    "--out_folder", str(out_dir),
                    "--redesigned_residues", " ".join(f"B{i}" for i in red_pos),
                    "--omit_AA", "CP",
                    "--bias_AA", "C:-100,P:-100,A:-0.5",
                    "--number_of_batches", "6",
                    "--batch_size", "1",
                    "--temperature", "0.15",
                ]
                subprocess.run(cmd, env=env, check=True, capture_output=True, text=True)

            recs = [ln.strip().split(":")[-1] for ln in fa.read_text().splitlines() if not ln.startswith(">")][1:]
            kept_j = 0
            seen_j: set[str] = set()
            for j_seq in recs:
                if j_seq in seen_j:
                    continue
                seen_j.add(j_seq)
                viol = validate_tagged_sequence(
                    seq, j_seq, c0, c1, is_rfd4=bool(is_rfd4), allow_core_cap_mutations=True
                )
                # Ensure inner core [c0+3 : c1-3] is 100% untouched
                if j_seq[c0 + 3 : c1 - 3] != seq[3:-3]:
                    viol.append("inner_core_changed")
                if viol:
                    continue
                kept_j += 1
                vlab = f"{prim_row['variant_label']}_junc{kept_j}"
                rescue_rows.append({
                    **prim_row,
                    "construct_id": f"{nm.lower()}_{vlab.lower()}",
                    "stage_tier": "rescue_mpnn_junc",
                    "variant_label": vlab,
                    "tagged_sequence": j_seq,
                })
                if kept_j >= 2:
                    break

    write_tsv(run / "rescue_constructs.tsv", rescue_rows, CONSTRUCT_COLS)
    if rescue_rows:
        _write_af3_jsons_for_constructs(run, rescue_rows, Path(args.msa_json), prefix="rescue_")
    LOG.info("rescue_prep wrote %d rescue constructs across %d double-fail picks", len(rescue_rows), len(failed_names))


def stage_rescue_score(args: argparse.Namespace) -> None:
    """Score Stage-4 rescue constructs and refresh histag_summary.tsv."""
    run = Path(args.run)
    rescue_constructs = read_tsv(run / "rescue_constructs.tsv")
    if not rescue_constructs:
        LOG.info("rescue_score: 0 rescue constructs to score.")
        return
    scored_rescue = _score_construct_batch(
        run=run,
        constructs=rescue_constructs,
        full_cif=Path(args.full_cif),
        min_buried=args.min_buried,
        workers=args.workers,
        prefix="rescue_",
    )
    write_tsv(run / "rescue_constructs_scored.tsv", scored_rescue, SCORED_COLS)
    scored_primary = read_tsv(run / "constructs_scored.tsv")
    controls_map = _load_untagged_controls_map(run, Path(args.controls_tsv))
    summary = _build_pick_summary_rows(scored_primary, scored_rescue, {}, controls_map)
    write_tsv(run / "histag_summary.tsv", summary, SUMMARY_COLS)


# ==============================================================================
# Stage 4b: Stage-5 Platinum Hydrophilic Helix Rescue (BB01-A x 6, BB24-B x 3)
# ==============================================================================
def stage_helix_prep(args: argparse.Namespace) -> None:
    """Build 3D ideal poly-Ala stubs, run SolubleMPNN (n=32, T=0.15), filter, and write 9x3=27 AF3 JSONs."""
    run = Path(args.run)
    prim_by_pick: dict[str, dict[str, str]] = {}
    for r in read_tsv(run / "constructs.tsv"):
        prim_by_pick.setdefault(r["pick_name"], r)

    mpnn_root = run / "helix_mpnn"
    mpnn_root.mkdir(parents=True, exist_ok=True)
    ts_cmd = os.environ.get("TS", "taskset -c 16-47,112-143").split()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="2")

    helix_rows: list[dict[str, object]] = []
    for pick_name, term_type, attachment_mode, hinge_seq in HYDROPHILIC_HELIX_BLUEPRINTS:
        if pick_name not in prim_by_pick:
            raise KeyError(f"Pick {pick_name!r} not found in {run / 'constructs.tsv'}")
        base = prim_by_pick[pick_name]
        parent_seq = base["parent_sequence"]
        is_rfd4 = int(base["is_rfd4"])
        untagged_pdb = Path(base["untagged_relaxed_pdb"])
        if not untagged_pdb.exists():
            raise FileNotFoundError(f"Missing untagged relaxed PDB for {pick_name}: {untagged_pdb}")
        pdb_lines = untagged_pdb.read_text().splitlines()
        t_code = "c" if term_type == "C-term" else "n"

        # 1. SolMPNN 8-aa and 12-aa ideal poly-Ala stub designs
        for stub_len in (8, 12):
            stub_id = f"{pick_name.lower()}_{t_code}_hlx{stub_len}_sol"
            out_dir = mpnn_root / stub_id
            out_dir.mkdir(parents=True, exist_ok=True)
            stub_pdb = out_dir / f"{stub_id}.pdb"
            stub_lines, red_resnums, geom_meta = append_ideal_helix_stub_pdb_lines(
                pdb_lines,
                term_type=term_type,
                n_stub=stub_len,
                hinge_seq=hinge_seq,
                phi_deg=-57.0,
                psi_deg=-47.0,
            )
            stub_pdb.write_text("\n".join(stub_lines) + "\n")
            LOG.info(
                "helix_prep stub %s (%s %s len=%d hinge=%r): red=B%d..B%d geom=%s",
                stub_id, pick_name, term_type, stub_len, hinge_seq,
                red_resnums[0], red_resnums[-1], geom_meta,
            )

            fa = out_dir / "seqs" / f"{stub_id}.fa"
            if not fa.exists():
                seed = zlib.crc32(stub_id.encode()) % 100000
                cmd = [
                    "bash", "-c", f'cd {MPNN_DIR} && exec "$@"', "_",
                    "flock", "-s", "<DATA_ROOT>/tmp/gpu.lock", *ts_cmd,
                    PY_MPNN, "run.py",
                    "--model_type", "soluble_mpnn",
                    "--checkpoint_soluble_mpnn", SOL_MPNN_WT,
                    "--seed", str(seed),
                    "--pdb_path", str(stub_pdb),
                    "--out_folder", str(out_dir),
                    "--redesigned_residues", " ".join(f"B{i}" for i in red_resnums),
                    "--omit_AA", "CPVILMFWY",
                    "--bias_AA", "A:-2.0",
                    "--number_of_batches", "8",
                    "--batch_size", "4",
                    "--temperature", "0.15",
                ]
                subprocess.run(cmd, env=env, check=True, capture_output=True, text=True)

            scored_cands = parse_mpnn_fasta_with_scores(fa.read_text())
            if len(scored_cands) != 32:
                LOG.warning("helix_prep %s expected 32 MPNN samples, got %d", stub_id, len(scored_cands))

            chosen: dict[str, object] | None = None
            n_passed = 0
            diag_fails: list[str] = []
            s0, s1 = red_resnums[0] - 1, red_resnums[-1]
            for conf, chain_b_seq in scored_cands:
                stub_seq = chain_b_seq[s0:s1]
                if len(stub_seq) != stub_len:
                    continue
                built = build_hydrophilic_helix_construct(pick_name, parent_seq, term_type, stub_seq)
                flt = evaluate_hydrophilic_stub_filters(
                    stub_seq=stub_seq,
                    parent_seq=parent_seq,
                    tagged_seq=str(built["tagged_sequence"]),
                    core_start_0=int(built["core_start_0"]),
                    core_end_0=int(built["core_end_0"]),
                    is_rfd4=bool(is_rfd4),
                )
                if flt["stub_pass"] == 1:
                    n_passed += 1
                    if chosen is None:
                        chosen = {
                            "conf": conf,
                            "built": built,
                            "flt": flt,
                        }
                elif len(diag_fails) < 5:
                    diag_fails.append(f"{stub_seq}(conf={conf:.3f},viol={flt['violations']})")

            if chosen is None:
                raise RuntimeError(
                    f"helix_prep {stub_id}: 0/{len(scored_cands)} SolMPNN candidates passed hard stub filters; "
                    f"top failures: {diag_fails}"
                )

            built = chosen["built"]  # type: ignore[assignment]
            flt = chosen["flt"]  # type: ignore[assignment]
            conf = float(chosen["conf"])
            vlab = f"{t_code.upper()}_hlx{stub_len}_sol"
            LOG.info(
                "helix_prep %s SELECTED %s (conf=%.4f, %d/%d passed, Ala=%.1f%%, q=%+d, SB=%d)",
                stub_id, built["helix_seq"], conf, n_passed, len(scored_cands),
                100.0 * float(flt["ala_frac"]), int(flt["net_charge"]), int(flt["salt_bridge_pairs"]),
            )
            helix_rows.append({
                **base,
                "construct_id": stub_id,
                "stage_tier": "rescue_hydrophilic_helix",
                "term_type": term_type,
                "variant_label": vlab,
                "tagged_len": len(str(built["tagged_sequence"])),
                "core_start_0": int(built["core_start_0"]),
                "core_end_0": int(built["core_end_0"]),
                "tagged_sequence": str(built["tagged_sequence"]),
                "helix_source": f"SolMPNN_{stub_len}aa",
                "hinge_seq": str(built["hinge_seq"]),
                "helix_seq": str(built["helix_seq"]),
                "helix_len": int(built["helix_len"]),
                "helix_start_0": int(built["helix_start_0"]),
                "helix_end_0": int(built["helix_end_0"]),
                "mpnn_confidence": conf,
                "stub_ala_frac": float(flt["ala_frac"]),
                "stub_net_charge": int(flt["net_charge"]),
                "stub_salt_bridges": int(flt["salt_bridge_pairs"]),
            })

        # 2. Deterministic 12-aa SAH control: EEEKKKKEEEEK
        sah_id = f"{pick_name.lower()}_{t_code}_hlx12_sah"
        sah_built = build_hydrophilic_helix_construct(pick_name, parent_seq, term_type, SAH_CONTROL_SEQ)
        sah_viol = validate_tagged_sequence(
            parent_seq,
            str(sah_built["tagged_sequence"]),
            int(sah_built["core_start_0"]),
            int(sah_built["core_end_0"]),
            is_rfd4=bool(is_rfd4),
        )
        if sah_viol:
            raise ValueError(f"SAH control {sah_id} failed sequence check: {sah_viol}")
        vlab_sah = f"{t_code.upper()}_hlx12_sah"
        helix_rows.append({
            **base,
            "construct_id": sah_id,
            "stage_tier": "rescue_hydrophilic_helix",
            "term_type": term_type,
            "variant_label": vlab_sah,
            "tagged_len": len(str(sah_built["tagged_sequence"])),
            "core_start_0": int(sah_built["core_start_0"]),
            "core_end_0": int(sah_built["core_end_0"]),
            "tagged_sequence": str(sah_built["tagged_sequence"]),
            "helix_source": "SAH_control_12aa",
            "hinge_seq": str(sah_built["hinge_seq"]),
            "helix_seq": SAH_CONTROL_SEQ,
            "helix_len": len(SAH_CONTROL_SEQ),
            "helix_start_0": int(sah_built["helix_start_0"]),
            "helix_end_0": int(sah_built["helix_end_0"]),
            "mpnn_confidence": "",
            "stub_ala_frac": 0.0,
            "stub_net_charge": compute_net_charge(SAH_CONTROL_SEQ),
            "stub_salt_bridges": count_helix_salt_bridges(SAH_CONTROL_SEQ),
        })

    assert len(helix_rows) == 9, f"Expected exact 9 hydrophilic-helix constructs, got {len(helix_rows)}"
    write_tsv(run / "hydrophilic_helix_constructs.tsv", helix_rows, CONSTRUCT_COLS + HELIX_CONSTRUCT_EXTRA_COLS)
    _write_af3_jsons_for_constructs(run, helix_rows, Path(args.msa_json), prefix="helix_")
    LOG.info("helix_prep complete: 9 hydrophilic-helix constructs -> 27 AF3 JSONs in helix_af3_*_in")


def _compute_slice_plddt(cif_path: Path, conf_path: Path, r0: int, r1: int) -> float:
    """Compute mean atom pLDDT on chain B residues `[r0, r1)` from AF3 model CIF + confidences JSON."""
    import biotite.structure as bs
    import biotite.structure.io as bsio
    import numpy as np

    if not (cif_path.exists() and conf_path.exists()):
        return 0.0
    cj = json.loads(conf_path.read_text())
    pl = np.asarray(cj["atom_plddts"], dtype=np.float64)
    ch_ids = np.asarray(cj["atom_chain_ids"])
    b_pl = pl[ch_ids == "B"]
    arr = bsio.load_structure(str(cif_path))
    if isinstance(arr, bs.AtomArrayStack):
        arr = arr[0]
    b_arr = arr[(arr.element != "H") & (arr.chain_id == "B")]
    starts = bs.get_residue_starts(b_arr, add_exclusive_stop=True)
    if len(b_pl) != len(b_arr) or r1 > len(starts) - 1:
        return 0.0
    return float(b_pl[starts[r0] : starts[r1]].mean())


def stage_helix_score(args: argparse.Namespace) -> None:
    """Relax + score all 9 hydrophilic-helix constructs with strict Platinum gates and promote any passing winner."""
    run = Path(args.run)
    helix_constructs = read_tsv(run / "hydrophilic_helix_constructs.tsv")
    if not helix_constructs:
        raise FileNotFoundError(f"Missing {run / 'hydrophilic_helix_constructs.tsv'}; run helix_prep first.")

    base_scored = _score_construct_batch(
        run=run,
        constructs=helix_constructs,
        full_cif=Path(args.full_cif),
        min_buried=args.min_buried,
        workers=args.workers,
        prefix="helix_",
    )
    meta_by_cid = {r["construct_id"]: r for r in helix_constructs}
    final_rows: list[dict[str, object]] = []
    for row in base_scored:
        cid = str(row["construct_id"])
        meta = meta_by_cid[cid]
        h0, h1 = int(meta["helix_start_0"]), int(meta["helix_end_0"])
        if row.get("status") == "ok":
            s4_h_pl = _compute_slice_plddt(
                run / "helix_af3_s4_out" / cid / f"{cid}_model.cif",
                run / "helix_af3_s4_out" / cid / f"{cid}_confidences.json",
                h0, h1,
            )
            mono_h_pl = _compute_slice_plddt(
                run / "helix_af3_mono_out" / cid / f"{cid}_model.cif",
                run / "helix_af3_mono_out" / cid / f"{cid}_confidences.json",
                h0, h1,
            )
            h_pl = min(s4_h_pl, mono_h_pl)
            ctld_c = parse_arm2_ctld_contacts(str(row.get("arm2_docked_region", "")))
            strict = evaluate_hydrophilic_helix_gates(
                pick_name=str(row["pick_name"]),
                fold_proxies_ok=int(row["fold_proxies_ok"]),
                core_n_c45=int(row["core_n_c45"]),
                tag_n_c45=int(row["tag_n_c45"]),
                n624_buried_frac=float(row["n624_buried_frac"]),
                e_n624_10a=float(row["E_n624_10A"]),
                intact_clash_ok=int(row["intact_clash_ok"]),
                tag_intact_hv25=int(row["tag_intact_hv25"]),
                tag_intact_ca38=int(row["tag_intact_ca38"]),
                core_rmsd_to_untagged=float(row["core_rmsd_to_untagged"]),
                s4_iptm=float(row["s4_iptm"]),
                untagged_s4_iptm=float(row["untagged_s4_iptm"]),
                core_mono_plddt=float(row["core_mono_plddt"]),
                core_mono_rmsd=float(row["core_mono_rmsd"]),
                helix_plddt=h_pl,
                arm2_core_n_c45=int(row["arm2_core_n_c45"]),
                arm2_tag_n_c45=int(row["arm2_tag_n_c45"]),
                arm2_n624_buried=float(row["arm2_n624_buried"]),
                arm2_ctld_contacts=ctld_c,
                min_buried=args.min_buried,
            )
            row.update(strict)
            row.update({
                "s4_helix_plddt": s4_h_pl,
                "mono_helix_plddt": mono_h_pl,
                "helix_plddt": h_pl,
                "arm2_ctld_contacts": ctld_c,
            })
        else:
            row.update({
                "s4_helix_plddt": 0.0,
                "mono_helix_plddt": 0.0,
                "helix_plddt": 0.0,
                "helix_plddt_ok": 0,
                "arm2_ctld_contacts": 999,
                "construct_pass": 0,
            })
        for col in HELIX_CONSTRUCT_EXTRA_COLS:
            row[col] = meta.get(col, "")
        final_rows.append(row)
        LOG.info(
            "[helix_strict] %s pass=%d core_rmsd=%.2fA bur=%.3f nc45=%d s4_iptm=%.3f "
            "mono_pl=%.1f mono_rmsd=%.2fA hlx_pl=%.1f(s4=%.1f/m=%.1f) arm2_bur=%.3f ctld=%d",
            cid, int(row["construct_pass"]),
            float(row.get("core_rmsd_to_untagged") or 99.9),
            float(row.get("n624_buried_frac") or 0.0),
            int(row.get("core_n_c45") or 0),
            float(row.get("s4_iptm") or 0.0),
            float(row.get("core_mono_plddt") or 0.0),
            float(row.get("core_mono_rmsd") or 99.9),
            float(row.get("helix_plddt") or 0.0),
            float(row.get("s4_helix_plddt") or 0.0),
            float(row.get("mono_helix_plddt") or 0.0),
            float(row.get("arm2_n624_buried") or 0.0),
            int(row.get("arm2_ctld_contacts") or 999),
        )

    write_tsv(run / "hydrophilic_helix_scored.tsv", final_rows, SCORED_COLS + HELIX_SCORED_EXTRA_COLS)

    # Promote ONLY strictly passing (construct_pass == 1) constructs into histag_summary.tsv
    passing = [r for r in final_rows if int(r["construct_pass"]) == 1]
    promoted_picks = sorted({str(r["pick_name"]) for r in passing})
    (run / "helix_promoted_picks.txt").write_text("\n".join(promoted_picks) + ("\n" if promoted_picks else ""))
    if passing:
        scored_primary = read_tsv(run / "constructs_scored.tsv")
        scored_rescue = _load_rescue_and_passing_helix(run)
        controls_map = _load_untagged_controls_map(run, Path(args.controls_tsv))
        # Preserve existing ctl_scored for picks whose winner did NOT change
        old_summary = {r["name"]: r for r in read_tsv(run / "histag_summary.tsv")}
        prev_ctl = {
            nm: {
                "ctl_core_mono_plddt": r["ctl_core_mono_plddt"],
                "ctl_core_mono_rmsd": r["ctl_core_mono_rmsd"],
                "ctl_fold_ok": r["ctl_fold_ok"],
            }
            for nm, r in old_summary.items()
            if nm not in promoted_picks and r.get("ctl_fold_ok", "") != ""
        }
        summary = _build_pick_summary_rows(scored_primary, scored_rescue, prev_ctl, controls_map)
        write_tsv(run / "histag_summary.tsv", summary, SUMMARY_COLS)
        LOG.info("helix_score PROMOTED %d pick(s) passing strict gates: %s", len(promoted_picks), promoted_picks)
    else:
        LOG.info("helix_score: 0/9 constructs passed strict gates -> STRICT DROP for BB01-A and BB24-B")


# ==============================================================================
# Stage 5: ctl_prep & ctl_score (winning His-tag monomer verification on `-ctl`)
# ==============================================================================
def stage_ctl_prep(args: argparse.Namespace) -> None:
    """Write AF3 monomer inputs for each pick's matched `-ctl` negative control carrying the winning His-tag."""
    run = Path(args.run)
    summary = read_tsv(run / "histag_summary.tsv")
    ctl_in = run / "ctl_af3_mono_in"
    ctl_in.mkdir(parents=True, exist_ok=True)
    ctl_rows: list[dict[str, object]] = []
    for r in summary:
        nm = r["name"]
        ctl_seq = r["ctl_winner_sequence"]
        if not ctl_seq:
            continue
        cid = f"{nm.lower()}_ctl_win"
        obj = {
            "name": cid,
            "modelSeeds": [1],
            "dialect": "alphafold3",
            "version": 2,
            "sequences": [
                {
                    "protein": {
                        "id": "B",
                        "sequence": ctl_seq,
                        "unpairedMsa": f">query\n{ctl_seq}\n",
                        "pairedMsa": "",
                        "templates": [],
                    }
                }
            ],
        }
        j_path = ctl_in / f"{cid}.json"
        if j_path.exists():
            old_seqs = json.loads(j_path.read_text()).get("sequences")
            if old_seqs != obj["sequences"]:
                stale_out = run / "ctl_af3_mono_out" / cid
                if stale_out.exists():
                    shutil.rmtree(stale_out)
                    LOG.info("ctl_prep removed stale ctl_af3_mono_out/%s after winner update", cid)
        j_path.write_text(json.dumps(obj))
        ctl_rows.append({
            "ctl_construct_id": cid,
            "pick_name": nm,
            "ctl_name": r["ctl_name"],
            "winner_construct_id": r["winner_construct_id"],
            "ctl_winner_sequence": ctl_seq,
        })
    write_tsv(
        run / "ctl_constructs.tsv",
        ctl_rows,
        ["ctl_construct_id", "pick_name", "ctl_name", "winner_construct_id", "ctl_winner_sequence"],
    )
    if getattr(args, "seed_run", ""):
        seed_run = Path(args.seed_run)
        if seed_run.exists() and seed_run.resolve() != run.resolve():
            seeded_ctl = 0
            for cr in ctl_rows:
                cid = str(cr["ctl_construct_id"])
                j_new = ctl_in / f"{cid}.json"
                j_old = seed_run / "ctl_af3_mono_in" / f"{cid}.json"
                src_out = seed_run / "ctl_af3_mono_out" / cid
                dst_out = run / "ctl_af3_mono_out" / cid
                if (
                    j_new.exists()
                    and j_old.exists()
                    and (src_out / f"{cid}_summary_confidences.json").exists()
                    and not dst_out.exists()
                    and json.loads(j_new.read_text()).get("sequences") == json.loads(j_old.read_text()).get("sequences")
                ):
                    dst_out.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(src_out, dst_out)
                    seeded_ctl += 1
            if seeded_ctl:
                LOG.info("seeded %d `-ctl` monomer AF3 dirs from %s", seeded_ctl, seed_run)
    LOG.info("ctl_prep wrote %d winning-tag `-ctl` monomer AF3 JSONs", len(ctl_rows))


def stage_ctl_score(args: argparse.Namespace) -> None:
    """Score `-ctl` monomer fold retention (`core_pLDDT >= 80` and `core_RMSD <= 2.0 A`) and finalize summary."""
    import biotite.structure as bs
    import biotite.structure.io as bsio
    import numpy as np

    if str(THIS_DIR) not in sys.path:
        sys.path.insert(0, str(THIS_DIR))
    import n624_v2 as v2
    import n624_v4 as v4

    run = Path(args.run)
    scored_primary = read_tsv(run / "constructs_scored.tsv")
    scored_rescue = _load_rescue_and_passing_helix(run)
    all_by_cid = {r["construct_id"]: r for r in (scored_primary + scored_rescue)}
    ctl_rows = read_tsv(run / "ctl_constructs.tsv")
    ctl_out = run / "ctl_af3_mono_out"
    controls_map = _load_untagged_controls_map(run, Path(args.controls_tsv))

    ctl_scored: dict[str, dict[str, object]] = {}
    for cr in ctl_rows:
        nm = cr["pick_name"]
        cid = cr["ctl_construct_id"]
        win_row = all_by_cid[cr["winner_construct_id"]]
        core_len = int(win_row["core_len"])
        if str(win_row["term_type"]) == "N-term":
            c0 = int(win_row["core_start_0"])
        else:
            ctl_base = controls_map.get(cr["ctl_name"], {}).get("sequence", "")
            c0 = 0 if ctl_base.startswith("M") else 1
        c1 = c0 + core_len
        _, ub_core = v4._load_ab_uniprot(Path(win_row["untagged_relaxed_pdb"]), S4_LO)
        ub_core_ca = ub_core.coord[ub_core.atom_name == "CA"]

        cj_p = ctl_out / cid / f"{cid}_confidences.json"
        cif_p = ctl_out / cid / f"{cid}_model.cif"
        if cj_p.exists() and cif_p.exists():
            cj = json.loads(cj_p.read_text())
            pl = np.asarray(cj["atom_plddts"], dtype=np.float64)
            mc = bsio.load_structure(str(cif_p))
            if isinstance(mc, bs.AtomArrayStack):
                mc = mc[0]
            mc = mc[(mc.element != "H") & (mc.chain_id == "B")]
            starts = bs.get_residue_starts(mc, add_exclusive_stop=True)
            core_pl = float(pl[starts[c0] : starts[c1]].mean()) if len(pl) == len(mc) else float(pl.mean())
            mc_core, _ = _split_core_and_tag_atoms(mc, c0, c1)
            mc_ca = mc_core.coord[mc_core.atom_name == "CA"]
            R_c, pc_c, qc_c = v2.kabsch(mc_ca, ub_core_ca)
            core_rmsd = v2.rmsd_no_fit((mc_ca - pc_c) @ R_c + qc_c, ub_core_ca)
            fold_ok = int(core_pl >= 80.0 and core_rmsd <= 2.0)
            ctl_scored[nm] = {
                "ctl_core_mono_plddt": core_pl,
                "ctl_core_mono_rmsd": core_rmsd,
                "ctl_fold_ok": fold_ok,
            }
            LOG.info("ctl_score %s (%s): core_pLDDT=%.2f core_RMSD=%.3fA fold_ok=%d", nm, cid, core_pl, core_rmsd, fold_ok)

    summary = _build_pick_summary_rows(scored_primary, scored_rescue, ctl_scored, controls_map)
    write_tsv(run / "histag_summary.tsv", summary, SUMMARY_COLS)


# ==============================================================================
# Stage 6: prep_winners & export_handover (normalized PDBs + handover TSVs)
# ==============================================================================
def stage_prep_winners(args: argparse.Namespace) -> None:
    """Normalize winning His-tagged relaxed PDBs (`chain B = 1..L_tagged`) and write winner_manifest.tsv."""
    run = Path(args.run)
    summary = read_tsv(run / "histag_summary.tsv")
    scored_primary = read_tsv(run / "constructs_scored.tsv")
    scored_rescue = _load_rescue_and_passing_helix(run)
    all_by_cid = {r["construct_id"]: r for r in (scored_primary + scored_rescue)}
    controls_map = _load_untagged_controls_map(run, Path(args.controls_tsv))

    win_dir = run / "winner_relaxed"
    win_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, object]] = []

    for srow in summary:
        nm = srow["name"]
        wcid = srow["winner_construct_id"]
        wrow = all_by_cid[wcid]
        win_seq = srow["winner_sequence"]
        c0, c1 = int(wrow["core_start_0"]), int(wrow["core_end_0"])
        L_tag = len(win_seq)

        stier = str(wrow["stage_tier"])
        if stier == "rescue_hydrophilic_helix":
            src_pdb = run / "helix_relaxed" / f"{wcid}.pdb"
        elif stier.startswith("rescue_"):
            src_pdb = run / "rescue_relaxed" / f"{wcid}.pdb"
        else:
            src_pdb = run / "relaxed" / f"{wcid}.pdb"
        if not src_pdb.exists():
            raise FileNotFoundError(f"Missing winning relaxed PDB for {nm}: {src_pdb}")

        norm_lines = normalize_winner_complex_pdb_lines(src_pdb.read_text().splitlines(), win_seq, target_lo=S4_LO)
        (win_dir / f"{nm}.pdb").write_text("\n".join(norm_lines) + "\n")

        ctl_name = srow["ctl_name"]
        ctl_orig = controls_map[ctl_name]
        ctl_base = ctl_orig["sequence"]
        ctl_win_seq = srow["ctl_winner_sequence"]
        core_len = int(wrow["core_len"])
        ctl_c0 = c0 if str(wrow["term_type"]) == "N-term" else (0 if ctl_base.startswith("M") else 1)
        ctl_c1 = ctl_c0 + core_len

        orig_iface = ctl_orig["interface_positions"]
        parent_shifted_iface = shift_interface_positions(orig_iface, c0)
        ctl_shifted_iface = shift_interface_positions(orig_iface, ctl_c0)
        ctl_status = "ok" if int(float(srow.get("ctl_fold_ok") or 0)) == 1 else "fold_weak"

        manifest_rows.append({
            "name": nm,
            "design_id": srow["design_id"],
            "winner_construct_id": wcid,
            "term_type": wrow["term_type"],
            "tagged_len": L_tag,
            "core_start_1": c0 + 1,
            "core_end_1": c1,
            "tag_resi_pymol": pymol_tag_resi_range(c0, c1, L_tag),
            "parent_shifted_iface_positions": parent_shifted_iface,
            "ctl_name": ctl_name,
            "ctl_construct_id": f"{nm.lower()}_ctl_win",
            "ctl_tagged_len": len(ctl_win_seq),
            "ctl_core_start_1": ctl_c0 + 1,
            "ctl_core_end_1": ctl_c1,
            "ctl_tag_resi_pymol": pymol_tag_resi_range(ctl_c0, ctl_c1, len(ctl_win_seq)),
            "n_interface": int(ctl_orig["n_interface"]),
            "ctl_shifted_iface_positions": ctl_shifted_iface,
            "ctl_status": ctl_status,
            "ctl_core_mono_plddt": srow.get("ctl_core_mono_plddt", ""),
            "ctl_core_mono_rmsd": srow.get("ctl_core_mono_rmsd", ""),
        })

    write_tsv(run / "winner_manifest.tsv", manifest_rows, list(manifest_rows[0].keys()) if manifest_rows else ["name"])
    LOG.info("prep_winners normalized %d winning His-tagged relaxed PDBs in %s", len(manifest_rows), win_dir)


def stage_export_handover(args: argparse.Namespace) -> None:
    """Export His-tagged picks, controls, master_cols, and decision_report TSVs matching build_handover.py."""
    run = Path(args.run)
    summary = read_tsv(run / "histag_summary.tsv")
    scored_primary = read_tsv(run / "constructs_scored.tsv")
    scored_rescue = _load_rescue_and_passing_helix(run)
    all_by_cid = {r["construct_id"]: r for r in (scored_primary + scored_rescue)}
    manifest_map = {r["name"]: r for r in read_tsv(run / "winner_manifest.tsv")}
    glyc_map = {
        r["name"]: r["glycan_block_score_v2"]
        for r in read_tsv(run / "tagged_glycan_block_score_v2.tsv")
    }

    picks_out: list[dict[str, object]] = []
    controls_out: list[dict[str, object]] = []
    master_out: list[dict[str, object]] = []
    decision_out: list[dict[str, object]] = []

    for srow in summary:
        nm = srow["name"]
        wcid = srow["winner_construct_id"]
        wrow = all_by_cid[wcid]
        mrow = manifest_map[nm]
        win_seq = srow["winner_sequence"]
        ctl_seq = srow["ctl_winner_sequence"]

        picks_out.append({
            "name": nm,
            "design_id": srow["design_id"],
            "source_backbone": srow["source_backbone"],
            "backbone_code": srow["backbone_code"],
            "batch": wrow["batch"],
            "binder_len": len(win_seq),
            "sequence": win_seq,
            "iptm": float(wrow["s4_iptm"]),
            "ipsae": float(wrow["s4_ipsae_min"]),
            "rmsd_binder_ca": float(wrow["core_rmsd_to_untagged"]),
        })
        controls_out.append({
            "name": mrow["ctl_name"],
            "parent_name": nm,
            "candidate_id": mrow["ctl_construct_id"],
            "sequence": ctl_seq,
            "n_interface": int(mrow["n_interface"]),
            "interface_positions": mrow["ctl_shifted_iface_positions"],
            "status": mrow["ctl_status"],
            "rmsd_to_parent_relaxed": float(srow["ctl_core_mono_rmsd"]),
            "monomer_pLDDT": float(srow["ctl_core_mono_plddt"]),
        })
        master_out.append({
            "design_id": srow["design_id"],
            "sequence": win_seq,
            "plddt_binder": float(wrow["s4_plddt_core"]),
            "iptm": float(wrow["s4_iptm"]),
            "ipsae": float(wrow["s4_ipsae_min"]),
            "rmsd_binder_ca": float(wrow["core_rmsd_to_untagged"]),
            "E_n624_10A": float(wrow["E_n624_10A"]),
        })
        decision_out.append({
            **srow,
            "winner_s4_plddt_core": float(wrow["s4_plddt_core"]),
            "winner_s4_plddt_full": float(wrow["s4_plddt_full"]),
            "winner_E_n624_10A": float(wrow["E_n624_10A"]),
            "glycan_block_score_v2": glyc_map.get(nm, ""),
        })

    write_tsv(
        run / "tagged_b02_picks.tsv",
        picks_out,
        ["name", "design_id", "source_backbone", "backbone_code", "batch", "binder_len", "sequence", "iptm", "ipsae", "rmsd_binder_ca"],
    )
    write_tsv(
        run / "tagged_b02_controls.tsv",
        controls_out,
        ["name", "parent_name", "candidate_id", "sequence", "n_interface", "interface_positions", "status", "rmsd_to_parent_relaxed", "monomer_pLDDT"],
    )
    write_tsv(
        run / "tagged_b02_master_cols.tsv",
        master_out,
        ["design_id", "sequence", "plddt_binder", "iptm", "ipsae", "rmsd_binder_ca", "E_n624_10A"],
    )
    write_tsv(
        run / "histag_decision_report.tsv",
        decision_out,
        SUMMARY_COLS + ["winner_s4_plddt_core", "winner_s4_plddt_full", "winner_E_n624_10A", "glycan_block_score_v2"],
    )
    LOG.info("export_handover wrote %d His-tagged picks/controls/master/decision rows in %s", len(picks_out), run)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for stage-resumable N624 bare His6 AF3 placement & rescue pipeline."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "stage",
        choices=[
            "prep", "score", "rescue_prep", "rescue_score",
            "helix_prep", "helix_score",
            "ctl_prep", "ctl_score", "prep_winners", "export_handover",
        ],
    )
    ap.add_argument("--run", required=True, help="Server run directory")
    ap.add_argument("--seed-run", default="", help="Optional dry-run directory to seed verified AF3/tmol outputs")
    ap.add_argument("--picks", default="", help="Comma-separated subset of pick names (e.g. BB25-A,BB26-A)")
    ap.add_argument("--picks-tsv", default=str(REPO_ROOT / "results" / "N624_big" / "picks" / "picks.tsv"))
    ap.add_argument("--controls-tsv", default=str(REPO_ROOT / "results" / "N624_big" / "picks" / "controls.tsv"))
    ap.add_argument(
        "--keep-list",
        default=str(REPO_ROOT / "results" / "N624_big" / "picks" / "handover_keep_N624-B02.txt"),
    )
    ap.add_argument("--full-cif", default=DEFAULT_FULL_CIF)
    ap.add_argument("--msa-json", default=DEFAULT_MSA_JSON)
    ap.add_argument("--min-buried", type=float, default=0.75)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)sZ [n624_histag_af3] %(message)s",
    )
    logging.Formatter.converter = time.gmtime
    random.seed(args.seed)
    try:
        import numpy as np
        np.random.seed(args.seed)
    except ImportError:
        pass

    t0 = time.time()
    LOG.info("stage=%s seed=%d run=%s", args.stage, args.seed, args.run)
    globals()[f"stage_{args.stage}"](args)
    LOG.info("stage=%s finished in %.1fs", args.stage, time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
