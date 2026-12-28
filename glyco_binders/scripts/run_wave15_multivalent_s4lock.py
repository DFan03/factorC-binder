#!/usr/bin/env python3
"""Wave 15 Tracks 15-A, 15-B1, 15-B2, and 15-C1: Modular Single-Chain 3x Gal-3 + Polar Sushi 4 Site-Lock.

Strictly bans `RFD3` across the entire pipeline and enforces:
  - Cytoplasmic E. coli expression hygiene: `n_cys == 0` across all residues; `0 Cys / 0 Pro / 0 N-X-S/T`
    in all de novo segments, hubs, hinges, linkers, and surface diversification substitutions.
  - `W11-58` covalent glycan integrity: `n_broken_glycan_bonds == 0 (<= 2.2 Å)` everywhere.
  - `W11-59` multi-Gal recognition + zero core-Fuc/stem engagement (`0` stem/Fuc `< 4.5 Å`).
  - `N523` full-994 steric clash check (`full_bare_model.cif`, CTLD `410..548` alignment -> catches Sushi 4/LCCL clashes).
  - Diagnostic-only metadata (`2x` homodimer `ipTM`, N-term/C-term Factor C & glycan clearances — never hard rejections!).

Tracks implemented:
  - Track 15-A (`14` variants, `~495–520 aa`): Single-chain `3x Gal-3 C173S` (`N174A`, `R144S`, `K176A`)
    connected by a rigid 3-helix bundle hub (`α3D_P50D` or `3HB_d2`) + `7/9/11 aa` semi-rigid hinges,
    `8` benign surface mutations on repeats #2 & #3 (block-diagonal real `3x` MSA), and `Δ113–117` (`ΔPLIVP`)
    N-term trim ONLY on CRD #3 (`Gal-N`).
  - Track 15-B1 (`12` variants): Argon's `0`-clash `79-aa` `v3b_s4s5_099_sa_s15_3_E55Q_R27Q` 3-tier polar/Ala
    attenuation ladder (`2, 4, 6` Sushi 4/5 interface mutations dialing `bare_s4s5 ipTM < 0.30`) fused via
    `4–8 aa` linkers onto Subunit #1 (`Gal-L`) of Track 15-A.
  - Track 15-B2 (`RFD4-Proteina` + Polar `LigandMPNN` `-2.0 W/F/Y/I/L/M`): Fresh `65–75 aa` polar `Sushi 4`
    miniprotein targeting Argon's clash-free patch (`E558, N559, H565, R579, S581, E583, S589, E592, T593,
    T595, R608, K611`), fused onto Subunit #1 (`Gal-L`).
  - Track 15-C1 (`RFD4-Proteina` + Polar `LigandMPNN` `--omit_AA CP`): Asymmetric `25–40 aa` polar `Sushi 4`
    foot grown ONLY on Subunit #1 (`Chain B`), keeping `1KJL` core + all 9 `S-face` pocket residues frozen,
    `apo pTM >= 0.80` gated, assembled into single-chain `3x Gal-3`.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_THIS_FILE = Path(__file__).resolve()
GLYCO_SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else GLYCO_SCRIPTS_DIR
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(HALL_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import predictor, proposals, scoring, structure  # noqa: E402
import colab_af3h_worker as af3w  # noqa: E402
import run_wave12_track3_rfd4_ca2_fixed as rfd4f  # noqa: E402
import run_wave14b_5state_counterscreen as cs5  # noqa: E402
import run_wave14b_trivalent_designs as w14b  # noqa: E402
import wave14_gal_triad_geometry as w14  # noqa: E402

# ---------------------------------------------------------------------------
# Canonical Constants & Verified Geometry (seed-104_sample-0 + Argon Audit)
# ---------------------------------------------------------------------------
DEFAULT_RUN_DIR = Path("<DATA_ROOT>/pd/runs/wave15_multivalent_s4lock")
DEFAULT_GAL3_MSA_JSON = REPO_ROOT / "glyco_binders" / "inputs" / "wave14_lectins" / "gal3c_1kjl_c173s_unpaired_msa.json"
DEFAULT_SEED104_CIF = Path(
    "<DATA_ROOT>/pd/runs/wave14d_cctri_5state/verify_out/w14c_tb_gal3_n174a_h9_cctri_pos_n624_a3g3f/"
    "seed-104_sample-0/w14c_tb_gal3_n174a_h9_cctri_pos_n624_a3g3f_seed-104_sample-0_model.cif"
)
DEFAULT_099_CIF = Path(
    "<DATA_ROOT>/pd/runs/2026-11-28_n624_wave10_m2_v3b_rescue/rescue/af3_primary/"
    "v3b_s4s5_099_sa_s15_3_e55q_r27q_primary_s1/v3b_s4s5_099_sa_s15_3_e55q_r27q_primary_s1_model.cif"
)
DEFAULT_099_MSA_JSON = Path(
    "<DATA_ROOT>/pd/runs/2026-11-28_n624_wave10_m2_v3b_rescue/rescue/af3_primary/"
    "v3b_s4s5_099_sa_s15_3_e55q_r27q_primary_s1/v3b_s4s5_099_sa_s15_3_e55q_r27q_primary_s1_data.json"
)
DEFAULT_RFD4_PY = rfd4f.DEFAULT_RFD4_PY
DEFAULT_RFD4_GEN = rfd4f.DEFAULT_RFD4_GEN
DEFAULT_RFD4_DATA = Path("<DATA_ROOT>/pd/weights/rfd4_proteina/data_path")
DEFAULT_HF_CACHE = rfd4f.DEFAULT_HF_CACHE
DEFAULT_CHECK_SCRIPT = rfd4f.DEFAULT_CHECK_SCRIPT
DEFAULT_INSPECT_SCRIPT = rfd4f.DEFAULT_INSPECT_SCRIPT
DEFAULT_MPNN_PY = Path("<DATA_ROOT>/miniforge3/envs/mpnn/bin/python")
DEFAULT_MPNN_DIR = Path("<DATA_ROOT>/pd/tools/LigandMPNN")
DEFAULT_LIG_MPNN_CKPT = Path("<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_v_32_010_25.pt")
DEFAULT_SOL_MPNN_CKPT = Path("<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/solublempnn_v_48_020.pt")
DEFAULT_PROT_MPNN_CKPT = Path("<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/proteinmpnn_v_48_020.pt")
DEFAULT_AF3_PY = Path("/opt/soft/anaconda3/envs/af3/bin/python")
DEFAULT_AF3_DIR = Path("/opt/soft/alphafold3")
DEFAULT_AF3_MODEL_DIR = Path("/opt/soft/alphafold3/models")
DEFAULT_AF3_DB_DIR = Path("/opt/soft/alphafold3/public_databases")
DEFAULT_JAX_CACHE_DIR = Path("<DATA_ROOT>/tmp/jax_cache_af3")
DEFAULT_GPU_LOCK_PATH = Path("<DATA_ROOT>/tmp/wave12_gpu.lock")
WAVE15_MD_GPU_WATERFALL: tuple[str, ...] = ("G4", "A100", "L4")
WAVE15_AF3_HIGH_VRAM_WATERFALL: tuple[str, ...] = ("G4", "A100")
STAGE0_APO_PTM_MIN: dict[str, float] = {
    "15b2_s4_miniprotein": 0.55,
    "15c1_loop54_57": 0.75,
    "15c1_cterm_foot": 0.75,
}
STAGE0_APO_GATES: dict[str, dict[str, float]] = {
    "small_domain": {"max_len": 89, "ptm_min": 0.55, "plddt_min": 82.0, "scrmsd_max": 2.0},
    "15c1": {"ptm_min": 0.75, "plddt_min": 82.0, "scrmsd_max": 2.5},
}


def resolve_wave15_md_gpu_waterfall(gpu_waterfall: Sequence[str] | str | None = None) -> list[str]:
    """Return validated 50 ns explicit-solvent MD GPU waterfall (`G4,A100,L4` default; strictly excluding `T4` and `H100`)."""
    if gpu_waterfall is None:
        return list(WAVE15_MD_GPU_WATERFALL)
    raw = gpu_waterfall.split(",") if isinstance(gpu_waterfall, str) else list(gpu_waterfall)
    out: list[str] = []
    allowed = set(WAVE15_MD_GPU_WATERFALL)
    for item in raw:
        g = str(item).strip().upper()
        if not g:
            continue
        if g not in allowed:
            raise ValueError(f"Wave 15 MD forbids GPU tier {g!r} (allowed: G4, A100, L4; T4 & H100 excluded)")
        if g not in out:
            out.append(g)
    if not out:
        return list(WAVE15_MD_GPU_WATERFALL)
    return out

AA1_TO_3: dict[str, str] = {v: k for k, v in w14b.AA3_TO_1.items() if k != "MSE"}
SEQUON_RE = re.compile(r"N[^P][ST]")

# Gal-3 C173S (1KJL 113..250, 138 aa, 0 Cys, 10 native Pro, 0 sequon)
GAL3C_C173S_SEQ: str = w14b.GAL3C_C173S_SEQ
GAL3C_ATTEN_MUTS_0BASED: dict[str, tuple[int, str, str]] = {
    "N174A": (61, "N", "A"),
    "R144S": (31, "R", "S"),
    "K176A": (63, "K", "A"),
}
GAL3_POCKET_IDX0: tuple[int, ...] = tuple(int(r) - int(w14b.GAL3C_RESID_START) for r in w14.GAL3_FREEZE_S_FACE_RESIDS)

# Benign solvent-exposed surface diversification (8 muts on Repeat #2, 8 on Repeat #3; 0 pocket/core/C/P/sequon)
GAL3_SURFACE_DIV_REP2_0BASED: tuple[tuple[int, str, str], ...] = (
    (16, "R", "K"),  # R129K
    (28, "N", "Q"),  # N141Q
    (40, "N", "D"),  # N153D
    (65, "D", "E"),  # D178E
    (75, "S", "T"),  # S188T
    (80, "E", "D"),  # E193D
    (83, "K", "Q"),  # K196Q
    (94, "D", "E"),  # D207E
)
GAL3_SURFACE_DIV_REP3_0BASED: tuple[tuple[int, str, str], ...] = (
    (6, "N", "Q"),   # N119Q (survives Δ113-117 [:5] trim!)
    (38, "R", "K"),  # R151K
    (101, "N", "D"), # N214D
    (102, "D", "E"), # D215E
    (104, "H", "Q"), # H217Q
    (107, "Q", "E"), # Q220E
    (113, "K", "R"), # K226R
    (114, "K", "Q"), # K227Q
)

# Rigid single-chain 3-helix bundle hubs (~27-30 A termini span, 0 Cys / 0 Pro / 0 sequon)
RIGID_3HB_HUBS: dict[str, dict[str, Any]] = {
    "a3d_p50d": {
        # De novo alpha3D with P50D turn mutation -> 72 aa, 0 Cys / 0 Pro / 0 sequon
        "sequence": "GSWAEFKQRLAAIKTRLQALGGSEAELAAFEKEIAAFESELQAYKGKGNDEVEALRKEAAAIRDELQAYRHN",
        "h1_h2_end": 49,  # split point between H1-t1-H2 hairpin and H3 for hub_ins_m insertion
        "description": "de novo alpha3D_P50D rigid 3HB (~30 A span)",
    },
    "hub_3hb_d2": {
        # Polarized de novo 3HB variant -> 71 aa, 0 Cys / 0 Pro / 0 sequon
        "sequence": "DSELEELKAKLAEIKKRLQELGGSEAEIEAFKKEIAAIESKLQEYKGKGDDEVEELRKEAAAIRDELKAYRE",
        "h1_h2_end": 49,
        "description": "de novo 3HB_d2 polar rigid 3HB (~30 A span)",
    },
    "hub_3hb_d3": {
        # Compact hyper-polar de novo 3HB variant -> 72 aa, 0 Cys / 0 Pro / 0 sequon
        "sequence": "GTEEELRKRLAEIKKRLQELGGSEAEIEAFKKEIEAIKSKLQAYKGKGEDEVEELRKEAAAIRDELQAYRKE",
        "h1_h2_end": 49,
        "description": "de novo 3HB_d3 hyper-polar rigid 3HB (~30 A span)",
    },
}

# Semi-rigid alpha-helical / Gly-Ser hinges (7, 9, 11 aa, strictly 0 Cys / 0 Pro / 0 sequon)
RIGID_HINGES: dict[int, tuple[str, ...]] = {
    7: ("EAAAKEA", "EAAAKAE"),
    9: ("EAAAKEAAA", "EAAAKGSGS"),
    11: ("EAAAKEAAAKA", "EAAAKEAAAGS"),
}

# Orthogonal CC-Tri-ABC heterotrimeric coiled-coil stalks derived from Woolfson CC_TRI_SEQ (30 aa, 0 Cys/Pro/sequon)
# Cyclic g-e' salt bridges: A->B->C = +12/12, opposite A->C->B = -4/12, max off-target trimer <= +2/12 (+10 margin)
CC_TRI_ABC_HINGE: str = w14b.HINGE_SEQS[9]  # "EAAAKGSGS", matching W14 seed-104
CC_TRI_ABC_HINGE_15AA: str = "EAAAKGGGSGGGSGG"  # 15 aa calibrated hinge preventing tight-hinge bond tearing
CC_TRI_ABC_HINGE_16AA: str = "GGGSGGGSGGGSGGGS"  # 16 aa flexible hinge preventing tight-hinge bond tearing
CC_TRI_ABC_SEQS: dict[str, str] = {
    "A": "GEIAAIEQKIAAIEKEIAAIEWEIAAIEQG",  # Subunit #1 (B, carries Sushi 4 foot): 6E/2K, net -4, self=-6/12
    "B": "GKIAAIKQKIAAIKKKIAAIKWEIAAIKQG",  # Subunit #2 (C, Gal-3 arm #2): 6K/2E, net +4, self=-6/12
    "C": "GEIAAIKQEIAAIEKEIAAIKWKIAAIKQG",  # Subunit #3 (D, Gal-3 arm #3): 4E/4K, net 0, self=0/12
}

# 0-Clash 79-aa Sushi 4 Anchor Champion & 3-Tier Polar/Ala Attenuation Ladder (Track 15-B1)
ANCHOR_099_WT_SEQ: str = (
    "VTLTATASETSVTLSVTGLEDGKYELQFTNGDTFSASTTIEAKNGKAETTITGLQSGSTYTFELIKDGKVLATVTVTTL"
)
# 1-based positions contacting Sushi 4/5 in seed-104_sample-0 alignment (checked <= 4.5 A on work):
#   E9 (s5), T10 (s5), Q27 (s4+s5), F28 (s4), D32 (s5), F34 (s4+s5), S35 (s4+s5),
#   S37 (s4), T39 (s4), T49 (s4), Q55 (s5)
ANCHOR_099_LADDER_TIERS: dict[str, dict[str, Any]] = {
    "T2_s4a": {"n_mut": 2, "muts_1based": ((28, "F", "S"), (55, "Q", "N"))},
    "T2_s4b": {"n_mut": 2, "muts_1based": ((9, "E", "A"), (34, "F", "A"))},
    "T4_s4a": {"n_mut": 4, "muts_1based": ((9, "E", "A"), (28, "F", "S"), (39, "T", "A"), (55, "Q", "N"))},
    "T4_s4b": {"n_mut": 4, "muts_1based": ((27, "Q", "A"), (34, "F", "S"), (49, "T", "A"), (55, "Q", "A"))},
    "T6_s4a": {
        "n_mut": 6,
        "muts_1based": ((9, "E", "A"), (28, "F", "S"), (34, "F", "S"), (39, "T", "A"), (49, "T", "A"), (55, "Q", "N")),
    },
    "T6_s4b": {
        "n_mut": 6,
        "muts_1based": ((9, "E", "A"), (27, "Q", "A"), (32, "D", "N"), (34, "F", "A"), (37, "S", "A"), (55, "Q", "A")),
    },
}
FUSION_LINKERS_4_8AA: dict[str, str] = {
    "L4_GS": "GSGS",
    "L6_GS": "GSGSGS",
    "L6_EA": "EAAAKE",
    "L8_GS": "GSGSGSGS",
    "L5_EA": "EAAAK",
    "L7_EG": "EAAAKGS",
}

# Mature Factor C hotspots (exact mature IDs matching full_bare_model.cif & seed-104_sample-0 Chain A)
# Argon's clash-free Sushi 4 patch (Track 15-B2): ZERO glycan/stem/Fuc residues (excl. N599!)
TRACK15B2_SUSHI4_HOTSPOTS: tuple[int, ...] = (558, 559, 565, 579, 581, 583, 589, 592, 593, 595, 608, 611)
# Track 15-C1 asymmetric foot Sushi 4 hotspots near Subunit #1 (B:54..57 / B:C138)
TRACK15C1_SUSHI4_HOTSPOTS: tuple[int, ...] = (579, 589, 591, 592, 593, 595, 597, 603, 606, 608)

# Canonical A3G3F topology (purely structural, independent of any RFD3 module)
A3G3F_CHAIN_IDS: tuple[str, ...] = ("E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P")
A3G3F_EXPECTED_CCDS: tuple[str, ...] = ("NAG", "NAG", "FUC", "BMA", "MAN", "MAN", "NAG", "NAG", "NAG", "GAL", "GAL", "GAL")
A3G3F_COVALENT_BONDS: tuple[tuple[str, str, str, str], ...] = (
    ("E", "O4", "F", "C1"),
    ("E", "O6", "G", "C1"),
    ("F", "O4", "H", "C1"),
    ("H", "O3", "I", "C1"),
    ("H", "O6", "J", "C1"),
    ("I", "O2", "K", "C1"),
    ("I", "O4", "L", "C1"),
    ("J", "O2", "M", "C1"),
    ("K", "O4", "N", "C1"),
    ("L", "O4", "O", "C1"),
    ("M", "O4", "P", "C1"),
)

A3G3F_SUGAR_COMP_MAP: dict[int, tuple[str, str, str, str, str]] = {
    # node_idx -> (chain_id, ccd, parent_chain_or_A, parent_atom, child_atom)
    0: ("E", "NAG", "A", "ND2", "C1"),
    1: ("F", "NAG", "E", "O4", "C1"),
    2: ("G", "FUC", "E", "O6", "C1"),
    3: ("H", "BMA", "F", "O4", "C1"),
    4: ("I", "MAN", "H", "O3", "C1"),
    5: ("J", "MAN", "H", "O6", "C1"),
    6: ("K", "NAG", "I", "O2", "C1"),
    7: ("L", "NAG", "I", "O4", "C1"),
    8: ("M", "NAG", "J", "O2", "C1"),
    9: ("N", "GAL", "K", "O4", "C1"),
    10: ("O", "GAL", "L", "O4", "C1"),
    11: ("P", "GAL", "M", "O4", "C1"),
}

INTERFACE_POLAR_NEGATIVE_BIAS: dict[str, float] = {
    "W": -2.0,
    "F": -2.0,
    "Y": -2.0,
    "I": -2.0,
    "L": -2.0,
    "M": -2.0,
    "E": 0.6,
    "D": 0.6,
    "K": 0.4,
    "R": 0.4,
    "Q": 0.6,
    "N": 0.4,
    "S": 0.5,
    "T": 0.5,
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def check_ecoli_and_de_novo_hygiene(
    seq: str,
    *,
    label: str = "design",
    native_pro_positions_1based: Sequence[int] = (),
) -> dict[str, Any]:
    """Enforce E. coli `n_cys == 0`, `0` sequons, and `0` de novo Prolines (native 1KJL Prolines tracked explicitly)."""
    s = str(seq).strip().upper()
    if not s or any(ch not in AA1_TO_3 for ch in s):
        raise ValueError(f"{label}: invalid or empty amino acid sequence")
    n_cys = s.count("C")
    n_seq = len(SEQUON_RE.findall(s))
    all_pro = [i + 1 for i, ch in enumerate(s) if ch == "P"]
    nat_set = set(int(p) for p in native_pro_positions_1based)
    de_novo_pro = [p for p in all_pro if p not in nat_set]
    ok = (n_cys == 0) and (n_seq == 0) and (len(de_novo_pro) == 0)
    return {
        "label": label,
        "length": len(s),
        "n_cys": n_cys,
        "n_pro_total": len(all_pro),
        "n_pro_de_novo": len(de_novo_pro),
        "de_novo_pro_positions": de_novo_pro,
        "n_sequons": n_seq,
        "hygiene_ok": ok,
    }


def _apply_0based_muts(seq: str, muts: Sequence[tuple[int, str, str]]) -> tuple[str, list[int]]:
    chars = list(seq)
    mut_idx0: list[int] = []
    for idx0, wt, mut in muts:
        if chars[idx0] != wt:
            raise ValueError(f"Expected WT {wt} at 0-based idx {idx0}, found {chars[idx0]}")
        chars[idx0] = mut
        mut_idx0.append(idx0)
    return "".join(chars), mut_idx0


# ---------------------------------------------------------------------------
# Block-Diagonal Single-Chain 3x Gal-3 MSA Builder (W10-05 + W11-19)
# ---------------------------------------------------------------------------
def _a3m_row_aligned_cols(row: str, expected_cols: int | None = None) -> str:
    """Strip A3M lowercase insertions leaving exact aligned query-column sequence (`len == expected_cols`)."""
    cols = "".join(ch for ch in row if not ch.islower())
    if expected_cols is not None and len(cols) != expected_cols:
        raise ValueError(f"Aligned A3M row has {len(cols)} columns != expected {expected_cols}")
    return cols


def build_block_diagonal_gal3_3x_msa(
    gal3_msa_json: Path,
    segments: Sequence[Mapping[str, Any]],
    *,
    extra_domain_segments: Sequence[Mapping[str, Any]] = (),
    min_homologs: int = 100,
    max_homologs_per_repeat: int = 512,
) -> dict[str, Any]:
    """Build single-chain block-diagonal MSA from real `1KJL` MSA without cross-repeat coevolution leakage.

    Each Gal-3 repeat block aligns ONLY to its own segment columns (`[start:end]`), with all other columns
    (other repeats, 3HB hubs, hinges, fused Sushi 4 domain) padded cleanly with `'-'` and all mutated
    columns (`N174A`/`R144S`/`K176A` + surface diversification + trimmed `Δ113–117`) masked `'-'`.
    Uses deterministic diverse subsampling (`max_homologs_per_repeat=512`, `>=100`) so Colab JSON tarballs stay compact.
    """
    full_seq = "".join(str(seg["sequence"]) for seg in segments)
    base_a3m, base_rows = w14b._load_validated_unpaired_msa(
        gal3_msa_json, GAL3C_C173S_SEQ, min_homologs=min_homologs, label="1KJL_Gal3C"
    )
    base_entries = predictor.parse_a3m(base_a3m)
    if not base_entries:
        raise ValueError("Empty parsed A3M for 1KJL Gal-3")
    raw_homologs = base_entries[1:]
    if max_homologs_per_repeat > 0 and len(raw_homologs) > int(max_homologs_per_repeat):
        idx_sel = np.linspace(0, len(raw_homologs) - 1, int(max_homologs_per_repeat), dtype=int)
        raw_homologs = [raw_homologs[int(i)] for i in idx_sel]
    base_cols_rows = [_a3m_row_aligned_cols(r, len(GAL3C_C173S_SEQ)) for _h, r in raw_homologs]

    a3m_lines: list[str] = [">query", full_seq]
    total_len = len(full_seq)
    offset = 0
    block_stats: list[dict[str, Any]] = []
    for seg in segments:
        s_seq = str(seg["sequence"])
        slen = len(s_seq)
        kind = str(seg.get("kind", "linker"))
        if kind == "gal3_repeat":
            start_1kjl = int(seg.get("start_1kjl_idx0", 0))
            end_1kjl = int(seg.get("end_1kjl_idx0", 138))
            mask_local = set(int(i) for i in seg.get("mask_local_idx0", ()))
            if end_1kjl - start_1kjl != slen:
                raise ValueError(f"Segment length {slen} != 1KJL slice [{start_1kjl}:{end_1kjl}]")
            left_pad = "-" * offset
            right_pad = "-" * (total_len - offset - slen)
            added = 0
            for raw_cols in base_cols_rows:
                sliced = list(raw_cols[start_1kjl:end_1kjl])
                for m_i in mask_local:
                    if 0 <= m_i < slen:
                        sliced[m_i] = "-"
                row_s = left_pad + "".join(sliced) + right_pad
                if len(row_s) != total_len:
                    raise ValueError(f"MSA row length {len(row_s)} != {total_len}")
                a3m_lines.append(f">rep_{seg.get('repeat_tag', 'g')}_{added}")
                a3m_lines.append(row_s)
                added += 1
            block_stats.append({"repeat_tag": seg.get("repeat_tag"), "offset": offset, "len": slen, "rows": added})
        elif kind == "msa_domain" and seg.get("msa_a3m"):
            dom_entries = predictor.parse_a3m(str(seg["msa_a3m"]))[1:]
            if max_homologs_per_repeat > 0 and len(dom_entries) > int(max_homologs_per_repeat):
                idx_sel = np.linspace(0, len(dom_entries) - 1, int(max_homologs_per_repeat), dtype=int)
                dom_entries = [dom_entries[int(i)] for i in idx_sel]
            mask_local = set(int(i) for i in seg.get("mask_local_idx0", ()))
            left_pad = "-" * offset
            right_pad = "-" * (total_len - offset - slen)
            added = 0
            for _hdr, raw_row in dom_entries:
                aligned_row = _a3m_row_aligned_cols(raw_row, None)
                if len(aligned_row) != slen:
                    continue
                chars = list(aligned_row)
                for m_i in mask_local:
                    if 0 <= m_i < slen:
                        chars[m_i] = "-"
                a3m_lines.append(f">dom_{added}")
                a3m_lines.append(left_pad + "".join(chars) + right_pad)
                added += 1
            block_stats.append({"repeat_tag": seg.get("repeat_tag", "dom"), "offset": offset, "len": slen, "rows": added})
        offset += slen

    for dom in extra_domain_segments:
        # Optional external already-padded A3M rows matching `total_len`
        for hdr, row in dom.get("entries", ()):
            if len(row) == total_len:
                a3m_lines.extend([hdr, row])

    unpaired = "\n".join(a3m_lines) + "\n"
    n_homologs = len(a3m_lines) // 2 - 1
    if n_homologs < min_homologs:
        raise ValueError(f"Block-diagonal 3x MSA has only {n_homologs} homologs (< {min_homologs})")
    return {
        "sequence": full_seq,
        "unpairedMsa": unpaired,
        "pairedMsa": "",
        "templates": [],
        "n_homolog_rows": n_homologs,
        "base_gal3_homologs": base_rows,
        "block_stats": block_stats,
    }


def _make_gal3_repeat(
    *,
    repeat_num: int,
    mutant_name: str,
    trim_delta_113_117: bool = False,
    diversify_surface: bool = False,
) -> dict[str, Any]:
    """Construct one `Gal-3` repeat (`#1=Gal-L`, `#2=Gal-M`, `#3=Gal-N Δ113-117`) checking pocket & hygiene."""
    atten_idx0, atten_wt, atten_mut = GAL3C_ATTEN_MUTS_0BASED[mutant_name]
    muts: list[tuple[int, str, str]] = [(atten_idx0, atten_wt, atten_mut)]
    div_labels: list[str] = []
    if diversify_surface:
        div_spec = GAL3_SURFACE_DIV_REP2_0BASED if repeat_num == 2 else GAL3_SURFACE_DIV_REP3_0BASED
        for idx0, wt, mut in div_spec:
            if idx0 in GAL3_POCKET_IDX0:
                raise ValueError(f"Surface diversification collided with S-face pocket idx0={idx0}")
            if idx0 == atten_idx0:
                continue
            muts.append((idx0, wt, mut))
            div_labels.append(f"{wt}{idx0 + 113}{mut}")

    full_138, mut_idx0 = _apply_0based_muts(GAL3C_C173S_SEQ, muts)
    start_idx0 = 5 if trim_delta_113_117 else 0
    seq_out = full_138[start_idx0:]
    mask_local = sorted(i - start_idx0 for i in mut_idx0 if i >= start_idx0)
    # Native 1KJL Prolines inside [start_idx0:138]
    native_pro_1based = [i - start_idx0 + 1 for i in range(start_idx0, 138) if full_138[i] == "P"]
    hyg = check_ecoli_and_de_novo_hygiene(
        seq_out,
        label=f"rep{repeat_num}_{mutant_name}",
        native_pro_positions_1based=native_pro_1based,
    )
    if not hyg["hygiene_ok"]:
        raise ValueError(f"Gal-3 repeat hygiene violation: {hyg}")
    return {
        "kind": "gal3_repeat",
        "repeat_tag": f"rep{repeat_num}",
        "repeat_num": repeat_num,
        "sequence": seq_out,
        "start_1kjl_idx0": start_idx0,
        "end_1kjl_idx0": 138,
        "trimmed_delta_113_117": trim_delta_113_117,
        "surface_mutations": div_labels,
        "mask_local_idx0": mask_local,
        "native_pro_positions_1based": native_pro_1based,
    }


def _assemble_segments_to_candidate(
    *,
    cand_id: str,
    track: str,
    topology: str,
    gal3_mutant: str,
    hinge_len: int,
    hub_name: str,
    segments: Sequence[Mapping[str, Any]],
    gal3_msa_json: Path,
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    full_seq = "".join(str(seg["sequence"]) for seg in segments)
    native_pro_global: list[int] = []
    offset = 0
    subunit1_bounds: tuple[int, int] | None = None
    for seg in segments:
        slen = len(str(seg["sequence"]))
        for p1 in seg.get("native_pro_positions_1based", ()):
            native_pro_global.append(offset + int(p1))
        if int(seg.get("repeat_num", 0)) == 1:
            subunit1_bounds = (offset + 1, offset + slen)
        offset += slen

    hyg = check_ecoli_and_de_novo_hygiene(
        full_seq,
        label=cand_id,
        native_pro_positions_1based=native_pro_global,
    )
    if not hyg["hygiene_ok"]:
        raise ValueError(f"Candidate {cand_id} failed hygiene check: {hyg}")

    msa = build_block_diagonal_gal3_3x_msa(gal3_msa_json, segments, min_homologs=100)
    return {
        "cand_id": cand_id,
        "track": track,
        "topology": topology,
        "gal3_mutant": gal3_mutant,
        "hinge_len": int(hinge_len),
        "hub_name": hub_name,
        "single_chain": True,
        "sequence": full_seq,
        "length": len(full_seq),
        "subunit1_bounds_1based": subunit1_bounds,
        "hygiene": hyg,
        "segments_summary": [
            {
                "kind": seg.get("kind"),
                "repeat_tag": seg.get("repeat_tag"),
                "len": len(str(seg["sequence"])),
                "trimmed_delta_113_117": bool(seg.get("trimmed_delta_113_117", False)),
                "surface_mutations": list(seg.get("surface_mutations", ())),
            }
            for seg in segments
        ],
        "msa_homolog_rows": msa["n_homolog_rows"],
        "msa_block_stats": msa["block_stats"],
        "binder_chains": [
            {
                "chain_id": "B",
                "sequence": full_seq,
                "unpairedMsa": msa["unpairedMsa"],
                "pairedMsa": "",
                "templates": [],
            }
        ],
        **(dict(extra_meta) if extra_meta else {}),
    }


# ---------------------------------------------------------------------------
# Track 15-A: 22 Modular Single-Chain Rigid-Hub Trivalent Candidates (~495-520 aa)
# ---------------------------------------------------------------------------
def build_track15a_candidates(
    *,
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
) -> list[dict[str, Any]]:
    """Build 22 Track 15-A single-chain rigid-hub 3x Gal-3 binders (`490-530 aa`, `N174A/R144S/K176A`, `Δ113-117` CRD #3 only)."""
    specs: list[tuple[str, str, str, int, int]] = [
        # (topology, gal3_mutant, hub_name, hinge_len, hinge_variant_idx)
        # hub_cd_db: Gal-M -> h1 -> 3HB -> h2 -> Gal-N(Δ113-117) -> h3 -> Gal-L (gaps <= 22.6 A!)
        ("hub_cd_db", "N174A", "a3d_p50d", 7, 0),
        ("hub_cd_db", "N174A", "a3d_p50d", 9, 0),
        ("hub_cd_db", "N174A", "a3d_p50d", 11, 0),
        ("hub_cd_db", "N174A", "hub_3hb_d2", 9, 1),
        ("hub_cd_db", "N174A", "hub_3hb_d3", 9, 0),
        ("hub_cd_db", "R144S", "a3d_p50d", 7, 0),
        ("hub_cd_db", "R144S", "a3d_p50d", 9, 1),
        ("hub_cd_db", "R144S", "a3d_p50d", 11, 0),
        ("hub_cd_db", "R144S", "hub_3hb_d2", 9, 1),
        ("hub_cd_db", "R144S", "hub_3hb_d3", 11, 0),
        ("hub_cd_db", "K176A", "a3d_p50d", 9, 0),
        ("hub_cd_db", "K176A", "hub_3hb_d2", 11, 1),
        ("hub_cd_db", "K176A", "hub_3hb_d3", 7, 1),
        # hub_bc_cd: Gal-L (#1) at N-term -> h1 -> 3HB -> h2 -> Gal-M -> h3 -> Gal-N(Δ113-117)
        ("hub_bc_cd", "N174A", "a3d_p50d", 9, 0),
        ("hub_bc_cd", "N174A", "hub_3hb_d2", 11, 0),
        ("hub_bc_cd", "N174A", "hub_3hb_d3", 7, 1),
        ("hub_bc_cd", "R144S", "a3d_p50d", 9, 1),
        ("hub_bc_cd", "R144S", "hub_3hb_d3", 11, 1),
        ("hub_bc_cd", "K176A", "a3d_p50d", 11, 0),
        # hub_ins_m: Gal-L (#1) -> h1 -> H1-H2 -> h2a -> Gal-M -> h2b -> H3 -> h3 -> Gal-N(Δ113-117)
        ("hub_ins_m", "N174A", "a3d_p50d", 9, 0),
        ("hub_ins_m", "R144S", "a3d_p50d", 9, 0),
        ("hub_ins_m", "K176A", "hub_3hb_d3", 9, 1),
    ]

    cands: list[dict[str, Any]] = []
    for topo, mut_name, hub_name, hlen, hvar in specs:
        rep1 = _make_gal3_repeat(repeat_num=1, mutant_name=mut_name, trim_delta_113_117=False, diversify_surface=False)
        rep2 = _make_gal3_repeat(repeat_num=2, mutant_name=mut_name, trim_delta_113_117=False, diversify_surface=True)
        rep3 = _make_gal3_repeat(repeat_num=3, mutant_name=mut_name, trim_delta_113_117=True, diversify_surface=True)

        hub_spec = RIGID_3HB_HUBS[hub_name]
        hub_seq = str(hub_spec["sequence"])
        h_seq = RIGID_HINGES[hlen][hvar]
        h_alt = RIGID_HINGES[hlen][1 - hvar]

        if topo == "hub_cd_db":
            segs = [
                rep2,
                {"kind": "linker", "sequence": h_seq},
                {"kind": "hub", "sequence": hub_seq},
                {"kind": "linker", "sequence": h_alt},
                rep3,
                {"kind": "linker", "sequence": h_seq},
                rep1,
            ]
        elif topo == "hub_bc_cd":
            segs = [
                rep1,
                {"kind": "linker", "sequence": h_seq},
                {"kind": "hub", "sequence": hub_seq},
                {"kind": "linker", "sequence": h_alt},
                rep2,
                {"kind": "linker", "sequence": h_seq},
                rep3,
            ]
        elif topo == "hub_ins_m":
            split = int(hub_spec["h1_h2_end"])
            segs = [
                rep1,
                {"kind": "linker", "sequence": h_seq},
                {"kind": "hub", "sequence": hub_seq[:split]},
                {"kind": "linker", "sequence": RIGID_HINGES[7][0]},
                rep2,
                {"kind": "linker", "sequence": RIGID_HINGES[7][1]},
                {"kind": "hub", "sequence": hub_seq[split:]},
                {"kind": "linker", "sequence": h_alt},
                rep3,
            ]
        else:
            raise ValueError(f"Unknown Track 15-A topology: {topo!r}")

        hub_short = "3hbd2" if hub_name == "hub_3hb_d2" else ("3hbd3" if hub_name == "hub_3hb_d3" else "a3d")
        cid = f"w15_15a_{mut_name.lower()}_{topo}_{hub_short}_h{hlen}v{hvar}"
        cands.append(
            _assemble_segments_to_candidate(
                cand_id=cid,
                track="track_15a_single_chain_trivalent",
                topology=topo,
                gal3_mutant=mut_name,
                hinge_len=hlen,
                hub_name=hub_name,
                segments=segs,
                gal3_msa_json=gal3_msa_json,
                extra_meta={"rep2_div_muts": rep2["surface_mutations"], "rep3_div_muts": rep3["surface_mutations"]},
            )
        )
    return cands


# ---------------------------------------------------------------------------
# Track 15-B1: Argon's 0-Clash 79-aa 099_E55Q_R27Q Attenuation Ladder (12 designs)
# ---------------------------------------------------------------------------
def _load_099_unpaired_msa(msa_json_099: Path | None = None) -> tuple[str, list[int]]:
    """Extract real 79-aa MSA for `v3b_s4s5_099_sa_s15_3_E55Q_R27Q` when present on work, else single-query fallback."""
    if msa_json_099 is not None and msa_json_099.exists():
        data = json.loads(msa_json_099.read_text(encoding="utf-8"))
        for ent in data.get("sequences", []):
            prot = ent.get("protein")
            if prot and str(prot.get("sequence", "")).strip() == ANCHOR_099_WT_SEQ:
                a3m = str(prot.get("unpairedMsa") or f">099\n{ANCHOR_099_WT_SEQ}\n")
                return a3m, []
    return f">099_wt\n{ANCHOR_099_WT_SEQ}\n", []


def build_track15b1_candidates(
    *,
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
    msa_json_099: Path | None = DEFAULT_099_MSA_JSON,
) -> list[dict[str, Any]]:
    """Build 15 Track 15-B1 quadrivalent single-chain candidates spanning 3-tier `099` ladder, `4-8 aa` linkers & termini."""
    a3m_099, _ = _load_099_unpaired_msa(msa_json_099)
    cands: list[dict[str, Any]] = []
    # (tier_name, gal3_mutant, linker_name, hub_name, attach_mode)
    # attach_mode="nterm_b": [099-tier] -> [linker] -> [Gal-L -> 3HB -> Gal-M -> Gal-N]
    # attach_mode="cterm_b": [Gal-M -> 3HB -> Gal-N -> Gal-L] -> [linker] -> [099-tier]
    specs_15b1: list[tuple[str, str, str, str, str]] = [
        ("T2_s4a", "N174A", "L6_GS", "a3d_p50d", "nterm_b"),
        ("T2_s4a", "R144S", "L8_GS", "a3d_p50d", "nterm_b"),
        ("T2_s4b", "N174A", "L6_EA", "a3d_p50d", "nterm_b"),
        ("T2_s4b", "R144S", "L4_GS", "hub_3hb_d2", "nterm_b"),
        ("T4_s4a", "N174A", "L6_GS", "a3d_p50d", "nterm_b"),
        ("T4_s4a", "R144S", "L8_GS", "a3d_p50d", "nterm_b"),
        ("T4_s4a", "K176A", "L6_EA", "hub_3hb_d3", "nterm_b"),
        ("T4_s4a", "N174A", "L8_GS", "a3d_p50d", "cterm_b"),
        ("T4_s4b", "N174A", "L6_GS", "hub_3hb_d2", "nterm_b"),
        ("T4_s4b", "R144S", "L6_EA", "a3d_p50d", "nterm_b"),
        ("T6_s4a", "N174A", "L6_GS", "a3d_p50d", "nterm_b"),
        ("T6_s4a", "R144S", "L8_GS", "hub_3hb_d3", "nterm_b"),
        ("T6_s4a", "N174A", "L8_GS", "a3d_p50d", "cterm_b"),
        ("T6_s4b", "N174A", "L4_GS", "a3d_p50d", "nterm_b"),
        ("T6_s4b", "R144S", "L6_EA", "hub_3hb_d2", "nterm_b"),
    ]
    for tier_name, mut_name, link_name, hub_name, attach_mode in specs_15b1:
        tier_spec = ANCHOR_099_LADDER_TIERS[tier_name]
        muts_0based = [(int(p1) - 1, wt, mut) for p1, wt, mut in tier_spec["muts_1based"]]
        seq_099, mask_099 = _apply_0based_muts(ANCHOR_099_WT_SEQ, muts_0based)
        hyg099 = check_ecoli_and_de_novo_hygiene(seq_099, label=f"099_{tier_name}")
        if not hyg099["hygiene_ok"]:
            raise ValueError(f"099 attenuation tier {tier_name} failed hygiene: {hyg099}")

        rep1 = _make_gal3_repeat(repeat_num=1, mutant_name=mut_name, trim_delta_113_117=False, diversify_surface=False)
        rep2 = _make_gal3_repeat(repeat_num=2, mutant_name=mut_name, trim_delta_113_117=False, diversify_surface=True)
        rep3 = _make_gal3_repeat(repeat_num=3, mutant_name=mut_name, trim_delta_113_117=True, diversify_surface=True)
        hub_seq = str(RIGID_3HB_HUBS[hub_name]["sequence"])
        link_seq = FUSION_LINKERS_4_8AA[link_name]
        hinge_seq = RIGID_HINGES[9][0]
        dom_099 = {
            "kind": "msa_domain",
            "repeat_tag": f"s4_099_{tier_name}",
            "sequence": seq_099,
            "msa_a3m": a3m_099,
            "mask_local_idx0": mask_099,
        }

        if attach_mode == "nterm_b":
            segs = [
                dom_099,
                {"kind": "linker", "sequence": link_seq},
                rep1,
                {"kind": "linker", "sequence": hinge_seq},
                {"kind": "hub", "sequence": hub_seq},
                {"kind": "linker", "sequence": RIGID_HINGES[9][1]},
                rep2,
                {"kind": "linker", "sequence": hinge_seq},
                rep3,
            ]
            topo = "quad_099_bc_cd"
            cid = f"w15_15b1_099_{tier_name.lower()}_{mut_name.lower()}_{link_name.lower()}"
        else:
            segs = [
                rep2,
                {"kind": "linker", "sequence": hinge_seq},
                {"kind": "hub", "sequence": hub_seq},
                {"kind": "linker", "sequence": RIGID_HINGES[9][1]},
                rep3,
                {"kind": "linker", "sequence": hinge_seq},
                rep1,
                {"kind": "linker", "sequence": link_seq},
                dom_099,
            ]
            topo = "quad_cd_db_099"
            cid = f"w15_15b1_099_{tier_name.lower()}_{mut_name.lower()}_{link_name.lower()}_cterm"

        cands.append(
            _assemble_segments_to_candidate(
                cand_id=cid,
                track="track_15b1_099_ladder",
                topology=topo,
                gal3_mutant=mut_name,
                hinge_len=9,
                hub_name=hub_name,
                segments=segs,
                gal3_msa_json=gal3_msa_json,
                extra_meta={
                    "anchor_099_tier": tier_name,
                    "anchor_099_n_muts": int(tier_spec["n_mut"]),
                    "anchor_099_muts": [f"{wt}{p1}{mut}" for p1, wt, mut in tier_spec["muts_1based"]],
                    "anchor_linker": link_name,
                    "anchor_attach_mode": attach_mode,
                    "anchor_sequence": seq_099,
                    "bare_s4s5_target_iptm_max": 0.30,
                },
            )
        )
    return cands


# ---------------------------------------------------------------------------
# Contiguous Full-CTLD+Sushi4-5 + Trimer + A3G3F mmCIF Writer & RFD4-Proteina Helpers
# (ZERO RFD3 — 100% AtomWorks + check_annotated_cif.py + inspect_cif.py!)
# ---------------------------------------------------------------------------
def _extract_contiguous_factorc_410_726(
    seed104_cif: Path,
    full_bare_cif: Path,
) -> list[tuple[int, str, list[tuple[str, str, np.ndarray]]]]:
    """Build contiguous mature `410..726` Factor C Chain A (`410..548` CTLD Kabsch-aligned + `549..726` Sushi 4-5 8x SER)."""
    cx_s104 = structure.load_structure(seed104_cif, target_chain="A", binder_chain="B")
    cx_fb = structure.load_structure(full_bare_cif, target_chain="A", binder_chain="A")
    a_s45 = cx_s104.all_chains["A"]
    a_fb = cx_fb.all_chains["A"]

    ca_fb_s4 = np.asarray([a_fb._atom_coord(r - 1, "CA") for r in range(549, 633)], dtype=np.float64)
    ca_s104_s4 = np.asarray([a_s45._atom_coord(r - 549, "CA") for r in range(549, 633)], dtype=np.float64)
    rot, mc, tc = structure.kabsch_align(ca_fb_s4, ca_s104_s4)

    out_res: list[tuple[int, str, list[tuple[str, str, np.ndarray]]]] = []
    # CTLD 410..548 from full_bare aligned onto seed-104 frame
    for r_idx, (rn, rid) in enumerate(zip(a_fb.resnames, a_fb.resids)):
        rnum = int(rid)
        if not (410 <= rnum <= 548):
            continue
        atoms_r: list[tuple[str, str, np.ndarray]] = []
        for idx in np.nonzero(a_fb.atom_res == r_idx)[0]:
            xyz_al = (a_fb.xyz[idx] - mc) @ rot + tc
            atoms_r.append((str(a_fb.elements[idx]).upper(), str(a_fb.atom_names[idx]).strip(), xyz_al))
        out_res.append((rnum, str(rn).upper(), atoms_r))

    # Sushi 4-5 549..726 (8x SER) from seed-104
    for r_idx, (rn, rid) in enumerate(zip(a_s45.resnames, a_s45.resids)):
        rnum = int(rid) + 548 if int(rid) <= 200 else int(rid)
        atoms_r = [
            (str(a_s45.elements[idx]).upper(), str(a_s45.atom_names[idx]).strip(), a_s45.xyz[idx])
            for idx in np.nonzero(a_s45.atom_res == r_idx)[0]
        ]
        out_res.append((rnum, str(rn).upper(), atoms_r))
    return out_res


def _write_raw_multi_chain_glyco_cif(
    out_cif: Path,
    *,
    protein_chains: Sequence[tuple[str, Sequence[tuple[int, str, list[tuple[str, str, np.ndarray]]]]]],
    glycan_chains: Mapping[str, structure.ChainAtoms],
    glycan_anchor_resid: int = 599,
) -> dict[str, Any]:
    """Write standard raw mmCIF with intact protein chains, A3G3F sugars (`E..P`), and `_struct_conn` bonds."""
    lines: list[str] = [
        f"data_{out_cif.stem}",
        "#",
        f"_entry.id {out_cif.stem}",
        "#",
        "loop_",
        "_entity.id",
        "_entity.type",
    ]
    n_prot = len(protein_chains)
    for eid in range(1, n_prot + 1):
        lines.append(f"{eid} polymer")
    gly_eids = {cid: n_prot + i + 1 for i, cid in enumerate(A3G3F_CHAIN_IDS)}
    for cid in A3G3F_CHAIN_IDS:
        lines.append(f"{gly_eids[cid]} non-polymer")

    lines.extend(
        [
            "#",
            "loop_",
            "_entity_poly.entity_id",
            "_entity_poly.type",
            "_entity_poly.nstd_linkage",
            "_entity_poly.nstd_monomer",
            "_entity_poly.pdbx_seq_one_letter_code",
            "_entity_poly.pdbx_strand_id",
        ]
    )
    for eid, (cid, res_list) in enumerate(protein_chains, start=1):
        seq1 = "".join(w14b.AA3_TO_1.get(comp, "X") for _, comp, _ in res_list)
        lines.append(f"{eid} polypeptide(L) no no {seq1} {cid}")

    lines.extend(["#", "loop_", "_entity_poly_seq.entity_id", "_entity_poly_seq.hetero", "_entity_poly_seq.mon_id", "_entity_poly_seq.num"])
    for eid, (_cid, res_list) in enumerate(protein_chains, start=1):
        for seq_num, (_rnum, comp, _atoms) in enumerate(res_list, start=1):
            lines.append(f"{eid} n {comp} {seq_num}")

    # Covalent bonds: intra-chain SG-SG disulfides + glycosidic bonds (A:599 ND2 -> E:C1 + A3G3F tree)
    lines.extend(
        [
            "#",
            "loop_",
            "_struct_conn.id",
            "_struct_conn.conn_type_id",
            "_struct_conn.ptnr1_label_asym_id",
            "_struct_conn.ptnr1_label_comp_id",
            "_struct_conn.ptnr1_label_seq_id",
            "_struct_conn.ptnr1_label_atom_id",
            "_struct_conn.ptnr1_auth_asym_id",
            "_struct_conn.ptnr1_auth_seq_id",
            "_struct_conn.ptnr2_label_asym_id",
            "_struct_conn.ptnr2_label_comp_id",
            "_struct_conn.ptnr2_label_seq_id",
            "_struct_conn.ptnr2_label_atom_id",
            "_struct_conn.ptnr2_auth_asym_id",
            "_struct_conn.ptnr2_auth_seq_id",
        ]
    )
    conn_idx = 1
    # Disulfides on protein chains (e.g. Factor C CTLD + Sushi 4-5 native S-S)
    for cid, res_list in protein_chains:
        cys_sg: list[tuple[int, int, np.ndarray]] = []
        for seq_num, (rnum, comp, atoms_r) in enumerate(res_list, start=1):
            if comp == "CYS":
                for _el, an, xyz in atoms_r:
                    if an == "SG":
                        cys_sg.append((seq_num, rnum, xyz))
        for i in range(len(cys_sg)):
            for j in range(i + 1, len(cys_sg)):
                if float(np.linalg.norm(cys_sg[i][2] - cys_sg[j][2])) <= 2.6:
                    s1, r1, _ = cys_sg[i]
                    s2, r2, _ = cys_sg[j]
                    lines.append(
                        f"disulf{conn_idx} disulf {cid} CYS {s1} SG {cid} {r1} {cid} CYS {s2} SG {cid} {r2}"
                    )
                    conn_idx += 1

    # Protein-glycan bond A:<anchor> ND2 -> E:1 C1
    a_seq_map = {rnum: seq_n for seq_n, (rnum, _, _) in enumerate(protein_chains[0][1], start=1)}
    anc_seq = a_seq_map.get(glycan_anchor_resid)
    if anc_seq is not None and "E" in glycan_chains:
        lines.append(
            f"covale{conn_idx} covale A ASN {anc_seq} ND2 A {glycan_anchor_resid} E NAG . C1 E 1"
        )
        conn_idx += 1
    for p_c, p_a, c_c, c_a in A3G3F_COVALENT_BONDS:
        if p_c in glycan_chains and c_c in glycan_chains:
            p_comp = str(glycan_chains[p_c].resnames[0]).upper()
            c_comp = str(glycan_chains[c_c].resnames[0]).upper()
            lines.append(
                f"covale{conn_idx} covale {p_c} {p_comp} . {p_a} {p_c} 1 {c_c} {c_comp} . {c_a} {c_c} 1"
            )
            conn_idx += 1

    lines.extend(
        [
            "#",
            "loop_",
            "_atom_site.group_PDB",
            "_atom_site.id",
            "_atom_site.type_symbol",
            "_atom_site.label_atom_id",
            "_atom_site.label_alt_id",
            "_atom_site.label_comp_id",
            "_atom_site.label_asym_id",
            "_atom_site.label_entity_id",
            "_atom_site.label_seq_id",
            "_atom_site.pdbx_PDB_ins_code",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
            "_atom_site.occupancy",
            "_atom_site.B_iso_or_equiv",
            "_atom_site.pdbx_formal_charge",
            "_atom_site.auth_seq_id",
            "_atom_site.auth_comp_id",
            "_atom_site.auth_asym_id",
            "_atom_site.pdbx_PDB_model_num",
        ]
    )
    atom_id = 1
    for eid, (cid, res_list) in enumerate(protein_chains, start=1):
        for seq_num, (rnum, comp, atoms_r) in enumerate(res_list, start=1):
            for el, an, xyz in atoms_r:
                lines.append(
                    f"ATOM {atom_id} {el} {an} . {comp} {cid} {eid} {seq_num} ? "
                    f"{xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 1.00 0.00 0 {rnum} {comp} {cid} 1"
                )
                atom_id += 1
    for cid in A3G3F_CHAIN_IDS:
        g_ch = glycan_chains.get(cid)
        if g_ch is None or len(g_ch.xyz) == 0:
            continue
        eid = gly_eids[cid]
        comp = str(g_ch.resnames[0]).upper()
        for idx in range(len(g_ch.xyz)):
            el = str(g_ch.elements[idx]).upper()
            an = str(g_ch.atom_names[idx]).strip()
            xyz = g_ch.xyz[idx]
            lines.append(
                f"HETATM {atom_id} {el} {an} . {comp} {cid} {eid} . ? "
                f"{xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 1.00 0.00 0 1 {comp} {cid} 1"
            )
            atom_id += 1
    lines.append("#")
    out_cif.parent.mkdir(parents=True, exist_ok=True)
    out_cif.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Enforce W11-58 covalent check immediately on emitted raw CIF
    cx_v = structure.load_structure(out_cif, target_chain="A", binder_chain="A", glycan_chain_ids=None)
    cov_v = w14b.check_covalent_glycan_bonds(cx_v, max_bond_A=2.2)
    if int(cov_v["n_broken_glycan_bonds"]) > 0:
        raise ValueError(f"Generated raw CIF {out_cif} broke W11-58 glycan bond: {cov_v['broken_bonds']}")
    return {"raw_cif": str(out_cif), "total_atoms": atom_id - 1, "glycan_check": cov_v}


def build_wave15_rfd4_atomworks_script(
    *,
    raw_cif: Path,
    out_annotated_cif: Path,
    hotspots_chain_a: Sequence[int],
    expandable_spec: Mapping[str, Any],
    chain_a_mature_start: int = 410,
) -> str:
    """Author RFD4-Proteina AtomWorks `ANNOTATED_CIF` (`C_CRD`, `C_SEQ`, `C_IDX`, `C_HOT` strictly Chain A, 0 `?` charge)."""
    hot_mature = [int(r) for r in hotspots_chain_a]
    if any(r not in range(410, 727) for r in hot_mature):
        raise ValueError(f"Hotspots MUST lie on Factor C Chain A (410..726), got {hot_mature}")
    # AtomWorks DISTILLATION indexes Chain A sequentially (label_seq_id 1..317 = mature 410..726)
    hot_list = [r - int(chain_a_mature_start) + 1 for r in hot_mature]
    exp_dict = dict(expandable_spec)
    return f"""
import json, pathlib, numpy as np
import biotite.structure.io.pdbx as pdbx
import rfproteina.conditions  # noqa: F401
from atomworks.enums import ChainType
from atomworks.io import parse
from atomworks.io.transforms.atom_array import add_id_and_entity_annotations, add_iid_annotations
from atomworks.io.utils.annotator import ensure_annotations
from atomworks.io.utils.atom_array_plus import as_atom_array_plus
from atomworks.io.utils.io_utils import to_cif_file
from atomworks.ml.conditions import C_CRD, C_IDX, C_SEQ
from atomworks.ml.utils.expandable_segment import insert_expandable_segment
from rfproteina.conditions import C_CRDGRP, C_HOT
from rfproteina.conditions_reporting import sync_index_groups
from rfproteina.utils.parse_presets import ANNOTATED_CIF, DISTILLATION

raw_cif = pathlib.Path({str(raw_cif)!r})
out_cif = pathlib.Path({str(out_annotated_cif)!r})
out_cif.parent.mkdir(parents=True, exist_ok=True)
exp = {exp_dict!r}

parsed = parse(str(raw_cif), config=DISTILLATION)
aa = as_atom_array_plus(parsed["assemblies"]["1"][0])
ensure_annotations(aa, "is_protein", "is_ligand", "is_res_start")

# Fix all existing receptor/Gal-3/A3G3F atoms globally (CoordinateGroup=0, ZERO InternalCoordinate=1!)
C_CRD.set_annotation_from_ground_truth(aa, np.ones(len(aa), dtype=bool))
C_SEQ.set_annotation_from_ground_truth(aa, np.ones(len(aa), dtype=bool))
C_IDX.set_annotation(aa, np.ones(len(aa), dtype=bool))

hot_res = {hot_list!r}
hot_mask = (aa.chain_id == "A") & np.isin(aa.res_id, hot_res) & (np.char.upper(aa.element.astype(str)) != "H")
assert int(hot_mask.sum()) > 0, f"Matched 0 hotspot atoms on Chain A for {{hot_res}}"
# Enforce 0 ligand/glycan hotspots!
assert not bool((hot_mask & aa.is_ligand).any()), "W11-58: ligand/core-Fuc hotspots strictly forbidden!"
C_HOT.set_annotation(aa, hot_mask)

if bool(exp.get("new_chain", False)):
    aa = insert_expandable_segment(
        aa,
        seg_min=int(exp["seg_min"]),
        seg_max=int(exp["seg_max"]),
        new_chain=True,
        new_chain_id=str(exp["new_chain_id"]),
        new_chain_type=ChainType.POLYPEPTIDE_L,
    )
else:
    anchor_chain = str(exp.get("anchor_chain", "B"))
    anchor_resid = int(exp["anchor_resid"])
    ins_before = bool(exp.get("insert_before", True))
    idxs = np.flatnonzero((aa.chain_id == anchor_chain) & (aa.res_id == anchor_resid))
    assert len(idxs) > 0, f"Missing anchor {{anchor_chain}}:{{anchor_resid}}"
    anchor_idx = int(idxs[0] if ins_before else idxs[-1])
    aa = insert_expandable_segment(
        aa,
        seg_min=int(exp["seg_min"]),
        seg_max=int(exp["seg_max"]),
        atom_idx=anchor_idx,
        insert_before=ins_before,
        new_chain=False,
    )

charges = np.zeros(len(aa), dtype=int)
aa.set_annotation("charge", charges)
aa = add_id_and_entity_annotations(aa, overwrite=True)
aa = add_iid_annotations(aa, overwrite=True)
sync_index_groups(aa, preserve_manual_edits=True)

to_cif_file(aa, str(out_cif), save_standard_annotations=True, chain_disambiguation="chain_iid")
cf = pdbx.CIFFile.read(str(out_cif))
atom_site = cf.block["atom_site"]
fc = atom_site["pdbx_formal_charge"].as_array(str).copy()
fc = np.where(np.isin(fc, ["?", ".", ""]), "0", fc)
atom_site["pdbx_formal_charge"] = pdbx.CIFColumn(pdbx.CIFData(fc))
cf.write(str(out_cif))

reloaded = as_atom_array_plus(parse(str(out_cif), config=ANNOTATED_CIF)["assemblies"]["1"][0])
ensure_annotations(reloaded, "is_ligand")
cg_arr = C_CRDGRP.annotation(reloaded, default="generate")
assert int((cg_arr == 1).sum()) == 0, "CoordinateGroup=1 (InternalCoordinate) must be 0!"
hot_after = C_HOT.mask(reloaded, default="generate")
assert not bool((hot_after & reloaded.is_ligand).any()), "Ligand hotspots leaked into reloaded CIF!"
print("ATOMWORKS_W15_JSON=" + json.dumps({{
    "out_cif": str(out_cif),
    "total_atoms": len(reloaded),
    "c_crd_atoms": int(C_CRD.mask(reloaded, default="generate").sum()),
    "c_hot_atoms": int(hot_after.sum()),
    "chains": [str(x) for x in np.unique(reloaded.chain_id)],
}}))
""".lstrip()


def prepare_track15b2_and_15c1_rfd4_inputs(
    *,
    out_dir: Path,
    seed104_cif: Path = DEFAULT_SEED104_CIF,
    full_bare_cif: Path | None = None,
) -> dict[str, Any]:
    """Build raw mmCIFs + AtomWorks scripts + RFD4-Proteina YAML specs for Track 15-B2 and Track 15-C1 (ZERO RFD3!)."""
    fb_cif = w14.resolve_full_bare_cif(full_bare_cif)
    cx_s104 = structure.load_structure(seed104_cif, target_chain="A", binder_chain="B")
    gly_chains = {cid: cx_s104.all_chains[cid] for cid in A3G3F_CHAIN_IDS if cid in cx_s104.all_chains}
    if len(gly_chains) != 12:
        raise ValueError(f"Expected 12 A3G3F glycan chains E..P in {seed104_cif}, got {len(gly_chains)}")

    chain_a_410_726 = _extract_contiguous_factorc_410_726(seed104_cif, fb_cif)

    def _collect_chain_res(ch: structure.ChainAtoms, lo: int, hi: int, *, skip: set[int] = frozenset()) -> list[tuple[int, str, list[tuple[str, str, np.ndarray]]]]:
        out: list[tuple[int, str, list[tuple[str, str, np.ndarray]]]] = []
        for r_idx, (rn, rid) in enumerate(zip(ch.resnames, ch.resids)):
            rnum = int(rid)
            if not (lo <= rnum <= hi) or rnum in skip:
                continue
            atoms_r = [
                (str(ch.elements[idx]).upper(), str(ch.atom_names[idx]).strip(), ch.xyz[idx])
                for idx in np.nonzero(ch.atom_res == r_idx)[0]
            ]
            out.append((rnum, str(rn).upper(), atoms_r))
        return out

    b_1_138 = _collect_chain_res(cx_s104.all_chains["B"], 1, 138)
    c_1_138 = _collect_chain_res(cx_s104.all_chains["C"], 1, 138)
    # Δ113-117 on D -> local 6..138 (renumbered 1..133 so contiguous 0 res_id_gap!)
    d_6_138_raw = _collect_chain_res(cx_s104.all_chains["D"], 6, 138)
    d_1_133 = [(i, comp, atoms) for i, (_old, comp, atoms) in enumerate(d_6_138_raw, start=1)]

    rfd4_dir = out_dir / "rfd4_inputs"
    rfd4_dir.mkdir(parents=True, exist_ok=True)
    recipes: dict[str, dict[str, Any]] = {}

    # 1) Track 15-B2: Fresh 65-75 aa polar Sushi 4 miniprotein (new Chain Q)
    raw_15b2 = rfd4_dir / "raw_15b2_sushi4_miniprotein.cif"
    ann_15b2 = rfd4_dir / "ann_15b2_sushi4_miniprotein.cif"
    spec_15b2 = rfd4_dir / "spec_15b2_sushi4_miniprotein.yaml"
    aw_15b2 = rfd4_dir / "author_15b2.py"
    raw_m_15b2 = _write_raw_multi_chain_glyco_cif(
        raw_15b2,
        protein_chains=[("A", chain_a_410_726), ("B", b_1_138), ("C", c_1_138), ("D", d_1_133)],
        glycan_chains=gly_chains,
    )
    aw_15b2.write_text(
        build_wave15_rfd4_atomworks_script(
            raw_cif=raw_15b2,
            out_annotated_cif=ann_15b2,
            hotspots_chain_a=TRACK15B2_SUSHI4_HOTSPOTS,
            expandable_spec={"new_chain": True, "new_chain_id": "Q", "seg_min": 65, "seg_max": 75},
        ),
        encoding="utf-8",
    )
    spec_15b2.write_text(f"w15_15b2_s4_mini:\n  input: {ann_15b2}\n  input_as_annotated_cif: true\n", encoding="utf-8")
    recipes["15b2_s4_miniprotein"] = {
        "track": "track_15b2_rfd4_s4_miniprotein",
        "raw_cif": str(raw_15b2),
        "annotated_cif": str(ann_15b2),
        "author_script": str(aw_15b2),
        "spec_yaml": str(spec_15b2),
        "design_chain": "Q",
        "hotspots_chain_a": list(TRACK15B2_SUSHI4_HOTSPOTS),
        "raw_meta": raw_m_15b2,
    }

    # 2) Track 15-C1 Recipe 1: Asymmetric 25-40 aa polar Sushi 4 foot replacing B:54..57 (B:53 E165 frozen!)
    raw_15c_loop = rfd4_dir / "raw_15c1_loop54_57.cif"
    ann_15c_loop = rfd4_dir / "ann_15c1_loop54_57.cif"
    spec_15c_loop = rfd4_dir / "spec_15c1_loop54_57.yaml"
    aw_15c_loop = rfd4_dir / "author_15c1_loop54_57.py"
    # Re-index B:1..53 -> 1..53, B:58..138 -> 54..134 (0 gap before expandable insertion!)
    b_loop_split = [(r, c, a) for r, c, a in b_1_138 if r <= 53] + [
        (r - 4, c, a) for r, c, a in b_1_138 if r >= 58
    ]
    raw_m_loop = _write_raw_multi_chain_glyco_cif(
        raw_15c_loop,
        protein_chains=[("A", chain_a_410_726), ("B", b_loop_split), ("C", c_1_138), ("D", d_1_133)],
        glycan_chains=gly_chains,
    )
    aw_15c_loop.write_text(
        build_wave15_rfd4_atomworks_script(
            raw_cif=raw_15c_loop,
            out_annotated_cif=ann_15c_loop,
            hotspots_chain_a=TRACK15C1_SUSHI4_HOTSPOTS,
            expandable_spec={
                "new_chain": False,
                "anchor_chain": "B",
                "anchor_resid": 54,
                "insert_before": True,
                "seg_min": 25,
                "seg_max": 40,
            },
        ),
        encoding="utf-8",
    )
    spec_15c_loop.write_text(
        f"w15_15c1_loop54_57:\n  input: {ann_15c_loop}\n  input_as_annotated_cif: true\n", encoding="utf-8"
    )
    recipes["15c1_loop54_57"] = {
        "track": "track_15c1_rfd4_asym_foot",
        "raw_cif": str(raw_15c_loop),
        "annotated_cif": str(ann_15c_loop),
        "author_script": str(aw_15c_loop),
        "spec_yaml": str(spec_15c_loop),
        "design_chain": "B",
        "frozen_b_n_prefix": 53,
        "frozen_b_c_suffix": 81,
        "hotspots_chain_a": list(TRACK15C1_SUSHI4_HOTSPOTS),
        "raw_meta": raw_m_loop,
    }

    # 3) Track 15-C1 Recipe 2: Asymmetric 25-38 aa polar Sushi 4 foot appended to C-term of Subunit #1 (B:1..138 frozen!)
    raw_15c_cterm = rfd4_dir / "raw_15c1_cterm_foot.cif"
    ann_15c_cterm = rfd4_dir / "ann_15c1_cterm_foot.cif"
    spec_15c_cterm = rfd4_dir / "spec_15c1_cterm_foot.yaml"
    aw_15c_cterm = rfd4_dir / "author_15c1_cterm_foot.py"
    raw_m_cterm = _write_raw_multi_chain_glyco_cif(
        raw_15c_cterm,
        protein_chains=[("A", chain_a_410_726), ("B", b_1_138), ("C", c_1_138), ("D", d_1_133)],
        glycan_chains=gly_chains,
    )
    aw_15c_cterm.write_text(
        build_wave15_rfd4_atomworks_script(
            raw_cif=raw_15c_cterm,
            out_annotated_cif=ann_15c_cterm,
            hotspots_chain_a=TRACK15C1_SUSHI4_HOTSPOTS,
            expandable_spec={
                "new_chain": False,
                "anchor_chain": "B",
                "anchor_resid": 138,
                "insert_before": False,
                "seg_min": 25,
                "seg_max": 38,
            },
        ),
        encoding="utf-8",
    )
    spec_15c_cterm.write_text(
        f"w15_15c1_cterm_foot:\n  input: {ann_15c_cterm}\n  input_as_annotated_cif: true\n", encoding="utf-8"
    )
    recipes["15c1_cterm_foot"] = {
        "track": "track_15c1_rfd4_asym_foot",
        "raw_cif": str(raw_15c_cterm),
        "annotated_cif": str(ann_15c_cterm),
        "author_script": str(aw_15c_cterm),
        "spec_yaml": str(spec_15c_cterm),
        "design_chain": "B",
        "frozen_b_n_prefix": 138,
        "frozen_b_c_suffix": 0,
        "hotspots_chain_a": list(TRACK15C1_SUSHI4_HOTSPOTS),
        "raw_meta": raw_m_cterm,
    }
    return recipes


def run_atomworks_author_and_validate_recipes(
    recipes: Mapping[str, Mapping[str, Any]],
    *,
    rfd4_py: Path = DEFAULT_RFD4_PY,
    check_script: Path = DEFAULT_CHECK_SCRIPT,
    inspect_script: Path = DEFAULT_INSPECT_SCRIPT,
) -> dict[str, Any]:
    """Execute AtomWorks authoring + `check_annotated_cif.py` (`0 err, 0 note`) + `inspect_cif.py` on `work` CPU."""
    if not rfd4_py.exists():
        raise FileNotFoundError(f"rfd4 Python missing: {rfd4_py}")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["ALLOW_BIOTITE_CCD"] = "True"
    reports: dict[str, Any] = {}
    for name, rec in recipes.items():
        p_aw = subprocess.run([str(rfd4_py), str(rec["author_script"])], env=env, text=True, capture_output=True)
        if p_aw.returncode != 0:
            raise RuntimeError(f"AtomWorks author failed for {name}:\n{p_aw.stdout}\n{p_aw.stderr}")
        aw_meta: dict[str, Any] = {}
        for ln in p_aw.stdout.splitlines():
            if ln.startswith("ATOMWORKS_W15_JSON="):
                aw_meta = json.loads(ln.split("=", 1)[1])
                break
        ann_cif = Path(str(rec["annotated_cif"]))
        p_chk = subprocess.run([str(rfd4_py), str(check_script), str(ann_cif)], env=env, text=True, capture_output=True)
        parsed = rfd4f.parse_checker_output(p_chk.stdout)
        if p_chk.returncode != 0 or not parsed["clean_pass"]:
            raise RuntimeError(f"check_annotated_cif.py rejected {ann_cif}: {parsed}\n{p_chk.stdout}\n{p_chk.stderr}")
        p_ins = subprocess.run([str(rfd4_py), str(inspect_script), str(ann_cif)], env=env, text=True, capture_output=True)
        if p_ins.returncode != 0:
            raise RuntimeError(f"inspect_cif.py failed for {ann_cif}: {p_ins.stderr}")
        reports[name] = {"author_meta": aw_meta, "checker": parsed, "inspect_summary": p_ins.stdout.splitlines()[:15]}
    return reports


# ---------------------------------------------------------------------------
# Polar LigandMPNN Interface Bias & Command Builders (Tracks 15-B2 & 15-C1)
# ---------------------------------------------------------------------------
def build_polar_interface_mpnn_inputs(
    bb_struct: Path,
    *,
    design_chain: str,
    target_chain: str = "A",
    frozen_n_prefix: int = 0,
    frozen_c_suffix: int = 0,
    interface_dist_A: float = 5.5,
    max_cb_neighbors: int = 8,
    cb_neighbor_radius_A: float = 10.0,
    out_bias_json: Path,
) -> dict[str, Any]:
    """Generate `--bias_AA_per_residue` JSON (`-2.0` on `W,F,Y,I,L,M`) strictly on surface-exposed interface residues (`Cβ_neighbors < 8` AND `dist_to_target <= 5.5 Å`)."""
    cx = structure.load_structure(bb_struct, target_chain=target_chain, binder_chain=design_chain)
    t_ch = cx.all_chains[target_chain]
    b_ch = cx.all_chains[design_chain]
    rids = [int(r) for r in b_ch.resids]
    n_tot = len(rids)
    fixed_res_tokens: list[str] = []
    designed_idx: list[int] = []
    for i, rid in enumerate(rids):
        if i < int(frozen_n_prefix) or (int(frozen_c_suffix) > 0 and i >= n_tot - int(frozen_c_suffix)):
            fixed_res_tokens.append(f"{design_chain}{rid}")
        else:
            designed_idx.append(i)

    # Intra-chain Cβ neighbor count (within 10.0 Å) protects buried folding core (`Cβ_neighbors >= 8` -> 0.0 bias)
    cb_pts = b_ch.cb_or_ca_coords()
    cb_neighbors = np.zeros(n_tot, dtype=int)
    if len(cb_pts) == n_tot and n_tot > 0:
        d_cb = np.linalg.norm(cb_pts[:, None, :] - cb_pts[None, :, :], axis=-1)
        np.fill_diagonal(d_cb, np.inf)
        cb_neighbors = (d_cb <= float(cb_neighbor_radius_A)).sum(axis=1)

    bias_map: dict[str, dict[str, float]] = {}
    t_xyz = t_ch.xyz
    n_buried_protected = 0
    n_buried_near_target_protected = 0
    for i in designed_idx:
        pts_i = b_ch.xyz[b_ch.atom_res == i]
        if len(pts_i) == 0 or len(t_xyz) == 0:
            continue
        d_min = float(np.linalg.norm(pts_i[:, None, :] - t_xyz[None, :, :], axis=-1).min())
        is_buried = int(cb_neighbors[i]) >= int(max_cb_neighbors)
        if is_buried:
            n_buried_protected += 1
            if d_min <= float(interface_dist_A):
                n_buried_near_target_protected += 1
            continue
        if d_min <= float(interface_dist_A):
            bias_map[f"{design_chain}{rids[i]}"] = dict(INTERFACE_POLAR_NEGATIVE_BIAS)

    out_bias_json.parent.mkdir(parents=True, exist_ok=True)
    out_bias_json.write_text(json.dumps(bias_map, indent=2) + "\n", encoding="utf-8")
    return {
        "design_chain": design_chain,
        "n_total_res": n_tot,
        "n_designed_res": len(designed_idx),
        "n_fixed_res": len(fixed_res_tokens),
        "n_interface_biased_res": len(bias_map),
        "n_buried_protected_res": n_buried_protected,
        "n_buried_near_target_protected": n_buried_near_target_protected,
        "interface_dist_A": float(interface_dist_A),
        "max_cb_neighbors": int(max_cb_neighbors),
        "cb_neighbor_radius_A": float(cb_neighbor_radius_A),
        "fixed_residues_str": " ".join(fixed_res_tokens),
        "bias_json_path": str(out_bias_json),
    }


def build_polar_ligandmpnn_cmd(
    *,
    mpnn_py: Path = DEFAULT_MPNN_PY,
    mpnn_dir: Path = DEFAULT_MPNN_DIR,
    ckpt_path: Path = DEFAULT_LIG_MPNN_CKPT,
    pdb_path: Path,
    out_dir: Path,
    design_chain: str,
    bias_json_path: Path,
    fixed_residues_str: str = "",
    n_seqs: int = 8,
    temperature: float = 0.2,
    seed: int = 20261501,
    model_type: str = "ligand_mpnn",
) -> list[str]:
    """Build LigandMPNN/SolubleMPNN/ProteinMPNN command enforcing `--omit_AA CP` and surface-only interface bias."""
    mtype = str(model_type).strip().lower()
    if mtype == "ligand_mpnn":
        model_args = [
            "--model_type",
            "ligand_mpnn",
            "--checkpoint_ligand_mpnn",
            str(ckpt_path),
            "--ligand_mpnn_use_atom_context",
            "1",
            "--ligand_mpnn_use_side_chain_context",
            "1",
        ]
    elif mtype == "soluble_mpnn":
        model_args = [
            "--model_type",
            "soluble_mpnn",
            "--checkpoint_soluble_mpnn",
            str(ckpt_path),
        ]
    elif mtype == "protein_mpnn":
        model_args = [
            "--model_type",
            "protein_mpnn",
            "--checkpoint_protein_mpnn",
            str(ckpt_path),
        ]
    else:
        raise ValueError(f"Unsupported MPNN model_type {model_type!r}")

    cmd = [
        str(mpnn_py),
        str(mpnn_dir / "run.py"),
        *model_args,
        "--pdb_path",
        str(pdb_path),
        "--out_folder",
        str(out_dir),
        "--chains_to_design",
        str(design_chain),
        "--omit_AA",
        "CP",
        "--bias_AA_per_residue",
        str(bias_json_path),
        "--number_of_batches",
        "1",
        "--batch_size",
        str(int(n_seqs)),
        "--temperature",
        f"{float(temperature):.2f}",
        "--seed",
        str(int(seed)),
    ]
    if fixed_residues_str.strip():
        cmd.extend(["--fixed_residues", fixed_residues_str.strip()])
    return cmd


def build_polar_solublempnn_cmd(
    *,
    mpnn_py: Path = DEFAULT_MPNN_PY,
    mpnn_dir: Path = DEFAULT_MPNN_DIR,
    ckpt_path: Path = DEFAULT_SOL_MPNN_CKPT,
    pdb_path: Path,
    out_dir: Path,
    design_chain: str,
    bias_json_path: Path,
    fixed_residues_str: str = "",
    n_seqs: int = 8,
    temperature: float = 0.2,
    seed: int = 20261501,
) -> list[str]:
    """Convenience builder for core-preserving SolubleMPNN (`--omit_AA CP`, surface-only interface bias)."""
    return build_polar_ligandmpnn_cmd(
        mpnn_py=mpnn_py,
        mpnn_dir=mpnn_dir,
        ckpt_path=ckpt_path,
        pdb_path=pdb_path,
        out_dir=out_dir,
        design_chain=design_chain,
        bias_json_path=bias_json_path,
        fixed_residues_str=fixed_residues_str,
        n_seqs=n_seqs,
        temperature=temperature,
        seed=seed,
        model_type="soluble_mpnn",
    )


def _assemble_cctri_abc_candidate(
    *,
    cand_id: str,
    track: str,
    gal3_mutant: str,
    subunit1_segments: Sequence[Mapping[str, Any]],
    gal3_msa_json: Path,
    hinge_seq: str = CC_TRI_ABC_HINGE,
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a 3-chain orthogonal `CC-Tri-ABC` heterotrimer (Subunit #1 + unmodified Subunits #2-#3)."""
    seq_b = "".join(str(seg["sequence"]) for seg in subunit1_segments)
    native_pro_b: list[int] = []
    off = 0
    for seg in subunit1_segments:
        slen = len(str(seg["sequence"]))
        for p1 in seg.get("native_pro_positions_1based", ()):
            native_pro_b.append(off + int(p1))
        off += slen
    hyg_b = check_ecoli_and_de_novo_hygiene(
        seq_b, label=f"{cand_id}_chainB", native_pro_positions_1based=native_pro_b
    )
    if not hyg_b["hygiene_ok"]:
        raise ValueError(f"{cand_id} Chain B failed hygiene: {hyg_b}")

    msa_b = build_block_diagonal_gal3_3x_msa(gal3_msa_json, subunit1_segments, min_homologs=100)
    eff_hinge = str(hinge_seq)
    tail_c = eff_hinge + CC_TRI_ABC_SEQS["B"]
    tail_d = eff_hinge + CC_TRI_ABC_SEQS["C"]
    seq_c, unp_c, _, _ = w14b.build_gal3_chimeric_msa_fields(
        gal3_mut_key=gal3_mutant, tail_seq=tail_c, gal3_msa_json=gal3_msa_json
    )
    seq_d, unp_d, _, _ = w14b.build_gal3_chimeric_msa_fields(
        gal3_mut_key=gal3_mutant, tail_seq=tail_d, gal3_msa_json=gal3_msa_json
    )
    # Unmodified Gal-3 core (1..138) native Prolines + 0 Cys / 0 de novo Pro / 0 sequons across all 3 subunits
    gal_core_pro = [i + 1 for i, aa in enumerate(GAL3C_C173S_SEQ) if aa == "P"]
    hyg_c = check_ecoli_and_de_novo_hygiene(
        seq_c, label=f"{cand_id}_chainC", native_pro_positions_1based=gal_core_pro
    )
    hyg_d = check_ecoli_and_de_novo_hygiene(
        seq_d, label=f"{cand_id}_chainD", native_pro_positions_1based=gal_core_pro
    )
    if not hyg_c["hygiene_ok"] or not hyg_d["hygiene_ok"]:
        raise ValueError(f"{cand_id} Subunit #2/#3 failed hygiene: C={hyg_c}, D={hyg_d}")

    total_cys = int(hyg_b["n_cys"]) + int(hyg_c["n_cys"]) + int(hyg_d["n_cys"])
    total_de_novo_pro = int(hyg_b["n_pro_de_novo"]) + int(hyg_c["n_pro_de_novo"]) + int(hyg_d["n_pro_de_novo"])
    total_seq = int(hyg_b["n_sequons"]) + int(hyg_c["n_sequons"]) + int(hyg_d["n_sequons"])
    hyg_all = {
        "label": cand_id,
        "length": len(seq_b) + len(seq_c) + len(seq_d),
        "n_cys": total_cys,
        "n_pro_total": int(hyg_b["n_pro_total"]) + int(hyg_c["n_pro_total"]) + int(hyg_d["n_pro_total"]),
        "n_pro_de_novo": total_de_novo_pro,
        "n_sequons": total_seq,
        "hygiene_ok": (total_cys == 0 and total_de_novo_pro == 0 and total_seq == 0),
    }
    n_hom_c = w14b._count_a3m_homologs(unp_c)
    n_hom_d = w14b._count_a3m_homologs(unp_d)
    return {
        "cand_id": cand_id,
        "track": track,
        "topology": "cc_tri_abc",
        "stalk": "CC-Tri-ABC",
        "gal3_mutant": gal3_mutant,
        "hinge_len": len(eff_hinge),
        "hinge_seq": eff_hinge,
        "hub_name": "cc_tri_abc",
        "single_chain": False,
        "sequence": seq_b,
        "length": len(seq_b) + len(seq_c) + len(seq_d),
        "chain_lengths": {"B": len(seq_b), "C": len(seq_c), "D": len(seq_d)},
        "hygiene": hyg_all,
        "segments_summary": [
            {
                "kind": seg.get("kind"),
                "repeat_tag": seg.get("repeat_tag"),
                "len": len(str(seg["sequence"])),
                "trimmed_delta_113_117": bool(seg.get("trimmed_delta_113_117", False)),
                "surface_mutations": list(seg.get("surface_mutations", ())),
            }
            for seg in subunit1_segments
        ],
        "msa_homolog_rows": min(int(msa_b["n_homolog_rows"]), n_hom_c, n_hom_d),
        "msa_block_stats": msa_b["block_stats"],
        "binder_chains": [
            {"chain_id": "B", "sequence": seq_b, "unpairedMsa": msa_b["unpairedMsa"], "pairedMsa": "", "templates": []},
            {"chain_id": "C", "sequence": seq_c, "unpairedMsa": unp_c, "pairedMsa": "", "templates": []},
            {"chain_id": "D", "sequence": seq_d, "unpairedMsa": unp_d, "pairedMsa": "", "templates": []},
        ],
        **(dict(extra_meta) if extra_meta else {}),
    }


TRACK15D_STATES: tuple[str, ...] = ("pos_n624_a3g3f", "n523_ctld_a3g3f", "bare_s4s5", "n624_a4g2f_iso1")


def build_track15d_candidates(
    *,
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
    msa_json_099: Path | None = DEFAULT_099_MSA_JSON,
) -> list[dict[str, Any]]:
    """Build 4 orthogonal `CC-Tri-ABC + 099 T4/T6` heterotrimers (`0 Cys`, `0 de novo Pro`, `0 sequon`).

    Chain B carries `099 T4/T6` fused via a 4–7 aa linker onto `Gal-3 #1` + `EAAAKGSGS` + `CC-Tri-A`;
    Chains C & D carry unmodified W14 `Gal-3` arms (`N174A` or `R144S`) + `EAAAKGSGS` + `CC-Tri-B/C`.
    """
    a3m_099, _ = _load_099_unpaired_msa(msa_json_099)
    specs_15d: list[tuple[str, str, str]] = [
        ("T4_s4a", "R144S", "L6_GS"),
        ("T4_s4b", "N174A", "L7_EG"),
        ("T6_s4a", "N174A", "L5_EA"),
        ("T6_s4b", "R144S", "L4_GS"),
    ]
    cands: list[dict[str, Any]] = []
    for tier_name, mut_name, link_name in specs_15d:
        tier_spec = ANCHOR_099_LADDER_TIERS[tier_name]
        muts_0based = [(int(p1) - 1, wt, mut) for p1, wt, mut in tier_spec["muts_1based"]]
        seq_099, mask_099 = _apply_0based_muts(ANCHOR_099_WT_SEQ, muts_0based)
        hyg099 = check_ecoli_and_de_novo_hygiene(seq_099, label=f"15d_099_{tier_name}")
        if not hyg099["hygiene_ok"]:
            raise ValueError(f"Track 15-D 099 tier {tier_name} failed hygiene: {hyg099}")

        rep1 = _make_gal3_repeat(
            repeat_num=1, mutant_name=mut_name, trim_delta_113_117=False, diversify_surface=False
        )
        dom_099 = {
            "kind": "msa_domain",
            "repeat_tag": f"s4_099_{tier_name}",
            "sequence": seq_099,
            "msa_a3m": a3m_099,
            "mask_local_idx0": mask_099,
        }
        link_seq = FUSION_LINKERS_4_8AA[link_name]
        segs_b = [
            dom_099,
            {"kind": "linker", "sequence": link_seq},
            rep1,
            {"kind": "linker", "sequence": CC_TRI_ABC_HINGE},
            {"kind": "hub", "sequence": CC_TRI_ABC_SEQS["A"]},
        ]
        cid = f"w15_15d_099_{tier_name.lower()}_{mut_name.lower()}_{link_name.lower()}_cctri"
        cands.append(
            _assemble_cctri_abc_candidate(
                cand_id=cid,
                track="track_15d_cctri_abc_099",
                gal3_mutant=mut_name,
                subunit1_segments=segs_b,
                gal3_msa_json=gal3_msa_json,
                extra_meta={
                    "anchor_099_tier": tier_name,
                    "anchor_099_n_muts": int(tier_spec["n_mut"]),
                    "anchor_099_muts": [f"{wt}{p1}{mut}" for p1, wt, mut in tier_spec["muts_1based"]],
                    "anchor_linker": link_name,
                    "anchor_linker_seq": link_seq,
                    "anchor_attach_mode": "nterm_b_cctri_abc",
                    "anchor_sequence": seq_099,
                    "bare_s4s5_target_iptm_max": 0.30,
                },
            )
        )
    return cands


def emit_track15d_af3_minibatches(
    *,
    out_dir: Path,
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
    msa_json_099: Path | None = DEFAULT_099_MSA_JSON,
    full_bare_cif: Path | None = None,
    states_filter: Sequence[str] = TRACK15D_STATES,
    seed: int = 20261501,
    enqueue: bool = False,
    overwrite_queue: bool = False,
) -> dict[str, Any]:
    """Emit Track 15-D (`CC-Tri-ABC + 099 T4/T6`) AF3 JSONs, update manifest, package mini-batches, and optionally enqueue."""
    import tarfile as _tarfile

    out_dir.mkdir(parents=True, exist_ok=True)
    n624_info = w14b.load_verified_s4s5_8ser_target(full_bare_cif=full_bare_cif)
    n523_info = cs5.load_verified_n523_ctld_3ser_target(full_bare_cif=full_bare_cif)
    cands_15d = build_track15d_candidates(gal3_msa_json=gal3_msa_json, msa_json_099=msa_json_099)

    in_dir = out_dir / "track15d_inputs"
    job_rows = _emit_candidate_af3_panel_jsons(
        cands_15d,
        af3_in_dir=in_dir,
        n624_info=n624_info,
        n523_info=n523_info,
        states_filter=states_filter,
        seed=int(seed),
        seed_offset=8000,
    )
    cands_by_id = {c["cand_id"]: c for c in cands_15d}
    for jr in job_rows:
        jr["binder_chain_ids"] = [str(b["chain_id"]) for b in cands_by_id[jr["cand_id"]]["binder_chains"]]

    mf_path = out_dir / "wave15_multivalent_manifest.json"
    if mf_path.exists():
        mf_disk = json.loads(mf_path.read_text(encoding="utf-8"))
    else:
        mf_disk = {"generated_utc": _utc_now(), "seed": int(seed), "rfd3_banned": True, "candidates": [], "jobs": []}
    old_cands = [c for c in mf_disk.get("candidates", []) if str(c.get("track", "")) != "track_15d_cctri_abc_099"]
    old_jobs = [j for j in mf_disk.get("jobs", []) if str(j.get("track", "")) != "track_15d_cctri_abc_099"]
    new_cands_meta = [
        {k: v for k, v in c.items() if k != "binder_chains"}
        | {"binder_chain_ids": [str(b["chain_id"]) for b in c["binder_chains"]]}
        for c in cands_15d
    ]
    mf_disk["candidates"] = old_cands + new_cands_meta
    mf_disk["jobs"] = old_jobs + job_rows
    mf_disk["n_track15d"] = len(cands_15d)
    mf_path.write_text(json.dumps(mf_disk, indent=2) + "\n", encoding="utf-8")

    # Package into 2 parallel Colab mini-batches (pos+iso1 & n523+bare, 8 JSONs each)
    mb_groups: list[tuple[str, tuple[str, ...]]] = [
        ("mb_18_15d_pos_n624_and_iso1", ("pos_n624_a3g3f", "n624_a4g2f_iso1")),
        ("mb_19_15d_n523_and_bare", ("n523_ctld_a3g3f", "bare_s4s5")),
    ]
    mb_root = out_dir / "colab_minibatches"
    mb_root.mkdir(parents=True, exist_ok=True)
    batches_meta: list[dict[str, Any]] = []
    qdir = out_dir / "pool_queue"
    if enqueue:
        import colab_pool_manager as pool  # noqa: E402

    for mb_name, st_pair in mb_groups:
        src_jsons = [
            Path(jr["states"][st])
            for jr in job_rows
            for st in st_pair
            if st in jr["states"]
        ]
        if not src_jsons:
            continue
        mb_dir = mb_root / mb_name
        if mb_dir.exists():
            shutil.rmtree(mb_dir)
        mb_dir.mkdir(parents=True, exist_ok=True)
        toks: list[int] = []
        for src_p in src_jsons:
            payload = json.loads(src_p.read_text(encoding="utf-8"))
            toks.append(int(af3w.estimate_af3_json_tokens(payload)))
            shutil.copy2(src_p, mb_dir / src_p.name)
        res_buckets, comp_max_tok = af3w.resolve_af3_buckets_for_inputs(mb_dir)
        max_tok = max(max(toks), int(comp_max_tok))
        if max_tok > 1400 or ("full994" in mb_name.lower() and max_tok > 1024):
            gpu_wf = list(WAVE15_AF3_HIGH_VRAM_WATERFALL)
        elif max_tok > 768:
            gpu_wf = ["G4", "A100", "L4"]
        else:
            gpu_wf = ["G4", "A100", "L4", "T4"]
        tar_p = mb_root / f"{mb_name}.tar.gz"
        with _tarfile.open(tar_p, "w:gz") as tf:
            for jp in sorted(mb_dir.glob("*.json")):
                tf.add(jp, arcname=jp.name)
        enqueued_path: str | None = None
        if enqueue:
            spec = pool.build_job_spec(
                job_id=mb_name,
                job_type="af3_validate",
                priority="high",
                input_dir=mb_dir,
                output_dir=out_dir / "af3_out_colab" / mb_name,
                gpu_waterfall=gpu_wf,
                buckets=res_buckets,
                max_tokens=max_tok,
            )
            enq_p = pool.enqueue_job(qdir, spec, overwrite=overwrite_queue)
            enqueued_path = str(enq_p)
        batches_meta.append(
            {
                "batch": mb_name,
                "priority": "high",
                "n_jsons": len(src_jsons),
                "min_tokens": min(toks),
                "max_tokens": max_tok,
                "tokens_by_file": {p.name: t for p, t in zip(src_jsons, toks)},
                "buckets": list(res_buckets),
                "gpu_waterfall": gpu_wf,
                "t4_safe": max_tok <= 768,
                "dir": str(mb_dir),
                "tar_gz": str(tar_p),
                "enqueued_json": enqueued_path,
            }
        )

    return {
        "generated_utc": _utc_now(),
        "track": "track_15d_cctri_abc_099",
        "n_candidates": len(cands_15d),
        "n_jsons": sum(b["n_jsons"] for b in batches_meta),
        "candidates": [c["cand_id"] for c in cands_15d],
        "batches": batches_meta,
        "manifest_json": str(mf_path),
    }


TRACK15D2_STATES: tuple[str, ...] = ("pos_n624_a3g3f", "n624_a4g2f_iso1", "n523_ctld_a3g3f", "bare_s4s5")
TRACK15D2_SPECS: tuple[dict[str, str], ...] = (
    {
        "cand_id": "w15_15d2_099_t4_s4b_n174a_l14_h15_cctri",
        "tier_name": "T4_s4b",
        "gal3_mutant": "N174A",
        "linker_name": "L14_GGGS3GG",
        "linker_seq": "GGGSGGGSGGGSGG",
        "hinge_name": "H15_EAAAK_GGGS2GG",
        "hinge_seq": "EAAAKGGGSGGGSGG",
    },
    {
        "cand_id": "w15_15d2_099_t4_s4b_n174a_l18_h16_cctri",
        "tier_name": "T4_s4b",
        "gal3_mutant": "N174A",
        "linker_name": "L18_GGGS4GG",
        "linker_seq": "GGGSGGGSGGGSGGGSGG",
        "hinge_name": "H16_GGGS4",
        "hinge_seq": "GGGSGGGSGGGSGGGS",
    },
    {
        "cand_id": "w15_15d2_099_t4_s4b_r144s_l16_h16_cctri",
        "tier_name": "T4_s4b",
        "gal3_mutant": "R144S",
        "linker_name": "L16_GGGS4",
        "linker_seq": "GGGSGGGSGGGSGGGS",
        "hinge_name": "H16_GGGS4",
        "hinge_seq": "GGGSGGGSGGGSGGGS",
    },
    {
        "cand_id": "w15_15d2_099_t2_s4b_r144s_l20_h18_cctri",
        "tier_name": "T2_s4b",
        "gal3_mutant": "R144S",
        "linker_name": "L20_GGGS5",
        "linker_seq": "GGGSGGGSGGGSGGGSGGGS",
        "hinge_name": "H18_EAAAK_GGGS3G",
        "hinge_seq": "EAAAKGGGSGGGSGGGSG",
    },
)


def build_track15d2_candidates(
    *,
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
    msa_json_099: Path | None = DEFAULT_099_MSA_JSON,
) -> list[dict[str, Any]]:
    """Build 4 Track 15-D2 long-tether `CC-Tri-ABC + 099` heterotrimers (`0 Cys`, `0 de novo Pro`, `0 sequon`).

    Chain B = `[099] — [Linker 14–20 aa] — [Gal-3] — [Hinge 15–18 aa] — [CC-Tri-A]`;
    Chains C & D = `[Gal-3] — [Hinge 15–18 aa] — [CC-Tri-B/C]`.
    """
    a3m_099, _ = _load_099_unpaired_msa(msa_json_099)
    cands: list[dict[str, Any]] = []
    for sp in TRACK15D2_SPECS:
        tier_name = sp["tier_name"] if sp["tier_name"] in ANCHOR_099_LADDER_TIERS else "T4_s4b"
        tier_spec = ANCHOR_099_LADDER_TIERS[tier_name]
        muts_0based = [(int(p1) - 1, wt, mut) for p1, wt, mut in tier_spec["muts_1based"]]
        seq_099, mask_099 = _apply_0based_muts(ANCHOR_099_WT_SEQ, muts_0based)
        hyg099 = check_ecoli_and_de_novo_hygiene(seq_099, label=f"15d2_099_{tier_name}")
        if not hyg099["hygiene_ok"]:
            raise ValueError(f"Track 15-D2 099 tier {tier_name} failed hygiene: {hyg099}")

        link_seq = sp["linker_seq"]
        hinge_seq = sp["hinge_seq"]
        mut_name = sp["gal3_mutant"]
        rep1 = _make_gal3_repeat(
            repeat_num=1, mutant_name=mut_name, trim_delta_113_117=False, diversify_surface=False
        )
        dom_099 = {
            "kind": "msa_domain",
            "repeat_tag": f"s4_099_{tier_name}",
            "sequence": seq_099,
            "msa_a3m": a3m_099,
            "mask_local_idx0": mask_099,
        }
        segs_b = [
            dom_099,
            {"kind": "linker", "sequence": link_seq},
            rep1,
            {"kind": "linker", "sequence": hinge_seq},
            {"kind": "hub", "sequence": CC_TRI_ABC_SEQS["A"]},
        ]
        cid = sp["cand_id"]
        cands.append(
            _assemble_cctri_abc_candidate(
                cand_id=cid,
                track="track_15d2_cctri_abc_099",
                gal3_mutant=mut_name,
                subunit1_segments=segs_b,
                gal3_msa_json=gal3_msa_json,
                hinge_seq=hinge_seq,
                extra_meta={
                    "anchor_099_tier": tier_name,
                    "anchor_099_n_muts": int(tier_spec["n_mut"]),
                    "anchor_099_muts": [f"{wt}{p1}{mut}" for p1, wt, mut in tier_spec["muts_1based"]],
                    "anchor_linker": sp["linker_name"],
                    "anchor_linker_seq": link_seq,
                    "anchor_linker_len": len(link_seq),
                    "cctri_hinge": sp["hinge_name"],
                    "cctri_hinge_seq": hinge_seq,
                    "cctri_hinge_len": len(hinge_seq),
                    "anchor_attach_mode": "nterm_b_cctri_abc",
                    "anchor_sequence": seq_099,
                    "bare_s4s5_target_iptm_max": 0.30,
                },
            )
        )
    return cands


def emit_track15d2_af3_minibatches(
    *,
    out_dir: Path,
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
    msa_json_099: Path | None = DEFAULT_099_MSA_JSON,
    full_bare_cif: Path | None = None,
    states_filter: Sequence[str] = TRACK15D2_STATES,
    seed: int = 20261501,
    enqueue: bool = False,
    overwrite_queue: bool = False,
) -> dict[str, Any]:
    """Emit Track 15-D2 long-tether `CC-Tri-ABC + 099` AF3 JSONs, update manifest, and enqueue `mb_20`/`mb_21`."""
    import tarfile as _tarfile

    out_dir.mkdir(parents=True, exist_ok=True)
    n624_info = w14b.load_verified_s4s5_8ser_target(full_bare_cif=full_bare_cif)
    n523_info = cs5.load_verified_n523_ctld_3ser_target(full_bare_cif=full_bare_cif)
    cands_15d2 = build_track15d2_candidates(gal3_msa_json=gal3_msa_json, msa_json_099=msa_json_099)

    in_dir = out_dir / "track15d2_inputs"
    job_rows = _emit_candidate_af3_panel_jsons(
        cands_15d2,
        af3_in_dir=in_dir,
        n624_info=n624_info,
        n523_info=n523_info,
        states_filter=states_filter,
        seed=int(seed),
        seed_offset=9000,
    )
    cands_by_id = {c["cand_id"]: c for c in cands_15d2}
    for jr in job_rows:
        jr["binder_chain_ids"] = [str(b["chain_id"]) for b in cands_by_id[jr["cand_id"]]["binder_chains"]]

    mf_path = out_dir / "wave15_multivalent_manifest.json"
    if mf_path.exists():
        mf_disk = json.loads(mf_path.read_text(encoding="utf-8"))
    else:
        mf_disk = {"generated_utc": _utc_now(), "seed": int(seed), "rfd3_banned": True, "candidates": [], "jobs": []}
    old_cands = [c for c in mf_disk.get("candidates", []) if str(c.get("track", "")) != "track_15d2_cctri_abc_099"]
    old_jobs = [j for j in mf_disk.get("jobs", []) if str(j.get("track", "")) != "track_15d2_cctri_abc_099"]
    new_cands_meta = [
        {k: v for k, v in c.items() if k != "binder_chains"}
        | {"binder_chain_ids": [str(b["chain_id"]) for b in c["binder_chains"]]}
        for c in cands_15d2
    ]
    mf_disk["candidates"] = old_cands + new_cands_meta
    mf_disk["jobs"] = old_jobs + job_rows
    mf_disk["n_track15d2"] = len(cands_15d2)
    mf_path.write_text(json.dumps(mf_disk, indent=2) + "\n", encoding="utf-8")

    mb_groups: list[tuple[str, tuple[str, ...]]] = [
        ("mb_20_15d2_pos_n624_and_iso1", ("pos_n624_a3g3f", "n624_a4g2f_iso1")),
        ("mb_21_15d2_n523_and_bare", ("n523_ctld_a3g3f", "bare_s4s5")),
    ]
    mb_root = out_dir / "colab_minibatches"
    mb_root.mkdir(parents=True, exist_ok=True)
    batches_meta: list[dict[str, Any]] = []
    qdir = out_dir / "pool_queue"
    if enqueue:
        import colab_pool_manager as pool  # noqa: E402

    for mb_name, st_pair in mb_groups:
        src_jsons = [
            Path(jr["states"][st])
            for jr in job_rows
            for st in st_pair
            if st in jr["states"]
        ]
        if not src_jsons:
            continue
        mb_dir = mb_root / mb_name
        if mb_dir.exists():
            shutil.rmtree(mb_dir)
        mb_dir.mkdir(parents=True, exist_ok=True)
        toks: list[int] = []
        for src_p in src_jsons:
            payload = json.loads(src_p.read_text(encoding="utf-8"))
            toks.append(int(af3w.estimate_af3_json_tokens(payload)))
            shutil.copy2(src_p, mb_dir / src_p.name)
        res_buckets, comp_max_tok = af3w.resolve_af3_buckets_for_inputs(mb_dir)
        max_tok = max(max(toks), int(comp_max_tok))
        if max_tok > 1400 or ("full994" in mb_name.lower() and max_tok > 1024):
            gpu_wf = list(WAVE15_AF3_HIGH_VRAM_WATERFALL)
        elif max_tok > 768:
            gpu_wf = ["G4", "A100", "L4"]
        else:
            gpu_wf = ["G4", "A100", "L4", "T4"]
        tar_p = mb_root / f"{mb_name}.tar.gz"
        with _tarfile.open(tar_p, "w:gz") as tf:
            for jp in sorted(mb_dir.glob("*.json")):
                tf.add(jp, arcname=jp.name)
        enqueued_path: str | None = None
        if enqueue:
            spec = pool.build_job_spec(
                job_id=mb_name,
                job_type="af3_validate",
                priority="high",
                input_dir=mb_dir,
                output_dir=out_dir / "af3_out_colab" / mb_name,
                gpu_waterfall=gpu_wf,
                buckets=res_buckets,
                max_tokens=max_tok,
            )
            enq_p = pool.enqueue_job(qdir, spec, overwrite=overwrite_queue)
            enqueued_path = str(enq_p)
        batches_meta.append(
            {
                "batch": mb_name,
                "priority": "high",
                "n_jsons": len(src_jsons),
                "min_tokens": min(toks),
                "max_tokens": max_tok,
                "tokens_by_file": {p.name: t for p, t in zip(src_jsons, toks)},
                "buckets": list(res_buckets),
                "gpu_waterfall": gpu_wf,
                "t4_safe": max_tok <= 768,
                "dir": str(mb_dir),
                "tar_gz": str(tar_p),
                "enqueued_json": enqueued_path,
            }
        )

    return {
        "generated_utc": _utc_now(),
        "track": "track_15d2_cctri_abc_099",
        "n_candidates": len(cands_15d2),
        "n_jsons": sum(b["n_jsons"] for b in batches_meta),
        "inputs_dir": str(in_dir),
        "candidates": [c["cand_id"] for c in cands_15d2],
        "batches": batches_meta,
        "manifest_json": str(mf_path),
    }


def assemble_track15b2_quadrivalent(
    *,
    cand_id: str,
    s4_miniprotein_seq: str,
    s4_miniprotein_msa_a3m: str | None = None,
    gal3_mutant: str = "N174A",
    linker_name: str = "L6_GS",
    hub_name: str = "a3d_p50d",
    hinge_len: int = 9,
    topology: str = "hub_cd_db",
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
) -> dict[str, Any]:
    """Fuse an `apo pTM >= 0.85` Track 15-B2 polar Sushi 4 domain onto Subunit #1 of single-chain `hub_cd_db` (or `quad_15b2_bc_cd`)."""
    s4_seq = str(s4_miniprotein_seq).strip().upper()
    hyg = check_ecoli_and_de_novo_hygiene(s4_seq, label=f"{cand_id}_s4mini")
    if not hyg["hygiene_ok"]:
        raise ValueError(f"{cand_id} Sushi 4 miniprotein failed 0/0/0 hygiene: {hyg}")
    rep1 = _make_gal3_repeat(repeat_num=1, mutant_name=gal3_mutant, trim_delta_113_117=False, diversify_surface=False)
    rep2 = _make_gal3_repeat(repeat_num=2, mutant_name=gal3_mutant, trim_delta_113_117=False, diversify_surface=True)
    rep3 = _make_gal3_repeat(repeat_num=3, mutant_name=gal3_mutant, trim_delta_113_117=True, diversify_surface=True)
    hub_seq = str(RIGID_3HB_HUBS[hub_name]["sequence"])
    dom_s4 = {
        "kind": "msa_domain",
        "repeat_tag": "15b2_s4_miniprotein",
        "sequence": s4_seq,
        "msa_a3m": s4_miniprotein_msa_a3m or f">s4mini\n{s4_seq}\n",
        "mask_local_idx0": [],
    }
    if topology == "hub_cd_db":
        segs = [
            rep2,
            {"kind": "linker", "sequence": RIGID_HINGES[hinge_len][0]},
            {"kind": "hub", "sequence": hub_seq},
            {"kind": "linker", "sequence": RIGID_HINGES[hinge_len][1]},
            rep3,
            {"kind": "linker", "sequence": RIGID_HINGES[hinge_len][0]},
            rep1,
            {"kind": "linker", "sequence": FUSION_LINKERS_4_8AA[linker_name]},
            dom_s4,
        ]
    elif topology == "quad_15b2_bc_cd":
        segs = [
            dom_s4,
            {"kind": "linker", "sequence": FUSION_LINKERS_4_8AA[linker_name]},
            rep1,
            {"kind": "linker", "sequence": RIGID_HINGES[hinge_len][0]},
            {"kind": "hub", "sequence": hub_seq},
            {"kind": "linker", "sequence": RIGID_HINGES[hinge_len][1]},
            rep2,
            {"kind": "linker", "sequence": RIGID_HINGES[hinge_len][0]},
            rep3,
        ]
    else:
        raise ValueError(f"Unsupported 15-B2 single-chain topology: {topology!r}")
    return _assemble_segments_to_candidate(
        cand_id=cand_id,
        track="track_15b2_rfd4_s4_miniprotein",
        topology=topology,
        gal3_mutant=gal3_mutant,
        hinge_len=hinge_len,
        hub_name=hub_name,
        segments=segs,
        gal3_msa_json=gal3_msa_json,
        extra_meta={"anchor_sequence": s4_seq, "anchor_linker": linker_name},
    )


def assemble_track15b2_cctri_abc(
    *,
    cand_id: str,
    s4_miniprotein_seq: str,
    s4_miniprotein_msa_a3m: str | None = None,
    gal3_mutant: str = "N174A",
    linker_name: str = "L6_GS",
    hinge_seq: str = CC_TRI_ABC_HINGE_15AA,
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
) -> dict[str, Any]:
    """Assemble Track 15-B2 polar Sushi 4 miniprotein into orthogonal `CC-Tri-ABC` heterotrimer (`B` foot + `C,D` Gal-3 arms)."""
    s4_seq = str(s4_miniprotein_seq).strip().upper()
    hyg = check_ecoli_and_de_novo_hygiene(s4_seq, label=f"{cand_id}_s4mini")
    if not hyg["hygiene_ok"]:
        raise ValueError(f"{cand_id} Sushi 4 miniprotein failed 0/0/0 hygiene: {hyg}")
    rep1 = _make_gal3_repeat(repeat_num=1, mutant_name=gal3_mutant, trim_delta_113_117=False, diversify_surface=False)
    dom_s4 = {
        "kind": "msa_domain",
        "repeat_tag": "15b2_s4_miniprotein",
        "sequence": s4_seq,
        "msa_a3m": s4_miniprotein_msa_a3m or f">s4mini\n{s4_seq}\n",
        "mask_local_idx0": [],
    }
    segs_b = [
        dom_s4,
        {"kind": "linker", "sequence": FUSION_LINKERS_4_8AA[linker_name]},
        rep1,
        {"kind": "linker", "sequence": str(hinge_seq)},
        {"kind": "hub", "sequence": CC_TRI_ABC_SEQS["A"]},
    ]
    return _assemble_cctri_abc_candidate(
        cand_id=cand_id,
        track="track_15b2_rfd4_s4_miniprotein",
        gal3_mutant=gal3_mutant,
        subunit1_segments=segs_b,
        hinge_seq=str(hinge_seq),
        gal3_msa_json=gal3_msa_json,
        extra_meta={"anchor_sequence": s4_seq, "anchor_linker": linker_name, "cctri_hinge_seq": str(hinge_seq)},
    )


def evaluate_wave15_candidate_gates(
    state_scores: Mapping[str, Mapping[str, Any]],
    *,
    require_weak_s4_anchor: bool = False,
    require_full_counterscreen: bool | None = None,
    intra_delta_min: float = cs5.SELECTIVITY_GATES["intra_site_delta_min"],
    max_comp_iptm: float = cs5.SELECTIVITY_GATES["max_competitor_gly_iptm"],
) -> dict[str, Any]:
    """Enforce calibrated Wave 15 / W11-60 gates (`n_cys==0`, `W11-58`, `W11-59`, `core_fuc_c45==0`, `core_cf_c45<=12`, `holo22<=2`, 3D intra-site, `bare`).

    NOTE: `2x homodimer ipTM`, `delta_intra`/`iptm`, and `N-term/C-term Factor C` distances are strictly diagnostic metadata!
    """
    pos = state_scores.get("pos_n624_a3g3f", {})
    bare = state_scores.get("bare_s4s5", {})
    apo = state_scores.get("apo", {})
    dim2x = state_scores.get("homodimer_2x_diag", {})
    n523 = state_scores.get("n523_ctld_a3g3f", {})

    cys_ok = bool(pos.get("ecoli_cys_ok", False))
    cov_ok = all(
        int(st.get("n_broken_glycan_bonds", 0)) == 0
        for name, st in state_scores.items()
        if name not in ("apo", "bare_s4s5", "homodimer_2x_diag") and st
    )
    fb_pos_ok = int(pos.get("full_bare_clash_3A", 999)) == 0
    holo_prot_clash_22a = int(pos.get("holo_prot_clash_22a", 0))
    holo_clash_ok = holo_prot_clash_22a <= 2

    w11_59 = pos.get("w11_59", {})
    n_gals_pass = int(w11_59.get("w11_59_n_gals_pass", 0))
    core_fuc_c45 = int(w11_59.get("w11_59_core_fuc_c45", pos.get("core_fuc_c45", 0)))
    core_cf_c45 = int(w11_59.get("core_cf_c45", w11_59.get("w11_59_stem_c45", 0)))
    stem_c45_diag = int(w11_59.get("w11_59_stem_c45_diag", w11_59.get("w11_59_stem_c45", core_cf_c45)))
    pos_ngal_3d = int(pos.get("n_gals_engaged_c45", n_gals_pass))

    bare_prot_iptm = float(bare.get("target_chain_pair_iptm_max", bare.get("binder_target_iptm", 0.0)))
    bare_iptm_limit = 0.30 if require_weak_s4_anchor else 0.25
    bare_ok = (not bare) or (bare_prot_iptm < bare_iptm_limit)

    pos_pg = pos.get("per_gal_iptm", {})
    if "gal_iptm_mean" in pos:
        pos_gal_mean = float(pos["gal_iptm_mean"])
    elif pos_pg:
        pos_gal_mean = float(np.mean([float(pos_pg.get(a, 0.0)) for a in ("L", "M", "N")]))
    else:
        pos_gal_mean = 0.0

    def _comp_iptm(st: Mapping[str, Any]) -> float:
        pg = st.get("per_gal_iptm", {})
        pg_vals = [float(pg.get(a, 0.0)) for a in ("L", "M", "N")]
        return max(
            max(pg_vals) if pg_vals else 0.0,
            float(st.get("stem_glycan_iptm_max", 0.0)),
            float(st.get("core_fuc_iptm", 0.0)),
            float(st.get("binder_glycan_iptm_max", 0.0)),
        )

    def _check_intra_state(st_name: str, st: Mapping[str, Any]) -> tuple[bool, float]:
        if not st:
            return False, 0.0
        comp_ip = _comp_iptm(st)
        fuc = int(st.get("core_fuc_c45", 0))
        ngal = int(st.get("n_gals_engaged_c45", -1))
        broken = int(st.get("n_broken_glycan_bonds", 0))
        pg = st.get("per_gal_iptm", {})
        c45 = st.get("gal_c45", {})
        if st_name == "n624_a3g0f":
            ngal_ok = ngal == 0
            empty_ok = True
        elif st_name == "n624_a3g1f":
            ngal_ok = 0 <= ngal <= 1
            empty_ok = (
                float(pg.get("M", 0.0)) == 0.0
                and float(pg.get("N", 0.0)) == 0.0
                and int(c45.get("M", 0)) == 0
                and int(c45.get("N", 0)) == 0
            )
        elif st_name == "n624_a4g2f_iso1":
            ngal_ok = 0 <= ngal <= 2
            empty_ok = float(pg.get("N", 0.0)) == 0.0 and int(c45.get("N", 0)) == 0
        elif st_name == "n624_a4g2f_iso2":
            ngal_ok = 0 <= ngal <= 2
            empty_ok = float(pg.get("M", 0.0)) == 0.0 and int(c45.get("M", 0)) == 0
        else:
            ngal_ok, empty_ok = True, True
        # W11-60: 3x Gal-3 AF3 counter-screen gates strictly on 3D geometry (pos==3 vs <=2/0 + empty pocket + 0 Fuc + 0 broken);
        # G3 vs G2 thermodynamics is adjudicated by explicit MD f_3Gal while delta_intra/ipTM remain diagnostic.
        ok = bool(
            (pos_ngal_3d == 3)
            and ngal_ok
            and empty_ok
            and fuc == 0
            and broken == 0
        )
        return ok, comp_ip

    intra_keys = ("n624_a3g0f", "n624_a3g1f", "n624_a4g2f_iso1", "n624_a4g2f_iso2")
    present_intra = [k for k in intra_keys if state_scores.get(k)]
    intra_per_state: dict[str, bool] = {}
    intra_comp_iptms: dict[str, float] = {}
    for k in intra_keys:
        if state_scores.get(k):
            ok_k, ip_k = _check_intra_state(k, state_scores[k])
            intra_per_state[k] = ok_k
            intra_comp_iptms[k] = round(ip_k, 4)

    must_check_all_4 = bool(require_full_counterscreen) if require_full_counterscreen is not None else False
    if must_check_all_4:
        intra_checked = True
        intra_ok = all(intra_per_state.get(k, False) for k in intra_keys)
    elif present_intra:
        intra_checked = True
        intra_ok = all(intra_per_state[k] for k in present_intra)
    else:
        intra_checked = False
        intra_ok = True

    delta_intra = (
        round(pos_gal_mean - max(intra_comp_iptms.values()), 4)
        if intra_comp_iptms
        else None
    )

    n523_fb_clash = int(n523.get("full_bare_clash_3A", 0))
    n523_blocked_by_full994 = bool(n523_fb_clash > 0)
    n523_gal_mean = float(n523.get("gal_iptm_mean", 0.0))
    beats_n523 = (not n523) or n523_blocked_by_full994 or (pos_gal_mean - n523_gal_mean >= 0.15)

    overall_pass = bool(
        cys_ok
        and cov_ok
        and fb_pos_ok
        and holo_clash_ok
        and (n_gals_pass >= 2)
        and (core_fuc_c45 == 0)
        and (core_cf_c45 <= 12)
        and bare_ok
        and intra_ok
        and beats_n523
    )
    return {
        "wave15_gate_pass": overall_pass,
        "ecoli_cys_ok": cys_ok,
        "w11_58_covalent_ok": cov_ok,
        "pos_full_bare_ok": fb_pos_ok,
        "pos_holo_prot_clash_22a": holo_prot_clash_22a,
        "pos_holo_clash_22a_ok": holo_clash_ok,
        "w11_59_n_gals_pass": n_gals_pass,
        "pos_n_gals_engaged_c45": pos_ngal_3d,
        "core_fuc_c45": core_fuc_c45,
        "core_fuc_zero_ok": core_fuc_c45 == 0,
        "core_cf_c45": core_cf_c45,
        "core_cf_ok": core_cf_c45 <= 12,
        "stem_c45_diag": stem_c45_diag,
        "stem_zero_ok": core_cf_c45 <= 12,
        "bare_s4s5_ok": bare_ok,
        "bare_target_iptm": round(bare_prot_iptm, 4),
        "bare_iptm_limit": bare_iptm_limit,
        "intra_selectivity_checked": intra_checked,
        "intra_selectivity_ok": intra_ok,
        "intra_delta": delta_intra,
        "intra_per_state": intra_per_state,
        "intra_comp_iptms": intra_comp_iptms,
        "n523_full_bare_clash_3A": n523_fb_clash,
        "n523_sterically_blocked_full994": n523_blocked_by_full994,
        "beats_n523": beats_n523,
        "apo_ptm_diag": float(apo.get("ptm", 0.0)) if apo else None,
        "homodimer_2x_iptm_diag": float(dim2x.get("iptm", 0.0)) if dim2x else None,
        "homodimer_2x_ipsae_diag": (
            float(dim2x["ipsae"]) if (dim2x and dim2x.get("ipsae") is not None) else None
        ),
        "termini_diagnostic": pos.get("termini_diagnostic"),
    }


def _map_1kjl_idx0_to_15c1_seq(
    idx0_1kjl: int,
    *,
    frozen_n_prefix: int,
    frozen_c_suffix: int,
    seq_len: int,
) -> int | None:
    """Map canonical 0-based `1KJL` residue index (`0..137`) to chimeric Track 15-C1 Repeat #1 index."""
    c_start = 138 - int(frozen_c_suffix)
    if 0 <= idx0_1kjl < int(frozen_n_prefix):
        return int(idx0_1kjl)
    if int(frozen_c_suffix) > 0 and idx0_1kjl >= c_start:
        return int(seq_len) - 138 + int(idx0_1kjl)
    return None


def _build_15c1_rep1_seq_and_msa(
    *,
    cand_id: str,
    chain_b_seq: str,
    frozen_n_prefix: int,
    frozen_c_suffix: int,
    gal3_mutant: str,
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
) -> dict[str, Any]:
    """Mutate `15c1` Repeat #1 cleanly for `N174A`/`R144S` (reverting `seed104 A174 -> N` on `R144S`) + build chimeric MSA."""
    if gal3_mutant not in GAL3C_ATTEN_MUTS_0BASED:
        raise ValueError(f"{cand_id}: unsupported gal3_mutant {gal3_mutant!r}")
    base_a3m, _ = w14b._load_validated_unpaired_msa(gal3_msa_json, GAL3C_C173S_SEQ, min_homologs=100, label="1KJL_15C1")
    base_entries = predictor.parse_a3m(base_a3m)
    seq_chars = list(str(chain_b_seq).strip().upper())
    insert_len = len(seq_chars) - int(frozen_n_prefix) - int(frozen_c_suffix)
    if insert_len < 20:
        raise ValueError(f"{cand_id}: grown polar foot len {insert_len} too short (< 20)")

    # Verify seed104 baseline (`R144` WT & `N174A` or WT `N174`) and apply requested attenuation tier cleanly
    r144_rep1 = _map_1kjl_idx0_to_15c1_seq(
        31, frozen_n_prefix=frozen_n_prefix, frozen_c_suffix=frozen_c_suffix, seq_len=len(seq_chars)
    )
    n174_rep1 = _map_1kjl_idx0_to_15c1_seq(
        61, frozen_n_prefix=frozen_n_prefix, frozen_c_suffix=frozen_c_suffix, seq_len=len(seq_chars)
    )
    k176_rep1 = _map_1kjl_idx0_to_15c1_seq(
        63, frozen_n_prefix=frozen_n_prefix, frozen_c_suffix=frozen_c_suffix, seq_len=len(seq_chars)
    )
    if r144_rep1 is None or n174_rep1 is None:
        raise ValueError(f"{cand_id}: invalid frozen split ({frozen_n_prefix}, {frozen_c_suffix}) missing R144/N174")

    if gal3_mutant == "R144S":
        if seq_chars[r144_rep1] not in ("R", "S"):
            raise ValueError(f"{cand_id}: expected R144 at idx0={r144_rep1}, got {seq_chars[r144_rep1]!r}")
        if seq_chars[n174_rep1] not in ("A", "N"):
            raise ValueError(f"{cand_id}: expected A/N174 at idx0={n174_rep1}, got {seq_chars[n174_rep1]!r}")
        seq_chars[r144_rep1] = "S"
        seq_chars[n174_rep1] = "N"  # Revert seed104 A174 back to WT N174!
    elif gal3_mutant == "N174A":
        if seq_chars[r144_rep1] != "R":
            raise ValueError(f"{cand_id}: expected WT R144 at idx0={r144_rep1} for N174A, got {seq_chars[r144_rep1]!r}")
        if seq_chars[n174_rep1] not in ("A", "N"):
            raise ValueError(f"{cand_id}: expected A/N174 at idx0={n174_rep1}, got {seq_chars[n174_rep1]!r}")
        seq_chars[n174_rep1] = "A"
    elif gal3_mutant == "K176A":
        if k176_rep1 is None or seq_chars[k176_rep1] not in ("K", "A"):
            raise ValueError(f"{cand_id}: expected K176 at idx0={k176_rep1}")
        if seq_chars[n174_rep1] not in ("A", "N"):
            raise ValueError(f"{cand_id}: expected A/N174 at idx0={n174_rep1}")
        seq_chars[n174_rep1] = "N"
        seq_chars[k176_rep1] = "A"

    mut_seq = "".join(seq_chars)
    c_start = 138 - int(frozen_c_suffix)
    native_pro_pos = [
        i + 1 for i in range(int(frozen_n_prefix)) if GAL3C_C173S_SEQ[i] == "P"
    ] + [
        int(frozen_n_prefix) + insert_len + (i - c_start) + 1
        for i in range(c_start, 138)
        if GAL3C_C173S_SEQ[i] == "P"
    ]
    hyg_check = check_ecoli_and_de_novo_hygiene(
        mut_seq,
        native_pro_positions_1based=native_pro_pos,
        label=f"{cand_id}_rep1",
    )
    if not hyg_check["hygiene_ok"]:
        raise ValueError(f"{cand_id} Repeat #1 {gal3_mutant} failed hygiene: {hyg_check}")

    # Build chimeric MSA aligned cleanly to frozen N/C core of 1KJL Gal-3 + '-' across grown foot,
    # masking ONLY the active attenuation mutant column (reverted WT N174 remains UNMASKED on R144S!)
    atten_idx0, _, _ = GAL3C_ATTEN_MUTS_0BASED[gal3_mutant]
    b_lines = [">query_b", mut_seq]
    gap_foot = "-" * insert_len
    for idx_e, (_hdr, raw_row) in enumerate(base_entries):
        if idx_e == 0:
            continue
        row = _a3m_row_aligned_cols(raw_row, len(GAL3C_C173S_SEQ))
        pref = list(row[: int(frozen_n_prefix)])
        suff = list(row[c_start:]) if int(frozen_c_suffix) > 0 else []
        if atten_idx0 < int(frozen_n_prefix):
            pref[atten_idx0] = "-"
        elif int(frozen_c_suffix) > 0 and atten_idx0 >= c_start:
            suff[atten_idx0 - c_start] = "-"
        b_lines.append(f">15c1_{idx_e}")
        b_lines.append("".join(pref) + gap_foot + "".join(suff))
    b_a3m = "\n".join(b_lines) + "\n"
    masked_rep1_idx0 = _map_1kjl_idx0_to_15c1_seq(
        atten_idx0, frozen_n_prefix=frozen_n_prefix, frozen_c_suffix=frozen_c_suffix, seq_len=len(mut_seq)
    )
    return {
        "sequence": mut_seq,
        "msa_a3m": b_a3m,
        "insert_len": insert_len,
        "native_pro_positions_1based": native_pro_pos,
        "r144_rep1_idx0": r144_rep1,
        "n174_rep1_idx0": n174_rep1,
        "masked_rep1_idx0": masked_rep1_idx0,
    }


def assemble_track15c1_trivalent(
    *,
    cand_id: str,
    chain_b_seq: str,
    frozen_n_prefix: int,
    frozen_c_suffix: int,
    gal3_mutant: str,
    hub_name: str = "a3d_p50d",
    hinge_len: int = 9,
    topology: str = "hub_cd_db",
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
) -> dict[str, Any]:
    """Assemble Stage 0 `apo pTM >= 0.80` Track 15-C1 asymmetric Subunit #1 into single-chain `hub_cd_db` (or `asym_bc_cd`)."""
    rep1_built = _build_15c1_rep1_seq_and_msa(
        cand_id=cand_id,
        chain_b_seq=chain_b_seq,
        frozen_n_prefix=frozen_n_prefix,
        frozen_c_suffix=frozen_c_suffix,
        gal3_mutant=gal3_mutant,
        gal3_msa_json=gal3_msa_json,
    )
    rep1_asym = {
        "kind": "msa_domain",
        "repeat_tag": "rep1_asym_foot",
        "sequence": rep1_built["sequence"],
        "msa_a3m": rep1_built["msa_a3m"],
        "mask_local_idx0": [],
        "native_pro_positions_1based": rep1_built["native_pro_positions_1based"],
        "repeat_num": 1,
    }
    rep2 = _make_gal3_repeat(repeat_num=2, mutant_name=gal3_mutant, trim_delta_113_117=False, diversify_surface=True)
    rep3 = _make_gal3_repeat(repeat_num=3, mutant_name=gal3_mutant, trim_delta_113_117=True, diversify_surface=True)
    hub_seq = str(RIGID_3HB_HUBS[hub_name]["sequence"])
    if topology == "hub_cd_db":
        segs = [
            rep2,
            {"kind": "linker", "sequence": RIGID_HINGES[hinge_len][0]},
            {"kind": "hub", "sequence": hub_seq},
            {"kind": "linker", "sequence": RIGID_HINGES[hinge_len][1]},
            rep3,
            {"kind": "linker", "sequence": RIGID_HINGES[hinge_len][0]},
            rep1_asym,
        ]
    elif topology == "asym_bc_cd":
        segs = [
            rep1_asym,
            {"kind": "linker", "sequence": RIGID_HINGES[hinge_len][0]},
            {"kind": "hub", "sequence": hub_seq},
            {"kind": "linker", "sequence": RIGID_HINGES[hinge_len][1]},
            rep2,
            {"kind": "linker", "sequence": RIGID_HINGES[hinge_len][0]},
            rep3,
        ]
    else:
        raise ValueError(f"Unsupported 15-C1 single-chain topology: {topology!r}")
    return _assemble_segments_to_candidate(
        cand_id=cand_id,
        track="track_15c1_rfd4_asym_foot",
        topology=topology,
        gal3_mutant=gal3_mutant,
        hinge_len=hinge_len,
        hub_name=hub_name,
        segments=segs,
        gal3_msa_json=gal3_msa_json,
        extra_meta={
            "foot_len_aa": rep1_built["insert_len"],
            "frozen_n_prefix": frozen_n_prefix,
            "frozen_c_suffix": frozen_c_suffix,
            "r144_rep1_idx0": rep1_built["r144_rep1_idx0"],
            "n174_rep1_idx0": rep1_built["n174_rep1_idx0"],
            "masked_rep1_idx0": rep1_built["masked_rep1_idx0"],
        },
    )


def assemble_track15c1_cctri_abc(
    *,
    cand_id: str,
    chain_b_seq: str,
    frozen_n_prefix: int,
    frozen_c_suffix: int,
    gal3_mutant: str,
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
) -> dict[str, Any]:
    """Assemble Stage 0 Track 15-C1 asymmetric Subunit #1 into orthogonal `CC-Tri-ABC` heterotrimer (`B` foot + `C,D` Gal-3)."""
    rep1_built = _build_15c1_rep1_seq_and_msa(
        cand_id=cand_id,
        chain_b_seq=chain_b_seq,
        frozen_n_prefix=frozen_n_prefix,
        frozen_c_suffix=frozen_c_suffix,
        gal3_mutant=gal3_mutant,
        gal3_msa_json=gal3_msa_json,
    )
    rep1_asym = {
        "kind": "msa_domain",
        "repeat_tag": "rep1_asym_foot",
        "sequence": rep1_built["sequence"],
        "msa_a3m": rep1_built["msa_a3m"],
        "mask_local_idx0": [],
        "native_pro_positions_1based": rep1_built["native_pro_positions_1based"],
        "repeat_num": 1,
    }
    segs_b = [
        rep1_asym,
        {"kind": "linker", "sequence": CC_TRI_ABC_HINGE},
        {"kind": "hub", "sequence": CC_TRI_ABC_SEQS["A"]},
    ]
    return _assemble_cctri_abc_candidate(
        cand_id=cand_id,
        track="track_15c1_rfd4_asym_foot",
        gal3_mutant=gal3_mutant,
        subunit1_segments=segs_b,
        gal3_msa_json=gal3_msa_json,
        extra_meta={
            "foot_len_aa": rep1_built["insert_len"],
            "frozen_n_prefix": frozen_n_prefix,
            "frozen_c_suffix": frozen_c_suffix,
            "r144_rep1_idx0": rep1_built["r144_rep1_idx0"],
            "n174_rep1_idx0": rep1_built["n174_rep1_idx0"],
            "masked_rep1_idx0": rep1_built["masked_rep1_idx0"],
        },
    )


def build_stage0_apo_and_homodimer_jsons(
    cand: Mapping[str, Any],
    *,
    seed: int = 101,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build Stage 0 `apo` JSON (`pTM` gate) AND `2x` homodimer JSON (single-chain `A,B` or 6-chain trimer-dimer)."""
    b_chains = list(cand["binder_chains"])
    if len(b_chains) == 1:
        bc = b_chains[0]
        apo_seqs = [
            {
                "protein": {
                    "id": "A",
                    "sequence": bc["sequence"],
                    "unpairedMsa": bc["unpairedMsa"],
                    "pairedMsa": "",
                    "templates": [],
                }
            }
        ]
        dim_seqs = [
            {
                "protein": {
                    "id": ["A", "B"],
                    "sequence": bc["sequence"],
                    "unpairedMsa": bc["unpairedMsa"],
                    "pairedMsa": "",
                    "templates": [],
                }
            }
        ]
    else:
        apo_ids = ["A", "B", "C", "D", "E", "F"][: len(b_chains)]
        apo_seqs = [
            {
                "protein": {
                    "id": cid,
                    "sequence": bc["sequence"],
                    "unpairedMsa": bc["unpairedMsa"],
                    "pairedMsa": "",
                    "templates": [],
                }
            }
            for cid, bc in zip(apo_ids, b_chains)
        ]
        dim_seqs = [
            {
                "protein": {
                    "id": [chr(ord("A") + i), chr(ord("A") + len(b_chains) + i)],
                    "sequence": bc["sequence"],
                    "unpairedMsa": bc["unpairedMsa"],
                    "pairedMsa": "",
                    "templates": [],
                }
            }
            for i, bc in enumerate(b_chains)
        ]
    apo_j = {
        "name": f"{cand['cand_id']}_apo",
        "modelSeeds": [int(seed)],
        "sequences": apo_seqs,
        "dialect": "alphafold3",
        "version": 1,
    }
    homodimer_j = {
        "name": f"{cand['cand_id']}_homodimer_2x",
        "modelSeeds": [int(seed)],
        "sequences": dim_seqs,
        "dialect": "alphafold3",
        "version": 1,
    }
    return apo_j, homodimer_j


def compute_termini_diagnostic_distances(
    struct_path: Path,
    *,
    binder_chain: str = "B",
    target_chain: str = "A",
    full_bare_map: structure.FullBareStericMap | None = None,
) -> dict[str, float]:
    """Measure purely diagnostic N-term & C-term distances to Factor C (`A` & `full994`) and glycan atoms."""
    cx = structure.load_structure(struct_path, target_chain=target_chain, binder_chain=binder_chain, glycan_chain_ids=None)
    b_ch = cx.all_chains.get(binder_chain)
    t_ch = cx.all_chains.get(target_chain)
    if b_ch is None or b_ch.n_res == 0:
        return {"nterm_min_dist_factorc_A": -1.0, "nterm_min_dist_glycan_A": -1.0, "cterm_min_dist_factorc_A": -1.0, "cterm_min_dist_glycan_A": -1.0}
    gly_pts = [ch.xyz for ch in cx.glycan_chains.values() if len(ch.xyz) > 0]
    g_xyz = np.vstack(gly_pts) if gly_pts else np.zeros((0, 3), dtype=np.float64)
    n_pts = b_ch.xyz[b_ch.atom_res == 0]
    c_pts = b_ch.xyz[b_ch.atom_res == (b_ch.n_res - 1)]

    def _d(pts: np.ndarray, ref: np.ndarray) -> float:
        if len(pts) == 0 or len(ref) == 0:
            return 99.9
        return round(float(np.linalg.norm(pts[:, None, :] - ref[None, :, :], axis=-1).min()), 2)

    t_xyz = t_ch.xyz if (t_ch is not None and len(t_ch.xyz) > 0) else np.zeros((0, 3), dtype=np.float64)
    d_n_fc = _d(n_pts, t_xyz)
    d_c_fc = _d(c_pts, t_xyz)
    if full_bare_map is not None and t_ch is not None and t_ch.n_res >= len(full_bare_map.s4_ca):
        # Diagnostic full994 distance if Sushi 4 / CTLD aligns
        try:
            rmin = min(int(r) for r in t_ch.resids)
            lo = rmin if rmin < 100 else full_bare_map.s4_range[0]
            hi = lo + len(full_bare_map.s4_ca) - 1
            ca_t = np.asarray([t_ch._atom_coord(ri, "CA") for ri, rv in enumerate(t_ch.resids) if lo <= int(rv) <= hi], dtype=np.float64)
            if len(ca_t) == len(full_bare_map.s4_ca):
                rot, mc, tc = structure.kabsch_align(ca_t, full_bare_map.s4_ca)
                d_n_fc = min(d_n_fc, _d((n_pts - mc) @ rot + tc, full_bare_map.domain_heavy_xyz))
                d_c_fc = min(d_c_fc, _d((c_pts - mc) @ rot + tc, full_bare_map.domain_heavy_xyz))
        except Exception:
            pass
    return {
        "nterm_min_dist_factorc_A": d_n_fc,
        "nterm_min_dist_glycan_A": _d(n_pts, g_xyz),
        "cterm_min_dist_factorc_A": d_c_fc,
        "cterm_min_dist_glycan_A": _d(c_pts, g_xyz),
    }


def score_wave15_complex(
    *,
    cand: Mapping[str, Any],
    struct_path: Path,
    summary_json: Path | Mapping[str, Any],
    confidences_json: Path | Mapping[str, Any] | None = None,
    af3_json: Path | Mapping[str, Any] | None = None,
    state_name: str = "pos_n624_a3g3f",
    full_bare_map: structure.FullBareStericMap | None = None,
    ctld_full_bare_map: structure.FullBareStericMap | None = None,
) -> dict[str, Any]:
    """Score one Wave 15 AF3 complex with `W11-58`, calibrated `W11-59/W11-60`, `holo <2.2A`, `N523 full994`, and diagnostics."""
    b_chains = tuple(str(b["chain_id"]) for b in cand.get("binder_chains", [{"chain_id": "B"}]))
    fb_use = ctld_full_bare_map if state_name == "n523_ctld_a3g3f" else full_bare_map
    sc = cs5.score_5state_af3_result(
        struct_path,
        summary_json,
        confidences_json=confidences_json,
        af3_json=af3_json,
        binder_chains=b_chains,
        full_bare_map=fb_use,
    )
    cx = structure.load_structure(struct_path, target_chain="A", binder_chain=b_chains[0], glycan_chain_ids=None)
    roles = sc["glycan_role_resolution"]
    resolved_gal_chains = [
        str(roles["gal_arm_chains"][g])
        for g in ("L", "M", "N")
        if roles.get("gal_arm_chains", {}).get(g)
    ]
    core_cf_chains = [str(c) for c in (roles.get("core_cf_chains") or ()) if c]
    all_stem_chains = [str(c) for c in (list(roles.get("stem_chains", ())) + list(roles.get("fuc_chains", ()))) if c]
    w11_59 = scoring.compute_w11_59_per_gal_metrics(
        cx,
        mutable_chain=b_chains[0],
        binder_chains=b_chains,
        target_chain="A",
        target_gal_chains=resolved_gal_chains,
        stem_chains=core_cf_chains,
        ch_pi_max_dist=4.8,
        o4_hbond_max_dist=3.2,
    )
    b_parts = [cx.all_chains[c].xyz for c in b_chains if c in cx.all_chains and len(cx.all_chains[c].xyz) > 0]
    b_all_xyz = np.vstack(b_parts) if b_parts else np.zeros((0, 3), dtype=np.float64)
    stem_c45_all_diag = 0
    if len(b_all_xyz) > 0:
        for scid in set(all_stem_chains):
            g_ch = cx.glycan_chains.get(scid)
            if g_ch is not None and len(g_ch.xyz) > 0:
                stem_c45_all_diag += int(np.sum(np.linalg.norm(b_all_xyz[:, None, :] - g_ch.xyz[None, :, :], axis=-1) <= 4.5))
    w11_59["core_cf_c45"] = int(w11_59["w11_59_stem_c45"])
    w11_59["w11_59_stem_c45_diag"] = int(stem_c45_all_diag)

    t_ch = cx.all_chains.get("A", cx.target)
    if len(b_all_xyz) > 0 and len(t_ch.xyz) > 0:
        d_ba = np.linalg.norm(b_all_xyz[:, None, :] - t_ch.xyz[None, :, :], axis=-1)
        holo_prot_clash_22a = int(np.sum(d_ba.min(axis=1) < 2.2))
        holo_prot_pairs_22a = int(np.sum(d_ba < 2.2))
        holo_prot_min_dist_A = round(float(d_ba.min()), 3)
    else:
        holo_prot_clash_22a = 0
        holo_prot_pairs_22a = 0
        holo_prot_min_dist_A = 99.9

    diag_term = compute_termini_diagnostic_distances(
        struct_path,
        binder_chain=b_chains[0],
        target_chain="A",
        full_bare_map=fb_use,
    )
    ipsae_gal_d4: float | None = None
    if confidences_json is not None and resolved_gal_chains:
        try:
            conf_obj = (
                json.loads(Path(confidences_json).read_text(encoding="utf-8"))
                if isinstance(confidences_json, (str, Path))
                else dict(confidences_json)
            )
            if isinstance(conf_obj.get("pae"), list) and isinstance(conf_obj.get("token_chain_ids"), list):
                pae_arr = np.asarray(conf_obj["pae"], dtype=np.float64)
                tok_chains = [str(c) for c in conf_obj["token_chain_ids"]]
                if pae_arr.ndim == 2 and pae_arr.shape[0] == pae_arr.shape[1] == len(tok_chains):
                    tok_coords = scoring.extract_token_coords(
                        cx, tok_chains, protein_chains=["A", *b_chains]
                    )
                    vals = [
                        float(
                            scoring.compute_ipsae_min(
                                pae_arr,
                                tok_chains,
                                token_coords=tok_coords,
                                pae_cutoff=10.0,
                                dist_cutoff=10.0,
                                target_chain="A",
                                binder_chain=bc,
                                glycan_chains=resolved_gal_chains,
                                d0_glycan=4.0,
                            )["ipsae_glycan_min"]
                        )
                        for bc in b_chains
                    ]
                    if vals:
                        ipsae_gal_d4 = round(max(vals), 4)
        except Exception:
            ipsae_gal_d4 = None

    n_cys = int(cand.get("hygiene", {}).get("n_cys", sum(str(b.get("sequence", "")).count("C") for b in cand.get("binder_chains", [])) or str(cand.get("sequence", "")).count("C")))
    ecoli_cys_ok = n_cys == 0
    return {
        **sc,
        "w11_59": w11_59,
        "core_cf_c45": int(w11_59["core_cf_c45"]),
        "stem_c45_diag": int(stem_c45_all_diag),
        "holo_prot_clash_22a": holo_prot_clash_22a,
        "holo_prot_pairs_22a": holo_prot_pairs_22a,
        "holo_prot_min_dist_A": holo_prot_min_dist_A,
        "ipSAE_gal_d4": ipsae_gal_d4,
        "termini_diagnostic": diag_term,
        "ecoli_n_cys": n_cys,
        "ecoli_cys_ok": ecoli_cys_ok,
        "w11_58_covalent_ok": int(sc.get("n_broken_glycan_bonds", 0)) == 0,
    }


def _emit_candidate_af3_panel_jsons(
    cands: Sequence[Mapping[str, Any]],
    *,
    af3_in_dir: Path,
    n624_info: Mapping[str, Any],
    n523_info: Mapping[str, Any],
    states_filter: Sequence[str] | None = None,
    seed: int = 20261501,
    seed_offset: int = 0,
) -> list[dict[str, Any]]:
    """Write 5-state + `bare_s4s5` + `apo` + `homodimer_2x_diag` AF3 JSONs for validated candidates."""
    af3_in_dir.mkdir(parents=True, exist_ok=True)
    keep_st = set(states_filter) if states_filter is not None else None
    job_rows: list[dict[str, Any]] = []
    for idx, cand in enumerate(cands):
        cid = str(cand["cand_id"])
        cand_seed = int(seed) + int(seed_offset) + idx
        panel = cs5.build_5state_counterscreen_panel_for_candidate(
            cand,
            n624_target_info=n624_info,
            n523_target_info=n523_info,
            seed=cand_seed,
        )
        panel["bare_s4s5"] = w14b.build_wave14b_af3_json(
            name=f"{cid}_bare_s4s5",
            target_info=n624_info,
            binder_chains=cand["binder_chains"],
            glycoform=None,
            n_ca2_ions=0,
            seed=cand_seed,
        )
        apo_j, dim_j = build_stage0_apo_and_homodimer_jsons(cand, seed=cand_seed)
        panel["apo"] = apo_j
        panel["homodimer_2x_diag"] = dim_j
        paths_map: dict[str, str] = {}
        cdir = af3_in_dir / cid
        cdir.mkdir(parents=True, exist_ok=True)
        for st_name, payload in panel.items():
            if keep_st is not None and st_name not in keep_st:
                continue
            jp = cdir / f"{cid}_{st_name}.json"
            jp.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
            paths_map[st_name] = str(jp)
        job_rows.append(
            {
                "cand_id": cid,
                "track": cand["track"],
                "topology": cand["topology"],
                "length": cand["length"],
                "hygiene": cand["hygiene"],
                "msa_homolog_rows": cand["msa_homolog_rows"],
                "states": paths_map,
            }
        )
    return job_rows


def build_wave15_manifest_and_inputs(
    *,
    out_dir: Path,
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
    msa_json_099: Path | None = DEFAULT_099_MSA_JSON,
    seed104_cif: Path = DEFAULT_SEED104_CIF,
    full_bare_cif: Path | None = None,
    states_filter: Sequence[str] | None = None,
    seed: int = 20261501,
) -> dict[str, Any]:
    """Emit all Track 15-A (22) + Track 15-B1 (15) AF3 JSONs & Track 15-B2/15-C1 RFD4-Proteina specs cleanly."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n624_info = w14b.load_verified_s4s5_8ser_target(full_bare_cif=full_bare_cif)
    n523_info = cs5.load_verified_n523_ctld_3ser_target(full_bare_cif=full_bare_cif)

    cands_15a = build_track15a_candidates(gal3_msa_json=gal3_msa_json)
    cands_15b1 = build_track15b1_candidates(gal3_msa_json=gal3_msa_json, msa_json_099=msa_json_099)
    all_ready_cands = cands_15a + cands_15b1

    af3_in_dir = out_dir / "af3_inputs"
    job_rows = _emit_candidate_af3_panel_jsons(
        all_ready_cands,
        af3_in_dir=af3_in_dir,
        n624_info=n624_info,
        n523_info=n523_info,
        states_filter=states_filter,
        seed=int(seed),
    )

    rfd4_recipes: dict[str, Any] = {}
    if seed104_cif.exists():
        rfd4_recipes = prepare_track15b2_and_15c1_rfd4_inputs(
            out_dir=out_dir,
            seed104_cif=seed104_cif,
            full_bare_cif=full_bare_cif,
        )

    manifest_cands = [
        {k: v for k, v in c.items() if k != "binder_chains"}
        | {"binder_chain_ids": [str(b["chain_id"]) for b in c["binder_chains"]]}
        for c in all_ready_cands
    ]
    manifest = {
        "generated_utc": _utc_now(),
        "seed": int(seed),
        "rfd3_banned": True,
        "n624_cut_scar_audit": n624_info["cut_scar_audit"],
        "n523_cut_scar_audit": n523_info["cut_scar_audit"],
        "n_track15a": len(cands_15a),
        "n_track15b1": len(cands_15b1),
        "n_ready_single_chain_candidates": len(all_ready_cands),
        "rfd4_proteina_recipes": rfd4_recipes,
        "candidates": manifest_cands,
        "jobs": job_rows,
    }
    (out_dir / "wave15_multivalent_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {**manifest, "_candidates_full": all_ready_cands}


def build_rfd4_generate_plan(
    recipes: Mapping[str, Mapping[str, Any]],
    *,
    out_dir: Path,
    n_backbones_per_recipe: int = 128,
    batch_size: int = 8,
    n_mpnn_per_bb: int = 8,
    n_candidates_target: int = 28,
    seed: int = 20261501,
) -> dict[str, Any]:
    """Generate generous `RFD4-Proteina` (`N=128`) + polar `LigandMPNN` launch specs for Tracks 15-B2 & 15-C1."""
    plan: dict[str, Any] = {}
    for idx, (rname, rec) in enumerate(recipes.items()):
        r_out = out_dir / "rfd4_runs" / rname
        cmd = rfd4f.build_rfd4_generate_cmd(
            rfd4_gen=DEFAULT_RFD4_GEN,
            spec_yaml=Path(str(rec["spec_yaml"])),
            out_dir=r_out,
            run_name=f"w15_{rname}",
            n_designs=int(n_backbones_per_recipe),
            batch_size=int(batch_size),
            seed=int(seed) + idx * 100,
        )
        plan[rname] = {
            "track": rec["track"],
            "n_backbones": int(n_backbones_per_recipe),
            "n_mpnn_per_bb": int(n_mpnn_per_bb),
            "n_candidates_target": int(n_candidates_target),
            "rfd4_out_dir": str(r_out),
            "rfd4_cmd": cmd,
            "rfd4_env": rfd4f.build_rfd4_runtime_env(rfd4_data=DEFAULT_RFD4_DATA, hf_cache=DEFAULT_HF_CACHE),
        }
    return plan


def convert_rfd4_cif_to_mpnn_pdb(
    cif_path: Path,
    out_pdb: Path,
    *,
    design_chain: str,
    target_chain: str = "A",
) -> dict[str, Any]:
    """Convert RFD4 `.cif` backbone into contiguous `1..L` `.pdb` preserving target, partner & A3G3F sugar chains."""
    cx = structure.load_structure(cif_path, target_chain=target_chain, binder_chain=design_chain, glycan_chain_ids=None)
    if design_chain not in cx.all_chains or cx.all_chains[design_chain].n_res == 0:
        raise ValueError(f"Missing design chain {design_chain!r} in RFD4 CIF {cif_path}")

    gly_set = set(cx.glycan_chains.keys()) | set(A3G3F_CHAIN_IDS)
    other_prot_cids = sorted(
        cid
        for cid, ch in cx.all_chains.items()
        if cid != design_chain
        and cid not in gly_set
        and ch.n_res > 0
        and all(rn.strip().upper() in structure.STANDARD_AA3 for rn in ch.resnames)
    )
    gly_cids = sorted(
        cid
        for cid, ch in cx.all_chains.items()
        if cid not in other_prot_cids and cid != design_chain and ch.n_res > 0
    )
    polymer_chain_order = other_prot_cids + [design_chain]

    lines: list[str] = []
    serial = 1

    def _emit_chain(cid: str, ch: structure.ChainAtoms, *, record: str, contiguous_remap: bool) -> None:
        nonlocal serial
        for r_idx in range(ch.n_res):
            rn = str(ch.resnames[r_idx]).strip().upper()
            rid = (r_idx + 1) if contiguous_remap else int(ch.resids[r_idx])
            a_idxs = np.nonzero(ch.atom_res == r_idx)[0]
            for ai in a_idxs:
                an = str(ch.atom_names[ai]).strip()
                el = str(ch.elements[ai]).strip().upper() or an[0]
                xyz = ch.xyz[ai]
                an_fld = f" {an:<3s}" if len(an) < 4 else an[:4]
                lines.append(
                    f"{record:<6s}{serial:5d} {an_fld:4s} {rn:>3s} {cid:1s}{rid:4d}    "
                    f"{float(xyz[0]):8.3f}{float(xyz[1]):8.3f}{float(xyz[2]):8.3f}"
                    f"  1.00  0.00          {el:>2s}"
                )
                serial += 1
        lines.append(f"TER   {serial:5d}")
        serial += 1

    for cid in other_prot_cids:
        _emit_chain(cid, cx.all_chains[cid], record="ATOM", contiguous_remap=False)
    for cid in gly_cids:
        _emit_chain(cid, cx.all_chains[cid], record="HETATM", contiguous_remap=False)
    b_ch = cx.all_chains[design_chain]
    _emit_chain(design_chain, b_ch, record="ATOM", contiguous_remap=True)
    lines.append("END")

    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "pdb_path": str(out_pdb),
        "design_chain": design_chain,
        "design_len": int(b_ch.n_res),
        "polymer_chain_order": polymer_chain_order,
        "design_chain_idx": len(polymer_chain_order) - 1,
        "glycan_chains": gly_cids,
    }


def extract_rfd4_native_candidate(
    bb_struct: Path,
    *,
    design_chain: str,
    target_chain: str = "A",
    frozen_n_prefix: int = 0,
    frozen_c_suffix: int = 0,
    native_pro_positions_1based: Sequence[int] = (),
) -> dict[str, Any] | None:
    """Extract RFD4-Proteina native co-designed sequence from `bb_struct` enforcing `0 Cys / 0 de novo Pro / 0 sequon`."""
    if not bb_struct.exists():
        return None
    cx = structure.load_structure(bb_struct, target_chain=target_chain, binder_chain=design_chain, glycan_chain_ids=None)
    b_ch = cx.all_chains.get(design_chain)
    if b_ch is None or b_ch.n_res == 0:
        return None
    b_seq = "".join(scoring.AA3_TO_1.get(str(rn).strip().upper(), "X") for rn in b_ch.resnames)
    if not b_seq or "X" in b_seq:
        return None
    if "C" in b_seq or SEQUON_RE.search(b_seq):
        return None
    end_idx = len(b_seq) - int(frozen_c_suffix) if int(frozen_c_suffix) > 0 else len(b_seq)
    designed_slice = b_seq[int(frozen_n_prefix) : end_idx]
    if "P" in designed_slice or "C" in designed_slice or SEQUON_RE.search(designed_slice):
        return None
    if not native_pro_positions_1based and int(frozen_n_prefix) == 0 and int(frozen_c_suffix) == 0:
        hyg = check_ecoli_and_de_novo_hygiene(b_seq, label=f"rfd4_native:{bb_struct.stem}")
        if not hyg["hygiene_ok"]:
            return None
    elif native_pro_positions_1based:
        hyg = check_ecoli_and_de_novo_hygiene(
            b_seq, label=f"rfd4_native:{bb_struct.stem}", native_pro_positions_1based=native_pro_positions_1based
        )
        if not hyg["hygiene_ok"]:
            return None
    return {
        "sequence": b_seq,
        "designed_slice": designed_slice,
        "confidence": 1.0,
        "seq_source": "rfd4_native",
        "is_rfd4_native": True,
        "header": f"rfd4_native:{bb_struct.stem}",
    }


def parse_mpnn_clean_candidates(
    fa_path: Path,
    *,
    design_chain_idx: int = -1,
    expected_len: int | None = None,
    frozen_n_prefix: int = 0,
    frozen_c_suffix: int = 0,
    include_native: bool = True,
    seq_source: str = "mpnn",
) -> list[dict[str, Any]]:
    """Parse MPNN `.fa` output (including RFD4 native template when clean) and enforce `0 Cys / 0 de novo Pro / 0 sequon`."""
    if not fa_path.exists():
        return []
    records: list[tuple[str, str]] = []
    cur_hdr: str | None = None
    seq_buf: list[str] = []
    for raw in fa_path.read_text(encoding="utf-8").splitlines():
        ln = raw.strip()
        if not ln:
            continue
        if ln.startswith(">"):
            if cur_hdr is not None:
                records.append((cur_hdr, "".join(seq_buf)))
            cur_hdr = ln[1:].strip()
            seq_buf = []
        else:
            seq_buf.append(ln)
    if cur_hdr is not None:
        records.append((cur_hdr, "".join(seq_buf)))

    out: list[dict[str, Any]] = []
    seen_map: dict[str, dict[str, Any]] = {}
    for hdr, raw_seq in records:
        is_native = ("id=" not in hdr) and (len(records) > 1)
        if is_native and not include_native:
            continue
        parts = [p.strip().upper() for p in re.split(r"[:/]", raw_seq) if p.strip()]
        if not parts:
            continue
        idx_pick = design_chain_idx if (-len(parts) <= design_chain_idx < len(parts)) else -1
        b_seq = parts[idx_pick]
        if expected_len is not None and len(b_seq) != int(expected_len):
            matched = [p for p in parts if len(p) == int(expected_len)]
            if not matched:
                continue
            b_seq = matched[-1]
        # Cytoplasmic E. coli n_cys == 0 globally + 0 Pro / 0 N-X-S/T in all designed residues
        if "C" in b_seq or SEQUON_RE.search(b_seq):
            continue
        end_idx = len(b_seq) - int(frozen_c_suffix) if int(frozen_c_suffix) > 0 else len(b_seq)
        designed_slice = b_seq[int(frozen_n_prefix) : end_idx]
        if "P" in designed_slice or "C" in designed_slice or SEQUON_RE.search(designed_slice):
            continue
        m_conf = re.search(r"overall_confidence=([-+]?\d*\.?\d+)", hdr)
        conf = float(m_conf.group(1)) if m_conf else (1.0 if is_native else 0.0)
        src_lbl = "rfd4_native" if is_native else str(seq_source)
        if b_seq in seen_map:
            prev = seen_map[b_seq]
            if not is_native and (not prev.get("is_rfd4_native") or conf > 0.0):
                prev["confidence"] = max(float(prev["confidence"]), conf)
            if is_native:
                prev["is_rfd4_native"] = True
            prev.setdefault("seq_sources", [prev.get("seq_source", src_lbl)])
            if src_lbl not in prev["seq_sources"]:
                prev["seq_sources"].append(src_lbl)
            continue
        rec = {
            "sequence": b_seq,
            "designed_slice": designed_slice,
            "confidence": conf,
            "seq_source": src_lbl,
            "seq_sources": [src_lbl],
            "is_rfd4_native": bool(is_native),
            "header": hdr,
        }
        seen_map[b_seq] = rec
        out.append(rec)
    out.sort(key=lambda r: (0 if r.get("is_rfd4_native") else 1, -float(r["confidence"])))
    return out


def _wrap_with_flock(cmd: Sequence[str], gpu_lock_path: Path | None) -> list[str]:
    """Wrap subprocess CLI with shared non-exclusive GPU flock (`flock -s <lock>`) when lock path is set."""
    items = [str(x) for x in cmd]
    if gpu_lock_path is None:
        return items
    return ["flock", "-s", str(gpu_lock_path), *items]


def build_stage0_apo_af3_batch_cmd(
    *,
    input_dir: Path,
    output_dir: Path,
    af3_py: Path = DEFAULT_AF3_PY,
    af3_dir: Path = DEFAULT_AF3_DIR,
    af3_model_dir: Path = DEFAULT_AF3_MODEL_DIR,
    af3_db_dir: Path = DEFAULT_AF3_DB_DIR,
    jax_cache_dir: Path = DEFAULT_JAX_CACHE_DIR,
    buckets: str = "256,384",
) -> list[str]:
    """Build Stage 0 batched AF3 `apo` fold CLI (`--run_data_pipeline=false`) matching `work`."""
    return [
        str(af3_py),
        str(af3_dir / "run_alphafold.py"),
        f"--input_dir={input_dir}",
        f"--output_dir={output_dir}",
        f"--model_dir={af3_model_dir}",
        f"--db_dir={af3_db_dir}",
        f"--jax_compilation_cache_dir={jax_cache_dir}",
        "--run_data_pipeline=false",
        "--resolve_msa_overlaps=false",
        "--force_output_dir=true",
        "--num_recycles=3",
        "--num_diffusion_samples=1",
        f"--buckets={buckets}",
    ]


def _extract_chain_ca_coords(cif_path: Path, chain_id: str) -> np.ndarray:
    """Extract ordered CA coordinates for `chain_id` from a CIF/PDB structure."""
    if not cif_path.exists():
        return np.zeros((0, 3), dtype=np.float64)
    cx = structure.load_structure(cif_path, target_chain="A", binder_chain=chain_id, glycan_chain_ids=None)
    ch = cx.all_chains.get(chain_id)
    if ch is None or ch.n_res == 0:
        return np.zeros((0, 3), dtype=np.float64)
    pts: list[np.ndarray] = []
    for ri in range(ch.n_res):
        coord = ch._atom_coord(ri, "CA")
        if coord is None:
            return np.zeros((0, 3), dtype=np.float64)
        pts.append(coord)
    return np.asarray(pts, dtype=np.float64)


def compute_stage0_apo_scrmsd(
    pred_cif: Path,
    backbone_cif: Path,
    *,
    pred_chain: str = "A",
    backbone_chain: str = "B",
) -> float | None:
    """Compute CA Kabsch scRMSD (Å) between Stage 0 AF3 `apo` prediction and RFD4 design backbone."""
    ca_bb = _extract_chain_ca_coords(backbone_cif, backbone_chain)
    ca_pred = _extract_chain_ca_coords(pred_cif, pred_chain)
    if len(ca_bb) == 0 or len(ca_pred) == 0 or len(ca_bb) != len(ca_pred):
        return None
    rot, mc, tc = structure.kabsch_align(ca_pred, ca_bb)
    aln = (ca_pred - mc) @ rot + tc
    return round(float(np.sqrt(np.mean(np.sum((aln - ca_bb) ** 2, axis=1)))), 4)


def evaluate_stage0_apo_candidate(
    *,
    recipe_name: str,
    seq_len: int,
    summary_json: Path | Mapping[str, Any],
    confidences_json: Path | Mapping[str, Any] | None = None,
    pred_cif: Path | None = None,
    backbone_cif: Path | None = None,
    design_chain: str = "B",
    ptm_min: float | None = None,
    plddt_min: float | None = None,
    scrmsd_max: float | None = None,
) -> dict[str, Any]:
    """Evaluate Stage 0 `apo` AF3 prediction with size-calibrated gates (`<90 aa`: pLDDT>=82, scRMSD<=2.0, pTM>=0.55; `15c1`: pTM>=0.75, pLDDT>=82, scRMSD<=2.5)."""
    is_small = int(seq_len) < 90 or str(recipe_name) == "15b2_s4_miniprotein"
    gate_cfg = STAGE0_APO_GATES["small_domain" if is_small else "15c1"]
    eff_ptm_min = float(gate_cfg["ptm_min"] if ptm_min is None else ptm_min)
    eff_plddt_min = float(gate_cfg["plddt_min"] if plddt_min is None else plddt_min)
    eff_scrmsd_max = float(gate_cfg["scrmsd_max"] if scrmsd_max is None else scrmsd_max)

    summ = (
        json.loads(Path(summary_json).read_text(encoding="utf-8"))
        if isinstance(summary_json, (str, Path))
        else dict(summary_json)
    )
    apo_ptm = float(summ.get("ptm") or 0.0)
    apo_plddt = 0.0
    if confidences_json is not None:
        conf = (
            json.loads(Path(confidences_json).read_text(encoding="utf-8"))
            if isinstance(confidences_json, (str, Path))
            else dict(confidences_json)
        )
        pl_arr = conf.get("atom_plddts") or []
        if pl_arr:
            apo_plddt = round(float(np.mean(pl_arr)), 2)

    bb_has_ca = False
    scrmsd: float | None = None
    if backbone_cif is not None and Path(backbone_cif).exists():
        bb_has_ca = len(_extract_chain_ca_coords(Path(backbone_cif), design_chain)) > 0
    if pred_cif is not None and backbone_cif is not None and bb_has_ca:
        scrmsd = compute_stage0_apo_scrmsd(
            Path(pred_cif),
            Path(backbone_cif),
            pred_chain="A",
            backbone_chain=design_chain,
        )

    ptm_ok = apo_ptm >= eff_ptm_min
    plddt_ok = (apo_plddt >= eff_plddt_min) if confidences_json is not None else True
    scrmsd_ok = (scrmsd is not None and scrmsd <= eff_scrmsd_max) if bb_has_ca else True
    passed = bool(ptm_ok and plddt_ok and scrmsd_ok)
    return {
        "passed": passed,
        "is_small_domain": is_small,
        "apo_ptm": round(apo_ptm, 4),
        "apo_plddt": apo_plddt,
        "apo_scrmsd_A": scrmsd,
        "ptm_min": eff_ptm_min,
        "plddt_min": eff_plddt_min,
        "scrmsd_max": eff_scrmsd_max,
        "ptm_ok": ptm_ok,
        "plddt_ok": plddt_ok,
        "scrmsd_ok": scrmsd_ok,
    }


def run_rfd4_end_to_end(
    *,
    out_dir: Path,
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
    msa_json_099: Path | None = DEFAULT_099_MSA_JSON,
    seed104_cif: Path = DEFAULT_SEED104_CIF,
    full_bare_cif: Path | None = None,
    rfd4_py: Path = DEFAULT_RFD4_PY,
    check_script: Path = DEFAULT_CHECK_SCRIPT,
    inspect_script: Path = DEFAULT_INSPECT_SCRIPT,
    mpnn_py: Path = DEFAULT_MPNN_PY,
    mpnn_dir: Path = DEFAULT_MPNN_DIR,
    ckpt_path: Path = DEFAULT_LIG_MPNN_CKPT,
    sol_ckpt_path: Path | None = DEFAULT_SOL_MPNN_CKPT,
    include_rfd4_native: bool = True,
    af3_py: Path = DEFAULT_AF3_PY,
    af3_dir: Path = DEFAULT_AF3_DIR,
    af3_model_dir: Path = DEFAULT_AF3_MODEL_DIR,
    af3_db_dir: Path = DEFAULT_AF3_DB_DIR,
    jax_cache_dir: Path = DEFAULT_JAX_CACHE_DIR,
    gpu_lock_path: Path | None = DEFAULT_GPU_LOCK_PATH,
    stage0_apo_ptm_15b2: float = STAGE0_APO_PTM_MIN["15b2_s4_miniprotein"],
    stage0_apo_ptm_15c1: float = STAGE0_APO_PTM_MIN["15c1_loop54_57"],
    stage0_apo_plddt_min: float = STAGE0_APO_GATES["small_domain"]["plddt_min"],
    stage0_apo_scrmsd_max_15b2: float = STAGE0_APO_GATES["small_domain"]["scrmsd_max"],
    stage0_apo_scrmsd_max_15c1: float = STAGE0_APO_GATES["15c1"]["scrmsd_max"],
    stage0_apo_pool_mult: int = 2,
    n_backbones_per_recipe: int = 128,
    batch_size: int = 8,
    n_mpnn_per_bb: int = 8,
    n_candidates_target: int = 28,
    n_shards: int = 3,
    shard_names: Sequence[str] | None = None,
    states_filter: Sequence[str] | None = None,
    seed: int = 20261501,
    runner: Any = subprocess.run,
) -> dict[str, Any]:
    """Run full Track 15-B2/15-C1 pipeline: AtomWorks -> flock rfd4-generate -> PDB -> RFD4-native + core-preserving MPNN -> Stage 0 apo AF3 gate -> assembly."""
    base_mf = build_wave15_manifest_and_inputs(
        out_dir=out_dir,
        gal3_msa_json=gal3_msa_json,
        msa_json_099=msa_json_099,
        seed104_cif=seed104_cif,
        full_bare_cif=full_bare_cif,
        states_filter=states_filter,
        seed=seed,
    )
    recipes = base_mf.get("rfd4_proteina_recipes") or {}
    if not recipes:
        raise FileNotFoundError(f"Cannot run RFD4-Proteina: missing seed104 CIF {seed104_cif}")

    aw_done = out_dir / ".done_rfd4_atomworks"
    if not aw_done.exists():
        run_atomworks_author_and_validate_recipes(
            recipes,
            rfd4_py=rfd4_py,
            check_script=check_script,
            inspect_script=inspect_script,
        )
        aw_done.write_text(_utc_now() + "\n", encoding="utf-8")

    plan = build_rfd4_generate_plan(
        recipes,
        out_dir=out_dir,
        n_backbones_per_recipe=n_backbones_per_recipe,
        batch_size=batch_size,
        n_mpnn_per_bb=n_mpnn_per_bb,
        n_candidates_target=n_candidates_target,
        seed=seed,
    )

    rfd4_cands: list[dict[str, Any]] = []
    rfd4_summary: dict[str, Any] = {}
    linkers = list(FUSION_LINKERS_4_8AA.keys())
    tiers = ("N174A", "R144S")

    for r_idx, (rname, rec) in enumerate(recipes.items()):
        p_rec = plan[rname]
        r_out = Path(p_rec["rfd4_out_dir"])
        r_out.mkdir(parents=True, exist_ok=True)
        done_gen = out_dir / f".done_rfd4_gen_{rname}"
        if not done_gen.exists():
            env_gen = os.environ.copy()
            env_gen.update({str(k): str(v) for k, v in p_rec["rfd4_env"].items()})
            gen_cmd = _wrap_with_flock(p_rec["rfd4_cmd"], gpu_lock_path)
            res_g = runner(gen_cmd, env=env_gen, text=True, capture_output=True)
            if getattr(res_g, "returncode", 0) != 0:
                raise RuntimeError(f"rfd4-generate failed for {rname}: {getattr(res_g, 'stderr', '')}")
            done_gen.write_text(_utc_now() + "\n", encoding="utf-8")

        cifs = sorted(
            p for p in r_out.rglob("*.cif") if "traj" not in p.name.lower() and not p.name.startswith("ann_")
        )
        if not cifs:
            raise FileNotFoundError(f"No RFD4 generated .cif backbones found under {r_out}")

        mpnn_root = out_dir / "rfd4_mpnn" / rname
        mpnn_root.mkdir(parents=True, exist_ok=True)
        d_chain = str(rec["design_chain"])
        f_n = int(rec.get("frozen_b_n_prefix", 0))
        f_c = int(rec.get("frozen_b_c_suffix", 0))

        pool_seqs: list[dict[str, Any]] = []
        seen_seq_map: dict[str, dict[str, Any]] = {}
        n_rfd4_native_clean = 0
        for bb_i, bb_cif in enumerate(cifs):
            bb_dir = mpnn_root / bb_cif.stem
            bb_pdb = bb_dir / f"{bb_cif.stem}.pdb"
            bias_json = bb_dir / f"{bb_cif.stem}_bias.json"
            mpnn_out = bb_dir / "mpnn_out"
            sol_out = bb_dir / "soluble_mpnn_out"

            pdb_meta = convert_rfd4_cif_to_mpnn_pdb(bb_cif, bb_pdb, design_chain=d_chain)
            mp_meta = build_polar_interface_mpnn_inputs(
                bb_pdb,
                design_chain=d_chain,
                frozen_n_prefix=f_n,
                frozen_c_suffix=f_c,
                interface_dist_A=5.5,
                max_cb_neighbors=8,
                cb_neighbor_radius_A=10.0,
                out_bias_json=bias_json,
            )

            def _add_pool_row(row: Mapping[str, Any]) -> None:
                seq_k = str(row["sequence"])
                if seq_k in seen_seq_map:
                    prev = seen_seq_map[seq_k]
                    if not row.get("is_rfd4_native"):
                        prev["confidence"] = max(float(prev.get("confidence", 0.0)), float(row.get("confidence", 0.0)))
                    if row.get("is_rfd4_native"):
                        prev["is_rfd4_native"] = True
                    return
                rec_row = {
                    **row,
                    "backbone_cif": str(bb_cif),
                    "n_interface_biased_res": mp_meta["n_interface_biased_res"],
                    "n_buried_protected_res": mp_meta.get("n_buried_protected_res", 0),
                }
                seen_seq_map[seq_k] = rec_row
                pool_seqs.append(rec_row)

            if include_rfd4_native:
                nat_row = extract_rfd4_native_candidate(
                    bb_cif,
                    design_chain=d_chain,
                    frozen_n_prefix=f_n,
                    frozen_c_suffix=f_c,
                )
                if nat_row is not None:
                    n_rfd4_native_clean += 1
                    _add_pool_row(nat_row)

            done_mp = bb_dir / ".done_mpnn"
            if not done_mp.exists():
                mp_cmd = build_polar_ligandmpnn_cmd(
                    mpnn_py=mpnn_py,
                    mpnn_dir=mpnn_dir,
                    ckpt_path=ckpt_path,
                    pdb_path=bb_pdb,
                    out_dir=mpnn_out,
                    design_chain=d_chain,
                    bias_json_path=bias_json,
                    fixed_residues_str=mp_meta["fixed_residues_str"],
                    n_seqs=n_mpnn_per_bb,
                    seed=int(seed) + r_idx * 1000 + bb_i,
                )
                mp_locked_cmd = _wrap_with_flock(mp_cmd, gpu_lock_path)
                res_m = runner(mp_locked_cmd, cwd=str(mpnn_dir), text=True, capture_output=True)
                if getattr(res_m, "returncode", 0) != 0:
                    raise RuntimeError(f"LigandMPNN failed for {bb_cif}: {getattr(res_m, 'stderr', '')}")
                done_mp.write_text(_utc_now() + "\n", encoding="utf-8")

            use_sol = (
                rname == "15b2_s4_miniprotein"
                and sol_ckpt_path is not None
                and Path(sol_ckpt_path).exists()
            )
            if use_sol:
                done_sol = bb_dir / ".done_sol_mpnn"
                if not done_sol.exists():
                    sol_cmd = build_polar_solublempnn_cmd(
                        mpnn_py=mpnn_py,
                        mpnn_dir=mpnn_dir,
                        ckpt_path=Path(sol_ckpt_path),
                        pdb_path=bb_pdb,
                        out_dir=sol_out,
                        design_chain=d_chain,
                        bias_json_path=bias_json,
                        fixed_residues_str=mp_meta["fixed_residues_str"],
                        n_seqs=n_mpnn_per_bb,
                        seed=int(seed) + 50000 + r_idx * 1000 + bb_i,
                    )
                    sol_locked_cmd = _wrap_with_flock(sol_cmd, gpu_lock_path)
                    res_s = runner(sol_locked_cmd, cwd=str(mpnn_dir), text=True, capture_output=True)
                    if getattr(res_s, "returncode", 0) != 0:
                        raise RuntimeError(f"SolubleMPNN failed for {bb_cif}: {getattr(res_s, 'stderr', '')}")
                    done_sol.write_text(_utc_now() + "\n", encoding="utf-8")

            fa_sources: list[tuple[str, Path]] = []
            for fa_p in (
                sorted((sol_out / "seqs").glob("*.fa"))
                if (sol_out / "seqs").exists()
                else sorted(sol_out.glob("*.fa"))
            ):
                fa_sources.append(("soluble_mpnn", fa_p))
            for fa_p in (
                sorted((mpnn_out / "seqs").glob("*.fa"))
                if (mpnn_out / "seqs").exists()
                else sorted(mpnn_out.glob("*.fa"))
            ):
                fa_sources.append(("ligand_mpnn", fa_p))
            for src_lbl, fa_p in fa_sources:
                cleaned = parse_mpnn_clean_candidates(
                    fa_p,
                    design_chain_idx=int(pdb_meta["design_chain_idx"]),
                    expected_len=int(pdb_meta["design_len"]),
                    frozen_n_prefix=f_n,
                    frozen_c_suffix=f_c,
                    include_native=bool(include_rfd4_native),
                    seq_source=src_lbl,
                )
                for row in cleaned:
                    _add_pool_row(row)

        pool_seqs.sort(key=lambda r: (0 if r.get("is_rfd4_native") else 1, -float(r["confidence"])))

        # Stage 0 structural apo AF3 gate (size-calibrated: <90 aa pLDDT>=82 & scRMSD<=2.0 & pTM>=0.55; 15c1 pTM>=0.75 & pLDDT>=82 & scRMSD<=2.5)
        apo_min = float(stage0_apo_ptm_15b2 if rname == "15b2_s4_miniprotein" else stage0_apo_ptm_15c1)
        apo_scrmsd_lim = float(
            stage0_apo_scrmsd_max_15b2 if rname == "15b2_s4_miniprotein" else stage0_apo_scrmsd_max_15c1
        )
        stage0_limit = max(int(n_candidates_target) * max(1, int(stage0_apo_pool_mult)), int(n_candidates_target))
        stage0_pool = pool_seqs[:stage0_limit]
        stage0_root = out_dir / "rfd4_stage0_apo" / rname
        stage0_in = stage0_root / "inputs"
        stage0_out = stage0_root / "af3_out"
        stage0_in.mkdir(parents=True, exist_ok=True)
        stage0_out.mkdir(parents=True, exist_ok=True)

        stage0_rows: list[dict[str, Any]] = []
        for s_i, srow in enumerate(stage0_pool):
            tier = tiers[s_i % len(tiers)]
            s0_tag = f"s0_{rname}_{s_i + 1:03d}_{tier.lower()}"
            if rname == "15b2_s4_miniprotein":
                s0_seq = str(srow["sequence"])
                s0_msa = f">query\n{s0_seq}\n"
            else:
                rep1_s0 = _build_15c1_rep1_seq_and_msa(
                    cand_id=s0_tag,
                    chain_b_seq=str(srow["sequence"]),
                    frozen_n_prefix=f_n,
                    frozen_c_suffix=f_c,
                    gal3_mutant=tier,
                    gal3_msa_json=gal3_msa_json,
                )
                s0_seq = str(rep1_s0["sequence"])
                s0_msa = str(rep1_s0["msa_a3m"])
            s0_payload = {
                "name": s0_tag,
                "modelSeeds": [int(seed) + r_idx * 500 + s_i],
                "sequences": [
                    {
                        "protein": {
                            "id": "A",
                            "sequence": s0_seq,
                            "unpairedMsa": s0_msa,
                            "pairedMsa": "",
                            "templates": [],
                        }
                    }
                ],
                "dialect": "alphafold3",
                "version": 1,
            }
            (stage0_in / f"{s0_tag}.json").write_text(json.dumps(s0_payload, separators=(",", ":")) + "\n", encoding="utf-8")
            stage0_rows.append({**srow, "tier": tier, "stage0_tag": s0_tag, "stage0_seq": s0_seq})

        done_s0 = stage0_root / ".done_stage0_apo"
        if stage0_rows and not done_s0.exists():
            env_af3 = os.environ.copy()
            cur_path = env_af3.get("PATH", "")
            env_af3["PATH"] = f"{af3_py.parent}:{cur_path}" if cur_path else str(af3_py.parent)
            env_af3["XLA_FLAGS"] = "--xla_gpu_enable_triton_gemm=false"
            env_af3["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
            env_af3["TMPDIR"] = "<DATA_ROOT>/tmp"
            s0_cmd = _wrap_with_flock(
                build_stage0_apo_af3_batch_cmd(
                    input_dir=stage0_in,
                    output_dir=stage0_out,
                    af3_py=af3_py,
                    af3_dir=af3_dir,
                    af3_model_dir=af3_model_dir,
                    af3_db_dir=af3_db_dir,
                    jax_cache_dir=jax_cache_dir,
                ),
                gpu_lock_path,
            )
            res_s0 = runner(s0_cmd, env=env_af3, text=True, capture_output=True)
            if getattr(res_s0, "returncode", 0) != 0:
                raise RuntimeError(f"Stage 0 apo AF3 failed for {rname}: {getattr(res_s0, 'stderr', '')}")
            done_s0.write_text(_utc_now() + "\n", encoding="utf-8")

        passing_s0: list[dict[str, Any]] = []
        for srow in stage0_rows:
            found_s0 = _find_af3_job_outputs_multi([stage0_out], str(srow["stage0_tag"]))
            if found_s0 is None:
                continue
            s0_ev = evaluate_stage0_apo_candidate(
                recipe_name=rname,
                seq_len=len(str(srow["stage0_seq"])),
                summary_json=found_s0["summary"],
                confidences_json=found_s0.get("confidences"),
                pred_cif=found_s0["cif"],
                backbone_cif=Path(str(srow["backbone_cif"])),
                design_chain=d_chain,
                ptm_min=apo_min,
                plddt_min=float(stage0_apo_plddt_min),
                scrmsd_max=apo_scrmsd_lim,
            )
            if s0_ev["passed"]:
                passing_s0.append(
                    {
                        **srow,
                        "apo_stage0_ptm": float(s0_ev["apo_ptm"]),
                        "apo_stage0_plddt": float(s0_ev["apo_plddt"]),
                        "apo_stage0_scrmsd_A": s0_ev["apo_scrmsd_A"],
                        "apo_stage0_cif": str(found_s0["cif"]),
                    }
                )

        passing_s0.sort(
            key=lambda r: (
                -float(r.get("apo_stage0_plddt", 0.0)),
                float(r["apo_stage0_scrmsd_A"]) if r.get("apo_stage0_scrmsd_A") is not None else 99.9,
                -float(r["apo_stage0_ptm"]),
                -float(r["confidence"]),
            )
        )
        picked = passing_s0[: int(n_candidates_target)]
        for c_i, srow in enumerate(picked):
            tier = str(srow["tier"])
            base_cid = f"w15_{rname}_{c_i + 1:02d}_{tier.lower()}"
            if rname == "15b2_s4_miniprotein":
                lk = linkers[c_i % len(linkers)]
                assembled_pair = [
                    assemble_track15b2_quadrivalent(
                        cand_id=f"{base_cid}_hubcddb",
                        s4_miniprotein_seq=srow["sequence"],
                        gal3_mutant=tier,
                        linker_name=lk,
                        topology="hub_cd_db",
                        gal3_msa_json=gal3_msa_json,
                    ),
                    assemble_track15b2_cctri_abc(
                        cand_id=f"{base_cid}_cctriabc",
                        s4_miniprotein_seq=srow["sequence"],
                        gal3_mutant=tier,
                        linker_name=lk,
                        hinge_seq=CC_TRI_ABC_HINGE_15AA,
                        gal3_msa_json=gal3_msa_json,
                    ),
                ]
            else:
                assembled_pair = [
                    assemble_track15c1_trivalent(
                        cand_id=f"{base_cid}_hubcddb",
                        chain_b_seq=srow["sequence"],
                        frozen_n_prefix=f_n,
                        frozen_c_suffix=f_c,
                        gal3_mutant=tier,
                        topology="hub_cd_db",
                        gal3_msa_json=gal3_msa_json,
                    ),
                    assemble_track15c1_cctri_abc(
                        cand_id=f"{base_cid}_cctriabc",
                        chain_b_seq=srow["sequence"],
                        frozen_n_prefix=f_n,
                        frozen_c_suffix=f_c,
                        gal3_mutant=tier,
                        gal3_msa_json=gal3_msa_json,
                    ),
                ]
            for cand in assembled_pair:
                cand["rfd4_recipe"] = rname
                cand["rfd4_backbone_cif"] = srow["backbone_cif"]
                cand["mpnn_confidence"] = srow["confidence"]
                cand["stage0_apo_ptm"] = round(float(srow["apo_stage0_ptm"]), 4)
                cand["stage0_apo_plddt"] = round(float(srow.get("apo_stage0_plddt", 0.0)), 2)
                cand["stage0_apo_scrmsd_A"] = srow.get("apo_stage0_scrmsd_A")
                cand["stage0_apo_gate_min"] = apo_min
                cand["stage0_apo_cif"] = srow["apo_stage0_cif"]
                rfd4_cands.append(cand)

        rfd4_summary[rname] = {
            "n_backbones": len(cifs),
            "n_rfd4_native_clean": n_rfd4_native_clean,
            "n_clean_mpnn_seqs": len(pool_seqs),
            "n_stage0_apo_submitted": len(stage0_rows),
            "n_stage0_apo_pass": len(passing_s0),
            "stage0_apo_ptm_min": apo_min,
            "stage0_apo_plddt_min": float(stage0_apo_plddt_min),
            "stage0_apo_scrmsd_max_A": apo_scrmsd_lim,
            "n_assembled_candidates": len(picked),
        }

    n624_info = w14b.load_verified_s4s5_8ser_target(full_bare_cif=full_bare_cif)
    n523_info = cs5.load_verified_n523_ctld_3ser_target(full_bare_cif=full_bare_cif)
    rfd4_jobs = _emit_candidate_af3_panel_jsons(
        rfd4_cands,
        af3_in_dir=out_dir / "af3_inputs",
        n624_info=n624_info,
        n523_info=n523_info,
        states_filter=states_filter,
        seed=int(seed),
        seed_offset=5000,
    )

    mf_path = out_dir / "wave15_multivalent_manifest.json"
    mf_disk = json.loads(mf_path.read_text(encoding="utf-8"))
    old_cands = [c for c in mf_disk.get("candidates", []) if not str(c.get("track", "")).startswith(("track_15b2", "track_15c1"))]
    old_jobs = [j for j in mf_disk.get("jobs", []) if not str(j.get("track", "")).startswith(("track_15b2", "track_15c1"))]
    new_cands_meta = [
        {k: v for k, v in c.items() if k != "binder_chains"}
        | {"binder_chain_ids": [str(b["chain_id"]) for b in c["binder_chains"]]}
        for c in rfd4_cands
    ]
    mf_disk["candidates"] = old_cands + new_cands_meta
    mf_disk["jobs"] = old_jobs + rfd4_jobs
    mf_disk["rfd4_execution_summary"] = rfd4_summary
    mf_disk["n_rfd4_candidates"] = len(rfd4_cands)
    mf_path.write_text(json.dumps(mf_disk, indent=2) + "\n", encoding="utf-8")

    all_jsons = [Path(p) for job in mf_disk["jobs"] for p in (job.get("states") or {}).values()]
    eff_shards = list(shard_names) if shard_names else resolve_shard_names(n_shards=n_shards)
    shards_meta = shard_af3_jsons_for_parallel_dispatch(
        all_jsons,
        shards_dir=out_dir / "shards",
        shard_names=eff_shards,
        n_shards=len(eff_shards),
        states_filter=states_filter,
        route_by_tokens=True,
    )
    return {
        "status": "WAVE15_RFD4_END_TO_END_DONE",
        "timestamp_utc": _utc_now(),
        "out_dir": str(out_dir),
        "rfd4_summary": rfd4_summary,
        "n_rfd4_candidates": len(rfd4_cands),
        "n_total_candidates": len(mf_disk["candidates"]),
        "shards": shards_meta,
    }


def resolve_shard_names(*, n_shards: int = 3, shard_names_csv: str = "") -> list[str]:
    if shard_names_csv.strip():
        out = [s.strip() for s in shard_names_csv.split(",") if s.strip()]
        if out:
            return out
    n = max(1, int(n_shards))
    if n == 3:
        return ["shard_colab1", "shard_colab2", "shard_work"]
    if n == 2:
        return ["shard_colab1", "shard_colab2"]
    return [f"shard_{i + 1}" for i in range(n)]


def shard_af3_jsons_for_parallel_dispatch(
    json_paths: Sequence[Path],
    *,
    shards_dir: Path,
    shard_names: Sequence[str] = ("shard_colab1", "shard_colab2", "shard_work"),
    n_shards: int | None = None,
    states_filter: Sequence[str] | None = None,
    route_by_tokens: bool = True,
) -> dict[str, Any]:
    """Validate AF3 JSON schema, LPT-balance across `N` shards, and route `>1024`-token jobs away from `16GB T4`."""
    eff_names = (
        resolve_shard_names(n_shards=n_shards)
        if (n_shards is not None and len(shard_names) != int(n_shards))
        else list(shard_names)
    )
    if not eff_names:
        raise ValueError("shard_names cannot be empty")
    items: list[tuple[int, Path, str]] = []
    for jp in json_paths:
        p = Path(jp)
        if not p.exists():
            continue
        if states_filter is not None and not any(p.stem.endswith(f"_{st}") for st in states_filter):
            continue
        payload = json.loads(p.read_text(encoding="utf-8"))
        # Schema validation required by colab_af3h_worker.py --mode validate --run_data_pipeline=false
        if payload.get("dialect") != "alphafold3" or int(payload.get("version", 0)) != 1:
            raise ValueError(f"AF3 JSON {p} invalid dialect/version for colab_af3h_worker.py")
        for seq_ent in payload.get("sequences") or []:
            if "protein" in seq_ent:
                prot = seq_ent["protein"]
                if "unpairedMsa" not in prot or "pairedMsa" not in prot or "templates" not in prot:
                    raise ValueError(f"AF3 JSON {p} missing pre-populated MSA/template fields required by --run_data_pipeline=false")
        tok = af3w.estimate_af3_json_tokens(payload)
        items.append((tok, p, str(payload.get("name", p.stem))))

    # Identify dedicated high-VRAM target shards (prefer shard_work / shard_colab1 for >1024 tokens)
    high_vram_pool = [nm for nm in eff_names if "work" in nm.lower()] or [eff_names[0]]
    colab_pool = [nm for nm in eff_names if nm not in high_vram_pool] or list(eff_names)

    items.sort(key=lambda x: (-x[0], x[2]))
    buckets: dict[str, dict[str, Any]] = {
        nm: {"dir": shards_dir / nm, "total_tokens": 0, "max_tokens": 0, "files": [], "n_gt1024": 0}
        for nm in eff_names
    }
    for nm in eff_names:
        d = shards_dir / nm
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    for tok, src_p, _nm in items:
        if route_by_tokens and tok > 1024:
            cand_pool = high_vram_pool
        elif route_by_tokens and tok <= 768 and len(eff_names) > 1:
            cand_pool = colab_pool
        else:
            cand_pool = eff_names
        pick = min(cand_pool, key=lambda nm: (buckets[nm]["total_tokens"], len(buckets[nm]["files"])))
        dst_p = buckets[pick]["dir"] / src_p.name
        shutil.copy2(src_p, dst_p)
        buckets[pick]["total_tokens"] += tok
        buckets[pick]["max_tokens"] = max(buckets[pick]["max_tokens"], tok)
        if tok > 1024:
            buckets[pick]["n_gt1024"] += 1
        buckets[pick]["files"].append(str(dst_p))

    summary_shards: dict[str, Any] = {}
    for nm, b in buckets.items():
        res_buckets, max_t = af3w.resolve_af3_buckets_for_inputs(b["dir"])
        has_full994 = any("full994" in Path(fp).name.lower() for fp in b["files"])
        # Keep huge >1400-token / full994 AF3 jobs on >=40 GB (G4/A100) and forbid 16GB T4 on >768-token complexes
        if max_t > 1400 or (has_full994 and max_t > 1024):
            gpu_rec = "G4,A100" if "work" not in nm.lower() else "work_A100_80GB"
        elif max_t > 1024:
            gpu_rec = "G4,A100,L4" if "work" not in nm.lower() else "work_A100_80GB"
        elif max_t > 768:
            gpu_rec = "G4,A100,L4"
        else:
            gpu_rec = "G4,A100,L4,T4"
        summary_shards[nm] = {
            "dir": str(b["dir"]),
            "n_jsons": len(b["files"]),
            "total_tokens": b["total_tokens"],
            "max_tokens": max_t,
            "n_gt1024_tokens": b["n_gt1024"],
            "recommended_gpu_waterfall": gpu_rec,
            "recommended_af3_buckets": list(res_buckets),
            "colab_cmd_preview": (
                f"python3 glyco_binders/scripts/run_wave11_colab_af3h.py --mode validate --gpu {gpu_rec} "
                f"--val-json-dir {b['dir']} --buckets {','.join(str(x) for x in res_buckets)} "
                f"--shard-id {nm}"
                if "work" not in nm.lower()
                else f"/opt/soft/anaconda3/envs/af3/bin/python /opt/soft/alphafold3/run_alphafold.py "
                f"--run_data_pipeline=false --input_dir={b['dir']} --buckets={','.join(str(x) for x in res_buckets)}"
            ),
        }
    out_meta = {
        "generated_utc": _utc_now(),
        "n_shards": len(eff_names),
        "n_total_jsons": len(items),
        "global_max_tokens": max((x[0] for x in items), default=0),
        "n_gt1024_tokens": sum(1 for tok, _, _ in items if tok > 1024),
        "shards": summary_shards,
    }
    (shards_dir / "wave15_shards_manifest.json").write_text(json.dumps(out_meta, indent=2) + "\n", encoding="utf-8")
    return out_meta


def _find_af3_job_outputs_multi(search_dirs: Sequence[Path], job_name: str) -> dict[str, Path] | None:
    """Locate AF3 CIF/summary/confidences inside flat or nested (`val_af3/`, `<job>/seed-*`) pred-dirs."""
    jn_low = job_name.lower()
    for base in search_dirs:
        if not base.exists():
            continue
        for root in (base, base / "val_af3", base / "raw_af3h_out" / "val_af3"):
            if not root.exists():
                continue
            for cand_d in (root / jn_low, root / job_name):
                found = w14b.find_af3_sample_files(cand_d)
                if found is not None:
                    return found
    return None


def score_wave15_pred_dirs(
    *,
    manifest_json: Path,
    pred_dirs: Sequence[Path],
    out_scores_json: Path,
    full_bare_cif: Path | None = None,
) -> dict[str, Any]:
    """Ingest Colab + work AF3 outputs across all Wave 15 states with `W11-58`, `W11-59`, `N523 full994` & diagnostics."""
    manifest = json.loads(Path(manifest_json).read_text(encoding="utf-8"))
    fb_cif = w14.resolve_full_bare_cif(full_bare_cif)
    fb_map = structure.load_full_bare_steric_map(fb_cif, exclude_ranges=((549, 726),))
    ctld_fb_map = structure.load_full_bare_steric_map(fb_cif, s4_range=(410, 548), exclude_ranges=((410, 548),))

    cands_by_id = {str(c["cand_id"]): c for c in manifest.get("candidates", [])}
    results: list[dict[str, Any]] = []
    for job in manifest.get("jobs", []):
        cid = str(job["cand_id"])
        c_meta = dict(cands_by_id.get(cid, {}))
        if not c_meta.get("track") and job.get("track"):
            c_meta["track"] = job.get("track")
        bchain_ids = c_meta.get("binder_chain_ids") or job.get("binder_chain_ids") or ["B"]
        c_meta.setdefault("binder_chains", [{"chain_id": str(c)} for c in bchain_ids])
        c_meta.setdefault("hygiene", job.get("hygiene", {}))

        state_scores: dict[str, dict[str, Any]] = {}
        for st_name, in_json_str in (job.get("states") or {}).items():
            in_p = Path(str(in_json_str))
            cand_names = [n for n in (in_p.stem, f"{cid}_{st_name}") if n]
            if st_name == "homodimer_2x_diag":
                cand_names.append(f"{cid}_homodimer_2x")
            found = None
            for jn in dict.fromkeys(cand_names):
                found = _find_af3_job_outputs_multi(pred_dirs, jn)
                if found is not None:
                    break
            if found is None:
                continue
            conf_p = found.get("confidences")
            if st_name in ("apo", "homodimer_2x_diag"):
                summ = json.loads(found["summary"].read_text(encoding="utf-8"))
                entry: dict[str, Any] = {
                    "ptm": float(summ.get("ptm") or 0.0),
                    "iptm": float(summ.get("iptm") or 0.0),
                    "ranking_score": float(summ.get("ranking_score") or 0.0),
                    "model_cif": str(found["cif"]),
                }
                if st_name == "homodimer_2x_diag":
                    cp = summ.get("chain_pair_iptm") or []
                    n_b = len(c_meta["binder_chains"])
                    if n_b == 1:
                        pair_max = (
                            float(cp[0][1])
                            if len(cp) >= 2 and len(cp[0]) >= 2 and cp[0][1] is not None
                            else 0.0
                        )
                        t1_chains, t2_chains = ["A"], ["B"]
                        prot_chains = ["A", "B"]
                    else:
                        idx1 = range(n_b)
                        idx2 = range(n_b, 2 * n_b)
                        pvals = [
                            float(cp[i][j])
                            for i in idx1
                            for j in idx2
                            if i < len(cp) and j < len(cp[i]) and cp[i][j] is not None
                        ]
                        pair_max = max(pvals) if pvals else 0.0
                        t1_chains = [chr(ord("A") + i) for i in idx1]
                        t2_chains = [chr(ord("A") + j) for j in idx2]
                        prot_chains = t1_chains + t2_chains
                    entry["iptm_conservative"] = round(max(entry["iptm"], pair_max), 4)
                    if conf_p is not None and conf_p.exists():
                        conf = json.loads(conf_p.read_text(encoding="utf-8"))
                        if "pae" in conf and "token_chain_ids" in conf:
                            cx_d = structure.load_structure(found["cif"], target_chain="A", binder_chain="B")
                            tok_chains = list(conf["token_chain_ids"])
                            tok_coords = scoring.extract_token_coords(cx_d, tok_chains, protein_chains=prot_chains)
                            ipsae_d = scoring.compute_ipsae_min(
                                np.asarray(conf["pae"], dtype=np.float64),
                                tok_chains,
                                token_coords=tok_coords,
                                pae_cutoff=10.0,
                                dist_cutoff=10.0,
                                target_chain=t1_chains[0],
                                binder_chain=t2_chains[0],
                                target_chains=t1_chains,
                                glycan_chains=[],
                            )
                            entry["ipsae"] = round(float(ipsae_d["ipsae_min"]), 4)
                state_scores[st_name] = entry
                continue
            af3_json_resolved: Path | None = in_p if in_p.exists() else None
            if af3_json_resolved is None:
                data_cands = sorted(found["cif"].parent.glob("*_data.json"))
                if data_cands:
                    af3_json_resolved = data_cands[0]
            sc = score_wave15_complex(
                cand=c_meta,
                struct_path=found["cif"],
                summary_json=found["summary"],
                confidences_json=conf_p if (conf_p is not None and conf_p.exists()) else None,
                af3_json=af3_json_resolved,
                state_name=st_name,
                full_bare_map=fb_map,
                ctld_full_bare_map=ctld_fb_map,
            )
            ac = w14b.extract_af3_confidence_metrics(
                found["summary"],
                conf_p if (conf_p is not None and conf_p.exists()) else None,
                binder_chains=tuple(str(b["chain_id"]) for b in c_meta["binder_chains"]),
            )
            state_scores[st_name] = {"model_cif": str(found["cif"]), **ac, **sc}

        req_s4 = str(c_meta.get("track", "")).startswith(("track_15b", "track_15c1", "track_15d"))
        has_sched_intra = all(
            k in (job.get("states") or {})
            for k in ("n624_a3g0f", "n624_a3g1f", "n624_a4g2f_iso1", "n624_a4g2f_iso2")
        )
        ev = (
            evaluate_wave15_candidate_gates(
                state_scores,
                require_weak_s4_anchor=req_s4,
                require_full_counterscreen=has_sched_intra,
            )
            if state_scores
            else {"wave15_gate_pass": False}
        )
        results.append(
            {
                "cand_id": cid,
                "track": c_meta.get("track"),
                "topology": c_meta.get("topology"),
                "length": c_meta.get("length"),
                "evaluation": ev,
                "states": state_scores,
            }
        )

    results.sort(
        key=lambda r: (
            -int(bool(r["evaluation"].get("wave15_gate_pass"))),
            -int(r["evaluation"].get("w11_59_n_gals_pass", 0)),
            -float((r["states"].get("pos_n624_a3g3f") or {}).get("gal_iptm_mean", 0.0)),
        )
    )
    payload = {
        "scored_utc": _utc_now(),
        "manifest_json": str(manifest_json),
        "pred_dirs": [str(d) for d in pred_dirs],
        "n_candidates": len(results),
        "n_wave15_pass": sum(1 for r in results if r["evaluation"].get("wave15_gate_pass")),
        "winner_ids": [r["cand_id"] for r in results if r["evaluation"].get("wave15_gate_pass")],
        "results": results,
    }
    out_scores_json.parent.mkdir(parents=True, exist_ok=True)
    out_scores_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def run_dry_check(args: argparse.Namespace) -> dict[str, Any]:
    """Zero-GPU preflight generating Track 15-A/B1 candidates, sharded AF3 JSONs, and optional RFD4 CPU validation."""
    states_flt = [s.strip() for s in str(args.emit_states).split(",") if s.strip()] if args.emit_states else None
    manifest = build_wave15_manifest_and_inputs(
        out_dir=args.out_dir,
        gal3_msa_json=args.gal3_msa_json,
        msa_json_099=args.msa_json_099,
        seed104_cif=args.seed104_cif,
        full_bare_cif=args.full_bare_cif,
        states_filter=states_flt,
        seed=int(args.seed),
    )
    all_jsons = [
        Path(p)
        for job in manifest["jobs"]
        for p in (job.get("states") or {}).values()
    ]
    shard_names = resolve_shard_names(
        n_shards=int(getattr(args, "n_shards", 3)),
        shard_names_csv=str(getattr(args, "shard_names", "")),
    )
    shards_meta = shard_af3_jsons_for_parallel_dispatch(
        all_jsons,
        shards_dir=args.out_dir / "shards",
        shard_names=shard_names,
        n_shards=len(shard_names),
        states_filter=states_flt,
        route_by_tokens=not bool(getattr(args, "no_token_routing", False)),
    )
    rfd4_plan = (
        build_rfd4_generate_plan(manifest["rfd4_proteina_recipes"], out_dir=args.out_dir, seed=int(args.seed))
        if manifest["rfd4_proteina_recipes"]
        else {}
    )
    rfd4_val: dict[str, Any] = {}
    if args.rfd4_cpu_check and manifest["rfd4_proteina_recipes"]:
        rfd4_val = run_atomworks_author_and_validate_recipes(
            manifest["rfd4_proteina_recipes"],
            rfd4_py=args.rfd4_py,
            check_script=args.check_script,
            inspect_script=args.inspect_script,
        )
    cands_full = manifest["_candidates_full"]
    return {
        "status": "WAVE15_MULTIVALENT_DRY_CHECK_PASS",
        "timestamp_utc": _utc_now(),
        "out_dir": str(args.out_dir),
        "n_track15a": manifest["n_track15a"],
        "n_track15b1": manifest["n_track15b1"],
        "rfd4_recipes": sorted(manifest["rfd4_proteina_recipes"].keys()),
        "rfd4_generate_plan": rfd4_plan,
        "rfd4_cpu_validation": rfd4_val,
        "shards": shards_meta,
        "all_n_cys_zero": all(c["hygiene"]["n_cys"] == 0 for c in cands_full),
        "all_hygiene_ok": all(c["hygiene"]["hygiene_ok"] for c in cands_full),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 15 Tracks 15-A/B1/B2/C1 Single-Chain Trivalent & Sushi 4 Lock Pipeline (ZERO RFD3).")
    ap.add_argument("--dry-check", action="store_true")
    ap.add_argument("--emit-json-only", action="store_true", help="Emit self-contained sharded AF3 JSONs (`shard_colab1`, `shard_colab2`, `shard_work`) only.")
    ap.add_argument("--emit-track15d", action="store_true", help="Emit Track 15-D (`CC-Tri-ABC + 099 T4/T6`) AF3 JSONs & mini-batches.")
    ap.add_argument("--enqueue-track15d", action="store_true", help="Also enqueue emitted Track 15-D mini-batches into `pool_queue/pending/` with priority=high.")
    ap.add_argument("--emit-track15d2", action="store_true", help="Emit Track 15-D2 long-tether (`CC-Tri-ABC + 099`, 14-20 aa linker, 15-18 aa hinge) AF3 JSONs & mini-batches.")
    ap.add_argument("--enqueue-track15d2", action="store_true", help="Also enqueue emitted Track 15-D2 mini-batches (`mb_20`, `mb_21`) into `pool_queue/pending/` with priority=high.")
    ap.add_argument("--overwrite-queue", action="store_true", help="Overwrite existing pending queue files when enqueuing.")
    ap.add_argument("--score-only", action="store_true", help="Ingest AF3 prediction outputs from `--pred-dirs` via unified Wave 15 scorer.")
    ap.add_argument("--rfd4-cpu-check", action="store_true", help="Run AtomWorks authoring + check_annotated_cif.py on work CPU.")
    ap.add_argument("--run-rfd4", action="store_true", help="Execute Track 15-B2/15-C1 RFD4-Proteina -> Polar LigandMPNN -> assembly -> sharded AF3 JSONs.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--manifest-json", type=Path, default=None)
    ap.add_argument("--pred-dirs", type=Path, nargs="+", default=[])
    ap.add_argument("--out-scores-json", type=Path, default=None)
    ap.add_argument("--n-shards", type=int, default=3)
    ap.add_argument("--shard-names", type=str, default="")
    ap.add_argument("--no-token-routing", action="store_true")
    ap.add_argument("--emit-states", type=str, default="", help="Optional comma-separated state filter (e.g. `pos_n624_a3g3f,bare_s4s5,apo`).")
    ap.add_argument("--gal3-msa-json", type=Path, default=DEFAULT_GAL3_MSA_JSON)
    ap.add_argument("--msa-json-099", type=Path, default=DEFAULT_099_MSA_JSON)
    ap.add_argument("--seed104-cif", type=Path, default=DEFAULT_SEED104_CIF)
    ap.add_argument("--full-bare-cif", type=Path, default=None)
    ap.add_argument("--rfd4-py", type=Path, default=DEFAULT_RFD4_PY)
    ap.add_argument("--check-script", type=Path, default=DEFAULT_CHECK_SCRIPT)
    ap.add_argument("--inspect-script", type=Path, default=DEFAULT_INSPECT_SCRIPT)
    ap.add_argument("--mpnn-py", type=Path, default=DEFAULT_MPNN_PY)
    ap.add_argument("--mpnn-dir", type=Path, default=DEFAULT_MPNN_DIR)
    ap.add_argument("--lig-mpnn-ckpt", type=Path, default=DEFAULT_LIG_MPNN_CKPT)
    ap.add_argument("--af3-py", type=Path, default=DEFAULT_AF3_PY)
    ap.add_argument("--af3-dir", type=Path, default=DEFAULT_AF3_DIR)
    ap.add_argument("--af3-model-dir", type=Path, default=DEFAULT_AF3_MODEL_DIR)
    ap.add_argument("--af3-db-dir", type=Path, default=DEFAULT_AF3_DB_DIR)
    ap.add_argument("--jax-cache-dir", type=Path, default=DEFAULT_JAX_CACHE_DIR)
    ap.add_argument("--gpu-lock-path", type=Path, default=DEFAULT_GPU_LOCK_PATH)
    ap.add_argument("--rfd4-n-backbones", type=int, default=128)
    ap.add_argument("--rfd4-batch-size", type=int, default=8)
    ap.add_argument("--rfd4-n-mpnn", type=int, default=8)
    ap.add_argument("--rfd4-n-candidates", type=int, default=28)
    ap.add_argument("--seed", type=int, default=20261501)
    args = ap.parse_args()

    if args.score_only:
        mf = args.manifest_json or (args.out_dir / "wave15_multivalent_manifest.json")
        out_s = args.out_scores_json or (args.out_dir / "wave15_multivalent_scores.json")
        rep = score_wave15_pred_dirs(
            manifest_json=mf,
            pred_dirs=args.pred_dirs,
            out_scores_json=out_s,
            full_bare_cif=args.full_bare_cif,
        )
        print(json.dumps({k: v for k, v in rep.items() if k != "results"}, indent=2))
        return 0

    if args.run_rfd4:
        states_flt = [s.strip() for s in str(args.emit_states).split(",") if s.strip()] if args.emit_states else None
        shard_names = resolve_shard_names(
            n_shards=int(getattr(args, "n_shards", 3)),
            shard_names_csv=str(getattr(args, "shard_names", "")),
        )
        rep = run_rfd4_end_to_end(
            out_dir=args.out_dir,
            gal3_msa_json=args.gal3_msa_json,
            msa_json_099=args.msa_json_099,
            seed104_cif=args.seed104_cif,
            full_bare_cif=args.full_bare_cif,
            rfd4_py=args.rfd4_py,
            check_script=args.check_script,
            inspect_script=args.inspect_script,
            mpnn_py=args.mpnn_py,
            mpnn_dir=args.mpnn_dir,
            ckpt_path=args.lig_mpnn_ckpt,
            af3_py=args.af3_py,
            af3_dir=args.af3_dir,
            af3_model_dir=args.af3_model_dir,
            af3_db_dir=args.af3_db_dir,
            jax_cache_dir=args.jax_cache_dir,
            gpu_lock_path=args.gpu_lock_path,
            n_backbones_per_recipe=int(args.rfd4_n_backbones),
            batch_size=int(args.rfd4_batch_size),
            n_mpnn_per_bb=int(args.rfd4_n_mpnn),
            n_candidates_target=int(args.rfd4_n_candidates),
            n_shards=len(shard_names),
            shard_names=shard_names,
            states_filter=states_flt,
            seed=int(args.seed),
        )
        print(json.dumps(rep, indent=2))
        return 0

    if args.emit_track15d or args.enqueue_track15d:
        states_flt = (
            tuple(s.strip() for s in str(args.emit_states).split(",") if s.strip())
            if args.emit_states
            else TRACK15D_STATES
        )
        rep = emit_track15d_af3_minibatches(
            out_dir=args.out_dir,
            gal3_msa_json=args.gal3_msa_json,
            msa_json_099=args.msa_json_099,
            full_bare_cif=args.full_bare_cif,
            states_filter=states_flt,
            seed=int(args.seed),
            enqueue=bool(args.enqueue_track15d),
            overwrite_queue=bool(args.overwrite_queue),
        )
        print(json.dumps(rep, indent=2))
        return 0

    if args.emit_track15d2 or args.enqueue_track15d2:
        states_flt = (
            tuple(s.strip() for s in str(args.emit_states).split(",") if s.strip())
            if args.emit_states
            else TRACK15D2_STATES
        )
        rep = emit_track15d2_af3_minibatches(
            out_dir=args.out_dir,
            gal3_msa_json=args.gal3_msa_json,
            msa_json_099=args.msa_json_099,
            full_bare_cif=args.full_bare_cif,
            states_filter=states_flt,
            seed=int(args.seed),
            enqueue=bool(args.enqueue_track15d2),
            overwrite_queue=bool(args.overwrite_queue),
        )
        print(json.dumps(rep, indent=2))
        return 0

    if args.dry_check or args.emit_json_only or args.rfd4_cpu_check:
        rep = run_dry_check(args)
        print(json.dumps(rep, indent=2))
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
