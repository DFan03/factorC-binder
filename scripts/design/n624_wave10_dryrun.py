#!/usr/bin/env python3
"""Wave 10 Phase 1 Dry Run: Heterobivalent ("AND-Gate") Glycoform-Specific N624 Binders.

Implements the approved Wave 10 Phase 1 Dry Run (`~2.5-4.0 GPU-h` cap):
  Track M1 (`50` backbones = `25` Option 1A + `25` Option 1B):
    - `stage_m1_prep`: Extract Option 1A (`H-K-N` LacNAc-Man, 36 heavy atoms, 38 bonds)
      and Option 1B (`G-I-L-J-M` Triantennary Fork, 61 heavy atoms, 65 bonds) from
      `arm2_a3g3f_model.cif`; write centered Chain-A PDBs with explicit CONECT records
      for `Proteina-Complexa` (verified via `LigandFeatures` load check) and annotated
      CIFs (`input_as_annotated_cif=true`, `C_CRD` on sugar heavy atoms, `C_HOT` strictly
      on distal `Gal+GlcNAc` atoms) for `RFD4-Proteina`.
    - `stage_m1_gen`: Arm 1A (`RFD4-Proteina v0.0.3`: `13` Opt 1A + `13` Opt 1B) and
      Arm 1B (`Proteina-Complexa`: `12` Opt 1A + `12` Opt 1B, single-pass, 400 steps).
    - `stage_m1_mpnn`: `LigandMPNN` (`--omit_AA CP`, `--ligand_mpnn_use_atom_context 1`,
      `2` seqs/bb, `0 Cys / 0 Pro / 0 sequon`) + Complexa `self` sequences iff `0/0/0`.
    - `stage_m1_graft`: `Man C1` exit-vector `RASA >= 0.40`, distal `Gal+GlcNAc` burial,
      and rigid Kabsch superposition onto `arm2_a3g3f_model.cif` (`H-K-N` / `G-I-L` /
      `G-J-M` for 1A; `G-I-L-J-M` for 1B) with `< 3.0 A` heavy-atom clash screen.
    - `stage_m1_af3`: Hot-JAX `AF3` multi-state counter-scoring on top `<= 24` grafted
      survivors (`[+LacNAc-Man, -GlcNAc-Man, -Man3]` for 1A; `[+Fork, -LacNAc-Man, -Man3]`
      for 1B).

  Track M2 (`30` `RFD4` `arm2` backbones + 5-Rung Attenuation Ladder):
    - `stage_m2_prep` & `stage_m2_gen`: `30` `RFD4` backbones on `arm2` (`215 aa`,
      `C_CRDGRP` on `A` `N,CA,C,O`, `C_SEQ` on `A`, `C_HOT` strictly on `SER614-GLU617`
      [`179-182`] + `PRO630-ARG633` [`195-198`], `binder_len 60-85`).
    - `stage_m2_gates`: `994-aa` `full_bare_model.cif` (`s4_start=549`) `clash_3A == 0`,
      `ReGlyco v0.2.3` at `N624` (`acceptance_ratio >= 0.80` & `min_dist >= 8.0 A`), and
      directed terminus check (`RASA >= 0.50`, `d_term_glycent <= 20 A`, `Sushi4` surface
      geodesic to `N523_CA >= 36 A`).
    - `stage_m2_af3`: Top `<= 10` survivors -> `SolubleMPNN` (`0/0/0`, `Ala <= 25%`,
      `2` seqs/bb) -> Hot-JAX `AF3` refold on `Sushi4`, `arm2`, and `homodimer`.
    - `stage_m2_ladder`: Top `<= 2` distinct `parent_backbone_id` WT leads -> peripheral rim
      enumeration (`0.15 <= RASA_complex <= 0.50`, `<= 2` contacts) -> `StaB-ddG` +
      `ThermoMPNN-D` + `tmol 0.2.0` -> 5-rung representatives (`R0..R4`, `R5_ctl`) +
      `AF3` pose-preservation check (`RMSD <= 1.5 A` to WT).
"""
from __future__ import annotations

import argparse
import csv
import glob
import heapq
import itertools
import json
import logging
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

DESIGN_DIR = Path(__file__).resolve().parent
HALL_DIR = DESIGN_DIR.parent / "hallucination"
REPO_ROOT = DESIGN_DIR.parent.parent
for _p in (str(DESIGN_DIR), str(HALL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import n624_glyco_bench as gb  # noqa: E402
import n624_glyco_wave3 as w3  # noqa: E402

LOG = logging.getLogger("n624_wave10_dryrun")

# ---------------- Constants, Offsets, Lineage Schema ----------------
UNIPROT_TO_ARM2_OFFSET = 435
UNIPROT_TO_FULL_BARE_OFFSET = 25

ARM2_LEN = 215
ARM2_N523_POS = 88
ARM2_N624_POS = 189
ARM2_S4_RANGE = (139, 201)
FULL_BARE_S4_START = 549

M2_HOTSPOT_RESIDUES_UNIPROT: tuple[int, ...] = (614, 615, 616, 617, 630, 631, 632, 633)
M2_HOTSPOT_RESIDUES_ARM2: tuple[int, ...] = tuple(r - UNIPROT_TO_ARM2_OFFSET for r in M2_HOTSPOT_RESIDUES_UNIPROT)

# Option 1A (`LacNAc-Man`, 3 sugars): H (MAN), K (NAG), N (GAL)
OPT1A_CHAINS: tuple[str, ...] = ("H", "K", "N")
OPT1A_BONDS: tuple[tuple[str, str, str, str], ...] = (
    ("H", "O2", "K", "C1"),
    ("K", "O4", "N", "C1"),
)
OPT1A_DISTAL_CHAINS: tuple[str, ...] = ("K", "N")
OPT1A_EXPECTED_ATOMS = 36
OPT1A_EXPECTED_BONDS = 38

# Option 1B (`Triantennary Fork`, 5 sugars): G (MAN), I (NAG), L (GAL), J (NAG), M (GAL)
OPT1B_CHAINS: tuple[str, ...] = ("G", "I", "L", "J", "M")
OPT1B_BONDS: tuple[tuple[str, str, str, str], ...] = (
    ("G", "O2", "I", "C1"),
    ("I", "O4", "L", "C1"),
    ("G", "O4", "J", "C1"),
    ("J", "O4", "M", "C1"),
)
OPT1B_DISTAL_CHAINS: tuple[str, ...] = ("I", "L", "J", "M")
OPT1B_EXPECTED_ATOMS = 61
OPT1B_EXPECTED_BONDS = 65

# Alternative 3-sugar LacNAc-Man arms on A3G3F for Option 1A grafting checks
OPT1A_GRAFTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("H-K-N", ("H", "K", "N")),
    ("G-I-L", ("G", "I", "L")),
    ("G-J-M", ("G", "J", "M")),
)
A3G3F_CORE_CHAINS: tuple[str, ...] = ("C", "D", "E", "F")
A3G3F_ALL_SUGAR_CHAINS: tuple[str, ...] = ("C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N")

# Mandatory Chaperone lineage columns across Wave 10 TSV outputs
CHAPERONE_LINEAGE_COLS: tuple[str, ...] = (
    "module_role",
    "parent_backbone_id",
    "sequence_track",
    "parent_wt_id",
    "ladder_rung",
    "mutation_set",
    "linker_id",
    "oracle_seed",
    "cys_cnt",
    "pro_cnt",
    "sequon_cnt",
)

AA1_TO_3: dict[str, str] = {v: k for k, v in w3.AA3_TO_1.items()}
RIM_TARGET_AAS: tuple[str, ...] = ("A", "S", "Q", "N")
RUNG_TARGET_BINS: tuple[tuple[str, float, float], ...] = (
    ("R1", 1.5, 2.0),
    ("R2", 2.3, 2.8),
    ("R3", 3.2, 3.8),
    ("R4", 4.0, 4.6),
)
RUNG_BINS_MAP: dict[str, tuple[float, float]] = {rung: (lo, hi) for rung, lo, hi in RUNG_TARGET_BINS}

VDW_RADII_SASA: dict[str, float] = {
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
    "P": 1.80,
}

# Server defaults (overridable via CLI)
DEFAULT_RUN_DIR = "<DATA_ROOT>/pd/runs/2026-11-26_n624_wave10_dryrun"
DEFAULT_ARM2_A3G3F_CIF = "<DATA_ROOT>/pd/runs/2026-11-24_N624_glyco_bench/targets/af3_out/arm2_a3g3f/arm2_a3g3f_model.cif"
DEFAULT_FULL_BARE_CIF = "<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_model.cif"
DEFAULT_MSA_JSON = "<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3_msa_cache/msa_full/msa_full_data.json"
DEFAULT_JAX_CACHE = "<DATA_ROOT>/tmp/jax_cache_af3"
DEFAULT_TMP_ROOT = "<DATA_ROOT>/tmp"
DEFAULT_RFD4_DIR = "<DATA_ROOT>/pd/tools/rfd4_proteina"
DEFAULT_RFD4_GEN = "<DATA_ROOT>/miniforge3/envs/rfd4/bin/rfd4-generate"
DEFAULT_RFD4_DATA = "<DATA_ROOT>/pd/weights/rfd4_proteina/data_path"
DEFAULT_COMPLEXA_DIR = "<DATA_ROOT>/pd/tools/Proteina-Complexa"
DEFAULT_COMPLEXA_PY = "<DATA_ROOT>/miniforge3/envs/complexa/bin/python"
DEFAULT_COMPLEXA_CKPT = "<DATA_ROOT>/pd/weights/proteina_complexa"
DEFAULT_COMPLEXA_AE = "<DATA_ROOT>/pd/weights/proteina_complexa/complexa_ligand_ae.ckpt"
DEFAULT_MPNN_DIR = "<DATA_ROOT>/pd/tools/LigandMPNN"
DEFAULT_MPNN_PY = "<DATA_ROOT>/miniforge3/envs/mpnn/bin/python"
DEFAULT_LIG_MPNN_CKPT = "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_v_32_010_25.pt"
DEFAULT_SOL_MPNN_CKPT = "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/solublempnn_v_48_020.pt"
DEFAULT_SC_MPNN_CKPT = "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_sc_v_32_002_16.pt"
DEFAULT_REGLYCO_BIN = "<DATA_ROOT>/pd/tools/reglyco/bin/reglyco"
DEFAULT_REGLYCO_GLYCANS = "<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/glycans.tsv"
DEFAULT_REGLYCO_CACHE = "<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/cache"
DEFAULT_STABDDG_DIR = "<DATA_ROOT>/pd/tools/StaB-ddG"
DEFAULT_STABDDG_PY = "<DATA_ROOT>/miniforge3/envs/stabddg/bin/python"
DEFAULT_THERMOMPNN_DIR = "<DATA_ROOT>/pd/tools/ThermoMPNN-D"
DEFAULT_THERMOMPNN_PY = "<DATA_ROOT>/miniforge3/envs/thermompnn/bin/python"
DEFAULT_RFD4_PY = "<DATA_ROOT>/miniforge3/envs/rfd4/bin/python"
DEFAULT_AF3_BUCKETS: tuple[int, ...] = (256, 384, 512)


# ---------------- Pure Geometry, Numbering, Sequence & IO Helpers ----------------
def seed_all(seed: int = 0) -> None:
    """Seed stdlib, NumPy, and (if installed) Torch deterministically."""
    random.seed(int(seed))
    np.random.seed(int(seed))
    try:
        import torch

        torch.manual_seed(int(seed))
    except ImportError:
        pass


def uniprot_to_arm2(uniprot_pos: int) -> int:
    """Convert UniProt P28175 residue number to 1-based `arm2` (`436..650`) index (offset -435)."""
    pos = int(uniprot_pos) - UNIPROT_TO_ARM2_OFFSET
    if not (1 <= pos <= ARM2_LEN):
        raise ValueError(f"UniProt {uniprot_pos} maps to arm2 {pos}, out of 1..{ARM2_LEN}")
    return pos


def uniprot_to_full_bare(uniprot_pos: int) -> int:
    """Convert UniProt P28175 residue number to 1-based `full_bare` (`994 aa`) index (offset -25)."""
    pos = int(uniprot_pos) - UNIPROT_TO_FULL_BARE_OFFSET
    if not (1 <= pos <= 994):
        raise ValueError(f"UniProt {uniprot_pos} maps to full_bare {pos}, out of 1..994")
    return pos


def count_seq_hygiene(seq: str) -> dict[str, Any]:
    """Return exact Cys, Pro, N-X-S/T sequon counts, Ala fraction, and `0/0/0` pass flag."""
    s = str(seq).strip().upper()
    cys = s.count("C")
    pro = s.count("P")
    sequon = len(gb.SEQUON_LOOKAHEAD_RE.findall(s))
    ala_frac = (s.count("A") / len(s)) if s else 0.0
    return {
        "sequence": s,
        "binder_len": len(s),
        "cys_cnt": int(cys),
        "pro_cnt": int(pro),
        "sequon_cnt": int(sequon),
        "ala_frac": round(float(ala_frac), 4),
        "hygiene_000_ok": int(bool(s) and cys == 0 and pro == 0 and sequon == 0),
    }


def make_lineage_fields(
    *,
    module_role: str,
    parent_backbone_id: str,
    sequence_track: str,
    parent_wt_id: str = "",
    ladder_rung: str = "",
    mutation_set: str = "",
    linker_id: str = "none",
    oracle_seed: int | str = 1,
    seq: str = "",
) -> dict[str, Any]:
    """Construct mandatory Chaperone lineage columns with verified `cys/pro/sequon` counts."""
    hyg = count_seq_hygiene(seq) if seq else {"cys_cnt": 0, "pro_cnt": 0, "sequon_cnt": 0}
    return {
        "module_role": str(module_role),
        "parent_backbone_id": str(parent_backbone_id),
        "sequence_track": str(sequence_track),
        "parent_wt_id": str(parent_wt_id),
        "ladder_rung": str(ladder_rung),
        "mutation_set": str(mutation_set),
        "linker_id": str(linker_id),
        "oracle_seed": oracle_seed,
        "cys_cnt": int(hyg["cys_cnt"]),
        "pro_cnt": int(hyg["pro_cnt"]),
        "sequon_cnt": int(hyg["sequon_cnt"]),
    }


def _ensure_lineage_cols(
    rows: Sequence[Mapping[str, Any]],
    extra_cols: Sequence[str] | None = None,
) -> list[str]:
    """Build deterministic column order placing mandatory Chaperone lineage columns first."""
    cols = list(CHAPERONE_LINEAGE_COLS)
    seen = set(cols)
    for c in extra_cols or ():
        if c not in seen:
            cols.append(c)
            seen.add(c)
    for r in rows:
        for k in r.keys():
            if k not in seen:
                cols.append(k)
                seen.add(k)
    return cols


def write_lineage_tsv(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    extra_cols: Sequence[str] | None = None,
) -> None:
    """Write TSV guaranteed to include all `CHAPERONE_LINEAGE_COLS` even on empty rows."""
    cols = _ensure_lineage_cols(rows, extra_cols=extra_cols)
    gb.write_tsv(path, rows, cols=cols)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _split_cif_row(line: str) -> list[str]:
    """Split a single mmCIF `_atom_site` data line respecting single/double quotes."""
    tokens: list[str] = []
    n = len(line)
    i = 0
    while i < n:
        while i < n and line[i].isspace():
            i += 1
        if i >= n:
            break
        q = line[i]
        if q in ("'", '"'):
            j = i + 1
            while j < n and line[j] != q:
                j += 1
            tokens.append(line[i + 1 : j])
            i = j + 1
        else:
            j = i
            while j < n and not line[j].isspace():
                j += 1
            tokens.append(line[i:j])
            i = j
    return tokens


def parse_cif_atoms_text(cif_text: str) -> list[dict[str, Any]]:
    """Parse heavy atoms from mmCIF text (supports both auth_* and label_* atom_site columns)."""
    lines = cif_text.splitlines()
    col_names: list[str] = []
    atoms: list[dict[str, Any]] = []
    in_atom_loop = False
    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        if s == "loop_":
            in_atom_loop = False
            col_names = []
            continue
        if s.startswith("_atom_site."):
            in_atom_loop = True
            col_names.append(s.split(".", 1)[1].strip())
            continue
        if in_atom_loop and (s.startswith("ATOM ") or s.startswith("HETATM ")):
            vals = _split_cif_row(s)
            if len(vals) < len(col_names):
                continue
            row = dict(zip(col_names, vals))
            el = str(row.get("type_symbol") or "").strip().upper()
            if el == "H":
                continue
            chain = str(row.get("auth_asym_id") or row.get("label_asym_id") or "A").strip()
            seq_raw = row.get("auth_seq_id") or row.get("label_seq_id") or "1"
            if seq_raw in (".", "?"):
                seq_raw = row.get("label_seq_id") or "1"
            resnum = int(seq_raw) if str(seq_raw).lstrip("-").isdigit() else 1
            comp = str(row.get("label_comp_id") or row.get("auth_comp_id") or "UNK").strip()
            atom = str(row.get("label_atom_id") or row.get("auth_atom_id") or "X").strip()
            group = str(row.get("group_PDB") or "ATOM").strip()
            x = float(row["Cartn_x"])
            y = float(row["Cartn_y"])
            z = float(row["Cartn_z"])
            if not el:
                el = re.sub(r"[^A-Z]", "", atom[:2].upper())[:1] or "C"
            atoms.append(
                {
                    "group": group,
                    "chain": chain,
                    "resnum": resnum,
                    "comp": comp,
                    "atom": atom,
                    "el": el,
                    "xyz": np.array([x, y, z], dtype=np.float64),
                }
            )
        elif in_atom_loop and (s.startswith("#") or s.startswith("_")):
            in_atom_loop = False
    return atoms


def parse_pdb_atoms_text(pdb_text: str) -> list[dict[str, Any]]:
    """Parse heavy atoms from PDB text (`ATOM` and `HETATM`)."""
    atoms: list[dict[str, Any]] = []
    for raw in pdb_text.splitlines():
        if not raw.startswith(("ATOM  ", "HETATM")):
            continue
        group = raw[:6].strip()
        atom = raw[12:16].strip()
        comp = raw[17:20].strip()
        chain = raw[21].strip() or "A"
        resnum = int(raw[22:26])
        x = float(raw[30:38])
        y = float(raw[38:46])
        z = float(raw[46:54])
        el = raw[76:78].strip().upper() if len(raw) >= 78 else ""
        if not el:
            el = re.sub(r"[^A-Z]", "", atom[:2].upper())[:1] or "C"
        if el == "H" or atom.startswith("H"):
            continue
        atoms.append(
            {
                "group": group,
                "chain": chain,
                "resnum": resnum,
                "comp": comp,
                "atom": atom,
                "el": el,
                "xyz": np.array([x, y, z], dtype=np.float64),
            }
        )
    return atoms


def parse_struct_heavy_atoms(path: Path) -> list[dict[str, Any]]:
    """Parse heavy atoms from `.cif` or `.pdb` cleanly without external dependencies."""
    text = Path(path).read_text(encoding="utf-8")
    if Path(path).suffix.lower() in (".cif", ".mmcif"):
        return parse_cif_atoms_text(text)
    return parse_pdb_atoms_text(text)


def format_pdb_line(
    serial: int,
    atom_name: str,
    res_name: str,
    chain_id: str,
    res_seq: int,
    xyz: Sequence[float],
    element: str,
    *,
    record: str = "ATOM",
) -> str:
    """Format one standard 80-col PDB ATOM/HETATM record."""
    an = str(atom_name).strip()
    an_fmt = f" {an:<3s}" if len(an) < 4 else f"{an:<4s}"
    rn = str(res_name).strip()[:3]
    ch = (str(chain_id).strip() or "A")[0]
    el = str(element).strip().upper()[:2]
    rec = f"{record:<6s}"[:6]
    return (
        f"{rec}{serial:5d} {an_fmt} {rn:>3s} {ch}{int(res_seq):4d}    "
        f"{float(xyz[0]):8.3f}{float(xyz[1]):8.3f}{float(xyz[2]):8.3f}  1.00  0.00          {el:>2s}"
    )


# ---------------- Option 1A / 1B Sugar Extraction & Bond Graph ----------------
def extract_sugar_substructure(
    cif_text: str,
    *,
    chains: Sequence[str],
    glycosidic_bonds: Sequence[tuple[str, str, str, str]],
    intra_bond_cutoff: float = 1.85,
) -> dict[str, Any]:
    """Extract heavy atoms for `chains` from mmCIF text, center coordinates, and build bond graph.

    Returns dict with `atoms` (list of dicts with `orig_chain`, `comp`, `atom`, `el`,
    `res_idx_1based`, `xyz_orig`, `xyz_centered`), `bonds` (`list[tuple[int, int]]`, 0-based
    sorted pairs), `n_atoms`, `n_bonds`, and `pdb_text` (single-chain `A`, explicit CONECT).
    """
    all_atoms = parse_cif_atoms_text(cif_text)
    chain_order = {str(c): idx + 1 for idx, c in enumerate(chains)}
    selected: list[dict[str, Any]] = []
    for ch in chains:
        ch_atoms = [a for a in all_atoms if a["chain"] == ch]
        if not ch_atoms:
            raise ValueError(f"Chain {ch!r} missing from source CIF")
        for a in ch_atoms:
            selected.append(
                {
                    "orig_chain": str(ch),
                    "res_idx_1based": chain_order[str(ch)],
                    "comp": str(a["comp"]),
                    "atom": str(a["atom"]),
                    "el": str(a["el"]),
                    "xyz_orig": np.asarray(a["xyz"], dtype=np.float64),
                }
            )

    coords = np.asarray([a["xyz_orig"] for a in selected], dtype=np.float64)
    cent = coords.mean(axis=0)
    coords_c = coords - cent
    for idx, a in enumerate(selected):
        a["xyz_centered"] = coords_c[idx]

    # Intra-residue covalent bonds (within cutoff) + explicit glycosidic bonds
    bond_set: set[tuple[int, int]] = set()
    key_to_idx: dict[tuple[str, str], int] = {
        (a["orig_chain"], a["atom"]): idx for idx, a in enumerate(selected)
    }
    n = len(selected)
    for i in range(n):
        for j in range(i + 1, n):
            if selected[i]["orig_chain"] == selected[j]["orig_chain"]:
                d = float(np.linalg.norm(coords[i] - coords[j]))
                if d <= float(intra_bond_cutoff):
                    bond_set.add((i, j))

    for c1, a1, c2, a2 in glycosidic_bonds:
        if (c1, a1) not in key_to_idx:
            raise ValueError(f"Glycosidic bond atom {(c1, a1)} missing")
        if (c2, a2) not in key_to_idx:
            raise ValueError(f"Glycosidic bond atom {(c2, a2)} missing")
        i, j = key_to_idx[(c1, a1)], key_to_idx[(c2, a2)]
        bond_set.add((min(i, j), max(i, j)))

    bonds = sorted(bond_set)
    adj: dict[int, list[int]] = {i: [] for i in range(n)}
    for i, j in bonds:
        adj[i].append(j)
        adj[j].append(i)

    pdb_lines: list[str] = []
    for idx, a in enumerate(selected, 1):
        pdb_lines.append(
            format_pdb_line(
                serial=idx,
                atom_name=a["atom"],
                res_name=a["comp"],
                chain_id="A",
                res_seq=a["res_idx_1based"],
                xyz=a["xyz_centered"],
                element=a["el"],
                record="HETATM",
            )
        )
    for idx in range(n):
        nbrs = sorted(adj[idx])
        for k in range(0, len(nbrs), 4):
            chunk = "".join(f"{nb + 1:5d}" for nb in nbrs[k : k + 4])
            pdb_lines.append(f"CONECT{idx + 1:5d}{chunk}")
    pdb_lines.append("END")

    return {
        "atoms": selected,
        "bonds": bonds,
        "n_atoms": n,
        "n_bonds": len(bonds),
        "centroid": cent.tolist(),
        "pdb_text": "\n".join(pdb_lines) + "\n",
    }


def extract_m1_targets_from_cif(
    arm2_a3g3f_cif: Path,
    prep_dir: Path,
) -> dict[str, Any]:
    """Extract Option 1A (`H-K-N`) and Option 1B (`G-I-L-J-M`) Complexa Chain-A PDBs & validate bond graphs."""
    prep_dir = Path(prep_dir)
    prep_dir.mkdir(parents=True, exist_ok=True)
    cif_text = Path(arm2_a3g3f_cif).read_text(encoding="utf-8")

    opt1a = extract_sugar_substructure(
        cif_text,
        chains=OPT1A_CHAINS,
        glycosidic_bonds=OPT1A_BONDS,
    )
    if opt1a["n_atoms"] != OPT1A_EXPECTED_ATOMS or opt1a["n_bonds"] != OPT1A_EXPECTED_BONDS:
        raise ValueError(
            f"Opt 1A mismatch: atoms={opt1a['n_atoms']} (exp {OPT1A_EXPECTED_ATOMS}), "
            f"bonds={opt1a['n_bonds']} (exp {OPT1A_EXPECTED_BONDS})"
        )
    p1a = prep_dir / "opt1a_complexa.pdb"
    p1a.write_text(opt1a["pdb_text"], encoding="utf-8")

    opt1b = extract_sugar_substructure(
        cif_text,
        chains=OPT1B_CHAINS,
        glycosidic_bonds=OPT1B_BONDS,
    )
    if opt1b["n_atoms"] != OPT1B_EXPECTED_ATOMS or opt1b["n_bonds"] != OPT1B_EXPECTED_BONDS:
        raise ValueError(
            f"Opt 1B mismatch: atoms={opt1b['n_atoms']} (exp {OPT1B_EXPECTED_ATOMS}), "
            f"bonds={opt1b['n_bonds']} (exp {OPT1B_EXPECTED_BONDS})"
        )
    p1b = prep_dir / "opt1b_complexa.pdb"
    p1b.write_text(opt1b["pdb_text"], encoding="utf-8")

    meta = {
        "opt1a": {
            "chains": list(OPT1A_CHAINS),
            "n_atoms": opt1a["n_atoms"],
            "n_bonds": opt1a["n_bonds"],
            "complexa_pdb": str(p1a),
            "centroid": opt1a["centroid"],
        },
        "opt1b": {
            "chains": list(OPT1B_CHAINS),
            "n_atoms": opt1b["n_atoms"],
            "n_bonds": opt1b["n_bonds"],
            "complexa_pdb": str(p1b),
            "centroid": opt1b["centroid"],
        },
    }
    _write_json(prep_dir / "m1_complexa_prep.json", meta)
    return meta


# ---------------- Pure SASA, RASA, Geodesic & Clash Geometry ----------------
def shrake_rupley_atom_sasa(
    coords: np.ndarray,
    elements: Sequence[str],
    *,
    probe_radius: float = 1.4,
    n_points: int = 96,
) -> np.ndarray:
    """Compute per-atom Shrake-Rupley SASA (A^2) cleanly in NumPy."""
    n = len(coords)
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    radii = np.array([VDW_RADII_SASA.get(str(el).upper(), 1.70) + probe_radius for el in elements], dtype=np.float64)
    sphere = np.asarray(gb._fibonacci_sphere(n_points), dtype=np.float64)
    dist_mat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)

    sasa = np.zeros(n, dtype=np.float64)
    max_r = float(radii.max())
    for i in range(n):
        ri = radii[i]
        nbrs = [j for j in range(n) if j != i and dist_mat[i, j] < (ri + radii[j] + 1e-6)]
        pts = coords[i][None, :] + ri * sphere
        if nbrs:
            nc = coords[nbrs]
            nr2 = (radii[nbrs] - 1e-4) ** 2
            d2 = ((pts[:, None, :] - nc[None, :, :]) ** 2).sum(axis=-1)
            exposed = np.all(d2 >= nr2[None, :], axis=1)
            frac = float(exposed.mean())
        else:
            frac = 1.0
        sasa[i] = 4.0 * math.pi * (ri ** 2) * frac
    return sasa


def compute_m1_exit_vector_and_burial(
    binder_atoms: Sequence[Mapping[str, Any]],
    sugar_atoms: Sequence[Mapping[str, Any]],
    *,
    reducing_chain: str,
    distal_chains: Sequence[str],
) -> dict[str, Any]:
    """Compute reducing-end `Man C1` RASA, virtual `O1` exit clearance, and distal `Gal+GlcNAc` burial.

    `man_c1_rasa = SASA(Man C1 in complex) / SASA(Man C1 in sugar alone)`.
    `distal_burial = 1 - SASA(distal Gal+GlcNAc in complex) / SASA(distal Gal+GlcNAc in sugar alone)`.
    """
    if not binder_atoms or not sugar_atoms:
        return {
            "man_c1_rasa": 0.0,
            "man_c1_exit_clear_a": 0.0,
            "distal_burial": 0.0,
            "sugar_contacts_45": 0,
        }

    s_coords = np.asarray([a["xyz"] for a in sugar_atoms], dtype=np.float64)
    s_els = [str(a.get("el") or "C") for a in sugar_atoms]
    b_coords = np.asarray([a["xyz"] for a in binder_atoms], dtype=np.float64)
    b_els = [str(a.get("el") or "C") for a in binder_atoms]

    sasa_free = shrake_rupley_atom_sasa(s_coords, s_els)
    all_coords = np.vstack([s_coords, b_coords])
    all_els = s_els + b_els
    sasa_bound_all = shrake_rupley_atom_sasa(all_coords, all_els)
    sasa_bound = sasa_bound_all[: len(sugar_atoms)]

    # Identify reducing-end Man C1 (and O1 if present; else virtual O1 along exit vector)
    c1_idx = [
        i for i, a in enumerate(sugar_atoms)
        if str(a["chain"]) == str(reducing_chain) and str(a["atom"]).strip() in ("C1", "O1")
    ]
    if not c1_idx:
        # Complexa single-chain sugar: residue 1 is reducing-end Man
        c1_idx = [
            i for i, a in enumerate(sugar_atoms)
            if int(a["resnum"]) == 1 and str(a["atom"]).strip() in ("C1", "O1")
        ]

    if c1_idx:
        free_c1 = float(sasa_free[c1_idx].sum())
        bound_c1 = float(sasa_bound[c1_idx].sum())
        man_c1_rasa = (bound_c1 / free_c1) if free_c1 > 1e-6 else 0.0
    else:
        man_c1_rasa = 0.0

    # Virtual O1 exit-vector clearance from Man C1 opposite C2/O5
    man_atoms = {
        str(a["atom"]).strip(): np.asarray(a["xyz"], dtype=np.float64)
        for a in sugar_atoms
        if (str(a["chain"]) == str(reducing_chain) or int(a["resnum"]) == 1)
    }
    if "O1" in man_atoms:
        exit_pt = man_atoms["O1"]
        exit_clear = float(np.linalg.norm(b_coords - exit_pt[None, :], axis=1).min())
    elif "C1" in man_atoms and "C2" in man_atoms and "O5" in man_atoms:
        c1 = man_atoms["C1"]
        v = (c1 - man_atoms["C2"]) + (c1 - man_atoms["O5"])
        nv = float(np.linalg.norm(v))
        exit_pt = c1 + (1.42 * v / nv) if nv > 1e-6 else c1
        exit_clear = float(np.linalg.norm(b_coords - exit_pt[None, :], axis=1).min())
    else:
        exit_clear = 0.0

    dist_set = set(str(c) for c in distal_chains)
    dist_idx = [
        i for i, a in enumerate(sugar_atoms)
        if str(a["chain"]) in dist_set or (len(set(str(x["chain"]) for x in sugar_atoms)) == 1 and int(a["resnum"]) > 1)
    ]
    if dist_idx:
        free_d = float(sasa_free[dist_idx].sum())
        bound_d = float(sasa_bound[dist_idx].sum())
        distal_burial = max(0.0, 1.0 - (bound_d / free_d)) if free_d > 1e-6 else 0.0
    else:
        distal_burial = 0.0

    dmat = np.linalg.norm(b_coords[:, None, :] - s_coords[None, :, :], axis=-1)
    n_c45 = int((dmat <= 4.5).any(axis=0).sum())

    return {
        "man_c1_rasa": round(float(man_c1_rasa), 4),
        "man_c1_exit_clear_a": round(float(exit_clear), 4),
        "distal_burial": round(float(distal_burial), 4),
        "sugar_contacts_45": n_c45,
    }


def _match_sugar_atoms_for_kabsch(
    cand_sugar: Sequence[Mapping[str, Any]],
    ref_atoms: Sequence[Mapping[str, Any]],
    ref_chain_order: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Match candidate sugar heavy atoms onto `ref_chain_order` in `arm2_a3g3f_model.cif`."""
    cand_chains = list(dict.fromkeys(str(a["chain"]) for a in cand_sugar))
    if len(cand_chains) == 1 and len(ref_chain_order) > 1:
        # Complexa single-chain sugar: residue numbers 1..K map to ref_chain_order[0..K-1]
        cand_map = {
            (int(a["resnum"]), str(a["atom"]).strip()): np.asarray(a["xyz"], dtype=np.float64)
            for a in cand_sugar
        }
        ref_map = {
            (idx + 1, str(a["atom"]).strip()): np.asarray(a["xyz"], dtype=np.float64)
            for idx, ch in enumerate(ref_chain_order)
            for a in ref_atoms
            if str(a["chain"]) == ch
        }
    else:
        # Multi-chain sugar (RFD4): match by chain index order (or exact chain id) + atom name
        cand_by_chain: dict[str, list[Mapping[str, Any]]] = {}
        for a in cand_sugar:
            cand_by_chain.setdefault(str(a["chain"]), []).append(a)
        if set(ref_chain_order) <= set(cand_by_chain):
            cand_map = {
                (idx + 1, str(a["atom"]).strip()): np.asarray(a["xyz"], dtype=np.float64)
                for idx, ch in enumerate(ref_chain_order)
                for a in cand_by_chain[ch]
            }
        else:
            ordered_c = sorted(cand_by_chain)
            cand_map = {
                (idx + 1, str(a["atom"]).strip()): np.asarray(a["xyz"], dtype=np.float64)
                for idx, ch in enumerate(ordered_c[: len(ref_chain_order)])
                for a in cand_by_chain[ch]
            }
        ref_map = {
            (idx + 1, str(a["atom"]).strip()): np.asarray(a["xyz"], dtype=np.float64)
            for idx, ch in enumerate(ref_chain_order)
            for a in ref_atoms
            if str(a["chain"]) == ch
        }

    common_keys = sorted(set(cand_map) & set(ref_map))
    if len(common_keys) < 6:
        raise ValueError(f"Insufficient matched sugar atoms ({len(common_keys)}) for Kabsch graft")
    mob = np.asarray([cand_map[k] for k in common_keys], dtype=np.float64)
    tgt = np.asarray([ref_map[k] for k in common_keys], dtype=np.float64)
    return mob, tgt


def graft_m1_onto_arm2_a3g3f(
    binder_atoms: Sequence[Mapping[str, Any]],
    cand_sugar: Sequence[Mapping[str, Any]],
    ref_atoms: Sequence[Mapping[str, Any]],
    *,
    target_option: str,
    clash_cutoff: float = 3.0,
) -> dict[str, Any]:
    """Superimpose M1 candidate onto `arm2_a3g3f_model.cif` and count `< 3.0 A` heavy-atom clashes.

    Checks `H-K-N`, `G-I-L`, and `G-J-M` for Option 1A, and `G-I-L-J-M` for Option 1B,
    against `Sushi4` (and `arm2` protein Chain A), core `NAG2-FUC-BMA` (`C..F`), and
    neighboring antennae.
    """
    b_xyz = np.asarray([a["xyz"] for a in binder_atoms], dtype=np.float64)
    if len(b_xyz) == 0:
        raise ValueError("Empty binder_atoms in graft_m1_onto_arm2_a3g3f")

    if target_option == "opt1a":
        trials = OPT1A_GRAFTS
    elif target_option == "opt1b":
        trials = (("G-I-L-J-M", OPT1B_CHAINS),)
    else:
        raise ValueError(f"Unsupported target_option={target_option!r}")

    prot_all = np.asarray([a["xyz"] for a in ref_atoms if str(a["chain"]) == "A"], dtype=np.float64)
    prot_s4 = np.asarray(
        [a["xyz"] for a in ref_atoms if str(a["chain"]) == "A" and ARM2_S4_RANGE[0] <= int(a["resnum"]) <= ARM2_S4_RANGE[1]],
        dtype=np.float64,
    )
    core_xyz = np.asarray([a["xyz"] for a in ref_atoms if str(a["chain"]) in A3G3F_CORE_CHAINS], dtype=np.float64)

    per_arm: dict[str, dict[str, Any]] = {}
    best_key = ""
    best_tuple: tuple[int, int, float] | None = None

    for arm_label, ref_chains in trials:
        mob, tgt = _match_sugar_atoms_for_kabsch(cand_sugar, ref_atoms, ref_chains)
        rot, trans, graft_rmsd = w3.kabsch_align(mob, tgt)
        b_al = b_xyz @ rot + trans

        neigh_chains = [c for c in A3G3F_ALL_SUGAR_CHAINS if c not in set(ref_chains) and c not in set(A3G3F_CORE_CHAINS)]
        neigh_xyz = np.asarray([a["xyz"] for a in ref_atoms if str(a["chain"]) in set(neigh_chains)], dtype=np.float64)

        c_s4 = w3._pair_clash_count(b_al, prot_s4, cutoff=float(clash_cutoff)) if len(prot_s4) else 0
        c_prot = w3._pair_clash_count(b_al, prot_all, cutoff=float(clash_cutoff)) if len(prot_all) else 0
        c_core = w3._pair_clash_count(b_al, core_xyz, cutoff=float(clash_cutoff)) if len(core_xyz) else 0
        c_neigh = w3._pair_clash_count(b_al, neigh_xyz, cutoff=float(clash_cutoff)) if len(neigh_xyz) else 0
        c_tot = int(c_prot + c_core + c_neigh)
        per_arm[arm_label] = {
            "graft_rmsd": round(float(graft_rmsd), 4),
            "sushi4_clash_3A": int(c_s4),
            "arm2_prot_clash_3A": int(c_prot),
            "core_clash_3A": int(c_core),
            "neighbor_clash_3A": int(c_neigh),
            "total_clash_3A": c_tot,
        }
        rank_t = (c_tot, c_s4, float(graft_rmsd))
        if best_tuple is None or rank_t < best_tuple:
            best_tuple = rank_t
            best_key = arm_label

    best = per_arm[best_key]
    out: dict[str, Any] = {
        "best_antenna": best_key,
        "graft_rmsd": best["graft_rmsd"],
        "sushi4_clash_3A": best["sushi4_clash_3A"],
        "arm2_prot_clash_3A": best["arm2_prot_clash_3A"],
        "core_clash_3A": best["core_clash_3A"],
        "neighbor_clash_3A": best["neighbor_clash_3A"],
        "graft_total_clash_3A": best["total_clash_3A"],
        "graft_0clash_ok": int(best["total_clash_3A"] == 0),
    }
    if target_option == "opt1a":
        out["clash_hkn"] = per_arm["H-K-N"]["total_clash_3A"]
        out["clash_gil"] = per_arm["G-I-L"]["total_clash_3A"]
        out["clash_gjm"] = per_arm["G-J-M"]["total_clash_3A"]
    else:
        out["clash_hkn"] = ""
        out["clash_gil"] = ""
        out["clash_gjm"] = ""
    return out


def compute_geodesic_surface_distance(
    surface_atoms: Sequence[Mapping[str, Any]],
    start_xyz: np.ndarray,
    end_xyz: np.ndarray,
    *,
    probe_offset: float = 1.6,
    edge_cutoff: float = 5.2,
) -> float:
    """Compute shortest exterior surface-mesh geodesic path (A) between `start_xyz` and `end_xyz` over protein.

    Builds an exterior shell of points around protein heavy atoms (pruning points and edge
    midpoints inside any atom's vdW + 0.85 A core so paths cannot tunnel through the protein),
    connects neighbors within `edge_cutoff` A with Euclidean edge lengths, and runs Dijkstra
    from the closest shell nodes to `start_xyz` and `end_xyz`.
    """
    coords = np.asarray([a["xyz"] for a in surface_atoms], dtype=np.float64)
    if len(coords) == 0:
        return float(np.linalg.norm(np.asarray(end_xyz) - np.asarray(start_xyz)))

    els = [str(a.get("el") or "C").upper() for a in surface_atoms]
    sel_idx = [
        i for i, a in enumerate(surface_atoms)
        if str(a.get("atom", "")).strip() in ("CA", "CB", "CG", "CD", "CE", "CZ", "ND2", "OD1", "OG", "NZ", "OE1", "NH1")
    ]
    if not sel_idx:
        sel_idx = list(range(len(surface_atoms)))

    dirs = np.asarray(gb._fibonacci_sphere(20), dtype=np.float64)
    cand_pts: list[np.ndarray] = []
    for i in sel_idx:
        r = VDW_RADII_SASA.get(els[i], 1.70) + float(probe_offset)
        cand_pts.append(coords[i][None, :] + r * dirs)
    pts = np.vstack(cand_pts)

    # Prune points buried inside any heavy atom core (vdW + 0.85 A)
    radii = np.array([VDW_RADII_SASA.get(e, 1.70) + 0.85 for e in els], dtype=np.float64)
    d_to_atoms = np.linalg.norm(pts[:, None, :] - coords[None, :, :], axis=-1)
    keep = np.all(d_to_atoms >= radii[None, :], axis=1)
    shell = pts[keep]
    if len(shell) < 4:
        return float(np.linalg.norm(np.asarray(end_xyz) - np.asarray(start_xyz)))

    # Spatial deduplication on 1.6 A grid to keep Dijkstra fast
    grid_keys: dict[tuple[int, int, int], int] = {}
    dedup_idx: list[int] = []
    for idx, p in enumerate(shell):
        k = (int(round(p[0] / 1.6)), int(round(p[1] / 1.6)), int(round(p[2] / 1.6)))
        if k not in grid_keys:
            grid_keys[k] = idx
            dedup_idx.append(idx)
    nodes = shell[dedup_idx]

    s_pt = np.asarray(start_xyz, dtype=np.float64)
    e_pt = np.asarray(end_xyz, dtype=np.float64)
    start_node = int(np.argmin(np.linalg.norm(nodes - s_pt[None, :], axis=1)))
    end_node = int(np.argmin(np.linalg.norm(nodes - e_pt[None, :], axis=1)))
    d_start_proj = float(np.linalg.norm(nodes[start_node] - s_pt))
    d_end_proj = float(np.linalg.norm(nodes[end_node] - e_pt))

    d_nn = np.linalg.norm(nodes[:, None, :] - nodes[None, :, :], axis=-1)
    n_nodes = len(nodes)
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n_nodes)]
    rows_i, cols_j = np.where((d_nn > 0.0) & (d_nn <= float(edge_cutoff)))
    # Check edge midpoints so edges never tunnel through protein core
    upper_mask = rows_i < cols_j
    ui = rows_i[upper_mask]
    uj = cols_j[upper_mask]
    if len(ui) > 0:
        mids = 0.5 * (nodes[ui] + nodes[uj])
        d_mid = np.linalg.norm(mids[:, None, :] - coords[None, :, :], axis=-1)
        valid_e = np.all(d_mid >= radii[None, :], axis=1)
        for i, j, ok_e in zip(ui.tolist(), uj.tolist(), valid_e.tolist()):
            if ok_e:
                w = float(d_nn[i, j])
                adj[i].append((j, w))
                adj[j].append((i, w))

    dist = [math.inf] * n_nodes
    dist[start_node] = 0.0
    pq: list[tuple[float, int]] = [(0.0, start_node)]
    while pq:
        d_cur, u = heapq.heappop(pq)
        if d_cur > dist[u]:
            continue
        if u == end_node:
            break
        for v, w in adj[u]:
            nd = d_cur + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))

    if math.isinf(dist[end_node]):
        return float(np.linalg.norm(e_pt - s_pt))
    return float(dist[end_node] + d_start_proj + d_end_proj)


def evaluate_m2_directed_terminus(
    target_atoms: Sequence[Mapping[str, Any]],
    binder_atoms: Sequence[Mapping[str, Any]],
    glycan_centroid_in_arm2: np.ndarray,
    *,
    n523_pos_arm2: int = ARM2_N523_POS,
    n624_pos_arm2: int = ARM2_N624_POS,
) -> dict[str, Any]:
    """Check N vs C directed terminus RASA (`>=0.50`), `d_term_glycent <= 20 A`, `geodesic_n523 >= 36 A`, and `min_dist_n624_nd2 >= 8 A`."""
    b_resnums = sorted({int(a["resnum"]) for a in binder_atoms})
    if not b_resnums:
        raise ValueError("Empty binder atoms in evaluate_m2_directed_terminus")
    n_res, c_res = b_resnums[0], b_resnums[-1]

    b_coords = np.asarray([a["xyz"] for a in binder_atoms], dtype=np.float64)
    b_els = [str(a.get("el") or "C") for a in binder_atoms]
    t_coords = np.asarray([a["xyz"] for a in target_atoms], dtype=np.float64)
    t_els = [str(a.get("el") or "C") for a in target_atoms]

    # N624 ND2 (fallback CG/CA) distance to binder heavy atoms
    nd2_list = [a["xyz"] for a in target_atoms if int(a["resnum"]) == int(n624_pos_arm2) and str(a["atom"]).strip() == "ND2"]
    if not nd2_list:
        nd2_list = [a["xyz"] for a in target_atoms if int(a["resnum"]) == int(n624_pos_arm2)]
    n624_nd2 = np.asarray(nd2_list[0], dtype=np.float64)
    min_dist_n624_nd2 = float(np.linalg.norm(b_coords - n624_nd2[None, :], axis=1).min())

    n523_ca_list = [a["xyz"] for a in target_atoms if int(a["resnum"]) == int(n523_pos_arm2) and str(a["atom"]).strip() == "CA"]
    if not n523_ca_list:
        n523_ca_list = [a["xyz"] for a in target_atoms if int(a["resnum"]) == int(n523_pos_arm2)]
    n523_ca = np.asarray(n523_ca_list[0], dtype=np.float64)

    sasa_mono = shrake_rupley_atom_sasa(b_coords, b_els)
    sasa_cpx = shrake_rupley_atom_sasa(np.vstack([b_coords, t_coords]), b_els + t_els)[: len(b_coords)]

    # Ideal isolated tripeptide-scaled residue SASA baseline (~180 A^2 max exposed backbone+CB)
    # Using fraction of monomer-exposed or empirical Gly-X-Gly reference SASA (~160 A^2)
    sasa_ref_max = 160.0
    s4_atoms = [a for a in target_atoms if ARM2_S4_RANGE[0] <= int(a["resnum"]) <= ARM2_S4_RANGE[1]] or list(target_atoms)

    term_stats: dict[str, dict[str, Any]] = {}
    for label, rnum in (("N", n_res), ("C", c_res)):
        idx = [i for i, a in enumerate(binder_atoms) if int(a["resnum"]) == rnum]
        ca_pts = [a["xyz"] for a in binder_atoms if int(a["resnum"]) == rnum and str(a["atom"]).strip() == "CA"]
        term_ca = np.asarray(ca_pts[0] if ca_pts else binder_atoms[idx[0]]["xyz"], dtype=np.float64)
        rasa_mono = min(1.0, float(sasa_mono[idx].sum()) / sasa_ref_max)
        rasa_cpx = min(1.0, float(sasa_cpx[idx].sum()) / sasa_ref_max)
        d_gly = float(np.linalg.norm(term_ca - np.asarray(glycan_centroid_in_arm2, dtype=np.float64)))
        geo_523 = compute_geodesic_surface_distance(s4_atoms, term_ca, n523_ca)
        term_ok = int(rasa_mono >= 0.50 and rasa_cpx >= 0.50 and d_gly <= 20.0 and geo_523 >= 36.0)
        term_stats[label] = {
            "rasa_mono": round(rasa_mono, 4),
            "rasa_cpx": round(rasa_cpx, 4),
            "d_term_glycent": round(d_gly, 4),
            "geodesic_n523": round(geo_523, 4),
            "term_ok": term_ok,
        }

    # Prefer passing terminus with shortest d_term_glycent; else shortest d_term_glycent among geo>=36; else shortest d_term_glycent
    best_term = min(
        ("N", "C"),
        key=lambda t: (
            -term_stats[t]["term_ok"],
            -(1 if term_stats[t]["geodesic_n523"] >= 36.0 else 0),
            term_stats[t]["d_term_glycent"],
        ),
    )
    bs = term_stats[best_term]
    return {
        "best_fusion_term": best_term,
        "term_rasa_mono": bs["rasa_mono"],
        "term_rasa_complex": bs["rasa_cpx"],
        "d_term_glycent": bs["d_term_glycent"],
        "geodesic_n523": bs["geodesic_n523"],
        "directed_term_ok": bs["term_ok"],
        "min_dist_n624_nd2": round(min_dist_n624_nd2, 4),
        "n_term_d_glycent": term_stats["N"]["d_term_glycent"],
        "n_term_geodesic_n523": term_stats["N"]["geodesic_n523"],
        "c_term_d_glycent": term_stats["C"]["d_term_glycent"],
        "c_term_geodesic_n523": term_stats["C"]["geodesic_n523"],
    }


def compute_full_bare_clash_3a(
    holo_path: Path,
    full_bare_atoms: Sequence[Mapping[str, Any]],
    *,
    arm2_seq: str | None = None,
    hv_cutoff: float = 3.0,
) -> dict[str, Any]:
    """Rigidly graft M2 (`Chain B`) via `arm2` Sushi4 (`139..201`) onto `full_bare_model.cif` (`s4_start=549`) and count `< 3.0 A` heavy-atom clashes."""
    holo_atoms = parse_struct_heavy_atoms(holo_path)
    s4_lo, s4_hi = ARM2_S4_RANGE
    if arm2_seq and len(arm2_seq) >= s4_hi:
        s4_subseq = arm2_seq[s4_lo - 1 : s4_hi].upper()
    else:
        res_comp: dict[int, str] = {}
        for a in holo_atoms:
            if a["chain"] == "A" and s4_lo <= int(a["resnum"]) <= s4_hi:
                res_comp.setdefault(int(a["resnum"]), str(a["comp"]).upper())
        s4_subseq = "".join(w3.AA3_TO_1.get(res_comp[r], "X") for r in sorted(res_comp))

    fb_comp: dict[int, str] = {}
    for a in full_bare_atoms:
        if a["chain"] == "A":
            fb_comp.setdefault(int(a["resnum"]), str(a["comp"]).upper())
    fb_resnums = sorted(fb_comp)
    fb_seq = "".join(w3.AA3_TO_1.get(fb_comp[r], "X") for r in fb_resnums)
    idx = fb_seq.find(s4_subseq)
    if idx < 0:
        raise ValueError("Sushi4 subsequence not found in full_bare Chain A")
    fb_s4_resnums = fb_resnums[idx : idx + len(s4_subseq)]
    fb_s4_set = set(fb_s4_resnums)

    holo_ca = {
        int(a["resnum"]): a["xyz"]
        for a in holo_atoms
        if a["chain"] == "A" and a["atom"] == "CA" and s4_lo <= int(a["resnum"]) <= s4_hi
    }
    fb_ca = {
        int(a["resnum"]): a["xyz"]
        for a in full_bare_atoms
        if a["chain"] == "A" and a["atom"] == "CA" and int(a["resnum"]) in fb_s4_set
    }
    mob = np.asarray([holo_ca[s4_lo + k] for k in range(len(s4_subseq)) if (s4_lo + k) in holo_ca and fb_s4_resnums[k] in fb_ca], dtype=np.float64)
    tgt = np.asarray([fb_ca[fb_s4_resnums[k]] for k in range(len(s4_subseq)) if (s4_lo + k) in holo_ca and fb_s4_resnums[k] in fb_ca], dtype=np.float64)
    rot, trans, s4_rmsd = w3.kabsch_align(mob, tgt)

    b_hv = np.asarray([a["xyz"] for a in holo_atoms if a["chain"] == "B"], dtype=np.float64)
    b_al = b_hv @ rot + trans
    non_s4_hv = np.asarray(
        [a["xyz"] for a in full_bare_atoms if not (a["chain"] == "A" and int(a["resnum"]) in fb_s4_set)],
        dtype=np.float64,
    )
    c30 = w3._pair_clash_count(b_al, non_s4_hv, cutoff=float(hv_cutoff))
    c25 = w3._pair_clash_count(b_al, non_s4_hv, cutoff=2.5)
    return {
        "full_bare_clash_3A": int(c30),
        "full_bare_clash_25A": int(c25),
        "full_bare_s4_start": int(fb_s4_resnums[0]),
        "full_bare_s4_rmsd": round(float(s4_rmsd), 4),
    }


# ---------------- AF3 JSON Builders & Parsers (M1 Free Oligosaccharides + M2 Bare/Homodimer) ----------------
def build_m1_state_glycan_spec(state_key: str) -> tuple[str, dict[str, Any]]:
    """Return `(sugar_seq_tag, state_spec)` for Option 1A / Option 1B AF3 multi-state counter-scoring."""
    specs: dict[str, tuple[str, tuple[tuple[str, str, str, str], ...]]] = {
        # Option 1A: +LacNAc-Man (3), -GlcNAc-Man (2), -Man3 (3)
        "opt1a_pos": (
            "LacNAc-Man",
            (
                ("M1", "MAN", "ROOT", ""),
                ("N1", "NAG", "M1", "O2"),
                ("G1", "GAL", "N1", "O4"),
            ),
        ),
        "opt1a_neg1": (
            "GlcNAc-Man",
            (
                ("M1", "MAN", "ROOT", ""),
                ("N1", "NAG", "M1", "O2"),
            ),
        ),
        # Option 1B: +Fork (5), -LacNAc-Man (3), -Man3 (3)
        "opt1b_pos": (
            "Triantennary_Fork",
            (
                ("M1", "MAN", "ROOT", ""),
                ("N1", "NAG", "M1", "O2"),
                ("G1", "GAL", "N1", "O4"),
                ("N2", "NAG", "M1", "O4"),
                ("G2", "GAL", "N2", "O4"),
            ),
        ),
        "opt1b_neg1": (
            "LacNAc-Man",
            (
                ("M1", "MAN", "ROOT", ""),
                ("N1", "NAG", "M1", "O2"),
                ("G1", "GAL", "N1", "O4"),
            ),
        ),
        "neg2_man3": (
            "Man3",
            (
                ("B1", "BMA", "ROOT", ""),
                ("M1", "MAN", "B1", "O3"),
                ("M2", "MAN", "B1", "O6"),
            ),
        ),
    }
    if state_key not in specs:
        raise ValueError(f"Unknown M1 counter-score state_key={state_key!r}")
    label, nodes = specs[state_key]
    return label, {"nodes": nodes}


def build_m1_af3_json(
    *,
    name: str,
    binder_seq: str,
    state_key: str,
    seed: int = 1,
) -> dict[str, Any]:
    """Build AF3 v1 JSON for standalone free oligosaccharide (`C, D, ...`) + protein binder (`B`)."""
    b_seq = str(binder_seq).strip().upper()
    _, spec = build_m1_state_glycan_spec(state_key)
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


def build_homodimer_af3_json(*, name: str, binder_seq: str, seed: int = 1) -> dict[str, Any]:
    """Build AF3 v1 JSON for `M2 + M2` homodimer self-association screen (`chains A, B`)."""
    b_seq = str(binder_seq).strip().upper()
    return {
        "name": str(name).lower(),
        "modelSeeds": [int(seed)],
        "dialect": "alphafold3",
        "version": 1,
        "sequences": [
            {"protein": {"id": "A", "sequence": b_seq, "unpairedMsa": f">A\n{b_seq}\n", "pairedMsa": "", "templates": []}},
            {"protein": {"id": "B", "sequence": b_seq, "unpairedMsa": f">B\n{b_seq}\n", "pairedMsa": "", "templates": []}},
        ],
    }


def _ca_rmsd_kabsch(mob: np.ndarray, ref: np.ndarray) -> float:
    if len(mob) < 3 or len(mob) != len(ref):
        return float("nan")
    rot, trans, rmsd = w3.kabsch_align(mob, ref)
    _ = rot, trans
    return float(rmsd)


def compute_m1_af3_metrics(
    *,
    cif_path: Path,
    summary: Mapping[str, Any],
    confidences: Mapping[str, Any],
    ref_design_pdb: Path | None = None,
) -> dict[str, Any]:
    """Extract `ipTM`, `ipSAE`, `binder_pLDDT`, `ligand_RMSD` (aligned on binder CA), and `glycan_hbonds`."""
    from af3_hall import scoring as hall_score
    from af3_hall import structure as hall_struct

    chain_iptm = summary.get("chain_iptm")
    if isinstance(chain_iptm, Sequence) and len(chain_iptm) >= 1 and chain_iptm[0] is not None:
        iptm = float(chain_iptm[0])
    else:
        iptm = float(summary.get("iptm") or 0.0)

    pae = np.asarray(confidences.get("pae") or [], dtype=np.float64)
    token_cids = list(confidences.get("token_chain_ids") or [])
    glycan_cids = sorted({c for c in token_cids if c != "B"})
    cpx = hall_struct.load_structure(cif_path)
    tok_coords = hall_struct.extract_token_coords(cpx, token_cids)
    ipsae = hall_score.compute_ipsae_min(
        pae,
        token_cids,
        token_coords=tok_coords,
        target_chain="",
        binder_chain="B",
        target_chains=(),
        glycan_chains=glycan_cids,
    )
    plddt = 100.0 * float(hall_score.compute_plddt(confidences, chain_id="B"))
    hbonds = int(hall_score.count_glycan_hbonds(cpx, glycan_chains=glycan_cids, cutoff=3.5))

    lig_rmsd = float("nan")
    if ref_design_pdb is not None and ref_design_pdb.exists():
        pred_atoms = parse_struct_heavy_atoms(cif_path)
        ref_atoms = parse_struct_heavy_atoms(ref_design_pdb)
        pred_ca = {int(a["resnum"]): a["xyz"] for a in pred_atoms if a["chain"] == "B" and a["atom"] == "CA"}
        ref_ca = {int(a["resnum"]): a["xyz"] for a in ref_atoms if a["chain"] == "B" and a["atom"] == "CA"}
        common_r = sorted(set(pred_ca) & set(ref_ca))
        if len(common_r) >= 3:
            p_ca = np.asarray([pred_ca[r] for r in common_r], dtype=np.float64)
            r_ca = np.asarray([ref_ca[r] for r in common_r], dtype=np.float64)
            rot, trans, _ = w3.kabsch_align(p_ca, r_ca)

            pred_sug = [a for a in pred_atoms if a["chain"] != "B"]
            ref_sug = [a for a in ref_atoms if a["chain"] != "B"]
            # Match sugar atoms by residue order + atom name
            pred_chains = list(dict.fromkeys(str(a["chain"]) for a in pred_sug))
            ref_chains = list(dict.fromkeys(str(a["chain"]) for a in ref_sug))
            p_map: dict[tuple[int, str], np.ndarray] = {}
            r_map: dict[tuple[int, str], np.ndarray] = {}
            for idx, ch in enumerate(pred_chains, 1):
                for a in pred_sug:
                    if str(a["chain"]) == ch:
                        p_map[(idx, str(a["atom"]).strip())] = np.asarray(a["xyz"], dtype=np.float64)
            if len(ref_chains) == 1:
                for a in ref_sug:
                    r_map[(int(a["resnum"]), str(a["atom"]).strip())] = np.asarray(a["xyz"], dtype=np.float64)
            else:
                for idx, ch in enumerate(ref_chains, 1):
                    for a in ref_sug:
                        if str(a["chain"]) == ch:
                            r_map[(idx, str(a["atom"]).strip())] = np.asarray(a["xyz"], dtype=np.float64)
            common_s = sorted(set(p_map) & set(r_map))
            if common_s:
                p_xyz = np.asarray([p_map[k] for k in common_s], dtype=np.float64) @ rot + trans
                r_xyz = np.asarray([r_map[k] for k in common_s], dtype=np.float64)
                lig_rmsd = float(np.sqrt(((p_xyz - r_xyz) ** 2).sum(axis=1).mean()))

    return {
        "ipTM": round(iptm, 4),
        "ipSAE": round(float(ipsae["ipsae_min"]), 4),
        "binder_pLDDT": round(plddt, 2),
        "ligand_RMSD": round(lig_rmsd, 4) if not math.isnan(lig_rmsd) else "",
        "glycan_hbonds": hbonds,
    }


def compute_m2_af3_metrics(
    *,
    cif_path: Path,
    summary: Mapping[str, Any],
    confidences: Mapping[str, Any],
    ref_design_path: Path | None = None,
) -> dict[str, Any]:
    """Extract `ipTM`, `ipSAE`, `binder_pLDDT`, and target-aligned `binder_RMSD` for Module 2."""
    from af3_hall import scoring as hall_score
    from af3_hall import structure as hall_struct

    chain_pair_iptm = summary.get("chain_pair_iptm")
    chain_iptm = summary.get("chain_iptm")
    if (
        isinstance(chain_pair_iptm, Sequence)
        and not isinstance(chain_pair_iptm, (str, bytes))
        and len(chain_pair_iptm) >= 2
        and isinstance(chain_pair_iptm[1], Sequence)
        and not isinstance(chain_pair_iptm[1], (str, bytes))
        and len(chain_pair_iptm[1]) >= 1
        and chain_pair_iptm[1][0] is not None
    ):
        iptm = float(chain_pair_iptm[1][0])
    elif (
        isinstance(chain_iptm, Sequence)
        and not isinstance(chain_iptm, (str, bytes))
        and len(chain_iptm) >= 2
        and chain_iptm[1] is not None
    ):
        iptm = float(chain_iptm[1])
    else:
        iptm = float(summary.get("iptm") or 0.0)

    pae = np.asarray(confidences.get("pae") or [], dtype=np.float64)
    token_cids = list(confidences.get("token_chain_ids") or [])
    cpx = hall_struct.load_structure(cif_path)
    tok_coords = hall_struct.extract_token_coords(cpx, token_cids)
    ipsae = hall_score.compute_ipsae_min(
        pae,
        token_cids,
        token_coords=tok_coords,
        target_chain="A",
        binder_chain="B",
        target_chains=("A",),
        glycan_chains=(),
    )
    plddt = 100.0 * float(hall_score.compute_plddt(confidences, chain_id="B"))

    binder_rmsd = float("nan")
    if ref_design_path is not None and ref_design_path.exists():
        pred_atoms = parse_struct_heavy_atoms(cif_path)
        ref_atoms = parse_struct_heavy_atoms(ref_design_path)
        pred_b = {int(a["resnum"]): a["xyz"] for a in pred_atoms if a["chain"] == "B" and a["atom"] == "CA"}
        ref_b = {int(a["resnum"]): a["xyz"] for a in ref_atoms if a["chain"] == "B" and a["atom"] == "CA"}
        pred_a = {int(a["resnum"]): a["xyz"] for a in pred_atoms if a["chain"] == "A" and a["atom"] == "CA"}
        ref_a = {int(a["resnum"]): a["xyz"] for a in ref_atoms if a["chain"] == "A" and a["atom"] == "CA"}
        common_b = sorted(set(pred_b) & set(ref_b))
        # Handle Sushi4 crop (pred 1..63) vs arm2 reference (139..201)
        if len(pred_a) == 63 and len(ref_a) == ARM2_LEN and len(common_b) >= 3:
            p_s4 = np.asarray([pred_a[r] for r in sorted(pred_a)], dtype=np.float64)
            r_s4 = np.asarray([ref_a[r] for r in range(ARM2_S4_RANGE[0], ARM2_S4_RANGE[1] + 1) if r in ref_a], dtype=np.float64)
            if len(p_s4) == len(r_s4) and len(p_s4) >= 10:
                rot, trans, _ = w3.kabsch_align(p_s4, r_s4)
                p_b = np.asarray([pred_b[r] for r in common_b], dtype=np.float64) @ rot + trans
                r_b = np.asarray([ref_b[r] for r in common_b], dtype=np.float64)
                binder_rmsd = float(np.sqrt(((p_b - r_b) ** 2).sum(axis=1).mean()))
        else:
            common_a = sorted(set(pred_a) & set(ref_a))
            if len(common_a) == len(pred_a) and len(common_a) >= 10 and len(common_b) >= 3:
                rot, trans, _ = w3.kabsch_align(
                    np.asarray([pred_a[r] for r in common_a], dtype=np.float64),
                    np.asarray([ref_a[r] for r in common_a], dtype=np.float64),
                )
                p_b = np.asarray([pred_b[r] for r in common_b], dtype=np.float64) @ rot + trans
                r_b = np.asarray([ref_b[r] for r in common_b], dtype=np.float64)
                binder_rmsd = float(np.sqrt(((p_b - r_b) ** 2).sum(axis=1).mean()))
            elif len(common_b) >= 3:
                binder_rmsd = _ca_rmsd_kabsch(
                    np.asarray([pred_b[r] for r in common_b], dtype=np.float64),
                    np.asarray([ref_b[r] for r in common_b], dtype=np.float64),
                )

    return {
        "ipTM": round(iptm, 4),
        "ipSAE": round(float(ipsae["ipsae_min"]), 4),
        "binder_pLDDT": round(plddt, 2),
        "binder_RMSD": round(binder_rmsd, 4) if not math.isnan(binder_rmsd) else "",
    }


# ---------------- StaB-ddG, ThermoMPNN-D & Attenuation Ladder Pure Logic ----------------
def parse_thermompnn_single_csv(csv_path: Path) -> dict[tuple[int, str], float]:
    """Parse ThermoMPNN-D `v2_ssm.py --mode single` CSV (`ddG (kcal/mol),Mutation`).

    Handles both `MA1A` (chain prefix) and `M1A` (no chain prefix).
    Sign convention (`docs/tool_dossiers/thermompnnd.md`): positive = destabilizing.
    """
    out: dict[tuple[int, str], float] = {}
    pat = re.compile(r"^([A-Z])([A-Za-z]?)(-?\d+)([A-Z])$")
    with Path(csv_path).open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            mut_str = str(row.get("Mutation") or "").strip()
            ddg_raw = row.get("ddG (kcal/mol)") or row.get("ddG") or ""
            m = pat.match(mut_str)
            if not m or ddg_raw == "":
                continue
            pos = int(m.group(3))
            mut_aa = m.group(4).upper()
            out[(pos, mut_aa)] = float(ddg_raw)
    return out


def parse_stabddg_output_csv(csv_path: Path) -> list[dict[str, Any]]:
    """Parse StaB-ddG `output.csv` (`Name,Mutation,pred_1[,pred_2,...]`).

    Sign convention (`docs/tool_dossiers/stab_ddg.md`): positive `pred` = destabilizing/weakening binding.
    """
    rows: list[dict[str, Any]] = []
    with Path(csv_path).open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        pred_cols = [c for c in (reader.fieldnames or []) if c.startswith("pred_")]
        for row in reader:
            preds = [float(row[c]) for c in pred_cols if row.get(c) not in (None, "")]
            if not preds:
                continue
            mean_p = float(statistics.mean(preds))
            sd_p = float(statistics.stdev(preds)) if len(preds) > 1 else 0.0
            mut_raw = str(row.get("Mutation") or "").strip()
            # Format may be "['EA63Q', 'KA66A']" or "EA63Q"
            muts = re.findall(r"[A-Z][A-Za-z]?-?\d+[A-Z]", mut_raw)
            rows.append(
                {
                    "name": str(row.get("Name") or "").strip(),
                    "mutation_key": ",".join(muts) if muts else mut_raw,
                    "stabddg_mean": round(mean_p, 4),
                    "stabddg_sd": round(sd_p, 4),
                    "n_trials": len(preds),
                }
            )
    return rows


def identify_m2_rim_and_core_residues(
    complex_atoms: Sequence[Mapping[str, Any]],
    *,
    binder_chain: str = "B",
    target_chain: str = "A",
    contact_cutoff: float = 4.5,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Identify peripheral rim residues (`0.15 <= RASA_complex <= 0.50`, `<= 2` target contacts) and core interface residues (`>= 3` contacts)."""
    b_atoms = [a for a in complex_atoms if str(a["chain"]) == binder_chain]
    t_atoms = [a for a in complex_atoms if str(a["chain"]) == target_chain]
    if not b_atoms or not t_atoms:
        return [], []

    b_coords = np.asarray([a["xyz"] for a in b_atoms], dtype=np.float64)
    b_els = [str(a.get("el") or "C") for a in b_atoms]
    t_coords = np.asarray([a["xyz"] for a in t_atoms], dtype=np.float64)
    t_els = [str(a.get("el") or "C") for a in t_atoms]

    # Gly-X-Gly max exposed SASA approximation by AA (A^2)
    max_sasa_aa: dict[str, float] = {
        "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0,
        "GLN": 225.0, "GLU": 223.0, "GLY": 104.0, "HIS": 224.0, "ILE": 197.0,
        "LEU": 201.0, "LYS": 236.0, "MET": 224.0, "PHE": 240.0, "PRO": 159.0,
        "SER": 155.0, "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
    }

    sasa_cpx = shrake_rupley_atom_sasa(np.vstack([b_coords, t_coords]), b_els + t_els)[: len(b_atoms)]
    sasa_mono = shrake_rupley_atom_sasa(b_coords, b_els)
    dmat = np.linalg.norm(b_coords[:, None, :] - t_coords[None, :, :], axis=-1)

    resnums = sorted({int(a["resnum"]) for a in b_atoms})
    rim_list: list[dict[str, Any]] = []
    core_list: list[int] = []

    for rnum in resnums:
        idxs = [i for i, a in enumerate(b_atoms) if int(a["resnum"]) == rnum]
        comp = str(b_atoms[idxs[0]]["comp"]).upper()
        aa1 = w3.AA3_TO_1.get(comp, "X")
        ca_pts = [b_atoms[i]["xyz"] for i in idxs if str(b_atoms[i]["atom"]).strip() == "CA"]
        ca_xyz = np.asarray(ca_pts[0] if ca_pts else b_atoms[idxs[0]]["xyz"], dtype=np.float64)

        ref_max = max_sasa_aa.get(comp, 200.0)
        rasa_cpx = min(1.0, float(sasa_cpx[idxs].sum()) / ref_max)
        rasa_mono = min(1.0, float(sasa_mono[idxs].sum()) / ref_max)

        # Target residues contacted within `contact_cutoff` A by this binder residue
        t_hit_atoms = np.where((dmat[idxs] <= float(contact_cutoff)).any(axis=0))[0]
        t_contact_res = sorted({int(t_atoms[ti]["resnum"]) for ti in t_hit_atoms})
        n_contacts = len(t_contact_res)

        if n_contacts >= 3:
            core_list.append(rnum)
        elif (0.15 <= rasa_cpx <= 0.50) and (1 <= n_contacts <= 2) and (rasa_mono >= 0.15):
            rim_list.append(
                {
                    "resnum": rnum,
                    "wt_aa": aa1,
                    "rasa_complex": round(rasa_cpx, 4),
                    "rasa_mono": round(rasa_mono, 4),
                    "n_target_contacts": n_contacts,
                    "ca_xyz": ca_xyz,
                }
            )

    # Fallback if strict 1..2 contact band is sparse: allow 0.12..0.55 & <= 2 contacts near interface (< 6.0 A)
    if len(rim_list) < 3:
        seen_r = {r["resnum"] for r in rim_list}
        for rnum in resnums:
            if rnum in seen_r or rnum in core_list:
                continue
            idxs = [i for i, a in enumerate(b_atoms) if int(a["resnum"]) == rnum]
            comp = str(b_atoms[idxs[0]]["comp"]).upper()
            aa1 = w3.AA3_TO_1.get(comp, "X")
            ca_pts = [b_atoms[i]["xyz"] for i in idxs if str(b_atoms[i]["atom"]).strip() == "CA"]
            ca_xyz = np.asarray(ca_pts[0] if ca_pts else b_atoms[idxs[0]]["xyz"], dtype=np.float64)
            ref_max = max_sasa_aa.get(comp, 200.0)
            rasa_cpx = min(1.0, float(sasa_cpx[idxs].sum()) / ref_max)
            rasa_mono = min(1.0, float(sasa_mono[idxs].sum()) / ref_max)
            min_d = float(dmat[idxs].min())
            t_hit_atoms = np.where((dmat[idxs] <= float(contact_cutoff)).any(axis=0))[0]
            n_contacts = len({int(t_atoms[ti]["resnum"]) for ti in t_hit_atoms})
            if (0.15 <= rasa_cpx <= 0.50) and (n_contacts <= 2) and (min_d <= 6.0) and (rasa_mono >= 0.15):
                rim_list.append(
                    {
                        "resnum": rnum,
                        "wt_aa": aa1,
                        "rasa_complex": round(rasa_cpx, 4),
                        "rasa_mono": round(rasa_mono, 4),
                        "n_target_contacts": n_contacts,
                        "ca_xyz": ca_xyz,
                    }
                )
    return rim_list, core_list


def build_ladder_candidates(
    wt_seq: str,
    rim_residues: Sequence[Mapping[str, Any]],
    *,
    core_positions: Sequence[int] = (),
    max_singles: int = 32,
    max_doubles: int = 32,
) -> list[dict[str, Any]]:
    """Enumerate `0 Cys / 0 Pro / 0 sequon` single `X -> A/S/Q/N` and non-clashing double mutants."""
    s = str(wt_seq).strip().upper()
    singles: list[dict[str, Any]] = []
    for r in rim_residues:
        pos = int(r["resnum"])
        if not (1 <= pos <= len(s)):
            continue
        wt_aa = s[pos - 1]
        for mut_aa in RIM_TARGET_AAS:
            if mut_aa == wt_aa:
                continue
            chars = list(s)
            chars[pos - 1] = mut_aa
            m_seq = "".join(chars)
            hyg = count_seq_hygiene(m_seq)
            if hyg["hygiene_000_ok"] != 1:
                continue
            singles.append(
                {
                    "mut_tuple": ((pos, wt_aa, mut_aa),),
                    "mutation_set": f"{wt_aa}{pos}{mut_aa}",
                    "stabddg_mut": f"{wt_aa}A{pos}{mut_aa}",
                    "n_mut": 1,
                    "sequence": m_seq,
                    "ca_xyz": r.get("ca_xyz"),
                }
            )
    singles = singles[: int(max_singles)]

    # Non-clashing doubles (different positions with CA-CA >= 5.0 A)
    doubles: list[dict[str, Any]] = []
    seen_seqs: set[str] = {s} | {x["sequence"] for x in singles}
    for m1, m2 in itertools.combinations(singles, 2):
        p1, _, a1 = m1["mut_tuple"][0]
        p2, _, a2 = m2["mut_tuple"][0]
        if p1 == p2:
            continue
        c1, c2 = m1.get("ca_xyz"), m2.get("ca_xyz")
        if c1 is not None and c2 is not None and float(np.linalg.norm(np.asarray(c1) - np.asarray(c2))) < 5.0:
            continue
        chars = list(s)
        chars[p1 - 1] = a1
        chars[p2 - 1] = a2
        m_seq = "".join(chars)
        if m_seq in seen_seqs:
            continue
        hyg = count_seq_hygiene(m_seq)
        if hyg["hygiene_000_ok"] != 1:
            continue
        seen_seqs.add(m_seq)
        doubles.append(
            {
                "mut_tuple": (m1["mut_tuple"][0], m2["mut_tuple"][0]),
                "mutation_set": f"{m1['mutation_set']},{m2['mutation_set']}",
                "stabddg_mut": f"{m1['stabddg_mut']},{m2['stabddg_mut']}",
                "n_mut": 2,
                "sequence": m_seq,
            }
        )
        if len(doubles) >= int(max_doubles):
            break

    # Build R5_ctl interface-scrambled negative control (mutate core contact residues to A/S/Q/E)
    chars_ctl = list(s)
    ctl_muts: list[str] = []
    ctl_targets = list(core_positions) if core_positions else [int(r["resnum"]) for r in rim_residues[:4]]
    ctl_aas = ("A", "S", "Q", "E")
    for idx, pos in enumerate(ctl_targets[:6]):
        if not (1 <= int(pos) <= len(s)):
            continue
        orig = chars_ctl[int(pos) - 1]
        for cand_aa in (ctl_aas[idx % len(ctl_aas)], "A", "S", "Q", "E"):
            if cand_aa == orig:
                continue
            prev = chars_ctl[int(pos) - 1]
            chars_ctl[int(pos) - 1] = cand_aa
            if count_seq_hygiene("".join(chars_ctl))["hygiene_000_ok"] == 1:
                ctl_muts.append(f"{orig}{pos}{cand_aa}")
                break
            chars_ctl[int(pos) - 1] = prev

    ctl_entry = {
        "mut_tuple": (),
        "mutation_set": ",".join(ctl_muts) if ctl_muts else "SCRAMBLE",
        "stabddg_mut": "",
        "n_mut": len(ctl_muts),
        "sequence": "".join(chars_ctl),
        "is_r5_ctl": True,
    }
    return singles + doubles + [ctl_entry]


def select_five_rung_representatives(
    scored_candidates: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Select `R1..R4` attenuation ladder representatives using `StaB-ddG + tmol` consensus under `ThermoMPNN-D` fold gate.

    NEVER ranks rungs by `AF3 ipTM`!
    """
    fold_pass: list[dict[str, Any]] = []
    for row in scored_candidates:
        if int(row.get("is_r5_ctl") or 0) == 1:
            continue
        n_mut = int(row.get("n_mut") or 1)
        ddg_fold = row.get("thermompnn_ddg_fold")
        if ddg_fold is None or ddg_fold == "":
            continue
        ddg_f = float(ddg_fold)
        limit = 0.5 if n_mut == 1 else 1.0
        if ddg_f <= limit:
            r_copy = dict(row)
            s_ddg = float(row.get("stabddg_mean") or 0.0)
            t_ddg = float(row.get("tmol_delta_dE_bind") or 0.0)
            # Combined consensus attenuation energy (positive = weaker binding)
            r_copy["consensus_ddg_bind"] = round(0.5 * s_ddg + 0.5 * t_ddg, 4)
            fold_pass.append(r_copy)

    if not fold_pass:
        return []

    fold_pass.sort(key=lambda x: (float(x.get("stabddg_mean") or 0.0), float(x.get("tmol_delta_dE_bind") or 0.0)))
    chosen: list[dict[str, Any]] = []
    used_muts: set[str] = set()

    for rung, lo, hi in RUNG_TARGET_BINS:
        mid = 0.5 * (lo + hi)
        in_bin = [
            x for x in fold_pass
            if x["mutation_set"] not in used_muts and lo <= float(x.get("stabddg_mean") or 0.0) <= hi
        ]
        if in_bin:
            pick = min(in_bin, key=lambda x: abs(float(x.get("stabddg_mean") or 0.0) - mid))
            in_range = 1
        else:
            avail = [x for x in fold_pass if x["mutation_set"] not in used_muts]
            if not avail:
                break
            pick = min(avail, key=lambda x: abs(float(x.get("stabddg_mean") or 0.0) - mid))
            in_range = 0
        used_muts.add(str(pick["mutation_set"]))
        p_out = dict(pick)
        p_out["ladder_rung"] = rung
        p_out["rung_target_lo"] = lo
        p_out["rung_target_hi"] = hi
        p_out["rung_in_target_bin"] = in_range
        chosen.append(p_out)

    # Sort chosen R1..R4 monotonically by predicted StaB-ddG and ALWAYS recompute final bin metadata
    chosen.sort(key=lambda x: float(x.get("stabddg_mean") or 0.0))
    for idx, item in enumerate(chosen):
        rung_id = f"R{idx + 1}"
        lo_f, hi_f = RUNG_BINS_MAP[rung_id]
        item["ladder_rung"] = rung_id
        item["rung_target_lo"] = lo_f
        item["rung_target_hi"] = hi_f
        item["rung_in_target_bin"] = int(lo_f <= float(item.get("stabddg_mean") or 0.0) <= hi_f)
    return chosen


# ---------------- Server Tool Subprocess Runners ----------------
def _build_m1_rfd4_annotated_cifs(
    arm2_a3g3f_cif: Path,
    prep_dir: Path,
) -> dict[str, Any]:
    """Build RFD4 annotated CIFs (`input_as_annotated_cif=true`) for Option 1A & Option 1B (env `rfd4`)."""
    import rfproteina.conditions  # noqa: F401
    from atomworks.enums import ChainType
    from atomworks.io import parse
    from atomworks.io.utils.annotator import ensure_annotations
    from atomworks.io.utils.atom_array_plus import as_atom_array_plus
    from atomworks.io.utils.io_utils import to_cif_file
    from atomworks.ml.conditions import C_CRD, C_IDX, C_SEQ
    from atomworks.ml.utils.expandable_segment import insert_expandable_segment
    from rfproteina.conditions import C_HOT
    from rfproteina.conditions_reporting import sync_index_groups
    from rfproteina.utils.parse_presets import DISTILLATION

    prep_dir.mkdir(parents=True, exist_ok=True)
    parsed = parse(str(arm2_a3g3f_cif), config=DISTILLATION)
    aa_full = as_atom_array_plus(parsed["assemblies"]["1"][0])

    specs_out: dict[str, Any] = {}
    configs = (
        ("opt1a", OPT1A_CHAINS, OPT1A_DISTAL_CHAINS, OPT1A_EXPECTED_ATOMS, OPT1A_EXPECTED_BONDS),
        ("opt1b", OPT1B_CHAINS, OPT1B_DISTAL_CHAINS, OPT1B_EXPECTED_ATOMS, OPT1B_EXPECTED_BONDS),
    )
    for opt, chains, distal, exp_atoms, exp_bonds in configs:
        sub = aa_full[np.isin(aa_full.chain_id, list(chains)) & (aa_full.element != "H")].copy()
        n_atoms = int(len(sub))
        n_bonds = int(len(sub.bonds.as_array())) if sub.bonds is not None else 0
        if n_atoms != exp_atoms or n_bonds != exp_bonds:
            raise ValueError(f"RFD4 {opt} sugar mismatch: atoms={n_atoms}/{exp_atoms}, bonds={n_bonds}/{exp_bonds}")

        sub = insert_expandable_segment(
            sub, seg_min=50, seg_max=85, new_chain=True, new_chain_id="B", new_chain_type=ChainType.POLYPEPTIDE_L
        )
        ensure_annotations(sub, "is_protein", "is_ligand")
        sugar_heavy = sub.is_ligand & (sub.element != "H") & np.isfinite(sub.coord).all(axis=1)
        C_SEQ.set_annotation_from_ground_truth(sub, sugar_heavy)
        C_CRD.set_annotation_from_ground_truth(sub, sugar_heavy)

        # Hotspot strictly on distal Gal+GlcNAc heavy atoms; ZERO on reducing-end Man
        hot_mask = sugar_heavy & np.isin(sub.chain_id, list(distal))
        man_hot = int((hot_mask & np.isin(sub.chain_id, [chains[0]])).sum())
        if man_hot != 0:
            raise AssertionError(f"Reducing-end Man must have 0 hotspots, got {man_hot}")
        C_HOT.set_annotation(sub, hot_mask)
        C_IDX.set_annotation(sub, np.ones(sub.array_length(), dtype=bool))
        sync_index_groups(sub, preserve_manual_edits=True)

        cif_out = prep_dir / f"{opt}_rfd4.cif"
        to_cif_file(sub, str(cif_out), save_standard_annotations=True, chain_disambiguation="chain_iid")
        spec_out = prep_dir / f"{opt}_rfd4_spec.yaml"
        spec_out.write_text(
            gb._dump_yaml(
                {
                    f"m1_{opt}": {
                        "input": str(cif_out),
                        "input_as_annotated_cif": True,
                    }
                }
            ),
            encoding="utf-8",
        )
        specs_out[opt] = {
            "cif": str(cif_out),
            "spec_yaml": str(spec_out),
            "n_atoms": n_atoms,
            "n_bonds": n_bonds,
            "n_hot": int(hot_mask.sum()),
            "man_hot": man_hot,
        }
    return specs_out


def _build_m2_rfd4_annotated_cif(
    arm2_a3g3f_cif: Path,
    prep_dir: Path,
) -> dict[str, Any]:
    """Build RFD4 annotated CIF for Module 2 (`arm2` 215 aa, `C_CRDGRP` on `N,CA,C,O`, `C_HOT` on `SER614-GLU617`+`PRO630-ARG633`)."""
    import rfproteina.conditions  # noqa: F401
    from atomworks.enums import ChainType
    from atomworks.io import parse
    from atomworks.io.utils.annotator import ensure_annotations
    from atomworks.io.utils.atom_array_plus import as_atom_array_plus
    from atomworks.io.utils.io_utils import to_cif_file
    from atomworks.ml.conditions import C_IDX, C_SEQ
    from atomworks.ml.utils.expandable_segment import insert_expandable_segment
    from rfproteina.conditions import C_CRDGRP, C_HOT
    from rfproteina.conditions_reporting import sync_index_groups
    from rfproteina.utils.parse_presets import DISTILLATION

    prep_dir.mkdir(parents=True, exist_ok=True)
    parsed = parse(str(arm2_a3g3f_cif), config=DISTILLATION)
    aa_full = as_atom_array_plus(parsed["assemblies"]["1"][0])
    # Bare 215-aa arm2 protein only
    sub = aa_full[(aa_full.chain_id == "A") & (~aa_full.hetero)].copy()
    sub = insert_expandable_segment(
        sub, seg_min=60, seg_max=85, new_chain=True, new_chain_id="B", new_chain_type=ChainType.POLYPEPTIDE_L
    )
    ensure_annotations(sub, "is_protein", "is_ligand")
    target_prot = (sub.chain_id == "A") & sub.is_protein
    target_bb = target_prot & np.isin(sub.atom_name, ["N", "CA", "C", "O"]) & np.isfinite(sub.coord).all(axis=1)

    C_SEQ.set_annotation_from_ground_truth(sub, target_prot)
    crd_groups = np.full(sub.array_length(), -1, dtype=np.int64)
    crd_groups[target_bb] = 1
    C_CRDGRP.set_annotation(sub, crd_groups)

    hot_mask = target_prot & np.isin(sub.res_id, list(M2_HOTSPOT_RESIDUES_ARM2)) & (sub.element != "H")
    C_HOT.set_annotation(sub, hot_mask)
    C_IDX.set_annotation(sub, np.ones(sub.array_length(), dtype=bool))
    sync_index_groups(sub, preserve_manual_edits=True)

    cif_out = prep_dir / "m2_arm2_rfd4.cif"
    to_cif_file(sub, str(cif_out), save_standard_annotations=True, chain_disambiguation="chain_iid")
    spec_out = prep_dir / "m2_arm2_rfd4_spec.yaml"
    spec_out.write_text(
        gb._dump_yaml(
            {
                "m2_arm2": {
                    "input": str(cif_out),
                    "input_as_annotated_cif": True,
                }
            }
        ),
        encoding="utf-8",
    )
    return {
        "cif": str(cif_out),
        "spec_yaml": str(spec_out),
        "n_target_bb": int(target_bb.sum()),
        "n_hot": int(hot_mask.sum()),
        "hotspot_residues_arm2": list(M2_HOTSPOT_RESIDUES_ARM2),
    }


def verify_complexa_pdb_load(pdb_path: Path, expected_atoms: int, expected_bonds: int) -> dict[str, Any]:
    """Verify `Proteina-Complexa` `LigandFeatures` parses Chain-A sugar PDB with exact atom & bond counts."""
    from proteinfoundation.datasets.gen_dataset import LigandFeatures

    lf = LigandFeatures(
        task_name="verify_sugar",
        pdb_path=str(pdb_path),
        ligand="UNK",
        ligand_only=True,
        SMILES=None,
        use_bonds_from_file=True,
    )
    lf.setup([50])
    loaded_atoms = int(lf.target_structures[0].shape[0])
    loaded_bonds = int(len(lf.ligand.bonds.as_array())) if lf.ligand.bonds is not None else 0
    bond_orders_nz = int((lf.target_bond_orders[0] > 0).sum().item() // 2)
    if loaded_atoms != expected_atoms or loaded_bonds != expected_bonds or bond_orders_nz != expected_bonds:
        raise AssertionError(
            f"Complexa LigandFeatures verification failed for {pdb_path}: "
            f"atoms={loaded_atoms}/{expected_atoms}, ligand.bonds={loaded_bonds}/{expected_bonds}, "
            f"bond_orders={bond_orders_nz}/{expected_bonds}"
        )
    return {
        "pdb_path": str(pdb_path),
        "loaded_atoms": loaded_atoms,
        "loaded_bonds": loaded_bonds,
        "bond_orders_nz": bond_orders_nz,
        "verified": True,
    }


# ---------------- Stage Commands ----------------
def cmd_stage_m1_prep(args: argparse.Namespace) -> int:
    """Prepare Option 1A & 1B inputs for Arm 1A (RFD4) and Arm 1B (Proteina-Complexa) + verify bond graphs."""
    run = Path(args.run)
    prep_dir = run / "m1" / "prep"
    meta = extract_m1_targets_from_cif(Path(args.arm2_a3g3f_cif), prep_dir)
    if args.mode in ("all", "rfd4"):
        rfd4_meta = _build_m1_rfd4_annotated_cifs(Path(args.arm2_a3g3f_cif), prep_dir)
        _write_json(prep_dir / "m1_rfd4_prep.json", rfd4_meta)
    if args.mode in ("all", "complexa"):
        v1a = verify_complexa_pdb_load(
            Path(meta["opt1a"]["complexa_pdb"]), OPT1A_EXPECTED_ATOMS, OPT1A_EXPECTED_BONDS
        )
        v1b = verify_complexa_pdb_load(
            Path(meta["opt1b"]["complexa_pdb"]), OPT1B_EXPECTED_ATOMS, OPT1B_EXPECTED_BONDS
        )
        _write_json(prep_dir / "m1_complexa_verify.json", {"opt1a": v1a, "opt1b": v1b})
    LOG.info("stage_m1_prep (%s) complete -> %s", args.mode, prep_dir)
    return 0


def _collect_rfd4_cifs(out_dir: Path) -> list[Path]:
    return sorted(Path(p) for p in glob.glob(str(out_dir / "inference_samples" / "**" / "*_generated.cif"), recursive=True))


def _collect_complexa_pdbs(out_dir: Path) -> list[Path]:
    # Collect complex PDBs (exclude `*_binder.pdb`)
    cands = sorted(Path(p) for p in glob.glob(str(out_dir / "job_*" / "*.pdb")))
    return [p for p in cands if not p.name.endswith("_binder.pdb")]


def _extract_binder_seq_from_atoms(atoms: Sequence[Mapping[str, Any]], binder_chain: str = "B") -> str:
    res_map: dict[int, str] = {}
    for a in atoms:
        if str(a["chain"]) == binder_chain:
            res_map.setdefault(int(a["resnum"]), str(a["comp"]).upper())
    return "".join(w3.AA3_TO_1.get(res_map[r], "X") for r in sorted(res_map))


def _write_clean_mpnn_input_pdb(
    src_path: Path,
    out_pdb: Path,
    *,
    is_complexa: bool,
) -> tuple[str, int]:
    """Convert RFD4 CIF or Complexa PDB to a clean LigandMPNN PDB (`Chain B` = binder `1..L`, sugars `HETATM`)."""
    atoms = parse_struct_heavy_atoms(src_path)
    b_atoms = [a for a in atoms if a["chain"] == "B"]
    s_atoms = [a for a in atoms if a["chain"] != "B"]
    if not b_atoms or not s_atoms:
        raise ValueError(f"Missing binder or sugar atoms in {src_path}")

    b_res_old = sorted({int(a["resnum"]) for a in b_atoms})
    b_remap = {old: idx for idx, old in enumerate(b_res_old, 1)}
    self_seq = _extract_binder_seq_from_atoms(b_atoms, "B")

    lines: list[str] = []
    serial = 1
    for a in b_atoms:
        lines.append(
            format_pdb_line(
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
        ch = "A" if is_complexa else str(a["chain"])
        lines.append(
            format_pdb_line(
                serial=serial,
                atom_name=a["atom"],
                res_name=a["comp"],
                chain_id=ch,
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


def cmd_stage_m1_collect_gen(args: argparse.Namespace) -> int:
    """Index all 50 Track-M1 backbones (Arm 1A RFD4 + Arm 1B Complexa) into `m1_backbones.tsv`."""
    run = Path(args.run)
    m1_dir = run / "m1"
    rows: list[dict[str, Any]] = []

    slots = (
        ("opt1a", "arm1a_rfd4", m1_dir / "gen_arm1a_opt1a", True, 1001),
        ("opt1b", "arm1a_rfd4", m1_dir / "gen_arm1a_opt1b", True, 1002),
        ("opt1a", "arm1b_complexa", m1_dir / "gen_arm1b_opt1a", False, 1101),
        ("opt1b", "arm1b_complexa", m1_dir / "gen_arm1b_opt1b", False, 1102),
    )
    for opt, arm, out_dir, is_rfd4, seed in slots:
        files = _collect_rfd4_cifs(out_dir) if is_rfd4 else _collect_complexa_pdbs(out_dir)
        for idx, fp in enumerate(files, 1):
            bb_id = f"m1_{arm.split('_')[0]}_{opt}_{idx:02d}"
            mpnn_pdb = m1_dir / "mpnn_in" / f"{bb_id}.pdb"
            self_seq, b_len = _write_clean_mpnn_input_pdb(fp, mpnn_pdb, is_complexa=not is_rfd4)
            hyg = count_seq_hygiene(self_seq)
            row = {
                **make_lineage_fields(
                    module_role="M1",
                    parent_backbone_id=bb_id,
                    sequence_track="rfd4_raw" if is_rfd4 else "complexa_self",
                    oracle_seed=seed,
                    seq=self_seq,
                ),
                "target_option": opt,
                "gen_arm": arm,
                "binder_len": b_len,
                "self_sequence": self_seq,
                "self_hygiene_000_ok": hyg["hygiene_000_ok"],
                "raw_struct": str(fp),
                "mpnn_in_pdb": str(mpnn_pdb),
            }
            rows.append(row)

    write_lineage_tsv(m1_dir / "m1_backbones.tsv", rows)
    LOG.info("Indexed %d Track M1 backbones -> %s", len(rows), m1_dir / "m1_backbones.tsv")
    return 0


def _run_mpnn_single_bb(
    pdb_path: Path,
    out_dir: Path,
    *,
    binder_len: int,
    model_type: str,
    checkpoint: str,
    sc_checkpoint: str,
    seed: int,
    n_samples: int = 8,
    bias_aa: str = "C:-100,P:-100",
    use_atom_context: bool = True,
) -> list[dict[str, Any]]:
    """Run LigandMPNN or SolubleMPNN on one complex PDB and parse sequences + packed PDB paths."""
    fa = out_dir / "seqs" / f"{pdb_path.stem}.fa"
    if not fa.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        red = " ".join(f"B{i}" for i in range(1, binder_len + 1))
        ckpt_flag = "--checkpoint_ligand_mpnn" if model_type == "ligand_mpnn" else "--checkpoint_soluble_mpnn"
        cmd = [
            DEFAULT_MPNN_PY,
            "run.py",
            "--model_type",
            model_type,
            ckpt_flag,
            checkpoint,
            "--seed",
            str(seed),
            "--pdb_path",
            str(pdb_path),
            "--out_folder",
            str(out_dir),
            "--redesigned_residues",
            red,
            "--omit_AA",
            "CP",
            "--bias_AA",
            bias_aa,
            "--number_of_batches",
            str(max(1, n_samples // 4)),
            "--batch_size",
            "4",
            "--temperature",
            "0.15",
        ]
        if model_type == "ligand_mpnn" and use_atom_context:
            cmd.extend(["--ligand_mpnn_use_atom_context", "1"])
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
        subprocess.run(cmd, cwd=DEFAULT_MPNN_DIR, env=env, check=True, capture_output=True, text=True)

    recs: list[tuple[str, str]] = []
    hdr: str | None = None
    buf: list[str] = []
    for raw in fa.read_text(encoding="utf-8").splitlines():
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
        parts = seq_all.split(":")
        b_seq = parts[1] if len(parts) >= 2 else parts[-1]
        m_id = re.search(r"id=(\d+)", h)
        sid = int(m_id.group(1)) if m_id else idx
        cand_packed = out_dir / "packed" / f"{pdb_path.stem}_packed_{sid}_1.pdb"
        cand_bb = out_dir / "backbones" / f"{pdb_path.stem}_{sid}.pdb"
        packed_p = cand_packed if cand_packed.exists() else (cand_bb if cand_bb.exists() else pdb_path)
        out.append({"conf": conf, "sequence": b_seq, "struct_pdb": str(packed_p)})
    out.sort(key=lambda x: -float(x["conf"]))
    return out


def cmd_stage_m1_mpnn(args: argparse.Namespace) -> int:
    """Run `LigandMPNN` (`2` seqs/bb, `0/0/0`) + screen Complexa `self` sequences (`0/0/0` only)."""
    run = Path(args.run)
    m1_dir = run / "m1"
    bb_rows = gb.read_tsv(m1_dir / "m1_backbones.tsv")
    out_rows: list[dict[str, Any]] = []

    for r in bb_rows:
        bb_id = str(r["parent_backbone_id"])
        opt = str(r["target_option"])
        arm = str(r["gen_arm"])
        b_len = int(r["binder_len"])
        mpnn_pdb = Path(r["mpnn_in_pdb"])
        self_seq = str(r["self_sequence"]).strip().upper()
        self_hyg = count_seq_hygiene(self_seq)

        # Record Complexa self sequence ONLY as active candidate if 0/0/0 (always log filter status)
        if arm == "arm1b_complexa":
            out_rows.append(
                {
                    **make_lineage_fields(
                        module_role="M1",
                        parent_backbone_id=bb_id,
                        sequence_track="complexa_self",
                        oracle_seed=int(r.get("oracle_seed") or 1),
                        seq=self_seq,
                    ),
                    "design_id": f"{bb_id}_self",
                    "target_option": opt,
                    "gen_arm": arm,
                    "binder_len": b_len,
                    "sequence": self_seq,
                    "mpnn_conf": "",
                    "hygiene_000_ok": self_hyg["hygiene_000_ok"],
                    "ala_frac": self_hyg["ala_frac"],
                    "struct_pdb": str(mpnn_pdb),
                    "kept_for_graft": int(self_hyg["hygiene_000_ok"] == 1),
                }
            )

        seed = zlib.crc32(bb_id.encode()) % 100000
        mpnn_dir = m1_dir / "mpnn_out" / bb_id
        cands = _run_mpnn_single_bb(
            mpnn_pdb,
            mpnn_dir,
            binder_len=b_len,
            model_type="ligand_mpnn",
            checkpoint=DEFAULT_LIG_MPNN_CKPT,
            sc_checkpoint=DEFAULT_SC_MPNN_CKPT,
            seed=seed,
            n_samples=8,
            bias_aa="C:-100,P:-100",
            use_atom_context=True,
        )
        kept = 0
        seen_seq: set[str] = set()
        for c in cands:
            seq = str(c["sequence"]).strip().upper()
            if len(seq) != b_len or seq in seen_seq:
                continue
            hyg = count_seq_hygiene(seq)
            if hyg["hygiene_000_ok"] != 1:
                continue
            seen_seq.add(seq)
            kept += 1
            out_rows.append(
                {
                    **make_lineage_fields(
                        module_role="M1",
                        parent_backbone_id=bb_id,
                        sequence_track="ligand_mpnn",
                        oracle_seed=seed,
                        seq=seq,
                    ),
                    "design_id": f"{bb_id}_lmpnn{kept}",
                    "target_option": opt,
                    "gen_arm": arm,
                    "binder_len": b_len,
                    "sequence": seq,
                    "mpnn_conf": round(float(c["conf"]), 4),
                    "hygiene_000_ok": 1,
                    "ala_frac": hyg["ala_frac"],
                    "struct_pdb": str(c["struct_pdb"]),
                    "kept_for_graft": 1,
                }
            )
            if kept >= 2:
                break

        if kept < 2:
            resc_dir = m1_dir / "mpnn_out" / f"{bb_id}_resc"
            cands2 = _run_mpnn_single_bb(
                mpnn_pdb,
                resc_dir,
                binder_len=b_len,
                model_type="ligand_mpnn",
                checkpoint=DEFAULT_LIG_MPNN_CKPT,
                sc_checkpoint=DEFAULT_SC_MPNN_CKPT,
                seed=seed + 1,
                n_samples=8,
                bias_aa="C:-100,P:-100,N:-2.5",
                use_atom_context=True,
            )
            for c in cands2:
                seq = str(c["sequence"]).strip().upper()
                if len(seq) != b_len or seq in seen_seq:
                    continue
                hyg = count_seq_hygiene(seq)
                if hyg["hygiene_000_ok"] != 1:
                    continue
                seen_seq.add(seq)
                kept += 1
                out_rows.append(
                    {
                        **make_lineage_fields(
                            module_role="M1",
                            parent_backbone_id=bb_id,
                            sequence_track="ligand_mpnn",
                            oracle_seed=seed + 1,
                            seq=seq,
                        ),
                        "design_id": f"{bb_id}_lmpnn{kept}",
                        "target_option": opt,
                        "gen_arm": arm,
                        "binder_len": b_len,
                        "sequence": seq,
                        "mpnn_conf": round(float(c["conf"]), 4),
                        "hygiene_000_ok": 1,
                        "ala_frac": hyg["ala_frac"],
                        "struct_pdb": str(c["struct_pdb"]),
                        "kept_for_graft": 1,
                    }
                )
                if kept >= 2:
                    break

    write_lineage_tsv(m1_dir / "m1_mpnn.tsv", out_rows)
    LOG.info("stage_m1_mpnn wrote %d rows -> %s", len(out_rows), m1_dir / "m1_mpnn.tsv")
    return 0


def cmd_stage_m1_graft(args: argparse.Namespace) -> int:
    """Compute Man C1 exit-vector RASA, distal burial, and rigid `arm2_a3g3f` graft clash screen; select <= 24 for AF3."""
    run = Path(args.run)
    m1_dir = run / "m1"
    in_tsv = Path(args.input_tsv) if args.input_tsv else (m1_dir / "m1_mpnn.tsv")
    out_tsv = Path(args.out_tsv) if args.out_tsv else (m1_dir / "m1_graft.tsv")
    mpnn_rows = gb.read_tsv(in_tsv)
    ref_atoms = parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))

    graft_rows: list[dict[str, Any]] = []
    for r in mpnn_rows:
        if not args.input_tsv:
            if int(r.get("kept_for_graft") or 0) != 1 or int(r.get("hygiene_000_ok") or 0) != 1:
                continue
        opt = str(r["target_option"])
        sp = Path(r.get("struct_pdb") or r.get("mpnn_in_pdb") or "")
        if not sp.exists():
            continue
        atoms = parse_struct_heavy_atoms(sp)
        b_atoms = [a for a in atoms if a["chain"] == "B"]
        s_atoms = [a for a in atoms if a["chain"] != "B"]
        if not b_atoms or not s_atoms:
            continue

        reducing_ch = OPT1A_CHAINS[0] if opt == "opt1a" else OPT1B_CHAINS[0]
        distal_chs = OPT1A_DISTAL_CHAINS if opt == "opt1a" else OPT1B_DISTAL_CHAINS
        ev = compute_m1_exit_vector_and_burial(
            b_atoms,
            s_atoms,
            reducing_chain=reducing_ch,
            distal_chains=distal_chs,
        )
        gr = graft_m1_onto_arm2_a3g3f(
            b_atoms,
            s_atoms,
            ref_atoms,
            target_option=opt,
            clash_cutoff=3.0,
        )
        exit_ok = int(ev["man_c1_rasa"] >= 0.40)
        graft_pass = int(exit_ok == 1 and gr["graft_0clash_ok"] == 1)
        row_out = {
            **r,
            **ev,
            **gr,
            "man_c1_exit_ok": exit_ok,
            "graft_pass": graft_pass,
        }
        graft_rows.append(row_out)

    write_lineage_tsv(out_tsv, graft_rows)
    if args.skip_shortlist:
        LOG.info("stage_m1_graft (pre-screen): %d evaluated -> %s", len(graft_rows), out_tsv)
        return 0

    # Balanced top <= 24 selection (<= 12 Opt 1A + <= 12 Opt 1B, <= 6 per (Opt, Arm) quadrant)
    shortlist: list[dict[str, Any]] = []
    used_bb: set[str] = set()
    for opt in ("opt1a", "opt1b"):
        opt_picked: list[dict[str, Any]] = []
        for arm in ("arm1a_rfd4", "arm1b_complexa"):
            pool = [x for x in graft_rows if x["target_option"] == opt and x["gen_arm"] == arm]
            pool.sort(
                key=lambda x: (
                    -int(x["graft_pass"]),
                    -int(x["graft_0clash_ok"]),
                    -int(x["man_c1_exit_ok"]),
                    int(x["graft_total_clash_3A"]),
                    -float(x["distal_burial"]),
                    -float(x["man_c1_rasa"]),
                )
            )
            # One best sequence per parent backbone first to maximize backbone diversity
            arm_picked: list[dict[str, Any]] = []
            for cand in pool:
                if cand["parent_backbone_id"] in used_bb:
                    continue
                used_bb.add(cand["parent_backbone_id"])
                arm_picked.append(cand)
                if len(arm_picked) >= 6:
                    break
            if len(arm_picked) < 6:
                for cand in pool:
                    if cand in arm_picked:
                        continue
                    arm_picked.append(cand)
                    if len(arm_picked) >= 6:
                        break
            opt_picked.extend(arm_picked)
        shortlist.extend(opt_picked[:12])

    write_lineage_tsv(m1_dir / "m1_af3_shortlist.tsv", shortlist)
    LOG.info("stage_m1_graft: %d evaluated, %d shortlisted -> %s", len(graft_rows), len(shortlist), m1_dir / "m1_af3_shortlist.tsv")
    return 0


def cmd_stage_m1_af3(args: argparse.Namespace) -> int:
    """Run Hot-JAX `AF3` multi-state counter-scoring on top `<= 24` M1 candidates (`env af3`)."""
    from af3_hall import predictor as hall_pred

    run = Path(args.run)
    m1_dir = run / "m1"
    shortlist = gb.read_tsv(m1_dir / "m1_af3_shortlist.tsv")
    if not shortlist:
        write_lineage_tsv(m1_dir / "m1_master.tsv", [])
        return 0

    af3_out_root = m1_dir / "af3_out"
    af3_out_root.mkdir(parents=True, exist_ok=True)
    runner = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=DEFAULT_AF3_BUCKETS,
    )

    master_rows: list[dict[str, Any]] = []
    for r in shortlist:
        did = str(r["design_id"])
        opt = str(r["target_option"])
        b_seq = str(r["sequence"]).strip().upper()
        ref_pdb = Path(r["struct_pdb"])
        states = (
            ("pos", "opt1a_pos"),
            ("neg1", "opt1a_neg1"),
            ("neg2", "neg2_man3"),
        ) if opt == "opt1a" else (
            ("pos", "opt1b_pos"),
            ("neg1", "opt1b_neg1"),
            ("neg2", "neg2_man3"),
        )
        st_res: dict[str, dict[str, Any]] = {}
        for skey, gkey in states:
            jname = f"{did}_{skey}".lower()
            out_dir = af3_out_root / jname
            sum_p = out_dir / f"{jname}_summary_confidences.json"
            if sum_p.exists():
                cif_p, summ, conf = hall_pred._read_af3_outputs(out_dir, jname)
            else:
                payload = build_m1_af3_json(name=jname, binder_seq=b_seq, state_key=gkey, seed=1)
                cif_p, summ, conf = runner.predict_json(payload, out_dir, jname)
            st_res[skey] = compute_m1_af3_metrics(
                cif_path=cif_p,
                summary=summ,
                confidences=conf,
                ref_design_pdb=ref_pdb if skey == "pos" else None,
            )

        pos = st_res["pos"]
        neg1 = st_res["neg1"]
        neg2 = st_res["neg2"]
        master_rows.append(
            {
                **r,
                "oracle_seed": 1,
                "pos_ipTM": pos["ipTM"],
                "pos_ipSAE": pos["ipSAE"],
                "neg1_ipTM": neg1["ipTM"],
                "neg2_ipTM": neg2["ipTM"],
                "delta_vs_neg1": round(float(pos["ipTM"]) - float(neg1["ipTM"]), 4),
                "delta_vs_neg2": round(float(pos["ipTM"]) - float(neg2["ipTM"]), 4),
                "binder_pLDDT": pos["binder_pLDDT"],
                "ligand_RMSD": pos["ligand_RMSD"],
                "glycan_hbonds": pos["glycan_hbonds"],
            }
        )

    master_rows.sort(
        key=lambda x: (
            -float(x["pos_ipTM"]),
            -float(x["delta_vs_neg1"]),
            -float(x["delta_vs_neg2"]),
        )
    )
    write_lineage_tsv(m1_dir / "m1_master.tsv", master_rows)
    LOG.info("stage_m1_af3 wrote %d rows -> %s", len(master_rows), m1_dir / "m1_master.tsv")
    return 0


# ---------------- Track M2 Stages ----------------
def cmd_stage_m2_prep(args: argparse.Namespace) -> int:
    """Prepare RFD4 annotated CIF (`arm2` 215 aa + `SER614-GLU617` / `PRO630-ARG633` hotspots)."""
    run = Path(args.run)
    prep_dir = run / "m2" / "prep"
    meta = _build_m2_rfd4_annotated_cif(Path(args.arm2_a3g3f_cif), prep_dir)
    _write_json(prep_dir / "m2_rfd4_prep.json", meta)
    LOG.info("stage_m2_prep complete -> %s", prep_dir)
    return 0


def cmd_stage_m2_gates(args: argparse.Namespace) -> int:
    """Screen 30 RFD4 `arm2` backbones: `full_bare_clash_3A == 0`, `ReGlyco >= 0.80` + `min_dist >= 8 A`, directed terminus."""
    run = Path(args.run)
    m2_dir = run / "m2"
    cifs = _collect_rfd4_cifs(m2_dir / "gen_rfd4")
    full_bare_atoms = parse_struct_heavy_atoms(Path(args.full_bare_cif))
    ref_arm2_atoms = parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))
    arm2_seq = _extract_binder_seq_from_atoms(ref_arm2_atoms, "A")

    # Glycan centroid in arm2_a3g3f_model.cif (`chains C..N`)
    gly_pts = np.asarray(
        [a["xyz"] for a in ref_arm2_atoms if str(a["chain"]) in set(A3G3F_ALL_SUGAR_CHAINS)],
        dtype=np.float64,
    )
    gly_cent_ref = gly_pts.mean(axis=0)
    ref_s4_ca = {
        int(a["resnum"]): a["xyz"]
        for a in ref_arm2_atoms
        if a["chain"] == "A" and a["atom"] == "CA" and ARM2_S4_RANGE[0] <= int(a["resnum"]) <= ARM2_S4_RANGE[1]
    }

    # Prepare clean 2-chain PDBs (`A` +435 offset for ReGlyco A:624, `B` renumbered 1..L)
    rg_pdbs = m2_dir / "reglyco_pdbs"
    rg_pdbs.mkdir(parents=True, exist_ok=True)
    bb_records: list[dict[str, Any]] = []

    for idx, cif_p in enumerate(cifs, 1):
        bb_id = f"m2_rfd4_{idx:02d}"
        atoms = parse_struct_heavy_atoms(cif_p)
        a_atoms = [a for a in atoms if a["chain"] == "A"]
        b_atoms = [a for a in atoms if a["chain"] == "B"]
        if not a_atoms or not b_atoms:
            continue
        b_res_old = sorted({int(a["resnum"]) for a in b_atoms})
        b_remap = {old: k for k, old in enumerate(b_res_old, 1)}
        for a in b_atoms:
            a["resnum"] = b_remap[int(a["resnum"])]

        # Align A3G3F glycan centroid into this backbone's arm2 coordinate frame
        holo_s4_ca = {
            int(a["resnum"]): a["xyz"]
            for a in a_atoms
            if a["atom"] == "CA" and ARM2_S4_RANGE[0] <= int(a["resnum"]) <= ARM2_S4_RANGE[1]
        }
        common_s4 = sorted(set(ref_s4_ca) & set(holo_s4_ca))
        rot, trans, _ = w3.kabsch_align(
            np.asarray([ref_s4_ca[r] for r in common_s4], dtype=np.float64),
            np.asarray([holo_s4_ca[r] for r in common_s4], dtype=np.float64),
        )
        gly_cent = gly_cent_ref @ rot + trans

        fb = compute_full_bare_clash_3a(cif_p, full_bare_atoms, arm2_seq=arm2_seq, hv_cutoff=3.0)
        dt = evaluate_m2_directed_terminus(a_atoms, b_atoms, gly_cent)
        self_seq = _extract_binder_seq_from_atoms(b_atoms, "B")

        # Write PDB with native arm2 numbering (1..215) for MPNN & ReGlyco (`--auto-uniprot-624` handles +435)
        pdb_out = rg_pdbs / f"{bb_id}.pdb"
        lines: list[str] = []
        serial = 1
        for a in a_atoms + b_atoms:
            lines.append(
                format_pdb_line(
                    serial=serial,
                    atom_name=a["atom"],
                    res_name=a["comp"],
                    chain_id=a["chain"],
                    res_seq=int(a["resnum"]),
                    xyz=a["xyz"],
                    element=a["el"],
                    record="ATOM",
                )
            )
            serial += 1
        lines.append("END")
        pdb_out.write_text("\n".join(lines) + "\n", encoding="utf-8")

        bb_records.append(
            {
                **make_lineage_fields(
                    module_role="M2",
                    parent_backbone_id=bb_id,
                    sequence_track="rfd4_raw",
                    oracle_seed=2001,
                    seq=self_seq,
                ),
                "binder_len": len(b_res_old),
                "raw_cif": str(cif_p),
                "complex_pdb": str(pdb_out),
                **fb,
                **dt,
            }
        )

    # Run CPU offline ReGlyco (`main = G89637WE` A3G3F)
    rg_out_tsv = m2_dir / "reglyco_out" / "scores.tsv"
    rg_work = m2_dir / "reglyco_out" / "work"
    rg_glycans = m2_dir / "reglyco_out" / "a3g3f_only.tsv"
    rg_out_tsv.parent.mkdir(parents=True, exist_ok=True)
    # Extract `main` A3G3F ID from server glycans.tsv (fallback G89637WE)
    a3g3f_id = "G89637WE"
    if Path(args.reglyco_glycans).exists():
        for ln in Path(args.reglyco_glycans).read_text(encoding="utf-8").splitlines():
            if ln.strip() and not ln.startswith("#"):
                parts = ln.split("\t")
                if len(parts) >= 2 and parts[0].strip() == "main":
                    a3g3f_id = parts[1].strip()
                    break
    rg_glycans.write_text(f"A3G3F\t{a3g3f_id}\n", encoding="utf-8")

    if bb_records and not rg_out_tsv.exists():
        cmd = [
            sys.executable,
            str(DESIGN_DIR / "reglyco_score.py"),
            "--reglyco",
            args.reglyco_bin,
        ]
        for rec in bb_records:
            cmd.extend(["--complex", f"{rec['parent_backbone_id']}={rec['complex_pdb']}"])
        cmd.extend(
            [
                "--glycans",
                str(rg_glycans),
                "--auto-uniprot-624",
                "--site",
                "A:624",
                "--frames",
                "100",
                "--seeds",
                "1",
                "--cache",
                args.reglyco_cache,
                "--workdir",
                str(rg_work),
                "--out",
                str(rg_out_tsv),
                "--jobs",
                "8",
            ]
        )
        subprocess.run(cmd, check=True)

    rg_map: dict[str, dict[str, str]] = {}
    if rg_out_tsv.exists():
        for rr in gb.read_tsv(rg_out_tsv):
            rg_map[str(rr["complex"])] = rr

    final_rows: list[dict[str, Any]] = []
    for rec in bb_records:
        bb_id = rec["parent_backbone_id"]
        rr = rg_map.get(bb_id, {})
        acc_w = float(rr["acc_with"]) if rr.get("acc_with") not in (None, "") else 0.0
        acc_wo = float(rr["acc_without"]) if rr.get("acc_without") not in (None, "") else 0.0
        acc_ratio = (acc_w / acc_wo) if acc_wo > 0 else 0.0
        rg_ok = int(acc_ratio >= 0.80 and float(rec["min_dist_n624_nd2"]) >= 8.0)
        fb_ok = int(int(rec["full_bare_clash_3A"]) == 0)
        m2_gates_pass = int(fb_ok == 1 and rg_ok == 1 and int(rec["directed_term_ok"]) == 1)
        final_rows.append(
            {
                **rec,
                "reglyco_acc_with": round(acc_w, 4),
                "reglyco_acc_without": round(acc_wo, 4),
                "reglyco_acceptance_ratio": round(acc_ratio, 4),
                "reglyco_ok": rg_ok,
                "full_bare_ok": fb_ok,
                "m2_gates_pass": m2_gates_pass,
            }
        )

    final_rows.sort(
        key=lambda x: (
            -int(x["m2_gates_pass"]),
            -int(x["full_bare_ok"]),
            -int(x["reglyco_ok"]),
            -int(x["directed_term_ok"]),
            int(x["full_bare_clash_3A"]),
            -float(x["reglyco_acceptance_ratio"]),
            float(x["d_term_glycent"]),
        )
    )
    write_lineage_tsv(m2_dir / "m2_gates.tsv", final_rows)
    shortlist = final_rows[:10]
    write_lineage_tsv(m2_dir / "m2_shortlist.tsv", shortlist)
    LOG.info(
        "stage_m2_gates: %d backbones, %d strict passers, %d shortlisted -> %s",
        len(final_rows),
        sum(int(x["m2_gates_pass"]) for x in final_rows),
        len(shortlist),
        m2_dir / "m2_shortlist.tsv",
    )
    return 0


def cmd_stage_m2_solmpnn(args: argparse.Namespace) -> int:
    """Run `SolubleMPNN` (`2` seqs/bb, `0/0/0`, `Ala <= 25%`) on top `<= 10` M2 survivors."""
    run = Path(args.run)
    m2_dir = run / "m2"
    shortlist = gb.read_tsv(m2_dir / "m2_shortlist.tsv")
    out_rows: list[dict[str, Any]] = []

    for r in shortlist:
        bb_id = str(r["parent_backbone_id"])
        b_len = int(r["binder_len"])
        pdb_p = Path(r["complex_pdb"])
        seed = zlib.crc32(f"m2_{bb_id}".encode()) % 100000
        mpnn_dir = m2_dir / "solmpnn_out" / bb_id
        cands = _run_mpnn_single_bb(
            pdb_p,
            mpnn_dir,
            binder_len=b_len,
            model_type="soluble_mpnn",
            checkpoint=DEFAULT_SOL_MPNN_CKPT,
            sc_checkpoint=DEFAULT_SC_MPNN_CKPT,
            seed=seed,
            n_samples=12,
            bias_aa="C:-100,P:-100,A:-0.5",
            use_atom_context=False,
        )
        kept = 0
        seen: set[str] = set()
        for c in cands:
            seq = str(c["sequence"]).strip().upper()
            if len(seq) != b_len or seq in seen:
                continue
            hyg = count_seq_hygiene(seq)
            if hyg["hygiene_000_ok"] != 1 or hyg["ala_frac"] > 0.25:
                continue
            seen.add(seq)
            kept += 1
            out_rows.append(
                {
                    **r,
                    **make_lineage_fields(
                        module_role="M2",
                        parent_backbone_id=bb_id,
                        sequence_track="soluble_mpnn",
                        oracle_seed=seed,
                        seq=seq,
                    ),
                    "design_id": f"{bb_id}_sol{kept}",
                    "sequence": seq,
                    "mpnn_conf": round(float(c["conf"]), 4),
                    "ala_frac": hyg["ala_frac"],
                    "struct_pdb": str(c["struct_pdb"]),
                }
            )
            if kept >= 2:
                break

    write_lineage_tsv(m2_dir / "m2_solmpnn.tsv", out_rows)
    LOG.info("stage_m2_solmpnn wrote %d seqs -> %s", len(out_rows), m2_dir / "m2_solmpnn.tsv")
    return 0


def cmd_stage_m2_af3(args: argparse.Namespace) -> int:
    """Run Hot-JAX `AF3` refold on `Sushi4`, `arm2`, and `homodimer` for M2 candidates; pick top `<= 2` WT leads."""
    from af3_hall import predictor as hall_pred

    run = Path(args.run)
    m2_dir = run / "m2"
    rows = gb.read_tsv(m2_dir / "m2_solmpnn.tsv")
    if not rows:
        write_lineage_tsv(m2_dir / "m2_af3.tsv", [])
        write_lineage_tsv(m2_dir / "m2_wt_leads.tsv", [])
        return 0

    ref_arm2_atoms = parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))
    arm2_seq = _extract_binder_seq_from_atoms(ref_arm2_atoms, "A")
    sushi4_seq = arm2_seq[ARM2_S4_RANGE[0] - 1 : ARM2_S4_RANGE[1]]
    msa_path = Path(args.msa_json) if Path(args.msa_json).exists() else None
    msa_arm2 = hall_pred.extract_msa_fields(msa_path, arm2_seq) if msa_path else None
    msa_s4 = hall_pred.extract_msa_fields(msa_path, sushi4_seq) if msa_path else None

    af3_root = m2_dir / "af3_out"
    af3_root.mkdir(parents=True, exist_ok=True)
    runner = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=DEFAULT_AF3_BUCKETS,
    )

    out_rows: list[dict[str, Any]] = []
    for r in rows:
        did = str(r["design_id"])
        b_seq = str(r["sequence"]).strip().upper()
        ref_pdb = Path(r["struct_pdb"])

        # 1. Sushi4 bare
        j_s4 = f"{did}_sushi4".lower()
        d_s4 = af3_root / j_s4
        if (d_s4 / f"{j_s4}_summary_confidences.json").exists():
            c_s4, s_s4, cf_s4 = hall_pred._read_af3_outputs(d_s4, j_s4)
        else:
            p_s4 = hall_pred.build_af3_glyco_json(
                name=j_s4,
                target_seq=sushi4_seq,
                target_n624_1based=624 - 573,
                glycoform=None,
                binder_seq=b_seq,
                target_msa_fields=msa_s4,
                seed=1,
            )
            c_s4, s_s4, cf_s4 = runner.predict_json(p_s4, d_s4, j_s4)
        m_s4 = compute_m2_af3_metrics(cif_path=c_s4, summary=s_s4, confidences=cf_s4, ref_design_path=ref_pdb)

        # 2. arm2 bare
        j_a2 = f"{did}_arm2".lower()
        d_a2 = af3_root / j_a2
        if (d_a2 / f"{j_a2}_summary_confidences.json").exists():
            c_a2, s_a2, cf_a2 = hall_pred._read_af3_outputs(d_a2, j_a2)
        else:
            p_a2 = hall_pred.build_af3_glyco_json(
                name=j_a2,
                target_seq=arm2_seq,
                target_n624_1based=ARM2_N624_POS,
                glycoform=None,
                binder_seq=b_seq,
                target_msa_fields=msa_arm2,
                seed=1,
            )
            c_a2, s_a2, cf_a2 = runner.predict_json(p_a2, d_a2, j_a2)
        m_a2 = compute_m2_af3_metrics(cif_path=c_a2, summary=s_a2, confidences=cf_a2, ref_design_path=ref_pdb)

        # 3. Homodimer
        j_hd = f"{did}_homodimer".lower()
        d_hd = af3_root / j_hd
        if (d_hd / f"{j_hd}_summary_confidences.json").exists():
            _, s_hd, _ = hall_pred._read_af3_outputs(d_hd, j_hd)
        else:
            p_hd = build_homodimer_af3_json(name=j_hd, binder_seq=b_seq, seed=1)
            _, s_hd, _ = runner.predict_json(p_hd, d_hd, j_hd)
        hd_iptm = round(float(s_hd.get("iptm") or 0.0), 4)

        s4_rmsd_ok = (m_s4["binder_RMSD"] != "" and float(m_s4["binder_RMSD"]) <= 2.0)
        a2_rmsd_ok = (m_a2["binder_RMSD"] != "" and float(m_a2["binder_RMSD"]) <= 2.0)
        af3_pass = int(
            float(m_s4["ipTM"]) >= 0.78
            and float(m_s4["ipSAE"]) >= 0.45
            and s4_rmsd_ok
            and float(m_a2["ipTM"]) >= 0.78
            and float(m_a2["ipSAE"]) >= 0.45
            and a2_rmsd_ok
            and hd_iptm < 0.25
        )
        out_rows.append(
            {
                **r,
                "oracle_seed": 1,
                "sushi4_ipTM": m_s4["ipTM"],
                "sushi4_ipSAE": m_s4["ipSAE"],
                "sushi4_binder_RMSD": m_s4["binder_RMSD"],
                "arm2_ipTM": m_a2["ipTM"],
                "arm2_ipSAE": m_a2["ipSAE"],
                "arm2_binder_RMSD": m_a2["binder_RMSD"],
                "arm2_binder_pLDDT": m_a2["binder_pLDDT"],
                "homodimer_ipTM": hd_iptm,
                "arm2_af3_cif": str(c_a2),
                "m2_af3_pass": af3_pass,
            }
        )

    out_rows.sort(
        key=lambda x: (
            -int(x["m2_af3_pass"]),
            -int(x.get("m2_gates_pass") or 0),
            -(float(x["arm2_ipTM"]) + float(x["sushi4_ipTM"])),
            float(x["homodimer_ipTM"]),
        )
    )
    write_lineage_tsv(m2_dir / "m2_af3.tsv", out_rows)

    # Top <= 2 distinct parent_backbone_id WT leads
    leads: list[dict[str, Any]] = []
    seen_bb: set[str] = set()
    for r in out_rows:
        bb = str(r["parent_backbone_id"])
        if bb in seen_bb:
            continue
        seen_bb.add(bb)
        leads.append(r)
        if len(leads) >= 2:
            break
    write_lineage_tsv(m2_dir / "m2_wt_leads.tsv", leads)
    LOG.info("stage_m2_af3: %d scored, %d WT leads -> %s", len(out_rows), len(leads), m2_dir / "m2_wt_leads.tsv")
    return 0


def _write_renumbered_1based_pdb(
    cif_path: Path,
    out_complex_pdb: Path,
    out_binder_pdb: Path,
) -> tuple[str, str]:
    """Write 1-based renumbered PDBs (`Chain A` = binder, `Chain B` = target for StaB-ddG; `Chain A` = binder for ThermoMPNN-D)."""
    atoms = parse_struct_heavy_atoms(cif_path)
    b_atoms = [a for a in atoms if a["chain"] == "B"]
    a_atoms = [a for a in atoms if a["chain"] == "A"]
    if not b_atoms or not a_atoms:
        raise ValueError(f"Missing chain A or B in {cif_path}")

    b_res = sorted({int(a["resnum"]) for a in b_atoms})
    a_res = sorted({int(a["resnum"]) for a in a_atoms})
    b_map = {old: idx for idx, old in enumerate(b_res, 1)}
    a_map = {old: idx for idx, old in enumerate(a_res, 1)}

    cpx_lines: list[str] = []
    bnd_lines: list[str] = []
    s_c = 1
    for a in b_atoms:
        ln = format_pdb_line(s_c, a["atom"], a["comp"], "A", b_map[int(a["resnum"])], a["xyz"], a["el"], record="ATOM")
        cpx_lines.append(ln)
        bnd_lines.append(ln)
        s_c += 1
    for a in a_atoms:
        cpx_lines.append(
            format_pdb_line(s_c, a["atom"], a["comp"], "B", a_map[int(a["resnum"])], a["xyz"], a["el"], record="ATOM")
        )
        s_c += 1
    cpx_lines.append("END")
    bnd_lines.append("END")

    out_complex_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_binder_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_complex_pdb.write_text("\n".join(cpx_lines) + "\n", encoding="utf-8")
    out_binder_pdb.write_text("\n".join(bnd_lines) + "\n", encoding="utf-8")
    return _extract_binder_seq_from_atoms(b_atoms, "B"), _extract_binder_seq_from_atoms(a_atoms, "A")


def cmd_stage_m2_ladder_prep(args: argparse.Namespace) -> int:
    """Enumerate peripheral rim attenuation mutants (`0/0/0`) and prepare 1-based PDBs + CSVs for StaB-ddG/ThermoMPNN-D/tmol."""
    run = Path(args.run)
    lad_dir = run / "m2" / "ladder"
    lad_dir.mkdir(parents=True, exist_ok=True)
    leads = gb.read_tsv(run / "m2" / "m2_wt_leads.tsv")
    if not leads:
        write_lineage_tsv(lad_dir / "ladder_candidates.tsv", [])
        return 0

    cand_rows: list[dict[str, Any]] = []
    for lead in leads:
        wt_id = str(lead["design_id"])
        bb_id = str(lead["parent_backbone_id"])
        wt_seq = str(lead["sequence"]).strip().upper()
        af3_cif = Path(lead["arm2_af3_cif"])

        ld_sub = lad_dir / wt_id
        cpx_pdb = ld_sub / "pdbs" / f"{wt_id}_AB.pdb"
        bnd_pdb = ld_sub / f"{wt_id}_binder.pdb"
        _write_renumbered_1based_pdb(af3_cif, cpx_pdb, bnd_pdb)

        # In cpx_pdb: Chain A = binder (1..L), Chain B = arm2 target (1..215)
        cpx_atoms = parse_struct_heavy_atoms(cpx_pdb)
        rim, core = identify_m2_rim_and_core_residues(cpx_atoms, binder_chain="A", target_chain="B")
        cands = build_ladder_candidates(wt_seq, rim, core_positions=core)

        # Write StaB-ddG mutations.csv (only non-R5_ctl candidates; R0 WT is baseline 0.0)
        mut_csv = ld_sub / "stabddg_mutations.csv"
        with mut_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["#Pdb", "mutation"])
            for c in cands:
                if not c.get("is_r5_ctl") and c["stabddg_mut"]:
                    w.writerow([f"{wt_id}_AB_A_B", c["stabddg_mut"]])

        for c in cands:
            is_ctl = bool(c.get("is_r5_ctl"))
            cand_rows.append(
                {
                    **make_lineage_fields(
                        module_role="M2",
                        parent_backbone_id=bb_id,
                        sequence_track="soluble_mpnn",
                        parent_wt_id=wt_id,
                        ladder_rung="R5_ctl" if is_ctl else "CAND",
                        mutation_set=c["mutation_set"],
                        oracle_seed=0,
                        seq=c["sequence"],
                    ),
                    "wt_af3_cif": str(af3_cif),
                    "cpx_1based_pdb": str(cpx_pdb),
                    "binder_1based_pdb": str(bnd_pdb),
                    "stabddg_mut": c["stabddg_mut"],
                    "n_mut": c["n_mut"],
                    "is_r5_ctl": int(is_ctl),
                    "sequence": c["sequence"],
                }
            )

    write_lineage_tsv(lad_dir / "ladder_candidates.tsv", cand_rows)
    LOG.info("stage_m2_ladder_prep enumerated %d candidates -> %s", len(cand_rows), lad_dir / "ladder_candidates.tsv")
    return 0


def cmd_stage_m2_ladder_tmol(args: argparse.Namespace) -> int:
    """Score peripheral rim mutants using `tmol 0.2.0` (`env rfd4`, `pack_shell` + `relax_shell` + `score_block_pair`)."""
    import biotite.structure as bs
    import biotite.structure.io.pdb as b_pdb
    import torch
    from rfproteina.metrics.physics import tmol_ddg_core as tmol_core

    run = Path(args.run)
    lad_dir = run / "m2" / "ladder"
    cands = gb.read_tsv(lad_dir / "ladder_candidates.tsv")
    if not cands:
        write_lineage_tsv(lad_dir / "tmol_ladder.tsv", [])
        return 0

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    by_wt: dict[str, list[dict[str, Any]]] = {}
    for c in cands:
        by_wt.setdefault(str(c["parent_wt_id"]), []).append(c)

    out_rows: list[dict[str, Any]] = []
    for wt_id, wt_cands in by_wt.items():
        cpx_pdb = Path(wt_cands[0]["cpx_1based_pdb"])
        arr = b_pdb.PDBFile.read(str(cpx_pdb)).get_structure(model=1)
        arr = arr[~np.isnan(arr.coord).any(axis=1)]
        prep = tmol_core.prepare_tmol_atom_array(arr)
        ctx = tmol_core.build_context_from_atom_array(prep, dev, prepare_ligands=False)
        sfxn = tmol_core.create_score_function(dev, param_db=ctx.parameter_database)
        ps_wt = tmol_core.pose_stack_from_atom_array(prep, dev, context=ctx, no_optH=False)
        with torch.inference_mode(False), torch.enable_grad():
            ps_wt = tmol_core.relax_pose_stack(ps_wt, sfxn, cartesian=True, num_repeats=1)

        mask_a = tmol_core.atom_sel_to_block_mask(ps_wt, arr, arr.chain_id == "A", dev)
        mask_b = tmol_core.atom_sel_to_block_mask(ps_wt, arr, arr.chain_id == "B", dev)
        with torch.no_grad():
            e_wt = float(tmol_core.score_block_pair(ps_wt, mask_a, mask_b, sfxn)["interface_ddg"])

        starts = bs.get_residue_starts(arr, add_exclusive_stop=True)
        res_pos_to_idx: dict[int, int] = {}
        res_coords: list[np.ndarray] = []
        blocks = (ps_wt.block_type_ind[0] >= 0).nonzero().flatten().tolist()
        for bi, (s0, s1) in enumerate(zip(starts[:-1], starts[1:])):
            res_coords.append(np.asarray(arr.coord[s0:s1], dtype=np.float64))
            if str(arr.chain_id[s0]) == "A":
                res_pos_to_idx[int(arr.res_id[s0])] = bi

        for c in wt_cands:
            if int(c.get("is_r5_ctl") or 0) == 1:
                continue
            mut_parts = [m for m in str(c["mutation_set"]).split(",") if m]
            ps_m = ps_wt
            try:
                shell_m = torch.zeros((1, ps_wt.max_n_blocks), dtype=torch.bool, device=dev)
                mut_specs: list[tuple[int, str]] = []
                seed_pts_list: list[np.ndarray] = []
                for mp in mut_parts:
                    m = re.match(r"^([A-Z])(\d+)([A-Z])$", mp)
                    if not m:
                        continue
                    pos_i, mut_aa = int(m.group(2)), m.group(3)
                    ri = res_pos_to_idx[pos_i]
                    blk = int(blocks[ri])
                    shell_m[0, blk] = True
                    mut_specs.append((blk, AA1_TO_3[mut_aa]))
                    seed_pts_list.append(res_coords[ri])
                if seed_pts_list:
                    seed_pts = np.vstack(seed_pts_list)
                    for bi, rc in enumerate(res_coords):
                        if np.linalg.norm(rc[:, None, :] - seed_pts[None, :, :], axis=-1).min() <= 6.0:
                            shell_m[0, int(blocks[bi])] = True
                with torch.inference_mode(False), torch.enable_grad():
                    for blk, aa3 in mut_specs:
                        mm = torch.zeros((1, ps_m.max_n_blocks), dtype=torch.bool, device=dev)
                        mm[0, blk] = True
                        ps_m = tmol_core.pack_shell(ps_m, sfxn, shell_m, mutate_to=aa3, mutation_mask=mm)
                    ps_m = tmol_core.relax_shell(ps_m, sfxn, shell_m, num_repeats=1)
                with torch.no_grad():
                    e_mut = float(tmol_core.score_block_pair(ps_m, mask_a, mask_b, sfxn)["interface_ddg"])
                d_de = round(e_mut - e_wt, 4)
            except Exception as exc:
                LOG.warning("tmol mutation %s/%s failed: %s", wt_id, c["mutation_set"], exc)
                d_de = 0.0
            out_rows.append(
                {
                    **make_lineage_fields(
                        module_role=str(c.get("module_role") or "M2"),
                        parent_backbone_id=str(c.get("parent_backbone_id") or ""),
                        sequence_track=str(c.get("sequence_track") or "soluble_mpnn"),
                        parent_wt_id=wt_id,
                        ladder_rung=str(c.get("ladder_rung") or "CAND"),
                        mutation_set=str(c["mutation_set"]),
                        linker_id=str(c.get("linker_id") or "none"),
                        oracle_seed=int(c.get("oracle_seed") or 0),
                        seq=str(c.get("sequence") or ""),
                    ),
                    "tmol_e_wt": round(e_wt, 4),
                    "tmol_delta_dE_bind": d_de,
                }
            )

    write_lineage_tsv(lad_dir / "tmol_ladder.tsv", out_rows)
    LOG.info("stage_m2_ladder_tmol scored %d mutants -> %s", len(out_rows), lad_dir / "tmol_ladder.tsv")
    return 0


def cmd_stage_m2_ladder_select_and_af3(args: argparse.Namespace) -> int:
    """Merge StaB-ddG + ThermoMPNN-D + tmol scores, pick `R0..R4 + R5_ctl`, and run AF3 pose-preservation."""
    from af3_hall import predictor as hall_pred

    run = Path(args.run)
    lad_dir = run / "m2" / "ladder"
    leads = gb.read_tsv(run / "m2" / "m2_wt_leads.tsv")
    cands = gb.read_tsv(lad_dir / "ladder_candidates.tsv")
    tmol_rows = gb.read_tsv(lad_dir / "tmol_ladder.tsv") if (lad_dir / "tmol_ladder.tsv").exists() else []
    tmol_map = {(r["parent_wt_id"], r["mutation_set"]): float(r["tmol_delta_dE_bind"]) for r in tmol_rows}

    ref_arm2_atoms = parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))
    arm2_seq = _extract_binder_seq_from_atoms(ref_arm2_atoms, "A")
    msa_path = Path(args.msa_json) if Path(args.msa_json).exists() else None
    msa_arm2 = hall_pred.extract_msa_fields(msa_path, arm2_seq) if msa_path else None

    af3_root = lad_dir / "af3_pose"
    af3_root.mkdir(parents=True, exist_ok=True)
    runner = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=DEFAULT_AF3_BUCKETS,
    )

    all_scored_muts: list[dict[str, Any]] = []
    ladder_final: list[dict[str, Any]] = []
    for lead in leads:
        wt_id = str(lead["design_id"])
        bb_id = str(lead["parent_backbone_id"])
        wt_seq = str(lead["sequence"]).strip().upper()
        wt_cif = Path(lead["arm2_af3_cif"])

        # Parse ThermoMPNN-D single CSV
        tm_csv = lad_dir / wt_id / f"{wt_id}_thermompnn.csv"
        tm_map = parse_thermompnn_single_csv(tm_csv) if tm_csv.exists() else {}

        # Parse StaB-ddG output CSV
        sd_csv = lad_dir / wt_id / "stabddg_out" / "stabddg.csv"
        sd_rows = parse_stabddg_output_csv(sd_csv) if sd_csv.exists() else []
        sd_map = {r["mutation_key"]: r for r in sd_rows}

        scored: list[dict[str, Any]] = []
        r5_ctl: dict[str, Any] | None = None
        for c in [x for x in cands if str(x["parent_wt_id"]) == wt_id]:
            if int(c.get("is_r5_ctl") or 0) == 1:
                r5_ctl = dict(c)
                continue
            mset = str(c["mutation_set"])
            mut_parts = [m for m in mset.split(",") if m]
            ddg_fold_vals: list[float] = []
            for mp in mut_parts:
                m = re.match(r"^([A-Z])(\d+)([A-Z])$", mp)
                if m:
                    val = tm_map.get((int(m.group(2)), m.group(3)))
                    if val is not None:
                        ddg_fold_vals.append(val)
            ddg_fold = round(sum(ddg_fold_vals), 4) if len(ddg_fold_vals) == len(mut_parts) else 0.0
            sd = sd_map.get(str(c["stabddg_mut"]), {"stabddg_mean": 0.0, "stabddg_sd": 0.0})
            scored.append(
                {
                    **c,
                    "thermompnn_ddg_fold": ddg_fold,
                    "stabddg_mean": sd["stabddg_mean"],
                    "stabddg_sd": sd["stabddg_sd"],
                    "tmol_delta_dE_bind": tmol_map.get((wt_id, mset), 0.0),
                }
            )

        all_scored_muts.extend(scored)
        selected_r1_r4 = select_five_rung_representatives(scored)
        # Assemble R0 + R1..R4 + R5_ctl
        reps: list[dict[str, Any]] = [
            {
                **make_lineage_fields(
                    module_role="M2",
                    parent_backbone_id=bb_id,
                    sequence_track="soluble_mpnn",
                    parent_wt_id=wt_id,
                    ladder_rung="R0",
                    mutation_set="WT",
                    oracle_seed=1,
                    seq=wt_seq,
                ),
                "design_id": f"{wt_id}_R0",
                "sequence": wt_seq,
                "stabddg_mean": 0.0,
                "stabddg_sd": 0.0,
                "thermompnn_ddg_fold": 0.0,
                "tmol_delta_dE_bind": 0.0,
                "rung_target_lo": 0.0,
                "rung_target_hi": 0.0,
                "rung_in_target_bin": 1,
            }
        ]
        for sr in selected_r1_r4:
            rung = str(sr["ladder_rung"])
            reps.append(
                {
                    **sr,
                    **make_lineage_fields(
                        module_role="M2",
                        parent_backbone_id=bb_id,
                        sequence_track="soluble_mpnn",
                        parent_wt_id=wt_id,
                        ladder_rung=rung,
                        mutation_set=sr["mutation_set"],
                        oracle_seed=1,
                        seq=sr["sequence"],
                    ),
                    "design_id": f"{wt_id}_{rung}",
                }
            )
        if r5_ctl is not None:
            reps.append(
                {
                    **r5_ctl,
                    **make_lineage_fields(
                        module_role="M2",
                        parent_backbone_id=bb_id,
                        sequence_track="soluble_mpnn",
                        parent_wt_id=wt_id,
                        ladder_rung="R5_ctl",
                        mutation_set=r5_ctl["mutation_set"],
                        oracle_seed=1,
                        seq=r5_ctl["sequence"],
                    ),
                    "design_id": f"{wt_id}_R5_ctl",
                    "stabddg_mean": "",
                    "stabddg_sd": "",
                    "thermompnn_ddg_fold": "",
                    "tmol_delta_dE_bind": "",
                    "rung_target_lo": "",
                    "rung_target_hi": "",
                    "rung_in_target_bin": "",
                }
            )

        # AF3 pose preservation check against R0 WT structure (`RMSD <= 1.5 A` for R1..R4; NEVER rank rungs by ipTM)
        for rep in reps:
            if rep["ladder_rung"] == "R0":
                rep["af3_pose_rmsd_to_wt"] = 0.0
                rep["af3_pose_preserved_ok"] = 1
                rep["af3_pose_ipTM"] = lead.get("arm2_ipTM", "")
                ladder_final.append(rep)
                continue
            jname = str(rep["design_id"]).lower()
            od = af3_root / jname
            if (od / f"{jname}_summary_confidences.json").exists():
                cif_p, summ, conf = hall_pred._read_af3_outputs(od, jname)
            else:
                pl = hall_pred.build_af3_glyco_json(
                    name=jname,
                    target_seq=arm2_seq,
                    target_n624_1based=ARM2_N624_POS,
                    glycoform=None,
                    binder_seq=rep["sequence"],
                    target_msa_fields=msa_arm2,
                    seed=1,
                )
                cif_p, summ, conf = runner.predict_json(pl, od, jname)
            met = compute_m2_af3_metrics(cif_path=cif_p, summary=summ, confidences=conf, ref_design_path=wt_cif)
            rmsd = met["binder_RMSD"]
            pose_ok = int(rmsd != "" and float(rmsd) <= 1.5) if rep["ladder_rung"] != "R5_ctl" else int(float(met["ipTM"]) < 0.35)
            rep["af3_pose_rmsd_to_wt"] = rmsd
            rep["af3_pose_preserved_ok"] = pose_ok
            rep["af3_pose_ipTM"] = met["ipTM"]
            ladder_final.append(rep)

    write_lineage_tsv(lad_dir / "m2_ladder_all_muts.tsv", all_scored_muts)
    write_lineage_tsv(lad_dir / "m2_ladder.tsv", ladder_final)
    LOG.info(
        "stage_m2_ladder_select_and_af3 wrote %d all_muts & %d rung rows -> %s",
        len(all_scored_muts),
        len(ladder_final),
        lad_dir / "m2_ladder.tsv",
    )
    return 0


def cmd_stage_m2_ladder_refresh_tables(args: argparse.Namespace) -> int:
    """CPU-only refresh of `tmol_ladder.tsv` lineage, `m2_ladder_all_muts.tsv`, and `m2_ladder.tsv` from cached outputs."""
    from af3_hall import predictor as hall_pred

    run = Path(args.run)
    lad_dir = run / "m2" / "ladder"
    leads = gb.read_tsv(run / "m2" / "m2_wt_leads.tsv")
    cands = gb.read_tsv(lad_dir / "ladder_candidates.tsv")
    cand_by_key = {(str(c["parent_wt_id"]), str(c["mutation_set"])): c for c in cands}

    tmol_path = lad_dir / "tmol_ladder.tsv"
    tmol_rows = gb.read_tsv(tmol_path) if tmol_path.exists() else []
    if tmol_rows:
        enriched_tmol: list[dict[str, Any]] = []
        for tr in tmol_rows:
            c = cand_by_key.get((str(tr["parent_wt_id"]), str(tr["mutation_set"])), {})
            enriched_tmol.append(
                {
                    **make_lineage_fields(
                        module_role=str(tr.get("module_role") or c.get("module_role") or "M2"),
                        parent_backbone_id=str(tr.get("parent_backbone_id") or c.get("parent_backbone_id") or ""),
                        sequence_track=str(tr.get("sequence_track") or c.get("sequence_track") or "soluble_mpnn"),
                        parent_wt_id=str(tr["parent_wt_id"]),
                        ladder_rung=str(tr.get("ladder_rung") or c.get("ladder_rung") or "CAND"),
                        mutation_set=str(tr["mutation_set"]),
                        linker_id=str(tr.get("linker_id") or c.get("linker_id") or "none"),
                        oracle_seed=int(tr.get("oracle_seed") or c.get("oracle_seed") or 0),
                        seq=str(c.get("sequence") or ""),
                    ),
                    "tmol_e_wt": tr.get("tmol_e_wt", ""),
                    "tmol_delta_dE_bind": tr.get("tmol_delta_dE_bind", ""),
                }
            )
        write_lineage_tsv(tmol_path, enriched_tmol)

    tmol_map = {(r["parent_wt_id"], r["mutation_set"]): float(r["tmol_delta_dE_bind"]) for r in tmol_rows}
    af3_root = lad_dir / "af3_pose"
    all_scored_muts: list[dict[str, Any]] = []
    ladder_final: list[dict[str, Any]] = []

    for lead in leads:
        wt_id = str(lead["design_id"])
        bb_id = str(lead["parent_backbone_id"])
        wt_seq = str(lead["sequence"]).strip().upper()
        wt_cif = Path(lead["arm2_af3_cif"])

        tm_csv = lad_dir / wt_id / f"{wt_id}_thermompnn.csv"
        tm_map = parse_thermompnn_single_csv(tm_csv) if tm_csv.exists() else {}
        sd_csv = lad_dir / wt_id / "stabddg_out" / "stabddg.csv"
        sd_rows = parse_stabddg_output_csv(sd_csv) if sd_csv.exists() else []
        sd_map = {r["mutation_key"]: r for r in sd_rows}

        scored: list[dict[str, Any]] = []
        r5_ctl: dict[str, Any] | None = None
        for c in [x for x in cands if str(x["parent_wt_id"]) == wt_id]:
            if int(c.get("is_r5_ctl") or 0) == 1:
                r5_ctl = dict(c)
                continue
            mset = str(c["mutation_set"])
            mut_parts = [m for m in mset.split(",") if m]
            ddg_fold_vals: list[float] = []
            for mp in mut_parts:
                m = re.match(r"^([A-Z])(\d+)([A-Z])$", mp)
                if m:
                    val = tm_map.get((int(m.group(2)), m.group(3)))
                    if val is not None:
                        ddg_fold_vals.append(val)
            ddg_fold = round(sum(ddg_fold_vals), 4) if len(ddg_fold_vals) == len(mut_parts) else 0.0
            sd = sd_map.get(str(c["stabddg_mut"]), {"stabddg_mean": 0.0, "stabddg_sd": 0.0})
            scored.append(
                {
                    **c,
                    "thermompnn_ddg_fold": ddg_fold,
                    "stabddg_mean": sd["stabddg_mean"],
                    "stabddg_sd": sd["stabddg_sd"],
                    "tmol_delta_dE_bind": tmol_map.get((wt_id, mset), 0.0),
                }
            )
        all_scored_muts.extend(scored)
        selected_r1_r4 = select_five_rung_representatives(scored)
        reps: list[dict[str, Any]] = [
            {
                **make_lineage_fields(
                    module_role="M2",
                    parent_backbone_id=bb_id,
                    sequence_track="soluble_mpnn",
                    parent_wt_id=wt_id,
                    ladder_rung="R0",
                    mutation_set="WT",
                    oracle_seed=1,
                    seq=wt_seq,
                ),
                "design_id": f"{wt_id}_R0",
                "sequence": wt_seq,
                "stabddg_mean": 0.0,
                "stabddg_sd": 0.0,
                "thermompnn_ddg_fold": 0.0,
                "tmol_delta_dE_bind": 0.0,
                "rung_target_lo": 0.0,
                "rung_target_hi": 0.0,
                "rung_in_target_bin": 1,
            }
        ]
        for sr in selected_r1_r4:
            rung = str(sr["ladder_rung"])
            reps.append(
                {
                    **sr,
                    **make_lineage_fields(
                        module_role="M2",
                        parent_backbone_id=bb_id,
                        sequence_track="soluble_mpnn",
                        parent_wt_id=wt_id,
                        ladder_rung=rung,
                        mutation_set=sr["mutation_set"],
                        oracle_seed=1,
                        seq=sr["sequence"],
                    ),
                    "design_id": f"{wt_id}_{rung}",
                }
            )
        if r5_ctl is not None:
            reps.append(
                {
                    **r5_ctl,
                    **make_lineage_fields(
                        module_role="M2",
                        parent_backbone_id=bb_id,
                        sequence_track="soluble_mpnn",
                        parent_wt_id=wt_id,
                        ladder_rung="R5_ctl",
                        mutation_set=r5_ctl["mutation_set"],
                        oracle_seed=1,
                        seq=r5_ctl["sequence"],
                    ),
                    "design_id": f"{wt_id}_R5_ctl",
                    "stabddg_mean": "",
                    "stabddg_sd": "",
                    "thermompnn_ddg_fold": "",
                    "tmol_delta_dE_bind": "",
                    "rung_target_lo": "",
                    "rung_target_hi": "",
                    "rung_in_target_bin": "",
                }
            )
        for rep in reps:
            if rep["ladder_rung"] == "R0":
                rep["af3_pose_rmsd_to_wt"] = 0.0
                rep["af3_pose_preserved_ok"] = 1
                rep["af3_pose_ipTM"] = lead.get("arm2_ipTM", "")
                ladder_final.append(rep)
                continue
            jname = str(rep["design_id"]).lower()
            od = af3_root / jname
            if not (od / f"{jname}_summary_confidences.json").exists():
                raise FileNotFoundError(f"Missing cached AF3 pose output: {od / f'{jname}_summary_confidences.json'}")
            cif_p, summ, conf = hall_pred._read_af3_outputs(od, jname)
            met = compute_m2_af3_metrics(cif_path=cif_p, summary=summ, confidences=conf, ref_design_path=wt_cif)
            rmsd = met["binder_RMSD"]
            pose_ok = int(rmsd != "" and float(rmsd) <= 1.5) if rep["ladder_rung"] != "R5_ctl" else int(float(met["ipTM"]) < 0.35)
            rep["af3_pose_rmsd_to_wt"] = rmsd
            rep["af3_pose_preserved_ok"] = pose_ok
            rep["af3_pose_ipTM"] = met["ipTM"]
            ladder_final.append(rep)

    write_lineage_tsv(lad_dir / "m2_ladder_all_muts.tsv", all_scored_muts)
    write_lineage_tsv(lad_dir / "m2_ladder.tsv", ladder_final)
    LOG.info("Refreshed m2_ladder_all_muts.tsv (%d rows) and m2_ladder.tsv (%d rows)", len(all_scored_muts), len(ladder_final))
    return 0


def cmd_stage_report(args: argparse.Namespace) -> int:
    """Aggregate M1 + M2 dry-run stage summaries, timings, and summary JSON."""
    t0_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    t0_ep = time.monotonic()
    run = Path(args.run)
    m1_master = gb.read_tsv(run / "m1" / "m1_master.tsv") if (run / "m1" / "m1_master.tsv").exists() else []
    m1_graft = gb.read_tsv(run / "m1" / "m1_graft.tsv") if (run / "m1" / "m1_graft.tsv").exists() else []
    m1_mpnn = gb.read_tsv(run / "m1" / "m1_mpnn.tsv") if (run / "m1" / "m1_mpnn.tsv").exists() else []
    m2_gates = gb.read_tsv(run / "m2" / "m2_gates.tsv") if (run / "m2" / "m2_gates.tsv").exists() else []
    m2_af3 = gb.read_tsv(run / "m2" / "m2_af3.tsv") if (run / "m2" / "m2_af3.tsv").exists() else []
    m2_ladder = gb.read_tsv(run / "m2" / "ladder" / "m2_ladder.tsv") if (run / "m2" / "ladder" / "m2_ladder.tsv").exists() else []
    m2_all_muts = (
        gb.read_tsv(run / "m2" / "ladder" / "m2_ladder_all_muts.tsv")
        if (run / "m2" / "ladder" / "m2_ladder_all_muts.tsv").exists()
        else []
    )

    timings_p = run / "timings.tsv"
    if getattr(args, "record_timing", False):
        t1_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        dt = max(1, int(round(time.monotonic() - t0_ep)))
        if not timings_p.exists():
            timings_p.write_text("stage\tstart_utc\tend_utc\twall_sec\n", encoding="utf-8")
        with timings_p.open("a", encoding="utf-8") as fh:
            fh.write(f"stage_report\t{t0_iso}\t{t1_iso}\t{dt}\n")

    timings = gb.read_tsv(timings_p) if timings_p.exists() else []
    total_wall_s = sum(int(t.get("wall_sec") or t.get("elapsed_sec") or 0) for t in timings)
    latest_by_stage: dict[str, int] = {}
    for t in timings:
        sname = str(t.get("stage") or "").strip()
        if sname:
            latest_by_stage[sname] = int(t.get("wall_sec") or t.get("elapsed_sec") or 0)
    gpu_stages = {
        "stage_m1_gen",
        "stage_m2_gen",
        "stage_m1_mpnn",
        "stage_m1_af3",
        "stage_m2_solmpnn",
        "stage_m2_af3",
        "stage_m2_ladder_scores",
        "stage_m2_ladder_af3",
    }
    cpu_stages = {
        "stage_m1_prep",
        "stage_m2_prep",
        "stage_m1_collect_pregraft_cpu",
        "stage_m2_gates_cpu",
        "stage_m1_graft",
        "stage_m2_ladder_prep",
        "stage_report",
    }
    gpu_wall_s = sum(v for k, v in latest_by_stage.items() if k in gpu_stages)
    cpu_wall_s = sum(v for k, v in latest_by_stage.items() if k in cpu_stages)
    unique_wall_s = sum(latest_by_stage.values())

    stage_rows = [
        {"track": "M1", "stage": "m1_mpnn_total", "count": len(m1_mpnn), "pass_count": sum(int(r.get("hygiene_000_ok") or 0) for r in m1_mpnn)},
        {"track": "M1", "stage": "m1_graft_total", "count": len(m1_graft), "pass_count": sum(int(r.get("graft_pass") or 0) for r in m1_graft)},
        {"track": "M1", "stage": "m1_af3_scored", "count": len(m1_master), "pass_count": sum(1 for r in m1_master if float(r.get("pos_ipTM") or 0.0) >= 0.50)},
        {"track": "M2", "stage": "m2_gates_total", "count": len(m2_gates), "pass_count": sum(int(r.get("m2_gates_pass") or 0) for r in m2_gates)},
        {"track": "M2", "stage": "m2_af3_total", "count": len(m2_af3), "pass_count": sum(int(r.get("m2_af3_pass") or 0) for r in m2_af3)},
        {"track": "M2", "stage": "m2_ladder_all_muts", "count": len(m2_all_muts), "pass_count": len(m2_all_muts)},
        {"track": "M2", "stage": "m2_ladder_rungs", "count": len(m2_ladder), "pass_count": sum(int(r.get("af3_pose_preserved_ok") or 0) for r in m2_ladder)},
    ]
    gb.write_tsv(run / "stage_summary.tsv", stage_rows)

    summary = {
        "run_dir": str(run),
        "total_wall_sec": total_wall_s,
        "timings_all_rows_sec": total_wall_s,
        "unique_stage_wall_sec": unique_wall_s,
        "gpu_stage_wall_sec": gpu_wall_s,
        "overlapped_cpu_wall_sec": cpu_wall_s,
        "total_wall_gpu_h_est": round(gpu_wall_s / 3600.0, 4),
        "timings_all_rows_gpu_h_est": round(total_wall_s / 3600.0, 4),
        "m1": {
            "n_mpnn": len(m1_mpnn),
            "n_graft": len(m1_graft),
            "n_graft_pass": sum(int(r.get("graft_pass") or 0) for r in m1_graft),
            "n_af3": len(m1_master),
            "by_quadrant": {
                f"{opt}_{arm}": {
                    "n_af3": sum(1 for r in m1_master if r.get("target_option") == opt and r.get("gen_arm") == arm),
                    "max_pos_ipTM": max([float(r.get("pos_ipTM") or 0.0) for r in m1_master if r.get("target_option") == opt and r.get("gen_arm") == arm] or [0.0]),
                    "max_delta_neg1": max([float(r.get("delta_vs_neg1") or 0.0) for r in m1_master if r.get("target_option") == opt and r.get("gen_arm") == arm] or [0.0]),
                }
                for opt in ("opt1a", "opt1b")
                for arm in ("arm1a_rfd4", "arm1b_complexa")
            },
        },
        "m2": {
            "n_backbones": len(m2_gates),
            "n_full_bare_0clash": sum(int(r.get("full_bare_ok") or 0) for r in m2_gates),
            "n_reglyco_pass": sum(int(r.get("reglyco_ok") or 0) for r in m2_gates),
            "n_directed_term_pass": sum(int(r.get("directed_term_ok") or 0) for r in m2_gates),
            "n_gates_pass": sum(int(r.get("m2_gates_pass") or 0) for r in m2_gates),
            "n_af3_scored": len(m2_af3),
            "n_af3_pass": sum(int(r.get("m2_af3_pass") or 0) for r in m2_af3),
            "n_ladder_all_muts": len(m2_all_muts),
            "n_ladder_rungs": len(m2_ladder),
        },
    }
    _write_json(run / "wave10_dryrun_summary.json", summary)
    LOG.info("stage_report complete -> %s", run / "wave10_dryrun_summary.json")
    return 0


# ---------------- CLI ----------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("stage_m1_prep")
    p1.add_argument("--run", default=DEFAULT_RUN_DIR)
    p1.add_argument("--arm2-a3g3f-cif", default=DEFAULT_ARM2_A3G3F_CIF)
    p1.add_argument("--mode", choices=["all", "rfd4", "complexa"], default="all")
    p1.set_defaults(func=cmd_stage_m1_prep)

    p1c = sub.add_parser("stage_m1_collect_gen")
    p1c.add_argument("--run", default=DEFAULT_RUN_DIR)
    p1c.set_defaults(func=cmd_stage_m1_collect_gen)

    p1m = sub.add_parser("stage_m1_mpnn")
    p1m.add_argument("--run", default=DEFAULT_RUN_DIR)
    p1m.set_defaults(func=cmd_stage_m1_mpnn)

    p1g = sub.add_parser("stage_m1_graft")
    p1g.add_argument("--run", default=DEFAULT_RUN_DIR)
    p1g.add_argument("--arm2-a3g3f-cif", default=DEFAULT_ARM2_A3G3F_CIF)
    p1g.add_argument("--input-tsv", default="")
    p1g.add_argument("--out-tsv", default="")
    p1g.add_argument("--skip-shortlist", action="store_true")
    p1g.set_defaults(func=cmd_stage_m1_graft)

    p1a = sub.add_parser("stage_m1_af3")
    p1a.add_argument("--run", default=DEFAULT_RUN_DIR)
    p1a.add_argument("--jax-cache-dir", default=DEFAULT_JAX_CACHE)
    p1a.set_defaults(func=cmd_stage_m1_af3)

    p2p = sub.add_parser("stage_m2_prep")
    p2p.add_argument("--run", default=DEFAULT_RUN_DIR)
    p2p.add_argument("--arm2-a3g3f-cif", default=DEFAULT_ARM2_A3G3F_CIF)
    p2p.set_defaults(func=cmd_stage_m2_prep)

    p2g = sub.add_parser("stage_m2_gates")
    p2g.add_argument("--run", default=DEFAULT_RUN_DIR)
    p2g.add_argument("--arm2-a3g3f-cif", default=DEFAULT_ARM2_A3G3F_CIF)
    p2g.add_argument("--full-bare-cif", default=DEFAULT_FULL_BARE_CIF)
    p2g.add_argument("--reglyco-bin", default=DEFAULT_REGLYCO_BIN)
    p2g.add_argument("--reglyco-glycans", default=DEFAULT_REGLYCO_GLYCANS)
    p2g.add_argument("--reglyco-cache", default=DEFAULT_REGLYCO_CACHE)
    p2g.set_defaults(func=cmd_stage_m2_gates)

    p2s = sub.add_parser("stage_m2_solmpnn")
    p2s.add_argument("--run", default=DEFAULT_RUN_DIR)
    p2s.set_defaults(func=cmd_stage_m2_solmpnn)

    p2a = sub.add_parser("stage_m2_af3")
    p2a.add_argument("--run", default=DEFAULT_RUN_DIR)
    p2a.add_argument("--arm2-a3g3f-cif", default=DEFAULT_ARM2_A3G3F_CIF)
    p2a.add_argument("--msa-json", default=DEFAULT_MSA_JSON)
    p2a.add_argument("--jax-cache-dir", default=DEFAULT_JAX_CACHE)
    p2a.set_defaults(func=cmd_stage_m2_af3)

    p2lp = sub.add_parser("stage_m2_ladder_prep")
    p2lp.add_argument("--run", default=DEFAULT_RUN_DIR)
    p2lp.set_defaults(func=cmd_stage_m2_ladder_prep)

    p2lt = sub.add_parser("stage_m2_ladder_tmol")
    p2lt.add_argument("--run", default=DEFAULT_RUN_DIR)
    p2lt.set_defaults(func=cmd_stage_m2_ladder_tmol)

    p2la = sub.add_parser("stage_m2_ladder_select_and_af3")
    p2la.add_argument("--run", default=DEFAULT_RUN_DIR)
    p2la.add_argument("--arm2-a3g3f-cif", default=DEFAULT_ARM2_A3G3F_CIF)
    p2la.add_argument("--msa-json", default=DEFAULT_MSA_JSON)
    p2la.add_argument("--jax-cache-dir", default=DEFAULT_JAX_CACHE)
    p2la.set_defaults(func=cmd_stage_m2_ladder_select_and_af3)

    p2lr = sub.add_parser("stage_m2_ladder_refresh_tables")
    p2lr.add_argument("--run", default=DEFAULT_RUN_DIR)
    p2lr.set_defaults(func=cmd_stage_m2_ladder_refresh_tables)

    pr = sub.add_parser("stage_report")
    pr.add_argument("--run", default=DEFAULT_RUN_DIR)
    pr.add_argument("--record-timing", action="store_true")
    pr.set_defaults(func=cmd_stage_report)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)sZ [%(name)s] %(levelname)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    logging.Formatter.converter = time.gmtime
    ap = build_parser()
    args = ap.parse_args(argv)
    seed_all(args.seed)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
