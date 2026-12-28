#!/usr/bin/env python3
"""Wave 12 Track 4B: Low-Noise Partial Diffusion + LigandMPNN + Rosetta HBNet/FastDesign Pipeline.

Builds deeply embedded, 0-BUNS polar-network glycan binders (`0` fold-class restrictions:
`alpha`, `beta`, and `alpha+beta` all allowed) from our cleanest metal-free composite/glyco scaffolds:
  1. `comp029_m02`          (`optc_composite_029_m02`, 119 aa, `alpha`, `BSA_prot ~ 700 A^2`)
  2. `comp025_rd02`         (`optc_composite_025_rd02`, 122 aa, `alpha`)
  3. `comp025_rd08`         (`optc_composite_025_rd08`, 122 aa, `alpha`)
  4. `a2_step26_anchored`   (`A2_step26`, 126 aa, `alpha+beta`, Sushi4-contacting anchors fixed)
  5. `a2_step26_unanchored` (`A2_step26`, 126 aa, `alpha+beta`, unanchored pocket+anchor loop relax)

Three deterministic, resumable (`.done_<stage>`) stages:
  - Stage 1 (Low-Noise Partial Diffusion, `T=10-20` steps out of `nsteps=60`):
      Authors AtomWorks annotated mmCIFs on intact `Sushi4-5 (549..726) + covalent A3G3F (C..N)`
      verified by `check_annotated_cif.py` (`0` errors, `0` notes, `0` forbidden warnings) and
      `inspect_cif.py`. Explicit `C_CRD` (`CoordinateGroup=0`) fixes `Sushi4-5` + `A3G3F` glycans +
      `Sushi4`-contacting anchor residues & fold core, while unfixing (`C_CRD=False`) ONLY the
      `A3G3F`-facing pocket loops (`~0.5-1.5 A` local adjustment). Runs under exclusive
      non-blocking `fcntl.flock` on `<DATA_ROOT>/tmp/wave12_gpu.lock` ONLY inside `--run`.
  - Stage 2 (Native-first `RFD4` / fallback `LigandMPNN` + parallel CPU Rosetta `HBNet` + `FastDesign`):
      Per W11-49, evaluates `RFD4-Proteina`'s native co-designed Chain `B` sequence PRIMARY,
      running `LigandMPNN` (`--pack_side_chains 1 --ligand_mpnn_use_atom_context 1
      --ligand_mpnn_use_side_chain_context 1 --omit_AA CP`, splitting `[:/]` multi-chain `.fa`
      with exact `id=K` -> `packed/*_packed_{K}_1.pdb`) ONLY when `0/0/0` hygiene fails or
      `--also-run-ligandmpnn` is enabled. Explicitly releases `wave12_gpu.lock` BEFORE launching
      CPU-only Rosetta `HBNet` (`monte_carlo=true`) + `FastDesign` (`disable_design="false"`,
      `MoveMapFactory` locking `Chain A` & non-pocket backbone) + `BuriedUnsatHbonds` across
      `--rosetta-workers` (default `32`, `CUDA_VISIBLE_DEVICES=""`) optimizing
      `hbond_sc + hbond_bb_sc + fa_elec`.
      Hard-gates:
        * `rosetta_ok == True` (Rosetta emitted >= 1 clean output PDB)
        * `0 Cys / 0 Pro / 0 N-X-S/T` sequon (`hygiene_000 == "0/0/0"`)
        * `BUNS_gly_OH == 0`
        * `>= 1` 2nd-shell buttress (`8 A` glycan shell H-bonding `<= 3.2 A` to 1st-shell polar res)
        * `>= 1` CH-pi Trp/Tyr face (`3.2-4.6 A`)
        * `FullBare == 0` (`< 3.0 A` vs full-length bare Factor C)
        * `BSA_prot in [450, 850] A^2`
  - Stage 3 (Isolated Colab `<= 512`-token `AF3` validation bundle under `<run_dir>/colab_l4/`):
      Emits strictly AF3 JSONs (`Sushi4-5 + N624` and `Sushi4-5 + bare`, `0` manifest JSONs inside
      `colab_l4/`) plus `colab_l4_jobs.json` and `track4_de_seeds.json` outside `colab_l4/`.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
DESIGN_DIR = REPO_ROOT / "scripts" / "design"
COLAB_DIR = REPO_ROOT / "scripts" / "colab"
GLYCO_SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
for _p in (str(HALL_DIR), str(DESIGN_DIR), str(COLAB_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_common as cc  # noqa: E402
import colab_optionC_m2_worker as worker  # noqa: E402
import n624_wave10_batch1_fusion as b1  # noqa: E402
import prep_wave11_optionC_stageC0 as c0  # noqa: E402
import run_wave11_optionC_colab as optc  # noqa: E402
import run_wave11_phase3_final_val as fv  # noqa: E402
from af3_hall import polar_energy, predictor, proposals, structure  # noqa: E402
from af3_hall.scoring import AA3_TO_1  # noqa: E402

AA1_TO_3: dict[str, str] = {v: k for k, v in AA3_TO_1.items()}
POLAR_RESNAMES: frozenset[str] = frozenset(
    {"ASP", "GLU", "HIS", "LYS", "ASN", "GLN", "ARG", "SER", "THR", "TYR", "TRP"}
)

A3G3F_CHAINS: tuple[str, ...] = tuple("CDEFGHIJKLMN")
A3G3F_TOKEN_COUNT = 146  # 146 heavy atoms (each glycan heavy atom = 1 token in AF3)
SUSHI45_START_1BASED = 549
SUSHI45_END_1BASED = 726
SUSHI45_LOCAL_N624_1BASED = 599 - SUSHI45_START_1BASED + 1  # 51 (mature full994 pos 599 == UniProt N624)
# Rigid Sushi4 disulfide-pinned core (excludes floppy 620..632 C-terminal tail when Sushi5 is absent)
SUSHI4_CORE_LOCAL_RANGE = (10, 65)
SUSHI4_CORE_FULL_RANGE = (558, 613)

# Canonical `work` HPC paths
DEFAULT_RUN_DIR = Path("<DATA_ROOT>/pd/runs/wave12_track4_partial_diff_hbnet")
DEFAULT_GPU_LOCK_PATH = Path("<DATA_ROOT>/tmp/wave12_gpu.lock")
DEFAULT_WORK_TMP_DIR = Path("<DATA_ROOT>/tmp")
DEFAULT_RFD4_DIR = Path("<DATA_ROOT>/pd/tools/rfd4_proteina")
DEFAULT_RFD4_PY = Path("<DATA_ROOT>/miniforge3/envs/rfd4/bin/python")
DEFAULT_RFD4_GEN = Path("<DATA_ROOT>/miniforge3/envs/rfd4/bin/rfd4-generate")
DEFAULT_RFD4_DATA = Path("<DATA_ROOT>/pd/weights/rfd4_proteina/data_path")
DEFAULT_HF_HOME = Path("<DATA_ROOT>/hf_cache")
DEFAULT_CHECK_SCRIPT = DEFAULT_RFD4_DIR / "skills/rfd4-proteina-annotated-cif/scripts/check_annotated_cif.py"
DEFAULT_INSPECT_SCRIPT = DEFAULT_RFD4_DIR / "skills/rfd4-proteina-annotated-cif/scripts/inspect_cif.py"

DEFAULT_MPNN_PY = Path("<DATA_ROOT>/miniforge3/envs/mpnn/bin/python")
DEFAULT_MPNN_DIR = Path("<DATA_ROOT>/pd/tools/LigandMPNN")
DEFAULT_LIG_MPNN_CKPT = Path("<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_v_32_010_25.pt")
DEFAULT_SC_MPNN_CKPT = Path("<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_sc_v_32_002_16.pt")

DEFAULT_ROSETTA_SCRIPTS_BIN = Path(
    "/opt/soft/rosetta/rosetta_bin_linux_2021.16.61629_bundle/main/source/bin/rosetta_scripts.mpi.linuxgccrelease"
)
DEFAULT_ROSETTA_SCORE_BIN = Path(polar_energy.DEFAULT_ROSETTA_SCORE_BIN)
DEFAULT_ROSETTA_DB = Path("/opt/soft/rosetta/rosetta_bin_linux_2021.16.61629_bundle/main/database")

DEFAULT_FULL_BARE_CIF = Path("<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_model.cif")
DEFAULT_FULL_BARE_JSON = Path("<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_data.json")
DEFAULT_LOCAL_FULL_BARE_CIF = REPO_ROOT / "colab" / "inputs" / "full_bare_model.cif"

# Canonical intact Sushi4-5 + covalently connected A3G3F reference + scaffold sources
DEFAULT_WT_LECTIN_CIF = REPO_ROOT / "glyco_binders" / "inputs" / "wave11_optionC_stageC0" / "wt_lectin-gal3c-de_g08_c08_full994_a3g3f_s1.cif"
COMP1_ROOT = REPO_ROOT / "glyco_binders" / "results" / "wave11_optionC_shards" / "comp1" / "raw_colab_out"
MOVE3_CIFS_LOCAL = REPO_ROOT / "glyco_binders" / "results" / "wave12_move3_branchA" / "cifs"
DEFAULT_029_BB_CIF = COMP1_ROOT / "backbones_composite" / "optc_composite_029.cif"
DEFAULT_029_M02_APO_PDB = COMP1_ROOT / "apo_composite" / "optc_composite_029_m02_apo.pdb"
DEFAULT_029_M02_WORK_APO_CIF = Path(
    "<DATA_ROOT>/pd/runs/wave12_move3_af3_screen/pass1_apo/optc_composite_029_m02/"
    "optc_composite_029_m02_apo_s101/optc_composite_029_m02_apo_s101_model.cif"
)
DEFAULT_025_BB_CIF = COMP1_ROOT / "backbones_composite" / "optc_composite_025.cif"
DEFAULT_025_RD02_WORK_PDB = Path(
    "<DATA_ROOT>/pd/runs/wave12_comp1_redesign/mpnn_out/optc_composite_025/packed/optc_composite_025_packed_7_1.pdb"
)
DEFAULT_025_RD08_WORK_PDB = Path(
    "<DATA_ROOT>/pd/runs/wave12_comp1_redesign/mpnn_out/optc_composite_025/packed/optc_composite_025_packed_8_1.pdb"
)
DEFAULT_025_RD02_LOCAL_CIF = MOVE3_CIFS_LOCAL / "optc_composite_025_rd02_full994_n624_s101_model.cif"
DEFAULT_A2_STEP26_WORK_CIF = Path(
    "<DATA_ROOT>/pd/runs/wave11_optionA_final_val/part1_sushi4/A2_step26/s101/glyco/a2_step26_s101_glyco_model.cif"
)
DEFAULT_A2_STEP26_CIF = (
    REPO_ROOT
    / "glyco_binders"
    / "results"
    / "wave11_optionA_final_val"
    / "part1_sushi4"
    / "A2_step26"
    / "s101"
    / "glyco"
    / "a2_step26_s101_glyco_model.cif"
)

# Verified 0/0/0 starting sequences (matching wave12_comp1_redesign & Track 4 DE)
SEQ_029_M02 = (
    "MEQVEYIKKLEEEYKKTLTEEEQVTFTRFVNFFIELLEQNKHVHFSKEELKLLMDSLDYIVRE"
    "DAEASELLTKSIEAYKQEKYDEAIAYLQELERKHSQYSFLAGTLINLIEEVKKKKQ"
)
SEQ_025_RD02 = (
    "SLSEKLEEMRKKSKAVKDWKYLLLMLAYDHYTKKYYVSAYGFETLEEALEYLEVLKELLKTER"
    "VGSTLLRAAIIKMSTEEIKKIMKQFSDWESRKWFDTLEEAQAFFDELVAKGELVYYEEY"
)
SEQ_025_RD08 = (
    "SLSEQLEELRAKAKAVKDWKYLLLWLYYDHWTKKYAVSALAFETLEEALEYLELTKKLLEEEV"
    "VGATLLRAAIIKMSTEKIEEIMKQFKDWESRKWFDTLEEAQAFFDSLVAQGELVYYEDY"
)
SEQ_A2_STEP26 = (
    "AKKIALVLTADATRAQAELTIELLQKQGKEIVIVTNNYASTLATAKELAAKYNIDLHVANSDW"
    "AEAVTATVLSLKGDGAIVFGNWGGSAAIVAQLRAAGIATIRISDEDTDAQVRAKVDALIAQIE"
)

RFD4_NSTEPS_DEFAULT = 60
DEFAULT_PARTIAL_STEPS = 15  # 15 / 60 = 0.25 (inside T=10..20 low-noise partial diffusion)
DEFAULT_N_BACKBONES = 16
DEFAULT_BATCH_SIZE = 8
DEFAULT_ROSETTA_WORKERS = 32
BS_LADDER: tuple[int, ...] = (8, 4, 2, 1)

FORBIDDEN_CHECKER_CODES: frozenset[str] = frozenset(
    {
        "formal_charge_unknown",
        "formal_charge_absent",
        "res_id_gap",
        "polymer_atoms_missing",
        "metal_no_bonds",
        "metal_bonds_not_coordination",
        "metal_missing_intra_residue_bonds",
        "struct_conn_absent",
        "struct_conn_absent_bonds_inferred",
        "no_bonds",
        "pipeline_error",
        "pipeline",
    }
)

HARD_GATES: dict[str, Any] = {
    "buns_gly_oh_max": 0,
    "min_second_shell_buttresses": 1,
    "second_shell_dist_A": 8.0,
    "first_shell_dist_A": 4.5,
    "min_ch_pi_trp_tyr": 1,
    "ch_pi_min_dist_A": 3.2,
    "ch_pi_max_dist_A": 4.6,
    "full_bare_cutoff_A": 3.0,
    "full_bare_clash_max": 0,
    "bsa_prot_min_A2": 450.0,
    "bsa_prot_max_A2": 850.0,
    "pocket_ca_rmsd_max_A": 2.5,
    "fixed_ca_rmsd_max_A": 0.6,
}

SCAFFOLD_SPECS: dict[str, dict[str, Any]] = {
    "comp029_m02": {
        "scaffold_id": "comp029_m02",
        "source_label": "comp1/optc_composite_029_m02",
        "fold_class": "alpha",
        "anchored_to_sushi45": True,
        "seed_offset": 100,
        "sequence": SEQ_029_M02,
    },
    "comp025_rd02": {
        "scaffold_id": "comp025_rd02",
        "source_label": "wave12_comp1_redesign/optc_composite_025_rd02",
        "fold_class": "alpha",
        "anchored_to_sushi45": True,
        "seed_offset": 200,
        "sequence": SEQ_025_RD02,
    },
    "comp025_rd08": {
        "scaffold_id": "comp025_rd08",
        "source_label": "wave12_comp1_redesign/optc_composite_025_rd08",
        "fold_class": "alpha",
        "anchored_to_sushi45": True,
        "seed_offset": 300,
        "sequence": SEQ_025_RD08,
    },
    "a2_step26_anchored": {
        "scaffold_id": "a2_step26_anchored",
        "source_label": "wave11_optionA_final_val/A2_step26_anchored",
        "fold_class": "alpha+beta",
        "anchored_to_sushi45": True,
        "seed_offset": 400,
        "sequence": SEQ_A2_STEP26,
    },
    "a2_step26_unanchored": {
        "scaffold_id": "a2_step26_unanchored",
        "source_label": "wave11_optionA_final_val/A2_step26_unanchored",
        "fold_class": "alpha+beta",
        "anchored_to_sushi45": False,
        "seed_offset": 500,
        "sequence": SEQ_A2_STEP26,
    },
}

# Aromatic CH-pi + polar H-bond pocket bias + strict 0 Cys / 0 Pro + N:-2.5 anti-sequon
LIGANDMPNN_POLAR_BIAS = "C:-100,P:-100,N:-2.5,W:1.8,Y:1.5,Q:0.8,E:0.6,D:0.6,S:0.6,T:0.6,A:-0.5"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    print(f"[{_utc_now()}] [w12-t4b] {msg}", flush=True)


def _default_tmp_dir() -> Path | None:
    if DEFAULT_WORK_TMP_DIR.exists() and os.access(DEFAULT_WORK_TMP_DIR, os.W_OK):
        return DEFAULT_WORK_TMP_DIR
    return None


def _extract_chain_ca(ch: structure.ChainAtoms, lo: int | None = None, hi: int | None = None) -> np.ndarray:
    pts: list[np.ndarray] = []
    for idx, (an, r_idx) in enumerate(zip(ch.atom_names, ch.atom_res)):
        if an.strip() != "CA":
            continue
        rid = int(ch.resids[r_idx])
        if lo is not None and rid < lo:
            continue
        if hi is not None and rid > hi:
            continue
        pts.append(ch.xyz[idx])
    return np.asarray(pts, dtype=np.float64).reshape((-1, 3))


def _chain_to_residue_list(
    ch: structure.ChainAtoms,
    *,
    lo: int | None = None,
    hi: int | None = None,
    renumber_from: int | None = None,
    transform: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> list[tuple[int, str, list[tuple[str, str, np.ndarray]]]]:
    out: list[tuple[int, str, list[tuple[str, str, np.ndarray]]]] = []
    seq_idx = 0
    for r_idx, (rname, rid) in enumerate(zip(ch.resnames, ch.resids)):
        rnum = int(rid)
        if lo is not None and rnum < lo:
            continue
        if hi is not None and rnum > hi:
            continue
        seq_idx += 1
        out_rid = (renumber_from + seq_idx - 1) if renumber_from is not None else rnum
        atoms_r: list[tuple[str, str, np.ndarray]] = []
        for idx in np.nonzero(ch.atom_res == r_idx)[0]:
            el = str(ch.elements[idx]).strip().upper()
            if el == "H":
                continue
            xyz = ch.xyz[idx]
            if transform is not None:
                rot, mc, tc = transform
                xyz = (xyz - mc) @ rot + tc
            atoms_r.append((el, str(ch.atom_names[idx]).strip(), xyz))
        out.append((out_rid, str(rname).strip().upper(), atoms_r))
    return out


def _split_intact_a3g3f_chains(cx_wt: structure.ComplexCoords) -> dict[str, structure.ChainAtoms]:
    """Extract covalently intact 12-sugar A3G3F chains (`C..N`) from `wt_lectin` Chain `G` (or existing `C..N`)."""
    if all(cid in cx_wt.glycan_chains for cid in A3G3F_CHAINS):
        return {cid: cx_wt.glycan_chains[cid] for cid in A3G3F_CHAINS}
    ch_g = cx_wt.all_chains["G"]
    out: dict[str, structure.ChainAtoms] = {}
    for s_idx, gcid in enumerate(c0.A3G3F_CHAIN_IDS):
        am = np.nonzero(ch_g.atom_res == s_idx)[0]
        if len(am) == 0:
            raise RuntimeError(f"Missing sugar {s_idx} ({gcid}) in intact A3G3F reference")
        out[gcid] = structure.ChainAtoms(
            chain_id=gcid,
            resnames=[str(ch_g.resnames[s_idx]).strip().upper()],
            resids=[1],
            atom_names=[str(ch_g.atom_names[i]).strip() for i in am],
            elements=[str(ch_g.elements[i]).strip().upper() for i in am],
            xyz=ch_g.xyz[am],
            atom_res=np.zeros(len(am), dtype=np.int64),
        )
    return out


def _thread_seq_onto_template_residues(
    template_res: Sequence[tuple[int, str, Sequence[tuple[str, str, np.ndarray]]]],
    target_seq: str,
) -> list[tuple[int, str, list[tuple[str, str, np.ndarray]]]]:
    """Thread `target_seq` onto backbone/conserved residues (local fallback when `work` packed PDB is absent)."""
    seq = target_seq.strip().upper()
    if len(template_res) != len(seq):
        raise ValueError(f"Template length {len(template_res)} != target_seq length {len(seq)}")
    out: list[tuple[int, str, list[tuple[str, str, np.ndarray]]]] = []
    for (rid, rname, atoms_r), aa1 in zip(template_res, seq):
        target_r3 = AA1_TO_3[aa1]
        if target_r3 == rname:
            out.append((rid, rname, [(el, an, np.asarray(xyz, dtype=np.float64)) for el, an, xyz in atoms_r]))
            continue
        bb_keep = ("N", "CA", "C", "O") if target_r3 == "GLY" else ("N", "CA", "C", "O", "CB")
        kept = [(el, an, np.asarray(xyz, dtype=np.float64)) for el, an, xyz in atoms_r if an in bb_keep]
        if target_r3 != "GLY" and not any(an == "CB" for _el, an, _xyz in kept):
            ca_xyz = next((xyz for _el, an, xyz in kept if an == "CA"), None)
            if ca_xyz is not None:
                kept.append(("C", "CB", ca_xyz + np.array([1.2, 0.9, 0.0], dtype=np.float64)))
        out.append((rid, target_r3, kept))
    return out


def _write_standard_cif_complex(
    out_cif: Path,
    *,
    target_residues: Sequence[tuple[int, str, Sequence[tuple[str, str, np.ndarray]]]],
    binder_residues: Sequence[tuple[int, str, Sequence[tuple[str, str, np.ndarray]]]],
    glycan_chains: dict[str, structure.ChainAtoms],
    glycan_transform: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    block_name: str = "track4b_complex",
) -> dict[str, Any]:
    """Write standard clean mmCIF (`A`=Sushi4-5, `B`=binder, `C..N`=12 A3G3F sugars + `_struct_conn`)."""
    lines: list[str] = [
        f"data_{block_name}",
        "#",
        f"_entry.id {block_name}",
        "#",
        "loop_",
        "_struct_conn.id",
        "_struct_conn.conn_type_id",
        "_struct_conn.pdbx_value_order",
        "_struct_conn.ptnr1_label_asym_id",
        "_struct_conn.ptnr1_auth_asym_id",
        "_struct_conn.ptnr1_label_comp_id",
        "_struct_conn.ptnr1_label_seq_id",
        "_struct_conn.ptnr1_auth_seq_id",
        "_struct_conn.ptnr1_label_atom_id",
        "_struct_conn.ptnr2_label_asym_id",
        "_struct_conn.ptnr2_auth_asym_id",
        "_struct_conn.ptnr2_label_comp_id",
        "_struct_conn.ptnr2_label_seq_id",
        "_struct_conn.ptnr2_auth_seq_id",
        "_struct_conn.ptnr2_label_atom_id",
    ]
    for idx_b, (c1, seq1_id, a1, comp1, c2, a2, comp2) in enumerate(c0.A3G3F_COVALENT_BONDS, start=1):
        s1 = str(seq1_id) if seq1_id is not None else "1"
        lines.append(f"covale{idx_b} covale sing {c1} {c1} {comp1} {s1} {s1} {a1} {c2} {c2} {comp2} 1 1 {a2}")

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
            "_atom_site.auth_atom_id",
            "_atom_site.pdbx_PDB_model_num",
        ]
    )
    aid = 1
    for ent_id, chain_id, res_list in ((1, "A", target_residues), (2, "B", binder_residues)):
        for rnum, rname, atoms_r in res_list:
            for el, aname, xyz in atoms_r:
                lines.append(
                    f"ATOM {aid} {el} {aname} . {rname} {chain_id} {ent_id} {rnum} ? "
                    f"{float(xyz[0]):.3f} {float(xyz[1]):.3f} {float(xyz[2]):.3f} "
                    f"1.00 20.00 0 {rnum} {rname} {chain_id} {aname} 1"
                )
                aid += 1

    ent_id = 3
    for gcid in A3G3F_CHAINS:
        gch = glycan_chains.get(gcid)
        if gch is None or len(gch.xyz) == 0:
            continue
        rname = str(gch.resnames[0]).strip().upper()
        for i in range(len(gch.xyz)):
            el = str(gch.elements[i]).strip().upper()
            if el == "H":
                continue
            aname = str(gch.atom_names[i]).strip()
            xyz = gch.xyz[i]
            if glycan_transform is not None:
                rot, mc, tc = glycan_transform
                xyz = (xyz - mc) @ rot + tc
            lines.append(
                f"HETATM {aid} {el} {aname} . {rname} {gcid} {ent_id} . ? "
                f"{float(xyz[0]):.3f} {float(xyz[1]):.3f} {float(xyz[2]):.3f} "
                f"1.00 20.00 0 1 {rname} {gcid} {aname} 1"
            )
            aid += 1
        ent_id += 1

    lines.append("#")
    out_cif.parent.mkdir(parents=True, exist_ok=True)
    out_cif.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "cif_path": str(out_cif),
        "n_target_residues": len(target_residues),
        "n_binder_residues": len(binder_residues),
        "n_glycan_chains": len([c for c in A3G3F_CHAINS if c in glycan_chains]),
        "total_atoms": aid - 1,
    }


def _detect_pocket_and_anchor_resids(
    cx: structure.ComplexCoords,
    *,
    anchored: bool = True,
    gly_dist_A: float = 6.0,
    prot_dist_A: float = 5.5,
) -> dict[str, list[int]]:
    """Identify A3G3F-facing pocket loops (unfixed in partial diff) vs Sushi4-5-contacting anchor residues."""
    b_ch = cx.binder
    t_ch = cx.target
    g_parts = [cx.glycan_chains[c].xyz for c in A3G3F_CHAINS if c in cx.glycan_chains and len(cx.glycan_chains[c].xyz) > 0]
    g_xyz = np.vstack(g_parts) if g_parts else np.zeros((0, 3), dtype=np.float64)

    all_b_res = sorted({int(r) for r in b_ch.resids})
    gly_res: set[int] = set()
    if len(g_xyz) > 0 and len(b_ch.xyz) > 0:
        d_bg = np.linalg.norm(b_ch.xyz[:, None, :] - g_xyz[None, :, :], axis=-1)
        for i in np.flatnonzero(np.min(d_bg, axis=1) <= float(gly_dist_A)):
            gly_res.add(int(b_ch.resids[b_ch.atom_res[i]]))

    prot_res: set[int] = set()
    if len(t_ch.xyz) > 0 and len(b_ch.xyz) > 0:
        d_bt = np.linalg.norm(b_ch.xyz[:, None, :] - t_ch.xyz[None, :, :], axis=-1)
        for i in np.flatnonzero(np.min(d_bt, axis=1) <= float(prot_dist_A)):
            prot_res.add(int(b_ch.resids[b_ch.atom_res[i]]))

    if not gly_res:
        raise RuntimeError("Detected 0 A3G3F-facing pocket residues on binder Chain B!")

    if anchored:
        # Keep pure Sushi4-contacting anchors fixed; partially diffuse ONLY A3G3F-facing pocket loops
        sushi_anchors = sorted(prot_res - gly_res)
        pocket_loops = sorted(gly_res)
    else:
        # Unanchored mode: unfix both A3G3F-facing loops AND Sushi4-facing loops to allow protein-neck expansion
        sushi_anchors = []
        pocket_loops = sorted(gly_res | prot_res)

    pocket_set = set(pocket_loops)
    fixed_binder = [r for r in all_b_res if r not in pocket_set]
    return {
        "all_binder_resids": all_b_res,
        "pocket_loop_resids": pocket_loops,
        "sushi_anchor_resids": sushi_anchors,
        "fixed_binder_resids": fixed_binder,
        "prot_contact_resids": sorted(prot_res),
    }


def _resolve_first_existing(*candidates: Path) -> Path:
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(f"None of candidate paths exist: {[str(c) for c in candidates]}")


def prepare_scaffold_raw_complex_cif(
    scaffold_id: str,
    *,
    out_dir: Path,
    wt_lectin_cif: Path = DEFAULT_WT_LECTIN_CIF,
    bb029_cif: Path = DEFAULT_029_BB_CIF,
    apo029_pdb: Path = DEFAULT_029_M02_APO_PDB,
    bb025_cif: Path = DEFAULT_025_BB_CIF,
    packed025_rd02_work_pdb: Path = DEFAULT_025_RD02_WORK_PDB,
    packed025_rd08_work_pdb: Path = DEFAULT_025_RD08_WORK_PDB,
    rd025_local_cif: Path = DEFAULT_025_RD02_LOCAL_CIF,
    a2_cif: Path = DEFAULT_A2_STEP26_CIF,
    full_bare_cif: Path = DEFAULT_LOCAL_FULL_BARE_CIF,
) -> dict[str, Any]:
    """Prepare complete, 0-incomplete-SER, intact-glycan, 0/0/0 sequence raw complex CIF + partial-diff masks."""
    if scaffold_id not in SCAFFOLD_SPECS:
        raise ValueError(f"Unknown scaffold_id {scaffold_id!r}; expected one of {sorted(SCAFFOLD_SPECS)}")
    spec = SCAFFOLD_SPECS[scaffold_id]
    anchored = bool(spec["anchored_to_sushi45"])

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_cif = out_dir / f"{scaffold_id}_raw_complex.cif"

    cx_wt = structure.load_structure(wt_lectin_cif, target_chain="A", binder_chain="B")
    intact_gly = _split_intact_a3g3f_chains(cx_wt)
    target_res = _chain_to_residue_list(cx_wt.target, lo=SUSHI45_START_1BASED, hi=SUSHI45_END_1BASED)
    s4_core_lo, s4_core_hi = SUSHI4_CORE_FULL_RANGE

    if scaffold_id == "comp029_m02":
        cx_bb = structure.load_structure(bb029_cif, target_chain="A", binder_chain="B")
        m02_path = _resolve_first_existing(apo029_pdb, DEFAULT_029_M02_WORK_APO_CIF)
        cx_m02 = structure.load_structure(m02_path, target_chain="A", binder_chain="A")
        # Map AF3 m02 fold -> comp1 bb029 binder frame -> intact wt_lectin Sushi4 core (558..613)
        r1, m1, t1 = structure.kabsch_align(_extract_chain_ca(cx_m02.target), _extract_chain_ca(cx_bb.binder))
        r2, m2, t2 = structure.kabsch_align(
            _extract_chain_ca(cx_bb.target, s4_core_lo, s4_core_hi),
            _extract_chain_ca(cx_wt.target, s4_core_lo, s4_core_hi),
        )
        b_stage1 = _chain_to_residue_list(cx_m02.target, renumber_from=1, transform=(r1, m1, t1))
        binder_res = [
            (rid, rn, [(el, an, (xyz - m2) @ r2 + t2) for el, an, xyz in atms])
            for rid, rn, atms in b_stage1
        ]
        gly_chains = intact_gly
        gly_tf = None
    elif scaffold_id in ("comp025_rd02", "comp025_rd08"):
        work_pk = packed025_rd02_work_pdb if scaffold_id == "comp025_rd02" else packed025_rd08_work_pdb
        if work_pk.exists():
            cx_pk = structure.load_structure(work_pk, target_chain="A", binder_chain="B")
            rot, mc, tc = structure.kabsch_align(
                _extract_chain_ca(cx_pk.target, s4_core_lo, s4_core_hi),
                _extract_chain_ca(cx_wt.target, s4_core_lo, s4_core_hi),
            )
            binder_res = _chain_to_residue_list(cx_pk.binder, renumber_from=1, transform=(rot, mc, tc))
        else:
            cx_bb = structure.load_structure(bb025_cif, target_chain="A", binder_chain="B")
            cx_rd = structure.load_structure(rd025_local_cif, target_chain="A", binder_chain="B")
            r1, m1, t1 = structure.kabsch_align(_extract_chain_ca(cx_rd.binder), _extract_chain_ca(cx_bb.binder))
            r2, m2, t2 = structure.kabsch_align(
                _extract_chain_ca(cx_bb.target, s4_core_lo, s4_core_hi),
                _extract_chain_ca(cx_wt.target, s4_core_lo, s4_core_hi),
            )
            b_stage1 = _chain_to_residue_list(cx_rd.binder, renumber_from=1, transform=(r1, m1, t1))
            binder_res = [
                (rid, rn, [(el, an, (xyz - m2) @ r2 + t2) for el, an, xyz in atms])
                for rid, rn, atms in b_stage1
            ]
            if scaffold_id == "comp025_rd08":
                binder_res = _thread_seq_onto_template_residues(binder_res, SEQ_025_RD08)
        gly_chains = intact_gly
        gly_tf = None
    else:
        # A2_step26: align rigid Sushi4 core (10..65 -> 558..613) and copy A:51 (CG,OD1,ND2) onto A:599 so ND2-C1 is exact
        a2_resolved = _resolve_first_existing(a2_cif, DEFAULT_A2_STEP26_WORK_CIF)
        cx_a2 = structure.load_structure(a2_resolved, target_chain="A", binder_chain="B")
        c_lo, c_hi = SUSHI4_CORE_LOCAL_RANGE
        rot, mc, tc = structure.kabsch_align(
            _extract_chain_ca(cx_a2.target, c_lo, c_hi),
            _extract_chain_ca(cx_wt.target, s4_core_lo, s4_core_hi),
        )
        r_a2_51 = next(i for i, rid in enumerate(cx_a2.target.resids) if int(rid) == SUSHI45_LOCAL_N624_1BASED)
        a2_51_sc = {
            cx_a2.target.atom_names[idx].strip(): (cx_a2.target.xyz[idx] - mc) @ rot + tc
            for idx in np.nonzero(cx_a2.target.atom_res == r_a2_51)[0]
        }
        target_res_a2: list[tuple[int, str, list[tuple[str, str, np.ndarray]]]] = []
        for rid, rname, atms in target_res:
            if rid == 599:
                target_res_a2.append(
                    (
                        rid,
                        rname,
                        [(el, an, a2_51_sc[an] if an in ("CG", "OD1", "ND2") and an in a2_51_sc else xyz) for el, an, xyz in atms],
                    )
                )
            else:
                target_res_a2.append((rid, rname, atms))
        target_res = target_res_a2
        binder_res = _chain_to_residue_list(cx_a2.binder, renumber_from=1, transform=(rot, mc, tc))
        gly_chains = cx_a2.glycan_chains
        gly_tf = (rot, mc, tc)

    # Verify zero incomplete SERs on Target Chain A and strict 0/0/0 binder sequence
    incomplete_ser = [
        rid
        for rid, rname, atoms_r in target_res
        if rname == "SER" and not {"N", "CA", "C", "O", "CB", "OG"}.issubset({an for _el, an, _xyz in atoms_r})
    ]
    if incomplete_ser:
        raise RuntimeError(f"{scaffold_id} target Sushi4-5 has incomplete SER residues: {incomplete_ser}")

    b_seq = "".join(AA3_TO_1.get(rname, "X") for _rid, rname, _atoms in binder_res)
    if b_seq != spec["sequence"]:
        raise RuntimeError(f"{scaffold_id} extracted sequence mismatch vs canonical spec sequence!")
    proposals.validate_binder_seq(b_seq, scaffold_id, exclude_aa="CP", forbid_sequon=True)

    cif_meta = _write_standard_cif_complex(
        raw_cif,
        target_residues=target_res,
        binder_residues=binder_res,
        glycan_chains=gly_chains,
        glycan_transform=gly_tf,
        block_name=scaffold_id,
    )

    cx_loaded = structure.load_structure(raw_cif, target_chain="A", binder_chain="B", glycan_chain_ids=A3G3F_CHAINS)
    masks = _detect_pocket_and_anchor_resids(cx_loaded, anchored=anchored)

    fb_resolved = full_bare_cif if full_bare_cif.exists() else DEFAULT_LOCAL_FULL_BARE_CIF
    full_bare_clashes = 0
    if fb_resolved.exists():
        smap = structure.load_full_bare_steric_map(
            fb_resolved, s4_range=optc.S4_ALIGN_RANGE, exclude_ranges=((549, 726),)
        )
        full_bare_clashes = int(
            _measure_full_bare(cx_loaded, smap, cutoff=HARD_GATES["full_bare_cutoff_A"])["full_bare_clash_atoms"]
        )

    buns_in = polar_energy.count_buns_gly_oh(cx_loaded, glycan_chains=A3G3F_CHAINS)
    bsa_in = polar_energy.compute_binder_target_bsa(cx_loaded)

    return {
        "scaffold_id": scaffold_id,
        "source_label": spec["source_label"],
        "fold_class": spec["fold_class"],
        "anchored_to_sushi45": anchored,
        "raw_complex_cif": str(raw_cif),
        "binder_seq": b_seq,
        "binder_len": len(b_seq),
        "hygiene_000": f"{b_seq.count('C')}/{b_seq.count('P')}/{proposals.sequon_count(b_seq)}",
        "incomplete_ser_count": len(incomplete_ser),
        "starting_bsa_prot_A2": bsa_in,
        "starting_buns_gly_oh": int(buns_in["n_buns_gly_oh"]),
        "starting_buried_polar_gly": int(buns_in["n_buried_polar_gly"]),
        "starting_full_bare_clashes": full_bare_clashes,
        **cif_meta,
        **masks,
    }


def build_atomworks_partial_diff_author_script(
    *,
    raw_complex_cif: Path,
    out_annotated_cif: Path,
    pocket_loop_resids: Sequence[int],
    sushi4_hotspots: Sequence[int] = c0.COMPOSITE_S4_HOTSPOTS_FULL_BARE,
) -> str:
    """Return AtomWorks authoring script setting C_CRD=True on A, C..N, & non-pocket/anchor B, False ONLY on pocket loops."""
    pocket_list = [int(r) for r in pocket_loop_resids]
    hot_list = [int(r) for r in sushi4_hotspots]
    return f"""
import json, pathlib, numpy as np
import biotite.structure.io.pdbx as pdbx
import rfproteina.conditions  # noqa: F401
from atomworks.io import parse
from atomworks.io.utils.annotator import ensure_annotations
from atomworks.io.utils.atom_array_plus import as_atom_array_plus
from atomworks.io.utils.io_utils import to_cif_file
from atomworks.ml.conditions import C_CRD, C_IDX, C_SEQ
from rfproteina.conditions import C_CRDGRP, C_HOT
from rfproteina.conditions_reporting import sync_index_groups
from rfproteina.utils.parse_presets import ANNOTATED_CIF, DISTILLATION

raw_cif = pathlib.Path({str(raw_complex_cif)!r})
out_cif = pathlib.Path({str(out_annotated_cif)!r})
out_cif.parent.mkdir(parents=True, exist_ok=True)

parsed = parse(str(raw_cif), config=DISTILLATION)
aa = as_atom_array_plus(parsed["assemblies"]["1"][0])
ensure_annotations(aa, "is_protein", "is_ligand", "is_res_start")

pocket_loops = {pocket_list!r}
fixed_mask = (aa.chain_id != "B") | (~np.isin(aa.res_id, pocket_loops))
C_CRD.set_annotation_from_ground_truth(aa, fixed_mask)
C_SEQ.set_annotation_from_ground_truth(aa, fixed_mask)
C_IDX.set_annotation(aa, np.ones(len(aa), dtype=bool))
hot_res = {hot_list!r}
C_HOT.set_annotation(
    aa,
    (aa.chain_id == "A") & np.isin(aa.res_id, hot_res) & (np.char.upper(aa.element.astype(str)) != "H"),
)
aa.set_annotation("charge", np.zeros(len(aa), dtype=int))
sync_index_groups(aa, preserve_manual_edits=True)

to_cif_file(aa, str(out_cif), save_standard_annotations=True, chain_disambiguation="chain_iid")
cf = pdbx.CIFFile.read(str(out_cif))
atom_site = cf.block["atom_site"]
fc = atom_site["pdbx_formal_charge"].as_array(str).copy()
fc = np.where(np.isin(fc, ["?", ".", ""]), "0", fc)
atom_site["pdbx_formal_charge"] = pdbx.CIFColumn(pdbx.CIFData(fc))
cf.write(str(out_cif))

reloaded = as_atom_array_plus(parse(str(out_cif), config=ANNOTATED_CIF)["assemblies"]["1"][0])
crd_count = int(C_CRD.mask(reloaded, default="generate").sum())
cg_arr = C_CRDGRP.annotation(reloaded, default="generate")
fc_after = pdbx.CIFFile.read(str(out_cif)).block["atom_site"]["pdbx_formal_charge"].as_array(str)
n_unknown_fc = int(np.sum(np.isin(fc_after, ["?", ".", ""])))

assert crd_count < len(reloaded), "Pocket loops must remain unfixed (C_CRD=False)!"
assert int((cg_arr == 1).sum()) == 0, "CoordinateGroup=1 (InternalCoordinate) must be 0!"
assert n_unknown_fc == 0, f"Found {{n_unknown_fc}} unknown '?' formal charges!"

print("ATOMWORKS_PARTIAL_JSON=" + json.dumps({{
    "out_cif": str(out_cif),
    "total_atoms": len(reloaded),
    "c_crd_fixed_atoms": crd_count,
    "unfixed_pocket_atoms": len(reloaded) - crd_count,
    "coord_group_1_atoms": int((cg_arr == 1).sum()),
    "n_unknown_formal_charges": n_unknown_fc,
}}))
""".lstrip()


def parse_checker_output(stdout_text: str) -> dict[str, Any]:
    """Parse `check_annotated_cif.py` stdout into structured violation counts."""
    codes_by_sev: dict[str, list[str]] = {"error": [], "warn": [], "note": []}
    for ln in stdout_text.splitlines():
        m = re.match(r"^\s*(ERROR|WARN|note)\s+\[([a-zA-Z0-9_]+)\]", ln)
        if m:
            sev = m.group(1).strip().lower()
            codes_by_sev.setdefault(sev, []).append(m.group(2).strip())
    m_sum = re.search(r"(\d+)\s+error\(s\),\s+(\d+)\s+warning\(s\),\s+(\d+)\s+note\(s\)", stdout_text)
    n_err = int(m_sum.group(1)) if m_sum else len(codes_by_sev["error"])
    n_warn = int(m_sum.group(2)) if m_sum else len(codes_by_sev["warn"])
    n_note = int(m_sum.group(3)) if m_sum else len(codes_by_sev["note"])
    all_codes = codes_by_sev["error"] + codes_by_sev["warn"] + codes_by_sev["note"]
    forbidden_hits = sorted(set(all_codes) & FORBIDDEN_CHECKER_CODES)
    return {
        "n_errors": n_err,
        "n_warnings": n_warn,
        "n_notes": n_note,
        "codes_by_severity": codes_by_sev,
        "forbidden_hits": forbidden_hits,
        "clean_pass": (n_err == 0) and (n_note == 0) and (len(forbidden_hits) == 0),
    }


def build_rfd4_runtime_env(
    *,
    rfd4_dir: Path = DEFAULT_RFD4_DIR,
    rfd4_data: Path = DEFAULT_RFD4_DATA,
    hf_home: Path = DEFAULT_HF_HOME,
    cpu_only: bool = False,
) -> dict[str, str]:
    """Build exact RFD4-Proteina runtime env (DATA_PATH, ALLOW_BIOTITE_CCD=True, HF_HUB_OFFLINE=1)."""
    env = os.environ.copy()
    env.pop("RFD4_DATA_PATH", None)
    env["TZ"] = "UTC"
    env["DATA_PATH"] = str(rfd4_data)
    env["ALLOW_BIOTITE_CCD"] = "True"
    env["HF_HOME"] = str(hf_home)
    env["HF_HUB_CACHE"] = str(hf_home / "hub")
    env["HF_HUB_OFFLINE"] = "1"
    env["WANDB_MODE"] = "disabled"
    env["PYTHONPATH"] = f"{rfd4_dir / 'src'}:{rfd4_dir / 'lib' / 'atomworks' / 'src'}"
    tmp_dir = _default_tmp_dir()
    if tmp_dir is not None:
        env["TMPDIR"] = str(tmp_dir)
    if cpu_only:
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def author_and_validate_partial_diff_cif(
    *,
    raw_complex_cif: Path,
    out_annotated_cif: Path,
    pocket_loop_resids: Sequence[int],
    rfd4_dir: Path = DEFAULT_RFD4_DIR,
    rfd4_py: Path = DEFAULT_RFD4_PY,
    check_script: Path = DEFAULT_CHECK_SCRIPT,
    inspect_script: Path = DEFAULT_INSPECT_SCRIPT,
) -> dict[str, Any]:
    """Author annotated partial-diffusion mmCIF via AtomWorks and verify via check_annotated_cif.py."""
    if not rfd4_py.exists():
        raise FileNotFoundError(f"rfd4 Python not found at {rfd4_py}")
    env = build_rfd4_runtime_env(rfd4_dir=rfd4_dir, cpu_only=True)
    script_src = build_atomworks_partial_diff_author_script(
        raw_complex_cif=raw_complex_cif,
        out_annotated_cif=out_annotated_cif,
        pocket_loop_resids=pocket_loop_resids,
    )
    proc_a = subprocess.run([str(rfd4_py), "-c", script_src], env=env, text=True, capture_output=True)
    if proc_a.returncode != 0:
        raise RuntimeError(f"AtomWorks authoring failed (rc={proc_a.returncode}):\n{proc_a.stdout}\n{proc_a.stderr}")

    author_meta: dict[str, Any] = {}
    for ln in proc_a.stdout.splitlines():
        if ln.startswith("ATOMWORKS_PARTIAL_JSON="):
            author_meta = json.loads(ln.split("=", 1)[1])
            break
    if not author_meta:
        raise RuntimeError(f"Missing ATOMWORKS_PARTIAL_JSON in stdout:\n{proc_a.stdout}")

    proc_chk = subprocess.run([str(rfd4_py), str(check_script), str(out_annotated_cif)], env=env, text=True, capture_output=True)
    if proc_chk.returncode != 0:
        raise RuntimeError(f"check_annotated_cif.py failed (rc={proc_chk.returncode}):\n{proc_chk.stdout}\n{proc_chk.stderr}")
    chk_parsed = parse_checker_output(proc_chk.stdout)
    if not chk_parsed["clean_pass"]:
        raise RuntimeError(f"check_annotated_cif.py rejected {out_annotated_cif}: {chk_parsed}\n{proc_chk.stdout}")

    proc_ins = subprocess.run([str(rfd4_py), str(inspect_script), str(out_annotated_cif)], env=env, text=True, capture_output=True)
    if proc_ins.returncode != 0:
        raise RuntimeError(f"inspect_cif.py failed (rc={proc_ins.returncode}):\n{proc_ins.stdout}\n{proc_ins.stderr}")

    return {
        "author_meta": author_meta,
        "checker": chk_parsed,
        "check_stdout": proc_chk.stdout.strip(),
        "inspect_stdout": proc_ins.stdout.strip(),
    }


def partial_steps_to_fraction(partial_steps: int, *, nsteps: int = RFD4_NSTEPS_DEFAULT) -> float:
    """Convert low-noise partial diffusion step count (`T in [10, 20]`) to RFD4 `partial_trajectory_fraction_steps`."""
    t_steps = int(partial_steps)
    if not (10 <= t_steps <= 20):
        raise ValueError(f"partial_steps must be in [10, 20] for low-noise pocket refinement, got {t_steps}")
    return round(float(t_steps) / float(nsteps), 4)


def build_rfd4_partial_diff_cmd(
    *,
    rfd4_gen: Path,
    spec_yaml: Path,
    out_dir: Path,
    run_name: str,
    n_backbones: int = DEFAULT_N_BACKBONES,
    batch_size: int = DEFAULT_BATCH_SIZE,
    partial_steps: int = DEFAULT_PARTIAL_STEPS,
    seed: int = 20264401,
) -> list[str]:
    """Build deterministic RFD4-Proteina partial diffusion CLI (`T=10-20` out of `nsteps=60`, ~0.5-1.5 A pocket drift)."""
    frac = partial_steps_to_fraction(partial_steps)
    eff_bs = max(1, min(int(batch_size), int(n_backbones)))
    return [
        str(rfd4_gen),
        f"inputs={spec_yaml}",
        f"generation.args.partial_trajectory_fraction_steps={frac}",
        f"num_replicates={int(n_backbones)}",
        f"batch_size={eff_bs}",
        f"seed={int(seed)}",
        f"run_name_={run_name}",
        f"out_dir={out_dir}",
        "recycle_strategy=thinking_medium",
        "compile_lengths=null",
        "~metrics",
    ]


def build_track4b_ligandmpnn_cmd(
    *,
    mpnn_py: Path | str,
    mpnn_dir: Path | str,
    pdb_path: Path | str,
    out_folder: Path | str,
    fixed_positions_1based: Sequence[int],
    lig_ckpt: Path | str = DEFAULT_LIG_MPNN_CKPT,
    sc_ckpt: Path | str = DEFAULT_SC_MPNN_CKPT,
    seed: int = 20264401,
    n_samples: int = 8,
    temperature: float = 0.15,
) -> list[str]:
    """Build LigandMPNN command with atom + SC context, SC packing, 0 Cys/Pro, and fixed framework/anchors."""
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
        "--bias_AA", LIGANDMPNN_POLAR_BIAS,
        "--number_of_batches", str(n_batches),
        "--batch_size", str(bs),
        "--temperature", str(float(temperature)),
        "--seed", str(int(seed)),
    ]
    if fixed_str:
        cmd.extend(["--fixed_residues", fixed_str])
    return cmd


def _parse_clean_mpnn_seqs(fa_path: Path, *, binder_len: int) -> list[dict[str, Any]]:
    """Parse LigandMPNN multi-chain FASTA (`A:B`) preserving exact `id=K` (`packed/*_packed_{K}_1.pdb`) & `0/0/0`."""
    if not fa_path.exists():
        return []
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
    if len(recs) <= 1:
        return []

    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for h, seq_all in recs[1:]:
        m_id = re.search(r"\bid=(\d+)", h)
        if not m_id:
            continue
        parts = [p.strip().upper() for p in re.split(r"[:/]", seq_all) if p.strip()]
        b_seq = next(
            (p for p in reversed(parts) if len(p) == int(binder_len)),
            parts[-1] if parts else "",
        )
        if not b_seq or len(b_seq) != int(binder_len):
            continue
        if "C" in b_seq or "P" in b_seq or proposals.sequon_count(b_seq) > 0:
            continue
        if b_seq in seen:
            continue
        seen.add(b_seq)
        m_conf = re.search(r"overall_confidence=([-+]?\d*\.?\d+)", h)
        out.append(
            {
                "mpnn_id": int(m_id.group(1)),
                "sequence": b_seq,
                "mpnn_conf": float(m_conf.group(1)) if m_conf else 0.0,
            }
        )
    out.sort(key=lambda r: -r["mpnn_conf"])
    return out


def _resolve_packed_pdb_for_mpnn_id(mpnn_out_dir: Path, mpnn_id: int) -> Path:
    packed_dir = mpnn_out_dir / "packed"
    hits = sorted(packed_dir.glob(f"*_packed_{int(mpnn_id)}_1.pdb"))
    if not hits:
        raise FileNotFoundError(f"Missing LigandMPNN packed PDB for id={mpnn_id} under {packed_dir}")
    return hits[0]


def extract_rfd4_native_codesign_candidate(
    bb_cif: Path,
    *,
    binder_chain: str = "B",
) -> dict[str, Any]:
    """Extract RFD4-Proteina's native co-designed binder Chain B sequence and verify 0/0/0 hygiene (`W11-49`)."""
    cx = structure.load_structure(
        bb_cif, target_chain="A", binder_chain=binder_chain, glycan_chain_ids=A3G3F_CHAINS
    )
    b_seq = "".join(AA3_TO_1.get(r.upper(), "X") for r in cx.binder.resnames)
    n_cys = b_seq.count("C")
    n_pro = b_seq.count("P")
    n_seq = int(proposals.sequon_count(b_seq))
    hygiene_ok = bool(b_seq) and (n_cys == 0) and (n_pro == 0) and (n_seq == 0) and ("X" not in b_seq)
    return {
        "sequence": b_seq,
        "binder_len": len(b_seq),
        "hygiene_000": f"{n_cys}/{n_pro}/{n_seq}",
        "hygiene_ok": hygiene_ok,
        "has_unknown_aa": ("X" in b_seq) or (not b_seq),
        "seq_source": "rfd4_native",
    }


def should_run_ligandmpnn_for_rfd4_bb(
    *,
    native_hygiene_ok: bool,
    also_run_ligandmpnn: bool = False,
    fallback_on_hygiene_fail: bool = True,
) -> bool:
    """Gate LigandMPNN per W11-49: RFD4 native sequence is primary; LigandMPNN runs on opt-in or hygiene fail."""
    if also_run_ligandmpnn:
        return True
    if not native_hygiene_ok and fallback_on_hygiene_fail:
        return True
    return False


def prepare_rosetta_sugar_input_pdb(src_pdb: Path, out_pdb: Path) -> Path:
    """Convert `BMA` on Chain F to `MAN` so Rosetta 2021.16 `-include_sugars` loads all 12 glycans without BMAA collision."""
    lines: list[str] = []
    for ln in src_pdb.read_text(encoding="utf-8").splitlines():
        if (ln.startswith("ATOM") or ln.startswith("HETATM")) and len(ln) >= 22 and ln[17:20] == "BMA":
            ln = ln[:17] + "MAN" + ln[20:]
        lines.append(ln)
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_pdb


def clean_rosetta_sugar_output_pdb(raw_ros_pdb: Path, out_pdb: Path) -> Path:
    """Restore canonical `BMA` on Chain `F` and strip Rosetta-synthesized `O1` leaving-oxygen atoms on `C..N`."""
    gly_set = set(A3G3F_CHAINS)
    lines: list[str] = []
    for ln in raw_ros_pdb.read_text(encoding="utf-8").splitlines():
        if (ln.startswith("ATOM") or ln.startswith("HETATM")) and len(ln) >= 22:
            cid = ln[21]
            aname = ln[12:16].strip()
            if cid in gly_set and aname == "O1":
                continue
            if cid == "F" and ln[17:20] == "MAN":
                ln = ln[:17] + "BMA" + ln[20:]
        lines.append(ln)
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_pdb


def build_rosetta_hbnet_fastdesign_xml(
    *,
    glycan_chains: Sequence[str] = A3G3F_CHAINS,
    shell_dist_A: float = 8.0,
    min_network_size: int = 3,
    max_network_size: int = 8,
    total_mc_runs: int = 500,
) -> str:
    """Build Rosetta 2021.16 `-include_sugars` HBNet + FastDesign + BuriedUnsatHbonds XML (`ref2015` + polar reweight)."""
    gly_str = ",".join(glycan_chains)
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
    <Not name="not_pocket_not_gly">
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
    <RestrictAbsentCanonicalAAS name="no_cys_pro" keep_aas="ADEFGHIKLMNQRSTVWY"/>
  </TASKOPERATIONS>
  <MOVE_MAP_FACTORIES>
    <MoveMapFactory name="mm_pocket" bb="false" chi="false" jumps="false">
      <Backbone residue_selector="pocket_b" enable="true"/>
      <Chi residue_selector="pocket_b" enable="true"/>
      <Chi residue_selector="glycans" enable="true"/>
    </MoveMapFactory>
  </MOVE_MAP_FACTORIES>
  <MOVERS>
    <HBNet name="hbnet" scorefxn="sf_gly" start_selector="pocket_b" hb_threshold="-0.4" min_network_size="{int(min_network_size)}" max_network_size="{int(max_network_size)}" max_unsat_Hpol="2" no_heavy_unsats_allowed="false" monte_carlo="true" total_num_mc_runs="{int(total_mc_runs)}" max_mc_nets="5" allow_no_hbnets="true" write_network_pdbs="false" write_cst_files="false" task_operations="lock_rest,repack_glycans,no_cys_pro"/>
    <FastDesign name="fdesign" scorefxn="sf_gly" disable_design="false" task_operations="lock_rest,repack_glycans,no_cys_pro" movemap_factory="mm_pocket" repeats="1"/>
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


def build_rosetta_hbnet_fastdesign_cmd(
    *,
    rosetta_scripts_bin: Path | str,
    rosetta_db: Path | str,
    in_pdb: Path | str,
    xml_path: Path | str,
    out_dir: Path | str,
) -> list[str]:
    """Build Rosetta 2021.16 `-include_sugars` `rosetta_scripts` HBNet + FastDesign command."""
    return [
        str(rosetta_scripts_bin),
        "-database", str(rosetta_db),
        "-in:file:s", str(in_pdb),
        "-parser:protocol", str(xml_path),
        "-include_sugars",
        "-auto_setup_metals",
        "-ignore_unrecognized_res", "false",
        "-no_optH", "false",
        "-relax:constrain_relax_to_start_coords",
        "-nstruct", "1",
        "-out:path:pdb", str(out_dir),
        "-out:file:scorefile", str(Path(out_dir) / "score.sc"),
        "-overwrite",
    ]


def count_second_shell_buttresses(
    cx: structure.ComplexCoords,
    *,
    binder_chain: str = "B",
    first_shell_dist_A: float = HARD_GATES["first_shell_dist_A"],
    second_shell_dist_A: float = HARD_GATES["second_shell_dist_A"],
    hbond_dist_A: float = 3.2,
) -> dict[str, Any]:
    """Count 2nd-shell binder polar buttresses (`<= 8 A` from glycans, H-bonding `<= 3.2 A` to 1st-shell polar res)."""
    b_ch = cx.all_chains.get(binder_chain, cx.binder)
    g_parts = [cx.glycan_chains[c].xyz for c in A3G3F_CHAINS if c in cx.glycan_chains and len(cx.glycan_chains[c].xyz) > 0]
    if not g_parts:
        g_parts = [ch.xyz for ch in cx.glycan_chains.values() if len(ch.xyz) > 0]
    if len(b_ch.xyz) == 0 or not g_parts:
        return {"n_first_shell_polar": 0, "n_second_shell_buttresses": 0, "buttress_resids": []}

    g_xyz = np.vstack(g_parts)
    first_shell_polar: dict[int, np.ndarray] = {}
    second_shell_polar: dict[int, np.ndarray] = {}
    gly_polar_xyz = (
        np.vstack(
            [
                ch.xyz[np.asarray([e.upper() in ("N", "O") for e in ch.elements], dtype=bool)]
                for ch in cx.glycan_chains.values()
                if len(ch.xyz) > 0 and any(e.upper() in ("N", "O") for e in ch.elements)
            ]
        )
        if cx.glycan_chains
        else np.zeros((0, 3), dtype=np.float64)
    )

    for r_idx, (rname, rid) in enumerate(zip(b_ch.resnames, b_ch.resids)):
        atom_idx = np.nonzero(b_ch.atom_res == r_idx)[0]
        if len(atom_idx) == 0:
            continue
        r_xyz = b_ch.xyz[atom_idx]
        min_d_gly = float(np.min(np.linalg.norm(r_xyz[:, None, :] - g_xyz[None, :, :], axis=-1)))
        polar_idx = [
            i for i in atom_idx if str(b_ch.elements[i]).upper() in ("N", "O") and str(b_ch.atom_names[i]).strip() not in ("N", "O")
        ]
        sc_polar_xyz = b_ch.xyz[polar_idx] if polar_idx else np.zeros((0, 3), dtype=np.float64)
        if len(sc_polar_xyz) == 0 or str(rname).strip().upper() not in POLAR_RESNAMES:
            continue
        rnum = int(rid)
        if min_d_gly <= float(first_shell_dist_A):
            if len(gly_polar_xyz) > 0:
                min_pg = float(np.min(np.linalg.norm(sc_polar_xyz[:, None, :] - gly_polar_xyz[None, :, :], axis=-1)))
                if min_pg <= float(hbond_dist_A) + 0.3:
                    first_shell_polar[rnum] = sc_polar_xyz
        elif min_d_gly <= float(second_shell_dist_A):
            second_shell_polar[rnum] = sc_polar_xyz

    buttress_resids: list[int] = []
    if first_shell_polar and second_shell_polar:
        fs_pts = np.vstack(list(first_shell_polar.values()))
        for rnum, pts in sorted(second_shell_polar.items()):
            d_fs = float(np.min(np.linalg.norm(pts[:, None, :] - fs_pts[None, :, :], axis=-1)))
            if d_fs <= float(hbond_dist_A):
                buttress_resids.append(rnum)

    return {
        "n_first_shell_polar": len(first_shell_polar),
        "n_second_shell_buttresses": len(buttress_resids),
        "buttress_resids": buttress_resids,
    }


def measure_partial_diff_drift(
    ref_cif: Path,
    gen_cif: Path,
    *,
    pocket_loop_resids: Sequence[int],
    fixed_binder_resids: Sequence[int],
) -> dict[str, float]:
    """Measure CA RMSD on unfixed pocket loops vs fixed framework/anchors after RFD4 partial diffusion."""
    cx_ref = structure.load_structure(ref_cif, target_chain="A", binder_chain="B")
    cx_gen = structure.load_structure(gen_cif, target_chain="A", binder_chain="B")

    def _ca_map(ch: structure.ChainAtoms) -> dict[int, np.ndarray]:
        out: dict[int, np.ndarray] = {}
        for i, (an, r_idx) in enumerate(zip(ch.atom_names, ch.atom_res)):
            if an.strip() == "CA":
                out[int(ch.resids[r_idx])] = ch.xyz[i]
        return out

    ref_ca = _ca_map(cx_ref.binder)
    gen_ca = _ca_map(cx_gen.binder)

    def _rmsd(res_list: Sequence[int]) -> float:
        diffs = [
            float(np.sum((ref_ca[r] - gen_ca[r]) ** 2))
            for r in res_list
            if r in ref_ca and r in gen_ca
        ]
        return round(math.sqrt(sum(diffs) / len(diffs)), 3) if diffs else 99.9

    return {
        "pocket_ca_rmsd_A": _rmsd(pocket_loop_resids),
        "fixed_ca_rmsd_A": _rmsd(fixed_binder_resids),
    }


def _measure_full_bare(
    cx: structure.ComplexCoords,
    smap: structure.FullBareStericMap,
    *,
    cutoff: float = HARD_GATES["full_bare_cutoff_A"],
) -> dict[str, Any]:
    """Auto-detect Chain A numbering (549..726 vs 1..178) and measure FullBare steric clashes."""
    t_rids = sorted({int(r) for r in cx.target.resids})
    if 549 in t_rids and 632 in t_rids:
        s4_rng: tuple[int, int] | None = (549, 632)
    elif len(t_rids) >= 84:
        lo = t_rids[0]
        s4_rng = (lo, lo + 83)
    else:
        s4_rng = None
    return structure.compute_full_bare_steric_clashes(
        cx, smap, pred_s4_range=s4_rng, cutoff=float(cutoff), target_chain="A", binder_chain="B"
    )


def score_track4b_design(
    struct_path: Path,
    *,
    full_bare_map: structure.FullBareStericMap | None = None,
    rosetta_score_bin: Path | None = None,
    scorer_fn: Any = None,
    enforce_bsa_gate: bool = True,
    rosetta_hbnet_meta: dict[str, float] | None = None,
    rosetta_ok: bool = True,
) -> dict[str, Any]:
    """Evaluate all Track 4B hard gates (`0/0/0`, `BUNS==0`, 2nd-shell, CH-pi, FullBare==0 at 3.0A, BSA [450, 850])."""
    cx = structure.load_structure(struct_path, target_chain="A", binder_chain="B", glycan_chain_ids=A3G3F_CHAINS)
    b_seq = "".join(AA3_TO_1.get(r.upper(), "X") for r in cx.binder.resnames)
    hygiene_ok = ("C" not in b_seq) and ("P" not in b_seq) and (proposals.sequon_count(b_seq) == 0) and ("X" not in b_seq)

    buns = polar_energy.count_buns_gly_oh(cx, glycan_chains=A3G3F_CHAINS)
    buttress = count_second_shell_buttresses(cx)
    ch_pi = structure.count_ch_pi_contacts(
        cx,
        dist_cutoff=HARD_GATES["ch_pi_max_dist_A"],
        min_dist=HARD_GATES["ch_pi_min_dist_A"],
        trp_tyr_only=True,
    )
    bsa_prot = polar_energy.compute_binder_target_bsa(cx)

    full_bare_clashes = 0
    full_bare_min_dist = 99.9
    if full_bare_map is not None:
        fb_res = _measure_full_bare(cx, full_bare_map, cutoff=HARD_GATES["full_bare_cutoff_A"])
        full_bare_clashes = int(fb_res["full_bare_clash_atoms"])
        full_bare_min_dist = round(float(fb_res["full_bare_min_dist"]), 2)

    polar_res: dict[str, Any] = {}
    if scorer_fn is not None or (rosetta_score_bin is not None and rosetta_score_bin.exists()):
        polar_res = polar_energy.compute_glycan_polar_interface_energy(
            cx,
            glycan_chains=A3G3F_CHAINS,
            rosetta_bin=rosetta_score_bin or DEFAULT_ROSETTA_SCORE_BIN,
            scorer_fn=scorer_fn,
        )

    buns_ok = int(buns["n_buns_gly_oh"]) <= HARD_GATES["buns_gly_oh_max"]
    buttress_ok = int(buttress["n_second_shell_buttresses"]) >= HARD_GATES["min_second_shell_buttresses"]
    ch_pi_ok = int(ch_pi) >= HARD_GATES["min_ch_pi_trp_tyr"]
    full_bare_ok = full_bare_clashes <= HARD_GATES["full_bare_clash_max"]
    bsa_ok = HARD_GATES["bsa_prot_min_A2"] <= float(bsa_prot) <= HARD_GATES["bsa_prot_max_A2"]
    rosetta_ok_flag = bool(rosetta_ok)

    polar_network_pass = bool(hygiene_ok and buns_ok and buttress_ok and ch_pi_ok and full_bare_ok)
    hard_pass = bool(rosetta_ok_flag and polar_network_pass and (bsa_ok if enforce_bsa_gate else True))

    return {
        "sequence": b_seq,
        "binder_len": len(b_seq),
        "hygiene_000": f"{b_seq.count('C')}/{b_seq.count('P')}/{proposals.sequon_count(b_seq)}",
        "hygiene_ok": hygiene_ok,
        "rosetta_ok": rosetta_ok_flag,
        "n_buns_gly_oh": int(buns["n_buns_gly_oh"]),
        "n_buried_polar_gly": int(buns["n_buried_polar_gly"]),
        "n_first_shell_polar": int(buttress["n_first_shell_polar"]),
        "n_second_shell_buttresses": int(buttress["n_second_shell_buttresses"]),
        "buttress_resids": buttress["buttress_resids"],
        "ch_pi_trp_tyr": int(ch_pi),
        "full_bare_clash_3A": full_bare_clashes,
        "full_bare_min_dist_A": full_bare_min_dist,
        "bsa_prot_A2": float(bsa_prot),
        "bsa_prot_ok": bsa_ok,
        "delta_e_polar_gly": polar_res.get("delta_e_polar_gly"),
        "d_hbond_sc": polar_res.get("d_hbond_sc"),
        "d_hbond_bb_sc": polar_res.get("d_hbond_bb_sc"),
        "d_fa_elec": polar_res.get("d_fa_elec"),
        "fa_rep_if_gly": polar_res.get("fa_rep_if_gly"),
        "rosetta_hbnet_meta": rosetta_hbnet_meta or {},
        "polar_network_pass": polar_network_pass,
        "hard_pass": hard_pass,
    }


def build_s4s5_colab_af3_json(
    *,
    name: str,
    full994_seq: str,
    full994_msa_fields: tuple[str, str, list[Any]],
    binder_seq: str,
    include_glycan: bool = True,
    seed: int = 101,
) -> dict[str, Any]:
    """Build isolated Colab-L4-ready `<= 512`-token `Sushi4-5 (178 aa, optional N624 A3G3F) + binder` AF3 JSON."""
    s4s5_seq = full994_seq[SUSHI45_START_1BASED - 1 : SUSHI45_END_1BASED].strip().upper()
    if len(s4s5_seq) != 178:
        raise ValueError(f"Expected 178-aa Sushi4-5 slice, got len={len(s4s5_seq)}")
    if include_glycan and s4s5_seq[SUSHI45_LOCAL_N624_1BASED - 1] != "N":
        raise ValueError(f"Expected 'N' at local N624 pos {SUSHI45_LOCAL_N624_1BASED}")
    s4s5_unp = predictor.crop_a3m(full994_msa_fields[0], SUSHI45_START_1BASED - 1, SUSHI45_END_1BASED)
    if not s4s5_unp.strip():
        s4s5_unp = f">A\n{s4s5_seq}\n"
    b_seq = binder_seq.strip().upper()
    proposals.validate_binder_seq(b_seq, name, exclude_aa="CP", forbid_sequon=True)
    total_tokens = 178 + len(b_seq) + (A3G3F_TOKEN_COUNT if include_glycan else 0)
    if total_tokens > 512:
        raise ValueError(f"AF3 payload {name} exceeds 512 tokens ({total_tokens})")
    anchors = (SUSHI45_LOCAL_N624_1BASED,) if include_glycan else ()
    return b1.build_batch1_af3_json(
        name=name,
        target_seq=s4s5_seq,
        target_msa_fields=(s4s5_unp, "", []),
        binder_seq=b_seq,
        binder_msa_fields=(f">B\n{b_seq}\n", "", []),
        glycan_anchors_1based=anchors,
        seed=int(seed),
    )


def emit_colab_l4_bundle(
    rows: Sequence[dict[str, Any]],
    *,
    run_dir: Path,
    full_bare_cif: Path,
    full_bare_json: Path | None = None,
    seeds: Sequence[int] = (101, 102),
    emit_top_if_empty: bool = False,
    top_k_fallback: int = 4,
) -> dict[str, Any]:
    """Emit strictly isolated `colab_l4/` AF3 JSON bundle (manifests & DE seeds strictly outside `colab_l4/`)."""
    bundle_dir = run_dir / "colab_l4"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    for stale_jf in bundle_dir.glob("*.json"):
        stale_jf.unlink()

    fb_cif = full_bare_cif if full_bare_cif.exists() else DEFAULT_LOCAL_FULL_BARE_CIF
    fb_json = full_bare_json if (full_bare_json is not None and full_bare_json.exists()) else Path("/nonexistent/full_bare_data.json")
    fb_seq, fb_msa, _ = fv._load_full994_seq_and_msa(fb_json, fb_cif, allow_cif_fallback=True)

    selected = [r for r in rows if r.get("hard_pass")]
    if not selected and emit_top_if_empty:
        selected = sorted(
            [r for r in rows if r.get("hygiene_ok")],
            key=lambda x: (
                int(x.get("n_buns_gly_oh", 99)),
                -int(x.get("n_second_shell_buttresses", 0)),
                -int(x.get("ch_pi_trp_tyr", 0)),
            ),
        )[:top_k_fallback]

    jobs: list[dict[str, Any]] = []
    de_seeds: list[dict[str, Any]] = []
    for r in selected:
        did = str(r["design_id"])
        seq = str(r["sequence"])
        de_seeds.append(
            {
                "slot_id": f"T4B_{did}",
                "design_id": did,
                "scaffold_id": r["scaffold_id"],
                "fold_class": r["fold_class"],
                "sequence": seq,
                "hygiene_000": r.get("hygiene_000", "0/0/0"),
                "n_buns_gly_oh": r["n_buns_gly_oh"],
                "n_second_shell_buttresses": r["n_second_shell_buttresses"],
                "ch_pi_trp_tyr": r["ch_pi_trp_tyr"],
                "bsa_prot_A2": r["bsa_prot_A2"],
                "delta_e_polar_gly": r.get("delta_e_polar_gly"),
                "full_bare_clash_3A": r.get("full_bare_clash_3A", 0),
                "seq_source": r.get("seq_source", ""),
                "rosetta_ok": r.get("rosetta_ok", True),
                "eval_struct": r.get("eval_struct"),
            }
        )
        for inc_gly, mode in ((True, "s4s5_n624"), (False, "s4s5_bare")):
            for sd in seeds:
                jn = f"{did}_{mode}_s{int(sd)}".lower()
                pl = build_s4s5_colab_af3_json(
                    name=jn,
                    full994_seq=fb_seq,
                    full994_msa_fields=fb_msa,
                    binder_seq=seq,
                    include_glycan=inc_gly,
                    seed=int(sd),
                )
                jp = bundle_dir / f"{jn}.json"
                jp.write_text(json.dumps(pl, indent=2) + "\n", encoding="utf-8")
                jobs.append({"design_id": did, "scaffold_id": r["scaffold_id"], "mode": mode, "seed": int(sd), "json": str(jp)})

    (run_dir / "colab_l4_jobs.json").write_text(json.dumps(jobs, indent=2) + "\n", encoding="utf-8")
    (run_dir / "track4_de_seeds.json").write_text(json.dumps(de_seeds, indent=2) + "\n", encoding="utf-8")
    return {"bundle_dir": str(bundle_dir), "n_selected_designs": len(selected), "n_colab_jsons": len(jobs)}


def run_cpu_rosetta_xml_smoke_check(
    *,
    raw_complex_cif: Path,
    rosetta_scripts_bin: Path,
    rosetta_db: Path,
    work_dir: Path,
) -> dict[str, Any]:
    """Run a tiny CPU-only Rosetta XML check (`CUDA_VISIBLE_DEVICES=''`, `0` GPU touch) verifying zero XML errors."""
    if not rosetta_scripts_bin.exists():
        raise FileNotFoundError(f"rosetta_scripts binary missing at {rosetta_scripts_bin}")
    work_dir.mkdir(parents=True, exist_ok=True)
    raw_pdb = work_dir / "smoke_raw.pdb"
    man_pdb = work_dir / "smoke_man.pdb"
    xml_path = work_dir / "hbnet_fastdesign.xml"
    xml_path.write_text(build_rosetta_hbnet_fastdesign_xml(total_mc_runs=100), encoding="utf-8")
    worker.write_mpnn_input_pdb(raw_complex_cif, raw_pdb, include_glycan_hetatm=True, include_ca_hetatm=False)
    prepare_rosetta_sugar_input_pdb(raw_pdb, man_pdb)
    cmd = build_rosetta_hbnet_fastdesign_cmd(
        rosetta_scripts_bin=rosetta_scripts_bin,
        rosetta_db=rosetta_db,
        in_pdb=man_pdb,
        xml_path=xml_path,
        out_dir=work_dir,
    )
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["TZ"] = "UTC"
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(work_dir), env=env, text=True, capture_output=True)
    wall_s = round(time.time() - t0, 2)
    if proc.returncode != 0:
        tail = ((proc.stdout or "") + "\n" + (proc.stderr or ""))[-2500:]
        raise RuntimeError(f"CPU Rosetta XML smoke check failed (rc={proc.returncode}):\n{tail}")
    sc_path = work_dir / "score.sc"
    sc_rows = polar_energy._parse_rosetta_scorefile(sc_path)
    first_row = next(iter(sc_rows.values()), {})
    return {
        "rosetta_xml_smoke_pass": True,
        "wall_s": wall_s,
        "buns_gly": first_row.get("buns_gly"),
        "hbond_sc": first_row.get("hbond_sc"),
        "hbond_bb_sc": first_row.get("hbond_bb_sc"),
        "fa_elec": first_row.get("fa_elec"),
    }


def run_dry_check(args: argparse.Namespace) -> dict[str, Any]:
    """Strict zero-GPU preflight verifying all scaffolds, AtomWorks CIFs, RFD4 CLI, MPNN, and CPU Rosetta XML."""
    partial_frac = partial_steps_to_fraction(args.partial_steps)
    fb_cif = args.full_bare_cif if args.full_bare_cif.exists() else DEFAULT_LOCAL_FULL_BARE_CIF
    if not fb_cif.exists():
        raise FileNotFoundError(f"full_bare_model.cif not found at {args.full_bare_cif} or {DEFAULT_LOCAL_FULL_BARE_CIF}")

    scaffold_reports: list[dict[str, Any]] = []
    rosetta_smoke: dict[str, Any] | None = None
    with tempfile.TemporaryDirectory(dir=_default_tmp_dir(), prefix="w12_t4b_dry_") as td:
        td_p = Path(td)
        for idx, sid in enumerate(args.scaffolds, start=1):
            prep = prepare_scaffold_raw_complex_cif(
                sid,
                out_dir=td_p / "inputs" / sid,
                full_bare_cif=fb_cif,
            )
            assert prep["hygiene_000"] == "0/0/0"
            assert prep["incomplete_ser_count"] == 0
            assert len(prep["pocket_loop_resids"]) > 0
            assert len(prep["fixed_binder_resids"]) > 0

            ann_cif = td_p / "inputs" / sid / f"{sid}_annotated.cif"
            author_src = build_atomworks_partial_diff_author_script(
                raw_complex_cif=Path(prep["raw_complex_cif"]),
                out_annotated_cif=ann_cif,
                pocket_loop_resids=prep["pocket_loop_resids"],
            )
            assert "C_CRD.set_annotation_from_ground_truth" in author_src
            assert "coord_group_1_atoms" in author_src

            live_val: dict[str, Any] | None = None
            if args.rfd4_py.exists() and args.check_script.exists() and args.inspect_script.exists():
                live_val = author_and_validate_partial_diff_cif(
                    raw_complex_cif=Path(prep["raw_complex_cif"]),
                    out_annotated_cif=ann_cif,
                    pocket_loop_resids=prep["pocket_loop_resids"],
                    rfd4_dir=args.rfd4_dir,
                    rfd4_py=args.rfd4_py,
                    check_script=args.check_script,
                    inspect_script=args.inspect_script,
                )

            rfd4_cmd = build_rfd4_partial_diff_cmd(
                rfd4_gen=args.rfd4_gen,
                spec_yaml=td_p / f"spec_{sid}.yaml",
                out_dir=td_p / "rfd4" / sid,
                run_name=f"w12_t4b_{sid}",
                n_backbones=args.n_backbones,
                batch_size=args.batch_size,
                partial_steps=args.partial_steps,
                seed=args.seed + SCAFFOLD_SPECS[sid]["seed_offset"],
            )
            assert f"generation.args.partial_trajectory_fraction_steps={partial_frac}" in rfd4_cmd
            assert f"num_replicates={args.n_backbones}" in rfd4_cmd

            mpnn_cmd = build_track4b_ligandmpnn_cmd(
                mpnn_py=args.mpnn_py,
                mpnn_dir=args.mpnn_dir,
                pdb_path=td_p / f"{sid}.pdb",
                out_folder=td_p / "mpnn" / sid,
                fixed_positions_1based=prep["fixed_binder_resids"],
                lig_ckpt=args.lig_mpnn_ckpt,
                sc_ckpt=args.sc_mpnn_ckpt,
                seed=args.seed + idx,
                n_samples=args.n_mpnn,
            )
            assert mpnn_cmd[mpnn_cmd.index("--ligand_mpnn_use_atom_context") + 1] == "1"
            assert mpnn_cmd[mpnn_cmd.index("--ligand_mpnn_use_side_chain_context") + 1] == "1"
            assert mpnn_cmd[mpnn_cmd.index("--pack_side_chains") + 1] == "1"

            xml_txt = build_rosetta_hbnet_fastdesign_xml()
            assert "<HBNet " in xml_txt and "<FastDesign " in xml_txt and "<BuriedUnsatHbonds " in xml_txt
            assert 'disable_design="false"' in xml_txt and 'weights="ref2015"' in xml_txt

            if (
                rosetta_smoke is None
                and not getattr(args, "skip_rosetta_dry", False)
                and args.rosetta_scripts_bin.exists()
                and args.rosetta_db.exists()
            ):
                rosetta_smoke = run_cpu_rosetta_xml_smoke_check(
                    raw_complex_cif=Path(prep["raw_complex_cif"]),
                    rosetta_scripts_bin=args.rosetta_scripts_bin,
                    rosetta_db=args.rosetta_db,
                    work_dir=td_p / "rosetta_smoke",
                )

            scaffold_reports.append(
                {
                    "scaffold_id": sid,
                    "fold_class": prep["fold_class"],
                    "anchored_to_sushi45": prep["anchored_to_sushi45"],
                    "binder_len": prep["binder_len"],
                    "hygiene_000": prep["hygiene_000"],
                    "n_pocket_loop_resids": len(prep["pocket_loop_resids"]),
                    "n_sushi_anchor_resids": len(prep["sushi_anchor_resids"]),
                    "starting_bsa_prot_A2": prep["starting_bsa_prot_A2"],
                    "starting_buns_gly_oh": prep["starting_buns_gly_oh"],
                    "starting_full_bare_clashes": prep["starting_full_bare_clashes"],
                    "live_validator_clean": live_val["checker"]["clean_pass"] if live_val is not None else None,
                }
            )

    return {
        "status": "WAVE12_TRACK4B_PARTIAL_DIFF_HBNET_DRY_CHECK_PASS",
        "partial_steps": int(args.partial_steps),
        "partial_trajectory_fraction_steps": partial_frac,
        "n_backbones_per_scaffold": int(args.n_backbones),
        "n_mpnn_per_bb": int(args.n_mpnn),
        "rosetta_workers": int(getattr(args, "rosetta_workers", DEFAULT_ROSETTA_WORKERS)),
        "native_codesign_primary": True,
        "also_run_ligandmpnn": bool(getattr(args, "also_run_ligandmpnn", False)),
        "fallback_ligandmpnn_on_hygiene_fail": bool(
            getattr(args, "fallback_ligandmpnn_on_hygiene_fail", True)
        ),
        "gpu_lock_path_run_only": str(args.gpu_lock_path),
        "hard_gates": dict(HARD_GATES),
        "rosetta_cpu_smoke": rosetta_smoke,
        "scaffolds": scaffold_reports,
    }


def _append_timing(timings_tsv: Path, stage: str, elapsed_s: float, meta: str = "") -> None:
    new_file = not timings_tsv.exists()
    with timings_tsv.open("a", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        if new_file:
            w.writerow(["utc", "stage", "elapsed_s", "meta"])
        w.writerow([_utc_now(), stage, f"{elapsed_s:.1f}", meta])


class ExclusiveGpuLock:
    """Non-blocking exclusive flock wrapper enforcing GPU lock release before CPU Rosetta fan-out."""

    def __init__(self, lock_path: Path) -> None:
        self.lock_path = Path(lock_path)
        self._fh: Any = None
        self.is_held: bool = False

    def acquire(self) -> None:
        if self.is_held:
            return
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = self.lock_path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            fh.close()
            raise RuntimeError(
                f"Another Wave 12 GPU job already holds exclusive lock {self.lock_path}; aborting --run cleanly."
            ) from exc
        self._fh = fh
        self.is_held = True

    def release(self) -> None:
        if self._fh is None:
            self.is_held = False
            return
        try:
            fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
        finally:
            self._fh.close()
            self._fh = None
            self.is_held = False

    def __enter__(self) -> "ExclusiveGpuLock":
        self.acquire()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()


def run_parallel_rosetta_hbnet_and_score(
    jobs: Sequence[dict[str, Any]],
    *,
    rosetta_root: Path,
    xml_path: Path,
    rosetta_scripts_bin: Path,
    rosetta_score_bin: Path | None,
    rosetta_db: Path,
    full_bare_map: structure.FullBareStericMap | None,
    rosetta_workers: int = DEFAULT_ROSETTA_WORKERS,
    gpu_lock: ExclusiveGpuLock | None = None,
) -> list[dict[str, Any]]:
    """Run CPU-only Rosetta HBNet/FastDesign + Track 4B scoring across workers AFTER GPU lock release."""
    if gpu_lock is not None and gpu_lock.is_held:
        raise RuntimeError("Refusing to start CPU Rosetta fan-out while exclusive GPU lock is still held!")
    if not jobs:
        return []

    max_workers = max(1, int(rosetta_workers))
    tmp_dir = _default_tmp_dir()

    def _run_one(job: dict[str, Any]) -> dict[str, Any]:
        did = str(job["design_id"])
        r_sub = rosetta_root / did
        r_sub.mkdir(parents=True, exist_ok=True)
        raw_pdb = r_sub / f"{did}_raw_in.pdb"
        src_path = Path(job["src_struct"])
        worker.write_mpnn_input_pdb(
            src_path, raw_pdb, include_glycan_hetatm=True, include_ca_hetatm=False
        )
        r_in_man = prepare_rosetta_sugar_input_pdb(raw_pdb, r_sub / f"{did}_ros_in.pdb")
        r_cmd = build_rosetta_hbnet_fastdesign_cmd(
            rosetta_scripts_bin=rosetta_scripts_bin,
            rosetta_db=rosetta_db,
            in_pdb=r_in_man,
            xml_path=xml_path,
            out_dir=r_sub,
        )
        ros_env: dict[str, str] = {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "TZ": "UTC"}
        if tmp_dir is not None:
            ros_env["TMPDIR"] = str(tmp_dir)
        ros_err: str | None = None
        try:
            worker.run_cmd(r_cmd, cwd=r_sub, env=ros_env, log_path=r_sub / f"{did}_rosetta.log")
        except (RuntimeError, subprocess.CalledProcessError) as exc:
            ros_err = str(exc)

        out_pdbs = sorted(r_sub.glob(f"{r_in_man.stem}_*.pdb"))
        rosetta_ok = (ros_err is None) and bool(out_pdbs)
        if rosetta_ok:
            eval_struct = clean_rosetta_sugar_output_pdb(out_pdbs[0], r_sub / f"{did}_hbnet_clean.pdb")
        else:
            eval_struct = src_path

        sc_file = r_sub / "score.sc"
        sc_rows = polar_energy._parse_rosetta_scorefile(sc_file) if sc_file.exists() else {}
        hb_meta = next(iter(sc_rows.values()), {}) if sc_rows else {}

        gate = score_track4b_design(
            eval_struct,
            full_bare_map=full_bare_map,
            rosetta_score_bin=rosetta_score_bin,
            enforce_bsa_gate=bool(job.get("enforce_bsa_gate", True)),
            rosetta_hbnet_meta=hb_meta,
            rosetta_ok=rosetta_ok,
        )
        return {
            "design_id": did,
            "scaffold_id": job["scaffold_id"],
            "source_backbone": job["source_backbone"],
            "fold_class": job["fold_class"],
            "bb_id": job["bb_id"],
            "seq_source": job["seq_source"],
            "mpnn_id": job["mpnn_id"],
            "mpnn_conf": job["mpnn_conf"],
            "eval_struct": str(eval_struct),
            "rosetta_error": ros_err,
            **job["drift"],
            **gate,
        }

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(_run_one, jobs))


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Phase 1 GPU (RFD4 + conditional MPNN under lock) -> release lock -> Phase 2 CPU Rosetta -> Stage 3 Colab L4."""
    lock_path = Path(getattr(args, "gpu_lock_path", DEFAULT_GPU_LOCK_PATH))
    gpu_lock = ExclusiveGpuLock(lock_path)
    gpu_lock.acquire()

    os.environ["TZ"] = "UTC"
    tmp_dir = _default_tmp_dir()
    if tmp_dir is not None:
        os.environ["TMPDIR"] = str(tmp_dir)

    t0 = time.time()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    timings_tsv = args.run_dir / "timings.tsv"
    inputs_dir = args.run_dir / "inputs"
    rfd4_root = args.run_dir / "stage1_rfd4_partial"
    mpnn_root = args.run_dir / "stage2_mpnn"
    rosetta_root = args.run_dir / "stage2_rosetta_hbnet"
    for d in (inputs_dir, rfd4_root, mpnn_root, rosetta_root):
        d.mkdir(parents=True, exist_ok=True)

    fb_cif = args.full_bare_cif if args.full_bare_cif.exists() else DEFAULT_LOCAL_FULL_BARE_CIF
    smap = structure.load_full_bare_steric_map(
        fb_cif, s4_range=optc.S4_ALIGN_RANGE, exclude_ranges=((549, 726),)
    )

    xml_path = rosetta_root / "hbnet_fastdesign.xml"
    xml_path.write_text(build_rosetta_hbnet_fastdesign_xml(), encoding="utf-8")

    also_run_mpnn = bool(getattr(args, "also_run_ligandmpnn", False))
    fallback_mpnn = bool(getattr(args, "fallback_ligandmpnn_on_hygiene_fail", True))
    rosetta_workers = max(1, int(getattr(args, "rosetta_workers", DEFAULT_ROSETTA_WORKERS)))

    resumed_rows_by_sid: dict[str, list[dict[str, Any]]] = {}
    rosetta_jobs: list[dict[str, Any]] = []
    pending_sids: list[str] = []

    try:
        # Phase 1 (GPU under exclusive flock): Stage 1 RFD4 partial diffusion + native co-design inspection / conditional MPNN
        rfd4_env = build_rfd4_runtime_env(
            rfd4_dir=args.rfd4_dir, rfd4_data=args.rfd4_data, hf_home=args.hf_home, cpu_only=False
        )

        for sid in args.scaffolds:
            s2_done = rosetta_root / f".done_stage2_{sid}"
            s2_json = rosetta_root / f"stage2_{sid}_rows.json"
            if s2_done.exists() and s2_json.exists() and not args.force:
                resumed_rows_by_sid[sid] = json.loads(s2_json.read_text(encoding="utf-8"))
                continue

            pending_sids.append(sid)
            prep = prepare_scaffold_raw_complex_cif(
                sid, out_dir=inputs_dir / sid, full_bare_cif=fb_cif
            )
            ann_cif = inputs_dir / sid / f"{sid}_annotated.cif"
            if not ann_cif.exists() or args.force:
                author_and_validate_partial_diff_cif(
                    raw_complex_cif=Path(prep["raw_complex_cif"]),
                    out_annotated_cif=ann_cif,
                    pocket_loop_resids=prep["pocket_loop_resids"],
                    rfd4_dir=args.rfd4_dir,
                    rfd4_py=args.rfd4_py,
                    check_script=args.check_script,
                    inspect_script=args.inspect_script,
                )
            spec_yaml = inputs_dir / sid / f"spec_{sid}.yaml"
            spec_yaml.write_text(
                f"w12_t4b_{sid}:\n  input: {ann_cif}\n  input_as_annotated_cif: true\n",
                encoding="utf-8",
            )

            # Stage 1: Low-noise RFD4 partial diffusion (`T=10-20`)
            s1_dir = rfd4_root / sid
            s1_done = s1_dir / ".done_rfd4_partial"
            if not s1_done.exists() or args.force:
                t_s1 = time.time()
                ladder = tuple(b for b in BS_LADDER if b <= int(args.batch_size)) or (1,)
                for bs in ladder:
                    cmd = build_rfd4_partial_diff_cmd(
                        rfd4_gen=args.rfd4_gen,
                        spec_yaml=spec_yaml,
                        out_dir=s1_dir,
                        run_name=f"w12_t4b_{sid}",
                        n_backbones=args.n_backbones,
                        batch_size=bs,
                        partial_steps=args.partial_steps,
                        seed=args.seed + SCAFFOLD_SPECS[sid]["seed_offset"],
                    )
                    try:
                        worker.run_cmd(cmd, cwd=args.rfd4_dir, env=rfd4_env, log_path=s1_dir / f"rfd4_bs{bs}.log")
                        break
                    except RuntimeError as exc:
                        if bs == ladder[-1] or "memory" not in str(exc).lower():
                            raise
                s1_done.write_text(_utc_now() + "\n", encoding="utf-8")
                _append_timing(timings_tsv, f"stage1_rfd4_{sid}", time.time() - t_s1, f"n={args.n_backbones}")

            gen_cifs = sorted((s1_dir / "inference_samples").rglob("*_generated.cif"))
            if not gen_cifs:
                raise RuntimeError(f"Stage 1 partial diffusion produced 0 CIFs under {s1_dir}")

            # Stage 2A (`W11-49`): Evaluate RFD4 native co-design primary; run LigandMPNN only if opted in or hygiene failed
            t_mpnn = time.time()
            enforce_bsa = bool(
                SCAFFOLD_SPECS[sid]["anchored_to_sushi45"]
                or not getattr(args, "allow_unanchored_a2_bsa", False)
            )
            mpnn_ran_count = 0
            for bb_idx, bb_cif in enumerate(gen_cifs, start=1):
                bb_id = f"t4b_{sid}_bb{bb_idx:03d}"
                drift = measure_partial_diff_drift(
                    Path(prep["raw_complex_cif"]),
                    bb_cif,
                    pocket_loop_resids=prep["pocket_loop_resids"],
                    fixed_binder_resids=prep["fixed_binder_resids"],
                )
                nat = extract_rfd4_native_codesign_candidate(bb_cif, binder_chain="B")
                run_mpnn = should_run_ligandmpnn_for_rfd4_bb(
                    native_hygiene_ok=bool(nat["hygiene_ok"]),
                    also_run_ligandmpnn=also_run_mpnn,
                    fallback_on_hygiene_fail=fallback_mpnn,
                )
                base_job = {
                    "scaffold_id": sid,
                    "source_backbone": prep["source_label"],
                    "fold_class": prep["fold_class"],
                    "bb_id": bb_id,
                    "drift": drift,
                    "enforce_bsa_gate": enforce_bsa,
                }
                if nat["hygiene_ok"] or not run_mpnn:
                    rosetta_jobs.append(
                        {
                            **base_job,
                            "design_id": f"{bb_id}_nat",
                            "src_struct": str(bb_cif),
                            "seq_source": "rfd4_native",
                            "mpnn_id": 0,
                            "mpnn_conf": None,
                        }
                    )

                if run_mpnn:
                    mpnn_ran_count += 1
                    mpnn_in_pdb = mpnn_root / f"{bb_id}_in.pdb"
                    b_len, _ = worker.write_mpnn_input_pdb(
                        bb_cif, mpnn_in_pdb, include_glycan_hetatm=True, include_ca_hetatm=False
                    )
                    mpnn_out_dir = mpnn_root / bb_id
                    mpnn_cmd = build_track4b_ligandmpnn_cmd(
                        mpnn_py=args.mpnn_py,
                        mpnn_dir=args.mpnn_dir,
                        pdb_path=mpnn_in_pdb,
                        out_folder=mpnn_out_dir,
                        fixed_positions_1based=prep["fixed_binder_resids"],
                        lig_ckpt=args.lig_mpnn_ckpt,
                        sc_ckpt=args.sc_mpnn_ckpt,
                        seed=args.seed + SCAFFOLD_SPECS[sid]["seed_offset"] + bb_idx,
                        n_samples=args.n_mpnn,
                    )
                    worker.run_cmd(mpnn_cmd, cwd=args.mpnn_dir, env={"OMP_NUM_THREADS": "4"}, log_path=mpnn_root / f"{bb_id}.log")
                    seqs = _parse_clean_mpnn_seqs(mpnn_out_dir / "seqs" / f"{bb_id}_in.fa", binder_len=b_len)
                    mpnn_src = "ligandmpnn" if bool(nat["hygiene_ok"]) else "ligandmpnn_fallback"
                    for srec in seqs[: int(args.top_k_per_bb)]:
                        mpnn_id = int(srec["mpnn_id"])
                        packed_pdb = _resolve_packed_pdb_for_mpnn_id(mpnn_out_dir, mpnn_id)
                        rosetta_jobs.append(
                            {
                                **base_job,
                                "design_id": f"{bb_id}_m{mpnn_id:02d}",
                                "src_struct": str(packed_pdb),
                                "seq_source": mpnn_src,
                                "mpnn_id": mpnn_id,
                                "mpnn_conf": srec["mpnn_conf"],
                            }
                        )
                    if not nat["hygiene_ok"] and not seqs:
                        rosetta_jobs.append(
                            {
                                **base_job,
                                "design_id": f"{bb_id}_nat",
                                "src_struct": str(bb_cif),
                                "seq_source": "rfd4_native",
                                "mpnn_id": 0,
                                "mpnn_conf": None,
                            }
                        )
            _append_timing(
                timings_tsv,
                f"stage2_mpnn_{sid}",
                time.time() - t_mpnn,
                f"bbs={len(gen_cifs)},mpnn_runs={mpnn_ran_count}",
            )
    finally:
        gpu_lock.release()

    _log(f"Released GPU lock {lock_path}; launching CPU-only parallel Rosetta workers={rosetta_workers} jobs={len(rosetta_jobs)}")

    # Phase 2 (CPU-only parallel Rosetta HBNet/FastDesign + Track 4B scoring AFTER GPU lock release)
    t_ros = time.time()
    scored_rows = run_parallel_rosetta_hbnet_and_score(
        rosetta_jobs,
        rosetta_root=rosetta_root,
        xml_path=xml_path,
        rosetta_scripts_bin=args.rosetta_scripts_bin,
        rosetta_score_bin=args.rosetta_score_bin,
        rosetta_db=args.rosetta_db,
        full_bare_map=smap,
        rosetta_workers=rosetta_workers,
        gpu_lock=gpu_lock,
    )
    if rosetta_jobs:
        _append_timing(
            timings_tsv,
            "stage2_rosetta_parallel",
            time.time() - t_ros,
            f"workers={rosetta_workers},jobs={len(rosetta_jobs)}",
        )

    rows_by_sid: dict[str, list[dict[str, Any]]] = {sid: [] for sid in pending_sids}
    for row in scored_rows:
        rows_by_sid.setdefault(str(row["scaffold_id"]), []).append(row)
    for sid in pending_sids:
        sid_rows = rows_by_sid.get(sid, [])
        s2_json = rosetta_root / f"stage2_{sid}_rows.json"
        s2_done = rosetta_root / f".done_stage2_{sid}"
        s2_json.write_text(json.dumps(sid_rows, indent=2) + "\n", encoding="utf-8")
        s2_done.write_text(_utc_now() + "\n", encoding="utf-8")

    all_rows: list[dict[str, Any]] = []
    for sid in args.scaffolds:
        if sid in resumed_rows_by_sid:
            all_rows.extend(resumed_rows_by_sid[sid])
        else:
            all_rows.extend(rows_by_sid.get(sid, []))

    # Stage 3: Isolated Colab L4 AF3 bundle + Track 4 DE seeds
    t_s3 = time.time()
    bundle_meta = emit_colab_l4_bundle(
        all_rows,
        run_dir=args.run_dir,
        full_bare_cif=fb_cif,
        full_bare_json=args.full_bare_json,
        emit_top_if_empty=bool(getattr(args, "emit_top_if_empty", False)),
    )
    _append_timing(timings_tsv, "stage3_colab_l4", time.time() - t_s3, f"jsons={bundle_meta['n_colab_jsons']}")

    tsv_path = args.run_dir / "track4b_partial_diff_hbnet_ranked.tsv"
    cols = [
        "design_id", "scaffold_id", "fold_class", "seq_source", "rosetta_ok",
        "hard_pass", "polar_network_pass", "hygiene_000", "n_buns_gly_oh",
        "n_second_shell_buttresses", "ch_pi_trp_tyr", "full_bare_clash_3A",
        "bsa_prot_A2", "delta_e_polar_gly", "pocket_ca_rmsd_A",
        "fixed_ca_rmsd_A", "sequence",
    ]
    with tsv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r.get(k, "") for k in cols})

    seq_source_counts: dict[str, int] = {}
    for r in all_rows:
        src = str(r.get("seq_source", "unknown"))
        seq_source_counts[src] = seq_source_counts.get(src, 0) + 1

    completed_utc = _utc_now()
    summary = {
        "completed_utc": completed_utc,
        "elapsed_s": round(time.time() - t0, 1),
        "rosetta_workers": rosetta_workers,
        "also_run_ligandmpnn": also_run_mpnn,
        "fallback_ligandmpnn_on_hygiene_fail": fallback_mpnn,
        "n_designs": len(all_rows),
        "n_rosetta_ok": sum(1 for r in all_rows if r.get("rosetta_ok", True)),
        "n_hard_pass": sum(1 for r in all_rows if r.get("hard_pass")),
        "n_polar_network_pass": sum(1 for r in all_rows if r.get("polar_network_pass")),
        "seq_source_counts": seq_source_counts,
        "bundle_meta": bundle_meta,
        "tsv_path": str(tsv_path),
        "designs": all_rows,
    }
    (args.run_dir / "track4b_partial_diff_hbnet_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (args.run_dir / ".done_wave12_track4_partial_diff_hbnet").write_text(completed_utc + "\n", encoding="utf-8")
    _log(f"DONE n_designs={summary['n_designs']} n_rosetta_ok={summary['n_rosetta_ok']} n_hard_pass={summary['n_hard_pass']}")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 12 Track 4B: Partial Diffusion + LigandMPNN + Rosetta HBNet/FastDesign.")
    ap.add_argument("--dry-check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-rosetta-dry", action="store_true")
    ap.add_argument("--scaffolds", nargs="+", default=list(SCAFFOLD_SPECS.keys()))
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--gpu-lock-path", type=Path, default=DEFAULT_GPU_LOCK_PATH)
    ap.add_argument("--n-backbones", type=int, default=DEFAULT_N_BACKBONES)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--partial-steps", type=int, default=DEFAULT_PARTIAL_STEPS)
    ap.add_argument("--rosetta-workers", type=int, default=DEFAULT_ROSETTA_WORKERS)
    ap.add_argument("--n-mpnn", type=int, default=8)
    ap.add_argument("--top-k-per-bb", type=int, default=2)
    ap.add_argument("--also-run-ligandmpnn", action="store_true", default=False)
    ap.add_argument(
        "--fallback-ligandmpnn-on-hygiene-fail",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    ap.add_argument("--seed", type=int, default=20264401)
    ap.add_argument("--rfd4-dir", type=Path, default=DEFAULT_RFD4_DIR)
    ap.add_argument("--rfd4-py", type=Path, default=DEFAULT_RFD4_PY)
    ap.add_argument("--rfd4-gen", type=Path, default=DEFAULT_RFD4_GEN)
    ap.add_argument("--rfd4-data", type=Path, default=DEFAULT_RFD4_DATA)
    ap.add_argument("--hf-home", type=Path, default=DEFAULT_HF_HOME)
    ap.add_argument("--check-script", type=Path, default=DEFAULT_CHECK_SCRIPT)
    ap.add_argument("--inspect-script", type=Path, default=DEFAULT_INSPECT_SCRIPT)
    ap.add_argument("--mpnn-py", type=Path, default=DEFAULT_MPNN_PY)
    ap.add_argument("--mpnn-dir", type=Path, default=DEFAULT_MPNN_DIR)
    ap.add_argument("--lig-mpnn-ckpt", type=Path, default=DEFAULT_LIG_MPNN_CKPT)
    ap.add_argument("--sc-mpnn-ckpt", type=Path, default=DEFAULT_SC_MPNN_CKPT)
    ap.add_argument("--rosetta-scripts-bin", type=Path, default=DEFAULT_ROSETTA_SCRIPTS_BIN)
    ap.add_argument("--rosetta-score-bin", type=Path, default=DEFAULT_ROSETTA_SCORE_BIN)
    ap.add_argument("--rosetta-db", type=Path, default=DEFAULT_ROSETTA_DB)
    ap.add_argument("--full-bare-cif", type=Path, default=DEFAULT_FULL_BARE_CIF)
    ap.add_argument("--full-bare-json", type=Path, default=DEFAULT_FULL_BARE_JSON)
    ap.add_argument("--allow-unanchored-a2-bsa", action="store_true")
    ap.add_argument("--emit-top-if-empty", action="store_true")
    args = ap.parse_args()

    if not args.dry_check and not args.run:
        ap.error("Specify --dry-check or --run")
    if args.dry_check:
        print(json.dumps(run_dry_check(args), indent=2))
        return 0
    run_pipeline(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
