#!/usr/bin/env python3
"""Wave 10 Phase B — Track DE-M1A: Gal3C-C173S Outer-Loop AF3-Guided Directed Evolution.

Implements `glyco_binders/docs/WAVE10_1DAY_AUTONOMOUS_PLAN.md` §2 Phase B:
  - Starting scaffold: `WT_LECTIN-Gal3C-C173S` (`138 aa`, `0 Cys`, `0 sequon`, exact `9` native Pros).
  - Programmatically LOCKS:
      1. All `9` native Prolines (`idx0 = [3, 7, 9, 14, 26, 47, 78, 84, 93]`),
      2. All `7` canonical beta-Gal binding residues (`idx0 = [44, 46, 48, 61, 68, 71, 73]`,
         UniProt `H158, N160, R162, N174, W181, E184, R186`),
      3. All buried core residues (`RASA < 0.20`).
  - Selects up to `18` surface-exposed outer-groove positions (`4.0–10.0 A` from `A3G3F` branches
    `I-L / J-M / K-N` in `wt_lectin-gal3c-c173s_sushi4_a3g3f_s1_model.cif`, with a deterministic
    18-position fallback for offline unit tests). Enforces `0 Cys / 0 sequon / exact 9 native Pros`
    and locked canonical pocket on every candidate.
  - Homolog MSA Masking (`build_de_m1a_masked_msa_fields`):
      Updates row 0 (`query`) of `unpairedMsa` and `pairedMsa` from `wt_gal3c_c173s_data.json` to
      the candidate sequence, masks all `~18` designable positions with `'-'` in all homolog rows
      (`>= 1`, preserving lowercase insertions), and sets `templates = []`.
  - Single `AF3HotRunner` Elitist Population Search (`--generations 8 --pop-size 12 --elites 3`):
      - Gen 0: masked-MSA WT baseline + `7A_ctl` negative control.
      - Every candidate evaluated on `S4 + A3G3F` and `S4 bare` (hard reject if
        `bare_S4_ipTM >= 0.20` or `full_bare_clash_3A > 0` or `glyco_ipTM < 0.70`).
      - Conditional evaluation of `S4 + Man3` and `S4 + A2G2F` when `bare_S4_ipTM < 0.20` and
        `glyco_ipTM >= 0.78` (plus always on Gen-0 WT).
      - Exact multi-state objective:
        `1.0*glyco_ipTM(A3G3F) + 1.0*ipsae_gly(A3G3F) + 0.5*multi_antenna_bonus(>=2 of L/M/N)
         - 2.0*max(0, bare_S4_ipTM - 0.20) - 1.0*max(0, glyco_ipTM(Man3) - 0.30)
         - 0.8*max(0, glyco_ipTM(A2G2F) - 0.70)`
      - Gen-3 orthogonal `seed=2` stop gate: requires `>= 1` elite with `min_seed >= 0.80`,
        `bare_S4_ipTM < 0.20`, and (`A3G3F - A2G2F > +0.05` OR `multi_antenna >= 2`).
  - Final Validation (`top <= 3` elites + WT + `7A_ctl`):
      3-seed `S4 + A3G3F`, `S4 bare`, `S4 + Man3`, `S4 + A2G2F`, `411..726` dual-glycan
      (`N523 + N624`), `apo`, and (after explicit `AF3HotRunner` teardown!) `full994 + N624 A3G3F`.
      Emits `de_m1a_generations.tsv`, `de_m1a_summary.tsv`, `de_m1a_promoted.tsv`, `de_m1a_report.json`.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

DESIGN_DIR = Path(__file__).resolve().parent
HALL_DIR = DESIGN_DIR.parent / "hallucination"
COLAB_DIR = DESIGN_DIR.parent / "colab"
REPO_ROOT = DESIGN_DIR.parent.parent
for _p in (str(DESIGN_DIR), str(HALL_DIR), str(COLAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_common as cc  # noqa: E402
import n624_glyco_bench as gb  # noqa: E402
import n624_wave10_batch1_fusion as b1  # noqa: E402
import n624_wave10_colab_scorer as cs  # noqa: E402
import n624_wave10_dryrun as w10  # noqa: E402
import n624_wave10_m1_a as m1a  # noqa: E402
import n624_wave10_m1_whole_enzyme_check as m1w  # noqa: E402
import n624_wave10_m2_v3b as v3b  # noqa: E402
import n624_wave10_recovery_dryrun as rec  # noqa: E402
from af3_hall import predictor as hall_pred  # noqa: E402
from af3_hall import scoring as hall_score  # noqa: E402

LOG = logging.getLogger("n624_wave10_de_m1a")

# ---------------- Defaults & Constants ----------------
DEFAULT_RUN_DIR = "<DATA_ROOT>/pd/runs/2026-11-28_n624_wave10_de_m1a"
DEFAULT_WT_GAL3C_CIF = (
    "<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m1_a/af3_val/sushi4_a3g3f/"
    "wt_lectin-gal3c-c173s_sushi4_a3g3f_s1/wt_lectin-gal3c-c173s_sushi4_a3g3f_s1_model.cif"
)
DEFAULT_GAL3C_MSA_JSON = m1a.DEFAULT_GAL3C_MSA_JSON
DEFAULT_FULL_BARE_CIF = m1a.DEFAULT_FULL_BARE_CIF
DEFAULT_FULL_BARE_JSON = m1a.DEFAULT_FULL_BARE_JSON
DEFAULT_JAX_CACHE = m1a.DEFAULT_JAX_CACHE

GAL3C_WT_SEQ: str = cs.GAL3C_C173S_SEQ
GAL3C_7A_SEQ: str = m1a.GAL3C_C173S_7A_SEQ
GAL3C_LEN: int = len(GAL3C_WT_SEQ)  # 138 aa

# Programmatically locked positions (0-based into 138-aa Gal3C-C173S)
GAL3C_NATIVE_PRO_IDX0: tuple[int, ...] = (3, 7, 9, 14, 26, 47, 78, 84, 93)
GAL3C_CANONICAL_7_POCKET_IDX0: tuple[int, ...] = m1a.GAL3C_7A_POSITIONS_0BASED  # (44, 46, 48, 61, 68, 71, 73)
GAL3C_CANONICAL_7_EXPECTED_WT: tuple[str, ...] = m1a.GAL3C_7A_EXPECTED_WT       # (H, N, R, N, W, E, R)
assert tuple(i for i, ch in enumerate(GAL3C_WT_SEQ) if ch == "P") == GAL3C_NATIVE_PRO_IDX0

# Deterministic fallback 18 outer-groove 0-based indices (strictly disjoint from 9 native Pros & 7 pocket residues)
FALLBACK_OUTER_GROOVE_IDX0: tuple[int, ...] = (
    31, 33, 35, 42, 43, 45, 49, 50, 52, 54, 57, 59, 63, 66, 70, 72, 75, 81
)
assert len(FALLBACK_OUTER_GROOVE_IDX0) == 18
assert set(FALLBACK_OUTER_GROOVE_IDX0).isdisjoint(set(GAL3C_NATIVE_PRO_IDX0) | set(GAL3C_CANONICAL_7_POCKET_IDX0))

# Outer-groove alphabet: 18 non-Cys, non-Pro canonical AAs (polar/aromatic/charged favored for sugar recognition)
DE_M1A_ALPHABET: tuple[str, ...] = tuple("ADEFGHIKLMNQRSTVWY")

# A3G3F branch chains (I-L, J-M, K-N) and terminal Galactose chains (L, M, N)
A3G3F_BRANCH_CHAINS: tuple[str, ...] = ("I", "L", "J", "M", "K", "N")
A3G3F_TERMINAL_GAL_CHAINS: tuple[str, ...] = ("L", "M", "N")

# Exact covalent N-glycan trees for negative-selectivity screens (A2G2F = biantennary, Man3 = paucimannose core)
A3G3F_NODES: tuple[hall_pred.SugarNode, ...] = hall_pred.GLYCOFORM_TREES["A3G3F"]
A2G2F_NODES: tuple[hall_pred.SugarNode, ...] = (
    hall_pred.SugarNode("R1", "NAG", "ASN", "ND2", "C1"),
    hall_pred.SugarNode("R2", "NAG", "R1", "O4", "C1"),
    hall_pred.SugarNode("R_FUC", "FUC", "R1", "O6", "C1"),
    hall_pred.SugarNode("R3", "BMA", "R2", "O4", "C1"),
    hall_pred.SugarNode("R4", "MAN", "R3", "O3", "C1"),
    hall_pred.SugarNode("R5", "MAN", "R3", "O6", "C1"),
    hall_pred.SugarNode("R6", "NAG", "R4", "O2", "C1"),
    hall_pred.SugarNode("R8", "NAG", "R5", "O2", "C1"),
    hall_pred.SugarNode("R10", "GAL", "R6", "O4", "C1"),
    hall_pred.SugarNode("R12", "GAL", "R8", "O4", "C1"),
)
MAN3_NODES: tuple[hall_pred.SugarNode, ...] = (
    hall_pred.SugarNode("R1", "NAG", "ASN", "ND2", "C1"),
    hall_pred.SugarNode("R2", "NAG", "R1", "O4", "C1"),
    hall_pred.SugarNode("R3", "BMA", "R2", "O4", "C1"),
    hall_pred.SugarNode("R4", "MAN", "R3", "O3", "C1"),
    hall_pred.SugarNode("R5", "MAN", "R3", "O6", "C1"),
)
DE_M1A_GLYCOFORMS: dict[str, tuple[hall_pred.SugarNode, ...]] = {
    "A3G3F": A3G3F_NODES,
    "A2G2F": A2G2F_NODES,
    "Man3": MAN3_NODES,
}

# Tien et al. (2013) theoretical max ASA (A^2)
TIEN_MAX_ASA: dict[str, float] = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "E": 223.0, "Q": 225.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}

DE_M1A_SEARCH_BUCKETS: tuple[int, ...] = (256, 384, 512, 768)
DE_M1A_FULL994_BUCKETS: tuple[int, ...] = (1280, 1536)


def _as_float(val: Any, default: float = 0.0) -> float:
    return m1a._as_float(val, default)


def _as_int(val: Any, default: int = 0) -> int:
    return m1a._as_int(val, default)


def _write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


# ---------------- Hygiene, Locked Positions & Outer-Groove Selector ----------------
def check_gal3c_de_hygiene(seq: str, *, allow_7a_ctl: bool = False) -> dict[str, Any]:
    """Enforce `0 Cys / 0 sequon / exact 9 native Pros` + intact 7 canonical beta-Gal pocket residues."""
    s = str(seq or "").strip().upper()
    hyg = w10.count_seq_hygiene(s)
    pro_idx0 = tuple(i for i, ch in enumerate(s) if ch == "P")
    exact_9_pro = (pro_idx0 == GAL3C_NATIVE_PRO_IDX0)
    if allow_7a_ctl:
        pocket_ok = len(s) == GAL3C_LEN and all(s[i] == "A" for i in GAL3C_CANONICAL_7_POCKET_IDX0)
    else:
        pocket_ok = len(s) == GAL3C_LEN and all(
            s[i] == wt for i, wt in zip(GAL3C_CANONICAL_7_POCKET_IDX0, GAL3C_CANONICAL_7_EXPECTED_WT)
        )
    valid = bool(
        len(s) == GAL3C_LEN
        and hyg["cys_cnt"] == 0
        and hyg["sequon_cnt"] == 0
        and exact_9_pro
        and pocket_ok
    )
    return {
        "cys_cnt": int(hyg["cys_cnt"]),
        "pro_cnt": int(hyg["pro_cnt"]),
        "sequon_cnt": int(hyg["sequon_cnt"]),
        "exact_9_native_pro_ok": int(exact_9_pro),
        "canonical_7_pocket_ok": int(pocket_ok),
        "de_m1a_hygiene_ok": int(valid),
    }


def select_outer_groove_positions(
    wt_cif_path: Path | None,
    *,
    wt_seq: str = GAL3C_WT_SEQ,
    max_positions: int = 18,
    min_dist_a: float = 4.0,
    max_dist_a: float = 10.0,
    min_rasa: float = 0.20,
    binder_chain: str = "B",
    branch_chains: Sequence[str] = A3G3F_BRANCH_CHAINS,
) -> tuple[list[int], dict[str, Any]]:
    """Select up to `18` surface-exposed outer-groove 0-based indices (`4.0–10.0 A` from `A3G3F` `I-L/J-M/K-N`).

    Programmatically locks all `9` native Prolines, all `7` canonical beta-Gal pocket residues, and
    buried core (`RASA < min_rasa`). Falls back deterministically to `FALLBACK_OUTER_GROOVE_IDX0` if
    `wt_cif_path` is absent or lacks A3G3F branch chains.
    """
    locked_hard = set(GAL3C_NATIVE_PRO_IDX0) | set(GAL3C_CANONICAL_7_POCKET_IDX0)
    if wt_cif_path is None or not Path(wt_cif_path).exists():
        pos = [i for i in FALLBACK_OUTER_GROOVE_IDX0 if i not in locked_hard][: int(max_positions)]
        return sorted(pos), {
            "source": "deterministic_fallback",
            "cif_path": str(wt_cif_path or ""),
            "locked_pro_idx0": list(GAL3C_NATIVE_PRO_IDX0),
            "locked_pocket_idx0": list(GAL3C_CANONICAL_7_POCKET_IDX0),
            "locked_buried_idx0": [],
            "selected_idx0": sorted(pos),
            "selected_1based_lgals3": [i + 113 for i in sorted(pos)],
        }

    atoms = cc.parse_struct_heavy_atoms(Path(wt_cif_path))
    b_atoms = [a for a in atoms if str(a["chain"]) == binder_chain and str(a.get("group", "ATOM")).upper() == "ATOM"]
    branch_set = set(branch_chains)
    br_xyz = np.asarray([a["xyz"] for a in atoms if str(a["chain"]) in branch_set], dtype=np.float64)
    if not b_atoms or len(br_xyz) == 0:
        pos = [i for i in FALLBACK_OUTER_GROOVE_IDX0 if i not in locked_hard][: int(max_positions)]
        return sorted(pos), {
            "source": "fallback_missing_branch_atoms",
            "cif_path": str(wt_cif_path),
            "locked_pro_idx0": list(GAL3C_NATIVE_PRO_IDX0),
            "locked_pocket_idx0": list(GAL3C_CANONICAL_7_POCKET_IDX0),
            "locked_buried_idx0": [],
            "selected_idx0": sorted(pos),
            "selected_1based_lgals3": [i + 113 for i in sorted(pos)],
        }

    b_xyz = np.asarray([a["xyz"] for a in b_atoms], dtype=np.float64)
    b_els = [str(a.get("el") or "C") for a in b_atoms]
    atom_sasa = cc.shrake_rupley_atom_sasa(b_xyz, b_els)

    by_res: dict[int, list[int]] = {}
    for idx, a in enumerate(b_atoms):
        by_res.setdefault(int(a["resnum"]), []).append(idx)

    buried_idx0: list[int] = []
    groove_cands: list[tuple[float, float, int]] = []
    for rnum in sorted(by_res):
        idx0 = rnum - 1
        if idx0 < 0 or idx0 >= len(wt_seq):
            continue
        idxs = by_res[rnum]
        aa1 = wt_seq[idx0]
        rasa = float(atom_sasa[idxs].sum()) / float(TIEN_MAX_ASA.get(aa1, 180.0))
        if rasa < float(min_rasa):
            buried_idx0.append(idx0)
            continue
        if idx0 in locked_hard:
            continue
        pts = b_xyz[idxs]
        d_min = float(np.linalg.norm(pts[:, None, :] - br_xyz[None, :, :], axis=-1).min())
        if float(min_dist_a) <= d_min <= float(max_dist_a):
            groove_cands.append((d_min, -rasa, idx0))

    groove_cands.sort()
    selected = sorted(x[2] for x in groove_cands[: int(max_positions)])
    # Ensure non-empty even on sparse synthetic CIFs
    if not selected:
        selected = sorted(
            i for i in FALLBACK_OUTER_GROOVE_IDX0 if i not in locked_hard and i not in set(buried_idx0)
        )[: int(max_positions)]
    return selected, {
        "source": "wt_gal3c_cif_outer_groove",
        "cif_path": str(wt_cif_path),
        "locked_pro_idx0": list(GAL3C_NATIVE_PRO_IDX0),
        "locked_pocket_idx0": list(GAL3C_CANONICAL_7_POCKET_IDX0),
        "locked_buried_idx0": sorted(buried_idx0),
        "n_groove_in_shell": len(groove_cands),
        "selected_idx0": selected,
        "selected_1based_lgals3": [i + 113 for i in selected],
        "selected_wt_tags": [f"{wt_seq[i]}{i + 1}(LGALS3:{i + 113})" for i in selected],
    }


# ---------------- Homolog MSA Masking ----------------
def _mask_gal3c_a3m_for_candidate(
    a3m_text: str,
    cand_seq: str,
    masked_cols_0based: Sequence[int],
) -> str:
    """Update query row 0 to `cand_seq` and replace `masked_cols_0based` with `'-'` in all homolog rows `>= 1`."""
    if not str(a3m_text or "").strip():
        return ""
    recs = hall_pred.parse_a3m(a3m_text)
    if not recs:
        return ""
    c_u = str(cand_seq).strip().upper()
    mask_set = {int(c) for c in masked_cols_0based}

    out_chunks: list[str] = []
    for rec_idx, (hdr, row) in enumerate(recs):
        if rec_idx == 0:
            q_match = [ch for ch in row if not ch.islower()]
            if len(q_match) != len(c_u):
                raise ValueError(f"A3M query match length {len(q_match)} != candidate length {len(c_u)}")
            out_chunks.append(f"{hdr}\n{c_u}\n")
            continue
        chars = list(row)
        col = 0
        for i, ch in enumerate(chars):
            if ch.islower():
                continue
            if col in mask_set:
                chars[i] = "-"
            col += 1
        if col != len(c_u):
            raise ValueError(f"A3M homolog row {rec_idx} match length {col} != {len(c_u)}")
        out_chunks.append(f"{hdr}\n{''.join(chars)}\n")
    return "".join(out_chunks)


def build_de_m1a_masked_msa_fields(
    gal3c_msa_json: Path | Mapping[str, Any],
    *,
    cand_seq: str,
    designable_idx0: Sequence[int],
    is_7a_ctl: bool = False,
) -> tuple[str, str, list[Any]]:
    """Build `(unpairedMsa, "", [])` with query updated to `cand_seq`, designable cols masked in homologs, and `pairedMsa=""` / `templates=[]` ALWAYS."""
    if isinstance(gal3c_msa_json, (str, Path)):
        payload = json.loads(Path(gal3c_msa_json).read_text(encoding="utf-8"))
    else:
        payload = dict(gal3c_msa_json)

    prot: Mapping[str, Any] | None = None
    for ent in payload.get("sequences") or []:
        if isinstance(ent, Mapping) and "protein" in ent:
            prot = ent["protein"]
            break
    if prot is None:
        raise ValueError("Missing protein entry in wt_gal3c_c173s_data.json")

    raw_unp = str(prot.get("unpairedMsa") or "")
    if len(hall_pred.parse_a3m(raw_unp)) < 5:
        raise ValueError("wt_gal3c_c173s_data.json has < 5 sequences in unpairedMsa (refusing single-seq)")

    mask_cols = set(int(i) for i in designable_idx0)
    if is_7a_ctl:
        mask_cols |= set(GAL3C_CANONICAL_7_POCKET_IDX0)

    masked_unp = _mask_gal3c_a3m_for_candidate(raw_unp, cand_seq, sorted(mask_cols))
    # Strip Gal3C pairedMsa unconditionally to prevent spurious cross-species pairing with Factor C.
    return masked_unp, "", []


# ---------------- AF3 Payload Builders (`A3G3F`, `A2G2F`, `Man3`, `bare`, `apo`, `dual`, `full994`) ----------------
def build_de_m1a_af3_json(
    *,
    name: str,
    target_seq: str | None,
    target_msa_fields: tuple[str, str, list[Any]] | None,
    binder_seq: str,
    binder_msa_fields: tuple[str, str, list[Any]],
    glycoform: str | None = "A3G3F",
    glycan_anchors_1based: Sequence[int] = (),
    seed: int = 1,
) -> dict[str, Any]:
    """Build AF3 JSON for DE-M1A supporting `A3G3F`, `A2G2F`, `Man3`, `bare`, `apo`, `dual`, and `full994`."""
    b_u = str(binder_seq).strip().upper()
    b_unp, b_par, b_tpl = binder_msa_fields
    if target_seq is None:
        return {
            "name": name,
            "modelSeeds": [int(seed)],
            "dialect": "alphafold3",
            "version": 1,
            "sequences": [
                {"protein": {"id": "B", "sequence": b_u, "unpairedMsa": b_unp, "pairedMsa": b_par, "templates": list(b_tpl)}}
            ],
        }

    t_u = str(target_seq).strip().upper()
    t_unp, t_par, t_tpl = target_msa_fields if target_msa_fields is not None else (f">A\n{t_u}\n", "", [])
    sequences: list[dict[str, Any]] = [
        {"protein": {"id": "A", "sequence": t_u, "unpairedMsa": t_unp, "pairedMsa": t_par, "templates": list(t_tpl)}},
        {"protein": {"id": "B", "sequence": b_u, "unpairedMsa": b_unp, "pairedMsa": b_par, "templates": list(b_tpl)}},
    ]
    bonded: list[list[list[Any]]] = []

    if glycoform is not None and glycan_anchors_1based:
        if glycoform not in DE_M1A_GLYCOFORMS:
            raise ValueError(f"Unsupported glycoform {glycoform!r}; expected one of {sorted(DE_M1A_GLYCOFORMS)}")
        nodes = DE_M1A_GLYCOFORMS[glycoform]
        next_code = ord("C")
        for anc_pos in glycan_anchors_1based:
            pos_i = int(anc_pos)
            if pos_i < 1 or pos_i > len(t_u) or t_u[pos_i - 1] != "N":
                raise ValueError(f"Glycan anchor A:{pos_i} is not ASN in target sequence")
            node_to_cid: dict[str, str] = {}
            for nd in nodes:
                cid = chr(next_code)
                next_code += 1
                node_to_cid[nd.node_id] = cid
                sequences.append({"ligand": {"id": cid, "ccdCodes": [nd.ccd]}})
                if nd.parent_id == "ASN":
                    bonded.append([["A", pos_i, nd.parent_atom], [cid, 1, nd.child_atom]])
                else:
                    bonded.append([[node_to_cid[nd.parent_id], 1, nd.parent_atom], [cid, 1, nd.child_atom]])

    payload: dict[str, Any] = {
        "name": name,
        "modelSeeds": [int(seed)],
        "dialect": "alphafold3",
        "version": 1,
        "sequences": sequences,
    }
    if bonded:
        payload["bondedAtomPairs"] = bonded
    return payload


# ---------------- Multi-Antenna Contacts, Objective Scoring & Gen-3 Stop Gate ----------------
def compute_multi_antenna_contacts(
    cif_path: Path,
    *,
    binder_chain: str = "B",
    cutoff: float = 4.5,
    min_atoms_per_gal: int = 3,
) -> dict[str, Any]:
    """Count contacts to each `A3G3F` terminal Gal (`L, M, N`) and branch (`I-L, J-M, K-N`)."""
    atoms = cc.parse_struct_heavy_atoms(Path(cif_path))
    b_xyz = np.asarray(
        [a["xyz"] for a in atoms if str(a["chain"]) == binder_chain and str(a.get("group", "ATOM")).upper() == "ATOM"],
        dtype=np.float64,
    )

    def _chain_hits(cids: Sequence[str]) -> int:
        pts = np.asarray([a["xyz"] for a in atoms if str(a["chain"]) in set(cids)], dtype=np.float64)
        if len(b_xyz) == 0 or len(pts) == 0:
            return 0
        dm = np.linalg.norm(b_xyz[:, None, :] - pts[None, :, :], axis=-1)
        return int(np.sum(dm.min(axis=1) <= float(cutoff)))

    gal_l = _chain_hits(("L",))
    gal_m = _chain_hits(("M",))
    gal_n = _chain_hits(("N",))
    br_il = _chain_hits(("I", "L"))
    br_jm = _chain_hits(("J", "M"))
    br_kn = _chain_hits(("K", "N"))
    n_gal_engaged = sum(1 for c in (gal_l, gal_m, gal_n) if c >= int(min_atoms_per_gal))
    return {
        "gal_L_c45": gal_l,
        "gal_M_c45": gal_m,
        "gal_N_c45": gal_n,
        "branch_IL_c45": br_il,
        "branch_JM_c45": br_jm,
        "branch_KN_c45": br_kn,
        "multi_antenna_gal_cnt": int(n_gal_engaged),
        "multi_antenna_bonus": int(n_gal_engaged >= 2),
    }


def compute_de_m1a_objective(
    *,
    a3g3f_glyco_ipTM: float,
    ipsae_gly: float,
    multi_antenna_gal_cnt: int,
    bare_S4_ipTM: float,
    man3_glyco_ipTM: float | None = None,
    a2g2f_glyco_ipTM: float | None = None,
    full_bare_clash_3A: int = 0,
) -> dict[str, Any]:
    """Compute exact §2 Phase B Track DE-M1A multi-state fitness + hard-kill rejection flag."""
    hard_reject_reasons: list[str] = []
    if float(bare_S4_ipTM) >= 0.20:
        hard_reject_reasons.append(f"bare_S4_ipTM={bare_S4_ipTM:.4f}>=0.20")
    if int(full_bare_clash_3A) > 0:
        hard_reject_reasons.append(f"full_bare_clash_3A={full_bare_clash_3A}>0")
    if float(a3g3f_glyco_ipTM) < 0.70:
        hard_reject_reasons.append(f"a3g3f_glyco_ipTM={a3g3f_glyco_ipTM:.4f}<0.70")

    ma_bonus = 1.0 if int(multi_antenna_gal_cnt) >= 2 else 0.0
    # Default unevaluated selectivity screens pessimistically to 1.0 so skipping screens can never inflate fitness.
    man3_v = 1.0 if man3_glyco_ipTM is None else float(man3_glyco_ipTM)
    a2g2f_v = 1.0 if a2g2f_glyco_ipTM is None else float(a2g2f_glyco_ipTM)

    raw_score = (
        1.0 * float(a3g3f_glyco_ipTM)
        + 1.0 * float(ipsae_gly)
        + 0.5 * ma_bonus
        - 2.0 * max(0.0, float(bare_S4_ipTM) - 0.20)
        - 1.0 * max(0.0, man3_v - 0.30)
        - 0.8 * max(0.0, a2g2f_v - 0.70)
    )
    hard_rejected = int(len(hard_reject_reasons) > 0)
    return {
        "de_m1a_raw_score": round(float(raw_score), 4),
        "de_m1a_fitness": round(float(raw_score), 4) if not hard_rejected else round(float(raw_score) - 10.0, 4),
        "hard_rejected": hard_rejected,
        "hard_reject_reason": ";".join(hard_reject_reasons),
        "multi_antenna_bonus": int(ma_bonus),
        "a3g3f_minus_a2g2f": round(float(a3g3f_glyco_ipTM) - float(a2g2f_glyco_ipTM), 4)
        if a2g2f_glyco_ipTM is not None
        else "",
        "a3g3f_minus_man3": round(float(a3g3f_glyco_ipTM) - float(man3_glyco_ipTM), 4)
        if man3_glyco_ipTM is not None
        else "",
    }


def evaluate_gen3_stop_gate(elite_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Evaluate §2 Phase B Gen-3 orthogonal `seed=2` stop gate on top evolved elites.

    Requires `>= 1` elite satisfying:
      - `min_seed_glyco_ipTM >= 0.80` (`min(s1, s2)`),
      - `bare_S4_ipTM < 0.20`,
      - `full_bare_clash_3A == 0`,
      - (`a3g3f_glyco_ipTM - a2g2f_glyco_ipTM > 0.05`) OR (`multi_antenna_gal_cnt >= 2`).
    """
    pass_ids: list[str] = []
    details: list[dict[str, Any]] = []
    for r in elite_rows:
        did = str(r.get("design_id") or "")
        s1 = _as_float(r.get("a3g3f_glyco_ipTM"))
        s2 = _as_float(r.get("a3g3f_s2_glyco_ipTM"), 0.0)
        min_s = min(s1, s2)
        bare = _as_float(r.get("bare_S4_ipTM"), 1.0)
        clash = _as_int(r.get("full_bare_clash_3A"), 999)
        ma = _as_int(r.get("multi_antenna_gal_cnt"), 0)
        raw_a2 = r.get("a2g2f_glyco_ipTM")
        delta_a2 = (s1 - float(raw_a2)) if raw_a2 not in (None, "") else -99.0
        ok = bool(
            min_s >= 0.80
            and bare < 0.20
            and clash == 0
            and ((delta_a2 > 0.05) or (ma >= 2))
        )
        if ok:
            pass_ids.append(did)
        details.append(
            {
                "design_id": did,
                "min_seed_glyco_ipTM": round(min_s, 4),
                "bare_S4_ipTM": round(bare, 4),
                "full_bare_clash_3A": clash,
                "a3g3f_minus_a2g2f": round(delta_a2, 4) if raw_a2 not in (None, "") else None,
                "multi_antenna_gal_cnt": ma,
                "gen3_elite_pass": ok,
            }
        )
    return {
        "gen3_gate_passed": len(pass_ids) >= 1,
        "n_elites_checked": len(elite_rows),
        "n_elites_passed": len(pass_ids),
        "passing_elite_ids": pass_ids,
        "details": details,
    }


def _diff_vs_wt(seq: str, wt_seq: str = GAL3C_WT_SEQ) -> str:
    muts = [f"{w}{i + 1}{a}" for i, (w, a) in enumerate(zip(wt_seq, seq)) if w != a]
    return ",".join(muts) if muts else "WT"


def propose_next_generation(
    elites: Sequence[Mapping[str, Any]],
    *,
    designable_idx0: Sequence[int],
    seen_seqs: set[str],
    pop_size: int,
    generation: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Propose `pop_size` unique, hygiene-verified (`0 Cys / 0 sequon / exact 9 Pros`) children via 1–2 muts + recombination."""
    des_list = sorted(int(i) for i in designable_idx0)
    if not elites or not des_list:
        return []

    children: list[dict[str, Any]] = []
    local_seen = set(seen_seqs)
    max_attempts = int(pop_size) * 40
    attempts = 0
    while len(children) < int(pop_size) and attempts < max_attempts:
        attempts += 1
        p1 = elites[int(rng.integers(0, len(elites)))]
        chars = list(str(p1["sequence"]).strip().upper())
        parent_tag = str(p1["design_id"])

        # Optional uniform crossover on designable columns when >= 2 elites exist
        if len(elites) >= 2 and float(rng.random()) < 0.30:
            p2 = elites[int(rng.integers(0, len(elites)))]
            s2 = str(p2["sequence"]).strip().upper()
            for idx0 in des_list:
                if float(rng.random()) < 0.5:
                    chars[idx0] = s2[idx0]

        # Apply 1–2 point substitutions strictly inside designable_idx0
        n_mut = 2 if (len(des_list) >= 2 and float(rng.random()) < 0.45) else 1
        chosen = rng.choice(des_list, size=n_mut, replace=False).tolist()
        for idx0 in chosen:
            cur_aa = chars[int(idx0)]
            opts = [aa for aa in DE_M1A_ALPHABET if aa != cur_aa]
            chars[int(idx0)] = str(opts[int(rng.integers(0, len(opts)))])

        cand_seq = "".join(chars)
        if cand_seq in local_seen:
            continue
        hyg = check_gal3c_de_hygiene(cand_seq, allow_7a_ctl=False)
        if hyg["de_m1a_hygiene_ok"] != 1:
            continue

        local_seen.add(cand_seq)
        cid = f"WT_LECTIN-Gal3C-DE_g{generation:02d}_c{len(children) + 1:02d}"
        children.append(
            {
                "design_id": cid,
                "generation": int(generation),
                "parent_id": parent_tag,
                "sequence": cand_seq,
                "mutation_set": _diff_vs_wt(cand_seq),
                "n_muts_vs_wt": sum(1 for a, b in zip(GAL3C_WT_SEQ, cand_seq) if a != b),
                "is_ctl": 0,
                "control_type": "",
                **hyg,
            }
        )
    return children


# ---------------- AF3 Candidate Evaluation Helpers ----------------
def _extract_glyco_iptm(summary: Mapping[str, Any], n_sugars: int) -> float:
    mat = summary.get("chain_pair_iptm") or []
    if len(mat) >= 2 + n_sugars:
        vals = [float(mat[1][j]) for j in range(2, 2 + n_sugars) if mat[1][j] is not None]
        if vals:
            return round(max(vals), 4)
    return round(float(gb.extract_af3_chain_iptms(summary, bare=False).get("glyco_binder_vs_glycan_iptm") or 0.0), 4)


def _eval_de_m1a_candidate(
    *,
    runner: Any,
    run_dir: Path,
    cand: Mapping[str, Any],
    gal3c_msa_payload: Mapping[str, Any],
    designable_idx0: Sequence[int],
    s4_seq: str,
    s4_msa: tuple[str, str, list[Any]],
    full_bare_atoms: Sequence[Mapping[str, Any]],
    force_selectivity_screens: bool = False,
) -> dict[str, Any]:
    """Evaluate `S4 + A3G3F`, `S4 bare`, and conditionally `S4 + Man3` & `S4 + A2G2F` on one candidate."""
    did = str(cand["design_id"])
    seq = str(cand["sequence"]).strip().upper()
    is_7a = str(cand.get("control_type") or "") == "gal3c_7a_ctl"
    b_msa = build_de_m1a_masked_msa_fields(
        gal3c_msa_payload, cand_seq=seq, designable_idx0=designable_idx0, is_7a_ctl=is_7a
    )
    af3_dir = run_dir / "af3_cache"

    # 1. S4 + A3G3F (seed=1)
    jn_a3 = f"{did}_s4_a3g3f_s1".lower()
    cp_a3, sm_a3, cf_a3 = rec._run_or_load_af3(
        runner, af3_dir / "s4_a3g3f", jn_a3,
        build_de_m1a_af3_json(
            name=jn_a3, target_seq=s4_seq, target_msa_fields=s4_msa,
            binder_seq=seq, binder_msa_fields=b_msa, glycoform="A3G3F",
            glycan_anchors_1based=(int(m1w.SUSHI4_CROP_N624_RES),), seed=1,
        ),
    )
    sc_a3 = m1a.score_m1_a_cofold(
        design_id=did, context="sushi4_a3g3f", raw_cif=cp_a3, summary=sm_a3, confidences=cf_a3,
        full_bare_atoms=full_bare_atoms, out_norm_cif=run_dir / "norm_cifs" / f"{jn_a3}.cif",
    )
    ma = compute_multi_antenna_contacts(cp_a3)

    # 2. S4 bare (seed=1)
    jn_b = f"{did}_s4_bare_s1".lower()
    cp_b, sm_b, _ = rec._run_or_load_af3(
        runner, af3_dir / "s4_bare", jn_b,
        build_de_m1a_af3_json(
            name=jn_b, target_seq=s4_seq, target_msa_fields=s4_msa,
            binder_seq=seq, binder_msa_fields=b_msa, glycoform=None, seed=1,
        ),
    )
    bare_iptm = round(float(sm_b.get("iptm") or 0.0), 4)
    b_atoms = cc.parse_struct_heavy_atoms(cp_b)
    a_b_xyz = np.asarray([a["xyz"] for a in b_atoms if str(a["chain"]) == "A" and str(a.get("group", "ATOM")).upper() == "ATOM"], dtype=np.float64)
    b_b_xyz = np.asarray([a["xyz"] for a in b_atoms if str(a["chain"]) == "B" and str(a.get("group", "ATOM")).upper() == "ATOM"], dtype=np.float64)
    bare_c45 = int(np.sum(np.linalg.norm(b_b_xyz[:, None, :] - a_b_xyz[None, :, :], axis=-1).min(axis=1) <= 4.5)) if len(a_b_xyz) and len(b_b_xyz) else 0

    # 3. Conditional S4 + Man3 & S4 + A2G2F (run for all non-hard-rejected candidates)
    a3_iptm = float(sc_a3["glyco_ipTM"])
    fb_clash = int(sc_a3["full_bare_clash_3A"])
    run_sel = bool(force_selectivity_screens or (bare_iptm < 0.20 and a3_iptm >= 0.70 and fb_clash == 0))
    man3_iptm: float | None = None
    a2g2f_iptm: float | None = None
    if run_sel:
        jn_m3 = f"{did}_s4_man3_s1".lower()
        _, sm_m3, _ = rec._run_or_load_af3(
            runner, af3_dir / "s4_man3", jn_m3,
            build_de_m1a_af3_json(
                name=jn_m3, target_seq=s4_seq, target_msa_fields=s4_msa,
                binder_seq=seq, binder_msa_fields=b_msa, glycoform="Man3",
                glycan_anchors_1based=(int(m1w.SUSHI4_CROP_N624_RES),), seed=1,
            ),
        )
        man3_iptm = _extract_glyco_iptm(sm_m3, len(MAN3_NODES))

        jn_a2 = f"{did}_s4_a2g2f_s1".lower()
        _, sm_a2, _ = rec._run_or_load_af3(
            runner, af3_dir / "s4_a2g2f", jn_a2,
            build_de_m1a_af3_json(
                name=jn_a2, target_seq=s4_seq, target_msa_fields=s4_msa,
                binder_seq=seq, binder_msa_fields=b_msa, glycoform="A2G2F",
                glycan_anchors_1based=(int(m1w.SUSHI4_CROP_N624_RES),), seed=1,
            ),
        )
        a2g2f_iptm = _extract_glyco_iptm(sm_a2, len(A2G2F_NODES))

    obj = compute_de_m1a_objective(
        a3g3f_glyco_ipTM=a3_iptm,
        ipsae_gly=float(sc_a3["ipsae_glycan_min"]),
        multi_antenna_gal_cnt=int(ma["multi_antenna_gal_cnt"]),
        bare_S4_ipTM=bare_iptm,
        man3_glyco_ipTM=man3_iptm,
        a2g2f_glyco_ipTM=a2g2f_iptm,
        full_bare_clash_3A=fb_clash,
    )
    return {
        **w10.make_lineage_fields(
            module_role="M1_DE_M1A",
            parent_backbone_id="WT_Gal3C_C173S",
            sequence_track="wt_lectin_de_m1a" if not is_7a else "wt_lectin_7a_ctl",
            parent_wt_id=str(cand.get("parent_id") or "WT_LECTIN-Gal3C-C173S"),
            mutation_set=str(cand.get("mutation_set") or _diff_vs_wt(seq)),
            oracle_seed="1",
            seq=seq,
        ),
        "design_id": did,
        "sequence": seq,
        "generation": int(cand.get("generation", 0)),
        "is_ctl": int(cand.get("is_ctl", 0)),
        "control_type": str(cand.get("control_type") or ""),
        "n_muts_vs_wt": int(cand.get("n_muts_vs_wt", 0)),
        **check_gal3c_de_hygiene(seq, allow_7a_ctl=is_7a),
        "a3g3f_glyco_ipTM": round(a3_iptm, 4),
        "a3g3f_prot_ipTM": round(float(sc_a3["protein_ipTM"]), 4),
        "ipsae_glycan_min": round(float(sc_a3["ipsae_glycan_min"]), 4),
        "m1_n624_gly_c45": int(sc_a3["m1_n624_gly_c45"]),
        "m1_sushi4_c45": int(sc_a3["m1_sushi4_c45"]),
        "glyco_stereo_ok": int(sc_a3["glyco_stereo_ok"]),
        "full_bare_clash_3A": fb_clash,
        "binder_pLDDT": round(float(sc_a3["binder_pLDDT"]), 2),
        "rg_norm": sc_a3["rg_norm"],
        "max_single_helix_frac": sc_a3["max_single_helix_frac"],
        "globularity_ok": int(sc_a3["globularity_ok"]),
        **ma,
        "bare_S4_ipTM": bare_iptm,
        "bare_S4_prot_c45": bare_c45,
        "selectivity_evaluated": int(run_sel),
        "man3_glyco_ipTM": "" if man3_iptm is None else round(man3_iptm, 4),
        "a2g2f_glyco_ipTM": "" if a2g2f_iptm is None else round(a2g2f_iptm, 4),
        **obj,
        "s4_a3g3f_cif": str(cp_a3),
        "s4_bare_cif": str(cp_b),
    }


def evaluate_de_m1a_pass(row: Mapping[str, Any]) -> int:
    """Hard promotion gate for final validated Track DE-M1A candidates (`glyco_stereo_ok` kept as diagnostic)."""
    if _as_int(row.get("is_ctl")) == 1 or str(row.get("control_type") or "").strip():
        return 0
    return int(
        _as_int(row.get("de_m1a_hygiene_ok")) == 1
        and _as_int(row.get("hard_rejected"), 1) == 0
        and _as_float(row.get("glyco_3seed_mean_ipTM")) >= 0.85
        and _as_float(row.get("glyco_3seed_min_ipTM")) >= 0.80
        and _as_float(row.get("bare_S4_ipTM"), 1.0) < 0.20
        and _as_int(row.get("m1_n624_gly_c45")) >= 15
        and _as_int(row.get("full_bare_clash_3A"), 999) == 0
        and _as_int(row.get("full994_clash_3A"), 999) == 0
        and _as_float(row.get("full994_glyco_ipTM")) >= 0.30
        and _as_int(row.get("full994_n624_gly_c45")) >= 25
        and _as_int(row.get("dual_n523_gly_c45"), 999) == 0
        and _as_float(row.get("apo_pLDDT")) >= 80.0
        and _as_float(row.get("apo_ca_rmsd"), 99.0) <= 2.0
    )


# ---------------- Main Pipeline Stages ----------------
def cmd_dry_check(args: argparse.Namespace) -> int:
    """Fast self-check verifying locked residues, `0/0/exact-9-Pro` hygiene, and objective scoring."""
    pos, meta = select_outer_groove_positions(None, max_positions=18)
    assert len(pos) == 18
    assert set(pos).isdisjoint(set(GAL3C_NATIVE_PRO_IDX0) | set(GAL3C_CANONICAL_7_POCKET_IDX0))
    assert check_gal3c_de_hygiene(GAL3C_WT_SEQ)["de_m1a_hygiene_ok"] == 1
    assert check_gal3c_de_hygiene(GAL3C_7A_SEQ, allow_7a_ctl=True)["de_m1a_hygiene_ok"] == 1
    obj_ok = compute_de_m1a_objective(
        a3g3f_glyco_ipTM=0.86, ipsae_gly=0.72, multi_antenna_gal_cnt=2, bare_S4_ipTM=0.12,
        man3_glyco_ipTM=0.22, a2g2f_glyco_ipTM=0.76, full_bare_clash_3A=0,
    )
    assert obj_ok["hard_rejected"] == 0 and obj_ok["de_m1a_raw_score"] > 2.0
    obj_kill = compute_de_m1a_objective(
        a3g3f_glyco_ipTM=0.90, ipsae_gly=0.80, multi_antenna_gal_cnt=2, bare_S4_ipTM=0.22,
    )
    assert obj_kill["hard_rejected"] == 1
    print(f"DRY CHECK PASSED: designable={len(pos)}, locked_pro={len(GAL3C_NATIVE_PRO_IDX0)}, locked_pocket={len(GAL3C_CANONICAL_7_POCKET_IDX0)}")
    return 0


def cmd_stage_de_m1a_gpu(args: argparse.Namespace) -> int:
    """Single-runner elitist GA search (Gen 0..G, Gen-3 `seed=2` stop gate) + final 3-seed/dual/apo/full994 validation."""
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    (run / "logs").mkdir(parents=True, exist_ok=True)

    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    gal3c_msa_payload = json.loads(Path(args.gal3c_msa_json).read_text(encoding="utf-8"))

    # Slice Factor C target MSAs cleanly via existing helpers
    fb_payload = json.loads(Path(args.full_bare_json).read_text(encoding="utf-8"))
    fb_seq = str(fb_payload["sequences"][0]["protein"]["sequence"]).strip().upper()
    fb_msa = hall_pred.extract_msa_fields(fb_payload, fb_seq)
    s4_seq = fb_seq[int(m1w.SUSHI4_CROP_START) - 1 : int(m1w.SUSHI4_CROP_END)]
    s4_msa = hall_pred.extract_msa_fields(fb_payload, s4_seq)
    ctld_seq, ctld_msa = v3b.slice_factor_c_msa(
        fb_payload,
        fb_start=int(v3b.CTLDS4S5_316_SPAN[0]),
        fb_end=int(v3b.CTLDS4S5_316_SPAN[1]),
        expected_cys=int(v3b.CTLDS4S5_316_SPAN[3]),
        n523_pos_1based=int(v3b.CTLDS4S5_316_N523_POS),
        n624_pos_1based=int(v3b.CTLDS4S5_316_N624_POS),
    )

    # Select <= 18 surface-exposed outer-groove positions
    wt_cif = Path(args.wt_gal3c_cif) if str(getattr(args, "wt_gal3c_cif", "") or "").strip() else None
    designable_idx0, groove_meta = select_outer_groove_positions(wt_cif, max_positions=int(args.max_designable))
    _write_json(run / "de_m1a_designable_positions.json", groove_meta)
    LOG.info("Selected %d outer-groove positions (%s): %s", len(designable_idx0), groove_meta["source"], designable_idx0)

    rng = np.random.default_rng(int(args.seed))
    n_gens = int(args.generations)
    pop_size = int(args.pop_size)
    n_elites = int(args.elites)
    gen3_gate_gen = int(args.gen3_gate_gen)

    all_gen_rows: list[dict[str, Any]] = []
    seen_seqs: set[str] = {GAL3C_WT_SEQ, GAL3C_7A_SEQ}
    gen3_decision: dict[str, Any] = {"evaluated": False, "gen3_gate_passed": True}
    stopped_at_gen3 = False

    # -------- Phase 1: Single AF3HotRunner for Search + 3-seed + Dual + Apo (buckets 256..768) --------
    runner = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=DE_M1A_SEARCH_BUCKETS,
    )
    val_rows: list[dict[str, Any]] = []
    try:
        # Gen 0: Masked-MSA WT baseline + 7A negative control
        gen0_cands = [
            {
                "design_id": "WT_LECTIN-Gal3C-C173S_WT_masked",
                "generation": 0, "parent_id": "WT", "sequence": GAL3C_WT_SEQ,
                "mutation_set": "WT", "n_muts_vs_wt": 0, "is_ctl": 0, "control_type": "wt_baseline",
            },
            {
                "design_id": "WT_LECTIN-Gal3C-C173S-7A_ctl",
                "generation": 0, "parent_id": "WT", "sequence": GAL3C_7A_SEQ,
                "mutation_set": "7A", "n_muts_vs_wt": 7, "is_ctl": 1, "control_type": "gal3c_7a_ctl",
            },
        ]
        wt_row = _eval_de_m1a_candidate(
            runner=runner, run_dir=run, cand=gen0_cands[0], gal3c_msa_payload=gal3c_msa_payload,
            designable_idx0=designable_idx0, s4_seq=s4_seq, s4_msa=s4_msa,
            full_bare_atoms=full_bare_atoms, force_selectivity_screens=True,
        )
        ctl_row = _eval_de_m1a_candidate(
            runner=runner, run_dir=run, cand=gen0_cands[1], gal3c_msa_payload=gal3c_msa_payload,
            designable_idx0=designable_idx0, s4_seq=s4_seq, s4_msa=s4_msa,
            full_bare_atoms=full_bare_atoms, force_selectivity_screens=False,
        )
        all_gen_rows.extend([wt_row, ctl_row])
        LOG.info(
            "Gen 0 WT_masked: A3G3F=%.4f bare=%.4f Man3=%s A2G2F=%s ma=%d fit=%.4f | 7A_ctl: A3G3F=%.4f bare=%.4f",
            wt_row["a3g3f_glyco_ipTM"], wt_row["bare_S4_ipTM"], wt_row["man3_glyco_ipTM"],
            wt_row["a2g2f_glyco_ipTM"], wt_row["multi_antenna_gal_cnt"], wt_row["de_m1a_fitness"],
            ctl_row["a3g3f_glyco_ipTM"], ctl_row["bare_S4_ipTM"],
        )

        # Founding elite pool starts with WT baseline
        evolved_pool: list[dict[str, Any]] = []
        current_elites: list[dict[str, Any]] = [wt_row]

        for gen in range(1, n_gens + 1):
            children = propose_next_generation(
                current_elites, designable_idx0=designable_idx0, seen_seqs=seen_seqs,
                pop_size=pop_size, generation=gen, rng=rng,
            )
            for ch in children:
                seen_seqs.add(str(ch["sequence"]))
                ev = _eval_de_m1a_candidate(
                    runner=runner, run_dir=run, cand=ch, gal3c_msa_payload=gal3c_msa_payload,
                    designable_idx0=designable_idx0, s4_seq=s4_seq, s4_msa=s4_msa,
                    full_bare_atoms=full_bare_atoms, force_selectivity_screens=False,
                )
                all_gen_rows.append(ev)
                if _as_int(ev["hard_rejected"]) == 0:
                    evolved_pool.append(ev)

            evolved_pool.sort(key=lambda r: (-_as_float(r["de_m1a_fitness"]), -_as_float(r["a3g3f_glyco_ipTM"]), str(r["design_id"])))
            current_elites = evolved_pool[:n_elites] if evolved_pool else [wt_row]
            w10.write_lineage_tsv(run / "de_m1a_generations.tsv", all_gen_rows)
            LOG.info(
                "Gen %02d/%02d DONE: eval=%d clean_pool=%d top_elite=%s (fit=%.4f A3G3F=%.4f bare=%.4f ma=%d)",
                gen, n_gens, len(children), len(evolved_pool),
                current_elites[0]["design_id"], _as_float(current_elites[0]["de_m1a_fitness"]),
                _as_float(current_elites[0]["a3g3f_glyco_ipTM"]), _as_float(current_elites[0]["bare_S4_ipTM"]),
                _as_int(current_elites[0]["multi_antenna_gal_cnt"]),
            )

            # Gen-3 Orthogonal seed=2 Stop Gate
            if gen == gen3_gate_gen and not bool(getattr(args, "no_gen3_stop_gate", False)):
                gate_targets = evolved_pool[:n_elites]
                for er in gate_targets:
                    did = str(er["design_id"])
                    seq = str(er["sequence"])
                    b_msa = build_de_m1a_masked_msa_fields(
                        gal3c_msa_payload, cand_seq=seq, designable_idx0=designable_idx0, is_7a_ctl=False
                    )
                    jn_s2 = f"{did}_s4_a3g3f_s2".lower()
                    cp_s2, sm_s2, cf_s2 = rec._run_or_load_af3(
                        runner, run / "af3_cache" / "s4_a3g3f", jn_s2,
                        build_de_m1a_af3_json(
                            name=jn_s2, target_seq=s4_seq, target_msa_fields=s4_msa,
                            binder_seq=seq, binder_msa_fields=b_msa, glycoform="A3G3F",
                            glycan_anchors_1based=(int(m1w.SUSHI4_CROP_N624_RES),), seed=2,
                        ),
                    )
                    sc_s2 = m1a.score_m1_a_cofold(
                        design_id=did, context="sushi4_a3g3f", raw_cif=cp_s2, summary=sm_s2, confidences=cf_s2,
                        full_bare_atoms=full_bare_atoms, out_norm_cif=run / "norm_cifs" / f"{jn_s2}.cif",
                    )
                    er["a3g3f_s2_glyco_ipTM"] = round(float(sc_s2["glyco_ipTM"]), 4)
                    # Ensure A2G2F is evaluated on Gen-3 elites if not yet run
                    if er.get("a2g2f_glyco_ipTM") in (None, ""):
                        jn_a2 = f"{did}_s4_a2g2f_s1".lower()
                        _, sm_a2, _ = rec._run_or_load_af3(
                            runner, run / "af3_cache" / "s4_a2g2f", jn_a2,
                            build_de_m1a_af3_json(
                                name=jn_a2, target_seq=s4_seq, target_msa_fields=s4_msa,
                                binder_seq=seq, binder_msa_fields=b_msa, glycoform="A2G2F",
                                glycan_anchors_1based=(int(m1w.SUSHI4_CROP_N624_RES),), seed=1,
                            ),
                        )
                        er["a2g2f_glyco_ipTM"] = _extract_glyco_iptm(sm_a2, len(A2G2F_NODES))

                gen3_decision = {"evaluated": True, **evaluate_gen3_stop_gate(gate_targets)}
                _write_json(run / "de_m1a_gen3_gate.json", gen3_decision)
                LOG.info("Gen-%d orthogonal seed=2 stop gate: %s", gen, json.dumps(gen3_decision))
                if not gen3_decision["gen3_gate_passed"]:
                    stopped_at_gen3 = True
                    LOG.warning("Gen-%d stop gate HALTED evolution early (0/%d elites passed); proceeding to final validation/report.", gen, len(gate_targets))
                    break

        w10.write_lineage_tsv(run / "de_m1a_generations.tsv", all_gen_rows)

        # -------- Phase 2a: Final Validation (3-seed + Man3/A2G2F + 411..726 Dual + Apo) on Top 3 Elites + WT + 7A_ctl --------
        top_elites = evolved_pool[:n_elites]
        final_targets = list(top_elites) + [wt_row, ctl_row]
        for base_r in final_targets:
            row = dict(base_r)
            did = str(row["design_id"])
            seq = str(row["sequence"]).strip().upper()
            is_7a = str(row.get("control_type") or "") == "gal3c_7a_ctl"
            b_msa = build_de_m1a_masked_msa_fields(
                gal3c_msa_payload, cand_seq=seq, designable_idx0=designable_idx0, is_7a_ctl=is_7a
            )

            # 3-seed S4 + A3G3F (reusing cached s1 and s2!)
            s_iptms = [float(row["a3g3f_glyco_ipTM"])]
            for s_idx in (2, 3):
                jn_s = f"{did}_s4_a3g3f_s{s_idx}".lower()
                cp_s, sm_s, cf_s = rec._run_or_load_af3(
                    runner, run / "af3_cache" / "s4_a3g3f", jn_s,
                    build_de_m1a_af3_json(
                        name=jn_s, target_seq=s4_seq, target_msa_fields=s4_msa,
                        binder_seq=seq, binder_msa_fields=b_msa, glycoform="A3G3F",
                        glycan_anchors_1based=(int(m1w.SUSHI4_CROP_N624_RES),), seed=s_idx,
                    ),
                )
                sc_s = m1a.score_m1_a_cofold(
                    design_id=did, context="sushi4_a3g3f", raw_cif=cp_s, summary=sm_s, confidences=cf_s,
                    full_bare_atoms=full_bare_atoms, out_norm_cif=run / "norm_cifs" / f"{jn_s}.cif",
                )
                s_val = round(float(sc_s["glyco_ipTM"]), 4)
                row[f"a3g3f_s{s_idx}_glyco_ipTM"] = s_val
                s_iptms.append(s_val)
            row["glyco_3seed_mean_ipTM"] = round(sum(s_iptms) / len(s_iptms), 4)
            row["glyco_3seed_min_ipTM"] = round(min(s_iptms), 4)

            # Ensure Man3 & A2G2F present for all final validated rows
            if row.get("man3_glyco_ipTM") in (None, ""):
                jn_m3 = f"{did}_s4_man3_s1".lower()
                _, sm_m3, _ = rec._run_or_load_af3(
                    runner, run / "af3_cache" / "s4_man3", jn_m3,
                    build_de_m1a_af3_json(
                        name=jn_m3, target_seq=s4_seq, target_msa_fields=s4_msa,
                        binder_seq=seq, binder_msa_fields=b_msa, glycoform="Man3",
                        glycan_anchors_1based=(int(m1w.SUSHI4_CROP_N624_RES),), seed=1,
                    ),
                )
                row["man3_glyco_ipTM"] = _extract_glyco_iptm(sm_m3, len(MAN3_NODES))
            if row.get("a2g2f_glyco_ipTM") in (None, ""):
                jn_a2 = f"{did}_s4_a2g2f_s1".lower()
                _, sm_a2, _ = rec._run_or_load_af3(
                    runner, run / "af3_cache" / "s4_a2g2f", jn_a2,
                    build_de_m1a_af3_json(
                        name=jn_a2, target_seq=s4_seq, target_msa_fields=s4_msa,
                        binder_seq=seq, binder_msa_fields=b_msa, glycoform="A2G2F",
                        glycan_anchors_1based=(int(m1w.SUSHI4_CROP_N624_RES),), seed=1,
                    ),
                )
                row["a2g2f_glyco_ipTM"] = _extract_glyco_iptm(sm_a2, len(A2G2F_NODES))
            row["a3g3f_minus_a2g2f"] = round(float(row["glyco_3seed_mean_ipTM"]) - float(row["a2g2f_glyco_ipTM"]), 4)
            row["a3g3f_minus_man3"] = round(float(row["glyco_3seed_mean_ipTM"]) - float(row["man3_glyco_ipTM"]), 4)

            # 411..726 Dual-Glycan (N523 + N624 A3G3F)
            jn_dual = f"{did}_dual_n523_n624_s1".lower()
            cp_d, sm_d, _ = rec._run_or_load_af3(
                runner, run / "af3_cache" / "dual_411_726", jn_dual,
                b1.build_batch1_af3_json(
                    name=jn_dual, target_seq=ctld_seq, target_msa_fields=ctld_msa,
                    binder_seq=seq, binder_msa_fields=b_msa,
                    glycan_anchors_1based=(int(v3b.CTLDS4S5_316_N523_POS), int(v3b.CTLDS4S5_316_N624_POS)), seed=1,
                ),
            )
            d_atoms = cc.parse_struct_heavy_atoms(cp_d)
            db_xyz = np.asarray([a["xyz"] for a in d_atoms if str(a["chain"]) == "B" and str(a.get("group", "ATOM")).upper() == "ATOM"], dtype=np.float64)
            n523_xyz = np.asarray([a["xyz"] for a in d_atoms if str(a["chain"]) in set(b1.DUAL_N523_CHAINS)], dtype=np.float64)
            n624_xyz = np.asarray([a["xyz"] for a in d_atoms if str(a["chain"]) in set(b1.DUAL_N624_CHAINS)], dtype=np.float64)
            row["dual_n523_gly_c45"] = int(np.sum(np.linalg.norm(db_xyz[:, None, :] - n523_xyz[None, :, :], axis=-1).min(axis=1) <= 4.5)) if len(db_xyz) and len(n523_xyz) else 0
            row["dual_n624_gly_c45"] = int(np.sum(np.linalg.norm(db_xyz[:, None, :] - n624_xyz[None, :, :], axis=-1).min(axis=1) <= 4.5)) if len(db_xyz) and len(n624_xyz) else 0
            row["dual_m1_glyco_ipTM"] = b1.extract_decomposed_fusion_iptms(sm_d, glycan_mode="dual")["m1_glyco_ipTM"]
            row["dual_cif"] = str(cp_d)

            # Apo monomer (bucket 256)
            jn_apo = f"{did}_apo_s1".lower()
            cp_apo, _, cf_apo = rec._run_or_load_af3(
                runner, run / "af3_cache" / "apo", jn_apo,
                build_de_m1a_af3_json(
                    name=jn_apo, target_seq=None, target_msa_fields=None,
                    binder_seq=seq, binder_msa_fields=b_msa, glycoform=None, seed=1,
                ),
            )
            row["apo_pLDDT"] = round(100.0 * float(hall_score.compute_plddt(cf_apo, chain_id="B")), 2)
            row["apo_ca_rmsd"] = rec._compute_apo_ca_rmsd(cp_apo, Path(str(row["s4_a3g3f_cif"])), binder_chain="B")
            row["apo_cif"] = str(cp_apo)
            val_rows.append(row)
    finally:
        # Strict single live runner discipline: tear down search runner BEFORE full994!
        m1a._release_af3_runner(runner)
        del runner
        gc.collect()

    # -------- Phase 2b: Dedicated full994 + N624 A3G3F Runner (buckets 1280, 1536) --------
    runner_full = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=DE_M1A_FULL994_BUCKETS,
    )
    try:
        for row in val_rows:
            did = str(row["design_id"])
            seq = str(row["sequence"]).strip().upper()
            is_7a = str(row.get("control_type") or "") == "gal3c_7a_ctl"
            b_msa = build_de_m1a_masked_msa_fields(
                gal3c_msa_payload, cand_seq=seq, designable_idx0=designable_idx0, is_7a_ctl=is_7a
            )
            jn_f = f"{did}_full994_a3g3f_s1".lower()
            cp_f, sm_f, cf_f = rec._run_or_load_af3(
                runner_full, run / "af3_cache" / "full994", jn_f,
                build_de_m1a_af3_json(
                    name=jn_f, target_seq=fb_seq, target_msa_fields=fb_msa,
                    binder_seq=seq, binder_msa_fields=b_msa, glycoform="A3G3F",
                    glycan_anchors_1based=(int(m1w.FULL_BARE_N624_RES),), seed=1,
                ),
            )
            sc_f = m1a.score_m1_a_cofold(
                design_id=did, context="full994_a3g3f", raw_cif=cp_f, summary=sm_f, confidences=cf_f,
                full_bare_atoms=full_bare_atoms, out_norm_cif=run / "norm_cifs" / f"{jn_f}.cif",
            )
            row["full994_glyco_ipTM"] = round(float(sc_f["glyco_ipTM"]), 4)
            row["full994_prot_ipTM"] = round(float(sc_f["protein_ipTM"]), 4)
            row["full994_n624_gly_c45"] = int(sc_f["m1_n624_gly_c45"])
            row["full994_clash_3A"] = int(sc_f["full_bare_clash_3A"])
            row["full994_cif"] = str(cp_f)
            row["de_m1a_pass"] = evaluate_de_m1a_pass(row)
    finally:
        m1a._release_af3_runner(runner_full)
        del runner_full
        gc.collect()

    passing = [r for r in val_rows if _as_int(r.get("de_m1a_pass")) == 1]
    ref_and_ctls = [r for r in val_rows if str(r.get("control_type") or "").strip() in ("wt_baseline", "gal3c_7a_ctl")]
    promoted = passing + ref_and_ctls

    w10.write_lineage_tsv(run / "de_m1a_summary.tsv", val_rows)
    w10.write_lineage_tsv(run / "de_m1a_promoted.tsv", promoted)

    _write_json(
        run / "de_m1a_search_meta.json",
        {
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "generations_requested": n_gens,
            "pop_size": pop_size,
            "elites": n_elites,
            "stopped_at_gen3": stopped_at_gen3,
            "gen3_gate": gen3_decision,
            "n_total_evaluated": len(all_gen_rows),
            "n_final_validated": len(val_rows),
            "n_passing_elites": len(passing),
        },
    )
    LOG.info(
        "stage_de_m1a_gpu DONE: total_eval=%d final_val=%d passing=%d stopped_at_gen3=%s",
        len(all_gen_rows), len(val_rows), len(passing), stopped_at_gen3,
    )
    return 0


def cmd_stage_report(args: argparse.Namespace) -> int:
    """CPU Stage: Aggregate timings, designable groove metadata, Gen-3 gate, counts & audits -> `de_m1a_report.json`."""
    run = Path(args.run)

    def _rj(p: Path) -> Any:
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            LOG.warning("Malformed JSON %s: %s", p, exc)
            return {"error": f"malformed_json: {exc}", "path": str(p)}

    def _rt(p: Path) -> list[dict[str, str]]:
        return gb.read_tsv(p) if p.exists() else []

    audits = {p.stem: _rj(p) for p in sorted((run / "logs").glob("audit_*.json"))} if (run / "logs").exists() else {}
    gens = _rt(run / "de_m1a_generations.tsv")
    summ = _rt(run / "de_m1a_summary.tsv")
    prom = _rt(run / "de_m1a_promoted.tsv")
    passing = [r for r in prom if _as_int(r.get("de_m1a_pass")) == 1]

    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_dir": str(run),
        "timings": _rt(run / "timings.tsv"),
        "designable_positions": _rj(run / "de_m1a_designable_positions.json"),
        "search_meta": _rj(run / "de_m1a_search_meta.json"),
        "gen3_gate": _rj(run / "de_m1a_gen3_gate.json"),
        "counts": {
            "total_evaluated": len(gens),
            "summary_rows": len(summ),
            "promoted_rows": len(prom),
            "passing_elites": len(passing),
        },
        "argon_audits": audits,
    }
    out_p = run / "de_m1a_report.json"
    _write_json(out_p, report)
    LOG.info("stage_report DONE -> %s", out_p)
    return 0


# ---------------- CLI ----------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Wave 10 Phase B — Track DE-M1A: Gal3C-C173S Outer-Loop AF3-Guided Directed Evolution."
    )
    ap.add_argument("--dry-check", action="store_true")
    ap.add_argument("--run", default=DEFAULT_RUN_DIR)
    ap.add_argument("--wt-gal3c-cif", default=DEFAULT_WT_GAL3C_CIF)
    ap.add_argument("--gal3c-msa-json", default=DEFAULT_GAL3C_MSA_JSON)
    ap.add_argument("--full-bare-cif", default=DEFAULT_FULL_BARE_CIF)
    ap.add_argument("--full-bare-json", default=DEFAULT_FULL_BARE_JSON)
    ap.add_argument("--jax-cache-dir", default=DEFAULT_JAX_CACHE)
    ap.add_argument("--generations", type=int, default=8)
    ap.add_argument("--pop-size", type=int, default=12)
    ap.add_argument("--elites", type=int, default=3)
    ap.add_argument("--max-designable", type=int, default=18)
    ap.add_argument("--gen3-gate-gen", type=int, default=3)
    ap.add_argument("--no-gen3-stop-gate", action="store_true")
    ap.add_argument("--seed", type=int, default=4301)
    ap.add_argument(
        "stage",
        nargs="?",
        choices=["stage_de_m1a_gpu", "stage_report"],
    )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(name)s] %(levelname)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )
    logging.Formatter.converter = time.gmtime
    args = build_parser().parse_args(argv)
    if args.dry_check:
        return cmd_dry_check(args)
    if not args.stage:
        raise SystemExit("Provide a stage subcommand or --dry-check")
    dispatch = {
        "stage_de_m1a_gpu": cmd_stage_de_m1a_gpu,
        "stage_report": cmd_stage_report,
    }
    return dispatch[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())
